// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA AutoencoderKLMiniMaxH3 3D Video VAE decoder:
//   - post_quant_conv (1x1x1 pointwise)
//   - 36-layer ViT decoder (dim=2048, 32 heads x 64, 4 register + 1 zero token,
//     3-axis RoPE over 48/64 channels, FP32 norms/scales/residual, BF16 linears)
//   - Exact 256x256 spatial tiling (64px min overlap) + 17-frame / 5-latent-frame
//     temporal chunking with 5-frame linear cross-fade.
#pragma once

#include "h3/device.hpp"
#include "h3/weights.hpp"
#include "umminfer/native/hot_reload_abi.hpp"
#include "video_dit.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace umminfer::h3_video {

using h3::DeviceBuf;
using h3::H3Runtime;
using h3::WeightStore;

constexpr int kVideoVaeDim = 2048;
constexpr int kVideoVaeHeads = 32;
constexpr int kVideoVaeHeadDim = 64;
constexpr int kVideoVaeRotaryDim = 48;  // 0.75 * 64
constexpr int kVideoVaeLayers = 36;
constexpr int kVideoVaeFfn = 8192;
constexpr int kVideoVaeFfnFused = 16384;
constexpr int kVideoVaeRegisters = 4;
constexpr float kVideoVaeEps = 1e-5f;
constexpr int kVideoVaeTileSize = 256;
constexpr int kVideoVaeTileMinOverlap = 64;
constexpr int kVideoVaeOutPatchDim = 3 * 4 * 16 * 16;  // 3072

struct VideoVaeBlockW {
  // Pinned FP32 per AutoencoderKLMiniMaxH3._keep_in_fp32_modules
  DeviceBuf norm1, norm2, scale1, scale2;
  // Block linears: BF16 weights (when fp8 == false) or Hopper SM90 VEC128 FP8
  // weights (when fp8 == true). Biases stay BF16 in both modes.
  DeviceBuf qkv_w, qkv_b;
  DeviceBuf out, out_b;
  DeviceBuf ff_proj, ff_proj_b, ff_down, ff_down_b;
  Fp8ChannelWeight qkv_fp8;
  Fp8ChannelWeight out_fp8;
  Fp8ChannelWeight ff_proj_fp8;
  Fp8ChannelWeight ff_down_fp8;
};

struct H3VideoVae {
  DeviceBuf post_w, post_b;          // BF16 [24, 24], [24]
  DeviceBuf proj_in_w, proj_in_b;    // BF16 [2048, 24], [2048]
  DeviceBuf register_tokens;         // F32  [4, 2048] (cast from BF16 at load)
  std::vector<VideoVaeBlockW> blocks;
  DeviceBuf norm_out_w, norm_out_b;  // F32 LayerNorm [2048]
  DeviceBuf proj_out_w, proj_out_b;  // BF16 [3072, 2048], [3072]
  bool fp8 = false;
};

// Reusable tile workspace + CUDA Graph cache for H3VideoVae decoding.
// Passing a persistent workspace to video_vae_decode eliminates per-request
// buffer allocations and CUDA Graph re-capture across resident requests.
struct VideoVaeTileWorkspace {
  int device = -1;
  int cap_tiles = 0, cap_ny = 0, cap_nx = 0;
  int cap_nt = 0, cap_lh = 0, cap_lw = 0;
  int cap_H = 0, cap_W = 0;
  bool fp8 = false;

  cudaGraphExec_t body_graph = nullptr;
  bool warmed = false;
  umminfer::native_hot_reload::CudaGraphGuard graph_guard{};
  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats{};
  const H3VideoVae* graph_model = nullptr;

  // Batched tile coordinates & GPU 3D stitching metadata
  DeviceBuf tile_y0, tile_x0;
  DeviceBuf y_dst_d, x_dst_d, keep_h_d, keep_w_d, ov_y_d, ov_x_d;

  DeviceBuf z_rows_bf16, post_bf16, proj_bf16, hidden_f32;
  DeviceBuf cos, sin;
  DeviceBuf normed, qkv, q, kk, vv, attn_in, attn_out, fused, ff;
  DeviceBuf act_fp8, act_scales;
  DeviceBuf normed_out_bf16, out_bf16, video_f32;

  // Rank-0-only gather buffer for data-parallel multi-GPU tile decode: all
  // global tiles' proj_out patch rows packed in global tile order. Capacity is
  // keyed on total patch rows * out_dim so a smaller tile count with larger
  // per-tile geometry cannot reuse an undersized allocation.
  DeviceBuf gather_out_bf16;
  int gather_cap_rows = 0;
  int gather_cap_dim = 0;

  // Persistent latent device buffer & pinned host D2H staging buffer
  DeviceBuf z_dev;
  size_t z_dev_cap = 0;
  float* pinned_clip = nullptr;
  size_t pinned_clip_elems = 0;

  VideoVaeTileWorkspace() = default;
  ~VideoVaeTileWorkspace();
  VideoVaeTileWorkspace(const VideoVaeTileWorkspace&) = delete;
  VideoVaeTileWorkspace& operator=(const VideoVaeTileWorkspace&) = delete;

  void reset_graph(bool count_invalidation = false,
                   bool preserve_warmed = false);
  void ensure(int dev, int num_tiles, int ny, int nx, int nt, int lh_t,
              int lw_t, int H, int W, bool fp8_mode);
  void ensure_z_dev(int dev, size_t elems);
  void ensure_gather(int dev, int num_tiles, int npix, int out_dim);
};

// Data-parallel tile cluster for the 3D Video VAE. Every rank owns the same
// VAE weights (~2 GiB FP8) and one persistent tile workspace. The spatial
// tiles are partitioned contiguously across ranks; each rank runs its own
// 36-layer ViT forward with zero cross-GPU synchronization. Rank 0 gathers
// proj_out patch rows and runs the exact single-GPU 3D stitch kernel.
// Pointers are non-owning: the engine owns runtimes, models and workspaces.
struct VideoVaeCluster {
  std::vector<int> gpus;
  std::vector<H3Runtime*> rts;
  std::vector<const H3VideoVae*> models;
  std::vector<VideoVaeTileWorkspace*> ws;

  int world() const { return static_cast<int>(gpus.size()); }
};

// Loads AutoencoderKLMiniMaxH3 3D Video VAE decoder.
// When fp8 == true (and CUDA >= 12.8 VEC128 FP8 is available), quantizes the
// 36 ViT block weights to Hopper FP8 E4M3 while keeping norms, scales, biases,
// post_quant_conv, proj_in, norm_out, and proj_out in FP32/BF16.
std::unique_ptr<H3VideoVae> load_video_vae(WeightStore& ws, bool fp8 = false);

// Decodes de-normalized video latents [24, nt, lh, lw] (F32 on host).
// Returns ImageNet-normalized RGB video on host of shape
// [3, out_frames, lh*16, lw*16], setting out_frames.
std::vector<float> video_vae_decode(H3Runtime& rt, const H3VideoVae& m,
                                    const float* latents_host, int nt, int lh,
                                    int lw, int* out_frames,
                                    bool use_tiling = true,
                                    VideoVaeTileWorkspace* ws = nullptr,
                                    uint64_t active_logic_gen = 1,
                                    uint64_t active_layout_epoch = 1,
                                    VideoVaeCluster* cluster = nullptr);

// ============================================================================
// First-frame FL2VA encoder: AutoencoderKLMiniMaxH3.encoder + quant_conv.
//
// Single-frame input collapses every causal 3D conv (temporal padding=2,
// kernel t=3) to its last temporal tap (index 2), i.e. an exact 2D conv on the
// one real frame. All encoder weights are FP32 in the checkpoint.
// ============================================================================
struct VideoEncConvW {
  DeviceBuf w;  // F32 [OC, IC*KH*KW] contiguous (3x3: temporal tap 2 sliced)
  DeviceBuf b;  // F32 [OC]
  int oc = 0, ic = 0, kh = 3, kw = 3;
};

struct VideoEncGNW {
  DeviceBuf w;  // F32 [C] gamma
  DeviceBuf b;  // F32 [C] beta
  int ch = 0;
};

struct VideoEncResnetW {
  VideoEncGNW norm1, norm2;
  VideoEncConvW conv1, conv2, shortcut;
  bool has_shortcut = false;
};

struct VideoEncBlockW {
  std::vector<VideoEncResnetW> res;
  VideoEncConvW down;  // valid when has_down
  bool has_down = false;
  int sstride = 2;
};

struct H3VideoEncoder {
  VideoEncConvW conv_in;
  std::vector<VideoEncBlockW> blocks;
  VideoEncGNW norm_out;
  VideoEncConvW conv_out;
  VideoEncConvW quant;  // 1x1 [48,48]
  // Reusable im2col scratch for the GEMM conv path. Stream ordering makes a
  // single buffer safe across consecutive convs; high-water-mark growth keeps
  // the large (~648 MiB at 512x288) allocation off the per-request hot path.
  DeviceBuf col_scratch;
  size_t col_cap_floats = 0;
  // Bump arena for conv outputs / GroupNorm / add temporaries. Blocks persist
  // across calls and are reset at the start of each encode (the previous call
  // is fully synced before return), removing dozens of cudaMalloc/cudaFree
  // calls and their sync bubbles from the TP=4 hot path.
  std::vector<DeviceBuf> arena_blocks;
  size_t arena_blk = 0;
  size_t arena_off_bytes = 0;
};

// Loads encoder.* + quant_conv weights from the VAE component directory.
std::unique_ptr<H3VideoEncoder> load_video_encoder(H3Runtime& rt,
                                                  WeightStore& ws);

// Decode encoded PNG/JPEG bytes with stb, center-cover crop to the target
// aspect and bilinear resize to W x H, returning tightly packed RGB8.
// Throws std::runtime_error on undecodable/empty input or bad dimensions.
std::vector<uint8_t> prepare_first_frame_rgb8(const std::string& encoded,
                                             int W, int H);

// Same crop/resize then ImageNet-normalize to CHW float32.
std::vector<float> prepare_first_frame_chw(const std::string& encoded, int W,
                                           int H);

// Runs the single-frame encoder and returns the posterior mean latent
// [24, 1, H/16, W/16] on host (first 24 channels of quant_conv output).
// `chw_norm` is [3, H, W] ImageNet-normalized float32.
std::vector<float> video_vae_encode_first_frame(
    H3Runtime& rt, H3VideoEncoder& m, const float* chw_norm, int H, int W);

}  // namespace umminfer::h3_video
