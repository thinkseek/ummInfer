// SPDX-License-Identifier: Apache-2.0
// MiniMaxH3ImageTransformer2DModel: 50 AdaLN blocks + 2 text refiner blocks.
// BF16 reference path (with fused QKV + QK-norm+RoPE + RMSNorm+AdaLN + CUDA
// Graph) and Hopper SM90 FP8 E4M3 path for the 50 block attention & FFN-up
// linears (keeping SwiGLU ff_down in BF16 to preserve outlier dynamic range).
#pragma once

#include "device.hpp"
#include "weights.hpp"

#include <memory>
#include <vector>

namespace umminfer::h3 {

constexpr int kDitHidden = 5376;
constexpr int kDitHeads = 56;
constexpr int kDitHeadDim = 128;
constexpr int kDitInner = 7168;  // 56 * 128
constexpr int kDitFfn = 14336;
constexpr int kDitFfnFused = 28672;
constexpr int kDitBlocks = 50;
constexpr int kDitRefinerBlocks = 2;
constexpr int kDitTextDim = 5120;
constexpr int kDitTimeDim = 2688;
constexpr int kDitTimeHidden = 5376;
constexpr int kDitFreqDim = 256;
constexpr int kDitModality = 3;
constexpr float kDitEps = 1e-5f;

struct DitBlockW {
  DeviceBuf norm1, norm2;
  DeviceBuf norm_q, norm_k;
  // BF16 weights: main blocks fuse to_q/to_k/to_v into qkv_w [3*7168, 5376].
  DeviceBuf qkv_w;
  DeviceBuf to_q, to_k, to_v, to_out;
  DeviceBuf ff_proj, ff_down;  // [28672,5376], [5376,14336]
  // Hopper SM90a DeepSeek-V3 style BLK128x128 x VEC128 FP8 E4M3 weights for
  // all main block linears (full FP32 WGMMA promotion, fused QKV + ff_down!).
  Fp8Blk128Weight qkv_fp8_blk, to_out_fp8_blk;
  Fp8Blk128Weight ff_proj_fp8_blk, ff_down_fp8_blk;
  // AdaLN projection: BF16 in reference mode, per-row FP8 W8A16 in FP8 mode
  // (saves ~13 GiB VRAM and ~3.3x HBM3 bandwidth with high modulation fidelity).
  DeviceBuf adaln_w, adaln_b;  // [96768,2688],[96768]
  Fp8RowWeight adaln_fp8_row;
};

struct H3DiT;

// Reusable device scratch + CUDA Graph cache for the 50-block DiT body so
// multi-step denoising does zero per-step allocations and replays one graph.
struct DitWorkspace {
  int device = -1;
  int cap_txt = 0;
  int cap_img = 0;
  int cap_seq_pad = 0;
  bool use_mha_bmm = false;
  bool fp8 = false;

  // CUDA Graph cache for the 50-block transformer body + norm_out
  cudaGraphExec_t body_graph = nullptr;
  bool warmed = false;
  const H3DiT* graph_model = nullptr;
  const float* graph_cos = nullptr;
  const float* graph_sin = nullptr;
  const int* graph_tags = nullptr;

  DeviceBuf img_emb_f32, img_emb, txt_emb;
  DeviceBuf r_normed, r_q, r_k, r_v, r_wide, r_attn, r_fused, r_ff;
  DeviceBuf packed, temb_silu, temb_bf16;
  DeviceBuf max_tag;
  DeviceBuf normed, qkv_fused, q, kk, vv, attn_wide, attn, fused, ff, adaln;
  DeviceBuf out_mod, packed_f32;
  DeviceBuf attn_scores_f32, attn_probs_bf16;
  DeviceBuf act_fp8, act_scales_blk;
  int active_modalities = 2;
  const int* checked_tags = nullptr;

  DitWorkspace() = default;
  ~DitWorkspace();
  DitWorkspace(const DitWorkspace&) = delete;
  DitWorkspace& operator=(const DitWorkspace&) = delete;

  void reset_graph();
  void ensure(int dev, int num_txt, int num_img, bool fp8_mode);
};

struct H3DiT {
  // globals
  DeviceBuf proj_in_w, proj_in_b;            // F32
  DeviceBuf ctx_w, ctx_b;                    // BF16 context_embedder
  DeviceBuf time_l1_w, time_l1_b;            // F32
  DeviceBuf time_l2_w, time_l2_b;            // F32
  DeviceBuf norm_out_norm;                   // BF16
  DeviceBuf norm_out_lin_w, norm_out_lin_b;  // BF16
  std::vector<DeviceBuf> pdd_w, pdd_b;       // 6 F32 heads
  // refiner
  std::vector<DitBlockW> refiner;
  DeviceBuf refiner_final_norm;
  // main stack
  std::vector<DitBlockW> blocks;

  bool fp8 = false;
};

// Loads the full transformer from transformer_diffusers/.
std::unique_ptr<H3DiT> load_dit(WeightStore& ws, bool fp8);

// One denoise forward. All pointers are device buffers on the DiT GPU.
void dit_forward(H3Runtime& rt, const H3DiT& m, const float* image_rows,
                 const Bf16* text_rows, int num_txt, int num_img,
                 const float* temb, const float* cos, const float* sin,
                 const int* tags, int pdd_step, float* velocity,
                 DitWorkspace* ws = nullptr);

}  // namespace umminfer::h3
