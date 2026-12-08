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
  // Block linears run in BF16 (QKV fused for fewer launches)
  DeviceBuf qkv_w, qkv_b;
  DeviceBuf out, out_b;
  DeviceBuf ff_proj, ff_proj_b, ff_down, ff_down_b;
};

struct H3VideoVae {
  DeviceBuf post_w, post_b;          // BF16 [24, 24], [24]
  DeviceBuf proj_in_w, proj_in_b;    // BF16 [2048, 24], [2048]
  DeviceBuf register_tokens;         // F32  [4, 2048] (cast from BF16 at load)
  std::vector<VideoVaeBlockW> blocks;
  DeviceBuf norm_out_w, norm_out_b;  // F32 LayerNorm [2048]
  DeviceBuf proj_out_w, proj_out_b;  // BF16 [3072, 2048], [3072]
};

std::unique_ptr<H3VideoVae> load_video_vae(WeightStore& ws);

// Decodes de-normalized video latents [24, nt, lh, lw] (F32 on host or device).
// Returns ImageNet-normalized RGB video on host of shape
// [3, out_frames, lh*16, lw*16], setting out_frames.
std::vector<float> video_vae_decode(H3Runtime& rt, const H3VideoVae& m,
                                    const float* latents_host, int nt, int lh,
                                    int lw, int* out_frames,
                                    bool use_tiling = true);

}  // namespace umminfer::h3_video
