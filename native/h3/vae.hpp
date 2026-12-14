// SPDX-License-Identifier: Apache-2.0
// AutoencoderKLMiniMaxH3Image decode path: post_quant pointwise conv plus the
// 24-layer ViT decoder (16 heads x 64, 4 register + 1 zero token, 2D RoPE)
// with default 256x256 spatial tiling (64px min overlap) matching the released
// MiniMax-H3-Image pipeline.
#pragma once

#include "device.hpp"
#include "weights.hpp"

#include <memory>
#include <vector>

namespace umminfer::h3 {

constexpr int kVaeDim = 1024;
constexpr int kVaeHeads = 16;
constexpr int kVaeHeadDim = 64;
constexpr int kVaeLayers = 24;
constexpr int kVaeFfn = 4096;
constexpr int kVaeFfnFused = 8192;
constexpr int kVaeRegisters = 4;
constexpr float kVaeEps = 1e-5f;
constexpr int kVaeTileSize = 256;
constexpr int kVaeTileMinOverlap = 64;

struct VaeBlockW {
  // Pinned to F32 per AutoencoderKLMiniMaxH3Image._keep_in_fp32_modules
  DeviceBuf norm1, norm2, scale1, scale2;
  // Block linears run in BF16; q/k/v fused into qkv [3072, 1024] + qkv_b [3072].
  DeviceBuf qkv, qkv_b;
  DeviceBuf out, out_b;
  DeviceBuf ff_proj, ff_down, ff_proj_b, ff_down_b;
};

struct VaeBatchWorkspace;

struct H3Vae {
  DeviceBuf post_w, post_b;          // F32 1x1 conv 24->24
  DeviceBuf proj_in_w, proj_in_b;    // F32 24->1024
  DeviceBuf register_tokens;         // F32 [1,4,1024]
  std::vector<VaeBlockW> blocks;
  DeviceBuf norm_out_w, norm_out_b;  // F32 LayerNorm
  DeviceBuf proj_out_w, proj_out_b;  // F32 1024->768
  mutable std::unique_ptr<VaeBatchWorkspace> ws;

  H3Vae();
  ~H3Vae();
  H3Vae(H3Vae&&) noexcept;
  H3Vae& operator=(H3Vae&&) noexcept;
};

std::unique_ptr<H3Vae> load_vae(WeightStore& ws);

// Decodes one latent frame with default 256x256 spatial tiling (set
// use_tiling=false to decode as a single tile). latents are de-normalized F32
// on device, shape [24, lh, lw]. Writes ImageNet-normalized RGB
// [3, lh*16, lw*16] to rgb_host.
void vae_decode(H3Runtime& rt, const H3Vae& m, const float* latents,
                int lh, int lw, float* rgb_host, bool use_tiling = true);

// ---- Reference-image encoder (AutoencoderKLMiniMaxH3Image.encoder) --------
// Causal 3D CNN. A single image is one temporal frame: the two-frame causal
// left pad makes every kT=3 convolution read only its last temporal slice, so
// the encoder is exactly a stack of FP32 2D reflect-padded convolutions.
struct VaeEncConvW {
  DeviceBuf w;  // F32 [OC, IC*kH*kW], last temporal slice flattened
  DeviceBuf b;  // F32 [OC]
  int oc = 0, ic = 0, kh = 3, kw = 3;
};

struct VaeEncResnetW {
  DeviceBuf n1_w, n1_b;  // GroupNorm(32) affine, channels C
  DeviceBuf n2_w, n2_b;
  VaeEncConvW conv1, conv2;
  bool has_shortcut = false;
  VaeEncConvW shortcut;  // 1x1 when in != out
};

struct H3VaeEncoder {
  VaeEncConvW conv_in;
  std::vector<std::vector<VaeEncResnetW>> blocks;  // 6 levels x 2 resnets
  std::vector<std::unique_ptr<VaeEncConvW>> downs;  // 6 optional downsamplers
  DeviceBuf norm_out_w, norm_out_b;                // GroupNorm(32,1024)
  VaeEncConvW conv_out;   // 1024 -> 48, k3
  VaeEncConvW quant_conv; // 48 -> 48, k1
};

std::unique_ptr<H3VaeEncoder> load_vae_encoder(WeightStore& ws);

// Encodes one normalized RGB image [3,H,W] (ImageNet mean/std, F32 device) into
// raw moments [48, H/16, W/16] F32 device (mean + logvar channels after
// quant_conv). The caller applies the posterior sample/normalize recipe.
void vae_encode(H3Runtime& rt, const H3VaeEncoder& m, const float* rgb_chw,
                int H, int W, float* moments_out);

}  // namespace umminfer::h3
