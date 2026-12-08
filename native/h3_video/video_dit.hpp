// SPDX-License-Identifier: Apache-2.0
// MiniMaxH3Transformer3DModel: 3-modality packed sequence (text | audio | video),
// 50 AdaLN blocks + 2 text refiner blocks, dual-timestep AdaLN modulation,
// BF16 fused-QKV path + Hopper SM90 FP8 E4M3 Tensor Core path, Q-tiled Tensor
// Core attention for long video sequences, and single-graph CUDA Graph capture.
#pragma once

#include "h3/device.hpp"
#include "h3/dit.hpp"
#include "h3/weights.hpp"

#include <memory>
#include <vector>

namespace umminfer::h3_video {

using h3::Bf16;
using h3::DeviceBuf;
using h3::DitBlockW;
using h3::Fp8Weight;
using h3::H3Runtime;
using h3::WeightStore;

// Per-channel FP8 E4M3 weight matrix: w [out, in] FP8 + scale [out] F32.
struct Fp8ChannelWeight {
  DeviceBuf w;
  DeviceBuf scale;
};

struct VideoDitBlockW {
  DeviceBuf norm1, norm2;
  DeviceBuf norm_q, norm_k;
  // BF16 weights (main blocks fuse QKV into qkv_w [3*7168, 5376]).
  DeviceBuf qkv_w;
  DeviceBuf to_q, to_k, to_v, to_out;
  DeviceBuf ff_proj, ff_down;
  // Hopper SM90 rowwise x channelwise FP8 weights (fused QKV + to_out + ff_proj + ff_down).
  Fp8ChannelWeight qkv_fp8;
  Fp8ChannelWeight to_out_fp8;
  Fp8ChannelWeight ff_proj_fp8;
  Fp8ChannelWeight ff_down_fp8;
  // AdaLN projection stays BF16 (M=2, modulation precision critical).
  DeviceBuf adaln_w, adaln_b;
};

struct VideoDitWorkspace {
  int device = -1;
  int cap_txt = 0;
  int cap_aud = 0;
  int cap_vid = 0;
  int cap_num_t = 0;
  int cap_seq_pad = 0;
  bool use_full_mha = false;
  bool fp8 = false;

  // CUDA Graph cache for the 50-block DiT stack + indexed norm_out
  cudaGraphExec_t body_graph = nullptr;
  bool warmed = false;
  const struct H3VideoDiT* graph_model = nullptr;
  const float* graph_cos = nullptr;
  const float* graph_sin = nullptr;
  const int* graph_adaln_idx = nullptr;
  const int* graph_ts_idx = nullptr;

  // Modality input projections
  DeviceBuf vid_emb_f32, vid_emb;
  DeviceBuf aud_emb_f32, aud_emb;
  DeviceBuf txt_emb;

  // Refiner scratch (runs on text rows only)
  DeviceBuf r_normed, r_q, r_k, r_v, r_wide, r_attn, r_fused, r_ff;

  // Main 50-block body scratch
  DeviceBuf packed, temb_silu, temb_bf16;
  DeviceBuf normed, qkv_fused, q, kk, vv, attn_wide, attn, fused, ff;
  DeviceBuf adaln, out_mod;
  DeviceBuf video_out_f32, audio_out_f32;

  // Attention scratch (full BMM for S <= 2048; Q-tiled BMM for S > 2048)
  int attn_bq = 512;
  int attn_bk = 1024;
  DeviceBuf attn_scores_f32, attn_probs_bf16;
  DeviceBuf attn_acc_f32, attn_tile_out_bf16;
  DeviceBuf attn_run_max, attn_run_sum, attn_alpha;

  // Hopper FP8 rowwise quantization scratch
  DeviceBuf act_fp8, act_scales;

  VideoDitWorkspace() = default;
  ~VideoDitWorkspace();
  VideoDitWorkspace(const VideoDitWorkspace&) = delete;
  VideoDitWorkspace& operator=(const VideoDitWorkspace&) = delete;

  void reset_graph();
  void ensure(int dev, int num_txt, int num_aud, int num_vid, int num_t,
              bool fp8_mode);
};

struct H3VideoDiT {
  // F32 I/O & time MLP globals (pinned FP32 per _keep_in_fp32_modules)
  DeviceBuf proj_in_w, proj_in_b;              // [5376, 96], [5376]
  DeviceBuf audio_proj_in_w, audio_proj_in_b;  // [5376, 32], [5376]
  DeviceBuf time_l1_w, time_l1_b;              // [5376, 256], [5376]
  DeviceBuf time_l2_w, time_l2_b;              // [2688, 5376], [2688]
  DeviceBuf proj_out_w, proj_out_b;            // [96, 5376], [96]
  DeviceBuf audio_proj_out_w, audio_proj_out_b;// [32, 5376], [32]

  // BF16 globals
  DeviceBuf ctx_w, ctx_b;                      // [5376, 5120], [5376]
  DeviceBuf norm_out_norm;                     // [5376]
  DeviceBuf norm_out_lin_w, norm_out_lin_b;    // [10752, 2688], [10752]

  // 2 text refiner blocks + final norm
  std::vector<VideoDitBlockW> refiner;
  DeviceBuf refiner_final_norm;

  // 50 main transformer blocks
  std::vector<VideoDitBlockW> blocks;

  bool fp8 = false;
};

// Loads MiniMaxH3Transformer3DModel from transformer/ directory.
std::unique_ptr<H3VideoDiT> load_video_dit(WeightStore& ws, bool fp8);

// Precomputes context_embedder + 2-layer token_refiner on raw Qwen3VL text
// hidden states [num_txt, 5120] -> refined_text [num_txt, 5376] BF16.
// Call once per generation and reuse across all denoising steps!
void video_dit_refine_text(H3Runtime& rt, const H3VideoDiT& m,
                           const Bf16* text_rows, int num_txt,
                           Bf16* refined_text_out, VideoDitWorkspace& ws);

// Computes F32 timestep embedding MLP: [num_t, 256] -> [num_t, 2688].
void video_dit_time_embed(H3Runtime& rt, const H3VideoDiT& m,
                          const float* sin_emb_dev, int num_t,
                          float* temb_hidden_dev, float* temb_out_dev);

// One 3-modality denoising forward pass.
//   video_rows:       [num_vid, 96] F32
//   audio_rows:       [num_aud, 32] F32
//   refined_text:     [num_txt, 5376] BF16 (from video_dit_refine_text)
//   temb:             [num_t, 2688] F32 (from video_dit_time_embed)
//   cos, sin:         [S, 96] F32
//   adaln_indices:    [S] int32 = ts_indices[r] * 3 + token_tags[r]
//   ts_indices:       [S] int32 in [0, num_t)
//   video_vel_out:    [num_vid, 96] F32
//   audio_vel_out:    [num_aud, 32] F32
void video_dit_forward(H3Runtime& rt, const H3VideoDiT& m,
                       const float* video_rows, const float* audio_rows,
                       const Bf16* refined_text, int num_txt, int num_aud,
                       int num_vid, const float* temb, int num_t,
                       const float* cos, const float* sin,
                       const int* adaln_indices, const int* ts_indices,
                       float* video_vel_out, float* audio_vel_out,
                       VideoDitWorkspace* ws = nullptr);

}  // namespace umminfer::h3_video
