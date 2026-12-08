// SPDX-License-Identifier: Apache-2.0
// CUDA kernels for MiniMax-H3 Video+Audio:
//   - 3-modality sequence packing & indexed norm_out modulation
//   - FP32 Euler blend scheduler update & 3D video patchify/unpatchify
//   - Q-tiled cuBLASLt BF16 Tensor Core FlashAttention for long video sequences
//   - 3D Video VAE crop/unpatchify kernels
//   - FP32 BigVGAN Audio VAE kernels (weight-norm, Conv1d, ConvTranspose1d,
//     anti-aliased UpSample1d/DownSample1d, SnakeBeta)
#pragma once

#include "h3/device.hpp"

#include <cuda_runtime.h>

namespace umminfer::h3_video {

using h3::Bf16;
using h3::Fp8;
using h3::H3Runtime;

// ---- Hopper SM90 1x128 fine-grained groupwise FP8 kernels ------------------

// Single-pass warp-per-128-group BF16 -> FP8 E4M3 quantization (CUDA Graph
// safe, zero shared memory, zero sync). cols must be a multiple of 128.
// scales_out layout matches cuBLASLt VEC128_32F: [cols / 128, rows_pad] F32.
void quantize_fp8_vec128_bf16(const Bf16* src, Fp8* dst, float* scales_out,
                              int rows, int rows_pad, int cols,
                              cudaStream_t s);

// Hopper SM90 FP8 E4M3 GEMM with VEC128_32F x VEC128_32F (1x128 groupwise)
// scaling and BF16 output:
//   scale_in: [k / 128, m] F32, scale_w: [k / 128, n] F32.
void gemm_fp8_vec128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* scale_in, const float* scale_w, Bf16* out,
                     int m, int n, int k);

// ---- 3-modality DiT kernels ------------------------------------------------

// Packs [text(Nt) | audio(Na) | video(Nv)] into packed[Nt+Na+Nv, H].
void scatter3_bf16(Bf16* packed, const Bf16* text, const Bf16* audio,
                   const Bf16* video, int nt, int na, int nv, int dim,
                   cudaStream_t s);

// Indexed final AdaLN modulation:
//   table is [num_t, 2 * dim] (shift then scale per timestep row)
//   out[r, j] = normed[r, j] * (1 + scale[ts_idx[r], j]) + shift[ts_idx[r], j]
void norm_out_modulate_indexed_bf16(Bf16* out, const Bf16* normed,
                                    const Bf16* table, const int* ts_indices,
                                    int rows, int dim, cudaStream_t s);

// Exact MiniMaxH3Scheduler "blend" Euler step in FP32:
//   denoised = x + (1 - timestep) * v
//   ratio = sigma_next / sigma
//   x = ratio * x + (1 - ratio) * denoised
void euler_blend_step_f32(float* x, const float* v, float timestep,
                          float sigma, float sigma_next, size_t n,
                          cudaStream_t s);

// 3D video patch (1, 2, 2) pack/unpack:
//   cthw [C, T, lh, lw] <-> rows [T * (lh/2) * (lw/2), C * 4]
void patchify_video_3d_f32(const float* cthw, float* rows, int c, int t,
                           int lh, int lw, cudaStream_t s);
void unpatchify_video_3d_f32(const float* rows, float* cthw, int c, int t,
                             int lh, int lw, cudaStream_t s);

// Unpacks channel-major audio rows [audio_ch * na, C] -> planar [audio_ch, C, na]
// and applies per-channel denormalization z * std[c] + mean[c].
void unpack_denorm_audio_rows_f32(const float* rows, float* planar,
                                  const float* mean, const float* stdv,
                                  int audio_ch, int na, int c, cudaStream_t s);

// Q-tiled BF16 Tensor Core FlashAttention with exact FP32 online softmax for
// arbitrary sequence lengths (100% CUDA Graph safe).
// Workspace sizes required:
//   scores_f32:    [heads * bq * bk] float
//   probs_bf16:    [heads * bq * bk] Bf16
//   acc_f32:       [bq * heads * head_dim] float
//   tile_out_bf16: [bq * heads * head_dim] Bf16
//   run_max_f32:   [heads * bq] float
//   run_sum_f32:   [heads * bq] float
//   alpha_f32:     [heads * bq] float
void mha_attn_tiled_bf16(H3Runtime& rt, const Bf16* q, const Bf16* k,
                         const Bf16* v, Bf16* out, float* scores_f32,
                         Bf16* probs_bf16, float* acc_f32, Bf16* tile_out_bf16,
                         float* run_max_f32, float* run_sum_f32,
                         float* alpha_f32, int rows, int heads, int head_dim,
                         int bq, int bk);

// ---- 3D Video VAE kernels --------------------------------------------------

// Extract 3D latent tile [C, nt, lh, lw] from [C, nt_full, lh_full, lw_full]
// starting at (t0, y0, x0) into row-major BF16 tokens [nt*lh*lw, C].
void crop_cthw_to_rows_bf16(const float* cthw, Bf16* rows, int c, int nt_full,
                            int lh_full, int lw_full, int t0, int y0, int x0,
                            int nt, int lh, int lw, cudaStream_t s);

// Unpack BF16 patch rows [nt*lh*lw, 3 * pt * ps * ps] into F32 video
// [3, nt*pt, lh*ps, lw*ps].
void video_rows_bf16_to_cthw_f32(const Bf16* rows, float* cthw, int nt, int lh,
                                 int lw, int pt, int ps, cudaStream_t s);

// LayerNorm F32 -> BF16 output (for Video VAE norm_out -> BF16 proj_out).
void layer_norm_f32_to_bf16(const float* x, const float* w, const float* bias,
                            Bf16* out, int rows, int dim, float eps,
                            cudaStream_t s);

// ---- Audio VAE (FP32 BigVGAN) kernels --------------------------------------

// Materialize PyTorch weight_norm(dim=0):
//   w[o, k] = weight_g[o] * weight_v[o, k] / ||weight_v[o, :]||_2
void weight_norm_materialize_f32(const float* g, const float* v, float* out,
                                 int outer, int inner, cudaStream_t s);

// Generic FP32 GEMM on row-major matrices via cuBLASLt:
//   trans_a=false, trans_b=false: C[m, n] = A[m, k] * B[k, n]
//   trans_a=true,  trans_b=false: C[m, n] = A[k, m]^T * B[k, n]
void gemm_f32_rm(H3Runtime& rt, const float* a, const float* b, float* c,
                 int m, int n, int k, bool trans_a, bool trans_b);

// FP32 1D convolution: x[B, C_in, L] -> y[B, C_out, L_out], w[C_out, C_in, K].
// col_buf must hold at least C_in * K * L_out floats.
void conv1d_f32(H3Runtime& rt, const float* x, const float* w,
                const float* bias, float* y, float* col_buf, int batch,
                int c_in, int c_out, int length, int kernel, int stride,
                int pad, int dilation);

// FP32 1D transposed convolution: x[B, C_in, L] -> y[B, C_out, L_out],
// w[C_in, C_out, K]. col_buf must hold at least C_out * K * L floats.
void conv_transpose1d_f32(H3Runtime& rt, const float* x, const float* w,
                          const float* bias, float* y, float* col_buf,
                          int batch, int c_in, int c_out, int length,
                          int kernel, int stride, int pad);

// BigVGAN anti-aliased Activation1d(SnakeBeta):
//   UpSample1d(ratio=2, k=12) -> SnakeBeta -> DownSample1d(ratio=2, k=12).
// mid_buf must hold at least B * C * (2 * L) floats.
void audio_activation1d_snake_beta_f32(const float* x, const float* up_filter,
                                       const float* alpha, const float* beta,
                                       const float* down_filter, float* mid_buf,
                                       float* y, int batch, int channels,
                                       int length, cudaStream_t s);

// Elementwise helpers for Audio VAE residual blocks & clamping.
void add_inplace_f32(float* dst, const float* src, size_t n, cudaStream_t s);
void scale_inplace_f32(float* dst, float factor, size_t n, cudaStream_t s);
void clamp_inplace_f32(float* dst, float lo, float hi, size_t n,
                       cudaStream_t s);

}  // namespace umminfer::h3_video
