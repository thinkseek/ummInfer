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
#include "h3_video_hotload.hpp"

#include <cuda_runtime.h>

namespace umminfer::h3_video {

using h3::Bf16;
using h3::Fp8;
using h3::H3Runtime;

// ---- P3b .cubin Live Hot-Reload Dispatch Control ---------------------------

// Installs or clears (table == nullptr) the active CUfunction dispatch table
// for `device`. Call only after draining streams on `device`.
void set_hot_video_kernel_table(int device,
                                const HotVideoKernelTable* table) noexcept;
bool hot_video_kernel_table_active(int device) noexcept;

// ---- Hopper SM90 1x128 fine-grained groupwise FP8 kernels ------------------

// Returns true when built with CUDA >= 12.8 native cuBLASLt VEC128_32F FP8.
bool has_fp8_vec128_support();

// Single-pass warp-per-128-group BF16 -> FP8 E4M3 quantization (CUDA Graph
// safe, zero shared memory, zero sync). cols must be a multiple of 128.
// scales_out layout matches cuBLASLt VEC128_32F: [cols / 128, rows_pad] F32.
void quantize_fp8_vec128_bf16(const Bf16* src, Fp8* dst, float* scales_out,
                              int rows, int rows_pad, int cols,
                              cudaStream_t s);

// Hopper SM90 FP8 E4M3 GEMM with VEC128_32F x VEC128_32F (1x128 groupwise)
// scaling and BF16 output (with CUDA < 12.8 safe BF16 dequant fallback):
//   scale_in: [k / 128, m] F32, scale_w: [k / 128, n] F32.
void gemm_fp8_vec128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* scale_in, const float* scale_w, Bf16* out,
                     int m, int n, int k);

// ---- Hopper SM90a WGMMA FlashAttention-3 (zero S^2 HBM traffic) ------------

// Warpgroup-level wgmma.mma_async.m64n64k16 (SS+RS transB, 128B swizzle,
// 3-slot overlapped cp.async, 0 spills) for head_dim in {64, 128}.
// Supports batched sequences (batch >= 1), 100% CUDA Graph safe.
void flash_attn_sm90_bf16(const Bf16* q, const Bf16* k, const Bf16* v,
                          Bf16* out, int rows, int heads, int head_dim,
                          cudaStream_t s, int batch = 1);

// Fused Hopper SM90a WGMMA FlashAttention-3 (head_dim=128) + inline VEC128 FP8
// quantization + padding rows [rows, rows_pad). Eliminates BF16 attn_wide
// round-trip and separate quantization launch before to_out FP8 GEMM.
void flash_attn_sm90_d128_fp8_vec128(const Bf16* q, const Bf16* k,
                                     const Bf16* v, Fp8* fp8_out,
                                     float* scales_out, int rows, int rows_pad,
                                     int heads, cudaStream_t s);

// ---- Fused DiT Hopper SM90a FP8 kernels ------------------------------------

// Persistent Hopper per-row FP8 E4M3 W8A16 AdaLN GEMV for num_t timesteps
// (k=2688): reads w_fp8 once per 2 timesteps via ld_cs_u4 + hardware
// cvt.rn.f16x2.e4m3x2 + __hfma2 SIMD + fused BF16 bias.
void adaln_gemv_fp8_w8a16_multi_t_bias(const Fp8* w_fp8,
                                       const float* row_scales,
                                       const Bf16* bias, const Bf16* x,
                                       Bf16* out, int num_t, int n_out, int k,
                                       int sm_count, cudaStream_t s);

// 1-pass zero-barrier fused gated_residual(prev_table, gate_chunk) +
// RMSNorm(next_norm_w) + AdaLN(next_table, shift_chunk, scale_chunk) +
// 1x128 VEC128 FP8 quantizer (caches updated residual in registers!).
void gated_residual_next_rms_norm_adaln_fp8_vec128(
    Bf16* x, const Bf16* branch, const Bf16* prev_table, int gate_chunk,
    const Bf16* next_w, const Bf16* next_table, int shift_chunk,
    int scale_chunk, const int* indices, Fp8* dst, float* scales_out, int rows,
    int rows_pad, int dim, float eps, cudaStream_t s);

// ---- Dual-GPU NVLink TP=2 P2P Kernels (CUDA Graph safe) --------------------

// GPU-side NVLink P2P barrier: flushes local writes, sets local_flag=1, waits
// until peer_flag==1, and fences before reading peer memory.
void p2p_signal_and_wait(int* local_flag, int* peer_flag, cudaStream_t s);

// TP=2 split persistent FP8 W8A16 AdaLN GEMV: computes local_n_out rows
// starting at row_offset and writes to BOTH local_out and peer_out over NVLink.
void adaln_gemv_fp8_w8a16_tp2_dual_write(const Fp8* w_fp8,
                                         const float* row_scales,
                                         const Bf16* bias, const Bf16* x,
                                         Bf16* local_out, Bf16* peer_out,
                                         int num_t, int local_n_out,
                                         int row_offset, int full_n_out,
                                         int sm_count, cudaStream_t s);

// TP=2 fused P2P all-reduce (local_branch + peer_branch via __ldcg) +
// gated_residual + RMSNorm + AdaLN + 1x128 VEC128 FP8 quantizer in 1 pass!
void gated_residual_p2p_next_rms_norm_adaln_fp8_vec128(
    Bf16* x, const Bf16* local_branch, const Bf16* peer_branch,
    const Bf16* prev_table, int gate_chunk, const Bf16* next_w,
    const Bf16* next_table, int shift_chunk, int scale_chunk,
    const int* indices, Fp8* dst, float* scales_out, int rows, int rows_pad,
    int dim, float eps, cudaStream_t s);

// TP=2 final-layer fused P2P all-reduce + gated residual:
//   x += gate * (local_branch + peer_branch)
void gated_residual_p2p_chunk_bf16(Bf16* residual, const Bf16* local_branch,
                                   const Bf16* peer_branch, const Bf16* table,
                                   const int* indices, int rows, int dim,
                                   int gate_chunk, cudaStream_t s);

// Zero-SMEM, 100% coalesced uint2 + warp-shuffle split QKV [rows, 3*inner] ->
// q, k, v [rows, inner] with inline per-head affine RMSNorm (D=128) + RoPE (96).
void split_qkv_norm_rope_vec_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                                  const Bf16* norm_q, const Bf16* norm_k,
                                  const float* cos, const float* sin, int rows,
                                  int heads, int rotary_dim, float eps,
                                  cudaStream_t s);

// Fused RMSNorm + AdaLN modulation + VEC128 FP8 quantization + padding rows
// [rows, rows_pad). Replaces rms_norm_adaln_chunk_bf16 + quantize_fp8_vec128.
void rms_norm_adaln_quant_fp8_vec128(const Bf16* x, const Bf16* w,
                                     const Bf16* table, const int* indices,
                                     Fp8* dst, float* scales_out, int rows,
                                     int rows_pad, int dim, int shift_chunk,
                                     int scale_chunk, float eps,
                                     cudaStream_t s);

// Fused Diffusers SwiGLU [rows, 2*ffn_dim] -> VEC128 FP8 [rows_pad, ffn_dim].
// Replaces swiglu_fused_bf16 + quantize_fp8_vec128_bf16 (zero w.ff HBM traffic).
void swiglu_quant_fp8_vec128_bf16(const Bf16* fused, Fp8* dst,
                                  float* scales_out, int rows, int rows_pad,
                                  int ffn_dim, cudaStream_t s);

// ---- Fused 3D Video VAE kernels --------------------------------------------

// Fused F32 RMSNorm + VEC128 FP8 quantization + padding rows [rows, rows_pad).
void rms_norm_f32_to_fp8_vec128(const float* x, const float* w, Fp8* dst,
                                float* scales_out, int rows, int rows_pad,
                                int dim, float eps, cudaStream_t s);

// 1-pass register-cached fused BF16 bias + F32 scaled residual + F32 RMSNorm +
// VEC128 FP8 quantization + padding rows (for VideoVAE dim=2048).
void vae_bias_scale_res_rms_norm_to_fp8_vec128(
    float* residual, const Bf16* branch, const Bf16* bias, const float* scale,
    const float* norm_w, Fp8* dst, float* scales_out, int rows, int rows_pad,
    int dim, float eps, cudaStream_t s);

// 1-pass register-cached fused BF16 bias + F32 scaled residual + F32->BF16
// RMSNorm (for BF16 VideoVAE dim=2048).
void vae_bias_scale_res_rms_norm_f32_to_bf16(
    float* residual, const Bf16* branch, const Bf16* bias, const float* scale,
    const float* norm_w, Bf16* out, int rows, int dim, float eps,
    cudaStream_t s);

// Fused batched QKV bias add + split Q/K/V + Q/K noaffine RMSNorm (head_dim=64)
// + 3D RoPE (rotary_dim=48) across `batch` tiles of `seq` tokens each.
void split_qkv_bias_norm_rope_vae_bf16(const Bf16* qkv, const Bf16* qkv_b,
                                       Bf16* q, Bf16* k, Bf16* v,
                                       const float* cos, const float* sin,
                                       int rows, int heads, int rotary_dim,
                                       float eps, cudaStream_t s,
                                       int batch = 1);

// Batched 3D latent tile crop [C, nt_full, lh_full, lw_full] ->
// [num_tiles * nt * lh_t * lw_t, C] BF16.
void crop_batched_cthw_to_rows_bf16(const float* cthw, Bf16* rows,
                                    const int* tile_y0, const int* tile_x0,
                                    int num_tiles, int c, int nt_full,
                                    int lh_full, int lw_full, int t0, int nt,
                                    int lh_t, int lw_t, cudaStream_t s);

// Assemble batched F32 residual stream [num_tiles, seq, dim] from
// proj_bf16 [num_tiles * npix, dim] + register_tokens [num_reg, dim] + 1 zero.
void assemble_video_vae_hidden_f32(const Bf16* proj_bf16,
                                   const float* reg_tokens, float* hidden_f32,
                                   int num_tiles, int npix, int num_reg,
                                   int seq, int dim, cudaStream_t s);

// Batched LayerNorm over first `npix` rows of each tile in
// hidden_f32 [num_tiles, seq, dim] -> out_bf16 [num_tiles * npix, dim].
void layer_norm_f32_to_bf16_tiles(const float* hidden_f32, const float* w,
                                  const float* bias, Bf16* out, int num_tiles,
                                  int npix, int seq, int dim, float eps,
                                  cudaStream_t s);

// GPU 3D unpatchify + exact spatial overlap stitching of batched tiles
// out_bf16 [num_tiles * nt * lh_t * lw_t, 3 * pt * ps * ps] ->
// video_f32 [3, nt * pt, H, W].
void video_vae_stitch_3d_tiles_gpu(
    const Bf16* out_bf16, float* video_f32, const int* y_dst_d,
    const int* x_dst_d, const int* keep_h_d, const int* keep_w_d,
    const int* ov_y_d, const int* ov_x_d, int ny, int nx, int nt, int lh_t,
    int lw_t, int H, int W, int pt, int ps, cudaStream_t s);

// Fused BF16 bias add + FP32 scaled residual accumulation:
//   residual[r, j] += (branch[r, j] + bias[j]) * scale[j]
void bias_scale_residual_f32_bf16(float* residual, const Bf16* branch,
                                  const Bf16* bias, const float* scale,
                                  int rows, int dim, cudaStream_t s);

// Fused BF16 bias add + SwiGLU [rows, 2*ffn_dim] -> BF16 [rows, ffn_dim].
void bias_swiglu_fused_bf16(Bf16* out, const Bf16* fused, const Bf16* bias,
                            int rows, int ffn_dim, cudaStream_t s);

// Fused BF16 bias add + SwiGLU [rows, 2*ffn_dim] -> VEC128 FP8 [rows_pad, ffn_dim].
void bias_swiglu_quant_fp8_vec128_bf16(const Bf16* fused, const Bf16* bias,
                                       Fp8* dst, float* scales_out, int rows,
                                       int rows_pad, int ffn_dim,
                                       cudaStream_t s);

// ---- TeaCache helper -------------------------------------------------------

// Computes relative L1 distance sum(|a - b|) / (sum(|b|) + 1e-8) on device
// into two-float buffer out_sums[2] = {diff_l1, ref_l1}.
void l1_diff_and_norm_f32(const float* a, const float* b, float* out_sums,
                          size_t n, cudaStream_t s);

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
