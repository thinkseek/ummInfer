// SPDX-License-Identifier: Apache-2.0
// Element-wise, norm, RoPE, fused AdaLN/QK-norm and attention kernels for H3.
#pragma once

#include "device.hpp"

#include <cuda_runtime.h>

namespace umminfer::h3 {

// ---- bias / residual / casts --------------------------------------------
void bias_add_bf16(Bf16* y, const Bf16* bias, int rows, int dim,
                   cudaStream_t s);
void bias_add_f32(float* y, const float* bias, int rows, int dim,
                  cudaStream_t s);
void add_residual_bf16(Bf16* y, const Bf16* r, int n, cudaStream_t s);
void f32_to_bf16(const float* src, Bf16* dst, int n, cudaStream_t s);
void bf16_to_f32(const Bf16* src, float* dst, int n, cudaStream_t s);
// Per-tensor E4M3 quantization: scale = max(abs(x))/448, fp8 = x/scale.
float quantize_fp8_per_tensor(const float* src, Fp8* dst, float* scale_dev,
                              int n, cudaStream_t s);
float quantize_fp8_per_tensor_bf16(const Bf16* src, Fp8* dst, float* scale_dev,
                                   int n, cudaStream_t s);
// Fully asynchronous per-tensor BF16 -> FP8 quantization (CUDA Graph safe:
// zero host sync, zero allocations). partial_buf >= 256 floats on device.
void quantize_fp8_per_tensor_bf16_async(const Bf16* src, Fp8* dst,
                                        float* partial_buf, float* scale_dev,
                                        int rows, int rows_pad, int cols,
                                        cudaStream_t s);

// ---- activations ----------------------------------------------------------
void silu_inplace_bf16(Bf16* x, int n, cudaStream_t s);
void silu_inplace_f32(float* x, int n, cudaStream_t s);
void silu_mul_bf16(Bf16* out, const Bf16* gate, const Bf16* up, int n,
                   cudaStream_t s);
// Diffusers SwiGLU over row-major fused [rows, 2*ffn_dim]:
//   first half = linear (up), second half = gate -> up * silu(gate).
void swiglu_fused_bf16(Bf16* out, const Bf16* fused, int rows, int ffn_dim,
                       cudaStream_t s);

// ---- norms ----------------------------------------------------------------
// Qwen3VL RMSNorm: casts normalized x to BF16 before multiplying by w.
void rms_norm_bf16(const Bf16* x, const Bf16* w, Bf16* out, int rows, int dim,
                   float eps, cudaStream_t s);
// PyTorch nn.RMSNorm: computes (x * rsqrt(mean(x^2)+eps) * w) in FP32 -> BF16.
void rms_norm_f32mul_bf16(const Bf16* x, const Bf16* w, Bf16* out, int rows,
                          int dim, float eps, cudaStream_t s);
// RMSNorm without affine (VAE q/k norm), fp32 stats.
void rms_norm_noaffine_bf16(const Bf16* x, Bf16* out, int rows, int dim,
                            float eps, cudaStream_t s);
// F32 input + F32 weight RMSNorm -> BF16 output (VAE decoder blocks).
void rms_norm_f32_to_bf16(const float* x, const float* w, Bf16* out, int rows,
                          int dim, float eps, cudaStream_t s);
// LayerNorm with affine (VAE decoder norm_out).
void layer_norm_f32(const float* x, const float* w, const float* bias,
                    float* out, int rows, int dim, float eps, cudaStream_t s);

// ---- Fused DiT Hopper kernels ---------------------------------------------
// Fused RMSNorm (PyTorch FP32 gamma) + AdaLN modulation:
//   out[r,j] = (rms_norm(x[r], w)[j] * (1 + scale[idx,j]) + shift[idx,j])
void rms_norm_adaln_chunk_bf16(const Bf16* x, const Bf16* w, const Bf16* table,
                               const int* indices, Bf16* out, int rows, int dim,
                               int shift_chunk, int scale_chunk, float eps,
                               cudaStream_t s);
// Fused QK affine RMSNorm (head_dim=128) + pairwise RoPE in registers for both
// q and k in one launch.
void qk_norm_rope_bf16(Bf16* q, Bf16* k, const Bf16* norm_q, const Bf16* norm_k,
                       const float* cos, const float* sin, int rows, int heads,
                       int rotary_dim, float eps, cudaStream_t s);
// Fused split of [rows, 3*inner] QKV -> q, k, v [rows, inner], with inline
// per-head affine RMSNorm + RoPE on q and k.
void split_qkv_norm_rope_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                              const Bf16* norm_q, const Bf16* norm_k,
                              const float* cos, const float* sin, int rows,
                              int heads, int rotary_dim, float eps,
                              cudaStream_t s);

// ---- AdaLN modulation -----------------------------------------------------
void adaln_modulate_gather(Bf16* out, const Bf16* normed, const Bf16* table,
                           const int* indices, int rows, int dim,
                           cudaStream_t s);
void norm_out_modulate_bf16(Bf16* out, const Bf16* normed, const Bf16* table,
                            int rows, int dim, cudaStream_t s);
void adaln_modulate_chunk(Bf16* out, const Bf16* normed, const Bf16* table,
                          const int* indices, int rows, int dim,
                          int shift_chunk, int scale_chunk, cudaStream_t s);
void gated_residual_chunk(Bf16* residual, const Bf16* branch,
                          const Bf16* table, const int* indices, int rows,
                          int dim, int gate_chunk, cudaStream_t s);
void gated_residual_gather(Bf16* residual, const Bf16* branch,
                           const Bf16* gate_table, const int* indices,
                           int rows, int dim, cudaStream_t s);
void scale_residual_bf16(Bf16* residual, const Bf16* branch,
                         const Bf16* scale, int rows, int dim,
                         cudaStream_t s);
void scale_residual_f32_bf16(float* residual, const Bf16* branch,
                             const float* scale, int rows, int dim,
                             cudaStream_t s);

// ---- RoPE -----------------------------------------------------------------
void rope_rotate_half_bf16(Bf16* x, const float* cos, const float* sin,
                           int rows, int heads, int head_dim, int rotary_dim,
                           cudaStream_t s);

// ---- attention & softmax --------------------------------------------------
void softmax_rows_f32_to_bf16(const float* scores, Bf16* probs, int total_rows,
                              int cols, bool causal, int seq_len,
                              cudaStream_t s);
void flash_attn_bf16(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                     int rows, int heads, int head_dim, bool causal,
                     cudaStream_t s);
void flash_attn_bf16_gqa(const Bf16* q, const Bf16* k, const Bf16* v,
                         Bf16* out, int rows, int heads, int kv_heads,
                         int head_dim, bool causal, cudaStream_t s);

// ---- random ---------------------------------------------------------------
void randn_f32_philox(float* out, uint64_t seed, size_t n, cudaStream_t s);

// Gather embedding rows: out[i*dim + j] = table[ids[i]*dim + j].
void gather_embed_bf16(Bf16* out, const Bf16* table, const int* ids,
                       int n, int dim, cudaStream_t s);

// Scheduler velocity Euler step in F32: x += (sigma - sigma_next) * v.
void euler_velocity_step_f32(float* x, const float* v, float delta, int n,
                             cudaStream_t s);
// Latent de-normalization per channel: z = z * std[c] + mean[c].
void latent_denorm_f32(float* z, const float* mean, const float* stdv,
                       int channels, int spatial, cudaStream_t s);
// Patch (1,2,2) pack/unpack between CHW [C,lh,lw] and rows [gh*gw, C*4].
void patchify_2x2_f32(const float* chw, float* rows, int c, int lh, int lw,
                      cudaStream_t s);
void unpatchify_2x2_f32(const float* rows, float* chw, int c, int lh, int lw,
                        cudaStream_t s);

}  // namespace umminfer::h3
