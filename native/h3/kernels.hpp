// SPDX-License-Identifier: Apache-2.0
// Element-wise, norm, RoPE, fused AdaLN/QK-norm and attention kernels for H3.
#pragma once

#include "device.hpp"
#include "h3_hotload.hpp"

#include <cuda_runtime.h>

namespace umminfer::h3 {

// ---- P3b .cubin live hot-reload dispatch hooks ----------------------------
// Single-GPU fast path (zero cudaGetDevice overhead) and multi-GPU TP=2 slot.
void set_hot_dit_table(const HotDitTable* table);
void set_hot_dit_table_for_device(int device, const HotDitTable* table);
void clear_hot_dit_tables();
const HotDitTable* get_hot_dit_table();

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
// Fused Diffusers SwiGLU + 1x128 blockwise FP8 E4M3 quantization (zero BF16
// intermediate round-trip!): writes fp8_out[rows_pad, ffn_dim] and
// scales_km[ffn_dim/128, rows_pad] in exact cuBLASLt VEC128_32F layout.
void swiglu_fused_to_fp8_blk128(const Bf16* fused, Fp8* fp8_out,
                                float* scales_km, int rows, int rows_pad,
                                int ffn_dim, cudaStream_t s);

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
// Per-row FP8 W8A16 & 128x128 blockwise FP8 weight quantizers + AdaLN GEMV.
void quantize_bf16_to_fp8_rowwise_h3(const Bf16* w, Fp8* w_fp8,
                                     float* row_scales, int n_out, int k,
                                     cudaStream_t s);
void quantize_bf16_to_fp8_blk128_h3(const Bf16* w, Fp8* w_fp8,
                                    float* blk_scales_nk, int n_out, int k,
                                    cudaStream_t s);
void compute_max_tag_i32(const int* tags, int n, int* max_tag_out,
                         cudaStream_t s);
// Persistent Hopper per-row FP8 E4M3 W8A16 AdaLN GEMV (m=1) using hardware
// cvt.f16x2.e4m3x2 + __hfma2 SIMD, fused BF16 bias, and active-modality count.
void adaln_gemv_fp8_w8a16_bias(const Fp8* w_fp8, const float* row_scales,
                               const Bf16* bias, const Bf16* x,
                               const int* max_tag_dev, Bf16* out,
                               int rows_per_modality, int k, int sm_count,
                               cudaStream_t s);
// Fused RMSNorm (PyTorch FP32 gamma) + AdaLN modulation (BF16 out):
void rms_norm_adaln_chunk_bf16(const Bf16* x, const Bf16* w, const Bf16* table,
                               const int* indices, Bf16* out, int rows, int dim,
                               int shift_chunk, int scale_chunk, float eps,
                               cudaStream_t s);
// Fused gated_residual (in-place on x) + RMSNorm + AdaLN modulation (BF16 out):
void gated_residual_rms_norm_adaln_bf16(Bf16* x, const Bf16* branch,
                                        const Bf16* w, const Bf16* table,
                                        const int* indices, Bf16* out, int rows,
                                        int dim, int gate_chunk,
                                        int shift_chunk, int scale_chunk,
                                        float eps, cudaStream_t s);
// 1-pass zero-barrier warp-local 1x128 blockwise BF16 -> FP8 quantizer
// (writes fp8_out[rows_pad, cols] and scales_km[cols/128, rows_pad]).
void quantize_fp8_blk128_bf16(const Bf16* src, Fp8* fp8_out, float* scales_km,
                              int rows, int rows_pad, int cols, cudaStream_t s);
// 1-pass zero-barrier fused RMSNorm + AdaLN + 1x128 blockwise FP8 quantizer
// (zero intermediate BF16 write/read, zero grid barrier!).
void rms_norm_adaln_to_fp8_blk128(const Bf16* x, const Bf16* w,
                                  const Bf16* table, const int* indices,
                                  Fp8* fp8_out, float* scales_km, int rows,
                                  int rows_pad, int dim, int shift_chunk,
                                  int scale_chunk, float eps, cudaStream_t s);
// 1-pass zero-barrier fused gated_residual + RMSNorm + AdaLN + 1x128 FP8 quant!
// Supports distinct gate_table (e.g. previous layer's AdaLN) and table (current
// layer's AdaLN) for cross-layer fusion when gate_table != nullptr.
void gated_residual_rms_norm_adaln_to_fp8_blk128(
    Bf16* x, const Bf16* branch, const Bf16* w, const Bf16* table,
    const int* indices, Fp8* fp8_out, float* scales_km, int rows, int rows_pad,
    int dim, int gate_chunk, int shift_chunk, int scale_chunk, float eps,
    cudaStream_t s, const Bf16* gate_table = nullptr);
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
// ---- Fused Batched VAE Hopper kernels -------------------------------------
// Fused split of batched VAE QKV [batch*seq, 3*D] -> q, k, v [batch*seq, D]
// with inline no-affine RMSNorm (head_dim=64) + 2D RoPE (rotary_dim=32).
void vae_split_qkv_norm_rope_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                                  const float* cos, const float* sin,
                                  int batch, int seq, int heads, int rotary_dim,
                                  float eps, cudaStream_t s);
// Fused F32 scaled residual add (in-place on residual) + F32->BF16 RMSNorm.
void vae_scale_res_rms_norm_f32_to_bf16(float* residual, const Bf16* branch,
                                        const float* scale,
                                        const float* norm_w, Bf16* out,
                                        int rows, int dim, float eps,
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
// Hopper SM90 Tensor Core MMA FlashAttention-2 (Br=64, Bc=64, D in {64, 128},
// register-resident Q, double-buffered cp.async K/V, zero SMEM S->P handoff,
// batched across `batch` independent sequences of length `rows`).
void flash_attn_mma_bf16(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                         int batch, int rows, int heads, int head_dim,
                         bool causal, cudaStream_t s);
// Hopper SM90a WGMMA FlashAttention-3 (D=128, non-causal) with fused 1x128
// blockwise FP8 E4M3 quantization epilogue (zero BF16 round-trip to O_proj!).
void flash_attn_mma_bf16_to_fp8_blk128(const Bf16* q, const Bf16* k,
                                       const Bf16* v, Fp8* fp8_out,
                                       float* scales_km, int rows, int rows_pad,
                                       int heads, cudaStream_t s);

// ---- Dual-GPU NVLink Tensor-Parallel (TP=2) Hopper kernels ----------------
void tp2_increment_epoch(uint32_t* epoch_dev, cudaStream_t s);
void tp2_nvlink_barrier(uint32_t* my_slots, uint32_t* peer_slots,
                        const uint32_t* epoch_dev, int slot, cudaStream_t s);
// Sharded per-row FP8 W8A16 AdaLN GEMV (3*H rows/modality per rank) that
// writes its half to both local_out and peer_out directly over NVLink P2P.
void adaln_gemv_fp8_w8a16_bias_tp2(const Fp8* w_fp8, const float* row_scales,
                                   const Bf16* bias, const Bf16* x,
                                   const int* max_tag_dev, Bf16* local_out,
                                   Bf16* peer_out, int rank,
                                   int rows_per_modality_local, int k,
                                   int sm_count, cudaStream_t s);
// L2-coherent (__ldcg) RMSNorm + AdaLN + 1x128 FP8 quant (reads peer-written
// AdaLN chunks coherently across NVLink).
void rms_norm_adaln_to_fp8_blk128_tp2(const Bf16* x, const Bf16* w,
                                      const Bf16* table, const int* indices,
                                      Fp8* fp8_out, float* scales_km, int rows,
                                      int rows_pad, int dim, int shift_chunk,
                                      int scale_chunk, float eps,
                                      cudaStream_t s);
// Fused NVLink P2P AllReduce (BF16 branch_local + branch_peer) +
// gated_residual + RMSNorm + AdaLN + 1x128 FP8 quant in one single pass.
void gated_residual_tp2_rms_norm_adaln_to_fp8_blk128(
    Bf16* x, const Bf16* branch_local, const Bf16* branch_peer, const Bf16* w,
    const Bf16* table, const int* indices, Fp8* fp8_out, float* scales_km,
    int rows, int rows_pad, int dim, int gate_chunk, int shift_chunk,
    int scale_chunk, float eps, cudaStream_t s,
    const Bf16* gate_table = nullptr);
// Fused NVLink P2P AllReduce (BF16 branch_local + branch_peer) + gated_residual.
void gated_residual_chunk_tp2(Bf16* residual, const Bf16* branch_local,
                              const Bf16* branch_peer, const Bf16* table,
                              const int* indices, int rows, int dim,
                              int gate_chunk, cudaStream_t s);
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
