// SPDX-License-Identifier: Apache-2.0
// Device primitives for the Inkling-2-Mini engine. Accumulation is FP32 with
// explicit BF16 round-trips at the points the HF reference rounds, so parity
// holds even though weights stay quantized on device.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "inkling2_hotload.hpp"

namespace umminfer::inkling2 {

// Register/clear the active P3b hot-reloaded decode kernel dispatch table.
void set_hot_decode_table(const HotDecodeTable* table) noexcept;

using dev_bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf_to_f(dev_bf16 v) {
  return __bfloat162float(v);
}
__device__ __forceinline__ dev_bf16 f_to_bf(float v) {
  return __float2bfloat16(v);
}

// Decode 2 packed E2M1 NVFP4 nibbles (bits 3:0 = lo, bits 7:4 = hi) into
// raw half2 {e2m1(lo), e2m1(hi)} * 2^-14 in 6 integer instructions (zero LUT,
// zero FP multiply!). Caller folds 2^+14 (or 2^+7 with 128x x-prescale) into
// the per-expert outer scale for free.
__device__ __forceinline__ __half2 e2m1x2_to_raw_half2(uint32_t byte2) {
  const uint32_t s = (byte2 & 0x0Fu) | ((byte2 & 0xF0u) << 12);
  const uint32_t bits =
      ((s & 0x00070007u) << 9) | ((s & 0x00080008u) << 12);
  return *reinterpret_cast<const __half2*>(&bits);
}

// Native Hopper SM90 hardware conversion: 2 x FP8 E4M3FN bytes -> half2 in 1 cycle.
__device__ __forceinline__ __half2 e4m3x2_to_half2(uint16_t raw2) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
  return __half2(h);
}

__device__ __forceinline__ float decode_e4m3_device(uint8_t b) {
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  if (exp == 0) {
    const float v = static_cast<float>(mant) * (1.0f / 512.0f);
    return (b & 0x80u) ? -v : v;
  }
  const uint32_t bits =
      (static_cast<uint32_t>(b & 0x80u) << 24) | ((exp + 120u) << 23) |
      (mant << 20);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue8m0_device(uint8_t s) {
  if (s == 0) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

#define INK_CUDA_CHECK(expr)                                       \
  do {                                                             \
    cudaError_t err__ = (expr);                                    \
    if (err__ != cudaSuccess) {                                    \
      throw std::runtime_error(std::string("CUDA error: ") +       \
                               cudaGetErrorString(err__) + " @ " + \
                               __FILE__ + ":" +                     \
                               std::to_string(__LINE__));          \
    }                                                              \
  } while (0)

#define INK_CUBLAS_CHECK(expr)                                     \
  do {                                                             \
    cublasStatus_t st__ = (expr);                                  \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                           \
      throw std::runtime_error(std::string("cuBLAS error: ") +     \
                               std::to_string(static_cast<int>(st__)) + \
                               " @ " + __FILE__ + ":" +            \
                               std::to_string(__LINE__));          \
    }                                                              \
  } while (0)

// ---- Embeddings & Norms ---------------------------------------------------

// Gather embed[ids[t]] and apply embed_norm (RMSNorm eps=1e-6) -> BF16 [m, n].
void launch_embed_norm(const int* ids, const dev_bf16* embed,
                       const dev_bf16* gamma, dev_bf16* out, int m, int n,
                       cudaStream_t st, float eps = 1e-6f);

// Scatter BF16 vision embeddings [num_tokens, n] into dst[positions[i], :]
// after text embed_norm (matching HF Inkling2LoopModel masked_scatter order).
void launch_scatter_embeddings_bf16(const dev_bf16* src_embeds,
                                    const int* positions, dev_bf16* dst,
                                    int num_tokens, int n, cudaStream_t st);

// y = RMSNorm(x) * gamma, BF16 in -> BF16 out.
void launch_rmsnorm(const dev_bf16* x, const dev_bf16* gamma, dev_bf16* y,
                    int m, int n, cudaStream_t st, float eps = 1e-6f);

// y = RMSNorm(x) * gamma, FP32 in -> BF16 out.
void launch_rmsnorm_f32_to_bf16(const float* x, const dev_bf16* gamma,
                                dev_bf16* y, int m, int n, cudaStream_t st,
                                float eps = 1e-6f);

// Parameterless RMSNorm (gamma = 1), fp32 in/out.

// Per-head unweighted RMSNorm over last d dims, BF16 in/out (for V).
void launch_head_rmsnorm(const dev_bf16* x, dev_bf16* out, int total_rows,
                         int d, cudaStream_t st, float eps = 1e-6f);

// Per-head weighted RMSNorm over last d dims, BF16 in/out (for MTP q/k norm).
void launch_head_rmsnorm_weighted(const dev_bf16* x, const dev_bf16* gamma,
                                  dev_bf16* out, int total_rows, int d,
                                  cudaStream_t st, float eps = 1e-6f);

// ---- Linear Projections (Vectorized Warp-GEMV for m==1, cuBLAS for m>1) ---

void launch_linear_bf16(cublasHandle_t cublas, const dev_bf16* x,
                        const dev_bf16* w, dev_bf16* out, int m, int in_n,
                        int out_n, cudaStream_t st);

void launch_linear_bf16_f32out(cublasHandle_t cublas, const dev_bf16* x,
                               const dev_bf16* w, float* out, int m, int in_n,
                               int out_n, cudaStream_t st);

// Legacy direct entrypoints (kept for compatibility).
void launch_gemv_bf16(const dev_bf16* x, const dev_bf16* w, dev_bf16* out,
                      int m, int in_n, int out_n, cudaStream_t st);
void launch_gemv_bf16_f32out(const dev_bf16* x, const dev_bf16* w, float* out,
                             int m, int in_n, int out_n, cudaStream_t st);

// ---- Elementwise & Residual Helpers ---------------------------------------

void launch_bf16_to_f32(const dev_bf16* x, float* out, int n, cudaStream_t st);
// out_f32 = a_bf16 + b_bf16 (FP32)
void launch_add_bf16_to_f32(const dev_bf16* a, const dev_bf16* b, float* out,
                            int n, cudaStream_t st);
// out_bf16 = bf16(a_f32 + b_bf16)
void launch_add_f32_bf16_to_bf16(const float* a, const dev_bf16* b,
                                 dev_bf16* out, int n, cudaStream_t st);
// out_bf16 = bf16(a_bf16 + b_bf16)
void launch_add_bf16(const dev_bf16* a, const dev_bf16* b, dev_bf16* out,
                     int n, cudaStream_t st);
void launch_silu_mul_bf16(const dev_bf16* gate, const dev_bf16* up,
                          dev_bf16* out, int n, cudaStream_t st);
// out_bf16 = bf16(attn_out.float() * sigmoid(gate_raw.float()))
// tanh(x/c)*c softcap in place, fp32.
void launch_softcap_f32(float* x, int n, float cap, cudaStream_t st);

// Fast two-stage argmax over [n] FP32 -> single int32 on device (small-id tie break).

// Fast two-stage batched argmax over [batch_m, n] FP32 -> [batch_m] int32 on device.
// Requires part_val/part_idx capacity >= batch_m * 256.
void launch_argmax_f32_batched(const float* logits, float* part_val,
                               int* part_idx, int* out_idx, int batch_m, int n,
                               cudaStream_t st);

// Fused Unembed [V, H] + softcap(cap) + fast argmax (m == 1).
// If logits_out != nullptr, writes softcapped logits_out[V]; if nullptr,
// skips global logit writes & tanhf for maximum greedy decode speed.
void launch_unembed_softcap_argmax_m1(
    const dev_bf16* h, const dev_bf16* unembed_w, float* logits_out,
    float* partial_val, int* partial_idx, int* out_idx, int H, int V,
    float cap, int num_sms, cudaStream_t st);

// Row-wise FP8 E4M3 quantization / dequantization for dense weight matrices.
void launch_quantize_bf16_to_fp8_rowwise(const dev_bf16* src, uint8_t* dst_fp8,
                                         float* dst_scale, int rows, int cols,
                                         cudaStream_t st);

// Row-wise Biased-INT8 (u8 = round(w/scale) + 128, 7-bit mantissa precision)
// quantization / dequantization for high-accuracy W8A16 dense projections.
void launch_quantize_bf16_to_u8_rowwise(const dev_bf16* src, uint8_t* dst_u8,
                                        float* dst_scale, int rows, int cols,
                                        cudaStream_t st);
void launch_dequant_u8_rowwise_to_bf16(const uint8_t* src_u8,
                                       const float* src_scale, dev_bf16* dst,
                                       int rows, int cols, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 fused unembed + softcap + argmax (m == 1).
void launch_unembed_softcap_argmax_fp8_m1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int* out_idx,
    int H, int V, float cap, int num_sms, cudaStream_t st);

// Wave 134: Stage-1 only (returns nblocks) for vocab-sharded TP cross-rank argmax.
int launch_unembed_softcap_fp8_m1_stage1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int H, int V,
    float cap, int num_sms, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 batched unembed (2 <= m <= 8) + softcap + argmax.
void launch_unembed_softcap_argmax_fp8_batched(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int* out_idx,
    int m, int H, int V, float cap, cudaStream_t st);

// Wave 134: Stage-1 only (returns nblocks) for vocab-sharded TP cross-rank argmax (2 <= m <= 8).
int launch_unembed_softcap_fp8_batched_stage1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int m, int H,
    int V, float cap, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 batched unembed -> BF16 [m, V] (for MTP draft z_base, m <= 8).
void launch_unembed_fp8_bf16out_batched(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    dev_bf16* out_bf16, int m, int H, int V, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 batched linear (2 <= m <= 8) -> BF16 [m, out_n].
void launch_linear_fp8_m8(const dev_bf16* x, const uint8_t* w_fp8,
                          const float* w_scale, dev_bf16* out, int m, int in_n,
                          int out_n, cudaStream_t st);

// Fused Q+K+V+Gate+Rel (8576 rows) SM90 Tensor Core FP8 W8A16 for MTP m=2..8.
void launch_fused_qkv_gate_rel_fp8_m8(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    dev_bf16* q_out, dev_bf16* k_out, dev_bf16* v_out, dev_bf16* gate_out,
    dev_bf16* rel_out, int m, cudaStream_t st);

// Fused Q + K + V + Gate + Rel + Sink (+ optional K/V dyn_sconv_proj) GEMV (m == 1).
void launch_fused_qkv_gate_rel_sink_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const dev_bf16* wq, const dev_bf16* wk, const dev_bf16* wv,
    const dev_bf16* wgate, const dev_bf16* wrel, const dev_bf16* wsink,
    const dev_bf16* k_sconv_proj, const dev_bf16* v_sconv_proj,
    dev_bf16* q_out, dev_bf16* k_out, dev_bf16* v_out, dev_bf16* gate_out,
    dev_bf16* rel_out, dev_bf16* sink_out, dev_bf16* dyn_wk_out,
    dev_bf16* dyn_wv_out, bool is_full, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 fused QKV+Gate+Rel+Sink (+BF16 sink/dyn_sconv) (m == 1).
void launch_fused_qkv_gate_rel_sink_fp8_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const dev_bf16* wsink, const dev_bf16* k_sconv_proj,
    const dev_bf16* v_sconv_proj, dev_bf16* q_out, dev_bf16* k_out,
    dev_bf16* v_out, dev_bf16* gate_out, dev_bf16* rel_out, dev_bf16* sink_out,
    dev_bf16* dyn_wk_out, dev_bf16* dyn_wv_out, bool is_full, cudaStream_t st);

// Wave 134: Head-sharded TP=2/TP=4 W8A8 __dp4a QKV+Gate+Rel+Sink (+dyn_sconv) (m == 1).
void launch_fused_qkv_gate_rel_sink_fp8_tp_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const dev_bf16* wsink, const dev_bf16* k_sconv_proj,
    const dev_bf16* v_sconv_proj, dev_bf16* q_out, dev_bf16* k_out,
    dev_bf16* v_out, dev_bf16* gate_out, dev_bf16* rel_out, dev_bf16* sink_out,
    dev_bf16* dyn_wk_out, dev_bf16* dyn_wv_out, bool is_full, int q_heads,
    int kv_heads, cudaStream_t st);

// Fused Q(scaled_l2_clip+log_scale) + K(sconv+l2_clip+paged_kv_write) +
// V(sconv+head_rmsnorm+paged_kv_write) + Rel(scaled_l2_clip+log_scale) in 1 launch (m == 1).
// Indexed via block_table[(pos & kv_ring_mask) >> 4] (16 tokens/page).
void launch_fused_qkv_rel_post_kvwrite_m1(
    dev_bf16* q_buf, const dev_bf16* q_clip_scale,
    const dev_bf16* k_buf, const dev_bf16* k_sconv, const dev_bf16* dyn_wk,
    float* conv_k, dev_bf16* k_pool,
    const dev_bf16* v_buf, const dev_bf16* v_sconv, const dev_bf16* dyn_wv,
    float* conv_v, dev_bf16* v_pool,
    dev_bf16* rel_buf, const dev_bf16* rel_clip_scale,
    const int* d_pos, const int32_t* block_table, bool is_full, float qk_thr,
    float rel_thr, float log_alpha, int log_floor, cudaStream_t st,
    int kv_ring_mask = 0, int q_heads = 24, int kv_heads = 8);

// FP8 E4M3 Paged KV cache variant of fused_qkv_rel_post_kvwrite_m1.
void launch_fused_qkv_rel_post_kvwrite_fp8_m1(
    dev_bf16* q_buf, const dev_bf16* q_clip_scale,
    const dev_bf16* k_buf, const dev_bf16* k_sconv, const dev_bf16* dyn_wk,
    float* conv_k, uint8_t* k_pool_fp8, float* k_scale_pool,
    const dev_bf16* v_buf, const dev_bf16* v_sconv, const dev_bf16* dyn_wv,
    float* conv_v, uint8_t* v_pool_fp8, float* v_scale_pool,
    dev_bf16* rel_buf, const dev_bf16* rel_clip_scale,
    const int* d_pos, const int32_t* block_table, bool is_full, float qk_thr,
    float rel_thr, float log_alpha, int log_floor, cudaStream_t st,
    int kv_ring_mask = 0, int q_heads = 24, int kv_heads = 8);

// Fused wo [2304, 3072] GEMV + attn_sconv + residual (+ optional bs_buf copy) (m == 1).
// Expects attn_out already sigmoid-gated by attention_kernel epilogue!
void launch_fused_wo_sconv_res_m1(
    const dev_bf16* gated_attn_out, const dev_bf16* wo,
    const dev_bf16* attn_sconv, float* conv_attn, const dev_bf16* h_cur,
    float* residual_f32, dev_bf16* bs_dst_or_null, cudaStream_t st);

// Row-wise FP8 E4M3 W8A16 variant of fused_wo_sconv_res_m1.
void launch_fused_wo_sconv_res_fp8_m1(
    const dev_bf16* gated_attn_out, const uint8_t* wo_fp8,
    const float* wo_scale, const dev_bf16* attn_sconv, float* conv_attn,
    const dev_bf16* h_cur, float* residual_f32, dev_bf16* bs_dst_or_null,
    cudaStream_t st);

// Wave 134: Column-sharded Wo [2304, q_width] W8A8 __dp4a -> FP32 partial [2304] (m == 1).
void launch_wo_fp8_tp_partial_m1(
    const dev_bf16* gated_attn_out, const uint8_t* wo_u8,
    const float* wo_scale, float* out_f32, int q_width, cudaStream_t st);

// ---- Attention Residual & Loop Message Gate -------------------------------

// Fused AR_R over K block_states ([K, m, H] BF16, stride = bs_stride floats/bf16
// between blocks) + 1 partial state ([m, H], BF16 if partial_is_bf16 else FP32).
// queries: [R, H] FP32. Writes out: [R, m, H] FP32.
void launch_attn_res(const dev_bf16* bs_base, int bs_stride_elems, int K,
                     const void* partial, bool partial_is_bf16,
                     const float* queries, float* out, int R, int m, int H,
                     cudaStream_t st);

// Fused AR_R + RMSNorm (F32 -> BF16) for m >= 1, H == 2304 (eliminates separate
// rmsnorm_f32_to_bf16 launches and ar_out global memory round-trip!).
// For R==1: writes dst0 with gamma0. For R==3: writes dst0/1/2 with gamma0/1/2.
void launch_attn_res_rmsnorm_m1(
    const dev_bf16* bs_base, int bs_stride_elems, int K, const void* partial,
    bool partial_is_bf16, const float* queries, const dev_bf16* gamma0,
    const dev_bf16* gamma1, const dev_bf16* gamma2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, int R, cudaStream_t st, int m = 1);

// Fused parallel msg4 (R=4, K=1) + attention AR (R_attn=1 or 3, K=K_bs) in 1 launch (m == 1).
void launch_fused_msg4_and_attn_res_m1(
    const dev_bf16* prev_bs, const dev_bf16* h_prev, const float* msg_queries,
    float* msg4_out, const dev_bf16* bs_base, int bs_stride_elems, int K_bs,
    const dev_bf16* h_cur, const float* attn_queries, float* ar_out, int R_attn,
    cudaStream_t st);

// Batched barrier-free MessageGate + RMSNorm for 3 controllers (attn entry, m == 1).
void launch_batched_msg_gate_rmsnorm3_m1(
    const float* x0, const float* x1, const float* x2, const float* msg0,
    const float* msg1, const float* msg2, const dev_bf16* down0,
    const dev_bf16* forget0, const dev_bf16* gain0, const dev_bf16* down1,
    const dev_bf16* forget1, const dev_bf16* gain1, const dev_bf16* down2,
    const dev_bf16* forget2, const dev_bf16* gain2, const dev_bf16* norm0,
    const dev_bf16* norm1, const dev_bf16* norm2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, dev_bf16* cat_scratch,
    dev_bf16* g_rank_scratch, float* gate_out_scratch, cudaStream_t st);

// Wave 134 Opt D + Route A SM90 BF16 TensorCore MessageGate + RMSNorm for
// 1 <= m <= 8, C in {1, 3}. When g_rank_f32 != nullptr && m >= 2, uses Split-K
// mma.m16n8k16 BF16 TensorCore ctrl_down + TC msg_apply + hardware tanh.approx
// + Hopper PDL into RMSNorm.
void launch_batched_msg_gate_rmsnorm_m8(
    const float* x0, const float* x1, const float* x2, const float* msg0,
    const float* msg1, const float* msg2, const dev_bf16* down0,
    const dev_bf16* forget0, const dev_bf16* gain0, const dev_bf16* down1,
    const dev_bf16* forget1, const dev_bf16* gain1, const dev_bf16* down2,
    const dev_bf16* forget2, const dev_bf16* gain2, const dev_bf16* norm0,
    const dev_bf16* norm1, const dev_bf16* norm2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, dev_bf16* cat_scratch,
    dev_bf16* g_rank_scratch, float* gate_out_scratch, int m, int C,
    bool skip_norm_cat, cudaStream_t st, float* g_rank_f32 = nullptr);

// Route A: Fused AttnRes (R=1 or R=3, BF16 or FP32 partial) + batched
// unweighted RMSNorm+cat [C, m, 4608] + zero g_rank_f32 for 1 <= m <= 8.
void launch_attn_res_msg_norm_cat_m8(
    const dev_bf16* bs_base, int bs_stride_elems, int K, const void* partial,
    bool partial_is_bf16, const float* queries, const float* msg0,
    const float* msg1, const float* msg2, float* ar_out, dev_bf16* cat_out,
    float* g_rank_f32, int R, int C, int m, cudaStream_t st);

// Fused AR_1 (F32 partial) + msg_gate_norm_cat for MLP MessageGate (m == 1).
// Computes ar_out = AR_1(bs_buf, residual_f32, query) AND writes
// cat_out = concat(unweighted_rmsnorm(ar_out), unweighted_rmsnorm(msg)) in 1 launch.
void launch_attn_res_msg_norm_cat_m1(
    const dev_bf16* bs_base, int bs_stride_elems, int K,
    const float* partial_f32, const float* query, const float* msg,
    float* ar_out, dev_bf16* cat_out, cudaStream_t st);

// Step 1 of MessageGate: concat(unweighted_rmsnorm(x), unweighted_rmsnorm(msg))
// -> BF16 [m, 2*H].
void launch_msg_gate_norm_cat(const float* x, const float* msg,
                              dev_bf16* cat_out, int m, int H, cudaStream_t st);

// Step 3 of MessageGate: f = tanh(g @ W_forget^T), w = tanh(g @ W_gain^T),
// out = (1 - f) * x + w * msg. g is BF16 [m, rank] (cast to F32 inside),
// W_forget/W_gain are BF16 [H, rank] (cast to F32 inside).
void launch_msg_gate_apply(const float* x, const float* msg,
                           const dev_bf16* g_bf16, const dev_bf16* w_forget,
                           const dev_bf16* w_gain, float* out, int m, int H,
                           int rank, cudaStream_t st);

// ---- L2 Clip & Log Scale --------------------------------------------------

void launch_scaled_l2_clip(const dev_bf16* x, const dev_bf16* scale,
                           dev_bf16* out, int m, int heads, int d, float thr,
                           cudaStream_t st);
void launch_l2_clip(const dev_bf16* x, dev_bf16* out, int m, int heads, int d,
                    float thr, cudaStream_t st);
void launch_log_scale(const dev_bf16* x, dev_bf16* out, const int* positions,
                      int m, int heads, int d, float alpha, int floor,
                      cudaStream_t st);
// Device-scalar position variant reading base position from *d_pos (CUDA Graph, m >= 1).
void launch_log_scale_devpos(const dev_bf16* x, dev_bf16* out,
                             const int* d_pos, int heads, int d, float alpha,
                             int floor, cudaStream_t st, int m = 1);

// ---- Short Convolutions (k=4, Static & Dynamic) ---------------------------

// Static depthwise causal conv (k=4):
// x: [m, C] BF16, weight: [C, 4] BF16 (j=3 is current token),
// conv_state: [C, 4] FP32 (in/out), out: [m, C] BF16.
// If state_snaps != nullptr, writes per-step post-state [m, C, 4] for MTP rollback.
// out = bf16((conv(x) + x) / sqrt(5)).
void launch_static_sconv4(const dev_bf16* x, const dev_bf16* weight,
                          float* conv_state, dev_bf16* out, int m, int C,
                          cudaStream_t st, float* state_snaps = nullptr);

// Dynamic depthwise causal conv (k=4, full-attn K/V):
// x: [m, 1024] BF16, dyn_w: [m, 8, 4] BF16 (from dyn_in @ weight_proj^T),
// static_w: [4, 1024] BF16 (lag=0 is current token),
// conv_state: [1024, 4] FP32 (in/out), out: [m, 1024] BF16.
// out = bf16((conv(x) + x) / 3.0f).
void launch_dynamic_sconv4(const dev_bf16* x, const dev_bf16* dyn_w,
                           const dev_bf16* static_w, float* conv_state,
                           dev_bf16* out, int m, int heads, int head_dim,
                           cudaStream_t st, float* state_snaps = nullptr);

// ---- KV Cache & Self-Attention (Sliding + Full, RelBias + Sink) -----------

// Write k,v [m, 8, 128] BF16 into paged pool via block_table (16 tokens/page).
void launch_kv_write(const dev_bf16* k, const dev_bf16* v, dev_bf16* k_pool,
                     dev_bf16* v_pool, const int32_t* block_table,
                     int start_pos, int m, int kv_heads, int head_dim,
                     cudaStream_t st, int kv_ring_mask = 0);

// Device-scalar paged KV write reading base position from *d_pos (CUDA Graph).
// If k_backup/v_backup != nullptr (SWA ring MTP m=8 verify), saves prior m
// ring slots before overwriting so rollback restores them exactly.
void launch_kv_write_devpos(const dev_bf16* k, const dev_bf16* v,
                            dev_bf16* k_pool, dev_bf16* v_pool,
                            const int* d_pos, const int32_t* block_table,
                            int kv_heads, int head_dim, cudaStream_t st,
                            int m = 1, int kv_ring_mask = 0,
                            dev_bf16* k_backup = nullptr,
                            dev_bf16* v_backup = nullptr);

// Single-tensor modular ring write for MTP ctx K or V [m, 1024] BF16.
void launch_kv_write_ring_single(const dev_bf16* src, dev_bf16* cache,
                                 int start_pos, int m, int width,
                                 int kv_ring_mask, cudaStream_t st);

// FP8 E4M3 Paged KV cache writes (per-head FP32 scale, block_table, ring mask).
void launch_kv_write_fp8(const dev_bf16* k, const dev_bf16* v,
                         uint8_t* k_pool_fp8, float* k_scale_pool,
                         uint8_t* v_pool_fp8, float* v_scale_pool,
                         const int32_t* block_table, int start_pos, int m,
                         int kv_heads, int head_dim, cudaStream_t st,
                         int kv_ring_mask = 0);

void launch_kv_write_devpos_fp8(
    const dev_bf16* k, const dev_bf16* v, uint8_t* k_pool_fp8,
    float* k_scale_pool, uint8_t* v_pool_fp8, float* v_scale_pool,
    const int* d_pos, const int32_t* block_table, int kv_heads, int head_dim,
    cudaStream_t st, int m = 1, int kv_ring_mask = 0,
    uint8_t* k_backup_fp8 = nullptr, float* k_scale_backup = nullptr,
    uint8_t* v_backup_fp8 = nullptr, float* v_scale_backup = nullptr);

// PagedAttention (16 tokens/page via block_table) with SWA circular ring,
// on-the-fly relative position bias, attention sinks, fused sigmoid gate, and
// optional k_new/v_new for wrapping prefill / MTP verify before overwrite.
void launch_attention(const dev_bf16* q, const dev_bf16* k_pool,
                      const dev_bf16* v_pool, const int32_t* block_table,
                      const dev_bf16* rel_s, const dev_bf16* rel_proj_t,
                      const dev_bf16* sinks, dev_bf16* out, int m,
                      int start_pos, const int* d_pos, bool is_sliding,
                      int swa_window, int rel_extent, cudaStream_t st,
                      const dev_bf16* gate_raw_or_null = nullptr,
                      int kv_ring_mask = 0, const dev_bf16* k_new = nullptr,
                      const dev_bf16* v_new = nullptr, int q_heads = 24,
                      int kv_heads = 8, float* split_acc = nullptr,
                      float* split_ml = nullptr);

// FP8 E4M3 PagedAttention (on-the-fly SM90 e4m3x2_to_half2 dequant).
void launch_attention_fp8(const dev_bf16* q, const uint8_t* k_pool_fp8,
                          const float* k_scale_pool, const uint8_t* v_pool_fp8,
                          const float* v_scale_pool, const int32_t* block_table,
                          const dev_bf16* rel_s, const dev_bf16* rel_proj_t,
                          const dev_bf16* sinks, dev_bf16* out, int m,
                          int start_pos, const int* d_pos, bool is_sliding,
                          int swa_window, int rel_extent, cudaStream_t st,
                          const dev_bf16* gate_raw_or_null = nullptr,
                          int kv_ring_mask = 0,
                          const dev_bf16* k_new_bf16 = nullptr,
                          const dev_bf16* v_new_bf16 = nullptr,
                          int q_heads = 24, int kv_heads = 8);

// Flash-Decoding Split-KV (16 splits x q_heads) for m == 1
// PagedAttention (BF16 & FP8 E4M3). CUDA-Graph safe via device *d_pos.
void launch_attention_splitkv_m1(
    const dev_bf16* q, const dev_bf16* k_pool, const dev_bf16* v_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, const int* d_pos,
    bool is_sliding, int swa_window, int rel_extent, int kv_ring_mask,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads = 24,
    int kv_heads = 8);

// Wave 135: Split-KV + M-batched KV-reuse PagedAttention for 2 <= m <= 8
// (loads each K/V token ONCE for all m tokens across n_splits SMs + PDL!).
void launch_attention_splitkv_m8(
    const dev_bf16* q, const dev_bf16* k_pool, const dev_bf16* v_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, int m, int start_pos,
    const int* d_pos, bool is_sliding, int swa_window, int rel_extent,
    int kv_ring_mask, const dev_bf16* k_new, const dev_bf16* v_new,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads = 24,
    int kv_heads = 8);

void launch_attention_fp8_splitkv_m1(
    const dev_bf16* q, const uint8_t* k_pool_fp8, const float* k_scale_pool,
    const uint8_t* v_pool_fp8, const float* v_scale_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, const int* d_pos,
    bool is_sliding, int swa_window, int rel_extent, int kv_ring_mask,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads = 24,
    int kv_heads = 8);

// ---- MoE Router + Quantized NVFP4/MXFP8 Split-K Experts -------------------

// Router top-k from precomputed FP32 logits [m, E]:
// sigmoid(logits), top-K of (scores + bias), normalize raw scores * route_scale.
void launch_router_topk_from_logits(const float* logits, const float* bias,
                                    int* topk_idx, float* topk_w, int m, int E,
                                    int K, float route_scale, cudaStream_t st);

// Wave 135 + Route A: 128-CTA BF16->F32 router GEMM for 2 <= m <= 8, with
// optional CTA #128 co-staging mlp_in into 36 KB L2-resident FP16 TC slabs
// (0.00 us extra latency!) and Hopper PDL launch_dependents into router_topk.
void launch_router_gemm_m8(const dev_bf16* mlp_in, const dev_bf16* router_w,
                           float* router_logits, int m, cudaStream_t st,
                           uint4* x_slabs_out = nullptr,
                           float* x_inv_out = nullptr);

// Fused W13 + SoftcappedSwiGLU (interleaved gate=2j, up=2j+1 on disk):
// x: [m, 2304] BF16, topk_idx: [m, 8] int32 -> inter: [m, 8, 1152] BF16.
void launch_moe_w13_swiglu_nvfp4(const dev_bf16* x, const int* topk_idx,
                                 const uint8_t* w13, const uint8_t* w13_scale,
                                 const float* w13_amax, const float* w13_denom,
                                 dev_bf16* inter, int m, cudaStream_t st);

void launch_moe_w13_swiglu_mxfp8(const dev_bf16* x, const int* topk_idx,
                                 const uint8_t* w13, const uint8_t* w13_scale,
                                 dev_bf16* inter, int m, cudaStream_t st);

// W2 Split-K across the 8 selected experts + deterministic FP32 reduce:
// inter: [m, 8, 1152] BF16, topk_idx: [m, 8], topk_w: [m, 8],
// scratch_partial: [m, 8, 2304] FP32 -> out: [m, 2304] BF16.
void launch_moe_w2_nvfp4(const dev_bf16* inter, const int* topk_idx,
                         const float* topk_w, const uint8_t* w2,
                         const uint8_t* w2_scale, const float* w2_amax,
                         const float* w2_denom, float* scratch_partial,
                         dev_bf16* out, int m, cudaStream_t st);

void launch_moe_w2_mxfp8(const dev_bf16* inter, const int* topk_idx,
                         const float* topk_w, const uint8_t* w2,
                         const uint8_t* w2_scale, float* scratch_partial,
                         dev_bf16* out, int m, cudaStream_t st);

// Full-occupancy Turbo MoE (m == 1): bank-conflict-free LDG.128 + lop3 NVFP4 / SM90 MXFP8
// with fused post-MLP static_sconv4 + residual add -> h_cur_out.
void launch_moe_turbo_nvfp4_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, const dev_bf16* mlp_sconv,
    float* conv_mlp, const float* residual_f32, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    dev_bf16* h_cur_out, float route_scale, cudaStream_t st);

void launch_moe_turbo_mxfp8_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, const dev_bf16* mlp_sconv, float* conv_mlp,
    const float* residual_f32, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    dev_bf16* h_cur_out, float route_scale, cudaStream_t st);

// Expert-Grouped Batched MoE (all m >= 2; compact device-built pair lists):
// Groups active experts on device so each unique expert loads w13/w2 from HBM3 ONCE.
// fuse_tail=true (m<=8) fuses moe_reduce_topk + static_sconv4 (optional snaps) +
// residual into h_cur_out; fuse_tail=false (large prefill) leaves the tail to the
// caller via launch_moe_reduce_topk + launch_static_sconv4 + residual add.
void launch_moe_reduce_topk(const float* partial, dev_bf16* out, int m,
                            cudaStream_t st);
void launch_moe_reduce_topk_f32(const float* partial, float* out_f32, int m,
                                cudaStream_t st);
void launch_moe_reduce_sconv_res(const float* partial,
                                 const dev_bf16* mlp_sconv, float* conv_mlp,
                                 float* conv_mlp_snap,
                                 const float* residual_f32, dev_bf16* h_cur_out,
                                 int m, cudaStream_t st);

// Wave 134: Expert-sharded Turbo MoE (m == 1, TP=2/TP=4 -> FP32 partial [2304]).
// Each rank executes k_count = 8 / world experts starting at k_base = rank * k_count.
void launch_moe_turbo_nvfp4_tp_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    float* out_f32, float route_scale, int k_base, int k_count,
    cudaStream_t st);

void launch_moe_turbo_mxfp8_tp_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    float* out_f32, float route_scale, int k_base, int k_count,
    cudaStream_t st);

// Wave 134: Expert-sharded Grouped MoE (m >= 2, TP=2/TP=4).
// Zeros moe_partial_scratch and fills only owned unique experts u = blockIdx.y*W + rank.
void launch_moe_grouped_nvfp4_tp(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, int* g_expert_id, int* g_cnt,
    int* g_off, int* g_pairs, int* g_num_uniq, dev_bf16* moe_inter_scratch,
    float* moe_partial_scratch, int m, int tp_rank, int tp_world,
    cudaStream_t st);

void launch_moe_grouped_mxfp8_tp(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, int* g_expert_id, int* g_cnt, int* g_off,
    int* g_pairs, int* g_num_uniq, dev_bf16* moe_inter_scratch,
    float* moe_partial_scratch, int m, int tp_rank, int tp_world,
    cudaStream_t st);

int launch_moe_grouping(const int* topk_idx, int* g_expert_id, int* g_cnt,
                        int* g_off, int* g_pairs, int* g_num_uniq, int m,
                        cudaStream_t st);

void launch_moe_grouped_nvfp4_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, const dev_bf16* mlp_sconv,
    float* conv_mlp, float* conv_mlp_snap, const float* residual_f32,
    int* g_expert_id, int* g_cnt, int* g_off, int* g_pairs, int* g_num_uniq,
    dev_bf16* moe_inter_scratch, float* moe_partial_scratch,
    dev_bf16* h_cur_out, int m, cudaStream_t st, bool fuse_tail = true);

void launch_moe_grouped_mxfp8_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, const dev_bf16* mlp_sconv, float* conv_mlp,
    float* conv_mlp_snap, const float* residual_f32, int* g_expert_id,
    int* g_cnt, int* g_off, int* g_pairs, int* g_num_uniq,
    dev_bf16* moe_inter_scratch, float* moe_partial_scratch,
    dev_bf16* h_cur_out, int m, cudaStream_t st, bool fuse_tail = true);

// W126-2: load-time exact NVFP4->BF16 (code*block_scale) expansion.
void launch_expand_nvfp4_prescaled_bf16(const uint8_t* pack,
                                         const uint8_t* scale, dev_bf16* out,
                                         int expert_rows, int packed_bytes,
                                         int scale_blocks, cudaStream_t st);

// W126-2: cuBLAS grouped TensorCore prefill MoE for m >= 32. Writes
// moe_partial_ in the flat-pair layout; the caller runs the reduce/sconv tail.
void launch_moe_grouped_bf16tc_nvfp4(
    cublasHandle_t cublas, const dev_bf16* mlp_in, const int* topk_idx,
    const float* topk_w, const dev_bf16* w13_ps, const float* w13_amax,
    const float* w13_denom, const dev_bf16* w2_ps, const float* w2_amax,
    const float* w2_denom, int* g_expert_id, int* g_cnt, int* g_off,
    int* g_pairs, int* g_num_uniq, dev_bf16* tc_gather, float* tc_y,
    dev_bf16* tc_inter, float* tc_z, float* moe_partial, int m, int total,
    cudaStream_t st);

// ---- MTP (3-Layer Markov DSpark) Primitives -------------------------------

// MixRMSNorm over 4 target taps:
// taps: [N, 4, H] BF16, alpha_row: [4] BF16 (pre-softmaxed), gamma: [H] BF16
// -> out: [N, H] BF16.
void launch_mtp_mix_rmsnorm(const dev_bf16* taps, const dev_bf16* alpha_row,
                            const dev_bf16* gamma, dev_bf16* out, int N, int H,
                            cudaStream_t st, float eps = 1e-6f);

// RoPE-Neox (half-split, theta=1e6) in-place on [m, heads, 128] BF16 at
// positions start_pos + mi.
void launch_rope_neox(dev_bf16* x, int m, int heads, int head_dim,
                      int start_pos, float theta, cudaStream_t st);

// Device-scalar RoPE: base position read from *d_base_pos (graph capturable).
void launch_rope_neox_devpos(dev_bf16* x, int m, int heads, int head_dim,
                             const int* d_base_pos, float theta,
                             cudaStream_t st);

// Replicate one mask row into `rows` token rows (replaces rows D2D copies).
void launch_mtp_fill_mask_rows(dev_bf16* dst, const dev_bf16* mask, int H,
                               int rows, cudaStream_t st);

// Graph-capturable MTP context mix/norm/write/accept helpers. All variable
// lengths and positions are device scalars (*d_commit / *d_anchor_pos /
// *d_ctx_len) so fixed grids replay correctly inside a CUDA graph.
void launch_mtp_mix_rmsnorm_devlen(const dev_bf16* taps,
                                   const dev_bf16* alpha_row,
                                   const dev_bf16* gamma, dev_bf16* out,
                                   int H, const int* d_commit,
                                   cudaStream_t st, float eps = 1e-6f);
void launch_mtp_mix_last_tap_devlen(const dev_bf16* taps,
                                    const dev_bf16* alpha_row,
                                    const dev_bf16* gamma, dev_bf16* out,
                                    int H, const int* d_commit,
                                    cudaStream_t st, float eps = 1e-6f);
void launch_head_rmsnorm_weighted_devlen(const dev_bf16* x,
                                          const dev_bf16* gamma,
                                          dev_bf16* out, int heads, int d,
                                          const int* d_commit,
                                          cudaStream_t st, float eps = 1e-6f);
void launch_mtp_ctx_write_devlen(const dev_bf16* src, dev_bf16* cache,
                                 const int* d_anchor_pos,
                                 const int* d_commit, int width,
                                 int ring_mask, cudaStream_t st);
void launch_dflash_verify_accept_update(
    const int* d_argmax, const int* d_ids, int* d_commit_len,
    int* d_out_tokens, int* d_mtp_ctx_len, const int* d_anchor_pos,
    cudaStream_t st, int max_drafts);

// Device-length rollback restores (graph capturable; no-op at full commit).
void launch_restore_conv_snaps_devlen(
    float* conv_k, const float* conv_k_snap, float* conv_v,
    const float* conv_v_snap, float* conv_attn, const float* conv_attn_snap,
    float* conv_mlp, const float* conv_mlp_snap, int total_slots,
    int block_size, int kv_width, int hidden, const int* d_commit_len,
    cudaStream_t st);
void launch_restore_swa_kv_backup_devlen(
    dev_bf16* k_pool, dev_bf16* v_pool, const dev_bf16* k_backup,
    const dev_bf16* v_backup, const int32_t* d_block_table,
    int block_table_stride, const int* d_swa_slots, int num_swa_slots,
    int block_size, int kv_width, int kv_ring_mask,
    const int* d_anchor_pos, const int* d_commit_len, cudaStream_t st);
void launch_restore_swa_kv_backup_fp8_devlen(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const uint8_t* k_backup_fp8,
    const float* k_scale_backup, const uint8_t* v_backup_fp8,
    const float* v_scale_backup, const int32_t* d_block_table,
    int block_table_stride, const int* d_swa_slots, int num_swa_slots,
    int block_size, int kv_heads, int head_dim, int kv_ring_mask,
    const int* d_anchor_pos, const int* d_commit_len, cudaStream_t st);

// Bidirectional block attention over [ctx_k[0..*d_ctx_len-1], self_k[0..m-1]]
// (m=8) with GQA 24/8, scale=1/sqrt(128), optional SWA window 1024 + ring mask.
void launch_mtp_block_attention(const dev_bf16* q, const dev_bf16* ctx_k,
                                const dev_bf16* ctx_v, const dev_bf16* self_k,
                                const dev_bf16* self_v, dev_bf16* out,
                                const int* d_ctx_len, int m,
                                bool is_sliding, int swa_window,
                                cudaStream_t st, int kv_ring_mask = 0);

// Markov RNN single step (b=1):
// x = cat([state_in(256), markov_w1[prev_id](256), hstep(2304), f_rnn(2304)])
// u = x @ rnn_w^T + rnn_b -> [768]; split g,c,o -> write state_out, latent_out.

// Zero-sync vectorized Markov RNN single step reading prev_id from device pointer.
void launch_markov_rnn_step_devid(
    const dev_bf16* state_in, dev_bf16* state_out, const int* d_prev_id,
    const dev_bf16* markov_w1, const dev_bf16* hstep, const dev_bf16* f_rnn,
    const dev_bf16* rnn_w, const dev_bf16* rnn_b, dev_bf16* latent_out, int R,
    int H, cudaStream_t st);

// Fused w_fold GEMV + combine(bfold, z_base) + softcap + 2-stage argmax -> *d_out_id.
void launch_markov_wfold_combine_softcap_argmax(
    const dev_bf16* latent, const dev_bf16* w_fold, const dev_bf16* z_base,
    const dev_bf16* bfold, float* logits_out, float* part_val, int* part_idx,
    int* d_out_id, int R, int V, float cap, cudaStream_t st);

// Final Markov draft logits + greedy argmax:
// l = softcap30(bf16(z_base + bf16(bfold + latent @ Wfold^T))) over V=200058.

// Wave 133: GPU-native PR #1 `visual_shared` (+ gate_vn / snorm_pow) scoring
// and physical PagedKV slot compaction kernels for continuous video/screen
// watching under a strict fixed KV budget.
//
// Scores `nprev` prior recent positions [prev_start, prev_start + nprev) using
// `n_queries` sampled queries from the newly appended frame (`q_recent` and
// optional `gate_recent`), reducing Q heads -> KV heads with softmax attention,
// optional `snorm_pow` recent-mass renormalization, and optional `gate_pow`.
// Output `out_kv_scores` has shape [kv_heads, nprev] (zero-initialized by caller).
void launch_visual_shared_score(
    const dev_bf16* q_recent, const dev_bf16* gate_recent,
    const dev_bf16* k_pool, const int32_t* slot_bt, int q_heads, int kv_heads,
    int head_dim, int n_queries, int prev_start, int nprev, float snorm_pow,
    float gate_pow, float* out_kv_scores, cudaStream_t st);

void launch_visual_shared_score_fp8(
    const dev_bf16* q_recent, const dev_bf16* gate_recent,
    const uint8_t* k_pool_fp8, const float* k_scale_pool,
    const int32_t* slot_bt, int q_heads, int kv_heads, int head_dim,
    int n_queries, int prev_start, int nprev, float snorm_pow, float gate_pow,
    float* out_kv_scores, cudaStream_t st);

// Computes per-head ||V[pos, h]||_2 for leaving positions [start_pos, start_pos + nf)
// into `out_vnorms` [kv_heads, nf] for PR #1 `vnorm_pow` weighting.
void launch_visual_shared_vnorms(
    const dev_bf16* v_pool, const int32_t* slot_bt, int kv_heads, int head_dim,
    int start_pos, int nf, float* out_vnorms, cudaStream_t st);

void launch_visual_shared_vnorms_fp8(
    const uint8_t* v_pool_fp8, const float* v_scale_pool,
    const int32_t* slot_bt, int kv_heads, int head_dim, int start_pos, int nf,
    float* out_vnorms, cudaStream_t st);

// Gathers `keep_count` KV rows specified by `d_keep_cols[0..keep_count-1]` from
// a full-attention slot (ring_mask=0) into contiguous scratch buffers and
// scatters them back into logical positions [0..keep_count-1].
void launch_kv_compact_full_slot(
    dev_bf16* k_pool, dev_bf16* v_pool, const int32_t* slot_bt,
    const int32_t* d_keep_cols, int keep_count, int kv_width,
    dev_bf16* k_scratch, dev_bf16* v_scratch, cudaStream_t st);

void launch_kv_compact_full_slot_fp8(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const int32_t* slot_bt, const int32_t* d_keep_cols,
    int keep_count, int kv_heads, int head_dim, uint8_t* k_scratch_fp8,
    float* k_scale_scratch, uint8_t* v_scratch_fp8, float* v_scale_scratch,
    cudaStream_t st);

// Re-indexes the active tail of a circular SWA slot when logical length shrinks
// from `old_len` to `new_len` so `(new_len - w + i) & ring_mask` holds the exact
// same KV vector previously at `(old_len - w + i) & ring_mask`.
void launch_kv_realign_swa_slot(
    dev_bf16* k_pool, dev_bf16* v_pool, const int32_t* slot_bt, int old_len,
    int new_len, int swa_window, int kv_ring_mask, int kv_width,
    dev_bf16* k_scratch, dev_bf16* v_scratch, cudaStream_t st);

void launch_kv_realign_swa_slot_fp8(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const int32_t* slot_bt, int old_len, int new_len,
    int swa_window, int kv_ring_mask, int kv_heads, int head_dim,
    uint8_t* k_scratch_fp8, float* k_scale_scratch, uint8_t* v_scratch_fp8,
    float* v_scale_scratch, cudaStream_t st);

// Wave 134: Compact/realign flat (non-paged) MTP ctx KV buffers so
// stream_visual_query can run lossless MTP speculative decoding over compacted
// visual memory!
void launch_flat_kv_compact_bf16(dev_bf16* kv_buf, const int32_t* d_keep_cols,
                                 int keep_count, int width,
                                 dev_bf16* scratch, cudaStream_t st);
void launch_flat_kv_realign_swa_bf16(dev_bf16* kv_buf, int old_len, int new_len,
                                     int swa_window, int ring_mask, int width,
                                     dev_bf16* scratch, cudaStream_t st);

}  // namespace umminfer::inkling2
