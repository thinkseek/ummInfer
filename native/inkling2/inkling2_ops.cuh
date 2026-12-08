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

namespace umminfer::inkling2 {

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

// y = RMSNorm(x) * gamma, BF16 in -> BF16 out.
void launch_rmsnorm(const dev_bf16* x, const dev_bf16* gamma, dev_bf16* y,
                    int m, int n, cudaStream_t st, float eps = 1e-6f);

// y = RMSNorm(x) * gamma, FP32 in -> BF16 out.
void launch_rmsnorm_f32_to_bf16(const float* x, const dev_bf16* gamma,
                                dev_bf16* y, int m, int n, cudaStream_t st,
                                float eps = 1e-6f);

// Parameterless RMSNorm (gamma = 1), fp32 in/out.
void launch_unweighted_rmsnorm_f32(const float* x, float* y, int total,
                                   int n, cudaStream_t st, float eps = 1e-6f);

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

void launch_add_f32(const float* a, const float* b, float* out, int n,
                    cudaStream_t st);
void launch_bf16_to_f32(const dev_bf16* x, float* out, int n, cudaStream_t st);
void launch_f32_to_bf16(const float* x, dev_bf16* out, int n, cudaStream_t st);
// out_f32 = a_bf16 + b_bf16 (FP32)
void launch_add_bf16_to_f32(const dev_bf16* a, const dev_bf16* b, float* out,
                            int n, cudaStream_t st);
// out_bf16 = bf16(a_f32 + b_bf16)
void launch_add_f32_bf16_to_bf16(const float* a, const dev_bf16* b,
                                 dev_bf16* out, int n, cudaStream_t st);
// out_bf16 = bf16(a_bf16 + b_bf16)
void launch_add_bf16(const dev_bf16* a, const dev_bf16* b, dev_bf16* out,
                     int n, cudaStream_t st);
void launch_silu_mul_f32(const float* gate, const float* up, float* out, int n,
                         cudaStream_t st);
void launch_silu_mul_bf16(const dev_bf16* gate, const dev_bf16* up,
                          dev_bf16* out, int n, cudaStream_t st);
// out_bf16 = bf16(attn_out.float() * sigmoid(gate_raw.float()))
void launch_sigmoid_gate_mul_bf16(const dev_bf16* attn_out,
                                  const dev_bf16* gate_raw, dev_bf16* out,
                                  int n, cudaStream_t st);
// tanh(x/c)*c softcap in place, fp32.
void launch_softcap_f32(float* x, int n, float cap, cudaStream_t st);

// Fast two-stage argmax over [n] FP32 -> single int32 on device (small-id tie break).
void launch_argmax_f32(const float* logits, int* out_idx, int n,
                       cudaStream_t st);

// Fast two-stage batched argmax over [batch_m, n] FP32 -> [batch_m] int32 on device.
// Requires part_val/part_idx capacity >= batch_m * 256.
void launch_argmax_f32_batched(const float* logits, float* part_val,
                               int* part_idx, int* out_idx, int batch_m, int n,
                               cudaStream_t st);

// Fused Unembed [V, H] + softcap(cap) + fast argmax (m == 1).
// Writes softcapped logits_out[V] AND d_argmax_idx[0] using scratch[num_blocks].
void launch_unembed_softcap_argmax_m1(
    const dev_bf16* h, const dev_bf16* unembed_w, float* logits_out,
    float* partial_val, int* partial_idx, int* out_idx, int H, int V,
    float cap, int num_sms, cudaStream_t st);

// Fused Q + K + V + Gate + Rel + Sink (+ optional K/V dyn_sconv_proj) GEMV (m == 1).
void launch_fused_qkv_gate_rel_sink_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const dev_bf16* wq, const dev_bf16* wk, const dev_bf16* wv,
    const dev_bf16* wgate, const dev_bf16* wrel, const dev_bf16* wsink,
    const dev_bf16* k_sconv_proj, const dev_bf16* v_sconv_proj,
    dev_bf16* q_out, dev_bf16* k_out, dev_bf16* v_out, dev_bf16* gate_out,
    dev_bf16* rel_out, dev_bf16* sink_out, dev_bf16* dyn_wk_out,
    dev_bf16* dyn_wv_out, bool is_full, cudaStream_t st);

// Fused Q(scaled_l2_clip+log_scale) + K(sconv+l2_clip+kv_write) +
// V(sconv+head_rmsnorm+kv_write) + Rel(scaled_l2_clip+log_scale) in 1 launch (m == 1).
void launch_fused_qkv_rel_post_kvwrite_m1(
    dev_bf16* q_buf, const dev_bf16* q_clip_scale,
    const dev_bf16* k_buf, const dev_bf16* k_sconv, const dev_bf16* dyn_wk,
    float* conv_k, dev_bf16* k_cache,
    const dev_bf16* v_buf, const dev_bf16* v_sconv, const dev_bf16* dyn_wv,
    float* conv_v, dev_bf16* v_cache,
    dev_bf16* rel_buf, const dev_bf16* rel_clip_scale,
    const int* d_pos, bool is_full, float qk_thr, float rel_thr,
    float log_alpha, int log_floor, cudaStream_t st);

// Fused wo [2304, 3072] GEMV + attn_sconv + residual (+ optional bs_buf copy) (m == 1).
// Expects attn_out already sigmoid-gated by attention_kernel epilogue!
void launch_fused_wo_sconv_res_m1(
    const dev_bf16* gated_attn_out, const dev_bf16* wo,
    const dev_bf16* attn_sconv, float* conv_attn, const dev_bf16* h_cur,
    float* residual_f32, dev_bf16* bs_dst_or_null, cudaStream_t st);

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

// Write k,v [m, 8, 128] BF16 into cache[start_pos .. start_pos+m-1].
void launch_kv_write(const dev_bf16* k, const dev_bf16* v, dev_bf16* k_cache,
                     dev_bf16* v_cache, int start_pos, int m, int kv_heads,
                     int head_dim, cudaStream_t st);

// Device-scalar KV write reading base position from *d_pos (CUDA Graph, m >= 1).
void launch_kv_write_devpos(const dev_bf16* k, const dev_bf16* v,
                            dev_bf16* k_cache, dev_bf16* v_cache,
                            const int* d_pos, int kv_heads, int head_dim,
                            cudaStream_t st, int m = 1);

// Full / Sliding attention with on-the-fly relative position bias and sink.
// q: [m, 24, 128] BF16, k_cache/v_cache: [max_seq, 8, 128] BF16,
// rel_s: [m, 24, 16] BF16, rel_proj: [16, 1024] BF16, sinks: [m, 24] BF16,
// out: [m, 24, 128] BF16.
// If d_pos != nullptr (CUDA Graph m==1 path), query position is *d_pos and
// kv_len = *d_pos + 1; otherwise query mi has position start_pos + mi.
void launch_attention(const dev_bf16* q, const dev_bf16* k_cache,
                      const dev_bf16* v_cache, const dev_bf16* rel_s,
                      const dev_bf16* rel_proj_t, const dev_bf16* sinks,
                      dev_bf16* out, int m, int start_pos, const int* d_pos,
                      bool is_sliding, int swa_window, int rel_extent,
                      cudaStream_t st, const dev_bf16* gate_raw_or_null = nullptr);

// ---- MoE Router + Quantized NVFP4/MXFP8 Split-K Experts -------------------

// Router top-k from precomputed FP32 logits [m, E]:
// sigmoid(logits), top-K of (scores + bias), normalize raw scores * route_scale.
void launch_router_topk_from_logits(const float* logits, const float* bias,
                                    int* topk_idx, float* topk_w, int m, int E,
                                    int K, float route_scale, cudaStream_t st);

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

// Expert-Grouped Batched MoE (2 <= m <= 8, 100% CUDA-Graph-safe!):
// Groups active experts on device so each unique expert loads w13/w2 from HBM3 ONCE,
// and fuses moe_reduce_topk + static_sconv4 (with optional state_snaps) + residual -> h_cur_out.
void launch_moe_grouped_nvfp4_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, const dev_bf16* mlp_sconv,
    float* conv_mlp, float* conv_mlp_snap, const float* residual_f32,
    int* g_expert_id, int* g_cnt, int* g_pairs, int* g_num_uniq,
    dev_bf16* moe_inter_scratch, float* moe_partial_scratch,
    dev_bf16* h_cur_out, int m, cudaStream_t st);

void launch_moe_grouped_mxfp8_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, const dev_bf16* mlp_sconv, float* conv_mlp,
    float* conv_mlp_snap, const float* residual_f32, int* g_expert_id,
    int* g_cnt, int* g_pairs, int* g_num_uniq, dev_bf16* moe_inter_scratch,
    float* moe_partial_scratch, dev_bf16* h_cur_out, int m, cudaStream_t st);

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

// Bidirectional block attention over [ctx_k[0..ctx_len-1], self_k[0..m-1]]
// (m=8) with GQA 24/8, scale=1/sqrt(128), optional SWA window 1024.
void launch_mtp_block_attention(const dev_bf16* q, const dev_bf16* ctx_k,
                                const dev_bf16* ctx_v, const dev_bf16* self_k,
                                const dev_bf16* self_v, dev_bf16* out,
                                int ctx_len, int m, bool is_sliding,
                                int swa_window, cudaStream_t st);

// Markov RNN single step (b=1):
// x = cat([state_in(256), markov_w1[prev_id](256), hstep(2304), f_rnn(2304)])
// u = x @ rnn_w^T + rnn_b -> [768]; split g,c,o -> write state_out, latent_out.
void launch_markov_rnn_step(const dev_bf16* state_in, dev_bf16* state_out,
                            int prev_id, const dev_bf16* markov_w1,
                            const dev_bf16* hstep, const dev_bf16* f_rnn,
                            const dev_bf16* rnn_w, const dev_bf16* rnn_b,
                            dev_bf16* latent_out, int R, int H,
                            cudaStream_t st);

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

// Single-launch restore of all 48 slots' conv states from MTP rollback snapshot snap_idx.
void launch_restore_conv_snaps(float* conv_k, const float* conv_k_snap,
                               float* conv_v, const float* conv_v_snap,
                               float* conv_attn, const float* conv_attn_snap,
                               float* conv_mlp, const float* conv_mlp_snap,
                               int total_slots, int block_size, int snap_idx,
                               int kv_width, int hidden, cudaStream_t st);

// Final Markov draft logits + greedy argmax:
// l = softcap30(bf16(z_base + bf16(bfold + latent @ Wfold^T))) over V=200058.
void launch_markov_combine_softcap(const dev_bf16* z_base,
                                   const dev_bf16* bias_raw,
                                   const dev_bf16* bfold, float* logits_out,
                                   int V, float cap, cudaStream_t st);

}  // namespace umminfer::inkling2
