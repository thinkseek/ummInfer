// SPDX-License-Identifier: Apache-2.0
// SI-6: Inkling-2-Mini m=8 attention-chain folding (header-only, SM90).
//
// Three fused launches replace the m=8 unfused pre/post chain:
//   1. launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8
//        Q/K/V/Gate/Rel W8A16 projections + wsink + (full) K/V dynamic
//        sconv weight projections in ONE launch.
//   2. launch_fused_qkv_rel_post_sconv_m8
//        Q clip+logscale, K static/dynamic sconv(+snap)+l2clip,
//        V static/dynamic sconv(+snap)+head rmsnorm, Rel clip+logscale.
//   3. launch_fused_wo_sconv_res_fp8_m8
//        Wo W8A16 GEMM + attn static sconv(+snap) + FP32 residual +
//        optional boundary bs_dst copy.
//
// All arithmetic is copied from native/inkling2/inkling2_kernels.cu so the
// conv states and snapshots are bit-identical to the unfused sequence.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace si6m8 {

using bf16 = __nv_bfloat16;

constexpr int kH = 2304;
constexpr int kQHeads = 24;
constexpr int kKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQWidth = kQHeads * kHeadDim;  // 3072
constexpr int kKVWidth = kKVHeads * kHeadDim;  // 1024
constexpr int kRelDim = 16;
constexpr int kRelWidth = kQHeads * kRelDim;  // 384
constexpr int kConvK = 4;
constexpr int kMaxM = 8;  // kMtpBlockSize in engine.hpp
constexpr int kSinkOut = kQHeads;             // engine: attn_sink_proj [24,H]
constexpr int kDynOut = kKVHeads * kConvK;    // engine: sconv weight_proj [32,H]
constexpr float kQkClip = 22.627416997969522f;
constexpr float kRelClip = 8.0f;
constexpr float kLogAlpha = 0.1f;
constexpr int kLogFloor = 8192;
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

// Log-scale tau for token mi. scalar=true reads the shared base position
// *d_pos and uses base+mi+1 (the d_pos_scalar path); false reads the
// per-token positions array d_pos[mi] (the d_pos_ path).
__device__ __forceinline__ float pos_log_tau(const int* d_pos, int mi,
                                            bool scalar, float alpha,
                                            int floor) {
  const int p = scalar ? ((*d_pos) + mi + 1) : (d_pos[mi] + 1);
  const float ratio =
      fmaxf(static_cast<float>(p) / static_cast<float>(floor), 1.f);
  return 1.f + alpha * logf(ratio);
}

__device__ __forceinline__ __half2 u8x2_to_half2_sel(uint32_t w32, uint32_t sel,
                                                     __half2 bias) {
  const uint32_t p = __byte_perm(w32 ^ 0x80808080u, 0x00006464u, sel);
  return __hsub2(*reinterpret_cast<const __half2*>(&p), bias);
}

__device__ __forceinline__ uint32_t u8x2_to_h2(uint32_t w32, uint32_t sel,
                                               __half2 bias) {
  __half2 h = u8x2_to_half2_sel(w32, sel, bias);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2,
                                         float& d3, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- Projection stage: Q/K/V/Gate/Rel (verbatim production math) ----------

// One 16-output-row tile of the biased-INT8 W8A16 mma projection. Identical
// instruction sequence to fused_qkv_gate_rel_fp8_m_kernel in
// inkling2_kernels.cu. s_x / s_red are caller shared storage.
template <int kM>
__device__ void qkv_tile(int g_row0, const bf16* x_ptr, const uint8_t* w_base,
                         const float* s_base, bf16* out_base, int out_stride,
                         __half2* s_x, float* s_red) {
  constexpr int kSplitK = 4;
  constexpr int kTileK = 768;
  constexpr int kTileK2 = kTileK >> 1;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int r0 = g_row0 + group_id;
  const int r8 = r0 + 8;
  const uint8_t* wr0 = w_base + static_cast<size_t>(r0) * kH;
  const uint8_t* wr8 = w_base + static_cast<size_t>(r8) * kH;
  const __half2 h2_bias = __float2half2_rn(1152.0f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int kt = 0; kt < kH; kt += kTileK) {
    const int total = kM * kTileK2;
    for (int idx = threadIdx.x; idx < total; idx += kSplitK * 32) {
      const int mi = idx / kTileK2;
      const int j = idx - mi * kTileK2;
      const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
          x_ptr + static_cast<size_t>(mi) * kH + kt)[j];
      s_x[mi * (kTileK2 + 4) + j] =
          __float22half2_rn(__bfloat1622float2(b2));
    }
    __syncthreads();
    for (int k64 = warp_id * 64; k64 < kTileK; k64 += kSplitK * 64) {
      const int base_k = kt + k64 + (tid_g << 4);
      const uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k));
      const uint4 v8 = __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k));
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (group_id << 2) | s;
        const uint32_t w0_0 = __shfl_sync(0xFFFFFFFFu, v0.x, src);
        const uint32_t w0_1 = __shfl_sync(0xFFFFFFFFu, v0.y, src);
        const uint32_t w0_2 = __shfl_sync(0xFFFFFFFFu, v0.z, src);
        const uint32_t w0_3 = __shfl_sync(0xFFFFFFFFu, v0.w, src);
        const uint32_t w8_0 = __shfl_sync(0xFFFFFFFFu, v8.x, src);
        const uint32_t w8_1 = __shfl_sync(0xFFFFFFFFu, v8.y, src);
        const uint32_t w8_2 = __shfl_sync(0xFFFFFFFFu, v8.z, src);
        const uint32_t w8_3 = __shfl_sync(0xFFFFFFFFu, v8.w, src);
        const uint32_t a0 = u8x2_to_h2((tid_g < 2) ? w0_0 : w0_1, sel, h2_bias);
        const uint32_t a2 = u8x2_to_h2((tid_g < 2) ? w0_2 : w0_3, sel, h2_bias);
        const uint32_t a1 = u8x2_to_h2((tid_g < 2) ? w8_0 : w8_1, sel, h2_bias);
        const uint32_t a3 = u8x2_to_h2((tid_g < 2) ? w8_2 : w8_3, sel, h2_bias);
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(
                  &s_x[group_id * (kTileK2 + 4) + kh2 + tid_g])
            : 0u;
        const uint32_t b1 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(
                  &s_x[group_id * (kTileK2 + 4) + kh2 + tid_g + 4])
            : 0u;
        mma16816(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  s_red[warp_id * 16 * 8 + group_id * 8 + c0] = d0;
  s_red[warp_id * 16 * 8 + group_id * 8 + c1] = d1;
  s_red[warp_id * 16 * 8 + (group_id + 8) * 8 + c0] = d2;
  s_red[warp_id * 16 * 8 + (group_id + 8) * 8 + c1] = d3;
  __syncthreads();

  if (warp_id == 0) {
    const float sc0 = s_base[r0];
    if (c0 < kM) {
      float sum = 0.f;
      for (int w = 0; w < kSplitK; ++w)
        sum += s_red[w * 16 * 8 + group_id * 8 + c0];
      out_base[static_cast<size_t>(c0) * out_stride + r0] = f2bf(sum * sc0);
    }
    if (c1 < kM) {
      float sum = 0.f;
      for (int w = 0; w < kSplitK; ++w)
        sum += s_red[w * 16 * 8 + group_id * 8 + c1];
      out_base[static_cast<size_t>(c1) * out_stride + r0] = f2bf(sum * sc0);
    }
    const float sc8 = s_base[r8];
    if (c0 < kM) {
      float sum = 0.f;
      for (int w = 0; w < kSplitK; ++w)
        sum += s_red[w * 16 * 8 + (group_id + 8) * 8 + c0];
      out_base[static_cast<size_t>(c0) * out_stride + r8] = f2bf(sum * sc8);
    }
    if (c1 < kM) {
      float sum = 0.f;
      for (int w = 0; w < kSplitK; ++w)
        sum += s_red[w * 16 * 8 + (group_id + 8) * 8 + c1];
      out_base[static_cast<size_t>(c1) * out_stride + r8] = f2bf(sum * sc8);
    }
  }
}

// Unfused-baseline projection: exact production launch.
template <int kM>
__global__ void qkv_gate_rel_fp8_m_kernel(
    const bf16* q_in, const bf16* k_in, const bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    bf16* q_out, bf16* k_out, bf16* v_out, bf16* gate_out, bf16* rel_out) {
  constexpr int kTileK2 = 384;
  __shared__ __half2 s_x[kM][kTileK2 + 4];
  __shared__ float s_red[4][16][8];
  const int g_row0 = blockIdx.x * 16;
  const bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  bf16* out_base;
  int local_row0;
  int out_stride;
  if (g_row0 < 3072) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out;
    local_row0 = g_row0; out_stride = 3072;
  } else if (g_row0 < 4096) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out;
    local_row0 = g_row0 - 3072; out_stride = 1024;
  } else if (g_row0 < 5120) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out;
    local_row0 = g_row0 - 4096; out_stride = 1024;
  } else if (g_row0 < 8192) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out;
    local_row0 = g_row0 - 5120; out_stride = 3072;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out;
    local_row0 = g_row0 - 8192; out_stride = 384;
  }
  qkv_tile<kM>(local_row0, x_ptr, w_base, s_base, out_base, out_stride,
               reinterpret_cast<__half2*>(s_x), &s_red[0][0][0]);
}

// One-shot 32-output-row (2 x 16-row) tile of biased-INT8 W8A16 mma projection.
// Uses 12 warps (384 threads): warps 0..5 compute rows [g_row0, g_row0+16),
// warps 6..11 compute rows [g_row0+16, g_row0+32). All 12 warps share ONE
// full-K SMEM copy of x [kM, 2304] (36.99 KB), cutting x reads & BF16->FP16
// conversions in half, eliminating outer-K tiling barriers (1 vs 6 syncs),
// and hitting exact 6 k64 chunks per warp (2304 / 64 = 36 = 6 x 6).
template <int kM>
__device__ void qkv_tile_32(int g_row0, const bf16* x_ptr,
                            const uint8_t* w_base, const float* s_base,
                            bf16* out_base, int out_stride, __half2* s_x,
                            float* s_red) {
  constexpr int kHalfWarps = 6;
  constexpr int kH2 = kH >> 1;  // 1152
  const int warp_id = threadIdx.x >> 5;
  const int half_id = (warp_id >= kHalfWarps) ? 1 : 0;
  const int w6 = warp_id - half_id * kHalfWarps;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int r0 = g_row0 + half_id * 16 + group_id;
  const int r8 = r0 + 8;
  const uint8_t* wr0 = w_base + static_cast<size_t>(r0) * kH;
  const uint8_t* wr8 = w_base + static_cast<size_t>(r8) * kH;
  const __half2 h2_bias = __float2half2_rn(1152.0f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;

  // Cooperatively stage entire [kM, kH] BF16 -> FP16 into shared memory once.
  const int total = kM * kH2;
  for (int idx = threadIdx.x; idx < total; idx += 384) {
    const int mi = idx / kH2;
    const int j = idx - mi * kH2;
    const __nv_bfloat162 b2 =
        reinterpret_cast<const __nv_bfloat162*>(x_ptr + static_cast<size_t>(mi) * kH)[j];
    s_x[mi * (kH2 + 4) + j] = __float22half2_rn(__bfloat1622float2(b2));
  }
  __syncthreads();

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll 2
  for (int step = 0; step < 6; ++step) {
    const int k64 = (w6 + step * kHalfWarps) * 64;
    const int base_k = k64 + (tid_g << 4);
    const uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k));
    const uint4 v8 = __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int src = (group_id << 2) | s;
      const uint32_t w0_0 = __shfl_sync(0xFFFFFFFFu, v0.x, src);
      const uint32_t w0_1 = __shfl_sync(0xFFFFFFFFu, v0.y, src);
      const uint32_t w0_2 = __shfl_sync(0xFFFFFFFFu, v0.z, src);
      const uint32_t w0_3 = __shfl_sync(0xFFFFFFFFu, v0.w, src);
      const uint32_t w8_0 = __shfl_sync(0xFFFFFFFFu, v8.x, src);
      const uint32_t w8_1 = __shfl_sync(0xFFFFFFFFu, v8.y, src);
      const uint32_t w8_2 = __shfl_sync(0xFFFFFFFFu, v8.z, src);
      const uint32_t w8_3 = __shfl_sync(0xFFFFFFFFu, v8.w, src);
      const uint32_t a0 = u8x2_to_h2((tid_g < 2) ? w0_0 : w0_1, sel, h2_bias);
      const uint32_t a2 = u8x2_to_h2((tid_g < 2) ? w0_2 : w0_3, sel, h2_bias);
      const uint32_t a1 = u8x2_to_h2((tid_g < 2) ? w8_0 : w8_1, sel, h2_bias);
      const uint32_t a3 = u8x2_to_h2((tid_g < 2) ? w8_2 : w8_3, sel, h2_bias);
      const int kh2 = (k64 + (s << 4)) >> 1;
      const uint32_t b0 = (group_id < kM)
          ? *reinterpret_cast<const uint32_t*>(
                &s_x[group_id * (kH2 + 4) + kh2 + tid_g])
          : 0u;
      const uint32_t b1 = (group_id < kM)
          ? *reinterpret_cast<const uint32_t*>(
                &s_x[group_id * (kH2 + 4) + kh2 + tid_g + 4])
          : 0u;
      mma16816(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
  }

  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  float* red_half = s_red + half_id * (kHalfWarps * 128);
  red_half[w6 * 128 + group_id * 8 + c0] = d0;
  red_half[w6 * 128 + group_id * 8 + c1] = d1;
  red_half[w6 * 128 + (group_id + 8) * 8 + c0] = d2;
  red_half[w6 * 128 + (group_id + 8) * 8 + c1] = d3;
  __syncthreads();

  if (w6 == 0) {
    const float sc0 = s_base[r0];
    if (c0 < kM) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kHalfWarps; ++w)
        sum += red_half[w * 128 + group_id * 8 + c0];
      out_base[static_cast<size_t>(c0) * out_stride + r0] = f2bf(sum * sc0);
    }
    if (c1 < kM) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kHalfWarps; ++w)
        sum += red_half[w * 128 + group_id * 8 + c1];
      out_base[static_cast<size_t>(c1) * out_stride + r0] = f2bf(sum * sc0);
    }
    const float sc8 = s_base[r8];
    if (c0 < kM) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kHalfWarps; ++w)
        sum += red_half[w * 128 + (group_id + 8) * 8 + c0];
      out_base[static_cast<size_t>(c0) * out_stride + r8] = f2bf(sum * sc8);
    }
    if (c1 < kM) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kHalfWarps; ++w)
        sum += red_half[w * 128 + (group_id + 8) * 8 + c1];
      out_base[static_cast<size_t>(c1) * out_stride + r8] = f2bf(sum * sc8);
    }
  }
}

// One output row of a BF16 [m,K] x [K] -> [m] projection. Block of 128
// threads (or 128-thread sub-group inside a 384-thread CTA).
template <int kM>
__device__ void bf16_proj_one_row_sub(const bf16* x, const bf16* w_row,
                                      bf16* out, int stride, int local_r,
                                      int sub_tid, float sp[4][8]) {
  constexpr int kVec = kH / 8;  // 288 uint4 chunks per row
  const int lane = sub_tid & 31;
  const int wid = sub_tid >> 5;
  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.f;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  for (int i = sub_tid; i < kVec; i += 128) {
    const uint4 vw = __ldcs(wv + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&vw);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 vx = __ldg(xv + static_cast<size_t>(t) * kVec + i);
      const __nv_bfloat162* xb =
          reinterpret_cast<const __nv_bfloat162*>(&vx);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        acc[t] = fmaf(xf.x, wf[j].x, acc[t]);
        acc[t] = fmaf(xf.y, wf[j].y, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) sp[wid][t] = s;
  }
  __syncthreads();
  if (sub_tid < kM) {
    const float tot = sp[0][sub_tid] + sp[1][sub_tid] + sp[2][sub_tid] + sp[3][sub_tid];
    out[static_cast<size_t>(sub_tid) * stride + local_r] = f2bf(tot);
  }
}

template <int kM>
__device__ void bf16_proj_one_row(const bf16* x, const bf16* w_row,
                                   bf16* out, int stride, int local_r) {
  __shared__ float sp[4][8];
  bf16_proj_one_row_sub<kM>(x, w_row, out, stride, local_r, threadIdx.x, sp);
}

// Standalone unfused reference BF16 projection: one block per output row.
template <int kM>
__global__ void ref_bf16_linear_m8_kernel(const bf16* x, const bf16* w,
                                          bf16* out, int out_n) {
  const int r = blockIdx.x;
  if (r >= out_n) return;
  bf16_proj_one_row<kM>(x, w + static_cast<size_t>(r) * kH, out, out_n, r);
}

// Fused F1: five quantized projections + sink + (full) dynamic proj weights.
// Blocks [0,536) run the 16-row quantized tiles; each remaining block owns
// one small-projection output row (fine-grained, hides under the big GEMM).
template <int kM>
__global__ void fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel(
    const bf16* q_in, const bf16* k_in, const bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const bf16* wsink, const bf16* k_proj, const bf16* v_proj,
    bf16* q_out, bf16* k_out, bf16* v_out, bf16* gate_out, bf16* rel_out,
    bf16* sink_out, bf16* dyn_wk, bf16* dyn_wv,
    int sink_n, int dyn_n, int tail_rows,
    int q_w, int kv_w, int rel_w) {
  const int total_main = 2 * q_w + 2 * kv_w + rel_w;
  const int main_blocks = total_main / 16;
  if (blockIdx.x >= main_blocks) {
    const int tr = blockIdx.x - main_blocks;
    if (tr >= tail_rows) return;
    const int sink_end = sink_n;
    const int k_end = sink_n + dyn_n;
    const bf16* x_ptr;
    const bf16* w_row;
    bf16* out_base;
    int stride;
    int local_r;
    if (tr < sink_end) {
      local_r = tr;
      x_ptr = q_in;
      w_row = wsink + static_cast<size_t>(local_r) * kH;
      out_base = sink_out;
      stride = sink_n;
    } else if (tr < k_end) {
      local_r = tr - sink_end;
      x_ptr = k_in;
      w_row = k_proj + static_cast<size_t>(local_r) * kH;
      out_base = dyn_wk;
      stride = dyn_n;
    } else {
      local_r = tr - k_end;
      x_ptr = v_in;
      w_row = v_proj + static_cast<size_t>(local_r) * kH;
      out_base = dyn_wv;
      stride = dyn_n;
    }
    bf16_proj_one_row<kM>(x_ptr, w_row, out_base, stride, local_r);
    return;
  }

  const int g_row0 = blockIdx.x * 16;
  constexpr int kTileK2 = 384;
  __shared__ __half2 s_x[kM][kTileK2 + 4];
  __shared__ float s_red[4][16][8];
  const bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  bf16* out_base;
  int local_row0;
  int out_stride;
  const int off_k = q_w;
  const int off_v = off_k + kv_w;
  const int off_g = off_v + kv_w;
  const int off_r = off_g + q_w;
  if (g_row0 < off_k) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out;
    local_row0 = g_row0; out_stride = q_w;
  } else if (g_row0 < off_v) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out;
    local_row0 = g_row0 - off_k; out_stride = kv_w;
  } else if (g_row0 < off_g) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out;
    local_row0 = g_row0 - off_v; out_stride = kv_w;
  } else if (g_row0 < off_r) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out;
    local_row0 = g_row0 - off_g; out_stride = q_w;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out;
    local_row0 = g_row0 - off_r; out_stride = rel_w;
  }
  qkv_tile<kM>(local_row0, x_ptr, w_base, s_base, out_base, out_stride,
               reinterpret_cast<__half2*>(s_x), &s_red[0][0][0]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Single-wave SM90 F1 (32 rows/CTA, 384 threads = 12 warps, 1-shot full-K SMEM,
// 3 tail rows/CTA -> 75 CTAs on TP=4 <= 78 H20 SMs!) + Hopper PDL exit.
template <int kM>
__global__ void fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel(
    const bf16* q_in, const bf16* k_in, const bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const bf16* wsink, const bf16* k_proj, const bf16* v_proj,
    bf16* q_out, bf16* k_out, bf16* v_out, bf16* gate_out, bf16* rel_out,
    bf16* sink_out, bf16* dyn_wk, bf16* dyn_wv,
    int sink_n, int dyn_n, int tail_rows,
    int q_w, int kv_w, int rel_w) {
  const int total_main = 2 * q_w + 2 * kv_w + rel_w;
  const int main_blocks = total_main / 32;
  if (blockIdx.x >= main_blocks) {
    __shared__ float sp_all[3][4][8];
    const int sub = threadIdx.x >> 7;        // 0, 1, 2
    const int sub_tid = threadIdx.x & 127;   // 0..127
    const int tr = (blockIdx.x - main_blocks) * 3 + sub;
    if (tr < tail_rows) {
      const int sink_end = sink_n;
      const int k_end = sink_n + dyn_n;
      const bf16* x_ptr;
      const bf16* w_row;
      bf16* out_base;
      int stride;
      int local_r;
      if (tr < sink_end) {
        local_r = tr;
        x_ptr = q_in;
        w_row = wsink + static_cast<size_t>(local_r) * kH;
        out_base = sink_out;
        stride = sink_n;
      } else if (tr < k_end) {
        local_r = tr - sink_end;
        x_ptr = k_in;
        w_row = k_proj + static_cast<size_t>(local_r) * kH;
        out_base = dyn_wk;
        stride = dyn_n;
      } else {
        local_r = tr - k_end;
        x_ptr = v_in;
        w_row = v_proj + static_cast<size_t>(local_r) * kH;
        out_base = dyn_wv;
        stride = dyn_n;
      }
      bf16_proj_one_row_sub<kM>(x_ptr, w_row, out_base, stride, local_r,
                                sub_tid, sp_all[sub]);
    } else {
      // Participate in __syncthreads inside bf16_proj_one_row_sub.
      __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  const int g_row0 = blockIdx.x * 32;
  constexpr int kH2 = kH >> 1;  // 1152
  __shared__ __half2 s_x[kM][kH2 + 4];
  __shared__ float s_red[2][6][16][8];
  const bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  bf16* out_base;
  int local_row0;
  int out_stride;
  const int off_k = q_w;
  const int off_v = off_k + kv_w;
  const int off_g = off_v + kv_w;
  const int off_r = off_g + q_w;
  if (g_row0 < off_k) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out;
    local_row0 = g_row0; out_stride = q_w;
  } else if (g_row0 < off_v) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out;
    local_row0 = g_row0 - off_k; out_stride = kv_w;
  } else if (g_row0 < off_g) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out;
    local_row0 = g_row0 - off_v; out_stride = kv_w;
  } else if (g_row0 < off_r) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out;
    local_row0 = g_row0 - off_g; out_stride = q_w;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out;
    local_row0 = g_row0 - off_r; out_stride = rel_w;
  }
  qkv_tile_32<kM>(local_row0, x_ptr, w_base, s_base, out_base, out_stride,
                  reinterpret_cast<__half2*>(s_x), &s_red[0][0][0][0]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

inline void launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8(
    const bf16* q_in, const bf16* k_in, const bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const bf16* wsink, const bf16* k_proj, const bf16* v_proj,
    bf16* q_out, bf16* k_out, bf16* v_out, bf16* gate_out, bf16* rel_out,
    bf16* sink_out, bf16* dyn_wk, bf16* dyn_wv,
    int m, bool is_full, int sink_n, int dyn_n, cudaStream_t st,
    int q_w = kQWidth, int kv_w = kKVWidth, int rel_w = kRelWidth) {
  if (m < 2 || m > kMaxM)
    throw std::invalid_argument(
        "launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8 expects 2<=m<=8");
  const int dn = is_full ? dyn_n : 0;
  const int tail_rows = sink_n + 2 * dn;
  if ((q_w & 31) == 0 && (kv_w & 31) == 0 && (rel_w & 31) == 0) {
    const int blocks =
        (2 * q_w + 2 * kv_w + rel_w) / 32 + (tail_rows + 2) / 3;
    switch (m) {
      case 2:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<2>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 3:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<3>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 4:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<4>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 5:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<5>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 6:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<6>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 7:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<7>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      case 8:
        fused_qkv_gate_rel_sink_sconvproj_fp8_m8_32r_kernel<8>
            <<<blocks, 384, 0, st>>>(
                q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
                srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
                rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
                q_w, kv_w, rel_w);
        return;
      default:
        break;
    }
  }
  const int blocks = (2 * q_w + 2 * kv_w + rel_w) / 16 + tail_rows;
  switch (m) {
    case 2:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<2>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 3:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<3>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 4:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<4>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 5:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<5>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 6:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<6>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 7:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<7>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    case 8:
      fused_qkv_gate_rel_sink_sconvproj_fp8_m8_kernel<8>
          <<<blocks, 128, 0, st>>>(
              q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel,
              srel, wsink, k_proj, v_proj, q_out, k_out, v_out, gate_out,
              rel_out, sink_out, dyn_wk, dyn_wv, sink_n, dn, tail_rows,
              q_w, kv_w, rel_w);
      break;
    default:
      throw std::invalid_argument(
          "launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8 expects 2<=m<=8");
  }
}

// Unfused baseline launcher for the five quantized projections.
template <int kM>
void launch_qkv_gate_rel_fp8_m8(const bf16* q_in, const bf16* k_in,
                                const bf16* v_in, const uint8_t* wq,
                                const float* sq, const uint8_t* wk,
                                const float* sk, const uint8_t* wv,
                                const float* sv, const uint8_t* wgate,
                                const float* sgate, const uint8_t* wrel,
                                const float* srel, bf16* q_out, bf16* k_out,
                                bf16* v_out, bf16* gate_out, bf16* rel_out,
                                cudaStream_t st) {
  qkv_gate_rel_fp8_m_kernel<kM><<<536, 128, 0, st>>>(
      q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
      q_out, k_out, v_out, gate_out, rel_out);
}

// ---- Post-projection reference kernels (production semantics) -------------

__global__ void ref_scaled_l2_clip(const bf16* x, const bf16* scale, bf16* out,
                                   int heads, int d, float thr) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  __shared__ float shared[128];
  float sum = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf2f(x[base + i]) * bf2f(scale[h * d + i]);
    sum += z * z;
  }
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float norm = sqrtf(shared[0]);
  const float mul = fminf(1.f, thr / (norm + 1e-6f));
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf2f(x[base + i]) * bf2f(scale[h * d + i]);
    out[base + i] = f2bf(z * mul);
  }
}

__global__ void ref_l2_clip(const bf16* x, bf16* out, int heads, int d,
                            float thr) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  __shared__ float shared[128];
  float sum = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf2f(x[base + i]);
    sum += z * z;
  }
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float norm = sqrtf(shared[0]);
  const float mul = fminf(1.f, thr / (norm + 1e-6f));
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f2bf(bf2f(x[base + i]) * mul);
}

__global__ void ref_log_scale_devpos(const bf16* x, bf16* out,
                                      const int* d_pos, int heads, int d,
                                      float alpha, int floor) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const float ratio = fmaxf(
      static_cast<float>((*d_pos) + mi + 1) / static_cast<float>(floor), 1.f);
  const float tau = 1.f + alpha * logf(ratio);
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f2bf(bf2f(x[base + i]) * tau);
}

// Per-token positions-array variant (production launch_log_scale).
__global__ void ref_log_scale_array(const bf16* x, bf16* out,
                                     const int* positions, int heads, int d,
                                     float alpha, int floor) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const float ratio = fmaxf(
      static_cast<float>(positions[mi] + 1) / static_cast<float>(floor), 1.f);
  const float tau = 1.f + alpha * logf(ratio);
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f2bf(bf2f(x[base + i]) * tau);
}

__global__ void ref_static_sconv4(const bf16* x, const bf16* weight,
                                  float* conv_state, bf16* out, int m, int C,
                                  float* snaps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const float w0 = bf2f(weight[c * 4 + 0]);
  const float w1 = bf2f(weight[c * 4 + 1]);
  const float w2 = bf2f(weight[c * 4 + 2]);
  const float w3 = bf2f(weight[c * 4 + 3]);
  float s0 = conv_state[c * 4 + 0], s1 = conv_state[c * 4 + 1];
  float s2 = conv_state[c * 4 + 2], s3 = conv_state[c * 4 + 3];
  const float inv = rsqrtf(5.f);
  for (int t = 0; t < m; ++t) {
    const float cur = bf2f(x[static_cast<size_t>(t) * C + c]);
    const float conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
    out[static_cast<size_t>(t) * C + c] = f2bf((conv + cur) * inv);
    s0 = s1; s1 = s2; s2 = s3; s3 = cur;
    if (snaps != nullptr) {
      float* sp = snaps + (static_cast<size_t>(t) * C + c) * 4;
      sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
    }
  }
  conv_state[c * 4 + 0] = s0;
  conv_state[c * 4 + 1] = s1;
  conv_state[c * 4 + 2] = s2;
  conv_state[c * 4 + 3] = s3;
}

__global__ void ref_dynamic_sconv4(const bf16* x, const bf16* dyn_w,
                                   const bf16* static_w, float* conv_state,
                                   bf16* out, int m, int heads, int head_dim,
                                   int dyn_stride, float* snaps) {
  const int C = heads * head_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int h = c / head_dim;
  const float sw0 = bf2f(static_w[0 * C + c]);
  const float sw1 = bf2f(static_w[1 * C + c]);
  const float sw2 = bf2f(static_w[2 * C + c]);
  const float sw3 = bf2f(static_w[3 * C + c]);
  float s0 = conv_state[c * 4 + 0], s1 = conv_state[c * 4 + 1];
  float s2 = conv_state[c * 4 + 2], s3 = conv_state[c * 4 + 3];
  const float inv3 = 1.f / 3.f;
  for (int t = 0; t < m; ++t) {
    const float cur = bf2f(x[static_cast<size_t>(t) * C + c]);
    const int dbase = t * dyn_stride + h * 4;
    const float w0 = sw0 + bf2f(dyn_w[dbase + 0]);
    const float w1 = sw1 + bf2f(dyn_w[dbase + 1]);
    const float w2 = sw2 + bf2f(dyn_w[dbase + 2]);
    const float w3 = sw3 + bf2f(dyn_w[dbase + 3]);
    const float conv = w0 * cur + w1 * s3 + w2 * s2 + w3 * s1;
    out[static_cast<size_t>(t) * C + c] = f2bf((conv + cur) * inv3);
    s0 = s1; s1 = s2; s2 = s3; s3 = cur;
    if (snaps != nullptr) {
      float* sp = snaps + (static_cast<size_t>(t) * C + c) * 4;
      sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
    }
  }
  conv_state[c * 4 + 0] = s0;
  conv_state[c * 4 + 1] = s1;
  conv_state[c * 4 + 2] = s2;
  conv_state[c * 4 + 3] = s3;
}

__global__ void ref_head_rmsnorm(const bf16* x, bf16* out, int d, float eps) {
  const size_t base = static_cast<size_t>(blockIdx.x) * d;
  float sum = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = bf2f(x[base + i]);
    sum += v * v;
  }
  __shared__ float shared[128];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float sc = rsqrtf(shared[0] / static_cast<float>(d) + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f2bf(bf2f(x[base + i]) * sc);
}

__global__ void ref_bf16_to_f32(const bf16* x, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf2f(x[i]);
}

__global__ void ref_add_bf16_to_f32(const bf16* a, const bf16* b, float* out,
                                    int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf2f(a[i]) + bf2f(b[i]);
}

// ---- F2: fused Q/K/V/Rel post ops (+ optional fused BF16 Paged KV write) --
//
// Block map (128 threads/block -> 58 blocks on TP=4, < 1 wave on H20!):
//   [0, m*q_heads)              Q row (mi,h): 4-warp shuffle clip + logscale
//   [m*q_heads, +kv_heads)      K head: sconv(+snap), warp-shuffle l2clip,
//                               + optional direct BF16 paged KV pool write
//   [+kv_heads, +2*kv_heads)    V head: sconv(+snap), warp-shuffle rmsnorm,
//                               + optional direct BF16 paged KV pool write
//   [+2*kv_heads, +q_heads)     Rel head h: all kM tokens packed into 1 block
//                               (16-lane butterfly shuffle, 0 __syncthreads!)
__device__ __forceinline__ size_t si6_paged_kv_pos(int pos,
                                                   const int32_t* block_table) {
  const int32_t page_id = block_table[pos >> 4];
  return (static_cast<size_t>(page_id) << 4) + (pos & 15);
}

__device__ __forceinline__ float block128_sum(float v, float sh[4]) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  return sh[0] + sh[1] + sh[2] + sh[3];
}

template <int kM>
__global__ void fused_qkv_rel_post_sconv_m8_kernel(
    bf16* q_buf, const bf16* q_scale, bf16* k_buf, const bf16* k_sconv,
    const bf16* dyn_wk, float* ck, float* ck_snap, bf16* k_conv,
    bf16* v_buf, const bf16* v_sconv, const bf16* dyn_wv, float* cv,
    float* cv_snap, bf16* v_conv, bf16* rel_buf, const bf16* rel_scale,
    const int* d_pos, bool pos_scalar, int dyn_stride, bool is_full,
    float qk_thr, float rel_thr, float log_alpha, int log_floor,
    int q_heads, int kv_heads, bf16* k_pool, bf16* v_pool,
    const int32_t* block_table) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int kv_w = kv_heads * kHeadDim;
  __shared__ float sh[4];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  if (bid < kM * q_heads) {
    // Q: one (token, head) row, d=128, 4-warp shuffle + 1 barrier.
    const int mi = bid / q_heads;
    const int h = bid % q_heads;
    const size_t base = (static_cast<size_t>(mi) * q_heads + h) * kHeadDim;
    const float z = bf2f(q_buf[base + tid]) * bf2f(q_scale[h * kHeadDim + tid]);
    const float tot = block128_sum(z * z, sh);
    const float mul = fminf(1.f, qk_thr / (sqrtf(tot) + 1e-6f));
    float tau = 1.f;
    if (is_full)
      tau = pos_log_tau(d_pos, mi, pos_scalar, log_alpha, log_floor);
    bf16 v = f2bf(z * mul);
    if (is_full) v = f2bf(bf2f(v) * tau);
    q_buf[base + tid] = v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  if (bid < kM * q_heads + kv_heads) {
    // K head h: 128 channels, sequential sconv across t, warp-shuffle l2 clip,
    // plus optional direct BF16 paged KV pool write (full-attention layers).
    const int h = bid - kM * q_heads;
    const int c = h * kHeadDim + tid;
    float w0, w1, w2, w3;
    if (!is_full) {
      w0 = bf2f(k_sconv[c * 4 + 0]);
      w1 = bf2f(k_sconv[c * 4 + 1]);
      w2 = bf2f(k_sconv[c * 4 + 2]);
      w3 = bf2f(k_sconv[c * 4 + 3]);
    } else {
      w0 = bf2f(k_sconv[0 * kv_w + c]);
      w1 = bf2f(k_sconv[1 * kv_w + c]);
      w2 = bf2f(k_sconv[2 * kv_w + c]);
      w3 = bf2f(k_sconv[3 * kv_w + c]);
    }
    float s0 = ck[c * 4 + 0], s1 = ck[c * 4 + 1];
    float s2 = ck[c * 4 + 2], s3 = ck[c * 4 + 3];
    float zt[kM];
    const float inv = is_full ? (1.f / 3.f) : rsqrtf(5.f);
    for (int t = 0; t < kM; ++t) {
      const float cur = bf2f(k_buf[static_cast<size_t>(t) * kv_w + c]);
      float conv;
      if (!is_full) {
        conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
      } else {
        const int dbase = t * dyn_stride + h * 4;
        const float dw0 = bf2f(dyn_wk[dbase + 0]);
        const float dw1 = bf2f(dyn_wk[dbase + 1]);
        const float dw2 = bf2f(dyn_wk[dbase + 2]);
        const float dw3 = bf2f(dyn_wk[dbase + 3]);
        conv = (w0 + dw0) * cur + (w1 + dw1) * s3 + (w2 + dw2) * s2 +
               (w3 + dw3) * s1;
      }
      const float sc = (conv + cur) * inv;
      zt[t] = bf2f(f2bf(sc));
      s0 = s1; s1 = s2; s2 = s3; s3 = cur;
      if (ck_snap != nullptr) {
        float* sp = ck_snap + (static_cast<size_t>(t) * kv_w + c) * 4;
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
      }
    }
    ck[c * 4 + 0] = s0; ck[c * 4 + 1] = s1;
    ck[c * 4 + 2] = s2; ck[c * 4 + 3] = s3;
    const int base_pos = (k_pool != nullptr && pos_scalar) ? (*d_pos) : 0;
    for (int t = 0; t < kM; ++t) {
      const float z = zt[t];
      const float tot = block128_sum(z * z, sh);
      const float mul = fminf(1.f, qk_thr / (sqrtf(tot) + 1e-6f));
      const bf16 out_v = f2bf(z * mul);
      k_conv[static_cast<size_t>(t) * kv_w + c] = out_v;
      if (k_pool != nullptr) {
        const int p = pos_scalar ? (base_pos + t) : d_pos[t];
        const size_t ppos = si6_paged_kv_pos(p, block_table);
        k_pool[ppos * kv_w + c] = out_v;
      }
      __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  if (bid < kM * q_heads + 2 * kv_heads) {
    // V head h: sconv then warp-shuffle head rmsnorm + optional direct KV write.
    const int h = bid - kM * q_heads - kv_heads;
    const int c = h * kHeadDim + tid;
    float w0, w1, w2, w3;
    if (!is_full) {
      w0 = bf2f(v_sconv[c * 4 + 0]);
      w1 = bf2f(v_sconv[c * 4 + 1]);
      w2 = bf2f(v_sconv[c * 4 + 2]);
      w3 = bf2f(v_sconv[c * 4 + 3]);
    } else {
      w0 = bf2f(v_sconv[0 * kv_w + c]);
      w1 = bf2f(v_sconv[1 * kv_w + c]);
      w2 = bf2f(v_sconv[2 * kv_w + c]);
      w3 = bf2f(v_sconv[3 * kv_w + c]);
    }
    float s0 = cv[c * 4 + 0], s1 = cv[c * 4 + 1];
    float s2 = cv[c * 4 + 2], s3 = cv[c * 4 + 3];
    float zt[kM];
    const float inv = is_full ? (1.f / 3.f) : rsqrtf(5.f);
    for (int t = 0; t < kM; ++t) {
      const float cur = bf2f(v_buf[static_cast<size_t>(t) * kv_w + c]);
      float conv;
      if (!is_full) {
        conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
      } else {
        const int dbase = t * dyn_stride + h * 4;
        const float dw0 = bf2f(dyn_wv[dbase + 0]);
        const float dw1 = bf2f(dyn_wv[dbase + 1]);
        const float dw2 = bf2f(dyn_wv[dbase + 2]);
        const float dw3 = bf2f(dyn_wv[dbase + 3]);
        conv = (w0 + dw0) * cur + (w1 + dw1) * s3 + (w2 + dw2) * s2 +
               (w3 + dw3) * s1;
      }
      const float sc = (conv + cur) * inv;
      zt[t] = bf2f(f2bf(sc));
      s0 = s1; s1 = s2; s2 = s3; s3 = cur;
      if (cv_snap != nullptr) {
        float* sp = cv_snap + (static_cast<size_t>(t) * kv_w + c) * 4;
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
      }
    }
    cv[c * 4 + 0] = s0; cv[c * 4 + 1] = s1;
    cv[c * 4 + 2] = s2; cv[c * 4 + 3] = s3;
    const int base_pos = (v_pool != nullptr && pos_scalar) ? (*d_pos) : 0;
    for (int t = 0; t < kM; ++t) {
      const float tot = block128_sum(zt[t] * zt[t], sh);
      const float sc = rsqrtf(tot / static_cast<float>(kHeadDim) + kEps);
      const bf16 out_v = f2bf(zt[t] * sc);
      v_conv[static_cast<size_t>(t) * kv_w + c] = out_v;
      if (v_pool != nullptr) {
        const int p = pos_scalar ? (base_pos + t) : d_pos[t];
        const size_t ppos = si6_paged_kv_pos(p, block_table);
        v_pool[ppos * kv_w + c] = out_v;
      }
      __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  // Rel head h: all kM tokens packed into 1 block (16 lanes per token, 0 syncs!).
  const int h = bid - (kM * q_heads + 2 * kv_heads);
  const int mi = tid >> 4;    // 0..7
  const int d = tid & 15;     // 0..15
  if (mi < kM) {
    const size_t base = (static_cast<size_t>(mi) * q_heads + h) * kRelDim;
    const float z = bf2f(rel_buf[base + d]) * bf2f(rel_scale[h * kRelDim + d]);
    float s = z * z;
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1, 16);
    const float mul = fminf(1.f, rel_thr / (sqrtf(s) + 1e-6f));
    float tau = 1.f;
    if (is_full)
      tau = pos_log_tau(d_pos, mi, pos_scalar, log_alpha, log_floor);
    bf16 v = f2bf(z * mul);
    if (is_full) v = f2bf(bf2f(v) * tau);
    rel_buf[base + d] = v;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <int kM>
inline void launch_fused_qkv_rel_post_sconv_m8(
    bf16* q_buf, const bf16* q_scale, bf16* k_buf, const bf16* k_sconv,
    const bf16* dyn_wk, float* ck, float* ck_snap, bf16* k_conv,
    bf16* v_buf, const bf16* v_sconv, const bf16* dyn_wv, float* cv,
    float* cv_snap, bf16* v_conv, bf16* rel_buf, const bf16* rel_scale,
    const int* d_pos, bool pos_scalar, int dyn_stride, bool is_full,
    cudaStream_t st, int q_heads = kQHeads, int kv_heads = kKVHeads,
    bf16* k_pool = nullptr, bf16* v_pool = nullptr,
    const int32_t* block_table = nullptr) {
  const int blocks = kM * q_heads + 2 * kv_heads + q_heads;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fused_qkv_rel_post_sconv_m8_kernel<kM>, q_buf,
                     q_scale, k_buf, k_sconv, dyn_wk, ck, ck_snap, k_conv,
                     v_buf, v_sconv, dyn_wv, cv, cv_snap, v_conv, rel_buf,
                     rel_scale, d_pos, pos_scalar, dyn_stride, is_full, kQkClip,
                     kRelClip, kLogAlpha, kLogFloor, q_heads, kv_heads, k_pool,
                     v_pool, block_table);
}

// ---- Wo stage: W8A16 mma (production linear_fp8_m_kernel) ----------------

template <int kM>
__device__ void wo_accum(int row0, const bf16* x, const uint8_t* w_u8,
                         int in_n, int out_n, __half2* s_x_flat,
                         float* s_red_flat) {
  constexpr int kSplitK = 8;
  constexpr int kTileK = 1024;
  constexpr int kTileK2 = kTileK >> 1;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int r0 = row0 + group_id;
  const int r8 = r0 + 8;
  const bool valid0 = r0 < out_n;
  const bool valid8 = r8 < out_n;
  const uint8_t* wr0 =
      valid0 ? w_u8 + static_cast<size_t>(r0) * in_n : nullptr;
  const uint8_t* wr8 =
      valid8 ? w_u8 + static_cast<size_t>(r8) * in_n : nullptr;
  const __half2 bias = __float2half2_rn(1152.f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int kt = 0; kt < in_n; kt += kTileK) {
    const int k_rem = min(kTileK, in_n - kt);
    const int k_rem2 = k_rem >> 1;
    const int total = kM * k_rem2;
    for (int idx = threadIdx.x; idx < total; idx += kSplitK * 32) {
      const int mi = idx / k_rem2;
      const int j = idx - mi * k_rem2;
      const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
          x + static_cast<size_t>(mi) * in_n + kt)[j];
      s_x_flat[mi * (kTileK2 + 4) + j] =
          __float22half2_rn(__bfloat1622float2(b2));
    }
    __syncthreads();
    for (int k64 = warp_id * 64; k64 < k_rem; k64 += kSplitK * 64) {
      const int base_k = kt + k64 + (tid_g << 4);
      const uint4 v0 = valid0
          ? __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k))
          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v8 = valid8
          ? __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k))
          : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (group_id << 2) | s;
        const uint32_t w0_0 = __shfl_sync(0xFFFFFFFFu, v0.x, src);
        const uint32_t w0_1 = __shfl_sync(0xFFFFFFFFu, v0.y, src);
        const uint32_t w0_2 = __shfl_sync(0xFFFFFFFFu, v0.z, src);
        const uint32_t w0_3 = __shfl_sync(0xFFFFFFFFu, v0.w, src);
        const uint32_t w8_0 = __shfl_sync(0xFFFFFFFFu, v8.x, src);
        const uint32_t w8_1 = __shfl_sync(0xFFFFFFFFu, v8.y, src);
        const uint32_t w8_2 = __shfl_sync(0xFFFFFFFFu, v8.z, src);
        const uint32_t w8_3 = __shfl_sync(0xFFFFFFFFu, v8.w, src);
        const uint32_t a0 = u8x2_to_h2((tid_g < 2) ? w0_0 : w0_1, sel, bias);
        const uint32_t a2 = u8x2_to_h2((tid_g < 2) ? w0_2 : w0_3, sel, bias);
        const uint32_t a1 = u8x2_to_h2((tid_g < 2) ? w8_0 : w8_1, sel, bias);
        const uint32_t a3 = u8x2_to_h2((tid_g < 2) ? w8_2 : w8_3, sel, bias);
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(
                  &s_x_flat[group_id * (kTileK2 + 4) + kh2 + tid_g])
            : 0u;
        const uint32_t b1 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(
                  &s_x_flat[group_id * (kTileK2 + 4) + kh2 + tid_g + 4])
            : 0u;
        mma16816(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }
  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  s_red_flat[warp_id * 128 + group_id * 8 + c0] = d0;
  s_red_flat[warp_id * 128 + group_id * 8 + c1] = d1;
  s_red_flat[warp_id * 128 + (group_id + 8) * 8 + c0] = d2;
  s_red_flat[warp_id * 128 + (group_id + 8) * 8 + c1] = d3;
  __syncthreads();
}

template <int kM>
__global__ void wo_fp8_m_kernel(const bf16* x, const uint8_t* w_u8,
                                 const float* w_scale, bf16* out, int in_n,
                                 int out_n) {
  __shared__ __half2 s_x[kM][512 + 4];
  __shared__ float s_red[8][16][8];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int row0 = blockIdx.x * 16;
  const int r0 = row0 + group_id;
  const int r8 = r0 + 8;
  wo_accum<kM>(row0, x, w_u8, in_n, out_n,
               reinterpret_cast<__half2*>(s_x), &s_red[0][0][0]);
  if (warp_id == 0) {
    const int c0 = tid_g * 2, c1 = c0 + 1;
    if (r0 < out_n) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c0];
        out[static_cast<size_t>(c0) * out_n + r0] = f2bf(sum * sc0);
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c1];
        out[static_cast<size_t>(c1) * out_n + r0] = f2bf(sum * sc0);
      }
    }
    if (r8 < out_n) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c0];
        out[static_cast<size_t>(c0) * out_n + r8] = f2bf(sum * sc8);
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c1];
        out[static_cast<size_t>(c1) * out_n + r8] = f2bf(sum * sc8);
      }
    }
  }
}

// F3: Wo + static attn_sconv4 + FP32 residual + optional bs copy, one launch.
template <int kM>
__global__ void fused_wo_sconv_res_fp8_m8_kernel(
    const bf16* attn_out, const uint8_t* wo, const float* wo_scale,
    const bf16* attn_sconv, float* ca, float* ca_snap, const bf16* h_cur,
    float* residual, bf16* sconv_out, bf16* bs_dst, bf16* wo_out) {
  constexpr int kOut = kH;
  __shared__ __half2 s_x[kM][512 + 4];
  __shared__ float s_red[8][16][8];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int row0 = blockIdx.x * 16;
  wo_accum<kM>(row0, attn_out, wo, kQWidth, kOut,
               reinterpret_cast<__half2*>(s_x), &s_red[0][0][0]);

  if (warp_id != 0) return;
  const int c0 = tid_g * 2, c1 = c0 + 1;
  const int r0 = row0 + group_id;
  const int r8 = r0 + 8;

  // Exact baseline Wo stores (optional diagnostic output).
  if (wo_out != nullptr) {
    if (r0 < kOut) {
      const float sc0 = wo_scale[r0];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c0];
        wo_out[static_cast<size_t>(c0) * kOut + r0] = f2bf(sum * sc0);
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c1];
        wo_out[static_cast<size_t>(c1) * kOut + r0] = f2bf(sum * sc0);
      }
    }
    if (r8 < kOut) {
      const float sc8 = wo_scale[r8];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c0];
        wo_out[static_cast<size_t>(c0) * kOut + r8] = f2bf(sum * sc8);
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c1];
        wo_out[static_cast<size_t>(c1) * kOut + r8] = f2bf(sum * sc8);
      }
    }
  }

  // One lane per output channel runs the m-token sconv recurrence.
  if (tid_g == 0 && r0 < kOut) {
    const int d = r0;
    const float w0 = bf2f(attn_sconv[d * 4 + 0]);
    const float w1 = bf2f(attn_sconv[d * 4 + 1]);
    const float w2 = bf2f(attn_sconv[d * 4 + 2]);
    const float w3 = bf2f(attn_sconv[d * 4 + 3]);
    float s0 = ca[d * 4 + 0], s1 = ca[d * 4 + 1];
    float s2 = ca[d * 4 + 2], s3 = ca[d * 4 + 3];
    const float sc = wo_scale[d];
    for (int t = 0; t < kM; ++t) {
      float sum = 0.f;
      for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][t];
      const float cur = bf2f(f2bf(sum * sc));
      const float conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
      const float outv = bf2f(f2bf((conv + cur) * rsqrtf(5.f)));
      sconv_out[static_cast<size_t>(t) * kOut + d] = f2bf(outv);
      s0 = s1; s1 = s2; s2 = s3; s3 = cur;
      if (ca_snap != nullptr) {
        float* sp = ca_snap + (static_cast<size_t>(t) * kOut + d) * 4;
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
      }
      if (bs_dst != nullptr) {
        residual[static_cast<size_t>(t) * kOut + d] = outv;
        bs_dst[static_cast<size_t>(t) * kOut + d] =
            h_cur[static_cast<size_t>(t) * kOut + d];
      } else {
        residual[static_cast<size_t>(t) * kOut + d] =
            bf2f(h_cur[static_cast<size_t>(t) * kOut + d]) + outv;
      }
    }
    ca[d * 4 + 0] = s0; ca[d * 4 + 1] = s1;
    ca[d * 4 + 2] = s2; ca[d * 4 + 3] = s3;
  }
  if (tid_g == 1 && r8 < kOut) {
    const int d = r8;
    const float w0 = bf2f(attn_sconv[d * 4 + 0]);
    const float w1 = bf2f(attn_sconv[d * 4 + 1]);
    const float w2 = bf2f(attn_sconv[d * 4 + 2]);
    const float w3 = bf2f(attn_sconv[d * 4 + 3]);
    float s0 = ca[d * 4 + 0], s1 = ca[d * 4 + 1];
    float s2 = ca[d * 4 + 2], s3 = ca[d * 4 + 3];
    const float sc = wo_scale[d];
    for (int t = 0; t < kM; ++t) {
      float sum = 0.f;
      for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][t];
      const float cur = bf2f(f2bf(sum * sc));
      const float conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
      const float outv = bf2f(f2bf((conv + cur) * rsqrtf(5.f)));
      sconv_out[static_cast<size_t>(t) * kOut + d] = f2bf(outv);
      s0 = s1; s1 = s2; s2 = s3; s3 = cur;
      if (ca_snap != nullptr) {
        float* sp = ca_snap + (static_cast<size_t>(t) * kOut + d) * 4;
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
      }
      if (bs_dst != nullptr) {
        residual[static_cast<size_t>(t) * kOut + d] = outv;
        bs_dst[static_cast<size_t>(t) * kOut + d] =
            h_cur[static_cast<size_t>(t) * kOut + d];
      } else {
        residual[static_cast<size_t>(t) * kOut + d] =
            bf2f(h_cur[static_cast<size_t>(t) * kOut + d]) + outv;
      }
    }
    ca[d * 4 + 0] = s0; ca[d * 4 + 1] = s1;
    ca[d * 4 + 2] = s2; ca[d * 4 + 3] = s3;
  }
}

inline void launch_fused_wo_sconv_res_fp8_m8(
    const bf16* attn_out, const uint8_t* wo, const float* wo_scale,
    const bf16* attn_sconv, float* ca, float* ca_snap, const bf16* h_cur,
    float* residual, bf16* sconv_out, bf16* bs_dst, bf16* wo_out, int m,
    cudaStream_t st) {
  if (m < 2 || m > kMaxM)
    throw std::invalid_argument(
        "launch_fused_wo_sconv_res_fp8_m8 expects 2<=m<=8");
  const int blocks = (kH + 15) / 16;  // 144
  switch (m) {
    case 2:
      fused_wo_sconv_res_fp8_m8_kernel<2><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 3:
      fused_wo_sconv_res_fp8_m8_kernel<3><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 4:
      fused_wo_sconv_res_fp8_m8_kernel<4><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 5:
      fused_wo_sconv_res_fp8_m8_kernel<5><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 6:
      fused_wo_sconv_res_fp8_m8_kernel<6><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 7:
      fused_wo_sconv_res_fp8_m8_kernel<7><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    case 8:
      fused_wo_sconv_res_fp8_m8_kernel<8><<<blocks, 256, 0, st>>>(
          attn_out, wo, wo_scale, attn_sconv, ca, ca_snap, h_cur, residual,
          sconv_out, bs_dst, wo_out);
      break;
    default:
      throw std::invalid_argument(
          "launch_fused_wo_sconv_res_fp8_m8 expects 2<=m<=8");
  }
}

// Wave 134: Sharded Wo W8A16 mma -> FP32 partial [m, 2304] for exact TP all-reduce.
template <int kM>
__global__ void wo_fp8_f32_m_kernel(const bf16* x, const uint8_t* w_u8,
                                    const float* w_scale, float* out_f32,
                                    int in_n, int out_n) {
  __shared__ __half2 s_x[kM][512 + 4];
  __shared__ float s_red[8][16][8];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int row0 = blockIdx.x * 16;
  const int r0 = row0 + group_id;
  const int r8 = r0 + 8;
  wo_accum<kM>(row0, x, w_u8, in_n, out_n,
               reinterpret_cast<__half2*>(s_x), &s_red[0][0][0]);
  if (warp_id == 0) {
    const int c0 = tid_g * 2, c1 = c0 + 1;
    if (r0 < out_n) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c0];
        out_f32[static_cast<size_t>(c0) * out_n + r0] = sum * sc0;
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id][c1];
        out_f32[static_cast<size_t>(c1) * out_n + r0] = sum * sc0;
      }
    }
    if (r8 < out_n) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c0];
        out_f32[static_cast<size_t>(c0) * out_n + r8] = sum * sc8;
      }
      if (c1 < kM) {
        float sum = 0.f;
        for (int w = 0; w < 8; ++w) sum += s_red[w][group_id + 8][c1];
        out_f32[static_cast<size_t>(c1) * out_n + r8] = sum * sc8;
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Single-wave SM90 sharded Wo W8A16 mma -> FP32 partial [m, 2304].
// 32 rows/CTA (72 CTAs <= 78 H20 SMs = 1 wave!), 12 warps (6 per 16-row half)
// -> exact 2 balanced k64 chunks/warp on TP=4 (in_n=768), HALF s_x reads,
// + Hopper PDL wait (from attention_splitkv_m8_reduce) & launch_dependents
// (into tp_allreduce_sconv_res_f32_m8).
template <int kM>
__global__ void wo_fp8_f32_m_32r_kernel(const bf16* x, const uint8_t* w_u8,
                                        const float* w_scale, float* out_f32,
                                        int in_n, int out_n) {
  constexpr int kHalfWarps = 6;
  constexpr int kTileK = 1024;
  constexpr int kTileK2 = kTileK >> 1;
  __shared__ __half2 s_x[kM][kTileK2 + 4];
  __shared__ float s_red[2][kHalfWarps][16][8];
  const int warp_id = threadIdx.x >> 5;
  const int half_id = (warp_id >= kHalfWarps) ? 1 : 0;
  const int w6 = warp_id - half_id * kHalfWarps;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int r0 = blockIdx.x * 32 + half_id * 16 + group_id;
  const int r8 = r0 + 8;
  const bool valid0 = r0 < out_n;
  const bool valid8 = r8 < out_n;
  const uint8_t* wr0 =
      valid0 ? w_u8 + static_cast<size_t>(r0) * in_n : nullptr;
  const uint8_t* wr8 =
      valid8 ? w_u8 + static_cast<size_t>(r8) * in_n : nullptr;
  const __half2 bias = __float2half2_rn(1152.f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int kt = 0; kt < in_n; kt += kTileK) {
    const int k_rem = min(kTileK, in_n - kt);
    const int k_rem2 = k_rem >> 1;
    const int total = kM * k_rem2;
    for (int idx = threadIdx.x; idx < total; idx += 384) {
      const int mi = idx / k_rem2;
      const int j = idx - mi * k_rem2;
      const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
          x + static_cast<size_t>(mi) * in_n + kt)[j];
      s_x[mi][j] = __float22half2_rn(__bfloat1622float2(b2));
    }
    __syncthreads();
    for (int k64 = w6 * 64; k64 < k_rem; k64 += kHalfWarps * 64) {
      const int base_k = kt + k64 + (tid_g << 4);
      const uint4 v0 = valid0
          ? __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k))
          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v8 = valid8
          ? __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k))
          : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (group_id << 2) | s;
        const uint32_t w0_0 = __shfl_sync(0xFFFFFFFFu, v0.x, src);
        const uint32_t w0_1 = __shfl_sync(0xFFFFFFFFu, v0.y, src);
        const uint32_t w0_2 = __shfl_sync(0xFFFFFFFFu, v0.z, src);
        const uint32_t w0_3 = __shfl_sync(0xFFFFFFFFu, v0.w, src);
        const uint32_t w8_0 = __shfl_sync(0xFFFFFFFFu, v8.x, src);
        const uint32_t w8_1 = __shfl_sync(0xFFFFFFFFu, v8.y, src);
        const uint32_t w8_2 = __shfl_sync(0xFFFFFFFFu, v8.z, src);
        const uint32_t w8_3 = __shfl_sync(0xFFFFFFFFu, v8.w, src);
        const uint32_t a0 = u8x2_to_h2((tid_g < 2) ? w0_0 : w0_1, sel, bias);
        const uint32_t a2 = u8x2_to_h2((tid_g < 2) ? w0_2 : w0_3, sel, bias);
        const uint32_t a1 = u8x2_to_h2((tid_g < 2) ? w8_0 : w8_1, sel, bias);
        const uint32_t a3 = u8x2_to_h2((tid_g < 2) ? w8_2 : w8_3, sel, bias);
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g])
            : 0u;
        const uint32_t b1 = (group_id < kM)
            ? *reinterpret_cast<const uint32_t*>(
                  &s_x[group_id][kh2 + tid_g + 4])
            : 0u;
        mma16816(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    if (kt + kTileK < in_n) __syncthreads();
  }

  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  s_red[half_id][w6][group_id][c0] = d0;
  s_red[half_id][w6][group_id][c1] = d1;
  s_red[half_id][w6][group_id + 8][c0] = d2;
  s_red[half_id][w6][group_id + 8][c1] = d3;
  __syncthreads();

  if (w6 == 0) {
    if (valid0) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w)
          sum += s_red[half_id][w][group_id][c0];
        out_f32[static_cast<size_t>(c0) * out_n + r0] = sum * sc0;
      }
      if (c1 < kM) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w)
          sum += s_red[half_id][w][group_id][c1];
        out_f32[static_cast<size_t>(c1) * out_n + r0] = sum * sc0;
      }
    }
    if (valid8) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w)
          sum += s_red[half_id][w][group_id + 8][c0];
        out_f32[static_cast<size_t>(c0) * out_n + r8] = sum * sc8;
      }
      if (c1 < kM) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w)
          sum += s_red[half_id][w][group_id + 8][c1];
        out_f32[static_cast<size_t>(c1) * out_n + r8] = sum * sc8;
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

inline void launch_wo_fp8_tp_partial_m8(
    const bf16* attn_out, const uint8_t* wo, const float* wo_scale,
    float* out_f32, int m, int in_n, cudaStream_t st) {
  if (m < 2 || m > kMaxM)
    throw std::invalid_argument(
        "launch_wo_fp8_tp_partial_m8 expects 2<=m<=8");
  const int blocks = (kH + 31) / 32;  // 72
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  switch (m) {
    case 2: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<2>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 3: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<3>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 4: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<4>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 5: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<5>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 6: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<6>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 7: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<7>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    case 8: cudaLaunchKernelEx(&cfg, wo_fp8_f32_m_32r_kernel<8>, attn_out, wo, wo_scale, out_f32, in_n, kH); break;
    default: throw std::invalid_argument("launch_wo_fp8_tp_partial_m8 expects 2<=m<=8");
  }
}

}  // namespace si6m8
