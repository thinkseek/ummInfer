// SPDX-License-Identifier: Apache-2.0
//
// Standalone P3b hot-swappable CUDA decode kernel pack for Qwen3-ASR-1.7B/0.6B.
//
// Compile to .cubin in < 2 seconds (no engine rebuild, zero weight reload):
//   nvcc --cubin -arch=sm_90a -O3 -I<repo>/native/umm_asr_native \
//        native/umm_asr_native/asr_kernels_hot.cu -o asr_hot.cubin
//
// ABI contract (extern "C" signatures MUST match cuda_kernels.cu dispatch):
//   - asr_hot_rms_norm_2048_to_f16_scaled
//   - asr_hot_rms_norm_to_f16_scaled
//   - asr_hot_rms_norm_2048_bf16
//   - asr_hot_gemv_fp8_qkv_m1
//   - asr_hot_gemv_fp8_add_residual_m1
//   - asr_hot_gemv_fp8_swiglu_m1
//   - asr_hot_gemv_fp8_argmax_stage1
//   - asr_hot_gqa_decode_splitkv_gqa2_128
//   - asr_hot_gqa_decode_splitkv_1head_128
//   - asr_hot_gqa_decode_splitkv_reduce_to_f16_scaled_128
//   - asr_hot_gqa_decode_splitkv_reduce_128

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "decode_helpers.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using Fp16 = __half;

using umminfer::native::AsrAttnWindow;
using umminfer::native::AsrMultiGemvRowLoc;
using umminfer::native::asr_multi_gemv_locate_row;
using umminfer::native::asr_split_kv_bounds;

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kFp16PreScale = 1.0f / 32.0f;
constexpr float kFp16PostScale = 32.0f;

__device__ __forceinline__ float bf(const Bf16& x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 ld_ro_u4(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ void dot16_fp8_f16_u4(
    const uint4& w4, const uint4& x0, const uint4& x1, __half2& h0,
    __half2& h1) {
  const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w4);
  const __half2* x0h = reinterpret_cast<const __half2*>(&x0);
  const __half2* x1h = reinterpret_cast<const __half2*>(&x1);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const uint32_t w_lo = wu[2 * q];
    const uint32_t w_hi = wu[2 * q + 1];
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w_lo & 0xFFFFu), __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w_lo >> 16), __NV_E4M3);
    const __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w_hi & 0xFFFFu), __NV_E4M3);
    const __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w_hi >> 16), __NV_E4M3);
    const __half2* xh = (q == 0) ? x0h : x1h;
    h0 = __hfma2(*reinterpret_cast<const __half2*>(&r0), xh[0], h0);
    h1 = __hfma2(*reinterpret_cast<const __half2*>(&r1), xh[1], h1);
    h0 = __hfma2(*reinterpret_cast<const __half2*>(&r2), xh[2], h0);
    h1 = __hfma2(*reinterpret_cast<const __half2*>(&r3), xh[3], h1);
  }
}

__device__ __forceinline__ float gemv_warp_dot_fp8_f16_m1(
    const uint8_t* __restrict__ wr_bytes, const Fp16* __restrict__ x_f16, int k,
    int lane) {
  const uint4* wr = reinterpret_cast<const uint4*>(wr_bytes);
  const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
  const int vec16 = k >> 4;
  float acc = 0.0f;
  int i = lane;
  for (; i + 96 < vec16; i += 128) {
    const uint4 w0 = ld_cs_u4(wr + i);
    const uint4 w1 = ld_cs_u4(wr + i + 32);
    const uint4 w2 = ld_cs_u4(wr + i + 64);
    const uint4 w3 = ld_cs_u4(wr + i + 96);
    __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1 = __floats2half2_rn(0.0f, 0.0f);
    dot16_fp8_f16_u4(w0, ld_ro_u4(xv + 2 * i), ld_ro_u4(xv + 2 * i + 1), h0,
                     h1);
    dot16_fp8_f16_u4(w1, ld_ro_u4(xv + 2 * (i + 32)),
                     ld_ro_u4(xv + 2 * (i + 32) + 1), h0, h1);
    dot16_fp8_f16_u4(w2, ld_ro_u4(xv + 2 * (i + 64)),
                     ld_ro_u4(xv + 2 * (i + 64) + 1), h0, h1);
    dot16_fp8_f16_u4(w3, ld_ro_u4(xv + 2 * (i + 96)),
                     ld_ro_u4(xv + 2 * (i + 96) + 1), h0, h1);
    const float2 s = __half22float2(__hadd2(h0, h1));
    acc += s.x + s.y;
  }
  if (i < vec16) {
    __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1 = __floats2half2_rn(0.0f, 0.0f);
    for (; i < vec16; i += 32) {
      const uint4 w0 = ld_cs_u4(wr + i);
      dot16_fp8_f16_u4(w0, ld_ro_u4(xv + 2 * i), ld_ro_u4(xv + 2 * i + 1), h0,
                       h1);
    }
    const float2 s = __half22float2(__hadd2(h0, h1));
    acc += s.x + s.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  return acc;
}

__device__ __forceinline__ void gemv_warp_dot2_fp8_f16_m1(
    const uint8_t* __restrict__ wr0_bytes,
    const uint8_t* __restrict__ wr1_bytes, const Fp16* __restrict__ x_f16,
    int k, int lane, float& out0, float& out1) {
  const uint4* wr0 = reinterpret_cast<const uint4*>(wr0_bytes);
  const uint4* wr1 = reinterpret_cast<const uint4*>(wr1_bytes);
  const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
  const int vec16 = k >> 4;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = lane;
  for (; i + 32 < vec16; i += 64) {
    const uint4 w0a = ld_cs_u4(wr0 + i);
    const uint4 w1a = ld_cs_u4(wr1 + i);
    const uint4 w0b = ld_cs_u4(wr0 + i + 32);
    const uint4 w1b = ld_cs_u4(wr1 + i + 32);
    const uint4 x0a = ld_ro_u4(xv + 2 * i);
    const uint4 x0b = ld_ro_u4(xv + 2 * i + 1);
    const uint4 x1a = ld_ro_u4(xv + 2 * (i + 32));
    const uint4 x1b = ld_ro_u4(xv + 2 * (i + 32) + 1);
    __half2 h0a = __floats2half2_rn(0.0f, 0.0f);
    __half2 h0b = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1a = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1b = __floats2half2_rn(0.0f, 0.0f);
    dot16_fp8_f16_u4(w0a, x0a, x0b, h0a, h0b);
    dot16_fp8_f16_u4(w1a, x0a, x0b, h1a, h1b);
    dot16_fp8_f16_u4(w0b, x1a, x1b, h0a, h0b);
    dot16_fp8_f16_u4(w1b, x1a, x1b, h1a, h1b);
    const float2 f0 = __half22float2(__hadd2(h0a, h0b));
    const float2 f1 = __half22float2(__hadd2(h1a, h1b));
    acc0 += f0.x + f0.y;
    acc1 += f1.x + f1.y;
  }
  if (i < vec16) {
    __half2 h0a = __floats2half2_rn(0.0f, 0.0f);
    __half2 h0b = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1a = __floats2half2_rn(0.0f, 0.0f);
    __half2 h1b = __floats2half2_rn(0.0f, 0.0f);
    for (; i < vec16; i += 32) {
      const uint4 w0a = ld_cs_u4(wr0 + i);
      const uint4 w1a = ld_cs_u4(wr1 + i);
      const uint4 x0a = ld_ro_u4(xv + 2 * i);
      const uint4 x0b = ld_ro_u4(xv + 2 * i + 1);
      dot16_fp8_f16_u4(w0a, x0a, x0b, h0a, h0b);
      dot16_fp8_f16_u4(w1a, x0a, x0b, h1a, h1b);
    }
    const float2 f0 = __half22float2(__hadd2(h0a, h0b));
    const float2 f1 = __half22float2(__hadd2(h1a, h1b));
    acc0 += f0.x + f0.y;
    acc1 += f1.x + f1.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }
  out0 = acc0;
  out1 = acc1;
}

}  // namespace

// ---- RMSNorm Kernels --------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256)
    asr_hot_rms_norm_2048_to_f16_scaled(const Bf16* __restrict__ x,
                                        const Bf16* __restrict__ w,
                                        Fp16* __restrict__ out_f16, float eps) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* ov = reinterpret_cast<uint4*>(out_f16);

  __shared__ float warp_sums[8];
  __shared__ float s_inv;

  const uint4 raw = __ldg(xv + tid);
  const uint32_t* xu = reinterpret_cast<const uint32_t*>(&raw);
  const float2 f0 = bf16x2_to_f32x2_fast(xu[0]);
  const float2 f1 = bf16x2_to_f32x2_fast(xu[1]);
  const float2 f2 = bf16x2_to_f32x2_fast(xu[2]);
  const float2 f3 = bf16x2_to_f32x2_fast(xu[3]);
  float sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, 0.0f)) +
              fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, 0.0f)) +
              fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, 0.0f)) +
              fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, 0.0f));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_sums[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    sum = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) s_inv = rsqrtf(sum * (1.0f / 2048.0f) + eps) * kFp16PreScale;
  }
  __syncthreads();
  const float inv = s_inv;

  const uint4 wraw = __ldg(wv + tid);
  const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wraw);
  const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
  const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
  const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
  const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
  uint4 oraw;
  __half2* oh = reinterpret_cast<__half2*>(&oraw);
  oh[0] = __floats2half2_rn(f0.x * inv * w0.x, f0.y * inv * w0.y);
  oh[1] = __floats2half2_rn(f1.x * inv * w1.x, f1.y * inv * w1.y);
  oh[2] = __floats2half2_rn(f2.x * inv * w2.x, f2.y * inv * w2.y);
  oh[3] = __floats2half2_rn(f3.x * inv * w3.x, f3.y * inv * w3.y);
  ov[tid] = oraw;
}

extern "C" __global__ void __launch_bounds__(256)
    asr_hot_rms_norm_to_f16_scaled(const Bf16* __restrict__ x,
                                   const Bf16* __restrict__ w,
                                   Fp16* __restrict__ out_f16, int dim,
                                   float eps) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int vecs = dim >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* ov = reinterpret_cast<uint4*>(out_f16);

  __shared__ float warp_sums[8];
  __shared__ float s_inv;

  uint4 reg_x[4];
  float sum = 0.0f;
  int ri = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = __ldg(xv + i);
    if (ri < 4) reg_x[ri++] = raw;
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(xu[e]);
      sum = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_sums[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    sum = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0)
      s_inv = rsqrtf(sum / static_cast<float>(dim) + eps) * kFp16PreScale;
  }
  __syncthreads();
  const float inv = s_inv;

  ri = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = (ri < 4) ? reg_x[ri++] : __ldg(xv + i);
    const uint4 wraw = __ldg(wv + i);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(&raw);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wraw);
    uint4 oraw;
    __half2* oh = reinterpret_cast<__half2*>(&oraw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = bf16x2_to_f32x2_fast(xu[e]);
      const float2 wf = bf16x2_to_f32x2_fast(wu[e]);
      oh[e] = __floats2half2_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
    }
    ov[i] = oraw;
  }
}

extern "C" __global__ void __launch_bounds__(256)
    asr_hot_rms_norm_2048_bf16(const Bf16* __restrict__ x,
                               const Bf16* __restrict__ w,
                               Bf16* __restrict__ out, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 2048);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * 2048);

  __shared__ float warp_sums[8];
  __shared__ float s_inv;

  const uint4 raw = __ldg(xv + tid);
  const uint32_t* xu = reinterpret_cast<const uint32_t*>(&raw);
  const float2 f0 = bf16x2_to_f32x2_fast(xu[0]);
  const float2 f1 = bf16x2_to_f32x2_fast(xu[1]);
  const float2 f2 = bf16x2_to_f32x2_fast(xu[2]);
  const float2 f3 = bf16x2_to_f32x2_fast(xu[3]);
  float sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, 0.0f)) +
              fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, 0.0f)) +
              fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, 0.0f)) +
              fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, 0.0f));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_sums[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    sum = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) s_inv = rsqrtf(sum * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const uint4 wraw = __ldg(wv + tid);
  const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wraw);
  const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
  const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
  const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
  const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
  ob[0] = __floats2bfloat162_rn(f0.x * inv * w0.x, f0.y * inv * w0.y);
  ob[1] = __floats2bfloat162_rn(f1.x * inv * w1.x, f1.y * inv * w1.y);
  ob[2] = __floats2bfloat162_rn(f2.x * inv * w2.x, f2.y * inv * w2.y);
  ob[3] = __floats2bfloat162_rn(f3.x * inv * w3.x, f3.y * inv * w3.y);
  ov[tid] = oraw;
}

// ---- Hopper SM90 Row-Wise FP8 E4M3 Decode GEMV Kernels ----------------------

extern "C" __global__ void __launch_bounds__(128, 8) asr_hot_gemv_fp8_qkv_m1(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s0,
    const float* __restrict__ s1, const float* __restrict__ s2,
    Bf16* __restrict__ out0, Bf16* __restrict__ out1, Bf16* __restrict__ out2,
    int n0, int n1, int n2, const Fp16* __restrict__ x_f16, int k) {
  const int n_out[3] = {n0, n1, n2};
  const uint8_t* w_arr[3] = {w0, w1, w2};
  const float* s_arr[3] = {s0, s1, s2};
  Bf16* out_arr[3] = {out0, out1, out2};

  const int pair_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int g0 = pair_idx * 2;
  const int g1 = g0 + 1;
  const AsrMultiGemvRowLoc loc0 = asr_multi_gemv_locate_row(g0, n_out, 3);
  if (loc0.proj < 0) return;
  const AsrMultiGemvRowLoc loc1 = asr_multi_gemv_locate_row(g1, n_out, 3);
  const bool has1 = (loc1.proj >= 0);

  const int lane = threadIdx.x & 31;
  const uint8_t* wr0 =
      w_arr[loc0.proj] + static_cast<size_t>(loc0.local_row) * k;
  const uint8_t* wr1 =
      has1 ? (w_arr[loc1.proj] + static_cast<size_t>(loc1.local_row) * k) : wr0;
  float d0 = 0.0f, d1 = 0.0f;
  gemv_warp_dot2_fp8_f16_m1(wr0, wr1, x_f16, k, lane, d0, d1);
  if (lane == 0) {
    out_arr[loc0.proj][loc0.local_row] = __float2bfloat16(
        d0 * (__ldg(s_arr[loc0.proj] + loc0.local_row) * kFp16PostScale));
    if (has1) {
      out_arr[loc1.proj][loc1.local_row] = __float2bfloat16(
          d1 * (__ldg(s_arr[loc1.proj] + loc1.local_row) * kFp16PostScale));
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    asr_hot_gemv_fp8_add_residual_m1(const uint8_t* __restrict__ w_fp8,
                                     const float* __restrict__ row_scales,
                                     const Fp16* __restrict__ x_f16,
                                     Bf16* __restrict__ y, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const float dot = gemv_warp_dot_fp8_f16_m1(
      w_fp8 + static_cast<size_t>(row) * k, x_f16, k, lane);
  if (lane == 0) {
    const float prod =
        bf(__float2bfloat16(dot * (__ldg(row_scales + row) * kFp16PostScale)));
    y[row] = __float2bfloat16(bf(y[row]) + prod);
  }
}

extern "C" __global__ void __launch_bounds__(128, 8) asr_hot_gemv_fp8_swiglu_m1(
    const uint8_t* __restrict__ wg_fp8, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu_fp8, const float* __restrict__ su,
    const Fp16* __restrict__ x_f16, Fp16* __restrict__ out_f16, int n_out,
    int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const uint4* wgr =
      reinterpret_cast<const uint4*>(wg_fp8 + static_cast<size_t>(row) * k);
  const uint4* wur =
      reinterpret_cast<const uint4*>(wu_fp8 + static_cast<size_t>(row) * k);
  const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
  const int vec16 = k >> 4;

  float ag = 0.0f, au = 0.0f;
  int i = lane;
  for (; i + 32 < vec16; i += 64) {
    const uint4 wg0 = ld_cs_u4(wgr + i);
    const uint4 wu0 = ld_cs_u4(wur + i);
    const uint4 wg1 = ld_cs_u4(wgr + i + 32);
    const uint4 wu1 = ld_cs_u4(wur + i + 32);
    const uint4 x0a = ld_ro_u4(xv + 2 * i);
    const uint4 x0b = ld_ro_u4(xv + 2 * i + 1);
    const uint4 x1a = ld_ro_u4(xv + 2 * (i + 32));
    const uint4 x1b = ld_ro_u4(xv + 2 * (i + 32) + 1);
    __half2 hg0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hg1 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hu0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hu1 = __floats2half2_rn(0.0f, 0.0f);
    dot16_fp8_f16_u4(wg0, x0a, x0b, hg0, hg1);
    dot16_fp8_f16_u4(wu0, x0a, x0b, hu0, hu1);
    dot16_fp8_f16_u4(wg1, x1a, x1b, hg0, hg1);
    dot16_fp8_f16_u4(wu1, x1a, x1b, hu0, hu1);
    const float2 fg = __half22float2(__hadd2(hg0, hg1));
    const float2 fu = __half22float2(__hadd2(hu0, hu1));
    ag += fg.x + fg.y;
    au += fu.x + fu.y;
  }
  if (i < vec16) {
    __half2 hg0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hg1 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hu0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 hu1 = __floats2half2_rn(0.0f, 0.0f);
    for (; i < vec16; i += 32) {
      const uint4 wg0 = ld_cs_u4(wgr + i);
      const uint4 wu0 = ld_cs_u4(wur + i);
      const uint4 x0a = ld_ro_u4(xv + 2 * i);
      const uint4 x0b = ld_ro_u4(xv + 2 * i + 1);
      dot16_fp8_f16_u4(wg0, x0a, x0b, hg0, hg1);
      dot16_fp8_f16_u4(wu0, x0a, x0b, hu0, hu1);
    }
    const float2 fg = __half22float2(__hadd2(hg0, hg1));
    const float2 fu = __half22float2(__hadd2(hu0, hu1));
    ag += fg.x + fg.y;
    au += fu.x + fu.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, off);
    au += __shfl_down_sync(0xffffffffu, au, off);
  }
  if (lane == 0) {
    const float g =
        bf(__float2bfloat16(ag * (__ldg(sg + row) * kFp16PostScale)));
    const float u =
        bf(__float2bfloat16(au * (__ldg(su + row) * kFp16PostScale)));
    const float act = u * g / (1.0f + expf(-g));
    out_f16[row] = __float2half_rn(act * kFp16PreScale);
  }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    asr_hot_gemv_fp8_argmax_stage1(const uint8_t* __restrict__ w_fp8,
                                   const float* __restrict__ row_scales,
                                   const Fp16* __restrict__ x_f16,
                                   float* __restrict__ part_val,
                                   int* __restrict__ part_idx, int n_out,
                                   int k) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int base_row = (blockIdx.x * 4 + wid) * 4;

  float best_v = -INFINITY;
  int best_i = base_row;
  if (base_row < n_out) {
    const int r0 = base_row;
    const int r1 = (base_row + 1 < n_out) ? (base_row + 1) : r0;
    const int r2 = (base_row + 2 < n_out) ? (base_row + 2) : r0;
    const int r3 = (base_row + 3 < n_out) ? (base_row + 3) : r0;
    const uint4* wr0 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r0) * k);
    const uint4* wr1 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r1) * k);
    const uint4* wr2 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r2) * k);
    const uint4* wr3 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r3) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
    const int vec16 = k >> 4;

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int i = lane;
    for (; i + 96 < vec16; i += 128) {
      __half2 ha[4], hb[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        ha[r] = __floats2half2_rn(0.0f, 0.0f);
        hb[r] = __floats2half2_rn(0.0f, 0.0f);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int idx = i + s * 32;
        const uint4 w0 = ld_cs_u4(wr0 + idx);
        const uint4 w1 = ld_cs_u4(wr1 + idx);
        const uint4 w2 = ld_cs_u4(wr2 + idx);
        const uint4 w3 = ld_cs_u4(wr3 + idx);
        const uint4 xa = ld_ro_u4(xv + 2 * idx);
        const uint4 xb = ld_ro_u4(xv + 2 * idx + 1);
        dot16_fp8_f16_u4(w0, xa, xb, ha[0], hb[0]);
        dot16_fp8_f16_u4(w1, xa, xb, ha[1], hb[1]);
        dot16_fp8_f16_u4(w2, xa, xb, ha[2], hb[2]);
        dot16_fp8_f16_u4(w3, xa, xb, ha[3], hb[3]);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float2 f = __half22float2(__hadd2(ha[r], hb[r]));
        a[r] += f.x + f.y;
      }
    }
    if (i < vec16) {
      __half2 ha[4], hb[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        ha[r] = __floats2half2_rn(0.0f, 0.0f);
        hb[r] = __floats2half2_rn(0.0f, 0.0f);
      }
      for (; i < vec16; i += 32) {
        const uint4 w0 = ld_cs_u4(wr0 + i);
        const uint4 w1 = ld_cs_u4(wr1 + i);
        const uint4 w2 = ld_cs_u4(wr2 + i);
        const uint4 w3 = ld_cs_u4(wr3 + i);
        const uint4 xa = ld_ro_u4(xv + 2 * i);
        const uint4 xb = ld_ro_u4(xv + 2 * i + 1);
        dot16_fp8_f16_u4(w0, xa, xb, ha[0], hb[0]);
        dot16_fp8_f16_u4(w1, xa, xb, ha[1], hb[1]);
        dot16_fp8_f16_u4(w2, xa, xb, ha[2], hb[2]);
        dot16_fp8_f16_u4(w3, xa, xb, ha[3], hb[3]);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float2 f = __half22float2(__hadd2(ha[r], hb[r]));
        a[r] += f.x + f.y;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a[0] += __shfl_down_sync(0xffffffffu, a[0], off);
      a[1] += __shfl_down_sync(0xffffffffu, a[1], off);
      a[2] += __shfl_down_sync(0xffffffffu, a[2], off);
      a[3] += __shfl_down_sync(0xffffffffu, a[3], off);
    }
    if (lane == 0) {
      best_v = a[0] * __ldg(row_scales + r0);
      best_i = r0;
      const int rs[3] = {base_row + 1, base_row + 2, base_row + 3};
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        if (rs[q] < n_out) {
          const float v = a[q + 1] * __ldg(row_scales + rs[q]);
          if (v > best_v || (v == best_v && rs[q] < best_i)) {
            best_v = v;
            best_i = rs[q];
          }
        }
      }
    }
  }

  __shared__ float sv[4];
  __shared__ int si[4];
  if (lane == 0) {
    sv[wid] = best_v;
    si[wid] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}

// ---- Split-KV-8 GQA Decode Attention Kernels (head_dim == 128) --------------

extern "C" __global__ void __launch_bounds__(256)
    asr_hot_gqa_decode_splitkv_gqa2_128(const Bf16* __restrict__ q,
                                        const Bf16* __restrict__ k,
                                        const Bf16* __restrict__ v,
                                        float* __restrict__ part_out,
                                        float* __restrict__ part_lse,
                                        int num_splits, int nqh, int nkh,
                                        const int* __restrict__ d_pos_ptr) {
  constexpr int kWarps = 8;
  constexpr int kHeadDim = 128;
  const int kvh = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qh0 = kvh * 2;
  const int qh1 = qh0 + 1;

  const int seq_len = (*d_pos_ptr) + 1;
  const AsrAttnWindow win = asr_split_kv_bounds(seq_len, sp, num_splits);
  if (win.lo >= win.hi) {
    if (tid == 0) {
      const size_t l0 = (static_cast<size_t>(qh0) * num_splits + sp) * 2;
      const size_t l1 = (static_cast<size_t>(qh1) * num_splits + sp) * 2;
      part_lse[l0 + 0] = -INFINITY;
      part_lse[l0 + 1] = 0.0f;
      part_lse[l1 + 0] = -INFINITY;
      part_lse[l1 + 1] = 0.0f;
    }
    return;
  }

  const float scale_log2e = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
  const uint2 qv0 = __ldg(
      reinterpret_cast<const uint2*>(q + static_cast<size_t>(qh0) * kHeadDim) +
      lane);
  const uint2 qv1 = __ldg(
      reinterpret_cast<const uint2*>(q + static_cast<size_t>(qh1) * kHeadDim) +
      lane);
  const float2 q0_01 = bf16x2_to_f32x2_fast(qv0.x);
  const float2 q0_23 = bf16x2_to_f32x2_fast(qv0.y);
  const float2 q1_01 = bf16x2_to_f32x2_fast(qv1.x);
  const float2 q1_23 = bf16x2_to_f32x2_fast(qv1.y);
  const float q0a = q0_01.x * scale_log2e, q0b = q0_01.y * scale_log2e;
  const float q0c = q0_23.x * scale_log2e, q0d = q0_23.y * scale_log2e;
  const float q1a = q1_01.x * scale_log2e, q1b = q1_01.y * scale_log2e;
  const float q1c = q1_23.x * scale_log2e, q1d = q1_23.y * scale_log2e;

  float m0 = -INFINITY, s0 = 0.0f;
  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float m1 = -INFINITY, s1 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

  for (int kj = win.lo + wid; kj < win.hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kv_off) + lane);
    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kv_off) + lane);
    const float2 k01 = bf16x2_to_f32x2_fast(kv.x);
    const float2 k23 = bf16x2_to_f32x2_fast(kv.y);

    float dot0 =
        fmaf(q0a, k01.x, fmaf(q0b, k01.y, fmaf(q0c, k23.x, q0d * k23.y)));
    float dot1 =
        fmaf(q1a, k01.x, fmaf(q1b, k01.y, fmaf(q1c, k23.x, q1d * k23.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
      dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
    }

    const float nm0 = fmaxf(m0, dot0);
    const float al0 = (s0 > 0.0f) ? exp2f(m0 - nm0) : 0.0f;
    const float p0 = exp2f(dot0 - nm0);
    s0 = fmaf(s0, al0, p0);
    m0 = nm0;

    const float nm1 = fmaxf(m1, dot1);
    const float al1 = (s1 > 0.0f) ? exp2f(m1 - nm1) : 0.0f;
    const float p1 = exp2f(dot1 - nm1);
    s1 = fmaf(s1, al1, p1);
    m1 = nm1;

    const float2 v01 = bf16x2_to_f32x2_fast(vv.x);
    const float2 v23 = bf16x2_to_f32x2_fast(vv.y);
    a00 = fmaf(a00, al0, p0 * v01.x);
    a01 = fmaf(a01, al0, p0 * v01.y);
    a02 = fmaf(a02, al0, p0 * v23.x);
    a03 = fmaf(a03, al0, p0 * v23.y);
    a10 = fmaf(a10, al1, p1 * v01.x);
    a11 = fmaf(a11, al1, p1 * v01.y);
    a12 = fmaf(a12, al1, p1 * v23.x);
    a13 = fmaf(a13, al1, p1 * v23.y);
  }

  __shared__ float sm_max[2][kWarps];
  __shared__ float sm_sum[2][kWarps];
  __shared__ float sm_acc[2][kWarps][kHeadDim];
  if (lane == 0) {
    sm_max[0][wid] = m0;
    sm_sum[0][wid] = s0;
    sm_max[1][wid] = m1;
    sm_sum[1][wid] = s1;
  }
  sm_acc[0][wid][lane * 4 + 0] = a00;
  sm_acc[0][wid][lane * 4 + 1] = a01;
  sm_acc[0][wid][lane * 4 + 2] = a02;
  sm_acc[0][wid][lane * 4 + 3] = a03;
  sm_acc[1][wid][lane * 4 + 0] = a10;
  sm_acc[1][wid][lane * 4 + 1] = a11;
  sm_acc[1][wid][lane * 4 + 2] = a12;
  sm_acc[1][wid][lane * 4 + 3] = a13;
  __syncthreads();

  if (wid < 2) {
    const int qh = (wid == 0) ? qh0 : qh1;
    float g_max = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      if (sm_sum[wid][w] > 0.0f) g_max = fmaxf(g_max, sm_max[wid][w]);
    float g_sum = 0.0f;
    float sc[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (sm_sum[wid][w] > 0.0f) {
        sc[w] = exp2f(sm_max[wid][w] - g_max);
        g_sum = fmaf(sm_sum[wid][w], sc[w], g_sum);
      } else {
        sc[w] = 0.0f;
      }
    }
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r.x = fmaf(sm_acc[wid][w][lane * 4 + 0], sc[w], r.x);
      r.y = fmaf(sm_acc[wid][w][lane * 4 + 1], sc[w], r.y);
      r.z = fmaf(sm_acc[wid][w][lane * 4 + 2], sc[w], r.z);
      r.w = fmaf(sm_acc[wid][w][lane * 4 + 3], sc[w], r.w);
    }
    const size_t slot = static_cast<size_t>(qh) * num_splits + sp;
    reinterpret_cast<float4*>(part_out + slot * kHeadDim)[lane] = r;
    if (lane == 0) {
      part_lse[slot * 2 + 0] = g_max;
      part_lse[slot * 2 + 1] = g_sum;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
    asr_hot_gqa_decode_splitkv_1head_128(const Bf16* __restrict__ q,
                                         const Bf16* __restrict__ k,
                                         const Bf16* __restrict__ v,
                                         float* __restrict__ part_out,
                                         float* __restrict__ part_lse,
                                         int num_splits, int nqh, int nkh,
                                         const int* __restrict__ d_pos_ptr) {
  constexpr int kWarps = 8;
  constexpr int kHeadDim = 128;
  const int qh = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh * nkh / nqh;

  const int seq_len = (*d_pos_ptr) + 1;
  const AsrAttnWindow win = asr_split_kv_bounds(seq_len, sp, num_splits);
  const size_t slot = static_cast<size_t>(qh) * num_splits + sp;
  if (win.lo >= win.hi) {
    if (tid == 0) {
      part_lse[slot * 2 + 0] = -INFINITY;
      part_lse[slot * 2 + 1] = 0.0f;
    }
    return;
  }

  const float scale_log2e = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
  const uint2 qv = __ldg(
      reinterpret_cast<const uint2*>(q + static_cast<size_t>(qh) * kHeadDim) +
      lane);
  const float2 q01 = bf16x2_to_f32x2_fast(qv.x);
  const float2 q23 = bf16x2_to_f32x2_fast(qv.y);
  const float qa = q01.x * scale_log2e, qb = q01.y * scale_log2e;
  const float qc = q23.x * scale_log2e, qd = q23.y * scale_log2e;

  float w_max = -INFINITY, w_sum = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int kj = win.lo + wid; kj < win.hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kv_off) + lane);
    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kv_off) + lane);
    const float2 k01 = bf16x2_to_f32x2_fast(kv.x);
    const float2 k23 = bf16x2_to_f32x2_fast(kv.y);
    float dot = fmaf(qa, k01.x, fmaf(qb, k01.y, fmaf(qc, k23.x, qd * k23.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float nm = fmaxf(w_max, dot);
    const float al = (w_sum > 0.0f) ? exp2f(w_max - nm) : 0.0f;
    const float p = exp2f(dot - nm);
    w_sum = fmaf(w_sum, al, p);
    w_max = nm;
    const float2 v01 = bf16x2_to_f32x2_fast(vv.x);
    const float2 v23 = bf16x2_to_f32x2_fast(vv.y);
    a0 = fmaf(a0, al, p * v01.x);
    a1 = fmaf(a1, al, p * v01.y);
    a2 = fmaf(a2, al, p * v23.x);
    a3 = fmaf(a3, al, p * v23.y);
  }

  __shared__ float sm_max[kWarps];
  __shared__ float sm_sum[kWarps];
  __shared__ float sm_acc[kWarps][kHeadDim];
  if (lane == 0) {
    sm_max[wid] = w_max;
    sm_sum[wid] = w_sum;
  }
  sm_acc[wid][lane * 4 + 0] = a0;
  sm_acc[wid][lane * 4 + 1] = a1;
  sm_acc[wid][lane * 4 + 2] = a2;
  sm_acc[wid][lane * 4 + 3] = a3;
  __syncthreads();

  if (wid == 0) {
    float g_max = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      if (sm_sum[w] > 0.0f) g_max = fmaxf(g_max, sm_max[w]);
    float g_sum = 0.0f;
    float sc[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (sm_sum[w] > 0.0f) {
        sc[w] = exp2f(sm_max[w] - g_max);
        g_sum = fmaf(sm_sum[w], sc[w], g_sum);
      } else {
        sc[w] = 0.0f;
      }
    }
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r.x = fmaf(sm_acc[w][lane * 4 + 0], sc[w], r.x);
      r.y = fmaf(sm_acc[w][lane * 4 + 1], sc[w], r.y);
      r.z = fmaf(sm_acc[w][lane * 4 + 2], sc[w], r.z);
      r.w = fmaf(sm_acc[w][lane * 4 + 3], sc[w], r.w);
    }
    reinterpret_cast<float4*>(part_out + slot * kHeadDim)[lane] = r;
    if (lane == 0) {
      part_lse[slot * 2 + 0] = g_max;
      part_lse[slot * 2 + 1] = g_sum;
    }
  }
}

extern "C" __global__ void __launch_bounds__(32)
    asr_hot_gqa_decode_splitkv_reduce_to_f16_scaled_128(
        const float* __restrict__ part_out, const float* __restrict__ part_lse,
        Fp16* __restrict__ out_f16, int num_splits) {
  constexpr int kHeadDim = 128;
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;
  const size_t base = static_cast<size_t>(qh) * num_splits;

  float g_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = __ldg(part_lse + (base + s) * 2 + 0);
    const float ss = __ldg(part_lse + (base + s) * 2 + 1);
    if (ss > 0.0f) g_max = fmaxf(g_max, ms);
  }
  float g_sum = 0.0f;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ss = __ldg(part_lse + (base + s) * 2 + 1);
    if (ss > 0.0f) {
      const float ms = __ldg(part_lse + (base + s) * 2 + 0);
      const float sc = exp2f(ms - g_max);
      g_sum = fmaf(ss, sc, g_sum);
      const float4 p = __ldg(
          reinterpret_cast<const float4*>(part_out + (base + s) * kHeadDim) +
          lane);
      r0 = fmaf(p.x, sc, r0);
      r1 = fmaf(p.y, sc, r1);
      r2 = fmaf(p.z, sc, r2);
      r3 = fmaf(p.w, sc, r3);
    }
  }
  const float inv = (g_sum > 0.0f) ? (kFp16PreScale / g_sum) : 0.0f;
  uint2 ov;
  __half2* oh = reinterpret_cast<__half2*>(&ov);
  oh[0] = __floats2half2_rn(r0 * inv, r1 * inv);
  oh[1] = __floats2half2_rn(r2 * inv, r3 * inv);
  reinterpret_cast<uint2*>(out_f16 + static_cast<size_t>(qh) * kHeadDim)[lane] =
      ov;
}

extern "C" __global__ void __launch_bounds__(32)
    asr_hot_gqa_decode_splitkv_reduce_128(const float* __restrict__ part_out,
                                          const float* __restrict__ part_lse,
                                          Bf16* __restrict__ out,
                                          int num_splits) {
  constexpr int kHeadDim = 128;
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;
  const size_t base = static_cast<size_t>(qh) * num_splits;

  float g_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = __ldg(part_lse + (base + s) * 2 + 0);
    const float ss = __ldg(part_lse + (base + s) * 2 + 1);
    if (ss > 0.0f) g_max = fmaxf(g_max, ms);
  }
  float g_sum = 0.0f;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ss = __ldg(part_lse + (base + s) * 2 + 1);
    if (ss > 0.0f) {
      const float ms = __ldg(part_lse + (base + s) * 2 + 0);
      const float sc = exp2f(ms - g_max);
      g_sum = fmaf(ss, sc, g_sum);
      const float4 p = __ldg(
          reinterpret_cast<const float4*>(part_out + (base + s) * kHeadDim) +
          lane);
      r0 = fmaf(p.x, sc, r0);
      r1 = fmaf(p.y, sc, r1);
      r2 = fmaf(p.z, sc, r2);
      r3 = fmaf(p.w, sc, r3);
    }
  }
  const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  uint2 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
  ob[0] = __floats2bfloat162_rn(r0 * inv, r1 * inv);
  ob[1] = __floats2bfloat162_rn(r2 * inv, r3 * inv);
  reinterpret_cast<uint2*>(out + static_cast<size_t>(qh) * kHeadDim)[lane] = ov;
}
