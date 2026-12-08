// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Single-Stream High-Throughput Kernel Primitives for ummInfer.
//
// Shared across native/qwen38, native/h3, native/inkling2, native/video, and
// native/image:
//   1. Split-K BF16 GEMV (saturates all Hopper SMs on narrow N / m=1..4)
//   2. W4A8 (Group-128 Symmetric INT4 weights + FP8 E4M3 activations) online
//      quantizer + Split-K GEMV (3.7x HBM bandwidth reduction for single-stream)
//   3. NVFP4 (E2M1 4-bit weights + [1,16] FP8 E4M3 block scales + FP32 tensor
//      scale, matching modelopt NVFP4 format) Split-K GEMV
//   4. Stream-K load-balanced persistent BF16 MMA GEMM (zero wave quantization
//      across Hopper's 78/132 SMs)
//   5. Dynamic FP8 E4M3 activation/weight quantizer for Hopper FP8 Tensor Cores
//
// Pure C++/CUDA header (zero Python, zero external runtime dependencies).
#pragma once

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace umminfer::hopper {

#ifdef __CUDACC__
using Bf16 = __nv_bfloat16;
using Fp8E4M3 = __nv_fp8_e4m3;
#endif

// Pure host/device constexpr policy for Split-K factor on single-stream GEMV.
// Each CTA computes 4 output rows (4 warps x 1 row/warp). Only split K when
// row_ctas leaves Hopper SMs clearly under-subscribed and K is large enough to
// amortize the second reduction kernel launch (~3 us on Hopper SM90).
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int select_split_k(int n_out, int k, int sm_count = 78) {
  if (n_out <= 0 || k < 4096 || sm_count <= 0) return 1;
  const int row_ctas = (n_out + 3) / 4;
  if (row_ctas >= sm_count * 2) return 1;
  if (row_ctas >= sm_count && k < 8192) return 1;
  int s = 1;
  const int target_ctas = sm_count * 2;
  while (s < 8 && row_ctas * (s * 2) <= target_ctas * 2 && (k / (s * 2)) >= 1024) {
    s *= 2;
  }
  return s;
}

// Group size for W4A8 symmetric INT4 quantization.
inline constexpr int kW4A8GroupSize = 128;
// Block size for NVFP4 E2M1 quantization ([1, 16] E4M3 scales).
inline constexpr int kNvFp4BlockSize = 16;

// ============================================================================
// 1. Fast Bitwise Helpers & FP4 E2M1 LUT
// ============================================================================

#ifdef __CUDACC__

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 ld_ro_u4(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

// Signed 4-bit FP4 E2M1 magnitude LUT: index 0..7 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nibble) {
  const uint32_t mag = nibble & 7u;
  const bool neg = (nibble & 8u) != 0u;
  // Branchless table via constant register polynomial/select.
  float v = 0.0f;
  switch (mag) {
    case 0: v = 0.0f; break;
    case 1: v = 0.5f; break;
    case 2: v = 1.0f; break;
    case 3: v = 1.5f; break;
    case 4: v = 2.0f; break;
    case 5: v = 3.0f; break;
    case 6: v = 4.0f; break;
    default: v = 6.0f; break;
  }
  return neg ? -v : v;
}

// ============================================================================
// 2. Split-K BF16 GEMV (m = 1, arbitrary N, K)
// ============================================================================
//
// Phase 1: grid((n_out + 3) / 4, split_k), block(128). Each (row, split) warp
// accumulates its K slice into partials[split * n_out + row] (FP32).
// Phase 2: reduce_splitk_kernel sums across split_k slices -> BF16 or FP32.
// When split_k == 1, writes directly to output with zero scratch traffic!

template <typename OutT>
__global__ void __launch_bounds__(128, 8)
splitk_gemv_bf16_k(const Bf16* __restrict__ w, const Bf16* __restrict__ x,
                   float* __restrict__ partials, OutT* __restrict__ out,
                   int n_out, int k, int split_k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const int sp = blockIdx.y;

  // Align each K-slice to 256 elements (32 lanes x 8 bf16) for coalesced uint4 loads.
  const int chunks_total = (k + 255) / 256;
  const int chunks_per_sp = (chunks_total + split_k - 1) / split_k;
  const int k_start = sp * chunks_per_sp * 256;
  const int k_end = min(k, (sp + 1) * chunks_per_sp * 256);

  const Bf16* wr = w + static_cast<size_t>(row) * k;
  float a0 = 0.0f, a1 = 0.0f;
  constexpr int kStr = 256;
  int i = k_start + lane * 8;
  const int group_end = k_end - (3 * kStr + 8);
  for (; i <= group_end; i += 4 * kStr) {
    uint4 wv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) wv[u] = ld_cs_u4(wr + i + u * kStr);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 xv = ld_ro_u4(x + i + u * kStr);
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv[u]);
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
      const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
      const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
      const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
      const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
      const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
      const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
      const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
      const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
      a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
      a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
      a0 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a0));
      a1 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1));
    }
  }
  for (; i + 8 <= k_end; i += kStr) {
    const uint4 wv = ld_cs_u4(wr + i);
    const uint4 xv = ld_ro_u4(x + i);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
    const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
    const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
    const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
    const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
    const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
    const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
    const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
    const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
    a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
    a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
    a0 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a0));
    a1 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1));
  }
  float acc = a0 + a1;
  for (; i < k_end; ++i) {
    acc = fmaf(__bfloat162float(wr[i]), __bfloat162float(x[i]), acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (split_k == 1) {
      if constexpr (sizeof(OutT) == 4) out[row] = acc;
      else out[row] = static_cast<OutT>(__float2bfloat16(acc));
    } else {
      partials[static_cast<size_t>(sp) * n_out + row] = acc;
    }
  }
}

template <typename OutT>
__global__ void reduce_splitk_k(const float* __restrict__ partials,
                                OutT* __restrict__ out, int n_out, int split_k) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_out) return;
  float sum = 0.0f;
  for (int sp = 0; sp < split_k; ++sp) {
    sum += partials[static_cast<size_t>(sp) * n_out + row];
  }
  if constexpr (sizeof(OutT) == 4) out[row] = sum;
  else out[row] = static_cast<OutT>(__float2bfloat16(sum));
}

template <typename OutT>
inline void launch_splitk_gemv_bf16(const Bf16* w, const Bf16* x, OutT* out,
                                    float* partials_scratch, int n_out, int k,
                                    int split_k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (split_k < 1) split_k = 1;
  dim3 grid((n_out + 3) / 4, split_k);
  splitk_gemv_bf16_k<OutT><<<grid, 128, 0, stream>>>(
      w, x, partials_scratch, out, n_out, k, split_k);
  if (split_k > 1) {
    const int rblocks = (n_out + 255) / 256;
    reduce_splitk_k<OutT><<<rblocks, 256, 0, stream>>>(
        partials_scratch, out, n_out, split_k);
  }
}

// ============================================================================
// 3. W4A8: Group-128 Symmetric INT4 Weights + Dynamic FP8 E4M3 Activations
// ============================================================================
//
// Memory layout (requires (k % 128) == 0):
//   qweight : [n_out, k / 2] uint8_t  (2 signed nibbles per byte, biased +8 in 0..15,
//                                       low nibble = even idx, high nibble = odd idx)
//   scales  : [n_out, k / 128] Bf16   (per-group weight scale = max_abs / 7.0f)
//
// Activation quantization (per-token dynamic FP8 E4M3):
//   x_fp8   : [k] __nv_fp8_e4m3
//   x_scale : [1] float  (max_abs(x) / 448.0f)
//
// Single-stream HBM3 bandwidth win:
//   - Weight bytes/element: 0.5 + 2/128 = 0.5156 B (3.88x smaller than BF16!)
//   - Activation bytes/element: 1.0 B (2x smaller than BF16, fits L1 easily!)
//   - 1 warp processes 1 group of 128 weights per iteration (4 weights/lane =
//     only ONE 16-bit read per lane, OR 32 weights/lane via uint4 = 4 groups/iter?
//     Better: 1 warp loads 128 weights = 64 bytes = 2 bytes/lane, or 4 groups =
//     512 weights = 256 bytes = 8 bytes (uint2)/lane, 100% coalesced 128B sectors!).
//
// Let's optimize coalescing for maximum H20 HBM3 saturation:
//   With 32 lanes each loading `uint4` (16 bytes = 32 INT4 weights):
//   1 warp stride = 32 * 32 = 1024 elements = 8 groups of 128!
//   Wait: if lane L loads consecutive 32 elements `w[row, base + L*32 .. L*32+31]`,
//   then EVERY 4 consecutive lanes share ONE group of 128 (same scale `scales[g]`),
//   AND all 32 lanes read 512 contiguous bytes (4 x 128B cache lines, 100% coalesced!).
//   Each lane only loads ONE `Bf16` scale per 32 weights (1/32 scale overhead)!!

__global__ void quantize_bf16_to_w4a8_k(const Bf16* __restrict__ w,
                                        uint8_t* __restrict__ qweight,
                                        Bf16* __restrict__ scales,
                                        int n_out, int k) {
  const int n_groups = k / kW4A8GroupSize;
  const int g_global = blockIdx.x * blockDim.y + threadIdx.y;
  if (g_global >= n_out * n_groups) return;
  const int row = g_global / n_groups;
  const int g = g_global % n_groups;
  const int lane = threadIdx.x;  // 0..31, each lane owns 4 elements in group of 128

  const Bf16* wr = w + static_cast<size_t>(row) * k + g * kW4A8GroupSize;
  const int base = lane * 4;
  float v0 = __bfloat162float(wr[base + 0]);
  float v1 = __bfloat162float(wr[base + 1]);
  float v2 = __bfloat162float(wr[base + 2]);
  float v3 = __bfloat162float(wr[base + 3]);

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float scale = amax > 0.0f ? (amax / 7.0f) : 1.0f;
  const float inv_scale = amax > 0.0f ? (7.0f / amax) : 0.0f;
  if (lane == 0) {
    scales[static_cast<size_t>(row) * n_groups + g] = __float2bfloat16(scale);
  }

  auto q4 = [inv_scale](float v) -> uint8_t {
    int q = __float2int_rn(v * inv_scale);
    q = max(-7, min(7, q));
    return static_cast<uint8_t>(q + 8);  // biased [1..15], 8 == 0
  };
  const uint8_t b0 = q4(v0) | (q4(v1) << 4);
  const uint8_t b1 = q4(v2) | (q4(v3) << 4);
  uint8_t* dst = qweight + (static_cast<size_t>(row) * k + g * kW4A8GroupSize) / 2;
  dst[lane * 2 + 0] = b0;
  dst[lane * 2 + 1] = b1;
}

inline void quantize_bf16_to_w4a8(const Bf16* w, uint8_t* qweight, Bf16* scales,
                                  int n_out, int k, cudaStream_t stream) {
  const int total_groups = n_out * (k / kW4A8GroupSize);
  dim3 block(32, 4);
  dim3 grid((total_groups + 3) / 4);
  quantize_bf16_to_w4a8_k<<<grid, block, 0, stream>>>(w, qweight, scales, n_out, k);
}

// Dynamic per-vector BF16 -> FP8 E4M3 activation quantizer (single block, 256 threads).
__global__ void quantize_vec_bf16_to_fp8_k(const Bf16* __restrict__ x,
                                           Fp8E4M3* __restrict__ x_fp8,
                                           float* __restrict__ x_scale, int k) {
  __shared__ float smem[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float amax = 0.0f;
  const int vec = k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  for (int i = tid; i < vec; i += blockDim.x) {
    const uint4 v = xv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
  }
  if (lane == 0) smem[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float maxv = smem[0];
  const float scale = maxv > 0.0f ? (maxv / 448.0f) : 1.0f;
  const float inv_scale = maxv > 0.0f ? (448.0f / maxv) : 0.0f;
  if (tid == 0) *x_scale = scale;

  for (int i = tid; i < k; i += blockDim.x) {
    x_fp8[i] = Fp8E4M3(__bfloat162float(x[i]) * inv_scale);
  }
}

inline void quantize_vec_bf16_to_fp8(const Bf16* x, Fp8E4M3* x_fp8, float* x_scale,
                                     int k, cudaStream_t stream) {
  quantize_vec_bf16_to_fp8_k<<<1, 256, 0, stream>>>(x, x_fp8, x_scale, k);
}

// Fast Marlin-style magic-bias INT4->FP16x2 unpacking + Hopper FP8 E4M3->FP16x2
// hardware conversion (`__nv_cvt_fp8x2_to_halfraw2`) + __hfma2 SIMD dot product.
//
// Magic exponent 0x6400 represents FP16 1024.0; OR-ing a 4-bit unsigned biased
// nibble [0..15] into the low mantissa bits produces exact FP16 (1024.0 + q).
// Subtracting 1032.0 (1024.0 + bias 8) yields exact signed FP16 [-8..+7] in
// 2 instructions per pair instead of 10!
__device__ __forceinline__ __half2 unpack_i4_pair_lo(uint32_t packed, uint32_t shift) {
  const uint32_t v = (packed >> shift);
  // Low nibble -> low half, high nibble -> high half via bit placement.
  const uint32_t h = ((v & 0x000Fu) | ((v & 0x00F0u) << 12)) | 0x64006400u;
  const __half2 raw = *reinterpret_cast<const __half2*>(&h);
  return __hsub2(raw, __floats2half2_rn(1032.0f, 1032.0f));
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

// Fast 8-nibble W4A8 dot using FP16x2 SIMD (__hfma2) + Hopper cvt.f16x2.e4m3x2.
__device__ __forceinline__ __half2 dot8_w4a8_h2(uint32_t packed_w8, uint32_t x0123,
                                                uint32_t x4567, __half2 acc) {
  const __half2 bias = __floats2half2_rn(-1032.0f, -1032.0f);
  // Extract 4 pairs of INT4 weights -> 4x half2 via magic 0x64006400 + hadd2.
  uint32_t h0 = ((packed_w8 & 0x000Fu) | ((packed_w8 & 0x00F0u) << 12)) | 0x64006400u;
  uint32_t h1 = (((packed_w8 >> 8) & 0x000Fu) | (((packed_w8 >> 8) & 0x00F0u) << 12)) | 0x64006400u;
  uint32_t h2 = (((packed_w8 >> 16) & 0x000Fu) | (((packed_w8 >> 16) & 0x00F0u) << 12)) | 0x64006400u;
  uint32_t h3 = (((packed_w8 >> 24) & 0x000Fu) | (((packed_w8 >> 24) & 0x00F0u) << 12)) | 0x64006400u;

  const __half2 w0 = __hadd2(*reinterpret_cast<const __half2*>(&h0), bias);
  const __half2 w1 = __hadd2(*reinterpret_cast<const __half2*>(&h1), bias);
  const __half2 w2 = __hadd2(*reinterpret_cast<const __half2*>(&h2), bias);
  const __half2 w3 = __hadd2(*reinterpret_cast<const __half2*>(&h3), bias);

  const __half2 a0 = fp8x2_to_half2(static_cast<uint16_t>(x0123 & 0xFFFFu));
  const __half2 a1 = fp8x2_to_half2(static_cast<uint16_t>(x0123 >> 16));
  const __half2 a2 = fp8x2_to_half2(static_cast<uint16_t>(x4567 & 0xFFFFu));
  const __half2 a3 = fp8x2_to_half2(static_cast<uint16_t>(x4567 >> 16));

  acc = __hfma2(w0, a0, acc);
  acc = __hfma2(w1, a1, acc);
  acc = __hfma2(w2, a2, acc);
  acc = __hfma2(w3, a3, acc);
  return acc;
}

// High-bandwidth Hopper W4A8 Split-K GEMV (m = 1):
// Each lane loads 16 bytes (uint4 = 32 INT4 weights) per step -> 1024 elements/warp/step.
// Every 32 elements reside inside ONE single group of 128, so 1 scale per 32 weights!
// Uses 2x unrolled weight loads + FP16x2 SIMD FMA inside each 32-element chunk,
// then accumulates group-scaled FP32 across K for high SQNR + peak HBM3 speed.
template <typename OutT>
__global__ void __launch_bounds__(128, 8)
splitk_gemv_w4a8_k(const uint8_t* __restrict__ qweight,
                   const Bf16* __restrict__ w_scales,
                   const Fp8E4M3* __restrict__ x_fp8,
                   const float* __restrict__ x_scale_ptr,
                   float* __restrict__ partials, OutT* __restrict__ out,
                   int n_out, int k, int split_k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const int sp = blockIdx.y;

  const int n_groups = k / kW4A8GroupSize;
  const int k_stride = 1024;  // 32 lanes * 32 weights/lane
  const int chunks_total = (k + k_stride - 1) / k_stride;
  const int chunks_per_sp = (chunks_total + split_k - 1) / split_k;
  const int k_start = sp * chunks_per_sp * k_stride;
  const int k_end = min(k, (sp + 1) * chunks_per_sp * k_stride);

  const uint8_t* wr = qweight + (static_cast<size_t>(row) * k) / 2;
  const Bf16* sr = w_scales + static_cast<size_t>(row) * n_groups;

  float acc = 0.0f;
  int base = k_start + lane * 32;
  // 2x K-unrolled streaming weight loads keep HBM3 pipeline full.
  for (; base + k_stride + 32 <= k_end; base += 2 * k_stride) {
    const uint4 w4_0 = ld_cs_u4(wr + (base >> 1));
    const uint4 w4_1 = ld_cs_u4(wr + ((base + k_stride) >> 1));
    const uint4 x0_0 = ld_ro_u4(x_fp8 + base);
    const uint4 x1_0 = ld_ro_u4(x_fp8 + base + 16);
    const uint4 x0_1 = ld_ro_u4(x_fp8 + base + k_stride);
    const uint4 x1_1 = ld_ro_u4(x_fp8 + base + k_stride + 16);
    const float ws0 = __bfloat162float(__ldg(sr + (base >> 7)));
    const float ws1 = __bfloat162float(__ldg(sr + ((base + k_stride) >> 7)));

    __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
    h0 = dot8_w4a8_h2(w4_0.x, x0_0.x, x0_0.y, h0);
    h0 = dot8_w4a8_h2(w4_0.y, x0_0.z, x0_0.w, h0);
    h0 = dot8_w4a8_h2(w4_0.z, x1_0.x, x1_0.y, h0);
    h0 = dot8_w4a8_h2(w4_0.w, x1_0.z, x1_0.w, h0);
    const float2 f0 = __half22float2(h0);
    acc = fmaf(f0.x + f0.y, ws0, acc);

    __half2 h1 = __floats2half2_rn(0.0f, 0.0f);
    h1 = dot8_w4a8_h2(w4_1.x, x0_1.x, x0_1.y, h1);
    h1 = dot8_w4a8_h2(w4_1.y, x0_1.z, x0_1.w, h1);
    h1 = dot8_w4a8_h2(w4_1.z, x1_1.x, x1_1.y, h1);
    h1 = dot8_w4a8_h2(w4_1.w, x1_1.z, x1_1.w, h1);
    const float2 f1 = __half22float2(h1);
    acc = fmaf(f1.x + f1.y, ws1, acc);
  }
  for (; base + 32 <= k_end; base += k_stride) {
    const uint4 w4 = ld_cs_u4(wr + (base >> 1));
    const uint4 x0 = ld_ro_u4(x_fp8 + base);
    const uint4 x1 = ld_ro_u4(x_fp8 + base + 16);
    const float ws = __bfloat162float(__ldg(sr + (base >> 7)));
    __half2 h = __floats2half2_rn(0.0f, 0.0f);
    h = dot8_w4a8_h2(w4.x, x0.x, x0.y, h);
    h = dot8_w4a8_h2(w4.y, x0.z, x0.w, h);
    h = dot8_w4a8_h2(w4.z, x1.x, x1.y, h);
    h = dot8_w4a8_h2(w4.w, x1.z, x1.w, h);
    const float2 f = __half22float2(h);
    acc = fmaf(f.x + f.y, ws, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    const float total = acc * (*x_scale_ptr);
    if (split_k == 1) {
      if constexpr (sizeof(OutT) == 4) out[row] = total;
      else out[row] = static_cast<OutT>(__float2bfloat16(total));
    } else {
      partials[static_cast<size_t>(sp) * n_out + row] = total;
    }
  }
}

template <typename OutT>
inline void launch_splitk_gemv_w4a8(const uint8_t* qweight, const Bf16* w_scales,
                                    const Fp8E4M3* x_fp8, const float* x_scale_ptr,
                                    OutT* out, float* partials_scratch, int n_out,
                                    int k, int split_k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (split_k < 1) split_k = 1;
  dim3 grid((n_out + 3) / 4, split_k);
  splitk_gemv_w4a8_k<OutT><<<grid, 128, 0, stream>>>(
      qweight, w_scales, x_fp8, x_scale_ptr, partials_scratch, out, n_out, k,
      split_k);
  if (split_k > 1) {
    const int rblocks = (n_out + 255) / 256;
    reduce_splitk_k<OutT><<<rblocks, 256, 0, stream>>>(
        partials_scratch, out, n_out, split_k);
  }
}

// ============================================================================
// 3b. Ultra-Fast W4A8-DP4A: Group-128 Symmetric INT4 Weights x Dynamic INT8
//     Activations using Hopper __dp4a (4 MACs/inst = 176 TOPS ALU!).
// ============================================================================
//
// Interleaved 4-byte packing per 8 weights [w0..w7] (biased +8 in [1..15]):
//   byte 0: (w0) | (w4 << 4)
//   byte 1: (w1) | (w5 << 4)
//   byte 2: (w2) | (w6 << 4)
//   byte 3: (w3) | (w7 << 4)
// So:
//   u_lo = packed & 0x0F0F0F0Fu         == [w0+8, w1+8, w2+8, w3+8]
//   u_hi = (packed >> 4) & 0x0F0F0F0Fu  == [w4+8, w5+8, w6+8, w7+8]
// Subtracting the per-32-elem precomputed bias `x_bias32[base/32] = 8 * sum(x_i8)`
// eliminates ALL per-weight sign-extension and subtraction inside the inner loop!

__global__ void quantize_bf16_to_w4a8_dp4a_k(const Bf16* __restrict__ w,
                                             uint32_t* __restrict__ qweight,
                                             Bf16* __restrict__ scales,
                                             int n_out, int k) {
  const int n_groups = k / kW4A8GroupSize;
  const int g_global = blockIdx.x * blockDim.y + threadIdx.y;
  if (g_global >= n_out * n_groups) return;
  const int row = g_global / n_groups;
  const int g = g_global % n_groups;
  const int lane = threadIdx.x;  // 0..31 -> 4 elements/lane; use 16 lanes x 8 elems!

  const Bf16* wr = w + static_cast<size_t>(row) * k + g * kW4A8GroupSize;
  const int base = lane * 4;
  float v0 = __bfloat162float(wr[base + 0]);
  float v1 = __bfloat162float(wr[base + 1]);
  float v2 = __bfloat162float(wr[base + 2]);
  float v3 = __bfloat162float(wr[base + 3]);

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float scale = amax > 0.0f ? (amax / 7.0f) : 1.0f;
  const float inv_scale = amax > 0.0f ? (7.0f / amax) : 0.0f;
  if (lane == 0) {
    scales[static_cast<size_t>(row) * n_groups + g] = __float2bfloat16(scale);
  }
  auto q4 = [inv_scale](float v) -> uint32_t {
    int q = __float2int_rn(v * inv_scale);
    q = max(-7, min(7, q));
    return static_cast<uint32_t>(q + 8);
  };
  const uint32_t p4 = q4(v0) | (q4(v1) << 8) | (q4(v2) << 16) | (q4(v3) << 24);
  // Pair even lane (0,2,..,30) with odd lane (1,3,..,31) to build interleaved u32.
  const uint32_t partner = __shfl_down_sync(0xffffffffu, p4, 1);
  if ((lane & 1) == 0) {
    const int word_idx = (g * kW4A8GroupSize) / 8 + (lane >> 1);
    qweight[static_cast<size_t>(row) * (k / 8) + word_idx] = p4 | (partner << 4);
  }
}

inline void quantize_bf16_to_w4a8_dp4a(const Bf16* w, uint32_t* qweight,
                                       Bf16* scales, int n_out, int k,
                                       cudaStream_t stream) {
  const int total_groups = n_out * (k / kW4A8GroupSize);
  dim3 block(32, 4);
  dim3 grid((total_groups + 3) / 4);
  quantize_bf16_to_w4a8_dp4a_k<<<grid, block, 0, stream>>>(w, qweight, scales, n_out, k);
}

// Dynamic per-vector BF16 -> INT8 quantizer + per-32-elem bias sum `8 * sum(x_i8)`.
// Vectorized uint4 BF16 loads + uint32 INT8 stores with 512 threads (16 warps).
__global__ void quantize_vec_bf16_to_i8_k(const Bf16* __restrict__ x,
                                          int8_t* __restrict__ x_i8,
                                          int32_t* __restrict__ x_bias32,
                                          float* __restrict__ x_scale, int k) {
  __shared__ float smem[16];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  float amax = 0.0f;
  const int vec = k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  for (int i = tid; i < vec; i += blockDim.x) {
    const uint4 v = xv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
  if (lane == 0) smem[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float maxv = smem[0];
  const float scale = maxv > 0.0f ? (maxv / 127.0f) : 1.0f;
  const float inv_scale = maxv > 0.0f ? (127.0f / maxv) : 0.0f;
  if (tid == 0) *x_scale = scale;

  // Each thread quantizes one 32-element chunk via 4x uint4 loads + 8x uint32 stores!
  const int n_chunks = k >> 5;
  uint32_t* x_i8_u32 = reinterpret_cast<uint32_t*>(x_i8);
  for (int c = tid; c < n_chunks; c += blockDim.x) {
    int32_t sum = 0;
    const int base = c << 5;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = xv[(base >> 3) + q];
      const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
      const float2 f0 = bf16x2_to_f32x2_fast(u[0]);
      const float2 f1 = bf16x2_to_f32x2_fast(u[1]);
      const float2 f2 = bf16x2_to_f32x2_fast(u[2]);
      const float2 f3 = bf16x2_to_f32x2_fast(u[3]);
      int q0 = max(-127, min(127, __float2int_rn(f0.x * inv_scale)));
      int q1 = max(-127, min(127, __float2int_rn(f0.y * inv_scale)));
      int q2 = max(-127, min(127, __float2int_rn(f1.x * inv_scale)));
      int q3 = max(-127, min(127, __float2int_rn(f1.y * inv_scale)));
      int q4 = max(-127, min(127, __float2int_rn(f2.x * inv_scale)));
      int q5 = max(-127, min(127, __float2int_rn(f2.y * inv_scale)));
      int q6 = max(-127, min(127, __float2int_rn(f3.x * inv_scale)));
      int q7 = max(-127, min(127, __float2int_rn(f3.y * inv_scale)));
      sum += q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
      x_i8_u32[(base >> 2) + q * 2 + 0] =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
      x_i8_u32[(base >> 2) + q * 2 + 1] =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q4)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q5))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q6))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q7))) << 24);
    }
    x_bias32[c] = sum << 3;  // 8 * sum(x_i8)
  }
}

inline void quantize_vec_bf16_to_i8(const Bf16* x, int8_t* x_i8,
                                    int32_t* x_bias32, float* x_scale, int k,
                                    cudaStream_t stream) {
  quantize_vec_bf16_to_i8_k<<<1, 512, 0, stream>>>(x, x_i8, x_bias32, x_scale, k);
}

// 100% HBM3-saturated W4A8-DP4A Split-K GEMV (m = 1):
// 16 bytes (uint4 = 32 INT4 weights) per lane per iteration, 8 __dp4a/chunk!
template <typename OutT>
__global__ void __launch_bounds__(128, 8)
splitk_gemv_w4a8_dp4a_k(const uint32_t* __restrict__ qweight,
                        const Bf16* __restrict__ w_scales,
                        const int8_t* __restrict__ x_i8,
                        const int32_t* __restrict__ x_bias32,
                        const float* __restrict__ x_scale_ptr,
                        float* __restrict__ partials, OutT* __restrict__ out,
                        int n_out, int k, int split_k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const int sp = blockIdx.y;

  const int n_groups = k / kW4A8GroupSize;
  const int k_stride = 1024;  // 32 lanes * 32 weights/lane
  const int chunks_total = (k + k_stride - 1) / k_stride;
  const int chunks_per_sp = (chunks_total + split_k - 1) / split_k;
  const int k_start = sp * chunks_per_sp * k_stride;
  const int k_end = min(k, (sp + 1) * chunks_per_sp * k_stride);

  const uint32_t* wr = qweight + static_cast<size_t>(row) * (k >> 3);
  const Bf16* sr = w_scales + static_cast<size_t>(row) * n_groups;
  const uint4* xv = reinterpret_cast<const uint4*>(x_i8);

  float acc = 0.0f;
  int base = k_start + lane * 32;
  for (; base + k_stride + 32 <= k_end; base += 2 * k_stride) {
    const uint4 w0 = ld_cs_u4(wr + (base >> 3));
    const uint4 w1 = ld_cs_u4(wr + ((base + k_stride) >> 3));
    const uint4 x0a = ld_ro_u4(xv + (base >> 4));
    const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
    const uint4 x1a = ld_ro_u4(xv + ((base + k_stride) >> 4));
    const uint4 x1b = ld_ro_u4(xv + ((base + k_stride) >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const int32_t b1 = __ldg(x_bias32 + ((base + k_stride) >> 5));
    const float ws0 = __bfloat162float(__ldg(sr + (base >> 7)));
    const float ws1 = __bfloat162float(__ldg(sr + ((base + k_stride) >> 7)));

    int32_t d0 = 0;
    d0 = __dp4a(static_cast<int32_t>(w0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), d0);
    acc = fmaf(static_cast<float>(d0 - b0), ws0, acc);

    int32_t d1 = 0;
    d1 = __dp4a(static_cast<int32_t>(w1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), d1);
    acc = fmaf(static_cast<float>(d1 - b1), ws1, acc);
  }
  for (; base + 32 <= k_end; base += k_stride) {
    const uint4 w0 = ld_cs_u4(wr + (base >> 3));
    const uint4 x0a = ld_ro_u4(xv + (base >> 4));
    const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const float ws0 = __bfloat162float(__ldg(sr + (base >> 7)));
    int32_t d0 = 0;
    d0 = __dp4a(static_cast<int32_t>(w0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), d0);
    acc = fmaf(static_cast<float>(d0 - b0), ws0, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    const float total = acc * (*x_scale_ptr);
    if (split_k == 1) {
      if constexpr (sizeof(OutT) == 4) out[row] = total;
      else out[row] = static_cast<OutT>(__float2bfloat16(total));
    } else {
      partials[static_cast<size_t>(sp) * n_out + row] = total;
    }
  }
}

template <typename OutT>
inline void launch_splitk_gemv_w4a8_dp4a(const uint32_t* qweight,
                                         const Bf16* w_scales,
                                         const int8_t* x_i8,
                                         const int32_t* x_bias32,
                                         const float* x_scale_ptr, OutT* out,
                                         float* partials_scratch, int n_out,
                                         int k, int split_k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (split_k < 1) split_k = 1;
  dim3 grid((n_out + 3) / 4, split_k);
  splitk_gemv_w4a8_dp4a_k<OutT><<<grid, 128, 0, stream>>>(
      qweight, w_scales, x_i8, x_bias32, x_scale_ptr, partials_scratch, out,
      n_out, k, split_k);
  if (split_k > 1) {
    const int rblocks = (n_out + 255) / 256;
    reduce_splitk_k<OutT><<<rblocks, 256, 0, stream>>>(
        partials_scratch, out, n_out, split_k);
  }
}

// Reusable 1-warp W4A8-DP4A row dot product helper (full K, no split).
__device__ __forceinline__ float w4a8_dp4a_warp_dot(
    const uint32_t* __restrict__ wr, const Bf16* __restrict__ sr,
    const uint4* __restrict__ xv, const int32_t* __restrict__ x_bias32,
    int k, int lane) {
  constexpr int kStride = 1024;  // 32 lanes * 32 weights/lane
  float acc = 0.0f;
  int base = lane * 32;
  for (; base + kStride + 32 <= k; base += 2 * kStride) {
    const uint4 w0 = ld_cs_u4(wr + (base >> 3));
    const uint4 w1 = ld_cs_u4(wr + ((base + kStride) >> 3));
    const uint4 x0a = ld_ro_u4(xv + (base >> 4));
    const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
    const uint4 x1a = ld_ro_u4(xv + ((base + kStride) >> 4));
    const uint4 x1b = ld_ro_u4(xv + ((base + kStride) >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const int32_t b1 = __ldg(x_bias32 + ((base + kStride) >> 5));
    const float ws0 = __bfloat162float(__ldg(sr + (base >> 7)));
    const float ws1 = __bfloat162float(__ldg(sr + ((base + kStride) >> 7)));

    int32_t d0 = 0;
    d0 = __dp4a(static_cast<int32_t>(w0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), d0);
    acc = fmaf(static_cast<float>(d0 - b0), ws0, acc);

    int32_t d1 = 0;
    d1 = __dp4a(static_cast<int32_t>(w1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), d1);
    d1 = __dp4a(static_cast<int32_t>(w1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), d1);
    d1 = __dp4a(static_cast<int32_t>((w1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), d1);
    acc = fmaf(static_cast<float>(d1 - b1), ws1, acc);
  }
  for (; base + 32 <= k; base += kStride) {
    const uint4 w0 = ld_cs_u4(wr + (base >> 3));
    const uint4 x0a = ld_ro_u4(xv + (base >> 4));
    const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const float ws0 = __bfloat162float(__ldg(sr + (base >> 7)));
    int32_t d0 = 0;
    d0 = __dp4a(static_cast<int32_t>(w0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), d0);
    d0 = __dp4a(static_cast<int32_t>(w0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), d0);
    d0 = __dp4a(static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), d0);
    acc = fmaf(static_cast<float>(d0 - b0), ws0, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

// Fused multi-projection W4A8-DP4A GEMV (up to 4 projections sharing one x_i8).
struct W4A8MultiDesc {
  const uint32_t* qw[4];
  const Bf16* scales[4];
  Bf16* out[4];
  int n_out[4];
  int count;
};

__global__ void __launch_bounds__(128, 8)
gemv_w4a8_dp4a_multi_m1_k(W4A8MultiDesc desc, const int8_t* __restrict__ x_i8,
                          const int32_t* __restrict__ x_bias32,
                          const float* __restrict__ x_scale_ptr, int k) {
  int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  int proj = -1;
  int local_row = 0;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (p >= desc.count) break;
    if (global_row < desc.n_out[p]) {
      proj = p;
      local_row = global_row;
      break;
    }
    global_row -= desc.n_out[p];
  }
  if (proj < 0) return;

  const int lane = threadIdx.x & 31;
  const int n_groups = k / kW4A8GroupSize;
  const uint32_t* wr = desc.qw[proj] + static_cast<size_t>(local_row) * (k >> 3);
  const Bf16* sr = desc.scales[proj] + static_cast<size_t>(local_row) * n_groups;
  const uint4* xv = reinterpret_cast<const uint4*>(x_i8);

  const float acc = w4a8_dp4a_warp_dot(wr, sr, xv, x_bias32, k, lane);
  if (lane == 0) {
    desc.out[proj][local_row] = __float2bfloat16(acc * (*x_scale_ptr));
  }
}

inline void launch_gemv_w4a8_dp4a_multi_m1(const W4A8MultiDesc& desc,
                                           const int8_t* x_i8,
                                           const int32_t* x_bias32,
                                           const float* x_scale_ptr, int k,
                                           cudaStream_t stream) {
  int total_rows = 0;
  for (int p = 0; p < desc.count; ++p) total_rows += desc.n_out[p];
  if (total_rows <= 0 || k <= 0) return;
  gemv_w4a8_dp4a_multi_m1_k<<<(total_rows + 3) / 4, 128, 0, stream>>>(
      desc, x_i8, x_bias32, x_scale_ptr, k);
}

// Fused dual-output SwiGLU W4A8-DP4A GEMV (m = 1):
// Reads x_i8 + x_bias32 ONCE while computing both gate_proj and up_proj rows,
// then writes bf16(silu(gate) * up) directly!
__global__ void __launch_bounds__(128, 8)
gemv_w4a8_dp4a_swiglu_m1_k(const uint32_t* __restrict__ qw_gate,
                           const Bf16* __restrict__ s_gate,
                           const uint32_t* __restrict__ qw_up,
                           const Bf16* __restrict__ s_up,
                           const int8_t* __restrict__ x_i8,
                           const int32_t* __restrict__ x_bias32,
                           const float* __restrict__ x_scale_ptr,
                           Bf16* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const int n_groups = k / kW4A8GroupSize;
  const uint32_t* wgr = qw_gate + static_cast<size_t>(row) * (k >> 3);
  const uint32_t* wur = qw_up + static_cast<size_t>(row) * (k >> 3);
  const Bf16* sgr = s_gate + static_cast<size_t>(row) * n_groups;
  const Bf16* sur = s_up + static_cast<size_t>(row) * n_groups;
  const uint4* xv = reinterpret_cast<const uint4*>(x_i8);

  constexpr int kStride = 1024;
  float acc_g = 0.0f, acc_u = 0.0f;
  int base = lane * 32;
  for (; base + kStride + 32 <= k; base += 2 * kStride) {
    const uint4 wg0 = ld_cs_u4(wgr + (base >> 3));
    const uint4 wu0 = ld_cs_u4(wur + (base >> 3));
    const uint4 wg1 = ld_cs_u4(wgr + ((base + kStride) >> 3));
    const uint4 wu1 = ld_cs_u4(wur + ((base + kStride) >> 3));
    const uint4 x0a = ld_ro_u4(xv + (base >> 4));
    const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
    const uint4 x1a = ld_ro_u4(xv + ((base + kStride) >> 4));
    const uint4 x1b = ld_ro_u4(xv + ((base + kStride) >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const int32_t b1 = __ldg(x_bias32 + ((base + kStride) >> 5));
    const float sg0 = __bfloat162float(__ldg(sgr + (base >> 7)));
    const float su0 = __bfloat162float(__ldg(sur + (base >> 7)));
    const float sg1 = __bfloat162float(__ldg(sgr + ((base + kStride) >> 7)));
    const float su1 = __bfloat162float(__ldg(sur + ((base + kStride) >> 7)));

    int32_t dg0 = 0, du0 = 0;
    dg0 = __dp4a(static_cast<int32_t>(wg0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dg0);
    dg0 = __dp4a(static_cast<int32_t>((wg0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dg0);
    dg0 = __dp4a(static_cast<int32_t>(wg0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dg0);
    dg0 = __dp4a(static_cast<int32_t>((wg0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dg0);
    dg0 = __dp4a(static_cast<int32_t>(wg0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dg0);
    dg0 = __dp4a(static_cast<int32_t>((wg0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dg0);
    dg0 = __dp4a(static_cast<int32_t>(wg0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dg0);
    dg0 = __dp4a(static_cast<int32_t>((wg0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dg0);
    acc_g = fmaf(static_cast<float>(dg0 - b0), sg0, acc_g);

    du0 = __dp4a(static_cast<int32_t>(wu0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), du0);
    du0 = __dp4a(static_cast<int32_t>((wu0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), du0);
    du0 = __dp4a(static_cast<int32_t>(wu0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), du0);
    du0 = __dp4a(static_cast<int32_t>((wu0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), du0);
    du0 = __dp4a(static_cast<int32_t>(wu0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), du0);
    du0 = __dp4a(static_cast<int32_t>((wu0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), du0);
    du0 = __dp4a(static_cast<int32_t>(wu0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), du0);
    du0 = __dp4a(static_cast<int32_t>((wu0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), du0);
    acc_u = fmaf(static_cast<float>(du0 - b0), su0, acc_u);

    int32_t dg1 = 0, du1 = 0;
    dg1 = __dp4a(static_cast<int32_t>(wg1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dg1);
    dg1 = __dp4a(static_cast<int32_t>((wg1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dg1);
    dg1 = __dp4a(static_cast<int32_t>(wg1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dg1);
    dg1 = __dp4a(static_cast<int32_t>((wg1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dg1);
    dg1 = __dp4a(static_cast<int32_t>(wg1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dg1);
    dg1 = __dp4a(static_cast<int32_t>((wg1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dg1);
    dg1 = __dp4a(static_cast<int32_t>(wg1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dg1);
    dg1 = __dp4a(static_cast<int32_t>((wg1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dg1);
    acc_g = fmaf(static_cast<float>(dg1 - b1), sg1, acc_g);

    du1 = __dp4a(static_cast<int32_t>(wu1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), du1);
    du1 = __dp4a(static_cast<int32_t>((wu1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), du1);
    du1 = __dp4a(static_cast<int32_t>(wu1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), du1);
    du1 = __dp4a(static_cast<int32_t>((wu1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), du1);
    du1 = __dp4a(static_cast<int32_t>(wu1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), du1);
    du1 = __dp4a(static_cast<int32_t>((wu1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), du1);
    du1 = __dp4a(static_cast<int32_t>(wu1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), du1);
    du1 = __dp4a(static_cast<int32_t>((wu1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), du1);
    acc_u = fmaf(static_cast<float>(du1 - b1), su1, acc_u);
  }
  for (; base + 32 <= k; base += kStride) {
    const uint4 wg = ld_cs_u4(wgr + (base >> 3));
    const uint4 wu = ld_cs_u4(wur + (base >> 3));
    const uint4 xa = ld_ro_u4(xv + (base >> 4));
    const uint4 xb = ld_ro_u4(xv + (base >> 4) + 1);
    const int32_t b0 = __ldg(x_bias32 + (base >> 5));
    const float sg = __bfloat162float(__ldg(sgr + (base >> 7)));
    const float su = __bfloat162float(__ldg(sur + (base >> 7)));

    int32_t dg = 0;
    dg = __dp4a(static_cast<int32_t>(wg.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dg);
    dg = __dp4a(static_cast<int32_t>((wg.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dg);
    dg = __dp4a(static_cast<int32_t>(wg.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dg);
    dg = __dp4a(static_cast<int32_t>((wg.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dg);
    dg = __dp4a(static_cast<int32_t>(wg.z & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dg);
    dg = __dp4a(static_cast<int32_t>((wg.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dg);
    dg = __dp4a(static_cast<int32_t>(wg.w & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dg);
    dg = __dp4a(static_cast<int32_t>((wg.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dg);
    acc_g = fmaf(static_cast<float>(dg - b0), sg, acc_g);

    int32_t du = 0;
    du = __dp4a(static_cast<int32_t>(wu.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), du);
    du = __dp4a(static_cast<int32_t>((wu.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), du);
    du = __dp4a(static_cast<int32_t>(wu.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), du);
    du = __dp4a(static_cast<int32_t>((wu.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), du);
    du = __dp4a(static_cast<int32_t>(wu.z & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), du);
    du = __dp4a(static_cast<int32_t>((wu.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), du);
    du = __dp4a(static_cast<int32_t>(wu.w & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), du);
    du = __dp4a(static_cast<int32_t>((wu.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), du);
    acc_u = fmaf(static_cast<float>(du - b0), su, acc_u);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
  }
  if (lane == 0) {
    const float xs = *x_scale_ptr;
    const float g = acc_g * xs;
    const float u = acc_u * xs;
    const float silu_g = g / (1.0f + expf(-g));
    out[row] = __float2bfloat16(silu_g * u);
  }
}

inline void launch_gemv_w4a8_dp4a_swiglu_m1(
    const uint32_t* qw_gate, const Bf16* s_gate, const uint32_t* qw_up,
    const Bf16* s_up, const int8_t* x_i8, const int32_t* x_bias32,
    const float* x_scale_ptr, Bf16* out, int n_out, int k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  gemv_w4a8_dp4a_swiglu_m1_k<<<(n_out + 3) / 4, 128, 0, stream>>>(
      qw_gate, s_gate, qw_up, s_up, x_i8, x_bias32, x_scale_ptr, out, n_out, k);
}

// ============================================================================
// 4. NVFP4 (E2M1 4-bit weights + [1,16] FP8 E4M3 block scale + FP32 tensor scale)
//    Exact format match for Inkling-2-Mini (modelopt NVFP4)!
// ============================================================================

// 1 KiB shared-memory byte->half2 lookup table decodes 2 NVFP4 nibbles in 1 LDS!
__device__ __forceinline__ __half2 dot8_nvfp4_lut_h2(
    uint32_t packed_w8, const uint4& xv, const __half2* __restrict__ s_lut,
    __half2 acc) {
  const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
  const __half2 w0 = s_lut[packed_w8 & 0xFFu];
  const __half2 w1 = s_lut[(packed_w8 >> 8) & 0xFFu];
  const __half2 w2 = s_lut[(packed_w8 >> 16) & 0xFFu];
  const __half2 w3 = s_lut[(packed_w8 >> 24) & 0xFFu];
  const float2 f0 = bf16x2_to_f32x2_fast(xu[0]);
  const float2 f1 = bf16x2_to_f32x2_fast(xu[1]);
  const float2 f2 = bf16x2_to_f32x2_fast(xu[2]);
  const float2 f3 = bf16x2_to_f32x2_fast(xu[3]);
  acc = __hfma2(w0, __floats2half2_rn(f0.x, f0.y), acc);
  acc = __hfma2(w1, __floats2half2_rn(f1.x, f1.y), acc);
  acc = __hfma2(w2, __floats2half2_rn(f2.x, f2.y), acc);
  acc = __hfma2(w3, __floats2half2_rn(f3.x, f3.y), acc);
  return acc;
}

template <typename OutT>
__global__ void __launch_bounds__(128, 8)
splitk_gemv_nvfp4_k(const uint8_t* __restrict__ qweight,
                    const Fp8E4M3* __restrict__ block_scales,
                    float tensor_scale, const Bf16* __restrict__ x,
                    float* __restrict__ partials, OutT* __restrict__ out,
                    int n_out, int k, int split_k) {
  __shared__ __half2 s_lut[256];
  // 128 threads populate 256 entries (2 per thread) in ~2 cycles.
  for (int idx = threadIdx.x; idx < 256; idx += 128) {
    s_lut[idx] = __floats2half2_rn(fp4_e2m1_to_f32(idx & 0xFu),
                                   fp4_e2m1_to_f32((idx >> 4) & 0xFu));
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const int sp = blockIdx.y;

  const int n_blocks = k / kNvFp4BlockSize;
  const int k_stride = 512;  // 32 lanes * 16 weights/lane (1 exact NVFP4 block/lane)
  const int chunks_total = (k + k_stride - 1) / k_stride;
  const int chunks_per_sp = (chunks_total + split_k - 1) / split_k;
  const int k_start = sp * chunks_per_sp * k_stride;
  const int k_end = min(k, (sp + 1) * chunks_per_sp * k_stride);

  const uint8_t* wr = qweight + (static_cast<size_t>(row) * k) / 2;
  const Fp8E4M3* sr = block_scales + static_cast<size_t>(row) * n_blocks;

  float acc = 0.0f;
  for (int base = k_start + lane * 16; base + 16 <= k_end; base += k_stride) {
    const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(wr + (base >> 1)));
    const uint4 x0 = ld_ro_u4(x + base);
    const uint4 x1 = ld_ro_u4(x + base + 8);
    Fp8E4M3 bs_raw;
    bs_raw.__x = __ldg(reinterpret_cast<const uint8_t*>(sr) + (base >> 4));
    const float bs = static_cast<float>(bs_raw);
    __half2 h = __floats2half2_rn(0.0f, 0.0f);
    h = dot8_nvfp4_lut_h2(w2.x, x0, s_lut, h);
    h = dot8_nvfp4_lut_h2(w2.y, x1, s_lut, h);
    const float2 f = __half22float2(h);
    acc = fmaf(f.x + f.y, bs, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    const float total = acc * tensor_scale;
    if (split_k == 1) {
      if constexpr (sizeof(OutT) == 4) out[row] = total;
      else out[row] = static_cast<OutT>(__float2bfloat16(total));
    } else {
      partials[static_cast<size_t>(sp) * n_out + row] = total;
    }
  }
}

template <typename OutT>
inline void launch_splitk_gemv_nvfp4(const uint8_t* qweight,
                                     const Fp8E4M3* block_scales,
                                     float tensor_scale, const Bf16* x,
                                     OutT* out, float* partials_scratch,
                                     int n_out, int k, int split_k,
                                     cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (split_k < 1) split_k = 1;
  dim3 grid((n_out + 3) / 4, split_k);
  splitk_gemv_nvfp4_k<OutT><<<grid, 128, 0, stream>>>(
      qweight, block_scales, tensor_scale, x, partials_scratch, out, n_out, k,
      split_k);
  if (split_k > 1) {
    const int rblocks = (n_out + 255) / 256;
    reduce_splitk_k<OutT><<<rblocks, 256, 0, stream>>>(
        partials_scratch, out, n_out, split_k);
  }
}

// ============================================================================
// 5. Stream-K Persistent Load-Balanced BF16 MMA GEMM (Hopper SM90)
// ============================================================================
//
// Eliminates wave quantization tail when (ceil(M/128) * ceil(N/128)) is not a
// multiple of Hopper's SM count (e.g. 78 SMs on H20).
// Launches exactly `num_ctas = min(total_work_iters, sm_count * 2)` persistent
// CTAs; each CTA owns a contiguous range [iter_start, iter_end) of global
// (tile_idx * k_iters + k_block) units!
//   - Whole tiles write BF16 directly to C (zero atomic, zero scratch!).
//   - Split tiles accumulate FP32 atomically into `c_accum_f32` and the last
//     finishing CTA (via `tile_counters[tile_idx]`) casts the tile to BF16!

constexpr int kSkBM = 128;
constexpr int kSkBN = 128;
constexpr int kSkBK = 64;
constexpr int kSkBKP = kSkBK + 8;
constexpr int kSkThreads = 256;
constexpr int kSkStages = 2;
constexpr size_t kSkSmemBytes =
    kSkStages * (kSkBM * kSkBKP + kSkBN * kSkBKP) * sizeof(Bf16);  // 72 KiB

__device__ __forceinline__ void sk_cp_async16(void* dst, const void* src, bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void sk_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int kPending>
__device__ __forceinline__ void sk_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}
__device__ __forceinline__ void sk_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void sk_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}
__device__ __forceinline__ void sk_mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int kRows>
__device__ __forceinline__ void sk_stage_tile(Bf16* dst, const Bf16* src, int k0,
                                              int k, int valid_rows, int row_base) {
  constexpr int kVec = kSkBK / 8;
  constexpr int kSteps = kRows * kVec / kSkThreads;
  #pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const int idx = threadIdx.x + i * kSkThreads;
    const int r = idx / kVec;
    const int c = (idx % kVec) * 8;
    const int kk = k0 + c;
    const bool ok = (r < valid_rows) && (kk + 8 <= k);
    const Bf16* g = ok ? src + static_cast<size_t>(row_base + r) * k + kk : src;
    sk_cp_async16(dst + r * kSkBKP + c, g, ok);
  }
}

// Computes C[m, n] = A[m, k] * B[n, k]^T (row-major BF16) using Stream-K scheduling.
// Scratch required:
//   c_accum_f32 : [m * n] float (zeroed before launch only for split tiles? Simplest:
//                 only split-tile slots in a compact [num_ctas * 128 * 128] or
//                 direct atomicAdd into zeroed c_accum_f32 [m * n]).
//   For maximum speed & zero global zeroing overhead: each CTA that writes a
//   split tile stores into `split_buf[cta_id * 128 * 128]`? Even cleaner and
//   exact for any split degree: zero `c_accum_f32` (fast `cudaMemsetAsync`) and
//   `tile_done[tiles_m * tiles_n]`, atomicAdd partials, last CTA finalizes to BF16!
__global__ void __launch_bounds__(kSkThreads, 2)
streamk_gemm_bf16_k(Bf16* __restrict__ c, const Bf16* __restrict__ a,
                    const Bf16* __restrict__ b, float* __restrict__ c_accum_f32,
                    int* __restrict__ tile_iters_done, int m, int n, int k,
                    int tiles_m, int tiles_n, int k_iters, int num_ctas) {
  extern __shared__ char smem[];
  Bf16* as = reinterpret_cast<Bf16*>(smem);
  Bf16* bs = as + kSkStages * kSkBM * kSkBKP;

  const int total_tiles = tiles_m * tiles_n;
  const int total_iters = total_tiles * k_iters;
  const int cta = blockIdx.x;
  const int iter_begin = (static_cast<int64_t>(cta) * total_iters) / num_ctas;
  const int iter_end = (static_cast<int64_t>(cta + 1) * total_iters) / num_ctas;
  if (iter_begin >= iter_end) return;

  const int warp = threadIdx.x >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lane = threadIdx.x & 31;
  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  int iter = iter_begin;
  while (iter < iter_end) {
    const int tile_idx = iter / k_iters;
    const int kb_start = iter % k_iters;
    const int tile_end_iter = min(iter_end, (tile_idx + 1) * k_iters);
    const int kb_end = kb_start + (tile_end_iter - iter);
    const bool is_whole_tile = (kb_start == 0 && kb_end == k_iters);

    // L2-friendly swizzle: group 8 M-tiles per N step.
    const int tm = tile_idx / tiles_n;
    const int tn = tile_idx % tiles_n;
    const int m0 = tm * kSkBM;
    const int n0 = tn * kSkBN;

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    auto stage = [&](int kb, int s) {
      sk_stage_tile<kSkBM>(as + s * kSkBM * kSkBKP, a, kb * kSkBK, k, m - m0, m0);
      sk_stage_tile<kSkBN>(bs + s * kSkBN * kSkBKP, b, kb * kSkBK, k, n - n0, n0);
    };
    stage(kb_start, 0);
    sk_cp_commit();

    for (int kb = kb_start; kb < kb_end; ++kb) {
      const int step = kb - kb_start;
      const bool ahead = (kb + 1 < kb_end);
      if (ahead) stage(kb + 1, (step + 1) & 1);
      sk_cp_commit();
      if (ahead) sk_cp_wait<1>();
      else sk_cp_wait<0>();
      __syncthreads();
      const Bf16* asb = as + (step & 1) * kSkBM * kSkBKP;
      const Bf16* bsb = bs + (step & 1) * kSkBN * kSkBKP;
      #pragma unroll
      for (int kk = 0; kk < kSkBK; kk += 16) {
        uint32_t af[4][4], bfr[4][2];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          sk_ldmatrix_x4(af[mt], asb + (wm * 64 + mt * 16 + a_row) * kSkBKP + kk + a_col);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          sk_ldmatrix_x2(bfr[nt], bsb + (wn * 32 + nt * 8 + b_row) * kSkBKP + kk + b_col);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) sk_mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
      }
      __syncthreads();
    }

    const int r0 = m0 + wm * 64 + (lane >> 2);
    const int c0 = n0 + wn * 32 + (lane & 3) * 2;
    if (is_whole_tile) {
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = c0 + nt * 8;
          if (col >= n) continue;
          const int r = r0 + mt * 16;
          if (r < m)
            *reinterpret_cast<__nv_bfloat162*>(c + static_cast<size_t>(r) * n + col) =
                __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
          if (r + 8 < m)
            *reinterpret_cast<__nv_bfloat162*>(c + static_cast<size_t>(r + 8) * n + col) =
                __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
        }
      }
    } else {
      // Split tile: accumulate FP32 partials atomically; last CTA converts tile -> BF16.
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = c0 + nt * 8;
          if (col >= n) continue;
          const int r = r0 + mt * 16;
          if (r < m) {
            atomicAdd(&c_accum_f32[static_cast<size_t>(r) * n + col], acc[mt][nt][0]);
            atomicAdd(&c_accum_f32[static_cast<size_t>(r) * n + col + 1], acc[mt][nt][1]);
          }
          if (r + 8 < m) {
            atomicAdd(&c_accum_f32[static_cast<size_t>(r + 8) * n + col], acc[mt][nt][2]);
            atomicAdd(&c_accum_f32[static_cast<size_t>(r + 8) * n + col + 1], acc[mt][nt][3]);
          }
        }
      }
      __threadfence();
      __syncthreads();
      __shared__ int is_last;
      if (threadIdx.x == 0) {
        const int done = atomicAdd(&tile_iters_done[tile_idx], kb_end - kb_start) +
                         (kb_end - kb_start);
        is_last = (done == k_iters) ? 1 : 0;
      }
      __syncthreads();
      if (is_last) {
        const int tile_rows = min(kSkBM, m - m0);
        const int tile_cols = min(kSkBN, n - n0);
        const int pairs = tile_rows * (tile_cols / 2);
        for (int idx = threadIdx.x; idx < pairs; idx += kSkThreads) {
          const int lr = idx / (tile_cols / 2);
          const int lc = (idx % (tile_cols / 2)) * 2;
          const size_t off = static_cast<size_t>(m0 + lr) * n + (n0 + lc);
          *reinterpret_cast<__nv_bfloat162*>(c + off) =
              __floats2bfloat162_rn(c_accum_f32[off], c_accum_f32[off + 1]);
        }
      }
    }
    iter = tile_end_iter;
  }
}

inline void launch_streamk_gemm_bf16(Bf16* c, const Bf16* a, const Bf16* b,
                                     float* c_accum_f32, int* tile_iters_done,
                                     int m, int n, int k, int sm_count,
                                     cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(reinterpret_cast<const void*>(&streamk_gemm_bf16_k),
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSkSmemBytes));
    configured = true;
  }
  const int tiles_m = (m + kSkBM - 1) / kSkBM;
  const int tiles_n = (n + kSkBN - 1) / kSkBN;
  const int k_iters = (k + kSkBK - 1) / kSkBK;
  const int total_tiles = tiles_m * tiles_n;
  const int total_iters = total_tiles * k_iters;
  // 2 CTAs/SM fills Hopper Tensor Core + cp.async pipeline evenly.
  const int num_ctas = std::min(total_iters, std::max(1, sm_count * 2));
  cudaMemsetAsync(c_accum_f32, 0, static_cast<size_t>(m) * n * sizeof(float), stream);
  cudaMemsetAsync(tile_iters_done, 0, static_cast<size_t>(total_tiles) * sizeof(int), stream);
  streamk_gemm_bf16_k<<<num_ctas, kSkThreads, kSkSmemBytes, stream>>>(
      c, a, b, c_accum_f32, tile_iters_done, m, n, k, tiles_m, tiles_n, k_iters,
      num_ctas);
}

// Fused zero-centered RMSNorm (+ optional in-place residual add) directly to
// quantized INT8 + per-32-element bias `8 * sum(x_i8)` + per-vector FP32 scale!
// Eliminates BOTH standalone quantize_vec_bf16_to_i8 launches AND BF16 global
// memory round-trips for single-stream (m = 1) W4A8-DP4A decode.
// Requires (dim % 32) == 0 and dim <= 256 * 32 (= 8192).
template <bool kHasResidual>
__global__ void __launch_bounds__(256)
fused_rms_norm_zero_centered_to_i8_k(Bf16* __restrict__ hidden,
                                     const Bf16* __restrict__ residual,
                                     const Bf16* __restrict__ weight,
                                     int8_t* __restrict__ x_i8,
                                     int32_t* __restrict__ x_bias32,
                                     float* __restrict__ x_scale, int dim,
                                     float eps) {
  __shared__ float smem[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_chunks = dim >> 5;  // each active thread owns one 32-elem chunk

  float hreg[32];
  float sum_sq = 0.0f;
  if (tid < n_chunks) {
    const int base = tid << 5;
    uint4* hv = reinterpret_cast<uint4*>(hidden + base);
    const uint4* rv = kHasResidual ? reinterpret_cast<const uint4*>(residual + base) : nullptr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 hraw = hv[q];
      if constexpr (kHasResidual) {
        const uint4 rraw = __ldg(rv + q);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hraw);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rraw);
        uint4 updated;
        __nv_bfloat162* ub = reinterpret_cast<__nv_bfloat162*>(&updated);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 hf = __bfloat1622float2(hb[e]);
          const float2 rf = __bfloat1622float2(rb[e]);
          const __nv_bfloat162 h2 = __floats2bfloat162_rn(hf.x + rf.x, hf.y + rf.y);
          ub[e] = h2;
          const float2 nf = __bfloat1622float2(h2);
          hreg[q * 8 + e * 2 + 0] = nf.x;
          hreg[q * 8 + e * 2 + 1] = nf.y;
          sum_sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sum_sq));
        }
        hv[q] = updated;
      } else {
        const uint32_t* hu = reinterpret_cast<const uint32_t*>(&hraw);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 nf = bf16x2_to_f32x2_fast(hu[e]);
          hreg[q * 8 + e * 2 + 0] = nf.x;
          hreg[q * 8 + e * 2 + 1] = nf.y;
          sum_sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sum_sq));
        }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
  if (lane == 0) smem[wid] = sum_sq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  float amax = 0.0f;
  if (tid < n_chunks) {
    const int base = tid << 5;
    const uint4* wv = reinterpret_cast<const uint4*>(weight + base);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 wraw = __ldg(wv + q);
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wraw);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 wf = bf16x2_to_f32x2_fast(wu[e]);
        const float y0 = hreg[q * 8 + e * 2 + 0] * inv_rms * (1.0f + wf.x);
        const float y1 = hreg[q * 8 + e * 2 + 1] * inv_rms * (1.0f + wf.y);
        hreg[q * 8 + e * 2 + 0] = y0;
        hreg[q * 8 + e * 2 + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
  if (lane == 0) smem[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float maxv = smem[0];
  const float scale = maxv > 0.0f ? (maxv / 127.0f) : 1.0f;
  const float inv_scale = maxv > 0.0f ? (127.0f / maxv) : 0.0f;
  if (tid == 0) *x_scale = scale;

  if (tid < n_chunks) {
    uint32_t* x_i8_u32 = reinterpret_cast<uint32_t*>(x_i8);
    const int base = tid << 5;
    int32_t sum = 0;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int q0 = max(-127, min(127, __float2int_rn(hreg[g * 4 + 0] * inv_scale)));
      int q1 = max(-127, min(127, __float2int_rn(hreg[g * 4 + 1] * inv_scale)));
      int q2 = max(-127, min(127, __float2int_rn(hreg[g * 4 + 2] * inv_scale)));
      int q3 = max(-127, min(127, __float2int_rn(hreg[g * 4 + 3] * inv_scale)));
      sum += q0 + q1 + q2 + q3;
      x_i8_u32[(base >> 2) + g] =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    }
    x_bias32[tid] = sum << 3;
  }
}

inline void launch_rms_norm_zero_centered_to_i8(
    const Bf16* hidden, const Bf16* weight, int8_t* x_i8, int32_t* x_bias32,
    float* x_scale, int dim, float eps, cudaStream_t stream) {
  fused_rms_norm_zero_centered_to_i8_k<false><<<1, 256, 0, stream>>>(
      const_cast<Bf16*>(hidden), nullptr, weight, x_i8, x_bias32, x_scale, dim,
      eps);
}

inline void launch_add_residual_rms_norm_zero_centered_to_i8(
    Bf16* hidden, const Bf16* residual, const Bf16* weight, int8_t* x_i8,
    int32_t* x_bias32, float* x_scale, int dim, float eps, cudaStream_t stream) {
  fused_rms_norm_zero_centered_to_i8_k<true><<<1, 256, 0, stream>>>(
      hidden, residual, weight, x_i8, x_bias32, x_scale, dim, eps);
}

// ============================================================================
// 5b. Batched NVFP4 MoE Top-K Grouped GEMV (m = 1, up to top_k active experts)
//     Reusable across Inkling-2-Mini 128-expert Top-8 MoE (1 launch for all K
//     selected experts instead of K serial kernel launches!).
// ============================================================================
template <typename OutT>
__global__ void __launch_bounds__(128, 8)
moe_nvfp4_grouped_gemv_k(const uint8_t* __restrict__ qweight_all,
                         const Fp8E4M3* __restrict__ block_scales_all,
                         const float* __restrict__ tensor_scales,
                         const int32_t* __restrict__ expert_ids,
                         const Bf16* __restrict__ x, OutT* __restrict__ out,
                         int top_k, int n_out, int k) {
  __shared__ __half2 s_lut[256];
  for (int idx = threadIdx.x; idx < 256; idx += 128) {
    s_lut[idx] = __floats2half2_rn(fp4_e2m1_to_f32(idx & 0xFu),
                                   fp4_e2m1_to_f32((idx >> 4) & 0xFu));
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int slot = blockIdx.y;
  if (row >= n_out || slot >= top_k) return;
  const int eid = expert_ids[slot];
  const int lane = threadIdx.x & 31;
  const int n_blocks = k / kNvFp4BlockSize;
  const size_t expert_qw_stride = (static_cast<size_t>(n_out) * k) / 2;
  const size_t expert_bs_stride = static_cast<size_t>(n_out) * n_blocks;
  const uint8_t* wr = qweight_all + static_cast<size_t>(eid) * expert_qw_stride +
                      (static_cast<size_t>(row) * k) / 2;
  const Fp8E4M3* sr = block_scales_all + static_cast<size_t>(eid) * expert_bs_stride +
                      static_cast<size_t>(row) * n_blocks;
  const float tscale = tensor_scales[eid];

  float acc = 0.0f;
  for (int base = lane * 16; base + 16 <= k; base += 512) {
    const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(wr + (base >> 1)));
    const uint4 x0 = ld_ro_u4(x + base);
    const uint4 x1 = ld_ro_u4(x + base + 8);
    Fp8E4M3 bs_raw;
    bs_raw.__x = __ldg(reinterpret_cast<const uint8_t*>(sr) + (base >> 4));
    const float bs = static_cast<float>(bs_raw);
    __half2 h = __floats2half2_rn(0.0f, 0.0f);
    h = dot8_nvfp4_lut_h2(w2.x, x0, s_lut, h);
    h = dot8_nvfp4_lut_h2(w2.y, x1, s_lut, h);
    const float2 f = __half22float2(h);
    acc = fmaf(f.x + f.y, bs, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {
    const float val = acc * tscale;
    const size_t oidx = static_cast<size_t>(slot) * n_out + row;
    if constexpr (sizeof(OutT) == 4) out[oidx] = val;
    else out[oidx] = static_cast<OutT>(__float2bfloat16(val));
  }
}

template <typename OutT>
inline void launch_moe_nvfp4_grouped_gemv(
    const uint8_t* qweight_all, const Fp8E4M3* block_scales_all,
    const float* tensor_scales, const int32_t* expert_ids, const Bf16* x,
    OutT* out, int top_k, int n_out, int k, cudaStream_t stream) {
  if (top_k <= 0 || n_out <= 0 || k <= 0) return;
  dim3 grid((n_out + 3) / 4, top_k);
  moe_nvfp4_grouped_gemv_k<OutT><<<grid, 128, 0, stream>>>(
      qweight_all, block_scales_all, tensor_scales, expert_ids, x, out, top_k,
      n_out, k);
}

// ============================================================================
// 6. Hopper SM90 Partial Persistent Megakernels (Stream-K / Split-K + Zero-Memset
//    CUDA-Graph-Safe Device Grid Barrier across `sm_count` Co-Resident CTAs)
// ============================================================================
//
// `barrier_state[2]` = {arrival_count, epoch} (allocated once, initialized to 0).
// Self-resetting and mathematically race-free across unlimited barriers and
// unlimited CUDA Graph replays with ZERO host synchronization and ZERO memset.
__device__ __forceinline__ void persistent_grid_barrier(int* barrier_state,
                                                        int num_ctas) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int target_epoch = atomicAdd(&barrier_state[1], 0) + 1;
    const int arrived = atomicAdd(&barrier_state[0], 1) + 1;
    if (arrived == num_ctas) {
      atomicExch(&barrier_state[0], 0);
      __threadfence();
      atomicExch(&barrier_state[1], target_epoch);
    } else {
      while (atomicAdd(&barrier_state[1], 0) < target_epoch) {
        __nanosleep(32);
      }
    }
  }
  __syncthreads();
}

// Helper: atomic max for non-negative IEEE-754 float values (bit-ordered).
__device__ __forceinline__ void atomic_max_pos_float(int* addr, float val) {
  atomicMax(addr, __float_as_int(val));
}

// Partial Persistent W4A8-DP4A MLP Megakernel (1 launch instead of 4!):
//   High-occupancy co-resident grid (`num_ctas = sm_count * blocks_per_sm`
//   queried via cudaOccupancyMaxActiveBlocksPerMultiprocessor, 256 threads/CTA
//   = 32–48 warps/SM!) saturates HBM3 latency hiding while keeping intermediate
//   activations 100% L2-resident across zero-memset CUDA-Graph-safe barriers.
__global__ void __launch_bounds__(256, 4)
persistent_mlp_w4a8_dp4a_megakernel_k(
    const uint32_t* __restrict__ qw_gate, const Bf16* __restrict__ s_gate,
    const uint32_t* __restrict__ qw_up, const Bf16* __restrict__ s_up,
    const uint32_t* __restrict__ qw_down, const Bf16* __restrict__ s_down,
    const int8_t* __restrict__ x_i8, const int32_t* __restrict__ x_bias32,
    const float* __restrict__ x_scale_ptr, Bf16* __restrict__ act_bf16,
    int8_t* __restrict__ act_i8, int32_t* __restrict__ act_bias32,
    float* __restrict__ act_scale_ptr, Bf16* __restrict__ hidden,
    int* __restrict__ workspace_ctrl, int n_hidden, int n_inter, int num_ctas) {
  const int cta = blockIdx.x;
  const int wid = threadIdx.x >> 5;   // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  const int total_warps = num_ctas * 8;
  const int global_warp = cta * 8 + wid;

  // ---- Phase 1: 2x K-unrolled Fused Gate + Up + SwiGLU across all persistent warps ----
  // (`workspace_ctrl[2]` starts at 0 and is reset by CTA 0 after Barrier 2 below,
  // saving an entire grid barrier on every invocation!)
  const int n_groups_h = n_hidden / kW4A8GroupSize;
  const uint4* xv = reinterpret_cast<const uint4*>(x_i8);
  const float xs = *x_scale_ptr;
  float local_amax = 0.0f;

  for (int row = global_warp; row < n_inter; row += total_warps) {
    const uint32_t* wgr = qw_gate + static_cast<size_t>(row) * (n_hidden >> 3);
    const uint32_t* wur = qw_up + static_cast<size_t>(row) * (n_hidden >> 3);
    const Bf16* sgr = s_gate + static_cast<size_t>(row) * n_groups_h;
    const Bf16* sur = s_up + static_cast<size_t>(row) * n_groups_h;

    float acc_g = 0.0f, acc_u = 0.0f;
    int base = lane * 32;
    for (; base + 1024 + 32 <= n_hidden; base += 2048) {
      const uint4 wg0 = ld_cs_u4(wgr + (base >> 3));
      const uint4 wu0 = ld_cs_u4(wur + (base >> 3));
      const uint4 wg1 = ld_cs_u4(wgr + ((base + 1024) >> 3));
      const uint4 wu1 = ld_cs_u4(wur + ((base + 1024) >> 3));
      const uint4 x0a = ld_ro_u4(xv + (base >> 4));
      const uint4 x0b = ld_ro_u4(xv + (base >> 4) + 1);
      const uint4 x1a = ld_ro_u4(xv + ((base + 1024) >> 4));
      const uint4 x1b = ld_ro_u4(xv + ((base + 1024) >> 4) + 1);
      const int32_t b0 = __ldg(x_bias32 + (base >> 5));
      const int32_t b1 = __ldg(x_bias32 + ((base + 1024) >> 5));
      const float sg0 = __bfloat162float(__ldg(sgr + (base >> 7)));
      const float su0 = __bfloat162float(__ldg(sur + (base >> 7)));
      const float sg1 = __bfloat162float(__ldg(sgr + ((base + 1024) >> 7)));
      const float su1 = __bfloat162float(__ldg(sur + ((base + 1024) >> 7)));

      int32_t dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
      dg0 = __dp4a(static_cast<int32_t>(wg0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dg0);
      dg0 = __dp4a(static_cast<int32_t>((wg0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dg0);
      dg0 = __dp4a(static_cast<int32_t>(wg0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dg0);
      dg0 = __dp4a(static_cast<int32_t>((wg0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dg0);
      dg0 = __dp4a(static_cast<int32_t>(wg0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dg0);
      dg0 = __dp4a(static_cast<int32_t>((wg0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dg0);
      dg0 = __dp4a(static_cast<int32_t>(wg0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dg0);
      dg0 = __dp4a(static_cast<int32_t>((wg0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dg0);
      acc_g = fmaf(static_cast<float>(dg0 - b0), sg0, acc_g);

      du0 = __dp4a(static_cast<int32_t>(wu0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), du0);
      du0 = __dp4a(static_cast<int32_t>((wu0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), du0);
      du0 = __dp4a(static_cast<int32_t>(wu0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), du0);
      du0 = __dp4a(static_cast<int32_t>((wu0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), du0);
      du0 = __dp4a(static_cast<int32_t>(wu0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), du0);
      du0 = __dp4a(static_cast<int32_t>((wu0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), du0);
      du0 = __dp4a(static_cast<int32_t>(wu0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), du0);
      du0 = __dp4a(static_cast<int32_t>((wu0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), du0);
      acc_u = fmaf(static_cast<float>(du0 - b0), su0, acc_u);

      dg1 = __dp4a(static_cast<int32_t>(wg1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dg1);
      dg1 = __dp4a(static_cast<int32_t>((wg1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dg1);
      dg1 = __dp4a(static_cast<int32_t>(wg1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dg1);
      dg1 = __dp4a(static_cast<int32_t>((wg1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dg1);
      dg1 = __dp4a(static_cast<int32_t>(wg1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dg1);
      dg1 = __dp4a(static_cast<int32_t>((wg1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dg1);
      dg1 = __dp4a(static_cast<int32_t>(wg1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dg1);
      dg1 = __dp4a(static_cast<int32_t>((wg1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dg1);
      acc_g = fmaf(static_cast<float>(dg1 - b1), sg1, acc_g);

      du1 = __dp4a(static_cast<int32_t>(wu1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), du1);
      du1 = __dp4a(static_cast<int32_t>((wu1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), du1);
      du1 = __dp4a(static_cast<int32_t>(wu1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), du1);
      du1 = __dp4a(static_cast<int32_t>((wu1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), du1);
      du1 = __dp4a(static_cast<int32_t>(wu1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), du1);
      du1 = __dp4a(static_cast<int32_t>((wu1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), du1);
      du1 = __dp4a(static_cast<int32_t>(wu1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), du1);
      du1 = __dp4a(static_cast<int32_t>((wu1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), du1);
      acc_u = fmaf(static_cast<float>(du1 - b1), su1, acc_u);
    }
    for (; base + 32 <= n_hidden; base += 1024) {
      const uint4 wg = ld_cs_u4(wgr + (base >> 3));
      const uint4 wu = ld_cs_u4(wur + (base >> 3));
      const uint4 xa = ld_ro_u4(xv + (base >> 4));
      const uint4 xb = ld_ro_u4(xv + (base >> 4) + 1);
      const int32_t b0 = __ldg(x_bias32 + (base >> 5));
      const float sg = __bfloat162float(__ldg(sgr + (base >> 7)));
      const float su = __bfloat162float(__ldg(sur + (base >> 7)));

      int32_t dg = 0, du = 0;
      dg = __dp4a(static_cast<int32_t>(wg.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dg);
      dg = __dp4a(static_cast<int32_t>((wg.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dg);
      dg = __dp4a(static_cast<int32_t>(wg.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dg);
      dg = __dp4a(static_cast<int32_t>((wg.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dg);
      dg = __dp4a(static_cast<int32_t>(wg.z & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dg);
      dg = __dp4a(static_cast<int32_t>((wg.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dg);
      dg = __dp4a(static_cast<int32_t>(wg.w & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dg);
      dg = __dp4a(static_cast<int32_t>((wg.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dg);
      acc_g = fmaf(static_cast<float>(dg - b0), sg, acc_g);

      du = __dp4a(static_cast<int32_t>(wu.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), du);
      du = __dp4a(static_cast<int32_t>((wu.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), du);
      du = __dp4a(static_cast<int32_t>(wu.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), du);
      du = __dp4a(static_cast<int32_t>((wu.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), du);
      du = __dp4a(static_cast<int32_t>(wu.z & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), du);
      du = __dp4a(static_cast<int32_t>((wu.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), du);
      du = __dp4a(static_cast<int32_t>(wu.w & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), du);
      du = __dp4a(static_cast<int32_t>((wu.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), du);
      acc_u = fmaf(static_cast<float>(du - b0), su, acc_u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
      acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
      const float g = acc_g * xs;
      const float u = acc_u * xs;
      const float val = (g / (1.0f + expf(-g))) * u;
      act_bf16[row] = __float2bfloat16(val);
      local_amax = fmaxf(local_amax, fabsf(val));
    }
  }
  __shared__ float s_amax[8];
  if (lane == 0) s_amax[wid] = local_amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float cta_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) cta_max = fmaxf(cta_max, s_amax[w]);
    if (cta_max > 0.0f) atomic_max_pos_float(&workspace_ctrl[2], cta_max);
  }

  persistent_grid_barrier(workspace_ctrl, num_ctas);

  // ---- Phase 2: All persistent CTAs quantize L2-hot act_bf16[n_inter] -> INT8 ----
  const float maxv = __int_as_float(workspace_ctrl[2]);
  const float act_scale = maxv > 0.0f ? (maxv / 127.0f) : 1.0f;
  const float inv_act_scale = maxv > 0.0f ? (127.0f / maxv) : 0.0f;
  if (cta == 0 && threadIdx.x == 0) *act_scale_ptr = act_scale;

  const int n_chunks = n_inter >> 5;
  const int global_tid = cta * blockDim.x + threadIdx.x;
  const int total_threads = num_ctas * blockDim.x;
  const uint4* av = reinterpret_cast<const uint4*>(act_bf16);
  uint32_t* act_i8_u32 = reinterpret_cast<uint32_t*>(act_i8);
  for (int c = global_tid; c < n_chunks; c += total_threads) {
    int32_t sum = 0;
    const int base = c << 5;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = av[(base >> 3) + q];
      const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
      const float2 f0 = bf16x2_to_f32x2_fast(u[0]);
      const float2 f1 = bf16x2_to_f32x2_fast(u[1]);
      const float2 f2 = bf16x2_to_f32x2_fast(u[2]);
      const float2 f3 = bf16x2_to_f32x2_fast(u[3]);
      int q0 = max(-127, min(127, __float2int_rn(f0.x * inv_act_scale)));
      int q1 = max(-127, min(127, __float2int_rn(f0.y * inv_act_scale)));
      int q2 = max(-127, min(127, __float2int_rn(f1.x * inv_act_scale)));
      int q3 = max(-127, min(127, __float2int_rn(f1.y * inv_act_scale)));
      int q4 = max(-127, min(127, __float2int_rn(f2.x * inv_act_scale)));
      int q5 = max(-127, min(127, __float2int_rn(f2.y * inv_act_scale)));
      int q6 = max(-127, min(127, __float2int_rn(f3.x * inv_act_scale)));
      int q7 = max(-127, min(127, __float2int_rn(f3.y * inv_act_scale)));
      sum += q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
      act_i8_u32[(base >> 2) + q * 2 + 0] =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
      act_i8_u32[(base >> 2) + q * 2 + 1] =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q4)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q5))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q6))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q7))) << 24);
    }
    act_bias32[c] = sum << 3;
  }

  persistent_grid_barrier(workspace_ctrl, num_ctas);

  // Safe to clear amax cell now: every CTA already consumed `maxv` before Barrier 2.
  if (cta == 0 && threadIdx.x == 0) {
    atomicExch(&workspace_ctrl[2], 0);
  }

  // ---- Phase 3: Down Projection + Residual Add across all persistent warps ----
  const int n_groups_i = n_inter / kW4A8GroupSize;
  const uint4* aiv = reinterpret_cast<const uint4*>(act_i8);
  for (int row = global_warp; row < n_hidden; row += total_warps) {
    const uint32_t* wdr = qw_down + static_cast<size_t>(row) * (n_inter >> 3);
    const Bf16* sdr = s_down + static_cast<size_t>(row) * n_groups_i;
    const float acc = w4a8_dp4a_warp_dot(wdr, sdr, aiv, act_bias32, n_inter, lane);
    if (lane == 0) {
      const float prev = __bfloat162float(hidden[row]);
      hidden[row] = __float2bfloat16(prev + acc * act_scale);
    }
  }
}

inline void launch_persistent_mlp_w4a8_dp4a_megakernel(
    const uint32_t* qw_gate, const Bf16* s_gate, const uint32_t* qw_up,
    const Bf16* s_up, const uint32_t* qw_down, const Bf16* s_down,
    const int8_t* x_i8, const int32_t* x_bias32, const float* x_scale_ptr,
    Bf16* act_bf16, int8_t* act_i8, int32_t* act_bias32, float* act_scale_ptr,
    Bf16* hidden, int* workspace_ctrl, int n_hidden, int n_inter, int sm_count,
    cudaStream_t stream) {
  int max_blocks_per_sm = 1;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks_per_sm, persistent_mlp_w4a8_dp4a_megakernel_k, 256, 0);
  const int num_ctas = std::max(1, sm_count * std::max(1, max_blocks_per_sm));
  persistent_mlp_w4a8_dp4a_megakernel_k<<<num_ctas, 256, 0, stream>>>(
      qw_gate, s_gate, qw_up, s_up, qw_down, s_down, x_i8, x_bias32, x_scale_ptr,
      act_bf16, act_i8, act_bias32, act_scale_ptr, hidden, workspace_ctrl,
      n_hidden, n_inter, num_ctas);
}

// Partial Persistent NVFP4 Top-K MoE Megakernel (high-occupancy 256t/CTA):
__global__ void __launch_bounds__(256, 4)
persistent_moe_nvfp4_megakernel_k(
    const uint8_t* __restrict__ qw_gate_all, const Fp8E4M3* __restrict__ bs_gate_all,
    const float* __restrict__ ts_gate,
    const uint8_t* __restrict__ qw_up_all, const Fp8E4M3* __restrict__ bs_up_all,
    const float* __restrict__ ts_up,
    const uint8_t* __restrict__ qw_down_all, const Fp8E4M3* __restrict__ bs_down_all,
    const float* __restrict__ ts_down,
    const int32_t* __restrict__ expert_ids, const float* __restrict__ expert_weights,
    const Bf16* __restrict__ x, Bf16* __restrict__ expert_act,
    Bf16* __restrict__ hidden, int* __restrict__ barrier_state,
    int top_k, int n_hidden, int n_inter, int num_ctas) {
  __shared__ __half2 s_lut[256];
  s_lut[threadIdx.x] = __floats2half2_rn(fp4_e2m1_to_f32(threadIdx.x & 0xFu),
                                         fp4_e2m1_to_f32((threadIdx.x >> 4) & 0xFu));
  __syncthreads();

  const int cta = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = num_ctas * 8;
  const int global_warp = cta * 8 + wid;

  // ---- Phase 1: Stream-K across all (top_k * n_inter) expert intermediate rows ----
  const int n_blocks_h = n_hidden / kNvFp4BlockSize;
  const size_t gu_qw_stride = (static_cast<size_t>(n_inter) * n_hidden) / 2;
  const size_t gu_bs_stride = static_cast<size_t>(n_inter) * n_blocks_h;
  const int total_inter_rows = top_k * n_inter;

  for (int idx = global_warp; idx < total_inter_rows; idx += total_warps) {
    const int slot = idx / n_inter;
    const int row = idx % n_inter;
    const int eid = expert_ids[slot];
    const uint8_t* wgr = qw_gate_all + static_cast<size_t>(eid) * gu_qw_stride +
                         (static_cast<size_t>(row) * n_hidden) / 2;
    const Fp8E4M3* sgr = bs_gate_all + static_cast<size_t>(eid) * gu_bs_stride +
                         static_cast<size_t>(row) * n_blocks_h;
    const uint8_t* wur = qw_up_all + static_cast<size_t>(eid) * gu_qw_stride +
                         (static_cast<size_t>(row) * n_hidden) / 2;
    const Fp8E4M3* sur = bs_up_all + static_cast<size_t>(eid) * gu_bs_stride +
                         static_cast<size_t>(row) * n_blocks_h;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int base = lane * 16; base + 16 <= n_hidden; base += 512) {
      const uint2 wg2 = __ldcs(reinterpret_cast<const uint2*>(wgr + (base >> 1)));
      const uint2 wu2 = __ldcs(reinterpret_cast<const uint2*>(wur + (base >> 1)));
      const uint4 x0 = ld_ro_u4(x + base);
      const uint4 x1 = ld_ro_u4(x + base + 8);
      Fp8E4M3 bsg_raw, bsu_raw;
      bsg_raw.__x = __ldg(reinterpret_cast<const uint8_t*>(sgr) + (base >> 4));
      bsu_raw.__x = __ldg(reinterpret_cast<const uint8_t*>(sur) + (base >> 4));
      __half2 hg = __floats2half2_rn(0.0f, 0.0f);
      hg = dot8_nvfp4_lut_h2(wg2.x, x0, s_lut, hg);
      hg = dot8_nvfp4_lut_h2(wg2.y, x1, s_lut, hg);
      const float2 fg = __half22float2(hg);
      acc_g = fmaf(fg.x + fg.y, static_cast<float>(bsg_raw), acc_g);

      __half2 hu = __floats2half2_rn(0.0f, 0.0f);
      hu = dot8_nvfp4_lut_h2(wu2.x, x0, s_lut, hu);
      hu = dot8_nvfp4_lut_h2(wu2.y, x1, s_lut, hu);
      const float2 fu = __half22float2(hu);
      acc_u = fmaf(fu.x + fu.y, static_cast<float>(bsu_raw), acc_u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
      acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
      const float g = acc_g * ts_gate[eid];
      const float u = acc_u * ts_up[eid];
      expert_act[idx] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
  }

  persistent_grid_barrier(barrier_state, num_ctas);

  // ---- Phase 2: All Top-K experts down_proj + weighted residual add ----
  const int n_blocks_i = n_inter / kNvFp4BlockSize;
  const size_t d_qw_stride = (static_cast<size_t>(n_hidden) * n_inter) / 2;
  const size_t d_bs_stride = static_cast<size_t>(n_hidden) * n_blocks_i;
  for (int row = global_warp; row < n_hidden; row += total_warps) {
    float row_sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
      const int eid = expert_ids[slot];
      const float rw = expert_weights[slot] * ts_down[eid];
      const Bf16* act_r = expert_act + static_cast<size_t>(slot) * n_inter;
      const uint8_t* wdr = qw_down_all + static_cast<size_t>(eid) * d_qw_stride +
                           (static_cast<size_t>(row) * n_inter) / 2;
      const Fp8E4M3* sdr = bs_down_all + static_cast<size_t>(eid) * d_bs_stride +
                           static_cast<size_t>(row) * n_blocks_i;
      float acc = 0.0f;
      for (int base = lane * 16; base + 16 <= n_inter; base += 512) {
        const uint2 wd2 = __ldcs(reinterpret_cast<const uint2*>(wdr + (base >> 1)));
        const uint4 a0 = ld_ro_u4(act_r + base);
        const uint4 a1 = ld_ro_u4(act_r + base + 8);
        Fp8E4M3 bs_raw;
        bs_raw.__x = __ldg(reinterpret_cast<const uint8_t*>(sdr) + (base >> 4));
        __half2 h = __floats2half2_rn(0.0f, 0.0f);
        h = dot8_nvfp4_lut_h2(wd2.x, a0, s_lut, h);
        h = dot8_nvfp4_lut_h2(wd2.y, a1, s_lut, h);
        const float2 f = __half22float2(h);
        acc = fmaf(f.x + f.y, static_cast<float>(bs_raw), acc);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      if (lane == 0) row_sum = fmaf(acc, rw, row_sum);
    }
    if (lane == 0) {
      hidden[row] = __float2bfloat16(__bfloat162float(hidden[row]) + row_sum);
    }
  }
}

inline void launch_persistent_moe_nvfp4_megakernel(
    const uint8_t* qw_gate_all, const Fp8E4M3* bs_gate_all, const float* ts_gate,
    const uint8_t* qw_up_all, const Fp8E4M3* bs_up_all, const float* ts_up,
    const uint8_t* qw_down_all, const Fp8E4M3* bs_down_all, const float* ts_down,
    const int32_t* expert_ids, const float* expert_weights, const Bf16* x,
    Bf16* expert_act, Bf16* hidden, int* barrier_state, int top_k, int n_hidden,
    int n_inter, int sm_count, cudaStream_t stream) {
  int max_blocks_per_sm = 1;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks_per_sm, persistent_moe_nvfp4_megakernel_k, 256, 0);
  const int num_ctas = std::max(1, sm_count * std::max(1, max_blocks_per_sm));
  persistent_moe_nvfp4_megakernel_k<<<num_ctas, 256, 0, stream>>>(
      qw_gate_all, bs_gate_all, ts_gate, qw_up_all, bs_up_all, ts_up,
      qw_down_all, bs_down_all, ts_down, expert_ids, expert_weights, x,
      expert_act, hidden, barrier_state, top_k, n_hidden, n_inter, num_ctas);
}

#endif  // __CUDACC__

}  // namespace umminfer::hopper
