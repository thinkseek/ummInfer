// SPDX-License-Identifier: Apache-2.0
#include "cuda_kernels.hpp"

#include <cuda_fp8.h>

#include <atomic>
#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "asr_hotload.hpp"
#include "decode_helpers.hpp"

namespace umminfer::native {
namespace {

std::atomic<const AsrHotKernelTable*> g_asr_hot_table{nullptr};

void launch_hot_or_throw(AsrCuFunctionHandle fn, const char* name,
                         uint32_t grid_x, uint32_t grid_y, uint32_t block_x,
                         cudaStream_t stream, void** params) {
  std::string err;
  if (!AsrHotCubinModule::launch(fn, grid_x, grid_y, 1, block_x, 1, 1, 0,
                                 static_cast<void*>(stream), params, &err)) {
    throw std::runtime_error(std::string("hot ") + name + " launch failed: " +
                             err);
  }
}

constexpr int kBlock = 256;

inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
inline bool aligned8(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}
inline bool aligned4(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

__device__ __forceinline__ float bf(const Bf16& x) { return __bfloat162float(x); }

__device__ __forceinline__ float gelu_f32(float x) {
  // transformers default gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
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
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kFp16PreScale = 1.0f / 32.0f;
constexpr float kFp16PostScale = 32.0f;

__device__ __forceinline__ float block_reduce_sum(float partial, float* scratch) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) / 32;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    partial += __shfl_down_sync(0xffffffffu, partial, off);
  if (lane == 0) scratch[wid] = partial;
  __syncthreads();
  float total = 0.0f;
  if (wid == 0) {
    total = lane < nwarps ? scratch[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      total += __shfl_down_sync(0xffffffffu, total, off);
  }
  __shared__ float s_total;
  if (threadIdx.x == 0) s_total = total;
  __syncthreads();
  return s_total;
}

// ---- Norms (vectorized uint4 + register-cached + fallback) ------------------

__global__ void rms_norm_scalar_kernel(const Bf16* __restrict__ x,
                                       const Bf16* __restrict__ w,
                                       Bf16* __restrict__ out, int dim,
                                       float eps) {
  const int row = blockIdx.x;
  const Bf16* xr = x + static_cast<size_t>(row) * dim;
  Bf16* orow = out + static_cast<size_t>(row) * dim;
  __shared__ float warp_sums[32];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = bf(xr[i]);
    sum += v * v;
  }
  const float scale = rsqrtf(block_reduce_sum(sum, warp_sums) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = __float2bfloat16(bf(xr[i]) * scale * bf(w[i]));
}

// Single-warp vectorized BF16 RMSNorm for dim <= 256 (dim % 8 == 0, 16B aligned).
__global__ void __launch_bounds__(32) rms_norm_warp_vec_bf16_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
    Bf16* __restrict__ out, int dim, float eps) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int vecs = dim >> 3;
  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * dim);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * dim);

  float xf[8];
  float sum = 0.0f;
  if (lane < vecs) {
    const uint4 raw = __ldg(xv + lane);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      xf[2 * e] = f2.x;
      xf[2 * e + 1] = f2.y;
      sum += f2.x * f2.x + f2.y * f2.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  const float inv = rsqrtf(sum / dim + eps);

  if (lane < vecs) {
    const uint4 wraw = __ldg(wv + lane);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 wf = __bfloat1622float2(wb[e]);
      ob[e] = __floats2bfloat162_rn(xf[2 * e] * inv * wf.x,
                                    xf[2 * e + 1] * inv * wf.y);
    }
    ov[lane] = oraw;
  }
}

// Specialized zero-loop 256-thread BF16 RMSNorm for dim == 2048 (1 uint4/thread).
__global__ void __launch_bounds__(256) rms_norm_2048_bf16_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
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

// 256-thread vectorized BF16 RMSNorm (dim % 8 == 0, 16B aligned).
// Caches up to 3 uint4s per thread (dim <= 6144) in registers so x is read once.
__global__ void __launch_bounds__(256) rms_norm_vec_bf16_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
    Bf16* __restrict__ out, int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int vecs = dim >> 3;
  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * dim);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * dim);

  __shared__ float warp_sums[8];
  __shared__ float s_inv;

  uint4 reg_x[3];
  const bool cached = (vecs <= 768);
  float sum = 0.0f;
  int idx_reg = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = __ldg(xv + i);
    if (cached) reg_x[idx_reg++] = raw;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      sum += f2.x * f2.x + f2.y * f2.y;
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
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) s_inv = rsqrtf(sum / dim + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  idx_reg = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = cached ? reg_x[idx_reg++] : __ldg(xv + i);
    const uint4 wraw = __ldg(wv + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __bfloat1622float2(xb[e]);
      const float2 wf = __bfloat1622float2(wb[e]);
      ob[e] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
    }
    ov[i] = oraw;
  }
}

// 256-thread vectorized BF16 LayerNorm (dim % 8 == 0, 16B aligned).
// Caches up to 2 uint4s per thread (dim <= 4096) in registers so x is read once
// across mean, variance, and output passes.
__global__ void __launch_bounds__(256) layer_norm_vec_bf16_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
    const Bf16* __restrict__ b, Bf16* __restrict__ out, int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int vecs = dim >> 3;
  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * dim);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  const uint4* bv = reinterpret_cast<const uint4*>(b);
  uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * dim);

  __shared__ float warp_sums[8];
  __shared__ float s_mean, s_inv;

  uint4 reg_x[2];
  const bool cached = (vecs <= 512);
  float acc = 0.0f;
  int idx_reg = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = __ldg(xv + i);
    if (cached) reg_x[idx_reg++] = raw;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      acc += f2.x + f2.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) warp_sums[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    acc = lane < 8 ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) s_mean = acc / dim;
  }
  __syncthreads();
  const float mean = s_mean;

  acc = 0.0f;
  idx_reg = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = cached ? reg_x[idx_reg++] : __ldg(xv + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      const float d0 = f2.x - mean;
      const float d1 = f2.y - mean;
      acc += d0 * d0 + d1 * d1;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) warp_sums[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    acc = lane < 8 ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) s_inv = rsqrtf(acc / dim + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  idx_reg = 0;
  for (int i = tid; i < vecs; i += 256) {
    const uint4 raw = cached ? reg_x[idx_reg++] : __ldg(xv + i);
    const uint4 wraw = __ldg(wv + i);
    const uint4 braw = __ldg(bv + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __bfloat1622float2(xb[e]);
      const float2 wf = __bfloat1622float2(wb[e]);
      const float2 bf2 = __bfloat1622float2(bb[e]);
      ob[e] = __floats2bfloat162_rn((xf.x - mean) * inv * wf.x + bf2.x,
                                    (xf.y - mean) * inv * wf.y + bf2.y);
    }
    ov[i] = oraw;
  }
}

__global__ void layer_norm_scalar_kernel(const Bf16* __restrict__ x,
                                         const Bf16* __restrict__ w,
                                         const Bf16* __restrict__ b,
                                         Bf16* __restrict__ out, int dim,
                                         float eps) {
  const int row = blockIdx.x;
  const Bf16* xr = x + static_cast<size_t>(row) * dim;
  Bf16* orow = out + static_cast<size_t>(row) * dim;
  __shared__ float warp_sums[32];
  float acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += bf(xr[i]);
  const float mean = block_reduce_sum(acc, warp_sums) / dim;
  acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = bf(xr[i]) - mean;
    acc += d * d;
  }
  const float inv = rsqrtf(block_reduce_sum(acc, warp_sums) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = __float2bfloat16((bf(xr[i]) - mean) * inv * bf(w[i]) + bf(b[i]));
}

// ---- Elementwise / Gather / Frontend ---------------------------------------

__global__ void gelu_scalar_kernel(Bf16* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = __float2bfloat16(gelu_f32(bf(x[i])));
}

__global__ void gelu_vec_bf16_kernel(Bf16* __restrict__ x, int vecs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vecs) return;
  uint4* xv = reinterpret_cast<uint4*>(x);
  const uint4 raw = xv[i];
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f2 = __bfloat1622float2(xb[e]);
    ob[e] = __floats2bfloat162_rn(gelu_f32(f2.x), gelu_f32(f2.y));
  }
  xv[i] = oraw;
}

__global__ void bias_kernel(Bf16* y, const Bf16* bias, int dim) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const size_t idx = static_cast<size_t>(r) * dim + i;
    y[idx] = __float2bfloat16(bf(y[idx]) + bf(bias[i]));
  }
}

__global__ void residual_scalar_kernel(Bf16* y, const Bf16* r, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(bf(y[i]) + bf(r[i]));
}

__global__ void residual_vec_bf16_kernel(Bf16* __restrict__ y,
                                         const Bf16* __restrict__ r, int vecs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vecs) return;
  uint4* yv = reinterpret_cast<uint4*>(y);
  const uint4* rv = reinterpret_cast<const uint4*>(r);
  const uint4 yraw = yv[i];
  const uint4 rraw = __ldg(rv + i);
  const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yraw);
  const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rraw);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 yf = __bfloat1622float2(yb[e]);
    const float2 rf = __bfloat1622float2(rb[e]);
    ob[e] = __floats2bfloat162_rn(yf.x + rf.x, yf.y + rf.y);
  }
  yv[i] = oraw;
}

__global__ void silu_mul_scalar_kernel(Bf16* out, const Bf16* gate,
                                       const Bf16* up, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = bf(gate[i]), u = bf(up[i]);
    out[i] = __float2bfloat16(u * g / (1.0f + expf(-g)));
  }
}

__global__ void silu_mul_vec_bf16_kernel(Bf16* __restrict__ out,
                                         const Bf16* __restrict__ gate,
                                         const Bf16* __restrict__ up,
                                         int vecs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vecs) return;
  uint4* ov = reinterpret_cast<uint4*>(out);
  const uint4* gv = reinterpret_cast<const uint4*>(gate);
  const uint4* uv = reinterpret_cast<const uint4*>(up);
  const uint4 graw = gv[i];
  const uint4 uraw = __ldg(uv + i);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
  const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uraw);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gf = __bfloat1622float2(gb[e]);
    const float2 uf = __bfloat1622float2(ub[e]);
    ob[e] = __floats2bfloat162_rn(uf.x * gf.x / (1.0f + expf(-gf.x)),
                                  uf.y * gf.y / (1.0f + expf(-gf.y)));
  }
  ov[i] = oraw;
}

__global__ void f32_to_bf16_kernel(const float* src, Bf16* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_f32_kernel(const Bf16* src, float* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = bf(src[i]);
}

__global__ void embed_scalar_kernel(const Bf16* table, const int* ids,
                                    Bf16* out, int m, int dim) {
  const int row = blockIdx.y;
  if (row >= m) return;
  const Bf16* src = table + static_cast<size_t>(ids[row]) * dim;
  Bf16* dst = out + static_cast<size_t>(row) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
}

__global__ void embed_vec_kernel(const Bf16* __restrict__ table,
                                 const int* __restrict__ ids,
                                 Bf16* __restrict__ out, int m, int dim) {
  const int row = blockIdx.y;
  if (row >= m) return;
  const int vecs = dim >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(
      table + static_cast<size_t>(ids[row]) * dim);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * dim);
  for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = __ldg(src + i);
}

__global__ void replace_rows_scalar_kernel(Bf16* dst, const Bf16* src,
                                           int start, int n, int dim) {
  const int row = blockIdx.y;
  if (row >= n) return;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    dst[static_cast<size_t>(start + row) * dim + i] =
        src[static_cast<size_t>(row) * dim + i];
}

__global__ void replace_rows_vec_kernel(Bf16* __restrict__ dst,
                                        const Bf16* __restrict__ src, int start,
                                        int n, int dim) {
  const int row = blockIdx.y;
  if (row >= n) return;
  const int vecs = dim >> 3;
  uint4* drow =
      reinterpret_cast<uint4*>(dst + static_cast<size_t>(start + row) * dim);
  const uint4* srow =
      reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * dim);
  for (int i = threadIdx.x; i < vecs; i += blockDim.x)
    drow[i] = __ldg(srow + i);
}

// ---- RoPE & Fused QK-Norm + RoPE + KV-Append --------------------------------

__global__ void rope_kernel(Bf16* x, const int* positions,
                            const float* inv_freq, int n, int num_heads,
                            int head_dim) {
  const int token = blockIdx.y;
  if (token >= n) return;
  const int half = head_dim / 2;
  const int pos = positions[token];
  for (int h = threadIdx.y; h < num_heads; h += blockDim.y) {
    Bf16* row = x + (static_cast<size_t>(token) * num_heads + h) * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
      float s, c;
      sincosf(pos * __ldg(inv_freq + i), &s, &c);
      const float x1 = bf(row[i]), x2 = bf(row[i + half]);
      row[i] = __float2bfloat16(x1 * c - x2 * s);
      row[i + half] = __float2bfloat16(x2 * c + x1 * s);
    }
  }
}

// Single-warp-per-head fused Q-norm + K-norm + RoPE + K/V cache append for
// head_dim == 128. Zero shared memory, zero __syncthreads().
template <bool kDevPos, bool kCopyV>
__global__ void __launch_bounds__(32) qk_norm_rope_kv_append_128_kernel(
    Bf16* __restrict__ q, const Bf16* __restrict__ k_src,
    const Bf16* __restrict__ v_src, const Bf16* __restrict__ q_norm_w,
    const Bf16* __restrict__ k_norm_w, const float* __restrict__ inv_freq,
    Bf16* __restrict__ k_cache, Bf16* __restrict__ v_cache, int n_q_heads,
    int n_kv_heads, int pos_base_arg, int history_base_arg,
    const int* __restrict__ d_pos_ptr, float eps) {
  constexpr int kHeadDim = 128;
  const int b = blockIdx.x;
  const int tok = blockIdx.y;
  const int lane = threadIdx.x;
  const int pos_base = kDevPos ? *d_pos_ptr : pos_base_arg;
  const int hist_base = kDevPos ? pos_base : history_base_arg;

  if constexpr (kCopyV) {
    if (b >= n_q_heads + n_kv_heads) {
      const int kvh = b - (n_q_heads + n_kv_heads);
      const Bf16* src =
          v_src + (static_cast<size_t>(tok) * n_kv_heads + kvh) * kHeadDim;
      Bf16* dst = v_cache +
                  (static_cast<size_t>(hist_base + tok) * n_kv_heads + kvh) *
                      kHeadDim;
      reinterpret_cast<uint2*>(dst)[lane] =
          __ldg(reinterpret_cast<const uint2*>(src) + lane);
      return;
    }
  }

  const bool is_q = (b < n_q_heads);
  const int h = is_q ? b : (b - n_q_heads);
  const Bf16* in_row =
      is_q ? (q + (static_cast<size_t>(tok) * n_q_heads + h) * kHeadDim)
           : (k_src + (static_cast<size_t>(tok) * n_kv_heads + h) * kHeadDim);
  Bf16* out_row =
      is_q ? (q + (static_cast<size_t>(tok) * n_q_heads + h) * kHeadDim)
           : (k_cache +
              (static_cast<size_t>(hist_base + tok) * n_kv_heads + h) *
                  kHeadDim);
  const Bf16* nw = is_q ? q_norm_w : k_norm_w;

  const int i0 = lane;
  const int i1 = lane + 32;
  const int i2 = lane + 64;
  const int i3 = lane + 96;

  const float x0 = bf(in_row[i0]);
  const float x1 = bf(in_row[i1]);
  const float x2 = bf(in_row[i2]);
  const float x3 = bf(in_row[i3]);

  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss / static_cast<float>(kHeadDim) + eps);

  // Exact BF16 rounding between RMSNorm and RoPE, matching unfused path.
  const float n0 = bf(__float2bfloat16(x0 * inv * bf(__ldg(nw + i0))));
  const float n1 = bf(__float2bfloat16(x1 * inv * bf(__ldg(nw + i1))));
  const float n2 = bf(__float2bfloat16(x2 * inv * bf(__ldg(nw + i2))));
  const float n3 = bf(__float2bfloat16(x3 * inv * bf(__ldg(nw + i3))));

  const int pos = pos_base + tok;
  float s0, c0, s1, c1;
  sincosf(pos * __ldg(inv_freq + i0), &s0, &c0);
  sincosf(pos * __ldg(inv_freq + i1), &s1, &c1);

  out_row[i0] = __float2bfloat16(n0 * c0 - n2 * s0);
  out_row[i2] = __float2bfloat16(n2 * c0 + n0 * s0);
  out_row[i1] = __float2bfloat16(n1 * c1 - n3 * s1);
  out_row[i3] = __float2bfloat16(n3 * c1 + n1 * s1);
}

// ---- SM90 PTX Tensor Core MMA primitives -----------------------------------

__device__ __forceinline__ void cp_async16(void* dst, const void* src,
                                           bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
               "l"(src), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int kPending>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4],
                                             const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- Audio Conv2d 3x3 stride 2 pad 1 + GELU --------------------------------

// Direct kernel for Conv2d1 (ci == 1) and small-channel fallback.
__global__ void conv3x3s2_direct_kernel(const Bf16* __restrict__ in,
                                        const Bf16* __restrict__ weight,
                                        const Bf16* __restrict__ bias,
                                        Bf16* __restrict__ out, int b, int ci,
                                        int co, int h, int w, int oh, int ow) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = b * co * oh * ow;
  if (o >= total) return;
  const int owx = o % ow;
  const int ohy = (o / ow) % oh;
  const int oc = (o / (ow * oh)) % co;
  const int ob = o / (ow * oh * co);
  float acc = bias ? bf(__ldg(bias + oc)) : 0.0f;
  for (int ic = 0; ic < ci; ++ic) {
    const size_t in_base = (static_cast<size_t>(ob) * ci + ic) * h * w;
    const size_t w_base = (static_cast<size_t>(oc) * ci + ic) * 9;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int ih = ohy * 2 + kh - 1;
      if (ih < 0 || ih >= h) continue;
      #pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const int iw = owx * 2 + kw - 1;
        if (iw < 0 || iw >= w) continue;
        acc += bf(__ldg(in + in_base + static_cast<size_t>(ih) * w + iw)) *
               bf(__ldg(weight + w_base + kh * 3 + kw));
      }
    }
  }
  out[o] = __float2bfloat16(gelu_f32(acc));
}

// SM90 64x64x64 BF16 Tensor Core implicit-GEMM Conv2d 3x3s2p1 + GELU.
// Zero extra VRAM (no im2col buffer), 18 KiB static shared memory.
// Accelerates conv2d2 (480->480) and conv2d3 (480->480) by 30-50x.
__global__ void __launch_bounds__(128, 2) conv3x3s2_gelu_mma_kernel(
    const Bf16* __restrict__ in, const Bf16* __restrict__ weight,
    const Bf16* __restrict__ bias, Bf16* __restrict__ out, int b, int ci,
    int co, int h, int w, int oh, int ow) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBKP = 72;

  alignas(16) __shared__ uint16_t as_raw[kBM * kBKP];
  alignas(16) __shared__ uint16_t bs_raw[kBN * kBKP];
  Bf16* as = reinterpret_cast<Bf16*>(as_raw);
  Bf16* bs = reinterpret_cast<Bf16*>(bs_raw);

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kBM;
  const int n0 = coord.tile_n * kBN;
  const int oho = oh * ow;
  const int total_m = b * oho;
  const int hw = h * w;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  // Precompute spatial pixel coordinates for this thread's A-tile row.
  const int a_m = tid & 63;
  const int a_k0 = tid >> 6;
  const int p_a = m0 + a_m;
  const bool p_a_valid = (p_a < total_m);
  const int a_ob = p_a_valid ? (p_a / oho) : 0;
  const int a_rem = p_a_valid ? (p_a - a_ob * oho) : 0;
  const int a_ohy = a_rem / ow;
  const int a_owx = a_rem - a_ohy * ow;

  // Precompute B-tile thread mapping (32 consecutive ic per warp).
  const int b_k = tid & 31;
  const int b_n0 = (tid >> 5) * 16;

  // MMA ldmatrix lane coordinates.
  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

  const Bf16 zero_bf = __float2bfloat16(0.0f);

  for (int kh = 0; kh < 3; ++kh) {
    const int ih = a_ohy * 2 + kh - 1;
    const bool h_ok = p_a_valid && (ih >= 0) && (ih < h);
    for (int kw = 0; kw < 3; ++kw) {
      const int iw = a_owx * 2 + kw - 1;
      const bool hw_ok = h_ok && (iw >= 0) && (iw < w);
      const int tap = kh * 3 + kw;
      const size_t in_spatial =
          hw_ok ? (static_cast<size_t>(a_ob) * ci * hw +
                   static_cast<size_t>(ih) * w + iw)
                : 0;
      for (int ic0 = 0; ic0 < ci; ic0 += 64) {
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
          const int kk = a_k0 + s * 2;
          const int ic = ic0 + kk;
          as[a_m * kBKP + kk] =
              (hw_ok && ic < ci)
                  ? __ldg(in + in_spatial + static_cast<size_t>(ic) * hw)
                  : zero_bf;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const int oc = n0 + b_n0 + r;
          const bool oc_ok = (oc < co);
          const Bf16* w_oc =
              oc_ok ? (weight + static_cast<size_t>(oc) * ci * 9 + tap)
                    : nullptr;
          #pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const int kk = c2 * 32 + b_k;
            const int ic = ic0 + kk;
            bs[(b_n0 + r) * kBKP + kk] =
                (oc_ok && ic < ci) ? __ldg(w_oc + static_cast<size_t>(ic) * 9)
                                   : zero_bf;
          }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
          uint32_t af[2][4], bfr[4][2];
          #pragma unroll
          for (int mt = 0; mt < 2; ++mt)
            ldmatrix_x4(af[mt],
                        as + (wm * 32 + mt * 16 + a_row) * kBKP + kk + a_col);
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt)
            ldmatrix_x2(bfr[nt],
                        bs + (wn * 32 + nt * 8 + b_row) * kBKP + kk + b_col);
          #pragma unroll
          for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
              mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
        }
        __syncthreads();
      }
    }
  }

  const int r0 = m0 + wm * 32 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r_a = r0 + mt * 16;
    const int r_b = r_a + 8;
    const bool va = (r_a < total_m);
    const bool vb = (r_b < total_m);
    const int ob_a = va ? (r_a / oho) : 0;
    const int rem_a = va ? (r_a - ob_a * oho) : 0;
    const int ob_b = vb ? (r_b / oho) : 0;
    const int rem_b = vb ? (r_b - ob_b * oho) : 0;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= co) continue;
      const bool c1_ok = (c + 1 < co);
      const float b0 = bias ? bf(__ldg(bias + c)) : 0.0f;
      const float b1 = (bias && c1_ok) ? bf(__ldg(bias + c + 1)) : 0.0f;
      if (va) {
        out[(static_cast<size_t>(ob_a) * co + c) * oho + rem_a] =
            __float2bfloat16(gelu_f32(acc[mt][nt][0] + b0));
        if (c1_ok)
          out[(static_cast<size_t>(ob_a) * co + (c + 1)) * oho + rem_a] =
              __float2bfloat16(gelu_f32(acc[mt][nt][1] + b1));
      }
      if (vb) {
        out[(static_cast<size_t>(ob_b) * co + c) * oho + rem_b] =
            __float2bfloat16(gelu_f32(acc[mt][nt][2] + b0));
        if (c1_ok)
          out[(static_cast<size_t>(ob_b) * co + (c + 1)) * oho + rem_b] =
              __float2bfloat16(gelu_f32(acc[mt][nt][3] + b1));
      }
    }
  }
}

// Pre-transpose conv 3x3 weight [co, ci, 9] -> [9, co, ci] once at model load.
__global__ void transpose_conv3x3_weight_toic_kernel(
    const Bf16* __restrict__ w_oihw, Bf16* __restrict__ w_toic, int co, int ci) {
  const size_t total = static_cast<size_t>(9) * co * ci;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ic = static_cast<int>(idx % ci);
  const int oc = static_cast<int>((idx / ci) % co);
  const int tap = static_cast<int>(idx / (static_cast<size_t>(co) * ci));
  w_toic[idx] = __ldg(w_oihw + (static_cast<size_t>(oc) * ci + ic) * 9 + tap);
}

// Shared-memory tiled Conv1 (ci==1, 3x3s2p1 + GELU) writing NHWC [b, oh, ow, co].
// Each CTA handles 16 output pixels along ow x 64 output channels; input patch
// [3][33] is cached in smem, 9 weights stay in registers, stores coalesce along co.
__global__ void __launch_bounds__(128) conv3x3s2_gelu_nhwc_first_kernel(
    const Bf16* __restrict__ in_nchw, const Bf16* __restrict__ weight,
    const Bf16* __restrict__ bias, Bf16* __restrict__ out_nhwc, int b, int co,
    int h, int w, int oh, int ow) {
  __shared__ float s_in[3][33];
  const int tx = threadIdx.x;  // 0..63 (oc offset)
  const int ty = threadIdx.y;  // 0..1  (pixel half)
  const int tid = ty * 64 + tx;
  const int oc = blockIdx.x * 64 + tx;
  const int ow0 = blockIdx.y * 16;
  const int ob = blockIdx.z / oh;
  const int ohy = blockIdx.z - ob * oh;

  if (tid < 99) {
    const int r = tid / 33;
    const int c = tid - r * 33;
    const int ih = ohy * 2 + r - 1;
    const int iw = ow0 * 2 + c - 1;
    s_in[r][c] = (ih >= 0 && ih < h && iw >= 0 && iw < w)
                     ? bf(__ldg(in_nchw + (static_cast<size_t>(ob) * h + ih) * w + iw))
                     : 0.0f;
  }
  __syncthreads();

  if (oc >= co) return;
  const Bf16* wr = weight + static_cast<size_t>(oc) * 9;
  const float w0 = bf(__ldg(wr + 0)), w1 = bf(__ldg(wr + 1)), w2 = bf(__ldg(wr + 2));
  const float w3 = bf(__ldg(wr + 3)), w4 = bf(__ldg(wr + 4)), w5 = bf(__ldg(wr + 5));
  const float w6 = bf(__ldg(wr + 6)), w7 = bf(__ldg(wr + 7)), w8 = bf(__ldg(wr + 8));
  const float bv = bias ? bf(__ldg(bias + oc)) : 0.0f;

  const size_t row_base = (static_cast<size_t>(ob) * oh + ohy) * ow;
  #pragma unroll
  for (int p = ty; p < 16; p += 2) {
    const int owx = ow0 + p;
    if (owx < ow) {
      const int c0 = p * 2;
      float acc = bv;
      acc = fmaf(s_in[0][c0 + 0], w0, acc);
      acc = fmaf(s_in[0][c0 + 1], w1, acc);
      acc = fmaf(s_in[0][c0 + 2], w2, acc);
      acc = fmaf(s_in[1][c0 + 0], w3, acc);
      acc = fmaf(s_in[1][c0 + 1], w4, acc);
      acc = fmaf(s_in[1][c0 + 2], w5, acc);
      acc = fmaf(s_in[2][c0 + 0], w6, acc);
      acc = fmaf(s_in[2][c0 + 1], w7, acc);
      acc = fmaf(s_in[2][c0 + 2], w8, acc);
      out_nhwc[(row_base + owx) * co + oc] = __float2bfloat16(gelu_f32(acc));
    }
  }
}

// SM90 3-stage cp.async16 64x64x64 BF16 Tensor Core implicit-GEMM Conv2d
// (3x3s2p1 + GELU) on NHWC tensors with pre-transposed [9, co, ci] weights.
// Single __syncthreads() per K-step, 100% 128-bit coalesced cp.async loads and
// coalesced bf162 NHWC stores.
__global__ void __launch_bounds__(128, 2) conv3x3s2_gelu_nhwc_mma_kernel(
    const Bf16* __restrict__ in_nhwc, const Bf16* __restrict__ weight_toic,
    const Bf16* __restrict__ bias, Bf16* __restrict__ out_nhwc, int b, int ci,
    int co, int h, int w, int oh, int ow) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 64;
  constexpr int kBKP = 72;
  constexpr int kStages = 3;

  extern __shared__ char smem_raw[];
  Bf16* as = reinterpret_cast<Bf16*>(smem_raw);
  Bf16* bs = as + kStages * kBM * kBKP;

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kBM;
  const int n0 = coord.tile_n * kBN;
  const int oho = oh * ow;
  const int total_m = b * oho;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  // Precompute spatial coordinates for the 4 A-tile rows this thread stages.
  int a_ob[4], a_ohy[4], a_owx[4];
  bool a_valid[4];
  int a_row_idx[4], a_col_idx[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    a_row_idx[i] = r;
    a_col_idx[i] = c;
    const int p = m0 + r;
    a_valid[i] = (p < total_m);
    const int ob = a_valid[i] ? (p / oho) : 0;
    const int rem = a_valid[i] ? (p - ob * oho) : 0;
    a_ob[i] = ob;
    a_ohy[i] = rem / ow;
    a_owx[i] = rem - a_ohy[i] * ow;
  }

  const int k_tiles = (ci + kBK - 1) / kBK;
  const int total_steps = 9 * k_tiles;

  auto stage_step = [&](int step, int st) {
    const int tap = step / k_tiles;
    const int k0 = (step - tap * k_tiles) * kBK;
    const int kh = tap / 3;
    const int kw = tap - kh * 3;
    Bf16* as_s = as + st * kBM * kBKP;
    Bf16* bs_s = bs + st * kBN * kBKP;
    const Bf16* w_tap = weight_toic + static_cast<size_t>(tap) * co * ci;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = a_row_idx[i];
      const int c = a_col_idx[i];
      const int kk = k0 + c;
      const int ih = a_ohy[i] * 2 + kh - 1;
      const int iw = a_owx[i] * 2 + kw - 1;
      const bool ok_a = a_valid[i] && (ih >= 0) && (ih < h) && (iw >= 0) &&
                        (iw < w) && (kk + 8 <= ci);
      const Bf16* ga =
          ok_a ? (in_nhwc + (((static_cast<size_t>(a_ob[i]) * h + ih) * w + iw) *
                                 ci +
                             kk))
               : in_nhwc;
      cp_async16(as_s + r * kBKP + c, ga, ok_a);

      const int oc = n0 + r;
      const bool ok_b = (oc < co) && (kk + 8 <= ci);
      const Bf16* gb =
          ok_b ? (w_tap + static_cast<size_t>(oc) * ci + kk) : weight_toic;
      cp_async16(bs_s + r * kBKP + c, gb, ok_b);
    }
  };

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

  stage_step(0, 0);
  cp_commit();
  if (total_steps > 1) {
    stage_step(1, 1);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int step = 0; step < total_steps; ++step) {
    if (step + 1 < total_steps) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (step + 2 < total_steps) {
      stage_step(step + 2, (step + 2) % kStages);
      cp_commit();
    }

    const int cur = step % kStages;
    const Bf16* asb = as + cur * kBM * kBKP;
    const Bf16* bsb = bs + cur * kBN * kBKP;
    #pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      uint32_t af[2][4], bfr[4][2];
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldmatrix_x4(af[mt],
                    asb + (wm * 32 + mt * 16 + a_row) * kBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt],
                    bsb + (wn * 32 + nt * 8 + b_row) * kBKP + kk + b_col);
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
    }
  }

  const int r0 = m0 + wm * 32 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r_a = r0 + mt * 16;
    const int r_b = r_a + 8;
    const bool va = (r_a < total_m);
    const bool vb = (r_b < total_m);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= co) continue;
      const float b0 = bias ? bf(__ldg(bias + c)) : 0.0f;
      const float b1 = bias ? bf(__ldg(bias + c + 1)) : 0.0f;
      if (va) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_nhwc + static_cast<size_t>(r_a) * co + c) =
            __floats2bfloat162_rn(gelu_f32(acc[mt][nt][0] + b0),
                                  gelu_f32(acc[mt][nt][1] + b1));
      }
      if (vb) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_nhwc + static_cast<size_t>(r_b) * co + c) =
            __floats2bfloat162_rn(gelu_f32(acc[mt][nt][2] + b0),
                                  gelu_f32(acc[mt][nt][3] + b1));
      }
    }
  }
}

// ---- Multi-Warp 1-Pass Online Softmax GQA + Split-KV FlashDecoding ---------

// Hopper SM90 Split-KV FlashDecoding with 2:1 GQA head sharing (head_dim==128).
// Each CTA handles 1 KV head (2 Q heads sharing every K/V load) for 1 KV split.
// 4 warps/CTA, premultiplied scale*log2e, single-cycle exp2f, bitwise BF16->F32.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
gqa_decode_splitkv_gqa2_128_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, float* __restrict__ part_out,
    float* __restrict__ part_lse, int num_splits, int nqh, int nkh,
    const int* __restrict__ d_pos_ptr) {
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

    float dot0 = fmaf(q0a, k01.x, fmaf(q0b, k01.y, fmaf(q0c, k23.x, q0d * k23.y)));
    float dot1 = fmaf(q1a, k01.x, fmaf(q1b, k01.y, fmaf(q1c, k23.x, q1d * k23.y)));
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

  // Warp 0 merges qh0, Warp 1 merges qh1 in parallel.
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

// Generic 1-head-per-CTA Split-KV FlashDecoding (head_dim==128, any GQA ratio).
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
gqa_decode_splitkv_1head_128_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, float* __restrict__ part_out,
    float* __restrict__ part_lse, int num_splits, int nqh, int nkh,
    const int* __restrict__ d_pos_ptr) {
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

// Stage-2 Split-KV reduction: 1 warp per Q head, merges num_splits -> BF16 out.
__global__ void __launch_bounds__(32) gqa_decode_splitkv_reduce_128_kernel(
    const float* __restrict__ part_out, const float* __restrict__ part_lse,
    Bf16* __restrict__ out, int num_splits) {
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

// Stage-2 Split-KV reduction emitting FP16 prescaled by 1/32 for FP8 O-proj.
__global__ void __launch_bounds__(32)
gqa_decode_splitkv_reduce_to_f16_scaled_128_kernel(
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

// 2:1 GQA head-sharing prefill attention (head_dim==128, causal or windowed).
// Halves K/V memory reads by computing both Q heads per KV head together.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
gqa_attention_prefill_gqa2_128_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, Bf16* __restrict__ out, int nkv, int nqh,
    int nkh, bool causal, int window_len, int q_offset) {
  constexpr int kHeadDim = 128;
  const int qi = blockIdx.y;
  const int kvh = blockIdx.x;
  const int qh0 = kvh * 2;
  const int qh1 = qh0 + 1;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float scale_log2e = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

  int lo = 0, hi = 0;
  if (causal) {
    lo = 0;
    hi = min(nkv, q_offset + qi + 1);
  } else {
    const AsrAttnWindow win = asr_audio_attn_window_bounds(qi, nkv, window_len);
    lo = win.lo;
    hi = win.hi;
  }

  const uint2 qv0 = __ldg(
      reinterpret_cast<const uint2*>(
          q + (static_cast<size_t>(qi) * nqh + qh0) * kHeadDim) +
      lane);
  const uint2 qv1 = __ldg(
      reinterpret_cast<const uint2*>(
          q + (static_cast<size_t>(qi) * nqh + qh1) * kHeadDim) +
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

  for (int kj = lo + wid; kj < hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kv_off) + lane);
    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kv_off) + lane);
    const float2 k01 = bf16x2_to_f32x2_fast(kv.x);
    const float2 k23 = bf16x2_to_f32x2_fast(kv.y);

    float dot0 = fmaf(q0a, k01.x, fmaf(q0b, k01.y, fmaf(q0c, k23.x, q0d * k23.y)));
    float dot1 = fmaf(q1a, k01.x, fmaf(q1b, k01.y, fmaf(q1c, k23.x, q1d * k23.y)));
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
    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r0 = fmaf(sm_acc[wid][w][lane * 4 + 0], sc[w], r0);
      r1 = fmaf(sm_acc[wid][w][lane * 4 + 1], sc[w], r1);
      r2 = fmaf(sm_acc[wid][w][lane * 4 + 2], sc[w], r2);
      r3 = fmaf(sm_acc[wid][w][lane * 4 + 3], sc[w], r3);
    }
    Bf16* orow = out + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
    uint2 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(r0 * inv, r1 * inv);
    ob[1] = __floats2bfloat162_rn(r2 * inv, r3 * inv);
    reinterpret_cast<uint2*>(orow)[lane] = ov;
  }
}

// Multi-warp single-pass Online Softmax for head_dim == 128 BF16.
// Each lane holds 4 contiguous BF16 elements (uint2 coalesced loads).
// Only ONE __syncthreads() in the entire kernel (at final warp merge).
template <int kWarps, bool kDevPos>
__global__ void __launch_bounds__(kWarps * 32) gqa_attention_128_bf16_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, Bf16* __restrict__ out, int nkv, int nqh,
    int nkh, bool causal, int window_len, int q_offset,
    const int* __restrict__ d_pos_ptr) {
  constexpr int kHeadDim = 128;
  const int qi = kDevPos ? 0 : blockIdx.y;
  const int qh = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh * nkh / nqh;
  const float scale = rsqrtf(static_cast<float>(kHeadDim));

  int lo = 0, hi = 0;
  if constexpr (kDevPos) {
    lo = 0;
    hi = (*d_pos_ptr) + 1;
  } else if (causal) {
    lo = 0;
    hi = min(nkv, q_offset + qi + 1);
  } else {
    const AsrAttnWindow win = asr_audio_attn_window_bounds(qi, nkv, window_len);
    lo = win.lo;
    hi = win.hi;
  }

  const Bf16* qrow = q + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qrow) + lane);
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 q01 = __bfloat1622float2(qb[0]);
  const float2 q23 = __bfloat1622float2(qb[1]);

  float w_max = -INFINITY;
  float w_sum = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kj = lo + wid; kj < hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kv_off) + lane);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const float2 k01 = __bfloat1622float2(kb[0]);
    const float2 k23 = __bfloat1622float2(kb[1]);
    float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float score = dot * scale;
    const float new_max = fmaxf(w_max, score);
    const float alpha = (w_sum > 0.0f) ? expf(w_max - new_max) : 0.0f;
    const float p = expf(score - new_max);
    w_sum = w_sum * alpha + p;
    w_max = new_max;

    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kv_off) + lane);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    const float2 v01 = __bfloat1622float2(vb[0]);
    const float2 v23 = __bfloat1622float2(vb[1]);
    a0 = a0 * alpha + p * v01.x;
    a1 = a1 * alpha + p * v01.y;
    a2 = a2 * alpha + p * v23.x;
    a3 = a3 * alpha + p * v23.y;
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
    float scale_w[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (sm_sum[w] > 0.0f) {
        scale_w[w] = expf(sm_max[w] - g_max);
        g_sum += sm_sum[w] * scale_w[w];
      } else {
        scale_w[w] = 0.0f;
      }
    }
    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r0 += sm_acc[w][lane * 4 + 0] * scale_w[w];
      r1 += sm_acc[w][lane * 4 + 1] * scale_w[w];
      r2 += sm_acc[w][lane * 4 + 2] * scale_w[w];
      r3 += sm_acc[w][lane * 4 + 3] * scale_w[w];
    }
    Bf16* orow = out + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
    uint2 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(r0 * inv, r1 * inv);
    ob[1] = __floats2bfloat162_rn(r2 * inv, r3 * inv);
    reinterpret_cast<uint2*>(orow)[lane] = ov;
  }
}

// 2-query-paired 4-warp Online Softmax for head_dim == 64 BF16 (Audio Encoder).
// Pairs (2*by, 2*by+1) inside the same even-length bidirectional window so every
// K/V vector is read ONCE and reused across two query tokens, with single-cycle
// exp2f and bitwise BF16->F32.
__global__ void __launch_bounds__(128) gqa_attention_64_pair_bf16_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, Bf16* __restrict__ out, int nq, int nkv,
    int nqh, int nkh, int window_len) {
  constexpr int kHeadDim = 64;
  constexpr int kWarps = 4;
  const int qi0 = blockIdx.y * 2;
  const int qi1 = qi0 + 1;
  const bool has1 = (qi1 < nq);
  const int qh = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh * nkh / nqh;
  const float scale_log2e = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

  const AsrAttnWindow win = asr_audio_attn_window_bounds(qi0, nkv, window_len);

  const uint32_t qraw0 = __ldg(
      reinterpret_cast<const uint32_t*>(
          q + (static_cast<size_t>(qi0) * nqh + qh) * kHeadDim) +
      lane);
  const float2 q0f = bf16x2_to_f32x2_fast(qraw0);
  const float q0x = q0f.x * scale_log2e, q0y = q0f.y * scale_log2e;
  float q1x = 0.0f, q1y = 0.0f;
  if (has1) {
    const uint32_t qraw1 = __ldg(
        reinterpret_cast<const uint32_t*>(
            q + (static_cast<size_t>(qi1) * nqh + qh) * kHeadDim) +
        lane);
    const float2 q1f = bf16x2_to_f32x2_fast(qraw1);
    q1x = q1f.x * scale_log2e;
    q1y = q1f.y * scale_log2e;
  }

  float m0 = -INFINITY, s0 = 0.0f, a00 = 0.0f, a01 = 0.0f;
  float m1 = -INFINITY, s1 = 0.0f, a10 = 0.0f, a11 = 0.0f;

  for (int kj = win.lo + wid; kj < win.hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const uint32_t kraw = __ldg(reinterpret_cast<const uint32_t*>(k + kv_off) + lane);
    const uint32_t vraw = __ldg(reinterpret_cast<const uint32_t*>(v + kv_off) + lane);
    const float2 kf = bf16x2_to_f32x2_fast(kraw);
    float dot0 = fmaf(q0x, kf.x, q0y * kf.y);
    float dot1 = fmaf(q1x, kf.x, q1y * kf.y);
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

    const float2 vf = bf16x2_to_f32x2_fast(vraw);
    a00 = fmaf(a00, al0, p0 * vf.x);
    a01 = fmaf(a01, al0, p0 * vf.y);
    a10 = fmaf(a10, al1, p1 * vf.x);
    a11 = fmaf(a11, al1, p1 * vf.y);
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
  sm_acc[0][wid][lane * 2 + 0] = a00;
  sm_acc[0][wid][lane * 2 + 1] = a01;
  sm_acc[1][wid][lane * 2 + 0] = a10;
  sm_acc[1][wid][lane * 2 + 1] = a11;
  __syncthreads();

  if (wid == 0 || (wid == 1 && has1)) {
    const int qi = (wid == 0) ? qi0 : qi1;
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
    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r0 = fmaf(sm_acc[wid][w][lane * 2 + 0], sc[w], r0);
      r1 = fmaf(sm_acc[wid][w][lane * 2 + 1], sc[w], r1);
    }
    Bf16* orow = out + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
    reinterpret_cast<__nv_bfloat162*>(orow)[lane] =
        __floats2bfloat162_rn(r0 * inv, r1 * inv);
  }
}

// 4-warp single-pass Online Softmax for head_dim == 64 BF16 (Audio Encoder).
// Each lane holds 2 contiguous BF16 elements (__nv_bfloat162 coalesced loads).
// Only ONE __syncthreads() in the entire kernel.
__global__ void __launch_bounds__(128) gqa_attention_64_bf16_kernel(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k,
    const Bf16* __restrict__ v, Bf16* __restrict__ out, int nkv, int nqh,
    int nkh, bool causal, int window_len, int q_offset) {
  constexpr int kHeadDim = 64;
  constexpr int kWarps = 4;
  const int qi = blockIdx.y;
  const int qh = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh * nkh / nqh;
  const float scale = rsqrtf(static_cast<float>(kHeadDim));

  int lo = 0, hi = 0;
  if (causal) {
    lo = 0;
    hi = min(nkv, q_offset + qi + 1);
  } else {
    const AsrAttnWindow win = asr_audio_attn_window_bounds(qi, nkv, window_len);
    lo = win.lo;
    hi = win.hi;
  }

  const Bf16* qrow = q + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
  const __nv_bfloat162 qv =
      __ldg(reinterpret_cast<const __nv_bfloat162*>(qrow) + lane);
  const float2 q01 = __bfloat1622float2(qv);

  float w_max = -INFINITY;
  float w_sum = 0.0f;
  float a0 = 0.0f, a1 = 0.0f;

  for (int kj = lo + wid; kj < hi; kj += kWarps) {
    const size_t kv_off = (static_cast<size_t>(kj) * nkh + kvh) * kHeadDim;
    const __nv_bfloat162 kv =
        __ldg(reinterpret_cast<const __nv_bfloat162*>(k + kv_off) + lane);
    const float2 k01 = __bfloat1622float2(kv);
    float dot = q01.x * k01.x + q01.y * k01.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float score = dot * scale;
    const float new_max = fmaxf(w_max, score);
    const float alpha = (w_sum > 0.0f) ? expf(w_max - new_max) : 0.0f;
    const float p = expf(score - new_max);
    w_sum = w_sum * alpha + p;
    w_max = new_max;

    const __nv_bfloat162 vv =
        __ldg(reinterpret_cast<const __nv_bfloat162*>(v + kv_off) + lane);
    const float2 v01 = __bfloat1622float2(vv);
    a0 = a0 * alpha + p * v01.x;
    a1 = a1 * alpha + p * v01.y;
  }

  __shared__ float sm_max[kWarps];
  __shared__ float sm_sum[kWarps];
  __shared__ float sm_acc[kWarps][kHeadDim];
  if (lane == 0) {
    sm_max[wid] = w_max;
    sm_sum[wid] = w_sum;
  }
  sm_acc[wid][lane * 2 + 0] = a0;
  sm_acc[wid][lane * 2 + 1] = a1;
  __syncthreads();

  if (wid == 0) {
    float g_max = -INFINITY;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w)
      if (sm_sum[w] > 0.0f) g_max = fmaxf(g_max, sm_max[w]);
    float g_sum = 0.0f;
    float scale_w[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (sm_sum[w] > 0.0f) {
        scale_w[w] = expf(sm_max[w] - g_max);
        g_sum += sm_sum[w] * scale_w[w];
      } else {
        scale_w[w] = 0.0f;
      }
    }
    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      r0 += sm_acc[w][lane * 2 + 0] * scale_w[w];
      r1 += sm_acc[w][lane * 2 + 1] * scale_w[w];
    }
    Bf16* orow = out + (static_cast<size_t>(qi) * nqh + qh) * kHeadDim;
    reinterpret_cast<__nv_bfloat162*>(orow)[lane] =
        __floats2bfloat162_rn(r0 * inv, r1 * inv);
  }
}

// Generic fallback GQA kernel (no device lambdas).
__device__ float gqa_block_dot(const float* qs, const Bf16* row, int head_dim,
                               float* scratch) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  float partial = 0.0f;
  for (int i = tid; i < head_dim; i += blockDim.x)
    partial += qs[i] * bf(row[i]);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    partial += __shfl_down_sync(0xffffffffu, partial, off);
  if (lane == 0) scratch[wid] = partial;
  __syncthreads();
  __shared__ float s_dot;
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += scratch[w];
    s_dot = total;
  }
  __syncthreads();
  return s_dot;
}

__global__ void gqa_fallback_kernel(const Bf16* q, const Bf16* k, const Bf16* v,
                                    Bf16* out, int nq, int nkv, int n_q_heads,
                                    int n_kv_heads, int head_dim, bool causal,
                                    int window_len, int q_offset) {
  extern __shared__ float smem[];
  float* qs = smem;
  float* acc = smem + head_dim;
  float* reduce = smem + 2 * head_dim;
  __shared__ float s_max, s_sum, s_w;
  const int qi = blockIdx.y, qh = blockIdx.x;
  if (qi >= nq) return;
  const int tid = threadIdx.x;
  const int kvh = qh * n_kv_heads / n_q_heads;
  const Bf16* qrow = q + (static_cast<size_t>(qi) * n_q_heads + qh) * head_dim;
  if (tid < head_dim) qs[tid] = bf(qrow[tid]);
  __syncthreads();

  int lo = 0, hi = 0;
  if (causal) {
    lo = 0;
    hi = min(nkv, q_offset + qi + 1);
  } else {
    const AsrAttnWindow win = asr_audio_attn_window_bounds(qi, nkv, window_len);
    lo = win.lo;
    hi = win.hi;
  }
  const float scale = rsqrtf(static_cast<float>(head_dim));

  if (tid == 0) s_max = -INFINITY;
  __syncthreads();
  for (int kj = lo; kj < hi; ++kj) {
    const Bf16* krow = k + (static_cast<size_t>(kj) * n_kv_heads + kvh) * head_dim;
    const float dot = gqa_block_dot(qs, krow, head_dim, reduce) * scale;
    if (tid == 0) s_max = fmaxf(s_max, dot);
    __syncthreads();
  }
  const float mx = s_max;

  if (tid == 0) s_sum = 0.0f;
  if (tid < head_dim) acc[tid] = 0.0f;
  __syncthreads();
  for (int kj = lo; kj < hi; ++kj) {
    const Bf16* krow = k + (static_cast<size_t>(kj) * n_kv_heads + kvh) * head_dim;
    const float weight = expf(gqa_block_dot(qs, krow, head_dim, reduce) * scale - mx);
    if (tid == 0) {
      s_w = weight;
      s_sum += weight;
    }
    __syncthreads();
    const Bf16* vrow = v + (static_cast<size_t>(kj) * n_kv_heads + kvh) * head_dim;
    if (tid < head_dim) acc[tid] += s_w * bf(vrow[tid]);
    __syncthreads();
  }
  if (tid < head_dim) {
    Bf16* orow = out + (static_cast<size_t>(qi) * n_q_heads + qh) * head_dim;
    orow[tid] = __float2bfloat16(acc[tid] / s_sum);
  }
}

// ---- Argmax -----------------------------------------------------------------

__global__ void argmax_kernel(const float* __restrict__ x, int n,
                              int* __restrict__ best_idx) {
  float local_val = -INFINITY;
  int local_idx = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = __ldg(x + i);
    if (v > local_val) {
      local_val = v;
      local_idx = i;
    }
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, local_val, off);
    const int oi = __shfl_down_sync(0xffffffffu, local_idx, off);
    if (ov > local_val) {
      local_val = ov;
      local_idx = oi;
    }
  }
  __shared__ float wv[32];
  __shared__ int wi[32];
  if (lane == 0) {
    wv[wid] = local_val;
    wi[wid] = local_idx;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = (blockDim.x + 31) / 32;
    if (lane < nw) {
      local_val = wv[lane];
      local_idx = wi[lane];
    } else {
      local_val = -INFINITY;
      local_idx = 0;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, local_val, off);
      const int oi = __shfl_down_sync(0xffffffffu, local_idx, off);
      if (ov > local_val) {
        local_val = ov;
        local_idx = oi;
      }
    }
    if (lane == 0) *best_idx = local_idx;
  }
}

// ---- SM90 3-Stage 64x64x64 BF16 Tensor Core GEMM (prefill & audio encoder) -

constexpr int kMmaBM = 64;
constexpr int kMmaBN = 64;
constexpr int kMmaBK = 64;
constexpr int kMmaBKP = kMmaBK + 8;  // 72 Bf16 = 144B (16B aligned, bank-free)
constexpr int kMmaThreads = 128;     // 4 warps (2x2)
constexpr int kMmaStages = 3;
constexpr size_t kMmaSmemBytes =
    static_cast<size_t>(kMmaStages) * (kMmaBM * kMmaBKP + kMmaBN * kMmaBKP) *
    sizeof(Bf16);  // 55,296 B (54 KiB -> 3-4 CTAs/SM on SM90's 228 KiB smem)

template <int kRows>
__device__ __forceinline__ void mma_stage_tile(Bf16* dst, const Bf16* src,
                                               int k0, int k, int valid_rows,
                                               int row_base) {
  constexpr int kVec = kMmaBK / 8;  // 8 uint4s per row
  constexpr int kSteps = (kRows * kVec) / kMmaThreads;
  #pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const int idx = threadIdx.x + i * kMmaThreads;
    const int r = idx / kVec;
    const int c = (idx % kVec) * 8;
    const int kk = k0 + c;
    const bool ok = (r < valid_rows) && (kk + 8 <= k);
    const Bf16* g =
        ok ? (src + static_cast<size_t>(row_base + r) * k + kk) : src;
    cp_async16(dst + r * kMmaBKP + c, g, ok);
  }
}

__device__ __forceinline__ void mma_stage_ab(Bf16* as, Bf16* bs, const Bf16* a,
                                             const Bf16* b, int kb, int s,
                                             int m0, int rows, int n0, int n,
                                             int k) {
  mma_stage_tile<kMmaBM>(as + s * kMmaBM * kMmaBKP, a, kb * kMmaBK, k,
                         rows - m0, m0);
  mma_stage_tile<kMmaBN>(bs + s * kMmaBN * kMmaBKP, b, kb * kMmaBK, k, n - n0,
                         n0);
}

// SM90 3-Stage 32x64x64 BF16 Tensor Core GEMM for narrow-N / small-M shapes
// (41.5 KiB static smem -> high SM occupancy, minimal M-padding waste).
template <int kEpilogue>
__global__ void __launch_bounds__(kMmaThreads, 4) gemm_mma_32x64_kernel(
    Bf16* __restrict__ c_out, const Bf16* __restrict__ a,
    const Bf16* __restrict__ b, const Bf16* __restrict__ bias, int rows, int k,
    int n) {
  constexpr int kBM32 = 32;
  alignas(16) __shared__ uint16_t as_raw[kMmaStages * kBM32 * kMmaBKP];
  alignas(16) __shared__ uint16_t bs_raw[kMmaStages * kMmaBN * kMmaBKP];
  Bf16* as = reinterpret_cast<Bf16*>(as_raw);
  Bf16* bs = reinterpret_cast<Bf16*>(bs_raw);

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kBM32;
  const int n0 = coord.tile_n * kMmaBN;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;  // 0..1 -> 16 rows each
  const int wn = warp & 1;   // 0..1 -> 32 cols each

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt)
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc[nt][q] = 0.0f;

  auto stage32 = [&](int kb, int s) {
    mma_stage_tile<kBM32>(as + s * kBM32 * kMmaBKP, a, kb * kMmaBK, k,
                          rows - m0, m0);
    mma_stage_tile<kMmaBN>(bs + s * kMmaBN * kMmaBKP, b, kb * kMmaBK, k,
                           n - n0, n0);
  };

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  stage32(0, 0);
  cp_commit();
  if (nblk > 1) {
    stage32(1, 1);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      stage32(kb + 2, (kb + 2) % kMmaStages);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kBM32 * kMmaBKP;
    const Bf16* bsb = bs + cur * kMmaBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[4], bfr[4][2];
      ldmatrix_x4(af, asb + (wm * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt],
                    bsb + (wn * 32 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[nt], af, bfr[nt]);
    }
  }

  const int r = m0 + wm * 16 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c = c0 + nt * 8;
    if (c >= n) continue;
    float v0 = acc[nt][0], v1 = acc[nt][1];
    float v2 = acc[nt][2], v3 = acc[nt][3];
    if (bias) {
      const float b0 = bf(__ldg(bias + c));
      const float b1 = bf(__ldg(bias + c + 1));
      v0 += b0;
      v1 += b1;
      v2 += b0;
      v3 += b1;
    }
    if constexpr (kEpilogue == 1) {
      if (r < rows) {
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r) * n + c);
        const float2 cur = __bfloat1622float2(*dst);
        const float2 add = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
        *dst = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
      }
      if (r + 8 < rows) {
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r + 8) * n + c);
        const float2 cur = __bfloat1622float2(*dst);
        const float2 add = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
        *dst = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
      }
    } else if constexpr (kEpilogue == 2) {
      if (r < rows) {
        const float2 p = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r) * n + c) =
            __floats2bfloat162_rn(gelu_f32(p.x), gelu_f32(p.y));
      }
      if (r + 8 < rows) {
        const float2 p = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r + 8) * n + c) =
            __floats2bfloat162_rn(gelu_f32(p.x), gelu_f32(p.y));
      }
    } else {
      if (r < rows)
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r) * n + c) =
            __floats2bfloat162_rn(v0, v1);
      if (r + 8 < rows)
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r + 8) * n + c) =
            __floats2bfloat162_rn(v2, v3);
    }
  }
}

// kEpilogue: 0 = store, 1 = add_residual (exact BF16), 2 = gelu (exact BF16)
template <int kEpilogue>
__global__ void __launch_bounds__(kMmaThreads, 3) gemm_mma_64x64_kernel(
    Bf16* __restrict__ c_out, const Bf16* __restrict__ a,
    const Bf16* __restrict__ b, const Bf16* __restrict__ bias, int rows, int k,
    int n) {
  extern __shared__ char smem_raw[];
  Bf16* as = reinterpret_cast<Bf16*>(smem_raw);
  Bf16* bs = as + kMmaStages * kMmaBM * kMmaBKP;

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kMmaBM;
  const int n0 = coord.tile_n * kMmaBN;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  mma_stage_ab(as, bs, a, b, 0, 0, m0, rows, n0, n, k);
  cp_commit();
  if (nblk > 1) {
    mma_stage_ab(as, bs, a, b, 1, 1, m0, rows, n0, n, k);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      mma_stage_ab(as, bs, a, b, kb + 2, (kb + 2) % kMmaStages, m0, rows, n0, n,
                   k);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kMmaBM * kMmaBKP;
    const Bf16* bsb = bs + cur * kMmaBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[2][4], bfr[4][2];
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldmatrix_x4(af[mt],
                    asb + (wm * 32 + mt * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt],
                    bsb + (wn * 32 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
    }
  }

  const int r0 = m0 + wm * 32 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= n) continue;
      float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
      float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
      if (bias) {
        const float b0 = bf(__ldg(bias + c));
        const float b1 = bf(__ldg(bias + c + 1));
        v0 += b0;
        v1 += b1;
        v2 += b0;
        v3 += b1;
      }
      const int r = r0 + mt * 16;
      if constexpr (kEpilogue == 1) {
        if (r < rows) {
          __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r) * n + c);
          const float2 cur = __bfloat1622float2(*dst);
          const float2 add = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
          *dst = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
        }
        if (r + 8 < rows) {
          __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r + 8) * n + c);
          const float2 cur = __bfloat1622float2(*dst);
          const float2 add = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
          *dst = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
        }
      } else if constexpr (kEpilogue == 2) {
        if (r < rows) {
          const float2 p = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
          *reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r) * n + c) =
              __floats2bfloat162_rn(gelu_f32(p.x), gelu_f32(p.y));
        }
        if (r + 8 < rows) {
          const float2 p = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
          *reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r + 8) * n + c) =
              __floats2bfloat162_rn(gelu_f32(p.x), gelu_f32(p.y));
        }
      } else {
        if (r < rows)
          *reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r) * n + c) =
              __floats2bfloat162_rn(v0, v1);
        if (r + 8 < rows)
          *reinterpret_cast<__nv_bfloat162*>(
              c_out + static_cast<size_t>(r + 8) * n + c) =
              __floats2bfloat162_rn(v2, v3);
      }
    }
  }
}

// Fused 3-way Q/K/V 3-stage 32x64x64 BF16 MMA GEMM (41.5 KiB static smem,
// minimal M-padding waste for m <= 256 such as audio encoder and prefill).
__global__ void __launch_bounds__(kMmaThreads, 4) gemm_qkv_mma_32x64_kernel(
    QkvGemvDesc desc, const Bf16* __restrict__ a, int rows, int k) {
  constexpr int kBM32 = 32;
  alignas(16) __shared__ uint16_t as_raw[kMmaStages * kBM32 * kMmaBKP];
  alignas(16) __shared__ uint16_t bs_raw[kMmaStages * kMmaBN * kMmaBKP];
  Bf16* as = reinterpret_cast<Bf16*>(as_raw);
  Bf16* bs = reinterpret_cast<Bf16*>(bs_raw);

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const AsrMultiGemvRowLoc loc =
      asr_qkv_mma_locate_tile(coord.tile_n, desc.n_out, kMmaBN);
  if (loc.proj < 0) return;

  const Bf16* b = desc.w[loc.proj];
  const Bf16* bias = desc.bias[loc.proj];
  Bf16* c_out = desc.out[loc.proj];
  const int n = desc.n_out[loc.proj];
  const int m0 = coord.tile_m * kBM32;
  const int n0 = loc.local_row;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt)
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc[nt][q] = 0.0f;

  auto stage32 = [&](int kb, int s) {
    mma_stage_tile<kBM32>(as + s * kBM32 * kMmaBKP, a, kb * kMmaBK, k,
                          rows - m0, m0);
    mma_stage_tile<kMmaBN>(bs + s * kMmaBN * kMmaBKP, b, kb * kMmaBK, k,
                           n - n0, n0);
  };

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  stage32(0, 0);
  cp_commit();
  if (nblk > 1) {
    stage32(1, 1);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      stage32(kb + 2, (kb + 2) % kMmaStages);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kBM32 * kMmaBKP;
    const Bf16* bsb = bs + cur * kMmaBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[4], bfr[4][2];
      ldmatrix_x4(af, asb + (wm * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt],
                    bsb + (wn * 32 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[nt], af, bfr[nt]);
    }
  }

  const int r = m0 + wm * 16 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c = c0 + nt * 8;
    if (c >= n) continue;
    float v0 = acc[nt][0], v1 = acc[nt][1];
    float v2 = acc[nt][2], v3 = acc[nt][3];
    if (bias) {
      const float b0 = bf(__ldg(bias + c));
      const float b1 = bf(__ldg(bias + c + 1));
      v0 += b0;
      v1 += b1;
      v2 += b0;
      v3 += b1;
    }
    if (r < rows)
      *reinterpret_cast<__nv_bfloat162*>(
          c_out + static_cast<size_t>(r) * n + c) =
          __floats2bfloat162_rn(v0, v1);
    if (r + 8 < rows)
      *reinterpret_cast<__nv_bfloat162*>(
          c_out + static_cast<size_t>(r + 8) * n + c) =
          __floats2bfloat162_rn(v2, v3);
  }
}

// Fused 3-way Q/K/V 3-stage 64x64x64 BF16 MMA GEMM sharing input `a`.
// Eliminates SM under-subscription and launches 1 kernel instead of 3 during
// audio encoder and text prefill forward passes.
__global__ void __launch_bounds__(kMmaThreads, 3) gemm_qkv_mma_64x64_kernel(
    QkvGemvDesc desc, const Bf16* __restrict__ a, int rows, int k) {
  extern __shared__ char smem_raw[];
  Bf16* as = reinterpret_cast<Bf16*>(smem_raw);
  Bf16* bs = as + kMmaStages * kMmaBM * kMmaBKP;

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const AsrMultiGemvRowLoc loc =
      asr_qkv_mma_locate_tile(coord.tile_n, desc.n_out, kMmaBN);
  if (loc.proj < 0) return;

  const Bf16* b = desc.w[loc.proj];
  const Bf16* bias = desc.bias[loc.proj];
  Bf16* c_out = desc.out[loc.proj];
  const int n = desc.n_out[loc.proj];
  const int m0 = coord.tile_m * kMmaBM;
  const int n0 = loc.local_row;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  mma_stage_ab(as, bs, a, b, 0, 0, m0, rows, n0, n, k);
  cp_commit();
  if (nblk > 1) {
    mma_stage_ab(as, bs, a, b, 1, 1, m0, rows, n0, n, k);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      mma_stage_ab(as, bs, a, b, kb + 2, (kb + 2) % kMmaStages, m0, rows, n0, n,
                   k);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kMmaBM * kMmaBKP;
    const Bf16* bsb = bs + cur * kMmaBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[2][4], bfr[4][2];
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldmatrix_x4(af[mt],
                    asb + (wm * 32 + mt * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt],
                    bsb + (wn * 32 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
    }
  }

  const int r0 = m0 + wm * 32 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= n) continue;
      float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
      float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
      if (bias) {
        const float b0 = bf(__ldg(bias + c));
        const float b1 = bf(__ldg(bias + c + 1));
        v0 += b0;
        v1 += b1;
        v2 += b0;
        v3 += b1;
      }
      const int r = r0 + mt * 16;
      if (r < rows)
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r) * n + c) =
            __floats2bfloat162_rn(v0, v1);
      if (r + 8 < rows)
        *reinterpret_cast<__nv_bfloat162*>(
            c_out + static_cast<size_t>(r + 8) * n + c) =
            __floats2bfloat162_rn(v2, v3);
    }
  }
}

// Fused dual-output SwiGLU 3-stage 32x32x64 BF16 MMA GEMM for prefill (m >= 16).
// 41.5 KiB static shared memory -> high SM occupancy and minimal M-padding waste.
__global__ void __launch_bounds__(kMmaThreads, 4) gemm_swiglu_mma_32x32_kernel(
    Bf16* __restrict__ out, const Bf16* __restrict__ a,
    const Bf16* __restrict__ w_gate, const Bf16* __restrict__ w_up, int rows,
    int k, int n) {
  constexpr int kSwBM = 32;
  constexpr int kSwBN = 32;
  alignas(16) __shared__ uint16_t as_raw[kMmaStages * kSwBM * kMmaBKP];
  alignas(16) __shared__ uint16_t bg_raw[kMmaStages * kSwBN * kMmaBKP];
  alignas(16) __shared__ uint16_t bu_raw[kMmaStages * kSwBN * kMmaBKP];
  Bf16* as = reinterpret_cast<Bf16*>(as_raw);
  Bf16* bg = reinterpret_cast<Bf16*>(bg_raw);
  Bf16* bu = reinterpret_cast<Bf16*>(bu_raw);

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kSwBM;
  const int n0 = coord.tile_n * kSwBN;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;  // 0..1 -> 16 rows each
  const int wn = warp & 1;   // 0..1 -> 16 cols each

  float acc_g[2][4];
  float acc_u[2][4];
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt)
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc_g[nt][q] = 0.0f;
      acc_u[nt][q] = 0.0f;
    }

  auto stage_sw = [&](int kb, int s) {
    mma_stage_tile<kSwBM>(as + s * kSwBM * kMmaBKP, a, kb * kMmaBK, k,
                          rows - m0, m0);
    mma_stage_tile<kSwBN>(bg + s * kSwBN * kMmaBKP, w_gate, kb * kMmaBK, k,
                          n - n0, n0);
    mma_stage_tile<kSwBN>(bu + s * kSwBN * kMmaBKP, w_up, kb * kMmaBK, k,
                          n - n0, n0);
  };

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  stage_sw(0, 0);
  cp_commit();
  if (nblk > 1) {
    stage_sw(1, 1);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      stage_sw(kb + 2, (kb + 2) % kMmaStages);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kSwBM * kMmaBKP;
    const Bf16* bgb = bg + cur * kSwBN * kMmaBKP;
    const Bf16* bub = bu + cur * kSwBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[4], bgf[2][2], buf[2][2];
      ldmatrix_x4(af, asb + (wm * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ldmatrix_x2(bgf[nt],
                    bgb + (wn * 16 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
        ldmatrix_x2(buf[nt],
                    bub + (wn * 16 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      }
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        mma_m16n8k16(acc_g[nt], af, bgf[nt]);
        mma_m16n8k16(acc_u[nt], af, buf[nt]);
      }
    }
  }

  const int r = m0 + wm * 16 + (lane >> 2);
  const int c0 = n0 + wn * 16 + (lane & 3) * 2;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int c = c0 + nt * 8;
    if (c >= n) continue;
    if (r < rows) {
      const float2 g01 = __bfloat1622float2(
          __floats2bfloat162_rn(acc_g[nt][0], acc_g[nt][1]));
      const float2 u01 = __bfloat1622float2(
          __floats2bfloat162_rn(acc_u[nt][0], acc_u[nt][1]));
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * n + c) =
          __floats2bfloat162_rn(u01.x * g01.x / (1.0f + expf(-g01.x)),
                                u01.y * g01.y / (1.0f + expf(-g01.y)));
    }
    if (r + 8 < rows) {
      const float2 g23 = __bfloat1622float2(
          __floats2bfloat162_rn(acc_g[nt][2], acc_g[nt][3]));
      const float2 u23 = __bfloat1622float2(
          __floats2bfloat162_rn(acc_u[nt][2], acc_u[nt][3]));
      *reinterpret_cast<__nv_bfloat162*>(
          out + static_cast<size_t>(r + 8) * n + c) =
          __floats2bfloat162_rn(u23.x * g23.x / (1.0f + expf(-g23.x)),
                                u23.y * g23.y / (1.0f + expf(-g23.y)));
    }
  }
}

// Fused dual-output SwiGLU 3-stage 64x32x64 BF16 MMA GEMM for prefill (m >= 16).
// Stages input A once per K-block alongside both W_gate (32 rows) and W_up (32
// rows), computes exact BF16-rounded silu(gate) * up in registers, and eliminates
// the intermediate d_up buffer write/read and standalone silu_mul launch.
__global__ void __launch_bounds__(kMmaThreads, 3) gemm_swiglu_mma_64x32_kernel(
    Bf16* __restrict__ out, const Bf16* __restrict__ a,
    const Bf16* __restrict__ w_gate, const Bf16* __restrict__ w_up, int rows,
    int k, int n) {
  constexpr int kSwBN = 32;
  extern __shared__ char smem_raw[];
  Bf16* as = reinterpret_cast<Bf16*>(smem_raw);
  Bf16* bg = as + kMmaStages * kMmaBM * kMmaBKP;
  Bf16* bu = bg + kMmaStages * kSwBN * kMmaBKP;

  const AsrGemmTileCoord coord = asr_swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kMmaBM;
  const int n0 = coord.tile_n * kSwBN;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  float acc_g[2][2][4];
  float acc_u[2][2][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc_g[mt][nt][q] = 0.0f;
        acc_u[mt][nt][q] = 0.0f;
      }

  auto stage_sw = [&](int kb, int s) {
    mma_stage_tile<kMmaBM>(as + s * kMmaBM * kMmaBKP, a, kb * kMmaBK, k,
                           rows - m0, m0);
    mma_stage_tile<kSwBN>(bg + s * kSwBN * kMmaBKP, w_gate, kb * kMmaBK, k,
                          n - n0, n0);
    mma_stage_tile<kSwBN>(bu + s * kSwBN * kMmaBKP, w_up, kb * kMmaBK, k,
                          n - n0, n0);
  };

  const int nblk = (k + kMmaBK - 1) / kMmaBK;
  stage_sw(0, 0);
  cp_commit();
  if (nblk > 1) {
    stage_sw(1, 1);
    cp_commit();
  }

  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    if (kb + 1 < nblk) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    if (kb + 2 < nblk) {
      stage_sw(kb + 2, (kb + 2) % kMmaStages);
      cp_commit();
    }

    const int cur = kb % kMmaStages;
    const Bf16* asb = as + cur * kMmaBM * kMmaBKP;
    const Bf16* bgb = bg + cur * kSwBN * kMmaBKP;
    const Bf16* bub = bu + cur * kSwBN * kMmaBKP;
    #pragma unroll
    for (int kk = 0; kk < kMmaBK; kk += 16) {
      uint32_t af[2][4], bgf[2][2], buf[2][2];
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldmatrix_x4(af[mt],
                    asb + (wm * 32 + mt * 16 + a_row) * kMmaBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ldmatrix_x2(bgf[nt],
                    bgb + (wn * 16 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
        ldmatrix_x2(buf[nt],
                    bub + (wn * 16 + nt * 8 + b_row) * kMmaBKP + kk + b_col);
      }
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          mma_m16n8k16(acc_g[mt][nt], af[mt], bgf[nt]);
          mma_m16n8k16(acc_u[mt][nt], af[mt], buf[nt]);
        }
    }
  }

  const int r0 = m0 + wm * 32 + (lane >> 2);
  const int c0 = n0 + wn * 16 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r = r0 + mt * 16;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= n) continue;
      if (r < rows) {
        const float2 g01 = __bfloat1622float2(
            __floats2bfloat162_rn(acc_g[mt][nt][0], acc_g[mt][nt][1]));
        const float2 u01 = __bfloat1622float2(
            __floats2bfloat162_rn(acc_u[mt][nt][0], acc_u[mt][nt][1]));
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * n +
                                           c) =
            __floats2bfloat162_rn(u01.x * g01.x / (1.0f + expf(-g01.x)),
                                  u01.y * g01.y / (1.0f + expf(-g01.y)));
      }
      if (r + 8 < rows) {
        const float2 g23 = __bfloat1622float2(
            __floats2bfloat162_rn(acc_g[mt][nt][2], acc_g[mt][nt][3]));
        const float2 u23 = __bfloat1622float2(
            __floats2bfloat162_rn(acc_u[mt][nt][2], acc_u[mt][nt][3]));
        *reinterpret_cast<__nv_bfloat162*>(
            out + static_cast<size_t>(r + 8) * n + c) =
            __floats2bfloat162_rn(u23.x * g23.x / (1.0f + expf(-g23.x)),
                                  u23.y * g23.y / (1.0f + expf(-g23.y)));
      }
    }
  }
}

// ---- SM90 Vectorized BF16 GEMV / Multi-Warp Coop / QKV / SwiGLU / LM-Head --

// Fast m==1 1-warp streaming BF16 dot product using bitwise BF16->F32 + dual
// FMA accumulators to break dependency chains on Hopper SM90.
__device__ __forceinline__ float gemv_warp_dot_bf16_m1_slice(
    const Bf16* __restrict__ wr, const Bf16* __restrict__ x, int k_start,
    int k_end, int k_stride, int lane) {
  float a0 = 0.0f, a1 = 0.0f;
  int i = k_start + lane * 8;
  const int group_end = k_end - (3 * k_stride + 8);
  for (; i <= group_end; i += 4 * k_stride) {
    uint4 wv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) wv[u] = ld_cs_u4(wr + i + u * k_stride);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 xv = ld_ro_u4(x + i + u * k_stride);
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
  const int pair_end = k_end - (k_stride + 8);
  for (; i <= pair_end; i += 2 * k_stride) {
    const uint4 wv0 = ld_cs_u4(wr + i);
    const uint4 wv1 = ld_cs_u4(wr + i + k_stride);
    const uint4 xv0 = ld_ro_u4(x + i);
    const uint4 xv1 = ld_ro_u4(x + i + k_stride);
    const uint32_t* wu0 = reinterpret_cast<const uint32_t*>(&wv0);
    const uint32_t* xu0 = reinterpret_cast<const uint32_t*>(&xv0);
    const uint32_t* wu1 = reinterpret_cast<const uint32_t*>(&wv1);
    const uint32_t* xu1 = reinterpret_cast<const uint32_t*>(&xv1);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fw0 = bf16x2_to_f32x2_fast(wu0[e]);
      const float2 fx0 = bf16x2_to_f32x2_fast(xu0[e]);
      const float2 fw1 = bf16x2_to_f32x2_fast(wu1[e]);
      const float2 fx1 = bf16x2_to_f32x2_fast(xu1[e]);
      a0 = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, a0));
      a1 = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, a1));
    }
  }
  for (; i + 8 <= k_end; i += k_stride) {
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
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  return acc;
}

// Fast 1-warp/row BF16 GEMV for m==1 using bitwise BF16->F32 + dual FMA
// accumulators + high occupancy launch bounds (no __syncthreads()).
template <int kEpilogue>
__global__ void __launch_bounds__(128, 8) gemv_bf16_m1_fast_kernel(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    const Bf16* __restrict__ bias, Bf16* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  float val = gemv_warp_dot_bf16_m1_slice(w + static_cast<size_t>(row) * k, x,
                                          0, k, 256, lane);
  if (lane == 0) {
    if (bias) val += bf(__ldg(bias + row));
    if constexpr (kEpilogue == 1) {
      const float cur = bf(out[row]);
      const float prod = bf(__float2bfloat16(val));
      out[row] = __float2bfloat16(cur + prod);
    } else if constexpr (kEpilogue == 2) {
      const float prod = bf(__float2bfloat16(val));
      out[row] = __float2bfloat16(gelu_f32(prod));
    } else {
      out[row] = __float2bfloat16(val);
    }
  }
}

// Fast 1-warp/row fused 3-way Q/K/V BF16 GEMV for m==1 (no __syncthreads()).
__global__ void __launch_bounds__(128, 8) gemv_qkv_bf16_m1_fast_kernel(
    QkvGemvDesc desc, const Bf16* __restrict__ x, int k) {
  const int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const AsrMultiGemvRowLoc loc =
      asr_multi_gemv_locate_row(global_row, desc.n_out, 3);
  if (loc.proj < 0) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = desc.w[loc.proj] + static_cast<size_t>(loc.local_row) * k;
  float val = gemv_warp_dot_bf16_m1_slice(wr, x, 0, k, 256, lane);
  if (lane == 0) {
    const Bf16* bptr = desc.bias[loc.proj];
    if (bptr) val += bf(__ldg(bptr + loc.local_row));
    desc.out[loc.proj][loc.local_row] = __float2bfloat16(val);
  }
}

// ---- Hopper SM90 FP8 E4M3 Row-Wise W8A16 Single-Stream Decode Kernels -------

// Zero-loop 256-thread single-row RMSNorm (dim == 2048) emitting FP16 prescaled
// by 1/32 for FP8 __hfma2 (1 uint4/thread, zero register array).
__global__ void __launch_bounds__(256) rms_norm_2048_to_f16_scaled_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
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

// Single-row RMSNorm (m == 1) emitting FP16 prescaled by 1/32 for FP8 __hfma2.
__global__ void __launch_bounds__(256) rms_norm_to_f16_scaled_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
    Fp16* __restrict__ out_f16, int dim, float eps) {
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
    if (lane == 0) s_inv = rsqrtf(sum / static_cast<float>(dim) + eps) * kFp16PreScale;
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

// Hardware-accelerated 16-element FP8 E4M3 x FP16 SIMD dot product using 128-bit
// streaming weight loads (`uint4` = 16 FP8 weights), Hopper cvt.f16x2.e4m3x2,
// and __hfma2 (16 instructions per 16 bytes -> 100% HBM3-bandwidth-bound!).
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

// 1-warp 128-bit streaming FP8 E4M3 x FP16-scaled row dot product (k % 16 == 0).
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
    dot16_fp8_f16_u4(w0, ld_ro_u4(xv + 2 * i), ld_ro_u4(xv + 2 * i + 1), h0, h1);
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

// 2-row-per-warp 128-bit streaming FP8 E4M3 x FP16-scaled dot product:
// loads x_f16 ONCE and shares across 2 output rows, doubling LSU weight issue
// throughput on Hopper SM90 while keeping 4 uint4 weight loads in flight!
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

// Offline GPU quantizer: BF16 [n_out, k] -> row-wise FP8 E4M3 [n_out, k] +
// FP32 row scales [n_out] (1 warp/row, 4 warps/CTA).
__global__ void __launch_bounds__(128) quantize_bf16_to_fp8_rowwise_k(
    const Bf16* __restrict__ w, uint8_t* __restrict__ w_fp8,
    float* __restrict__ row_scales, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;
  const int vecs = k >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(wr);

  float amax = 0.0f;
  for (int i = lane; i < vecs; i += 32) {
    const uint4 v = __ldg(wv + i);
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = amax > 0.0f ? (amax / 448.0f) : 1.0f;
  const float inv_scale = amax > 0.0f ? (448.0f / amax) : 0.0f;
  if (lane == 0) row_scales[row] = scale;

  uint2* dst = reinterpret_cast<uint2*>(w_fp8 + static_cast<size_t>(row) * k);
  for (int i = lane; i < vecs; i += 32) {
    const uint4 v = __ldg(wv + i);
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    __nv_fp8_e4m3 packed[8];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      packed[2 * e + 0] = __nv_fp8_e4m3(f.x * inv_scale);
      packed[2 * e + 1] = __nv_fp8_e4m3(f.y * inv_scale);
    }
    dst[i] = *reinterpret_cast<const uint2*>(packed);
  }
}

// 2-row-per-warp fused 3-way Q/K/V FP8 E4M3 x FP16-scaled GEMV (m == 1).
__global__ void __launch_bounds__(128, 8) gemv_fp8_qkv_m1_kernel(
    QkvFp8Desc desc, const Fp16* __restrict__ x_f16, int k) {
  const int pair_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int g0 = pair_idx * 2;
  const int g1 = g0 + 1;
  const AsrMultiGemvRowLoc loc0 = asr_multi_gemv_locate_row(g0, desc.n_out, 3);
  if (loc0.proj < 0) return;
  const AsrMultiGemvRowLoc loc1 = asr_multi_gemv_locate_row(g1, desc.n_out, 3);
  const bool has1 = (loc1.proj >= 0);

  const int lane = threadIdx.x & 31;
  const uint8_t* wr0 =
      desc.w[loc0.proj] + static_cast<size_t>(loc0.local_row) * k;
  const uint8_t* wr1 =
      has1 ? (desc.w[loc1.proj] + static_cast<size_t>(loc1.local_row) * k) : wr0;
  float d0 = 0.0f, d1 = 0.0f;
  gemv_warp_dot2_fp8_f16_m1(wr0, wr1, x_f16, k, lane, d0, d1);
  if (lane == 0) {
    desc.out[loc0.proj][loc0.local_row] = __float2bfloat16(
        d0 * (__ldg(desc.scales[loc0.proj] + loc0.local_row) * kFp16PostScale));
    if (has1) {
      desc.out[loc1.proj][loc1.local_row] = __float2bfloat16(
          d1 * (__ldg(desc.scales[loc1.proj] + loc1.local_row) * kFp16PostScale));
    }
  }
}

// 1-row-per-warp fused FP8 E4M3 x FP16-scaled GEMV + exact BF16 residual add
// (maximizes CTA count on narrow-N projections: o_proj 2048, down_proj 2048).
__global__ void __launch_bounds__(128, 8) gemv_fp8_add_residual_m1_kernel(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ row_scales,
    const Fp16* __restrict__ x_f16, Bf16* __restrict__ y, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const float dot =
      gemv_warp_dot_fp8_f16_m1(w_fp8 + static_cast<size_t>(row) * k, x_f16, k,
                               lane);
  if (lane == 0) {
    const float prod =
        bf(__float2bfloat16(dot * (__ldg(row_scales + row) * kFp16PostScale)));
    y[row] = __float2bfloat16(bf(y[row]) + prod);
  }
}

// 1-row-per-warp fused dual-output SwiGLU FP8 E4M3 x FP16-scaled GEMV (m == 1):
// already shares each x_f16 load across gate + up (4 streaming uint4s in flight)
// while maintaining 1536 CTAs and minimal register pressure.
__global__ void __launch_bounds__(128, 8) gemv_fp8_swiglu_m1_kernel(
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
    const float g = bf(__float2bfloat16(ag * (__ldg(sg + row) * kFp16PostScale)));
    const float u = bf(__float2bfloat16(au * (__ldg(su + row) * kFp16PostScale)));
    const float act = u * g / (1.0f + expf(-g));
    out_f16[row] = __float2half_rn(act * kFp16PreScale);
  }
}

// 4-row-per-warp fused FP8 E4M3 x FP16-scaled LM-head GEMV + Stage-1 Block Argmax
// (16 rows/CTA, 67% weight loads on Hopper LSU, 4x fewer Stage-2 argmax pairs!).
__global__ void __launch_bounds__(128, 8) gemv_fp8_argmax_stage1_kernel(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ row_scales,
    const Fp16* __restrict__ x_f16, float* __restrict__ part_val,
    int* __restrict__ part_idx, int n_out, int k) {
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

// Fused SM90 LM-head BF16 GEMV + Stage-1 Block Argmax (8 warps = 8 rows/CTA).
// Avoids writing/reading the 608 KiB full-vocab logits buffer in HBM.
__global__ void __launch_bounds__(256, 4) gemv_bf16_argmax_stage1_kernel(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    float* __restrict__ part_val, int* __restrict__ part_idx, int n_out,
    int k) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + wid;

  float val = -INFINITY;
  if (row < n_out) {
    val = gemv_warp_dot_bf16_m1_slice(w + static_cast<size_t>(row) * k, x, 0,
                                      k, 256, lane);
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[wid] = val;
    si[wid] = row;
  }
  __syncthreads();

  if (threadIdx.x < 8) {
    float lv = sv[threadIdx.x];
    int li = si[threadIdx.x];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0x000000ffu, lv, off);
      const int oi = __shfl_down_sync(0x000000ffu, li, off);
      if (ov > lv || (ov == lv && oi < li)) {
        lv = ov;
        li = oi;
      }
    }
    if (threadIdx.x == 0) {
      part_val[blockIdx.x] = lv;
      part_idx[blockIdx.x] = li;
    }
  }
}

// Stage-2 hierarchical argmax over (part_val, part_idx) pairs.
__global__ void __launch_bounds__(1024) argmax_pairs_kernel(
    const float* __restrict__ part_val, const int* __restrict__ part_idx,
    int n, int* __restrict__ best_idx) {
  float local_val = -INFINITY;
  int local_idx = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = __ldg(part_val + i);
    const int idx = __ldg(part_idx + i);
    if (v > local_val || (v == local_val && idx < local_idx)) {
      local_val = v;
      local_idx = idx;
    }
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, local_val, off);
    const int oi = __shfl_down_sync(0xffffffffu, local_idx, off);
    if (ov > local_val || (ov == local_val && oi < local_idx)) {
      local_val = ov;
      local_idx = oi;
    }
  }
  __shared__ float wv[32];
  __shared__ int wi[32];
  if (lane == 0) {
    wv[wid] = local_val;
    wi[wid] = local_idx;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = (blockDim.x + 31) / 32;
    if (lane < nw) {
      local_val = wv[lane];
      local_idx = wi[lane];
    } else {
      local_val = -INFINITY;
      local_idx = 0;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, local_val, off);
      const int oi = __shfl_down_sync(0xffffffffu, local_idx, off);
      if (ov > local_val || (ov == local_val && oi < local_idx)) {
        local_val = ov;
        local_idx = oi;
      }
    }
    if (lane == 0) *best_idx = local_idx;
  }
}

// Fast m==1 dual-output SwiGLU BF16 GEMV using bitwise BF16->F32 + dual FMA
// accumulators + high occupancy launch bounds.
__global__ void __launch_bounds__(128, 8) gemv_swiglu_bf16_m1_fast_kernel(
    const Bf16* __restrict__ w_gate, const Bf16* __restrict__ w_up,
    const Bf16* __restrict__ x, Bf16* __restrict__ out, int n_out, int k) {
  constexpr int kStr = 256;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wgr = w_gate + static_cast<size_t>(row) * k;
  const Bf16* wur = w_up + static_cast<size_t>(row) * k;

  float ag0 = 0.0f, ag1 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f;
  int i = lane * 8;
  const int pair_end = k - (kStr + 8);
  for (; i <= pair_end; i += 2 * kStr) {
    const uint4 wg0 = ld_cs_u4(wgr + i);
    const uint4 wu0 = ld_cs_u4(wur + i);
    const uint4 wg1 = ld_cs_u4(wgr + i + kStr);
    const uint4 wu1 = ld_cs_u4(wur + i + kStr);
    const uint4 x0 = ld_ro_u4(x + i);
    const uint4 x1 = ld_ro_u4(x + i + kStr);

    const uint32_t* wgu0 = reinterpret_cast<const uint32_t*>(&wg0);
    const uint32_t* wuu0 = reinterpret_cast<const uint32_t*>(&wu0);
    const uint32_t* xu0 = reinterpret_cast<const uint32_t*>(&x0);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fg = bf16x2_to_f32x2_fast(wgu0[e]);
      const float2 fu = bf16x2_to_f32x2_fast(wuu0[e]);
      const float2 fx = bf16x2_to_f32x2_fast(xu0[e]);
      ag0 = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, ag0));
      au0 = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, au0));
    }

    const uint32_t* wgu1 = reinterpret_cast<const uint32_t*>(&wg1);
    const uint32_t* wuu1 = reinterpret_cast<const uint32_t*>(&wu1);
    const uint32_t* xu1 = reinterpret_cast<const uint32_t*>(&x1);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fg = bf16x2_to_f32x2_fast(wgu1[e]);
      const float2 fu = bf16x2_to_f32x2_fast(wuu1[e]);
      const float2 fx = bf16x2_to_f32x2_fast(xu1[e]);
      ag1 = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, ag1));
      au1 = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, au1));
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 wg = ld_cs_u4(wgr + i);
    const uint4 wu = ld_cs_u4(wur + i);
    const uint4 xv = ld_ro_u4(x + i);
    const uint32_t* wgu = reinterpret_cast<const uint32_t*>(&wg);
    const uint32_t* wuu = reinterpret_cast<const uint32_t*>(&wu);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fg = bf16x2_to_f32x2_fast(wgu[e]);
      const float2 fu = bf16x2_to_f32x2_fast(wuu[e]);
      const float2 fx = bf16x2_to_f32x2_fast(xu[e]);
      ag0 = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, ag0));
      au0 = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, au0));
    }
  }
  float ag = ag0 + ag1;
  float au = au0 + au1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, off);
    au += __shfl_down_sync(0xffffffffu, au, off);
  }
  if (lane == 0) {
    const float g = bf(__float2bfloat16(ag));
    const float u = bf(__float2bfloat16(au));
    out[row] = __float2bfloat16(u * g / (1.0f + expf(-g)));
  }
}

template <int kM, int kUnroll>
__device__ __forceinline__ void gemv_warp_dot_bf16(const Bf16* __restrict__ wr,
                                                   const Bf16* __restrict__ x,
                                                   int k, int lane,
                                                   float (&acc)[kM]) {
  constexpr int kStr = 32 * 8;
  #pragma unroll
  for (int b = 0; b < kM; ++b) acc[b] = 0.0f;

  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 wv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) wv[u] = ld_cs_u4(wr + i + u * kStr);
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      uint4 xv[kM];
      #pragma unroll
      for (int b = 0; b < kM; ++b)
        xv[b] = ld_ro_u4(x + static_cast<size_t>(b) * k + i + u * kStr);
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
      float fw[8];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fv = __bfloat1622float2(vb[e]);
        fw[2 * e] = fv.x;
        fw[2 * e + 1] = fv.y;
      }
      #pragma unroll
      for (int b = 0; b < kM; ++b) {
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&xv[b]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 fu = __bfloat1622float2(ub[e]);
          acc[b] += fw[2 * e] * fu.x + fw[2 * e + 1] * fu.y;
        }
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 v = ld_cs_u4(wr + i);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const uint4 xu = ld_ro_u4(x + static_cast<size_t>(b) * k + i);
      const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&xu);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fv = __bfloat1622float2(vb[e]);
        const float2 fu = __bfloat1622float2(ub[e]);
        acc[b] += fv.x * fu.x + fv.y * fu.y;
      }
    }
  }
  for (; i < k; ++i) {
    const float wf = bf(wr[i]);
    #pragma unroll
    for (int b = 0; b < kM; ++b)
      acc[b] += wf * bf(x[static_cast<size_t>(b) * k + i]);
  }
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
  }
}

// kEpilogue: 0 = store, 1 = add_residual (exact BF16), 2 = gelu (exact BF16)
template <int kM, int kUnroll, typename OutT, int kEpilogue>
__global__ void __launch_bounds__(128) gemv_bf16_vec_kernel(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    const Bf16* __restrict__ bias, OutT* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int m0 = blockIdx.y * kM;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;
  const Bf16* xb = x + static_cast<size_t>(m0) * k;

  float acc[kM];
  gemv_warp_dot_bf16<kM, kUnroll>(wr, xb, k, lane, acc);

  if (lane == 0) {
    const float bv = bias ? bf(__ldg(bias + row)) : 0.0f;
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const size_t o = static_cast<size_t>(m0 + b) * n_out + row;
      const float val = acc[b] + bv;
      if constexpr (sizeof(OutT) == 4) {
        out[o] = val;
      } else if constexpr (kEpilogue == 1) {
        const float cur = bf(out[o]);
        const float prod = bf(__float2bfloat16(val));
        out[o] = __float2bfloat16(cur + prod);
      } else if constexpr (kEpilogue == 2) {
        const float prod = bf(__float2bfloat16(val));
        out[o] = __float2bfloat16(gelu_f32(prod));
      } else {
        out[o] = __float2bfloat16(val);
      }
    }
  }
}

// Fused 3-way Q/K/V BF16 projection sharing input x (optional per-proj bias).
template <int kM, int kUnroll>
__global__ void __launch_bounds__(128) gemv_qkv_bf16_kernel(
    QkvGemvDesc desc, const Bf16* __restrict__ x, int k) {
  const int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const AsrMultiGemvRowLoc loc =
      asr_multi_gemv_locate_row(global_row, desc.n_out, 3);
  if (loc.proj < 0) return;

  const int m0 = blockIdx.y * kM;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = desc.w[loc.proj] + static_cast<size_t>(loc.local_row) * k;
  const Bf16* xb = x + static_cast<size_t>(m0) * k;
  Bf16* out_base = desc.out[loc.proj];
  const int out_stride = desc.n_out[loc.proj];

  float acc[kM];
  gemv_warp_dot_bf16<kM, kUnroll>(wr, xb, k, lane, acc);

  if (lane == 0) {
    const Bf16* bptr = desc.bias[loc.proj];
    const float bv = bptr ? bf(__ldg(bptr + loc.local_row)) : 0.0f;
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      out_base[static_cast<size_t>(m0 + b) * out_stride + loc.local_row] =
          __float2bfloat16(acc[b] + bv);
    }
  }
}

// Fused dual-output SwiGLU BF16 GEMV: computes gate_proj and up_proj sharing x,
// then applies exact BF16-rounded silu(gate) * up.
template <int kM, int kUnroll>
__global__ void __launch_bounds__(128) gemv_swiglu_bf16_kernel(
    const Bf16* __restrict__ w_gate, const Bf16* __restrict__ w_up,
    const Bf16* __restrict__ x, Bf16* __restrict__ out, int n_out, int k) {
  constexpr int kStr = 32 * 8;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int m0 = blockIdx.y * kM;
  const int lane = threadIdx.x & 31;
  const Bf16* wgr = w_gate + static_cast<size_t>(row) * k;
  const Bf16* wur = w_up + static_cast<size_t>(row) * k;
  const Bf16* xb = x + static_cast<size_t>(m0) * k;

  float acc_g[kM];
  float acc_u[kM];
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 wgv[kUnroll];
    uint4 wuv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      wgv[u] = ld_cs_u4(wgr + i + u * kStr);
      wuv[u] = ld_cs_u4(wur + i + u * kStr);
    }
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      uint4 xv[kM];
      #pragma unroll
      for (int b = 0; b < kM; ++b)
        xv[b] = ld_ro_u4(xb + static_cast<size_t>(b) * k + i + u * kStr);
      const __nv_bfloat162* vgb =
          reinterpret_cast<const __nv_bfloat162*>(&wgv[u]);
      const __nv_bfloat162* vub =
          reinterpret_cast<const __nv_bfloat162*>(&wuv[u]);
      float fg[8], fu_w[8];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f2g = __bfloat1622float2(vgb[e]);
        const float2 f2u = __bfloat1622float2(vub[e]);
        fg[2 * e] = f2g.x;
        fg[2 * e + 1] = f2g.y;
        fu_w[2 * e] = f2u.x;
        fu_w[2 * e + 1] = f2u.y;
      }
      #pragma unroll
      for (int b = 0; b < kM; ++b) {
        const __nv_bfloat162* xbb =
            reinterpret_cast<const __nv_bfloat162*>(&xv[b]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 fx = __bfloat1622float2(xbb[e]);
          acc_g[b] += fg[2 * e] * fx.x + fg[2 * e + 1] * fx.y;
          acc_u[b] += fu_w[2 * e] * fx.x + fu_w[2 * e + 1] * fx.y;
        }
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 wg = ld_cs_u4(wgr + i);
    const uint4 wu = ld_cs_u4(wur + i);
    const __nv_bfloat162* vgb = reinterpret_cast<const __nv_bfloat162*>(&wg);
    const __nv_bfloat162* vub = reinterpret_cast<const __nv_bfloat162*>(&wu);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const uint4 xu = ld_ro_u4(xb + static_cast<size_t>(b) * k + i);
      const __nv_bfloat162* xbb = reinterpret_cast<const __nv_bfloat162*>(&xu);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f2g = __bfloat1622float2(vgb[e]);
        const float2 f2u = __bfloat1622float2(vub[e]);
        const float2 fx = __bfloat1622float2(xbb[e]);
        acc_g[b] += f2g.x * fx.x + f2g.y * fx.y;
        acc_u[b] += f2u.x * fx.x + f2u.y * fx.y;
      }
    }
  }
  for (; i < k; ++i) {
    const float wgf = bf(wgr[i]);
    const float wuf = bf(wur[i]);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const float xf = bf(xb[static_cast<size_t>(b) * k + i]);
      acc_g[b] += wgf * xf;
      acc_u[b] += wuf * xf;
    }
  }
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc_g[b] += __shfl_down_sync(0xffffffffu, acc_g[b], off);
      acc_u[b] += __shfl_down_sync(0xffffffffu, acc_u[b], off);
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const float g = bf(__float2bfloat16(acc_g[b]));
      const float u = bf(__float2bfloat16(acc_u[b]));
      out[static_cast<size_t>(m0 + b) * n_out + row] =
          __float2bfloat16(u * g / (1.0f + expf(-g)));
    }
  }
}

// Scalar fallbacks for unaligned inputs.
__global__ void gemv_scalar_f32_kernel(const Bf16* w, const Bf16* x, float* out,
                                       int n_out, int k) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= n_out) return;
  const Bf16* wr = w + static_cast<size_t>(row) * k;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) acc += bf(wr[i]) * bf(x[i]);
  const float total = block_reduce_sum(acc, scratch);
  if (threadIdx.x == 0) out[row] = total;
}

template <int kEpilogue>
__global__ void gemm_scalar_bf16_kernel(Bf16* y, const Bf16* x, const Bf16* w,
                                        const Bf16* bias, int n_tokens, int k,
                                        int m_out) {
  __shared__ float scratch[32];
  const int col = blockIdx.x;
  const int row = blockIdx.y;
  if (col >= m_out || row >= n_tokens) return;
  const Bf16* wr = w + static_cast<size_t>(col) * k;
  const Bf16* xr = x + static_cast<size_t>(row) * k;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x)
    acc += bf(wr[i]) * bf(xr[i]);
  acc = block_reduce_sum(acc, scratch);
  if (threadIdx.x == 0) {
    if (bias) acc += bf(bias[col]);
    const size_t o = static_cast<size_t>(row) * m_out + col;
    if constexpr (kEpilogue == 1) {
      y[o] = __float2bfloat16(bf(y[o]) + bf(__float2bfloat16(acc)));
    } else if constexpr (kEpilogue == 2) {
      y[o] = __float2bfloat16(gelu_f32(bf(__float2bfloat16(acc))));
    } else {
      y[o] = __float2bfloat16(acc);
    }
  }
}

__global__ void gemv_swiglu_scalar_kernel(const Bf16* w_gate, const Bf16* w_up,
                                          const Bf16* x, Bf16* out, int m,
                                          int n_out, int k) {
  __shared__ float scratch_g[32];
  __shared__ float scratch_u[32];
  const int col = blockIdx.x;
  const int row = blockIdx.y;
  if (col >= n_out || row >= m) return;
  const Bf16* wgr = w_gate + static_cast<size_t>(col) * k;
  const Bf16* wur = w_up + static_cast<size_t>(col) * k;
  const Bf16* xr = x + static_cast<size_t>(row) * k;
  float ag = 0.0f, au = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const float xv = bf(xr[i]);
    ag += bf(wgr[i]) * xv;
    au += bf(wur[i]) * xv;
  }
  const float g_tot = block_reduce_sum(ag, scratch_g);
  const float u_tot = block_reduce_sum(au, scratch_u);
  if (threadIdx.x == 0) {
    const float g = bf(__float2bfloat16(g_tot));
    const float u = bf(__float2bfloat16(u_tot));
    out[static_cast<size_t>(row) * n_out + col] =
        __float2bfloat16(u * g / (1.0f + expf(-g)));
  }
}

// ---- Audio Frontend / Permute / Sinusoidal ----------------------------------

constexpr int kConvTokensPerChunk = 13;
constexpr int kConvPosPerToken = 16;

__global__ void conv_permute_kernel(const Bf16* __restrict__ in,
                                    Bf16* __restrict__ out, int row,
                                    int total) {
  // out [c,13,down*16], in [c,down,16,13].
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int flat = idx % row;
  const int t = (idx / row) % kConvTokensPerChunk;
  const int c = idx / (kConvTokensPerChunk * row);
  const int down = row / kConvPosPerToken;
  const int ch = flat / kConvPosPerToken, fr = flat % kConvPosPerToken;
  const size_t src =
      ((static_cast<size_t>(c) * down + ch) * kConvPosPerToken + fr) *
          kConvTokensPerChunk +
      t;
  out[idx] = __ldg(in + src);
}

__global__ void conv_permute_nhwc_kernel(const Bf16* __restrict__ in_nhwc,
                                         Bf16* __restrict__ out, int row,
                                         int total) {
  // out [c, 13, down*16], in_nhwc [c, 16, 13, down].
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int flat = idx % row;
  const int t = (idx / row) % kConvTokensPerChunk;
  const int c = idx / (kConvTokensPerChunk * row);
  const int down = row / kConvPosPerToken;
  const int ch = flat / kConvPosPerToken, fr = flat % kConvPosPerToken;
  const size_t src =
      ((static_cast<size_t>(c) * kConvPosPerToken + fr) * kConvTokensPerChunk +
       t) *
          down +
      ch;
  out[idx] = __ldg(in_nhwc + src);
}

__global__ void mel_chunks_kernel(const float* __restrict__ mel,
                                  Bf16* __restrict__ out, int chunks,
                                  int valid_frames) {
  // out [chunks, 1, 128, 100], mel [128, 3000].
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = chunks * 128 * 100;
  if (idx >= total) return;
  const int t = idx % 100;
  const int m = (idx / 100) % 128;
  const int c = idx / (128 * 100);
  const int frame = c * 100 + t;
  out[idx] = frame < valid_frames
                 ? __float2bfloat16(__ldg(mel + static_cast<size_t>(m) * 3000 + frame))
                 : __float2bfloat16(0.0f);
}

__global__ void sinusoidal_kernel(Bf16* __restrict__ hidden,
                                  const float* __restrict__ pe, int rows,
                                  int dim) {
  const int c = blockIdx.z, r = blockIdx.y;
  Bf16* hrow = hidden + (static_cast<size_t>(c) * rows + r) * dim;
  const float* prow = pe + static_cast<size_t>(r) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    hrow[i] = __float2bfloat16(bf(hrow[i]) + __ldg(prow + i));
}

// ---- Dispatch Helpers -------------------------------------------------------

template <int kM, typename OutT, int kEpilogue>
void launch_bf16_gemv_exact(const Bf16* w, const Bf16* x, const Bf16* bias,
                            OutT* out, int n_groups, int n_out, int k,
                            cudaStream_t st) {
  dim3 grid((n_out + 3) / 4, n_groups);
  if constexpr (asr_gemv_unroll_for(kM) == 4) {
    gemv_bf16_vec_kernel<kM, 4, OutT, kEpilogue>
        <<<grid, 128, 0, st>>>(w, x, bias, out, n_out, k);
  } else {
    gemv_bf16_vec_kernel<kM, 1, OutT, kEpilogue>
        <<<grid, 128, 0, st>>>(w, x, bias, out, n_out, k);
  }
}

template <typename OutT, int kEpilogue>
void launch_bf16_gemv_tail(const Bf16* w, const Bf16* x, const Bf16* bias,
                           OutT* out, int rem, int n_out, int k,
                           cudaStream_t st) {
  switch (rem) {
    case 1: launch_bf16_gemv_exact<1, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 2: launch_bf16_gemv_exact<2, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 3: launch_bf16_gemv_exact<3, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 4: launch_bf16_gemv_exact<4, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 5: launch_bf16_gemv_exact<5, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 6: launch_bf16_gemv_exact<6, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    case 7: launch_bf16_gemv_exact<7, OutT, kEpilogue>(w, x, bias, out, 1, n_out, k, st); break;
    default: break;
  }
}

void configure_mma_smem(const void* fn) {
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(kMmaSmemBytes));
}

template <int kEpilogue>
void gemm_bf16_dispatch(Bf16* y, const Bf16* x, const Bf16* w, const Bf16* bias,
                        int m, int k, int n, cudaStream_t st) {
  if (m <= 0 || k <= 0 || n <= 0) return;
  if (asr_use_mma_32x64(m, n, k) && aligned16(x) && aligned16(w) && aligned4(y)) {
    dim3 grid((n + kMmaBN - 1) / kMmaBN, (m + 31) / 32);
    gemm_mma_32x64_kernel<kEpilogue><<<grid, kMmaThreads, 0, st>>>(
        y, x, w, bias, m, k, n);
    return;
  }
  if (asr_use_mma_gemm(m, n, k) && aligned16(x) && aligned16(w) && aligned4(y)) {
    static bool configured = false;
    if (!configured) {
      configure_mma_smem(
          reinterpret_cast<const void*>(&gemm_mma_64x64_kernel<kEpilogue>));
      configured = true;
    }
    dim3 grid((n + kMmaBN - 1) / kMmaBN, (m + kMmaBM - 1) / kMmaBM);
    gemm_mma_64x64_kernel<kEpilogue><<<grid, kMmaThreads, kMmaSmemBytes, st>>>(
        y, x, w, bias, m, k, n);
    return;
  }
  if ((k & 7) == 0 && aligned16(w) && aligned16(x)) {
    if (m == 1) {
      gemv_bf16_m1_fast_kernel<kEpilogue>
          <<<(n + 3) / 4, 128, 0, st>>>(w, x, bias, y, n, k);
      return;
    }
    const int full = m / 8;
    const int rem = m % 8;
    if (full > 0) {
      launch_bf16_gemv_exact<8, Bf16, kEpilogue>(w, x, bias, y, full, n, k, st);
    }
    if (rem > 0) {
      const size_t off_rows = static_cast<size_t>(full) * 8;
      launch_bf16_gemv_tail<Bf16, kEpilogue>(
          w, x + off_rows * k, bias, y + off_rows * n, rem, n, k, st);
    }
    return;
  }
  dim3 grid(n, m);
  gemm_scalar_bf16_kernel<kEpilogue><<<grid, kBlock, 0, st>>>(y, x, w, bias, m, k, n);
}

template <int kM>
void launch_qkv_exact(const QkvGemvDesc& desc, const Bf16* x, int n_groups,
                      int total_n, int k, cudaStream_t st) {
  dim3 grid((total_n + 3) / 4, n_groups);
  if constexpr (asr_gemv_unroll_for(kM) == 4) {
    gemv_qkv_bf16_kernel<kM, 4><<<grid, 128, 0, st>>>(desc, x, k);
  } else {
    gemv_qkv_bf16_kernel<kM, 1><<<grid, 128, 0, st>>>(desc, x, k);
  }
}

void launch_qkv_tail(const QkvGemvDesc& desc, const Bf16* x, int rem,
                     int total_n, int k, cudaStream_t st) {
  switch (rem) {
    case 1: launch_qkv_exact<1>(desc, x, 1, total_n, k, st); break;
    case 2: launch_qkv_exact<2>(desc, x, 1, total_n, k, st); break;
    case 3: launch_qkv_exact<3>(desc, x, 1, total_n, k, st); break;
    case 4: launch_qkv_exact<4>(desc, x, 1, total_n, k, st); break;
    case 5: launch_qkv_exact<5>(desc, x, 1, total_n, k, st); break;
    case 6: launch_qkv_exact<6>(desc, x, 1, total_n, k, st); break;
    case 7: launch_qkv_exact<7>(desc, x, 1, total_n, k, st); break;
    default: break;
  }
}

template <int kM>
void launch_swiglu_exact(const Bf16* w_gate, const Bf16* w_up, const Bf16* x,
                         Bf16* out, int n_groups, int n_out, int k,
                         cudaStream_t st) {
  dim3 grid((n_out + 3) / 4, n_groups);
  if constexpr (asr_swiglu_unroll_for(kM) == 2) {
    gemv_swiglu_bf16_kernel<kM, 2>
        <<<grid, 128, 0, st>>>(w_gate, w_up, x, out, n_out, k);
  } else {
    gemv_swiglu_bf16_kernel<kM, 1>
        <<<grid, 128, 0, st>>>(w_gate, w_up, x, out, n_out, k);
  }
}

void launch_swiglu_tail(const Bf16* w_gate, const Bf16* w_up, const Bf16* x,
                        Bf16* out, int rem, int n_out, int k, cudaStream_t st) {
  switch (rem) {
    case 1: launch_swiglu_exact<1>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 2: launch_swiglu_exact<2>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 3: launch_swiglu_exact<3>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 4: launch_swiglu_exact<4>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 5: launch_swiglu_exact<5>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 6: launch_swiglu_exact<6>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    case 7: launch_swiglu_exact<7>(w_gate, w_up, x, out, 1, n_out, k, st); break;
    default: break;
  }
}

}  // namespace

// ---- Public API -------------------------------------------------------------

void asr_set_hot_kernel_table(const AsrHotKernelTable* table) noexcept {
  g_asr_hot_table.store(table, std::memory_order_release);
}

const AsrHotKernelTable* asr_get_hot_kernel_table() noexcept {
  return g_asr_hot_table.load(std::memory_order_acquire);
}

void rms_norm(const Bf16* x, const Bf16* weight, Bf16* out, int rows, int dim,
              float eps, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  if ((dim & 7) == 0 && aligned16(x) && aligned16(weight) && aligned16(out)) {
    if (dim == 2048) {
      const AsrHotKernelTable* ht =
          g_asr_hot_table.load(std::memory_order_acquire);
      if (ht != nullptr && ht->rms_norm_2048_bf16 != nullptr) {
        void* params[] = {const_cast<Bf16**>(&x), const_cast<Bf16**>(&weight),
                          &out, &eps};
        launch_hot_or_throw(ht->rms_norm_2048_bf16, "rms_norm_2048_bf16",
                            static_cast<uint32_t>(rows), 1, 256, stream,
                            params);
        return;
      }
      rms_norm_2048_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, out, eps);
    } else if (dim <= 256) {
      rms_norm_warp_vec_bf16_kernel<<<rows, 32, 0, stream>>>(x, weight, out,
                                                             dim, eps);
    } else {
      rms_norm_vec_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, out, dim,
                                                         eps);
    }
    return;
  }
  rms_norm_scalar_kernel<<<rows, kBlock, 0, stream>>>(x, weight, out, dim, eps);
}

void layer_norm(const Bf16* x, const Bf16* weight, const Bf16* bias, Bf16* out,
                int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  if ((dim & 7) == 0 && aligned16(x) && aligned16(weight) && aligned16(bias) &&
      aligned16(out)) {
    layer_norm_vec_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, bias, out,
                                                         dim, eps);
    return;
  }
  layer_norm_scalar_kernel<<<rows, kBlock, 0, stream>>>(x, weight, bias, out,
                                                        dim, eps);
}

void add_bias(Bf16* y, const Bf16* bias, int rows, int dim, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  bias_kernel<<<rows, kBlock, 0, stream>>>(y, bias, dim);
}

void add_residual(Bf16* y, const Bf16* residual, int n, cudaStream_t stream) {
  if (n <= 0) return;
  if ((n & 7) == 0 && aligned16(y) && aligned16(residual)) {
    const int vecs = n >> 3;
    residual_vec_bf16_kernel<<<(vecs + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        y, residual, vecs);
    return;
  }
  residual_scalar_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      y, residual, n);
}

void gelu_inplace(Bf16* x, int n, cudaStream_t stream) {
  if (n <= 0) return;
  if ((n & 7) == 0 && aligned16(x)) {
    const int vecs = n >> 3;
    gelu_vec_bf16_kernel<<<(vecs + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        x, vecs);
    return;
  }
  gelu_scalar_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(x, n);
}

void silu_mul(Bf16* out, const Bf16* gate, const Bf16* up, int n,
              cudaStream_t stream) {
  if (n <= 0) return;
  if ((n & 7) == 0 && aligned16(out) && aligned16(gate) && aligned16(up)) {
    const int vecs = n >> 3;
    silu_mul_vec_bf16_kernel<<<(vecs + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        out, gate, up, vecs);
    return;
  }
  silu_mul_scalar_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      out, gate, up, n);
}

void f32_to_bf16(const float* src, Bf16* dst, int n, cudaStream_t stream) {
  if (n <= 0) return;
  f32_to_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(src, dst,
                                                                       n);
}

void bf16_to_f32(const Bf16* src, float* dst, int n, cudaStream_t stream) {
  if (n <= 0) return;
  bf16_to_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(src, dst,
                                                                       n);
}

void index_embeddings(const Bf16* table, const int* ids, Bf16* out, int m,
                      int dim, cudaStream_t stream) {
  if (m <= 0 || dim <= 0) return;
  dim3 grid(1, m);
  if ((dim & 7) == 0 && aligned16(table) && aligned16(out)) {
    embed_vec_kernel<<<grid, kBlock, 0, stream>>>(table, ids, out, m, dim);
    return;
  }
  embed_scalar_kernel<<<grid, kBlock, 0, stream>>>(table, ids, out, m, dim);
}

void replace_rows(Bf16* dst, const Bf16* src, int start, int n, int dim,
                  cudaStream_t stream) {
  if (n <= 0 || dim <= 0) return;
  dim3 grid(1, n);
  if ((dim & 7) == 0 && aligned16(dst) && aligned16(src)) {
    replace_rows_vec_kernel<<<grid, kBlock, 0, stream>>>(dst, src, start, n,
                                                         dim);
    return;
  }
  replace_rows_scalar_kernel<<<grid, kBlock, 0, stream>>>(dst, src, start, n,
                                                          dim);
}

void rope_half(Bf16* x, const int* positions, const float* inv_freq, int n,
               int num_heads, int head_dim, cudaStream_t stream) {
  if (n <= 0) return;
  dim3 grid(1, n);
  dim3 block(64, 4);
  rope_kernel<<<grid, block, 0, stream>>>(x, positions, inv_freq, n, num_heads,
                                          head_dim);
}

void qk_norm_rope_kv_append_bf16(Bf16* q, const Bf16* k_src, const Bf16* v_src,
                                 const Bf16* q_norm_w, const Bf16* k_norm_w,
                                 const float* inv_freq, Bf16* k_cache,
                                 Bf16* v_cache, int m, int n_q_heads,
                                 int n_kv_heads, int head_dim, int pos_base,
                                 int history_base, float eps,
                                 cudaStream_t stream) {
  if (m <= 0) return;
  if (head_dim != 128)
    throw std::runtime_error(
        "qk_norm_rope_kv_append_bf16 expects head_dim==128");
  const bool copy_v = (v_src != nullptr && v_cache != nullptr);
  if (copy_v) {
    dim3 grid(n_q_heads + 2 * n_kv_heads, m);
    qk_norm_rope_kv_append_128_kernel<false, true><<<grid, 32, 0, stream>>>(
        q, k_src, v_src, q_norm_w, k_norm_w, inv_freq, k_cache, v_cache,
        n_q_heads, n_kv_heads, pos_base, history_base, nullptr, eps);
  } else {
    dim3 grid(n_q_heads + n_kv_heads, m);
    qk_norm_rope_kv_append_128_kernel<false, false><<<grid, 32, 0, stream>>>(
        q, k_src, nullptr, q_norm_w, k_norm_w, inv_freq, k_cache, nullptr,
        n_q_heads, n_kv_heads, pos_base, history_base, nullptr, eps);
  }
}

void qk_norm_rope_kv_append_devpos_bf16(Bf16* q, const Bf16* k_src,
                                        const Bf16* v_src, const Bf16* q_norm_w,
                                        const Bf16* k_norm_w,
                                        const float* inv_freq, Bf16* k_cache,
                                        Bf16* v_cache, int n_q_heads,
                                        int n_kv_heads, int head_dim,
                                        const int* d_pos_ptr, float eps,
                                        cudaStream_t stream) {
  if (head_dim != 128)
    throw std::runtime_error(
        "qk_norm_rope_kv_append_devpos_bf16 expects head_dim==128");
  dim3 grid(n_q_heads + 2 * n_kv_heads, 1);
  qk_norm_rope_kv_append_128_kernel<true, true><<<grid, 32, 0, stream>>>(
      q, k_src, v_src, q_norm_w, k_norm_w, inv_freq, k_cache, v_cache,
      n_q_heads, n_kv_heads, 0, 0, d_pos_ptr, eps);
}

void conv3x3s2_gelu(const Bf16* in, const Bf16* weight, const Bf16* bias,
                    Bf16* out, int b, int ci, int co, int h, int w,
                    cudaStream_t stream) {
  if (b <= 0 || ci <= 0 || co <= 0 || h <= 0 || w <= 0) return;
  const int oh = (h + 1) / 2, ow = (w + 1) / 2;  // padding 1, stride 2
  if (asr_use_mma_conv(ci, co)) {
    const int total_m = b * oh * ow;
    dim3 grid((co + 63) / 64, (total_m + 63) / 64);
    conv3x3s2_gelu_mma_kernel<<<grid, 128, 0, stream>>>(
        in, weight, bias, out, b, ci, co, h, w, oh, ow);
    return;
  }
  const int total = b * co * oh * ow;
  conv3x3s2_direct_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      in, weight, bias, out, b, ci, co, h, w, oh, ow);
}

void transpose_conv3x3_weight_toic(const Bf16* w_oihw, Bf16* w_toic, int co,
                                   int ci, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(9) * co * ci;
  if (total == 0) return;
  const int blocks = static_cast<int>((total + kBlock - 1) / kBlock);
  transpose_conv3x3_weight_toic_kernel<<<blocks, kBlock, 0, stream>>>(
      w_oihw, w_toic, co, ci);
}

void conv3x3s2_gelu_nhwc_first(const Bf16* in_nchw, const Bf16* weight,
                               const Bf16* bias, Bf16* out_nhwc, int b, int co,
                               int h, int w, cudaStream_t stream) {
  if (b <= 0 || co <= 0 || h <= 0 || w <= 0) return;
  const int oh = (h + 1) / 2, ow = (w + 1) / 2;
  dim3 block(64, 2);
  dim3 grid((co + 63) / 64, (ow + 15) / 16, b * oh);
  conv3x3s2_gelu_nhwc_first_kernel<<<grid, block, 0, stream>>>(
      in_nchw, weight, bias, out_nhwc, b, co, h, w, oh, ow);
}

void conv3x3s2_gelu_nhwc_mma(const Bf16* in_nhwc, const Bf16* weight_toic,
                             const Bf16* bias, Bf16* out_nhwc, int b, int ci,
                             int co, int h, int w, cudaStream_t stream) {
  if (b <= 0 || ci <= 0 || co <= 0 || h <= 0 || w <= 0) return;
  const int oh = (h + 1) / 2, ow = (w + 1) / 2;
  static bool configured = false;
  if (!configured) {
    configure_mma_smem(
        reinterpret_cast<const void*>(&conv3x3s2_gelu_nhwc_mma_kernel));
    configured = true;
  }
  const int total_m = b * oh * ow;
  dim3 grid((co + 63) / 64, (total_m + 63) / 64);
  conv3x3s2_gelu_nhwc_mma_kernel<<<grid, 128, kMmaSmemBytes, stream>>>(
      in_nhwc, weight_toic, bias, out_nhwc, b, ci, co, h, w, oh, ow);
}

void conv_permute(const Bf16* in, Bf16* out, int chunks, int down,
                  cudaStream_t stream) {
  const int row = down * kConvPosPerToken;
  const int total = chunks * kConvTokensPerChunk * row;
  if (total <= 0) return;
  conv_permute_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      in, out, row, total);
}

void conv_permute_nhwc(const Bf16* in_nhwc, Bf16* out, int chunks, int down,
                       cudaStream_t stream) {
  const int row = down * kConvPosPerToken;
  const int total = chunks * kConvTokensPerChunk * row;
  if (total <= 0) return;
  conv_permute_nhwc_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      in_nhwc, out, row, total);
}

void mel_to_chunks(const float* mel, Bf16* out, int chunks, int valid_frames,
                   cudaStream_t stream) {
  const int total = chunks * 128 * 100;
  if (total <= 0) return;
  mel_chunks_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      mel, out, chunks, valid_frames);
}

void add_sinusoidal(Bf16* hidden, const float* pe, int chunks, int rows,
                    int dim, cudaStream_t stream) {
  if (chunks <= 0 || rows <= 0 || dim <= 0) return;
  dim3 grid(1, rows, chunks);
  sinusoidal_kernel<<<grid, kBlock, 0, stream>>>(hidden, pe, rows, dim);
}

void gqa_attention(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                   int nq, int nkv, int n_q_heads, int n_kv_heads, int head_dim,
                   bool causal, int window_len, int q_offset,
                   cudaStream_t stream) {
  if (nq <= 0 || nkv <= 0) return;
  if (head_dim == 128 && aligned8(q) && aligned8(k) && aligned8(v) &&
      aligned8(out)) {
    if (n_q_heads == 2 * n_kv_heads) {
      dim3 grid(n_kv_heads, nq);
      if (nkv <= 32) {
        gqa_attention_prefill_gqa2_128_kernel<4><<<grid, 128, 0, stream>>>(
            q, k, v, out, nkv, n_q_heads, n_kv_heads, causal, window_len,
            q_offset);
      } else {
        gqa_attention_prefill_gqa2_128_kernel<8><<<grid, 256, 0, stream>>>(
            q, k, v, out, nkv, n_q_heads, n_kv_heads, causal, window_len,
            q_offset);
      }
      return;
    }
    dim3 grid(n_q_heads, nq);
    if (nkv <= 32) {
      gqa_attention_128_bf16_kernel<4, false><<<grid, 128, 0, stream>>>(
          q, k, v, out, nkv, n_q_heads, n_kv_heads, causal, window_len,
          q_offset, nullptr);
    } else {
      gqa_attention_128_bf16_kernel<8, false><<<grid, 256, 0, stream>>>(
          q, k, v, out, nkv, n_q_heads, n_kv_heads, causal, window_len,
          q_offset, nullptr);
    }
    return;
  }
  if (head_dim == 64 && aligned4(q) && aligned4(k) && aligned4(v) &&
      aligned4(out)) {
    if (!causal && window_len > 0 && (window_len & 1) == 0) {
      dim3 grid(n_q_heads, (nq + 1) / 2);
      gqa_attention_64_pair_bf16_kernel<<<grid, 128, 0, stream>>>(
          q, k, v, out, nq, nkv, n_q_heads, n_kv_heads, window_len);
      return;
    }
    dim3 grid(n_q_heads, nq);
    gqa_attention_64_bf16_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, out, nkv, n_q_heads, n_kv_heads, causal, window_len, q_offset);
    return;
  }
  dim3 grid(n_q_heads, nq);
  const size_t smem = (2 * head_dim + 32) * sizeof(float);
  gqa_fallback_kernel<<<grid, head_dim, smem, stream>>>(
      q, k, v, out, nq, nkv, n_q_heads, n_kv_heads, head_dim, causal,
      window_len, q_offset);
}

void gqa_attention_devpos_bf16(const Bf16* q, const Bf16* k, const Bf16* v,
                               Bf16* out, int n_q_heads, int n_kv_heads,
                               int head_dim, const int* d_pos_ptr,
                               cudaStream_t stream) {
  if (head_dim != 128)
    throw std::runtime_error(
        "gqa_attention_devpos_bf16 expects head_dim==128");
  dim3 grid(n_q_heads, 1);
  gqa_attention_128_bf16_kernel<8, true><<<grid, 256, 0, stream>>>(
      q, k, v, out, 0, n_q_heads, n_kv_heads, true, 0, 0, d_pos_ptr);
}

void gqa_attention_devpos_splitkv_bf16(const Bf16* q, const Bf16* k,
                                       const Bf16* v, Bf16* out,
                                       float* part_out, float* part_lse,
                                       int num_splits, int n_q_heads,
                                       int n_kv_heads, int head_dim,
                                       const int* d_pos_ptr,
                                       cudaStream_t stream) {
  if (head_dim != 128)
    throw std::runtime_error(
        "gqa_attention_devpos_splitkv_bf16 expects head_dim==128");
  if (num_splits <= 1 || part_out == nullptr || part_lse == nullptr) {
    gqa_attention_devpos_bf16(q, k, v, out, n_q_heads, n_kv_heads, head_dim,
                              d_pos_ptr, stream);
    return;
  }
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (n_q_heads == 2 * n_kv_heads) {
    if (ht != nullptr && ht->gqa_decode_splitkv_gqa2_128 != nullptr) {
      void* params[] = {const_cast<Bf16**>(&q),
                        const_cast<Bf16**>(&k),
                        const_cast<Bf16**>(&v),
                        &part_out,
                        &part_lse,
                        &num_splits,
                        &n_q_heads,
                        &n_kv_heads,
                        const_cast<int**>(&d_pos_ptr)};
      launch_hot_or_throw(ht->gqa_decode_splitkv_gqa2_128,
                          "gqa_decode_splitkv_gqa2_128",
                          static_cast<uint32_t>(n_kv_heads),
                          static_cast<uint32_t>(num_splits), 256, stream,
                          params);
    } else {
      dim3 grid(n_kv_heads, num_splits);
      gqa_decode_splitkv_gqa2_128_kernel<8><<<grid, 256, 0, stream>>>(
          q, k, v, part_out, part_lse, num_splits, n_q_heads, n_kv_heads,
          d_pos_ptr);
    }
  } else {
    if (ht != nullptr && ht->gqa_decode_splitkv_1head_128 != nullptr) {
      void* params[] = {const_cast<Bf16**>(&q),
                        const_cast<Bf16**>(&k),
                        const_cast<Bf16**>(&v),
                        &part_out,
                        &part_lse,
                        &num_splits,
                        &n_q_heads,
                        &n_kv_heads,
                        const_cast<int**>(&d_pos_ptr)};
      launch_hot_or_throw(ht->gqa_decode_splitkv_1head_128,
                          "gqa_decode_splitkv_1head_128",
                          static_cast<uint32_t>(n_q_heads),
                          static_cast<uint32_t>(num_splits), 256, stream,
                          params);
    } else {
      dim3 grid(n_q_heads, num_splits);
      gqa_decode_splitkv_1head_128_kernel<8><<<grid, 256, 0, stream>>>(
          q, k, v, part_out, part_lse, num_splits, n_q_heads, n_kv_heads,
          d_pos_ptr);
    }
  }
  if (ht != nullptr && ht->gqa_decode_splitkv_reduce_128 != nullptr) {
    void* rparams[] = {&part_out, &part_lse, &out, &num_splits};
    launch_hot_or_throw(ht->gqa_decode_splitkv_reduce_128,
                        "gqa_decode_splitkv_reduce_128",
                        static_cast<uint32_t>(n_q_heads), 1, 32, stream,
                        rparams);
  } else {
    gqa_decode_splitkv_reduce_128_kernel<<<n_q_heads, 32, 0, stream>>>(
        part_out, part_lse, out, num_splits);
  }
}

int argmax_f32(const float* logits, int n, int* scratch_idx,
               cudaStream_t stream) {
  argmax_f32_dev(logits, n, scratch_idx, stream);
  int idx = 0;
  cudaMemcpyAsync(&idx, scratch_idx, sizeof(int), cudaMemcpyDeviceToHost,
                  stream);
  cudaStreamSynchronize(stream);
  return idx;
}

void argmax_f32_dev(const float* logits, int n, int* out, cudaStream_t stream) {
  if (n <= 0) return;
  const int threads = n < 1024 ? (((n + 31) / 32) * 32) : 1024;
  argmax_kernel<<<1, threads, 0, stream>>>(logits, n, out);
}

void gemv_bf16(const Bf16* w, const Bf16* x, float* out, int n_out, int k,
               cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if ((k & 7) == 0 && aligned16(w) && aligned16(x)) {
    launch_bf16_gemv_exact<1, float, 0>(w, x, nullptr, out, 1, n_out, k,
                                        stream);
    return;
  }
  gemv_scalar_f32_kernel<<<n_out, kBlock, 0, stream>>>(w, x, out, n_out, k);
}

void gemv_bf16_argmax_dev(const Bf16* w, const Bf16* x, float* scratch_f32,
                          int* out_idx, int n_out, int k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (n_out >= 16 && (k & 7) == 0 && aligned16(w) && aligned16(x)) {
    const int num_blocks = (n_out + 7) / 8;
    float* part_val = scratch_f32;
    int* part_idx = reinterpret_cast<int*>(scratch_f32 + num_blocks);
    gemv_bf16_argmax_stage1_kernel<<<num_blocks, 256, 0, stream>>>(
        w, x, part_val, part_idx, n_out, k);
    const int threads =
        num_blocks < 1024 ? (((num_blocks + 31) / 32) * 32) : 1024;
    argmax_pairs_kernel<<<1, threads, 0, stream>>>(part_val, part_idx,
                                                   num_blocks, out_idx);
    return;
  }
  gemv_bf16(w, x, scratch_f32, n_out, k, stream);
  argmax_f32_dev(scratch_f32, n_out, out_idx, stream);
}

void gemm_bf16(Bf16* y, const Bf16* x, const Bf16* w, const Bf16* bias, int m,
               int k, int n, cudaStream_t stream) {
  gemm_bf16_dispatch<0>(y, x, w, bias, m, k, n, stream);
}

void gemm_bf16_add_residual(Bf16* y, const Bf16* x, const Bf16* w,
                            const Bf16* bias, int m, int k, int n,
                            cudaStream_t stream) {
  gemm_bf16_dispatch<1>(y, x, w, bias, m, k, n, stream);
}

void gemm_bf16_gelu(Bf16* y, const Bf16* x, const Bf16* w, const Bf16* bias,
                    int m, int k, int n, cudaStream_t stream) {
  gemm_bf16_dispatch<2>(y, x, w, bias, m, k, n, stream);
}

void gemv_qkv_bf16(const QkvGemvDesc& desc, const Bf16* x, int m, int k,
                   cudaStream_t stream) {
  if (m <= 0 || k <= 0) return;
  const int total_n = desc.n_out[0] + desc.n_out[1] + desc.n_out[2];
  if (total_n <= 0) return;
  // For m >= 16, launch fused 3-way Q/K/V 3-stage MMA GEMM.
  if (m >= 16) {
    if (asr_use_qkv_mma_gemm(m, desc.n_out[0], desc.n_out[1], desc.n_out[2], k,
                             kMmaBN) &&
        aligned16(x) && aligned16(desc.w[0]) && aligned16(desc.w[1]) &&
        aligned16(desc.w[2]) && aligned4(desc.out[0]) &&
        aligned4(desc.out[1]) && aligned4(desc.out[2])) {
      if (m <= 256 && (m & 63) != 0) {
        dim3 grid(total_n / kMmaBN, (m + 31) / 32);
        gemm_qkv_mma_32x64_kernel<<<grid, kMmaThreads, 0, stream>>>(
            desc, x, m, k);
        return;
      }
      static bool configured = false;
      if (!configured) {
        configure_mma_smem(
            reinterpret_cast<const void*>(&gemm_qkv_mma_64x64_kernel));
        configured = true;
      }
      dim3 grid(total_n / kMmaBN, (m + kMmaBM - 1) / kMmaBM);
      gemm_qkv_mma_64x64_kernel<<<grid, kMmaThreads, kMmaSmemBytes, stream>>>(
          desc, x, m, k);
      return;
    }
    for (int p = 0; p < 3; ++p) {
      gemm_bf16(desc.out[p], x, desc.w[p], desc.bias[p], m, k, desc.n_out[p],
                stream);
    }
    return;
  }
  if ((k & 7) == 0 && aligned16(x) && aligned16(desc.w[0]) &&
      aligned16(desc.w[1]) && aligned16(desc.w[2])) {
    if (m == 1) {
      gemv_qkv_bf16_m1_fast_kernel<<<(total_n + 3) / 4, 128, 0, stream>>>(
          desc, x, k);
      return;
    }
    const int full = m / 8;
    const int rem = m % 8;
    if (full > 0) {
      launch_qkv_exact<8>(desc, x, full, total_n, k, stream);
    }
    if (rem > 0) {
      const size_t off_rows = static_cast<size_t>(full) * 8;
      QkvGemvDesc tail = desc;
      for (int p = 0; p < 3; ++p)
        tail.out[p] = desc.out[p] + off_rows * desc.n_out[p];
      launch_qkv_tail(tail, x + off_rows * k, rem, total_n, k, stream);
    }
    return;
  }
  for (int p = 0; p < 3; ++p) {
    gemm_bf16(desc.out[p], x, desc.w[p], desc.bias[p], m, k, desc.n_out[p],
              stream);
  }
}

void gemv_swiglu_bf16(const Bf16* w_gate, const Bf16* w_up, const Bf16* x,
                      Bf16* out, int m, int n_out, int k, cudaStream_t stream) {
  if (m <= 0 || n_out <= 0 || k <= 0) return;
  if (asr_use_swiglu_mma_gemm(m, n_out, k) && aligned16(w_gate) &&
      aligned16(w_up) && aligned16(x) && aligned4(out)) {
    if (m <= 256 && (m & 63) != 0) {
      dim3 grid((n_out + 31) / 32, (m + 31) / 32);
      gemm_swiglu_mma_32x32_kernel<<<grid, kMmaThreads, 0, stream>>>(
          out, x, w_gate, w_up, m, k, n_out);
      return;
    }
    static bool configured = false;
    if (!configured) {
      configure_mma_smem(
          reinterpret_cast<const void*>(&gemm_swiglu_mma_64x32_kernel));
      configured = true;
    }
    dim3 grid((n_out + 31) / 32, (m + kMmaBM - 1) / kMmaBM);
    gemm_swiglu_mma_64x32_kernel<<<grid, kMmaThreads, kMmaSmemBytes, stream>>>(
        out, x, w_gate, w_up, m, k, n_out);
    return;
  }
  if ((k & 7) == 0 && aligned16(w_gate) && aligned16(w_up) && aligned16(x)) {
    if (m == 1) {
      gemv_swiglu_bf16_m1_fast_kernel<<<(n_out + 3) / 4, 128, 0, stream>>>(
          w_gate, w_up, x, out, n_out, k);
      return;
    }
    const int full = m / 8;
    const int rem = m % 8;
    if (full > 0) {
      launch_swiglu_exact<8>(w_gate, w_up, x, out, full, n_out, k, stream);
    }
    if (rem > 0) {
      const size_t off_rows = static_cast<size_t>(full) * 8;
      launch_swiglu_tail(w_gate, w_up, x + off_rows * k, out + off_rows * n_out,
                         rem, n_out, k, stream);
    }
    return;
  }
  dim3 grid(n_out, m);
  gemv_swiglu_scalar_kernel<<<grid, kBlock, 0, stream>>>(w_gate, w_up, x, out,
                                                         m, n_out, k);
}

void gemm_bf16_naive(Bf16* y, const Bf16* x, const Bf16* w, const Bf16* bias,
                     int n_tokens, int k, int m_out, cudaStream_t stream) {
  gemm_bf16(y, x, w, bias, n_tokens, k, m_out, stream);
}

// ---- Hopper SM90 FP8 E4M3 Row-Wise W8A16 Single-Stream Decode Public API ----

void asr_quantize_fp8_rowwise(const Bf16* w, uint8_t* w_fp8, float* row_scales,
                              int n_out, int k, cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  quantize_bf16_to_fp8_rowwise_k<<<(n_out + 3) / 4, 128, 0, stream>>>(
      w, w_fp8, row_scales, n_out, k);
}

void asr_rms_norm_to_f16_scaled(const Bf16* x, const Bf16* weight,
                                Fp16* out_f16, int dim, float eps,
                                cudaStream_t stream) {
  if (dim <= 0) return;
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (dim == 2048) {
    if (ht != nullptr && ht->rms_norm_2048_to_f16_scaled != nullptr) {
      void* params[] = {const_cast<Bf16**>(&x), const_cast<Bf16**>(&weight),
                        &out_f16, &eps};
      launch_hot_or_throw(ht->rms_norm_2048_to_f16_scaled,
                          "rms_norm_2048_to_f16_scaled", 1, 1, 256, stream,
                          params);
      return;
    }
    rms_norm_2048_to_f16_scaled_kernel<<<1, 256, 0, stream>>>(x, weight,
                                                              out_f16, eps);
    return;
  }
  if (ht != nullptr && ht->rms_norm_to_f16_scaled != nullptr) {
    void* params[] = {const_cast<Bf16**>(&x), const_cast<Bf16**>(&weight),
                      &out_f16, &dim, &eps};
    launch_hot_or_throw(ht->rms_norm_to_f16_scaled, "rms_norm_to_f16_scaled", 1,
                        1, 256, stream, params);
    return;
  }
  rms_norm_to_f16_scaled_kernel<<<1, 256, 0, stream>>>(x, weight, out_f16, dim,
                                                       eps);
}

void gqa_attention_devpos_splitkv_to_f16_scaled(
    const Bf16* q, const Bf16* k, const Bf16* v, Fp16* out_f16, float* part_out,
    float* part_lse, int num_splits, int n_q_heads, int n_kv_heads,
    int head_dim, const int* d_pos_ptr, cudaStream_t stream) {
  if (head_dim != 128)
    throw std::runtime_error(
        "gqa_attention_devpos_splitkv_to_f16_scaled expects head_dim==128");
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (n_q_heads == 2 * n_kv_heads) {
    if (ht != nullptr && ht->gqa_decode_splitkv_gqa2_128 != nullptr) {
      void* params[] = {const_cast<Bf16**>(&q),
                        const_cast<Bf16**>(&k),
                        const_cast<Bf16**>(&v),
                        &part_out,
                        &part_lse,
                        &num_splits,
                        &n_q_heads,
                        &n_kv_heads,
                        const_cast<int**>(&d_pos_ptr)};
      launch_hot_or_throw(ht->gqa_decode_splitkv_gqa2_128,
                          "gqa_decode_splitkv_gqa2_128",
                          static_cast<uint32_t>(n_kv_heads),
                          static_cast<uint32_t>(num_splits), 256, stream,
                          params);
    } else {
      dim3 grid(n_kv_heads, num_splits);
      gqa_decode_splitkv_gqa2_128_kernel<8><<<grid, 256, 0, stream>>>(
          q, k, v, part_out, part_lse, num_splits, n_q_heads, n_kv_heads,
          d_pos_ptr);
    }
  } else {
    if (ht != nullptr && ht->gqa_decode_splitkv_1head_128 != nullptr) {
      void* params[] = {const_cast<Bf16**>(&q),
                        const_cast<Bf16**>(&k),
                        const_cast<Bf16**>(&v),
                        &part_out,
                        &part_lse,
                        &num_splits,
                        &n_q_heads,
                        &n_kv_heads,
                        const_cast<int**>(&d_pos_ptr)};
      launch_hot_or_throw(ht->gqa_decode_splitkv_1head_128,
                          "gqa_decode_splitkv_1head_128",
                          static_cast<uint32_t>(n_q_heads),
                          static_cast<uint32_t>(num_splits), 256, stream,
                          params);
    } else {
      dim3 grid(n_q_heads, num_splits);
      gqa_decode_splitkv_1head_128_kernel<8><<<grid, 256, 0, stream>>>(
          q, k, v, part_out, part_lse, num_splits, n_q_heads, n_kv_heads,
          d_pos_ptr);
    }
  }
  if (ht != nullptr &&
      ht->gqa_decode_splitkv_reduce_to_f16_scaled_128 != nullptr) {
    void* rparams[] = {&part_out, &part_lse, &out_f16, &num_splits};
    launch_hot_or_throw(ht->gqa_decode_splitkv_reduce_to_f16_scaled_128,
                        "gqa_decode_splitkv_reduce_to_f16_scaled_128",
                        static_cast<uint32_t>(n_q_heads), 1, 32, stream,
                        rparams);
  } else {
    gqa_decode_splitkv_reduce_to_f16_scaled_128_kernel<<<n_q_heads, 32, 0,
                                                        stream>>>(
        part_out, part_lse, out_f16, num_splits);
  }
}

void asr_gemv_fp8_qkv_m1(const QkvFp8Desc& desc, const Fp16* x_f16, int k,
                         cudaStream_t stream) {
  const int total_n = desc.n_out[0] + desc.n_out[1] + desc.n_out[2];
  if (total_n <= 0 || k <= 0) return;
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->gemv_fp8_qkv_m1 != nullptr) {
    const uint8_t* w0 = desc.w[0];
    const uint8_t* w1 = desc.w[1];
    const uint8_t* w2 = desc.w[2];
    const float* s0 = desc.scales[0];
    const float* s1 = desc.scales[1];
    const float* s2 = desc.scales[2];
    Bf16* out0 = desc.out[0];
    Bf16* out1 = desc.out[1];
    Bf16* out2 = desc.out[2];
    int n0 = desc.n_out[0];
    int n1 = desc.n_out[1];
    int n2 = desc.n_out[2];
    void* params[] = {&w0, &w1, &w2, &s0, &s1, &s2, &out0,
                      &out1, &out2, &n0, &n1, &n2, const_cast<Fp16**>(&x_f16),
                      &k};
    launch_hot_or_throw(ht->gemv_fp8_qkv_m1, "gemv_fp8_qkv_m1",
                        static_cast<uint32_t>((total_n + 7) / 8), 1, 128,
                        stream, params);
    return;
  }
  gemv_fp8_qkv_m1_kernel<<<(total_n + 7) / 8, 128, 0, stream>>>(desc, x_f16, k);
}

void asr_gemv_fp8_add_residual_m1(const uint8_t* w_fp8, const float* row_scales,
                                  const Fp16* x_f16, Bf16* y, int n_out, int k,
                                  cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->gemv_fp8_add_residual_m1 != nullptr) {
    void* params[] = {const_cast<uint8_t**>(&w_fp8),
                      const_cast<float**>(&row_scales),
                      const_cast<Fp16**>(&x_f16), &y, &n_out, &k};
    launch_hot_or_throw(ht->gemv_fp8_add_residual_m1,
                        "gemv_fp8_add_residual_m1",
                        static_cast<uint32_t>((n_out + 3) / 4), 1, 128, stream,
                        params);
    return;
  }
  gemv_fp8_add_residual_m1_kernel<<<(n_out + 3) / 4, 128, 0, stream>>>(
      w_fp8, row_scales, x_f16, y, n_out, k);
}

void asr_gemv_fp8_swiglu_m1(const uint8_t* wg_fp8, const float* sg,
                            const uint8_t* wu_fp8, const float* su,
                            const Fp16* x_f16, Fp16* out_f16, int n_out, int k,
                            cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->gemv_fp8_swiglu_m1 != nullptr) {
    void* params[] = {const_cast<uint8_t**>(&wg_fp8),
                      const_cast<float**>(&sg),
                      const_cast<uint8_t**>(&wu_fp8),
                      const_cast<float**>(&su),
                      const_cast<Fp16**>(&x_f16),
                      &out_f16,
                      &n_out,
                      &k};
    launch_hot_or_throw(ht->gemv_fp8_swiglu_m1, "gemv_fp8_swiglu_m1",
                        static_cast<uint32_t>((n_out + 3) / 4), 1, 128, stream,
                        params);
    return;
  }
  gemv_fp8_swiglu_m1_kernel<<<(n_out + 3) / 4, 128, 0, stream>>>(
      wg_fp8, sg, wu_fp8, su, x_f16, out_f16, n_out, k);
}

void asr_gemv_fp8_argmax_dev(const uint8_t* w_fp8, const float* row_scales,
                             const Fp16* x_f16, float* scratch_f32,
                             int* out_idx, int n_out, int k,
                             cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  const int num_blocks = (n_out + 15) / 16;
  float* part_val = scratch_f32;
  int* part_idx = reinterpret_cast<int*>(scratch_f32 + num_blocks);
  const AsrHotKernelTable* ht =
      g_asr_hot_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->gemv_fp8_argmax_stage1 != nullptr) {
    void* params[] = {const_cast<uint8_t**>(&w_fp8),
                      const_cast<float**>(&row_scales),
                      const_cast<Fp16**>(&x_f16),
                      &part_val,
                      &part_idx,
                      &n_out,
                      &k};
    launch_hot_or_throw(ht->gemv_fp8_argmax_stage1, "gemv_fp8_argmax_stage1",
                        static_cast<uint32_t>(num_blocks), 1, 128, stream,
                        params);
  } else {
    gemv_fp8_argmax_stage1_kernel<<<num_blocks, 128, 0, stream>>>(
        w_fp8, row_scales, x_f16, part_val, part_idx, n_out, k);
  }
  const int threads =
      num_blocks < 1024 ? (((num_blocks + 31) / 32) * 32) : 1024;
  argmax_pairs_kernel<<<1, threads, 0, stream>>>(part_val, part_idx, num_blocks,
                                                 out_idx);
}

}  // namespace umminfer::native
