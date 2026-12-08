// SPDX-License-Identifier: Apache-2.0
#include "cuda_kernels.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <math_constants.h>
#include <algorithm>
#include <cstring>

namespace umminfer::image {
namespace {

constexpr int kBlock = 256;
__device__ __forceinline__ float bf(const Bf16& x) { return __bfloat162float(x); }

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src),
               "r"(bytes)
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
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_bf162_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
  return v;
}

// Block sum over blockDim.x; broadcasts result through warp_sums[0].
__device__ float block_sum(float v, float* warp_sums) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  // Entry barrier: the previous block_sum returned warp_sums[0] after its final
  // barrier, but a slow thread may still be reading it when a fast thread
  // re-enters and overwrites warp_sums[0]. Wait for all readers first.
  __syncthreads();
  v = warp_reduce(v);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = lane < nw ? warp_sums[lane] : 0.0f;
    v = warp_reduce(v);
    if (lane == 0) warp_sums[0] = v;
  }
  __syncthreads();
  return warp_sums[0];
}

}  // namespace

// ---------------- norms / elementwise -------------------------------------

__global__ void rms_norm_lastdim_k(const Bf16* __restrict__ x, const Bf16* __restrict__ w,
                                   Bf16* __restrict__ out, int dim, float eps) {
  const int row = blockIdx.x;
  const Bf16* xr = x + (size_t)row * dim;
  Bf16* orow = out + (size_t)row * dim;
  __shared__ float smem[32];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = bf(xr[i]);
    ss += v * v;
  }
  const float scale = rsqrtf(block_sum(ss, smem) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = __float2bfloat16(bf(xr[i]) * scale * bf(w[i]));
}

void rms_norm_lastdim(const Bf16* x, const Bf16* weight, Bf16* out, int rows, int dim,
                      float eps, cudaStream_t s) {
  rms_norm_lastdim_k<<<rows, kBlock, 32 * sizeof(float), s>>>(x, weight, out, dim, eps);
}

__global__ void ln_no_affine_k(const Bf16* __restrict__ x, Bf16* __restrict__ out, int dim,
                               float eps) {
  const int row = blockIdx.x;
  const Bf16* xr = x + (size_t)row * dim;
  Bf16* orow = out + (size_t)row * dim;
  __shared__ float scratch[32], s_mean, s_inv;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += bf(xr[i]);
  const float mean = block_sum(acc, scratch) / dim;
  acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float d = bf(xr[i]) - mean;
    acc += d * d;
  }
  // block_sum contains __syncthreads, so every thread must call it; broadcast
  // the result through shared memory instead of guarding the call by lane 0.
  const float inv = rsqrtf(block_sum(acc, scratch) / dim + eps);
  if (threadIdx.x == 0) { s_mean = mean; s_inv = inv; }
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = __float2bfloat16((bf(xr[i]) - s_mean) * s_inv);
}

void layer_norm_no_affine(const Bf16* x, Bf16* out, int rows, int dim, float eps,
                          cudaStream_t s) {
  ln_no_affine_k<<<rows, kBlock, 32 * sizeof(float), s>>>(x, out, dim, eps);
}

__global__ void adaln_modulate_k(const Bf16* normed, const Bf16* shift, const Bf16* scale,
                                 Bf16* out, int dim) {
  const int row = blockIdx.x;
  const Bf16* nr = normed + (size_t)row * dim;
  Bf16* orow = out + (size_t)row * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = __float2bfloat16(bf(nr[i]) * (1.0f + bf(scale[i])) + bf(shift[i]));
}

void adaln_modulate(const Bf16* normed, const Bf16* shift, const Bf16* scale, Bf16* out,
                    int rows, int dim, cudaStream_t s) {
  adaln_modulate_k<<<rows, kBlock, 0, s>>>(normed, shift, scale, out, dim);
}

// Fused affine-free LayerNorm + AdaLN modulation with vectorized 128-bit loads.
// When kRecordAmax is true, also reduces per-tensor output amax into `amax_u32`.
template <bool kRecordAmax>
__global__ void ln_adaln_vec_k(const Bf16* __restrict__ x, const Bf16* __restrict__ shift,
                               const Bf16* __restrict__ scale, Bf16* __restrict__ out,
                               uint32_t* __restrict__ amax_u32, int dim, float eps) {
  const int row = blockIdx.x;
  const Bf16* xr = x + (size_t)row * dim;
  Bf16* orow = out + (size_t)row * dim;
  __shared__ float scratch[32], s_mean, s_inv;
  const int vec = dim >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(xr);
  float acc = 0.0f;
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    const uint4 v = xv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b2[e]);
      acc += f.x + f.y;
    }
  }
  const float mean = block_sum(acc, scratch) / dim;
  acc = 0.0f;
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    const uint4 v = xv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b2[e]);
      const float d0 = f.x - mean;
      const float d1 = f.y - mean;
      acc += d0 * d0 + d1 * d1;
    }
  }
  const float inv = rsqrtf(block_sum(acc, scratch) / dim + eps);
  if (threadIdx.x == 0) {
    s_mean = mean;
    s_inv = inv;
  }
  __syncthreads();
  const float m = s_mean, iv = s_inv;
  const uint4* sv = reinterpret_cast<const uint4*>(scale);
  const uint4* hv = reinterpret_cast<const uint4*>(shift);
  uint4* ov = reinterpret_cast<uint4*>(orow);
  float local_amax = 0.0f;
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    const uint4 v = xv[i];
    const uint4 sc = __ldg(sv + i);
    const uint4 sh = __ldg(hv + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&v);
    const __nv_bfloat162* scb = reinterpret_cast<const __nv_bfloat162*>(&sc);
    const __nv_bfloat162* shb = reinterpret_cast<const __nv_bfloat162*>(&sh);
    uint4 res;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&res);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __bfloat1622float2(xb[e]);
      const float2 scf = __bfloat1622float2(scb[e]);
      const float2 shf = __bfloat1622float2(shb[e]);
      const float n0 = bf(__float2bfloat16((xf.x - m) * iv));
      const float n1 = bf(__float2bfloat16((xf.y - m) * iv));
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(n0 * (1.0f + scf.x) + shf.x,
                                                      n1 * (1.0f + scf.y) + shf.y);
      ob[e] = o2;
      if constexpr (kRecordAmax) {
        const float2 of = __bfloat1622float2(o2);
        local_amax = fmaxf(local_amax, fmaxf(fabsf(of.x), fabsf(of.y)));
      }
    }
    ov[i] = res;
  }
  if constexpr (kRecordAmax) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffffu, local_amax, off));
    }
    if (lane == 0) scratch[wid] = local_amax;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? scratch[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
      }
      if (lane == 0 && v > 0.0f) {
        if (!isfinite(v)) v = 65504.0f;
        atomicMax(amax_u32, __float_as_uint(v));
      }
    }
  }
}

void layer_norm_adaln(const Bf16* x, const Bf16* shift, const Bf16* scale, Bf16* out,
                      int rows, int dim, float eps, cudaStream_t s) {
  if ((dim & 7) == 0) {
    ln_adaln_vec_k<false><<<rows, kBlock, 0, s>>>(x, shift, scale, out, nullptr, dim, eps);
    return;
  }
  layer_norm_no_affine(x, out, rows, dim, eps, s);
  adaln_modulate(out, shift, scale, out, rows, dim, s);
}

__global__ void bf16_amax_u32_k(const Bf16* __restrict__ src,
                                uint32_t* __restrict__ amax_u32, size_t numel);

void layer_norm_adaln_amax(const Bf16* x, const Bf16* shift, const Bf16* scale, Bf16* out,
                           uint32_t* amax_u32, int rows, int dim, float eps, cudaStream_t s) {
  IMG_CUDA_CHECK(cudaMemsetAsync(amax_u32, 0, sizeof(uint32_t), s));
  if ((dim & 7) == 0) {
    ln_adaln_vec_k<true><<<rows, kBlock, 0, s>>>(x, shift, scale, out, amax_u32, dim, eps);
    return;
  }
  layer_norm_no_affine(x, out, rows, dim, eps, s);
  adaln_modulate(out, shift, scale, out, rows, dim, s);
  const size_t numel = static_cast<size_t>(rows) * dim;
  const int blocks = static_cast<int>(
      std::min<size_t>(std::max<size_t>(1, ((numel >> 3) + kBlock - 1) / kBlock), 256));
  bf16_amax_u32_k<<<blocks, kBlock, 0, s>>>(out, amax_u32, numel);
}

// Fused warp-level per-head RMSNorm + complex-pair RoPE for head_dim == 128.
// 1 warp (32 lanes) per (head, token): 0 shared memory, 0 __syncthreads().
__global__ void per_head_rms_rope_128_k(Bf16* __restrict__ x, const Bf16* __restrict__ w,
                                        const float* __restrict__ cos_t,
                                        const float* __restrict__ sin_t, int n_heads,
                                        float eps) {
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  const int lane = threadIdx.x;
  __nv_bfloat162* row2 = reinterpret_cast<__nv_bfloat162*>(
      x + ((size_t)token * n_heads + head) * 128);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w);

  const int p0 = lane;
  const int p1 = lane + 32;
  const float2 v0 = __bfloat1622float2(row2[p0]);
  const float2 v1 = __bfloat1622float2(row2[p1]);
  float ss = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

  const float2 w0 = __bfloat1622float2(__ldg(w2 + p0));
  const float2 w1 = __bfloat1622float2(__ldg(w2 + p1));
  const float re0 = bf(__float2bfloat16(v0.x * inv * w0.x));
  const float im0 = bf(__float2bfloat16(v0.y * inv * w0.y));
  const float re1 = bf(__float2bfloat16(v1.x * inv * w1.x));
  const float im1 = bf(__float2bfloat16(v1.y * inv * w1.y));

  const float c0 = __ldg(cos_t + (size_t)token * 64 + p0);
  const float s0 = __ldg(sin_t + (size_t)token * 64 + p0);
  const float c1 = __ldg(cos_t + (size_t)token * 64 + p1);
  const float s1 = __ldg(sin_t + (size_t)token * 64 + p1);
  row2[p0] = __floats2bfloat162_rn(re0 * c0 - im0 * s0, re0 * s0 + im0 * c0);
  row2[p1] = __floats2bfloat162_rn(re1 * c1 - im1 * s1, re1 * s1 + im1 * c1);
}

void per_head_rms_norm_rope_complex(Bf16* x, const Bf16* weight, const float* cos,
                                    const float* sin, int rows, int n_heads, int head_dim,
                                    float eps, cudaStream_t s) {
  if (head_dim == 128) {
    dim3 grid(n_heads, rows);
    per_head_rms_rope_128_k<<<grid, 32, 0, s>>>(x, weight, cos, sin, n_heads, eps);
    return;
  }
  rms_norm_lastdim(x, weight, x, rows * n_heads, head_dim, eps, s);
  rope_complex_pairs(x, cos, sin, rows, n_heads, head_dim, s);
}

// RMS norm over the channel dimension of an NCHW tensor. One block per
// (n, spatial pixel); channel c for pixel p is at c*hw + p in NCHW layout.
template <bool kApplySilu>
__global__ void rms_nchw_k(const Bf16* __restrict__ x, const Bf16* __restrict__ gamma,
                           Bf16* __restrict__ out, int c, int hw, float sqrt_c) {
  const size_t pixel = blockIdx.x;  // flat over n*hw
  __shared__ float smem[32];
  float ss = 0.0f;
  for (int ch = threadIdx.x; ch < c; ch += blockDim.x) {
    float v = bf(x[(size_t)ch * hw + pixel]);
    ss += v * v;
  }
  float norm = fmaxf(sqrtf(block_sum(ss, smem)), 1e-12f);
  const float inv = sqrt_c / norm;
  for (int ch = threadIdx.x; ch < c; ch += blockDim.x) {
    float v = bf(x[(size_t)ch * hw + pixel]) * inv * bf(__ldg(gamma + ch));
    if constexpr (kApplySilu) {
      const float vb = bf(__float2bfloat16(v));
      v = vb / (1.0f + expf(-vb));
    }
    out[(size_t)ch * hw + pixel] = __float2bfloat16(v);
  }
}

void rms_norm_nchw(const Bf16* x, const Bf16* gamma, Bf16* out, int n, int c, int hw,
                   cudaStream_t s) {
  const int threads = c <= 32 ? 32 : c <= 256 ? 256 : kBlock;
  rms_nchw_k<false><<<n * hw, threads, 0, s>>>(x, gamma, out, c, hw, sqrtf((float)c));
}

void rms_norm_nchw_silu(const Bf16* x, const Bf16* gamma, Bf16* out, int n, int c, int hw,
                        cudaStream_t s) {
  const int threads = c <= 32 ? 32 : c <= 256 ? 256 : kBlock;
  rms_nchw_k<true><<<n * hw, threads, 0, s>>>(x, gamma, out, c, hw, sqrtf((float)c));
}

__global__ void silu_k(Bf16* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = bf(x[i]);
  x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
}
void silu_inplace(Bf16* x, int n, cudaStream_t s) {
  silu_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(x, n);
}

__global__ void gelu_tanh_k(Bf16* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = bf(x[i]);
  float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}
void gelu_tanh_inplace(Bf16* x, int n, cudaStream_t s) {
  gelu_tanh_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(x, n);
}

__global__ void silu_mul_k(Bf16* out, const Bf16* gate, const Bf16* up, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = bf(gate[i]);
  out[i] = __float2bfloat16(bf(up[i]) * (g / (1.0f + expf(-g))));
}
void silu_mul(Bf16* out, const Bf16* gate, const Bf16* up, int n, cudaStream_t s) {
  silu_mul_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(out, gate, up, n);
}

__global__ void add_res_k(Bf16* y, const Bf16* r, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(bf(y[i]) + bf(r[i]));
}
void add_residual(Bf16* y, const Bf16* r, int n, cudaStream_t s) {
  add_res_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(y, r, n);
}

__global__ void gated_res_k(Bf16* y, const Bf16* x, const Bf16* gate, int dim) {
  const int row = blockIdx.x;
  if ((dim & 7) == 0) {
    const int vec = dim >> 3;
    uint4* yv = reinterpret_cast<uint4*>(y + (size_t)row * dim);
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * dim);
    const uint4* gv = reinterpret_cast<const uint4*>(gate);
    for (int i = threadIdx.x; i < vec; i += blockDim.x) {
      const uint4 y4 = yv[i];
      const uint4 x4 = xv[i];
      const uint4 g4 = __ldg(gv + i);
      const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&y4);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g4);
      uint4 out4;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out4);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 yf = __bfloat1622float2(yb[e]);
        const float2 xf = __bfloat1622float2(xb[e]);
        const float2 gf = __bfloat1622float2(gb[e]);
        ob[e] = __floats2bfloat162_rn(yf.x + gf.x * xf.x, yf.y + gf.y * xf.y);
      }
      yv[i] = out4;
    }
    return;
  }
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const size_t idx = (size_t)row * dim + i;
    y[idx] = __float2bfloat16(bf(y[idx]) + bf(gate[i]) * bf(x[idx]));
  }
}
void gated_residual(Bf16* y, const Bf16* x, const Bf16* gate, int rows, int dim,
                    cudaStream_t s) {
  gated_res_k<<<rows, kBlock, 0, s>>>(y, x, gate, dim);
}

__global__ void f32_bf16_k(const float* src, Bf16* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}
void f32_to_bf16(const float* src, Bf16* dst, int n, cudaStream_t s) {
  f32_bf16_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(src, dst, n);
}
__global__ void bf16_f32_k(const Bf16* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = bf(src[i]);
}
void bf16_to_f32(const Bf16* src, float* dst, int n, cudaStream_t s) {
  bf16_f32_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(src, dst, n);
}

// ---------------- RoPE -----------------------------------------------------

__global__ void rope_half_k(Bf16* x, const float* cos, const float* sin, int rows,
                            int n_heads, int half) {
  const int token = blockIdx.y, head = blockIdx.x;
  Bf16* row = x + ((size_t)token * n_heads + head) * (half * 2);
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float c = cos[token * half + i], sn = sin[token * half + i];
    float a = bf(row[i]), b = bf(row[i + half]);
    row[i] = __float2bfloat16(a * c - b * sn);
    row[i + half] = __float2bfloat16(b * c + a * sn);
  }
}
void rope_rotate_half(Bf16* x, const float* cos, const float* sin, int rows, int n_heads,
                      int head_dim, cudaStream_t s) {
  dim3 grid(n_heads, rows);
  rope_half_k<<<grid, 64, 0, s>>>(x, cos, sin, rows, n_heads, head_dim / 2);
}

__global__ void rope_complex_k(Bf16* x, const float* cos, const float* sin, int rows,
                               int n_heads, int half) {
  const int token = blockIdx.y, head = blockIdx.x;
  Bf16* row = x + ((size_t)token * n_heads + head) * (half * 2);
  for (int k = threadIdx.x; k < half; k += blockDim.x) {
    const float c = cos[token * half + k], sn = sin[token * half + k];
    float re = bf(row[2 * k]), im = bf(row[2 * k + 1]);
    row[2 * k] = __float2bfloat16(re * c - im * sn);
    row[2 * k + 1] = __float2bfloat16(re * sn + im * c);
  }
}
void rope_complex_pairs(Bf16* x, const float* cos, const float* sin, int rows,
                        int n_heads, int head_dim, cudaStream_t s) {
  dim3 grid(n_heads, rows);
  rope_complex_k<<<grid, 64, 0, s>>>(x, cos, sin, rows, n_heads, head_dim / 2);
}

// ---------------- unified flash attention ---------------------------------
// One block per (q head, query token); threads == head_dim (128). Online
// softmax over KV tiles in shared memory. Supports GQA via head/group and an
// optional causal mask. q/k/v are [B,S,H,D] in (token,head,channel) order.
template <int D, int BLOCK_K>
__global__ void flash_attn_k(const Bf16* __restrict__ q, const Bf16* __restrict__ k,
                             const Bf16* __restrict__ v, Bf16* __restrict__ out, int sq,
                             int sk, int heads, int kv_heads, int group, bool causal) {
  extern __shared__ float smem[];
  float* qs = smem;
  float* acc = qs + D;
  float* red = acc + D;
  Bf16* kt = reinterpret_cast<Bf16*>(red + 32);
  Bf16* vt = kt + BLOCK_K * D;
  const int head = blockIdx.x;
  const int qi = blockIdx.y;
  const int tid = threadIdx.x;
  const int kv_head = head / group;
  const Bf16* qrow = q + ((size_t)qi * heads + head) * D;
  if (tid < D) qs[tid] = bf(qrow[tid]);
  if (tid < D) acc[tid] = 0.0f;
  __syncthreads();
  const float scale = rsqrtf((float)D);
  const int k_hi = causal ? min(sk, qi + 1) : sk;

  auto dot_q = [&](const Bf16* kr) {
    float partial = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) partial += qs[i] * bf(kr[i]);
    return block_sum(partial, red);
  };

  // Running softmax state in shared scalars (single-writer, barrier-guarded).
  __shared__ float run_max_s, run_sum_s;
  if (tid == 0) { run_max_s = -INFINITY; run_sum_s = 0.0f; }
  __syncthreads();

  for (int start = 0; start < k_hi; start += BLOCK_K) {
    const int tile = min(BLOCK_K, k_hi - start);
    for (int i = tid; i < tile * D; i += blockDim.x) {
      kt[i] = k[((size_t)(start + i / D) * kv_heads + kv_head) * D + i % D];
      vt[i] = v[((size_t)(start + i / D) * kv_heads + kv_head) * D + i % D];
    }
    __syncthreads();
    float tile_max = -INFINITY;
    __shared__ float tile_scores[BLOCK_K];
    for (int j = 0; j < tile; ++j) {
      const float sc = dot_q(kt + (size_t)j * D) * scale;
      if (tid == 0) tile_scores[j] = sc;
      tile_max = fmaxf(tile_max, sc);
    }
    __shared__ float old_max_s, new_max_s;
    if (tid == 0) {
      old_max_s = run_max_s;
      new_max_s = fmaxf(run_max_s, tile_max);
      run_max_s = new_max_s;
    }
    __syncthreads();
    if (old_max_s != -INFINITY) {
      const float r = expf(old_max_s - new_max_s);
      if (tid < D) acc[tid] *= r;
    }
    __syncthreads();
    if (tid == 0)
      run_sum_s = (old_max_s == -INFINITY ? 0.0f : run_sum_s * expf(old_max_s - new_max_s));
    __syncthreads();
    float wsum = 0.0f;
    for (int j = 0; j < tile; ++j) {
      const float w = expf(tile_scores[j] - new_max_s);
      wsum += w;
      if (tid < D) {
        const Bf16* vr = vt + (size_t)j * D;
        for (int i = tid; i < D; i += blockDim.x) acc[i] += w * bf(vr[i]);
      }
    }
    __syncthreads();
    if (tid == 0) run_sum_s += wsum;
    __syncthreads();  // before the next tile reuses kt/vt
  }
  if (tid < D)
    out[((size_t)qi * heads + head) * D + tid] =
        __float2bfloat16(acc[tid] / fmaxf(run_sum_s, 1e-30f));
}

template <int D, int BLOCK_K>
static void launch_flash(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out, int batch,
                         int heads, int kv_heads, int sq, int sk, bool causal,
                         cudaStream_t s) {
  const int group = heads / kv_heads;
  const size_t smem =
      (2 * D + 32) * sizeof(float) + 2 * BLOCK_K * D * sizeof(Bf16);
  dim3 grid(heads, sq);
  dim3 block(D, 1);
  for (int b = 0; b < batch; ++b) {
    const size_t qoff = (size_t)b * sq * heads * D;
    const size_t kvoff = (size_t)b * sk * kv_heads * D;
    flash_attn_k<D, BLOCK_K><<<grid, block, smem, s>>>(
        q + qoff, k + kvoff, v + kvoff, out + qoff, sq, sk, heads, kv_heads, group, causal);
  }
}

// ---------------- Tensor-Core BF16 FlashAttention-2 (D=128) ----------------
// Grid: (ceil(sq / 64), heads, batch), Block: 128 threads (4 warps, 16 Q rows/warp).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, cp.async K/V
// overlap in 34,816 B static shared memory, and warp-shuffle online softmax.
constexpr int kImgFaBr = 64;
constexpr int kImgFaBc = 64;
constexpr int kImgFaHeadDim = 128;
constexpr int kImgFaStride = 136;  // 128 + 8 bf16 padding avoids bank conflicts
constexpr int kImgFaThreads = 128;

__device__ __forceinline__ void stage_fa_tile(Bf16* dst, const Bf16* src_head,
                                              int row_base, int total_rows,
                                              size_t row_stride) {
  constexpr int kFaVec = kImgFaHeadDim / 8;  // 16 x 16B chunks per row
  constexpr int kFaSteps = (kImgFaBc * kFaVec) / kImgFaThreads;  // 8
  #pragma unroll
  for (int i = 0; i < kFaSteps; ++i) {
    const int idx = static_cast<int>(threadIdx.x) + i * kImgFaThreads;
    const int r = idx >> 4;
    const int c = (idx & 15) << 3;
    const int global_row = row_base + r;
    const bool ok = global_row < total_rows;
    const Bf16* g =
        ok ? (src_head + static_cast<size_t>(global_row) * row_stride + c) : src_head;
    cp_async16(dst + r * kImgFaStride + c, g, ok);
  }
}

__global__ void __launch_bounds__(kImgFaThreads, 2)
flash_attn_mma_128_k(const Bf16* __restrict__ q, const Bf16* __restrict__ k,
                     const Bf16* __restrict__ v, Bf16* __restrict__ out,
                     int sq, int sk, int heads) {
  __shared__ uint4 s_raw[2 * kImgFaBc * (kImgFaStride / 8)];
  Bf16* s_buf0 = reinterpret_cast<Bf16*>(s_raw);
  Bf16* s_buf1 = s_buf0 + kImgFaBc * kImgFaStride;

  const int q_block_start = blockIdx.x * kImgFaBr;
  const int head = blockIdx.y;
  const int batch = blockIdx.z;
  const size_t row_stride = static_cast<size_t>(heads) * kImgFaHeadDim;
  const size_t q_batch_offset = static_cast<size_t>(batch) * sq * row_stride;
  const size_t kv_batch_offset = static_cast<size_t>(batch) * sk * row_stride;
  const int head_offset = head * kImgFaHeadDim;
  const Bf16* q_head = q + q_batch_offset + head_offset;
  const Bf16* k_head = k + kv_batch_offset + head_offset;
  const Bf16* v_head = v + kv_batch_offset + head_offset;
  Bf16* out_batch = out + q_batch_offset;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int a_row = lane & 15;
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;
  const int v_row = lane & 15;

  stage_fa_tile(s_buf0, q_head, q_block_start, sq, row_stride);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t q_frag[8][4];
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    ldmatrix_x4(q_frag[kt],
                s_buf0 + (warp * 16 + a_row) * kImgFaStride + kt * 16 + a_col);
  }
  __syncthreads();

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2 = rsqrtf(static_cast<float>(kImgFaHeadDim)) * kLog2E;
  float row_max0 = -CUDART_INF_F;
  float row_max1 = -CUDART_INF_F;
  float row_sum0 = 0.0f;
  float row_sum1 = 0.0f;
  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }

  stage_fa_tile(s_buf0, k_head, 0, sk, row_stride);
  cp_commit();

  const int num_tiles = (sk + kImgFaBc - 1) / kImgFaBc;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_start = tile * kImgFaBc;
    const int next_start = tile_start + kImgFaBc;

    stage_fa_tile(s_buf1, v_head, tile_start, sk, row_stride);
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = 0.0f;
      s_acc[nt][1] = 0.0f;
      s_acc[nt][2] = 0.0f;
      s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        uint32_t k_frag[2];
        ldmatrix_x2(k_frag,
                    s_buf0 + (nt * 8 + b_row) * kImgFaStride + kt * 16 + b_col);
        mma_m16n8k16(s_acc[nt], q_frag[kt], k_frag);
      }
    }

    if (next_start <= sk) {
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] *= scale_log2;
        s_acc[nt][1] *= scale_log2;
        s_acc[nt][2] *= scale_log2;
        s_acc[nt][3] *= scale_log2;
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col0 = tile_start + nt * 8 + tid_in_group * 2;
        const int col1 = col0 + 1;
        const bool ok0 = col0 < sk;
        const bool ok1 = col1 < sk;
        s_acc[nt][0] = ok0 ? (s_acc[nt][0] * scale_log2) : -CUDART_INF_F;
        s_acc[nt][1] = ok1 ? (s_acc[nt][1] * scale_log2) : -CUDART_INF_F;
        s_acc[nt][2] = ok0 ? (s_acc[nt][2] * scale_log2) : -CUDART_INF_F;
        s_acc[nt][3] = ok1 ? (s_acc[nt][3] * scale_log2) : -CUDART_INF_F;
      }
    }

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      m0 = fmaxf(m0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      m1 = fmaxf(m1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    const float new_max0 = fmaxf(row_max0, m0);
    const float new_max1 = fmaxf(row_max1, m1);
    if (tile > 0) {
      const float rescale0 = exp2f(row_max0 - new_max0);
      const float rescale1 = exp2f(row_max1 - new_max1);
      row_sum0 *= rescale0;
      row_sum1 *= rescale1;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= rescale0;
        o_acc[dt][1] *= rescale0;
        o_acc[dt][2] *= rescale1;
        o_acc[dt][3] *= rescale1;
      }
    }
    row_max0 = new_max0;
    row_max1 = new_max1;

    float tile_sum0 = 0.0f;
    float tile_sum1 = 0.0f;
    uint32_t p_frag[4][4];
    #pragma unroll
    for (int pk = 0; pk < 4; ++pk) {
      const int nt0 = pk * 2;
      const int nt1 = nt0 + 1;
      const float p00 = exp2f(s_acc[nt0][0] - row_max0);
      const float p01 = exp2f(s_acc[nt0][1] - row_max0);
      const float p02 = exp2f(s_acc[nt0][2] - row_max1);
      const float p03 = exp2f(s_acc[nt0][3] - row_max1);
      const float p10 = exp2f(s_acc[nt1][0] - row_max0);
      const float p11 = exp2f(s_acc[nt1][1] - row_max0);
      const float p12 = exp2f(s_acc[nt1][2] - row_max1);
      const float p13 = exp2f(s_acc[nt1][3] - row_max1);
      tile_sum0 += (p00 + p01) + (p10 + p11);
      tile_sum1 += (p02 + p03) + (p12 + p13);
      p_frag[pk][0] = pack_bf162_u32(p00, p01);
      p_frag[pk][1] = pack_bf162_u32(p02, p03);
      p_frag[pk][2] = pack_bf162_u32(p10, p11);
      p_frag[pk][3] = pack_bf162_u32(p12, p13);
    }
    tile_sum0 += __shfl_xor_sync(0xffffffffu, tile_sum0, 1);
    tile_sum0 += __shfl_xor_sync(0xffffffffu, tile_sum0, 2);
    tile_sum1 += __shfl_xor_sync(0xffffffffu, tile_sum1, 1);
    tile_sum1 += __shfl_xor_sync(0xffffffffu, tile_sum1, 2);
    row_sum0 += tile_sum0;
    row_sum1 += tile_sum1;

    __syncthreads();
    if (next_start < sk) {
      stage_fa_tile(s_buf0, k_head, next_start, sk, row_stride);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int pk = 0; pk < 4; ++pk) {
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        uint32_t v_frag[2];
        ldmatrix_x2_trans(v_frag,
                          s_buf1 + (pk * 16 + v_row) * kImgFaStride + dt * 8);
        mma_m16n8k16(o_acc[dt], p_frag[pk], v_frag);
      }
    }
    if (next_start < sk) {
      __syncthreads();
    }
  }

  const float inv_sum0 = 1.0f / fmaxf(row_sum0, 1e-30f);
  const float inv_sum1 = 1.0f / fmaxf(row_sum1, 1e-30f);
  const int q_row0 = q_block_start + warp * 16 + group_id;
  const int q_row1 = q_row0 + 8;
  const int col_in_tile = tid_in_group * 2;
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    const int d = dt * 8 + col_in_tile;
    if (q_row0 < sq) {
      *reinterpret_cast<__nv_bfloat162*>(
          out_batch + static_cast<size_t>(q_row0) * row_stride + head_offset + d) =
          __floats2bfloat162_rn(o_acc[dt][0] * inv_sum0, o_acc[dt][1] * inv_sum0);
    }
    if (q_row1 < sq) {
      *reinterpret_cast<__nv_bfloat162*>(
          out_batch + static_cast<size_t>(q_row1) * row_stride + head_offset + d) =
          __floats2bfloat162_rn(o_acc[dt][2] * inv_sum1, o_acc[dt][3] * inv_sum1);
    }
  }
}

void flash_attn(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out, int batch, int heads,
                int sq, int sk, int head_dim, cudaStream_t s) {
  // DiT joint (D=128, sk up to ~4608) uses Tensor-Core MMA FlashAttention-2;
  // VAE spatial (D=384, heads=1) uses the general shared-memory online softmax path.
  if (head_dim == 128) {
    dim3 grid((sq + kImgFaBr - 1) / kImgFaBr, heads, batch);
    flash_attn_mma_128_k<<<grid, kImgFaThreads, 0, s>>>(q, k, v, out, sq, sk, heads);
  } else if (head_dim == 384) {
    launch_flash<384, 8>(q, k, v, out, batch, heads, heads, sq, sk, false, s);
  } else {
    throw std::runtime_error("flash_attn: unsupported head_dim " + std::to_string(head_dim));
  }
}

void gqa_causal_attn(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out, int batch,
                     int hq, int hkv, int sq, int sk, int head_dim, cudaStream_t s) {
  if (head_dim != 128)
    throw std::runtime_error("gqa_causal_attn: expected head_dim 128");
  launch_flash<128, 16>(q, k, v, out, batch, hq, hkv, sq, sk, true, s);
}

// ---------------- VAE 2D convs ---------------------------------------------

__global__ void conv3x3_k(const Bf16* __restrict__ in, const Bf16* __restrict__ weight,
                          const Bf16* __restrict__ bias, Bf16* __restrict__ out, int n,
                          int ci, int co, int h, int width) {
  // One thread per output voxel.
  const size_t total = (size_t)n * co * h * width;
  size_t o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= total) return;
  const int ox = o % width;
  const int oy = (o / width) % h;
  const int oc = (o / ((size_t)width * h)) % co;
  const int nn = o / ((size_t)width * h * co);
  float acc = bf(bias[oc]);
  for (int ic = 0; ic < ci; ++ic)
    for (int ky = 0; ky < 3; ++ky) {
      const int iy = oy + ky - 1;
      if (iy < 0 || iy >= h) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int ix = ox + kx - 1;
        if (ix < 0 || ix >= width) continue;
        acc += bf(in[((size_t)nn * ci + ic) * h * width + iy * width + ix]) *
               bf(weight[(((size_t)oc * ci + ic) * 3 + ky) * 3 + kx]);
      }
    }
  out[o] = __float2bfloat16(acc);
}
void conv2d_3x3(const Bf16* in, const Bf16* weight, const Bf16* bias, Bf16* out, int n,
                int ci, int co, int h, int width, cudaStream_t s) {
  const size_t total = (size_t)n * co * h * width;
  conv3x3_k<<<(total + kBlock - 1) / kBlock, kBlock, 0, s>>>(in, weight, bias, out, n, ci, co,
                                                              h, width);
}

// Tiled NCHW 3x3 im2col: writes col[ci*9, th*w] row-major (= col-major [th*w, ci*9])
// for output rows y in [y0, y0 + th). Coalesced writes along pixel index p = ty*w + tx.
__global__ void im2col_3x3_strip_k(const Bf16* __restrict__ in, Bf16* __restrict__ col,
                                   int ci, int h, int w, int y0, int th) {
  const int m = th * w;
  const int k = ci * 9;
  const size_t total = static_cast<size_t>(k) * m;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int p = static_cast<int>(idx % m);
    const int col_row = static_cast<int>(idx / m);
    const int tx = p % w;
    const int ty = p / w;
    const int ic = col_row / 9;
    const int rem = col_row % 9;
    const int ky = rem / 3;
    const int kx = rem % 3;
    const int iy = y0 + ty + ky - 1;
    const int ix = tx + kx - 1;
    Bf16 val = __float2bfloat16(0.0f);
    if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
      val = __ldg(in + ((static_cast<size_t>(ic) * h + iy) * w + ix));
    }
    col[idx] = val;
  }
}

__global__ void add_bias_nchw_k(Bf16* __restrict__ out, const Bf16* __restrict__ bias,
                                int co, int hw) {
  const size_t total = static_cast<size_t>(co) * hw;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int oc = static_cast<int>(idx / hw);
    out[idx] = __float2bfloat16(bf(out[idx]) + bf(__ldg(bias + oc)));
  }
}

void conv2d_3x3_cublas(CudaRuntime& rt, const Bf16* in, const Bf16* weight,
                       const Bf16* bias, Bf16* out, int ci, int co, int h, int width) {
  const int hw = h * width;
  const int k = ci * 9;
  // Cap persistent im2col scratch at 128 MiB (64M bf16 elements).
  constexpr size_t kMaxScratchElems = 64ULL << 20;
  const size_t elems_per_row = static_cast<size_t>(k) * width;
  const int tile_h = std::max(
      1, std::min(h, static_cast<int>(kMaxScratchElems / std::max<size_t>(1, elems_per_row))));
  Bf16* col = rt.ensure_scratch(static_cast<size_t>(k) * tile_h * width);

  for (int y0 = 0; y0 < h; y0 += tile_h) {
    const int th = std::min(tile_h, h - y0);
    const int m = th * width;
    const size_t total = static_cast<size_t>(k) * m;
    const int blocks =
        static_cast<int>(std::min<size_t>((total + kBlock - 1) / kBlock, 65535));
    im2col_3x3_strip_k<<<blocks, kBlock, 0, rt.stream>>>(in, col, ci, h, width, y0, th);
    // Col-major: out_strip[m, co] (ld=hw) = col[m, k] (ld=m) * weight[k, co] (ld=k).
    gemm_col_bf16(rt, col, m, weight, k, out + static_cast<size_t>(y0) * width, hw, m, co, k);
  }
  if (bias) {
    const size_t total = static_cast<size_t>(co) * hw;
    const int blocks =
        static_cast<int>(std::min<size_t>((total + kBlock - 1) / kBlock, 65535));
    add_bias_nchw_k<<<blocks, kBlock, 0, rt.stream>>>(out, bias, co, hw);
  }
}

void conv2d_1x1_cublas(CudaRuntime& rt, const Bf16* in, const Bf16* weight,
                       const Bf16* bias, Bf16* out, int ci, int co, int hw) {
  // Col-major: out[hw, co] (ld=hw) = in[hw, ci] (ld=hw) * weight[ci, co] (ld=ci).
  gemm_col_bf16(rt, in, hw, weight, ci, out, hw, hw, co, ci);
  if (bias) {
    const size_t total = static_cast<size_t>(co) * hw;
    const int blocks =
        static_cast<int>(std::min<size_t>((total + kBlock - 1) / kBlock, 65535));
    add_bias_nchw_k<<<blocks, kBlock, 0, rt.stream>>>(out, bias, co, hw);
  }
}

// 1x1 convolution over an NCHW tensor. One block per (output channel, spatial
// pixel); threads reduce over input channels. Input layout is [n, ci, hw], so
// channel c for pixel p lives at c*hw + p. One block per (pixel, out channel).
__global__ void conv1x1_k(const Bf16* __restrict__ in, const Bf16* __restrict__ weight,
                          const Bf16* __restrict__ bias, Bf16* __restrict__ out, int n,
                          int ci, int co, int hw) {
  const int oc = blockIdx.x;
  const size_t pixel = blockIdx.y;  // flat over n*hw
  const Bf16* wr = weight + (size_t)oc * ci;
  // Only lanes that own an input channel accumulate; idle lanes stay zero so
  // the warp reduction does not double-count the bias below.
  float acc = 0.0f;
  for (int c = threadIdx.x; c < ci; c += blockDim.x)
    acc += bf(in[(size_t)c * hw + pixel]) * bf(wr[c]);
  const int nwarps = blockDim.x >> 5;
  __shared__ float partials[8];  // kBlock=256 -> at most 8 warps
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) partials[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    acc = lane < nwarps ? partials[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) out[(size_t)oc * hw + pixel] =
                       __float2bfloat16(acc + bf(bias[oc]));
  }
}
void conv2d_1x1(const Bf16* in, const Bf16* weight, const Bf16* bias, Bf16* out, int n,
                int ci, int co, int hw, cudaStream_t s) {
  dim3 grid(co, n * hw);
  conv1x1_k<<<grid, kBlock, 32 * sizeof(float), s>>>(in, weight, bias, out, n, ci, co, hw);
}

__global__ void upsample2x_k(const Bf16* in, Bf16* out, int n, int c, int h, int w) {
  const size_t total = (size_t)n * c * h * w;
  size_t o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= total) return;
  const int x = o % w, y = (o / w) % h, ch = (o / ((size_t)w * h)) % c,
            nn = o / ((size_t)w * h * c);
  const int sx = x / 2, sy = y / 2;  // nearest-exact at integer 2x
  out[o] = in[(((size_t)nn * c + ch) * (h / 2) + sy) * (w / 2) + sx];
}
void upsample_nearest_2x(const Bf16* in, Bf16* out, int n, int c, int h, int w,
                         cudaStream_t s) {
  const size_t total = (size_t)n * c * h * w;
  upsample2x_k<<<(total + kBlock - 1) / kBlock, kBlock, 0, s>>>(in, out, n, c, h, w);
}

__global__ void upsample2x_fp32_k(const Bf16* in, Bf16* out, int n, int c, int h, int w) {
  const size_t total = (size_t)n * c * h * w;
  size_t o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= total) return;
  const int x = o % w, y = (o / w) % h, ch = (o / ((size_t)w * h)) % c,
            nn = o / ((size_t)w * h * c);
  const int sx = x / 2, sy = y / 2;
  float v = bf(in[(((size_t)nn * c + ch) * (h / 2) + sy) * (w / 2) + sx]);
  out[o] = __float2bfloat16(v);
}
void upsample_nearest_2x_fp32(const Bf16* in, Bf16* out, int n, int c, int h, int w,
                              cudaStream_t s) {
  const size_t total = (size_t)n * c * h * w;
  upsample2x_fp32_k<<<(total + kBlock - 1) / kBlock, kBlock, 0, s>>>(in, out, n, c, h, w);
}

// ---------------- Philox Box-Muller ----------------------------------------
// Philox4x32-10 (Salmon et al.), keyed by a 64-bit seed. Produces four uint32
// per round; pairs feed the ATen normal Box-Muller: u1 = 1 - u0_uni,
// z0 = sqrt(-2 ln u1) cos(2 pi u2), z1 = ... sin(...).
__device__ __forceinline__ void philox4x32_round(uint32_t ctr[4], uint32_t key[2]) {
  const uint64_t M0 = 0xD2511F53CD2511F53ULL, M1 = 0xCD9E8D5735271347ULL;
  uint64_t p0 = (uint64_t)M0 * ctr[0];
  uint64_t p1 = (uint64_t)M1 * ctr[2];
  uint32_t lo0 = (uint32_t)p0, hi0 = p0 >> 32;
  uint32_t lo1 = (uint32_t)p1, hi1 = p1 >> 32;
  ctr[0] = hi1 ^ ctr[1] ^ key[0];
  ctr[1] = lo1;
  ctr[2] = hi0 ^ ctr[3] ^ key[1];
  ctr[3] = lo0;
  key[0] += 0x9E3779B9u;
  key[1] += 0xBB67AE85u;
}
__device__ __forceinline__ void philox4x32(uint64_t seed, uint64_t ctr_full,
                                           uint32_t out[4]) {
  uint32_t ctr[4] = {(uint32_t)ctr_full, (uint32_t)(ctr_full >> 32), 0, 0};
  uint32_t key[2] = {(uint32_t)seed, (uint32_t)(seed >> 32)};
#pragma unroll
  for (int r = 0; r < 10; ++r) philox4x32_round(ctr, key);
  out[0] = ctr[0]; out[1] = ctr[1]; out[2] = ctr[2]; out[3] = ctr[3];
}
__global__ void randn_philox_k(Bf16* out, uint64_t seed, size_t n) {
  // Each thread group consumes Philox 4-packs; two uniforms -> two normals.
  const size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t packs = (n + 1) / 2;           // one normal pair per two outputs
  const size_t pid = gid;
  if (pid >= packs) return;
  // Two Philox 4-packs give the four uniforms needed for one Box-Muller pair;
  // element order follows a flat row-major counter over the allocation.
  uint32_t a[4], b[4];
  philox4x32(seed, pid * 2, a);
  philox4x32(seed, pid * 2 + 1, b);
  auto uni = [](uint32_t u) { return (u >> 8) * (1.0f / 16777216.0f) + (1.0f / 33554432.0f); };
  const float u0 = uni(a[0]), u2 = uni(a[1]);
  const float u1 = 1.0f - u0;
  const float radius = sqrtf(-2.0f * logf(u1));
  const float z0 = radius * cosf(6.283185307179586f * u2);
  const float z1 = radius * sinf(6.283185307179586f * u2);
  if (pid * 2 < n) out[pid * 2] = __float2bfloat16(z0);
  if (pid * 2 + 1 < n) out[pid * 2 + 1] = __float2bfloat16(z1);
  (void)b;
}
void randn_bf16_philox(Bf16* out, uint64_t seed, size_t n, cudaStream_t s) {
  const size_t packs = (n + 1) / 2;
  randn_philox_k<<<(packs + kBlock - 1) / kBlock, kBlock, 0, s>>>(out, seed, n);
}

// ---------------- CFG / latent helpers ------------------------------------

__global__ void cfg_k(Bf16* out, const Bf16* cond, const Bf16* neg, float scale,
                      int features) {
  const int row = blockIdx.x;
  extern __shared__ float smem[];
  float* cn = smem;
  float* nn = cn + blockDim.x;
  // Per-token L2 norms over the feature dimension via block reduction.
  float cacc = 0.0f, nacc = 0.0f;
  for (int i = threadIdx.x; i < features; i += blockDim.x) {
    float c = bf(cond[(size_t)row * features + i]);
    float g = bf(neg[(size_t)row * features + i]);
    float comb = g + scale * (c - g);
    out[(size_t)row * features + i] = __float2bfloat16(comb);
    cacc += c * c;
    nacc += comb * comb;
  }
  __shared__ float red[32];
  const float cnorm = sqrtf(block_sum(cacc, red));
  const float nnorm = sqrtf(block_sum(nacc, red));
  const float ratio = cnorm / fmaxf(nnorm, 1e-30f);
  for (int i = threadIdx.x; i < features; i += blockDim.x) {
    const size_t idx = (size_t)row * features + i;
    out[idx] = __float2bfloat16(bf(out[idx]) * ratio);
  }
}
void cfg_combine(Bf16* out, const Bf16* cond, const Bf16* neg, float scale, int tokens,
                 int features, cudaStream_t s) {
  cfg_k<<<tokens, kBlock, 2 * kBlock * sizeof(float) + 32 * sizeof(float), s>>>(
      out, cond, neg, scale, features);
}

__global__ void denorm_k(Bf16* z, const Bf16* lat, const float* mean,
                         const float* inv_std, int hw) {
  const int c = blockIdx.x;
  const size_t base = (size_t)c * hw;
  const float m = mean[c], istd = inv_std[c];
  for (size_t i = threadIdx.x; i < (size_t)hw; i += blockDim.x)
    z[base + i] = __float2bfloat16(bf(lat[base + i]) * istd + m);
}
void denorm_latents(Bf16* z, const Bf16* lat, const float* mean, const float* inv_std,
                    int hw, cudaStream_t s) {
  denorm_k<<<16, kBlock, 0, s>>>(z, lat, mean, inv_std, hw);
}

__global__ void clamp_k(Bf16* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = fminf(1.0f, fmaxf(-1.0f, bf(x[i])));
    x[i] = __float2bfloat16(v);
  }
}
void clamp_n1p1(Bf16* x, int n, cudaStream_t s) {
  clamp_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(x, n);
}

__global__ void euler_k(Bf16* sample, const Bf16* velocity, float dt, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = bf(sample[i]) + dt * bf(velocity[i]);
    sample[i] = __float2bfloat16(v);
  }
}
void euler_step_bf16(Bf16* sample, const Bf16* velocity, float dt, int n,
                     cudaStream_t s) {
  euler_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(sample, velocity, dt, n);
}

__global__ void euler_f32_k(float* sample, const float* velocity, float dt, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) sample[i] = sample[i] + dt * velocity[i];
}
void euler_f32(float* sample, const float* velocity, float dt, int n, cudaStream_t s) {
  euler_f32_k<<<(n + kBlock - 1) / kBlock, kBlock, 0, s>>>(sample, velocity, dt, n);
}

__global__ void bias_bcast_k(Bf16* out, const Bf16* bias, int rows, int cols) {
  const size_t total = static_cast<size_t>(rows) * cols;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int col = static_cast<int>(idx % cols);
    out[idx] = __float2bfloat16(bf(out[idx]) + bf(__ldg(bias + col)));
  }
}
void bias_broadcast(Bf16* out, const Bf16* bias, int rows, int cols, cudaStream_t s) {
  const size_t total = static_cast<size_t>(rows) * cols;
  const int blocks =
      static_cast<int>(std::min<size_t>((total + kBlock - 1) / kBlock, 65535));
  bias_bcast_k<<<blocks, kBlock, 0, s>>>(out, bias, rows, cols);
}

// High-bandwidth SM90 m=1 BF16 GEMV + optional bias:
// 1 warp per output row, 4 warps/block, __ldcs weight streaming, bit-shift
// BF16->FP32 unpack, 2-way ILP FMA, __launch_bounds__(128, 8).
__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__global__ void __launch_bounds__(128, 8)
gemv_bf16_m1_k(const Bf16* __restrict__ w, const Bf16* __restrict__ x,
               const Bf16* __restrict__ bias, Bf16* __restrict__ out, int n, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;
  constexpr int kStr = 32 * 8;
  float a0 = 0.0f, a1 = 0.0f;
  int i = lane * 8;
  const int group_end = k - (3 * kStr + 8);
  for (; i <= group_end; i += 4 * kStr) {
    uint4 wv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) wv[u] = __ldcs(reinterpret_cast<const uint4*>(wr + i + u * kStr));
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + i + u * kStr));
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
  for (; i + 8 <= k; i += kStr) {
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + i));
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + i));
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
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias) acc += bf(__ldg(bias + row));
    out[row] = __float2bfloat16(acc);
  }
}

void gemv_bf16_m1(const Bf16* w, const Bf16* x, const Bf16* bias, Bf16* out,
                  int n, int k, cudaStream_t s) {
  const int blocks = (n + 3) / 4;
  gemv_bf16_m1_k<<<blocks, 128, 0, s>>>(w, x, bias, out, n, k);
}

__global__ void bf16_amax_u32_k(const Bf16* __restrict__ src,
                                uint32_t* __restrict__ amax_u32, size_t numel) {
  __shared__ float smem[8];  // kBlock == 256 -> 8 warps
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  float local_max = 0.0f;
  const size_t vec_n = numel >> 3;
  const uint4* sv = reinterpret_cast<const uint4*>(src);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < vec_n;
       i += stride) {
    const uint4 v = sv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  const size_t tail_base = vec_n << 3;
  for (size_t i = tail_base + static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
       i < numel; i += stride) {
    local_max = fmaxf(local_max, fabsf(bf(src[i])));
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0 && v > 0.0f) {
      if (!isfinite(v)) v = 65504.0f;
      atomicMax(amax_u32, __float_as_uint(v));
    }
  }
}

__global__ void bf16_to_fp8_quant_vec_k(const Bf16* __restrict__ src,
                                        uint8_t* __restrict__ dst,
                                        const uint32_t* __restrict__ amax_u32,
                                        float* __restrict__ scale_out,
                                        size_t vec_n) {
  constexpr float kFp8Max = 448.0f;
  const float raw_amax = __uint_as_float(*amax_u32);
  const float safe_amax = (raw_amax > 0.0f) ? fmaxf(raw_amax, 1e-12f) : 0.0f;
  const float scale = (safe_amax > 0.0f) ? (safe_amax / kFp8Max) : 1.0f;
  const float inv_scale = (safe_amax > 0.0f) ? (kFp8Max / safe_amax) : 0.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *scale_out = scale;
  }

  const uint4* sv = reinterpret_cast<const uint4*>(src);
  uint2* dv = reinterpret_cast<uint2*>(dst);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vec_n; i += stride) {
    const uint4 v = sv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    const float2 f0 = bf16x2_to_f32x2_fast(u[0]);
    const float2 f1 = bf16x2_to_f32x2_fast(u[1]);
    const float2 f2 = bf16x2_to_f32x2_fast(u[2]);
    const float2 f3 = bf16x2_to_f32x2_fast(u[3]);
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    uint2 out_v;
    out_v.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out_v.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    dv[i] = out_v;
  }
}

__global__ void bf16_to_fp8_quant_scalar_k(const Bf16* __restrict__ src,
                                           uint8_t* __restrict__ dst,
                                           const uint32_t* __restrict__ amax_u32,
                                           float* __restrict__ scale_out,
                                           size_t numel) {
  constexpr float kFp8Max = 448.0f;
  const float raw_amax = __uint_as_float(*amax_u32);
  const float safe_amax = (raw_amax > 0.0f) ? fmaxf(raw_amax, 1e-12f) : 0.0f;
  const float scale = (safe_amax > 0.0f) ? (safe_amax / kFp8Max) : 1.0f;
  const float inv_scale = (safe_amax > 0.0f) ? (kFp8Max / safe_amax) : 0.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *scale_out = scale;
  }
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    dst[i] = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(bf(src[i]) * inv_scale, __NV_SATFINITE, __NV_E4M3));
  }
}

// Single-block fused amax + FP8 quantize for small tensors (e.g. text stream):
// zero cudaMemsetAsync, zero atomicMax, L2-resident second pass.
__global__ void bf16_to_fp8_small_k(const Bf16* __restrict__ src,
                                    uint8_t* __restrict__ dst,
                                    float* __restrict__ scale_out, size_t vec_n) {
  __shared__ float smem[16];  // 512 threads = 16 warps
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const uint4* sv = reinterpret_cast<const uint4*>(src);
  float local_max = 0.0f;
  for (size_t i = tid; i < vec_n; i += blockDim.x) {
    const uint4 v = sv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = bf16x2_to_f32x2_fast(u[e]);
      local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0) {
      if (!isfinite(v)) v = 65504.0f;
      smem[0] = v;
    }
  }
  __syncthreads();
  constexpr float kFp8Max = 448.0f;
  const float raw_amax = smem[0];
  const float safe_amax = (raw_amax > 0.0f) ? fmaxf(raw_amax, 1e-12f) : 0.0f;
  const float scale = (safe_amax > 0.0f) ? (safe_amax / kFp8Max) : 1.0f;
  const float inv_scale = (safe_amax > 0.0f) ? (kFp8Max / safe_amax) : 0.0f;
  if (tid == 0) *scale_out = scale;

  uint2* dv = reinterpret_cast<uint2*>(dst);
  for (size_t i = tid; i < vec_n; i += blockDim.x) {
    const uint4 v = sv[i];
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
    const float2 f0 = bf16x2_to_f32x2_fast(u[0]);
    const float2 f1 = bf16x2_to_f32x2_fast(u[1]);
    const float2 f2 = bf16x2_to_f32x2_fast(u[2]);
    const float2 f3 = bf16x2_to_f32x2_fast(u[3]);
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
    uint2 out_v;
    out_v.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out_v.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    dv[i] = out_v;
  }
}

void quantize_bf16_to_fp8_from_amax(const Bf16* src, uint8_t* dst_fp8, float* scale_out,
                                    const uint32_t* amax_u32, size_t numel, cudaStream_t s) {
  if ((numel & 7u) == 0) {
    const size_t vec_n = numel >> 3;
    const int q_blocks = static_cast<int>(
        std::min<size_t>(std::max<size_t>(1, (vec_n + kBlock - 1) / kBlock), 512));
    bf16_to_fp8_quant_vec_k<<<q_blocks, kBlock, 0, s>>>(
        src, dst_fp8, amax_u32, scale_out, vec_n);
  } else {
    const int q_blocks = static_cast<int>(
        std::min<size_t>(std::max<size_t>(1, (numel + kBlock - 1) / kBlock), 512));
    bf16_to_fp8_quant_scalar_k<<<q_blocks, kBlock, 0, s>>>(
        src, dst_fp8, amax_u32, scale_out, numel);
  }
}

void quantize_bf16_to_fp8(const Bf16* src, uint8_t* dst_fp8, float* scale_out,
                          uint32_t* amax_u32_scratch, size_t numel, cudaStream_t s) {
  if ((numel & 7u) == 0 && numel <= 524288u) {
    bf16_to_fp8_small_k<<<1, 512, 0, s>>>(src, dst_fp8, scale_out, numel >> 3);
    return;
  }
  IMG_CUDA_CHECK(cudaMemsetAsync(amax_u32_scratch, 0, sizeof(uint32_t), s));
  const size_t vec_n = numel >> 3;
  const int amax_blocks = static_cast<int>(
      std::min<size_t>(std::max<size_t>(1, (vec_n + kBlock - 1) / kBlock), 256));
  bf16_amax_u32_k<<<amax_blocks, kBlock, 0, s>>>(src, amax_u32_scratch, numel);
  quantize_bf16_to_fp8_from_amax(src, dst_fp8, scale_out, amax_u32_scratch, numel, s);
}

__global__ void gather_k(const Bf16* table, const int* ids, Bf16* out, int dim) {
  const int row = blockIdx.y;
  const Bf16* src = table + (size_t)ids[row] * dim;
  Bf16* dst = out + (size_t)row * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
}
void gather_rows(const Bf16* table, const int* ids, Bf16* out, int rows, int dim,
                 cudaStream_t s) {
  dim3 grid(1, rows);
  gather_k<<<grid, kBlock, 0, s>>>(table, ids, out, dim);
}

__global__ void split_qkv_k(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v, int c, int hw) {
  // One thread per output element of one part; total n*c*hw per destination.
  const int part = blockIdx.z;
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)c * hw) return;
  const int ch = idx / hw, pix = idx % hw;
  const Bf16 val = qkv[((size_t)part * c + ch) * hw + pix];
  Bf16* dst = part == 0 ? q : part == 1 ? k : v;
  dst[idx] = val;
}
void split_qkv_nchw(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v, int n, int c, int hw,
                    cudaStream_t s) {
  dim3 grid(((size_t)c * hw + kBlock - 1) / kBlock, 1, 3);
  split_qkv_k<<<grid, kBlock, 0, s>>>(qkv, q, k, v, c, hw);
}

__global__ void nchw_tokens_k(const Bf16* src, Bf16* dst, int c, int hw, bool to_tokens) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)c * hw) return;
  const int ch = i / hw, pix = i % hw;
  if (to_tokens)
    dst[(size_t)pix * c + ch] = src[(size_t)ch * hw + pix];
  else
    dst[(size_t)ch * hw + pix] = src[(size_t)pix * c + ch];
}
void nchw_to_tokens(const Bf16* nchw, Bf16* tokens, int c, int hw, cudaStream_t s) {
  nchw_tokens_k<<<((size_t)c * hw + kBlock - 1) / kBlock, kBlock, 0, s>>>(nchw, tokens, c,
                                                                           hw, true);
}
void tokens_to_nchw(const Bf16* tokens, Bf16* nchw, int c, int hw, cudaStream_t s) {
  nchw_tokens_k<<<((size_t)c * hw + kBlock - 1) / kBlock, kBlock, 0, s>>>(tokens, nchw, c,
                                                                           hw, false);
}

}  // namespace umminfer::image
