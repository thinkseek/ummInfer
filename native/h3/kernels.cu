// SPDX-License-Identifier: Apache-2.0
#include "kernels.hpp"

#include <curand_kernel.h>
#include <math.h>

#include <algorithm>
#include <type_traits>

namespace umminfer::h3 {
namespace {

__device__ float block_sum(float v) {
  __shared__ float warp_sums[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, off);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffff, v, off);
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

__device__ float block_max(float v) {
  __shared__ float warp_maxs[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  if (lane == 0) warp_maxs[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_maxs[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

}  // namespace

// ---- bias / residual / casts --------------------------------------------
__global__ void bias_add_k(Bf16* y, const Bf16* bias, int rows, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * dim)
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) +
                              __bfloat162float(bias[idx % dim]));
}
void bias_add_bf16(Bf16* y, const Bf16* bias, int rows, int dim,
                   cudaStream_t s) {
  bias_add_k<<<(rows * dim + 255) / 256, 256, 0, s>>>(y, bias, rows, dim);
}

__global__ void bias_add_f32_k(float* y, const float* bias, int rows,
                               int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * dim) y[idx] += bias[idx % dim];
}
void bias_add_f32(float* y, const float* bias, int rows, int dim,
                  cudaStream_t s) {
  bias_add_f32_k<<<(rows * dim + 255) / 256, 256, 0, s>>>(y, bias, rows, dim);
}

__global__ void add_res_k(Bf16* y, const Bf16* r, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2bfloat16(__bfloat162float(y[i]) + __bfloat162float(r[i]));
}
void add_residual_bf16(Bf16* y, const Bf16* r, int n, cudaStream_t s) {
  add_res_k<<<(n + 255) / 256, 256, 0, s>>>(y, r, n);
}

__global__ void f32_bf16_k(const float* src, Bf16* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}
void f32_to_bf16(const float* src, Bf16* dst, int n, cudaStream_t s) {
  f32_bf16_k<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

__global__ void bf16_f32_k(const Bf16* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}
void bf16_to_f32(const Bf16* src, float* dst, int n, cudaStream_t s) {
  bf16_f32_k<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

// ---- FP8 per-tensor quantization -----------------------------------------
constexpr float kFp8Max = 448.0f;

template <typename T>
__global__ void max_abs_k(const T* x, float* partial, int n) {
  float local = 0.0f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    float v;
    if constexpr (std::is_same_v<T, float>)
      v = x[i];
    else
      v = __bfloat162float(x[i]);
    local = fmaxf(local, fabsf(v));
  }
  float m = block_max(local);
  if (threadIdx.x == 0) partial[blockIdx.x] = m;
}

__global__ void max_abs_bf16_vec2_k(const __nv_bfloat162* __restrict__ x,
                                    float* partial, int n2) {
  float local = 0.0f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n2; i += gridDim.x * 256) {
    float2 f = __bfloat1622float2(x[i]);
    local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  float m = block_max(local);
  if (threadIdx.x == 0) partial[blockIdx.x] = m;
}

__global__ void finalize_scale_k(const float* partial, float* scale_out,
                                 int blocks) {
  float m = 0.0f;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x)
    m = fmaxf(m, partial[i]);
  for (int off = 16; off > 0; off >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
  if (threadIdx.x == 0) *scale_out = fmaxf(m / kFp8Max, 1e-12f);
}

__global__ void quant_f32_k(const float* src, Fp8* dst, const float* scale,
                            int n) {
  const float inv = 1.0f / (*scale);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    __nv_fp8_storage_t q =
        __nv_cvt_float_to_fp8(src[i] * inv, __NV_SATFINITE, __NV_E4M3);
    dst[i] = *reinterpret_cast<Fp8*>(&q);
  }
}

__global__ void quant_bf16_k(const Bf16* src, Fp8* dst, const float* scale,
                             int n) {
  const float inv = 1.0f / (*scale);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(
        __bfloat162float(src[i]) * inv, __NV_SATFINITE, __NV_E4M3);
    dst[i] = *reinterpret_cast<Fp8*>(&q);
  }
}

// Vectorized 2-element BF16 -> FP8 quantize + inline zero-padding of rows
// [rows, rows_pad).
__global__ void quant_bf16_padded_vec2_k(const __nv_bfloat162* __restrict__ src,
                                         __nv_fp8x2_e4m3* __restrict__ dst,
                                         const float* __restrict__ scale,
                                         int n_valid2, int n_total2) {
  const float inv = 1.0f / (*scale);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_total2) return;
  if (i < n_valid2) {
    float2 f = __bfloat1622float2(src[i]);
    f.x *= inv;
    f.y *= inv;
    __nv_fp8x2_storage_t q =
        __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
    dst[i] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&q);
  } else {
    __nv_fp8x2_storage_t z = 0;
    dst[i] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&z);
  }
}

template <typename T>
static float quantize_impl(const T* src, Fp8* dst, float* scale_dev, int n,
                           cudaStream_t s) {
  const int blocks = std::min(256, std::max(1, (n + 255) / 256));
  float* partial = nullptr;
  H3_CUDA_CHECK(cudaMalloc(&partial, blocks * sizeof(float)));
  max_abs_k<T><<<blocks, 256, 0, s>>>(src, partial, n);
  finalize_scale_k<<<1, 32, 0, s>>>(partial, scale_dev, blocks);
  if constexpr (std::is_same_v<T, float>)
    quant_f32_k<<<(n + 255) / 256, 256, 0, s>>>(src, dst, scale_dev, n);
  else
    quant_bf16_k<<<(n + 255) / 256, 256, 0, s>>>(src, dst, scale_dev, n);
  float host_scale = 0.0f;
  H3_CUDA_CHECK(cudaMemcpyAsync(&host_scale, scale_dev, sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  H3_CUDA_CHECK(cudaStreamSynchronize(s));
  H3_CUDA_CHECK(cudaFree(partial));
  return host_scale;
}

float quantize_fp8_per_tensor(const float* src, Fp8* dst, float* scale_dev,
                              int n, cudaStream_t s) {
  return quantize_impl(src, dst, scale_dev, n, s);
}
float quantize_fp8_per_tensor_bf16(const Bf16* src, Fp8* dst,
                                   float* scale_dev, int n, cudaStream_t s) {
  return quantize_impl(src, dst, scale_dev, n, s);
}

void quantize_fp8_per_tensor_bf16_async(const Bf16* src, Fp8* dst,
                                        float* partial_buf, float* scale_dev,
                                        int rows, int rows_pad, int cols,
                                        cudaStream_t s) {
  const int n_valid2 = (rows * cols) / 2;
  const int n_total2 = (rows_pad * cols) / 2;
  const int blocks = std::min(256, std::max(1, (n_valid2 + 255) / 256));
  max_abs_bf16_vec2_k<<<blocks, 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(src), partial_buf, n_valid2);
  finalize_scale_k<<<1, 32, 0, s>>>(partial_buf, scale_dev, blocks);
  quant_bf16_padded_vec2_k<<<(n_total2 + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(src),
      reinterpret_cast<__nv_fp8x2_e4m3*>(dst), scale_dev, n_valid2, n_total2);
}

// ---- activations ----------------------------------------------------------
__global__ void silu_k(Bf16* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
  }
}
void silu_inplace_bf16(Bf16* x, int n, cudaStream_t s) {
  silu_k<<<(n + 255) / 256, 256, 0, s>>>(x, n);
}

__global__ void silu_f32_k(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    x[i] = v / (1.0f + expf(-v));
  }
}
void silu_inplace_f32(float* x, int n, cudaStream_t s) {
  silu_f32_k<<<(n + 255) / 256, 256, 0, s>>>(x, n);
}

__global__ void silu_mul_k(Bf16* out, const Bf16* gate, const Bf16* up,
                           int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = __bfloat162float(gate[i]);
    float act = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(act * __bfloat162float(up[i]));
  }
}
void silu_mul_bf16(Bf16* out, const Bf16* gate, const Bf16* up, int n,
                   cudaStream_t s) {
  silu_mul_k<<<(n + 255) / 256, 256, 0, s>>>(out, gate, up, n);
}

// Vectorized Diffusers SwiGLU over row-major fused [rows, 2 * ffn_dim].
__global__ void swiglu_fused_vec2_k(__nv_bfloat162* __restrict__ out,
                                    const __nv_bfloat162* __restrict__ fused,
                                    int rows, int ffn_dim2) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * ffn_dim2;
  if (idx >= total) return;
  int row = idx / ffn_dim2;
  int j = idx % ffn_dim2;
  size_t base = static_cast<size_t>(row) * (2 * ffn_dim2);
  float2 up = __bfloat1622float2(fused[base + j]);
  float2 gt = __bfloat1622float2(fused[base + ffn_dim2 + j]);
  float2 res;
  res.x = up.x * (gt.x / (1.0f + expf(-gt.x)));
  res.y = up.y * (gt.y / (1.0f + expf(-gt.y)));
  out[idx] = __float22bfloat162_rn(res);
}
void swiglu_fused_bf16(Bf16* out, const Bf16* fused, int rows, int ffn_dim,
                       cudaStream_t s) {
  int ffn_dim2 = ffn_dim / 2;
  int total = rows * ffn_dim2;
  swiglu_fused_vec2_k<<<(total + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<__nv_bfloat162*>(out),
      reinterpret_cast<const __nv_bfloat162*>(fused), rows, ffn_dim2);
}

// ---- norms ----------------------------------------------------------------
template <bool CastBeforeGamma>
__global__ void rms_norm_k(const Bf16* x, const Bf16* w, Bf16* out, int dim,
                           float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = __bfloat162float(x[off + i]);
    sum += v * v;
  }
  float total = block_sum(sum);
  __shared__ float scale;
  if (threadIdx.x == 0) scale = rsqrtf(total / dim + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float normed = __bfloat162float(x[off + i]) * scale;
    if constexpr (CastBeforeGamma) {
      normed = __bfloat162float(__float2bfloat16(normed));
    }
    float v = w ? normed * __bfloat162float(w[i]) : normed;
    out[off + i] = __float2bfloat16(v);
  }
}
void rms_norm_bf16(const Bf16* x, const Bf16* w, Bf16* out, int rows, int dim,
                   float eps, cudaStream_t s) {
  rms_norm_k<true><<<rows, 256, 0, s>>>(x, w, out, dim, eps);
}
void rms_norm_f32mul_bf16(const Bf16* x, const Bf16* w, Bf16* out, int rows,
                          int dim, float eps, cudaStream_t s) {
  rms_norm_k<false><<<rows, 256, 0, s>>>(x, w, out, dim, eps);
}
void rms_norm_noaffine_bf16(const Bf16* x, Bf16* out, int rows, int dim,
                            float eps, cudaStream_t s) {
  rms_norm_k<false><<<rows, 256, 0, s>>>(x, nullptr, out, dim, eps);
}

__global__ void rms_norm_f32_to_bf16_k(const float* x, const float* w,
                                       Bf16* out, int dim, float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = x[off + i];
    sum += v * v;
  }
  float total = block_sum(sum);
  __shared__ float scale;
  if (threadIdx.x == 0) scale = rsqrtf(total / dim + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = x[off + i] * scale;
    if (w) v *= w[i];
    out[off + i] = __float2bfloat16(v);
  }
}
void rms_norm_f32_to_bf16(const float* x, const float* w, Bf16* out, int rows,
                          int dim, float eps, cudaStream_t s) {
  rms_norm_f32_to_bf16_k<<<rows, 256, 0, s>>>(x, w, out, dim, eps);
}

__global__ void layer_norm_f32_k(const float* x, const float* w,
                                 const float* bias, float* out, int dim,
                                 float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim;
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[off + i];
  float mean = block_sum(s) / dim;
  __syncthreads();
  float vs = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float d = x[off + i] - mean;
    vs += d * d;
  }
  float var = block_sum(vs) / dim;
  __shared__ float inv;
  if (threadIdx.x == 0) inv = rsqrtf(var + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (x[off + i] - mean) * inv;
    out[off + i] = v * w[i] + bias[i];
  }
}
void layer_norm_f32(const float* x, const float* w, const float* bias,
                    float* out, int rows, int dim, float eps, cudaStream_t s) {
  layer_norm_f32_k<<<rows, 256, 0, s>>>(x, w, bias, out, dim, eps);
}

// ---- Fused DiT Hopper kernels ---------------------------------------------
// Fused vectorized RMSNorm + AdaLN modulation (1 HBM pass instead of 2).
__global__ void rms_norm_adaln_chunk_vec2_k(
    const __nv_bfloat162* __restrict__ x, const __nv_bfloat162* __restrict__ w,
    const __nv_bfloat162* __restrict__ table, const int* __restrict__ indices,
    __nv_bfloat162* __restrict__ out, int dim2, int shift_c, int scale_c,
    float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim2;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
    float2 v = __bfloat1622float2(x[off + i]);
    sum += v.x * v.x + v.y * v.y;
  }
  float total = block_sum(sum);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / (2 * dim2) + eps);
  __syncthreads();

  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim2;
  const __nv_bfloat162* shift_p = table + tbase + static_cast<size_t>(shift_c) * dim2;
  const __nv_bfloat162* scale_p = table + tbase + static_cast<size_t>(scale_c) * dim2;

  for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
    float2 v = __bfloat1622float2(x[off + i]);
    float2 g = __bfloat1622float2(w[i]);
    float2 sh = __bfloat1622float2(shift_p[i]);
    float2 sc = __bfloat1622float2(scale_p[i]);
    float2 nrm;
    // Match PyTorch nn.RMSNorm(x) -> bf16, then bf16 * (1 + scale) + shift
    nrm.x = __bfloat162float(__float2bfloat16(v.x * inv_rms * g.x));
    nrm.y = __bfloat162float(__float2bfloat16(v.y * inv_rms * g.y));
    float2 res;
    res.x = nrm.x * (1.0f + sc.x) + sh.x;
    res.y = nrm.y * (1.0f + sc.y) + sh.y;
    out[off + i] = __float22bfloat162_rn(res);
  }
}

void rms_norm_adaln_chunk_bf16(const Bf16* x, const Bf16* w, const Bf16* table,
                               const int* indices, Bf16* out, int rows, int dim,
                               int shift_chunk, int scale_chunk, float eps,
                               cudaStream_t s) {
  rms_norm_adaln_chunk_vec2_k<<<rows, 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(x),
      reinterpret_cast<const __nv_bfloat162*>(w),
      reinterpret_cast<const __nv_bfloat162*>(table), indices,
      reinterpret_cast<__nv_bfloat162*>(out), dim / 2, shift_chunk, scale_chunk,
      eps);
}

// Helper: 1 warp (32 lanes) normalizes a 128-dim head in registers and applies
// pairwise RoPE over the first rotary_dim (96) channels.
__device__ __forceinline__ void warp_norm128_rope_store(
    const Bf16* __restrict__ src, Bf16* __restrict__ dst,
    const Bf16* __restrict__ norm_w, const float* __restrict__ cp,
    const float* __restrict__ sp, int rotary_dim, float eps, int lane) {
  // Each lane holds 4 elements at indices: lane, lane+32, lane+64, lane+96
  float v0 = __bfloat162float(src[lane]);
  float v1 = __bfloat162float(src[lane + 32]);
  float v2 = __bfloat162float(src[lane + 64]);
  float v3 = __bfloat162float(src[lane + 96]);

  float sum = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, off);
  const float inv = rsqrtf(sum * (1.0f / 128.0f) + eps);

  // Match PyTorch nn.RMSNorm BF16 rounding before RoPE
  v0 = __bfloat162float(__float2bfloat16(v0 * inv * __bfloat162float(norm_w[lane])));
  v1 = __bfloat162float(__float2bfloat16(v1 * inv * __bfloat162float(norm_w[lane + 32])));
  v2 = __bfloat162float(__float2bfloat16(v2 * inv * __bfloat162float(norm_w[lane + 64])));
  v3 = __bfloat162float(__float2bfloat16(v3 * inv * __bfloat162float(norm_w[lane + 96])));

  // rotary_dim = 96 -> half = 48.
  // Pairs: (0..31, 48..79) and (32..47, 80..95); pass-through: 96..127 (v3).
  // Use a tiny warp-local shared buffer [4 warps][128] for clean pairwise swap.
  __shared__ float sm[4][128];
  const int wid = threadIdx.x >> 5;
  sm[wid][lane] = v0;
  sm[wid][lane + 32] = v1;
  sm[wid][lane + 64] = v2;
  __syncwarp();

  const int half = rotary_dim / 2;  // 48
  // Handle h = lane (0..31) paired with h + 48 (48..79)
  {
    float a = sm[wid][lane];
    float b = sm[wid][lane + half];
    float c0 = cp[lane], s0 = sp[lane];
    float c1 = cp[lane + half], s1 = sp[lane + half];
    dst[lane] = __float2bfloat16(a * c0 - b * s0);
    dst[lane + half] = __float2bfloat16(b * c1 + a * s1);
  }
  // Handle h = 32 + lane (32..47) paired with h + 48 (80..95)
  if (lane < half - 32) {
    int h = 32 + lane;
    float a = sm[wid][h];
    float b = sm[wid][h + half];
    float c0 = cp[h], s0 = sp[h];
    float c1 = cp[h + half], s1 = sp[h + half];
    dst[h] = __float2bfloat16(a * c0 - b * s0);
    dst[h + half] = __float2bfloat16(b * c1 + a * s1);
  }
  // Pass-through channels 96..127
  dst[lane + 96] = __float2bfloat16(v3);
}

__global__ void qk_norm_rope_k(Bf16* __restrict__ q, Bf16* __restrict__ k,
                               const Bf16* __restrict__ norm_q,
                               const Bf16* __restrict__ norm_k,
                               const float* __restrict__ cos,
                               const float* __restrict__ sin, int rows,
                               int heads, int rotary_dim, float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = rows * heads;
  if (item >= 2 * total_heads) return;
  const bool is_k = (item >= total_heads);
  const int rh = is_k ? (item - total_heads) : item;
  const int row = rh / heads;
  Bf16* ptr = (is_k ? k : q) + static_cast<size_t>(rh) * 128;
  const Bf16* nw = is_k ? norm_k : norm_q;
  const float* cp = cos + static_cast<size_t>(row) * rotary_dim;
  const float* sp = sin + static_cast<size_t>(row) * rotary_dim;
  warp_norm128_rope_store(ptr, ptr, nw, cp, sp, rotary_dim, eps, lane);
}

void qk_norm_rope_bf16(Bf16* q, Bf16* k, const Bf16* norm_q, const Bf16* norm_k,
                       const float* cos, const float* sin, int rows, int heads,
                       int rotary_dim, float eps, cudaStream_t s) {
  const int total_warps = 2 * rows * heads;
  const int blocks = (total_warps + 3) / 4;
  qk_norm_rope_k<<<blocks, 128, 0, s>>>(q, k, norm_q, norm_k, cos, sin, rows,
                                        heads, rotary_dim, eps);
}

// Fused split of QKV [rows, 3*inner] -> q, k, v [rows, inner], with inline
// QK RMSNorm + RoPE (128-dim heads).
__global__ void split_qkv_norm_rope_k(
    const Bf16* __restrict__ qkv, Bf16* __restrict__ q, Bf16* __restrict__ k,
    Bf16* __restrict__ v, const Bf16* __restrict__ norm_q,
    const Bf16* __restrict__ norm_k, const float* __restrict__ cos,
    const float* __restrict__ sin, int rows, int heads, int rotary_dim,
    float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = rows * heads;
  if (item >= 3 * total_heads) return;

  const int inner = heads * 128;
  const int which = item / total_heads;  // 0=Q, 1=K, 2=V
  const int rh = item % total_heads;
  const int row = rh / heads;
  const int h = rh % heads;
  const Bf16* src =
      qkv + static_cast<size_t>(row) * (3 * inner) + static_cast<size_t>(which) * inner + h * 128;

  if (which == 2) {
    Bf16* dst = v + static_cast<size_t>(rh) * 128;
    dst[lane] = src[lane];
    dst[lane + 32] = src[lane + 32];
    dst[lane + 64] = src[lane + 64];
    dst[lane + 96] = src[lane + 96];
  } else {
    Bf16* dst = (which == 0 ? q : k) + static_cast<size_t>(rh) * 128;
    const Bf16* nw = (which == 0) ? norm_q : norm_k;
    const float* cp = cos + static_cast<size_t>(row) * rotary_dim;
    const float* sp = sin + static_cast<size_t>(row) * rotary_dim;
    warp_norm128_rope_store(src, dst, nw, cp, sp, rotary_dim, eps, lane);
  }
}

void split_qkv_norm_rope_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                              const Bf16* norm_q, const Bf16* norm_k,
                              const float* cos, const float* sin, int rows,
                              int heads, int rotary_dim, float eps,
                              cudaStream_t s) {
  const int total_warps = 3 * rows * heads;
  const int blocks = (total_warps + 3) / 4;
  split_qkv_norm_rope_k<<<blocks, 128, 0, s>>>(
      qkv, q, k, v, norm_q, norm_k, cos, sin, rows, heads, rotary_dim, eps);
}

// ---- AdaLN modulation -----------------------------------------------------
__global__ void adaln_mod_k(Bf16* out, const Bf16* normed, const Bf16* table,
                            const int* indices, int rows, int dim) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  const size_t base = static_cast<size_t>(indices[row]) * 2 * dim;
  float shift = __bfloat162float(table[base + j]);
  float scale = __bfloat162float(table[base + dim + j]);
  out[static_cast<size_t>(row) * dim + j] = __float2bfloat16(
      __bfloat162float(normed[static_cast<size_t>(row) * dim + j]) *
          (1.0f + scale) +
      shift);
}
void adaln_modulate_gather(Bf16* out, const Bf16* normed, const Bf16* table,
                           const int* indices, int rows, int dim,
                           cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  adaln_mod_k<<<grid, 256, 0, s>>>(out, normed, table, indices, rows, dim);
}

__global__ void norm_out_mod_k(Bf16* out, const Bf16* normed,
                               const Bf16* table, int rows, int dim) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  float shift = __bfloat162float(table[j]);
  float scale = __bfloat162float(table[dim + j]);
  out[static_cast<size_t>(row) * dim + j] = __float2bfloat16(
      __bfloat162float(normed[static_cast<size_t>(row) * dim + j]) *
          (1.0f + scale) +
      shift);
}
void norm_out_modulate_bf16(Bf16* out, const Bf16* normed, const Bf16* table,
                            int rows, int dim, cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  norm_out_mod_k<<<grid, 256, 0, s>>>(out, normed, table, rows, dim);
}

__global__ void gated_res_k(Bf16* residual, const Bf16* branch,
                            const Bf16* gate, const int* indices, int rows,
                            int dim) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  float g = __bfloat162float(gate[static_cast<size_t>(indices[row]) * dim + j]);
  size_t off = static_cast<size_t>(row) * dim + j;
  residual[off] = __float2bfloat16(
      __bfloat162float(residual[off]) + g * __bfloat162float(branch[off]));
}
void gated_residual_gather(Bf16* residual, const Bf16* branch,
                           const Bf16* gate_table, const int* indices,
                           int rows, int dim, cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  gated_res_k<<<grid, 256, 0, s>>>(residual, branch, gate_table, indices, rows,
                                   dim);
}

__global__ void scale_res_k(Bf16* residual, const Bf16* branch,
                            const Bf16* scale, int rows, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * dim) return;
  int j = idx % dim;
  residual[idx] = __float2bfloat16(
      __bfloat162float(residual[idx]) +
      __bfloat162float(branch[idx]) * __bfloat162float(scale[j]));
}
void scale_residual_bf16(Bf16* residual, const Bf16* branch,
                         const Bf16* scale, int rows, int dim,
                         cudaStream_t s) {
  scale_res_k<<<(rows * dim + 255) / 256, 256, 0, s>>>(residual, branch,
                                                         scale, rows, dim);
}

__global__ void scale_res_f32_bf16_k(float* residual, const Bf16* branch,
                                     const float* scale, int rows, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * dim) return;
  int j = idx % dim;
  residual[idx] += __bfloat162float(branch[idx]) * scale[j];
}
void scale_residual_f32_bf16(float* residual, const Bf16* branch,
                             const float* scale, int rows, int dim,
                             cudaStream_t s) {
  scale_res_f32_bf16_k<<<(rows * dim + 255) / 256, 256, 0, s>>>(
      residual, branch, scale, rows, dim);
}

__global__ void adaln_chunk_k(Bf16* out, const Bf16* normed, const Bf16* table,
                              const int* indices, int rows, int dim,
                              int shift_c, int scale_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  const size_t base = static_cast<size_t>(indices[row]) * 6 * dim;
  float shift =
      __bfloat162float(table[base + static_cast<size_t>(shift_c) * dim + j]);
  float scale =
      __bfloat162float(table[base + static_cast<size_t>(scale_c) * dim + j]);
  size_t off = static_cast<size_t>(row) * dim + j;
  out[off] = __float2bfloat16(
      __bfloat162float(normed[off]) * (1.0f + scale) + shift);
}
void adaln_modulate_chunk(Bf16* out, const Bf16* normed, const Bf16* table,
                          const int* indices, int rows, int dim,
                          int shift_chunk, int scale_chunk, cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  adaln_chunk_k<<<grid, 256, 0, s>>>(out, normed, table, indices, rows, dim,
                                     shift_chunk, scale_chunk);
}

__global__ void gated_chunk_vec2_k(__nv_bfloat162* __restrict__ residual,
                                   const __nv_bfloat162* __restrict__ branch,
                                   const __nv_bfloat162* __restrict__ table,
                                   const int* __restrict__ indices, int rows,
                                   int dim2, int gate_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim2) return;
  const size_t base =
      static_cast<size_t>(indices[row]) * 6 * dim2 + static_cast<size_t>(gate_c) * dim2;
  const size_t off = static_cast<size_t>(row) * dim2 + j;
  float2 r = __bfloat1622float2(residual[off]);
  float2 b = __bfloat1622float2(branch[off]);
  float2 g = __bfloat1622float2(table[base + j]);
  float2 out;
  out.x = r.x + g.x * b.x;
  out.y = r.y + g.y * b.y;
  residual[off] = __float22bfloat162_rn(out);
}
void gated_residual_chunk(Bf16* residual, const Bf16* branch,
                          const Bf16* table, const int* indices, int rows,
                          int dim, int gate_chunk, cudaStream_t s) {
  int dim2 = dim / 2;
  dim3 grid((dim2 + 255) / 256, rows);
  gated_chunk_vec2_k<<<grid, 256, 0, s>>>(
      reinterpret_cast<__nv_bfloat162*>(residual),
      reinterpret_cast<const __nv_bfloat162*>(branch),
      reinterpret_cast<const __nv_bfloat162*>(table), indices, rows, dim2,
      gate_chunk);
}

// ---- RoPE: race-free pairwise rotate-half over leading rotary_dim ---------
__global__ void rope_pairs_k(Bf16* x, const float* cos, const float* sin,
                             int rows, int heads, int head_dim,
                             int rotary_dim) {
  const int half = rotary_dim / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * heads * half;
  if (idx >= total) return;
  int h = idx % half;
  int row_head = idx / half;
  int row = row_head / heads;
  Bf16* xp = x + static_cast<size_t>(row_head) * head_dim;
  const float* cp = cos + static_cast<size_t>(row) * rotary_dim;
  const float* sp = sin + static_cast<size_t>(row) * rotary_dim;
  float a = __bfloat162float(xp[h]);
  float b = __bfloat162float(xp[h + half]);
  float c0 = cp[h], s0 = sp[h];
  float c1 = cp[h + half], s1 = sp[h + half];
  xp[h] = __float2bfloat16(a * c0 - b * s0);
  xp[h + half] = __float2bfloat16(b * c1 + a * s1);
}
void rope_rotate_half_bf16(Bf16* x, const float* cos, const float* sin,
                           int rows, int heads, int head_dim, int rotary_dim,
                           cudaStream_t s) {
  int half = rotary_dim / 2;
  int total = rows * heads * half;
  rope_pairs_k<<<(total + 255) / 256, 256, 0, s>>>(x, cos, sin, rows, heads,
                                                    head_dim, rotary_dim);
}

// ---- Row-wise exact FP32 softmax -> BF16 (caches exp in registers!) -------
__global__ void softmax_rows_k(const float* __restrict__ scores,
                               Bf16* __restrict__ probs, int cols,
                               bool causal, int seq_len) {
  const int row = blockIdx.x;
  const int qi = row % seq_len;
  const int valid_cols = causal ? min(cols, qi + 1) : cols;
  const size_t off = static_cast<size_t>(row) * cols;

  // For cols <= 2048 (8 items per thread at blockDim=256), hold inputs in regs
  // to avoid re-reading HBM and computing expf twice!
  float reg[8];
  const bool fits_reg = (cols <= 2048);

  float local_max = -INFINITY;
  if (fits_reg) {
    int r = 0;
    for (int j = threadIdx.x; j < cols; j += 256, ++r) {
      float v = (j < valid_cols) ? scores[off + j] : -INFINITY;
      reg[r] = v;
      local_max = fmaxf(local_max, v);
    }
  } else {
    for (int j = threadIdx.x; j < valid_cols; j += 256)
      local_max = fmaxf(local_max, scores[off + j]);
  }
  float row_max = block_max(local_max);

  float local_sum = 0.0f;
  if (fits_reg) {
    int r = 0;
    for (int j = threadIdx.x; j < cols; j += 256, ++r) {
      float e = (j < valid_cols) ? expf(reg[r] - row_max) : 0.0f;
      reg[r] = e;
      local_sum += e;
    }
  } else {
    for (int j = threadIdx.x; j < valid_cols; j += 256)
      local_sum += expf(scores[off + j] - row_max);
  }
  float row_sum = block_sum(local_sum);
  float inv_sum = 1.0f / fmaxf(row_sum, 1e-30f);

  if (fits_reg) {
    int r = 0;
    for (int j = threadIdx.x; j < cols; j += 256, ++r)
      probs[off + j] = __float2bfloat16(reg[r] * inv_sum);
  } else {
    for (int j = threadIdx.x; j < cols; j += 256) {
      float p = (j < valid_cols) ? expf(scores[off + j] - row_max) * inv_sum
                                 : 0.0f;
      probs[off + j] = __float2bfloat16(p);
    }
  }
}
void softmax_rows_f32_to_bf16(const float* scores, Bf16* probs, int total_rows,
                              int cols, bool causal, int seq_len,
                              cudaStream_t s) {
  softmax_rows_k<<<total_rows, 256, 0, s>>>(scores, probs, cols, causal,
                                            seq_len);
}

// ---- Warp-per-query exact FP32 online-softmax attention (GQA + MHA) -------
template <int D>
__global__ void flash_attn_warp_k(const Bf16* __restrict__ q,
                                  const Bf16* __restrict__ k,
                                  const Bf16* __restrict__ v,
                                  Bf16* __restrict__ out, int rows,
                                  bool causal, int heads, int kv_heads) {
  constexpr int EPT = D / 32;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int head = blockIdx.x;
  const int qi = blockIdx.y * 4 + wid;
  if (qi >= rows) return;
  const int kv_head = head / (heads / kv_heads);

  const Bf16* qrow = q + (static_cast<size_t>(qi) * heads + head) * D;
  float qreg[EPT];
  float acc[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    qreg[e] = __bfloat162float(qrow[lane + e * 32]);
    acc[e] = 0.0f;
  }

  const float scale = rsqrtf(static_cast<float>(D));
  const int k_hi = causal ? min(rows, qi + 1) : rows;
  float run_max = -INFINITY;
  float run_sum = 0.0f;

  for (int ki = 0; ki < k_hi; ++ki) {
    const Bf16* krow = k + (static_cast<size_t>(ki) * kv_heads + kv_head) * D;
    const Bf16* vrow = v + (static_cast<size_t>(ki) * kv_heads + kv_head) * D;
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < EPT; ++e)
      dot += qreg[e] * __bfloat162float(krow[lane + e * 32]);
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffff, dot, off);
    const float score = dot * scale;
    const float new_max = fmaxf(run_max, score);
    const float alpha = (run_max == -INFINITY) ? 0.0f : expf(run_max - new_max);
    const float w = expf(score - new_max);
    run_sum = run_sum * alpha + w;
    run_max = new_max;
#pragma unroll
    for (int e = 0; e < EPT; ++e)
      acc[e] = acc[e] * alpha + w * __bfloat162float(vrow[lane + e * 32]);
  }

  const float inv_sum = 1.0f / fmaxf(run_sum, 1e-30f);
  Bf16* orow = out + (static_cast<size_t>(qi) * heads + head) * D;
#pragma unroll
  for (int e = 0; e < EPT; ++e)
    orow[lane + e * 32] = __float2bfloat16(acc[e] * inv_sum);
}

void flash_attn_bf16(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                     int rows, int heads, int head_dim, bool causal,
                     cudaStream_t s) {
  flash_attn_bf16_gqa(q, k, v, out, rows, heads, heads, head_dim, causal, s);
}

void flash_attn_bf16_gqa(const Bf16* q, const Bf16* k, const Bf16* v,
                         Bf16* out, int rows, int heads, int kv_heads,
                         int head_dim, bool causal, cudaStream_t s) {
  dim3 grid(heads, (rows + 3) / 4);
  if (head_dim == 128) {
    flash_attn_warp_k<128><<<grid, 128, 0, s>>>(
        q, k, v, out, rows, causal, heads, kv_heads);
  } else if (head_dim == 64) {
    flash_attn_warp_k<64><<<grid, 128, 0, s>>>(
        q, k, v, out, rows, causal, heads, kv_heads);
  }
}

// ---- curand normal random -------------------------------------------------
__global__ void randn_k(float* out, uint64_t seed, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  curandStatePhilox4_32_10_t st;
  curand_init(seed, static_cast<unsigned long long>(i), 0, &st);
  out[i] = curand_normal(&st);
}
void randn_f32_philox(float* out, uint64_t seed, size_t n, cudaStream_t s) {
  randn_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(out, seed, n);
}

// ---- embedding gather -----------------------------------------------------
__global__ void gather_embed_k(Bf16* out, const Bf16* table, const int* ids,
                               int n, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * dim) return;
  int row = idx / dim, j = idx % dim;
  out[idx] = table[static_cast<size_t>(ids[row]) * dim + j];
}
void gather_embed_bf16(Bf16* out, const Bf16* table, const int* ids, int n,
                       int dim, cudaStream_t s) {
  gather_embed_k<<<(n * dim + 255) / 256, 256, 0, s>>>(out, table, ids, n,
                                                         dim);
}

// ---- scheduler and latent denorm -----------------------------------------
__global__ void euler_step_k(float* x, const float* v, float delta, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += delta * v[i];
}
void euler_velocity_step_f32(float* x, const float* v, float delta, int n,
                             cudaStream_t s) {
  euler_step_k<<<(n + 255) / 256, 256, 0, s>>>(x, v, delta, n);
}

__global__ void latent_denorm_k(float* z, const float* mean,
                                const float* stdv, int channels, int spatial) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= channels * spatial) return;
  int c = idx / spatial;
  z[idx] = z[idx] * stdv[c] + mean[c];
}
void latent_denorm_f32(float* z, const float* mean, const float* stdv,
                       int channels, int spatial, cudaStream_t s) {
  latent_denorm_k<<<(channels * spatial + 255) / 256, 256, 0, s>>>(
      z, mean, stdv, channels, spatial);
}

// Patch (1,2,2): row (i,j), channel c, offset (pi,pj) -> feature c*4+pi*2+pj.
__global__ void patchify_k(const float* chw, float* rows, int c, int gh,
                           int gw) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = gh * gw * c * 4;
  if (idx >= total) return;
  int pj = idx % 2, t = idx / 2;
  int pi = t % 2;
  t /= 2;
  int cc = t % c;
  int cell = t / c;
  int i = cell / gw, j = cell % gw;
  rows[idx] = chw[((cc * gh + i) * 2 + pi) * (gw * 2) + j * 2 + pj];
}
void patchify_2x2_f32(const float* chw, float* rows, int c, int lh, int lw,
                      cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  patchify_k<<<(gh * gw * c * 4 + 255) / 256, 256, 0, s>>>(chw, rows, c, gh,
                                                             gw);
}

__global__ void unpatchify_k(const float* rows, float* chw, int c, int gh,
                             int gw) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = gh * gw * c * 4;
  if (idx >= total) return;
  int pj = idx % 2, t = idx / 2;
  int pi = t % 2;
  t /= 2;
  int cc = t % c;
  int cell = t / c;
  int i = cell / gw, j = cell % gw;
  chw[((cc * gh + i) * 2 + pi) * (gw * 2) + j * 2 + pj] = rows[idx];
}
void unpatchify_2x2_f32(const float* rows, float* chw, int c, int lh, int lw,
                        cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  unpatchify_k<<<(gh * gw * c * 4 + 255) / 256, 256, 0, s>>>(rows, chw, c, gh,
                                                               gw);
}

}  // namespace umminfer::h3
