// SPDX-License-Identifier: Apache-2.0
#include "kernels.hpp"

#include "../common/hopper_gemm.cuh"

#include <curand_kernel.h>
#include <math.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>
#include <type_traits>

namespace umminfer::h3 {
namespace {

constexpr int kMaxHotDevices = 16;
std::atomic<const HotDitTable*> g_hot_dit_single{nullptr};
std::atomic<bool> g_hot_dit_multi{false};
std::array<std::atomic<const HotDitTable*>, kMaxHotDevices> g_hot_dit_per_dev{};

inline const HotDitTable* current_hot_dit_table() noexcept {
  const HotDitTable* single = g_hot_dit_single.load(std::memory_order_acquire);
  if (single != nullptr) return single;
  if (!g_hot_dit_multi.load(std::memory_order_acquire)) return nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxHotDevices) {
    return g_hot_dit_per_dev[static_cast<size_t>(dev)].load(
        std::memory_order_acquire);
  }
  return nullptr;
}

inline void launch_hot_or_throw(CuFunctionHandle fn, uint32_t grid_x,
                                uint32_t block_x, cudaStream_t s,
                                void** params, const char* name) {
  std::string err;
  if (!HotCubinModule::launch(fn, grid_x, 1, 1, block_x, 1, 1, 0, s, params,
                              &err)) {
    throw std::runtime_error(std::string("P3b hot kernel launch failed (") +
                             name + "): " + err);
  }
}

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

void set_hot_dit_table(const HotDitTable* table) {
  g_hot_dit_multi.store(false, std::memory_order_release);
  for (auto& slot : g_hot_dit_per_dev) {
    slot.store(nullptr, std::memory_order_release);
  }
  g_hot_dit_single.store(table, std::memory_order_release);
}

void set_hot_dit_table_for_device(int device, const HotDitTable* table) {
  g_hot_dit_single.store(nullptr, std::memory_order_release);
  if (device >= 0 && device < kMaxHotDevices) {
    g_hot_dit_per_dev[static_cast<size_t>(device)].store(
        table, std::memory_order_release);
  }
  bool any = false;
  for (const auto& slot : g_hot_dit_per_dev) {
    if (slot.load(std::memory_order_acquire) != nullptr) {
      any = true;
      break;
    }
  }
  g_hot_dit_multi.store(any, std::memory_order_release);
}

void clear_hot_dit_tables() {
  g_hot_dit_single.store(nullptr, std::memory_order_release);
  g_hot_dit_multi.store(false, std::memory_order_release);
  for (auto& slot : g_hot_dit_per_dev) {
    slot.store(nullptr, std::memory_order_release);
  }
}

const HotDitTable* get_hot_dit_table() { return current_hot_dit_table(); }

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
// 128-bit uint4 path (8 BF16/thread) saturates Hopper HBM3 bandwidth.
__global__ void swiglu_fused_vec8_k(uint4* __restrict__ out,
                                    const uint4* __restrict__ fused,
                                    int rows, int ffn_dim8) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * ffn_dim8;
  if (idx >= total) return;
  const int row = idx / ffn_dim8;
  const int j = idx % ffn_dim8;
  const size_t base = static_cast<size_t>(row) * (2 * ffn_dim8);
  const uint4 up_raw = __ldg(fused + base + j);
  const uint4 gt_raw = __ldg(fused + base + ffn_dim8 + j);
  const uint32_t* up_u = reinterpret_cast<const uint32_t*>(&up_raw);
  const uint32_t* gt_u = reinterpret_cast<const uint32_t*>(&gt_raw);
  uint4 out_raw;
  __nv_bfloat162* out_b = reinterpret_cast<__nv_bfloat162*>(&out_raw);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 up = umminfer::hopper::bf16x2_to_f32x2_fast(up_u[e]);
    const float2 gt = umminfer::hopper::bf16x2_to_f32x2_fast(gt_u[e]);
    const float rx = up.x * (gt.x / (1.0f + expf(-gt.x)));
    const float ry = up.y * (gt.y / (1.0f + expf(-gt.y)));
    out_b[e] = __floats2bfloat162_rn(rx, ry);
  }
  out[idx] = out_raw;
}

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
  if ((ffn_dim & 7) == 0) {
    const int ffn_dim8 = ffn_dim >> 3;
    const int total = rows * ffn_dim8;
    swiglu_fused_vec8_k<<<(total + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<uint4*>(out), reinterpret_cast<const uint4*>(fused),
        rows, ffn_dim8);
    return;
  }
  int ffn_dim2 = ffn_dim / 2;
  int total = rows * ffn_dim2;
  swiglu_fused_vec2_k<<<(total + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<__nv_bfloat162*>(out),
      reinterpret_cast<const __nv_bfloat162*>(fused), rows, ffn_dim2);
}

// Fused Diffusers SwiGLU + 1x128 blockwise FP8 E4M3 quantizer:
// 1 warp per (row, bk) 128-element group (4 elements/lane). Zero SMEM, zero
// barriers, zero atomics, zero intermediate BF16 round-trip!
__global__ void __launch_bounds__(128, 8)
swiglu_fused_to_fp8_blk128_k(const uint2* __restrict__ fused,
                             uint32_t* __restrict__ fp8_out,
                             float* __restrict__ scales_km, int rows,
                             int rows_pad, int ffn_dim) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int kb = ffn_dim >> 7;  // ffn_dim / 128
  const int total_groups = rows_pad * kb;
  const int g = blockIdx.x * 4 + wid;
  if (g >= total_groups) return;
  const int row = g / kb;
  const int bk = g % kb;

  const int out_word_idx = (row * (ffn_dim >> 2)) + (bk << 5) + lane;
  if (row >= rows) {
    fp8_out[out_word_idx] = 0u;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    return;
  }

  const int ffn_dim4 = ffn_dim >> 2;
  const size_t base = static_cast<size_t>(row) * (2 * ffn_dim4);
  const int col4 = (bk << 5) + lane;  // 4 BF16s = 1 uint2
  const uint2 up_raw = __ldg(fused + base + col4);
  const uint2 gt_raw = __ldg(fused + base + ffn_dim4 + col4);
  const float2 up0 = umminfer::hopper::bf16x2_to_f32x2_fast(up_raw.x);
  const float2 up1 = umminfer::hopper::bf16x2_to_f32x2_fast(up_raw.y);
  const float2 gt0 = umminfer::hopper::bf16x2_to_f32x2_fast(gt_raw.x);
  const float2 gt1 = umminfer::hopper::bf16x2_to_f32x2_fast(gt_raw.y);

  const float v0 = up0.x * (gt0.x / (1.0f + expf(-gt0.x)));
  const float v1 = up0.y * (gt0.y / (1.0f + expf(-gt0.y)));
  const float v2 = up1.x * (gt1.x / (1.0f + expf(-gt1.x)));
  const float v3 = up1.y * (gt1.y / (1.0f + expf(-gt1.y)));

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = fmaxf(amax / kFp8Max, 1e-12f);
  const float inv = 1.0f / scale;
  if (lane == 0) {
    scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;
  }

  const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
  const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
  fp8_out[out_word_idx] =
      static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

void swiglu_fused_to_fp8_blk128(const Bf16* fused, Fp8* fp8_out,
                                float* scales_km, int rows, int rows_pad,
                                int ffn_dim, cudaStream_t s) {
  const int total_groups = rows_pad * (ffn_dim >> 7);
  const int blocks = (total_groups + 3) / 4;
  const HotDitTable* ht = current_hot_dit_table();
  if (ht != nullptr && ht->swiglu_fused_to_fp8_blk128 != nullptr) {
    const uint2* f_p = reinterpret_cast<const uint2*>(fused);
    uint32_t* out_p = reinterpret_cast<uint32_t*>(fp8_out);
    float* sc_p = scales_km;
    void* params[] = {&f_p, &out_p, &sc_p, &rows, &rows_pad, &ffn_dim};
    launch_hot_or_throw(ht->swiglu_fused_to_fp8_blk128,
                        static_cast<uint32_t>(blocks), 128u, s, params,
                        "h3_hot_swiglu_fused_to_fp8_blk128");
    return;
  }
  swiglu_fused_to_fp8_blk128_k<<<blocks, 128, 0, s>>>(
      reinterpret_cast<const uint2*>(fused),
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, ffn_dim);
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
__global__ void quantize_bf16_to_fp8_rowwise_k(const Bf16* __restrict__ w,
                                               Fp8* __restrict__ w_fp8,
                                               float* __restrict__ row_scales,
                                               int n_out, int k) {
  const int row = blockIdx.x;
  if (row >= n_out) return;
  const Bf16* src = w + static_cast<size_t>(row) * k;
  Fp8* dst = w_fp8 + static_cast<size_t>(row) * k;
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
  }
  const float rmax = block_max(local_max);
  const float scale = fmaxf(rmax / kFp8Max, 1e-12f);
  const float inv = 1.0f / scale;
  if (threadIdx.x == 0) row_scales[row] = scale;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    __nv_fp8_storage_t q =
        __nv_cvt_float_to_fp8(__bfloat162float(src[i]) * inv, __NV_SATFINITE,
                              __NV_E4M3);
    dst[i] = *reinterpret_cast<Fp8*>(&q);
  }
}

void quantize_bf16_to_fp8_rowwise_h3(const Bf16* w, Fp8* w_fp8,
                                     float* row_scales, int n_out, int k,
                                     cudaStream_t s) {
  quantize_bf16_to_fp8_rowwise_k<<<n_out, 256, 0, s>>>(w, w_fp8, row_scales,
                                                       n_out, k);
}

// Persistent Hopper per-row FP8 E4M3 W8A16 AdaLN GEMV (k=2688): hardware
// cvt.f16x2.e4m3x2 + __hfma2 SIMD, contiguous CTA row chunks, fused BF16 bias.
__global__ void __launch_bounds__(256, 4)
adaln_gemv_fp8_w8a16_2688_k(const Fp8* __restrict__ w_fp8,
                            const float* __restrict__ row_scales,
                            const Bf16* __restrict__ bias,
                            const Bf16* __restrict__ x,
                            const int* __restrict__ max_tag_dev,
                            Bf16* __restrict__ out, int rows_per_modality) {
  constexpr int k = 2688;
  __shared__ __half s_x[k];
  __shared__ float s_x_scale;
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
  }
  const float xmax = block_max(local_max);
  if (threadIdx.x == 0) s_x_scale = (xmax > 0.0f) ? xmax : 1.0f;
  __syncthreads();
  const float x_scale = s_x_scale;
  const float inv_x = (xmax > 0.0f) ? (1.0f / xmax) : 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    s_x[i] = __float2half(__bfloat162float(x[i]) * inv_x);
  }
  __syncthreads();

  const int n_out = ((*max_tag_dev >= 2) ? 3 : 2) * rows_per_modality;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_cta = (n_out + gridDim.x - 1) / gridDim.x;
  const int cta_start = blockIdx.x * rows_per_cta;
  const int cta_end = min(n_out, cta_start + rows_per_cta);
  const __half2* sx2 = reinterpret_cast<const __half2*>(s_x);

  auto dot16_fp8_h2 = [](const uint4& wv, const __half2* xp) -> float {
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv);
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const __half2 w0 = umminfer::hopper::fp8x2_to_half2(
          static_cast<uint16_t>(wu[p] & 0xFFFFu));
      const __half2 w1 = umminfer::hopper::fp8x2_to_half2(
          static_cast<uint16_t>(wu[p] >> 16));
      acc = __hfma2(w0, xp[p * 2 + 0], acc);
      acc = __hfma2(w1, xp[p * 2 + 1], acc);
    }
    const float2 f = __half22float2(acc);
    return f.x + f.y;
  };

  for (int row = cta_start + wid; row < cta_end; row += 8) {
    const Fp8* wr = w_fp8 + static_cast<size_t>(row) * k;
    // Issue all 5 streaming 128-bit weight loads up front to hide HBM3 latency.
    uint4 wv[5];
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
      wv[step] = umminfer::hopper::ld_cs_u4(wr + step * 512 + lane * 16);
    }
    uint4 wv_tail{};
    if (lane < 8) {
      wv_tail = umminfer::hopper::ld_cs_u4(wr + 2560 + lane * 16);
    }
    float acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
      const int idx = step * 512 + lane * 16;
      acc += dot16_fp8_h2(wv[step], sx2 + (idx >> 1));
    }
    if (lane < 8) {
      const int idx = 2560 + lane * 16;
      acc += dot16_fp8_h2(wv_tail, sx2 + (idx >> 1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      const float rsc = __ldg(row_scales + row);
      const float bval = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      out[row] = __float2bfloat16(fmaf(acc, rsc * x_scale, bval));
    }
  }
}

void adaln_gemv_fp8_w8a16_bias(const Fp8* w_fp8, const float* row_scales,
                               const Bf16* bias, const Bf16* x,
                               const int* max_tag_dev, Bf16* out,
                               int rows_per_modality, int k, int sm_count,
                               cudaStream_t s) {
  (void)k;
  const int num_ctas = std::max(1, sm_count * 4);
  const HotDitTable* ht = current_hot_dit_table();
  if (ht != nullptr && ht->adaln_gemv_fp8_w8a16_2688 != nullptr) {
    const Fp8* w_p = w_fp8;
    const float* rs_p = row_scales;
    const Bf16* b_p = bias;
    const Bf16* x_p = x;
    const int* mt_p = max_tag_dev;
    Bf16* o_p = out;
    void* params[] = {&w_p, &rs_p, &b_p, &x_p, &mt_p, &o_p, &rows_per_modality};
    launch_hot_or_throw(ht->adaln_gemv_fp8_w8a16_2688,
                        static_cast<uint32_t>(num_ctas), 256u, s, params,
                        "h3_hot_adaln_gemv_fp8_w8a16_2688");
    return;
  }
  adaln_gemv_fp8_w8a16_2688_k<<<num_ctas, 256, 0, s>>>(
      w_fp8, row_scales, bias, x, max_tag_dev, out, rows_per_modality);
}

// 128x128 blockwise FP8 E4M3 weight quantizer for cuBLASLt BLK128x128_32F.
__global__ void quantize_bf16_to_fp8_blk128_k(const Bf16* __restrict__ w,
                                              Fp8* __restrict__ w_fp8,
                                              float* __restrict__ blk_scales_nk,
                                              int n_out, int k) {
  const int bk = blockIdx.x;
  const int bi = blockIdx.y;
  const int kb = k >> 7;
  const int kb_pad = (kb + 3) & ~3;
  const int n0 = bi << 7;
  const int k0 = bk << 7;
  // 128 * 128 = 16384 elements -> 64 elements/thread at 256 threads
  float local = 0.0f;
  for (int idx = threadIdx.x; idx < 16384; idx += 256) {
    const int r = idx >> 7;
    const int c = idx & 127;
    const float v = __bfloat162float(w[static_cast<size_t>(n0 + r) * k + (k0 + c)]);
    local = fmaxf(local, fabsf(v));
  }
  const float bmax = block_max(local);
  const float scale = fmaxf(bmax / kFp8Max, 1e-12f);
  const float inv = 1.0f / scale;
  if (threadIdx.x == 0)
    blk_scales_nk[static_cast<size_t>(bi) * kb_pad + bk] = scale;
  for (int idx = threadIdx.x; idx < 16384; idx += 256) {
    const int r = idx >> 7;
    const int c = idx & 127;
    const size_t off = static_cast<size_t>(n0 + r) * k + (k0 + c);
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(
        __bfloat162float(w[off]) * inv, __NV_SATFINITE, __NV_E4M3);
    w_fp8[off] = *reinterpret_cast<Fp8*>(&q);
  }
}

void quantize_bf16_to_fp8_blk128_h3(const Bf16* w, Fp8* w_fp8,
                                    float* blk_scales_nk, int n_out, int k,
                                    cudaStream_t s) {
  dim3 grid(k / 128, n_out / 128);
  quantize_bf16_to_fp8_blk128_k<<<grid, 256, 0, s>>>(w, w_fp8, blk_scales_nk,
                                                     n_out, k);
}

__global__ void compute_max_tag_k(const int* __restrict__ tags, int n,
                                  int* __restrict__ out) {
  int local = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    local = max(local, tags[i]);
  }
  for (int off = 16; off > 0; off >>= 1)
    local = max(local, __shfl_xor_sync(0xffffffffu, local, off));
  __shared__ int sm[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = local;
  __syncthreads();
  if (wid == 0) {
    int v = (lane < 8) ? sm[lane] : 0;
    for (int off = 4; off > 0; off >>= 1)
      v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) *out = v;
  }
}

void compute_max_tag_i32(const int* tags, int n, int* max_tag_out,
                         cudaStream_t s) {
  compute_max_tag_k<<<1, 256, 0, s>>>(tags, n, max_tag_out);
}

// Helper: process one row of (optional gated_residual +) RMSNorm + AdaLN using
// 128-bit uint4 loads with register-cached row values (zero second read of x!).
// Specialized for dim <= 8192 (dim8 <= 1024 -> <= 4 uint4s/thread at 256 threads).
template <bool kHasGatedRes, bool kTrackAmax>
__device__ __forceinline__ float process_row_norm_adaln_u4(
    uint4* __restrict__ x_row, const uint4* __restrict__ branch_row,
    const uint4* __restrict__ w_u4, const uint4* __restrict__ table_u4,
    int row_tag, uint4* __restrict__ out_row, int dim8, int gate_c,
    int shift_c, int scale_c, float eps) {
  const size_t tbase = static_cast<size_t>(row_tag) * 6 * dim8;
  const uint4* gate_p = kHasGatedRes ? (table_u4 + tbase + static_cast<size_t>(gate_c) * dim8) : nullptr;
  const uint4* shift_p = table_u4 + tbase + static_cast<size_t>(shift_c) * dim8;
  const uint4* scale_p = table_u4 + tbase + static_cast<size_t>(scale_c) * dim8;

  // For dim=5376, dim8=672 -> max 3 uint4s per thread (24 floats in registers).
  float reg[3][8];
  float sum = 0.0f;
  int r = 0;
  for (int i = threadIdx.x; i < dim8; i += 256, ++r) {
    const uint4 xr = x_row[i];
    if constexpr (kHasGatedRes) {
      const uint4 br = branch_row[i];
      const uint4 gr = __ldg(gate_p + i);
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xr);
      const uint32_t* bu = reinterpret_cast<const uint32_t*>(&br);
      const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gr);
      uint4 updated;
      __nv_bfloat162* ub = reinterpret_cast<__nv_bfloat162*>(&updated);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 xf = umminfer::hopper::bf16x2_to_f32x2_fast(xu[e]);
        const float2 bf = umminfer::hopper::bf16x2_to_f32x2_fast(bu[e]);
        const float2 gf = umminfer::hopper::bf16x2_to_f32x2_fast(gu[e]);
        const __nv_bfloat162 n2 = __floats2bfloat162_rn(
            fmaf(gf.x, bf.x, xf.x), fmaf(gf.y, bf.y, xf.y));
        ub[e] = n2;
        const float2 nf = __bfloat1622float2(n2);
        reg[r][e * 2 + 0] = nf.x;
        reg[r][e * 2 + 1] = nf.y;
        sum = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sum));
      }
      x_row[i] = updated;
    } else {
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xr);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 nf = umminfer::hopper::bf16x2_to_f32x2_fast(xu[e]);
        reg[r][e * 2 + 0] = nf.x;
        reg[r][e * 2 + 1] = nf.y;
        sum = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sum));
      }
    }
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim8 * 8) + eps);

  float local_amax = 0.0f;
  r = 0;
  for (int i = threadIdx.x; i < dim8; i += 256, ++r) {
    const uint4 wr = __ldg(w_u4 + i);
    const uint4 shr = __ldg(shift_p + i);
    const uint4 scr = __ldg(scale_p + i);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wr);
    const uint32_t* shu = reinterpret_cast<const uint32_t*>(&shr);
    const uint32_t* scu = reinterpret_cast<const uint32_t*>(&scr);
    uint4 out_raw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 g = umminfer::hopper::bf16x2_to_f32x2_fast(wu[e]);
      const float2 sh = umminfer::hopper::bf16x2_to_f32x2_fast(shu[e]);
      const float2 sc = umminfer::hopper::bf16x2_to_f32x2_fast(scu[e]);
      const float n0 = __bfloat162float(__float2bfloat16(reg[r][e * 2 + 0] * inv_rms * g.x));
      const float n1 = __bfloat162float(__float2bfloat16(reg[r][e * 2 + 1] * inv_rms * g.y));
      const float y0 = fmaf(n0, 1.0f + sc.x, sh.x);
      const float y1 = fmaf(n1, 1.0f + sc.y, sh.y);
      const __nv_bfloat162 y2 = __floats2bfloat162_rn(y0, y1);
      ob[e] = y2;
      if constexpr (kTrackAmax) {
        const float2 yf = __bfloat1622float2(y2);
        local_amax = fmaxf(local_amax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
      }
    }
    out_row[i] = out_raw;
  }
  return local_amax;
}

template <bool kHasGatedRes>
__global__ void __launch_bounds__(256, 4)
rms_norm_adaln_chunk_vec8_k(uint4* __restrict__ x,
                            const uint4* __restrict__ branch,
                            const uint4* __restrict__ w,
                            const uint4* __restrict__ table,
                            const int* __restrict__ indices,
                            uint4* __restrict__ out, int dim8, int gate_c,
                            int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim8;
  process_row_norm_adaln_u4<kHasGatedRes, false>(
      x + off, kHasGatedRes ? (branch + off) : nullptr, w, table, indices[row],
      out + off, dim8, gate_c, shift_c, scale_c, eps);
}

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
  if ((dim & 7) == 0 && dim <= 6144) {
    rms_norm_adaln_chunk_vec8_k<false><<<rows, 256, 0, s>>>(
        reinterpret_cast<uint4*>(const_cast<Bf16*>(x)), nullptr,
        reinterpret_cast<const uint4*>(w),
        reinterpret_cast<const uint4*>(table), indices,
        reinterpret_cast<uint4*>(out), dim >> 3, 0, shift_chunk, scale_chunk,
        eps);
    return;
  }
  rms_norm_adaln_chunk_vec2_k<<<rows, 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(x),
      reinterpret_cast<const __nv_bfloat162*>(w),
      reinterpret_cast<const __nv_bfloat162*>(table), indices,
      reinterpret_cast<__nv_bfloat162*>(out), dim / 2, shift_chunk, scale_chunk,
      eps);
}

void gated_residual_rms_norm_adaln_bf16(Bf16* x, const Bf16* branch,
                                        const Bf16* w, const Bf16* table,
                                        const int* indices, Bf16* out, int rows,
                                        int dim, int gate_chunk,
                                        int shift_chunk, int scale_chunk,
                                        float eps, cudaStream_t s) {
  rms_norm_adaln_chunk_vec8_k<true><<<rows, 256, 0, s>>>(
      reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(branch),
      reinterpret_cast<const uint4*>(w), reinterpret_cast<const uint4*>(table),
      indices, reinterpret_cast<uint4*>(out), dim >> 3, gate_chunk, shift_chunk,
      scale_chunk, eps);
}

// 1-pass warp-local 1x128 blockwise BF16 -> FP8 quantizer (4 warps/CTA).
__global__ void quantize_fp8_blk128_bf16_k(const uint2* __restrict__ src,
                                           uint32_t* __restrict__ fp8_out,
                                           float* __restrict__ scales_km,
                                           int rows, int rows_pad, int cols) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int kb = cols >> 7;
  const int g = blockIdx.x * 4 + wid;
  if (g >= rows_pad * kb) return;
  const int row = g / kb;
  const int bk = g % kb;
  const int word_idx = row * (cols >> 2) + (bk << 5) + lane;
  if (row >= rows) {
    fp8_out[word_idx] = 0u;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    return;
  }
  const uint2 raw = __ldg(src + word_idx);
  const float2 f0 = umminfer::hopper::bf16x2_to_f32x2_fast(raw.x);
  const float2 f1 = umminfer::hopper::bf16x2_to_f32x2_fast(raw.y);
  float amax =
      fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = fmaxf(amax / kFp8Max, 1e-12f);
  const float inv = 1.0f / scale;
  if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;
  const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
  const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
  fp8_out[word_idx] =
      static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

void quantize_fp8_blk128_bf16(const Bf16* src, Fp8* fp8_out, float* scales_km,
                              int rows, int rows_pad, int cols,
                              cudaStream_t s) {
  const int total_groups = rows_pad * (cols >> 7);
  quantize_fp8_blk128_bf16_k<<<(total_groups + 3) / 4, 128, 0, s>>>(
      reinterpret_cast<const uint2*>(src),
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, cols);
}

// 1-pass zero-barrier fused (optional gated_residual +) RMSNorm + AdaLN +
// 1x128 blockwise FP8 quantizer! Specialized for dim <= 8192 (dim/128 <= 64 ->
// <= 8 blocks of 128 per warp at 8 warps = 256 threads/CTA).
template <bool kHasGatedRes>
__global__ void __launch_bounds__(256, 4)
rms_norm_adaln_to_fp8_blk128_k(
    uint2* __restrict__ x, const uint2* __restrict__ branch,
    const uint2* __restrict__ w, const uint2* __restrict__ gate_table,
    const uint2* __restrict__ table, const int* __restrict__ indices,
    uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
    int rows_pad, int dim, int gate_c, int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;   // 0..7
  const int lane = threadIdx.x & 31;  // 0..31 (4 elements/lane = 128/warp!)
  const int kb = dim >> 7;            // 42 for dim=5376
  const int dim4 = dim >> 2;          // 1344 uint2s/row

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * dim4;
    for (int bk = wid; bk < kb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * dim4;
  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim4;
  const uint2* gate_p =
      kHasGatedRes ? (gate_table + tbase + static_cast<size_t>(gate_c) * dim4)
                   : nullptr;
  const uint2* shift_p = table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p = table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* br_row = kHasGatedRes ? (branch + row_off) : nullptr;
  uint32_t* dst_r = fp8_out + row_off;

  // For dim=5376, kb=42 -> max 6 blocks/warp (24 floats in registers).
  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    if constexpr (kHasGatedRes) {
      const uint2 br = br_row[c4];
      const uint2 gr = __ldg(gate_p + c4);
      const float2 x0 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.x);
      const float2 x1 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.y);
      const float2 b0 = umminfer::hopper::bf16x2_to_f32x2_fast(br.x);
      const float2 b1 = umminfer::hopper::bf16x2_to_f32x2_fast(br.y);
      const float2 g0 = umminfer::hopper::bf16x2_to_f32x2_fast(gr.x);
      const float2 g1 = umminfer::hopper::bf16x2_to_f32x2_fast(gr.y);
      const __nv_bfloat162 n0 =
          __floats2bfloat162_rn(fmaf(g0.x, b0.x, x0.x), fmaf(g0.y, b0.y, x0.y));
      const __nv_bfloat162 n1 =
          __floats2bfloat162_rn(fmaf(g1.x, b1.x, x1.x), fmaf(g1.y, b1.y, x1.y));
      uint2 upd;
      upd.x = *reinterpret_cast<const uint32_t*>(&n0);
      upd.y = *reinterpret_cast<const uint32_t*>(&n1);
      x_row[c4] = upd;
      const float2 f0 = __bfloat1622float2(n0);
      const float2 f1 = __bfloat1622float2(n1);
      reg[r][0] = f0.x; reg[r][1] = f0.y; reg[r][2] = f1.x; reg[r][3] = f1.y;
      sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
    } else {
      const float2 f0 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.x);
      const float2 f1 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.y);
      reg[r][0] = f0.x; reg[r][1] = f0.y; reg[r][2] = f1.x; reg[r][3] = f1.y;
      sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
    }
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(w + c4);
    const uint2 shr = __ldg(shift_p + c4);
    const uint2 scr = __ldg(scale_p + c4);
    const float2 g0 = umminfer::hopper::bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = umminfer::hopper::bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = umminfer::hopper::bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = umminfer::hopper::bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = umminfer::hopper::bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = umminfer::hopper::bf16x2_to_f32x2_fast(scr.y);

    const float m0 = __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 = __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 = __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 = __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kFp8Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

void rms_norm_adaln_to_fp8_blk128(const Bf16* x, const Bf16* w,
                                  const Bf16* table, const int* indices,
                                  Fp8* fp8_out, float* scales_km, int rows,
                                  int rows_pad, int dim, int shift_chunk,
                                  int scale_chunk, float eps, cudaStream_t s) {
  const HotDitTable* ht = current_hot_dit_table();
  if (ht != nullptr && ht->rms_norm_adaln_to_fp8_blk128 != nullptr) {
    uint2* x_p = reinterpret_cast<uint2*>(const_cast<Bf16*>(x));
    const uint2* w_p = reinterpret_cast<const uint2*>(w);
    const uint2* t_p = reinterpret_cast<const uint2*>(table);
    const int* idx_p = indices;
    uint32_t* out_p = reinterpret_cast<uint32_t*>(fp8_out);
    float* sc_p = scales_km;
    void* params[] = {&x_p, &w_p, &t_p, &idx_p, &out_p, &sc_p,
                      &rows, &rows_pad, &dim, &shift_chunk, &scale_chunk, &eps};
    launch_hot_or_throw(ht->rms_norm_adaln_to_fp8_blk128,
                        static_cast<uint32_t>(rows_pad), 256u, s, params,
                        "h3_hot_rms_norm_adaln_to_fp8_blk128");
    return;
  }
  rms_norm_adaln_to_fp8_blk128_k<false><<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(const_cast<Bf16*>(x)), nullptr,
      reinterpret_cast<const uint2*>(w), nullptr,
      reinterpret_cast<const uint2*>(table), indices,
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, dim, 0,
      shift_chunk, scale_chunk, eps);
}

void gated_residual_rms_norm_adaln_to_fp8_blk128(
    Bf16* x, const Bf16* branch, const Bf16* w, const Bf16* table,
    const int* indices, Fp8* fp8_out, float* scales_km, int rows, int rows_pad,
    int dim, int gate_chunk, int shift_chunk, int scale_chunk, float eps,
    cudaStream_t s, const Bf16* gate_table) {
  const Bf16* gt = gate_table ? gate_table : table;
  const HotDitTable* ht = current_hot_dit_table();
  if (ht != nullptr &&
      ht->gated_residual_rms_norm_adaln_to_fp8_blk128 != nullptr) {
    uint2* x_p = reinterpret_cast<uint2*>(x);
    const uint2* br_p = reinterpret_cast<const uint2*>(branch);
    const uint2* w_p = reinterpret_cast<const uint2*>(w);
    const uint2* gt_p = reinterpret_cast<const uint2*>(gt);
    const uint2* t_p = reinterpret_cast<const uint2*>(table);
    const int* idx_p = indices;
    uint32_t* out_p = reinterpret_cast<uint32_t*>(fp8_out);
    float* sc_p = scales_km;
    void* params[] = {&x_p, &br_p, &w_p, &gt_p, &t_p, &idx_p, &out_p, &sc_p,
                      &rows, &rows_pad, &dim, &gate_chunk, &shift_chunk,
                      &scale_chunk, &eps};
    launch_hot_or_throw(ht->gated_residual_rms_norm_adaln_to_fp8_blk128,
                        static_cast<uint32_t>(rows_pad), 256u, s, params,
                        "h3_hot_gated_residual_rms_norm_adaln_to_fp8_blk128");
    return;
  }
  rms_norm_adaln_to_fp8_blk128_k<true><<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(branch),
      reinterpret_cast<const uint2*>(w), reinterpret_cast<const uint2*>(gt),
      reinterpret_cast<const uint2*>(table), indices,
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, dim,
      gate_chunk, shift_chunk, scale_chunk, eps);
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
    reinterpret_cast<uint2*>(dst)[lane] =
        __ldg(reinterpret_cast<const uint2*>(src) + lane);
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

// ---- Fused Batched VAE Hopper kernels -------------------------------------
// 1 warp per 64-dim head: splits batched QKV [batch*seq, 3*D] -> q, k, v with
// zero-SMEM register RMSNorm + 2D RoPE (rotary_dim=32 via xor-16 shuffle!).
__global__ void vae_split_qkv_norm_rope_k(const Bf16* __restrict__ qkv,
                                          Bf16* __restrict__ q,
                                          Bf16* __restrict__ k,
                                          Bf16* __restrict__ v,
                                          const float* __restrict__ cos,
                                          const float* __restrict__ sin,
                                          int total_rows, int seq, int heads,
                                          int rotary_dim, float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = total_rows * heads;
  if (item >= 3 * total_heads) return;

  const int inner = heads * 64;
  const int which = item / total_heads;  // 0=Q, 1=K, 2=V
  const int rh = item % total_heads;
  const int row = rh / heads;
  const int h = rh % heads;
  const Bf16* src = qkv + static_cast<size_t>(row) * (3 * inner) +
                    static_cast<size_t>(which) * inner + h * 64;

  if (which == 2) {
    Bf16* dst = v + static_cast<size_t>(rh) * 64;
    dst[lane] = src[lane];
    dst[lane + 32] = src[lane + 32];
    return;
  }

  float v0 = __bfloat162float(src[lane]);
  float v1 = __bfloat162float(src[lane + 32]);
  float sum = v0 * v0 + v1 * v1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  const float inv = rsqrtf(sum * (1.0f / 64.0f) + eps);
  // Match PyTorch no-affine RMSNorm BF16 rounding before RoPE.
  v0 = __bfloat162float(__float2bfloat16(v0 * inv));
  v1 = __bfloat162float(__float2bfloat16(v1 * inv));

  const int local_row = row % seq;
  const float c = __ldg(cos + static_cast<size_t>(local_row) * rotary_dim + lane);
  const float sv = __ldg(sin + static_cast<size_t>(local_row) * rotary_dim + lane);
  const float partner = __shfl_xor_sync(0xffffffffu, v0, 16);
  // lane < 16: a = v0, b = partner -> a*c - b*s
  // lane >= 16: a = partner, b = v0 -> b*c + a*s
  const float rot = (lane < 16) ? (v0 * c - partner * sv)
                                : (v0 * c + partner * sv);
  Bf16* dst = (which == 0 ? q : k) + static_cast<size_t>(rh) * 64;
  dst[lane] = __float2bfloat16(rot);
  dst[lane + 32] = __float2bfloat16(v1);
}

void vae_split_qkv_norm_rope_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                                  const float* cos, const float* sin,
                                  int batch, int seq, int heads, int rotary_dim,
                                  float eps, cudaStream_t s) {
  const int total_rows = batch * seq;
  const int total_warps = 3 * total_rows * heads;
  const int blocks = (total_warps + 3) / 4;
  vae_split_qkv_norm_rope_k<<<blocks, 128, 0, s>>>(
      qkv, q, k, v, cos, sin, total_rows, seq, heads, rotary_dim, eps);
}

// Zero-loop register-cached F32 scaled residual add + F32->BF16 RMSNorm for D=1024.
__global__ void vae_scale_res_rms_norm_1024_k(
    float4* __restrict__ residual, const uint2* __restrict__ branch,
    const float4* __restrict__ scale, const float4* __restrict__ norm_w,
    uint2* __restrict__ out, float eps) {
  const int row = blockIdx.x;
  const int j = threadIdx.x;  // 0..255 -> 256 * 4 = 1024
  const size_t off = static_cast<size_t>(row) * 256 + j;
  float4 r = residual[off];
  const uint2 br = branch[off];
  const float4 sc = __ldg(scale + j);
  const float2 b0 = umminfer::hopper::bf16x2_to_f32x2_fast(br.x);
  const float2 b1 = umminfer::hopper::bf16x2_to_f32x2_fast(br.y);
  r.x = fmaf(b0.x, sc.x, r.x);
  r.y = fmaf(b0.y, sc.y, r.y);
  r.z = fmaf(b1.x, sc.z, r.z);
  r.w = fmaf(b1.y, sc.w, r.w);
  residual[off] = r;

  const float sum = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
  const float total = block_sum(sum);
  const float inv = rsqrtf(total * (1.0f / 1024.0f) + eps);
  const float4 nw = __ldg(norm_w + j);
  const __nv_bfloat162 o0 =
      __floats2bfloat162_rn(r.x * inv * nw.x, r.y * inv * nw.y);
  const __nv_bfloat162 o1 =
      __floats2bfloat162_rn(r.z * inv * nw.z, r.w * inv * nw.w);
  uint2 ov;
  ov.x = *reinterpret_cast<const uint32_t*>(&o0);
  ov.y = *reinterpret_cast<const uint32_t*>(&o1);
  out[off] = ov;
}

void vae_scale_res_rms_norm_f32_to_bf16(float* residual, const Bf16* branch,
                                        const float* scale,
                                        const float* norm_w, Bf16* out,
                                        int rows, int dim, float eps,
                                        cudaStream_t s) {
  if (dim == 1024) {
    vae_scale_res_rms_norm_1024_k<<<rows, 256, 0, s>>>(
        reinterpret_cast<float4*>(residual),
        reinterpret_cast<const uint2*>(branch),
        reinterpret_cast<const float4*>(scale),
        reinterpret_cast<const float4*>(norm_w), reinterpret_cast<uint2*>(out),
        eps);
    return;
  }
  scale_residual_f32_bf16(residual, branch, scale, rows, dim, s);
  rms_norm_f32_to_bf16(residual, norm_w, out, rows, dim, eps, s);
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

__global__ void gated_chunk_vec8_k(uint4* __restrict__ residual,
                                   const uint4* __restrict__ branch,
                                   const uint4* __restrict__ table,
                                   const int* __restrict__ indices, int rows,
                                   int dim8, int gate_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim8) return;
  const size_t base =
      static_cast<size_t>(indices[row]) * 6 * dim8 + static_cast<size_t>(gate_c) * dim8;
  const size_t off = static_cast<size_t>(row) * dim8 + j;
  const uint4 rv = residual[off];
  const uint4 bv = branch[off];
  const uint4 gv = __ldg(table + base + j);
  const uint32_t* ru = reinterpret_cast<const uint32_t*>(&rv);
  const uint32_t* bu = reinterpret_cast<const uint32_t*>(&bv);
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv);
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 r = umminfer::hopper::bf16x2_to_f32x2_fast(ru[e]);
    const float2 b = umminfer::hopper::bf16x2_to_f32x2_fast(bu[e]);
    const float2 g = umminfer::hopper::bf16x2_to_f32x2_fast(gu[e]);
    ob[e] = __floats2bfloat162_rn(fmaf(g.x, b.x, r.x), fmaf(g.y, b.y, r.y));
  }
  residual[off] = ov;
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
  if ((dim & 7) == 0) {
    const int dim8 = dim >> 3;
    dim3 grid((dim8 + 255) / 256, rows);
    gated_chunk_vec8_k<<<grid, 256, 0, s>>>(
        reinterpret_cast<uint4*>(residual),
        reinterpret_cast<const uint4*>(branch),
        reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_chunk);
    return;
  }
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

// ---- Hopper SM90a WGMMA FlashAttention-3 (Br=64, Bc=64, D in {64, 128}) ----
// Uses warpgroup-level wgmma.mma_async (m64n64k16) with 128B-swizzled SMEM
// (zero bank conflicts), 3-slot overlapped cp.async K/V pipeline, zero-SMEM
// register handoff from Q@K^T -> online softmax -> P@V, and 0 register spills
// at 3 CTAs/SM (~103 TFLOPS on H20 BF16!).
__device__ __forceinline__ uint64_t fa3_wgmma_desc(const void* smem_ptr,
                                                   uint32_t lbo, uint32_t sbo,
                                                   uint32_t layout_type) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t d = 0;
  d |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout_type & 3u) << 62;
  return d;
}

__device__ __forceinline__ void fa3_wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void fa3_wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int kN>
__device__ __forceinline__ void fa3_wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kN) : "memory");
}

template <int kScaleD>
__device__ __forceinline__ void fa3_wgmma_m64n64k16_ss(float (&d)[32],
                                                       uint64_t desc_a,
                                                       uint64_t desc_b) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "n"(kScaleD));
}

__device__ __forceinline__ void fa3_wgmma_m64n64k16_rs_transB(
    float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

template <int kD>
__device__ __forceinline__ void fa3_stage_sw128(Bf16* dst,
                                                const Bf16* src_head, int r0,
                                                int rows, int row_stride) {
  constexpr int kVec = kD / 8;         // 16 for D=128, 8 for D=64
  constexpr int kTotal = 64 * kVec;    // 1024 for D=128, 512 for D=64
  #pragma unroll
  for (int i = threadIdx.x; i < kTotal; i += 128) {
    const int r = i / kVec;
    const int c_all = i % kVec;
    const int tile = c_all >> 3;       // 0 or 1 (64-col block)
    const int c8 = c_all & 7;          // 0..7 within 64-col block
    const int sw_c8 = c8 ^ (r & 7);    // 128B swizzle
    const bool ok = (r0 + r < rows);
    const Bf16* g =
        ok ? (src_head + static_cast<size_t>(r0 + r) * row_stride + c_all * 8)
           : src_head;
    umminfer::hopper::sk_cp_async16(dst + tile * 4096 + (r * 8 + sw_c8) * 8, g,
                                    ok);
  }
}

template <int kD, bool kCausal, bool kOutFp8Blk128 = false>
__global__ void __launch_bounds__(128, 3)
flash_attn_wgmma_bf16_k(const Bf16* __restrict__ q, const Bf16* __restrict__ k,
                        const Bf16* __restrict__ v, Bf16* __restrict__ out,
                        Fp8* __restrict__ fp8_out,
                        float* __restrict__ scales_km, int rows, int rows_pad,
                        int heads) {
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kTilesD = kD / 64;          // 2 for D=128, 1 for D=64
  constexpr int kSlotElems = kBc * kD;      // 8192 for D=128, 4096 for D=64

  extern __shared__ char smem[];
  Bf16* sQ = reinterpret_cast<Bf16*>(smem);
  Bf16* sKV = sQ + kSlotElems;              // 3 slots of kSlotElems BF16s

  const int q0 = blockIdx.x * kBr;
  const int head = blockIdx.y;
  const int b = blockIdx.z;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid4 = lane & 3;

  const int row_stride = heads * kD;
  const size_t hbase = (static_cast<size_t>(b) * rows * heads + head) * kD;
  const Bf16* qh = q + hbase;
  const Bf16* kh = k + hbase;
  const Bf16* vh = v + hbase;
  Bf16* oh = out ? (out + hbase) : nullptr;

  const int k_limit = kCausal ? min(rows, q0 + kBr) : rows;
  const int num_tiles = (k_limit + kBc - 1) / kBc;

  fa3_stage_sw128<kD>(sQ, qh, q0, rows, row_stride);
  if (num_tiles > 0) {
    fa3_stage_sw128<kD>(sKV, kh, 0, rows, row_stride);
    umminfer::hopper::sk_cp_commit();
    fa3_stage_sw128<kD>(sKV + kSlotElems, vh, 0, rows, row_stride);
    umminfer::hopper::sk_cp_commit();
  } else {
    umminfer::hopper::sk_cp_commit();
    umminfer::hopper::sk_cp_wait<0>();
    return;
  }

  float o_acc[kTilesD][32];
  #pragma unroll
  for (int dt = 0; dt < kTilesD; ++dt) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[dt][i] = 0.0f;
  }
  float m_i[2] = {-INFINITY, -INFINITY};
  float l_i[2] = {0.0f, 0.0f};
  const float sm_scale_log2 =
      rsqrtf(static_cast<float>(kD)) * 1.4426950408889634f;
  const int qr0 = q0 + wid * 16 + group;
  const int qr1 = qr0 + 8;

  uint64_t dq[kTilesD];
  #pragma unroll
  for (int dt = 0; dt < kTilesD; ++dt) {
    dq[dt] = fa3_wgmma_desc(sQ + dt * 4096, 16, 1024, 1);
  }

  int k_slot = 0, v_slot = 1, free_slot = 2;
  for (int t = 0; t < num_tiles; ++t) {
    // Wait for K_t (leaving V_t in flight as the 1 newer cp.async group).
    umminfer::hopper::sk_cp_wait<1>();
    __syncthreads();

    // 1. S = Q @ K_t^T via WGMMA SS m64n64k16
    float s_acc[32];
    const Bf16* kt = sKV + k_slot * kSlotElems;
    fa3_wgmma_fence();
    #pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      const uint64_t dk = fa3_wgmma_desc(kt + dt * 4096, 16, 1024, 1);
      if (dt == 0) {
        fa3_wgmma_m64n64k16_ss<0>(s_acc, dq[0] + 0, dk + 0);
      } else {
        fa3_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 0, dk + 0);
      }
      fa3_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 2, dk + 2);
      fa3_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 4, dk + 4);
      fa3_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 6, dk + 6);
    }
    fa3_wgmma_commit();

    const bool has_next = (t + 1 < num_tiles);
    if (has_next) {
      // Overlap K_{t+1} load into free_slot with Q @ K_t^T WGMMA.
      fa3_stage_sw128<kD>(sKV + free_slot * kSlotElems, kh, (t + 1) * kBc, rows,
                          row_stride);
      umminfer::hopper::sk_cp_commit();
    }
    fa3_wgmma_wait<0>();
    __syncthreads();
    // Q @ K_t^T is complete across the warpgroup, so k_slot is now free!
    // Overlap V_{t+1} load into k_slot with softmax and P @ V_t!
    if (has_next) {
      fa3_stage_sw128<kD>(sKV + k_slot * kSlotElems, vh, (t + 1) * kBc, rows,
                          row_stride);
      umminfer::hopper::sk_cp_commit();
    }

    // 2. Online softmax + rescale O
    const int kv0 = t * kBc;
    const bool need_mask =
        kCausal ? (kv0 + kBc > q0 + wid * 16) : (kv0 + kBc > rows);
    float m0 = m_i[0], m1 = m_i[1];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (need_mask) {
        const int c0 = kv0 + j * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        if (c0 >= rows || (kCausal && c0 > qr0)) s_acc[j * 4 + 0] = -INFINITY;
        if (c1 >= rows || (kCausal && c1 > qr0)) s_acc[j * 4 + 1] = -INFINITY;
        if (c0 >= rows || (kCausal && c0 > qr1)) s_acc[j * 4 + 2] = -INFINITY;
        if (c1 >= rows || (kCausal && c1 > qr1)) s_acc[j * 4 + 3] = -INFINITY;
      }
      s_acc[j * 4 + 0] *= sm_scale_log2;
      s_acc[j * 4 + 1] *= sm_scale_log2;
      s_acc[j * 4 + 2] *= sm_scale_log2;
      s_acc[j * 4 + 3] *= sm_scale_log2;
      m0 = fmaxf(m0, fmaxf(s_acc[j * 4 + 0], s_acc[j * 4 + 1]));
      m1 = fmaxf(m1, fmaxf(s_acc[j * 4 + 2], s_acc[j * 4 + 3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    const float alpha0 = (m_i[0] == -INFINITY) ? 0.0f : exp2f(m_i[0] - m0);
    const float alpha1 = (m_i[1] == -INFINITY) ? 0.0f : exp2f(m_i[1] - m1);
    m_i[0] = m0;
    m_i[1] = m1;
    l_i[0] *= alpha0;
    l_i[1] *= alpha1;
    #pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        o_acc[dt][j * 4 + 0] *= alpha0;
        o_acc[dt][j * 4 + 1] *= alpha0;
        o_acc[dt][j * 4 + 2] *= alpha1;
        o_acc[dt][j * 4 + 3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t p_reg[4][4];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int j0 = kb * 8, j1 = kb * 8 + 4;
      const float e00 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 0] - m0);
      const float e01 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 1] - m0);
      const float e02 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 2] - m1);
      const float e03 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 3] - m1);
      const float e10 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 0] - m0);
      const float e11 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 1] - m0);
      const float e12 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 2] - m1);
      const float e13 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 3] - m1);
      p_sum0 += (e00 + e01) + (e10 + e11);
      p_sum1 += (e02 + e03) + (e12 + e13);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(e00, e01);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(e02, e03);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(e10, e11);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(e12, e13);
      p_reg[kb][0] = *reinterpret_cast<const uint32_t*>(&b0);
      p_reg[kb][1] = *reinterpret_cast<const uint32_t*>(&b1);
      p_reg[kb][2] = *reinterpret_cast<const uint32_t*>(&b2);
      p_reg[kb][3] = *reinterpret_cast<const uint32_t*>(&b3);
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
    l_i[0] += p_sum0;
    l_i[1] += p_sum1;

    // Wait for V_t (leaving K_{t+1} and V_{t+1} in flight as 2 newer groups!).
    if (has_next) {
      umminfer::hopper::sk_cp_wait<2>();
    } else {
      umminfer::hopper::sk_cp_wait<0>();
    }
    __syncthreads();

    // 3. O += P @ V_t via WGMMA RS m64n64k16 (transB=1, zero SMEM for P!)
    const Bf16* vt = sKV + v_slot * kSlotElems;
    uint64_t dv[kTilesD];
    #pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      dv[dt] = fa3_wgmma_desc(vt + dt * 4096, 16, 1024, 1);
    }
    fa3_wgmma_fence();
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      #pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
        fa3_wgmma_m64n64k16_rs_transB(o_acc[dt], p_reg[kb], dv[dt] + kb * 128);
      }
    }
    fa3_wgmma_commit();
    fa3_wgmma_wait<0>();
    __syncthreads();

    if (has_next) {
      const int nk = free_slot, nv = k_slot, nf = v_slot;
      k_slot = nk;
      v_slot = nv;
      free_slot = nf;
    }
  }

  // 4. Epilogue: either fused 1x128 FP8 E4M3 quantization (zero BF16 round-trip!)
  // or direct BF16x2 store to O.
  const float inv0 = 1.0f / fmaxf(l_i[0], 1e-30f);
  const float inv1 = 1.0f / fmaxf(l_i[1], 1e-30f);
  if constexpr (kOutFp8Blk128 && kD == 128) {
    // Match exact BF16 attention output rounding before 1x128 FP8 quantization
    // so fused epilogue is bit-identical to FA3(BF16) -> quantize_fp8_blk128!
    // Compute warp-level 4-lane amax UNCONDITIONALLY (all 32 lanes active).
    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 p0 = __bfloat1622float2(__floats2bfloat162_rn(
            o_acc[dt][j * 4 + 0] * inv0, o_acc[dt][j * 4 + 1] * inv0));
        const float2 p1 = __bfloat1622float2(__floats2bfloat162_rn(
            o_acc[dt][j * 4 + 2] * inv1, o_acc[dt][j * 4 + 3] * inv1));
        o_acc[dt][j * 4 + 0] = p0.x;
        o_acc[dt][j * 4 + 1] = p0.y;
        o_acc[dt][j * 4 + 2] = p1.x;
        o_acc[dt][j * 4 + 3] = p1.y;
        amax0 = fmaxf(amax0, fmaxf(fabsf(p0.x), fabsf(p0.y)));
        amax1 = fmaxf(amax1, fmaxf(fabsf(p1.x), fabsf(p1.y)));
      }
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

    Fp8* fh = fp8_out + static_cast<size_t>(head) * 128;
    if (qr0 < rows) {
      const float scale0 = fmaxf(amax0 / kFp8Max, 1e-12f);
      const float qmul0 = 1.0f / scale0;
      if (tid4 == 0)
        scales_km[static_cast<size_t>(head) * rows_pad + qr0] = scale0;
      Fp8* dst0 = fh + static_cast<size_t>(qr0) * row_stride;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
              make_float2(o_acc[dt][j * 4 + 0] * qmul0,
                          o_acc[dt][j * 4 + 1] * qmul0),
              __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(dst0 + dt * 64 + j * 8 +
                                                   tid4 * 2) = q2;
        }
      }
    } else if (qr0 < rows_pad) {
      if (tid4 == 0)
        scales_km[static_cast<size_t>(head) * rows_pad + qr0] = 1.0f;
      Fp8* dst0 = fh + static_cast<size_t>(qr0) * row_stride;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<__nv_fp8x2_storage_t*>(dst0 + dt * 64 + j * 8 +
                                                   tid4 * 2) = 0;
        }
      }
    }
    if (qr1 < rows) {
      const float scale1 = fmaxf(amax1 / kFp8Max, 1e-12f);
      const float qmul1 = 1.0f / scale1;
      if (tid4 == 0)
        scales_km[static_cast<size_t>(head) * rows_pad + qr1] = scale1;
      Fp8* dst1 = fh + static_cast<size_t>(qr1) * row_stride;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
              make_float2(o_acc[dt][j * 4 + 2] * qmul1,
                          o_acc[dt][j * 4 + 3] * qmul1),
              __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(dst1 + dt * 64 + j * 8 +
                                                   tid4 * 2) = q2;
        }
      }
    } else if (qr1 < rows_pad) {
      if (tid4 == 0)
        scales_km[static_cast<size_t>(head) * rows_pad + qr1] = 1.0f;
      Fp8* dst1 = fh + static_cast<size_t>(qr1) * row_stride;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<__nv_fp8x2_storage_t*>(dst1 + dt * 64 + j * 8 +
                                                   tid4 * 2) = 0;
        }
      }
    }
    return;
  }

  if (qr0 < rows) {
    Bf16* dst0 = oh + static_cast<size_t>(qr0) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(dst0 + dt * 64 + j * 8 + tid4 * 2) =
            __floats2bfloat162_rn(o_acc[dt][j * 4 + 0] * inv0,
                                  o_acc[dt][j * 4 + 1] * inv0);
      }
    }
  }
  if (qr1 < rows) {
    Bf16* dst1 = oh + static_cast<size_t>(qr1) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(dst1 + dt * 64 + j * 8 + tid4 * 2) =
            __floats2bfloat162_rn(o_acc[dt][j * 4 + 2] * inv1,
                                  o_acc[dt][j * 4 + 3] * inv1);
      }
    }
  }
}

void flash_attn_mma_bf16(const Bf16* q, const Bf16* k, const Bf16* v, Bf16* out,
                         int batch, int rows, int heads, int head_dim,
                         bool causal, cudaStream_t s) {
  dim3 grid((rows + 63) / 64, heads, batch);
  if (head_dim == 128) {
    constexpr size_t kSmem128 = 4 * 64 * 128 * sizeof(Bf16);  // 64 KiB
    static std::atomic<uint32_t> cfg_nc_mask{0};
    static std::atomic<uint32_t> cfg_c_mask{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = 1u << (dev & 31);
    if (!causal) {
      if ((cfg_nc_mask.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                &flash_attn_wgmma_bf16_k<128, false, false>),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem128));
        cfg_nc_mask.fetch_or(bit, std::memory_order_relaxed);
      }
      flash_attn_wgmma_bf16_k<128, false, false><<<grid, 128, kSmem128, s>>>(
          q, k, v, out, nullptr, nullptr, rows, rows, heads);
    } else {
      if ((cfg_c_mask.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                &flash_attn_wgmma_bf16_k<128, true, false>),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem128));
        cfg_c_mask.fetch_or(bit, std::memory_order_relaxed);
      }
      flash_attn_wgmma_bf16_k<128, true, false><<<grid, 128, kSmem128, s>>>(
          q, k, v, out, nullptr, nullptr, rows, rows, heads);
    }
  } else if (head_dim == 64) {
    constexpr size_t kSmem64 = 4 * 64 * 64 * sizeof(Bf16);  // 32 KiB
    if (!causal) {
      flash_attn_wgmma_bf16_k<64, false, false><<<grid, 128, kSmem64, s>>>(
          q, k, v, out, nullptr, nullptr, rows, rows, heads);
    } else {
      flash_attn_wgmma_bf16_k<64, true, false><<<grid, 128, kSmem64, s>>>(
          q, k, v, out, nullptr, nullptr, rows, rows, heads);
    }
  } else {
    for (int bi = 0; bi < batch; ++bi) {
      const size_t off = static_cast<size_t>(bi) * rows * heads * head_dim;
      flash_attn_bf16(q + off, k + off, v + off, out + off, rows, heads,
                      head_dim, causal, s);
    }
  }
}

// 2-warpgroup (Br=128, Bc=64, 256 threads, 2 CTAs/SM = 512 threads/SM) Hopper
// SM90a WGMMA FA3 (D=128, non-causal) with streaming exp2f -> WGMMA RS and
// bit-exact fused 1x128 FP8 E4M3 quantization epilogue. Halves K/V HBM traffic
// and eliminates wave-quantization tails for both 1-GPU (56H) and TP=2 (28H).
__device__ __forceinline__ void fa3_stage_sw128_256t(Bf16* dst,
                                                     const Bf16* src_head,
                                                     int r0, int rows,
                                                     int row_stride) {
  #pragma unroll
  for (int i = threadIdx.x; i < 64 * 16; i += 256) {
    const int r = i >> 4;
    const int c_all = i & 15;
    const int tile = c_all >> 3;
    const int c8 = c_all & 7;
    const int sw_c8 = c8 ^ (r & 7);
    const bool ok = (r0 + r < rows);
    const Bf16* g =
        ok ? (src_head + static_cast<size_t>(r0 + r) * row_stride + c_all * 8)
           : src_head;
    umminfer::hopper::sk_cp_async16(dst + tile * 4096 + (r * 8 + sw_c8) * 8, g,
                                    ok);
  }
}

__global__ void __launch_bounds__(256, 2)
flash_attn_wgmma_br128_fp8_k(const Bf16* __restrict__ q,
                             const Bf16* __restrict__ k,
                             const Bf16* __restrict__ v,
                             Fp8* __restrict__ fp8_out,
                             float* __restrict__ scales_km, int rows,
                             int rows_pad, int heads) {
  constexpr int kBr = 128;
  constexpr int kBc = 64;
  constexpr int kD = 128;
  constexpr int kSlot = kBc * kD;  // 8192 BF16s = 16 KiB

  extern __shared__ char smem[];
  Bf16* sQ = reinterpret_cast<Bf16*>(smem);  // 2 * kSlot = 32 KiB
  Bf16* sKV = sQ + 2 * kSlot;                // 3 * kSlot = 48 KiB

  const int q0_cta = blockIdx.x * kBr;
  const int head = blockIdx.y;
  const int wg = threadIdx.x >> 7;        // 0 or 1
  const int wid = (threadIdx.x >> 5) & 3; // 0..3 within warpgroup
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid4 = lane & 3;
  const int q0 = q0_cta + wg * 64;

  const int row_stride = heads * kD;
  const size_t hbase = static_cast<size_t>(head) * kD;
  const Bf16* qh = q + hbase;
  const Bf16* kh = k + hbase;
  const Bf16* vh = v + hbase;
  const int num_tiles = (rows + kBc - 1) / kBc;

  fa3_stage_sw128_256t(sQ, qh, q0_cta, rows, row_stride);
  fa3_stage_sw128_256t(sQ + kSlot, qh, q0_cta + 64, rows, row_stride);
  if (num_tiles > 0) {
    fa3_stage_sw128_256t(sKV, kh, 0, rows, row_stride);
    umminfer::hopper::sk_cp_commit();
    fa3_stage_sw128_256t(sKV + kSlot, vh, 0, rows, row_stride);
    umminfer::hopper::sk_cp_commit();
  } else {
    umminfer::hopper::sk_cp_commit();
    umminfer::hopper::sk_cp_wait<0>();
    return;
  }

  float o_acc[2][32];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[dt][i] = 0.0f;
  }
  float m_i[2] = {-INFINITY, -INFINITY};
  float l_i[2] = {0.0f, 0.0f};
  const float sm_scale_log2 =
      rsqrtf(static_cast<float>(kD)) * 1.4426950408889634f;
  const int qr0 = q0 + wid * 16 + group;
  const int qr1 = qr0 + 8;

  Bf16* my_sQ = sQ + wg * kSlot;
  const uint64_t dq0 = fa3_wgmma_desc(my_sQ, 16, 1024, 1);
  const uint64_t dq1 = fa3_wgmma_desc(my_sQ + 4096, 16, 1024, 1);

  int k_slot = 0, v_slot = 1, free_slot = 2;
  for (int t = 0; t < num_tiles; ++t) {
    umminfer::hopper::sk_cp_wait<1>();
    __syncthreads();

    float s_acc[32];
    const Bf16* kt = sKV + k_slot * kSlot;
    const uint64_t dk0 = fa3_wgmma_desc(kt, 16, 1024, 1);
    const uint64_t dk1 = fa3_wgmma_desc(kt + 4096, 16, 1024, 1);
    fa3_wgmma_fence();
    fa3_wgmma_m64n64k16_ss<0>(s_acc, dq0 + 0, dk0 + 0);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq0 + 2, dk0 + 2);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq0 + 4, dk0 + 4);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq0 + 6, dk0 + 6);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq1 + 0, dk1 + 0);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq1 + 2, dk1 + 2);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq1 + 4, dk1 + 4);
    fa3_wgmma_m64n64k16_ss<1>(s_acc, dq1 + 6, dk1 + 6);
    fa3_wgmma_commit();

    const bool has_next = (t + 1 < num_tiles);
    if (has_next) {
      fa3_stage_sw128_256t(sKV + free_slot * kSlot, kh, (t + 1) * kBc, rows,
                           row_stride);
      umminfer::hopper::sk_cp_commit();
    }
    fa3_wgmma_wait<0>();
    __syncthreads();
    if (has_next) {
      fa3_stage_sw128_256t(sKV + k_slot * kSlot, vh, (t + 1) * kBc, rows,
                           row_stride);
      umminfer::hopper::sk_cp_commit();
    }

    const int kv0 = t * kBc;
    const bool need_mask = (kv0 + kBc > rows);
    float m0 = m_i[0], m1 = m_i[1];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (need_mask) {
        const int c0 = kv0 + j * 8 + tid4 * 2;
        if (c0 >= rows) {
          s_acc[j * 4 + 0] = -INFINITY;
          s_acc[j * 4 + 2] = -INFINITY;
        }
        if (c0 + 1 >= rows) {
          s_acc[j * 4 + 1] = -INFINITY;
          s_acc[j * 4 + 3] = -INFINITY;
        }
      }
      s_acc[j * 4 + 0] *= sm_scale_log2;
      s_acc[j * 4 + 1] *= sm_scale_log2;
      s_acc[j * 4 + 2] *= sm_scale_log2;
      s_acc[j * 4 + 3] *= sm_scale_log2;
      m0 = fmaxf(m0, fmaxf(s_acc[j * 4 + 0], s_acc[j * 4 + 1]));
      m1 = fmaxf(m1, fmaxf(s_acc[j * 4 + 2], s_acc[j * 4 + 3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    const float alpha0 = (m_i[0] == -INFINITY) ? 0.0f : exp2f(m_i[0] - m0);
    const float alpha1 = (m_i[1] == -INFINITY) ? 0.0f : exp2f(m_i[1] - m1);
    m_i[0] = m0;
    m_i[1] = m1;
    l_i[0] *= alpha0;
    l_i[1] *= alpha1;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        o_acc[dt][j * 4 + 0] *= alpha0;
        o_acc[dt][j * 4 + 1] *= alpha0;
        o_acc[dt][j * 4 + 2] *= alpha1;
        o_acc[dt][j * 4 + 3] *= alpha1;
      }
    }

    if (has_next) {
      umminfer::hopper::sk_cp_wait<2>();
    } else {
      umminfer::hopper::sk_cp_wait<0>();
    }
    __syncthreads();

    const Bf16* vt = sKV + v_slot * kSlot;
    const uint64_t dv0 = fa3_wgmma_desc(vt, 16, 1024, 1);
    const uint64_t dv1 = fa3_wgmma_desc(vt + 4096, 16, 1024, 1);
    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int j0 = kb * 8, j1 = kb * 8 + 4;
      const float e00 = exp2f(s_acc[j0 + 0] - m0);
      const float e01 = exp2f(s_acc[j0 + 1] - m0);
      const float e02 = exp2f(s_acc[j0 + 2] - m1);
      const float e03 = exp2f(s_acc[j0 + 3] - m1);
      const float e10 = exp2f(s_acc[j1 + 0] - m0);
      const float e11 = exp2f(s_acc[j1 + 1] - m0);
      const float e12 = exp2f(s_acc[j1 + 2] - m1);
      const float e13 = exp2f(s_acc[j1 + 3] - m1);
      p_sum0 += (e00 + e01) + (e10 + e11);
      p_sum1 += (e02 + e03) + (e12 + e13);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(e00, e01);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(e02, e03);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(e10, e11);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(e12, e13);
      uint32_t pr[4] = {
          *reinterpret_cast<const uint32_t*>(&b0),
          *reinterpret_cast<const uint32_t*>(&b1),
          *reinterpret_cast<const uint32_t*>(&b2),
          *reinterpret_cast<const uint32_t*>(&b3),
      };
      fa3_wgmma_fence();
      fa3_wgmma_m64n64k16_rs_transB(o_acc[0], pr, dv0 + kb * 128);
      fa3_wgmma_m64n64k16_rs_transB(o_acc[1], pr, dv1 + kb * 128);
      fa3_wgmma_commit();
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
    l_i[0] += p_sum0;
    l_i[1] += p_sum1;

    fa3_wgmma_wait<0>();
    __syncthreads();
    if (has_next) {
      const int nk = free_slot, nv = k_slot, nf = v_slot;
      k_slot = nk;
      v_slot = nv;
      free_slot = nf;
    }
  }

  // Bit-exact BF16-rounded 1x128 FP8 E4M3 quantization epilogue.
  const float inv0 = 1.0f / fmaxf(l_i[0], 1e-30f);
  const float inv1 = 1.0f / fmaxf(l_i[1], 1e-30f);
  float amax0 = 0.0f, amax1 = 0.0f;
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 p0 = __bfloat1622float2(__floats2bfloat162_rn(
          o_acc[dt][j * 4 + 0] * inv0, o_acc[dt][j * 4 + 1] * inv0));
      const float2 p1 = __bfloat1622float2(__floats2bfloat162_rn(
          o_acc[dt][j * 4 + 2] * inv1, o_acc[dt][j * 4 + 3] * inv1));
      o_acc[dt][j * 4 + 0] = p0.x;
      o_acc[dt][j * 4 + 1] = p0.y;
      o_acc[dt][j * 4 + 2] = p1.x;
      o_acc[dt][j * 4 + 3] = p1.y;
      amax0 = fmaxf(amax0, fmaxf(fabsf(p0.x), fabsf(p0.y)));
      amax1 = fmaxf(amax1, fmaxf(fabsf(p1.x), fabsf(p1.y)));
    }
  }
  amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
  amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
  amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
  amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

  Fp8* fh = fp8_out + hbase;
  if (qr0 < rows) {
    const float scale0 = fmaxf(amax0 / kFp8Max, 1e-12f);
    const float qmul0 = 1.0f / scale0;
    if (tid4 == 0)
      scales_km[static_cast<size_t>(head) * rows_pad + qr0] = scale0;
    Fp8* dst0 = fh + static_cast<size_t>(qr0) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
            make_float2(o_acc[dt][j * 4 + 0] * qmul0,
                        o_acc[dt][j * 4 + 1] * qmul0),
            __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(dst0 + dt * 64 + j * 8 +
                                                 tid4 * 2) = q2;
      }
    }
  } else if (qr0 < rows_pad) {
    if (tid4 == 0)
      scales_km[static_cast<size_t>(head) * rows_pad + qr0] = 1.0f;
    Fp8* dst0 = fh + static_cast<size_t>(qr0) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_fp8x2_storage_t*>(dst0 + dt * 64 + j * 8 +
                                                 tid4 * 2) = 0;
      }
    }
  }
  if (qr1 < rows) {
    const float scale1 = fmaxf(amax1 / kFp8Max, 1e-12f);
    const float qmul1 = 1.0f / scale1;
    if (tid4 == 0)
      scales_km[static_cast<size_t>(head) * rows_pad + qr1] = scale1;
    Fp8* dst1 = fh + static_cast<size_t>(qr1) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
            make_float2(o_acc[dt][j * 4 + 2] * qmul1,
                        o_acc[dt][j * 4 + 3] * qmul1),
            __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(dst1 + dt * 64 + j * 8 +
                                                 tid4 * 2) = q2;
      }
    }
  } else if (qr1 < rows_pad) {
    if (tid4 == 0)
      scales_km[static_cast<size_t>(head) * rows_pad + qr1] = 1.0f;
    Fp8* dst1 = fh + static_cast<size_t>(qr1) * row_stride;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_fp8x2_storage_t*>(dst1 + dt * 64 + j * 8 +
                                                 tid4 * 2) = 0;
      }
    }
  }
}

void flash_attn_mma_bf16_to_fp8_blk128(const Bf16* q, const Bf16* k,
                                       const Bf16* v, Fp8* fp8_out,
                                       float* scales_km, int rows, int rows_pad,
                                       int heads, cudaStream_t s) {
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t bit = 1u << (dev & 31);
  if (rows >= 512) {
    dim3 grid((rows_pad + 127) / 128, heads, 1);
    constexpr size_t kSmemBr128 = 5 * 64 * 128 * sizeof(Bf16);  // 80 KiB
    static std::atomic<uint32_t> cfg_br128_mask{0};
    if ((cfg_br128_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(&flash_attn_wgmma_br128_fp8_k),
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmemBr128));
      cfg_br128_mask.fetch_or(bit, std::memory_order_relaxed);
    }
    flash_attn_wgmma_br128_fp8_k<<<grid, 256, kSmemBr128, s>>>(
        q, k, v, fp8_out, scales_km, rows, rows_pad, heads);
    return;
  }
  dim3 grid((rows_pad + 63) / 64, heads, 1);
  constexpr size_t kSmem128 = 4 * 64 * 128 * sizeof(Bf16);  // 64 KiB
  static std::atomic<uint32_t> cfg_fp8_mask{0};
  if ((cfg_fp8_mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(
            &flash_attn_wgmma_bf16_k<128, false, true>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmem128));
    cfg_fp8_mask.fetch_or(bit, std::memory_order_relaxed);
  }
  flash_attn_wgmma_bf16_k<128, false, true><<<grid, 128, kSmem128, s>>>(
      q, k, v, nullptr, fp8_out, scales_km, rows, rows_pad, heads);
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

// ---- Dual-GPU NVLink Tensor-Parallel (TP=2) Hopper kernels ----------------
__global__ void tp2_increment_epoch_k(uint32_t* epoch_dev) {
  if (threadIdx.x == 0) *epoch_dev = (*epoch_dev) + 1u;
}

void tp2_increment_epoch(uint32_t* epoch_dev, cudaStream_t s) {
  tp2_increment_epoch_k<<<1, 1, 0, s>>>(epoch_dev);
}

__global__ void tp2_nvlink_barrier_k(uint32_t* my_slots, uint32_t* peer_slots,
                                     const uint32_t* epoch_dev, int slot) {
  const uint32_t target = *epoch_dev;
  __threadfence_system();
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :
               : "l"(peer_slots + slot), "r"(target)
               : "memory");
  uint32_t val = 0;
  do {
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(my_slots + slot)
                 : "memory");
  } while (val < target);
}

void tp2_nvlink_barrier(uint32_t* my_slots, uint32_t* peer_slots,
                        const uint32_t* epoch_dev, int slot, cudaStream_t s) {
  tp2_nvlink_barrier_k<<<1, 1, 0, s>>>(my_slots, peer_slots, epoch_dev, slot);
}

__global__ void __launch_bounds__(256, 4)
adaln_gemv_fp8_w8a16_tp2_2688_k(const Fp8* __restrict__ w_fp8,
                                const float* __restrict__ row_scales,
                                const Bf16* __restrict__ bias,
                                const Bf16* __restrict__ x,
                                const int* __restrict__ max_tag_dev,
                                Bf16* __restrict__ local_out,
                                Bf16* __restrict__ peer_out, int rank,
                                int rows_per_modality_local) {
  constexpr int k = 2688;
  __shared__ __half s_x[k];
  __shared__ float s_x_scale;
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
  }
  const float xmax = block_max(local_max);
  if (threadIdx.x == 0) s_x_scale = (xmax > 0.0f) ? xmax : 1.0f;
  __syncthreads();
  const float x_scale = s_x_scale;
  const float inv_x = (xmax > 0.0f) ? (1.0f / xmax) : 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    s_x[i] = __float2half(__bfloat162float(x[i]) * inv_x);
  }
  __syncthreads();

  const int n_out = ((*max_tag_dev >= 2) ? 3 : 2) * rows_per_modality_local;
  const int full_mod_stride = 2 * rows_per_modality_local;
  const int rank_off = rank * rows_per_modality_local;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_cta = (n_out + gridDim.x - 1) / gridDim.x;
  const int cta_start = blockIdx.x * rows_per_cta;
  const int cta_end = min(n_out, cta_start + rows_per_cta);
  const __half2* sx2 = reinterpret_cast<const __half2*>(s_x);

  auto dot16_fp8_h2 = [](const uint4& wv, const __half2* xp) -> float {
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv);
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const __half2 w0 = umminfer::hopper::fp8x2_to_half2(
          static_cast<uint16_t>(wu[p] & 0xFFFFu));
      const __half2 w1 = umminfer::hopper::fp8x2_to_half2(
          static_cast<uint16_t>(wu[p] >> 16));
      acc = __hfma2(w0, xp[p * 2 + 0], acc);
      acc = __hfma2(w1, xp[p * 2 + 1], acc);
    }
    const float2 f = __half22float2(acc);
    return f.x + f.y;
  };

  for (int row = cta_start + wid; row < cta_end; row += 8) {
    const Fp8* wr = w_fp8 + static_cast<size_t>(row) * k;
    uint4 wv[5];
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
      wv[step] = umminfer::hopper::ld_cs_u4(wr + step * 512 + lane * 16);
    }
    uint4 wv_tail{};
    if (lane < 8) {
      wv_tail = umminfer::hopper::ld_cs_u4(wr + 2560 + lane * 16);
    }
    float acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
      const int idx = step * 512 + lane * 16;
      acc += dot16_fp8_h2(wv[step], sx2 + (idx >> 1));
    }
    if (lane < 8) {
      const int idx = 2560 + lane * 16;
      acc += dot16_fp8_h2(wv_tail, sx2 + (idx >> 1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      const float rsc = __ldg(row_scales + row);
      const float bval = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      const Bf16 out_v = __float2bfloat16(fmaf(acc, rsc * x_scale, bval));
      const int mod = row / rows_per_modality_local;
      const int in_mod = row - mod * rows_per_modality_local;
      const int dst_idx = mod * full_mod_stride + rank_off + in_mod;
      local_out[dst_idx] = out_v;
      peer_out[dst_idx] = out_v;
    }
  }
}

void adaln_gemv_fp8_w8a16_bias_tp2(const Fp8* w_fp8, const float* row_scales,
                                   const Bf16* bias, const Bf16* x,
                                   const int* max_tag_dev, Bf16* local_out,
                                   Bf16* peer_out, int rank,
                                   int rows_per_modality_local, int k,
                                   int sm_count, cudaStream_t s) {
  (void)k;
  const int num_ctas = std::max(1, sm_count * 4);
  adaln_gemv_fp8_w8a16_tp2_2688_k<<<num_ctas, 256, 0, s>>>(
      w_fp8, row_scales, bias, x, max_tag_dev, local_out, peer_out, rank,
      rows_per_modality_local);
}

template <bool kHasGatedRes>
__global__ void __launch_bounds__(256, 4)
rms_norm_adaln_to_fp8_blk128_tp2_k(
    uint2* __restrict__ x, const uint2* __restrict__ branch_local,
    const uint2* __restrict__ branch_peer, const uint2* __restrict__ w,
    const uint2* __restrict__ gate_table, const uint2* __restrict__ table,
    const int* __restrict__ indices, uint32_t* __restrict__ fp8_out,
    float* __restrict__ scales_km, int rows, int rows_pad, int dim, int gate_c,
    int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;   // 0..7
  const int lane = threadIdx.x & 31;  // 0..31 (4 elements/lane = 128/warp!)
  const int kb = dim >> 7;            // 42 for dim=5376
  const int dim4 = dim >> 2;          // 1344 uint2s/row

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * dim4;
    for (int bk = wid; bk < kb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * dim4;
  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim4;
  const uint2* gate_p =
      kHasGatedRes ? (gate_table + tbase + static_cast<size_t>(gate_c) * dim4)
                   : nullptr;
  const uint2* shift_p = table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p = table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* br_loc_row = kHasGatedRes ? (branch_local + row_off) : nullptr;
  const uint2* br_peer_row = kHasGatedRes ? (branch_peer + row_off) : nullptr;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    if constexpr (kHasGatedRes) {
      const uint2 br0 = br_loc_row[c4];
      const uint2 br1 = __ldcg(br_peer_row + c4);
      const uint2 gr = __ldcg(gate_p + c4);
      const float2 x0 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.x);
      const float2 x1 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.y);
      const float2 bl0 = umminfer::hopper::bf16x2_to_f32x2_fast(br0.x);
      const float2 bl1 = umminfer::hopper::bf16x2_to_f32x2_fast(br0.y);
      const float2 bp0 = umminfer::hopper::bf16x2_to_f32x2_fast(br1.x);
      const float2 bp1 = umminfer::hopper::bf16x2_to_f32x2_fast(br1.y);
      const float2 g0 = umminfer::hopper::bf16x2_to_f32x2_fast(gr.x);
      const float2 g1 = umminfer::hopper::bf16x2_to_f32x2_fast(gr.y);
      const __nv_bfloat162 n0 = __floats2bfloat162_rn(
          fmaf(g0.x, bl0.x + bp0.x, x0.x), fmaf(g0.y, bl0.y + bp0.y, x0.y));
      const __nv_bfloat162 n1 = __floats2bfloat162_rn(
          fmaf(g1.x, bl1.x + bp1.x, x1.x), fmaf(g1.y, bl1.y + bp1.y, x1.y));
      uint2 upd;
      upd.x = *reinterpret_cast<const uint32_t*>(&n0);
      upd.y = *reinterpret_cast<const uint32_t*>(&n1);
      x_row[c4] = upd;
      const float2 f0 = __bfloat1622float2(n0);
      const float2 f1 = __bfloat1622float2(n1);
      reg[r][0] = f0.x; reg[r][1] = f0.y; reg[r][2] = f1.x; reg[r][3] = f1.y;
      sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
    } else {
      const float2 f0 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.x);
      const float2 f1 = umminfer::hopper::bf16x2_to_f32x2_fast(xr.y);
      reg[r][0] = f0.x; reg[r][1] = f0.y; reg[r][2] = f1.x; reg[r][3] = f1.y;
      sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
    }
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(w + c4);
    const uint2 shr = __ldcg(shift_p + c4);
    const uint2 scr = __ldcg(scale_p + c4);
    const float2 g0 = umminfer::hopper::bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = umminfer::hopper::bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = umminfer::hopper::bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = umminfer::hopper::bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = umminfer::hopper::bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = umminfer::hopper::bf16x2_to_f32x2_fast(scr.y);

    const float m0 = __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 = __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 = __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 = __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kFp8Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

void rms_norm_adaln_to_fp8_blk128_tp2(const Bf16* x, const Bf16* w,
                                      const Bf16* table, const int* indices,
                                      Fp8* fp8_out, float* scales_km, int rows,
                                      int rows_pad, int dim, int shift_chunk,
                                      int scale_chunk, float eps,
                                      cudaStream_t s) {
  rms_norm_adaln_to_fp8_blk128_tp2_k<false><<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(const_cast<Bf16*>(x)), nullptr, nullptr,
      reinterpret_cast<const uint2*>(w), nullptr,
      reinterpret_cast<const uint2*>(table), indices,
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, dim, 0,
      shift_chunk, scale_chunk, eps);
}

void gated_residual_tp2_rms_norm_adaln_to_fp8_blk128(
    Bf16* x, const Bf16* branch_local, const Bf16* branch_peer, const Bf16* w,
    const Bf16* table, const int* indices, Fp8* fp8_out, float* scales_km,
    int rows, int rows_pad, int dim, int gate_chunk, int shift_chunk,
    int scale_chunk, float eps, cudaStream_t s, const Bf16* gate_table) {
  const Bf16* gt = gate_table ? gate_table : table;
  rms_norm_adaln_to_fp8_blk128_tp2_k<true><<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(x),
      reinterpret_cast<const uint2*>(branch_local),
      reinterpret_cast<const uint2*>(branch_peer),
      reinterpret_cast<const uint2*>(w), reinterpret_cast<const uint2*>(gt),
      reinterpret_cast<const uint2*>(table), indices,
      reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, dim,
      gate_chunk, shift_chunk, scale_chunk, eps);
}

__global__ void gated_chunk_tp2_vec8_k(uint4* __restrict__ residual,
                                       const uint4* __restrict__ branch_local,
                                       const uint4* __restrict__ branch_peer,
                                       const uint4* __restrict__ table,
                                       const int* __restrict__ indices,
                                       int rows, int dim8, int gate_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim8) return;
  const size_t base = static_cast<size_t>(indices[row]) * 6 * dim8 +
                      static_cast<size_t>(gate_c) * dim8;
  const size_t off = static_cast<size_t>(row) * dim8 + j;
  const uint4 rv = residual[off];
  const uint4 bv0 = branch_local[off];
  const uint4 bv1 = __ldcg(branch_peer + off);
  const uint4 gv = __ldcg(table + base + j);
  const uint32_t* ru = reinterpret_cast<const uint32_t*>(&rv);
  const uint32_t* b0u = reinterpret_cast<const uint32_t*>(&bv0);
  const uint32_t* b1u = reinterpret_cast<const uint32_t*>(&bv1);
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv);
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 r = umminfer::hopper::bf16x2_to_f32x2_fast(ru[e]);
    const float2 bl = umminfer::hopper::bf16x2_to_f32x2_fast(b0u[e]);
    const float2 bp = umminfer::hopper::bf16x2_to_f32x2_fast(b1u[e]);
    const float2 g = umminfer::hopper::bf16x2_to_f32x2_fast(gu[e]);
    ob[e] = __floats2bfloat162_rn(fmaf(g.x, bl.x + bp.x, r.x),
                                  fmaf(g.y, bl.y + bp.y, r.y));
  }
  residual[off] = ov;
}

void gated_residual_chunk_tp2(Bf16* residual, const Bf16* branch_local,
                              const Bf16* branch_peer, const Bf16* table,
                              const int* indices, int rows, int dim,
                              int gate_chunk, cudaStream_t s) {
  const int dim8 = dim >> 3;
  dim3 grid((dim8 + 255) / 256, rows);
  gated_chunk_tp2_vec8_k<<<grid, 256, 0, s>>>(
      reinterpret_cast<uint4*>(residual),
      reinterpret_cast<const uint4*>(branch_local),
      reinterpret_cast<const uint4*>(branch_peer),
      reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_chunk);
}

}  // namespace umminfer::h3
