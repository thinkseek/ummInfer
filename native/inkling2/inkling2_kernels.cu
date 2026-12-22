// SPDX-License-Identifier: Apache-2.0
#include "inkling2_ops.cuh"

#include <atomic>
#include <cmath>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace umminfer::inkling2 {

namespace {

std::atomic<const HotDecodeTable*> g_hot_decode_table{nullptr};

constexpr int kBlock = 256;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Block-paged KV address (kKvBlockSize = 16 tokens/page) with optional SWA ring mask.
__device__ __forceinline__ size_t paged_kv_pos(int pos, int kv_ring_mask,
                                               const int32_t* block_table) {
  const int phys_pos = (kv_ring_mask > 0) ? (pos & kv_ring_mask) : pos;
  const int32_t page_id = block_table[phys_pos >> 4];
  return (static_cast<size_t>(page_id) << 4) + (phys_pos & 15);
}

__device__ __forceinline__ float qwarp_sum(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
  return v;
}

// ---- Embeddings & Norms ---------------------------------------------------

__global__ void embed_norm_kernel(const int* __restrict__ ids,
                                  const dev_bf16* __restrict__ embed,
                                  const dev_bf16* __restrict__ gamma,
                                  dev_bf16* __restrict__ out, int n,
                                  float eps) {
  const int row = blockIdx.x;
  const int id = ids[row];
  const dev_bf16* xr = embed + static_cast<size_t>(id) * n;
  dev_bf16* yr = out + static_cast<size_t>(row) * n;
  __shared__ float shared[kBlock];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = bf_to_f(xr[i]);
    sum += v * v;
  }
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float scale = rsqrtf(shared[0] / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    yr[i] = f_to_bf(bf_to_f(xr[i]) * scale * bf_to_f(gamma[i]));
  }
}

__global__ void scatter_embeddings_bf16_kernel(
    const dev_bf16* __restrict__ src_embeds, const int* __restrict__ positions,
    dev_bf16* __restrict__ dst, int n) {
  const int idx = blockIdx.x;
  const int pos = positions[idx];
  const int vec_n = n >> 3;  // 8 BF16 elements per uint4 (16 bytes)
  const uint4* src_v =
      reinterpret_cast<const uint4*>(src_embeds + static_cast<size_t>(idx) * n);
  uint4* dst_v =
      reinterpret_cast<uint4*>(dst + static_cast<size_t>(pos) * n);
  for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
    dst_v[i] = src_v[i];
  }
}

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float s_w[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) s_w[wid] = v;
  __syncthreads();
  float out = (threadIdx.x < 8) ? s_w[threadIdx.x] : 0.0f;
  if (wid == 0) {
    out = warp_sum(out);
    if (lane == 0) s_w[0] = out;
  }
  __syncthreads();
  return s_w[0];
}

__global__ void rmsnorm_kernel(const dev_bf16* __restrict__ x,
                               const dev_bf16* __restrict__ gamma,
                               dev_bf16* __restrict__ y, int n, float eps) {
  const int row = blockIdx.x;
  const dev_bf16* xr = x + static_cast<size_t>(row) * n;
  dev_bf16* yr = y + static_cast<size_t>(row) * n;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = bf_to_f(xr[i]);
    sum += v * v;
  }
  const float total = block_sum_256(sum);
  const float scale = rsqrtf(total / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    yr[i] = f_to_bf(bf_to_f(xr[i]) * scale * bf_to_f(gamma[i]));
  }
}

__global__ void rmsnorm_f32_to_bf16_kernel(const float* __restrict__ x,
                                           const dev_bf16* __restrict__ gamma,
                                           dev_bf16* __restrict__ y, int n,
                                           float eps) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * n;
  dev_bf16* yr = y + static_cast<size_t>(row) * n;
  if (n == 2304 && blockDim.x == 288) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4 v0 = x4[tid * 2];
    const float4 v1 = x4[tid * 2 + 1];
    float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
               v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    __shared__ float sw[9];
    __shared__ float s_sc;
    sq = warp_sum(sq);
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) tot += sw[w];
      s_sc = rsqrtf(tot * (1.0f / 2304.0f) + eps);
    }
    __syncthreads();
    const float sc = s_sc;
    const uint4 gv = reinterpret_cast<const uint4*>(gamma)[tid];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const float2 g0 = __bfloat1622float2(gb[0]);
    const float2 g1 = __bfloat1622float2(gb[1]);
    const float2 g2 = __bfloat1622float2(gb[2]);
    const float2 g3 = __bfloat1622float2(gb[3]);
    __nv_bfloat162 out2[4];
    out2[0] = __floats2bfloat162_rn(v0.x * sc * g0.x, v0.y * sc * g0.y);
    out2[1] = __floats2bfloat162_rn(v0.z * sc * g1.x, v0.w * sc * g1.y);
    out2[2] = __floats2bfloat162_rn(v1.x * sc * g2.x, v1.y * sc * g2.y);
    out2[3] = __floats2bfloat162_rn(v1.z * sc * g3.x, v1.w * sc * g3.y);
    reinterpret_cast<uint4*>(yr)[tid] = *reinterpret_cast<const uint4*>(out2);
    return;
  }
  float sum = 0.0f;
  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const float4 v = x4[i];
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float total = block_sum_256(sum);
    const float scale = rsqrtf(total / static_cast<float>(n) + eps);
    const uint2* g4 = reinterpret_cast<const uint2*>(gamma);
    uint2* y4 = reinterpret_cast<uint2*>(yr);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const float4 v = x4[i];
      const uint2 gv = g4[i];
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      const float2 g0 = __bfloat1622float2(gb[0]);
      const float2 g1 = __bfloat1622float2(gb[1]);
      __nv_bfloat162 out2[2];
      out2[0] = __floats2bfloat162_rn(v.x * scale * g0.x, v.y * scale * g0.y);
      out2[1] = __floats2bfloat162_rn(v.z * scale * g1.x, v.w * scale * g1.y);
      y4[i] = *reinterpret_cast<const uint2*>(out2);
    }
    return;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = xr[i];
    sum += v * v;
  }
  const float total = block_sum_256(sum);
  const float scale = rsqrtf(total / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    yr[i] = f_to_bf(xr[i] * scale * bf_to_f(gamma[i]));
  }
}

__global__ void head_rmsnorm_kernel(const dev_bf16* __restrict__ x,
                                    dev_bf16* __restrict__ out, int d,
                                    float eps) {
  const size_t base = static_cast<size_t>(blockIdx.x) * d;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = bf_to_f(x[base + i]);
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
    out[base + i] = f_to_bf(bf_to_f(x[base + i]) * sc);
}

__global__ void head_rmsnorm_weighted_kernel(const dev_bf16* __restrict__ x,
                                             const dev_bf16* __restrict__ gamma,
                                             dev_bf16* __restrict__ out, int d,
                                             float eps) {
  const size_t base = static_cast<size_t>(blockIdx.x) * d;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = bf_to_f(x[base + i]);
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
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    out[base + i] = f_to_bf(bf_to_f(x[base + i]) * sc * bf_to_f(gamma[i]));
  }
}

// ---- Vectorized Warp-GEMV for m==1 (Hopper HBM3 saturating) ---------------

// 4 warps per block = 4 output rows per block; each warp reads 8 BF16s (uint4)
// per thread per step -> 512 bytes coalesced per warp load!
template <bool kF32Out>
__global__ void gemv_bf16_vec8_warp_kernel(const dev_bf16* __restrict__ x,
                                           const dev_bf16* __restrict__ w,
                                           void* __restrict__ out, int in_n,
                                           int out_n) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= out_n) return;

  const int vec_n = in_n >> 3;  // in_n / 8
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * in_n);

  float acc = 0.0f;
  for (int i = lane; i < vec_n; i += 32) {
    const uint4 vx = xv[i];
    const uint4 vw = wv[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc += fx.x * fw.x + fx.y * fw.y;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    if constexpr (kF32Out) {
      static_cast<float*>(out)[row] = acc;
    } else {
      static_cast<dev_bf16*>(out)[row] = f_to_bf(acc);
    }
  }
}

// Small out_n (< 512): 1 block (128 threads = 4 warps) per output row.
template <bool kF32Out>
__global__ void gemv_bf16_vec8_block_kernel(const dev_bf16* __restrict__ x,
                                            const dev_bf16* __restrict__ w,
                                            void* __restrict__ out, int in_n) {
  const int row = blockIdx.x;
  const int vec_n = in_n >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * in_n);

  float acc = 0.0f;
  for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
    const uint4 vx = xv[i];
    const uint4 vw = wv[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc += fx.x * fw.x + fx.y * fw.y;
    }
  }
  acc = warp_sum(acc);
  __shared__ float smem[4];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = smem[0] + smem[1] + smem[2] + smem[3];
    if constexpr (kF32Out) {
      static_cast<float*>(out)[row] = total;
    } else {
      static_cast<dev_bf16*>(out)[row] = f_to_bf(total);
    }
  }
}

// Generic scalar fallback (any m, any in_n).
template <bool kF32Out>
__global__ void gemv_bf16_generic_kernel(const dev_bf16* __restrict__ x,
                                         const dev_bf16* __restrict__ w,
                                         void* __restrict__ out, int in_n,
                                         int out_n) {
  const int mi = blockIdx.y;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= out_n) return;
  const dev_bf16* xr = x + static_cast<size_t>(mi) * in_n;
  const dev_bf16* wr = w + static_cast<size_t>(row) * in_n;
  float acc = 0.0f;
  for (int k = 0; k < in_n; ++k) acc += bf_to_f(xr[k]) * bf_to_f(wr[k]);
  if constexpr (kF32Out) {
    static_cast<float*>(out)[static_cast<size_t>(mi) * out_n + row] = acc;
  } else {
    static_cast<dev_bf16*>(out)[static_cast<size_t>(mi) * out_n + row] =
        f_to_bf(acc);
  }
}

// ---- Elementwise & Argmax -------------------------------------------------

__global__ void bf16_to_f32_kernel(const dev_bf16* x, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf_to_f(x[i]);
}

__global__ void add_bf16_to_f32_kernel(const dev_bf16* a, const dev_bf16* b,
                                       float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf_to_f(a[i]) + bf_to_f(b[i]);
}

__global__ void add_f32_bf16_to_bf16_kernel(const float* a, const dev_bf16* b,
                                            dev_bf16* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = f_to_bf(a[i] + bf_to_f(b[i]));
}

__global__ void add_bf16_kernel(const dev_bf16* a, const dev_bf16* b,
                                dev_bf16* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = f_to_bf(bf_to_f(a[i]) + bf_to_f(b[i]));
}

__global__ void silu_mul_bf16_kernel(const dev_bf16* gate, const dev_bf16* up,
                                     dev_bf16* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = bf_to_f(gate[i]);
    const float u = bf_to_f(up[i]);
    out[i] = f_to_bf((g / (1.0f + expf(-g))) * u);
  }
}

__global__ void softcap_f32_kernel(float* x, int n, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// Fast two-stage batched argmax over [batch_m, n] FP32 (256 blocks/row x 256 threads).
__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits,
                                         float* __restrict__ part_val,
                                         int* __restrict__ part_idx, int n) {
  const int row = blockIdx.y;
  const float* row_logits = logits + static_cast<size_t>(row) * n;
  __shared__ float sv[256];
  __shared__ int si[256];
  float bv = -FLT_MAX;
  int bi = 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row_logits);
  const int stride = gridDim.x * blockDim.x;
  if ((addr & 15u) == 0u) {
    const int n4 = n >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_logits);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
      const float4 v = l4[i];
      const int base = i << 2;
      if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
      if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
      if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
      if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    if (blockIdx.x == 0) {
      for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) {
        const float v = row_logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
    }
  } else if ((addr & 7u) == 0u) {
    const int n2 = n >> 1;
    const float2* l2 = reinterpret_cast<const float2*>(row_logits);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += stride) {
      const float2 v = l2[i];
      const int base = i << 1;
      if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
      if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
    }
    if (blockIdx.x == 0) {
      for (int i = (n2 << 1) + threadIdx.x; i < n; i += blockDim.x) {
        const float v = row_logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
    }
  } else {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
      const float v = row_logits[i];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part_val[row * gridDim.x + blockIdx.x] = sv[0];
    part_idx[row * gridDim.x + blockIdx.x] = si[0];
  }
}

// Single-pass grid-strided Unembed [V, H] + optional softcap + partial argmax (m == 1).
// When logits_out == nullptr (greedy decode), skips global logit writes AND tanhf!
__global__ void unembed_softcap_m1_kernel(
    const dev_bf16* __restrict__ h, const dev_bf16* __restrict__ w,
    float* __restrict__ logits_out, float* __restrict__ part_val,
    int* __restrict__ part_idx, int H, int V, float cap) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int vec_n = H >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(h);

  float best_v = -FLT_MAX;
  int best_i = 0;

  const int stride = gridDim.x * nwarps;
  for (int row = blockIdx.x * nwarps + warp_id; row < V; row += stride) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * H);
    float acc = 0.0f;
    for (int i = lane; i < vec_n; i += 32) {
      const uint4 vx = xv[i];
      const uint4 vw = __ldcs(wv + i);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(bx[j]);
        const float2 fw = __bfloat1622float2(bw[j]);
        acc += fx.x * fw.x + fx.y * fw.y;
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      if (logits_out != nullptr) {
        const float val = tanhf(acc / cap) * cap;
        logits_out[row] = val;
        if (val > best_v || (val == best_v && row < best_i)) {
          best_v = val;
          best_i = row;
        }
      } else {
        if (acc > best_v || (acc == best_v && row < best_i)) {
          best_v = acc;
          best_i = row;
        }
      }
    }
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp_id] = best_v;
    si[warp_id] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
    for (int w_i = 1; w_i < nwarps; ++w_i) {
      if (sv[w_i] > bv || (sv[w_i] == bv && si[w_i] < bi)) {
        bv = sv[w_i];
        bi = si[w_i];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}

// Row-wise FP8 E4M3 quantization (1 block of 256 threads per row).
__global__ void quantize_bf16_to_fp8_rowwise_kernel(
    const dev_bf16* __restrict__ src, uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const dev_bf16* sr = src + static_cast<size_t>(row) * cols;
  uint8_t* dr = dst_fp8 + static_cast<size_t>(row) * cols;

  float amax = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(bf_to_f(sr[i])));
  }
  __shared__ float sw[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  amax = warp_max(amax);
  if (lane == 0) sw[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float m = (lane < 8) ? sw[lane] : 0.0f;
    m = warp_max(m);
    if (lane == 0) sw[0] = m;
  }
  __syncthreads();

  const float scale = fmaxf(sw[0], 1e-12f) / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (threadIdx.x == 0) dst_scale[row] = scale;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float v = bf_to_f(sr[i]) * inv_scale;
    dr[i] = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
  }
}

// Row-wise Biased-INT8 quantization (u8 = clamp(round(w/scale), -127, 127) + 128).
// Identical 1 B/weight storage as FP8 E4M3 with 7-bit mantissa (~6x lower error!).
__global__ void quantize_bf16_to_u8_rowwise_kernel(
    const dev_bf16* __restrict__ src, uint8_t* __restrict__ dst_u8,
    float* __restrict__ dst_scale, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const dev_bf16* sr = src + static_cast<size_t>(row) * cols;
  uint8_t* dr = dst_u8 + static_cast<size_t>(row) * cols;

  float amax = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(bf_to_f(sr[i])));
  }
  __shared__ float sw[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  amax = warp_max(amax);
  if (lane == 0) sw[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float m = (lane < 8) ? sw[lane] : 0.0f;
    m = warp_max(m);
    if (lane == 0) sw[0] = m;
  }
  __syncthreads();

  const float scale = fmaxf(sw[0], 1e-12f) / 127.0f;
  const float inv_scale = 1.0f / scale;
  if (threadIdx.x == 0) dst_scale[row] = scale;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const int q =
        max(-127, min(127, __float2int_rn(bf_to_f(sr[i]) * inv_scale)));
    // Store directly as signed int8_t bits (two's complement) for native SM90 __dp4a!
    dr[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
  }
}

// Fast vectorized row-wise signed-INT8 -> BF16 dequant (cols divisible by 8).
__global__ void dequant_u8_rowwise_to_bf16_kernel(
    const uint8_t* __restrict__ src_u8, const float* __restrict__ src_scale,
    dev_bf16* __restrict__ dst, int rows, int cols) {
  const int vec_cols = cols >> 3;
  const int total_vec = rows * vec_cols;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  const int row = idx / vec_cols;
  const float sc = src_scale[row];
  const uint2 vp = reinterpret_cast<const uint2*>(src_u8)[idx];
  const __half2 h2_bias = __float2half2_rn(1152.0f);
  auto unpack2 = [&](uint32_t w32, uint32_t sel) -> float2 {
    const uint32_t p = __byte_perm(w32 ^ 0x80808080u, 0x00006464u, sel);
    return __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p), h2_bias));
  };
  const float2 w0 = unpack2(vp.x, 0x5140u);
  const float2 w1 = unpack2(vp.x, 0x5342u);
  const float2 w2 = unpack2(vp.y, 0x5140u);
  const float2 w3 = unpack2(vp.y, 0x5342u);
  __nv_bfloat162 out2[4];
  out2[0] = __floats2bfloat162_rn(w0.x * sc, w0.y * sc);
  out2[1] = __floats2bfloat162_rn(w1.x * sc, w1.y * sc);
  out2[2] = __floats2bfloat162_rn(w2.x * sc, w2.y * sc);
  out2[3] = __floats2bfloat162_rn(w3.x * sc, w3.y * sc);
  reinterpret_cast<uint4*>(dst)[idx] = *reinterpret_cast<const uint4*>(out2);
}

// SM90 fast signed-INT8 (two's complement, XOR 0x80 -> biased u8) -> __half2 unpack.
__device__ __forceinline__ __half2 u8x2_to_half2_sel(uint32_t w32, uint32_t sel,
                                                     __half2 h2_bias) {
  const uint32_t p = __byte_perm(w32 ^ 0x80808080u, 0x00006464u, sel);
  return __hsub2(*reinterpret_cast<const __half2*>(&p), h2_bias);
}

__device__ __forceinline__ uint32_t u8x2_to_u32_h2_sel(uint32_t w32,
                                                       uint32_t sel,
                                                       __half2 h2_bias) {
  const __half2 h = u8x2_to_half2_sel(w32, sel, h2_bias);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int pack4_s8(float a, float b, float c, float d,
                                        float inv_sc) {
  const uint32_t q0 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * inv_sc)))));
  const uint32_t q1 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * inv_sc)))));
  const uint32_t q2 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * inv_sc)))));
  const uint32_t q3 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * inv_sc)))));
  return static_cast<int>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}

// Fast vectorized row-wise FP8 E4M3 -> BF16 dequant (cols divisible by 8).

// SM90 LDG.128 (16 FP8 weights) + __hfma2 helper against 8 half2 activations.
__device__ __forceinline__ float dot16_h2_fp8(const __half2* __restrict__ x8,
                                              uint4 vw_fp8) {
  __half2 a0 = __hmul2(x8[0], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x & 0xFFFFu)));
  __half2 a1 = __hmul2(x8[1], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x >> 16)));
  a0 = __hfma2(x8[2], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y & 0xFFFFu)), a0);
  a1 = __hfma2(x8[3], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y >> 16)), a1);
  a0 = __hfma2(x8[4], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.z & 0xFFFFu)), a0);
  a1 = __hfma2(x8[5], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.z >> 16)), a1);
  a0 = __hfma2(x8[6], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.w & 0xFFFFu)), a0);
  a1 = __hfma2(x8[7], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.w >> 16)), a1);
  const float2 f0 = __half22float2(__hadd2(a0, a1));
  return f0.x + f0.y;
}

// Row-wise FP8 E4M3 W8A16 single-pass Unembed + softcap + partial argmax (m == 1).
// Uses SMEM __half2 x-cache + LDG.128 (16 FP8/load) + SM90 __hfma2!
__global__ void unembed_softcap_fp8_m1_kernel(
    const dev_bf16* __restrict__ h, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale, float* __restrict__ logits_out,
    float* __restrict__ part_val, int* __restrict__ part_idx, int H, int V,
    float cap) {
  __shared__ __half2 s_x[1152];  // H=2304 -> 1152 half2 = 4.5 KiB
  const int h2 = H >> 1;
  for (int i = threadIdx.x; i < h2; i += blockDim.x) {
    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(h)[i];
    const float2 f2 = __bfloat1622float2(b2);
    // Exact power-of-2 prescale (1/64) prevents FP16 __hfma2 overflow when
    // multiplying against unscaled FP8 E4M3 weights in [-448, +448].
    s_x[i] = __floats2half2_rn(f2.x * 0.015625f, f2.y * 0.015625f);
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int vec16 = H >> 4;  // 2304 / 16 = 144

  float best_v = -FLT_MAX;
  int best_i = 0;

  const int stride = gridDim.x * nwarps;
  for (int row = blockIdx.x * nwarps + warp_id; row < V; row += stride) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * H);
    float acc = 0.0f;
    for (int i = lane; i < vec16; i += 32) {
      acc += dot16_h2_fp8(s_x + (i << 3), __ldcs(wv + i));
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float scaled = acc * (w_scale[row] * 64.0f);
      if (logits_out != nullptr) {
        const float val = tanhf(scaled / cap) * cap;
        logits_out[row] = val;
        if (val > best_v || (val == best_v && row < best_i)) {
          best_v = val;
          best_i = row;
        }
      } else {
        if (scaled > best_v || (scaled == best_v && row < best_i)) {
          best_v = scaled;
          best_i = row;
        }
      }
    }
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp_id] = best_v;
    si[warp_id] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
    for (int w_i = 1; w_i < nwarps; ++w_i) {
      if (sv[w_i] > bv || (sv[w_i] == bv && si[w_i] < bi)) {
        bv = sv[w_i];
        bi = si[w_i];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}

__device__ __forceinline__ uint32_t e4m3x2_to_u32_h2(uint16_t raw2) {
  const __half2 h2 = e4m3x2_to_half2(raw2);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM90 Zero-SMEM-Weight Register-Direct Tensor Core mma.m16n8k16 Biased-INT8 W8A16
// batched linear (1 <= m <= 8) with 8-warp Intra-Block Split-K, bank-conflict-free
// padded s_x (+4 half2), and zero s_w SMEM round-trips!
template <int kM>
__global__ void linear_fp8_m_kernel(const dev_bf16* __restrict__ x,
                                    const uint8_t* __restrict__ w_u8,
                                    const float* __restrict__ w_scale,
                                    dev_bf16* __restrict__ out, int in_n,
                                    int out_n) {
  constexpr int kSplitK = 8;
  constexpr int kTileK = 1024;
  constexpr int kTileK2 = kTileK >> 1;  // 512 half2 (only 3 tiles for 3072!)
  __shared__ __half2 s_x[8][kTileK2 + 4];      // 16.1 KiB, zero bank conflicts!
  __shared__ float s_red[kSplitK][16][8];      // 4 KiB

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int row0 = blockIdx.x * 16;
  const int r0 = row0 + group_id;
  const int r8 = r0 + 8;
  const bool valid0 = (r0 < out_n);
  const bool valid8 = (r8 < out_n);
  const uint8_t* wr0 =
      valid0 ? (w_u8 + static_cast<size_t>(r0) * in_n) : nullptr;
  const uint8_t* wr8 =
      valid8 ? (w_u8 + static_cast<size_t>(r8) * in_n) : nullptr;
  const __half2 h2_bias = __float2half2_rn(1152.0f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int kt = 0; kt < in_n; kt += kTileK) {
    const int k_rem = min(kTileK, in_n - kt);
    const int k_rem2 = k_rem >> 1;
    const int total = kM * k_rem2;
    for (int idx = threadIdx.x; idx < total; idx += kSplitK * 32) {
      const int mi = idx / k_rem2;
      const int j = idx - mi * k_rem2;
      const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
          x + static_cast<size_t>(mi) * in_n + kt)[j];
      s_x[mi][j] = __float22half2_rn(__bfloat1622float2(b2));
    }
    __syncthreads();

    for (int k64 = warp_id * 64; k64 < k_rem; k64 += kSplitK * 64) {
      const int base_k = kt + k64 + (tid_g << 4);
      const uint4 v0 = valid0 ? __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k))
                              : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v8 = valid8 ? __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k))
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
        const uint32_t a0 = u8x2_to_u32_h2_sel((tid_g < 2) ? w0_0 : w0_1, sel, h2_bias);
        const uint32_t a2 = u8x2_to_u32_h2_sel((tid_g < 2) ? w0_2 : w0_3, sel, h2_bias);
        const uint32_t a1 = u8x2_to_u32_h2_sel((tid_g < 2) ? w8_0 : w8_1, sel, h2_bias);
        const uint32_t a3 = u8x2_to_u32_h2_sel((tid_g < 2) ? w8_2 : w8_3, sel, h2_bias);
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g])
                : 0u;
        const uint32_t b1 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g + 4])
                : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  s_red[warp_id][group_id][c0] = d0;
  s_red[warp_id][group_id][c1] = d1;
  s_red[warp_id][group_id + 8][c0] = d2;
  s_red[warp_id][group_id + 8][c1] = d3;
  __syncthreads();

  if (warp_id == 0) {
    if (valid0) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitK; ++w) sum += s_red[w][group_id][c0];
        out[static_cast<size_t>(c0) * out_n + r0] = f_to_bf(sum * sc0);
      }
      if (c1 < kM) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitK; ++w) sum += s_red[w][group_id][c1];
        out[static_cast<size_t>(c1) * out_n + r0] = f_to_bf(sum * sc0);
      }
    }
    if (valid8) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitK; ++w) sum += s_red[w][group_id + 8][c0];
        out[static_cast<size_t>(c0) * out_n + r8] = f_to_bf(sum * sc8);
      }
      if (c1 < kM) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitK; ++w) sum += s_red[w][group_id + 8][c1];
        out[static_cast<size_t>(c1) * out_n + r8] = f_to_bf(sum * sc8);
      }
    }
  }
}

// Fused Q(3072)+K(1024)+V(1024)+Gate(3072)+Rel(384) = 8576 rows (536 blocks x 4 warps)
// SM90 Zero-SMEM-Weight Register-Direct Tensor Core mma.m16n8k16 Biased-INT8 W8A16!
// Padded s_x (kTileK=256 -> only 4.1 KiB SMEM -> 100% SM occupancy, zero bank conflicts!).
template <int kM>
__global__ void fused_qkv_gate_rel_fp8_m_kernel(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const uint8_t* __restrict__ wq,
    const float* __restrict__ sq, const uint8_t* __restrict__ wk,
    const float* __restrict__ sk, const uint8_t* __restrict__ wv,
    const float* __restrict__ sv, const uint8_t* __restrict__ wgate,
    const float* __restrict__ sgate, const uint8_t* __restrict__ wrel,
    const float* __restrict__ srel, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out) {
  constexpr int kH = 2304;
  constexpr int kSplitK = 4;
  constexpr int kTileK = 768;
  constexpr int kTileK2 = kTileK >> 1;  // 384 half2 (only 3 exact tiles for 2304!)
  __shared__ __half2 s_x[8][kTileK2 + 4];      // 12.1 KiB, zero bank conflicts!
  __shared__ float s_red[kSplitK][16][8];      // 2 KiB

  const int g_row0 = blockIdx.x * 16;  // 0, 16, ..., 8560
  const dev_bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  dev_bf16* out_base;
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

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int r0 = local_row0 + group_id;
  const int r8 = r0 + 8;
  const uint8_t* wr0 = w_base + static_cast<size_t>(r0) * kH;
  const uint8_t* wr8 = w_base + static_cast<size_t>(r8) * kH;
  const __half2 h2_bias = __float2half2_rn(1152.0f);
  const uint32_t sel = (tid_g & 1) ? 0x5342u : 0x5140u;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  // 2304 = 3 exact tiles of 768 (each warp does 3 k64 chunks per tile -> 3x fewer barriers!)
  for (int kt = 0; kt < kH; kt += kTileK) {
    const int total = kM * kTileK2;
    for (int idx = threadIdx.x; idx < total; idx += kSplitK * 32) {
      const int mi = idx / kTileK2;
      const int j = idx - mi * kTileK2;
      const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
          x_ptr + static_cast<size_t>(mi) * kH + kt)[j];
      s_x[mi][j] = __float22half2_rn(__bfloat1622float2(b2));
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
        const uint32_t a0 = u8x2_to_u32_h2_sel((tid_g < 2) ? w0_0 : w0_1, sel, h2_bias);
        const uint32_t a2 = u8x2_to_u32_h2_sel((tid_g < 2) ? w0_2 : w0_3, sel, h2_bias);
        const uint32_t a1 = u8x2_to_u32_h2_sel((tid_g < 2) ? w8_0 : w8_1, sel, h2_bias);
        const uint32_t a3 = u8x2_to_u32_h2_sel((tid_g < 2) ? w8_2 : w8_3, sel, h2_bias);
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g])
                : 0u;
        const uint32_t b1 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g + 4])
                : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;
  s_red[warp_id][group_id][c0] = d0;
  s_red[warp_id][group_id][c1] = d1;
  s_red[warp_id][group_id + 8][c0] = d2;
  s_red[warp_id][group_id + 8][c1] = d3;
  __syncthreads();

  if (warp_id == 0) {
    const float sc0 = s_base[r0];
    if (c0 < kM) {
      const float sum = s_red[0][group_id][c0] + s_red[1][group_id][c0] +
                        s_red[2][group_id][c0] + s_red[3][group_id][c0];
      out_base[static_cast<size_t>(c0) * out_stride + r0] = f_to_bf(sum * sc0);
    }
    if (c1 < kM) {
      const float sum = s_red[0][group_id][c1] + s_red[1][group_id][c1] +
                        s_red[2][group_id][c1] + s_red[3][group_id][c1];
      out_base[static_cast<size_t>(c1) * out_stride + r0] = f_to_bf(sum * sc0);
    }
    const float sc8 = s_base[r8];
    if (c0 < kM) {
      const float sum = s_red[0][group_id + 8][c0] + s_red[1][group_id + 8][c0] +
                        s_red[2][group_id + 8][c0] + s_red[3][group_id + 8][c0];
      out_base[static_cast<size_t>(c0) * out_stride + r8] = f_to_bf(sum * sc8);
    }
    if (c1 < kM) {
      const float sum = s_red[0][group_id + 8][c1] + s_red[1][group_id + 8][c1] +
                        s_red[2][group_id + 8][c1] + s_red[3][group_id + 8][c1];
      out_base[static_cast<size_t>(c1) * out_stride + r8] = f_to_bf(sum * sc8);
    }
  }
}

// SM90 Zero-SMEM-Weight Register-Direct Tensor Core mma.m16n8k16 FP8 W8A16
// grid-strided unembed -> BF16 [m, V] with bank-conflict-free s_x[8][1156] (+4 pad)!
template <int kM>
__global__ void unembed_fp8_bf16out_mma_kernel(
    const dev_bf16* __restrict__ h, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale, dev_bf16* __restrict__ out, int H,
    int V) {
  __shared__ __half2 s_x[8][1156];   // 36.1 KiB SMEM (+4 pad -> ZERO bank conflicts!)
  const int h2 = H >> 1;
  const int total_h2 = kM * h2;
  const __nv_bfloat162* h_in2 = reinterpret_cast<const __nv_bfloat162*>(h);
  for (int i = threadIdx.x; i < total_h2; i += blockDim.x) {
    const int mi = i / h2;
    const int j = i - mi * h2;
    s_x[mi][j] = __float22half2_rn(__bfloat1622float2(h_in2[i]));
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int group_id = lane >> 2;
  const int tid_g = lane & 3;
  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;

  const int tile_stride = gridDim.x * nwarps * 16;
  for (int row0 = (blockIdx.x * nwarps + warp_id) * 16; row0 < V;
       row0 += tile_stride) {
    const int r0 = row0 + group_id;
    const int r8 = r0 + 8;
    const bool valid0 = (r0 < V);
    const bool valid8 = (r8 < V);
    const uint8_t* wr0 =
        valid0 ? (w_fp8 + static_cast<size_t>(r0) * H) : nullptr;
    const uint8_t* wr8 =
        valid8 ? (w_fp8 + static_cast<size_t>(r8) * H) : nullptr;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k64 = 0; k64 < H; k64 += 64) {
      const int base_k = k64 + (tid_g << 4);
      const uint4 v0 = valid0 ? __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k))
                              : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v8 = valid8 ? __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k))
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
        const uint32_t p0l = (tid_g < 2) ? w0_0 : w0_1;
        const uint32_t p0h = (tid_g < 2) ? w0_2 : w0_3;
        const uint32_t p8l = (tid_g < 2) ? w8_0 : w8_1;
        const uint32_t p8h = (tid_g < 2) ? w8_2 : w8_3;
        const uint32_t a0 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p0l >> 16) : (p0l & 0xFFFFu)));
        const uint32_t a2 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p0h >> 16) : (p0h & 0xFFFFu)));
        const uint32_t a1 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p8l >> 16) : (p8l & 0xFFFFu)));
        const uint32_t a3 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p8h >> 16) : (p8h & 0xFFFFu)));
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g])
                : 0u;
        const uint32_t b1 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g + 4])
                : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    if (valid0) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) out[static_cast<size_t>(c0) * V + r0] = f_to_bf(d0 * sc0);
      if (c1 < kM) out[static_cast<size_t>(c1) * V + r0] = f_to_bf(d1 * sc0);
    }
    if (valid8) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) out[static_cast<size_t>(c0) * V + r8] = f_to_bf(d2 * sc8);
      if (c1 < kM) out[static_cast<size_t>(c1) * V + r8] = f_to_bf(d3 * sc8);
    }
  }
}

// SM90 Zero-SMEM-Weight Register-Direct Tensor Core mma.m16n8k16 FP8 W8A16
// batched unembed + softcap + argmax (2 <= m <= 8) with bank-conflict-free s_x[8][1156]!
template <int kM>
__global__ void unembed_softcap_fp8_batched_kernel(
    const dev_bf16* __restrict__ h, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale, float* __restrict__ logits_out,
    float* __restrict__ part_val, int* __restrict__ part_idx, int H, int V,
    float cap) {
  __shared__ __half2 s_x[8][1156];   // 36.1 KiB SMEM (+4 pad -> ZERO bank conflicts!)
  const int h2 = H >> 1;
  const int total_h2 = kM * h2;
  const __nv_bfloat162* h_in2 = reinterpret_cast<const __nv_bfloat162*>(h);
  for (int i = threadIdx.x; i < total_h2; i += blockDim.x) {
    const int mi = i / h2;
    const int j = i - mi * h2;
    s_x[mi][j] = __float22half2_rn(__bfloat1622float2(h_in2[i]));
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int group_id = lane >> 2;  // 0..7
  const int tid_g = lane & 3;      // 0..3 -> owns tokens c0, c1
  const int c0 = tid_g * 2;
  const int c1 = c0 + 1;

  float bv0 = -FLT_MAX, bv1 = -FLT_MAX;
  int bi0 = 0, bi1 = 0;

  const int tile_stride = gridDim.x * nwarps * 16;
  for (int row0 = (blockIdx.x * nwarps + warp_id) * 16; row0 < V;
       row0 += tile_stride) {
    const int r0 = row0 + group_id;
    const int r8 = r0 + 8;
    const bool valid0 = (r0 < V);
    const bool valid8 = (r8 < V);
    const uint8_t* wr0 =
        valid0 ? (w_fp8 + static_cast<size_t>(r0) * H) : nullptr;
    const uint8_t* wr8 =
        valid8 ? (w_fp8 + static_cast<size_t>(r8) * H) : nullptr;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k64 = 0; k64 < H; k64 += 64) {
      const int base_k = k64 + (tid_g << 4);
      const uint4 v0 = valid0 ? __ldcs(reinterpret_cast<const uint4*>(wr0 + base_k))
                              : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v8 = valid8 ? __ldcs(reinterpret_cast<const uint4*>(wr8 + base_k))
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
        const uint32_t p0l = (tid_g < 2) ? w0_0 : w0_1;
        const uint32_t p0h = (tid_g < 2) ? w0_2 : w0_3;
        const uint32_t p8l = (tid_g < 2) ? w8_0 : w8_1;
        const uint32_t p8h = (tid_g < 2) ? w8_2 : w8_3;
        const uint32_t a0 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p0l >> 16) : (p0l & 0xFFFFu)));
        const uint32_t a2 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p0h >> 16) : (p0h & 0xFFFFu)));
        const uint32_t a1 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p8l >> 16) : (p8l & 0xFFFFu)));
        const uint32_t a3 = e4m3x2_to_u32_h2(
            static_cast<uint16_t>((tid_g & 1) ? (p8h >> 16) : (p8h & 0xFFFFu)));
        const int kh2 = (k64 + (s << 4)) >> 1;
        const uint32_t b0 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g])
                : 0u;
        const uint32_t b1 =
            (group_id < kM)
                ? *reinterpret_cast<const uint32_t*>(&s_x[group_id][kh2 + tid_g + 4])
                : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }

    if (valid0) {
      const float sc0 = w_scale[r0];
      if (c0 < kM) {
        float v = d0 * sc0;
        if (logits_out != nullptr) {
          v = tanhf(v / cap) * cap;
          logits_out[static_cast<size_t>(c0) * V + r0] = v;
        }
        if (v > bv0 || (v == bv0 && r0 < bi0)) { bv0 = v; bi0 = r0; }
      }
      if (c1 < kM) {
        float v = d1 * sc0;
        if (logits_out != nullptr) {
          v = tanhf(v / cap) * cap;
          logits_out[static_cast<size_t>(c1) * V + r0] = v;
        }
        if (v > bv1 || (v == bv1 && r0 < bi1)) { bv1 = v; bi1 = r0; }
      }
    }
    if (valid8) {
      const float sc8 = w_scale[r8];
      if (c0 < kM) {
        float v = d2 * sc8;
        if (logits_out != nullptr) {
          v = tanhf(v / cap) * cap;
          logits_out[static_cast<size_t>(c0) * V + r8] = v;
        }
        if (v > bv0 || (v == bv0 && r8 < bi0)) { bv0 = v; bi0 = r8; }
      }
      if (c1 < kM) {
        float v = d3 * sc8;
        if (logits_out != nullptr) {
          v = tanhf(v / cap) * cap;
          logits_out[static_cast<size_t>(c1) * V + r8] = v;
        }
        if (v > bv1 || (v == bv1 && r8 < bi1)) { bv1 = v; bi1 = r8; }
      }
    }
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    const float ov0 = __shfl_down_sync(0xFFFFFFFFu, bv0, off);
    const int oi0 = __shfl_down_sync(0xFFFFFFFFu, bi0, off);
    if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
    const float ov1 = __shfl_down_sync(0xFFFFFFFFu, bv1, off);
    const int oi1 = __shfl_down_sync(0xFFFFFFFFu, bi1, off);
    if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
  }

  __shared__ float sv[8][8];
  __shared__ int si[8][8];
  if (group_id == 0) {
    if (c0 < kM) { sv[c0][warp_id] = bv0; si[c0][warp_id] = bi0; }
    if (c1 < kM) { sv[c1][warp_id] = bv1; si[c1][warp_id] = bi1; }
  }
  __syncthreads();
  if (threadIdx.x < kM) {
    const int mi = threadIdx.x;
    float bv = sv[mi][0];
    int bi = si[mi][0];
    for (int w_i = 1; w_i < nwarps; ++w_i) {
      if (sv[mi][w_i] > bv || (sv[mi][w_i] == bv && si[mi][w_i] < bi)) {
        bv = sv[mi][w_i];
        bi = si[mi][w_i];
      }
    }
    part_val[static_cast<size_t>(mi) * gridDim.x + blockIdx.x] = bv;
    part_idx[static_cast<size_t>(mi) * gridDim.x + blockIdx.x] = bi;
  }
}

__global__ void argmax_reduce_stage2_kernel(
    const float* __restrict__ partial_val, const int* __restrict__ partial_idx,
    int* __restrict__ out_idx, int n) {
  const int row = blockIdx.x;
  const float* pv = partial_val + static_cast<size_t>(row) * n;
  const int* pi = partial_idx + static_cast<size_t>(row) * n;
  __shared__ float sv[256];
  __shared__ int si[256];
  float bv = -FLT_MAX;
  int bi = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = pv[i];
    const int idx = pi[i];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_idx[row] = si[0];
}

// Fused Q(3072) + K(1024) + V(1024) + Gate(3072) + Rel(384) + Sink(24)
// [+ K_dyn(32) + V_dyn(32) on full layers] GEMV for m == 1, H == 2304.
// Replaces 6-8 separate GEMV launches with 1 wave-balanced HBM3-saturating launch!
__global__ void fused_qkv_gate_rel_sink_m1_kernel(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const dev_bf16* __restrict__ wq,
    const dev_bf16* __restrict__ wk, const dev_bf16* __restrict__ wv,
    const dev_bf16* __restrict__ wgate, const dev_bf16* __restrict__ wrel,
    const dev_bf16* __restrict__ wsink,
    const dev_bf16* __restrict__ k_sconv_proj,
    const dev_bf16* __restrict__ v_sconv_proj, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out,
    dev_bf16* __restrict__ sink_out, dev_bf16* __restrict__ dyn_wk_out,
    dev_bf16* __restrict__ dyn_wv_out, int total_rows) {
  constexpr int kH = 2304;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 4 + warp_id;
  if (g_row >= total_rows) return;

  const dev_bf16* x_ptr;
  const dev_bf16* w_row;
  dev_bf16* out_ptr;
  int r;
  if (g_row < 3072) {
    r = g_row;
    x_ptr = q_in;
    w_row = wq + static_cast<size_t>(r) * kH;
    out_ptr = q_out + r;
  } else if (g_row < 4096) {
    r = g_row - 3072;
    x_ptr = k_in;
    w_row = wk + static_cast<size_t>(r) * kH;
    out_ptr = k_out + r;
  } else if (g_row < 5120) {
    r = g_row - 4096;
    x_ptr = v_in;
    w_row = wv + static_cast<size_t>(r) * kH;
    out_ptr = v_out + r;
  } else if (g_row < 8192) {
    r = g_row - 5120;
    x_ptr = q_in;
    w_row = wgate + static_cast<size_t>(r) * kH;
    out_ptr = gate_out + r;
  } else if (g_row < 8576) {
    r = g_row - 8192;
    x_ptr = q_in;
    w_row = wrel + static_cast<size_t>(r) * kH;
    out_ptr = rel_out + r;
  } else if (g_row < 8600) {
    r = g_row - 8576;
    x_ptr = q_in;
    w_row = wsink + static_cast<size_t>(r) * kH;
    out_ptr = sink_out + r;
  } else if (g_row < 8632) {
    r = g_row - 8600;
    x_ptr = k_in;
    w_row = k_sconv_proj + static_cast<size_t>(r) * kH;
    out_ptr = dyn_wk_out + r;
  } else {
    r = g_row - 8632;
    x_ptr = v_in;
    w_row = v_sconv_proj + static_cast<size_t>(r) * kH;
    out_ptr = dyn_wv_out + r;
  }

  const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
  const uint4* wv_p = reinterpret_cast<const uint4*>(w_row);
  float acc = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int i = lane + iter * 32;
    const uint4 vx = __ldg(xv + i);
    const uint4 vw = __ldcs(wv_p + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc += fx.x * fw.x + fx.y * fw.y;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) *out_ptr = f_to_bf(acc);
}

// SM90 Native W8A8 __dp4a Fused QKV+Gate+Rel (+BF16 sink/dyn_sconv) GEMV (m == 1).
// Grid: (total_rows + 15) / 16 blocks x 256 threads (16 half-warps = 16 rows/block, 16 lanes/row).
// Quantizes x per-256-group into bank-conflict-free SoA s_xq[4][144] (2.25 KiB SMEM) ONCE per block,
// then runs 9 exact LDG.128 iterations with 4x __dp4a/iter -> saturates HBM3 bandwidth!
__global__ void __launch_bounds__(256, 8) fused_qkv_gate_rel_sink_fp8_m1_kernel(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const uint8_t* __restrict__ wq,
    const float* __restrict__ sq, const uint8_t* __restrict__ wk,
    const float* __restrict__ sk, const uint8_t* __restrict__ wv,
    const float* __restrict__ sv, const uint8_t* __restrict__ wgate,
    const float* __restrict__ sgate, const uint8_t* __restrict__ wrel,
    const float* __restrict__ srel, const dev_bf16* __restrict__ wsink,
    const dev_bf16* __restrict__ k_sconv_proj,
    const dev_bf16* __restrict__ v_sconv_proj, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out,
    dev_bf16* __restrict__ sink_out, dev_bf16* __restrict__ dyn_wk_out,
    dev_bf16* __restrict__ dyn_wv_out, int total_rows) {
  constexpr int kH = 2304;
  const int tid = threadIdx.x;  // 0..255
  const int hw = tid >> 4;      // 0..15 (16 rows/block)
  const int hlane = tid & 15;   // 0..15 (16 lanes/row -> 256B coalesced LDG.128)

  // P4 decode-only fast attention-sink tail. Blocks 536..538 = 3 blocks x 8
  // warps, one full 32-lane warp per sink row (24 rows), shortening the serial
  // dot chain vs the legacy 16-lane/18-iter tail. Same elementwise FP order.
  // gridDim guard: a 538-block launch (older host geometry) must fall through
  // to the legacy tail, which covers sink rows 16..23 from block 537.
  if (total_rows == 8600 && gridDim.x >= 539 && blockIdx.x >= 536 &&
      blockIdx.x < 539) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rr = (blockIdx.x - 536) * 8 + warp;  // sink index 0..23
    if (rr < 24) {
      const uint4* xv = reinterpret_cast<const uint4*>(q_in);
      const uint4* wp = reinterpret_cast<const uint4*>(
          wsink + static_cast<size_t>(rr) * kH);
      float acc = 0.0f;
#pragma unroll
      for (int iter = 0; iter < 9; ++iter) {
        const int i = lane + iter * 32;  // 0..287 uint4 chunks over H=2304
        const uint4 vx = __ldg(xv + i);
        const uint4 vw = __ldcs(wp + i);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fx = __bfloat1622float2(bx[j]);
          const float2 fw = __bfloat1622float2(bw[j]);
          acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) sink_out[rr] = f_to_bf(acc);
    }
    return;
  }

  const int g_row0 = blockIdx.x * 16;
  const int g_row = g_row0 + hw;

  if (g_row0 >= 8576) {
    if (g_row >= total_rows) return;
    const dev_bf16* x_ptr;
    const dev_bf16* w_row;
    dev_bf16* out_ptr;
    int r;
    if (g_row < 8600) {
      r = g_row - 8576; x_ptr = q_in;
      w_row = wsink + static_cast<size_t>(r) * kH; out_ptr = sink_out + r;
    } else if (g_row < 8632) {
      r = g_row - 8600; x_ptr = k_in;
      w_row = k_sconv_proj + static_cast<size_t>(r) * kH; out_ptr = dyn_wk_out + r;
    } else {
      r = g_row - 8632; x_ptr = v_in;
      w_row = v_sconv_proj + static_cast<size_t>(r) * kH; out_ptr = dyn_wv_out + r;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    const uint4* wv_p = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
#pragma unroll 4
    for (int iter = 0; iter < 18; ++iter) {
      const int i = hlane + iter * 16;
      const uint4 vx = __ldg(xv + i);
      const uint4 vw = __ldcs(wv_p + i);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(bx[j]);
        const float2 fw = __bfloat1622float2(bw[j]);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (hlane == 0) *out_ptr = f_to_bf(acc);
    return;
  }

  const dev_bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  dev_bf16* out_base;
  int r;
  if (g_row0 < 3072) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out; r = g_row;
  } else if (g_row0 < 4096) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out; r = g_row - 3072;
  } else if (g_row0 < 5120) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out; r = g_row - 4096;
  } else if (g_row0 < 8192) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out; r = g_row - 5120;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out; r = g_row - 8192;
  }

  // Bank-conflict-free SoA s_xq[4][144] (2.25 KiB) + 9 per-256-group activation scales.
  __shared__ int s_xq[4][144];
  __shared__ float s_xsc[9];
  if (tid < 144) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    // Half-warp all-reduce max over 16 lanes = 1 exact 256-elem group!
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (hlane == 0) s_xsc[hw] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const uint4* wv_p =
      reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(r) * kH);
  float acc = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 9; ++iter) {
    const int i = hlane + iter * 16;  // 0..143
    const uint4 vw = __ldcs(wv_p + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[iter], acc);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
  }
  if (hlane == 0) out_base[r] = f_to_bf(acc * s_base[r]);
}

// Wave 134: Head-sharded TP=2/TP=4 W8A8 __dp4a Fused QKV+Gate+Rel+Sink (+dyn_sconv) (m == 1).
__global__ void __launch_bounds__(256, 8) fused_qkv_gate_rel_sink_fp8_tp_m1_kernel(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const uint8_t* __restrict__ wq,
    const float* __restrict__ sq, const uint8_t* __restrict__ wk,
    const float* __restrict__ sk, const uint8_t* __restrict__ wv,
    const float* __restrict__ sv, const uint8_t* __restrict__ wgate,
    const float* __restrict__ sgate, const uint8_t* __restrict__ wrel,
    const float* __restrict__ srel, const dev_bf16* __restrict__ wsink,
    const dev_bf16* __restrict__ k_sconv_proj,
    const dev_bf16* __restrict__ v_sconv_proj, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out,
    dev_bf16* __restrict__ sink_out, dev_bf16* __restrict__ dyn_wk_out,
    dev_bf16* __restrict__ dyn_wv_out, int q_heads, int kv_heads,
    bool is_full) {
  constexpr int kH = 2304;
  const int q_w = q_heads * 128;
  const int kv_w = kv_heads * 128;
  const int rel_w = q_heads * 16;
  const int dyn_w = kv_heads * 4;
  const int off_k = q_w;
  const int off_v = off_k + kv_w;
  const int off_g = off_v + kv_w;
  const int off_r = off_g + q_w;
  const int main_rows = off_r + rel_w;
  const int total_rows = main_rows + q_heads + (is_full ? (2 * dyn_w) : 0);

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int g_row0 = blockIdx.x * 16;
  const int g_row = g_row0 + hw;

  if (g_row0 >= main_rows) {
    if (g_row >= total_rows) return;
    const dev_bf16* x_ptr;
    const dev_bf16* w_row;
    dev_bf16* out_ptr;
    const int tr = g_row - main_rows;
    if (tr < q_heads) {
      x_ptr = q_in;
      w_row = wsink + static_cast<size_t>(tr) * kH;
      out_ptr = sink_out + tr;
    } else if (tr < q_heads + dyn_w) {
      const int r = tr - q_heads;
      x_ptr = k_in;
      w_row = k_sconv_proj + static_cast<size_t>(r) * kH;
      out_ptr = dyn_wk_out + r;
    } else {
      const int r = tr - q_heads - dyn_w;
      x_ptr = v_in;
      w_row = v_sconv_proj + static_cast<size_t>(r) * kH;
      out_ptr = dyn_wv_out + r;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    const uint4* wv_p = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
#pragma unroll 4
    for (int iter = 0; iter < 18; ++iter) {
      const int i = hlane + iter * 16;
      const uint4 vx = __ldg(xv + i);
      const uint4 vw = __ldcs(wv_p + i);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(bx[j]);
        const float2 fw = __bfloat1622float2(bw[j]);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (hlane == 0) *out_ptr = f_to_bf(acc);
    return;
  }

  const dev_bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  dev_bf16* out_base;
  int r;
  if (g_row0 < off_k) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out; r = g_row;
  } else if (g_row0 < off_v) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out; r = g_row - off_k;
  } else if (g_row0 < off_g) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out; r = g_row - off_v;
  } else if (g_row0 < off_r) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out; r = g_row - off_g;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out; r = g_row - off_r;
  }

  __shared__ int s_xq[4][144];
  __shared__ float s_xsc[9];
  if (tid < 144) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (hlane == 0) s_xsc[hw] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const uint4* wv_p =
      reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(r) * kH);
  float acc = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 9; ++iter) {
    const int i = hlane + iter * 16;
    const uint4 vw = __ldcs(wv_p + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[iter], acc);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
  }
  if (hlane == 0) out_base[r] = f_to_bf(acc * s_base[r]);
}

// Fused Q(scaled_l2_clip+log_scale) + K(sconv+l2_clip+kv_write) +
// V(sconv+head_rmsnorm+kv_write) + Rel(scaled_l2_clip+log_scale) in 1 launch!
__global__ void fused_qkv_rel_post_kvwrite_m1_kernel(
    dev_bf16* __restrict__ q_buf, const dev_bf16* __restrict__ q_clip_scale,
    const dev_bf16* __restrict__ k_buf, const dev_bf16* __restrict__ k_sconv,
    const dev_bf16* __restrict__ dyn_wk, float* __restrict__ conv_k,
    dev_bf16* __restrict__ k_pool, const dev_bf16* __restrict__ v_buf,
    const dev_bf16* __restrict__ v_sconv, const dev_bf16* __restrict__ dyn_wv,
    float* __restrict__ conv_v, dev_bf16* __restrict__ v_pool,
    dev_bf16* __restrict__ rel_buf, const dev_bf16* __restrict__ rel_clip_scale,
    const int* __restrict__ d_pos, const int32_t* __restrict__ block_table,
    bool is_full, float qk_thr, float rel_thr, float log_alpha, int log_floor,
    int kv_ring_mask, int q_heads, int kv_heads) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int kv_w = kv_heads * 128;
  __shared__ float s_w[4];

  auto block_sum_128 = [&](float v) -> float {
    v = warp_sum(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    return tot;
  };

  if (bid < q_heads) {
    // Q head h = bid (128 dims): scaled_l2_clip (+ log_scale if is_full)
    const int base = bid * 128;
    const float z = bf_to_f(q_buf[base + tid]) * bf_to_f(q_clip_scale[base + tid]);
    const float norm = sqrtf(block_sum_128(z * z));
    const float mul = fminf(1.0f, qk_thr / (norm + 1e-6f));
    float out_v = z * mul;
    if (is_full) {
      out_v = bf_to_f(f_to_bf(out_v));
      const float ratio =
          fmaxf(static_cast<float>((*d_pos) + 1) / static_cast<float>(log_floor),
                1.0f);
      out_v *= (1.0f + log_alpha * logf(ratio));
    }
    q_buf[base + tid] = f_to_bf(out_v);
  } else if (bid < q_heads + kv_heads) {
    // K head h = bid - q_heads (128 dims): sconv4 -> l2_clip -> kv_write
    const int h = bid - q_heads;
    const int c = h * 128 + tid;
    const float cur = bf_to_f(k_buf[c]);
    float4 st = reinterpret_cast<const float4*>(conv_k)[c];
    float sc_val;
    if (!is_full) {
      const uint2 wpack = reinterpret_cast<const uint2*>(k_sconv)[c];
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
      const float2 w01 = __bfloat1622float2(wb[0]);
      const float2 w23 = __bfloat1622float2(wb[1]);
      const float conv =
          w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
      sc_val = (conv + cur) * rsqrtf(5.0f);
    } else {
      const int dbase = h * 4;
      const float w0 = bf_to_f(k_sconv[0 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 0]);
      const float w1 = bf_to_f(k_sconv[1 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 1]);
      const float w2 = bf_to_f(k_sconv[2 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 2]);
      const float w3 = bf_to_f(k_sconv[3 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 3]);
      const float conv = w0 * cur + w1 * st.w + w2 * st.z + w3 * st.y;
      sc_val = (conv + cur) * (1.0f / 3.0f);
    }
    reinterpret_cast<float4*>(conv_k)[c] = make_float4(st.y, st.z, st.w, cur);
    const float z = bf_to_f(f_to_bf(sc_val));
    const float norm = sqrtf(block_sum_128(z * z));
    const float mul = fminf(1.0f, qk_thr / (norm + 1e-6f));
    const size_t ppos = paged_kv_pos(*d_pos, kv_ring_mask, block_table);
    k_pool[ppos * kv_w + c] = f_to_bf(z * mul);
  } else if (bid < q_heads + 2 * kv_heads) {
    // V head h = bid - q_heads - kv_heads (128 dims): sconv4 -> head_rmsnorm -> kv_write
    const int h = bid - q_heads - kv_heads;
    const int c = h * 128 + tid;
    const float cur = bf_to_f(v_buf[c]);
    float4 st = reinterpret_cast<const float4*>(conv_v)[c];
    float sc_val;
    if (!is_full) {
      const uint2 wpack = reinterpret_cast<const uint2*>(v_sconv)[c];
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
      const float2 w01 = __bfloat1622float2(wb[0]);
      const float2 w23 = __bfloat1622float2(wb[1]);
      const float conv =
          w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
      sc_val = (conv + cur) * rsqrtf(5.0f);
    } else {
      const int dbase = h * 4;
      const float w0 = bf_to_f(v_sconv[0 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 0]);
      const float w1 = bf_to_f(v_sconv[1 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 1]);
      const float w2 = bf_to_f(v_sconv[2 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 2]);
      const float w3 = bf_to_f(v_sconv[3 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 3]);
      const float conv = w0 * cur + w1 * st.w + w2 * st.z + w3 * st.y;
      sc_val = (conv + cur) * (1.0f / 3.0f);
    }
    reinterpret_cast<float4*>(conv_v)[c] = make_float4(st.y, st.z, st.w, cur);
    const float z = bf_to_f(f_to_bf(sc_val));
    const float sc = rsqrtf(block_sum_128(z * z) * (1.0f / 128.0f) + 1e-6f);
    const size_t ppos = paged_kv_pos(*d_pos, kv_ring_mask, block_table);
    v_pool[ppos * kv_w + c] = f_to_bf(z * sc);
  } else {
    // Rel head h = bid - (q_heads + 2 * kv_heads) (16 dims)
    if (tid < 32) {
      const int h = bid - (q_heads + 2 * kv_heads);
      const int base = h * 16;
      const float z =
          (tid < 16)
              ? (bf_to_f(rel_buf[base + tid]) * bf_to_f(rel_clip_scale[base + tid]))
              : 0.0f;
      const float sq = warp_sum(z * z);
      const float norm = sqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0));
      const float mul = fminf(1.0f, rel_thr / (norm + 1e-6f));
      if (tid < 16) {
        float out_v = z * mul;
        if (is_full) {
          out_v = bf_to_f(f_to_bf(out_v));
          const float ratio = fmaxf(
              static_cast<float>((*d_pos) + 1) / static_cast<float>(log_floor),
              1.0f);
          out_v *= (1.0f + log_alpha * logf(ratio));
        }
        rel_buf[base + tid] = f_to_bf(out_v);
      }
    }
  }
}

// FP8 E4M3 KV cache variant of fused_qkv_rel_post_kvwrite_m1_kernel.
__global__ void fused_qkv_rel_post_kvwrite_fp8_m1_kernel(
    dev_bf16* __restrict__ q_buf, const dev_bf16* __restrict__ q_clip_scale,
    const dev_bf16* __restrict__ k_buf, const dev_bf16* __restrict__ k_sconv,
    const dev_bf16* __restrict__ dyn_wk, float* __restrict__ conv_k,
    uint8_t* __restrict__ k_pool_fp8, float* __restrict__ k_scale_pool,
    const dev_bf16* __restrict__ v_buf, const dev_bf16* __restrict__ v_sconv,
    const dev_bf16* __restrict__ dyn_wv, float* __restrict__ conv_v,
    uint8_t* __restrict__ v_pool_fp8, float* __restrict__ v_scale_pool,
    dev_bf16* __restrict__ rel_buf, const dev_bf16* __restrict__ rel_clip_scale,
    const int* __restrict__ d_pos, const int32_t* __restrict__ block_table,
    bool is_full, float qk_thr, float rel_thr, float log_alpha, int log_floor,
    int kv_ring_mask, int q_heads, int kv_heads) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int kv_w = kv_heads * 128;
  __shared__ float s_w[4];

  auto block_sum_128 = [&](float v) -> float {
    v = warp_sum(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    return s_w[0] + s_w[1] + s_w[2] + s_w[3];
  };
  auto block_max_128 = [&](float v) -> float {
    v = warp_max(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    return fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
  };

  if (bid < q_heads) {
    const int base = bid * 128;
    const float z = bf_to_f(q_buf[base + tid]) * bf_to_f(q_clip_scale[base + tid]);
    const float norm = sqrtf(block_sum_128(z * z));
    const float mul = fminf(1.0f, qk_thr / (norm + 1e-6f));
    float out_v = z * mul;
    if (is_full) {
      out_v = bf_to_f(f_to_bf(out_v));
      const float ratio =
          fmaxf(static_cast<float>((*d_pos) + 1) / static_cast<float>(log_floor),
                1.0f);
      out_v *= (1.0f + log_alpha * logf(ratio));
    }
    q_buf[base + tid] = f_to_bf(out_v);
  } else if (bid < q_heads + kv_heads) {
    const int h = bid - q_heads;
    const int c = h * 128 + tid;
    const float cur = bf_to_f(k_buf[c]);
    float4 st = reinterpret_cast<const float4*>(conv_k)[c];
    float sc_val;
    if (!is_full) {
      const uint2 wpack = reinterpret_cast<const uint2*>(k_sconv)[c];
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
      const float2 w01 = __bfloat1622float2(wb[0]);
      const float2 w23 = __bfloat1622float2(wb[1]);
      const float conv =
          w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
      sc_val = (conv + cur) * rsqrtf(5.0f);
    } else {
      const int dbase = h * 4;
      const float w0 = bf_to_f(k_sconv[0 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 0]);
      const float w1 = bf_to_f(k_sconv[1 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 1]);
      const float w2 = bf_to_f(k_sconv[2 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 2]);
      const float w3 = bf_to_f(k_sconv[3 * kv_w + c]) + bf_to_f(dyn_wk[dbase + 3]);
      const float conv = w0 * cur + w1 * st.w + w2 * st.z + w3 * st.y;
      sc_val = (conv + cur) * (1.0f / 3.0f);
    }
    reinterpret_cast<float4*>(conv_k)[c] = make_float4(st.y, st.z, st.w, cur);
    const float z = bf_to_f(f_to_bf(sc_val));
    const float norm = sqrtf(block_sum_128(z * z));
    const float mul = fminf(1.0f, qk_thr / (norm + 1e-6f));
    const float val = bf_to_f(f_to_bf(z * mul));
    __syncthreads();
    const float amax = block_max_128(fabsf(val));
    const float scale = fmaxf(amax, 1e-12f) / 448.0f;
    const size_t ppos = paged_kv_pos(*d_pos, kv_ring_mask, block_table);
    if (tid == 0) k_scale_pool[ppos * kv_heads + h] = scale;
    k_pool_fp8[ppos * kv_w + c] =
        static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val / scale, __NV_SATFINITE, __NV_E4M3));
  } else if (bid < q_heads + 2 * kv_heads) {
    const int h = bid - q_heads - kv_heads;
    const int c = h * 128 + tid;
    const float cur = bf_to_f(v_buf[c]);
    float4 st = reinterpret_cast<const float4*>(conv_v)[c];
    float sc_val;
    if (!is_full) {
      const uint2 wpack = reinterpret_cast<const uint2*>(v_sconv)[c];
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
      const float2 w01 = __bfloat1622float2(wb[0]);
      const float2 w23 = __bfloat1622float2(wb[1]);
      const float conv =
          w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
      sc_val = (conv + cur) * rsqrtf(5.0f);
    } else {
      const int dbase = h * 4;
      const float w0 = bf_to_f(v_sconv[0 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 0]);
      const float w1 = bf_to_f(v_sconv[1 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 1]);
      const float w2 = bf_to_f(v_sconv[2 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 2]);
      const float w3 = bf_to_f(v_sconv[3 * kv_w + c]) + bf_to_f(dyn_wv[dbase + 3]);
      const float conv = w0 * cur + w1 * st.w + w2 * st.z + w3 * st.y;
      sc_val = (conv + cur) * (1.0f / 3.0f);
    }
    reinterpret_cast<float4*>(conv_v)[c] = make_float4(st.y, st.z, st.w, cur);
    const float z = bf_to_f(f_to_bf(sc_val));
    const float sc = rsqrtf(block_sum_128(z * z) * (1.0f / 128.0f) + 1e-6f);
    const float val = bf_to_f(f_to_bf(z * sc));
    __syncthreads();
    const float amax = block_max_128(fabsf(val));
    const float scale = fmaxf(amax, 1e-12f) / 448.0f;
    const size_t ppos = paged_kv_pos(*d_pos, kv_ring_mask, block_table);
    if (tid == 0) v_scale_pool[ppos * kv_heads + h] = scale;
    v_pool_fp8[ppos * kv_w + c] =
        static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val / scale, __NV_SATFINITE, __NV_E4M3));
  } else {
    if (tid < 32) {
      const int h = bid - (q_heads + 2 * kv_heads);
      const int base = h * 16;
      const float z =
          (tid < 16)
              ? (bf_to_f(rel_buf[base + tid]) * bf_to_f(rel_clip_scale[base + tid]))
              : 0.0f;
      const float sq = warp_sum(z * z);
      const float norm = sqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0));
      const float mul = fminf(1.0f, rel_thr / (norm + 1e-6f));
      if (tid < 16) {
        float out_v = z * mul;
        if (is_full) {
          out_v = bf_to_f(f_to_bf(out_v));
          const float ratio = fmaxf(
              static_cast<float>((*d_pos) + 1) / static_cast<float>(log_floor),
              1.0f);
          out_v *= (1.0f + log_alpha * logf(ratio));
        }
        rel_buf[base + tid] = f_to_bf(out_v);
      }
    }
  }
}

// Zero-SMEM 92%-occupancy (576 blocks x 256 threads = 2 warps/row = 59 warps/SM!)
// fused Wo [2304, 3072] GEMV + attn_sconv + residual (+ optional bs copy).
__global__ void fused_wo_sconv_res_m1_kernel(
    const dev_bf16* __restrict__ gated_attn_out,
    const dev_bf16* __restrict__ wo, const dev_bf16* __restrict__ attn_sconv,
    float* __restrict__ conv_attn, const dev_bf16* __restrict__ h_cur,
    float* __restrict__ residual_f32, dev_bf16* __restrict__ bs_dst) {
  constexpr int kQWidth = 3072;
  constexpr int kH = 2304;
  const int warp_id = threadIdx.x >> 5;  // 0..7 (4 rows x 2 split-K warps/row)
  const int lane = threadIdx.x & 31;
  const int local_r = warp_id >> 1;      // 0..3
  const int k_half = warp_id & 1;        // 0 or 1
  const int d = blockIdx.x * 4 + local_r;
  if (d >= kH) return;

  const uint4* xv = reinterpret_cast<const uint4*>(gated_attn_out);
  const uint4* wv =
      reinterpret_cast<const uint4*>(wo + static_cast<size_t>(d) * kQWidth);
  float acc = 0.0f;
  const int iter_start = k_half * 6;
#pragma unroll
  for (int iter = 0; iter < 6; ++iter) {  // 192 uint4s / 32 lanes = 6 exact per half!
    const int i = lane + (iter_start + iter) * 32;
    const uint4 vx = __ldg(xv + i);
    const uint4 vw = __ldcs(wv + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc += fx.x * fw.x + fx.y * fw.y;
    }
  }
  acc = warp_sum(acc);
  __shared__ float s_part[4][2];
  if (lane == 0) s_part[local_r][k_half] = acc;
  __syncthreads();
  if (k_half == 0 && lane == 0) {
    const float cur = bf_to_f(f_to_bf(s_part[local_r][0] + s_part[local_r][1]));
    const uint2 wpack = reinterpret_cast<const uint2*>(attn_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_attn)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_attn)[d] =
        make_float4(st.y, st.z, st.w, cur);
    if (bs_dst != nullptr) {
      residual_f32[d] = sc_out;
      bs_dst[d] = h_cur[d];
    } else {
      residual_f32[d] = bf_to_f(h_cur[d]) + sc_out;
    }
  }
}

// SM90 Native W8A8 __dp4a 92%-Occupancy Fused Wo + attn_sconv + residual (m == 1).
// Grid: 576 blocks x 256 threads (4 rows/block x 2 Split-K warps/row = 59 warps/SM!).
// Quantizes gated_attn_out per-256-group into SoA s_xq[4][192] (3 KiB SMEM) + 3 exact LDG.128 __dp4a iters!
__global__ void fused_wo_sconv_res_fp8_m1_kernel(
    const dev_bf16* __restrict__ gated_attn_out,
    const uint8_t* __restrict__ wo_s8, const float* __restrict__ wo_scale,
    const dev_bf16* __restrict__ attn_sconv, float* __restrict__ conv_attn,
    const dev_bf16* __restrict__ h_cur, float* __restrict__ residual_f32,
    dev_bf16* __restrict__ bs_dst) {
  constexpr int kQWidth = 3072;
  constexpr int kH = 2304;

  __shared__ int s_xq[4][192];  // 3 KiB, zero bank conflicts across all 32 lanes!
  __shared__ float s_xsc[12];
  __shared__ float s_part[4][2];
  const int tid = threadIdx.x;
  if (tid < 192) {
    const int g = tid >> 4;     // 0..11 (12 groups of 256 elements)
    const int gl = tid & 15;    // 0..15
    const uint4* x_u4 = reinterpret_cast<const uint4*>(gated_attn_out);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (gl == 0) s_xsc[g] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int local_r = warp_id >> 1;
  const int k_half = warp_id & 1;
  const int d = blockIdx.x * 4 + local_r;
  if (d >= kH) return;

  const uint4* wv =
      reinterpret_cast<const uint4*>(wo_s8 + static_cast<size_t>(d) * kQWidth);
  float acc = 0.0f;
  const int iter_start = k_half * 3;
#pragma unroll
  for (int iter = 0; iter < 3; ++iter) {
    const int i = lane + (iter_start + iter) * 32;  // 0..191
    const uint4 vw = __ldcs(wv + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[i >> 4], acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) s_part[local_r][k_half] = acc;
  __syncthreads();
  if (k_half == 0 && lane == 0) {
    const float cur = bf_to_f(
        f_to_bf((s_part[local_r][0] + s_part[local_r][1]) * wo_scale[d]));
    const uint2 wpack = reinterpret_cast<const uint2*>(attn_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_attn)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_attn)[d] =
        make_float4(st.y, st.z, st.w, cur);
    if (bs_dst != nullptr) {
      residual_f32[d] = sc_out;
      bs_dst[d] = h_cur[d];
    } else {
      residual_f32[d] = bf_to_f(h_cur[d]) + sc_out;
    }
  }
}

// Wave 134: Column-sharded Wo [2304, q_width] W8A8 __dp4a -> FP32 partial [2304] (m == 1).
// q_width in {768 (TP=4), 1536 (TP=2)}, exact multiple of 256 -> 3 or 6 __dp4a iters!
__global__ void __launch_bounds__(256, 8) wo_fp8_tp_partial_m1_kernel(
    const dev_bf16* __restrict__ gated_attn_out,
    const uint8_t* __restrict__ wo_s8, const float* __restrict__ wo_scale,
    float* __restrict__ out_f32, int q_width) {
  constexpr int kH = 2304;
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int n_u4 = q_width >> 4;    // 48 (TP=4) or 96 (TP=2)
  const int n_grp = q_width >> 8;   // 3 (TP=4) or 6 (TP=2)

  __shared__ int s_xq[4][96];
  __shared__ float s_xsc[6];
  if (tid < n_u4) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(gated_attn_out);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (hlane == 0) s_xsc[hw] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const int d = blockIdx.x * 16 + hw;
  if (d >= kH) return;
  const uint4* wv =
      reinterpret_cast<const uint4*>(wo_s8 + static_cast<size_t>(d) * q_width);
  float acc = 0.0f;
  for (int iter = 0; iter < n_grp; ++iter) {
    const int i = hlane + iter * 16;
    const uint4 vw = __ldcs(wv + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[iter], acc);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
  }
  if (hlane == 0) out_f32[d] = acc * wo_scale[d];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Fused AR_1 (F32 partial) + msg_gate_norm_cat for MLP MessageGate (m == 1, H == 2304).
// NF = K + 1 compile-time keeps float v[NF][8] in registers (runtime N spilled it
// to a 208B local stack frame). FP op order is unchanged.
template <int NF>
__global__ void attn_res_msg_norm_cat_m1_kernel(
    const dev_bf16* __restrict__ bs_base, int bs_stride_elems, int K,
    const float* __restrict__ partial_f32, const float* __restrict__ query,
    const float* __restrict__ msg, float* __restrict__ ar_out,
    dev_bf16* __restrict__ cat_out) {
  constexpr int kH = 2304;
  constexpr int kMaxN = 5;
  const int tid = threadIdx.x;  // 0..287 (9 warps, 8 elems/thread)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  constexpr int N = NF;

  float v[N][8];
  const float4* q4 = reinterpret_cast<const float4*>(query);
  const float4 q0 = q4[tid * 2];
  const float4 q1 = q4[tid * 2 + 1];

  __shared__ float s_wsq[kMaxN][9];
  __shared__ float s_wdot[kMaxN][9];
  __shared__ float s_alpha[kMaxN];

#pragma unroll
  for (int n = 0; n < N; ++n) {
    if (n < K) {
      const uint4 vp = reinterpret_cast<const uint4*>(
          bs_base + static_cast<size_t>(n) * bs_stride_elems)[tid];
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vp);
      const float2 f0 = __bfloat1622float2(vb[0]);
      const float2 f1 = __bfloat1622float2(vb[1]);
      const float2 f2 = __bfloat1622float2(vb[2]);
      const float2 f3 = __bfloat1622float2(vb[3]);
      v[n][0] = f0.x; v[n][1] = f0.y; v[n][2] = f1.x; v[n][3] = f1.y;
      v[n][4] = f2.x; v[n][5] = f2.y; v[n][6] = f3.x; v[n][7] = f3.y;
    } else {
      const float4* p4 = reinterpret_cast<const float4*>(partial_f32);
      const float4 p0 = p4[tid * 2];
      const float4 p1 = p4[tid * 2 + 1];
      v[n][0] = p0.x; v[n][1] = p0.y; v[n][2] = p0.z; v[n][3] = p0.w;
      v[n][4] = p1.x; v[n][5] = p1.y; v[n][6] = p1.z; v[n][7] = p1.w;
    }
    const float sq = warp_sum(
        v[n][0]*v[n][0] + v[n][1]*v[n][1] + v[n][2]*v[n][2] + v[n][3]*v[n][3] +
        v[n][4]*v[n][4] + v[n][5]*v[n][5] + v[n][6]*v[n][6] + v[n][7]*v[n][7]);
    const float dt = warp_sum(
        v[n][0]*q0.x + v[n][1]*q0.y + v[n][2]*q0.z + v[n][3]*q0.w +
        v[n][4]*q1.x + v[n][5]*q1.y + v[n][6]*q1.z + v[n][7]*q1.w);
    if (lane == 0) {
      s_wsq[n][wid] = sq;
      s_wdot[n][wid] = dt;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float logits[kMaxN];
    float inv_rms[kMaxN];
    float mx = -FLT_MAX;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      float tsq = 0.0f, tdot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) {
        tsq += s_wsq[n][w];
        tdot += s_wdot[n][w];
      }
      const float rsc = rsqrtf(tsq * (1.0f / 2304.0f) + 1e-6f);
      inv_rms[n] = rsc;
      logits[n] = (tdot * rsc) * (1.0f / 48.0f);
      mx = fmaxf(mx, logits[n]);
    }
    float sm = 0.0f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      logits[n] = expf(logits[n] - mx);
      sm += logits[n];
    }
    const float inv = 1.0f / sm;
#pragma unroll
    for (int n = 0; n < N; ++n) s_alpha[n] = logits[n] * inv * inv_rms[n];
  }
  __syncthreads();

  float ar[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const float a = s_alpha[n];
#pragma unroll
    for (int j = 0; j < 8; ++j) ar[j] += a * v[n][j];
  }
  // Store ar_out (needed by msg_gate_apply).
  float4* ar4 = reinterpret_cast<float4*>(ar_out);
  ar4[tid * 2] = make_float4(ar[0], ar[1], ar[2], ar[3]);
  ar4[tid * 2 + 1] = make_float4(ar[4], ar[5], ar[6], ar[7]);

  // Now unweighted RMSNorm(ar) and unweighted RMSNorm(msg) -> cat_out [4608].
  const float4* m4 = reinterpret_cast<const float4*>(msg);
  const float4 vm0 = m4[tid * 2];
  const float4 vm1 = m4[tid * 2 + 1];
  float sx = ar[0]*ar[0] + ar[1]*ar[1] + ar[2]*ar[2] + ar[3]*ar[3] +
             ar[4]*ar[4] + ar[5]*ar[5] + ar[6]*ar[6] + ar[7]*ar[7];
  float sm_v = vm0.x*vm0.x + vm0.y*vm0.y + vm0.z*vm0.z + vm0.w*vm0.w +
               vm1.x*vm1.x + vm1.y*vm1.y + vm1.z*vm1.z + vm1.w*vm1.w;
  __shared__ float swx[9], swm[9], s_scx, s_scm;
  sx = warp_sum(sx);
  sm_v = warp_sum(sm_v);
  if (lane == 0) { swx[wid] = sx; swm[wid] = sm_v; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) { tx += swx[w]; tm += swm[w]; }
    s_scx = rsqrtf(tx * (1.0f / 2304.0f) + 1e-6f);
    s_scm = rsqrtf(tm * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float scx = s_scx, scm = s_scm;
  __nv_bfloat162 ox[4], om[4];
  ox[0] = __floats2bfloat162_rn(ar[0] * scx, ar[1] * scx);
  ox[1] = __floats2bfloat162_rn(ar[2] * scx, ar[3] * scx);
  ox[2] = __floats2bfloat162_rn(ar[4] * scx, ar[5] * scx);
  ox[3] = __floats2bfloat162_rn(ar[6] * scx, ar[7] * scx);
  om[0] = __floats2bfloat162_rn(vm0.x * scm, vm0.y * scm);
  om[1] = __floats2bfloat162_rn(vm0.z * scm, vm0.w * scm);
  om[2] = __floats2bfloat162_rn(vm1.x * scm, vm1.y * scm);
  om[3] = __floats2bfloat162_rn(vm1.z * scm, vm1.w * scm);
  reinterpret_cast<uint4*>(cat_out)[tid] = *reinterpret_cast<const uint4*>(ox);
  reinterpret_cast<uint4*>(cat_out + kH)[tid] = *reinterpret_cast<const uint4*>(om);
}

// ---- Attention Residual (AR_R) & Message Gate -----------------------------

// Parallel R-block vectorized 288-thread AR_R: grid(m, R) runs all R queries in
// parallel across R SMs! Uses LDG.128 (uint4/float4) and optionally fuses RMSNorm.
// SF = K + 1 is compile-time: it makes every z[s] index constant so z stays in
// registers. A runtime S forced float z[5][8] into local memory (192B stack frame).
template <bool kFuseRmsNorm, int SF>
__global__ void attn_res_vec288_kernel(
    const dev_bf16* __restrict__ bs_base, int bs_stride_elems, int K,
    const void* __restrict__ partial, bool partial_is_bf16,
    const float* __restrict__ queries, float* __restrict__ out,
    const dev_bf16* __restrict__ gamma0, const dev_bf16* __restrict__ gamma1,
    const dev_bf16* __restrict__ gamma2, dev_bf16* __restrict__ dst0,
    dev_bf16* __restrict__ dst1, dev_bf16* __restrict__ dst2, int m) {
  const int mi = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;  // 0..287 (9 warps)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  constexpr int S = SF;  // K + 1 <= 5

  float z[SF][8];
  float sq[SF] = {};
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    if (s < S) {
      if (s < K) {
        const uint4* p = reinterpret_cast<const uint4*>(
            bs_base + static_cast<size_t>(s) * bs_stride_elems +
            static_cast<size_t>(mi) * 2304);
        const uint4 v = p[tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b[0]);
        const float2 f1 = __bfloat1622float2(b[1]);
        const float2 f2 = __bfloat1622float2(b[2]);
        const float2 f3 = __bfloat1622float2(b[3]);
        z[s][0] = f0.x; z[s][1] = f0.y; z[s][2] = f1.x; z[s][3] = f1.y;
        z[s][4] = f2.x; z[s][5] = f2.y; z[s][6] = f3.x; z[s][7] = f3.y;
      } else if (partial_is_bf16) {
        const uint4* p = reinterpret_cast<const uint4*>(
            static_cast<const dev_bf16*>(partial) +
            static_cast<size_t>(mi) * 2304);
        const uint4 v = p[tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b[0]);
        const float2 f1 = __bfloat1622float2(b[1]);
        const float2 f2 = __bfloat1622float2(b[2]);
        const float2 f3 = __bfloat1622float2(b[3]);
        z[s][0] = f0.x; z[s][1] = f0.y; z[s][2] = f1.x; z[s][3] = f1.y;
        z[s][4] = f2.x; z[s][5] = f2.y; z[s][6] = f3.x; z[s][7] = f3.y;
      } else {
        const float4* p = reinterpret_cast<const float4*>(
            static_cast<const float*>(partial) +
            static_cast<size_t>(mi) * 2304);
        const float4 v0 = p[tid * 2];
        const float4 v1 = p[tid * 2 + 1];
        z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
        z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
      }
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc += z[s][k] * z[s][k];
      sq[s] = acc;
    }
  }

  // Load ONLY query r while computing sq!
  const float4* q4 = reinterpret_cast<const float4*>(
      queries + static_cast<size_t>(r) * 2304);
  const float4 q0 = q4[tid * 2];
  const float4 q1 = q4[tid * 2 + 1];

  __shared__ float s_wsq[5][9];
  __shared__ float s_wdot[5][9];
  __shared__ float s_weights[5];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float ws = warp_sum(sq[s]);
    if (lane == 0) s_wsq[s][wid] = ws;
    const float dot = q0.x * z[s][0] + q0.y * z[s][1] + q0.z * z[s][2] +
                      q0.w * z[s][3] + q1.x * z[s][4] + q1.y * z[s][5] +
                      q1.z * z[s][6] + q1.w * z[s][7];
    const float wd = warp_sum(dot);
    if (lane == 0) s_wdot[s][wid] = wd;
  }
  __syncthreads();
  __shared__ float s_inv_rms[5];
  if (tid == 0) {
    float sc[5];
    float mx = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      float tsq = 0.0f, tdot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) {
        tsq += s_wsq[s][w];
        tdot += s_wdot[s][w];
      }
      const float ir = rsqrtf(tsq * (1.0f / 2304.0f) + 1e-6f);
      s_inv_rms[s] = ir;
      sc[s] = (tdot * ir) * (1.0f / 48.0f);
      mx = fmaxf(mx, sc[s]);
    }
    float sum_e = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      sc[s] = expf(sc[s] - mx);
      sum_e += sc[s];
    }
    const float inv = 1.0f / sum_e;
#pragma unroll
    for (int s = 0; s < S; ++s) s_weights[s] = sc[s] * inv * s_inv_rms[s];
  }
  __syncthreads();

  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) v += s_weights[s] * z[s][k];
    acc[k] = v;
  }

  if constexpr (!kFuseRmsNorm) {
    float4* dst4 = reinterpret_cast<float4*>(
        out + (static_cast<size_t>(r) * m + mi) * 2304);
    dst4[tid * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst4[tid * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  } else {
    float sq_r = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq_r += acc[k] * acc[k];
    __shared__ float s_rn_w[9];
    __shared__ float s_rn_sc;
    const float ws = warp_sum(sq_r);
    if (lane == 0) s_rn_w[wid] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) tot += s_rn_w[w];
      s_rn_sc = rsqrtf(tot * (1.0f / 2304.0f) + 1e-6f);
    }
    __syncthreads();
    const float sc = s_rn_sc;
    const dev_bf16* g_ptr = (r == 0) ? gamma0 : ((r == 1) ? gamma1 : gamma2);
    dev_bf16* d_ptr =
        ((r == 0) ? dst0 : ((r == 1) ? dst1 : dst2)) +
        static_cast<size_t>(mi) * 2304;
    const uint4 gv = reinterpret_cast<const uint4*>(g_ptr)[tid];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const float2 g0 = __bfloat1622float2(gb[0]);
    const float2 g1 = __bfloat1622float2(gb[1]);
    const float2 g2 = __bfloat1622float2(gb[2]);
    const float2 g3 = __bfloat1622float2(gb[3]);
    __nv_bfloat162 o2[4];
    o2[0] = __floats2bfloat162_rn(acc[0] * sc * g0.x, acc[1] * sc * g0.y);
    o2[1] = __floats2bfloat162_rn(acc[2] * sc * g1.x, acc[3] * sc * g1.y);
    o2[2] = __floats2bfloat162_rn(acc[4] * sc * g2.x, acc[5] * sc * g2.y);
    o2[3] = __floats2bfloat162_rn(acc[6] * sc * g3.x, acc[7] * sc * g3.y);
    reinterpret_cast<uint4*>(d_ptr)[tid] = *reinterpret_cast<const uint4*>(o2);
  }
}

// Fused parallel msg4 (blocks 0..3) + attention AR (blocks 4..4+R_attn-1) in ONE launch!
// Runs 5 or 7 blocks in parallel across SMs with only 1 barrier inside each block!
__global__ void __launch_bounds__(288) fused_msg4_and_attn_res_m1_kernel(
    const dev_bf16* __restrict__ prev_bs, const dev_bf16* __restrict__ h_prev,
    const float* __restrict__ msg_queries, float* __restrict__ msg4_out,
    const dev_bf16* __restrict__ bs_base, int bs_stride_elems, int K_bs,
    const dev_bf16* __restrict__ h_cur, const float* __restrict__ attn_queries,
    float* __restrict__ ar_out) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..287 (9 warps)
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const bool is_msg = (bid < 4);
  const int r = is_msg ? bid : (bid - 4);
  const int K = is_msg ? 1 : K_bs;
  const int S = K + 1;
  const dev_bf16* bs_p = is_msg ? prev_bs : bs_base;
  const int bs_st = is_msg ? 0 : bs_stride_elems;
  const dev_bf16* part_p = is_msg ? h_prev : h_cur;
  const float* q_ptr = (is_msg ? msg_queries : attn_queries) +
                       static_cast<size_t>(r) * 2304;
  float* out_ptr = (is_msg ? msg4_out : ar_out) + static_cast<size_t>(r) * 2304;

  float z[5][8];
  float sq[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    if (s < S) {
      const dev_bf16* src =
          (s < K) ? (bs_p + static_cast<size_t>(s) * bs_st) : part_p;
      const uint4 v = reinterpret_cast<const uint4*>(src)[tid];
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
      const float2 f0 = __bfloat1622float2(b[0]);
      const float2 f1 = __bfloat1622float2(b[1]);
      const float2 f2 = __bfloat1622float2(b[2]);
      const float2 f3 = __bfloat1622float2(b[3]);
      z[s][0] = f0.x; z[s][1] = f0.y; z[s][2] = f1.x; z[s][3] = f1.y;
      z[s][4] = f2.x; z[s][5] = f2.y; z[s][6] = f3.x; z[s][7] = f3.y;
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc += z[s][k] * z[s][k];
      sq[s] = acc;
    }
  }

  const float4* q4 = reinterpret_cast<const float4*>(q_ptr);
  const float4 q0 = q4[tid * 2];
  const float4 q1 = q4[tid * 2 + 1];

  __shared__ float s_wsq[5][9];
  __shared__ float s_wdot[5][9];
  __shared__ float s_weights[5];
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    if (s >= S) continue;
    const float ws = warp_sum(sq[s]);
    if (lane == 0) s_wsq[s][wid] = ws;
    const float dot = q0.x * z[s][0] + q0.y * z[s][1] + q0.z * z[s][2] +
                      q0.w * z[s][3] + q1.x * z[s][4] + q1.y * z[s][5] +
                      q1.z * z[s][6] + q1.w * z[s][7];
    const float wd = warp_sum(dot);
    if (lane == 0) s_wdot[s][wid] = wd;
  }
  __syncthreads();
  if (tid == 0) {
    float sc[5], irs[5];
    float mx = -FLT_MAX;
    for (int s = 0; s < S; ++s) {
      float tsq = 0.0f, tdot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) {
        tsq += s_wsq[s][w];
        tdot += s_wdot[s][w];
      }
      irs[s] = rsqrtf(tsq * (1.0f / 2304.0f) + 1e-6f);
      sc[s] = (tdot * irs[s]) * (1.0f / 48.0f);
      mx = fmaxf(mx, sc[s]);
    }
    float sum_e = 0.0f;
    for (int s = 0; s < S; ++s) {
      sc[s] = expf(sc[s] - mx);
      sum_e += sc[s];
    }
    const float inv = 1.0f / sum_e;
    for (int s = 0; s < S; ++s) s_weights[s] = sc[s] * inv * irs[s];
  }
  __syncthreads();

  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (s < S) v += s_weights[s] * z[s][k];
    }
    acc[k] = v;
  }
  float4* dst4 = reinterpret_cast<float4*>(out_ptr);
  dst4[tid * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst4[tid * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Barrier-free batched MessageGate + RMSNorm for 3 controllers (attn entry, m == 1):
// 4 tiny ultra-fast parallel launches (~7.5 us total vs 20.8 us barrier-bound / 33.7 us baseline!).
__global__ void batched_msg_norm_cat3_m1_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    dev_bf16* __restrict__ cat_out) {
  constexpr int kH = 2304;
  const int c = blockIdx.x;  // 0, 1, 2
  const int tid = threadIdx.x;  // 0..287 (9 warps, 8 elems/thread = 2304 exact!)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const float* x_c = (c == 0) ? x0 : ((c == 1) ? x1 : x2);
  const float* m_c = (c == 0) ? msg0 : ((c == 1) ? msg1 : msg2);
  dev_bf16* cr = cat_out + static_cast<size_t>(c) * (2 * kH);

  const float4* x4 = reinterpret_cast<const float4*>(x_c);
  const float4* m4 = reinterpret_cast<const float4*>(m_c);
  const float4 vx0 = x4[tid * 2], vx1 = x4[tid * 2 + 1];
  const float4 vm0 = m4[tid * 2], vm1 = m4[tid * 2 + 1];
  float sx = vx0.x * vx0.x + vx0.y * vx0.y + vx0.z * vx0.z + vx0.w * vx0.w +
             vx1.x * vx1.x + vx1.y * vx1.y + vx1.z * vx1.z + vx1.w * vx1.w;
  float sm = vm0.x * vm0.x + vm0.y * vm0.y + vm0.z * vm0.z + vm0.w * vm0.w +
             vm1.x * vm1.x + vm1.y * vm1.y + vm1.z * vm1.z + vm1.w * vm1.w;
  __shared__ float swx[9], swm[9], s_scx, s_scm;
  sx = warp_sum(sx);
  sm = warp_sum(sm);
  if (lane == 0) { swx[wid] = sx; swm[wid] = sm; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) { tx += swx[w]; tm += swm[w]; }
    s_scx = rsqrtf(tx * (1.0f / 2304.0f) + 1e-6f);
    s_scm = rsqrtf(tm * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float scx = s_scx, scm = s_scm;
  __nv_bfloat162 ox[4], om[4];
  ox[0] = __floats2bfloat162_rn(vx0.x * scx, vx0.y * scx);
  ox[1] = __floats2bfloat162_rn(vx0.z * scx, vx0.w * scx);
  ox[2] = __floats2bfloat162_rn(vx1.x * scx, vx1.y * scx);
  ox[3] = __floats2bfloat162_rn(vx1.z * scx, vx1.w * scx);
  om[0] = __floats2bfloat162_rn(vm0.x * scm, vm0.y * scm);
  om[1] = __floats2bfloat162_rn(vm0.z * scm, vm0.w * scm);
  om[2] = __floats2bfloat162_rn(vm1.x * scm, vm1.y * scm);
  om[3] = __floats2bfloat162_rn(vm1.z * scm, vm1.w * scm);
  reinterpret_cast<uint4*>(cr)[tid] = *reinterpret_cast<const uint4*>(ox);
  reinterpret_cast<uint4*>(cr + kH)[tid] = *reinterpret_cast<const uint4*>(om);
}

__global__ void batched_ctrl_down3_m1_kernel(
    const dev_bf16* __restrict__ cat_in, const dev_bf16* __restrict__ down0,
    const dev_bf16* __restrict__ down1, const dev_bf16* __restrict__ down2,
    dev_bf16* __restrict__ g_out) {
  constexpr int kIn = 4608;
  constexpr int kVecN = kIn >> 3;  // 576
  const int c = blockIdx.y;        // 0, 1, 2
  const int r = blockIdx.x;        // 0..63
  const dev_bf16* down_c = (c == 0) ? down0 : ((c == 1) ? down1 : down2);
  const uint4* xv =
      reinterpret_cast<const uint4*>(cat_in + static_cast<size_t>(c) * kIn);
  const uint4* wv =
      reinterpret_cast<const uint4*>(down_c + static_cast<size_t>(r) * kIn);
  float acc = 0.0f;
  for (int i = threadIdx.x; i < kVecN; i += 128) {
    const uint4 vx = xv[i];
    const uint4 vw = wv[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc += fx.x * fw.x + fx.y * fw.y;
    }
  }
  acc = warp_sum(acc);
  __shared__ float smem[4];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    g_out[c * 64 + r] = f_to_bf(smem[0] + smem[1] + smem[2] + smem[3]);
  }
}

// 8-lane-per-dim uint4 vectorized batched MessageGate apply (3 controllers, m == 1).
// Grid: dim3(144, 3) = 432 blocks x 128 threads (16 dims/block, 8 lanes/dim, LDG.128!).
__global__ void batched_msg_apply3_m1_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    const dev_bf16* __restrict__ g_in, const dev_bf16* __restrict__ forget0,
    const dev_bf16* __restrict__ gain0, const dev_bf16* __restrict__ forget1,
    const dev_bf16* __restrict__ gain1, const dev_bf16* __restrict__ forget2,
    const dev_bf16* __restrict__ gain2, float* __restrict__ out) {
  constexpr int kH = 2304;
  constexpr int kRank = 64;
  const int c = blockIdx.y;      // 0, 1, 2
  const int tid = threadIdx.x;   // 0..127
  const int qw = tid >> 3;       // 0..15 (16 dims per block)
  const int qlane = tid & 7;     // 0..7 (8 lanes/dim -> 8 BF16s/lane = 64 exact!)
  const int d = blockIdx.x * 16 + qw;

  __shared__ float s_g[kRank];
  if (tid < kRank) s_g[tid] = bf_to_f(g_in[c * kRank + tid]);
  __syncthreads();
  if (d >= kH) return;

  const dev_bf16* wf = (c == 0) ? forget0 : ((c == 1) ? forget1 : forget2);
  const dev_bf16* wg = (c == 0) ? gain0 : ((c == 1) ? gain1 : gain2);
  const uint4 vwf =
      reinterpret_cast<const uint4*>(wf + static_cast<size_t>(d) * kRank)[qlane];
  const uint4 vwg =
      reinterpret_cast<const uint4*>(wg + static_cast<size_t>(d) * kRank)[qlane];
  const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&vwf);
  const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vwg);
  float af = 0.0f, ag = 0.0f;
  const int gbase = qlane * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 ff = __bfloat1622float2(bf[j]);
    const float2 fg = __bfloat1622float2(bg[j]);
    const float g0 = s_g[gbase + j * 2];
    const float g1 = s_g[gbase + j * 2 + 1];
    af = fmaf(g0, ff.x, fmaf(g1, ff.y, af));
    ag = fmaf(g0, fg.x, fmaf(g1, fg.y, ag));
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    af += __shfl_down_sync(0xFFFFFFFFu, af, off, 8);
    ag += __shfl_down_sync(0xFFFFFFFFu, ag, off, 8);
  }
  if (qlane == 0) {
    const float* xc = (c == 0) ? x0 : ((c == 1) ? x1 : x2);
    const float* mc = (c == 0) ? msg0 : ((c == 1) ? msg1 : msg2);
    out[c * kH + d] = (1.0f - tanhf(af)) * xc[d] + tanhf(ag) * mc[d];
  }
}

__global__ void batched_rmsnorm3_f32_to_bf16_m1_kernel(
    const float* __restrict__ in_f32, const dev_bf16* __restrict__ n0,
    const dev_bf16* __restrict__ n1, const dev_bf16* __restrict__ n2,
    dev_bf16* __restrict__ d0, dev_bf16* __restrict__ d1,
    dev_bf16* __restrict__ d2) {
  const int c = blockIdx.x;  // 0, 1, 2
  const int tid = threadIdx.x;  // 0..287 (9 warps, 8 elems/thread)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const float4* x4 =
      reinterpret_cast<const float4*>(in_f32 + static_cast<size_t>(c) * 2304);
  const float4 v0 = x4[tid * 2];
  const float4 v1 = x4[tid * 2 + 1];
  float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
             v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
  __shared__ float sw[9], s_sc;
  sq = warp_sum(sq);
  if (lane == 0) sw[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += sw[w];
    s_sc = rsqrtf(tot * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float sc = s_sc;
  const dev_bf16* gamma = (c == 0) ? n0 : ((c == 1) ? n1 : n2);
  dev_bf16* dst = (c == 0) ? d0 : ((c == 1) ? d1 : d2);
  const uint4 gv = reinterpret_cast<const uint4*>(gamma)[tid];
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const float2 g0 = __bfloat1622float2(gb[0]);
  const float2 g1 = __bfloat1622float2(gb[1]);
  const float2 g2 = __bfloat1622float2(gb[2]);
  const float2 g3 = __bfloat1622float2(gb[3]);
  __nv_bfloat162 o2[4];
  o2[0] = __floats2bfloat162_rn(v0.x * sc * g0.x, v0.y * sc * g0.y);
  o2[1] = __floats2bfloat162_rn(v0.z * sc * g1.x, v0.w * sc * g1.y);
  o2[2] = __floats2bfloat162_rn(v1.x * sc * g2.x, v1.y * sc * g2.y);
  o2[3] = __floats2bfloat162_rn(v1.z * sc * g3.x, v1.w * sc * g3.y);
  reinterpret_cast<uint4*>(dst)[tid] = *reinterpret_cast<const uint4*>(o2);
}

// One block of 256 threads per token mi. Generic fallback for non-2304 H.
__global__ void attn_res_kernel(const dev_bf16* __restrict__ bs_base,
                                int bs_stride_elems, int K,
                                const void* __restrict__ partial,
                                bool partial_is_bf16,
                                const float* __restrict__ queries,
                                float* __restrict__ out, int R, int m, int H) {
  const int mi = blockIdx.x;
  const int S = K + 1;  // <= 5
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  // Specialized fast path for H == 2304 (9 elements per thread in 256-thread block).
  if (H == 2304 && S <= 5 && R <= 4) {
    float z[5][9];
    float sq[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (s < S) {
        if (s < K) {
          const dev_bf16* p = bs_base +
                              static_cast<size_t>(s) * bs_stride_elems +
                              static_cast<size_t>(mi) * 2304;
#pragma unroll
          for (int k = 0; k < 9; ++k) {
            const float v = bf_to_f(p[threadIdx.x + k * 256]);
            z[s][k] = v;
            sq[s] += v * v;
          }
        } else if (partial_is_bf16) {
          const dev_bf16* p = static_cast<const dev_bf16*>(partial) +
                              static_cast<size_t>(mi) * 2304;
#pragma unroll
          for (int k = 0; k < 9; ++k) {
            const float v = bf_to_f(p[threadIdx.x + k * 256]);
            z[s][k] = v;
            sq[s] += v * v;
          }
        } else {
          const float* p = static_cast<const float*>(partial) +
                           static_cast<size_t>(mi) * 2304;
#pragma unroll
          for (int k = 0; k < 9; ++k) {
            const float v = p[threadIdx.x + k * 256];
            z[s][k] = v;
            sq[s] += v * v;
          }
        }
      }
    }

    __shared__ float s_wsq[5][8];
    __shared__ float s_inv_rms[5];
    for (int s = 0; s < S; ++s) {
      const float ws = warp_sum(sq[s]);
      if (lane == 0) s_wsq[s][wid] = ws;
    }
    __syncthreads();
    if (threadIdx.x < S) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_wsq[threadIdx.x][w];
      s_inv_rms[threadIdx.x] = rsqrtf(tot * (1.0f / 2304.0f) + 1e-6f);
    }
    __syncthreads();

    // Normalize z in registers.
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (s < S) {
        const float ir = s_inv_rms[s];
#pragma unroll
        for (int k = 0; k < 9; ++k) z[s][k] *= ir;
      }
    }

    // Compute all R*S dot products in one barrier.
    __shared__ float s_wdot[20][8];
    __shared__ float s_weights[4][5];
    for (int r = 0; r < R; ++r) {
      const float* qr = queries + static_cast<size_t>(r) * 2304;
      float qreg[9];
#pragma unroll
      for (int k = 0; k < 9; ++k) qreg[k] = qr[threadIdx.x + k * 256];
      for (int s = 0; s < S; ++s) {
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 9; ++k) dot += qreg[k] * z[s][k];
        dot = warp_sum(dot);
        if (lane == 0) s_wdot[r * 5 + s][wid] = dot;
      }
    }
    __syncthreads();
    if (threadIdx.x < R) {
      const int r = threadIdx.x;
      float sc[5];
      float mx = -FLT_MAX;
      for (int s = 0; s < S; ++s) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wdot[r * 5 + s][w];
        sc[s] = tot * (1.0f / 48.0f);
        mx = fmaxf(mx, sc[s]);
      }
      float sum_e = 0.0f;
      for (int s = 0; s < S; ++s) {
        sc[s] = expf(sc[s] - mx);
        sum_e += sc[s];
      }
      const float inv = 1.0f / sum_e;
      for (int s = 0; s < S; ++s) s_weights[r][s] = sc[s] * inv;
    }
    __syncthreads();

    for (int r = 0; r < R; ++r) {
      float* dst = out + (static_cast<size_t>(r) * m + mi) * 2304;
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) acc += s_weights[r][s] * z[s][k];
        dst[threadIdx.x + k * 256] = acc;
      }
    }
    return;
  }

  // Generic fallback for any other H.
  __shared__ float s_inv_rms[6];
  __shared__ float s_weights[4][6];
  auto load_src = [&](int s, int h) -> float {
    if (s < K) {
      const dev_bf16* p = bs_base + static_cast<size_t>(s) * bs_stride_elems +
                          static_cast<size_t>(mi) * H;
      return bf_to_f(p[h]);
    }
    if (partial_is_bf16) {
      const dev_bf16* p =
          static_cast<const dev_bf16*>(partial) + static_cast<size_t>(mi) * H;
      return bf_to_f(p[h]);
    }
    const float* p =
        static_cast<const float*>(partial) + static_cast<size_t>(mi) * H;
    return p[h];
  };
  for (int s = 0; s < S; ++s) {
    float sq = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
      const float v = load_src(s, h);
      sq += v * v;
    }
    const float tot = block_sum_256(sq);
    if (threadIdx.x == 0) s_inv_rms[s] = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    __syncthreads();
  }
  const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
  for (int r = 0; r < R; ++r) {
    const float* qr = queries + static_cast<size_t>(r) * H;
    for (int s = 0; s < S; ++s) {
      float dot = 0.0f;
      const float ir = s_inv_rms[s];
      for (int h = threadIdx.x; h < H; h += blockDim.x) dot += qr[h] * (load_src(s, h) * ir);
      const float tot = block_sum_256(dot);
      if (threadIdx.x == 0) s_weights[r][s] = tot * inv_sqrt_h;
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      float mx = -FLT_MAX;
      for (int s = 0; s < S; ++s) mx = fmaxf(mx, s_weights[r][s]);
      float sum_e = 0.0f;
      for (int s = 0; s < S; ++s) {
        s_weights[r][s] = expf(s_weights[r][s] - mx);
        sum_e += s_weights[r][s];
      }
      for (int s = 0; s < S; ++s) s_weights[r][s] /= sum_e;
    }
    __syncthreads();
  }
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    for (int r = 0; r < R; ++r) {
      float acc = 0.0f;
      for (int s = 0; s < S; ++s) acc += s_weights[r][s] * (load_src(s, h) * s_inv_rms[s]);
      out[(static_cast<size_t>(r) * m + mi) * H + h] = acc;
    }
  }
}

__global__ void msg_gate_norm_cat_kernel(const float* __restrict__ x,
                                         const float* __restrict__ msg,
                                         dev_bf16* __restrict__ cat_out,
                                         int H) {
  const int mi = blockIdx.x;
  const float* xr = x + static_cast<size_t>(mi) * H;
  const float* mr = msg + static_cast<size_t>(mi) * H;
  dev_bf16* cr = cat_out + static_cast<size_t>(mi) * (2 * H);
  if ((H & 3) == 0) {
    const int n4 = H >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* m4 = reinterpret_cast<const float4*>(mr);
    float sumx = 0.0f, summ = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const float4 vx = x4[i];
      const float4 vm = m4[i];
      sumx += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
      summ += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
    }
    const float tx = block_sum_256(sumx);
    const float tm = block_sum_256(summ);
    const float scx = rsqrtf(tx / static_cast<float>(H) + 1e-6f);
    const float scm = rsqrtf(tm / static_cast<float>(H) + 1e-6f);
    uint2* cx4 = reinterpret_cast<uint2*>(cr);
    uint2* cm4 = reinterpret_cast<uint2*>(cr + H);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const float4 vx = x4[i];
      const float4 vm = m4[i];
      __nv_bfloat162 ox[2], om[2];
      ox[0] = __floats2bfloat162_rn(vx.x * scx, vx.y * scx);
      ox[1] = __floats2bfloat162_rn(vx.z * scx, vx.w * scx);
      om[0] = __floats2bfloat162_rn(vm.x * scm, vm.y * scm);
      om[1] = __floats2bfloat162_rn(vm.z * scm, vm.w * scm);
      cx4[i] = *reinterpret_cast<const uint2*>(ox);
      cm4[i] = *reinterpret_cast<const uint2*>(om);
    }
    return;
  }
  float sumx = 0.0f, summ = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    sumx += xr[i] * xr[i];
    summ += mr[i] * mr[i];
  }
  const float tx = block_sum_256(sumx);
  const float tm = block_sum_256(summ);
  const float scx = rsqrtf(tx / static_cast<float>(H) + 1e-6f);
  const float scm = rsqrtf(tm / static_cast<float>(H) + 1e-6f);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    cr[i] = f_to_bf(xr[i] * scx);
    cr[H + i] = f_to_bf(mr[i] * scm);
  }
}

// Coalesced warp-per-row MessageGate apply (4 warps/block -> 576 blocks for H=2304).
// Each lane loads 2 consecutive BF16s of w_forget[d,:] & w_gain[d,:] -> 128B coalesced!
__global__ void msg_gate_apply_kernel(const float* __restrict__ x,
                                      const float* __restrict__ msg,
                                      const dev_bf16* __restrict__ g_bf16,
                                      const dev_bf16* __restrict__ w_forget,
                                      const dev_bf16* __restrict__ w_gain,
                                      float* __restrict__ out, int H,
                                      int rank) {
  const int mi = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d = blockIdx.x * 4 + warp_id;

  __shared__ float s_g[64];
  const dev_bf16* gr = g_bf16 + static_cast<size_t>(mi) * rank;
  if (threadIdx.x < rank) s_g[threadIdx.x] = bf_to_f(gr[threadIdx.x]);
  __syncthreads();

  if (d >= H) return;
  float af = 0.0f, ag = 0.0f;
  if (rank == 64) {
    const __nv_bfloat162 wf2 =
        reinterpret_cast<const __nv_bfloat162*>(w_forget + static_cast<size_t>(d) * 64)[lane];
    const __nv_bfloat162 wg2 =
        reinterpret_cast<const __nv_bfloat162*>(w_gain + static_cast<size_t>(d) * 64)[lane];
    const float2 ff = __bfloat1622float2(wf2);
    const float2 fg = __bfloat1622float2(wg2);
    const float g0 = s_g[lane * 2];
    const float g1 = s_g[lane * 2 + 1];
    af = g0 * ff.x + g1 * ff.y;
    ag = g0 * fg.x + g1 * fg.y;
  } else {
    const dev_bf16* wf = w_forget + static_cast<size_t>(d) * rank;
    const dev_bf16* wg = w_gain + static_cast<size_t>(d) * rank;
    for (int r = lane; r < rank; r += 32) {
      const float gv = s_g[r];
      af += gv * bf_to_f(wf[r]);
      ag += gv * bf_to_f(wg[r]);
    }
  }
  af = warp_sum(af);
  ag = warp_sum(ag);
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(mi) * H + d;
    out[idx] = (1.0f - tanhf(af)) * x[idx] + tanhf(ag) * msg[idx];
  }
}

// 8-lane LDG.128 (uint4) MessageGate apply for rank == 64, m == 1 (or any m):
// 32 rows/block (256 threads -> 72 blocks = 1 wave on SM90!), 3-shuffle qwarp_sum!
__global__ void msg_gate_apply_r64_kernel(
    const float* __restrict__ x, const float* __restrict__ msg,
    const dev_bf16* __restrict__ g_bf16, const dev_bf16* __restrict__ w_forget,
    const dev_bf16* __restrict__ w_gain, float* __restrict__ out, int H) {
  constexpr int kRank = 64;
  const int mi = blockIdx.y;
  const int qw = threadIdx.x >> 3;     // 0..31
  const int qlane = threadIdx.x & 7;   // 0..7 -> 8 BF16s per lane (128B/row!)
  const int d = blockIdx.x * 32 + qw;

  __shared__ float s_g[kRank];
  if (threadIdx.x < kRank) {
    s_g[threadIdx.x] = bf_to_f(g_bf16[static_cast<size_t>(mi) * kRank + threadIdx.x]);
  }
  __syncthreads();
  if (d >= H) return;

  const uint4 wf4 = __ldcs(
      reinterpret_cast<const uint4*>(w_forget + static_cast<size_t>(d) * kRank) + qlane);
  const uint4 wg4 = __ldcs(
      reinterpret_cast<const uint4*>(w_gain + static_cast<size_t>(d) * kRank) + qlane);
  const __nv_bfloat162* bf_f = reinterpret_cast<const __nv_bfloat162*>(&wf4);
  const __nv_bfloat162* bf_g = reinterpret_cast<const __nv_bfloat162*>(&wg4);
  const float* gp = s_g + (qlane << 3);
  float af = 0.0f, ag = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 ff = __bfloat1622float2(bf_f[j]);
    const float2 fg = __bfloat1622float2(bf_g[j]);
    const float g0 = gp[j * 2];
    const float g1 = gp[j * 2 + 1];
    af = fmaf(g0, ff.x, fmaf(g1, ff.y, af));
    ag = fmaf(g0, fg.x, fmaf(g1, fg.y, ag));
  }
  af = qwarp_sum(af);
  ag = qwarp_sum(ag);
  if (qlane == 0) {
    const size_t idx = static_cast<size_t>(mi) * H + d;
    out[idx] = (1.0f - tanhf(af)) * x[idx] + tanhf(ag) * msg[idx];
  }
}

// Weight-reusing 8-lane LDG.128 batched MessageGate apply for 2 <= m <= 8, rank == 64:
// 32 rows/block (72 blocks = 1 wave!), loads w_forget & w_gain ONCE in uint4 and reuses across m!
__global__ void msg_gate_apply_m8_kernel(
    const float* __restrict__ x, const float* __restrict__ msg,
    const dev_bf16* __restrict__ g_bf16, const dev_bf16* __restrict__ w_forget,
    const dev_bf16* __restrict__ w_gain, float* __restrict__ out, int m, int H) {
  constexpr int kRank = 64;
  const int qw = threadIdx.x >> 3;     // 0..31
  const int qlane = threadIdx.x & 7;   // 0..7
  const int d = blockIdx.x * 32 + qw;

  __shared__ float s_g[8][kRank];
  const int total_g = m * kRank;
  for (int i = threadIdx.x; i < total_g; i += 256) {
    s_g[i >> 6][i & 63] = bf_to_f(g_bf16[i]);
  }
  __syncthreads();
  if (d >= H) return;

  const uint4 wf4 = __ldcs(
      reinterpret_cast<const uint4*>(w_forget + static_cast<size_t>(d) * kRank) + qlane);
  const uint4 wg4 = __ldcs(
      reinterpret_cast<const uint4*>(w_gain + static_cast<size_t>(d) * kRank) + qlane);
  const __nv_bfloat162* bf_f = reinterpret_cast<const __nv_bfloat162*>(&wf4);
  const __nv_bfloat162* bf_g = reinterpret_cast<const __nv_bfloat162*>(&wg4);
  const float2 ff0 = __bfloat1622float2(bf_f[0]);
  const float2 ff1 = __bfloat1622float2(bf_f[1]);
  const float2 ff2 = __bfloat1622float2(bf_f[2]);
  const float2 ff3 = __bfloat1622float2(bf_f[3]);
  const float2 fg0 = __bfloat1622float2(bf_g[0]);
  const float2 fg1 = __bfloat1622float2(bf_g[1]);
  const float2 fg2 = __bfloat1622float2(bf_g[2]);
  const float2 fg3 = __bfloat1622float2(bf_g[3]);

  const int g_off = qlane << 3;
  for (int mi = 0; mi < m; ++mi) {
    const float* gp = s_g[mi] + g_off;
    float af = fmaf(gp[0], ff0.x, gp[1] * ff0.y);
    af = fmaf(gp[2], ff1.x, fmaf(gp[3], ff1.y, af));
    af = fmaf(gp[4], ff2.x, fmaf(gp[5], ff2.y, af));
    af = fmaf(gp[6], ff3.x, fmaf(gp[7], ff3.y, af));
    float ag = fmaf(gp[0], fg0.x, gp[1] * fg0.y);
    ag = fmaf(gp[2], fg1.x, fmaf(gp[3], fg1.y, ag));
    ag = fmaf(gp[4], fg2.x, fmaf(gp[5], fg2.y, ag));
    ag = fmaf(gp[6], fg3.x, fmaf(gp[7], fg3.y, ag));
    af = qwarp_sum(af);
    ag = qwarp_sum(ag);
    if (qlane == 0) {
      const size_t idx = static_cast<size_t>(mi) * H + d;
      out[idx] = (1.0f - tanhf(af)) * x[idx] + tanhf(ag) * msg[idx];
    }
  }
}

// ---- L2 Clip & Log Scale --------------------------------------------------

__global__ void scaled_l2_clip_kernel(const dev_bf16* __restrict__ x,
                                      const dev_bf16* __restrict__ scale,
                                      dev_bf16* __restrict__ out, int d,
                                      float thr) {
  const int heads = gridDim.y;
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  __shared__ float shared[128];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf_to_f(x[base + i]) * bf_to_f(scale[h * d + i]);
    sum += z * z;
  }
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float norm = sqrtf(shared[0]);
  const float mul = fminf(1.0f, thr / (norm + 1e-6f));
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf_to_f(x[base + i]) * bf_to_f(scale[h * d + i]);
    out[base + i] = f_to_bf(z * mul);
  }
}

__global__ void l2_clip_kernel(const dev_bf16* __restrict__ x,
                               dev_bf16* __restrict__ out, int heads, int d,
                               float thr) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  __shared__ float shared[128];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float z = bf_to_f(x[base + i]);
    sum += z * z;
  }
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float norm = sqrtf(shared[0]);
  const float mul = fminf(1.0f, thr / (norm + 1e-6f));
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f_to_bf(bf_to_f(x[base + i]) * mul);
}

__global__ void log_scale_kernel(const dev_bf16* __restrict__ x,
                                 dev_bf16* __restrict__ out,
                                 const int* __restrict__ positions, int heads,
                                 int d, float alpha, int floor) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const float ratio =
      fmaxf(static_cast<float>(positions[mi] + 1) / static_cast<float>(floor),
            1.0f);
  const float tau = 1.0f + alpha * logf(ratio);
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f_to_bf(bf_to_f(x[base + i]) * tau);
}

__global__ void log_scale_devpos_kernel(const dev_bf16* __restrict__ x,
                                        dev_bf16* __restrict__ out,
                                        const int* __restrict__ d_pos,
                                        int heads, int d, float alpha,
                                        int floor) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const float ratio =
      fmaxf(static_cast<float>((*d_pos) + mi + 1) / static_cast<float>(floor),
            1.0f);
  const float tau = 1.0f + alpha * logf(ratio);
  const size_t base = (static_cast<size_t>(mi) * heads + h) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[base + i] = f_to_bf(bf_to_f(x[base + i]) * tau);
}

// ---- Short Convolutions (k=4, Static & Dynamic) ---------------------------

// One thread per channel c in 0..C-1; iterates over t in 0..m-1 cleanly and
// updates conv_state[c, 0..3] in place.
__global__ void static_sconv4_kernel(const dev_bf16* __restrict__ x,
                                     const dev_bf16* __restrict__ weight,
                                     float* __restrict__ conv_state,
                                     dev_bf16* __restrict__ out, int m, int C,
                                     float* __restrict__ state_snaps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const float w0 = bf_to_f(weight[c * 4 + 0]);
  const float w1 = bf_to_f(weight[c * 4 + 1]);
  const float w2 = bf_to_f(weight[c * 4 + 2]);
  const float w3 = bf_to_f(weight[c * 4 + 3]);
  float s0 = conv_state[c * 4 + 0];
  float s1 = conv_state[c * 4 + 1];
  float s2 = conv_state[c * 4 + 2];
  float s3 = conv_state[c * 4 + 3];
  const float inv_sqrt5 = rsqrtf(5.0f);
  for (int t = 0; t < m; ++t) {
    const float cur = bf_to_f(x[static_cast<size_t>(t) * C + c]);
    // Window of 4 ending at cur: [s1, s2, s3, cur]
    const float conv = w0 * s1 + w1 * s2 + w2 * s3 + w3 * cur;
    out[static_cast<size_t>(t) * C + c] = f_to_bf((conv + cur) * inv_sqrt5);
    s0 = s1;
    s1 = s2;
    s2 = s3;
    s3 = cur;
    if (state_snaps != nullptr) {
      float* sp = state_snaps + (static_cast<size_t>(t) * C + c) * 4;
      sp[0] = s0;
      sp[1] = s1;
      sp[2] = s2;
      sp[3] = s3;
    }
  }
  conv_state[c * 4 + 0] = s0;
  conv_state[c * 4 + 1] = s1;
  conv_state[c * 4 + 2] = s2;
  conv_state[c * 4 + 3] = s3;
}

__global__ void dynamic_sconv4_kernel(const dev_bf16* __restrict__ x,
                                      const dev_bf16* __restrict__ dyn_w,
                                      const dev_bf16* __restrict__ static_w,
                                      float* __restrict__ conv_state,
                                      dev_bf16* __restrict__ out, int m,
                                      int heads, int head_dim,
                                      float* __restrict__ state_snaps) {
  const int C = heads * head_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int h = c / head_dim;
  // static_w layout [4, C]: lag=0 is current token.
  const float sw0 = bf_to_f(static_w[0 * C + c]);
  const float sw1 = bf_to_f(static_w[1 * C + c]);
  const float sw2 = bf_to_f(static_w[2 * C + c]);
  const float sw3 = bf_to_f(static_w[3 * C + c]);
  float s0 = conv_state[c * 4 + 0];
  float s1 = conv_state[c * 4 + 1];
  float s2 = conv_state[c * 4 + 2];
  float s3 = conv_state[c * 4 + 3];
  const float inv3 = 1.0f / 3.0f;  // 1 / sqrt(2*4 + 1)
  for (int t = 0; t < m; ++t) {
    const float cur = bf_to_f(x[static_cast<size_t>(t) * C + c]);
    const int dbase = (t * heads + h) * 4;
    const float w0 = sw0 + bf_to_f(dyn_w[dbase + 0]);  // lag 0 = cur
    const float w1 = sw1 + bf_to_f(dyn_w[dbase + 1]);  // lag 1 = s3
    const float w2 = sw2 + bf_to_f(dyn_w[dbase + 2]);  // lag 2 = s2
    const float w3 = sw3 + bf_to_f(dyn_w[dbase + 3]);  // lag 3 = s1
    const float conv = w0 * cur + w1 * s3 + w2 * s2 + w3 * s1;
    out[static_cast<size_t>(t) * C + c] = f_to_bf((conv + cur) * inv3);
    s0 = s1;
    s1 = s2;
    s2 = s3;
    s3 = cur;
    if (state_snaps != nullptr) {
      float* sp = state_snaps + (static_cast<size_t>(t) * C + c) * 4;
      sp[0] = s0;
      sp[1] = s1;
      sp[2] = s2;
      sp[3] = s3;
    }
  }
  conv_state[c * 4 + 0] = s0;
  conv_state[c * 4 + 1] = s1;
  conv_state[c * 4 + 2] = s2;
  conv_state[c * 4 + 3] = s3;
}

// Wave 171: Token-parallel 4-tap depthwise conv for prefill (m >= 32,
// state_snaps == nullptr). Eliminates 9-CTA serial loop over m tokens!
__global__ void static_sconv4_prefill_kernel(const dev_bf16* __restrict__ x,
                                             const dev_bf16* __restrict__ weight,
                                             const float* __restrict__ conv_state,
                                             dev_bf16* __restrict__ out, int m,
                                             int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= m) return;
  const float w0 = bf_to_f(__ldg(weight + c * 4 + 0));
  const float w1 = bf_to_f(__ldg(weight + c * 4 + 1));
  const float w2 = bf_to_f(__ldg(weight + c * 4 + 2));
  const float w3 = bf_to_f(__ldg(weight + c * 4 + 3));
  const float x3 =
      (t >= 3) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 3) * C + c))
               : conv_state[c * 4 + (1 + t)];
  const float x2 =
      (t >= 2) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 2) * C + c))
               : conv_state[c * 4 + (2 + t)];
  const float x1 =
      (t >= 1) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 1) * C + c))
               : conv_state[c * 4 + 3];
  const float cur = bf_to_f(__ldg(x + static_cast<size_t>(t) * C + c));
  const float conv = w0 * x3 + w1 * x2 + w2 * x1 + w3 * cur;
  out[static_cast<size_t>(t) * C + c] = f_to_bf((conv + cur) * rsqrtf(5.0f));
}

__global__ void dynamic_sconv4_prefill_kernel(
    const dev_bf16* __restrict__ x, const dev_bf16* __restrict__ dyn_w,
    const dev_bf16* __restrict__ static_w, const float* __restrict__ conv_state,
    dev_bf16* __restrict__ out, int m, int heads, int head_dim) {
  const int C = heads * head_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= m) return;
  const int h = c / head_dim;
  const int dbase = (t * heads + h) * 4;
  const float w0 = bf_to_f(__ldg(static_w + 0 * C + c)) + bf_to_f(__ldg(dyn_w + dbase + 0));
  const float w1 = bf_to_f(__ldg(static_w + 1 * C + c)) + bf_to_f(__ldg(dyn_w + dbase + 1));
  const float w2 = bf_to_f(__ldg(static_w + 2 * C + c)) + bf_to_f(__ldg(dyn_w + dbase + 2));
  const float w3 = bf_to_f(__ldg(static_w + 3 * C + c)) + bf_to_f(__ldg(dyn_w + dbase + 3));
  const float x3 =
      (t >= 3) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 3) * C + c))
               : conv_state[c * 4 + (1 + t)];
  const float x2 =
      (t >= 2) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 2) * C + c))
               : conv_state[c * 4 + (2 + t)];
  const float x1 =
      (t >= 1) ? bf_to_f(__ldg(x + static_cast<size_t>(t - 1) * C + c))
               : conv_state[c * 4 + 3];
  const float cur = bf_to_f(__ldg(x + static_cast<size_t>(t) * C + c));
  const float conv = w0 * cur + w1 * x1 + w2 * x2 + w3 * x3;
  out[static_cast<size_t>(t) * C + c] = f_to_bf((conv + cur) * (1.0f / 3.0f));
}

__global__ void sconv4_update_state_kernel(const dev_bf16* __restrict__ x,
                                           float* __restrict__ conv_state,
                                           int m, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  conv_state[c * 4 + 0] = bf_to_f(__ldg(x + static_cast<size_t>(m - 4) * C + c));
  conv_state[c * 4 + 1] = bf_to_f(__ldg(x + static_cast<size_t>(m - 3) * C + c));
  conv_state[c * 4 + 2] = bf_to_f(__ldg(x + static_cast<size_t>(m - 2) * C + c));
  conv_state[c * 4 + 3] = bf_to_f(__ldg(x + static_cast<size_t>(m - 1) * C + c));
}

// ---- KV Write & Self-Attention --------------------------------------------

__global__ void kv_write_kernel(const dev_bf16* __restrict__ k,
                                const dev_bf16* __restrict__ v,
                                dev_bf16* __restrict__ k_pool,
                                dev_bf16* __restrict__ v_pool,
                                const int32_t* __restrict__ block_table,
                                int start_pos, int m_skip, int m_write,
                                int width, int kv_ring_mask) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = m_write * width;
  if (idx >= total) return;
  const int mi = m_skip + (idx / width);
  const int off = idx % width;
  const size_t ppos = paged_kv_pos(start_pos + mi, kv_ring_mask, block_table);
  const size_t src = static_cast<size_t>(mi) * width + off;
  const size_t dst = ppos * width + off;
  k_pool[dst] = k[src];
  v_pool[dst] = v[src];
}

__global__ void kv_write_devpos_kernel(const dev_bf16* __restrict__ k,
                                       const dev_bf16* __restrict__ v,
                                       dev_bf16* __restrict__ k_pool,
                                       dev_bf16* __restrict__ v_pool,
                                       const int* __restrict__ d_pos,
                                       const int32_t* __restrict__ block_table,
                                       int width, int kv_ring_mask,
                                       dev_bf16* __restrict__ k_backup,
                                       dev_bf16* __restrict__ v_backup) {
  const int mi = blockIdx.y;
  const int off = blockIdx.x * blockDim.x + threadIdx.x;
  if (off >= width) return;
  const size_t ppos = paged_kv_pos((*d_pos) + mi, kv_ring_mask, block_table);
  const size_t src = static_cast<size_t>(mi) * width + off;
  const size_t dst = ppos * width + off;
  if (k_backup != nullptr) {
    k_backup[src] = k_pool[dst];
    v_backup[src] = v_pool[dst];
  }
  k_pool[dst] = k[src];
  v_pool[dst] = v[src];
}

__global__ void kv_write_ring_single_kernel(const dev_bf16* __restrict__ src,
                                            dev_bf16* __restrict__ cache,
                                            int start_pos, int m_skip,
                                            int m_write, int width,
                                            int kv_ring_mask) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = m_write * width;
  if (idx >= total) return;
  const int mi = m_skip + (idx / width);
  const int off = idx % width;
  const int pos = start_pos + mi;
  const int phys_pos = (kv_ring_mask > 0) ? (pos & kv_ring_mask) : pos;
  cache[static_cast<size_t>(phys_pos) * width + off] =
      src[static_cast<size_t>(mi) * width + off];
}

// Per-head FP8 E4M3 Paged KV write (1 block of 128 threads per (token, kv_head)).
__global__ void kv_write_fp8_kernel(const dev_bf16* __restrict__ k,
                                    const dev_bf16* __restrict__ v,
                                    uint8_t* __restrict__ k_pool_fp8,
                                    float* __restrict__ k_scale_pool,
                                    uint8_t* __restrict__ v_pool_fp8,
                                    float* __restrict__ v_scale_pool,
                                    const int32_t* __restrict__ block_table,
                                    int start_pos, int m_skip, int kv_heads,
                                    int head_dim, int kv_ring_mask) {
  const int h = blockIdx.x;
  const int mi = m_skip + blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int width = kv_heads * head_dim;
  const int c = h * head_dim + tid;
  const size_t src = static_cast<size_t>(mi) * width + c;
  const size_t ppos = paged_kv_pos(start_pos + mi, kv_ring_mask, block_table);
  const size_t dst = ppos * width + c;
  const size_t sc_idx = ppos * kv_heads + h;

  __shared__ float sw[4];
  const float kv = bf_to_f(k[src]);
  float km = warp_max(fabsf(kv));
  if (lane == 0) sw[wid] = km;
  __syncthreads();
  const float k_amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  const float ks = fmaxf(k_amax, 1e-12f) / 448.0f;
  if (tid == 0) k_scale_pool[sc_idx] = ks;
  k_pool_fp8[dst] = static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(kv / ks, __NV_SATFINITE, __NV_E4M3));

  __syncthreads();
  const float vv = bf_to_f(v[src]);
  float vm = warp_max(fabsf(vv));
  if (lane == 0) sw[wid] = vm;
  __syncthreads();
  const float v_amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  const float vs = fmaxf(v_amax, 1e-12f) / 448.0f;
  if (tid == 0) v_scale_pool[sc_idx] = vs;
  v_pool_fp8[dst] = static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(vv / vs, __NV_SATFINITE, __NV_E4M3));
}

__global__ void kv_write_devpos_fp8_kernel(
    const dev_bf16* __restrict__ k, const dev_bf16* __restrict__ v,
    uint8_t* __restrict__ k_pool_fp8, float* __restrict__ k_scale_pool,
    uint8_t* __restrict__ v_pool_fp8, float* __restrict__ v_scale_pool,
    const int* __restrict__ d_pos, const int32_t* __restrict__ block_table,
    int kv_heads, int head_dim, int kv_ring_mask,
    uint8_t* __restrict__ k_backup_fp8, float* __restrict__ k_scale_backup,
    uint8_t* __restrict__ v_backup_fp8, float* __restrict__ v_scale_backup) {
  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int width = kv_heads * head_dim;
  const int c = h * head_dim + tid;
  const size_t src = static_cast<size_t>(mi) * width + c;
  const size_t ppos = paged_kv_pos((*d_pos) + mi, kv_ring_mask, block_table);
  const size_t dst = ppos * width + c;
  const size_t sc_idx = ppos * kv_heads + h;

  if (k_backup_fp8 != nullptr) {
    k_backup_fp8[src] = k_pool_fp8[dst];
    v_backup_fp8[src] = v_pool_fp8[dst];
    if (tid == 0) {
      const size_t b_sc_idx = static_cast<size_t>(mi) * kv_heads + h;
      k_scale_backup[b_sc_idx] = k_scale_pool[sc_idx];
      v_scale_backup[b_sc_idx] = v_scale_pool[sc_idx];
    }
  }

  __shared__ float sw[4];
  const float kv = bf_to_f(k[src]);
  float km = warp_max(fabsf(kv));
  if (lane == 0) sw[wid] = km;
  __syncthreads();
  const float k_amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  const float ks = fmaxf(k_amax, 1e-12f) / 448.0f;
  if (tid == 0) k_scale_pool[sc_idx] = ks;
  k_pool_fp8[dst] = static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(kv / ks, __NV_SATFINITE, __NV_E4M3));

  __syncthreads();
  const float vv = bf_to_f(v[src]);
  float vm = warp_max(fabsf(vv));
  if (lane == 0) sw[wid] = vm;
  __syncthreads();
  const float v_amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  const float vs = fmaxf(v_amax, 1e-12f) / 448.0f;
  if (tid == 0) v_scale_pool[sc_idx] = vs;
  v_pool_fp8[dst] = static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(vv / vs, __NV_SATFINITE, __NV_E4M3));
}

__global__ void restore_swa_kv_backup_kernel(
    dev_bf16* __restrict__ k_pool, dev_bf16* __restrict__ v_pool,
    const dev_bf16* __restrict__ k_backup,
    const dev_bf16* __restrict__ v_backup,
    const int32_t* __restrict__ d_block_table, int block_table_stride,
    const int* __restrict__ d_swa_slots, int anchor_pos, int commit_len,
    int block_size, int kv_width, int kv_ring_mask,
    const int* __restrict__ d_anchor_pos,
    const int* __restrict__ d_commit_len) {
  if (d_commit_len != nullptr) {
    commit_len = *d_commit_len;
    if (commit_len >= block_size) return;
    if (d_anchor_pos != nullptr) anchor_pos = *d_anchor_pos;
  }
  const int swa_idx = blockIdx.y;
  const int off = blockIdx.x * blockDim.x + threadIdx.x;
  if (off >= kv_width) return;
  const int slot = d_swa_slots[swa_idx];
  const int32_t* bt =
      d_block_table + static_cast<size_t>(slot) * block_table_stride;
  const size_t b_slot = static_cast<size_t>(swa_idx) * block_size * kv_width;
  for (int mi = commit_len; mi < block_size; ++mi) {
    const size_t ppos = paged_kv_pos(anchor_pos + mi, kv_ring_mask, bt);
    const size_t dst = ppos * kv_width + off;
    const size_t src = b_slot + static_cast<size_t>(mi) * kv_width + off;
    k_pool[dst] = k_backup[src];
    v_pool[dst] = v_backup[src];
  }
}

__global__ void restore_swa_kv_backup_fp8_kernel(
    uint8_t* __restrict__ k_pool_fp8, float* __restrict__ k_scale_pool,
    uint8_t* __restrict__ v_pool_fp8, float* __restrict__ v_scale_pool,
    const uint8_t* __restrict__ k_backup_fp8,
    const float* __restrict__ k_scale_backup,
    const uint8_t* __restrict__ v_backup_fp8,
    const float* __restrict__ v_scale_backup,
    const int32_t* __restrict__ d_block_table, int block_table_stride,
    const int* __restrict__ d_swa_slots, int anchor_pos, int commit_len,
    int block_size, int kv_heads, int head_dim, int kv_ring_mask,
    const int* __restrict__ d_anchor_pos,
    const int* __restrict__ d_commit_len) {
  if (d_commit_len != nullptr) {
    commit_len = *d_commit_len;
    if (commit_len >= block_size) return;
    if (d_anchor_pos != nullptr) anchor_pos = *d_anchor_pos;
  }
  const int swa_idx = blockIdx.y;
  const int kv_width = kv_heads * head_dim;
  const int off = blockIdx.x * blockDim.x + threadIdx.x;
  if (off >= kv_width) return;
  const int slot = d_swa_slots[swa_idx];
  const int32_t* bt =
      d_block_table + static_cast<size_t>(slot) * block_table_stride;
  const size_t b_slot = static_cast<size_t>(swa_idx) * block_size * kv_width;
  const size_t b_sc_slot =
      static_cast<size_t>(swa_idx) * block_size * kv_heads;
  for (int mi = commit_len; mi < block_size; ++mi) {
    const size_t ppos = paged_kv_pos(anchor_pos + mi, kv_ring_mask, bt);
    const size_t dst = ppos * kv_width + off;
    const size_t src = b_slot + static_cast<size_t>(mi) * kv_width + off;
    k_pool_fp8[dst] = k_backup_fp8[src];
    v_pool_fp8[dst] = v_backup_fp8[src];
    if (off < kv_heads) {
      const size_t sc_dst = ppos * kv_heads + off;
      const size_t sc_src = b_sc_slot + static_cast<size_t>(mi) * kv_heads + off;
      k_scale_pool[sc_dst] = k_scale_backup[sc_src];
      v_scale_pool[sc_dst] = v_scale_backup[sc_src];
    }
  }
}

// Adaptive 4/8-warp vectorized GQA attention with coalesced rel_proj_t [1024, 16],
// SWA circular ring indexing (kv_ring_mask), optional k_new/v_new for wrapping
// prefill / MTP verify, and optional fused sigmoid output gate epilogue!
__global__ void attention_kernel(const dev_bf16* __restrict__ q,
                                 const dev_bf16* __restrict__ k_pool,
                                 const dev_bf16* __restrict__ v_pool,
                                 const int32_t* __restrict__ block_table,
                                 const dev_bf16* __restrict__ rel_s,
                                 const dev_bf16* __restrict__ rel_proj_t,
                                 const dev_bf16* __restrict__ sinks,
                                 dev_bf16* __restrict__ out, int start_pos,
                                 const int* __restrict__ d_pos,
                                 bool is_sliding, int swa_window,
                                 int rel_extent,
                                 const dev_bf16* __restrict__ gate_raw,
                                 int kv_ring_mask,
                                 const dev_bf16* __restrict__ k_new,
                                 const dev_bf16* __restrict__ v_new,
                                 int q_heads, int kv_heads) {
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;
  constexpr int kMaxWarps = 8;
  const int kQHeads = q_heads;
  const int kKVHeads = kv_heads;

  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_pos = (d_pos != nullptr) ? (*d_pos) : start_pos;
  const int q_pos = base_pos + mi;
  const int kv_start =
      is_sliding ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;  // inclusive
  const int active_warps = ((kv_end - kv_start + 1) > 32) ? 8 : 4;

  // Load 4 consecutive Q dims per lane into registers (zero SMEM needed for Q!).
  const dev_bf16* q_ptr =
      q + (static_cast<size_t>(mi) * kQHeads + h) * kHeadDim;
  const uint2 qv = reinterpret_cast<const uint2*>(q_ptr)[lane];
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 q01 = __bfloat1622float2(qb[0]);
  const float2 q23 = __bfloat1622float2(qb[1]);

  __shared__ float s_rel[kRelDim];
  if (threadIdx.x < kRelDim) {
    s_rel[threadIdx.x] =
        bf_to_f(rel_s[(static_cast<size_t>(mi) * kQHeads + h) * kRelDim +
                      threadIdx.x]);
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  if (warp_id < active_warps) {
    for (int kp = kv_start + warp_id; kp <= kv_end; kp += active_warps) {
      const dev_bf16* k_src;
      const dev_bf16* v_src;
      if (k_new != nullptr && kp >= base_pos) {
        const size_t nb =
            (static_cast<size_t>(kp - base_pos) * kKVHeads + kv_h) * kHeadDim;
        k_src = k_new + nb;
        v_src = v_new + nb;
      } else {
        const size_t ppos = paged_kv_pos(kp, kv_ring_mask, block_table);
        const size_t kv_base = (ppos * kKVHeads + kv_h) * kHeadDim;
        k_src = k_pool + kv_base;
        v_src = v_pool + kv_base;
      }
      const uint2 kv = reinterpret_cast<const uint2*>(k_src)[lane];
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const float2 k01 = __bfloat1622float2(kb[0]);
      const float2 k23 = __bfloat1622float2(kb[1]);
      float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
      dot = warp_sum(dot);

      // Coalesced relative bias from pre-transposed rel_proj_t [1024, 16] (32B = 1 sector!)
      float rbias = 0.0f;
      const int dist = q_pos - kp;
      if (dist >= 0 && dist < rel_extent) {
        float rd = (lane < kRelDim)
                       ? (s_rel[lane] * bf_to_f(rel_proj_t[dist * kRelDim + lane]))
                       : 0.0f;
        rd = warp_sum(rd);
        rbias = bf_to_f(f_to_bf(rd));
      }
      const float qk_bf = bf_to_f(f_to_bf(bf_to_f(f_to_bf(dot)) * scale));
      const float sc_bf = bf_to_f(f_to_bf(qk_bf + rbias));
      const float score = __shfl_sync(0xFFFFFFFFu, sc_bf, 0);

      const float new_m = fmaxf(m_w, score);
      const float exp_old = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
      const float exp_cur = expf(score - new_m);
      l_w = l_w * exp_old + exp_cur;
      m_w = new_m;

      const uint2 vv = reinterpret_cast<const uint2*>(v_src)[lane];
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
      const float2 v01 = __bfloat1622float2(vb[0]);
      const float2 v23 = __bfloat1622float2(vb[1]);
      a0 = a0 * exp_old + exp_cur * v01.x;
      a1 = a1 * exp_old + exp_cur * v01.y;
      a2 = a2 * exp_old + exp_cur * v23.x;
      a3 = a3 * exp_old + exp_cur * v23.y;
    }
  }

  // Merge active_warps + per-head attention sink.
  __shared__ float s_m[kMaxWarps];
  __shared__ float s_l[kMaxWarps];
  __shared__ float s_acc[kMaxWarps][kHeadDim];
  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  reinterpret_cast<float4*>(s_acc[warp_id])[lane] =
      make_float4(a0, a1, a2, a3);
  __syncthreads();

  if (threadIdx.x < kHeadDim) {
    const float sink_logit =
        bf_to_f(sinks[static_cast<size_t>(mi) * kQHeads + h]);
    float g_m = sink_logit;
    for (int w = 0; w < active_warps; ++w) g_m = fmaxf(g_m, s_m[w]);

    float g_l = expf(sink_logit - g_m);
    float w_scale[kMaxWarps];
    for (int w = 0; w < active_warps; ++w) {
      w_scale[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - g_m);
      g_l += s_l[w] * w_scale[w];
    }
    const float inv_l = 1.0f / g_l;

    const int d = threadIdx.x;
    float val = 0.0f;
    for (int w = 0; w < active_warps; ++w) val += s_acc[w][d] * w_scale[w];
    const size_t oidx = (static_cast<size_t>(mi) * kQHeads + h) * kHeadDim + d;
    if (gate_raw != nullptr) {
      const float a_bf = bf_to_f(f_to_bf(val * inv_l));
      const float g = bf_to_f(gate_raw[oidx]);
      out[oidx] = f_to_bf(a_bf / (1.0f + expf(-g)));
    } else {
      out[oidx] = f_to_bf(val * inv_l);
    }
  }
}

// ============================================================================
// Wave 171: Hopper SM90 BF16 TensorCore FlashAttention-2 Prefill Kernel
// (Br=64 queries = 4 warps x 16, Bc=64 KV keys/values, D=128, R=16 rel bias).
// 64x less K/V HBM3 traffic vs scalar attention_kernel, exact Inkling-2
// relative bias (rel_s @ rel_proj_t[dist]), SWA window, attention sink, and
// fused sigmoid output gate!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float dot_rel16_bf16(
    const float* __restrict__ rel_row, const dev_bf16* __restrict__ proj_row) {
  const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(proj_row));
  const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(proj_row + 8));
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(p0[j]);
    acc = fmaf(rel_row[2 * j], f.x, fmaf(rel_row[2 * j + 1], f.y, acc));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(p1[j]);
    acc = fmaf(rel_row[8 + 2 * j], f.x, fmaf(rel_row[8 + 2 * j + 1], f.y, acc));
  }
  return bf_to_f(f_to_bf(acc));
}

__global__ void __launch_bounds__(128, 4) attention_prefill_tc_kernel(
    const dev_bf16* __restrict__ q, const dev_bf16* __restrict__ k_pool,
    const dev_bf16* __restrict__ v_pool, const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s, const dev_bf16* __restrict__ rel_proj_t,
    const dev_bf16* __restrict__ sinks, dev_bf16* __restrict__ out, int m,
    int start_pos, bool is_sliding, int swa_window, int rel_extent,
    const dev_bf16* __restrict__ gate_raw, int kv_ring_mask,
    const dev_bf16* __restrict__ k_new, const dev_bf16* __restrict__ v_new,
    int q_heads, int kv_heads, int num_splits, float* __restrict__ split_acc,
    float* __restrict__ split_ml) {
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kD = 128;
  constexpr int kStride = 136;  // +8 BF16 padding eliminates SMEM bank conflicts
  constexpr int kRelDim = 16;

  const int h = blockIdx.x;
  const int q_blk = blockIdx.y;
  const int q_blk_start = q_blk * kBr;
  if (q_blk_start >= m) return;

  const int kv_h = h / 3;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;    // 0..31
  const int g = lane >> 2;      // 0..7
  const int c = lane & 3;       // 0..3

  const int q_warp_start = q_blk_start + warp * 16;
  const int mi_lo = q_warp_start + g;
  const int mi_hi = q_warp_start + g + 8;
  const bool valid_lo = (mi_lo < m);
  const bool valid_hi = (mi_hi < m);
  const int q_pos_lo = start_pos + mi_lo;
  const int q_pos_hi = start_pos + mi_hi;

  // Load this warp's Q[16, 128] once into registers (8 k=16 chunks x 4 uint32).
  uint32_t q_reg[8][4];
  const dev_bf16* q_ptr_lo =
      valid_lo ? (q + (static_cast<size_t>(mi_lo) * q_heads + h) * kD) : nullptr;
  const dev_bf16* q_ptr_hi =
      valid_hi ? (q + (static_cast<size_t>(mi_hi) * q_heads + h) * kD) : nullptr;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const int k0 = kc * 16;
    q_reg[kc][0] = valid_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_lo + k0 + 2 * c)) : 0u;
    q_reg[kc][1] = valid_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_hi + k0 + 2 * c)) : 0u;
    q_reg[kc][2] = valid_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_lo + k0 + 8 + 2 * c)) : 0u;
    q_reg[kc][3] = valid_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_hi + k0 + 8 + 2 * c)) : 0u;
  }

  // Stage all 64 queries' rel_s[64, 16] into tiny 4 KiB SMEM.
  __shared__ float s_rel[kBr][kRelDim];
  for (int idx = tid; idx < kBr * kRelDim; idx += 128) {
    const int qr = idx >> 4;
    const int rd = idx & 15;
    const int mi = q_blk_start + qr;
    s_rel[qr][rd] =
        (mi < m)
            ? bf_to_f(__ldg(rel_s + (static_cast<size_t>(mi) * q_heads + h) * kRelDim + rd))
            : 0.0f;
  }

  // SMEM for K[64][136] + V[64][136] = 34,816 B (fits 6 blocks/SM on SM90!).
  __shared__ dev_bf16 s_K[kBc][kStride];
  __shared__ dev_bf16 s_V[kBc][kStride];

  const int blk_q_pos_min = start_pos + q_blk_start;
  const int blk_q_pos_max = start_pos + min(m - 1, q_blk_start + kBr - 1);
  const int kv_global_start =
      is_sliding ? max(0, blk_q_pos_min - swa_window + 1) : 0;
  const int kv_global_end = blk_q_pos_max;  // inclusive

  const int kv_start_lo = is_sliding ? max(0, q_pos_lo - swa_window + 1) : 0;
  const int kv_start_hi = is_sliding ? max(0, q_pos_hi - swa_window + 1) : 0;
  const float scale = rsqrtf(static_cast<float>(kD));

  float m_lo = -FLT_MAX, m_hi = -FLT_MAX;
  float l_lo = 0.0f, l_hi = 0.0f;
  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }

  // Partition KV tiles cleanly across `num_splits` (blockIdx.z) for Split-KV
  // FlashAttention-2 SM90 saturation when m <= 128 and kv_len >= 1024.
  const int sp = blockIdx.z;
  const int total_kv = max(0, kv_global_end - kv_global_start + 1);
  const int total_tiles = (total_kv + kBc - 1) / kBc;
  const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int tile_beg = sp * tiles_per_split;
  const int tile_end = min(total_tiles, tile_beg + tiles_per_split);

  for (int tile_idx = tile_beg; tile_idx < tile_end; ++tile_idx) {
    const int kb = kv_global_start + tile_idx * kBc;
    const int tile_len = min(kBc, kv_global_end - kb + 1);

    // Cooperative 128-thread uint4 load of K[tile_len, 128] & V[tile_len, 128].
    // Each row = 16 uint4s -> 64*16 = 1024 uint4s / 128 threads = 8 loads/thread.
    for (int i = tid; i < kBc * 16; i += 128) {
      const int kr = i >> 4;
      const int v4 = i & 15;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (kr < tile_len) {
        const int kp = kb + kr;
        const dev_bf16* k_src;
        const dev_bf16* v_src;
        if (k_new != nullptr && kp >= start_pos) {
          const size_t nb =
              (static_cast<size_t>(kp - start_pos) * kv_heads + kv_h) * kD;
          k_src = k_new + nb;
          v_src = v_new + nb;
        } else {
          const size_t ppos = paged_kv_pos(kp, kv_ring_mask, block_table);
          const size_t kv_base = (ppos * kv_heads + kv_h) * kD;
          k_src = k_pool + kv_base;
          v_src = v_pool + kv_base;
        }
        kv4 = __ldg(reinterpret_cast<const uint4*>(k_src) + v4);
        vv4 = __ldg(reinterpret_cast<const uint4*>(v_src) + v4);
      }
      reinterpret_cast<uint4*>(&s_K[kr][0])[v4] = kv4;
      reinterpret_cast<uint4*>(&s_V[kr][0])[v4] = vv4;
    }
    __syncthreads();

    // Skip entire tile for warps whose queries are all strictly before kb.
    if (q_warp_start < m && (start_pos + min(m - 1, q_warp_start + 15)) >= kb) {
      // 1. S[16, 64] = Q[16, 128] @ K[64, 128]^T via m16n8k16 BF16 TensorCore.
      float s_tile[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s_tile[nt][0] = 0.0f;
        s_tile[nt][1] = 0.0f;
        s_tile[nt][2] = 0.0f;
        s_tile[nt][3] = 0.0f;
        const int kr = nt * 8 + g;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
          const int k0 = kc * 16;
          const uint32_t kb0 =
              *reinterpret_cast<const uint32_t*>(&s_K[kr][k0 + 2 * c]);
          const uint32_t kb1 =
              *reinterpret_cast<const uint32_t*>(&s_K[kr][k0 + 8 + 2 * c]);
          mma_m16n8k16_bf16(s_tile[nt], q_reg[kc], kb0, kb1);
        }
      }

      // 2. Scale + relative bias + causal/SWA mask + row-wise tile max.
      const int qr_lo = warp * 16 + g;
      const int qr_hi = qr_lo + 8;
      const bool warp_needs_rel =
          (rel_extent > 0) &&
          ((start_pos + q_warp_start) - (kb + tile_len - 1) < rel_extent);

      float mt_lo = -FLT_MAX;
      float mt_hi = -FLT_MAX;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int kp0 = kb + nt * 8 + 2 * c;
        const int kp1 = kp0 + 1;

        auto score_entry = [&](float dot, int q_pos, int kv_s, int kp,
                               int qr, bool q_valid) -> float {
          if (!q_valid || kp >= kb + tile_len || kp > q_pos || kp < kv_s) {
            return -FLT_MAX;
          }
          float rbias = 0.0f;
          if (warp_needs_rel) {
            const int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) {
              rbias = dot_rel16_bf16(s_rel[qr],
                                     rel_proj_t + static_cast<size_t>(dist) * kRelDim);
            }
          }
          const float qk_bf = bf_to_f(f_to_bf(bf_to_f(f_to_bf(dot)) * scale));
          return bf_to_f(f_to_bf(qk_bf + rbias));
        };

        s_tile[nt][0] = score_entry(s_tile[nt][0], q_pos_lo, kv_start_lo, kp0, qr_lo, valid_lo);
        s_tile[nt][1] = score_entry(s_tile[nt][1], q_pos_lo, kv_start_lo, kp1, qr_lo, valid_lo);
        s_tile[nt][2] = score_entry(s_tile[nt][2], q_pos_hi, kv_start_hi, kp0, qr_hi, valid_hi);
        s_tile[nt][3] = score_entry(s_tile[nt][3], q_pos_hi, kv_start_hi, kp1, qr_hi, valid_hi);

        mt_lo = fmaxf(mt_lo, fmaxf(s_tile[nt][0], s_tile[nt][1]));
        mt_hi = fmaxf(mt_hi, fmaxf(s_tile[nt][2], s_tile[nt][3]));
      }
      // Reduce row max across the 4 lanes (c=0..3) sharing the same row g.
      mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
      mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
      mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
      mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

      // 3. Online softmax update + rescale O + pack P[16, 64] directly into BF16 regs!
      const float new_m_lo = fmaxf(m_lo, mt_lo);
      const float new_m_hi = fmaxf(m_hi, mt_hi);
      const float alpha_lo =
          (m_lo == -FLT_MAX || new_m_lo == -FLT_MAX) ? 0.0f : expf(m_lo - new_m_lo);
      const float alpha_hi =
          (m_hi == -FLT_MAX || new_m_hi == -FLT_MAX) ? 0.0f : expf(m_hi - new_m_hi);
      if (new_m_lo != -FLT_MAX) {
        l_lo *= alpha_lo;
        m_lo = new_m_lo;
      }
      if (new_m_hi != -FLT_MAX) {
        l_hi *= alpha_hi;
        m_hi = new_m_hi;
      }
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= alpha_lo;
        o_acc[dt][1] *= alpha_lo;
        o_acc[dt][2] *= alpha_hi;
        o_acc[dt][3] *= alpha_hi;
      }

      float l_add_lo = 0.0f, l_add_hi = 0.0f;
      uint32_t p_reg[4][4];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int n0 = kc * 2;
        const int n1 = n0 + 1;
        const float p00 = (s_tile[n0][0] == -FLT_MAX) ? 0.0f : expf(s_tile[n0][0] - m_lo);
        const float p01 = (s_tile[n0][1] == -FLT_MAX) ? 0.0f : expf(s_tile[n0][1] - m_lo);
        const float p02 = (s_tile[n0][2] == -FLT_MAX) ? 0.0f : expf(s_tile[n0][2] - m_hi);
        const float p03 = (s_tile[n0][3] == -FLT_MAX) ? 0.0f : expf(s_tile[n0][3] - m_hi);
        const float p10 = (s_tile[n1][0] == -FLT_MAX) ? 0.0f : expf(s_tile[n1][0] - m_lo);
        const float p11 = (s_tile[n1][1] == -FLT_MAX) ? 0.0f : expf(s_tile[n1][1] - m_lo);
        const float p12 = (s_tile[n1][2] == -FLT_MAX) ? 0.0f : expf(s_tile[n1][2] - m_hi);
        const float p13 = (s_tile[n1][3] == -FLT_MAX) ? 0.0f : expf(s_tile[n1][3] - m_hi);
        l_add_lo += (p00 + p01 + p10 + p11);
        l_add_hi += (p02 + p03 + p12 + p13);
        p_reg[kc][0] = pack_bf16x2_rn(p00, p01);
        p_reg[kc][1] = pack_bf16x2_rn(p02, p03);
        p_reg[kc][2] = pack_bf16x2_rn(p10, p11);
        p_reg[kc][3] = pack_bf16x2_rn(p12, p13);
      }
      l_add_lo += __shfl_xor_sync(0xFFFFFFFFu, l_add_lo, 1);
      l_add_lo += __shfl_xor_sync(0xFFFFFFFFu, l_add_lo, 2);
      l_add_hi += __shfl_xor_sync(0xFFFFFFFFu, l_add_hi, 1);
      l_add_hi += __shfl_xor_sync(0xFFFFFFFFu, l_add_hi, 2);
      l_lo += l_add_lo;
      l_hi += l_add_hi;

      // 4. O[16, 128] += P[16, 64] @ V[64, 128] via m16n8k16 BF16 TensorCore.
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int col_d = dt * 8 + g;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          const int kr0 = kc * 16 + 2 * c;
          const int kr1 = kr0 + 8;
          const uint32_t vb0 =
              static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_V[kr0][col_d])) |
              (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_V[kr0 + 1][col_d])) << 16);
          const uint32_t vb1 =
              static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_V[kr1][col_d])) |
              (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_V[kr1 + 1][col_d])) << 16);
          mma_m16n8k16_bf16(o_acc[dt], p_reg[kc], vb0, vb1);
        }
      }
    }
    __syncthreads();
  }

  // 5. Either emit Split-KV partials (when num_splits > 1) or finalize directly.
  if (num_splits > 1 && split_acc != nullptr && split_ml != nullptr) {
    auto write_split = [&](int mi, bool valid, float m_row, float l_row,
                           int idx0, int idx1) {
      if (!valid) return;
      const size_t slot_idx =
          (static_cast<size_t>(mi) * q_heads + h) * num_splits + sp;
      float* dst_o = split_acc + slot_idx * kD;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + 2 * c;
        dst_o[d0] = o_acc[dt][idx0];
        dst_o[d0 + 1] = o_acc[dt][idx1];
      }
      if (c == 0) {
        split_ml[slot_idx * 2] = m_row;
        split_ml[slot_idx * 2 + 1] = l_row;
      }
    };
    write_split(mi_lo, valid_lo, m_lo, l_lo, 0, 1);
    write_split(mi_hi, valid_hi, m_hi, l_hi, 2, 3);
    return;
  }

  auto write_row = [&](int mi, bool valid, float m_row, float l_row, int idx0,
                       int idx1) {
    if (!valid) return;
    const float sink_logit = bf_to_f(__ldg(sinks + static_cast<size_t>(mi) * q_heads + h));
    const float g_m = fmaxf(m_row, sink_logit);
    const float w_scale = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - g_m);
    const float g_l = expf(sink_logit - g_m) + l_row * w_scale;
    const float mul = w_scale / g_l;
    const size_t base_out = (static_cast<size_t>(mi) * q_heads + h) * kD;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d0 = dt * 8 + 2 * c;
      const int d1 = d0 + 1;
      float v0 = o_acc[dt][idx0] * mul;
      float v1 = o_acc[dt][idx1] * mul;
      if (gate_raw != nullptr) {
        const float a0 = bf_to_f(f_to_bf(v0));
        const float a1 = bf_to_f(f_to_bf(v1));
        const float g0 = bf_to_f(__ldg(gate_raw + base_out + d0));
        const float g1 = bf_to_f(__ldg(gate_raw + base_out + d1));
        v0 = a0 / (1.0f + expf(-g0));
        v1 = a1 / (1.0f + expf(-g1));
      }
      *reinterpret_cast<uint32_t*>(out + base_out + d0) = pack_bf16x2_rn(v0, v1);
    }
  };
  write_row(mi_lo, valid_lo, m_lo, l_lo, 0, 1);
  write_row(mi_hi, valid_hi, m_hi, l_hi, 2, 3);
}

__global__ void attention_prefill_tc_combine_kernel(
    const float* __restrict__ split_acc, const float* __restrict__ split_ml,
    const dev_bf16* __restrict__ sinks, const dev_bf16* __restrict__ gate_raw,
    dev_bf16* __restrict__ out, int m, int q_heads, int num_splits) {
  constexpr int kD = 128;
  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int d = threadIdx.x;
  if (mi >= m || h >= q_heads || d >= kD) return;

  const size_t base_slot = (static_cast<size_t>(mi) * q_heads + h) * num_splits;
  const float sink_logit =
      bf_to_f(__ldg(sinks + static_cast<size_t>(mi) * q_heads + h));
  float g_m = sink_logit;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = split_ml[(base_slot + sp) * 2];
    if (ms > g_m) g_m = ms;
  }
  float g_l = expf(sink_logit - g_m);
  float acc = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = split_ml[(base_slot + sp) * 2];
    const float ls = split_ml[(base_slot + sp) * 2 + 1];
    if (ms == -FLT_MAX || ls <= 0.0f) continue;
    const float w = expf(ms - g_m);
    g_l += ls * w;
    acc += split_acc[(base_slot + sp) * kD + d] * w;
  }
  float val = acc / g_l;
  const size_t out_idx = (static_cast<size_t>(mi) * q_heads + h) * kD + d;
  if (gate_raw != nullptr) {
    const float a = bf_to_f(f_to_bf(val));
    const float g = bf_to_f(__ldg(gate_raw + out_idx));
    val = a / (1.0f + expf(-g));
  }
  out[out_idx] = f_to_bf(val);
}

// FP8 E4M3 KV cache GQA attention (on-the-fly SM90 e4m3x2_to_half2 dequant,
// 2x lower KV HBM3 bandwidth on long contexts!).
__global__ void attention_fp8_kernel(
    const dev_bf16* __restrict__ q, const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_scale_pool,
    const uint8_t* __restrict__ v_pool_fp8,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s,
    const dev_bf16* __restrict__ rel_proj_t,
    const dev_bf16* __restrict__ sinks, dev_bf16* __restrict__ out,
    int start_pos, const int* __restrict__ d_pos, bool is_sliding,
    int swa_window, int rel_extent, const dev_bf16* __restrict__ gate_raw,
    int kv_ring_mask, const dev_bf16* __restrict__ k_new_bf16,
    const dev_bf16* __restrict__ v_new_bf16, int q_heads, int kv_heads) {
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;
  constexpr int kMaxWarps = 8;
  const int kQHeads = q_heads;
  const int kKVHeads = kv_heads;

  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_pos = (d_pos != nullptr) ? (*d_pos) : start_pos;
  const int q_pos = base_pos + mi;
  const int kv_start =
      is_sliding ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;
  const int active_warps = ((kv_end - kv_start + 1) > 32) ? 8 : 4;

  const dev_bf16* q_ptr =
      q + (static_cast<size_t>(mi) * kQHeads + h) * kHeadDim;
  const uint2 qv = reinterpret_cast<const uint2*>(q_ptr)[lane];
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 q01 = __bfloat1622float2(qb[0]);
  const float2 q23 = __bfloat1622float2(qb[1]);

  __shared__ float s_rel[kRelDim];
  if (threadIdx.x < kRelDim) {
    s_rel[threadIdx.x] =
        bf_to_f(rel_s[(static_cast<size_t>(mi) * kQHeads + h) * kRelDim +
                      threadIdx.x]);
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  if (warp_id < active_warps) {
    for (int kp = kv_start + warp_id; kp <= kv_end; kp += active_warps) {
      float dot;
      bool from_new = (k_new_bf16 != nullptr && kp >= base_pos);
      size_t ppos = 0;
      size_t kv_base = 0;
      if (from_new) {
        const size_t nb =
            (static_cast<size_t>(kp - base_pos) * kKVHeads + kv_h) * kHeadDim;
        const uint2 kv = reinterpret_cast<const uint2*>(k_new_bf16 + nb)[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 k01 = __bfloat1622float2(kb[0]);
        const float2 k23 = __bfloat1622float2(kb[1]);
        dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        dot = warp_sum(dot);
      } else {
        ppos = paged_kv_pos(kp, kv_ring_mask, block_table);
        kv_base = (ppos * kKVHeads + kv_h) * kHeadDim;
        const uint32_t kpack =
            reinterpret_cast<const uint32_t*>(k_pool_fp8 + kv_base)[lane];
        const float2 k01 = __half22float2(
            e4m3x2_to_half2(static_cast<uint16_t>(kpack & 0xFFFFu)));
        const float2 k23 = __half22float2(
            e4m3x2_to_half2(static_cast<uint16_t>(kpack >> 16)));
        dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        dot = warp_sum(dot) * k_scale_pool[ppos * kKVHeads + kv_h];
      }

      float rbias = 0.0f;
      const int dist = q_pos - kp;
      if (dist >= 0 && dist < rel_extent) {
        float rd = (lane < kRelDim)
                       ? (s_rel[lane] * bf_to_f(rel_proj_t[dist * kRelDim + lane]))
                       : 0.0f;
        rd = warp_sum(rd);
        rbias = bf_to_f(f_to_bf(rd));
      }
      const float qk_bf = bf_to_f(f_to_bf(bf_to_f(f_to_bf(dot)) * scale));
      const float sc_bf = bf_to_f(f_to_bf(qk_bf + rbias));
      const float score = __shfl_sync(0xFFFFFFFFu, sc_bf, 0);

      const float new_m = fmaxf(m_w, score);
      const float exp_old = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
      const float exp_cur = expf(score - new_m);
      l_w = l_w * exp_old + exp_cur;
      m_w = new_m;

      if (from_new) {
        const size_t nb =
            (static_cast<size_t>(kp - base_pos) * kKVHeads + kv_h) * kHeadDim;
        const uint2 vv = reinterpret_cast<const uint2*>(v_new_bf16 + nb)[lane];
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        const float2 v01 = __bfloat1622float2(vb[0]);
        const float2 v23 = __bfloat1622float2(vb[1]);
        a0 = a0 * exp_old + exp_cur * v01.x;
        a1 = a1 * exp_old + exp_cur * v01.y;
        a2 = a2 * exp_old + exp_cur * v23.x;
        a3 = a3 * exp_old + exp_cur * v23.y;
      } else {
        const uint32_t vpack =
            reinterpret_cast<const uint32_t*>(v_pool_fp8 + kv_base)[lane];
        const float2 v01 = __half22float2(
            e4m3x2_to_half2(static_cast<uint16_t>(vpack & 0xFFFFu)));
        const float2 v23 = __half22float2(
            e4m3x2_to_half2(static_cast<uint16_t>(vpack >> 16)));
        const float exp_v = exp_cur * v_scale_pool[ppos * kKVHeads + kv_h];
        a0 = a0 * exp_old + exp_v * v01.x;
        a1 = a1 * exp_old + exp_v * v01.y;
        a2 = a2 * exp_old + exp_v * v23.x;
        a3 = a3 * exp_old + exp_v * v23.y;
      }
    }
  }

  __shared__ float s_m[kMaxWarps];
  __shared__ float s_l[kMaxWarps];
  __shared__ float s_acc[kMaxWarps][kHeadDim];
  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  reinterpret_cast<float4*>(s_acc[warp_id])[lane] =
      make_float4(a0, a1, a2, a3);
  __syncthreads();

  if (threadIdx.x < kHeadDim) {
    const float sink_logit =
        bf_to_f(sinks[static_cast<size_t>(mi) * kQHeads + h]);
    float g_m = sink_logit;
    for (int w = 0; w < active_warps; ++w) g_m = fmaxf(g_m, s_m[w]);

    float g_l = expf(sink_logit - g_m);
    float w_scale[kMaxWarps];
    for (int w = 0; w < active_warps; ++w) {
      w_scale[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - g_m);
      g_l += s_l[w] * w_scale[w];
    }
    const float inv_l = 1.0f / g_l;

    const int d = threadIdx.x;
    float val = 0.0f;
    for (int w = 0; w < active_warps; ++w) val += s_acc[w][d] * w_scale[w];
    const size_t oidx = (static_cast<size_t>(mi) * kQHeads + h) * kHeadDim + d;
    if (gate_raw != nullptr) {
      const float a_bf = bf_to_f(f_to_bf(val * inv_l));
      const float g = bf_to_f(gate_raw[oidx]);
      out[oidx] = f_to_bf(a_bf / (1.0f + expf(-g)));
    } else {
      out[oidx] = f_to_bf(val * inv_l);
    }
  }
}

// Flash-Decoding Split-KV Stage 1 (m == 1, CUDA-Graph safe, grid=(24, 16), 256 threads/block = 3072 warps!).
// 16 splits x 8 warps hide the online-softmax recurrence latency on 78 Hopper SMs; early-exits unused splits on short contexts.
template <bool kFp8>
__global__ void attention_splitkv_m1_stage1_kernel(
    const dev_bf16* __restrict__ q, const dev_bf16* __restrict__ k_pool,
    const dev_bf16* __restrict__ v_pool, const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_scale_pool,
    const uint8_t* __restrict__ v_pool_fp8,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s,
    const dev_bf16* __restrict__ rel_proj_t, const int* __restrict__ d_pos,
    bool is_sliding, int swa_window, int rel_extent, int kv_ring_mask,
    float* __restrict__ split_acc, float* __restrict__ split_ml,
    int kv_heads) {
  constexpr int kHeadDim = 128;
  const int kKVHeads = kv_heads;
  constexpr int kRelDim = 16;
  // P4: 8 warps / 16 splits x 256 threads to hide the online-softmax recurrence
  // latency across 78 SMs. Threads >= kHeadDim return after the merge barrier.
  constexpr int kWarps = 8;
  constexpr int kSplits = 16;

  const int h = blockIdx.x;       // 0..23
  const int sp = blockIdx.y;      // 0..15
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_pos = *d_pos;
  const int kv_start = is_sliding ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_len = q_pos - kv_start + 1;

  int c_start, c_end;
  if (kv_len <= 4) {
    if (sp > 0) {
      if (threadIdx.x == 0) {
        const size_t ml_idx = (static_cast<size_t>(h) * kSplits + sp) * 2;
        split_ml[ml_idx] = -FLT_MAX;
        split_ml[ml_idx + 1] = 0.0f;
      }
      return;
    }
    c_start = kv_start;
    c_end = q_pos + 1;
  } else {
    c_start = kv_start + (kv_len * sp) / kSplits;
    c_end = kv_start + (kv_len * (sp + 1)) / kSplits;
    if (c_start >= c_end) {
      if (threadIdx.x == 0) {
        const size_t ml_idx = (static_cast<size_t>(h) * kSplits + sp) * 2;
        split_ml[ml_idx] = -FLT_MAX;
        split_ml[ml_idx + 1] = 0.0f;
      }
      return;
    }
  }

  const dev_bf16* q_ptr = q + static_cast<size_t>(h) * kHeadDim;
  const uint2 qv = reinterpret_cast<const uint2*>(q_ptr)[lane];
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 q01 = __bfloat1622float2(qb[0]);
  const float2 q23 = __bfloat1622float2(qb[1]);

  __shared__ float s_rel[kRelDim];
  if (threadIdx.x < kRelDim) {
    s_rel[threadIdx.x] = bf_to_f(rel_s[static_cast<size_t>(h) * kRelDim + threadIdx.x]);
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = c_start + warp_id; kp < c_end; kp += kWarps) {
    const size_t ppos = paged_kv_pos(kp, kv_ring_mask, block_table);
    const size_t kv_base = (ppos * kKVHeads + kv_h) * kHeadDim;
    float dot;
    if constexpr (!kFp8) {
      const uint2 kv =
          __ldg(reinterpret_cast<const uint2*>(k_pool + kv_base) + lane);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const float2 k01 = __bfloat1622float2(kb[0]);
      const float2 k23 = __bfloat1622float2(kb[1]);
      dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
      dot = warp_sum(dot);
    } else {
      const uint32_t kpack =
          __ldg(reinterpret_cast<const uint32_t*>(k_pool_fp8 + kv_base) + lane);
      const float2 k01 = __half22float2(
          e4m3x2_to_half2(static_cast<uint16_t>(kpack & 0xFFFFu)));
      const float2 k23 = __half22float2(
          e4m3x2_to_half2(static_cast<uint16_t>(kpack >> 16)));
      dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
      dot = warp_sum(dot) * k_scale_pool[ppos * kKVHeads + kv_h];
    }

    float rbias = 0.0f;
    const int dist = q_pos - kp;
    if (dist >= 0 && dist < rel_extent) {
      float rd = (lane < kRelDim)
                     ? (s_rel[lane] * bf_to_f(__ldg(rel_proj_t + dist * kRelDim + lane)))
                     : 0.0f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        rd += __shfl_down_sync(0xFFFFFFFFu, rd, off, 16);
      }
      rbias = bf_to_f(f_to_bf(rd));
    }
    const float qk_bf = bf_to_f(f_to_bf(bf_to_f(f_to_bf(dot)) * scale));
    const float sc_bf = bf_to_f(f_to_bf(qk_bf + rbias));
    const float score = __shfl_sync(0xFFFFFFFFu, sc_bf, 0);

    const float new_m = fmaxf(m_w, score);
    const float exp_old = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
    const float exp_cur = expf(score - new_m);
    l_w = l_w * exp_old + exp_cur;
    m_w = new_m;

    if constexpr (!kFp8) {
      const uint2 vv =
          __ldg(reinterpret_cast<const uint2*>(v_pool + kv_base) + lane);
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
      const float2 v01 = __bfloat1622float2(vb[0]);
      const float2 v23 = __bfloat1622float2(vb[1]);
      a0 = a0 * exp_old + exp_cur * v01.x;
      a1 = a1 * exp_old + exp_cur * v01.y;
      a2 = a2 * exp_old + exp_cur * v23.x;
      a3 = a3 * exp_old + exp_cur * v23.y;
    } else {
      const uint32_t vpack =
          __ldcs(reinterpret_cast<const uint32_t*>(v_pool_fp8 + kv_base) + lane);
      const float2 v01 = __half22float2(
          e4m3x2_to_half2(static_cast<uint16_t>(vpack & 0xFFFFu)));
      const float2 v23 = __half22float2(
          e4m3x2_to_half2(static_cast<uint16_t>(vpack >> 16)));
      const float exp_v = exp_cur * v_scale_pool[ppos * kKVHeads + kv_h];
      a0 = a0 * exp_old + exp_v * v01.x;
      a1 = a1 * exp_old + exp_v * v01.y;
      a2 = a2 * exp_old + exp_v * v23.x;
      a3 = a3 * exp_old + exp_v * v23.y;
    }
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][kHeadDim];
  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  reinterpret_cast<float4*>(s_acc[warp_id])[lane] = make_float4(a0, a1, a2, a3);
  __syncthreads();
  // kWarps=8 -> 256 threads/block; only the first kHeadDim lanes own d in [0,128).
  if (threadIdx.x >= kHeadDim) return;

  float g_m = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, s_m[w]);
  float g_l = 0.0f;
  float ws[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    ws[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - g_m);
    g_l += s_l[w] * ws[w];
  }
  const int d = threadIdx.x;
  float val = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) val += s_acc[w][d] * ws[w];

  const size_t sp_idx = static_cast<size_t>(h) * kSplits + sp;
  if (d == 0) {
    split_ml[sp_idx * 2] = g_m;
    split_ml[sp_idx * 2 + 1] = g_l;
  }
  split_acc[sp_idx * kHeadDim + d] = val;
}

// Flash-Decoding Split-KV Stage 2 Reduce + Sink + Fused Sigmoid Gate (grid=24, 128 threads).
__global__ void attention_splitkv_m1_reduce_kernel(
    const float* __restrict__ split_acc, const float* __restrict__ split_ml,
    const dev_bf16* __restrict__ sinks, const dev_bf16* __restrict__ gate_raw,
    dev_bf16* __restrict__ out) {
  constexpr int kHeadDim = 128;
  constexpr int kSplits = 16;  // must match stage1 kSplits and the workspace sizing
  const int h = blockIdx.x;
  const int d = threadIdx.x;

  const float sink_logit = bf_to_f(sinks[h]);
  float m_sp[kSplits], l_sp[kSplits];
  float g_m = sink_logit;
#pragma unroll
  for (int sp = 0; sp < kSplits; ++sp) {
    const size_t idx = (static_cast<size_t>(h) * kSplits + sp) * 2;
    m_sp[sp] = split_ml[idx];
    l_sp[sp] = split_ml[idx + 1];
    g_m = fmaxf(g_m, m_sp[sp]);
  }
  float g_l = expf(sink_logit - g_m);
  float val = 0.0f;
#pragma unroll
  for (int sp = 0; sp < kSplits; ++sp) {
    if (m_sp[sp] != -FLT_MAX) {
      const float ws = expf(m_sp[sp] - g_m);
      g_l += l_sp[sp] * ws;
      val += split_acc[(static_cast<size_t>(h) * kSplits + sp) * kHeadDim + d] * ws;
    }
  }
  const float inv_l = 1.0f / g_l;
  const size_t oidx = static_cast<size_t>(h) * kHeadDim + d;
  if (gate_raw != nullptr) {
    const float a_bf = bf_to_f(f_to_bf(val * inv_l));
    const float g = bf_to_f(gate_raw[oidx]);
    out[oidx] = f_to_bf(a_bf / (1.0f + expf(-g)));
  } else {
    out[oidx] = f_to_bf(val * inv_l);
  }
}

// ---- MoE Router + Quantized NVFP4 / MXFP8 Experts -------------------------

// ---- P4 router top-8: single warp, 4 contiguous experts/lane, redux.sync ----
// Bit-exact replacement for router_topk_e128_k8_1sync_kernel. Expert mapping
// e = lane*4 + j makes the lowest tied lane the minimum expert id, so one
// redux.sync.max.u32 + ballot resolves the exact (score desc, id asc) order.
// Same sigmoid, same sequential wsum association -> identical output bits.
__device__ __forceinline__ unsigned p4r_rxmax_u32(unsigned x) {
  unsigned r;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(x));
  return r;
}
// Monotone float->uint order key; canonicalizes +/-0 to one key so exact
// float-equal ties (incl. +0/-0) share a key.
__device__ __forceinline__ unsigned p4r_key(float f) {
  unsigned b = __float_as_uint(f);
  if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
  const unsigned m = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return b ^ m;
}

__global__ void router_topk_e128_k8_redux32_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ topk_idx, float* __restrict__ topk_w, float route_scale) {
  const int mi = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31, launch with exactly 32 threads
  const float* lr = logits + static_cast<size_t>(mi) * 128;

  float sv[4], ss[4];
  int ee[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane * 4 + j;
    ss[j] = 1.0f / (1.0f + expf(-lr[e]));
    sv[j] = ss[j] + bias[e];
    ee[j] = e;
  }

  int win_e[8];
  float win_s[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = sv[0], bs = ss[0];
    int be = ee[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (sv[j] > bv || (sv[j] == bv && ee[j] < be)) {
        bv = sv[j];
        bs = ss[j];
        be = ee[j];
      }
    }
    const unsigned key = p4r_key(bv);
    const unsigned km = p4r_rxmax_u32(key);
    const unsigned tmask = __ballot_sync(0xFFFFFFFFu, key == km);
    const int wl = __ffs(tmask) - 1;
    const int we = __shfl_sync(0xFFFFFFFFu, be, wl);
    const float ws = __shfl_sync(0xFFFFFFFFu, bs, wl);
    win_e[k] = we;
    win_s[k] = ws;
    if (lane == wl) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (ee[j] == we) sv[j] = -FLT_MAX;
    }
  }

  float wsum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) wsum += win_s[k];
  if (lane < 8) {
    const float inv = route_scale / (wsum + 1e-20f);
    topk_idx[mi * 8 + lane] = win_e[lane];
    topk_w[mi * 8 + lane] = win_s[lane] * inv;
  }
}

// Fast 128-thread (4 warps, 1 expert/thread!) parallel top-8 across E=128 experts!
__global__ void router_topk_from_logits_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ topk_idx, float* __restrict__ topk_w, int E, int K,
    float route_scale) {
  const int mi = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* lr = logits + static_cast<size_t>(mi) * E;

  float sc = 0.0f;
  float sel = -FLT_MAX;
  if (tid < E) {
    const float z = lr[tid];
    sc = 1.0f / (1.0f + expf(-z));
    sel = sc + bias[tid];
  }

  __shared__ float s_bv[4];
  __shared__ float s_bs[4];
  __shared__ int s_be[4];
  __shared__ int s_win_e;
  __shared__ int s_chosen[8];
  __shared__ float s_weights[8];
  __shared__ float s_wsum;
  if (tid == 0) s_wsum = 0.0f;

  for (int k = 0; k < K; ++k) {
    float bv = sel;
    float bs = sc;
    int be = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const float os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
      const int oe = __shfl_down_sync(0xFFFFFFFFu, be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        bs = os;
        be = oe;
      }
    }
    if (lane == 0) {
      s_bv[wid] = bv;
      s_bs[wid] = bs;
      s_be[wid] = be;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = s_bv[0], gs = s_bs[0];
      int ge = s_be[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (s_bv[w] > gv || (s_bv[w] == gv && s_be[w] < ge)) {
          gv = s_bv[w];
          gs = s_bs[w];
          ge = s_be[w];
        }
      }
      s_win_e = ge;
      s_chosen[k] = ge;
      s_weights[k] = gs;
      s_wsum += gs;
    }
    __syncthreads();
    if (tid == s_win_e) sel = -FLT_MAX;
  }
  if (tid < K) {
    const float inv = route_scale / (s_wsum + 1e-20f);
    topk_idx[mi * K + tid] = s_chosen[tid];
    topk_w[mi * K + tid] = s_weights[tid] * inv;
  }
}

// Fused NVFP4 W13 + SoftcappedSwiGLU (interleaved disk rows: 2*j=gate, 2*j+1=up)
// Grid: (1152 / 8 = 144, 8, m), Block: 256 threads (8 warps = 8 rows j).
// Uses L1-direct uint4 x reads + half2 E2M1 bit-unpack + __hfma2 (2x ALU rate!).
__global__ void moe_w13_swiglu_nvfp4_kernel(
    const dev_bf16* __restrict__ x, const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax, const float* __restrict__ w13_denom,
    dev_bf16* __restrict__ inter) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 1152;  // 2304 / 2
  constexpr int kScaleCols = 144;    // 2304 / 16
  constexpr int kTopK = 8;

  const int mi = blockIdx.z;
  const int kslot = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.x * 8 + warp_id;  // 0..1151
  if (j >= kInter) return;

  const int e = topk_idx[mi * kTopK + kslot];
  // e2m1x2_to_raw_half2 yields e2m1 * 2^-14; prescaling hx by 2^7 leaves 2^7
  // to fold into outer for zero extra inner-loop multiplications!
  const float outer = (w13_amax[e] / (*w13_denom)) * 128.0f;

  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(mi) * kH);
  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint2* wg = reinterpret_cast<const uint2*>(w13 + row_gate * kPackedCols);
  const uint2* wu = reinterpret_cast<const uint2*>(w13 + row_up * kPackedCols);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;

  const __half2 h2_128 = __float2half2_rn(128.0f);
  const __half2 h2_zero = __float2half2_rn(0.0f);

  float acc_g = 0.0f;
  float acc_u = 0.0f;

  for (int b = lane; b < kScaleCols; b += 32) {
    const uint2 pg = wg[b];
    const uint2 pu = wu[b];
    const float bsg = decode_e4m3_device(sg[b]);
    const float bsu = decode_e4m3_device(su[b]);
    const uint4 vx0 = xv[b * 2];
    const uint4 vx1 = xv[b * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    __half2 dg = h2_zero;
    __half2 du = h2_zero;
    uint32_t g_lo = pg.x, g_hi = pg.y;
    uint32_t u_lo = pu.x, u_hi = pu.y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 hx =
          __hmul2(__float22half2_rn(__bfloat1622float2(bx0[i])), h2_128);
      dg = __hfma2(hx, e2m1x2_to_raw_half2(g_lo), dg);
      du = __hfma2(hx, e2m1x2_to_raw_half2(u_lo), du);
      g_lo >>= 8;
      u_lo >>= 8;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 hx =
          __hmul2(__float22half2_rn(__bfloat1622float2(bx1[i])), h2_128);
      dg = __hfma2(hx, e2m1x2_to_raw_half2(g_hi), dg);
      du = __hfma2(hx, e2m1x2_to_raw_half2(u_hi), du);
      g_hi >>= 8;
      u_hi >>= 8;
    }
    const float2 fg = __half22float2(dg);
    const float2 fu = __half22float2(du);
    acc_g += (fg.x + fg.y) * bsg;
    acc_u += (fu.x + fu.y) * bsu;
  }

  acc_g = warp_sum(acc_g) * outer;
  acc_u = warp_sum(acc_u) * outer;

  if (lane == 0) {
    const float gd = bf_to_f(f_to_bf(acc_g));
    const float ud = bf_to_f(f_to_bf(acc_u));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    inter[(static_cast<size_t>(mi) * kTopK + kslot) * kInter + j] =
        f_to_bf(cap_g * sig_g * cap_u);
  }
}

// Fused MXFP8 W13 + SoftcappedSwiGLU (layers 20..23), native SM90 cvt.rn.f16x2.e4m3x2!
__global__ void moe_w13_swiglu_mxfp8_kernel(
    const dev_bf16* __restrict__ x, const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    dev_bf16* __restrict__ inter) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 72;  // 2304 / 32
  constexpr int kTopK = 8;

  const int mi = blockIdx.z;
  const int kslot = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.x * 8 + warp_id;
  if (j >= kInter) return;

  const int e = topk_idx[mi * kTopK + kslot];
  const uint2* xv =
      reinterpret_cast<const uint2*>(x + static_cast<size_t>(mi) * kH);
  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint32_t* wg = reinterpret_cast<const uint32_t*>(w13 + row_gate * kH);
  const uint32_t* wu = reinterpret_cast<const uint32_t*>(w13 + row_up * kH);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;

  const int sub_blk = lane >> 3;
  const int sub_vec = lane & 7;
  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b0 = 0; b0 < kScaleCols; b0 += 4) {
    const int b = b0 + sub_blk;
    const float bsg = decode_ue8m0_device(sg[b]);
    const float bsu = decode_ue8m0_device(su[b]);
    const int vidx = b * 8 + sub_vec;
    const uint32_t cg = wg[vidx];
    const uint32_t cu = wu[vidx];
    const uint2 vx = xv[vidx];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __half2 hx0 = __float22half2_rn(__bfloat1622float2(bx[0]));
    const __half2 hx1 = __float22half2_rn(__bfloat1622float2(bx[1]));
    const __half2 dg = __hfma2(hx1, e4m3x2_to_half2(cg >> 16),
                               __hmul2(hx0, e4m3x2_to_half2(cg & 0xFFFFu)));
    const __half2 du = __hfma2(hx1, e4m3x2_to_half2(cu >> 16),
                               __hmul2(hx0, e4m3x2_to_half2(cu & 0xFFFFu)));
    const float2 fg = __half22float2(dg);
    const float2 fu = __half22float2(du);
    acc_g += (fg.x + fg.y) * bsg;
    acc_u += (fu.x + fu.y) * bsu;
  }

  acc_g = warp_sum(acc_g);
  acc_u = warp_sum(acc_u);

  if (lane == 0) {
    const float gd = bf_to_f(f_to_bf(acc_g));
    const float ud = bf_to_f(f_to_bf(acc_u));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    inter[(static_cast<size_t>(mi) * kTopK + kslot) * kInter + j] =
        f_to_bf(cap_g * sig_g * cap_u);
  }
}

// Split-K W2 NVFP4 across the 8 experts -> partial[mi, kslot, row] FP32.
// L1-direct uint4 h reads + half2 E2M1 bit-unpack + __hfma2!
__global__ void moe_w2_nvfp4_kernel(const dev_bf16* __restrict__ inter,
                                    const int* __restrict__ topk_idx,
                                    const float* __restrict__ topk_w,
                                    const uint8_t* __restrict__ w2,
                                    const uint8_t* __restrict__ w2_scale,
                                    const float* __restrict__ w2_amax,
                                    const float* __restrict__ w2_denom,
                                    float* __restrict__ partial) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 576;  // 1152 / 2
  constexpr int kScaleCols = 72;    // 1152 / 16
  constexpr int kTopK = 8;

  const int mi = blockIdx.z;
  const int kslot = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_id;  // 0..2303
  if (row >= kH) return;

  const int e = topk_idx[mi * kTopK + kslot];
  const float outer = (w2_amax[e] / (*w2_denom)) * 128.0f;
  const float rw = topk_w[mi * kTopK + kslot];

  const uint4* hv = reinterpret_cast<const uint4*>(
      inter + (static_cast<size_t>(mi) * kTopK + kslot) * kInter);
  const size_t wrow = static_cast<size_t>(e) * kH + row;
  const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * kPackedCols);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;

  const __half2 h2_128 = __float2half2_rn(128.0f);
  const __half2 h2_zero = __float2half2_rn(0.0f);

  float acc = 0.0f;
  for (int b = lane; b < kScaleCols; b += 32) {
    const uint2 pv = wp[b];
    const float bs = decode_e4m3_device(sp[b]);
    const uint4 vh0 = hv[b * 2];
    const uint4 vh1 = hv[b * 2 + 1];
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&vh0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&vh1);
    __half2 d = h2_zero;
    uint32_t lo = pv.x, hi = pv.y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 hh =
          __hmul2(__float22half2_rn(__bfloat1622float2(bh0[i])), h2_128);
      d = __hfma2(hh, e2m1x2_to_raw_half2(lo), d);
      lo >>= 8;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 hh =
          __hmul2(__float22half2_rn(__bfloat1622float2(bh1[i])), h2_128);
      d = __hfma2(hh, e2m1x2_to_raw_half2(hi), d);
      hi >>= 8;
    }
    const float2 fd = __half22float2(d);
    acc += (fd.x + fd.y) * bs;
  }
  acc = warp_sum(acc) * outer;
  if (lane == 0) {
    const float y_bf = bf_to_f(f_to_bf(acc));
    partial[(static_cast<size_t>(mi) * kTopK + kslot) * kH + row] = y_bf * rw;
  }
}

__global__ void moe_w2_mxfp8_kernel(const dev_bf16* __restrict__ inter,
                                    const int* __restrict__ topk_idx,
                                    const float* __restrict__ topk_w,
                                    const uint8_t* __restrict__ w2,
                                    const uint8_t* __restrict__ w2_scale,
                                    float* __restrict__ partial) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 36;  // 1152 / 32
  constexpr int kTopK = 8;

  const int mi = blockIdx.z;
  const int kslot = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_id;
  if (row >= kH) return;

  const int e = topk_idx[mi * kTopK + kslot];
  const float rw = topk_w[mi * kTopK + kslot];
  const uint2* hv = reinterpret_cast<const uint2*>(
      inter + (static_cast<size_t>(mi) * kTopK + kslot) * kInter);
  const size_t wrow = static_cast<size_t>(e) * kH + row;
  const uint32_t* wp = reinterpret_cast<const uint32_t*>(w2 + wrow * kInter);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;

  const int sub_blk = lane >> 3;
  const int sub_vec = lane & 7;
  float acc = 0.0f;
  for (int b0 = 0; b0 < kScaleCols; b0 += 4) {
    const int b = b0 + sub_blk;
    const float bs = decode_ue8m0_device(sp[b]);
    const int vidx = b * 8 + sub_vec;
    const uint32_t cw = wp[vidx];
    const uint2 vh = hv[vidx];
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
    const __half2 hh0 = __float22half2_rn(__bfloat1622float2(bh[0]));
    const __half2 hh1 = __float22half2_rn(__bfloat1622float2(bh[1]));
    const __half2 d = __hfma2(hh1, e4m3x2_to_half2(cw >> 16),
                              __hmul2(hh0, e4m3x2_to_half2(cw & 0xFFFFu)));
    const float2 fd = __half22float2(d);
    acc += (fd.x + fd.y) * bs;
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    const float y_bf = bf_to_f(f_to_bf(acc));
    partial[(static_cast<size_t>(mi) * kTopK + kslot) * kH + row] = y_bf * rw;
  }
}

__global__ void moe_reduce_topk_kernel(const float* __restrict__ partial,
                                       dev_bf16* __restrict__ out, int H) {
  const int mi = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  const float* base = partial + static_cast<size_t>(mi) * 8 * H + d;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += base[static_cast<size_t>(k) * H];
  out[static_cast<size_t>(mi) * H + d] = f_to_bf(sum);
}

__global__ void moe_reduce_topk_f32_kernel(const float* __restrict__ partial,
                                           float* __restrict__ out_f32, int H) {
  const int mi = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  const float* base = partial + static_cast<size_t>(mi) * 8 * H + d;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += base[static_cast<size_t>(k) * H];
  out_f32[static_cast<size_t>(mi) * H + d] = sum;
}

// ---- Full-Occupancy Turbo MoE Kernels (m == 1, SM90 HBM3-Saturating) ------

__device__ __forceinline__ float halfwarp_sum(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 16);
  return v;
}

__device__ __forceinline__ uint32_t lop3_f8(uint32_t a, uint32_t b,
                                            uint32_t mask) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(mask));
  return r;
}

// Pair-fused FP32 8-nibble NVFP4 dot product (2x fewer __half22float2 + FP32 adds, >= 0.9995 parity!).
__device__ __forceinline__ float nvfp4_dot8_f32(uint32_t w,
                                                const __half2* hx) {
  uint32_t b0 = lop3_f8((w << 9) & 0x0E000E00u, w << 12, 0x80008000u);
  uint32_t b1 = lop3_f8((w << 5) & 0x0E000E00u, w << 8, 0x80008000u);
  uint32_t b2 = lop3_f8((w << 1) & 0x0E000E00u, w << 4, 0x80008000u);
  uint32_t b3 = lop3_f8((w >> 3) & 0x0E000E00u, w, 0x80008000u);
  const __half2 h0 = __hfma2(hx[1], *reinterpret_cast<const __half2*>(&b1),
                             __hmul2(hx[0], *reinterpret_cast<const __half2*>(&b0)));
  const __half2 h1 = __hfma2(hx[3], *reinterpret_cast<const __half2*>(&b3),
                             __hmul2(hx[2], *reinterpret_cast<const __half2*>(&b2)));
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

// Dual-Accumulator 16-nibble NVFP4 __hfma2 dot product (2x ILP + 3.1x fewer ALU ops!).
__device__ __forceinline__ float nvfp4_dot16_f32(uint32_t w0, uint32_t w1,
                                                 const __half2* hx0,
                                                 const __half2* hx1) {
  uint32_t b0 = lop3_f8((w0 << 9) & 0x0E000E00u, w0 << 12, 0x80008000u);
  uint32_t b1 = lop3_f8((w0 << 5) & 0x0E000E00u, w0 << 8, 0x80008000u);
  uint32_t b2 = lop3_f8((w0 << 1) & 0x0E000E00u, w0 << 4, 0x80008000u);
  uint32_t b3 = lop3_f8((w0 >> 3) & 0x0E000E00u, w0, 0x80008000u);
  __half2 d0 = __hmul2(hx0[0], *reinterpret_cast<const __half2*>(&b0));
  __half2 d1 = __hmul2(hx0[1], *reinterpret_cast<const __half2*>(&b1));
  d0 = __hfma2(hx0[2], *reinterpret_cast<const __half2*>(&b2), d0);
  d1 = __hfma2(hx0[3], *reinterpret_cast<const __half2*>(&b3), d1);
  uint32_t c0 = lop3_f8((w1 << 9) & 0x0E000E00u, w1 << 12, 0x80008000u);
  uint32_t c1 = lop3_f8((w1 << 5) & 0x0E000E00u, w1 << 8, 0x80008000u);
  uint32_t c2 = lop3_f8((w1 << 1) & 0x0E000E00u, w1 << 4, 0x80008000u);
  uint32_t c3 = lop3_f8((w1 >> 3) & 0x0E000E00u, w1, 0x80008000u);
  d0 = __hfma2(hx1[0], *reinterpret_cast<const __half2*>(&c0), d0);
  d1 = __hfma2(hx1[1], *reinterpret_cast<const __half2*>(&c1), d1);
  d0 = __hfma2(hx1[2], *reinterpret_cast<const __half2*>(&c2), d0);
  d1 = __hfma2(hx1[3], *reinterpret_cast<const __half2*>(&c3), d1);
  const float2 f = __half22float2(__hadd2(d0, d1));
  return f.x + f.y;
}

// 92%-Occupancy Turbo NVFP4 W13 + SoftcappedSwiGLU:
// Grid: dim3(144, 8) = 1152 blocks x 128 threads (8 half-warps = 8 rows/block -> 59 warps/SM!).
// 16 lanes/row, streaming __ldcs LDG.64 (128B coalesced), exact FP32 dot for >= 0.9994 parity!
__global__ void __launch_bounds__(128, 8) moe_w13_swiglu_nvfp4_turbo_m1_kernel(
    const dev_bf16* __restrict__ mlp_in, const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax, const float* __restrict__ w13_denom,
    dev_bf16* __restrict__ moe_inter, int k_base = 0) {
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 1152;  // 144 uint2s = 144 scale blocks of 16 nibbles
  constexpr int kScaleCols = 144;

  __shared__ uint4 s_x_u4[2][144];  // 4608 bytes: [c=0..1][b=0..143], zero bank conflicts!
  const int tid = threadIdx.x;      // 0..127
  const __half2 h2_prescale = __float2half2_rn(128.0f);

  const uint4* xv = reinterpret_cast<const uint4*>(mlp_in);
  for (int i = tid; i < 288; i += 128) {
    const uint4 vx = __ldg(xv + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const float2 f0 = __bfloat1622float2(bx[0]);
    const float2 f1 = __bfloat1622float2(bx[1]);
    const float2 f2 = __bfloat1622float2(bx[2]);
    const float2 f3 = __bfloat1622float2(bx[3]);
    __half2 hx[4];
    hx[0] = __hmul2(__floats2half2_rn(f0.x, f2.x), h2_prescale);
    hx[1] = __hmul2(__floats2half2_rn(f0.y, f2.y), h2_prescale);
    hx[2] = __hmul2(__floats2half2_rn(f1.x, f3.x), h2_prescale);
    hx[3] = __hmul2(__floats2half2_rn(f1.y, f3.y), h2_prescale);
    s_x_u4[i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hx);
  }
  __syncthreads();

  const int klocal = blockIdx.y;
  const int kslot = k_base + klocal;
  const int hw = tid >> 4;     // 0..7 (8 rows per block)
  const int hlane = tid & 15;  // 0..15 (16 lanes/row -> 128B coalesced!)
  const int j = blockIdx.x * 8 + hw;
  const int e = topk_idx[kslot];
  const float outer = (w13_amax[e] / (*w13_denom)) * 128.0f;

  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint2* wg = reinterpret_cast<const uint2*>(w13 + row_gate * kPackedCols);
  const uint2* wu = reinterpret_cast<const uint2*>(w13 + row_up * kPackedCols);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  // W125-1: software-pipeline the next block's weight/scale loads. The FP
  // expressions and the acc association are unchanged, so outputs are
  // bit-identical; only load scheduling is explicit.
  uint2 pg = __ldcs(wg + hlane);
  uint2 pu = __ldcs(wu + hlane);
  uint16_t sp = static_cast<uint16_t>(__ldg(sg + hlane)) |
                (static_cast<uint16_t>(__ldg(su + hlane)) << 8);
  float2 bsp = __half22float2(e4m3x2_to_half2(sp));
#pragma unroll 9
  for (int iter = 0; iter < 9; ++iter) {
    const int b = hlane + iter * 16;  // 0..143
    const uint4 xq0 = s_x_u4[0][b];
    const uint4 xq1 = s_x_u4[1][b];
    const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
    acc_g += (nvfp4_dot8_f32(pg.x, hx0) + nvfp4_dot8_f32(pg.y, hx1)) * bsp.x;
    acc_u += (nvfp4_dot8_f32(pu.x, hx0) + nvfp4_dot8_f32(pu.y, hx1)) * bsp.y;
    if (iter + 1 < 9) {
      const int bn = b + 16;
      pg = __ldcs(wg + bn);
      pu = __ldcs(wu + bn);
      sp = static_cast<uint16_t>(__ldg(sg + bn)) |
           (static_cast<uint16_t>(__ldg(su + bn)) << 8);
      bsp = __half22float2(e4m3x2_to_half2(sp));
    }
  }

  acc_g = halfwarp_sum(acc_g) * outer;
  acc_u = halfwarp_sum(acc_u) * outer;
  if (hlane == 0) {
    const float gd = bf_to_f(f_to_bf(acc_g));
    const float ud = bf_to_f(f_to_bf(acc_u));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    moe_inter[klocal * kInter + j] = f_to_bf(cap_g * sig_g * cap_u);
  }
}

// 92%-Occupancy Turbo NVFP4 W2 across all 8 experts + fused post-MLP static_sconv4 + residual!
// Grid: 288 blocks x 512 threads (16 warps = 8 rows x 2 warps/row -> 59 warps/SM!).
// Each warp handles 4 experts x 8 lanes/expert (64B coalesced), 9 exact iters, zero bank conflicts!
__global__ void __launch_bounds__(512, 4) moe_w2_sconv_res_nvfp4_turbo_m1_kernel(
    const dev_bf16* __restrict__ moe_inter, const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, const dev_bf16* __restrict__ mlp_sconv,
    float* __restrict__ conv_mlp, const float* __restrict__ residual_f32,
    dev_bf16* __restrict__ h_cur_out) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kTopK = 8;
  constexpr int kPackedCols = 576;  // 72 uint2s = 72 scale blocks
  constexpr int kScaleCols = 72;

  __shared__ uint4 s_inter_u4[2][2][9][32];  // 18432 bytes, zero bank conflicts!
  __shared__ float s_part[8];
  __shared__ int s_topk_idx[kTopK];
  __shared__ float s_topk_w[kTopK];
  __shared__ float s_w2_outer[kTopK];

  const int tid = threadIdx.x;  // 0..511
  const int warp_id = tid >> 5;  // 0..15
  const int lane = tid & 31;
  const __half2 h2_prescale = __float2half2_rn(1024.0f);

  if (tid < kTopK) {
    const int ek = topk_idx[tid];
    s_topk_idx[tid] = ek;
    s_topk_w[tid] = topk_w[tid];
    s_w2_outer[tid] = (w2_amax[ek] / (*w2_denom)) * 16.0f;
  }
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(moe_inter);
  for (int idx = tid; idx < (kTopK * kInter) / 8; idx += 512) {
    const uint4 vh = inter_u4[idx];
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
    const float2 f0 = __bfloat1622float2(bh[0]);
    const float2 f1 = __bfloat1622float2(bh[1]);
    const float2 f2 = __bfloat1622float2(bh[2]);
    const float2 f3 = __bfloat1622float2(bh[3]);
    __half2 hh[4];
    hh[0] = __hmul2(__floats2half2_rn(f0.x, f2.x), h2_prescale);
    hh[1] = __hmul2(__floats2half2_rn(f0.y, f2.y), h2_prescale);
    hh[2] = __hmul2(__floats2half2_rn(f1.x, f3.x), h2_prescale);
    hh[3] = __hmul2(__floats2half2_rn(f1.y, f3.y), h2_prescale);
    const int ks = idx / 144;
    const int rem = idx - ks * 144;
    const int b = rem >> 1;      // 0..71
    const int c = rem & 1;       // 0..1
    const int half_id = ks >> 2; // 0..1
    const int kl = ks & 3;       // 0..3
    s_inter_u4[half_id][c][b >> 3][kl * 8 + (b & 7)] =
        *reinterpret_cast<const uint4*>(hh);
  }
  __syncthreads();

  const int row_local = warp_id >> 1;  // 0..7
  const int half_id = warp_id & 1;     // 0: experts 0..3, 1: experts 4..7
  const int d = blockIdx.x * 8 + row_local;

  const int kl = lane >> 3;            // 0..3
  const int qlane = lane & 7;          // 0..7
  const int kslot = half_id * 4 + kl;  // 0..7
  const int e = s_topk_idx[kslot];
  const float outer = s_w2_outer[kslot];
  const float rw = s_topk_w[kslot];

  const size_t wrow = static_cast<size_t>(e) * kH + d;
  const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * kPackedCols);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;

  float acc = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int b = qlane + iter * 8;  // 0..71
    const uint2 pv = __ldcs(wp + b);
    const float bs =
        __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;

    const uint4 hq0 = s_inter_u4[half_id][0][iter][lane];
    const uint4 hq1 = s_inter_u4[half_id][1][iter][lane];
    const __half2* hh0 = reinterpret_cast<const __half2*>(&hq0);
    const __half2* hh1 = reinterpret_cast<const __half2*>(&hq1);
    acc += nvfp4_dot16_f32(pv.x, pv.y, hh0, hh1) * bs;
  }

  acc = qwarp_sum(acc) * outer;
  float part = (qlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
  part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
  part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
  if (half_id == 1 && lane == 0) {
    s_part[row_local] = part;
  }
  __syncthreads();
  if (half_id == 0 && lane == 0) {
    const float cur = bf_to_f(f_to_bf(part + s_part[row_local]));
    const uint2 wpack = reinterpret_cast<const uint2*>(mlp_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_mlp)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_mlp)[d] = make_float4(st.y, st.z, st.w, cur);
    h_cur_out[d] = f_to_bf(residual_f32[d] + sc_out);
  }
}

// Wave 134: Expert-sharded Turbo NVFP4 W2 (m == 1, k_count in {2, 4}) -> FP32 partial [2304].
// 288 blocks x 256 threads (8 warps = 8 rows/block, 1 warp/row).
// On TP=4 (k_count=2): 16 lanes/expert (128B coalesced, <=5 iters); on TP=2 (k_count=4): 8 lanes/expert.
__global__ void __launch_bounds__(256, 6) moe_w2_nvfp4_tp_m1_kernel(
    const dev_bf16* __restrict__ moe_inter, const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, float* __restrict__ out_f32,
    int k_base, int k_count) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 576;
  constexpr int kScaleCols = 72;

  __shared__ uint4 s_inter_u4[4][2][72];  // 9,216 bytes
  __shared__ int s_topk_idx[4];
  __shared__ float s_topk_w[4];
  __shared__ float s_w2_outer[4];

  const int tid = threadIdx.x;  // 0..255
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const __half2 h2_prescale = __float2half2_rn(1024.0f);

  if (tid < k_count) {
    const int ek = topk_idx[k_base + tid];
    s_topk_idx[tid] = ek;
    s_topk_w[tid] = topk_w[k_base + tid];
    s_w2_outer[tid] = (w2_amax[ek] / (*w2_denom)) * 16.0f;
  }
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(moe_inter);
  const int total_u4 = (k_count * kInter) / 8;
  for (int idx = tid; idx < total_u4; idx += 256) {
    const uint4 vh = inter_u4[idx];
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
    const float2 f0 = __bfloat1622float2(bh[0]);
    const float2 f1 = __bfloat1622float2(bh[1]);
    const float2 f2 = __bfloat1622float2(bh[2]);
    const float2 f3 = __bfloat1622float2(bh[3]);
    __half2 hh[4];
    hh[0] = __hmul2(__floats2half2_rn(f0.x, f2.x), h2_prescale);
    hh[1] = __hmul2(__floats2half2_rn(f0.y, f2.y), h2_prescale);
    hh[2] = __hmul2(__floats2half2_rn(f1.x, f3.x), h2_prescale);
    hh[3] = __hmul2(__floats2half2_rn(f1.y, f3.y), h2_prescale);
    const int ks = idx / 144;
    const int rem = idx - ks * 144;
    s_inter_u4[ks][rem & 1][rem >> 1] = *reinterpret_cast<const uint4*>(hh);
  }
  __syncthreads();

  const int d = blockIdx.x * 8 + warp_id;
  if (k_count == 2) {
    const int kl = lane >> 4;    // 0..1
    const int hlane = lane & 15; // 0..15
    const int e = s_topk_idx[kl];
    const float outer = s_w2_outer[kl];
    const float rw = s_topk_w[kl];
    const size_t wrow = static_cast<size_t>(e) * kH + d;
    const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * kPackedCols);
    const uint8_t* sp = w2_scale + wrow * kScaleCols;
    float acc = 0.0f;
#pragma unroll
    for (int b = hlane; b < 72; b += 16) {
      const uint2 pv = __ldcs(wp + b);
      const float bs =
          __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
      const uint4 hq0 = s_inter_u4[kl][0][b];
      const uint4 hq1 = s_inter_u4[kl][1][b];
      acc += nvfp4_dot16_f32(pv.x, pv.y,
                             reinterpret_cast<const __half2*>(&hq0),
                             reinterpret_cast<const __half2*>(&hq1)) * bs;
    }
    acc = halfwarp_sum(acc) * outer;
    float part = (hlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    if (lane == 0) out_f32[d] = part;
  } else {
    const int kl = lane >> 3;   // 0..3
    const int qlane = lane & 7; // 0..7
    const int e = s_topk_idx[kl];
    const float outer = s_w2_outer[kl];
    const float rw = s_topk_w[kl];
    const size_t wrow = static_cast<size_t>(e) * kH + d;
    const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * kPackedCols);
    const uint8_t* sp = w2_scale + wrow * kScaleCols;
    float acc = 0.0f;
#pragma unroll 3
    for (int iter = 0; iter < 9; ++iter) {
      const int b = qlane + iter * 8;
      const uint2 pv = __ldcs(wp + b);
      const float bs =
          __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
      const uint4 hq0 = s_inter_u4[kl][0][b];
      const uint4 hq1 = s_inter_u4[kl][1][b];
      acc += nvfp4_dot16_f32(pv.x, pv.y,
                             reinterpret_cast<const __half2*>(&hq0),
                             reinterpret_cast<const __half2*>(&hq1)) * bs;
    }
    acc = qwarp_sum(acc) * outer;
    float part = (qlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
    if (lane == 0) out_f32[d] = part;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// 92%-Occupancy Turbo MXFP8 W13 + SoftcappedSwiGLU: grid(144, k_count) x 128 threads.
__global__ void __launch_bounds__(128, 8) moe_w13_swiglu_mxfp8_turbo_m1_kernel(
    const dev_bf16* __restrict__ mlp_in, const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    dev_bf16* __restrict__ moe_inter, int k_base = 0) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 72;

  __shared__ uint4 s_x_u4[2][144];  // 4608 bytes: [half 0..1][v=0..143]
  const int tid = threadIdx.x;
  const uint4* xv = reinterpret_cast<const uint4*>(mlp_in);
  for (int i = tid; i < 288; i += 128) {
    const uint4 vx = __ldg(xv + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    __half2 hx[4];
    hx[0] = __float22half2_rn(__bfloat1622float2(bx[0]));
    hx[1] = __float22half2_rn(__bfloat1622float2(bx[1]));
    hx[2] = __float22half2_rn(__bfloat1622float2(bx[2]));
    hx[3] = __float22half2_rn(__bfloat1622float2(bx[3]));
    s_x_u4[i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hx);
  }
  __syncthreads();

  const int klocal = blockIdx.y;
  const int kslot = k_base + klocal;
  const int hw = tid >> 4;     // 0..7
  const int hlane = tid & 15;  // 0..15
  const int j = blockIdx.x * 8 + hw;
  const int e = topk_idx[kslot];

  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint4* wg = reinterpret_cast<const uint4*>(w13 + row_gate * kH);
  const uint4* wu = reinterpret_cast<const uint4*>(w13 + row_up * kH);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;
  const __half2 h2_zero = __float2half2_rn(0.0f);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int v = hlane + iter * 16;  // 0..143
    const int b = v >> 1;             // 0..71
    const float bsg = decode_ue8m0_device(sg[b]);
    const float bsu = decode_ue8m0_device(su[b]);
    const uint4 pg = wg[v];
    const uint4 pu = wu[v];
    const uint4 xq0 = s_x_u4[0][v];
    const uint4 xq1 = s_x_u4[1][v];
    const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);

    __half2 dg = h2_zero, du = h2_zero;
    dg = __hfma2(hx0[0], e4m3x2_to_half2(pg.x & 0xFFFFu), dg);
    du = __hfma2(hx0[0], e4m3x2_to_half2(pu.x & 0xFFFFu), du);
    dg = __hfma2(hx0[1], e4m3x2_to_half2(pg.x >> 16), dg);
    du = __hfma2(hx0[1], e4m3x2_to_half2(pu.x >> 16), du);
    dg = __hfma2(hx0[2], e4m3x2_to_half2(pg.y & 0xFFFFu), dg);
    du = __hfma2(hx0[2], e4m3x2_to_half2(pu.y & 0xFFFFu), du);
    dg = __hfma2(hx0[3], e4m3x2_to_half2(pg.y >> 16), dg);
    du = __hfma2(hx0[3], e4m3x2_to_half2(pu.y >> 16), du);
    dg = __hfma2(hx1[0], e4m3x2_to_half2(pg.z & 0xFFFFu), dg);
    du = __hfma2(hx1[0], e4m3x2_to_half2(pu.z & 0xFFFFu), du);
    dg = __hfma2(hx1[1], e4m3x2_to_half2(pg.z >> 16), dg);
    du = __hfma2(hx1[1], e4m3x2_to_half2(pu.z >> 16), du);
    dg = __hfma2(hx1[2], e4m3x2_to_half2(pg.w & 0xFFFFu), dg);
    du = __hfma2(hx1[2], e4m3x2_to_half2(pu.w & 0xFFFFu), du);
    dg = __hfma2(hx1[3], e4m3x2_to_half2(pg.w >> 16), dg);
    du = __hfma2(hx1[3], e4m3x2_to_half2(pu.w >> 16), du);
    const float2 fg = __half22float2(dg);
    const float2 fu = __half22float2(du);
    acc_g += (fg.x + fg.y) * bsg;
    acc_u += (fu.x + fu.y) * bsu;
  }

  acc_g = halfwarp_sum(acc_g);
  acc_u = halfwarp_sum(acc_u);
  if (hlane == 0) {
    const float gd = bf_to_f(f_to_bf(acc_g));
    const float ud = bf_to_f(f_to_bf(acc_u));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    moe_inter[klocal * kInter + j] = f_to_bf(cap_g * sig_g * cap_u);
  }
}

// Wave 134: Expert-sharded Turbo MXFP8 W2 (m == 1, k_count in {2, 4}) -> FP32 partial [2304].
__global__ void __launch_bounds__(256, 6) moe_w2_mxfp8_tp_m1_kernel(
    const dev_bf16* __restrict__ moe_inter, const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, float* __restrict__ out_f32,
    int k_base, int k_count) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 36;

  __shared__ uint4 s_inter_u4[4][2][72];
  __shared__ int s_topk_idx[4];
  __shared__ float s_topk_w[4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid < k_count) {
    s_topk_idx[tid] = topk_idx[k_base + tid];
    s_topk_w[tid] = topk_w[k_base + tid];
  }
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(moe_inter);
  const int total_u4 = (k_count * kInter) / 8;
  for (int idx = tid; idx < total_u4; idx += 256) {
    const uint4 vh = inter_u4[idx];
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
    __half2 hh[4];
    hh[0] = __float22half2_rn(__bfloat1622float2(bh[0]));
    hh[1] = __float22half2_rn(__bfloat1622float2(bh[1]));
    hh[2] = __float22half2_rn(__bfloat1622float2(bh[2]));
    hh[3] = __float22half2_rn(__bfloat1622float2(bh[3]));
    const int ks = idx / 144;
    const int rem = idx - ks * 144;
    s_inter_u4[ks][rem & 1][rem >> 1] = *reinterpret_cast<const uint4*>(hh);
  }
  __syncthreads();

  const int d = blockIdx.x * 8 + warp_id;
  const __half2 h2_zero = __float2half2_rn(0.0f);
  auto dot16 = [&](const uint4 pv, const uint4 hq0, const uint4 hq1) {
    const __half2* hh0 = reinterpret_cast<const __half2*>(&hq0);
    const __half2* hh1 = reinterpret_cast<const __half2*>(&hq1);
    __half2 d0 = h2_zero;
    d0 = __hfma2(hh0[0], e4m3x2_to_half2(pv.x & 0xFFFFu), d0);
    d0 = __hfma2(hh0[1], e4m3x2_to_half2(pv.x >> 16), d0);
    d0 = __hfma2(hh0[2], e4m3x2_to_half2(pv.y & 0xFFFFu), d0);
    d0 = __hfma2(hh0[3], e4m3x2_to_half2(pv.y >> 16), d0);
    d0 = __hfma2(hh1[0], e4m3x2_to_half2(pv.z & 0xFFFFu), d0);
    d0 = __hfma2(hh1[1], e4m3x2_to_half2(pv.z >> 16), d0);
    d0 = __hfma2(hh1[2], e4m3x2_to_half2(pv.w & 0xFFFFu), d0);
    d0 = __hfma2(hh1[3], e4m3x2_to_half2(pv.w >> 16), d0);
    const float2 fd = __half22float2(d0);
    return fd.x + fd.y;
  };

  if (k_count == 2) {
    const int kl = lane >> 4;
    const int hlane = lane & 15;
    const int e = s_topk_idx[kl];
    const float rw = s_topk_w[kl];
    const size_t wrow = static_cast<size_t>(e) * kH + d;
    const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * kInter);
    const uint8_t* sp = w2_scale + wrow * kScaleCols;
    float acc = 0.0f;
#pragma unroll
    for (int v = hlane; v < 72; v += 16) {
      const float bs = decode_ue8m0_device(__ldg(sp + (v >> 1)));
      acc += dot16(__ldcs(wp + v), s_inter_u4[kl][0][v], s_inter_u4[kl][1][v]) * bs;
    }
    acc = halfwarp_sum(acc);
    float part = (hlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    if (lane == 0) out_f32[d] = part;
  } else {
    const int kl = lane >> 3;
    const int qlane = lane & 7;
    const int e = s_topk_idx[kl];
    const float rw = s_topk_w[kl];
    const size_t wrow = static_cast<size_t>(e) * kH + d;
    const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * kInter);
    const uint8_t* sp = w2_scale + wrow * kScaleCols;
    float acc = 0.0f;
#pragma unroll 3
    for (int iter = 0; iter < 9; ++iter) {
      const int v = qlane + iter * 8;
      const float bs = decode_ue8m0_device(__ldg(sp + (v >> 1)));
      acc += dot16(__ldcs(wp + v), s_inter_u4[kl][0][v], s_inter_u4[kl][1][v]) * bs;
    }
    acc = qwarp_sum(acc);
    float part = (qlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
    if (lane == 0) out_f32[d] = part;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// 92%-Occupancy Turbo MXFP8 W2 across all 8 experts + fused post-MLP static_sconv4 + residual!
// Grid: 288 blocks x 512 threads (16 warps = 8 rows x 2 warps/row -> 59 warps/SM!).
__global__ void __launch_bounds__(512, 3) moe_w2_sconv_res_mxfp8_turbo_m1_kernel(
    const dev_bf16* __restrict__ moe_inter, const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, const dev_bf16* __restrict__ mlp_sconv,
    float* __restrict__ conv_mlp, const float* __restrict__ residual_f32,
    dev_bf16* __restrict__ h_cur_out) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kTopK = 8;
  constexpr int kScaleCols = 36;

  __shared__ uint4 s_inter_u4[2][2][9][32];  // 18432 bytes, zero bank conflicts!
  __shared__ float s_part[8];
  __shared__ int s_topk_idx[kTopK];
  __shared__ float s_topk_w[kTopK];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid < kTopK) {
    s_topk_idx[tid] = topk_idx[tid];
    s_topk_w[tid] = topk_w[tid];
  }
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(moe_inter);
  for (int idx = tid; idx < (kTopK * kInter) / 8; idx += 512) {
    const uint4 vh = inter_u4[idx];
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
    __half2 hh[4];
    hh[0] = __float22half2_rn(__bfloat1622float2(bh[0]));
    hh[1] = __float22half2_rn(__bfloat1622float2(bh[1]));
    hh[2] = __float22half2_rn(__bfloat1622float2(bh[2]));
    hh[3] = __float22half2_rn(__bfloat1622float2(bh[3]));
    const int ks = idx / 144;
    const int rem = idx - ks * 144;
    const int v = rem >> 1;      // 0..71
    const int c = rem & 1;       // 0..1
    const int half_id = ks >> 2; // 0..1
    const int kl = ks & 3;       // 0..3
    s_inter_u4[half_id][c][v >> 3][kl * 8 + (v & 7)] =
        *reinterpret_cast<const uint4*>(hh);
  }
  __syncthreads();

  const int row_local = warp_id >> 1;
  const int half_id = warp_id & 1;
  const int d = blockIdx.x * 8 + row_local;

  const int kl = lane >> 3;
  const int qlane = lane & 7;
  const int kslot = half_id * 4 + kl;
  const int e = s_topk_idx[kslot];
  const float rw = s_topk_w[kslot];
  const size_t wrow = static_cast<size_t>(e) * kH + d;
  const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * kInter);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;
  const __half2 h2_zero = __float2half2_rn(0.0f);

  float acc = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int v = qlane + iter * 8;  // 0..71
    const int b = v >> 1;            // 0..35
    const float bs = decode_ue8m0_device(sp[b]);
    const uint4 pv = wp[v];
    const uint4 hq0 = s_inter_u4[half_id][0][iter][lane];
    const uint4 hq1 = s_inter_u4[half_id][1][iter][lane];
    const __half2* hh0 = reinterpret_cast<const __half2*>(&hq0);
    const __half2* hh1 = reinterpret_cast<const __half2*>(&hq1);
    __half2 d0 = h2_zero;
    d0 = __hfma2(hh0[0], e4m3x2_to_half2(pv.x & 0xFFFFu), d0);
    d0 = __hfma2(hh0[1], e4m3x2_to_half2(pv.x >> 16), d0);
    d0 = __hfma2(hh0[2], e4m3x2_to_half2(pv.y & 0xFFFFu), d0);
    d0 = __hfma2(hh0[3], e4m3x2_to_half2(pv.y >> 16), d0);
    d0 = __hfma2(hh1[0], e4m3x2_to_half2(pv.z & 0xFFFFu), d0);
    d0 = __hfma2(hh1[1], e4m3x2_to_half2(pv.z >> 16), d0);
    d0 = __hfma2(hh1[2], e4m3x2_to_half2(pv.w & 0xFFFFu), d0);
    d0 = __hfma2(hh1[3], e4m3x2_to_half2(pv.w >> 16), d0);
    const float2 fd = __half22float2(d0);
    acc += (fd.x + fd.y) * bs;
  }

  acc = qwarp_sum(acc);
  float part = (qlane == 0) ? (bf_to_f(f_to_bf(acc)) * rw) : 0.0f;
  part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
  part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
  if (half_id == 1 && lane == 0) {
    s_part[row_local] = part;
  }
  __syncthreads();
  if (half_id == 0 && lane == 0) {
    const float cur = bf_to_f(f_to_bf(part + s_part[row_local]));
    const uint2 wpack = reinterpret_cast<const uint2*>(mlp_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_mlp)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_mlp)[d] = make_float4(st.y, st.z, st.w, cur);
    h_cur_out[d] = f_to_bf(residual_f32[d] + sc_out);
  }
}

// ---- Expert-Grouped Batched MoE Kernels (2 <= m <= 8, CUDA-Graph-Safe!) ----

__device__ __forceinline__ void nvfp4_decode8(uint32_t w, __half2 out[4]) {
  uint32_t b0 = lop3_f8((w << 9) & 0x0E000E00u, w << 12, 0x80008000u);
  uint32_t b1 = lop3_f8((w << 5) & 0x0E000E00u, w << 8, 0x80008000u);
  uint32_t b2 = lop3_f8((w << 1) & 0x0E000E00u, w << 4, 0x80008000u);
  uint32_t b3 = lop3_f8((w >> 3) & 0x0E000E00u, w, 0x80008000u);
  out[0] = *reinterpret_cast<const __half2*>(&b0);
  out[1] = *reinterpret_cast<const __half2*>(&b1);
  out[2] = *reinterpret_cast<const __half2*>(&b2);
  out[3] = *reinterpret_cast<const __half2*>(&b3);
}

__device__ __forceinline__ float dot8_h2_f32(const __half2 w0[4],
                                             const __half2 w1[4],
                                             const __half2* hx0,
                                             const __half2* hx1) {
  __half2 d0 = __hmul2(hx0[0], w0[0]);
  __half2 d1 = __hmul2(hx0[1], w0[1]);
  d0 = __hfma2(hx0[2], w0[2], d0);
  d1 = __hfma2(hx0[3], w0[3], d1);
  d0 = __hfma2(hx1[0], w1[0], d0);
  d1 = __hfma2(hx1[1], w1[1], d1);
  d0 = __hfma2(hx1[2], w1[2], d0);
  d1 = __hfma2(hx1[3], w1[3], d1);
  const float2 f = __half22float2(__hadd2(d0, d1));
  return f.x + f.y;
}

// Legacy small-m grouping (m <= 8): one 128-thread block compacts active
// experts into slots u with fixed u*64 pair strides (<= 64 pairs).
// Small-m grouping (m <= 8, MTP verify): one block of 128 threads stages the
// <= 64 top-k pairs and compacts active experts into slots u. Pair storage
// stays at the legacy fixed stride u*64; g_off[e] records that base so the
// GEMM kernels address pairs through g_off[e] for both layouts.
__global__ void moe_group_experts_kernel(const int* __restrict__ topk_idx,
                                         int* __restrict__ g_expert_id,
                                         int* __restrict__ g_cnt,
                                         int* __restrict__ g_off,
                                         int* __restrict__ g_pairs,
                                         int* __restrict__ g_num_uniq, int m) {
  __shared__ int s_topk[512];
  __shared__ int s_wtot[4];
  __shared__ int s_wbase[4];
  const int e = threadIdx.x;  // 0..127
  const int wid = e >> 5;
  const int lane = e & 31;
  const int total = m * 8;
  for (int i = e; i < total; i += 128) s_topk[i] = topk_idx[i];
  __syncthreads();

  int cnt = 0;
  for (int idx = 0; idx < total; ++idx) {
    if (s_topk[idx] == e) ++cnt;
  }
  const unsigned int mask = __ballot_sync(0xFFFFFFFFu, cnt > 0);
  const int w_off = __popc(mask & ((1u << lane) - 1u));
  if (lane == 0) s_wtot[wid] = __popc(mask);
  __syncthreads();
  if (e == 0) {
    int acc = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      s_wbase[w] = acc;
      acc += s_wtot[w];
    }
    *g_num_uniq = acc;
  }
  __syncthreads();
  if (cnt > 0) {
    const int u = s_wbase[wid] + w_off;
    g_expert_id[u] = e;
    g_cnt[u] = cnt;
    g_off[e] = u * 64;
    int p = 0;
    int* dst = g_pairs + u * 64;
    for (int idx = 0; idx < total; ++idx) {
      if (s_topk[idx] == e) dst[p++] = idx;
    }
  }
}

// Scalable grouping for m > 8 (prefill). Three ordered passes:
//   1. parallel per-expert counts (atomicAdd);
//   2. one block builds the compact expert offsets g_off[e] and the compact
//      slot maps g_expert_id[u] / g_cnt[u] consumed by the grouped GEMMs;
//   3. one block per expert scans the pair list and fills its compact region
//      with a shared-memory cursor (no global cursor buffer).
// Pair values are flat top-k indices (token*kTopK + slot).
__global__ void moe_group_count_kernel(const int* __restrict__ topk_idx,
                                       int* __restrict__ g_cnt, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) atomicAdd(&g_cnt[topk_idx[i]], 1);
}

__global__ void moe_group_prefix_kernel(const int* __restrict__ cnt_in,
                                        int* __restrict__ g_off,
                                        int* __restrict__ g_expert_id,
                                        int* __restrict__ g_cnt,
                                        int* __restrict__ g_num_uniq) {
  __shared__ int s_cnt[128];
  const int e = threadIdx.x;
  s_cnt[e] = cnt_in[e];
  __syncthreads();
  if (e == 0) {
    int pair_acc = 0;
    int slot = 0;
    for (int expert = 0; expert < 128; ++expert) {
      g_off[expert] = pair_acc;
      pair_acc += s_cnt[expert];
      if (s_cnt[expert] > 0) {
        g_expert_id[slot] = expert;
        g_cnt[slot] = s_cnt[expert];
        ++slot;
      }
    }
    *g_num_uniq = slot;
  }
}

__global__ void moe_group_fill_kernel(const int* __restrict__ topk_idx,
                                      const int* __restrict__ g_off,
                                      int* __restrict__ g_pairs, int total) {
  const int expert = blockIdx.x;  // 0..127
  const int base = g_off[expert];
  __shared__ int s_cur;
  if (threadIdx.x == 0) s_cur = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    if (topk_idx[i] == expert) {
      const int pos = atomicAdd(&s_cur, 1);
      g_pairs[base + pos] = i;
    }
  }
}

// Weight load for the grouped expert GEMMs. An expert with more than one
// 4-token tile re-reads its weights across tiles: cache them (__ldg). A
// single-tile expert (MTP m<=8, cnt<=4) reads each weight once, so use the
// streaming hint (__ldcs) to avoid polluting the cache. cnt is block-uniform.
template <class T>
__device__ __forceinline__ T moe_grouped_wload(const T* p, bool reuse) {
  return reuse ? __ldg(p) : __ldcs(p);
}

// Zero-Spill 4-Token-Tiled Expert-Grouped NVFP4 W13 + SoftcappedSwiGLU (m >= 2; compact g_off layout for m > 8):
// Grid: dim3(72, min(m*8, 128)) x 256 threads (16 rows/block, 16 lanes/row).
// Zero-Spill 4-Token-Tiled Expert-Grouped NVFP4 W13 + SoftcappedSwiGLU (m >= 2; compact g_off layout for m > 8):
// Decodes gate and up sequentially -> halves live weight registers -> ZERO local memory spills!
// Streaming __ldcs on weights + __ldg on scales keeps L2 clean for activation reuse.
__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_nvfp4_grouped_m8_kernel(
    const dev_bf16* __restrict__ mlp_in, const int* __restrict__ g_expert_id,
    const int* __restrict__ g_cnt, const int* __restrict__ g_off,
    const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq, const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ w13_scale, const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom, dev_bf16* __restrict__ moe_inter,
    int tp_rank = 0, int tp_world = 1) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 1152;
  constexpr int kScaleCols = 144;

  // Wave 134 Opt A: shard kInter across TP ranks so every rank runs the exact
  // same unique experts with identical token counts -> 0 rank skew!
  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;

  __shared__ uint4 s_x_u4[4][2][144];  // 18,432 bytes
  __shared__ int s_pairs[4];

  const int tid = threadIdx.x;  // 0..255
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  const int pair_base = g_off[e];     // 1..large
  const int hw = tid >> 4;      // 0..15 (16 rows/block)
  const int hlane = tid & 15;   // 0..15 (16 lanes/row -> 128B coalesced!)
  const int kInter_loc = kInter / tp_world;
  const int j_loc = blockIdx.x * 16 + hw;
  const int j = tp_rank * kInter_loc + j_loc;
  const float outer = (w13_amax[e] / (*w13_denom)) * 128.0f;

  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint2* wg = reinterpret_cast<const uint2*>(w13 + row_gate * kPackedCols);
  const uint2* wu = reinterpret_cast<const uint2*>(w13 + row_up * kPackedCols);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;
  const __half2 h2_prescale = __float2half2_rn(128.0f);

  auto write_swiglu = [&](int pair, float ag, float au) {
    ag = halfwarp_sum(ag) * outer;
    au = halfwarp_sum(au) * outer;
    if (hlane == 0) {
      const float gd = bf_to_f(f_to_bf(ag));
      const float ud = bf_to_f(f_to_bf(au));
      const float cap_g = tanhf(gd * 0.25f) * 4.0f;
      const float sig_g = 1.0f / (1.0f + expf(-gd));
      const float cap_u = tanhf(ud * 0.04f) * 25.0f;
      moe_inter[static_cast<size_t>(pair) * kInter_loc + j_loc] =
          f_to_bf(cap_g * sig_g * cap_u);
    }
  };

  for (int p_base = 0; p_base < cnt; p_base += 4) {
    const int tc = min(4, cnt - p_base);
    if (tid < tc) s_pairs[tid] = g_pairs[pair_base + p_base + tid];
    __syncthreads();

    const int total_vecs = tc * 288;
    for (int idx = tid; idx < total_vecs; idx += 256) {
      const int p = idx / 288;
      const int i = idx - p * 288;
      const int mi = s_pairs[p] >> 3;
      const uint4 vx = reinterpret_cast<const uint4*>(
          mlp_in + static_cast<size_t>(mi) * kH)[i];
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const float2 f0 = __bfloat1622float2(bx[0]);
      const float2 f1 = __bfloat1622float2(bx[1]);
      const float2 f2 = __bfloat1622float2(bx[2]);
      const float2 f3 = __bfloat1622float2(bx[3]);
      __half2 hx[4];
      hx[0] = __hmul2(__floats2half2_rn(f0.x, f2.x), h2_prescale);
      hx[1] = __hmul2(__floats2half2_rn(f0.y, f2.y), h2_prescale);
      hx[2] = __hmul2(__floats2half2_rn(f1.x, f3.x), h2_prescale);
      hx[3] = __hmul2(__floats2half2_rn(f1.y, f3.y), h2_prescale);
      s_x_u4[p][i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hx);
    }
    __syncthreads();

    if (tc == 1) {
      float ag0 = 0.0f, au0 = 0.0f;
#pragma unroll 3
      for (int iter = 0; iter < 9; ++iter) {
        const int b = hlane + iter * 16;
        const uint2 pg = moe_grouped_wload(wg + b, cnt > 4);
        const uint2 pu = moe_grouped_wload(wu + b, cnt > 4);
        const uint16_t sp = static_cast<uint16_t>(__ldg(sg + b)) |
                            (static_cast<uint16_t>(__ldg(su + b)) << 8);
        const float2 bsp = __half22float2(e4m3x2_to_half2(sp));
        const uint4 xq0 = s_x_u4[0][0][b], xq1 = s_x_u4[0][1][b];
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
        ag0 = fmaf(nvfp4_dot16_f32(pg.x, pg.y, hx0, hx1), bsp.x, ag0);
        au0 = fmaf(nvfp4_dot16_f32(pu.x, pu.y, hx0, hx1), bsp.y, au0);
      }
      write_swiglu(s_pairs[0], ag0, au0);
    } else if (tc == 2) {
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
#pragma unroll 1
      for (int iter = 0; iter < 9; ++iter) {
        const int b = hlane + iter * 16;
        const uint2 pg = moe_grouped_wload(wg + b, cnt > 4);
        const uint2 pu = moe_grouped_wload(wu + b, cnt > 4);
        const uint16_t sp = static_cast<uint16_t>(__ldg(sg + b)) |
                            (static_cast<uint16_t>(__ldg(su + b)) << 8);
        const float2 bsp = __half22float2(e4m3x2_to_half2(sp));
        const uint4 x00 = s_x_u4[0][0][b], x01 = s_x_u4[0][1][b];
        const uint4 x10 = s_x_u4[1][0][b], x11 = s_x_u4[1][1][b];
        __half2 w0[4], w1[4];
        nvfp4_decode8(pg.x, w0); nvfp4_decode8(pg.y, w1);
        ag0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&x00),
                               reinterpret_cast<const __half2*>(&x01)), bsp.x, ag0);
        ag1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&x10),
                               reinterpret_cast<const __half2*>(&x11)), bsp.x, ag1);
        nvfp4_decode8(pu.x, w0); nvfp4_decode8(pu.y, w1);
        au0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&x00),
                               reinterpret_cast<const __half2*>(&x01)), bsp.y, au0);
        au1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&x10),
                               reinterpret_cast<const __half2*>(&x11)), bsp.y, au1);
      }
      write_swiglu(s_pairs[0], ag0, au0);
      write_swiglu(s_pairs[1], ag1, au1);
    } else if (tc == 3) {
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
#pragma unroll 1
      for (int iter = 0; iter < 9; ++iter) {
        const int b = hlane + iter * 16;
        const uint2 pg = moe_grouped_wload(wg + b, cnt > 4);
        const uint2 pu = moe_grouped_wload(wu + b, cnt > 4);
        const uint16_t sp = static_cast<uint16_t>(__ldg(sg + b)) |
                            (static_cast<uint16_t>(__ldg(su + b)) << 8);
        const float2 bsp = __half22float2(e4m3x2_to_half2(sp));
        __half2 w0[4], w1[4];
        nvfp4_decode8(pg.x, w0); nvfp4_decode8(pg.y, w1);
        {
          const uint4 xq0 = s_x_u4[0][0][b], xq1 = s_x_u4[0][1][b];
          ag0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag0);
        }
        {
          const uint4 xq0 = s_x_u4[1][0][b], xq1 = s_x_u4[1][1][b];
          ag1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag1);
        }
        {
          const uint4 xq0 = s_x_u4[2][0][b], xq1 = s_x_u4[2][1][b];
          ag2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag2);
        }
        nvfp4_decode8(pu.x, w0); nvfp4_decode8(pu.y, w1);
        {
          const uint4 xq0 = s_x_u4[0][0][b], xq1 = s_x_u4[0][1][b];
          au0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au0);
        }
        {
          const uint4 xq0 = s_x_u4[1][0][b], xq1 = s_x_u4[1][1][b];
          au1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au1);
        }
        {
          const uint4 xq0 = s_x_u4[2][0][b], xq1 = s_x_u4[2][1][b];
          au2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au2);
        }
      }
      write_swiglu(s_pairs[0], ag0, au0);
      write_swiglu(s_pairs[1], ag1, au1);
      write_swiglu(s_pairs[2], ag2, au2);
    } else {
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
#pragma unroll 1
      for (int iter = 0; iter < 9; ++iter) {
        const int b = hlane + iter * 16;
        const uint2 pg = moe_grouped_wload(wg + b, cnt > 4);
        const uint2 pu = moe_grouped_wload(wu + b, cnt > 4);
        const uint16_t sp = static_cast<uint16_t>(__ldg(sg + b)) |
                            (static_cast<uint16_t>(__ldg(su + b)) << 8);
        const float2 bsp = __half22float2(e4m3x2_to_half2(sp));
        __half2 w0[4], w1[4];
        nvfp4_decode8(pg.x, w0); nvfp4_decode8(pg.y, w1);
        {
          const uint4 xq0 = s_x_u4[0][0][b], xq1 = s_x_u4[0][1][b];
          ag0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag0);
        }
        {
          const uint4 xq0 = s_x_u4[1][0][b], xq1 = s_x_u4[1][1][b];
          ag1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag1);
        }
        {
          const uint4 xq0 = s_x_u4[2][0][b], xq1 = s_x_u4[2][1][b];
          ag2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag2);
        }
        {
          const uint4 xq0 = s_x_u4[3][0][b], xq1 = s_x_u4[3][1][b];
          ag3 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.x, ag3);
        }
        nvfp4_decode8(pu.x, w0); nvfp4_decode8(pu.y, w1);
        {
          const uint4 xq0 = s_x_u4[0][0][b], xq1 = s_x_u4[0][1][b];
          au0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au0);
        }
        {
          const uint4 xq0 = s_x_u4[1][0][b], xq1 = s_x_u4[1][1][b];
          au1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au1);
        }
        {
          const uint4 xq0 = s_x_u4[2][0][b], xq1 = s_x_u4[2][1][b];
          au2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au2);
        }
        {
          const uint4 xq0 = s_x_u4[3][0][b], xq1 = s_x_u4[3][1][b];
          au3 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&xq0),
                                 reinterpret_cast<const __half2*>(&xq1)), bsp.y, au3);
        }
      }
      write_swiglu(s_pairs[0], ag0, au0);
      write_swiglu(s_pairs[1], ag1, au1);
      write_swiglu(s_pairs[2], ag2, au2);
      write_swiglu(s_pairs[3], ag3, au3);
    }
    if (p_base + 4 < cnt) __syncthreads();
  }
}

// Zero-Spill 4-Token-Tiled Expert-Grouped NVFP4 W2 (m >= 2; compact g_off layout for m > 8):
// Grid: dim3(72, min(m*8, 128)) x 256 threads (32 rows/block, 8 lanes/row).
// Streaming __ldcs on weights + __ldg on scales -> 6 blocks/SM occupancy!
__global__ void __launch_bounds__(256, 6) moe_w2_nvfp4_grouped_m8_kernel(
    const dev_bf16* __restrict__ moe_inter, const float* __restrict__ topk_w,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax, const float* __restrict__ w2_denom,
    float* __restrict__ partial, int tp_rank = 0, int tp_world = 1) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kPackedCols = 576;
  constexpr int kScaleCols = 72;

  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;

  __shared__ uint4 s_h_u4[4][2][72];  // 9,216 bytes
  __shared__ int s_pairs[4];
  __shared__ float s_rw[4];

  const int tid = threadIdx.x;  // 0..255
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  const int pair_base = g_off[e];
  const int qw = tid >> 3;      // 0..31 (32 rows/block)
  const int qlane = tid & 7;    // 0..7 (8 lanes/row -> 64B coalesced!)
  const int d = blockIdx.x * 32 + qw;
  const int kInter_loc = kInter / tp_world;
  const int sc_loc = kScaleCols / tp_world;
  const int b_base = tp_rank * sc_loc;
  const int vecs_per_tok = kInter_loc >> 3;
  const float outer = (w2_amax[e] / (*w2_denom)) * 128.0f;

  const size_t wrow = static_cast<size_t>(e) * kH + d;
  const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * kPackedCols);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;
  const __half2 h2_prescale = __float2half2_rn(128.0f);

  auto write_part = [&](int pair, float rw, float a) {
    a = qwarp_sum(a) * outer;
    if (qlane == 0) {
      partial[static_cast<size_t>(pair) * kH + d] =
          (tp_world == 1) ? (bf_to_f(f_to_bf(a)) * rw) : (a * rw);
    }
  };

  for (int p_base = 0; p_base < cnt; p_base += 4) {
    const int tc = min(4, cnt - p_base);
    if (tid < tc) {
      const int pair = g_pairs[pair_base + p_base + tid];
      s_pairs[tid] = pair;
      s_rw[tid] = topk_w[pair];
    }
    __syncthreads();

    const int total_vecs = tc * vecs_per_tok;
    for (int idx = tid; idx < total_vecs; idx += 256) {
      const int p = idx / vecs_per_tok;
      const int i = idx - p * vecs_per_tok;
      const uint4 vh = reinterpret_cast<const uint4*>(
          moe_inter + static_cast<size_t>(s_pairs[p]) * kInter_loc)[i];
      const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
      const float2 f0 = __bfloat1622float2(bh[0]);
      const float2 f1 = __bfloat1622float2(bh[1]);
      const float2 f2 = __bfloat1622float2(bh[2]);
      const float2 f3 = __bfloat1622float2(bh[3]);
      __half2 hh[4];
      hh[0] = __hmul2(__floats2half2_rn(f0.x, f2.x), h2_prescale);
      hh[1] = __hmul2(__floats2half2_rn(f0.y, f2.y), h2_prescale);
      hh[2] = __hmul2(__floats2half2_rn(f1.x, f3.x), h2_prescale);
      hh[3] = __hmul2(__floats2half2_rn(f1.y, f3.y), h2_prescale);
      s_h_u4[p][i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hh);
    }
    __syncthreads();

    if (tc == 1) {
      float a0 = 0.0f;
#pragma unroll 3
      for (int b_loc = qlane; b_loc < sc_loc; b_loc += 8) {
        const int b = b_base + b_loc;
        const uint2 pv = moe_grouped_wload(wp + b, cnt > 4);
        const float bs =
            __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
        const uint4 hq0 = s_h_u4[0][0][b_loc], hq1 = s_h_u4[0][1][b_loc];
        const __half2* hh0 = reinterpret_cast<const __half2*>(&hq0);
        const __half2* hh1 = reinterpret_cast<const __half2*>(&hq1);
        a0 = fmaf(nvfp4_dot16_f32(pv.x, pv.y, hh0, hh1), bs, a0);
      }
      write_part(s_pairs[0], s_rw[0], a0);
    } else if (tc == 2) {
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 3
      for (int b_loc = qlane; b_loc < sc_loc; b_loc += 8) {
        const int b = b_base + b_loc;
        const uint2 pv = moe_grouped_wload(wp + b, cnt > 4);
        const float bs =
            __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
        __half2 w0[4], w1[4];
        nvfp4_decode8(pv.x, w0); nvfp4_decode8(pv.y, w1);
        {
          const uint4 hq0 = s_h_u4[0][0][b_loc], hq1 = s_h_u4[0][1][b_loc];
          a0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a0);
        }
        {
          const uint4 hq0 = s_h_u4[1][0][b_loc], hq1 = s_h_u4[1][1][b_loc];
          a1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a1);
        }
      }
      write_part(s_pairs[0], s_rw[0], a0);
      write_part(s_pairs[1], s_rw[1], a1);
    } else if (tc == 3) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll 1
      for (int b_loc = qlane; b_loc < sc_loc; b_loc += 8) {
        const int b = b_base + b_loc;
        const uint2 pv = moe_grouped_wload(wp + b, cnt > 4);
        const float bs =
            __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
        __half2 w0[4], w1[4];
        nvfp4_decode8(pv.x, w0); nvfp4_decode8(pv.y, w1);
        {
          const uint4 hq0 = s_h_u4[0][0][b_loc], hq1 = s_h_u4[0][1][b_loc];
          a0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a0);
        }
        {
          const uint4 hq0 = s_h_u4[1][0][b_loc], hq1 = s_h_u4[1][1][b_loc];
          a1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a1);
        }
        {
          const uint4 hq0 = s_h_u4[2][0][b_loc], hq1 = s_h_u4[2][1][b_loc];
          a2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a2);
        }
      }
      write_part(s_pairs[0], s_rw[0], a0);
      write_part(s_pairs[1], s_rw[1], a1);
      write_part(s_pairs[2], s_rw[2], a2);
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
      for (int b_loc = qlane; b_loc < sc_loc; b_loc += 8) {
        const int b = b_base + b_loc;
        const uint2 pv = moe_grouped_wload(wp + b, cnt > 4);
        const float bs =
            __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(__ldg(sp + b)))).x;
        __half2 w0[4], w1[4];
        nvfp4_decode8(pv.x, w0); nvfp4_decode8(pv.y, w1);
        {
          const uint4 hq0 = s_h_u4[0][0][b_loc], hq1 = s_h_u4[0][1][b_loc];
          a0 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a0);
        }
        {
          const uint4 hq0 = s_h_u4[1][0][b_loc], hq1 = s_h_u4[1][1][b_loc];
          a1 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a1);
        }
        {
          const uint4 hq0 = s_h_u4[2][0][b_loc], hq1 = s_h_u4[2][1][b_loc];
          a2 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a2);
        }
        {
          const uint4 hq0 = s_h_u4[3][0][b_loc], hq1 = s_h_u4[3][1][b_loc];
          a3 = fmaf(dot8_h2_f32(w0, w1, reinterpret_cast<const __half2*>(&hq0),
                                reinterpret_cast<const __half2*>(&hq1)), bs, a3);
        }
      }
      write_part(s_pairs[0], s_rw[0], a0);
      write_part(s_pairs[1], s_rw[1], a1);
      write_part(s_pairs[2], s_rw[2], a2);
      write_part(s_pairs[3], s_rw[3], a3);
    }
    if (p_base + 4 < cnt) __syncthreads();
  }
}

// Zero-Spill 4-Token-Tiled Expert-Grouped MXFP8 W13 + SoftcappedSwiGLU (layers 20..23, m >= 2; compact g_off layout for m > 8).
__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_mxfp8_grouped_m8_kernel(
    const dev_bf16* __restrict__ mlp_in, const int* __restrict__ g_expert_id,
    const int* __restrict__ g_cnt, const int* __restrict__ g_off,
    const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq, const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ w13_scale, dev_bf16* __restrict__ moe_inter,
    int tp_rank = 0, int tp_world = 1) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 72;

  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;

  __shared__ uint4 s_x_u4[4][2][144];  // 18,432 bytes
  __shared__ int s_pairs[4];

  const int tid = threadIdx.x;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  const int pair_base = g_off[e];
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int kInter_loc = kInter / tp_world;
  const int j_loc = blockIdx.x * 16 + hw;
  const int j = tp_rank * kInter_loc + j_loc;

  const size_t row_gate = static_cast<size_t>(e) * (2 * kInter) + 2 * j;
  const size_t row_up = row_gate + 1;
  const uint4* wg = reinterpret_cast<const uint4*>(w13 + row_gate * kH);
  const uint4* wu = reinterpret_cast<const uint4*>(w13 + row_up * kH);
  const uint8_t* sg = w13_scale + row_gate * kScaleCols;
  const uint8_t* su = w13_scale + row_up * kScaleCols;
  const __half2 h2_zero = __float2half2_rn(0.0f);

  auto dot8_h2 = [&](const __half2* hx0, const __half2* hx1,
                     const __half2 w0, const __half2 w1, const __half2 w2v,
                     const __half2 w3, const __half2 w4, const __half2 w5,
                     const __half2 w6, const __half2 w7) {
    __half2 d = h2_zero;
    d = __hfma2(hx0[0], w0, d);
    d = __hfma2(hx0[1], w1, d);
    d = __hfma2(hx0[2], w2v, d);
    d = __hfma2(hx0[3], w3, d);
    d = __hfma2(hx1[0], w4, d);
    d = __hfma2(hx1[1], w5, d);
    d = __hfma2(hx1[2], w6, d);
    d = __hfma2(hx1[3], w7, d);
    const float2 f = __half22float2(d);
    return f.x + f.y;
  };
  auto write_swiglu = [&](int pair, float ag, float au) {
    ag = halfwarp_sum(ag);
    au = halfwarp_sum(au);
    if (hlane == 0) {
      const float gd = bf_to_f(f_to_bf(ag));
      const float ud = bf_to_f(f_to_bf(au));
      const float cap_g = tanhf(gd * 0.25f) * 4.0f;
      const float sig_g = 1.0f / (1.0f + expf(-gd));
      const float cap_u = tanhf(ud * 0.04f) * 25.0f;
      moe_inter[static_cast<size_t>(pair) * kInter_loc + j_loc] =
          f_to_bf(cap_g * sig_g * cap_u);
    }
  };

  for (int p_base = 0; p_base < cnt; p_base += 4) {
    const int tc = min(4, cnt - p_base);
    if (tid < tc) s_pairs[tid] = g_pairs[pair_base + p_base + tid];
    __syncthreads();

    const int total_vecs = tc * 288;
    for (int idx = tid; idx < total_vecs; idx += 256) {
      const int p = idx / 288;
      const int i = idx - p * 288;
      const int mi = s_pairs[p] >> 3;
      const uint4 vx = reinterpret_cast<const uint4*>(
          mlp_in + static_cast<size_t>(mi) * kH)[i];
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      __half2 hx[4];
      hx[0] = __float22half2_rn(__bfloat1622float2(bx[0]));
      hx[1] = __float22half2_rn(__bfloat1622float2(bx[1]));
      hx[2] = __float22half2_rn(__bfloat1622float2(bx[2]));
      hx[3] = __float22half2_rn(__bfloat1622float2(bx[3]));
      s_x_u4[p][i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hx);
    }
    __syncthreads();

    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;
#pragma unroll 3
    for (int iter = 0; iter < 9; ++iter) {
      const int v = hlane + iter * 16;
      const int b = v >> 1;
      const float bsg = decode_ue8m0_device(__ldg(sg + b));
      const float bsu = decode_ue8m0_device(__ldg(su + b));
      const uint4 pg = moe_grouped_wload(wg + v, cnt > 4);
      const uint4 pu = moe_grouped_wload(wu + v, cnt > 4);
      const __half2 gw0 = e4m3x2_to_half2(pg.x & 0xFFFFu);
      const __half2 gw1 = e4m3x2_to_half2(pg.x >> 16);
      const __half2 gw2 = e4m3x2_to_half2(pg.y & 0xFFFFu);
      const __half2 gw3 = e4m3x2_to_half2(pg.y >> 16);
      const __half2 gw4 = e4m3x2_to_half2(pg.z & 0xFFFFu);
      const __half2 gw5 = e4m3x2_to_half2(pg.z >> 16);
      const __half2 gw6 = e4m3x2_to_half2(pg.w & 0xFFFFu);
      const __half2 gw7 = e4m3x2_to_half2(pg.w >> 16);
      const __half2 uw0 = e4m3x2_to_half2(pu.x & 0xFFFFu);
      const __half2 uw1 = e4m3x2_to_half2(pu.x >> 16);
      const __half2 uw2 = e4m3x2_to_half2(pu.y & 0xFFFFu);
      const __half2 uw3 = e4m3x2_to_half2(pu.y >> 16);
      const __half2 uw4 = e4m3x2_to_half2(pu.z & 0xFFFFu);
      const __half2 uw5 = e4m3x2_to_half2(pu.z >> 16);
      const __half2 uw6 = e4m3x2_to_half2(pu.w & 0xFFFFu);
      const __half2 uw7 = e4m3x2_to_half2(pu.w >> 16);

      {
        const uint4 xq0 = s_x_u4[0][0][v], xq1 = s_x_u4[0][1][v];
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
        ag0 += dot8_h2(hx0, hx1, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7) * bsg;
        au0 += dot8_h2(hx0, hx1, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7) * bsu;
      }
      if (tc >= 2) {
        const uint4 xq0 = s_x_u4[1][0][v], xq1 = s_x_u4[1][1][v];
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
        ag1 += dot8_h2(hx0, hx1, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7) * bsg;
        au1 += dot8_h2(hx0, hx1, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7) * bsu;
      }
      if (tc >= 3) {
        const uint4 xq0 = s_x_u4[2][0][v], xq1 = s_x_u4[2][1][v];
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
        ag2 += dot8_h2(hx0, hx1, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7) * bsg;
        au2 += dot8_h2(hx0, hx1, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7) * bsu;
      }
      if (tc >= 4) {
        const uint4 xq0 = s_x_u4[3][0][v], xq1 = s_x_u4[3][1][v];
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xq0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xq1);
        ag3 += dot8_h2(hx0, hx1, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7) * bsg;
        au3 += dot8_h2(hx0, hx1, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7) * bsu;
      }
    }
    write_swiglu(s_pairs[0], ag0, au0);
    if (tc >= 2) write_swiglu(s_pairs[1], ag1, au1);
    if (tc >= 3) write_swiglu(s_pairs[2], ag2, au2);
    if (tc >= 4) write_swiglu(s_pairs[3], ag3, au3);
    if (p_base + 4 < cnt) __syncthreads();
  }
}

// Zero-Spill 4-Token-Tiled Expert-Grouped MXFP8 W2 (layers 20..23, m >= 2; compact g_off layout for m > 8).
__global__ void __launch_bounds__(256, 6) moe_w2_mxfp8_grouped_m8_kernel(
    const dev_bf16* __restrict__ moe_inter, const float* __restrict__ topk_w,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    float* __restrict__ partial, int tp_rank = 0, int tp_world = 1) {
  constexpr int kH = 2304;
  constexpr int kInter = 1152;
  constexpr int kScaleCols = 36;

  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;

  __shared__ uint4 s_h_u4[4][2][72];  // 9,216 bytes -> 100% occupancy!
  __shared__ int s_pairs[4];
  __shared__ float s_rw[4];

  const int tid = threadIdx.x;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  const int pair_base = g_off[e];
  const int qw = tid >> 3;
  const int qlane = tid & 7;
  const int d = blockIdx.x * 32 + qw;
  const int kInter_loc = kInter / tp_world;
  const int v_cnt = 72 / tp_world;
  const int v_base = tp_rank * v_cnt;
  const int vecs_per_tok = kInter_loc >> 3;

  const size_t wrow = static_cast<size_t>(e) * kH + d;
  const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * kInter);
  const uint8_t* sp = w2_scale + wrow * kScaleCols;
  const __half2 h2_zero = __float2half2_rn(0.0f);

  auto dot8_h2 = [&](const __half2* hh0, const __half2* hh1,
                     const __half2 w0, const __half2 w1, const __half2 w2v,
                     const __half2 w3, const __half2 w4, const __half2 w5,
                     const __half2 w6, const __half2 w7) {
    __half2 d0 = h2_zero;
    d0 = __hfma2(hh0[0], w0, d0);
    d0 = __hfma2(hh0[1], w1, d0);
    d0 = __hfma2(hh0[2], w2v, d0);
    d0 = __hfma2(hh0[3], w3, d0);
    d0 = __hfma2(hh1[0], w4, d0);
    d0 = __hfma2(hh1[1], w5, d0);
    d0 = __hfma2(hh1[2], w6, d0);
    d0 = __hfma2(hh1[3], w7, d0);
    const float2 fd = __half22float2(d0);
    return fd.x + fd.y;
  };
  auto write_part = [&](int pair, float rw, float a) {
    a = qwarp_sum(a);
    if (qlane == 0) {
      partial[static_cast<size_t>(pair) * kH + d] =
          (tp_world == 1) ? (bf_to_f(f_to_bf(a)) * rw) : (a * rw);
    }
  };

  for (int p_base = 0; p_base < cnt; p_base += 4) {
    const int tc = min(4, cnt - p_base);
    if (tid < tc) {
      const int pair = g_pairs[pair_base + p_base + tid];
      s_pairs[tid] = pair;
      s_rw[tid] = topk_w[pair];
    }
    __syncthreads();

    const int total_vecs = tc * vecs_per_tok;
    for (int idx = tid; idx < total_vecs; idx += 256) {
      const int p = idx / vecs_per_tok;
      const int i = idx - p * vecs_per_tok;
      const uint4 vh = reinterpret_cast<const uint4*>(
          moe_inter + static_cast<size_t>(s_pairs[p]) * kInter_loc)[i];
      const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
      __half2 hh[4];
      hh[0] = __float22half2_rn(__bfloat1622float2(bh[0]));
      hh[1] = __float22half2_rn(__bfloat1622float2(bh[1]));
      hh[2] = __float22half2_rn(__bfloat1622float2(bh[2]));
      hh[3] = __float22half2_rn(__bfloat1622float2(bh[3]));
      s_h_u4[p][i & 1][i >> 1] = *reinterpret_cast<const uint4*>(hh);
    }
    __syncthreads();

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 3
    for (int v_loc = qlane; v_loc < v_cnt; v_loc += 8) {
      const int v = v_base + v_loc;
      const int b = v >> 1;
      const float bs = decode_ue8m0_device(__ldg(sp + b));
      const uint4 pv = moe_grouped_wload(wp + v, cnt > 4);
      const __half2 w0 = e4m3x2_to_half2(pv.x & 0xFFFFu);
      const __half2 w1 = e4m3x2_to_half2(pv.x >> 16);
      const __half2 w2v = e4m3x2_to_half2(pv.y & 0xFFFFu);
      const __half2 w3 = e4m3x2_to_half2(pv.y >> 16);
      const __half2 w4 = e4m3x2_to_half2(pv.z & 0xFFFFu);
      const __half2 w5 = e4m3x2_to_half2(pv.z >> 16);
      const __half2 w6 = e4m3x2_to_half2(pv.w & 0xFFFFu);
      const __half2 w7 = e4m3x2_to_half2(pv.w >> 16);

      {
        const uint4 hq0 = s_h_u4[0][0][v_loc], hq1 = s_h_u4[0][1][v_loc];
        a0 += dot8_h2(reinterpret_cast<const __half2*>(&hq0),
                      reinterpret_cast<const __half2*>(&hq1), w0, w1, w2v, w3,
                      w4, w5, w6, w7) * bs;
      }
      if (tc >= 2) {
        const uint4 hq0 = s_h_u4[1][0][v_loc], hq1 = s_h_u4[1][1][v_loc];
        a1 += dot8_h2(reinterpret_cast<const __half2*>(&hq0),
                      reinterpret_cast<const __half2*>(&hq1), w0, w1, w2v, w3,
                      w4, w5, w6, w7) * bs;
      }
      if (tc >= 3) {
        const uint4 hq0 = s_h_u4[2][0][v_loc], hq1 = s_h_u4[2][1][v_loc];
        a2 += dot8_h2(reinterpret_cast<const __half2*>(&hq0),
                      reinterpret_cast<const __half2*>(&hq1), w0, w1, w2v, w3,
                      w4, w5, w6, w7) * bs;
      }
      if (tc >= 4) {
        const uint4 hq0 = s_h_u4[3][0][v_loc], hq1 = s_h_u4[3][1][v_loc];
        a3 += dot8_h2(reinterpret_cast<const __half2*>(&hq0),
                      reinterpret_cast<const __half2*>(&hq1), w0, w1, w2v, w3,
                      w4, w5, w6, w7) * bs;
      }
    }
    write_part(s_pairs[0], s_rw[0], a0);
    if (tc >= 2) write_part(s_pairs[1], s_rw[1], a1);
    if (tc >= 3) write_part(s_pairs[2], s_rw[2], a2);
    if (tc >= 4) write_part(s_pairs[3], s_rw[3], a3);
    if (p_base + 4 < cnt) __syncthreads();
  }
}

// Fused MoE top-8 reduce + post-MLP static_sconv4 (with optional state_snaps) + residual -> h_cur_out.
__global__ void moe_reduce_sconv_res_kernel(
    const float* __restrict__ partial, const dev_bf16* __restrict__ weight,
    float* __restrict__ conv_state, float* __restrict__ state_snaps,
    const float* __restrict__ residual_f32, dev_bf16* __restrict__ h_cur_out,
    int m, int H) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  const uint2 wpack = reinterpret_cast<const uint2*>(weight)[d];
  const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
  const float2 w01 = __bfloat1622float2(wb[0]);
  const float2 w23 = __bfloat1622float2(wb[1]);
  float4 st = reinterpret_cast<const float4*>(conv_state)[d];
  float s0 = st.x, s1 = st.y, s2 = st.z, s3 = st.w;
  const float inv_sqrt5 = rsqrtf(5.0f);
  for (int t = 0; t < m; ++t) {
    const float* base = partial + static_cast<size_t>(t) * 8 * H + d;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += base[static_cast<size_t>(k) * H];
    const float cur = bf_to_f(f_to_bf(sum));
    const float conv = w01.x * s1 + w01.y * s2 + w23.x * s3 + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * inv_sqrt5));
    s0 = s1;
    s1 = s2;
    s2 = s3;
    s3 = cur;
    if (state_snaps != nullptr) {
      reinterpret_cast<float4*>(state_snaps)[static_cast<size_t>(t) * H + d] =
          make_float4(s0, s1, s2, s3);
    }
    const size_t idx = static_cast<size_t>(t) * H + d;
    h_cur_out[idx] = f_to_bf(residual_f32[idx] + sc_out);
  }
  reinterpret_cast<float4*>(conv_state)[d] = make_float4(s0, s1, s2, s3);
}

// ---- MTP Kernels ----------------------------------------------------------

__global__ void mtp_mix_rmsnorm_kernel(const dev_bf16* __restrict__ taps,
                                       const dev_bf16* __restrict__ alpha_row,
                                       const dev_bf16* __restrict__ gamma,
                                       dev_bf16* __restrict__ out, int H,
                                       float eps) {
  const int n = blockIdx.x;
  const float a0 = bf_to_f(alpha_row[0]);
  const float a1 = bf_to_f(alpha_row[1]);
  const float a2 = bf_to_f(alpha_row[2]);
  const float a3 = bf_to_f(alpha_row[3]);
  const dev_bf16* tbase = taps + static_cast<size_t>(n) * 4 * H;
  __shared__ float shared[kBlock];
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    sq += m * m;
  }
  shared[threadIdx.x] = sq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float sc = rsqrtf(shared[0] / static_cast<float>(H) + eps);
  dev_bf16* yr = out + static_cast<size_t>(n) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    yr[i] = f_to_bf(m * sc * bf_to_f(gamma[i]));
  }
}

__global__ void rope_neox_kernel(dev_bf16* __restrict__ x, int heads,
                                 int head_dim, int start_pos, float theta) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const int half = head_dim / 2;
  const int i = threadIdx.x;
  if (i >= half) return;
  const float pos = static_cast<float>(start_pos + mi);
  const float freq =
      pos / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
  float s, c;
  sincosf(freq, &s, &c);
  dev_bf16* p = x + (static_cast<size_t>(mi) * heads + h) * head_dim;
  const float x1 = bf_to_f(p[i]);
  const float x2 = bf_to_f(p[i + half]);
  p[i] = f_to_bf(x1 * c - x2 * s);
  p[i + half] = f_to_bf(x2 * c + x1 * s);
}

// MTP bidirectional block attention: queries [m=8, 24, 128] attend to
// ctx_k/v [ctx_len, 8, 128] + self_k/v [m=8, 8, 128].
__global__ void mtp_block_attention_kernel(
    const dev_bf16* __restrict__ q, const dev_bf16* __restrict__ ctx_k,
    const dev_bf16* __restrict__ ctx_v, const dev_bf16* __restrict__ self_k,
    const dev_bf16* __restrict__ self_v, dev_bf16* __restrict__ out,
    const int* __restrict__ d_ctx_len, int m, bool is_sliding,
    int swa_window, int kv_ring_mask) {
  constexpr int kHeadDim = 128;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kWarps = 4;

  const int ctx_len = *d_ctx_len;
  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int total_kv = ctx_len + m;
  const int kv_start = is_sliding ? max(0, ctx_len - swa_window) : 0;

  __shared__ float s_q[kHeadDim];
  s_q[threadIdx.x] =
      bf_to_f(q[(static_cast<size_t>(mi) * kQHeads + h) * kHeadDim + threadIdx.x]);
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  const float q0 = s_q[lane];
  const float q1 = s_q[lane + 32];
  const float q2 = s_q[lane + 64];
  const float q3 = s_q[lane + 96];

  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = kv_start + warp_id; kp < total_kv; kp += kWarps) {
    const dev_bf16* kp_ptr;
    const dev_bf16* vp_ptr;
    if (kp < ctx_len) {
      const int phys_kp = (kv_ring_mask > 0) ? (kp & kv_ring_mask) : kp;
      const size_t base =
          (static_cast<size_t>(phys_kp) * kKVHeads + kv_h) * kHeadDim;
      kp_ptr = ctx_k + base;
      vp_ptr = ctx_v + base;
    } else {
      const size_t base =
          (static_cast<size_t>(kp - ctx_len) * kKVHeads + kv_h) * kHeadDim;
      kp_ptr = self_k + base;
      vp_ptr = self_v + base;
    }
    float dot = q0 * bf_to_f(kp_ptr[lane]) +
                q1 * bf_to_f(kp_ptr[lane + 32]) +
                q2 * bf_to_f(kp_ptr[lane + 64]) +
                q3 * bf_to_f(kp_ptr[lane + 96]);
    dot = warp_sum(dot);
    const float score = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);

    const float new_m = fmaxf(m_w, score);
    const float exp_old = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
    const float exp_cur = expf(score - new_m);
    l_w = l_w * exp_old + exp_cur;
    m_w = new_m;

    a0 = a0 * exp_old + exp_cur * bf_to_f(vp_ptr[lane]);
    a1 = a1 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 32]);
    a2 = a2 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 64]);
    a3 = a3 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 96]);
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][kHeadDim];
  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  s_acc[warp_id][lane] = a0;
  s_acc[warp_id][lane + 32] = a1;
  s_acc[warp_id][lane + 64] = a2;
  s_acc[warp_id][lane + 96] = a3;
  __syncthreads();

  float g_m = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, s_m[w]);
  float g_l = 0.0f;
  float w_scale[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    w_scale[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - g_m);
    g_l += s_l[w] * w_scale[w];
  }
  const float inv_l = 1.0f / g_l;
  const int d = threadIdx.x;
  float val = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) val += s_acc[w][d] * w_scale[w];
  out[(static_cast<size_t>(mi) * kQHeads + h) * kHeadDim + d] =
      f_to_bf(val * inv_l);
}

// Markov RNN single step: 256 blocks (one per r in 0..R-1), 128 threads.
// Double-buffered state_in -> state_out to avoid inter-block data races.

// Vectorized zero-sync Markov RNN step reading prev_id from device pointer *d_prev_id.
// Uses uint4 loads (8 BF16s/iter) -> ~6x faster than scalar loop!
__global__ void markov_rnn_step_devid_kernel(
    const dev_bf16* __restrict__ state_in, dev_bf16* __restrict__ state_out,
    const int* __restrict__ d_prev_id, const dev_bf16* __restrict__ markov_w1,
    const dev_bf16* __restrict__ hstep, const dev_bf16* __restrict__ f_rnn,
    const dev_bf16* __restrict__ rnn_w, const dev_bf16* __restrict__ rnn_b,
    dev_bf16* __restrict__ latent_out, int R, int H) {
  const int r = blockIdx.x;
  if (r >= R) return;
  const int prev_id = *d_prev_id;
  const int in_dim = 2 * R + 2 * H;  // 5120
  const int v_r = R >> 3;            // 32
  const int v_h = H >> 3;            // 288
  const int v_in = in_dim >> 3;      // 640
  const uint4* s_v = reinterpret_cast<const uint4*>(state_in);
  const uint4* e_v =
      reinterpret_cast<const uint4*>(markov_w1 + static_cast<size_t>(prev_id) * R);
  const uint4* h_v = reinterpret_cast<const uint4*>(hstep);
  const uint4* f_v = reinterpret_cast<const uint4*>(f_rnn);
  const uint4* wg =
      reinterpret_cast<const uint4*>(rnn_w + static_cast<size_t>(r) * in_dim);
  const uint4* wc = reinterpret_cast<const uint4*>(
      rnn_w + static_cast<size_t>(R + r) * in_dim);
  const uint4* wo = reinterpret_cast<const uint4*>(
      rnn_w + static_cast<size_t>(2 * R + r) * in_dim);

  float ag = 0.0f, ac = 0.0f, ao = 0.0f;
  for (int i = threadIdx.x; i < v_in; i += 128) {
    uint4 vx;
    if (i < v_r) {
      vx = s_v[i];
    } else if (i < 2 * v_r) {
      vx = e_v[i - v_r];
    } else if (i < 2 * v_r + v_h) {
      vx = h_v[i - 2 * v_r];
    } else {
      vx = f_v[i - 2 * v_r - v_h];
    }
    const uint4 vwg = wg[i];
    const uint4 vwc = wc[i];
    const uint4 vwo = wo[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vwg);
    const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vwc);
    const __nv_bfloat162* bo = reinterpret_cast<const __nv_bfloat162*>(&vwo);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fg = __bfloat1622float2(bg[j]);
      const float2 fc = __bfloat1622float2(bc[j]);
      const float2 fo = __bfloat1622float2(bo[j]);
      ag += fx.x * fg.x + fx.y * fg.y;
      ac += fx.x * fc.x + fx.y * fc.y;
      ao += fx.x * fo.x + fx.y * fo.y;
    }
  }
  ag = warp_sum(ag);
  ac = warp_sum(ac);
  ao = warp_sum(ao);
  __shared__ float sg[4], sc[4], so[4];
  if ((threadIdx.x & 31) == 0) {
    sg[threadIdx.x >> 5] = ag;
    sc[threadIdx.x >> 5] = ac;
    so[threadIdx.x >> 5] = ao;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float g_raw = sg[0] + sg[1] + sg[2] + sg[3] + bf_to_f(rnn_b[r]);
    const float c_raw = sc[0] + sc[1] + sc[2] + sc[3] + bf_to_f(rnn_b[R + r]);
    const float o_raw =
        so[0] + so[1] + so[2] + so[3] + bf_to_f(rnn_b[2 * R + r]);
    const float g = bf_to_f(f_to_bf(1.0f / (1.0f + expf(-g_raw))));
    const float kept = bf_to_f(f_to_bf(g * bf_to_f(state_in[r])));
    const float omg = bf_to_f(f_to_bf(1.0f - g));
    const float cand = bf_to_f(f_to_bf(tanhf(c_raw)));
    const float blend = bf_to_f(f_to_bf(omg * cand));
    state_out[r] = f_to_bf(kept + blend);
    latent_out[r] = f_to_bf(tanhf(o_raw));
  }
}

// Fused w_fold [V, R=256] GEMV + bfold + z_base + softcap30 (4 rows/warp -> 4x latent reuse!).
__global__ void markov_wfold_combine_softcap_kernel(
    const dev_bf16* __restrict__ latent, const dev_bf16* __restrict__ w_fold,
    const dev_bf16* __restrict__ z_base, const dev_bf16* __restrict__ bfold,
    float* __restrict__ logits_out, int R, int V, float cap) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_base = (blockIdx.x * 4 + warp_id) * 4;
  if (v_base >= V) return;

  // R == 256 -> 32 uint4s = 1 uint4 per lane! Load latent ONCE into registers for all 4 rows!
  const uint4 vx = reinterpret_cast<const uint4*>(latent)[lane];
  const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
  const float2 fx0 = __bfloat1622float2(bx[0]);
  const float2 fx1 = __bfloat1622float2(bx[1]);
  const float2 fx2 = __bfloat1622float2(bx[2]);
  const float2 fx3 = __bfloat1622float2(bx[3]);

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int v = v_base + r;
    if (v >= V) break;
    const uint4 vw =
        reinterpret_cast<const uint4*>(w_fold + static_cast<size_t>(v) * R)[lane];
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const float2 fw0 = __bfloat1622float2(bw[0]);
    const float2 fw1 = __bfloat1622float2(bw[1]);
    const float2 fw2 = __bfloat1622float2(bw[2]);
    const float2 fw3 = __bfloat1622float2(bw[3]);
    float acc = fx0.x * fw0.x + fx0.y * fw0.y + fx1.x * fw1.x + fx1.y * fw1.y +
                fx2.x * fw2.x + fx2.y * fw2.y + fx3.x * fw3.x + fx3.y * fw3.y;
    acc = warp_sum(acc);
    if (lane == 0) {
      const float bias_raw = bf_to_f(f_to_bf(acc));
      const float bias = bf_to_f(f_to_bf(bf_to_f(bfold[v]) + bias_raw));
      const float sum_bf = bf_to_f(f_to_bf(bf_to_f(z_base[v]) + bias));
      logits_out[v] = bf_to_f(f_to_bf(cap * tanhf(sum_bf / cap)));
    }
  }
}

// Single-launch restore of all 48 slots' conv states from MTP snapshot snap_idx (replaces 192 D2D memcpys!).
__global__ void restore_conv_snaps_kernel(
    float4* __restrict__ conv_k, const float4* __restrict__ conv_k_snap,
    float4* __restrict__ conv_v, const float4* __restrict__ conv_v_snap,
    float4* __restrict__ conv_attn, const float4* __restrict__ conv_attn_snap,
    float4* __restrict__ conv_mlp, const float4* __restrict__ conv_mlp_snap,
    int block_size, int snap_idx, int kv_width, int hidden,
    const int* __restrict__ d_commit_len) {
  if (d_commit_len != nullptr) {
    const int commit_len = *d_commit_len;
    if (commit_len >= block_size) return;
    snap_idx = commit_len - 1;
  }
  const int s = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t snap_slot = static_cast<size_t>(s) * block_size + snap_idx;
  if (idx < kv_width) {
    conv_k[static_cast<size_t>(s) * kv_width + idx] =
        conv_k_snap[snap_slot * kv_width + idx];
  } else if (idx < 2 * kv_width) {
    const int c = idx - kv_width;
    conv_v[static_cast<size_t>(s) * kv_width + c] =
        conv_v_snap[snap_slot * kv_width + c];
  } else if (idx < 2 * kv_width + hidden) {
    const int c = idx - 2 * kv_width;
    conv_attn[static_cast<size_t>(s) * hidden + c] =
        conv_attn_snap[snap_slot * hidden + c];
  } else if (idx < 2 * kv_width + 2 * hidden) {
    const int c = idx - 2 * kv_width - hidden;
    conv_mlp[static_cast<size_t>(s) * hidden + c] =
        conv_mlp_snap[snap_slot * hidden + c];
  }
}

}  // namespace

// ---- Launchers ------------------------------------------------------------

void set_hot_decode_table(const HotDecodeTable* table) noexcept {
  g_hot_decode_table.store(table, std::memory_order_release);
}

void launch_embed_norm(const int* ids, const dev_bf16* embed,
                       const dev_bf16* gamma, dev_bf16* out, int m, int n,
                       cudaStream_t st, float eps) {
  embed_norm_kernel<<<m, kBlock, 0, st>>>(ids, embed, gamma, out, n, eps);
}

void launch_scatter_embeddings_bf16(const dev_bf16* src_embeds,
                                    const int* positions, dev_bf16* dst,
                                    int num_tokens, int n, cudaStream_t st) {
  if (num_tokens <= 0) return;
  scatter_embeddings_bf16_kernel<<<num_tokens, kBlock, 0, st>>>(
      src_embeds, positions, dst, n);
}

void launch_rmsnorm(const dev_bf16* x, const dev_bf16* gamma, dev_bf16* y,
                    int m, int n, cudaStream_t st, float eps) {
  rmsnorm_kernel<<<m, kBlock, 0, st>>>(x, gamma, y, n, eps);
}

void launch_rmsnorm_f32_to_bf16(const float* x, const dev_bf16* gamma,
                                dev_bf16* y, int m, int n, cudaStream_t st,
                                float eps) {
  const int threads = (n == 2304) ? 288 : kBlock;
  rmsnorm_f32_to_bf16_kernel<<<m, threads, 0, st>>>(x, gamma, y, n, eps);
}

void launch_head_rmsnorm(const dev_bf16* x, dev_bf16* out, int total_rows,
                         int d, cudaStream_t st, float eps) {
  const int thr = (d <= 128) ? 128 : kBlock;
  head_rmsnorm_kernel<<<total_rows, thr, 0, st>>>(x, out, d, eps);
}

void launch_head_rmsnorm_weighted(const dev_bf16* x, const dev_bf16* gamma,
                                  dev_bf16* out, int total_rows, int d,
                                  cudaStream_t st, float eps) {
  const int thr = (d <= 128) ? 128 : kBlock;
  head_rmsnorm_weighted_kernel<<<total_rows, thr, 0, st>>>(x, gamma, out, d,
                                                           eps);
}

void launch_gemv_bf16(const dev_bf16* x, const dev_bf16* w, dev_bf16* out,
                      int m, int in_n, int out_n, cudaStream_t st) {
  if (m == 1 && (in_n & 7) == 0) {
    if (out_n >= 512) {
      gemv_bf16_vec8_warp_kernel<false>
          <<<(out_n + 3) / 4, 128, 0, st>>>(x, w, out, in_n, out_n);
    } else {
      gemv_bf16_vec8_block_kernel<false>
          <<<out_n, 128, 0, st>>>(x, w, out, in_n);
    }
    return;
  }
  const dim3 grid((out_n + kBlock - 1) / kBlock, m);
  gemv_bf16_generic_kernel<false><<<grid, kBlock, 0, st>>>(x, w, out, in_n, out_n);
}

void launch_gemv_bf16_f32out(const dev_bf16* x, const dev_bf16* w, float* out,
                             int m, int in_n, int out_n, cudaStream_t st) {
  if (m == 1 && (in_n & 7) == 0) {
    if (out_n >= 512) {
      gemv_bf16_vec8_warp_kernel<true>
          <<<(out_n + 3) / 4, 128, 0, st>>>(x, w, out, in_n, out_n);
    } else {
      gemv_bf16_vec8_block_kernel<true>
          <<<out_n, 128, 0, st>>>(x, w, out, in_n);
    }
    return;
  }
  const dim3 grid((out_n + kBlock - 1) / kBlock, m);
  gemv_bf16_generic_kernel<true><<<grid, kBlock, 0, st>>>(x, w, out, in_n, out_n);
}

void launch_linear_bf16(cublasHandle_t cublas, const dev_bf16* x,
                        const dev_bf16* w, dev_bf16* out, int m, int in_n,
                        int out_n, cudaStream_t st) {
  if (m == 1) {
    launch_gemv_bf16(x, w, out, 1, in_n, out_n, st);
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  INK_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_n, m, in_n, &alpha, w, CUDA_R_16BF,
      in_n, x, CUDA_R_16BF, in_n, &beta, out, CUDA_R_16BF, out_n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void launch_linear_bf16_f32out(cublasHandle_t cublas, const dev_bf16* x,
                               const dev_bf16* w, float* out, int m, int in_n,
                               int out_n, cudaStream_t st) {
  if (m == 1) {
    launch_gemv_bf16_f32out(x, w, out, 1, in_n, out_n, st);
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  INK_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_n, m, in_n, &alpha, w, CUDA_R_16BF,
      in_n, x, CUDA_R_16BF, in_n, &beta, out, CUDA_R_32F, out_n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void launch_bf16_to_f32(const dev_bf16* x, float* out, int n, cudaStream_t st) {
  bf16_to_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(x, out, n);
}

void launch_add_bf16_to_f32(const dev_bf16* a, const dev_bf16* b, float* out,
                            int n, cudaStream_t st) {
  add_bf16_to_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(a, b,
                                                                       out, n);
}

void launch_add_f32_bf16_to_bf16(const float* a, const dev_bf16* b,
                                 dev_bf16* out, int n, cudaStream_t st) {
  add_f32_bf16_to_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      a, b, out, n);
}

void launch_add_bf16(const dev_bf16* a, const dev_bf16* b, dev_bf16* out,
                     int n, cudaStream_t st) {
  add_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(a, b, out, n);
}

void launch_silu_mul_bf16(const dev_bf16* gate, const dev_bf16* up,
                          dev_bf16* out, int n, cudaStream_t st) {
  silu_mul_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(gate, up,
                                                                     out, n);
}

void launch_softcap_f32(float* x, int n, float cap, cudaStream_t st) {
  softcap_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(x, n, cap);
}

void launch_argmax_f32_batched(const float* logits, float* part_val,
                               int* part_idx, int* out_idx, int batch_m, int n,
                               cudaStream_t st) {
  constexpr int kArgBlocks = 256;
  dim3 g1(kArgBlocks, batch_m);
  argmax_f32_stage1_kernel<<<g1, 256, 0, st>>>(logits, part_val, part_idx, n);
  argmax_reduce_stage2_kernel<<<batch_m, 256, 0, st>>>(part_val, part_idx,
                                                       out_idx, kArgBlocks);
}

void launch_unembed_softcap_argmax_m1(
    const dev_bf16* h, const dev_bf16* unembed_w, float* logits_out,
    float* partial_val, int* partial_idx, int* out_idx, int H, int V,
    float cap, int num_sms, cudaStream_t st) {
  const int nblocks = std::min(std::max(num_sms * 8, 256), 1024);
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->unembed_softcap_m1 != nullptr) {
    void* params[] = {const_cast<dev_bf16**>(&h),
                      const_cast<dev_bf16**>(&unembed_w), &logits_out,
                      &partial_val, &partial_idx, &H, &V, &cap};
    std::string err;
    if (!HotCubinModule::launch(ht->unembed_softcap_m1,
                                static_cast<uint32_t>(nblocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(st), params, &err)) {
      throw std::runtime_error("hot unembed_softcap_m1 launch failed: " + err);
    }
  } else {
    unembed_softcap_m1_kernel<<<nblocks, 128, 0, st>>>(
        h, unembed_w, logits_out, partial_val, partial_idx, H, V, cap);
  }
  argmax_reduce_stage2_kernel<<<1, 256, 0, st>>>(partial_val, partial_idx,
                                                 out_idx, nblocks);
}

void launch_quantize_bf16_to_fp8_rowwise(const dev_bf16* src, uint8_t* dst_fp8,
                                         float* dst_scale, int rows, int cols,
                                         cudaStream_t st) {
  quantize_bf16_to_fp8_rowwise_kernel<<<rows, 256, 0, st>>>(
      src, dst_fp8, dst_scale, rows, cols);
}

void launch_quantize_bf16_to_u8_rowwise(const dev_bf16* src, uint8_t* dst_u8,
                                        float* dst_scale, int rows, int cols,
                                        cudaStream_t st) {
  quantize_bf16_to_u8_rowwise_kernel<<<rows, 256, 0, st>>>(
      src, dst_u8, dst_scale, rows, cols);
}

void launch_dequant_u8_rowwise_to_bf16(const uint8_t* src_u8,
                                       const float* src_scale, dev_bf16* dst,
                                       int rows, int cols, cudaStream_t st) {
  const int total_vec = rows * (cols >> 3);
  dequant_u8_rowwise_to_bf16_kernel<<<(total_vec + 255) / 256, 256, 0, st>>>(
      src_u8, src_scale, dst, rows, cols);
}

void launch_unembed_softcap_argmax_fp8_m1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int* out_idx,
    int H, int V, float cap, int num_sms, cudaStream_t st) {
  const int nblocks = std::min(std::max(num_sms * 16, 256), 1248);
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->unembed_softcap_fp8_m1 != nullptr) {
    void* params[] = {const_cast<dev_bf16**>(&h),
                      const_cast<uint8_t**>(&unembed_fp8),
                      const_cast<float**>(&unembed_scale), &logits_out,
                      &partial_val, &partial_idx, &H, &V, &cap};
    std::string err;
    if (!HotCubinModule::launch(ht->unembed_softcap_fp8_m1,
                                static_cast<uint32_t>(nblocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(st), params, &err)) {
      throw std::runtime_error("hot unembed_softcap_fp8_m1 launch failed: " +
                               err);
    }
  } else {
    unembed_softcap_fp8_m1_kernel<<<nblocks, 128, 0, st>>>(
        h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx, H,
        V, cap);
  }
  argmax_reduce_stage2_kernel<<<1, 256, 0, st>>>(partial_val, partial_idx,
                                                 out_idx, nblocks);
}

int launch_unembed_softcap_fp8_m1_stage1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int H, int V,
    float cap, int num_sms, cudaStream_t st) {
  const int nblocks = std::min(std::max(num_sms * 16, 256), 1248);
  unembed_softcap_fp8_m1_kernel<<<nblocks, 128, 0, st>>>(
      h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx, H,
      V, cap);
  return nblocks;
}

void launch_unembed_softcap_argmax_fp8_batched(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int* out_idx,
    int m, int H, int V, float cap, cudaStream_t st) {
  constexpr int kArgBlocks = 256;
  switch (m) {
    case 2:
      unembed_softcap_fp8_batched_kernel<2><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 3:
      unembed_softcap_fp8_batched_kernel<3><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 4:
      unembed_softcap_fp8_batched_kernel<4><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 5:
      unembed_softcap_fp8_batched_kernel<5><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 6:
      unembed_softcap_fp8_batched_kernel<6><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 7:
      unembed_softcap_fp8_batched_kernel<7><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 8:
      unembed_softcap_fp8_batched_kernel<8><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    default:
      throw std::invalid_argument("unembed_softcap_fp8_batched expects 2<=m<=8");
  }
  argmax_reduce_stage2_kernel<<<m, 256, 0, st>>>(partial_val, partial_idx,
                                                 out_idx, kArgBlocks);
}

int launch_unembed_softcap_fp8_batched_stage1(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    float* logits_out, float* partial_val, int* partial_idx, int m, int H,
    int V, float cap, cudaStream_t st) {
  constexpr int kArgBlocks = 256;
  switch (m) {
    case 2:
      unembed_softcap_fp8_batched_kernel<2><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 3:
      unembed_softcap_fp8_batched_kernel<3><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 4:
      unembed_softcap_fp8_batched_kernel<4><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 5:
      unembed_softcap_fp8_batched_kernel<5><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 6:
      unembed_softcap_fp8_batched_kernel<6><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 7:
      unembed_softcap_fp8_batched_kernel<7><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    case 8:
      unembed_softcap_fp8_batched_kernel<8><<<kArgBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, logits_out, partial_val, partial_idx,
          H, V, cap);
      break;
    default:
      throw std::invalid_argument("unembed_softcap_fp8_batched_stage1 expects 2<=m<=8");
  }
  return kArgBlocks;
}

void launch_unembed_fp8_bf16out_batched(
    const dev_bf16* h, const uint8_t* unembed_fp8, const float* unembed_scale,
    dev_bf16* out_bf16, int m, int H, int V, cudaStream_t st) {
  constexpr int kBlocks = 312;  // 4 blocks/SM on 78-SM H20, 8 warps/block!
  switch (m) {
    case 1:
      unembed_fp8_bf16out_mma_kernel<1><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 2:
      unembed_fp8_bf16out_mma_kernel<2><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 3:
      unembed_fp8_bf16out_mma_kernel<3><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 4:
      unembed_fp8_bf16out_mma_kernel<4><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 5:
      unembed_fp8_bf16out_mma_kernel<5><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 6:
      unembed_fp8_bf16out_mma_kernel<6><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 7:
      unembed_fp8_bf16out_mma_kernel<7><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    case 8:
      unembed_fp8_bf16out_mma_kernel<8><<<kBlocks, 256, 0, st>>>(
          h, unembed_fp8, unembed_scale, out_bf16, H, V);
      break;
    default:
      throw std::invalid_argument("launch_unembed_fp8_bf16out_batched expects 1<=m<=8");
  }
}

void launch_linear_fp8_m8(const dev_bf16* x, const uint8_t* w_fp8,
                          const float* w_scale, dev_bf16* out, int m, int in_n,
                          int out_n, cudaStream_t st) {
  // 8-warp Intra-Block Split-K per 16 output rows (192 blocks for 3072, 144 for 2304).
  constexpr int kSplitK = 8;
  const int blocks = (out_n + 15) / 16;
  switch (m) {
    case 1:
      linear_fp8_m_kernel<1><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 2:
      linear_fp8_m_kernel<2><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 3:
      linear_fp8_m_kernel<3><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 4:
      linear_fp8_m_kernel<4><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 5:
      linear_fp8_m_kernel<5><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 6:
      linear_fp8_m_kernel<6><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 7:
      linear_fp8_m_kernel<7><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    case 8:
      linear_fp8_m_kernel<8><<<blocks, kSplitK * 32, 0, st>>>(
          x, w_fp8, w_scale, out, in_n, out_n);
      break;
    default:
      throw std::invalid_argument("launch_linear_fp8_m8 expects 1<=m<=8");
  }
}

void launch_fused_qkv_gate_rel_fp8_m8(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    dev_bf16* q_out, dev_bf16* k_out, dev_bf16* v_out, dev_bf16* gate_out,
    dev_bf16* rel_out, int m, cudaStream_t st) {
  constexpr int kBlocks = 8576 / 16;  // 536 blocks x 4 warps = 2144 warps!
  switch (m) {
    case 2:
      fused_qkv_gate_rel_fp8_m_kernel<2><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 3:
      fused_qkv_gate_rel_fp8_m_kernel<3><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 4:
      fused_qkv_gate_rel_fp8_m_kernel<4><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 5:
      fused_qkv_gate_rel_fp8_m_kernel<5><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 6:
      fused_qkv_gate_rel_fp8_m_kernel<6><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 7:
      fused_qkv_gate_rel_fp8_m_kernel<7><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    case 8:
      fused_qkv_gate_rel_fp8_m_kernel<8><<<kBlocks, 128, 0, st>>>(
          q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel,
          q_out, k_out, v_out, gate_out, rel_out);
      break;
    default:
      throw std::invalid_argument("launch_fused_qkv_gate_rel_fp8_m8 expects 2<=m<=8");
  }
}

void launch_fused_qkv_gate_rel_sink_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const dev_bf16* wq, const dev_bf16* wk, const dev_bf16* wv,
    const dev_bf16* wgate, const dev_bf16* wrel, const dev_bf16* wsink,
    const dev_bf16* k_sconv_proj, const dev_bf16* v_sconv_proj,
    dev_bf16* q_out, dev_bf16* k_out, dev_bf16* v_out, dev_bf16* gate_out,
    dev_bf16* rel_out, dev_bf16* sink_out, dev_bf16* dyn_wk_out,
    dev_bf16* dyn_wv_out, bool is_full, cudaStream_t st) {
  int total_rows = is_full ? 8664 : 8600;
  const int blocks = (total_rows + 3) / 4;
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->fused_qkv_gate_rel_sink_m1 != nullptr) {
    void* params[] = {
        const_cast<dev_bf16**>(&q_in), const_cast<dev_bf16**>(&k_in),
        const_cast<dev_bf16**>(&v_in), const_cast<dev_bf16**>(&wq),
        const_cast<dev_bf16**>(&wk), const_cast<dev_bf16**>(&wv),
        const_cast<dev_bf16**>(&wgate), const_cast<dev_bf16**>(&wrel),
        const_cast<dev_bf16**>(&wsink), const_cast<dev_bf16**>(&k_sconv_proj),
        const_cast<dev_bf16**>(&v_sconv_proj), &q_out, &k_out, &v_out,
        &gate_out, &rel_out, &sink_out, &dyn_wk_out, &dyn_wv_out, &total_rows};
    std::string err;
    if (!HotCubinModule::launch(ht->fused_qkv_gate_rel_sink_m1,
                                static_cast<uint32_t>(blocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(st), params, &err)) {
      throw std::runtime_error("hot fused_qkv_gate_rel_sink_m1 failed: " + err);
    }
    return;
  }
  fused_qkv_gate_rel_sink_m1_kernel<<<blocks, 128, 0, st>>>(
      q_in, k_in, v_in, wq, wk, wv, wgate, wrel, wsink, k_sconv_proj,
      v_sconv_proj, q_out, k_out, v_out, gate_out, rel_out, sink_out,
      dyn_wk_out, dyn_wv_out, total_rows);
}

void launch_fused_qkv_gate_rel_sink_fp8_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const dev_bf16* wsink, const dev_bf16* k_sconv_proj,
    const dev_bf16* v_sconv_proj, dev_bf16* q_out, dev_bf16* k_out,
    dev_bf16* v_out, dev_bf16* gate_out, dev_bf16* rel_out, dev_bf16* sink_out,
    dev_bf16* dyn_wk_out, dev_bf16* dyn_wv_out, bool is_full, cudaStream_t st) {
  int total_rows = is_full ? 8664 : 8600;
  // Decode (!is_full) uses 536 W8 row-blocks + 3 fast 32-lane sink blocks.
  // Full/prefill keeps the legacy ceil(total_rows/16) geometry.
  const int blocks = is_full ? (total_rows + 15) / 16 : 539;
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->fused_qkv_gate_rel_sink_fp8_m1 != nullptr) {
    void* params[] = {
        const_cast<dev_bf16**>(&q_in), const_cast<dev_bf16**>(&k_in),
        const_cast<dev_bf16**>(&v_in), const_cast<uint8_t**>(&wq),
        const_cast<float**>(&sq), const_cast<uint8_t**>(&wk),
        const_cast<float**>(&sk), const_cast<uint8_t**>(&wv),
        const_cast<float**>(&sv), const_cast<uint8_t**>(&wgate),
        const_cast<float**>(&sgate), const_cast<uint8_t**>(&wrel),
        const_cast<float**>(&srel), const_cast<dev_bf16**>(&wsink),
        const_cast<dev_bf16**>(&k_sconv_proj),
        const_cast<dev_bf16**>(&v_sconv_proj), &q_out, &k_out, &v_out,
        &gate_out, &rel_out, &sink_out, &dyn_wk_out, &dyn_wv_out, &total_rows};
    std::string err;
    if (!HotCubinModule::launch(ht->fused_qkv_gate_rel_sink_fp8_m1,
                                static_cast<uint32_t>(blocks), 1, 1, 256, 1, 1,
                                0, static_cast<void*>(st), params, &err)) {
      throw std::runtime_error("hot fused_qkv_gate_rel_sink_fp8_m1 failed: " +
                               err);
    }
    return;
  }
  fused_qkv_gate_rel_sink_fp8_m1_kernel<<<blocks, 256, 0, st>>>(
      q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel, wsink,
      k_sconv_proj, v_sconv_proj, q_out, k_out, v_out, gate_out, rel_out,
      sink_out, dyn_wk_out, dyn_wv_out, total_rows);
}

void launch_fused_qkv_gate_rel_sink_fp8_tp_m1(
    const dev_bf16* q_in, const dev_bf16* k_in, const dev_bf16* v_in,
    const uint8_t* wq, const float* sq, const uint8_t* wk, const float* sk,
    const uint8_t* wv, const float* sv, const uint8_t* wgate,
    const float* sgate, const uint8_t* wrel, const float* srel,
    const dev_bf16* wsink, const dev_bf16* k_sconv_proj,
    const dev_bf16* v_sconv_proj, dev_bf16* q_out, dev_bf16* k_out,
    dev_bf16* v_out, dev_bf16* gate_out, dev_bf16* rel_out, dev_bf16* sink_out,
    dev_bf16* dyn_wk_out, dev_bf16* dyn_wv_out, bool is_full, int q_heads,
    int kv_heads, cudaStream_t st) {
  const int main_rows = 2 * q_heads * 128 + 2 * kv_heads * 128 + q_heads * 16;
  const int total_rows =
      main_rows + q_heads + (is_full ? (2 * kv_heads * 4) : 0);
  const int blocks = (total_rows + 15) / 16;
  fused_qkv_gate_rel_sink_fp8_tp_m1_kernel<<<blocks, 256, 0, st>>>(
      q_in, k_in, v_in, wq, sq, wk, sk, wv, sv, wgate, sgate, wrel, srel, wsink,
      k_sconv_proj, v_sconv_proj, q_out, k_out, v_out, gate_out, rel_out,
      sink_out, dyn_wk_out, dyn_wv_out, q_heads, kv_heads, is_full);
}

void launch_fused_qkv_rel_post_kvwrite_m1(
    dev_bf16* q_buf, const dev_bf16* q_clip_scale,
    const dev_bf16* k_buf, const dev_bf16* k_sconv, const dev_bf16* dyn_wk,
    float* conv_k, dev_bf16* k_pool,
    const dev_bf16* v_buf, const dev_bf16* v_sconv, const dev_bf16* dyn_wv,
    float* conv_v, dev_bf16* v_pool,
    dev_bf16* rel_buf, const dev_bf16* rel_clip_scale,
    const int* d_pos, const int32_t* block_table, bool is_full, float qk_thr,
    float rel_thr, float log_alpha, int log_floor, cudaStream_t st,
    int kv_ring_mask, int q_heads, int kv_heads) {
  const int blocks = 2 * q_heads + 2 * kv_heads;
  fused_qkv_rel_post_kvwrite_m1_kernel<<<blocks, 128, 0, st>>>(
      q_buf, q_clip_scale, k_buf, k_sconv, dyn_wk, conv_k, k_pool, v_buf,
      v_sconv, dyn_wv, conv_v, v_pool, rel_buf, rel_clip_scale, d_pos,
      block_table, is_full, qk_thr, rel_thr, log_alpha, log_floor,
      kv_ring_mask, q_heads, kv_heads);
}

void launch_fused_qkv_rel_post_kvwrite_fp8_m1(
    dev_bf16* q_buf, const dev_bf16* q_clip_scale,
    const dev_bf16* k_buf, const dev_bf16* k_sconv, const dev_bf16* dyn_wk,
    float* conv_k, uint8_t* k_pool_fp8, float* k_scale_pool,
    const dev_bf16* v_buf, const dev_bf16* v_sconv, const dev_bf16* dyn_wv,
    float* conv_v, uint8_t* v_pool_fp8, float* v_scale_pool,
    dev_bf16* rel_buf, const dev_bf16* rel_clip_scale,
    const int* d_pos, const int32_t* block_table, bool is_full, float qk_thr,
    float rel_thr, float log_alpha, int log_floor, cudaStream_t st,
    int kv_ring_mask, int q_heads, int kv_heads) {
  const int blocks = 2 * q_heads + 2 * kv_heads;
  fused_qkv_rel_post_kvwrite_fp8_m1_kernel<<<blocks, 128, 0, st>>>(
      q_buf, q_clip_scale, k_buf, k_sconv, dyn_wk, conv_k, k_pool_fp8,
      k_scale_pool, v_buf, v_sconv, dyn_wv, conv_v, v_pool_fp8, v_scale_pool,
      rel_buf, rel_clip_scale, d_pos, block_table, is_full, qk_thr, rel_thr,
      log_alpha, log_floor, kv_ring_mask, q_heads, kv_heads);
}

void launch_fused_wo_sconv_res_m1(
    const dev_bf16* gated_attn_out, const dev_bf16* wo,
    const dev_bf16* attn_sconv, float* conv_attn, const dev_bf16* h_cur,
    float* residual_f32, dev_bf16* bs_dst_or_null, cudaStream_t st) {
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->fused_wo_sconv_res_m1 != nullptr) {
    void* params[] = {const_cast<dev_bf16**>(&gated_attn_out),
                      const_cast<dev_bf16**>(&wo),
                      const_cast<dev_bf16**>(&attn_sconv), &conv_attn,
                      const_cast<dev_bf16**>(&h_cur), &residual_f32,
                      &bs_dst_or_null};
    std::string err;
    if (!HotCubinModule::launch(ht->fused_wo_sconv_res_m1, 2304 / 4, 1, 1, 256,
                                1, 1, 0, static_cast<void*>(st), params,
                                &err)) {
      throw std::runtime_error("hot fused_wo_sconv_res_m1 failed: " + err);
    }
    return;
  }
  fused_wo_sconv_res_m1_kernel<<<2304 / 4, 256, 0, st>>>(
      gated_attn_out, wo, attn_sconv, conv_attn, h_cur, residual_f32,
      bs_dst_or_null);
}

void launch_fused_wo_sconv_res_fp8_m1(
    const dev_bf16* gated_attn_out, const uint8_t* wo_fp8,
    const float* wo_scale, const dev_bf16* attn_sconv, float* conv_attn,
    const dev_bf16* h_cur, float* residual_f32, dev_bf16* bs_dst_or_null,
    cudaStream_t st) {
  const HotDecodeTable* ht = g_hot_decode_table.load(std::memory_order_acquire);
  if (ht != nullptr && ht->fused_wo_sconv_res_fp8_m1 != nullptr) {
    void* params[] = {const_cast<dev_bf16**>(&gated_attn_out),
                      const_cast<uint8_t**>(&wo_fp8),
                      const_cast<float**>(&wo_scale),
                      const_cast<dev_bf16**>(&attn_sconv), &conv_attn,
                      const_cast<dev_bf16**>(&h_cur), &residual_f32,
                      &bs_dst_or_null};
    std::string err;
    if (!HotCubinModule::launch(ht->fused_wo_sconv_res_fp8_m1, 2304 / 4, 1, 1,
                                256, 1, 1, 0, static_cast<void*>(st), params,
                                &err)) {
      throw std::runtime_error("hot fused_wo_sconv_res_fp8_m1 failed: " + err);
    }
    return;
  }
  fused_wo_sconv_res_fp8_m1_kernel<<<2304 / 4, 256, 0, st>>>(
      gated_attn_out, wo_fp8, wo_scale, attn_sconv, conv_attn, h_cur,
      residual_f32, bs_dst_or_null);
}

void launch_wo_fp8_tp_partial_m1(
    const dev_bf16* gated_attn_out, const uint8_t* wo_u8,
    const float* wo_scale, float* out_f32, int q_width, cudaStream_t st) {
  wo_fp8_tp_partial_m1_kernel<<<2304 / 16, 256, 0, st>>>(
      gated_attn_out, wo_u8, wo_scale, out_f32, q_width);
}

template <bool Fuse>
static void dispatch_attn_res_vec288(
    dim3 grid, int K, const dev_bf16* bs_base, int bs_stride_elems,
    const void* partial, bool partial_is_bf16, const float* queries,
    float* out, const dev_bf16* gamma0, const dev_bf16* gamma1,
    const dev_bf16* gamma2, dev_bf16* dst0, dev_bf16* dst1,
    dev_bf16* dst2, int m, cudaStream_t st) {
  const int SF = K + 1;  // callers guarantee 1 <= SF <= 5
#define UMM_LAUNCH_AR288(SFC)                                     \
  attn_res_vec288_kernel<Fuse, SFC><<<grid, 288, 0, st>>>(        \
      bs_base, bs_stride_elems, K, partial, partial_is_bf16,     \
      queries, out, gamma0, gamma1, gamma2, dst0, dst1, dst2, m)
  switch (SF) {
    case 1: UMM_LAUNCH_AR288(1); break;
    case 2: UMM_LAUNCH_AR288(2); break;
    case 3: UMM_LAUNCH_AR288(3); break;
    case 4: UMM_LAUNCH_AR288(4); break;
    default: UMM_LAUNCH_AR288(5); break;
  }
#undef UMM_LAUNCH_AR288
}

void launch_attn_res(const dev_bf16* bs_base, int bs_stride_elems, int K,
                     const void* partial, bool partial_is_bf16,
                     const float* queries, float* out, int R, int m, int H,
                     cudaStream_t st) {
  if (H == 2304 && K + 1 <= 5 && R <= 4) {
    dim3 grid(m, R);
    dispatch_attn_res_vec288<false>(
        grid, K, bs_base, bs_stride_elems, partial, partial_is_bf16, queries,
        out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, st);
    return;
  }
  attn_res_kernel<<<m, kBlock, 0, st>>>(bs_base, bs_stride_elems, K, partial,
                                        partial_is_bf16, queries, out, R, m, H);
}

void launch_attn_res_rmsnorm_m1(
    const dev_bf16* bs_base, int bs_stride_elems, int K, const void* partial,
    bool partial_is_bf16, const float* queries, const dev_bf16* gamma0,
    const dev_bf16* gamma1, const dev_bf16* gamma2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, int R, cudaStream_t st, int m) {
  dim3 grid(m, R);
  dispatch_attn_res_vec288<true>(
      grid, K, bs_base, bs_stride_elems, partial, partial_is_bf16, queries,
      nullptr, gamma0, gamma1, gamma2, dst0, dst1, dst2, m, st);
}

void launch_fused_msg4_and_attn_res_m1(
    const dev_bf16* prev_bs, const dev_bf16* h_prev, const float* msg_queries,
    float* msg4_out, const dev_bf16* bs_base, int bs_stride_elems, int K_bs,
    const dev_bf16* h_cur, const float* attn_queries, float* ar_out, int R_attn,
    cudaStream_t st) {
  fused_msg4_and_attn_res_m1_kernel<<<4 + R_attn, 288, 0, st>>>(
      prev_bs, h_prev, msg_queries, msg4_out, bs_base, bs_stride_elems, K_bs,
      h_cur, attn_queries, ar_out);
}

void launch_batched_msg_gate_rmsnorm3_m1(
    const float* x0, const float* x1, const float* x2, const float* msg0,
    const float* msg1, const float* msg2, const dev_bf16* down0,
    const dev_bf16* forget0, const dev_bf16* gain0, const dev_bf16* down1,
    const dev_bf16* forget1, const dev_bf16* gain1, const dev_bf16* down2,
    const dev_bf16* forget2, const dev_bf16* gain2, const dev_bf16* norm0,
    const dev_bf16* norm1, const dev_bf16* norm2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, dev_bf16* cat_scratch,
    dev_bf16* g_rank_scratch, float* gate_out_scratch, cudaStream_t st) {
  batched_msg_norm_cat3_m1_kernel<<<3, 288, 0, st>>>(
      x0, x1, x2, msg0, msg1, msg2, cat_scratch);
  batched_ctrl_down3_m1_kernel<<<dim3(64, 3), 128, 0, st>>>(
      cat_scratch, down0, down1, down2, g_rank_scratch);
  batched_msg_apply3_m1_kernel<<<dim3(2304 / 16, 3), 128, 0, st>>>(
      x0, x1, x2, msg0, msg1, msg2, g_rank_scratch, forget0, gain0, forget1,
      gain1, forget2, gain2, gate_out_scratch);
  batched_rmsnorm3_f32_to_bf16_m1_kernel<<<3, 288, 0, st>>>(
      gate_out_scratch, norm0, norm1, norm2, dst0, dst1, dst2);
}

__global__ void batched_msg_norm_cat_m8_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    dev_bf16* __restrict__ cat_out, float* __restrict__ g_rank_f32, int m) {
  constexpr int kH = 2304;
  const int t = blockIdx.x;     // 0..m-1
  const int c = blockIdx.y;     // 0..C-1
  const int tid = threadIdx.x;  // 0..287 (9 warps, 8 elems/thread = 2304)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (g_rank_f32 != nullptr && tid < 64) {
    g_rank_f32[(c * m + t) * 64 + tid] = 0.0f;
  }
  const float* x_c = ((c == 0) ? x0 : ((c == 1) ? x1 : x2)) +
                     static_cast<size_t>(t) * kH;
  const float* m_c = ((c == 0) ? msg0 : ((c == 1) ? msg1 : msg2)) +
                     static_cast<size_t>(t) * kH;
  dev_bf16* cr = cat_out + static_cast<size_t>(c * m + t) * (2 * kH);

  const float4* x4 = reinterpret_cast<const float4*>(x_c);
  const float4* m4 = reinterpret_cast<const float4*>(m_c);
  const float4 vx0 = x4[tid * 2], vx1 = x4[tid * 2 + 1];
  const float4 vm0 = m4[tid * 2], vm1 = m4[tid * 2 + 1];
  float sx = vx0.x * vx0.x + vx0.y * vx0.y + vx0.z * vx0.z + vx0.w * vx0.w +
             vx1.x * vx1.x + vx1.y * vx1.y + vx1.z * vx1.z + vx1.w * vx1.w;
  float sm = vm0.x * vm0.x + vm0.y * vm0.y + vm0.z * vm0.z + vm0.w * vm0.w +
             vm1.x * vm1.x + vm1.y * vm1.y + vm1.z * vm1.z + vm1.w * vm1.w;
  __shared__ float swx[9], swm[9], s_scx, s_scm;
  sx = warp_sum(sx);
  sm = warp_sum(sm);
  if (lane == 0) {
    swx[wid] = sx;
    swm[wid] = sm;
  }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) {
      tx += swx[w];
      tm += swm[w];
    }
    s_scx = rsqrtf(tx * (1.0f / 2304.0f) + 1e-6f);
    s_scm = rsqrtf(tm * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float scx = s_scx, scm = s_scm;
  __nv_bfloat162 ox[4], om[4];
  ox[0] = __floats2bfloat162_rn(vx0.x * scx, vx0.y * scx);
  ox[1] = __floats2bfloat162_rn(vx0.z * scx, vx0.w * scx);
  ox[2] = __floats2bfloat162_rn(vx1.x * scx, vx1.y * scx);
  ox[3] = __floats2bfloat162_rn(vx1.z * scx, vx1.w * scx);
  om[0] = __floats2bfloat162_rn(vm0.x * scm, vm0.y * scm);
  om[1] = __floats2bfloat162_rn(vm0.z * scm, vm0.w * scm);
  om[2] = __floats2bfloat162_rn(vm1.x * scm, vm1.y * scm);
  om[3] = __floats2bfloat162_rn(vm1.z * scm, vm1.w * scm);
  reinterpret_cast<uint4*>(cr)[tid] = *reinterpret_cast<const uint4*>(ox);
  reinterpret_cast<uint4*>(cr + kH)[tid] = *reinterpret_cast<const uint4*>(om);
}

// Route A: Fused AttnRes (R=1 or R=3, BF16 or FP32 partial) + batched
// unweighted RMSNorm+cat [C, m, 4608] + zero g_rank_f32 for 1 <= m <= 8.
template <int NF>
__global__ void attn_res_msg_norm_cat_m8_kernel(
    const dev_bf16* __restrict__ bs_base, int bs_stride_elems, int K,
    const void* __restrict__ partial, bool partial_is_bf16,
    const float* __restrict__ queries, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    float* __restrict__ ar_out, dev_bf16* __restrict__ cat_out,
    float* __restrict__ g_rank_f32, int R, int m) {
  constexpr int kH = 2304;
  constexpr int kMaxN = 5;
  constexpr int N = NF;
  const int t = blockIdx.x;     // 0..m-1
  const int c = blockIdx.y;     // 0..C-1
  const int tid = threadIdx.x;  // 0..287 (9 warps, 8 elems/thread)
  const int lane = tid & 31;
  const int wid = tid >> 5;

  if (g_rank_f32 != nullptr && tid < 64) {
    g_rank_f32[(c * m + t) * 64 + tid] = 0.0f;
  }

  const int q_idx = (R == 1) ? 0 : c;
  const float4* q4 =
      reinterpret_cast<const float4*>(queries + static_cast<size_t>(q_idx) * kH);
  const float4 q0 = q4[tid * 2];
  const float4 q1 = q4[tid * 2 + 1];

  float v[N][8];
  __shared__ float s_wsq[kMaxN][9];
  __shared__ float s_wdot[kMaxN][9];
  __shared__ float s_alpha[kMaxN];

#pragma unroll
  for (int n = 0; n < N; ++n) {
    if (n < K) {
      const uint4 vp = reinterpret_cast<const uint4*>(
          bs_base + static_cast<size_t>(n) * bs_stride_elems +
          static_cast<size_t>(t) * kH)[tid];
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vp);
      const float2 f0 = __bfloat1622float2(vb[0]);
      const float2 f1 = __bfloat1622float2(vb[1]);
      const float2 f2 = __bfloat1622float2(vb[2]);
      const float2 f3 = __bfloat1622float2(vb[3]);
      v[n][0] = f0.x; v[n][1] = f0.y; v[n][2] = f1.x; v[n][3] = f1.y;
      v[n][4] = f2.x; v[n][5] = f2.y; v[n][6] = f3.x; v[n][7] = f3.y;
    } else if (partial_is_bf16) {
      const uint4 vp = reinterpret_cast<const uint4*>(
          static_cast<const dev_bf16*>(partial) +
          static_cast<size_t>(t) * kH)[tid];
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vp);
      const float2 f0 = __bfloat1622float2(vb[0]);
      const float2 f1 = __bfloat1622float2(vb[1]);
      const float2 f2 = __bfloat1622float2(vb[2]);
      const float2 f3 = __bfloat1622float2(vb[3]);
      v[n][0] = f0.x; v[n][1] = f0.y; v[n][2] = f1.x; v[n][3] = f1.y;
      v[n][4] = f2.x; v[n][5] = f2.y; v[n][6] = f3.x; v[n][7] = f3.y;
    } else {
      const float4* p4 = reinterpret_cast<const float4*>(
          static_cast<const float*>(partial) + static_cast<size_t>(t) * kH);
      const float4 p0 = p4[tid * 2];
      const float4 p1 = p4[tid * 2 + 1];
      v[n][0] = p0.x; v[n][1] = p0.y; v[n][2] = p0.z; v[n][3] = p0.w;
      v[n][4] = p1.x; v[n][5] = p1.y; v[n][6] = p1.z; v[n][7] = p1.w;
    }
    const float sq = warp_sum(
        v[n][0]*v[n][0] + v[n][1]*v[n][1] + v[n][2]*v[n][2] + v[n][3]*v[n][3] +
        v[n][4]*v[n][4] + v[n][5]*v[n][5] + v[n][6]*v[n][6] + v[n][7]*v[n][7]);
    const float dt = warp_sum(
        v[n][0]*q0.x + v[n][1]*q0.y + v[n][2]*q0.z + v[n][3]*q0.w +
        v[n][4]*q1.x + v[n][5]*q1.y + v[n][6]*q1.z + v[n][7]*q1.w);
    if (lane == 0) {
      s_wsq[n][wid] = sq;
      s_wdot[n][wid] = dt;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float logits[kMaxN];
    float inv_rms[kMaxN];
    float mx = -FLT_MAX;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      float tsq = 0.0f, tdot = 0.0f;
#pragma unroll
      for (int w = 0; w < 9; ++w) {
        tsq += s_wsq[n][w];
        tdot += s_wdot[n][w];
      }
      const float rsc = rsqrtf(tsq * (1.0f / 2304.0f) + 1e-6f);
      inv_rms[n] = rsc;
      logits[n] = (tdot * rsc) * (1.0f / 48.0f);
      mx = fmaxf(mx, logits[n]);
    }
    float sm = 0.0f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      logits[n] = expf(logits[n] - mx);
      sm += logits[n];
    }
    const float inv = 1.0f / sm;
#pragma unroll
    for (int n = 0; n < N; ++n) s_alpha[n] = logits[n] * inv * inv_rms[n];
  }
  __syncthreads();

  float ar[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const float a = s_alpha[n];
#pragma unroll
    for (int j = 0; j < 8; ++j) ar[j] += a * v[n][j];
  }
  if (R > 1 || c == 0) {
    float4* ar4 = reinterpret_cast<float4*>(
        ar_out + static_cast<size_t>(q_idx * m + t) * kH);
    ar4[tid * 2] = make_float4(ar[0], ar[1], ar[2], ar[3]);
    ar4[tid * 2 + 1] = make_float4(ar[4], ar[5], ar[6], ar[7]);
  }

  const float* m_c = ((c == 0) ? msg0 : ((c == 1) ? msg1 : msg2)) +
                     static_cast<size_t>(t) * kH;
  const float4* m4 = reinterpret_cast<const float4*>(m_c);
  const float4 vm0 = m4[tid * 2];
  const float4 vm1 = m4[tid * 2 + 1];
  float sx = ar[0]*ar[0] + ar[1]*ar[1] + ar[2]*ar[2] + ar[3]*ar[3] +
             ar[4]*ar[4] + ar[5]*ar[5] + ar[6]*ar[6] + ar[7]*ar[7];
  float sm_v = vm0.x*vm0.x + vm0.y*vm0.y + vm0.z*vm0.z + vm0.w*vm0.w +
               vm1.x*vm1.x + vm1.y*vm1.y + vm1.z*vm1.z + vm1.w*vm1.w;
  __shared__ float swx[9], swm[9], s_scx, s_scm;
  sx = warp_sum(sx);
  sm_v = warp_sum(sm_v);
  if (lane == 0) { swx[wid] = sx; swm[wid] = sm_v; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) { tx += swx[w]; tm += swm[w]; }
    s_scx = rsqrtf(tx * (1.0f / 2304.0f) + 1e-6f);
    s_scm = rsqrtf(tm * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float scx = s_scx, scm = s_scm;
  __nv_bfloat162 ox[4], om[4];
  ox[0] = __floats2bfloat162_rn(ar[0] * scx, ar[1] * scx);
  ox[1] = __floats2bfloat162_rn(ar[2] * scx, ar[3] * scx);
  ox[2] = __floats2bfloat162_rn(ar[4] * scx, ar[5] * scx);
  ox[3] = __floats2bfloat162_rn(ar[6] * scx, ar[7] * scx);
  om[0] = __floats2bfloat162_rn(vm0.x * scm, vm0.y * scm);
  om[1] = __floats2bfloat162_rn(vm0.z * scm, vm0.w * scm);
  om[2] = __floats2bfloat162_rn(vm1.x * scm, vm1.y * scm);
  om[3] = __floats2bfloat162_rn(vm1.z * scm, vm1.w * scm);
  dev_bf16* cr = cat_out + static_cast<size_t>(c * m + t) * (2 * kH);
  reinterpret_cast<uint4*>(cr)[tid] = *reinterpret_cast<const uint4*>(ox);
  reinterpret_cast<uint4*>(cr + kH)[tid] = *reinterpret_cast<const uint4*>(om);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
  float y;
  asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Route A: SM90 BF16 TensorCore Split-K batched controller down projection
// [C, m, 4608] x [C, 64, 4608]^T -> FP32 g_rank_f32 [C, m, 64].
// Grid: dim3(4, kSplits, C) x 128 threads (72 CTAs on H20 for both C=1 & C=3!).
__global__ void batched_ctrl_down_tc_m8_kernel(
    const dev_bf16* __restrict__ cat_in, const dev_bf16* __restrict__ down0,
    const dev_bf16* __restrict__ down1, const dev_bf16* __restrict__ down2,
    float* __restrict__ g_rank_f32, int m, int k_splits) {
  constexpr int kIn = 4608;
  constexpr int kSlabs = kIn / 16;  // 288
  const int r_tile = blockIdx.x;    // 0..3 (16 rows per CTA)
  const int sp = blockIdx.y;        // 0..k_splits-1
  const int c = blockIdx.z;         // 0..C-1
  const int wid = threadIdx.x >> 5; // 0..3
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;        // 0..7
  const int tg = lane & 3;          // 0..3

  const int r0 = r_tile * 16 + grp;
  const int r8 = r0 + 8;
  const dev_bf16* down_c = (c == 0) ? down0 : ((c == 1) ? down1 : down2);
  const dev_bf16* w_lo = down_c + static_cast<size_t>(r0) * kIn;
  const dev_bf16* w_hi = down_c + static_cast<size_t>(r8) * kIn;
  const dev_bf16* cat_c = cat_in + static_cast<size_t>(c * m) * kIn;
  const dev_bf16* x_row = (grp < m) ? (cat_c + static_cast<size_t>(grp) * kIn) : nullptr;

  const int slabs_per_sp = kSlabs / k_splits;  // 16 (C=1) or 48 (C=3)
  const int s_begin = sp * slabs_per_sp;
  const int s_end = s_begin + slabs_per_sp;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  for (int s = s_begin + wid; s < s_end; s += 4) {
    const int k = s * 16 + tg * 2;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + k);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + k + 8);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + k);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + k + 8);
    uint32_t b0 = 0u, b1 = 0u;
    if (x_row != nullptr) {
      b0 = *reinterpret_cast<const uint32_t*>(x_row + k);
      b1 = *reinterpret_cast<const uint32_t*>(x_row + k + 8);
    }
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }

  __shared__ float s_red[4][16][8];
  const int c0 = tg * 2;
  const int c1 = c0 + 1;
  s_red[wid][grp][c0] = d0;
  s_red[wid][grp][c1] = d1;
  s_red[wid][grp + 8][c0] = d2;
  s_red[wid][grp + 8][c1] = d3;
  __syncthreads();

  if (wid == 0) {
    float* dst = g_rank_f32 + static_cast<size_t>(c * m) * 64;
    if (c0 < m) {
      const float v0 = s_red[0][grp][c0] + s_red[1][grp][c0] +
                       s_red[2][grp][c0] + s_red[3][grp][c0];
      const float v8 = s_red[0][grp + 8][c0] + s_red[1][grp + 8][c0] +
                       s_red[2][grp + 8][c0] + s_red[3][grp + 8][c0];
      atomicAdd(dst + static_cast<size_t>(c0) * 64 + r0, v0);
      atomicAdd(dst + static_cast<size_t>(c0) * 64 + r8, v8);
    }
    if (c1 < m) {
      const float v0 = s_red[0][grp][c1] + s_red[1][grp][c1] +
                       s_red[2][grp][c1] + s_red[3][grp][c1];
      const float v8 = s_red[0][grp + 8][c1] + s_red[1][grp + 8][c1] +
                       s_red[2][grp + 8][c1] + s_red[3][grp + 8][c1];
      atomicAdd(dst + static_cast<size_t>(c1) * 64 + r0, v0);
      atomicAdd(dst + static_cast<size_t>(c1) * 64 + r8, v8);
    }
  }
}

// Route A: SM90 BF16 TensorCore batched MessageGate apply + hardware tanh.approx
// + Hopper PDL into batched_rmsnorm_f32_to_bf16_m8_kernel.
// Grid: dim3(72, C) x 64 threads (2 warps = 32 dims/CTA, 16 dims/warp).
__global__ void batched_msg_apply_tc_m8_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    const float* __restrict__ g_rank_f32, const dev_bf16* __restrict__ forget0,
    const dev_bf16* __restrict__ gain0, const dev_bf16* __restrict__ forget1,
    const dev_bf16* __restrict__ gain1, const dev_bf16* __restrict__ forget2,
    const dev_bf16* __restrict__ gain2, float* __restrict__ out, int m) {
  constexpr int kH = 2304;
  constexpr int kRank = 64;
  const int c = blockIdx.y;          // 0..C-1
  const int tid = threadIdx.x;       // 0..63
  const int wid = tid >> 5;          // 0..1
  const int lane = tid & 31;
  const int grp = lane >> 2;         // 0..7
  const int tg = lane & 3;           // 0..3

  __shared__ dev_bf16 s_g[8][kRank];
  const float* gc = g_rank_f32 + static_cast<size_t>(c * m) * kRank;
  for (int i = tid; i < 8 * kRank; i += 64) {
    const int t = i >> 6;
    s_g[t][i & 63] = (t < m) ? f_to_bf(gc[i]) : __float2bfloat16(0.0f);
  }
  __syncthreads();

  const int row0 = blockIdx.x * 32 + wid * 16;
  const int r0 = row0 + grp;
  const int r8 = r0 + 8;
  const dev_bf16* wf = (c == 0) ? forget0 : ((c == 1) ? forget1 : forget2);
  const dev_bf16* wg = (c == 0) ? gain0 : ((c == 1) ? gain1 : gain2);
  const dev_bf16* wf_lo = wf + static_cast<size_t>(r0) * kRank;
  const dev_bf16* wf_hi = wf + static_cast<size_t>(r8) * kRank;
  const dev_bf16* wg_lo = wg + static_cast<size_t>(r0) * kRank;
  const dev_bf16* wg_hi = wg + static_cast<size_t>(r8) * kRank;

  float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int k = s * 16 + tg * 2;
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_g[grp][k]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_g[grp][k + 8]);

    const uint32_t fa0 = *reinterpret_cast<const uint32_t*>(wf_lo + k);
    const uint32_t fa2 = *reinterpret_cast<const uint32_t*>(wf_lo + k + 8);
    const uint32_t fa1 = *reinterpret_cast<const uint32_t*>(wf_hi + k);
    const uint32_t fa3 = *reinterpret_cast<const uint32_t*>(wf_hi + k + 8);
    mma_m16n8k16_bf16(df0, df1, df2, df3, fa0, fa1, fa2, fa3, b0, b1);

    const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_lo + k);
    const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_lo + k + 8);
    const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_hi + k);
    const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_hi + k + 8);
    mma_m16n8k16_bf16(dg0, dg1, dg2, dg3, ga0, ga1, ga2, ga3, b0, b1);
  }

  const float* xc = (c == 0) ? x0 : ((c == 1) ? x1 : x2);
  const float* mc = (c == 0) ? msg0 : ((c == 1) ? msg1 : msg2);
  float* oc = out + static_cast<size_t>(c * m) * kH;
  const int c0 = tg * 2;
  const int c1 = c0 + 1;
  if (c0 < m) {
    const size_t o0 = static_cast<size_t>(c0) * kH + r0;
    const size_t o8 = static_cast<size_t>(c0) * kH + r8;
    oc[o0] = (1.0f - fast_tanh_f32(df0)) * xc[o0] + fast_tanh_f32(dg0) * mc[o0];
    oc[o8] = (1.0f - fast_tanh_f32(df2)) * xc[o8] + fast_tanh_f32(dg2) * mc[o8];
  }
  if (c1 < m) {
    const size_t o0 = static_cast<size_t>(c1) * kH + r0;
    const size_t o8 = static_cast<size_t>(c1) * kH + r8;
    oc[o0] = (1.0f - fast_tanh_f32(df1)) * xc[o0] + fast_tanh_f32(dg1) * mc[o0];
    oc[o8] = (1.0f - fast_tanh_f32(df3)) * xc[o8] + fast_tanh_f32(dg3) * mc[o8];
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Weight-reusing zero-cuBLAS batched controller down projection for 1 <= m <= 8.
// Grid: dim3(64, C) x 128 threads -> streams W_down ONCE across all m tokens.
__global__ void batched_ctrl_down_m8_kernel(
    const dev_bf16* __restrict__ cat_in, const dev_bf16* __restrict__ down0,
    const dev_bf16* __restrict__ down1, const dev_bf16* __restrict__ down2,
    dev_bf16* __restrict__ g_out, int m) {
  constexpr int kIn = 4608;
  constexpr int kVecN = kIn >> 3;  // 576
  const int r = blockIdx.x;        // 0..63
  const int c = blockIdx.y;        // 0..C-1
  const int tid = threadIdx.x;     // 0..127
  const dev_bf16* down_c = (c == 0) ? down0 : ((c == 1) ? down1 : down2);
  const uint4* wv =
      reinterpret_cast<const uint4*>(down_c + static_cast<size_t>(r) * kIn);
  const dev_bf16* cat_c = cat_in + static_cast<size_t>(c * m) * kIn;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int i = tid; i < kVecN; i += 128) {
    const uint4 vw = wv[i];
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const float2 fw0 = __bfloat1622float2(bw[0]);
    const float2 fw1 = __bfloat1622float2(bw[1]);
    const float2 fw2 = __bfloat1622float2(bw[2]);
    const float2 fw3 = __bfloat1622float2(bw[3]);
    for (int t = 0; t < m; ++t) {
      const uint4 vx =
          reinterpret_cast<const uint4*>(cat_c + static_cast<size_t>(t) * kIn)[i];
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const float2 fx0 = __bfloat1622float2(bx[0]);
      const float2 fx1 = __bfloat1622float2(bx[1]);
      const float2 fx2 = __bfloat1622float2(bx[2]);
      const float2 fx3 = __bfloat1622float2(bx[3]);
      acc[t] = fmaf(fx0.x, fw0.x,
                    fmaf(fx0.y, fw0.y,
                         fmaf(fx1.x, fw1.x,
                              fmaf(fx1.y, fw1.y,
                                   fmaf(fx2.x, fw2.x,
                                        fmaf(fx2.y, fw2.y,
                                             fmaf(fx3.x, fw3.x,
                                                  fmaf(fx3.y, fw3.y,
                                                       acc[t]))))))));
    }
  }

  __shared__ float smem[4][8];
  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int t = 0; t < m; ++t) {
    float v = warp_sum(acc[t]);
    if (lane == 0) smem[wid][t] = v;
  }
  __syncthreads();
  if (tid < m) {
    g_out[(c * m + tid) * 64 + r] =
        f_to_bf(smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]);
  }
}

// Weight-reusing 8-lane LDG.128 batched MessageGate apply for 1 <= m <= 8, C in {1,3}.
// Grid: dim3(72, C) x 256 threads (32 dims/block, 8 lanes/dim).
__global__ void batched_msg_apply_m8_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2, const float* __restrict__ msg0,
    const float* __restrict__ msg1, const float* __restrict__ msg2,
    const dev_bf16* __restrict__ g_in, const dev_bf16* __restrict__ forget0,
    const dev_bf16* __restrict__ gain0, const dev_bf16* __restrict__ forget1,
    const dev_bf16* __restrict__ gain1, const dev_bf16* __restrict__ forget2,
    const dev_bf16* __restrict__ gain2, float* __restrict__ out, int m) {
  constexpr int kH = 2304;
  constexpr int kRank = 64;
  const int c = blockIdx.y;     // 0..C-1
  const int tid = threadIdx.x;  // 0..255
  const int qw = tid >> 3;      // 0..31 (32 dims/block)
  const int qlane = tid & 7;    // 0..7 (8 lanes/dim -> 8 BF16s/lane = 64 exact)
  const int d = blockIdx.x * 32 + qw;

  __shared__ float s_g[8][kRank];
  const int total_g = m * kRank;
  const dev_bf16* gc = g_in + static_cast<size_t>(c * m) * kRank;
  for (int i = tid; i < total_g; i += 256) {
    s_g[i >> 6][i & 63] = bf_to_f(gc[i]);
  }
  __syncthreads();
  if (d >= kH) return;

  const dev_bf16* wf = (c == 0) ? forget0 : ((c == 1) ? forget1 : forget2);
  const dev_bf16* wg = (c == 0) ? gain0 : ((c == 1) ? gain1 : gain2);
  const uint4 vwf =
      reinterpret_cast<const uint4*>(wf + static_cast<size_t>(d) * kRank)[qlane];
  const uint4 vwg =
      reinterpret_cast<const uint4*>(wg + static_cast<size_t>(d) * kRank)[qlane];
  const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&vwf);
  const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vwg);
  const float2 ff0 = __bfloat1622float2(bf[0]);
  const float2 ff1 = __bfloat1622float2(bf[1]);
  const float2 ff2 = __bfloat1622float2(bf[2]);
  const float2 ff3 = __bfloat1622float2(bf[3]);
  const float2 fg0 = __bfloat1622float2(bg[0]);
  const float2 fg1 = __bfloat1622float2(bg[1]);
  const float2 fg2 = __bfloat1622float2(bg[2]);
  const float2 fg3 = __bfloat1622float2(bg[3]);
  const int gbase = qlane * 8;

  const float* xc = (c == 0) ? x0 : ((c == 1) ? x1 : x2);
  const float* mc = (c == 0) ? msg0 : ((c == 1) ? msg1 : msg2);
  float* oc = out + static_cast<size_t>(c * m) * kH;

  for (int t = 0; t < m; ++t) {
    const float* sg = s_g[t] + gbase;
    float af = sg[0] * ff0.x + sg[1] * ff0.y + sg[2] * ff1.x + sg[3] * ff1.y +
               sg[4] * ff2.x + sg[5] * ff2.y + sg[6] * ff3.x + sg[7] * ff3.y;
    float ag = sg[0] * fg0.x + sg[1] * fg0.y + sg[2] * fg1.x + sg[3] * fg1.y +
               sg[4] * fg2.x + sg[5] * fg2.y + sg[6] * fg3.x + sg[7] * fg3.y;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      af += __shfl_down_sync(0xFFFFFFFFu, af, off, 8);
      ag += __shfl_down_sync(0xFFFFFFFFu, ag, off, 8);
    }
    if (qlane == 0) {
      const size_t off = static_cast<size_t>(t) * kH + d;
      oc[off] = (1.0f - tanhf(af)) * xc[off] + tanhf(ag) * mc[off];
    }
  }
}

__global__ void batched_rmsnorm_f32_to_bf16_m8_kernel(
    const float* __restrict__ in_f32, const dev_bf16* __restrict__ n0,
    const dev_bf16* __restrict__ n1, const dev_bf16* __restrict__ n2,
    dev_bf16* __restrict__ d0, dev_bf16* __restrict__ d1,
    dev_bf16* __restrict__ d2, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif
  constexpr int kH = 2304;
  const int t = blockIdx.x;     // 0..m-1
  const int c = blockIdx.y;     // 0..C-1
  const int tid = threadIdx.x;  // 0..287
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const float4* x4 = reinterpret_cast<const float4*>(
      in_f32 + static_cast<size_t>(c * m + t) * kH);
  const float4 v0 = x4[tid * 2];
  const float4 v1 = x4[tid * 2 + 1];
  float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
             v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
  __shared__ float sw[9], s_sc;
  sq = warp_sum(sq);
  if (lane == 0) sw[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += sw[w];
    s_sc = rsqrtf(tot * (1.0f / 2304.0f) + 1e-6f);
  }
  __syncthreads();
  const float sc = s_sc;
  const dev_bf16* g = (c == 0) ? n0 : ((c == 1) ? n1 : n2);
  dev_bf16* dst = ((c == 0) ? d0 : ((c == 1) ? d1 : d2)) +
                  static_cast<size_t>(t) * kH;
  const uint4 vg = reinterpret_cast<const uint4*>(g)[tid];
  const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
  const float2 g0 = __bfloat1622float2(bg[0]);
  const float2 g1 = __bfloat1622float2(bg[1]);
  const float2 g2 = __bfloat1622float2(bg[2]);
  const float2 g3 = __bfloat1622float2(bg[3]);
  __nv_bfloat162 o[4];
  o[0] = __floats2bfloat162_rn(v0.x * sc * g0.x, v0.y * sc * g0.y);
  o[1] = __floats2bfloat162_rn(v0.z * sc * g1.x, v0.w * sc * g1.y);
  o[2] = __floats2bfloat162_rn(v1.x * sc * g2.x, v1.y * sc * g2.y);
  o[3] = __floats2bfloat162_rn(v1.z * sc * g3.x, v1.w * sc * g3.y);
  reinterpret_cast<uint4*>(dst)[tid] = *reinterpret_cast<const uint4*>(o);
}

void launch_attn_res_msg_norm_cat_m8(
    const dev_bf16* bs_base, int bs_stride_elems, int K, const void* partial,
    bool partial_is_bf16, const float* queries, const float* msg0,
    const float* msg1, const float* msg2, float* ar_out, dev_bf16* cat_out,
    float* g_rank_f32, int R, int C, int m, cudaStream_t st) {
  const int NF = K + 1;
  dim3 grid(m, C);
#define UMM_LAUNCH_MSGCAT8(NFC)                                           \
  attn_res_msg_norm_cat_m8_kernel<NFC><<<grid, 288, 0, st>>>(             \
      bs_base, bs_stride_elems, K, partial, partial_is_bf16, queries,     \
      msg0, msg1, msg2, ar_out, cat_out, g_rank_f32, R, m)
  switch (NF) {
    case 1: UMM_LAUNCH_MSGCAT8(1); break;
    case 2: UMM_LAUNCH_MSGCAT8(2); break;
    case 3: UMM_LAUNCH_MSGCAT8(3); break;
    case 4: UMM_LAUNCH_MSGCAT8(4); break;
    default: UMM_LAUNCH_MSGCAT8(5); break;
  }
#undef UMM_LAUNCH_MSGCAT8
}

void launch_batched_msg_gate_rmsnorm_m8(
    const float* x0, const float* x1, const float* x2, const float* msg0,
    const float* msg1, const float* msg2, const dev_bf16* down0,
    const dev_bf16* forget0, const dev_bf16* gain0, const dev_bf16* down1,
    const dev_bf16* forget1, const dev_bf16* gain1, const dev_bf16* down2,
    const dev_bf16* forget2, const dev_bf16* gain2, const dev_bf16* norm0,
    const dev_bf16* norm1, const dev_bf16* norm2, dev_bf16* dst0,
    dev_bf16* dst1, dev_bf16* dst2, dev_bf16* cat_scratch,
    dev_bf16* g_rank_scratch, float* gate_out_scratch, int m, int C,
    bool skip_norm_cat, cudaStream_t st, float* g_rank_f32) {
  if (!skip_norm_cat) {
    batched_msg_norm_cat_m8_kernel<<<dim3(m, C), 288, 0, st>>>(
        x0, x1, x2, msg0, msg1, msg2, cat_scratch, g_rank_f32, m);
  }
  if (m >= 2 && g_rank_f32 != nullptr) {
    const int k_splits = (C == 1) ? 18 : 6;
    batched_ctrl_down_tc_m8_kernel<<<dim3(4, k_splits, C), 128, 0, st>>>(
        cat_scratch, down0, down1, down2, g_rank_f32, m, k_splits);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(2304 / 32, C);
    cfg1.blockDim = dim3(64, 1, 1);
    cfg1.stream = st;
    cfg1.attrs = attr;
    cfg1.numAttrs = 1;
    cudaLaunchKernelEx(&cfg1, batched_msg_apply_tc_m8_kernel, x0, x1, x2, msg0,
                       msg1, msg2, g_rank_f32, forget0, gain0, forget1, gain1,
                       forget2, gain2, gate_out_scratch, m);
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(m, C);
    cfg2.blockDim = dim3(288, 1, 1);
    cfg2.stream = st;
    cfg2.attrs = attr;
    cfg2.numAttrs = 1;
    cudaLaunchKernelEx(&cfg2, batched_rmsnorm_f32_to_bf16_m8_kernel,
                       gate_out_scratch, norm0, norm1, norm2, dst0, dst1, dst2,
                       m);
    return;
  }
  if (m == 1) {
    batched_ctrl_down3_m1_kernel<<<dim3(64, C), 128, 0, st>>>(
        cat_scratch, down0, down1, down2, g_rank_scratch);
  } else {
    batched_ctrl_down_m8_kernel<<<dim3(64, C), 128, 0, st>>>(
        cat_scratch, down0, down1, down2, g_rank_scratch, m);
  }
  batched_msg_apply_m8_kernel<<<dim3(2304 / 32, C), 256, 0, st>>>(
      x0, x1, x2, msg0, msg1, msg2, g_rank_scratch, forget0, gain0, forget1,
      gain1, forget2, gain2, gate_out_scratch, m);
  batched_rmsnorm_f32_to_bf16_m8_kernel<<<dim3(m, C), 288, 0, st>>>(
      gate_out_scratch, norm0, norm1, norm2, dst0, dst1, dst2, m);
}

void launch_attn_res_msg_norm_cat_m1(
    const dev_bf16* bs_base, int bs_stride_elems, int K,
    const float* partial_f32, const float* query, const float* msg,
    float* ar_out, dev_bf16* cat_out, cudaStream_t st) {
  const int NF = K + 1;  // callers guarantee 1 <= NF <= 5
#define UMM_LAUNCH_MSGCAT(NFC)                                     \
  attn_res_msg_norm_cat_m1_kernel<NFC><<<1, 288, 0, st>>>(        \
      bs_base, bs_stride_elems, K, partial_f32, query, msg,       \
      ar_out, cat_out)
  switch (NF) {
    case 1: UMM_LAUNCH_MSGCAT(1); break;
    case 2: UMM_LAUNCH_MSGCAT(2); break;
    case 3: UMM_LAUNCH_MSGCAT(3); break;
    case 4: UMM_LAUNCH_MSGCAT(4); break;
    default: UMM_LAUNCH_MSGCAT(5); break;
  }
#undef UMM_LAUNCH_MSGCAT
}

void launch_msg_gate_norm_cat(const float* x, const float* msg,
                              dev_bf16* cat_out, int m, int H,
                              cudaStream_t st) {
  msg_gate_norm_cat_kernel<<<m, kBlock, 0, st>>>(x, msg, cat_out, H);
}

void launch_msg_gate_apply(const float* x, const float* msg,
                           const dev_bf16* g_bf16, const dev_bf16* w_forget,
                           const dev_bf16* w_gain, float* out, int m, int H,
                           int rank, cudaStream_t st) {
  if (rank == 64 && m >= 2 && m <= 8) {
    msg_gate_apply_m8_kernel<<<(H + 31) / 32, 256, 0, st>>>(
        x, msg, g_bf16, w_forget, w_gain, out, m, H);
    return;
  }
  if (rank == 64) {
    const dim3 grid((H + 31) / 32, m);
    msg_gate_apply_r64_kernel<<<grid, 256, 0, st>>>(
        x, msg, g_bf16, w_forget, w_gain, out, H);
    return;
  }
  const dim3 grid((H + 3) / 4, m);
  msg_gate_apply_kernel<<<grid, 128, 0, st>>>(x, msg, g_bf16, w_forget, w_gain,
                                              out, H, rank);
}

void launch_scaled_l2_clip(const dev_bf16* x, const dev_bf16* scale,
                           dev_bf16* out, int m, int heads, int d, float thr,
                           cudaStream_t st) {
  dim3 grid(m, heads);
  const int thr_n = (d <= 32) ? 32 : 128;
  scaled_l2_clip_kernel<<<grid, thr_n, 0, st>>>(x, scale, out, d, thr);
}

void launch_l2_clip(const dev_bf16* x, dev_bf16* out, int m, int heads, int d,
                    float thr, cudaStream_t st) {
  dim3 grid(m, heads);
  const int thr_n = (d <= 32) ? 32 : 128;
  l2_clip_kernel<<<grid, thr_n, 0, st>>>(x, out, heads, d, thr);
}

void launch_log_scale(const dev_bf16* x, dev_bf16* out, const int* positions,
                      int m, int heads, int d, float alpha, int floor,
                      cudaStream_t st) {
  dim3 grid(m, heads);
  const int thr_n = (d <= 32) ? 32 : 128;
  log_scale_kernel<<<grid, thr_n, 0, st>>>(x, out, positions, heads, d, alpha,
                                           floor);
}

void launch_log_scale_devpos(const dev_bf16* x, dev_bf16* out,
                             const int* d_pos, int heads, int d, float alpha,
                             int floor, cudaStream_t st, int m) {
  dim3 grid(m, heads);
  const int thr_n = (d <= 32) ? 32 : 128;
  log_scale_devpos_kernel<<<grid, thr_n, 0, st>>>(x, out, d_pos, heads, d,
                                                  alpha, floor);
}

void launch_static_sconv4(const dev_bf16* x, const dev_bf16* weight,
                          float* conv_state, dev_bf16* out, int m, int C,
                          cudaStream_t st, float* state_snaps) {
  if (m >= 32 && state_snaps == nullptr) {
    dim3 grid((C + kBlock - 1) / kBlock, m);
    static_sconv4_prefill_kernel<<<grid, kBlock, 0, st>>>(
        x, weight, conv_state, out, m, C);
    sconv4_update_state_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
        x, conv_state, m, C);
    return;
  }
  static_sconv4_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      x, weight, conv_state, out, m, C, state_snaps);
}

void launch_dynamic_sconv4(const dev_bf16* x, const dev_bf16* dyn_w,
                           const dev_bf16* static_w, float* conv_state,
                           dev_bf16* out, int m, int heads, int head_dim,
                           cudaStream_t st, float* state_snaps) {
  const int C = heads * head_dim;
  if (m >= 32 && state_snaps == nullptr) {
    dim3 grid((C + kBlock - 1) / kBlock, m);
    dynamic_sconv4_prefill_kernel<<<grid, kBlock, 0, st>>>(
        x, dyn_w, static_w, conv_state, out, m, heads, head_dim);
    sconv4_update_state_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
        x, conv_state, m, C);
    return;
  }
  dynamic_sconv4_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      x, dyn_w, static_w, conv_state, out, m, heads, head_dim, state_snaps);
}

void launch_kv_write(const dev_bf16* k, const dev_bf16* v, dev_bf16* k_pool,
                     dev_bf16* v_pool, const int32_t* block_table,
                     int start_pos, int m, int kv_heads, int head_dim,
                     cudaStream_t st, int kv_ring_mask) {
  const int width = kv_heads * head_dim;
  const int ring_cap = (kv_ring_mask > 0) ? (kv_ring_mask + 1) : m;
  const int m_write = (kv_ring_mask > 0 && m > ring_cap) ? ring_cap : m;
  const int m_skip = m - m_write;
  const int total = m_write * width;
  kv_write_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      k, v, k_pool, v_pool, block_table, start_pos, m_skip, m_write, width,
      kv_ring_mask);
}

void launch_kv_write_devpos(const dev_bf16* k, const dev_bf16* v,
                            dev_bf16* k_pool, dev_bf16* v_pool,
                            const int* d_pos, const int32_t* block_table,
                            int kv_heads, int head_dim, cudaStream_t st, int m,
                            int kv_ring_mask, dev_bf16* k_backup,
                            dev_bf16* v_backup) {
  const int width = kv_heads * head_dim;
  dim3 grid((width + kBlock - 1) / kBlock, m);
  kv_write_devpos_kernel<<<grid, kBlock, 0, st>>>(
      k, v, k_pool, v_pool, d_pos, block_table, width, kv_ring_mask, k_backup,
      v_backup);
}

void launch_kv_write_ring_single(const dev_bf16* src, dev_bf16* cache,
                                 int start_pos, int m, int width,
                                 int kv_ring_mask, cudaStream_t st) {
  const int ring_cap = (kv_ring_mask > 0) ? (kv_ring_mask + 1) : m;
  const int m_write = (kv_ring_mask > 0 && m > ring_cap) ? ring_cap : m;
  const int m_skip = m - m_write;
  const int total = m_write * width;
  kv_write_ring_single_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      src, cache, start_pos, m_skip, m_write, width, kv_ring_mask);
}

void launch_kv_write_fp8(const dev_bf16* k, const dev_bf16* v,
                         uint8_t* k_pool_fp8, float* k_scale_pool,
                         uint8_t* v_pool_fp8, float* v_scale_pool,
                         const int32_t* block_table, int start_pos, int m,
                         int kv_heads, int head_dim, cudaStream_t st,
                         int kv_ring_mask) {
  const int ring_cap = (kv_ring_mask > 0) ? (kv_ring_mask + 1) : m;
  const int m_write = (kv_ring_mask > 0 && m > ring_cap) ? ring_cap : m;
  const int m_skip = m - m_write;
  dim3 grid(kv_heads, m_write);
  kv_write_fp8_kernel<<<grid, head_dim, 0, st>>>(
      k, v, k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, block_table,
      start_pos, m_skip, kv_heads, head_dim, kv_ring_mask);
}

void launch_kv_write_devpos_fp8(const dev_bf16* k, const dev_bf16* v,
                                uint8_t* k_pool_fp8, float* k_scale_pool,
                                uint8_t* v_pool_fp8, float* v_scale_pool,
                                const int* d_pos, const int32_t* block_table,
                                int kv_heads, int head_dim, cudaStream_t st,
                                int m, int kv_ring_mask, uint8_t* k_backup_fp8,
                                float* k_scale_backup, uint8_t* v_backup_fp8,
                                float* v_scale_backup) {
  dim3 grid(kv_heads, m);
  kv_write_devpos_fp8_kernel<<<grid, head_dim, 0, st>>>(
      k, v, k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, d_pos,
      block_table, kv_heads, head_dim, kv_ring_mask, k_backup_fp8,
      k_scale_backup, v_backup_fp8, v_scale_backup);
}

// Graph-capturable variant: length/base read from device scalars; always launch
// the fixed grid (the kernel no-ops when commit_len >= block_size).
void launch_restore_swa_kv_backup_devlen(
    dev_bf16* k_pool, dev_bf16* v_pool, const dev_bf16* k_backup,
    const dev_bf16* v_backup, const int32_t* d_block_table,
    int block_table_stride, const int* d_swa_slots, int num_swa_slots,
    int block_size, int kv_width, int kv_ring_mask,
    const int* d_anchor_pos, const int* d_commit_len, cudaStream_t st) {
  if (num_swa_slots <= 0) return;
  dim3 grid((kv_width + kBlock - 1) / kBlock, num_swa_slots);
  restore_swa_kv_backup_kernel<<<grid, kBlock, 0, st>>>(
      k_pool, v_pool, k_backup, v_backup, d_block_table, block_table_stride,
      d_swa_slots, 0, 0, block_size, kv_width, kv_ring_mask, d_anchor_pos,
      d_commit_len);
}

void launch_restore_swa_kv_backup_fp8_devlen(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const uint8_t* k_backup_fp8,
    const float* k_scale_backup, const uint8_t* v_backup_fp8,
    const float* v_scale_backup, const int32_t* d_block_table,
    int block_table_stride, const int* d_swa_slots, int num_swa_slots,
    int block_size, int kv_heads, int head_dim, int kv_ring_mask,
    const int* d_anchor_pos, const int* d_commit_len, cudaStream_t st) {
  if (num_swa_slots <= 0) return;
  const int kv_width = kv_heads * head_dim;
  dim3 grid((kv_width + kBlock - 1) / kBlock, num_swa_slots);
  restore_swa_kv_backup_fp8_kernel<<<grid, kBlock, 0, st>>>(
      k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, k_backup_fp8,
      k_scale_backup, v_backup_fp8, v_scale_backup, d_block_table,
      block_table_stride, d_swa_slots, 0, 0, block_size, kv_heads, head_dim,
      kv_ring_mask, d_anchor_pos, d_commit_len);
}

void launch_attention(const dev_bf16* q, const dev_bf16* k_pool,
                      const dev_bf16* v_pool, const int32_t* block_table,
                      const dev_bf16* rel_s, const dev_bf16* rel_proj_t,
                      const dev_bf16* sinks, dev_bf16* out, int m,
                      int start_pos, const int* d_pos, bool is_sliding,
                      int swa_window, int rel_extent, cudaStream_t st,
                      const dev_bf16* gate_raw_or_null, int kv_ring_mask,
                      const dev_bf16* k_new, const dev_bf16* v_new,
                      int q_heads, int kv_heads, float* split_acc,
                      float* split_ml) {
  if (m >= 16 && d_pos == nullptr) {
    const int q_blks = (m + 63) / 64;
    const int kv_len =
        is_sliding ? min(start_pos + m, swa_window) : (start_pos + m);
    int num_splits = 1;
    if (!is_sliding && m <= 128 && split_acc != nullptr &&
        split_ml != nullptr) {
      if (kv_len >= 3072) {
        num_splits = 8;
      } else if (kv_len >= 1024) {
        num_splits = 4;
      }
    }
    dim3 grid(q_heads, q_blks, num_splits);
    attention_prefill_tc_kernel<<<grid, 128, 0, st>>>(
        q, k_pool, v_pool, block_table, rel_s, rel_proj_t, sinks, out, m,
        start_pos, is_sliding, swa_window, rel_extent, gate_raw_or_null,
        kv_ring_mask, k_new, v_new, q_heads, kv_heads, num_splits, split_acc,
        split_ml);
    if (num_splits > 1) {
      attention_prefill_tc_combine_kernel<<<dim3(q_heads, m), 128, 0, st>>>(
          split_acc, split_ml, sinks, gate_raw_or_null, out, m, q_heads,
          num_splits);
    }
    return;
  }
  dim3 grid(q_heads, m);
  attention_kernel<<<grid, 256, 0, st>>>(
      q, k_pool, v_pool, block_table, rel_s, rel_proj_t, sinks, out, start_pos,
      d_pos, is_sliding, swa_window, rel_extent, gate_raw_or_null, kv_ring_mask,
      k_new, v_new, q_heads, kv_heads);
}

void launch_attention_fp8(const dev_bf16* q, const uint8_t* k_pool_fp8,
                          const float* k_scale_pool, const uint8_t* v_pool_fp8,
                          const float* v_scale_pool, const int32_t* block_table,
                          const dev_bf16* rel_s, const dev_bf16* rel_proj_t,
                          const dev_bf16* sinks, dev_bf16* out, int m,
                          int start_pos, const int* d_pos, bool is_sliding,
                          int swa_window, int rel_extent, cudaStream_t st,
                          const dev_bf16* gate_raw_or_null, int kv_ring_mask,
                          const dev_bf16* k_new_bf16,
                          const dev_bf16* v_new_bf16, int q_heads,
                          int kv_heads) {
  dim3 grid(q_heads, m);
  attention_fp8_kernel<<<grid, 256, 0, st>>>(
      q, k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, block_table, rel_s,
      rel_proj_t, sinks, out, start_pos, d_pos, is_sliding, swa_window,
      rel_extent, gate_raw_or_null, kv_ring_mask, k_new_bf16, v_new_bf16,
      q_heads, kv_heads);
}

void launch_attention_splitkv_m1(
    const dev_bf16* q, const dev_bf16* k_pool, const dev_bf16* v_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, const int* d_pos,
    bool is_sliding, int swa_window, int rel_extent, int kv_ring_mask,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads,
    int kv_heads) {
  dim3 g1(q_heads, 16);
  attention_splitkv_m1_stage1_kernel<false><<<g1, 256, 0, st>>>(
      q, k_pool, v_pool, nullptr, nullptr, nullptr, nullptr, block_table, rel_s,
      rel_proj_t, d_pos, is_sliding, swa_window, rel_extent, kv_ring_mask,
      split_acc, split_ml, kv_heads);
  attention_splitkv_m1_reduce_kernel<<<q_heads, 128, 0, st>>>(
      split_acc, split_ml, sinks, gate_raw_or_null, out);
}

// Wave 135: Split-KV + M-batched KV-reuse PagedAttention (2 <= m <= 8).
// Each CTA owns (h, sp) and loads each K/V token ONCE for all m tokens!
// Route A: Warp-per-Token Split-KV Flash-Decoding for m=2..8!
// Each of the 8 warps owns ONE query token mi (only 6 FP32 accumulators per
// thread instead of 48 -> zero register spills, 8x less serial per-warp work,
// cooperative 8-token K/V SMEM tile, and ZERO end-of-kernel barriers!).
template <int kM>
__global__ void attention_splitkv_m8_stage1_kernel(
    const dev_bf16* __restrict__ q, const dev_bf16* __restrict__ k_pool,
    const dev_bf16* __restrict__ v_pool, const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s, const dev_bf16* __restrict__ rel_proj_t,
    int start_pos, const int* __restrict__ d_pos, bool is_sliding,
    int swa_window, int rel_extent, int kv_ring_mask,
    const dev_bf16* __restrict__ k_new, const dev_bf16* __restrict__ v_new,
    float* __restrict__ split_acc, float* __restrict__ split_ml, int q_heads,
    int kv_heads, int n_splits) {
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;
  constexpr int kWarps = 8;
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;  // 0..7 (doubles as token mi!)
  const int lane = threadIdx.x & 31;

  const int base_pos = (d_pos != nullptr) ? (*d_pos) : start_pos;
  const int kv_min = is_sliding ? max(0, base_pos - swa_window + 1) : 0;
  const int kv_max = base_pos + kM - 1;
  const int total_kv = kv_max - kv_min + 1;
  const int chunk = (total_kv + n_splits - 1) / n_splits;
  const int sp_start = kv_min + sp * chunk;
  const int sp_end = min(kv_max, sp_start + chunk - 1);

  float2 q01 = make_float2(0.0f, 0.0f);
  float2 q23 = make_float2(0.0f, 0.0f);
  float rel_lane = 0.0f;
  const int q_pos = base_pos + warp_id;
  const int kv_s = is_sliding ? max(0, q_pos - swa_window + 1) : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif
  if (warp_id < kM) {
    const dev_bf16* qp =
        q + (static_cast<size_t>(warp_id) * q_heads + h) * kHeadDim;
    const uint2 qv = reinterpret_cast<const uint2*>(qp)[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    q01 = __bfloat1622float2(qb[0]);
    q23 = __bfloat1622float2(qb[1]);
    if (lane < kRelDim) {
      rel_lane = bf_to_f(
          rel_s[(static_cast<size_t>(warp_id) * q_heads + h) * kRelDim + lane]);
    }
  }

  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  __shared__ uint2 s_k[kWarps][32];
  __shared__ uint2 s_v[kWarps][32];

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  if (sp_start <= sp_end) {
    for (int kp_base = sp_start; kp_base <= sp_end; kp_base += kWarps) {
      const int load_kp = kp_base + warp_id;
      if (load_kp <= sp_end) {
        const dev_bf16* k_src;
        const dev_bf16* v_src;
        if (k_new != nullptr && load_kp >= base_pos) {
          const size_t nb =
              (static_cast<size_t>(load_kp - base_pos) * kv_heads + kv_h) *
              kHeadDim;
          k_src = k_new + nb;
          v_src = v_new + nb;
        } else {
          const size_t ppos = paged_kv_pos(load_kp, kv_ring_mask, block_table);
          const size_t kv_base = (ppos * kv_heads + kv_h) * kHeadDim;
          k_src = k_pool + kv_base;
          v_src = v_pool + kv_base;
        }
        s_k[warp_id][lane] = reinterpret_cast<const uint2*>(k_src)[lane];
        s_v[warp_id][lane] = reinterpret_cast<const uint2*>(v_src)[lane];
      }
      __syncthreads();

      if (warp_id < kM) {
        const int lim = min(kWarps, sp_end - kp_base + 1);
#pragma unroll
        for (int j = 0; j < kWarps; ++j) {
          if (j >= lim) break;
          const int kp = kp_base + j;
          if (kp > q_pos) break;
          if (kp < kv_s) continue;

          const uint2 kv = s_k[j][lane];
          const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
          const float2 k01 = __bfloat1622float2(kb[0]);
          const float2 k23 = __bfloat1622float2(kb[1]);
          float dot = q01.x * k01.x + q01.y * k01.y +
                      q23.x * k23.x + q23.y * k23.y;
          dot = warp_sum(dot);

          float rbias = 0.0f;
          const int dist = q_pos - kp;
          if (dist >= 0 && dist < rel_extent) {
            float rd = (lane < kRelDim)
                           ? (rel_lane *
                              bf_to_f(rel_proj_t[dist * kRelDim + lane]))
                           : 0.0f;
            rd = warp_sum(rd);
            rbias = bf_to_f(f_to_bf(rd));
          }
          const float qk_bf = bf_to_f(f_to_bf(bf_to_f(f_to_bf(dot)) * scale));
          const float sc_bf = bf_to_f(f_to_bf(qk_bf + rbias));
          const float score = __shfl_sync(0xFFFFFFFFu, sc_bf, 0);

          const uint2 vv = s_v[j][lane];
          const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
          const float2 v01 = __bfloat1622float2(vb[0]);
          const float2 v23 = __bfloat1622float2(vb[1]);

          const float new_m = fmaxf(m_w, score);
          const float exp_old = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
          const float exp_cur = expf(score - new_m);
          l_w = l_w * exp_old + exp_cur;
          m_w = new_m;
          a0 = a0 * exp_old + exp_cur * v01.x;
          a1 = a1 * exp_old + exp_cur * v01.y;
          a2 = a2 * exp_old + exp_cur * v23.x;
          a3 = a3 * exp_old + exp_cur * v23.y;
        }
      }
      if (kp_base + kWarps <= sp_end) __syncthreads();
    }
  }

  if (warp_id < kM) {
    const size_t slot =
        (static_cast<size_t>(warp_id) * q_heads + h) * n_splits + sp;
    reinterpret_cast<float4*>(split_acc + slot * kHeadDim)[lane] =
        make_float4(a0, a1, a2, a3);
    if (lane == 0) {
      split_ml[slot * 2 + 0] = m_w;
      split_ml[slot * 2 + 1] = l_w;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__global__ void attention_splitkv_m8_reduce_kernel(
    const float* __restrict__ split_acc, const float* __restrict__ split_ml,
    const dev_bf16* __restrict__ sinks, const dev_bf16* __restrict__ gate_raw,
    dev_bf16* __restrict__ out, int q_heads, int n_splits) {
  constexpr int kHeadDim = 128;
  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int d = threadIdx.x;
  const size_t base_slot = (static_cast<size_t>(mi) * q_heads + h) * n_splits;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  float gm = bf_to_f(sinks[static_cast<size_t>(mi) * q_heads + h]);
  for (int sp = 0; sp < n_splits; ++sp) {
    gm = fmaxf(gm, split_ml[(base_slot + sp) * 2 + 0]);
  }
  float gl = expf(bf_to_f(sinks[static_cast<size_t>(mi) * q_heads + h]) - gm);
  float val = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float sm = split_ml[(base_slot + sp) * 2 + 0];
    if (sm == -FLT_MAX) continue;
    const float sl = split_ml[(base_slot + sp) * 2 + 1];
    const float ws = expf(sm - gm);
    gl += sl * ws;
    val += split_acc[(base_slot + sp) * kHeadDim + d] * ws;
  }
  const float inv_l = 1.0f / gl;
  const size_t oidx = (static_cast<size_t>(mi) * q_heads + h) * kHeadDim + d;
  if (gate_raw != nullptr) {
    const float a_bf = bf_to_f(f_to_bf(val * inv_l));
    const float g = bf_to_f(gate_raw[oidx]);
    out[oidx] = f_to_bf(a_bf / (1.0f + expf(-g)));
  } else {
    out[oidx] = f_to_bf(val * inv_l);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

void launch_attention_splitkv_m8(
    const dev_bf16* q, const dev_bf16* k_pool, const dev_bf16* v_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, int m, int start_pos,
    const int* d_pos, bool is_sliding, int swa_window, int rel_extent,
    int kv_ring_mask, const dev_bf16* k_new, const dev_bf16* v_new,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads,
    int kv_heads) {
  const int n_splits = (q_heads <= 8) ? 13 : ((q_heads <= 12) ? 6 : 4);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(q_heads, n_splits, 1);
  cfg1.blockDim = dim3(256, 1, 1);
  cfg1.dynamicSmemBytes = 0;
  cfg1.stream = st;
  cfg1.attrs = attr;
  cfg1.numAttrs = 1;
  switch (m) {
    case 2:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<2>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 3:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<3>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 4:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<4>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 5:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<5>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 6:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<6>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 7:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<7>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    case 8:
      cudaLaunchKernelEx(&cfg1, attention_splitkv_m8_stage1_kernel<8>,
          q, k_pool, v_pool, block_table, rel_s, rel_proj_t, start_pos, d_pos,
          is_sliding, swa_window, rel_extent, kv_ring_mask, k_new, v_new,
          split_acc, split_ml, q_heads, kv_heads, n_splits);
      break;
    default:
      launch_attention(q, k_pool, v_pool, block_table, rel_s, rel_proj_t, sinks,
                       out, m, start_pos, d_pos, is_sliding, swa_window,
                       rel_extent, st, gate_raw_or_null, kv_ring_mask, k_new,
                       v_new, q_heads, kv_heads);
      return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(q_heads, m, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attention_splitkv_m8_reduce_kernel, split_acc,
                     split_ml, sinks, gate_raw_or_null, out, q_heads, n_splits);
}

void launch_attention_fp8_splitkv_m1(
    const dev_bf16* q, const uint8_t* k_pool_fp8, const float* k_scale_pool,
    const uint8_t* v_pool_fp8, const float* v_scale_pool,
    const int32_t* block_table, const dev_bf16* rel_s,
    const dev_bf16* rel_proj_t, const dev_bf16* sinks,
    const dev_bf16* gate_raw_or_null, dev_bf16* out, const int* d_pos,
    bool is_sliding, int swa_window, int rel_extent, int kv_ring_mask,
    float* split_acc, float* split_ml, cudaStream_t st, int q_heads,
    int kv_heads) {
  dim3 g1(q_heads, 16);
  attention_splitkv_m1_stage1_kernel<true><<<g1, 256, 0, st>>>(
      q, nullptr, nullptr, k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool,
      block_table, rel_s, rel_proj_t, d_pos, is_sliding, swa_window, rel_extent,
      kv_ring_mask, split_acc, split_ml, kv_heads);
  attention_splitkv_m1_reduce_kernel<<<q_heads, 128, 0, st>>>(
      split_acc, split_ml, sinks, gate_raw_or_null, out);
}

// Wave 135 + Route A: 128-CTA router GEMM for 2 <= m <= 8 + optional CTA #128
// co-staging mlp_in into 36 KB L2-resident FP16 TC slabs (0.00 us extra cost!).
template <int kM>
__global__ void router_gemm_bf16_f32_m8_kernel(
    const dev_bf16* __restrict__ mlp_in, const dev_bf16* __restrict__ router_w,
    float* __restrict__ router_logits, uint4* __restrict__ x_slabs_out,
    float* __restrict__ x_inv_out) {
  constexpr int kH = 2304;
  constexpr int kVec = kH / 8;  // 288 uint4s
  const int e = blockIdx.x;     // 0..127 (or 128 = stage_mlp_in_slabs)
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;    // 0..31

  if (e == 128) {
    // Co-resident CTA #128: exact same FP16 TC slab staging as
    // moetc::stage_mlp_in_slabs_m8_kernel, running in parallel on the same wave!
    const bool valid = (wid < kM);
    const dev_bf16* row_ptr = mlp_in + static_cast<size_t>(wid) * kH;
    float amax = 0.0f;
    if (valid) {
      for (int k = lane * 8; k < kH; k += 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + k);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h[i]);
          amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    int sigma = 0;
    if (amax > 0.0f) {
      sigma = 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFF) - 127);
      sigma = max(-60, min(60, sigma));
    }
    const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
    uint32_t* xw = reinterpret_cast<uint32_t*>(x_slabs_out);
    for (int k = lane * 8; k < kH; k += 256) {
      float v[8];
      if (valid) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + k);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h[i]);
          v[2 * i] = f.x;
          v[2 * i + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
      }
      const int s = k >> 4;
      const int hi = (k >> 3) & 1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const __half2 h2 = __floats2half2_rn(v[2 * c] * up, v[2 * c + 1] * up);
        const int idx = ((s >> 1) * 32 + wid * 4 + c) * 4 + (s & 1) * 2 + hi;
        xw[idx] = *reinterpret_cast<const uint32_t*>(&h2);
      }
    }
    if (lane == 0) {
      x_inv_out[wid] = __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
    }
    return;
  }

  const uint4* wv =
      reinterpret_cast<const uint4*>(router_w + static_cast<size_t>(e) * kH);
  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  for (int i = tid; i < kVec; i += 256) {
    const uint4 vw = __ldcs(wv + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    const float2 w2 = __bfloat1622float2(wb[2]);
    const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 vx = __ldg(
          reinterpret_cast<const uint4*>(mlp_in + static_cast<size_t>(t) * kH) +
          i);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const float2 x0 = __bfloat1622float2(xb[0]);
      const float2 x1 = __bfloat1622float2(xb[1]);
      const float2 x2 = __bfloat1622float2(xb[2]);
      const float2 x3 = __bfloat1622float2(xb[3]);
      acc[t] = fmaf(w0.x, x0.x, acc[t]);
      acc[t] = fmaf(w0.y, x0.y, acc[t]);
      acc[t] = fmaf(w1.x, x1.x, acc[t]);
      acc[t] = fmaf(w1.y, x1.y, acc[t]);
      acc[t] = fmaf(w2.x, x2.x, acc[t]);
      acc[t] = fmaf(w2.y, x2.y, acc[t]);
      acc[t] = fmaf(w3.x, x3.x, acc[t]);
      acc[t] = fmaf(w3.y, x3.y, acc[t]);
    }
  }

  __shared__ float s_w[8][kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) s_w[wid][t] = s;
  }
  __syncthreads();
  if (tid < kM) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w][tid];
    router_logits[tid * 128 + e] = tot;
  }
}

void launch_router_gemm_m8(const dev_bf16* mlp_in, const dev_bf16* router_w,
                           float* router_logits, int m, cudaStream_t st,
                           uint4* x_slabs_out, float* x_inv_out) {
  const int blocks = (x_slabs_out != nullptr && x_inv_out != nullptr) ? 129 : 128;
  switch (m) {
    case 2: router_gemm_bf16_f32_m8_kernel<2><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 3: router_gemm_bf16_f32_m8_kernel<3><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 4: router_gemm_bf16_f32_m8_kernel<4><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 5: router_gemm_bf16_f32_m8_kernel<5><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 6: router_gemm_bf16_f32_m8_kernel<6><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 7: router_gemm_bf16_f32_m8_kernel<7><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    case 8: router_gemm_bf16_f32_m8_kernel<8><<<blocks, 256, 0, st>>>(mlp_in, router_w, router_logits, x_slabs_out, x_inv_out); break;
    default: break;
  }
}

void launch_router_topk_from_logits(const float* logits, const float* bias,
                                    int* topk_idx, float* topk_w, int m, int E,
                                    int K, float route_scale, cudaStream_t st) {
  if (E == 128 && K == 8) {
    router_topk_e128_k8_redux32_kernel<<<m, 32, 0, st>>>(
        logits, bias, topk_idx, topk_w, route_scale);
    return;
  }
  router_topk_from_logits_kernel<<<m, 128, 0, st>>>(logits, bias, topk_idx,
                                                    topk_w, E, K, route_scale);
}

void launch_moe_w13_swiglu_nvfp4(const dev_bf16* x, const int* topk_idx,
                                 const uint8_t* w13, const uint8_t* w13_scale,
                                 const float* w13_amax, const float* w13_denom,
                                 dev_bf16* inter, int m, cudaStream_t st) {
  dim3 grid((1152 + 7) / 8, 8, m);
  moe_w13_swiglu_nvfp4_kernel<<<grid, 256, 0, st>>>(
      x, topk_idx, w13, w13_scale, w13_amax, w13_denom, inter);
}

void launch_moe_w13_swiglu_mxfp8(const dev_bf16* x, const int* topk_idx,
                                 const uint8_t* w13, const uint8_t* w13_scale,
                                 dev_bf16* inter, int m, cudaStream_t st) {
  dim3 grid((1152 + 7) / 8, 8, m);
  moe_w13_swiglu_mxfp8_kernel<<<grid, 256, 0, st>>>(x, topk_idx, w13, w13_scale,
                                                    inter);
}

void launch_moe_w2_nvfp4(const dev_bf16* inter, const int* topk_idx,
                         const float* topk_w, const uint8_t* w2,
                         const uint8_t* w2_scale, const float* w2_amax,
                         const float* w2_denom, float* scratch_partial,
                         dev_bf16* out, int m, cudaStream_t st) {
  dim3 grid((2304 + 7) / 8, 8, m);
  moe_w2_nvfp4_kernel<<<grid, 256, 0, st>>>(
      inter, topk_idx, topk_w, w2, w2_scale, w2_amax, w2_denom,
      scratch_partial);
  dim3 rgrid((2304 + kBlock - 1) / kBlock, m);
  moe_reduce_topk_kernel<<<rgrid, kBlock, 0, st>>>(scratch_partial, out, 2304);
}

void launch_moe_w2_mxfp8(const dev_bf16* inter, const int* topk_idx,
                         const float* topk_w, const uint8_t* w2,
                         const uint8_t* w2_scale, float* scratch_partial,
                         dev_bf16* out, int m, cudaStream_t st) {
  dim3 grid((2304 + 7) / 8, 8, m);
  moe_w2_mxfp8_kernel<<<grid, 256, 0, st>>>(inter, topk_idx, topk_w, w2,
                                            w2_scale, scratch_partial);
  dim3 rgrid((2304 + kBlock - 1) / kBlock, m);
  moe_reduce_topk_kernel<<<rgrid, kBlock, 0, st>>>(scratch_partial, out, 2304);
}

void launch_moe_reduce_topk(const float* partial, dev_bf16* out, int m,
                            cudaStream_t st) {
  dim3 rgrid((2304 + kBlock - 1) / kBlock, m);
  moe_reduce_topk_kernel<<<rgrid, kBlock, 0, st>>>(partial, out, 2304);
}

void launch_moe_reduce_topk_f32(const float* partial, float* out_f32, int m,
                                cudaStream_t st) {
  dim3 rgrid((2304 + kBlock - 1) / kBlock, m);
  moe_reduce_topk_f32_kernel<<<rgrid, kBlock, 0, st>>>(partial, out_f32, 2304);
}

void launch_moe_turbo_nvfp4_tp_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    float* out_f32, float route_scale, int k_base, int k_count,
    cudaStream_t st) {
  gemv_bf16_vec8_block_kernel<true><<<128, 128, 0, st>>>(
      mlp_in, router_w, router_logits_scratch, 2304);
  router_topk_e128_k8_redux32_kernel<<<1, 32, 0, st>>>(
      router_logits_scratch, router_bias, topk_idx_scratch, topk_w_scratch,
      route_scale);
  moe_w13_swiglu_nvfp4_turbo_m1_kernel<<<dim3(144, k_count), 128, 0, st>>>(
      mlp_in, topk_idx_scratch, w13, w13_scale, w13_amax, w13_denom,
      moe_inter_scratch, k_base);
  moe_w2_nvfp4_tp_m1_kernel<<<288, 256, 0, st>>>(
      moe_inter_scratch, topk_idx_scratch, topk_w_scratch, w2, w2_scale,
      w2_amax, w2_denom, out_f32, k_base, k_count);
}

void launch_moe_turbo_mxfp8_tp_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    float* out_f32, float route_scale, int k_base, int k_count,
    cudaStream_t st) {
  gemv_bf16_vec8_block_kernel<true><<<128, 128, 0, st>>>(
      mlp_in, router_w, router_logits_scratch, 2304);
  router_topk_e128_k8_redux32_kernel<<<1, 32, 0, st>>>(
      router_logits_scratch, router_bias, topk_idx_scratch, topk_w_scratch,
      route_scale);
  moe_w13_swiglu_mxfp8_turbo_m1_kernel<<<dim3(144, k_count), 128, 0, st>>>(
      mlp_in, topk_idx_scratch, w13, w13_scale, moe_inter_scratch, k_base);
  moe_w2_mxfp8_tp_m1_kernel<<<288, 256, 0, st>>>(
      moe_inter_scratch, topk_idx_scratch, topk_w_scratch, w2, w2_scale,
      out_f32, k_base, k_count);
}

void launch_moe_turbo_nvfp4_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, const dev_bf16* mlp_sconv,
    float* conv_mlp, const float* residual_f32, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    dev_bf16* h_cur_out, float route_scale, cudaStream_t st) {
  gemv_bf16_vec8_block_kernel<true><<<128, 128, 0, st>>>(
      mlp_in, router_w, router_logits_scratch, 2304);
  router_topk_e128_k8_redux32_kernel<<<1, 32, 0, st>>>(
      router_logits_scratch, router_bias, topk_idx_scratch, topk_w_scratch,
      route_scale);
  moe_w13_swiglu_nvfp4_turbo_m1_kernel<<<dim3(144, 8), 128, 0, st>>>(
      mlp_in, topk_idx_scratch, w13, w13_scale, w13_amax, w13_denom,
      moe_inter_scratch);
  moe_w2_sconv_res_nvfp4_turbo_m1_kernel<<<288, 512, 0, st>>>(
      moe_inter_scratch, topk_idx_scratch, topk_w_scratch, w2, w2_scale,
      w2_amax, w2_denom, mlp_sconv, conv_mlp, residual_f32, h_cur_out);
}

void launch_moe_turbo_mxfp8_m1(
    const dev_bf16* mlp_in, const dev_bf16* router_w, const float* router_bias,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, const dev_bf16* mlp_sconv, float* conv_mlp,
    const float* residual_f32, float* router_logits_scratch,
    int* topk_idx_scratch, float* topk_w_scratch, dev_bf16* moe_inter_scratch,
    dev_bf16* h_cur_out, float route_scale, cudaStream_t st) {
  gemv_bf16_vec8_block_kernel<true><<<128, 128, 0, st>>>(
      mlp_in, router_w, router_logits_scratch, 2304);
  router_topk_e128_k8_redux32_kernel<<<1, 32, 0, st>>>(
      router_logits_scratch, router_bias, topk_idx_scratch, topk_w_scratch,
      route_scale);
  moe_w13_swiglu_mxfp8_turbo_m1_kernel<<<dim3(144, 8), 128, 0, st>>>(
      mlp_in, topk_idx_scratch, w13, w13_scale, moe_inter_scratch);
  moe_w2_sconv_res_mxfp8_turbo_m1_kernel<<<288, 512, 0, st>>>(
      moe_inter_scratch, topk_idx_scratch, topk_w_scratch, w2, w2_scale,
      mlp_sconv, conv_mlp, residual_f32, h_cur_out);
}

// Runs expert grouping and returns the grid-y slot count for the grouped
// GEMMs. m <= 8 keeps the legacy single-block compaction with u*64 pair
// strides (MTP verify, bit-identical hot path); m > 8 uses the scalable
// count/prefix/fill compact layout.
int launch_moe_grouping(const int* topk_idx, int* g_expert_id,
                        int* g_cnt, int* g_off, int* g_pairs,
                        int* g_num_uniq, int m, cudaStream_t st) {
  if (m <= 8) {
    const int max_uniq = (m * 8 < 128) ? (m * 8) : 128;
    moe_group_experts_kernel<<<1, 128, 0, st>>>(
        topk_idx, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, m);
    return max_uniq;
  }
  const int total = m * 8;
  cudaMemsetAsync(g_cnt, 0, sizeof(int) * 128, st);
  moe_group_count_kernel<<<(total + 255) / 256, 256, 0, st>>>(
      topk_idx, g_cnt, total);
  moe_group_prefix_kernel<<<1, 128, 0, st>>>(
      g_cnt, g_off, g_expert_id, g_cnt, g_num_uniq);
  moe_group_fill_kernel<<<128, 256, 0, st>>>(topk_idx, g_off, g_pairs, total);
  return 128;
}

void launch_moe_reduce_sconv_res(const float* partial,
                                 const dev_bf16* mlp_sconv, float* conv_mlp,
                                 float* conv_mlp_snap,
                                 const float* residual_f32, dev_bf16* h_cur_out,
                                 int m, cudaStream_t st) {
  moe_reduce_sconv_res_kernel<<<(2304 + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      partial, mlp_sconv, conv_mlp, conv_mlp_snap, residual_f32, h_cur_out, m,
      2304);
}

void launch_moe_grouped_nvfp4_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, const dev_bf16* mlp_sconv,
    float* conv_mlp, float* conv_mlp_snap, const float* residual_f32,
    int* g_expert_id, int* g_cnt, int* g_off, int* g_pairs, int* g_num_uniq,
    dev_bf16* moe_inter_scratch, float* moe_partial_scratch,
    dev_bf16* h_cur_out, int m, cudaStream_t st, bool fuse_tail) {
  const int max_uniq = launch_moe_grouping(
      topk_idx, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, m, st);
  moe_w13_swiglu_nvfp4_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      mlp_in, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, w13, w13_scale,
      w13_amax, w13_denom, moe_inter_scratch);
  moe_w2_nvfp4_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      moe_inter_scratch, topk_w, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w2, w2_scale, w2_amax, w2_denom, moe_partial_scratch);
  if (fuse_tail) {
    moe_reduce_sconv_res_kernel<<<(2304 + kBlock - 1) / kBlock, kBlock, 0, st>>>(
        moe_partial_scratch, mlp_sconv, conv_mlp, conv_mlp_snap, residual_f32,
        h_cur_out, m, 2304);
  }
}

void launch_moe_grouped_mxfp8_sconv_res(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, const dev_bf16* mlp_sconv, float* conv_mlp,
    float* conv_mlp_snap, const float* residual_f32, int* g_expert_id,
    int* g_cnt, int* g_off, int* g_pairs, int* g_num_uniq,
    dev_bf16* moe_inter_scratch, float* moe_partial_scratch,
    dev_bf16* h_cur_out, int m, cudaStream_t st, bool fuse_tail) {
  const int max_uniq = launch_moe_grouping(
      topk_idx, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, m, st);
  moe_w13_swiglu_mxfp8_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      mlp_in, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, w13, w13_scale,
      moe_inter_scratch);
  moe_w2_mxfp8_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      moe_inter_scratch, topk_w, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w2, w2_scale, moe_partial_scratch);
  if (fuse_tail) {
    moe_reduce_sconv_res_kernel<<<(2304 + kBlock - 1) / kBlock, kBlock, 0, st>>>(
        moe_partial_scratch, mlp_sconv, conv_mlp, conv_mlp_snap, residual_f32,
        h_cur_out, m, 2304);
  }
}

void launch_moe_grouped_nvfp4_tp(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const float* w13_amax,
    const float* w13_denom, const uint8_t* w2, const uint8_t* w2_scale,
    const float* w2_amax, const float* w2_denom, int* g_expert_id, int* g_cnt,
    int* g_off, int* g_pairs, int* g_num_uniq, dev_bf16* moe_inter_scratch,
    float* moe_partial_scratch, int m, int tp_rank, int tp_world,
    cudaStream_t st) {
  const int max_uniq = launch_moe_grouping(
      topk_idx, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, m, st);
  moe_w13_swiglu_nvfp4_grouped_m8_kernel<<<dim3(72 / tp_world, max_uniq), 256,
                                           0, st>>>(
      mlp_in, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, w13, w13_scale,
      w13_amax, w13_denom, moe_inter_scratch, tp_rank, tp_world);
  moe_w2_nvfp4_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      moe_inter_scratch, topk_w, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w2, w2_scale, w2_amax, w2_denom, moe_partial_scratch, tp_rank,
      tp_world);
}

void launch_moe_grouped_mxfp8_tp(
    const dev_bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint8_t* w13, const uint8_t* w13_scale, const uint8_t* w2,
    const uint8_t* w2_scale, int* g_expert_id, int* g_cnt, int* g_off,
    int* g_pairs, int* g_num_uniq, dev_bf16* moe_inter_scratch,
    float* moe_partial_scratch, int m, int tp_rank, int tp_world,
    cudaStream_t st) {
  const int max_uniq = launch_moe_grouping(
      topk_idx, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, m, st);
  moe_w13_swiglu_mxfp8_grouped_m8_kernel<<<dim3(72 / tp_world, max_uniq), 256,
                                           0, st>>>(
      mlp_in, g_expert_id, g_cnt, g_off, g_pairs, g_num_uniq, w13, w13_scale,
      moe_inter_scratch, tp_rank, tp_world);
  moe_w2_mxfp8_grouped_m8_kernel<<<dim3(72, max_uniq), 256, 0, st>>>(
      moe_inter_scratch, topk_w, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w2, w2_scale, moe_partial_scratch, tp_rank, tp_world);
}

// ---- W126-2: load-time NVFP4 -> exact BF16 (code*block_scale) expansion and
// cuBLAS TensorCore prefill MoE path (dense m >= 160; see engine threshold).
// m<=8 MTP verify and m=1 decode stay on the bit-exact LOP3 kernels above. --

__device__ __constant__ float kE2M1TcValues[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// One block per expert-row; each thread handles one 16-weight scale block.
// BF16 product code*e4m3_scale is exact (product has <=6 significand bits and
// BF16 carries 8).
__global__ void expand_nvfp4_prescaled_bf16_kernel(
    const uint8_t* __restrict__ pack, const uint8_t* __restrict__ scale,
    dev_bf16* __restrict__ out, int packed_bytes, int scale_blocks) {
  const int row = blockIdx.x;
  const size_t pbase = static_cast<size_t>(row) * packed_bytes;
  const size_t sbase = static_cast<size_t>(row) * scale_blocks;
  const int out_cols = packed_bytes * 2;
  dev_bf16* orow = out + static_cast<size_t>(row) * out_cols;
  for (int b = threadIdx.x; b < scale_blocks; b += blockDim.x) {
    const float bs = decode_e4m3_device(scale[sbase + b]);
    const uint8_t* pp = pack + pbase + b * 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const uint8_t byte = pp[n];
      orow[b * 16 + 2 * n] =
          __float2bfloat16(kE2M1TcValues[byte & 0x0Fu] * bs);
      orow[b * 16 + 2 * n + 1] =
          __float2bfloat16(kE2M1TcValues[byte >> 4] * bs);
    }
  }
}

void launch_expand_nvfp4_prescaled_bf16(const uint8_t* pack,
                                         const uint8_t* scale, dev_bf16* out,
                                         int expert_rows, int packed_bytes,
                                         int scale_blocks, cudaStream_t st) {
  expand_nvfp4_prescaled_bf16_kernel<<<expert_rows, 128, 0, st>>>(
      pack, scale, out, packed_bytes, scale_blocks);
}

// Gather per-token activations into compact per-expert group rows. Compact
// row c is g_pairs[c]; pair = token*8 + slot.
__global__ void gather_compact_rows_kernel(const dev_bf16* __restrict__ mlp_in,
                                           const int* __restrict__ g_pairs,
                                           int total, int H,
                                           dev_bf16* __restrict__ gather) {
  const int c = blockIdx.x;
  if (c >= total) return;
  const int tok = g_pairs[c] >> 3;
  const dev_bf16* src = mlp_in + static_cast<size_t>(tok) * H;
  dev_bf16* dst = gather + static_cast<size_t>(c) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

// W13 post-GEMM: apply per-expert outer (amax/denom), the exact BF16 round
// point, then the same softcapped-SwiGLU as the NVFP4 kernels.
__global__ void w13_activate_compact_kernel(
    const float* __restrict__ y, const int* __restrict__ g_pairs,
    const int* __restrict__ topk_idx, const float* __restrict__ amax,
    const float* __restrict__ denom, int total, int I,
    dev_bf16* __restrict__ inter) {
  const int c = blockIdx.x;
  if (c >= total) return;
  const int e = topk_idx[g_pairs[c]];
  const float outer = amax[e] / (*denom);
  // w13 rows are interleaved: column 2*j = gate j, 2*j+1 = up j.
  const float* yc = y + static_cast<size_t>(c) * (2 * I);
  dev_bf16* out = inter + static_cast<size_t>(c) * I;
  for (int j = threadIdx.x; j < I; j += blockDim.x) {
    const float gd = bf_to_f(f_to_bf(yc[2 * j] * outer));
    const float ud = bf_to_f(f_to_bf(yc[2 * j + 1] * outer));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    out[j] = f_to_bf(cap_g * sig_g * cap_u);
  }
}

// W2 post-GEMM: outer scale + BF16 round + router weight into the flat-pair
// partial layout consumed by moe_reduce_topk_kernel.
__global__ void w2_epilogue_compact_kernel(
    const float* __restrict__ z, const int* __restrict__ g_pairs,
    const int* __restrict__ topk_idx, const float* __restrict__ topk_w,
    const float* __restrict__ amax, const float* __restrict__ denom,
    int total, int H, float* __restrict__ partial) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = static_cast<size_t>(total) * H;
  if (gid >= n) return;
  const int c = static_cast<int>(gid / H);
  const int d = static_cast<int>(gid % H);
  const int p = g_pairs[c];
  const int e = topk_idx[p];
  float a = z[gid] * (amax[e] / (*denom));
  a = bf_to_f(f_to_bf(a));
  partial[static_cast<size_t>(p) * H + d] = a * topk_w[p];
}

void launch_moe_grouped_bf16tc_nvfp4(
    cublasHandle_t cublas, const dev_bf16* mlp_in, const int* topk_idx,
    const float* topk_w, const dev_bf16* w13_ps, const float* w13_amax,
    const float* w13_denom, const dev_bf16* w2_ps, const float* w2_amax,
    const float* w2_denom, int* g_expert_id, int* g_cnt, int* g_off,
    int* g_pairs, int* g_num_uniq, dev_bf16* tc_gather, float* tc_y,
    dev_bf16* tc_inter, float* tc_z, float* moe_partial, int m, int total,
    cudaStream_t st) {
  constexpr int kH = 2304;
  constexpr int kI = 1152;
  constexpr int kE = 128;
  launch_moe_grouping(topk_idx, g_expert_id, g_cnt, g_off, g_pairs,
                      g_num_uniq, m, st);

  gather_compact_rows_kernel<<<total, 256, 0, st>>>(mlp_in, g_pairs, total, kH,
                                                     tc_gather);

  int h_id[kE], h_cnt[kE], h_off[kE], h_nu = 0;
  cudaMemcpyAsync(h_id, g_expert_id, sizeof(int) * kE, cudaMemcpyDeviceToHost,
                  st);
  cudaMemcpyAsync(h_cnt, g_cnt, sizeof(int) * kE, cudaMemcpyDeviceToHost, st);
  cudaMemcpyAsync(h_off, g_off, sizeof(int) * kE, cudaMemcpyDeviceToHost, st);
  cudaMemcpyAsync(&h_nu, g_num_uniq, sizeof(int), cudaMemcpyDeviceToHost, st);
  cudaStreamSynchronize(st);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Per-expert BF16 TensorCore GEMMs. Compact group rows keep each call
  // contiguous; counts are ~32 at m=512 so launch overhead is small relative
  // to the dequant-bound CUDA-core kernels.
  for (int u = 0; u < h_nu; ++u) {
    const int e = h_id[u];
    const int cnt = h_cnt[u];
    const int off = h_off[e];
    const dev_bf16* w13e =
        w13_ps + static_cast<size_t>(e) * (2 * kI) * kH;
    const dev_bf16* xe = tc_gather + static_cast<size_t>(off) * kH;
    float* ye = tc_y + static_cast<size_t>(off) * (2 * kI);
    INK_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kI, cnt, kH, &alpha, w13e,
        CUDA_R_16BF, kH, xe, CUDA_R_16BF, kH, &beta, ye, CUDA_R_32F, 2 * kI,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  w13_activate_compact_kernel<<<total, 256, 0, st>>>(
      tc_y, g_pairs, topk_idx, w13_amax, w13_denom, total, kI, tc_inter);

  for (int u = 0; u < h_nu; ++u) {
    const int e = h_id[u];
    const int cnt = h_cnt[u];
    const int off = h_off[e];
    const dev_bf16* w2e = w2_ps + static_cast<size_t>(e) * kH * kI;
    const dev_bf16* ie = tc_inter + static_cast<size_t>(off) * kI;
    float* ze = tc_z + static_cast<size_t>(off) * kH;
    INK_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, kH, cnt, kI, &alpha, w2e,
        CUDA_R_16BF, kI, ie, CUDA_R_16BF, kI, &beta, ze, CUDA_R_32F, kH,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  const size_t ep_total = static_cast<size_t>(total) * kH;
  const int ep_blocks = static_cast<int>((ep_total + 255) / 256);
  w2_epilogue_compact_kernel<<<ep_blocks, 256, 0, st>>>(
      tc_z, g_pairs, topk_idx, topk_w, w2_amax, w2_denom, total, kH,
      moe_partial);
}

void launch_mtp_mix_rmsnorm(const dev_bf16* taps, const dev_bf16* alpha_row,
                            const dev_bf16* gamma, dev_bf16* out, int N, int H,
                            cudaStream_t st, float eps) {
  mtp_mix_rmsnorm_kernel<<<N, kBlock, 0, st>>>(taps, alpha_row, gamma, out, H,
                                               eps);
}

void launch_rope_neox(dev_bf16* x, int m, int heads, int head_dim,
                      int start_pos, float theta, cudaStream_t st) {
  dim3 grid(m, heads);
  rope_neox_kernel<<<grid, head_dim / 2, 0, st>>>(x, heads, head_dim, start_pos,
                                                  theta);
}

void launch_mtp_block_attention(const dev_bf16* q, const dev_bf16* ctx_k,
                                const dev_bf16* ctx_v, const dev_bf16* self_k,
                                const dev_bf16* self_v, dev_bf16* out,
                                const int* d_ctx_len, int m,
                                bool is_sliding, int swa_window,
                                cudaStream_t st, int kv_ring_mask) {
  dim3 grid(24, m);
  mtp_block_attention_kernel<<<grid, 128, 0, st>>>(
      q, ctx_k, ctx_v, self_k, self_v, out, d_ctx_len, m, is_sliding,
      swa_window, kv_ring_mask);
}

// Device-scalar RoPE: base position is *d_base_pos; token mi uses base+mi.
__global__ void rope_neox_devpos_kernel(dev_bf16* __restrict__ x, int heads,
                                       int head_dim,
                                       const int* __restrict__ d_base_pos,
                                       float theta) {
  const int mi = blockIdx.x;
  const int h = blockIdx.y;
  const int half = head_dim / 2;
  const int i = threadIdx.x;
  if (i >= half) return;
  const float pos = static_cast<float>(*d_base_pos + mi);
  const float freq =
      pos / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
  float s, c;
  sincosf(freq, &s, &c);
  dev_bf16* p = x + (static_cast<size_t>(mi) * heads + h) * head_dim;
  const float x1 = bf_to_f(p[i]);
  const float x2 = bf_to_f(p[i + half]);
  p[i] = f_to_bf(x1 * c - x2 * s);
  p[i + half] = f_to_bf(x2 * c + x1 * s);
}

void launch_rope_neox_devpos(dev_bf16* x, int m, int heads, int head_dim,
                             const int* d_base_pos, float theta,
                             cudaStream_t st) {
  dim3 grid(m, heads);
  rope_neox_devpos_kernel<<<grid, head_dim / 2, 0, st>>>(x, heads, head_dim,
                                                         d_base_pos, theta);
}

void launch_markov_rnn_step_devid(
    const dev_bf16* state_in, dev_bf16* state_out, const int* d_prev_id,
    const dev_bf16* markov_w1, const dev_bf16* hstep, const dev_bf16* f_rnn,
    const dev_bf16* rnn_w, const dev_bf16* rnn_b, dev_bf16* latent_out, int R,
    int H, cudaStream_t st) {
  markov_rnn_step_devid_kernel<<<R, 128, 0, st>>>(
      state_in, state_out, d_prev_id, markov_w1, hstep, f_rnn, rnn_w, rnn_b,
      latent_out, R, H);
}

void launch_markov_wfold_combine_softcap_argmax(
    const dev_bf16* latent, const dev_bf16* w_fold, const dev_bf16* z_base,
    const dev_bf16* bfold, float* logits_out, float* part_val, int* part_idx,
    int* d_out_id, int R, int V, float cap, cudaStream_t st) {
  markov_wfold_combine_softcap_kernel<<<(V + 15) / 16, 128, 0, st>>>(
      latent, w_fold, z_base, bfold, logits_out, R, V, cap);
  constexpr int kArgBlocks = 256;
  argmax_f32_stage1_kernel<<<kArgBlocks, 256, 0, st>>>(logits_out, part_val,
                                                       part_idx, V);
  argmax_reduce_stage2_kernel<<<1, 256, 0, st>>>(part_val, part_idx, d_out_id,
                                                 kArgBlocks);
}

void launch_restore_conv_snaps_devlen(
    float* conv_k, const float* conv_k_snap, float* conv_v,
    const float* conv_v_snap, float* conv_attn, const float* conv_attn_snap,
    float* conv_mlp, const float* conv_mlp_snap, int total_slots,
    int block_size, int kv_width, int hidden, const int* d_commit_len,
    cudaStream_t st) {
  const int total_f4 = 2 * kv_width + 2 * hidden;
  dim3 grid((total_f4 + kBlock - 1) / kBlock, total_slots);
  restore_conv_snaps_kernel<<<grid, kBlock, 0, st>>>(
      reinterpret_cast<float4*>(conv_k),
      reinterpret_cast<const float4*>(conv_k_snap),
      reinterpret_cast<float4*>(conv_v),
      reinterpret_cast<const float4*>(conv_v_snap),
      reinterpret_cast<float4*>(conv_attn),
      reinterpret_cast<const float4*>(conv_attn_snap),
      reinterpret_cast<float4*>(conv_mlp),
      reinterpret_cast<const float4*>(conv_mlp_snap), block_size, 0, kv_width,
      hidden, d_commit_len);
}

// ---- Device-side CUDA-graph MTP round (block_size=8) ---------------------
// All variable lengths/base positions are read from device scalars so the whole
// propose->verify->accept->inject sequence is capturable with fixed grids.

// Replicate one mask embedding row into rows 1..rows (replaces rows D2D copies).
__global__ void mtp_fill_mask_rows_kernel(dev_bf16* __restrict__ dst,
                                         const dev_bf16* __restrict__ mask,
                                         int H, int rows) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * H) return;
  const int i = idx % H;
  dst[idx] = mask[i];
}

void launch_mtp_fill_mask_rows(dev_bf16* dst, const dev_bf16* mask, int H,
                               int rows, cudaStream_t st) {
  const int total = rows * H;
  mtp_fill_mask_rows_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      dst, mask, H, rows);
}

// MixRMSNorm over fixed 8 tap rows; rows mi >= *d_commit are zeroed (graph-safe).
__global__ void mtp_mix_rmsnorm_devlen_kernel(
    const dev_bf16* __restrict__ taps,
    const dev_bf16* __restrict__ alpha_row,
    const dev_bf16* __restrict__ gamma, dev_bf16* __restrict__ out, int H,
    float eps, const int* __restrict__ d_commit) {
  const int n = blockIdx.x;
  if (n >= *d_commit) {
    dev_bf16* yr = out + static_cast<size_t>(n) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) yr[i] = f_to_bf(0.f);
    return;
  }
  const float a0 = bf_to_f(alpha_row[0]);
  const float a1 = bf_to_f(alpha_row[1]);
  const float a2 = bf_to_f(alpha_row[2]);
  const float a3 = bf_to_f(alpha_row[3]);
  const dev_bf16* tbase = taps + static_cast<size_t>(n) * 4 * H;
  __shared__ float shared[kBlock];
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    sq += m * m;
  }
  shared[threadIdx.x] = sq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float sc = rsqrtf(shared[0] / static_cast<float>(H) + eps);
  dev_bf16* yr = out + static_cast<size_t>(n) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    yr[i] = f_to_bf(m * sc * bf_to_f(gamma[i]));
  }
}

void launch_mtp_mix_rmsnorm_devlen(const dev_bf16* taps,
                                   const dev_bf16* alpha_row,
                                   const dev_bf16* gamma, dev_bf16* out,
                                   int H, const int* d_commit,
                                   cudaStream_t st, float eps) {
  mtp_mix_rmsnorm_devlen_kernel<<<8, kBlock, 0, st>>>(
      taps, alpha_row, gamma, out, H, eps, d_commit);
}

// Final Markov mix for the LAST committed tap row (n = *d_commit - 1).
__global__ void mtp_mix_last_tap_devlen_kernel(
    const dev_bf16* __restrict__ taps,
    const dev_bf16* __restrict__ alpha_row,
    const dev_bf16* __restrict__ gamma, dev_bf16* __restrict__ out, int H,
    float eps, const int* __restrict__ d_commit) {
  const int n = *d_commit - 1;
  const float a0 = bf_to_f(alpha_row[0]);
  const float a1 = bf_to_f(alpha_row[1]);
  const float a2 = bf_to_f(alpha_row[2]);
  const float a3 = bf_to_f(alpha_row[3]);
  const dev_bf16* tbase = taps + static_cast<size_t>(n) * 4 * H;
  __shared__ float shared[kBlock];
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    sq += m * m;
  }
  shared[threadIdx.x] = sq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float sc = rsqrtf(shared[0] / static_cast<float>(H) + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float m = a0 * bf_to_f(tbase[0 * H + i]) +
                    a1 * bf_to_f(tbase[1 * H + i]) +
                    a2 * bf_to_f(tbase[2 * H + i]) +
                    a3 * bf_to_f(tbase[3 * H + i]);
    out[i] = f_to_bf(m * sc * bf_to_f(gamma[i]));
  }
}

void launch_mtp_mix_last_tap_devlen(const dev_bf16* taps,
                                    const dev_bf16* alpha_row,
                                    const dev_bf16* gamma, dev_bf16* out,
                                    int H, const int* d_commit,
                                    cudaStream_t st, float eps) {
  mtp_mix_last_tap_devlen_kernel<<<1, kBlock, 0, st>>>(taps, alpha_row, gamma,
                                                       out, H, eps, d_commit);
}

// Per-(token,head) weighted RMSNorm over a fixed 8*heads grid; rows beyond
// *d_commit are skipped. Block id is the flat (mi*heads + h) row.
__global__ void head_rmsnorm_weighted_devlen_kernel(
    const dev_bf16* __restrict__ x, const dev_bf16* __restrict__ gamma,
    dev_bf16* __restrict__ out, int d, float eps, int heads,
    const int* __restrict__ d_commit) {
  const int r = blockIdx.x;
  if (r / heads >= *d_commit) return;
  const size_t base = static_cast<size_t>(r) * d;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = bf_to_f(x[base + i]);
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
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    out[base + i] =
        f_to_bf(bf_to_f(x[base + i]) * sc * bf_to_f(gamma[i]));
  }
}

void launch_head_rmsnorm_weighted_devlen(const dev_bf16* x,
                                          const dev_bf16* gamma,
                                          dev_bf16* out, int heads, int d,
                                          const int* d_commit,
                                          cudaStream_t st, float eps) {
  head_rmsnorm_weighted_devlen_kernel<<<8 * heads, 128, 0, st>>>(
      x, gamma, out, d, eps, heads, d_commit);
}

// Write commit rows (already normed/roped) from a fixed 8-row staging buffer
// into the contiguous or ring-masked MTP context cache at *d_anchor_pos.
__global__ void mtp_ctx_write_devlen_kernel(
    const dev_bf16* __restrict__ src, dev_bf16* __restrict__ cache,
    const int* __restrict__ d_anchor_pos,
    const int* __restrict__ d_commit, int width, int ring_mask) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int commit = *d_commit;
  if (idx >= commit * width) return;
  const int mi = idx / width;
  const int off = idx % width;
  const int pos = *d_anchor_pos + mi;
  const int phys = (ring_mask > 0) ? (pos & ring_mask) : pos;
  cache[static_cast<size_t>(phys) * width + off] =
      src[static_cast<size_t>(mi) * width + off];
}

void launch_mtp_ctx_write_devlen(const dev_bf16* src, dev_bf16* cache,
                                 const int* d_anchor_pos,
                                 const int* d_commit, int width,
                                 int ring_mask, cudaStream_t st) {
  const int total = 8 * width;
  mtp_ctx_write_devlen_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      src, cache, d_anchor_pos, d_commit, width, ring_mask);
}

// Greedy DFlash/DSpark accept: compare draft ids[1..max_drafts] against
// verify argmax [0..max_drafts], derive commit length / bonus / compact output,
// and advance the device context length. Single block, deterministic.
__global__ void dflash_verify_accept_kernel(
    const int* __restrict__ d_argmax, const int* __restrict__ d_ids,
    int* __restrict__ d_commit_len, int* __restrict__ d_out_tokens,
    int* __restrict__ d_mtp_ctx_len, const int* __restrict__ d_anchor_pos,
    int max_drafts) {
  if (threadIdx.x != 0) return;
  int n_acc = 0;
  while (n_acc < max_drafts && d_ids[n_acc + 1] == d_argmax[n_acc]) {
    ++n_acc;
  }
  const int bonus = d_argmax[n_acc];
  const int commit_len = n_acc + 1;
  *d_commit_len = commit_len;
  for (int k = 0; k < n_acc; ++k) d_out_tokens[k] = d_ids[k + 1];
  d_out_tokens[n_acc] = bonus;
  *d_mtp_ctx_len = *d_anchor_pos + commit_len;
}

void launch_dflash_verify_accept_update(
    const int* d_argmax, const int* d_ids, int* d_commit_len,
    int* d_out_tokens, int* d_mtp_ctx_len, const int* d_anchor_pos,
    cudaStream_t st, int max_drafts) {
  dflash_verify_accept_kernel<<<1, 128, 0, st>>>(
      d_argmax, d_ids, d_commit_len, d_out_tokens, d_mtp_ctx_len,
      d_anchor_pos, max_drafts);
}

// ---- Wave 133: GPU-native PR #1 `visual_shared` scoring & compaction -------

namespace {

__device__ __forceinline__ float fp8_e4m3_to_f(uint8_t b) {
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

template <bool kFp8>
__global__ void visual_shared_score_kernel(
    const dev_bf16* __restrict__ q_recent,
    const dev_bf16* __restrict__ gate_recent,
    const dev_bf16* __restrict__ k_pool_bf16,
    const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_scale_pool,
    const int32_t* __restrict__ slot_bt, int q_heads, int kv_heads,
    int head_dim, int n_queries, int prev_start, int nprev, float snorm_pow,
    float gate_pow, float* __restrict__ out_kv_scores) {
  const int qh = blockIdx.x;
  const int qi = blockIdx.y;
  if (qh >= q_heads || qi >= n_queries || nprev <= 0) return;

  const int q_per_kv = q_heads / kv_heads;
  const int kvh = qh / q_per_kv;
  const int tid = threadIdx.x;  // 0..127 (head_dim == 128)
  const int width = kv_heads * head_dim;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  const size_t q_off =
      (static_cast<size_t>(qi) * q_heads + qh) * head_dim + tid;
  const float q_val = (tid < head_dim) ? bf_to_f(q_recent[q_off]) : 0.0f;

  // Optional PR #1 gate_vn query-gate weighting: mean(sigmoid(gate))^gate_pow.
  float gate_scale = 1.0f;
  if (gate_pow > 0.0f && gate_recent != nullptr) {
    const float g_raw =
        (tid < head_dim) ? bf_to_f(gate_recent[q_off]) : 0.0f;
    const float g_sig = 1.0f / (1.0f + expf(-g_raw));
    float g_sum = warp_sum(g_sig);
    __shared__ float sg[4];
    if ((tid & 31) == 0) sg[tid >> 5] = g_sum;
    __syncthreads();
    if (tid == 0) {
      const float mean_g =
          (sg[0] + sg[1] + sg[2] + sg[3]) / static_cast<float>(head_dim);
      sg[0] = (gate_pow == 1.0f) ? fmaxf(mean_g, 0.0f)
                                 : powf(fmaxf(mean_g, 1e-6f), gate_pow);
    }
    __syncthreads();
    gate_scale = sg[0];
  }

  __shared__ float sdot[4];
  // Pass 1: find max logit over [prev_start, prev_start + nprev) for stable softmax.
  float max_logit = -1e30f;
  for (int p = 0; p < nprev; ++p) {
    const size_t ppos = paged_kv_pos(prev_start + p, 0, slot_bt);
    const size_t k_idx = ppos * width + kvh * head_dim + tid;
    float kv = 0.0f;
    if (tid < head_dim) {
      if constexpr (!kFp8) {
        kv = bf_to_f(k_pool_bf16[k_idx]);
      } else {
        const float ks = k_scale_pool[ppos * kv_heads + kvh];
        kv = fp8_e4m3_to_f(k_pool_fp8[k_idx]) * ks;
      }
    }
    float prod = warp_sum(q_val * kv);
    if ((tid & 31) == 0) sdot[tid >> 5] = prod;
    __syncthreads();
    if (tid == 0) {
      const float logit = (sdot[0] + sdot[1] + sdot[2] + sdot[3]) * inv_sqrt_d;
      if (logit > max_logit) max_logit = logit;
    }
    __syncthreads();
  }
  if (tid == 0) sdot[0] = max_logit;
  __syncthreads();
  max_logit = sdot[0];

  // Pass 2: sum exp(logit - max_logit) over the nprev window.
  float exp_sum = 0.0f;
  for (int p = 0; p < nprev; ++p) {
    const size_t ppos = paged_kv_pos(prev_start + p, 0, slot_bt);
    const size_t k_idx = ppos * width + kvh * head_dim + tid;
    float kv = 0.0f;
    if (tid < head_dim) {
      if constexpr (!kFp8) {
        kv = bf_to_f(k_pool_bf16[k_idx]);
      } else {
        const float ks = k_scale_pool[ppos * kv_heads + kvh];
        kv = fp8_e4m3_to_f(k_pool_fp8[k_idx]) * ks;
      }
    }
    float prod = warp_sum(q_val * kv);
    if ((tid & 31) == 0) sdot[tid >> 5] = prod;
    __syncthreads();
    if (tid == 0) {
      const float logit = (sdot[0] + sdot[1] + sdot[2] + sdot[3]) * inv_sqrt_d;
      exp_sum += expf(logit - max_logit);
    }
    __syncthreads();
  }
  if (tid == 0) {
    // True softmax over the nprev window sums to 1.0; apply optional snorm_pow
    // scale factor cleanly on the unnormalized window mass when needed.
    const float denom = fmaxf(exp_sum, 1e-12f);
    const float inv_denom = 1.0f / denom;
    // Notice: if snorm_pow > 0, dividing by (sub_mass)^snorm_pow where sub_mass
    // is relative to nprev gives exact mass-balanced scaling across chunks.
    const float snorm_scale =
        (snorm_pow > 0.0f)
            ? powf(fmaxf(denom / static_cast<float>(nprev), 1e-6f), -snorm_pow)
            : 1.0f;
    sdot[0] = inv_denom * gate_scale * snorm_scale;
  }
  __syncthreads();
  const float final_scale = sdot[0];

  // Pass 3: accumulate attention scores into out_kv_scores[kvh, p].
  for (int p = 0; p < nprev; ++p) {
    const size_t ppos = paged_kv_pos(prev_start + p, 0, slot_bt);
    const size_t k_idx = ppos * width + kvh * head_dim + tid;
    float kv = 0.0f;
    if (tid < head_dim) {
      if constexpr (!kFp8) {
        kv = bf_to_f(k_pool_bf16[k_idx]);
      } else {
        const float ks = k_scale_pool[ppos * kv_heads + kvh];
        kv = fp8_e4m3_to_f(k_pool_fp8[k_idx]) * ks;
      }
    }
    float prod = warp_sum(q_val * kv);
    if ((tid & 31) == 0) sdot[tid >> 5] = prod;
    __syncthreads();
    if (tid == 0) {
      const float logit = (sdot[0] + sdot[1] + sdot[2] + sdot[3]) * inv_sqrt_d;
      const float w = expf(logit - max_logit) * final_scale;
      atomicAdd(&out_kv_scores[static_cast<size_t>(kvh) * nprev + p], w);
    }
    __syncthreads();
  }
}

template <bool kFp8>
__global__ void visual_shared_vnorms_kernel(
    const dev_bf16* __restrict__ v_pool_bf16,
    const uint8_t* __restrict__ v_pool_fp8,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ slot_bt, int kv_heads, int head_dim,
    int start_pos, int nf, float* __restrict__ out_vnorms) {
  const int h = blockIdx.x;
  const int i = blockIdx.y;
  if (h >= kv_heads || i >= nf) return;
  const int tid = threadIdx.x;
  const int width = kv_heads * head_dim;
  const size_t ppos = paged_kv_pos(start_pos + i, 0, slot_bt);
  const size_t v_idx = ppos * width + h * head_dim + tid;
  float vv = 0.0f;
  if (tid < head_dim) {
    if constexpr (!kFp8) {
      vv = bf_to_f(v_pool_bf16[v_idx]);
    } else {
      const float vs = v_scale_pool[ppos * kv_heads + h];
      vv = fp8_e4m3_to_f(v_pool_fp8[v_idx]) * vs;
    }
  }
  float sq = warp_sum(vv * vv);
  __shared__ float ssq[4];
  if ((tid & 31) == 0) ssq[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    const float nrm = sqrtf(fmaxf(ssq[0] + ssq[1] + ssq[2] + ssq[3], 0.0f));
    out_vnorms[static_cast<size_t>(h) * nf + i] = fmaxf(nrm, 1e-3f);
  }
}

__global__ void kv_gather_bf16_kernel(
    const dev_bf16* __restrict__ k_pool, const dev_bf16* __restrict__ v_pool,
    const int32_t* __restrict__ slot_bt, const int32_t* __restrict__ keep_cols,
    int count, int kv_width, int ring_mask, int src_base_pos,
    dev_bf16* __restrict__ k_scratch, dev_bf16* __restrict__ v_scratch) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count * kv_width) return;
  const int i = idx / kv_width;
  const int off = idx % kv_width;
  const int src_pos = (keep_cols != nullptr) ? keep_cols[i] : (src_base_pos + i);
  const size_t ppos = paged_kv_pos(src_pos, ring_mask, slot_bt);
  k_scratch[idx] = k_pool[ppos * kv_width + off];
  v_scratch[idx] = v_pool[ppos * kv_width + off];
}

__global__ void kv_scatter_bf16_kernel(
    dev_bf16* __restrict__ k_pool, dev_bf16* __restrict__ v_pool,
    const int32_t* __restrict__ slot_bt, int count, int kv_width, int ring_mask,
    int dst_base_pos, const dev_bf16* __restrict__ k_scratch,
    const dev_bf16* __restrict__ v_scratch) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count * kv_width) return;
  const int i = idx / kv_width;
  const int off = idx % kv_width;
  const size_t ppos = paged_kv_pos(dst_base_pos + i, ring_mask, slot_bt);
  k_pool[ppos * kv_width + off] = k_scratch[idx];
  v_pool[ppos * kv_width + off] = v_scratch[idx];
}

__global__ void kv_gather_fp8_kernel(
    const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_scale_pool,
    const uint8_t* __restrict__ v_pool_fp8,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ slot_bt, const int32_t* __restrict__ keep_cols,
    int count, int kv_heads, int head_dim, int ring_mask, int src_base_pos,
    uint8_t* __restrict__ k_scratch_fp8, float* __restrict__ k_scale_scratch,
    uint8_t* __restrict__ v_scratch_fp8, float* __restrict__ v_scale_scratch) {
  const int width = kv_heads * head_dim;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count * width) return;
  const int i = idx / width;
  const int off = idx % width;
  const int src_pos = (keep_cols != nullptr) ? keep_cols[i] : (src_base_pos + i);
  const size_t ppos = paged_kv_pos(src_pos, ring_mask, slot_bt);
  k_scratch_fp8[idx] = k_pool_fp8[ppos * width + off];
  v_scratch_fp8[idx] = v_pool_fp8[ppos * width + off];
  if ((off % head_dim) == 0) {
    const int h = off / head_dim;
    k_scale_scratch[static_cast<size_t>(i) * kv_heads + h] =
        k_scale_pool[ppos * kv_heads + h];
    v_scale_scratch[static_cast<size_t>(i) * kv_heads + h] =
        v_scale_pool[ppos * kv_heads + h];
  }
}

__global__ void kv_scatter_fp8_kernel(
    uint8_t* __restrict__ k_pool_fp8, float* __restrict__ k_scale_pool,
    uint8_t* __restrict__ v_pool_fp8, float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ slot_bt, int count, int kv_heads, int head_dim,
    int ring_mask, int dst_base_pos,
    const uint8_t* __restrict__ k_scratch_fp8,
    const float* __restrict__ k_scale_scratch,
    const uint8_t* __restrict__ v_scratch_fp8,
    const float* __restrict__ v_scale_scratch) {
  const int width = kv_heads * head_dim;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count * width) return;
  const int i = idx / width;
  const int off = idx % width;
  const size_t ppos = paged_kv_pos(dst_base_pos + i, ring_mask, slot_bt);
  k_pool_fp8[ppos * width + off] = k_scratch_fp8[idx];
  v_pool_fp8[ppos * width + off] = v_scratch_fp8[idx];
  if ((off % head_dim) == 0) {
    const int h = off / head_dim;
    k_scale_pool[ppos * kv_heads + h] =
        k_scale_scratch[static_cast<size_t>(i) * kv_heads + h];
    v_scale_pool[ppos * kv_heads + h] =
        v_scale_scratch[static_cast<size_t>(i) * kv_heads + h];
  }
}

}  // namespace

void launch_visual_shared_score(
    const dev_bf16* q_recent, const dev_bf16* gate_recent,
    const dev_bf16* k_pool, const int32_t* slot_bt, int q_heads, int kv_heads,
    int head_dim, int n_queries, int prev_start, int nprev, float snorm_pow,
    float gate_pow, float* out_kv_scores, cudaStream_t st) {
  if (n_queries <= 0 || nprev <= 0) return;
  dim3 grid(q_heads, n_queries);
  visual_shared_score_kernel<false><<<grid, 128, 0, st>>>(
      q_recent, gate_recent, k_pool, nullptr, nullptr, slot_bt, q_heads,
      kv_heads, head_dim, n_queries, prev_start, nprev, snorm_pow, gate_pow,
      out_kv_scores);
}

void launch_visual_shared_score_fp8(
    const dev_bf16* q_recent, const dev_bf16* gate_recent,
    const uint8_t* k_pool_fp8, const float* k_scale_pool,
    const int32_t* slot_bt, int q_heads, int kv_heads, int head_dim,
    int n_queries, int prev_start, int nprev, float snorm_pow, float gate_pow,
    float* out_kv_scores, cudaStream_t st) {
  if (n_queries <= 0 || nprev <= 0) return;
  dim3 grid(q_heads, n_queries);
  visual_shared_score_kernel<true><<<grid, 128, 0, st>>>(
      q_recent, gate_recent, nullptr, k_pool_fp8, k_scale_pool, slot_bt,
      q_heads, kv_heads, head_dim, n_queries, prev_start, nprev, snorm_pow,
      gate_pow, out_kv_scores);
}

void launch_visual_shared_vnorms(
    const dev_bf16* v_pool, const int32_t* slot_bt, int kv_heads, int head_dim,
    int start_pos, int nf, float* out_vnorms, cudaStream_t st) {
  if (nf <= 0) return;
  dim3 grid(kv_heads, nf);
  visual_shared_vnorms_kernel<false><<<grid, 128, 0, st>>>(
      v_pool, nullptr, nullptr, slot_bt, kv_heads, head_dim, start_pos, nf,
      out_vnorms);
}

void launch_visual_shared_vnorms_fp8(
    const uint8_t* v_pool_fp8, const float* v_scale_pool,
    const int32_t* slot_bt, int kv_heads, int head_dim, int start_pos, int nf,
    float* out_vnorms, cudaStream_t st) {
  if (nf <= 0) return;
  dim3 grid(kv_heads, nf);
  visual_shared_vnorms_kernel<true><<<grid, 128, 0, st>>>(
      nullptr, v_pool_fp8, v_scale_pool, slot_bt, kv_heads, head_dim, start_pos,
      nf, out_vnorms);
}

void launch_kv_compact_full_slot(
    dev_bf16* k_pool, dev_bf16* v_pool, const int32_t* slot_bt,
    const int32_t* d_keep_cols, int keep_count, int kv_width,
    dev_bf16* k_scratch, dev_bf16* v_scratch, cudaStream_t st) {
  if (keep_count <= 0) return;
  const int total = keep_count * kv_width;
  const int blocks = (total + kBlock - 1) / kBlock;
  kv_gather_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool, v_pool, slot_bt, d_keep_cols, keep_count, kv_width, 0, 0,
      k_scratch, v_scratch);
  kv_scatter_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool, v_pool, slot_bt, keep_count, kv_width, 0, 0, k_scratch,
      v_scratch);
}

void launch_kv_compact_full_slot_fp8(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const int32_t* slot_bt, const int32_t* d_keep_cols,
    int keep_count, int kv_heads, int head_dim, uint8_t* k_scratch_fp8,
    float* k_scale_scratch, uint8_t* v_scratch_fp8, float* v_scale_scratch,
    cudaStream_t st) {
  if (keep_count <= 0) return;
  const int total = keep_count * kv_heads * head_dim;
  const int blocks = (total + kBlock - 1) / kBlock;
  kv_gather_fp8_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, slot_bt, d_keep_cols,
      keep_count, kv_heads, head_dim, 0, 0, k_scratch_fp8, k_scale_scratch,
      v_scratch_fp8, v_scale_scratch);
  kv_scatter_fp8_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, slot_bt, keep_count,
      kv_heads, head_dim, 0, 0, k_scratch_fp8, k_scale_scratch, v_scratch_fp8,
      v_scale_scratch);
}

void launch_kv_realign_swa_slot(
    dev_bf16* k_pool, dev_bf16* v_pool, const int32_t* slot_bt, int old_len,
    int new_len, int swa_window, int kv_ring_mask, int kv_width,
    dev_bf16* k_scratch, dev_bf16* v_scratch, cudaStream_t st) {
  const int w = (new_len < old_len ? new_len : old_len);
  const int count = (w < swa_window ? w : swa_window);
  if (count <= 0 || old_len == new_len) return;
  const int total = count * kv_width;
  const int blocks = (total + kBlock - 1) / kBlock;
  kv_gather_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool, v_pool, slot_bt, nullptr, count, kv_width, kv_ring_mask,
      old_len - count, k_scratch, v_scratch);
  kv_scatter_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool, v_pool, slot_bt, count, kv_width, kv_ring_mask, new_len - count,
      k_scratch, v_scratch);
}

void launch_kv_realign_swa_slot_fp8(
    uint8_t* k_pool_fp8, float* k_scale_pool, uint8_t* v_pool_fp8,
    float* v_scale_pool, const int32_t* slot_bt, int old_len, int new_len,
    int swa_window, int kv_ring_mask, int kv_heads, int head_dim,
    uint8_t* k_scratch_fp8, float* k_scale_scratch, uint8_t* v_scratch_fp8,
    float* v_scale_scratch, cudaStream_t st) {
  const int w = (new_len < old_len ? new_len : old_len);
  const int count = (w < swa_window ? w : swa_window);
  if (count <= 0 || old_len == new_len) return;
  const int total = count * kv_heads * head_dim;
  const int blocks = (total + kBlock - 1) / kBlock;
  kv_gather_fp8_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, slot_bt, nullptr,
      count, kv_heads, head_dim, kv_ring_mask, old_len - count, k_scratch_fp8,
      k_scale_scratch, v_scratch_fp8, v_scale_scratch);
  kv_scatter_fp8_kernel<<<blocks, kBlock, 0, st>>>(
      k_pool_fp8, k_scale_pool, v_pool_fp8, v_scale_pool, slot_bt, count,
      kv_heads, head_dim, kv_ring_mask, new_len - count, k_scratch_fp8,
      k_scale_scratch, v_scratch_fp8, v_scale_scratch);
}

// Wave 134: Flat (non-paged) BF16 KV compact & SWA ring realign for MTP ctx KV.
__global__ void flat_kv_gather_bf16_kernel(
    const dev_bf16* __restrict__ src, const int32_t* __restrict__ keep_cols,
    int count, int width, int ring_mask, int src_start,
    dev_bf16* __restrict__ dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = count * width;
  if (idx >= total) return;
  const int r = idx / width;
  const int c = idx - r * width;
  const int spos = (keep_cols != nullptr)
                       ? keep_cols[r]
                       : (ring_mask > 0 ? ((src_start + r) & ring_mask)
                                        : (src_start + r));
  dst[idx] = src[static_cast<size_t>(spos) * width + c];
}

__global__ void flat_kv_scatter_bf16_kernel(
    const dev_bf16* __restrict__ src, int count, int width, int ring_mask,
    int dst_start, dev_bf16* __restrict__ dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = count * width;
  if (idx >= total) return;
  const int r = idx / width;
  const int c = idx - r * width;
  const int dpos = ring_mask > 0 ? ((dst_start + r) & ring_mask) : (dst_start + r);
  dst[static_cast<size_t>(dpos) * width + c] = src[idx];
}

void launch_flat_kv_compact_bf16(dev_bf16* kv_buf, const int32_t* d_keep_cols,
                                 int keep_count, int width,
                                 dev_bf16* scratch, cudaStream_t st) {
  if (keep_count <= 0) return;
  const int total = keep_count * width;
  const int blocks = (total + kBlock - 1) / kBlock;
  flat_kv_gather_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      kv_buf, d_keep_cols, keep_count, width, 0, 0, scratch);
  flat_kv_scatter_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      scratch, keep_count, width, 0, 0, kv_buf);
}

void launch_flat_kv_realign_swa_bf16(dev_bf16* kv_buf, int old_len, int new_len,
                                     int swa_window, int ring_mask, int width,
                                     dev_bf16* scratch, cudaStream_t st) {
  const int w = (new_len < old_len ? new_len : old_len);
  const int count = (w < swa_window ? w : swa_window);
  if (count <= 0 || old_len == new_len) return;
  const int total = count * width;
  const int blocks = (total + kBlock - 1) / kBlock;
  flat_kv_gather_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      kv_buf, nullptr, count, width, ring_mask, old_len - count, scratch);
  flat_kv_scatter_bf16_kernel<<<blocks, kBlock, 0, st>>>(
      scratch, count, width, ring_mask, new_len - count, kv_buf);
}

}  // namespace umminfer::inkling2
