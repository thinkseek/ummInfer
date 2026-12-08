// SPDX-License-Identifier: Apache-2.0
#include "inkling2_ops.cuh"

#include <cmath>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace umminfer::inkling2 {

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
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

__global__ void unweighted_rmsnorm_f32_kernel(const float* __restrict__ x,
                                              float* __restrict__ y, int n,
                                              float eps) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * n;
  float* yr = y + static_cast<size_t>(row) * n;
  __shared__ float shared[kBlock];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += xr[i] * xr[i];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float scale = rsqrtf(shared[0] / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * scale;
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

__global__ void add_f32_kernel(const float* a, const float* b, float* out,
                               int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

__global__ void bf16_to_f32_kernel(const dev_bf16* x, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf_to_f(x[i]);
}

__global__ void f32_to_bf16_kernel(const float* x, dev_bf16* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = f_to_bf(x[i]);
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

__global__ void silu_mul_f32_kernel(const float* gate, const float* up,
                                    float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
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

__global__ void sigmoid_gate_mul_bf16_kernel(const dev_bf16* attn_out,
                                             const dev_bf16* gate_raw,
                                             dev_bf16* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = bf_to_f(gate_raw[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = f_to_bf(bf_to_f(attn_out[i]) * sig);
  }
}

__global__ void softcap_f32_kernel(float* x, int n, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// Single-block argmax over 200058 floats with 1024 threads (deterministic
// smallest-index tie break; takes ~6 microseconds on H20).
__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int* __restrict__ out_idx, int n) {
  __shared__ float s_val[1024];
  __shared__ int s_idx[1024];
  float best_v = -FLT_MAX;
  int best_i = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = s_val[threadIdx.x + s];
      const int oi = s_idx[threadIdx.x + s];
      if (ov > s_val[threadIdx.x] ||
          (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out_idx = s_idx[0];
}

// ---- Attention Residual (AR_R) & Message Gate -----------------------------

// One block of 256 threads per token mi. S = K + 1 <= 5, R <= 4, H = 2304.
// Single-pass register-cached Z[5][9] + warp-shuffle reductions (only 3 barriers!).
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
  const int h = blockIdx.x;
  const float ratio =
      fmaxf(static_cast<float>((*d_pos) + 1) / static_cast<float>(floor), 1.0f);
  const float tau = 1.0f + alpha * logf(ratio);
  const size_t base = static_cast<size_t>(h) * d;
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

// ---- KV Write & Self-Attention --------------------------------------------

__global__ void kv_write_kernel(const dev_bf16* __restrict__ k,
                                const dev_bf16* __restrict__ v,
                                dev_bf16* __restrict__ k_cache,
                                dev_bf16* __restrict__ v_cache, int start_pos,
                                int m, int width) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = m * width;
  if (idx >= total) return;
  const int mi = idx / width;
  const int off = idx % width;
  const size_t dst = static_cast<size_t>(start_pos + mi) * width + off;
  k_cache[dst] = k[idx];
  v_cache[dst] = v[idx];
}

__global__ void kv_write_devpos_kernel(const dev_bf16* __restrict__ k,
                                       const dev_bf16* __restrict__ v,
                                       dev_bf16* __restrict__ k_cache,
                                       dev_bf16* __restrict__ v_cache,
                                       const int* __restrict__ d_pos,
                                       int width) {
  const int off = blockIdx.x * blockDim.x + threadIdx.x;
  if (off >= width) return;
  const size_t dst = static_cast<size_t>(*d_pos) * width + off;
  k_cache[dst] = k[off];
  v_cache[dst] = v[off];
}

// Online-softmax GQA attention with on-the-fly relative position bias & sink.
// Grid: (24 heads, m queries), Block: 128 threads (4 warps).
// Head dim = 128, kv_heads = 8 (group = 3), d_rel = 16.
__global__ void attention_kernel(const dev_bf16* __restrict__ q,
                                 const dev_bf16* __restrict__ k_cache,
                                 const dev_bf16* __restrict__ v_cache,
                                 const dev_bf16* __restrict__ rel_s,
                                 const dev_bf16* __restrict__ rel_proj,
                                 const dev_bf16* __restrict__ sinks,
                                 dev_bf16* __restrict__ out, int start_pos,
                                 const int* __restrict__ d_pos,
                                 bool is_sliding, int swa_window,
                                 int rel_extent) {
  constexpr int kHeadDim = 128;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kRelDim = 16;
  constexpr int kWarps = 4;

  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int kv_h = h / 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_pos = (d_pos != nullptr) ? (*d_pos) : (start_pos + mi);
  const int kv_start =
      is_sliding ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;  // inclusive

  __shared__ float s_q[kHeadDim];
  __shared__ float s_rel[kRelDim];
  const dev_bf16* q_ptr =
      q + (static_cast<size_t>(mi) * kQHeads + h) * kHeadDim;
  s_q[threadIdx.x] = bf_to_f(q_ptr[threadIdx.x]);
  if (threadIdx.x < kRelDim) {
    s_rel[threadIdx.x] =
        bf_to_f(rel_s[(static_cast<size_t>(mi) * kQHeads + h) * kRelDim +
                      threadIdx.x]);
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  const float q0 = s_q[lane];
  const float q1 = s_q[lane + 32];
  const float q2 = s_q[lane + 64];
  const float q3 = s_q[lane + 96];

  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = kv_start + warp_id; kp <= kv_end; kp += kWarps) {
    const size_t kv_base =
        (static_cast<size_t>(kp) * kKVHeads + kv_h) * kHeadDim;
    const dev_bf16* kp_ptr = k_cache + kv_base;
    float dot = q0 * bf_to_f(kp_ptr[lane]) +
                q1 * bf_to_f(kp_ptr[lane + 32]) +
                q2 * bf_to_f(kp_ptr[lane + 64]) +
                q3 * bf_to_f(kp_ptr[lane + 96]);
    dot = warp_sum(dot);

    // Relative bias: only when 0 <= dist < rel_extent.
    float rbias = 0.0f;
    const int dist = q_pos - kp;
    if (dist >= 0 && dist < rel_extent) {
      float rd = (lane < kRelDim)
                     ? (s_rel[lane] *
                        bf_to_f(rel_proj[lane * rel_extent + dist]))
                     : 0.0f;
      rd = warp_sum(rd);
      // Match BF16 round-trip of (rel_states @ rel_proj).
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

    const dev_bf16* vp_ptr = v_cache + kv_base;
    a0 = a0 * exp_old + exp_cur * bf_to_f(vp_ptr[lane]);
    a1 = a1 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 32]);
    a2 = a2 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 64]);
    a3 = a3 * exp_old + exp_cur * bf_to_f(vp_ptr[lane + 96]);
  }

  // Merge the 4 warps + per-head attention sink.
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

  const float sink_logit =
      bf_to_f(sinks[static_cast<size_t>(mi) * kQHeads + h]);
  float g_m = sink_logit;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, s_m[w]);

  float g_l = expf(sink_logit - g_m);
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

// ---- MoE Router + Quantized NVFP4 / MXFP8 Experts -------------------------

// 1-warp (32 threads) parallel top-8 across E=128 experts (4 experts/lane).
__global__ void router_topk_from_logits_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ topk_idx, float* __restrict__ topk_w, int E, int K,
    float route_scale) {
  const int mi = blockIdx.x;
  const int lane = threadIdx.x;
  const float* lr = logits + static_cast<size_t>(mi) * E;

  float sc[4], sel[4];
  int id[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int e = lane + c * 32;
    id[c] = e;
    if (e < E) {
      const float z = lr[e];
      sc[c] = 1.0f / (1.0f + expf(-z));
      sel[c] = sc[c] + bias[e];
    } else {
      sc[c] = 0.0f;
      sel[c] = -FLT_MAX;
    }
  }

  int chosen[8];
  float weights[8];
  float wsum = 0.0f;
  for (int k = 0; k < K; ++k) {
    // Local max across 4 slots.
    float bv = sel[0];
    float bs = sc[0];
    int be = id[0];
#pragma unroll
    for (int c = 1; c < 4; ++c) {
      if (sel[c] > bv || (sel[c] == bv && id[c] < be)) {
        bv = sel[c];
        bs = sc[c];
        be = id[c];
      }
    }
    // Warp reduction for global max (smallest-id tie break).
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
    const int win_e = __shfl_sync(0xFFFFFFFFu, be, 0);
    const float win_s = __shfl_sync(0xFFFFFFFFu, bs, 0);
    // Mask out winning expert in its owning lane.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (id[c] == win_e) sel[c] = -FLT_MAX;
    }
    if (lane == 0) {
      chosen[k] = win_e;
      weights[k] = win_s;
      wsum += win_s;
    }
  }
  if (lane == 0) {
    const float inv = route_scale / (wsum + 1e-20f);
    for (int k = 0; k < K; ++k) {
      topk_idx[mi * K + k] = chosen[k];
      topk_w[mi * K + k] = weights[k] * inv;
    }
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
    int ctx_len, int m, bool is_sliding, int swa_window) {
  constexpr int kHeadDim = 128;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kWarps = 4;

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
      const size_t base =
          (static_cast<size_t>(kp) * kKVHeads + kv_h) * kHeadDim;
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
__global__ void markov_rnn_step_kernel(
    const dev_bf16* __restrict__ state_in, dev_bf16* __restrict__ state_out,
    int prev_id, const dev_bf16* __restrict__ markov_w1,
    const dev_bf16* __restrict__ hstep, const dev_bf16* __restrict__ f_rnn,
    const dev_bf16* __restrict__ rnn_w, const dev_bf16* __restrict__ rnn_b,
    dev_bf16* __restrict__ latent_out, int R, int H) {
  const int r = blockIdx.x;
  if (r >= R) return;
  const int in_dim = 2 * R + 2 * H;  // 5120
  const dev_bf16* e_prev = markov_w1 + static_cast<size_t>(prev_id) * R;
  const dev_bf16* wg = rnn_w + static_cast<size_t>(r) * in_dim;
  const dev_bf16* wc = rnn_w + static_cast<size_t>(R + r) * in_dim;
  const dev_bf16* wo = rnn_w + static_cast<size_t>(2 * R + r) * in_dim;

  float ag = 0.0f, ac = 0.0f, ao = 0.0f;
  for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
    float xv;
    if (i < R) {
      xv = bf_to_f(state_in[i]);
    } else if (i < 2 * R) {
      xv = bf_to_f(e_prev[i - R]);
    } else if (i < 2 * R + H) {
      xv = bf_to_f(hstep[i - 2 * R]);
    } else {
      xv = bf_to_f(f_rnn[i - 2 * R - H]);
    }
    ag += xv * bf_to_f(wg[i]);
    ac += xv * bf_to_f(wc[i]);
    ao += xv * bf_to_f(wo[i]);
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

__global__ void markov_combine_softcap_kernel(
    const dev_bf16* __restrict__ z_base, const dev_bf16* __restrict__ bias_raw,
    const dev_bf16* __restrict__ bfold, float* __restrict__ logits_out, int V,
    float cap) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= V) return;
  const float bias = bf_to_f(f_to_bf(bf_to_f(bfold[v]) + bf_to_f(bias_raw[v])));
  const float sum_bf = bf_to_f(f_to_bf(bf_to_f(z_base[v]) + bias));
  logits_out[v] = bf_to_f(f_to_bf(cap * tanhf(sum_bf / cap)));
}

}  // namespace

// ---- Launchers ------------------------------------------------------------

void launch_embed_norm(const int* ids, const dev_bf16* embed,
                       const dev_bf16* gamma, dev_bf16* out, int m, int n,
                       cudaStream_t st, float eps) {
  embed_norm_kernel<<<m, kBlock, 0, st>>>(ids, embed, gamma, out, n, eps);
}

void launch_rmsnorm(const dev_bf16* x, const dev_bf16* gamma, dev_bf16* y,
                    int m, int n, cudaStream_t st, float eps) {
  rmsnorm_kernel<<<m, kBlock, 0, st>>>(x, gamma, y, n, eps);
}

void launch_rmsnorm_f32_to_bf16(const float* x, const dev_bf16* gamma,
                                dev_bf16* y, int m, int n, cudaStream_t st,
                                float eps) {
  rmsnorm_f32_to_bf16_kernel<<<m, kBlock, 0, st>>>(x, gamma, y, n, eps);
}

void launch_unweighted_rmsnorm_f32(const float* x, float* y, int total, int n,
                                   cudaStream_t st, float eps) {
  unweighted_rmsnorm_f32_kernel<<<total / n, kBlock, 0, st>>>(x, y, n, eps);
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

void launch_add_f32(const float* a, const float* b, float* out, int n,
                    cudaStream_t st) {
  add_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(a, b, out, n);
}

void launch_bf16_to_f32(const dev_bf16* x, float* out, int n, cudaStream_t st) {
  bf16_to_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(x, out, n);
}

void launch_f32_to_bf16(const float* x, dev_bf16* out, int n, cudaStream_t st) {
  f32_to_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(x, out, n);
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

void launch_silu_mul_f32(const float* gate, const float* up, float* out, int n,
                         cudaStream_t st) {
  silu_mul_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(gate, up,
                                                                    out, n);
}

void launch_silu_mul_bf16(const dev_bf16* gate, const dev_bf16* up,
                          dev_bf16* out, int n, cudaStream_t st) {
  silu_mul_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(gate, up,
                                                                     out, n);
}

void launch_sigmoid_gate_mul_bf16(const dev_bf16* attn_out,
                                  const dev_bf16* gate_raw, dev_bf16* out,
                                  int n, cudaStream_t st) {
  sigmoid_gate_mul_bf16_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      attn_out, gate_raw, out, n);
}

void launch_softcap_f32(float* x, int n, float cap, cudaStream_t st) {
  softcap_f32_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, st>>>(x, n, cap);
}

void launch_argmax_f32(const float* logits, int* out_idx, int n,
                       cudaStream_t st) {
  argmax_f32_kernel<<<1, 1024, 0, st>>>(logits, out_idx, n);
}

void launch_attn_res(const dev_bf16* bs_base, int bs_stride_elems, int K,
                     const void* partial, bool partial_is_bf16,
                     const float* queries, float* out, int R, int m, int H,
                     cudaStream_t st) {
  attn_res_kernel<<<m, kBlock, 0, st>>>(bs_base, bs_stride_elems, K, partial,
                                        partial_is_bf16, queries, out, R, m, H);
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
                             int floor, cudaStream_t st) {
  const int thr_n = (d <= 32) ? 32 : 128;
  log_scale_devpos_kernel<<<heads, thr_n, 0, st>>>(x, out, d_pos, heads, d,
                                                   alpha, floor);
}

void launch_static_sconv4(const dev_bf16* x, const dev_bf16* weight,
                          float* conv_state, dev_bf16* out, int m, int C,
                          cudaStream_t st, float* state_snaps) {
  static_sconv4_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      x, weight, conv_state, out, m, C, state_snaps);
}

void launch_dynamic_sconv4(const dev_bf16* x, const dev_bf16* dyn_w,
                           const dev_bf16* static_w, float* conv_state,
                           dev_bf16* out, int m, int heads, int head_dim,
                           cudaStream_t st, float* state_snaps) {
  const int C = heads * head_dim;
  dynamic_sconv4_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      x, dyn_w, static_w, conv_state, out, m, heads, head_dim, state_snaps);
}

void launch_kv_write(const dev_bf16* k, const dev_bf16* v, dev_bf16* k_cache,
                     dev_bf16* v_cache, int start_pos, int m, int kv_heads,
                     int head_dim, cudaStream_t st) {
  const int width = kv_heads * head_dim;
  const int total = m * width;
  kv_write_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      k, v, k_cache, v_cache, start_pos, m, width);
}

void launch_kv_write_devpos(const dev_bf16* k, const dev_bf16* v,
                            dev_bf16* k_cache, dev_bf16* v_cache,
                            const int* d_pos, int kv_heads, int head_dim,
                            cudaStream_t st) {
  const int width = kv_heads * head_dim;
  kv_write_devpos_kernel<<<(width + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      k, v, k_cache, v_cache, d_pos, width);
}

void launch_attention(const dev_bf16* q, const dev_bf16* k_cache,
                      const dev_bf16* v_cache, const dev_bf16* rel_s,
                      const dev_bf16* rel_proj, const dev_bf16* sinks,
                      dev_bf16* out, int m, int start_pos, const int* d_pos,
                      bool is_sliding, int swa_window, int rel_extent,
                      cudaStream_t st) {
  dim3 grid(24, m);
  attention_kernel<<<grid, 128, 0, st>>>(q, k_cache, v_cache, rel_s, rel_proj,
                                         sinks, out, start_pos, d_pos,
                                         is_sliding, swa_window, rel_extent);
}

void launch_router_topk_from_logits(const float* logits, const float* bias,
                                    int* topk_idx, float* topk_w, int m, int E,
                                    int K, float route_scale, cudaStream_t st) {
  router_topk_from_logits_kernel<<<m, 32, 0, st>>>(logits, bias, topk_idx,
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
                                int ctx_len, int m, bool is_sliding,
                                int swa_window, cudaStream_t st) {
  dim3 grid(24, m);
  mtp_block_attention_kernel<<<grid, 128, 0, st>>>(
      q, ctx_k, ctx_v, self_k, self_v, out, ctx_len, m, is_sliding, swa_window);
}

void launch_markov_rnn_step(const dev_bf16* state_in, dev_bf16* state_out,
                            int prev_id, const dev_bf16* markov_w1,
                            const dev_bf16* hstep, const dev_bf16* f_rnn,
                            const dev_bf16* rnn_w, const dev_bf16* rnn_b,
                            dev_bf16* latent_out, int R, int H,
                            cudaStream_t st) {
  markov_rnn_step_kernel<<<R, 128, 0, st>>>(state_in, state_out, prev_id,
                                            markov_w1, hstep, f_rnn, rnn_w,
                                            rnn_b, latent_out, R, H);
}

void launch_markov_combine_softcap(const dev_bf16* z_base,
                                   const dev_bf16* bias_raw,
                                   const dev_bf16* bfold, float* logits_out,
                                   int V, float cap, cudaStream_t st) {
  markov_combine_softcap_kernel<<<(V + kBlock - 1) / kBlock, kBlock, 0, st>>>(
      z_base, bias_raw, bfold, logits_out, V, cap);
}

}  // namespace umminfer::inkling2
