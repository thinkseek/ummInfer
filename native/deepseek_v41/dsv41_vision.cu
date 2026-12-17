// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA 32-layer DeepSeek-V4.1 Vision ViT + 2-layer Aligner.
// Exact math match to inference/vision.py & inference/image_processor.py:
//   - RMSNorm eps=1e-6 (FP32 variance, BF16 output)
//   - 2D NeoX half-split RoPE (rope_dim=32, theta=10000)
//   - Full bidirectional FlashAttention (scale=1/sqrt(64), FP32 online softmax)
//   - SwiGLU MLP (no bias, chunk(2) -> silu(gate) * up)
//   - Aligner 3x3 unfold in exact channel-first [c, dy, dx] order + exact erf GELU
#include "dsv41_vision.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace umminfer::deepseek_v41 {
namespace {

#define DSV41_CUDA_CHECK(expr)                                               \
  do {                                                                       \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
      std::ostringstream _oss;                                               \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "        \
           << cudaGetErrorString(_e);                                        \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

#define DSV41_CUBLAS_CHECK(expr)                                             \
  do {                                                                       \
    cublasStatus_t _s = (expr);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
      std::ostringstream _oss;                                               \
      _oss << "cuBLASLt error at " << __FILE__ << ":" << __LINE__            \
           << ": status=" << static_cast<int>(_s);                           \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

// ---- Host PIL-compatible bicubic resize & pad -------------------------------

inline double bicubic_filter(double x) {
  x = std::fabs(x);
  if (x < 1.0) {
    return ((1.5 * x - 2.5) * x) * x + 1.0;  // Catmull-Rom a = -0.5
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

struct ResampleTap {
  int start = 0;
  int count = 0;
  std::vector<float> weights;
};

std::vector<ResampleTap> compute_bicubic_taps(int src_len, int dst_len) {
  const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
  const double filter_scale = std::max(1.0, scale);
  const double support = 2.0 * filter_scale;

  std::vector<ResampleTap> taps(static_cast<size_t>(dst_len));
  for (int i = 0; i < dst_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale;
    int xmin = std::max(0, static_cast<int>(std::floor(center - support)));
    int xmax = std::min(src_len, static_cast<int>(std::ceil(center + support)));
    if (xmax <= xmin) {
      xmin = std::clamp(static_cast<int>(center), 0, src_len - 1);
      xmax = xmin + 1;
    }
    ResampleTap tap;
    tap.start = xmin;
    tap.count = xmax - xmin;
    tap.weights.resize(static_cast<size_t>(tap.count));
    double wsum = 0.0;
    for (int x = xmin; x < xmax; ++x) {
      double w = bicubic_filter(((static_cast<double>(x) + 0.5) - center) /
                                filter_scale);
      tap.weights[static_cast<size_t>(x - xmin)] = static_cast<float>(w);
      wsum += w;
    }
    if (wsum != 0.0) {
      const float inv = static_cast<float>(1.0 / wsum);
      for (float& w : tap.weights) w *= inv;
    }
    taps[static_cast<size_t>(i)] = std::move(tap);
  }
  return taps;
}

std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src, int src_h,
                                        int src_w, int dst_h, int dst_w) {
  if (src_h == dst_h && src_w == dst_w) {
    return std::vector<uint8_t>(
        src, src + static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * 3);
  }
  const auto x_taps = compute_bicubic_taps(src_w, dst_w);
  const auto y_taps = compute_bicubic_taps(src_h, dst_h);

  // Horizontal pass into FP32 [src_h, dst_w, 3].
  std::vector<float> tmp(static_cast<size_t>(src_h) *
                         static_cast<size_t>(dst_w) * 3);
  for (int y = 0; y < src_h; ++y) {
    const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
    float* drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const auto& t = x_taps[static_cast<size_t>(x)];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < t.count; ++k) {
        const float w = t.weights[static_cast<size_t>(k)];
        const uint8_t* px = srow + static_cast<size_t>(t.start + k) * 3;
        r += w * static_cast<float>(px[0]);
        g += w * static_cast<float>(px[1]);
        b += w * static_cast<float>(px[2]);
      }
      drow[x * 3 + 0] = r;
      drow[x * 3 + 1] = g;
      drow[x * 3 + 2] = b;
    }
  }

  // Vertical pass into uint8 [dst_h, dst_w, 3].
  std::vector<uint8_t> out(static_cast<size_t>(dst_h) *
                           static_cast<size_t>(dst_w) * 3);
  for (int y = 0; y < dst_h; ++y) {
    const auto& t = y_taps[static_cast<size_t>(y)];
    uint8_t* drow = out.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < t.count; ++k) {
        const float w = t.weights[static_cast<size_t>(k)];
        const float* px =
            tmp.data() + (static_cast<size_t>(t.start + k) * dst_w + x) * 3;
        r += w * px[0];
        g += w * px[1];
        b += w * px[2];
      }
      auto clamp_u8 = [](float v) -> uint8_t {
        int iv = static_cast<int>(std::floor(v + 0.5f));
        return static_cast<uint8_t>(std::clamp(iv, 0, 255));
      };
      drow[x * 3 + 0] = clamp_u8(r);
      drow[x * 3 + 1] = clamp_u8(g);
      drow[x * 3 + 2] = clamp_u8(b);
    }
  }
  return out;
}

// ---- CUDA Kernels -----------------------------------------------------------

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ w,
                                    __nv_bfloat16* __restrict__ out, int N,
                                    int D, float eps) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
  __nv_bfloat16* yr = out + static_cast<size_t>(row) * D;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sum_sq += v * v;
  }
  // Warp reduction + shared reduction
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  }
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    total = (lane < nwarps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
    }
    if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]);
    yr[i] = __float2bfloat16(v);
  }
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                     const __nv_bfloat16* __restrict__ bias,
                                     int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % static_cast<size_t>(D));
  y[idx] = __float2bfloat16(__bfloat162float(y[idx]) +
                            __bfloat162float(bias[col]));
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  float v = __bfloat162float(x[idx]) + __bfloat162float(y[idx]);
  if (bias != nullptr) {
    v += __bfloat162float(bias[idx % static_cast<size_t>(D)]);
  }
  x[idx] = __float2bfloat16(v);
}

// Precompute 2D RoPE cos/sin table [N, 32] matching vision.py::get_vision_cos_sin:
//   inv_freq[k] = 1 / theta^(2k / 32) for k in 0..15
//   freqs[p, 0..15]  = hpos * inv_freq[k]
//   freqs[p, 16..31] = wpos * inv_freq[k]
__global__ void compute_vision_rope_kernel(float* __restrict__ cos_tbl,
                                           float* __restrict__ sin_tbl,
                                           int n_h, int n_w, float theta) {
  const int p = blockIdx.x;
  const int k = threadIdx.x;  // 0..31
  const int N = n_h * n_w;
  if (p >= N || k >= 32) return;
  const int hpos = p / n_w;
  const int wpos = p % n_w;
  const int half = k & 15;
  const float pos = (k < 16) ? static_cast<float>(hpos) : static_cast<float>(wpos);
  const float inv_freq =
      1.0f / powf(theta, static_cast<float>(2 * half) / 32.0f);
  const float angle = pos * inv_freq;
  cos_tbl[p * 32 + k] = cosf(angle);
  sin_tbl[p * 32 + k] = sinf(angle);
}

// Split fused qkv [N, 3 * D] (with optional bias [3 * D]) into head-major
// Q, K, V [H, N, 64], applying NeoX half-split 2D RoPE to Q and K.
// Matches vision.py::Attention::forward exactly.
__global__ void split_qkv_rope2d_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int N, int H) {
  // Grid: (N, H), block: 32 threads (each thread handles pair (d, d+32)).
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..31
  if (p >= N || h >= H || d >= 32) return;

  const int D = H * 64;  // 1024
  const int h_off = h * 64;
  const __nv_bfloat16* row = qkv + static_cast<size_t>(p) * (3 * D);

  const float c = cos_tbl[p * 32 + d];
  const float s = sin_tbl[p * 32 + d];

  const size_t dst_base =
      (static_cast<size_t>(h) * static_cast<size_t>(N) + static_cast<size_t>(p)) *
      64;

  // Q
  {
    const int i1 = h_off + d;
    const int i2 = h_off + d + 32;
    float x1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float x2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    q_out[dst_base + d] = __float2bfloat16(x1 * c - x2 * s);
    q_out[dst_base + d + 32] = __float2bfloat16(x2 * c + x1 * s);
  }
  // K
  {
    const int i1 = D + h_off + d;
    const int i2 = D + h_off + d + 32;
    float x1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float x2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    k_out[dst_base + d] = __float2bfloat16(x1 * c - x2 * s);
    k_out[dst_base + d + 32] = __float2bfloat16(x2 * c + x1 * s);
  }
  // V (no RoPE)
  {
    const int i1 = 2 * D + h_off + d;
    const int i2 = 2 * D + h_off + d + 32;
    float v1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float v2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    v_out[dst_base + d] = __float2bfloat16(v1);
    v_out[dst_base + d + 32] = __float2bfloat16(v2);
  }
}

// Pack two __nv_bfloat16 values into a single uint32_t for mma.m16n8k16.
__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo,
                                                __nv_bfloat16 hi) {
  uint16_t a = __bfloat16_as_ushort(lo);
  uint16_t b = __bfloat16_as_ushort(hi);
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1,
                                                  float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1,
                                                  float c0, float c1, float c2,
                                                  float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
}

// SM90 Tensor Core FlashAttention-2 (mma.sync.aligned.m16n8k16 BF16 -> FP32)
// for full bidirectional Vision attention (H=16, D=64).
// Q, K, V: [H, N, 64] BF16 -> O: [N, H * 64] BF16.
// CTA: BQ=64 query rows (4 warps = 128 threads, 16 Q rows per warp), BK=64 K/V tile.
// Zero N*N allocation; direct register-to-register S->P->O handoff (zero P SMEM).
__global__ void vision_flash_attn_tc_d64_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int N,
    int H, float scale) {
  constexpr int BQ = 64;
  constexpr int BK = 64;
  constexpr int SM_STRIDE = 72;  // 64 + 8 padding eliminates SMEM bank conflicts

  const int q_block = blockIdx.x * BQ;
  const int h = blockIdx.y;
  if (h >= H) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const size_t head_stride = static_cast<size_t>(N) * 64;
  const __nv_bfloat16* Qh = Q + static_cast<size_t>(h) * head_stride;
  const __nv_bfloat16* Kh = K + static_cast<size_t>(h) * head_stride;
  const __nv_bfloat16* Vh = V + static_cast<size_t>(h) * head_stride;

  // Load this warp's 16x64 Q tile directly into 16 uint32_t registers (4 k-chunks x 4 regs).
  uint32_t q_reg[4][4];
  const int q_r0 = q_block + warp * 16 + g;
  const int q_r1 = q_r0 + 8;
  #pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int c0 = kc * 16 + 2 * t;
    const int c1 = c0 + 8;
    if (q_r0 < N) {
      const __nv_bfloat16* row0 = Qh + static_cast<size_t>(q_r0) * 64;
      q_reg[kc][0] = pack_bf16x2(row0[c0], row0[c0 + 1]);
      q_reg[kc][2] = pack_bf16x2(row0[c1], row0[c1 + 1]);
    } else {
      q_reg[kc][0] = 0u;
      q_reg[kc][2] = 0u;
    }
    if (q_r1 < N) {
      const __nv_bfloat16* row1 = Qh + static_cast<size_t>(q_r1) * 64;
      q_reg[kc][1] = pack_bf16x2(row1[c0], row1[c0 + 1]);
      q_reg[kc][3] = pack_bf16x2(row1[c1], row1[c1 + 1]);
    } else {
      q_reg[kc][1] = 0u;
      q_reg[kc][3] = 0u;
    }
  }

  float o_acc[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    o_acc[nt][0] = 0.0f;
    o_acc[nt][1] = 0.0f;
    o_acc[nt][2] = 0.0f;
    o_acc[nt][3] = 0.0f;
  }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

  __shared__ alignas(16) __nv_bfloat16 Ks[BK][SM_STRIDE];
  __shared__ alignas(16) __nv_bfloat16 Vs[BK][SM_STRIDE];

  // Pre-multiply softmax scale by log2(e) so online softmax uses single-cycle exp2f.
  const float scale_log2 = scale * 1.4426950408889634f;

  for (int k_base = 0; k_base < N; k_base += BK) {
    const int tile_k = min(BK, N - k_base);

    // Cooperative vectorized 64-bit load of BK x 64 K and V tiles into SMEM.
    for (int idx = tid; idx < BK * 16; idx += 128) {
      const int kr = idx >> 4;         // 0..63
      const int kc = (idx & 15) << 2;  // 0, 4, ..., 60
      if (kr < tile_k) {
        const size_t g_off = static_cast<size_t>(k_base + kr) * 64 + kc;
        *reinterpret_cast<uint2*>(&Ks[kr][kc]) =
            *reinterpret_cast<const uint2*>(Kh + g_off);
        *reinterpret_cast<uint2*>(&Vs[kr][kc]) =
            *reinterpret_cast<const uint2*>(Vh + g_off);
      } else {
        *reinterpret_cast<uint2*>(&Ks[kr][kc]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&Vs[kr][kc]) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    // 1. S[16, 64] = Q[16, 64] @ K[64, 64]^T via 8 x 4 = 32 m16n8k16 ops.
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = 0.0f;
      s_acc[nt][1] = 0.0f;
      s_acc[nt][2] = 0.0f;
      s_acc[nt][3] = 0.0f;
      const int kn = nt * 8 + g;
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int c0 = kc * 16 + 2 * t;
        const int c1 = c0 + 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[kn][c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[kn][c1]);
        mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                          q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3],
                          b0, b1,
                          s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }

    // 2. Scale by log2(e)/sqrt(d), mask out-of-bounds keys (>= tile_k), compute tile row-max.
    float tm0 = -1e30f;
    float tm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int k_c0 = nt * 8 + 2 * t;
      const int k_c1 = k_c0 + 1;
      s_acc[nt][0] = (k_c0 < tile_k) ? (s_acc[nt][0] * scale_log2) : -1e30f;
      s_acc[nt][1] = (k_c1 < tile_k) ? (s_acc[nt][1] * scale_log2) : -1e30f;
      s_acc[nt][2] = (k_c0 < tile_k) ? (s_acc[nt][2] * scale_log2) : -1e30f;
      s_acc[nt][3] = (k_c1 < tile_k) ? (s_acc[nt][3] * scale_log2) : -1e30f;
      tm0 = fmaxf(tm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));

    const float m0_new = fmaxf(m0, tm0);
    const float m1_new = fmaxf(m1, tm1);
    const float alpha0 = exp2f(m0 - m0_new);
    const float alpha1 = exp2f(m1 - m1_new);

    // Rescale previous O accumulators.
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o_acc[nt][0] *= alpha0;
      o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1;
      o_acc[nt][3] *= alpha1;
    }

    // 3. Exponentiate S -> P directly into m16n8k16 A-fragment registers & sum tile row-exp.
    float tl0 = 0.0f;
    float tl1 = 0.0f;
    uint32_t p_reg[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int n0 = 2 * kc;
      const int n1 = n0 + 1;
      const int k_a0 = n0 * 8 + 2 * t;
      const int k_a1 = k_a0 + 1;
      const int k_b0 = n1 * 8 + 2 * t;
      const int k_b1 = k_b0 + 1;

      const float p00 = (k_a0 < tile_k) ? exp2f(s_acc[n0][0] - m0_new) : 0.0f;
      const float p01 = (k_a1 < tile_k) ? exp2f(s_acc[n0][1] - m0_new) : 0.0f;
      const float p10 = (k_a0 < tile_k) ? exp2f(s_acc[n0][2] - m1_new) : 0.0f;
      const float p11 = (k_a1 < tile_k) ? exp2f(s_acc[n0][3] - m1_new) : 0.0f;

      const float p02 = (k_b0 < tile_k) ? exp2f(s_acc[n1][0] - m0_new) : 0.0f;
      const float p03 = (k_b1 < tile_k) ? exp2f(s_acc[n1][1] - m0_new) : 0.0f;
      const float p12 = (k_b0 < tile_k) ? exp2f(s_acc[n1][2] - m1_new) : 0.0f;
      const float p13 = (k_b1 < tile_k) ? exp2f(s_acc[n1][3] - m1_new) : 0.0f;

      tl0 += p00 + p01 + p02 + p03;
      tl1 += p10 + p11 + p12 + p13;

      p_reg[kc][0] = pack_bf16x2(__float2bfloat16(p00), __float2bfloat16(p01));
      p_reg[kc][1] = pack_bf16x2(__float2bfloat16(p10), __float2bfloat16(p11));
      p_reg[kc][2] = pack_bf16x2(__float2bfloat16(p02), __float2bfloat16(p03));
      p_reg[kc][3] = pack_bf16x2(__float2bfloat16(p12), __float2bfloat16(p13));
    }
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = m0_new;
    m1 = m1_new;

    // 4. O[16, 64] += P[16, 64] @ V[64, 64] via 8 x 4 = 32 m16n8k16 ops.
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dn = nt * 8 + g;
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int k0 = kc * 16 + 2 * t;
        const int k1 = k0 + 8;
        const uint32_t vb0 = pack_bf16x2(Vs[k0][dn], Vs[k0 + 1][dn]);
        const uint32_t vb1 = pack_bf16x2(Vs[k1][dn], Vs[k1 + 1][dn]);
        mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                          p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
                          vb0, vb1,
                          o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
      }
    }
    __syncthreads();
  }

  // Write normalized BF16 output directly to O[N, H * 64].
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (q_r0 < N) {
    __nv_bfloat16* dst0 =
        O + static_cast<size_t>(q_r0) * (H * 64) + static_cast<size_t>(h) * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dc = nt * 8 + 2 * t;
      dst0[dc] = __float2bfloat16(o_acc[nt][0] * inv_l0);
      dst0[dc + 1] = __float2bfloat16(o_acc[nt][1] * inv_l0);
    }
  }
  if (q_r1 < N) {
    __nv_bfloat16* dst1 =
        O + static_cast<size_t>(q_r1) * (H * 64) + static_cast<size_t>(h) * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dc = nt * 8 + 2 * t;
      dst1[dc] = __float2bfloat16(o_acc[nt][2] * inv_l1);
      dst1[dc + 1] = __float2bfloat16(o_acc[nt][3] * inv_l1);
    }
  }
}

// SwiGLU over w1 output [N, 2 * inter]: gate = x[:, :inter], up = x[:, inter:].
__global__ void swiglu_split_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                         __nv_bfloat16* __restrict__ out, int N,
                                         int inter) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * inter;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<size_t>(inter));
  const int col = static_cast<int>(idx % static_cast<size_t>(inter));
  const __nv_bfloat16* src = in + static_cast<size_t>(row) * (2 * inter);
  const float g = __bfloat162float(src[col]);
  const float u = __bfloat162float(src[col + inter]);
  const float silu = g / (1.0f + expf(-g));
  out[idx] = __float2bfloat16(silu * u);
}

// Exact Aligner 3x3 unfold matching vision.py::Aligner::forward:
//   x = x.view(n_h, n_w, C).permute(2, 0, 1)  # [C, n_h, n_w]
//   x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
//   x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
// Output [n_llm_h * n_llm_w, C * r * r] ordered as [c, dy, dx] (channel-first!).
__global__ void aligner_unfold_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                           __nv_bfloat16* __restrict__ out,
                                           int n_vit_h, int n_vit_w,
                                           int n_llm_h, int n_llm_w, int C,
                                           int r) {
  const int out_tok = blockIdx.x;
  const int n_out = n_llm_h * n_llm_w;
  if (out_tok >= n_out) return;

  const int oh = out_tok / n_llm_w;
  const int ow = out_tok % n_llm_w;
  const int r2 = r * r;
  const int out_dim = C * r2;
  __nv_bfloat16* dst = out + static_cast<size_t>(out_tok) * out_dim;

  for (int idx = threadIdx.x; idx < out_dim; idx += blockDim.x) {
    const int c = idx / r2;
    const int rem = idx % r2;
    const int dy = rem / r;
    const int dx = rem % r;
    const int ih = oh * r + dy;
    const int iw = ow * r + dx;
    if (ih < n_vit_h && iw < n_vit_w) {
      dst[idx] =
          in[(static_cast<size_t>(ih) * n_vit_w + static_cast<size_t>(iw)) * C +
             c];
    } else {
      dst[idx] = __float2bfloat16(0.0f);
    }
  }
}

// Exact erf GELU + bias matching F.gelu(w1(x) + b1, approximate='none').
__global__ void bias_gelu_erf_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                          const __nv_bfloat16* __restrict__ bias,
                                          int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % static_cast<size_t>(D));
  const float x = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
  const float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
  y[idx] = __float2bfloat16(g);
}

// Assemble full image span [n_llm_h * (n_llm_w + 1) + 2, 5120] on device.
__global__ void build_image_span_bf16_kernel(
    const __nv_bfloat16* __restrict__ aligned,
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_newline,
    const __nv_bfloat16* __restrict__ img_end, __nv_bfloat16* __restrict__ out,
    int n_llm_h, int n_llm_w, int D) {
  const int span_pos = blockIdx.x;
  const int total_span = n_llm_h * (n_llm_w + 1) + 2;
  if (span_pos >= total_span) return;

  const __nv_bfloat16* src = nullptr;
  if (span_pos == 0) {
    src = img_start;
  } else if (span_pos == total_span - 1) {
    src = img_end;
  } else {
    const int rel = span_pos - 1;
    const int row = rel / (n_llm_w + 1);
    const int col = rel % (n_llm_w + 1);
    if (col == n_llm_w) {
      src = img_newline;
    } else {
      src = aligned +
            static_cast<size_t>(row * n_llm_w + col) * static_cast<size_t>(D);
    }
  }
  __nv_bfloat16* dst = out + static_cast<size_t>(span_pos) * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ in,
                                    float* __restrict__ out, size_t n) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __bfloat162float(in[idx]);
}

struct VitBlockWeights {
  __nv_bfloat16* norm1_w = nullptr;  // [1024]
  __nv_bfloat16* wqkv_w = nullptr;   // [3072, 1024]
  __nv_bfloat16* wqkv_b = nullptr;   // [3072]
  __nv_bfloat16* wo_w = nullptr;     // [1024, 1024]
  __nv_bfloat16* wo_b = nullptr;     // [1024]
  __nv_bfloat16* norm2_w = nullptr;  // [1024]
  __nv_bfloat16* mlp_w1 = nullptr;   // [5632, 1024]
  __nv_bfloat16* mlp_w2 = nullptr;   // [1024, 2816]
};

struct GemmKey {
  int M, N, K;
  bool operator==(const GemmKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct GemmKeyHash {
  size_t operator()(const GemmKey& k) const {
    return (static_cast<size_t>(k.M) * 73856093ULL) ^
           (static_cast<size_t>(k.N) * 19349663ULL) ^
           (static_cast<size_t>(k.K) * 83492791ULL);
  }
};
struct CachedGemmPlan {
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
};

}  // namespace

// ---- Host preprocessing API -------------------------------------------------

VisionImagePlan plan_vision_image_grid(int width, int height,
                                       const Dsv41VisionConfig& vc) {
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("vision image dimensions must be positive");
  }
  const int p = vc.patch_size;
  const int r = vc.downsample_ratio;
  const int max_n_token = vc.max_image_tokens;

  int w = width;
  int h = height;
  if (vc.max_wh_ratio.has_value() &&
      static_cast<double>(w) > static_cast<double>(h) * (*vc.max_wh_ratio)) {
    w = static_cast<int>(static_cast<double>(h) * (*vc.max_wh_ratio));
  }
  if (static_cast<int64_t>(w) * static_cast<int64_t>(h) < vc.min_pixels) {
    const double ratio =
        std::sqrt(static_cast<double>(vc.min_pixels) /
                  (static_cast<double>(w) * static_cast<double>(h)));
    w = static_cast<int>(static_cast<double>(w) * ratio);
    h = static_cast<int>(static_cast<double>(h) * ratio);
  }
  int best_w = ((w + p - 1) / p) * p;
  int best_h = ((h + p - 1) / p) * p;

  auto llm_grid = [&](int bh, int bw) -> std::pair<int, int> {
    return {((bh / p) + r - 1) / r, ((bw / p) + r - 1) / r};
  };
  auto num_tok = [](int nh, int nw) -> int { return nh * (nw + 1) + 2; };

  auto [n_llm_h, n_llm_w] = llm_grid(best_h, best_w);
  if (num_tok(n_llm_h, n_llm_w) > max_n_token) {
    const double asp = static_cast<double>(h) / static_cast<double>(w);
    const double max_w_f =
        std::sqrt(static_cast<double>(max_n_token - 2) / asp + 0.25) - 0.5;
    const double max_h_f = max_w_f * asp;
    const int cell = p * r;
    if (max_w_f < 1.0) {
      best_h = ((max_n_token - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_n_token - 3) * cell;
    } else {
      const double beta =
          std::min(std::floor(max_w_f) * cell / static_cast<double>(w),
                   std::floor(max_h_f) * cell / static_cast<double>(h));
      best_h = static_cast<int>(std::floor(h * beta / p)) * p;
      best_w = static_cast<int>(std::floor(w * beta / p)) * p;
    }
    std::tie(n_llm_h, n_llm_w) = llm_grid(best_h, best_w);
  }

  VisionImagePlan plan;
  plan.orig_width = width;
  plan.orig_height = height;
  plan.best_width = best_w;
  plan.best_height = best_h;
  plan.n_vit_h = best_h / p;
  plan.n_vit_w = best_w / p;
  plan.n_llm_h = n_llm_h;
  plan.n_llm_w = n_llm_w;
  return plan;
}

std::vector<ImageTokenType> build_image_token_types(int n_llm_h, int n_llm_w) {
  std::vector<ImageTokenType> types;
  types.reserve(static_cast<size_t>(n_llm_h * (n_llm_w + 1) + 2));
  types.push_back(ImageTokenType::ImageStart);
  for (int r = 0; r < n_llm_h; ++r) {
    for (int c = 0; c < n_llm_w; ++c) types.push_back(ImageTokenType::Image);
    types.push_back(ImageTokenType::ImageNewLine);
  }
  types.push_back(ImageTokenType::ImageEnd);
  return types;
}

PreprocessedVisionImage preprocess_rgb_to_vision_patches(
    const uint8_t* rgb_hwc, int height, int width,
    const Dsv41VisionConfig& vc) {
  PreprocessedVisionImage out;
  out.plan = plan_vision_image_grid(width, height, vc);
  out.token_types =
      build_image_token_types(out.plan.n_llm_h, out.plan.n_llm_w);

  const int bw = out.plan.best_width;
  const int bh = out.plan.best_height;
  const int p = vc.patch_size;

  std::vector<uint8_t> canvas;
  if (vc.max_wh_ratio.has_value() &&
      static_cast<double>(width) >= (*vc.max_wh_ratio) * height) {
    canvas = resize_rgb_bicubic(rgb_hwc, height, width, bh, bw);
  } else {
    // PIL ImageOps.pad(image, (bw, bh), color=(127, 127, 127), centering=(0.5, 0.5))
    const double x_ratio = static_cast<double>(bw) / static_cast<double>(width);
    const double y_ratio = static_cast<double>(bh) / static_cast<double>(height);
    int rw = bw, rh = bh;
    if (x_ratio < y_ratio) {
      rw = bw;
      rh = std::max(1, std::min(bh, static_cast<int>(std::llround(height * x_ratio))));
    } else {
      rh = bh;
      rw = std::max(1, std::min(bw, static_cast<int>(std::llround(width * y_ratio))));
    }
    auto resized = resize_rgb_bicubic(rgb_hwc, height, width, rh, rw);
    canvas.assign(static_cast<size_t>(bh) * static_cast<size_t>(bw) * 3, 127u);
    const int off_x = (bw - rw) / 2;
    const int off_y = (bh - rh) / 2;
    for (int y = 0; y < rh; ++y) {
      std::memcpy(
          canvas.data() +
              (static_cast<size_t>(off_y + y) * bw + off_x) * 3,
          resized.data() + static_cast<size_t>(y) * rw * 3,
          static_cast<size_t>(rw) * 3);
    }
  }

  // Normalize ((x / 255.0) - 0.5) / 0.5 -> BF16 and reshape to [n_vit_h * n_vit_w, 3, p, p].
  const int n_patches = out.plan.num_vit_patches();
  const int patch_dim = 3 * p * p;
  out.patches_bf16.resize(static_cast<size_t>(n_patches) * patch_dim);
  for (int ph = 0; ph < out.plan.n_vit_h; ++ph) {
    for (int pw = 0; pw < out.plan.n_vit_w; ++pw) {
      uint16_t* dst =
          out.patches_bf16.data() +
          static_cast<size_t>(ph * out.plan.n_vit_w + pw) * patch_dim;
      for (int c = 0; c < 3; ++c) {
        for (int py = 0; py < p; ++py) {
          const int sy = ph * p + py;
          for (int px = 0; px < p; ++px) {
            const int sx = pw * p + px;
            const uint8_t u =
                canvas[(static_cast<size_t>(sy) * bw + sx) * 3 + c];
            const float norm = ((static_cast<float>(u) / 255.0f) - 0.5f) / 0.5f;
            dst[(c * p + py) * p + px] = float_to_bf16_bits(norm);
          }
        }
      }
    }
  }
  return out;
}

// ---- CUDA Vision Encoder Implementation -------------------------------------

struct Dsv41VisionEncoder::Impl {
  Dsv41Config cfg;
  int device_id = 0;

  cublasLtHandle_t lt_handle = nullptr;
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  void* lt_ws = nullptr;
  size_t lt_ws_bytes = 32u << 20;
  cudaStream_t own_stream = nullptr;

  std::vector<void*> weight_allocs;
  size_t weights_vram_bytes = 0;

  // Weights on device (BF16)
  __nv_bfloat16* patch_w = nullptr;       // [1024, 588]
  __nv_bfloat16* patch_b = nullptr;       // [1024]
  std::vector<VitBlockWeights> blocks;    // 32 layers
  __nv_bfloat16* final_norm_w = nullptr;  // [1024]
  __nv_bfloat16* align_w1 = nullptr;      // [5120, 9216]
  __nv_bfloat16* align_b1 = nullptr;      // [5120]
  __nv_bfloat16* align_w2 = nullptr;      // [5120, 5120]
  __nv_bfloat16* align_b2 = nullptr;      // [5120]

  // Optional learned span delimiters [5120]
  __nv_bfloat16* image_start = nullptr;
  __nv_bfloat16* image_newline = nullptr;
  __nv_bfloat16* image_end = nullptr;

  // Grow-only reusable workspace
  int ws_cap_patches = 0;
  int ws_cap_llm_toks = 0;
  int ws_cap_span_toks = 0;
  size_t ws_vram_bytes = 0;

  __nv_bfloat16* ws_patches = nullptr;     // [N, 588]
  __nv_bfloat16* ws_hidden = nullptr;      // [N, 1024]
  __nv_bfloat16* ws_norm = nullptr;        // [N, 1024]
  __nv_bfloat16* ws_qkv = nullptr;         // [N, 3072]
  __nv_bfloat16* ws_q = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_k = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_v = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_attn_out = nullptr;    // [N, 1024]
  __nv_bfloat16* ws_proj = nullptr;        // [N, 1024]
  __nv_bfloat16* ws_mlp_w1 = nullptr;      // [N, 5632]
  __nv_bfloat16* ws_mlp_act = nullptr;     // [N, 2816]
  float* ws_cos = nullptr;                 // [N, 32]
  float* ws_sin = nullptr;                 // [N, 32]
  __nv_bfloat16* ws_unfold = nullptr;      // [M_llm, 9216]
  __nv_bfloat16* ws_align_mid = nullptr;   // [M_llm, 5120]
  __nv_bfloat16* ws_align_out = nullptr;   // [M_llm, 5120]
  __nv_bfloat16* ws_span_out = nullptr;    // [M_span, 5120]
  float* ws_fp32_out = nullptr;            // [M_llm, 5120]

  std::unordered_map<GemmKey, CachedGemmPlan, GemmKeyHash> gemm_cache;

  ~Impl() {
    cudaSetDevice(device_id);
    for (auto& kv : gemm_cache) {
      if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
      if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
      if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
    }
    gemm_cache.clear();
    free_workspace();
    for (void* p : weight_allocs) {
      if (p) cudaFree(p);
    }
    if (lt_ws) cudaFree(lt_ws);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    if (lt_handle) cublasLtDestroy(lt_handle);
    if (own_stream) cudaStreamDestroy(own_stream);
  }

  void free_workspace() {
    auto df = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    df(ws_patches);
    df(ws_hidden);
    df(ws_norm);
    df(ws_qkv);
    df(ws_q);
    df(ws_k);
    df(ws_v);
    df(ws_attn_out);
    df(ws_proj);
    df(ws_mlp_w1);
    df(ws_mlp_act);
    df(ws_cos);
    df(ws_sin);
    df(ws_unfold);
    df(ws_align_mid);
    df(ws_align_out);
    df(ws_span_out);
    df(ws_fp32_out);
    ws_cap_patches = 0;
    ws_cap_llm_toks = 0;
    ws_cap_span_toks = 0;
    ws_vram_bytes = 0;
  }

  __nv_bfloat16* upload_bf16(const Dsv41Safetensors& st,
                             const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("vision weight not BF16: " + name);
    }
    void* dev = nullptr;
    DSV41_CUDA_CHECK(cudaMalloc(&dev, info.byte_size));
    weight_allocs.push_back(dev);
    weights_vram_bytes += info.byte_size;
    DSV41_CUDA_CHECK(
        cudaMemcpy(dev, st.host_ptr(info), info.byte_size, cudaMemcpyHostToDevice));
    return static_cast<__nv_bfloat16*>(dev);
  }

  void init_cublas() {
    DSV41_CUDA_CHECK(cudaSetDevice(device_id));
    DSV41_CUDA_CHECK(cudaStreamCreate(&own_stream));
    DSV41_CUBLAS_CHECK(cublasLtCreate(&lt_handle));
    DSV41_CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    DSV41_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
        sizeof(lt_ws_bytes)));
    DSV41_CUDA_CHECK(cudaMalloc(&lt_ws, lt_ws_bytes));
  }

  void load_weights(const Dsv41Safetensors& st) {
    const auto& vc = cfg.vision_config;
    patch_w = upload_bf16(st, "vision.patch_embed.proj.weight");
    patch_b = upload_bf16(st, "vision.patch_embed.proj.bias");
    blocks.resize(static_cast<size_t>(vc.num_hidden_layers));
    for (int l = 0; l < vc.num_hidden_layers; ++l) {
      const std::string pfx = "vision.blocks." + std::to_string(l) + ".";
      auto& b = blocks[static_cast<size_t>(l)];
      b.norm1_w = upload_bf16(st, pfx + "norm1.weight");
      b.wqkv_w = upload_bf16(st, pfx + "attn.wqkv.weight");
      b.wqkv_b = upload_bf16(st, pfx + "attn.wqkv.bias");
      b.wo_w = upload_bf16(st, pfx + "attn.wo.weight");
      b.wo_b = upload_bf16(st, pfx + "attn.wo.bias");
      b.norm2_w = upload_bf16(st, pfx + "norm2.weight");
      b.mlp_w1 = upload_bf16(st, pfx + "mlp.w1.weight");
      b.mlp_w2 = upload_bf16(st, pfx + "mlp.w2.weight");
    }
    final_norm_w = upload_bf16(st, "vision.norm.weight");
    align_w1 = upload_bf16(st, "aligner.w1.weight");
    align_b1 = upload_bf16(st, "aligner.w1.bias");
    align_w2 = upload_bf16(st, "aligner.w2.weight");
    align_b2 = upload_bf16(st, "aligner.w2.bias");

    if (st.contains("image_start") && st.contains("image_newline") &&
        st.contains("image_end")) {
      image_start = upload_bf16(st, "image_start");
      image_newline = upload_bf16(st, "image_newline");
      image_end = upload_bf16(st, "image_end");
    }
  }

  void ensure_workspace(int n_patches, int n_llm_toks, int n_span_toks) {
    if (n_patches <= ws_cap_patches && n_llm_toks <= ws_cap_llm_toks &&
        n_span_toks <= ws_cap_span_toks) {
      return;
    }
    free_workspace();
    const auto& vc = cfg.vision_config;
    const int D = vc.hidden_size;            // 1024
    const int I = vc.intermediate_size;      // 2816
    const int Pdim = vc.patch_in_dim();      // 588
    const int Adim = vc.aligner_in_dim();    // 9216
    const int Ldim = cfg.text_config.hidden_size;  // 5120

    ws_cap_patches = std::max(n_patches, 1024);
    ws_cap_llm_toks = std::max(n_llm_toks, 256);
    ws_cap_span_toks = std::max(n_span_toks, 512);

    auto dalloc = [&](auto*& ptr, size_t elems) {
      const size_t bytes = elems * sizeof(*ptr);
      DSV41_CUDA_CHECK(cudaMalloc(&ptr, bytes));
      ws_vram_bytes += bytes;
    };

    const size_t np = static_cast<size_t>(ws_cap_patches);
    const size_t nl = static_cast<size_t>(ws_cap_llm_toks);
    const size_t ns = static_cast<size_t>(ws_cap_span_toks);

    dalloc(ws_patches, np * Pdim);
    dalloc(ws_hidden, np * D);
    dalloc(ws_norm, np * D);
    dalloc(ws_qkv, np * 3 * D);
    dalloc(ws_q, np * D);
    dalloc(ws_k, np * D);
    dalloc(ws_v, np * D);
    dalloc(ws_attn_out, np * D);
    dalloc(ws_proj, np * D);
    dalloc(ws_mlp_w1, np * 2 * I);
    dalloc(ws_mlp_act, np * I);
    dalloc(ws_cos, np * 32);
    dalloc(ws_sin, np * 32);
    dalloc(ws_unfold, nl * Adim);
    dalloc(ws_align_mid, nl * Ldim);
    dalloc(ws_align_out, nl * Ldim);
    dalloc(ws_span_out, ns * Ldim);
    dalloc(ws_fp32_out, nl * Ldim);
  }

  // Row-major Y[M, N] = X[M, K] @ W[N, K]^T via cached col-major cuBLASLt plan.
  void gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W,
                 __nv_bfloat16* Y, int M, int N, int K, cudaStream_t stream) {
    GemmKey key{M, N, K};
    auto it = gemm_cache.find(key);
    if (it == gemm_cache.end()) {
      CachedGemmPlan plan;
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K));
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K));
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M, N));
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      DSV41_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
          lt_handle, op_desc, plan.a_desc, plan.b_desc, plan.c_desc,
          plan.c_desc, pref, 1, &heur, &returned));
      if (returned == 0) {
        cublasLtMatrixLayoutDestroy(plan.a_desc);
        cublasLtMatrixLayoutDestroy(plan.b_desc);
        cublasLtMatrixLayoutDestroy(plan.c_desc);
        throw std::runtime_error("cuBLASLt found no algorithm for vision GEMM");
      }
      plan.algo = heur.algo;
      it = gemm_cache.emplace(key, plan).first;
    }

    const auto& plan = it->second;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    DSV41_CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc, &alpha, W, plan.a_desc,
                                      X, plan.b_desc, &beta, Y, plan.c_desc, Y,
                                      plan.c_desc, &plan.algo, lt_ws,
                                      lt_ws_bytes, stream));
  }

  void run_vit_and_aligner(const uint16_t* patches_bf16_host, int n_vit_h,
                           int n_vit_w, cudaStream_t stream) {
    const auto& vc = cfg.vision_config;
    const int D = vc.hidden_size;            // 1024
    const int H = vc.num_attention_heads;    // 16
    const int I = vc.intermediate_size;      // 2816
    const int Pdim = vc.patch_in_dim();      // 588
    const int r = vc.downsample_ratio;       // 3
    const int Adim = vc.aligner_in_dim();    // 9216
    const int Ldim = cfg.text_config.hidden_size;  // 5120
    const int N = n_vit_h * n_vit_w;
    const int n_llm_h = (n_vit_h + r - 1) / r;
    const int n_llm_w = (n_vit_w + r - 1) / r;
    const int M_llm = n_llm_h * n_llm_w;
    const int M_span = n_llm_h * (n_llm_w + 1) + 2;

    ensure_workspace(N, M_llm, M_span);

    // 1. Copy patches to device & run PatchEmbed (Linear 588 -> 1024 + bias)
    DSV41_CUDA_CHECK(cudaMemcpyAsync(
        ws_patches, patches_bf16_host,
        static_cast<size_t>(N) * Pdim * sizeof(uint16_t),
        cudaMemcpyHostToDevice, stream));
    gemm_bf16(ws_patches, patch_w, ws_hidden, N, D, Pdim, stream);
    {
      const int total = N * D;
      add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_hidden, patch_b, N, D);
    }

    // 2. Precompute 2D RoPE cos/sin [N, 32]
    compute_vision_rope_kernel<<<N, 32, 0, stream>>>(ws_cos, ws_sin, n_vit_h,
                                                     n_vit_w, vc.rope_theta);

    // 3. 32 Transformer blocks
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(vc.head_dim()));
    constexpr float kVitEps = 1e-6f;
    for (int l = 0; l < vc.num_hidden_layers; ++l) {
      const auto& blk = blocks[static_cast<size_t>(l)];

      // norm1 -> wqkv -> split + 2D RoPE -> FlashAttn -> wo + bias + residual
      rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, blk.norm1_w,
                                                 ws_norm, N, D, kVitEps);
      gemm_bf16(ws_norm, blk.wqkv_w, ws_qkv, N, 3 * D, D, stream);
      split_qkv_rope2d_kernel<<<dim3(N, H), 32, 0, stream>>>(
          ws_qkv, blk.wqkv_b, ws_cos, ws_sin, ws_q, ws_k, ws_v, N, H);
      vision_flash_attn_tc_d64_kernel
          <<<dim3((N + 63) / 64, H), 128, 0, stream>>>(ws_q, ws_k, ws_v,
                                                       ws_attn_out, N, H,
                                                       attn_scale);
      gemm_bf16(ws_attn_out, blk.wo_w, ws_proj, N, D, D, stream);
      {
        const int total = N * D;
        residual_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_hidden, ws_proj, blk.wo_b, N, D);
      }

      // norm2 -> w1 (no bias) -> SwiGLU -> w2 (no bias) + residual
      rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, blk.norm2_w,
                                                 ws_norm, N, D, kVitEps);
      gemm_bf16(ws_norm, blk.mlp_w1, ws_mlp_w1, N, 2 * I, D, stream);
      {
        const int total = N * I;
        swiglu_split_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_mlp_w1, ws_mlp_act, N, I);
      }
      gemm_bf16(ws_mlp_act, blk.mlp_w2, ws_proj, N, D, I, stream);
      {
        const int total = N * D;
        residual_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_hidden, ws_proj, nullptr, N, D);
      }
    }

    // 4. Final ViT RMSNorm (eps=1e-6)
    rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, final_norm_w,
                                               ws_norm, N, D, kVitEps);

    // 5. Aligner: 3x3 channel-first unfold -> w1 + b1 + erf-GELU -> w2 + b2
    aligner_unfold_bf16_kernel<<<M_llm, 256, 0, stream>>>(
        ws_norm, ws_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w, D, r);
    gemm_bf16(ws_unfold, align_w1, ws_align_mid, M_llm, Ldim, Adim, stream);
    {
      const int total = M_llm * Ldim;
      bias_gelu_erf_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_align_mid, align_b1, M_llm, Ldim);
    }
    gemm_bf16(ws_align_mid, align_w2, ws_align_out, M_llm, Ldim, Ldim, stream);
    {
      const int total = M_llm * Ldim;
      add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_align_out, align_b2, M_llm, Ldim);
    }
  }
};

Dsv41VisionEncoder::Dsv41VisionEncoder(const Dsv41Config& cfg,
                                       const std::string& model_dir,
                                       int device_id) {
  // Open only the shards that hold vision.*, aligner.*, or image_* tensors.
  SafetensorsOpenOptions opts;
  opts.use_mmap = true;
  opts.allow_missing_shards = true;
  const std::string index_path = model_dir + "/model.safetensors.index.json";
  std::ifstream f(index_path, std::ios::binary);
  if (f) {
    nlohmann::json idx = nlohmann::json::parse(f);
    const auto& wm = idx.at("weight_map");
    std::set<std::string> uniq;
    for (auto it = wm.begin(); it != wm.end(); ++it) {
      const std::string& k = it.key();
      if (k.rfind("vision.", 0) == 0 || k.rfind("aligner.", 0) == 0 ||
          k == "image_start" || k == "image_newline" || k == "image_end") {
        uniq.insert(it.value().get<std::string>());
      }
    }
    opts.only_shard_files.assign(uniq.begin(), uniq.end());
  }
  Dsv41Safetensors st(model_dir, opts);
  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg;
  impl_->device_id = device_id;
  impl_->init_cublas();
  impl_->load_weights(st);
}

Dsv41VisionEncoder::Dsv41VisionEncoder(const Dsv41Config& cfg,
                                       const Dsv41Safetensors& weights,
                                       int device_id) {
  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg;
  impl_->device_id = device_id;
  impl_->init_cublas();
  impl_->load_weights(weights);
}

Dsv41VisionEncoder::~Dsv41VisionEncoder() = default;

const Dsv41VisionConfig& Dsv41VisionEncoder::vision_config() const {
  return impl_->cfg.vision_config;
}

bool Dsv41VisionEncoder::has_delimiter_embeddings() const {
  return impl_->image_start != nullptr && impl_->image_newline != nullptr &&
         impl_->image_end != nullptr;
}

size_t Dsv41VisionEncoder::weights_vram_bytes() const {
  return impl_->weights_vram_bytes;
}

size_t Dsv41VisionEncoder::workspace_vram_bytes() const {
  return impl_->ws_vram_bytes;
}

VisionEncodeOutput Dsv41VisionEncoder::encode_patches_to_device_bf16(
    const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
    void* cuda_stream) {
  DSV41_CUDA_CHECK(cudaSetDevice(impl_->device_id));
  cudaStream_t stream =
      cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : impl_->own_stream;

  const auto& vc = impl_->cfg.vision_config;
  const int r = vc.downsample_ratio;

  const auto t0 = std::chrono::steady_clock::now();
  impl_->run_vit_and_aligner(patches_bf16_host, n_vit_h, n_vit_w, stream);
  if (!cuda_stream) {
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto t1 = std::chrono::steady_clock::now();

  VisionEncodeOutput res;
  res.plan.n_vit_h = n_vit_h;
  res.plan.n_vit_w = n_vit_w;
  res.plan.best_height = n_vit_h * vc.patch_size;
  res.plan.best_width = n_vit_w * vc.patch_size;
  res.plan.n_llm_h = (n_vit_h + r - 1) / r;
  res.plan.n_llm_w = (n_vit_w + r - 1) / r;
  res.hidden_size = impl_->cfg.text_config.hidden_size;
  res.embeddings_bf16_dev = impl_->ws_align_out;
  res.num_rows = res.plan.num_aligner_tokens();
  res.vit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

VisionEncodeOutput Dsv41VisionEncoder::encode_rgb_span_to_device_bf16(
    const uint8_t* rgb_hwc_host, int height, int width, void* cuda_stream) {
  if (!has_delimiter_embeddings()) {
    throw std::runtime_error(
        "encode_rgb_span_to_device_bf16 requires image_{start,newline,end} tensors");
  }
  DSV41_CUDA_CHECK(cudaSetDevice(impl_->device_id));
  cudaStream_t stream =
      cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : impl_->own_stream;

  auto pre = preprocess_rgb_to_vision_patches(rgb_hwc_host, height, width,
                                              impl_->cfg.vision_config);
  const auto t0 = std::chrono::steady_clock::now();
  impl_->run_vit_and_aligner(pre.patches_bf16.data(), pre.plan.n_vit_h,
                             pre.plan.n_vit_w, stream);
  const int Ldim = impl_->cfg.text_config.hidden_size;
  const int n_span = pre.plan.num_span_tokens();
  build_image_span_bf16_kernel<<<n_span, 256, 0, stream>>>(
      impl_->ws_align_out, impl_->image_start, impl_->image_newline,
      impl_->image_end, impl_->ws_span_out, pre.plan.n_llm_h, pre.plan.n_llm_w,
      Ldim);
  if (!cuda_stream) {
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto t1 = std::chrono::steady_clock::now();

  VisionEncodeOutput res;
  res.plan = pre.plan;
  res.hidden_size = Ldim;
  res.embeddings_bf16_dev = impl_->ws_span_out;
  res.num_rows = n_span;
  res.vit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

std::vector<float> Dsv41VisionEncoder::encode_patches_to_host_fp32(
    const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
    VisionImagePlan* out_plan, double* out_ms) {
  auto res = encode_patches_to_device_bf16(patches_bf16_host, n_vit_h, n_vit_w,
                                           nullptr);
  const size_t total =
      static_cast<size_t>(res.num_rows) * static_cast<size_t>(res.hidden_size);
  bf16_to_fp32_kernel<<<(total + 255) / 256, 256, 0, impl_->own_stream>>>(
      impl_->ws_align_out, impl_->ws_fp32_out, total);
  std::vector<float> host_out(total);
  DSV41_CUDA_CHECK(cudaMemcpyAsync(host_out.data(), impl_->ws_fp32_out,
                                   total * sizeof(float),
                                   cudaMemcpyDeviceToHost, impl_->own_stream));
  DSV41_CUDA_CHECK(cudaStreamSynchronize(impl_->own_stream));
  if (out_plan) *out_plan = res.plan;
  if (out_ms) *out_ms = res.vit_ms;
  return host_out;
}

std::vector<float> Dsv41VisionEncoder::encode_rgb_to_host_fp32(
    const uint8_t* rgb_hwc_host, int height, int width,
    VisionImagePlan* out_plan, double* out_ms) {
  auto pre = preprocess_rgb_to_vision_patches(rgb_hwc_host, height, width,
                                              impl_->cfg.vision_config);
  auto out = encode_patches_to_host_fp32(
      pre.patches_bf16.data(), pre.plan.n_vit_h, pre.plan.n_vit_w, nullptr,
      out_ms);
  if (out_plan) *out_plan = pre.plan;
  return out;
}

}  // namespace umminfer::deepseek_v41
