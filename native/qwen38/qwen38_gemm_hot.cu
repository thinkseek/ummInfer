// SPDX-License-Identifier: Apache-2.0
//
// Standalone hot-swappable CUDA decode GEMV kernel pack for Qwen3.8-27B.
//
// Compile to .cubin in ~2-3 seconds (no host code, no engine rebuild):
//   nvcc --cubin -arch=sm_90 -O3 \
//        native/qwen38/qwen38_gemm_hot.cu -o /tmp/qwen38_gemm_hot.cubin
//
// Loaded live into a resident 60 GiB Qwen3.8-27B stage via CUDA Driver API
// (cuModuleLoadData) with O(1) CudaGraphGuard auto-recapture and zero GPU
// weight reload.
//
// ABI contract (DO NOT change struct layout or extern "C" signatures):
//   - qwen38_gemv_bf16_m{1..8}(const bf16* w, const bf16* x, bf16* out, int n_out, int k)
//   - qwen38_gemv_f32_m{1..8}(const bf16* w, const bf16* x, float* out, int n_out, int k)
//   - qwen38_gemv_multi_m{1..8}(MultiGemvDesc desc, const bf16* x, int k)
//   - qwen38_gemv_swiglu_m{1..8}(const bf16* w_gate, const bf16* w_up,
//                               const bf16* x, bf16* out, int n_out, int k)
//
// Grid contract:
//   - blockDim = (128, 1, 1)  (4 warps/block, 1 warp per output row)
//   - gridDim  = ((n_out + 3) / 4, 1, 1)  (or ((total_n + 3) / 4, 1, 1) for multi)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

// Must stay layout-identical to umminfer::qwen38::MultiGemvDesc.
struct MultiGemvDesc {
  const void* w[4];
  void* out[4];
  int n_out[4];
  int count;
};

struct MultiGemvRowLoc {
  int proj;
  int local_row;
};

__device__ __forceinline__ MultiGemvRowLoc multi_gemv_locate_row(
    int global_row, const int* n_out, int count) {
  int row = global_row;
  for (int p = 0; p < count; ++p) {
    if (row < n_out[p]) return {p, row};
    row -= n_out[p];
  }
  return {-1, 0};
}

__device__ __forceinline__ uint4 ld_cs_u4(const bf16* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 ld_ro_u4(const bf16* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__host__ __device__ constexpr int gemv_unroll_for(int m) {
  return m <= 4 ? 4 : 1;
}
__host__ __device__ constexpr int swiglu_gemv_unroll_for(int m) {
  return m == 2 ? 2 : 1;
}

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

template <int kM, int kUnroll>
__device__ __forceinline__ void gemv_warp_dot(const bf16* __restrict__ wr,
                                              const bf16* __restrict__ x, int k,
                                              int lane, float (&acc)[kM]) {
  constexpr int kStr = 32 * 8;
  float a0[kM], a1[kM];
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    a0[b] = 0.0f;
    a1[b] = 0.0f;
  }

  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 wv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) wv[u] = ld_cs_u4(wr + i + u * kStr);
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv[u]);
      const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
      const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
      const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
      const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
      #pragma unroll
      for (int b = 0; b < kM; ++b) {
        const uint4 xv = ld_ro_u4(x + static_cast<size_t>(b) * k + i + u * kStr);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
        const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
        const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
        const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
        const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
        a0[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0[b]));
        a1[b] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1[b]));
        a0[b] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a0[b]));
        a1[b] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1[b]));
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 v = ld_cs_u4(wr + i);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&v);
    const float2 w0 = bf16x2_to_f32x2_fast(wu[0]);
    const float2 w1 = bf16x2_to_f32x2_fast(wu[1]);
    const float2 w2 = bf16x2_to_f32x2_fast(wu[2]);
    const float2 w3 = bf16x2_to_f32x2_fast(wu[3]);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const uint4 xv = ld_ro_u4(x + static_cast<size_t>(b) * k + i);
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
      const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
      const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
      const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
      const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
      a0[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0[b]));
      a1[b] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1[b]));
      a0[b] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a0[b]));
      a1[b] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1[b]));
    }
  }
  #pragma unroll
  for (int b = 0; b < kM; ++b) acc[b] = a0[b] + a1[b];
  for (; i < k; ++i) {
    const float wf = __bfloat162float(wr[i]);
    #pragma unroll
    for (int b = 0; b < kM; ++b)
      acc[b] = fmaf(wf, __bfloat162float(x[static_cast<size_t>(b) * k + i]), acc[b]);
  }
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
  }
}

template <int kM, typename OutT>
__device__ __forceinline__ void gemv_small_m_impl(
    const bf16* __restrict__ w, const bf16* __restrict__ x,
    OutT* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const bf16* wr = w + static_cast<size_t>(row) * k;

  float acc[kM];
  gemv_warp_dot<kM, gemv_unroll_for(kM)>(wr, x, k, lane, acc);

  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const size_t o = static_cast<size_t>(b) * n_out + row;
      if constexpr (sizeof(OutT) == 4) out[o] = acc[b];
      else out[o] = static_cast<OutT>(__float2bfloat16(acc[b]));
    }
  }
}

template <int kM>
__device__ __forceinline__ void gemv_multi_small_m_impl(
    MultiGemvDesc desc, const bf16* __restrict__ x, int k) {
  const int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const MultiGemvRowLoc loc =
      multi_gemv_locate_row(global_row, desc.n_out, desc.count);
  if (loc.proj < 0) return;

  const int lane = threadIdx.x & 31;
  const bf16* wr = reinterpret_cast<const bf16*>(desc.w[loc.proj]) +
                   static_cast<size_t>(loc.local_row) * k;
  bf16* out_base = reinterpret_cast<bf16*>(desc.out[loc.proj]);
  const int out_stride = desc.n_out[loc.proj];

  float acc[kM];
  gemv_warp_dot<kM, gemv_unroll_for(kM)>(wr, x, k, lane, acc);

  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      out_base[static_cast<size_t>(b) * out_stride + loc.local_row] =
          __float2bfloat16(acc[b]);
    }
  }
}

template <int kM>
__device__ __forceinline__ void gemv_swiglu_small_m_impl(
    const bf16* __restrict__ w_gate, const bf16* __restrict__ w_up,
    const bf16* __restrict__ x, bf16* __restrict__ out, int n_out, int k) {
  constexpr int kStr = 32 * 8;
  constexpr int kUnroll = swiglu_gemv_unroll_for(kM);
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const bf16* wgr = w_gate + static_cast<size_t>(row) * k;
  const bf16* wur = w_up + static_cast<size_t>(row) * k;

  float ag0[kM], ag1[kM], au0[kM], au1[kM];
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    ag0[b] = 0.0f;
    ag1[b] = 0.0f;
    au0[b] = 0.0f;
    au1[b] = 0.0f;
  }

  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 gv[kUnroll];
    uint4 uv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      gv[u] = ld_cs_u4(wgr + i + u * kStr);
      uv[u] = ld_cs_u4(wur + i + u * kStr);
    }
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv[u]);
      const uint32_t* uu = reinterpret_cast<const uint32_t*>(&uv[u]);
      const float2 g0 = bf16x2_to_f32x2_fast(gu[0]);
      const float2 g1 = bf16x2_to_f32x2_fast(gu[1]);
      const float2 g2 = bf16x2_to_f32x2_fast(gu[2]);
      const float2 g3 = bf16x2_to_f32x2_fast(gu[3]);
      const float2 u0 = bf16x2_to_f32x2_fast(uu[0]);
      const float2 u1 = bf16x2_to_f32x2_fast(uu[1]);
      const float2 u2 = bf16x2_to_f32x2_fast(uu[2]);
      const float2 u3 = bf16x2_to_f32x2_fast(uu[3]);
      #pragma unroll
      for (int b = 0; b < kM; ++b) {
        const uint4 xv = ld_ro_u4(x + static_cast<size_t>(b) * k + i + u * kStr);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
        const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
        const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
        const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
        const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
        ag0[b] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, ag0[b]));
        ag1[b] = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, ag1[b]));
        ag0[b] = fmaf(g2.x, x2.x, fmaf(g2.y, x2.y, ag0[b]));
        ag1[b] = fmaf(g3.x, x3.x, fmaf(g3.y, x3.y, ag1[b]));
        au0[b] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, au0[b]));
        au1[b] = fmaf(u1.x, x1.x, fmaf(u1.y, x1.y, au1[b]));
        au0[b] = fmaf(u2.x, x2.x, fmaf(u2.y, x2.y, au0[b]));
        au1[b] = fmaf(u3.x, x3.x, fmaf(u3.y, x3.y, au1[b]));
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 gv = ld_cs_u4(wgr + i);
    const uint4 uv = ld_cs_u4(wur + i);
    const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv);
    const uint32_t* uu = reinterpret_cast<const uint32_t*>(&uv);
    const float2 g0 = bf16x2_to_f32x2_fast(gu[0]);
    const float2 g1 = bf16x2_to_f32x2_fast(gu[1]);
    const float2 g2 = bf16x2_to_f32x2_fast(gu[2]);
    const float2 g3 = bf16x2_to_f32x2_fast(gu[3]);
    const float2 u0 = bf16x2_to_f32x2_fast(uu[0]);
    const float2 u1 = bf16x2_to_f32x2_fast(uu[1]);
    const float2 u2 = bf16x2_to_f32x2_fast(uu[2]);
    const float2 u3 = bf16x2_to_f32x2_fast(uu[3]);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const uint4 xv = ld_ro_u4(x + static_cast<size_t>(b) * k + i);
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&xv);
      const float2 x0 = bf16x2_to_f32x2_fast(xu[0]);
      const float2 x1 = bf16x2_to_f32x2_fast(xu[1]);
      const float2 x2 = bf16x2_to_f32x2_fast(xu[2]);
      const float2 x3 = bf16x2_to_f32x2_fast(xu[3]);
      ag0[b] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, ag0[b]));
      ag1[b] = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, ag1[b]));
      ag0[b] = fmaf(g2.x, x2.x, fmaf(g2.y, x2.y, ag0[b]));
      ag1[b] = fmaf(g3.x, x3.x, fmaf(g3.y, x3.y, ag1[b]));
      au0[b] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, au0[b]));
      au1[b] = fmaf(u1.x, x1.x, fmaf(u1.y, x1.y, au1[b]));
      au0[b] = fmaf(u2.x, x2.x, fmaf(u2.y, x2.y, au0[b]));
      au1[b] = fmaf(u3.x, x3.x, fmaf(u3.y, x3.y, au1[b]));
    }
  }
  float acc_g[kM], acc_u[kM];
  #pragma unroll
  for (int b = 0; b < kM; ++b) {
    acc_g[b] = ag0[b] + ag1[b];
    acc_u[b] = au0[b] + au1[b];
  }
  for (; i < k; ++i) {
    const float fg = __bfloat162float(wgr[i]);
    const float fu = __bfloat162float(wur[i]);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const float fx = __bfloat162float(x[static_cast<size_t>(b) * k + i]);
      acc_g[b] = fmaf(fg, fx, acc_g[b]);
      acc_u[b] = fmaf(fu, fx, acc_u[b]);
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
      const float g = __bfloat162float(__float2bfloat16(acc_g[b]));
      const float u = __bfloat162float(__float2bfloat16(acc_u[b]));
      const float sg = g / (1.0f + expf(-g));
      out[static_cast<size_t>(b) * n_out + row] =
          __float2bfloat16(__bfloat162float(__float2bfloat16(sg)) * u);
    }
  }
}

}  // namespace

#define DEFINE_HOT_GEMV_SUITE(M)                                               \
  extern "C" __global__ void __launch_bounds__(128, 8)                         \
      qwen38_gemv_bf16_m##M(const bf16* __restrict__ w,                        \
                            const bf16* __restrict__ x,                        \
                            bf16* __restrict__ out, int n_out, int k) {        \
    gemv_small_m_impl<M, bf16>(w, x, out, n_out, k);                           \
  }                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 8)                         \
      qwen38_gemv_f32_m##M(const bf16* __restrict__ w,                         \
                           const bf16* __restrict__ x,                         \
                           float* __restrict__ out, int n_out, int k) {        \
    gemv_small_m_impl<M, float>(w, x, out, n_out, k);                          \
  }                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 8)                         \
      qwen38_gemv_multi_m##M(MultiGemvDesc desc, const bf16* __restrict__ x,   \
                             int k) {                                          \
    gemv_multi_small_m_impl<M>(desc, x, k);                                    \
  }                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 8)                         \
      qwen38_gemv_swiglu_m##M(const bf16* __restrict__ w_gate,                 \
                              const bf16* __restrict__ w_up,                   \
                              const bf16* __restrict__ x,                      \
                              bf16* __restrict__ out, int n_out, int k) {      \
    gemv_swiglu_small_m_impl<M>(w_gate, w_up, x, out, n_out, k);               \
  }

DEFINE_HOT_GEMV_SUITE(1)
DEFINE_HOT_GEMV_SUITE(2)
DEFINE_HOT_GEMV_SUITE(3)
DEFINE_HOT_GEMV_SUITE(4)
DEFINE_HOT_GEMV_SUITE(5)
DEFINE_HOT_GEMV_SUITE(6)
DEFINE_HOT_GEMV_SUITE(7)
DEFINE_HOT_GEMV_SUITE(8)
