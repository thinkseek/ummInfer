// SPDX-License-Identifier: Apache-2.0
// BF16 GEMM (prefill) and GEMV (decode) for Qwen3.8-27B.
//
// Same design as native/omni/omni_gemm.cu: 128x128 CTA tiles, 64-deep K
// stages, cp.async double buffering, mma.sync.m16n8k16 with fp32 accumulation;
// decode uses one warp per output row with 128-bit streaming weight loads,
// read-only cached activation loads, K-unrolling, fused multi-projection GEMV,
// and fused SwiGLU dual-output GEMV.
#include "qwen38_ops.hpp"

#include <cuda_bf16.h>

#include <atomic>
#include <stdexcept>
#include <string>

#include "common/cuda_kernel_hotload.hpp"
#include "decode_helpers.hpp"

namespace umminfer::qwen38 {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kBKP = kBK + 8;
constexpr int kThreads = 256;
constexpr int kStages = 2;
constexpr int kTileElems = kBM * kBKP + kBN * kBKP;
constexpr size_t kSmemBytes = kStages * kTileElems * sizeof(bf16);  // 72 KiB

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ uint4 ld_ro_u4(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src),
               "r"(bytes));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n");
}
template <int kPending>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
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
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int kRows>
__device__ __forceinline__ void stage_tile(bf16* dst, const bf16* src, int k0,
                                           int k, int valid_rows, int row_base) {
  constexpr int kVec = kBK / 8;
  constexpr int kSteps = kRows * kVec / kThreads;
  #pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const int idx = threadIdx.x + i * kThreads;
    const int r = idx / kVec;
    const int c = (idx % kVec) * 8;
    const int kk = k0 + c;
    const bool ok = (r < valid_rows) && (kk + 8 <= k);
    const bf16* g = ok ? src + static_cast<size_t>(row_base + r) * k + kk : src;
    cp_async16(dst + r * kBKP + c, g, ok);
  }
}

template <bool kF32Out>
__device__ __forceinline__ void gemm_tile_body(void* cv, const bf16* a,
                                               const bf16* b, const bf16* bias,
                                               int m0, int rows, int n0, int n,
                                               int k, char* smem) {
  bf16* as = reinterpret_cast<bf16*>(smem);
  bf16* bs = as + kStages * kBM * kBKP;
  const int warp = threadIdx.x >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  float acc[4][4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

  const int nblk = (k + kBK - 1) / kBK;
  auto stage = [&](int kb, int s) {
    stage_tile<kBM>(as + s * kBM * kBKP, a, kb * kBK, k, rows - m0, m0);
    stage_tile<kBN>(bs + s * kBN * kBKP, b, kb * kBK, k, n - n0, n0);
  };
  stage(0, 0);
  cp_commit();
  const int lane = threadIdx.x & 31;
  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;

  for (int kb = 0; kb < nblk; ++kb) {
    const bool ahead = (kb + 1 < nblk);
    if (ahead) stage(kb + 1, (kb + 1) & 1);
    cp_commit();
    if (ahead) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();
    const bf16* asb = as + (kb & 1) * kBM * kBKP;
    const bf16* bsb = bs + (kb & 1) * kBN * kBKP;
    #pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      uint32_t af[4][4], bfr[4][2];
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        ldmatrix_x4(af[mt], asb + (wm * 64 + mt * 16 + a_row) * kBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        ldmatrix_x2(bfr[nt], bsb + (wn * 32 + nt * 8 + b_row) * kBKP + kk + b_col);
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
    }
    __syncthreads();
  }

  const int r0 = m0 + wm * 64 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = c0 + nt * 8;
      if (c >= n) continue;
      float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
      float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
      if (bias) {
        v0 += __bfloat162float(bias[c]);
        v1 += __bfloat162float(bias[c + 1]);
        v2 += __bfloat162float(bias[c]);
        v3 += __bfloat162float(bias[c + 1]);
      }
      const int r = r0 + mt * 16;
      if (kF32Out) {
        float* out = reinterpret_cast<float*>(cv);
        if (r < rows) {
          out[static_cast<size_t>(r) * n + c] = v0;
          out[static_cast<size_t>(r) * n + c + 1] = v1;
        }
        if (r + 8 < rows) {
          out[static_cast<size_t>(r + 8) * n + c] = v2;
          out[static_cast<size_t>(r + 8) * n + c + 1] = v3;
        }
      } else {
        bf16* out = reinterpret_cast<bf16*>(cv);
        if (r < rows)
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * n + c) =
              __floats2bfloat162_rn(v0, v1);
        if (r + 8 < rows)
          *reinterpret_cast<__nv_bfloat162*>(
              out + static_cast<size_t>(r + 8) * n + c) =
              __floats2bfloat162_rn(v2, v3);
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) gemm_mma_kernel(
    bf16* __restrict__ c, const bf16* __restrict__ a, const bf16* __restrict__ b,
    const bf16* __restrict__ bias, int m, int k, int n) {
  extern __shared__ char smem[];
  const GemmTileCoord coord = swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kBM, n0 = coord.tile_n * kBN;
  gemm_tile_body<false>(c, a, b, bias, m0, m, n0, n, k, smem);
}

__global__ void __launch_bounds__(kThreads, 2) gemm_mma_f32_kernel(
    float* __restrict__ c, const bf16* __restrict__ a, const bf16* __restrict__ b,
    int m, int k, int n) {
  extern __shared__ char smem[];
  const GemmTileCoord coord = swizzle_gemm_cta(
      static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const int m0 = coord.tile_m * kBM, n0 = coord.tile_n * kBN;
  gemm_tile_body<true>(c, a, b, nullptr, m0, m, n0, n, k, smem);
}

bool g_smem_configured = false;
void configure_smem() {
  if (g_smem_configured) return;
  int dev = 0;
  cudaGetDevice(&dev);
  int max_smem = 0;
  cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (static_cast<size_t>(max_smem) < kSmemBytes)
    throw std::runtime_error("device cannot host the 72 KiB GEMM tile");
  for (const void* f :
       {reinterpret_cast<const void*>(&gemm_mma_kernel),
        reinterpret_cast<const void*>(&gemm_mma_f32_kernel)}) {
    cudaError_t err = cudaFuncSetAttribute(
        f, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("cudaFuncSetAttribute: ") +
                               cudaGetErrorString(err));
  }
  g_smem_configured = true;
}

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

// Warp-level K-dot helper shared by single-matrix and multi-projection GEMV.
// Uses streaming cache hints (__ldcs) on weights so large weight matrices do
// not evict the small shared activation rows x[0..kM-1] from L1/L2, read-only
// cache loads (__ldg) on x, bit-shift BF16->FP32 unpacking, and 2-way ILP
// FMA accumulators (a0/a1) to keep Hopper FP32 pipelines saturated.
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

template <int kM, int kUnroll, typename OutT>
__global__ void __launch_bounds__(128, 8) gemv_small_m_kernel(
    const bf16* __restrict__ w, const bf16* __restrict__ x,
    OutT* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const bf16* wr = w + static_cast<size_t>(row) * k;

  float acc[kM];
  gemv_warp_dot<kM, kUnroll>(wr, x, k, lane, acc);

  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const size_t o = static_cast<size_t>(b) * n_out + row;
      if constexpr (sizeof(OutT) == 4) out[o] = acc[b];
      else out[o] = static_cast<OutT>(__float2bfloat16(acc[b]));
    }
  }
}

// Multi-projection GEMV: fuses up to 4 projections sharing `x` into one grid so
// tiny projections (e.g. in_proj_a/b with 48 rows, k/v with 1024 rows) ride
// alongside large projections with zero tail-effect and zero extra weight VRAM.
template <int kM, int kUnroll>
__global__ void __launch_bounds__(128, 8) gemv_multi_small_m_kernel(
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
  gemv_warp_dot<kM, kUnroll>(wr, x, k, lane, acc);

  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      out_base[static_cast<size_t>(b) * out_stride + loc.local_row] =
          __float2bfloat16(acc[b]);
    }
  }
}

// Fused dual-output SwiGLU GEMV: computes both gate_proj and up_proj rows while
// loading activation vector x[b] only once, then applies the exact reference
// bf16 rounding for silu(gate) * up.
template <int kM, int kUnroll>
__global__ void __launch_bounds__(128, 8) gemv_swiglu_small_m_kernel(
    const bf16* __restrict__ w_gate, const bf16* __restrict__ w_up,
    const bf16* __restrict__ x, bf16* __restrict__ out, int n_out, int k) {
  constexpr int kStr = 32 * 8;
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
    const float wgf = __bfloat162float(wgr[i]);
    const float wuf = __bfloat162float(wur[i]);
    #pragma unroll
    for (int b = 0; b < kM; ++b) {
      const float xf = __bfloat162float(x[static_cast<size_t>(b) * k + i]);
      acc_g[b] = fmaf(wgf, xf, acc_g[b]);
      acc_u[b] = fmaf(wuf, xf, acc_u[b]);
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

template <int kM, typename OutT>
void launch_small_m(const bf16* w, const bf16* x, OutT* out, int n_out, int k,
                    cudaStream_t stream) {
  const int blocks = (n_out + 3) / 4;
  if constexpr (gemv_unroll_for(kM) == 4)
    gemv_small_m_kernel<kM, 4, OutT>
        <<<blocks, 128, 0, stream>>>(w, x, out, n_out, k);
  else
    gemv_small_m_kernel<kM, 1, OutT>
        <<<blocks, 128, 0, stream>>>(w, x, out, n_out, k);
}

template <typename OutT>
void launch_small_m_dyn(const bf16* w, const bf16* x, OutT* out, int m,
                        int n_out, int k, cudaStream_t stream) {
  switch (m) {
    case 1: launch_small_m<1, OutT>(w, x, out, n_out, k, stream); break;
    case 2: launch_small_m<2, OutT>(w, x, out, n_out, k, stream); break;
    case 3: launch_small_m<3, OutT>(w, x, out, n_out, k, stream); break;
    case 4: launch_small_m<4, OutT>(w, x, out, n_out, k, stream); break;
    case 5: launch_small_m<5, OutT>(w, x, out, n_out, k, stream); break;
    case 6: launch_small_m<6, OutT>(w, x, out, n_out, k, stream); break;
    case 7: launch_small_m<7, OutT>(w, x, out, n_out, k, stream); break;
    default: launch_small_m<8, OutT>(w, x, out, n_out, k, stream); break;
  }
}

template <int kM>
void launch_multi_m(const MultiGemvDesc& desc, const bf16* x, int total_n,
                    int k, cudaStream_t stream) {
  const int blocks = (total_n + 3) / 4;
  if constexpr (gemv_unroll_for(kM) == 4)
    gemv_multi_small_m_kernel<kM, 4><<<blocks, 128, 0, stream>>>(desc, x, k);
  else
    gemv_multi_small_m_kernel<kM, 1><<<blocks, 128, 0, stream>>>(desc, x, k);
}

template <int kM>
void launch_swiglu_m(const bf16* w_gate, const bf16* w_up, const bf16* x,
                     bf16* out, int n_out, int k, cudaStream_t stream) {
  const int blocks = (n_out + 3) / 4;
  if constexpr (swiglu_gemv_unroll_for(kM) == 2)
    gemv_swiglu_small_m_kernel<kM, 2>
        <<<blocks, 128, 0, stream>>>(w_gate, w_up, x, out, n_out, k);
  else
    gemv_swiglu_small_m_kernel<kM, 1>
        <<<blocks, 128, 0, stream>>>(w_gate, w_up, x, out, n_out, k);
}

}  // namespace

namespace {

std::atomic<const HotGemmTable*> g_hot_gemm{nullptr};

void launch_hot_or_throw(void* fn, uint32_t blocks, uint32_t threads,
                         cudaStream_t stream, void** args, const char* label) {
  std::string err;
  if (!umminfer::native_common::HotKernelModule::launch(
          fn, blocks, 1, 1, threads, 1, 1, 0,
          static_cast<void*>(stream), args, &err)) {
    throw std::runtime_error(std::string("hot kernel launch failed (") + label +
                             "): " + err);
  }
}

}  // namespace

void set_hot_gemm_table(const HotGemmTable* table) noexcept {
  g_hot_gemm.store(table, std::memory_order_release);
}

const HotGemmTable* get_hot_gemm_table() noexcept {
  return g_hot_gemm.load(std::memory_order_acquire);
}

void gemm_bf16(Bf16* y, const Bf16* x, const Bf16* w, const Bf16* bias, int m,
               int k, int n, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  configure_smem();
  dim3 grid((n + kBN - 1) / kBN, (m + kBM - 1) / kBM);
  gemm_mma_kernel<<<grid, kThreads, kSmemBytes, stream>>>(
      reinterpret_cast<bf16*>(y), reinterpret_cast<const bf16*>(x),
      reinterpret_cast<const bf16*>(w), reinterpret_cast<const bf16*>(bias), m, k,
      n);
}

void gemm_bf16_f32(float* y, const Bf16* x, const Bf16* w, int m, int k, int n,
                   cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  configure_smem();
  dim3 grid((n + kBN - 1) / kBN, (m + kBM - 1) / kBM);
  gemm_mma_f32_kernel<<<grid, kThreads, kSmemBytes, stream>>>(
      y, reinterpret_cast<const bf16*>(x), reinterpret_cast<const bf16*>(w), m, k, n);
}

void gemv_bf16_f32(const Bf16* w, const Bf16* x, float* out, int n_out, int k,
                   cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const uint32_t blocks = static_cast<uint32_t>((n_out + 3) / 4);
    const void* wp = w;
    const void* xp = x;
    void* op = out;
    void* args[] = {&wp, &xp, &op, &n_out, &k};
    launch_hot_or_throw(hot->gemv_f32[0], blocks, 128, stream, args,
                        "qwen38_gemv_f32_m1");
    return;
  }
  launch_small_m<1, float>(reinterpret_cast<const bf16*>(w),
                           reinterpret_cast<const bf16*>(x), out, n_out, k,
                           stream);
}

void gemv_bf16_bf16(const Bf16* w, const Bf16* x, Bf16* out, int n_out, int k,
                    cudaStream_t stream) {
  if (n_out <= 0 || k <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const uint32_t blocks = static_cast<uint32_t>((n_out + 3) / 4);
    const void* wp = w;
    const void* xp = x;
    void* op = out;
    void* args[] = {&wp, &xp, &op, &n_out, &k};
    launch_hot_or_throw(hot->gemv_bf16[0], blocks, 128, stream, args,
                        "qwen38_gemv_bf16_m1");
    return;
  }
  launch_small_m<1, bf16>(reinterpret_cast<const bf16*>(w),
                          reinterpret_cast<const bf16*>(x),
                          reinterpret_cast<bf16*>(out), n_out, k, stream);
}

void gemv_bf16_f32_batch(const Bf16* w, const Bf16* x, float* out, int m,
                         int n_out, int k, cudaStream_t stream) {
  if (m <= 0 || n_out <= 0 || k <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const int idx = (m >= 1 && m <= 8) ? (m - 1) : 7;
    const uint32_t blocks = static_cast<uint32_t>((n_out + 3) / 4);
    const void* wp = w;
    const void* xp = x;
    void* op = out;
    void* args[] = {&wp, &xp, &op, &n_out, &k};
    launch_hot_or_throw(hot->gemv_f32[idx], blocks, 128, stream, args,
                        "qwen38_gemv_f32_batch");
    return;
  }
  launch_small_m_dyn(reinterpret_cast<const bf16*>(w),
                     reinterpret_cast<const bf16*>(x), out, m, n_out, k,
                     stream);
}

void gemv_bf16_bf16_batch(const Bf16* w, const Bf16* x, Bf16* out, int m,
                          int n_out, int k, cudaStream_t stream) {
  if (m <= 0 || n_out <= 0 || k <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const int idx = (m >= 1 && m <= 8) ? (m - 1) : 7;
    const uint32_t blocks = static_cast<uint32_t>((n_out + 3) / 4);
    const void* wp = w;
    const void* xp = x;
    void* op = out;
    void* args[] = {&wp, &xp, &op, &n_out, &k};
    launch_hot_or_throw(hot->gemv_bf16[idx], blocks, 128, stream, args,
                        "qwen38_gemv_bf16_batch");
    return;
  }
  launch_small_m_dyn(reinterpret_cast<const bf16*>(w),
                     reinterpret_cast<const bf16*>(x),
                     reinterpret_cast<bf16*>(out), m, n_out, k, stream);
}

void gemv_bf16_bf16_multi_batch(const MultiGemvDesc& desc, const Bf16* x, int m,
                                int k, cudaStream_t stream) {
  if (m <= 0 || k <= 0 || desc.count <= 0) return;
  int total_n = 0;
  for (int p = 0; p < desc.count; ++p) total_n += desc.n_out[p];
  if (total_n <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const int idx = (m >= 1 && m <= 8) ? (m - 1) : 7;
    const uint32_t blocks = static_cast<uint32_t>((total_n + 3) / 4);
    MultiGemvDesc desc_copy = desc;
    const void* xp = x;
    void* args[] = {&desc_copy, &xp, &k};
    launch_hot_or_throw(hot->gemv_multi[idx], blocks, 128, stream, args,
                        "qwen38_gemv_multi_batch");
    return;
  }
  const bf16* xb = reinterpret_cast<const bf16*>(x);
  switch (m) {
    case 1: launch_multi_m<1>(desc, xb, total_n, k, stream); break;
    case 2: launch_multi_m<2>(desc, xb, total_n, k, stream); break;
    case 3: launch_multi_m<3>(desc, xb, total_n, k, stream); break;
    case 4: launch_multi_m<4>(desc, xb, total_n, k, stream); break;
    case 5: launch_multi_m<5>(desc, xb, total_n, k, stream); break;
    case 6: launch_multi_m<6>(desc, xb, total_n, k, stream); break;
    case 7: launch_multi_m<7>(desc, xb, total_n, k, stream); break;
    default: launch_multi_m<8>(desc, xb, total_n, k, stream); break;
  }
}

void gemv_bf16_swiglu_batch(const Bf16* w_gate, const Bf16* w_up, const Bf16* x,
                            Bf16* out, int m, int n_out, int k,
                            cudaStream_t stream) {
  if (m <= 0 || n_out <= 0 || k <= 0) return;
  if (const HotGemmTable* hot = g_hot_gemm.load(std::memory_order_acquire)) {
    const int idx = (m >= 1 && m <= 8) ? (m - 1) : 7;
    const uint32_t blocks = static_cast<uint32_t>((n_out + 3) / 4);
    const void* wgp = w_gate;
    const void* wup = w_up;
    const void* xp = x;
    void* op = out;
    void* args[] = {&wgp, &wup, &xp, &op, &n_out, &k};
    launch_hot_or_throw(hot->gemv_swiglu[idx], blocks, 128, stream, args,
                        "qwen38_gemv_swiglu_batch");
    return;
  }
  const bf16* wg = reinterpret_cast<const bf16*>(w_gate);
  const bf16* wu = reinterpret_cast<const bf16*>(w_up);
  const bf16* xb = reinterpret_cast<const bf16*>(x);
  bf16* ob = reinterpret_cast<bf16*>(out);
  switch (m) {
    case 1: launch_swiglu_m<1>(wg, wu, xb, ob, n_out, k, stream); break;
    case 2: launch_swiglu_m<2>(wg, wu, xb, ob, n_out, k, stream); break;
    case 3: launch_swiglu_m<3>(wg, wu, xb, ob, n_out, k, stream); break;
    case 4: launch_swiglu_m<4>(wg, wu, xb, ob, n_out, k, stream); break;
    case 5: launch_swiglu_m<5>(wg, wu, xb, ob, n_out, k, stream); break;
    case 6: launch_swiglu_m<6>(wg, wu, xb, ob, n_out, k, stream); break;
    case 7: launch_swiglu_m<7>(wg, wu, xb, ob, n_out, k, stream); break;
    default: launch_swiglu_m<8>(wg, wu, xb, ob, n_out, k, stream); break;
  }
}

}  // namespace umminfer::qwen38
