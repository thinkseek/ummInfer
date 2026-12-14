// SPDX-License-Identifier: Apache-2.0
#include "video_kernels.hpp"
#include "h3/device.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    !defined(UMM_H3_VIDEO_FORCE_NO_VEC128)
#define UMM_H3_VIDEO_HAS_FP8_VEC128 1
#else
#define UMM_H3_VIDEO_HAS_FP8_VEC128 0
#endif

namespace umminfer::h3_video {
namespace {

constexpr size_t kMaxHotDevices = 16;
std::array<std::atomic<const HotVideoKernelTable*>, kMaxHotDevices>
    g_hot_video_tables{};
std::atomic<bool> g_any_hot_video_active{false};

inline const HotVideoKernelTable* active_hot_table_for_current_device() noexcept {
  if (!g_any_hot_video_active.load(std::memory_order_acquire)) return nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 ||
      static_cast<size_t>(dev) >= kMaxHotDevices) {
    return nullptr;
  }
  return g_hot_video_tables[static_cast<size_t>(dev)].load(
      std::memory_order_acquire);
}

constexpr float kFp8E4M3Max = 448.0f;

#if UMM_H3_VIDEO_HAS_FP8_VEC128
struct Fp8AlgoKey {
  int dev, m, n, k;
  bool operator==(const Fp8AlgoKey& o) const {
    return dev == o.dev && m == o.m && n == o.n && k == o.k;
  }
};
struct Fp8AlgoKeyHash {
  size_t operator()(const Fp8AlgoKey& a) const noexcept {
    size_t h = static_cast<size_t>(a.dev);
    h = h * 1315423911u ^ static_cast<size_t>(a.m);
    h = h * 1315423911u ^ static_cast<size_t>(a.n);
    h = h * 1315423911u ^ static_cast<size_t>(a.k);
    return h;
  }
};
struct Fp8AlgoEntry {
  bool valid = false;
  cublasLtMatmulAlgo_t algo{};
};
std::mutex g_fp8_algo_mu;
std::unordered_map<Fp8AlgoKey, Fp8AlgoEntry, Fp8AlgoKeyHash> g_fp8_algo_cache;
#endif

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

struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  void destroy() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
  }
};

void check_lt(cublasStatus_t st, const char* what, int m, int n, int k) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "h3_video cublasLt %s fail m=%d n=%d k=%d status=%d(%s)\n",
                 what, m, n, k, static_cast<int>(st),
                 cublasGetStatusString(st));
    throw std::runtime_error(std::string("cublasLt ") + what + " failed");
  }
}

// ---- Hopper SM90 1x128 fine-grained groupwise FP8 kernel -------------------
// 1 warp (32 lanes) handles one 128-element group (row, g): 4 elements (2 vec2)
// per lane, pure register warp reduction, single HBM pass!
__global__ void quantize_fp8_vec128_bf16_k(
    const __nv_bfloat162* __restrict__ src, __nv_fp8x2_e4m3* __restrict__ dst,
    float* __restrict__ scales_out, int rows, int rows_pad, int num_groups) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int g_idx = blockIdx.x * 4 + wid;
  const int total_groups = rows_pad * num_groups;
  if (g_idx >= total_groups) return;

  const int row = g_idx / num_groups;
  const int g = g_idx % num_groups;
  // Each group has 128 elements = 64 vec2 pairs; 32 lanes each take 2 pairs.
  const size_t base2 =
      (static_cast<size_t>(row) * num_groups + g) * 64 + lane * 2;

  if (row >= rows) {
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
    __nv_fp8x2_storage_t z = 0;
    const __nv_fp8x2_e4m3 zv = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&z);
    dst[base2] = zv;
    dst[base2 + 1] = zv;
    return;
  }

  float2 a = __bfloat1622float2(src[base2]);
  float2 b = __bfloat1622float2(src[base2 + 1]);
  float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
  }
  const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
  if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
  const float inv = 1.0f / sc;

  a.x *= inv;
  a.y *= inv;
  b.x *= inv;
  b.y *= inv;
  __nv_fp8x2_storage_t qa =
      __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t qb =
      __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  dst[base2] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&qa);
  dst[base2 + 1] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&qb);
}

#if !UMM_H3_VIDEO_HAS_FP8_VEC128
// CUDA < 12.8 fallback: dequantize VEC128 FP8 [rows, cols] + scales [cols/128, rows] -> BF16.
__global__ void dequant_fp8_vec128_to_bf16_k(
    const __nv_fp8_e4m3* __restrict__ src, const float* __restrict__ scales,
    Bf16* __restrict__ dst, int rows, int cols) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / cols);
  const int col = static_cast<int>(idx % cols);
  const int g = col >> 7;
  const float sc = scales[static_cast<size_t>(g) * rows + row];
  const float v = static_cast<float>(src[idx]) * sc;
  dst[idx] = __float2bfloat16(v);
}
#endif

// ---- Hopper SM90a local inline helpers (no cross-TU symbol collisions) -----

__device__ __forceinline__ float2 v_bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ __half2 v_fp8x2_to_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ void v_cp_async16(void* dst, const void* src,
                                             bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(s), "l"(src), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void v_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void v_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// ---- Hopper SM90a WGMMA FlashAttention-3 (Br=64, Bc=64, D in {64, 128}) ----
// Warpgroup-level wgmma.mma_async.m64n64k16 (SS for Q@K^T, RS transB for P@V)
// with 128B-swizzled SMEM, 3-slot overlapped cp.async K/V pipeline, PTX
// ex2.approx.ftz.f32 online softmax, 0 spills at 3 CTAs/SM, batched over
// blockIdx.z, and optional fused inline VEC128 FP8 epilogue for D=128.

__device__ __forceinline__ float fa3_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint64_t fa3v_wgmma_desc(const void* smem_ptr,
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

__device__ __forceinline__ void fa3v_wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void fa3v_wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int kN>
__device__ __forceinline__ void fa3v_wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kN) : "memory");
}

template <int kScaleD>
__device__ __forceinline__ void fa3v_wgmma_m64n64k16_ss(float (&d)[32],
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

__device__ __forceinline__ void fa3v_wgmma_m64n64k16_rs_transB(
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
__device__ __forceinline__ void fa3v_stage_sw128(Bf16* dst,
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
    v_cp_async16(dst + tile * 4096 + (r * 8 + sw_c8) * 8, g, ok);
  }
}

template <int kD, bool kFuseFp8Out>
__global__ void __launch_bounds__(128, 3)
    flash_attn_wgmma_video_k(const Bf16* __restrict__ q,
                             const Bf16* __restrict__ k,
                             const Bf16* __restrict__ v,
                             Bf16* __restrict__ out,
                             __nv_fp8x2_e4m3* __restrict__ fp8_out,
                             float* __restrict__ scales_out, int rows,
                             int rows_pad, int heads) {
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kTilesD = kD / 64;        // 2 for D=128, 1 for D=64
  constexpr int kSlotElems = kBc * kD;    // 8192 for D=128, 4096 for D=64

  const int q0 = blockIdx.x * kBr;
  const int head = blockIdx.y;
  const int b = blockIdx.z;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid4 = lane & 3;
  const int qr0 = q0 + wid * 16 + group;
  const int qr1 = qr0 + 8;

  if constexpr (kFuseFp8Out) {
    if (q0 >= rows) {
      // Padding-only Q tile: zero out [q0..rows_pad) with scale=1.0f.
      const __nv_fp8x2_storage_t zero_st = 0;
      const __nv_fp8x2_e4m3 zero_fp8 =
          *reinterpret_cast<const __nv_fp8x2_e4m3*>(&zero_st);
      if (qr0 < rows_pad) {
        if (tid4 == 0) {
          scales_out[static_cast<size_t>(head) * rows_pad + qr0] = 1.0f;
        }
        __nv_fp8x2_e4m3* dst0 =
            fp8_out + (static_cast<size_t>(qr0) * heads + head) * (kD / 2);
#pragma unroll
        for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            dst0[dt * 32 + j * 4 + tid4] = zero_fp8;
          }
        }
      }
      if (qr1 < rows_pad) {
        if (tid4 == 0) {
          scales_out[static_cast<size_t>(head) * rows_pad + qr1] = 1.0f;
        }
        __nv_fp8x2_e4m3* dst1 =
            fp8_out + (static_cast<size_t>(qr1) * heads + head) * (kD / 2);
#pragma unroll
        for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            dst1[dt * 32 + j * 4 + tid4] = zero_fp8;
          }
        }
      }
      return;
    }
  }

  extern __shared__ char smem[];
  Bf16* sQ = reinterpret_cast<Bf16*>(smem);
  Bf16* sKV = sQ + kSlotElems;  // 3 slots of kSlotElems BF16s

  const int row_stride = heads * kD;
  const size_t hbase = (static_cast<size_t>(b) * rows * heads + head) * kD;
  const Bf16* qh = q + hbase;
  const Bf16* kh = k + hbase;
  const Bf16* vh = v + hbase;

  const int num_tiles = (rows + kBc - 1) / kBc;

  fa3v_stage_sw128<kD>(sQ, qh, q0, rows, row_stride);
  if (num_tiles > 0) {
    fa3v_stage_sw128<kD>(sKV, kh, 0, rows, row_stride);
    v_cp_commit();
    fa3v_stage_sw128<kD>(sKV + kSlotElems, vh, 0, rows, row_stride);
    v_cp_commit();
  } else {
    v_cp_commit();
    v_cp_wait<0>();
    return;
  }

  float o_acc[kTilesD][32];
#pragma unroll
  for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[dt][i] = 0.0f;
  }
  float m_i[2] = {-1e30f, -1e30f};
  float l_i[2] = {0.0f, 0.0f};
  const float sm_scale_log2 =
      rsqrtf(static_cast<float>(kD)) * 1.4426950408889634f;

  uint64_t dq[kTilesD];
#pragma unroll
  for (int dt = 0; dt < kTilesD; ++dt) {
    dq[dt] = fa3v_wgmma_desc(sQ + dt * 4096, 16, 1024, 1);
  }

  int k_slot = 0, v_slot = 1, free_slot = 2;
  for (int t = 0; t < num_tiles; ++t) {
    v_cp_wait<1>();
    __syncthreads();

    // 1. S = Q @ K^T via WGMMA SS m64n64k16
    float s_acc[32];
    const Bf16* kt = sKV + k_slot * kSlotElems;
    fa3v_wgmma_fence();
#pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      const uint64_t dk = fa3v_wgmma_desc(kt + dt * 4096, 16, 1024, 1);
      if (dt == 0) {
        fa3v_wgmma_m64n64k16_ss<0>(s_acc, dq[0] + 0, dk + 0);
      } else {
        fa3v_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 0, dk + 0);
      }
      fa3v_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 2, dk + 2);
      fa3v_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 4, dk + 4);
      fa3v_wgmma_m64n64k16_ss<1>(s_acc, dq[dt] + 6, dk + 6);
    }
    fa3v_wgmma_commit();

    const bool has_next = (t + 1 < num_tiles);
    if (has_next) {
      fa3v_stage_sw128<kD>(sKV + free_slot * kSlotElems, kh, (t + 1) * kBc,
                           rows, row_stride);
      v_cp_commit();
    }
    fa3v_wgmma_wait<0>();

    // 2. Online softmax + rescale O (hardware ex2.approx.ftz.f32)
    const int kv0 = t * kBc;
    const bool need_mask = (kv0 + kBc > rows);
    float m0 = m_i[0], m1 = m_i[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s_acc[j * 4 + 0] *= sm_scale_log2;
      s_acc[j * 4 + 1] *= sm_scale_log2;
      s_acc[j * 4 + 2] *= sm_scale_log2;
      s_acc[j * 4 + 3] *= sm_scale_log2;
      if (need_mask) {
        const int c0 = kv0 + j * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        if (c0 >= rows) {
          s_acc[j * 4 + 0] = -1e30f;
          s_acc[j * 4 + 2] = -1e30f;
        }
        if (c1 >= rows) {
          s_acc[j * 4 + 1] = -1e30f;
          s_acc[j * 4 + 3] = -1e30f;
        }
      }
      m0 = fmaxf(m0, fmaxf(s_acc[j * 4 + 0], s_acc[j * 4 + 1]));
      m1 = fmaxf(m1, fmaxf(s_acc[j * 4 + 2], s_acc[j * 4 + 3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    const float alpha0 = fa3_exp2f(m_i[0] - m0);
    const float alpha1 = fa3_exp2f(m_i[1] - m1);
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
      const float e00 = fa3_exp2f(s_acc[j0 + 0] - m0);
      const float e01 = fa3_exp2f(s_acc[j0 + 1] - m0);
      const float e02 = fa3_exp2f(s_acc[j0 + 2] - m1);
      const float e03 = fa3_exp2f(s_acc[j0 + 3] - m1);
      const float e10 = fa3_exp2f(s_acc[j1 + 0] - m0);
      const float e11 = fa3_exp2f(s_acc[j1 + 1] - m0);
      const float e12 = fa3_exp2f(s_acc[j1 + 2] - m1);
      const float e13 = fa3_exp2f(s_acc[j1 + 3] - m1);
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

    if (has_next) {
      v_cp_wait<1>();
    } else {
      v_cp_wait<0>();
    }
    __syncthreads();

    // 3. O += P @ V via WGMMA RS m64n64k16 (transB=1, zero SMEM for P!)
    const Bf16* vt = sKV + v_slot * kSlotElems;
    uint64_t dv[kTilesD];
#pragma unroll
    for (int dt = 0; dt < kTilesD; ++dt) {
      dv[dt] = fa3v_wgmma_desc(vt + dt * 4096, 16, 1024, 1);
    }
    fa3v_wgmma_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
        fa3v_wgmma_m64n64k16_rs_transB(o_acc[dt], p_reg[kb], dv[dt] + kb * 128);
      }
    }
    fa3v_wgmma_commit();
    fa3v_wgmma_wait<0>();
    __syncthreads();

    if (has_next) {
      fa3v_stage_sw128<kD>(sKV + k_slot * kSlotElems, vh, (t + 1) * kBc, rows,
                           row_stride);
      v_cp_commit();
      const int nk = free_slot, nv = k_slot, nf = v_slot;
      k_slot = nk;
      v_slot = nv;
      free_slot = nf;
    }
  }

  // 4. Normalize and store either BF16x2 or inline VEC128 FP8 (for D=128).
  const float inv0 = 1.0f / fmaxf(l_i[0], 1e-30f);
  const float inv1 = 1.0f / fmaxf(l_i[1], 1e-30f);

  if constexpr (!kFuseFp8Out) {
    Bf16* oh = out + hbase;
    if (qr0 < rows) {
      Bf16* dst0 = oh + static_cast<size_t>(qr0) * row_stride;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<__nv_bfloat162*>(dst0 + dt * 64 + j * 8 +
                                             tid4 * 2) =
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
          *reinterpret_cast<__nv_bfloat162*>(dst1 + dt * 64 + j * 8 +
                                             tid4 * 2) =
              __floats2bfloat162_rn(o_acc[dt][j * 4 + 2] * inv1,
                                    o_acc[dt][j * 4 + 3] * inv1);
        }
      }
    }
  } else {
    // kD == 128: each head is exactly one 128-element VEC128 FP8 group!
    // The 4 lanes sharing `group` hold all 128 elements of row qr0 and qr1.
    constexpr int HALF_D = kD / 2;
    const __nv_fp8x2_storage_t zero_st = 0;
    const __nv_fp8x2_e4m3 zero_fp8 =
        *reinterpret_cast<const __nv_fp8x2_e4m3*>(&zero_st);

    if (qr0 < rows) {
      float mx = 0.0f;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o_acc[dt][j * 4 + 0] *= inv0;
          o_acc[dt][j * 4 + 1] *= inv0;
          mx = fmaxf(mx, fmaxf(fabsf(o_acc[dt][j * 4 + 0]),
                               fabsf(o_acc[dt][j * 4 + 1])));
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
      const float inv_sc = 1.0f / sc;
      if (tid4 == 0) {
        scales_out[static_cast<size_t>(head) * rows_pad + qr0] = sc;
      }
      __nv_fp8x2_e4m3* dst0 =
          fp8_out + (static_cast<size_t>(qr0) * heads + head) * HALF_D;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 p = make_float2(o_acc[dt][j * 4 + 0] * inv_sc,
                                       o_acc[dt][j * 4 + 1] * inv_sc);
          const __nv_fp8x2_storage_t qv =
              __nv_cvt_float2_to_fp8x2(p, __NV_SATFINITE, __NV_E4M3);
          dst0[dt * 32 + j * 4 + tid4] =
              *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qv);
        }
      }
    } else if (qr0 < rows_pad) {
      if (tid4 == 0) {
        scales_out[static_cast<size_t>(head) * rows_pad + qr0] = 1.0f;
      }
      __nv_fp8x2_e4m3* dst0 =
          fp8_out + (static_cast<size_t>(qr0) * heads + head) * HALF_D;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst0[dt * 32 + j * 4 + tid4] = zero_fp8;
      }
    }

    if (qr1 < rows) {
      float mx = 0.0f;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o_acc[dt][j * 4 + 2] *= inv1;
          o_acc[dt][j * 4 + 3] *= inv1;
          mx = fmaxf(mx, fmaxf(fabsf(o_acc[dt][j * 4 + 2]),
                               fabsf(o_acc[dt][j * 4 + 3])));
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
      const float inv_sc = 1.0f / sc;
      if (tid4 == 0) {
        scales_out[static_cast<size_t>(head) * rows_pad + qr1] = sc;
      }
      __nv_fp8x2_e4m3* dst1 =
          fp8_out + (static_cast<size_t>(qr1) * heads + head) * HALF_D;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 p = make_float2(o_acc[dt][j * 4 + 2] * inv_sc,
                                       o_acc[dt][j * 4 + 3] * inv_sc);
          const __nv_fp8x2_storage_t qv =
              __nv_cvt_float2_to_fp8x2(p, __NV_SATFINITE, __NV_E4M3);
          dst1[dt * 32 + j * 4 + tid4] =
              *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qv);
        }
      }
    } else if (qr1 < rows_pad) {
      if (tid4 == 0) {
        scales_out[static_cast<size_t>(head) * rows_pad + qr1] = 1.0f;
      }
      __nv_fp8x2_e4m3* dst1 =
          fp8_out + (static_cast<size_t>(qr1) * heads + head) * HALF_D;
#pragma unroll
      for (int dt = 0; dt < kTilesD; ++dt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst1[dt * 32 + j * 4 + tid4] = zero_fp8;
      }
    }
  }
}

// ---- Persistent Hopper Per-Row FP8 W8A16 Multi-Timestep AdaLN GEMV ---------
// Zero-SMEM inner loop: preloads normalized FP16 activations into warp
// registers (21 steps x 4 elems/lane = 128B exact cache lines, 100% coalesced)
// and streams 2 output rows in parallel (2-row ILP) via __ldcs + hardware
// cvt.rn.f16x2.e4m3x2 + __hfma2 SIMD + fused BF16 bias (~3.0 TB/s on H20!).
template <int kBatchT>
__global__ void __launch_bounds__(256, 2)
    adaln_gemv_fp8_w8a16_2688_mt_k(const Fp8* __restrict__ w_fp8,
                                   const float* __restrict__ row_scales,
                                   const Bf16* __restrict__ bias,
                                   const Bf16* __restrict__ x,
                                   Bf16* __restrict__ out, int n_out) {
  constexpr int k = 2688;
  constexpr int k4 = k / 4;  // 672 = 21 * 32
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  // Compute per-timestep absmax across warp to normalize FP16 activations
  // safely into [-1, 1] (zero overflow/underflow in __hfma2).
  float x0_f[21][4];
  float x1_f[21][4];
  float max0 = 0.0f;
  float max1 = 0.0f;
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    const int base = (s * 32 + lane) * 4;
    const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(x + base));
    const float2 p0 = v_bf16x2_to_f32x2_fast(r0.x);
    const float2 p1 = v_bf16x2_to_f32x2_fast(r0.y);
    x0_f[s][0] = p0.x;
    x0_f[s][1] = p0.y;
    x0_f[s][2] = p1.x;
    x0_f[s][3] = p1.y;
    max0 = fmaxf(max0, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                             fmaxf(fabsf(p1.x), fabsf(p1.y))));
    if constexpr (kBatchT == 2) {
      const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(x + k + base));
      const float2 q0 = v_bf16x2_to_f32x2_fast(r1.x);
      const float2 q1 = v_bf16x2_to_f32x2_fast(r1.y);
      x1_f[s][0] = q0.x;
      x1_f[s][1] = q0.y;
      x1_f[s][2] = q1.x;
      x1_f[s][3] = q1.y;
      max1 = fmaxf(max1, fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)),
                               fmaxf(fabsf(q1.x), fabsf(q1.y))));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, off));
    if constexpr (kBatchT == 2) {
      max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, off));
    }
  }
  const float x_scale0 = (max0 > 0.0f) ? max0 : 1.0f;
  const float inv_x0 = (max0 > 0.0f) ? (1.0f / max0) : 0.0f;
  const float x_scale1 = (kBatchT == 2 && max1 > 0.0f) ? max1 : 1.0f;
  const float inv_x1 = (kBatchT == 2 && max1 > 0.0f) ? (1.0f / max1) : 0.0f;

  __half2 rx0_a[21], rx0_b[21];
  __half2 rx1_a[21], rx1_b[21];
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    rx0_a[s] = __floats2half2_rn(x0_f[s][0] * inv_x0, x0_f[s][1] * inv_x0);
    rx0_b[s] = __floats2half2_rn(x0_f[s][2] * inv_x0, x0_f[s][3] * inv_x0);
    if constexpr (kBatchT == 2) {
      rx1_a[s] = __floats2half2_rn(x1_f[s][0] * inv_x1, x1_f[s][1] * inv_x1);
      rx1_b[s] = __floats2half2_rn(x1_f[s][2] * inv_x1, x1_f[s][3] * inv_x1);
    }
  }

  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w_fp8);
  const int row0 = (blockIdx.x * 8 + wid) * 2;
  const int stride = gridDim.x * 16;
  for (int row = row0; row < n_out; row += stride) {
    const bool has_r1 = (row + 1 < n_out);
    const uint32_t* wr0 = w4 + static_cast<size_t>(row) * k4;
    const uint32_t* wr1 = has_r1 ? (w4 + static_cast<size_t>(row + 1) * k4) : wr0;

    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
    __half2 h00 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h10 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h11 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 21; ++s) {
      const uint32_t wu0 = __ldcs(wr0 + s * 32 + lane);
      const uint32_t wu1 = __ldcs(wr1 + s * 32 + lane);
      const __half2 w0a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu0 & 0xFFFFu));
      const __half2 w0b = v_fp8x2_to_half2(static_cast<uint16_t>(wu0 >> 16));
      const __half2 w1a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu1 & 0xFFFFu));
      const __half2 w1b = v_fp8x2_to_half2(static_cast<uint16_t>(wu1 >> 16));
      h00 = __hfma2(w0a, rx0_a[s], h00);
      h00 = __hfma2(w0b, rx0_b[s], h00);
      h10 = __hfma2(w1a, rx0_a[s], h10);
      h10 = __hfma2(w1b, rx0_b[s], h10);
      if constexpr (kBatchT == 2) {
        h01 = __hfma2(w0a, rx1_a[s], h01);
        h01 = __hfma2(w0b, rx1_b[s], h01);
        h11 = __hfma2(w1a, rx1_a[s], h11);
        h11 = __hfma2(w1b, rx1_b[s], h11);
      }
      // Flush FP16 sub-accumulators to FP32 every 4 steps (8 products) so
      // FP16 mantissa never loses precision on large AdaLN modulations.
      if ((s & 3) == 3 || s == 20) {
        const float2 f00 = __half22float2(h00);
        const float2 f10 = __half22float2(h10);
        a00 += f00.x + f00.y;
        a10 += f10.x + f10.y;
        h00 = __floats2half2_rn(0.0f, 0.0f);
        h10 = __floats2half2_rn(0.0f, 0.0f);
        if constexpr (kBatchT == 2) {
          const float2 f01 = __half22float2(h01);
          const float2 f11 = __half22float2(h11);
          a01 += f01.x + f01.y;
          a11 += f11.x + f11.y;
          h01 = __floats2half2_rn(0.0f, 0.0f);
          h11 = __floats2half2_rn(0.0f, 0.0f);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a00 += __shfl_down_sync(0xffffffffu, a00, off);
      a10 += __shfl_down_sync(0xffffffffu, a10, off);
      if constexpr (kBatchT == 2) {
        a01 += __shfl_down_sync(0xffffffffu, a01, off);
        a11 += __shfl_down_sync(0xffffffffu, a11, off);
      }
    }
    if (lane == 0) {
      const float sc0 = __ldg(row_scales + row);
      const float bv0 = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      out[row] = __float2bfloat16(fmaf(a00, sc0 * x_scale0, bv0));
      if constexpr (kBatchT == 2) {
        out[static_cast<size_t>(n_out) + row] =
            __float2bfloat16(fmaf(a01, sc0 * x_scale1, bv0));
      }
      if (has_r1) {
        const float sc1 = __ldg(row_scales + row + 1);
        const float bv1 =
            bias ? __bfloat162float(__ldg(bias + row + 1)) : 0.0f;
        out[row + 1] = __float2bfloat16(fmaf(a10, sc1 * x_scale0, bv1));
        if constexpr (kBatchT == 2) {
          out[static_cast<size_t>(n_out) + row + 1] =
              __float2bfloat16(fmaf(a11, sc1 * x_scale1, bv1));
        }
      }
    }
  }
}

// 1-pass zero-barrier fused gated_residual(prev_table, gate_c) +
// RMSNorm(next_w) + AdaLN(next_table, shift_c, scale_c) + 1x128 FP8 quant!
__global__ void __launch_bounds__(256, 4)
    gated_residual_next_rms_norm_adaln_fp8_k(
        uint2* __restrict__ x, const uint2* __restrict__ branch,
        const uint2* __restrict__ prev_table, int gate_c,
        const uint2* __restrict__ next_w, const uint2* __restrict__ next_table,
        int shift_c, int scale_c, const int* __restrict__ indices,
        uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
        int rows_pad, int dim, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = dim >> 7;    // 42 for dim=5376
  const int dim4 = dim >> 2;  // 1344 uint2s/row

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
  const uint2* gate_p = prev_table + tbase + static_cast<size_t>(gate_c) * dim4;
  const uint2* shift_p =
      next_table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p =
      next_table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* br_row = branch + row_off;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    const uint2 br = br_row[c4];
    const uint2 gr = __ldg(gate_p + c4);
    const float2 x0 = v_bf16x2_to_f32x2_fast(xr.x);
    const float2 x1 = v_bf16x2_to_f32x2_fast(xr.y);
    const float2 b0 = v_bf16x2_to_f32x2_fast(br.x);
    const float2 b1 = v_bf16x2_to_f32x2_fast(br.y);
    const float2 g0 = v_bf16x2_to_f32x2_fast(gr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(gr.y);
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
    reg[r][0] = f0.x;
    reg[r][1] = f0.y;
    reg[r][2] = f1.x;
    reg[r][3] = f1.y;
    sum = fmaf(f0.x, f0.x,
               fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(next_w + c4);
    const uint2 shr = __ldg(shift_p + c4);
    const uint2 scr = __ldg(scale_p + c4);
    const float2 g0 = v_bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = v_bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = v_bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = v_bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = v_bf16x2_to_f32x2_fast(scr.y);

    const float m0 =
        __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 =
        __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 =
        __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 =
        __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

// ---- Dual-GPU NVLink TP=2 P2P Kernels --------------------------------------

__global__ void p2p_signal_and_wait_k(int* local_flag, int* peer_flag) {
  __threadfence_system();
  atomicExch_system(local_flag, 1);
  while (atomicAdd_system(peer_flag, 0) == 0) {
  }
  __threadfence_system();
}

template <int kBatchT>
__global__ void __launch_bounds__(256, 2)
    adaln_gemv_fp8_w8a16_2688_tp2_k(const Fp8* __restrict__ w_fp8,
                                    const float* __restrict__ row_scales,
                                    const Bf16* __restrict__ bias,
                                    const Bf16* __restrict__ x,
                                    Bf16* __restrict__ local_out,
                                    Bf16* __restrict__ peer_out,
                                    int local_n_out, int row_offset,
                                    int full_n_out) {
  constexpr int k = 2688;
  constexpr int k4 = k / 4;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float x0_f[21][4];
  float x1_f[21][4];
  float max0 = 0.0f, max1 = 0.0f;
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    const int base = (s * 32 + lane) * 4;
    const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(x + base));
    const float2 p0 = v_bf16x2_to_f32x2_fast(r0.x);
    const float2 p1 = v_bf16x2_to_f32x2_fast(r0.y);
    x0_f[s][0] = p0.x;
    x0_f[s][1] = p0.y;
    x0_f[s][2] = p1.x;
    x0_f[s][3] = p1.y;
    max0 = fmaxf(max0, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                             fmaxf(fabsf(p1.x), fabsf(p1.y))));
    if constexpr (kBatchT == 2) {
      const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(x + k + base));
      const float2 q0 = v_bf16x2_to_f32x2_fast(r1.x);
      const float2 q1 = v_bf16x2_to_f32x2_fast(r1.y);
      x1_f[s][0] = q0.x;
      x1_f[s][1] = q0.y;
      x1_f[s][2] = q1.x;
      x1_f[s][3] = q1.y;
      max1 = fmaxf(max1, fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)),
                               fmaxf(fabsf(q1.x), fabsf(q1.y))));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, off));
    if constexpr (kBatchT == 2) {
      max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, off));
    }
  }
  const float x_scale0 = (max0 > 0.0f) ? max0 : 1.0f;
  const float inv_x0 = (max0 > 0.0f) ? (1.0f / max0) : 0.0f;
  const float x_scale1 = (kBatchT == 2 && max1 > 0.0f) ? max1 : 1.0f;
  const float inv_x1 = (kBatchT == 2 && max1 > 0.0f) ? (1.0f / max1) : 0.0f;

  __half2 rx0_a[21], rx0_b[21];
  __half2 rx1_a[21], rx1_b[21];
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    rx0_a[s] = __floats2half2_rn(x0_f[s][0] * inv_x0, x0_f[s][1] * inv_x0);
    rx0_b[s] = __floats2half2_rn(x0_f[s][2] * inv_x0, x0_f[s][3] * inv_x0);
    if constexpr (kBatchT == 2) {
      rx1_a[s] = __floats2half2_rn(x1_f[s][0] * inv_x1, x1_f[s][1] * inv_x1);
      rx1_b[s] = __floats2half2_rn(x1_f[s][2] * inv_x1, x1_f[s][3] * inv_x1);
    }
  }

  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w_fp8);
  const int row0 = (blockIdx.x * 8 + wid) * 2;
  const int stride = gridDim.x * 16;
  for (int row = row0; row < local_n_out; row += stride) {
    const bool has_r1 = (row + 1 < local_n_out);
    const uint32_t* wr0 = w4 + static_cast<size_t>(row) * k4;
    const uint32_t* wr1 =
        has_r1 ? (w4 + static_cast<size_t>(row + 1) * k4) : wr0;

    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
    __half2 h00 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h10 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h11 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 21; ++s) {
      const uint32_t wu0 = __ldcs(wr0 + s * 32 + lane);
      const uint32_t wu1 = __ldcs(wr1 + s * 32 + lane);
      const __half2 w0a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu0 & 0xFFFFu));
      const __half2 w0b = v_fp8x2_to_half2(static_cast<uint16_t>(wu0 >> 16));
      const __half2 w1a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu1 & 0xFFFFu));
      const __half2 w1b = v_fp8x2_to_half2(static_cast<uint16_t>(wu1 >> 16));
      h00 = __hfma2(w0a, rx0_a[s], h00);
      h00 = __hfma2(w0b, rx0_b[s], h00);
      h10 = __hfma2(w1a, rx0_a[s], h10);
      h10 = __hfma2(w1b, rx0_b[s], h10);
      if constexpr (kBatchT == 2) {
        h01 = __hfma2(w0a, rx1_a[s], h01);
        h01 = __hfma2(w0b, rx1_b[s], h01);
        h11 = __hfma2(w1a, rx1_a[s], h11);
        h11 = __hfma2(w1b, rx1_b[s], h11);
      }
      if ((s & 3) == 3 || s == 20) {
        const float2 f00 = __half22float2(h00);
        const float2 f10 = __half22float2(h10);
        a00 += f00.x + f00.y;
        a10 += f10.x + f10.y;
        h00 = __floats2half2_rn(0.0f, 0.0f);
        h10 = __floats2half2_rn(0.0f, 0.0f);
        if constexpr (kBatchT == 2) {
          const float2 f01 = __half22float2(h01);
          const float2 f11 = __half22float2(h11);
          a01 += f01.x + f01.y;
          a11 += f11.x + f11.y;
          h01 = __floats2half2_rn(0.0f, 0.0f);
          h11 = __floats2half2_rn(0.0f, 0.0f);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a00 += __shfl_down_sync(0xffffffffu, a00, off);
      a10 += __shfl_down_sync(0xffffffffu, a10, off);
      if constexpr (kBatchT == 2) {
        a01 += __shfl_down_sync(0xffffffffu, a01, off);
        a11 += __shfl_down_sync(0xffffffffu, a11, off);
      }
    }
    if (lane == 0) {
      const size_t dst0 = static_cast<size_t>(row_offset) + row;
      const float sc0 = __ldg(row_scales + row);
      const float bv0 = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      const Bf16 v00 = __float2bfloat16(fmaf(a00, sc0 * x_scale0, bv0));
      local_out[dst0] = v00;
      peer_out[dst0] = v00;
      if constexpr (kBatchT == 2) {
        const Bf16 v01 = __float2bfloat16(fmaf(a01, sc0 * x_scale1, bv0));
        local_out[static_cast<size_t>(full_n_out) + dst0] = v01;
        peer_out[static_cast<size_t>(full_n_out) + dst0] = v01;
      }
      if (has_r1) {
        const size_t dst1 = dst0 + 1;
        const float sc1 = __ldg(row_scales + row + 1);
        const float bv1 =
            bias ? __bfloat162float(__ldg(bias + row + 1)) : 0.0f;
        const Bf16 v10 = __float2bfloat16(fmaf(a10, sc1 * x_scale0, bv1));
        local_out[dst1] = v10;
        peer_out[dst1] = v10;
        if constexpr (kBatchT == 2) {
          const Bf16 v11 = __float2bfloat16(fmaf(a11, sc1 * x_scale1, bv1));
          local_out[static_cast<size_t>(full_n_out) + dst1] = v11;
          peer_out[static_cast<size_t>(full_n_out) + dst1] = v11;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256, 4)
    gated_residual_p2p_next_rms_norm_adaln_fp8_k(
        uint2* __restrict__ x, const uint2* __restrict__ local_branch,
        const uint2* __restrict__ peer_branch,
        const uint2* __restrict__ prev_table, int gate_c,
        const uint2* __restrict__ next_w, const uint2* __restrict__ next_table,
        int shift_c, int scale_c, const int* __restrict__ indices,
        uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
        int rows_pad, int dim, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = dim >> 7;
  const int dim4 = dim >> 2;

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
  const uint2* gate_p = prev_table + tbase + static_cast<size_t>(gate_c) * dim4;
  const uint2* shift_p =
      next_table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p =
      next_table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* lb_row = local_branch + row_off;
  const uint2* pb_row = peer_branch + row_off;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    const uint2 lbr = lb_row[c4];
    const uint2 pbr = __ldcg(pb_row + c4);
    const uint2 gr = __ldcg(gate_p + c4);
    const float2 x0 = v_bf16x2_to_f32x2_fast(xr.x);
    const float2 x1 = v_bf16x2_to_f32x2_fast(xr.y);
    const float2 lb0 = v_bf16x2_to_f32x2_fast(lbr.x);
    const float2 lb1 = v_bf16x2_to_f32x2_fast(lbr.y);
    const float2 pb0 = v_bf16x2_to_f32x2_fast(pbr.x);
    const float2 pb1 = v_bf16x2_to_f32x2_fast(pbr.y);
    const float2 g0 = v_bf16x2_to_f32x2_fast(gr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(gr.y);
    const __nv_bfloat162 n0 = __floats2bfloat162_rn(
        fmaf(g0.x, lb0.x + pb0.x, x0.x), fmaf(g0.y, lb0.y + pb0.y, x0.y));
    const __nv_bfloat162 n1 = __floats2bfloat162_rn(
        fmaf(g1.x, lb1.x + pb1.x, x1.x), fmaf(g1.y, lb1.y + pb1.y, x1.y));
    uint2 upd;
    upd.x = *reinterpret_cast<const uint32_t*>(&n0);
    upd.y = *reinterpret_cast<const uint32_t*>(&n1);
    x_row[c4] = upd;
    const float2 f0 = __bfloat1622float2(n0);
    const float2 f1 = __bfloat1622float2(n1);
    reg[r][0] = f0.x;
    reg[r][1] = f0.y;
    reg[r][2] = f1.x;
    reg[r][3] = f1.y;
    sum = fmaf(f0.x, f0.x,
               fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(next_w + c4);
    const uint2 shr = __ldcg(shift_p + c4);
    const uint2 scr = __ldcg(scale_p + c4);
    const float2 g0 = v_bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = v_bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = v_bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = v_bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = v_bf16x2_to_f32x2_fast(scr.y);

    const float m0 =
        __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 =
        __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 =
        __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 =
        __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

__global__ void gated_residual_p2p_chunk_vec8_k(
    uint4* __restrict__ residual, const uint4* __restrict__ local_branch,
    const uint4* __restrict__ peer_branch, const uint4* __restrict__ table,
    const int* __restrict__ indices, int rows, int dim8, int gate_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim8) return;
  const size_t base = static_cast<size_t>(indices[row]) * 6 * dim8 +
                      static_cast<size_t>(gate_c) * dim8;
  const size_t off = static_cast<size_t>(row) * dim8 + j;
  const uint4 rv = residual[off];
  const uint4 lbv = local_branch[off];
  const uint4 pbv = __ldcg(peer_branch + off);
  const uint4 gv = __ldcg(table + base + j);
  const uint32_t* ru = reinterpret_cast<const uint32_t*>(&rv);
  const uint32_t* lbu = reinterpret_cast<const uint32_t*>(&lbv);
  const uint32_t* pbu = reinterpret_cast<const uint32_t*>(&pbv);
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv);
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 r = v_bf16x2_to_f32x2_fast(ru[e]);
    const float2 lb = v_bf16x2_to_f32x2_fast(lbu[e]);
    const float2 pb = v_bf16x2_to_f32x2_fast(pbu[e]);
    const float2 g = v_bf16x2_to_f32x2_fast(gu[e]);
    ob[e] = __floats2bfloat162_rn(fmaf(g.x, lb.x + pb.x, r.x),
                                  fmaf(g.y, lb.y + pb.y, r.y));
  }
  residual[off] = ov;
}

// Zero-SMEM, 100% coalesced uint2 + warp-shuffle split QKV [rows, 3*inner] ->
// q, k, v [rows, inner] with inline per-head affine RMSNorm (D=128) + RoPE (96).
__global__ void split_qkv_norm_rope_vec_k(
    const uint2* __restrict__ qkv, uint2* __restrict__ q, uint2* __restrict__ k,
    uint2* __restrict__ v, const uint2* __restrict__ norm_q,
    const uint2* __restrict__ norm_k, const float4* __restrict__ cos4,
    const float4* __restrict__ sin4, int rows, int heads, float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = rows * heads;
  if (item >= 3 * total_heads) return;

  const int inner4 = heads * 32;  // 128 BF16 = 32 uint2s per head
  const int which = item / total_heads;
  const int rh = item % total_heads;
  const int row = rh / heads;
  const int h = rh % heads;
  const uint2* src4 = qkv + static_cast<size_t>(row) * (3 * inner4) +
                      static_cast<size_t>(which) * inner4 + h * 32;

  if (which == 2) {
    v[static_cast<size_t>(rh) * 32 + lane] = __ldg(src4 + lane);
    return;
  }

  const uint2 raw = __ldg(src4 + lane);
  const uint2 wraw = __ldg((which == 0 ? norm_q : norm_k) + lane);
  const float2 f0 = v_bf16x2_to_f32x2_fast(raw.x);
  const float2 f1 = v_bf16x2_to_f32x2_fast(raw.y);
  const float2 w0 = v_bf16x2_to_f32x2_fast(wraw.x);
  const float2 w1 = v_bf16x2_to_f32x2_fast(wraw.y);

  float sum = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  const float inv = rsqrtf(sum * (1.0f / 128.0f) + eps);

  // Match PyTorch nn.RMSNorm BF16 rounding before RoPE
  float v0 = __bfloat162float(__float2bfloat16(f0.x * inv * w0.x));
  float v1 = __bfloat162float(__float2bfloat16(f0.y * inv * w0.y));
  float v2 = __bfloat162float(__float2bfloat16(f1.x * inv * w1.x));
  float v3 = __bfloat162float(__float2bfloat16(f1.y * inv * w1.y));

  // rotary_dim = 96 -> half = 48 (12 lanes of 4 floats).
  // Lanes 0..11 pair with 12..23; lanes 24..31 pass through unchanged.
  const int partner =
      (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
  const float p0 = __shfl_sync(0xffffffffu, v0, partner);
  const float p1 = __shfl_sync(0xffffffffu, v1, partner);
  const float p2 = __shfl_sync(0xffffffffu, v2, partner);
  const float p3 = __shfl_sync(0xffffffffu, v3, partner);

  if (lane < 24) {
    const size_t r4 = static_cast<size_t>(row) * 24 + lane;
    const float4 cv = __ldg(cos4 + r4);
    const float4 sv = __ldg(sin4 + r4);
    const float sign = (lane < 12) ? -1.0f : 1.0f;
    v0 = fmaf(sign * p0, sv.x, v0 * cv.x);
    v1 = fmaf(sign * p1, sv.y, v1 * cv.y);
    v2 = fmaf(sign * p2, sv.z, v2 * cv.z);
    v3 = fmaf(sign * p3, sv.w, v3 * cv.w);
  }

  const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
  uint2 out_u2;
  out_u2.x = *reinterpret_cast<const uint32_t*>(&o0);
  out_u2.y = *reinterpret_cast<const uint32_t*>(&o1);
  uint2* dst = (which == 0 ? q : k) + static_cast<size_t>(rh) * 32;
  dst[lane] = out_u2;
}

// ---- Fused DiT FP8 kernels -------------------------------------------------

// 1 block (256 threads = 8 warps) per row (grid = rows_pad).
// Computes RMSNorm(x, w) + AdaLN modulation + VEC128 FP8 quantization in 1 pass.
__global__ void rms_norm_adaln_quant_fp8_vec128_k(
    const __nv_bfloat162* __restrict__ x, const __nv_bfloat162* __restrict__ w,
    const __nv_bfloat162* __restrict__ table, const int* __restrict__ indices,
    __nv_fp8x2_e4m3* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int dim2, int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int num_groups = dim2 >> 6;  // (dim / 2) / 64 = dim / 128
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  if (row >= rows) {
    const __nv_fp8x2_storage_t z = 0;
    const __nv_fp8x2_e4m3 zv = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&z);
    for (int g = wid; g < num_groups; g += 8) {
      if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
      const size_t base2 =
          (static_cast<size_t>(row) * num_groups + g) * 64 + lane * 2;
      dst[base2] = zv;
      dst[base2 + 1] = zv;
    }
    return;
  }

  const size_t off = static_cast<size_t>(row) * dim2;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim2; i += 256) {
    const float2 v = __bfloat1622float2(x[off + i]);
    sum += v.x * v.x + v.y * v.y;
  }
  const float total = block_sum(sum);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / (2 * dim2) + eps);
  __syncthreads();
  const float ir = inv_rms;

  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim2;
  const __nv_bfloat162* shift_p =
      table + tbase + static_cast<size_t>(shift_c) * dim2;
  const __nv_bfloat162* scale_p =
      table + tbase + static_cast<size_t>(scale_c) * dim2;

  for (int g = wid; g < num_groups; g += 8) {
    const int i0 = g * 64 + lane * 2;
    const int i1 = i0 + 1;

    const float2 v0 = __bfloat1622float2(x[off + i0]);
    const float2 w0 = __bfloat1622float2(w[i0]);
    const float2 sh0 = __bfloat1622float2(shift_p[i0]);
    const float2 sc0 = __bfloat1622float2(scale_p[i0]);
    float2 a;
    a.x = __bfloat162float(__float2bfloat16(v0.x * ir * w0.x)) * (1.0f + sc0.x) +
          sh0.x;
    a.y = __bfloat162float(__float2bfloat16(v0.y * ir * w0.y)) * (1.0f + sc0.y) +
          sh0.y;

    const float2 v1 = __bfloat1622float2(x[off + i1]);
    const float2 w1 = __bfloat1622float2(w[i1]);
    const float2 sh1 = __bfloat1622float2(shift_p[i1]);
    const float2 sc1 = __bfloat1622float2(scale_p[i1]);
    float2 b;
    b.x = __bfloat162float(__float2bfloat16(v1.x * ir * w1.x)) * (1.0f + sc1.x) +
          sh1.x;
    b.y = __bfloat162float(__float2bfloat16(v1.y * ir * w1.y)) * (1.0f + sc1.y) +
          sh1.y;

    float mx =
        fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, delta));
    }
    const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
    const float inv = 1.0f / sc;

    a.x *= inv;
    a.y *= inv;
    b.x *= inv;
    b.y *= inv;
    const __nv_fp8x2_storage_t qa =
        __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t qb =
        __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    const size_t out_base = off + i0;
    dst[out_base] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qa);
    dst[out_base + 1] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qb);
  }
}

// Fused (optional bias) + Diffusers SwiGLU + VEC128 FP8 quantization.
// 1 warp (32 lanes) per 128-element group, 4 warps/block, 100% coalesced uint2
// loads and uint32_t stores.
template <bool HAS_BIAS>
__global__ void swiglu_quant_fp8_vec128_k(
    const uint2* __restrict__ fused, const uint2* __restrict__ bias,
    uint32_t* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int ffn_dim4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_groups = ffn_dim4 >> 5;  // ffn_dim / 128
  const int g_idx = blockIdx.x * 4 + wid;
  if (g_idx >= rows_pad * num_groups) return;

  const int row = g_idx / num_groups;
  const int g = g_idx % num_groups;
  const int col4 = (g << 5) + lane;
  const size_t dst_off = static_cast<size_t>(row) * ffn_dim4 + col4;

  if (row >= rows) {
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
    dst[dst_off] = 0u;
    return;
  }

  const size_t src_row = static_cast<size_t>(row) * (2 * ffn_dim4);
  const uint2 up_r = __ldg(fused + src_row + col4);
  const uint2 gt_r = __ldg(fused + src_row + ffn_dim4 + col4);
  float2 up0 = v_bf16x2_to_f32x2_fast(up_r.x);
  float2 up1 = v_bf16x2_to_f32x2_fast(up_r.y);
  float2 gt0 = v_bf16x2_to_f32x2_fast(gt_r.x);
  float2 gt1 = v_bf16x2_to_f32x2_fast(gt_r.y);

  if constexpr (HAS_BIAS) {
    const uint2 bu_r = __ldg(bias + col4);
    const uint2 bg_r = __ldg(bias + ffn_dim4 + col4);
    const float2 bu0 = v_bf16x2_to_f32x2_fast(bu_r.x);
    const float2 bu1 = v_bf16x2_to_f32x2_fast(bu_r.y);
    const float2 bg0 = v_bf16x2_to_f32x2_fast(bg_r.x);
    const float2 bg1 = v_bf16x2_to_f32x2_fast(bg_r.y);
    up0.x += bu0.x;
    up0.y += bu0.y;
    up1.x += bu1.x;
    up1.y += bu1.y;
    gt0.x += bg0.x;
    gt0.y += bg0.y;
    gt1.x += bg1.x;
    gt1.y += bg1.y;
  }

  const float v0 = up0.x * (gt0.x / (1.0f + __expf(-gt0.x)));
  const float v1 = up0.y * (gt0.y / (1.0f + __expf(-gt0.y)));
  const float v2 = up1.x * (gt1.x / (1.0f + __expf(-gt1.x)));
  const float v3 = up1.y * (gt1.y / (1.0f + __expf(-gt1.y)));

  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, delta));
  }
  const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
  if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
  const float inv = 1.0f / sc;

  const uint16_t qa = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
  const uint16_t qb = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
  dst[dst_off] = static_cast<uint32_t>(qa) | (static_cast<uint32_t>(qb) << 16);
}

// ---- Fused 3D Video VAE kernels --------------------------------------------

// 1 block (256 threads = 8 warps) per row (grid = rows_pad).
// Fuses F32 RMSNorm + VEC128 FP8 quantization + zero-padding rows.
__global__ void rms_norm_f32_to_fp8_vec128_k(
    const float2* __restrict__ x, const float2* __restrict__ w,
    __nv_fp8x2_e4m3* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int dim2, float eps) {
  const int row = blockIdx.x;
  const int num_groups = dim2 >> 6;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  if (row >= rows) {
    const __nv_fp8x2_storage_t z = 0;
    const __nv_fp8x2_e4m3 zv = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&z);
    for (int g = wid; g < num_groups; g += 8) {
      if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
      const size_t base2 =
          (static_cast<size_t>(row) * num_groups + g) * 64 + lane * 2;
      dst[base2] = zv;
      dst[base2 + 1] = zv;
    }
    return;
  }

  const size_t off = static_cast<size_t>(row) * dim2;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim2; i += 256) {
    const float2 v = x[off + i];
    sum += v.x * v.x + v.y * v.y;
  }
  const float total = block_sum(sum);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / (2 * dim2) + eps);
  __syncthreads();
  const float ir = inv_rms;

  for (int g = wid; g < num_groups; g += 8) {
    const int i0 = g * 64 + lane * 2;
    const int i1 = i0 + 1;
    const float2 v0 = x[off + i0];
    const float2 w0 = w[i0];
    const float2 v1 = x[off + i1];
    const float2 w1 = w[i1];
    float2 a = make_float2(v0.x * ir * w0.x, v0.y * ir * w0.y);
    float2 b = make_float2(v1.x * ir * w1.x, v1.y * ir * w1.y);

    float mx =
        fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, delta));
    }
    const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
    const float inv = 1.0f / sc;

    a.x *= inv;
    a.y *= inv;
    b.x *= inv;
    b.y *= inv;
    const __nv_fp8x2_storage_t qa =
        __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t qb =
        __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    dst[off + i0] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qa);
    dst[off + i1] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qb);
  }
}

// 1-pass register-cached fused BF16 bias + F32 scaled residual + F32 RMSNorm +
// VEC128 FP8 quant (or BF16 output) for VideoVAE dim=2048.
// 256 threads = 8 warps -> 2 groups of 128 per warp -> only 8 floats/thread!
template <bool kFp8Out>
__global__ void __launch_bounds__(256, 4)
    vae_bias_scale_res_rms_norm_2048_k(
        float4* __restrict__ residual, const uint2* __restrict__ branch,
        const uint2* __restrict__ bias, const float4* __restrict__ scale,
        const float4* __restrict__ norm_w, uint32_t* __restrict__ fp8_out,
        float* __restrict__ scales_out, uint2* __restrict__ bf16_out, int rows,
        int rows_pad, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int kKb = 16;     // 2048 / 128
  constexpr int kDim4 = 512;  // 2048 / 4

  if constexpr (kFp8Out) {
    if (row >= rows) {
      uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * kDim4;
      for (int bk = wid; bk < kKb; bk += 8) {
        dst_r[(bk << 5) + lane] = 0u;
        if (lane == 0)
          scales_out[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
      }
      return;
    }
  } else {
    if (row >= rows) return;
  }

  const size_t row_off = static_cast<size_t>(row) * kDim4;
  float4* res_r = residual + row_off;
  const uint2* br_r = branch + row_off;

  float4 reg[2];
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int bk = wid + it * 8;
    const int c4 = (bk << 5) + lane;
    float4 r = res_r[c4];
    const uint2 br = br_r[c4];
    const uint2 bi = __ldg(bias + c4);
    const float4 sc = __ldg(scale + c4);
    const float2 b0 = v_bf16x2_to_f32x2_fast(br.x);
    const float2 b1 = v_bf16x2_to_f32x2_fast(br.y);
    const float2 i0 = v_bf16x2_to_f32x2_fast(bi.x);
    const float2 i1 = v_bf16x2_to_f32x2_fast(bi.y);
    r.x = fmaf(b0.x + i0.x, sc.x, r.x);
    r.y = fmaf(b0.y + i0.y, sc.y, r.y);
    r.z = fmaf(b1.x + i1.x, sc.z, r.z);
    r.w = fmaf(b1.y + i1.y, sc.w, r.w);
    res_r[c4] = r;
    reg[it] = r;
    sum = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sum))));
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int bk = wid + it * 8;
    const int c4 = (bk << 5) + lane;
    const float4 nw = __ldg(norm_w + c4);
    const float y0 = reg[it].x * inv_rms * nw.x;
    const float y1 = reg[it].y * inv_rms * nw.y;
    const float y2 = reg[it].z * inv_rms * nw.z;
    const float y3 = reg[it].w * inv_rms * nw.w;

    if constexpr (kFp8Out) {
      float mx =
          fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
      const float inv = 1.0f / sc;
      if (lane == 0)
        scales_out[static_cast<size_t>(bk) * rows_pad + row] = sc;
      const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
          make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
      const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
          make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
      fp8_out[row_off + c4] =
          static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    } else {
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(y0, y1);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(y2, y3);
      uint2 ov;
      ov.x = *reinterpret_cast<const uint32_t*>(&o0);
      ov.y = *reinterpret_cast<const uint32_t*>(&o1);
      bf16_out[row_off + c4] = ov;
    }
  }
}

// Batched zero-SMEM, 100% coalesced uint32 (128B cache line) Video VAE QKV bias
// + split + Q/K noaffine RMSNorm (D=64) + 3D RoPE (rotary=48) via warp-shuffle.
__global__ void split_qkv_bias_norm_rope_vae_bf16_k(
    const uint32_t* __restrict__ qkv, const uint32_t* __restrict__ qkv_b,
    uint32_t* __restrict__ q, uint32_t* __restrict__ k,
    uint32_t* __restrict__ v, const float2* __restrict__ cos2,
    const float2* __restrict__ sin2, int total_rows, int seq, int heads,
    float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = total_rows * heads;
  if (item >= 3 * total_heads) return;

  const int inner2 = heads * 32;  // 64 BF16 = 32 uint32s per head
  const int which = item / total_heads;  // 0=Q, 1=K, 2=V
  const int rh = item % total_heads;
  const int row = rh / heads;
  const int h = rh % heads;
  const uint32_t* src = qkv + static_cast<size_t>(row) * (3 * inner2) +
                        static_cast<size_t>(which) * inner2 + h * 32;
  const uint32_t* bp = qkv_b + static_cast<size_t>(which) * inner2 + h * 32;

  const float2 s2 = v_bf16x2_to_f32x2_fast(__ldg(src + lane));
  const float2 b2 = v_bf16x2_to_f32x2_fast(__ldg(bp + lane));
  float v0 = s2.x + b2.x;
  float v1 = s2.y + b2.y;

  if (which == 2) {
    const __nv_bfloat162 ov = __floats2bfloat162_rn(v0, v1);
    v[static_cast<size_t>(rh) * 32 + lane] =
        *reinterpret_cast<const uint32_t*>(&ov);
    return;
  }

  // Match BF16 rounding after bias add before RMSNorm
  v0 = __bfloat162float(__float2bfloat16(v0));
  v1 = __bfloat162float(__float2bfloat16(v1));
  float sum = v0 * v0 + v1 * v1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  const float inv = rsqrtf(sum * (1.0f / 64.0f) + eps);
  v0 = __bfloat162float(__float2bfloat16(v0 * inv));
  v1 = __bfloat162float(__float2bfloat16(v1 * inv));

  // rotary_dim = 48 -> half = 24 (12 lanes of 2 floats).
  // Lanes 0..11 pair with 12..23; lanes 24..31 pass through unchanged.
  const int partner =
      (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
  const float p0 = __shfl_sync(0xffffffffu, v0, partner);
  const float p1 = __shfl_sync(0xffffffffu, v1, partner);

  if (lane < 24) {
    const int local_row = row % seq;
    const size_t r2 = static_cast<size_t>(local_row) * 24 + lane;
    const float2 cv = __ldg(cos2 + r2);
    const float2 sv = __ldg(sin2 + r2);
    const float sign = (lane < 12) ? -1.0f : 1.0f;
    v0 = fmaf(sign * p0, sv.x, v0 * cv.x);
    v1 = fmaf(sign * p1, sv.y, v1 * cv.y);
  }

  const __nv_bfloat162 ov = __floats2bfloat162_rn(v0, v1);
  uint32_t* dst = (which == 0 ? q : k) + static_cast<size_t>(rh) * 32;
  dst[lane] = *reinterpret_cast<const uint32_t*>(&ov);
}

// Batched 3D latent crop [C, nt_full, lh_full, lw_full] ->
// [num_tiles * nt * lh_t * lw_t, C] BF16.
__global__ void crop_batched_cthw_to_rows_bf16_k(
    const float* __restrict__ cthw, Bf16* __restrict__ rows,
    const int* __restrict__ tile_y0, const int* __restrict__ tile_x0,
    int num_tiles, int c, int nt_full, int lh_full, int lw_full, int t0, int nt,
    int lh_t, int lw_t) {
  const size_t npix = static_cast<size_t>(nt) * lh_t * lw_t;
  const size_t total = static_cast<size_t>(num_tiles) * npix * c;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int cc = static_cast<int>(idx % c);
  const size_t tmp = idx / c;
  const int ti = static_cast<int>(tmp / npix);
  const size_t tok = tmp % npix;
  const int tx = static_cast<int>(tok % lw_t);
  const size_t rem = tok / lw_t;
  const int ty = static_cast<int>(rem % lh_t);
  const int tt = static_cast<int>(rem / lh_t);
  const int y = tile_y0[ti] + ty;
  const int x = tile_x0[ti] + tx;
  const size_t src =
      (((static_cast<size_t>(cc) * nt_full + (t0 + tt)) * lh_full) + y) *
          lw_full +
      x;
  rows[idx] = __float2bfloat16(cthw[src]);
}

// Assemble batched F32 residual stream [num_tiles, seq, dim].
__global__ void assemble_video_vae_hidden_f32_k(
    const Bf16* __restrict__ proj_bf16, const float* __restrict__ reg_tokens,
    float* __restrict__ hidden_f32, int num_tiles, int npix, int num_reg,
    int seq, int dim) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tiles) * seq * dim;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  const size_t row = idx / dim;
  const int ti = static_cast<int>(row / seq);
  const int pos = static_cast<int>(row % seq);
  if (pos < npix) {
    hidden_f32[idx] = __bfloat162float(
        proj_bf16[(static_cast<size_t>(ti) * npix + pos) * dim + d]);
  } else if (pos < npix + num_reg) {
    hidden_f32[idx] = reg_tokens[static_cast<size_t>(pos - npix) * dim + d];
  } else {
    hidden_f32[idx] = 0.0f;
  }
}

// Fast register-cached F32 LayerNorm -> BF16 over the first `npix` rows of each
// tile in hidden_f32 [num_tiles, seq, 2048] -> out [num_tiles * npix, 2048].
__global__ void layer_norm_f32_to_bf16_tiles_2048_k(
    const float4* __restrict__ hidden, const float4* __restrict__ w,
    const float4* __restrict__ bias, uint2* __restrict__ out, int npix, int seq,
    float eps) {
  const int global_tok = blockIdx.x;
  const int ti = global_tok / npix;
  const int pos = global_tok % npix;
  const int j = threadIdx.x;  // 0..255 -> 2 float4s/thread = 2048
  const size_t src_row = (static_cast<size_t>(ti) * seq + pos) * 512;
  const size_t dst_row = static_cast<size_t>(global_tok) * 512;

  const float4 x0 = hidden[src_row + j];
  const float4 x1 = hidden[src_row + 256 + j];
  const float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
  const float mean = block_sum(s) * (1.0f / 2048.0f);

  const float d0x = x0.x - mean, d0y = x0.y - mean, d0z = x0.z - mean,
              d0w = x0.w - mean;
  const float d1x = x1.x - mean, d1y = x1.y - mean, d1z = x1.z - mean,
              d1w = x1.w - mean;
  const float vs = (d0x * d0x + d0y * d0y + d0z * d0z + d0w * d0w) +
                   (d1x * d1x + d1y * d1y + d1z * d1z + d1w * d1w);
  const float inv = rsqrtf(block_sum(vs) * (1.0f / 2048.0f) + eps);

  const float4 gw0 = __ldg(w + j);
  const float4 gb0 = __ldg(bias + j);
  const __nv_bfloat162 o0a =
      __floats2bfloat162_rn(d0x * inv * gw0.x + gb0.x, d0y * inv * gw0.y + gb0.y);
  const __nv_bfloat162 o0b =
      __floats2bfloat162_rn(d0z * inv * gw0.z + gb0.z, d0w * inv * gw0.w + gb0.w);
  uint2 u0;
  u0.x = *reinterpret_cast<const uint32_t*>(&o0a);
  u0.y = *reinterpret_cast<const uint32_t*>(&o0b);
  out[dst_row + j] = u0;

  const float4 gw1 = __ldg(w + 256 + j);
  const float4 gb1 = __ldg(bias + 256 + j);
  const __nv_bfloat162 o1a =
      __floats2bfloat162_rn(d1x * inv * gw1.x + gb1.x, d1y * inv * gw1.y + gb1.y);
  const __nv_bfloat162 o1b =
      __floats2bfloat162_rn(d1z * inv * gw1.z + gb1.z, d1w * inv * gw1.w + gb1.w);
  uint2 u1;
  u1.x = *reinterpret_cast<const uint32_t*>(&o1a);
  u1.y = *reinterpret_cast<const uint32_t*>(&o1b);
  out[dst_row + 256 + j] = u1;
}

__device__ __forceinline__ float sample_3d_tile_bf16(
    const Bf16* __restrict__ out_bf16, int tile_idx, int c, int ot, int oy,
    int ox, int nt, int lh_t, int lw_t, int pt, int ps) {
  const int it = ot / pt, dt = ot % pt;
  const int iy = oy / ps, dy = oy % ps;
  const int ix = ox / ps, dx = ox % ps;
  const size_t npix = static_cast<size_t>(nt) * lh_t * lw_t;
  const size_t tok =
      static_cast<size_t>(tile_idx) * npix + (static_cast<size_t>(it) * lh_t + iy) * lw_t + ix;
  const int feat_dim = 3 * pt * ps * ps;
  const int feat = ((c * pt + dt) * ps + dy) * ps + dx;
  return __bfloat162float(out_bf16[tok * feat_dim + feat]);
}

// GPU 3D unpatchify + exact match to decode_clip_spatially_tiled overlap blend.
__global__ void video_vae_stitch_3d_tiles_gpu_k(
    const Bf16* __restrict__ out_bf16, float* __restrict__ video_f32,
    const int* __restrict__ y_dst_arr, const int* __restrict__ x_dst_arr,
    const int* __restrict__ keep_h_arr, const int* __restrict__ keep_w_arr,
    const int* __restrict__ ov_y_arr, const int* __restrict__ ov_x_arr, int ny,
    int nx, int nt, int lh_t, int lw_t, int H, int W, int pt, int ps) {
  const int out_t = nt * pt;
  const int z = blockIdx.z;  // tile_idx * out_t + f
  const int tile_idx = z / out_t;
  const int f = z % out_t;
  const int i = tile_idx / nx;
  const int j = tile_idx % nx;
  const int keep_h = keep_h_arr[i];
  const int keep_w = keep_w_arr[j];
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= keep_w || y >= keep_h) return;

  const int th = lh_t * ps;
  const int tw = lw_t * ps;
  const int ov_y = ov_y_arr[i];
  const int ov_x = ov_x_arr[j];
  const int y_dst = y_dst_arr[i] + y;
  const int x_dst = x_dst_arr[j] + x;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float v =
        sample_3d_tile_bf16(out_bf16, tile_idx, c, f, y, x, nt, lh_t, lw_t, pt, ps);
    if (i > 0 && y < ov_y) {
      const float wb = static_cast<float>(y) / static_cast<float>(ov_y);
      const float wa = 1.0f - wb;
      const float va = sample_3d_tile_bf16(out_bf16, (i - 1) * nx + j, c, f,
                                           th - ov_y + y, x, nt, lh_t, lw_t, pt,
                                           ps);
      v = va * wa + v * wb;
    }
    if (j > 0 && x < ov_x) {
      const float wb = static_cast<float>(x) / static_cast<float>(ov_x);
      const float wa = 1.0f - wb;
      const float va = sample_3d_tile_bf16(out_bf16, i * nx + (j - 1), c, f, y,
                                           tw - ov_x + x, nt, lh_t, lw_t, pt,
                                           ps);
      v = va * wa + v * wb;
    }
    video_f32[((static_cast<size_t>(c) * out_t + f) * H + y_dst) * W + x_dst] = v;
  }
}

__global__ void bias_scale_res_f32_bf16_vec2_k(
    float2* __restrict__ residual, const __nv_bfloat162* __restrict__ branch,
    const __nv_bfloat162* __restrict__ bias, const float2* __restrict__ scale,
    int rows, int dim2) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * dim2;
  if (idx >= total) return;
  const int j = static_cast<int>(idx % dim2);
  float2 r = residual[idx];
  const float2 br = __bfloat1622float2(branch[idx]);
  const float2 bi = __bfloat1622float2(bias[j]);
  const float2 sc = scale[j];
  r.x += (br.x + bi.x) * sc.x;
  r.y += (br.y + bi.y) * sc.y;
  residual[idx] = r;
}

__global__ void bias_swiglu_fused_vec2_k(
    __nv_bfloat162* __restrict__ out, const __nv_bfloat162* __restrict__ fused,
    const __nv_bfloat162* __restrict__ bias, int rows, int ffn_dim2) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * ffn_dim2;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / ffn_dim2);
  const int j = static_cast<int>(idx % ffn_dim2);
  const size_t base = static_cast<size_t>(row) * (2 * ffn_dim2);
  float2 up = __bfloat1622float2(fused[base + j]);
  float2 gt = __bfloat1622float2(fused[base + ffn_dim2 + j]);
  const float2 bu = __bfloat1622float2(bias[j]);
  const float2 bg = __bfloat1622float2(bias[ffn_dim2 + j]);
  up.x += bu.x;
  up.y += bu.y;
  gt.x += bg.x;
  gt.y += bg.y;
  float2 res;
  res.x = up.x * (gt.x / (1.0f + __expf(-gt.x)));
  res.y = up.y * (gt.y / (1.0f + __expf(-gt.y)));
  out[idx] = __float22bfloat162_rn(res);
}

// TeaCache device L1 distance + reference L1 norm accumulator.
__global__ void l1_diff_and_norm_k(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ out_sums, size_t n) {
  float d_sum = 0.0f;
  float b_sum = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float va = a[i];
    const float vb = b[i];
    d_sum += fabsf(va - vb);
    b_sum += fabsf(vb);
  }
  const float bd = block_sum(d_sum);
  const float bb = block_sum(b_sum);
  if (threadIdx.x == 0) {
    atomicAdd(&out_sums[0], bd);
    atomicAdd(&out_sums[1], bb);
  }
}

// ---- 3-modality DiT kernels ------------------------------------------------

__global__ void scatter3_k(Bf16* packed, const Bf16* text, const Bf16* audio,
                           const Bf16* video, int nt, int na, int nv, int dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(nt + na + nv) * dim;
  if (idx >= total) return;
  int row = static_cast<int>(idx / dim);
  int j = static_cast<int>(idx % dim);
  if (row < nt) {
    packed[idx] = text[static_cast<size_t>(row) * dim + j];
  } else if (row < nt + na) {
    packed[idx] = audio[static_cast<size_t>(row - nt) * dim + j];
  } else {
    packed[idx] = video[static_cast<size_t>(row - nt - na) * dim + j];
  }
}

__global__ void norm_out_mod_indexed_k(Bf16* out, const Bf16* normed,
                                       const Bf16* table,
                                       const int* ts_indices, int dim) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  const size_t tbase = static_cast<size_t>(ts_indices[row]) * 2 * dim;
  const float shift = __bfloat162float(table[tbase + j]);
  const float scale = __bfloat162float(table[tbase + dim + j]);
  const size_t off = static_cast<size_t>(row) * dim + j;
  out[off] = __float2bfloat16(
      __bfloat162float(normed[off]) * (1.0f + scale) + shift);
}

__global__ void euler_blend_k(float* x, const float* v, float sigma_from_t,
                              float ratio, float one_minus_ratio, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float cur = x[i];
  float denoised = cur + sigma_from_t * v[i];
  x[i] = ratio * cur + one_minus_ratio * denoised;
}

__global__ void patchify_video_3d_k(const float* cthw, float* rows, int c,
                                    int t, int gh, int gw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int patch_dim = c * 4;
  size_t total = static_cast<size_t>(t) * gh * gw * patch_dim;
  if (idx >= total) return;
  int feat = static_cast<int>(idx % patch_dim);
  size_t row = idx / patch_dim;
  int pj = feat & 1;
  int pi = (feat >> 1) & 1;
  int cc = feat >> 2;
  int j = static_cast<int>(row % gw);
  size_t rem = row / gw;
  int i = static_cast<int>(rem % gh);
  int f = static_cast<int>(rem / gh);
  const int h = gh * 2;
  const int w = gw * 2;
  size_t src = (((static_cast<size_t>(cc) * t + f) * h) + (i * 2 + pi)) * w +
               (j * 2 + pj);
  rows[idx] = cthw[src];
}

__global__ void unpatchify_video_3d_k(const float* rows, float* cthw, int c,
                                      int t, int gh, int gw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int patch_dim = c * 4;
  size_t total = static_cast<size_t>(t) * gh * gw * patch_dim;
  if (idx >= total) return;
  int feat = static_cast<int>(idx % patch_dim);
  size_t row = idx / patch_dim;
  int pj = feat & 1;
  int pi = (feat >> 1) & 1;
  int cc = feat >> 2;
  int j = static_cast<int>(row % gw);
  size_t rem = row / gw;
  int i = static_cast<int>(rem % gh);
  int f = static_cast<int>(rem / gh);
  const int h = gh * 2;
  const int w = gw * 2;
  size_t dst = (((static_cast<size_t>(cc) * t + f) * h) + (i * 2 + pi)) * w +
               (j * 2 + pj);
  cthw[dst] = rows[idx];
}

__global__ void unpack_denorm_audio_k(const float* rows, float* planar,
                                      const float* mean, const float* stdv,
                                      int audio_ch, int na, int c) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(audio_ch) * c * na;
  if (idx >= total) return;
  int t = static_cast<int>(idx % na);
  size_t rem = idx / na;
  int cc = static_cast<int>(rem % c);
  int ch = static_cast<int>(rem / c);
  size_t src = (static_cast<size_t>(ch) * na + t) * c + cc;
  planar[idx] = rows[src] * stdv[cc] + mean[cc];
}

// ---- Q-tiled Tensor Core FlashAttention kernels ----------------------------

__global__ void online_init_k(float* run_max, float* run_sum, int n_hm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_hm) {
    run_max[i] = -INFINITY;
    run_sum[i] = 0.0f;
  }
}

__global__ void online_softmax_tile_k(const float* __restrict__ scores,
                                      Bf16* __restrict__ probs,
                                      float* __restrict__ run_max,
                                      float* __restrict__ run_sum,
                                      float* __restrict__ alpha_out,
                                      int bk) {
  const int row = blockIdx.x;  // [0 .. heads * bq)
  const size_t off = static_cast<size_t>(row) * bk;

  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < bk; j += blockDim.x) {
    local_max = fmaxf(local_max, scores[off + j]);
  }
  const float tile_max = block_max(local_max);
  const float prev_max = run_max[row];
  const float new_max = fmaxf(prev_max, tile_max);
  const float alpha = (prev_max == -INFINITY) ? 0.0f : expf(prev_max - new_max);

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < bk; j += blockDim.x) {
    const float p = expf(scores[off + j] - new_max);
    probs[off + j] = __float2bfloat16(p);
    local_sum += p;
  }
  const float tile_sum = block_sum(local_sum);
  if (threadIdx.x == 0) {
    run_max[row] = new_max;
    run_sum[row] = run_sum[row] * alpha + tile_sum;
    alpha_out[row] = alpha;
  }
}

__global__ void online_acc_update_k(float* __restrict__ acc,
                                    const Bf16* __restrict__ tile_out,
                                    const float* __restrict__ alpha_in, int bq,
                                    int heads, int head_dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(bq) * heads * head_dim;
  if (idx >= total) return;
  int hd = static_cast<int>(idx / head_dim);
  int h = hd % heads;
  int qi = hd / heads;
  float a = alpha_in[h * bq + qi];
  acc[idx] = acc[idx] * a + __bfloat162float(tile_out[idx]);
}

__global__ void online_finalize_k(const float* __restrict__ acc,
                                  const float* __restrict__ run_sum,
                                  Bf16* __restrict__ out, int bq, int heads,
                                  int head_dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(bq) * heads * head_dim;
  if (idx >= total) return;
  int hd = static_cast<int>(idx / head_dim);
  int h = hd % heads;
  int qi = hd / heads;
  float inv = 1.0f / fmaxf(run_sum[h * bq + qi], 1e-30f);
  out[idx] = __float2bfloat16(acc[idx] * inv);
}

// ---- 3D Video VAE kernels --------------------------------------------------

__global__ void crop_cthw_to_rows_bf16_k(const float* cthw, Bf16* rows, int c,
                                         int nt_full, int lh_full, int lw_full,
                                         int t0, int y0, int x0, int nt, int lh,
                                         int lw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t npix = static_cast<size_t>(nt) * lh * lw;
  if (idx >= npix * c) return;
  int cc = static_cast<int>(idx % c);
  size_t tok = idx / c;
  int tx = static_cast<int>(tok % lw);
  size_t rem = tok / lw;
  int ty = static_cast<int>(rem % lh);
  int tt = static_cast<int>(rem / lh);
  size_t src =
      (((static_cast<size_t>(cc) * nt_full + (t0 + tt)) * lh_full) + (y0 + ty)) *
          lw_full +
      (x0 + tx);
  rows[idx] = __float2bfloat16(cthw[src]);
}

__global__ void video_rows_bf16_to_cthw_f32_k(const Bf16* rows, float* cthw,
                                              int nt, int lh, int lw, int pt,
                                              int ps) {
  const int out_t = nt * pt;
  const int out_h = lh * ps;
  const int out_w = lw * ps;
  const size_t thw = static_cast<size_t>(out_t) * out_h * out_w;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= 3 * thw) return;
  const int c = static_cast<int>(idx / thw);
  size_t rem = idx % thw;
  const int ox = static_cast<int>(rem % out_w);
  rem /= out_w;
  const int oy = static_cast<int>(rem % out_h);
  const int ot = static_cast<int>(rem / out_h);

  const int it = ot / pt, dt = ot % pt;
  const int iy = oy / ps, dy = oy % ps;
  const int ix = ox / ps, dx = ox % ps;
  const size_t token = (static_cast<size_t>(it) * lh + iy) * lw + ix;
  const int feat_dim = 3 * pt * ps * ps;
  const int feat = ((c * pt + dt) * ps + dy) * ps + dx;
  cthw[idx] = __bfloat162float(rows[token * feat_dim + feat]);
}

__global__ void layer_norm_f32_to_bf16_k(const float* x, const float* w,
                                         const float* bias, Bf16* out, int dim,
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
    out[off + i] = __float2bfloat16(v * w[i] + bias[i]);
  }
}

// ---- Audio VAE (FP32 BigVGAN) kernels --------------------------------------

__global__ void weight_norm_k(const float* g, const float* v, float* out,
                              int inner) {
  const int o = blockIdx.x;
  const size_t off = static_cast<size_t>(o) * inner;
  float sum = 0.0f;
  for (int k = threadIdx.x; k < inner; k += blockDim.x) {
    float val = v[off + k];
    sum += val * val;
  }
  float total = block_sum(sum);
  __shared__ float scale;
  if (threadIdx.x == 0) scale = g[o] * rsqrtf(fmaxf(total, 1e-24f));
  __syncthreads();
  for (int k = threadIdx.x; k < inner; k += blockDim.x) {
    out[off + k] = v[off + k] * scale;
  }
}

__global__ void im2col_1d_k(const float* __restrict__ x,
                            float* __restrict__ col, int c_in, int length,
                            int kernel, int stride, int pad, int dilation,
                            int l_out) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_in) * kernel * l_out;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_out);
  size_t ck = idx / l_out;
  int k = static_cast<int>(ck % kernel);
  int c = static_cast<int>(ck / kernel);
  int pos = o * stride - pad + k * dilation;
  col[idx] = (pos >= 0 && pos < length)
                 ? x[static_cast<size_t>(c) * length + pos]
                 : 0.0f;
}

__global__ void bias_add_cl_k(float* y, const float* bias, int c_out,
                              int l_out) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_out) * l_out;
  if (idx >= total) return;
  int c = static_cast<int>(idx / l_out);
  y[idx] += bias[c];
}

__global__ void col2im_1d_gather_k(const float* __restrict__ col,
                                   const float* __restrict__ bias,
                                   float* __restrict__ y, int c_out, int l_in,
                                   int l_out, int kernel, int stride, int pad) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_out) * l_out;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_out);
  int c = static_cast<int>(idx / l_out);
  int pos = o + pad;
  float acc = bias ? bias[c] : 0.0f;
  for (int k = pos % stride; k < kernel; k += stride) {
    int i = (pos - k) / stride;
    if (i >= 0 && i < l_in) {
      acc += col[(static_cast<size_t>(c) * kernel + k) * l_in + i];
    }
  }
  y[idx] = acc;
}

// Fused UpSample1d(ratio=2, k=12, replicate pad=5) + SnakeBeta activation!
__global__ void upsample2_snake_beta_k(const float* __restrict__ x,
                                       const float* __restrict__ up_filter,
                                       const float* __restrict__ alpha,
                                       const float* __restrict__ beta,
                                       float* __restrict__ mid, int batch,
                                       int channels, int length) {
  const int l_up = length * 2;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(batch) * channels * l_up;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_up);
  size_t bc = idx / l_up;
  int c = static_cast<int>(bc % channels);
  const float* x_row = x + bc * length;

  // pad = 5, pad_left = 15, stride = 2, kernel_size = 12
  const int pos = o + 15;
  float acc = 0.0f;
#pragma unroll
  for (int k = (pos & 1); k < 12; k += 2) {
    int i_pad = (pos - k) >> 1;
    int i_in = i_pad - 5;
    if (i_in < 0) i_in = 0;
    if (i_in >= length) i_in = length - 1;
    acc += up_filter[k] * x_row[i_in];
  }
  const float v = 2.0f * acc;
  const float a = expf(alpha[c]);
  const float inv_b = 1.0f / (expf(beta[c]) + 1e-9f);
  const float sv = sinf(a * v);
  mid[idx] = v + inv_b * sv * sv;
}

// DownSample1d(ratio=2, k=12, replicate pad_left=5, pad_right=6)
__global__ void downsample2_k(const float* __restrict__ mid,
                              const float* __restrict__ down_filter,
                              float* __restrict__ y, int batch, int channels,
                              int length) {
  const int l_up = length * 2;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(batch) * channels * length;
  if (idx >= total) return;
  int o = static_cast<int>(idx % length);
  size_t bc = idx / length;
  const float* m_row = mid + bc * l_up;

  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    int pos = o * 2 + k - 5;
    if (pos < 0) pos = 0;
    if (pos >= l_up) pos = l_up - 1;
    acc += down_filter[k] * m_row[pos];
  }
  y[idx] = acc;
}

__global__ void add_inplace_k(float* dst, const float* src, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void scale_inplace_k(float* dst, float factor, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] *= factor;
}

__global__ void clamp_inplace_k(float* dst, float lo, float hi, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = fminf(fmaxf(dst[i], lo), hi);
}

}  // namespace

bool has_fp8_vec128_support() {
#if UMM_H3_VIDEO_HAS_FP8_VEC128
  return true;
#else
  return false;
#endif
}

void quantize_fp8_vec128_bf16(const Bf16* src, Fp8* dst, float* scales_out,
                              int rows, int rows_pad, int cols,
                              cudaStream_t s) {
  const int num_groups = cols / 128;
  const int total_warps = rows_pad * num_groups;
  const int blocks = (total_warps + 3) / 4;
  quantize_fp8_vec128_bf16_k<<<blocks, 128, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(src),
      reinterpret_cast<__nv_fp8x2_e4m3*>(dst), scales_out, rows, rows_pad,
      num_groups);
}

void gemm_fp8_vec128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* scale_in, const float* scale_w, Bf16* out,
                     int m, int n, int k) {
#if UMM_H3_VIDEO_HAS_FP8_VEC128
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  const int32_t vec128_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                 &vec128_mode, sizeof(vec128_mode));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                 &vec128_mode, sizeof(vec128_mode));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                 &scale_w, sizeof(scale_w));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                 &scale_in, sizeof(scale_in));
  const int8_t fast_accum = 0;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                 &fast_accum, sizeof(fast_accum));

  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n);

  const float alpha = 1.0f, beta = 0.0f;
  const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
  const Fp8AlgoKey key{rt.device, m, n, k};
  Fp8AlgoEntry cached{};
  bool cache_hit = false;
  {
    std::lock_guard<std::mutex> lk(g_fp8_algo_mu);
    auto it = g_fp8_algo_cache.find(key);
    if (it != g_fp8_algo_cache.end()) {
      cached = it->second;
      cache_hit = true;
    }
  }
  if (!cache_hit) {
    // Query heuristic and optional autotune WITHOUT holding g_fp8_algo_mu so
    // concurrent TP=N rank threads never serialize or deadlock on host locks
    // while GPU P2P barriers are in flight. Skip stream-sync autotuning inside
    // TP collective bodies for the same deadlock-freedom guarantee.
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &rt.lt_workspace_bytes, sizeof(rt.lt_workspace_bytes));
    constexpr int kMaxHeur = 16;
    cublasLtMatmulHeuristicResult_t res[kMaxHeur]{};
    int returned = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, d.op, d.a, d.b, d.c, d.c, pref, kMaxHeur, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool can_bench =
        (!rt.in_tp_collective &&
         cudaStreamIsCapturing(rt.stream, &cap) == cudaSuccess &&
         cap == cudaStreamCaptureStatusNone && returned > 1);

    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
      if (can_bench) {
        float best_ms = 1e30f;
        cudaEvent_t ev_a = nullptr, ev_b = nullptr;
        H3_CUDA_CHECK(cudaEventCreate(&ev_a));
        H3_CUDA_CHECK(cudaEventCreate(&ev_b));
        for (int i = 0; i < returned; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
          // Warmup call (also validates algo works with current descriptors).
          cublasStatus_t wst = cublasLtMatmul(
              lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c,
              &res[i].algo, rt.lt_workspace, rt.lt_workspace_bytes,
              rt.stream);
          if (wst != CUBLAS_STATUS_SUCCESS) continue;
          H3_CUDA_CHECK(cudaStreamSynchronize(rt.stream));
          float min_ms = 1e30f;
          for (int it_b = 0; it_b < 5; ++it_b) {
            H3_CUDA_CHECK(cudaEventRecord(ev_a, rt.stream));
            cublasLtMatmul(lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c,
                           out, d.c, &res[i].algo, rt.lt_workspace,
                           rt.lt_workspace_bytes, rt.stream);
            H3_CUDA_CHECK(cudaEventRecord(ev_b, rt.stream));
            H3_CUDA_CHECK(cudaEventSynchronize(ev_b));
            float ms = 0.0f;
            H3_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_a, ev_b));
            if (ms < min_ms) min_ms = ms;
          }
          if (min_ms < best_ms) {
            best_ms = min_ms;
            cached.valid = true;
            cached.algo = res[i].algo;
          }
        }
        cudaEventDestroy(ev_a);
        cudaEventDestroy(ev_b);
      } else {
        for (int i = 0; i < returned; ++i) {
          if (res[i].state == CUBLAS_STATUS_SUCCESS) {
            cached.valid = true;
            cached.algo = res[i].algo;
            break;
          }
        }
      }
    }
    std::lock_guard<std::mutex> lk(g_fp8_algo_mu);
    g_fp8_algo_cache.emplace(key, cached);
  }
  if (cached.valid) algo_ptr = &cached.algo;

  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo_ptr,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_lt(st, "fp8_vec128 gemm", m, n, k);
#else
  // CUDA < 12.8 portability fallback: dequantize VEC128 FP8 -> BF16 GEMM.
  // Production CUDA 12.4 callers also keep BF16 weights on load when
  // !has_fp8_vec128_support() to avoid runtime dequantization overhead.
  h3::DeviceBuf in_bf16({m, k}, h3::DType::kBF16);
  h3::DeviceBuf w_bf16({n, k}, h3::DType::kBF16);
  const size_t n_in = static_cast<size_t>(m) * k;
  const size_t n_w = static_cast<size_t>(n) * k;
  dequant_fp8_vec128_to_bf16_k<<<static_cast<unsigned>((n_in + 255) / 256), 256,
                                 0, rt.stream>>>(
      reinterpret_cast<const __nv_fp8_e4m3*>(in), scale_in, in_bf16.bf16(), m,
      k);
  dequant_fp8_vec128_to_bf16_k<<<static_cast<unsigned>((n_w + 255) / 256), 256,
                                 0, rt.stream>>>(
      reinterpret_cast<const __nv_fp8_e4m3*>(w), scale_w, w_bf16.bf16(), n, k);
  h3::gemm_bf16(rt, in_bf16.bf16(), w_bf16.bf16(), nullptr, out, m, n, k);
#endif
}

void flash_attn_sm90_bf16(const Bf16* q, const Bf16* k, const Bf16* v,
                          Bf16* out, int rows, int heads, int head_dim,
                          cudaStream_t s, int batch) {
  const dim3 grid((rows + 63) / 64, heads, batch);
  if (head_dim == 64) {
    constexpr size_t kSmem64 = 4 * 64 * 64 * sizeof(Bf16);  // 32 KiB
    flash_attn_wgmma_video_k<64, false><<<grid, 128, kSmem64, s>>>(
        q, k, v, out, nullptr, nullptr, rows, rows, heads);
  } else if (head_dim == 128) {
    constexpr size_t kSmem128 = 4 * 64 * 128 * sizeof(Bf16);  // 64 KiB
    static std::atomic<uint64_t> cfg128_mask{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t bit = 1ull << (dev & 63);
    if ((cfg128_mask.load(std::memory_order_acquire) & bit) == 0) {
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(&flash_attn_wgmma_video_k<128, false>),
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmem128));
      cfg128_mask.fetch_or(bit, std::memory_order_release);
    }
    flash_attn_wgmma_video_k<128, false><<<grid, 128, kSmem128, s>>>(
        q, k, v, out, nullptr, nullptr, rows, rows, heads);
  } else {
    throw std::runtime_error("flash_attn_sm90_bf16 unsupported head_dim");
  }
}

void flash_attn_sm90_d128_fp8_vec128(const Bf16* q, const Bf16* k,
                                     const Bf16* v, Fp8* fp8_out,
                                     float* scales_out, int rows, int rows_pad,
                                     int heads, cudaStream_t s) {
  constexpr size_t kSmem128 = 4 * 64 * 128 * sizeof(Bf16);  // 64 KiB
  static std::atomic<uint64_t> cfg128_fp8_mask{0};
  int dev = 0;
  cudaGetDevice(&dev);
  const uint64_t bit = 1ull << (dev & 63);
  if ((cfg128_fp8_mask.load(std::memory_order_acquire) & bit) == 0) {
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(&flash_attn_wgmma_video_k<128, true>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmem128));
    cfg128_fp8_mask.fetch_or(bit, std::memory_order_release);
  }
  const dim3 grid((rows_pad + 63) / 64, heads, 1);
  flash_attn_wgmma_video_k<128, true><<<grid, 128, kSmem128, s>>>(
      q, k, v, nullptr, reinterpret_cast<__nv_fp8x2_e4m3*>(fp8_out), scales_out,
      rows, rows_pad, heads);
}

void set_hot_video_kernel_table(int device,
                                const HotVideoKernelTable* table) noexcept {
  if (device >= 0 && static_cast<size_t>(device) < kMaxHotDevices) {
    g_hot_video_tables[static_cast<size_t>(device)].store(
        table, std::memory_order_release);
  }
  bool any = false;
  for (size_t i = 0; i < kMaxHotDevices; ++i) {
    if (g_hot_video_tables[i].load(std::memory_order_acquire) != nullptr) {
      any = true;
      break;
    }
  }
  g_any_hot_video_active.store(any, std::memory_order_release);
}

bool hot_video_kernel_table_active(int device) noexcept {
  if (device < 0 || static_cast<size_t>(device) >= kMaxHotDevices) return false;
  return g_hot_video_tables[static_cast<size_t>(device)].load(
             std::memory_order_acquire) != nullptr;
}

void adaln_gemv_fp8_w8a16_multi_t_bias(const Fp8* w_fp8,
                                       const float* row_scales,
                                       const Bf16* bias, const Bf16* x,
                                       Bf16* out, int num_t, int n_out, int k,
                                       int sm_count, cudaStream_t s) {
  (void)k;
  const int num_ctas = std::max(1, sm_count * 4);
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  for (int t = 0; t < num_t; t += 2) {
    const Bf16* xt = x + static_cast<size_t>(t) * 2688;
    Bf16* ot = out + static_cast<size_t>(t) * n_out;
    if (t + 1 < num_t) {
      if (ht != nullptr && ht->adaln_gemv_fp8_w8a16_t2 != nullptr) {
        const Fp8* a_w = w_fp8;
        const float* a_sc = row_scales;
        const Bf16* a_b = bias;
        const Bf16* a_x = xt;
        Bf16* a_o = ot;
        int a_nout = n_out;
        void* params[] = {&a_w, &a_sc, &a_b, &a_x, &a_o, &a_nout};
        std::string err;
        if (!HotCubinModule::launch(ht->adaln_gemv_fp8_w8a16_t2,
                                    static_cast<uint32_t>(num_ctas), 1, 1, 256,
                                    1, 1, 0, static_cast<void*>(s), params,
                                    &err)) {
          throw std::runtime_error(
              "hot h3v_hot_adaln_gemv_fp8_w8a16 launch failed: " + err);
        }
      } else {
        adaln_gemv_fp8_w8a16_2688_mt_k<2><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, ot, n_out);
      }
    } else {
      if (ht != nullptr && ht->adaln_gemv_fp8_w8a16_t1 != nullptr) {
        const Fp8* a_w = w_fp8;
        const float* a_sc = row_scales;
        const Bf16* a_b = bias;
        const Bf16* a_x = xt;
        Bf16* a_o = ot;
        int a_nout = n_out;
        void* params[] = {&a_w, &a_sc, &a_b, &a_x, &a_o, &a_nout};
        std::string err;
        if (!HotCubinModule::launch(ht->adaln_gemv_fp8_w8a16_t1,
                                    static_cast<uint32_t>(num_ctas), 1, 1, 256,
                                    1, 1, 0, static_cast<void*>(s), params,
                                    &err)) {
          throw std::runtime_error(
              "hot h3v_hot_adaln_gemv_fp8_w8a16_t1 launch failed: " + err);
        }
      } else {
        adaln_gemv_fp8_w8a16_2688_mt_k<1><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, ot, n_out);
      }
    }
  }
}

void gated_residual_next_rms_norm_adaln_fp8_vec128(
    Bf16* x, const Bf16* branch, const Bf16* prev_table, int gate_chunk,
    const Bf16* next_w, const Bf16* next_table, int shift_chunk,
    int scale_chunk, const int* indices, Fp8* dst, float* scales_out, int rows,
    int rows_pad, int dim, float eps, cudaStream_t s) {
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  if (ht != nullptr &&
      ht->gated_res_rms_norm_adaln_quant_fp8_vec128 != nullptr) {
    uint2* a_x = reinterpret_cast<uint2*>(x);
    const uint2* a_br = reinterpret_cast<const uint2*>(branch);
    const uint2* a_pt = reinterpret_cast<const uint2*>(prev_table);
    int a_gc = gate_chunk;
    const uint2* a_nw = reinterpret_cast<const uint2*>(next_w);
    const uint2* a_nt = reinterpret_cast<const uint2*>(next_table);
    int a_shc = shift_chunk;
    int a_scc = scale_chunk;
    const int* a_idx = indices;
    uint32_t* a_dst = reinterpret_cast<uint32_t*>(dst);
    float* a_sc = scales_out;
    int a_rows = rows;
    int a_rpad = rows_pad;
    int a_dim = dim;
    float a_eps = eps;
    void* params[] = {&a_x,   &a_br,  &a_pt,  &a_gc,   &a_nw,
                      &a_nt,  &a_shc, &a_scc, &a_idx,  &a_dst,
                      &a_sc,  &a_rows, &a_rpad, &a_dim, &a_eps};
    std::string err;
    if (!HotCubinModule::launch(ht->gated_res_rms_norm_adaln_quant_fp8_vec128,
                                static_cast<uint32_t>(rows_pad), 1, 1, 256, 1,
                                1, 0, static_cast<void*>(s), params, &err)) {
      throw std::runtime_error(
          "hot h3v_hot_gated_res_rms_norm_adaln_quant_fp8_vec128 launch "
          "failed: " +
          err);
    }
    return;
  }
  gated_residual_next_rms_norm_adaln_fp8_k<<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(branch),
      reinterpret_cast<const uint2*>(prev_table), gate_chunk,
      reinterpret_cast<const uint2*>(next_w),
      reinterpret_cast<const uint2*>(next_table), shift_chunk, scale_chunk,
      indices, reinterpret_cast<uint32_t*>(dst), scales_out, rows, rows_pad,
      dim, eps);
}

void p2p_signal_and_wait(int* local_flag, int* peer_flag, cudaStream_t s) {
  p2p_signal_and_wait_k<<<1, 1, 0, s>>>(local_flag, peer_flag);
}

void adaln_gemv_fp8_w8a16_tp2_dual_write(const Fp8* w_fp8,
                                         const float* row_scales,
                                         const Bf16* bias, const Bf16* x,
                                         Bf16* local_out, Bf16* peer_out,
                                         int num_t, int local_n_out,
                                         int row_offset, int full_n_out,
                                         int sm_count, cudaStream_t s) {
  const int num_ctas = std::max(1, sm_count * 4);
  for (int t = 0; t < num_t; t += 2) {
    const Bf16* xt = x + static_cast<size_t>(t) * 2688;
    Bf16* lot = local_out + static_cast<size_t>(t) * full_n_out;
    Bf16* pot = peer_out + static_cast<size_t>(t) * full_n_out;
    if (t + 1 < num_t) {
      adaln_gemv_fp8_w8a16_2688_tp2_k<2><<<num_ctas, 256, 0, s>>>(
          w_fp8, row_scales, bias, xt, lot, pot, local_n_out, row_offset,
          full_n_out);
    } else {
      adaln_gemv_fp8_w8a16_2688_tp2_k<1><<<num_ctas, 256, 0, s>>>(
          w_fp8, row_scales, bias, xt, lot, pot, local_n_out, row_offset,
          full_n_out);
    }
  }
}

void gated_residual_p2p_next_rms_norm_adaln_fp8_vec128(
    Bf16* x, const Bf16* local_branch, const Bf16* peer_branch,
    const Bf16* prev_table, int gate_chunk, const Bf16* next_w,
    const Bf16* next_table, int shift_chunk, int scale_chunk,
    const int* indices, Fp8* dst, float* scales_out, int rows, int rows_pad,
    int dim, float eps, cudaStream_t s) {
  gated_residual_p2p_next_rms_norm_adaln_fp8_k<<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(local_branch),
      reinterpret_cast<const uint2*>(peer_branch),
      reinterpret_cast<const uint2*>(prev_table), gate_chunk,
      reinterpret_cast<const uint2*>(next_w),
      reinterpret_cast<const uint2*>(next_table), shift_chunk, scale_chunk,
      indices, reinterpret_cast<uint32_t*>(dst), scales_out, rows, rows_pad,
      dim, eps);
}

void gated_residual_p2p_chunk_bf16(Bf16* residual, const Bf16* local_branch,
                                   const Bf16* peer_branch, const Bf16* table,
                                   const int* indices, int rows, int dim,
                                   int gate_chunk, cudaStream_t s) {
  const int dim8 = dim >> 3;
  const dim3 grid((dim8 + 255) / 256, rows);
  gated_residual_p2p_chunk_vec8_k<<<grid, 256, 0, s>>>(
      reinterpret_cast<uint4*>(residual),
      reinterpret_cast<const uint4*>(local_branch),
      reinterpret_cast<const uint4*>(peer_branch),
      reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_chunk);
}

void split_qkv_norm_rope_vec_bf16(const Bf16* qkv, Bf16* q, Bf16* k, Bf16* v,
                                  const Bf16* norm_q, const Bf16* norm_k,
                                  const float* cos, const float* sin, int rows,
                                  int heads, int rotary_dim, float eps,
                                  cudaStream_t s) {
  (void)rotary_dim;
  const int total_warps = 3 * rows * heads;
  const int blocks = (total_warps + 3) / 4;
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  if (ht != nullptr && ht->split_qkv_norm_rope_vec_bf16 != nullptr) {
    const uint2* a_qkv = reinterpret_cast<const uint2*>(qkv);
    uint2* a_q = reinterpret_cast<uint2*>(q);
    uint2* a_k = reinterpret_cast<uint2*>(k);
    uint2* a_v = reinterpret_cast<uint2*>(v);
    const uint2* a_nq = reinterpret_cast<const uint2*>(norm_q);
    const uint2* a_nk = reinterpret_cast<const uint2*>(norm_k);
    const float4* a_cos = reinterpret_cast<const float4*>(cos);
    const float4* a_sin = reinterpret_cast<const float4*>(sin);
    int a_rows = rows;
    int a_heads = heads;
    float a_eps = eps;
    void* params[] = {&a_qkv, &a_q,   &a_k,    &a_v,     &a_nq, &a_nk,
                      &a_cos, &a_sin, &a_rows, &a_heads, &a_eps};
    std::string err;
    if (!HotCubinModule::launch(ht->split_qkv_norm_rope_vec_bf16,
                                static_cast<uint32_t>(blocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(s), params, &err)) {
      throw std::runtime_error(
          "hot h3v_hot_split_qkv_norm_rope_vec_bf16 launch failed: " + err);
    }
    return;
  }
  split_qkv_norm_rope_vec_k<<<blocks, 128, 0, s>>>(
      reinterpret_cast<const uint2*>(qkv), reinterpret_cast<uint2*>(q),
      reinterpret_cast<uint2*>(k), reinterpret_cast<uint2*>(v),
      reinterpret_cast<const uint2*>(norm_q),
      reinterpret_cast<const uint2*>(norm_k),
      reinterpret_cast<const float4*>(cos),
      reinterpret_cast<const float4*>(sin), rows, heads, eps);
}

void rms_norm_adaln_quant_fp8_vec128(const Bf16* x, const Bf16* w,
                                     const Bf16* table, const int* indices,
                                     Fp8* dst, float* scales_out, int rows,
                                     int rows_pad, int dim, int shift_chunk,
                                     int scale_chunk, float eps,
                                     cudaStream_t s) {
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  if (ht != nullptr && ht->rms_norm_adaln_quant_fp8_vec128 != nullptr) {
    const __nv_bfloat162* a_x = reinterpret_cast<const __nv_bfloat162*>(x);
    const __nv_bfloat162* a_w = reinterpret_cast<const __nv_bfloat162*>(w);
    const __nv_bfloat162* a_tbl =
        reinterpret_cast<const __nv_bfloat162*>(table);
    const int* a_idx = indices;
    __nv_fp8x2_e4m3* a_dst = reinterpret_cast<__nv_fp8x2_e4m3*>(dst);
    float* a_sc = scales_out;
    int a_rows = rows;
    int a_rpad = rows_pad;
    int a_dim2 = dim / 2;
    int a_shc = shift_chunk;
    int a_scc = scale_chunk;
    float a_eps = eps;
    void* params[] = {&a_x,    &a_w,    &a_tbl,  &a_idx, &a_dst, &a_sc,
                      &a_rows, &a_rpad, &a_dim2, &a_shc, &a_scc, &a_eps};
    std::string err;
    if (!HotCubinModule::launch(ht->rms_norm_adaln_quant_fp8_vec128,
                                static_cast<uint32_t>(rows_pad), 1, 1, 256, 1,
                                1, 0, static_cast<void*>(s), params, &err)) {
      throw std::runtime_error(
          "hot h3v_hot_rms_norm_adaln_quant_fp8_vec128 launch failed: " + err);
    }
    return;
  }
  rms_norm_adaln_quant_fp8_vec128_k<<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(x),
      reinterpret_cast<const __nv_bfloat162*>(w),
      reinterpret_cast<const __nv_bfloat162*>(table), indices,
      reinterpret_cast<__nv_fp8x2_e4m3*>(dst), scales_out, rows, rows_pad,
      dim / 2, shift_chunk, scale_chunk, eps);
}

void swiglu_quant_fp8_vec128_bf16(const Bf16* fused, Fp8* dst,
                                  float* scales_out, int rows, int rows_pad,
                                  int ffn_dim, cudaStream_t s) {
  const int num_groups = ffn_dim / 128;
  const int total_warps = rows_pad * num_groups;
  const int blocks = (total_warps + 3) / 4;
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  if (ht != nullptr && ht->swiglu_quant_fp8_vec128_bf16 != nullptr) {
    const uint2* a_fused = reinterpret_cast<const uint2*>(fused);
    uint32_t* a_dst = reinterpret_cast<uint32_t*>(dst);
    float* a_sc = scales_out;
    int a_rows = rows;
    int a_rpad = rows_pad;
    int a_dim4 = ffn_dim / 4;
    void* params[] = {&a_fused, &a_dst, &a_sc, &a_rows, &a_rpad, &a_dim4};
    std::string err;
    if (!HotCubinModule::launch(ht->swiglu_quant_fp8_vec128_bf16,
                                static_cast<uint32_t>(blocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(s), params, &err)) {
      throw std::runtime_error(
          "hot h3v_hot_swiglu_quant_fp8_vec128_bf16 launch failed: " + err);
    }
    return;
  }
  swiglu_quant_fp8_vec128_k<false><<<blocks, 128, 0, s>>>(
      reinterpret_cast<const uint2*>(fused), nullptr,
      reinterpret_cast<uint32_t*>(dst), scales_out, rows, rows_pad,
      ffn_dim / 4);
}

void rms_norm_f32_to_fp8_vec128(const float* x, const float* w, Fp8* dst,
                                float* scales_out, int rows, int rows_pad,
                                int dim, float eps, cudaStream_t s) {
  rms_norm_f32_to_fp8_vec128_k<<<rows_pad, 256, 0, s>>>(
      reinterpret_cast<const float2*>(x), reinterpret_cast<const float2*>(w),
      reinterpret_cast<__nv_fp8x2_e4m3*>(dst), scales_out, rows, rows_pad,
      dim / 2, eps);
}

void vae_bias_scale_res_rms_norm_to_fp8_vec128(
    float* residual, const Bf16* branch, const Bf16* bias, const float* scale,
    const float* norm_w, Fp8* dst, float* scales_out, int rows, int rows_pad,
    int dim, float eps, cudaStream_t s) {
  if (dim == 2048) {
    const HotVideoKernelTable* ht = active_hot_table_for_current_device();
    if (ht != nullptr &&
        ht->vae_bias_scale_res_rms_norm_to_fp8_vec128 != nullptr) {
      float4* a_res = reinterpret_cast<float4*>(residual);
      const uint2* a_br = reinterpret_cast<const uint2*>(branch);
      const uint2* a_bi = reinterpret_cast<const uint2*>(bias);
      const float4* a_sc = reinterpret_cast<const float4*>(scale);
      const float4* a_nw = reinterpret_cast<const float4*>(norm_w);
      uint32_t* a_dst = reinterpret_cast<uint32_t*>(dst);
      float* a_so = scales_out;
      int a_rows = rows;
      int a_rpad = rows_pad;
      float a_eps = eps;
      void* params[] = {&a_res, &a_br, &a_bi,   &a_sc,   &a_nw,
                        &a_dst, &a_so, &a_rows, &a_rpad, &a_eps};
      std::string err;
      if (!HotCubinModule::launch(
              ht->vae_bias_scale_res_rms_norm_to_fp8_vec128,
              static_cast<uint32_t>(rows_pad), 1, 1, 256, 1, 1, 0,
              static_cast<void*>(s), params, &err)) {
        throw std::runtime_error(
            "hot h3v_hot_vae_bias_scale_res_rms_norm_to_fp8_vec128 launch "
            "failed: " +
            err);
      }
      return;
    }
    vae_bias_scale_res_rms_norm_2048_k<true><<<rows_pad, 256, 0, s>>>(
        reinterpret_cast<float4*>(residual),
        reinterpret_cast<const uint2*>(branch),
        reinterpret_cast<const uint2*>(bias),
        reinterpret_cast<const float4*>(scale),
        reinterpret_cast<const float4*>(norm_w),
        reinterpret_cast<uint32_t*>(dst), scales_out, nullptr, rows, rows_pad,
        eps);
    return;
  }
  bias_scale_residual_f32_bf16(residual, branch, bias, scale, rows, dim, s);
  rms_norm_f32_to_fp8_vec128(residual, norm_w, dst, scales_out, rows, rows_pad,
                             dim, eps, s);
}

void vae_bias_scale_res_rms_norm_f32_to_bf16(
    float* residual, const Bf16* branch, const Bf16* bias, const float* scale,
    const float* norm_w, Bf16* out, int rows, int dim, float eps,
    cudaStream_t s) {
  if (dim == 2048) {
    vae_bias_scale_res_rms_norm_2048_k<false><<<rows, 256, 0, s>>>(
        reinterpret_cast<float4*>(residual),
        reinterpret_cast<const uint2*>(branch),
        reinterpret_cast<const uint2*>(bias),
        reinterpret_cast<const float4*>(scale),
        reinterpret_cast<const float4*>(norm_w), nullptr, nullptr,
        reinterpret_cast<uint2*>(out), rows, rows, eps);
    return;
  }
  bias_scale_residual_f32_bf16(residual, branch, bias, scale, rows, dim, s);
  layer_norm_f32_to_bf16(residual, norm_w, nullptr, out, rows, dim, eps, s);
}

void split_qkv_bias_norm_rope_vae_bf16(const Bf16* qkv, const Bf16* qkv_b,
                                       Bf16* q, Bf16* k, Bf16* v,
                                       const float* cos, const float* sin,
                                       int rows, int heads, int rotary_dim,
                                       float eps, cudaStream_t s, int batch) {
  (void)rotary_dim;
  const int total_rows = batch * rows;
  const int total_warps = 3 * total_rows * heads;
  const int blocks = (total_warps + 3) / 4;
  split_qkv_bias_norm_rope_vae_bf16_k<<<blocks, 128, 0, s>>>(
      reinterpret_cast<const uint32_t*>(qkv),
      reinterpret_cast<const uint32_t*>(qkv_b),
      reinterpret_cast<uint32_t*>(q), reinterpret_cast<uint32_t*>(k),
      reinterpret_cast<uint32_t*>(v), reinterpret_cast<const float2*>(cos),
      reinterpret_cast<const float2*>(sin), total_rows, rows, heads, eps);
}

void crop_batched_cthw_to_rows_bf16(const float* cthw, Bf16* rows,
                                    const int* tile_y0, const int* tile_x0,
                                    int num_tiles, int c, int nt_full,
                                    int lh_full, int lw_full, int t0, int nt,
                                    int lh_t, int lw_t, cudaStream_t s) {
  const size_t total =
      static_cast<size_t>(num_tiles) * nt * lh_t * lw_t * c;
  crop_batched_cthw_to_rows_bf16_k<<<static_cast<unsigned>((total + 255) / 256),
                                     256, 0, s>>>(
      cthw, rows, tile_y0, tile_x0, num_tiles, c, nt_full, lh_full, lw_full, t0,
      nt, lh_t, lw_t);
}

void assemble_video_vae_hidden_f32(const Bf16* proj_bf16,
                                   const float* reg_tokens, float* hidden_f32,
                                   int num_tiles, int npix, int num_reg,
                                   int seq, int dim, cudaStream_t s) {
  const size_t total = static_cast<size_t>(num_tiles) * seq * dim;
  assemble_video_vae_hidden_f32_k<<<static_cast<unsigned>((total + 255) / 256),
                                    256, 0, s>>>(
      proj_bf16, reg_tokens, hidden_f32, num_tiles, npix, num_reg, seq, dim);
}

void layer_norm_f32_to_bf16_tiles(const float* hidden_f32, const float* w,
                                  const float* bias, Bf16* out, int num_tiles,
                                  int npix, int seq, int dim, float eps,
                                  cudaStream_t s) {
  (void)dim;
  layer_norm_f32_to_bf16_tiles_2048_k<<<num_tiles * npix, 256, 0, s>>>(
      reinterpret_cast<const float4*>(hidden_f32),
      reinterpret_cast<const float4*>(w),
      reinterpret_cast<const float4*>(bias), reinterpret_cast<uint2*>(out),
      npix, seq, eps);
}

void video_vae_stitch_3d_tiles_gpu(
    const Bf16* out_bf16, float* video_f32, const int* y_dst_d,
    const int* x_dst_d, const int* keep_h_d, const int* keep_w_d,
    const int* ov_y_d, const int* ov_x_d, int ny, int nx, int nt, int lh_t,
    int lw_t, int H, int W, int pt, int ps, cudaStream_t s) {
  const int th = lh_t * ps;
  const int tw = lw_t * ps;
  const int out_t = nt * pt;
  const dim3 block(16, 16);
  const dim3 grid((tw + 15) / 16, (th + 15) / 16, ny * nx * out_t);
  video_vae_stitch_3d_tiles_gpu_k<<<grid, block, 0, s>>>(
      out_bf16, video_f32, y_dst_d, x_dst_d, keep_h_d, keep_w_d, ov_y_d, ov_x_d,
      ny, nx, nt, lh_t, lw_t, H, W, pt, ps);
}

void bias_scale_residual_f32_bf16(float* residual, const Bf16* branch,
                                  const Bf16* bias, const float* scale,
                                  int rows, int dim, cudaStream_t s) {
  const int dim2 = dim / 2;
  const size_t total = static_cast<size_t>(rows) * dim2;
  bias_scale_res_f32_bf16_vec2_k<<<static_cast<unsigned>((total + 255) / 256),
                                   256, 0, s>>>(
      reinterpret_cast<float2*>(residual),
      reinterpret_cast<const __nv_bfloat162*>(branch),
      reinterpret_cast<const __nv_bfloat162*>(bias),
      reinterpret_cast<const float2*>(scale), rows, dim2);
}

void bias_swiglu_fused_bf16(Bf16* out, const Bf16* fused, const Bf16* bias,
                            int rows, int ffn_dim, cudaStream_t s) {
  const int ffn_dim2 = ffn_dim / 2;
  const size_t total = static_cast<size_t>(rows) * ffn_dim2;
  bias_swiglu_fused_vec2_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                             s>>>(
      reinterpret_cast<__nv_bfloat162*>(out),
      reinterpret_cast<const __nv_bfloat162*>(fused),
      reinterpret_cast<const __nv_bfloat162*>(bias), rows, ffn_dim2);
}

void bias_swiglu_quant_fp8_vec128_bf16(const Bf16* fused, const Bf16* bias,
                                       Fp8* dst, float* scales_out, int rows,
                                       int rows_pad, int ffn_dim,
                                       cudaStream_t s) {
  const int num_groups = ffn_dim / 128;
  const int total_warps = rows_pad * num_groups;
  const int blocks = (total_warps + 3) / 4;
  const HotVideoKernelTable* ht = active_hot_table_for_current_device();
  if (ht != nullptr && ht->bias_swiglu_quant_fp8_vec128_bf16 != nullptr) {
    const uint2* a_fused = reinterpret_cast<const uint2*>(fused);
    const uint2* a_bias = reinterpret_cast<const uint2*>(bias);
    uint32_t* a_dst = reinterpret_cast<uint32_t*>(dst);
    float* a_sc = scales_out;
    int a_rows = rows;
    int a_rpad = rows_pad;
    int a_dim4 = ffn_dim / 4;
    void* params[] = {&a_fused, &a_bias, &a_dst, &a_sc,
                      &a_rows,  &a_rpad, &a_dim4};
    std::string err;
    if (!HotCubinModule::launch(ht->bias_swiglu_quant_fp8_vec128_bf16,
                                static_cast<uint32_t>(blocks), 1, 1, 128, 1, 1,
                                0, static_cast<void*>(s), params, &err)) {
      throw std::runtime_error(
          "hot h3v_hot_bias_swiglu_quant_fp8_vec128_bf16 launch failed: " +
          err);
    }
    return;
  }
  swiglu_quant_fp8_vec128_k<true><<<blocks, 128, 0, s>>>(
      reinterpret_cast<const uint2*>(fused),
      reinterpret_cast<const uint2*>(bias), reinterpret_cast<uint32_t*>(dst),
      scales_out, rows, rows_pad, ffn_dim / 4);
}

void l1_diff_and_norm_f32(const float* a, const float* b, float* out_sums,
                          size_t n, cudaStream_t s) {
  H3_CUDA_CHECK(cudaMemsetAsync(out_sums, 0, 2 * sizeof(float), s));
  const unsigned blocks =
      static_cast<unsigned>(std::min<size_t>(256, (n + 255) / 256));
  l1_diff_and_norm_k<<<blocks, 256, 0, s>>>(a, b, out_sums, n);
}

void scatter3_bf16(Bf16* packed, const Bf16* text, const Bf16* audio,
                   const Bf16* video, int nt, int na, int nv, int dim,
                   cudaStream_t s) {
  size_t total = static_cast<size_t>(nt + na + nv) * dim;
  scatter3_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
      packed, text, audio, video, nt, na, nv, dim);
}

void norm_out_modulate_indexed_bf16(Bf16* out, const Bf16* normed,
                                    const Bf16* table, const int* ts_indices,
                                    int rows, int dim, cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  norm_out_mod_indexed_k<<<grid, 256, 0, s>>>(out, normed, table, ts_indices,
                                              dim);
}

void euler_blend_step_f32(float* x, const float* v, float timestep,
                          float sigma, float sigma_next, size_t n,
                          cudaStream_t s) {
  const float sigma_from_t = 1.0f - timestep;
  const float ratio = sigma_next / sigma;
  const float one_minus_ratio = 1.0f - ratio;
  euler_blend_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      x, v, sigma_from_t, ratio, one_minus_ratio, n);
}

void patchify_video_3d_f32(const float* cthw, float* rows, int c, int t,
                           int lh, int lw, cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  size_t total = static_cast<size_t>(t) * gh * gw * c * 4;
  patchify_video_3d_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                        s>>>(cthw, rows, c, t, gh, gw);
}

void unpatchify_video_3d_f32(const float* rows, float* cthw, int c, int t,
                             int lh, int lw, cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  size_t total = static_cast<size_t>(t) * gh * gw * c * 4;
  unpatchify_video_3d_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                          s>>>(rows, cthw, c, t, gh, gw);
}

void unpack_denorm_audio_rows_f32(const float* rows, float* planar,
                                  const float* mean, const float* stdv,
                                  int audio_ch, int na, int c, cudaStream_t s) {
  size_t total = static_cast<size_t>(audio_ch) * c * na;
  unpack_denorm_audio_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                          s>>>(rows, planar, mean, stdv, audio_ch, na, c);
}

void mha_attn_tiled_bf16(H3Runtime& rt, const Bf16* q, const Bf16* k,
                         const Bf16* v, Bf16* out, float* scores_f32,
                         Bf16* probs_bf16, float* acc_f32, Bf16* tile_out_bf16,
                         float* run_max_f32, float* run_sum_f32,
                         float* alpha_f32, int rows, int heads, int head_dim,
                         int bq_cap, int bk_cap) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  cudaStream_t s = rt.stream;
  const int ld_qkv = heads * head_dim;
  const int64_t stride_qkv = head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const float zero = 0.0f, one = 1.0f;

  for (int q0 = 0; q0 < rows; q0 += bq_cap) {
    const int bq = std::min(bq_cap, rows - q0);
    const Bf16* q_tile = q + static_cast<size_t>(q0) * ld_qkv;
    Bf16* o_tile = out + static_cast<size_t>(q0) * ld_qkv;

    const int n_hm = heads * bq;
    online_init_k<<<(n_hm + 255) / 256, 256, 0, s>>>(run_max_f32, run_sum_f32,
                                                     n_hm);
    H3_CUDA_CHECK(cudaMemsetAsync(
        acc_f32, 0, static_cast<size_t>(bq) * ld_qkv * sizeof(float), s));

    for (int k0 = 0; k0 < rows; k0 += bk_cap) {
      const int bk = std::min(bk_cap, rows - k0);
      const Bf16* k_tile = k + static_cast<size_t>(k0) * ld_qkv;
      const Bf16* v_tile = v + static_cast<size_t>(k0) * ld_qkv;
      const int64_t stride_qk = static_cast<int64_t>(bq) * bk;

      // 1. scores[h, bq, bk] = scale * Q_h[bq, D] @ K_h[bk, D]^T
      // Col-major: scores_cm[bk, bq] = scale * K_cm[D, bk]^T @ Q_cm[D, bq]
      {
        LtDescs d;
        cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                       sizeof(opT));
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN));
        cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, bk, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, head_dim, bq, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, bk, bq, bk);
        cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(
            d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qk,
            sizeof(stride_qk));
        cublasStatus_t st = cublasLtMatmul(
            lt, d.op, &scale, k_tile, d.a, q_tile, d.b, &zero, scores_f32, d.c,
            scores_f32, d.c, nullptr, rt.lt_workspace, rt.lt_workspace_bytes, s);
        d.destroy();
        check_lt(st, "tiled_mha qk", bq, bk, head_dim);
      }

      // 2. Exact FP32 online softmax over bk
      online_softmax_tile_k<<<n_hm, 256, 0, s>>>(
          scores_f32, probs_bf16, run_max_f32, run_sum_f32, alpha_f32, bk);

      // 3. tile_out[bq, h, D] = probs[h, bq, bk] @ V_h[bk, D]
      // Col-major: tile_out_cm[D, bq] = V_cm[D, bk] @ probs_cm[bk, bq]
      {
        LtDescs d;
        cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opN,
                                       sizeof(opN));
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN));
        cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, bk, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, bk, bq, bk);
        cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, head_dim, bq, ld_qkv);
        cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(
            d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qk,
            sizeof(stride_qk));
        cublasLtMatrixLayoutSetAttribute(
            d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasStatus_t st = cublasLtMatmul(
            lt, d.op, &one, v_tile, d.a, probs_bf16, d.b, &zero, tile_out_bf16,
            d.c, tile_out_bf16, d.c, nullptr, rt.lt_workspace,
            rt.lt_workspace_bytes, s);
        d.destroy();
        check_lt(st, "tiled_mha pv", bq, head_dim, bk);
      }

      // 4. Rescale and accumulate into acc_f32
      size_t total_out = static_cast<size_t>(bq) * ld_qkv;
      online_acc_update_k<<<static_cast<unsigned>((total_out + 255) / 256), 256,
                            0, s>>>(acc_f32, tile_out_bf16, alpha_f32, bq,
                                    heads, head_dim);
    }

    size_t total_out = static_cast<size_t>(bq) * ld_qkv;
    online_finalize_k<<<static_cast<unsigned>((total_out + 255) / 256), 256, 0,
                        s>>>(acc_f32, run_sum_f32, o_tile, bq, heads, head_dim);
  }
}

void crop_cthw_to_rows_bf16(const float* cthw, Bf16* rows, int c, int nt_full,
                            int lh_full, int lw_full, int t0, int y0, int x0,
                            int nt, int lh, int lw, cudaStream_t s) {
  size_t total = static_cast<size_t>(nt) * lh * lw * c;
  crop_cthw_to_rows_bf16_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                             s>>>(cthw, rows, c, nt_full, lh_full, lw_full, t0,
                                  y0, x0, nt, lh, lw);
}

void video_rows_bf16_to_cthw_f32(const Bf16* rows, float* cthw, int nt, int lh,
                                 int lw, int pt, int ps, cudaStream_t s) {
  size_t total = static_cast<size_t>(3) * (nt * pt) * (lh * ps) * (lw * ps);
  video_rows_bf16_to_cthw_f32_k<<<static_cast<unsigned>((total + 255) / 256),
                                  256, 0, s>>>(rows, cthw, nt, lh, lw, pt, ps);
}

void layer_norm_f32_to_bf16(const float* x, const float* w, const float* bias,
                            Bf16* out, int rows, int dim, float eps,
                            cudaStream_t s) {
  layer_norm_f32_to_bf16_k<<<rows, 256, 0, s>>>(x, w, bias, out, dim, eps);
}

void weight_norm_materialize_f32(const float* g, const float* v, float* out,
                                 int outer, int inner, cudaStream_t s) {
  weight_norm_k<<<outer, 256, 0, s>>>(g, v, out, inner);
}

void gemm_f32_rm(H3Runtime& rt, const float* a, const float* b, float* c,
                 int m, int n, int k, bool trans_a, bool trans_b) {
  // Row-major C[m,n] = op(A)[m,k] * op(B)[k,n]
  // Equivalent col-major: C_cm[n,m] = op(B)_cm[n,k] * op(A)_cm[k,m]
  // where:
  //   row-major X[r,c] == col-major X_cm[c,r]
  //   so op(B)_cm is B_cm (N) if !trans_b else B_cm^T (T)
  //      op(A)_cm is A_cm (N) if !trans_a else A_cm^T (T)
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opA_lt = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB_lt = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opA_lt,
                                 sizeof(opA_lt));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opB_lt,
                                 sizeof(opB_lt));
  // B is [k, n] rm (= [n, k] cm) if !trans_b, else [n, k] rm (= [k, n] cm)
  const int b_rows_cm = trans_b ? k : n;
  const int b_cols_cm = trans_b ? n : k;
  // A is [m, k] rm (= [k, m] cm) if !trans_a, else [k, m] rm (= [m, k] cm)
  const int a_rows_cm = trans_a ? m : k;
  const int a_cols_cm = trans_a ? k : m;

  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_32F, b_rows_cm, b_cols_cm, b_rows_cm);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_32F, a_rows_cm, a_cols_cm, a_rows_cm);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, n, m, n);

  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, b, d.a, a, d.b, &beta, c, d.c, c, d.c, nullptr,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_lt(st, "gemm_f32_rm", m, n, k);
}

void conv1d_f32(H3Runtime& rt, const float* x, const float* w,
                const float* bias, float* y, float* col_buf, int batch,
                int c_in, int c_out, int length, int kernel, int stride,
                int pad, int dilation) {
  const int l_out = (length + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1;
  cudaStream_t s = rt.stream;
  const size_t x_stride = static_cast<size_t>(c_in) * length;
  const size_t y_stride = static_cast<size_t>(c_out) * l_out;
  const int ck = c_in * kernel;

  for (int b = 0; b < batch; ++b) {
    const float* xb = x + b * x_stride;
    float* yb = y + b * y_stride;
    if (kernel == 1 && stride == 1 && pad == 0 && dilation == 1) {
      // Direct pointwise GEMM: W[C_out, C_in] @ X[C_in, L] -> Y[C_out, L]
      gemm_f32_rm(rt, w, xb, yb, c_out, l_out, c_in, false, false);
    } else {
      size_t col_n = static_cast<size_t>(ck) * l_out;
      im2col_1d_k<<<static_cast<unsigned>((col_n + 255) / 256), 256, 0, s>>>(
          xb, col_buf, c_in, length, kernel, stride, pad, dilation, l_out);
      gemm_f32_rm(rt, w, col_buf, yb, c_out, l_out, ck, false, false);
    }
    if (bias) {
      bias_add_cl_k<<<static_cast<unsigned>((y_stride + 255) / 256), 256, 0,
                      s>>>(yb, bias, c_out, l_out);
    }
  }
}

void conv_transpose1d_f32(H3Runtime& rt, const float* x, const float* w,
                          const float* bias, float* y, float* col_buf,
                          int batch, int c_in, int c_out, int length,
                          int kernel, int stride, int pad) {
  const int l_out = (length - 1) * stride - 2 * pad + kernel;
  cudaStream_t s = rt.stream;
  const size_t x_stride = static_cast<size_t>(c_in) * length;
  const size_t y_stride = static_cast<size_t>(c_out) * l_out;
  const int ck = c_out * kernel;

  for (int b = 0; b < batch; ++b) {
    const float* xb = x + b * x_stride;
    float* yb = y + b * y_stride;
    // W is [C_in, C_out * K], xb is [C_in, L] -> col[C_out * K, L] = W^T @ xb
    gemm_f32_rm(rt, w, xb, col_buf, ck, length, c_in, true, false);
    col2im_1d_gather_k<<<static_cast<unsigned>((y_stride + 255) / 256), 256, 0,
                         s>>>(col_buf, bias, yb, c_out, length, l_out, kernel,
                              stride, pad);
  }
}

void audio_activation1d_snake_beta_f32(const float* x, const float* up_filter,
                                       const float* alpha, const float* beta,
                                       const float* down_filter, float* mid_buf,
                                       float* y, int batch, int channels,
                                       int length, cudaStream_t s) {
  const size_t up_total = static_cast<size_t>(batch) * channels * length * 2;
  upsample2_snake_beta_k<<<static_cast<unsigned>((up_total + 255) / 256), 256,
                           0, s>>>(x, up_filter, alpha, beta, mid_buf, batch,
                                   channels, length);
  const size_t dn_total = static_cast<size_t>(batch) * channels * length;
  downsample2_k<<<static_cast<unsigned>((dn_total + 255) / 256), 256, 0, s>>>(
      mid_buf, down_filter, y, batch, channels, length);
}

void add_inplace_f32(float* dst, const float* src, size_t n, cudaStream_t s) {
  add_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(dst, src,
                                                                       n);
}

void scale_inplace_f32(float* dst, float factor, size_t n, cudaStream_t s) {
  scale_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      dst, factor, n);
}

void clamp_inplace_f32(float* dst, float lo, float hi, size_t n,
                       cudaStream_t s) {
  clamp_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      dst, lo, hi, n);
}

}  // namespace umminfer::h3_video
