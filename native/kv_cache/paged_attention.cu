// SPDX-License-Identifier: Apache-2.0
#include "paged_attention.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

// Hopper SM90 RSI-tuned Champion Configuration (evolved on SM90 78-SM GPU).
#ifndef PA_WARPS
#define PA_WARPS 4
#endif
#ifndef PA_BF16_MIN_CTAS
#define PA_BF16_MIN_CTAS 3
#endif
#ifndef PA_FP8_MIN_CTAS
#define PA_FP8_MIN_CTAS 3
#endif
#ifndef PA_FUSED_COMBINE
#define PA_FUSED_COMBINE 1
#endif
#ifndef PA_SPLIT_8K
#define PA_SPLIT_8K 29
#endif
#ifndef PA_SPLIT_4K
#define PA_SPLIT_4K 29
#endif
#ifndef PA_SPLIT_1K
#define PA_SPLIT_1K 16
#endif
#ifndef PA_SPLIT_SMALL
#define PA_SPLIT_SMALL 1
#endif
#ifndef PA_FP8_WARPS
#define PA_FP8_WARPS 4
#endif
#ifndef PA_FP8_SPLIT_8K
#define PA_FP8_SPLIT_8K 29
#endif
#ifndef PA_FP8_SPLIT_4K
#define PA_FP8_SPLIT_4K 29
#endif

namespace umminfer::kv_cache {

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
// Exact power-of-2 boost keeping FP8 per-token V scales in FP16 normal range
// during P @ V Tensor Core MMA (undone via exact multiplication by 1/256 once
// in the epilogue; zero precision loss!).
constexpr float kFp8VBoost = 256.0f;
constexpr float kFp8InvVBoost = 1.0f / 256.0f;

#define PA_CUDA_CHECK(expr)                                            \
  do {                                                                 \
    cudaError_t err__ = (expr);                                        \
    if (err__ != cudaSuccess) {                                        \
      throw std::runtime_error(std::string("PagedAttn CUDA error: ") + \
                               cudaGetErrorString(err__) + " @ " +     \
                               __FILE__ + ":" +                        \
                               std::to_string(__LINE__));              \
    }                                                                  \
  } while (0)

__device__ __forceinline__ float bf_to_f(dev_bf16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ dev_bf16 f_to_bf(float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

// ---- SM90 PTX Intrinsics (cp.async, ldmatrix, mma.sync.m16n8k16) -----------

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr,
                                               const void* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr,
                                                    const void* gmem_ptr,
                                                    bool pred) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
    float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
    float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
}

// ---- Paged KV Append Kernels (BF16 & FP8 E4M3) -----------------------------

template <bool kFp8Kv>
__global__ void paged_kv_append_d128_kernel(
    const dev_bf16* __restrict__ k_in, const dev_bf16* __restrict__ v_in,
    void* __restrict__ kv_data, float* __restrict__ kv_scales,
    const int32_t* __restrict__ block_table, int slot_idx, int num_slots,
    int kv_heads, int block_size, int start_pos, const int* __restrict__ d_pos) {
  constexpr int kHeadDim = 128;
  const int kv_h = blockIdx.x;
  const int mi = blockIdx.y;
  const int is_v = blockIdx.z;
  const int lane = threadIdx.x;

  const int pos = (d_pos != nullptr) ? ((*d_pos) + mi) : (start_pos + mi);
  const int logical_blk = pos / block_size;
  const int tok_in_blk = pos - logical_blk * block_size;
  const int32_t phys_blk = block_table[logical_blk];

  const dev_bf16* src =
      (is_v == 0 ? k_in : v_in) +
      (static_cast<size_t>(mi) * kv_heads + kv_h) * kHeadDim;

  const size_t page_stride =
      static_cast<size_t>(num_slots) * 2u * block_size * kv_heads;
  const size_t slot_stride = static_cast<size_t>(2u) * block_size * kv_heads;
  const size_t plane_stride = static_cast<size_t>(block_size) * kv_heads;
  const size_t vec_idx = static_cast<size_t>(phys_blk) * page_stride +
                         static_cast<size_t>(slot_idx) * slot_stride +
                         static_cast<size_t>(is_v) * plane_stride +
                         static_cast<size_t>(tok_in_blk) * kv_heads + kv_h;

  const uint2 v4 = reinterpret_cast<const uint2*>(src)[lane];

  if constexpr (!kFp8Kv) {
    auto* dst = reinterpret_cast<dev_bf16*>(kv_data) + vec_idx * kHeadDim;
    reinterpret_cast<uint2*>(dst)[lane] = v4;
  } else {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);

    float local_max = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)),
                            fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const float amax = warp_max(local_max);
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;

    const __nv_fp8_storage_t q0 =
        __nv_cvt_float_to_fp8(f01.x * inv_scale, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t q1 =
        __nv_cvt_float_to_fp8(f01.y * inv_scale, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t q2 =
        __nv_cvt_float_to_fp8(f23.x * inv_scale, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t q3 =
        __nv_cvt_float_to_fp8(f23.y * inv_scale, __NV_SATFINITE, __NV_E4M3);

    const uint32_t packed = static_cast<uint32_t>(q0) |
                            (static_cast<uint32_t>(q1) << 8) |
                            (static_cast<uint32_t>(q2) << 16) |
                            (static_cast<uint32_t>(q3) << 24);

    auto* dst = reinterpret_cast<uint8_t*>(kv_data) + vec_idx * kHeadDim;
    reinterpret_cast<uint32_t*>(dst)[lane] = packed;
    if (lane == 0) {
      kv_scales[vec_idx] = scale;
    }
  }
}

// ---- Shared Helpers --------------------------------------------------------

__device__ __forceinline__ void compute_split_range(
    int kv_start, int kv_end, int block_size, int split_id, int num_splits,
    int& s_begin, int& s_end) {
  const int first_blk = kv_start / block_size;
  const int last_blk = kv_end / block_size;
  const int total_blks = last_blk - first_blk + 1;
  if (total_blks >= num_splits) {
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int sb = first_blk + split_id * blks_per_split;
    const int eb = min(last_blk + 1, sb + blks_per_split);
    s_begin = max(kv_start, sb * block_size);
    s_end = min(kv_end + 1, eb * block_size);
  } else {
    const int kv_len = kv_end - kv_start + 1;
    const int toks_per_split = (kv_len + num_splits - 1) / num_splits;
    s_begin = kv_start + split_id * toks_per_split;
    s_end = min(kv_end + 1, s_begin + toks_per_split);
  }
}

__device__ __forceinline__ float compute_rel_bias_tok(
    const float* s_rel_row, const dev_bf16* __restrict__ rel_proj_t, int q_pos,
    int kp, int rel_extent) {
  const int dist = q_pos - kp;
  if (dist < 0 || dist >= rel_extent) return 0.0f;
  const uint4 r0 = reinterpret_cast<const uint4*>(rel_proj_t + dist * 16)[0];
  const uint4 r1 = reinterpret_cast<const uint4*>(rel_proj_t + dist * 16)[1];
  const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
  float rb = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __bfloat1622float2(b0[i]);
    rb = fmaf(s_rel_row[i * 2], f0.x, rb);
    rb = fmaf(s_rel_row[i * 2 + 1], f0.y, rb);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f1 = __bfloat1622float2(b1[i]);
    rb = fmaf(s_rel_row[8 + i * 2], f1.x, rb);
    rb = fmaf(s_rel_row[8 + i * 2 + 1], f1.y, rb);
  }
  return rb;
}

__device__ __noinline__ void reduce_splits_for_head_warp(
    int h, int mi, int lane, const float* __restrict__ split_m,
    const float* __restrict__ split_l, const float* __restrict__ split_acc,
    const dev_bf16* __restrict__ sinks, const dev_bf16* __restrict__ gate_raw,
    dev_bf16* __restrict__ out, int num_q_heads, int num_splits,
    int max_splits, float* sw_smem) {
  constexpr int kHeadDim = 128;
  const size_t base =
      (static_cast<size_t>(mi) * num_q_heads + h) * max_splits;

  const float m0 = (lane < num_splits) ? split_m[base + lane] : -FLT_MAX;
  const float l0 = (lane < num_splits) ? split_l[base + lane] : 0.0f;
  const int s1 = lane + 32;
  const float m1 = (s1 < num_splits) ? split_m[base + s1] : -FLT_MAX;
  const float l1 = (s1 < num_splits) ? split_l[base + s1] : 0.0f;

  float local_m = fmaxf(m0, m1);
  float sink2 = -FLT_MAX;
  if (sinks != nullptr) {
    sink2 = bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]) * kLog2E;
    local_m = fmaxf(local_m, sink2);
  }
  const float g_m = warp_max(local_m);

  const float w0 =
      (m0 == -FLT_MAX || g_m == -FLT_MAX) ? 0.0f : exp2f(m0 - g_m);
  const float w1 =
      (m1 == -FLT_MAX || g_m == -FLT_MAX) ? 0.0f : exp2f(m1 - g_m);
  if (lane < num_splits) sw_smem[lane] = w0;
  if (s1 < num_splits) sw_smem[s1] = w1;

  float local_l = l0 * w0 + l1 * w1;
  float g_l = warp_sum(local_l);
  if (sinks != nullptr && g_m != -FLT_MAX) {
    g_l += exp2f(sink2 - g_m);
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

  __syncwarp();

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* acc_ptr =
      reinterpret_cast<const float4*>(split_acc + base * kHeadDim) + lane;
  int s = 0;
  for (; s + 3 < num_splits; s += 4) {
    const float wa = sw_smem[s];
    const float wb = sw_smem[s + 1];
    const float wc = sw_smem[s + 2];
    const float wd = sw_smem[s + 3];
    const float4 va = __ldg(acc_ptr + (s + 0) * 32);
    const float4 vb = __ldg(acc_ptr + (s + 1) * 32);
    const float4 vc = __ldg(acc_ptr + (s + 2) * 32);
    const float4 vd = __ldg(acc_ptr + (s + 3) * 32);
    acc.x = fmaf(va.x, wa, fmaf(vb.x, wb, fmaf(vc.x, wc, fmaf(vd.x, wd, acc.x))));
    acc.y = fmaf(va.y, wa, fmaf(vb.y, wb, fmaf(vc.y, wc, fmaf(vd.y, wd, acc.y))));
    acc.z = fmaf(va.z, wa, fmaf(vb.z, wb, fmaf(vc.z, wc, fmaf(vd.z, wd, acc.z))));
    acc.w = fmaf(va.w, wa, fmaf(vb.w, wb, fmaf(vc.w, wc, fmaf(vd.w, wd, acc.w))));
  }
  for (; s < num_splits; ++s) {
    const float w = sw_smem[s];
    if (w != 0.0f) {
      const float4 sv = __ldg(acc_ptr + s * 32);
      acc.x = fmaf(sv.x, w, acc.x);
      acc.y = fmaf(sv.y, w, acc.y);
      acc.z = fmaf(sv.z, w, acc.z);
      acc.w = fmaf(sv.w, w, acc.w);
    }
  }

  float o0 = acc.x * inv_l;
  float o1 = acc.y * inv_l;
  float o2 = acc.z * inv_l;
  float o3 = acc.w * inv_l;

  const size_t obase =
      (static_cast<size_t>(mi) * num_q_heads + h) * kHeadDim;
  if (gate_raw != nullptr) {
    const uint2 gr = reinterpret_cast<const uint2*>(gate_raw + obase)[lane];
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
    const float2 g01 = __bfloat1622float2(gb[0]);
    const float2 g23 = __bfloat1622float2(gb[1]);
    o0 = bf_to_f(f_to_bf(o0)) / (1.0f + expf(-g01.x));
    o1 = bf_to_f(f_to_bf(o1)) / (1.0f + expf(-g01.y));
    o2 = bf_to_f(f_to_bf(o2)) / (1.0f + expf(-g23.x));
    o3 = bf_to_f(f_to_bf(o3)) / (1.0f + expf(-g23.y));
  }
  uint2 packed;
  auto* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
  pb[0] = __floats2bfloat162_rn(o0, o1);
  pb[1] = __floats2bfloat162_rn(o2, o3);
  reinterpret_cast<uint2*>(out + obase)[lane] = packed;
}

// ---- Hopper SM90 Champion BF16 Tensor Core (`mma.m16n8k16`) Kernel ---------
// Pure full-page block_size==16 fast path with static XOR-swizzled SMEM,
// hardware cp.async.cg.16 K/V overlap, GQA KV-load sharing across all
// `kGqaTile` Q heads in one warp MMA stream, and zero-launch Fused Last-CTA!
template <int kGqaTile, bool kHasRelBias, bool kSingleSplit, bool kFusedCombine,
          int kWarps, int kMinCtas>
__global__ __launch_bounds__(kWarps * 32, kMinCtas) void paged_attention_mma_bf16_kernel(
    const dev_bf16* __restrict__ q, const void* __restrict__ kv_data,
    const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s,
    const dev_bf16* __restrict__ rel_proj_t,
    const dev_bf16* __restrict__ sinks,
    const dev_bf16* __restrict__ gate_raw,
    float* __restrict__ split_m, float* __restrict__ split_l,
    float* __restrict__ split_acc, int* __restrict__ split_counters,
    dev_bf16* __restrict__ out,
    int slot_idx, int num_slots, int num_q_heads, int num_kv_heads,
    int groups_per_kv, int block_size, int start_pos,
    const int* __restrict__ d_pos, int swa_window, int rel_extent,
    int num_splits, int max_splits) {
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;

  const int group_global = blockIdx.x;
  const int split_id = blockIdx.y;
  const int mi = blockIdx.z;

  const int kv_h = group_global / groups_per_kv;
  const int g_tile_idx = group_global - kv_h * groups_per_kv;
  const int gqa_ratio = num_q_heads / num_kv_heads;
  const int q_head_base = kv_h * gqa_ratio + g_tile_idx * kGqaTile;
  const int q_head_end = min(q_head_base + kGqaTile, (kv_h + 1) * gqa_ratio);
  const int active_g = q_head_end - q_head_base;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  const int q_pos = (d_pos != nullptr) ? ((*d_pos) + mi) : (start_pos + mi);
  const int kv_start = (swa_window > 0) ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;

  int s_begin = kv_start;
  int s_end = kv_end + 1;
  if constexpr (!kSingleSplit) {
    compute_split_range(kv_start, kv_end, block_size, split_id, num_splits,
                        s_begin, s_end);
  }

  __shared__ uint4 s_k[kWarps][16][16];
  __shared__ uint4 s_v[kWarps][16][16];
  __shared__ float s_m[kWarps][kGqaTile];
  __shared__ float s_l[kWarps][kGqaTile];
  __shared__ bool s_is_last;
  __shared__ float s_rel[kGqaTile][kRelDim];

  const int num_groups = num_kv_heads * groups_per_kv;

  if (s_begin >= s_end) {
    if constexpr (!kSingleSplit) {
      if (threadIdx.x < active_g) {
        const int h = q_head_base + threadIdx.x;
        const size_t idx =
            (static_cast<size_t>(mi) * num_q_heads + h) * max_splits + split_id;
        split_m[idx] = -FLT_MAX;
        split_l[idx] = 0.0f;
      }
      if constexpr (kFusedCombine) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
          const int cidx = mi * num_groups + group_global;
          const int done = atomicAdd(&split_counters[cidx], 1) + 1;
          s_is_last = (done == num_splits);
          if (done == num_splits) split_counters[cidx] = 0;
        }
        __syncthreads();
        if (s_is_last) {
          float* sw_all = reinterpret_cast<float*>(s_k);
          for (int g = warp_id; g < active_g; g += kWarps) {
            reduce_splits_for_head_warp(
                q_head_base + g, mi, lane, split_m, split_l, split_acc, sinks,
                gate_raw, out, num_q_heads, num_splits, max_splits,
                sw_all + warp_id * 64);
          }
        }
      }
    }
    return;
  }

  uint32_t qa0[8], qa2[8];
  if (gid < active_g) {
    const dev_bf16* qp =
        q + (static_cast<size_t>(mi) * num_q_heads + (q_head_base + gid)) *
                kHeadDim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      qa0[k] = *reinterpret_cast<const uint32_t*>(qp + k * 16 + tid * 2);
      qa2[k] = *reinterpret_cast<const uint32_t*>(qp + k * 16 + 8 + tid * 2);
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      qa0[k] = 0u;
      qa2[k] = 0u;
    }
  }

  if constexpr (kHasRelBias) {
    if (threadIdx.x < active_g * kRelDim) {
      const int g = threadIdx.x / kRelDim;
      const int r = threadIdx.x - g * kRelDim;
      s_rel[g][r] =
          bf_to_f(rel_s[(static_cast<size_t>(mi) * num_q_heads +
                         (q_head_base + g)) *
                            kRelDim +
                        r]) *
          kLog2E;
    }
    __syncthreads();
  }

  float acc0[16], acc1[16];
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    acc0[n] = 0.0f;
    acc1[n] = 0.0f;
  }
  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  const float scale2 = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

  const auto* kv_u4 = reinterpret_cast<const uint4*>(kv_data);
  const size_t s_page_u4 =
      static_cast<size_t>(num_slots) * 2u * block_size * num_kv_heads * 16u;
  const size_t s_slot_u4 =
      static_cast<size_t>(2u) * block_size * num_kv_heads * 16u;
  const size_t s_plane_u4 = static_cast<size_t>(block_size) * num_kv_heads * 16u;
  const size_t s_tok_u4 = static_cast<size_t>(num_kv_heads) * 16u;
  const size_t slot_head_u4 = static_cast<size_t>(slot_idx) * s_slot_u4 +
                              static_cast<size_t>(kv_h) * 16u;

  const int cp_col = lane & 15;
  const int cp_r0 = lane >> 4;
  const int mat_id = lane >> 3;
  const int r_in_mat = lane & 7;
  const int k_row = (mat_id >= 2 ? 8 : 0) + r_in_mat;
  const int v_row = ((mat_id & 1) ? 8 : 0) + r_in_mat;

  auto cp_plane_full = [&](uint4 dst[16][16], size_t plane_base)
                           __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = cp_r0 + r * 2;
      cp_async_cg_16(&dst[row][cp_col ^ (row & 7)],
                     kv_u4 + plane_base + static_cast<size_t>(row) * s_tok_u4 +
                         cp_col);
    }
  };

  auto cp_plane_masked = [&](uint4 dst[16][16], size_t plane_base, int t_lo,
                             int t_hi) __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = cp_r0 + r * 2;
      const bool valid = (row >= t_lo && row < t_hi);
      const uint4* src =
          kv_u4 + plane_base +
          static_cast<size_t>(valid ? row : t_lo) * s_tok_u4 + cp_col;
      cp_async_cg_16_pred(&dst[row][cp_col ^ (row & 7)], src, valid);
    }
  };

  auto run_qk_mma = [&](float& s00, float& s01, float& s10, float& s11)
                        __attribute__((always_inline)) {
    float d2 = 0.0f, d3 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int col_u4 = k * 2 + (mat_id & 1);
      uint32_t b0_0, b1_0, b0_1, b1_1;
      ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                  &s_k[warp_id][k_row][col_u4 ^ (k_row & 7)]);
      mma_m16n8k16_bf16(s00, s01, d2, d3, qa0[k], 0u, qa2[k], 0u, b0_0, b1_0,
                        s00, s01, d2, d3);
      mma_m16n8k16_bf16(s10, s11, e2, e3, qa0[k], 0u, qa2[k], 0u, b0_1, b1_1,
                        s10, s11, e2, e3);
    }
  };

  auto run_pv_mma = [&](uint32_t pa0, uint32_t pa2)
                        __attribute__((always_inline)) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col_u4 = c * 2 + (mat_id >= 2 ? 1 : 0);
      uint32_t v0_0, v1_0, v0_1, v1_1;
      ldmatrix_x4_trans(v0_0, v1_0, v0_1, v1_1,
                        &s_v[warp_id][v_row][col_u4 ^ (v_row & 7)]);
      float dummy2 = 0.0f, dummy3 = 0.0f;
      mma_m16n8k16_bf16(acc0[c * 2], acc1[c * 2], dummy2, dummy3, pa0, 0u, pa2,
                        0u, v0_0, v1_0, acc0[c * 2], acc1[c * 2], 0.0f, 0.0f);
      mma_m16n8k16_bf16(acc0[c * 2 + 1], acc1[c * 2 + 1], dummy2, dummy3, pa0,
                        0u, pa2, 0u, v0_1, v1_1, acc0[c * 2 + 1],
                        acc1[c * 2 + 1], 0.0f, 0.0f);
    }
  };

  const int blk_first = s_begin / block_size;
  const int blk_last = (s_end - 1) / block_size;
  int full_lo = blk_first;
  int full_hi = blk_last;
  if (block_size == 16) {
    if (s_begin > blk_first * 16) ++full_lo;
    if (s_end < (blk_last + 1) * 16) --full_hi;
  } else {
    full_lo = 1;
    full_hi = 0;
  }

  // ---- HOT FAST PATH: Contiguous full 16-token pages (zero masking, zero division!) ----
  if (full_lo <= full_hi) {
    int lb = full_lo + warp_id;
    if (lb <= full_hi) {
      int32_t pb_cur = __ldg(&block_table[lb]);
      size_t k_base_cur = static_cast<size_t>(pb_cur) * s_page_u4 + slot_head_u4;
      cp_plane_full(s_k[warp_id], k_base_cur);
      cp_async_commit();

      for (; lb <= full_hi; lb += kWarps) {
        cp_async_wait<0>();
        cp_plane_full(s_v[warp_id], k_base_cur + s_plane_u4);
        cp_async_commit();

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        run_qk_mma(s00, s01, s10, s11);
        s00 *= scale2;
        s01 *= scale2;
        s10 *= scale2;
        s11 *= scale2;

        if constexpr (kHasRelBias) {
          if (gid < active_g) {
            const int tok_base = lb * 16;
            s00 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + tid * 2, rel_extent);
            s01 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + tid * 2 + 1, rel_extent);
            s10 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + 8 + tid * 2, rel_extent);
            s11 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + 8 + tid * 2 + 1, rel_extent);
          }
        }

        float row_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

        const float m_new = fmaxf(m_cur, row_max);
        const float exp_old =
            (m_cur == -FLT_MAX) ? 0.0f : exp2f(m_cur - m_new);
        const float p00 = exp2f(s00 - m_new);
        const float p01 = exp2f(s01 - m_new);
        const float p10 = exp2f(s10 - m_new);
        const float p11 = exp2f(s11 - m_new);

        float row_sum = (p00 + p01) + (p10 + p11);
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 2);
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 1);

        l_cur = fmaf(l_cur, exp_old, row_sum);
        m_cur = m_new;

        if (exp_old != 1.0f) {
          #pragma unroll
          for (int n = 0; n < 16; ++n) {
            acc0[n] *= exp_old;
            acc1[n] *= exp_old;
          }
        }

        const __nv_bfloat162 pb0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 pb1 = __floats2bfloat162_rn(p10, p11);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&pb0);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&pb1);

        cp_async_wait<0>();
        if (lb + kWarps <= full_hi) {
          pb_cur = __ldg(&block_table[lb + kWarps]);
          k_base_cur = static_cast<size_t>(pb_cur) * s_page_u4 + slot_head_u4;
          cp_plane_full(s_k[warp_id], k_base_cur);
          cp_async_commit();
        }

        run_pv_mma(pa0, pa2);
      }
    }
  }

  // ---- Boundary / Partial Pages (at most 1-2 tiles per split) ----
  const bool has_partial = (block_size != 16) || (full_lo > full_hi) ||
                           (blk_first < full_lo) || (full_hi < blk_last);
  if (has_partial) {
    auto process_partial_tile = [&](int tok_start, size_t k_base, int t_lo,
                                    int t_hi) {
      cp_plane_masked(s_k[warp_id], k_base, t_lo, t_hi);
      cp_plane_masked(s_v[warp_id], k_base + s_plane_u4, t_lo, t_hi);
      cp_async_commit();
      cp_async_wait<0>();

      float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
      run_qk_mma(s00, s01, s10, s11);
      s00 *= scale2;
      s01 *= scale2;
      s10 *= scale2;
      s11 *= scale2;

      const int t00 = tid * 2, t01 = tid * 2 + 1;
      const int t10 = 8 + tid * 2, t11 = 8 + tid * 2 + 1;
      const bool v00 = (t00 >= t_lo && t00 < t_hi);
      const bool v01 = (t01 >= t_lo && t01 < t_hi);
      const bool v10 = (t10 >= t_lo && t10 < t_hi);
      const bool v11 = (t11 >= t_lo && t11 < t_hi);

      if constexpr (kHasRelBias) {
        if (gid < active_g) {
          if (v00) s00 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t00, rel_extent);
          if (v01) s01 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t01, rel_extent);
          if (v10) s10 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t10, rel_extent);
          if (v11) s11 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t11, rel_extent);
        }
      }
      if (!v00) s00 = -FLT_MAX;
      if (!v01) s01 = -FLT_MAX;
      if (!v10) s10 = -FLT_MAX;
      if (!v11) s11 = -FLT_MAX;

      float row_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

      const float m_new = fmaxf(m_cur, row_max);
      const float exp_old =
          (m_cur == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : exp2f(m_cur - m_new);
      const float p00 = v00 ? exp2f(s00 - m_new) : 0.0f;
      const float p01 = v01 ? exp2f(s01 - m_new) : 0.0f;
      const float p10 = v10 ? exp2f(s10 - m_new) : 0.0f;
      const float p11 = v11 ? exp2f(s11 - m_new) : 0.0f;

      float row_sum = (p00 + p01) + (p10 + p11);
      row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 2);
      row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 1);

      l_cur = fmaf(l_cur, exp_old, row_sum);
      m_cur = m_new;

      if (exp_old != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
          acc0[n] *= exp_old;
          acc1[n] *= exp_old;
        }
      }

      const __nv_bfloat162 pb0 = __floats2bfloat162_rn(p00, p01);
      const __nv_bfloat162 pb1 = __floats2bfloat162_rn(p10, p11);
      run_pv_mma(*reinterpret_cast<const uint32_t*>(&pb0),
                 *reinterpret_cast<const uint32_t*>(&pb1));
    };

    if (block_size == 16) {
      if (warp_id == 0) {
        if (full_lo > full_hi) {
          for (int lb = blk_first; lb <= blk_last; ++lb) {
            const int32_t pb = __ldg(&block_table[lb]);
            const size_t kb = static_cast<size_t>(pb) * s_page_u4 + slot_head_u4;
            process_partial_tile(lb * 16, kb, max(0, s_begin - lb * 16),
                                 min(16, s_end - lb * 16));
          }
        } else {
          if (blk_first < full_lo) {
            const int32_t pb = __ldg(&block_table[blk_first]);
            const size_t kb = static_cast<size_t>(pb) * s_page_u4 + slot_head_u4;
            process_partial_tile(blk_first * 16, kb,
                                 max(0, s_begin - blk_first * 16), 16);
          }
          if (full_hi < blk_last) {
            const int32_t pb = __ldg(&block_table[blk_last]);
            const size_t kb = static_cast<size_t>(pb) * s_page_u4 + slot_head_u4;
            process_partial_tile(blk_last * 16, kb, 0,
                                 min(16, s_end - blk_last * 16));
          }
        }
      }
    } else {
      const int first_tile = s_begin / 16;
      const int last_tile = (s_end - 1) / 16;
      for (int tile = first_tile + warp_id; tile <= last_tile; tile += kWarps) {
        const int tok_start = tile * 16;
        const int lb = tok_start / block_size;
        const int in_blk = tok_start - lb * block_size;
        const int32_t pb = __ldg(&block_table[lb]);
        const size_t kb = static_cast<size_t>(pb) * s_page_u4 + slot_head_u4 +
                          static_cast<size_t>(in_blk) * s_tok_u4;
        process_partial_tile(tok_start, kb, max(0, s_begin - tok_start),
                             min(min(16, block_size - in_blk), s_end - tok_start));
      }
    }
  }

  // ---- Epilogue ----
  __syncthreads();
  float* s_acc_base = reinterpret_cast<float*>(s_k);
  if (gid < active_g) {
    if (tid == 0) {
      s_m[warp_id][gid] = m_cur;
      s_l[warp_id][gid] = l_cur;
    }
    float* dst = s_acc_base + (warp_id * kGqaTile + gid) * kHeadDim;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
      dst[n * 8 + tid * 2] = acc0[n];
      dst[n * 8 + tid * 2 + 1] = acc1[n];
    }
  }
  __syncthreads();

  for (int g = warp_id; g < active_g; g += kWarps) {
    const int h = q_head_base + g;
    float g_m = -FLT_MAX;
    float sink2 = -FLT_MAX;
    if constexpr (kSingleSplit) {
      if (sinks != nullptr) {
        sink2 = bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]) *
                kLog2E;
        g_m = sink2;
      }
    }
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_m = fmaxf(g_m, s_m[w][g]);
    }

    float g_l = 0.0f;
    if constexpr (kSingleSplit) {
      if (sinks != nullptr && g_m != -FLT_MAX) {
        g_l = exp2f(sink2 - g_m);
      }
    }
    float ws[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (s_m[w][g] == -FLT_MAX || g_m == -FLT_MAX)
                  ? 0.0f
                  : exp2f(s_m[w][g] - g_m);
      g_l += s_l[w][g] * ws[w];
    }

    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float ww = ws[w];
      if (ww != 0.0f) {
        const float4 sv = reinterpret_cast<const float4*>(
            s_acc_base + (w * kGqaTile + g) * kHeadDim)[lane];
        val.x = fmaf(sv.x, ww, val.x);
        val.y = fmaf(sv.y, ww, val.y);
        val.z = fmaf(sv.z, ww, val.z);
        val.w = fmaf(sv.w, ww, val.w);
      }
    }

    if constexpr (kSingleSplit) {
      const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
      float o0 = val.x * inv_l;
      float o1 = val.y * inv_l;
      float o2 = val.z * inv_l;
      float o3 = val.w * inv_l;
      const size_t obase =
          (static_cast<size_t>(mi) * num_q_heads + h) * kHeadDim;
      if (gate_raw != nullptr) {
        const uint2 gr = reinterpret_cast<const uint2*>(gate_raw + obase)[lane];
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
        const float2 g01 = __bfloat1622float2(gb[0]);
        const float2 g23 = __bfloat1622float2(gb[1]);
        o0 = bf_to_f(f_to_bf(o0)) / (1.0f + expf(-g01.x));
        o1 = bf_to_f(f_to_bf(o1)) / (1.0f + expf(-g01.y));
        o2 = bf_to_f(f_to_bf(o2)) / (1.0f + expf(-g23.x));
        o3 = bf_to_f(f_to_bf(o3)) / (1.0f + expf(-g23.y));
      }
      uint2 packed;
      auto* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
      pb[0] = __floats2bfloat162_rn(o0, o1);
      pb[1] = __floats2bfloat162_rn(o2, o3);
      reinterpret_cast<uint2*>(out + obase)[lane] = packed;
    } else {
      const size_t sidx =
          (static_cast<size_t>(mi) * num_q_heads + h) * max_splits + split_id;
      if (lane == 0) {
        split_m[sidx] = g_m;
        split_l[sidx] = g_l;
      }
      reinterpret_cast<float4*>(split_acc + sidx * kHeadDim)[lane] = val;
    }
  }

  if constexpr (!kSingleSplit && kFusedCombine) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const int cidx = mi * num_groups + group_global;
      const int done = atomicAdd(&split_counters[cidx], 1) + 1;
      s_is_last = (done == num_splits);
      if (done == num_splits) split_counters[cidx] = 0;
    }
    __syncthreads();
    if (s_is_last) {
      float* sw_all = reinterpret_cast<float*>(s_k);
      for (int g = warp_id; g < active_g; g += kWarps) {
        reduce_splits_for_head_warp(
            q_head_base + g, mi, lane, split_m, split_l, split_acc, sinks,
            gate_raw, out, num_q_heads, num_splits, max_splits,
            sw_all + warp_id * 64);
      }
    }
  }
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t raw16) {
  const __half2 h = __half2(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw16), __NV_E4M3));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ---- Hopper SM90 Champion FP8 E4M3 Tensor Core (`mma.m16n8k16.f16`) --------
// Reads HALF the HBM3 bytes of BF16 (4 x LDG.128 per warp per 16-token page!),
// uses direct `ldmatrix.x4` (QK) + `ldmatrix.x4.trans` + `__byte_perm` (PV)
// straight out of 16 KB XOR-swizzled FP8 SMEM (ZERO `s_v_f16` intermediate!),
// preserves full FP16 Q precision (`cos >= 0.999614`), and exact power-of-2
// kFp8VBoost!
template <int kGqaTile, bool kHasRelBias, bool kSingleSplit, bool kFusedCombine,
          int kWarps, int kMinCtas>
__global__ __launch_bounds__(kWarps * 32, kMinCtas) void paged_attention_mma_fp8_kernel(
    const dev_bf16* __restrict__ q, const void* __restrict__ kv_data,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s,
    const dev_bf16* __restrict__ rel_proj_t,
    const dev_bf16* __restrict__ sinks,
    const dev_bf16* __restrict__ gate_raw,
    float* __restrict__ split_m, float* __restrict__ split_l,
    float* __restrict__ split_acc, int* __restrict__ split_counters,
    dev_bf16* __restrict__ out,
    int slot_idx, int num_slots, int num_q_heads, int num_kv_heads,
    int groups_per_kv, int block_size, int start_pos,
    const int* __restrict__ d_pos, int swa_window, int rel_extent,
    int num_splits, int max_splits) {
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;

  const int group_global = blockIdx.x;
  const int split_id = blockIdx.y;
  const int mi = blockIdx.z;

  const int kv_h = group_global / groups_per_kv;
  const int g_tile_idx = group_global - kv_h * groups_per_kv;
  const int gqa_ratio = num_q_heads / num_kv_heads;
  const int q_head_base = kv_h * gqa_ratio + g_tile_idx * kGqaTile;
  const int q_head_end = min(q_head_base + kGqaTile, (kv_h + 1) * gqa_ratio);
  const int active_g = q_head_end - q_head_base;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  const int q_pos = (d_pos != nullptr) ? ((*d_pos) + mi) : (start_pos + mi);
  const int kv_start = (swa_window > 0) ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;

  int s_begin = kv_start;
  int s_end = kv_end + 1;
  if constexpr (!kSingleSplit) {
    compute_split_range(kv_start, kv_end, block_size, split_id, num_splits,
                        s_begin, s_end);
  }

  // 16 KB total FP8 KV SMEM (50% less than BF16!) — reused for epilogue float
  // s_acc[kWarps * kGqaTile * 128] (<= 16 KB for kWarps=4, kGqaTile<=8)!
  __shared__ uint4 s_kv_fp8[2][kWarps][16][8];
  __shared__ float s_m[kWarps][kGqaTile];
  __shared__ float s_l[kWarps][kGqaTile];
  __shared__ bool s_is_last;
  __shared__ float s_rel[kGqaTile][kRelDim];

  const int num_groups = num_kv_heads * groups_per_kv;

  if (s_begin >= s_end) {
    if constexpr (!kSingleSplit) {
      if (threadIdx.x < active_g) {
        const int h = q_head_base + threadIdx.x;
        const size_t idx =
            (static_cast<size_t>(mi) * num_q_heads + h) * max_splits + split_id;
        split_m[idx] = -FLT_MAX;
        split_l[idx] = 0.0f;
      }
      if constexpr (kFusedCombine) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
          const int cidx = mi * num_groups + group_global;
          const int done = atomicAdd(&split_counters[cidx], 1) + 1;
          s_is_last = (done == num_splits);
          if (done == num_splits) split_counters[cidx] = 0;
        }
        __syncthreads();
        if (s_is_last) {
          float* sw_all = reinterpret_cast<float*>(s_kv_fp8);
          for (int g = warp_id; g < active_g; g += kWarps) {
            reduce_splits_for_head_warp(
                q_head_base + g, mi, lane, split_m, split_l, split_acc, sinks,
                gate_raw, out, num_q_heads, num_splits, max_splits,
                sw_all + warp_id * 64);
          }
        }
      }
    }
    return;
  }

  // Load Q once into FP16 registers with 4-element contiguous stride per `tid`
  // matching `ldmatrix_x4` directly on raw 1-byte FP8 `s_kv_fp8[0]`!
  uint32_t qa0[8], qa2[8];
  if (gid < active_g) {
    const dev_bf16* qp =
        q + (static_cast<size_t>(mi) * num_q_heads + (q_head_base + gid)) *
                kHeadDim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint2 q4 = *reinterpret_cast<const uint2*>(qp + k * 16 + tid * 4);
      const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&q4);
      const __half2 h0 = __float22half2_rn(__bfloat1622float2(qb[0]));
      const __half2 h2 = __float22half2_rn(__bfloat1622float2(qb[1]));
      qa0[k] = *reinterpret_cast<const uint32_t*>(&h0);
      qa2[k] = *reinterpret_cast<const uint32_t*>(&h2);
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      qa0[k] = 0u;
      qa2[k] = 0u;
    }
  }

  if constexpr (kHasRelBias) {
    if (threadIdx.x < active_g * kRelDim) {
      const int g = threadIdx.x / kRelDim;
      const int r = threadIdx.x - g * kRelDim;
      s_rel[g][r] =
          bf_to_f(rel_s[(static_cast<size_t>(mi) * num_q_heads +
                         (q_head_base + g)) *
                            kRelDim +
                        r]) *
          kLog2E;
    }
    __syncthreads();
  }

  float acc0[16], acc1[16];
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    acc0[n] = 0.0f;
    acc1[n] = 0.0f;
  }
  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  const float scale2 = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

  const auto* kv_u4 = reinterpret_cast<const uint4*>(kv_data);
  const size_t s_page_vec =
      static_cast<size_t>(num_slots) * 2u * block_size * num_kv_heads;
  const size_t s_slot_vec = static_cast<size_t>(2u) * block_size * num_kv_heads;
  const size_t s_plane_vec = static_cast<size_t>(block_size) * num_kv_heads;
  const size_t slot_head_vec =
      static_cast<size_t>(slot_idx) * s_slot_vec + static_cast<size_t>(kv_h);

  const int cp_col = lane & 7;
  const int cp_r0 = lane >> 3;
  const int mat_id = lane >> 3;
  const int r_in_mat = lane & 7;
  const int kv_row = ((mat_id & 1) ? 8 : 0) + r_in_mat;
  const int kv_col_off = (mat_id >= 2) ? 1 : 0;

  auto cp_k_full = [&](size_t k_vec_base) __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = cp_r0 + r * 4;
      const size_t vec = k_vec_base + static_cast<size_t>(row) * num_kv_heads;
      cp_async_cg_16(&s_kv_fp8[0][warp_id][row][cp_col ^ (row & 7)],
                     kv_u4 + vec * 8u + cp_col);
    }
  };

  auto cp_v_full = [&](size_t v_vec_base) __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = cp_r0 + r * 4;
      const size_t vec = v_vec_base + static_cast<size_t>(row) * num_kv_heads;
      cp_async_cg_16(&s_kv_fp8[1][warp_id][row][cp_col ^ (row & 7)],
                     kv_u4 + vec * 8u + cp_col);
    }
  };

  auto cp_k_masked = [&](size_t k_vec_base, int t_lo, int t_hi)
                         __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = cp_r0 + r * 4;
      const bool valid = (row >= t_lo && row < t_hi);
      const size_t vec =
          k_vec_base + static_cast<size_t>(valid ? row : t_lo) * num_kv_heads;
      cp_async_cg_16_pred(&s_kv_fp8[0][warp_id][row][cp_col ^ (row & 7)],
                          kv_u4 + vec * 8u + cp_col, valid);
    }
  };

  auto cp_v_masked = [&](size_t v_vec_base, int t_lo, int t_hi)
                         __attribute__((always_inline)) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = cp_r0 + r * 4;
      const bool valid = (row >= t_lo && row < t_hi);
      const size_t vec =
          v_vec_base + static_cast<size_t>(valid ? row : t_lo) * num_kv_heads;
      cp_async_cg_16_pred(&s_kv_fp8[1][warp_id][row][cp_col ^ (row & 7)],
                          kv_u4 + vec * 8u + cp_col, valid);
    }
  };

  // Only 4 x `ldmatrix.x4` for ALL 128 dims (half of BF16!), zero bank conflicts!
  auto run_fp8_qk = [&](float& s00, float& s01, float& s10, float& s11)
                        __attribute__((always_inline)) {
    float d2 = 0.0f, d3 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    #pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      const int col_u4 = k2 * 2 + kv_col_off;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4(r0, r1, r2, r3,
                  &s_kv_fp8[0][warp_id][kv_row][col_u4 ^ (kv_row & 7)]);
      mma_m16n8k16_f16(s00, s01, d2, d3, qa0[k2 * 2], 0u, qa2[k2 * 2], 0u,
                       cvt_e4m3x2_to_f16x2(r0 & 0xFFFFu),
                       cvt_e4m3x2_to_f16x2(r0 >> 16), s00, s01, d2, d3);
      mma_m16n8k16_f16(s10, s11, e2, e3, qa0[k2 * 2], 0u, qa2[k2 * 2], 0u,
                       cvt_e4m3x2_to_f16x2(r1 & 0xFFFFu),
                       cvt_e4m3x2_to_f16x2(r1 >> 16), s10, s11, e2, e3);
      mma_m16n8k16_f16(s00, s01, d2, d3, qa0[k2 * 2 + 1], 0u, qa2[k2 * 2 + 1],
                       0u, cvt_e4m3x2_to_f16x2(r2 & 0xFFFFu),
                       cvt_e4m3x2_to_f16x2(r2 >> 16), s00, s01, d2, d3);
      mma_m16n8k16_f16(s10, s11, e2, e3, qa0[k2 * 2 + 1], 0u, qa2[k2 * 2 + 1],
                       0u, cvt_e4m3x2_to_f16x2(r3 & 0xFFFFu),
                       cvt_e4m3x2_to_f16x2(r3 >> 16), s10, s11, e2, e3);
    }
  };

  // Only 4 x `ldmatrix.x4.trans` straight from 16 KB `s_kv_fp8[1]` + `__byte_perm`
  // -> ZERO `s_v_f16` intermediate, ZERO `s_vs` SMEM, ZERO `__syncwarp()`!
  auto run_fp8_pv = [&](float p00, float p01, float p10, float p11,
                        float vs_boosted) __attribute__((always_inline)) {
    const float vs00 = __shfl_sync(0xFFFFFFFFu, vs_boosted, tid * 2);
    const float vs01 = __shfl_sync(0xFFFFFFFFu, vs_boosted, tid * 2 + 1);
    const float vs10 = __shfl_sync(0xFFFFFFFFu, vs_boosted, 8 + tid * 2);
    const float vs11 = __shfl_sync(0xFFFFFFFFu, vs_boosted, 8 + tid * 2 + 1);
    const __half2 ph0 =
        __float22half2_rn(make_float2(p00 * vs00, p01 * vs01));
    const __half2 ph1 =
        __float22half2_rn(make_float2(p10 * vs10, p11 * vs11));
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&ph0);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&ph1);

    #pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      const int col_u4 = c2 * 2 + kv_col_off;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3,
                        &s_kv_fp8[1][warp_id][kv_row][col_u4 ^ (kv_row & 7)]);
      float dummy2 = 0.0f, dummy3 = 0.0f;
      mma_m16n8k16_f16(acc0[c2 * 4 + 0], acc1[c2 * 4 + 0], dummy2, dummy3, pa0,
                       0u, pa2, 0u,
                       cvt_e4m3x2_to_f16x2(__byte_perm(r0, 0u, 0x0020u)),
                       cvt_e4m3x2_to_f16x2(__byte_perm(r1, 0u, 0x0020u)),
                       acc0[c2 * 4 + 0], acc1[c2 * 4 + 0], 0.0f, 0.0f);
      mma_m16n8k16_f16(acc0[c2 * 4 + 1], acc1[c2 * 4 + 1], dummy2, dummy3, pa0,
                       0u, pa2, 0u,
                       cvt_e4m3x2_to_f16x2(__byte_perm(r0, 0u, 0x0031u)),
                       cvt_e4m3x2_to_f16x2(__byte_perm(r1, 0u, 0x0031u)),
                       acc0[c2 * 4 + 1], acc1[c2 * 4 + 1], 0.0f, 0.0f);
      mma_m16n8k16_f16(acc0[c2 * 4 + 2], acc1[c2 * 4 + 2], dummy2, dummy3, pa0,
                       0u, pa2, 0u,
                       cvt_e4m3x2_to_f16x2(__byte_perm(r2, 0u, 0x0020u)),
                       cvt_e4m3x2_to_f16x2(__byte_perm(r3, 0u, 0x0020u)),
                       acc0[c2 * 4 + 2], acc1[c2 * 4 + 2], 0.0f, 0.0f);
      mma_m16n8k16_f16(acc0[c2 * 4 + 3], acc1[c2 * 4 + 3], dummy2, dummy3, pa0,
                       0u, pa2, 0u,
                       cvt_e4m3x2_to_f16x2(__byte_perm(r2, 0u, 0x0031u)),
                       cvt_e4m3x2_to_f16x2(__byte_perm(r3, 0u, 0x0031u)),
                       acc0[c2 * 4 + 3], acc1[c2 * 4 + 3], 0.0f, 0.0f);
    }
  };

  const int blk_first = s_begin / block_size;
  const int blk_last = (s_end - 1) / block_size;
  int full_lo = blk_first;
  int full_hi = blk_last;
  if (block_size == 16) {
    if (s_begin > blk_first * 16) ++full_lo;
    if (s_end < (blk_last + 1) * 16) --full_hi;
  } else {
    full_lo = 1;
    full_hi = 0;
  }

  // ---- HOT FAST PATH: Contiguous full 16-token FP8 pages ----
  if (full_lo <= full_hi) {
    int lb = full_lo + warp_id;
    if (lb <= full_hi) {
      int32_t pb_cur = __ldg(&block_table[lb]);
      size_t k_vec_cur = static_cast<size_t>(pb_cur) * s_page_vec + slot_head_vec;
      cp_k_full(k_vec_cur);
      cp_async_commit();
      float ks_scaled =
          (lane < 16)
              ? (__ldg(&kv_scales[k_vec_cur +
                                  static_cast<size_t>(lane) * num_kv_heads]) *
                 scale2)
              : 0.0f;

      for (; lb <= full_hi; lb += kWarps) {
        cp_async_wait<0>();
        const size_t v_vec_cur = k_vec_cur + s_plane_vec;
        cp_v_full(v_vec_cur);
        cp_async_commit();
        const float vs_boosted =
            (lane < 16)
                ? (__ldg(&kv_scales[v_vec_cur +
                                    static_cast<size_t>(lane) * num_kv_heads]) *
                   kFp8VBoost)
                : 0.0f;

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        run_fp8_qk(s00, s01, s10, s11);
        s00 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, tid * 2);
        s01 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, tid * 2 + 1);
        s10 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, 8 + tid * 2);
        s11 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, 8 + tid * 2 + 1);

        if constexpr (kHasRelBias) {
          if (gid < active_g) {
            const int tok_base = lb * 16;
            s00 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + tid * 2, rel_extent);
            s01 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + tid * 2 + 1, rel_extent);
            s10 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + 8 + tid * 2, rel_extent);
            s11 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos,
                                        tok_base + 8 + tid * 2 + 1, rel_extent);
          }
        }

        float row_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

        const float m_new = fmaxf(m_cur, row_max);
        const float exp_old =
            (m_cur == -FLT_MAX) ? 0.0f : exp2f(m_cur - m_new);
        const float p00 = exp2f(s00 - m_new);
        const float p01 = exp2f(s01 - m_new);
        const float p10 = exp2f(s10 - m_new);
        const float p11 = exp2f(s11 - m_new);

        float row_sum = (p00 + p01) + (p10 + p11);
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 2);
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 1);

        l_cur = fmaf(l_cur, exp_old, row_sum);
        m_cur = m_new;

        if (exp_old != 1.0f) {
          #pragma unroll
          for (int n = 0; n < 16; ++n) {
            acc0[n] *= exp_old;
            acc1[n] *= exp_old;
          }
        }

        cp_async_wait<0>();
        if (lb + kWarps <= full_hi) {
          pb_cur = __ldg(&block_table[lb + kWarps]);
          k_vec_cur = static_cast<size_t>(pb_cur) * s_page_vec + slot_head_vec;
          cp_k_full(k_vec_cur);
          cp_async_commit();
          ks_scaled =
              (lane < 16)
                  ? (__ldg(&kv_scales[k_vec_cur +
                                      static_cast<size_t>(lane) *
                                          num_kv_heads]) *
                     scale2)
                  : 0.0f;
        }

        run_fp8_pv(p00, p01, p10, p11, vs_boosted);
      }
    }
  }

  // ---- Boundary / Partial Pages ----
  const bool has_partial = (block_size != 16) || (full_lo > full_hi) ||
                           (blk_first < full_lo) || (full_hi < blk_last);
  if (has_partial) {
    auto process_partial_tile = [&](int tok_start, size_t k_vec, int t_lo,
                                    int t_hi) {
      cp_k_masked(k_vec, t_lo, t_hi);
      cp_v_masked(k_vec + s_plane_vec, t_lo, t_hi);
      cp_async_commit();
      const bool lvalid = (lane >= t_lo && lane < t_hi);
      const float ks_scaled =
          (lane < 16 && lvalid)
              ? (__ldg(&kv_scales[k_vec +
                                  static_cast<size_t>(lane) * num_kv_heads]) *
                 scale2)
              : 0.0f;
      const float vs_boosted =
          (lane < 16 && lvalid)
              ? (__ldg(&kv_scales[k_vec + s_plane_vec +
                                  static_cast<size_t>(lane) * num_kv_heads]) *
                 kFp8VBoost)
              : 0.0f;
      cp_async_wait<0>();

      float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
      run_fp8_qk(s00, s01, s10, s11);
      const int t00 = tid * 2, t01 = tid * 2 + 1;
      const int t10 = 8 + tid * 2, t11 = 8 + tid * 2 + 1;
      s00 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, t00);
      s01 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, t01);
      s10 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, t10);
      s11 *= __shfl_sync(0xFFFFFFFFu, ks_scaled, t11);

      const bool v00 = (t00 >= t_lo && t00 < t_hi);
      const bool v01 = (t01 >= t_lo && t01 < t_hi);
      const bool v10 = (t10 >= t_lo && t10 < t_hi);
      const bool v11 = (t11 >= t_lo && t11 < t_hi);
      if constexpr (kHasRelBias) {
        if (gid < active_g) {
          if (v00) s00 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t00, rel_extent);
          if (v01) s01 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t01, rel_extent);
          if (v10) s10 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t10, rel_extent);
          if (v11) s11 += compute_rel_bias_tok(s_rel[gid], rel_proj_t, q_pos, tok_start + t11, rel_extent);
        }
      }
      if (!v00) s00 = -FLT_MAX;
      if (!v01) s01 = -FLT_MAX;
      if (!v10) s10 = -FLT_MAX;
      if (!v11) s11 = -FLT_MAX;

      float row_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

      const float m_new = fmaxf(m_cur, row_max);
      const float exp_old =
          (m_cur == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : exp2f(m_cur - m_new);
      const float p00 = v00 ? exp2f(s00 - m_new) : 0.0f;
      const float p01 = v01 ? exp2f(s01 - m_new) : 0.0f;
      const float p10 = v10 ? exp2f(s10 - m_new) : 0.0f;
      const float p11 = v11 ? exp2f(s11 - m_new) : 0.0f;

      float row_sum = (p00 + p01) + (p10 + p11);
      row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 2);
      row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 1);

      l_cur = fmaf(l_cur, exp_old, row_sum);
      m_cur = m_new;

      if (exp_old != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
          acc0[n] *= exp_old;
          acc1[n] *= exp_old;
        }
      }

      run_fp8_pv(p00, p01, p10, p11, vs_boosted);
    };

    if (block_size == 16) {
      if (warp_id == 0) {
        if (full_lo > full_hi) {
          for (int lb = blk_first; lb <= blk_last; ++lb) {
            const int32_t pb = __ldg(&block_table[lb]);
            const size_t kv = static_cast<size_t>(pb) * s_page_vec + slot_head_vec;
            process_partial_tile(lb * 16, kv, max(0, s_begin - lb * 16),
                                 min(16, s_end - lb * 16));
          }
        } else {
          if (blk_first < full_lo) {
            const int32_t pb = __ldg(&block_table[blk_first]);
            const size_t kv = static_cast<size_t>(pb) * s_page_vec + slot_head_vec;
            process_partial_tile(blk_first * 16, kv,
                                 max(0, s_begin - blk_first * 16), 16);
          }
          if (full_hi < blk_last) {
            const int32_t pb = __ldg(&block_table[blk_last]);
            const size_t kv = static_cast<size_t>(pb) * s_page_vec + slot_head_vec;
            process_partial_tile(blk_last * 16, kv, 0,
                                 min(16, s_end - blk_last * 16));
          }
        }
      }
    } else {
      const int first_tile = s_begin / 16;
      const int last_tile = (s_end - 1) / 16;
      for (int tile = first_tile + warp_id; tile <= last_tile; tile += kWarps) {
        const int tok_start = tile * 16;
        const int lb = tok_start / block_size;
        const int in_blk = tok_start - lb * block_size;
        const int32_t pb = __ldg(&block_table[lb]);
        const size_t kv = static_cast<size_t>(pb) * s_page_vec + slot_head_vec +
                          static_cast<size_t>(in_blk) * num_kv_heads;
        process_partial_tile(tok_start, kv, max(0, s_begin - tok_start),
                             min(min(16, block_size - in_blk), s_end - tok_start));
      }
    }
  }

  // ---- Epilogue ----
  __syncthreads();
  float* s_acc_base = reinterpret_cast<float*>(s_kv_fp8);
  if (gid < active_g) {
    if (tid == 0) {
      s_m[warp_id][gid] = m_cur;
      s_l[warp_id][gid] = l_cur;
    }
    float* dst = s_acc_base + (warp_id * kGqaTile + gid) * kHeadDim;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      float4 f4;
      f4.x = acc0[p * 2] * kFp8InvVBoost;
      f4.y = acc0[p * 2 + 1] * kFp8InvVBoost;
      f4.z = acc1[p * 2] * kFp8InvVBoost;
      f4.w = acc1[p * 2 + 1] * kFp8InvVBoost;
      reinterpret_cast<float4*>(dst + p * 16)[tid] = f4;
    }
  }
  __syncthreads();

  for (int g = warp_id; g < active_g; g += kWarps) {
    const int h = q_head_base + g;
    float g_m = -FLT_MAX;
    float sink2 = -FLT_MAX;
    if constexpr (kSingleSplit) {
      if (sinks != nullptr) {
        sink2 = bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]) *
                kLog2E;
        g_m = sink2;
      }
    }
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_m = fmaxf(g_m, s_m[w][g]);
    }

    float g_l = 0.0f;
    if constexpr (kSingleSplit) {
      if (sinks != nullptr && g_m != -FLT_MAX) {
        g_l = exp2f(sink2 - g_m);
      }
    }
    float ws[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (s_m[w][g] == -FLT_MAX || g_m == -FLT_MAX)
                  ? 0.0f
                  : exp2f(s_m[w][g] - g_m);
      g_l += s_l[w][g] * ws[w];
    }

    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float ww = ws[w];
      if (ww != 0.0f) {
        const float4 sv = reinterpret_cast<const float4*>(
            s_acc_base + (w * kGqaTile + g) * kHeadDim)[lane];
        val.x = fmaf(sv.x, ww, val.x);
        val.y = fmaf(sv.y, ww, val.y);
        val.z = fmaf(sv.z, ww, val.z);
        val.w = fmaf(sv.w, ww, val.w);
      }
    }

    if constexpr (kSingleSplit) {
      const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
      float o0 = val.x * inv_l;
      float o1 = val.y * inv_l;
      float o2 = val.z * inv_l;
      float o3 = val.w * inv_l;
      const size_t obase =
          (static_cast<size_t>(mi) * num_q_heads + h) * kHeadDim;
      if (gate_raw != nullptr) {
        const uint2 gr = reinterpret_cast<const uint2*>(gate_raw + obase)[lane];
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
        const float2 g01 = __bfloat1622float2(gb[0]);
        const float2 g23 = __bfloat1622float2(gb[1]);
        o0 = bf_to_f(f_to_bf(o0)) / (1.0f + expf(-g01.x));
        o1 = bf_to_f(f_to_bf(o1)) / (1.0f + expf(-g01.y));
        o2 = bf_to_f(f_to_bf(o2)) / (1.0f + expf(-g23.x));
        o3 = bf_to_f(f_to_bf(o3)) / (1.0f + expf(-g23.y));
      }
      uint2 packed;
      auto* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
      pb[0] = __floats2bfloat162_rn(o0, o1);
      pb[1] = __floats2bfloat162_rn(o2, o3);
      reinterpret_cast<uint2*>(out + obase)[lane] = packed;
    } else {
      const size_t sidx =
          (static_cast<size_t>(mi) * num_q_heads + h) * max_splits + split_id;
      if (lane == 0) {
        split_m[sidx] = g_m;
        split_l[sidx] = g_l;
      }
      reinterpret_cast<float4*>(split_acc + sidx * kHeadDim)[lane] = val;
    }
  }

  if constexpr (!kSingleSplit && kFusedCombine) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const int cidx = mi * num_groups + group_global;
      const int done = atomicAdd(&split_counters[cidx], 1) + 1;
      s_is_last = (done == num_splits);
      if (done == num_splits) split_counters[cidx] = 0;
    }
    __syncthreads();
    if (s_is_last) {
      float* sw_all = reinterpret_cast<float*>(s_kv_fp8);
      for (int g = warp_id; g < active_g; g += kWarps) {
        reduce_splits_for_head_warp(
            q_head_base + g, mi, lane, split_m, split_l, split_acc, sinks,
            gate_raw, out, num_q_heads, num_splits, max_splits,
            sw_all + warp_id * 64);
      }
    }
  }
}

__global__ void paged_attention_stage2_reduce_kernel(
    const float* __restrict__ split_m, const float* __restrict__ split_l,
    const float* __restrict__ split_acc, const dev_bf16* __restrict__ sinks,
    const dev_bf16* __restrict__ gate_raw, dev_bf16* __restrict__ out,
    int num_q_heads, int num_splits, int max_splits) {
  __shared__ float sw[64];
  reduce_splits_for_head_warp(blockIdx.x, blockIdx.y, threadIdx.x, split_m,
                              split_l, split_acc, sinks, gate_raw, out,
                              num_q_heads, num_splits, max_splits, sw);
}

template <bool kFp8Kv, int kGqaTile, bool kHasRelBias>
void dispatch_stage1(const PagedAttentionParams& p, int groups_per_kv,
                     int num_splits, cudaStream_t stream) {
  constexpr int kWarps = PA_WARPS;
  constexpr int kThreads = kWarps * 32;
  const dim3 grid(p.num_kv_heads * groups_per_kv, num_splits, p.m);
  const bool use_fused =
      (PA_FUSED_COMBINE != 0) && (p.workspace.split_counters != nullptr);

  if constexpr (!kFp8Kv) {
    constexpr int kMinCtas = PA_BF16_MIN_CTAS;
    if (num_splits == 1) {
      paged_attention_mma_bf16_kernel<kGqaTile, kHasRelBias, true, false,
                                      kWarps, kMinCtas>
          <<<grid, kThreads, 0, stream>>>(
              p.q, p.kv_data, p.block_table, p.rel_s, p.rel_proj_t, p.sinks,
              p.gate_raw, nullptr, nullptr, nullptr, nullptr, p.out, p.slot_idx,
              p.num_slots, p.num_q_heads, p.num_kv_heads, groups_per_kv,
              p.block_size, p.start_pos, p.d_pos, p.swa_window, p.rel_extent, 1,
              1);
    } else if (use_fused) {
      paged_attention_mma_bf16_kernel<kGqaTile, kHasRelBias, false, true,
                                      kWarps, kMinCtas>
          <<<grid, kThreads, 0, stream>>>(
              p.q, p.kv_data, p.block_table, p.rel_s, p.rel_proj_t, p.sinks,
              p.gate_raw, p.workspace.split_m, p.workspace.split_l,
              p.workspace.split_acc, p.workspace.split_counters, p.out,
              p.slot_idx, p.num_slots, p.num_q_heads, p.num_kv_heads,
              groups_per_kv, p.block_size, p.start_pos, p.d_pos, p.swa_window,
              p.rel_extent, num_splits, p.workspace.max_splits);
    } else {
      paged_attention_mma_bf16_kernel<kGqaTile, kHasRelBias, false, false,
                                      kWarps, kMinCtas>
          <<<grid, kThreads, 0, stream>>>(
              p.q, p.kv_data, p.block_table, p.rel_s, p.rel_proj_t, p.sinks,
              p.gate_raw, p.workspace.split_m, p.workspace.split_l,
              p.workspace.split_acc, nullptr, p.out, p.slot_idx, p.num_slots,
              p.num_q_heads, p.num_kv_heads, groups_per_kv, p.block_size,
              p.start_pos, p.d_pos, p.swa_window, p.rel_extent, num_splits,
              p.workspace.max_splits);
      const dim3 rgrid(p.num_q_heads, p.m);
      paged_attention_stage2_reduce_kernel<<<rgrid, 32, 0, stream>>>(
          p.workspace.split_m, p.workspace.split_l, p.workspace.split_acc,
          p.sinks, p.gate_raw, p.out, p.num_q_heads, num_splits,
          p.workspace.max_splits);
    }
  } else {
    constexpr int kFp8Warps = PA_FP8_WARPS;
    constexpr int kFp8Threads = kFp8Warps * 32;
    constexpr int kMinCtas = PA_FP8_MIN_CTAS;
    if (num_splits == 1) {
      paged_attention_mma_fp8_kernel<kGqaTile, kHasRelBias, true, false,
                                     kFp8Warps, kMinCtas>
          <<<grid, kFp8Threads, 0, stream>>>(
              p.q, p.kv_data, p.kv_scales, p.block_table, p.rel_s, p.rel_proj_t,
              p.sinks, p.gate_raw, nullptr, nullptr, nullptr, nullptr, p.out,
              p.slot_idx, p.num_slots, p.num_q_heads, p.num_kv_heads,
              groups_per_kv, p.block_size, p.start_pos, p.d_pos, p.swa_window,
              p.rel_extent, 1, 1);
    } else if (use_fused) {
      paged_attention_mma_fp8_kernel<kGqaTile, kHasRelBias, false, true,
                                     kFp8Warps, kMinCtas>
          <<<grid, kFp8Threads, 0, stream>>>(
              p.q, p.kv_data, p.kv_scales, p.block_table, p.rel_s, p.rel_proj_t,
              p.sinks, p.gate_raw, p.workspace.split_m, p.workspace.split_l,
              p.workspace.split_acc, p.workspace.split_counters, p.out,
              p.slot_idx, p.num_slots, p.num_q_heads, p.num_kv_heads,
              groups_per_kv, p.block_size, p.start_pos, p.d_pos, p.swa_window,
              p.rel_extent, num_splits, p.workspace.max_splits);
    } else {
      paged_attention_mma_fp8_kernel<kGqaTile, kHasRelBias, false, false,
                                     kFp8Warps, kMinCtas>
          <<<grid, kFp8Threads, 0, stream>>>(
              p.q, p.kv_data, p.kv_scales, p.block_table, p.rel_s, p.rel_proj_t,
              p.sinks, p.gate_raw, p.workspace.split_m, p.workspace.split_l,
              p.workspace.split_acc, nullptr, p.out, p.slot_idx, p.num_slots,
              p.num_q_heads, p.num_kv_heads, groups_per_kv, p.block_size,
              p.start_pos, p.d_pos, p.swa_window, p.rel_extent, num_splits,
              p.workspace.max_splits);
      const dim3 rgrid(p.num_q_heads, p.m);
      paged_attention_stage2_reduce_kernel<<<rgrid, 32, 0, stream>>>(
          p.workspace.split_m, p.workspace.split_l, p.workspace.split_acc,
          p.sinks, p.gate_raw, p.out, p.num_q_heads, num_splits,
          p.workspace.max_splits);
    }
  }
}

template <bool kFp8Kv, int kGqaTile>
void dispatch_relbias(const PagedAttentionParams& p, int groups_per_kv,
                      int num_splits, cudaStream_t stream) {
  const bool has_rel =
      (p.rel_s != nullptr && p.rel_proj_t != nullptr && p.rel_extent > 0);
  if (has_rel) {
    dispatch_stage1<kFp8Kv, kGqaTile, true>(p, groups_per_kv, num_splits,
                                            stream);
  } else {
    dispatch_stage1<kFp8Kv, kGqaTile, false>(p, groups_per_kv, num_splits,
                                             stream);
  }
}

template <bool kFp8Kv>
void dispatch_gqa_tile(const PagedAttentionParams& p, int num_splits,
                       cudaStream_t stream) {
  const int gqa_ratio = p.num_q_heads / p.num_kv_heads;
  if (gqa_ratio == 3) {
    dispatch_relbias<kFp8Kv, 3>(p, 1, num_splits, stream);
  } else if (gqa_ratio % 4 == 0) {
    dispatch_relbias<kFp8Kv, 4>(p, gqa_ratio / 4, num_splits, stream);
  } else if (gqa_ratio % 3 == 0) {
    dispatch_relbias<kFp8Kv, 3>(p, gqa_ratio / 3, num_splits, stream);
  } else if (gqa_ratio % 2 == 0) {
    dispatch_relbias<kFp8Kv, 2>(p, gqa_ratio / 2, num_splits, stream);
  } else {
    dispatch_relbias<kFp8Kv, 1>(p, gqa_ratio, num_splits, stream);
  }
}

}  // namespace

// ---- PagedAttentionScratch Implementation ----------------------------------

PagedAttentionScratch::PagedAttentionScratch(int max_m, int max_q_heads,
                                             int max_splits, int head_dim) {
  if (max_m <= 0 || max_q_heads <= 0 || max_splits <= 0 || head_dim <= 0) {
    throw std::invalid_argument("PagedAttentionScratch dimensions must be > 0");
  }
  if (max_splits > 64) {
    throw std::invalid_argument("PagedAttentionScratch max_splits must be <= 64");
  }
  ws_.max_m = max_m;
  ws_.max_q_heads = max_q_heads;
  ws_.max_splits = max_splits;
  ws_.head_dim = head_dim;

  const size_t n_ml =
      static_cast<size_t>(max_m) * max_q_heads * max_splits;
  const size_t n_cnt = static_cast<size_t>(max_m) * max_q_heads;
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_m, n_ml * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_l, n_ml * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_acc, n_ml * head_dim * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_counters, n_cnt * sizeof(int)));
  PA_CUDA_CHECK(cudaMemset(ws_.split_counters, 0, n_cnt * sizeof(int)));
}

PagedAttentionScratch::~PagedAttentionScratch() { release(); }

PagedAttentionScratch::PagedAttentionScratch(
    PagedAttentionScratch&& other) noexcept
    : ws_(other.ws_) {
  other.ws_ = {};
}

PagedAttentionScratch& PagedAttentionScratch::operator=(
    PagedAttentionScratch&& other) noexcept {
  if (this != &other) {
    release();
    ws_ = other.ws_;
    other.ws_ = {};
  }
  return *this;
}

void PagedAttentionScratch::release() noexcept {
  if (ws_.split_m) cudaFree(ws_.split_m);
  if (ws_.split_l) cudaFree(ws_.split_l);
  if (ws_.split_acc) cudaFree(ws_.split_acc);
  if (ws_.split_counters) cudaFree(ws_.split_counters);
  ws_ = {};
}

// ---- Public Launch Functions -----------------------------------------------

void launch_paged_kv_append(const dev_bf16* k, const dev_bf16* v, void* kv_data,
                            float* kv_scales, const int32_t* block_table,
                            int slot_idx, int num_slots, int kv_heads,
                            int head_dim, int block_size, int m, int start_pos,
                            const int* d_pos, bool fp8_kv, cudaStream_t stream) {
  if (head_dim != 128) {
    throw std::invalid_argument(
        "launch_paged_kv_append currently requires head_dim == 128");
  }
  if (fp8_kv && kv_scales == nullptr) {
    throw std::invalid_argument(
        "launch_paged_kv_append: fp8_kv=true requires non-null kv_scales");
  }
  const dim3 grid(kv_heads, m, 2);
  if (fp8_kv) {
    paged_kv_append_d128_kernel<true><<<grid, 32, 0, stream>>>(
        k, v, kv_data, kv_scales, block_table, slot_idx, num_slots, kv_heads,
        block_size, start_pos, d_pos);
  } else {
    paged_kv_append_d128_kernel<false><<<grid, 32, 0, stream>>>(
        k, v, kv_data, kv_scales, block_table, slot_idx, num_slots, kv_heads,
        block_size, start_pos, d_pos);
  }
}

void launch_paged_attention(const PagedAttentionParams& params,
                            cudaStream_t stream) {
  if (params.head_dim != 128) {
    throw std::invalid_argument(
        "launch_paged_attention currently requires head_dim == 128");
  }
  if (params.num_q_heads % params.num_kv_heads != 0) {
    throw std::invalid_argument(
        "launch_paged_attention requires num_q_heads % num_kv_heads == 0");
  }
  if (params.fp8_kv && params.kv_scales == nullptr) {
    throw std::invalid_argument(
        "launch_paged_attention: fp8_kv=true requires non-null kv_scales");
  }

  int num_splits = params.num_splits;
  if (num_splits <= 0) {
    if (params.d_pos != nullptr) {
      num_splits = std::min(std::max(1, params.workspace.max_splits), 16);
    } else {
      const int eff_len = (params.swa_window > 0)
                              ? std::min(params.start_pos + params.m,
                                         params.swa_window)
                              : (params.start_pos + params.m);
      const int tiles16 = (eff_len + 15) / 16;
      if (tiles16 <= 2 || params.workspace.max_splits <= 1 ||
          params.workspace.split_acc == nullptr) {
        num_splits = 1;
      } else {
        const int gqa_ratio = params.num_q_heads / params.num_kv_heads;
        const int tile = (gqa_ratio == 3) ? 3
                         : (gqa_ratio % 4 == 0) ? 4
                         : (gqa_ratio % 3 == 0) ? 3
                         : (gqa_ratio % 2 == 0) ? 2 : 1;
        const int groups = params.num_kv_heads * (gqa_ratio / tile);
        int want = 1;
        if (eff_len <= 256) {
          want = PA_SPLIT_SMALL;
        } else if (eff_len <= 1536) {
          want = (PA_SPLIT_1K * 8 + groups * params.m - 1) / (groups * params.m);
        } else if (eff_len <= 5120) {
          const int s4k = params.fp8_kv ? PA_FP8_SPLIT_4K : PA_SPLIT_4K;
          want = (s4k * 8 + groups * params.m - 1) / (groups * params.m);
        } else {
          const int s8k = params.fp8_kv ? PA_FP8_SPLIT_8K : PA_SPLIT_8K;
          want = (s8k * 8 + groups * params.m - 1) / (groups * params.m);
        }
        num_splits = std::clamp(want, 1,
                                std::min(tiles16, params.workspace.max_splits));
      }
    }
  }
  if (num_splits > 1) {
    if (params.workspace.split_m == nullptr ||
        params.workspace.split_l == nullptr ||
        params.workspace.split_acc == nullptr) {
      throw std::invalid_argument(
          "launch_paged_attention: num_splits > 1 requires valid workspace");
    }
    num_splits = std::min(num_splits, params.workspace.max_splits);
    if (params.m > params.workspace.max_m ||
        params.num_q_heads > params.workspace.max_q_heads) {
      throw std::invalid_argument(
          "launch_paged_attention: m or num_q_heads exceeds workspace bounds");
    }
  }

  if (params.fp8_kv) {
    dispatch_gqa_tile<true>(params, num_splits, stream);
  } else {
    dispatch_gqa_tile<false>(params, num_splits, stream);
  }
}

}  // namespace umminfer::kv_cache
