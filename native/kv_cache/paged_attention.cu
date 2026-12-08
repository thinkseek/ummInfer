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

namespace umminfer::kv_cache {

namespace {

#define PA_CUDA_CHECK(expr)                                          \
  do {                                                               \
    cudaError_t err__ = (expr);                                      \
    if (err__ != cudaSuccess) {                                      \
      throw std::runtime_error(std::string("PagedAttn CUDA error: ") + \
                               cudaGetErrorString(err__) + " @ " +   \
                               __FILE__ + ":" +                      \
                               std::to_string(__LINE__));            \
    }                                                                \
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

// ---- Paged KV Append Kernels (BF16 & FP8 E4M3) -----------------------------

// Grid: (kv_heads, m, 2) where blockIdx.z == 0 is K, 1 is V.
// Block: 32 threads (1 warp copies/quantizes 128 elements = 4 elems/lane).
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

// ---- Hopper SM90 GQA-Grouped Split-KV PagedAttention Stage 1 ---------------

// Grid: (num_kv_heads * groups_per_kv, num_splits, m)
// Block: 256 threads (8 warps, each lane owns 4 dims of D=128).
// Each CTA loads K and V pages ONCE from HBM3 and computes dot products +
// online softmax simultaneously for `kGqaTile` Q heads sharing the same KV head!
// For full pages (block_size == 16), each of the 8 warps processes 2 tokens
// (t0 = warp_id, t1 = warp_id + 8) with 4 back-to-back HBM3 loads (K0,V0,K1,V1)
// in flight per warp to saturate Hopper SM90 HBM3 bandwidth!
template <bool kFp8Kv, int kGqaTile, bool kHasRelBias, bool kSingleSplit>
__global__ __launch_bounds__(256, 3) void paged_attention_stage1_kernel(
    const dev_bf16* __restrict__ q, const void* __restrict__ kv_data,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ block_table,
    const dev_bf16* __restrict__ rel_s,
    const dev_bf16* __restrict__ rel_proj_t,
    const dev_bf16* __restrict__ sinks,
    const dev_bf16* __restrict__ gate_raw,
    float* __restrict__ split_m, float* __restrict__ split_l,
    float* __restrict__ split_acc, dev_bf16* __restrict__ out,
    int slot_idx, int num_slots, int num_q_heads, int num_kv_heads,
    int groups_per_kv, int block_size, int start_pos,
    const int* __restrict__ d_pos, int swa_window, int rel_extent,
    int num_splits, int max_splits) {
  constexpr int kHeadDim = 128;
  constexpr int kWarps = 8;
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

  const int q_pos = (d_pos != nullptr) ? ((*d_pos) + mi) : (start_pos + mi);
  const int kv_start = (swa_window > 0) ? max(0, q_pos - swa_window + 1) : 0;
  const int kv_end = q_pos;  // inclusive
  const int kv_len = kv_end - kv_start + 1;

  // Partition [kv_start .. kv_end] across `num_splits`, aligned to page size
  // whenever multiple pages exist so each split owns whole contiguous pages.
  int s_begin = kv_start;
  int s_end = kv_end + 1;  // exclusive
  if constexpr (!kSingleSplit) {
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
      const int toks_per_split = (kv_len + num_splits - 1) / num_splits;
      s_begin = kv_start + split_id * toks_per_split;
      s_end = min(kv_end + 1, s_begin + toks_per_split);
    }
  }

  // Fast exit for empty splits (essential for CUDA-Graph fixed num_splits!).
  if (s_begin >= s_end) {
    if constexpr (!kSingleSplit) {
      if (threadIdx.x < active_g) {
        const int h = q_head_base + threadIdx.x;
        const size_t idx =
            (static_cast<size_t>(mi) * num_q_heads + h) * max_splits + split_id;
        split_m[idx] = -FLT_MAX;
        split_l[idx] = 0.0f;
      }
    }
    return;
  }

  const float scale = rsqrtf(static_cast<float>(kHeadDim));

  // Load Q for all `active_g` heads into registers (4 dims per lane),
  // pre-scaled by `1/sqrt(head_dim)` so the inner loop needs zero scale FMAs!
  // For FP8 KV, keep pre-scaled Q in compact `__half2` (half the registers +
  // native SM90 `__hfma2` dot product directly against FP8->FP16 hardware cvt!).
  float2 q01[kGqaTile];
  float2 q23[kGqaTile];
  __half2 qh01[kGqaTile];
  __half2 qh23[kGqaTile];
  #pragma unroll
  for (int g = 0; g < kGqaTile; ++g) {
    if (g < active_g) {
      const dev_bf16* q_ptr =
          q + (static_cast<size_t>(mi) * num_q_heads + (q_head_base + g)) *
                  kHeadDim;
      const uint2 qv = reinterpret_cast<const uint2*>(q_ptr)[lane];
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      float2 f01 = __bfloat1622float2(qb[0]);
      float2 f23 = __bfloat1622float2(qb[1]);
      f01.x *= scale;
      f01.y *= scale;
      f23.x *= scale;
      f23.y *= scale;
      if constexpr (kFp8Kv) {
        qh01[g] = __float22half2_rn(f01);
        qh23[g] = __float22half2_rn(f23);
        q01[g] = f01;
        q23[g] = f23;
      } else {
        q01[g] = f01;
        q23[g] = f23;
        qh01[g] = __float2half2_rn(0.0f);
        qh23[g] = __float2half2_rn(0.0f);
      }
    } else {
      q01[g] = make_float2(0.0f, 0.0f);
      q23[g] = make_float2(0.0f, 0.0f);
      qh01[g] = __float2half2_rn(0.0f);
      qh23[g] = __float2half2_rn(0.0f);
    }
  }

  __shared__ float s_rel[kGqaTile][kRelDim];
  if constexpr (kHasRelBias) {
    if (threadIdx.x < active_g * kRelDim) {
      const int g = threadIdx.x / kRelDim;
      const int r = threadIdx.x - g * kRelDim;
      s_rel[g][r] = bf_to_f(
          rel_s[(static_cast<size_t>(mi) * num_q_heads + (q_head_base + g)) *
                    kRelDim +
                r]);
    }
    __syncthreads();
  }

  float m_w[kGqaTile];
  float l_w[kGqaTile];
  float a0[kGqaTile], a1[kGqaTile], a2[kGqaTile], a3[kGqaTile];
  #pragma unroll
  for (int g = 0; g < kGqaTile; ++g) {
    m_w[g] = -FLT_MAX;
    l_w[g] = 0.0f;
    a0[g] = 0.0f;
    a1[g] = 0.0f;
    a2[g] = 0.0f;
    a3[g] = 0.0f;
  }

  // Precompute constant strides into [num_l1_blocks, num_slots, 2, block_size, kv_heads, head_dim].
  const size_t s_page_stride =
      static_cast<size_t>(num_slots) * 2u * block_size * num_kv_heads;
  const size_t s_slot_stride =
      static_cast<size_t>(2u) * block_size * num_kv_heads;
  const size_t s_plane_stride = static_cast<size_t>(block_size) * num_kv_heads;
  const size_t slot_off_vecs = static_cast<size_t>(slot_idx) * s_slot_stride;

  const int blk_first = s_begin / block_size;
  const int blk_last = (s_end - 1) / block_size;

  for (int lb = blk_first; lb <= blk_last; ++lb) {
    const int32_t phys_blk = block_table[lb];
    const size_t blk_k_vec_base =
        static_cast<size_t>(phys_blk) * s_page_stride + slot_off_vecs + kv_h;
    const size_t blk_v_vec_base = blk_k_vec_base + s_plane_stride;

    const int t_lo = max(0, s_begin - lb * block_size);
    const int t_hi = min(block_size, s_end - lb * block_size);

    // Fast path for full 16-token page: 8 warps x 2 tokens = 16 tokens,
    // issuing ALL 4 loads (K0, V0, K1, V1) up front in compact raw registers
    // and unpacking lazily to minimize register pressure (maximizing SM90 occupancy!).
    if (t_lo == 0 && t_hi == 16 && block_size == 16) {
      const int t0 = warp_id;
      const int t1 = warp_id + 8;
      const size_t k_vec0 =
          blk_k_vec_base + static_cast<size_t>(t0) * num_kv_heads;
      const size_t v_vec0 =
          blk_v_vec_base + static_cast<size_t>(t0) * num_kv_heads;
      const size_t k_vec1 =
          blk_k_vec_base + static_cast<size_t>(t1) * num_kv_heads;
      const size_t v_vec1 =
          blk_v_vec_base + static_cast<size_t>(t1) * num_kv_heads;

      float rproj0 = 0.0f, rproj1 = 0.0f;
      bool vrel0 = false, vrel1 = false;
      if constexpr (kHasRelBias) {
        const int d0 = q_pos - (lb * 16 + t0);
        const int d1 = q_pos - (lb * 16 + t1);
        if (d0 >= 0 && d0 < rel_extent) {
          vrel0 = true;
          if (lane < kRelDim) rproj0 = bf_to_f(rel_proj_t[d0 * kRelDim + lane]);
        }
        if (d1 >= 0 && d1 < rel_extent) {
          vrel1 = true;
          if (lane < kRelDim) rproj1 = bf_to_f(rel_proj_t[d1 * kRelDim + lane]);
        }
      }

      if constexpr (!kFp8Kv) {
        const auto* base_bf = reinterpret_cast<const dev_bf16*>(kv_data);
        const uint2 rk0 =
            reinterpret_cast<const uint2*>(base_bf + k_vec0 * kHeadDim)[lane];
        const uint2 rk1 =
            reinterpret_cast<const uint2*>(base_bf + k_vec1 * kHeadDim)[lane];
        const uint2 rv0 =
            reinterpret_cast<const uint2*>(base_bf + v_vec0 * kHeadDim)[lane];
        const uint2 rv1 =
            reinterpret_cast<const uint2*>(base_bf + v_vec1 * kHeadDim)[lane];

        // Compute scores for both tokens first while rv0/rv1 stay in 4 raw regs!
        const auto* kb0 = reinterpret_cast<const __nv_bfloat162*>(&rk0);
        const float2 k0_01 = __bfloat1622float2(kb0[0]);
        const float2 k0_23 = __bfloat1622float2(kb0[1]);
        const auto* kb1 = reinterpret_cast<const __nv_bfloat162*>(&rk1);
        const float2 k1_01 = __bfloat1622float2(kb1[0]);
        const float2 k1_23 = __bfloat1622float2(kb1[1]);

        float sc0_arr[kGqaTile];
        float sc1_arr[kGqaTile];
        #pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
          if (g < active_g) {
            float d0 = q01[g].x * k0_01.x + q01[g].y * k0_01.y +
                       q23[g].x * k0_23.x + q23[g].y * k0_23.y;
            float d1 = q01[g].x * k1_01.x + q01[g].y * k1_01.y +
                       q23[g].x * k1_23.x + q23[g].y * k1_23.y;
            float s0 = warp_sum(d0);
            float s1 = warp_sum(d1);
            if constexpr (kHasRelBias) {
              if (vrel0) {
                float rd0 = (lane < kRelDim) ? (s_rel[g][lane] * rproj0) : 0.0f;
                s0 += warp_sum(rd0);
              }
              if (vrel1) {
                float rd1 = (lane < kRelDim) ? (s_rel[g][lane] * rproj1) : 0.0f;
                s1 += warp_sum(rd1);
              }
            }
            sc0_arr[g] = s0;
            sc1_arr[g] = s1;
          }
        }

        // Now unpack V0 and V1 (K regs are dead!) and accumulate.
        const auto* vb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
        const float2 v0_01 = __bfloat1622float2(vb0[0]);
        const float2 v0_23 = __bfloat1622float2(vb0[1]);
        const auto* vb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
        const float2 v1_01 = __bfloat1622float2(vb1[0]);
        const float2 v1_23 = __bfloat1622float2(vb1[1]);

        #pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
          if (g < active_g) {
            const float new_m = fmaxf(m_w[g], fmaxf(sc0_arr[g], sc1_arr[g]));
            const float exp_old =
                (m_w[g] == -FLT_MAX) ? 0.0f : expf(m_w[g] - new_m);
            const float e0 = expf(sc0_arr[g] - new_m);
            const float e1 = expf(sc1_arr[g] - new_m);
            l_w[g] = l_w[g] * exp_old + e0 + e1;
            m_w[g] = new_m;

            a0[g] = a0[g] * exp_old + e0 * v0_01.x + e1 * v1_01.x;
            a1[g] = a1[g] * exp_old + e0 * v0_01.y + e1 * v1_01.y;
            a2[g] = a2[g] * exp_old + e0 * v0_23.x + e1 * v1_23.x;
            a3[g] = a3[g] * exp_old + e0 * v0_23.y + e1 * v1_23.y;
          }
        }
      } else {
        const auto* base_u8 = reinterpret_cast<const uint8_t*>(kv_data);
        const uint32_t rk0 =
            reinterpret_cast<const uint32_t*>(base_u8 + k_vec0 * kHeadDim)[lane];
        const uint32_t rk1 =
            reinterpret_cast<const uint32_t*>(base_u8 + k_vec1 * kHeadDim)[lane];
        const uint32_t rv0 =
            reinterpret_cast<const uint32_t*>(base_u8 + v_vec0 * kHeadDim)[lane];
        const uint32_t rv1 =
            reinterpret_cast<const uint32_t*>(base_u8 + v_vec1 * kHeadDim)[lane];
        const float ks0 = __ldg(&kv_scales[k_vec0]);
        const float ks1 = __ldg(&kv_scales[k_vec1]);
        const float vs0 = __ldg(&kv_scales[v_vec0]);
        const float vs1 = __ldg(&kv_scales[v_vec1]);

        const __half2 k0_h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rk0 & 0xFFFFu), __NV_E4M3));
        const __half2 k0_h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rk0 >> 16), __NV_E4M3));
        const __half2 k1_h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rk1 & 0xFFFFu), __NV_E4M3));
        const __half2 k1_h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rk1 >> 16), __NV_E4M3));

        float sc0_arr[kGqaTile];
        float sc1_arr[kGqaTile];
        #pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
          if (g < active_g) {
            const __half2 p0 =
                __hfma2(qh01[g], k0_h01, __hmul2(qh23[g], k0_h23));
            const __half2 p1 =
                __hfma2(qh01[g], k1_h01, __hmul2(qh23[g], k1_h23));
            const float2 f0 = __half22float2(p0);
            const float2 f1 = __half22float2(p1);
            float s0 = warp_sum(f0.x + f0.y) * ks0;
            float s1 = warp_sum(f1.x + f1.y) * ks1;
            if constexpr (kHasRelBias) {
              if (vrel0) {
                float rd0 = (lane < kRelDim) ? (s_rel[g][lane] * rproj0) : 0.0f;
                s0 += warp_sum(rd0);
              }
              if (vrel1) {
                float rd1 = (lane < kRelDim) ? (s_rel[g][lane] * rproj1) : 0.0f;
                s1 += warp_sum(rd1);
              }
            }
            sc0_arr[g] = s0;
            sc1_arr[g] = s1;
          }
        }

        // Unpack V0 and V1 lazily after K registers are dead!
        const float2 v0_01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rv0 & 0xFFFFu), __NV_E4M3)));
        const float2 v0_23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rv0 >> 16), __NV_E4M3)));
        const float2 v1_01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rv1 & 0xFFFFu), __NV_E4M3)));
        const float2 v1_23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(rv1 >> 16), __NV_E4M3)));

        #pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
          if (g < active_g) {
            const float new_m = fmaxf(m_w[g], fmaxf(sc0_arr[g], sc1_arr[g]));
            const float exp_old =
                (m_w[g] == -FLT_MAX) ? 0.0f : expf(m_w[g] - new_m);
            const float e0 = expf(sc0_arr[g] - new_m);
            const float e1 = expf(sc1_arr[g] - new_m);
            l_w[g] = l_w[g] * exp_old + e0 + e1;
            m_w[g] = new_m;

            const float w0 = e0 * vs0;
            const float w1 = e1 * vs1;
            a0[g] = a0[g] * exp_old + w0 * v0_01.x + w1 * v1_01.x;
            a1[g] = a1[g] * exp_old + w0 * v0_01.y + w1 * v1_01.y;
            a2[g] = a2[g] * exp_old + w0 * v0_23.x + w1 * v1_23.x;
            a3[g] = a3[g] * exp_old + w0 * v0_23.y + w1 * v1_23.y;
          }
        }
      }
      continue;
    }

    for (int t = t_lo + warp_id; t < t_hi; t += kWarps) {
      const size_t k_vec =
          blk_k_vec_base + static_cast<size_t>(t) * num_kv_heads;
      const size_t v_vec =
          blk_v_vec_base + static_cast<size_t>(t) * num_kv_heads;

      // Load K vector ONCE for all `kGqaTile` Q heads.
      float2 k01, k23;
      float k_scale = 1.0f;
      if constexpr (!kFp8Kv) {
        const auto* k_ptr =
            reinterpret_cast<const dev_bf16*>(kv_data) + k_vec * kHeadDim;
        const uint2 kv = reinterpret_cast<const uint2*>(k_ptr)[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        k01 = __bfloat1622float2(kb[0]);
        k23 = __bfloat1622float2(kb[1]);
      } else {
        const auto* k_ptr =
            reinterpret_cast<const uint8_t*>(kv_data) + k_vec * kHeadDim;
        const uint32_t raw4 = reinterpret_cast<const uint32_t*>(k_ptr)[lane];
        const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(raw4 & 0xFFFFu), __NV_E4M3));
        const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(raw4 >> 16), __NV_E4M3));
        k01 = __half22float2(h01);
        k23 = __half22float2(h23);
        k_scale = kv_scales[k_vec];
      }

      // Optional coalesced RelBias vector load (16 BF16 = 32B = 1 sector).
      float rproj_val = 0.0f;
      bool valid_rel = false;
      if constexpr (kHasRelBias) {
        const int kp = lb * block_size + t;
        const int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
          valid_rel = true;
          if (lane < kRelDim) {
            rproj_val = bf_to_f(rel_proj_t[dist * kRelDim + lane]);
          }
        }
      }

      // Load V vector ONCE for all `kGqaTile` Q heads.
      float2 v01, v23;
      float v_scale = 1.0f;
      if constexpr (!kFp8Kv) {
        const auto* v_ptr =
            reinterpret_cast<const dev_bf16*>(kv_data) + v_vec * kHeadDim;
        const uint2 vv = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        v01 = __bfloat1622float2(vb[0]);
        v23 = __bfloat1622float2(vb[1]);
      } else {
        const auto* v_ptr =
            reinterpret_cast<const uint8_t*>(kv_data) + v_vec * kHeadDim;
        const uint32_t raw4 = reinterpret_cast<const uint32_t*>(v_ptr)[lane];
        const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(raw4 & 0xFFFFu), __NV_E4M3));
        const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<uint16_t>(raw4 >> 16), __NV_E4M3));
        v01 = __half22float2(h01);
        v23 = __half22float2(h23);
        v_scale = kv_scales[v_vec];
      }

      const float k_factor = k_scale;

      // Update online softmax + V accumulation for each Q head in the GQA tile.
      #pragma unroll
      for (int g = 0; g < kGqaTile; ++g) {
        if (g < active_g) {
          float dot = q01[g].x * k01.x + q01[g].y * k01.y +
                      q23[g].x * k23.x + q23[g].y * k23.y;
          dot = warp_sum(dot);
          float score = dot * k_factor;

          if constexpr (kHasRelBias) {
            if (valid_rel) {
              float rd = (lane < kRelDim) ? (s_rel[g][lane] * rproj_val) : 0.0f;
              score += warp_sum(rd);
            }
          }

          const float new_m = fmaxf(m_w[g], score);
          const float exp_old =
              (m_w[g] == -FLT_MAX) ? 0.0f : expf(m_w[g] - new_m);
          const float exp_cur = expf(score - new_m);
          l_w[g] = l_w[g] * exp_old + exp_cur;
          m_w[g] = new_m;

          const float w_v = exp_cur * v_scale;
          a0[g] = a0[g] * exp_old + w_v * v01.x;
          a1[g] = a1[g] * exp_old + w_v * v01.y;
          a2[g] = a2[g] * exp_old + w_v * v23.x;
          a3[g] = a3[g] * exp_old + w_v * v23.y;
        }
      }
    }
  }

  // Merge the 4 warps in SMEM for each Q head in the GQA tile.
  __shared__ float s_m[kWarps][kGqaTile];
  __shared__ float s_l[kWarps][kGqaTile];
  __shared__ float s_acc[kWarps][kGqaTile][kHeadDim];

  #pragma unroll
  for (int g = 0; g < kGqaTile; ++g) {
    if (g < active_g) {
      if (lane == 0) {
        s_m[warp_id][g] = m_w[g];
        s_l[warp_id][g] = l_w[g];
      }
      reinterpret_cast<float4*>(s_acc[warp_id][g])[lane] =
          make_float4(a0[g], a1[g], a2[g], a3[g]);
    }
  }
  __syncthreads();

  // Thread d in [0..127] merges across the 8 warps for each g in [0..active_g-1].
  if (threadIdx.x < kHeadDim) {
    const int d = threadIdx.x;
    #pragma unroll
    for (int g = 0; g < kGqaTile; ++g) {
      if (g < active_g) {
        const int h = q_head_base + g;
        float g_m = -FLT_MAX;
        if constexpr (kSingleSplit) {
          if (sinks != nullptr) {
            g_m = bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]);
          }
        }
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          g_m = fmaxf(g_m, s_m[w][g]);
        }

        float g_l = 0.0f;
        if constexpr (kSingleSplit) {
          if (sinks != nullptr) {
            const float sink_logit =
                bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]);
            g_l = expf(sink_logit - g_m);
          }
        }
        float ws[kWarps];
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          ws[w] = (s_m[w][g] == -FLT_MAX) ? 0.0f : expf(s_m[w][g] - g_m);
          g_l += s_l[w][g] * ws[w];
        }

        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          val += s_acc[w][g][d] * ws[w];
        }

        if constexpr (kSingleSplit) {
          const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
          const size_t oidx =
              (static_cast<size_t>(mi) * num_q_heads + h) * kHeadDim + d;
          float out_f = val * inv_l;
          if (gate_raw != nullptr) {
            const float a_bf = bf_to_f(f_to_bf(out_f));
            const float gv = bf_to_f(gate_raw[oidx]);
            out_f = a_bf / (1.0f + expf(-gv));
          }
          out[oidx] = f_to_bf(out_f);
        } else {
          const size_t sidx =
              (static_cast<size_t>(mi) * num_q_heads + h) * max_splits +
              split_id;
          if (d == 0) {
            split_m[sidx] = g_m;
            split_l[sidx] = g_l;
          }
          split_acc[sidx * kHeadDim + d] = val;
        }
      }
    }
  }
}

// ---- Hopper SM90 Split-KV Stage 2 Reduce Kernel ----------------------------
// Grid: (num_q_heads, m), Block: 128 threads (1 thread per head_dim element).
__global__ void paged_attention_stage2_reduce_kernel(
    const float* __restrict__ split_m, const float* __restrict__ split_l,
    const float* __restrict__ split_acc, const dev_bf16* __restrict__ sinks,
    const dev_bf16* __restrict__ gate_raw, dev_bf16* __restrict__ out,
    int num_q_heads, int num_splits, int max_splits) {
  constexpr int kHeadDim = 128;
  constexpr int kMaxReduceSplits = 64;

  const int h = blockIdx.x;
  const int mi = blockIdx.y;
  const int d = threadIdx.x;

  __shared__ float sm[kMaxReduceSplits];
  __shared__ float sl[kMaxReduceSplits];
  __shared__ float sw[kMaxReduceSplits];
  __shared__ float s_inv_l;

  const size_t base =
      (static_cast<size_t>(mi) * num_q_heads + h) * max_splits;

  if (d < num_splits) {
    sm[d] = split_m[base + d];
    sl[d] = split_l[base + d];
  }
  __syncthreads();

  if (d == 0) {
    float g_m = (sinks != nullptr)
                    ? bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h])
                    : -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
      g_m = fmaxf(g_m, sm[s]);
    }
    float g_l =
        (sinks != nullptr)
            ? expf(bf_to_f(sinks[static_cast<size_t>(mi) * num_q_heads + h]) -
                   g_m)
            : 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float w = (sm[s] == -FLT_MAX) ? 0.0f : expf(sm[s] - g_m);
      sw[s] = w;
      g_l += sl[s] * w;
    }
    s_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = sw[s];
    if (w != 0.0f) {
      acc += split_acc[(base + s) * kHeadDim + d] * w;
    }
  }

  const size_t oidx =
      (static_cast<size_t>(mi) * num_q_heads + h) * kHeadDim + d;
  float out_f = acc * s_inv_l;
  if (gate_raw != nullptr) {
    const float a_bf = bf_to_f(f_to_bf(out_f));
    const float gv = bf_to_f(gate_raw[oidx]);
    out_f = a_bf / (1.0f + expf(-gv));
  }
  out[oidx] = f_to_bf(out_f);
}

template <bool kFp8Kv, int kGqaTile, bool kHasRelBias>
void dispatch_stage1(const PagedAttentionParams& p, int groups_per_kv,
                     int num_splits, cudaStream_t stream) {
  const dim3 grid(p.num_kv_heads * groups_per_kv, num_splits, p.m);
  constexpr int kThreads = 256;

  if (num_splits == 1) {
    paged_attention_stage1_kernel<kFp8Kv, kGqaTile, kHasRelBias, true>
        <<<grid, kThreads, 0, stream>>>(
            p.q, p.kv_data, p.kv_scales, p.block_table, p.rel_s, p.rel_proj_t,
            p.sinks, p.gate_raw, nullptr, nullptr, nullptr, p.out, p.slot_idx,
            p.num_slots, p.num_q_heads, p.num_kv_heads, groups_per_kv,
            p.block_size, p.start_pos, p.d_pos, p.swa_window, p.rel_extent, 1,
            1);
  } else {
    paged_attention_stage1_kernel<kFp8Kv, kGqaTile, kHasRelBias, false>
        <<<grid, kThreads, 0, stream>>>(
            p.q, p.kv_data, p.kv_scales, p.block_table, p.rel_s, p.rel_proj_t,
            p.sinks, p.gate_raw, p.workspace.split_m, p.workspace.split_l,
            p.workspace.split_acc, p.out, p.slot_idx, p.num_slots,
            p.num_q_heads, p.num_kv_heads, groups_per_kv, p.block_size,
            p.start_pos, p.d_pos, p.swa_window, p.rel_extent, num_splits,
            p.workspace.max_splits);
    const dim3 rgrid(p.num_q_heads, p.m);
    paged_attention_stage2_reduce_kernel<<<rgrid, 128, 0, stream>>>(
        p.workspace.split_m, p.workspace.split_l, p.workspace.split_acc,
        p.sinks, p.gate_raw, p.out, p.num_q_heads, num_splits,
        p.workspace.max_splits);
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
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_m, n_ml * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_l, n_ml * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ws_.split_acc, n_ml * head_dim * sizeof(float)));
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

  // Choose Split-KV count.
  int num_splits = params.num_splits;
  if (num_splits <= 0) {
    if (params.d_pos != nullptr) {
      // Static split count for 100% CUDA-Graph safety.
      num_splits = std::min(std::max(1, params.workspace.max_splits), 16);
    } else {
      const int eff_len = (params.swa_window > 0)
                              ? std::min(params.start_pos + params.m,
                                         params.swa_window)
                              : (params.start_pos + params.m);
      const int pages = (eff_len + params.block_size - 1) / params.block_size;
      if (pages <= 2 || params.workspace.max_splits <= 1 ||
          params.workspace.split_acc == nullptr) {
        num_splits = 1;
      } else {
        const int gqa_ratio = params.num_q_heads / params.num_kv_heads;
        const int tile = (gqa_ratio == 3) ? 3
                         : (gqa_ratio % 4 == 0) ? 4
                         : (gqa_ratio % 2 == 0) ? 2 : 1;
        const int groups = params.num_kv_heads * (gqa_ratio / tile);
        const int target_ctas = (eff_len >= 4096) ? 512 : (eff_len >= 1024 ? 256 : 128);
        int want = (target_ctas + groups * params.m - 1) / (groups * params.m);
        num_splits = std::clamp(want, 1,
                                std::min(pages, params.workspace.max_splits));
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
