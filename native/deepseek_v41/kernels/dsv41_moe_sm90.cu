// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 MXFP4 MoE + Router + Shared Expert implementation.
#include "dsv41_moe_sm90.cuh"
#include "dsv41_dense_fp8_sm90.cuh"
#include "dsv41_humming_moe_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>

namespace umminfer::dsv41::kernels {

namespace {

// ---- Load-time GPU MXFP4 Repack (Humming W4A8 kdiv=32, interleave_mode=2) ---
//
// Single-copy weight format shared identically between:
//   - Prefill (M >= 16): Humming SM90 FP8 WGMMA W4A8 (use_fused_e8m0_scale=1)
//   - Decode (M <= 8) & Fallback: exact lossless FP16 m16n8k16 TensorCore
//
// Per-expert scale shift:
//   s_min_new = clamp(max(s_min_nonzero, s_max - 11), 2, 255)
//   ws2[e]    = 2^(s_min_new - 128)  (IEEE-754 exponent = s_min_new - 1)
//   s_new     = max(s_orig, s_min_new) - s_min_new + 1  in [1..12]
//   Humming fused_dequant produces 2^(s_new - 6) and epilogue_arith applies
//   kExpOffset.x = 6 (x2^6), so 2^(s_new) * ws2[e] == 2^(s_orig - 127) exact!
//   On real DeepSeek-V4.1 weights, max(s_max - s_min) <= 4 <= 11 (0% clamped).

__device__ __forceinline__ uint32_t get_fp4_nibble(const uint8_t* row, int k) {
  const uint8_t b = row[k >> 1];
  return (k & 1) ? static_cast<uint32_t>(b >> 4)
                 : static_cast<uint32_t>(b & 0xFu);
}

__device__ __forceinline__ uint32_t shift_fp4_nibble(uint32_t nib, int delta,
                                                     uint8_t s_orig) {
  if (s_orig == 0u) return 0u;
  if (delta <= 0) return (nib == 8u) ? 0u : nib;
  const uint32_t sign = nib & 8u;
  const uint32_t mag = nib & 7u;
  if (mag == 0u) return 0u;
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = ldexpf(kMag[mag], -delta);
  uint32_t om = 0u;
  if (v >= 5.0f) om = 7u;
  else if (v >= 3.5f) om = 6u;
  else if (v >= 2.5f) om = 5u;
  else if (v >= 1.75f) om = 4u;
  else if (v >= 1.25f) om = 3u;
  else if (v >= 0.75f) om = 2u;
  else if (v >= 0.25f) om = 1u;
  return (om == 0u) ? 0u : (sign | om);
}

__device__ __forceinline__ uint32_t pack_lane_k32_w4a8_fp4(
    const uint8_t* row, int k0, int c, int delta, uint8_t s_orig) {
  const uint32_t v0 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 0), delta, s_orig);
  const uint32_t v1 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 1), delta, s_orig);
  const uint32_t v2 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 2), delta, s_orig);
  const uint32_t v3 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 3), delta, s_orig);
  const uint32_t v4 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 16), delta, s_orig);
  const uint32_t v5 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 17), delta, s_orig);
  const uint32_t v6 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 18), delta, s_orig);
  const uint32_t v7 = shift_fp4_nibble(get_fp4_nibble(row, k0 + 4 * c + 19), delta, s_orig);
  // Humming interleave_mode=2: magnitudes in [0..7], signs in [0,4,1,5,2,6,3,7]
  const uint32_t n0 = (v0 & 7u) | (v0 & 8u);
  const uint32_t n1 = (v1 & 7u) | (v4 & 8u);
  const uint32_t n2 = (v2 & 7u) | (v1 & 8u);
  const uint32_t n3 = (v3 & 7u) | (v5 & 8u);
  const uint32_t n4 = (v4 & 7u) | (v2 & 8u);
  const uint32_t n5 = (v5 & 7u) | (v6 & 8u);
  const uint32_t n6 = (v6 & 7u) | (v3 & 8u);
  const uint32_t n7 = (v7 & 7u) | (v7 & 8u);
  return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) |
         (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
}

__global__ void compute_expert_ws2_w13_kernel(
    const uint8_t* __restrict__ s1, const uint8_t* __restrict__ s3,
    float* __restrict__ ws2_13, size_t n_per_expert, int expert_base,
    int num_experts_batch) {
  const int e_off = blockIdx.x;
  if (e_off >= num_experts_batch) return;
  const uint8_t* p1 = s1 + static_cast<size_t>(e_off) * n_per_expert;
  const uint8_t* p3 = s3 + static_cast<size_t>(e_off) * n_per_expert;
  int lo = 256, hi = 0;
  for (size_t i = threadIdx.x; i < n_per_expert; i += blockDim.x) {
    const int a = static_cast<int>(p1[i]);
    const int b = static_cast<int>(p3[i]);
    if (a > 0) lo = min(lo, a);
    if (b > 0) lo = min(lo, b);
    hi = max(hi, max(a, b));
  }
  __shared__ int sm_lo[8], sm_hi[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  if (lane == 0) {
    sm_lo[warp] = lo;
    sm_hi[warp] = hi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int glo = 256, ghi = 0;
    for (int w = 0; w < 8; ++w) {
      glo = min(glo, sm_lo[w]);
      ghi = max(ghi, sm_hi[w]);
    }
    int s_min_new = (ghi == 0) ? 128 : max(glo, ghi - 11);
    s_min_new = max(2, min(255, s_min_new));
    ws2_13[expert_base + e_off] =
        __uint_as_float(static_cast<uint32_t>(s_min_new - 1) << 23);
  }
}

__global__ void compute_expert_ws2_w2_kernel(
    const uint8_t* __restrict__ s2, float* __restrict__ ws2_2,
    size_t n_per_expert, int expert_base, int num_experts_batch) {
  const int e_off = blockIdx.x;
  if (e_off >= num_experts_batch) return;
  const uint8_t* p2 = s2 + static_cast<size_t>(e_off) * n_per_expert;
  int lo = 256, hi = 0;
  for (size_t i = threadIdx.x; i < n_per_expert; i += blockDim.x) {
    const int a = static_cast<int>(p2[i]);
    if (a > 0) lo = min(lo, a);
    hi = max(hi, a);
  }
  __shared__ int sm_lo[8], sm_hi[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  if (lane == 0) {
    sm_lo[warp] = lo;
    sm_hi[warp] = hi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int glo = 256, ghi = 0;
    for (int w = 0; w < 8; ++w) {
      glo = min(glo, sm_lo[w]);
      ghi = max(ghi, sm_hi[w]);
    }
    int s_min_new = (ghi == 0) ? 128 : max(glo, ghi - 11);
    s_min_new = max(2, min(255, s_min_new));
    ws2_2[expert_base + e_off] =
        __uint_as_float(static_cast<uint32_t>(s_min_new - 1) << 23);
  }
}

// Repacks one expert's w1 (gate) + w3 (up) [inter_loc, hidden/2] and scales
// [inter_loc, hidden/32] into Humming W4A8 layout:
//   w13_tc[e][grp][blk][half_r][lane] (uint4)
//   s13_tc[e][grp][blk][g]            (uint2: .x = half_r 0, .y = half_r 1)
__global__ void repack_mxfp4_w13_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    uint4* __restrict__ w13_tc, uint2* __restrict__ s13_tc,
    const float* __restrict__ ws2_13, int hidden, int inter_loc,
    int expert_base, int num_experts_batch) {
  const int row_blocks = inter_loc / 64;
  const int n_blocks = row_blocks * 2;
  const int k_groups = hidden / 32;
  const int e_off = blockIdx.y;
  if (e_off >= num_experts_batch) return;
  const int e = expert_base + e_off;

  const int idx = blockIdx.x;  // grp * n_blocks + blk
  const int grp = idx / n_blocks;
  const int blk = idx - grp * n_blocks;
  // Contiguous [gate_0..gate_{rb-1}, up_0..up_{rb-1}] layout (100% bit-exact
  // to Humming 0.1.18 W13 layout — zero duplicate weights, zero padding!).
  const int is_up = (blk >= row_blocks) ? 1 : 0;
  const int rb = is_up ? (blk - row_blocks) : blk;

  const int half_r = threadIdx.x >> 5;  // 0 = rows 0..31, 1 = rows 32..63
  const int lane = threadIdx.x & 31;    // 0..31
  const int g = lane >> 2;              // 0..7
  const int c = lane & 3;               // 0..3
  const int k0 = grp * 32;

  const int s_min_new =
      ws2_13 ? (static_cast<int>((__float_as_uint(ws2_13[e]) >> 23) & 0xFFu) + 1)
             : 128;

  const uint8_t* src_w =
      (is_up ? w3 : w1) +
      static_cast<size_t>(e_off) * inter_loc * (hidden / 2);
  const uint8_t* src_s =
      (is_up ? s3 : s1) + static_cast<size_t>(e_off) * inter_loc * k_groups;

  uint32_t q[4];
  uint8_t sb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = rb * 64 + half_r * 32 + i * 8 + g;
    const uint8_t s_orig = src_s[static_cast<size_t>(r) * k_groups + grp];
    const int delta = (s_orig == 0u) ? 0 : (s_min_new - static_cast<int>(s_orig));
    q[i] = pack_lane_k32_w4a8_fp4(
        src_w + static_cast<size_t>(r) * (hidden / 2), k0, c, delta, s_orig);
    sb[i] = (s_orig == 0u)
                ? 1u
                : static_cast<uint8_t>(
                      max(static_cast<int>(s_orig), s_min_new) - s_min_new + 1);
  }
  const size_t dst_tile =
      (static_cast<size_t>(e) * k_groups + grp) * n_blocks + blk;
  w13_tc[(dst_tile * 2 + half_r) * 32 + lane] =
      make_uint4(q[0], q[1], q[2], q[3]);
  if (c == 0) {
    const uint32_t sw = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    reinterpret_cast<uint32_t*>(s13_tc + dst_tile * 8 + g)[half_r] = sw;
  }
}

__global__ void repack_mxfp4_w2_kernel(
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    uint4* __restrict__ w2_tc, uint2* __restrict__ s2_tc,
    const float* __restrict__ ws2_2, int hidden, int inter_loc,
    int expert_base, int num_experts_batch) {
  const int n_blocks = hidden / 64;
  const int k_groups = inter_loc / 32;
  const int e_off = blockIdx.y;
  if (e_off >= num_experts_batch) return;
  const int e = expert_base + e_off;

  const int idx = blockIdx.x;  // grp * n_blocks + rb
  const int grp = idx / n_blocks;
  const int rb = idx - grp * n_blocks;
  const int half_r = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = grp * 32;

  const int s_min_new =
      ws2_2 ? (static_cast<int>((__float_as_uint(ws2_2[e]) >> 23) & 0xFFu) + 1)
            : 128;

  const uint8_t* src_w =
      w2 + static_cast<size_t>(e_off) * hidden * (inter_loc / 2);
  const uint8_t* src_s =
      s2 + static_cast<size_t>(e_off) * hidden * k_groups;

  uint32_t q[4];
  uint8_t sb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = rb * 64 + half_r * 32 + i * 8 + g;
    const uint8_t s_orig = src_s[static_cast<size_t>(r) * k_groups + grp];
    const int delta = (s_orig == 0u) ? 0 : (s_min_new - static_cast<int>(s_orig));
    q[i] = pack_lane_k32_w4a8_fp4(
        src_w + static_cast<size_t>(r) * (inter_loc / 2), k0, c, delta, s_orig);
    sb[i] = (s_orig == 0u)
                ? 1u
                : static_cast<uint8_t>(
                      max(static_cast<int>(s_orig), s_min_new) - s_min_new + 1);
  }
  const size_t dst_tile =
      (static_cast<size_t>(e) * k_groups + grp) * n_blocks + rb;
  w2_tc[(dst_tile * 2 + half_r) * 32 + lane] =
      make_uint4(q[0], q[1], q[2], q[3]);
  if (c == 0) {
    const uint32_t sw = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    reinterpret_cast<uint32_t*>(s2_tc + dst_tile * 8 + g)[half_r] = sw;
  }
}

// ---- Router top-k (sqrtsoftplus + noaux_tc bias + bias_vl) ------------------

__global__ void moe_route_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const float* __restrict__ bias_vl, const uint8_t* __restrict__ is_image,
    int* __restrict__ topk_ids, float* __restrict__ topk_weights, int m,
    int num_experts, int top_k, float routed_scaling) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const int tid = threadIdx.x;
  const bool use_vl = (is_image != nullptr && bias_vl != nullptr &&
                       is_image[t] != 0);
  const float* bptr = use_vl ? bias_vl : bias;
  const float* lrow = logits + static_cast<size_t>(t) * num_experts;

  __shared__ float sm_scores[kBackboneExperts];
  __shared__ float sm_biased[kBackboneExperts];
  pdl_wait();
  for (int e = tid; e < num_experts; e += blockDim.x) {
    const float z = ldg_cg_f32(lrow + e);
    // F.softplus(z, beta=1, threshold=20).sqrt()
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    const float s = sqrtf(fmaxf(sp, 0.0f));
    sm_scores[e] = s;
    sm_biased[e] = s + (bptr ? __ldg(bptr + e) : 0.0f);
  }
  __syncthreads();

  // Exact sequential top-K (K <= 6, E <= 384) via single warp reduction so
  // ties deterministically pick the smallest expert index (matching torch.topk).
  __shared__ int sm_chosen[kBackboneTopK];
  __shared__ float sm_wts[kBackboneTopK];
  if (tid < 32) {
    for (int k = 0; k < top_k; ++k) {
      float best_v = -FLT_MAX;
      int best_e = num_experts;
      for (int e = tid; e < num_experts; e += 32) {
        const float v = sm_biased[e];
        if (v > best_v || (v == best_v && e < best_e)) {
          best_v = v;
          best_e = e;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
        if (ov > best_v || (ov == best_v && oe < best_e)) {
          best_v = ov;
          best_e = oe;
        }
      }
      if (tid == 0) {
        sm_chosen[k] = best_e;
        sm_wts[k] = sm_scores[best_e];
        sm_biased[best_e] = -FLT_MAX;
      }
      __syncwarp();
    }
    if (tid == 0) {
      float sum = 0.0f;
      for (int k = 0; k < top_k; ++k) sum += sm_wts[k];
      const float inv = (top_k > 1) ? (routed_scaling / (sum + 1e-20f))
                                    : routed_scaling;
      for (int k = 0; k < top_k; ++k) {
        topk_ids[t * top_k + k] = sm_chosen[k];
        topk_weights[t * top_k + k] = sm_wts[k] * inv;
      }
    }
  }
}

// ---- Inline 384-expert SMEM union (supports both E=384 and E=128) -----------

constexpr int kUnionWords = 12;  // 12 * 32 = 384 experts

struct Union384 {
  uint32_t bits[kUnionWords];
  int prefix[kUnionWords + 1];
};

__device__ __forceinline__ int build_union_384(
    Union384& u, const int* __restrict__ topk_ids, int slots, int num_experts) {
  if (threadIdx.x < 32) {
    if (threadIdx.x < kUnionWords) u.bits[threadIdx.x] = 0u;
    __syncwarp();
    for (int i = threadIdx.x; i < slots; i += 32) {
      const int e = ldg_cg_s32(topk_ids + i);
      if (static_cast<unsigned>(e) < static_cast<unsigned>(num_experts)) {
        atomicOr(&u.bits[e >> 5], 1u << (e & 31));
      }
    }
    __syncwarp();
    if (threadIdx.x == 0) {
      int s = 0;
#pragma unroll
      for (int w = 0; w < kUnionWords; ++w) {
        u.prefix[w] = s;
        s += __popc(u.bits[w]);
      }
      u.prefix[kUnionWords] = s;
    }
  }
  __syncthreads();
  return u.prefix[kUnionWords];
}

__device__ __forceinline__ int union_expert_384(const Union384& u, int d) {
  int w = 0;
#pragma unroll
  for (int i = 0; i < kUnionWords - 1; ++i) {
    if (u.prefix[w + 1] <= d) ++w;
  }
  uint32_t m = u.bits[w];
  for (int n = d - u.prefix[w]; n > 0; --n) m &= m - 1u;
  return w * 32 + __ffs(m) - 1;
}

__device__ __forceinline__ int union_rank_384(const Union384& u, int e) {
  const int w = e >> 5;
  const uint32_t mask = (1u << (e & 31)) - 1u;
  return u.prefix[w] + __popc(u.bits[w] & mask);
}

// ---- MXFP4 64-row x 32-K group MMA helper (kdiv=32, interleave_mode=2) ------

__device__ __forceinline__ void dequant_e2m1_row_k32(
    uint32_t q_raw, uint32_t& p01, uint32_t& p23, uint32_t& p45,
    uint32_t& p67) {
  const uint32_t q = uninterleave_w4a8_sign(q_raw);
  const uint32_t even = ((q << 1) & 0x0E0E0E0Eu) | ((q << 4) & 0x80808080u);
  const uint32_t odd  = ((q >> 3) & 0x0E0E0E0Eu) | (q & 0x80808080u);
  const uint32_t lo = __byte_perm(even, odd, 0x5140);  // [n0, n1, n2, n3]
  const uint32_t hi = __byte_perm(even, odd, 0x7362);  // [n4, n5, n6, n7]
  p01 = __byte_perm(lo, 0u, 0x1404);
  p23 = __byte_perm(lo, 0u, 0x3424);
  p45 = __byte_perm(hi, 0u, 0x1404);
  p67 = __byte_perm(hi, 0u, 0x3424);
}

// cw0 = rows 0,8,16,24 (x,y,z,w); cw1 = rows 32,40,48,56 (x,y,z,w).
__device__ __forceinline__ void mxfp4_tile_group_m8(
    float (&acc)[4][4], const uint4& cw0, const uint4& cw1, const uint2& x0,
    const uint2& x1, const float4 (&sc)[2]) {
  const uint32_t q_lo[4] = {cw0.x, cw0.z, cw1.x, cw1.z};
  const uint32_t q_hi[4] = {cw0.y, cw0.w, cw1.y, cw1.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t lo01, lo23, lo45, lo67;
    uint32_t hi01, hi23, hi45, hi67;
    dequant_e2m1_row_k32(q_lo[i], lo01, lo23, lo45, lo67);
    dequant_e2m1_row_k32(q_hi[i], hi01, hi23, hi45, hi67);
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t a0[4] = {lo01, hi01, lo23, hi23};
    mma_m16n8k16_f16(t, a0, x0.x, x0.y);
    uint32_t a1[4] = {lo45, hi45, lo67, hi67};
    mma_m16n8k16_f16(t, a1, x1.x, x1.y);
    const float4& s = sc[i >> 1];
    const float lo = (i & 1) ? s.z : s.x;
    const float hi = (i & 1) ? s.w : s.y;
    acc[i][0] = fmaf(lo, t[0], acc[i][0]);
    acc[i][1] = fmaf(lo, t[1], acc[i][1]);
    acc[i][2] = fmaf(hi, t[2], acc[i][2]);
    acc[i][3] = fmaf(hi, t[3], acc[i][3]);
  }
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// ---- Low-Batch (M <= 8) W13 + Clamped SwiGLU Kernel -------------------------
//
// CTA = (expert_in_union d, row_block rb of 64 gate + 64 up, K-chunk of 1280).
// 8 warps = (half: gate/up, quarter: 4-way K split of the 1280-wide chunk).
// 10 groups of 32-K per warp -> pipelined 1 group ahead (low register pressure,
// >= 3 CTAs/SM on H20!).

constexpr int kMoeThreads = 256;
constexpr int kW13ChunkK = 1280;  // 5120 / 4 = 1280 -> 4 chunks, 40 groups/chunk
constexpr int kW13ChunkSlabs = kW13ChunkK / 16;  // 80 slabs
constexpr int kW13WarpGroups = 10;               // 40 / 4 = 10 groups per warp
constexpr int kRows13 = 128;                     // 64 gate + 64 up
// Prefill weight reuse: one MXFP4 weight/scale load feeds 4 x 8-token subtiles
// = 32 tokens, cutting per-expert weight HBM reads by 4x.
constexpr int kPrefillSub = 4;
constexpr int kPrefillTok = kPrefillSub * kDecodeMaxM;

__global__ void __launch_bounds__(kMoeThreads, 4) moe_w13_act_m8_kernel(
    const bf16* __restrict__ x, const int* __restrict__ topk_ids, int slots,
    int tokens, int hidden, int num_experts, const uint4* __restrict__ w13_tc,
    const uint2* __restrict__ s13_tc, const float* __restrict__ ws2_13,
    int inter_loc, int row_blocks, int chunks, float* __restrict__ part,
    bf16* __restrict__ h_inter, int* __restrict__ counters,
    float swiglu_limit) {
  pdl_launch_dependents();

  __shared__ Union384 u;
  __shared__ union {
    uint4 xs[(kW13ChunkSlabs / 2) * kXSlabStride];  // 21,120 B (0 bank conflicts!)
    float red[4][kDecodeMaxM][kRows13 + 4];         // 16,896 B
  } sm;
  __shared__ float sm_inv[kDecodeMaxM];

  const int chunk = blockIdx.x % chunks;
  const int rb = (blockIdx.x / chunks) % row_blocks;
  const int d = blockIdx.x / (chunks * row_blocks);
  const int num_union = build_union_384(u, topk_ids, slots, num_experts);
  if (d >= num_union) return;
  const int e = union_expert_384(u, d);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = warp & 1;      // 0 = gate, 1 = up
  const int quarter = warp >> 1;  // 0..3
  const int g = lane >> 2;
  const int c = lane & 3;

  const int n_blocks = row_blocks * 2;
  const int k_groups = hidden / 32;
  const int blk = half * row_blocks + rb;
  const int grp0 = chunk * (kW13ChunkK / 32) + quarter * kW13WarpGroups;

  const size_t s_e_base = static_cast<size_t>(e) * k_groups;

  const bf16* x_row = x + static_cast<size_t>(warp) * hidden + chunk * kW13ChunkK;
  const float inv_w = stage_token_slabs_k32_m8(sm.xs, kW13ChunkSlabs, warp,
                                               warp < tokens, x_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  // True 2-group-ahead ping-pong pipeline with contiguous kdiv=32 cachelines!
  const size_t sb0 = (s_e_base + grp0) * n_blocks + blk;
  uint4 cw0 = ldg_stream_u4(w13_tc + (sb0 * 2 + 0) * 32 + lane);
  uint4 cw1 = ldg_stream_u4(w13_tc + (sb0 * 2 + 1) * 32 + lane);
  uint2 cws = ldg_nc_u2(s13_tc + sb0 * 8 + g);

  const size_t sb1 = (s_e_base + (grp0 + 1)) * n_blocks + blk;
  uint4 nw0 = ldg_stream_u4(w13_tc + (sb1 * 2 + 0) * 32 + lane);
  uint4 nw1 = ldg_stream_u4(w13_tc + (sb1 * 2 + 1) * 32 + lane);
  uint2 nws = ldg_nc_u2(s13_tc + sb1 * 8 + g);

  float acc[4][4] = {};
  for (int j = 0; j < kW13WarpGroups; j += 2) {
    {
      float4 sc[2];
      e8m0x8_shifted_to_float(cws, sc);
      const int s_local = quarter * (2 * kW13WarpGroups) + 2 * j;
      mxfp4_tile_group_m8(acc, cw0, cw1, x_slab_m8(sm.xs, s_local, lane),
                          x_slab_m8(sm.xs, s_local + 1, lane), sc);
      if (j + 2 < kW13WarpGroups) {
        const int gn = grp0 + j + 2;
        const size_t sbn = (s_e_base + gn) * n_blocks + blk;
        cw0 = ldg_stream_u4(w13_tc + (sbn * 2 + 0) * 32 + lane);
        cw1 = ldg_stream_u4(w13_tc + (sbn * 2 + 1) * 32 + lane);
        cws = ldg_nc_u2(s13_tc + sbn * 8 + g);
      }
    }
    {
      float4 sc[2];
      e8m0x8_shifted_to_float(nws, sc);
      const int s_local = quarter * (2 * kW13WarpGroups) + 2 * (j + 1);
      mxfp4_tile_group_m8(acc, nw0, nw1, x_slab_m8(sm.xs, s_local, lane),
                          x_slab_m8(sm.xs, s_local + 1, lane), sc);
      if (j + 3 < kW13WarpGroups) {
        const int gn = grp0 + j + 3;
        const size_t sbn = (s_e_base + gn) * n_blocks + blk;
        nw0 = ldg_stream_u4(w13_tc + (sbn * 2 + 0) * 32 + lane);
        nw1 = ldg_stream_u4(w13_tc + (sbn * 2 + 1) * 32 + lane);
        nws = ldg_nc_u2(s13_tc + sbn * 8 + g);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = half * 64 + i * 16 + g;
    sm.red[quarter][2 * c][row] = acc[i][0];
    sm.red[quarter][2 * c + 1][row] = acc[i][1];
    sm.red[quarter][2 * c][row + 8] = acc[i][2];
    sm.red[quarter][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();

  // Vectorized 16-byte float4 partial write (tokens * 32 <= 256 threads!).
  const size_t group = static_cast<size_t>(d) * row_blocks + rb;
  float* pp = part + (group * chunks + chunk) * (kDecodeMaxM * kRows13);
  const float ws2_e = ws2_13 ? __ldg(ws2_13 + e) : 1.0f;
  if (threadIdx.x < tokens * 32) {
    const int t = threadIdx.x >> 5;
    const int r0 = (threadIdx.x & 31) * 4;
    const float sc = 16384.0f * sm_inv[t] * ws2_e;
    float4 fv;
    fv.x = (sm.red[0][t][r0 + 0] + sm.red[1][t][r0 + 0] +
            sm.red[2][t][r0 + 0] + sm.red[3][t][r0 + 0]) * sc;
    fv.y = (sm.red[0][t][r0 + 1] + sm.red[1][t][r0 + 1] +
            sm.red[2][t][r0 + 1] + sm.red[3][t][r0 + 1]) * sc;
    fv.z = (sm.red[0][t][r0 + 2] + sm.red[1][t][r0 + 2] +
            sm.red[2][t][r0 + 2] + sm.red[3][t][r0 + 2]) * sc;
    fv.w = (sm.red[0][t][r0 + 3] + sm.red[1][t][r0 + 3] +
            sm.red[2][t][r0 + 3] + sm.red[3][t][r0 + 3]) * sc;
    *reinterpret_cast<float4*>(pp + t * kRows13 + r0) = fv;
  }

  if (!arrive_last_cta(counters + group, chunks)) return;

  // Vectorized 16-byte float4 partial read + clamped SwiGLU + 8-byte uint2 store!
  const float* pb = part + group * chunks * (kDecodeMaxM * kRows13);
  if (threadIdx.x < tokens * 16) {
    const int t = threadIdx.x >> 4;
    const int r0 = (threadIdx.x & 15) * 4;
    float g4[4] = {}, u4[4] = {};
    for (int s = 0; s < chunks; ++s) {
      const float* p = pb + (s * kDecodeMaxM + t) * kRows13 + r0;
      const uint4 gu = ldg_cg_u4(reinterpret_cast<const uint4*>(p));
      const uint4 uu = ldg_cg_u4(reinterpret_cast<const uint4*>(p + 64));
      const float4 gf = *reinterpret_cast<const float4*>(&gu);
      const float4 uf = *reinterpret_cast<const float4*>(&uu);
      g4[0] += gf.x; g4[1] += gf.y; g4[2] += gf.z; g4[3] += gf.w;
      u4[0] += uf.x; u4[1] += uf.y; u4[2] += uf.z; u4[3] += uf.w;
    }
    float act[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float gate = bf16_round_f32(g4[q]);
      float up = bf16_round_f32(u4[q]);
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
      }
      act[q] = (gate / (1.0f + expf(-gate))) * up;
    }
    uint2 ov;
    ov.x = pack_bf16x2(act[0], act[1]);
    ov.y = pack_bf16x2(act[2], act[3]);
    *reinterpret_cast<uint2*>(
        h_inter + (static_cast<size_t>(d) * kDecodeMaxM + t) * inter_loc +
        rb * 64 + r0) = ov;
  }
}

// ---- Low-Batch (M <= 8) W2 + Routing-Weighted Sum + Shared Add + Publish ----
//
// CTA = (expert_in_union d, 256-row output block rb of 5120 -> 20 row blocks).
// 8 warps = (quarter = 0..3 64-row block, half = 0..1 K-half of inter_loc).
// Works for both TP4 (inter_loc = 576 -> 9 groups/half) and TP1 (inter_loc = 2304).

constexpr int kRows2 = 256;

template <bool kPublish>
__global__ void __launch_bounds__(kMoeThreads, 4) moe_w2_sum_m8_kernel(
    const float* __restrict__ topk_weights, const int* __restrict__ topk_ids,
    int top_k, int tokens, int num_experts, const uint4* __restrict__ w2_tc,
    const uint2* __restrict__ s2_tc, const float* __restrict__ ws2_2,
    int inter_loc, int hidden, int row_blocks,
    const bf16* __restrict__ h_inter, bf16* __restrict__ y_exp,
    int* __restrict__ counters, const bf16* __restrict__ shared_out,
    bf16* __restrict__ out, LamportRankMailbox mbox) {
  pdl_launch_dependents();
  constexpr int kRedStride = kRows2 + 4;
  __shared__ Union384 u;
  __shared__ float sm_inv[kDecodeMaxM];
  __shared__ int sm_rank[kDecodeMaxM][kBackboneTopK];
  __shared__ float sm_wt[kDecodeMaxM][kBackboneTopK];
  extern __shared__ uint8_t smem_raw[];
  uint4* sm_xs = reinterpret_cast<uint4*>(smem_raw);
  float* sm_red = reinterpret_cast<float*>(smem_raw);

  const int rb = blockIdx.x % row_blocks;
  const int d = blockIdx.x / row_blocks;
  const int num_union = build_union_384(u, topk_ids, tokens * top_k, num_experts);
  if (d >= num_union) return;
  const int e = union_expert_384(u, d);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int quarter = warp & 3;  // 0..3 -> 64-row block
  const int half = warp >> 2;    // 0..1 -> K-half
  const int g = lane >> 2;
  const int c = lane & 3;

  const int n_blocks = hidden / 64;
  const int k_slabs = inter_loc / 16;
  const int k_groups = inter_loc / 32;
  const int half_groups = k_groups / 2;  // 9 for TP4 (inter_loc=576)
  const int grp0 = half * half_groups;
  const int n_blk = rb * 4 + quarter;

  const size_t s_e_base = static_cast<size_t>(e) * k_groups;

  // Prefetch FIRST group BEFORE pdl_wait() so HBM3 hides behind W13's tail!
  uint4 cw0{}, cw1{}, nw0{}, nw1{};
  uint2 cws{}, nws{};
  if (half_groups > 0) {
    const size_t sb0 = (s_e_base + grp0) * n_blocks + n_blk;
    cw0 = ldg_stream_u4(w2_tc + (sb0 * 2 + 0) * 32 + lane);
    cw1 = ldg_stream_u4(w2_tc + (sb0 * 2 + 1) * 32 + lane);
    cws = ldg_nc_u2(s2_tc + sb0 * 8 + g);
  }

  pdl_wait();

  const bf16* h_row =
      h_inter + (static_cast<size_t>(d) * kDecodeMaxM + warp) * inter_loc;
  const float inv_w =
      stage_token_slabs_k32_m8(sm_xs, k_slabs, warp, warp < tokens, h_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  // Issue 2nd group prefetch for true 2-group ping-pong with contiguous kdiv=32!
  if (half_groups > 1) {
    const size_t sb1 = (s_e_base + (grp0 + 1)) * n_blocks + n_blk;
    nw0 = ldg_stream_u4(w2_tc + (sb1 * 2 + 0) * 32 + lane);
    nw1 = ldg_stream_u4(w2_tc + (sb1 * 2 + 1) * 32 + lane);
    nws = ldg_nc_u2(s2_tc + sb1 * 8 + g);
  }

  float acc[4][4] = {};
  for (int j = 0; j < half_groups; j += 2) {
    {
      float4 sc[2];
      e8m0x8_shifted_to_float(cws, sc);
      const int s_local = (grp0 + j) * 2;
      mxfp4_tile_group_m8(acc, cw0, cw1, x_slab_m8(sm_xs, s_local, lane),
                          x_slab_m8(sm_xs, s_local + 1, lane), sc);
      if (j + 2 < half_groups) {
        const int gn = grp0 + j + 2;
        const size_t sbn = (s_e_base + gn) * n_blocks + n_blk;
        cw0 = ldg_stream_u4(w2_tc + (sbn * 2 + 0) * 32 + lane);
        cw1 = ldg_stream_u4(w2_tc + (sbn * 2 + 1) * 32 + lane);
        cws = ldg_nc_u2(s2_tc + sbn * 8 + g);
      }
    }
    if (j + 1 < half_groups) {
      float4 sc[2];
      e8m0x8_shifted_to_float(nws, sc);
      const int s_local = (grp0 + j + 1) * 2;
      mxfp4_tile_group_m8(acc, nw0, nw1, x_slab_m8(sm_xs, s_local, lane),
                          x_slab_m8(sm_xs, s_local + 1, lane), sc);
      if (j + 3 < half_groups) {
        const int gn = grp0 + j + 3;
        const size_t sbn = (s_e_base + gn) * n_blocks + n_blk;
        nw0 = ldg_stream_u4(w2_tc + (sbn * 2 + 0) * 32 + lane);
        nw1 = ldg_stream_u4(w2_tc + (sbn * 2 + 1) * 32 + lane);
        nws = ldg_nc_u2(s2_tc + sbn * 8 + g);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = quarter * 64 + i * 16 + g;
    float* hbase = sm_red + half * (kDecodeMaxM * kRedStride);
    hbase[(2 * c) * kRedStride + row] = acc[i][0];
    hbase[(2 * c + 1) * kRedStride + row] = acc[i][1];
    hbase[(2 * c) * kRedStride + row + 8] = acc[i][2];
    hbase[(2 * c + 1) * kRedStride + row + 8] = acc[i][3];
  }
  __syncthreads();

  // Vectorized 16-byte uint4 write to y_exp (tokens * 32 <= 256 threads!).
  constexpr int kVec = kRows2 / 8;  // 32 uint4s per token
  bf16* yd =
      y_exp + static_cast<size_t>(d) * kDecodeMaxM * hidden + rb * kRows2;
  const float ws2_e = ws2_2 ? __ldg(ws2_2 + e) : 1.0f;
  if (threadIdx.x < tokens * kVec) {
    const int t = threadIdx.x >> 5;
    const int v8 = threadIdx.x & 31;
    const int r0 = v8 * 8;
    const float sc = 16384.0f * sm_inv[t] * ws2_e;
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float s0 =
          sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2 * p] +
          sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2 * p];
      const float s1 =
          sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2 * p + 1] +
          sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2 * p + 1];
      ow[p] = pack_bf16x2(s0 * sc, s1 * sc);
    }
    reinterpret_cast<uint4*>(yd + static_cast<size_t>(t) * hidden)[v8] = ov;
  }

  if (!arrive_last_cta(counters + rb, num_union)) return;

  // Hoist union_rank_384 & topk_weights into SMEM once per CTA!
  if (threadIdx.x < tokens * top_k) {
    const int t = threadIdx.x / top_k;
    const int k = threadIdx.x - t * top_k;
    const int eid = ldg_cg_s32(topk_ids + threadIdx.x);
    sm_rank[t][k] = (static_cast<unsigned>(eid) < static_cast<unsigned>(num_experts))
                        ? union_rank_384(u, eid)
                        : -1;
    sm_wt[t][k] = ldg_cg_f32(topk_weights + threadIdx.x);
  }
  __syncthreads();

  uint32_t stage = 0;
  if constexpr (kPublish) {
    stage = ld_volatile_u32(mbox.stage_state + 0);
  }
  // Single vectorized 16-byte uint4 pass: gather y_exp + shared_out + store out
  // + 16-byte sanitized Lamport publish (8x fewer NVLink P2P writes on TP4!).
  if (threadIdx.x < tokens * kVec) {
    const int t = threadIdx.x >> 5;
    const int v8 = threadIdx.x & 31;
    const int col = rb * kRows2 + v8 * 8;
    float sum[8] = {};
    for (int k = 0; k < top_k; ++k) {
      const int dk = sm_rank[t][k];
      if (dk < 0) continue;
      const float wt = sm_wt[t][k];
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(
          y_exp + (static_cast<size_t>(dk) * kDecodeMaxM + t) * hidden + col));
      const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(hh[p]);
        sum[2 * p] = fmaf(wt, f.x, sum[2 * p]);
        sum[2 * p + 1] = fmaf(wt, f.y, sum[2 * p + 1]);
      }
    }
    if (shared_out != nullptr) {
      const uint4 sraw = ldg_cg_u4(reinterpret_cast<const uint4*>(
          shared_out + static_cast<size_t>(t) * hidden + col));
      const __nv_bfloat162* sh = reinterpret_cast<const __nv_bfloat162*>(&sraw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(sh[p]);
        sum[2 * p] += f.x;
        sum[2 * p + 1] += f.y;
      }
    }
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      ow[p] = pack_bf16x2(sum[2 * p], sum[2 * p + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * hidden + col) = ov;
    if constexpr (kPublish) {
      const uint4 sv = sanitize_bf16x8(ov);
      const size_t u4_idx =
          (((static_cast<size_t>(stage * mbox.tp_world + mbox.tp_rank) *
                 mbox.capacity_m +
             t) *
            kHidden) +
           col) >>
          3;
      if (mbox.mcast) {
        reinterpret_cast<uint4*>(mbox.mcast)[u4_idx] = sv;
      } else {
        for (int r = 0; r < mbox.tp_world; ++r) {
          reinterpret_cast<uint4*>(mbox.peers[r])[u4_idx] = sv;
        }
      }
    }
  }
  if constexpr (kPublish) {
    if (rb == 0 && threadIdx.x == 0) {
      mbox.stage_state[1] = stage;
    }
  }
}

// ---- Prefill (M > 8) Grouped MXFP4 MoE (same single-copy Mxfp4MoeTcWeight!) -

__global__ void moe_prefill_count_kernel(const int* __restrict__ topk_ids,
                                         int slots, int num_experts,
                                         int* __restrict__ counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < slots) {
    const int e = topk_ids[i];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(num_experts)) {
      atomicAdd(counts + e, 1);
    }
  }
}

// Wave 163: 1-CTA warp-parallel Blelloch/Hillis-Steele exclusive scan over
// num_experts <= 512 (replaces 60.8 us serial 1-thread loop with ~2 us!).
__global__ void moe_prefill_prefix_kernel(int* __restrict__ counts,
                                          int* __restrict__ offsets,
                                          int num_experts) {
  const int tid = threadIdx.x;  // 0..511
  const int lane = tid & 31;
  const int warp = tid >> 5;    // 0..15
  __shared__ int sm_warp_sums[16];

  const int val = (tid < num_experts) ? counts[tid] : 0;
  if (tid < num_experts) counts[tid] = 0;  // reset to serve as scatter cursor

  // Intra-warp inclusive scan
  int inc = val;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += y;
  }
  if (lane == 31) sm_warp_sums[warp] = inc;
  __syncthreads();

  // Warp 0 scans the 16 warp sums
  if (warp == 0) {
    int ws = (lane < 16) ? sm_warp_sums[lane] : 0;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, ws, o);
      if (lane >= o) ws += y;
    }
    if (lane < 16) sm_warp_sums[lane] = ws;
  }
  __syncthreads();

  const int warp_base = (warp > 0) ? sm_warp_sums[warp - 1] : 0;
  const int excl = warp_base + inc - val;
  if (tid < num_experts) {
    offsets[tid] = excl;
  }
  if (tid == num_experts - 1) {
    offsets[num_experts] = excl + val;
  } else if (num_experts == 0 && tid == 0) {
    offsets[0] = 0;
  }
}

// Each CTA computes up to 8 tokens of one expert `e` for one 64-row gate+up
// block `rb`, over full hidden=5120 in 4 K-steps of 1280.
// Each CTA computes up to kSub*8 tokens of one expert `e` for one 64-row
// gate+up block `rb`, over full hidden=5120 in 4 K-steps of 1280. kSub=4
// (32 tokens) reuses weights across four 8-token subtiles for large M; kSub=1
// (8 tokens) uses ~21 KB SMEM and low registers for small M (avg 1..6 tok/expert).
template <int kSub>
__global__ void __launch_bounds__(256, kSub == 1 ? 3 : 2) moe_prefill_w13_kernel(
    const bf16* __restrict__ prefill_x, const int* __restrict__ offsets,
    int num_experts, const uint4* __restrict__ w13_tc,
    const uint2* __restrict__ s13_tc, const float* __restrict__ ws2_13,
    int hidden, int inter_loc, bf16* __restrict__ prefill_h,
    float swiglu_limit) {
  const int row_blocks = inter_loc / 64;
  const int n_blocks = row_blocks * 2;
  const int k_groups = hidden / 32;
  const int rb = blockIdx.x;
  const int e = blockIdx.y;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  const int count = end - start;
  if (count <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = warp & 1;
  const int quarter = warp >> 1;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int blk = half * row_blocks + rb;
  const float ws2_e = ws2_13 ? __ldg(ws2_13 + e) : 1.0f;

  // Four 8-token X planes for kSub=4; each weight/scale load is reused across all.
  extern __shared__ uint8_t smem_raw[];
  uint4* sm_xs = reinterpret_cast<uint4*>(smem_raw);
  __shared__ float sm_red[4][kDecodeMaxM][kRows13 + 4];
  __shared__ float sm_inv[kPrefillTok];
  constexpr int kPlaneU4 = (kW13ChunkSlabs / 2) * kXSlabStride;
  constexpr int kTileTok = kSub * kDecodeMaxM;

  const int chunks = hidden / kW13ChunkK;
  for (int base = 0; base < count; base += kTileTok) {
    const int n_tok = min(kTileTok, count - base);
    const int n_sub = (n_tok + kDecodeMaxM - 1) / kDecodeMaxM;
    float tot[kSub][4][4] = {};
    for (int ch = 0; ch < chunks; ++ch) {
      for (int st = 0; st < kSub; ++st) {
        if (st >= n_sub) continue;
        const int t0 = st * kDecodeMaxM + warp;
        const bf16* x_row =
            prefill_x + static_cast<size_t>(start + base + t0) * hidden +
            ch * kW13ChunkK;
        const float inv_w = stage_token_slabs_k32_m8(
            sm_xs + static_cast<size_t>(st) * kPlaneU4, kW13ChunkSlabs, warp,
            t0 < n_tok, x_row);
        if (lane == 0) sm_inv[t0] = inv_w;
      }
      __syncthreads();

      const int grp0 = ch * (kW13ChunkK / 32) + quarter * kW13WarpGroups;
      // 2-stage register prefetch pipeline hides HBM3 weight latency behind MMA.
      float csum[kSub][4][4] = {};
      auto load_grp = [&](int gn, uint4& out_w0, uint4& out_w1, uint2& out_s) {
        const size_t sbn =
            (static_cast<size_t>(e) * k_groups + gn) * n_blocks + blk;
        out_w0 = ldg_stream_u4(w13_tc + (sbn * 2 + 0) * 32 + lane);
        out_w1 = ldg_stream_u4(w13_tc + (sbn * 2 + 1) * 32 + lane);
        out_s = ldg_nc_u2(s13_tc + sbn * 8 + g);
      };
      uint4 nw0, nw1;
      uint2 ns;
      load_grp(grp0, nw0, nw1, ns);
      for (int j = 0; j < kW13WarpGroups; ++j) {
        const uint4 w0 = nw0;
        const uint4 w1 = nw1;
        const uint2 sc_raw = ns;
        if (j + 1 < kW13WarpGroups) {
          load_grp(grp0 + j + 1, nw0, nw1, ns);
        }
        float4 sc[2];
        e8m0x8_shifted_to_float(sc_raw, sc);
        const int s_local = quarter * (2 * kW13WarpGroups) + 2 * j;
        for (int st = 0; st < kSub; ++st) {
          if (st >= n_sub) continue;
          float acc[4][4] = {};
          uint4* plane = sm_xs + static_cast<size_t>(st) * kPlaneU4;
          mxfp4_tile_group_m8(acc, w0, w1, x_slab_m8(plane, s_local, lane),
                              x_slab_m8(plane, s_local + 1, lane), sc);
          if constexpr (kSub == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              csum[st][i][0] += acc[i][0];
              csum[st][i][1] += acc[i][1];
              csum[st][i][2] += acc[i][2];
              csum[st][i][3] += acc[i][3];
            }
          } else {
            const int tb = st * kDecodeMaxM;
            const float sc0 = 16384.0f * sm_inv[tb + 2 * c] * ws2_e;
            const float sc1 = 16384.0f * sm_inv[tb + 2 * c + 1] * ws2_e;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              tot[st][i][0] = fmaf(acc[i][0], sc0, tot[st][i][0]);
              tot[st][i][1] = fmaf(acc[i][1], sc1, tot[st][i][1]);
              tot[st][i][2] = fmaf(acc[i][2], sc0, tot[st][i][2]);
              tot[st][i][3] = fmaf(acc[i][3], sc1, tot[st][i][3]);
            }
          }
        }
      }
      if constexpr (kSub == 1) {
        for (int st = 0; st < kSub; ++st) {
          if (st >= n_sub) continue;
          const int tb = st * kDecodeMaxM;
          const float sc0 = 16384.0f * sm_inv[tb + 2 * c] * ws2_e;
          const float sc1 = 16384.0f * sm_inv[tb + 2 * c + 1] * ws2_e;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            tot[st][i][0] = fmaf(csum[st][i][0], sc0, tot[st][i][0]);
            tot[st][i][1] = fmaf(csum[st][i][1], sc1, tot[st][i][1]);
            tot[st][i][2] = fmaf(csum[st][i][2], sc0, tot[st][i][2]);
            tot[st][i][3] = fmaf(csum[st][i][3], sc1, tot[st][i][3]);
          }
        }
      }
      __syncthreads();
    }

    // Reduce each 8-token subtile through the shared 8-token sm_red + SiLU.
    for (int st = 0; st < kSub; ++st) {
      if (st >= n_sub) break;
      const int tb = st * kDecodeMaxM;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = half * 64 + i * 16 + g;
        sm_red[quarter][2 * c][row] = tot[st][i][0];
        sm_red[quarter][2 * c + 1][row] = tot[st][i][1];
        sm_red[quarter][2 * c][row + 8] = tot[st][i][2];
        sm_red[quarter][2 * c + 1][row + 8] = tot[st][i][3];
      }
      __syncthreads();
      const int sub_tok = min(kDecodeMaxM, n_tok - tb);
      for (int i = threadIdx.x; i < sub_tok * 64; i += blockDim.x) {
        const int t = i >> 6;
        const int r = i & 63;
        float gate = sm_red[0][t][r] + sm_red[1][t][r] + sm_red[2][t][r] +
                     sm_red[3][t][r];
        float up = sm_red[0][t][64 + r] + sm_red[1][t][64 + r] +
                   sm_red[2][t][64 + r] + sm_red[3][t][64 + r];
        gate = bf16_round_f32(gate);
        up = bf16_round_f32(up);
        if (swiglu_limit > 0.0f) {
          gate = fminf(gate, swiglu_limit);
          up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
        }
        const float act = (gate / (1.0f + expf(-gate))) * up;
        prefill_h[static_cast<size_t>(start + base + tb + t) * inter_loc +
                  rb * 64 + r] = __float2bfloat16_rn(act);
      }
      __syncthreads();
    }
  }
}

template <int kSub>
__global__ void __launch_bounds__(256, kSub == 1 ? 3 : 2) moe_prefill_w2_kernel(
    const bf16* __restrict__ prefill_h, const int* __restrict__ offsets,
    int num_experts, const uint4* __restrict__ w2_tc,
    const uint2* __restrict__ s2_tc, const float* __restrict__ ws2_2,
    int inter_loc, int hidden, bf16* __restrict__ prefill_y) {
  const int n_blocks = hidden / 64;
  const int k_slabs = inter_loc / 16;
  const int k_groups = inter_loc / 32;
  const int half_groups = k_groups / 2;
  const int rb = blockIdx.x;  // 0 .. hidden/256 - 1
  const int e = blockIdx.y;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  const int count = end - start;
  if (count <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int quarter = warp & 3;
  const int half = warp >> 2;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int n_blk = rb * 4 + quarter;
  const int grp0 = half * half_groups;
  const float ws2_e = ws2_2 ? __ldg(ws2_2 + e) : 1.0f;

  extern __shared__ uint8_t smem_raw[];
  uint4* sm_xs = reinterpret_cast<uint4*>(smem_raw);
  float* sm_red = reinterpret_cast<float*>(smem_raw);
  __shared__ float sm_inv[kPrefillTok];
  constexpr int kRedStride = kRows2 + 4;
  const int kPlaneU4 = (inter_loc / 32) * kXSlabStride;
  constexpr int kTileTok = kSub * kDecodeMaxM;

  for (int base = 0; base < count; base += kTileTok) {
    const int n_tok = min(kTileTok, count - base);
    const int n_sub = (n_tok + kDecodeMaxM - 1) / kDecodeMaxM;
    for (int st = 0; st < kSub; ++st) {
      if (st >= n_sub) continue;
      const int t0 = st * kDecodeMaxM + warp;
      const bf16* h_row =
          prefill_h + static_cast<size_t>(start + base + t0) * inter_loc;
      const float inv_w = stage_token_slabs_k32_m8(
          sm_xs + static_cast<size_t>(st) * kPlaneU4, k_slabs, warp,
          t0 < n_tok, h_row);
      if (lane == 0) sm_inv[t0] = inv_w;
    }
    __syncthreads();

    float tot[kSub][4][4] = {};
    auto load_w2_grp = [&](int gn, uint4& out_w0, uint4& out_w1, uint2& out_s) {
      const size_t sbn =
          (static_cast<size_t>(e) * k_groups + gn) * n_blocks + n_blk;
      out_w0 = ldg_stream_u4(w2_tc + (sbn * 2 + 0) * 32 + lane);
      out_w1 = ldg_stream_u4(w2_tc + (sbn * 2 + 1) * 32 + lane);
      out_s = ldg_nc_u2(s2_tc + sbn * 8 + g);
    };
    uint4 nw0, nw1;
    uint2 ns;
    if (half_groups > 0) load_w2_grp(grp0, nw0, nw1, ns);
    for (int j = 0; j < half_groups; ++j) {
      const int gn = grp0 + j;
      const uint4 w0 = nw0;
      const uint4 w1 = nw1;
      const uint2 sc_raw = ns;
      if (j + 1 < half_groups) {
        load_w2_grp(gn + 1, nw0, nw1, ns);
      }
      float4 sc[2];
      e8m0x8_shifted_to_float(sc_raw, sc);
      for (int st = 0; st < kSub; ++st) {
        if (st >= n_sub) continue;
        uint4* plane = sm_xs + static_cast<size_t>(st) * kPlaneU4;
        mxfp4_tile_group_m8(tot[st], w0, w1, x_slab_m8(plane, gn * 2, lane),
                           x_slab_m8(plane, gn * 2 + 1, lane), sc);
      }
    }
    __syncthreads();
    for (int st = 0; st < kSub; ++st) {
      if (st >= n_sub) break;
      const int tb = st * kDecodeMaxM;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = quarter * 64 + i * 16 + g;
        float* hbase = sm_red + half * (kDecodeMaxM * kRedStride);
        hbase[(2 * c) * kRedStride + row] = tot[st][i][0];
        hbase[(2 * c + 1) * kRedStride + row] = tot[st][i][1];
        hbase[(2 * c) * kRedStride + row + 8] = tot[st][i][2];
        hbase[(2 * c + 1) * kRedStride + row + 8] = tot[st][i][3];
      }
      __syncthreads();
      const int sub_tok = min(kDecodeMaxM, n_tok - tb);
      for (int i = threadIdx.x; i < sub_tok * kRows2; i += blockDim.x) {
        const int t = i / kRows2;
        const int r = i - t * kRows2;
        const float v =
            (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
             sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r]) *
            (16384.0f * sm_inv[tb + t] * ws2_e);
        prefill_y[static_cast<size_t>(start + base + tb + t) * hidden +
                  rb * kRows2 + r] = __float2bfloat16_rn(v);
      }
      __syncthreads();
    }
  }
}

// Wave 163: Vectorized uint4 (8x BF16) prefill reduce (~4 us vs 36.6 us scalar!).
__global__ void moe_prefill_reduce_kernel(
    const bf16* __restrict__ prefill_y, const int* __restrict__ token_map,
    const int* __restrict__ weight_slot, const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out, bf16* __restrict__ out, int tokens,
    int top_k, int hidden) {
  const int t = blockIdx.x;
  if (t >= tokens) return;
  __shared__ int sm_slots[16];
  __shared__ float sm_wts[16];
  if (threadIdx.x < top_k) {
    const int flat = t * top_k + threadIdx.x;
    sm_slots[threadIdx.x] = weight_slot ? weight_slot[flat] : flat;
    sm_wts[threadIdx.x] = topk_weights[flat];
  }
  __syncthreads();

  const int n_u4 = hidden >> 3;  // 5120 / 8 = 640
  for (int u = threadIdx.x; u < n_u4; u += blockDim.x) {
    const int col = u << 3;
    float sum[8] = {};
    for (int k = 0; k < top_k; ++k) {
      const int slot = sm_slots[k];
      if (slot < 0) continue;
      const float wt = sm_wts[k];
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(
          prefill_y + static_cast<size_t>(slot) * hidden + col));
      const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(hh[p]);
        sum[2 * p] = fmaf(wt, f.x, sum[2 * p]);
        sum[2 * p + 1] = fmaf(wt, f.y, sum[2 * p + 1]);
      }
    }
    if (shared_out != nullptr) {
      const uint4 sraw = ldg_cg_u4(reinterpret_cast<const uint4*>(
          shared_out + static_cast<size_t>(t) * hidden + col));
      const __nv_bfloat162* sh = reinterpret_cast<const __nv_bfloat162*>(&sraw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(sh[p]);
        sum[2 * p] += f.x;
        sum[2 * p + 1] += f.y;
      }
    }
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      ow[p] = pack_bf16x2(sum[2 * p], sum[2 * p + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * hidden + col) = ov;
  }
  (void)token_map;
}

// ---- Wave 165: Fast GPU Humming BM=16 Block Index Builder (~4 us!) ----------

__global__ void moe_humming_prefix_blocks_kernel(
    int* __restrict__ counts, int* __restrict__ blk_offsets,
    uint32_t* __restrict__ num_tokens_padded, int num_experts) {
  const int tid = threadIdx.x;  // 0..511
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ int sm_warp_sums[16];

  const int cnt = (tid < num_experts) ? counts[tid] : 0;
  const int nb = (cnt + 15) >> 4;  // ceil(cnt / 16)

  int inc = nb;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += y;
  }
  if (lane == 31) sm_warp_sums[warp] = inc;
  __syncthreads();

  if (warp == 0) {
    int ws = (lane < 16) ? sm_warp_sums[lane] : 0;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, ws, o);
      if (lane >= o) ws += y;
    }
    if (lane < 16) sm_warp_sums[lane] = ws;
  }
  __syncthreads();

  const int warp_base = (warp > 0) ? sm_warp_sums[warp - 1] : 0;
  const int excl = warp_base + inc - nb;
  if (tid < num_experts) {
    blk_offsets[tid] = excl;
  }
  if (tid == num_experts - 1) {
    const int tot_blks = excl + nb;
    blk_offsets[num_experts] = tot_blks;
    *num_tokens_padded = static_cast<uint32_t>(tot_blks * 16);
  }
}

__global__ void moe_humming_fill_meta_kernel(
    int* __restrict__ counts, const int* __restrict__ blk_offsets,
    uint32_t* __restrict__ sorted_ids, uint32_t* __restrict__ expert_ids,
    int num_experts, int sentinel) {
  const int e = blockIdx.x;
  if (e >= num_experts) return;
  const int cnt = counts[e];
  const int b0 = blk_offsets[e];
  const int b1 = blk_offsets[e + 1];
  const int nb = b1 - b0;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    expert_ids[b0 + b] = static_cast<uint32_t>(e);
  }
  const int padded_cnt = nb * 16;
  const int tail = padded_cnt - cnt;
  if (threadIdx.x < tail) {
    sorted_ids[b0 * 16 + cnt + threadIdx.x] = static_cast<uint32_t>(sentinel);
  }
  if (threadIdx.x == 0) {
    counts[e] = 0;  // reset to serve as atomic scatter cursor
  }
}

__global__ void moe_humming_scatter_ids_kernel(
    const int* __restrict__ topk_ids, int slots, int num_experts,
    int* __restrict__ cursors, const int* __restrict__ blk_offsets,
    uint32_t* __restrict__ sorted_ids) {
  const int flat = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= slots) return;
  const int e = topk_ids[flat];
  if (static_cast<unsigned>(e) < static_cast<unsigned>(num_experts)) {
    const int pos = blk_offsets[e] * 16 + atomicAdd(cursors + e, 1);
    sorted_ids[pos] = static_cast<uint32_t>(flat);
  }
}

__global__ void moe_prefill_scatter_v2_kernel(
    const bf16* __restrict__ x, const int* __restrict__ topk_ids, int tokens,
    int top_k, int hidden, int* __restrict__ cursors,
    const int* __restrict__ offsets, int* __restrict__ rev_slot,
    bf16* __restrict__ prefill_x) {
  const int flat = blockIdx.x;
  if (flat >= tokens * top_k) return;
  const int t = flat / top_k;
  const int e = topk_ids[flat];
  if (e < 0) {
    if (threadIdx.x == 0) rev_slot[flat] = -1;
    return;
  }
  __shared__ int dst_slot;
  if (threadIdx.x == 0) {
    dst_slot = offsets[e] + atomicAdd(cursors + e, 1);
    rev_slot[flat] = dst_slot;
  }
  __syncthreads();
  const uint4* src =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * hidden);
  uint4* dst = reinterpret_cast<uint4*>(
      prefill_x + static_cast<size_t>(dst_slot) * hidden);
  const int n_vec = hidden / 8;
  for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// ---- Fused Shared Expert MXFP8 W13 + Clamped SwiGLU (M <= 8) ----------------
//
// Reads w13_shared packed via repack_mxfp8_fused2_tc (rb 0..inter/32-1 = gate,
// rb inter/32..2*inter/32-1 = up). Pairs gate tile `tile_n` (half=0) with up
// tile `tile_n + inter_blocks` (half=1) in one CTA and applies clamped SwiGLU
// directly in the epilogue, eliminating clamped_swiglu_kernel + global round-
// trip and preserving full PDL chain into shared W2!

__device__ __forceinline__ void mxfp8_shared_tile_group_m8(
    float (&acc)[2][4], const uint4& w0, const uint4& w1, const uint2& x0,
    const uint2& x1, float scale) {
  {
    uint32_t a[4];
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    a[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.x & 0xFFFFu));
    a[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.x >> 16));
    a[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.y & 0xFFFFu));
    a[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.y >> 16));
    mma_m16n8k16_f16(t, a, x0.x, x0.y);
    a[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.x & 0xFFFFu));
    a[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.x >> 16));
    a[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.y & 0xFFFFu));
    a[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.y >> 16));
    mma_m16n8k16_f16(t, a, x1.x, x1.y);
    acc[0][0] = fmaf(scale, t[0], acc[0][0]);
    acc[0][1] = fmaf(scale, t[1], acc[0][1]);
    acc[0][2] = fmaf(scale, t[2], acc[0][2]);
    acc[0][3] = fmaf(scale, t[3], acc[0][3]);
  }
  {
    uint32_t a[4];
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    a[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.z & 0xFFFFu));
    a[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.z >> 16));
    a[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.w & 0xFFFFu));
    a[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.w >> 16));
    mma_m16n8k16_f16(t, a, x0.x, x0.y);
    a[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.z & 0xFFFFu));
    a[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.z >> 16));
    a[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.w & 0xFFFFu));
    a[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.w >> 16));
    mma_m16n8k16_f16(t, a, x1.x, x1.y);
    acc[1][0] = fmaf(scale, t[0], acc[1][0]);
    acc[1][1] = fmaf(scale, t[1], acc[1][1]);
    acc[1][2] = fmaf(scale, t[2], acc[1][2]);
    acc[1][3] = fmaf(scale, t[3], acc[1][3]);
  }
}

template <bool kSplitK>
__global__ void __launch_bounds__(256, 4) shared_w13_swiglu_m8_kernel(
    const bf16* __restrict__ x, const uint4* __restrict__ w_tc,
    const uint8_t* __restrict__ s_tc, bf16* __restrict__ act_out, int m,
    int inter_loc, int k, int sk, float swiglu_limit, float* __restrict__ part,
    int* __restrict__ counters) {
  pdl_launch_dependents();
  const int tile_n = blockIdx.x;  // 0 .. inter_loc/32 - 1
  const int split = kSplitK ? blockIdx.y : 0;
  const int inter_blocks = inter_loc >> 5;
  const int n_blocks = inter_blocks * 2;
  const int k_groups = k >> 5;

  const int grp_begin = (k_groups * split) / sk;
  const int grp_end = (k_groups * (split + 1)) / sk;
  const int cta_groups = grp_end - grp_begin;
  if (cta_groups <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = warp & 1;      // 0 = gate, 1 = up
  const int quarter = warp >> 1;  // 0..3
  const int rb = tile_n + half * inter_blocks;

  const int q_grp0 = (cta_groups * quarter) / 4;
  const int q_grp1 = (cta_groups * (quarter + 1)) / 4;
  const int n_q_grps = q_grp1 - q_grp0;

  uint4 cw0{}, cw1{}, nw0{}, nw1{};
  uint8_t cs = 0, ns = 0;
  if (n_q_grps > 0) {
    const int g0 = grp_begin + q_grp0;
    const size_t s0 = static_cast<size_t>(g0 * 2) * n_blocks + rb;
    cw0 = ldg_stream_u4(w_tc + s0 * 32 + lane);
    cw1 = ldg_stream_u4(w_tc + (s0 + n_blocks) * 32 + lane);
    cs = __ldg(s_tc + static_cast<size_t>(g0) * n_blocks + rb);
  }
  if (n_q_grps > 1) {
    const int g1 = grp_begin + q_grp0 + 1;
    const size_t s1 = static_cast<size_t>(g1 * 2) * n_blocks + rb;
    nw0 = ldg_stream_u4(w_tc + s1 * 32 + lane);
    nw1 = ldg_stream_u4(w_tc + (s1 + n_blocks) * 32 + lane);
    ns = __ldg(s_tc + static_cast<size_t>(g1) * n_blocks + rb);
  }

  extern __shared__ uint8_t smem_raw[];
  uint4* sm_xs = reinterpret_cast<uint4*>(smem_raw);
  float* sm_red = reinterpret_cast<float*>(smem_raw);
  __shared__ float sm_inv[kDecodeMaxM];
  pdl_wait();

  const bf16* x_row = x + static_cast<size_t>(warp) * k + grp_begin * 32;
  const float inv_w =
      stage_token_slabs_m8(sm_xs, cta_groups * 2, warp, warp < m, x_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  float acc[2][4] = {};
  for (int idx_g = 0; idx_g < n_q_grps; idx_g += 2) {
    {
      const int qg = q_grp0 + idx_g;
      mxfp8_shared_tile_group_m8(acc, cw0, cw1, x_slab_m8(sm_xs, 2 * qg, lane),
                                 x_slab_m8(sm_xs, 2 * qg + 1, lane),
                                 e8m0_to_float(cs));
      if (idx_g + 2 < n_q_grps) {
        const int gn = grp_begin + q_grp0 + idx_g + 2;
        const size_t sn = static_cast<size_t>(gn * 2) * n_blocks + rb;
        cw0 = ldg_stream_u4(w_tc + sn * 32 + lane);
        cw1 = ldg_stream_u4(w_tc + (sn + n_blocks) * 32 + lane);
        cs = __ldg(s_tc + static_cast<size_t>(gn) * n_blocks + rb);
      }
    }
    if (idx_g + 1 < n_q_grps) {
      const int qg = q_grp0 + idx_g + 1;
      mxfp8_shared_tile_group_m8(acc, nw0, nw1, x_slab_m8(sm_xs, 2 * qg, lane),
                                 x_slab_m8(sm_xs, 2 * qg + 1, lane),
                                 e8m0_to_float(ns));
      if (idx_g + 3 < n_q_grps) {
        const int gn = grp_begin + q_grp0 + idx_g + 3;
        const size_t sn = static_cast<size_t>(gn * 2) * n_blocks + rb;
        nw0 = ldg_stream_u4(w_tc + sn * 32 + lane);
        nw1 = ldg_stream_u4(w_tc + (sn + n_blocks) * 32 + lane);
        ns = __ldg(s_tc + static_cast<size_t>(gn) * n_blocks + rb);
      }
    }
  }
  __syncthreads();

  constexpr int kRedStride = 68;
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = half * 32 + i * 16 + g;
    float* qbase = sm_red + quarter * (kDecodeMaxM * kRedStride);
    qbase[(2 * c) * kRedStride + row] = acc[i][0];
    qbase[(2 * c + 1) * kRedStride + row] = acc[i][1];
    qbase[(2 * c) * kRedStride + row + 8] = acc[i][2];
    qbase[(2 * c + 1) * kRedStride + row + 8] = acc[i][3];
  }
  __syncthreads();

  if constexpr (!kSplitK) {
    if (threadIdx.x < m * 32) {
      const int t = threadIdx.x >> 5;
      const int r = threadIdx.x & 31;
      const float inv = sm_inv[t];
      float gate =
          (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
           sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
           sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
           sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + r]) * inv;
      float up =
          (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + 32 + r] +
           sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + 32 + r] +
           sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + 32 + r] +
           sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + 32 + r]) *
          inv;
      gate = bf16_round_f32(gate);
      up = bf16_round_f32(up);
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
      }
      act_out[static_cast<size_t>(t) * inter_loc + tile_n * 32 + r] =
          __float2bfloat16_rn((gate / (1.0f + expf(-gate))) * up);
    }
  } else {
    float* pp =
        part + (static_cast<size_t>(tile_n) * sk + split) * (kDecodeMaxM * 64);
    if (threadIdx.x < m * 16) {
      const int t = threadIdx.x >> 4;
      const int r0 = (threadIdx.x & 15) * 4;
      const float inv = sm_inv[t];
      float4 fv;
      fv.x = (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 0] +
              sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 0] +
              sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 0] +
              sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 0]) *
             inv;
      fv.y = (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 1] +
              sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 1] +
              sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 1] +
              sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 1]) *
             inv;
      fv.z = (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2] +
              sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2] +
              sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2] +
              sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 2]) *
             inv;
      fv.w = (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 3] +
              sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 3] +
              sm_red[2 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 3] +
              sm_red[3 * (kDecodeMaxM * kRedStride) + t * kRedStride + r0 + 3]) *
             inv;
      *reinterpret_cast<float4*>(pp + t * 64 + r0) = fv;
    }
    if (!arrive_last_cta(counters + tile_n, sk)) return;

    const float* pb = part + static_cast<size_t>(tile_n) * sk * (kDecodeMaxM * 64);
    if (threadIdx.x < m * 8) {
      const int t = threadIdx.x >> 3;
      const int r0 = (threadIdx.x & 7) * 4;
      float g4[4] = {}, u4[4] = {};
      for (int s = 0; s < sk; ++s) {
        const float* p = pb + s * (kDecodeMaxM * 64) + t * 64 + r0;
        const uint4 gu = ldg_cg_u4(reinterpret_cast<const uint4*>(p));
        const uint4 uu = ldg_cg_u4(reinterpret_cast<const uint4*>(p + 32));
        const float4 gf = *reinterpret_cast<const float4*>(&gu);
        const float4 uf = *reinterpret_cast<const float4*>(&uu);
        g4[0] += gf.x; g4[1] += gf.y; g4[2] += gf.z; g4[3] += gf.w;
        u4[0] += uf.x; u4[1] += uf.y; u4[2] += uf.z; u4[3] += uf.w;
      }
      float act[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float gate = bf16_round_f32(g4[q]);
        float up = bf16_round_f32(u4[q]);
        if (swiglu_limit > 0.0f) {
          gate = fminf(gate, swiglu_limit);
          up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
        }
        act[q] = (gate / (1.0f + expf(-gate))) * up;
      }
      uint2 ov;
      ov.x = pack_bf16x2(act[0], act[1]);
      ov.y = pack_bf16x2(act[2], act[3]);
      *reinterpret_cast<uint2*>(
          act_out + static_cast<size_t>(t) * inter_loc + tile_n * 32 + r0) = ov;
    }
  }
}

// ---- Wave 167: DynamicToken FP8 Quant + Fused Clamped SwiGLU->FP8 ----------

__global__ void moe_bf16_to_fp8_dyn_token_kernel(
    const bf16* __restrict__ x, uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale, int m, int k) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const uint4* src =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * k);
  const int n_vec = k >> 3;  // 8 BF16 per uint4
  float amax = 0.0f;
  for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
    const uint4 raw = __ldg(src + i);
    const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = __bfloat1622float2(hh[p]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  __shared__ float sm_max[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  amax = warp_max_f32(amax);
  if (lane == 0) sm_max[warp] = amax;
  __syncthreads();
  __shared__ float sm_inv;
  if (threadIdx.x == 0) {
    float gmax = 0.0f;
    for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm_max[w]);
    const float sc = fmaxf(gmax / 448.0f, 1e-12f);
    x_scale[t] = sc;
    sm_inv = 1.0f / sc;
  }
  __syncthreads();
  const float inv = sm_inv;
  uint2* dst = reinterpret_cast<uint2*>(x_fp8 + static_cast<size_t>(t) * k);
  for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
    const uint4 raw = __ldg(src + i);
    const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(hh[0]);
    const float2 f1 = __bfloat1622float2(hh[1]);
    const float2 f2 = __bfloat1622float2(hh[2]);
    const float2 f3 = __bfloat1622float2(hh[3]);
    uint2 q;
    q.x = cvt_f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    q.y = cvt_f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
    dst[i] = q;
  }
}

// Single-pass register-resident clamped SwiGLU + DynamicToken FP8 quantizer:
// 1 warp per slot, 4 warps/CTA (128 threads), inter=576 (5 x 128B quads/lane).
__global__ void moe_fused_swiglu_fp8_quant_kernel(
    const bf16* __restrict__ gate_up, uint8_t* __restrict__ act_fp8,
    float* __restrict__ act_scale, int slots, int inter, float limit) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int s = blockIdx.x * 4 + warp;
  if (s >= slots) return;

  const bf16* row = gate_up + static_cast<size_t>(s) * (2 * inter);
  float vals[5][4];
  float amax = 0.0f;
#pragma unroll
  for (int it = 0; it < 5; ++it) {
    const int c = (it * 32 + lane) * 4;
    if (c < inter) {
      const uint2 gu = *reinterpret_cast<const uint2*>(row + c);
      const uint2 uu = *reinterpret_cast<const uint2*>(row + inter + c);
      const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gu);
      const __nv_bfloat162* uh = reinterpret_cast<const __nv_bfloat162*>(&uu);
      const float2 g0 = __bfloat1622float2(gh[0]);
      const float2 g1 = __bfloat1622float2(gh[1]);
      const float2 u0 = __bfloat1622float2(uh[0]);
      const float2 u1 = __bfloat1622float2(uh[1]);
      float gs[4] = {g0.x, g0.y, g1.x, g1.y};
      float us[4] = {u0.x, u0.y, u1.x, u1.y};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float g = gs[q];
        float u = us[q];
        if (limit > 0.0f) {
          g = fminf(g, limit);
          u = fmaxf(-limit, fminf(u, limit));
        }
        const float a = (g / (1.0f + expf(-g))) * u;
        vals[it][q] = a;
        amax = fmaxf(amax, fabsf(a));
      }
    }
  }
  amax = warp_max_f32(amax);
  const float sc = fmaxf(amax / 448.0f, 1e-12f);
  const float inv = 1.0f / sc;
  if (lane == 0) act_scale[s] = sc;

  uint32_t* dst = reinterpret_cast<uint32_t*>(
      act_fp8 + static_cast<size_t>(s) * inter);
#pragma unroll
  for (int it = 0; it < 5; ++it) {
    const int c = (it * 32 + lane) * 4;
    if (c < inter) {
      dst[c >> 2] = cvt_f32x4_to_e4m3x4(
          vals[it][0] * inv, vals[it][1] * inv,
          vals[it][2] * inv, vals[it][3] * inv);
    }
  }
}

// ---- Standalone Clamped SwiGLU for Shared Expert (prefill M > 8) ------------

__global__ void clamped_swiglu_kernel(const bf16* __restrict__ gate_up,
                                      bf16* __restrict__ out, int m, int inter,
                                      float limit) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = m * inter;
  if (idx >= total) return;
  const int t = idx / inter;
  const int c = idx - t * inter;
  const bf16* row = gate_up + static_cast<size_t>(t) * (2 * inter);
  float gate = __bfloat162float(row[c]);
  float up = __bfloat162float(row[inter + c]);
  if (limit > 0.0f) {
    gate = fminf(gate, limit);
    up = fmaxf(-limit, fminf(up, limit));
  }
  const float act = (gate / (1.0f + expf(-gate))) * up;
  out[static_cast<size_t>(t) * inter + c] = __float2bfloat16_rn(act);
}

}  // namespace

void repack_mxfp4_moe_w13_tc(const uint8_t* w1_raw, const uint8_t* s1_raw,
                             const uint8_t* w3_raw, const uint8_t* s3_raw,
                             Mxfp4MoeTcWeight dst, int expert_idx,
                             cudaStream_t stream) {
  const int n_blocks = (dst.inter_loc / 64) * 2;
  const int k_groups = dst.hidden / 32;
  const size_t n_scales = static_cast<size_t>(dst.inter_loc) * k_groups;
  if (dst.ws2_13 != nullptr) {
    compute_expert_ws2_w13_kernel<<<1, 256, 0, stream>>>(
        s1_raw, s3_raw, dst.ws2_13, n_scales, expert_idx, 1);
  }
  dim3 grid(k_groups * n_blocks, 1, 1);
  repack_mxfp4_w13_kernel<<<grid, 64, 0, stream>>>(
      w1_raw, s1_raw, w3_raw, s3_raw, dst.w13_tc, dst.s13_tc, dst.ws2_13,
      dst.hidden, dst.inter_loc, expert_idx, 1);
}

void repack_mxfp4_moe_w2_tc(const uint8_t* w2_raw, const uint8_t* s2_raw,
                            Mxfp4MoeTcWeight dst, int expert_idx,
                            cudaStream_t stream) {
  const int n_blocks = dst.hidden / 64;
  const int k_groups = dst.inter_loc / 32;
  const size_t n_scales = static_cast<size_t>(dst.hidden) * k_groups;
  if (dst.ws2_2 != nullptr) {
    compute_expert_ws2_w2_kernel<<<1, 256, 0, stream>>>(
        s2_raw, dst.ws2_2, n_scales, expert_idx, 1);
  }
  dim3 grid(k_groups * n_blocks, 1, 1);
  repack_mxfp4_w2_kernel<<<grid, 64, 0, stream>>>(
      w2_raw, s2_raw, dst.w2_tc, dst.s2_tc, dst.ws2_2, dst.hidden,
      dst.inter_loc, expert_idx, 1);
}

void repack_mxfp4_moe_all_tc(const uint8_t* w1_all, const uint8_t* s1_all,
                             const uint8_t* w3_all, const uint8_t* s3_all,
                             const uint8_t* w2_all, const uint8_t* s2_all,
                             Mxfp4MoeTcWeight dst, cudaStream_t stream) {
  const int n_blocks13 = (dst.inter_loc / 64) * 2;
  const int k_groups13 = dst.hidden / 32;
  if (dst.ws2_13 != nullptr) {
    compute_expert_ws2_w13_kernel<<<dst.num_experts, 256, 0, stream>>>(
        s1_all, s3_all, dst.ws2_13,
        static_cast<size_t>(dst.inter_loc) * k_groups13, 0, dst.num_experts);
  }
  repack_mxfp4_w13_kernel<<<dim3(k_groups13 * n_blocks13, dst.num_experts, 1),
                            64, 0, stream>>>(
      w1_all, s1_all, w3_all, s3_all, dst.w13_tc, dst.s13_tc, dst.ws2_13,
      dst.hidden, dst.inter_loc, 0, dst.num_experts);

  const int n_blocks2 = dst.hidden / 64;
  const int k_groups2 = dst.inter_loc / 32;
  if (dst.ws2_2 != nullptr) {
    compute_expert_ws2_w2_kernel<<<dst.num_experts, 256, 0, stream>>>(
        s2_all, dst.ws2_2, static_cast<size_t>(dst.hidden) * k_groups2, 0,
        dst.num_experts);
  }
  repack_mxfp4_w2_kernel<<<dim3(k_groups2 * n_blocks2, dst.num_experts, 1), 64,
                           0, stream>>>(
      w2_all, s2_all, dst.w2_tc, dst.s2_tc, dst.ws2_2, dst.hidden,
      dst.inter_loc, 0, dst.num_experts);
}

void launch_dsv41_moe_route(const bf16* x, const bf16* gate_w,
                            const float* bias, const float* bias_vl,
                            const uint8_t* is_image_mask, int m,
                            int num_experts, int top_k, float routed_scaling,
                            MoeWorkspace ws, cudaStream_t stream) {
  if (m <= 0) return;
  launch_dsv41_bf16_linear_f32(x, kHidden, gate_w, ws.router_logits,
                               num_experts, m, num_experts, kHidden, stream,
                               1.0f);
  launch_pdl(moe_route_topk_kernel, dim3(m, 1, 1), dim3(256, 1, 1), 0, stream,
             true, ws.router_logits, bias, bias_vl, is_image_mask, ws.topk_ids,
             ws.topk_weights, m, num_experts, top_k, routed_scaling);
}

void launch_dsv41_moe_routed(const bf16* x, Mxfp4MoeTcWeight w,
                             const bf16* shared_out, bf16* out, int m,
                             int top_k, float swiglu_limit, MoeWorkspace ws,
                             cudaStream_t stream,
                             const LamportRankMailbox* publish_mbox,
                             bool enable_pdl) {
  if (m <= 0) return;

  if (m <= kDecodeMaxM) {
    const int row_blocks13 = w.inter_loc / 64;
    const int chunks = w.hidden / kW13ChunkK;  // 4
    const int row_blocks2 = w.hidden / kRows2;  // 20
    const int max_union = std::min(m * top_k, w.num_experts);

    int* counters13 = ws.counters;
    int* counters2 = counters13 + ws.max_union * row_blocks13;

    launch_pdl(moe_w13_act_m8_kernel,
               dim3(max_union * row_blocks13 * chunks, 1, 1),
               dim3(kMoeThreads, 1, 1), 0, stream, enable_pdl, x, ws.topk_ids,
               m * top_k, m, w.hidden, w.num_experts, w.w13_tc, w.s13_tc,
               w.ws2_13, w.inter_loc, row_blocks13, chunks, ws.part13,
               ws.h_inter, counters13, swiglu_limit);

    const size_t xs2_bytes =
        static_cast<size_t>(w.inter_loc / 32) * kXSlabStride * sizeof(uint4);
    constexpr size_t kRed2Bytes = 2 * kDecodeMaxM * (kRows2 + 4) * sizeof(float);
    const size_t smem2 = std::max(xs2_bytes, kRed2Bytes);

    LamportRankMailbox mbox_val{};
    const bool pub =
        (publish_mbox != nullptr && publish_mbox->stage_state != nullptr);
    if (pub) mbox_val = *publish_mbox;

    auto ensure_w2_smem = [&](auto fn, std::atomic<uint32_t>& mask) {
      if (smem2 <= 20480) return;
      int dev = 0;
      cudaGetDevice(&dev);
      const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
      if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem2));
        if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
      }
    };
    static std::atomic<uint32_t> w2_mask_t{0}, w2_mask_f{0};

    if (pub) {
      ensure_w2_smem(moe_w2_sum_m8_kernel<true>, w2_mask_t);
      launch_pdl(moe_w2_sum_m8_kernel<true>, dim3(max_union * row_blocks2, 1, 1),
                 dim3(kMoeThreads, 1, 1), smem2, stream, enable_pdl,
                 ws.topk_weights, ws.topk_ids, top_k, m, w.num_experts,
                 w.w2_tc, w.s2_tc, w.ws2_2, w.inter_loc, w.hidden, row_blocks2,
                 ws.h_inter, ws.y_exp, counters2, shared_out, out, mbox_val);
    } else {
      ensure_w2_smem(moe_w2_sum_m8_kernel<false>, w2_mask_f);
      launch_pdl(moe_w2_sum_m8_kernel<false>,
                 dim3(max_union * row_blocks2, 1, 1), dim3(kMoeThreads, 1, 1),
                 smem2, stream, enable_pdl, ws.topk_weights, ws.topk_ids,
                 top_k, m, w.num_experts, w.w2_tc, w.s2_tc, w.ws2_2,
                 w.inter_loc, w.hidden, row_blocks2, ws.h_inter, ws.y_exp,
                 counters2, shared_out, out, mbox_val);
    }
    return;
  }

  // Wave 167 SOTA Prefill (M >= 16, TP=4 Backbone E=384, inter_loc=576, H=5120):
  // Humming 0.1.18 pure C++/CUDA Hopper SM90 FP8 WGMMA MXFP4 W4A8 (DynamicToken
  // FP8 activations + fused E8M0 scale + per-expert ws2, zero duplicate weights,
  // zero extra workspace, ~31.5 ms vs 55.4 ms W4A16 -> -24 ms!).
  static const bool kEnableHummingMoe = []() {
    const char* env = std::getenv("UMM_DSV41_HUMMING_MOE");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  const int slots = m * top_k;
  if (kEnableHummingMoe && m >= 16 && top_k == 6 && w.num_experts == 384 &&
      w.inter_loc == 576 && w.hidden == 5120 && w.ws2_13 != nullptr &&
      w.ws2_2 != nullptr) {
    // Reuse ws.prefill_x ([slots, 5120] BF16) with zero extra VRAM:
    //   [0]: gate_up_buf [slots, 1152] BF16
    //   [1]: x_fp8 [m, 5120] E4M3 + x_scale [m] FP32
    //   [2]: sorted_ids, expert_ids, num_tokens_padded, locks (Stream-K).
    auto align256 = [](size_t n) { return (n + 255u) & ~size_t{255u}; };
    uint8_t* xbase = reinterpret_cast<uint8_t*>(ws.prefill_x);
    size_t off = 0;
    bf16* gate_up_buf = reinterpret_cast<bf16*>(xbase + off);
    off += align256(static_cast<size_t>(slots) * 2 * w.inter_loc * sizeof(bf16));
    uint8_t* x_fp8 = xbase + off;
    off += align256(static_cast<size_t>(m) * w.hidden);
    float* x_scale = reinterpret_cast<float*>(xbase + off);
    off += align256(static_cast<size_t>(m) * sizeof(float));
    const size_t max_padded = static_cast<size_t>(slots) +
                              static_cast<size_t>(w.num_experts) * 16u;
    uint32_t* sorted_ids = reinterpret_cast<uint32_t*>(xbase + off);
    off += align256(max_padded * sizeof(uint32_t));
    const size_t max_blks = (max_padded + 15u) / 16u;
    uint32_t* expert_ids = reinterpret_cast<uint32_t*>(xbase + off);
    off += align256(max_blks * sizeof(uint32_t));
    uint32_t* num_tokens_padded = reinterpret_cast<uint32_t*>(xbase + off);
    off += 256u;
    constexpr size_t kLocksCount = 8192u;
    int32_t* locks = reinterpret_cast<int32_t*>(xbase + off);

    // Reuse ws.prefill_h ([slots, 576] BF16) as act_fp8 + act_scale (50.3% used!).
    uint8_t* hbase = reinterpret_cast<uint8_t*>(ws.prefill_h);
    uint8_t* act_fp8 = hbase;
    float* act_scale = reinterpret_cast<float*>(
        hbase + align256(static_cast<size_t>(slots) * w.inter_loc));

    cudaMemsetAsync(ws.expert_counts, 0, w.num_experts * sizeof(int), stream);
    cudaMemsetAsync(locks, 0, kLocksCount * sizeof(int32_t), stream);
    moe_bf16_to_fp8_dyn_token_kernel<<<m, 256, 0, stream>>>(
        x, x_fp8, x_scale, m, w.hidden);
    moe_prefill_count_kernel<<<(slots + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, slots, w.num_experts, ws.expert_counts);
    moe_humming_prefix_blocks_kernel<<<1, 512, 0, stream>>>(
        ws.expert_counts, ws.expert_offsets, num_tokens_padded, w.num_experts);
    moe_humming_fill_meta_kernel<<<w.num_experts, 64, 0, stream>>>(
        ws.expert_counts, ws.expert_offsets, sorted_ids, expert_ids,
        w.num_experts, slots);
    moe_humming_scatter_ids_kernel<<<(slots + 255) / 256, 256, 0, stream>>>(
        ws.topk_ids, slots, w.num_experts, ws.expert_counts, ws.expert_offsets,
        sorted_ids);

    // 1. W13 W4A8: x_fp8[m, 5120] -> gate_up[slots, 1152] BF16 directly!
    launch_dsv41_humming_moe_w13_tp4(
        x_fp8, x_scale, w.w13_tc, w.s13_tc, w.ws2_13, gate_up_buf, sorted_ids,
        expert_ids, num_tokens_padded, locks, m, top_k, stream);

    // 2. Fused Clamped SwiGLU + DynamicToken FP8 quant: gate_up -> act_fp8+scale
    moe_fused_swiglu_fp8_quant_kernel<<<(slots + 3) / 4, 128, 0, stream>>>(
        gate_up_buf, act_fp8, act_scale, slots, w.inter_loc, swiglu_limit);

    // 3. W2 W4A8: act_fp8[slots, 576] -> prefill_y[slots, 5120] BF16 directly!
    launch_dsv41_humming_moe_w2_tp4(
        act_fp8, act_scale, w.w2_tc, w.s2_tc, w.ws2_2, ws.prefill_y,
        sorted_ids, expert_ids, num_tokens_padded, slots, stream);

    // 4. Vectorized weighted reduce + shared_out (contiguous flat slots!)
    moe_prefill_reduce_kernel<<<m, 320, 0, stream>>>(
        ws.prefill_y, ws.token_map, nullptr, ws.topk_weights, shared_out, out,
        m, top_k, w.hidden);
    return;
  }

  // Prefill (M > 8) generic fallback (DSpark E=128, TP=1, or unit tests):
  cudaMemsetAsync(ws.expert_counts, 0, w.num_experts * sizeof(int), stream);
  moe_prefill_count_kernel<<<(slots + 255) / 256, 256, 0, stream>>>(
      ws.topk_ids, slots, w.num_experts, ws.expert_counts);
  moe_prefill_prefix_kernel<<<1, 512, 0, stream>>>(
      ws.expert_counts, ws.expert_offsets, w.num_experts);
  moe_prefill_scatter_v2_kernel<<<slots, 256, 0, stream>>>(
      x, ws.topk_ids, m, top_k, w.hidden, ws.expert_counts, ws.expert_offsets,
      ws.weight_slot, ws.prefill_x);

  const int row_blocks13 = w.inter_loc / 64;
  // Wave 163: Expert-count-aware tile selection verified on Hopper H20 SM90!
  const int64_t avg_num = static_cast<int64_t>(m) * top_k;
  const int64_t den = std::max<int64_t>(1, w.num_experts);
  const bool compact13 = (avg_num <= den * 8);
  const int sub13 = compact13 ? 1 : kPrefillSub;
  const size_t smem13 =
      static_cast<size_t>(sub13) * (kW13ChunkSlabs / 2) *
      kXSlabStride * sizeof(uint4);
  static std::atomic<uint32_t> mask_pf13_1{0}, mask_pf13_4{0};
  {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    auto optin = [&](auto fn, size_t bytes, std::atomic<uint32_t>& mask) {
      if (bit && !(mask.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(bytes));
        mask.fetch_or(bit, std::memory_order_relaxed);
      }
    };
    if (compact13)
      optin(moe_prefill_w13_kernel<1>, smem13, mask_pf13_1);
    else
      optin(moe_prefill_w13_kernel<kPrefillSub>, smem13, mask_pf13_4);
  }
  if (compact13) {
    moe_prefill_w13_kernel<1><<<dim3(row_blocks13, w.num_experts, 1), 256,
                                smem13, stream>>>(
        ws.prefill_x, ws.expert_offsets, w.num_experts, w.w13_tc, w.s13_tc,
        w.ws2_13, w.hidden, w.inter_loc, ws.prefill_h, swiglu_limit);
  } else {
    moe_prefill_w13_kernel<kPrefillSub><<<dim3(row_blocks13, w.num_experts, 1),
                                         256, smem13, stream>>>(
        ws.prefill_x, ws.expert_offsets, w.num_experts, w.w13_tc, w.s13_tc,
        w.ws2_13, w.hidden, w.inter_loc, ws.prefill_h, swiglu_limit);
  }

  const int row_blocks2 = w.hidden / kRows2;
  const bool compact2 = compact13;
  const int sub2 = compact2 ? 1 : kPrefillSub;
  const size_t xs2_bytes =
      static_cast<size_t>(sub2) * (w.inter_loc / 32) * kXSlabStride *
      sizeof(uint4);
  constexpr size_t kRed2Bytes = 2 * kDecodeMaxM * (kRows2 + 4) * sizeof(float);
  const size_t smem2 = std::max(xs2_bytes, kRed2Bytes);
  static std::atomic<uint32_t> mask_pf2_1{0}, mask_pf2_4{0};
  {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    auto optin = [&](auto fn, std::atomic<uint32_t>& mask) {
      if (bit && !(mask.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem2));
        mask.fetch_or(bit, std::memory_order_relaxed);
      }
    };
    if (compact2)
      optin(moe_prefill_w2_kernel<1>, mask_pf2_1);
    else
      optin(moe_prefill_w2_kernel<kPrefillSub>, mask_pf2_4);
  }
  if (compact2) {
    moe_prefill_w2_kernel<1><<<dim3(row_blocks2, w.num_experts, 1), 256,
                               smem2, stream>>>(
        ws.prefill_h, ws.expert_offsets, w.num_experts, w.w2_tc, w.s2_tc,
        w.ws2_2, w.inter_loc, w.hidden, ws.prefill_y);
  } else {
    moe_prefill_w2_kernel<kPrefillSub><<<dim3(row_blocks2, w.num_experts, 1),
                                        256, smem2, stream>>>(
        ws.prefill_h, ws.expert_offsets, w.num_experts, w.w2_tc, w.s2_tc,
        w.ws2_2, w.inter_loc, w.hidden, ws.prefill_y);
  }

  moe_prefill_reduce_kernel<<<m, 320, 0, stream>>>(
      ws.prefill_y, ws.token_map, ws.weight_slot, ws.topk_weights, shared_out,
      out, m, top_k, w.hidden);
}

void launch_dsv41_clamped_swiglu(const bf16* gate_up, bf16* out, int m,
                                 int inter, float limit, cudaStream_t stream) {
  const int total = m * inter;
  if (total <= 0) return;
  clamped_swiglu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      gate_up, out, m, inter, limit);
}

void launch_dsv41_shared_mlp(const bf16* x, Mxfp8TcWeight w13_shared,
                             Mxfp8TcWeight w2_shared, bf16* inter_buf,
                             bf16* out, int m, float swiglu_limit,
                             DenseSplitKWorkspace dense_ws,
                             cudaStream_t stream, bool enable_pdl) {
  if (m <= 0) return;
  const int inter_loc = w2_shared.k;
  if (m <= kDecodeMaxM && (inter_loc % 32) == 0 && (w13_shared.k % 32) == 0 &&
      w13_shared.n == 2 * inter_loc) {
    const int tiles = inter_loc / 32;
    const int k_groups = w13_shared.k / 32;
    const int max_sk = (dense_ws.part && dense_ws.counters &&
                        tiles <= dense_ws.max_tiles)
                           ? dense_ws.max_sk
                           : 1;
    const int min_sk = std::max(1, (k_groups + 59) / 60);
    int sk = min_sk;
    if (tiles < 312) {
      int wave_sk = 312 / tiles;
      while (wave_sk > min_sk && (k_groups / wave_sk) < 6) --wave_sk;
      sk = std::max(sk, wave_sk);
    }
    sk = std::max(1, std::min(sk, max_sk));
    const int max_cg = (k_groups + sk - 1) / sk;
    const size_t xs_bytes =
        static_cast<size_t>(max_cg) * kXSlabStride * sizeof(uint4);
    constexpr size_t kRedBytes = 4 * kDecodeMaxM * 68 * sizeof(float);
    const size_t smem_bytes = std::max(xs_bytes, kRedBytes);

    auto ensure_sh_smem = [&](auto fn, std::atomic<uint32_t>& mask) {
      if (smem_bytes <= 30720) return;
      int dev = 0;
      cudaGetDevice(&dev);
      const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
      if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes));
        if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
      }
    };
    static std::atomic<uint32_t> sh_mask_f{0}, sh_mask_t{0};
    if (sk == 1) {
      ensure_sh_smem(shared_w13_swiglu_m8_kernel<false>, sh_mask_f);
      launch_pdl(shared_w13_swiglu_m8_kernel<false>, dim3(tiles, 1, 1),
                 dim3(256, 1, 1), smem_bytes, stream, enable_pdl, x,
                 w13_shared.w_tc, w13_shared.scale_tc, inter_buf, m, inter_loc,
                 w13_shared.k, 1, swiglu_limit, dense_ws.part,
                 dense_ws.counters);
    } else {
      ensure_sh_smem(shared_w13_swiglu_m8_kernel<true>, sh_mask_t);
      launch_pdl(shared_w13_swiglu_m8_kernel<true>, dim3(tiles, sk, 1),
                 dim3(256, 1, 1), smem_bytes, stream, enable_pdl, x,
                 w13_shared.w_tc, w13_shared.scale_tc, inter_buf, m, inter_loc,
                 w13_shared.k, sk, swiglu_limit, dense_ws.part,
                 dense_ws.counters);
    }
    launch_dsv41_mxfp8_gemm(inter_buf, inter_loc, w2_shared, out, kHidden, m,
                            dense_ws, stream, 0, 0, nullptr, enable_pdl);
    return;
  }

  bf16* gate_up_buf = inter_buf;
  bf16* act_buf = inter_buf + static_cast<size_t>(m) * (2 * inter_loc);
  launch_dsv41_mxfp8_gemm(x, kHidden, w13_shared, gate_up_buf, 2 * inter_loc, m,
                          dense_ws, stream, 0, 0, nullptr, enable_pdl);
  launch_dsv41_clamped_swiglu(gate_up_buf, act_buf, m, inter_loc, swiglu_limit,
                              stream);
  launch_dsv41_mxfp8_gemm(act_buf, inter_loc, w2_shared, out, kHidden, m,
                          dense_ws, stream, 0, 0, nullptr, enable_pdl);
}

}  // namespace umminfer::dsv41::kernels
