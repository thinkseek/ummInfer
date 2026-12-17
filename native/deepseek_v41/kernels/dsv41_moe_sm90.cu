// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 MXFP4 MoE + Router + Shared Expert implementation.
#include "dsv41_moe_sm90.cuh"
#include "dsv41_dense_fp8_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>

namespace umminfer::dsv41::kernels {

namespace {

// ---- Load-time GPU MXFP4 Repack (zero padding, exact m16n8k16 layout) -------

__device__ __forceinline__ uint32_t get_fp4_nibble(const uint8_t* row, int k) {
  const uint8_t b = row[k >> 1];
  return (k & 1) ? static_cast<uint32_t>(b >> 4)
                 : static_cast<uint32_t>(b & 0xFu);
}

__device__ __forceinline__ uint32_t pack_lane_m16_fp4(
    const uint8_t* row_lo, const uint8_t* row_hi, int k0, int c) {
  const uint32_t n0 = get_fp4_nibble(row_lo, k0 + 2 * c);
  const uint32_t n1 = get_fp4_nibble(row_lo, k0 + 2 * c + 8);
  const uint32_t n2 = get_fp4_nibble(row_hi, k0 + 2 * c);
  const uint32_t n3 = get_fp4_nibble(row_hi, k0 + 2 * c + 8);
  const uint32_t n4 = get_fp4_nibble(row_lo, k0 + 2 * c + 1);
  const uint32_t n5 = get_fp4_nibble(row_lo, k0 + 2 * c + 9);
  const uint32_t n6 = get_fp4_nibble(row_hi, k0 + 2 * c + 1);
  const uint32_t n7 = get_fp4_nibble(row_hi, k0 + 2 * c + 9);
  return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) |
         (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
}

// Repacks one expert's w1 (gate) + w3 (up) [inter_loc, hidden/2] and scales
// [inter_loc, hidden/32] into w13_tc[e][slab][2*rb + half][lane] and
// s13_tc[e][grp][2*rb + half][g].
__global__ void repack_mxfp4_w13_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    uint4* __restrict__ w13_tc, uint2* __restrict__ s13_tc, int hidden,
    int inter_loc, int expert_base, int num_experts_batch) {
  const int row_blocks = inter_loc / 64;
  const int n_blocks = row_blocks * 2;  // interleaved gate (2*rb), up (2*rb+1)
  const int k_slabs = hidden / 16;
  const int k_groups = hidden / 32;
  const int e_off = blockIdx.y;
  if (e_off >= num_experts_batch) return;
  const int e = expert_base + e_off;

  const int idx = blockIdx.x;  // slab * n_blocks + blk
  const int slab = idx / n_blocks;
  const int blk = idx - slab * n_blocks;
  const int rb = blk >> 1;
  const int is_up = blk & 1;

  const int lane = threadIdx.x;  // 0..31
  const int g = lane >> 2;       // 0..7
  const int c = lane & 3;        // 0..3
  const int k0 = slab * 16;

  const uint8_t* src_w =
      (is_up ? w3 : w1) +
      static_cast<size_t>(e_off) * inter_loc * (hidden / 2);
  const uint8_t* src_s =
      (is_up ? s3 : s1) + static_cast<size_t>(e_off) * inter_loc * k_groups;

  uint32_t q[4];
  uint8_t sb[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r_lo = rb * 64 + i * 16 + g;
    const int r_hi = r_lo + 8;
    q[i] = pack_lane_m16_fp4(src_w + static_cast<size_t>(r_lo) * (hidden / 2),
                             src_w + static_cast<size_t>(r_hi) * (hidden / 2),
                             k0, c);
    if ((slab & 1) == 0 && c == 0) {
      const int grp = slab >> 1;
      sb[2 * i + 0] = src_s[static_cast<size_t>(r_lo) * k_groups + grp];
      sb[2 * i + 1] = src_s[static_cast<size_t>(r_hi) * k_groups + grp];
    }
  }
  const size_t dst_tile =
      (static_cast<size_t>(e) * k_slabs + slab) * n_blocks + blk;
  w13_tc[dst_tile * 32 + lane] = make_uint4(q[0], q[1], q[2], q[3]);
  if ((slab & 1) == 0 && c == 0) {
    const int grp = slab >> 1;
    const size_t s_tile =
        (static_cast<size_t>(e) * k_groups + grp) * n_blocks + blk;
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s13_tc[s_tile * 8 + g] = make_uint2(sx, sy);
  }
}

__global__ void repack_mxfp4_w2_kernel(
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    uint4* __restrict__ w2_tc, uint2* __restrict__ s2_tc, int hidden,
    int inter_loc, int expert_base, int num_experts_batch) {
  const int n_blocks = hidden / 64;
  const int k_slabs = inter_loc / 16;
  const int k_groups = inter_loc / 32;
  const int e_off = blockIdx.y;
  if (e_off >= num_experts_batch) return;
  const int e = expert_base + e_off;

  const int idx = blockIdx.x;  // slab * n_blocks + rb
  const int slab = idx / n_blocks;
  const int rb = idx - slab * n_blocks;
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = slab * 16;

  const uint8_t* src_w =
      w2 + static_cast<size_t>(e_off) * hidden * (inter_loc / 2);
  const uint8_t* src_s =
      s2 + static_cast<size_t>(e_off) * hidden * k_groups;

  uint32_t q[4];
  uint8_t sb[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r_lo = rb * 64 + i * 16 + g;
    const int r_hi = r_lo + 8;
    q[i] = pack_lane_m16_fp4(
        src_w + static_cast<size_t>(r_lo) * (inter_loc / 2),
        src_w + static_cast<size_t>(r_hi) * (inter_loc / 2), k0, c);
    if ((slab & 1) == 0 && c == 0) {
      const int grp = slab >> 1;
      sb[2 * i + 0] = src_s[static_cast<size_t>(r_lo) * k_groups + grp];
      sb[2 * i + 1] = src_s[static_cast<size_t>(r_hi) * k_groups + grp];
    }
  }
  const size_t dst_tile =
      (static_cast<size_t>(e) * k_slabs + slab) * n_blocks + rb;
  w2_tc[dst_tile * 32 + lane] = make_uint4(q[0], q[1], q[2], q[3]);
  if ((slab & 1) == 0 && c == 0) {
    const int grp = slab >> 1;
    const size_t s_tile =
        (static_cast<size_t>(e) * k_groups + grp) * n_blocks + rb;
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s2_tc[s_tile * 8 + g] = make_uint2(sx, sy);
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
  for (int e = tid; e < num_experts; e += blockDim.x) {
    const float z = lrow[e];
    // F.softplus(z, beta=1, threshold=20).sqrt()
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    const float s = sqrtf(fmaxf(sp, 0.0f));
    sm_scores[e] = s;
    sm_biased[e] = s + (bptr ? bptr[e] : 0.0f);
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
      const int e = __ldg(topk_ids + i);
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

// ---- MXFP4 64-row x 32-K group MMA helper -----------------------------------

__device__ __forceinline__ void mxfp4_tile_group_m8(
    float (&acc)[4][4], const uint4& w0, const uint4& w1, const uint2& x0,
    const uint2& x1, const float4 (&sc)[2]) {
  const uint32_t w[2][4] = {{w0.x, w0.y, w0.z, w0.w},
                            {w1.x, w1.y, w1.z, w1.w}};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t a[4];
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    dequant_e2m1(w[0][i], a);
    mma_m16n8k16_f16(t, a, x0.x, x0.y);
    dequant_e2m1(w[1][i], a);
    mma_m16n8k16_f16(t, a, x1.x, x1.y);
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

__global__ void __launch_bounds__(kMoeThreads, 4) moe_w13_act_m8_kernel(
    const bf16* __restrict__ x, const int* __restrict__ topk_ids, int slots,
    int tokens, int hidden, int num_experts, const uint4* __restrict__ w13_tc,
    const uint2* __restrict__ s13_tc, int inter_loc, int row_blocks, int chunks,
    float* __restrict__ part, bf16* __restrict__ h_inter,
    int* __restrict__ counters, float swiglu_limit) {
  pdl_launch_dependents();

  __shared__ Union384 u;
  __shared__ union {
    uint4 xs[(kW13ChunkSlabs / 2) * 32];       // 20,480 B
    float red[4][kDecodeMaxM][kRows13 + 4];   // 16,896 B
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
  const int k_slabs = hidden / 16;
  const int k_groups = hidden / 32;
  const int blk = rb * 2 + half;
  const int grp0 = chunk * (kW13ChunkK / 32) + quarter * kW13WarpGroups;

  const size_t w_e_base = static_cast<size_t>(e) * k_slabs;
  const size_t s_e_base = static_cast<size_t>(e) * k_groups;

  // Ping-pong register pipeline at 4 CTAs/SM (20.6 KB SMEM, 64 regs, 0 spills!).
  auto ld_grp = [&](int j, uint4& o0, uint4& o1, uint2& os) {
    const int gn = grp0 + j;
    const size_t wb = (w_e_base + gn * 2) * n_blocks + blk;
    const size_t sb = (s_e_base + gn) * n_blocks + blk;
    o0 = ldg_stream_u4(w13_tc + wb * 32 + lane);
    o1 = ldg_stream_u4(w13_tc + (wb + n_blocks) * 32 + lane);
    os = ldg_nc_u2(s13_tc + sb * 8 + g);
  };
  uint4 a0, a1, b0, b1;
  uint2 as, bs;
  ld_grp(0, a0, a1, as);
  ld_grp(1, b0, b1, bs);

  const bf16* x_row = x + static_cast<size_t>(warp) * hidden + chunk * kW13ChunkK;
  const float inv_w =
      stage_token_slabs_m8(sm.xs, kW13ChunkSlabs, warp, warp < tokens, x_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  float acc[4][4] = {};
#pragma unroll
  for (int j = 0; j < kW13WarpGroups; j += 2) {
    float4 sc[2];
    e8m0x8_to_float(as, sc);
    const int sl0 = quarter * (2 * kW13WarpGroups) + 2 * j;
    mxfp4_tile_group_m8(acc, a0, a1, x_slab_m8(sm.xs, sl0, lane),
                        x_slab_m8(sm.xs, sl0 + 1, lane), sc);
    if (j + 2 < kW13WarpGroups) ld_grp(j + 2, a0, a1, as);

    e8m0x8_to_float(bs, sc);
    const int sl1 = quarter * (2 * kW13WarpGroups) + 2 * (j + 1);
    mxfp4_tile_group_m8(acc, b0, b1, x_slab_m8(sm.xs, sl1, lane),
                        x_slab_m8(sm.xs, sl1 + 1, lane), sc);
    if (j + 3 < kW13WarpGroups) ld_grp(j + 3, b0, b1, bs);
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

  const size_t group = static_cast<size_t>(d) * row_blocks + rb;
  float* pp = part + (group * chunks + chunk) * (kDecodeMaxM * kRows13);
  for (int i = threadIdx.x; i < tokens * kRows13; i += kMoeThreads) {
    const int t = i / kRows13;
    const int r = i - t * kRows13;
    const float sum =
        sm.red[0][t][r] + sm.red[1][t][r] + sm.red[2][t][r] + sm.red[3][t][r];
    pp[t * kRows13 + r] = sum * (16384.0f * sm_inv[t]);
  }

  if (!arrive_last_cta(counters + group, chunks)) return;

  const float* pb = part + group * chunks * (kDecodeMaxM * kRows13);
  for (int i = threadIdx.x; i < tokens * 64; i += kMoeThreads) {
    const int t = i >> 6;
    const int r = i & 63;
    float gate = 0.0f;
    float up = 0.0f;
    for (int s = 0; s < chunks; ++s) {
      const float* p = pb + (s * kDecodeMaxM + t) * kRows13;
      gate += ldg_cg_f32(p + r);
      up += ldg_cg_f32(p + 64 + r);
    }
    // Exact DeepSeek-V4.1 clamped SwiGLU (gate clamped above, up clamped both).
    gate = bf16_round_f32(gate);
    up = bf16_round_f32(up);
    if (swiglu_limit > 0.0f) {
      gate = fminf(gate, swiglu_limit);
      up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
    }
    const float act = (gate / (1.0f + expf(-gate))) * up;
    h_inter[(static_cast<size_t>(d) * kDecodeMaxM + t) * inter_loc + rb * 64 +
            r] = __float2bfloat16_rn(act);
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
    const uint2* __restrict__ s2_tc, int inter_loc, int hidden, int row_blocks,
    const bf16* __restrict__ h_inter, bf16* __restrict__ y_exp,
    int* __restrict__ counters, const bf16* __restrict__ shared_out,
    bf16* __restrict__ out, LamportRankMailbox mbox) {
  constexpr int kRedStride = kRows2 + 4;
  __shared__ Union384 u;
  __shared__ float sm_inv[kDecodeMaxM];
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

  const size_t w_e_base = static_cast<size_t>(e) * k_slabs;
  const size_t s_e_base = static_cast<size_t>(e) * k_groups;

  // 1-group prefetch BEFORE pdl_wait() -> <= 64 regs, ZERO spills, 4 CTAs/SM!
  uint4 w0{}, w1{};
  uint2 ws{};
  if (half_groups > 0) {
    const size_t wb0 = (w_e_base + grp0 * 2) * n_blocks + n_blk;
    const size_t sb0 = (s_e_base + grp0) * n_blocks + n_blk;
    w0 = ldg_stream_u4(w2_tc + wb0 * 32 + lane);
    w1 = ldg_stream_u4(w2_tc + (wb0 + n_blocks) * 32 + lane);
    ws = ldg_nc_u2(s2_tc + sb0 * 8 + g);
  }

  pdl_wait();

  const bf16* h_row =
      h_inter + (static_cast<size_t>(d) * kDecodeMaxM + warp) * inter_loc;
  const float inv_w =
      stage_token_slabs_m8(sm_xs, k_slabs, warp, warp < tokens, h_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  float acc[4][4] = {};
  for (int j = 0; j < half_groups; ++j) {
    float4 sc[2];
    e8m0x8_to_float(ws, sc);
    const int s_local = (grp0 + j) * 2;
    mxfp4_tile_group_m8(acc, w0, w1, x_slab_m8(sm_xs, s_local, lane),
                        x_slab_m8(sm_xs, s_local + 1, lane), sc);
    if (j + 1 < half_groups) {
      const int gn = grp0 + j + 1;
      const size_t wbn = (w_e_base + gn * 2) * n_blocks + n_blk;
      const size_t sbn = (s_e_base + gn) * n_blocks + n_blk;
      w0 = ldg_stream_u4(w2_tc + wbn * 32 + lane);
      w1 = ldg_stream_u4(w2_tc + (wbn + n_blocks) * 32 + lane);
      ws = ldg_nc_u2(s2_tc + sbn * 8 + g);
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

  bf16* yd =
      y_exp + static_cast<size_t>(d) * kDecodeMaxM * hidden + rb * kRows2;
  for (int i = threadIdx.x; i < tokens * kRows2; i += kMoeThreads) {
    const int t = i / kRows2;
    const int r = i - t * kRows2;
    const float v = (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
                     sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r]) *
                    (16384.0f * sm_inv[t]);
    yd[static_cast<size_t>(t) * hidden + r] = __float2bfloat16_rn(v);
  }

  if (!arrive_last_cta(counters + rb, num_union)) return;

  uint32_t stage = 0;
  if constexpr (kPublish) {
    stage = ld_volatile_u32(mbox.stage_state + 0);
  }
  const uint16_t* ys = reinterpret_cast<const uint16_t*>(y_exp);
  for (int i = threadIdx.x; i < tokens * kRows2; i += kMoeThreads) {
    const int t = i / kRows2;
    const int col = rb * kRows2 + (i - t * kRows2);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int dk = union_rank_384(u, topk_ids[t * top_k + k]);
      // L2-cached load across CTAs
      uint16_t bits;
      const uint16_t* ptr =
          ys + (static_cast<size_t>(dk) * kDecodeMaxM + t) * hidden + col;
      asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(bits) : "l"(ptr));
      sum += topk_weights[t * top_k + k] *
             __bfloat162float(__ushort_as_bfloat16(bits));
    }
    if (shared_out != nullptr) {
      sum += __bfloat162float(shared_out[static_cast<size_t>(t) * hidden + col]);
    }
    const bf16 bv = __float2bfloat16_rn(sum);
    out[static_cast<size_t>(t) * hidden + col] = bv;
    if constexpr (kPublish) {
      uint16_t obits = __bfloat16_as_ushort(bv);
      if (obits == kBf16NegZero) obits = 0u;
      const size_t midx =
          (static_cast<size_t>(stage * mbox.tp_world + mbox.tp_rank) *
               mbox.capacity_m +
           t) *
              kHidden +
          col;
      if (mbox.mcast) {
        mbox.mcast[midx] = obits;
      } else {
        for (int r = 0; r < mbox.tp_world; ++r) mbox.peers[r][midx] = obits;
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

__global__ void moe_prefill_prefix_kernel(int* __restrict__ counts,
                                          int* __restrict__ offsets,
                                          int num_experts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < num_experts; ++e) {
      offsets[e] = acc;
      acc += counts[e];
      counts[e] = 0;  // reset to serve as scatter cursor
    }
    offsets[num_experts] = acc;
  }
}

// Each CTA computes up to 8 tokens of one expert `e` for one 64-row gate+up
// block `rb`, over full hidden=5120 in 4 K-steps of 1280.
__global__ void __launch_bounds__(256, 2) moe_prefill_w13_kernel(
    const bf16* __restrict__ prefill_x, const int* __restrict__ offsets,
    int num_experts, const uint4* __restrict__ w13_tc,
    const uint2* __restrict__ s13_tc, int hidden, int inter_loc,
    bf16* __restrict__ prefill_h, float swiglu_limit) {
  const int row_blocks = inter_loc / 64;
  const int n_blocks = row_blocks * 2;
  const int k_slabs = hidden / 16;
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
  const int blk = rb * 2 + half;

  __shared__ uint4 sm_xs[(kW13ChunkSlabs / 2) * 32];
  __shared__ float sm_red[4][kDecodeMaxM][kRows13 + 4];
  __shared__ float sm_inv[kDecodeMaxM];

  const int chunks = hidden / kW13ChunkK;
  for (int base = 0; base < count; base += kDecodeMaxM) {
    const int n_tok = min(kDecodeMaxM, count - base);
    float tot_gate[kDecodeMaxM];
    float tot_up[kDecodeMaxM];
    // Accumulate full K in registers via sm_red across chunks.
    float acc_total[4][4] = {};
    for (int ch = 0; ch < chunks; ++ch) {
      const bf16* x_row =
          prefill_x + static_cast<size_t>(start + base + warp) * hidden +
          ch * kW13ChunkK;
      const float inv_w =
          stage_token_slabs_m8(sm_xs, kW13ChunkSlabs, warp, warp < n_tok, x_row);
      if (lane == 0) sm_inv[warp] = inv_w;
      __syncthreads();

      const int grp0 = ch * (kW13ChunkK / 32) + quarter * kW13WarpGroups;
      float acc[4][4] = {};
      for (int j = 0; j < kW13WarpGroups; ++j) {
        const int gn = grp0 + j;
        const size_t wbn =
            (static_cast<size_t>(e) * k_slabs + gn * 2) * n_blocks + blk;
        const size_t sbn =
            (static_cast<size_t>(e) * k_groups + gn) * n_blocks + blk;
        const uint4 w0 = ldg_stream_u4(w13_tc + wbn * 32 + lane);
        const uint4 w1 = ldg_stream_u4(w13_tc + (wbn + n_blocks) * 32 + lane);
        float4 sc[2];
        e8m0x8_to_float(ldg_nc_u2(s13_tc + sbn * 8 + g), sc);
        const int s_local = quarter * (2 * kW13WarpGroups) + 2 * j;
        mxfp4_tile_group_m8(acc, w0, w1, x_slab_m8(sm_xs, s_local, lane),
                            x_slab_m8(sm_xs, s_local + 1, lane), sc);
      }
      // Undo per-chunk inv_w before accumulating across chunks.
      const float sc0 = 16384.0f * sm_inv[2 * c];
      const float sc1 = 16384.0f * sm_inv[2 * c + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc_total[i][0] += acc[i][0] * sc0;
        acc_total[i][1] += acc[i][1] * sc1;
        acc_total[i][2] += acc[i][2] * sc0;
        acc_total[i][3] += acc[i][3] * sc1;
      }
      __syncthreads();
    }
    (void)tot_gate;
    (void)tot_up;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = half * 64 + i * 16 + g;
      sm_red[quarter][2 * c][row] = acc_total[i][0];
      sm_red[quarter][2 * c + 1][row] = acc_total[i][1];
      sm_red[quarter][2 * c][row + 8] = acc_total[i][2];
      sm_red[quarter][2 * c + 1][row + 8] = acc_total[i][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_tok * 64; i += blockDim.x) {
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
      prefill_h[static_cast<size_t>(start + base + t) * inter_loc + rb * 64 +
                r] = __float2bfloat16_rn(act);
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256, 2) moe_prefill_w2_kernel(
    const bf16* __restrict__ prefill_h, const int* __restrict__ offsets,
    int num_experts, const uint4* __restrict__ w2_tc,
    const uint2* __restrict__ s2_tc, int inter_loc, int hidden,
    bf16* __restrict__ prefill_y) {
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

  extern __shared__ uint8_t smem_raw[];
  uint4* sm_xs = reinterpret_cast<uint4*>(smem_raw);
  float* sm_red = reinterpret_cast<float*>(smem_raw);
  __shared__ float sm_inv[kDecodeMaxM];
  constexpr int kRedStride = kRows2 + 4;

  for (int base = 0; base < count; base += kDecodeMaxM) {
    const int n_tok = min(kDecodeMaxM, count - base);
    const bf16* h_row =
        prefill_h + static_cast<size_t>(start + base + warp) * inter_loc;
    const float inv_w =
        stage_token_slabs_m8(sm_xs, k_slabs, warp, warp < n_tok, h_row);
    if (lane == 0) sm_inv[warp] = inv_w;
    __syncthreads();

    float acc[4][4] = {};
    for (int j = 0; j < half_groups; ++j) {
      const int gn = grp0 + j;
      const size_t wbn =
          (static_cast<size_t>(e) * k_slabs + gn * 2) * n_blocks + n_blk;
      const size_t sbn =
          (static_cast<size_t>(e) * k_groups + gn) * n_blocks + n_blk;
      const uint4 w0 = ldg_stream_u4(w2_tc + wbn * 32 + lane);
      const uint4 w1 = ldg_stream_u4(w2_tc + (wbn + n_blocks) * 32 + lane);
      float4 sc[2];
      e8m0x8_to_float(ldg_nc_u2(s2_tc + sbn * 8 + g), sc);
      mxfp4_tile_group_m8(acc, w0, w1, x_slab_m8(sm_xs, gn * 2, lane),
                          x_slab_m8(sm_xs, gn * 2 + 1, lane), sc);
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
    for (int i = threadIdx.x; i < n_tok * kRows2; i += blockDim.x) {
      const int t = i / kRows2;
      const int r = i - t * kRows2;
      const float v =
          (sm_red[0 * (kDecodeMaxM * kRedStride) + t * kRedStride + r] +
           sm_red[1 * (kDecodeMaxM * kRedStride) + t * kRedStride + r]) *
          (16384.0f * sm_inv[t]);
      prefill_y[static_cast<size_t>(start + base + t) * hidden + rb * kRows2 +
                r] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

__global__ void moe_prefill_reduce_kernel(
    const bf16* __restrict__ prefill_y, const int* __restrict__ token_map,
    const int* __restrict__ weight_slot, const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out, bf16* __restrict__ out, int tokens,
    int top_k, int hidden) {
  // Build reverse map on the fly? Better: atomicAdd into FP32 or deterministic
  // slot-gather? Here we use a lightweight direct reverse map in SMEM/global?
  // Wait: slots = tokens * top_k. Even cleaner: per-token CTA scanning would be
  // O(tokens*top_k). Instead we write rev_slot[flat] = dst_slot during scatter!
  // Implemented below via weight_slot carrying rev_slot[flat] = dst_slot!
  const int t = blockIdx.x;
  if (t >= tokens) return;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int flat = t * top_k + k;
      const int slot = weight_slot[flat];
      sum += topk_weights[flat] *
             __bfloat162float(prefill_y[static_cast<size_t>(slot) * hidden + col]);
    }
    if (shared_out != nullptr) {
      sum += __bfloat162float(shared_out[static_cast<size_t>(t) * hidden + col]);
    }
    out[static_cast<size_t>(t) * hidden + col] = __float2bfloat16_rn(sum);
  }
  (void)token_map;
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

// ---- Standalone Clamped SwiGLU for Shared Expert ----------------------------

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
  const int k_slabs = dst.hidden / 16;
  dim3 grid(k_slabs * n_blocks, 1, 1);
  repack_mxfp4_w13_kernel<<<grid, 32, 0, stream>>>(
      w1_raw, s1_raw, w3_raw, s3_raw, dst.w13_tc, dst.s13_tc, dst.hidden,
      dst.inter_loc, expert_idx, 1);
}

void repack_mxfp4_moe_w2_tc(const uint8_t* w2_raw, const uint8_t* s2_raw,
                            Mxfp4MoeTcWeight dst, int expert_idx,
                            cudaStream_t stream) {
  const int n_blocks = dst.hidden / 64;
  const int k_slabs = dst.inter_loc / 16;
  dim3 grid(k_slabs * n_blocks, 1, 1);
  repack_mxfp4_w2_kernel<<<grid, 32, 0, stream>>>(
      w2_raw, s2_raw, dst.w2_tc, dst.s2_tc, dst.hidden, dst.inter_loc,
      expert_idx, 1);
}

void repack_mxfp4_moe_all_tc(const uint8_t* w1_all, const uint8_t* s1_all,
                             const uint8_t* w3_all, const uint8_t* s3_all,
                             const uint8_t* w2_all, const uint8_t* s2_all,
                             Mxfp4MoeTcWeight dst, cudaStream_t stream) {
  const int n_blocks13 = (dst.inter_loc / 64) * 2;
  const int k_slabs13 = dst.hidden / 16;
  repack_mxfp4_w13_kernel<<<dim3(k_slabs13 * n_blocks13, dst.num_experts, 1),
                            32, 0, stream>>>(
      w1_all, s1_all, w3_all, s3_all, dst.w13_tc, dst.s13_tc, dst.hidden,
      dst.inter_loc, 0, dst.num_experts);

  const int n_blocks2 = dst.hidden / 64;
  const int k_slabs2 = dst.inter_loc / 16;
  repack_mxfp4_w2_kernel<<<dim3(k_slabs2 * n_blocks2, dst.num_experts, 1), 32,
                           0, stream>>>(
      w2_all, s2_all, dst.w2_tc, dst.s2_tc, dst.hidden, dst.inter_loc, 0,
      dst.num_experts);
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
  moe_route_topk_kernel<<<m, 256, 0, stream>>>(
      ws.router_logits, bias, bias_vl, is_image_mask, ws.topk_ids,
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
               w.inter_loc, row_blocks13, chunks, ws.part13, ws.h_inter,
               counters13, swiglu_limit);

    const size_t xs2_bytes =
        static_cast<size_t>(w.inter_loc / 32) * 32 * sizeof(uint4);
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
                 w.w2_tc, w.s2_tc, w.inter_loc, w.hidden, row_blocks2,
                 ws.h_inter, ws.y_exp, counters2, shared_out, out, mbox_val);
    } else {
      ensure_w2_smem(moe_w2_sum_m8_kernel<false>, w2_mask_f);
      launch_pdl(moe_w2_sum_m8_kernel<false>,
                 dim3(max_union * row_blocks2, 1, 1), dim3(kMoeThreads, 1, 1),
                 smem2, stream, enable_pdl, ws.topk_weights, ws.topk_ids,
                 top_k, m, w.num_experts, w.w2_tc, w.s2_tc, w.inter_loc,
                 w.hidden, row_blocks2, ws.h_inter, ws.y_exp, counters2,
                 shared_out, out, mbox_val);
    }
    return;
  }

  // Prefill (M > 8): count -> prefix -> scatter -> W13 -> W2 -> reduce.
  const int slots = m * top_k;
  cudaMemsetAsync(ws.expert_counts, 0, w.num_experts * sizeof(int), stream);
  moe_prefill_count_kernel<<<(slots + 255) / 256, 256, 0, stream>>>(
      ws.topk_ids, slots, w.num_experts, ws.expert_counts);
  moe_prefill_prefix_kernel<<<1, 1, 0, stream>>>(
      ws.expert_counts, ws.expert_offsets, w.num_experts);
  moe_prefill_scatter_v2_kernel<<<slots, 256, 0, stream>>>(
      x, ws.topk_ids, m, top_k, w.hidden, ws.expert_counts, ws.expert_offsets,
      ws.weight_slot, ws.prefill_x);

  const int row_blocks13 = w.inter_loc / 64;
  moe_prefill_w13_kernel<<<dim3(row_blocks13, w.num_experts, 1), 256, 0,
                           stream>>>(
      ws.prefill_x, ws.expert_offsets, w.num_experts, w.w13_tc, w.s13_tc,
      w.hidden, w.inter_loc, ws.prefill_h, swiglu_limit);

  const int row_blocks2 = w.hidden / kRows2;
  const size_t xs2_bytes =
      static_cast<size_t>(w.inter_loc / 32) * 32 * sizeof(uint4);
  constexpr size_t kRed2Bytes = 2 * kDecodeMaxM * (kRows2 + 4) * sizeof(float);
  const size_t smem2 = std::max(xs2_bytes, kRed2Bytes);
  moe_prefill_w2_kernel<<<dim3(row_blocks2, w.num_experts, 1), 256, smem2,
                          stream>>>(
      ws.prefill_h, ws.expert_offsets, w.num_experts, w.w2_tc, w.s2_tc,
      w.inter_loc, w.hidden, ws.prefill_y);

  moe_prefill_reduce_kernel<<<m, 256, 0, stream>>>(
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
