// SPDX-License-Identifier: Apache-2.0
//
// Wave 135 Big Move #2 & #3 (adapted from superinfer/kernels/moe_gemm):
// Hopper SM90 Register-Direct TensorCore (mma.sync.aligned.m16n8k16)
// Expert-Union NVFP4 MoE for Inkling-2-Mini (m = 2..8, TP=1/2/4) with:
//   - Load-time kInter-sharded GPU repack into lane-direct m16n8k16 layout
//     (zero weight SMEM, ld.global.nc.L1::no_allocate.L2::256B.v4.u32).
//   - 6-instruction exact dequant_e2m1 (all 16 E2M1 codes including ±0.5)
//     + per-16-K E4M3 block scale FMA directly on FP32 TensorCore accumulators.
//   - Inline 128-expert SMEM Union bitmask (eliminates moe_group_experts launch).
//   - Hopper PDL (griddepcontrol.launch_dependents / griddepcontrol.wait)
//     overlapping W13 drain with W2 startup.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace umminfer::inkling2::moetc {

using bf16 = __nv_bfloat16;

constexpr int kExperts = 128;
constexpr int kH = 2304;
constexpr int kInter = 1152;
constexpr int kW13Slabs = kH / 16;  // 144 (exact)
constexpr int kW2RowBlocks = kH / 64;  // 36 (exact)

struct Union128 {
  uint32_t bits[4];
  int prefix[5];
};

__device__ __forceinline__ int build_union_128(Union128& u,
                                               const int* __restrict__ topk_idx,
                                               int slots) {
  if (threadIdx.x < 4) u.bits[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < slots; i += blockDim.x) {
    const int e = topk_idx[i];
    if (static_cast<unsigned>(e) < kExperts) {
      atomicOr(&u.bits[e >> 5], 1u << (e & 31));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      u.prefix[w] = s;
      s += __popc(u.bits[w]);
    }
    u.prefix[4] = s;
  }
  __syncthreads();
  return u.prefix[4];
}

__device__ __forceinline__ int union_expert_128(const Union128& u, int d) {
  int w = 0;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (u.prefix[w + 1] <= d) ++w;
  }
  uint32_t m = u.bits[w];
  for (int n = d - u.prefix[w]; n > 0; --n) m &= m - 1u;
  return w * 32 + __ffs(m) - 1;
}

__device__ __forceinline__ uint4 ldg_stream_u4(const uint4* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

// 6-instruction exact E2M1 -> FP16x2 register unpack (outputs code * 2^-14).
__device__ __forceinline__ void dequant_e2m1(uint32_t q, uint32_t (&a)[4]) {
  const uint32_t even = ((q << 1) & 0x0E0E0E0Eu) | ((q << 4) & 0x80808080u);
  const uint32_t odd = ((q >> 3) & 0x0E0E0E0Eu) | (q & 0x80808080u);
  a[0] = __byte_perm(even, 0u, 0x2404);
  a[1] = even & 0xFF00FF00u;
  a[2] = __byte_perm(odd, 0u, 0x2404);
  a[3] = odd & 0xFF00FF00u;
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&c)[4],
                                                 const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact SM90 E4M3x2 -> float2 conversion.
__device__ __forceinline__ float2 e4m3x2_to_f2(uint16_t raw2) {
  uint32_t h2_bits;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(raw2));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
  return __half22float2(h2);
}

// Activation fragment {b0, b1} for 16-wide K slab s in stage_token_slabs layout.
__device__ __forceinline__ uint2 x_slab(const uint4* xs, int s, int lane) {
  const uint4 v = xs[(s >> 1) * 32 + lane];
  return (s & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
}

// Stage one token row [0, num_slabs * 16) BF16 -> exact power-of-two scaled
// FP16 m16n8k16 B-fragments in xs[num_slabs/2][32]. Called by warp=token (0..7).
// Returns inv_scale = 2^-sigma (1.0f for padded/empty token slots).
__device__ __forceinline__ float stage_token_slabs(
    uint4* xs, int num_slabs, int token, bool valid,
    const bf16* __restrict__ row_ptr) {
  const int lane = threadIdx.x & 31;
  const int k_len = num_slabs * 16;
  float amax = 0.f;
  if (valid) {
    for (int k = lane * 8; k < k_len; k += 256) {
      const uint4 raw = reinterpret_cast<const uint4*>(row_ptr + k)[0];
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
  if (amax > 0.f) {
    sigma = 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFF) - 127);
    sigma = max(-60, min(60, sigma));
  }
  const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
  uint32_t* xw = reinterpret_cast<uint32_t*>(xs);
  for (int k = lane * 8; k < k_len; k += 256) {
    float v[8];
    if (valid) {
      const uint4 raw = reinterpret_cast<const uint4*>(row_ptr + k)[0];
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    const int s = k >> 4;        // 0..num_slabs-1
    const int hi = (k >> 3) & 1; // 0 for k%16<8, 1 for k%16>=8
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const __half2 h2 = __floats2half2_rn(v[2 * c] * up, v[2 * c + 1] * up);
      const int idx = ((s >> 1) * 32 + token * 4 + c) * 4 + (s & 1) * 2 + hi;
      xw[idx] = *reinterpret_cast<const uint32_t*>(&h2);
    }
  }
  return __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
}

// ---- Load-time GPU weight repack into lane-direct m16n8k16 layout ---------

__device__ __forceinline__ uint32_t get_nvfp4_nibble(const uint8_t* row, int k) {
  const uint8_t b = row[k >> 1];
  return (k & 1) ? static_cast<uint32_t>(b >> 4) : static_cast<uint32_t>(b & 0xFu);
}

__device__ __forceinline__ uint32_t pack_lane_m16_nibbles(
    const uint8_t* row_lo, const uint8_t* row_hi, int k0, int c) {
  const uint32_t n0 = get_nvfp4_nibble(row_lo, k0 + 2 * c);
  const uint32_t n1 = get_nvfp4_nibble(row_lo, k0 + 2 * c + 8);
  const uint32_t n2 = get_nvfp4_nibble(row_hi, k0 + 2 * c);
  const uint32_t n3 = get_nvfp4_nibble(row_hi, k0 + 2 * c + 8);
  const uint32_t n4 = get_nvfp4_nibble(row_lo, k0 + 2 * c + 1);
  const uint32_t n5 = get_nvfp4_nibble(row_lo, k0 + 2 * c + 9);
  const uint32_t n6 = get_nvfp4_nibble(row_hi, k0 + 2 * c + 1);
  const uint32_t n7 = get_nvfp4_nibble(row_hi, k0 + 2 * c + 9);
  return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) |
         (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
}

// Repacks this TP rank's kInter_loc slice of W13 into:
//   w13_tc: uint4[128][144][rb_w13][32]  (32 gate + 32 up rows per rb)
//   s13_tc: uint2[128][144][rb_w13][8]   (8 E4M3 scales per g=0..7)
__global__ void repack_w13_nvfp4_tc_kernel(
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    uint4* __restrict__ w13_tc, uint2* __restrict__ s13_tc,
    int tp_rank, int tp_world) {
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;  // 9 (TP4), 18 (TP2), 36 (TP1)
  const int e = blockIdx.y;
  const int idx = blockIdx.x;  // slab * rb_cnt + rb
  const int slab = idx / rb_cnt;
  const int rb = idx - slab * rb_cnt;
  const int lane = threadIdx.x;  // 0..31
  const int g = lane >> 2;       // 0..7
  const int c = lane & 3;        // 0..3
  const int k0 = slab * 16;
  const int j_base = tp_rank * kInter_loc + rb * 32;

  uint32_t q[4];
  uint8_t sb[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int is_up = i >> 1;
    const int r_off = (i & 1) * 16;
    const size_t row_lo =
        static_cast<size_t>(e) * (2 * kInter) + 2 * (j_base + r_off + g) + is_up;
    const size_t row_hi =
        static_cast<size_t>(e) * (2 * kInter) + 2 * (j_base + r_off + g + 8) + is_up;
    q[i] = pack_lane_m16_nibbles(w13 + row_lo * 1152, w13 + row_hi * 1152, k0, c);
    if (c == 0) {
      sb[2 * i + 0] = w13_scale[row_lo * kW13Slabs + slab];
      sb[2 * i + 1] = w13_scale[row_hi * kW13Slabs + slab];
    }
  }
  const size_t base_tile =
      (static_cast<size_t>(e) * kW13Slabs + slab) * rb_cnt + rb;
  w13_tc[base_tile * 32 + lane] = make_uint4(q[0], q[1], q[2], q[3]);
  if (c == 0) {
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s13_tc[base_tile * 8 + g] = make_uint2(sx, sy);
  }
}

// Repacks this TP rank's kInter_loc slice of W2 into:
//   w2_tc: uint4[128][slabs_w2][36][32]  (64 output rows per rb)
//   s2_tc: uint2[128][slabs_w2][36][8]
__global__ void repack_w2_nvfp4_tc_kernel(
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    uint4* __restrict__ w2_tc, uint2* __restrict__ s2_tc,
    int tp_rank, int tp_world) {
  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;  // 18 (TP4), 36 (TP2), 72 (TP1)
  const int slab_base = tp_rank * slabs_w2;
  const int e = blockIdx.y;
  const int idx = blockIdx.x;  // s_loc * 36 + rb
  const int s_loc = idx / kW2RowBlocks;
  const int rb = idx - s_loc * kW2RowBlocks;
  const int slab_glob = slab_base + s_loc;
  const int lane = threadIdx.x;  // 0..31
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = slab_glob * 16;
  const int d_base = rb * 64;

  uint32_t q[4];
  uint8_t sb[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t row_lo = static_cast<size_t>(e) * kH + d_base + i * 16 + g;
    const size_t row_hi = row_lo + 8;
    q[i] = pack_lane_m16_nibbles(w2 + row_lo * 576, w2 + row_hi * 576, k0, c);
    if (c == 0) {
      sb[2 * i + 0] = w2_scale[row_lo * 72 + slab_glob];
      sb[2 * i + 1] = w2_scale[row_hi * 72 + slab_glob];
    }
  }
  const size_t base_tile =
      (static_cast<size_t>(e) * slabs_w2 + s_loc) * kW2RowBlocks + rb;
  w2_tc[base_tile * 32 + lane] = make_uint4(q[0], q[1], q[2], q[3]);
  if (c == 0) {
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s2_tc[base_tile * 8 + g] = make_uint2(sx, sy);
  }
}

// ---- Pre-stage mlp_in[m, 2304] ONCE into 36 KB L2-resident FP16 slabs -----
// 1 CTA x 256 threads (8 warps = 1 warp per token): runs in ~1.5 us and lets
// all 360 CTAs of moe_w13 broadcast from L2 with 0 redundant staging and only
// 16 KB SMEM (4 blocks/SM on SM90 instead of 2!).
__global__ void stage_mlp_in_slabs_m8_kernel(
    const bf16* __restrict__ mlp_in, uint4* __restrict__ x_slabs,
    float* __restrict__ x_inv, int m) {
  const int warp = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;
  const float inv_w = stage_token_slabs(
      x_slabs, kW13Slabs, warp, warp < m,
      mlp_in + static_cast<size_t>(warp) * kH);
  if (lane == 0) x_inv[warp] = inv_w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// ---- Expert-Union TensorCore NVFP4 W13 + SoftcappedSwiGLU (m = 1..8) ------
// Grid: dim3(rb_w13, max_uniq) x 256 threads (8 warps split 144 K-slabs = 18/warp).
// Reads pre-staged 36 KB L2-resident x_slabs (0 activation SMEM -> 16 KB SMEM
// -> 4 blocks/SM on SM90!) + 1-ahead HBM3 prefetch + Hopper PDL!
__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_nvfp4_tc_m8_kernel(
    const uint4* __restrict__ x_slabs, const float* __restrict__ x_inv,
    const int* __restrict__ topk_idx,
    const uint4* __restrict__ w13_tc, const uint2* __restrict__ s13_tc,
    const float* __restrict__ w13_amax, const float* __restrict__ w13_denom,
    bf16* __restrict__ moe_inter_union, int m, int tp_world) {
  __shared__ Union128 u;
  __shared__ float s_red[8][8][64];  // 16,384 B (4 blocks/SM = 65 KB <= 228 KB!)

  const int num_uniq = build_union_128(u, topk_idx, m * 8);
  const int d = blockIdx.y;
  if (d >= num_uniq) return;

  const int e = union_expert_128(u, d);
  const int rb = blockIdx.x;
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;
  const int warp = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  const int g = lane >> 2;
  const int c = lane & 3;

  const int s_start = warp * 18;
  const size_t e_base = static_cast<size_t>(e) * kW13Slabs;

  // Prefetch slab 0 weights while waiting for stage_mlp_in_slabs via PDL!
  size_t tile0 = (e_base + s_start) * rb_cnt + rb;
  uint4 wv = ldg_stream_u4(w13_tc + tile0 * 32 + lane);
  uint2 sv = __ldg(s13_tc + tile0 * 8 + g);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  float acc[4][4] = {};

#pragma unroll 2
  for (int sl = 0; sl < 18; ++sl) {
    const int s = s_start + sl;
    uint4 wv_next;
    uint2 sv_next;
    if (sl + 1 < 18) {
      const size_t next_tile = (e_base + s + 1) * rb_cnt + rb;
      wv_next = ldg_stream_u4(w13_tc + next_tile * 32 + lane);
      sv_next = __ldg(s13_tc + next_tile * 8 + g);
    }
    const uint4 xv4 = __ldg(x_slabs + (s >> 1) * 32 + lane);
    const uint2 xv = (s & 1) ? make_uint2(xv4.z, xv4.w) : make_uint2(xv4.x, xv4.y);

    const float2 sf0 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x & 0xFFFFu));
    const float2 sf1 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x >> 16));
    const float2 sf2 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y & 0xFFFFu));
    const float2 sf3 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y >> 16));
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    const float slo[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
    const float shi[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      float t[4] = {0.f, 0.f, 0.f, 0.f};
      dequant_e2m1(ws[i], a);
      mma_m16n8k16_f16(t, a, xv.x, xv.y);
      acc[i][0] = fmaf(slo[i], t[0], acc[i][0]);
      acc[i][1] = fmaf(slo[i], t[1], acc[i][1]);
      acc[i][2] = fmaf(shi[i], t[2], acc[i][2]);
      acc[i][3] = fmaf(shi[i], t[3], acc[i][3]);
    }
    if (sl + 1 < 18) {
      wv = wv_next;
      sv = sv_next;
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    s_red[warp][2 * c][row] = acc[i][0];
    s_red[warp][2 * c + 1][row] = acc[i][1];
    s_red[warp][2 * c][row + 8] = acc[i][2];
    s_red[warp][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif

  const float outer = 16384.0f * (w13_amax[e] / (*w13_denom));
  const int total = m * 32;
  if (threadIdx.x < total) {
    const int t = threadIdx.x >> 5;
    const int r = threadIdx.x & 31;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sg += s_red[w][t][r];
      su += s_red[w][t][r + 32];
    }
    const float sc = outer * __ldg(x_inv + t);
    const float gd = __bfloat162float(__float2bfloat16_rn(sg * sc));
    const float ud = __bfloat162float(__float2bfloat16_rn(su * sc));
    const float cap_g = tanhf(gd * 0.25f) * 4.0f;
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const float cap_u = tanhf(ud * 0.04f) * 25.0f;
    const size_t out_off =
        (static_cast<size_t>(d) * 8u + t) * kInter_loc + rb * 32 + r;
    moe_inter_union[out_off] = __float2bfloat16_rn(cap_g * sig_g * cap_u);
  }
}

// ---- Expert-Union TensorCore NVFP4 W2 (m = 1..8) + PDL wait + prefetch ----
// Grid: dim3(9, max_uniq) x 256 threads (4 sub_rbs = 256 rows/CTA, 2 K-halves).
__global__ void __launch_bounds__(256, 3) moe_w2_nvfp4_tc_m8_kernel(
    const bf16* __restrict__ moe_inter_union,
    const int* __restrict__ topk_idx, const float* __restrict__ topk_w,
    const uint4* __restrict__ w2_tc, const uint2* __restrict__ s2_tc,
    const float* __restrict__ w2_amax, const float* __restrict__ w2_denom,
    float* __restrict__ partial, int m, int tp_world) {
  __shared__ Union128 u;
  __shared__ int s_match_slot[8];
  __shared__ float s_match_rw[8];
  __shared__ int s_match_cnt;
  __shared__ union {
    uint4 xs[36 * 32];       // up to 72 slabs (TP1) -> 18,432 B (TP4 uses 4.6 KB)
    float red[4][2][8][64];  // 16,384 B
  } sm;
  __shared__ float s_inv[8];

  const int slots = m * 8;
  const int num_uniq = build_union_128(u, topk_idx, slots);
  const int d = blockIdx.y;
  if (d >= num_uniq) return;

  const int e = union_expert_128(u, d);
  if (threadIdx.x == 0) {
    int cnt = 0;
    for (int s = 0; s < slots; ++s) {
      if (topk_idx[s] == e) {
        s_match_slot[cnt] = s;
        s_match_rw[cnt] = topk_w[s];
        ++cnt;
      }
    }
    s_match_cnt = cnt;
  }

  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;   // 18 (TP4), 36 (TP2), 72 (TP1)
  const int half_slabs = slabs_w2 >> 1;   // 9 (TP4), 18 (TP2), 36 (TP1)
  const int warp = threadIdx.x >> 5;      // 0..7
  const int lane = threadIdx.x & 31;      // 0..31
  const int g = lane >> 2;
  const int c = lane & 3;
  const int sub_rb = warp >> 1;           // 0..3
  const int k_half = warp & 1;            // 0..1
  const int rb = blockIdx.x * 4 + sub_rb; // 0..35

  const int s_start = k_half * half_slabs;
  const size_t e_base = static_cast<size_t>(e) * slabs_w2;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  const bf16* inter_d =
      moe_inter_union + static_cast<size_t>(d) * 8u * kInter_loc;
  const float inv_w = stage_token_slabs(
      sm.xs, slabs_w2, warp, warp < m,
      inter_d + static_cast<size_t>(warp) * kInter_loc);
  if (lane == 0) s_inv[warp] = inv_w;
  __syncthreads();

  float acc[4][4] = {};

#pragma unroll 3
  for (int sl = 0; sl < half_slabs; ++sl) {
    const int s = s_start + sl;
    const size_t tile = (e_base + s) * kW2RowBlocks + rb;
    const uint4 wv = ldg_stream_u4(w2_tc + tile * 32 + lane);
    const uint2 sv = __ldg(s2_tc + tile * 8 + g);
    const uint2 xv = x_slab(sm.xs, s, lane);

    const float2 sf0 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x & 0xFFFFu));
    const float2 sf1 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x >> 16));
    const float2 sf2 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y & 0xFFFFu));
    const float2 sf3 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y >> 16));
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    const float slo[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
    const float shi[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      float t[4] = {0.f, 0.f, 0.f, 0.f};
      dequant_e2m1(ws[i], a);
      mma_m16n8k16_f16(t, a, xv.x, xv.y);
      acc[i][0] = fmaf(slo[i], t[0], acc[i][0]);
      acc[i][1] = fmaf(slo[i], t[1], acc[i][1]);
      acc[i][2] = fmaf(shi[i], t[2], acc[i][2]);
      acc[i][3] = fmaf(shi[i], t[3], acc[i][3]);
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    sm.red[sub_rb][k_half][2 * c][row] = acc[i][0];
    sm.red[sub_rb][k_half][2 * c + 1][row] = acc[i][1];
    sm.red[sub_rb][k_half][2 * c][row + 8] = acc[i][2];
    sm.red[sub_rb][k_half][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();

  const int match_cnt = s_match_cnt;
  const float outer = 16384.0f * (w2_amax[e] / (*w2_denom));
  const int srb = threadIdx.x >> 6;  // 0..3
  const int r = threadIdx.x & 63;    // 0..63
  const int d_out = (blockIdx.x * 4 + srb) * 64 + r;
  for (int mi = 0; mi < match_cnt; ++mi) {
    const int slot = s_match_slot[mi];
    const int t = slot >> 3;
    const float rw = s_match_rw[mi];
    const float val = (sm.red[srb][0][t][r] + sm.red[srb][1][t][r]) *
                      (outer * s_inv[t]);
    partial[static_cast<size_t>(slot) * kH + d_out] =
        (tp_world == 1)
            ? (__bfloat162float(__float2bfloat16_rn(val)) * rw)
            : (val * rw);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

inline void launch_repack_nvfp4_tc_tp(
    const uint8_t* w13, const uint8_t* w13_scale, uint4* w13_tc, uint2* s13_tc,
    const uint8_t* w2, const uint8_t* w2_scale, uint4* w2_tc, uint2* s2_tc,
    int tp_rank, int tp_world, cudaStream_t st) {
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;
  const int slabs_w2 = kInter_loc / 16;
  repack_w13_nvfp4_tc_kernel<<<dim3(kW13Slabs * rb_w13, kExperts), 32, 0, st>>>(
      w13, w13_scale, w13_tc, s13_tc, tp_rank, tp_world);
  repack_w2_nvfp4_tc_kernel<<<dim3(slabs_w2 * kW2RowBlocks, kExperts), 32, 0,
                              st>>>(w2, w2_scale, w2_tc, s2_tc, tp_rank,
                                    tp_world);
}

inline void launch_moe_nvfp4_tc_m8_pdl(
    const bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint4* w13_tc, const uint2* s13_tc, const float* w13_amax,
    const float* w13_denom, const uint4* w2_tc, const uint2* s2_tc,
    const float* w2_amax, const float* w2_denom, uint4* x_slabs_scratch,
    float* x_inv_scratch, bf16* moe_inter_union,
    float* moe_partial_scratch, int m, int tp_world, cudaStream_t st,
    bool skip_stage = false) {
  const int max_uniq = (m * 8 < kExperts) ? (m * 8) : kExperts;
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;

  if (!skip_stage) {
    stage_mlp_in_slabs_m8_kernel<<<1, 256, 0, st>>>(mlp_in, x_slabs_scratch,
                                                    x_inv_scratch, m);
  }

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(rb_w13, max_uniq);
  cfg1.blockDim = dim3(256, 1, 1);
  cfg1.dynamicSmemBytes = 0;
  cfg1.stream = st;
  cfg1.attrs = attr;
  cfg1.numAttrs = 1;
  cudaLaunchKernelEx(&cfg1, moe_w13_swiglu_nvfp4_tc_m8_kernel, x_slabs_scratch,
                     x_inv_scratch, topk_idx, w13_tc, s13_tc, w13_amax,
                     w13_denom, moe_inter_union, m, tp_world);

  cudaLaunchConfig_t cfg2{};
  cfg2.gridDim = dim3(9, max_uniq);
  cfg2.blockDim = dim3(256, 1, 1);
  cfg2.dynamicSmemBytes = 0;
  cfg2.stream = st;
  cfg2.attrs = attr;
  cfg2.numAttrs = 1;
  cudaLaunchKernelEx(&cfg2, moe_w2_nvfp4_tc_m8_kernel, moe_inter_union, topk_idx,
                     topk_w, w2_tc, s2_tc, w2_amax, w2_denom,
                     moe_partial_scratch, m, tp_world);
}

// ---- Route A: Register-Direct SM90 TensorCore MXFP8 MoE (layers 20..23) ----
// Exact 4-instruction E4M3 -> FP16x2 register unpack (cvt.rn.f16x2.e4m3x2) +
// UE8M0 32-element block scale + inline Union128 + Hopper PDL!

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
  return (s == 0) ? __uint_as_float(0x00400000u)
                  : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint2 pack_lane_m16_fp8(
    const uint8_t* row_lo, const uint8_t* row_hi, int k0, int c) {
  const uint32_t w0 =
      static_cast<uint32_t>(row_lo[k0 + 2 * c]) |
      (static_cast<uint32_t>(row_lo[k0 + 2 * c + 1]) << 8) |
      (static_cast<uint32_t>(row_hi[k0 + 2 * c]) << 16) |
      (static_cast<uint32_t>(row_hi[k0 + 2 * c + 1]) << 24);
  const uint32_t w1 =
      static_cast<uint32_t>(row_lo[k0 + 2 * c + 8]) |
      (static_cast<uint32_t>(row_lo[k0 + 2 * c + 9]) << 8) |
      (static_cast<uint32_t>(row_hi[k0 + 2 * c + 8]) << 16) |
      (static_cast<uint32_t>(row_hi[k0 + 2 * c + 9]) << 24);
  return make_uint2(w0, w1);
}

__device__ __forceinline__ void dequant_e4m3_tile(uint2 q, uint32_t (&a)[4]) {
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[0]) : "h"(static_cast<uint16_t>(q.x & 0xFFFFu)));
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[1]) : "h"(static_cast<uint16_t>(q.x >> 16)));
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[2]) : "h"(static_cast<uint16_t>(q.y & 0xFFFFu)));
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a[3]) : "h"(static_cast<uint16_t>(q.y >> 16)));
}

__global__ void repack_w13_mxfp8_tc_kernel(
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_scale,
    uint4* __restrict__ w13_tc, uint2* __restrict__ s13_tc,
    int tp_rank, int tp_world) {
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;
  const int e = blockIdx.y;
  const int idx = blockIdx.x;  // slab * rb_cnt + rb
  const int slab = idx / rb_cnt;
  const int rb = idx - slab * rb_cnt;
  const int lane = threadIdx.x;  // 0..31
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = slab * 16;
  const int j_base = tp_rank * kInter_loc + rb * 32;

  uint2 q[4];
  uint8_t sb[8];
  const int blk = slab >> 1;  // 0..71 (32-K UE8M0 block)
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int j_lo = j_base + t * 16 + g;
    const int j_hi = j_lo + 8;
    const size_t rg_lo = static_cast<size_t>(e) * (2 * kInter) + 2 * j_lo;
    const size_t rg_hi = static_cast<size_t>(e) * (2 * kInter) + 2 * j_hi;
    const size_t ru_lo = rg_lo + 1;
    const size_t ru_hi = rg_hi + 1;
    q[t] = pack_lane_m16_fp8(w13 + rg_lo * kH, w13 + rg_hi * kH, k0, c);
    q[2 + t] = pack_lane_m16_fp8(w13 + ru_lo * kH, w13 + ru_hi * kH, k0, c);
    if (c == 0 && (slab & 1) == 0) {
      sb[2 * t + 0] = w13_scale[rg_lo * 72 + blk];
      sb[2 * t + 1] = w13_scale[rg_hi * 72 + blk];
      sb[4 + 2 * t + 0] = w13_scale[ru_lo * 72 + blk];
      sb[4 + 2 * t + 1] = w13_scale[ru_hi * 72 + blk];
    }
  }
  const size_t base_tile =
      (static_cast<size_t>(e) * kW13Slabs + slab) * rb_cnt + rb;
  w13_tc[base_tile * 64 + lane * 2 + 0] = make_uint4(q[0].x, q[0].y, q[1].x, q[1].y);
  w13_tc[base_tile * 64 + lane * 2 + 1] = make_uint4(q[2].x, q[2].y, q[3].x, q[3].y);
  if (c == 0 && (slab & 1) == 0) {
    const size_t blk_tile = (static_cast<size_t>(e) * 72 + blk) * rb_cnt + rb;
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s13_tc[blk_tile * 8 + g] = make_uint2(sx, sy);
  }
}

__global__ void repack_w2_mxfp8_tc_kernel(
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    uint4* __restrict__ w2_tc, uint2* __restrict__ s2_tc,
    int tp_rank, int tp_world) {
  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;  // 18 (TP4)
  const int blks_w2 = slabs_w2 / 2;      // 9 (TP4)
  const int slab_base = tp_rank * slabs_w2;
  const int e = blockIdx.y;
  const int idx = blockIdx.x;  // s_loc * 36 + rb
  const int s_loc = idx / kW2RowBlocks;
  const int rb = idx - s_loc * kW2RowBlocks;
  const int slab_glob = slab_base + s_loc;
  const int blk_glob = slab_glob >> 1;
  const int blk_loc = s_loc >> 1;
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = slab_glob * 16;
  const int d_base = rb * 64;

  uint2 q[4];
  uint8_t sb[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t row_lo = static_cast<size_t>(e) * kH + d_base + i * 16 + g;
    const size_t row_hi = row_lo + 8;
    q[i] = pack_lane_m16_fp8(w2 + row_lo * kInter, w2 + row_hi * kInter, k0, c);
    if (c == 0 && (s_loc & 1) == 0) {
      sb[2 * i + 0] = w2_scale[row_lo * 36 + blk_glob];
      sb[2 * i + 1] = w2_scale[row_hi * 36 + blk_glob];
    }
  }
  const size_t base_tile =
      (static_cast<size_t>(e) * slabs_w2 + s_loc) * kW2RowBlocks + rb;
  w2_tc[base_tile * 64 + lane * 2 + 0] = make_uint4(q[0].x, q[0].y, q[1].x, q[1].y);
  w2_tc[base_tile * 64 + lane * 2 + 1] = make_uint4(q[2].x, q[2].y, q[3].x, q[3].y);
  if (c == 0 && (s_loc & 1) == 0) {
    const size_t blk_tile =
        (static_cast<size_t>(e) * blks_w2 + blk_loc) * kW2RowBlocks + rb;
    const uint32_t sx = static_cast<uint32_t>(sb[0]) |
                        (static_cast<uint32_t>(sb[1]) << 8) |
                        (static_cast<uint32_t>(sb[2]) << 16) |
                        (static_cast<uint32_t>(sb[3]) << 24);
    const uint32_t sy = static_cast<uint32_t>(sb[4]) |
                        (static_cast<uint32_t>(sb[5]) << 8) |
                        (static_cast<uint32_t>(sb[6]) << 16) |
                        (static_cast<uint32_t>(sb[7]) << 24);
    s2_tc[blk_tile * 8 + g] = make_uint2(sx, sy);
  }
}

__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_mxfp8_tc_m8_kernel(
    const uint4* __restrict__ x_slabs, const float* __restrict__ x_inv,
    const int* __restrict__ topk_idx,
    const uint4* __restrict__ w13_tc, const uint2* __restrict__ s13_tc,
    bf16* __restrict__ moe_inter_union, int m, int tp_world) {
  __shared__ Union128 u;
  __shared__ float s_red[8][8][64];

  const int num_uniq = build_union_128(u, topk_idx, m * 8);
  const int d = blockIdx.y;
  if (d >= num_uniq) return;

  const int e = union_expert_128(u, d);
  const int rb = blockIdx.x;
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  // 8 warps split 72 32-K blocks = 9 blocks (18 slabs) per warp!
  const int blk_start = warp * 9;
  const size_t e_base = static_cast<size_t>(e) * kW13Slabs;
  const size_t eb_base = static_cast<size_t>(e) * 72;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  float acc[4][4] = {};
  for (int bl = 0; bl < 9; ++bl) {
    const int blk = blk_start + bl;
    const uint2 sv = __ldg(s13_tc + ((eb_base + blk) * rb_cnt + rb) * 8 + g);
    const float slo[4] = {
        ue8m0_to_f32(static_cast<uint8_t>(sv.x & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 16) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>(sv.y & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 16) & 0xFFu))};
    const float shi[4] = {
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 8) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 24) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 8) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 24) & 0xFFu))};

    const uint4 xv4 = __ldg(x_slabs + blk * 32 + lane);
    const uint2 x0 = make_uint2(xv4.x, xv4.y);
    const uint2 x1 = make_uint2(xv4.z, xv4.w);

    const size_t tile0 = (e_base + blk * 2) * rb_cnt + rb;
    const size_t tile1 = tile0 + rb_cnt;
    const uint4 w0a = ldg_stream_u4(w13_tc + tile0 * 64 + lane * 2 + 0);
    const uint4 w0b = ldg_stream_u4(w13_tc + tile0 * 64 + lane * 2 + 1);
    const uint4 w1a = ldg_stream_u4(w13_tc + tile1 * 64 + lane * 2 + 0);
    const uint4 w1b = ldg_stream_u4(w13_tc + tile1 * 64 + lane * 2 + 1);
    const uint2 q0[4] = {make_uint2(w0a.x, w0a.y), make_uint2(w0a.z, w0a.w),
                         make_uint2(w0b.x, w0b.y), make_uint2(w0b.z, w0b.w)};
    const uint2 q1[4] = {make_uint2(w1a.x, w1a.y), make_uint2(w1a.z, w1a.w),
                         make_uint2(w1b.x, w1b.y), make_uint2(w1b.z, w1b.w)};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      float t[4] = {0.f, 0.f, 0.f, 0.f};
      dequant_e4m3_tile(q0[i], a);
      mma_m16n8k16_f16(t, a, x0.x, x0.y);
      dequant_e4m3_tile(q1[i], a);
      mma_m16n8k16_f16(t, a, x1.x, x1.y);
      acc[i][0] = fmaf(slo[i], t[0], acc[i][0]);
      acc[i][1] = fmaf(slo[i], t[1], acc[i][1]);
      acc[i][2] = fmaf(shi[i], t[2], acc[i][2]);
      acc[i][3] = fmaf(shi[i], t[3], acc[i][3]);
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    s_red[warp][2 * c][row] = acc[i][0];
    s_red[warp][2 * c + 1][row] = acc[i][1];
    s_red[warp][2 * c][row + 8] = acc[i][2];
    s_red[warp][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif

  const int total = m * 32;
  if (threadIdx.x < total) {
    const int t = threadIdx.x >> 5;
    const int r = threadIdx.x & 31;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sg += s_red[w][t][r];
      su += s_red[w][t][r + 32];
    }
    const float sc = __ldg(x_inv + t);
    const float gd = __bfloat162float(__float2bfloat16_rn(sg * sc));
    const float ud = __bfloat162float(__float2bfloat16_rn(su * sc));
    float tg, tu;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(gd * 0.25f));
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(ud * 0.04f));
    const float sig_g = 1.0f / (1.0f + expf(-gd));
    const size_t out_off =
        (static_cast<size_t>(d) * 8u + t) * kInter_loc + rb * 32 + r;
    moe_inter_union[out_off] = __float2bfloat16_rn((tg * 4.0f) * sig_g * (tu * 25.0f));
  }
}

__global__ void __launch_bounds__(256, 3) moe_w2_mxfp8_tc_m8_kernel(
    const bf16* __restrict__ moe_inter_union,
    const int* __restrict__ topk_idx, const float* __restrict__ topk_w,
    const uint4* __restrict__ w2_tc, const uint2* __restrict__ s2_tc,
    float* __restrict__ partial, int m, int tp_world) {
  __shared__ Union128 u;
  __shared__ int s_match_slot[8];
  __shared__ float s_match_rw[8];
  __shared__ int s_match_cnt;
  __shared__ union {
    uint4 xs[36 * 32];
    float red[4][2][8][64];
  } sm;
  __shared__ float s_inv[8];

  const int slots = m * 8;
  const int num_uniq = build_union_128(u, topk_idx, slots);
  const int d = blockIdx.y;
  if (d >= num_uniq) return;

  const int e = union_expert_128(u, d);
  if (threadIdx.x == 0) {
    int cnt = 0;
    for (int s = 0; s < slots; ++s) {
      if (topk_idx[s] == e) {
        s_match_slot[cnt] = s;
        s_match_rw[cnt] = topk_w[s];
        ++cnt;
      }
    }
    s_match_cnt = cnt;
  }

  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;   // 18 (TP4)
  const int blks_w2 = slabs_w2 / 2;       // 9 (TP4)
  const int half_slabs = slabs_w2 >> 1;   // 9 (TP4)
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int sub_rb = warp >> 1;
  const int k_half = warp & 1;
  const int rb = blockIdx.x * 4 + sub_rb;

  const int s_start = k_half * half_slabs;
  const size_t e_base = static_cast<size_t>(e) * slabs_w2;
  const size_t eb_base = static_cast<size_t>(e) * blks_w2;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  const bf16* inter_d =
      moe_inter_union + static_cast<size_t>(d) * 8u * kInter_loc;
  const float inv_w = stage_token_slabs(
      sm.xs, slabs_w2, warp, warp < m,
      inter_d + static_cast<size_t>(warp) * kInter_loc);
  if (lane == 0) s_inv[warp] = inv_w;
  __syncthreads();

  float acc[4][4] = {};
  for (int sl = 0; sl < half_slabs; ++sl) {
    const int s = s_start + sl;
    const int blk = s >> 1;
    const size_t tile = (e_base + s) * kW2RowBlocks + rb;
    const uint4 wa = ldg_stream_u4(w2_tc + tile * 64 + lane * 2 + 0);
    const uint4 wb = ldg_stream_u4(w2_tc + tile * 64 + lane * 2 + 1);
    const uint2 sv = __ldg(s2_tc + ((eb_base + blk) * kW2RowBlocks + rb) * 8 + g);
    const uint2 xv = x_slab(sm.xs, s, lane);

    const uint2 qs[4] = {make_uint2(wa.x, wa.y), make_uint2(wa.z, wa.w),
                         make_uint2(wb.x, wb.y), make_uint2(wb.z, wb.w)};
    const float slo[4] = {
        ue8m0_to_f32(static_cast<uint8_t>(sv.x & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 16) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>(sv.y & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 16) & 0xFFu))};
    const float shi[4] = {
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 8) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 24) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 8) & 0xFFu)),
        ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 24) & 0xFFu))};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      float t[4] = {0.f, 0.f, 0.f, 0.f};
      dequant_e4m3_tile(qs[i], a);
      mma_m16n8k16_f16(t, a, xv.x, xv.y);
      acc[i][0] = fmaf(slo[i], t[0], acc[i][0]);
      acc[i][1] = fmaf(slo[i], t[1], acc[i][1]);
      acc[i][2] = fmaf(shi[i], t[2], acc[i][2]);
      acc[i][3] = fmaf(shi[i], t[3], acc[i][3]);
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    sm.red[sub_rb][k_half][2 * c][row] = acc[i][0];
    sm.red[sub_rb][k_half][2 * c + 1][row] = acc[i][1];
    sm.red[sub_rb][k_half][2 * c][row + 8] = acc[i][2];
    sm.red[sub_rb][k_half][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();

  const int match_cnt = s_match_cnt;
  const int srb = threadIdx.x >> 6;
  const int r = threadIdx.x & 63;
  const int d_out = (blockIdx.x * 4 + srb) * 64 + r;
  for (int mi = 0; mi < match_cnt; ++mi) {
    const int slot = s_match_slot[mi];
    const int t = slot >> 3;
    const float rw = s_match_rw[mi];
    const float val = (sm.red[srb][0][t][r] + sm.red[srb][1][t][r]) * s_inv[t];
    partial[static_cast<size_t>(slot) * kH + d_out] =
        (tp_world == 1)
            ? (__bfloat162float(__float2bfloat16_rn(val)) * rw)
            : (val * rw);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

inline void launch_repack_mxfp8_tc_tp(
    const uint8_t* w13, const uint8_t* w13_scale, uint4* w13_tc, uint2* s13_tc,
    const uint8_t* w2, const uint8_t* w2_scale, uint4* w2_tc, uint2* s2_tc,
    int tp_rank, int tp_world, cudaStream_t st) {
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;
  const int slabs_w2 = kInter_loc / 16;
  repack_w13_mxfp8_tc_kernel<<<dim3(kW13Slabs * rb_w13, kExperts), 32, 0, st>>>(
      w13, w13_scale, w13_tc, s13_tc, tp_rank, tp_world);
  repack_w2_mxfp8_tc_kernel<<<dim3(slabs_w2 * kW2RowBlocks, kExperts), 32, 0,
                              st>>>(w2, w2_scale, w2_tc, s2_tc, tp_rank,
                                    tp_world);
}

inline void launch_moe_mxfp8_tc_m8_pdl(
    const bf16* mlp_in, const int* topk_idx, const float* topk_w,
    const uint4* w13_tc, const uint2* s13_tc,
    const uint4* w2_tc, const uint2* s2_tc,
    uint4* x_slabs_scratch, float* x_inv_scratch, bf16* moe_inter_union,
    float* moe_partial_scratch, int m, int tp_world, cudaStream_t st,
    bool skip_stage = false) {
  const int max_uniq = (m * 8 < kExperts) ? (m * 8) : kExperts;
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;

  if (!skip_stage) {
    stage_mlp_in_slabs_m8_kernel<<<1, 256, 0, st>>>(mlp_in, x_slabs_scratch,
                                                    x_inv_scratch, m);
  }

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(rb_w13, max_uniq);
  cfg1.blockDim = dim3(256, 1, 1);
  cfg1.dynamicSmemBytes = 0;
  cfg1.stream = st;
  cfg1.attrs = attr;
  cfg1.numAttrs = 1;
  cudaLaunchKernelEx(&cfg1, moe_w13_swiglu_mxfp8_tc_m8_kernel, x_slabs_scratch,
                     x_inv_scratch, topk_idx, w13_tc, s13_tc, moe_inter_union,
                     m, tp_world);

  cudaLaunchConfig_t cfg2{};
  cfg2.gridDim = dim3(9, max_uniq);
  cfg2.blockDim = dim3(256, 1, 1);
  cfg2.dynamicSmemBytes = 0;
  cfg2.stream = st;
  cfg2.attrs = attr;
  cfg2.numAttrs = 1;
  cudaLaunchKernelEx(&cfg2, moe_w2_mxfp8_tc_m8_kernel, moe_inter_union, topk_idx,
                     topk_w, w2_tc, s2_tc, moe_partial_scratch, m, tp_world);
}

// ============================================================================
// Wave 171: Hopper SM90 TensorCore Grouped NVFP4 & MXFP8 MoE Prefill (m > 8)
// ============================================================================
// Reuses the already-loaded `w13_tc/s13_tc/w2_tc/s2_tc` m16n8k16 repacked
// weights (0 extra weight VRAM, eliminates 38 GiB BF16 pre-scale arena,
// eliminates 48x cudaStreamSynchronize + 12,288 serial cuBLAS launches, and
// replaces scalar CUDA-core grouped prefill with 16-token-reused TensorCore
// m16n8k16 GEMM across all 48 layer visits on TP=1/2/4!).

__global__ void stage_rows_bf16_to_fp16_kernel(
    const bf16* __restrict__ src, __half* __restrict__ dst_fp16,
    float* __restrict__ dst_inv, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = cols >> 3;  // 8 elements per uint4
  const uint4* srow = reinterpret_cast<const uint4*>(
      src + static_cast<size_t>(row) * cols);

  float amax = 0.f;
  for (int i = tid; i < n_vec; i += blockDim.x) {
    const uint4 raw = __ldg(srow + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  __shared__ float sm_max[8];
  if (lane == 0) sm_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sm_max[lane] : 0.f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) sm_max[0] = v;
  }
  __syncthreads();

  const float row_amax = sm_max[0];
  int sigma = 0;
  if (row_amax > 0.f) {
    sigma = 14 - (static_cast<int>((__float_as_uint(row_amax) >> 23) & 0xFF) - 127);
    sigma = max(-60, min(60, sigma));
  }
  const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
  if (tid == 0) {
    dst_inv[row] = __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
  }

  uint4* drow = reinterpret_cast<uint4*>(
      dst_fp16 + static_cast<size_t>(row) * cols);
  for (int i = tid; i < n_vec; i += blockDim.x) {
    const uint4 raw = __ldg(srow + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint4 out_v;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      const __half2 h2 = __floats2half2_rn(f.x * up, f.y * up);
      ow[j] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    drow[i] = out_v;
  }
}

__device__ __forceinline__ uint2 load_fp16_b_frag(
    const __half* __restrict__ row, int k0, int c) {
  if (row == nullptr) return make_uint2(0u, 0u);
  const uint32_t b0 =
      __ldg(reinterpret_cast<const uint32_t*>(row + k0 + 2 * c));
  const uint32_t b1 =
      __ldg(reinterpret_cast<const uint32_t*>(row + k0 + 8 + 2 * c));
  return make_uint2(b0, b1);
}

// Grouped TensorCore NVFP4 W13 + SoftcappedSwiGLU Prefill (NT=2 = 16 tokens per
// weight load, 16.5 KB SMEM -> 4 blocks/SM on SM90, zero D2H sync).
__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_nvfp4_tc_prefill_kernel(
    const __half* __restrict__ x_fp16, const float* __restrict__ x_inv,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint4* __restrict__ w13_tc, const uint2* __restrict__ s13_tc,
    const float* __restrict__ w13_amax, const float* __restrict__ w13_denom,
    bf16* __restrict__ moe_inter_compact, int tp_world) {
  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  if (cnt <= 0) return;
  const int off = g_off[e];

  __shared__ int s_tok[16];
  __shared__ float s_inv[16];
  __shared__ float s_red[8][8][64];  // 16,384 B

  const int rb = blockIdx.x;
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s_start = warp * 18;
  const size_t e_base = static_cast<size_t>(e) * kW13Slabs;
  const float outer = 16384.0f * (w13_amax[e] / (*w13_denom));

  for (int t_base = 0; t_base < cnt; t_base += 16) {
    const int rem = cnt - t_base;
    const int n_tile = (rem < 16) ? rem : 16;
    if (threadIdx.x < n_tile) {
      const int tok = g_pairs[off + t_base + threadIdx.x] >> 3;
      s_tok[threadIdx.x] = tok;
      s_inv[threadIdx.x] = __ldg(x_inv + tok);
    }
    __syncthreads();

    const int n0 = (rem < 8) ? rem : 8;
    const int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
    const bool has_t1 = (n1 > 0);
    const __half* row0 =
        (g < n0) ? (x_fp16 + static_cast<size_t>(s_tok[g]) * kH) : nullptr;
    const __half* row1 =
        (g < n1) ? (x_fp16 + static_cast<size_t>(s_tok[8 + g]) * kH) : nullptr;

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    size_t tile0 = (e_base + s_start) * rb_cnt + rb;
    uint4 wv = ldg_stream_u4(w13_tc + tile0 * 32 + lane);
    uint2 sv = __ldg(s13_tc + tile0 * 8 + g);

#pragma unroll 2
    for (int sl = 0; sl < 18; ++sl) {
      const int s = s_start + sl;
      uint4 wv_next;
      uint2 sv_next;
      if (sl + 1 < 18) {
        const size_t next_tile = (e_base + s + 1) * rb_cnt + rb;
        wv_next = ldg_stream_u4(w13_tc + next_tile * 32 + lane);
        sv_next = __ldg(s13_tc + next_tile * 8 + g);
      }
      const int k0 = s * 16;
      const uint2 xv0 = load_fp16_b_frag(row0, k0, c);
      const uint2 xv1 = has_t1 ? load_fp16_b_frag(row1, k0, c) : make_uint2(0u, 0u);

      const float2 sf0 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x & 0xFFFFu));
      const float2 sf1 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x >> 16));
      const float2 sf2 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y & 0xFFFFu));
      const float2 sf3 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y >> 16));
      const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
      const float slo[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
      const float shi[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t a[4];
        dequant_e2m1(ws[i], a);
        {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv0.x, xv0.y);
          acc0[i][0] = fmaf(slo[i], t[0], acc0[i][0]);
          acc0[i][1] = fmaf(slo[i], t[1], acc0[i][1]);
          acc0[i][2] = fmaf(shi[i], t[2], acc0[i][2]);
          acc0[i][3] = fmaf(shi[i], t[3], acc0[i][3]);
        }
        if (has_t1) {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv1.x, xv1.y);
          acc1[i][0] = fmaf(slo[i], t[0], acc1[i][0]);
          acc1[i][1] = fmaf(slo[i], t[1], acc1[i][1]);
          acc1[i][2] = fmaf(shi[i], t[2], acc1[i][2]);
          acc1[i][3] = fmaf(shi[i], t[3], acc1[i][3]);
        }
      }
      if (sl + 1 < 18) {
        wv = wv_next;
        sv = sv_next;
      }
    }

    auto flush_tile = [&](const float (&acc)[4][4], int n_valid, int t_sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = i * 16 + g;
        s_red[warp][2 * c][row] = acc[i][0];
        s_red[warp][2 * c + 1][row] = acc[i][1];
        s_red[warp][2 * c][row + 8] = acc[i][2];
        s_red[warp][2 * c + 1][row + 8] = acc[i][3];
      }
      __syncthreads();
      if (threadIdx.x < n_valid * 32) {
        const int t = threadIdx.x >> 5;
        const int r = threadIdx.x & 31;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sg += s_red[w][t][r];
          su += s_red[w][t][r + 32];
        }
        const float sc = outer * s_inv[t_sub + t];
        const float gd = __bfloat162float(__float2bfloat16_rn(sg * sc));
        const float ud = __bfloat162float(__float2bfloat16_rn(su * sc));
        const float cap_g = tanhf(gd * 0.25f) * 4.0f;
        const float sig_g = 1.0f / (1.0f + expf(-gd));
        const float cap_u = tanhf(ud * 0.04f) * 25.0f;
        const size_t out_off =
            static_cast<size_t>(off + t_base + t_sub + t) * kInter_loc +
            rb * 32 + r;
        moe_inter_compact[out_off] = __float2bfloat16_rn(cap_g * sig_g * cap_u);
      }
      __syncthreads();
    };

    flush_tile(acc0, n0, 0);
    if (has_t1) flush_tile(acc1, n1, 8);
  }
}

// Grouped TensorCore NVFP4 W2 Prefill (NT=2 = 16 tokens per weight load).
__global__ void __launch_bounds__(256, 4) moe_w2_nvfp4_tc_prefill_kernel(
    const __half* __restrict__ inter_fp16, const float* __restrict__ inter_inv,
    const float* __restrict__ topk_w,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint4* __restrict__ w2_tc, const uint2* __restrict__ s2_tc,
    const float* __restrict__ w2_amax, const float* __restrict__ w2_denom,
    float* __restrict__ partial, int tp_world) {
  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  if (cnt <= 0) return;
  const int off = g_off[e];

  __shared__ int s_pair[16];
  __shared__ float s_rw[16];
  __shared__ float s_inv[16];
  __shared__ float s_red[4][2][8][64];  // 16,384 B

  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;
  const int half_slabs = slabs_w2 >> 1;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int sub_rb = warp >> 1;
  const int k_half = warp & 1;
  const int rb = blockIdx.x * 4 + sub_rb;
  const int s_start = k_half * half_slabs;
  const size_t e_base = static_cast<size_t>(e) * slabs_w2;
  const float outer = 16384.0f * (w2_amax[e] / (*w2_denom));
  const int srb = threadIdx.x >> 6;
  const int r = threadIdx.x & 63;
  const int d_out = (blockIdx.x * 4 + srb) * 64 + r;

  for (int t_base = 0; t_base < cnt; t_base += 16) {
    const int rem = cnt - t_base;
    const int n_tile = (rem < 16) ? rem : 16;
    if (threadIdx.x < n_tile) {
      const int idx = off + t_base + threadIdx.x;
      const int pair = g_pairs[idx];
      s_pair[threadIdx.x] = pair;
      s_rw[threadIdx.x] = __ldg(topk_w + pair);
      s_inv[threadIdx.x] = __ldg(inter_inv + idx);
    }
    __syncthreads();

    const int n0 = (rem < 8) ? rem : 8;
    const int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
    const bool has_t1 = (n1 > 0);
    const __half* row0 =
        (g < n0) ? (inter_fp16 + static_cast<size_t>(off + t_base + g) * kInter_loc)
                 : nullptr;
    const __half* row1 =
        (g < n1) ? (inter_fp16 + static_cast<size_t>(off + t_base + 8 + g) * kInter_loc)
                 : nullptr;

    float acc0[4][4] = {};
    float acc1[4][4] = {};

#pragma unroll 2
    for (int sl = 0; sl < half_slabs; ++sl) {
      const int s = s_start + sl;
      const size_t tile = (e_base + s) * kW2RowBlocks + rb;
      const uint4 wv = ldg_stream_u4(w2_tc + tile * 32 + lane);
      const uint2 sv = __ldg(s2_tc + tile * 8 + g);
      const int k0 = s * 16;
      const uint2 xv0 = load_fp16_b_frag(row0, k0, c);
      const uint2 xv1 = has_t1 ? load_fp16_b_frag(row1, k0, c) : make_uint2(0u, 0u);

      const float2 sf0 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x & 0xFFFFu));
      const float2 sf1 = e4m3x2_to_f2(static_cast<uint16_t>(sv.x >> 16));
      const float2 sf2 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y & 0xFFFFu));
      const float2 sf3 = e4m3x2_to_f2(static_cast<uint16_t>(sv.y >> 16));
      const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
      const float slo[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
      const float shi[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t a[4];
        dequant_e2m1(ws[i], a);
        {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv0.x, xv0.y);
          acc0[i][0] = fmaf(slo[i], t[0], acc0[i][0]);
          acc0[i][1] = fmaf(slo[i], t[1], acc0[i][1]);
          acc0[i][2] = fmaf(shi[i], t[2], acc0[i][2]);
          acc0[i][3] = fmaf(shi[i], t[3], acc0[i][3]);
        }
        if (has_t1) {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv1.x, xv1.y);
          acc1[i][0] = fmaf(slo[i], t[0], acc1[i][0]);
          acc1[i][1] = fmaf(slo[i], t[1], acc1[i][1]);
          acc1[i][2] = fmaf(shi[i], t[2], acc1[i][2]);
          acc1[i][3] = fmaf(shi[i], t[3], acc1[i][3]);
        }
      }
    }

    auto flush_tile = [&](const float (&acc)[4][4], int n_valid, int t_sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = i * 16 + g;
        s_red[sub_rb][k_half][2 * c][row] = acc[i][0];
        s_red[sub_rb][k_half][2 * c + 1][row] = acc[i][1];
        s_red[sub_rb][k_half][2 * c][row + 8] = acc[i][2];
        s_red[sub_rb][k_half][2 * c + 1][row + 8] = acc[i][3];
      }
      __syncthreads();
      for (int t = 0; t < n_valid; ++t) {
        const int pair = s_pair[t_sub + t];
        const float rw = s_rw[t_sub + t];
        const float val = (s_red[srb][0][t][r] + s_red[srb][1][t][r]) *
                          (outer * s_inv[t_sub + t]);
        partial[static_cast<size_t>(pair) * kH + d_out] =
            (tp_world == 1)
                ? (__bfloat162float(__float2bfloat16_rn(val)) * rw)
                : (val * rw);
      }
      __syncthreads();
    };

    flush_tile(acc0, n0, 0);
    if (has_t1) flush_tile(acc1, n1, 8);
  }
}

// Grouped TensorCore MXFP8 W13 + SoftcappedSwiGLU Prefill (layers 20..23).
__global__ void __launch_bounds__(256, 4) moe_w13_swiglu_mxfp8_tc_prefill_kernel(
    const __half* __restrict__ x_fp16, const float* __restrict__ x_inv,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint4* __restrict__ w13_tc, const uint2* __restrict__ s13_tc,
    bf16* __restrict__ moe_inter_compact, int tp_world) {
  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  if (cnt <= 0) return;
  const int off = g_off[e];

  __shared__ int s_tok[16];
  __shared__ float s_inv[16];
  __shared__ float s_red[8][8][64];

  const int rb = blockIdx.x;
  const int kInter_loc = kInter / tp_world;
  const int rb_cnt = kInter_loc / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int blk_start = warp * 9;
  const size_t e_base = static_cast<size_t>(e) * kW13Slabs;
  const size_t eb_base = static_cast<size_t>(e) * 72;

  for (int t_base = 0; t_base < cnt; t_base += 16) {
    const int rem = cnt - t_base;
    const int n_tile = (rem < 16) ? rem : 16;
    if (threadIdx.x < n_tile) {
      const int tok = g_pairs[off + t_base + threadIdx.x] >> 3;
      s_tok[threadIdx.x] = tok;
      s_inv[threadIdx.x] = __ldg(x_inv + tok);
    }
    __syncthreads();

    const int n0 = (rem < 8) ? rem : 8;
    const int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
    const bool has_t1 = (n1 > 0);
    const __half* row0 =
        (g < n0) ? (x_fp16 + static_cast<size_t>(s_tok[g]) * kH) : nullptr;
    const __half* row1 =
        (g < n1) ? (x_fp16 + static_cast<size_t>(s_tok[8 + g]) * kH) : nullptr;

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    for (int bl = 0; bl < 9; ++bl) {
      const int blk = blk_start + bl;
      const uint2 sv = __ldg(s13_tc + ((eb_base + blk) * rb_cnt + rb) * 8 + g);
      const float slo[4] = {
          ue8m0_to_f32(static_cast<uint8_t>(sv.x & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 16) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>(sv.y & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 16) & 0xFFu))};
      const float shi[4] = {
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 8) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 24) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 8) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 24) & 0xFFu))};

      const int k0 = blk * 32;
      const uint2 x0_0 = load_fp16_b_frag(row0, k0, c);
      const uint2 x1_0 = load_fp16_b_frag(row0, k0 + 16, c);
      const uint2 x0_1 = has_t1 ? load_fp16_b_frag(row1, k0, c) : make_uint2(0u, 0u);
      const uint2 x1_1 = has_t1 ? load_fp16_b_frag(row1, k0 + 16, c) : make_uint2(0u, 0u);

      const size_t tile0 = (e_base + blk * 2) * rb_cnt + rb;
      const size_t tile1 = tile0 + rb_cnt;
      const uint4 w0a = ldg_stream_u4(w13_tc + tile0 * 64 + lane * 2 + 0);
      const uint4 w0b = ldg_stream_u4(w13_tc + tile0 * 64 + lane * 2 + 1);
      const uint4 w1a = ldg_stream_u4(w13_tc + tile1 * 64 + lane * 2 + 0);
      const uint4 w1b = ldg_stream_u4(w13_tc + tile1 * 64 + lane * 2 + 1);
      const uint2 q0[4] = {make_uint2(w0a.x, w0a.y), make_uint2(w0a.z, w0a.w),
                           make_uint2(w0b.x, w0b.y), make_uint2(w0b.z, w0b.w)};
      const uint2 q1[4] = {make_uint2(w1a.x, w1a.y), make_uint2(w1a.z, w1a.w),
                           make_uint2(w1b.x, w1b.y), make_uint2(w1b.z, w1b.w)};

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t a0[4], a1[4];
        dequant_e4m3_tile(q0[i], a0);
        dequant_e4m3_tile(q1[i], a1);
        {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a0, x0_0.x, x0_0.y);
          mma_m16n8k16_f16(t, a1, x1_0.x, x1_0.y);
          acc0[i][0] = fmaf(slo[i], t[0], acc0[i][0]);
          acc0[i][1] = fmaf(slo[i], t[1], acc0[i][1]);
          acc0[i][2] = fmaf(shi[i], t[2], acc0[i][2]);
          acc0[i][3] = fmaf(shi[i], t[3], acc0[i][3]);
        }
        if (has_t1) {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a0, x0_1.x, x0_1.y);
          mma_m16n8k16_f16(t, a1, x1_1.x, x1_1.y);
          acc1[i][0] = fmaf(slo[i], t[0], acc1[i][0]);
          acc1[i][1] = fmaf(slo[i], t[1], acc1[i][1]);
          acc1[i][2] = fmaf(shi[i], t[2], acc1[i][2]);
          acc1[i][3] = fmaf(shi[i], t[3], acc1[i][3]);
        }
      }
    }

    auto flush_tile = [&](const float (&acc)[4][4], int n_valid, int t_sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = i * 16 + g;
        s_red[warp][2 * c][row] = acc[i][0];
        s_red[warp][2 * c + 1][row] = acc[i][1];
        s_red[warp][2 * c][row + 8] = acc[i][2];
        s_red[warp][2 * c + 1][row + 8] = acc[i][3];
      }
      __syncthreads();
      if (threadIdx.x < n_valid * 32) {
        const int t = threadIdx.x >> 5;
        const int r = threadIdx.x & 31;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sg += s_red[w][t][r];
          su += s_red[w][t][r + 32];
        }
        const float sc = s_inv[t_sub + t];
        const float gd = __bfloat162float(__float2bfloat16_rn(sg * sc));
        const float ud = __bfloat162float(__float2bfloat16_rn(su * sc));
        const float cap_g = tanhf(gd * 0.25f) * 4.0f;
        const float sig_g = 1.0f / (1.0f + expf(-gd));
        const float cap_u = tanhf(ud * 0.04f) * 25.0f;
        const size_t out_off =
            static_cast<size_t>(off + t_base + t_sub + t) * kInter_loc +
            rb * 32 + r;
        moe_inter_compact[out_off] = __float2bfloat16_rn(cap_g * sig_g * cap_u);
      }
      __syncthreads();
    };

    flush_tile(acc0, n0, 0);
    if (has_t1) flush_tile(acc1, n1, 8);
  }
}

// Grouped TensorCore MXFP8 W2 Prefill (layers 20..23).
__global__ void __launch_bounds__(256, 4) moe_w2_mxfp8_tc_prefill_kernel(
    const __half* __restrict__ inter_fp16, const float* __restrict__ inter_inv,
    const float* __restrict__ topk_w,
    const int* __restrict__ g_expert_id, const int* __restrict__ g_cnt,
    const int* __restrict__ g_off, const int* __restrict__ g_pairs,
    const int* __restrict__ g_num_uniq,
    const uint4* __restrict__ w2_tc, const uint2* __restrict__ s2_tc,
    float* __restrict__ partial, int tp_world) {
  const int u = blockIdx.y;
  if (u >= *g_num_uniq) return;
  const int e = g_expert_id[u];
  const int cnt = g_cnt[u];
  if (cnt <= 0) return;
  const int off = g_off[e];

  __shared__ int s_pair[16];
  __shared__ float s_rw[16];
  __shared__ float s_inv[16];
  __shared__ float s_red[4][2][8][64];

  const int kInter_loc = kInter / tp_world;
  const int slabs_w2 = kInter_loc / 16;
  const int blks_w2 = slabs_w2 / 2;
  const int half_slabs = slabs_w2 >> 1;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int sub_rb = warp >> 1;
  const int k_half = warp & 1;
  const int rb = blockIdx.x * 4 + sub_rb;
  const int s_start = k_half * half_slabs;
  const size_t e_base = static_cast<size_t>(e) * slabs_w2;
  const size_t eb_base = static_cast<size_t>(e) * blks_w2;
  const int srb = threadIdx.x >> 6;
  const int r = threadIdx.x & 63;
  const int d_out = (blockIdx.x * 4 + srb) * 64 + r;

  for (int t_base = 0; t_base < cnt; t_base += 16) {
    const int rem = cnt - t_base;
    const int n_tile = (rem < 16) ? rem : 16;
    if (threadIdx.x < n_tile) {
      const int idx = off + t_base + threadIdx.x;
      const int pair = g_pairs[idx];
      s_pair[threadIdx.x] = pair;
      s_rw[threadIdx.x] = __ldg(topk_w + pair);
      s_inv[threadIdx.x] = __ldg(inter_inv + idx);
    }
    __syncthreads();

    const int n0 = (rem < 8) ? rem : 8;
    const int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
    const bool has_t1 = (n1 > 0);
    const __half* row0 =
        (g < n0) ? (inter_fp16 + static_cast<size_t>(off + t_base + g) * kInter_loc)
                 : nullptr;
    const __half* row1 =
        (g < n1) ? (inter_fp16 + static_cast<size_t>(off + t_base + 8 + g) * kInter_loc)
                 : nullptr;

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    for (int sl = 0; sl < half_slabs; ++sl) {
      const int s = s_start + sl;
      const int blk = s >> 1;
      const size_t tile = (e_base + s) * kW2RowBlocks + rb;
      const uint4 wa = ldg_stream_u4(w2_tc + tile * 64 + lane * 2 + 0);
      const uint4 wb = ldg_stream_u4(w2_tc + tile * 64 + lane * 2 + 1);
      const uint2 sv = __ldg(s2_tc + ((eb_base + blk) * kW2RowBlocks + rb) * 8 + g);
      const int k0 = s * 16;
      const uint2 xv0 = load_fp16_b_frag(row0, k0, c);
      const uint2 xv1 = has_t1 ? load_fp16_b_frag(row1, k0, c) : make_uint2(0u, 0u);

      const uint2 qs[4] = {make_uint2(wa.x, wa.y), make_uint2(wa.z, wa.w),
                           make_uint2(wb.x, wb.y), make_uint2(wb.z, wb.w)};
      const float slo[4] = {
          ue8m0_to_f32(static_cast<uint8_t>(sv.x & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 16) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>(sv.y & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 16) & 0xFFu))};
      const float shi[4] = {
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 8) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.x >> 24) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 8) & 0xFFu)),
          ue8m0_to_f32(static_cast<uint8_t>((sv.y >> 24) & 0xFFu))};

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t a[4];
        dequant_e4m3_tile(qs[i], a);
        {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv0.x, xv0.y);
          acc0[i][0] = fmaf(slo[i], t[0], acc0[i][0]);
          acc0[i][1] = fmaf(slo[i], t[1], acc0[i][1]);
          acc0[i][2] = fmaf(shi[i], t[2], acc0[i][2]);
          acc0[i][3] = fmaf(shi[i], t[3], acc0[i][3]);
        }
        if (has_t1) {
          float t[4] = {0.f, 0.f, 0.f, 0.f};
          mma_m16n8k16_f16(t, a, xv1.x, xv1.y);
          acc1[i][0] = fmaf(slo[i], t[0], acc1[i][0]);
          acc1[i][1] = fmaf(slo[i], t[1], acc1[i][1]);
          acc1[i][2] = fmaf(shi[i], t[2], acc1[i][2]);
          acc1[i][3] = fmaf(shi[i], t[3], acc1[i][3]);
        }
      }
    }

    auto flush_tile = [&](const float (&acc)[4][4], int n_valid, int t_sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = i * 16 + g;
        s_red[sub_rb][k_half][2 * c][row] = acc[i][0];
        s_red[sub_rb][k_half][2 * c + 1][row] = acc[i][1];
        s_red[sub_rb][k_half][2 * c][row + 8] = acc[i][2];
        s_red[sub_rb][k_half][2 * c + 1][row + 8] = acc[i][3];
      }
      __syncthreads();
      for (int t = 0; t < n_valid; ++t) {
        const int pair = s_pair[t_sub + t];
        const float rw = s_rw[t_sub + t];
        const float val = (s_red[srb][0][t][r] + s_red[srb][1][t][r]) *
                          s_inv[t_sub + t];
        partial[static_cast<size_t>(pair) * kH + d_out] =
            (tp_world == 1)
                ? (__bfloat162float(__float2bfloat16_rn(val)) * rw)
                : (val * rw);
      }
      __syncthreads();
    };

    flush_tile(acc0, n0, 0);
    if (has_t1) flush_tile(acc1, n1, 8);
  }
}

inline void launch_moe_nvfp4_tc_prefill_grouped(
    const bf16* mlp_in, const float* topk_w,
    const int* g_expert_id, const int* g_cnt, const int* g_off,
    const int* g_pairs, const int* g_num_uniq, int max_uniq,
    const uint4* w13_tc, const uint2* s13_tc, const float* w13_amax,
    const float* w13_denom, const uint4* w2_tc, const uint2* s2_tc,
    const float* w2_amax, const float* w2_denom,
    __half* x_fp16_scratch, float* x_inv_scratch,
    bf16* moe_inter_compact, __half* inter_fp16_scratch,
    float* inter_inv_scratch, float* moe_partial_scratch,
    int m, int tp_world, cudaStream_t st) {
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;
  const int total = m * 8;
  stage_rows_bf16_to_fp16_kernel<<<m, 256, 0, st>>>(
      mlp_in, x_fp16_scratch, x_inv_scratch, m, kH);
  moe_w13_swiglu_nvfp4_tc_prefill_kernel<<<dim3(rb_w13, max_uniq), 256, 0, st>>>(
      x_fp16_scratch, x_inv_scratch, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w13_tc, s13_tc, w13_amax, w13_denom, moe_inter_compact,
      tp_world);
  stage_rows_bf16_to_fp16_kernel<<<total, 256, 0, st>>>(
      moe_inter_compact, inter_fp16_scratch, inter_inv_scratch, total,
      kInter_loc);
  moe_w2_nvfp4_tc_prefill_kernel<<<dim3(9, max_uniq), 256, 0, st>>>(
      inter_fp16_scratch, inter_inv_scratch, topk_w, g_expert_id, g_cnt, g_off,
      g_pairs, g_num_uniq, w2_tc, s2_tc, w2_amax, w2_denom,
      moe_partial_scratch, tp_world);
}

inline void launch_moe_mxfp8_tc_prefill_grouped(
    const bf16* mlp_in, const float* topk_w,
    const int* g_expert_id, const int* g_cnt, const int* g_off,
    const int* g_pairs, const int* g_num_uniq, int max_uniq,
    const uint4* w13_tc, const uint2* s13_tc,
    const uint4* w2_tc, const uint2* s2_tc,
    __half* x_fp16_scratch, float* x_inv_scratch,
    bf16* moe_inter_compact, __half* inter_fp16_scratch,
    float* inter_inv_scratch, float* moe_partial_scratch,
    int m, int tp_world, cudaStream_t st) {
  const int kInter_loc = kInter / tp_world;
  const int rb_w13 = kInter_loc / 32;
  const int total = m * 8;
  stage_rows_bf16_to_fp16_kernel<<<m, 256, 0, st>>>(
      mlp_in, x_fp16_scratch, x_inv_scratch, m, kH);
  moe_w13_swiglu_mxfp8_tc_prefill_kernel<<<dim3(rb_w13, max_uniq), 256, 0, st>>>(
      x_fp16_scratch, x_inv_scratch, g_expert_id, g_cnt, g_off, g_pairs,
      g_num_uniq, w13_tc, s13_tc, moe_inter_compact, tp_world);
  stage_rows_bf16_to_fp16_kernel<<<total, 256, 0, st>>>(
      moe_inter_compact, inter_fp16_scratch, inter_inv_scratch, total,
      kInter_loc);
  moe_w2_mxfp8_tc_prefill_kernel<<<dim3(9, max_uniq), 256, 0, st>>>(
      inter_fp16_scratch, inter_inv_scratch, topk_w, g_expert_id, g_cnt, g_off,
      g_pairs, g_num_uniq, w2_tc, s2_tc, moe_partial_scratch, tp_world);
}

}  // namespace umminfer::inkling2::moetc
