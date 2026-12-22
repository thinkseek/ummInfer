// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 Dense MXFP8 (W8A16) + BF16 GEMM/GEMV kernels.
#include "dsv41_dense_fp8_sm90.cuh"
#include "dsv41_humming_dense_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace umminfer::dsv41::kernels {

namespace {

// ---- Load-time GPU Repack: MXFP8 [N, K] + UE8M0 [N/32, K/32] ---------------

__device__ __forceinline__ uint32_t pack_fp8_pair_rows(
    const uint8_t* row_lo, const uint8_t* row_hi, int k_off) {
  const uint32_t b0 = row_lo[k_off + 0];
  const uint32_t b1 = row_lo[k_off + 1];
  const uint32_t b2 = row_hi[k_off + 0];
  const uint32_t b3 = row_hi[k_off + 1];
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ void repack_mxfp8_tc_kernel(const uint8_t* __restrict__ w_raw,
                                       const uint8_t* __restrict__ s_raw,
                                       uint4* __restrict__ w_tc,
                                       uint8_t* __restrict__ s_tc, int n, int k,
                                       int dst_rb_offset, int dst_n_blocks) {
  const int n_blocks = n / 32;
  const int idx = blockIdx.x;  // slab * n_blocks + rb
  const int slab = idx / n_blocks;
  const int rb = idx - slab * n_blocks;
  const int lane = threadIdx.x;  // 0..31
  const int g = lane >> 2;       // 0..7
  const int c = lane & 3;        // 0..3
  const int k0 = slab * 16;
  const int n0 = rb * 32;

  const uint8_t* r0 = w_raw + static_cast<size_t>(n0 + g) * k;
  const uint8_t* r1 = w_raw + static_cast<size_t>(n0 + g + 8) * k;
  const uint8_t* r2 = w_raw + static_cast<size_t>(n0 + 16 + g) * k;
  const uint8_t* r3 = w_raw + static_cast<size_t>(n0 + 24 + g) * k;

  const uint32_t u0 = pack_fp8_pair_rows(r0, r1, k0 + 2 * c);
  const uint32_t u1 = pack_fp8_pair_rows(r0, r1, k0 + 2 * c + 8);
  const uint32_t u2 = pack_fp8_pair_rows(r2, r3, k0 + 2 * c);
  const uint32_t u3 = pack_fp8_pair_rows(r2, r3, k0 + 2 * c + 8);

  const int dst_rb = dst_rb_offset + rb;
  const size_t dst_tile = static_cast<size_t>(slab) * dst_n_blocks + dst_rb;
  w_tc[dst_tile * 32 + lane] = make_uint4(u0, u1, u2, u3);

  if ((slab & 1) == 0 && lane == 0) {
    const int grp = slab >> 1;
    const int k_groups = k / 32;
    s_tc[static_cast<size_t>(grp) * dst_n_blocks + dst_rb] =
        s_raw[static_cast<size_t>(rb) * k_groups + grp];
  }
}

// ---- Low-batch (M <= 8) Register-Direct MXFP8 Split-K TensorCore GEMM -------
//
// Each CTA processes 64 output rows (2 adjacent rb32 blocks) over a K-slice
// [grp0*32, grp1*32).
// 8 warps = 256 threads:
//   half    = warp & 1   (0 -> rb0 rows 0..31, 1 -> rb1 rows 32..63)
//   quarter = warp >> 1  (0..3 -> 4-way K split within the CTA)
// Pre-fetches the first 2 weight slabs BEFORE pdl_wait() so HBM3 latency hides
// behind the preceding kernel's tail.
// Max K per CTA chunk = 2048 (64 groups = 128 slabs -> 64*32*16 = 32 KB SMEM).

constexpr int kDenseThreads = 256;

__device__ __forceinline__ void mxfp8_tile_group_m8(
    float (&acc)[2][4], const uint4& w0, const uint4& w1, const uint2& x0,
    const uint2& x1, float scale) {
  // Tile 0 (rows 0..15): w0.x/w0.y (slab 0), w1.x/w1.y (slab 1)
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
  // Tile 1 (rows 16..31): w0.z/w0.w (slab 0), w1.z/w1.w (slab 1)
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

__device__ __forceinline__ void store_bf16x8_checked(bf16* dst, uint4 ov) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = ov;
  } else {
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    d32[0] = ov.x;
    d32[1] = ov.y;
    d32[2] = ov.z;
    d32[3] = ov.w;
  }
}

__device__ __forceinline__ void publish_bf16x8(
    const LamportRankMailbox& mbox, uint32_t stage, int tok, int col,
    uint4 ov) {
  const uint4 sv = sanitize_bf16x8(ov);
  const size_t u4_idx =
      (((static_cast<size_t>(stage * mbox.tp_world + mbox.tp_rank) *
             mbox.capacity_m +
         tok) *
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

template <bool kSplitK, bool kPublish, bool kFuseQRoPE = false>
__global__ void __launch_bounds__(kDenseThreads, 4) mxfp8_gemm_m8_kernel(
    const bf16* __restrict__ x, int ldx, const uint4* __restrict__ w_tc,
    const uint8_t* __restrict__ s_tc, bf16* __restrict__ y, int ldy, int m,
    int n, int k, int sk, int n_group, int x_gstride,
    float* __restrict__ part, int* __restrict__ counters,
    LamportRankMailbox mbox, const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin) {
  pdl_launch_dependents();

  const int tile_n = blockIdx.x;  // 0 .. n/64 - 1 (64 output rows)
  const int split = kSplitK ? blockIdx.y : 0;
  const int n_blocks = n >> 5;  // n / 32
  const int k_groups = k >> 5;  // k / 32

  // Split k_groups across `sk` CTAs cleanly.
  const int grp_begin = (k_groups * split) / sk;
  const int grp_end = (k_groups * (split + 1)) / sk;
  const int cta_groups = grp_end - grp_begin;
  const int cta_slabs = cta_groups * 2;
  if (cta_groups <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = warp & 1;     // 0 or 1 -> 32-row block
  const int quarter = warp >> 1; // 0..3  -> K quarter within CTA
  const int rb = tile_n * 2 + half;

  const int q_grp0 = (cta_groups * quarter) / 4;
  const int q_grp1 = (cta_groups * (quarter + 1)) / 4;
  const int n_q_grps = q_grp1 - q_grp0;

  // 2-group-ahead explicit register pipeline (ZERO arrays -> ZERO stack frame,
  // ZERO SMEM weight ring -> 4 CTAs/SM = 32 warps/SM on H20!).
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

  // Stage CTA's K-chunk of X [m, cta_groups*32] into sm_xs.
  const int group_col_off =
      (n_group > 0) ? ((tile_n * 64) / n_group) * x_gstride : 0;
  const bf16* x_row =
      x + static_cast<size_t>(warp) * ldx + group_col_off + grp_begin * 32;
  const float inv_w =
      stage_token_slabs_m8(sm_xs, cta_slabs, warp, warp < m, x_row);
  if (lane == 0) sm_inv[warp] = inv_w;
  __syncthreads();

  // Register-direct ping-pong MMA loop (zero register copy stalls on nw0/nw1!).
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  for (int idx_g = 0; idx_g < n_q_grps; idx_g += 2) {
    {
      const int qg = q_grp0 + idx_g;
      const uint2 x0 = x_slab_m8(sm_xs, 2 * qg, lane);
      const uint2 x1 = x_slab_m8(sm_xs, 2 * qg + 1, lane);
      mxfp8_tile_group_m8(acc, cw0, cw1, x0, x1, e8m0_to_float(cs));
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
      const uint2 x0 = x_slab_m8(sm_xs, 2 * qg, lane);
      const uint2 x1 = x_slab_m8(sm_xs, 2 * qg + 1, lane);
      mxfp8_tile_group_m8(acc, nw0, nw1, x0, x1, e8m0_to_float(ns));
      if (idx_g + 3 < n_q_grps) {
        const int gn = grp_begin + q_grp0 + idx_g + 3;
        const size_t sn = static_cast<size_t>(gn * 2) * n_blocks + rb;
        nw0 = ldg_stream_u4(w_tc + sn * 32 + lane);
        nw1 = ldg_stream_u4(w_tc + (sn + n_blocks) * 32 + lane);
        ns = __ldg(s_tc + static_cast<size_t>(gn) * n_blocks + rb);
      }
    }
  }

  __syncthreads();  // sm_xs dead; reuse smem for sm_red[4][8][68]
  constexpr int kRedStride = 68;
  constexpr int kRedPlane = kDecodeMaxM * kRedStride;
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
    uint32_t stage = 0;
    if constexpr (kPublish) {
      stage = ld_volatile_u32(mbox.stage_state + 0);
    }
    // 64 cols = 8 uint4s per token -> m * 8 <= 64 threads, 16-byte stores!
    if (threadIdx.x < m * 8) {
      const int t = threadIdx.x >> 3;
      const int v8 = threadIdx.x & 7;
      const int r0 = v8 * 8;
      const float inv = sm_inv[t];
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int c = r0 + k;
        v[k] = (sm_red[0 * kRedPlane + t * kRedStride + c] +
                sm_red[1 * kRedPlane + t * kRedStride + c] +
                sm_red[2 * kRedPlane + t * kRedStride + c] +
                sm_red[3 * kRedPlane + t * kRedStride + c]) *
               inv;
      }
      if constexpr (kFuseQRoPE) {
        // 8th 64-col tile of each 512-dim head = dims 448..511: interleaved
        // GPT-J pairs (2p, 2p+1) are already in v[0..7] -> zero SMEM reads!
        if ((tile_n & 7) == 7) {
          const int64_t pos = ldg_cg_s64(positions + t);
          const float* cs = cos_sin + static_cast<size_t>(pos) * 64 + v8 * 4;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float cc = __ldg(cs + p);
            const float ss = __ldg(cs + 32 + p);
            const float a = v[2 * p];
            const float b = v[2 * p + 1];
            v[2 * p] = a * cc - b * ss;
            v[2 * p + 1] = a * ss + b * cc;
          }
        }
      }
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int p = 0; p < 4; ++p) ow[p] = pack_bf16x2(v[2 * p], v[2 * p + 1]);
      const int col = tile_n * 64 + r0;
      store_bf16x8_checked(y + static_cast<size_t>(t) * ldy + col, ov);
      if constexpr (kPublish) {
        publish_bf16x8(mbox, stage, t, col, ov);
      }
    }
    if constexpr (kPublish) {
      if (tile_n == 0 && threadIdx.x == 0) {
        mbox.stage_state[1] = stage;
      }
    }
  } else {
    // Vectorized 16-byte float4 partial writes (m * 16 <= 128 threads!).
    float* pp =
        part + (static_cast<size_t>(tile_n) * sk + split) * (kDecodeMaxM * 64);
    if (threadIdx.x < m * 16) {
      const int t = threadIdx.x >> 4;
      const int v4 = threadIdx.x & 15;
      const int r0 = v4 * 4;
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

    uint32_t stage = 0;
    if constexpr (kPublish) {
      stage = ld_volatile_u32(mbox.stage_state + 0);
    }
    const float* pb = part + static_cast<size_t>(tile_n) * sk * (kDecodeMaxM * 64);
    if (threadIdx.x < m * 8) {
      const int t = threadIdx.x >> 3;
      const int v8 = threadIdx.x & 7;
      const int r0 = v8 * 8;
      float v[8] = {};
      for (int s = 0; s < sk; ++s) {
        const float* p = pb + s * (kDecodeMaxM * 64) + t * 64 + r0;
        const uint4 u0 = ldg_cg_u4(reinterpret_cast<const uint4*>(p));
        const uint4 u1 = ldg_cg_u4(reinterpret_cast<const uint4*>(p + 4));
        const float4 f0 = *reinterpret_cast<const float4*>(&u0);
        const float4 f1 = *reinterpret_cast<const float4*>(&u1);
        v[0] += f0.x; v[1] += f0.y; v[2] += f0.z; v[3] += f0.w;
        v[4] += f1.x; v[5] += f1.y; v[6] += f1.z; v[7] += f1.w;
      }
      if constexpr (kFuseQRoPE) {
        // 8th 64-col tile of each 512-dim head = dims 448..511: interleaved
        // GPT-J pairs (2p, 2p+1) live in v[0..7] -> pure in-register rotation!
        if ((tile_n & 7) == 7) {
          const int64_t pos = ldg_cg_s64(positions + t);
          const float* cs = cos_sin + static_cast<size_t>(pos) * 64 + v8 * 4;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float cc = __ldg(cs + p);
            const float ss = __ldg(cs + 32 + p);
            const float a = v[2 * p];
            const float b = v[2 * p + 1];
            v[2 * p] = a * cc - b * ss;
            v[2 * p + 1] = a * ss + b * cc;
          }
        }
      }
      uint4 ov;
      ov.x = pack_bf16x2(v[0], v[1]);
      ov.y = pack_bf16x2(v[2], v[3]);
      ov.z = pack_bf16x2(v[4], v[5]);
      ov.w = pack_bf16x2(v[6], v[7]);
      const int col = tile_n * 64 + r0;
      store_bf16x8_checked(y + static_cast<size_t>(t) * ldy + col, ov);
      if constexpr (kPublish) {
        publish_bf16x8(mbox, stage, t, col, ov);
      }
    }
    if constexpr (kPublish) {
      if (tile_n == 0 && threadIdx.x == 0) {
        mbox.stage_state[1] = stage;
      }
    }
  }
}

// ---- Prefill (M > 8) Tiled MXFP8 TensorCore GEMM (same single-copy W!) ------
//
// Each CTA computes BM=32 x BN=128 output tile using 8 warps = 256 threads:
//   nw = warp & 3  (0..3 -> 4 rb32 blocks = 128 output rows)
//   kw = warp >> 2 (0..1 -> 2-way K split per 64-K step)
// Each 64-K step stages 32 tokens x 64 K into sm_xs[4][2][32] (8 KB) with
// per-(token, 64-K) power-of-two FP16 scaling, reusing each uint4 FP8 weight
// load across 4 x 8 = 32 tokens (8 MMAs per uint4 load!).

__global__ void __launch_bounds__(256, 2) mxfp8_gemm_prefill_kernel(
    const bf16* __restrict__ x, int ldx, const uint4* __restrict__ w_tc,
    const uint8_t* __restrict__ s_tc, bf16* __restrict__ y, int ldy, int m,
    int n, int k, int n_group, int x_gstride, int sk,
    float* __restrict__ part, int* __restrict__ counters) {
  constexpr int kBM = 32;
  constexpr int kBN = 128;
  constexpr int kNT = 4;  // 32 / 8

  const int tile_n = blockIdx.x;  // 128-row tile (4 rb32 blocks)
  const int tile_m = blockIdx.y;  // 32-token tile
  const int split = blockIdx.z;   // K split (sk == 1 -> full K)
  const int m0 = tile_m * kBM;
  const int rb_base = tile_n * 4;
  const int n_blocks = n >> 5;
  const int n_tiles = (n + kBN - 1) / kBN;
  const int k_groups = k >> 5;
  const int n_steps = (k_groups + 1) >> 1;
  const int step_lo = (sk > 1) ? split * n_steps / sk : 0;
  const int step_hi = (sk > 1) ? (split + 1) * n_steps / sk : n_steps;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw = warp & 3;   // 0..3 -> rb32
  const int kw = warp >> 2;  // 0..1 -> 32-K group inside 64-K step
  const int rb = rb_base + nw;
  const bool valid_rb = (rb < n_blocks);

  // [4 token-tiles of 8][2 slab-pairs = 4 slabs = 64 K][kXSlabStride]
  __shared__ uint4 sm_xs[kNT][2 * kXSlabStride];
  __shared__ float sm_inv[kBM];
  // Epilogue K-half reduction: [32][128 + 4]
  __shared__ float sm_red[kBM][kBN + 4];

  float acc[2][kNT][4];
#pragma unroll
  for (int ti = 0; ti < 2; ++ti)
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[ti][nt][q] = 0.f;

  const int group_col_off =
      (n_group > 0) ? ((rb_base * 32) / n_group) * x_gstride : 0;

  // 8 consecutive threads stage 1 token's 64-K slice (8 elems/thread).
  const int t_local = tid >> 3;  // 0..31
  const int sub = tid & 7;       // 0..7 (8 elems each)
  const int t_global = m0 + t_local;
  const bool t_valid = (t_global < m);
  const int tok_tile = t_local >> 3;  // 0..3
  const int tok_in8 = t_local & 7;    // 0..7
  const int s_local = sub >> 1;       // 0..3 (which 16-K slab)
  const int hi_local = sub & 1;       // 0 or 1

  for (int st = step_lo; st < step_hi; ++st) {
    const int g_step = st * 2;
    const int k_base = g_step * 32;
    const bool has_g1 = (g_step + 1 < k_groups);
    const int step_k_len = has_g1 ? 64 : 32;

    // 1. Load 8 BF16 elements per thread & compute per-token amax across 8 threads.
    float v[8];
    float amax = 0.f;
    const int k_off = sub * 8;
    if (t_valid && k_off < step_k_len) {
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(t_global) * ldx + group_col_off + k_base +
          k_off));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    // 8-thread subgroup max (mask within 32-lane warp).
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    int sigma = 0;
    if (amax > 0.f) {
      sigma = 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127);
      sigma = max(-60, min(60, sigma));
    }
    const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
    if (sub == 0) {
      sm_inv[t_local] = __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
    }
    uint32_t* xw = reinterpret_cast<uint32_t*>(sm_xs[tok_tile]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const __half2 h2 = __floats2half2_rn(v[2 * c] * up, v[2 * c + 1] * up);
      const int idx = ((s_local >> 1) * kXSlabStride + tok_in8 * 4 + c) * 4 +
                      (s_local & 1) * 2 + hi_local;
      xw[idx] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    __syncthreads();

    // 2. Each warp computes one 32-K group (kw=0 -> g_step, kw=1 -> g_step+1).
    const int g_abs = g_step + kw;
    if (valid_rb && g_abs < k_groups) {
      const size_t s0 = static_cast<size_t>(g_abs * 2) * n_blocks + rb;
      const uint4 w0 = ldg_stream_u4(w_tc + s0 * 32 + lane);
      const uint4 w1 = ldg_stream_u4(w_tc + (s0 + n_blocks) * 32 + lane);
      const float w_scale =
          e8m0_to_float(__ldg(s_tc + static_cast<size_t>(g_abs) * n_blocks + rb));

      // Decode tile 0 & tile 1 FP8 weights ONCE and reuse across all 4 token-tiles!
      uint32_t a0_s0[4], a0_s1[4], a1_s0[4], a1_s1[4];
      a0_s0[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.x & 0xFFFFu));
      a0_s0[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.x >> 16));
      a0_s0[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.y & 0xFFFFu));
      a0_s0[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.y >> 16));
      a0_s1[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.x & 0xFFFFu));
      a0_s1[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.x >> 16));
      a0_s1[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.y & 0xFFFFu));
      a0_s1[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.y >> 16));

      a1_s0[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.z & 0xFFFFu));
      a1_s0[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.z >> 16));
      a1_s0[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.w & 0xFFFFu));
      a1_s0[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w0.w >> 16));
      a1_s1[0] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.z & 0xFFFFu));
      a1_s1[1] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.z >> 16));
      a1_s1[2] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.w & 0xFFFFu));
      a1_s1[3] = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w1.w >> 16));

      const int c = lane & 3;
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const uint2 x0 = x_slab_m8(sm_xs[nt], 2 * kw, lane);
        const uint2 x1 = x_slab_m8(sm_xs[nt], 2 * kw + 1, lane);
        const float sc_even = w_scale * sm_inv[nt * 8 + 2 * c];
        const float sc_odd = w_scale * sm_inv[nt * 8 + 2 * c + 1];

        float t0[4] = {0.f, 0.f, 0.f, 0.f};
        mma_m16n8k16_f16(t0, a0_s0, x0.x, x0.y);
        mma_m16n8k16_f16(t0, a0_s1, x1.x, x1.y);
        acc[0][nt][0] = fmaf(sc_even, t0[0], acc[0][nt][0]);
        acc[0][nt][1] = fmaf(sc_odd, t0[1], acc[0][nt][1]);
        acc[0][nt][2] = fmaf(sc_even, t0[2], acc[0][nt][2]);
        acc[0][nt][3] = fmaf(sc_odd, t0[3], acc[0][nt][3]);

        float t1[4] = {0.f, 0.f, 0.f, 0.f};
        mma_m16n8k16_f16(t1, a1_s0, x0.x, x0.y);
        mma_m16n8k16_f16(t1, a1_s1, x1.x, x1.y);
        acc[1][nt][0] = fmaf(sc_even, t1[0], acc[1][nt][0]);
        acc[1][nt][1] = fmaf(sc_odd, t1[1], acc[1][nt][1]);
        acc[1][nt][2] = fmaf(sc_even, t1[2], acc[1][nt][2]);
        acc[1][nt][3] = fmaf(sc_odd, t1[3], acc[1][nt][3]);
      }
    }
    __syncthreads();
  }

  // Combine kw=0 and kw=1 via sm_red[32][128+4] and store BF16 output.
  const int g = lane >> 2;
  const int c = lane & 3;
  if (kw == 0 && valid_rb) {
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const int row = nw * 32 + ti * 16 + g;
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        sm_red[nt * 8 + 2 * c][row] = acc[ti][nt][0];
        sm_red[nt * 8 + 2 * c + 1][row] = acc[ti][nt][1];
        sm_red[nt * 8 + 2 * c][row + 8] = acc[ti][nt][2];
        sm_red[nt * 8 + 2 * c + 1][row + 8] = acc[ti][nt][3];
      }
    }
  }
  __syncthreads();
  if (kw == 1 && valid_rb) {
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const int row = nw * 32 + ti * 16 + g;
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const int t0 = nt * 8 + 2 * c;
        const int t1 = nt * 8 + 2 * c + 1;
        const int col0 = rb_base * 32 + row;
        const int col1 = col0 + 8;
        if (sk <= 1) {
          if (m0 + t0 < m) {
            y[static_cast<size_t>(m0 + t0) * ldy + col0] =
                __float2bfloat16_rn(sm_red[t0][row] + acc[ti][nt][0]);
            y[static_cast<size_t>(m0 + t0) * ldy + col1] =
                __float2bfloat16_rn(sm_red[t0][row + 8] + acc[ti][nt][2]);
          }
          if (m0 + t1 < m) {
            y[static_cast<size_t>(m0 + t1) * ldy + col0] =
                __float2bfloat16_rn(sm_red[t1][row] + acc[ti][nt][1]);
            y[static_cast<size_t>(m0 + t1) * ldy + col1] =
                __float2bfloat16_rn(sm_red[t1][row + 8] + acc[ti][nt][3]);
          }
        } else {
          // FP32 partial slot [32 tokens][128 cols], dense per output tile.
          float* slot = part +
              (static_cast<size_t>(tile_m * n_tiles + tile_n) * sk + split) *
                  (kBM * kBN);
          slot[t0 * kBN + row] = sm_red[t0][row] + acc[ti][nt][0];
          slot[t0 * kBN + row + 8] = sm_red[t0][row + 8] + acc[ti][nt][2];
          slot[t1 * kBN + row] = sm_red[t1][row] + acc[ti][nt][1];
          slot[t1 * kBN + row + 8] = sm_red[t1][row + 8] + acc[ti][nt][3];
        }
      }
    }
  }

  if (sk > 1) {
    __syncthreads();
    const int tile_idx = tile_m * n_tiles + tile_n;
    if (!arrive_last_cta(counters + tile_idx, sk)) return;
    // Last CTA sums the sk FP32 partials and writes BF16 output once.
    const float* base =
        part + static_cast<size_t>(tile_idx) * sk * (kBM * kBN);
    for (int idx = threadIdx.x; idx < kBM * kBN; idx += 256) {
      const int t = idx / kBN;
      const int lc = idx - t * kBN;
      if (m0 + t >= m || tile_n * kBN + lc >= n) continue;
      float sum = 0.0f;
      for (int s = 0; s < sk; ++s)
        sum += base[static_cast<size_t>(s) * kBM * kBN + idx];
      y[static_cast<size_t>(m0 + t) * ldy + tile_n * kBN + lc] =
          __float2bfloat16_rn(sum);
    }
  }
}

// ---- Wave 165 Exact W8A16 Dequant + Hopper cuBLASLt BF16 WGMMA Prefill ------
//
// For prefill (M >= 32), warp-level m16n8k16 saturates at ~45 TFLOPS on H20,
// whereas Hopper WGMMA via cuBLASLt BF16 achieves ~125-135 TFLOPS (2.8x faster)
// with ZERO activation quantization error (100% exact W8A16, cos = 0.999999!).
// Dequantizing packed MXFP8 `w_tc` into a per-stream reusable BF16 scratch
// runs at HBM3 speed-of-light (~10-13 us per matrix) with 100% coalesced uint4
// reads and 100% coalesced uint4 stores via a tiny 1 KB/warp SMEM staging tile.

__global__ void __launch_bounds__(128, 8) dequant_mxfp8_tc_to_bf16_kernel(
    const uint4* __restrict__ w_tc, const uint8_t* __restrict__ s_tc,
    bf16* __restrict__ w_bf16, int n, int k) {
  const int n_blocks = n >> 5;  // n / 32
  const int k_slabs = k >> 4;   // k / 16
  const int total_tiles = k_slabs * n_blocks;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile_idx = blockIdx.x * 4 + warp;
  if (tile_idx >= total_tiles) return;

  const int slab = tile_idx / n_blocks;
  const int rb = tile_idx - slab * n_blocks;
  const int grp = slab >> 1;
  const int g = lane >> 2;  // 0..7
  const int c = lane & 3;   // 0..3

  const uint4 wv = ldg_stream_u4(w_tc + static_cast<size_t>(tile_idx) * 32 + lane);
  const float sc =
      e8m0_to_float(__ldg(s_tc + static_cast<size_t>(grp) * n_blocks + rb));

  __shared__ uint32_t sm_tile[4][32][8];  // 4 warps x 32 rows x 16 BF16 (8 u32)

  auto unpack_pair = [&](uint32_t u, int r_lo, int r_hi, int col_u32) {
    const uint32_t h_lo = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(u & 0xFFFFu));
    const uint32_t h_hi = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(u >> 16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
    sm_tile[warp][r_lo][col_u32] = pack_bf16x2(f0.x * sc, f0.y * sc);
    sm_tile[warp][r_hi][col_u32] = pack_bf16x2(f1.x * sc, f1.y * sc);
  };
  unpack_pair(wv.x, g, g + 8, c);
  unpack_pair(wv.y, g, g + 8, c + 4);
  unpack_pair(wv.z, g + 16, g + 24, c);
  unpack_pair(wv.w, g + 16, g + 24, c + 4);
  __syncwarp();

  // 100% coalesced 32-byte (2 x uint4) row stores: lane = row 0..31!
  const int dst_row = rb * 32 + lane;
  bf16* dst = w_bf16 + static_cast<size_t>(dst_row) * k + slab * 16;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sm_tile[warp][lane]);
  reinterpret_cast<uint4*>(dst)[0] = src_u4[0];
  reinterpret_cast<uint4*>(dst)[1] = src_u4[1];
}

struct DenseCublasPlanKey {
  int dev;
  int kind;  // 0=bf16->bf16, 1=bf16->f32, 2=f32->f32
  int m;
  int n;
  int k;
  int ldx;
  int ldy;
  bool operator==(const DenseCublasPlanKey& o) const {
    return dev == o.dev && kind == o.kind && m == o.m && n == o.n && k == o.k &&
           ldx == o.ldx && ldy == o.ldy;
  }
};
struct DenseCublasPlanHash {
  size_t operator()(const DenseCublasPlanKey& p) const {
    size_t h = static_cast<size_t>(p.dev);
    h = h * 1315423911u ^ static_cast<size_t>(p.kind);
    h = h * 1315423911u ^ static_cast<size_t>(p.m);
    h = h * 1315423911u ^ static_cast<size_t>(p.n);
    h = h * 1315423911u ^ static_cast<size_t>(p.k);
    h = h * 1315423911u ^ static_cast<size_t>(p.ldx);
    h = h * 1315423911u ^ static_cast<size_t>(p.ldy);
    return h;
  }
};
struct DenseCublasPlan {
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};
struct DenseStreamCublasCtx {
  int dev = 0;
  cublasLtHandle_t lt = nullptr;
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  void* lt_ws = nullptr;
  size_t lt_ws_bytes = 4 * 1024 * 1024;
  bf16* w_bf16 = nullptr;
  size_t w_bf16_elems = 0;
  float* x_f32 = nullptr;
  size_t x_f32_elems = 0;
  // Wave 167 Humming MXFP8 W8A8 Dense prefill scratch (zero permanent weight
  // VRAM; pre-allocated once per (dev, stream), zero mid-forward cudaFree).
  uint8_t* hm_w_flat = nullptr;
  size_t hm_w_flat_bytes = 0;
  uint8_t* hm_s_e8m0 = nullptr;
  size_t hm_s_e8m0_bytes = 0;
  uint8_t* hm_x_fp8 = nullptr;
  size_t hm_x_fp8_bytes = 0;
  float* hm_x_scale = nullptr;
  size_t hm_x_scale_elems = 0;
  int32_t* hm_locks = nullptr;
  bf16* hm_y_grp = nullptr;
  size_t hm_y_grp_elems = 0;
  // Never call blocking cudaFree mid-TP-forward (cudaFree implicitly syncs the
  // device and deadlocks against in-flight NVSwitch/Lamport collectives).
  std::vector<void*> retired_ptrs;
};

__global__ void bf16_to_f32_rowmajor_kernel(const bf16* __restrict__ x, int ldx,
                                            float* __restrict__ dst, int m,
                                            int k) {
  const size_t total = static_cast<size_t>(m) * k;
  const size_t idx8 =
      (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx8 >= total) return;
  const int row = static_cast<int>(idx8 / static_cast<size_t>(k));
  const int col = static_cast<int>(idx8 - static_cast<size_t>(row) * k);
  const bf16* src = x + static_cast<size_t>(row) * ldx + col;
  float* out = dst + idx8;
  if (col + 8 <= k && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
    const uint4 v = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    const float2 f2 = __bfloat1622float2(h[2]);
    const float2 f3 = __bfloat1622float2(h[3]);
    *reinterpret_cast<float4*>(out + 0) = make_float4(f0.x, f0.y, f1.x, f1.y);
    *reinterpret_cast<float4*>(out + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
  } else {
    for (int i = 0; i < 8 && col + i < k; ++i) {
      out[i] = __bfloat162float(src[i]);
    }
  }
}

static bool get_dense_cublas_ctx(int& out_dev, DenseStreamCublasCtx*& out_ctx,
                                 size_t need_w_bf16, size_t need_x_f32,
                                 cudaStream_t stream, std::mutex*& out_mu,
                                 std::unordered_map<DenseCublasPlanKey,
                                                    DenseCublasPlan,
                                                    DenseCublasPlanHash>*&
                                     out_plans) {
  static constexpr int kMaxDevs = 16;
  static std::mutex dev_mus[kMaxDevs];
  static std::unordered_map<uintptr_t, DenseStreamCublasCtx>
      dev_stream_ctxs[kMaxDevs];
  static std::unordered_map<DenseCublasPlanKey, DenseCublasPlan,
                            DenseCublasPlanHash>
      dev_plans[kMaxDevs];

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  const int dslot = (dev >= 0 && dev < kMaxDevs) ? dev : 0;
  const uintptr_t skey = reinterpret_cast<uintptr_t>(stream);

  std::lock_guard<std::mutex> lk(dev_mus[dslot]);
  auto& c = dev_stream_ctxs[dslot][skey];
  if (c.lt == nullptr) {
    c.dev = dev;
    if (cublasLtCreate(&c.lt) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescCreate(&c.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(c.op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                   &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(c.op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                   &trans_n, sizeof(trans_n));
    cublasLtMatmulPreferenceCreate(&c.pref);
    cublasLtMatmulPreferenceSetAttribute(
        c.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c.lt_ws_bytes,
        sizeof(c.lt_ws_bytes));
    if (cudaMalloc(&c.lt_ws, c.lt_ws_bytes) != cudaSuccess) return false;
  }
  if (need_w_bf16 > c.w_bf16_elems) {
    // Pre-size generously (32M BF16 = 64 MiB) so TP=4 never reallocates mid-
    // forward; if growth ever happens, retire old ptr without blocking cudaFree.
    bf16* prev = c.w_bf16;
    const size_t alloc_elems =
        std::max<size_t>(need_w_bf16, 32ULL * 1024 * 1024);
    bf16* next = nullptr;
    if (cudaMalloc(&next, alloc_elems * sizeof(bf16)) != cudaSuccess) {
      return false;
    }
    if (prev) c.retired_ptrs.push_back(prev);
    c.w_bf16 = next;
    c.w_bf16_elems = alloc_elems;
  }
  if (need_x_f32 > c.x_f32_elems) {
    // Pre-size generously (16M FP32 = 64 MiB, covers M<=3276 x K=5120) and
    // never call blocking cudaFree while NVSwitch/Lamport collectives may be
    // in flight on this GPU's stream.
    float* prev = c.x_f32;
    const size_t alloc_elems =
        std::max<size_t>(need_x_f32, 16ULL * 1024 * 1024);
    float* next = nullptr;
    if (cudaMalloc(&next, alloc_elems * sizeof(float)) != cudaSuccess) {
      return false;
    }
    if (prev) c.retired_ptrs.push_back(prev);
    c.x_f32 = next;
    c.x_f32_elems = alloc_elems;
  }
  out_dev = dev;
  out_ctx = &c;
  out_mu = &dev_mus[dslot];
  out_plans = &dev_plans[dslot];
  return true;
}

static bool run_dense_cublas_matmul(int kind, const void* w_ptr,
                                    const void* x_ptr, void* y_ptr, int m,
                                    int n, int k, int ldx, int ldy,
                                    float alpha, cudaStream_t stream) {
  int dev = 0;
  DenseStreamCublasCtx* ctx = nullptr;
  std::mutex* mu = nullptr;
  std::unordered_map<DenseCublasPlanKey, DenseCublasPlan,
                     DenseCublasPlanHash>* plans = nullptr;
  if (!get_dense_cublas_ctx(dev, ctx, 0, 0, stream, mu, plans)) return false;

  const cudaDataType_t a_type = (kind == 2) ? CUDA_R_32F : CUDA_R_16BF;
  const cudaDataType_t b_type = (kind == 2) ? CUDA_R_32F : CUDA_R_16BF;
  const cudaDataType_t c_type = (kind == 0) ? CUDA_R_16BF : CUDA_R_32F;

  DenseCublasPlanKey pkey{dev, kind, m, n, k, ldx, ldy};
  DenseCublasPlan plan{};
  {
    std::lock_guard<std::mutex> lk(*mu);
    auto it = plans->find(pkey);
    if (it == plans->end()) {
      DenseCublasPlan np{};
      cublasLtMatrixLayoutCreate(&np.a_desc, a_type, k, n, k);
      cublasLtMatrixLayoutCreate(&np.b_desc, b_type, k, m, ldx);
      cublasLtMatrixLayoutCreate(&np.c_desc, c_type, n, m, ldy);
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      if (cublasLtMatmulAlgoGetHeuristic(
              ctx->lt, ctx->op_desc, np.a_desc, np.b_desc, np.c_desc,
              np.c_desc, ctx->pref, 1, &heur, &returned) ==
              CUBLAS_STATUS_SUCCESS &&
          returned > 0) {
        np.algo = heur.algo;
        np.valid = true;
      }
      it = plans->emplace(pkey, np).first;
    }
    plan = it->second;
  }
  if (!plan.valid) return false;
  const float beta = 0.0f;
  return cublasLtMatmul(ctx->lt, ctx->op_desc, &alpha, w_ptr, plan.a_desc,
                        x_ptr, plan.b_desc, &beta, y_ptr, plan.c_desc, y_ptr,
                        plan.c_desc, &plan.algo, ctx->lt_ws, ctx->lt_ws_bytes,
                        stream) == CUBLAS_STATUS_SUCCESS;
}

// ---- Wave 167 Humming SM90 FP8 WGMMA MXFP8 W8A8 Dense Prefill Helpers -------
//
// 1. Unpacks lane-direct `w_tc` ([K/16][N/32][32] uint4) + `s_tc` ([K/32][N/32]
//    UE8M0) directly into Humming's `use_flat_weight=true` ([K/16][N/64][64][16B])
//    and permuted E8M0 scale ([K/32][N]) scratch buffers at HBM3 speed of light
//    (100% coalesced uint4 reads + 100% coalesced uint4 writes, 0 extra perm VRAM!).
__global__ void __launch_bounds__(128, 8) unpack_mxfp8_tc_to_humming_flat_kernel(
    const uint4* __restrict__ w_tc, const uint8_t* __restrict__ s_tc,
    uint4* __restrict__ w_flat_u4, uint8_t* __restrict__ s_hm, int n_sub, int k,
    int rb_offset, int total_n_blocks) {
  const int sub_n_blocks = n_sub >> 5;  // n_sub / 32
  const int k_slabs = k >> 4;           // k / 16
  const int total_tiles = k_slabs * sub_n_blocks;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile_idx = blockIdx.x * 4 + warp;
  if (tile_idx >= total_tiles) return;

  const int slab = tile_idx / sub_n_blocks;
  const int rb = tile_idx - slab * sub_n_blocks;
  const int g = lane >> 2;  // 0..7
  const int c = lane & 3;   // 0..3

  const size_t src_tile =
      static_cast<size_t>(slab) * total_n_blocks + rb_offset + rb;
  const uint4 wv = ldg_stream_u4(w_tc + src_tile * 32 + lane);

  __shared__ uint16_t sm[4][32][8];  // 4 warps x 32 rows x 16 bytes = 2 KB
  sm[warp][g + 0][c + 0] = static_cast<uint16_t>(wv.x & 0xFFFFu);
  sm[warp][g + 8][c + 0] = static_cast<uint16_t>(wv.x >> 16);
  sm[warp][g + 0][c + 4] = static_cast<uint16_t>(wv.y & 0xFFFFu);
  sm[warp][g + 8][c + 4] = static_cast<uint16_t>(wv.y >> 16);
  sm[warp][g + 16][c + 0] = static_cast<uint16_t>(wv.z & 0xFFFFu);
  sm[warp][g + 24][c + 0] = static_cast<uint16_t>(wv.z >> 16);
  sm[warp][g + 16][c + 4] = static_cast<uint16_t>(wv.w & 0xFFFFu);
  sm[warp][g + 24][c + 4] = static_cast<uint16_t>(wv.w >> 16);
  __syncwarp();

  // Exact linear 1-to-1 uint4 store into [K/16][N/64][64][16B]!
  w_flat_u4[static_cast<size_t>(tile_idx) * 32 + lane] =
      *reinterpret_cast<const uint4*>(sm[warp][lane]);

  // Expand [K/32][N/32] UE8M0 -> Humming [K/32][N] (perm=[0,8,16,24,32,40,48,56]).
  if ((slab & 1) == 0 && (rb & 1) == 0 && lane < 8) {
    const int grp = slab >> 1;
    const size_t s_base =
        static_cast<size_t>(grp) * total_n_blocks + rb_offset + rb;
    const uint32_t s0 = static_cast<uint32_t>(__ldg(s_tc + s_base + 0)) * 0x01010101u;
    const uint32_t s1 = static_cast<uint32_t>(__ldg(s_tc + s_base + 1)) * 0x01010101u;
    uint2* dst_s = reinterpret_cast<uint2*>(
        s_hm + static_cast<size_t>(grp) * n_sub + static_cast<size_t>(rb) * 32);
    dst_s[lane] = make_uint2(s0, s1);
  }
}

// 2. Dynamic per-token BF16 -> FP8 E4M3 quantization (supports strided ldx).
__global__ void __launch_bounds__(256, 4) bf16_to_fp8_dyn_token_kernel(
    const bf16* __restrict__ x, int ldx, uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale, int m, int k) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const int tid = threadIdx.x;
  const bf16* xrow = x + static_cast<size_t>(row) * ldx;
  const int n_vec8 = k >> 3;

  float amax = 0.0f;
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = ldg_cg_u4(reinterpret_cast<const uint4*>(xrow) + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float sm_max[8];
  if ((tid & 31) == 0) sm_max[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sm_max[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (tid == 0) {
      const float sc = fmaxf(v, 1e-12f) / 448.0f;
      sm_max[0] = sc;
      x_scale[row] = sc;
    }
  }
  __syncthreads();
  const float inv_sc = 1.0f / sm_max[0];

  uint2* dst = reinterpret_cast<uint2*>(x_fp8 + static_cast<size_t>(row) * k);
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(xrow + i * 8);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    const float2 f2 = __bfloat1622float2(h[2]);
    const float2 f3 = __bfloat1622float2(h[3]);
    const uint32_t q0 = cvt_f32x4_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc,
                                            f1.x * inv_sc, f1.y * inv_sc);
    const uint32_t q1 = cvt_f32x4_to_e4m3x4(f2.x * inv_sc, f2.y * inv_sc,
                                            f3.x * inv_sc, f3.y * inv_sc);
    dst[i] = make_uint2(q0, q1);
  }
}

__global__ void scatter_bf16_cols_kernel(const bf16* __restrict__ src,
                                         bf16* __restrict__ dst, int m,
                                         int n_cols, int ldy) {
  const int n_vec = n_cols >> 3;
  const size_t total = static_cast<size_t>(m) * n_vec;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<size_t>(n_vec));
  const int v = static_cast<int>(idx - static_cast<size_t>(row) * n_vec);
  reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * ldy)[v] =
      reinterpret_cast<const uint4*>(src)[idx];
}

static bool ensure_humming_dense_scratch(DenseStreamCublasCtx* c,
                                         std::mutex* mu, size_t need_w,
                                         size_t need_s, size_t need_x,
                                         size_t need_xs, size_t need_ygrp,
                                         cudaStream_t stream) {
  if (c->hm_locks != nullptr && need_w <= c->hm_w_flat_bytes &&
      need_s <= c->hm_s_e8m0_bytes && need_x <= c->hm_x_fp8_bytes &&
      need_xs <= c->hm_x_scale_elems && need_ygrp <= c->hm_y_grp_elems) {
    return true;
  }
  std::lock_guard<std::mutex> lk(*mu);
  if (c->hm_locks == nullptr) {
    if (cudaMalloc(&c->hm_locks, 65536 * sizeof(int32_t)) != cudaSuccess)
      return false;
    cudaMemsetAsync(c->hm_locks, 0, 65536 * sizeof(int32_t), stream);
  }
  if (need_w > c->hm_w_flat_bytes) {
    const size_t alloc = std::max<size_t>(need_w, 32ULL * 1024 * 1024);
    uint8_t* next = nullptr;
    if (cudaMalloc(&next, alloc) != cudaSuccess) return false;
    if (c->hm_w_flat) c->retired_ptrs.push_back(c->hm_w_flat);
    c->hm_w_flat = next;
    c->hm_w_flat_bytes = alloc;
  }
  if (need_s > c->hm_s_e8m0_bytes) {
    const size_t alloc = std::max<size_t>(need_s, 2ULL * 1024 * 1024);
    uint8_t* next = nullptr;
    if (cudaMalloc(&next, alloc) != cudaSuccess) return false;
    if (c->hm_s_e8m0) c->retired_ptrs.push_back(c->hm_s_e8m0);
    c->hm_s_e8m0 = next;
    c->hm_s_e8m0_bytes = alloc;
  }
  if (need_x > c->hm_x_fp8_bytes) {
    const size_t alloc = std::max<size_t>(need_x, 16ULL * 1024 * 1024);
    uint8_t* next = nullptr;
    if (cudaMalloc(&next, alloc) != cudaSuccess) return false;
    if (c->hm_x_fp8) c->retired_ptrs.push_back(c->hm_x_fp8);
    c->hm_x_fp8 = next;
    c->hm_x_fp8_bytes = alloc;
  }
  if (need_xs > c->hm_x_scale_elems) {
    const size_t alloc = std::max<size_t>(need_xs, 4096ULL);
    float* next = nullptr;
    if (cudaMalloc(&next, alloc * sizeof(float)) != cudaSuccess) return false;
    if (c->hm_x_scale) c->retired_ptrs.push_back(c->hm_x_scale);
    c->hm_x_scale = next;
    c->hm_x_scale_elems = alloc;
  }
  if (need_ygrp > c->hm_y_grp_elems) {
    const size_t alloc = std::max<size_t>(need_ygrp, 4ULL * 1024 * 1024);
    bf16* next = nullptr;
    if (cudaMalloc(&next, alloc * sizeof(bf16)) != cudaSuccess) return false;
    if (c->hm_y_grp) c->retired_ptrs.push_back(c->hm_y_grp);
    c->hm_y_grp = next;
    c->hm_y_grp_elems = alloc;
  }
  return true;
}

static bool humming_dense_shape_supported(int n, int k) {
  return (n == 1792 && k == 5120) || (n == 8192 && k == 1280) ||
         (n == 4096 && k == 1280) || (n == 1024 && k == 4096) ||
         (n == 5120 && k == 2048) || (n == 1152 && k == 5120) ||
         (n == 5120 && k == 576);
}

static bool run_dsv41_mxfp8_prefill_humming_w8a8(
    const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y, int ldy, int m,
    int n_group, int x_gstride, cudaStream_t stream) {
  static const bool enabled = []() {
    const char* e = std::getenv("UMM_DSV41_HUMMING_DENSE");
    return (e == nullptr || e[0] != '0');
  }();
  if (!enabled) return false;
  const bool grouped = (n_group > 0 && x_gstride > 0);
  const int n_sub = grouped ? n_group : w.n;
  if (!humming_dense_shape_supported(n_sub, w.k)) return false;
  if (!grouped && ldy != w.n) return false;

  int dev = 0;
  DenseStreamCublasCtx* ctx = nullptr;
  std::mutex* mu = nullptr;
  std::unordered_map<DenseCublasPlanKey, DenseCublasPlan,
                     DenseCublasPlanHash>* plans = nullptr;
  if (!get_dense_cublas_ctx(dev, ctx, 0, 0, stream, mu, plans)) return false;

  const size_t need_w = static_cast<size_t>(n_sub) * w.k;
  const size_t need_s = static_cast<size_t>(w.k / 32) * n_sub;
  const size_t need_x = static_cast<size_t>(m) * w.k;
  const size_t need_xs = static_cast<size_t>((m + 3) & ~3);
  const size_t need_ygrp = grouped ? (static_cast<size_t>(m) * n_sub) : 0;
  if (!ensure_humming_dense_scratch(ctx, mu, need_w, need_s, need_x, need_xs,
                                    need_ygrp, stream)) {
    return false;
  }

  const int total_n_blocks = w.n / 32;
  const int sub_tiles = (w.k / 16) * (n_sub / 32);
  if (grouped) {
    const int n_groups = w.n / n_group;
    for (int gi = 0; gi < n_groups; ++gi) {
      unpack_mxfp8_tc_to_humming_flat_kernel<<<(sub_tiles + 3) / 4, 128, 0,
                                               stream>>>(
          w.w_tc, w.scale_tc, reinterpret_cast<uint4*>(ctx->hm_w_flat),
          ctx->hm_s_e8m0, n_sub, w.k, gi * (n_sub / 32), total_n_blocks);
      bf16_to_fp8_dyn_token_kernel<<<m, 256, 0, stream>>>(
          x + static_cast<size_t>(gi) * x_gstride, ldx, ctx->hm_x_fp8,
          ctx->hm_x_scale, m, w.k);
      if (!launch_dsv41_humming_dense_w8a8_sm90(
              ctx->hm_x_fp8, ctx->hm_x_scale, ctx->hm_w_flat, ctx->hm_s_e8m0,
              ctx->hm_y_grp, ctx->hm_locks, m, n_sub, w.k, stream)) {
        return false;
      }
      const size_t total_vec = static_cast<size_t>(m) * (n_sub >> 3);
      scatter_bf16_cols_kernel<<<static_cast<unsigned>((total_vec + 255) / 256),
                                 256, 0, stream>>>(
          ctx->hm_y_grp, y + static_cast<size_t>(gi) * n_group, m, n_sub, ldy);
    }
    return true;
  }

  unpack_mxfp8_tc_to_humming_flat_kernel<<<(sub_tiles + 3) / 4, 128, 0,
                                           stream>>>(
      w.w_tc, w.scale_tc, reinterpret_cast<uint4*>(ctx->hm_w_flat),
      ctx->hm_s_e8m0, n_sub, w.k, 0, total_n_blocks);
  bf16_to_fp8_dyn_token_kernel<<<m, 256, 0, stream>>>(
      x, ldx, ctx->hm_x_fp8, ctx->hm_x_scale, m, w.k);
  return launch_dsv41_humming_dense_w8a8_sm90(
      ctx->hm_x_fp8, ctx->hm_x_scale, ctx->hm_w_flat, ctx->hm_s_e8m0, y,
      ctx->hm_locks, m, n_sub, w.k, stream);
}

static bool run_dsv41_mxfp8_prefill_cublaslt(
    const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y, int ldy, int m,
    int n_group, int x_gstride, cudaStream_t stream) {
  int dev = 0;
  DenseStreamCublasCtx* ctx = nullptr;
  std::mutex* mu = nullptr;
  std::unordered_map<DenseCublasPlanKey, DenseCublasPlan,
                     DenseCublasPlanHash>* plans = nullptr;
  const size_t need_elems = static_cast<size_t>(w.n) * w.k;
  if (!get_dense_cublas_ctx(dev, ctx, need_elems, 0, stream, mu, plans)) {
    return false;
  }

  // 1. Exact W8 -> BF16 dequantization of packed w_tc into per-stream scratch.
  const int total_tiles = (w.k / 16) * (w.n / 32);
  dequant_mxfp8_tc_to_bf16_kernel<<<(total_tiles + 3) / 4, 128, 0, stream>>>(
      w.w_tc, w.scale_tc, ctx->w_bf16, w.n, w.k);

  if (n_group > 0 && x_gstride > 0) {
    const int n_groups = w.n / n_group;
    for (int gi = 0; gi < n_groups; ++gi) {
      if (!run_dense_cublas_matmul(
              /*kind=*/0, ctx->w_bf16 + static_cast<size_t>(gi) * n_group * w.k,
              x + static_cast<size_t>(gi) * x_gstride,
              y + static_cast<size_t>(gi) * n_group, m, n_group, w.k, ldx, ldy,
              1.0f, stream)) {
        return false;
      }
    }
    return true;
  }
  return run_dense_cublas_matmul(/*kind=*/0, ctx->w_bf16, x, y, m, w.n, w.k,
                                 ldx, ldy, 1.0f, stream);
}

// ---- Fast SM90 BF16 TensorCore Linear (lm_head, gate, compressor, indexer) --
//
// Reads standard row-major BF16 W[N, K] (ZERO repack!) with 100% coalesced
// 128-byte cache-line ldg_stream_u4 loads, bank-conflict-free SMEM staging
// (stride 72 BF16 = 36 u32), and mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32
// on Hopper's 148 TFLOP/s BF16 TensorCores.
//
// Two specializations for M <= 8, K % 128 == 0:
//   - Large N (lm_head 32320x5120): BN=64 (4x16 rows x 2 K-halves), 505 CTAs.
//   - Small N (gate 384x5120, mtp.gate 128x5120, indexer): BN=16 (8 K-splits
//     inside CTA) + grid Split-K atomicAdd into float* y when ldy == n.

template <typename OutT>
__global__ void __launch_bounds__(256, 4) bf16_linear_tc_n64_m8_kernel(
    const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w,
    OutT* __restrict__ y, int ldy, int m, int n, int k, float out_scale) {
  pdl_launch_dependents();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw = warp & 3;   // 0..3 -> 16-row block inside 64-row tile
  const int kw = warp >> 2;  // 0..1 -> 64-K half inside 128-K step
  const int row0 = blockIdx.x * 64 + nw * 16;

  // Bank-conflict-free SMEM with double-buffered X (only 1 __syncthreads/step!):
  //   sm_w[8][16][72]   BF16 = 18,432 B (warp-private, stride 36 u32)
  //   sm_x[2][8][136]   BF16 =  4,352 B (stride 68 u32) -> total 22,784 B (4 CTAs/SM!)
  //   sm_red[2][8][68]  F32  =  4,352 B (reuses pipe after loop!)
  __shared__ union {
    struct {
      bf16 w[8][16][72];
      bf16 x[2][8][136];
    } pipe;
    float red[2][8][68];
  } sm;

  const int r_ld = lane >> 3;  // 0..3
  const int u_ld = lane & 7;   // 0..7 (8 BF16 = 16 B -> 8 lanes = 128B line!)
  const int g = lane >> 2;     // 0..7
  const int c = lane & 3;      // 0..3

  const int n_steps = k >> 7;  // k / 128
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  // Prefetch step 0 weights (4 x uint4 = 64 B/lane = 2 KB/warp, 100% coalesced).
  uint4 pw0{}, pw1{}, pw2{}, pw3{};
  auto load_w_step = [&](int k_off, uint4& o0, uint4& o1, uint4& o2,
                         uint4& o3) {
    const int r0 = row0 + r_ld;
    const int r1 = r0 + 4;
    const int r2 = r0 + 8;
    const int r3 = r0 + 12;
    const int col = k_off + kw * 64 + u_ld * 8;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    o0 = (r0 < n) ? ldg_stream_u4(reinterpret_cast<const uint4*>(
                        w + static_cast<size_t>(r0) * k + col))
                  : zero;
    o1 = (r1 < n) ? ldg_stream_u4(reinterpret_cast<const uint4*>(
                        w + static_cast<size_t>(r1) * k + col))
                  : zero;
    o2 = (r2 < n) ? ldg_stream_u4(reinterpret_cast<const uint4*>(
                        w + static_cast<size_t>(r2) * k + col))
                  : zero;
    o3 = (r3 < n) ? ldg_stream_u4(reinterpret_cast<const uint4*>(
                        w + static_cast<size_t>(r3) * k + col))
                  : zero;
  };

  if (n_steps > 0) load_w_step(0, pw0, pw1, pw2, pw3);

  uint32_t* sm_w_u32 = reinterpret_cast<uint32_t*>(sm.pipe.w[warp]);

  for (int step = 0; step < n_steps; ++step) {
    const int k_off = step * 128;
    const int buf = step & 1;
    // Cooperatively load X[0..m-1, k_off..k_off+127] (128 u4s -> 128 threads!).
    if (tid < 128) {
      const int t = tid >> 4;     // 0..7
      const int u = tid & 15;     // 0..15 (16 x 8 = 128 BF16)
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (t < m) {
        xv = ldg_cg_u4(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(t) * ldx + k_off + u * 8));
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[buf][t][u * 8]) = xv;
    }
    // Store prefetched step weights into warp-private SMEM.
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 0][u_ld * 8]) = pw0;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 4][u_ld * 8]) = pw1;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 8][u_ld * 8]) = pw2;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 12][u_ld * 8]) = pw3;

    // Issue NEXT step's 4 streaming weight loads BEFORE computing MMAs!
    if (step + 1 < n_steps) {
      load_w_step(k_off + 128, pw0, pw1, pw2, pw3);
    }
    __syncthreads();

    // 4 x BF16 m16n8k16 MMAs across K=64 (zero bank conflicts!).
    uint32_t* sm_x_u32 = reinterpret_cast<uint32_t*>(sm.pipe.x[buf]);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t a[4];
      a[0] = sm_w_u32[g * 36 + s * 8 + c];
      a[1] = sm_w_u32[(g + 8) * 36 + s * 8 + c];
      a[2] = sm_w_u32[g * 36 + s * 8 + c + 4];
      a[3] = sm_w_u32[(g + 8) * 36 + s * 8 + c + 4];
      const uint32_t b0 = sm_x_u32[g * 68 + kw * 32 + s * 8 + c];
      const uint32_t b1 = sm_x_u32[g * 68 + kw * 32 + s * 8 + c + 4];
      mma_m16n8k16_bf16(acc, a, b0, b1);
    }
    __syncwarp();
  }
  __syncthreads();

  // Combine kw=0 and kw=1 via sm.red[2][8][68] and write output.
  const int r_lo = nw * 16 + g;
  sm.red[kw][2 * c][r_lo] = acc[0];
  sm.red[kw][2 * c + 1][r_lo] = acc[1];
  sm.red[kw][2 * c][r_lo + 8] = acc[2];
  sm.red[kw][2 * c + 1][r_lo + 8] = acc[3];
  __syncthreads();

  for (int i = tid; i < m * 64; i += 256) {
    const int t = i >> 6;
    const int r = i & 63;
    const int gr = blockIdx.x * 64 + r;
    if (gr < n) {
      const float val = (sm.red[0][t][r] + sm.red[1][t][r]) * out_scale;
      if constexpr (std::is_same_v<OutT, float>) {
        y[static_cast<size_t>(t) * ldy + gr] = val;
      } else {
        y[static_cast<size_t>(t) * ldy + gr] = __float2bfloat16_rn(val);
      }
    }
  }
}

// Small-N BF16 TensorCore Split-K kernel (MoE Router 384x5120, DSpark Router
// 128x5120, indexer wk/weights_proj): BN=16 per CTA, 8 warps split K 8 ways
// inside the CTA, and optional grid Split-K atomicAdd into float* y!
template <bool kAtomic>
__global__ void __launch_bounds__(256, 3) bf16_linear_tc_n16_f32_m8_kernel(
    const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w,
    float* __restrict__ y, int ldy, int m, int n, int k, int sk,
    float out_scale) {
  pdl_launch_dependents();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7 -> 8-way K split inside CTA!
  const int lane = tid & 31;
  const int row0 = blockIdx.x * 16;
  const int split = kAtomic ? blockIdx.y : 0;

  // Each step covers 8 warps * 64 K = 512 K!
  // Divide k_64_chunks = k / 64 evenly across `sk` splits (each split gets
  // steps of up to 8 warps * 64 K).
  const int k_chunks64 = k >> 6;
  const int c_begin = (k_chunks64 * split) / sk;
  const int c_end = (k_chunks64 * (split + 1)) / sk;
  if (c_begin >= c_end) return;

  __shared__ union {
    struct {
      bf16 w[8][16][72];   // 18,432 B
      bf16 x[8][520];      //  8,320 B (8 tokens x 512 K padded to 520)
    } pipe;
    float red[8][8][20];   //  5,120 B
  } sm;

  const int r_ld = lane >> 3;  // 0..3
  const int u_ld = lane & 7;   // 0..7
  const int g = lane >> 2;     // 0..7
  const int c = lane & 3;      // 0..3
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  uint32_t* sm_w_u32 = reinterpret_cast<uint32_t*>(sm.pipe.w[warp]);
  uint32_t* sm_x_u32 = reinterpret_cast<uint32_t*>(sm.pipe.x);

  for (int cb = c_begin; cb < c_end; cb += 8) {
    const int my_c = cb + warp;
    const int k_step0 = cb * 64;
    const int n_c_step = min(8, c_end - cb);
    const int n_u4_row = n_c_step * 8;  // <= 64 uint4s per token

    // Load warp's 16x64 W tile FIRST (overlaps with X load below!).
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = w0, w2 = w0, w3 = w0;
    if (my_c < c_end) {
      const int col = my_c * 64 + u_ld * 8;
      const int r0 = row0 + r_ld;
      if (r0 < n)
        w0 = ldg_stream_u4(reinterpret_cast<const uint4*>(
            w + static_cast<size_t>(r0) * k + col));
      if (r0 + 4 < n)
        w1 = ldg_stream_u4(reinterpret_cast<const uint4*>(
            w + static_cast<size_t>(r0 + 4) * k + col));
      if (r0 + 8 < n)
        w2 = ldg_stream_u4(reinterpret_cast<const uint4*>(
            w + static_cast<size_t>(r0 + 8) * k + col));
      if (r0 + 12 < n)
        w3 = ldg_stream_u4(reinterpret_cast<const uint4*>(
            w + static_cast<size_t>(r0 + 12) * k + col));
    }

    // Cooperatively load X[0..m-1, k_step0..k_step0 + n_c_step*64 - 1]
    for (int i = tid; i < 8 * n_u4_row; i += 256) {
      const int t = i / n_u4_row;
      const int u = i - t * n_u4_row;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (t < m) {
        xv = ldg_cg_u4(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(t) * ldx + k_step0 + u * 8));
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[t][u * 8]) = xv;
    }

    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 0][u_ld * 8]) = w0;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 4][u_ld * 8]) = w1;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 8][u_ld * 8]) = w2;
    *reinterpret_cast<uint4*>(&sm.pipe.w[warp][r_ld + 12][u_ld * 8]) = w3;
    __syncthreads();

    if (my_c < c_end) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4];
        a[0] = sm_w_u32[g * 36 + s * 8 + c];
        a[1] = sm_w_u32[(g + 8) * 36 + s * 8 + c];
        a[2] = sm_w_u32[g * 36 + s * 8 + c + 4];
        a[3] = sm_w_u32[(g + 8) * 36 + s * 8 + c + 4];
        const uint32_t b0 = sm_x_u32[g * 260 + warp * 32 + s * 8 + c];
        const uint32_t b1 = sm_x_u32[g * 260 + warp * 32 + s * 8 + c + 4];
        mma_m16n8k16_bf16(acc, a, b0, b1);
      }
    }
    __syncthreads();
  }

  sm.red[warp][2 * c][g] = acc[0];
  sm.red[warp][2 * c + 1][g] = acc[1];
  sm.red[warp][2 * c][g + 8] = acc[2];
  sm.red[warp][2 * c + 1][g + 8] = acc[3];
  __syncthreads();

  if (tid < m * 16) {
    const int t = tid >> 4;
    const int r = tid & 15;
    const int gr = row0 + r;
    if (gr < n) {
      float sum = 0.f;
#pragma unroll
      for (int w_i = 0; w_i < 8; ++w_i) sum += sm.red[w_i][t][r];
      sum *= out_scale;
      float* dst = y + static_cast<size_t>(t) * ldy + gr;
      if constexpr (kAtomic) {
        atomicAdd(dst, sum);
      } else {
        *dst = sum;
      }
    }
  }
}

// Generic fallback BF16 linear (prefill M > 8 or non-multiple-of-64 K).
template <typename OutT, int kMBlock>
__global__ void __launch_bounds__(256, 3) bf16_linear_kernel(
    const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w,
    OutT* __restrict__ y, int ldy, int m, int n, int k, float out_scale) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + warp;
  const int m0 = blockIdx.y * kMBlock;
  const int m_rem = min(kMBlock, m - m0);
  const bool valid_row = (row < n);
  const bf16* w_row = valid_row ? (w + static_cast<size_t>(row) * k) : w;

  constexpr int kChunk = 1024;
  __shared__ uint4 sm_x[kMBlock][kChunk / 8];

  float acc[kMBlock];
#pragma unroll
  for (int t = 0; t < kMBlock; ++t) acc[t] = 0.f;

  for (int k0 = 0; k0 < k; k0 += kChunk) {
    const int c_len = min(kChunk, k - k0);
    const int n_u4 = c_len >> 3;
    for (int i = tid; i < m_rem * n_u4; i += 256) {
      const int t = i / n_u4;
      const int c = i - t * n_u4;
      sm_x[t][c] = ldg_cg_u4(reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(m0 + t) * ldx + k0) + c);
    }
    __syncthreads();

    if (valid_row) {
      const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row + k0);
      uint4 wv[4];
      const int n_steps = (c_len + 255) >> 8;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (s < n_steps && (s * 32 + lane) < n_u4) {
          wv[s] = ldg_stream_u4(w_u4 + s * 32 + lane);
        }
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (s < n_steps && (s * 32 + lane) < n_u4) {
          const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv[s]);
          float wf[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(wh[i]);
            wf[2 * i] = f.x;
            wf[2 * i + 1] = f.y;
          }
#pragma unroll
          for (int t = 0; t < kMBlock; ++t) {
            if (t < m_rem) {
              const uint4 xv = sm_x[t][s * 32 + lane];
              const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xh[i]);
                acc[t] = fmaf(wf[2 * i], f.x, acc[t]);
                acc[t] = fmaf(wf[2 * i + 1], f.y, acc[t]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (valid_row) {
#pragma unroll
    for (int t = 0; t < kMBlock; ++t) {
      if (t < m_rem) {
        const float s = warp_sum_f32(acc[t]) * out_scale;
        if (lane == 0) {
          if constexpr (std::is_same_v<OutT, float>) {
            y[static_cast<size_t>(m0 + t) * ldy + row] = s;
          } else {
            y[static_cast<size_t>(m0 + t) * ldy + row] = __float2bfloat16_rn(s);
          }
        }
      }
    }
  }
}

// Heuristic Split-K for H20 (78 SMs x 4 CTAs/SM = 312 slots): fits the largest
// integer Split-K inside ONE full 312-CTA wave (avoiding wave-2 tail quantization
// on tiles=80 shapes like wo_b and shared_w2 where sk=3 -> 240 CTAs beats sk=4!)
// while keeping CTA K-chunk <= 60 groups (<= 31.7 KB xs SMEM).
int choose_mxfp8_sk(int n, int k, int max_sk) {
  const int tiles = n / 64;
  const int k_groups = k / 32;
  const int min_sk = std::max(1, (k_groups + 59) / 60);
  int sk = min_sk;
  if (tiles < 312) {
    int wave_sk = 312 / tiles;
    while (wave_sk > min_sk && (k_groups / wave_sk) < 6) --wave_sk;
    sk = std::max(sk, wave_sk);
  }
  if (max_sk > 0) sk = std::min(sk, max_sk);
  while (((k_groups + sk - 1) / sk) > 60 && sk < max_sk) ++sk;
  return std::max(1, sk);
}

template <typename KernelFn>
inline void ensure_optin_smem_per_device(KernelFn fn, size_t dyn_bytes,
                                         std::atomic<uint32_t>& dev_mask) {
  if (dyn_bytes <= 30720) return;
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit == 0u || (dev_mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(dyn_bytes));
    if (bit != 0u) dev_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

// Standalone interleaved GPT-J RoPE on dims 448..511 of [m, n_heads, 512] rows;
// one block per (token, head), 32 threads per pair (2i, 2i+1). Fallback for the
// M > 8 prefill shape outside the fused decode m8 kernel.
__global__ void wq_rope_interleaved_kernel(
    bf16* __restrict__ y, int ldy, int m, int n_heads,
    const int64_t* __restrict__ positions, const float* __restrict__ cos_sin) {
  const int bh = blockIdx.x;
  const int t = bh / n_heads;
  const int h = bh - t * n_heads;
  const int i = threadIdx.x;
  if (t >= m || i >= 32) return;
  const float* cs =
      cos_sin + static_cast<size_t>(ldg_cg_s64(positions + t)) * 64;
  bf16* base =
      y + static_cast<size_t>(t) * ldy + static_cast<size_t>(h) * kHeadDim +
      kNopeDim;
  const float a = __bfloat162float(base[2 * i]);
  const float b = __bfloat162float(base[2 * i + 1]);
  const float c = __ldg(cs + i);
  const float s = __ldg(cs + 32 + i);
  base[2 * i] = __float2bfloat16_rn(a * c - b * s);
  base[2 * i + 1] = __float2bfloat16_rn(a * s + b * c);
}

}  // namespace

void repack_mxfp8_tc(const uint8_t* w_fp8_raw, const uint8_t* scale_ue8m0_raw,
                     Mxfp8TcWeight dst, cudaStream_t stream) {
  const int n_blocks = dst.n / 32;
  const int k_slabs = dst.k / 16;
  repack_mxfp8_tc_kernel<<<k_slabs * n_blocks, 32, 0, stream>>>(
      w_fp8_raw, scale_ue8m0_raw, dst.w_tc, dst.scale_tc, dst.n, dst.k, 0,
      n_blocks);
}

void repack_mxfp8_fused2_tc(const uint8_t* w_a, const uint8_t* s_a, int n_a,
                            const uint8_t* w_b, const uint8_t* s_b, int n_b,
                            Mxfp8TcWeight dst, cudaStream_t stream) {
  const int dst_n_blocks = dst.n / 32;
  const int k_slabs = dst.k / 16;
  repack_mxfp8_tc_kernel<<<k_slabs * (n_a / 32), 32, 0, stream>>>(
      w_a, s_a, dst.w_tc, dst.scale_tc, n_a, dst.k, 0, dst_n_blocks);
  repack_mxfp8_tc_kernel<<<k_slabs * (n_b / 32), 32, 0, stream>>>(
      w_b, s_b, dst.w_tc, dst.scale_tc, n_b, dst.k, n_a / 32, dst_n_blocks);
}

void launch_dsv41_mxfp8_gemm(const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y,
                             int ldy, int m, DenseSplitKWorkspace ws,
                             cudaStream_t stream, int n_group, int x_gstride,
                             const LamportRankMailbox* publish_mbox,
                             bool enable_pdl, int force_sk) {
  if (m <= 0) return;

  if (m <= kDecodeMaxM && (w.n % 64) == 0) {
    const int tiles = w.n / 64;
    const int max_sk = (ws.part && ws.counters && tiles <= ws.max_tiles)
                           ? ws.max_sk
                           : 1;
    int sk = (force_sk > 0) ? std::min(force_sk, max_sk)
                            : choose_mxfp8_sk(w.n, w.k, max_sk);
    const int k_groups = w.k / 32;
    const int max_cta_groups = (k_groups + sk - 1) / sk;
    const size_t xs_bytes =
        static_cast<size_t>(max_cta_groups) * kXSlabStride * sizeof(uint4);
    constexpr size_t kRedBytes = 4 * kDecodeMaxM * 68 * sizeof(float);
    const size_t smem_bytes = std::max(xs_bytes, kRedBytes);

    LamportRankMailbox mbox_val{};
    const bool pub = (publish_mbox != nullptr && publish_mbox->stage_state != nullptr);
    if (pub) mbox_val = *publish_mbox;

    dim3 grid(tiles, sk, 1);
    dim3 block(kDenseThreads, 1, 1);

    static std::atomic<uint32_t> mask_f_t{0}, mask_f_f{0}, mask_t_t{0}, mask_t_f{0};
    if (sk == 1) {
      if (pub) {
        ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<false, true>, smem_bytes, mask_f_t);
        launch_pdl(mxfp8_gemm_m8_kernel<false, true>, grid, block, smem_bytes,
                   stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y, ldy, m,
                   w.n, w.k, 1, n_group, x_gstride, ws.part, ws.counters,
                   mbox_val, nullptr, nullptr);
      } else {
        ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<false, false>, smem_bytes, mask_f_f);
        launch_pdl(mxfp8_gemm_m8_kernel<false, false>, grid, block, smem_bytes,
                   stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y, ldy, m,
                   w.n, w.k, 1, n_group, x_gstride, ws.part, ws.counters,
                   mbox_val, nullptr, nullptr);
      }
    } else {
      if (pub) {
        ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<true, true>, smem_bytes, mask_t_t);
        launch_pdl(mxfp8_gemm_m8_kernel<true, true>, grid, block, smem_bytes,
                   stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y, ldy, m,
                   w.n, w.k, sk, n_group, x_gstride, ws.part, ws.counters,
                   mbox_val, nullptr, nullptr);
      } else {
        ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<true, false>, smem_bytes, mask_t_f);
        launch_pdl(mxfp8_gemm_m8_kernel<true, false>, grid, block, smem_bytes,
                   stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y, ldy, m,
                   w.n, w.k, sk, n_group, x_gstride, ws.part, ws.counters,
                   mbox_val, nullptr, nullptr);
      }
    }
    return;
  }

  // Wave 167 Prefill (M >= 64): Humming SM90 FP8 WGMMA MXFP8 W8A8 (Stream-K,
  // NO-TMA, DynamicToken FP8, zero permanent weight VRAM, ~1.5-1.7x faster
  // than cuBLASLt BF16 W8A16!). Falls through to cuBLASLt for other shapes.
  if (m >= 64 && (w.n % 64) == 0 && (w.k % 64) == 0) {
    if (run_dsv41_mxfp8_prefill_humming_w8a8(x, ldx, w, y, ldy, m, n_group,
                                             x_gstride, stream)) {
      return;
    }
  }

  // Wave 165 Prefill (M >= 64): Exact W8A16 dequant + Hopper cuBLASLt BF16
  // WGMMA (~130 TFLOPS, 2.3x faster than warp m16n8k16 with cos = 0.999999!).
  if (m >= 64 && (w.n % 32) == 0 && (w.k % 32) == 0) {
    if (run_dsv41_mxfp8_prefill_cublaslt(x, ldx, w, y, ldy, m, n_group,
                                         x_gstride, stream)) {
      return;
    }
  }

  // Medium prefill (8 < M < 64) or fallback: BM=32, BN=128 tiled m16n8k16.
  const int n_tiles = (w.n + 127) / 128;
  const int m_tiles = (m + 31) / 32;
  dim3 block(256, 1, 1);

  int sk = 1;
  if (m <= 64 && ws.part != nullptr && ws.counters != nullptr) {
    const int n_steps = (w.k / 32 + 1) / 2;
    const size_t cap_floats =
        static_cast<size_t>(ws.max_tiles) * ws.max_sk * (8 * 64);
    const int cap_slots = static_cast<int>(cap_floats / (32 * 128));
    const int base_ctas = m_tiles * n_tiles;
    if (base_ctas < 128 && n_steps >= 16) {
      int want = (192 + base_ctas - 1) / base_ctas;  // ~2 resident waves
      want = std::min(want, n_steps / 8);             // >= 8 K-steps/split
      want = std::min(want, cap_slots / base_ctas);   // fit the part buffer
      sk = std::max(1, want);
    }
  }

  mxfp8_gemm_prefill_kernel<<<dim3(n_tiles, m_tiles, sk), block, 0, stream>>>(
      x, ldx, w.w_tc, w.scale_tc, y, ldy, m, w.n, w.k, n_group, x_gstride,
      sk, ws.part, ws.counters);
}

void launch_dsv41_mxfp8_gemm_q_rope(
    const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y, int ldy, int m,
    const int64_t* positions, const float* cos_sin, int n_heads,
    DenseFp8Workspace ws, cudaStream_t stream, bool enable_pdl) {
  if (m <= 0 || positions == nullptr || cos_sin == nullptr) return;

  if (m <= kDecodeMaxM && (w.n % 64) == 0) {
    const int tiles = w.n / 64;
    const int max_sk = (ws.part && ws.counters && tiles <= ws.max_tiles)
                           ? ws.max_sk
                           : 1;
    const int sk = choose_mxfp8_sk(w.n, w.k, max_sk);
    const int k_groups = w.k / 32;
    const int max_cta_groups = (k_groups + sk - 1) / sk;
    const size_t xs_bytes =
        static_cast<size_t>(max_cta_groups) * kXSlabStride * sizeof(uint4);
    constexpr size_t kRedBytes = 4 * kDecodeMaxM * 68 * sizeof(float);
    const size_t smem_bytes = std::max(xs_bytes, kRedBytes);
    dim3 grid(tiles, sk, 1);
    dim3 block(kDenseThreads, 1, 1);
    static std::atomic<uint32_t> mask_q1{0}, mask_qk{0};
    LamportRankMailbox no_mbox{};
    if (sk == 1) {
      ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<false, false, true>,
                                   smem_bytes, mask_q1);
      launch_pdl(mxfp8_gemm_m8_kernel<false, false, true>, grid, block,
                 smem_bytes, stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y,
                 ldy, m, w.n, w.k, 1, 0, 0, ws.part, ws.counters, no_mbox,
                 positions, cos_sin);
    } else {
      ensure_optin_smem_per_device(mxfp8_gemm_m8_kernel<true, false, true>,
                                   smem_bytes, mask_qk);
      launch_pdl(mxfp8_gemm_m8_kernel<true, false, true>, grid, block,
                 smem_bytes, stream, enable_pdl, x, ldx, w.w_tc, w.scale_tc, y,
                 ldy, m, w.n, w.k, sk, 0, 0, ws.part, ws.counters, no_mbox,
                 positions, cos_sin);
    }
    return;
  }

  // M > 8 or N % 64 != 0: tiled GEMM then the same interleaved GPT-J RoPE.
  launch_dsv41_mxfp8_gemm(x, ldx, w, y, ldy, m, ws, stream);
  if (n_heads > 0) {
    wq_rope_interleaved_kernel<<<m * n_heads, 32, 0, stream>>>(
        y, ldy, m, n_heads, positions, cos_sin);
  }
}

void launch_dsv41_bf16_linear_f32(const bf16* x, int ldx, const bf16* w,
                                  float* y, int ldy, int m, int n, int k,
                                  cudaStream_t stream, float out_scale) {
  if (m <= 0 || n <= 0) return;
  if (m <= kDecodeMaxM && (k % 128) == 0 && (n % 16) == 0) {
    if (n <= 1024) {
      const int n_tiles = n / 16;
      const int k_chunks64 = k / 64;
      int sk = 1;
      if (ldy == n && k_chunks64 >= 16) {
        sk = std::min(10, std::max(1, (160 + n_tiles - 1) / n_tiles));
        while (sk > 1 && (k_chunks64 / sk) < 8) --sk;
      }
      if (sk > 1) {
        cudaMemsetAsync(y, 0, static_cast<size_t>(m) * ldy * sizeof(float),
                        stream);
        launch_pdl(bf16_linear_tc_n16_f32_m8_kernel<true>,
                   dim3(n_tiles, sk, 1), dim3(256, 1, 1), 0, stream, true, x,
                   ldx, w, y, ldy, m, n, k, sk, out_scale);
      } else {
        launch_pdl(bf16_linear_tc_n16_f32_m8_kernel<false>,
                   dim3(n_tiles, 1, 1), dim3(256, 1, 1), 0, stream, true, x,
                   ldx, w, y, ldy, m, n, k, 1, out_scale);
      }
      return;
    }
    bf16_linear_tc_n64_m8_kernel<float>
        <<<dim3((n + 63) / 64, 1, 1), 256, 0, stream>>>(
            x, ldx, w, y, ldy, m, n, k, out_scale);
    return;
  }
  // Wave 165 Prefill (M >= 16): Hopper cuBLASLt BF16 -> FP32 WGMMA (replaces
  // scalar warp-dot loop for MoE router [384x5120] x 40L, idx_weights_proj,
  // comp_wkv_bf16: 13.87 ms -> <1 ms with exact FP32 accumulation!).
  if (m >= 16 && (k % 8) == 0) {
    if (run_dense_cublas_matmul(/*kind=*/1, w, x, y, m, n, k, ldx, ldy,
                                out_scale, stream)) {
      return;
    }
  }
  if (m <= 6) {
    dim3 grid((n + 7) / 8, 1, 1);
    bf16_linear_kernel<float, 6><<<grid, 256, 0, stream>>>(
        x, ldx, w, y, ldy, m, n, k, out_scale);
  } else {
    dim3 grid((n + 7) / 8, (m + 7) / 8, 1);
    bf16_linear_kernel<float, 8><<<grid, 256, 0, stream>>>(
        x, ldx, w, y, ldy, m, n, k, out_scale);
  }
}

void launch_dsv41_bf16_linear_bf16(const bf16* x, int ldx, const bf16* w,
                                   bf16* y, int ldy, int m, int n, int k,
                                   cudaStream_t stream) {
  if (m <= 0 || n <= 0) return;
  if (m <= kDecodeMaxM && (k % 128) == 0 && (n % 16) == 0) {
    bf16_linear_tc_n64_m8_kernel<bf16>
        <<<dim3((n + 63) / 64, 1, 1), 256, 0, stream>>>(
            x, ldx, w, y, ldy, m, n, k, 1.0f);
    return;
  }
  if (m >= 16 && (k % 8) == 0) {
    if (run_dense_cublas_matmul(/*kind=*/0, w, x, y, m, n, k, ldx, ldy, 1.0f,
                                stream)) {
      return;
    }
  }
  if (m <= 6) {
    dim3 grid((n + 7) / 8, 1, 1);
    bf16_linear_kernel<bf16, 6><<<grid, 256, 0, stream>>>(
        x, ldx, w, y, ldy, m, n, k, 1.0f);
  } else {
    dim3 grid((n + 7) / 8, (m + 7) / 8, 1);
    bf16_linear_kernel<bf16, 8><<<grid, 256, 0, stream>>>(
        x, ldx, w, y, ldy, m, n, k, 1.0f);
  }
}

template <int kMBlock>
__global__ void __launch_bounds__(256, 2) bf16_f32w_linear_kernel(
    const bf16* __restrict__ x, int ldx, const float* __restrict__ w,
    float* __restrict__ y, int ldy, int m, int n, int k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  const int m0 = blockIdx.y * kMBlock;
  if (row >= n) return;
  const int m_rem = min(kMBlock, m - m0);
  const float* w_row = w + static_cast<size_t>(row) * k;

  float acc[kMBlock];
#pragma unroll
  for (int t = 0; t < kMBlock; ++t) acc[t] = 0.f;

  for (int kk = lane * 8; kk < k; kk += 256) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_row + kk));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_row + kk + 4));
#pragma unroll
    for (int t = 0; t < kMBlock; ++t) {
      if (t < m_rem) {
        const uint4 xv = ldg_cg_u4(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m0 + t) * ldx + kk));
        const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xh[0]);
        const float2 f1 = __bfloat1622float2(xh[1]);
        const float2 f2 = __bfloat1622float2(xh[2]);
        const float2 f3 = __bfloat1622float2(xh[3]);
        acc[t] = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, acc[t]));
        acc[t] = fmaf(w0.z, f1.x, fmaf(w0.w, f1.y, acc[t]));
        acc[t] = fmaf(w1.x, f2.x, fmaf(w1.y, f2.y, acc[t]));
        acc[t] = fmaf(w1.z, f3.x, fmaf(w1.w, f3.y, acc[t]));
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kMBlock; ++t) {
    if (t < m_rem) {
      const float s = warp_sum_f32(acc[t]);
      if (lane == 0) y[static_cast<size_t>(m0 + t) * ldy + row] = s;
    }
  }
}

void launch_dsv41_bf16_f32w_linear_f32(const bf16* x, int ldx, const float* w,
                                       float* y, int ldy, int m, int n, int k,
                                       cudaStream_t stream) {
  if (m <= 0 || n <= 0) return;
  // Wave 165 Prefill (M >= 16): exact IEEE FP32 SGEMM via cuBLASLt (cast BF16
  // X -> FP32 scratch once, then CUBLAS_COMPUTE_32F: 3.83 ms -> ~0.8 ms!).
  if (m >= 16 && (k % 8) == 0) {
    int dev = 0;
    DenseStreamCublasCtx* ctx = nullptr;
    std::mutex* mu = nullptr;
    std::unordered_map<DenseCublasPlanKey, DenseCublasPlan,
                       DenseCublasPlanHash>* plans = nullptr;
    const size_t x_elems = static_cast<size_t>(m) * k;
    if (get_dense_cublas_ctx(dev, ctx, 0, x_elems, stream, mu, plans)) {
      const size_t n_vec = (x_elems + 7) / 8;
      bf16_to_f32_rowmajor_kernel<<<static_cast<unsigned>((n_vec + 255) / 256),
                                    256, 0, stream>>>(x, ldx, ctx->x_f32, m, k);
      if (run_dense_cublas_matmul(/*kind=*/2, w, ctx->x_f32, y, m, n, k, k, ldy,
                                  1.0f, stream)) {
        return;
      }
    }
  }
  if (m <= 6) {
    bf16_f32w_linear_kernel<6><<<dim3((n + 7) / 8, 1, 1), 256, 0, stream>>>(
        x, ldx, w, y, ldy, m, n, k);
  } else {
    bf16_f32w_linear_kernel<8><<<dim3((n + 7) / 8, (m + 7) / 8, 1), 256, 0,
                                 stream>>>(x, ldx, w, y, ldy, m, n, k);
  }
}

}  // namespace umminfer::dsv41::kernels
