// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Dual-Tier TierVQ-MoE CUDA Kernels:
//   Hot Tier (MXFP4, TP-sharded) overlapped with Cold Tier (1.00-bit byte-aligned
//   Hadamard 8D-VQ, EP-sharded EF-SC-LUT, zero weight dequantization, zero
//   multiplies on weights, 100% CUDA Graph capture-safe).

#include "dsv41_tiervq_sm90.cuh"
#include "dsv41_moe_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <cuda_fp16.h>
#include <cmath>

namespace umminfer::dsv41::kernels {
namespace {

constexpr size_t kColdW13QBytes = 2949120;  // 80 * 4608 * 8
constexpr size_t kColdW13SBytes = 184320;   // 20 * 4608 * 2
constexpr size_t kColdW2QBytes  = 1474560;  // 36 * 5120 * 8
constexpr size_t kColdW2SBytes  = 92160;    //  9 * 5120 * 2
constexpr size_t kColdExpBytes  = kColdW13QBytes + kColdW13SBytes + kColdW2QBytes + kColdW2SBytes;
static_assert(kColdExpBytes == 4700160, "Exact 4.700 MB per Cold 1-bit expert");

constexpr int kW13SplitK = 4;  // B13 = 20 -> 5 blocks per split
constexpr int kB13 = 20;       // 5120 / 256
constexpr int kB2  = 9;        // 2304 / 256
constexpr int kN13 = 4608;     // 2 * 2304

// In-register + 1 KB SMEM exact orthonormal FWHT-256 (Sylvester ordering, scale 1/16).
__device__ __forceinline__ float fwht256_block(float v, float* sm_x, int tid) {
  // Stages 1..16 inside each 32-lane warp (zero SMEM!)
  #pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);
    v = ((tid & s) == 0) ? (v + p) : (p - v);
  }
  sm_x[tid] = v;
  __syncthreads();
  // Stages 32, 64, 128 across warps
  #pragma unroll
  for (int s = 32; s <= 128; s <<= 1) {
    float p = sm_x[tid ^ s];
    __syncthreads();
    v = ((tid & s) == 0) ? (v + p) : (p - v);
    sm_x[tid] = v;
    __syncthreads();
  }
  return v * 0.0625f;  // 1 / sqrt(256)
}

// 1. Split routed topk_ids into Hot MXFP4 slot IDs (-1 if Cold) and local EP
//    Cold (token, local_cid, weight) pairs. Single warp, ~0.5 us!
__global__ void tiervq_split_routes_kernel(
    const int* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ orig_to_hot,
    const int32_t* __restrict__ orig_to_cold, int* __restrict__ hot_topk_ids,
    int* __restrict__ cold_tok, int* __restrict__ cold_cid,
    float* __restrict__ cold_wt, int* __restrict__ cold_count, int slots,
    int top_k, int tok_offset) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int n_cold = 0;
    for (int i = 0; i < slots; ++i) {
      const int eid = topk_ids[i];
      const int h = (static_cast<unsigned>(eid) < static_cast<unsigned>(kBackboneExperts))
                        ? orig_to_hot[eid]
                        : -1;
      hot_topk_ids[i] = h;
      if (h < 0 && static_cast<unsigned>(eid) < static_cast<unsigned>(kBackboneExperts)) {
        const int c = orig_to_cold[eid];
        if (c >= 0) {
          cold_tok[n_cold] = tok_offset + (i / top_k);
          cold_cid[n_cold] = c;
          cold_wt[n_cold] = topk_weights[i];
          ++n_cold;
        }
      }
    }
    cold_count[0] = n_cold;
  }
}

// Split ONLY Cold pairs for a chunk [tok_offset .. tok_offset + chunk_m) (prefill).
__global__ void tiervq_collect_cold_chunk_kernel(
    const int* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ orig_to_cold, int* __restrict__ cold_tok,
    int* __restrict__ cold_cid, float* __restrict__ cold_wt,
    int* __restrict__ cold_count, int chunk_m, int top_k, int tok_offset) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int n_cold = 0;
    const int base = tok_offset * top_k;
    const int slots = chunk_m * top_k;
    for (int i = 0; i < slots; ++i) {
      const int eid = topk_ids[base + i];
      if (static_cast<unsigned>(eid) < static_cast<unsigned>(kBackboneExperts)) {
        const int c = orig_to_cold[eid];
        if (c >= 0) {
          cold_tok[n_cold] = i / top_k;  // local token index within chunk (0..chunk_m-1)
          cold_cid[n_cold] = c;
          cold_wt[n_cold] = topk_weights[base + i];
          ++n_cold;
        }
      }
    }
    cold_count[0] = n_cold;
  }
}

// Map ALL prefill topk_ids -> hot_topk_ids in parallel.
__global__ void tiervq_map_hot_ids_kernel(
    const int* __restrict__ topk_ids, const int32_t* __restrict__ orig_to_hot,
    int* __restrict__ hot_topk_ids, int slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < slots) {
    const int eid = topk_ids[i];
    hot_topk_ids[i] = (static_cast<unsigned>(eid) < static_cast<unsigned>(kBackboneExperts))
                          ? orig_to_hot[eid]
                          : -1;
  }
}

// 2. Fused FWHT-256 + LUT13 builder for m <= 8 tokens.
//    grid = (20, m), block = 256.
//    Output: lut13 [m, 640, 256] FP16.
__global__ void tiervq_fwht256_lut13_kernel(
    const bf16* __restrict__ x, const float* __restrict__ codebook,
    const int* __restrict__ cold_count, __half* __restrict__ lut13, int hidden) {
  if (cold_count[0] == 0) return;
  const int blk = blockIdx.x;  // 0..19
  const int t = blockIdx.y;    // 0..m-1
  const int tid = threadIdx.x; // 0..255

  __shared__ float sm_x[256];
  const float xv = __bfloat162float(x[static_cast<size_t>(t) * hidden + blk * 256 + tid]);
  const float xr = fwht256_block(xv, sm_x, tid);
  sm_x[tid] = xr;
  __syncthreads();

  // Thread tid computes codebook entry `tid` (0..255) across all 32 8D groups!
  float cb[8];
  const float* cb_row = codebook + tid * 8;
  #pragma unroll
  for (int d = 0; d < 8; ++d) cb[d] = __ldg(cb_row + d);

  __half* dst_base = lut13 + (static_cast<size_t>(t) * (kB13 * 32) + blk * 32) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 32; ++g) {
    const float* xg = sm_x + g * 8;
    float dot = xg[0] * cb[0] + xg[1] * cb[1] + xg[2] * cb[2] + xg[3] * cb[3] +
                xg[4] * cb[4] + xg[5] * cb[5] + xg[6] * cb[6] + xg[7] * cb[7];
    dst_base[g * 256] = __float2half(dot);
  }
}

// 3. Zero-multiply byte-aligned 1.00-bit Cold W13 Split-K kernel.
//    grid = (ceil(4608/256)=18, SK=4, max_pairs), block = 256.
__global__ void tiervq_cold_w13_kernel(
    const __half* __restrict__ lut13, const uint8_t* __restrict__ cold_blobs,
    const int* __restrict__ cold_tok, const int* __restrict__ cold_cid,
    const int* __restrict__ cold_count, float* __restrict__ w13_part) {
  const int p = blockIdx.z;
  if (p >= cold_count[0]) return;

  const int tid = threadIdx.x;
  const int n = blockIdx.x * 256 + tid;
  const int sk = blockIdx.y;
  constexpr int b_per_sk = kB13 / kW13SplitK;  // 5
  const int b_start = sk * b_per_sk;
  const int b_end = b_start + b_per_sk;

  const int t = cold_tok[p];
  const int cid = cold_cid[p];
  const uint8_t* blob = cold_blobs + static_cast<size_t>(cid) * kColdExpBytes;
  const uint2* w13_q = reinterpret_cast<const uint2*>(blob);
  const uint16_t* w13_s = reinterpret_cast<const uint16_t*>(blob + kColdW13QBytes);
  const __half* lut_t = lut13 + static_cast<size_t>(t) * (kB13 * 32) * 256;

  __shared__ __half s_lut[32][256];  // 16 KB SMEM
  float acc = 0.0f;

  for (int blk = b_start; blk < b_end; ++blk) {
    const uint4* src = reinterpret_cast<const uint4*>(lut_t + static_cast<size_t>(blk * 32) * 256);
    uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    __syncthreads();

    if (n < kN13) {
      const uint2* qb = w13_q + static_cast<size_t>(blk * 4) * kN13 + n;
      float bacc = 0.0f;
      #pragma unroll
      for (int q8 = 0; q8 < 4; ++q8) {
        uint2 w = __ldg(qb + static_cast<size_t>(q8) * kN13);
        const int gl = q8 * 8;
        uint32_t lo = w.x, hi = w.y;
        bacc += __half2float(s_lut[gl + 0][lo & 0xFFu])
              + __half2float(s_lut[gl + 1][(lo >> 8) & 0xFFu])
              + __half2float(s_lut[gl + 2][(lo >> 16) & 0xFFu])
              + __half2float(s_lut[gl + 3][lo >> 24])
              + __half2float(s_lut[gl + 4][hi & 0xFFu])
              + __half2float(s_lut[gl + 5][(hi >> 8) & 0xFFu])
              + __half2float(s_lut[gl + 6][(hi >> 16) & 0xFFu])
              + __half2float(s_lut[gl + 7][hi >> 24]);
      }
      uint16_t sb = __ldg(w13_s + static_cast<size_t>(blk) * kN13 + n);
      float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
      acc += bacc * sc;
    }
    __syncthreads();
  }

  if (n < kN13) {
    w13_part[(static_cast<size_t>(p) * kW13SplitK + sk) * kN13 + n] = acc;
  }
}

// 4. Fused W13 Split-K Reduce + Clamped SwiGLU + FWHT-256 + LUT2 builder!
//    grid = (9, max_pairs), block = 256.
//    Output: lut2 [max_pairs, 288, 256] FP16.
__global__ void tiervq_swiglu_fwht256_lut2_kernel(
    const float* __restrict__ w13_part, const float* __restrict__ codebook,
    const int* __restrict__ cold_count, __half* __restrict__ lut2,
    float swiglu_limit) {
  const int p = blockIdx.y;
  if (p >= cold_count[0]) return;

  const int blk = blockIdx.x;  // 0..8
  const int tid = threadIdx.x; // 0..255
  const int row = blk * 256 + tid;  // 0..2303

  const float* base = w13_part + static_cast<size_t>(p) * kW13SplitK * kN13;
  float gate = 0.0f, up = 0.0f;
  #pragma unroll
  for (int sk = 0; sk < kW13SplitK; ++sk) {
    gate += base[sk * kN13 + row];
    up   += base[sk * kN13 + kMoeInter + row];
  }
  // Exact DeepSeek-V4.1 clamped SwiGLU (gate clamped max, up clamped [-lim, +lim])
  gate = fminf(gate, swiglu_limit);
  up   = fmaxf(fminf(up, swiglu_limit), -swiglu_limit);
  const float h = (gate / (1.0f + expf(-gate))) * up;

  __shared__ float sm_h[256];
  const float hr = fwht256_block(h, sm_h, tid);
  sm_h[tid] = hr;
  __syncthreads();

  float cb[8];
  const float* cb_row = codebook + tid * 8;
  #pragma unroll
  for (int d = 0; d < 8; ++d) cb[d] = __ldg(cb_row + d);

  __half* dst_base = lut2 + (static_cast<size_t>(p) * (kB2 * 32) + blk * 32) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 32; ++g) {
    const float* hg = sm_h + g * 8;
    float dot = hg[0] * cb[0] + hg[1] * cb[1] + hg[2] * cb[2] + hg[3] * cb[3] +
                hg[4] * cb[4] + hg[5] * cb[5] + hg[6] * cb[6] + hg[7] * cb[7];
    dst_base[g * 256] = __float2half(dot);
  }
}

// 5. Zero-multiply byte-aligned 1.00-bit Cold W2 kernel (single pass, B2=9).
//    grid = (20, max_pairs), block = 256.
//    Multiplies by routing weight `cold_wt[p]` and writes `w2_out[p, n]` FP32.
__global__ void tiervq_cold_w2_kernel(
    const __half* __restrict__ lut2, const uint8_t* __restrict__ cold_blobs,
    const int* __restrict__ cold_cid, const float* __restrict__ cold_wt,
    const int* __restrict__ cold_count, float* __restrict__ w2_out) {
  const int p = blockIdx.y;
  if (p >= cold_count[0]) return;

  const int tid = threadIdx.x;
  const int n = blockIdx.x * 256 + tid;
  const int cid = cold_cid[p];
  const uint8_t* blob = cold_blobs + static_cast<size_t>(cid) * kColdExpBytes;
  const uint2* w2_q = reinterpret_cast<const uint2*>(blob + kColdW13QBytes + kColdW13SBytes);
  const uint16_t* w2_s = reinterpret_cast<const uint16_t*>(blob + kColdW13QBytes + kColdW13SBytes + kColdW2QBytes);
  const __half* lut_p = lut2 + static_cast<size_t>(p) * (kB2 * 32) * 256;

  __shared__ __half s_lut[32][256];  // 16 KB SMEM
  float acc = 0.0f;

  for (int blk = 0; blk < kB2; ++blk) {
    const uint4* src = reinterpret_cast<const uint4*>(lut_p + static_cast<size_t>(blk * 32) * 256);
    uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    __syncthreads();

    if (n < kHidden) {
      const uint2* qb = w2_q + static_cast<size_t>(blk * 4) * kHidden + n;
      float bacc = 0.0f;
      #pragma unroll
      for (int q8 = 0; q8 < 4; ++q8) {
        uint2 w = __ldg(qb + static_cast<size_t>(q8) * kHidden);
        const int gl = q8 * 8;
        uint32_t lo = w.x, hi = w.y;
        bacc += __half2float(s_lut[gl + 0][lo & 0xFFu])
              + __half2float(s_lut[gl + 1][(lo >> 8) & 0xFFu])
              + __half2float(s_lut[gl + 2][(lo >> 16) & 0xFFu])
              + __half2float(s_lut[gl + 3][lo >> 24])
              + __half2float(s_lut[gl + 4][hi & 0xFFu])
              + __half2float(s_lut[gl + 5][(hi >> 8) & 0xFFu])
              + __half2float(s_lut[gl + 6][(hi >> 16) & 0xFFu])
              + __half2float(s_lut[gl + 7][hi >> 24]);
      }
      uint16_t sb = __ldg(w2_s + static_cast<size_t>(blk) * kHidden + n);
      float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
      acc += bacc * sc;
    }
    __syncthreads();
  }

  if (n < kHidden) {
    w2_out[static_cast<size_t>(p) * kHidden + n] = acc * cold_wt[p];
  }
}

// 6. Final Fused Epilogue: out[t, n] = hot_out[t, n] + shared_out[t, n] + sum_{p: tok[p]==t} w2_out[p, n]
//    Vectorized 16-byte uint4 stores + optional Lamport P2P publish (exact match to dsv41_moe_sm90.cu!).
//    grid = (20, m), block = 32 (each thread handles 8 consecutive columns = 1 uint4!).
template <bool kPublish>
__global__ void tiervq_combine_publish_kernel(
    const bf16* __restrict__ hot_out, const bf16* __restrict__ shared_out,
    const float* __restrict__ w2_out, const int* __restrict__ cold_tok,
    const int* __restrict__ cold_count, bf16* __restrict__ out,
    LamportRankMailbox mbox) {
  const int t = blockIdx.y;
  const int v8 = threadIdx.x;  // 0..31 -> 32 * 8 = 256 cols per block
  const int col = blockIdx.x * 256 + v8 * 8;

  const uint4 hraw = *reinterpret_cast<const uint4*>(
      hot_out + static_cast<size_t>(t) * kHidden + col);
  const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hraw);
  float sum[8];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(hh[i]);
    sum[2 * i] = f.x;
    sum[2 * i + 1] = f.y;
  }

  if (shared_out != nullptr) {
    const uint4 sraw = *reinterpret_cast<const uint4*>(
        shared_out + static_cast<size_t>(t) * kHidden + col);
    const __nv_bfloat162* sh = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(sh[i]);
      sum[2 * i] += f.x;
      sum[2 * i + 1] += f.y;
    }
  }

  const int n_cold = cold_count[0];
  for (int p = 0; p < n_cold; ++p) {
    if (cold_tok[p] == t) {
      const float* wp = w2_out + static_cast<size_t>(p) * kHidden + col;
      const float4 f0 = *reinterpret_cast<const float4*>(wp);
      const float4 f1 = *reinterpret_cast<const float4*>(wp + 4);
      sum[0] += f0.x; sum[1] += f0.y; sum[2] += f0.z; sum[3] += f0.w;
      sum[4] += f1.x; sum[5] += f1.y; sum[6] += f1.z; sum[7] += f1.w;
    }
  }

  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    ow[i] = pack_bf16x2(sum[2 * i], sum[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kHidden + col) = ov;

  if constexpr (kPublish) {
    const uint32_t stage = ld_volatile_u32(mbox.stage_state + 0);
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
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
      mbox.stage_state[1] = stage;
    }
  }
}

// Prefill chunk Cold adder: out[tok_offset + t, col] += sum_{p: tok[p]==t} w2_out[p, col]
__global__ void tiervq_add_cold_chunk_kernel(
    const float* __restrict__ w2_out, const int* __restrict__ cold_tok,
    const int* __restrict__ cold_count, bf16* __restrict__ out, int tok_offset) {
  const int n_cold = cold_count[0];
  if (n_cold == 0) return;
  const int t = blockIdx.y;
  const int v8 = threadIdx.x;
  const int col = blockIdx.x * 256 + v8 * 8;

  bf16* dst_ptr = out + static_cast<size_t>(tok_offset + t) * kHidden + col;
  const uint4 oraw = *reinterpret_cast<const uint4*>(dst_ptr);
  const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&oraw);
  float sum[8];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(oh[i]);
    sum[2 * i] = f.x;
    sum[2 * i + 1] = f.y;
  }

  bool any = false;
  for (int p = 0; p < n_cold; ++p) {
    if (cold_tok[p] == t) {
      any = true;
      const float* wp = w2_out + static_cast<size_t>(p) * kHidden + col;
      const float4 f0 = *reinterpret_cast<const float4*>(wp);
      const float4 f1 = *reinterpret_cast<const float4*>(wp + 4);
      sum[0] += f0.x; sum[1] += f0.y; sum[2] += f0.z; sum[3] += f0.w;
      sum[4] += f1.x; sum[5] += f1.y; sum[6] += f1.z; sum[7] += f1.w;
    }
  }
  if (!any) return;

  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    ow[i] = pack_bf16x2(sum[2 * i], sum[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(dst_ptr) = ov;
}

}  // namespace

void launch_dsv41_tiervq_moe_routed(
    const bf16* x, Mxfp4MoeTcWeight hot_w, TierVqColdLayerWeight cold_w,
    const bf16* shared_out, bf16* out, int m, int top_k, float swiglu_limit,
    MoeWorkspace moe_ws, TierVqWorkspace tvq_ws, cudaStream_t stream,
    cudaStream_t cold_stream, cudaEvent_t start_ev, cudaEvent_t done_ev,
    const LamportRankMailbox* publish_mbox, bool enable_pdl) {
  if (m <= 0) return;

  __half* lut13 = static_cast<__half*>(tvq_ws.lut13);
  __half* lut2  = static_cast<__half*>(tvq_ws.lut2);

  if (m <= kDecodeMaxM) {
    const int slots = m * top_k;
    // 1. Split routes on main stream + zero hot_out (handles 0-hot-expert edge case!)
    tiervq_split_routes_kernel<<<1, 32, 0, stream>>>(
        moe_ws.topk_ids, moe_ws.topk_weights, cold_w.orig_to_hot,
        cold_w.orig_to_cold, tvq_ws.hot_topk_ids, tvq_ws.cold_pair_tok,
        tvq_ws.cold_pair_cid, tvq_ws.cold_pair_wt, tvq_ws.cold_pair_count,
        slots, top_k, /*tok_offset=*/0);
    cudaMemsetAsync(tvq_ws.hot_out, 0, static_cast<size_t>(m) * kHidden * sizeof(bf16), stream);

    // Fork Cold 1-bit EF-SC-LUT onto cold_stream in parallel with Hot MXFP4!
    cudaEventRecord(start_ev, stream);
    cudaStreamWaitEvent(cold_stream, start_ev, 0);

    // 2a. Hot MXFP4 on main stream (uses native SM90 TensorCore path)
    MoeWorkspace hot_ws = moe_ws;
    hot_ws.topk_ids = tvq_ws.hot_topk_ids;
    launch_dsv41_moe_routed(x, hot_w, /*shared_out=*/nullptr, tvq_ws.hot_out,
                            m, top_k, swiglu_limit, hot_ws, stream,
                            /*publish_mbox=*/nullptr, enable_pdl);

    // 2b. Cold 1.00-bit EF-SC-LUT on cold_stream (zero weight dequant!)
    tiervq_fwht256_lut13_kernel<<<dim3(kB13, m, 1), 256, 0, cold_stream>>>(
        x, cold_w.codebook, tvq_ws.cold_pair_count, lut13, kHidden);
    tiervq_cold_w13_kernel<<<dim3((kN13 + 255) / 256, kW13SplitK, slots), 256, 0, cold_stream>>>(
        lut13, cold_w.cold_blobs, tvq_ws.cold_pair_tok, tvq_ws.cold_pair_cid,
        tvq_ws.cold_pair_count, tvq_ws.w13_part);
    tiervq_swiglu_fwht256_lut2_kernel<<<dim3(kB2, slots, 1), 256, 0, cold_stream>>>(
        tvq_ws.w13_part, cold_w.codebook, tvq_ws.cold_pair_count, lut2, swiglu_limit);
    tiervq_cold_w2_kernel<<<dim3(kHidden / 256, slots, 1), 256, 0, cold_stream>>>(
        lut2, cold_w.cold_blobs, tvq_ws.cold_pair_cid, tvq_ws.cold_pair_wt,
        tvq_ws.cold_pair_count, tvq_ws.w2_out);

    // 3. Join Cold + Hot + Shared -> out (+ optional Lamport P2P publish)
    cudaEventRecord(done_ev, cold_stream);
    cudaStreamWaitEvent(stream, done_ev, 0);

    LamportRankMailbox mbox_val{};
    const bool pub = (publish_mbox != nullptr && publish_mbox->stage_state != nullptr);
    if (pub) mbox_val = *publish_mbox;
    if (pub) {
      tiervq_combine_publish_kernel<true><<<dim3(kHidden / 256, m, 1), 32, 0, stream>>>(
          tvq_ws.hot_out, shared_out, tvq_ws.w2_out, tvq_ws.cold_pair_tok,
          tvq_ws.cold_pair_count, out, mbox_val);
    } else {
      tiervq_combine_publish_kernel<false><<<dim3(kHidden / 256, m, 1), 32, 0, stream>>>(
          tvq_ws.hot_out, shared_out, tvq_ws.w2_out, tvq_ws.cold_pair_tok,
          tvq_ws.cold_pair_count, out, mbox_val);
    }
    return;
  }

  // Prefill (M > 8): Hot MXFP4 grouped prefill + exact chunked-8 Cold EF-SC-LUT.
  const int total_slots = m * top_k;
  tiervq_map_hot_ids_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
      moe_ws.topk_ids, cold_w.orig_to_hot, tvq_ws.hot_topk_ids, total_slots);

  MoeWorkspace hot_ws = moe_ws;
  hot_ws.topk_ids = tvq_ws.hot_topk_ids;
  launch_dsv41_moe_routed(x, hot_w, shared_out, out, m, top_k, swiglu_limit,
                          hot_ws, stream, /*publish_mbox=*/nullptr, enable_pdl);

  // Add exact local EP Cold 1-bit contributions in chunks of 8 tokens (bit-exact with decode!).
  for (int t0 = 0; t0 < m; t0 += kDecodeMaxM) {
    const int cm = std::min(kDecodeMaxM, m - t0);
    const int cslots = cm * top_k;
    tiervq_collect_cold_chunk_kernel<<<1, 32, 0, stream>>>(
        moe_ws.topk_ids, moe_ws.topk_weights, cold_w.orig_to_cold,
        tvq_ws.cold_pair_tok, tvq_ws.cold_pair_cid, tvq_ws.cold_pair_wt,
        tvq_ws.cold_pair_count, cm, top_k, t0);
    tiervq_fwht256_lut13_kernel<<<dim3(kB13, cm, 1), 256, 0, stream>>>(
        x + static_cast<size_t>(t0) * kHidden, cold_w.codebook,
        tvq_ws.cold_pair_count, lut13, kHidden);
    tiervq_cold_w13_kernel<<<dim3((kN13 + 255) / 256, kW13SplitK, cslots), 256, 0, stream>>>(
        lut13, cold_w.cold_blobs, tvq_ws.cold_pair_tok, tvq_ws.cold_pair_cid,
        tvq_ws.cold_pair_count, tvq_ws.w13_part);
    tiervq_swiglu_fwht256_lut2_kernel<<<dim3(kB2, cslots, 1), 256, 0, stream>>>(
        tvq_ws.w13_part, cold_w.codebook, tvq_ws.cold_pair_count, lut2, swiglu_limit);
    tiervq_cold_w2_kernel<<<dim3(kHidden / 256, cslots, 1), 256, 0, stream>>>(
        lut2, cold_w.cold_blobs, tvq_ws.cold_pair_cid, tvq_ws.cold_pair_wt,
        tvq_ws.cold_pair_count, tvq_ws.w2_out);
    tiervq_add_cold_chunk_kernel<<<dim3(kHidden / 256, cm, 1), 32, 0, stream>>>(
        tvq_ws.w2_out, tvq_ws.cold_pair_tok, tvq_ws.cold_pair_count, out, t0);
  }
}

}  // namespace umminfer::dsv41::kernels
