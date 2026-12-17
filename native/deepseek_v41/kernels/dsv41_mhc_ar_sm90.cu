// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 4-Stream Hyper-Connections (mHC), Engram Gate,
// RMSNorm, and Fused TP4 NVSwitch Lamport All-Reduce + mHC + RMSNorm kernels.
#include "dsv41_mhc_ar_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace umminfer::dsv41::kernels {

namespace {

// ---- 4-Stream mHC Coefficient Projection (Split-K) + 20-iter Sinkhorn -------
//
// x_flat: [M, 20480] BF16, hc_fn: [24, 20480] FP32.
// Split K=20480 across 32 CTAs (640 elems/CTA). Each CTA stages 640 FP32
// elements of x into SMEM (2.5 KB), computes partial sqr_sum, and 8 warps
// compute 3 output rows each (8 * 3 = 24 rows) with float4 streaming loads.

constexpr int kHcDim = kHcMult * kHidden;  // 20480
constexpr int kHcSplits = 32;
constexpr int kHcSplitCols = kHcDim / kHcSplits;  // 640

__global__ void __launch_bounds__(256, 3) hc_mixes_splitk_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ hc_fn,
    float* __restrict__ mix_part, float* __restrict__ sqr_part, int m) {
  const int split = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= m) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col0 = split * kHcSplitCols;

  __shared__ float sm_x[kHcSplitCols];
  __shared__ float sm_wsqr[8];

  const bf16* x_src = residual + static_cast<size_t>(t) * kHcDim + col0;
  float local_sqr = 0.0f;
  for (int i = tid; i < kHcSplitCols; i += 256) {
    const float v = __bfloat162float(x_src[i]);
    sm_x[i] = v;
    local_sqr = fmaf(v, v, local_sqr);
  }
  local_sqr = warp_sum_f32(local_sqr);
  if (lane == 0) sm_wsqr[warp] = local_sqr;
  __syncthreads();

  if (warp == 0) {
    float s = (lane < 8) ? sm_wsqr[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0) sqr_part[static_cast<size_t>(split) * m + t] = s;
  }

  // 8 warps x 3 rows = 24 rows of hc_fn [24, 20480]
  const int row_base = warp * 3;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
  const float4* fn0 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 0) * kHcDim + col0);
  const float4* fn1 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 1) * kHcDim + col0);
  const float4* fn2 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 2) * kHcDim + col0);
  const float4* xs4 = reinterpret_cast<const float4*>(sm_x);

  constexpr int kVec4 = kHcSplitCols / 4;  // 160
  for (int i = lane; i < kVec4; i += 32) {
    const float4 xv = xs4[i];
    const float4 w0 = __ldg(fn0 + i);
    const float4 w1 = __ldg(fn1 + i);
    const float4 w2 = __ldg(fn2 + i);
    acc0 = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w0.z, xv.z, fmaf(w0.w, xv.w, acc0))));
    acc1 = fmaf(w1.x, xv.x, fmaf(w1.y, xv.y, fmaf(w1.z, xv.z, fmaf(w1.w, xv.w, acc1))));
    acc2 = fmaf(w2.x, xv.x, fmaf(w2.y, xv.y, fmaf(w2.z, xv.z, fmaf(w2.w, xv.w, acc2))));
  }
  acc0 = warp_sum_f32(acc0);
  acc1 = warp_sum_f32(acc1);
  acc2 = warp_sum_f32(acc2);
  if (lane == 0) {
    float* mp = mix_part + (static_cast<size_t>(split) * m + t) * kHcMixDim;
    mp[row_base + 0] = acc0;
    mp[row_base + 1] = acc1;
    mp[row_base + 2] = acc2;
  }
}

// Token-tiled variant for M > 8: one CTA handles kHcTileTok tokens of one K
// split, so each 24-row hc_fn weight slice is loaded once and reused across
// kHcTileTok tokens instead of once per token.
constexpr int kHcTileTok = 4;

__global__ void __launch_bounds__(256, 2) hc_mixes_tile_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ hc_fn,
    float* __restrict__ mix_part, float* __restrict__ sqr_part, int m) {
  const int split = blockIdx.x;
  const int tile = blockIdx.y;
  const int t_base = tile * kHcTileTok;
  const int n_tok = min(kHcTileTok, m - t_base);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col0 = split * kHcSplitCols;

  __shared__ float sm_x[kHcTileTok][kHcSplitCols];
  __shared__ float sm_wsqr[kHcTileTok][8];

  for (int tt = 0; tt < kHcTileTok; ++tt) {
    const int t = t_base + tt;
    float local_sqr = 0.0f;
    if (tt < n_tok) {
      const bf16* x_src =
          residual + static_cast<size_t>(t) * kHcDim + col0;
      for (int i = tid; i < kHcSplitCols; i += 256) {
        const float v = __bfloat162float(x_src[i]);
        sm_x[tt][i] = v;
        local_sqr = fmaf(v, v, local_sqr);
      }
    } else {
      for (int i = tid; i < kHcSplitCols; i += 256) sm_x[tt][i] = 0.0f;
    }
    local_sqr = warp_sum_f32(local_sqr);
    if (lane == 0) sm_wsqr[tt][warp] = local_sqr;
  }
  __syncthreads();

  if (warp == 0) {
    for (int tt = 0; tt < n_tok; ++tt) {
      float s = (lane < 8) ? sm_wsqr[tt][lane] : 0.0f;
      s = warp_sum_f32(s);
      if (lane == 0)
        sqr_part[static_cast<size_t>(split) * m + t_base + tt] = s;
    }
  }

  const int row_base = warp * 3;
  const float4* fn0 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 0) * kHcDim + col0);
  const float4* fn1 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 1) * kHcDim + col0);
  const float4* fn2 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<size_t>(row_base + 2) * kHcDim + col0);

  constexpr int kVec4 = kHcSplitCols / 4;  // 160
  float acc[kHcTileTok][3];
#pragma unroll
  for (int tt = 0; tt < kHcTileTok; ++tt)
#pragma unroll
    for (int r = 0; r < 3; ++r) acc[tt][r] = 0.0f;

  for (int i = lane; i < kVec4; i += 32) {
    const float4 w0 = __ldg(fn0 + i);
    const float4 w1 = __ldg(fn1 + i);
    const float4 w2 = __ldg(fn2 + i);
#pragma unroll
    for (int tt = 0; tt < kHcTileTok; ++tt) {
      const float4 xv = reinterpret_cast<const float4*>(sm_x[tt])[i];
      acc[tt][0] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w0.z, xv.z, fmaf(w0.w, xv.w, acc[tt][0]))));
      acc[tt][1] = fmaf(w1.x, xv.x, fmaf(w1.y, xv.y, fmaf(w1.z, xv.z, fmaf(w1.w, xv.w, acc[tt][1]))));
      acc[tt][2] = fmaf(w2.x, xv.x, fmaf(w2.y, xv.y, fmaf(w2.z, xv.z, fmaf(w2.w, xv.w, acc[tt][2]))));
    }
  }

#pragma unroll
  for (int tt = 0; tt < kHcTileTok; ++tt) {
    if (tt >= n_tok) continue;
    float a0 = warp_sum_f32(acc[tt][0]);
    float a1 = warp_sum_f32(acc[tt][1]);
    float a2 = warp_sum_f32(acc[tt][2]);
    if (lane == 0) {
      float* mp = mix_part +
          (static_cast<size_t>(split) * m + t_base + tt) * kHcMixDim;
      mp[row_base + 0] = a0;
      mp[row_base + 1] = a1;
      mp[row_base + 2] = a2;
    }
  }
}

__global__ void hc_sinkhorn_reduce_kernel(
    const float* __restrict__ mix_part, const float* __restrict__ sqr_part,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ pre_out, float* __restrict__ post_out,
    float* __restrict__ comb_out, int m, float norm_eps, float hc_eps,
    int sinkhorn_iters) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 (1 warp per token)
  if (t >= m || lane >= 32) return;

  // Reduce sqr_part across kHcSplits=32 splits (1 split per lane!)
  float sqr = sqr_part[static_cast<size_t>(lane) * m + t];
  sqr = warp_sum_f32(sqr);
  const float rs = rsqrtf(sqr * (1.0f / static_cast<float>(kHcDim)) + norm_eps);

  // Reduce mix_part[0..23] across 32 splits (lanes 0..23 own one mix entry)
  float mix_v = 0.0f;
  if (lane < kHcMixDim) {
    float sum = 0.0f;
    for (int s = 0; s < kHcSplits; ++s) {
      sum += mix_part[(static_cast<size_t>(s) * m + t) * kHcMixDim + lane];
    }
    mix_v = sum * rs;
  }

  const float s0 = __ldg(hc_scale + 0);
  const float s1 = __ldg(hc_scale + 1);
  const float s2 = __ldg(hc_scale + 2);

  __shared__ float sm_comb[16];
  if (lane < 4) {
    const float z = mix_v * s0 + __ldg(hc_base + lane);
    pre_out[t * 4 + lane] = 1.0f / (1.0f + expf(-z)) + hc_eps;
  } else if (lane < 8) {
    const int j = lane - 4;
    const float z = mix_v * s1 + __ldg(hc_base + lane);
    post_out[t * 4 + j] = 2.0f / (1.0f + expf(-z));
  } else if (lane < 24) {
    const int idx = lane - 8;
    sm_comb[idx] = mix_v * s2 + __ldg(hc_base + lane);
  }
  __syncwarp();

  // Exact 20-iter Sinkhorn on 4x4 matrix in lanes 0..15 (r = lane>>2, k = lane&3).
  if (lane < 16) {
    const unsigned mask16 = 0x0000FFFFu;
    float v = sm_comb[lane];

    // Iter 0: row-wise softmax + hc_eps
    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 2));
    v = expf(v - rmax);
    float rsum = v;
    rsum += __shfl_xor_sync(mask16, rsum, 1);
    rsum += __shfl_xor_sync(mask16, rsum, 2);
    v = v / rsum + hc_eps;

    // Iter 0: col-wise normalize (r varies by 4 and 8 in lane index)
    float csum = v;
    csum += __shfl_xor_sync(mask16, csum, 4);
    csum += __shfl_xor_sync(mask16, csum, 8);
    v = v / (csum + hc_eps);

    // Remaining sinkhorn_iters - 1 = 19 iterations: row norm then col norm
    for (int it = 1; it < sinkhorn_iters; ++it) {
      float rs_it = v;
      rs_it += __shfl_xor_sync(mask16, rs_it, 1);
      rs_it += __shfl_xor_sync(mask16, rs_it, 2);
      v = v / (rs_it + hc_eps);

      float cs_it = v;
      cs_it += __shfl_xor_sync(mask16, cs_it, 4);
      cs_it += __shfl_xor_sync(mask16, cs_it, 8);
      v = v / (cs_it + hc_eps);
    }
    comb_out[t * 16 + lane] = v;
  }
}

// ---- Standalone hc_pre + RMSNorm & hc_post & RMSNorm ------------------------

// 320 threads = 10 warps; each thread handles 2 x uint4 = 16 BF16 elements
// -> 320 * 16 = 5120 exact!
constexpr int kHidThreads = 320;
constexpr int kHidWarps = kHidThreads / 32;  // 10

__global__ void hc_pre_rmsnorm_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ pre_mix,
    const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ norm_out,
    bf16* __restrict__ collapsed_out, int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= m) return;

  float p[kHcMult];
#pragma unroll
  for (int s = 0; s < kHcMult; ++s) p[s] = ldg_cg_f32(pre_mix + t * kHcMult + s);

  float acc[16] = {};
  const size_t t_off = static_cast<size_t>(t) * kHcMult * kHidden;
#pragma unroll
  for (int s = 0; s < kHcMult; ++s) {
    const uint4* rptr =
        reinterpret_cast<const uint4*>(residual + t_off + s * kHidden);
    const uint4 v0 = ldg_cg_u4(rptr + tid);
    const uint4 v1 = ldg_cg_u4(rptr + tid + kHidThreads);
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f0 = __bfloat1622float2(h0[j]);
      float2 f1 = __bfloat1622float2(h1[j]);
      acc[2 * j] = fmaf(p[s], f0.x, acc[2 * j]);
      acc[2 * j + 1] = fmaf(p[s], f0.y, acc[2 * j + 1]);
      acc[8 + 2 * j] = fmaf(p[s], f1.x, acc[8 + 2 * j]);
      acc[8 + 2 * j + 1] = fmaf(p[s], f1.y, acc[8 + 2 * j + 1]);
    }
  }

  // Round collapsed result to BF16 (matching model.py hc_pre -> RMSNorm)
  uint4 c0, c1;
  uint32_t* cw0 = reinterpret_cast<uint32_t*>(&c0);
  uint32_t* cw1 = reinterpret_cast<uint32_t*>(&c1);
  float sqr = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    cw0[j] = pack_bf16x2(acc[2 * j], acc[2 * j + 1]);
    cw1[j] = pack_bf16x2(acc[8 + 2 * j], acc[8 + 2 * j + 1]);
    const float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw0[j]));
    const float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw1[j]));
    acc[2 * j] = f0.x;
    acc[2 * j + 1] = f0.y;
    acc[8 + 2 * j] = f1.x;
    acc[8 + 2 * j + 1] = f1.y;
    sqr = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sqr));
    sqr = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sqr));
  }

  if (collapsed_out != nullptr) {
    uint4* dst =
        reinterpret_cast<uint4*>(collapsed_out + static_cast<size_t>(t) * kHidden);
    dst[tid] = c0;
    dst[tid + kHidThreads] = c1;
  }
  if (norm_w == nullptr) {
    if (norm_out != nullptr && norm_out != collapsed_out) {
      uint4* dst =
          reinterpret_cast<uint4*>(norm_out + static_cast<size_t>(t) * kHidden);
      dst[tid] = c0;
      dst[tid + kHidThreads] = c1;
    }
    return;
  }

  __shared__ float sm_w[kHidWarps];
  sqr = warp_sum_f32(sqr);
  if (lane == 0) sm_w[warp] = sqr;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < kHidWarps) ? sm_w[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0) sm_w[0] = rsqrtf(s * (1.0f / static_cast<float>(kHidden)) + eps);
  }
  __syncthreads();
  const float inv_rms = sm_w[0];

  const uint4* gptr = reinterpret_cast<const uint4*>(norm_w);
  const uint4 g0 = __ldg(gptr + tid);
  const uint4 g1 = __ldg(gptr + tid + kHidThreads);
  const __nv_bfloat162* gh0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
  const __nv_bfloat162* gh1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
  uint4 o0, o1;
  uint32_t* ow0 = reinterpret_cast<uint32_t*>(&o0);
  uint32_t* ow1 = reinterpret_cast<uint32_t*>(&o1);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf0 = __bfloat1622float2(gh0[j]);
    const float2 gf1 = __bfloat1622float2(gh1[j]);
    ow0[j] = pack_bf16x2(acc[2 * j] * inv_rms * gf0.x,
                         acc[2 * j + 1] * inv_rms * gf0.y);
    ow1[j] = pack_bf16x2(acc[8 + 2 * j] * inv_rms * gf1.x,
                         acc[8 + 2 * j + 1] * inv_rms * gf1.y);
  }
  uint4* dst =
      reinterpret_cast<uint4*>(norm_out + static_cast<size_t>(t) * kHidden);
  dst[tid] = o0;
  dst[tid + kHidThreads] = o1;
}

__global__ void hc_post_kernel(const bf16* __restrict__ x,
                               const bf16* __restrict__ residual,
                               const float* __restrict__ post,
                               const float* __restrict__ comb,
                               bf16* __restrict__ residual_out, int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  if (t >= m) return;

  float pm[kHcMult];
  float cm[kHcMult][kHcMult];
#pragma unroll
  for (int dst = 0; dst < kHcMult; ++dst) {
    pm[dst] = ldg_cg_f32(post + t * kHcMult + dst);
#pragma unroll
    for (int src = 0; src < kHcMult; ++src) {
      cm[src][dst] = ldg_cg_f32(comb + (t * kHcMult + src) * kHcMult + dst);
    }
  }

  const uint4* xp =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * kHidden);
  const size_t r_base = static_cast<size_t>(t) * kHcMult * kHidden;

  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * kHidThreads;
    const uint4 xv = ldg_cg_u4(xp + frag);
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float xf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xh[j]);
      xf[2 * j] = f.x;
      xf[2 * j + 1] = f.y;
    }

    float rf[kHcMult][8];
#pragma unroll
    for (int src = 0; src < kHcMult; ++src) {
      const uint4 rv = ldg_cg_u4(
          reinterpret_cast<const uint4*>(residual + r_base + src * kHidden) +
          frag);
      const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(rh[j]);
        rf[src][2 * j] = f.x;
        rf[src][2 * j + 1] = f.y;
      }
    }

#pragma unroll
    for (int dst = 0; dst < kHcMult; ++dst) {
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v0 = xf[2 * j] * pm[dst];
        float v1 = xf[2 * j + 1] * pm[dst];
#pragma unroll
        for (int src = 0; src < kHcMult; ++src) {
          v0 = fmaf(rf[src][2 * j], cm[src][dst], v0);
          v1 = fmaf(rf[src][2 * j + 1], cm[src][dst], v1);
        }
        ow[j] = pack_bf16x2(v0, v1);
      }
      reinterpret_cast<uint4*>(residual_out + r_base + dst * kHidden)[frag] = ov;
    }
  }
}

__global__ void rmsnorm_generic_kernel(const bf16* __restrict__ x,
                                       const bf16* __restrict__ w, float eps,
                                       bf16* __restrict__ y, int m, int dim) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= m) return;

  const uint4* x4 =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * dim);
  const int n_vec = dim >> 3;
  float sqr = 0.0f;
  for (int i = tid; i < n_vec; i += blockDim.x) {
    const uint4 v = ldg_cg_u4(x4 + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      sqr = fmaf(f.x, f.x, fmaf(f.y, f.y, sqr));
    }
  }
  __shared__ float sm_w[16];
  sqr = warp_sum_f32(sqr);
  if (lane == 0) sm_w[warp] = sqr;
  __syncthreads();
  const int n_warps = blockDim.x >> 5;
  if (warp == 0) {
    float s = (lane < n_warps) ? sm_w[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0) sm_w[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = sm_w[0];

  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4* y4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(t) * dim);
  for (int i = tid; i < n_vec; i += blockDim.x) {
    const uint4 xv = ldg_cg_u4(x4 + i);
    const uint4 wv = __ldg(w4 + i);
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xh[j]);
      const float2 wf = __bfloat1622float2(wh[j]);
      ow[j] = pack_bf16x2(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
    }
    y4[i] = ov;
  }
}

// ---- Engram Gating Kernel (layers 1 & 14) -----------------------------------

__global__ void engram_gate_kernel(const bf16* __restrict__ h_in,
                                   const bf16* __restrict__ kv,
                                   const bf16* __restrict__ q_weight,
                                   const bf16* __restrict__ k_weight,
                                   const uint8_t* __restrict__ engram_mask,
                                   float eps, bf16* __restrict__ h_out, int m) {
  const int s = blockIdx.x;  // 0..3 (hc stream)
  const int t = blockIdx.y;  // 0..m-1
  const int tid = threadIdx.x;  // 0..319 (16 dims per thread)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= m || s >= kHcMult) return;

  const size_t h_off = (static_cast<size_t>(t) * kHcMult + s) * kHidden;
  const size_t k_off =
      static_cast<size_t>(t) * ((kHcMult + 1) * kHidden) + s * kHidden;
  const size_t v_off =
      static_cast<size_t>(t) * ((kHcMult + 1) * kHidden) + kHcMult * kHidden;

  const uint4* hp = reinterpret_cast<const uint4*>(h_in + h_off);
  const uint4* kp = reinterpret_cast<const uint4*>(kv + k_off);
  const uint4* qwp =
      reinterpret_cast<const uint4*>(q_weight + static_cast<size_t>(s) * kHidden);
  const uint4* kwp =
      reinterpret_cast<const uint4*>(k_weight + static_cast<size_t>(s) * kHidden);

  float hf[16];
  float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * kHidThreads;
    const uint4 hv = ldg_cg_u4(hp + frag);
    const uint4 kvv = ldg_cg_u4(kp + frag);
    const uint4 qwv = __ldg(qwp + frag);
    const uint4 kwv = __ldg(kwp + frag);
    const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&kvv);
    const __nv_bfloat162* qwh = reinterpret_cast<const __nv_bfloat162*>(&qwv);
    const __nv_bfloat162* kwh = reinterpret_cast<const __nv_bfloat162*>(&kwv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f_h = __bfloat1622float2(hh[j]);
      const float2 f_k = __bfloat1622float2(kh[j]);
      const float2 f_qw = __bfloat1622float2(qwh[j]);
      const float2 f_kw = __bfloat1622float2(kwh[j]);
      hf[trip * 8 + 2 * j] = f_h.x;
      hf[trip * 8 + 2 * j + 1] = f_h.y;
      h_sq = fmaf(f_h.x, f_h.x, fmaf(f_h.y, f_h.y, h_sq));
      k_sq = fmaf(f_k.x, f_k.x, fmaf(f_k.y, f_k.y, k_sq));
      dot = fmaf(f_h.x * (f_qw.x * f_kw.x), f_k.x, dot);
      dot = fmaf(f_h.y * (f_qw.y * f_kw.y), f_k.y, dot);
    }
  }

  __shared__ float sm_red[3][kHidWarps];
  h_sq = warp_sum_f32(h_sq);
  k_sq = warp_sum_f32(k_sq);
  dot = warp_sum_f32(dot);
  if (lane == 0) {
    sm_red[0][warp] = h_sq;
    sm_red[1][warp] = k_sq;
    sm_red[2][warp] = dot;
  }
  __syncthreads();

  if (warp == 0) {
    float sh = (lane < kHidWarps) ? sm_red[0][lane] : 0.0f;
    float sk = (lane < kHidWarps) ? sm_red[1][lane] : 0.0f;
    float sd = (lane < kHidWarps) ? sm_red[2][lane] : 0.0f;
    sh = warp_sum_f32(sh);
    sk = warp_sum_f32(sk);
    sd = warp_sum_f32(sd);
    if (lane == 0) {
      const bool masked_out = (engram_mask != nullptr && engram_mask[t] == 0);
      float gate = 0.0f;
      if (!masked_out) {
        const float rstd =
            rsqrtf(sh * (1.0f / static_cast<float>(kHidden)) + eps) *
            rsqrtf(sk * (1.0f / static_cast<float>(kHidden)) + eps);
        const float d_norm = sd * rstd * rsqrtf(static_cast<float>(kHidden));
        const float ss = copysignf(sqrtf(fmaxf(fabsf(d_norm), 1e-6f)), d_norm);
        gate = 1.0f / (1.0f + expf(-ss));
      }
      sm_red[0][0] = gate;
    }
  }
  __syncthreads();
  const float gate = sm_red[0][0];

  const uint4* vp = reinterpret_cast<const uint4*>(kv + v_off);
  uint4* outp = reinterpret_cast<uint4*>(h_out + h_off);
  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * kHidThreads;
    const uint4 vv = ldg_cg_u4(vp + frag);
    const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&vv);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 vf = __bfloat1622float2(vh[j]);
      ow[j] = pack_bf16x2(fmaf(gate, vf.x, hf[trip * 8 + 2 * j]),
                          fmaf(gate, vf.y, hf[trip * 8 + 2 * j + 1]));
    }
    outp[frag] = ov;
  }
}

// ---- Fused TP4 Lamport All-Reduce + mHC Post + Collapse + RMSNorm -----------

__global__ void lamport_init_kernel(uint16_t* __restrict__ local, size_t count,
                                    uint32_t* __restrict__ stage_state) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) local[i] = kBf16NegZero;
  if (i == 0 && stage_state) {
    stage_state[0] = 0u;
    stage_state[1] = 0u;
  }
}

__device__ __forceinline__ bool u4_has_bf16_negzero(uint4 x) {
  auto has = [](uint32_t w) {
    return (w & 0xFFFFu) == kBf16NegZero || (w >> 16) == kBf16NegZero;
  };
  return has(x.x) || has(x.y) || has(x.z) || has(x.w);
}

__global__ void lamport_publish_kernel(const bf16* __restrict__ x, int m,
                                       LamportRankMailbox mbox) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319 (2 uint4s/thread = 5120 BF16)
  if (t >= m) return;

  pdl_wait();
  const uint32_t stage = ld_volatile_u32(mbox.stage_state + 0);
  const uint4* src =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * kHidden);
  const size_t slot_u4 =
      ((static_cast<size_t>(stage * mbox.tp_world + mbox.tp_rank) *
            mbox.capacity_m +
        t) *
       kHidden) >>
      3;

  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * kHidThreads;
    const uint4 val = sanitize_bf16x8(ldg_cg_u4(src + frag));
    if (mbox.mcast) {
      reinterpret_cast<uint4*>(mbox.mcast)[slot_u4 + frag] = val;
    } else {
      for (int r = 0; r < mbox.tp_world; ++r) {
        reinterpret_cast<uint4*>(mbox.peers[r])[slot_u4 + frag] = val;
      }
    }
  }
  if (t == 0 && tid == 0) {
    mbox.stage_state[1] = stage;
  }
}

template <bool kResidualOnly>
__global__ void __launch_bounds__(kHidThreads, 2)
    lamport_collect_mhc_rmsnorm_kernel(
        LamportRankMailbox mbox, const bf16* __restrict__ residual_in,
        const float* __restrict__ post, const float* __restrict__ comb,
        const float* __restrict__ pre_mix, const bf16* __restrict__ norm_w,
        float eps, bf16* __restrict__ residual_out, bf16* __restrict__ norm_out,
        int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319 (2 uint4 = 16 BF16/thread = 5120 exact)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= m) return;

  // Preload static RMSNorm weights BEFORE pdl_wait(); mutable residual & mHC
  // coefficients MUST be loaded via L2-coherent cg loads AFTER pdl_wait()!
  uint4 gamma_v[2];
  if constexpr (!kResidualOnly) {
    const uint4* gp = reinterpret_cast<const uint4*>(norm_w);
    gamma_v[0] = __ldg(gp + tid);
    gamma_v[1] = __ldg(gp + tid + kHidThreads);
  }

  pdl_wait();

  const size_t r_base = static_cast<size_t>(t) * kHcMult * kHidden;

  float pm[kHcMult], pre_m[kHcMult], cm[kHcMult][kHcMult];
#pragma unroll
  for (int dst = 0; dst < kHcMult; ++dst) {
    pm[dst] = ldg_cg_f32(post + t * kHcMult + dst);
    if constexpr (!kResidualOnly) {
      pre_m[dst] = ldg_cg_f32(pre_mix + t * kHcMult + dst);
    }
#pragma unroll
    for (int src = 0; src < kHcMult; ++src) {
      cm[src][dst] = ldg_cg_f32(comb + (t * kHcMult + src) * kHcMult + dst);
    }
  }

  const uint32_t active_stage = ld_volatile_u32(mbox.stage_state + 1);
  const uint4 sentinel_u4 = make_uint4(0x80008000u, 0x80008000u, 0x80008000u,
                                       0x80008000u);

  // Store collapsed BF16x8 in compact uint4s (8 regs total -> 0 stack frame!).
  uint4 prenorm_u4[2];
  float sqr_sum = 0.0f;

#pragma unroll
  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * kHidThreads;
    // Load residual_in[0..3] for this trip while polling Lamport slots!
    uint4 res_v[kHcMult];
#pragma unroll
    for (int src = 0; src < kHcMult; ++src) {
      const uint4* rp =
          reinterpret_cast<const uint4*>(residual_in + r_base + src * kHidden);
      res_v[src] = ldg_cg_u4(rp + frag);
    }

    // Poll all tp_world rank slots in deterministic rank order and accumulate
    // directly into FP32 red[8] (zero stack frame, identical FP32 sum order!).
    float red[8] = {};
    for (int r = 0; r < mbox.tp_world; ++r) {
      const size_t slot_u4 =
          ((static_cast<size_t>(active_stage * mbox.tp_world + r) *
                mbox.capacity_m +
            t) *
           kHidden) >>
          3;
      const uint4* ptr = reinterpret_cast<const uint4*>(mbox.local) + slot_u4 + frag;
      uint4 v = ld_volatile_u4(ptr);
      while (u4_has_bf16_negzero(v)) {
        v = ld_volatile_u4(ptr);
      }
      const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(rh[j]);
        red[2 * j] += f.x;
        red[2 * j + 1] += f.y;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red[i] = __bfloat162float(__float2bfloat16_rn(red[i]));
    }

    // Unpack residual_in[0..3] for this trip
    float rf[kHcMult][8];
#pragma unroll
    for (int src = 0; src < kHcMult; ++src) {
      const __nv_bfloat162* rh =
          reinterpret_cast<const __nv_bfloat162*>(&res_v[src]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(rh[j]);
        rf[src][2 * j] = f.x;
        rf[src][2 * j + 1] = f.y;
      }
    }

    // mHC post-mix + write residual_out + collapse for RMSNorm
    float col_acc[8] = {};
#pragma unroll
    for (int dst = 0; dst < kHcMult; ++dst) {
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v0 = red[2 * j] * pm[dst];
        float v1 = red[2 * j + 1] * pm[dst];
#pragma unroll
        for (int src = 0; src < kHcMult; ++src) {
          v0 = fmaf(rf[src][2 * j], cm[src][dst], v0);
          v1 = fmaf(rf[src][2 * j + 1], cm[src][dst], v1);
        }
        const uint32_t pk = pack_bf16x2(v0, v1);
        ow[j] = pk;
        if constexpr (!kResidualOnly) {
          const float2 mf =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
          col_acc[2 * j] = fmaf(mf.x, pre_m[dst], col_acc[2 * j]);
          col_acc[2 * j + 1] = fmaf(mf.y, pre_m[dst], col_acc[2 * j + 1]);
        }
      }
      reinterpret_cast<uint4*>(residual_out + r_base + dst * kHidden)[frag] = ov;
    }

    if constexpr (!kResidualOnly) {
      uint4 pv;
      uint32_t* pw = reinterpret_cast<uint32_t*>(&pv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t pk = pack_bf16x2(col_acc[2 * j], col_acc[2 * j + 1]);
        pw[j] = pk;
        const float2 cf =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
        sqr_sum = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sqr_sum));
      }
      prenorm_u4[trip] = pv;
    }

    // Immediately clear consumed mailbox slots back to 0x8000 sentinel.
    for (int r = 0; r < mbox.tp_world; ++r) {
      const size_t slot_u4 =
          ((static_cast<size_t>(active_stage * mbox.tp_world + r) *
                mbox.capacity_m +
            t) *
           kHidden) >>
          3;
      reinterpret_cast<uint4*>(mbox.local)[slot_u4 + frag] = sentinel_u4;
    }
  }

  if (t == 0 && tid == 0) {
    mbox.stage_state[0] = (active_stage + 1u) % kLamportGens;
  }
  pdl_launch_dependents();

  if constexpr (!kResidualOnly) {
    __shared__ float sm_w[kHidWarps];
    sqr_sum = warp_sum_f32(sqr_sum);
    if (lane == 0) sm_w[warp] = sqr_sum;
    __syncthreads();
    if (warp == 0) {
      float s = (lane < kHidWarps) ? sm_w[lane] : 0.0f;
      s = warp_sum_f32(s);
      if (lane == 0)
        sm_w[0] = rsqrtf(s * (1.0f / static_cast<float>(kHidden)) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_w[0];

    uint4* nout =
        reinterpret_cast<uint4*>(norm_out + static_cast<size_t>(t) * kHidden);
#pragma unroll
    for (int trip = 0; trip < 2; ++trip) {
      const int frag = tid + trip * kHidThreads;
      const __nv_bfloat162* gh =
          reinterpret_cast<const __nv_bfloat162*>(&gamma_v[trip]);
      const __nv_bfloat162* ph =
          reinterpret_cast<const __nv_bfloat162*>(&prenorm_u4[trip]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 gf = __bfloat1622float2(gh[j]);
        const float2 pf = __bfloat1622float2(ph[j]);
        ow[j] = pack_bf16x2(pf.x * inv_rms * gf.x, pf.y * inv_rms * gf.y);
      }
      nout[frag] = ov;
    }
  }
}

}  // namespace

// ---- Host Launchers ---------------------------------------------------------

void launch_dsv41_hc_mixes(const bf16* residual, const float* hc_fn,
                           const float* hc_scale, const float* hc_base, int m,
                           float norm_eps, float hc_eps, int sinkhorn_iters,
                           MhcWorkspace ws, cudaStream_t stream) {
  if (m <= 0) return;
  if (m <= 8) {
    hc_mixes_splitk_kernel<<<dim3(kHcSplits, m, 1), 256, 0, stream>>>(
        residual, hc_fn, ws.mix_part, ws.sqr_part, m);
  } else {
    hc_mixes_tile_kernel<<<dim3(kHcSplits, (m + kHcTileTok - 1) / kHcTileTok, 1),
                           256, 0, stream>>>(
        residual, hc_fn, ws.mix_part, ws.sqr_part, m);
  }
  hc_sinkhorn_reduce_kernel<<<m, 32, 0, stream>>>(
      ws.mix_part, ws.sqr_part, hc_scale, hc_base, ws.pre, ws.post, ws.comb, m,
      norm_eps, hc_eps, sinkhorn_iters);
}

void launch_dsv41_hc_pre_rmsnorm(const bf16* residual, const float* pre_mix,
                                 const bf16* norm_w, float eps, bf16* norm_out,
                                 bf16* collapsed_out, int m,
                                 cudaStream_t stream) {
  if (m <= 0) return;
  hc_pre_rmsnorm_kernel<<<m, kHidThreads, 0, stream>>>(
      residual, pre_mix, norm_w, eps, norm_out, collapsed_out, m);
}

void launch_dsv41_hc_post(const bf16* x, const bf16* residual,
                          const float* post, const float* comb,
                          bf16* residual_out, int m, cudaStream_t stream) {
  if (m <= 0) return;
  hc_post_kernel<<<m, kHidThreads, 0, stream>>>(
      x, residual, post, comb, residual_out, m);
}

void launch_dsv41_rmsnorm(const bf16* x, const bf16* norm_w, float eps, bf16* y,
                          int m, int dim, cudaStream_t stream) {
  if (m <= 0 || dim <= 0) return;
  const int threads = (dim >= 4096) ? 256 : 128;
  rmsnorm_generic_kernel<<<m, threads, 0, stream>>>(x, norm_w, eps, y, m, dim);
}

void launch_dsv41_engram_gate(const bf16* h_in, const bf16* kv,
                              const bf16* q_weight, const bf16* k_weight,
                              const uint8_t* engram_mask, float eps,
                              bf16* h_out, int m, cudaStream_t stream) {
  if (m <= 0) return;
  engram_gate_kernel<<<dim3(kHcMult, m, 1), kHidThreads, 0, stream>>>(
      h_in, kv, q_weight, k_weight, engram_mask, eps, h_out, m);
}

void launch_dsv41_lamport_init(const LamportRankMailbox& mbox,
                               cudaStream_t stream) {
  const size_t total = static_cast<size_t>(kLamportGens) * mbox.tp_world *
                       mbox.capacity_m * kHidden;
  lamport_init_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      mbox.local, total, mbox.stage_state);
}

void launch_dsv41_lamport_publish(const bf16* x, int m,
                                  const LamportRankMailbox& mbox,
                                  cudaStream_t stream, bool enable_pdl) {
  if (m <= 0) return;
  launch_pdl(lamport_publish_kernel, dim3(m, 1, 1), dim3(kHidThreads, 1, 1), 0,
             stream, enable_pdl, x, m, mbox);
}

void launch_dsv41_lamport_collect_mhc_rmsnorm(
    const LamportRankMailbox& mbox, const bf16* residual_in, const float* post,
    const float* comb, const float* pre_mix, const bf16* norm_w, float eps,
    bf16* residual_out, bf16* norm_out, int m, bool residual_only,
    cudaStream_t stream, bool enable_pdl) {
  if (m <= 0) return;
  if (residual_only) {
    launch_pdl(lamport_collect_mhc_rmsnorm_kernel<true>, dim3(m, 1, 1),
               dim3(kHidThreads, 1, 1), 0, stream, enable_pdl, mbox,
               residual_in, post, comb, pre_mix, norm_w, eps, residual_out,
               norm_out, m);
  } else {
    launch_pdl(lamport_collect_mhc_rmsnorm_kernel<false>, dim3(m, 1, 1),
               dim3(kHidThreads, 1, 1), 0, stream, enable_pdl, mbox,
               residual_in, post, comb, pre_mix, norm_w, eps, residual_out,
               norm_out, m);
  }
}

}  // namespace umminfer::dsv41::kernels
