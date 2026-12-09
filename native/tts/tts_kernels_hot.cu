// SPDX-License-Identifier: Apache-2.0
//
// Standalone P3b hot-swappable CUDA kernel pack for Qwen3-TTS-12Hz (Talker,
// Code Predictor, and Code2Wav waveform decoder).
//
// Compile to .cubin in < 2 seconds (no engine rebuild, zero weight reload):
//   nvcc --cubin -arch=sm_90a -O3 -I<repo>/native/tts \
//        native/tts/tts_kernels_hot.cu -o tts_hot.cubin
//
// ABI contract (extern "C" signatures MUST match native/tts/cuda_kernels.cu):
//   - tts_gemv_rms_qkv_bf16
//   - tts_gemv_rms_swiglu_bf16
//   - tts_gemv_rms_bf16_f32
//   - tts_gemv_bf16_m1_add_residual
//   - tts_gemv_bf16_m1_f32
//   - tts_conv1d_dense_small_l_kco_f32
//   - tts_conv1d_dense_tiled_64x64_kco_f32
//   - tts_transconv_small_l_kic_f32
//   - tts_transconv_tiled_64x64_kic_f32
//
// Every kernel preserves the exact bit-level BF16/FP32 math and reduction order
// of native/tts/cuda_kernels.cu.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "decode_helpers.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using umminfer::native::CausalSrcLoc;
using umminfer::native::MultiGemvRowLoc;
using umminfer::native::causal_conv_src_lookup;
using umminfer::native::multi_gemv_locate_row;
using umminfer::native::transconv_step_src;

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 ld_ro_u4(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

// One warp per output row (m == 1), 128-bit streaming weight loads (__ldcs) +
// read-only cached activation loads (__ldg or direct LDS.128 when kSmemX).
template <int kUnroll, bool kSmemX>
__device__ __forceinline__ float gemv_warp_dot_bf16_m1(
    const Bf16* __restrict__ wr, const Bf16* __restrict__ x, int k, int lane) {
  constexpr int kStr = 32 * 8;
  float acc = 0.0f;

  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 wv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) wv[u] = ld_cs_u4(wr + i + u * kStr);
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const Bf16* xp = x + i + u * kStr;
      const uint4 xv =
          kSmemX ? *reinterpret_cast<const uint4*>(xp) : ld_ro_u4(xp);
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
      const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float fw[8];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fv = __bfloat1622float2(vb[e]);
        fw[2 * e] = fv.x;
        fw[2 * e + 1] = fv.y;
      }
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fu = __bfloat1622float2(ub[e]);
        acc += fw[2 * e] * fu.x + fw[2 * e + 1] * fu.y;
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 v = ld_cs_u4(wr + i);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v);
    const Bf16* xp = x + i;
    const uint4 xu =
        kSmemX ? *reinterpret_cast<const uint4*>(xp) : ld_ro_u4(xp);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&xu);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fv = __bfloat1622float2(vb[e]);
      const float2 fu = __bfloat1622float2(ub[e]);
      acc += fv.x * fu.x + fv.y * fu.y;
    }
  }
  for (; i < k; ++i) {
    acc += __bfloat162float(wr[i]) * __bfloat162float(x[i]);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

// Block-cooperative BF16 RMSNorm into shared memory (128 threads, k <= 2048,
// k % 8 == 0). Mirrors cuda_kernels.cu's exact 8-warp reduction order.
__device__ __forceinline__ void block_rms_norm_to_smem_bf16(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w,
    uint4* __restrict__ s_norm_u4, int k, float eps) {
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;  // 0..3
  const int vecs = k >> 3;   // <= 256
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv = reinterpret_cast<const uint4*>(w);

  __shared__ float warp_sums[8];
  __shared__ float s_inv;

  uint4 r0 = make_uint4(0, 0, 0, 0);
  uint4 r1 = make_uint4(0, 0, 0, 0);
  float sum0 = 0.0f;
  float sum1 = 0.0f;

  if (tid < vecs) {
    r0 = __ldg(xv + tid);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&r0);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      sum0 += f2.x * f2.x + f2.y * f2.y;
    }
  }
  if (tid + 128 < vecs) {
    r1 = __ldg(xv + tid + 128);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&r1);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2 = __bfloat1622float2(xb[e]);
      sum1 += f2.x * f2.x + f2.y * f2.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum0 += __shfl_down_sync(0xffffffffu, sum0, off);
    sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
  }
  if (lane == 0) {
    warp_sums[wid] = sum0;
    warp_sums[wid + 4] = sum1;
  }
  __syncthreads();
  if (wid == 0) {
    float s = lane < 8 ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) s_inv = rsqrtf(s / k + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  if (tid < vecs) {
    const uint4 wraw = __ldg(wv + tid);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __bfloat1622float2(xb[e]);
      const float2 wf = __bfloat1622float2(wb[e]);
      ob[e] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
    }
    s_norm_u4[tid] = oraw;
  }
  if (tid + 128 < vecs) {
    const uint4 wraw = __ldg(wv + tid + 128);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __bfloat1622float2(xb[e]);
      const float2 wf = __bfloat1622float2(wb[e]);
      ob[e] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
    }
    s_norm_u4[tid + 128] = oraw;
  }
  __syncthreads();
}

}  // namespace

// ---- 1. Talker & Code Predictor BF16 Single-Token Decode Kernels ------------

extern "C" __global__ void __launch_bounds__(128) tts_gemv_rms_qkv_bf16(
    const Bf16* __restrict__ w0, const Bf16* __restrict__ w1,
    const Bf16* __restrict__ w2, Bf16* __restrict__ out0,
    Bf16* __restrict__ out1, Bf16* __restrict__ out2, int n0, int n1, int n2,
    const Bf16* __restrict__ x, const Bf16* __restrict__ norm_w, int k,
    float eps) {
  __shared__ uint4 s_norm_u4[256];
  block_rms_norm_to_smem_bf16(x, norm_w, s_norm_u4, k, eps);

  const int n_outs[3] = {n0, n1, n2};
  const int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const MultiGemvRowLoc loc = multi_gemv_locate_row(global_row, n_outs, 3);
  if (loc.proj < 0) return;

  const Bf16* ws[3] = {w0, w1, w2};
  Bf16* outs[3] = {out0, out1, out2};
  const int lane = threadIdx.x & 31;
  const Bf16* wr = ws[loc.proj] + static_cast<size_t>(loc.local_row) * k;
  const Bf16* sx = reinterpret_cast<const Bf16*>(s_norm_u4);

  const float acc = gemv_warp_dot_bf16_m1<4, true>(wr, sx, k, lane);
  if (lane == 0) {
    outs[loc.proj][loc.local_row] = __float2bfloat16(acc);
  }
}

extern "C" __global__ void __launch_bounds__(128) tts_gemv_rms_swiglu_bf16(
    const Bf16* __restrict__ w_gate, const Bf16* __restrict__ w_up,
    const Bf16* __restrict__ x, const Bf16* __restrict__ norm_w,
    Bf16* __restrict__ out, int n_out, int k, float eps) {
  constexpr int kStr = 32 * 8;
  constexpr int kUnroll = 2;
  __shared__ uint4 s_norm_u4[256];
  block_rms_norm_to_smem_bf16(x, norm_w, s_norm_u4, k, eps);

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wgr = w_gate + static_cast<size_t>(row) * k;
  const Bf16* wur = w_up + static_cast<size_t>(row) * k;
  const Bf16* sx = reinterpret_cast<const Bf16*>(s_norm_u4);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  int i = lane * 8;
  const int group_end = k - ((kUnroll - 1) * kStr + 8);
  for (; i <= group_end; i += kUnroll * kStr) {
    uint4 wgv[kUnroll];
    uint4 wuv[kUnroll];
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      wgv[u] = ld_cs_u4(wgr + i + u * kStr);
      wuv[u] = ld_cs_u4(wur + i + u * kStr);
    }
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint4 xv = *reinterpret_cast<const uint4*>(sx + i + u * kStr);
      const __nv_bfloat162* vgb =
          reinterpret_cast<const __nv_bfloat162*>(&wgv[u]);
      const __nv_bfloat162* vub =
          reinterpret_cast<const __nv_bfloat162*>(&wuv[u]);
      const __nv_bfloat162* xbb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f2g = __bfloat1622float2(vgb[e]);
        const float2 f2u = __bfloat1622float2(vub[e]);
        const float2 fx = __bfloat1622float2(xbb[e]);
        acc_g += f2g.x * fx.x + f2g.y * fx.y;
        acc_u += f2u.x * fx.x + f2u.y * fx.y;
      }
    }
  }
  for (; i + 8 <= k; i += kStr) {
    const uint4 wg = ld_cs_u4(wgr + i);
    const uint4 wu = ld_cs_u4(wur + i);
    const uint4 xu = *reinterpret_cast<const uint4*>(sx + i);
    const __nv_bfloat162* vgb = reinterpret_cast<const __nv_bfloat162*>(&wg);
    const __nv_bfloat162* vub = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const __nv_bfloat162* xbb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f2g = __bfloat1622float2(vgb[e]);
      const float2 f2u = __bfloat1622float2(vub[e]);
      const float2 fx = __bfloat1622float2(xbb[e]);
      acc_g += f2g.x * fx.x + f2g.y * fx.y;
      acc_u += f2u.x * fx.x + f2u.y * fx.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
  }
  if (lane == 0) {
    const float g = __bfloat162float(__float2bfloat16(acc_g));
    const float u = __bfloat162float(__float2bfloat16(acc_u));
    out[row] = __float2bfloat16(u * g / (1.0f + expf(-g)));
  }
}

extern "C" __global__ void __launch_bounds__(128) tts_gemv_rms_bf16_f32(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    const Bf16* __restrict__ norm_w, float* __restrict__ out, int n_out, int k,
    float eps) {
  __shared__ uint4 s_norm_u4[256];
  block_rms_norm_to_smem_bf16(x, norm_w, s_norm_u4, k, eps);

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;
  const Bf16* sx = reinterpret_cast<const Bf16*>(s_norm_u4);

  const float acc = gemv_warp_dot_bf16_m1<4, true>(wr, sx, k, lane);
  if (lane == 0) out[row] = acc;
}

extern "C" __global__ void __launch_bounds__(128) tts_gemv_bf16_m1_add_residual(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    Bf16* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;

  const float acc = gemv_warp_dot_bf16_m1<4, false>(wr, x, k, lane);
  if (lane == 0) {
    const float cur = __bfloat162float(out[row]);
    const float prod = __bfloat162float(__float2bfloat16(acc + 0.0f));
    out[row] = __float2bfloat16(cur + prod);
  }
}

extern "C" __global__ void __launch_bounds__(128) tts_gemv_bf16_m1_f32(
    const Bf16* __restrict__ w, const Bf16* __restrict__ x,
    float* __restrict__ out, int n_out, int k) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n_out) return;
  const int lane = threadIdx.x & 31;
  const Bf16* wr = w + static_cast<size_t>(row) * k;

  const float acc = gemv_warp_dot_bf16_m1<4, false>(wr, x, k, lane);
  if (lane == 0) out[row] = acc + 0.0f;
}

// ---- 2. Code2Wav Repacked Tiled Conv1d & ConvTranspose1d (FP32) -------------

extern "C" __global__ void __launch_bounds__(128)
tts_conv1d_dense_small_l_kco_f32(const float* __restrict__ in,
                                 const float* __restrict__ hist,
                                 const float* __restrict__ w_kco,
                                 const float* __restrict__ bias,
                                 float* __restrict__ out, int ci, int co, int L,
                                 int K, int dilation) {
  constexpr int kBM = 16;
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  const int tx = threadIdx.x;  // 0..31 -> time step
  const int ty = threadIdx.y;  // 0..3  -> 4 output channels (stride 4)
  const int tid = ty * 32 + tx;
  const int t = blockIdx.x * kBN + tx;
  const int c_base = blockIdx.y * kBM;
  const int pad = (K - 1) * dilation;

  float acc[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = c_base + ty + r * 4;
    acc[r] = (bias && c < co) ? __ldg(bias + c) : 0.0f;
  }

  __shared__ float sm_x[kBK][kBN + 1];
  __shared__ float sm_w[kBK][kBM + 1];

  for (int kk = 0; kk < K; ++kk) {
    const float* w_k = w_kco + static_cast<size_t>(kk) * co * ci;
    const CausalSrcLoc loc = causal_conv_src_lookup(t, kk, dilation, pad);
    const bool valid_t =
        (t < L) && (loc.from_hist ? (hist != nullptr) : (loc.idx < L));

    for (int ic0 = 0; ic0 < ci; ic0 += kBK) {
      #pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int s_ic = ty + s * 4;
        const int ic = ic0 + s_ic;
        float xv = 0.0f;
        if (valid_t && ic < ci) {
          xv = loc.from_hist
                   ? __ldg(hist + static_cast<size_t>(ic) * pad + loc.idx)
                   : __ldg(in + static_cast<size_t>(ic) * L + loc.idx);
        }
        sm_x[s_ic][tx] = xv;
      }

      const int s_c = tid >> 3;
      const int s_ic = (tid & 7) << 2;
      const int c = c_base + s_c;
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (c < co && ic0 + s_ic < ci) {
        wv = __ldg(reinterpret_cast<const float4*>(
            w_k + static_cast<size_t>(c) * ci + ic0 + s_ic));
      }
      sm_w[s_ic + 0][s_c] = wv.x;
      sm_w[s_ic + 1][s_c] = wv.y;
      sm_w[s_ic + 2][s_c] = wv.z;
      sm_w[s_ic + 3][s_c] = wv.w;

      __syncthreads();

      if (valid_t) {
        const int ic_lim = min(kBK, ci - ic0);
        if (ic_lim == kBK) {
          #pragma unroll
          for (int k_i = 0; k_i < kBK; ++k_i) {
            const float xv = sm_x[k_i][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] += xv * sm_w[k_i][ty + r * 4];
            }
          }
        } else {
          for (int k_i = 0; k_i < ic_lim; ++k_i) {
            const float xv = sm_x[k_i][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] += xv * sm_w[k_i][ty + r * 4];
            }
          }
        }
      }

      __syncthreads();
    }
  }

  if (t < L) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int c = c_base + ty + r * 4;
      if (c < co) out[static_cast<size_t>(c) * L + t] = acc[r];
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
tts_conv1d_dense_tiled_64x64_kco_f32(const float* __restrict__ in,
                                     const float* __restrict__ hist,
                                     const float* __restrict__ w,
                                     const float* __restrict__ bias,
                                     float* __restrict__ out, int ci, int co,
                                     int L, int K, int dilation) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 16;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 16 + tx;
  const int t_tile = blockIdx.x * kBN;
  const int t0 = t_tile + tx * 4;
  const int c_base = blockIdx.y * kBM;
  const int c0 = c_base + ty * 4;
  const int pad = (K - 1) * dilation;

  float acc[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float bv = (bias && c0 + r < co) ? __ldg(bias + c0 + r) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[r][j] = bv;
  }

  __shared__ __align__(16) float sm_x[kBK][kBN];
  __shared__ __align__(16) float sm_w[kBK][kBM + 4];

  for (int kk = 0; kk < K; ++kk) {
    const float* w_k = w + static_cast<size_t>(kk) * co * ci;
    bool v4[4];
    bool all_valid = true;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tj = t0 + j;
      const CausalSrcLoc loc = causal_conv_src_lookup(tj, kk, dilation, pad);
      v4[j] = (tj < L) && (loc.from_hist ? (hist != nullptr) : (loc.idx < L));
      all_valid = all_valid && v4[j];
    }

    for (int ic0 = 0; ic0 < ci; ic0 += kBK) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int idx = tid + s * 256;
        const int s_ic = idx >> 6;
        const int s_t = idx & 63;
        const int ic = ic0 + s_ic;
        const int t_col = t_tile + s_t;
        float xv = 0.0f;
        if (t_col < L && ic < ci) {
          const CausalSrcLoc loc =
              causal_conv_src_lookup(t_col, kk, dilation, pad);
          if (loc.from_hist) {
            if (hist) xv = __ldg(hist + static_cast<size_t>(ic) * pad + loc.idx);
          } else if (loc.idx < L) {
            xv = __ldg(in + static_cast<size_t>(ic) * L + loc.idx);
          }
        }
        sm_x[s_ic][s_t] = xv;
      }

      const int s_c = tid >> 2;
      const int s_ic = (tid & 3) << 2;
      const int c = c_base + s_c;
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (c < co && ic0 + s_ic < ci) {
        wv = __ldg(reinterpret_cast<const float4*>(
            w_k + static_cast<size_t>(c) * ci + ic0 + s_ic));
      }
      sm_w[s_ic + 0][s_c] = wv.x;
      sm_w[s_ic + 1][s_c] = wv.y;
      sm_w[s_ic + 2][s_c] = wv.z;
      sm_w[s_ic + 3][s_c] = wv.w;

      __syncthreads();

      const int ic_lim = min(kBK, ci - ic0);
      if (all_valid && ic_lim == kBK) {
        #pragma unroll
        for (int k_i = 0; k_i < kBK; ++k_i) {
          const float4 xv =
              reinterpret_cast<const float4*>(&sm_x[k_i][0])[tx];
          const float4 wv =
              reinterpret_cast<const float4*>(&sm_w[k_i][0])[ty];
          acc[0][0] += xv.x * wv.x;
          acc[0][1] += xv.y * wv.x;
          acc[0][2] += xv.z * wv.x;
          acc[0][3] += xv.w * wv.x;
          acc[1][0] += xv.x * wv.y;
          acc[1][1] += xv.y * wv.y;
          acc[1][2] += xv.z * wv.y;
          acc[1][3] += xv.w * wv.y;
          acc[2][0] += xv.x * wv.z;
          acc[2][1] += xv.y * wv.z;
          acc[2][2] += xv.z * wv.z;
          acc[2][3] += xv.w * wv.z;
          acc[3][0] += xv.x * wv.w;
          acc[3][1] += xv.y * wv.w;
          acc[3][2] += xv.z * wv.w;
          acc[3][3] += xv.w * wv.w;
        }
      } else {
        for (int k_i = 0; k_i < ic_lim; ++k_i) {
          const float4 xv =
              reinterpret_cast<const float4*>(&sm_x[k_i][0])[tx];
          const float4 wv =
              reinterpret_cast<const float4*>(&sm_w[k_i][0])[ty];
          if (v4[0]) {
            acc[0][0] += xv.x * wv.x;
            acc[1][0] += xv.x * wv.y;
            acc[2][0] += xv.x * wv.z;
            acc[3][0] += xv.x * wv.w;
          }
          if (v4[1]) {
            acc[0][1] += xv.y * wv.x;
            acc[1][1] += xv.y * wv.y;
            acc[2][1] += xv.y * wv.z;
            acc[3][1] += xv.y * wv.w;
          }
          if (v4[2]) {
            acc[0][2] += xv.z * wv.x;
            acc[1][2] += xv.z * wv.y;
            acc[2][2] += xv.z * wv.z;
            acc[3][2] += xv.z * wv.w;
          }
          if (v4[3]) {
            acc[0][3] += xv.w * wv.x;
            acc[1][3] += xv.w * wv.y;
            acc[2][3] += xv.w * wv.z;
            acc[3][3] += xv.w * wv.w;
          }
        }
      }

      __syncthreads();
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = c0 + r;
    if (c >= co) continue;
    float* out_row = out + static_cast<size_t>(c) * L + t0;
    if (t0 + 4 <= L && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
      *reinterpret_cast<float4*>(out_row) =
          make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (t0 + j < L) out_row[j] = acc[r][j];
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
tts_transconv_small_l_kic_f32(const float* __restrict__ in,
                              const float* __restrict__ hist,
                              const float* __restrict__ w_kic,
                              const float* __restrict__ bias,
                              float* __restrict__ out, int ci, int co, int L,
                              int K, int stride) {
  constexpr int kBM = 16;
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 32 + tx;
  const int t_local = blockIdx.x * kBN + tx;
  const int c_base = blockIdx.y * kBM;
  const int p = blockIdx.z;

  float acc[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = c_base + ty + r * 4;
    acc[r] = (bias && c < co) ? __ldg(bias + c) : 0.0f;
  }

  __shared__ float sm_x[kBK][kBN + 1];
  __shared__ __align__(16) float sm_w[kBK][kBM];

  for (int step = 0, kk = p; kk < K; ++step, kk += stride) {
    const float* w_k = w_kic + static_cast<size_t>(kk) * ci * co;
    const CausalSrcLoc loc = transconv_step_src(t_local, step);
    const bool valid_t =
        (t_local < L) &&
        (loc.from_hist ? (hist != nullptr && (t_local - step) == -1)
                       : (loc.idx < L));

    for (int ic0 = 0; ic0 < ci; ic0 += kBK) {
      #pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int s_ic = ty + s * 4;
        const int ic = ic0 + s_ic;
        float xv = 0.0f;
        if (valid_t && ic < ci) {
          xv = loc.from_hist
                   ? __ldg(hist + ic)
                   : __ldg(in + static_cast<size_t>(ic) * L + loc.idx);
        }
        sm_x[s_ic][tx] = xv;
      }

      const int s_ic = tid >> 2;
      const int s_c4 = tid & 3;
      const int ic = ic0 + s_ic;
      const int c = c_base + (s_c4 << 2);
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (ic < ci && c < co) {
        wv = __ldg(reinterpret_cast<const float4*>(
            w_k + static_cast<size_t>(ic) * co + c));
      }
      reinterpret_cast<float4*>(&sm_w[s_ic][0])[s_c4] = wv;

      __syncthreads();

      if (valid_t) {
        const int ic_lim = min(kBK, ci - ic0);
        if (ic_lim == kBK) {
          #pragma unroll
          for (int k_i = 0; k_i < kBK; ++k_i) {
            const float xv = sm_x[k_i][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] += xv * sm_w[k_i][ty + r * 4];
            }
          }
        } else {
          for (int k_i = 0; k_i < ic_lim; ++k_i) {
            const float xv = sm_x[k_i][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] += xv * sm_w[k_i][ty + r * 4];
            }
          }
        }
      }

      __syncthreads();
    }
  }

  if (t_local < L) {
    const int out_len = L * stride;
    const int o = t_local * stride + p;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int c = c_base + ty + r * 4;
      if (c < co) out[static_cast<size_t>(c) * out_len + o] = acc[r];
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
tts_transconv_tiled_64x64_kic_f32(const float* __restrict__ in,
                                  const float* __restrict__ hist,
                                  const float* __restrict__ w,
                                  const float* __restrict__ bias,
                                  float* __restrict__ out, int ci, int co,
                                  int L, int K, int stride) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 16;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 16 + tx;
  const int t_tile = blockIdx.x * kBN;
  const int t0 = t_tile + tx * 4;
  const int c_base = blockIdx.y * kBM;
  const int c0 = c_base + ty * 4;
  const int p = blockIdx.z;

  float acc[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float bv = (bias && c0 + r < co) ? __ldg(bias + c0 + r) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[r][j] = bv;
  }

  __shared__ __align__(16) float sm_x[kBK][kBN];
  __shared__ __align__(16) float sm_w[kBK][kBM];

  for (int step = 0, kk = p; kk < K; ++step, kk += stride) {
    const float* w_k = w + static_cast<size_t>(kk) * ci * co;
    bool v4[4];
    bool all_valid = true;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tl = t0 + j;
      const CausalSrcLoc loc = transconv_step_src(tl, step);
      v4[j] = (tl < L) &&
              (loc.from_hist ? (hist != nullptr && (tl - step) == -1)
                             : (loc.idx < L));
      all_valid = all_valid && v4[j];
    }

    for (int ic0 = 0; ic0 < ci; ic0 += kBK) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int idx = tid + s * 256;
        const int s_ic = idx >> 6;
        const int s_t = idx & 63;
        const int ic = ic0 + s_ic;
        const int tl = t_tile + s_t;
        float xv = 0.0f;
        if (tl < L && ic < ci) {
          const CausalSrcLoc loc = transconv_step_src(tl, step);
          if (loc.from_hist) {
            if (hist && (tl - step) == -1) xv = __ldg(hist + ic);
          } else if (loc.idx < L) {
            xv = __ldg(in + static_cast<size_t>(ic) * L + loc.idx);
          }
        }
        sm_x[s_ic][s_t] = xv;
      }

      const int s_ic = tid >> 4;
      const int s_c4 = tid & 15;
      const int ic = ic0 + s_ic;
      const int c = c_base + (s_c4 << 2);
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (ic < ci && c < co) {
        wv = __ldg(reinterpret_cast<const float4*>(
            w_k + static_cast<size_t>(ic) * co + c));
      }
      reinterpret_cast<float4*>(&sm_w[s_ic][0])[s_c4] = wv;

      __syncthreads();

      const int ic_lim = min(kBK, ci - ic0);
      if (all_valid && ic_lim == kBK) {
        #pragma unroll
        for (int k_i = 0; k_i < kBK; ++k_i) {
          const float4 xv =
              reinterpret_cast<const float4*>(&sm_x[k_i][0])[tx];
          const float4 wv =
              reinterpret_cast<const float4*>(&sm_w[k_i][0])[ty];
          acc[0][0] += xv.x * wv.x;
          acc[0][1] += xv.y * wv.x;
          acc[0][2] += xv.z * wv.x;
          acc[0][3] += xv.w * wv.x;
          acc[1][0] += xv.x * wv.y;
          acc[1][1] += xv.y * wv.y;
          acc[1][2] += xv.z * wv.y;
          acc[1][3] += xv.w * wv.y;
          acc[2][0] += xv.x * wv.z;
          acc[2][1] += xv.y * wv.z;
          acc[2][2] += xv.z * wv.z;
          acc[2][3] += xv.w * wv.z;
          acc[3][0] += xv.x * wv.w;
          acc[3][1] += xv.y * wv.w;
          acc[3][2] += xv.z * wv.w;
          acc[3][3] += xv.w * wv.w;
        }
      } else {
        for (int k_i = 0; k_i < ic_lim; ++k_i) {
          const float4 xv =
              reinterpret_cast<const float4*>(&sm_x[k_i][0])[tx];
          const float4 wv =
              reinterpret_cast<const float4*>(&sm_w[k_i][0])[ty];
          if (v4[0]) {
            acc[0][0] += xv.x * wv.x;
            acc[1][0] += xv.x * wv.y;
            acc[2][0] += xv.x * wv.z;
            acc[3][0] += xv.x * wv.w;
          }
          if (v4[1]) {
            acc[0][1] += xv.y * wv.x;
            acc[1][1] += xv.y * wv.y;
            acc[2][1] += xv.y * wv.z;
            acc[3][1] += xv.y * wv.w;
          }
          if (v4[2]) {
            acc[0][2] += xv.z * wv.x;
            acc[1][2] += xv.z * wv.y;
            acc[2][2] += xv.z * wv.z;
            acc[3][2] += xv.z * wv.w;
          }
          if (v4[3]) {
            acc[0][3] += xv.w * wv.x;
            acc[1][3] += xv.w * wv.y;
            acc[2][3] += xv.w * wv.z;
            acc[3][3] += xv.w * wv.w;
          }
        }
      }

      __syncthreads();
    }
  }

  const int out_len = L * stride;
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = c0 + r;
    if (c >= co) continue;
    float* out_row = out + static_cast<size_t>(c) * out_len;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (t0 + j < L) out_row[(t0 + j) * stride + p] = acc[r][j];
    }
  }
}
