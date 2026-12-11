// SPDX-License-Identifier: Apache-2.0
//
// Standalone P3b hot-swappable CUDA decode kernel pack for Inkling-2-Mini.
//
// Compile to .cubin in ~2 seconds (no engine rebuild, zero weight reload):
//   nvcc --cubin -arch=sm_90a -O3 \
//        native/inkling2/inkling2_decode_hot.cu -o /tmp/inkling2_decode_hot.cubin
//
// ABI contract (extern "C" signatures MUST match inkling2_kernels.cu dispatch):
//   - inkling2_fused_qkv_gate_rel_sink_m1
//   - inkling2_fused_qkv_gate_rel_sink_fp8_m1
//   - inkling2_fused_wo_sconv_res_m1
//   - inkling2_fused_wo_sconv_res_fp8_m1
//   - inkling2_unembed_softcap_m1
//   - inkling2_unembed_softcap_fp8_m1

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace {

using dev_bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf_to_f(dev_bf16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ dev_bf16 f_to_bf(float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ __half2 e4m3x2_to_half2(uint16_t raw2) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
  return __half2(h);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ int pack4_s8(float a, float b, float c, float d,
                                        float inv_sc) {
  const uint32_t q0 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * inv_sc)))));
  const uint32_t q1 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * inv_sc)))));
  const uint32_t q2 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * inv_sc)))));
  const uint32_t q3 = static_cast<uint8_t>(
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * inv_sc)))));
  return static_cast<int>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}

__device__ __forceinline__ float dot16_h2_fp8(const __half2* __restrict__ x8,
                                              uint4 vw_fp8) {
  __half2 a0 = __hmul2(x8[0], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x & 0xFFFFu)));
  __half2 a1 = __hmul2(x8[1], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x >> 16)));
  a0 = __hfma2(x8[2], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y & 0xFFFFu)), a0);
  a1 = __hfma2(x8[3], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y >> 16)), a1);
  a0 = __hfma2(x8[4], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.z & 0xFFFFu)), a0);
  a1 = __hfma2(x8[5], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.z >> 16)), a1);
  a0 = __hfma2(x8[6], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.w & 0xFFFFu)), a0);
  a1 = __hfma2(x8[7], e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.w >> 16)), a1);
  const float2 f0 = __half22float2(__hadd2(a0, a1));
  return f0.x + f0.y;
}

}  // namespace

extern "C" __global__ void inkling2_fused_qkv_gate_rel_sink_m1(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const dev_bf16* __restrict__ wq,
    const dev_bf16* __restrict__ wk, const dev_bf16* __restrict__ wv,
    const dev_bf16* __restrict__ wgate, const dev_bf16* __restrict__ wrel,
    const dev_bf16* __restrict__ wsink,
    const dev_bf16* __restrict__ k_sconv_proj,
    const dev_bf16* __restrict__ v_sconv_proj, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out,
    dev_bf16* __restrict__ sink_out, dev_bf16* __restrict__ dyn_wk_out,
    dev_bf16* __restrict__ dyn_wv_out, int total_rows) {
  constexpr int kH = 2304;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 4 + warp_id;
  if (g_row >= total_rows) return;

  const dev_bf16* x_ptr;
  const dev_bf16* w_row;
  dev_bf16* out_ptr;
  int r;
  if (g_row < 3072) {
    r = g_row;
    x_ptr = q_in;
    w_row = wq + static_cast<size_t>(r) * kH;
    out_ptr = q_out + r;
  } else if (g_row < 4096) {
    r = g_row - 3072;
    x_ptr = k_in;
    w_row = wk + static_cast<size_t>(r) * kH;
    out_ptr = k_out + r;
  } else if (g_row < 5120) {
    r = g_row - 4096;
    x_ptr = v_in;
    w_row = wv + static_cast<size_t>(r) * kH;
    out_ptr = v_out + r;
  } else if (g_row < 8192) {
    r = g_row - 5120;
    x_ptr = q_in;
    w_row = wgate + static_cast<size_t>(r) * kH;
    out_ptr = gate_out + r;
  } else if (g_row < 8576) {
    r = g_row - 8192;
    x_ptr = q_in;
    w_row = wrel + static_cast<size_t>(r) * kH;
    out_ptr = rel_out + r;
  } else if (g_row < 8600) {
    r = g_row - 8576;
    x_ptr = q_in;
    w_row = wsink + static_cast<size_t>(r) * kH;
    out_ptr = sink_out + r;
  } else if (g_row < 8632) {
    r = g_row - 8600;
    x_ptr = k_in;
    w_row = k_sconv_proj + static_cast<size_t>(r) * kH;
    out_ptr = dyn_wk_out + r;
  } else {
    r = g_row - 8632;
    x_ptr = v_in;
    w_row = v_sconv_proj + static_cast<size_t>(r) * kH;
    out_ptr = dyn_wv_out + r;
  }

  const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
  const uint4* wv_p = reinterpret_cast<const uint4*>(w_row);
  float acc = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int i = lane + iter * 32;
    const uint4 vx = xv[i];
    const uint4 vw = __ldcs(wv_p + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) *out_ptr = f_to_bf(acc);
}

// SM90 Native W8A8 __dp4a Fused QKV+Gate+Rel (+BF16 sink/dyn_sconv) GEMV (m == 1).
// Grid: (total_rows + 15) / 16 blocks x 256 threads (16 half-warps = 16 rows/block, 16 lanes/row).
extern "C" __global__ void inkling2_fused_qkv_gate_rel_sink_fp8_m1(
    const dev_bf16* __restrict__ q_in, const dev_bf16* __restrict__ k_in,
    const dev_bf16* __restrict__ v_in, const uint8_t* __restrict__ wq,
    const float* __restrict__ sq, const uint8_t* __restrict__ wk,
    const float* __restrict__ sk, const uint8_t* __restrict__ wv,
    const float* __restrict__ sv, const uint8_t* __restrict__ wgate,
    const float* __restrict__ sgate, const uint8_t* __restrict__ wrel,
    const float* __restrict__ srel, const dev_bf16* __restrict__ wsink,
    const dev_bf16* __restrict__ k_sconv_proj,
    const dev_bf16* __restrict__ v_sconv_proj, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    dev_bf16* __restrict__ gate_out, dev_bf16* __restrict__ rel_out,
    dev_bf16* __restrict__ sink_out, dev_bf16* __restrict__ dyn_wk_out,
    dev_bf16* __restrict__ dyn_wv_out, int total_rows) {
  constexpr int kH = 2304;
  const int tid = threadIdx.x;  // 0..255
  const int hw = tid >> 4;      // 0..15 (16 rows/block)
  const int hlane = tid & 15;   // 0..15 (16 lanes/row -> 256B coalesced LDG.128)

  // P4 decode-only fast attention-sink tail; must stay identical to the
  // inline production kernel so the hot-reload cross-kernel compare is exact.
  // gridDim guard keeps a 538-block older-host launch on the legacy tail.
  if (total_rows == 8600 && gridDim.x >= 539 && blockIdx.x >= 536 &&
      blockIdx.x < 539) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rr = (blockIdx.x - 536) * 8 + warp;  // sink index 0..23
    if (rr < 24) {
      const uint4* xv = reinterpret_cast<const uint4*>(q_in);
      const uint4* wp = reinterpret_cast<const uint4*>(
          wsink + static_cast<size_t>(rr) * kH);
      float acc = 0.0f;
#pragma unroll
      for (int iter = 0; iter < 9; ++iter) {
        const int i = lane + iter * 32;
        const uint4 vx = __ldg(xv + i);
        const uint4 vw = __ldcs(wp + i);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fx = __bfloat1622float2(bx[j]);
          const float2 fw = __bfloat1622float2(bw[j]);
          acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) sink_out[rr] = f_to_bf(acc);
    }
    return;
  }

  const int g_row0 = blockIdx.x * 16;
  const int g_row = g_row0 + hw;

  if (g_row0 >= 8576) {
    if (g_row >= total_rows) return;
    const dev_bf16* x_ptr;
    const dev_bf16* w_row;
    dev_bf16* out_ptr;
    int r;
    if (g_row < 8600) {
      r = g_row - 8576; x_ptr = q_in;
      w_row = wsink + static_cast<size_t>(r) * kH; out_ptr = sink_out + r;
    } else if (g_row < 8632) {
      r = g_row - 8600; x_ptr = k_in;
      w_row = k_sconv_proj + static_cast<size_t>(r) * kH; out_ptr = dyn_wk_out + r;
    } else {
      r = g_row - 8632; x_ptr = v_in;
      w_row = v_sconv_proj + static_cast<size_t>(r) * kH; out_ptr = dyn_wv_out + r;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    const uint4* wv_p = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
#pragma unroll 4
    for (int iter = 0; iter < 18; ++iter) {
      const int i = hlane + iter * 16;
      const uint4 vx = __ldg(xv + i);
      const uint4 vw = __ldcs(wv_p + i);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(bx[j]);
        const float2 fw = __bfloat1622float2(bw[j]);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (hlane == 0) *out_ptr = f_to_bf(acc);
    return;
  }

  const dev_bf16* x_ptr;
  const uint8_t* w_base;
  const float* s_base;
  dev_bf16* out_base;
  int r;
  if (g_row0 < 3072) {
    x_ptr = q_in; w_base = wq; s_base = sq; out_base = q_out; r = g_row;
  } else if (g_row0 < 4096) {
    x_ptr = k_in; w_base = wk; s_base = sk; out_base = k_out; r = g_row - 3072;
  } else if (g_row0 < 5120) {
    x_ptr = v_in; w_base = wv; s_base = sv; out_base = v_out; r = g_row - 4096;
  } else if (g_row0 < 8192) {
    x_ptr = q_in; w_base = wgate; s_base = sgate; out_base = gate_out; r = g_row - 5120;
  } else {
    x_ptr = q_in; w_base = wrel; s_base = srel; out_base = rel_out; r = g_row - 8192;
  }

  __shared__ int s_xq[4][144];
  __shared__ float s_xsc[9];
  if (tid < 144) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (hlane == 0) s_xsc[hw] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const uint4* wv_p =
      reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(r) * kH);
  float acc = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 9; ++iter) {
    const int i = hlane + iter * 16;  // 0..143
    const uint4 vw = __ldcs(wv_p + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[iter], acc);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
  }
  if (hlane == 0) out_base[r] = f_to_bf(acc * s_base[r]);
}

extern "C" __global__ void inkling2_fused_wo_sconv_res_m1(
    const dev_bf16* __restrict__ gated_attn_out,
    const dev_bf16* __restrict__ wo, const dev_bf16* __restrict__ attn_sconv,
    float* __restrict__ conv_attn, const dev_bf16* __restrict__ h_cur,
    float* __restrict__ residual_f32, dev_bf16* __restrict__ bs_dst) {
  constexpr int kQWidth = 3072;
  constexpr int kH = 2304;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_r = warp_id >> 1;
  const int k_half = warp_id & 1;
  const int d = blockIdx.x * 4 + local_r;
  if (d >= kH) return;

  const uint4* xv = reinterpret_cast<const uint4*>(gated_attn_out);
  const uint4* wv =
      reinterpret_cast<const uint4*>(wo + static_cast<size_t>(d) * kQWidth);
  float acc = 0.0f;
  const int iter_start = k_half * 6;
#pragma unroll
  for (int iter = 0; iter < 6; ++iter) {
    const int i = lane + (iter_start + iter) * 32;
    const uint4 vx = xv[i];
    const uint4 vw = __ldcs(wv + i);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(bx[j]);
      const float2 fw = __bfloat1622float2(bw[j]);
      acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
  }
  acc = warp_sum(acc);
  __shared__ float s_part[4][2];
  if (lane == 0) s_part[local_r][k_half] = acc;
  __syncthreads();
  if (k_half == 0 && lane == 0) {
    const float cur = bf_to_f(f_to_bf(s_part[local_r][0] + s_part[local_r][1]));
    const uint2 wpack = reinterpret_cast<const uint2*>(attn_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_attn)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_attn)[d] =
        make_float4(st.y, st.z, st.w, cur);
    if (bs_dst != nullptr) {
      residual_f32[d] = sc_out;
      bs_dst[d] = h_cur[d];
    } else {
      residual_f32[d] = bf_to_f(h_cur[d]) + sc_out;
    }
  }
}

// SM90 Native W8A8 __dp4a 92%-Occupancy Fused Wo + attn_sconv + residual (m == 1).
// Grid: 576 blocks x 256 threads (4 rows/block x 2 Split-K warps/row = 59 warps/SM!).
extern "C" __global__ void inkling2_fused_wo_sconv_res_fp8_m1(
    const dev_bf16* __restrict__ gated_attn_out,
    const uint8_t* __restrict__ wo_s8, const float* __restrict__ wo_scale,
    const dev_bf16* __restrict__ attn_sconv, float* __restrict__ conv_attn,
    const dev_bf16* __restrict__ h_cur, float* __restrict__ residual_f32,
    dev_bf16* __restrict__ bs_dst) {
  constexpr int kQWidth = 3072;
  constexpr int kH = 2304;

  __shared__ int s_xq[4][192];
  __shared__ float s_xsc[12];
  __shared__ float s_part[4][2];
  const int tid = threadIdx.x;
  if (tid < 192) {
    const int g = tid >> 4;
    const int gl = tid & 15;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(gated_attn_out);
    const uint4 v0 = x_u4[tid * 2];
    const uint4 v1 = x_u4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                             fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                                   fmaxf(fabsf(f5.x), fabsf(f5.y))),
                             fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                                   fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    const unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    if (gl == 0) s_xsc[g] = sc;
    s_xq[0][tid] = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv_sc);
    s_xq[1][tid] = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv_sc);
    s_xq[2][tid] = pack4_s8(f4.x, f4.y, f5.x, f5.y, inv_sc);
    s_xq[3][tid] = pack4_s8(f6.x, f6.y, f7.x, f7.y, inv_sc);
  }
  __syncthreads();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int local_r = warp_id >> 1;
  const int k_half = warp_id & 1;
  const int d = blockIdx.x * 4 + local_r;
  if (d >= kH) return;

  const uint4* wv =
      reinterpret_cast<const uint4*>(wo_s8 + static_cast<size_t>(d) * kQWidth);
  float acc = 0.0f;
  const int iter_start = k_half * 3;
#pragma unroll
  for (int iter = 0; iter < 3; ++iter) {
    const int i = lane + (iter_start + iter) * 32;  // 0..191
    const uint4 vw = __ldcs(wv + i);
    int idot = __dp4a(s_xq[0][i], static_cast<int>(vw.x), 0);
    idot = __dp4a(s_xq[1][i], static_cast<int>(vw.y), idot);
    idot = __dp4a(s_xq[2][i], static_cast<int>(vw.z), idot);
    idot = __dp4a(s_xq[3][i], static_cast<int>(vw.w), idot);
    acc = fmaf(static_cast<float>(idot), s_xsc[i >> 4], acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) s_part[local_r][k_half] = acc;
  __syncthreads();
  if (k_half == 0 && lane == 0) {
    const float cur = bf_to_f(
        f_to_bf((s_part[local_r][0] + s_part[local_r][1]) * wo_scale[d]));
    const uint2 wpack = reinterpret_cast<const uint2*>(attn_sconv)[d];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wpack);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    float4 st = reinterpret_cast<const float4*>(conv_attn)[d];
    const float conv =
        w01.x * st.y + w01.y * st.z + w23.x * st.w + w23.y * cur;
    const float sc_out = bf_to_f(f_to_bf((conv + cur) * rsqrtf(5.0f)));
    reinterpret_cast<float4*>(conv_attn)[d] =
        make_float4(st.y, st.z, st.w, cur);
    if (bs_dst != nullptr) {
      residual_f32[d] = sc_out;
      bs_dst[d] = h_cur[d];
    } else {
      residual_f32[d] = bf_to_f(h_cur[d]) + sc_out;
    }
  }
}

extern "C" __global__ void inkling2_unembed_softcap_m1(
    const dev_bf16* __restrict__ h, const dev_bf16* __restrict__ w,
    float* __restrict__ logits_out, float* __restrict__ part_val,
    int* __restrict__ part_idx, int H, int V, float cap) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int vec_n = H >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(h);

  float best_v = -FLT_MAX;
  int best_i = 0;

  const int stride = gridDim.x * nwarps;
  for (int row = blockIdx.x * nwarps + warp_id; row < V; row += stride) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * H);
    float acc = 0.0f;
    for (int i = lane; i < vec_n; i += 32) {
      const uint4 vx = xv[i];
      const uint4 vw = __ldcs(wv + i);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(bx[j]);
        const float2 fw = __bfloat1622float2(bw[j]);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      if (logits_out != nullptr) {
        const float val = tanhf(acc / cap) * cap;
        logits_out[row] = val;
        if (val > best_v || (val == best_v && row < best_i)) {
          best_v = val;
          best_i = row;
        }
      } else {
        if (acc > best_v || (acc == best_v && row < best_i)) {
          best_v = acc;
          best_i = row;
        }
      }
    }
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp_id] = best_v;
    si[warp_id] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
    for (int w_i = 1; w_i < nwarps; ++w_i) {
      if (sv[w_i] > bv || (sv[w_i] == bv && si[w_i] < bi)) {
        bv = sv[w_i];
        bi = si[w_i];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}

extern "C" __global__ void inkling2_unembed_softcap_fp8_m1(
    const dev_bf16* __restrict__ h, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale, float* __restrict__ logits_out,
    float* __restrict__ part_val, int* __restrict__ part_idx, int H, int V,
    float cap) {
  __shared__ __half2 s_x[1152];
  const int h2 = H >> 1;
  for (int i = threadIdx.x; i < h2; i += blockDim.x) {
    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(h)[i];
    const float2 f2 = __bfloat1622float2(b2);
    s_x[i] = __floats2half2_rn(f2.x * 0.015625f, f2.y * 0.015625f);
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int vec16 = H >> 4;

  float best_v = -FLT_MAX;
  int best_i = 0;

  const int stride = gridDim.x * nwarps;
  for (int row = blockIdx.x * nwarps + warp_id; row < V; row += stride) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * H);
    float acc = 0.0f;
    for (int i = lane; i < vec16; i += 32) {
      acc += dot16_h2_fp8(s_x + (i << 3), __ldcs(wv + i));
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float scaled = acc * (w_scale[row] * 64.0f);
      if (logits_out != nullptr) {
        const float val = tanhf(scaled / cap) * cap;
        logits_out[row] = val;
        if (val > best_v || (val == best_v && row < best_i)) {
          best_v = val;
          best_i = row;
        }
      } else {
        if (scaled > best_v || (scaled == best_v && row < best_i)) {
          best_v = scaled;
          best_i = row;
        }
      }
    }
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp_id] = best_v;
    si[warp_id] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
    for (int w_i = 1; w_i < nwarps; ++w_i) {
      if (sv[w_i] > bv || (sv[w_i] == bv && si[w_i] < bi)) {
        bv = sv[w_i];
        bi = si[w_i];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}
