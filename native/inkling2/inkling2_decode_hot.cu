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

__device__ __forceinline__ float dot8_bf16_fp8(uint4 vx, uint2 vw_fp8) {
  const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
  const float2 x0 = __bfloat1622float2(bx[0]);
  const float2 x1 = __bfloat1622float2(bx[1]);
  const float2 x2 = __bfloat1622float2(bx[2]);
  const float2 x3 = __bfloat1622float2(bx[3]);
  const float2 w0 = __half22float2(
      e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x & 0xFFFFu)));
  const float2 w1 = __half22float2(
      e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.x >> 16)));
  const float2 w2 = __half22float2(
      e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y & 0xFFFFu)));
  const float2 w3 = __half22float2(
      e4m3x2_to_half2(static_cast<uint16_t>(vw_fp8.y >> 16)));
  float s = fmaf(x0.x, w0.x, x0.y * w0.y);
  s = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, s));
  s = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, s));
  s = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, s));
  return s;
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
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 4 + warp_id;
  if (g_row >= total_rows) return;

  if (g_row >= 8576) {
    const dev_bf16* x_ptr;
    const dev_bf16* w_row;
    dev_bf16* out_ptr;
    int r;
    if (g_row < 8600) {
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
        acc += fx.x * fw.x + fx.y * fw.y;
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) *out_ptr = f_to_bf(acc);
    return;
  }

  const dev_bf16* x_ptr;
  const uint8_t* w_row;
  float row_scale;
  dev_bf16* out_ptr;
  int r;
  if (g_row < 3072) {
    r = g_row;
    x_ptr = q_in;
    w_row = wq + static_cast<size_t>(r) * kH;
    row_scale = sq[r];
    out_ptr = q_out + r;
  } else if (g_row < 4096) {
    r = g_row - 3072;
    x_ptr = k_in;
    w_row = wk + static_cast<size_t>(r) * kH;
    row_scale = sk[r];
    out_ptr = k_out + r;
  } else if (g_row < 5120) {
    r = g_row - 4096;
    x_ptr = v_in;
    w_row = wv + static_cast<size_t>(r) * kH;
    row_scale = sv[r];
    out_ptr = v_out + r;
  } else if (g_row < 8192) {
    r = g_row - 5120;
    x_ptr = q_in;
    w_row = wgate + static_cast<size_t>(r) * kH;
    row_scale = sgate[r];
    out_ptr = gate_out + r;
  } else {
    r = g_row - 8192;
    x_ptr = q_in;
    w_row = wrel + static_cast<size_t>(r) * kH;
    row_scale = srel[r];
    out_ptr = rel_out + r;
  }

  const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
  const uint2* wv_p = reinterpret_cast<const uint2*>(w_row);
  float acc = 0.0f;
#pragma unroll 3
  for (int iter = 0; iter < 9; ++iter) {
    const int i = lane + iter * 32;
    acc += dot8_bf16_fp8(__ldg(xv + i), __ldcs(wv_p + i));
  }
  acc = warp_sum(acc);
  if (lane == 0) *out_ptr = f_to_bf(acc * row_scale);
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

extern "C" __global__ void inkling2_fused_wo_sconv_res_fp8_m1(
    const dev_bf16* __restrict__ gated_attn_out,
    const uint8_t* __restrict__ wo_fp8, const float* __restrict__ wo_scale,
    const dev_bf16* __restrict__ attn_sconv, float* __restrict__ conv_attn,
    const dev_bf16* __restrict__ h_cur, float* __restrict__ residual_f32,
    dev_bf16* __restrict__ bs_dst) {
  constexpr int kQWidth = 3072;
  constexpr int kH = 2304;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_r = warp_id >> 1;
  const int k_half = warp_id & 1;
  const int d = blockIdx.x * 4 + local_r;
  if (d >= kH) return;

  const uint4* xv = reinterpret_cast<const uint4*>(gated_attn_out);
  const uint2* wv =
      reinterpret_cast<const uint2*>(wo_fp8 + static_cast<size_t>(d) * kQWidth);
  float acc = 0.0f;
  const int iter_start = k_half * 6;
#pragma unroll
  for (int iter = 0; iter < 6; ++iter) {
    const int i = lane + (iter_start + iter) * 32;
    acc += dot8_bf16_fp8(__ldg(xv + i), __ldcs(wv + i));
  }
  acc = warp_sum(acc);
  __shared__ float s_part[4][2];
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
