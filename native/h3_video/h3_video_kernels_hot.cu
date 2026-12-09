// SPDX-License-Identifier: Apache-2.0
//
// Standalone P3b hot-swappable CUDA kernel pack for MiniMax-H3 Video+Audio
// (3-modality H3VideoDiT + 3D VideoVAE).
//
// Compile to .cubin in < 2 seconds (no engine rebuild, zero weight reload):
//   nvcc --cubin -arch=sm_90a -O3 \
//        -Inative/h3_video -Inative/h3 \
//        native/h3_video/h3_video_kernels_hot.cu -o h3_video_hot.cubin
//
// ABI contract (extern "C" signatures MUST match native/h3_video/video_kernels.cu):
//   - h3v_hot_adaln_gemv_fp8_w8a16
//   - h3v_hot_adaln_gemv_fp8_w8a16_t1
//   - h3v_hot_rms_norm_adaln_quant_fp8_vec128
//   - h3v_hot_gated_res_rms_norm_adaln_quant_fp8_vec128
//   - h3v_hot_swiglu_quant_fp8_vec128_bf16
//   - h3v_hot_bias_swiglu_quant_fp8_vec128_bf16
//   - h3v_hot_split_qkv_norm_rope_vec_bf16
//   - h3v_hot_vae_bias_scale_res_rms_norm_to_fp8_vec128

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

using Bf16 = __nv_bfloat16;
using Fp8 = __nv_fp8_e4m3;

constexpr float kFp8E4M3Max = 448.0f;

__device__ float block_sum(float v) {
  __shared__ float warp_sums[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

__device__ __forceinline__ float2 v_bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ __half2 v_fp8x2_to_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

template <int kBatchT>
__device__ __forceinline__ void adaln_gemv_fp8_w8a16_2688_impl(
    const Fp8* __restrict__ w_fp8, const float* __restrict__ row_scales,
    const Bf16* __restrict__ bias, const Bf16* __restrict__ x,
    Bf16* __restrict__ out, int n_out) {
  constexpr int k = 2688;
  constexpr int k4 = k / 4;  // 672 = 21 * 32
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float x0_f[21][4];
  float x1_f[21][4];
  float max0 = 0.0f;
  float max1 = 0.0f;
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    const int base = (s * 32 + lane) * 4;
    const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(x + base));
    const float2 p0 = v_bf16x2_to_f32x2_fast(r0.x);
    const float2 p1 = v_bf16x2_to_f32x2_fast(r0.y);
    x0_f[s][0] = p0.x;
    x0_f[s][1] = p0.y;
    x0_f[s][2] = p1.x;
    x0_f[s][3] = p1.y;
    max0 = fmaxf(max0, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                             fmaxf(fabsf(p1.x), fabsf(p1.y))));
    if constexpr (kBatchT == 2) {
      const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(x + k + base));
      const float2 q0 = v_bf16x2_to_f32x2_fast(r1.x);
      const float2 q1 = v_bf16x2_to_f32x2_fast(r1.y);
      x1_f[s][0] = q0.x;
      x1_f[s][1] = q0.y;
      x1_f[s][2] = q1.x;
      x1_f[s][3] = q1.y;
      max1 = fmaxf(max1, fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)),
                               fmaxf(fabsf(q1.x), fabsf(q1.y))));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, off));
    if constexpr (kBatchT == 2) {
      max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, off));
    }
  }
  const float x_scale0 = (max0 > 0.0f) ? max0 : 1.0f;
  const float inv_x0 = (max0 > 0.0f) ? (1.0f / max0) : 0.0f;
  const float x_scale1 = (kBatchT == 2 && max1 > 0.0f) ? max1 : 1.0f;
  const float inv_x1 = (kBatchT == 2 && max1 > 0.0f) ? (1.0f / max1) : 0.0f;

  __half2 rx0_a[21], rx0_b[21];
  __half2 rx1_a[21], rx1_b[21];
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    rx0_a[s] = __floats2half2_rn(x0_f[s][0] * inv_x0, x0_f[s][1] * inv_x0);
    rx0_b[s] = __floats2half2_rn(x0_f[s][2] * inv_x0, x0_f[s][3] * inv_x0);
    if constexpr (kBatchT == 2) {
      rx1_a[s] = __floats2half2_rn(x1_f[s][0] * inv_x1, x1_f[s][1] * inv_x1);
      rx1_b[s] = __floats2half2_rn(x1_f[s][2] * inv_x1, x1_f[s][3] * inv_x1);
    }
  }

  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w_fp8);
  const int row0 = (blockIdx.x * 8 + wid) * 2;
  const int stride = gridDim.x * 16;
  for (int row = row0; row < n_out; row += stride) {
    const bool has_r1 = (row + 1 < n_out);
    const uint32_t* wr0 = w4 + static_cast<size_t>(row) * k4;
    const uint32_t* wr1 =
        has_r1 ? (w4 + static_cast<size_t>(row + 1) * k4) : wr0;

    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
    __half2 h00 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h10 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h11 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 21; ++s) {
      const uint32_t wu0 = __ldcs(wr0 + s * 32 + lane);
      const uint32_t wu1 = __ldcs(wr1 + s * 32 + lane);
      const __half2 w0a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu0 & 0xFFFFu));
      const __half2 w0b = v_fp8x2_to_half2(static_cast<uint16_t>(wu0 >> 16));
      const __half2 w1a =
          v_fp8x2_to_half2(static_cast<uint16_t>(wu1 & 0xFFFFu));
      const __half2 w1b = v_fp8x2_to_half2(static_cast<uint16_t>(wu1 >> 16));
      h00 = __hfma2(w0a, rx0_a[s], h00);
      h00 = __hfma2(w0b, rx0_b[s], h00);
      h10 = __hfma2(w1a, rx0_a[s], h10);
      h10 = __hfma2(w1b, rx0_b[s], h10);
      if constexpr (kBatchT == 2) {
        h01 = __hfma2(w0a, rx1_a[s], h01);
        h01 = __hfma2(w0b, rx1_b[s], h01);
        h11 = __hfma2(w1a, rx1_a[s], h11);
        h11 = __hfma2(w1b, rx1_b[s], h11);
      }
      if ((s & 3) == 3 || s == 20) {
        const float2 f00 = __half22float2(h00);
        const float2 f10 = __half22float2(h10);
        a00 += f00.x + f00.y;
        a10 += f10.x + f10.y;
        h00 = __floats2half2_rn(0.0f, 0.0f);
        h10 = __floats2half2_rn(0.0f, 0.0f);
        if constexpr (kBatchT == 2) {
          const float2 f01 = __half22float2(h01);
          const float2 f11 = __half22float2(h11);
          a01 += f01.x + f01.y;
          a11 += f11.x + f11.y;
          h01 = __floats2half2_rn(0.0f, 0.0f);
          h11 = __floats2half2_rn(0.0f, 0.0f);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a00 += __shfl_down_sync(0xffffffffu, a00, off);
      a10 += __shfl_down_sync(0xffffffffu, a10, off);
      if constexpr (kBatchT == 2) {
        a01 += __shfl_down_sync(0xffffffffu, a01, off);
        a11 += __shfl_down_sync(0xffffffffu, a11, off);
      }
    }
    if (lane == 0) {
      const float sc0 = __ldg(row_scales + row);
      const float bv0 = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      out[row] = __float2bfloat16(fmaf(a00, sc0 * x_scale0, bv0));
      if constexpr (kBatchT == 2) {
        out[static_cast<size_t>(n_out) + row] =
            __float2bfloat16(fmaf(a01, sc0 * x_scale1, bv0));
      }
      if (has_r1) {
        const float sc1 = __ldg(row_scales + row + 1);
        const float bv1 =
            bias ? __bfloat162float(__ldg(bias + row + 1)) : 0.0f;
        out[row + 1] = __float2bfloat16(fmaf(a10, sc1 * x_scale0, bv1));
        if constexpr (kBatchT == 2) {
          out[static_cast<size_t>(n_out) + row + 1] =
              __float2bfloat16(fmaf(a11, sc1 * x_scale1, bv1));
        }
      }
    }
  }
}

template <bool HAS_BIAS>
__device__ __forceinline__ void swiglu_quant_fp8_vec128_impl(
    const uint2* __restrict__ fused, const uint2* __restrict__ bias,
    uint32_t* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int ffn_dim4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_groups = ffn_dim4 >> 5;
  const int g_idx = blockIdx.x * 4 + wid;
  if (g_idx >= rows_pad * num_groups) return;

  const int row = g_idx / num_groups;
  const int g = g_idx % num_groups;
  const int col4 = (g << 5) + lane;
  const size_t dst_off = static_cast<size_t>(row) * ffn_dim4 + col4;

  if (row >= rows) {
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
    dst[dst_off] = 0u;
    return;
  }

  const size_t src_row = static_cast<size_t>(row) * (2 * ffn_dim4);
  const uint2 up_r = __ldg(fused + src_row + col4);
  const uint2 gt_r = __ldg(fused + src_row + ffn_dim4 + col4);
  float2 up0 = v_bf16x2_to_f32x2_fast(up_r.x);
  float2 up1 = v_bf16x2_to_f32x2_fast(up_r.y);
  float2 gt0 = v_bf16x2_to_f32x2_fast(gt_r.x);
  float2 gt1 = v_bf16x2_to_f32x2_fast(gt_r.y);

  if constexpr (HAS_BIAS) {
    const uint2 bu_r = __ldg(bias + col4);
    const uint2 bg_r = __ldg(bias + ffn_dim4 + col4);
    const float2 bu0 = v_bf16x2_to_f32x2_fast(bu_r.x);
    const float2 bu1 = v_bf16x2_to_f32x2_fast(bu_r.y);
    const float2 bg0 = v_bf16x2_to_f32x2_fast(bg_r.x);
    const float2 bg1 = v_bf16x2_to_f32x2_fast(bg_r.y);
    up0.x += bu0.x;
    up0.y += bu0.y;
    up1.x += bu1.x;
    up1.y += bu1.y;
    gt0.x += bg0.x;
    gt0.y += bg0.y;
    gt1.x += bg1.x;
    gt1.y += bg1.y;
  }

  const float v0 = up0.x * (gt0.x / (1.0f + __expf(-gt0.x)));
  const float v1 = up0.y * (gt0.y / (1.0f + __expf(-gt0.y)));
  const float v2 = up1.x * (gt1.x / (1.0f + __expf(-gt1.x)));
  const float v3 = up1.y * (gt1.y / (1.0f + __expf(-gt1.y)));

  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, delta));
  }
  const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
  if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
  const float inv = 1.0f / sc;

  const uint16_t qa = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
  const uint16_t qb = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
  dst[dst_off] = static_cast<uint32_t>(qa) | (static_cast<uint32_t>(qb) << 16);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 2)
    h3v_hot_adaln_gemv_fp8_w8a16(const Fp8* __restrict__ w_fp8,
                                 const float* __restrict__ row_scales,
                                 const Bf16* __restrict__ bias,
                                 const Bf16* __restrict__ x,
                                 Bf16* __restrict__ out, int n_out) {
  adaln_gemv_fp8_w8a16_2688_impl<2>(w_fp8, row_scales, bias, x, out, n_out);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    h3v_hot_adaln_gemv_fp8_w8a16_t1(const Fp8* __restrict__ w_fp8,
                                    const float* __restrict__ row_scales,
                                    const Bf16* __restrict__ bias,
                                    const Bf16* __restrict__ x,
                                    Bf16* __restrict__ out, int n_out) {
  adaln_gemv_fp8_w8a16_2688_impl<1>(w_fp8, row_scales, bias, x, out, n_out);
}

extern "C" __global__ void h3v_hot_rms_norm_adaln_quant_fp8_vec128(
    const __nv_bfloat162* __restrict__ x, const __nv_bfloat162* __restrict__ w,
    const __nv_bfloat162* __restrict__ table, const int* __restrict__ indices,
    __nv_fp8x2_e4m3* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int dim2, int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int num_groups = dim2 >> 6;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  if (row >= rows) {
    const __nv_fp8x2_storage_t z = 0;
    const __nv_fp8x2_e4m3 zv = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&z);
    for (int g = wid; g < num_groups; g += 8) {
      if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
      const size_t base2 =
          (static_cast<size_t>(row) * num_groups + g) * 64 + lane * 2;
      dst[base2] = zv;
      dst[base2 + 1] = zv;
    }
    return;
  }

  const size_t off = static_cast<size_t>(row) * dim2;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim2; i += 256) {
    const float2 v = __bfloat1622float2(x[off + i]);
    sum += v.x * v.x + v.y * v.y;
  }
  const float total = block_sum(sum);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / (2 * dim2) + eps);
  __syncthreads();
  const float ir = inv_rms;

  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim2;
  const __nv_bfloat162* shift_p =
      table + tbase + static_cast<size_t>(shift_c) * dim2;
  const __nv_bfloat162* scale_p =
      table + tbase + static_cast<size_t>(scale_c) * dim2;

  for (int g = wid; g < num_groups; g += 8) {
    const int i0 = g * 64 + lane * 2;
    const int i1 = i0 + 1;

    const float2 v0 = __bfloat1622float2(x[off + i0]);
    const float2 w0 = __bfloat1622float2(w[i0]);
    const float2 sh0 = __bfloat1622float2(shift_p[i0]);
    const float2 sc0 = __bfloat1622float2(scale_p[i0]);
    float2 a;
    a.x = __bfloat162float(__float2bfloat16(v0.x * ir * w0.x)) * (1.0f + sc0.x) +
          sh0.x;
    a.y = __bfloat162float(__float2bfloat16(v0.y * ir * w0.y)) * (1.0f + sc0.y) +
          sh0.y;

    const float2 v1 = __bfloat1622float2(x[off + i1]);
    const float2 w1 = __bfloat1622float2(w[i1]);
    const float2 sh1 = __bfloat1622float2(shift_p[i1]);
    const float2 sc1 = __bfloat1622float2(scale_p[i1]);
    float2 b;
    b.x = __bfloat162float(__float2bfloat16(v1.x * ir * w1.x)) * (1.0f + sc1.x) +
          sh1.x;
    b.y = __bfloat162float(__float2bfloat16(v1.y * ir * w1.y)) * (1.0f + sc1.y) +
          sh1.y;

    float mx =
        fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, delta));
    }
    const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
    const float inv = 1.0f / sc;

    a.x *= inv;
    a.y *= inv;
    b.x *= inv;
    b.y *= inv;
    const __nv_fp8x2_storage_t qa =
        __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t qb =
        __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    const size_t out_base = off + i0;
    dst[out_base] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qa);
    dst[out_base + 1] = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&qb);
  }
}

extern "C" __global__ void __launch_bounds__(256, 4)
    h3v_hot_gated_res_rms_norm_adaln_quant_fp8_vec128(
        uint2* __restrict__ x, const uint2* __restrict__ branch,
        const uint2* __restrict__ prev_table, int gate_c,
        const uint2* __restrict__ next_w, const uint2* __restrict__ next_table,
        int shift_c, int scale_c, const int* __restrict__ indices,
        uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
        int rows_pad, int dim, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = dim >> 7;
  const int dim4 = dim >> 2;

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * dim4;
    for (int bk = wid; bk < kb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * dim4;
  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim4;
  const uint2* gate_p = prev_table + tbase + static_cast<size_t>(gate_c) * dim4;
  const uint2* shift_p =
      next_table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p =
      next_table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* br_row = branch + row_off;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    const uint2 br = br_row[c4];
    const uint2 gr = __ldg(gate_p + c4);
    const float2 x0 = v_bf16x2_to_f32x2_fast(xr.x);
    const float2 x1 = v_bf16x2_to_f32x2_fast(xr.y);
    const float2 b0 = v_bf16x2_to_f32x2_fast(br.x);
    const float2 b1 = v_bf16x2_to_f32x2_fast(br.y);
    const float2 g0 = v_bf16x2_to_f32x2_fast(gr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(gr.y);
    const __nv_bfloat162 n0 =
        __floats2bfloat162_rn(fmaf(g0.x, b0.x, x0.x), fmaf(g0.y, b0.y, x0.y));
    const __nv_bfloat162 n1 =
        __floats2bfloat162_rn(fmaf(g1.x, b1.x, x1.x), fmaf(g1.y, b1.y, x1.y));
    uint2 upd;
    upd.x = *reinterpret_cast<const uint32_t*>(&n0);
    upd.y = *reinterpret_cast<const uint32_t*>(&n1);
    x_row[c4] = upd;
    const float2 f0 = __bfloat1622float2(n0);
    const float2 f1 = __bfloat1622float2(n1);
    reg[r][0] = f0.x;
    reg[r][1] = f0.y;
    reg[r][2] = f1.x;
    reg[r][3] = f1.y;
    sum = fmaf(f0.x, f0.x,
               fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(next_w + c4);
    const uint2 shr = __ldg(shift_p + c4);
    const uint2 scr = __ldg(scale_p + c4);
    const float2 g0 = v_bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = v_bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = v_bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = v_bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = v_bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = v_bf16x2_to_f32x2_fast(scr.y);

    const float m0 =
        __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 =
        __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 =
        __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 =
        __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

extern "C" __global__ void h3v_hot_swiglu_quant_fp8_vec128_bf16(
    const uint2* __restrict__ fused, uint32_t* __restrict__ dst,
    float* __restrict__ scales_out, int rows, int rows_pad, int ffn_dim4) {
  swiglu_quant_fp8_vec128_impl<false>(fused, nullptr, dst, scales_out, rows,
                                      rows_pad, ffn_dim4);
}

extern "C" __global__ void h3v_hot_bias_swiglu_quant_fp8_vec128_bf16(
    const uint2* __restrict__ fused, const uint2* __restrict__ bias,
    uint32_t* __restrict__ dst, float* __restrict__ scales_out, int rows,
    int rows_pad, int ffn_dim4) {
  swiglu_quant_fp8_vec128_impl<true>(fused, bias, dst, scales_out, rows,
                                     rows_pad, ffn_dim4);
}

extern "C" __global__ void h3v_hot_split_qkv_norm_rope_vec_bf16(
    const uint2* __restrict__ qkv, uint2* __restrict__ q, uint2* __restrict__ k,
    uint2* __restrict__ v, const uint2* __restrict__ norm_q,
    const uint2* __restrict__ norm_k, const float4* __restrict__ cos4,
    const float4* __restrict__ sin4, int rows, int heads, float eps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int item = blockIdx.x * 4 + wid;
  const int total_heads = rows * heads;
  if (item >= 3 * total_heads) return;

  const int inner4 = heads * 32;
  const int which = item / total_heads;
  const int rh = item % total_heads;
  const int row = rh / heads;
  const int h = rh % heads;
  const uint2* src4 = qkv + static_cast<size_t>(row) * (3 * inner4) +
                      static_cast<size_t>(which) * inner4 + h * 32;

  if (which == 2) {
    v[static_cast<size_t>(rh) * 32 + lane] = __ldg(src4 + lane);
    return;
  }

  const uint2 raw = __ldg(src4 + lane);
  const uint2 wraw = __ldg((which == 0 ? norm_q : norm_k) + lane);
  const float2 f0 = v_bf16x2_to_f32x2_fast(raw.x);
  const float2 f1 = v_bf16x2_to_f32x2_fast(raw.y);
  const float2 w0 = v_bf16x2_to_f32x2_fast(wraw.x);
  const float2 w1 = v_bf16x2_to_f32x2_fast(wraw.y);

  float sum = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  const float inv = rsqrtf(sum * (1.0f / 128.0f) + eps);

  float v0 = __bfloat162float(__float2bfloat16(f0.x * inv * w0.x));
  float v1 = __bfloat162float(__float2bfloat16(f0.y * inv * w0.y));
  float v2 = __bfloat162float(__float2bfloat16(f1.x * inv * w1.x));
  float v3 = __bfloat162float(__float2bfloat16(f1.y * inv * w1.y));

  const int partner =
      (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
  const float p0 = __shfl_sync(0xffffffffu, v0, partner);
  const float p1 = __shfl_sync(0xffffffffu, v1, partner);
  const float p2 = __shfl_sync(0xffffffffu, v2, partner);
  const float p3 = __shfl_sync(0xffffffffu, v3, partner);

  if (lane < 24) {
    const size_t r4 = static_cast<size_t>(row) * 24 + lane;
    const float4 cv = __ldg(cos4 + r4);
    const float4 sv = __ldg(sin4 + r4);
    const float sign = (lane < 12) ? -1.0f : 1.0f;
    v0 = fmaf(sign * p0, sv.x, v0 * cv.x);
    v1 = fmaf(sign * p1, sv.y, v1 * cv.y);
    v2 = fmaf(sign * p2, sv.z, v2 * cv.z);
    v3 = fmaf(sign * p3, sv.w, v3 * cv.w);
  }

  const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
  uint2 out_u2;
  out_u2.x = *reinterpret_cast<const uint32_t*>(&o0);
  out_u2.y = *reinterpret_cast<const uint32_t*>(&o1);
  uint2* dst = (which == 0 ? q : k) + static_cast<size_t>(rh) * 32;
  dst[lane] = out_u2;
}

extern "C" __global__ void __launch_bounds__(256, 4)
    h3v_hot_vae_bias_scale_res_rms_norm_to_fp8_vec128(
        float4* __restrict__ residual, const uint2* __restrict__ branch,
        const uint2* __restrict__ bias, const float4* __restrict__ scale,
        const float4* __restrict__ norm_w, uint32_t* __restrict__ fp8_out,
        float* __restrict__ scales_out, int rows, int rows_pad, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int kKb = 16;
  constexpr int kDim4 = 512;

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * kDim4;
    for (int bk = wid; bk < kKb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0)
        scales_out[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * kDim4;
  float4* res_r = residual + row_off;
  const uint2* br_r = branch + row_off;

  float4 reg[2];
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int bk = wid + it * 8;
    const int c4 = (bk << 5) + lane;
    float4 r = res_r[c4];
    const uint2 br = br_r[c4];
    const uint2 bi = __ldg(bias + c4);
    const float4 sc = __ldg(scale + c4);
    const float2 b0 = v_bf16x2_to_f32x2_fast(br.x);
    const float2 b1 = v_bf16x2_to_f32x2_fast(br.y);
    const float2 i0 = v_bf16x2_to_f32x2_fast(bi.x);
    const float2 i1 = v_bf16x2_to_f32x2_fast(bi.y);
    r.x = fmaf(b0.x + i0.x, sc.x, r.x);
    r.y = fmaf(b0.y + i0.y, sc.y, r.y);
    r.z = fmaf(b1.x + i1.x, sc.z, r.z);
    r.w = fmaf(b1.y + i1.y, sc.w, r.w);
    res_r[c4] = r;
    reg[it] = r;
    sum = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sum))));
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int bk = wid + it * 8;
    const int c4 = (bk << 5) + lane;
    const float4 nw = __ldg(norm_w + c4);
    const float y0 = reg[it].x * inv_rms * nw.x;
    const float y1 = reg[it].y * inv_rms * nw.y;
    const float y2 = reg[it].z * inv_rms * nw.z;
    const float y3 = reg[it].w * inv_rms * nw.w;

    float mx =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
    const float inv = 1.0f / sc;
    if (lane == 0) scales_out[static_cast<size_t>(bk) * rows_pad + row] = sc;
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    fp8_out[row_off + c4] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}
