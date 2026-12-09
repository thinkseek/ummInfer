// SPDX-License-Identifier: Apache-2.0
//
// Standalone P3b hot-swappable CUDA kernel pack for MiniMax-H3-Image (H3DiT).
//
// Compile to .cubin in < 2 seconds (no engine rebuild, zero weight reload):
//   nvcc --cubin -arch=sm_90a -O3 -I<repo>/native/h3 \
//        native/h3/h3_kernels_hot.cu -o h3_hot.cubin
//
// ABI contract (extern "C" signatures MUST match native/h3/kernels.cu dispatch):
//   - h3_hot_adaln_gemv_fp8_w8a16_2688
//   - h3_hot_rms_norm_adaln_to_fp8_blk128
//   - h3_hot_gated_residual_rms_norm_adaln_to_fp8_blk128
//   - h3_hot_swiglu_fused_to_fp8_blk128

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace {

using Bf16 = __nv_bfloat16;
using Fp8 = __nv_fp8_e4m3;

constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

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

__device__ float block_max(float v) {
  __shared__ float warp_maxs[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  if (lane == 0) warp_maxs[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_maxs[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

template <bool kHasGatedRes>
__device__ __forceinline__ void rms_norm_adaln_to_fp8_blk128_impl(
    uint2* __restrict__ x, const uint2* __restrict__ branch,
    const uint2* __restrict__ w, const uint2* __restrict__ gate_table,
    const uint2* __restrict__ table, const int* __restrict__ indices,
    uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
    int rows_pad, int dim, int gate_c, int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;   // 0..7
  const int lane = threadIdx.x & 31;  // 0..31 (4 elements/lane = 128/warp!)
  const int kb = dim >> 7;            // 42 for dim=5376
  const int dim4 = dim >> 2;          // 1344 uint2s/row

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
  const uint2* gate_p =
      kHasGatedRes ? (gate_table + tbase + static_cast<size_t>(gate_c) * dim4)
                   : nullptr;
  const uint2* shift_p = table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p = table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  const uint2* br_row = kHasGatedRes ? (branch + row_off) : nullptr;
  uint32_t* dst_r = fp8_out + row_off;

  // For dim=5376, kb=42 -> max 6 blocks/warp (24 floats in registers).
  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    if constexpr (kHasGatedRes) {
      const uint2 br = br_row[c4];
      const uint2 gr = __ldg(gate_p + c4);
      const float2 x0 = bf16x2_to_f32x2_fast(xr.x);
      const float2 x1 = bf16x2_to_f32x2_fast(xr.y);
      const float2 b0 = bf16x2_to_f32x2_fast(br.x);
      const float2 b1 = bf16x2_to_f32x2_fast(br.y);
      const float2 g0 = bf16x2_to_f32x2_fast(gr.x);
      const float2 g1 = bf16x2_to_f32x2_fast(gr.y);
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
    } else {
      const float2 f0 = bf16x2_to_f32x2_fast(xr.x);
      const float2 f1 = bf16x2_to_f32x2_fast(xr.y);
      reg[r][0] = f0.x;
      reg[r][1] = f0.y;
      reg[r][2] = f1.x;
      reg[r][3] = f1.y;
      sum = fmaf(f0.x, f0.x,
                 fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
    }
  }

  const float total = block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(w + c4);
    const uint2 shr = __ldg(shift_p + c4);
    const uint2 scr = __ldg(scale_p + c4);
    const float2 g0 = bf16x2_to_f32x2_fast(wr.x);
    const float2 g1 = bf16x2_to_f32x2_fast(wr.y);
    const float2 sh0 = bf16x2_to_f32x2_fast(shr.x);
    const float2 sh1 = bf16x2_to_f32x2_fast(shr.y);
    const float2 sc0 = bf16x2_to_f32x2_fast(scr.x);
    const float2 sc1 = bf16x2_to_f32x2_fast(scr.y);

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
    const float scale = fmaxf(amax / kFp8Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

}  // namespace

// Persistent Hopper per-row FP8 E4M3 W8A16 AdaLN GEMV (k=2688): hardware
// cvt.f16x2.e4m3x2 + __hfma2 SIMD, contiguous CTA row chunks, fused BF16 bias.
extern "C" __global__ void __launch_bounds__(256, 4)
h3_hot_adaln_gemv_fp8_w8a16_2688(const Fp8* __restrict__ w_fp8,
                                 const float* __restrict__ row_scales,
                                 const Bf16* __restrict__ bias,
                                 const Bf16* __restrict__ x,
                                 const int* __restrict__ max_tag_dev,
                                 Bf16* __restrict__ out,
                                 int rows_per_modality) {
  constexpr int k = 2688;
  __shared__ __half s_x[k];
  __shared__ float s_x_scale;
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
  }
  const float xmax = block_max(local_max);
  if (threadIdx.x == 0) s_x_scale = (xmax > 0.0f) ? xmax : 1.0f;
  __syncthreads();
  const float x_scale = s_x_scale;
  const float inv_x = (xmax > 0.0f) ? (1.0f / xmax) : 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    s_x[i] = __float2half(__bfloat162float(x[i]) * inv_x);
  }
  __syncthreads();

  const int n_out = ((*max_tag_dev >= 2) ? 3 : 2) * rows_per_modality;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_cta = (n_out + gridDim.x - 1) / gridDim.x;
  const int cta_start = blockIdx.x * rows_per_cta;
  const int cta_end = min(n_out, cta_start + rows_per_cta);
  const __half2* sx2 = reinterpret_cast<const __half2*>(s_x);

  auto dot16_fp8_h2 = [](const uint4& wv, const __half2* xp) -> float {
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv);
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const __half2 w0 = fp8x2_to_half2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
      const __half2 w1 = fp8x2_to_half2(static_cast<uint16_t>(wu[p] >> 16));
      acc = __hfma2(w0, xp[p * 2 + 0], acc);
      acc = __hfma2(w1, xp[p * 2 + 1], acc);
    }
    const float2 f = __half22float2(acc);
    return f.x + f.y;
  };

  for (int row = cta_start + wid; row < cta_end; row += 8) {
    const Fp8* wr = w_fp8 + static_cast<size_t>(row) * k;
    uint4 wv[5];
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      wv[step] = ld_cs_u4(wr + step * 512 + lane * 16);
    }
    uint4 wv_tail{};
    if (lane < 8) {
      wv_tail = ld_cs_u4(wr + 2560 + lane * 16);
    }
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      const int idx = step * 512 + lane * 16;
      acc += dot16_fp8_h2(wv[step], sx2 + (idx >> 1));
    }
    if (lane < 8) {
      const int idx = 2560 + lane * 16;
      acc += dot16_fp8_h2(wv_tail, sx2 + (idx >> 1));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      const float rsc = __ldg(row_scales + row);
      const float bval = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      out[row] = __float2bfloat16(fmaf(acc, rsc * x_scale, bval));
    }
  }
}

// 1-pass zero-barrier fused RMSNorm + AdaLN + 1x128 blockwise FP8 quantizer.
extern "C" __global__ void __launch_bounds__(256, 4)
h3_hot_rms_norm_adaln_to_fp8_blk128(
    uint2* __restrict__ x, const uint2* __restrict__ w,
    const uint2* __restrict__ table, const int* __restrict__ indices,
    uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
    int rows_pad, int dim, int shift_c, int scale_c, float eps) {
  rms_norm_adaln_to_fp8_blk128_impl<false>(
      x, nullptr, w, nullptr, table, indices, fp8_out, scales_km, rows,
      rows_pad, dim, 0, shift_c, scale_c, eps);
}

// 1-pass zero-barrier fused gated_residual + RMSNorm + AdaLN + 1x128 FP8 quant.
extern "C" __global__ void __launch_bounds__(256, 4)
h3_hot_gated_residual_rms_norm_adaln_to_fp8_blk128(
    uint2* __restrict__ x, const uint2* __restrict__ branch,
    const uint2* __restrict__ w, const uint2* __restrict__ gate_table,
    const uint2* __restrict__ table, const int* __restrict__ indices,
    uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
    int rows_pad, int dim, int gate_c, int shift_c, int scale_c, float eps) {
  rms_norm_adaln_to_fp8_blk128_impl<true>(
      x, branch, w, gate_table, table, indices, fp8_out, scales_km, rows,
      rows_pad, dim, gate_c, shift_c, scale_c, eps);
}

// Fused Diffusers SwiGLU + 1x128 blockwise FP8 E4M3 quantizer.
extern "C" __global__ void __launch_bounds__(128, 8)
h3_hot_swiglu_fused_to_fp8_blk128(const uint2* __restrict__ fused,
                                  uint32_t* __restrict__ fp8_out,
                                  float* __restrict__ scales_km, int rows,
                                  int rows_pad, int ffn_dim) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int kb = ffn_dim >> 7;
  const int total_groups = rows_pad * kb;
  const int g = blockIdx.x * 4 + wid;
  if (g >= total_groups) return;
  const int row = g / kb;
  const int bk = g % kb;

  const int out_word_idx = (row * (ffn_dim >> 2)) + (bk << 5) + lane;
  if (row >= rows) {
    fp8_out[out_word_idx] = 0u;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    return;
  }

  const int ffn_dim4 = ffn_dim >> 2;
  const size_t base = static_cast<size_t>(row) * (2 * ffn_dim4);
  const int col4 = (bk << 5) + lane;
  const uint2 up_raw = __ldg(fused + base + col4);
  const uint2 gt_raw = __ldg(fused + base + ffn_dim4 + col4);
  const float2 up0 = bf16x2_to_f32x2_fast(up_raw.x);
  const float2 up1 = bf16x2_to_f32x2_fast(up_raw.y);
  const float2 gt0 = bf16x2_to_f32x2_fast(gt_raw.x);
  const float2 gt1 = bf16x2_to_f32x2_fast(gt_raw.y);

  const float v0 = up0.x * (gt0.x / (1.0f + expf(-gt0.x)));
  const float v1 = up0.y * (gt0.y / (1.0f + expf(-gt0.y)));
  const float v2 = up1.x * (gt1.x / (1.0f + expf(-gt1.x)));
  const float v3 = up1.y * (gt1.y / (1.0f + expf(-gt1.y)));

  float amax =
      fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = fmaxf(amax / kFp8Max, 1e-12f);
  const float inv = 1.0f / scale;
  if (lane == 0) {
    scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;
  }

  const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
  const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
  fp8_out[out_word_idx] =
      static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}
