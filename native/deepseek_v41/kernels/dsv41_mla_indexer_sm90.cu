// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 CSA2 Sparse MLA, Compressor, RoPE, and FP8 Indexer
// kernels for DeepSeek-V4.1-Flash-1214.
#include "dsv41_indexer_sm90.cuh"
#include "dsv41_mla_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace umminfer::dsv41::kernels {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// ---- YaRN / Base RoPE Table Generator ---------------------------------------

__global__ void build_rope_table_kernel(float* __restrict__ cos_sin,
                                        int max_seq_len, int rope_dim,
                                        float base_theta, int original_seq_len,
                                        float factor, float beta_fast,
                                        float beta_slow) {
  const int half = rope_dim >> 1;  // 32
  const int pos = blockIdx.x;
  const int i = threadIdx.x;
  if (pos >= max_seq_len || i >= half) return;

  float freq = 1.0f / powf(base_theta, static_cast<float>(2 * i) / rope_dim);
  if (original_seq_len > 0) {
    auto corr_dim = [&](float rot) {
      return static_cast<float>(rope_dim) *
             logf(static_cast<float>(original_seq_len) / (rot * 2.0f * kPi)) /
             (2.0f * logf(base_theta));
    };
    const float low = fmaxf(floorf(corr_dim(beta_fast)), 0.0f);
    const float high =
        fminf(ceilf(corr_dim(beta_slow)), static_cast<float>(rope_dim - 1));
    const float ramp =
        fminf(fmaxf((static_cast<float>(i) - low) / fmaxf(high - low, 1e-3f),
                    0.0f),
              1.0f);
    const float smooth = 1.0f - ramp;
    freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
  }
  const float angle = static_cast<float>(pos) * freq;
  cos_sin[static_cast<size_t>(pos) * rope_dim + i] = cosf(angle);
  cos_sin[static_cast<size_t>(pos) * rope_dim + half + i] = sinf(angle);
}

// ---- Exact UE8M0 ceil-log2 & E2M1 FP4 scalar quantizer ----------------------

__device__ __forceinline__ uint8_t compute_ue8m0_scale(float amax,
                                                       float fmt_max,
                                                       float min_amax,
                                                       float& inv_scale) {
  amax = fmaxf(amax, min_amax);
  const float r = amax / fmt_max;
  const uint32_t rb = __float_as_uint(r);
  int ex = static_cast<int>((rb >> 23) & 0xFFu) - 127;
  if ((rb & 0x7FFFFFu) != 0u) ++ex;
  const int enc = max(0, min(254, ex + 127));
  inv_scale = __uint_as_float(static_cast<uint32_t>(254 - enc) << 23);
  // Note: (127 - (enc - 127)) = 254 - enc -> 2^(-ex) exact!
  return static_cast<uint8_t>(enc);
}

// Quantize float x (already divided by scale) to 4-bit E2M1 code
// (OCP MXFP4: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, round-to-nearest-even).
__device__ __forceinline__ uint8_t quant_f32_to_e2m1(float x) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float a = fabsf(x);
  uint8_t mag;
  if (a <= 0.25f) {
    mag = 0u;  // 0.0 (tie at 0.25 rounds to even = 0.0)
  } else if (a < 0.75f) {
    mag = 1u;  // 0.5 (tie at 0.75 rounds to even = 1.0)
  } else if (a <= 1.25f) {
    mag = 2u;  // 1.0 (tie at 1.25 rounds to even = 1.0)
  } else if (a < 1.75f) {
    mag = 3u;  // 1.5 (tie at 1.75 rounds to even = 2.0)
  } else if (a <= 2.5f) {
    mag = 4u;  // 2.0 (tie at 2.5 rounds to even = 2.0)
  } else if (a < 3.5f) {
    mag = 5u;  // 3.0 (tie at 3.5 rounds to even = 4.0)
  } else if (a <= 5.0f) {
    mag = 6u;  // 4.0 (tie at 5.0 rounds to even = 4.0)
  } else {
    mag = 7u;  // 6.0
  }
  return sign | mag;
}

__device__ __forceinline__ float dequant_e2m1_scalar(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[code & 0xFu];
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
  const uint16_t pair = static_cast<uint16_t>(b);
  const uint32_t h2 = cvt_e4m3x2_to_f16x2(pair);
  const __half lo = *reinterpret_cast<const __half*>(&h2);
  return __half2float(lo);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_byte(float x) {
  const uint32_t packed = cvt_f32x4_to_e4m3x4(x, 0.f, 0.f, 0.f);
  return static_cast<uint8_t>(packed & 0xFFu);
}

// ---- Fused Q/KV RMSNorm + KV RoPE + SWA FP8 Insert --------------------------

__global__ void qkv_norm_rope_insert_kernel(
    const bf16* __restrict__ qkv, int ld_qkv, bf16* __restrict__ qr, int ld_qr,
    const bf16* __restrict__ wq, const bf16* __restrict__ wkv, float eps,
    SwaKvRecord* __restrict__ swa_cache, const int* __restrict__ swa_slots,
    const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    bool do_q) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (warp == 0 && do_q) {
    // Load q_norm weights [1280] before pdl_wait (5 * 8 = 40 elems/lane)
    uint4 w_vec[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      w_vec[i] = __ldg(reinterpret_cast<const uint4*>(wq) + lane + 32 * i);
    }
    pdl_wait();
    const uint4* x_base =
        reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(t) * ld_qkv);
    uint4 x_vec[5];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      x_vec[i] = ldg_cg_u4(x_base + lane + 32 * i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&x_vec[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
      }
    }
    ss = warp_sum_f32(ss);
    const float rs = rsqrtf(ss * (1.0f / 1280.0f) + eps);
    uint4* o_base =
        reinterpret_cast<uint4*>(qr + static_cast<size_t>(t) * ld_qr);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const __nv_bfloat162* xh =
          reinterpret_cast<const __nv_bfloat162*>(&x_vec[i]);
      const __nv_bfloat162* wh =
          reinterpret_cast<const __nv_bfloat162*>(&w_vec[i]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xh[j]);
        const float2 wf = __bfloat1622float2(wh[j]);
        ow[j] = pack_bf16x2(xf.x * rs * wf.x, xf.y * rs * wf.y);
      }
      o_base[lane + 32 * i] = ov;
    }
  } else if (warp == (do_q ? 1 : 0)) {
    // KV [512]: lane owns dims [16*lane .. 16*lane + 15]
    uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wkv) + lane * 2);
    uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wkv) + lane * 2 + 1);
    pdl_wait();
    const int kv_col_off = do_q ? kQLoraRank : 0;
    const uint4* x_base = reinterpret_cast<const uint4*>(
        qkv + static_cast<size_t>(t) * ld_qkv + kv_col_off);
    const uint4 x0 = ldg_cg_u4(x_base + lane * 2);
    const uint4 x1 = ldg_cg_u4(x_base + lane * 2 + 1);

    float xf[16], wf[16];
    const __nv_bfloat162* xh0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xh1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const __nv_bfloat162* wh0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* wh1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(xh0[j]);
      float2 fw = __bfloat1622float2(wh0[j]);
      xf[2 * j] = fx.x;
      xf[2 * j + 1] = fx.y;
      wf[2 * j] = fw.x;
      wf[2 * j + 1] = fw.y;
      ss = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, ss));
      fx = __bfloat1622float2(xh1[j]);
      fw = __bfloat1622float2(wh1[j]);
      xf[8 + 2 * j] = fx.x;
      xf[8 + 2 * j + 1] = fx.y;
      wf[8 + 2 * j] = fw.x;
      wf[8 + 2 * j + 1] = fw.y;
      ss = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, ss));
    }
    ss = warp_sum_f32(ss);
    const float rs = rsqrtf(ss * (1.0f / 512.0f) + eps);

    float e[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      e[j] = __bfloat162float(__float2bfloat16_rn(xf[j] * rs * wf[j]));
    }
    // GPT-J RoPE on last 64 dims (lanes 28..31)
    if (lane >= 28) {
      const int64_t pos = ldg_cg_s64(positions + t);
      const float* cs = cos_sin + pos * 64 + (lane - 28) * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float c = __ldg(cs + j);
        const float s = __ldg(cs + 32 + j);
        const float xe = e[2 * j];
        const float xo = e[2 * j + 1];
        e[2 * j] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * s));
        e[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(xe * s + xo * c));
      }
    }
    // Per-32 UE8M0 FP8 quantization (adjacent lane pair = 32 dims)
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(e[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float inv_s = 1.0f;
    const uint8_t ue = compute_ue8m0_scale(amax, 448.0f, 1e-4f, inv_s);

    const int slot = ldg_cg_s32(swa_slots + t);
    if (slot >= 0) {
      uint4 qv;
      uint32_t* qw = reinterpret_cast<uint32_t*>(&qv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        qw[j] = cvt_f32x4_to_e4m3x4(
            fminf(fmaxf(e[4 * j + 0] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(e[4 * j + 1] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(e[4 * j + 2] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(e[4 * j + 3] * inv_s, -448.0f), 448.0f));
      }
      reinterpret_cast<uint4*>(swa_cache[slot].fp8)[lane] = qv;
      if ((lane & 1) == 0) {
        swa_cache[slot].scale[lane >> 1] = ue;
      }
    }
  }
}

// ---- Q RoPE (adjacent-pair on dims 448..511) --------------------------------

__global__ void q_rope_kernel(const bf16* __restrict__ q_in,
                              bf16* __restrict__ q_out,
                              const int64_t* __restrict__ positions,
                              const float* __restrict__ cos_sin, int n_heads) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int h = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (h >= n_heads) return;

  const size_t base =
      (static_cast<size_t>(t) * n_heads + h) * kHeadDim + lane * 16;
  pdl_wait();
  const uint4 x0 = ldg_cg_u4(reinterpret_cast<const uint4*>(q_in + base));
  const uint4 x1 = ldg_cg_u4(reinterpret_cast<const uint4*>(q_in + base + 8));

  if (lane >= 28) {
    const int64_t pos = ldg_cg_s64(positions + t);
    const float* cs = cos_sin + pos * 64 + (lane - 28) * 8;
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    uint4 y0, y1;
    uint32_t* w0 = reinterpret_cast<uint32_t*>(&y0);
    uint32_t* w1 = reinterpret_cast<uint32_t*>(&y1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h0[j]);
      float c = __ldg(cs + j);
      float s = __ldg(cs + 32 + j);
      w0[j] = pack_bf16x2(f.x * c - f.y * s, f.x * s + f.y * c);

      f = __bfloat1622float2(h1[j]);
      c = __ldg(cs + 4 + j);
      s = __ldg(cs + 36 + j);
      w1[j] = pack_bf16x2(f.x * c - f.y * s, f.x * s + f.y * c);
    }
    reinterpret_cast<uint4*>(q_out + base)[0] = y0;
    reinterpret_cast<uint4*>(q_out + base + 8)[0] = y1;
  } else if (q_in != q_out) {
    reinterpret_cast<uint4*>(q_out + base)[0] = x0;
    reinterpret_cast<uint4*>(q_out + base + 8)[0] = x1;
  }
}

// ---- Streaming Compressor Pool + RMSNorm + CompKV FP4 Insert ----------------

__device__ __forceinline__ void compressor_pool_norm_impl(
    const float* __restrict__ kv_raw, const float* __restrict__ score_raw,
    float* __restrict__ kv_state, float* __restrict__ sc_state,
    const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ latent_out,
    int start_pos, int m, int ratio, int n_emitted) {
  // Single CTA (1 block of 512 threads, 1 thread per head_dim d=0..511)
  // iterating sequentially over tokens so carry state updates are 100%
  // deterministic.
  const int d = threadIdx.x;
  if (d >= kHeadDim) return;

  __shared__ float sm_buf[kHeadDim];
  __shared__ float sm_warp[16];
  const int warp = d >> 5;
  const int lane = d & 31;

  int out_idx = 0;
  for (int t = 0; t < m; ++t) {
    const int pos = start_pos + t;
    const float kv_v = ldg_cg_f32(kv_raw + static_cast<size_t>(t) * kHeadDim + d);
    float pooled = 0.0f;
    bool emit = false;

    if (ratio == 1) {
      pooled = __bfloat162float(__float2bfloat16_rn(kv_v));
      emit = true;
    } else {
      const int slot = pos % ratio;
      const float sc_v =
          ldg_cg_f32(score_raw + static_cast<size_t>(t) * kHeadDim + d);
      kv_state[slot * kHeadDim + d] = kv_v;
      sc_state[slot * kHeadDim + d] = sc_v;
      if ((pos + 1) % ratio == 0) {
        // Softmax over ratio slots (ratio == 2 for DSV4.1, generic loop).
        float smax = -FLT_MAX;
        for (int r = 0; r < ratio; ++r)
          smax = fmaxf(smax, ldg_cg_f32(sc_state + r * kHeadDim + d));
        float denom = 0.0f;
        float num = 0.0f;
        for (int r = 0; r < ratio; ++r) {
          const float w =
              expf(ldg_cg_f32(sc_state + r * kHeadDim + d) - smax);
          denom += w;
          num += w * ldg_cg_f32(kv_state + r * kHeadDim + d);
        }
        pooled = __bfloat162float(__float2bfloat16_rn(num / denom));
        emit = true;
      }
    }

    if (emit && out_idx < n_emitted) {
      sm_buf[d] = pooled;
      const float wsum = warp_sum_f32(pooled * pooled);
      if (lane == 0) sm_warp[warp] = wsum;
      __syncthreads();
      float ss = 0.0f;
      if (warp == 0 && lane < 16) ss = sm_warp[lane];
      ss = warp_sum_f32(ss);
      if (d == 0) sm_warp[0] = rsqrtf(ss * (1.0f / 512.0f) + eps);
      __syncthreads();
      const float rs = sm_warp[0];
      const float nw = __bfloat162float(__ldg(norm_w + d));
      latent_out[static_cast<size_t>(out_idx) * kHeadDim + d] =
          __float2bfloat16_rn(sm_buf[d] * rs * nw);
      ++out_idx;
      __syncthreads();
    }
  }
}

__global__ void compressor_pool_norm_kernel(
    const float* __restrict__ kv_raw, const float* __restrict__ score_raw,
    float* __restrict__ kv_state, float* __restrict__ sc_state,
    const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ latent_out,
    int start_pos, int m, int ratio, int n_emitted) {
  compressor_pool_norm_impl(kv_raw, score_raw, kv_state, sc_state, norm_w, eps,
                            latent_out, start_pos, m, ratio, n_emitted);
}

__global__ void compressor_pool_norm_devpos_kernel(
    const float* __restrict__ kv_raw, const float* __restrict__ score_raw,
    float* __restrict__ kv_state, float* __restrict__ sc_state,
    const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ latent_out,
    const int* __restrict__ d_start_pos, int m, int ratio) {
  const int start_pos = ldg_cg_s32(d_start_pos);
  const int n_emitted = ((start_pos + m) / ratio) - (start_pos / ratio);
  compressor_pool_norm_impl(kv_raw, score_raw, kv_state, sc_state, norm_w, eps,
                            latent_out, start_pos, m, ratio, n_emitted);
}

__device__ __forceinline__ void comp_kv_rope_insert_impl(
    const bf16* __restrict__ latent_pre_rope, CompKvRecord* __restrict__ cache,
    int start_comp_idx, int n_emitted, int ratio,
    const float* __restrict__ cos_sin, int64_t rope_offset) {
  const int j = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 -> 16 dims each (= 1 FP4 scale block!)
  if (j >= n_emitted || lane >= 32) return;

  const bf16* src =
      latent_pre_rope + static_cast<size_t>(j) * kHeadDim + lane * 16;
  float v[16];
  const uint4 raw0 = ldg_cg_u4(reinterpret_cast<const uint4*>(src));
  const uint4 raw1 = ldg_cg_u4(reinterpret_cast<const uint4*>(src + 8));
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h0[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
    f = __bfloat1622float2(h1[i]);
    v[8 + 2 * i] = f.x;
    v[8 + 2 * i + 1] = f.y;
  }

  const int comp_slot = start_comp_idx + j;
  if (lane >= 28) {
    const int64_t pos = static_cast<int64_t>(comp_slot) * ratio + rope_offset;
    const float* cs = cos_sin + pos * 64 + (lane - 28) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float c = __ldg(cs + i);
      const float s = __ldg(cs + 32 + i);
      const float xe = v[2 * i];
      const float xo = v[2 * i + 1];
      v[2 * i] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * s));
      v[2 * i + 1] = __bfloat162float(__float2bfloat16_rn(xe * s + xo * c));
    }
  }

  // Exact model.py:761 / kernel.py:165: per-16 FP4 with E4M3 scale, min amax 6*2^-9
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
  const uint8_t sc_byte = f32_to_e4m3_byte(amax * (1.0f / 6.0f));
  const float s_val = e4m3_byte_to_f32(sc_byte);
  const float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

  uint8_t packed[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t lo =
        quant_f32_to_e2m1(fminf(fmaxf(v[2 * i] * inv_s, -6.0f), 6.0f));
    const uint8_t hi =
        quant_f32_to_e2m1(fminf(fmaxf(v[2 * i + 1] * inv_s, -6.0f), 6.0f));
    packed[i] = lo | static_cast<uint8_t>(hi << 4);
  }
  uint2 pk2;
  pk2.x = static_cast<uint32_t>(packed[0]) |
          (static_cast<uint32_t>(packed[1]) << 8) |
          (static_cast<uint32_t>(packed[2]) << 16) |
          (static_cast<uint32_t>(packed[3]) << 24);
  pk2.y = static_cast<uint32_t>(packed[4]) |
          (static_cast<uint32_t>(packed[5]) << 8) |
          (static_cast<uint32_t>(packed[6]) << 16) |
          (static_cast<uint32_t>(packed[7]) << 24);
  reinterpret_cast<uint2*>(cache[comp_slot].fp4)[lane] = pk2;
  cache[comp_slot].scale_e4m3[lane] = sc_byte;
}

__global__ void comp_kv_rope_insert_kernel(
    const bf16* __restrict__ latent_pre_rope, CompKvRecord* __restrict__ cache,
    int start_comp_idx, int n_emitted, int ratio,
    const float* __restrict__ cos_sin, int64_t rope_offset) {
  comp_kv_rope_insert_impl(latent_pre_rope, cache, start_comp_idx, n_emitted,
                           ratio, cos_sin, rope_offset);
}

__global__ void comp_kv_rope_insert_devpos_kernel(
    const bf16* __restrict__ latent_pre_rope, CompKvRecord* __restrict__ cache,
    const int* __restrict__ d_start_pos, int m, int ratio,
    const float* __restrict__ cos_sin, const int64_t* __restrict__ d_rope_offset) {
  const int start_pos = ldg_cg_s32(d_start_pos);
  const int64_t rope_offset = d_rope_offset ? ldg_cg_s64(d_rope_offset) : 0;
  const int start_comp_idx = start_pos / ratio;
  const int n_emitted = ((start_pos + m) / ratio) - start_comp_idx;
  comp_kv_rope_insert_impl(latent_pre_rope, cache, start_comp_idx, n_emitted,
                           ratio, cos_sin, rope_offset);
}

// ---- Split-KV TensorCore Sparse MLA (m16n8k16, zero head padding for 16H) ---
//
// Grid: (n_splits, M). Block: 256 threads (8 warps).
// Each CTA processes 1 token x 1 chunk of 64 keys (SWA or Compressed):
//   1. Load Q[16, 512] -> sm_q[16][520] (16.6 KB)
//   2. Dequant 64 keys -> sm_k[64][520] (66.6 KB)
//   3. QK^T via mma.sync.m16n8k16_bf16 (8 warps = 8 x 8 keys) -> sm_s[16][64]
//   4. Online softmax over 64 keys -> sm_p[16][64] BF16 + work_ml
//   5. PV via mma.sync.m16n8k16_bf16 (8 warps = 8 x 64 dims) -> work_o FP32

constexpr int kMlaKeys = 64;
constexpr int kMlaStride = kHeadDim + 8;  // 520 BF16 (bank-conflict-free)

__global__ void __launch_bounds__(256, 2) sparse_mla_split_kernel(
    const bf16* __restrict__ q, const SwaKvRecord* __restrict__ swa_cache,
    const int* __restrict__ swa_indices, int swa_k,
    const CompKvRecord* __restrict__ comp_cache,
    const int* __restrict__ comp_indices, int comp_k, float softmax_scale,
    float* __restrict__ work_o, float* __restrict__ work_ml, int n_heads,
    int n_swa_splits, int n_splits) {
  pdl_launch_dependents();
  const int split = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  extern __shared__ uint8_t smem_raw[];
  bf16* sm_q = reinterpret_cast<bf16*>(smem_raw);  // [16][520]
  bf16* sm_k = sm_q + 16 * kMlaStride;             // [64][520]
  float* sm_s = reinterpret_cast<float*>(sm_k + kMlaKeys * kMlaStride);  // [16][68]
  bf16* sm_p = reinterpret_cast<bf16*>(sm_s + 16 * 68);                  // [16][68]
  int* sm_valid = reinterpret_cast<int*>(sm_p + 16 * 68);                // [64]

  pdl_wait();

  // 1. Load Q[0..n_heads-1, 0..511] (16 * 512 / 8 = 1024 uint4s across 256 thrs)
  for (int i = tid; i < 16 * (kHeadDim / 8); i += 256) {
    const int h = i >> 6;
    const int col8 = i & 63;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (h < n_heads) {
      qv = ldg_cg_u4(reinterpret_cast<const uint4*>(
          q + (static_cast<size_t>(t) * n_heads + h) * kHeadDim + col8 * 8));
    }
    reinterpret_cast<uint4*>(sm_q + h * kMlaStride + col8 * 8)[0] = qv;
  }

  // 2. Load key indices & dequant 64 keys into sm_k[64][520].
  const bool is_swa = (split < n_swa_splits);
  const int base_idx = is_swa ? (split * kMlaKeys)
                              : ((split - n_swa_splits) * kMlaKeys);
  const int max_k = is_swa ? swa_k : comp_k;
  const int* idx_row = is_swa
                           ? (swa_indices + static_cast<size_t>(t) * swa_k)
                           : (comp_indices + static_cast<size_t>(t) * comp_k);

  if (tid < kMlaKeys) {
    const int kpos = base_idx + tid;
    sm_valid[tid] = (kpos < max_k) ? ldg_cg_s32(idx_row + kpos) : -1;
  }
  __syncthreads();

  // 4 threads per key (256 threads / 64 keys = 4 threads/key, 128 dims/thread)
  const int key_id = tid >> 2;  // 0..63
  const int seg = tid & 3;      // 0..3 -> 128 dims each
  const int slot = sm_valid[key_id];
  bf16* dst_k = sm_k + key_id * kMlaStride + seg * 128;

  if (slot < 0) {
    uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 16; ++i) reinterpret_cast<uint4*>(dst_k)[i] = z;
  } else if (is_swa) {
    const SwaKvRecord& rec = swa_cache[slot];
    // 4 blocks of 32 dims = 128 dims (L2-coherent cg loads: PDL-safe on ring wrap!)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int blk = seg * 4 + b;
      const float sc = e8m0_to_float(ldg_cg_u8(&rec.scale[blk]));
      const uint4* fp8_ptr =
          reinterpret_cast<const uint4*>(rec.fp8 + blk * 32);
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const uint4 raw = ldg_cg_u4(fp8_ptr + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint4 out_bf0, out_bf1;
        uint32_t* o0 = reinterpret_cast<uint32_t*>(&out_bf0);
        uint32_t* o1 = reinterpret_cast<uint32_t*>(&out_bf1);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t h_lo =
              cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
          const uint32_t h_hi =
              cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(words[w] >> 16));
          const float2 f0 =
              __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
          const float2 f1 =
              __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
          const uint32_t p0 = pack_bf16x2(f0.x * sc, f0.y * sc);
          const uint32_t p1 = pack_bf16x2(f1.x * sc, f1.y * sc);
          if (w < 2) {
            o0[2 * w] = p0;
            o0[2 * w + 1] = p1;
          } else {
            o1[2 * (w - 2)] = p0;
            o1[2 * (w - 2) + 1] = p1;
          }
        }
        reinterpret_cast<uint4*>(dst_k + b * 32 + v * 16)[0] = out_bf0;
        reinterpret_cast<uint4*>(dst_k + b * 32 + v * 16 + 8)[0] = out_bf1;
      }
    }
  } else {
    const CompKvRecord& rec = comp_cache[slot];
    // 8 blocks of 16 dims = 128 dims (each block = 8 bytes FP4 + 1 byte E4M3)
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int blk = seg * 8 + b;
      const float sc = e4m3_byte_to_f32(ldg_cg_u8(&rec.scale_e4m3[blk]));
      const uint2 raw =
          ldg_cg_u2(reinterpret_cast<const uint2*>(rec.fp4 + blk * 8));
      const uint32_t ws[2] = {raw.x, raw.y};
      // Branchless E2M1 unpack: each half holds v*2^-14 (exact). ksc folds
      // 2^14 into sc; the single fp32 multiply rounds identically to the LUT
      // path's v*sc, so the BF16 output is bit-identical.
      const float ksc = 16384.0f * sc;
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        uint32_t a[4];
        dequant_e2m1(ws[w], a);
        const float2 e0 =
            __half22float2(*reinterpret_cast<const __half2*>(&a[0]));  // n0,n4
        const float2 e1 =
            __half22float2(*reinterpret_cast<const __half2*>(&a[1]));  // n2,n6
        const float2 e2 =
            __half22float2(*reinterpret_cast<const __half2*>(&a[2]));  // n1,n5
        const float2 e3 =
            __half22float2(*reinterpret_cast<const __half2*>(&a[3]));  // n3,n7
        uint4 out_bf;
        uint32_t* o = reinterpret_cast<uint32_t*>(&out_bf);
        o[0] = pack_bf16x2(e0.x * ksc, e2.x * ksc);  // n0,n1
        o[1] = pack_bf16x2(e1.x * ksc, e3.x * ksc);  // n2,n3
        o[2] = pack_bf16x2(e0.y * ksc, e2.y * ksc);  // n4,n5
        o[3] = pack_bf16x2(e1.y * ksc, e3.y * ksc);  // n6,n7
        reinterpret_cast<uint4*>(dst_k + b * 16 + w * 8)[0] = out_bf;
      }
    }
  }
  __syncthreads();

  // 3. QK^T: [16, 512] @ [64, 512]^T -> [16, 64] (warp owns 8 keys)
  float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int k_warp = warp * 8;
  for (int d0 = 0; d0 < kHeadDim; d0 += 16) {
    uint32_t a[4];
    a[0] = *reinterpret_cast<const uint32_t*>(sm_q + g * kMlaStride + d0 +
                                              2 * c);
    a[1] = *reinterpret_cast<const uint32_t*>(sm_q + (g + 8) * kMlaStride + d0 +
                                              2 * c);
    a[2] = *reinterpret_cast<const uint32_t*>(sm_q + g * kMlaStride + d0 +
                                              2 * c + 8);
    a[3] = *reinterpret_cast<const uint32_t*>(sm_q + (g + 8) * kMlaStride + d0 +
                                              2 * c + 8);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
        sm_k + (k_warp + g) * kMlaStride + d0 + 2 * c);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
        sm_k + (k_warp + g) * kMlaStride + d0 + 2 * c + 8);
    mma_m16n8k16_bf16(acc_s, a, b0, b1);
  }
  const int key_even = k_warp + 2 * c;
  const int key_odd = key_even + 1;
  const bool v_even = (sm_valid[key_even] >= 0);
  const bool v_odd = (sm_valid[key_odd] >= 0);
  sm_s[g * 68 + key_even] = v_even ? (acc_s[0] * softmax_scale) : -1e30f;
  sm_s[g * 68 + key_odd] = v_odd ? (acc_s[1] * softmax_scale) : -1e30f;
  sm_s[(g + 8) * 68 + key_even] = v_even ? (acc_s[2] * softmax_scale) : -1e30f;
  sm_s[(g + 8) * 68 + key_odd] = v_odd ? (acc_s[3] * softmax_scale) : -1e30f;
  __syncthreads();

  // 4. Per-head softmax over 64 keys (each warp handles 2 heads: warp*2, warp*2+1)
  for (int sub_h = 0; sub_h < 2; ++sub_h) {
    const int h = warp * 2 + sub_h;
    const float s0 = sm_s[h * 68 + lane * 2];
    const float s1 = sm_s[h * 68 + lane * 2 + 1];
    const bool ok0 = (sm_valid[lane * 2] >= 0);
    const bool ok1 = (sm_valid[lane * 2 + 1] >= 0);
    float mx = fmaxf(ok0 ? s0 : -1e30f, ok1 ? s1 : -1e30f);
    mx = warp_max_f32(mx);
    const float p0 = (ok0 && mx > -1e29f) ? expf(s0 - mx) : 0.0f;
    const float p1 = (ok1 && mx > -1e29f) ? expf(s1 - mx) : 0.0f;
    const float l = warp_sum_f32(p0 + p1);
    sm_p[h * 68 + lane * 2] = __float2bfloat16_rn(p0);
    sm_p[h * 68 + lane * 2 + 1] = __float2bfloat16_rn(p1);
    if (lane == 0) {
      const size_t ml_idx =
          (static_cast<size_t>(t) * n_splits + split) * 16 + h;
      work_ml[ml_idx * 2 + 0] = mx;
      work_ml[ml_idx * 2 + 1] = l;
    }
  }
  __syncthreads();

  // 5. PV: [16, 64] @ [64, 512] -> [16, 512] (warp owns 64 output dims = 8 n8 tiles)
  const int d_warp = warp * 64;
  float acc_o[8][4] = {};
  for (int k0 = 0; k0 < kMlaKeys; k0 += 16) {
    uint32_t a[4];
    a[0] = *reinterpret_cast<const uint32_t*>(sm_p + g * 68 + k0 + 2 * c);
    a[1] = *reinterpret_cast<const uint32_t*>(sm_p + (g + 8) * 68 + k0 + 2 * c);
    a[2] = *reinterpret_cast<const uint32_t*>(sm_p + g * 68 + k0 + 2 * c + 8);
    a[3] = *reinterpret_cast<const uint32_t*>(sm_p + (g + 8) * 68 + k0 + 2 * c +
                                              8);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int d_col = d_warp + dt * 8 + g;
      const uint16_t k00 =
          __bfloat16_as_ushort(sm_k[(k0 + 2 * c) * kMlaStride + d_col]);
      const uint16_t k01 =
          __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 1) * kMlaStride + d_col]);
      const uint16_t k10 =
          __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 8) * kMlaStride + d_col]);
      const uint16_t k11 =
          __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 9) * kMlaStride + d_col]);
      const uint32_t b0 =
          static_cast<uint32_t>(k00) | (static_cast<uint32_t>(k01) << 16);
      const uint32_t b1 =
          static_cast<uint32_t>(k10) | (static_cast<uint32_t>(k11) << 16);
      mma_m16n8k16_bf16(acc_o[dt], a, b0, b1);
    }
  }

  float* o_base =
      work_o + (static_cast<size_t>(t) * n_splits + split) * (16 * kHeadDim);
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int d0 = d_warp + dt * 8 + 2 * c;
    o_base[g * kHeadDim + d0] = acc_o[dt][0];
    o_base[g * kHeadDim + d0 + 1] = acc_o[dt][1];
    o_base[(g + 8) * kHeadDim + d0] = acc_o[dt][2];
    o_base[(g + 8) * kHeadDim + d0 + 1] = acc_o[dt][3];
  }
}

// ---- Wave 165 Single-Pass Online-Softmax FlashMLA Prefill (M >= 32) ---------
//
// Eliminates 100% of split-K `work_o`/`work_ml` HBM3 traffic (~24.7 GB/frame
// across 40 layers at M=591!), 16x redundant Q loads, and the separate combine
// kernel. Keeps exact per-head FP32 online softmax, attention sink, BF16 round,
// and fused inverse GPT-J RoPE directly in warp 7 registers (zero extra SMEM!).
// Grid: (M, 1, 1). Block: 256 threads (8 warps).

__global__ void __launch_bounds__(256, 2) sparse_mla_prefill_online_kernel(
    const bf16* __restrict__ q, const SwaKvRecord* __restrict__ swa_cache,
    const int* __restrict__ swa_indices, int swa_k,
    const CompKvRecord* __restrict__ comp_cache,
    const int* __restrict__ comp_indices, int comp_k,
    const float* __restrict__ attn_sink, float softmax_scale,
    const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    bf16* __restrict__ out, int n_heads, int n_swa_splits, int n_splits,
    bool apply_inv_rope) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  extern __shared__ uint8_t smem_raw[];
  bf16* sm_q = reinterpret_cast<bf16*>(smem_raw);  // [16][520]
  bf16* sm_k = sm_q + 16 * kMlaStride;             // [64][520]
  float* sm_s = reinterpret_cast<float*>(sm_k + kMlaKeys * kMlaStride);  // [16][68]
  bf16* sm_p = reinterpret_cast<bf16*>(sm_s + 16 * 68);                  // [16][68]
  int* sm_valid = reinterpret_cast<int*>(sm_p + 16 * 68);                // [64]
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];
  __shared__ int sm_any_valid;

  pdl_wait();

  if (tid < 16) {
    sm_m[tid] = -1e30f;
    sm_l[tid] = 0.0f;
  }

  // 1. Load Q[0..n_heads-1, 0..511] ONCE per token into sm_q[16][520].
  for (int i = tid; i < 16 * (kHeadDim / 8); i += 256) {
    const int h = i >> 6;
    const int col8 = i & 63;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (h < n_heads) {
      qv = ldg_cg_u4(reinterpret_cast<const uint4*>(
          q + (static_cast<size_t>(t) * n_heads + h) * kHeadDim + col8 * 8));
    }
    reinterpret_cast<uint4*>(sm_q + h * kMlaStride + col8 * 8)[0] = qv;
  }

  const int key_id = tid >> 2;  // 0..63
  const int seg = tid & 3;      // 0..3 -> 128 dims each
  const int k_warp = warp * 8;
  const int d_warp = warp * 64;
  float acc_o[8][4] = {};

  for (int split = 0; split < n_splits; ++split) {
    const bool is_swa = (split < n_swa_splits);
    const int base_idx = is_swa ? (split * kMlaKeys)
                                : ((split - n_swa_splits) * kMlaKeys);
    const int max_k = is_swa ? swa_k : comp_k;
    const int* idx_row = is_swa
                             ? (swa_indices + static_cast<size_t>(t) * swa_k)
                             : (comp_indices + static_cast<size_t>(t) * comp_k);

    if (tid == 0) sm_any_valid = 0;
    __syncthreads();
    if (tid < kMlaKeys) {
      const int kpos = base_idx + tid;
      const int sl = (kpos < max_k) ? ldg_cg_s32(idx_row + kpos) : -1;
      sm_valid[tid] = sl;
      if (sl >= 0) sm_any_valid = 1;
    }
    __syncthreads();
    if (!sm_any_valid) continue;

    // 2. Dequant 64 keys into sm_k[64][520].
    const int slot = sm_valid[key_id];
    bf16* dst_k = sm_k + key_id * kMlaStride + seg * 128;
    if (slot < 0) {
      uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int i = 0; i < 16; ++i) reinterpret_cast<uint4*>(dst_k)[i] = z;
    } else if (is_swa) {
      const SwaKvRecord& rec = swa_cache[slot];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int blk = seg * 4 + b;
        const float sc = e8m0_to_float(ldg_cg_u8(&rec.scale[blk]));
        const uint4* fp8_ptr =
            reinterpret_cast<const uint4*>(rec.fp8 + blk * 32);
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          const uint4 raw = ldg_cg_u4(fp8_ptr + v);
          const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
          uint4 out_bf0, out_bf1;
          uint32_t* o0 = reinterpret_cast<uint32_t*>(&out_bf0);
          uint32_t* o1 = reinterpret_cast<uint32_t*>(&out_bf1);
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t h_lo =
                cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const uint32_t h_hi =
                cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(words[w] >> 16));
            const float2 f0 =
                __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
            const uint32_t p0 = pack_bf16x2(f0.x * sc, f0.y * sc);
            const uint32_t p1 = pack_bf16x2(f1.x * sc, f1.y * sc);
            if (w < 2) {
              o0[2 * w] = p0;
              o0[2 * w + 1] = p1;
            } else {
              o1[2 * (w - 2)] = p0;
              o1[2 * (w - 2) + 1] = p1;
            }
          }
          reinterpret_cast<uint4*>(dst_k + b * 32 + v * 16)[0] = out_bf0;
          reinterpret_cast<uint4*>(dst_k + b * 32 + v * 16 + 8)[0] = out_bf1;
        }
      }
    } else {
      const CompKvRecord& rec = comp_cache[slot];
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int blk = seg * 8 + b;
        const float sc = e4m3_byte_to_f32(ldg_cg_u8(&rec.scale_e4m3[blk]));
        const uint2 raw =
            ldg_cg_u2(reinterpret_cast<const uint2*>(rec.fp4 + blk * 8));
        const uint32_t ws[2] = {raw.x, raw.y};
        const float ksc = 16384.0f * sc;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          uint32_t a[4];
          dequant_e2m1(ws[w], a);
          const float2 e0 =
              __half22float2(*reinterpret_cast<const __half2*>(&a[0]));
          const float2 e1 =
              __half22float2(*reinterpret_cast<const __half2*>(&a[1]));
          const float2 e2 =
              __half22float2(*reinterpret_cast<const __half2*>(&a[2]));
          const float2 e3 =
              __half22float2(*reinterpret_cast<const __half2*>(&a[3]));
          uint4 out_bf;
          uint32_t* o = reinterpret_cast<uint32_t*>(&out_bf);
          o[0] = pack_bf16x2(e0.x * ksc, e2.x * ksc);
          o[1] = pack_bf16x2(e1.x * ksc, e3.x * ksc);
          o[2] = pack_bf16x2(e0.y * ksc, e2.y * ksc);
          o[3] = pack_bf16x2(e1.y * ksc, e3.y * ksc);
          reinterpret_cast<uint4*>(dst_k + b * 16 + w * 8)[0] = out_bf;
        }
      }
    }
    __syncthreads();

    // 3. QK^T: [16, 512] @ [64, 512]^T -> [16, 64]
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d0 = 0; d0 < kHeadDim; d0 += 16) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(sm_q + g * kMlaStride + d0 +
                                                2 * c);
      a[1] = *reinterpret_cast<const uint32_t*>(
          sm_q + (g + 8) * kMlaStride + d0 + 2 * c);
      a[2] = *reinterpret_cast<const uint32_t*>(sm_q + g * kMlaStride + d0 +
                                                2 * c + 8);
      a[3] = *reinterpret_cast<const uint32_t*>(
          sm_q + (g + 8) * kMlaStride + d0 + 2 * c + 8);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
          sm_k + (k_warp + g) * kMlaStride + d0 + 2 * c);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
          sm_k + (k_warp + g) * kMlaStride + d0 + 2 * c + 8);
      mma_m16n8k16_bf16(acc_s, a, b0, b1);
    }
    const int key_even = k_warp + 2 * c;
    const int key_odd = key_even + 1;
    const bool v_even = (sm_valid[key_even] >= 0);
    const bool v_odd = (sm_valid[key_odd] >= 0);
    sm_s[g * 68 + key_even] = v_even ? (acc_s[0] * softmax_scale) : -1e30f;
    sm_s[g * 68 + key_odd] = v_odd ? (acc_s[1] * softmax_scale) : -1e30f;
    sm_s[(g + 8) * 68 + key_even] = v_even ? (acc_s[2] * softmax_scale) : -1e30f;
    sm_s[(g + 8) * 68 + key_odd] = v_odd ? (acc_s[3] * softmax_scale) : -1e30f;
    __syncthreads();

    // 4. Online per-head softmax update over 64 keys.
    for (int sub_h = 0; sub_h < 2; ++sub_h) {
      const int h = warp * 2 + sub_h;
      const float s0 = sm_s[h * 68 + lane * 2];
      const float s1 = sm_s[h * 68 + lane * 2 + 1];
      const bool ok0 = (sm_valid[lane * 2] >= 0);
      const bool ok1 = (sm_valid[lane * 2 + 1] >= 0);
      const float old_m = sm_m[h];
      const float old_l = sm_l[h];
      float mx = fmaxf(ok0 ? s0 : -1e30f, ok1 ? s1 : -1e30f);
      mx = warp_max_f32(mx);
      const float new_m = fmaxf(old_m, mx);
      const float alpha = (old_l > 0.0f) ? expf(old_m - new_m) : 0.0f;
      const float p0 = (ok0 && new_m > -1e29f) ? expf(s0 - new_m) : 0.0f;
      const float p1 = (ok1 && new_m > -1e29f) ? expf(s1 - new_m) : 0.0f;
      const float l_tile = warp_sum_f32(p0 + p1);
      sm_p[h * 68 + lane * 2] = __float2bfloat16_rn(p0);
      sm_p[h * 68 + lane * 2 + 1] = __float2bfloat16_rn(p1);
      if (lane == 0) {
        sm_m[h] = new_m;
        sm_l[h] = old_l * alpha + l_tile;
        sm_alpha[h] = alpha;
      }
    }
    __syncthreads();

    // 5. Rescale running O accumulator & accumulate PV: [16, 64] @ [64, 512].
    const float a_lo = sm_alpha[g];
    const float a_hi = sm_alpha[g + 8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      acc_o[dt][0] *= a_lo;
      acc_o[dt][1] *= a_lo;
      acc_o[dt][2] *= a_hi;
      acc_o[dt][3] *= a_hi;
    }
    for (int k0 = 0; k0 < kMlaKeys; k0 += 16) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(sm_p + g * 68 + k0 + 2 * c);
      a[1] = *reinterpret_cast<const uint32_t*>(sm_p + (g + 8) * 68 + k0 + 2 * c);
      a[2] = *reinterpret_cast<const uint32_t*>(sm_p + g * 68 + k0 + 2 * c + 8);
      a[3] = *reinterpret_cast<const uint32_t*>(
          sm_p + (g + 8) * 68 + k0 + 2 * c + 8);
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const int d_col = d_warp + dt * 8 + g;
        const uint16_t k00 =
            __bfloat16_as_ushort(sm_k[(k0 + 2 * c) * kMlaStride + d_col]);
        const uint16_t k01 =
            __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 1) * kMlaStride + d_col]);
        const uint16_t k10 =
            __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 8) * kMlaStride + d_col]);
        const uint16_t k11 =
            __bfloat16_as_ushort(sm_k[(k0 + 2 * c + 9) * kMlaStride + d_col]);
        const uint32_t b0 =
            static_cast<uint32_t>(k00) | (static_cast<uint32_t>(k01) << 16);
        const uint32_t b1 =
            static_cast<uint32_t>(k10) | (static_cast<uint32_t>(k11) << 16);
        mma_m16n8k16_bf16(acc_o[dt], a, b0, b1);
      }
    }
  }

  // 6. Fused Attention Sink normalization + BF16 round + Inverse GPT-J RoPE!
  if (tid < n_heads) {
    const float mv = sm_m[tid];
    const float lv = sm_l[tid];
    const float sink_v = __ldg(attn_sink + tid);
    sm_alpha[tid] =
        (lv > 0.0f) ? (1.0f / (lv + expf(sink_v - mv))) : 0.0f;
  }
  __syncthreads();

  const float inv_lo = (g < n_heads) ? sm_alpha[g] : 0.0f;
  const float inv_hi = (g + 8 < n_heads) ? sm_alpha[g + 8] : 0.0f;
  const float* cs_row =
      (apply_inv_rope && d_warp >= kNopeDim)
          ? (cos_sin + static_cast<size_t>(ldg_cg_s64(positions + t)) * 64)
          : nullptr;

#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int d0 = d_warp + dt * 8 + 2 * c;
    float r0 = __bfloat162float(__float2bfloat16_rn(acc_o[dt][0] * inv_lo));
    float r1 = __bfloat162float(__float2bfloat16_rn(acc_o[dt][1] * inv_lo));
    float r2 = __bfloat162float(__float2bfloat16_rn(acc_o[dt][2] * inv_hi));
    float r3 = __bfloat162float(__float2bfloat16_rn(acc_o[dt][3] * inv_hi));
    if (cs_row != nullptr) {
      const int pair = (d0 - kNopeDim) >> 1;
      const float cv = __ldg(cs_row + pair);
      const float sv = __ldg(cs_row + 32 + pair);
      const float nr0 = r0 * cv + r1 * sv;
      const float nr1 = r1 * cv - r0 * sv;
      const float nr2 = r2 * cv + r3 * sv;
      const float nr3 = r3 * cv - r2 * sv;
      r0 = nr0;
      r1 = nr1;
      r2 = nr2;
      r3 = nr3;
    }
    if (g < n_heads) {
      *reinterpret_cast<uint32_t*>(
          out + (static_cast<size_t>(t) * n_heads + g) * kHeadDim + d0) =
          pack_bf16x2(r0, r1);
    }
    if (g + 8 < n_heads) {
      *reinterpret_cast<uint32_t*>(
          out + (static_cast<size_t>(t) * n_heads + (g + 8)) * kHeadDim + d0) =
          pack_bf16x2(r2, r3);
    }
  }
}

// ---- Fused Combine + Attention Sink + Inverse GPT-J RoPE --------------------
//
// Grid: (M * n_heads). Block: 128 threads (each thread owns 4 consecutive dims).

__global__ void sparse_mla_combine_inv_rope_kernel(
    const float* __restrict__ work_o, const float* __restrict__ work_ml,
    const float* __restrict__ attn_sink, const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin, bf16* __restrict__ out, int n_heads,
    int n_splits, bool apply_inv_rope) {
  pdl_launch_dependents();
  const int bh = blockIdx.x;
  const int t = bh / n_heads;
  const int h = bh - t * n_heads;
  const int tid = threadIdx.x;  // 0..127 -> 4 consecutive cols [4*tid..4*tid+3]
  const int col = tid * 4;

  const float sink_v = __ldg(attn_sink + h);
  __shared__ float sm_w[32];  // max 32 splits

  pdl_wait();

  if (tid < 32) {
    float mv = -1e30f;
    float lv = 0.0f;
    if (tid < n_splits) {
      const size_t ml_idx =
          (static_cast<size_t>(t) * n_splits + tid) * 16 + h;
      mv = ldg_cg_f32(work_ml + ml_idx * 2 + 0);
      lv = ldg_cg_f32(work_ml + ml_idx * 2 + 1);
    }
    float mx = warp_max_f32((lv > 0.0f) ? mv : -1e30f);
    const float w_raw = (lv > 0.0f) ? (expf(mv - mx) * lv) : 0.0f;
    const float den = warp_sum_f32(w_raw);
    const float inv = (den > 0.0f) ? (1.0f / (den + expf(sink_v - mx))) : 0.0f;
    // Note: work_o holds unnormalized sum_j exp(s_j - mv) * v_j, so weight is
    // exp(mv - mx) * inv (NOT multiplied by lv!).
    sm_w[tid] = (lv > 0.0f) ? (expf(mv - mx) * inv) : 0.0f;
  }
  __syncthreads();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < n_splits; ++s) {
    const float w = sm_w[s];
    if (w > 0.0f) {
      const float* op =
          work_o + ((static_cast<size_t>(t) * n_splits + s) * 16 + h) * kHeadDim +
          col;
      const uint4 ou = ldg_cg_u4(reinterpret_cast<const uint4*>(op));
      const float4 of = *reinterpret_cast<const float4*>(&ou);
      acc[0] = fmaf(w, of.x, acc[0]);
      acc[1] = fmaf(w, of.y, acc[1]);
      acc[2] = fmaf(w, of.z, acc[2]);
      acc[3] = fmaf(w, of.w, acc[3]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
  }
  if (apply_inv_rope && col >= kNopeDim) {
    const int64_t pos = ldg_cg_s64(positions + t);
    const int pair0 = (col - kNopeDim) >> 1;
    const float* cs = cos_sin + pos * 64 + pair0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float c = __ldg(cs + i);
      const float s = __ldg(cs + 32 + i);
      const float xe = acc[2 * i];
      const float xo = acc[2 * i + 1];
      // Inverse GPT-J RoPE (conjugate): xe*c + xo*s, xo*c - xe*s
      acc[2 * i] = xe * c + xo * s;
      acc[2 * i + 1] = xo * c - xe * s;
    }
  }
  // Contiguous [M, n_heads, 512] == [M, n_local_groups, 4096] for wo_a!
  bf16* dst = out + (static_cast<size_t>(t) * n_heads + h) * kHeadDim + col;
  uint2 pk;
  pk.x = pack_bf16x2(acc[0], acc[1]);
  pk.y = pack_bf16x2(acc[2], acc[3]);
  *reinterpret_cast<uint2*>(dst) = pk;
}

// ---- Indexer K Insert & Q RoPE+Quant ----------------------------------------

__device__ __forceinline__ void apply_fp4_ue8m0_inplace_4(float (&v)[4],
                                                          int lane_in_8) {
  // 8 threads = 32 dims -> compute max over 8 threads, quant/dequant E2M1.
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                     fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  float inv_s = 1.0f;
  const uint8_t ue =
      compute_ue8m0_scale(amax, 6.0f, 6.0f * 1.17549435e-38f, inv_s);
  const float s = e8m0_to_float(ue);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t code =
        quant_f32_to_e2m1(fminf(fmaxf(v[i] * inv_s, -6.0f), 6.0f));
    v[i] = __bfloat162float(__float2bfloat16_rn(dequant_e2m1_scalar(code) * s));
  }
  (void)lane_in_8;
}

__device__ __forceinline__ void indexer_k_insert_impl(
    const bf16* __restrict__ k_raw, const bf16* __restrict__ k_norm_w,
    float eps, uint8_t* __restrict__ k_fp8, float* __restrict__ k_scale,
    int start_comp_idx, int n_emitted, int ratio,
    const float* __restrict__ cos_sin, bool simulate_fp4, int64_t rope_offset) {
  const int j = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 -> 4 dims each (128 dims total)
  if (j >= n_emitted || lane >= 32) return;

  const bf16* src = k_raw + static_cast<size_t>(j) * kIndexHeadDim + lane * 4;
  const uint2 raw = ldg_cg_u2(reinterpret_cast<const uint2*>(src));
  const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(hh[0]);
  const float2 f1 = __bfloat1622float2(hh[1]);
  float v[4] = {f0.x, f0.y, f1.x, f1.y};
  float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
  ss = warp_sum_f32(ss);
  const float rs = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float w = __bfloat162float(__ldg(k_norm_w + lane * 4 + i));
    v[i] = __bfloat162float(__float2bfloat16_rn(v[i] * rs * w));
  }

  const int comp_slot = start_comp_idx + j;
  // RoPE on last 64 dims (lanes 16..31)
  if (lane >= 16) {
    const int64_t pos = static_cast<int64_t>(comp_slot) * ratio + rope_offset;
    const float* cs = cos_sin + pos * 64 + (lane - 16) * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float c = __ldg(cs + i);
      const float s = __ldg(cs + 32 + i);
      const float xe = v[2 * i];
      const float xo = v[2 * i + 1];
      v[2 * i] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * s));
      v[2 * i + 1] = __bfloat162float(__float2bfloat16_rn(xe * s + xo * c));
    }
  }
  if (simulate_fp4) {
    apply_fp4_ue8m0_inplace_4(v, lane & 7);
  }
  // Per-token FP8 quant (128 dims)
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                     fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = warp_max_f32(amax);
  const float sc = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  const float inv_sc = 1.0f / sc;
  const uint32_t q4 = cvt_f32x4_to_e4m3x4(
      fminf(fmaxf(v[0] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[1] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[2] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[3] * inv_sc, -448.0f), 448.0f));
  reinterpret_cast<uint32_t*>(k_fp8 + static_cast<size_t>(comp_slot) *
                                          kIndexHeadDim)[lane] = q4;
  if (lane == 0) k_scale[comp_slot] = sc;
}

__global__ void indexer_k_insert_kernel(
    const bf16* __restrict__ k_raw, const bf16* __restrict__ k_norm_w,
    float eps, uint8_t* __restrict__ k_fp8, float* __restrict__ k_scale,
    int start_comp_idx, int n_emitted, int ratio,
    const float* __restrict__ cos_sin, bool simulate_fp4, int64_t rope_offset) {
  indexer_k_insert_impl(k_raw, k_norm_w, eps, k_fp8, k_scale, start_comp_idx,
                        n_emitted, ratio, cos_sin, simulate_fp4, rope_offset);
}

__global__ void indexer_k_insert_devpos_kernel(
    const bf16* __restrict__ k_raw, const bf16* __restrict__ k_norm_w,
    float eps, uint8_t* __restrict__ k_fp8, float* __restrict__ k_scale,
    const int* __restrict__ d_start_pos, int m, int ratio,
    const float* __restrict__ cos_sin, bool simulate_fp4,
    const int64_t* __restrict__ d_rope_offset) {
  const int start_pos = ldg_cg_s32(d_start_pos);
  const int64_t rope_offset = d_rope_offset ? ldg_cg_s64(d_rope_offset) : 0;
  const int start_comp_idx = start_pos / ratio;
  const int n_emitted = ((start_pos + m) / ratio) - start_comp_idx;
  indexer_k_insert_impl(k_raw, k_norm_w, eps, k_fp8, k_scale, start_comp_idx,
                        n_emitted, ratio, cos_sin, simulate_fp4, rope_offset);
}

__global__ void indexer_q_rope_quant_kernel(
    const bf16* __restrict__ q_bf16, uint8_t* __restrict__ q_fp8,
    float* __restrict__ q_scale, const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin, int m, bool simulate_fp4) {
  const int th = blockIdx.x;  // t * 32 + h
  const int lane = threadIdx.x;
  if (th >= m * kIndexHeads || lane >= 32) return;
  const int t = th / kIndexHeads;

  const bf16* src = q_bf16 + static_cast<size_t>(th) * kIndexHeadDim + lane * 4;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(src[i]);

  if (lane >= 16) {
    const int64_t pos = positions[t];
    const float* cs = cos_sin + pos * 64 + (lane - 16) * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float c = __ldg(cs + i);
      const float s = __ldg(cs + 32 + i);
      const float xe = v[2 * i];
      const float xo = v[2 * i + 1];
      v[2 * i] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * s));
      v[2 * i + 1] = __bfloat162float(__float2bfloat16_rn(xe * s + xo * c));
    }
  }
  if (simulate_fp4) {
    apply_fp4_ue8m0_inplace_4(v, lane & 7);
  }
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                     fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = warp_max_f32(amax);
  const float sc = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  const float inv_sc = 1.0f / sc;
  const uint32_t q4 = cvt_f32x4_to_e4m3x4(
      fminf(fmaxf(v[0] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[1] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[2] * inv_sc, -448.0f), 448.0f),
      fminf(fmaxf(v[3] * inv_sc, -448.0f), 448.0f));
  reinterpret_cast<uint32_t*>(q_fp8 + static_cast<size_t>(th) *
                                          kIndexHeadDim)[lane] = q4;
  if (lane == 0) q_scale[th] = sc;
}

// ---- SM90 FP8 TensorCore Indexer Logits (mma.sync.aligned.m16n8k32) ---------
//
// Each CTA (4 warps = 128 threads) owns 64 positions (16 positions/warp) and
// processes a chunk of up to 8 query tokens (sharing each K tile across all
// verify tokens!).
// Grid: (ceil(max_comp_len / 64), ceil(M / 8)).

template <bool kMasked>
__global__ void __launch_bounds__(128, 4) indexer_logits_fp8_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
    const float* __restrict__ weights, const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale, const int* __restrict__ comp_lens,
    const uint32_t* __restrict__ cand_bits, int cand_bits_stride,
    float* __restrict__ logits_out, int logits_stride,
    float* __restrict__ bmax_out, int bmax_stride, int max_comp_len, int m) {
  pdl_launch_dependents();
  const int p_tile = blockIdx.x;  // 64 positions
  const int m_tile = blockIdx.y;  // 8 tokens
  const int m0 = m_tile * 8;
  const int m_rem = min(8, m - m0);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  const int p_base = p_tile * 64 + warp * 16;

  // Stage Q[m_rem, 32, 128] (max 8 * 4 KB = 32 KB) + eff_w[m_rem, 32] in SMEM.
  __shared__ uint8_t sm_q[8 * kIndexHeads * kIndexHeadDim];
  __shared__ float sm_ew[8 * kIndexHeads];
  __shared__ int sm_lens[8];

  pdl_wait();

  if (tid < m_rem) sm_lens[tid] = ldg_cg_s32(comp_lens + m0 + tid);
  for (int i = tid; i < m_rem * kIndexHeads; i += 128) {
    const int t = m0 + (i / kIndexHeads);
    const int h = i % kIndexHeads;
    sm_ew[i] = ldg_cg_f32(q_scale + t * kIndexHeads + h) *
               ldg_cg_f32(weights + t * kIndexHeads + h);
  }
  const int q_u4 = (m_rem * kIndexHeads * kIndexHeadDim) / 16;
  const uint4* q_src = reinterpret_cast<const uint4*>(
      q_fp8 + static_cast<size_t>(m0) * kIndexHeads * kIndexHeadDim);
  uint4* q_dst = reinterpret_cast<uint4*>(sm_q);
  for (int i = tid; i < q_u4; i += 128) {
    q_dst[i] = ldg_cg_u4(q_src + i);
  }
  __syncthreads();

  // Check if any token in this CTA can reach p_base.
  int lmax = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < m_rem) lmax = max(lmax, sm_lens[t]);
  }
  if (p_base >= lmax) {
    if (c == 0) {
      for (int t = 0; t < m_rem; ++t) {
        const int p0 = p_base + g;
        const int p1 = p0 + 8;
        if (p0 < logits_stride)
          logits_out[static_cast<size_t>(m0 + t) * logits_stride + p0] =
              -INFINITY;
        if (p1 < logits_stride)
          logits_out[static_cast<size_t>(m0 + t) * logits_stride + p1] =
              -INFINITY;
      }
    }
    return;
  }

  // Load 16 K rows x 128 B into registers (16 uint32 per lane = 4 k-steps x 4 regs).
  const int p0 = p_base + g;
  const int p1 = p0 + 8;
  const bool v0 = (p0 < max_comp_len);
  const bool v1 = (p1 < max_comp_len);

  // Wave 165: In masked layers (L > 20), check candidate bitmap across the
  // chunk's <=8 tokens FIRST so completely masked-out 16-position warp tiles
  // skip all 16 global FP8 K loads (~2x-4x less HBM3 traffic at 32K-64K ctx)!
  if constexpr (kMasked) {
    bool any_hit0 = false;
    bool any_hit1 = false;
    for (int t = 0; t < m_rem; ++t) {
      const int seq_len = sm_lens[t];
      if (p0 < seq_len) {
        const uint32_t bw = ldg_cg_u32(
            cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
            (p0 >> 8));
        if (((bw >> ((p0 >> 3) & 31)) & 1u) != 0u) any_hit0 = true;
      }
      if (p1 < seq_len) {
        const uint32_t bw = ldg_cg_u32(
            cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
            (p1 >> 8));
        if (((bw >> ((p1 >> 3) & 31)) & 1u) != 0u) any_hit1 = true;
      }
    }
    if (!__any_sync(0xFFFFFFFFu, any_hit0 || any_hit1)) {
      if (c == 0) {
        for (int t = 0; t < m_rem; ++t) {
          if (p0 < logits_stride)
            logits_out[static_cast<size_t>(m0 + t) * logits_stride + p0] =
                -INFINITY;
          if (p1 < logits_stride)
            logits_out[static_cast<size_t>(m0 + t) * logits_stride + p1] =
                -INFINITY;
        }
      }
      return;
    }
  }

  const float ks0 = v0 ? ldg_cg_f32(k_scale + p0) : 0.0f;
  const float ks1 = v1 ? ldg_cg_f32(k_scale + p1) : 0.0f;

  uint32_t ka[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k_off = ks * 32 + 4 * c;
    ka[ks][0] = v0 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                         k_fp8 + static_cast<size_t>(p0) * kIndexHeadDim + k_off))
                   : 0u;
    ka[ks][1] = v1 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                         k_fp8 + static_cast<size_t>(p1) * kIndexHeadDim + k_off))
                   : 0u;
    ka[ks][2] = v0 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                         k_fp8 + static_cast<size_t>(p0) * kIndexHeadDim +
                         k_off + 16))
                   : 0u;
    ka[ks][3] = v1 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                         k_fp8 + static_cast<size_t>(p1) * kIndexHeadDim +
                         k_off + 16))
                   : 0u;
  }

  // Loop over tokens in this chunk, accumulating over 4 head-groups of 8 heads.
  for (int t = 0; t < m_rem; ++t) {
    const int seq_len = sm_lens[t];
    bool ok0 = (p0 < seq_len);
    bool ok1 = (p1 < seq_len);
    if constexpr (kMasked) {
      if (ok0) {
        const uint32_t bw = ldg_cg_u32(
            cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
            (p0 >> 8));
        if (((bw >> ((p0 >> 3) & 31)) & 1u) == 0u) ok0 = false;
      }
      if (ok1) {
        const uint32_t bw = ldg_cg_u32(
            cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
            (p1 >> 8));
        if (((bw >> ((p1 >> 3) & 31)) & 1u) == 0u) ok1 = false;
      }
    }

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (__any_sync(0xFFFFFFFFu, ok0 || ok1)) {
      const uint8_t* qt = sm_q + t * (kIndexHeads * kIndexHeadDim);
      const float* ewt = sm_ew + t * kIndexHeads;
#pragma unroll
      for (int hg = 0; hg < 4; ++hg) {
        const int h0 = hg * 8;
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k_off = ks * 32 + 4 * c;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
              qt + (h0 + g) * kIndexHeadDim + k_off);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
              qt + (h0 + g) * kIndexHeadDim + k_off + 16);
          mma_m16n8k32_e4m3(dot, ka[ks], b0, b1);
        }
        const float ew_even = ewt[h0 + 2 * c];
        const float ew_odd = ewt[h0 + 2 * c + 1];
        sum0 = fmaf(fmaxf(dot[0] * ks0, 0.0f), ew_even, sum0);
        sum0 = fmaf(fmaxf(dot[1] * ks0, 0.0f), ew_odd, sum0);
        sum1 = fmaf(fmaxf(dot[2] * ks1, 0.0f), ew_even, sum1);
        sum1 = fmaf(fmaxf(dot[3] * ks1, 0.0f), ew_odd, sum1);
      }
      // Quad-shuffle over c=0..3 sums all 32 heads for p0 and p1.
      sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
      sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
      sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
      sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
    }

    const float out0 = ok0 ? sum0 : -INFINITY;
    const float out1 = ok1 ? sum1 : -INFINITY;
    if (c == 0) {
      if (p0 < logits_stride) {
        logits_out[static_cast<size_t>(m0 + t) * logits_stride + p0] = out0;
      }
      if (p1 < logits_stride) {
        logits_out[static_cast<size_t>(m0 + t) * logits_stride + p1] = out1;
      }
    }
    if constexpr (!kMasked) {
      if (bmax_out != nullptr) {
        float bm0 = out0, bm1 = out1;
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 4));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 8));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 16));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 4));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 8));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 16));
        if (lane == 0) {
          const int b0 = p0 >> 3;
          const int b1 = p1 >> 3;
          if (b0 < bmax_stride) {
            bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b0] = bm0;
          }
          if (b1 < bmax_stride) {
            bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b1] = bm1;
          }
        }
      }
    }
  }
}

// Persistent fixed-grid SM90 FP8 TensorCore Indexer Logits for CUDA Graphs:
//   Grid: (kPersistentPTiles = 78, ceil(M / 8), 1), Block: 128 threads.
//   Stages Q[m_rem, 32, 128] ONCE into SMEM and loops persistently over
//   p_tile = blockIdx.x, blockIdx.x + gridDim.x, ... < ceil(lmax / 64).
//   Zero host-side max_comp_len dependency; early-exits unused CTAs before
//   reading Q when lmax <= blockIdx.x * 64 (e.g. comp_len == 0 or short ctx!).
constexpr int kIndexerPersistentPTiles = 78;

template <bool kMasked>
__global__ void __launch_bounds__(128, 4) indexer_logits_fp8_persistent_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
    const float* __restrict__ weights, const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale, const int* __restrict__ comp_lens,
    const uint32_t* __restrict__ cand_bits, int cand_bits_stride,
    float* __restrict__ logits_out, int logits_stride,
    float* __restrict__ bmax_out, int bmax_stride, int cache_cap, int m) {
  pdl_launch_dependents();
  const int m_tile = blockIdx.y;  // 8 tokens
  const int m0 = m_tile * 8;
  const int m_rem = min(8, m - m0);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  __shared__ uint8_t sm_q[8 * kIndexHeads * kIndexHeadDim];
  __shared__ float sm_ew[8 * kIndexHeads];
  __shared__ int sm_lens[8];

  pdl_wait();

  if (tid < m_rem) {
    const int lv = ldg_cg_s32(comp_lens + m0 + tid);
    sm_lens[tid] = max(0, min(lv, cache_cap));
  }
  __syncthreads();

  int lmax = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < m_rem) lmax = max(lmax, sm_lens[t]);
  }
  const int n_p_tiles = (lmax + 63) >> 6;
  if (static_cast<int>(blockIdx.x) >= n_p_tiles) return;

  // Stage Q & eff_w ONCE and reuse across all persistent p_tile iterations!
  for (int i = tid; i < m_rem * kIndexHeads; i += 128) {
    const int t = m0 + (i / kIndexHeads);
    const int h = i % kIndexHeads;
    sm_ew[i] = ldg_cg_f32(q_scale + t * kIndexHeads + h) *
               ldg_cg_f32(weights + t * kIndexHeads + h);
  }
  const int q_u4 = (m_rem * kIndexHeads * kIndexHeadDim) / 16;
  const uint4* q_src = reinterpret_cast<const uint4*>(
      q_fp8 + static_cast<size_t>(m0) * kIndexHeads * kIndexHeadDim);
  uint4* q_dst = reinterpret_cast<uint4*>(sm_q);
  for (int i = tid; i < q_u4; i += 128) {
    q_dst[i] = ldg_cg_u4(q_src + i);
  }
  __syncthreads();

  for (int p_tile = static_cast<int>(blockIdx.x); p_tile < n_p_tiles;
       p_tile += static_cast<int>(gridDim.x)) {
    const int p_base = p_tile * 64 + warp * 16;
    if (p_base >= lmax) {
      if (c == 0) {
        const int p0 = p_base + g;
        const int p1 = p0 + 8;
        for (int t = 0; t < m_rem; ++t) {
          if (p0 < logits_stride)
            logits_out[static_cast<size_t>(m0 + t) * logits_stride + p0] =
                -INFINITY;
          if (p1 < logits_stride)
            logits_out[static_cast<size_t>(m0 + t) * logits_stride + p1] =
                -INFINITY;
        }
      }
      continue;
    }

    const int p0 = p_base + g;
    const int p1 = p0 + 8;
    const bool v0 = (p0 < lmax);
    const bool v1 = (p1 < lmax);
    const float ks0 = v0 ? ldg_cg_f32(k_scale + p0) : 0.0f;
    const float ks1 = v1 ? ldg_cg_f32(k_scale + p1) : 0.0f;

    uint32_t ka[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_off = ks * 32 + 4 * c;
      ka[ks][0] = v0 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                           k_fp8 + static_cast<size_t>(p0) * kIndexHeadDim + k_off))
                     : 0u;
      ka[ks][1] = v1 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                           k_fp8 + static_cast<size_t>(p1) * kIndexHeadDim + k_off))
                     : 0u;
      ka[ks][2] = v0 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                           k_fp8 + static_cast<size_t>(p0) * kIndexHeadDim +
                           k_off + 16))
                     : 0u;
      ka[ks][3] = v1 ? ldg_cg_u32(reinterpret_cast<const uint32_t*>(
                           k_fp8 + static_cast<size_t>(p1) * kIndexHeadDim +
                           k_off + 16))
                     : 0u;
    }

    for (int t = 0; t < m_rem; ++t) {
      const int seq_len = sm_lens[t];
      bool ok0 = (p0 < seq_len);
      bool ok1 = (p1 < seq_len);
      if constexpr (kMasked) {
        if (ok0) {
          const uint32_t bw = ldg_cg_u32(
              cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
              (p0 >> 8));
          if (((bw >> ((p0 >> 3) & 31)) & 1u) == 0u) ok0 = false;
        }
        if (ok1) {
          const uint32_t bw = ldg_cg_u32(
              cand_bits + static_cast<size_t>(m0 + t) * cand_bits_stride +
              (p1 >> 8));
          if (((bw >> ((p1 >> 3) & 31)) & 1u) == 0u) ok1 = false;
        }
      }

      float sum0 = 0.0f;
      float sum1 = 0.0f;
      if (__any_sync(0xFFFFFFFFu, ok0 || ok1)) {
        const uint8_t* qt = sm_q + t * (kIndexHeads * kIndexHeadDim);
        const float* ewt = sm_ew + t * kIndexHeads;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
          const int h0 = hg * 8;
          float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 32 + 4 * c;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                qt + (h0 + g) * kIndexHeadDim + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                qt + (h0 + g) * kIndexHeadDim + k_off + 16);
            mma_m16n8k32_e4m3(dot, ka[ks], b0, b1);
          }
          const float ew_even = ewt[h0 + 2 * c];
          const float ew_odd = ewt[h0 + 2 * c + 1];
          sum0 = fmaf(fmaxf(dot[0] * ks0, 0.0f), ew_even, sum0);
          sum0 = fmaf(fmaxf(dot[1] * ks0, 0.0f), ew_odd, sum0);
          sum1 = fmaf(fmaxf(dot[2] * ks1, 0.0f), ew_even, sum1);
          sum1 = fmaf(fmaxf(dot[3] * ks1, 0.0f), ew_odd, sum1);
        }
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
      }

      const float out0 = ok0 ? sum0 : -INFINITY;
      const float out1 = ok1 ? sum1 : -INFINITY;
      if (c == 0) {
        if (p0 < logits_stride) {
          logits_out[static_cast<size_t>(m0 + t) * logits_stride + p0] = out0;
        }
        if (p1 < logits_stride) {
          logits_out[static_cast<size_t>(m0 + t) * logits_stride + p1] = out1;
        }
      }
      if constexpr (!kMasked) {
        if (bmax_out != nullptr) {
          float bm0 = out0, bm1 = out1;
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 4));
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 8));
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 16));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 4));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 8));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 16));
          if (lane == 0) {
            const int b0 = p0 >> 3;
            const int b1 = p1 >> 3;
            if (b0 < bmax_stride) {
              bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b0] = bm0;
            }
            if (b1 < bmax_stride) {
              bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b1] = bm1;
            }
          }
        }
      }
    }
  }
}

// ---- Wave 166 SM90 FP8 WGMMA (m64n128k32) Prefill Indexer Logits ------------
//
// Pure C++/CUDA Hopper SM90 FP8 WGMMA TensorCore MQA logits (BQ=8 queries = 256
// heads per 64-key K-tile, 3-stage cp.async.cg pipeline, 128B swizzle,
// coalesced float4 stores, and free in-register 8-key block_max emission).

__device__ __forceinline__ uint64_t idx_wgmma_desc(const void* smem_ptr) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  return (static_cast<uint64_t>(addr >> 4) & 0x3FFFull) | (1ull << 16) |
         (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void idx_cp16(void* dst, const void* src,
                                         bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
               "l"(src), "r"(bytes)
               : "memory");
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n128k32_e4m3_ss(float (&d)[64],
                                                         uint64_t da,
                                                         uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "n"(kScaleD));
#endif
}

constexpr int kIdxWgmmaSmemBytes =
    32768 + 3 * 8192 + 3 * 64 * 4 + 256 * 4 + 512 * 4 + 64;

__global__ void __launch_bounds__(128, 3) indexer_logits_wgmma_bq8_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
    const float* __restrict__ weights, const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale, const int* __restrict__ comp_lens,
    float* __restrict__ logits_out, int logits_stride,
    float* __restrict__ bmax_out, int bmax_stride, int max_comp_len, int m) {
  pdl_launch_dependents();
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int m_rem = min(8, m - m0);
  if (m_rem <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sm_q = smem;                                       // 32 KB (256x128)
  uint8_t* sm_k0 = sm_q + 32768;                              // 3 x 8 KB = 24 KB
  float* sm_ks0 = reinterpret_cast<float*>(sm_k0 + 3 * 8192); // 3 x 64 floats
  float* sm_ew = sm_ks0 + 3 * 64;                             // 256 floats
  float* sm_out = sm_ew + 256;                                // 8 x 64 floats
  int* sm_lens = reinterpret_cast<int*>(sm_out + 512);

  pdl_wait();

  if (tid < 8) {
    sm_lens[tid] =
        (tid < m_rem) ? max(0, min(ldg_cg_s32(comp_lens + m0 + tid), max_comp_len))
                      : 0;
  }
  for (int i = tid; i < m_rem * kIndexHeads; i += 128) {
    const int t = i >> 5;
    const int h = i & 31;
    sm_ew[t * 32 + h] = ldg_cg_f32(q_scale + (m0 + t) * 32 + h) *
                        ldg_cg_f32(weights + (m0 + t) * 32 + h);
  }
  const int q_rows = m_rem * kIndexHeads;
  for (int i = tid; i < 256 * 8; i += 128) {
    const int r = i >> 3;
    const int col16 = i & 7;
    const int sw = col16 ^ (r & 7);
    const bool ok = (r < q_rows);
    idx_cp16(sm_q + (r * 8 + sw) * 16,
             ok ? (q_fp8 + static_cast<size_t>(m0 * 32 + r) * 128 + col16 * 16)
                : q_fp8,
             ok);
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  int lmax = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) lmax = max(lmax, sm_lens[t]);
  const int n_p_tiles = (lmax + 63) >> 6;
  const int tile_start = static_cast<int>(blockIdx.x);
  const int tile_step = static_cast<int>(gridDim.x);
  if (tile_start >= n_p_tiles) return;

  auto issue_k_tile = [&](int stage, int p_tile) {
    const int p_base = p_tile * 64;
    uint8_t* dst_k = sm_k0 + stage * 8192;
    float* dst_ks = sm_ks0 + stage * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int i = tid + it * 128;
      const int r = i >> 3;
      const int col16 = i & 7;
      const int sw = col16 ^ (r & 7);
      const bool ok = (p_base + r < lmax);
      idx_cp16(dst_k + (r * 8 + sw) * 16,
               ok ? (k_fp8 + static_cast<size_t>(p_base + r) * 128 + col16 * 16)
                  : k_fp8,
               ok);
    }
    if (tid < 64) {
      const int p = p_base + tid;
      dst_ks[tid] = (p < lmax) ? ldg_cg_f32(k_scale + p) : 0.0f;
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int n_iters = (n_p_tiles - tile_start + tile_step - 1) / tile_step;
  if (n_iters > 0) issue_k_tile(0, tile_start);
  if (n_iters > 1) issue_k_tile(1, tile_start + tile_step);

  const uint64_t desc_q[2] = {idx_wgmma_desc(sm_q),
                              idx_wgmma_desc(sm_q + 16384)};
  const uint64_t desc_k_base[3] = {idx_wgmma_desc(sm_k0 + 0 * 8192),
                                   idx_wgmma_desc(sm_k0 + 1 * 8192),
                                   idx_wgmma_desc(sm_k0 + 2 * 8192)};

  for (int it = 0; it < n_iters; ++it) {
    const int p_tile = tile_start + it * tile_step;
    const int stage = it % 3;
    if (it + 2 < n_iters) {
      issue_k_tile((it + 2) % 3, tile_start + (it + 2) * tile_step);
    }
    if (it + 2 < n_iters) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (it + 1 < n_iters) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const int row0 = warp * 16 + g;
    const int p0 = p_tile * 64 + row0;
    const int p1 = p0 + 8;
    const float ks0 = (sm_ks0 + stage * 64)[row0];
    const float ks1 = (sm_ks0 + stage * 64)[row0 + 8];
    const uint64_t da = desc_k_base[stage];

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (half * 4 >= m_rem) break;
      float acc[64];
      const uint64_t dq = desc_q[half];
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      wgmma_m64n128k32_e4m3_ss<0>(acc, da + 0, dq + 0);
      wgmma_m64n128k32_e4m3_ss<1>(acc, da + 2, dq + 2);
      wgmma_m64n128k32_e4m3_ss<1>(acc, da + 4, dq + 4);
      wgmma_m64n128k32_e4m3_ss<1>(acc, da + 6, dq + 6);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

#pragma unroll
      for (int tt = 0; tt < 4; ++tt) {
        const int t = half * 4 + tt;
        if (t >= m_rem) break;
        const int seq_len = sm_lens[t];
        const float* ewt = sm_ew + t * 32;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int a0 = tt * 16 + j * 4;
          const float w0 = ewt[j * 8 + c * 2 + 0];
          const float w1 = ewt[j * 8 + c * 2 + 1];
          s0 = fmaf(fmaxf(acc[a0 + 0] * ks0, 0.0f), w0, s0);
          s0 = fmaf(fmaxf(acc[a0 + 1] * ks0, 0.0f), w1, s0);
          s1 = fmaf(fmaxf(acc[a0 + 2] * ks1, 0.0f), w0, s1);
          s1 = fmaf(fmaxf(acc[a0 + 3] * ks1, 0.0f), w1, s1);
        }
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        const float out0 = (p0 < seq_len) ? s0 : -INFINITY;
        const float out1 = (p1 < seq_len) ? s1 : -INFINITY;
        if (c == 0) {
          sm_out[t * 64 + row0] = out0;
          sm_out[t * 64 + row0 + 8] = out1;
        }
        if (bmax_out != nullptr) {
          float bm0 = out0, bm1 = out1;
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 4));
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 8));
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 16));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 4));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 8));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 16));
          if (lane == 0) {
            const int b0 = p0 >> 3;
            const int b1 = p1 >> 3;
            if (b0 < bmax_stride) {
              bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b0] = bm0;
            }
            if (b1 < bmax_stride) {
              bmax_out[static_cast<size_t>(m0 + t) * bmax_stride + b1] = bm1;
            }
          }
        }
      }
    }
    __syncthreads();
    const int st_t = tid >> 4;
    const int st_c4 = (tid & 15) * 4;
    const int gp = p_tile * 64 + st_c4;
    if (st_t < m_rem && gp < logits_stride) {
      if (gp + 3 < logits_stride) {
        *reinterpret_cast<float4*>(
            logits_out + static_cast<size_t>(m0 + st_t) * logits_stride + gp) =
            *reinterpret_cast<const float4*>(sm_out + st_t * 64 + st_c4);
      } else {
        for (int e = 0; e < 4 && gp + e < logits_stride; ++e) {
          logits_out[static_cast<size_t>(m0 + st_t) * logits_stride + gp + e] =
              sm_out[st_t * 64 + st_c4 + e];
        }
      }
    }
    __syncthreads();
  }
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n32k32_e4m3_ss(float (&d)[16],
                                                        uint64_t da,
                                                        uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "n"(kScaleD));
#endif
}

// ---- Wave 166 O(1) Masked Candidate-Block Gather Indexer Logits (WGMMA) -----

constexpr int kCompactMaskedStride = kCandTopkBlocks * kCandBlockSize;  // 16384

__global__ void __launch_bounds__(128, 4) indexer_logits_masked_gather_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
    const float* __restrict__ weights, const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale, const int* __restrict__ comp_lens,
    const int* __restrict__ cand_blocks, float* __restrict__ masked_logits_out,
    int cache_cap, int m) {
  pdl_launch_dependents();
  const int t = static_cast<int>(blockIdx.y);
  if (t >= m) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;

  __shared__ __align__(1024) uint8_t sm_q[32 * 128];     // 4 KB
  __shared__ __align__(1024) uint8_t sm_k[2][64 * 128];  // 16 KB (2 stages)
  __shared__ float sm_ks[2][64];
  __shared__ int sm_p[2][64];
  __shared__ float sm_ew[32];
  __shared__ float sm_out[64];
  __shared__ int sm_lp;

  pdl_wait();

  if (tid == 0) {
    sm_lp = max(0, min(ldg_cg_s32(comp_lens + t), cache_cap));
  }
  __syncthreads();
  const int lp = sm_lp;
  if (lp <= 0) return;

  const int n_blks_total = min(kCandTopkBlocks, (lp + kCandBlockSize - 1) >> 3);
  const int n_btiles = (n_blks_total + 7) >> 3;
  const int tile_start = static_cast<int>(blockIdx.x);
  const int tile_step = static_cast<int>(gridDim.x);
  if (tile_start >= n_btiles) return;

  if (tid < kIndexHeads) {
    sm_ew[tid] = ldg_cg_f32(q_scale + t * kIndexHeads + tid) *
                 ldg_cg_f32(weights + t * kIndexHeads + tid);
  }
  // Stage Q[t, 32, 128] with 128B swizzle into sm_q
  for (int i = tid; i < 32 * 8; i += 128) {
    const int r = i >> 3;
    const int col16 = i & 7;
    const int sw = col16 ^ (r & 7);
    idx_cp16(sm_q + (r * 8 + sw) * 16,
             q_fp8 + static_cast<size_t>(t * 32 + r) * 128 + col16 * 16, true);
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  float ew[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ew[j * 2 + 0] = sm_ew[j * 8 + c * 2 + 0];
    ew[j * 2 + 1] = sm_ew[j * 8 + c * 2 + 1];
  }

  const int* cb_row = cand_blocks + static_cast<size_t>(t) * kCandTopkBlocks;
  float* out_row =
      masked_logits_out + static_cast<size_t>(t) * kCompactMaskedStride;

  auto issue_btile = [&](int stage, int bt) {
    if (tid < 64) {
      const int bi = bt * 8 + (tid >> 3);
      const int blk = (bi < n_blks_total) ? ldg_cg_s32(cb_row + bi) : -1;
      const int p = (blk >= 0) ? (blk * 8 + (tid & 7)) : -1;
      const bool ok = (p >= 0 && p < lp);
      sm_p[stage][tid] = ok ? p : -1;
      sm_ks[stage][tid] = ok ? ldg_cg_f32(k_scale + p) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int i = tid + it * 128;
      const int r = i >> 3;
      const int col16 = i & 7;
      const int sw = col16 ^ (r & 7);
      const int p = sm_p[stage][r];
      const bool ok = (p >= 0);
      idx_cp16(sm_k[stage] + (r * 8 + sw) * 16,
               ok ? (k_fp8 + static_cast<size_t>(p) * 128 + col16 * 16) : k_fp8,
               ok);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int n_iters = (n_btiles - tile_start + tile_step - 1) / tile_step;
  if (n_iters > 0) issue_btile(0, tile_start);

  const uint64_t desc_q0 = idx_wgmma_desc(sm_q);
  const uint64_t desc_k[2] = {idx_wgmma_desc(sm_k[0]), idx_wgmma_desc(sm_k[1])};

  for (int it = 0; it < n_iters; ++it) {
    const int bt = tile_start + it * tile_step;
    const int stage = it & 1;
    if (it + 1 < n_iters) {
      issue_btile(stage ^ 1, tile_start + (it + 1) * tile_step);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    float acc[16];
    const uint64_t da = desc_k[stage];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    wgmma_m64n32k32_e4m3_ss<0>(acc, da + 0, desc_q0 + 0);
    wgmma_m64n32k32_e4m3_ss<1>(acc, da + 2, desc_q0 + 2);
    wgmma_m64n32k32_e4m3_ss<1>(acc, da + 4, desc_q0 + 4);
    wgmma_m64n32k32_e4m3_ss<1>(acc, da + 6, desc_q0 + 6);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    const int row0 = warp * 16 + g;
    const bool ok0 = (sm_p[stage][row0] >= 0);
    const bool ok1 = (sm_p[stage][row0 + 8] >= 0);
    const float ks0 = sm_ks[stage][row0];
    const float ks1 = sm_ks[stage][row0 + 8];
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s0 = fmaf(fmaxf(acc[j * 4 + 0] * ks0, 0.0f), ew[j * 2 + 0], s0);
      s0 = fmaf(fmaxf(acc[j * 4 + 1] * ks0, 0.0f), ew[j * 2 + 1], s0);
      s1 = fmaf(fmaxf(acc[j * 4 + 2] * ks1, 0.0f), ew[j * 2 + 0], s1);
      s1 = fmaf(fmaxf(acc[j * 4 + 3] * ks1, 0.0f), ew[j * 2 + 1], s1);
    }
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
    if (c == 0) {
      sm_out[row0] = ok0 ? s0 : -INFINITY;
      sm_out[row0 + 8] = ok1 ? s1 : -INFINITY;
    }
    __syncthreads();
    if (tid < 16) {
      const int j = bt * 64 + tid * 4;
      if (j + 3 < kCompactMaskedStride) {
        *reinterpret_cast<float4*>(out_row + j) =
            *reinterpret_cast<const float4*>(sm_out + tid * 4);
      }
    }
    __syncthreads();
  }
}

// ---- Single-CTA Linear-Histogram Top-K / Candidate Block Selector -----------
//
// Pure CUDA C++ port of SuperInfer's IdxSelect2:
//   - 512 threads/CTA, 1 CTA per row, 4096-bin linear histogram over [min, max]
//   - Mode kBlockMode == true:  block maxima over block_size=8, newest block
//     (comp_len-1)/8 pinned to +inf, writes cand_blocks [m, K] + cand_bits bitmap.
//   - Mode kBlockMode == false: raw position logits, selects top-K (512),
//     sorts ascending by position index, pads unreachable entries with -1.

constexpr int kSelThreads = 512;
constexpr int kSelBins = 4096;
constexpr int kSelCandCap = 1024;

__device__ __forceinline__ int sel_bin(float v, float lo, float sc) {
  if (isinf(v) && v > 0.0f) return kSelBins - 1;
  if (!(v > -INFINITY)) return 0;
  const float x = (v - lo) * sc;
  return 1 + static_cast<int>(fminf(fmaxf(x, 0.0f), static_cast<float>(kSelBins - 3)));
}

__device__ __forceinline__ float block_max_f32(float x, float* sm_red, int tid,
                                               int lane, int warp) {
  x = warp_max_f32(x);
  if (lane == 0) sm_red[warp] = x;
  __syncthreads();
  float y = sm_red[0];
#pragma unroll
  for (int w = 1; w < kSelThreads / 32; ++w) y = fmaxf(y, sm_red[w]);
  __syncthreads();
  return y;
}

__device__ __forceinline__ int block_excl_scan_i32(int c, int* sm_wsum,
                                                   int lane, int warp) {
  int inc = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += y;
  }
  if (lane == 31) sm_wsum[warp] = inc;
  __syncthreads();
  int wo = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    if (w < warp) wo += sm_wsum[w];
  }
  __syncthreads();
  return wo + inc - c;
}

// Deterministic ascending-index fill of the first `k` positions i in [0,L) for
// which pred(i) is true, writing them to sm_so[base .. base+k). Block scan is
// ordered by index blocks of kSelThreads, so ties resolve to lowest index.
template <class Pred>
__device__ void fill_first_ascending(int L, int k, int base, int* sm_so,
                                     int* sm_wsum, int tid, int lane, int warp,
                                     Pred pred) {
  int done = 0;
  for (int b = 0; b < L && done < k; b += kSelThreads) {
    const int i = b + tid;
    const int hit = (i < L && pred(i)) ? 1 : 0;
    const int pos = block_excl_scan_i32(hit, sm_wsum, lane, warp);
    if (hit && done + pos < k) sm_so[base + done + pos] = i;
    int blk_total = 0;
#pragma unroll
    for (int w = 0; w < kSelThreads / 32; ++w) blk_total += sm_wsum[w];
    done += blk_total;
    __syncthreads();  // guard sm_wsum reuse by the next scan
  }
}

template <bool kBlockMode>
__global__ void indexer_select_kernel(
    const float* __restrict__ logits, int logits_stride,
    const float* __restrict__ bmax, int bmax_stride,
    const int* __restrict__ comp_lens, int* __restrict__ out_indices,
    int out_stride, uint32_t* __restrict__ cand_bits, int cand_bits_stride,
    int topk) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int sm_hist[kSelBins];
  __shared__ int sm_pre[kSelThreads];
  __shared__ float sm_red[16];
  __shared__ int sm_wsum[16];
  __shared__ int sm_ctl[8];
  __shared__ float sm_cv[kSelCandCap];
  __shared__ int sm_ci[kSelCandCap];
  __shared__ int sm_so[kCandTopkBlocks];

  pdl_wait();

  const int lp = max(0, ldg_cg_s32(comp_lens + t));
  const int L = kBlockMode ? ((lp + kCandBlockSize - 1) / kCandBlockSize) : lp;
  const float* row = logits + static_cast<size_t>(t) * logits_stride;
  const float* brow =
      (bmax != nullptr) ? (bmax + static_cast<size_t>(t) * bmax_stride) : nullptr;
  int* orow = out_indices + static_cast<size_t>(t) * out_stride;

  // Instant zero-length path (comp_lens[t] == 0): zero cand_bits, write all -1,
  // never touch logits or sm_hist!
  if (L <= 0) {
    if constexpr (kBlockMode) {
      for (int i = tid; i < cand_bits_stride; i += kSelThreads) {
        cand_bits[static_cast<size_t>(t) * cand_bits_stride + i] = 0u;
      }
    }
    for (int i = tid; i < topk; i += kSelThreads) orow[i] = -1;
    return;
  }

  // Trivial fast-path BEFORE zeroing sm_hist[4096] (critical for short/med ctx!).
  if (L <= topk) {
    if constexpr (kBlockMode) {
      for (int i = tid; i < cand_bits_stride; i += kSelThreads) {
        cand_bits[static_cast<size_t>(t) * cand_bits_stride + i] = 0u;
      }
      __syncthreads();
      for (int i = tid; i < topk; i += kSelThreads) {
        const int v = (i < L) ? i : -1;
        orow[i] = v;
        if (v >= 0 && (v >> 5) < cand_bits_stride) {
          atomicOr(cand_bits + static_cast<size_t>(t) * cand_bits_stride +
                       (v >> 5),
                   1u << (v & 31));
        }
      }
    } else {
      for (int i = tid; i < topk; i += kSelThreads) sm_so[i] = -1;
      __syncthreads();
      if (L <= kSelThreads) {
        const bool valid = (tid < L) && (ldg_cg_f32(row + tid) > -INFINITY);
        const int pos = block_excl_scan_i32(valid ? 1 : 0, sm_wsum, lane, warp);
        if (valid) sm_so[pos] = tid;
      } else {
        int cnt = 0;
        for (int i = tid; i < L; i += kSelThreads) {
          if (ldg_cg_f32(row + i) > -INFINITY) ++cnt;
        }
        int pos = block_excl_scan_i32(cnt, sm_wsum, lane, warp);
        for (int i = tid; i < L; i += kSelThreads) {
          if (ldg_cg_f32(row + i) > -INFINITY) sm_so[pos++] = i;
        }
      }
      __syncthreads();
      for (int i = tid; i < topk; i += kSelThreads) orow[i] = sm_so[i];
    }
    return;
  }

  for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
  for (int i = tid; i < topk; i += kSelThreads) sm_so[i] = -1;
  if constexpr (kBlockMode) {
    for (int i = tid; i < cand_bits_stride; i += kSelThreads) {
      cand_bits[static_cast<size_t>(t) * cand_bits_stride + i] = 0u;
    }
  }
  __syncthreads();

  auto eval_item = [&](int i) -> float {
    if constexpr (kBlockMode) {
      if (i == (lp - 1) / kCandBlockSize) return INFINITY;
      if (brow != nullptr) {
        const float v = ldg_cg_f32(brow + i);
        return isnan(v) ? INFINITY : v;
      }
      float mx = -INFINITY;
      bool has_nan = false;
#pragma unroll
      for (int e = 0; e < kCandBlockSize; ++e) {
        const int p = i * kCandBlockSize + e;
        if (p < lp) {
          const float x = ldg_cg_f32(row + p);
          if (isnan(x)) has_nan = true;
          mx = fmaxf(mx, x);
        }
      }
      return has_nan ? INFINITY : mx;
    } else {
      return ldg_cg_f32(row + i);
    }
  };

  // Wave 166 Exact 2-Stage Block-Max Pruning for unmasked topk512 when L > 4096:
  //   Stage 1 scans brow[0..n_blks-1] (8x fewer bytes!) to isolate all blocks in
  //   bins >= bstar_b. If count <= 1024 blocks (<= 8192 logits), Stage 2 loads
  //   ONLY those <= 8192 logits once into registers (vcache2[16]) for 100%
  //   bit-exact global top-512! Falls through to full scan on extreme tie plateaus.
  if constexpr (!kBlockMode) {
    const int n_blks = (lp + kCandBlockSize - 1) / kCandBlockSize;
    if (brow != nullptr && lp > kSelThreads * 8 && n_blks > topk) {
      float bhi = -INFINITY, bnlo = -INFINITY;
      for (int i = tid; i < n_blks; i += kSelThreads) {
        const float v = ldg_cg_f32(brow + i);
        if (v > -INFINITY && v < INFINITY) {
          bhi = fmaxf(bhi, v);
          bnlo = fmaxf(bnlo, -v);
        }
      }
      bhi = block_max_f32(bhi, sm_red, tid, lane, warp);
      const float blo = -block_max_f32(bnlo, sm_red, tid, lane, warp);
      const float bsc =
          (bhi > blo) ? (static_cast<float>(kSelBins - 3) / (bhi - blo)) : 0.0f;
      for (int i = tid; i < n_blks; i += kSelThreads) {
        const float v = ldg_cg_f32(brow + i);
        if (v > -INFINITY) atomicAdd(&sm_hist[sel_bin(v, blo, bsc)], 1);
      }
      __syncthreads();

      constexpr int kBinsPerThr = kSelBins / kSelThreads;
      int bsum = 0;
#pragma unroll
      for (int e = 0; e < kBinsPerThr; ++e) bsum += sm_hist[tid * kBinsPerThr + e];
      sm_pre[kSelThreads - 1 - tid] = bsum;
      __syncthreads();
      const int excl = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
      sm_pre[tid] = excl;
      __syncthreads();
      const int above = sm_pre[kSelThreads - 1 - tid];
      if (tid == 0) {
        sm_ctl[0] = 0;
        sm_ctl[1] = 0;
        sm_ctl[2] = above + bsum;
      }
      if (above < topk && above + bsum >= topk) {
        int acc = above;
        for (int e = kBinsPerThr - 1; e >= 0; --e) {
          const int bi = tid * kBinsPerThr + e;
          const int hv = sm_hist[bi];
          if (acc < topk && acc + hv >= topk) {
            sm_ctl[0] = bi;
            sm_ctl[1] = acc + hv;  // total blocks in bins >= bi
          }
          acc += hv;
        }
      }
      __syncthreads();
      const int b_total_cand =
          (sm_ctl[2] <= topk) ? sm_ctl[2] : sm_ctl[1];
      const int bstar_b = (sm_ctl[2] <= topk) ? 0 : sm_ctl[0];

      if (b_total_cand > 0 && b_total_cand <= kSelCandCap) {
        // Collect candidate block indices into sm_ci[0..b_total_cand-1]
        int cnt_b = 0;
        for (int i = tid; i < n_blks; i += kSelThreads) {
          const float v = ldg_cg_f32(brow + i);
          if (v > -INFINITY && sel_bin(v, blo, bsc) >= bstar_b) ++cnt_b;
        }
        int pb = block_excl_scan_i32(cnt_b, sm_wsum, lane, warp);
        for (int i = tid; i < n_blks; i += kSelThreads) {
          const float v = ldg_cg_f32(brow + i);
          if (v > -INFINITY && sel_bin(v, blo, bsc) >= bstar_b) {
            if (pb < kSelCandCap) sm_ci[pb++] = i;
          }
        }
        for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
        __syncthreads();

        // Stage 2: single-pass register-cached exact top-512 over <= 8192 logits!
        const int n_items = b_total_cand * kCandBlockSize;  // <= 8192
        float vc[16];
        int pc[16];
        float hi2 = -INFINITY, nlo2 = -INFINITY;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const int idx = r * kSelThreads + tid;
          float v = -INFINITY;
          int gp = -1;
          if (idx < n_items) {
            gp = sm_ci[idx >> 3] * kCandBlockSize + (idx & 7);
            if (gp < lp) {
              v = ldg_cg_f32(row + gp);
              if (v > -INFINITY && v < INFINITY) {
                hi2 = fmaxf(hi2, v);
                nlo2 = fmaxf(nlo2, -v);
              }
            } else {
              gp = -1;
            }
          }
          vc[r] = v;
          pc[r] = gp;
        }
        hi2 = block_max_f32(hi2, sm_red, tid, lane, warp);
        const float lo2 = -block_max_f32(nlo2, sm_red, tid, lane, warp);
        const float sc2 = (hi2 > lo2)
                              ? (static_cast<float>(kSelBins - 3) / (hi2 - lo2))
                              : 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          if (pc[r] >= 0 && vc[r] > -INFINITY) {
            atomicAdd(&sm_hist[sel_bin(vc[r], lo2, sc2)], 1);
          }
        }
        __syncthreads();

        int s2 = 0;
#pragma unroll
        for (int e = 0; e < kBinsPerThr; ++e) s2 += sm_hist[tid * kBinsPerThr + e];
        sm_pre[kSelThreads - 1 - tid] = s2;
        __syncthreads();
        const int ex2 = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
        sm_pre[tid] = ex2;
        __syncthreads();
        const int ab2 = sm_pre[kSelThreads - 1 - tid];
        if (tid == 0) {
          sm_ctl[0] = 0;
          sm_ctl[1] = 0;
          sm_ctl[2] = ab2 + s2;
        }
        if (ab2 < topk && ab2 + s2 >= topk) {
          int acc = ab2;
          for (int e = kBinsPerThr - 1; e >= 0; --e) {
            const int bi = tid * kBinsPerThr + e;
            const int hv = sm_hist[bi];
            if (acc < topk && acc + hv >= topk) {
              sm_ctl[0] = bi;
              sm_ctl[1] = topk - acc;
            }
            acc += hv;
          }
        }
        __syncthreads();

        const int tot2 = sm_ctl[2];
        const int bstar2 = (tot2 <= topk) ? 0 : sm_ctl[0];
        const int need2 = (tot2 <= topk) ? 0 : sm_ctl[1];
        const int ngt2 = (tot2 <= topk) ? tot2 : (topk - need2);

        int cgt = 0, ceq = 0;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          if (pc[r] >= 0 && vc[r] > -INFINITY) {
            const int b = sel_bin(vc[r], lo2, sc2);
            if (tot2 <= topk || b > bstar2) ++cgt;
            else if (b == bstar2) ++ceq;
          }
        }
        int pgt = block_excl_scan_i32(cgt, sm_wsum, lane, warp);
        int peq = block_excl_scan_i32(ceq, sm_wsum, lane, warp);
        // Safe to reuse sm_ci/sm_cv now since all pc[r]/vc[r] are in registers!
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          if (pc[r] >= 0 && vc[r] > -INFINITY) {
            const int b = sel_bin(vc[r], lo2, sc2);
            if (tot2 <= topk || b > bstar2) {
              if (pgt < topk) sm_so[pgt++] = pc[r];
            } else if (b == bstar2) {
              if (peq < kSelCandCap) {
                sm_cv[peq] = vc[r];
                sm_ci[peq] = pc[r];
              }
              ++peq;
            }
          }
        }
        if (tid == kSelThreads - 1) sm_ctl[3] = peq;
        __syncthreads();

        const int total_eq2 = sm_ctl[3];
        if (need2 == 0 || total_eq2 <= kSelCandCap) {
          if (need2 > 0 && total_eq2 > 0) {
            for (int c = tid; c < total_eq2; c += kSelThreads) {
              const float v = sm_cv[c];
              const int ii = sm_ci[c];
              int rank = 0;
              for (int d = 0; d < total_eq2; ++d) {
                const float vd = sm_cv[d];
                if (vd > v || (vd == v && sm_ci[d] < ii)) ++rank;
              }
              if (rank < need2 && ngt2 + rank < topk) sm_so[ngt2 + rank] = ii;
            }
          }
          __syncthreads();
          // Bitonic sort ascending on 512 elements in SMEM
          if (tid < 512) {
            const int key = (tid < topk) ? sm_so[tid] : -1;
            sm_so[tid] = (key >= 0) ? key : 0x7FFFFFFF;
          }
          __syncthreads();
          for (int k_sz = 2; k_sz <= 512; k_sz <<= 1) {
            for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
              const int ixj = tid ^ j_step;
              if (ixj > tid) {
                const bool asc = ((tid & k_sz) == 0);
                const int a = sm_so[tid];
                const int b = sm_so[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                  sm_so[tid] = b;
                  sm_so[ixj] = a;
                }
              }
              __syncthreads();
            }
          }
          for (int i = tid; i < topk; i += kSelThreads) {
            const int v = sm_so[i];
            orow[i] = (v == 0x7FFFFFFF) ? -1 : v;
          }
          return;
        }
      }
      // Tie plateau fallback: reset sm_hist/sm_so before full-row scan below.
      for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
      for (int i = tid; i < topk; i += kSelThreads) sm_so[i] = -1;
      __syncthreads();
    }
  }

  // Single-load register-cached fast path for L <= 4096 (8K ctx for topk512,
  // 64K ctx for candidate blocks!): eliminates 3/4 global L2 passes!
  constexpr int kRegCache = 8;
  float vcache[kRegCache];
  const bool use_cache = (L <= kSelThreads * kRegCache);

  // Pass 1: find finite [lo, hi] via PDL-safe cg loads.
  float hi = -INFINITY;
  float nlo = -INFINITY;
  if (use_cache) {
#pragma unroll
    for (int r = 0; r < kRegCache; ++r) {
      const int i = r * kSelThreads + tid;
      float v = -INFINITY;
      if (i < L) {
        v = eval_item(i);
        if (v > -INFINITY && v < INFINITY) {
          hi = fmaxf(hi, v);
          nlo = fmaxf(nlo, -v);
        }
      }
      vcache[r] = v;
    }
  } else {
    for (int i = tid; i < L; i += kSelThreads) {
      const float v = eval_item(i);
      if (v > -INFINITY && v < INFINITY) {
        hi = fmaxf(hi, v);
        nlo = fmaxf(nlo, -v);
      }
    }
  }
  hi = block_max_f32(hi, sm_red, tid, lane, warp);
  const float lo = -block_max_f32(nlo, sm_red, tid, lane, warp);
  const float sc = (hi > lo) ? (static_cast<float>(kSelBins - 3) / (hi - lo))
                             : 0.0f;

  // Pass 2: build 4096-bin linear histogram.
  if (use_cache) {
#pragma unroll
    for (int r = 0; r < kRegCache; ++r) {
      const int i = r * kSelThreads + tid;
      if (i < L) {
        const float v = vcache[r];
        if (kBlockMode || (v > -INFINITY)) {
          atomicAdd(&sm_hist[sel_bin(v, lo, sc)], 1);
        }
      }
    }
  } else {
    for (int i = tid; i < L; i += kSelThreads) {
      const float v = eval_item(i);
      if (!kBlockMode && !(v > -INFINITY)) continue;
      atomicAdd(&sm_hist[sel_bin(v, lo, sc)], 1);
    }
  }
  __syncthreads();

  // Pass 3: descending suffix scan over 4096 bins (8 bins/thread) -> boundary b*.
  constexpr int kBinsPerThr = kSelBins / kSelThreads;  // 8
  int bsum = 0;
#pragma unroll
  for (int e = 0; e < kBinsPerThr; ++e) bsum += sm_hist[tid * kBinsPerThr + e];
  sm_pre[kSelThreads - 1 - tid] = bsum;
  __syncthreads();
  const int excl = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
  sm_pre[tid] = excl;
  __syncthreads();
  const int above = sm_pre[kSelThreads - 1 - tid];
  if (tid == 0) {
    sm_ctl[0] = 0;
    sm_ctl[1] = 0;
    sm_ctl[2] = above + bsum;  // total in bins 0..4095
  }
  if (above < topk && above + bsum >= topk) {
    int acc = above;
    for (int e = kBinsPerThr - 1; e >= 0; --e) {
      const int bi = tid * kBinsPerThr + e;
      const int hv = sm_hist[bi];
      if (acc < topk && acc + hv >= topk) {
        sm_ctl[0] = bi;
        sm_ctl[1] = topk - acc;
      }
      acc += hv;
    }
  }
  __syncthreads();

  const int total_in_hist = sm_ctl[2];
  const int bstar = (total_in_hist <= topk) ? 0 : sm_ctl[0];
  const int need = (total_in_hist <= topk) ? 0 : sm_ctl[1];
  const int ngt = (total_in_hist <= topk) ? total_in_hist : (topk - need);

  // Pass 4: classify items > bstar (take directly) vs == bstar (boundary cand).
  int cnt_gt = 0;
  int cnt_eq = 0;
  if (use_cache) {
#pragma unroll
    for (int r = 0; r < kRegCache; ++r) {
      const int i = r * kSelThreads + tid;
      if (i < L) {
        const float v = vcache[r];
        if (!kBlockMode && !(v > -INFINITY)) continue;
        const int b = sel_bin(v, lo, sc);
        if (total_in_hist <= topk || b > bstar) ++cnt_gt;
        else if (b == bstar) ++cnt_eq;
      }
    }
  } else {
    for (int i = tid; i < L; i += kSelThreads) {
      const float v = eval_item(i);
      if (!kBlockMode && !(v > -INFINITY)) continue;
      const int b = sel_bin(v, lo, sc);
      if (total_in_hist <= topk || b > bstar) {
        ++cnt_gt;
      } else if (b == bstar) {
        ++cnt_eq;
      }
    }
  }
  int pg = block_excl_scan_i32(cnt_gt, sm_wsum, lane, warp);
  int pe = block_excl_scan_i32(cnt_eq, sm_wsum, lane, warp);
  if (use_cache) {
#pragma unroll
    for (int r = 0; r < kRegCache; ++r) {
      const int i = r * kSelThreads + tid;
      if (i < L) {
        const float v = vcache[r];
        if (!kBlockMode && !(v > -INFINITY)) continue;
        const int b = sel_bin(v, lo, sc);
        if (total_in_hist <= topk || b > bstar) {
          if (pg < topk) sm_so[pg++] = i;
        } else if (b == bstar) {
          if (pe < kSelCandCap) {
            sm_cv[pe] = v;
            sm_ci[pe] = i;
          }
          ++pe;
        }
      }
    }
  } else {
    for (int i = tid; i < L; i += kSelThreads) {
      const float v = eval_item(i);
      if (!kBlockMode && !(v > -INFINITY)) continue;
      const int b = sel_bin(v, lo, sc);
      if (total_in_hist <= topk || b > bstar) {
        if (pg < topk) sm_so[pg++] = i;
      } else if (b == bstar) {
        if (pe < kSelCandCap) {
          sm_cv[pe] = v;
          sm_ci[pe] = i;
        }
        ++pe;
      }
    }
  }
  if (tid == kSelThreads - 1) sm_ctl[3] = pe;
  __syncthreads();

  const int total_eq = sm_ctl[3];
  if (need > 0 && total_eq > 0) {
    if (total_eq <= kSelCandCap) {
      for (int c = tid; c < total_eq; c += kSelThreads) {
        const float v = sm_cv[c];
        const int ii = sm_ci[c];
        int rank = 0;
        for (int d = 0; d < total_eq; ++d) {
          const float vd = sm_cv[d];
          if (vd > v || (vd == v && sm_ci[d] < ii)) ++rank;
        }
        if (rank < need && ngt + rank < topk) sm_so[ngt + rank] = ii;
      }
    } else {
      // Boundary bin overflow (>1024 items, e.g. 1M ctx with a 50k tie plateau):
      // refine inside the bin with a second 4096-bin histogram; on an exact tie
      // fill the lowest indices deterministically. All writes stay in sm_so.
      auto is_boundary = [&](int i) {
        const float v = eval_item(i);
        if (!kBlockMode && !(v > -INFINITY)) return false;
        return sel_bin(v, lo, sc) == bstar;
      };
      float sub_hi = -INFINITY, sub_nlo = -INFINITY;
      for (int i = tid; i < L; i += kSelThreads) {
        const float v = eval_item(i);
        if (is_boundary(i) && v > -INFINITY && v < INFINITY) {
          sub_hi = fmaxf(sub_hi, v);
          sub_nlo = fmaxf(sub_nlo, -v);
        }
      }
      sub_hi = block_max_f32(sub_hi, sm_red, tid, lane, warp);
      const float sub_lo = -block_max_f32(sub_nlo, sm_red, tid, lane, warp);

      if (sub_hi <= sub_lo) {
        // Exact tie plateau: lowest `need` indices win.
        fill_first_ascending(L, need, ngt, sm_so, sm_wsum, tid, lane, warp,
                             is_boundary);
      } else {
        for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
        __syncthreads();
        const float sub_sc =
            static_cast<float>(kSelBins - 3) / (sub_hi - sub_lo);
        for (int i = tid; i < L; i += kSelThreads) {
          const float v = eval_item(i);
          if (is_boundary(i))
            atomicAdd(&sm_hist[sel_bin(v, sub_lo, sub_sc)], 1);
        }
        __syncthreads();
        int s2 = 0;
#pragma unroll
        for (int e = 0; e < kBinsPerThr; ++e) s2 += sm_hist[tid * kBinsPerThr + e];
        sm_pre[kSelThreads - 1 - tid] = s2;
        __syncthreads();
        const int ex2 = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
        sm_pre[tid] = ex2;
        __syncthreads();
        const int ab2 = sm_pre[kSelThreads - 1 - tid];
        if (tid == 0) {
          sm_ctl[4] = 0;
          sm_ctl[5] = 0;
        }
        if (ab2 < need && ab2 + s2 >= need) {
          int acc = ab2;
          for (int e = kBinsPerThr - 1; e >= 0; --e) {
            const int bi = tid * kBinsPerThr + e;
            const int hv = sm_hist[bi];
            if (acc < need && acc + hv >= need) {
              sm_ctl[4] = bi;
              sm_ctl[5] = need - acc;
            }
            acc += hv;
          }
        }
        __syncthreads();
        const int b2 = sm_ctl[4];
        const int need2 = sm_ctl[5];
        const int ngt2 = need - need2;
        auto sub_bin = [&](int i) {
          return sel_bin(eval_item(i), sub_lo, sub_sc);
        };
        // All items in sub-bins above b2 are taken (count == ngt2), then the
        // b2 tie resolves to the lowest need2 indices.
        fill_first_ascending(
            L, ngt2, ngt, sm_so, sm_wsum, tid, lane, warp, [&](int i) {
              return is_boundary(i) && sub_bin(i) > b2;
            });
        fill_first_ascending(
            L, need2, ngt + ngt2, sm_so, sm_wsum, tid, lane, warp, [&](int i) {
              return is_boundary(i) && sub_bin(i) == b2;
            });
      }
    }
  }
  __syncthreads();

  if constexpr (!kBlockMode) {
    // Sort selected <= 512 positions ascending (bitonic sort on 512 in SMEM!).
    // Treat -1 as INT_MAX during sort so valid positions come first sorted.
    if (tid < 512) {
      int key = (tid < topk) ? sm_so[tid] : -1;
      sm_so[tid] = (key >= 0) ? key : 0x7FFFFFFF;
    }
    __syncthreads();
    for (int k_sz = 2; k_sz <= 512; k_sz <<= 1) {
      for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
        const int ixj = tid ^ j_step;
        if (ixj > tid) {
          const bool asc = ((tid & k_sz) == 0);
          const int a = sm_so[tid];
          const int b = sm_so[ixj];
          if ((asc && a > b) || (!asc && a < b)) {
            sm_so[tid] = b;
            sm_so[ixj] = a;
          }
        }
        __syncthreads();
      }
    }
    for (int i = tid; i < topk; i += kSelThreads) {
      const int v = sm_so[i];
      orow[i] = (v == 0x7FFFFFFF) ? -1 : v;
    }
  } else {
    for (int i = tid; i < topk; i += kSelThreads) {
      const int v = sm_so[i];
      const int oi = (v >= 0 && v < L) ? v : -1;
      orow[i] = oi;
      if (oi >= 0 && (oi >> 5) < cand_bits_stride) {
        atomicOr(cand_bits + static_cast<size_t>(t) * cand_bits_stride +
                     (oi >> 5),
                 1u << (oi & 31));
      }
    }
  }
}

// ---- Wave 166 O(1) Compact Masked Top-512 Selector --------------------------
//
// Selects top-512 positions strictly from the L2-resident compact buffer
// `masked_logits[t, 0..min(lp, 16384)-1]` (<= 2048 candidate blocks * 8),
// maps each winning compact slot j -> global position cand_blocks[t, j>>3]*8 + (j&7),
// and bitonic-sorts ascending. 100% O(1) in kv_len for BOTH prefill and decode!

__global__ void indexer_select_masked_topk_kernel(
    const float* __restrict__ masked_logits, const int* __restrict__ cand_blocks,
    const int* __restrict__ comp_lens, int* __restrict__ out_indices,
    int out_stride, int topk) {
  pdl_launch_dependents();
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int sm_hist[kSelBins];
  __shared__ int sm_pre[kSelThreads];
  __shared__ float sm_red[16];
  __shared__ int sm_wsum[16];
  __shared__ int sm_ctl[8];
  __shared__ float sm_cv[kSelCandCap];
  __shared__ int sm_ci[kSelCandCap];
  __shared__ int sm_so[kCandTopkBlocks];

  pdl_wait();

  const int lp = max(0, ldg_cg_s32(comp_lens + t));
  int* orow = out_indices + static_cast<size_t>(t) * out_stride;
  if (lp <= 0) {
    for (int i = tid; i < topk; i += kSelThreads) orow[i] = -1;
    return;
  }

  const int n_blks_total = min(kCandTopkBlocks, (lp + kCandBlockSize - 1) >> 3);
  const int L = n_blks_total * kCandBlockSize;  // <= 16384
  const float* row =
      masked_logits + static_cast<size_t>(t) * kCompactMaskedStride;
  const int* cb_row = cand_blocks + static_cast<size_t>(t) * kCandTopkBlocks;

  auto global_pos = [&](int j) -> int {
    const int blk = ldg_cg_s32(cb_row + (j >> 3));
    if (blk < 0) return -1;
    const int p = blk * kCandBlockSize + (j & 7);
    return (p < lp) ? p : -1;
  };

  for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
  for (int i = tid; i < topk; i += kSelThreads) sm_so[i] = -1;
  __syncthreads();

  // Pass 1: [lo, hi] over compact L <= 16384 (<= 32 items/thread, L2 resident!)
  float hi = -INFINITY, nlo = -INFINITY;
  for (int i = tid; i < L; i += kSelThreads) {
    const float v = ldg_cg_f32(row + i);
    if (v > -INFINITY && v < INFINITY) {
      hi = fmaxf(hi, v);
      nlo = fmaxf(nlo, -v);
    }
  }
  hi = block_max_f32(hi, sm_red, tid, lane, warp);
  const float lo = -block_max_f32(nlo, sm_red, tid, lane, warp);
  const float sc =
      (hi > lo) ? (static_cast<float>(kSelBins - 3) / (hi - lo)) : 0.0f;

  // Pass 2: 4096-bin histogram
  for (int i = tid; i < L; i += kSelThreads) {
    const float v = ldg_cg_f32(row + i);
    if (v > -INFINITY) atomicAdd(&sm_hist[sel_bin(v, lo, sc)], 1);
  }
  __syncthreads();

  constexpr int kBinsPerThr = kSelBins / kSelThreads;
  int bsum = 0;
#pragma unroll
  for (int e = 0; e < kBinsPerThr; ++e) bsum += sm_hist[tid * kBinsPerThr + e];
  sm_pre[kSelThreads - 1 - tid] = bsum;
  __syncthreads();
  const int excl = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
  sm_pre[tid] = excl;
  __syncthreads();
  const int above = sm_pre[kSelThreads - 1 - tid];
  if (tid == 0) {
    sm_ctl[0] = 0;
    sm_ctl[1] = 0;
    sm_ctl[2] = above + bsum;
  }
  if (above < topk && above + bsum >= topk) {
    int acc = above;
    for (int e = kBinsPerThr - 1; e >= 0; --e) {
      const int bi = tid * kBinsPerThr + e;
      const int hv = sm_hist[bi];
      if (acc < topk && acc + hv >= topk) {
        sm_ctl[0] = bi;
        sm_ctl[1] = topk - acc;
      }
      acc += hv;
    }
  }
  __syncthreads();

  const int total_in_hist = sm_ctl[2];
  const int bstar = (total_in_hist <= topk) ? 0 : sm_ctl[0];
  const int need = (total_in_hist <= topk) ? 0 : sm_ctl[1];
  const int ngt = (total_in_hist <= topk) ? total_in_hist : (topk - need);

  int cnt_gt = 0, cnt_eq = 0;
  for (int i = tid; i < L; i += kSelThreads) {
    const float v = ldg_cg_f32(row + i);
    if (!(v > -INFINITY)) continue;
    const int b = sel_bin(v, lo, sc);
    if (total_in_hist <= topk || b > bstar) ++cnt_gt;
    else if (b == bstar) ++cnt_eq;
  }
  int pg = block_excl_scan_i32(cnt_gt, sm_wsum, lane, warp);
  int pe = block_excl_scan_i32(cnt_eq, sm_wsum, lane, warp);
  for (int i = tid; i < L; i += kSelThreads) {
    const float v = ldg_cg_f32(row + i);
    if (!(v > -INFINITY)) continue;
    const int b = sel_bin(v, lo, sc);
    if (total_in_hist <= topk || b > bstar) {
      if (pg < topk) sm_so[pg++] = global_pos(i);
    } else if (b == bstar) {
      if (pe < kSelCandCap) {
        sm_cv[pe] = v;
        sm_ci[pe] = global_pos(i);
      }
      ++pe;
    }
  }
  if (tid == kSelThreads - 1) sm_ctl[3] = pe;
  __syncthreads();

  const int total_eq = sm_ctl[3];
  if (need > 0 && total_eq > 0) {
    if (total_eq <= kSelCandCap) {
      for (int c = tid; c < total_eq; c += kSelThreads) {
        const float v = sm_cv[c];
        const int ii = sm_ci[c];
        int rank = 0;
        for (int d = 0; d < total_eq; ++d) {
          const float vd = sm_cv[d];
          if (vd > v || (vd == v && sm_ci[d] < ii)) ++rank;
        }
        if (rank < need && ngt + rank < topk) sm_so[ngt + rank] = ii;
      }
    } else {
      // Boundary bin overflow refinement over compact L <= 16384
      auto is_boundary = [&](int i) {
        const float v = ldg_cg_f32(row + i);
        if (!(v > -INFINITY)) return false;
        return sel_bin(v, lo, sc) == bstar;
      };
      float sub_hi = -INFINITY, sub_nlo = -INFINITY;
      for (int i = tid; i < L; i += kSelThreads) {
        const float v = ldg_cg_f32(row + i);
        if (is_boundary(i) && v > -INFINITY && v < INFINITY) {
          sub_hi = fmaxf(sub_hi, v);
          sub_nlo = fmaxf(sub_nlo, -v);
        }
      }
      sub_hi = block_max_f32(sub_hi, sm_red, tid, lane, warp);
      const float sub_lo = -block_max_f32(sub_nlo, sm_red, tid, lane, warp);
      if (sub_hi <= sub_lo) {
        int done = 0;
        for (int b = 0; b < L && done < need; b += kSelThreads) {
          const int i = b + tid;
          const int hit = (i < L && is_boundary(i)) ? 1 : 0;
          const int pos = block_excl_scan_i32(hit, sm_wsum, lane, warp);
          if (hit && done + pos < need) sm_so[ngt + done + pos] = global_pos(i);
          int blk_total = 0;
#pragma unroll
          for (int w = 0; w < kSelThreads / 32; ++w) blk_total += sm_wsum[w];
          done += blk_total;
          __syncthreads();
        }
      } else {
        for (int i = tid; i < kSelBins; i += kSelThreads) sm_hist[i] = 0;
        __syncthreads();
        const float sub_sc =
            static_cast<float>(kSelBins - 3) / (sub_hi - sub_lo);
        for (int i = tid; i < L; i += kSelThreads) {
          const float v = ldg_cg_f32(row + i);
          if (is_boundary(i))
            atomicAdd(&sm_hist[sel_bin(v, sub_lo, sub_sc)], 1);
        }
        __syncthreads();
        int s2 = 0;
#pragma unroll
        for (int e = 0; e < kBinsPerThr; ++e) s2 += sm_hist[tid * kBinsPerThr + e];
        sm_pre[kSelThreads - 1 - tid] = s2;
        __syncthreads();
        const int ex2 = block_excl_scan_i32(sm_pre[tid], sm_wsum, lane, warp);
        sm_pre[tid] = ex2;
        __syncthreads();
        const int ab2 = sm_pre[kSelThreads - 1 - tid];
        if (tid == 0) {
          sm_ctl[4] = 0;
          sm_ctl[5] = 0;
        }
        if (ab2 < need && ab2 + s2 >= need) {
          int acc = ab2;
          for (int e = kBinsPerThr - 1; e >= 0; --e) {
            const int bi = tid * kBinsPerThr + e;
            const int hv = sm_hist[bi];
            if (acc < need && acc + hv >= need) {
              sm_ctl[4] = bi;
              sm_ctl[5] = need - acc;
            }
            acc += hv;
          }
        }
        __syncthreads();
        const int b2 = sm_ctl[4];
        const int need2 = sm_ctl[5];
        const int ngt2 = need - need2;
        int done1 = 0;
        for (int b = 0; b < L && done1 < ngt2; b += kSelThreads) {
          const int i = b + tid;
          const int hit =
              (i < L && is_boundary(i) &&
               sel_bin(ldg_cg_f32(row + i), sub_lo, sub_sc) > b2)
                  ? 1
                  : 0;
          const int pos = block_excl_scan_i32(hit, sm_wsum, lane, warp);
          if (hit && done1 + pos < ngt2)
            sm_so[ngt + done1 + pos] = global_pos(i);
          int bt = 0;
#pragma unroll
          for (int w = 0; w < kSelThreads / 32; ++w) bt += sm_wsum[w];
          done1 += bt;
          __syncthreads();
        }
        int done2 = 0;
        for (int b = 0; b < L && done2 < need2; b += kSelThreads) {
          const int i = b + tid;
          const int hit =
              (i < L && is_boundary(i) &&
               sel_bin(ldg_cg_f32(row + i), sub_lo, sub_sc) == b2)
                  ? 1
                  : 0;
          const int pos = block_excl_scan_i32(hit, sm_wsum, lane, warp);
          if (hit && done2 + pos < need2)
            sm_so[ngt + ngt2 + done2 + pos] = global_pos(i);
          int bt = 0;
#pragma unroll
          for (int w = 0; w < kSelThreads / 32; ++w) bt += sm_wsum[w];
          done2 += bt;
          __syncthreads();
        }
      }
    }
  }
  __syncthreads();

  if (tid < 512) {
    const int key = (tid < topk) ? sm_so[tid] : -1;
    sm_so[tid] = (key >= 0) ? key : 0x7FFFFFFF;
  }
  __syncthreads();
  for (int k_sz = 2; k_sz <= 512; k_sz <<= 1) {
    for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
      const int ixj = tid ^ j_step;
      if (ixj > tid) {
        const bool asc = ((tid & k_sz) == 0);
        const int a = sm_so[tid];
        const int b = sm_so[ixj];
        if ((asc && a > b) || (!asc && a < b)) {
          sm_so[tid] = b;
          sm_so[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < topk; i += kSelThreads) {
    const int v = sm_so[i];
    orow[i] = (v == 0x7FFFFFFF) ? -1 : v;
  }
}

}  // namespace

// ---- Host Launchers ---------------------------------------------------------

void launch_dsv41_build_rope_table(float* cos_sin_out, int max_seq_len,
                                   int rope_dim, float base_theta,
                                   int original_seq_len, float factor,
                                   float beta_fast, float beta_slow,
                                   cudaStream_t stream) {
  if (max_seq_len <= 0) return;
  build_rope_table_kernel<<<max_seq_len, rope_dim / 2, 0, stream>>>(
      cos_sin_out, max_seq_len, rope_dim, base_theta, original_seq_len, factor,
      beta_fast, beta_slow);
}

void launch_dsv41_qkv_norm_rope_insert(
    const bf16* qkv_in, int ld_qkv, bf16* qr_out, int ld_qr,
    const bf16* q_norm_w, const bf16* kv_norm_w, float eps,
    SwaKvRecord* swa_cache, const int* swa_slots, const int64_t* positions,
    const float* cos_sin, int m, cudaStream_t stream, bool enable_pdl) {
  if (m <= 0) return;
  launch_pdl(qkv_norm_rope_insert_kernel, dim3(m, 1, 1), dim3(64, 1, 1), 0,
             stream, enable_pdl, qkv_in, ld_qkv, qr_out, ld_qr, q_norm_w,
             kv_norm_w, eps, swa_cache, swa_slots, positions, cos_sin, true);
}

void launch_dsv41_kv_norm_rope_insert(
    const bf16* kv_in, int ld_kv, const bf16* kv_norm_w, float eps,
    SwaKvRecord* swa_cache, const int* swa_slots, const int64_t* positions,
    const float* cos_sin, int m, cudaStream_t stream) {
  if (m <= 0) return;
  qkv_norm_rope_insert_kernel<<<m, 32, 0, stream>>>(
      kv_in, ld_kv, nullptr, 0, nullptr, kv_norm_w, eps, swa_cache, swa_slots,
      positions, cos_sin, false);
}

void launch_dsv41_q_rope(const bf16* q_in, bf16* q_out,
                         const int64_t* positions, const float* cos_sin, int m,
                         int n_heads, cudaStream_t stream, bool enable_pdl) {
  if (m <= 0 || n_heads <= 0) return;
  launch_pdl(q_rope_kernel, dim3(m, 1, 1), dim3(32 * n_heads, 1, 1), 0, stream,
             enable_pdl, q_in, q_out, positions, cos_sin, n_heads);
}

int launch_dsv41_compressor_pool_norm(
    const float* kv_raw, const float* score_raw, float* kv_state,
    float* sc_state, const bf16* norm_w, float eps, bf16* latent_out,
    int start_pos, int m, int ratio, cudaStream_t stream) {
  if (m <= 0 || ratio <= 0) return 0;
  const int n_emitted = ((start_pos + m) / ratio) - (start_pos / ratio);
  compressor_pool_norm_kernel<<<1, kHeadDim, 0, stream>>>(
      kv_raw, score_raw, kv_state, sc_state, norm_w, eps, latent_out, start_pos,
      m, ratio, n_emitted);
  return n_emitted;
}

void launch_dsv41_compressor_pool_norm_devpos(
    const float* kv_raw, const float* score_raw, float* kv_state,
    float* sc_state, const bf16* norm_w, float eps, bf16* latent_out,
    const int* d_start_pos, int m, int ratio, cudaStream_t stream) {
  if (m <= 0 || ratio <= 0) return;
  compressor_pool_norm_devpos_kernel<<<1, kHeadDim, 0, stream>>>(
      kv_raw, score_raw, kv_state, sc_state, norm_w, eps, latent_out,
      d_start_pos, m, ratio);
}

void launch_dsv41_comp_kv_rope_insert(const bf16* latent_pre_rope,
                                      CompKvRecord* comp_cache,
                                      int start_comp_idx, int n_emitted,
                                      int ratio, const float* cos_sin,
                                      cudaStream_t stream, int64_t rope_offset) {
  if (n_emitted <= 0) return;
  comp_kv_rope_insert_kernel<<<n_emitted, 32, 0, stream>>>(
      latent_pre_rope, comp_cache, start_comp_idx, n_emitted, ratio, cos_sin,
      rope_offset);
}

void launch_dsv41_comp_kv_rope_insert_devpos(
    const bf16* latent_pre_rope, CompKvRecord* comp_cache,
    const int* d_start_pos, int m, int ratio, const float* cos_sin,
    cudaStream_t stream, const int64_t* d_rope_offset) {
  if (m <= 0 || ratio <= 0) return;
  const int max_emitted = (m + ratio - 1) / ratio;
  comp_kv_rope_insert_devpos_kernel<<<max_emitted, 32, 0, stream>>>(
      latent_pre_rope, comp_cache, d_start_pos, m, ratio, cos_sin,
      d_rope_offset);
}

void launch_dsv41_sparse_mla(
    const bf16* q, const SwaKvRecord* swa_cache, const int* swa_indices,
    int swa_k, const CompKvRecord* comp_cache, const int* comp_indices,
    int comp_k, const float* attn_sink, float softmax_scale,
    const int64_t* positions, const float* cos_sin, bf16* out, int m,
    int n_heads, MlaWorkspace ws, cudaStream_t stream, bool apply_inv_rope,
    bool enable_pdl) {
  if (m <= 0 || n_heads <= 0) return;
  const int n_swa_splits = (swa_k + kMlaKeys - 1) / kMlaKeys;
  const int n_comp_splits =
      (comp_cache && comp_indices && comp_k > 0)
          ? ((comp_k + kMlaKeys - 1) / kMlaKeys)
          : 0;
  const int n_splits = n_swa_splits + n_comp_splits;
  if (n_splits <= 0) return;

  constexpr size_t kSplitSmem =
      (16 * kMlaStride + kMlaKeys * kMlaStride) * sizeof(bf16) +
      16 * 68 * sizeof(float) + 16 * 68 * sizeof(bf16) + 64 * sizeof(int);
  static std::atomic<uint32_t> smem_dev_mask{0};
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (dev_bit == 0u ||
      (smem_dev_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    cudaFuncSetAttribute(sparse_mla_split_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSplitSmem));
    cudaFuncSetAttribute(sparse_mla_prefill_online_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSplitSmem));
    if (dev_bit != 0u) {
      smem_dev_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
  }

  // Wave 165: For prefill (m >= 32), single-pass online-softmax FlashMLA
  // saturates all 78 SMs directly with `m` CTAs, eliminating 100% of split-K
  // `work_o` HBM3 traffic and the separate combine kernel!
  if (m >= 32) {
    launch_pdl(sparse_mla_prefill_online_kernel, dim3(m, 1, 1),
               dim3(256, 1, 1), kSplitSmem, stream, enable_pdl, q, swa_cache,
               swa_indices, swa_k, comp_cache, comp_indices, comp_k, attn_sink,
               softmax_scale, positions, cos_sin, out, n_heads, n_swa_splits,
               n_splits, apply_inv_rope);
    return;
  }

  launch_pdl(sparse_mla_split_kernel, dim3(n_splits, m, 1), dim3(256, 1, 1),
             kSplitSmem, stream, enable_pdl, q, swa_cache, swa_indices, swa_k,
             comp_cache, comp_indices, comp_k, softmax_scale, ws.work_o,
             ws.work_ml, n_heads, n_swa_splits, n_splits);

  launch_pdl(sparse_mla_combine_inv_rope_kernel, dim3(m * n_heads, 1, 1),
             dim3(128, 1, 1), 0, stream, enable_pdl, ws.work_o, ws.work_ml,
             attn_sink, positions, cos_sin, out, n_heads, n_splits,
             apply_inv_rope);
}

void launch_dsv41_indexer_k_insert(const bf16* k_raw, const bf16* k_norm_w,
                                   float eps, IndexerKCache k_cache,
                                   int start_comp_idx, int n_emitted, int ratio,
                                   const float* cos_sin, bool simulate_fp4,
                                   cudaStream_t stream, int64_t rope_offset) {
  if (n_emitted <= 0) return;
  indexer_k_insert_kernel<<<n_emitted, 32, 0, stream>>>(
      k_raw, k_norm_w, eps, k_cache.k_fp8, k_cache.k_scale, start_comp_idx,
      n_emitted, ratio, cos_sin, simulate_fp4, rope_offset);
}

void launch_dsv41_indexer_k_insert_devpos(
    const bf16* k_raw, const bf16* k_norm_w, float eps,
    IndexerKCache k_cache, const int* d_start_pos, int m, int ratio,
    const float* cos_sin, bool simulate_fp4, cudaStream_t stream,
    const int64_t* d_rope_offset) {
  if (m <= 0 || ratio <= 0) return;
  const int max_emitted = (m + ratio - 1) / ratio;
  indexer_k_insert_devpos_kernel<<<max_emitted, 32, 0, stream>>>(
      k_raw, k_norm_w, eps, k_cache.k_fp8, k_cache.k_scale, d_start_pos, m,
      ratio, cos_sin, simulate_fp4, d_rope_offset);
}

void launch_dsv41_indexer_q_rope_quant(
    const bf16* q_bf16, uint8_t* q_fp8, float* q_scale,
    const int64_t* positions, const float* cos_sin, int m, bool simulate_fp4,
    cudaStream_t stream) {
  if (m <= 0) return;
  indexer_q_rope_quant_kernel<<<m * kIndexHeads, 32, 0, stream>>>(
      q_bf16, q_fp8, q_scale, positions, cos_sin, m, simulate_fp4);
}

void launch_dsv41_indexer_logits(
    const uint8_t* q_fp8, const float* q_scale, const float* weights,
    IndexerKCache k_cache, const int* comp_lens, int max_comp_len, int m,
    bool use_cand_mask, IndexerWorkspace ws, cudaStream_t stream,
    bool enable_pdl) {
  if (m <= 0 || max_comp_len <= 0) return;
  if (use_cand_mask && ws.masked_logits != nullptr && ws.cand_blocks != nullptr) {
    const int n_blks_max =
        std::min(kCandTopkBlocks, (max_comp_len + kCandBlockSize - 1) >> 3);
    const int n_btiles = std::max(1, (n_blks_max + 7) >> 3);
    const int gx = std::min(n_btiles, std::max(1, 234 / std::max(1, m)));
    launch_pdl(indexer_logits_masked_gather_kernel, dim3(gx, m, 1),
               dim3(128, 1, 1), 0, stream, enable_pdl, q_fp8, q_scale, weights,
               k_cache.k_fp8, k_cache.k_scale, comp_lens, ws.cand_blocks,
               ws.masked_logits, max_comp_len, m);
    return;
  }
  if (!use_cand_mask && m >= 4 && max_comp_len >= 128) {
    static unsigned int s_wgmma_smem_dev_mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    const unsigned int bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || ((__atomic_load_n(&s_wgmma_smem_dev_mask, __ATOMIC_ACQUIRE) &
                       bit) == 0u)) {
      cudaFuncSetAttribute(indexer_logits_wgmma_bq8_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           kIdxWgmmaSmemBytes);
      if (bit != 0u) {
        __atomic_fetch_or(&s_wgmma_smem_dev_mask, bit, __ATOMIC_RELEASE);
      }
    }
    const int n_q = (m + 7) / 8;
    const int n_p = (max_comp_len + 63) / 64;
    const int gx = std::min(n_p, std::max(1, 234 / n_q));
    launch_pdl(indexer_logits_wgmma_bq8_kernel, dim3(gx, n_q, 1),
               dim3(128, 1, 1), kIdxWgmmaSmemBytes, stream, enable_pdl, q_fp8,
               q_scale, weights, k_cache.k_fp8, k_cache.k_scale, comp_lens,
               ws.logits, ws.logits_stride, ws.block_max, ws.block_max_stride,
               max_comp_len, m);
    return;
  }
  const int n_p_tiles = (max_comp_len + 63) / 64;
  const int n_m_tiles = (m + 7) / 8;
  dim3 grid(n_p_tiles, n_m_tiles, 1);
  dim3 block(128, 1, 1);
  if (use_cand_mask) {
    launch_pdl(indexer_logits_fp8_kernel<true>, grid, block, 0, stream,
               enable_pdl, q_fp8, q_scale, weights, k_cache.k_fp8,
               k_cache.k_scale, comp_lens, ws.cand_bits, ws.cand_bits_stride,
               ws.logits, ws.logits_stride, ws.block_max, ws.block_max_stride,
               max_comp_len, m);
  } else {
    launch_pdl(indexer_logits_fp8_kernel<false>, grid, block, 0, stream,
               enable_pdl, q_fp8, q_scale, weights, k_cache.k_fp8,
               k_cache.k_scale, comp_lens, ws.cand_bits, ws.cand_bits_stride,
               ws.logits, ws.logits_stride, ws.block_max, ws.block_max_stride,
               max_comp_len, m);
  }
}

void launch_dsv41_indexer_logits_graph(
    const uint8_t* q_fp8, const float* q_scale, const float* weights,
    IndexerKCache k_cache, const int* comp_lens, int m,
    bool use_cand_mask, IndexerWorkspace ws, cudaStream_t stream,
    bool enable_pdl) {
  if (m <= 0) return;
  const int cache_cap =
      (k_cache.max_comp_len > 0) ? k_cache.max_comp_len : ws.logits_stride;
  if (use_cand_mask && ws.masked_logits != nullptr && ws.cand_blocks != nullptr) {
    const int gx = std::max(1, std::min(64, 234 / std::max(1, m)));
    launch_pdl(indexer_logits_masked_gather_kernel, dim3(gx, m, 1),
               dim3(128, 1, 1), 0, stream, enable_pdl, q_fp8, q_scale, weights,
               k_cache.k_fp8, k_cache.k_scale, comp_lens, ws.cand_blocks,
               ws.masked_logits, cache_cap, m);
    return;
  }
  const int n_m_tiles = (m + 7) / 8;
  dim3 grid(kIndexerPersistentPTiles, n_m_tiles, 1);
  dim3 block(128, 1, 1);
  if (use_cand_mask) {
    launch_pdl(indexer_logits_fp8_persistent_kernel<true>, grid, block, 0,
               stream, enable_pdl, q_fp8, q_scale, weights, k_cache.k_fp8,
               k_cache.k_scale, comp_lens, ws.cand_bits, ws.cand_bits_stride,
               ws.logits, ws.logits_stride, ws.block_max, ws.block_max_stride,
               cache_cap, m);
  } else {
    launch_pdl(indexer_logits_fp8_persistent_kernel<false>, grid, block, 0,
               stream, enable_pdl, q_fp8, q_scale, weights, k_cache.k_fp8,
               k_cache.k_scale, comp_lens, ws.cand_bits, ws.cand_bits_stride,
               ws.logits, ws.logits_stride, ws.block_max, ws.block_max_stride,
               cache_cap, m);
  }
}

void launch_dsv41_indexer_select_candidates(const int* comp_lens, int m,
                                            int topk_blocks,
                                            IndexerWorkspace ws,
                                            cudaStream_t stream,
                                            bool enable_pdl) {
  if (m <= 0) return;
  launch_pdl(indexer_select_kernel<true>, dim3(m, 1, 1),
             dim3(kSelThreads, 1, 1), 0, stream, enable_pdl, ws.logits,
             ws.logits_stride, ws.block_max, ws.block_max_stride, comp_lens,
             ws.cand_blocks, topk_blocks, ws.cand_bits, ws.cand_bits_stride,
             topk_blocks);
}

void launch_dsv41_indexer_topk512(const int* comp_lens, int m, int topk,
                                  IndexerWorkspace ws, cudaStream_t stream,
                                  bool enable_pdl, bool use_cand_mask) {
  if (m <= 0) return;
  if (use_cand_mask && ws.masked_logits != nullptr && ws.cand_blocks != nullptr) {
    launch_pdl(indexer_select_masked_topk_kernel, dim3(m, 1, 1),
               dim3(kSelThreads, 1, 1), 0, stream, enable_pdl, ws.masked_logits,
               ws.cand_blocks, comp_lens, ws.topk_indices, topk, topk);
    return;
  }
  launch_pdl(indexer_select_kernel<false>, dim3(m, 1, 1),
             dim3(kSelThreads, 1, 1), 0, stream, enable_pdl, ws.logits,
             ws.logits_stride, ws.block_max, ws.block_max_stride, comp_lens,
             ws.topk_indices, topk, ws.cand_bits, ws.cand_bits_stride, topk);
}

}  // namespace umminfer::dsv41::kernels
