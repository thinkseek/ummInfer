// SPDX-License-Identifier: Apache-2.0
#include "video_kernels.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace umminfer::h3_video {
namespace {

constexpr float kFp8E4M3Max = 448.0f;

struct Fp8AlgoKey {
  int dev, m, n, k;
  bool operator==(const Fp8AlgoKey& o) const {
    return dev == o.dev && m == o.m && n == o.n && k == o.k;
  }
};
struct Fp8AlgoKeyHash {
  size_t operator()(const Fp8AlgoKey& a) const noexcept {
    size_t h = static_cast<size_t>(a.dev);
    h = h * 1315423911u ^ static_cast<size_t>(a.m);
    h = h * 1315423911u ^ static_cast<size_t>(a.n);
    h = h * 1315423911u ^ static_cast<size_t>(a.k);
    return h;
  }
};
struct Fp8AlgoEntry {
  bool valid = false;
  cublasLtMatmulAlgo_t algo{};
};
std::mutex g_fp8_algo_mu;
std::unordered_map<Fp8AlgoKey, Fp8AlgoEntry, Fp8AlgoKeyHash> g_fp8_algo_cache;

__device__ float block_sum(float v) {
  __shared__ float warp_sums[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, off);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffff, v, off);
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
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  if (lane == 0) warp_maxs[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_maxs[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  void destroy() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
  }
};

void check_lt(cublasStatus_t st, const char* what, int m, int n, int k) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "h3_video cublasLt %s fail m=%d n=%d k=%d status=%d(%s)\n",
                 what, m, n, k, static_cast<int>(st),
                 cublasGetStatusString(st));
    throw std::runtime_error(std::string("cublasLt ") + what + " failed");
  }
}

// ---- Hopper SM90 1x128 fine-grained groupwise FP8 kernel -------------------
// 1 warp (32 lanes) handles one 128-element group (row, g): 4 elements (2 vec2)
// per lane, pure register warp reduction, single HBM pass!
__global__ void quantize_fp8_vec128_bf16_k(
    const __nv_bfloat162* __restrict__ src, __nv_fp8x2_e4m3* __restrict__ dst,
    float* __restrict__ scales_out, int rows, int rows_pad, int num_groups) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int g_idx = blockIdx.x * 4 + wid;
  const int total_groups = rows_pad * num_groups;
  if (g_idx >= total_groups) return;

  const int row = g_idx / num_groups;
  const int g = g_idx % num_groups;
  // Each group has 128 elements = 64 vec2 pairs; 32 lanes each take 2 pairs.
  const size_t base2 =
      (static_cast<size_t>(row) * num_groups + g) * 64 + lane * 2;

  if (row >= rows) {
    if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = 1.0f;
    __nv_fp8x2_storage_t z = 0;
    const __nv_fp8x2_e4m3 zv = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&z);
    dst[base2] = zv;
    dst[base2 + 1] = zv;
    return;
  }

  float2 a = __bfloat1622float2(src[base2]);
  float2 b = __bfloat1622float2(src[base2 + 1]);
  float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
  }
  const float sc = fmaxf(mx / kFp8E4M3Max, 1e-12f);
  if (lane == 0) scales_out[static_cast<size_t>(g) * rows_pad + row] = sc;
  const float inv = 1.0f / sc;

  a.x *= inv;
  a.y *= inv;
  b.x *= inv;
  b.y *= inv;
  __nv_fp8x2_storage_t qa =
      __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t qb =
      __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  dst[base2] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&qa);
  dst[base2 + 1] = *reinterpret_cast<__nv_fp8x2_e4m3*>(&qb);
}

// ---- 3-modality DiT kernels ------------------------------------------------

__global__ void scatter3_k(Bf16* packed, const Bf16* text, const Bf16* audio,
                           const Bf16* video, int nt, int na, int nv, int dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(nt + na + nv) * dim;
  if (idx >= total) return;
  int row = static_cast<int>(idx / dim);
  int j = static_cast<int>(idx % dim);
  if (row < nt) {
    packed[idx] = text[static_cast<size_t>(row) * dim + j];
  } else if (row < nt + na) {
    packed[idx] = audio[static_cast<size_t>(row - nt) * dim + j];
  } else {
    packed[idx] = video[static_cast<size_t>(row - nt - na) * dim + j];
  }
}

__global__ void norm_out_mod_indexed_k(Bf16* out, const Bf16* normed,
                                       const Bf16* table,
                                       const int* ts_indices, int dim) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim) return;
  const size_t tbase = static_cast<size_t>(ts_indices[row]) * 2 * dim;
  const float shift = __bfloat162float(table[tbase + j]);
  const float scale = __bfloat162float(table[tbase + dim + j]);
  const size_t off = static_cast<size_t>(row) * dim + j;
  out[off] = __float2bfloat16(
      __bfloat162float(normed[off]) * (1.0f + scale) + shift);
}

__global__ void euler_blend_k(float* x, const float* v, float sigma_from_t,
                              float ratio, float one_minus_ratio, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float cur = x[i];
  float denoised = cur + sigma_from_t * v[i];
  x[i] = ratio * cur + one_minus_ratio * denoised;
}

__global__ void patchify_video_3d_k(const float* cthw, float* rows, int c,
                                    int t, int gh, int gw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int patch_dim = c * 4;
  size_t total = static_cast<size_t>(t) * gh * gw * patch_dim;
  if (idx >= total) return;
  int feat = static_cast<int>(idx % patch_dim);
  size_t row = idx / patch_dim;
  int pj = feat & 1;
  int pi = (feat >> 1) & 1;
  int cc = feat >> 2;
  int j = static_cast<int>(row % gw);
  size_t rem = row / gw;
  int i = static_cast<int>(rem % gh);
  int f = static_cast<int>(rem / gh);
  const int h = gh * 2;
  const int w = gw * 2;
  size_t src = (((static_cast<size_t>(cc) * t + f) * h) + (i * 2 + pi)) * w +
               (j * 2 + pj);
  rows[idx] = cthw[src];
}

__global__ void unpatchify_video_3d_k(const float* rows, float* cthw, int c,
                                      int t, int gh, int gw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int patch_dim = c * 4;
  size_t total = static_cast<size_t>(t) * gh * gw * patch_dim;
  if (idx >= total) return;
  int feat = static_cast<int>(idx % patch_dim);
  size_t row = idx / patch_dim;
  int pj = feat & 1;
  int pi = (feat >> 1) & 1;
  int cc = feat >> 2;
  int j = static_cast<int>(row % gw);
  size_t rem = row / gw;
  int i = static_cast<int>(rem % gh);
  int f = static_cast<int>(rem / gh);
  const int h = gh * 2;
  const int w = gw * 2;
  size_t dst = (((static_cast<size_t>(cc) * t + f) * h) + (i * 2 + pi)) * w +
               (j * 2 + pj);
  cthw[dst] = rows[idx];
}

__global__ void unpack_denorm_audio_k(const float* rows, float* planar,
                                      const float* mean, const float* stdv,
                                      int audio_ch, int na, int c) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(audio_ch) * c * na;
  if (idx >= total) return;
  int t = static_cast<int>(idx % na);
  size_t rem = idx / na;
  int cc = static_cast<int>(rem % c);
  int ch = static_cast<int>(rem / c);
  size_t src = (static_cast<size_t>(ch) * na + t) * c + cc;
  planar[idx] = rows[src] * stdv[cc] + mean[cc];
}

// ---- Q-tiled Tensor Core FlashAttention kernels ----------------------------

__global__ void online_init_k(float* run_max, float* run_sum, int n_hm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_hm) {
    run_max[i] = -INFINITY;
    run_sum[i] = 0.0f;
  }
}

__global__ void online_softmax_tile_k(const float* __restrict__ scores,
                                      Bf16* __restrict__ probs,
                                      float* __restrict__ run_max,
                                      float* __restrict__ run_sum,
                                      float* __restrict__ alpha_out,
                                      int bk) {
  const int row = blockIdx.x;  // [0 .. heads * bq)
  const size_t off = static_cast<size_t>(row) * bk;

  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < bk; j += blockDim.x) {
    local_max = fmaxf(local_max, scores[off + j]);
  }
  const float tile_max = block_max(local_max);
  const float prev_max = run_max[row];
  const float new_max = fmaxf(prev_max, tile_max);
  const float alpha = (prev_max == -INFINITY) ? 0.0f : expf(prev_max - new_max);

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < bk; j += blockDim.x) {
    const float p = expf(scores[off + j] - new_max);
    probs[off + j] = __float2bfloat16(p);
    local_sum += p;
  }
  const float tile_sum = block_sum(local_sum);
  if (threadIdx.x == 0) {
    run_max[row] = new_max;
    run_sum[row] = run_sum[row] * alpha + tile_sum;
    alpha_out[row] = alpha;
  }
}

__global__ void online_acc_update_k(float* __restrict__ acc,
                                    const Bf16* __restrict__ tile_out,
                                    const float* __restrict__ alpha_in, int bq,
                                    int heads, int head_dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(bq) * heads * head_dim;
  if (idx >= total) return;
  int hd = static_cast<int>(idx / head_dim);
  int h = hd % heads;
  int qi = hd / heads;
  float a = alpha_in[h * bq + qi];
  acc[idx] = acc[idx] * a + __bfloat162float(tile_out[idx]);
}

__global__ void online_finalize_k(const float* __restrict__ acc,
                                  const float* __restrict__ run_sum,
                                  Bf16* __restrict__ out, int bq, int heads,
                                  int head_dim) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(bq) * heads * head_dim;
  if (idx >= total) return;
  int hd = static_cast<int>(idx / head_dim);
  int h = hd % heads;
  int qi = hd / heads;
  float inv = 1.0f / fmaxf(run_sum[h * bq + qi], 1e-30f);
  out[idx] = __float2bfloat16(acc[idx] * inv);
}

// ---- 3D Video VAE kernels --------------------------------------------------

__global__ void crop_cthw_to_rows_bf16_k(const float* cthw, Bf16* rows, int c,
                                         int nt_full, int lh_full, int lw_full,
                                         int t0, int y0, int x0, int nt, int lh,
                                         int lw) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t npix = static_cast<size_t>(nt) * lh * lw;
  if (idx >= npix * c) return;
  int cc = static_cast<int>(idx % c);
  size_t tok = idx / c;
  int tx = static_cast<int>(tok % lw);
  size_t rem = tok / lw;
  int ty = static_cast<int>(rem % lh);
  int tt = static_cast<int>(rem / lh);
  size_t src =
      (((static_cast<size_t>(cc) * nt_full + (t0 + tt)) * lh_full) + (y0 + ty)) *
          lw_full +
      (x0 + tx);
  rows[idx] = __float2bfloat16(cthw[src]);
}

__global__ void video_rows_bf16_to_cthw_f32_k(const Bf16* rows, float* cthw,
                                              int nt, int lh, int lw, int pt,
                                              int ps) {
  const int out_t = nt * pt;
  const int out_h = lh * ps;
  const int out_w = lw * ps;
  const size_t thw = static_cast<size_t>(out_t) * out_h * out_w;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= 3 * thw) return;
  const int c = static_cast<int>(idx / thw);
  size_t rem = idx % thw;
  const int ox = static_cast<int>(rem % out_w);
  rem /= out_w;
  const int oy = static_cast<int>(rem % out_h);
  const int ot = static_cast<int>(rem / out_h);

  const int it = ot / pt, dt = ot % pt;
  const int iy = oy / ps, dy = oy % ps;
  const int ix = ox / ps, dx = ox % ps;
  const size_t token = (static_cast<size_t>(it) * lh + iy) * lw + ix;
  const int feat_dim = 3 * pt * ps * ps;
  const int feat = ((c * pt + dt) * ps + dy) * ps + dx;
  cthw[idx] = __bfloat162float(rows[token * feat_dim + feat]);
}

__global__ void layer_norm_f32_to_bf16_k(const float* x, const float* w,
                                         const float* bias, Bf16* out, int dim,
                                         float eps) {
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * dim;
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[off + i];
  float mean = block_sum(s) / dim;
  __syncthreads();
  float vs = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float d = x[off + i] - mean;
    vs += d * d;
  }
  float var = block_sum(vs) / dim;
  __shared__ float inv;
  if (threadIdx.x == 0) inv = rsqrtf(var + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (x[off + i] - mean) * inv;
    out[off + i] = __float2bfloat16(v * w[i] + bias[i]);
  }
}

// ---- Audio VAE (FP32 BigVGAN) kernels --------------------------------------

__global__ void weight_norm_k(const float* g, const float* v, float* out,
                              int inner) {
  const int o = blockIdx.x;
  const size_t off = static_cast<size_t>(o) * inner;
  float sum = 0.0f;
  for (int k = threadIdx.x; k < inner; k += blockDim.x) {
    float val = v[off + k];
    sum += val * val;
  }
  float total = block_sum(sum);
  __shared__ float scale;
  if (threadIdx.x == 0) scale = g[o] * rsqrtf(fmaxf(total, 1e-24f));
  __syncthreads();
  for (int k = threadIdx.x; k < inner; k += blockDim.x) {
    out[off + k] = v[off + k] * scale;
  }
}

__global__ void im2col_1d_k(const float* __restrict__ x,
                            float* __restrict__ col, int c_in, int length,
                            int kernel, int stride, int pad, int dilation,
                            int l_out) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_in) * kernel * l_out;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_out);
  size_t ck = idx / l_out;
  int k = static_cast<int>(ck % kernel);
  int c = static_cast<int>(ck / kernel);
  int pos = o * stride - pad + k * dilation;
  col[idx] = (pos >= 0 && pos < length)
                 ? x[static_cast<size_t>(c) * length + pos]
                 : 0.0f;
}

__global__ void bias_add_cl_k(float* y, const float* bias, int c_out,
                              int l_out) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_out) * l_out;
  if (idx >= total) return;
  int c = static_cast<int>(idx / l_out);
  y[idx] += bias[c];
}

__global__ void col2im_1d_gather_k(const float* __restrict__ col,
                                   const float* __restrict__ bias,
                                   float* __restrict__ y, int c_out, int l_in,
                                   int l_out, int kernel, int stride, int pad) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(c_out) * l_out;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_out);
  int c = static_cast<int>(idx / l_out);
  int pos = o + pad;
  float acc = bias ? bias[c] : 0.0f;
  for (int k = pos % stride; k < kernel; k += stride) {
    int i = (pos - k) / stride;
    if (i >= 0 && i < l_in) {
      acc += col[(static_cast<size_t>(c) * kernel + k) * l_in + i];
    }
  }
  y[idx] = acc;
}

// Fused UpSample1d(ratio=2, k=12, replicate pad=5) + SnakeBeta activation!
__global__ void upsample2_snake_beta_k(const float* __restrict__ x,
                                       const float* __restrict__ up_filter,
                                       const float* __restrict__ alpha,
                                       const float* __restrict__ beta,
                                       float* __restrict__ mid, int batch,
                                       int channels, int length) {
  const int l_up = length * 2;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(batch) * channels * l_up;
  if (idx >= total) return;
  int o = static_cast<int>(idx % l_up);
  size_t bc = idx / l_up;
  int c = static_cast<int>(bc % channels);
  const float* x_row = x + bc * length;

  // pad = 5, pad_left = 15, stride = 2, kernel_size = 12
  const int pos = o + 15;
  float acc = 0.0f;
#pragma unroll
  for (int k = (pos & 1); k < 12; k += 2) {
    int i_pad = (pos - k) >> 1;
    int i_in = i_pad - 5;
    if (i_in < 0) i_in = 0;
    if (i_in >= length) i_in = length - 1;
    acc += up_filter[k] * x_row[i_in];
  }
  const float v = 2.0f * acc;
  const float a = expf(alpha[c]);
  const float inv_b = 1.0f / (expf(beta[c]) + 1e-9f);
  const float sv = sinf(a * v);
  mid[idx] = v + inv_b * sv * sv;
}

// DownSample1d(ratio=2, k=12, replicate pad_left=5, pad_right=6)
__global__ void downsample2_k(const float* __restrict__ mid,
                              const float* __restrict__ down_filter,
                              float* __restrict__ y, int batch, int channels,
                              int length) {
  const int l_up = length * 2;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(batch) * channels * length;
  if (idx >= total) return;
  int o = static_cast<int>(idx % length);
  size_t bc = idx / length;
  const float* m_row = mid + bc * l_up;

  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    int pos = o * 2 + k - 5;
    if (pos < 0) pos = 0;
    if (pos >= l_up) pos = l_up - 1;
    acc += down_filter[k] * m_row[pos];
  }
  y[idx] = acc;
}

__global__ void add_inplace_k(float* dst, const float* src, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void scale_inplace_k(float* dst, float factor, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] *= factor;
}

__global__ void clamp_inplace_k(float* dst, float lo, float hi, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = fminf(fmaxf(dst[i], lo), hi);
}

}  // namespace

void quantize_fp8_vec128_bf16(const Bf16* src, Fp8* dst, float* scales_out,
                              int rows, int rows_pad, int cols,
                              cudaStream_t s) {
  const int num_groups = cols / 128;
  const int total_warps = rows_pad * num_groups;
  const int blocks = (total_warps + 3) / 4;
  quantize_fp8_vec128_bf16_k<<<blocks, 128, 0, s>>>(
      reinterpret_cast<const __nv_bfloat162*>(src),
      reinterpret_cast<__nv_fp8x2_e4m3*>(dst), scales_out, rows, rows_pad,
      num_groups);
}

void gemm_fp8_vec128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* scale_in, const float* scale_w, Bf16* out,
                     int m, int n, int k) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  const int32_t vec128_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                 &vec128_mode, sizeof(vec128_mode));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                 &vec128_mode, sizeof(vec128_mode));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                 &scale_w, sizeof(scale_w));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                 &scale_in, sizeof(scale_in));
  const int8_t fast_accum = 0;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                 &fast_accum, sizeof(fast_accum));

  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n);

  const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
  Fp8AlgoEntry cached{};
  {
    std::lock_guard<std::mutex> lk(g_fp8_algo_mu);
    const Fp8AlgoKey key{rt.device, m, n, k};
    auto it = g_fp8_algo_cache.find(key);
    if (it != g_fp8_algo_cache.end()) {
      cached = it->second;
    } else {
      cublasLtMatmulPreference_t pref = nullptr;
      cublasLtMatmulPreferenceCreate(&pref);
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
          &rt.lt_workspace_bytes, sizeof(rt.lt_workspace_bytes));
      cublasLtMatmulHeuristicResult_t res{};
      int returned = 0;
      cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
          lt, d.op, d.a, d.b, d.c, d.c, pref, 1, &res, &returned);
      cublasLtMatmulPreferenceDestroy(pref);
      if (hst == CUBLAS_STATUS_SUCCESS && returned > 0 &&
          res.state == CUBLAS_STATUS_SUCCESS) {
        cached.valid = true;
        cached.algo = res.algo;
      }
      g_fp8_algo_cache.emplace(key, cached);
    }
  }
  if (cached.valid) algo_ptr = &cached.algo;

  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo_ptr,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_lt(st, "fp8_vec128 gemm", m, n, k);
}

void scatter3_bf16(Bf16* packed, const Bf16* text, const Bf16* audio,
                   const Bf16* video, int nt, int na, int nv, int dim,
                   cudaStream_t s) {
  size_t total = static_cast<size_t>(nt + na + nv) * dim;
  scatter3_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
      packed, text, audio, video, nt, na, nv, dim);
}

void norm_out_modulate_indexed_bf16(Bf16* out, const Bf16* normed,
                                    const Bf16* table, const int* ts_indices,
                                    int rows, int dim, cudaStream_t s) {
  dim3 grid((dim + 255) / 256, rows);
  norm_out_mod_indexed_k<<<grid, 256, 0, s>>>(out, normed, table, ts_indices,
                                              dim);
}

void euler_blend_step_f32(float* x, const float* v, float timestep,
                          float sigma, float sigma_next, size_t n,
                          cudaStream_t s) {
  const float sigma_from_t = 1.0f - timestep;
  const float ratio = sigma_next / sigma;
  const float one_minus_ratio = 1.0f - ratio;
  euler_blend_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      x, v, sigma_from_t, ratio, one_minus_ratio, n);
}

void patchify_video_3d_f32(const float* cthw, float* rows, int c, int t,
                           int lh, int lw, cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  size_t total = static_cast<size_t>(t) * gh * gw * c * 4;
  patchify_video_3d_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                        s>>>(cthw, rows, c, t, gh, gw);
}

void unpatchify_video_3d_f32(const float* rows, float* cthw, int c, int t,
                             int lh, int lw, cudaStream_t s) {
  int gh = lh / 2, gw = lw / 2;
  size_t total = static_cast<size_t>(t) * gh * gw * c * 4;
  unpatchify_video_3d_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                          s>>>(rows, cthw, c, t, gh, gw);
}

void unpack_denorm_audio_rows_f32(const float* rows, float* planar,
                                  const float* mean, const float* stdv,
                                  int audio_ch, int na, int c, cudaStream_t s) {
  size_t total = static_cast<size_t>(audio_ch) * c * na;
  unpack_denorm_audio_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                          s>>>(rows, planar, mean, stdv, audio_ch, na, c);
}

void mha_attn_tiled_bf16(H3Runtime& rt, const Bf16* q, const Bf16* k,
                         const Bf16* v, Bf16* out, float* scores_f32,
                         Bf16* probs_bf16, float* acc_f32, Bf16* tile_out_bf16,
                         float* run_max_f32, float* run_sum_f32,
                         float* alpha_f32, int rows, int heads, int head_dim,
                         int bq_cap, int bk_cap) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  cudaStream_t s = rt.stream;
  const int ld_qkv = heads * head_dim;
  const int64_t stride_qkv = head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const float zero = 0.0f, one = 1.0f;

  for (int q0 = 0; q0 < rows; q0 += bq_cap) {
    const int bq = std::min(bq_cap, rows - q0);
    const Bf16* q_tile = q + static_cast<size_t>(q0) * ld_qkv;
    Bf16* o_tile = out + static_cast<size_t>(q0) * ld_qkv;

    const int n_hm = heads * bq;
    online_init_k<<<(n_hm + 255) / 256, 256, 0, s>>>(run_max_f32, run_sum_f32,
                                                     n_hm);
    H3_CUDA_CHECK(cudaMemsetAsync(
        acc_f32, 0, static_cast<size_t>(bq) * ld_qkv * sizeof(float), s));

    for (int k0 = 0; k0 < rows; k0 += bk_cap) {
      const int bk = std::min(bk_cap, rows - k0);
      const Bf16* k_tile = k + static_cast<size_t>(k0) * ld_qkv;
      const Bf16* v_tile = v + static_cast<size_t>(k0) * ld_qkv;
      const int64_t stride_qk = static_cast<int64_t>(bq) * bk;

      // 1. scores[h, bq, bk] = scale * Q_h[bq, D] @ K_h[bk, D]^T
      // Col-major: scores_cm[bk, bq] = scale * K_cm[D, bk]^T @ Q_cm[D, bq]
      {
        LtDescs d;
        cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                       sizeof(opT));
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN));
        cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, bk, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, head_dim, bq, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, bk, bq, bk);
        cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(
            d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qk,
            sizeof(stride_qk));
        cublasStatus_t st = cublasLtMatmul(
            lt, d.op, &scale, k_tile, d.a, q_tile, d.b, &zero, scores_f32, d.c,
            scores_f32, d.c, nullptr, rt.lt_workspace, rt.lt_workspace_bytes, s);
        d.destroy();
        check_lt(st, "tiled_mha qk", bq, bk, head_dim);
      }

      // 2. Exact FP32 online softmax over bk
      online_softmax_tile_k<<<n_hm, 256, 0, s>>>(
          scores_f32, probs_bf16, run_max_f32, run_sum_f32, alpha_f32, bk);

      // 3. tile_out[bq, h, D] = probs[h, bq, bk] @ V_h[bk, D]
      // Col-major: tile_out_cm[D, bq] = V_cm[D, bk] @ probs_cm[bk, bq]
      {
        LtDescs d;
        cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opN,
                                       sizeof(opN));
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN));
        cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, bk, ld_qkv);
        cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, bk, bq, bk);
        cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, head_dim, bq, ld_qkv);
        cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(d.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &heads, sizeof(heads));
        cublasLtMatrixLayoutSetAttribute(
            d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasLtMatrixLayoutSetAttribute(
            d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qk,
            sizeof(stride_qk));
        cublasLtMatrixLayoutSetAttribute(
            d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
            sizeof(stride_qkv));
        cublasStatus_t st = cublasLtMatmul(
            lt, d.op, &one, v_tile, d.a, probs_bf16, d.b, &zero, tile_out_bf16,
            d.c, tile_out_bf16, d.c, nullptr, rt.lt_workspace,
            rt.lt_workspace_bytes, s);
        d.destroy();
        check_lt(st, "tiled_mha pv", bq, head_dim, bk);
      }

      // 4. Rescale and accumulate into acc_f32
      size_t total_out = static_cast<size_t>(bq) * ld_qkv;
      online_acc_update_k<<<static_cast<unsigned>((total_out + 255) / 256), 256,
                            0, s>>>(acc_f32, tile_out_bf16, alpha_f32, bq,
                                    heads, head_dim);
    }

    size_t total_out = static_cast<size_t>(bq) * ld_qkv;
    online_finalize_k<<<static_cast<unsigned>((total_out + 255) / 256), 256, 0,
                        s>>>(acc_f32, run_sum_f32, o_tile, bq, heads, head_dim);
  }
}

void crop_cthw_to_rows_bf16(const float* cthw, Bf16* rows, int c, int nt_full,
                            int lh_full, int lw_full, int t0, int y0, int x0,
                            int nt, int lh, int lw, cudaStream_t s) {
  size_t total = static_cast<size_t>(nt) * lh * lw * c;
  crop_cthw_to_rows_bf16_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                             s>>>(cthw, rows, c, nt_full, lh_full, lw_full, t0,
                                  y0, x0, nt, lh, lw);
}

void video_rows_bf16_to_cthw_f32(const Bf16* rows, float* cthw, int nt, int lh,
                                 int lw, int pt, int ps, cudaStream_t s) {
  size_t total = static_cast<size_t>(3) * (nt * pt) * (lh * ps) * (lw * ps);
  video_rows_bf16_to_cthw_f32_k<<<static_cast<unsigned>((total + 255) / 256),
                                  256, 0, s>>>(rows, cthw, nt, lh, lw, pt, ps);
}

void layer_norm_f32_to_bf16(const float* x, const float* w, const float* bias,
                            Bf16* out, int rows, int dim, float eps,
                            cudaStream_t s) {
  layer_norm_f32_to_bf16_k<<<rows, 256, 0, s>>>(x, w, bias, out, dim, eps);
}

void weight_norm_materialize_f32(const float* g, const float* v, float* out,
                                 int outer, int inner, cudaStream_t s) {
  weight_norm_k<<<outer, 256, 0, s>>>(g, v, out, inner);
}

void gemm_f32_rm(H3Runtime& rt, const float* a, const float* b, float* c,
                 int m, int n, int k, bool trans_a, bool trans_b) {
  // Row-major C[m,n] = op(A)[m,k] * op(B)[k,n]
  // Equivalent col-major: C_cm[n,m] = op(B)_cm[n,k] * op(A)_cm[k,m]
  // where:
  //   row-major X[r,c] == col-major X_cm[c,r]
  //   so op(B)_cm is B_cm (N) if !trans_b else B_cm^T (T)
  //      op(A)_cm is A_cm (N) if !trans_a else A_cm^T (T)
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opA_lt = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB_lt = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opA_lt,
                                 sizeof(opA_lt));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opB_lt,
                                 sizeof(opB_lt));
  // B is [k, n] rm (= [n, k] cm) if !trans_b, else [n, k] rm (= [k, n] cm)
  const int b_rows_cm = trans_b ? k : n;
  const int b_cols_cm = trans_b ? n : k;
  // A is [m, k] rm (= [k, m] cm) if !trans_a, else [k, m] rm (= [m, k] cm)
  const int a_rows_cm = trans_a ? m : k;
  const int a_cols_cm = trans_a ? k : m;

  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_32F, b_rows_cm, b_cols_cm, b_rows_cm);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_32F, a_rows_cm, a_cols_cm, a_rows_cm);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, n, m, n);

  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, b, d.a, a, d.b, &beta, c, d.c, c, d.c, nullptr,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_lt(st, "gemm_f32_rm", m, n, k);
}

void conv1d_f32(H3Runtime& rt, const float* x, const float* w,
                const float* bias, float* y, float* col_buf, int batch,
                int c_in, int c_out, int length, int kernel, int stride,
                int pad, int dilation) {
  const int l_out = (length + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1;
  cudaStream_t s = rt.stream;
  const size_t x_stride = static_cast<size_t>(c_in) * length;
  const size_t y_stride = static_cast<size_t>(c_out) * l_out;
  const int ck = c_in * kernel;

  for (int b = 0; b < batch; ++b) {
    const float* xb = x + b * x_stride;
    float* yb = y + b * y_stride;
    if (kernel == 1 && stride == 1 && pad == 0 && dilation == 1) {
      // Direct pointwise GEMM: W[C_out, C_in] @ X[C_in, L] -> Y[C_out, L]
      gemm_f32_rm(rt, w, xb, yb, c_out, l_out, c_in, false, false);
    } else {
      size_t col_n = static_cast<size_t>(ck) * l_out;
      im2col_1d_k<<<static_cast<unsigned>((col_n + 255) / 256), 256, 0, s>>>(
          xb, col_buf, c_in, length, kernel, stride, pad, dilation, l_out);
      gemm_f32_rm(rt, w, col_buf, yb, c_out, l_out, ck, false, false);
    }
    if (bias) {
      bias_add_cl_k<<<static_cast<unsigned>((y_stride + 255) / 256), 256, 0,
                      s>>>(yb, bias, c_out, l_out);
    }
  }
}

void conv_transpose1d_f32(H3Runtime& rt, const float* x, const float* w,
                          const float* bias, float* y, float* col_buf,
                          int batch, int c_in, int c_out, int length,
                          int kernel, int stride, int pad) {
  const int l_out = (length - 1) * stride - 2 * pad + kernel;
  cudaStream_t s = rt.stream;
  const size_t x_stride = static_cast<size_t>(c_in) * length;
  const size_t y_stride = static_cast<size_t>(c_out) * l_out;
  const int ck = c_out * kernel;

  for (int b = 0; b < batch; ++b) {
    const float* xb = x + b * x_stride;
    float* yb = y + b * y_stride;
    // W is [C_in, C_out * K], xb is [C_in, L] -> col[C_out * K, L] = W^T @ xb
    gemm_f32_rm(rt, w, xb, col_buf, ck, length, c_in, true, false);
    col2im_1d_gather_k<<<static_cast<unsigned>((y_stride + 255) / 256), 256, 0,
                         s>>>(col_buf, bias, yb, c_out, length, l_out, kernel,
                              stride, pad);
  }
}

void audio_activation1d_snake_beta_f32(const float* x, const float* up_filter,
                                       const float* alpha, const float* beta,
                                       const float* down_filter, float* mid_buf,
                                       float* y, int batch, int channels,
                                       int length, cudaStream_t s) {
  const size_t up_total = static_cast<size_t>(batch) * channels * length * 2;
  upsample2_snake_beta_k<<<static_cast<unsigned>((up_total + 255) / 256), 256,
                           0, s>>>(x, up_filter, alpha, beta, mid_buf, batch,
                                   channels, length);
  const size_t dn_total = static_cast<size_t>(batch) * channels * length;
  downsample2_k<<<static_cast<unsigned>((dn_total + 255) / 256), 256, 0, s>>>(
      mid_buf, down_filter, y, batch, channels, length);
}

void add_inplace_f32(float* dst, const float* src, size_t n, cudaStream_t s) {
  add_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(dst, src,
                                                                       n);
}

void scale_inplace_f32(float* dst, float factor, size_t n, cudaStream_t s) {
  scale_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      dst, factor, n);
}

void clamp_inplace_f32(float* dst, float lo, float hi, size_t n,
                       cudaStream_t s) {
  clamp_inplace_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(
      dst, lo, hi, n);
}

}  // namespace umminfer::h3_video
