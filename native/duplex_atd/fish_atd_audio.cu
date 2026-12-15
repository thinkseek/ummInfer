// SPDX-License-Identifier: Apache-2.0
// Pure CUDA causal audio encoder for Fish ATD (3 stride-2 conv2d + 32
// pre-norm RoPE transformer layers + 2-layer projection). Numerics follow
// audio_encoder_fish_atd.py. The 300-frame window yields three 100-frame
// CNN blocks concatenated into 39 tokens; attention is one causal segment
// over all 39 tokens (window [255,0] covers the segment), with continuous
// RoPE positions 0..38.
#include "fish_atd_audio.hpp"

#include <cmath>
#include <vector>

namespace fish_atd {

// [300][128] frame-major -> [3][128][100] NCHW blocks.
__global__ void pack_blocks_kernel(const Bf16* __restrict__ mel,
                                   Bf16* __restrict__ out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = 3 * 128 * 100;
  if (idx >= total) return;
  int u = idx % 100;
  int m = (idx / 100) % 128;
  int b = idx / (128 * 100);
  int t = b * 100 + u;
  out[idx] = mel[t * 128 + m];
}

// Direct 3x3 stride-2 conv2d with bias + exact-erf GELU, NCHW.
__global__ void conv3x3s2_gelu_kernel(const Bf16* __restrict__ x,
                                     const Bf16* __restrict__ w,
                                     const Bf16* __restrict__ bias,
                                     Bf16* __restrict__ y, int N, int CI, int CO,
                                     int H, int W, int OH, int OW) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * CO * OH * OW;
  if (idx >= total) return;
  int ow = idx % OW;
  int oh = (idx / OW) % OH;
  int co = (idx / (OW * OH)) % CO;
  int n = idx / (OW * OH * CO);
  float acc = bias ? __bfloat162float(bias[co]) : 0.0f;
  for (int ci = 0; ci < CI; ++ci) {
    for (int kh = 0; kh < 3; ++kh) {
      int ih = oh * 2 - 1 + kh;  // padding 1
      if (ih < 0 || ih >= H) continue;
      for (int kw = 0; kw < 3; ++kw) {
        int iw = ow * 2 - 1 + kw;
        if (iw < 0 || iw >= W) continue;
        float xv = __bfloat162float(x[((n * CI + ci) * H + ih) * W + iw]);
        float wv = __bfloat162float(w[((co * CI + ci) * 3 + kh) * 3 + kw]);
        acc += xv * wv;
      }
    }
  }
  float gelu = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
  y[idx] = __float2bfloat16_rn(gelu);
}

// [3][480][16][13] -> [3][13][7680] (c*16+f flattened).
__global__ void permute_conv_kernel(const Bf16* __restrict__ x,
                                   Bf16* __restrict__ y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = 3 * 13 * 7680;
  if (idx >= total) return;
  int f = idx % 16;
  int c = (idx / 16) % 480;
  int t = (idx / (16 * 480)) % 13;
  int b = idx / (16 * 480 * 13);
  y[idx] = x[((b * 480 + c) * 16 + f) * 13 + t];
}

// Interleaved-pair RoPE for the audio encoder. q/k layout [39,20,64].
__global__ void audio_rope_kernel(Bf16* __restrict__ x,
                                 const Bf16* __restrict__ cos_t,
                                 const Bf16* __restrict__ sin_t, int rows,
                                 int heads, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = dim / 2;
  int total = rows * heads * pairs;
  if (idx >= total) return;
  int i = idx % pairs;
  int h = (idx / pairs) % heads;
  int r = idx / (pairs * heads);
  // The 39 CNN tokens form one causal segment; positions run 0..38.
  int pos = r;
  Bf16* row = x + (r * heads + h) * dim;
  float c = __bfloat162float(cos_t[pos * pairs + i]);
  float s = __bfloat162float(sin_t[pos * pairs + i]);
  float x0 = __bfloat162float(row[2 * i]);
  float x1 = __bfloat162float(row[2 * i + 1]);
  row[2 * i] = __float2bfloat16_rn(x0 * c - x1 * s);
  row[2 * i + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
}

// Causal MHA within each 13-token segment. Grid (segment*head*query).
__global__ void audio_attn_kernel(const Bf16* __restrict__ q,
                                 const Bf16* __restrict__ k,
                                 const Bf16* __restrict__ v,
                                 Bf16* __restrict__ out, int seg_len, int heads,
                                 int dim, float scale) {
  int shq = blockIdx.x;  // segment*heads*query
  int qq = shq % seg_len;
  int h = (shq / seg_len) % heads;
  int seg = shq / (seg_len * heads);
  int tid = threadIdx.x;
  extern __shared__ float sm[];
  float* scores = sm;  // seg_len
  if (tid < seg_len) {
    int kk = tid;
    float dot = 0.0f;
    const Bf16* qr = q + ((seg * seg_len + qq) * heads + h) * dim;
    const Bf16* kr = k + ((seg * seg_len + kk) * heads + h) * dim;
    for (int d = 0; d < dim; ++d)
      dot += __bfloat162float(qr[d]) * __bfloat162float(kr[d]);
    scores[kk] = (kk <= qq) ? dot * scale : -INFINITY;
  }
  __syncthreads();
  // Softmax over valid keys.
  if (tid == 0) {
    float mx = -INFINITY;
    for (int kk = 0; kk <= qq; ++kk) mx = fmaxf(mx, scores[kk]);
    float sum = 0.0f;
    for (int kk = 0; kk <= qq; ++kk) {
      scores[kk] = expf(scores[kk] - mx);
      sum += scores[kk];
    }
    for (int kk = 0; kk <= qq; ++kk) scores[kk] /= sum;
  }
  __syncthreads();
  if (tid < dim) {
    float acc = 0.0f;
    for (int kk = 0; kk <= qq; ++kk) {
      float p = scores[kk];
      acc += p * __bfloat162float(
                  v[((seg * seg_len + kk) * heads + h) * dim + tid]);
    }
    out[((seg * seg_len + qq) * heads + h) * dim + tid] =
        __float2bfloat16_rn(acc);
  }
}

FishAudioEncoder::FishAudioEncoder(cublasHandle_t handle,
                                   const FishAtdConfig& cfg)
    : handle_(handle), cfg_(cfg) {
  auto alloc = [](Bf16*& p, size_t n) {
    FISH_CUDA_CHECK(cudaMalloc(&p, n * sizeof(Bf16)));
  };
  alloc(packed_, 3 * 128 * 100);
  alloc(c1_, 3 * 480 * 64 * 50);
  alloc(c2_, 3 * 480 * 32 * 25);
  alloc(c3_, 3 * 480 * 16 * 13);
  alloc(perm_, 3 * 13 * 7680);
  alloc(hidden_, 39 * cfg.enc_d_model);
  alloc(norm_, 39 * cfg.enc_d_model);
  alloc(q_, 39 * cfg.enc_d_model);
  alloc(k_, 39 * cfg.enc_d_model);
  alloc(v_, 39 * cfg.enc_d_model);
  alloc(attn_, 39 * cfg.enc_d_model);
  alloc(fc1_, 39 * cfg.enc_ffn);
  alloc(fc2_, 39 * cfg.enc_d_model);
  alloc(proj1_, 39 * cfg.enc_d_model);
  alloc(proj2_, 39 * cfg.enc_out);
  alloc(rope_cos_, 39 * 32);
  alloc(rope_sin_, 39 * 32);

  // Audio RoPE table: 39 positions (one causal segment), 32 frequencies,
  // BF16 (complex pair style).
  const double base = 10000.0;
  std::vector<Bf16> cosh(39 * 32), sinh(39 * 32);
  for (int pos = 0; pos < 39; ++pos) {
    for (int i = 0; i < 32; ++i) {
      double inv = 1.0 / std::pow(base, (2.0 * i) / 64.0);
      double ang = pos * inv;
      cosh[pos * 32 + i] = Bf16(static_cast<float>(std::cos(ang)));
      sinh[pos * 32 + i] = Bf16(static_cast<float>(std::sin(ang)));
    }
  }
  FISH_CUDA_CHECK(cudaMemcpy(rope_cos_, cosh.data(), cosh.size() * sizeof(Bf16),
                             cudaMemcpyHostToDevice));
  FISH_CUDA_CHECK(cudaMemcpy(rope_sin_, sinh.data(), sinh.size() * sizeof(Bf16),
                             cudaMemcpyHostToDevice));
}

FishAudioEncoder::~FishAudioEncoder() {
  for (Bf16* p : {packed_, c1_, c2_, c3_, perm_, hidden_, norm_, q_, k_, v_,
                  attn_, fc1_, fc2_, proj1_, proj2_, rope_cos_, rope_sin_})
    cudaFree(p);
}

void FishAudioEncoder::encode(const Bf16* mel, Bf16* out4, cudaStream_t st) {
  const int D = cfg_.enc_d_model, H = cfg_.enc_heads, HD = D / H;
  const int R = 39;

  pack_blocks_kernel<<<(3 * 128 * 100 + 255) / 256, 256, 0, st>>>(
      mel, packed_);
  conv3x3s2_gelu_kernel<<<(3 * 480 * 64 * 50 + 255) / 256, 256, 0, st>>>(
      packed_, w_.conv1_w, w_.conv1_b, c1_, 3, 1, 480, 128, 100, 64, 50);
  conv3x3s2_gelu_kernel<<<(3 * 480 * 32 * 25 + 255) / 256, 256, 0, st>>>(
      c1_, w_.conv2_w, w_.conv2_b, c2_, 3, 480, 480, 64, 50, 32, 25);
  conv3x3s2_gelu_kernel<<<(3 * 480 * 16 * 13 + 255) / 256, 256, 0, st>>>(
      c2_, w_.conv3_w, w_.conv3_b, c3_, 3, 480, 480, 32, 25, 16, 13);
  permute_conv_kernel<<<(3 * 13 * 7680 + 255) / 256, 256, 0, st>>>(c3_, perm_);
  gemm_bf16(handle_, st, perm_, w_.conv_out_w, hidden_, R, 7680, D);

  for (int li = 0; li < cfg_.enc_layers; ++li) {
    const AudioWeights::Layer& L = w_.layers[li];
    umminfer::qwen38::layer_norm(hidden_, L.ln1_w, L.ln1_b, norm_, R, D,
                                 cfg_.enc_norm_eps, st);
    gemm_bf16(handle_, st, norm_, L.q_w, q_, R, D, D);
    umminfer::qwen38::add_bias(q_, L.q_b, R, D, st);
    gemm_bf16(handle_, st, norm_, L.k_w, k_, R, D, D);
    umminfer::qwen38::add_bias(k_, L.k_b, R, D, st);
    gemm_bf16(handle_, st, norm_, L.v_w, v_, R, D, D);
    umminfer::qwen38::add_bias(v_, L.v_b, R, D, st);

    int rope_total = R * H * (HD / 2);
    audio_rope_kernel<<<(rope_total + 255) / 256, 256, 0, st>>>(
        q_, rope_cos_, rope_sin_, R, H, HD);
    audio_rope_kernel<<<(rope_total + 255) / 256, 256, 0, st>>>(
        k_, rope_cos_, rope_sin_, R, H, HD);

    // One packed causal segment of all 39 CNN tokens (window [255,0] covers it).
    int attn_blocks = H * 39;
    size_t smem = 39 * sizeof(float);
    audio_attn_kernel<<<attn_blocks, 64, smem, st>>>(
        q_, k_, v_, attn_, 39, H, HD, 1.0f / std::sqrt((float)HD));

    gemm_bf16(handle_, st, attn_, L.o_w, fc2_, R, D, D);
    umminfer::qwen38::add_bias(fc2_, L.o_b, R, D, st);
    umminfer::qwen38::add_residual(hidden_, fc2_, R * D, st);

    umminfer::qwen38::layer_norm(hidden_, L.ln2_w, L.ln2_b, norm_, R, D,
                                 cfg_.enc_norm_eps, st);
    gemm_bf16(handle_, st, norm_, L.fc1_w, fc1_, R, D, cfg_.enc_ffn);
    umminfer::qwen38::add_bias(fc1_, L.fc1_b, R, cfg_.enc_ffn, st);
    umminfer::qwen38::gelu_erf_inplace(fc1_, R * cfg_.enc_ffn, st);
    gemm_bf16(handle_, st, fc1_, L.fc2_w, fc2_, R, cfg_.enc_ffn, D);
    umminfer::qwen38::add_bias(fc2_, L.fc2_b, R, D, st);
    umminfer::qwen38::add_residual(hidden_, fc2_, R * D, st);
  }

  umminfer::qwen38::layer_norm(hidden_, w_.ln_post_w, w_.ln_post_b, norm_, R,
                               D, cfg_.enc_norm_eps, st);
  gemm_bf16(handle_, st, norm_, w_.proj1_w, proj1_, R, D, D);
  umminfer::qwen38::add_bias(proj1_, w_.proj1_b, R, D, st);
  umminfer::qwen38::gelu_erf_inplace(proj1_, R * D, st);
  gemm_bf16(handle_, st, proj1_, w_.proj2_w, proj2_, R, D, cfg_.enc_out);
  umminfer::qwen38::add_bias(proj2_, w_.proj2_b, R, cfg_.enc_out, st);

  // Select encoder rows [35,39) -> 4 audio slots.
  FISH_CUDA_CHECK(cudaMemcpyAsync(
      out4, proj2_ + 35 * cfg_.enc_out, 4 * cfg_.enc_out * sizeof(Bf16),
      cudaMemcpyDeviceToDevice, st));
}

}  // namespace fish_atd
