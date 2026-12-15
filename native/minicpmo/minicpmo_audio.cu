// SPDX-License-Identifier: Apache-2.0
// Pure C++20/CUDA implementation of the MiniCPM-o 4.5 streaming audio encoder.
// Math transcription of MiniCPMWhisperEncoder / get_audio_embedding_streaming /
// MultiModalProjector in modeling_minicpmo.py (see minicpmo_audio.hpp).
#include "minicpmo_audio.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/safetensors_shard.hpp"

namespace umminfer::minicpmo {
namespace {

#define MC_CUDA_CHECK(x)                                                       \
  do {                                                                         \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[minicpmo-audio] CUDA error %s at %s:%d\n",        \
                  cudaGetErrorString(_e), __FILE__, __LINE__);                \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define MC_CUBLAS_CHECK(x)                                                     \
  do {                                                                         \
    cublasStatus_t _s = (x);                                                   \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                         \
      std::fprintf(stderr, "[minicpmo-audio] cuBLAS error %d at %s:%d\n",      \
                  (int)_s, __FILE__, __LINE__);                                 \
      return false;                                                             \
    }                                                                          \
  } while (0)

constexpr int kBlock = 256;

__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }

// y[i] = gelu(x[i] + bias[n]) with exact erf GELU (F.gelu default).
__global__ void bias_gelu_kernel(__nv_bfloat16 *y, const __nv_bfloat16 *x,
                                 const __nv_bfloat16 *bias, int M, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  const float v = bf2f(x[i]) + bf2f(bias[i % N]);
  y[i] = f2bf(0.5f * v * (1.0f + erff(v * 0.70710678118654752f)));
}

__global__ void bias_relu_kernel(__nv_bfloat16 *y, const __nv_bfloat16 *x,
                                 const __nv_bfloat16 *bias, int M, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  const float v = bf2f(x[i]) + bf2f(bias[i % N]);
  y[i] = f2bf(v > 0.0f ? v : 0.0f);
}

__global__ void bias_add_kernel(__nv_bfloat16 *y, const __nv_bfloat16 *bias,
                                int M, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  y[i] = f2bf(bf2f(y[i]) + bf2f(bias[i % N]));
}

__global__ void residual_add_kernel(__nv_bfloat16 *x, const __nv_bfloat16 *r,
                                    int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = f2bf(bf2f(x[i]) + bf2f(r[i]));
}

__global__ void add_pos_kernel(__nv_bfloat16 *x, const __nv_bfloat16 *pos,
                               int T, int D, int pos_off) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * D) return;
  const int t = i / D;
  x[i] = f2bf(bf2f(x[i]) + bf2f(pos[(size_t)(pos_off + t) * D + (i % D)]));
}

// x [T,D] in place LayerNorm with gamma/beta [D], fp32 stats.
__global__ void layer_norm_kernel(const __nv_bfloat16 *x, __nv_bfloat16 *y,
                                  const __nv_bfloat16 *gamma,
                                  const __nv_bfloat16 *beta, int T, int D,
                                  float eps) {
  const int row = blockIdx.x;
  if (row >= T) return;
  __shared__ float sh[kBlock];
  const size_t base = (size_t)row * D;
  float sum = 0.0f, sumsq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = bf2f(x[base + d]);
    sum += v;
    sumsq += v * v;
  }
  sh[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  const float mean = sh[0] / D;
  __syncthreads();  // all threads read sh[0] before it is reused for sumsq
  sh[threadIdx.x] = sumsq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  const float var = sh[0] / D - mean * mean;
  const float inv = 1.0f / sqrtf(var + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = bf2f(x[base + d]);
    y[base + d] = f2bf((v - mean) * inv * bf2f(gamma[d]) + bf2f(beta[d]));
  }
}

// Build windowed reflect-centered frames F [T,400] (token major, fp32).
__global__ void frame_window_kernel(const float *pcm, const float *window,
                                   float *frames, int n, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * kNfft) return;
  const int t = i / kNfft;
  const int nn = i % kNfft;
  const int idx = t * kHop + nn;  // index into padded buffer (offset half)
  double v;
  if (idx >= kNfft / 2 && idx < kNfft / 2 + n)
    v = pcm[idx - kNfft / 2];
  else if (idx < kNfft / 2)
    v = pcm[kNfft / 2 - idx];
  else {
    const int d = idx - kNfft / 2;
    v = pcm[2 * n - 2 - d];
  }
  frames[i] = (float)(v * (double)window[nn]);
}

__global__ void power_kernel(const float *re, const float *im, float *pow,
                             int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  pow[i] = re[i] * re[i] + im[i] * im[i];
}

// One-block max reduction over T*80 log-mel values (after log10/floor).
__global__ void mel_max_kernel(const float *melf, int n, float *d_max) {
  __shared__ float sh[kBlock];
  float mx = -INFINITY;
  for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, melf[i]);
  sh[threadIdx.x] = mx;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) *d_max = sh[0];
}

// log10 clamp in place.
__global__ void mel_log_kernel(float *melf, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  melf[i] = log10f(fmaxf(melf[i], 1e-10f));
}

// (v - max8 clamp) -> (v + 4) / 4 -> bf16 token-major [T,80].
__global__ void mel_normalize_kernel(const float *melf, float *d_max,
                                    __nv_bfloat16 *out, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * kNMels) return;
  const float floor_v = d_max[0] - 8.0f;
  const float v = fmaxf(melf[i], floor_v);
  out[i] = f2bf((v + 4.0f) / 4.0f);  // melf is [T,80] token-major
}

// 1-D im2col for token-major input [Tin, C]. Column [Tout, C*K] token major,
// index col[t, c*K+k] = in[t_in*C + c], t_in = stride*t + k - pad.
__global__ void im2col1d_kernel(const __nv_bfloat16 *in, __nv_bfloat16 *col,
                                int Tin, int C, int K, int stride, int pad,
                                int Tout) {
  const int total = Tout * C * K;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int kk = i % K;
  const int q = i / K;
  const int c = q % C;
  const int t = q / C;
  const int tin = stride * t + kk - pad;
  float v = 0.0f;
  if (tin >= 0 && tin < Tin) v = bf2f(in[(size_t)tin * C + c]);
  col[i] = f2bf(v);
}

// Copy trimmed CNN rows into the contiguous token buffer.
__global__ void trim_copy_kernel(const __nv_bfloat16 *src, __nv_bfloat16 *dst,
                                int src_off, int T, int D) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * D) return;
  dst[i] = src[(size_t)src_off * D + i];
}

// Append current K/V rows (from fused qkv [M,3D]) into per-layer caches.
__global__ void append_kv_kernel(const __nv_bfloat16 *qkv, __nv_bfloat16 *kc,
                                __nv_bfloat16 *vc, int M, int past, int D) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * D) return;
  const int m = i / D;
  const int d = i % D;
  const size_t dst = (size_t)(past + m) * D + d;
  kc[dst] = qkv[(size_t)m * 3 * D + D + d];
  vc[dst] = qkv[(size_t)m * 3 * D + 2 * D + d];
}

// Bidirectional multi-head self-attention with KV cache. One warp per
// (query token, head); each lane owns two of the 64 head dims.
// q lives in qkv [M,3D]; kc/vc are [Smax,D] for this layer.
__global__ void attention_kernel(const __nv_bfloat16 *qkv,
                                const __nv_bfloat16 *kc,
                                const __nv_bfloat16 *vc,
                                __nv_bfloat16 *out, int M, int S, float scale) {
  const int mh = blockIdx.x;
  const int m = mh / kHeads;
  const int h = mh % kHeads;
  const int lane = threadIdx.x;  // 0..31, owns dims 2*lane, 2*lane+1
  const int d0 = 2 * lane;
  const int qbase = m * 3 * kDModel + h * kHeadDim;
  const float q0 = bf2f(qkv[qbase + d0]);
  const float q1 = bf2f(qkv[qbase + d0 + 1]);
  float acc0 = 0.0f, acc1 = 0.0f;
  float m_max = -INFINITY;
  float l_sum = 0.0f;
  for (int s = 0; s < S; ++s) {
    const int kb = s * kDModel + h * kHeadDim;
    float dot = q0 * bf2f(kc[kb + d0]) + q1 * bf2f(kc[kb + d0 + 1]);
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float score = dot * scale;
    const float m_new = fmaxf(m_max, score);
    const float corr = expf(m_max - m_new);
    const float p = expf(score - m_new);
    acc0 = acc0 * corr + p * bf2f(vc[kb + d0]);
    acc1 = acc1 * corr + p * bf2f(vc[kb + d0 + 1]);
    l_sum = l_sum * corr + p;
    m_max = m_new;
  }
  const int ob = m * kDModel + h * kHeadDim;
  out[ob + d0] = f2bf(acc0 / l_sum);
  out[ob + d0 + 1] = f2bf(acc1 / l_sum);
}

// AvgPool1d(kernel=5, stride=5) token-major [T,D] -> [N,D].
__global__ void avg_pool_kernel(const __nv_bfloat16 *x, __nv_bfloat16 *out,
                                int T, int N, int D) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int n = i / D;
  const int d = i % D;
  float acc = 0.0f;
  for (int j = 0; j < kPoolStep; ++j)
    acc += bf2f(x[(size_t)(n * kPoolStep + j) * D + d]);
  out[i] = f2bf(acc / kPoolStep);
}

struct LayerW {
  __nv_bfloat16 *qkv_w = nullptr;
  __nv_bfloat16 *qkv_b = nullptr;  // [3D] (k bias is zero)
  __nv_bfloat16 *ow = nullptr, *ob = nullptr;
  __nv_bfloat16 *ln1w = nullptr, *ln1b = nullptr;
  __nv_bfloat16 *f1w = nullptr, *f1b = nullptr;
  __nv_bfloat16 *f2w = nullptr, *f2b = nullptr;
  __nv_bfloat16 *ln2w = nullptr, *ln2b = nullptr;
};

}  // namespace

struct MinicpmoAudioEncoder::Impl {
  cublasHandle_t handle = nullptr;
  int gpu = 0;
  std::vector<void *> allocs;
  size_t bytes = 0;

  __nv_bfloat16 *c1w = nullptr, *c1b = nullptr;
  __nv_bfloat16 *c2w = nullptr, *c2b = nullptr;
  __nv_bfloat16 *pos = nullptr;
  __nv_bfloat16 *lnw = nullptr, *lnb = nullptr;
  LayerW layers[kLayers];
  __nv_bfloat16 *p1w = nullptr, *p1b = nullptr;
  __nv_bfloat16 *p2w = nullptr, *p2b = nullptr;

  // KV cache: two arrays of [kLayers * kMaxPos * D]. Streaming and offline use
  // separate storage so an offline pass cannot mutate the streaming cache.
  __nv_bfloat16 *kcache = nullptr, *vcache = nullptr;
  __nv_bfloat16 *okcache = nullptr, *ovcache = nullptr;

  // Workspace (sized for kMaxPos tokens).
  __nv_bfloat16 *d_mel = nullptr;     // [max_mel_frames * 80] token-major
  __nv_bfloat16 *col = nullptr;       // im2col
  __nv_bfloat16 *x = nullptr;         // [MAX,D] residual stream
  __nv_bfloat16 *h = nullptr;         // [MAX,D]
  __nv_bfloat16 *a = nullptr;        // [MAX,D]
  __nv_bfloat16 *b = nullptr;         // [MAX,D]
  __nv_bfloat16 *qkv = nullptr;      // [MAX,3D]
  __nv_bfloat16 *fc1 = nullptr;      // [MAX,4096]

  // GPU mel frontend.
  static constexpr int kMaxMelFrames = 3000;
  static constexpr int kMaxPcm = 480000;
  float *d_pcm = nullptr;
  float *d_window = nullptr;
  float *d_cosW = nullptr;  // [201,400]
  float *d_sinW = nullptr;  // [201,400], negative sine
  float *d_melW = nullptr;  // [80,201]
  float *d_frames = nullptr;
  float *d_re = nullptr, *d_im = nullptr, *d_pow = nullptr;
  float *d_melf = nullptr;
  float *d_max = nullptr;

  void *alloc(size_t nbytes) {
    void *p = nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    allocs.push_back(p);
    bytes += nbytes;
    return p;
  }
  __nv_bfloat16 *alloc_bf(size_t n) { return static_cast<__nv_bfloat16 *>(alloc(n * 2)); }

  ~Impl() {
    if (handle) cublasDestroy(handle);
    for (void *p : allocs) cudaFree(p);
  }

  bool upload(const native_common::ShardedSafeTensors &st, const std::string &name,
              __nv_bfloat16 **dst) {
    if (!st.contains(name)) {
      std::fprintf(stderr, "[minicpmo-audio] missing tensor %s\n", name.c_str());
      return false;
    }
    const auto &t = st.info(name);
    *dst = alloc_bf(native_common::ShardedSafeTensors::numel(t.shape));
    MC_CUDA_CHECK(cudaMemcpy(*dst, st.host_ptr(t), t.byte_size, cudaMemcpyHostToDevice));
    return true;
  }

  // Fused q/k/v weight [3D,D] and bias [3D] from the three separate tensors.
  bool upload_qkv(const native_common::ShardedSafeTensors &st, int li) {
    const std::string p = "apm.layers." + std::to_string(li) + ".self_attn.";
    LayerW &L = layers[li];
    L.qkv_w = alloc_bf(3 * kDModel * kDModel);
    L.qkv_b = alloc_bf(3 * kDModel);
    MC_CUDA_CHECK(cudaMemset(L.qkv_b, 0, 3 * kDModel * 2));
    const char *which[3] = {"q_proj", "k_proj", "v_proj"};
    for (int r = 0; r < 3; ++r) {
      const std::string wn = p + which[r] + ".weight";
      const auto &tw = st.info(wn);
      __nv_bfloat16 *dst = L.qkv_w + (size_t)r * kDModel * kDModel;
      MC_CUDA_CHECK(cudaMemcpy(dst, st.host_ptr(tw), tw.byte_size, cudaMemcpyHostToDevice));
      if (r != 1) {  // k_proj has no bias
        const std::string bn = p + which[r] + ".bias";
        const auto &tb = st.info(bn);
        __nv_bfloat16 *bdst = L.qkv_b + (size_t)r * kDModel;
        MC_CUDA_CHECK(cudaMemcpy(bdst, st.host_ptr(tb), tb.byte_size, cudaMemcpyHostToDevice));
      }
    }
    return true;
  }

  // Row-major linear y[M,N] = x[M,K] @ w[N,K]^T + bias handled by caller.
  bool gemm(cudaStream_t stream, const __nv_bfloat16 *w, const __nv_bfloat16 *x,
            __nv_bfloat16 *y, int M, int N, int K) {
    MC_CUBLAS_CHECK(cublasSetStream(handle, stream));
    const float alpha = 1.0f, beta = 0.0f;
    // Column-major view trick: W storage is [K,N] col-major for row [N,K].
    MC_CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K, x,
        CUDA_R_16BF, K, &beta, y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return true;
  }

  // FP32 row-major linear y[M,N] = x[M,K] @ w[N,K]^T (mel frontend).
  bool gemm_f32(cudaStream_t stream, const float *w, const float *x, float *y,
                int M, int N, int K) {
    MC_CUBLAS_CHECK(cublasSetStream(handle, stream));
    const float alpha = 1.0f, beta = 0.0f;
    MC_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, K, x,
                                K, &beta, y, N));
    return true;
  }

  bool load(const std::string &model_dir, int gpu_id) {
    gpu = gpu_id;
    MC_CUDA_CHECK(cudaSetDevice(gpu));
    native_common::ShardedSafeTensors st(model_dir);
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;

    if (!upload(st, "apm.conv1.weight", &c1w) || !upload(st, "apm.conv1.bias", &c1b) ||
        !upload(st, "apm.conv2.weight", &c2w) || !upload(st, "apm.conv2.bias", &c2b) ||
        !upload(st, "apm.embed_positions.weight", &pos) ||
        !upload(st, "apm.layer_norm.weight", &lnw) || !upload(st, "apm.layer_norm.bias", &lnb))
      return false;

    for (int i = 0; i < kLayers; ++i) {
      LayerW &L = layers[i];
      const std::string p = "apm.layers." + std::to_string(i) + ".";
      if (!upload_qkv(st, i)) return false;
      if (!upload(st, p + "self_attn.out_proj.weight", &L.ow) ||
          !upload(st, p + "self_attn.out_proj.bias", &L.ob) ||
          !upload(st, p + "self_attn_layer_norm.weight", &L.ln1w) ||
          !upload(st, p + "self_attn_layer_norm.bias", &L.ln1b) ||
          !upload(st, p + "fc1.weight", &L.f1w) || !upload(st, p + "fc1.bias", &L.f1b) ||
          !upload(st, p + "fc2.weight", &L.f2w) || !upload(st, p + "fc2.bias", &L.f2b) ||
          !upload(st, p + "final_layer_norm.weight", &L.ln2w) ||
          !upload(st, p + "final_layer_norm.bias", &L.ln2b))
        return false;
    }
    if (!upload(st, "audio_projection_layer.linear1.weight", &p1w) ||
        !upload(st, "audio_projection_layer.linear1.bias", &p1b) ||
        !upload(st, "audio_projection_layer.linear2.weight", &p2w) ||
        !upload(st, "audio_projection_layer.linear2.bias", &p2b))
      return false;

    const size_t cache_n = (size_t)kLayers * kMaxPos * kDModel;
    kcache = alloc_bf(cache_n);
    vcache = alloc_bf(cache_n);
    okcache = alloc_bf(cache_n);
    ovcache = alloc_bf(cache_n);
    d_mel = alloc_bf(kNMels * kMaxMelFrames);
    col = alloc_bf(kMaxPos * kDModel * 3);
    x = alloc_bf((size_t)kMaxPos * kDModel);
    // h also holds conv1's stride-1 output [M,1024] with M up to kMaxMelFrames.
    h = alloc_bf((size_t)kMaxMelFrames * kDModel);
    a = alloc_bf((size_t)kMaxPos * kDModel);
    // b is [T,1024] in the transformer but [T,4096] for projector linear2.
    b = alloc_bf((size_t)kMaxPos * kFfn);
    qkv = alloc_bf((size_t)kMaxPos * 3 * kDModel);
    fc1 = alloc_bf((size_t)kMaxPos * kFfn);

    // GPU mel frontend tables and scratch.
    d_pcm = static_cast<float *>(alloc(kMaxPcm * sizeof(float)));
    d_window = static_cast<float *>(alloc(kNfft * sizeof(float)));
    d_cosW = static_cast<float *>(alloc(kFftBins * kNfft * sizeof(float)));
    d_sinW = static_cast<float *>(alloc(kFftBins * kNfft * sizeof(float)));
    d_melW = static_cast<float *>(alloc(kNMels * kFftBins * sizeof(float)));
    d_frames = static_cast<float *>(alloc(kMaxMelFrames * kNfft * sizeof(float)));
    d_re = static_cast<float *>(alloc(kMaxMelFrames * kFftBins * sizeof(float)));
    d_im = static_cast<float *>(alloc(kMaxMelFrames * kFftBins * sizeof(float)));
    d_pow = static_cast<float *>(alloc(kMaxMelFrames * kFftBins * sizeof(float)));
    d_melf = static_cast<float *>(alloc(kMaxMelFrames * kNMels * sizeof(float)));
    d_max = static_cast<float *>(alloc(sizeof(float)));

    std::vector<float> win(kNfft), cosw(kFftBins * kNfft), sinw(kFftBins * kNfft);
    constexpr double kPi = 3.14159265358979323846;
    for (int n = 0; n < kNfft; ++n) win[n] = (float)(0.5 - 0.5 * std::cos(2.0 * kPi * n / kNfft));
    for (int k = 0; k < kFftBins; ++k)
      for (int n = 0; n < kNfft; ++n) {
        const double a = 2.0 * kPi * k * n / kNfft;
        cosw[(size_t)k * kNfft + n] = (float)std::cos(a);
        sinw[(size_t)k * kNfft + n] = (float)(-std::sin(a));
      }
    const auto &bank = mel_filter_bank_80();  // [201][80]
    std::vector<float> melw(kNMels * kFftBins);
    for (int m = 0; m < kNMels; ++m)
      for (int b = 0; b < kFftBins; ++b) melw[(size_t)m * kFftBins + b] = (float)bank[(size_t)b * kNMels + m];
    MC_CUDA_CHECK(cudaMemcpy(d_window, win.data(), win.size() * 4, cudaMemcpyHostToDevice));
    MC_CUDA_CHECK(cudaMemcpy(d_cosW, cosw.data(), cosw.size() * 4, cudaMemcpyHostToDevice));
    MC_CUDA_CHECK(cudaMemcpy(d_sinW, sinw.data(), sinw.size() * 4, cudaMemcpyHostToDevice));
    MC_CUDA_CHECK(cudaMemcpy(d_melW, melw.data(), melw.size() * 4, cudaMemcpyHostToDevice));
    return true;
  }

  // PCM -> d_mel [T,80] bf16 token-major via GPU STFT + Slaney mel.
  bool mel_gpu(const float *pcm, int n, int T, cudaStream_t stream) {
    if (n > kMaxPcm || T > kMaxMelFrames) return false;
    MC_CUDA_CHECK(cudaMemcpyAsync(d_pcm, pcm, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    {
      const int total = T * kNfft;
      frame_window_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          d_pcm, d_window, d_frames, n, T);
    }
    if (!gemm_f32(stream, d_cosW, d_frames, d_re, T, kFftBins, kNfft)) return false;
    if (!gemm_f32(stream, d_sinW, d_frames, d_im, T, kFftBins, kNfft)) return false;
    power_kernel<<<(T * kFftBins + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        d_re, d_im, d_pow, T * kFftBins);
    if (!gemm_f32(stream, d_melW, d_pow, d_melf, T, kNMels, kFftBins)) return false;
    mel_log_kernel<<<(T * kNMels + kBlock - 1) / kBlock, kBlock, 0, stream>>>(d_melf, T * kNMels);
    mel_max_kernel<<<1, kBlock, 0, stream>>>(d_melf, T * kNMels, d_max);
    mel_normalize_kernel<<<(T * kNMels + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        d_melf, d_max, d_mel, T);
    return true;
  }

  void clear_cache(cudaStream_t s) {
    cudaMemsetAsync(kcache, 0, (size_t)kLayers * kMaxPos * kDModel * 2, s);
    cudaMemsetAsync(vcache, 0, (size_t)kLayers * kMaxPos * kDModel * 2, s);
  }

  // Full forward from host PCM. Returns pooled token count.
  int encode(const float *pcm, int n, int pre_trim, int suf_trim,
             int &past_len, bool update_cache, __nv_bfloat16 *d_out,
             cudaStream_t stream, __nv_bfloat16 *kc_base, __nv_bfloat16 *vc_base) {
    const int M = n / kHop;
    if (M <= 0) return 0;
    const int C = cnn_out_len(M);
    const int T = C - pre_trim - suf_trim;
    if (n > kMaxPcm || M > kMaxMelFrames || T <= 0 || T > kMaxPos ||
        past_len + T > kMaxPos) {
      std::fprintf(stderr, "[minicpmo-audio] bad geometry n=%d M=%d C=%d T=%d past=%d\n", n, M, C,
                   T, past_len);
      return -1;
    }
    if (!mel_gpu(pcm, n, M, stream)) return -1;
    // conv1: M frames, k=3 s=1 p=1, 80 -> 1024.
    {
      const int Tin = M, Tout = M, Cc = kNMels, K = 3;
      const int total = Tout * Cc * K;
      im2col1d_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          d_mel, col, Tin, Cc, K, 1, 1, Tout);
      if (!gemm(stream, c1w, col, h, Tout, kDModel, Cc * K)) return -1;
      bias_gelu_kernel<<<(Tout * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          h, h, c1b, Tout, kDModel);
    }
    // conv2: k=3 s=2 p=1, 1024 -> 1024. h currently [M,1024].
    const int Tout2 = C;
    {
      const int total = Tout2 * kDModel * 3;
      im2col1d_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          h, col, M, kDModel, 3, 2, 1, Tout2);
      if (!gemm(stream, c2w, col, a, Tout2, kDModel, kDModel * 3)) return -1;
      bias_gelu_kernel<<<(Tout2 * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          a, a, c2b, Tout2, kDModel);
    }
    // Trim CNN frames and move into x [T,1024].
    {
      const int off = pre_trim;
      const int n = T * kDModel;
      trim_copy_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(a, x, off, T, kDModel);
    }
    add_pos_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        x, pos, T, kDModel, past_len);

    const int S = past_len + T;
    const float scale = 1.0f / sqrtf((float)kHeadDim);
    for (int li = 0; li < kLayers; ++li) {
      LayerW &L = layers[li];
      layer_norm_kernel<<<T, kBlock, 0, stream>>>(x, h, L.ln1w, L.ln1b, T, kDModel, 1e-5f);
      if (!gemm(stream, L.qkv_w, h, qkv, T, 3 * kDModel, kDModel)) return -1;
      bias_add_kernel<<<(T * 3 * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          qkv, L.qkv_b, T, 3 * kDModel);
      __nv_bfloat16 *kc = kc_base + (size_t)li * kMaxPos * kDModel;
      __nv_bfloat16 *vc = vc_base + (size_t)li * kMaxPos * kDModel;
      append_kv_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          qkv, kc, vc, T, past_len, kDModel);
      attention_kernel<<<T * kHeads, 32, 0, stream>>>(qkv, kc, vc, a, T, S, scale);
      if (!gemm(stream, L.ow, a, b, T, kDModel, kDModel)) return -1;
      bias_add_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          b, L.ob, T, kDModel);
      residual_add_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          x, b, T * kDModel);

      layer_norm_kernel<<<T, kBlock, 0, stream>>>(x, a, L.ln2w, L.ln2b, T, kDModel, 1e-5f);
      if (!gemm(stream, L.f1w, a, fc1, T, kFfn, kDModel)) return -1;
      bias_gelu_kernel<<<(T * kFfn + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          fc1, fc1, L.f1b, T, kFfn);
      if (!gemm(stream, L.f2w, fc1, b, T, kDModel, kFfn)) return -1;
      bias_add_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          b, L.f2b, T, kDModel);
      residual_add_kernel<<<(T * kDModel + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
          x, b, T * kDModel);
    }
    layer_norm_kernel<<<T, kBlock, 0, stream>>>(x, a, lnw, lnb, T, kDModel, 1e-5f);

    // audio_projection_layer: linear1 -> ReLU -> linear2 (then pool).
    if (!gemm(stream, p1w, a, fc1, T, 4096, kDModel)) return -1;
    bias_relu_kernel<<<(T * 4096 + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        fc1, fc1, p1b, T, 4096);
    if (!gemm(stream, p2w, fc1, b, T, 4096, 4096)) return -1;
    bias_add_kernel<<<(T * 4096 + kBlock - 1) / kBlock, kBlock, 0, stream>>>(b, p2b, T, 4096);

    const int N = avg_pool1d_len(T);
    avg_pool_kernel<<<(N * 4096 + kBlock - 1) / kBlock, kBlock, 0, stream>>>(b, d_out, T, N, 4096);
    if (update_cache) past_len += T;
    return N;
  }
};

MinicpmoAudioEncoder::~MinicpmoAudioEncoder() {
#if defined(__CUDACC__)
  delete impl_;
#endif
}

bool MinicpmoAudioEncoder::load(const std::string &model_dir, int gpu_id) {
#if defined(__CUDACC__)
  if (loaded_) return true;
  impl_ = new Impl();
  try {
    if (!impl_->load(model_dir, gpu_id)) {
      delete impl_;
      impl_ = nullptr;
      return false;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[minicpmo-audio] load exception: %s\n", e.what());
    delete impl_;
    impl_ = nullptr;
    return false;
  }
  gpu_id_ = gpu_id;
  device_bytes_ = impl_->bytes;
  loaded_ = true;
  return true;
#else
  (void)model_dir;
  (void)gpu_id;
  return false;
#endif
}

void MinicpmoAudioEncoder::reset_cache() {
  past_len_ = 0;
  chunk_calls_ = 0;
#if defined(__CUDACC__)
  if (impl_) {
    cudaSetDevice(gpu_id_);
    // Drain work on any caller stream before zeroing, then zero synchronously so
    // a later stream (including a cudaStreamNonBlocking one) cannot race.
    cudaDeviceSynchronize();
    impl_->clear_cache(nullptr);
    cudaStreamSynchronize(nullptr);
  }
#endif
}

int MinicpmoAudioEncoder::encode_chunk(const float *pcm, int n, int pre_mel,
                                      int suf_mel, __nv_bfloat16 *out,
                                      cudaStream_t stream) {
#if defined(__CUDACC__)
  if (!loaded_ || !pcm || n <= 0 || !out) return -1;
  cudaSetDevice(gpu_id_);
  const int pre_trim = pre_mel > 0 ? (pre_mel + 1) / 2 : 0;
  const int suf_trim = suf_mel > 0 ? (suf_mel + 1) / 2 : 0;
  // Mirror the reference auto-reset rule before issuing the chunk.
  const int raw_cnn = cnn_out_len(n / kHop);
  if (past_len_ + raw_cnn >= kMaxPos) {
    std::fprintf(stderr, "[minicpmo-audio] cache exceeds %d, reset\n", kMaxPos);
    past_len_ = 0;
    if (impl_) impl_->clear_cache(stream);
  }
  return impl_->encode(pcm, n, pre_trim, suf_trim, past_len_, true, out, stream,
                        impl_->kcache, impl_->vcache);
#else
  (void)pcm; (void)n; (void)pre_mel; (void)suf_mel; (void)out; (void)stream;
  return -1;
#endif
}

int MinicpmoAudioEncoder::encode_chunk_streaming(const float *pcm, int n,
                                                 __nv_bfloat16 *out,
                                                 cudaStream_t stream) {
  if (!loaded_ || !pcm || n <= 0 || !out) return -1;
  const int pre = chunk_calls_ == 0 ? 0 : 2;
  const int suf = 2;
  const int rc = encode_chunk(pcm, n, pre, suf, out, stream);
  if (rc >= 0) ++chunk_calls_;  // keep call convention aligned on failure
  return rc;
}

int MinicpmoAudioEncoder::encode_offline(const float *pcm, int n,
                                         __nv_bfloat16 *out,
                                         cudaStream_t stream) {
#if defined(__CUDACC__)
  if (!loaded_ || !pcm || n <= 0 || !out) return -1;
  cudaSetDevice(gpu_id_);
  int off_past = 0;
  return impl_->encode(pcm, n, 0, 0, off_past, false, out, stream,
                      impl_->okcache, impl_->ovcache);
#else
  (void)pcm; (void)n; (void)out; (void)stream;
  return -1;
#endif
}

}  // namespace umminfer::minicpmo
