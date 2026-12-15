// SPDX-License-Identifier: Apache-2.0
// FP32 CUDA port of MiniCPM-o 4.5 token2wav: UpsampleConformerEncoderV2 +
// CausalConditionalCFM (DiT, 10 Euler steps, CFG 0.7) and HiFT vocoder.
//
// Reference math: stepfun-ai/Step-Audio2 cosyvoice2/ + flashcosyvoice.
// Weight tensors are exported to clean FP32 safetensors with weight-norm
// folded by the offline prep step.
#include "minicpmo_token2wav.hpp"

#include "common/safetensors_shard.hpp"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::minicpmo {
namespace {

#define T2W_CUDA_CHECK(x)                                                     \
  do {                                                                        \
    cudaError_t _e = (x);                                                     \
    if (_e != cudaSuccess)                                                    \
      throw std::runtime_error(std::string("CUDA: ") +                       \
                               cudaGetErrorString(_e) + " " + __FILE__ + ":" +\
                               std::to_string(__LINE__));                     \
  } while (0)
#define T2W_CUBLAS_CHECK(x)                                                    \
  do {                                                                        \
    cublasStatus_t _s = (x);                                                  \
    if (_s != CUBLAS_STATUS_SUCCESS)                                          \
      throw std::runtime_error("cublas " + std::to_string(_s));               \
  } while (0)

using native_common::ShardedSafeTensors;

// Enumerate tensor names from a standalone safetensors header (the shared
// reader keeps its parsed map private; it still owns mmap + info/host_ptr).
std::vector<std::string> header_keys(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  uint64_t hlen = 0;
  f.read(reinterpret_cast<char*>(&hlen), 8);
  std::string hj(hlen, '\0');
  f.read(hj.data(), hlen);
  auto j = nlohmann::json::parse(hj);
  std::vector<std::string> keys;
  for (auto it = j.begin(); it != j.end(); ++it)
    if (it.key() != "__metadata__") keys.push_back(it.key());
  return keys;
}

void gemm_nt(cublasHandle_t h, const float* x, const float* w, float* y, int M,
             int N, int K) {
  const float a = 1.0f, b = 0.0f;
  T2W_CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, w, K,
                              x, K, &b, y, N));
}

static void dump_dev_f32(const char* path, const float* d, size_t n) {
  if (!std::getenv("MCP_DUMP")) return;
  std::vector<float> h(n);
  cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(h.data()), n * 4);
}

__global__ void add_bias_kernel(float* x, const float* bias, int B, int T,
                                int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n = B * T * C;
  if (idx >= n) return;
  int c = idx % C;
  x[idx] += bias[c];
}
// Bias for channel-major [B,C,T]: channel is the slow dimension.
__global__ void add_bias_ch_kernel(float* x, const float* bias, int C, int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * T) return;
  int c = idx / T;
  x[idx] += bias[c];
}

__global__ void add_kernel(float* a, const float* b, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

// LayerNorm over last dim C. gamma/beta may be null (affine=False).
__global__ void layernorm_kernel(const float* x, const float* gamma,
                                 const float* beta, float* y, int rows, int C,
                                 float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * C;
  float* yr = y + (size_t)row * C;
  __shared__ double ss[256];
  __shared__ double sq[256];
  int tid = threadIdx.x;
  double sum = 0.0, sumsq = 0.0;
  for (int i = tid; i < C; i += blockDim.x) {
    sum += (double)xr[i];
    sumsq += (double)xr[i] * xr[i];
  }
  ss[tid] = sum; sq[tid] = sumsq;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (tid < o) { ss[tid] += ss[tid + o]; sq[tid] += sq[tid + o]; }
    __syncthreads();
  }
  float mean = (float)(ss[0] / C);
  float var = (float)(sq[0] / C - (double)mean * mean);
  float inv = 1.0f / sqrtf(var + eps);
  for (int i = tid; i < C; i += blockDim.x) {
    float v = (xr[i] - mean) * inv;
    if (gamma) v *= gamma[i];
    if (beta) v += beta[i];
    yr[i] = v;
  }
}

__global__ void silu_kernel(float* x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v / (1.0f + expf(-v)); }
}
__global__ void gelu_tanh_kernel(float* x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  }
}
__global__ void mish_kernel(float* x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v * tanhf(log1pf(expf(v))); }
}
__global__ void leaky_relu_kernel(float* x, size_t n, float neg) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v > 0 ? v : neg * v; }
}

// Update a conv cache to the last cl frames of [cache|x].
__global__ void conv_cache_update_kernel(const float* x, const float* cache,
                                        float* newcache, int B, int C, int T,
                                        int cl) {
  int b = blockIdx.y, c = blockIdx.x, j = threadIdx.x;
  if (j >= cl) return;
  int L = cl + T;
  int src = L - cl + j;  // position in [cache|x]
  float v;
  if (src < cl) v = cache[((size_t)b * C + c) * cl + src];
  else v = x[((size_t)b * C + c) * T + (src - cl)];
  newcache[((size_t)b * C + c) * cl + j] = v;
}

// Im2col for one batch element. Writes col[(ic*K+k)*To + t] (row-major
// [Cin*K, To]). stateful=true reads the causal concat [cache(cl)|x(T)] with
// stride 1; otherwise applies explicit padding/dilation to x.
__global__ void im2col_kernel(const float* x, const float* cache, float* col,
                              int Cin, int T, int cl, int K, int stride,
                              int dilation, int pad, int To, int stateful) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int CK = Cin * K;
  if (idx >= CK * To) return;
  int t = idx % To;
  int ck = idx / To;
  int ic = ck / K, k = ck % K;
  float v = 0.f;
  if (stateful) {
    int q = t + k * dilation;  // index into [cache|x], stride 1
    if (q < cl) v = cache[((size_t)ic) * cl + q];
    else if (q < cl + T) v = x[((size_t)ic) * T + (q - cl)];
  } else {
    int q = t * stride - pad + k * dilation;
    if (q >= 0 && q < T) v = x[((size_t)ic) * T + q];
  }
  col[(size_t)ck * To + t] = v;
}

// Gather matrix for ConvTranspose1d: col[ci*K+k, ot] = x[ci,it] when
// ot = it*stride - pad + k (else 0).
__global__ void col_t_kernel(const float* x, float* col, int Cin, int T, int K,
                             int stride, int pad, int To) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int CK = Cin * K;
  if (idx >= CK * To) return;
  int ot = idx % To, ck = idx / To;
  int ci = ck / K, k = ck % K;
  float v = 0.f;
  int num = ot + pad - k;
  if (num >= 0 && num % stride == 0) {
    int it = num / stride;
    if (it < T) v = x[(size_t)ci * T + it];
  }
  col[(size_t)ck * To + ot] = v;
}
// Transpose ConvTranspose weight [Cin,Cout,K] -> [Cout,Cin,K].
__global__ void transpose_wt_kernel(const float* w, float* wt, int Cin,
                                    int Cout, int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n = Cin * Cout * K;
  if (idx >= n) return;
  int k = idx % K, tmp = idx / K;
  int co = tmp % Cout, ci = tmp / Cout;
  wt[((size_t)co * Cin + ci) * K + k] = w[((size_t)ci * Cout + co) * K + k];
}

__global__ void gather_embed_kernel(const float* table, const int* ids,
                                    float* out, int T, int D, int vocab) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  int t = idx / D, d = idx % D;
  int id = ids[t];
  if (id < 0 || id >= vocab) id = 0;
  out[(size_t)t * D + d] = table[(size_t)id * D + d];
}

// Nearest-neighbour x2 upsample for [B,C,T] -> [B,C,2T].
__global__ void nearest_x2_kernel(const float* x, float* y, int B, int C,
                                 int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n = B * C * 2 * T;
  if (idx >= n) return;
  int t2 = idx % (2 * T);
  int tmp = idx / (2 * T);
  int c = tmp % C, b = tmp / C;
  int t = t2 / 2;
  y[idx] = x[((size_t)b * C + c) * T + t];
}

// Append current K/V [B,T,H,D] (interleaved) to planar cache [B,H,Tcap,D] at
// offset hist, for the given head layout.
__global__ void append_kv_kernel(const float* kv, float* cache, int B, int T,
                                int H, int D, int hist, int Tcap) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n = B * T * H * D;
  if (idx >= n) return;
  int d = idx % D;
  int h = (idx / D) % H;
  int t = (idx / (D * H)) % T;
  int b = idx / (D * H * T);
  size_t src = ((size_t)(b * T + t) * H + h) * D + d;
  size_t dst = (((size_t)b * H + h) * Tcap + hist + t) * D + d;
  cache[dst] = kv[src];
}

// Build planar Kcat/Vcat [B,H,Tk,D] = cache[hist] + cur interleaved.
__global__ void concat_kv_kernel(const float* cache, const float* cur,
                                float* out, int B, int H, int D, int hist,
                                int Tcur, int Tcap) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int Tk = hist + Tcur;
  if (idx >= B * H * Tk * D) return;
  int d = idx % D;
  int k = (idx / D) % Tk;
  int h = (idx / (D * Tk)) % H;
  int b = idx / (D * Tk * H);
  float v;
  if (k < hist) v = cache[(((size_t)b * H + h) * Tcap + k) * D + d];
  else v = cur[((size_t)(b * Tcur + (k - hist)) * H + h) * D + d];
  out[idx] = v;
}

// MHA scores for DiT (no mask): q interleaved [B,Tq,H,D], k planar [B,H,Tk,D].
__global__ void mha_scores_kernel(const float* q, const float* k, float* s,
                                  int B, int Tq, int H, int D, int Tk,
                                  float scale) {
  int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x;
  const float* qr = q + (((size_t)b * Tq + qi) * H + h) * D;
  for (int kj = threadIdx.x; kj < Tk; kj += blockDim.x) {
    const float* kr = k + ((size_t)b * H + h) * Tk * D + (size_t)kj * D;
    float dot = 0;
    for (int d = 0; d < D; ++d) dot += qr[d] * kr[d];
    s[(((size_t)b * H + h) * Tq + qi) * Tk + kj] = dot * scale;
  }
}
__global__ void mha_softmax_kernel(float* s, int B, int H, int Tq, int Tk) {
  int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x;
  float* row = s + (((size_t)b * H + h) * Tq + qi) * Tk;
  float mx = -1e30f;
  for (int j = threadIdx.x; j < Tk; j += blockDim.x) mx = fmaxf(mx, row[j]);
  __shared__ float sh[256];
  sh[threadIdx.x] = mx;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + o]);
    __syncthreads();
  }
  mx = sh[0];
  double sum = 0;
  for (int j = threadIdx.x; j < Tk; j += blockDim.x) { row[j] = expf(row[j] - mx); sum += row[j]; }
  // reduce sum via shared
  sh[threadIdx.x] = (float)sum;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  float inv = 1.0f / sh[0];
  for (int j = threadIdx.x; j < Tk; j += blockDim.x) row[j] *= inv;
}
__global__ void mha_out_kernel(const float* p, const float* v, float* out,
                               int B, int Tq, int H, int D, int Tk) {
  int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x, d = threadIdx.x;
  if (d >= D) return;
  float acc = 0;
  const float* pr = p + (((size_t)b * H + h) * Tq + qi) * Tk;
  const float* vr = v + ((size_t)b * H + h) * Tk * D;
  for (int j = 0; j < Tk; ++j) acc += pr[j] * vr[(size_t)j * D + d];
  out[(((size_t)b * Tq + qi) * H + h) * D + d] = acc;
}

// Timestep sinusoidal embedding: scalar t -> freq [B,256].
__global__ void timestep_freq_kernel(float tval, float* out, int B) {
  int b = blockIdx.x;
  int i = threadIdx.x;  // 0..127
  if (i >= 128) return;
  float half = 128.0f;
  float freq = expf(-logf(10000.0f) * i / half);
  float a = tval * 1000.0f * freq;
  out[b * 256 + i] = cosf(a);
  out[b * 256 + i + 128] = sinf(a);
}

// Apply adaLN modulate: y[b,t,c] = x*(1+scale[b,c]) + shift[b,c].
__global__ void modulate_kernel(const float* x, const float* shift,
                               const float* scale, float* y, int B, int T,
                               int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * T * C) return;
  int c = idx % C;
  int b = (idx / C) % T;  // placeholder
  int bb = idx / (T * C);
  (void)b;
  y[idx] = x[idx] * (1.0f + scale[bb * C + c]) + shift[bb * C + c];
}

// SiLU on a contiguous vector (alias for silu_kernel but named for clarity).
__global__ void silu_inplace_kernel(float* x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v / (1.0f + expf(-v)); }
}

}  // namespace

struct MinicpmoToken2Wav::Impl {
  std::unique_ptr<ShardedSafeTensors> st;
  cublasHandle_t cublas = nullptr;
  int dev = 0;
  std::unordered_map<std::string, float*> W;
  std::vector<float*> owned;

  // workspace helpers
  std::vector<float*> pool;
  size_t pool_bytes = 0;

  // flow streaming state
  bool flow_inited = false;
  int prompt_mel_T = 0;
  // conformer caches
  float *conf_cnn1 = nullptr, *conf_cnn2 = nullptr;  // [1,512,2],[1,512,4]
  // KV histories: 6 first + 4 up layers, each [1,8,Tcap,64] K and V
  std::vector<float*> conf_k1, conf_v1, conf_k2, conf_v2;
  std::vector<int> conf_len1, conf_len2;
  int conf_t1 = 0, conf_t2 = 0;
  // DiT per-euler-step caches: [10][16] K,V [2,8,Tcap,64]; conv [10][16] two [2,512,2]
  struct DitCache { float *k = nullptr, *v = nullptr, *c1 = nullptr, *c2 = nullptr; int t = 0; };
  std::vector<std::vector<DitCache>> dit;  // [steps][layers]
  int dit_t = 0;
  // noise table
  float* noise = nullptr;
  float* spk80_dev = nullptr;
  // ESPnet relative positional encoding table (9999 x 512), host cache.
  std::vector<float> pe_host;

  // HiFT state
  float *hift_mel_cache = nullptr;  // [1,80,8]
  float *hift_src_cache = nullptr;  // [1,1,3840]
  float *hift_sp_cache = nullptr;   // [1,3840]
  int hift_mel_n = 0, hift_src_n = 0, hift_sp_n = 0;
  int hift_chunk_seq = 0;
  float *dev_hann16 = nullptr, *dev_tc = nullptr, *dev_ts = nullptr,
        *dev_ham = nullptr;
  bool hift_inited = false;
  std::vector<float> hamming;
  std::vector<float> hann16;

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
    for (auto p : owned) cudaFree(p);
    for (auto p : pool) cudaFree(p);
    if (noise) cudaFree(noise);
  }

  float* tensor(const std::string& k) {
    auto it = W.find(k);
    if (it == W.end()) throw std::runtime_error("missing weight " + k);
    return it->second;
  }

  void load(const std::string& dir, int gpu) {
    T2W_CUDA_CHECK(cudaSetDevice(gpu));
    dev = gpu;
    st = std::make_unique<ShardedSafeTensors>(dir);
    T2W_CUBLAS_CHECK(cublasCreate(&cublas));
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(dir))
      if (e.path().extension() == ".safetensors")
        files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    for (const auto& fp : files) {
      for (const auto& name : header_keys(fp)) {
        const auto& info = st->info(name);
        if (info.dtype != "F32")
          throw std::runtime_error("expected F32 export for " + name +
                                   " got " + info.dtype);
        float* d = nullptr;
        T2W_CUDA_CHECK(cudaMalloc(&d, info.byte_size));
        T2W_CUDA_CHECK(cudaMemcpy(d, st->host_ptr(info), info.byte_size,
                                  cudaMemcpyHostToDevice));
        W[name] = d;
        owned.push_back(d);
      }
    }
    // noise table from golden fixture? No: load from the exported flow is not
    // possible (rand_noise is non-persistent). The runtime generates its own;
    // parity harness injects the golden noise via set_noise_fixture.
    hamming = hamming_window_f32(2 * kHiftSourceCache);
    hann16 = hann_periodic_f32(16);
    // Build the exact ESPnet rel-pos table (max_len=5000, d=512).
    {
      const int L = 5000, D = kFlowHidden;
      std::vector<float> pos(L * D), neg(L * D);
      for (int p = 0; p < L; ++p) {
        for (int i = 0; i < D / 2; ++i) {
          float div = expf(-logf(10000.0f) * (2.0f * i) / D);
          float a = p * div;
          pos[p * D + 2 * i] = sinf(a);
          pos[p * D + 2 * i + 1] = cosf(a);
          neg[p * D + 2 * i] = sinf(-a);
          neg[p * D + 2 * i + 1] = cosf(-a);
        }
      }
      pe_host.resize((2 * L - 1) * D);
      // pe_positive = flip(pos)
      for (int p = 0; p < L; ++p)
        std::memcpy(pe_host.data() + (L - 1 - p) * D, pos.data() + p * D,
                    D * sizeof(float));
      // pe_negative = neg[1:]
      for (int p = 1; p < L; ++p)
        std::memcpy(pe_host.data() + L * D + (p - 1) * D, neg.data() + p * D,
                    D * sizeof(float));
    }
    // allocate noise table 30000*80
    T2W_CUDA_CHECK(cudaMalloc(&noise, (size_t)80 * 30000 * 4));
    reset_stream();
  }

  void set_noise(const std::vector<float>& n) {
    T2W_CUDA_CHECK(cudaMemcpy(noise, n.data(), n.size() * 4,
                             cudaMemcpyHostToDevice));
  }

  void reset_stream() {
    flow_inited = false;
    hift_inited = false;
    conf_t1 = conf_t2 = 0;
    dit_t = 0;
    // allocate / zero caches lazily with fixed capacities
    const int TCAP = 4096;
    auto zalloc = [&](float*& p, size_t n) {
      if (!p) T2W_CUDA_CHECK(cudaMalloc(&p, n * 4));
      T2W_CUDA_CHECK(cudaMemset(p, 0, n * 4));
    };
    zalloc(conf_cnn1, (size_t)1 * 512 * 2);
    zalloc(conf_cnn2, (size_t)1 * 512 * 4);
    for (auto*& v : conf_k1) if (v) { cudaFree(v); v = nullptr; }
    for (auto*& v : conf_v1) if (v) { cudaFree(v); v = nullptr; }
    for (auto*& v : conf_k2) if (v) { cudaFree(v); v = nullptr; }
    for (auto*& v : conf_v2) if (v) { cudaFree(v); v = nullptr; }
    conf_k1.assign(6, nullptr); conf_v1.assign(6, nullptr);
    conf_k2.assign(4, nullptr); conf_v2.assign(4, nullptr);
    conf_len1.assign(6, 0); conf_len2.assign(4, 0);
    for (int l = 0; l < 6; ++l) {
      T2W_CUDA_CHECK(cudaMalloc(&conf_k1[l], (size_t)8 * TCAP * 64 * 4));
      T2W_CUDA_CHECK(cudaMalloc(&conf_v1[l], (size_t)8 * TCAP * 64 * 4));
    }
    for (int l = 0; l < 4; ++l) {
      T2W_CUDA_CHECK(cudaMalloc(&conf_k2[l], (size_t)8 * TCAP * 64 * 4));
      T2W_CUDA_CHECK(cudaMalloc(&conf_v2[l], (size_t)8 * TCAP * 64 * 4));
    }
    for (auto& steps : dit) for (auto& d : steps) {
      if (d.k) cudaFree(d.k); if (d.v) cudaFree(d.v);
      if (d.c1) cudaFree(d.c1); if (d.c2) cudaFree(d.c2);
    }
    dit.assign(kFlowSteps, std::vector<DitCache>(kFlowDiTLayers));
    for (int s = 0; s < kFlowSteps; ++s)
      for (int l = 0; l < kFlowDiTLayers; ++l) {
        auto& d = dit[s][l];
        T2W_CUDA_CHECK(cudaMalloc(&d.k, (size_t)2 * 8 * TCAP * 64 * 4));
        T2W_CUDA_CHECK(cudaMalloc(&d.v, (size_t)2 * 8 * TCAP * 64 * 4));
        T2W_CUDA_CHECK(cudaMalloc(&d.c1, (size_t)2 * 512 * 2 * 4));
        T2W_CUDA_CHECK(cudaMalloc(&d.c2, (size_t)2 * 512 * 2 * 4));
        cudaMemset(d.c1, 0, (size_t)2 * 512 * 2 * 4);
        cudaMemset(d.c2, 0, (size_t)2 * 512 * 2 * 4);
        d.t = 0;
      }
    if (!hift_mel_cache) T2W_CUDA_CHECK(cudaMalloc(&hift_mel_cache, (size_t)1 * 80 * 8 * 4));
    if (!hift_src_cache) T2W_CUDA_CHECK(cudaMalloc(&hift_src_cache, (size_t)1 * 1 * kHiftSourceCache * 4));
    if (!hift_sp_cache) T2W_CUDA_CHECK(cudaMalloc(&hift_sp_cache, (size_t)1 * kHiftSourceCache * 4));
    T2W_CUDA_CHECK(cudaMemset(hift_mel_cache, 0, (size_t)80 * 8 * 4));
    T2W_CUDA_CHECK(cudaMemset(hift_src_cache, 0, (size_t)kHiftSourceCache * 4));
    T2W_CUDA_CHECK(cudaMemset(hift_sp_cache, 0, (size_t)kHiftSourceCache * 4));
    hift_mel_n = hift_src_n = hift_sp_n = 0;
    hift_chunk_seq = 0;
    // Persistent STFT/twiddle/Hamming tables (uploaded once).
    if (!dev_hann16) T2W_CUDA_CHECK(cudaMalloc(&dev_hann16, 16 * 4));
    if (!dev_tc) T2W_CUDA_CHECK(cudaMalloc(&dev_tc, 256 * 4));
    if (!dev_ts) T2W_CUDA_CHECK(cudaMalloc(&dev_ts, 256 * 4));
    if (!dev_ham)
      T2W_CUDA_CHECK(cudaMalloc(&dev_ham, (size_t)2 * kHiftSourceCache * 4));
    cudaMemcpy(dev_hann16, hann16.data(), 16 * 4, cudaMemcpyHostToDevice);
    {
      std::vector<float> hc(256), hs(256);
      for (int j = 0; j < 16; ++j)
        for (int n = 0; n < 16; ++n) {
          float a = 2.f * kPi * j * n / 16.f;
          hc[j * 16 + n] = cosf(a);
          hs[j * 16 + n] = sinf(a);
        }
      cudaMemcpy(dev_tc, hc.data(), 256 * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dev_ts, hs.data(), 256 * 4, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(dev_ham, hamming.data(), (size_t)2 * kHiftSourceCache * 4,
               cudaMemcpyHostToDevice);
  }

  // ---- small linear/activation helpers operating on device buffers ----
  // y [M,out] = x[M,in] @ W[out,in]^T + b[out]
  void linear(const float* x, const float* Wt, const float* b, float* y, int M,
              int in, int out) {
    gemm_nt(cublas, x, Wt, y, M, out, in);
    if (b) add_bias_kernel<<<(M * out + 255) / 256, 256>>>(y, b, 1, M, out);
  }
};

using Impl = MinicpmoToken2Wav::Impl;

// Bump slab arena: one/few large device blocks, O(1) sub-allocation. All
// temporaries live until the Arena is destroyed (end of one window call).
struct Arena {
  struct Block { char* base = nullptr; size_t cap = 0, used = 0; };
  std::vector<Block> blocks;
  static constexpr size_t kAlign = 256;
  static constexpr size_t kBlock = (size_t)64 << 20;

  void* alloc_bytes(size_t bytes) {
    size_t need = (bytes + kAlign - 1) & ~(kAlign - 1);
    for (auto& b : blocks) {
      if (b.used + need <= b.cap) {
        void* p = b.base + b.used;
        b.used += need;
        return p;
      }
    }
    size_t cap = std::max(kBlock, need);
    Block b;
    T2W_CUDA_CHECK(cudaMalloc((void**)&b.base, cap));
    b.cap = cap;
    void* p = b.base;
    b.used = need;
    blocks.push_back(b);
    return p;
  }
  float* F(size_t n) { return (float*)alloc_bytes(n * 4); }
  int* I(size_t n) { return (int*)alloc_bytes(n * 4); }
  ~Arena() { for (auto& b : blocks) cudaFree(b.base); }
};

__global__ void transpose_btc_kernel(const float* x, float* y, int B, int T,
                                     int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * T * C) return;
  int c = idx % C, t = (idx / C) % T, b = idx / (C * T);
  y[((size_t)b * C + c) * T + t] = x[idx];
}
__global__ void transpose_ctb_kernel(const float* x, float* y, int B, int C,
                                     int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C * T) return;
  int t = idx % T, c = (idx / T) % C, b = idx / (C * T);
  y[((size_t)b * T + t) * C + c] = x[idx];
}
__global__ void add_head_bias_kernel(const float* q, const float* bu, float* out,
                                     int T, int H, int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * H * D) return;
  int d = idx % D, h = (idx / D) % H;
  out[idx] = q[idx] + bu[h * D + d];
}
// bd = qv[T,H,D] @ p[Lp,H,D]^T -> bd[H,T,Lp]
__global__ void rel_bd_kernel(const float* qv, const float* p, float* bd, int T,
                              int H, int D, int Lp) {
  int h = blockIdx.y, qi = blockIdx.x, lj = blockIdx.z * blockDim.x + threadIdx.x;
  if (lj >= Lp) return;
  float acc = 0;
  for (int d = 0; d < D; ++d)
    acc += qv[((size_t)qi * H + h) * D + d] * p[((size_t)lj * H + h) * D + d];
  bd[((size_t)h * T + qi) * Lp + lj] = acc;
}
__global__ void add_scale_kernel(float* a, const float* b, int n, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = (a[i] + b[i]) * scale;
}
__global__ void scale_kernel(float* x, int n, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= scale;
}
__global__ void copy_rows_kernel(const float* src, float* dst, int rows, int C,
                                int src_stride) {
  int r = blockIdx.x, i = threadIdx.x;
  if (r >= rows) return;
  for (int c = i; c < C; c += blockDim.x) dst[(size_t)r * C + c] = src[(size_t)r * src_stride + c];
}

// Exact ESPnet rel_shift on host. bd layout [H,Tq,Lp] -> out [H,Tq,S], S=Lp/2+1.
static void rel_shift_host(std::vector<float>& x, int H, int Tq, int Lp) {
  int S = Lp / 2 + 1;
  std::vector<float> out((size_t)H * Tq * S, 0.f);
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < Tq; ++i)
      for (int kj = 0; kj < S; ++kj) {
        int j0 = kj + Tq - i;  // column in padded P (Lp+1)
        float v = 0.f;
        if (j0 > 0 && j0 <= Lp) v = x[((size_t)h * Tq + i) * Lp + (j0 - 1)];
        out[((size_t)h * Tq + i) * S + kj] = v;
      }
  x.swap(out);
}

static void lin(Impl& I, const float* x, const std::string& wk,
                const std::string& bk, float* y, int M, int in, int out) {
  gemm_nt(I.cublas, x, I.tensor(wk), y, M, out, in);
  if (!bk.empty())
    add_bias_kernel<<<(M * out + 255) / 256, 256>>>(y, I.tensor(bk), 1, M, out);
}

// Convolution via im2col + cuBLAS GEMM (fast on H100/H20 for these shapes).
// W is [Cout,Cin,K] row-major; y [B,Cout,To] channel-major. `cache` is the
// per-batch causal history [B,Cin,cl] for stateful convs (cl=K-1, stride 1).
static void conv1d_gemm(Impl& I, Arena& A, const float* x, const float* cache,
                        const float* W, const float* bias, float* y, int B,
                        int Cin, int Cout, int T, int K, int stride,
                        int dilation, int pad, int To, int stateful) {
  const int CK = Cin * K;
  const float alpha = 1.f, beta = 0.f;
  for (int b = 0; b < B; ++b) {
    float* col = A.F((size_t)CK * To);
    const float* xb = x + (size_t)b * Cin * T;
    const float* cb = cache ? cache + (size_t)b * Cin * (K - 1) : nullptr;
    int cl = K - 1;
    im2col_kernel<<<(CK * To + 255) / 256, 256>>>(
        xb, cb, col, Cin, T, cl, K, stride, dilation, pad, To, stateful);
    float* yb = y + (size_t)b * Cout * To;
    // y[Cout,To] = W[Cout,CK] @ col[CK,To] (column-major recipe).
    T2W_CUBLAS_CHECK(cublasSgemm(I.cublas, CUBLAS_OP_N, CUBLAS_OP_N, To, Cout,
                                 CK, &alpha, col, To, W, CK, &beta, yb, To));
    if (bias)
      add_bias_ch_kernel<<<(To * Cout + 255) / 256, 256>>>(yb, bias, Cout, To);
  }
}

// ConvTranspose1d via gather + cuBLAS. Wt stored [Cin,Cout,K]; we transpose
// per call into [Cout,Cin,K] and GEMM.
static void conv_t_gemm(Impl& I, Arena& A, const float* x, const float* Wt,
                        const float* bias, float* y, int B, int Cin, int Cout,
                        int T, int K, int stride, int pad, int To) {
  const int CK = Cin * K;
  const float alpha = 1.f, beta = 0.f;
  float* wt = A.F((size_t)Cout * CK);
  transpose_wt_kernel<<<(Cin * Cout * K + 255) / 256, 256>>>(Wt, wt, Cin, Cout,
                                                            K);
  for (int b = 0; b < B; ++b) {
    float* col = A.F((size_t)CK * To);
    const float* xb = x + (size_t)b * Cin * T;
    col_t_kernel<<<(CK * To + 255) / 256, 256>>>(xb, col, Cin, T, K, stride, pad,
                                                 To);
    float* yb = y + (size_t)b * Cout * To;
    T2W_CUBLAS_CHECK(cublasSgemm(I.cublas, CUBLAS_OP_N, CUBLAS_OP_N, To, Cout,
                                 CK, &alpha, col, To, wt, CK, &beta, yb, To));
    if (bias)
      add_bias_ch_kernel<<<(To * Cout + 255) / 256, 256>>>(yb, bias, Cout, To);
  }
}

// ============================ HiFT vocoder ============================
// ConvTranspose1d: w [Cin,Cout,K], x [B,Cin,T] -> y [B,Cout,To].
// ot = it*stride - pad + k  =>  it*stride = ot + pad - k.
__global__ void conv_t_kernel(const float* x, const float* w, const float* bias,
                              float* y, int B, int Cin, int Cout, int T, int K,
                              int stride, int pad, int To) {
  int co = blockIdx.x, b = blockIdx.y;
  int ot = blockIdx.z * blockDim.x + threadIdx.x;
  if (co >= Cout || b >= B || ot >= To) return;
  float acc = bias ? bias[co] : 0.0f;
  for (int ic = 0; ic < Cin; ++ic) {
    for (int k = 0; k < K; ++k) {
      int num = ot + pad - k;
      if (num < 0 || num % stride) continue;
      int it = num / stride;
      if (it >= T) continue;
      acc += x[((size_t)b * Cin + ic) * T + it] *
             w[((size_t)ic * Cout + co) * K + k];
    }
  }
  y[((size_t)b * Cout + co) * To + ot] = acc;
}

// Snake activation on channel-major x [B,C,T]: x + 1/(a+eps)*sin(x*a)^2.
__global__ void snake_kernel(float* x, const float* alpha, int B, int C, int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C * T) return;
  int c = (idx / T) % C;
  float a = alpha[c];
  float v = x[idx];
  float s = sinf(v * a);
  x[idx] = v + s * s / (a + 1e-9f);
}
__global__ void elu_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v > 0.f ? v : expf(v) - 1.f; }
}
__global__ void exp_inplace_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = expf(x[i]);
}
__global__ void sin_inplace_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = sinf(x[i]);
}
__global__ void tanh_inplace_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i]);
}
__global__ void clamp_kernel(float* x, int n, float lo, float hi) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = fminf(hi, fmaxf(lo, x[i]));
}
// Prepend one reflected sample (ReflectionPad1d((1,0))): y=[x[1],x[0],x[1],...].
__global__ void reflect_pad_left1_kernel(const float* x, float* y, int B, int C,
                                         int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C * (T + 1)) return;
  int t = idx % (T + 1);
  int bc = idx / (T + 1);
  int src = t == 0 ? 1 : t - 1;
  y[idx] = x[(size_t)bc * T + src];
}

// Source STFT: reflect-pad 8 each side, periodic Hann window, rfft n=16 hop=4.
// Writes channel-major [18,Tf]: real bins 0..8 then imag bins 0..8.
__global__ void hift_stft_kernel(const float* s, const float* w, float* out,
                                 int L, int Tf) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Tf * 9) return;
  int f = idx / 9, k = idx % 9;
  float re = 0.f, im = 0.f;
  for (int n = 0; n < 16; ++n) {
    int q = f * 4 + n;
    int oi;
    if (q < 8) oi = 8 - q;
    else if (q < 8 + L) oi = q - 8;
    else { int r = q - (8 + L); oi = L - 2 - r; }
    float v = s[oi] * w[n];
    float ang = -2.f * kPi * k * n / 16.f;
    re += v * cosf(ang);
    im += v * sinf(ang);
  }
  out[(size_t)k * Tf + f] = re;
  out[(size_t)(9 + k) * Tf + f] = im;
}

// Inverse FFT per frame. cp [18,Tf] = logmag(0:9), phase_raw(9:18).
// fr [Tf,16] real inverse-FFT values (1/16 scale).
__global__ void hift_ifft_kernel(const float* cp, const float* tc,
                                 const float* ts, float* fr, int Tf) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Tf * 16) return;
  int t = idx / 16, n = idx % 16;
  float acc = 0.f;
  for (int j = 0; j < 16; ++j) {
    float Fre, Fim;
    if (j <= 8) {
      float m = expf(cp[(size_t)j * Tf + t]);
      float p = sinf(cp[(size_t)(9 + j) * Tf + t]);
      Fre = m * cosf(p);
      Fim = m * sinf(p);
    } else {
      int k = 16 - j;  // mirror bin
      float m = expf(cp[(size_t)k * Tf + t]);
      float p = sinf(cp[(size_t)(9 + k) * Tf + t]);
      Fre = m * cosf(p);
      Fim = -m * sinf(p);  // conj
    }
    acc += Fre * tc[j * 16 + n] - Fim * ts[j * 16 + n];
  }
  fr[idx] = acc / 16.f;
}

// Weighted overlap-add + COLA envelope, then drop 8 samples each side.
// fr [Tf,16], w[16] -> out [Lout] where Lout = Tf*4 - 16 ... == source len.
__global__ void hift_ola_kernel(const float* fr, const float* w, float* out,
                                int Tf, int Lout) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lout) return;
  int q = i + 8;  // coordinate in the untrimmed OLA buffer
  float num = 0.f, env = 0.f;
  int n0 = q & 3;
  for (int n = n0; n < 16; n += 4) {
    int tt = (q - n) / 4;
    if (tt < 0 || tt >= Tf) continue;
    float wn = w[n];
    num += fr[(size_t)tt * 16 + n] * wn;
    env += wn * wn;
  }
  out[i] = num / (env + 1e-20f);
}

// Crossfade first ov samples: cur[i]*win[i] + prev[i]*win[ov+i].
__global__ void hift_crossfade_kernel(float* cur, const float* prev_tail,
                                       const float* win, int ov) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ov) return;
  cur[i] = cur[i] * win[i] + prev_tail[i] * win[ov + i];
}
// Copy the last K time frames of channel-major src [C,M] into dst [C,K].
__global__ void mel_tail_kernel(const float* src, float* dst, int C, int M,
                                 int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * K) return;
  int c = idx / K, j = idx % K;
  dst[(size_t)c * K + j] = src[(size_t)c * M + (M - K + j)];
}
// Concat cached mel [C,n] (channel-major) + new [C,T] into out [C,n+T].
__global__ void mel_concat_kernel(const float* cache, const float* neu,
                                  float* out, int C, int n, int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = C * (n + T);
  if (idx >= total) return;
  int c = idx / (n + T), t = idx % (n + T);
  out[(size_t)c * (n + T) + t] =
      t < n ? cache[(size_t)c * n + t] : neu[(size_t)c * T + (t - n)];
}

// One HiFT ResBlock: 3 dilation groups [1,3,5], each with two Snake+conv
// pairs. `k` is the block's fixed kernel size (3/7/11); convs1 use the
// group dilation, convs2 dilation 1. x [1,C,T] in place.
static void hift_resblock(Impl& I, Arena& A, float* x, int C, int T, int rb,
                          const std::string& pfx, int k) {
  const int dils[3] = {1, 3, 5};
  for (int g = 0; g < 3; ++g) {
    int d = dils[g];
    int pad1 = d * (k - 1) / 2;
    int pad2 = (k - 1) / 2;
    float* s1 = A.F((size_t)C * T);
    cudaMemcpyAsync(s1, x, (size_t)C * T * 4, cudaMemcpyDeviceToDevice, 0);
    snake_kernel<<<(C * T + 255) / 256, 256>>>(
        s1, I.tensor(pfx + ".activations1." + std::to_string(g) + ".alpha"),
        1, C, T);
    float* c1 = A.F((size_t)C * T);
    conv1d_gemm(I, A, s1, nullptr,
                I.tensor(pfx + ".convs1." + std::to_string(g) + ".weight"),
                I.tensor(pfx + ".convs1." + std::to_string(g) + ".bias"), c1, 1,
                C, C, T, k, 1, d, pad1, T, 0);
    float* s2 = A.F((size_t)C * T);
    cudaMemcpyAsync(s2, c1, (size_t)C * T * 4, cudaMemcpyDeviceToDevice, 0);
    snake_kernel<<<(C * T + 255) / 256, 256>>>(
        s2, I.tensor(pfx + ".activations2." + std::to_string(g) + ".alpha"),
        1, C, T);
    float* c2 = A.F((size_t)C * T);
    conv1d_gemm(I, A, s2, nullptr,
                I.tensor(pfx + ".convs2." + std::to_string(g) + ".weight"),
                I.tensor(pfx + ".convs2." + std::to_string(g) + ".bias"), c2, 1,
                C, C, T, k, 1, 1, pad2, T, 0);
    add_kernel<<<(C * T + 255) / 256, 256>>>(x, c2, (size_t)C * T);
  }
}

// Full HiFT decoder. mel [1,80,M] channel-major; src [1,1,Ls] (already
// cache-overwritten by the caller). Returns clamped speech [1,Ls] in `out`.
static float* hift_decode(Impl& I, Arena& A, const float* mel,
                          const float* src, int M, int Ls) {
  const int H = 16;
  const float* w = I.dev_hann16;
  const float* tc = I.dev_tc;
  const float* ts = I.dev_ts;
  // Source STFT -> sstft [18,Tf].
  int Tf = 1 + (Ls + 16 - 16) / 4;  // reflect pad +16, n_fft16, hop4
  float* sstft = A.F((size_t)18 * Tf);
  hift_stft_kernel<<<(Tf * 9 + 255) / 256, 256>>>(src, w, sstft, Ls, Tf);
  if (std::getenv("MCP_DUMP"))
    dump_dev_f32("/tmp/w129-4/build/h_stft.f32", sstft, (size_t)18 * Tf);

  // conv_pre: 80 -> 512, k7 pad3.
  int T = M;
  float* x = A.F((size_t)512 * T);
  conv1d_gemm(I, A, mel, nullptr, I.tensor("conv_pre.weight"),
              I.tensor("conv_pre.bias"), x, 1, 80, 512, T, 7, 1, 1, 3, T, 0);
  if (std::getenv("MCP_DUMP"))
    dump_dev_f32("/tmp/w129-4/build/h_pre.f32", x, (size_t)512 * T);

  const int up_rates[3] = {8, 5, 3};
  const int up_k[3] = {16, 11, 7};
  const int up_pad[3] = {(16 - 8) / 2, (11 - 5) / 2, (7 - 3) / 2};
  const int up_cin[3] = {512, 256, 128};
  const int up_cout[3] = {256, 128, 64};
  const int sd_k[3] = {30, 6, 1};
  const int sd_stride[3] = {15, 3, 1};
  const int sd_pad[3] = {7, 1, 0};
  const int sd_cout[3] = {256, 128, 64};
  const int main_k[3] = {3, 7, 11};
  const int src_k[3] = {7, 7, 11};

  for (int i = 0; i < 3; ++i) {
    leaky_relu_kernel<<<(up_cin[i] * T + 255) / 256, 256>>>(x, up_cin[i] * T,
                                                            0.1f);
    int To = (T - 1) * up_rates[i] - 2 * up_pad[i] + up_k[i];
    float* xu = A.F((size_t)up_cout[i] * To);
    conv_t_gemm(I, A, x, I.tensor("ups." + std::to_string(i) + ".weight"),
                I.tensor("ups." + std::to_string(i) + ".bias"), xu, 1,
                up_cin[i], up_cout[i], T, up_k[i], up_rates[i], up_pad[i], To);
    x = xu;
    T = To;
    if (i == 2) {
      // ReflectionPad1d((1,0)) on the last upsample output.
      float* xp = A.F((size_t)up_cout[i] * (T + 1));
      reflect_pad_left1_kernel<<<(up_cout[i] * (T + 1) + 255) / 256, 256>>>(
          x, xp, 1, up_cout[i], T);
      x = xp;
      ++T;
    }
    // source down + source resblock, fused into x.
    int Tsd = (Tf + 2 * sd_pad[i] - (sd_k[i] - 1) - 1) / sd_stride[i] + 1;
    float* si = A.F((size_t)sd_cout[i] * Tsd);
    conv1d_gemm(I, A, sstft, nullptr,
                I.tensor("source_downs." + std::to_string(i) + ".weight"),
                I.tensor("source_downs." + std::to_string(i) + ".bias"), si, 1,
                18, sd_cout[i], Tf, sd_k[i], sd_stride[i], 1, sd_pad[i], Tsd,
                0);
    hift_resblock(I, A, si, sd_cout[i], Tsd, i,
                  "source_resblocks." + std::to_string(i), src_k[i]);
    // x and si must share length T.
    add_kernel<<<(sd_cout[i] * T + 255) / 256, 256>>>(x, si,
                                                     (size_t)sd_cout[i] * T);
    // 3 main resblocks averaged.
    float* acc = A.F((size_t)sd_cout[i] * T);
    cudaMemset(acc, 0, (size_t)sd_cout[i] * T * 4);
    for (int j = 0; j < 3; ++j) {
      int rb = i * 3 + j;
      float* xr = A.F((size_t)sd_cout[i] * T);
      cudaMemcpyAsync(xr, x, (size_t)sd_cout[i] * T * 4, cudaMemcpyDeviceToDevice, 0);
      hift_resblock(I, A, xr, sd_cout[i], T, rb,
                    "resblocks." + std::to_string(rb), main_k[j]);
      add_kernel<<<(sd_cout[i] * T + 255) / 256, 256>>>(
          acc, xr, (size_t)sd_cout[i] * T);
    }
    // x = acc / 3
    float inv3 = 1.f / 3.f;
    // scale via a small kernel reuse: multiply acc in place then copy to x.
    scale_kernel<<<(sd_cout[i] * T + 255) / 256, 256>>>(acc,
                                                        sd_cout[i] * T, inv3);
    cudaMemcpyAsync(x, acc, (size_t)sd_cout[i] * T * 4, cudaMemcpyDeviceToDevice, 0);
  }
  // final leaky ReLU slope 0.01 (default) then conv_post 64->18 k7 pad3.
  leaky_relu_kernel<<<(64 * T + 255) / 256, 256>>>(x, 64 * T, 0.01f);
  float* cp = A.F((size_t)18 * T);
  conv1d_gemm(I, A, x, nullptr, I.tensor("conv_post.weight"),
              I.tensor("conv_post.bias"), cp, 1, 64, 18, T, 7, 1, 1, 3, T, 0);
  if (std::getenv("MCP_DUMP"))
    dump_dev_f32("/tmp/w129-4/build/h_cp.f32", cp, (size_t)18 * T);
  // ISTFT. T (convpost frames) should equal Tf.
  float* fr = A.F((size_t)T * 16);
  hift_ifft_kernel<<<(T * 16 + 255) / 256, 256>>>(cp, tc, ts, fr, T);
  float* speech = A.F((size_t)Ls);
  hift_ola_kernel<<<(Ls + 255) / 256, 256>>>(fr, w, speech, T, Ls);
  if (std::getenv("MCP_DUMP"))
    dump_dev_f32("/tmp/w129-4/build/h_raw.f32", speech, (size_t)Ls);
  clamp_kernel<<<(Ls + 255) / 256, 256>>>(speech, Ls, -0.99f, 0.99f);
  return speech;
}

__global__ void abs_inplace_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = fabsf(x[i]);
}

// ConvRNNF0Predictor: 5 weight-norm-folded k3 convs + ELU, Linear(512->1),
// abs. mel [1,80,M] channel-major -> f0 [M].
static float* hift_f0(Impl& I, Arena& A, const float* mel, int M) {
  float* x = A.F((size_t)512 * M);
  conv1d_gemm(I, A, mel, nullptr,
              I.tensor("f0_predictor.condnet.0.weight"),
              I.tensor("f0_predictor.condnet.0.bias"), x, 1, 80, 512, M, 3, 1,
              1, 1, M, 0);
  elu_kernel<<<(512 * M + 255) / 256, 256>>>(x, 512 * M);
  for (int c = 2; c <= 8; c += 2) {
    float* y = A.F((size_t)512 * M);
    conv1d_gemm(I, A, x, nullptr,
                I.tensor("f0_predictor.condnet." + std::to_string(c) +
                             ".weight"),
                I.tensor("f0_predictor.condnet." + std::to_string(c) + ".bias"),
                y, 1, 512, 512, M, 3, 1, 1, 1, M, 0);
    elu_kernel<<<(512 * M + 255) / 256, 256>>>(y, 512 * M);
    x = y;
  }
  // channel [1,512,M] -> time [M,512], classifier Linear -> [M,1].
  float* ht = A.F((size_t)M * 512);
  transpose_ctb_kernel<<<(M * 512 + 255) / 256, 256>>>(x, ht, 1, 512, M);
  float* f0 = A.F((size_t)M);
  lin(I, ht, "f0_predictor.classifier.weight",
      "f0_predictor.classifier.bias", f0, M, 512, 1);
  abs_inplace_kernel<<<(M + 255) / 256, 256>>>(f0, M);
  return f0;
}

// ---- Neural source (SineGen2 + NSF linear merge) ----
// Per-mel harmonic fractional cycles rad[m,h] = f0[m]*(h+1)/sr mod 1.
// The reference down-samples the nearest-upsampled step signal by 1/480 with
// linear interpolation whose taps land at mid-frame, so this is exactly the
// down-sampled rad (the single-sample initial phase is discarded).
__global__ void src_rad_kernel(const float* f0, float* rad, int M, int H,
                               float sr) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * H) return;
  int m = idx / H, h = idx % H;
  float r = f0[m] * (h + 1) / sr;
  rad[idx] = r - floorf(r);
}
// Cumulative phase (cycles -> radians), one thread per harmonic.
__global__ void src_cumsum_kernel(const float* rad, float* phase, int M, int H) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H) return;
  double acc = 0;
  for (int m = 0; m < M; ++m) {
    acc += rad[m * H + h];
    phase[m * H + h] = (float)(acc * 2.0 * kPi);
  }
}
// Linear upsample of (ups*phase_m) from M to Ls with torch align_corners=False.
__global__ void src_phase_up_kernel(const float* phase_m, float* phase_s, int M,
                                    int Ls, int H, float ups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Ls * H) return;
  int s = idx / H, h = idx % H;
  float scale = (float)M / (float)Ls;
  float src = ((float)s + 0.5f) * scale - 0.5f;
  int x0 = (int)floorf(src);
  float w1 = src - (float)x0;
  int x1 = x0 + 1;
  x0 = min(max(x0, 0), M - 1);
  x1 = min(max(x1, 0), M - 1);
  float a = phase_m[x0 * H + h] * ups;
  float b = phase_m[x1 * H + h] * ups;
  phase_s[idx] = a * (1.0f - w1) + b * w1;
}
static __device__ uint32_t src_hash(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU;
  x ^= x >> 16; return x;
}
// Merge harmonics: sine*uv + shaped noise, then learned linear(9->1)+tanh.
// noise_d may be null; then deterministic Gaussian noise is generated.
__global__ void src_merge_kernel(const float* phase_s, const float* wlin,
                                 const float* blin, const float* f0,
                                 const float* noise_d, float* out, int M,
                                 int Ls, int H, uint32_t seed) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= Ls) return;
  int m = s / 480;
  float uv = f0[m] > 10.f ? 1.f : 0.f;
  float noise_amp = uv * 0.003f + (1.f - uv) * (0.1f / 3.f);
  float acc = blin[0];
  for (int h = 0; h < H; ++h) {
    float sine = sinf(phase_s[s * H + h]) * 0.1f;
    float nz;
    if (noise_d) {
      nz = noise_d[s * H + h];
    } else {
      uint32_t i = (uint32_t)s * H + (uint32_t)h;
      float u1 = (src_hash(seed + i * 2u) + 1u) / 4294967296.0f;
      float u2 = (src_hash(seed + i * 2u + 1u) + 1u) / 4294967296.0f;
      nz = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * kPi * u2);
    }
    float v = sine * uv + noise_amp * nz;
    acc += wlin[h] * v;
  }
  out[s] = tanhf(acc);
}
// Generate the neural source [Ls] for mel frames M. inject_noise is [Ls*9] or
// null for the deterministic internal PRNG.
static float* hift_source(Impl& I, Arena& A, const float* f0, int M,
                          const float* inject_noise = nullptr,
                          uint32_t seed = 20261215u) {
  const int H = 9;
  int Ls = M * 480;
  float* rad = A.F((size_t)M * H);
  src_rad_kernel<<<(M * H + 255) / 256, 256>>>(f0, rad, M, H, 24000.f);
  float* phase = A.F((size_t)M * H);
  src_cumsum_kernel<<<(H + 31) / 32, 32>>>(rad, phase, M, H);
  float* phase_s = A.F((size_t)Ls * H);
  src_phase_up_kernel<<<(Ls * H + 255) / 256, 256>>>(phase, phase_s, M, Ls, H,
                                                     480.f);
  float* out = A.F((size_t)Ls);
  src_merge_kernel<<<(Ls + 255) / 256, 256>>>(
      phase_s, I.tensor("m_source.l_linear.weight"),
      I.tensor("m_source.l_linear.bias"), f0, inject_noise, out, M, Ls, H,
      seed);
  return out;
}


// One conformer attention + FFN layer over x [1,T,512] (time-major).
// K/V histories are planar [1,H,TCAP,D] in I; hist is the current length.
static float* conformer_layer(Impl& I, Arena& A, const float* x, int T, int l,
                             const std::string& pfx, float* kcache,
                             float* vcache, int& hist, bool first_stage) {
  const int H = kFlowHeads, D = kFlowHeadDim, C = kFlowHidden;
  // norm_mha
  float* xn = A.F((size_t)T * C);
  layernorm_kernel<<<T, 256>>>(x, I.tensor(pfx + "norm_mha.weight"),
                               I.tensor(pfx + "norm_mha.bias"), xn, T, C,
                               1e-12f);
  float *q = A.F((size_t)T * C), *k = A.F((size_t)T * C), *v = A.F((size_t)T * C);
  lin(I, xn, pfx + "self_attn.linear_q.weight", pfx + "self_attn.linear_q.bias", q, T, C, C);
  lin(I, xn, pfx + "self_attn.linear_k.weight", pfx + "self_attn.linear_k.bias", k, T, C, C);
  lin(I, xn, pfx + "self_attn.linear_v.weight", pfx + "self_attn.linear_v.bias", v, T, C, C);

  int S = hist + T;
  // append current K/V into persistent cache
  append_kv_kernel<<<(T * H * D + 255) / 256, 256>>>(k, kcache, 1, T, H, D, hist, 4096);
  append_kv_kernel<<<(T * H * D + 255) / 256, 256>>>(v, vcache, 1, T, H, D, hist, 4096);
  float *kcat = A.F((size_t)1 * H * S * D), *vcat = A.F((size_t)1 * H * S * D);
  concat_kv_kernel<<<(H * S * D + 255) / 256, 256>>>(kcache, k, kcat, 1, H, D, hist, T, 4096);
  concat_kv_kernel<<<(H * S * D + 255) / 256, 256>>>(vcache, v, vcat, 1, H, D, hist, T, 4096);

  // q with pos_bias_u
  float* qu = A.F((size_t)T * C);
  add_head_bias_kernel<<<(T * C + 255) / 256, 256>>>(
      q, I.tensor(pfx + "self_attn.pos_bias_u"), qu, T, H, D);
  float* ac = A.F((size_t)H * T * S);
  // ac is unscaled; the combined (ac + bd) is scaled once below.
  mha_scores_kernel<<<dim3(T, H, 1), 256>>>(qu, kcat, ac, 1, T, H, D, S,
                                            1.0f);
  // relative position term
  int Lp = 2 * S - 1;
  std::vector<float> pe_slice((size_t)Lp * C);
  int center = 4999;
  for (int j = 0; j < Lp; ++j) {
    int g = center - S + 1 + j;
    std::memcpy(pe_slice.data() + (size_t)j * C,
                I.pe_host.data() + (size_t)g * C, C * sizeof(float));
  }
  float* pe = A.F((size_t)Lp * C);
  cudaMemcpy(pe, pe_slice.data(), pe_slice.size() * 4, cudaMemcpyHostToDevice);
  float* p = A.F((size_t)Lp * C);
  lin(I, pe, pfx + "self_attn.linear_pos.weight", "", p, Lp, C, C);
  // q with pos_bias_v
  float* qv = A.F((size_t)T * C);
  add_head_bias_kernel<<<(T * C + 255) / 256, 256>>>(
      q, I.tensor(pfx + "self_attn.pos_bias_v"), qv, T, H, D);
  float* bd = A.F((size_t)H * T * Lp);
  rel_bd_kernel<<<dim3(T, H, (Lp + 255) / 256), 256>>>(qv, p, bd, T, H, D, Lp);
  // host rel_shift
  std::vector<float> bd_h((size_t)H * T * Lp);
  cudaMemcpy(bd_h.data(), bd, bd_h.size() * 4, cudaMemcpyDeviceToHost);
  rel_shift_host(bd_h, H, T, Lp);  // now H*T*S
  float* bd_s = A.F((size_t)H * T * S);
  cudaMemcpy(bd_s, bd_h.data(), bd_h.size() * 4, cudaMemcpyHostToDevice);
  // combine ac+bd and scale
  add_scale_kernel<<<(H * T * S + 255) / 256, 256>>>(ac, bd_s, H * T * S,
                                                     1.0f / sqrtf((float)D));
  mha_softmax_kernel<<<dim3(T, H, 1), 256>>>(ac, 1, H, T, S);
  float* attn = A.F((size_t)T * C);
  mha_out_kernel<<<dim3(T, H, 1), 64>>>(ac, vcat, attn, 1, T, H, D, S);
  float* ao = A.F((size_t)T * C);
  lin(I, attn, pfx + "self_attn.linear_out.weight",
      pfx + "self_attn.linear_out.bias", ao, T, C, C);
  // residual x + ao
  add_kernel<<<(T * C + 255) / 256, 256>>>(const_cast<float*>(x), ao, T * C);

  // FFN
  float* fn = A.F((size_t)T * C);
  layernorm_kernel<<<T, 256>>>(x, I.tensor(pfx + "norm_ff.weight"),
                               I.tensor(pfx + "norm_ff.bias"), fn, T, C, 1e-12f);
  float* h1 = A.F((size_t)T * kFlowInter);
  lin(I, fn, pfx + "feed_forward.w_1.weight", pfx + "feed_forward.w_1.bias", h1,
      T, C, kFlowInter);
  silu_kernel<<<(T * kFlowInter + 255) / 256, 256>>>(h1, T * kFlowInter);
  float* h2 = A.F((size_t)T * C);
  lin(I, h1, pfx + "feed_forward.w_2.weight", pfx + "feed_forward.w_2.bias", h2,
      T, kFlowInter, C);
  add_kernel<<<(T * C + 255) / 256, 256>>>(const_cast<float*>(x), h2, T * C);
  hist = S;
  if (pfx == "encoder.encoders.0.") {
    char path[128];
    std::snprintf(path, sizeof(path), "/tmp/w129-4/build/enc_layer0_%d.f32", T);
    dump_dev_f32(path, x, (size_t)T * C);
  }
  (void)l; (void)first_stage;
  return const_cast<float*>(x);
}

// Run the UpsampleConformerEncoderV2 chunk. xs [1,Ttok,512] time-major.
// Returns h [1,Tout,512] in arena.
static float* run_conformer(Impl& I, Arena& A, const float* xs, int Ttok,
                            bool last_chunk) {
  const int C = kFlowHidden;
  // embed: linear + LN(1e-5) + x*sqrt(C)
  float* e = A.F((size_t)Ttok * C);
  lin(I, xs, "encoder.embed.out.0.weight", "encoder.embed.out.0.bias", e, Ttok,
      C, C);
  float* en = A.F((size_t)Ttok * C);
  layernorm_kernel<<<Ttok, 256>>>(e, I.tensor("encoder.embed.out.1.weight"),
                                  I.tensor("encoder.embed.out.1.bias"), en,
                                  Ttok, C, 1e-5f);
  float xscale = sqrtf((float)C);
  scale_kernel<<<(Ttok * C + 255) / 256, 256>>>(en, Ttok * C, xscale);
  if (Ttok == 27) dump_dev_f32("/tmp/w129-4/build/enc_embed.f32", en, (size_t)Ttok * C);
  if (Ttok == 28) dump_dev_f32("/tmp/w129-4/build/c0_embed.f32", en, (size_t)Ttok * C);

  // optional last-chunk right pad of 3 zero frames
  int Tp = Ttok + (last_chunk ? kPreLookahead : 0);
  float* xp = en;
  if (last_chunk) {
    xp = A.F((size_t)Tp * C);
    cudaMemset(xp, 0, (size_t)Tp * C * 4);
    cudaMemcpyAsync(xp, en, (size_t)Ttok * C * 4, cudaMemcpyDeviceToDevice, 0);
  }

  // pre-lookahead conv1: k4 unpadded -> Tp-3
  int T1 = Tp - 3;
  float *xc = A.F((size_t)1 * C * Tp), *y1 = A.F((size_t)1 * C * T1);
  transpose_btc_kernel<<<(Tp * C + 255) / 256, 256>>>(xp, xc, 1, Tp, C);
  conv1d_gemm(I, A, xc, nullptr,
              I.tensor("encoder.pre_lookahead_layer.conv1.weight"),
              I.tensor("encoder.pre_lookahead_layer.conv1.bias"), y1, 1, C, C,
              Tp, 4, 1, 1, 0, T1, 0);
  float* y1tm = A.F((size_t)T1 * C);
  transpose_ctb_kernel<<<(T1 * C + 255) / 256, 256>>>(y1, y1tm, 1, C, T1);
  (void)y1tm;
  // LeakyReLU must apply to the channel-major conv1 output that conv2/cache use.
  leaky_relu_kernel<<<(T1 * C + 255) / 256, 256>>>(y1, T1 * C, 0.01f);
  // conv2 stateful k3 with 2-frame cache
  float* c1out = A.F((size_t)1 * C * 2);
  conv_cache_update_kernel<<<dim3(C, 1), 256>>>(y1, I.conf_cnn1, c1out, 1, C,
                                                T1, 2);
  float* y2 = A.F((size_t)1 * C * T1);
  conv1d_gemm(I, A, y1, I.conf_cnn1,
              I.tensor("encoder.pre_lookahead_layer.conv2.weight"),
              I.tensor("encoder.pre_lookahead_layer.conv2.bias"), y2, 1, C, C,
              T1, 3, 1, 1, 0, T1, 1);
  // update cache to c1out
  cudaMemcpyAsync(I.conf_cnn1, c1out, (size_t)C * 2 * 4, cudaMemcpyDeviceToDevice, 0);
  float* y2tm = A.F((size_t)T1 * C);
  transpose_ctb_kernel<<<(T1 * C + 255) / 256, 256>>>(y2, y2tm, 1, C, T1);
  // residual + inputs[:, :-3] of the padded token stream
  float* res = A.F((size_t)T1 * C);
  cudaMemcpyAsync(res, xp, (size_t)T1 * C * 4, cudaMemcpyDeviceToDevice, 0);
  add_kernel<<<(T1 * C + 255) / 256, 256>>>(res, y2tm, T1 * C);
  if (Ttok == 27) dump_dev_f32("/tmp/w129-4/build/enc_prelook.f32", res, (size_t)T1 * C);
  if (Ttok == 28) dump_dev_f32("/tmp/w129-4/build/c0_prelook.f32", res, (size_t)T1 * C);
  float* h = res;

  // first 6 conformer layers
  for (int l = 0; l < 6; ++l) {
    std::string pfx = "encoder.encoders." + std::to_string(l) + ".";
    h = conformer_layer(I, A, h, T1, l, pfx, I.conf_k1[l], I.conf_v1[l],
                        I.conf_len1[l], true);
    if (Ttok == 27) { char p[128]; snprintf(p,sizeof p,"/tmp/w129-4/build/enc_fl%d.f32",l); dump_dev_f32(p,h,(size_t)T1*C); }
  }

  // upsample x2 via nearest + up conv k5 with 4-frame cache
  int T2 = 2 * T1;
  float* hct = A.F((size_t)1 * C * T1);
  transpose_btc_kernel<<<(T1 * C + 255) / 256, 256>>>(h, hct, 1, T1, C);
  float* up = A.F((size_t)1 * C * T2);
  nearest_x2_kernel<<<(C * T2 + 255) / 256, 256>>>(hct, up, 1, C, T1);
  float* upout = A.F((size_t)1 * C * T2);
  float* c2out = A.F((size_t)1 * C * 4);
  conv_cache_update_kernel<<<dim3(C, 1), 256>>>(up, I.conf_cnn2, c2out, 1, C,
                                                T2, 4);
  conv1d_gemm(I, A, up, I.conf_cnn2, I.tensor("encoder.up_layer.conv.weight"),
              I.tensor("encoder.up_layer.conv.bias"), upout, 1, C, C, T2, 5, 1,
              1, 0, T2, 1);
  cudaMemcpyAsync(I.conf_cnn2, c2out, (size_t)C * 4 * 4, cudaMemcpyDeviceToDevice, 0);
  float* uptm = A.F((size_t)T2 * C);
  transpose_ctb_kernel<<<(T2 * C + 255) / 256, 256>>>(upout, uptm, 1, C, T2);

  // up_embed linear + LN + scale
  float* ue = A.F((size_t)T2 * C);
  lin(I, uptm, "encoder.up_embed.out.0.weight", "encoder.up_embed.out.0.bias",
      ue, T2, C, C);
  float* uen = A.F((size_t)T2 * C);
  layernorm_kernel<<<T2, 256>>>(ue, I.tensor("encoder.up_embed.out.1.weight"),
                                I.tensor("encoder.up_embed.out.1.bias"), uen, T2,
                                C, 1e-5f);
  scale_kernel<<<(T2 * C + 255) / 256, 256>>>(uen, T2 * C, xscale);
  if (Ttok == 27) dump_dev_f32("/tmp/w129-4/build/enc_upembed.f32", uen, (size_t)T2 * C);
  h = uen;
  for (int l = 0; l < 4; ++l) {
    std::string pfx = "encoder.up_encoders." + std::to_string(l) + ".";
    h = conformer_layer(I, A, h, T2, l, pfx, I.conf_k2[l], I.conf_v2[l],
                        I.conf_len2[l], false);
    if (Ttok == 27) { char p[128]; snprintf(p,sizeof p,"/tmp/w129-4/build/enc_ul%d.f32",l); dump_dev_f32(p,h,(size_t)T2*C); }
  }
  // after_norm
  float* out = A.F((size_t)T2 * C);
  layernorm_kernel<<<T2, 256>>>(h, I.tensor("encoder.after_norm.weight"),
                                I.tensor("encoder.after_norm.bias"), out, T2, C,
                                1e-5f);
  if (Ttok == 27) dump_dev_f32("/tmp/w129-4/build/ccnn1_cpp.f32", I.conf_cnn1, (size_t)1 * C * 2);
  return out;
}

// ---- DiT modulation / pack helpers ----
__global__ void ada_mod_kernel(const float* x, const float* mod, int role_s,
                               int role_g, float* out, int B, int T, int C,
                               int mod_groups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * T * C) return;
  int c = idx % C, b = idx / (T * C);
  int stride = mod_groups * C;
  float sh = mod[b * stride + role_s * C + c];
  float sc = mod[b * stride + role_g * C + c];
  out[idx] = x[idx] * (1.0f + sc) + sh;
}
__global__ void gate_add_kernel(float* resid, const float* branch,
                                const float* mod, int gate_idx, int B, int T,
                                int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * T * C) return;
  int c = idx % C, b = idx / (T * C);
  float g = mod[b * 9 * C + gate_idx * C + c];
  resid[idx] += g * branch[idx];
}
__global__ void pack_channels_kernel(const float* x, const float* mu,
                                     const float* spk, const float* cond,
                                     float* out, int B, int T, int Cx, int C) {
  // each input is [B,Ci,T] channel-major; out [B,T,C] time-major concat.
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = B * T * C;
  if (idx >= total) return;
  int c = idx % C, t = (idx / C) % T, b = idx / (C * T);
  int off = 0;
  const float* src = nullptr;
  int ci = 0;
  if (c < Cx) { src = x; ci = c; off = 0; }
  else if (c < 2 * Cx) { src = mu; ci = c - Cx; off = Cx; }
  else if (c < 3 * Cx) { src = spk; ci = c - 2 * Cx; off = 2 * Cx; }
  else { src = cond; ci = c - 3 * Cx; off = 3 * Cx; }
  (void)off;
  float v;
  if (c >= 2 * Cx && c < 3 * Cx) v = src[(size_t)b * Cx + ci];  // spk [B,Cx]
  else v = src[((size_t)b * Cx + ci) * T + t];
  out[idx] = v;
}
__global__ void gather_noise_kernel(const float* noise, float* z, int C,
                                    int T, int offset, int stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * T) return;
  int c = idx / T, t = idx % T;
  z[idx] = noise[(size_t)c * stride + offset + t];
}

// One DiT block forward for batch B=2, time T (time-major h [B,T,512]).
// Updates the per-step/per-layer KV and conv caches.
static void dit_block(Impl& I, Arena& A, float* h, int B, int T, int l, int s,
                       int hist, const float* mod) {
  const int C = kFlowHidden, H = kFlowHeads, D = kFlowHeadDim, MI = 2048;
  auto& dc = I.dit[s][l];
  // attention branch: norm1 + modulate(shift0,scale1)
  float* n1 = A.F((size_t)B * T * C);
  layernorm_kernel<<<B * T, 256>>>(h, nullptr, nullptr, n1, B * T, C, 1e-6f);
  float* m1 = A.F((size_t)B * T * C);
  ada_mod_kernel<<<(B * T * C + 255) / 256, 256>>>(n1, mod, 0, 1, m1, B, T, C, 9);
  float *q = A.F((size_t)B * T * C), *k = A.F((size_t)B * T * C),
        *v = A.F((size_t)B * T * C);
  std::string bp = "decoder.estimator.blocks." + std::to_string(l) + ".";
  lin(I, m1, bp + "attn.to_q.weight", bp + "attn.to_q.bias", q, B * T, C, C);
  lin(I, m1, bp + "attn.to_k.weight", bp + "attn.to_k.bias", k, B * T, C, C);
  lin(I, m1, bp + "attn.to_v.weight", bp + "attn.to_v.bias", v, B * T, C, C);
  // q/k head norm (per head, D=64)
  float* qn = A.F((size_t)B * T * C), *kn = A.F((size_t)B * T * C);
  if (s == 0 && hist == 0 && l == 0) {
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qpre.f32", q, (size_t)B * T * C);
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qg.f32", I.tensor(bp + "attn.q_norm.weight"), 64);
  }
  layernorm_kernel<<<B * T * H, 256>>>(q, I.tensor(bp + "attn.q_norm.weight"),
                                       I.tensor(bp + "attn.q_norm.bias"), qn,
                                       B * T * H, D, 1e-5f);
  layernorm_kernel<<<B * T * H, 256>>>(k, I.tensor(bp + "attn.k_norm.weight"),
                                       I.tensor(bp + "attn.k_norm.bias"), kn,
                                       B * T * H, D, 1e-5f);
  if (s == 0 && hist == 0 && l == 0) {
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qn_imm.f32", qn, (size_t)B * T * C);
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qb.f32", I.tensor(bp + "attn.q_norm.bias"), 64);
  }
  if (s == 0 && hist == 0 && l == 0)
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qn.f32", qn, (size_t)B * T * C);
  int S = hist + T;
  append_kv_kernel<<<(B * T * H * D + 255) / 256, 256>>>(kn, dc.k, B, T, H, D, hist, 4096);
  append_kv_kernel<<<(B * T * H * D + 255) / 256, 256>>>(v, dc.v, B, T, H, D, hist, 4096);
  float *kc = A.F((size_t)B * H * S * D), *vc = A.F((size_t)B * H * S * D);
  concat_kv_kernel<<<(B * H * S * D + 255) / 256, 256>>>(dc.k, kn, kc, B, H, D, hist, T, 4096);
  concat_kv_kernel<<<(B * H * S * D + 255) / 256, 256>>>(dc.v, v, vc, B, H, D, hist, T, 4096);
  float* sc = A.F((size_t)B * H * T * S);
  mha_scores_kernel<<<dim3(T, H, B), 256>>>(qn, kc, sc, B, T, H, D, S,
                                            1.0f / sqrtf((float)D));
  mha_softmax_kernel<<<dim3(T, H, B), 256>>>(sc, B, H, T, S);
  float* ao = A.F((size_t)B * T * C);
  mha_out_kernel<<<dim3(T, H, B), 64>>>(sc, vc, ao, B, T, H, D, S);
  float* aproj = A.F((size_t)B * T * C);
  lin(I, ao, bp + "attn.proj.weight", bp + "attn.proj.bias", aproj, B * T, C, C);
  gate_add_kernel<<<(B * T * C + 255) / 256, 256>>>(h, aproj, mod, 2, B, T, C);
  if (s == 0 && hist == 0 && l == 0) {
    dump_dev_f32("/tmp/w129-4/build/dt_b0_qn.f32", qn, (size_t)B * T * C);
    dump_dev_f32("/tmp/w129-4/build/dt_b0_kn.f32", kn, (size_t)B * T * C);
    dump_dev_f32("/tmp/w129-4/build/dt_b0_aproj.f32", aproj, (size_t)B * T * C);
    dump_dev_f32("/tmp/w129-4/build/dt_b0_afteratt.f32", h, (size_t)B * T * C);
  }

  // conv branch: norm3 + modulate(shift6,scale7)
  float* n3 = A.F((size_t)B * T * C);
  layernorm_kernel<<<B * T, 256>>>(h, nullptr, nullptr, n3, B * T, C, 1e-6f);
  float* m3 = A.F((size_t)B * T * C);
  ada_mod_kernel<<<(B * T * C + 255) / 256, 256>>>(n3, mod, 6, 7, m3, B, T, C, 9);
  float *ct = A.F((size_t)B * C * T), *c1o = A.F((size_t)B * C * T);
  transpose_btc_kernel<<<(B * T * C + 255) / 256, 256>>>(m3, ct, B, T, C);
  conv1d_gemm(I, A, ct, dc.c1, I.tensor(bp + "conv.block.1.weight"),
              I.tensor(bp + "conv.block.1.bias"), c1o, B, C, C, T, 3, 1, 1, 0,
              T, 1);
  float* nc1 = A.F((size_t)B * C * 2);
  conv_cache_update_kernel<<<dim3(C, B), 256>>>(ct, dc.c1, nc1, B, C, T, 2);
  cudaMemcpyAsync(dc.c1, nc1, (size_t)B * C * 2 * 4, cudaMemcpyDeviceToDevice, 0);
  float* t1 = A.F((size_t)B * T * C);
  transpose_ctb_kernel<<<(B * T * C + 255) / 256, 256>>>(c1o, t1, B, C, T);
  // LayerNorm(eps 1e-5) + Mish
  float* ln3 = A.F((size_t)B * T * C);
  layernorm_kernel<<<B * T, 256>>>(t1, I.tensor(bp + "conv.block.3.weight"),
                                  I.tensor(bp + "conv.block.3.bias"), ln3, B * T,
                                  C, 1e-5f);
  mish_kernel<<<(B * T * C + 255) / 256, 256>>>(ln3, B * T * C);
  float* ct2 = A.F((size_t)B * C * T), *c2o = A.F((size_t)B * C * T);
  transpose_btc_kernel<<<(B * T * C + 255) / 256, 256>>>(ln3, ct2, B, T, C);
  conv1d_gemm(I, A, ct2, dc.c2, I.tensor(bp + "conv.block.6.weight"),
              I.tensor(bp + "conv.block.6.bias"), c2o, B, C, C, T, 3, 1, 1, 0,
              T, 1);
  float* nc2 = A.F((size_t)B * C * 2);
  conv_cache_update_kernel<<<dim3(C, B), 256>>>(ct2, dc.c2, nc2, B, C, T, 2);
  cudaMemcpyAsync(dc.c2, nc2, (size_t)B * C * 2 * 4, cudaMemcpyDeviceToDevice, 0);
  float* cout = A.F((size_t)B * T * C);
  transpose_ctb_kernel<<<(B * T * C + 255) / 256, 256>>>(c2o, cout, B, C, T);
  if (s == 0 && hist == 0 && l == 0)
    dump_dev_f32("/tmp/w129-4/build/dt_b0_conv.f32", cout, (size_t)B * T * C);
  gate_add_kernel<<<(B * T * C + 255) / 256, 256>>>(h, cout, mod, 8, B, T, C);
  if (s == 0 && hist == 0 && l == 0)
    dump_dev_f32("/tmp/w129-4/build/dt_b0_afterconv.f32", h, (size_t)B * T * C);

  // MLP: norm2 + modulate(shift3,scale4)
  float* n2 = A.F((size_t)B * T * C);
  layernorm_kernel<<<B * T, 256>>>(h, nullptr, nullptr, n2, B * T, C, 1e-6f);
  float* m2 = A.F((size_t)B * T * C);
  ada_mod_kernel<<<(B * T * C + 255) / 256, 256>>>(n2, mod, 3, 4, m2, B, T, C, 9);
  float* fc1 = A.F((size_t)B * T * MI);
  lin(I, m2, bp + "mlp.fc1.weight", bp + "mlp.fc1.bias", fc1, B * T, C, MI);
  gelu_tanh_kernel<<<(B * T * MI + 255) / 256, 256>>>(fc1, B * T * MI);
  float* fc2 = A.F((size_t)B * T * C);
  lin(I, fc1, bp + "mlp.fc2.weight", bp + "mlp.fc2.bias", fc2, B * T, MI, C);
  if (s == 0 && hist == 0 && l == 0)
    dump_dev_f32("/tmp/w129-4/build/dt_b0_mlp.f32", fc2, (size_t)B * T * C);
  gate_add_kernel<<<(B * T * C + 255) / 256, 256>>>(h, fc2, mod, 5, B, T, C);
}

__global__ void cfg_combine_kernel(const float* c, const float* u, float* y,
                                   int n, float cfg) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (1.0f + cfg) * c[i] - cfg * u[i];
}
__global__ void axpy_kernel(float* x, const float* d, int n, float dt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += dt * d[i];
}

// Full 10-step Euler CFG for one chunk. x/mu/cond channel-major [1/2,80,T].
// Returns combined x [1,80,T] (channel-major) in arena and advances dit.
static float* run_cfm_chunk(Impl& I, Arena& A, const float* mu1,
                           const float* spk80, const float* cond1, int T,
                           int noise_offset) {
  const int B = 2, C = kFlowHidden, O = kFlowMelBins;
  // cosine schedule
  std::vector<float> ts(kFlowSteps + 1);
  for (int k = 0; k <= kFlowSteps; ++k) {
    float u = (float)k / kFlowSteps;
    ts[k] = 1.0f - cosf(u * 0.5f * (float)M_PI);
  }
  // initial noise z [1,80,T]
  float* z = A.F((size_t)O * T);
  gather_noise_kernel<<<(O * T + 255) / 256, 256>>>(I.noise, z, O, T,
                                                    noise_offset, 30000);
  float* x = A.F((size_t)O * T);
  cudaMemcpyAsync(x, z, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
  // CFG batch: index 0 = conditional, index 1 = unconditional (zero cond).
  float* mu2 = A.F((size_t)B * O * T);
  float* cond2 = A.F((size_t)B * O * T);
  float* spk2 = A.F((size_t)B * O);
  cudaMemcpyAsync(mu2, mu1, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
  cudaMemcpyAsync(cond2, cond1, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
  cudaMemcpyAsync(spk2, spk80, (size_t)O * 4, cudaMemcpyDeviceToDevice, 0);
  cudaMemset(mu2 + O * T, 0, (size_t)O * T * 4);
  cudaMemset(cond2 + O * T, 0, (size_t)O * T * 4);
  cudaMemset(spk2 + O, 0, (size_t)O * 4);
  int hist = I.dit_t;
  for (int s = 0; s < kFlowSteps; ++s) {
    float tval = ts[s];
    float dt = ts[s + 1] - ts[s];
    // timestep embedding [2,512]
    float* freq = A.F((size_t)B * 256);
    timestep_freq_kernel<<<B, 128>>>(tval, freq, B);
    float* te1 = A.F((size_t)B * C);
    lin(I, freq, "decoder.estimator.t_embedder.mlp.0.weight",
        "decoder.estimator.t_embedder.mlp.0.bias", te1, B, 256, C);
    silu_kernel<<<(B * C + 255) / 256, 256>>>(te1, B * C);
    float* temb = A.F((size_t)B * C);
    lin(I, te1, "decoder.estimator.t_embedder.mlp.2.weight",
        "decoder.estimator.t_embedder.mlp.2.bias", temb, B, C, C);
    // x batch2 = repeat x
    float* x2 = A.F((size_t)B * O * T);
    cudaMemcpyAsync(x2, x, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(x2 + O * T, x, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
    // pack [x,mu,spk,cond] -> [B,T,320]
    float* packed = A.F((size_t)B * T * 320);
    pack_channels_kernel<<<(B * T * 320 + 255) / 256, 256>>>(
        x2, mu2, spk2, cond2, packed, B, T, O, 320);
    float* h = A.F((size_t)B * T * C);
    lin(I, packed, "decoder.estimator.in_proj.weight",
        "decoder.estimator.in_proj.bias", h, B * T, 320, C);
    if (s == 0 && hist == 0) {
      dump_dev_f32("/tmp/w129-4/build/dt_spk80.f32", spk80, (size_t)O);
      dump_dev_f32("/tmp/w129-4/build/dt_packed.f32", packed, (size_t)B * T * 320);
      dump_dev_f32("/tmp/w129-4/build/dt_inproj.f32", h, (size_t)B * T * C);
      dump_dev_f32("/tmp/w129-4/build/dt_temb.f32", temb, (size_t)B * C);
    }
    for (int l = 0; l < kFlowDiTLayers; ++l) {
      std::string bp = "decoder.estimator.blocks." + std::to_string(l) + ".";
      // adaLN modulation from temb
      float* tm = A.F((size_t)B * C);
      // SiLU(temb)
      float* tsm = A.F((size_t)B * C);
      cudaMemcpyAsync(tsm, temb, (size_t)B * C * 4, cudaMemcpyDeviceToDevice, 0);
      silu_kernel<<<(B * C + 255) / 256, 256>>>(tsm, B * C);
      float* mod = A.F((size_t)B * 9 * C);
      lin(I, tsm, bp + "adaLN_modulation.1.weight",
          bp + "adaLN_modulation.1.bias", mod, B, C, 9 * C);
      if (s == 0 && hist == 0 && l == 0)
        dump_dev_f32("/tmp/w129-4/build/dt_mod0.f32", mod, (size_t)B * 9 * C);
      dit_block(I, A, h, B, T, l, s, hist, mod);
      if (s == 0 && hist == 0)
        dump_dev_f32(("/tmp/w129-4/build/dt_blk" + std::to_string(l) + ".f32").c_str(),
                     h, (size_t)B * T * C);
      (void)tm;
    }
    // final layer adaLN
    float* fsm = A.F((size_t)B * C);
    cudaMemcpyAsync(fsm, temb, (size_t)B * C * 4, cudaMemcpyDeviceToDevice, 0);
    silu_kernel<<<(B * C + 255) / 256, 256>>>(fsm, B * C);
    float* fmod = A.F((size_t)B * 2 * C);
    lin(I, fsm, "decoder.estimator.final_layer.adaLN_modulation.1.weight",
        "decoder.estimator.final_layer.adaLN_modulation.1.bias", fmod, B, C,
        2 * C);
    float* fn = A.F((size_t)B * T * C);
    layernorm_kernel<<<B * T, 256>>>(h, nullptr, nullptr, fn, B * T, C, 1e-6f);
    float* fm = A.F((size_t)B * T * C);
    ada_mod_kernel<<<(B * T * C + 255) / 256, 256>>>(fn, fmod, 0, 1, fm, B, T, C, 2);
    float* out2 = A.F((size_t)B * T * O);
    lin(I, fm, "decoder.estimator.final_layer.linear.weight",
        "decoder.estimator.final_layer.linear.bias", out2, B * T, C, O);
    // Python transposes [B,T,O] -> [B,O,T] before returning; x/Euler are
    // channel-major, so transpose before the CFG split and axpy.
    float* outc = A.F((size_t)B * O * T);
    transpose_btc_kernel<<<(B * T * O + 255) / 256, 256>>>(out2, outc, B, T, O);
    if (s == 0 && hist == 0)
      dump_dev_f32("/tmp/w129-4/build/dt_finalout.f32", outc, (size_t)B * O * T);
    // split cond/uncond and CFG combine -> dphi [1,O,T]
    float* dc = A.F((size_t)O * T), *du = A.F((size_t)O * T);
    cudaMemcpyAsync(dc, outc, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(du, outc + O * T, (size_t)O * T * 4, cudaMemcpyDeviceToDevice, 0);
    float* dphi = A.F((size_t)O * T);
    cfg_combine_kernel<<<(O * T + 255) / 256, 256>>>(dc, du, dphi, O * T,
                                                     kFlowCfgRate);
    if (s == 0 && hist == 0)
      dump_dev_f32("/tmp/w129-4/build/dphi0_cpp.f32", dphi, (size_t)O * T);
    // x = x + dt*dphi
    axpy_kernel<<<(O * T + 255) / 256, 256>>>(x, dphi, O * T, dt);
  }
  I.dit_t = hist + T;
  for (int s = 0; s < kFlowSteps; ++s)
    for (int l = 0; l < kFlowDiTLayers; ++l) I.dit[s][l].t = hist + T;
  return x;
}

MinicpmoToken2Wav::MinicpmoToken2Wav() : impl_(new Impl) {}
MinicpmoToken2Wav::~MinicpmoToken2Wav() = default;

bool MinicpmoToken2Wav::load(const std::string& dir, int gpu,
                             std::string* error) {
  try { impl_->load(dir, gpu); return true; }
  catch (const std::exception& e) {
    if (error) *error = e.what();
    std::fprintf(stderr, "[token2wav] load failed: %s\n", e.what());
    return false;
  }
}
bool MinicpmoToken2Wav::loaded() const { return impl_->st != nullptr; }

void MinicpmoToken2Wav::reset_stream() { impl_->reset_stream(); }

void MinicpmoToken2Wav::set_noise_table(const std::vector<float>& n) {
  Impl& I = *impl_;
  if (n.size() != (size_t)80 * 30000)
    throw std::runtime_error("noise table must be 80*30000");
  cudaMemcpy(I.noise, n.data(), n.size() * 4, cudaMemcpyHostToDevice);
}

void MinicpmoToken2Wav::setup(const std::vector<int>& prompt_tokens,
                              const std::vector<float>& prompt_mel,
                              const std::vector<float>& spk192) {
  Impl& I = *impl_;
  reset_stream();
  Arena A;
  int Tp = (int)prompt_tokens.size();
  // speaker affine: normalize then Linear(192->80)
  float* spk = A.F(192);
  cudaMemcpy(spk, spk192.data(), 192 * 4, cudaMemcpyHostToDevice);
  float* spkn = A.F(192);
  // L2 normalize
  {
    std::vector<float> h(192);
    cudaMemcpy(h.data(), spk, 192 * 4, cudaMemcpyDeviceToHost);
    double n = 0; for (float v : h) n += (double)v * v;
    float inv = 1.0f / sqrtf((float)n + 1e-12f);
    for (float& v : h) v *= inv;
    cudaMemcpy(spkn, h.data(), 192 * 4, cudaMemcpyHostToDevice);
  }
  float* spk80 = A.F(kFlowMelBins);
  lin(I, spkn, "spk_embed_affine_layer.weight", "spk_embed_affine_layer.bias",
      spk80, 1, 192, kFlowMelBins);
  if (!I.spk80_dev) {
    T2W_CUDA_CHECK(cudaMalloc(&I.spk80_dev, kFlowMelBins * 4));
    I.owned.push_back(I.spk80_dev);
  }
  cudaMemcpyAsync(I.spk80_dev, spk80, kFlowMelBins * 4, cudaMemcpyDeviceToDevice, 0);
  // setup token = cat(prompt_tokens, prompt[:,:3])
  std::vector<int> stok = prompt_tokens;
  for (int i = 0; i < 3 && i < Tp; ++i) stok.push_back(prompt_tokens[i]);
  int Ttok = (int)stok.size();
  int* did = A.I(Ttok);
  cudaMemcpy(did, stok.data(), Ttok * 4, cudaMemcpyHostToDevice);
  float* tokemb = A.F((size_t)Ttok * kFlowHidden);
  gather_embed_kernel<<<(Ttok * kFlowHidden + 255) / 256, 256>>>(
      I.tensor("input_embedding.weight"), did, tokemb, Ttok, kFlowHidden, 6561);
  float* h = run_conformer(I, A, tokemb, Ttok, false);
  int Tout = Tp * kFlowUpRate;  // == (Ttok-3)*2
  float* mu = A.F((size_t)Tout * kFlowMelBins);
  lin(I, h, "encoder_proj.weight", "encoder_proj.bias", mu, Tout, kFlowHidden,
      kFlowMelBins);
  dump_dev_f32("/tmp/w129-4/build/mu_setup.f32", mu, (size_t)Tout * kFlowMelBins);
  // cond = prompt mel channel-major [1,80,Tout] from time-major host
  float* cond = A.F((size_t)kFlowMelBins * Tout);
  std::vector<float> cm((size_t)kFlowMelBins * Tout);
  for (int t = 0; t < Tout; ++t)
    for (int c = 0; c < kFlowMelBins; ++c)
      cm[(size_t)c * Tout + t] = prompt_mel[(size_t)t * kFlowMelBins + c];
  cudaMemcpy(cond, cm.data(), cm.size() * 4, cudaMemcpyHostToDevice);
  // mu is time-major [Tout,80]; run_cfm wants channel-major [1,80,T]
  float* muc = A.F((size_t)kFlowMelBins * Tout);
  transpose_btc_kernel<<<(Tout * kFlowMelBins + 255) / 256, 256>>>(
      mu, muc, 1, Tout, kFlowMelBins);
  float* xsetup = run_cfm_chunk(I, A, muc, spk80, cond, Tout, 0);
  dump_dev_f32("/tmp/w129-4/build/x_setup_cpp.f32", xsetup, (size_t)kFlowMelBins * Tout);
  I.prompt_mel_T = Tout;
  I.flow_inited = true;
}

Token2WavChunk MinicpmoToken2Wav::process_window(const std::vector<int>& window,
                                                 bool last) {
  Impl& I = *impl_;
  Token2WavChunk out;
  Arena A;
  int Ttok = (int)window.size();
  int* did = A.I(Ttok);
  cudaMemcpy(did, window.data(), Ttok * 4, cudaMemcpyHostToDevice);
  float* tokemb = A.F((size_t)Ttok * kFlowHidden);
  gather_embed_kernel<<<(Ttok * kFlowHidden + 255) / 256, 256>>>(
      I.tensor("input_embedding.weight"), did, tokemb, Ttok, kFlowHidden, 6561);
  float* h = run_conformer(I, A, tokemb, Ttok, last);
  int T1 = last ? Ttok : Ttok - kPreLookahead;
  int Tout = T1 * kFlowUpRate;
  float* mu = A.F((size_t)Tout * kFlowMelBins);
  lin(I, h, "encoder_proj.weight", "encoder_proj.bias", mu, Tout, kFlowHidden,
      kFlowMelBins);
  if (Ttok == 28)
    dump_dev_f32("/tmp/w129-4/build/mu_chunk0.f32", mu,
                 (size_t)Tout * kFlowMelBins);
  float* muc = A.F((size_t)kFlowMelBins * Tout);
  transpose_btc_kernel<<<(Tout * kFlowMelBins + 255) / 256, 256>>>(
      mu, muc, 1, Tout, kFlowMelBins);
  // spk (recompute normalize+affine each call like the reference)
  // spk is stored? We recompute from a cached normalized device vector.
  float* spk80 = A.F(kFlowMelBins);
  cudaMemcpyAsync(spk80, I.spk80_dev, kFlowMelBins * 4, cudaMemcpyDeviceToDevice, 0);
  float* cond = A.F((size_t)kFlowMelBins * Tout);
  cudaMemset(cond, 0, (size_t)kFlowMelBins * Tout * 4);
  int offset = I.dit_t;
  float* x = run_cfm_chunk(I, A, muc, spk80, cond, Tout, offset);
  // x channel-major [80,Tout] -> host time-major [Tout,80]
  std::vector<float> cm((size_t)kFlowMelBins * Tout);
  cudaMemcpy(cm.data(), x, cm.size() * 4, cudaMemcpyDeviceToHost);
  out.mel_frames = Tout;
  out.mel.resize((size_t)Tout * kFlowMelBins);
  for (int t = 0; t < Tout; ++t)
    for (int c = 0; c < kFlowMelBins; ++c)
      out.mel[(size_t)t * kFlowMelBins + c] = cm[(size_t)c * Tout + t];
  out.last = last;

  // ---- HiFT: mel cache (8) + F0 + NSF source + decoder + crossfade ----
  const int MC = kFlowMelBins, KC = kHiftMelCache, OV = kHiftSourceCache;
  int n = I.hift_mel_n;  // 0 on the first chunk, else KC
  int M = n + Tout;
  float* mel_in = A.F((size_t)MC * M);
  if (n > 0)
    mel_concat_kernel<<<(MC * M + 255) / 256, 256>>>(I.hift_mel_cache, x,
                                                      mel_in, MC, n, Tout);
  else
    cudaMemcpyAsync(mel_in, x, (size_t)MC * Tout * 4, cudaMemcpyDeviceToDevice, 0);
  float* f0 = hift_f0(I, A, mel_in, M);
  uint32_t seed = 20261215u + (uint32_t)I.hift_chunk_seq * 2654435761u;
  ++I.hift_chunk_seq;
  float* src = hift_source(I, A, f0, M, nullptr, seed);
  int Ls = M * 480;
  if (I.hift_src_n > 0)
    cudaMemcpyAsync(src, I.hift_src_cache, (size_t)OV * 4, cudaMemcpyDeviceToDevice, 0);
  float* speech = hift_decode(I, A, mel_in, src, M, Ls);
  if (I.hift_sp_n > 0)
    hift_crossfade_kernel<<<(OV + 255) / 256, 256>>>(speech, I.hift_sp_cache,
                                                      I.dev_ham, OV);
  // Update persistent streaming caches from the post-overwrite/post-crossfade
  // tensors, exactly like the reference.
  mel_tail_kernel<<<(MC * KC + 255) / 256, 256>>>(mel_in, I.hift_mel_cache, MC,
                                                  M, KC);
  cudaMemcpy(I.hift_src_cache, src + (Ls - OV), (size_t)OV * 4,
             cudaMemcpyDeviceToDevice);
  cudaMemcpy(I.hift_sp_cache, speech + (Ls - OV), (size_t)OV * 4,
             cudaMemcpyDeviceToDevice);
  I.hift_mel_n = KC;
  I.hift_src_n = OV;
  I.hift_sp_n = OV;
  int outN = last ? Ls : Ls - OV;
  out.pcm.resize(outN);
  cudaMemcpy(out.pcm.data(), speech, (size_t)outN * 4, cudaMemcpyDeviceToHost);
  return out;
}

std::vector<float> MinicpmoToken2Wav::synthesize(
    const std::vector<int>& codes, const std::vector<int>& prompt_tokens,
    const std::vector<float>& prompt_mel, const std::vector<float>& spk192) {
  setup(prompt_tokens, prompt_mel, spk192);
  auto wins = plan_flow_windows(codes);
  std::vector<float> pcm;
  for (const auto& w : wins) {
    auto ch = process_window(w.tokens, w.last);
    pcm.insert(pcm.end(), ch.pcm.begin(), ch.pcm.end());
  }
  return pcm;
}

}  // namespace umminfer::minicpmo
