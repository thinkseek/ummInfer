// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 Qwen3-8B backbone, pure C++20/CUDA.
//
// BF16 weights with FP32 accumulation. Prefill uses cuBLAS BF16 GEMM; the
// single-token decode path uses a deterministic vectorized split-row GEMV and
// is captured into one CUDA graph. Attention is a causal online-softmax
// warp-per-query kernel (D=128, GQA 32/8), so prefill needs no quadratic
// score workspace.
#include "minicpmo_llm.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/safetensors_mmap.hpp"

namespace umminfer::minicpmo {

namespace {

using bf16 = __nv_bfloat16;

#define MO_CUDA_CHECK(expr)                                                     \
  do {                                                                          \
    cudaError_t _e = (expr);                                                     \
    if (_e != cudaSuccess)                                                       \
      throw std::runtime_error(std::string("CUDA error ") +                      \
                               cudaGetErrorString(_e) + " at " + __FILE__ + ":" + \
                               std::to_string(__LINE__));                        \
  } while (0)

#define MO_CUBLAS_CHECK(expr)                                                   \
  do {                                                                          \
    cublasStatus_t _s = (expr);                                                 \
    if (_s != CUBLAS_STATUS_SUCCESS)                                            \
      throw std::runtime_error("cuBLAS error " + std::to_string(_s) + " at " +  \
                               __FILE__ + ":" + std::to_string(__LINE__));      \
  } while (0)

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }

// ---- kernels --------------------------------------------------------------

// One block per row. Two rounding stages match transformers Qwen3RMSNorm:
// the normalized FP32 value is rounded to BF16 before the weight multiply.
__global__ void rmsnorm_kernel(bf16* __restrict__ out,
                               const bf16* __restrict__ in,
                               const bf16* __restrict__ weight, int D,
                               float eps) {
  const int row = blockIdx.x;
  const bf16* x = in + static_cast<size_t>(row) * D;
  bf16* y = out + static_cast<size_t>(row) * D;
  __shared__ float sh[256];
  const int tid = threadIdx.x;
  float acc = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    float v = b2f(x[d]);
    acc += v * v;
  }
  sh[tid] = acc;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sh[0] / static_cast<float>(D) + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    float xn = b2f(x[d]) * inv;
    bf16 xn_b = f2b(xn);  // HF casts normalized activations to input dtype
    y[d] = f2b(b2f(xn_b) * b2f(weight[d]));
  }
}

__global__ void embed_gather_kernel(bf16* __restrict__ out,
                                   const bf16* __restrict__ table,
                                   const int* __restrict__ ids, int H) {
  const int row = blockIdx.x;
  const int id = ids[row];
  const bf16* src = table + static_cast<size_t>(id) * H;
  bf16* dst = out + static_cast<size_t>(row) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = src[d];
}

// Neox RoPE for one row per block. Layout: [rows, D], heads are contiguous;
// position = *d_pos + (row / heads).
__global__ void rope_kernel(bf16* __restrict__ x, int rows, int heads, int D,
                            const int* __restrict__ d_pos,
                            const float* __restrict__ cos_t,
                            const float* __restrict__ sin_t) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int half = D / 2;
  const int d = threadIdx.x;
  if (d >= half) return;
  const int pos = *d_pos + row / heads;
  const float c = cos_t[static_cast<size_t>(pos) * half + d];
  const float s = sin_t[static_cast<size_t>(pos) * half + d];
  bf16* r = x + static_cast<size_t>(row) * D;
  float x0 = b2f(r[d]);
  float x1 = b2f(r[d + half]);
  r[d] = f2b(x0 * c - x1 * s);
  r[d + half] = f2b(x1 * c + x0 * s);
}

// Scatter packed [n, kv_heads, D] K/V into the per-head cache
// [kv_heads, max_seq, D] at positions *d_pos + m.
__global__ void write_kv_kernel(bf16* __restrict__ cache,
                                const bf16* __restrict__ src, int n,
                                int kv_heads, int D, int max_seq,
                                const int* __restrict__ d_pos) {
  const int idx = blockIdx.x;
  const int m = idx / kv_heads;
  const int h = idx % kv_heads;
  const int pos0 = *d_pos;
  const bf16* s = src + (static_cast<size_t>(m) * kv_heads + h) * D;
  bf16* dst = cache + (static_cast<size_t>(h) * max_seq + pos0 + m) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = s[d];
}

// Causal online-softmax attention. One warp per query row; D=128 is split
// four elements per lane. Grid (ceil(M/4), q_heads), block 128.
__global__ void attn_kernel(bf16* __restrict__ O, const bf16* __restrict__ Q,
                            const bf16* __restrict__ Kc,
                            const bf16* __restrict__ Vc, int M, int q_heads,
                            int kv_heads, int D, int max_seq, float scale,
                            const int* __restrict__ d_pos) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qm = blockIdx.x * 4 + warp;
  const int h = blockIdx.y;
  if (qm >= M) return;
  const int rep = q_heads / kv_heads;
  const int kvh = h / rep;
  const int qpos = *d_pos + qm;

  const bf16* qrow = Q + (static_cast<size_t>(qm) * q_heads + h) * D;
  const bf16* kbase = Kc + static_cast<size_t>(kvh) * max_seq * D;
  const bf16* vbase = Vc + static_cast<size_t>(kvh) * max_seq * D;

  float qv[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) qv[t] = b2f(qrow[lane * 4 + t]);

  float m = -INFINITY;
  float l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int j = 0; j <= qpos; ++j) {
    const bf16* kp = kbase + static_cast<size_t>(j) * D;
    float dot = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) dot += qv[t] * b2f(kp[lane * 4 + t]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float s = dot * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = __expf(m - m_new);
    const float p = __expf(s - m_new);
    l = l * alpha + p;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const bf16* vp = vbase + static_cast<size_t>(j) * D;
      acc[t] = acc[t] * alpha + p * b2f(vp[lane * 4 + t]);
    }
    m = m_new;
  }

  const float inv_l = 1.0f / l;
  bf16* orow = O + (static_cast<size_t>(qm) * q_heads + h) * D;
#pragma unroll
  for (int t = 0; t < 4; ++t) orow[lane * 4 + t] = f2b(acc[t] * inv_l);
}

// Deterministic elementwise kernels are grid-stride so any launch grid covers
// the full vector. GEMMs use cuBLAS BF16 tensor cores with FP32 accumulation
// for both prefill (M=n) and decode (M=1); the m=1 path is the Hopper GEMV
// and is captured into the decode CUDA graph.

__global__ void silu_mul_kernel(bf16* __restrict__ gate,
                                 const bf16* __restrict__ up, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x) {
    const float g = b2f(gate[i]);
    const float u = b2f(up[i]);
    gate[i] = f2b((g / (1.0f + __expf(-g))) * u);
  }
}

__global__ void add_inplace_kernel(bf16* __restrict__ a,
                                   const bf16* __restrict__ b, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x)
    a[i] = f2b(b2f(a[i]) + b2f(b[i]));
}

__global__ void convert_to_f32_kernel(float* __restrict__ out,
                                      const bf16* __restrict__ in, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = b2f(in[i]);
}

__global__ void argmax_kernel(const bf16* __restrict__ logits, int V,
                              int* __restrict__ out) {
  const int tid = threadIdx.x;
  float best = -INFINITY;
  int idx = -1;
  for (int i = tid; i < V; i += blockDim.x) {
    const float v = b2f(logits[i]);
    if (v > best) {
      best = v;
      idx = i;
    }
  }
  __shared__ float bv[256];
  __shared__ int bi[256];
  bv[tid] = best;
  bi[tid] = idx;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (bv[tid + stride] > bv[tid] ||
          (bv[tid + stride] == bv[tid] && bi[tid + stride] < bi[tid])) {
        bv[tid] = bv[tid + stride];
        bi[tid] = bi[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out = bi[0];
}

}  // namespace

struct LayerWeights {
  bf16 *attn_norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
       *o = nullptr;
  bf16 *q_norm = nullptr, *k_norm = nullptr;
  bf16 *mlp_norm = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
};

struct MinicpmoLlmEngine::Impl {
  // Serializes every public call. The engine owns one CUDA stream and one set
  // of workspaces; W129-3's VAD thread may call truncate_kv while the owner
  // thread runs decode, so calls must not interleave stream work.
  mutable std::mutex mu;
  MinicpmoConfig cfg;
  int gpu_id = 0;
  bool use_fp8 = false;
  int max_seq = 32768;
  int kv_len = 0;
  std::string last_error;

  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  bf16 *embed = nullptr;
  bf16 *final_norm = nullptr;
  bf16 *lm_head = nullptr;
  std::vector<LayerWeights> layers;

  bf16 *k_cache = nullptr;
  bf16 *v_cache = nullptr;
  float *cos_t = nullptr;
  float *sin_t = nullptr;

  int *d_pos = nullptr;
  int *d_ids = nullptr;  // prompt ids (prefill) or one token (decode)
  int *d_out_token = nullptr;

  // Prefill/decode workspaces, sized for max_seq rows.
  bf16 *h = nullptr;
  bf16 *normed = nullptr;
  bf16 *qbuf = nullptr;
  bf16 *kbuf = nullptr;
  bf16 *vbuf = nullptr;
  bf16 *obuf = nullptr;
  bf16 *gate = nullptr;
  bf16 *up = nullptr;
  bf16 *last_norm = nullptr;
  bf16 *logits_bf = nullptr;
  float *logits_f = nullptr;

  size_t allocated = 0;
  double load_ms = 0.0;

  ~Impl() {
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
    for (void* p : {static_cast<void*>(embed), static_cast<void*>(final_norm),
                     static_cast<void*>(lm_head), static_cast<void*>(k_cache),
                     static_cast<void*>(v_cache), static_cast<void*>(cos_t),
                     static_cast<void*>(sin_t), static_cast<void*>(d_pos),
                     static_cast<void*>(d_ids), static_cast<void*>(d_out_token),
                     static_cast<void*>(h), static_cast<void*>(normed),
                     static_cast<void*>(qbuf), static_cast<void*>(kbuf),
                     static_cast<void*>(vbuf), static_cast<void*>(obuf),
                     static_cast<void*>(gate), static_cast<void*>(up),
                     static_cast<void*>(last_norm),
                     static_cast<void*>(logits_bf),
                     static_cast<void*>(logits_f)})
      if (p) cudaFree(p);
    for (LayerWeights& w : layers)
      for (void* p :
           {static_cast<void*>(w.attn_norm), static_cast<void*>(w.q),
            static_cast<void*>(w.k), static_cast<void*>(w.v),
            static_cast<void*>(w.o), static_cast<void*>(w.q_norm),
            static_cast<void*>(w.k_norm), static_cast<void*>(w.mlp_norm),
            static_cast<void*>(w.gate), static_cast<void*>(w.up),
            static_cast<void*>(w.down)})
        if (p) cudaFree(p);
  }

  int H() const { return cfg.llm.hidden_size; }
  int I() const { return cfg.llm.intermediate_size; }
  int HQ() const { return cfg.llm.num_attention_heads; }
  int KVH() const { return cfg.llm.num_key_value_heads; }
  int D() const { return cfg.llm.head_dim; }
  int V() const { return cfg.llm.vocab_size; }

  // CUDA current device is per-thread; pin it for any caller thread.
  void set_device() { MO_CUDA_CHECK(cudaSetDevice(gpu_id)); }
  void check_token_id(int id) const {
    if (id < 0 || id >= cfg.llm.vocab_size)
      throw std::out_of_range("token id " + std::to_string(id) +
                             " outside vocab [0," +
                             std::to_string(cfg.llm.vocab_size) + ")");
  }

  void alloc_bytes(void** p, size_t bytes) {
    MO_CUDA_CHECK(cudaMalloc(p, bytes));
    allocated += bytes;
  }
  void alloc_bf16(bf16** p, size_t n) { alloc_bytes(reinterpret_cast<void**>(p), n * 2); }

  void copy_weight(native_common::ShardedSafetensors& st, const std::string& name,
                   bf16*& dst, size_t expect_n) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16")
      throw std::runtime_error(name + ": expected BF16, got " + info.dtype);
    size_t n = 1;
    for (size_t d : info.shape) n *= d;
    if (expect_n != 0 && n != expect_n)
      throw std::runtime_error(name + ": shape numel " + std::to_string(n) +
                               " != expected " + std::to_string(expect_n));
    alloc_bf16(&dst, n);
    MO_CUDA_CHECK(cudaMemcpyAsync(dst, st.tensor_bytes(name), n * 2,
                                  cudaMemcpyHostToDevice, stream));
  }

  void launch_rmsnorm(bf16* out, const bf16* in, const bf16* w, int rows,
                      int width) {
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(out, in, w, width,
                                             cfg.llm.rms_norm_eps);
  }

  // Single-row linear projection (decode GEMV / last-token head) via cuBLAS.
  void launch_gemv(bf16* y, const bf16* w, const bf16* x, int n_out,
                   int k_in) {
    launch_gemm_linear(y, x, w, 1, n_out, k_in);
  }

  // Row-major Y[M,N] = X[M,K] @ W[N,K]^T, BF16 storage, FP32 accumulate.
  void launch_gemm_linear(bf16* y, const bf16* x, const bf16* w, int M, int N,
                          int K) {
    const float alpha = 1.0f, beta = 0.0f;
    MO_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K, &beta, y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void launch_attention(bf16* o, const bf16* q, int M, int layer) {
    const int qh = HQ(), kvh = KVH(), d = D();
    dim3 grid((M + 3) / 4, qh);
    attn_kernel<<<grid, 128, 0, stream>>>(
        o, q, k_cache + static_cast<size_t>(layer) * kvh * max_seq * d,
        v_cache + static_cast<size_t>(layer) * kvh * max_seq * d, M, qh, kvh, d,
        max_seq, 1.0f / std::sqrt(static_cast<float>(d)), d_pos);
  }

  // One full layer for M tokens. All buffers are the shared workspaces.
  void run_layers_prefill(int M) {
    const int Hh = H(), Ii = I(), qh = HQ(), kvh = KVH(), d = D();
    for (int l = 0; l < cfg.llm.num_hidden_layers; ++l) {
      const LayerWeights& w = layers[l];
      launch_rmsnorm(normed, h, w.attn_norm, M, Hh);
      launch_gemm_linear(qbuf, normed, w.q, M, qh * d, Hh);
      launch_gemm_linear(kbuf, normed, w.k, M, kvh * d, Hh);
      launch_gemm_linear(vbuf, normed, w.v, M, kvh * d, Hh);

      launch_rmsnorm(qbuf, qbuf, w.q_norm, M * qh, d);
      launch_rmsnorm(kbuf, kbuf, w.k_norm, M * kvh, d);
      rope_kernel<<<M * qh, 128, 0, stream>>>(qbuf, M * qh, qh, d, d_pos,
                                              cos_t, sin_t);
      rope_kernel<<<M * kvh, 128, 0, stream>>>(kbuf, M * kvh, kvh, d, d_pos,
                                               cos_t, sin_t);
      write_kv_kernel<<<M * kvh, 256, 0, stream>>>(
          k_cache + static_cast<size_t>(l) * kvh * max_seq * d, kbuf, M, kvh, d,
          max_seq, d_pos);
      write_kv_kernel<<<M * kvh, 256, 0, stream>>>(
          v_cache + static_cast<size_t>(l) * kvh * max_seq * d, vbuf, M, kvh, d,
          max_seq, d_pos);

      launch_attention(obuf, qbuf, M, l);
      launch_gemm_linear(normed, obuf, w.o, M, Hh, qh * d);
      add_inplace_kernel<<<(M * Hh + 255) / 256, 256, 0, stream>>>(h, normed,
                                                                   M * Hh);

      launch_rmsnorm(normed, h, w.mlp_norm, M, Hh);
      launch_gemm_linear(gate, normed, w.gate, M, Ii, Hh);
      launch_gemm_linear(up, normed, w.up, M, Ii, Hh);
      silu_mul_kernel<<<(M * Ii + 255) / 256, 256, 0, stream>>>(gate, up,
                                                                M * Ii);
      launch_gemm_linear(normed, gate, w.down, M, Hh, Ii);
      add_inplace_kernel<<<(M * Hh + 255) / 256, 256, 0, stream>>>(h, normed,
                                                                   M * Hh);
    }
  }

  // The decode graph body. M is always 1; every grid is shape-static.
  void run_decode_body() {
    const int Hh = H(), Ii = I(), qh = HQ(), kvh = KVH(), d = D();
    embed_gather_kernel<<<1, 256, 0, stream>>>(h, embed, d_ids, Hh);
    for (int l = 0; l < cfg.llm.num_hidden_layers; ++l) {
      const LayerWeights& w = layers[l];
      launch_rmsnorm(normed, h, w.attn_norm, 1, Hh);
      launch_gemv(qbuf, w.q, normed, qh * d, Hh);
      launch_gemv(kbuf, w.k, normed, kvh * d, Hh);
      launch_gemv(vbuf, w.v, normed, kvh * d, Hh);
      launch_rmsnorm(qbuf, qbuf, w.q_norm, qh, d);
      launch_rmsnorm(kbuf, kbuf, w.k_norm, kvh, d);
      rope_kernel<<<qh, 128, 0, stream>>>(qbuf, qh, qh, d, d_pos, cos_t, sin_t);
      rope_kernel<<<kvh, 128, 0, stream>>>(kbuf, kvh, kvh, d, d_pos, cos_t,
                                           sin_t);
      write_kv_kernel<<<kvh, 256, 0, stream>>>(
          k_cache + static_cast<size_t>(l) * kvh * max_seq * d, kbuf, 1, kvh, d,
          max_seq, d_pos);
      write_kv_kernel<<<kvh, 256, 0, stream>>>(
          v_cache + static_cast<size_t>(l) * kvh * max_seq * d, vbuf, 1, kvh, d,
          max_seq, d_pos);
      launch_attention(obuf, qbuf, 1, l);
      launch_gemv(normed, w.o, obuf, Hh, qh * d);
      add_inplace_kernel<<<(Hh + 255) / 256, 256, 0, stream>>>(h, normed, Hh);

      launch_rmsnorm(normed, h, w.mlp_norm, 1, Hh);
      launch_gemv(gate, w.gate, normed, Ii, Hh);
      launch_gemv(up, w.up, normed, Ii, Hh);
      silu_mul_kernel<<<(Ii + 255) / 256, 256, 0, stream>>>(gate, up, Ii);
      launch_gemv(normed, w.down, gate, Hh, Ii);
      add_inplace_kernel<<<(Hh + 255) / 256, 256, 0, stream>>>(h, normed, Hh);
    }
    launch_rmsnorm(last_norm, h + static_cast<size_t>(0) * Hh, final_norm, 1, Hh);
    launch_gemv(logits_bf, lm_head, last_norm, V(), Hh);
    convert_to_f32_kernel<<<(V() + 255) / 256, 256, 0, stream>>>(logits_f,
                                                                 logits_bf, V());
    argmax_kernel<<<1, 256, 0, stream>>>(logits_bf, V(), d_out_token);
  }
};

MinicpmoLlmEngine::MinicpmoLlmEngine() : impl_(new Impl()) {}
MinicpmoLlmEngine::~MinicpmoLlmEngine() { delete impl_; }

bool MinicpmoLlmEngine::load(const std::string& model_dir, int gpu_id,
                             bool use_fp8) {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  try {
    if (e.embed != nullptr)
      throw std::runtime_error("engine already loaded; construct a new instance");
    e.last_error.clear();
    const auto t0 = std::chrono::steady_clock::now();
    e.cfg = MinicpmoConfig::load(model_dir);
    e.gpu_id = gpu_id;
    e.use_fp8 = use_fp8;
    if (use_fp8)
      throw std::runtime_error(
          "row-wise FP8 path is not part of the W129-1 BF16 parity build");
    MO_CUDA_CHECK(cudaSetDevice(gpu_id));
    // Keep the full RoPE range the checkpoint declares.
    e.max_seq = e.cfg.llm.max_position_embeddings > 0
                    ? e.cfg.llm.max_position_embeddings
                    : 32768;

    MO_CUDA_CHECK(cudaStreamCreateWithFlags(&e.stream, cudaStreamNonBlocking));
    MO_CUBLAS_CHECK(cublasCreate(&e.cublas));
    MO_CUBLAS_CHECK(cublasSetStream(e.cublas, e.stream));

    native_common::ShardedSafetensors st(model_dir);
    const auto& L = e.cfg.llm;
    const int Hh = L.hidden_size, Ii = L.intermediate_size;
    const int qh = L.num_attention_heads, kvh = L.num_key_value_heads;
    const int d = L.head_dim, Vv = L.vocab_size;

    auto P = [](int i) { return "llm.model.layers." + std::to_string(i) + "."; };
    e.layers.resize(L.num_hidden_layers);
    e.copy_weight(st, "llm.model.embed_tokens.weight", e.embed,
                  static_cast<size_t>(Vv) * Hh);
    e.copy_weight(st, "llm.model.norm.weight", e.final_norm, Hh);
    e.copy_weight(st, "llm.lm_head.weight", e.lm_head,
                  static_cast<size_t>(Vv) * Hh);
    for (int i = 0; i < L.num_hidden_layers; ++i) {
      LayerWeights& w = e.layers[i];
      const std::string p = P(i);
      e.copy_weight(st, p + "input_layernorm.weight", w.attn_norm, Hh);
      e.copy_weight(st, p + "self_attn.q_proj.weight", w.q, qh * d * Hh);
      e.copy_weight(st, p + "self_attn.k_proj.weight", w.k, kvh * d * Hh);
      e.copy_weight(st, p + "self_attn.v_proj.weight", w.v, kvh * d * Hh);
      e.copy_weight(st, p + "self_attn.o_proj.weight", w.o, Hh * qh * d);
      e.copy_weight(st, p + "self_attn.q_norm.weight", w.q_norm, d);
      e.copy_weight(st, p + "self_attn.k_norm.weight", w.k_norm, d);
      e.copy_weight(st, p + "post_attention_layernorm.weight", w.mlp_norm, Hh);
      e.copy_weight(st, p + "mlp.gate_proj.weight", w.gate, Ii * Hh);
      e.copy_weight(st, p + "mlp.up_proj.weight", w.up, Ii * Hh);
      e.copy_weight(st, p + "mlp.down_proj.weight", w.down, Hh * Ii);
    }

    // KV cache: [L, KVH, max_seq, D], BF16 for K and V.
    const size_t kv_elems = static_cast<size_t>(L.num_hidden_layers) * kvh *
                            e.max_seq * d;
    e.alloc_bf16(&e.k_cache, kv_elems);
    e.alloc_bf16(&e.v_cache, kv_elems);

    // RoPE cos/sin table, FP32, duplicated halves (NeoX).
    const int half = d / 2;
    std::vector<float> cosh(static_cast<size_t>(e.max_seq) * half);
    std::vector<float> sinh(cosh.size());
    const double base = static_cast<double>(L.rope_theta);
    for (int pos = 0; pos < e.max_seq; ++pos) {
      for (int k = 0; k < half; ++k) {
        const double inv = std::pow(base, -2.0 * k / d);
        const double ang = static_cast<double>(pos) * inv;
        cosh[static_cast<size_t>(pos) * half + k] =
            static_cast<float>(std::cos(ang));
        sinh[static_cast<size_t>(pos) * half + k] =
            static_cast<float>(std::sin(ang));
      }
    }
    e.alloc_bytes(reinterpret_cast<void**>(&e.cos_t), cosh.size() * sizeof(float));
    e.alloc_bytes(reinterpret_cast<void**>(&e.sin_t), sinh.size() * sizeof(float));
    MO_CUDA_CHECK(cudaMemcpyAsync(e.cos_t, cosh.data(),
                                  cosh.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, e.stream));
    MO_CUDA_CHECK(cudaMemcpyAsync(e.sin_t, sinh.data(),
                                  sinh.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, e.stream));

    // Scalars.
    e.alloc_bytes(reinterpret_cast<void**>(&e.d_pos), sizeof(int));
    e.alloc_bytes(reinterpret_cast<void**>(&e.d_ids),
                  e.max_seq * sizeof(int));
    e.alloc_bytes(reinterpret_cast<void**>(&e.d_out_token), sizeof(int));
    MO_CUDA_CHECK(cudaMemsetAsync(e.d_pos, 0, sizeof(int), e.stream));

    // Workspaces sized for the largest prefill.
    const size_t rows = e.max_seq;
    e.alloc_bf16(&e.h, rows * Hh);
    e.alloc_bf16(&e.normed, rows * Hh);
    e.alloc_bf16(&e.qbuf, rows * qh * d);
    e.alloc_bf16(&e.kbuf, rows * kvh * d);
    e.alloc_bf16(&e.vbuf, rows * kvh * d);
    e.alloc_bf16(&e.obuf, rows * Hh);
    e.alloc_bf16(&e.gate, rows * Ii);
    e.alloc_bf16(&e.up, rows * Ii);
    e.alloc_bf16(&e.last_norm, Hh);
    e.alloc_bf16(&e.logits_bf, Vv);
    e.alloc_bytes(reinterpret_cast<void**>(&e.logits_f), Vv * sizeof(float));

    MO_CUDA_CHECK(cudaStreamSynchronize(e.stream));
    const auto t1 = std::chrono::steady_clock::now();
    e.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    e.kv_len = 0;
    return true;
  } catch (const std::exception& ex) {
    impl_->last_error = ex.what();
    return false;
  }
}

void MinicpmoLlmEngine::reset_kv() {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  e.set_device();
  e.kv_len = 0;
  if (e.d_pos) {
    int z = 0;
    cudaMemcpyAsync(e.d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, e.stream);
  }
}

int MinicpmoLlmEngine::kv_len() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->kv_len;
}

void MinicpmoLlmEngine::truncate_kv(int new_len) {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  e.set_device();
  if (new_len < 0 || new_len > e.kv_len)
    throw std::invalid_argument("truncate_kv: new_len " +
                               std::to_string(new_len) + " outside [0," +
                               std::to_string(e.kv_len) + "]");
  e.kv_len = new_len;
  cudaMemcpyAsync(e.d_pos, &new_len, sizeof(int), cudaMemcpyHostToDevice,
                 e.stream);
}

void MinicpmoLlmEngine::prefill_tokens(const int* ids, int n,
                                       float* last_logits_dev) {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  e.set_device();
  if (n <= 0) throw std::invalid_argument("prefill_tokens: n must be > 0");
  if (!ids) throw std::invalid_argument("prefill_tokens: null ids");
  if (e.kv_len + n > e.max_seq)
    throw std::length_error("prefill exceeds max_seq");
  for (int i = 0; i < n; ++i) e.check_token_id(ids[i]);
  MO_CUDA_CHECK(cudaMemcpyAsync(e.d_ids, ids, n * sizeof(int),
                                cudaMemcpyHostToDevice, e.stream));
  embed_gather_kernel<<<n, 256, 0, e.stream>>>(e.h, e.embed, e.d_ids,
                                               e.H());
  MO_CUDA_CHECK(cudaMemcpyAsync(e.d_pos, &e.kv_len, sizeof(int),
                                cudaMemcpyHostToDevice, e.stream));
  e.run_layers_prefill(n);
  e.launch_rmsnorm(e.last_norm, e.h + static_cast<size_t>(n - 1) * e.H(),
                   e.final_norm, 1, e.H());
  e.launch_gemv(e.logits_bf, e.lm_head, e.last_norm, e.V(), e.H());
  convert_to_f32_kernel<<<(e.V() + 255) / 256, 256, 0, e.stream>>>(
      e.logits_f, e.logits_bf, e.V());
  if (last_logits_dev)
    MO_CUDA_CHECK(cudaMemcpyAsync(last_logits_dev, e.logits_f,
                                  e.V() * sizeof(float),
                                  cudaMemcpyDeviceToDevice, e.stream));
  MO_CUDA_CHECK(cudaStreamSynchronize(e.stream));
  e.kv_len += n;
}

void MinicpmoLlmEngine::prefill_embeds(const __nv_bfloat16* d_embeds, int n,
                                       float* last_logits_dev) {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  e.set_device();
  if (n <= 0) throw std::invalid_argument("prefill_embeds: n must be > 0");
  if (!d_embeds) throw std::invalid_argument("prefill_embeds: null embeds");
  if (e.kv_len + n > e.max_seq)
    throw std::length_error("prefill_embeds exceeds max_seq");
  // Embeddings are produced by W129-2/W129-3 on their own streams. Wait for
  // every prior device submission so the D2D copy reads finished rows; the
  // caller still owns the buffer's lifetime across this call.
  MO_CUDA_CHECK(cudaDeviceSynchronize());
  MO_CUDA_CHECK(cudaMemcpyAsync(e.h, d_embeds,
                                static_cast<size_t>(n) * e.H() * sizeof(bf16),
                                cudaMemcpyDeviceToDevice, e.stream));
  MO_CUDA_CHECK(cudaMemcpyAsync(e.d_pos, &e.kv_len, sizeof(int),
                                cudaMemcpyHostToDevice, e.stream));
  e.run_layers_prefill(n);
  e.launch_rmsnorm(e.last_norm, e.h + static_cast<size_t>(n - 1) * e.H(),
                   e.final_norm, 1, e.H());
  e.launch_gemv(e.logits_bf, e.lm_head, e.last_norm, e.V(), e.H());
  convert_to_f32_kernel<<<(e.V() + 255) / 256, 256, 0, e.stream>>>(
      e.logits_f, e.logits_bf, e.V());
  if (last_logits_dev)
    MO_CUDA_CHECK(cudaMemcpyAsync(last_logits_dev, e.logits_f,
                                  e.V() * sizeof(float),
                                  cudaMemcpyDeviceToDevice, e.stream));
  MO_CUDA_CHECK(cudaStreamSynchronize(e.stream));
  e.kv_len += n;
}

int MinicpmoLlmEngine::decode_step(int token_id, float* logits_dev) {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  e.set_device();
  e.check_token_id(token_id);
  if (e.kv_len >= e.max_seq) throw std::length_error("decode exceeds max_seq");
  MO_CUDA_CHECK(cudaMemcpyAsync(e.d_ids, &token_id, sizeof(int),
                                cudaMemcpyHostToDevice, e.stream));
  MO_CUDA_CHECK(cudaMemcpyAsync(e.d_pos, &e.kv_len, sizeof(int),
                                cudaMemcpyHostToDevice, e.stream));

  if (!e.graph_exec) {
    try {
      MO_CUDA_CHECK(cudaStreamBeginCapture(e.stream,
                                           cudaStreamCaptureModeGlobal));
      e.run_decode_body();
      MO_CUDA_CHECK(cudaStreamEndCapture(e.stream, &e.graph));
      MO_CUDA_CHECK(cudaGraphInstantiateWithFlags(&e.graph_exec, e.graph, 0));
    } catch (...) {
      // Leave the stream out of capture mode before propagating.
      cudaGraph_t aborted = nullptr;
      cudaStreamEndCapture(e.stream, &aborted);
      if (aborted) cudaGraphDestroy(aborted);
      throw;
    }
  }
  MO_CUDA_CHECK(cudaGraphLaunch(e.graph_exec, e.stream));
  if (logits_dev)
    MO_CUDA_CHECK(cudaMemcpyAsync(logits_dev, e.logits_f,
                                   e.V() * sizeof(float),
                                   cudaMemcpyDeviceToDevice, e.stream));
  int out = -1;
  MO_CUDA_CHECK(cudaMemcpyAsync(&out, e.d_out_token, sizeof(int),
                                cudaMemcpyDeviceToHost, e.stream));
  MO_CUDA_CHECK(cudaStreamSynchronize(e.stream));
  e.kv_len += 1;
  return out;
}

const __nv_bfloat16* MinicpmoLlmEngine::embed_table_dev() const {
  return impl_->embed;
}
int MinicpmoLlmEngine::vocab_size() const { return impl_->V(); }
int MinicpmoLlmEngine::max_seq() const { return impl_->max_seq; }
const MinicpmoConfig& MinicpmoLlmEngine::config() const { return impl_->cfg; }
const std::string& MinicpmoLlmEngine::last_error() const {
  return impl_->last_error;
}

MinicpmoLlmEngine::Perf MinicpmoLlmEngine::perf() const {
  Impl& e = *impl_;
  std::lock_guard<std::mutex> lk(e.mu);
  Perf p;
  p.load_ms = e.load_ms;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
    p.vram_bytes = total_b - free_b;
  return p;
}

}  // namespace umminfer::minicpmo
