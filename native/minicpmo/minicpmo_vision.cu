// SPDX-License-Identifier: Apache-2.0
// Pure C++20/CUDA MiniCPM-o 4.5 vision encoder: NaViT SigLIP2 tower +
// 2D-sincos Resampler. BF16 weights, FP32 accumulation via cuBLAS.
#include "minicpmo_vision.hpp"

#include "../common/safetensors_shard.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace umminfer::minicpmo {

namespace {

#define CK_CUDA(expr)                                                          \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess)                                                     \
      throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(_e)); \
  } while (0)
#define CK_CUBLAS(expr)                                                        \
  do {                                                                         \
    cublasStatus_t _s = (expr);                                                \
    if (_s != CUBLAS_STATUS_SUCCESS)                                           \
      throw std::runtime_error("cuBLAS status " + std::to_string(_s));          \
  } while (0)

constexpr int kBlock = 256;

__device__ inline float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ inline __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

__device__ float block_sum(float v, float* sh) {
  const int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = kBlock / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  return sh[0];
}

__device__ float block_max(float v, float* sh) {
  const int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = kBlock / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]);
    __syncthreads();
  }
  return sh[0];
}

// ---------------------------------------------------------------- kernels

// Resized uint8 HWC -> normalized BF16 token-major patch matrix [N,588].
__global__ void k_patchify(const uint8_t* __restrict__ rgb, int dw, int dh,
                           int gw, int gh, __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x * blockDim.x + threadIdx.x;
  const int N = gw * gh;
  if (tok >= N) return;
  const int oh = tok / gw, ow = tok % gw;
  __nv_bfloat16* row = out + (size_t)tok * 588;
  for (int col = 0; col < 588; ++col) {
    const int c = col / 196;
    const int rem = col % 196;
    const int kh = rem / 14, kw = rem % 14;
    const int y = oh * 14 + kh, x = ow * 14 + kw;
    const uint8_t u = rgb[((size_t)y * dw + x) * 3 + c];
    const float v = (static_cast<float>(u) / 255.0f - 0.5f) * 2.0f;
    row[col] = f2bf(v);
  }
}

// LayerNorm rows of width D, FP32 stats, BF16 I/O. Two-pass centered variance
// (stable for the large residual activations this tower produces).
__global__ void k_layernorm(const __nv_bfloat16* __restrict__ x,
                            const __nv_bfloat16* __restrict__ w,
                            const __nv_bfloat16* __restrict__ b,
                            __nv_bfloat16* __restrict__ y, int rows, int D,
                            float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float sh[kBlock];
  const __nv_bfloat16* xr = x + (size_t)row * D;
  __nv_bfloat16* yr = y + (size_t)row * D;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    sum += bf2f(xr[i]);
  float mean = block_sum(sum, sh) / D;
  float var = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float d = bf2f(xr[i]) - mean;
    var += d * d;
  }
  var = block_sum(var, sh) / D;
  float rstd = rsqrtf(var + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = (bf2f(xr[i]) - mean) * rstd;
    yr[i] = f2bf(v * bf2f(w[i]) + bf2f(b[i]));
  }
}

// Split one projected tensor [rows,D] with bias into head-major [nH,rows,hd].
__global__ void k_split_one(const __nv_bfloat16* __restrict__ proj,
                            const __nv_bfloat16* __restrict__ bias,
                            __nv_bfloat16* __restrict__ out, int rows, int D,
                            int nH, int hd) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * nH * hd;
  if (idx >= total) return;
  const int d = idx % hd;
  const int h = (idx / hd) % nH;
  const int r = idx / (nH * hd);
  const int col = h * hd + d;
  float v = bf2f(proj[(size_t)r * D + col]);
  if (bias) v += bf2f(bias[col]);
  out[(size_t)h * rows * hd + (size_t)r * hd + d] = f2bf(v);
}

// Softmax over cols for every (batch,row); BF16 logits -> BF16 probs.
// Mirrors the eager reference: QK matmul is BF16, the *scale multiply is
// rounded back to BF16, then softmax runs in FP32 and the result is cast BF16.
__global__ void k_softmax_bf(const __nv_bfloat16* __restrict__ logits,
                             __nv_bfloat16* __restrict__ probs, int rows,
                             int cols, int batch, float scale) {
  const int bid = blockIdx.y;
  const int r = blockIdx.x;
  if (bid >= batch || r >= rows) return;
  __shared__ float sh[kBlock];
  const size_t base = ((size_t)bid * rows + r) * cols;
  float mx = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float z = bf2f(logits[base + c]);
    z = bf2f(f2bf(z * scale));
    mx = fmaxf(mx, z);
  }
  mx = block_max(mx, sh);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float z = bf2f(f2bf(bf2f(logits[base + c]) * scale));
    sum += expf(z - mx);
  }
  sum = block_sum(sum, sh);
  __nv_bfloat16* pr = probs + ((size_t)bid * rows + r) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float z = bf2f(f2bf(bf2f(logits[base + c]) * scale));
    pr[c] = f2bf(expf(z - mx) / sum);
  }
}

// Fused Linear epilogue: C[i] = BF16(f32_acc[i] + bias[d]) with ONE rounding,
// matching PyTorch addmm / cuBLASLt BIAS epilogue. bias may be null.
__global__ void k_bias_cast(__nv_bfloat16* __restrict__ C,
                            const float* __restrict__ acc,
                            const __nv_bfloat16* __restrict__ bias, int n,
                            int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * D) return;
  float v = acc[idx];
  if (bias) v += bf2f(bias[idx % D]);
  C[idx] = f2bf(v);
}

// Add a gathered position row to a BF16 tensor (separate rounding, matching
// embeddings + position_embedding after the conv boundary).
__global__ void k_add_pos(__nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ pos,
                          const int* __restrict__ ids, int N, int D) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const size_t p = (size_t)ids[n] * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x)
    x[(size_t)n * D + d] =
        f2bf(bf2f(x[(size_t)n * D + d]) + bf2f(pos[p + d]));
}

// In-place y[i] += x[i] (separate BF16 residual rounding).
__global__ void k_add(__nv_bfloat16* __restrict__ y,
                      const __nv_bfloat16* __restrict__ x, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  y[idx] = f2bf(bf2f(y[idx]) + bf2f(x[idx]));
}

// gelu_pytorch_tanh in place (input already includes fc1 bias).
__global__ void k_gelu(__nv_bfloat16* __restrict__ x, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = bf2f(x[idx]);
  float k = 0.7978845608028654f;  // sqrt(2/pi)
  x[idx] = f2bf(0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v))));
}

__global__ void k_cast_f32_bf16(const float* __restrict__ in,
                                __nv_bfloat16* __restrict__ out, size_t n) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = f2bf(in[idx]);
}

// Merge head-major [nH,rows,hd] -> row-major [rows,D].
__global__ void k_merge(const __nv_bfloat16* __restrict__ head,
                        __nv_bfloat16* __restrict__ out, int rows, int nH,
                        int hd, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * D) return;
  const int d = idx % D;
  const int r = idx / D;
  const int h = d / hd, dd = d % hd;
  out[idx] = head[(size_t)h * rows * hd + (size_t)r * hd + dd];
}

// key[n,d] = ln_kv[n,d] + sincos_table[oh,ow,d]; value stays ln_kv.
__global__ void k_kv_pos(const __nv_bfloat16* __restrict__ kvn,
                         const __nv_bfloat16* __restrict__ pos,
                         __nv_bfloat16* __restrict__ key, int N, int gh,
                         int gw, int D) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int oh = n / gw, ow = n % gw;
  const size_t poff = ((size_t)oh * 70 + ow) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = bf2f(kvn[(size_t)n * D + d]) + bf2f(pos[poff + d]);
    key[(size_t)n * D + d] = f2bf(v);
  }
}

}  // namespace

// ------------------------------------------------------------------ impl

struct MinicpmoVisionEncoder::Impl {
  int dev = 0;
  cublasHandle_t blas = nullptr;
  size_t bytes = 0;
  std::unique_ptr<native_common::ShardedSafeTensors> st;

  template <class T>
  T* dev_alloc(size_t n) {
    T* p = nullptr;
    CK_CUDA(cudaMalloc(&p, n * sizeof(T)));
    bytes += n * sizeof(T);
    return p;
  }
  __nv_bfloat16* upload(const std::string& key) {
    const auto& t = st->info(key);
    if (t.dtype != "BF16")
      throw std::runtime_error("expected BF16 " + key + " got " + t.dtype);
    __nv_bfloat16* p = dev_alloc<__nv_bfloat16>(t.byte_size / 2);
    CK_CUDA(cudaMemcpy(p, st->host_ptr(t), t.byte_size, cudaMemcpyHostToDevice));
    return p;
  }

  struct Layer {
    __nv_bfloat16 *q_w = nullptr, *q_b = nullptr;
    __nv_bfloat16 *k_w = nullptr, *k_b = nullptr;
    __nv_bfloat16 *v_w = nullptr, *v_b = nullptr;
    __nv_bfloat16 *o_w = nullptr, *o_b = nullptr;
    __nv_bfloat16 *ln1w = nullptr, *ln1b = nullptr;
    __nv_bfloat16 *ln2w = nullptr, *ln2b = nullptr;
    __nv_bfloat16 *fc1w = nullptr, *fc1b = nullptr;
    __nv_bfloat16 *fc2w = nullptr, *fc2b = nullptr;
  };

  __nv_bfloat16 *patch_w = nullptr, *patch_b = nullptr, *pos_emb = nullptr;
  Layer L[kVisionLayers];
  __nv_bfloat16 *post_w = nullptr, *post_b = nullptr;

  __nv_bfloat16 *r_query = nullptr, *r_kv_w = nullptr;
  __nv_bfloat16 *r_lnqw = nullptr, *r_lnqb = nullptr;
  __nv_bfloat16 *r_lnkw = nullptr, *r_lnkb = nullptr;
  __nv_bfloat16 *r_inw = nullptr, *r_inb = nullptr;
  __nv_bfloat16 *r_ow = nullptr, *r_ob = nullptr;
  __nv_bfloat16 *r_lnpw = nullptr, *r_lnpb = nullptr;
  __nv_bfloat16 *r_proj = nullptr, *r_pos = nullptr;

  // workspace
  int cap = 0;
  uint8_t* d_u8 = nullptr;
  __nv_bfloat16 *patch = nullptr, *x = nullptr, *a = nullptr, *b = nullptr;
  __nv_bfloat16 *qkv = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
  __nv_bfloat16 *ohead = nullptr, *merged = nullptr, *fc1 = nullptr;
  __nv_bfloat16 *tower = nullptr;
  __nv_bfloat16 *kvn = nullptr, *kpos = nullptr;
  __nv_bfloat16 *rq = nullptr, *rqproj = nullptr, *rkproj = nullptr;
  __nv_bfloat16 *rvproj = nullptr, *rheadq = nullptr, *rheadk = nullptr;
  __nv_bfloat16 *rheadv = nullptr, *rattn = nullptr, *rout = nullptr;
  __nv_bfloat16 *probs = nullptr, *rprobs = nullptr;
  __nv_bfloat16 *logits = nullptr, *rlogits = nullptr;
  float* f32scratch = nullptr;
  int* ids = nullptr;

  void free_ws() {
    void* ps[] = {d_u8, patch, x, a, b, qkv, q, k, v, ohead, merged, fc1,
                  tower, kvn, kpos, rq, rqproj, rkproj, rvproj, rheadq,
                  rheadk, rheadv, rattn, rout, probs, rprobs, logits,
                  rlogits, f32scratch, ids};
    for (void* p : ps) cudaFree(p);
    d_u8 = nullptr; patch = x = a = b = qkv = q = k = v = ohead = merged =
        fc1 = tower = kvn = kpos = rq = rqproj = rkproj = rvproj = rheadq =
        rheadk = rheadv = rattn = rout = probs = rprobs = logits = rlogits =
        nullptr;
    f32scratch = nullptr;
    ids = nullptr;
    cap = 0;
  }

  void ensure_ws(int n) {
    if (n <= cap) return;
    free_ws();
    cap = n;
    const size_t H = kVisionDim, D = kLlmDim;
    d_u8 = dev_alloc<uint8_t>((size_t)n * 196 * 3);
    patch = dev_alloc<__nv_bfloat16>((size_t)n * 588);
    x = dev_alloc<__nv_bfloat16>((size_t)n * H);
    a = dev_alloc<__nv_bfloat16>((size_t)n * H);
    b = dev_alloc<__nv_bfloat16>((size_t)n * H);
    qkv = dev_alloc<__nv_bfloat16>((size_t)n * 3 * H);
    q = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * (H / kVisionHeads));
    k = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * (H / kVisionHeads));
    v = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * (H / kVisionHeads));
    ohead = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * (H / kVisionHeads));
    merged = dev_alloc<__nv_bfloat16>((size_t)n * H);
    fc1 = dev_alloc<__nv_bfloat16>((size_t)n * kVisionInter);
    tower = dev_alloc<__nv_bfloat16>((size_t)n * H);
    logits = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * n);
    probs = dev_alloc<__nv_bfloat16>((size_t)kVisionHeads * n * n);
    ids = dev_alloc<int>(n);
    f32scratch = dev_alloc<float>(
        std::max<size_t>((size_t)n * kVisionInter,
                         (size_t)kQueries * kLlmDim));

    kvn = dev_alloc<__nv_bfloat16>((size_t)n * D);
    kpos = dev_alloc<__nv_bfloat16>((size_t)n * D);
    rq = dev_alloc<__nv_bfloat16>((size_t)kQueries * D);
    rqproj = dev_alloc<__nv_bfloat16>((size_t)kQueries * D);
    rkproj = dev_alloc<__nv_bfloat16>((size_t)n * D);
    rvproj = dev_alloc<__nv_bfloat16>((size_t)n * D);
    rheadq = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * kQueries *
                                      (D / kResamplerHeads));
    rheadk = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * n *
                                      (D / kResamplerHeads));
    rheadv = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * n *
                                      (D / kResamplerHeads));
    rattn = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * kQueries *
                                     (D / kResamplerHeads));
    rout = dev_alloc<__nv_bfloat16>((size_t)kQueries * D);
    rlogits = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * kQueries * n);
    rprobs = dev_alloc<__nv_bfloat16>((size_t)kResamplerHeads * kQueries * n);
  }

  // Row-major C[M,N] = A[M,K] @ B[K,N].
  void gemm_ab(__nv_bfloat16* C, const __nv_bfloat16* A,
              const __nv_bfloat16* B, int M, int N, int K, cudaStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    CK_CUBLAS(cublasSetStream(blas, s));
    CK_CUBLAS(cublasGemmEx(
        blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, N, A,
        CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  // Faithful nn.Linear: BF16 x/W, FP32 accumulation into scratch, then a
  // single BF16 rounding of (accum + bias), matching addmm/cuBLASLt BIAS.
  void linear(__nv_bfloat16* C, const __nv_bfloat16* X,
              const __nv_bfloat16* W, const __nv_bfloat16* bias, int M, int N,
              int K, cudaStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    CK_CUBLAS(cublasSetStream(blas, s));
    CK_CUBLAS(cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_16BF, K, X,
        CUDA_R_16BF, K, &beta, f32scratch, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    int tot = M * N;
    k_bias_cast<<<(tot + 255) / 256, 256, 0, s>>>(C, f32scratch, bias, M, N);
  }

  // Self attention for the vision tower: head-major Q/K/V [nH,n,hd].
  void self_attention(int n, cudaStream_t s) {
    const int nH = kVisionHeads, hd = kVisionDim / nH;
    const float alpha = 1.0f, beta = 0.0f;
    CK_CUBLAS(cublasSetStream(blas, s));
    // S[h] = Q[h] @ K[h]^T, FP32 output.
    CK_CUBLAS(cublasGemmStridedBatchedEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, hd, &alpha, k, CUDA_R_16BF, hd,
        (long long)n * hd, q, CUDA_R_16BF, hd, (long long)n * hd, &beta,
        logits, CUDA_R_16BF, n, (long long)n * n, nH, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    k_softmax_bf<<<dim3(n, nH), kBlock, 0, s>>>(logits, probs, n, n, nH,
                                     1.0f / sqrtf((float)hd));
    // O[h] = P[h] @ V[h].
    CK_CUBLAS(cublasGemmStridedBatchedEx(
        blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, n, n, &alpha, v, CUDA_R_16BF, hd,
        (long long)n * hd, probs, CUDA_R_16BF, n, (long long)n * n, &beta,
        ohead, CUDA_R_16BF, hd, (long long)n * hd, nH, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  // Cross attention: Q [nH,Q,hd], K/V [nH,n,hd] -> O [nH,Q,hd].
  void cross_attention(int qlen, int n, cudaStream_t s) {
    const int nH = kResamplerHeads, hd = kLlmDim / nH;
    const float alpha = 1.0f, beta = 0.0f;
    CK_CUBLAS(cublasSetStream(blas, s));
    CK_CUBLAS(cublasGemmStridedBatchedEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qlen, hd, &alpha, rheadk,
        CUDA_R_16BF, hd, (long long)n * hd, rheadq, CUDA_R_16BF, hd,
        (long long)qlen * hd, &beta, rlogits, CUDA_R_16BF, n,
        (long long)qlen * n, nH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    k_softmax_bf<<<dim3(qlen, nH), kBlock, 0, s>>>(
        rlogits, rprobs, qlen, n, nH, 1.0f / sqrtf((float)hd));
    CK_CUBLAS(cublasGemmStridedBatchedEx(
        blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qlen, n, &alpha, rheadv,
        CUDA_R_16BF, hd, (long long)n * hd, rprobs, CUDA_R_16BF, n,
        (long long)qlen * n, &beta, rattn, CUDA_R_16BF, hd,
        (long long)qlen * hd, nH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
};

// ------------------------------------------------------------------ load

MinicpmoVisionEncoder::MinicpmoVisionEncoder() { impl_ = new Impl(); }
MinicpmoVisionEncoder::~MinicpmoVisionEncoder() {
  if (impl_) {
    impl_->free_ws();
    void* wp[] = {impl_->patch_w, impl_->patch_b, impl_->pos_emb,
                  impl_->post_w, impl_->post_b,
                  impl_->r_query, impl_->r_kv_w, impl_->r_lnqw, impl_->r_lnqb,
                  impl_->r_lnkw, impl_->r_lnkb, impl_->r_inw, impl_->r_inb,
                  impl_->r_ow, impl_->r_ob, impl_->r_lnpw, impl_->r_lnpb,
                  impl_->r_proj, impl_->r_pos};
    for (void* p : wp) cudaFree(p);
    for (auto& L : impl_->L) {
      void* lp[] = {L.q_w, L.q_b, L.k_w, L.k_b, L.v_w, L.v_b,
                    L.o_w, L.o_b, L.ln1w, L.ln1b,
                    L.ln2w, L.ln2b, L.fc1w, L.fc1b, L.fc2w, L.fc2b};
      for (void* p : lp) cudaFree(p);
    }
    if (impl_->blas) cublasDestroy(impl_->blas);
    delete impl_;
  }
}

bool MinicpmoVisionEncoder::load(const std::string& model_dir, int gpu_id) {
  gpu_id_ = gpu_id;
  try {
    CK_CUDA(cudaSetDevice(gpu_id));
    CK_CUBLAS(cublasCreate(&impl_->blas));
    CK_CUBLAS(cublasSetPointerMode(impl_->blas, CUBLAS_POINTER_MODE_HOST));
    impl_->st =
        std::make_unique<native_common::ShardedSafeTensors>(model_dir);
    auto& st = *impl_->st;

    impl_->patch_w = impl_->upload("vpm.embeddings.patch_embedding.weight");
    impl_->patch_b = impl_->upload("vpm.embeddings.patch_embedding.bias");
    impl_->pos_emb =
        impl_->upload("vpm.embeddings.position_embedding.weight");

    for (int i = 0; i < kVisionLayers; ++i) {
      const std::string p = "vpm.encoder.layers." + std::to_string(i) + ".";
      auto& L = impl_->L[i];
      L.q_w = impl_->upload(p + "self_attn.q_proj.weight");
      L.q_b = impl_->upload(p + "self_attn.q_proj.bias");
      L.k_w = impl_->upload(p + "self_attn.k_proj.weight");
      L.k_b = impl_->upload(p + "self_attn.k_proj.bias");
      L.v_w = impl_->upload(p + "self_attn.v_proj.weight");
      L.v_b = impl_->upload(p + "self_attn.v_proj.bias");
      L.o_w = impl_->upload(p + "self_attn.out_proj.weight");
      L.o_b = impl_->upload(p + "self_attn.out_proj.bias");
      L.ln1w = impl_->upload(p + "layer_norm1.weight");
      L.ln1b = impl_->upload(p + "layer_norm1.bias");
      L.ln2w = impl_->upload(p + "layer_norm2.weight");
      L.ln2b = impl_->upload(p + "layer_norm2.bias");
      L.fc1w = impl_->upload(p + "mlp.fc1.weight");
      L.fc1b = impl_->upload(p + "mlp.fc1.bias");
      L.fc2w = impl_->upload(p + "mlp.fc2.weight");
      L.fc2b = impl_->upload(p + "mlp.fc2.bias");
    }
    impl_->post_w = impl_->upload("vpm.post_layernorm.weight");
    impl_->post_b = impl_->upload("vpm.post_layernorm.bias");

    impl_->r_query = impl_->upload("resampler.query");
    impl_->r_kv_w = impl_->upload("resampler.kv_proj.weight");
    impl_->r_lnqw = impl_->upload("resampler.ln_q.weight");
    impl_->r_lnqb = impl_->upload("resampler.ln_q.bias");
    impl_->r_lnkw = impl_->upload("resampler.ln_kv.weight");
    impl_->r_lnkb = impl_->upload("resampler.ln_kv.bias");
    impl_->r_inw = impl_->upload("resampler.attn.in_proj_weight");
    impl_->r_inb = impl_->upload("resampler.attn.in_proj_bias");
    impl_->r_ow = impl_->upload("resampler.attn.out_proj.weight");
    impl_->r_ob = impl_->upload("resampler.attn.out_proj.bias");
    impl_->r_lnpw = impl_->upload("resampler.ln_post.weight");
    impl_->r_lnpb = impl_->upload("resampler.ln_post.bias");
    impl_->r_proj = impl_->upload("resampler.proj");

    // 2D sincos position table: exact host math -> BF16 device table.
    std::vector<float> tab = resampler_sincos_table(kLlmDim, kPosBuckets);
    float* dtab = nullptr;
    CK_CUDA(cudaMalloc(&dtab, tab.size() * sizeof(float)));
    CK_CUDA(cudaMemcpy(dtab, tab.data(), tab.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
    impl_->r_pos = impl_->dev_alloc<__nv_bfloat16>(tab.size());
    k_cast_f32_bf16<<<(tab.size() + 255) / 256, 256>>>(dtab, impl_->r_pos,
                                                      tab.size());
    CK_CUDA(cudaFree(dtab));
    device_bytes_ = impl_->bytes;
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "MinicpmoVisionEncoder::load failed: %s\n", e.what());
    return false;
  }
}

// ------------------------------------------------------------------ encode

int MinicpmoVisionEncoder::encode_tower_rgb(const uint8_t* rgb_hwc, int src_w,
                                            int src_h,
                                            __nv_bfloat16* d_tower,
                                            __nv_bfloat16* d_out,
                                            cudaStream_t stream) {
  if (!impl_ || !impl_->blas) return -1;
  try {
    CK_CUDA(cudaSetDevice(gpu_id_));
    cudaStream_t s = stream ? stream : (cudaStream_t)0;
    const FrameGeometry g = plan_geometry(src_w, src_h);
    const int N = g.tokens();
    impl_->ensure_ws(N);
    device_bytes_ = impl_->bytes;

    // Exact PIL resize on host, then upload uint8.
    std::vector<uint8_t> rgb =
        resize_pil_bicubic(rgb_hwc, src_w, src_h, g.dst_w, g.dst_h);
    CK_CUDA(cudaMemcpyAsync(impl_->d_u8, rgb.data(), rgb.size(),
                            cudaMemcpyHostToDevice, s));

    // NaViT ids.
    std::vector<int> ids = navit_position_ids(g.grid_h, g.grid_w);
    CK_CUDA(cudaMemcpyAsync(impl_->ids, ids.data(), ids.size() * sizeof(int),
                            cudaMemcpyHostToDevice, s));

    const int H = kVisionDim;
    {
      int threads = 256;
      k_patchify<<<(N + threads - 1) / threads, threads, 0, s>>>(
          impl_->d_u8, g.dst_w, g.dst_h, g.grid_w, g.grid_h, impl_->patch);
    }
    // Patch embedding Conv2d (Wx+b, one BF16 rounding) then position add
    // (a second BF16 rounding), matching SiglipVisionEmbeddings.
    impl_->linear(impl_->x, impl_->patch, impl_->patch_w, impl_->patch_b, N,
                  H, 588, s);
    k_add_pos<<<N, kBlock, 0, s>>>(impl_->x, impl_->pos_emb, impl_->ids, N, H);

    for (int i = 0; i < kVisionLayers; ++i) {
      const auto& L = impl_->L[i];
      k_layernorm<<<N, kBlock, 0, s>>>(impl_->x, L.ln1w, L.ln1b, impl_->a,
                                       N, H, 1e-6f);
      // Separate Q/K/V nn.Linear calls with fused bias epilogue; the split
      // kernel only transposes into head-major layout.
      impl_->linear(impl_->qkv, impl_->a, L.q_w, L.q_b, N, H, H, s);
      k_split_one<<<(N * H + 255) / 256, 256, 0, s>>>(
          impl_->qkv, nullptr, impl_->q, N, H, kVisionHeads, H / kVisionHeads);
      impl_->linear(impl_->qkv, impl_->a, L.k_w, L.k_b, N, H, H, s);
      k_split_one<<<(N * H + 255) / 256, 256, 0, s>>>(
          impl_->qkv, nullptr, impl_->k, N, H, kVisionHeads, H / kVisionHeads);
      impl_->linear(impl_->qkv, impl_->a, L.v_w, L.v_b, N, H, H, s);
      k_split_one<<<(N * H + 255) / 256, 256, 0, s>>>(
          impl_->qkv, nullptr, impl_->v, N, H, kVisionHeads, H / kVisionHeads);
      impl_->self_attention(N, s);
      k_merge<<<(N * H + 255) / 256, 256, 0, s>>>(impl_->ohead, impl_->merged,
                                                 N, kVisionHeads, H / kVisionHeads, H);
      impl_->linear(impl_->a, impl_->merged, L.o_w, L.o_b, N, H, H, s);
      k_add<<<(N * H + 255) / 256, 256, 0, s>>>(impl_->x, impl_->a, N * H);

      k_layernorm<<<N, kBlock, 0, s>>>(impl_->x, L.ln2w, L.ln2b, impl_->b,
                                       N, H, 1e-6f);
      impl_->linear(impl_->fc1, impl_->b, L.fc1w, L.fc1b, N, kVisionInter, H, s);
      k_gelu<<<(N * kVisionInter + 255) / 256, 256, 0, s>>>(
          impl_->fc1, N * kVisionInter);
      impl_->linear(impl_->a, impl_->fc1, L.fc2w, L.fc2b, N, H, kVisionInter, s);
      k_add<<<(N * H + 255) / 256, 256, 0, s>>>(impl_->x, impl_->a, N * H);
    }
    k_layernorm<<<N, kBlock, 0, s>>>(impl_->x, impl_->post_w, impl_->post_b,
                                     impl_->tower, N, H, 1e-6f);
    if (d_tower)
      CK_CUDA(cudaMemcpyAsync(d_tower, impl_->tower,
                              (size_t)N * H * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice, s));

    // ---------------- Resampler ----------------
    const int D = kLlmDim, Q = kQueries;
    impl_->linear(impl_->kvn, impl_->tower, impl_->r_kv_w, nullptr, N, D, H, s);
    k_layernorm<<<N, kBlock, 0, s>>>(impl_->kvn, impl_->r_lnkw,
                                     impl_->r_lnkb, impl_->kvn, N, D, 1e-6f);
    k_kv_pos<<<N, kBlock, 0, s>>>(impl_->kvn, impl_->r_pos, impl_->kpos, N,
                                  g.grid_h, g.grid_w, D);
    k_layernorm<<<Q, kBlock, 0, s>>>(impl_->r_query, impl_->r_lnqw,
                                     impl_->r_lnqb, impl_->rq, Q, D, 1e-6f);

    // Q/K/V projections from the fused in_proj_weight/bias slices.
    impl_->linear(impl_->rqproj, impl_->rq, impl_->r_inw, impl_->r_inb, Q, D, D,
                  s);
    impl_->linear(impl_->rkproj, impl_->kpos, impl_->r_inw + (size_t)D * D,
                  impl_->r_inb + D, N, D, D, s);
    impl_->linear(impl_->rvproj, impl_->kvn,
                  impl_->r_inw + 2ULL * D * D, impl_->r_inb + 2 * D, N, D, D, s);
    k_split_one<<<(Q * D + 255) / 256, 256, 0, s>>>(
        impl_->rqproj, nullptr, impl_->rheadq, Q, D, kResamplerHeads,
        D / kResamplerHeads);
    k_split_one<<<(N * D + 255) / 256, 256, 0, s>>>(
        impl_->rkproj, nullptr, impl_->rheadk, N, D, kResamplerHeads,
        D / kResamplerHeads);
    k_split_one<<<(N * D + 255) / 256, 256, 0, s>>>(
        impl_->rvproj, nullptr, impl_->rheadv, N, D, kResamplerHeads,
        D / kResamplerHeads);

    impl_->cross_attention(Q, N, s);
    k_merge<<<(Q * D + 255) / 256, 256, 0, s>>>(
        impl_->rattn, impl_->rout, Q, kResamplerHeads, D / kResamplerHeads, D);
    impl_->linear(impl_->rqproj, impl_->rout, impl_->r_ow, impl_->r_ob, Q, D, D,
                  s);
    k_layernorm<<<Q, kBlock, 0, s>>>(impl_->rqproj, impl_->r_lnpw,
                                     impl_->r_lnpb, impl_->rout, Q, D, 1e-6f);
    impl_->gemm_ab(d_out, impl_->rout, impl_->r_proj, Q, D, D, s);

    last_n_ = N;
    return N;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "encode failed: %s\n", e.what());
    return -1;
  }
}

int MinicpmoVisionEncoder::encode_rgb_frame(const uint8_t* rgb_hwc, int src_w,
                                            int src_h,
                                            __nv_bfloat16* d_out,
                                            cudaStream_t stream) {
  return encode_tower_rgb(rgb_hwc, src_w, src_h, nullptr, d_out, stream);
}

}  // namespace umminfer::minicpmo
