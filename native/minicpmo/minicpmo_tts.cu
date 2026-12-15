// SPDX-License-Identifier: Apache-2.0
// FP32 CUDA implementation of MinicpmoTtsLm (20L Llama-768 + text/code
// embeddings + weight-norm-folded code head). See minicpmo_tts.hpp.
#include "minicpmo_tts.hpp"

#include "common/safetensors_mmap.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace umminfer::minicpmo {
namespace {

#define MCP_CUDA_CHECK(x)                                                     \
  do {                                                                        \
    cudaError_t _e = (x);                                                     \
    if (_e != cudaSuccess)                                                    \
      throw std::runtime_error(std::string("CUDA error: ") +                 \
                               cudaGetErrorString(_e) + " at " + __FILE__ +   \
                               ":" + std::to_string(__LINE__));              \
  } while (0)
#define MCP_CUBLAS_CHECK(x)                                                   \
  do {                                                                        \
    cublasStatus_t _s = (x);                                                  \
    if (_s != CUBLAS_STATUS_SUCCESS)                                          \
      throw std::runtime_error("cuBLAS error " + std::to_string(_s));         \
  } while (0)

using native_common::ShardedSafetensors;

float bf16_to_f32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::vector<float> load_bf16_host(const ShardedSafetensors& st,
                                  const std::string& key) {
  const auto& ti = st.info(key);
  const uint8_t* p = static_cast<const uint8_t*>(st.tensor_bytes(key));
  size_t n = ti.byte_size / 2;
  std::vector<float> out(n);
  if (ti.dtype == "BF16") {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(h[i]);
  } else if (ti.dtype == "F32") {
    std::memcpy(out.data(), p, n * sizeof(float));
  } else {
    throw std::runtime_error("unsupported dtype " + ti.dtype + " for " + key);
  }
  return out;
}

float* upload_f32(const std::vector<float>& h) {
  float* d = nullptr;
  MCP_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(float)));
  MCP_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
  return d;
}

// y = x @ W^T ; x [M,K] row-major, W [N,K] row-major, y [M,N].
void gemm_nt(cublasHandle_t h, const float* x, const float* w, float* y,
             int M, int N, int K) {
  const float alpha = 1.0f, beta = 0.0f;
  MCP_CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                              w, K, x, K, &beta, y, N));
}

__global__ void add_kernel(const float* a, const float* b, float* c,
                           size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void gather_kernel(const float* table, const int* ids, float* out,
                              int T, int D, int vocab) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  int t = idx / D, d = idx % D;
  int id = ids[t];
  if (id < 0 || id >= vocab) id = 0;
  out[(size_t)t * D + d] = table[(size_t)id * D + d];
}

__global__ void rmsnorm_kernel(const float* x, const float* w, float* y,
                              int n, float eps) {
  int row = blockIdx.x;
  const float* xr = x + (size_t)row * n;
  float* yr = y + (size_t)row * n;
  double acc = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    acc += (double)xr[i] * xr[i];
  __shared__ double s[256];
  int tid = threadIdx.x;
  s[tid] = acc;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (tid < o) s[tid] += s[tid + o];
    __syncthreads();
  }
  float inv = 1.0f / sqrtf((float)(s[0] / n) + eps);
  for (int i = tid; i < n; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out,
                                int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

// RoPE over [T,H,D] interleaved. One thread handles one (t,h,half-pair) and
// writes both members, so there is no read-after-write race.
__global__ void rope_kernel(float* x, const float* cos, const float* sin,
                           int T, int H, int D, int start_pos) {
  int half = D / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * H * half) return;
  int i = idx % half;
  int h = (idx / half) % H;
  int t = idx / (half * H);
  int pos = start_pos + t;
  size_t base = (size_t)t * H * D + h * D;
  float x0 = x[base + i];
  float x1 = x[base + i + half];
  float c = cos[pos * D + i];
  float s = sin[pos * D + i];
  x[base + i] = x0 * c - x1 * s;
  x[base + i + half] = x1 * c + x0 * s;
}

// [T,H,D] -> planar KV cache [H,max_pos,D].
__global__ void write_kv_kernel(const float* k, const float* v, float* kc,
                                float* vc, int T, int H, int D, int start_pos,
                                int max_pos) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * H * D) return;
  int d = idx % D;
  int h = (idx / D) % H;
  int t = idx / (D * H);
  int pos = start_pos + t;
  size_t src = (size_t)t * H * D + h * D + d;
  size_t dst = ((size_t)h * max_pos + pos) * D + d;
  kc[dst] = k[src];
  vc[dst] = v[src];
}

// Scores for one (head h, query qi). q is interleaved [T,H,D]; cache plane is
// contiguous [max_pos,D]. Writes row qi*max_pos+j.
__global__ void attn_scores_kernel(const float* q, const float* kc,
                                   float* scores, int Tq, int H, int D,
                                   int max_pos, int start, int causal,
                                   int kvlen, float scale) {
  int qi = blockIdx.x;
  int j = blockIdx.y * blockDim.x + threadIdx.x;
  int h = blockIdx.z;
  if (qi >= Tq || j >= kvlen) return;
  int end = causal ? (start + qi) : (kvlen - 1);
  float* row = scores + ((size_t)h * Tq + qi) * max_pos;
  if (j > end) { row[j] = -1e30f; return; }
  const float* qr = q + ((size_t)qi * H + h) * D;
  const float* kr = kc + ((size_t)h * max_pos + j) * D;
  float dot = 0.0f;
  for (int d = 0; d < D; ++d) dot += qr[d] * kr[d];
  row[j] = dot * scale;
}

__global__ void softmax_rows_kernel(float* s, int Tq, int H, int max_pos,
                                    int kvlen) {
  int qi = blockIdx.x;
  int h = blockIdx.y;
  if (qi >= Tq) return;
  float* row = s + ((size_t)h * Tq + qi) * max_pos;
  float mx = -1e30f;
  for (int j = 0; j < kvlen; ++j) mx = fmaxf(mx, row[j]);
  double sum = 0.0;
  for (int j = 0; j < kvlen; ++j) { row[j] = expf(row[j] - mx); sum += row[j]; }
  float inv = 1.0f / (float)sum;
  for (int j = 0; j < kvlen; ++j) row[j] *= inv;
}

// p [H,Tq,max_pos], v cache [H,max_pos,D]; writes interleaved out [Tq,H,D].
__global__ void attn_out_kernel(const float* p, const float* vc, float* out,
                                int Tq, int H, int D, int max_pos, int kvlen) {
  int qi = blockIdx.x;
  int h = blockIdx.y;
  int d = blockIdx.z * blockDim.x + threadIdx.x;
  if (qi >= Tq || d >= D) return;
  float acc = 0.0f;
  const float* prow = p + ((size_t)h * Tq + qi) * max_pos;
  const float* vplane = vc + (size_t)h * max_pos * D;
  for (int j = 0; j < kvlen; ++j)
    acc += prow[j] * vplane[(size_t)j * D + d];
  out[((size_t)qi * H + h) * D + d] = acc;
}

}  // namespace

struct MinicpmoTtsLm::Impl {
  ShardedSafetensors* st = nullptr;
  cublasHandle_t cublas = nullptr;
  int dev = 0;

  float *emb_text = nullptr, *emb_code = nullptr, *head_w = nullptr;
  struct Layer {
    float *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
    float *gate = nullptr, *up = nullptr, *down = nullptr;
    float *ln1 = nullptr, *ln2 = nullptr;
  };
  std::vector<Layer> layers;
  float* final_ln = nullptr;
  float *cos_t = nullptr, *sin_t = nullptr;
  float *kc = nullptr, *vc = nullptr;

  float *normed = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
  float *attn = nullptr, *g1 = nullptr, *u1 = nullptr;
  float *scores = nullptr, *out_h = nullptr, *logits = nullptr;
  int ws_T = 0;

  int pos = 0;
  bool prefill_done = false;
  bool have_logits = false;
  std::vector<int> text_pending;
  std::vector<int> codes;
  int last_code = 0;
  std::vector<float> last_logits;

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
    auto fr = [](float* p) { if (p) cudaFree(p); };
    fr(emb_text); fr(emb_code); fr(head_w); fr(final_ln);
    fr(cos_t); fr(sin_t); fr(kc); fr(vc);
    fr(normed); fr(q); fr(k); fr(v); fr(attn); fr(g1); fr(u1);
    fr(scores); fr(out_h); fr(logits);
    for (auto& l : layers) {
      fr(l.q); fr(l.k); fr(l.v); fr(l.o); fr(l.gate); fr(l.up); fr(l.down);
      fr(l.ln1); fr(l.ln2);
    }
    delete st;
  }

  void alloc_workspace(int T) {
    int need = std::max(T, 1);
    if (need <= ws_T) return;
    auto realloc = [&](float*& p, size_t n) {
      if (p) cudaFree(p);
      MCP_CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    };
    realloc(normed, (size_t)need * kTtsHidden);
    realloc(q, (size_t)need * kTtsHidden);
    realloc(k, (size_t)need * kTtsHidden);
    realloc(v, (size_t)need * kTtsHidden);
    realloc(attn, (size_t)need * kTtsHidden);
    realloc(g1, (size_t)need * kTtsInter);
    realloc(u1, (size_t)need * kTtsInter);
    realloc(scores, (size_t)kTtsHeads * need * kTtsMaxPos);
    realloc(out_h, kTtsHidden);
    realloc(logits, kCodeVocab);
    ws_T = need;
  }

  void build_rope_table() {
    // Per-position table for one head (head_dim=64), shared by all heads.
    const int rd = kTtsHeadDim;
    std::vector<float> cos((size_t)kTtsMaxPos * rd);
    std::vector<float> sin((size_t)kTtsMaxPos * rd);
    int half = rd / 2;
    for (int p = 0; p < kTtsMaxPos; ++p) {
      for (int i = 0; i < half; ++i) {
        float inv = std::pow(kTtsRopeTheta, -2.0f * i / rd);
        float a = p * inv;
        cos[p * rd + i] = cos[p * rd + i + half] = std::cos(a);
        sin[p * rd + i] = sin[p * rd + i + half] = std::sin(a);
      }
    }
    MCP_CUDA_CHECK(cudaMalloc(&cos_t, cos.size() * 4));
    MCP_CUDA_CHECK(cudaMalloc(&sin_t, sin.size() * 4));
    MCP_CUDA_CHECK(cudaMemcpy(cos_t, cos.data(), cos.size() * 4,
                             cudaMemcpyHostToDevice));
    MCP_CUDA_CHECK(cudaMemcpy(sin_t, sin.data(), sin.size() * 4,
                             cudaMemcpyHostToDevice));
  }

  void load(const std::string& model_dir, int gpu) {
    MCP_CUDA_CHECK(cudaSetDevice(gpu));
    dev = gpu;
    st = new ShardedSafetensors(model_dir);
    MCP_CUBLAS_CHECK(cublasCreate(&cublas));

    auto up = [&](const std::string& key) {
      return upload_f32(load_bf16_host(*st, key));
    };
    emb_text = up("tts.emb_text.weight");
    emb_code = up("tts.emb_code.0.weight");
    final_ln = up("tts.model.norm.weight");
    {
      std::vector<float> g = load_bf16_host(
          *st, "tts.head_code.0.parametrizations.weight.original0");
      std::vector<float> v = load_bf16_host(
          *st, "tts.head_code.0.parametrizations.weight.original1");
      std::vector<float> w((size_t)kCodeVocab * kTtsHidden);
      fold_weight_norm_f32(g.data(), v.data(), kCodeVocab, kTtsHidden,
                           w.data());
      head_w = upload_f32(w);
    }
    layers.resize(kTtsLayers);
    for (int l = 0; l < kTtsLayers; ++l) {
      std::string b = "tts.model.layers." + std::to_string(l) + ".";
      layers[l].q = up(b + "self_attn.q_proj.weight");
      layers[l].k = up(b + "self_attn.k_proj.weight");
      layers[l].v = up(b + "self_attn.v_proj.weight");
      layers[l].o = up(b + "self_attn.o_proj.weight");
      layers[l].gate = up(b + "mlp.gate_proj.weight");
      layers[l].up = up(b + "mlp.up_proj.weight");
      layers[l].down = up(b + "mlp.down_proj.weight");
      layers[l].ln1 = up(b + "input_layernorm.weight");
      layers[l].ln2 = up(b + "post_attention_layernorm.weight");
    }
    size_t kvsz = (size_t)kTtsLayers * kTtsKvHeads * kTtsMaxPos * kTtsHeadDim;
    MCP_CUDA_CHECK(cudaMalloc(&kc, kvsz * 4));
    MCP_CUDA_CHECK(cudaMalloc(&vc, kvsz * 4));
    MCP_CUDA_CHECK(cudaMemset(kc, 0, kvsz * 4));
    MCP_CUDA_CHECK(cudaMemset(vc, 0, kvsz * 4));
    build_rope_table();
    alloc_workspace(128);
  }

  // x is [T,768] residual stream (device). Updates KV cache; leaves the last
  // token's final-normed hidden in out_h.
  void forward(float* x, int T, int start, bool causal) {
    alloc_workspace(T);
    const int th = 256;
    for (int l = 0; l < kTtsLayers; ++l) {
      rmsnorm_kernel<<<T, th>>>(x, layers[l].ln1, normed, kTtsHidden,
                                kTtsRmsEps);
      gemm_nt(cublas, normed, layers[l].q, q, T, kTtsHidden, kTtsHidden);
      gemm_nt(cublas, normed, layers[l].k, k, T, kTtsHidden, kTtsHidden);
      gemm_nt(cublas, normed, layers[l].v, v, T, kTtsHidden, kTtsHidden);
      rope_kernel<<<(T * kTtsHeads * kTtsHeadDim / 2 + th - 1) / th, th>>>(
          q, cos_t, sin_t, T, kTtsHeads, kTtsHeadDim, start);
      rope_kernel<<<(T * kTtsKvHeads * kTtsHeadDim / 2 + th - 1) / th, th>>>(
          k, cos_t, sin_t, T, kTtsKvHeads, kTtsHeadDim, start);
      {
        int tot = T * kTtsKvHeads * kTtsHeadDim;
        size_t off = (size_t)l * kTtsKvHeads * kTtsMaxPos * kTtsHeadDim;
        write_kv_kernel<<<(tot + th - 1) / th, th>>>(
            k, v, kc + off, vc + off, T, kTtsKvHeads, kTtsHeadDim, start,
            kTtsMaxPos);
      }
      int kvlen = start + T;
      int jblocks = (kvlen + th - 1) / th;
      dim3 sg(T, jblocks, kTtsHeads);
      attn_scores_kernel<<<sg, th>>>(
          q, kc + (size_t)l * kTtsKvHeads * kTtsMaxPos * kTtsHeadDim, scores,
          T, kTtsHeads, kTtsHeadDim, kTtsMaxPos, start, causal ? 1 : 0, kvlen,
          1.0f / sqrtf((float)kTtsHeadDim));
      dim3 sm(T, kTtsHeads);
      softmax_rows_kernel<<<sm, 1>>>(scores, T, kTtsHeads, kTtsMaxPos, kvlen);
      dim3 ao(T, kTtsHeads, (kTtsHeadDim + 31) / 32);
      attn_out_kernel<<<ao, 32>>>(
          scores,
          vc + (size_t)l * kTtsKvHeads * kTtsMaxPos * kTtsHeadDim, attn, T,
          kTtsHeads, kTtsHeadDim, kTtsMaxPos, kvlen);
      gemm_nt(cublas, attn, layers[l].o, normed, T, kTtsHidden, kTtsHidden);
      add_kernel<<<(T * kTtsHidden + th - 1) / th, th>>>(x, normed, x,
                                                         T * kTtsHidden);
      rmsnorm_kernel<<<T, th>>>(x, layers[l].ln2, normed, kTtsHidden,
                                kTtsRmsEps);
      gemm_nt(cublas, normed, layers[l].gate, g1, T, kTtsInter, kTtsHidden);
      gemm_nt(cublas, normed, layers[l].up, u1, T, kTtsInter, kTtsHidden);
      silu_mul_kernel<<<(T * kTtsInter + th - 1) / th, th>>>(g1, u1, g1,
                                                             T * kTtsInter);
      gemm_nt(cublas, g1, layers[l].down, normed, T, kTtsHidden, kTtsInter);
      add_kernel<<<(T * kTtsHidden + th - 1) / th, th>>>(x, normed, x,
                                                         T * kTtsHidden);
    }
    rmsnorm_kernel<<<1, th>>>(x + (size_t)(T - 1) * kTtsHidden, final_ln,
                              out_h, kTtsHidden, kTtsRmsEps);
  }

  void logits_from_hidden() {
    gemm_nt(cublas, out_h, head_w, logits, 1, kCodeVocab, kTtsHidden);
    last_logits.resize(kCodeVocab);
    cudaMemcpy(last_logits.data(), logits, kCodeVocab * sizeof(float),
               cudaMemcpyDeviceToHost);
  }

  int argmax() const {
    int code = 0;
    float best = -1e30f;
    for (int i = 0; i < kCodeVocab; ++i)
      if (last_logits[i] > best) { best = last_logits[i]; code = i; }
    return code;
  }
};

MinicpmoTtsLm::MinicpmoTtsLm() : impl_(new Impl) {}
MinicpmoTtsLm::~MinicpmoTtsLm() = default;

bool MinicpmoTtsLm::load(const std::string& model_dir, int gpu_device,
                        std::string* error) {
  try {
    impl_->load(model_dir, gpu_device);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    std::fprintf(stderr, "[minicpmo_tts] load failed: %s\n", e.what());
    return false;
  }
}

bool MinicpmoTtsLm::loaded() const { return impl_->st != nullptr; }

void MinicpmoTtsLm::reset_turn() {
  Impl& I = *impl_;
  I.pos = 0;
  I.prefill_done = false;
  I.have_logits = false;
  I.text_pending.clear();
  I.codes.clear();
  I.last_logits.clear();
  if (I.kc) {
    size_t kvsz = (size_t)kTtsLayers * kTtsKvHeads * kTtsMaxPos * kTtsHeadDim;
    cudaMemset(I.kc, 0, kvsz * 4);
    cudaMemset(I.vc, 0, kvsz * 4);
  }
}

static float* embed_ids(cublasHandle_t, float* table, const std::vector<int>& ids,
                       int vocab) {
  float* demb = nullptr;
  cudaMalloc(&demb, ids.size() * kTtsHidden * sizeof(float));
  int* did = nullptr;
  cudaMalloc(&did, ids.size() * sizeof(int));
  cudaMemcpy(did, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice);
  int th = 256;
  gather_kernel<<<((int)ids.size() * kTtsHidden + th - 1) / th, th>>>(
      table, did, demb, (int)ids.size(), kTtsHidden, vocab);
  cudaFree(did);
  return demb;
}

void MinicpmoTtsLm::push_text_tokens(const std::vector<int>& ids) {
  Impl& I = *impl_;
  if (I.prefill_done && !ids.empty()) {
    float* demb = embed_ids(I.cublas, I.emb_text, ids, kTextVocab);
    I.forward(demb, (int)ids.size(), I.pos, true);
    I.pos += (int)ids.size();
    cudaFree(demb);
  } else {
    I.text_pending.insert(I.text_pending.end(), ids.begin(), ids.end());
  }
}

std::vector<float> MinicpmoTtsLm::prefill_logits() {
  Impl& I = *impl_;
  if (!I.prefill_done) {
    std::vector<int> prompt = build_tts_prompt(I.text_pending);
    float* demb = embed_ids(I.cublas, I.emb_text, prompt, kTextVocab);
    I.forward(demb, (int)prompt.size(), 0, true);
    I.pos = (int)prompt.size();
    cudaFree(demb);
    I.prefill_done = true;
    I.logits_from_hidden();
    I.have_logits = true;
  }
  return I.last_logits;
}

std::vector<float> MinicpmoTtsLm::decode_code_logits(int code) {
  Impl& I = *impl_;
  if (!I.prefill_done) prefill_logits();
  float* demb = embed_ids(I.cublas, I.emb_code, {code}, kCodeVocab);
  I.forward(demb, 1, I.pos, true);
  I.pos += 1;
  cudaFree(demb);
  I.logits_from_hidden();
  return I.last_logits;
}

std::vector<int> MinicpmoTtsLm::generate_audio_tokens_chunk(int max_tokens) {
  Impl& I = *impl_;
  std::vector<int> out;
  if (max_tokens <= 0) return out;
  if (!I.prefill_done) prefill_logits();
  for (int n = 0; n < max_tokens; ++n) {
    int code;
    if (I.have_logits) {
      code = I.argmax();
      I.have_logits = false;
    } else {
      float* demb = embed_ids(I.cublas, I.emb_code, {I.last_code},
                              kCodeVocab);
      I.forward(demb, 1, I.pos, true);
      I.pos += 1;
      cudaFree(demb);
      I.logits_from_hidden();
      code = I.argmax();
    }
    out.push_back(code);
    I.codes.push_back(code);
    I.last_code = code;
    if (code == kCodeVocab - 1) break;  // 6561 EOS
  }
  return out;
}

int MinicpmoTtsLm::position() const { return impl_->pos; }

}  // namespace umminfer::minicpmo
