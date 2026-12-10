// SPDX-License-Identifier: Apache-2.0
//
// Standalone SM90 parity + benchmark for the NVSwitch TP=2/TP=4 sharded
// register-resident Markov head and the one-shot P2P all-reduce.
//
// Loads the REAL Inkling-2-Mini checkpoint (mtp.safetensors + the main shard
// unembed) on logical devices 0..3 (physical GPUs 2..5 under
// CUDA_VISIBLE_DEVICES). Build:
//   nvcc -std=c++17 -O3 -arch=sm_90a -I src -I /opt/umm-deps/include \
//     test_inkling2_tp_sm90.cu src/inkling2_safetensors.cpp -lcublas \
//     -o test_inkling2_tp_sm90
//
// Usage: ./test_inkling2_tp_sm90 [model_dir] [anchor]
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "inkling2_safetensors.hpp"
#include "inkling2_tp.cuh"

using umminfer::inkling2::SafetensorsFile;
using umminfer::inkling2::StTensor;
using namespace umminfer::tp;

#define CK(x)                                                                 \
  do {                                                                        \
    cudaError_t e__ = (x);                                                    \
    if (e__ != cudaSuccess) {                                                 \
      std::printf("CUDA error %s @%d\n", cudaGetErrorString(e__), __LINE__);  \
      std::exit(2);                                                           \
    }                                                                         \
  } while (0)
#define CB(x)                                                                 \
  do {                                                                        \
    cublasStatus_t s__ = (x);                                                 \
    if (s__ != CUBLAS_STATUS_SUCCESS) {                                       \
      std::printf("cuBLAS error %d @%d\n", (int)s__, __LINE__);               \
      std::exit(2);                                                           \
    }                                                                         \
  } while (0)

namespace {

constexpr int V = 200058;  // kVocabOut of the shipped checkpoint
constexpr int R = 256;
constexpr int H = 2304;
constexpr int DRAFT = 7;
constexpr float CAP = 30.0f;

using bf16 = __nv_bfloat16;

uint64_t lcg_state = 0x123456789abcdef0ULL;
float randn_bf16_scale(float scale) {
  lcg_state ^= lcg_state << 13;
  lcg_state ^= lcg_state >> 7;
  lcg_state ^= lcg_state << 17;
  uint32_t r = (uint32_t)(lcg_state >> 32);
  float u = (r >> 8) * (1.0f / 16777216.0f);
  return (u - 0.5f) * 2.0f * scale;
}

// ---------------------------------------------------------------------------
// TP=1 golden reference: exact eager markov_rnn_step_devid + wfold combine +
// argmax (copied arithmetic from native/inkling2/inkling2_kernels.cu).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ref_warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

__global__ void ref_rnn_step_kernel(
    const bf16* __restrict__ state_in, bf16* __restrict__ state_out,
    const int* __restrict__ d_prev_id, const bf16* __restrict__ markov_w1,
    const bf16* __restrict__ hstep, const bf16* __restrict__ f_rnn,
    const bf16* __restrict__ rnn_w, const bf16* __restrict__ rnn_b,
    bf16* __restrict__ latent_out, int R_, int H_) {
  const int r = blockIdx.x;
  if (r >= R_) return;
  const int prev_id = *d_prev_id;
  const int in_dim = 2 * R_ + 2 * H_;
  const int v_r = R_ >> 3, v_h = H_ >> 3, v_in = in_dim >> 3;
  const uint4* s_v = reinterpret_cast<const uint4*>(state_in);
  const uint4* e_v =
      reinterpret_cast<const uint4*>(markov_w1 + (size_t)prev_id * R_);
  const uint4* h_v = reinterpret_cast<const uint4*>(hstep);
  const uint4* f_v = reinterpret_cast<const uint4*>(f_rnn);
  const uint4* wg =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)r * in_dim);
  const uint4* wc =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)(R_ + r) * in_dim);
  const uint4* wo =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)(2 * R_ + r) * in_dim);
  float ag = 0.f, ac = 0.f, ao = 0.f;
  for (int i = threadIdx.x; i < v_in; i += 128) {
    uint4 vx;
    if (i < v_r) vx = s_v[i];
    else if (i < 2 * v_r) vx = e_v[i - v_r];
    else if (i < 2 * v_r + v_h) vx = h_v[i - 2 * v_r];
    else vx = f_v[i - 2 * v_r - v_h];
    const uint4 vwg = wg[i], vwc = wc[i], vwo = wo[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vwg);
    const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vwc);
    const __nv_bfloat162* bo = reinterpret_cast<const __nv_bfloat162*>(&vwo);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(bx[j]);
      float2 fg = __bfloat1622float2(bg[j]);
      float2 fc = __bfloat1622float2(bc[j]);
      float2 fo = __bfloat1622float2(bo[j]);
      ag += fx.x * fg.x + fx.y * fg.y;
      ac += fx.x * fc.x + fx.y * fc.y;
      ao += fx.x * fo.x + fx.y * fo.y;
    }
  }
  ag = ref_warp_sum(ag);
  ac = ref_warp_sum(ac);
  ao = ref_warp_sum(ao);
  __shared__ float sg[4], sc[4], so[4];
  if ((threadIdx.x & 31) == 0) {
    sg[threadIdx.x >> 5] = ag;
    sc[threadIdx.x >> 5] = ac;
    so[threadIdx.x >> 5] = ao;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float g_raw = sg[0] + sg[1] + sg[2] + sg[3] + __bfloat162float(rnn_b[r]);
    const float c_raw = sc[0] + sc[1] + sc[2] + sc[3] + __bfloat162float(rnn_b[R_ + r]);
    const float o_raw = so[0] + so[1] + so[2] + so[3] + __bfloat162float(rnn_b[2 * R_ + r]);
    const float g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-g_raw))));
    const float kept = __bfloat162float(__float2bfloat16(g * __bfloat162float(state_in[r])));
    const float omg = __bfloat162float(__float2bfloat16(1.0f - g));
    const float cand = __bfloat162float(__float2bfloat16(tanhf(c_raw)));
    const float blend = __bfloat162float(__float2bfloat16(omg * cand));
    state_out[r] = __float2bfloat16(kept + blend);
    latent_out[r] = __float2bfloat16(tanhf(o_raw));
  }
}

__global__ void ref_wfold_kernel(
    const bf16* __restrict__ latent, const bf16* __restrict__ w_fold,
    const bf16* __restrict__ z_base, const bf16* __restrict__ bfold,
    float* __restrict__ logits_out, int R_, int V_, float cap_) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_base = (blockIdx.x * 4 + warp_id) * 4;
  if (v_base >= V_) return;
  const uint4 vx = reinterpret_cast<const uint4*>(latent)[lane];
  const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
  const float2 fx0 = __bfloat1622float2(bx[0]);
  const float2 fx1 = __bfloat1622float2(bx[1]);
  const float2 fx2 = __bfloat1622float2(bx[2]);
  const float2 fx3 = __bfloat1622float2(bx[3]);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int v = v_base + r;
    if (v >= V_) break;
    const uint4 vw =
        reinterpret_cast<const uint4*>(w_fold + (size_t)v * R_)[lane];
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const float2 fw0 = __bfloat1622float2(bw[0]);
    const float2 fw1 = __bfloat1622float2(bw[1]);
    const float2 fw2 = __bfloat1622float2(bw[2]);
    const float2 fw3 = __bfloat1622float2(bw[3]);
    float acc = fx0.x * fw0.x + fx0.y * fw0.y + fx1.x * fw1.x +
                fx1.y * fw1.y + fx2.x * fw2.x + fx2.y * fw2.y +
                fx3.x * fw3.x + fx3.y * fw3.y;
    acc = ref_warp_sum(acc);
    if (lane == 0) {
      const float bias_raw = __bfloat162float(__float2bfloat16(acc));
      const float bias = __bfloat162float(
          __float2bfloat16(__bfloat162float(bfold[v]) + bias_raw));
      const float sum_bf = __bfloat162float(
          __float2bfloat16(__bfloat162float(z_base[v]) + bias));
      logits_out[v] = __bfloat162float(
          __float2bfloat16(cap_ * tanhf(sum_bf / cap_)));
    }
  }
}

__global__ void ref_argmax_s1(const float* __restrict__ logits,
                              float* __restrict__ pv, int* __restrict__ pi,
                              int n) {
  __shared__ float sv[256];
  __shared__ int si[256];
  float bv = -FLT_MAX;
  int bi = 0;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n;
       i += gridDim.x * 256) {
    const float v = logits[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
          (sv[threadIdx.x + s] == sv[threadIdx.x] &&
           si[threadIdx.x + s] < si[threadIdx.x])) {
        sv[threadIdx.x] = sv[threadIdx.x + s];
        si[threadIdx.x] = si[threadIdx.x + s];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) { pv[blockIdx.x] = sv[0]; pi[blockIdx.x] = si[0]; }
}

__global__ void ref_argmax_s2(const float* __restrict__ pv,
                              const int* __restrict__ pi, int* out,
                              int nb) {
  float bv = -FLT_MAX;
  int bi = 0;
  for (int i = threadIdx.x; i < nb; i += blockDim.x) {
    if (pv[i] > bv || (pv[i] == bv && pi[i] < bi)) {
      bv = pv[i]; bi = pi[i];
    }
  }
  // 256 threads, nb <= 256
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
          (sv[threadIdx.x + s] == sv[threadIdx.x] &&
           si[threadIdx.x + s] < si[threadIdx.x])) {
        sv[threadIdx.x] = sv[threadIdx.x + s];
        si[threadIdx.x] = si[threadIdx.x + s];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out = si[0];
}

struct RankData {
  int dev;
  cudaStream_t st;
  bf16 *mw1, *rnn_w, *rnn_b, *bfold, *zbase, *hstep, *frnn;
  // workspaces
  int* ids;
  bf16 *state, *latent;
  float* cta_val;
  int* cta_idx, *bar;
  // allreduce
  bf16 *ar_in, *ar_out;
  float *ar_in_f, *ar_out_f;
};

struct Prepared {
  SafetensorsFile* mtp = nullptr;
  SafetensorsFile* main = nullptr;
  std::vector<RankData> rk;
  bf16* wfold0 = nullptr;  // full fold on device 0 (source for peer copies)
  int ctas = 0;
};

bf16* upload_dev(const SafetensorsFile& f, const std::string& name, int dev) {
  const StTensor& t = f.info(name);
  bf16* d = nullptr;
  CK(cudaSetDevice(dev));
  CK(cudaMalloc(&d, t.byte_size));
  CK(cudaMemcpy(d, f.host_ptr(t), t.byte_size, cudaMemcpyHostToDevice));
  return d;
}

void peer_copy(void* dst, int ddst, const void* src, int dsrc, size_t bytes) {
  CK(cudaMemcpyPeer(dst, ddst, src, dsrc, bytes));
}

// Build all weights on device 0, then fan out copies to every rank.
Prepared prepare(const std::string& model) {
  Prepared p;
  p.mtp = new SafetensorsFile(model + "/mtp.safetensors");
  p.main = new SafetensorsFile(model + "/model-00001-of-00001.safetensors");

  cublasHandle_t cb;
  CK(cudaSetDevice(0));
  CB(cublasCreate(&cb));
  cudaStream_t st0;
  CK(cudaStreamCreate(&st0));
  CB(cublasSetStream(cb, st0));

  bf16* ho_w = upload_dev(*p.mtp, "markov_head.hidden_out.weight", 0);
  bf16* ho_b = upload_dev(*p.mtp, "markov_head.hidden_out.bias", 0);
  bf16* unembed_full = upload_dev(*p.main, "model.llm.unembed.weight", 0);
  bf16* unembed = nullptr;
  CK(cudaMalloc(&unembed, (size_t)V * H * 2));
  CK(cudaMemcpy(unembed, unembed_full, (size_t)V * H * 2,
                cudaMemcpyDeviceToDevice));

  // Pad V up to a multiple of 4: the 4-row warp tile loads all four rows
  // before the per-row bounds check, so tail rows must be addressable.
  const int V4 = (V + 3) & ~3;
  bf16* wfold = nullptr;
  CK(cudaMalloc(&wfold, (size_t)V4 * R * 2));
  bf16* bfold = nullptr;
  CK(cudaMalloc(&bfold, (size_t)V * 2));
  bf16* zbase = nullptr;
  CK(cudaMalloc(&zbase, (size_t)DRAFT * V * 2));
  float alpha = 1.f, beta = 0.f;
  CB(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, V, H, &alpha, ho_w,
                  CUDA_R_16BF, R, unembed, CUDA_R_16BF, H, &beta, wfold,
                  CUDA_R_16BF, R, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CB(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 1, V, H, &alpha, ho_b,
                  CUDA_R_16BF, 1, unembed, CUDA_R_16BF, H, &beta, bfold,
                  CUDA_R_16BF, 1, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));

  std::vector<bf16> hh((size_t)DRAFT * H), ff(H);
  for (auto& x : hh) x = __float2bfloat16(randn_bf16_scale(0.2f));
  for (auto& x : ff) x = __float2bfloat16(randn_bf16_scale(0.15f));
  bf16* hstep = nullptr, *frnn = nullptr;
  CK(cudaMalloc(&hstep, hh.size() * 2));
  CK(cudaMemcpy(hstep, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&frnn, ff.size() * 2));
  CK(cudaMemcpy(frnn, ff.data(), ff.size() * 2, cudaMemcpyHostToDevice));
  CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, V, DRAFT, H, &alpha, unembed,
                  CUDA_R_16BF, H, hstep, CUDA_R_16BF, H, &beta, zbase,
                  CUDA_R_16BF, V, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK(cudaStreamSynchronize(st0));
  p.wfold0 = wfold;

  bf16* mw1 = upload_dev(*p.mtp, "markov_head.markov_w1.weight", 0);
  bf16* rnn_w = upload_dev(*p.mtp, "markov_head.rnn_proj.weight", 0);
  bf16* rnn_b = upload_dev(*p.mtp, "markov_head.rnn_proj.bias", 0);

  p.rk.resize(4);
  for (int r = 0; r < 4; ++r) {
    RankData& d = p.rk[r];
    d.dev = r;
    CK(cudaSetDevice(r));
    CK(cudaStreamCreate(&d.st));
    auto alloc = [&](void** ptr, size_t bytes) {
      CK(cudaMalloc(ptr, bytes));
    };
    alloc((void**)&d.mw1, (size_t)201024 * R * 2);
    alloc((void**)&d.rnn_w, (size_t)768 * 5120 * 2);
    alloc((void**)&d.rnn_b, 768 * 2);
    alloc((void**)&d.bfold, (size_t)V * 2);
    alloc((void**)&d.zbase, (size_t)DRAFT * V * 2);
    alloc((void**)&d.hstep, (size_t)DRAFT * H * 2);
    alloc((void**)&d.frnn, (size_t)H * 2);
    alloc((void**)&d.ids, 8 * sizeof(int));
    alloc((void**)&d.state, 2 * R * 2);
    alloc((void**)&d.latent, R * 2);
    alloc((void**)&d.cta_val, 16384 * sizeof(float));
    alloc((void**)&d.cta_idx, 16384 * sizeof(int));
    alloc((void**)&d.bar, 2 * sizeof(int));
    alloc((void**)&d.ar_in, kArMaxElems * 2);
    alloc((void**)&d.ar_out, kArMaxElems * 2);
    alloc((void**)&d.ar_in_f, kArMaxElems * sizeof(float));
    alloc((void**)&d.ar_out_f, kArMaxElems * sizeof(float));
    CK(cudaMemset(d.bar, 0, 2 * sizeof(int)));

    if (r == 0) {
      d.mw1 = mw1;
      d.rnn_w = rnn_w;
      d.rnn_b = rnn_b;
      d.bfold = bfold;
      d.zbase = zbase;
      d.hstep = hstep;
      d.frnn = frnn;
    } else {
      peer_copy(d.mw1, r, mw1, 0, (size_t)201024 * R * 2);
      peer_copy(d.rnn_w, r, rnn_w, 0, (size_t)768 * 5120 * 2);
      peer_copy(d.rnn_b, r, rnn_b, 0, 768 * 2);
      peer_copy(d.bfold, r, bfold, 0, (size_t)V * 2);
      peer_copy(d.zbase, r, zbase, 0, (size_t)DRAFT * V * 2);
      peer_copy(d.hstep, r, hstep, 0, (size_t)DRAFT * H * 2);
      peer_copy(d.frnn, r, frnn, 0, (size_t)H * 2);
    }
  }
  CK(cudaSetDevice(0));
  cudaFree(ho_w);
  cudaFree(ho_b);
  cudaFree(unembed_full);
  cudaFree(unembed);
  CB(cublasDestroy(cb));
  CK(cudaStreamDestroy(st0));

  int sm = 0;
  CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
  p.ctas = tp_markov_grid(sm);
  std::printf("  H20 SMs=%d Markov pipeline: RNN + fused GEMV-exchange/step\n", sm);
  return p;
}

// Async eager chain. ids[0] must already hold the anchor; state is zeroed here.
void run_eager_chain(const RankData& d, const bf16* wfold_full, float* logits,
                     float* pv, int* pi) {
  CK(cudaMemsetAsync(d.state, 0, 2 * R * 2, d.st));
  for (int j = 0; j < DRAFT; ++j) {
    ref_rnn_step_kernel<<<R, 128, 0, d.st>>>(
        d.state + (j & 1) * R, d.state + ((j + 1) & 1) * R, d.ids + j,
        d.mw1, d.hstep + (size_t)j * H, d.frnn, d.rnn_w, d.rnn_b, d.latent,
        R, H);
    ref_wfold_kernel<<<(V + 15) / 16, 128, 0, d.st>>>(
        d.latent, wfold_full, d.zbase + (size_t)j * V, d.bfold, logits, R, V,
        CAP);
    ref_argmax_s1<<<256, 256, 0, d.st>>>(logits, pv, pi, V);
    ref_argmax_s2<<<1, 256, 0, d.st>>>(pv, pi, d.ids + j + 1, 256);
  }
}

struct SpinBarrier {
  std::atomic<int> n{0};
  std::atomic<unsigned> gen{0};
  void wait(int W) {
    unsigned g = gen.load(std::memory_order_acquire);
    if (n.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
      n.store(0, std::memory_order_release);
      gen.fetch_add(1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) {
      }
    }
  }
};

template <class F>
void run_collective_threads(int W, SpinBarrier& bar, F f) {
  std::vector<std::thread> th;
  for (int r = 0; r < W; ++r)
    th.emplace_back([&, r] { f(r, bar); });
  for (auto& t : th) t.join();
}

int failures = 0;
void check(bool ok, const std::string& msg) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg.c_str());
  if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model =
      argc > 1 ? argv[1] : "/data01/models/Inkling-2-Mini";
  const int cli_anchor = argc > 2 ? std::atoi(argv[2]) : 12345;
  std::printf("== P2-2 NVSwitch TP sharded Markov + P2P allreduce ==\n");
  std::printf("model=%s V=%d R=%d H=%d steps=%d\n", model.c_str(), V, R, H,
              DRAFT);

  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  std::printf("visible devices=%d\n", ndev);
  if (ndev < 4) {
    std::printf("need 4 visible GPUs (CUDA_VISIBLE_DEVICES=2,3,4,5)\n");
    return 2;
  }

  NvSwitchP2pGroup g1, g2, g4;
  g1.init(1);
  g2.init(2);
  g4.init(4);

  Prepared prep = prepare(model);
  std::vector<int> anchors = {1, 100, cli_anchor, 50000, 196997, V - 1};

  // Persistent TP=1 eager argmax scratch (allocated once for timing).
  float* ref_logits = nullptr;
  float* ref_pv = nullptr;
  int* ref_pi = nullptr;
  CK(cudaSetDevice(0));
  CK(cudaMalloc(&ref_logits, V * sizeof(float)));
  CK(cudaMalloc(&ref_pv, 256 * sizeof(float)));
  CK(cudaMalloc(&ref_pi, 256 * sizeof(int)));

  // ---- Golden TP=1 eager ids per anchor -----------------------------------
  std::vector<std::array<int, 8>> golden(anchors.size());
  for (size_t ai = 0; ai < anchors.size(); ++ai) {
    int a = anchors[ai];
    CK(cudaMemcpy(prep.rk[0].ids, &a, sizeof(int), cudaMemcpyHostToDevice));
    run_eager_chain(prep.rk[0], prep.wfold0, ref_logits, ref_pv, ref_pi);
    CK(cudaStreamSynchronize(prep.rk[0].st));
    CK(cudaMemcpy(golden[ai].data(), prep.rk[0].ids, 8 * sizeof(int),
                  cudaMemcpyDeviceToHost));
    std::printf("  golden anchor=%d:", anchors[ai]);
    for (int j = 1; j <= 7; ++j) std::printf(" %d", golden[ai][j]);
    std::printf("\n");
  }

  auto shard_v0 = [](int r, int W) { return r * ((V + W - 1) / W); };
  auto shard_S = [](int r, int W) {
    int S = (V + W - 1) / W;
    return std::max(0, std::min(V - r * S, S));
  };

  struct ShardSet {
    std::vector<bf16*> ptr;
    std::vector<int> v0, S;
  };
  auto make_shards = [&](int W) {
    ShardSet ss;
    ss.ptr.resize(W);
    ss.v0.resize(W);
    ss.S.resize(W);
    for (int r = 0; r < W; ++r) {
      int S = shard_S(r, W);
      int v0 = shard_v0(r, W);
      int S4 = (S + 3) & ~3;  // 4-row tile tail padding
      ss.v0[r] = v0;
      ss.S[r] = S;
      CK(cudaSetDevice(r));
      CK(cudaMalloc(&ss.ptr[r], (size_t)S4 * R * 2));
      if (r == 0) {
        CK(cudaMemcpy(ss.ptr[r], prep.wfold0 + (size_t)v0 * R,
                      (size_t)S * R * 2, cudaMemcpyDeviceToDevice));
      } else {
        peer_copy(ss.ptr[r], r, prep.wfold0 + (size_t)v0 * R, 0,
                  (size_t)S * R * 2);
      }
    }
    return ss;
  };

  int total42_2 = 0, total42_4 = 0;
  for (int W : {1, 2, 4}) {
    NvSwitchP2pGroup* g = W == 1 ? &g1 : W == 2 ? &g2 : &g4;
    ShardSet ss = make_shards(W);
    int tot = 0;
    for (size_t ai = 0; ai < anchors.size(); ++ai) {
      int anchor = anchors[ai];
      std::vector<std::array<int, 8>> out(W);
      for (int r = 0; r < W; ++r) {
        RankData& d = prep.rk[r];
        CK(cudaSetDevice(r));
        int a = anchor;
        CK(cudaMemcpyAsync(d.ids, &a, sizeof(int), cudaMemcpyHostToDevice,
                           d.st));
        launch_sharded_markov_7step_tp(
            *g, r, d.mw1, d.rnn_w, d.rnn_b, ss.ptr[r], d.bfold, d.zbase,
            d.hstep, d.frnn, d.ids, d.state, d.latent, d.cta_val, d.cta_idx,
            d.bar, V, ss.v0[r], ss.S[r], R, H, DRAFT, CAP, prep.ctas, d.st);
      }
      for (int r = 0; r < W; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamSynchronize(prep.rk[r].st));
        CK(cudaMemcpy(out[r].data(), prep.rk[r].ids, 8 * sizeof(int),
                      cudaMemcpyDeviceToHost));
      }
      int match = 0;
      bool all_ranks_same = true;
      for (int j = 1; j <= 7; ++j) {
        bool ok = true;
        for (int r = 0; r < W; ++r)
          if (out[r][j] != golden[ai][j]) ok = false;
        if (ok) ++match;
        for (int r = 1; r < W; ++r)
          if (out[r][j] != out[0][j]) all_ranks_same = false;
      }
      tot += match;
      if (W == 2) total42_2 += match;
      if (W == 4) total42_4 += match;
      if (ai == 0 || match != 7 || W == 4) {
        std::printf("  TP%d anchor=%d ids:", W, anchor);
        for (int j = 1; j <= 7; ++j) std::printf(" %d", out[0][j]);
        std::printf("  (match %d/7%s)\n", match,
                    all_ranks_same ? "" : " RANK-MISMATCH");
      }
      check(match == 7 && all_ranks_same,
            "TP" + std::to_string(W) + " anchor " + std::to_string(anchor) +
                " 7/7 bit-exact ids across ranks");
    }
    std::printf("  TP%d total match: %d/%d\n", W, tot,
                (int)anchors.size() * 7);
    for (int r = 0; r < W; ++r) cudaFree(ss.ptr[r]);
  }
  check(total42_2 == 42, "TP=2 42/42 bit-exact draft ids");
  check(total42_4 == 42, "TP=4 42/42 bit-exact draft ids");

  // ---- all-reduce correctness + latency -----------------------------------
  std::printf("\n[AR] P2P all-reduce\n");
  auto ar_test = [&](int W, int m) {
    const int n = m * H;
    NvSwitchP2pGroup& g = W == 2 ? g2 : g4;
    std::vector<std::vector<float>> href(W, std::vector<float>(n));
    std::vector<std::vector<bf16>> hb(W, std::vector<bf16>(n));
    for (int r = 0; r < W; ++r) {
      for (int i = 0; i < n; ++i) {
        // bounded activations: fp32 sum of W bf16 values stays < 0.2
        uint64_t h = (uint64_t)r * 7919u + (uint64_t)i * 104729u;
        float x = (float)(h % 1000u) / 1000.0f * 0.08f - 0.04f;
        bf16 b = __float2bfloat16(x);
        hb[r][i] = b;
        href[r][i] = __bfloat162float(b);
      }
      CK(cudaSetDevice(r));
      CK(cudaMemcpy(prep.rk[r].ar_in, hb[r].data(), n * 2,
                    cudaMemcpyHostToDevice));
    }
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(r));
      launch_p2p_allreduce_bf16(g, r, prep.rk[r].ar_in, prep.rk[r].ar_out, n,
                                prep.rk[r].st);
    }
    g.sync_all();
    double max_abs = 0, max_exact_round = 0;
    std::vector<bf16> ref_bf(n);
    for (int i = 0; i < n; ++i) {
      float s = 0;
      for (int r = 0; r < W; ++r) s += href[r][i];
      ref_bf[i] = __float2bfloat16(s);
      max_abs = std::max(max_abs,
                         (double)std::fabs(__bfloat162float(ref_bf[i]) - s));
    }
    for (int r = 0; r < W; ++r) {
      std::vector<bf16> ho(n);
      CK(cudaSetDevice(r));
      CK(cudaMemcpy(ho.data(), prep.rk[r].ar_out, n * 2,
                    cudaMemcpyDeviceToHost));
      for (int i = 0; i < n; ++i)
        max_exact_round = std::max(
            max_exact_round, (double)std::abs((int)ho[i] - (int)ref_bf[i]));
    }
    // Latency: device-cycle minimum over tightly aligned rounds. The cycle
    // counter is read inside the kernel, so host launch skew is excluded; the
    // rounds release all ranks from one gate to keep the rendezvous aligned.
    int clk_khz = 0;
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
    unsigned long long* d_clk[4];
    std::vector<unsigned long long> clk_init(W, ~0ULL);
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(r));
      CK(cudaMalloc(&d_clk[r], sizeof(unsigned long long)));
      CK(cudaMemcpy(d_clk[r], &clk_init[r], sizeof(unsigned long long),
                    cudaMemcpyHostToDevice));
    }
    for (int wm = 0; wm < 20; ++wm)
      for (int r = 0; r < W; ++r)
        launch_p2p_allreduce_bf16(g, r, prep.rk[r].ar_in,
                                  prep.rk[r].ar_out, n, prep.rk[r].st);
    g.sync_all();
    const int rounds = 300;
    std::atomic<int> go{0}, done{0};
    std::vector<std::thread> th;
    for (int r = 0; r < W; ++r)
      th.emplace_back([&, r] {
        CK(cudaSetDevice(r));
        for (int it = 0; it < rounds; ++it) {
          while (go.load(std::memory_order_acquire) != it + 1) {
          }
          launch_p2p_allreduce_bf16(g, r, prep.rk[r].ar_in,
                                     prep.rk[r].ar_out, n, prep.rk[r].st,
                                     d_clk[r]);
          CK(cudaStreamSynchronize(prep.rk[r].st));
          done.fetch_add(1, std::memory_order_release);
        }
      });
    for (int it = 0; it < rounds; ++it) {
      done.store(0, std::memory_order_release);
      go.store(it + 1, std::memory_order_release);
      while (done.load(std::memory_order_acquire) < W) {
      }
    }
    for (auto& t : th) t.join();
    std::vector<float> us(W, 0.f);
    float umax = 0.f;
    for (int r = 0; r < W; ++r) {
      unsigned long long cyc = 0;
      CK(cudaSetDevice(r));
      CK(cudaMemcpy(&cyc, d_clk[r], sizeof(unsigned long long),
                    cudaMemcpyDeviceToHost));
      us[r] = cyc * 1000.0f / clk_khz;
      umax = std::max(umax, us[r]);
      cudaFree(d_clk[r]);
    }
    std::printf("  AR TP%d m=%d n=%d: max_abs_vs_fp32=%.3e (bf16-round "
                "exact mismatches=%lld) kernel-latency clock-min max-rank=%.2f "
                "us (per-rank:",
                W, m, n, max_abs, (long long)max_exact_round, umax);
    for (int r = 0; r < W; ++r) std::printf(" %.2f", us[r]);
    std::printf(")\n");
    check(max_abs <= 1e-3,
          "AR TP" + std::to_string(W) + " m=" + std::to_string(m) +
              " max_abs<=1e-3");
    check(max_exact_round == 0.0,
          "AR TP" + std::to_string(W) + " m=" + std::to_string(m) +
              " matches fp32-sum->bf16 rounding exactly");
    check(umax < 10.0f,
          "AR TP" + std::to_string(W) + " m=" + std::to_string(m) +
              " latency < 10us");
  };
  ar_test(2, 1);
  ar_test(2, 8);
  ar_test(4, 1);
  ar_test(4, 8);

  // ---- benchmarks ----------------------------------------------------------
  std::printf("\n[BENCH] 7-step Markov latency (us)\n");
  CK(cudaSetDevice(0));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  auto time_single = [&](int iters, std::function<void()> fn) {
    for (int w = 0; w < 20; ++w) fn();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1000.f / iters;
  };

  // Eager TP=1 chain (the ~450us production baseline).
  CK(cudaMemcpy(prep.rk[0].ids, &cli_anchor, sizeof(int),
                cudaMemcpyHostToDevice));
  float eager_us = time_single(200, [&] {
    run_eager_chain(prep.rk[0], prep.wfold0, ref_logits, ref_pv, ref_pi);
  });
  std::printf("  TP1 eager 14-launch chain : %8.2f us\n", eager_us);

  auto markov_tp_us = [&](int W, NvSwitchP2pGroup& g, int iters) {
    ShardSet ss = make_shards(W);
    for (int r = 0; r < W; ++r) {
      int a = cli_anchor;
      CK(cudaSetDevice(r));
      CK(cudaMemcpy(prep.rk[r].ids, &a, sizeof(int), cudaMemcpyHostToDevice));
    }
    auto launch_all = [&] {
      for (int r = 0; r < W; ++r) {
        RankData& d = prep.rk[r];
        launch_sharded_markov_7step_tp(
            g, r, d.mw1, d.rnn_w, d.rnn_b, ss.ptr[r], d.bfold, d.zbase,
            d.hstep, d.frnn, d.ids, d.state, d.latent, d.cta_val, d.cta_idx,
            d.bar, V, ss.v0[r], ss.S[r], R, H, DRAFT, CAP, prep.ctas, d.st);
      }
    };
    for (int wm = 0; wm < 10; ++wm) launch_all();
    g.sync_all();
    cudaEvent_t es[4], ee[4];
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(r));
      CK(cudaEventCreate(&es[r]));
      CK(cudaEventCreate(&ee[r]));
    }
    // Batch-average per rank over back-to-back launches from aligned worker
    // threads; amortizes launch/thread-scheduling skew.
    std::vector<float> us(W, 0.f);
    std::atomic<int> go{0};
    std::vector<std::thread> th;
    for (int r = 0; r < W; ++r)
      th.emplace_back([&, r] {
        RankData& d = prep.rk[r];
        CK(cudaSetDevice(r));
        while (go.load(std::memory_order_acquire) == 0) {
        }
        CK(cudaEventRecord(es[r], d.st));
        for (int it = 0; it < iters; ++it)
          launch_sharded_markov_7step_tp(
              g, r, d.mw1, d.rnn_w, d.rnn_b, ss.ptr[r], d.bfold, d.zbase,
              d.hstep, d.frnn, d.ids, d.state, d.latent, d.cta_val,
              d.cta_idx, d.bar, V, ss.v0[r], ss.S[r], R, H, DRAFT, CAP,
              prep.ctas, d.st);
        CK(cudaEventRecord(ee[r], d.st));
        CK(cudaEventSynchronize(ee[r]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, es[r], ee[r]));
        us[r] = ms * 1000.f / iters;
      });
    go.store(1, std::memory_order_release);
    for (auto& t : th) t.join();
    for (int r = 0; r < W; ++r) {
      cudaEventDestroy(es[r]);
      cudaEventDestroy(ee[r]);
      cudaFree(ss.ptr[r]);
    }
    return *std::max_element(us.begin(), us.end());
  };

  float tp1_us = markov_tp_us(1, g1, 200);
  float tp2_us = markov_tp_us(2, g2, 200);
  float tp4_us = markov_tp_us(4, g4, 200);

  std::printf("  TP1 sharded kernel (W=1) : %8.2f us\n", tp1_us);
  std::printf("  TP2 sharded kernel       : %8.2f us\n", tp2_us);
  std::printf("  TP4 sharded kernel       : %8.2f us\n", tp4_us);
  std::printf("  speedup vs eager TP1: TP2=%.2fx TP4=%.2fx (gate TP4>=2.5x,"
              " <180us)\n",
              eager_us / tp2_us, eager_us / tp4_us);
  check(tp4_us < 180.0f, "TP4 Markov < 180us");
  check(eager_us / tp4_us >= 2.5f, "TP4 speedup >= 2.5x vs TP1 eager");

  // ---- 50 CUDA-graph replays (hang + drift) -------------------------------
  std::printf("\n[GRAPH] 50 replays\n");
  for (int W : {2, 4}) {
    NvSwitchP2pGroup& g = W == 2 ? g2 : g4;
    ShardSet ss = make_shards(W);
    std::vector<cudaGraph_t> graph(W);
    std::vector<cudaGraphExec_t> gex(W);
    // Warm up all ranks first: the cross-rank exchange would deadlock if one
    // rank synced before its peers were launched.
    for (int wm = 0; wm < 3; ++wm)
      for (int r = 0; r < W; ++r) {
        RankData& d = prep.rk[r];
        launch_sharded_markov_7step_tp(
            g, r, d.mw1, d.rnn_w, d.rnn_b, ss.ptr[r], d.bfold, d.zbase,
            d.hstep, d.frnn, d.ids, d.state, d.latent, d.cta_val, d.cta_idx,
            d.bar, V, ss.v0[r], ss.S[r], R, H, DRAFT, CAP, prep.ctas, d.st);
      }
    g.sync_all();
    for (int r = 0; r < W; ++r) {
      RankData& d = prep.rk[r];
      CK(cudaSetDevice(r));
      int a = cli_anchor;
      CK(cudaMemcpy(d.ids, &a, sizeof(int), cudaMemcpyHostToDevice));
      CK(cudaStreamBeginCapture(d.st, cudaStreamCaptureModeGlobal));
      launch_sharded_markov_7step_tp(
          g, r, d.mw1, d.rnn_w, d.rnn_b, ss.ptr[r], d.bfold, d.zbase,
          d.hstep, d.frnn, d.ids, d.state, d.latent, d.cta_val, d.cta_idx,
          d.bar, V, ss.v0[r], ss.S[r], R, H, DRAFT, CAP, prep.ctas, d.st);
      CK(cudaStreamEndCapture(d.st, &graph[r]));
      CK(cudaGraphInstantiate(&gex[r], graph[r], nullptr, nullptr, 0));
    }
    // 50 back-to-back replays, no host sync between launches.
    SpinBarrier bar;
    run_collective_threads(W, bar, [&](int r, SpinBarrier& b) {
      CK(cudaSetDevice(r));
      b.wait(W);
      for (int k = 0; k < 50; ++k) CK(cudaGraphLaunch(gex[r], prep.rk[r].st));
    });
    g.sync_all();
    std::array<int, 8> final_ids{};
    CK(cudaMemcpy(final_ids.data(), prep.rk[0].ids, 8 * sizeof(int),
                  cudaMemcpyDeviceToHost));
    bool drift = false;
    for (int j = 1; j <= 7; ++j)
      if (final_ids[j] != golden[2][j]) drift = true;  // cli_anchor is idx 2
    check(!drift, "TP" + std::to_string(W) +
                      " 50 back-to-back graph replays: no hang, final ids exact");

    // 50 synced replays with per-replay id comparison.
    int bad = 0;
    for (int k = 0; k < 50; ++k) {
      for (int r = 0; r < W; ++r)
        CK(cudaGraphLaunch(gex[r], prep.rk[r].st));
      g.sync_all();
      std::array<int, 8> ids{};
      CK(cudaMemcpy(ids.data(), prep.rk[0].ids, 8 * sizeof(int),
                    cudaMemcpyDeviceToHost));
      for (int j = 1; j <= 7; ++j)
        if (ids[j] != golden[2][j]) ++bad;
    }
    check(bad == 0, "TP" + std::to_string(W) +
                        " 50 synced graph replays: zero id drift");

    // Graph-replay latency (launch overhead removed): N replays batched.
    {
      cudaEvent_t ge[4], gf[4];
      for (int r = 0; r < W; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaEventCreate(&ge[r]));
        CK(cudaEventCreate(&gf[r]));
      }
      const int GN = 300;
      for (int w = 0; w < 20; ++w)
        for (int r = 0; r < W; ++r) CK(cudaGraphLaunch(gex[r], prep.rk[r].st));
      g.sync_all();
      std::vector<float> gus(W, 0.f);
      for (int r = 0; r < W; ++r) CK(cudaEventRecord(ge[r], prep.rk[r].st));
      for (int it = 0; it < GN; ++it)
        for (int r = 0; r < W; ++r)
          CK(cudaGraphLaunch(gex[r], prep.rk[r].st));
      for (int r = 0; r < W; ++r) CK(cudaEventRecord(gf[r], prep.rk[r].st));
      for (int r = 0; r < W; ++r) {
        CK(cudaEventSynchronize(gf[r]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ge[r], gf[r]));
        gus[r] = ms * 1000.f / GN;
        cudaEventDestroy(ge[r]);
        cudaEventDestroy(gf[r]);
      }
      float gmax = *std::max_element(gus.begin(), gus.end());
      std::printf("  GRAPH TP%d 7-step replay: %.2f us (per-rank:", W, gmax);
      for (int r = 0; r < W; ++r) std::printf(" %.2f", gus[r]);
      std::printf(")\n");
      if (W == 4) {
        check(gmax < 180.0f, "TP4 graph replay < 180us");
        check(eager_us / gmax >= 2.5f,
              "TP4 graph replay speedup >= 2.5x vs eager TP1");
      }
    }
    for (int r = 0; r < W; ++r) {
      cudaGraphExecDestroy(gex[r]);
      cudaGraphDestroy(graph[r]);
      cudaFree(ss.ptr[r]);
    }
  }

  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  g1.destroy();
  g2.destroy();
  g4.destroy();
  delete prep.mtp;
  delete prep.main;

  std::printf("\n== P2-2 %s (hard failures=%d) ==\n",
              failures == 0 ? "ALL GATES PASSED" : "GATE FAILURE",
              failures);
  return failures == 0 ? 0 : 1;
}
