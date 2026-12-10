// SPDX-License-Identifier: Apache-2.0
// SI-6 standalone SM90 parity + CUDA-Graph latency benchmark for the m=8
// Attention-Chain Folding. Build:
//   nvcc -arch=sm_90a -O3 -std=c++17 test_m8_attn_chain_sm90.cu -lcublas -o t
#include "inkling2_m8_attn_chain.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace si6m8;

#define CUDA_CHECK(x)                                                       \
  do {                                                                      \
    cudaError_t e__ = (x);                                                  \
    if (e__ != cudaSuccess) {                                               \
      std::fprintf(stderr, "CUDA fail %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(e__));                                \
      std::exit(2);                                                         \
    }                                                                       \
  } while (0)

#define CUBLAS_CHECK(x)                                                     \
  do {                                                                      \
    cublasStatus_t s__ = (x);                                               \
    if (s__ != CUBLAS_STATUS_SUCCESS) {                                     \
      std::fprintf(stderr, "cublas fail %s:%d status %d\n", __FILE__,       \
                   __LINE__, int(s__));                                     \
      std::exit(2);                                                         \
    }                                                                       \
  } while (0)

// Deterministic host RNG (xorshift32).
struct Rng {
  uint32_t s = 0x12345678u;
  uint32_t next_u32() {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
  }
  float uniform(float lo, float hi) {
    const float u = static_cast<float>(next_u32() >> 8) / 16777216.0f;
    return lo + (hi - lo) * u;
  }
  int irange(int lo, int hi) { return lo + int(next_u32() % uint32_t(hi - lo + 1)); }
};

template <typename T>
static T* dev_alloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

static void fill_bf16(bf16* d, size_t n, Rng& r, float lo, float hi) {
  std::vector<float> h(n);
  for (size_t i = 0; i < n; ++i) h[i] = r.uniform(lo, hi);
  std::vector<bf16> hb(n);
  for (size_t i = 0; i < n; ++i) hb[i] = __float2bfloat16(h[i]);
  CUDA_CHECK(cudaMemcpy(d, hb.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
}

static void fill_u8(uint8_t* d, size_t n, Rng& r, int lo, int hi) {
  std::vector<uint8_t> h(n);
  for (size_t i = 0; i < n; ++i)
    h[i] = static_cast<uint8_t>(r.irange(lo, hi) ^ 0x80);
  CUDA_CHECK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
}

static void fill_f32(float* d, size_t n, Rng& r, float lo, float hi) {
  std::vector<float> h(n);
  for (size_t i = 0; i < n; ++i) h[i] = r.uniform(lo, hi);
  CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

// Read-only weights and inputs shared by both chains.
struct Weights {
  int m = 8;
  int sink_n = kSinkOut;
  int dyn_n = kDynOut;
  bf16 *q_in, *k_in, *v_in;
  uint8_t *wq, *wk, *wv, *wg, *wr, *wo;
  float *sq, *sk, *sv, *sg, *sr, *woscale;
  bf16 *wsink, *kproj, *vproj;
  bf16 *qclip, *relclip;
  bf16 *ksconv, *vsconv, *asconv;
  bf16 *attn_out, *hcur;
  int* dpos;
  int* dpos_arr;

  void init(int m_, int sink_n_, int dyn_n_, uint32_t seed) {
    m = m_; sink_n = sink_n_; dyn_n = dyn_n_;
    Rng r;
    r.s = seed;
    q_in = dev_alloc<bf16>(size_t(m) * kH);
    k_in = dev_alloc<bf16>(size_t(m) * kH);
    v_in = dev_alloc<bf16>(size_t(m) * kH);
    fill_bf16(q_in, size_t(m) * kH, r, -1.f, 1.f);
    fill_bf16(k_in, size_t(m) * kH, r, -1.f, 1.f);
    fill_bf16(v_in, size_t(m) * kH, r, -1.f, 1.f);

    wq = dev_alloc<uint8_t>(size_t(kQWidth) * kH);
    wk = dev_alloc<uint8_t>(size_t(kKVWidth) * kH);
    wv = dev_alloc<uint8_t>(size_t(kKVWidth) * kH);
    wg = dev_alloc<uint8_t>(size_t(kQWidth) * kH);
    wr = dev_alloc<uint8_t>(size_t(kRelWidth) * kH);
    wo = dev_alloc<uint8_t>(size_t(kH) * kQWidth);
    fill_u8(wq, size_t(kQWidth) * kH, r, -48, 48);
    fill_u8(wk, size_t(kKVWidth) * kH, r, -48, 48);
    fill_u8(wv, size_t(kKVWidth) * kH, r, -48, 48);
    fill_u8(wg, size_t(kQWidth) * kH, r, -48, 48);
    fill_u8(wr, size_t(kRelWidth) * kH, r, -48, 48);
    fill_u8(wo, size_t(kH) * kQWidth, r, -48, 48);

    sq = dev_alloc<float>(kQWidth);
    sk = dev_alloc<float>(kKVWidth);
    sv = dev_alloc<float>(kKVWidth);
    sg = dev_alloc<float>(kQWidth);
    sr = dev_alloc<float>(kRelWidth);
    woscale = dev_alloc<float>(kH);
    fill_f32(sq, kQWidth, r, 0.0012f, 0.0022f);
    fill_f32(sk, kKVWidth, r, 0.0012f, 0.0022f);
    fill_f32(sv, kKVWidth, r, 0.0012f, 0.0022f);
    fill_f32(sg, kQWidth, r, 0.0012f, 0.0022f);
    fill_f32(sr, kRelWidth, r, 0.0012f, 0.0022f);
    fill_f32(woscale, kH, r, 0.0010f, 0.0018f);

    wsink = dev_alloc<bf16>(size_t(sink_n) * kH);
    kproj = dev_alloc<bf16>(size_t(dyn_n) * kH);
    vproj = dev_alloc<bf16>(size_t(dyn_n) * kH);
    fill_bf16(wsink, size_t(sink_n) * kH, r, -0.05f, 0.05f);
    fill_bf16(kproj, size_t(dyn_n) * kH, r, -0.05f, 0.05f);
    fill_bf16(vproj, size_t(dyn_n) * kH, r, -0.05f, 0.05f);

    qclip = dev_alloc<bf16>(kQWidth);
    relclip = dev_alloc<bf16>(kRelWidth);
    fill_bf16(qclip, kQWidth, r, 0.85f, 1.15f);
    fill_bf16(relclip, kRelWidth, r, 0.85f, 1.15f);

    // k/v sconv storage is [C,4] in SWA and [4,C] in full; allocate the
    // larger 4*C and fill once per mode (the test refills per combo).
    ksconv = dev_alloc<bf16>(size_t(4) * kKVWidth);
    vsconv = dev_alloc<bf16>(size_t(4) * kKVWidth);
    asconv = dev_alloc<bf16>(size_t(kH) * 4);
    fill_bf16(ksconv, size_t(4) * kKVWidth, r, -0.25f, 0.25f);
    fill_bf16(vsconv, size_t(4) * kKVWidth, r, -0.25f, 0.25f);
    fill_bf16(asconv, size_t(kH) * 4, r, -0.25f, 0.25f);

    attn_out = dev_alloc<bf16>(size_t(m) * kQWidth);
    hcur = dev_alloc<bf16>(size_t(m) * kH);
    fill_bf16(attn_out, size_t(m) * kQWidth, r, -1.f, 1.f);
    fill_bf16(hcur, size_t(m) * kH, r, -1.f, 1.f);

    dpos = dev_alloc<int>(1);
    const int pos = 100000;
    CUDA_CHECK(cudaMemcpy(dpos, &pos, sizeof(int), cudaMemcpyHostToDevice));
    dpos_arr = dev_alloc<int>(m);
    std::vector<int> parr(m);
    for (int i = 0; i < m; ++i) parr[i] = pos + i;  // contiguous: same tau as scalar
    CUDA_CHECK(cudaMemcpy(dpos_arr, parr.data(), m * sizeof(int),
                         cudaMemcpyHostToDevice));
  }

  void free() {
    cudaFree(q_in); cudaFree(k_in); cudaFree(v_in);
    cudaFree(wq); cudaFree(wk); cudaFree(wv); cudaFree(wg); cudaFree(wr);
    cudaFree(wo); cudaFree(sq); cudaFree(sk); cudaFree(sv); cudaFree(sg);
    cudaFree(sr); cudaFree(woscale);
    cudaFree(wsink); cudaFree(kproj); cudaFree(vproj);
    cudaFree(qclip); cudaFree(relclip); cudaFree(ksconv); cudaFree(vsconv);
    cudaFree(asconv); cudaFree(attn_out); cudaFree(hcur); cudaFree(dpos);
    cudaFree(dpos_arr);
  }
};

// Mutable chain buffers.
struct Act {
  int m = 8;
  int sink_n = kSinkOut;
  int dyn_n = kDynOut;
  bf16 *q, *k, *v, *gate, *rel, *sink, *dynk, *dynv;
  bf16 *kconv, *vconv, *sconvout, *o;
  float *ck, *cv, *ca, *cksnap, *cvsnap, *casnap, *res;
  bf16 *bsdst;

  void alloc(int m_, int sink_n_, int dyn_n_) {
    m = m_; sink_n = sink_n_; dyn_n = dyn_n_;
    q = dev_alloc<bf16>(size_t(m) * kQWidth);
    k = dev_alloc<bf16>(size_t(m) * kKVWidth);
    v = dev_alloc<bf16>(size_t(m) * kKVWidth);
    gate = dev_alloc<bf16>(size_t(m) * kQWidth);
    rel = dev_alloc<bf16>(size_t(m) * kRelWidth);
    sink = dev_alloc<bf16>(size_t(m) * sink_n);
    dynk = dev_alloc<bf16>(size_t(m) * dyn_n);
    dynv = dev_alloc<bf16>(size_t(m) * dyn_n);
    kconv = dev_alloc<bf16>(size_t(m) * kKVWidth);
    vconv = dev_alloc<bf16>(size_t(m) * kKVWidth);
    sconvout = dev_alloc<bf16>(size_t(m) * kH);
    o = dev_alloc<bf16>(size_t(m) * kH);
    ck = dev_alloc<float>(size_t(kKVWidth) * 4);
    cv = dev_alloc<float>(size_t(kKVWidth) * 4);
    ca = dev_alloc<float>(size_t(kH) * 4);
    cksnap = dev_alloc<float>(size_t(m) * kKVWidth * 4);
    cvsnap = dev_alloc<float>(size_t(m) * kKVWidth * 4);
    casnap = dev_alloc<float>(size_t(m) * kH * 4);
    res = dev_alloc<float>(size_t(m) * kH);
    bsdst = dev_alloc<bf16>(size_t(m) * kH);
  }

  // Deterministic initial conv state, same for both chains.
  void init_states(uint32_t seed) {
    Rng r; r.s = seed;
    fill_f32(ck, size_t(kKVWidth) * 4, r, -0.08f, 0.08f);
    fill_f32(cv, size_t(kKVWidth) * 4, r, -0.08f, 0.08f);
    fill_f32(ca, size_t(kH) * 4, r, -0.08f, 0.08f);
    CUDA_CHECK(cudaMemset(cksnap, 0, size_t(m) * kKVWidth * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(cvsnap, 0, size_t(m) * kKVWidth * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(casnap, 0, size_t(m) * kH * 4 * sizeof(float)));
  }

  void free() {
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(gate); cudaFree(rel);
    cudaFree(sink); cudaFree(dynk); cudaFree(dynv); cudaFree(kconv);
    cudaFree(vconv); cudaFree(sconvout); cudaFree(o); cudaFree(ck);
    cudaFree(cv); cudaFree(ca); cudaFree(cksnap); cudaFree(cvsnap);
    cudaFree(casnap); cudaFree(res); cudaFree(bsdst);
  }
};

struct Metrics {
  double cos = 1.0;
  float max_abs = 0.f;
  long exact = 0;
  long total = 0;
};

static Metrics compare_bf16(const bf16* a, const bf16* b, size_t n) {
  std::vector<bf16> ha(n), hb(n);
  CUDA_CHECK(cudaMemcpy(ha.data(), a, n * sizeof(bf16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), b, n * sizeof(bf16), cudaMemcpyDeviceToHost));
  double dot = 0, na = 0, nb = 0;
  float mx = 0.f;
  long exact = 0;
  for (size_t i = 0; i < n; ++i) {
    const float fa = __bfloat162float(ha[i]);
    const float fb = __bfloat162float(hb[i]);
    dot += double(fa) * fb;
    na += double(fa) * fa;
    nb += double(fb) * fb;
    float d = fabsf(fa - fb);
    if (d > mx) mx = d;
    if (reinterpret_cast<const uint16_t&>(ha[i]) ==
        reinterpret_cast<const uint16_t&>(hb[i]))
      ++exact;
  }
  Metrics mt;
  mt.cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
  mt.max_abs = mx;
  mt.exact = exact;
  mt.total = long(n);
  return mt;
}

static Metrics compare_f32(const float* a, const float* b, size_t n) {
  std::vector<float> ha(n), hb(n);
  CUDA_CHECK(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
  double dot = 0, na = 0, nb = 0;
  float mx = 0.f;
  long exact = 0;
  for (size_t i = 0; i < n; ++i) {
    dot += double(ha[i]) * hb[i];
    na += double(ha[i]) * ha[i];
    nb += double(hb[i]) * hb[i];
    float d = fabsf(ha[i] - hb[i]);
    if (d > mx) mx = d;
    if (ha[i] == hb[i]) ++exact;
  }
  Metrics mt;
  mt.cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
  mt.max_abs = mx;
  mt.exact = exact;
  mt.total = long(n);
  return mt;
}

static void cublas_linear_bf16(cublasHandle_t h, cudaStream_t st,
                                const bf16* x, const bf16* w, bf16* out,
                                int m, int in_n, int out_n) {
  CUBLAS_CHECK(cublasSetStream(h, st));
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N, out_n, m, in_n, &alpha, w, CUDA_R_16BF,
      in_n, x, CUDA_R_16BF, in_n, &beta, out, CUDA_R_16BF, out_n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Unfused production m=8 sequence (the 15-launch baseline). Returns the
// number of kernel/memcpy launches issued. When use_ref_small is true the
// three tiny BF16 projections use the same reference dot kernel as the F1
// tail (bit-exact fusion parity); otherwise they use cuBLAS like production.
static int run_baseline(const Weights& W, Act& A, bool full, bool boundary,
                        cublasHandle_t cb, cudaStream_t st,
                        bool use_ref_small, bool pos_scalar = true) {
  const int m = W.m;
  int launches = 0;
  auto small_linear = [&](const bf16* x, const bf16* w, bf16* out,
                          int out_n) {
    if (use_ref_small) {
      ref_bf16_linear_m8_kernel<8><<<out_n, 128, 0, st>>>(x, w, out, out_n);
    } else {
      cublas_linear_bf16(cb, st, x, w, out, m, kH, out_n);
    }
    ++launches;
  };
  launch_qkv_gate_rel_fp8_m8<8>(W.q_in, W.k_in, W.v_in, W.wq, W.sq, W.wk,
                                 W.sk, W.wv, W.sv, W.wg, W.sg, W.wr, W.sr,
                                 A.q, A.k, A.v, A.gate, A.rel, st);
  ++launches;
  // Q clip (+ logscale when full).
  ref_scaled_l2_clip<<<dim3(m, kQHeads), 128, 0, st>>>(
      A.q, W.qclip, A.q, kQHeads, kHeadDim, kQkClip);
  ++launches;
  if (full) {
    if (pos_scalar)
      ref_log_scale_devpos<<<dim3(m, kQHeads), 128, 0, st>>>(
          A.q, A.q, W.dpos, kQHeads, kHeadDim, kLogAlpha, kLogFloor);
    else
      ref_log_scale_array<<<dim3(m, kQHeads), 128, 0, st>>>(
          A.q, A.q, W.dpos_arr, kQHeads, kHeadDim, kLogAlpha, kLogFloor);
    ++launches;
  }
  // K projection post-op.
  if (full) {
    small_linear(W.k_in, W.kproj, A.dynk, W.dyn_n);
    ref_dynamic_sconv4<<<4, 256, 0, st>>>(A.k, A.dynk, W.ksconv, A.ck,
                                          A.kconv, m, kKVHeads, kHeadDim,
                                          W.dyn_n, A.cksnap);
  } else {
    ref_static_sconv4<<<4, 256, 0, st>>>(A.k, W.ksconv, A.ck, A.kconv, m,
                                         kKVWidth, A.cksnap);
  }
  ++launches;
  ref_l2_clip<<<dim3(m, kKVHeads), 128, 0, st>>>(A.kconv, A.kconv, kKVHeads,
                                                 kHeadDim, kQkClip);
  ++launches;
  // V projection post-op.
  if (full) {
    small_linear(W.v_in, W.vproj, A.dynv, W.dyn_n);
    ref_dynamic_sconv4<<<4, 256, 0, st>>>(A.v, A.dynv, W.vsconv, A.cv,
                                          A.vconv, m, kKVHeads, kHeadDim,
                                          W.dyn_n, A.cvsnap);
  } else {
    ref_static_sconv4<<<4, 256, 0, st>>>(A.v, W.vsconv, A.cv, A.vconv, m,
                                         kKVWidth, A.cvsnap);
  }
  ++launches;
  ref_head_rmsnorm<<<m * kKVHeads, 128, 0, st>>>(A.vconv, A.vconv, kHeadDim,
                                                 kEps);
  ++launches;
  // Rel clip (+ logscale when full).
  ref_scaled_l2_clip<<<dim3(m, kQHeads), 32, 0, st>>>(
      A.rel, W.relclip, A.rel, kQHeads, kRelDim, kRelClip);
  ++launches;
  if (full) {
    if (pos_scalar)
      ref_log_scale_devpos<<<dim3(m, kQHeads), 32, 0, st>>>(
          A.rel, A.rel, W.dpos, kQHeads, kRelDim, kLogAlpha, kLogFloor);
    else
      ref_log_scale_array<<<dim3(m, kQHeads), 32, 0, st>>>(
          A.rel, A.rel, W.dpos_arr, kQHeads, kRelDim, kLogAlpha, kLogFloor);
    ++launches;
  }
  // Sink projection (cublas in production, shared reference kernel in parity).
  small_linear(W.q_in, W.wsink, A.sink, W.sink_n);
  // Wo W8A16 GEMM.
  wo_fp8_m_kernel<8><<<(kH + 15) / 16, 256, 0, st>>>(
      W.attn_out, W.wo, W.woscale, A.o, kQWidth, kH);
  ++launches;
  // attn short conv.
  ref_static_sconv4<<<(kH + 255) / 256, 256, 0, st>>>(
      A.o, W.asconv, A.ca, A.sconvout, m, kH, A.casnap);
  ++launches;
  // Residual / boundary.
  const int total_h = m * kH;
  const int blocks = (total_h + 255) / 256;
  if (boundary) {
    ref_bf16_to_f32<<<blocks, 256, 0, st>>>(A.sconvout, A.res, total_h);
    ++launches;
    CUDA_CHECK(cudaMemcpyAsync(A.bsdst, W.hcur, size_t(m) * kH * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, st));
    ++launches;
  } else {
    ref_add_bf16_to_f32<<<blocks, 256, 0, st>>>(W.hcur, A.sconvout, A.res,
                                                total_h);
    ++launches;
  }
  return launches;
}

// Fused 3-launch chain.
static int run_fused(const Weights& W, Act& A, bool full, bool boundary,
                     cudaStream_t st, bool pos_scalar = true) {
  launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8(
      W.q_in, W.k_in, W.v_in, W.wq, W.sq, W.wk, W.sk, W.wv, W.sv, W.wg,
      W.sg, W.wr, W.sr, W.wsink, W.kproj, W.vproj, A.q, A.k, A.v, A.gate,
      A.rel, A.sink, A.dynk, A.dynv, W.m, full, W.sink_n, W.dyn_n, st);
  launch_fused_qkv_rel_post_sconv_m8<8>(
      A.q, W.qclip, A.k, W.ksconv, A.dynk, A.ck, A.cksnap, A.kconv, A.v,
      W.vsconv, A.dynv, A.cv, A.cvsnap, A.vconv, A.rel, W.relclip,
      pos_scalar ? W.dpos : W.dpos_arr, pos_scalar, W.dyn_n, full, st);
  launch_fused_wo_sconv_res_fp8_m8(
      W.attn_out, W.wo, W.woscale, W.asconv, A.ca, A.casnap, W.hcur, A.res,
      A.sconvout, boundary ? A.bsdst : nullptr, A.o, W.m, st);
  return 3;
}

// Independent production-backend equivalence sweep: the F1 folded BF16
// projections vs cuBLAS across several weight seeds on the real geometry.
// Gates the cosine bar; reports absolute ULP-level difference.
static int cublas_equiv_sweep(cublasHandle_t cb, cudaStream_t st) {
  int bad = 0;
  const uint32_t seeds[4] = {0x9001u, 0x9002u, 0x9003u, 0x9004u};
  for (uint32_t seed : seeds) {
    Weights W;
    W.init(8, kSinkOut, kDynOut, seed);
    Act F, C;
    F.alloc(8, kSinkOut, kDynOut);
    C.alloc(8, kSinkOut, kDynOut);
    F.init_states(seed);
    C.init_states(seed);
    launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8(
        W.q_in, W.k_in, W.v_in, W.wq, W.sq, W.wk, W.sk, W.wv, W.sv, W.wg,
        W.sg, W.wr, W.sr, W.wsink, W.kproj, W.vproj, F.q, F.k, F.v, F.gate,
        F.rel, F.sink, F.dynk, F.dynv, 8, true, kSinkOut, kDynOut, st);
    cublas_linear_bf16(cb, st, W.q_in, W.wsink, C.sink, 8, kH, kSinkOut);
    cublas_linear_bf16(cb, st, W.k_in, W.kproj, C.dynk, 8, kH, kDynOut);
    cublas_linear_bf16(cb, st, W.v_in, W.vproj, C.dynv, 8, kH, kDynOut);
    CUDA_CHECK(cudaStreamSynchronize(st));
    Metrics ms = compare_bf16(C.sink, F.sink, size_t(8) * kSinkOut);
    Metrics mk = compare_bf16(C.dynk, F.dynk, size_t(8) * kDynOut);
    Metrics mv = compare_bf16(C.dynv, F.dynv, size_t(8) * kDynOut);
    const bool ok = ms.cos >= 0.99998 && mk.cos >= 0.99998 &&
                    mv.cos >= 0.99998 && ms.max_abs <= 1e-2f &&
                    mk.max_abs <= 1e-2f && mv.max_abs <= 1e-2f;
    std::printf("  cublas sweep seed=%04x sink cos=%.8f ma=%.2e | dynk "
                "cos=%.8f ma=%.2e | dynv cos=%.8f ma=%.2e %s\n",
                seed & 0xffffu, ms.cos, ms.max_abs, mk.cos, mk.max_abs,
                mv.cos, mv.max_abs, ok ? "OK" : "FAIL");
    if (!ok) ++bad;
    W.free();
    F.free();
    C.free();
  }
  return bad;
}

struct VerifyResult {
  bool ok = true;
  double worst_cos = 1.0;
  float worst_maxabs = 0.f;
  long state_mismatch = 0;
  long snap_mismatch = 0;
};

static VerifyResult verify_chain(const Weights& W, const Act& B, const Act& F,
                                 bool full, bool boundary, bool verbose) {
  VerifyResult vr;
  const int m = W.m;
  auto check_bf = [&](const char* name, const bf16* a, const bf16* b,
                     size_t n) {
    Metrics mt = compare_bf16(a, b, n);
    if (mt.cos < vr.worst_cos) vr.worst_cos = mt.cos;
    if (mt.max_abs > vr.worst_maxabs) vr.worst_maxabs = mt.max_abs;
    bool pass = (mt.cos >= 0.99998) && (mt.max_abs <= 1e-2f);
    if (!pass) vr.ok = false;
    if (verbose)
      std::printf("    %-10s cos=%.8f maxabs=%.3e exact=%ld/%ld %s\n", name,
                  mt.cos, mt.max_abs, mt.exact, mt.total,
                  pass ? "OK" : "FAIL");
  };
  auto check_f32_exact = [&](const char* name, const float* a, const float* b,
                             size_t n) {
    Metrics mt = compare_f32(a, b, n);
    bool exact = (mt.exact == mt.total);
    if (!exact) {
      vr.ok = false;
      if (std::strstr(name, "snap")) vr.snap_mismatch += mt.total - mt.exact;
      else vr.state_mismatch += mt.total - mt.exact;
    }
    if (verbose)
      std::printf("    %-10s exact=%ld/%ld maxabs=%.3e %s\n", name, mt.exact,
                  mt.total, mt.max_abs, exact ? "EXACT" : "DIFF");
  };

  check_bf("q", B.q, F.q, size_t(m) * kQWidth);
  check_bf("k", B.k, F.k, size_t(m) * kKVWidth);
  check_bf("v", B.v, F.v, size_t(m) * kKVWidth);
  check_bf("gate", B.gate, F.gate, size_t(m) * kQWidth);
  check_bf("rel", B.rel, F.rel, size_t(m) * kRelWidth);
  check_bf("sink", B.sink, F.sink, size_t(m) * W.sink_n);
  if (full) {
    check_bf("dynk", B.dynk, F.dynk, size_t(m) * W.dyn_n);
    check_bf("dynv", B.dynv, F.dynv, size_t(m) * W.dyn_n);
  }
  check_bf("kconv", B.kconv, F.kconv, size_t(m) * kKVWidth);
  check_bf("vconv", B.vconv, F.vconv, size_t(m) * kKVWidth);
  check_bf("wo", B.o, F.o, size_t(m) * kH);
  check_bf("sconv", B.sconvout, F.sconvout, size_t(m) * kH);
  // residual is fp32; compare with the same thresholds via float metrics.
  {
    Metrics mt = compare_f32(B.res, F.res, size_t(m) * kH);
    if (mt.cos < vr.worst_cos) vr.worst_cos = mt.cos;
    if (mt.max_abs > vr.worst_maxabs) vr.worst_maxabs = mt.max_abs;
    if (mt.cos < 0.99998 || mt.max_abs > 1e-2f) vr.ok = false;
    if (verbose)
      std::printf("    %-10s cos=%.8f maxabs=%.3e exact=%ld/%ld\n", "res",
                  mt.cos, mt.max_abs, mt.exact, mt.total);
  }
  if (boundary) check_bf("bsdst", B.bsdst, F.bsdst, size_t(m) * kH);

  check_f32_exact("ck", B.ck, F.ck, size_t(kKVWidth) * 4);
  check_f32_exact("cv", B.cv, F.cv, size_t(kKVWidth) * 4);
  check_f32_exact("ca", B.ca, F.ca, size_t(kH) * 4);
  check_f32_exact("cksnap", B.cksnap, F.cksnap, size_t(m) * kKVWidth * 4);
  check_f32_exact("cvsnap", B.cvsnap, F.cvsnap, size_t(m) * kKVWidth * 4);
  check_f32_exact("casnap", B.casnap, F.casnap, size_t(m) * kH * 4);
  return vr;
}

static float time_replay(cudaGraphExec_t ex, cudaStream_t st, int iters) {
  for (int i = 0; i < 20; ++i) CUDA_CHECK(cudaGraphLaunch(ex, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ex, st));
  CUDA_CHECK(cudaEventRecord(e1, st));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms * 1000.f / float(iters);  // us per replay
}

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  cublasHandle_t cb;
  CUBLAS_CHECK(cublasCreate(&cb));
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));

  const int m = 8;
  int failures = 0;

  struct Geo { int sink_n, dyn_n; const char* tag; };
  Geo geos[2] = {{kSinkOut, kDynOut, "engine(24/32)"}, {30, 40, "spec(30/40)"}};

  for (int gi = 0; gi < 2; ++gi) {
    const int sink_n = geos[gi].sink_n;
    const int dyn_n = geos[gi].dyn_n;
    std::printf("\n=== geometry %s sink=%d dyn=%d m=%d ===\n", geos[gi].tag,
                sink_n, dyn_n, m);
    Weights W;
    W.init(m, sink_n, dyn_n, 0x516A7A01u);
    Act AB, AF, AC;
    AB.alloc(m, sink_n, dyn_n);
    AF.alloc(m, sink_n, dyn_n);
    AC.alloc(m, sink_n, dyn_n);

    for (int full_i = 0; full_i < 2; ++full_i) {
      const bool full = full_i == 1;
      for (int bnd_i = 0; bnd_i < 2; ++bnd_i) {
        const bool boundary = bnd_i == 1;
        AB.init_states(0x1000 + full_i * 17 + bnd_i * 31);
        AF.init_states(0x1000 + full_i * 17 + bnd_i * 31);
        AC.init_states(0x1000 + full_i * 17 + bnd_i * 31);
        std::printf("\n--- is_full=%d is_boundary=%d ---\n", int(full),
                    int(boundary));
        int nb = run_baseline(W, AB, full, boundary, cb, st, true);
        int nf = run_fused(W, AF, full, boundary, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::printf("launches: baseline=%d fused=%d\n", nb, nf);
        VerifyResult vr = verify_chain(W, AB, AF, full, boundary, true);
        if (!vr.ok) {
          ++failures;
          std::printf("PARITY FAIL\n");
        } else {
          std::printf("PARITY PASS worst_cos=%.8f worst_maxabs=%.3e "
                      "state_mm=%ld snap_mm=%ld\n",
                      vr.worst_cos, vr.worst_maxabs, vr.state_mismatch,
                      vr.snap_mismatch);
        }
        // Independent cuBLAS cross-check of the folded small projections.
        cublas_linear_bf16(cb, st, W.q_in, W.wsink, AC.sink, m, kH, W.sink_n);
        if (full) {
          cublas_linear_bf16(cb, st, W.k_in, W.kproj, AC.dynk, m, kH,
                             W.dyn_n);
          cublas_linear_bf16(cb, st, W.v_in, W.vproj, AC.dynv, m, kH,
                             W.dyn_n);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        {
          Metrics ms = compare_bf16(AC.sink, AF.sink, size_t(m) * W.sink_n);
          std::printf("  cublas cross sink  cos=%.8f maxabs=%.3e\n", ms.cos,
                      ms.max_abs);
          if (full) {
            Metrics mk = compare_bf16(AC.dynk, AF.dynk, size_t(m) * W.dyn_n);
            Metrics mv = compare_bf16(AC.dynv, AF.dynv, size_t(m) * W.dyn_n);
            std::printf("  cublas cross dynk cos=%.8f maxabs=%.3e | dynv "
                        "cos=%.8f maxabs=%.3e\n",
                        mk.cos, mk.max_abs, mv.cos, mv.max_abs);
          }
        }
      }
    }

    // Position-array mode (production d_pos_ path) on the real geometry.
    if (gi == 0) {
      AB.init_states(0x3A01u);
      AF.init_states(0x3A01u);
      run_baseline(W, AB, /*full=*/true, /*boundary=*/false, cb, st,
                   /*use_ref_small=*/true, /*pos_scalar=*/false);
      run_fused(W, AF, true, false, st, /*pos_scalar=*/false);
      CUDA_CHECK(cudaStreamSynchronize(st));
      VerifyResult va = verify_chain(W, AB, AF, true, false, true);
      std::printf("position-array mode: %s\n",
                  va.ok ? "PARITY PASS" : "PARITY FAIL");
      if (!va.ok) ++failures;

      std::printf("cuBLAS equivalence sweep (real geometry):\n");
      failures += cublas_equiv_sweep(cb, st);
    }

    if (gi == 0) {
      // 50 consecutive graph replays + latency for all 4 combos on the real
      // geometry.
      for (int full_i = 0; full_i < 2; ++full_i) {
        const bool full = full_i == 1;
        for (int bnd_i = 0; bnd_i < 2; ++bnd_i) {
          const bool boundary = bnd_i == 1;
          AB.init_states(0x2000 + full_i * 13 + bnd_i * 29);
          AF.init_states(0x2000 + full_i * 13 + bnd_i * 29);
          AC.init_states(0x2000 + full_i * 13 + bnd_i * 29);
          cudaGraph_t gbr = nullptr, gbc = nullptr, gf = nullptr;
          cudaGraphExec_t ebr = nullptr, ebc = nullptr, ef = nullptr;
          // Bit-exact parity baseline (shared reference BF16 dot).
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          run_baseline(W, AB, full, boundary, cb, st, true);
          CUDA_CHECK(cudaStreamEndCapture(st, &gbr));
          CUDA_CHECK(cudaGraphInstantiate(&ebr, gbr, nullptr, nullptr, 0));
          // Production-faithful cuBLAS baseline (timing).
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          run_baseline(W, AC, full, boundary, cb, st, false);
          CUDA_CHECK(cudaStreamEndCapture(st, &gbc));
          CUDA_CHECK(cudaGraphInstantiate(&ebc, gbc, nullptr, nullptr, 0));
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          run_fused(W, AF, full, boundary, st);
          CUDA_CHECK(cudaStreamEndCapture(st, &gf));
          CUDA_CHECK(cudaGraphInstantiate(&ef, gf, nullptr, nullptr, 0));
          // Reset states before the replay loop.
          AB.init_states(0x2000 + full_i * 13 + bnd_i * 29);
          AF.init_states(0x2000 + full_i * 13 + bnd_i * 29);

          bool replay_ok = true;
          for (int rep = 0; rep < 50; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(ebr, st));
            CUDA_CHECK(cudaGraphLaunch(ef, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            VerifyResult vr = verify_chain(W, AB, AF, full, boundary, false);
            if (!vr.ok) {
              replay_ok = false;
              std::printf("  replay %d parity FAIL cos=%.8f maxabs=%.3e "
                          "state_mm=%ld snap_mm=%ld\n",
                          rep, vr.worst_cos, vr.worst_maxabs,
                          vr.state_mismatch, vr.snap_mismatch);
              break;
            }
          }
          std::printf("50 graph replays (full=%d bnd=%d): %s\n", int(full),
                      int(boundary), replay_ok ? "ALL PARITY PASS" : "FAIL");
          if (!replay_ok) ++failures;

          const float us_b = time_replay(ebc, st, 300);
          const float us_f = time_replay(ef, st, 300);
          std::printf("LATENCY full=%d boundary=%d: baseline %.2f us/layer "
                      "(%.3f ms/step x48) | fused %.2f us/layer (%.3f ms/step) "
                      "| speedup %.2fx\n",
                      int(full), int(boundary), us_b, us_b * 48.f / 1000.f,
                      us_f, us_f * 48.f / 1000.f, us_b / us_f);

          CUDA_CHECK(cudaGraphExecDestroy(ebr));
          CUDA_CHECK(cudaGraphExecDestroy(ebc));
          CUDA_CHECK(cudaGraphExecDestroy(ef));
          CUDA_CHECK(cudaGraphDestroy(gbr));
          CUDA_CHECK(cudaGraphDestroy(gbc));
          CUDA_CHECK(cudaGraphDestroy(gf));
        }
      }
    }

    W.free();
    AB.free();
    AF.free();
    AC.free();
  }

  CUBLAS_CHECK(cublasDestroy(cb));
  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("\n%s (failures=%d)\n", failures ? "TEST FAILED" : "ALL TESTS PASSED",
              failures);
  return failures ? 1 : 0;
}

