// SPDX-License-Identifier: Apache-2.0
#include "device.hpp"

#include "kernels.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace umminfer::h3 {

namespace {

constexpr size_t kLtWorkspaceBytes = 64ull * 1024ull * 1024ull;
constexpr int kMaxHeuristicAlgos = 32;

struct AlgoKey {
  int kind;  // 0=bf16, 1=f32, 2=fp8, 3=bmm_qk, 4=bmm_pv
  int m, n, k, batch;
  bool operator==(const AlgoKey& o) const {
    return kind == o.kind && m == o.m && n == o.n && k == o.k &&
           batch == o.batch;
  }
};

struct AlgoKeyHash {
  size_t operator()(const AlgoKey& a) const noexcept {
    size_t h = static_cast<size_t>(a.kind);
    h = h * 1315423911u ^ static_cast<size_t>(a.m);
    h = h * 1315423911u ^ static_cast<size_t>(a.n);
    h = h * 1315423911u ^ static_cast<size_t>(a.k);
    h = h * 1315423911u ^ static_cast<size_t>(a.batch);
    return h;
  }
};

struct AlgoEntry {
  bool valid = false;
  cublasLtMatmulAlgo_t algo{};
};

using AlgoMap = std::unordered_map<AlgoKey, AlgoEntry, AlgoKeyHash>;

struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
  void destroy() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (d) cublasLtMatrixLayoutDestroy(d);
  }
};

void check_status(cublasStatus_t st, const char* what, int m, int n, int k) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "cublasLt %s fail m=%d n=%d k=%d status=%d(%s)\n",
                 what, m, n, k, static_cast<int>(st),
                 cublasGetStatusString(st));
    throw std::runtime_error(std::string("cublasLt ") + what + " failed");
  }
}

const cublasLtMatmulAlgo_t* lookup_or_query_algo(
    H3Runtime& rt, const AlgoKey& key, cublasLtMatmulDesc_t op,
    cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
    cublasLtMatrixLayout_t lc, cublasLtMatrixLayout_t ld,
    const void* a_ptr = nullptr, const void* b_ptr = nullptr,
    void* c_ptr = nullptr, bool autotune = false) {
  auto* cache = static_cast<AlgoMap*>(rt.algo_cache);
  auto it = cache->find(key);
  if (it != cache->end()) {
    return it->second.valid ? &it->second.algo : nullptr;
  }
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &rt.lt_workspace_bytes,
      sizeof(rt.lt_workspace_bytes));
  cublasLtMatmulHeuristicResult_t results[kMaxHeuristicAlgos];
  int returned = 0;
  const int req = autotune ? kMaxHeuristicAlgos : 1;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      static_cast<cublasLtHandle_t>(rt.cublaslt), op, la, lb, lc, ld, pref, req,
      results, &returned);
  cublasLtMatmulPreferenceDestroy(pref);

  AlgoEntry entry;
  if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
    // Pick first valid heuristic as fallback.
    int best_idx = -1;
    for (int i = 0; i < returned; ++i) {
      if (results[i].state == CUBLAS_STATUS_SUCCESS &&
          results[i].workspaceSize <= rt.lt_workspace_bytes) {
        best_idx = i;
        break;
      }
    }
    // Benchmark top heuristic candidates (min-of-5) when outside CUDA Graph capture
    // and outside multi-GPU TP collective bodies (where a mid-stream sync can
    // deadlock against in-flight GPU P2P barriers).
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool can_bench =
        autotune && !rt.in_tp_collective && best_idx >= 0 && returned > 1 &&
        a_ptr && b_ptr && c_ptr &&
        (cudaStreamIsCapturing(rt.stream, &cap_st) == cudaSuccess) &&
        (cap_st == cudaStreamCaptureStatusNone);
    if (can_bench) {
      cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      const float alpha = 1.0f, beta = 0.0f;
      float best_ms = std::numeric_limits<float>::infinity();
      float heur0_ms = std::numeric_limits<float>::infinity();
      const int bench_limit = std::min(returned, 16);
      for (int i = 0; i < bench_limit; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS ||
            results[i].workspaceSize > rt.lt_workspace_bytes) {
          continue;
        }
        // 1 warmup iteration to verify legality & prime instruction cache.
        cublasStatus_t wst = cublasLtMatmul(
            lt, op, &alpha, a_ptr, la, b_ptr, lb, &beta, c_ptr, lc, c_ptr, ld,
            &results[i].algo, rt.lt_workspace, rt.lt_workspace_bytes,
            rt.stream);
        if (wst != CUBLAS_STATUS_SUCCESS) continue;
        float min_ms = std::numeric_limits<float>::infinity();
        bool ok = true;
        for (int iters = 0; iters < 5; ++iters) {
          cudaEventRecord(ev0, rt.stream);
          cublasStatus_t bst = cublasLtMatmul(
              lt, op, &alpha, a_ptr, la, b_ptr, lb, &beta, c_ptr, lc, c_ptr, ld,
              &results[i].algo, rt.lt_workspace, rt.lt_workspace_bytes,
              rt.stream);
          cudaEventRecord(ev1, rt.stream);
          if (bst != CUBLAS_STATUS_SUCCESS) {
            ok = false;
            break;
          }
          cudaEventSynchronize(ev1);
          float dt = 0.0f;
          cudaEventElapsedTime(&dt, ev0, ev1);
          if (dt < min_ms) min_ms = dt;
        }
        if (!ok) continue;
        if (i == best_idx) heur0_ms = min_ms;
        if (min_ms < best_ms) {
          best_ms = min_ms;
          best_idx = i;
        }
      }
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      if (const char* log_env = std::getenv("UMM_H3_AUTOTUNE_LOG");
          log_env && std::strcmp(log_env, "1") == 0) {
        std::fprintf(stderr,
                     "[h3 autotune] kind=%d (%d,%d,%d) cands=%d best_idx=%d "
                     "heur0=%.3fms best=%.3fms\n",
                     key.kind, key.m, key.n, key.k, returned, best_idx,
                     heur0_ms, best_ms);
      }
    }
    if (best_idx >= 0) {
      entry.valid = true;
      entry.algo = results[best_idx].algo;
    }
  }
  auto [ins, _] = cache->emplace(key, entry);
  return ins->second.valid ? &ins->second.algo : nullptr;
}

}  // namespace

size_t h3_product(const std::vector<int64_t>& shape) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  return n;
}

DeviceBuf::DeviceBuf(std::vector<int64_t> dims, DType dt)
    : shape(std::move(dims)), dtype(dt) {
  numel = h3_product(shape);
  int dev = -1;
  cudaGetDevice(&dev);
  cudaError_t e = cudaMalloc(&data, numel * dtype_bytes(dtype));
  if (e != cudaSuccess) {
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::fprintf(stderr,
                 "OOM alloc dev=%d bytes=%zu numel=%zu free=%.1fGB\n", dev,
                 numel * dtype_bytes(dtype), numel, fr / 1e9);
    H3_CUDA_CHECK(e);
  }
}

DeviceBuf& DeviceBuf::operator=(DeviceBuf&& o) noexcept {
  if (this != &o) {
    if (data) cudaFree(data);
    shape = std::move(o.shape);
    data = o.data;
    numel = o.numel;
    dtype = o.dtype;
    o.data = nullptr;
    o.numel = 0;
  }
  return *this;
}

DeviceBuf::~DeviceBuf() {
  if (data) cudaFree(data);
}

void DeviceBuf::zeros_() {
  H3_CUDA_CHECK(cudaMemsetAsync(data, 0, bytes()));
}

H3Runtime::H3Runtime(int gpu_id) : device(gpu_id) {
  H3_CUDA_CHECK(cudaSetDevice(gpu_id));
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu_id) ==
          cudaSuccess &&
      sms > 0) {
    sm_count = sms;
  }
  H3_CUDA_CHECK(cudaStreamCreate(&stream));
  cublasLtHandle_t h;
  if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cublasLtCreate failed");
  cublaslt = h;
  lt_workspace_bytes = kLtWorkspaceBytes;
  H3_CUDA_CHECK(cudaMalloc(&lt_workspace, lt_workspace_bytes));
  algo_cache = new AlgoMap();
}

H3Runtime::~H3Runtime() {
  cudaSetDevice(device);
  delete static_cast<AlgoMap*>(algo_cache);
  algo_cache = nullptr;
  if (lt_workspace) cudaFree(lt_workspace);
  if (cublaslt)
    cublasLtDestroy(static_cast<cublasLtHandle_t>(cublaslt));
  if (stream) cudaStreamDestroy(stream);
}

void H3Runtime::sync() const { H3_CUDA_CHECK(cudaStreamSynchronize(stream)); }

// Row-major out[m,n] = in[m,k] * w[n,k]^T (+ bias), BF16 I/O, fp32 accumulate.
// Expressed in column-major TN form: out_cm[n,m] = w_cm[k,n]^T * in_cm[k,m].
// Uses fused CUBLASLT_EPILOGUE_BIAS when bias != nullptr (zero extra launch).
void gemm_bf16(H3Runtime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
               Bf16* out, int m, int n, int k) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  bool fused_bias = false;
  if (bias && m >= 16) {
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bdt = CUDA_R_16BF;
    if (cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep,
                                       sizeof(ep)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                       &bias, sizeof(bias)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            d.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) ==
            CUBLAS_STATUS_SUCCESS) {
      fused_bias = true;
    }
  }
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n);
  const bool want_tune =
      (m >= 64 && static_cast<int64_t>(n) * k >= 1024 * 1024);
  const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
      rt, AlgoKey{fused_bias ? 5 : 0, m, n, k, 1}, d.op, d.a, d.b, d.c, d.c, w,
      in, out, want_tune);
  if (fused_bias && !algo) {
    // Fallback to plain epilogue + bias_add_bf16 if no fused algo found.
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_DEFAULT;
    cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep,
                                   sizeof(ep));
    fused_bias = false;
    algo = lookup_or_query_algo(rt, AlgoKey{0, m, n, k, 1}, d.op, d.a, d.b, d.c,
                                d.c, w, in, out, want_tune);
  }
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_status(st, "bf16 gemm", m, n, k);
  if (bias && !fused_bias) bias_add_bf16(out, bias, m, n, rt.stream);
}

// Hopper SM90 FP8 E4M3 GEMM with per-tensor device scales, BF16 output:
//   out[m,n] = (scale_a * scale_b) * (in_fp8[m,k] * w_fp8[n,k]^T)
// Uses native column-major TN layout: out_cm[n,m] = w_cm[k,n]^T * in_cm[k,m].
void gemm_fp8(H3Runtime& rt, const Fp8* in, const Fp8* w, const float* scale_a,
              const float* scale_b, Bf16* out, int m, int n, int k) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  // Operand A is w (scale_b), operand B is in (scale_a).
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                 &scale_b, sizeof(scale_b));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                 &scale_a, sizeof(scale_a));
  const int8_t fast_accum = 1;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                 &fast_accum, sizeof(fast_accum));
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n);
  const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
      rt, AlgoKey{2, m, n, k, 1}, d.op, d.a, d.b, d.c, d.c);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_status(st, "fp8 gemm", m, n, k);
}

void gemm_fp8_blk128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* in_scales_km, const float* w_scales_nk,
                     Bf16* out, int m, int n, int k) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  // Operand A is w (BLK128x128 [n/128, k/128]), operand B is in (VEC128 [k/128, m]).
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                 &w_scales_nk, sizeof(w_scales_nk));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                 &in_scales_km, sizeof(in_scales_km));
  cublasLtMatmulMatrixScale_t mode_a =
      CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
  cublasLtMatmulMatrixScale_t mode_b = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                 &mode_a, sizeof(mode_a));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                 &mode_b, sizeof(mode_b));
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n);
  const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
      rt, AlgoKey{6, m, n, k, 1}, d.op, d.a, d.b, d.c, d.c, w, in, out,
      /*autotune=*/true);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_status(st, "fp8 blk128 gemm", m, n, k);
#else
  (void)rt;
  (void)in;
  (void)w;
  (void)in_scales_km;
  (void)w_scales_nk;
  (void)out;
  (void)m;
  (void)n;
  (void)k;
  throw std::runtime_error(
      "gemm_fp8_blk128 requires CUDA 12.8+ cuBLASLt blockwise FP8 support");
#endif
}

// F32 GEMM for the mixed-precision modules (proj_in, time MLP, PDD heads):
// out[m,n] = in[m,k] * w[n,k]^T + bias, all float.
void gemm_f32(H3Runtime& rt, const float* in, const float* w,
              const float* bias, float* out, int m, int n, int k) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  LtDescs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_32F, k, n, k);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_32F, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, n, m, n);
  const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
      rt, AlgoKey{1, m, n, k, 1}, d.op, d.a, d.b, d.c, d.c);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, d.op, &alpha, w, d.a, in, d.b, &beta, out, d.c, out, d.c, algo,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  d.destroy();
  check_status(st, "f32 gemm", m, n, k);
  if (bias) bias_add_f32(out, bias, m, n, rt.stream);
}

// Strided batched BF16 Tensor Core MHA (zero transpose!).
void mha_attn_bf16(H3Runtime& rt, const Bf16* q, const Bf16* k, const Bf16* v,
                   Bf16* out, float* scores_f32, Bf16* probs_bf16,
                   int rows, int heads, int head_dim, bool causal) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  const int ld_qkv = heads * head_dim;
  const int64_t stride_qkv = head_dim;
  const int64_t stride_ss = static_cast<int64_t>(rows) * rows;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const float zero = 0.0f, one = 1.0f;

  // 1. scores[h, rows, rows] (F32) = scale * Q_h[rows, D] @ K_h[rows, D]^T
  //    Col-major: scores_cm[rows, rows] = scale * K_cm[D, rows]^T @ Q_cm[D, rows]
  {
    LtDescs d;
    cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                   sizeof(opT));
    cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                   sizeof(opN));
    cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, rows, ld_qkv);
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, head_dim, rows, ld_qkv);
    cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, rows, rows, rows);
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
        d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_ss,
        sizeof(stride_ss));
    const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
        rt, AlgoKey{3, rows, rows, head_dim, heads}, d.op, d.a, d.b, d.c, d.c);
    cublasStatus_t st = cublasLtMatmul(
        lt, d.op, &scale, k, d.a, q, d.b, &zero, scores_f32, d.c, scores_f32,
        d.c, algo, rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
    d.destroy();
    check_status(st, "mha qk", rows, rows, head_dim);
  }

  // 2. Exact FP32 row-wise softmax -> BF16 probs[heads * rows, rows]
  softmax_rows_f32_to_bf16(scores_f32, probs_bf16, heads * rows, rows, causal,
                           rows, rt.stream);

  // 3. out_h[rows, D] = probs_h[rows, rows] @ V_h[rows, D]
  //    Col-major: out_cm[D, rows] = V_cm[D, rows] @ probs_cm[rows, rows]
  {
    LtDescs d;
    cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &opN,
                                   sizeof(opN));
    cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                   sizeof(opN));
    cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, head_dim, rows, ld_qkv);
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, rows, rows, rows);
    cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, head_dim, rows, ld_qkv);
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
        d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_ss,
        sizeof(stride_ss));
    cublasLtMatrixLayoutSetAttribute(
        d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_qkv,
        sizeof(stride_qkv));
    const cublasLtMatmulAlgo_t* algo = lookup_or_query_algo(
        rt, AlgoKey{4, rows, head_dim, rows, heads}, d.op, d.a, d.b, d.c, d.c);
    cublasStatus_t st = cublasLtMatmul(
        lt, d.op, &one, v, d.a, probs_bf16, d.b, &zero, out, d.c, out, d.c,
        algo, rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
    d.destroy();
    check_status(st, "mha pv", rows, head_dim, rows);
  }
}

}  // namespace umminfer::h3
