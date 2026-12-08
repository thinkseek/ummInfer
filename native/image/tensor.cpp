// SPDX-License-Identifier: Apache-2.0
#include "tensor.hpp"

#include "cuda_kernels.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cstdio>
#include <unordered_map>

namespace umminfer::image {
namespace {

constexpr size_t kLtWorkspaceBytes = 32ULL << 20;

struct LtKey {
  int m, n, k, lda, ldb, ldc;
  uint8_t op_a, op_b, epilogue;
  bool operator==(const LtKey& o) const {
    return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb &&
           ldc == o.ldc && op_a == o.op_a && op_b == o.op_b &&
           epilogue == o.epilogue;
  }
};

struct LtKeyHash {
  size_t operator()(const LtKey& k) const noexcept {
    size_t h = static_cast<size_t>(k.m) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<size_t>(k.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.ldc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (static_cast<size_t>(k.op_a) | (static_cast<size_t>(k.op_b) << 2) |
          (static_cast<size_t>(k.epilogue) << 4))
         << 17;
    return h;
  }
};

struct LtCachedEntry {
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

struct LtCache {
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  cublasLtMatmulPreference_t pref = nullptr;
  std::unordered_map<LtKey, LtCachedEntry, LtKeyHash> algos;

  LtCache() {
    if (cudaMalloc(&workspace, kLtWorkspaceBytes) == cudaSuccess) {
      workspace_bytes = kLtWorkspaceBytes;
    }
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
          sizeof(workspace_bytes));
    }
  }
  ~LtCache() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (workspace) cudaFree(workspace);
  }
};

enum class LinearEpilogue : uint8_t { kNone = 0, kBias = 1, kGeluBias = 2, kGelu = 3 };

// Col-major cuBLASLt matmul core with heuristic caching + workspace.
// Computes C_col[M, N] = op(A)[M, K] * op(B)[K, N] (+ epilogue).
bool run_lt_col_gemm(CudaRuntime& rt, cublasOperation_t opA, cublasOperation_t opB,
                     int M, int N, int K, const Bf16* A, int rowsA, int colsA, int lda,
                     const Bf16* B, int rowsB, int colsB, int ldb, Bf16* C, int ldc,
                     const Bf16* bias, LinearEpilogue ep) {
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublas);
  LtCache* cache = static_cast<LtCache*>(rt.lt_cache);

  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
  auto cleanup = [&] {
    if (opDesc) cublasLtMatmulDescDestroy(opDesc);
    if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
    if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
    if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
  };

  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

  if (ep != LinearEpilogue::kNone) {
    cublasLtEpilogue_t lt_ep = CUBLASLT_EPILOGUE_DEFAULT;
    if (ep == LinearEpilogue::kBias) lt_ep = CUBLASLT_EPILOGUE_BIAS;
    else if (ep == LinearEpilogue::kGeluBias) lt_ep = CUBLASLT_EPILOGUE_GELU_BIAS;
    else if (ep == LinearEpilogue::kGelu) lt_ep = CUBLASLT_EPILOGUE_GELU;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &lt_ep,
                                   sizeof(lt_ep));
    if (bias != nullptr) {
      cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                     sizeof(bias));
      cudaDataType_t bias_type = CUDA_R_16BF;
      cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                     &bias_type, sizeof(bias_type));
    }
  }

  if (cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, rowsA, colsA, lda) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, rowsB, colsB, ldb) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, M, N, ldc) !=
          CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }

  const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
  LtKey key{M, N, K, lda, ldb, ldc, static_cast<uint8_t>(opA),
            static_cast<uint8_t>(opB), static_cast<uint8_t>(ep)};
  if (cache && cache->pref) {
    auto it = cache->algos.find(key);
    if (it == cache->algos.end()) {
      LtCachedEntry entry{};
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      if (cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc,
                                         cache->pref, 1, &heur, &returned) ==
              CUBLAS_STATUS_SUCCESS &&
          returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
        entry.algo = heur.algo;
        entry.valid = true;
      }
      it = cache->algos.emplace(key, entry).first;
    }
    if (it->second.valid) algo_ptr = &it->second.algo;
  }

  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, opDesc, &alpha, A, aDesc, B, bDesc, &beta, C, cDesc, C, cDesc, algo_ptr,
      cache ? cache->workspace : nullptr, cache ? cache->workspace_bytes : 0, rt.stream);
  cleanup();
  return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

size_t product(const std::vector<int64_t>& shape) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  return n;
}

DeviceTensor::DeviceTensor(std::vector<int64_t> dims) : shape(std::move(dims)) {
  numel = product(shape);
  IMG_CUDA_CHECK(cudaMalloc(&data, numel * sizeof(Bf16)));
}

DeviceTensor& DeviceTensor::operator=(DeviceTensor&& o) noexcept {
  if (this != &o) {
    if (data) cudaFree(data);
    shape = std::move(o.shape);
    data = o.data;
    numel = o.numel;
    o.data = nullptr;
    o.numel = 0;
  }
  return *this;
}

DeviceTensor::~DeviceTensor() {
  if (data) cudaFree(data);
}

void DeviceTensor::zeros_() {
  IMG_CUDA_CHECK(cudaMemsetAsync(data, 0, numel * sizeof(Bf16)));
}

void DeviceTensor::copy_from_host(const void* bf16_bytes) {
  IMG_CUDA_CHECK(cudaMemcpy(data, bf16_bytes, numel * sizeof(Bf16), cudaMemcpyHostToDevice));
}

std::vector<uint16_t> DeviceTensor::to_host_u16() const {
  std::vector<uint16_t> host(numel);
  IMG_CUDA_CHECK(cudaMemcpy(host.data(), data, numel * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost));
  return host;
}

CudaRuntime::CudaRuntime(int gpu_id) : device(gpu_id) {
  IMG_CUDA_CHECK(cudaSetDevice(gpu_id));
  IMG_CUDA_CHECK(cudaStreamCreate(&stream));
  cublasLtHandle_t h;
  if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cublasLtCreate failed");
  cublas = h;
  lt_cache = new LtCache();
}

CudaRuntime::~CudaRuntime() {
  if (scratch) cudaFree(scratch);
  delete static_cast<LtCache*>(lt_cache);
  if (cublas) cublasLtDestroy(static_cast<cublasLtHandle_t>(cublas));
  if (stream) cudaStreamDestroy(stream);
}

void CudaRuntime::sync() const { IMG_CUDA_CHECK(cudaStreamSynchronize(stream)); }

Bf16* CudaRuntime::ensure_scratch(size_t numel) {
  if (numel > scratch_numel) {
    if (scratch) cudaFree(scratch);
    scratch = nullptr;
    scratch_numel = 0;
    IMG_CUDA_CHECK(cudaMalloc(&scratch, numel * sizeof(Bf16)));
    scratch_numel = numel;
  }
  return scratch;
}

// Row-major out[m, n] = in[m, k] * w[n, k]^T + bias[n]
// Expressed directly in col-major as:
//   C_col[n, m] = w_col[k, n]^T * in_col[k, m] + bias[n]
// so CUBLASLT_EPILOGUE_BIAS broadcasts bias[n] over every output row natively.
void linear_forward(CudaRuntime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
                    Bf16* out, int m, int n, int k) {
  if (m == 1 && (k & 7) == 0) {
    gemv_bf16_m1(w, in, bias, out, n, k, rt.stream);
    return;
  }
  const LinearEpilogue ep = bias ? LinearEpilogue::kBias : LinearEpilogue::kNone;
  if (run_lt_col_gemm(rt, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, w, k, n, k, in, k, m, k,
                      out, n, bias, ep)) {
    return;
  }
  // Fallback: plain GEMM + coalesced bias_broadcast if epilogue unsupported for shape.
  if (!run_lt_col_gemm(rt, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, w, k, n, k, in, k, m, k,
                       out, n, nullptr, LinearEpilogue::kNone)) {
    throw std::runtime_error("cublasLt linear_forward failed");
  }
  if (bias) bias_broadcast(out, bias, m, n, rt.stream);
}

void linear_forward_gelu(CudaRuntime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
                         Bf16* out, int m, int n, int k) {
  const LinearEpilogue ep = bias ? LinearEpilogue::kGeluBias : LinearEpilogue::kGelu;
  if (run_lt_col_gemm(rt, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, w, k, n, k, in, k, m, k,
                      out, n, bias, ep)) {
    return;
  }
  linear_forward(rt, in, w, bias, out, m, n, k);
  gelu_tanh_inplace(out, m * n, rt.stream);
}

void gemm_col_bf16(CudaRuntime& rt, const Bf16* a, int lda, const Bf16* b, int ldb,
                   Bf16* c, int ldc, int m, int n, int k) {
  if (!run_lt_col_gemm(rt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, a, m, k, lda, b, k, n, ldb,
                       c, ldc, nullptr, LinearEpilogue::kNone)) {
    throw std::runtime_error("cublasLt gemm_col_bf16 failed");
  }
}

}  // namespace umminfer::image
