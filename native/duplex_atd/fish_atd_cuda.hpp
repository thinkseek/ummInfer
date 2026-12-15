// SPDX-License-Identifier: Apache-2.0
// CUDA-only infrastructure for the Fish ATD port: error checks, cuBLAS BF16
// GEMM, and a read-only mmap safetensors weight bank.
#pragma once

#ifdef __CUDACC__

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublas_api.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fish_atd_config.hpp"
#include "qwen38_ops.hpp"

namespace fish_atd {

using Bf16 = umminfer::qwen38::Bf16;

#define FISH_CUDA_CHECK(expr)                                                     \
  do {                                                                            \
    cudaError_t _e = (expr);                                                      \
    if (_e != cudaSuccess)                                                        \
      throw std::runtime_error(std::string("CUDA error ") +                       \
                               cudaGetErrorString(_e) + " at " + __FILE__ + ":" + \
                               std::to_string(__LINE__));                          \
  } while (0)

#define FISH_CUBLAS_CHECK(expr)                                                   \
  do {                                                                            \
    cublasStatus_t _s = (expr);                                                   \
    if (_s != CUBLAS_STATUS_SUCCESS)                                              \
      throw std::runtime_error(std::string("cuBLAS error ") +                    \
                               std::to_string((int)_s) + " at " + __FILE__ + ":" + \
                               std::to_string(__LINE__));                         \
  } while (0)

inline void fish_cuda_malloc(void** p, size_t bytes) {
  FISH_CUDA_CHECK(cudaMalloc(p, bytes));
}
inline void fish_cuda_free(void* p) {
  if (p) cudaFree(p);
}

// Row-major BF16 GEMM: y[m,n] = x[m,k] * w[n,k]^T. FP32 accumulation.
inline void gemm_bf16(cublasHandle_t h, cudaStream_t st, const Bf16* x,
                     const Bf16* w, Bf16* y, int m, int k, int n) {
  const float alpha = 1.0f, beta = 0.0f;
  FISH_CUBLAS_CHECK(cublasSetStream(h, st));
  // Row-major X[m,k] and W[n,k] become column-major [k,m] and [k,n]; the
  // transpose swap yields Y^T[n,m] == row-major Y[m,n].
  FISH_CUBLAS_CHECK(cublasGemmEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16BF, k, x,
      CUDA_R_16BF, k, &beta, y, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// y[n] = w[n,k] . x[k] (single row).
inline void gemv_bf16(cublasHandle_t h, cudaStream_t st, const Bf16* w,
                     const Bf16* x, Bf16* y, int n, int k) {
  gemm_bf16(h, st, x, w, y, 1, k, n);
}

struct StTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  size_t data_begin = 0;  // absolute offset inside shard file
  size_t data_end = 0;
  int shard = 0;
};

// Memory-mapped sharded safetensors bank. Device copies are cached by name.
class WeightBank {
 public:
  explicit WeightBank(const std::string& dir) : dir_(dir) { load_index(); }
  ~WeightBank() {
    for (auto& [name, ptr] : dev_) cudaFree(ptr);
    for (size_t i = 0; i < maps_.size(); ++i)
      if (maps_[i] != MAP_FAILED) munmap(maps_[i], sizes_[i]);
    for (int fd : fds_)
      if (fd >= 0) close(fd);
  }
  WeightBank(const WeightBank&) = delete;
  WeightBank& operator=(const WeightBank&) = delete;

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const StTensor& tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing weight " + name);
    return it->second;
  }
  int64_t numel(const std::string& name) const {
    int64_t n = 1;
    for (int64_t d : tensor(name).shape) n *= d;
    return n;
  }

  // Upload a BF16 tensor to device (cached).
  const Bf16* bf16(const std::string& name) {
    auto it = dev_.find(name);
    if (it != dev_.end()) return it->second;
    const StTensor& t = tensor(name);
    if (t.dtype != "BF16")
      throw std::runtime_error("weight " + name + " is " + t.dtype + ", expected BF16");
    size_t bytes = t.data_end - t.data_begin;
    Bf16* d = nullptr;
    FISH_CUDA_CHECK(cudaMalloc(&d, bytes));
    FISH_CUDA_CHECK(cudaMemcpy(d, maps_[t.shard] + t.data_begin, bytes,
                               cudaMemcpyHostToDevice));
    dev_[name] = d;
    return d;
  }

  // Upload a BF16 tensor widened to FP32 (for A_log / dt_bias).
  const float* f32_from_bf16(const std::string& name, cudaStream_t st) {
    auto it = f32dev_.find(name);
    if (it != f32dev_.end()) return it->second;
    const Bf16* src = bf16(name);
    int64_t n = numel(name);
    float* d = nullptr;
    FISH_CUDA_CHECK(cudaMalloc(&d, static_cast<size_t>(n) * sizeof(float)));
    // Reuse qwen38 conversion kernel.
    umminfer::qwen38::bf16_to_f32(src, d, static_cast<int>(n), st);
    f32dev_[name] = d;
    return d;
  }

 private:
  void load_index() {
    Json idx = JsonParser::parse_file(dir_ + "/model.safetensors.index.json");
    const Json& wm = idx.at("weight_map");
    // Open and parse each distinct shard once; its header registers all tensors.
    std::set<std::string> seen;
    for (const auto& [name, shard_json] : wm.obj) {
      std::string shard_name = shard_json.as_str();
      if (!seen.insert(shard_name).second) continue;
      int si = static_cast<int>(shard_names_.size());
      shard_names_.push_back(shard_name);
      open_shard(shard_name);
      parse_shard_header(si);
    }
  }

  void open_shard(const std::string& name) {
    std::string path = dir_ + "/" + name;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open shard " + path);
    struct stat st;
    if (fstat(fd, &st) != 0) throw std::runtime_error("fstat " + path);
    size_t size = static_cast<size_t>(st.st_size);
    void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) throw std::runtime_error("mmap " + path);
    fds_.push_back(fd);
    maps_.push_back(static_cast<char*>(map));
    sizes_.push_back(size);
  }

  void parse_shard_header(int si) {
    char* base = maps_[si];
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    std::string header_json(base + 8, hlen);
    Json header = JsonParser::parse(header_json);
    size_t data_start = 8 + hlen;
    // Parse all tensors of this shard once (the first call registers them).
    for (const auto& [name, v] : header.obj) {
      if (name == "__metadata__") continue;
      StTensor t;
      t.dtype = v.at("dtype").as_str();
      for (const Json& d : v.at("shape").arr) t.shape.push_back(d.as_i64());
      const Json& offs = v.at("data_offsets");
      t.data_begin = data_start + static_cast<size_t>(offs.arr[0].as_i64());
      t.data_end = data_start + static_cast<size_t>(offs.arr[1].as_i64());
      t.shard = si;
      tensors_[name] = t;
    }
  }

  std::string dir_;
  std::vector<std::string> shard_names_;
  std::vector<int> fds_;
  std::vector<char*> maps_;
  std::vector<size_t> sizes_;
  std::map<std::string, StTensor> tensors_;
  std::unordered_map<std::string, Bf16*> dev_;
  std::unordered_map<std::string, float*> f32dev_;
};

}  // namespace fish_atd

#endif  // __CUDACC__
