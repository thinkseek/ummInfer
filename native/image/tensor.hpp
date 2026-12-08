// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace umminfer::image {

using Bf16 = __nv_bfloat16;

#define IMG_CUDA_CHECK(expr)                                                            \
  do {                                                                                  \
    cudaError_t _e = (expr);                                                            \
    if (_e != cudaSuccess)                                                              \
      throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(_e) +    \
                               " at " + __FILE__ + ":" + std::to_string(__LINE__));     \
  } while (0)

// Thin owning row-major device tensor. BF16 storage, fp32 scratch via separate
// buffers. Shape is informational; kernels take explicit dims.
struct DeviceTensor {
  std::vector<int64_t> shape;
  Bf16* data = nullptr;
  size_t numel = 0;

  DeviceTensor() = default;
  explicit DeviceTensor(std::vector<int64_t> dims);
  ~DeviceTensor();
  DeviceTensor(const DeviceTensor&) = delete;
  DeviceTensor& operator=(const DeviceTensor&) = delete;
  DeviceTensor(DeviceTensor&& o) noexcept { *this = std::move(o); }
  DeviceTensor& operator=(DeviceTensor&& o) noexcept;

  void zeros_();
  void reset();
  // Copy BF16 host bytes (numel*2) into the allocation.
  void copy_from_host(const void* bf16_bytes);
  std::vector<uint16_t> to_host_u16() const;
};

size_t product(const std::vector<int64_t>& shape);

// Host-side BF16 bit conversions (the CUDA __nv_bfloat16 type has no .bits
// member, so all host code goes through these helpers).
inline uint16_t bf16_to_bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  // round-to-nearest-even on the truncated 16-bit value.
  uint32_t lsb = (u >> 16) & 1;
  uint32_t rounded = (u + 0x7fffu + lsb) >> 16;
  return static_cast<uint16_t>(rounded);
}
inline float bits_to_bf16_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}

// Contiguous FP8 E4M3 device tensor (1 byte/element, raw uint8_t storage so
// host C++ headers do not require <cuda_fp8.h>) + 1-float device per-tensor
// scale (amax / 448.0f) for Hopper SM90 cuBLASLt FP8 GEMMs.
struct DeviceTensorFp8 {
  std::vector<int64_t> shape;
  uint8_t* data = nullptr;
  float* scale = nullptr;  // 1-float device pointer (amax / 448.0f)
  size_t numel = 0;

  DeviceTensorFp8() = default;
  explicit DeviceTensorFp8(std::vector<int64_t> dims);
  ~DeviceTensorFp8();
  DeviceTensorFp8(const DeviceTensorFp8&) = delete;
  DeviceTensorFp8& operator=(const DeviceTensorFp8&) = delete;
  DeviceTensorFp8(DeviceTensorFp8&& o) noexcept { *this = std::move(o); }
  DeviceTensorFp8& operator=(DeviceTensorFp8&& o) noexcept;
  void reset();
};

// RAII 1-word uint32 device scalar (used for atomicMax amax reduction).
struct DeviceScalarU32 {
  uint32_t* data = nullptr;
  DeviceScalarU32() = default;
  explicit DeviceScalarU32(bool allocate) {
    if (allocate) IMG_CUDA_CHECK(cudaMalloc(&data, sizeof(uint32_t)));
  }
  ~DeviceScalarU32() { if (data) cudaFree(data); }
  DeviceScalarU32(const DeviceScalarU32&) = delete;
  DeviceScalarU32& operator=(const DeviceScalarU32&) = delete;
  DeviceScalarU32(DeviceScalarU32&& o) noexcept : data(o.data) { o.data = nullptr; }
  DeviceScalarU32& operator=(DeviceScalarU32&& o) noexcept {
    if (this != &o) {
      if (data) cudaFree(data);
      data = o.data;
      o.data = nullptr;
    }
    return *this;
  }
};

// Contiguous fp32 device buffer for RoPE tables and fp32 scratch.
struct DeviceTensorF {
  float* data = nullptr;
  size_t numel = 0;
  DeviceTensorF() = default;
  explicit DeviceTensorF(size_t n) : numel(n) { IMG_CUDA_CHECK(cudaMalloc(&data, n * sizeof(float))); }
  ~DeviceTensorF() { if (data) cudaFree(data); }
  DeviceTensorF(const DeviceTensorF&) = delete;
  DeviceTensorF& operator=(const DeviceTensorF&) = delete;
  DeviceTensorF(DeviceTensorF&& o) noexcept : data(o.data), numel(o.numel) {
    o.data = nullptr; o.numel = 0;
  }
  DeviceTensorF& operator=(DeviceTensorF&& o) noexcept {
    if (this != &o) {
      if (data) cudaFree(data);
      data = o.data; numel = o.numel;
      o.data = nullptr; o.numel = 0;
    }
    return *this;
  }
};

// One-process-per-GPU runtime state: stream + cuBLASLt handle + persistent
// workspace & heuristic algorithm cache created once.
struct CudaRuntime {
  cudaStream_t stream = nullptr;
  void* cublas = nullptr;  // cublasHandle_t / cublasLtHandle_t, opaque
  void* lt_cache = nullptr;  // opaque heuristic cache + 32 MiB workspace
  Bf16* scratch = nullptr;
  size_t scratch_numel = 0;
  int device = 0;

  explicit CudaRuntime(int gpu_id);
  ~CudaRuntime();
  CudaRuntime(const CudaRuntime&) = delete;
  CudaRuntime& operator=(const CudaRuntime&) = delete;
  void sync() const;
  Bf16* ensure_scratch(size_t numel);
};

// Row-major BF16 GEMM with fp32 accumulation:
//   out[m, n] = in[m, k] * w_t[k, n] + bias[n]   (bias optional, fused via cuBLASLt)
// `w` is the PyTorch [n, k] row-major weight (out_features first); it is
// fed to cuBLASLt transposed without any host-side copy.
void linear_forward(CudaRuntime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
                    Bf16* out, int m, int n, int k);

// Same as linear_forward with fused tanh-approximate GELU epilogue.
void linear_forward_gelu(CudaRuntime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
                         Bf16* out, int m, int n, int k);

// Hopper SM90 FP8 E4M3 Tensor Core linear forward using pre-quantized
// activation `in_fp8` [m, k] (with device `in_scale`) and pre-quantized
// weight `w_fp8` [n, k] (with device `w_scale`).
// Computes: out[m, n] = (in_fp8 * in_scale) * (w_fp8 * w_scale)^T + bias[n].
// Requires (n % 16) == 0 and (k % 16) == 0; supports arbitrary m >= 1.
void linear_forward_fp8(CudaRuntime& rt, const uint8_t* in_fp8, const float* in_scale,
                        const uint8_t* w_fp8, const float* w_scale, const Bf16* bias,
                        Bf16* out, int m, int n, int k);

// Same as linear_forward_fp8 with fused tanh-approximate GELU epilogue (falls
// back to FP8 GEMM + bias + gelu_tanh_inplace if epilogue is unsupported).
void linear_forward_fp8_gelu(CudaRuntime& rt, const uint8_t* in_fp8, const float* in_scale,
                             const uint8_t* w_fp8, const float* w_scale, const Bf16* bias,
                             Bf16* out, int m, int n, int k);

// Col-major BF16 GEMM with fp32 accumulation:
//   c[m, n] = a[m, k] * b[k, n]  (no transpose, arbitrary leading dims).
// Used by NCHW 1x1 and tiled im2col 3x3 VAE convolutions.
void gemm_col_bf16(CudaRuntime& rt, const Bf16* a, int lda, const Bf16* b, int ldb,
                   Bf16* c, int ldc, int m, int n, int k);

}  // namespace umminfer::image
