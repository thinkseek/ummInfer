// SPDX-License-Identifier: Apache-2.0
// Device storage and the one-process CUDA/cuBLASLt runtime. The H3 engine
// keeps runtimes per GPU and never moves weights off-device.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace umminfer::h3 {

using Bf16 = __nv_bfloat16;
using Fp8 = __nv_fp8_e4m3;

#define H3_CUDA_CHECK(expr)                                                          \
  do {                                                                               \
    cudaError_t _e = (expr);                                                         \
    if (_e != cudaSuccess)                                                           \
      throw std::runtime_error(std::string("CUDA error ") +                          \
                               cudaGetErrorString(_e) + " at " + __FILE__ + ":" +   \
                               std::to_string(__LINE__));                            \
  } while (0)

enum class DType : uint8_t { kF32 = 0, kBF16 = 1, kFP8 = 2, kI32 = 3, kI8 = 4 };

inline size_t dtype_bytes(DType d) {
  switch (d) {
    case DType::kF32: return 4;
    case DType::kBF16: return 2;
    case DType::kFP8: return 1;
    case DType::kI32: return 4;
    case DType::kI8: return 1;
  }
  return 0;
}

// Thin owning row-major device buffer with an element dtype. Shape is
// informational; kernels take explicit dims.
struct DeviceBuf {
  std::vector<int64_t> shape;
  void* data = nullptr;
  size_t numel = 0;
  DType dtype = DType::kBF16;

  DeviceBuf() = default;
  DeviceBuf(std::vector<int64_t> dims, DType dt = DType::kBF16);
  ~DeviceBuf();
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  DeviceBuf(DeviceBuf&& o) noexcept { *this = std::move(o); }
  DeviceBuf& operator=(DeviceBuf&& o) noexcept;

  void zeros_();
  size_t bytes() const { return numel * dtype_bytes(dtype); }
  Bf16* bf16() { return static_cast<Bf16*>(data); }
  const Bf16* bf16() const { return static_cast<const Bf16*>(data); }
  float* f32() { return static_cast<float*>(data); }
  const float* f32() const { return static_cast<const float*>(data); }
  Fp8* fp8() { return static_cast<Fp8*>(data); }
  const Fp8* fp8() const { return static_cast<const Fp8*>(data); }
  int32_t* i32() { return static_cast<int32_t*>(data); }
  const int32_t* i32() const { return static_cast<const int32_t*>(data); }
  uint32_t* u32() { return static_cast<uint32_t*>(data); }
  const uint32_t* u32() const { return static_cast<const uint32_t*>(data); }
  int8_t* i8() { return static_cast<int8_t*>(data); }
  const int8_t* i8() const { return static_cast<const int8_t*>(data); }
};

// Host-side BF16 bit conversion (mirrors image2; __nv_bfloat16 has no .bits).
inline uint16_t bf16_to_bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  uint32_t lsb = (u >> 16) & 1;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}
inline float bits_to_bf16_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}

// Stream + cublasLt handle + persistent workspace & heuristic cache for one GPU.
struct H3Runtime {
  cudaStream_t stream = nullptr;
  void* cublaslt = nullptr;       // cublasLtHandle_t
  void* lt_workspace = nullptr;   // persistent 32 MiB device workspace
  size_t lt_workspace_bytes = 0;
  void* algo_cache = nullptr;     // opaque heuristic cache
  int device = 0;
  int sm_count = 78;
  // Set while multi-GPU TP rank kernels with in-stream P2P barriers are being
  // enqueued on `stream`. Forbids mid-stream cudaStreamSynchronize/autotune
  // calls that could deadlock against peer ranks behind an earlier barrier.
  bool in_tp_collective = false;

  explicit H3Runtime(int gpu_id);
  ~H3Runtime();
  H3Runtime(const H3Runtime&) = delete;
  H3Runtime& operator=(const H3Runtime&) = delete;
  void sync() const;
};

struct ScopedTpCollective {
  H3Runtime& rt;
  bool prev;
  explicit ScopedTpCollective(H3Runtime& r)
      : rt(r), prev(r.in_tp_collective) {
    rt.in_tp_collective = true;
  }
  ~ScopedTpCollective() { rt.in_tp_collective = prev; }
  ScopedTpCollective(const ScopedTpCollective&) = delete;
  ScopedTpCollective& operator=(const ScopedTpCollective&) = delete;
};

// Row-major GEMMs, PyTorch weight layout w[n,k] fed transposed:
//   out[m,n] = in[m,k] * w[n,k]^T (+ bias)
void gemm_bf16(H3Runtime& rt, const Bf16* in, const Bf16* w, const Bf16* bias,
               Bf16* out, int m, int n, int k);
void gemm_f32(H3Runtime& rt, const float* in, const float* w,
              const float* bias, float* out, int m, int n, int k);
void gemm_fp8(H3Runtime& rt, const Fp8* in, const Fp8* w, const float* scale_a,
              const float* scale_b, Bf16* out, int m, int n, int k);
// Hopper SM90a DeepSeek-V3 style blockwise FP8 GEMM (BF16 out):
//   in_fp8[m, k] with VEC128 scales [k/128, m],
//   w_fp8[n, k] with BLK128x128 scales [n/128, k/128].
// Full FP32 accumulation (handles 2900x SwiGLU outliers with ~248 TFLOPS).
void gemm_fp8_blk128(H3Runtime& rt, const Fp8* in, const Fp8* w,
                     const float* in_scales_km, const float* w_scales_nk,
                     Bf16* out, int m, int n, int k);

// Full multi-head attention via cuBLASLt strided batched BF16 Tensor Core GEMM
// + exact FP32 softmax. q/k/v/out have row-major layout [rows, heads, head_dim].
// scores_f32 must hold at least heads * rows * rows floats;
// probs_bf16 must hold at least heads * rows * rows Bf16s.
void mha_attn_bf16(H3Runtime& rt, const Bf16* q, const Bf16* k, const Bf16* v,
                   Bf16* out, float* scores_f32, Bf16* probs_bf16,
                   int rows, int heads, int head_dim, bool causal);

}  // namespace umminfer::h3
