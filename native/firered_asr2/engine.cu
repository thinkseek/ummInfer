// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA FireRedASR2-LLM (8.3B) inference engine for Hopper SM90.
//
// Architecture:
//   1. Kaldi 80-dim log-Mel Fbank + CMVN (host, kaldi_fbank.cpp)
//   2. Conv2dSubsampling (4x time, 80->19 freq) + Linear(608->1280)
//   3. 16-layer RelPosEmb Conformer Encoder (d=1280, H=20, D=64, FFN=5120, K=33)
//      using cuBLAS BF16 TensorCore GEMMs + fused RelPos attention & DWConv1d
//   4. 2x Frame-Stacking Adapter (2560 -> 3584 -> 3584, ReLU)
//   5. Merged-LoRA Qwen2-7B-Instruct (28L, H=3584, 28Q/4KV, D=128, I=18944,
//      V=152064, RoPE theta=1e6) with Hopper SM90 W8A16 row-wise INT8 weights
//      (cuBLAS BF16 prefill + vectorized W8A16 GEMV decode + Split-KV GQA).

#include "firered_asr2/engine.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::firered_asr2 {
namespace {

using bf16 = __nv_bfloat16;

#define FR2_CUDA_CHECK(call)                                             \
  do {                                                                   \
    cudaError_t _e = (call);                                             \
    if (_e != cudaSuccess) {                                             \
      throw std::runtime_error(std::string("CUDA error at ") +           \
                               __FILE__ + ":" + std::to_string(__LINE__) + \
                               ": " + cudaGetErrorString(_e));           \
    }                                                                    \
  } while (0)

#define FR2_CUBLAS_CHECK(call)                                           \
  do {                                                                   \
    cublasStatus_t _s = (call);                                          \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                   \
      throw std::runtime_error(std::string("cuBLAS error at ") +         \
                               __FILE__ + ":" + std::to_string(__LINE__) + \
                               ": status=" + std::to_string((int)_s));   \
    }                                                                    \
  } while (0)

// Minimal zero-copy mmap single-file safetensors reader.
class MmapSafeTensors {
 public:
  struct Info {
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset = 0;
    size_t nbytes = 0;
  };

  explicit MmapSafeTensors(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("FireRedASR2: cannot open " + path);
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("FireRedASR2: invalid safetensors " + path);
    }
    length_ = static_cast<size_t>(st.st_size);
    base_ = static_cast<const uint8_t*>(
        ::mmap(nullptr, length_, PROT_READ, MAP_PRIVATE, fd_, 0));
    if (base_ == MAP_FAILED) {
      base_ = nullptr;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("FireRedASR2: mmap failed for " + path);
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, base_, 8);
    if (8 + header_len > length_) {
      throw std::runtime_error("FireRedASR2: corrupt header in " + path);
    }
    data_off_ = 8 + static_cast<size_t>(header_len);
    auto hdr = nlohmann::json::parse(
        reinterpret_cast<const char*>(base_ + 8),
        reinterpret_cast<const char*>(base_ + 8 + header_len));
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      Info info;
      info.dtype = it.value().at("dtype").get<std::string>();
      info.shape = it.value().at("shape").get<std::vector<size_t>>();
      auto offs = it.value().at("data_offsets").get<std::vector<size_t>>();
      info.offset = offs[0];
      info.nbytes = offs[1] - offs[0];
      infos_.emplace(it.key(), std::move(info));
    }
  }

  ~MmapSafeTensors() {
    if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), length_);
    if (fd_ >= 0) ::close(fd_);
  }

  const Info& info(const std::string& name) const {
    auto it = infos_.find(name);
    if (it == infos_.end()) {
      throw std::runtime_error("FireRedASR2: missing tensor " + name);
    }
    return it->second;
  }

  const void* bytes(const std::string& name) const {
    const Info& in = info(name);
    return base_ + data_off_ + in.offset;
  }

 private:
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t length_ = 0;
  size_t data_off_ = 0;
  std::unordered_map<std::string, Info> infos_;
};

// Simple RAII CUDA buffer helper.
struct DevBuf {
  void* ptr = nullptr;
  size_t cap = 0;

  DevBuf() = default;
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) {
    o.ptr = nullptr;
    o.cap = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      cap = o.cap;
      o.ptr = nullptr;
      o.cap = 0;
    }
    return *this;
  }

  void ensure(size_t bytes) {
    if (bytes <= cap) return;
    reset();
    FR2_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    cap = bytes;
  }

  void reset() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
  }

  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

// ======================== CUDA KERNELS ========================

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// Convert FP32 -> BF16
__global__ void f32_to_bf16_kernel(const float* __restrict__ src,
                                   bf16* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// Add 1D bias to [rows, cols] BF16 matrix (optionally ReLU or Swish).
// act_mode: 0 = none, 1 = ReLU, 2 = Swish.
__global__ void add_bias_act_bf16_kernel(bf16* __restrict__ x,
                                         const float* __restrict__ bias,
                                         int rows, int cols, int act_mode) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % cols);
  float v = __bfloat162float(x[idx]) + (bias ? bias[c] : 0.0f);
  if (act_mode == 1) {
    v = fmaxf(v, 0.0f);
  } else if (act_mode == 2) {
    v = v / (1.0f + expf(-v));
  }
  x[idx] = __float2bfloat16_rn(v);
}

// Residual update: x[i] = x[i] + scale * (y[i] + bias[c]) (optionally masked).
__global__ void residual_add_bf16_kernel(bf16* __restrict__ x,
                                         const bf16* __restrict__ y,
                                         const float* __restrict__ bias,
                                         const uint8_t* __restrict__ mask,
                                         int rows, int cols, float scale) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / cols);
  const int c = static_cast<int>(idx % cols);
  if (mask && mask[r] == 0) return;
  float xv = __bfloat162float(x[idx]);
  float yv = __bfloat162float(y[idx]) + (bias ? bias[c] : 0.0f);
  x[idx] = __float2bfloat16_rn(xv + scale * yv);
}

// LayerNorm (FP32 stats) over last dim D for [rows, D] BF16 -> BF16.
// Optional mask zeros output rows where mask[r]==0; optional swish activation.
__global__ void layernorm_bf16_kernel(const bf16* __restrict__ x,
                                      const float* __restrict__ w,
                                      const float* __restrict__ b,
                                      const uint8_t* __restrict__ mask,
                                      bf16* __restrict__ out, int D,
                                      float eps, bool apply_swish) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  __shared__ float s_sum[16];
  __shared__ float s_sq[16];

  const bf16* xr = x + static_cast<size_t>(r) * D;
  bf16* orow = out + static_cast<size_t>(r) * D;
  if (mask && mask[r] == 0) {
    for (int c = tid; c < D; c += blockDim.x) orow[c] = __float2bfloat16_rn(0.f);
    return;
  }

  float sum = 0.0f;
  float sq = 0.0f;
  for (int c = tid; c < D; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sq += v * v;
  }
  sum = warp_sum(sum);
  sq = warp_sum(sq);
  if (lane == 0) {
    s_sum[wid] = sum;
    s_sq[wid] = sq;
  }
  __syncthreads();
  if (wid == 0) {
    float ts = (lane < nwarps) ? s_sum[lane] : 0.0f;
    float tq = (lane < nwarps) ? s_sq[lane] : 0.0f;
    ts = warp_sum(ts);
    tq = warp_sum(tq);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(D);
      const float var = fmaxf(tq / static_cast<float>(D) - mean * mean, 0.0f);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int c = tid; c < D; c += blockDim.x) {
    float y = (__bfloat162float(xr[c]) - mean) * inv_std * w[c] + b[c];
    if (apply_swish) y = y / (1.0f + expf(-y));
    orow[c] = __float2bfloat16_rn(y);
  }
}

// Conv2d stride=2, k=3x3, pad=0 + bias + ReLU.
// Input: [Cin, Tin, Fin] FP32, Weight: [Cout, Cin, 3, 3] FP32, Output: [Cout, Tout, Fout] FP32.
__global__ void conv2d_k3_s2_relu_kernel(const float* __restrict__ in,
                                         const float* __restrict__ w,
                                         const float* __restrict__ b,
                                         float* __restrict__ out, int Cin,
                                         int Tin, int Fin, int Cout, int Tout,
                                         int Fout) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(Cout) * Tout * Fout;
  if (idx >= total) return;
  const int fo = static_cast<int>(idx % Fout);
  const int tmp = static_cast<int>(idx / Fout);
  const int to = tmp % Tout;
  const int co = tmp / Tout;

  float acc = b[co];
  const int ti0 = to * 2;
  const int fi0 = fo * 2;
  for (int ci = 0; ci < Cin; ++ci) {
    const float* in_c = in + static_cast<size_t>(ci) * Tin * Fin;
    const float* w_c = w + (static_cast<size_t>(co) * Cin + ci) * 9;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc += in_c[(ti0 + kh) * Fin + (fi0 + kw)] * w_c[kh * 3 + kw];
      }
    }
  }
  out[idx] = fmaxf(acc, 0.0f);
}

// Transpose [C=32, T, F=19] FP32 -> [T, C*F=608] BF16 for Conv2dSubsampling.out.
__global__ void subsampling_pack_kernel(const float* __restrict__ in,
                                        bf16* __restrict__ out, int C, int T,
                                        int F) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(T) * C * F;
  if (idx >= total) return;
  const int cf = static_cast<int>(idx % (C * F));
  const int t = static_cast<int>(idx / (C * F));
  const int c = cf / F;
  const int f = cf % F;
  out[idx] =
      __float2bfloat16_rn(in[(static_cast<size_t>(c) * T + t) * F + f]);
}

// RelPos Multi-Head Self-Attention for Conformer (H=20, D=64, T <= ~1000).
// One block per (head, query_pos), 128 threads (2 warps per query or 4 warps).
// Uses exact index c = T - 1 - i + j (analytic _rel_shift!).
__global__ void conformer_relpos_attn_kernel(
    const bf16* __restrict__ Q, const bf16* __restrict__ K,
    const bf16* __restrict__ V, const bf16* __restrict__ P,
    const float* __restrict__ pos_u, const float* __restrict__ pos_v,
    const uint8_t* __restrict__ mask, bf16* __restrict__ out, int T, int H,
    int D) {
  const int h = blockIdx.x;
  const int i = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63 (D=64)
  const int lane = tid & 31;
  const int wid = tid >> 5;  // 0 or 1
  const int HD = H * D;
  const float scale = rsqrtf(static_cast<float>(D));

  const float qv = __bfloat162float(Q[static_cast<size_t>(i) * HD + h * D + tid]);
  const float qu = qv + pos_u[h * D + tid];
  const float qvp = qv + pos_v[h * D + tid];

  __shared__ float s_dot[2];

  // Online softmax across j in 0..T-1
  float m_val = -1e30f;
  float l_val = 0.0f;
  float acc = 0.0f;

  for (int j = 0; j < T; ++j) {
    if (mask && mask[j] == 0) continue;
    const float kv =
        __bfloat162float(K[static_cast<size_t>(j) * HD + h * D + tid]);
    const int p_idx = (T - 1) - i + j;
    const float pv =
        __bfloat162float(P[static_cast<size_t>(p_idx) * HD + h * D + tid]);
    float d_part = qu * kv + qvp * pv;
    d_part = warp_sum(d_part);
    if (lane == 0) s_dot[wid] = d_part;
    __syncthreads();
    const float score = (s_dot[0] + s_dot[1]) * scale;
    __syncthreads();

    const float new_m = fmaxf(m_val, score);
    const float exp_old = (l_val > 0.0f) ? expf(m_val - new_m) : 0.0f;
    const float exp_cur = expf(score - new_m);
    const float vv =
        __bfloat162float(V[static_cast<size_t>(j) * HD + h * D + tid]);
    acc = acc * exp_old + vv * exp_cur;
    l_val = l_val * exp_old + exp_cur;
    m_val = new_m;
  }

  const float res = (l_val > 0.0f) ? (acc / l_val) : 0.0f;
  out[static_cast<size_t>(i) * HD + h * D + tid] = __float2bfloat16_rn(res);
}

// GLU along last dim: [T, 5120] -> [T, 2560]: x[t, c] * sigmoid(x[t, c+2560]).
__global__ void glu_bf16_kernel(const bf16* __restrict__ in,
                                bf16* __restrict__ out, int T, int half_d) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(T) * half_d;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / half_d);
  const int c = static_cast<int>(idx % half_d);
  const size_t row_in = static_cast<size_t>(t) * (half_d * 2);
  const float a = __bfloat162float(in[row_in + c]);
  const float b = __bfloat162float(in[row_in + half_d + c]);
  out[idx] = __float2bfloat16_rn(a / (1.0f + expf(-b)));
}

// Depthwise Conv1d (C=2560, K=33, pad=16) over [T, C] BF16 -> [T, C] BF16.
__global__ void dwconv1d_bf16_kernel(const bf16* __restrict__ in,
                                     const float* __restrict__ w,
                                     bf16* __restrict__ out, int T, int C,
                                     int K) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(T) * C;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / C);
  const int c = static_cast<int>(idx % C);
  const int half_k = K >> 1;
  const float* wc = w + static_cast<size_t>(c) * K;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) {
    const int ti = t + k - half_k;
    if (ti >= 0 && ti < T) {
      acc += __bfloat162float(in[static_cast<size_t>(ti) * C + c]) * wc[k];
    }
  }
  out[idx] = __float2bfloat16_rn(acc);
}

// ======================== QWEN2-7B CUDA KERNELS ========================

// Row-wise dequantization of biased-UINT8 weights -> BF16 for cuBLAS prefill.
__global__ void dequant_u8_to_bf16_kernel(const uint8_t* __restrict__ w_u8,
                                          const float* __restrict__ w_scale,
                                          bf16* __restrict__ out, int rows,
                                          int cols) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / cols);
  const float v = (static_cast<float>(w_u8[idx]) - 128.0f) * w_scale[r];
  out[idx] = __float2bfloat16_rn(v);
}

// Hopper SM90 vectorized W8A16 GEMV for M=1 decode:
// y[out_n] = (W_u8[out_n, in_n] - 128) * scale[out_n] @ x[in_n] + optional bias.
// 1 warp (32 threads) per output row; 8 warps (256 threads) per CTA -> 8 rows/CTA.
__global__ void gemv_w8a16_bf16_kernel(const bf16* __restrict__ x,
                                       const uint8_t* __restrict__ w_u8,
                                       const float* __restrict__ w_scale,
                                       const float* __restrict__ bias,
                                       bf16* __restrict__ out, int in_n,
                                       int out_n) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + wid;
  if (row >= out_n) return;

  const uint8_t* wr = w_u8 + static_cast<size_t>(row) * in_n;
  const int vec_n = in_n >> 4;  // 16 elements per uint4
  const uint4* wv = reinterpret_cast<const uint4*>(wr);
  const uint4* xv = reinterpret_cast<const uint4*>(x);

  float acc = 0.0f;
  for (int i = lane; i < vec_n; i += 32) {
    const uint4 w4 = __ldcs(wv + i);
    const uint4 x0 = __ldg(xv + i * 2 + 0);
    const uint4 x1 = __ldg(xv + i * 2 + 1);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w4);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb0[j]);
      acc = fmaf(static_cast<float>(wb[2 * j + 0]) - 128.0f, xf.x, acc);
      acc = fmaf(static_cast<float>(wb[2 * j + 1]) - 128.0f, xf.y, acc);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb1[j]);
      acc = fmaf(static_cast<float>(wb[8 + 2 * j + 0]) - 128.0f, xf.x, acc);
      acc = fmaf(static_cast<float>(wb[8 + 2 * j + 1]) - 128.0f, xf.y, acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    float val = acc * w_scale[row] + (bias ? bias[row] : 0.0f);
    out[row] = __float2bfloat16_rn(val);
  }
}

// Fused W8A16 GEMV + residual add: dst[row] += (W @ x)[row]
__global__ void gemv_w8a16_res_add_kernel(const bf16* __restrict__ x,
                                          const uint8_t* __restrict__ w_u8,
                                          const float* __restrict__ w_scale,
                                          bf16* __restrict__ dst, int in_n,
                                          int out_n) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + wid;
  if (row >= out_n) return;

  const uint8_t* wr = w_u8 + static_cast<size_t>(row) * in_n;
  const int vec_n = in_n >> 4;
  const uint4* wv = reinterpret_cast<const uint4*>(wr);
  const uint4* xv = reinterpret_cast<const uint4*>(x);

  float acc = 0.0f;
  for (int i = lane; i < vec_n; i += 32) {
    const uint4 w4 = __ldcs(wv + i);
    const uint4 x0 = __ldg(xv + i * 2 + 0);
    const uint4 x1 = __ldg(xv + i * 2 + 1);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w4);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb0[j]);
      acc = fmaf(static_cast<float>(wb[2 * j + 0]) - 128.0f, xf.x, acc);
      acc = fmaf(static_cast<float>(wb[2 * j + 1]) - 128.0f, xf.y, acc);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb1[j]);
      acc = fmaf(static_cast<float>(wb[8 + 2 * j + 0]) - 128.0f, xf.x, acc);
      acc = fmaf(static_cast<float>(wb[8 + 2 * j + 1]) - 128.0f, xf.y, acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    float val = __bfloat162float(dst[row]) + acc * w_scale[row];
    dst[row] = __float2bfloat16_rn(val);
  }
}

// Fused W8A16 Gate + Up + SwiGLU GEMV for M=1 decode (reads x ONCE per row!).
__global__ void gemv_w8a16_swiglu_kernel(const bf16* __restrict__ x,
                                         const uint8_t* __restrict__ wg_u8,
                                         const float* __restrict__ wg_scale,
                                         const uint8_t* __restrict__ wu_u8,
                                         const float* __restrict__ wu_scale,
                                         bf16* __restrict__ out, int in_n,
                                         int out_n) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + wid;
  if (row >= out_n) return;

  const uint4* wgv =
      reinterpret_cast<const uint4*>(wg_u8 + static_cast<size_t>(row) * in_n);
  const uint4* wuv =
      reinterpret_cast<const uint4*>(wu_u8 + static_cast<size_t>(row) * in_n);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const int vec_n = in_n >> 4;

  float ag = 0.0f;
  float au = 0.0f;
  for (int i = lane; i < vec_n; i += 32) {
    const uint4 wg4 = __ldcs(wgv + i);
    const uint4 wu4 = __ldcs(wuv + i);
    const uint4 x0 = __ldg(xv + i * 2 + 0);
    const uint4 x1 = __ldg(xv + i * 2 + 1);
    const uint8_t* gb = reinterpret_cast<const uint8_t*>(&wg4);
    const uint8_t* ub = reinterpret_cast<const uint8_t*>(&wu4);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb0[j]);
      ag = fmaf(static_cast<float>(gb[2 * j + 0]) - 128.0f, xf.x, ag);
      ag = fmaf(static_cast<float>(gb[2 * j + 1]) - 128.0f, xf.y, ag);
      au = fmaf(static_cast<float>(ub[2 * j + 0]) - 128.0f, xf.x, au);
      au = fmaf(static_cast<float>(ub[2 * j + 1]) - 128.0f, xf.y, au);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb1[j]);
      ag = fmaf(static_cast<float>(gb[8 + 2 * j + 0]) - 128.0f, xf.x, ag);
      ag = fmaf(static_cast<float>(gb[8 + 2 * j + 1]) - 128.0f, xf.y, ag);
      au = fmaf(static_cast<float>(ub[8 + 2 * j + 0]) - 128.0f, xf.x, au);
      au = fmaf(static_cast<float>(ub[8 + 2 * j + 1]) - 128.0f, xf.y, au);
    }
  }
  ag = warp_sum(ag);
  au = warp_sum(au);
  if (lane == 0) {
    const float g = ag * wg_scale[row];
    const float u = au * wu_scale[row];
    out[row] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
  }
}

// Fused W8A16 lm_head GEMV + block-level argmax (emits per-block best val & id).
__global__ void lm_head_w8a16_argmax_stage1_kernel(
    const bf16* __restrict__ x, const uint8_t* __restrict__ w_u8,
    const float* __restrict__ w_scale, float* __restrict__ blk_vals,
    int* __restrict__ blk_ids, int in_n, int vocab) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_blk = 64;  // 8 warps * 8 rows/warp
  const int base_row = blockIdx.x * rows_per_blk;
  const int vec_n = in_n >> 4;
  const uint4* xv = reinterpret_cast<const uint4*>(x);

  float best_v = -1e30f;
  int best_id = 0;

  for (int r = base_row + wid; r < base_row + rows_per_blk && r < vocab;
       r += 8) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(r) * in_n);
    float acc = 0.0f;
    for (int i = lane; i < vec_n; i += 32) {
      const uint4 w4 = __ldcs(wv + i);
      const uint4 x0 = __ldg(xv + i * 2 + 0);
      const uint4 x1 = __ldg(xv + i * 2 + 1);
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w4);
      const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb0[j]);
        acc = fmaf(static_cast<float>(wb[2 * j + 0]) - 128.0f, xf.x, acc);
        acc = fmaf(static_cast<float>(wb[2 * j + 1]) - 128.0f, xf.y, acc);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb1[j]);
        acc = fmaf(static_cast<float>(wb[8 + 2 * j + 0]) - 128.0f, xf.x, acc);
        acc = fmaf(static_cast<float>(wb[8 + 2 * j + 1]) - 128.0f, xf.y, acc);
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float logit = acc * w_scale[r];
      if (logit > best_v) {
        best_v = logit;
        best_id = r;
      }
    }
  }

  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[wid] = best_v;
    si[wid] = best_id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bi = si[0];
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > bv) {
        bv = sv[w];
        bi = si[w];
      }
    }
    blk_vals[blockIdx.x] = bv;
    blk_ids[blockIdx.x] = bi;
  }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ vals,
                                     const int* __restrict__ ids, int n,
                                     int* __restrict__ out_id) {
  __shared__ float sv[256];
  __shared__ int si[256];
  const int tid = threadIdx.x;
  float bv = -1e30f;
  int bi = 0;
  for (int i = tid; i < n; i += blockDim.x) {
    if (vals[i] > bv) {
      bv = vals[i];
      bi = ids[i];
    }
  }
  sv[tid] = bv;
  si[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s && sv[tid + s] > sv[tid]) {
      sv[tid] = sv[tid + s];
      si[tid] = si[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) *out_id = si[0];
}

// RMSNorm [rows, H] BF16 -> BF16 (FP32 stats, weight in FP32).
__global__ void rmsnorm_bf16_kernel(const bf16* __restrict__ x,
                                    const float* __restrict__ w,
                                    bf16* __restrict__ out, int H, float eps) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  __shared__ float s_sq[16];

  const bf16* xr = x + static_cast<size_t>(r) * H;
  bf16* orow = out + static_cast<size_t>(r) * H;
  float sq = 0.0f;
  for (int c = tid; c < H; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
  sq = warp_sum(sq);
  if (lane == 0) s_sq[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tq = (lane < nwarps) ? s_sq[lane] : 0.0f;
    tq = warp_sum(tq);
    if (lane == 0) s_sq[0] = rsqrtf(tq / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  for (int c = tid; c < H; c += blockDim.x) {
    orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * w[c]);
  }
}

// NeoX-style RoPE for Q [seq, n_q, D] and K [seq, n_kv, D], then write K/V to
// cache [max_seq, n_kv, D] starting at pos0.
__global__ void rope_and_kv_write_kernel(
    bf16* __restrict__ q, bf16* __restrict__ k, const bf16* __restrict__ v,
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache, int seq_len,
    int pos0, int n_q, int n_kv, int D, float theta) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..D/2-1 (64)
  const int half = D >> 1;
  const int pos = pos0 + t;

  const float freq =
      1.0f / powf(theta, static_cast<float>(2 * d) / static_cast<float>(D));
  const float ang = static_cast<float>(pos) * freq;
  const float cs = cosf(ang);
  const float sn = sinf(ang);

  if (h < n_q) {
    bf16* qh = q + (static_cast<size_t>(t) * n_q + h) * D;
    const float q0 = __bfloat162float(qh[d]);
    const float q1 = __bfloat162float(qh[d + half]);
    qh[d] = __float2bfloat16_rn(q0 * cs - q1 * sn);
    qh[d + half] = __float2bfloat16_rn(q1 * cs + q0 * sn);
  }
  if (h < n_kv) {
    const size_t src_off = (static_cast<size_t>(t) * n_kv + h) * D;
    const size_t dst_off = (static_cast<size_t>(pos) * n_kv + h) * D;
    const float k0 = __bfloat162float(k[src_off + d]);
    const float k1 = __bfloat162float(k[src_off + d + half]);
    k_cache[dst_off + d] = __float2bfloat16_rn(k0 * cs - k1 * sn);
    k_cache[dst_off + d + half] = __float2bfloat16_rn(k1 * cs + k0 * sn);
    v_cache[dst_off + d] = v[src_off + d];
    v_cache[dst_off + d + half] = v[src_off + d + half];
  }
}

// Causal GQA attention for prefill & decode:
// Q: [seq_len, n_q, D=128], K/V cache: [kv_len, n_kv, D=128], Out: [seq_len, n_q, D].
// Grid: (n_q, seq_len), Block: 128 threads (4 warps).
__global__ void gqa_causal_attn_kernel(const bf16* __restrict__ q,
                                       const bf16* __restrict__ k_cache,
                                       const bf16* __restrict__ v_cache,
                                       bf16* __restrict__ out, int pos0,
                                       int n_q, int n_kv, int D) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;     // 0..3
  const int kv_h = h / (n_q / n_kv);
  const int q_pos = pos0 + t;
  const float scale = rsqrtf(static_cast<float>(D));

  const float qv =
      __bfloat162float(q[(static_cast<size_t>(t) * n_q + h) * D + tid]);

  __shared__ float s_dot[4];
  float m_val = -1e30f;
  float l_val = 0.0f;
  float acc = 0.0f;

  for (int kp = 0; kp <= q_pos; ++kp) {
    const size_t kv_off = (static_cast<size_t>(kp) * n_kv + kv_h) * D + tid;
    const float kv = __bfloat162float(k_cache[kv_off]);
    float d_part = warp_sum(qv * kv);
    if (lane == 0) s_dot[wid] = d_part;
    __syncthreads();
    const float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
    __syncthreads();

    const float new_m = fmaxf(m_val, score);
    const float exp_old = (l_val > 0.0f) ? expf(m_val - new_m) : 0.0f;
    const float exp_cur = expf(score - new_m);
    const float vv = __bfloat162float(v_cache[kv_off]);
    acc = acc * exp_old + vv * exp_cur;
    l_val = l_val * exp_old + exp_cur;
    m_val = new_m;
  }

  out[(static_cast<size_t>(t) * n_q + h) * D + tid] =
      __float2bfloat16_rn((l_val > 0.0f) ? (acc / l_val) : 0.0f);
}

// SwiGLU for prefill: out[i] = silu(gate[i]) * up[i]
__global__ void swiglu_bf16_kernel(const bf16* __restrict__ gate,
                                   const bf16* __restrict__ up,
                                   bf16* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
}

// Embedding lookup for single token or small array.
__global__ void embed_lookup_kernel(const bf16* __restrict__ table,
                                    const int* __restrict__ ids,
                                    bf16* __restrict__ out, int n_tok, int H) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(n_tok) * H;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / H);
  const int c = static_cast<int>(idx % H);
  out[idx] = table[static_cast<size_t>(ids[t]) * H + c];
}

// ======================== WEIGHT STRUCTS ========================

struct W8Linear {
  uint8_t* u8 = nullptr;
  float* scale = nullptr;
  float* bias = nullptr;  // optional
  int out_dim = 0;
  int in_dim = 0;
};

struct ConformerLayerW {
  float* ffn1_ln_w = nullptr;
  float* ffn1_ln_b = nullptr;
  bf16* ffn1_w1 = nullptr;
  float* ffn1_b1 = nullptr;
  bf16* ffn1_w2 = nullptr;
  float* ffn1_b2 = nullptr;

  float* ln_q_w = nullptr;
  float* ln_q_b = nullptr;
  float* ln_k_w = nullptr;
  float* ln_k_b = nullptr;
  float* ln_v_w = nullptr;
  float* ln_v_b = nullptr;
  bf16* wq = nullptr;
  bf16* wk = nullptr;
  bf16* wv = nullptr;
  bf16* fc = nullptr;
  bf16* lin_pos = nullptr;
  float* pos_u = nullptr;
  float* pos_v = nullptr;

  float* conv_ln_w = nullptr;
  float* conv_ln_b = nullptr;
  bf16* pw1_w = nullptr;
  float* dw_w = nullptr;
  float* bn_w = nullptr;
  float* bn_b = nullptr;
  bf16* pw2_w = nullptr;

  float* ffn2_ln_w = nullptr;
  float* ffn2_ln_b = nullptr;
  bf16* ffn2_w1 = nullptr;
  float* ffn2_b1 = nullptr;
  bf16* ffn2_w2 = nullptr;
  float* ffn2_b2 = nullptr;

  float* final_ln_w = nullptr;
  float* final_ln_b = nullptr;
};

struct Qwen2LayerW {
  float* input_ln = nullptr;
  float* post_ln = nullptr;
  W8Linear q_proj;
  W8Linear k_proj;
  W8Linear v_proj;
  W8Linear o_proj;
  W8Linear gate_proj;
  W8Linear up_proj;
  W8Linear down_proj;
};

}  // namespace

struct FireRedAsr2Engine::Impl {
  int gpu_id = 0;
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  KaldiFbankFrontend frontend;

  // Dimensions from manifest.json
  int enc_layers = 16;
  int enc_d = 1280;
  int enc_heads = 20;
  int enc_dhead = 64;
  int enc_ffn = 5120;
  int enc_conv_k = 33;
  int enc_ctx = 7;
  int adapter_ds = 2;

  int llm_layers = 28;
  int llm_h = 3584;
  int llm_inter = 18944;
  int llm_nq = 28;
  int llm_nkv = 4;
  int llm_d = 128;
  int llm_vocab = 152064;
  float llm_eps = 1e-6f;
  float llm_theta = 1000000.0f;
  std::vector<int> prompt_prefix;
  std::vector<int> prompt_suffix;
  std::vector<int> eos_ids;

  // Owned GPU weight allocations (freed on destruction)
  std::vector<void*> owned_ptrs;

  // Encoder weights
  float* conv0_w = nullptr;
  float* conv0_b = nullptr;
  float* conv2_w = nullptr;
  float* conv2_b = nullptr;
  bf16* sub_out_w = nullptr;
  float* sub_out_b = nullptr;
  bf16* pe_bf16 = nullptr;
  int pe_tmax = 0;
  std::vector<ConformerLayerW> conf_layers;
  bf16* adp_w1 = nullptr;
  float* adp_b1 = nullptr;
  bf16* adp_w2 = nullptr;
  float* adp_b2 = nullptr;

  // LLM weights
  bf16* embed_tokens = nullptr;
  std::vector<Qwen2LayerW> qwen_layers;
  float* final_norm = nullptr;
  W8Linear lm_head;

  // Reusable scratch buffers
  DevBuf d_fbank;
  DevBuf d_c1;
  DevBuf d_c2;
  DevBuf d_sub_in;
  DevBuf d_mask;
  DevBuf d_enc_x;
  DevBuf d_enc_t1;
  DevBuf d_enc_t2;
  DevBuf d_enc_q;
  DevBuf d_enc_k;
  DevBuf d_enc_v;
  DevBuf d_enc_p;
  DevBuf d_enc_att;
  DevBuf d_enc_ffn;
  DevBuf d_enc_glu;
  DevBuf d_adp1;
  DevBuf d_adp2;

  DevBuf d_llm_x;
  DevBuf d_llm_norm;
  DevBuf d_llm_q;
  DevBuf d_llm_k;
  DevBuf d_llm_v;
  DevBuf d_llm_att;
  DevBuf d_llm_gate;
  DevBuf d_llm_up;
  DevBuf d_llm_deq;
  DevBuf d_k_cache;
  DevBuf d_v_cache;
  DevBuf d_ids;
  DevBuf d_blk_vals;
  DevBuf d_blk_ids;
  DevBuf d_out_id;
  int kv_cap = 0;

  template <typename T>
  T* upload_tensor(const MmapSafeTensors& st, const std::string& name) {
    const auto& info = st.info(name);
    void* p = nullptr;
    FR2_CUDA_CHECK(cudaMalloc(&p, info.nbytes));
    FR2_CUDA_CHECK(
        cudaMemcpy(p, st.bytes(name), info.nbytes, cudaMemcpyHostToDevice));
    owned_ptrs.push_back(p);
    return static_cast<T*>(p);
  }

  W8Linear upload_w8(const MmapSafeTensors& st, const std::string& base,
                     bool with_bias = false) {
    W8Linear w;
    const auto& info = st.info(base + ".u8");
    w.out_dim = static_cast<int>(info.shape[0]);
    w.in_dim = static_cast<int>(info.shape[1]);
    w.u8 = upload_tensor<uint8_t>(st, base + ".u8");
    w.scale = upload_tensor<float>(st, base + ".scale");
    if (with_bias) {
      std::string bname = base;
      const size_t pos = bname.rfind(".weight");
      if (pos != std::string::npos) bname.replace(pos, 7, ".bias");
      w.bias = upload_tensor<float>(st, bname);
    }
    return w;
  }

  // Row-major BF16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T via cuBLAS col-major.
  void gemm_bf16_nt(const bf16* A, const bf16* B, bf16* C, int M, int N,
                    int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    FR2_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A,
        CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void linear_w8_prefill(const bf16* A, const W8Linear& W, bf16* C, int M) {
    const size_t n = static_cast<size_t>(W.out_dim) * W.in_dim;
    d_llm_deq.ensure(n * sizeof(bf16));
    const int blk = 256;
    const int grid = static_cast<int>((n + blk - 1) / blk);
    dequant_u8_to_bf16_kernel<<<grid, blk, 0, stream>>>(
        W.u8, W.scale, d_llm_deq.as<bf16>(), W.out_dim, W.in_dim);
    gemm_bf16_nt(A, d_llm_deq.as<bf16>(), C, M, W.out_dim, W.in_dim);
    if (W.bias != nullptr) {
      const size_t tot = static_cast<size_t>(M) * W.out_dim;
      add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                 stream>>>(C, W.bias, M, W.out_dim, 0);
    }
  }

  void linear_w8_decode(const bf16* x, const W8Linear& W, bf16* out) {
    const int grid = (W.out_dim + 7) / 8;
    gemv_w8a16_bf16_kernel<<<grid, 256, 0, stream>>>(
        x, W.u8, W.scale, W.bias, out, W.in_dim, W.out_dim);
  }

  void linear_w8_decode_res_add(const bf16* x, const W8Linear& W, bf16* dst) {
    const int grid = (W.out_dim + 7) / 8;
    gemv_w8a16_res_add_kernel<<<grid, 256, 0, stream>>>(
        x, W.u8, W.scale, dst, W.in_dim, W.out_dim);
  }

  void ensure_kv_cache(int max_seq) {
    if (max_seq <= kv_cap) return;
    kv_cap = std::max(max_seq + 64, 512);
    const size_t layer_elems =
        static_cast<size_t>(kv_cap) * llm_nkv * llm_d;
    const size_t total_bytes =
        static_cast<size_t>(llm_layers) * layer_elems * sizeof(bf16);
    d_k_cache.ensure(total_bytes);
    d_v_cache.ensure(total_bytes);
  }

  void load(const std::string& dir, int gpu) {
    gpu_id = gpu;
    FR2_CUDA_CHECK(cudaSetDevice(gpu_id));
    FR2_CUDA_CHECK(cudaStreamCreate(&stream));
    FR2_CUBLAS_CHECK(cublasCreate(&cublas));
    FR2_CUBLAS_CHECK(cublasSetStream(cublas, stream));

    std::ifstream mf(dir + "/manifest.json");
    if (!mf) {
      throw std::runtime_error("FireRedASR2: missing manifest.json in " + dir);
    }
    auto j = nlohmann::json::parse(mf);
    if (j.value("format", "") != "firered_asr2_llm_native_v1") {
      throw std::runtime_error("FireRedASR2: unsupported manifest format");
    }

    const auto& je = j.at("encoder");
    enc_layers = je.at("n_layers").get<int>();
    enc_d = je.at("d_model").get<int>();
    enc_heads = je.at("n_heads").get<int>();
    enc_dhead = je.at("d_head").get<int>();
    enc_ffn = je.at("ffn_dim").get<int>();
    enc_conv_k = je.at("conv_kernel_size").get<int>();
    enc_ctx = je.at("subsampling_context").get<int>();
    adapter_ds = je.at("adapter_downsample_rate").get<int>();

    const auto& jl = j.at("llm");
    llm_layers = jl.at("num_hidden_layers").get<int>();
    llm_h = jl.at("hidden_size").get<int>();
    llm_inter = jl.at("intermediate_size").get<int>();
    llm_nq = jl.at("num_attention_heads").get<int>();
    llm_nkv = jl.at("num_key_value_heads").get<int>();
    llm_d = jl.at("head_dim").get<int>();
    llm_vocab = jl.at("vocab_size").get<int>();
    llm_eps = jl.at("rms_norm_eps").get<float>();
    llm_theta = jl.at("rope_theta").get<float>();
    prompt_prefix = jl.at("prompt_prefix_ids").get<std::vector<int>>();
    prompt_suffix = jl.at("prompt_suffix_ids").get<std::vector<int>>();
    eos_ids = jl.at("eos_token_ids").get<std::vector<int>>();

    // 1. Load encoder + CMVN + Adapter
    MmapSafeTensors enc_st(dir + "/" + j.at("encoder_file").get<std::string>());
    {
      const auto* mp = static_cast<const float*>(enc_st.bytes("cmvn.mean"));
      const auto* sp = static_cast<const float*>(enc_st.bytes("cmvn.inv_std"));
      frontend.set_cmvn(std::vector<float>(mp, mp + 80),
                        std::vector<float>(sp, sp + 80));
    }

    conv0_w = upload_tensor<float>(enc_st, "encoder.input_preprocessor.conv.0.weight");
    conv0_b = upload_tensor<float>(enc_st, "encoder.input_preprocessor.conv.0.bias");
    conv2_w = upload_tensor<float>(enc_st, "encoder.input_preprocessor.conv.2.weight");
    conv2_b = upload_tensor<float>(enc_st, "encoder.input_preprocessor.conv.2.bias");
    sub_out_w = upload_tensor<bf16>(enc_st, "encoder.input_preprocessor.out.weight");
    sub_out_b = upload_tensor<float>(enc_st, "encoder.input_preprocessor.out.bias");

    // Convert positional_encoding.pe (1, 9999, 1280) FP32 -> BF16 on GPU.
    {
      const auto& pe_info = enc_st.info("encoder.positional_encoding.pe");
      pe_tmax = static_cast<int>(pe_info.shape[1]);
      const size_t n = static_cast<size_t>(pe_tmax) * enc_d;
      DevBuf tmp_pe;
      tmp_pe.ensure(n * sizeof(float));
      FR2_CUDA_CHECK(cudaMemcpy(tmp_pe.ptr,
                                enc_st.bytes("encoder.positional_encoding.pe"),
                                n * sizeof(float), cudaMemcpyHostToDevice));
      void* p = nullptr;
      FR2_CUDA_CHECK(cudaMalloc(&p, n * sizeof(bf16)));
      owned_ptrs.push_back(p);
      pe_bf16 = static_cast<bf16*>(p);
      f32_to_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
          tmp_pe.as<float>(), pe_bf16, n);
      FR2_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    conf_layers.resize(enc_layers);
    for (int l = 0; l < enc_layers; ++l) {
      const std::string p = "encoder.layer_stack." + std::to_string(l) + ".";
      auto& c = conf_layers[l];
      c.ffn1_ln_w = upload_tensor<float>(enc_st, p + "ffn1.net.0.weight");
      c.ffn1_ln_b = upload_tensor<float>(enc_st, p + "ffn1.net.0.bias");
      c.ffn1_w1 = upload_tensor<bf16>(enc_st, p + "ffn1.net.1.weight");
      c.ffn1_b1 = upload_tensor<float>(enc_st, p + "ffn1.net.1.bias");
      c.ffn1_w2 = upload_tensor<bf16>(enc_st, p + "ffn1.net.4.weight");
      c.ffn1_b2 = upload_tensor<float>(enc_st, p + "ffn1.net.4.bias");

      c.ln_q_w = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_q.weight");
      c.ln_q_b = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_q.bias");
      c.ln_k_w = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_k.weight");
      c.ln_k_b = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_k.bias");
      c.ln_v_w = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_v.weight");
      c.ln_v_b = upload_tensor<float>(enc_st, p + "mhsa.layer_norm_v.bias");
      c.wq = upload_tensor<bf16>(enc_st, p + "mhsa.w_qs.weight");
      c.wk = upload_tensor<bf16>(enc_st, p + "mhsa.w_ks.weight");
      c.wv = upload_tensor<bf16>(enc_st, p + "mhsa.w_vs.weight");
      c.fc = upload_tensor<bf16>(enc_st, p + "mhsa.fc.weight");
      c.lin_pos = upload_tensor<bf16>(enc_st, p + "mhsa.linear_pos.weight");
      c.pos_u = upload_tensor<float>(enc_st, p + "mhsa.pos_bias_u");
      c.pos_v = upload_tensor<float>(enc_st, p + "mhsa.pos_bias_v");

      c.conv_ln_w = upload_tensor<float>(enc_st, p + "conv.pre_layer_norm.weight");
      c.conv_ln_b = upload_tensor<float>(enc_st, p + "conv.pre_layer_norm.bias");
      c.pw1_w = upload_tensor<bf16>(enc_st, p + "conv.pointwise_conv1.weight");
      c.dw_w = upload_tensor<float>(enc_st, p + "conv.depthwise_conv.weight");
      c.bn_w = upload_tensor<float>(enc_st, p + "conv.batch_norm.weight");
      c.bn_b = upload_tensor<float>(enc_st, p + "conv.batch_norm.bias");
      c.pw2_w = upload_tensor<bf16>(enc_st, p + "conv.pointwise_conv2.weight");

      c.ffn2_ln_w = upload_tensor<float>(enc_st, p + "ffn2.net.0.weight");
      c.ffn2_ln_b = upload_tensor<float>(enc_st, p + "ffn2.net.0.bias");
      c.ffn2_w1 = upload_tensor<bf16>(enc_st, p + "ffn2.net.1.weight");
      c.ffn2_b1 = upload_tensor<float>(enc_st, p + "ffn2.net.1.bias");
      c.ffn2_w2 = upload_tensor<bf16>(enc_st, p + "ffn2.net.4.weight");
      c.ffn2_b2 = upload_tensor<float>(enc_st, p + "ffn2.net.4.bias");

      c.final_ln_w = upload_tensor<float>(enc_st, p + "layer_norm.weight");
      c.final_ln_b = upload_tensor<float>(enc_st, p + "layer_norm.bias");
    }

    adp_w1 = upload_tensor<bf16>(enc_st, "encoder_projector.linear1.weight");
    adp_b1 = upload_tensor<float>(enc_st, "encoder_projector.linear1.bias");
    adp_w2 = upload_tensor<bf16>(enc_st, "encoder_projector.linear2.weight");
    adp_b2 = upload_tensor<float>(enc_st, "encoder_projector.linear2.bias");

    // 2. Load merged-LoRA W8A16 Qwen2-7B-Instruct weights
    MmapSafeTensors llm_st(dir + "/" + j.at("llm_file").get<std::string>());
    embed_tokens = upload_tensor<bf16>(llm_st, "model.embed_tokens.weight");
    qwen_layers.resize(llm_layers);
    for (int l = 0; l < llm_layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      auto& ql = qwen_layers[l];
      ql.input_ln = upload_tensor<float>(llm_st, p + "input_layernorm.weight");
      ql.post_ln =
          upload_tensor<float>(llm_st, p + "post_attention_layernorm.weight");
      ql.q_proj = upload_w8(llm_st, p + "self_attn.q_proj.weight", true);
      ql.k_proj = upload_w8(llm_st, p + "self_attn.k_proj.weight", true);
      ql.v_proj = upload_w8(llm_st, p + "self_attn.v_proj.weight", true);
      ql.o_proj = upload_w8(llm_st, p + "self_attn.o_proj.weight", false);
      ql.gate_proj = upload_w8(llm_st, p + "mlp.gate_proj.weight", false);
      ql.up_proj = upload_w8(llm_st, p + "mlp.up_proj.weight", false);
      ql.down_proj = upload_w8(llm_st, p + "mlp.down_proj.weight", false);
    }
    final_norm = upload_tensor<float>(llm_st, "model.norm.weight");
    lm_head = upload_w8(llm_st, "lm_head.weight", false);

    // Pre-allocate argmax scratch
    const int n_blks = (llm_vocab + 63) / 64;
    d_blk_vals.ensure(static_cast<size_t>(n_blks) * sizeof(float));
    d_blk_ids.ensure(static_cast<size_t>(n_blks) * sizeof(int));
    d_out_id.ensure(sizeof(int));
    ensure_kv_cache(1024);
  }

  ~Impl() {
    if (gpu_id >= 0) (void)cudaSetDevice(gpu_id);
    if (cublas != nullptr) cublasDestroy(cublas);
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* p : owned_ptrs) cudaFree(p);
  }

  // Runs Conformer Encoder + 2x Adapter -> speech embeddings in d_adp2 [S, llm_h].
  int encode_speech(const FbankFeatures& feat) {
    const int T = feat.num_frames;
    const int T_pad = T + (enc_ctx - 1);  // T + 6
    const int F0 = 80;
    const int T1 = (T_pad - 3) / 2 + 1;
    const int F1 = (F0 - 3) / 2 + 1;      // 39
    const int T2 = (T1 - 3) / 2 + 1;
    const int F2 = (F1 - 3) / 2 + 1;      // 19
    if (T2 < adapter_ds) return 0;

    // Upload padded Fbank [T_pad, 80] + subsampled valid mask [T2]
    std::vector<float> h_pad(static_cast<size_t>(T_pad) * F0, 0.0f);
    std::memcpy(h_pad.data(), feat.data.data(),
                static_cast<size_t>(T) * F0 * sizeof(float));
    std::vector<uint8_t> h_mask(T2, 0);
    for (int t = 0; t < T2; ++t) {
      h_mask[t] = (4 * t < T) ? 1 : 0;
    }

    d_fbank.ensure(h_pad.size() * sizeof(float));
    d_mask.ensure(T2);
    FR2_CUDA_CHECK(cudaMemcpyAsync(d_fbank.ptr, h_pad.data(),
                                   h_pad.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    FR2_CUDA_CHECK(cudaMemcpyAsync(d_mask.ptr, h_mask.data(), T2,
                                   cudaMemcpyHostToDevice, stream));

    // Conv2dSubsampling
    d_c1.ensure(static_cast<size_t>(32) * T1 * F1 * sizeof(float));
    d_c2.ensure(static_cast<size_t>(32) * T2 * F2 * sizeof(float));
    d_sub_in.ensure(static_cast<size_t>(T2) * 32 * F2 * sizeof(bf16));
    {
      const size_t n1 = static_cast<size_t>(32) * T1 * F1;
      conv2d_k3_s2_relu_kernel<<<static_cast<int>((n1 + 255) / 256), 256, 0,
                                 stream>>>(d_fbank.as<float>(), conv0_w,
                                           conv0_b, d_c1.as<float>(), 1, T_pad,
                                           F0, 32, T1, F1);
      const size_t n2 = static_cast<size_t>(32) * T2 * F2;
      conv2d_k3_s2_relu_kernel<<<static_cast<int>((n2 + 255) / 256), 256, 0,
                                 stream>>>(d_c1.as<float>(), conv2_w, conv2_b,
                                           d_c2.as<float>(), 32, T1, F1, 32, T2,
                                           F2);
      subsampling_pack_kernel<<<static_cast<int>((n2 + 255) / 256), 256, 0,
                                stream>>>(d_c2.as<float>(), d_sub_in.as<bf16>(),
                                          32, T2, F2);
    }

    const size_t enc_bytes = static_cast<size_t>(T2) * enc_d * sizeof(bf16);
    const size_t ffn_bytes = static_cast<size_t>(T2) * enc_ffn * sizeof(bf16);
    const size_t glu_bytes =
        static_cast<size_t>(T2) * (enc_d * 2) * sizeof(bf16);
    const int P_len = 2 * T2 - 1;
    d_enc_x.ensure(enc_bytes);
    d_enc_t1.ensure(enc_bytes);
    d_enc_t2.ensure(enc_bytes);
    d_enc_q.ensure(enc_bytes);
    d_enc_k.ensure(enc_bytes);
    d_enc_v.ensure(enc_bytes);
    d_enc_p.ensure(static_cast<size_t>(P_len) * enc_d * sizeof(bf16));
    d_enc_att.ensure(enc_bytes);
    d_enc_ffn.ensure(ffn_bytes);
    d_enc_glu.ensure(glu_bytes);

    // Linear(608 -> 1280) + bias
    gemm_bf16_nt(d_sub_in.as<bf16>(), sub_out_w, d_enc_x.as<bf16>(), T2, enc_d,
                 32 * F2);
    {
      const size_t tot = static_cast<size_t>(T2) * enc_d;
      add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                 stream>>>(d_enc_x.as<bf16>(), sub_out_b, T2,
                                           enc_d, 0);
    }

    // Hard bounds check: positional encoding table has pe_tmax entries centered
    // at pe_tmax / 2, requiring (pe_tmax / 2 - T2 + 1) >= 0 and
    // (pe_tmax / 2 + T2 - 1) < pe_tmax. Never allow signed-to-size_t underflow.
    const int max_t2 = (pe_tmax - 1) / 2;
    if (T2 > max_t2) {
      throw std::runtime_error("FireRedASR2: encoder frames T2=" +
                               std::to_string(T2) + " exceeds pe_tmax limit " +
                               std::to_string(max_t2));
    }

    const bf16* pos_emb =
        pe_bf16 + static_cast<size_t>(pe_tmax / 2 - T2 + 1) * enc_d;
    const uint8_t* mask_ptr = d_mask.as<uint8_t>();

    // 16 Conformer layers
    for (int l = 0; l < enc_layers; ++l) {
      const auto& c = conf_layers[l];

      // 1. FFN1: x = x + 0.5 * ffn1.net(x)
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.ffn1_ln_w, c.ffn1_ln_b, nullptr,
          d_enc_t1.as<bf16>(), enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.ffn1_w1, d_enc_ffn.as<bf16>(), T2,
                   enc_ffn, enc_d);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_ffn;
        add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_ffn.as<bf16>(), c.ffn1_b1,
                                             T2, enc_ffn, 2);  // Swish
      }
      gemm_bf16_nt(d_enc_ffn.as<bf16>(), c.ffn1_w2, d_enc_t2.as<bf16>(), T2,
                   enc_d, enc_ffn);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_d;
        residual_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_x.as<bf16>(),
                                             d_enc_t2.as<bf16>(), c.ffn1_b2,
                                             nullptr, T2, enc_d, 0.5f);
      }

      // 2. RelPos MHSA
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.ln_q_w, c.ln_q_b, nullptr, d_enc_t1.as<bf16>(),
          enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.wq, d_enc_q.as<bf16>(), T2, enc_d,
                   enc_d);
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.ln_k_w, c.ln_k_b, nullptr, d_enc_t1.as<bf16>(),
          enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.wk, d_enc_k.as<bf16>(), T2, enc_d,
                   enc_d);
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.ln_v_w, c.ln_v_b, nullptr, d_enc_t1.as<bf16>(),
          enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.wv, d_enc_v.as<bf16>(), T2, enc_d,
                   enc_d);
      gemm_bf16_nt(pos_emb, c.lin_pos, d_enc_p.as<bf16>(), P_len, enc_d, enc_d);

      conformer_relpos_attn_kernel<<<dim3(enc_heads, T2), enc_dhead, 0,
                                     stream>>>(
          d_enc_q.as<bf16>(), d_enc_k.as<bf16>(), d_enc_v.as<bf16>(),
          d_enc_p.as<bf16>(), c.pos_u, c.pos_v, mask_ptr, d_enc_att.as<bf16>(),
          T2, enc_heads, enc_dhead);
      gemm_bf16_nt(d_enc_att.as<bf16>(), c.fc, d_enc_t2.as<bf16>(), T2, enc_d,
                   enc_d);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_d;
        residual_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_x.as<bf16>(),
                                             d_enc_t2.as<bf16>(), nullptr,
                                             nullptr, T2, enc_d, 1.0f);
      }

      // 3. Conformer Convolution Module
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.conv_ln_w, c.conv_ln_b, mask_ptr,
          d_enc_t1.as<bf16>(), enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.pw1_w, d_enc_ffn.as<bf16>(), T2,
                   enc_d * 4, enc_d);
      {
        const size_t tot = static_cast<size_t>(T2) * (enc_d * 2);
        glu_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                          stream>>>(d_enc_ffn.as<bf16>(), d_enc_glu.as<bf16>(),
                                    T2, enc_d * 2);
        dwconv1d_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                               stream>>>(d_enc_glu.as<bf16>(), c.dw_w,
                                         d_enc_ffn.as<bf16>(), T2, enc_d * 2,
                                         enc_conv_k);
      }
      // Note: FireRedASR2 ConformerConvolution.batch_norm is nn.LayerNorm(2560)!
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_ffn.as<bf16>(), c.bn_w, c.bn_b, nullptr, d_enc_glu.as<bf16>(),
          enc_d * 2, 1e-5f, true);  // + Swish
      gemm_bf16_nt(d_enc_glu.as<bf16>(), c.pw2_w, d_enc_t2.as<bf16>(), T2,
                   enc_d, enc_d * 2);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_d;
        residual_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_x.as<bf16>(),
                                             d_enc_t2.as<bf16>(), nullptr,
                                             mask_ptr, T2, enc_d, 1.0f);
      }

      // 4. FFN2 + Final LayerNorm
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.ffn2_ln_w, c.ffn2_ln_b, nullptr,
          d_enc_t1.as<bf16>(), enc_d, 1e-5f, false);
      gemm_bf16_nt(d_enc_t1.as<bf16>(), c.ffn2_w1, d_enc_ffn.as<bf16>(), T2,
                   enc_ffn, enc_d);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_ffn;
        add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_ffn.as<bf16>(), c.ffn2_b1,
                                             T2, enc_ffn, 2);
      }
      gemm_bf16_nt(d_enc_ffn.as<bf16>(), c.ffn2_w2, d_enc_t2.as<bf16>(), T2,
                   enc_d, enc_ffn);
      {
        const size_t tot = static_cast<size_t>(T2) * enc_d;
        residual_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_enc_x.as<bf16>(),
                                             d_enc_t2.as<bf16>(), c.ffn2_b2,
                                             nullptr, T2, enc_d, 0.5f);
      }
      layernorm_bf16_kernel<<<T2, 256, 0, stream>>>(
          d_enc_x.as<bf16>(), c.final_ln_w, c.final_ln_b, nullptr,
          d_enc_t1.as<bf16>(), enc_d, 1e-5f, false);
      std::swap(d_enc_x, d_enc_t1);
    }

    // Adapter: stack 2 consecutive frames -> [S, 2560] -> [S, 3584] ReLU -> [S, 3584]
    const int S = T2 / adapter_ds;
    d_adp1.ensure(static_cast<size_t>(S) * llm_h * sizeof(bf16));
    d_adp2.ensure(static_cast<size_t>(S) * llm_h * sizeof(bf16));
    gemm_bf16_nt(d_enc_x.as<bf16>(), adp_w1, d_adp1.as<bf16>(), S, llm_h,
                 enc_d * adapter_ds);
    {
      const size_t tot = static_cast<size_t>(S) * llm_h;
      add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                 stream>>>(d_adp1.as<bf16>(), adp_b1, S, llm_h,
                                           1);  // ReLU
    }
    gemm_bf16_nt(d_adp1.as<bf16>(), adp_w2, d_adp2.as<bf16>(), S, llm_h, llm_h);
    {
      const size_t tot = static_cast<size_t>(S) * llm_h;
      add_bias_act_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                 stream>>>(d_adp2.as<bf16>(), adp_b2, S, llm_h,
                                           0);
    }
    return S;
  }

  // Forward pass through all 28 Qwen2 layers for [seq_len, llm_h] at position pos0.
  void llm_forward(int seq_len, int pos0) {
    const size_t layer_kv_elems =
        static_cast<size_t>(kv_cap) * llm_nkv * llm_d;
    const bool is_decode = (seq_len == 1);

    for (int l = 0; l < llm_layers; ++l) {
      const auto& ql = qwen_layers[l];
      bf16* kc = d_k_cache.as<bf16>() + static_cast<size_t>(l) * layer_kv_elems;
      bf16* vc = d_v_cache.as<bf16>() + static_cast<size_t>(l) * layer_kv_elems;

      rmsnorm_bf16_kernel<<<seq_len, 256, 0, stream>>>(
          d_llm_x.as<bf16>(), ql.input_ln, d_llm_norm.as<bf16>(), llm_h,
          llm_eps);

      if (is_decode) {
        linear_w8_decode(d_llm_norm.as<bf16>(), ql.q_proj, d_llm_q.as<bf16>());
        linear_w8_decode(d_llm_norm.as<bf16>(), ql.k_proj, d_llm_k.as<bf16>());
        linear_w8_decode(d_llm_norm.as<bf16>(), ql.v_proj, d_llm_v.as<bf16>());
      } else {
        linear_w8_prefill(d_llm_norm.as<bf16>(), ql.q_proj, d_llm_q.as<bf16>(),
                          seq_len);
        linear_w8_prefill(d_llm_norm.as<bf16>(), ql.k_proj, d_llm_k.as<bf16>(),
                          seq_len);
        linear_w8_prefill(d_llm_norm.as<bf16>(), ql.v_proj, d_llm_v.as<bf16>(),
                          seq_len);
      }

      rope_and_kv_write_kernel<<<dim3(seq_len, llm_nq), llm_d / 2, 0, stream>>>(
          d_llm_q.as<bf16>(), d_llm_k.as<bf16>(), d_llm_v.as<bf16>(), kc, vc,
          seq_len, pos0, llm_nq, llm_nkv, llm_d, llm_theta);

      gqa_causal_attn_kernel<<<dim3(llm_nq, seq_len), llm_d, 0, stream>>>(
          d_llm_q.as<bf16>(), kc, vc, d_llm_att.as<bf16>(), pos0, llm_nq,
          llm_nkv, llm_d);

      if (is_decode) {
        linear_w8_decode_res_add(d_llm_att.as<bf16>(), ql.o_proj,
                                 d_llm_x.as<bf16>());
      } else {
        linear_w8_prefill(d_llm_att.as<bf16>(), ql.o_proj,
                          d_llm_norm.as<bf16>(), seq_len);
        const size_t tot = static_cast<size_t>(seq_len) * llm_h;
        residual_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0,
                                   stream>>>(d_llm_x.as<bf16>(),
                                             d_llm_norm.as<bf16>(), nullptr,
                                             nullptr, seq_len, llm_h, 1.0f);
      }

      rmsnorm_bf16_kernel<<<seq_len, 256, 0, stream>>>(
          d_llm_x.as<bf16>(), ql.post_ln, d_llm_norm.as<bf16>(), llm_h,
          llm_eps);

      if (is_decode) {
        const int g_mlp = (llm_inter + 7) / 8;
        gemv_w8a16_swiglu_kernel<<<g_mlp, 256, 0, stream>>>(
            d_llm_norm.as<bf16>(), ql.gate_proj.u8, ql.gate_proj.scale,
            ql.up_proj.u8, ql.up_proj.scale, d_llm_gate.as<bf16>(), llm_h,
            llm_inter);
        linear_w8_decode_res_add(d_llm_gate.as<bf16>(), ql.down_proj,
                                 d_llm_x.as<bf16>());
      } else {
        linear_w8_prefill(d_llm_norm.as<bf16>(), ql.gate_proj,
                          d_llm_gate.as<bf16>(), seq_len);
        linear_w8_prefill(d_llm_norm.as<bf16>(), ql.up_proj,
                          d_llm_up.as<bf16>(), seq_len);
        const size_t tot_m = static_cast<size_t>(seq_len) * llm_inter;
        swiglu_bf16_kernel<<<static_cast<int>((tot_m + 255) / 256), 256, 0,
                             stream>>>(d_llm_gate.as<bf16>(),
                                       d_llm_up.as<bf16>(),
                                       d_llm_gate.as<bf16>(), tot_m);
        linear_w8_prefill(d_llm_gate.as<bf16>(), ql.down_proj,
                          d_llm_norm.as<bf16>(), seq_len);
        const size_t tot_h = static_cast<size_t>(seq_len) * llm_h;
        residual_add_bf16_kernel<<<static_cast<int>((tot_h + 255) / 256), 256,
                                   0, stream>>>(d_llm_x.as<bf16>(),
                                                d_llm_norm.as<bf16>(), nullptr,
                                                nullptr, seq_len, llm_h, 1.0f);
      }
    }
  }

  int sample_greedy(const bf16* hidden_last) {
    rmsnorm_bf16_kernel<<<1, 256, 0, stream>>>(
        hidden_last, final_norm, d_llm_norm.as<bf16>(), llm_h, llm_eps);
    const int n_blks = (llm_vocab + 63) / 64;
    lm_head_w8a16_argmax_stage1_kernel<<<n_blks, 256, 0, stream>>>(
        d_llm_norm.as<bf16>(), lm_head.u8, lm_head.scale,
        d_blk_vals.as<float>(), d_blk_ids.as<int>(), llm_h, llm_vocab);
    argmax_stage2_kernel<<<1, 256, 0, stream>>>(
        d_blk_vals.as<float>(), d_blk_ids.as<int>(), n_blks,
        d_out_id.as<int>());
    int tok = 0;
    FR2_CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_id.ptr, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    FR2_CUDA_CHECK(cudaStreamSynchronize(stream));
    return tok;
  }

  bool is_eos(int tok) const {
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
  }
};

bool FireRedAsr2Engine::is_firered_asr2_dir(const std::string& model_dir) {
  std::ifstream mf(model_dir + "/manifest.json");
  if (!mf) return false;
  try {
    auto j = nlohmann::json::parse(mf);
    return j.value("format", "") == "firered_asr2_llm_native_v1";
  } catch (...) {
    return false;
  }
}

FireRedAsr2Engine::FireRedAsr2Engine(const std::string& model_dir, int gpu_id)
    : impl_(std::make_unique<Impl>()) {
  impl_->load(model_dir, gpu_id);
}

FireRedAsr2Engine::~FireRedAsr2Engine() = default;

int FireRedAsr2Engine::gpu_id() const { return impl_->gpu_id; }

std::vector<int> FireRedAsr2Engine::transcribe_tokens(
    const std::vector<float>& samples_16k, int max_new_tokens,
    const AbortCallback& aborted) {
  FR2_CUDA_CHECK(cudaSetDevice(impl_->gpu_id));
  if (aborted && aborted()) throw RequestAborted("before_fbank");

  // FireRedASR2-LLM is trained on <=60s utterances and its relative positional
  // table covers at most (pe_tmax - 1)/2 subsampled frames (~200s). Bound any
  // oversized input cleanly to the trailing 60s window so long ambient-noise
  // captures never underflow pe_bf16 or trigger sticky CUDA illegal accesses.
  constexpr size_t kMaxUtteranceSamples = 16000u * 60u;
  const FbankFeatures feat =
      (samples_16k.size() > kMaxUtteranceSamples)
          ? impl_->frontend.compute(std::vector<float>(
                samples_16k.end() -
                    static_cast<std::ptrdiff_t>(kMaxUtteranceSamples),
                samples_16k.end()))
          : impl_->frontend.compute(samples_16k);
  if (feat.num_frames < 1) return {};

  const int S = impl_->encode_speech(feat);
  if (S < 1) return {};
  if (aborted && aborted()) throw RequestAborted("after_encoder");

  const int n_pre = static_cast<int>(impl_->prompt_prefix.size());
  const int n_suf = static_cast<int>(impl_->prompt_suffix.size());
  const int L0 = n_pre + S + n_suf;
  const int limit =
      std::max(1, std::min(max_new_tokens > 0 ? max_new_tokens : 256,
                           std::max(S, 32)));

  impl_->ensure_kv_cache(L0 + limit + 4);
  impl_->d_llm_x.ensure(static_cast<size_t>(L0) * impl_->llm_h * sizeof(bf16));
  impl_->d_llm_norm.ensure(static_cast<size_t>(L0) * impl_->llm_h * sizeof(bf16));
  impl_->d_llm_q.ensure(static_cast<size_t>(L0) * impl_->llm_h * sizeof(bf16));
  impl_->d_llm_k.ensure(static_cast<size_t>(L0) * impl_->llm_nkv * impl_->llm_d *
                        sizeof(bf16));
  impl_->d_llm_v.ensure(static_cast<size_t>(L0) * impl_->llm_nkv * impl_->llm_d *
                        sizeof(bf16));
  impl_->d_llm_att.ensure(static_cast<size_t>(L0) * impl_->llm_h * sizeof(bf16));
  impl_->d_llm_gate.ensure(static_cast<size_t>(L0) * impl_->llm_inter *
                           sizeof(bf16));
  impl_->d_llm_up.ensure(static_cast<size_t>(L0) * impl_->llm_inter *
                         sizeof(bf16));

  // Build prompt embeddings: [prefix_embeds, speech_features, suffix_embeds]
  std::vector<int> h_ids;
  h_ids.insert(h_ids.end(), impl_->prompt_prefix.begin(),
               impl_->prompt_prefix.end());
  h_ids.insert(h_ids.end(), impl_->prompt_suffix.begin(),
               impl_->prompt_suffix.end());
  impl_->d_ids.ensure(h_ids.size() * sizeof(int));
  FR2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_ids.ptr, h_ids.data(),
                                 h_ids.size() * sizeof(int),
                                 cudaMemcpyHostToDevice, impl_->stream));
  {
    const size_t n1 = static_cast<size_t>(n_pre) * impl_->llm_h;
    embed_lookup_kernel<<<static_cast<int>((n1 + 255) / 256), 256, 0,
                          impl_->stream>>>(impl_->embed_tokens,
                                           impl_->d_ids.as<int>(),
                                           impl_->d_llm_x.as<bf16>(), n_pre,
                                           impl_->llm_h);
    FR2_CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_llm_x.as<bf16>() + static_cast<size_t>(n_pre) * impl_->llm_h,
        impl_->d_adp2.ptr,
        static_cast<size_t>(S) * impl_->llm_h * sizeof(bf16),
        cudaMemcpyDeviceToDevice, impl_->stream));
    const size_t n2 = static_cast<size_t>(n_suf) * impl_->llm_h;
    embed_lookup_kernel<<<static_cast<int>((n2 + 255) / 256), 256, 0,
                          impl_->stream>>>(
        impl_->embed_tokens, impl_->d_ids.as<int>() + n_pre,
        impl_->d_llm_x.as<bf16>() +
            static_cast<size_t>(n_pre + S) * impl_->llm_h,
        n_suf, impl_->llm_h);
  }

  // Prefill
  impl_->llm_forward(L0, 0);
  int next_tok = impl_->sample_greedy(
      impl_->d_llm_x.as<bf16>() + static_cast<size_t>(L0 - 1) * impl_->llm_h);

  std::vector<int> out;
  out.reserve(limit);
  int cur_pos = L0;

  int repeat_run = 0;
  int last_tok = -1;
  for (int step = 0; step < limit; ++step) {
    if (impl_->is_eos(next_tok)) break;
    if (next_tok == last_tok) {
      if (++repeat_run >= 4) break;
    } else {
      last_tok = next_tok;
      repeat_run = 1;
    }
    out.push_back(next_tok);
    if (static_cast<int>(out.size()) >= limit) break;
    if (aborted && aborted()) throw RequestAborted("decode_step");

    FR2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_ids.ptr, &next_tok, sizeof(int),
                                   cudaMemcpyHostToDevice, impl_->stream));
    embed_lookup_kernel<<<(impl_->llm_h + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->embed_tokens, impl_->d_ids.as<int>(), impl_->d_llm_x.as<bf16>(),
        1, impl_->llm_h);
    impl_->llm_forward(1, cur_pos);
    next_tok = impl_->sample_greedy(impl_->d_llm_x.as<bf16>());
    ++cur_pos;
  }

  return out;
}

}  // namespace umminfer::firered_asr2
