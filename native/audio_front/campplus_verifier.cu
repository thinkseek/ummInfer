// SPDX-License-Identifier: Apache-2.0
// Pure C++20/CUDA SM90 implementation of Alibaba 3D-Speaker CAM++ (192-dim).
#include "campplus_verifier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kaldi_fbank.hpp"
#include "safetensors_f32.hpp"

namespace umminfer::audio_front {
namespace {

#define CAMP_CUDA_CHECK(call)                                                  \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      throw std::runtime_error(std::string("CAM++ CUDA error: ") +             \
                               cudaGetErrorString(_e));                        \
    }                                                                          \
  } while (0)

#define CAMP_CUBLAS_CHECK(call)                                                \
  do {                                                                         \
    cublasStatus_t _s = (call);                                                \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                         \
      throw std::runtime_error("CAM++ cuBLAS error code " +                    \
                               std::to_string(static_cast<int>(_s)));          \
    }                                                                          \
  } while (0)

// Folded Conv2d (3x3 or 1x1) + optional residual add + optional ReLU.
// Layout: [C, H, W] where H = freq, W = time.
__global__ void conv2d_fused_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    const float* __restrict__ b,
                                    const float* __restrict__ residual,
                                    float* __restrict__ y,
                                    int c_in, int h_in, int w_in,
                                    int c_out, int h_out, int w_out,
                                    int kh, int kw, int sh, int sw,
                                    int ph, int pw, bool apply_relu) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = c_out * h_out * w_out;
  if (idx >= total) return;
  const int ow = idx % w_out;
  const int tmp = idx / w_out;
  const int oh = tmp % h_out;
  const int co = tmp / h_out;

  float acc = b[co];
  const int w_stride_ci = kh * kw;
  const int w_stride_co = c_in * w_stride_ci;
  const float* w_co = w + co * w_stride_co;

  for (int ci = 0; ci < c_in; ++ci) {
    const float* x_ci = x + ci * (h_in * w_in);
    const float* w_c = w_co + ci * w_stride_ci;
    for (int r = 0; r < kh; ++r) {
      const int ih = oh * sh + r - ph;
      if (ih < 0 || ih >= h_in) continue;
      for (int s = 0; s < kw; ++s) {
        const int iw = ow * sw + s - pw;
        if (iw < 0 || iw >= w_in) continue;
        acc += x_ci[ih * w_in + iw] * w_c[r * kw + s];
      }
    }
  }
  if (residual != nullptr) acc += residual[idx];
  if (apply_relu && acc < 0.0f) acc = 0.0f;
  y[idx] = acc;
}

// BatchNorm1d + optional ReLU on [C, T] using precomputed scale & shift:
//   y[c, t] = relu(x[c, t] * scale[c] + shift[c])
__global__ void bn1d_relu_kernel(const float* __restrict__ x,
                                 const float* __restrict__ scale,
                                 const float* __restrict__ shift,
                                 float* __restrict__ y,
                                 int C, int T, bool apply_relu) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * T) return;
  const int c = idx / T;
  float v = x[idx] * scale[c] + shift[c];
  if (apply_relu && v < 0.0f) v = 0.0f;
  y[idx] = v;
}

// Conv1d with arbitrary kernel_size, stride, padding, dilation + optional fused
// bias/scale/shift + ReLU (used for TDNNLayer and CAMLayer::linear_local).
__global__ void conv1d_kernel(const float* __restrict__ x,
                              const float* __restrict__ w,
                              const float* __restrict__ bias,
                              float* __restrict__ y,
                              int c_in, int t_in, int c_out, int t_out,
                              int k, int stride, int pad, int dilation,
                              bool apply_relu) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= c_out * t_out) return;
  const int ot = idx % t_out;
  const int co = idx / t_out;
  float acc = bias != nullptr ? bias[co] : 0.0f;
  const float* w_co = w + co * (c_in * k);
  for (int ci = 0; ci < c_in; ++ci) {
    const float* x_ci = x + ci * t_in;
    const float* wc = w_co + ci * k;
    for (int r = 0; r < k; ++r) {
      const int it = ot * stride + r * dilation - pad;
      if (it >= 0 && it < t_in) acc += x_ci[it] * wc[r];
    }
  }
  if (apply_relu && acc < 0.0f) acc = 0.0f;
  y[idx] = acc;
}

// CAMLayer context pooling: context[c, t] = mean_T(x[c, :]) + seg_avg100(x[c, t]).
__global__ void cam_context_pool_kernel(const float* __restrict__ x,
                                        float* __restrict__ ctx,
                                        int C, int T) {
  const int c = blockIdx.x;
  if (c >= C) return;
  const float* xc = x + c * T;
  float* cc = ctx + c * T;

  // Compute global mean for channel c using warp/block reduction.
  __shared__ float s_sum[256];
  float local_sum = 0.0f;
  for (int t = threadIdx.x; t < T; t += blockDim.x) local_sum += xc[t];
  s_sum[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float gmean = s_sum[0] / static_cast<float>(T);

  // Segment average pooling (seg_len = 100, ceil_mode = True).
  constexpr int kSeg = 100;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    const int s0 = (t / kSeg) * kSeg;
    const int s1 = (s0 + kSeg < T) ? (s0 + kSeg) : T;
    float s = 0.0f;
    for (int j = s0; j < s1; ++j) s += xc[j];
    cc[t] = gmean + s / static_cast<float>(s1 - s0);
  }
}

// Add channel bias + ReLU on [C, T].
__global__ void add_bias_relu_kernel(float* __restrict__ x,
                                     const float* __restrict__ b,
                                     int C, int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * T) return;
  const int c = idx / T;
  float v = x[idx] + b[c];
  x[idx] = v > 0.0f ? v : 0.0f;
}

// Fused CAM gate multiply: out[c, t] = y[c, t] * sigmoid(m[c, t] + b[c]).
__global__ void cam_gate_mul_kernel(const float* __restrict__ y,
                                    const float* __restrict__ m,
                                    const float* __restrict__ b,
                                    float* __restrict__ out,
                                    int C, int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * T) return;
  const int c = idx / T;
  const float gate = 1.0f / (1.0f + expf(-(m[idx] + b[c])));
  out[idx] = y[idx] * gate;
}

// Statistics pooling: [C, T] -> [2*C] = [mean(C), unbiased_std(C)].
__global__ void stats_pool_kernel(const float* __restrict__ x,
                                  float* __restrict__ out, int C, int T) {
  const int c = blockIdx.x;
  if (c >= C) return;
  const float* xc = x + c * T;
  __shared__ double s_sum[256];
  double acc = 0.0;
  for (int t = threadIdx.x; t < T; t += blockDim.x) acc += xc[t];
  s_sum[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  const double mean = s_sum[0] / static_cast<double>(T);

  double vacc = 0.0;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    const double d = static_cast<double>(xc[t]) - mean;
    vacc += d * d;
  }
  s_sum[threadIdx.x] = vacc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double denom = T > 1 ? static_cast<double>(T - 1) : 1.0;
    out[c] = static_cast<float>(mean);
    out[C + c] = static_cast<float>(sqrt(s_sum[0] / denom));
  }
}

struct DevBuf {
  float* ptr = nullptr;
  size_t count = 0;

  void alloc(size_t n) {
    if (n <= count && ptr != nullptr) return;
    free();
    if (n == 0) return;
    CAMP_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    count = n;
  }
  void upload(const std::vector<float>& host) {
    alloc(host.size());
    if (!host.empty()) {
      CAMP_CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));
    }
  }
  void free() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }
  ~DevBuf() { free(); }
};

struct BnDev {
  DevBuf scale;
  DevBuf shift;

  void load(const SafetensorsF32& st, const std::string& prefix, bool affine) {
    const auto& rm = st.at(prefix + ".running_mean").data;
    const auto& rv = st.at(prefix + ".running_var").data;
    const size_t C = rm.size();
    std::vector<float> sc(C), sh(C);
    if (affine) {
      const auto& w = st.at(prefix + ".weight").data;
      const auto& b = st.at(prefix + ".bias").data;
      for (size_t c = 0; c < C; ++c) {
        sc[c] = w[c] / std::sqrt(rv[c] + 1e-5f);
        sh[c] = b[c] - rm[c] * sc[c];
      }
    } else {
      for (size_t c = 0; c < C; ++c) {
        sc[c] = 1.0f / std::sqrt(rv[c] + 1e-5f);
        sh[c] = -rm[c] * sc[c];
      }
    }
    scale.upload(sc);
    shift.upload(sh);
  }
};

struct FoldedConvDev {
  DevBuf w;
  DevBuf b;
  int c_out = 0;
  int c_in = 0;
  int kh = 1;
  int kw = 1;

  // Folds Conv (no bias) + BatchNorm (affine=true) into w, b.
  void load_folded(const SafetensorsF32& st, const std::string& conv_w_key,
                   const std::string& bn_prefix) {
    const auto& cw = st.at(conv_w_key);
    const auto& bw = st.at(bn_prefix + ".weight").data;
    const auto& bb = st.at(bn_prefix + ".bias").data;
    const auto& bm = st.at(bn_prefix + ".running_mean").data;
    const auto& bv = st.at(bn_prefix + ".running_var").data;
    c_out = static_cast<int>(cw.shape[0]);
    c_in = static_cast<int>(cw.shape[1]);
    kh = cw.shape.size() >= 3 ? static_cast<int>(cw.shape[2]) : 1;
    kw = cw.shape.size() >= 4 ? static_cast<int>(cw.shape[3]) : 1;
    const size_t stride = cw.numel() / static_cast<size_t>(c_out);
    std::vector<float> wf = cw.data;
    std::vector<float> bf(static_cast<size_t>(c_out));
    for (int co = 0; co < c_out; ++co) {
      const float s = bw[co] / std::sqrt(bv[co] + 1e-5f);
      bf[co] = bb[co] - bm[co] * s;
      float* row = wf.data() + static_cast<size_t>(co) * stride;
      for (size_t i = 0; i < stride; ++i) row[i] *= s;
    }
    w.upload(wf);
    b.upload(bf);
  }
};

struct ResBlockDev {
  FoldedConvDev conv1;
  FoldedConvDev conv2;
  bool has_shortcut = false;
  FoldedConvDev shortcut;
  int stride_h = 1;

  void load(const SafetensorsF32& st, const std::string& prefix, int sh) {
    stride_h = sh;
    conv1.load_folded(st, prefix + ".conv1.weight", prefix + ".bn1");
    conv2.load_folded(st, prefix + ".conv2.weight", prefix + ".bn2");
    if (st.has(prefix + ".shortcut.0.weight")) {
      has_shortcut = true;
      shortcut.load_folded(st, prefix + ".shortcut.0.weight",
                           prefix + ".shortcut.1");
    }
  }
};

struct CamLayerDev {
  BnDev bn1;
  DevBuf lin1_w;       // [128, in_ch]
  BnDev bn2;
  DevBuf local_w;      // [32, 128, 3]
  DevBuf cam_lin1_w;   // [64, 128]
  DevBuf cam_lin1_b;   // [64]
  DevBuf cam_lin2_w;   // [32, 64]
  DevBuf cam_lin2_b;   // [32]
  int in_ch = 0;
  int dilation = 1;

  void load(const SafetensorsF32& st, const std::string& prefix, int d) {
    dilation = d;
    bn1.load(st, prefix + ".nonlinear1.batchnorm", true);
    const auto& l1 = st.at(prefix + ".linear1.weight");
    in_ch = static_cast<int>(l1.shape[1]);
    lin1_w.upload(l1.data);
    bn2.load(st, prefix + ".nonlinear2.batchnorm", true);
    local_w.upload(st.at(prefix + ".cam_layer.linear_local.weight").data);
    cam_lin1_w.upload(st.at(prefix + ".cam_layer.linear1.weight").data);
    cam_lin1_b.upload(st.at(prefix + ".cam_layer.linear1.bias").data);
    cam_lin2_w.upload(st.at(prefix + ".cam_layer.linear2.weight").data);
    cam_lin2_b.upload(st.at(prefix + ".cam_layer.linear2.bias").data);
  }
};

struct TransitDev {
  BnDev bn;
  DevBuf w;  // [out_ch, in_ch]
  int in_ch = 0;
  int out_ch = 0;

  void load(const SafetensorsF32& st, const std::string& prefix) {
    bn.load(st, prefix + ".nonlinear.batchnorm", true);
    const auto& lw = st.at(prefix + ".linear.weight");
    out_ch = static_cast<int>(lw.shape[0]);
    in_ch = static_cast<int>(lw.shape[1]);
    w.upload(lw.data);
  }
};

}  // namespace

struct CampplusVerifier::Impl {
  int gpu = 0;
  bool is_loaded = false;
  cublasHandle_t cublas = nullptr;
  cudaStream_t stream = nullptr;
  KaldiFbank80 fbank;

  // FCM head
  FoldedConvDev head_conv1;
  ResBlockDev head_l1[2];
  ResBlockDev head_l2[2];
  FoldedConvDev head_conv2;

  // TDNN entry (320 -> 128, k=5, s=2, p=2)
  FoldedConvDev tdnn;

  // 3 Dense-TDNN blocks + 3 transits
  std::vector<CamLayerDev> blocks[3];
  TransitDev transits[3];

  // Tail
  BnDev out_bn;
  DevBuf dense_w;   // [192, 1024]
  BnDev dense_bn;   // affine=false (running_mean/running_var only)

  // Reusable device workspaces (grown lazily to max observed T).
  mutable int cap_t = 0;
  mutable DevBuf d_fbank;    // [80, T]
  mutable DevBuf d_fcm_a;    // [32, 80, T]
  mutable DevBuf d_fcm_b;    // [32, 80, T]
  mutable DevBuf d_fcm_sc;   // [32, 40, T]
  mutable DevBuf d_dense;    // [1024, T1]
  mutable DevBuf d_bn_tmp;   // [1024, T1]
  mutable DevBuf d_mid;      // [128, T1]
  mutable DevBuf d_ctx;      // [128, T1]
  mutable DevBuf d_cam64;    // [64, T1]
  mutable DevBuf d_cam32;    // [32, T1]
  mutable DevBuf d_local32;  // [32, T1]
  mutable DevBuf d_stats;    // [1024]
  mutable DevBuf d_embed;    // [192]

  // Enrolled speaker state.
  bool has_enrolled = false;
  float thresh = kDefaultThreshold;
  std::array<float, kEmbedDim> enrolled_embed{};

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
  }

  void ensure_workspace(int T) const {
    if (T <= cap_t) return;
    cap_t = std::max(T, 512);
    const int T1 = (cap_t + 1) / 2;
    d_fbank.alloc(static_cast<size_t>(80) * cap_t);
    d_fcm_a.alloc(static_cast<size_t>(32) * 80 * cap_t);
    d_fcm_b.alloc(static_cast<size_t>(32) * 80 * cap_t);
    d_fcm_sc.alloc(static_cast<size_t>(32) * 40 * cap_t);
    d_dense.alloc(static_cast<size_t>(1024) * T1);
    d_bn_tmp.alloc(static_cast<size_t>(1024) * T1);
    d_mid.alloc(static_cast<size_t>(128) * T1);
    d_ctx.alloc(static_cast<size_t>(128) * T1);
    d_cam64.alloc(static_cast<size_t>(64) * T1);
    d_cam32.alloc(static_cast<size_t>(32) * T1);
    d_local32.alloc(static_cast<size_t>(32) * T1);
    d_stats.alloc(1024);
    d_embed.alloc(kEmbedDim);
  }

  void load(const std::string& path, int device) {
    gpu = device;
    CAMP_CUDA_CHECK(cudaSetDevice(gpu));
    if (!stream) CAMP_CUDA_CHECK(cudaStreamCreate(&stream));
    if (!cublas) {
      CAMP_CUBLAS_CHECK(cublasCreate(&cublas));
      CAMP_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    }

    SafetensorsF32 st;
    st.load(path);

    head_conv1.load_folded(st, "head.conv1.weight", "head.bn1");
    head_l1[0].load(st, "head.layer1.0", 2);
    head_l1[1].load(st, "head.layer1.1", 1);
    head_l2[0].load(st, "head.layer2.0", 2);
    head_l2[1].load(st, "head.layer2.1", 1);
    head_conv2.load_folded(st, "head.conv2.weight", "head.bn2");

    tdnn.load_folded(st, "xvector.tdnn.linear.weight",
                     "xvector.tdnn.nonlinear.batchnorm");

    const int counts[3] = {12, 24, 16};
    const int dils[3] = {1, 2, 2};
    for (int b = 0; b < 3; ++b) {
      blocks[b].resize(static_cast<size_t>(counts[b]));
      for (int i = 0; i < counts[b]; ++i) {
        const std::string p = "xvector.block" + std::to_string(b + 1) +
                              ".tdnnd" + std::to_string(i + 1);
        blocks[b][i].load(st, p, dils[b]);
      }
      transits[b].load(st, "xvector.transit" + std::to_string(b + 1));
    }

    out_bn.load(st, "xvector.out_nonlinear.batchnorm", true);
    dense_w.upload(st.at("xvector.dense.linear.weight").data);
    dense_bn.load(st, "xvector.dense.nonlinear.batchnorm", false);

    ensure_workspace(512);
    is_loaded = true;
  }

  // Row-major GEMM: C[M, N] = A[M, K] * B[K, N].
  void sgemm_rm(const float* A, const float* B, float* C, int M, int N,
                int K) const {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CAMP_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                  &alpha, B, N, A, K, &beta, C, N));
  }

  void run_conv2d(const float* x, const FoldedConvDev& c, const float* res,
                  float* y, int h_in, int w_in, int sh, bool relu) const {
    const int h_out = (h_in + 2 * (c.kh / 2) - c.kh) / sh + 1;
    const int w_out = w_in;
    const int total = c.c_out * h_out * w_out;
    const int threads = 256;
    const int blocks_n = (total + threads - 1) / threads;
    conv2d_fused_kernel<<<blocks_n, threads, 0, stream>>>(
        x, c.w.ptr, c.b.ptr, res, y, c.c_in, h_in, w_in, c.c_out, h_out, w_out,
        c.kh, c.kw, sh, 1, c.kh / 2, c.kw / 2, relu);
  }

  void run_resblock(const ResBlockDev& rb, const float* x, float* tmp,
                    float* sc_buf, float* out, int h_in, int T) const {
    const int h_out = (h_in + 2 - 3) / rb.stride_h + 1;
    run_conv2d(x, rb.conv1, nullptr, tmp, h_in, T, rb.stride_h, true);
    const float* res_ptr = x;
    if (rb.has_shortcut) {
      run_conv2d(x, rb.shortcut, nullptr, sc_buf, h_in, T, rb.stride_h, false);
      res_ptr = sc_buf;
    }
    run_conv2d(tmp, rb.conv2, res_ptr, out, h_out, T, 1, true);
  }

  bool extract_embedding(const float* pcm_16k, size_t n,
                         std::array<float, kEmbedDim>& out_embed,
                         double* elapsed_ms) const {
    if (!is_loaded || pcm_16k == nullptr || n < kMinVerifySamples) return false;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> fb_tf;
    const int T = fbank.compute(pcm_16k, n, fb_tf, /*apply_cmn=*/true);
    if (T < 10) return false;

    // Transpose [T, 80] -> [80, T].
    std::vector<float> fb_ft(static_cast<size_t>(80) * T);
    for (int t = 0; t < T; ++t) {
      for (int f = 0; f < 80; ++f) {
        fb_ft[static_cast<size_t>(f) * T + t] =
            fb_tf[static_cast<size_t>(t) * 80 + f];
      }
    }

    CAMP_CUDA_CHECK(cudaSetDevice(gpu));
    ensure_workspace(T);
    CAMP_CUDA_CHECK(cudaMemcpyAsync(d_fbank.ptr, fb_ft.data(),
                                    fb_ft.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));

    // 1. FCM head: [1, 80, T] -> [32, 10, T] == [320, T].
    run_conv2d(d_fbank.ptr, head_conv1, nullptr, d_fcm_a.ptr, 80, T, 1, true);
    run_resblock(head_l1[0], d_fcm_a.ptr, d_fcm_b.ptr, d_fcm_sc.ptr,
                 d_fcm_a.ptr, 80, T);
    run_resblock(head_l1[1], d_fcm_a.ptr, d_fcm_b.ptr, d_fcm_sc.ptr,
                 d_fcm_a.ptr, 40, T);
    run_resblock(head_l2[0], d_fcm_a.ptr, d_fcm_b.ptr, d_fcm_sc.ptr,
                 d_fcm_a.ptr, 40, T);
    run_resblock(head_l2[1], d_fcm_a.ptr, d_fcm_b.ptr, d_fcm_sc.ptr,
                 d_fcm_a.ptr, 20, T);
    run_conv2d(d_fcm_a.ptr, head_conv2, nullptr, d_fcm_b.ptr, 20, T, 2, true);
    // d_fcm_b now holds [320, T].

    // 2. TDNN entry: [320, T] -> [128, T1], k=5, s=2, p=2.
    const int T1 = (T + 1) / 2;
    {
      const int total = 128 * T1;
      conv1d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          d_fcm_b.ptr, tdnn.w.ptr, tdnn.b.ptr, d_dense.ptr, 320, T, 128, T1, 5,
          2, 2, 1, true);
    }

    // 3. 3 Dense-TDNN blocks + 3 transits.
    auto run_bn1d = [&](const float* src, const BnDev& bn, float* dst, int C,
                        int len, bool relu) {
      const int total = C * len;
      bn1d_relu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          src, bn.scale.ptr, bn.shift.ptr, dst, C, len, relu);
    };

    for (int b = 0; b < 3; ++b) {
      for (const auto& layer : blocks[b]) {
        const int C = layer.in_ch;
        // nonlinear1 -> linear1 (1x1 Conv1d: [128, C] * [C, T1])
        run_bn1d(d_dense.ptr, layer.bn1, d_bn_tmp.ptr, C, T1, true);
        sgemm_rm(layer.lin1_w.ptr, d_bn_tmp.ptr, d_mid.ptr, 128, T1, C);
        // nonlinear2 -> [128, T1] in-place into d_mid
        run_bn1d(d_mid.ptr, layer.bn2, d_mid.ptr, 128, T1, true);
        // CAM local branch: Conv1d(128->32, k=3, p=d, d=d)
        {
          const int total = 32 * T1;
          conv1d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
              d_mid.ptr, layer.local_w.ptr, nullptr, d_local32.ptr, 128, T1, 32,
              T1, 3, 1, layer.dilation, layer.dilation, false);
        }
        // CAM context branch: global mean + seg_avg100 -> lin1+relu -> lin2+sig
        cam_context_pool_kernel<<<128, 256, 0, stream>>>(d_mid.ptr, d_ctx.ptr,
                                                         128, T1);
        sgemm_rm(layer.cam_lin1_w.ptr, d_ctx.ptr, d_cam64.ptr, 64, T1, 128);
        add_bias_relu_kernel<<<(64 * T1 + 255) / 256, 256, 0, stream>>>(
            d_cam64.ptr, layer.cam_lin1_b.ptr, 64, T1);
        sgemm_rm(layer.cam_lin2_w.ptr, d_cam64.ptr, d_cam32.ptr, 32, T1, 64);
        // Write gated [32, T1] directly at d_dense + C * T1 (zero-copy concat!).
        cam_gate_mul_kernel<<<(32 * T1 + 255) / 256, 256, 0, stream>>>(
            d_local32.ptr, d_cam32.ptr, layer.cam_lin2_b.ptr,
            d_dense.ptr + static_cast<size_t>(C) * T1, 32, T1);
      }
      // Transit: BN-ReLU(in_ch) -> Conv1d(out_ch, in_ch, k=1) into d_dense.
      const auto& tr = transits[b];
      run_bn1d(d_dense.ptr, tr.bn, d_bn_tmp.ptr, tr.in_ch, T1, true);
      sgemm_rm(tr.w.ptr, d_bn_tmp.ptr, d_dense.ptr, tr.out_ch, T1, tr.in_ch);
    }

    // 4. out_nonlinear (BN-ReLU 512) -> StatsPool [1024] -> dense [192] -> BN.
    run_bn1d(d_dense.ptr, out_bn, d_dense.ptr, 512, T1, true);
    stats_pool_kernel<<<512, 256, 0, stream>>>(d_dense.ptr, d_stats.ptr, 512,
                                               T1);
    sgemm_rm(dense_w.ptr, d_stats.ptr, d_embed.ptr, kEmbedDim, 1, 1024);
    run_bn1d(d_embed.ptr, dense_bn, d_embed.ptr, kEmbedDim, 1, false);

    CAMP_CUDA_CHECK(cudaMemcpyAsync(out_embed.data(), d_embed.ptr,
                                    kEmbedDim * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
    CAMP_CUDA_CHECK(cudaStreamSynchronize(stream));

    // L2 normalize.
    double norm2 = 0.0;
    for (float v : out_embed) norm2 += static_cast<double>(v) * v;
    if (!(norm2 > 1e-12)) return false;
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
    for (float& v : out_embed) v *= inv_norm;

    if (elapsed_ms != nullptr) {
      *elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    }
    return true;
  }
};

CampplusVerifier::CampplusVerifier() : impl_(std::make_unique<Impl>()) {}
CampplusVerifier::~CampplusVerifier() = default;

void CampplusVerifier::load(const std::string& safetensors_path, int gpu) {
  impl_->load(safetensors_path, gpu);
}
bool CampplusVerifier::loaded() const { return impl_->is_loaded; }

bool CampplusVerifier::extract_embedding(
    const float* pcm_16k, size_t n, std::array<float, kEmbedDim>& out_embed,
    double* elapsed_ms) const {
  return impl_->extract_embedding(pcm_16k, n, out_embed, elapsed_ms);
}

float CampplusVerifier::cosine(const std::array<float, kEmbedDim>& a,
                               const std::array<float, kEmbedDim>& b) {
  double dot = 0.0;
  for (int i = 0; i < kEmbedDim; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(std::clamp(dot, -1.0, 1.0));
}

bool CampplusVerifier::enroll_f32(const float* pcm_16k, size_t n) {
  if (!impl_->is_loaded || pcm_16k == nullptr || n < kMinEnrollSamples) {
    return false;
  }
  // Reject digital silence before enrolling.
  double energy = 0.0;
  for (size_t i = 0; i < n; ++i) energy += static_cast<double>(pcm_16k[i]) * pcm_16k[i];
  if (std::sqrt(energy / static_cast<double>(n)) < 0.005) return false;

  std::array<float, kEmbedDim> emb{};
  if (!impl_->extract_embedding(pcm_16k, n, emb, nullptr)) return false;
  impl_->enrolled_embed = emb;
  impl_->has_enrolled = true;
  return true;
}

duplex::SpeakerMatch CampplusVerifier::verify_f32(const float* pcm_16k,
                                                  size_t n,
                                                  double* elapsed_ms) const {
  duplex::SpeakerMatch out{};
  out.threshold = impl_->thresh;
  if (!impl_->has_enrolled) {
    out.accepted = false;
    out.score = 0.0f;
    return out;
  }
  std::array<float, kEmbedDim> emb{};
  if (!impl_->extract_embedding(pcm_16k, n, emb, elapsed_ms)) {
    out.accepted = false;
    out.score = 0.0f;
    return out;
  }
  out.score = cosine(impl_->enrolled_embed, emb);
  out.accepted = out.score >= impl_->thresh;
  return out;
}

bool CampplusVerifier::enroll(const int16_t* pcm, size_t n, int sample_rate) {
  if (pcm == nullptr || sample_rate != kSampleRate || n < kMinEnrollSamples) {
    return false;
  }
  std::vector<float> f32(n);
  constexpr float kScale = 1.0f / 32768.0f;
  for (size_t i = 0; i < n; ++i) f32[i] = static_cast<float>(pcm[i]) * kScale;
  return enroll_f32(f32.data(), f32.size());
}

duplex::SpeakerMatch CampplusVerifier::verify(const int16_t* pcm, size_t n,
                                              int sample_rate) const {
  duplex::SpeakerMatch out{};
  out.threshold = impl_->thresh;
  if (pcm == nullptr || sample_rate != kSampleRate || !impl_->has_enrolled) {
    return out;
  }
  std::vector<float> f32(n);
  constexpr float kScale = 1.0f / 32768.0f;
  for (size_t i = 0; i < n; ++i) f32[i] = static_cast<float>(pcm[i]) * kScale;
  return verify_f32(f32.data(), f32.size());
}

void CampplusVerifier::clear() {
  impl_->has_enrolled = false;
  impl_->enrolled_embed.fill(0.0f);
}

bool CampplusVerifier::enrolled() const { return impl_->has_enrolled; }

void CampplusVerifier::set_threshold(float threshold) {
  impl_->thresh = std::clamp(threshold, 0.20f, 0.95f);
}

float CampplusVerifier::threshold() const { return impl_->thresh; }

}  // namespace umminfer::audio_front
