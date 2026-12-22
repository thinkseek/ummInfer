// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA 32-layer DeepSeek-V4.1 Vision ViT + 2-layer Aligner.
// Exact math match to inference/vision.py & inference/image_processor.py:
//   - RMSNorm eps=1e-6 (FP32 variance, BF16 output)
//   - 2D NeoX half-split RoPE (rope_dim=32, theta=10000)
//   - Full bidirectional FlashAttention (scale=1/sqrt(64), FP32 online softmax)
//   - SwiGLU MLP (no bias, chunk(2) -> silu(gate) * up)
//   - Aligner 3x3 unfold in exact channel-first [c, dy, dx] order + exact erf GELU
#include "dsv41_vision.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace umminfer::deepseek_v41 {
namespace {

#define DSV41_CUDA_CHECK(expr)                                               \
  do {                                                                       \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
      std::ostringstream _oss;                                               \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "        \
           << cudaGetErrorString(_e);                                        \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

#define DSV41_CUBLAS_CHECK(expr)                                             \
  do {                                                                       \
    cublasStatus_t _s = (expr);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
      std::ostringstream _oss;                                               \
      _oss << "cuBLASLt error at " << __FILE__ << ":" << __LINE__            \
           << ": status=" << static_cast<int>(_s);                           \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

// ---- Host PIL-compatible bicubic resize & pad -------------------------------

inline double bicubic_filter(double x) {
  x = std::fabs(x);
  if (x < 1.0) {
    return ((1.5 * x - 2.5) * x) * x + 1.0;  // Catmull-Rom a = -0.5
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

struct ResampleTap {
  int start = 0;
  int count = 0;
  std::vector<float> weights;
};

// Flat, cache-friendly tap table: weights for output i occupy
// weights[offset[i] .. offset[i] + count[i]). Summation order is identical
// to the per-tap vector form (ascending source index).
struct FlatTaps {
  std::vector<int> start;
  std::vector<int> count;
  std::vector<int> offset;
  std::vector<float> weights;
};

FlatTaps compute_bicubic_taps_flat(int src_len, int dst_len) {
  const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
  const double filter_scale = std::max(1.0, scale);
  const double support = 2.0 * filter_scale;

  FlatTaps taps;
  taps.start.resize(dst_len);
  taps.count.resize(dst_len);
  taps.offset.resize(dst_len);
  for (int i = 0; i < dst_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale;
    int xmin = std::max(0, static_cast<int>(std::floor(center - support)));
    int xmax = std::min(src_len, static_cast<int>(std::ceil(center + support)));
    if (xmax <= xmin) {
      xmin = std::clamp(static_cast<int>(center), 0, src_len - 1);
      xmax = xmin + 1;
    }
    const int count = xmax - xmin;
    taps.start[i] = xmin;
    taps.count[i] = count;
    taps.offset[i] = static_cast<int>(taps.weights.size());
    double wsum = 0.0;
    for (int x = xmin; x < xmax; ++x) {
      const double w = bicubic_filter(((static_cast<double>(x) + 0.5) - center) /
                                       filter_scale);
      taps.weights.push_back(static_cast<float>(w));
      wsum += w;
    }
    if (wsum != 0.0) {
      const float inv = static_cast<float>(1.0 / wsum);
      for (int k = 0; k < count; ++k) taps.weights[taps.offset[i] + k] *= inv;
    }
  }
  return taps;
}

// Taps depend only on (src_len, dst_len); identical video frames reuse them.
const FlatTaps& cached_bicubic_taps(int src_len, int dst_len) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, FlatTaps> cache;
  const std::pair<int, int> key{src_len, dst_len};
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(key);
  if (it == cache.end()) {
    it = cache.emplace(key, compute_bicubic_taps_flat(src_len, dst_len)).first;
  }
  return it->second;
}

// Persistent worker pool for the separable CPU resize/patchify passes. Row
// tasks are independent and keep their serial accumulation order, so results
// are bit-identical to the serial loop; the pool avoids per-frame thread
// creation on the TTFT critical path.
class RowPool {
 public:
  static RowPool& instance() {
    static RowPool pool;
    return pool;
  }

  template <class F>
  void map(int n, F&& fn) {
    if (n <= 0) return;
    if (n == 1) {
      fn(0);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = std::function<void(int)>(std::forward<F>(fn));
      total_ = n;
      next_ = 0;
      done_ = 0;
      ++generation_;
    }
    cv_.notify_all();
    // The calling thread steals rows too.
    for (;;) {
      int i;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (next_ >= total_) break;
        i = next_++;
      }
      job_(i);
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return done_ >= workers_; });
  }

 private:
  RowPool() {
    unsigned hw = std::thread::hardware_concurrency();
    workers_ = std::min<int>(hw ? static_cast<int>(hw) : 4, 16);
    threads_.reserve(workers_);
    for (int i = 0; i < workers_; ++i) {
      threads_.emplace_back([this] { worker(); });
    }
  }
  ~RowPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_.notify_all();
    for (std::thread& t : threads_) t.join();
  }
  RowPool(const RowPool&) = delete;
  RowPool& operator=(const RowPool&) = delete;

  void worker() {
    int seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
      }
      for (;;) {
        int i;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (next_ >= total_) break;
          i = next_++;
        }
        job_(i);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++done_;
      }
      done_cv_.notify_one();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> threads_;
  std::function<void(int)> job_;
  int workers_ = 4;
  int total_ = 0;
  int next_ = 0;
  int done_ = 0;
  int generation_ = 0;
  bool stop_ = false;
};

// Row-parallel dispatch for the separable resize passes.
template <class F>
void parallel_rows(int rows, F&& row_fn) {
  RowPool::instance().map(rows, std::forward<F>(row_fn));
}

std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src, int src_h,
                                        int src_w, int dst_h, int dst_w) {
  if (src_h == dst_h && src_w == dst_w) {
    return std::vector<uint8_t>(
        src, src + static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * 3);
  }
  const FlatTaps& x_taps = cached_bicubic_taps(src_w, dst_w);
  const FlatTaps& y_taps = cached_bicubic_taps(src_h, dst_h);

  // Horizontal pass into FP32 [src_h, dst_w, 3].
  std::vector<float> tmp(static_cast<size_t>(src_h) *
                         static_cast<size_t>(dst_w) * 3);
  parallel_rows(src_h, [&](int y) {
    const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
    float* drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const int start = x_taps.start[x];
      const int count = x_taps.count[x];
      const int off = x_taps.offset[x];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < count; ++k) {
        const float w = x_taps.weights[off + k];
        const uint8_t* px = srow + static_cast<size_t>(start + k) * 3;
        r += w * static_cast<float>(px[0]);
        g += w * static_cast<float>(px[1]);
        b += w * static_cast<float>(px[2]);
      }
      drow[x * 3 + 0] = r;
      drow[x * 3 + 1] = g;
      drow[x * 3 + 2] = b;
    }
  });

  // Vertical pass into uint8 [dst_h, dst_w, 3].
  std::vector<uint8_t> out(static_cast<size_t>(dst_h) *
                           static_cast<size_t>(dst_w) * 3);
  parallel_rows(dst_h, [&](int y) {
    const int start = y_taps.start[y];
    const int count = y_taps.count[y];
    const int off = y_taps.offset[y];
    uint8_t* drow = out.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < count; ++k) {
        const float w = y_taps.weights[off + k];
        const float* px =
            tmp.data() + (static_cast<size_t>(start + k) * dst_w + x) * 3;
        r += w * px[0];
        g += w * px[1];
        b += w * px[2];
      }
      auto clamp_u8 = [](float v) -> uint8_t {
        int iv = static_cast<int>(std::floor(v + 0.5f));
        return static_cast<uint8_t>(std::clamp(iv, 0, 255));
      };
      drow[x * 3 + 0] = clamp_u8(r);
      drow[x * 3 + 1] = clamp_u8(g);
      drow[x * 3 + 2] = clamp_u8(b);
    }
  });
  return out;
}

// ---- Wave 166 GPU Separable Catmull-Rom Bicubic Resize + Pad + Patchify -----
//
// Exact GPU mirror of CPU `resize_rgb_bicubic` + `ImageOps.pad(127)` +
// `((u / 255.0) - 0.5) / 0.5` BF16 normalize + 14x14 patchify. Eliminates
// ~8-14 ms of host CPU resize/patchify on 1280x720 / 1722x966 frames while
// halving H2D transfer size (raw uint8 RGB vs BF16 patches).

__device__ __forceinline__ double gpu_bicubic_filter(double x) {
  x = fabs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

__global__ void gpu_bicubic_horiz_u8_to_f32_kernel(
    const uint8_t* __restrict__ src, float* __restrict__ tmp, int src_h,
    int src_w, int dst_w) {
  const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= src_h) return;

  const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
  float* dpx = tmp + (static_cast<size_t>(y) * dst_w + x) * 3;
  if (src_w == dst_w) {
    dpx[0] = static_cast<float>(srow[x * 3 + 0]);
    dpx[1] = static_cast<float>(srow[x * 3 + 1]);
    dpx[2] = static_cast<float>(srow[x * 3 + 2]);
    return;
  }

  const double scale = static_cast<double>(src_w) / static_cast<double>(dst_w);
  const double filter_scale = fmax(1.0, scale);
  const double support = 2.0 * filter_scale;
  const double center = (static_cast<double>(x) + 0.5) * scale;
  int xmin = max(0, static_cast<int>(floor(center - support)));
  int xmax = min(src_w, static_cast<int>(ceil(center + support)));
  if (xmax <= xmin) {
    xmin = max(0, min(src_w - 1, static_cast<int>(center)));
    xmax = xmin + 1;
  }

  double wsum = 0.0;
  double r = 0.0, g = 0.0, b = 0.0;
  for (int sx = xmin; sx < xmax; ++sx) {
    const double w =
        gpu_bicubic_filter(((static_cast<double>(sx) + 0.5) - center) /
                           filter_scale);
    wsum += w;
    const uint8_t* spx = srow + static_cast<size_t>(sx) * 3;
    r += w * static_cast<double>(spx[0]);
    g += w * static_cast<double>(spx[1]);
    b += w * static_cast<double>(spx[2]);
  }
  const double inv = (wsum != 0.0) ? (1.0 / wsum) : 1.0;
  dpx[0] = static_cast<float>(r * inv);
  dpx[1] = static_cast<float>(g * inv);
  dpx[2] = static_cast<float>(b * inv);
}

__global__ void gpu_bicubic_vert_pad_patchify_bf16_kernel(
    const float* __restrict__ tmp, __nv_bfloat16* __restrict__ patches_out,
    int src_h, int rw, int rh, int bw, int bh, int off_x, int off_y,
    int patch_size, int n_vit_w) {
  const int sx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (sx >= bw || sy >= bh) return;

  uint8_t u0 = 127u, u1 = 127u, u2 = 127u;
  if (sx >= off_x && sx < off_x + rw && sy >= off_y && sy < off_y + rh) {
    const int rx = sx - off_x;
    const int ry = sy - off_y;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (src_h == rh) {
      const float* spx = tmp + (static_cast<size_t>(ry) * rw + rx) * 3;
      r = spx[0];
      g = spx[1];
      b = spx[2];
    } else {
      const double scale =
          static_cast<double>(src_h) / static_cast<double>(rh);
      const double filter_scale = fmax(1.0, scale);
      const double support = 2.0 * filter_scale;
      const double center = (static_cast<double>(ry) + 0.5) * scale;
      int ymin = max(0, static_cast<int>(floor(center - support)));
      int ymax = min(src_h, static_cast<int>(ceil(center + support)));
      if (ymax <= ymin) {
        ymin = max(0, min(src_h - 1, static_cast<int>(center)));
        ymax = ymin + 1;
      }
      double wsum = 0.0;
      double dr = 0.0, dg = 0.0, db = 0.0;
      for (int y = ymin; y < ymax; ++y) {
        const double w =
            gpu_bicubic_filter(((static_cast<double>(y) + 0.5) - center) /
                               filter_scale);
        wsum += w;
        const float* spx = tmp + (static_cast<size_t>(y) * rw + rx) * 3;
        dr += w * static_cast<double>(spx[0]);
        dg += w * static_cast<double>(spx[1]);
        db += w * static_cast<double>(spx[2]);
      }
      const double inv = (wsum != 0.0) ? (1.0 / wsum) : 1.0;
      r = static_cast<float>(dr * inv);
      g = static_cast<float>(dg * inv);
      b = static_cast<float>(db * inv);
    }
    auto clamp_u8 = [](float v) -> uint8_t {
      int iv = static_cast<int>(floorf(v + 0.5f));
      return static_cast<uint8_t>(max(0, min(255, iv)));
    };
    u0 = clamp_u8(r);
    u1 = clamp_u8(g);
    u2 = clamp_u8(b);
  }

  const int ph = sy / patch_size;
  const int py = sy - ph * patch_size;
  const int pw = sx / patch_size;
  const int px = sx - pw * patch_size;
  const int pp = patch_size * patch_size;
  const size_t patch_base =
      static_cast<size_t>(ph * n_vit_w + pw) * static_cast<size_t>(3 * pp) +
      static_cast<size_t>(py * patch_size + px);
  patches_out[patch_base + 0 * pp] =
      __float2bfloat16(((static_cast<float>(u0) / 255.0f) - 0.5f) / 0.5f);
  patches_out[patch_base + 1 * pp] =
      __float2bfloat16(((static_cast<float>(u1) / 255.0f) - 0.5f) / 0.5f);
  patches_out[patch_base + 2 * pp] =
      __float2bfloat16(((static_cast<float>(u2) / 255.0f) - 0.5f) / 0.5f);
}

// ---- CUDA Kernels -----------------------------------------------------------

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ w,
                                    __nv_bfloat16* __restrict__ out, int N,
                                    int D, float eps) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
  __nv_bfloat16* yr = out + static_cast<size_t>(row) * D;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sum_sq += v * v;
  }
  // Warp reduction + shared reduction
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  }
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    total = (lane < nwarps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
    }
    if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]);
    yr[i] = __float2bfloat16(v);
  }
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                     const __nv_bfloat16* __restrict__ bias,
                                     int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % static_cast<size_t>(D));
  y[idx] = __float2bfloat16(__bfloat162float(y[idx]) +
                            __bfloat162float(bias[col]));
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  float v = __bfloat162float(x[idx]) + __bfloat162float(y[idx]);
  if (bias != nullptr) {
    v += __bfloat162float(bias[idx % static_cast<size_t>(D)]);
  }
  x[idx] = __float2bfloat16(v);
}

// Precompute 2D RoPE cos/sin table [N, 32] matching vision.py::get_vision_cos_sin:
//   inv_freq[k] = 1 / theta^(2k / 32) for k in 0..15
//   freqs[p, 0..15]  = hpos * inv_freq[k]
//   freqs[p, 16..31] = wpos * inv_freq[k]
__global__ void compute_vision_rope_kernel(float* __restrict__ cos_tbl,
                                           float* __restrict__ sin_tbl,
                                           int n_h, int n_w, float theta) {
  const int p = blockIdx.x;
  const int k = threadIdx.x;  // 0..31
  const int N = n_h * n_w;
  if (p >= N || k >= 32) return;
  const int hpos = p / n_w;
  const int wpos = p % n_w;
  const int half = k & 15;
  const float pos = (k < 16) ? static_cast<float>(hpos) : static_cast<float>(wpos);
  const float inv_freq =
      1.0f / powf(theta, static_cast<float>(2 * half) / 32.0f);
  const float angle = pos * inv_freq;
  cos_tbl[p * 32 + k] = cosf(angle);
  sin_tbl[p * 32 + k] = sinf(angle);
}

// Split fused qkv [N, 3 * D] (with optional bias [3 * D]) into head-major
// Q, K, V [H, N, 64], applying NeoX half-split 2D RoPE to Q and K.
// Matches vision.py::Attention::forward exactly.
__global__ void split_qkv_rope2d_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int N, int H) {
  // Grid: (N, H), block: 32 threads (each thread handles pair (d, d+32)).
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..31
  if (p >= N || h >= H || d >= 32) return;

  const int D = H * 64;  // 1024
  const int h_off = h * 64;
  const __nv_bfloat16* row = qkv + static_cast<size_t>(p) * (3 * D);

  const float c = cos_tbl[p * 32 + d];
  const float s = sin_tbl[p * 32 + d];

  // Interleaved [N, H, 64] layout consumed by the WGMMA flash-attention kernel
  // and matching the [N, H*64] row-major attention output.
  const size_t dst_base =
      (static_cast<size_t>(p) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
      64;

  // Q
  {
    const int i1 = h_off + d;
    const int i2 = h_off + d + 32;
    float x1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float x2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    q_out[dst_base + d] = __float2bfloat16(x1 * c - x2 * s);
    q_out[dst_base + d + 32] = __float2bfloat16(x2 * c + x1 * s);
  }
  // K
  {
    const int i1 = D + h_off + d;
    const int i2 = D + h_off + d + 32;
    float x1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float x2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    k_out[dst_base + d] = __float2bfloat16(x1 * c - x2 * s);
    k_out[dst_base + d + 32] = __float2bfloat16(x2 * c + x1 * s);
  }
  // V (no RoPE)
  {
    const int i1 = 2 * D + h_off + d;
    const int i2 = 2 * D + h_off + d + 32;
    float v1 = __bfloat162float(row[i1]) + __bfloat162float(qkv_bias[i1]);
    float v2 = __bfloat162float(row[i2]) + __bfloat162float(qkv_bias[i2]);
    v_out[dst_base + d] = __float2bfloat16(v1);
    v_out[dst_base + d + 32] = __float2bfloat16(v2);
  }
}

// ---- SM90 WGMMA FlashAttention (D=64, full bidirectional) -----------------
// Warpgroup m64n64k16 BF16 with FP32 accumulation, 128B-swizzled SMEM and a
// 3-slot cp.async K/V pipeline. Adapted from the proven H3 WGMMA FA kernel;
// ~100+ TFLOPS on H20.
__device__ __forceinline__ uint64_t wgmma_desc(const void* smem_ptr,
                                              uint32_t lbo, uint32_t sbo,
                                              uint32_t layout_type) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t d = 0;
  d |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout_type & 3u) << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int kPending>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}
template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n64k16_ss(float (&d)[32],
                                                   uint64_t desc_a,
                                                   uint64_t desc_b) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "n"(kScaleD));
}
__device__ __forceinline__ void wgmma_m64n64k16_rs(float (&d)[32],
                                                  const uint32_t (&a)[4],
                                                  uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
__device__ __forceinline__ void wgmma_cp16(void* dst, const void* src,
                                          bool pred) {
  const unsigned s =
      static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
                "l"(src), "r"(bytes)
                : "memory");
}
__device__ __forceinline__ void wgmma_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int kPending>
__device__ __forceinline__ void wgmma_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Stage one 64x64 BF16 tile with 128B swizzle (D=64).
__device__ __forceinline__ void wgmma_stage_sw64(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int r0, int rows,
    int row_stride) {
  constexpr int kVec = 8;
  constexpr int kTotal = 64 * kVec;  // 512 x 16-byte chunks
#pragma unroll
  for (int i = threadIdx.x; i < kTotal; i += 128) {
    const int r = i / kVec;
    const int c_all = i % kVec;
    const int sw_c8 = c_all ^ (r & 7);
    const bool ok = (r0 + r < rows);
    const __nv_bfloat16* g =
        ok ? src + static_cast<size_t>(r0 + r) * row_stride + c_all * 8 : src;
    wgmma_cp16(dst + (r * 8 + sw_c8) * 8, g, ok);
  }
}

// Q/K/V are [N, H, 64] interleaved; O is [N, H*64]. scale_log2 already
// includes 1/sqrt(64) * log2(e). Grid (ceil(N/64), H), one warpgroup/CTA.
__global__ void __launch_bounds__(128, 3)
vision_flash_attn_wgmma_d64_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O, int N, int H, float scale_log2) {
  constexpr int Bc = 64;
  constexpr int Slot = Bc * 64;  // BF16 elements per 64x64 tile
  extern __shared__ char smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* sKV = sQ + Slot;

  const int q0 = blockIdx.x * 64;
  const int head = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid4 = lane & 3;

  const int row_stride = H * 64;
  const __nv_bfloat16* qh = Q + head * 64;
  const __nv_bfloat16* kh = K + head * 64;
  const __nv_bfloat16* vh = V + head * 64;
  __nv_bfloat16* oh = O + head * 64;

  const int num_tiles = (N + Bc - 1) / Bc;

  wgmma_stage_sw64(sQ, qh, q0, N, row_stride);
  wgmma_stage_sw64(sKV, kh, 0, N, row_stride);
  wgmma_cp_commit();
  wgmma_stage_sw64(sKV + Slot, vh, 0, N, row_stride);
  wgmma_cp_commit();

  float o_acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o_acc[i] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  const int qr0 = q0 + wid * 16 + group;
  const int qr1 = qr0 + 8;
  const uint64_t dq = wgmma_desc(sQ, 16, 1024, 1);

  int k_slot = 0, v_slot = 1, free_slot = 2;
  for (int t = 0; t < num_tiles; ++t) {
    wgmma_cp_wait<1>();
    __syncthreads();

    float s_acc[32];
    const __nv_bfloat16* kt = sKV + k_slot * Slot;
    wgmma_fence();
    {
      const uint64_t dkb = wgmma_desc(kt, 16, 1024, 1);
      wgmma_m64n64k16_ss<0>(s_acc, dq + 0, dkb + 0);
      wgmma_m64n64k16_ss<1>(s_acc, dq + 2, dkb + 2);
      wgmma_m64n64k16_ss<1>(s_acc, dq + 4, dkb + 4);
      wgmma_m64n64k16_ss<1>(s_acc, dq + 6, dkb + 6);
    }
    wgmma_commit();

    const bool has_next = (t + 1 < num_tiles);
    if (has_next) {
      wgmma_stage_sw64(sKV + free_slot * Slot, kh, (t + 1) * Bc, N,
                       row_stride);
      wgmma_cp_commit();
    }
    wgmma_wait<0>();
    __syncthreads();
    if (has_next) {
      wgmma_stage_sw64(sKV + k_slot * Slot, vh, (t + 1) * Bc, N,
                       row_stride);
      wgmma_cp_commit();
    }

    const int kv0 = t * Bc;
    const bool need_mask = (kv0 + Bc > N);
    float mm0 = m0, mm1 = m1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (need_mask) {
        const int c0 = kv0 + j * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        if (c0 >= N) s_acc[j * 4 + 0] = -INFINITY;
        if (c1 >= N) s_acc[j * 4 + 1] = -INFINITY;
        if (c0 >= N) s_acc[j * 4 + 2] = -INFINITY;
        if (c1 >= N) s_acc[j * 4 + 3] = -INFINITY;
      }
      s_acc[j * 4 + 0] *= scale_log2;
      s_acc[j * 4 + 1] *= scale_log2;
      s_acc[j * 4 + 2] *= scale_log2;
      s_acc[j * 4 + 3] *= scale_log2;
      mm0 = fmaxf(mm0, fmaxf(s_acc[j * 4 + 0], s_acc[j * 4 + 1]));
      mm1 = fmaxf(mm1, fmaxf(s_acc[j * 4 + 2], s_acc[j * 4 + 3]));
    }
    mm0 = fmaxf(mm0, __shfl_xor_sync(0xffffffffu, mm0, 1));
    mm0 = fmaxf(mm0, __shfl_xor_sync(0xffffffffu, mm0, 2));
    mm1 = fmaxf(mm1, __shfl_xor_sync(0xffffffffu, mm1, 1));
    mm1 = fmaxf(mm1, __shfl_xor_sync(0xffffffffu, mm1, 2));

    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mm0);
    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mm1);
    m0 = mm0;
    m1 = mm1;
    l0 *= a0;
    l1 *= a1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o_acc[j * 4 + 0] *= a0;
      o_acc[j * 4 + 1] *= a0;
      o_acc[j * 4 + 2] *= a1;
      o_acc[j * 4 + 3] *= a1;
    }

    float ps0 = 0.0f, ps1 = 0.0f;
    uint32_t p_reg[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int j0 = kb * 8, j1 = kb * 8 + 4;
      const float e00 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 0] - m0);
      const float e01 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 1] - m0);
      const float e02 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 2] - m1);
      const float e03 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j0 + 3] - m1);
      const float e10 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 0] - m0);
      const float e11 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 1] - m0);
      const float e12 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 2] - m1);
      const float e13 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[j1 + 3] - m1);
      ps0 += (e00 + e01) + (e10 + e11);
      ps1 += (e02 + e03) + (e12 + e13);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(e00, e01);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(e02, e03);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(e10, e11);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(e12, e13);
      p_reg[kb][0] = *reinterpret_cast<const uint32_t*>(&b0);
      p_reg[kb][1] = *reinterpret_cast<const uint32_t*>(&b1);
      p_reg[kb][2] = *reinterpret_cast<const uint32_t*>(&b2);
      p_reg[kb][3] = *reinterpret_cast<const uint32_t*>(&b3);
    }
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    l0 += ps0;
    l1 += ps1;

    if (has_next) wgmma_cp_wait<2>();
    else wgmma_cp_wait<0>();
    __syncthreads();

    const __nv_bfloat16* vt = sKV + v_slot * Slot;
    const uint64_t dv = wgmma_desc(vt, 16, 1024, 1);
    wgmma_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      wgmma_m64n64k16_rs(o_acc, p_reg[kb], dv + kb * 128);
    }
    wgmma_commit();
    wgmma_wait<0>();
    __syncthreads();

    if (has_next) {
      const int nk = free_slot, nv = k_slot, nf = v_slot;
      k_slot = nk;
      v_slot = nv;
      free_slot = nf;
    }
  }

  const float inv0 = 1.0f / fmaxf(l0, 1e-30f);
  const float inv1 = 1.0f / fmaxf(l1, 1e-30f);
  if (qr0 < N) {
    __nv_bfloat16* d0 = oh + static_cast<size_t>(qr0) * row_stride;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<__nv_bfloat162*>(d0 + j * 8 + tid4 * 2) =
          __floats2bfloat162_rn(o_acc[j * 4 + 0] * inv0,
                                o_acc[j * 4 + 1] * inv0);
    }
  }
  if (qr1 < N) {
    __nv_bfloat16* d1 = oh + static_cast<size_t>(qr1) * row_stride;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<__nv_bfloat162*>(d1 + j * 8 + tid4 * 2) =
          __floats2bfloat162_rn(o_acc[j * 4 + 2] * inv1,
                                o_acc[j * 4 + 3] * inv1);
    }
  }
}

// SwiGLU over w1 output [N, 2 * inter]: gate = x[:, :inter], up = x[:, inter:].
__global__ void swiglu_split_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                         __nv_bfloat16* __restrict__ out, int N,
                                         int inter) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * inter;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<size_t>(inter));
  const int col = static_cast<int>(idx % static_cast<size_t>(inter));
  const __nv_bfloat16* src = in + static_cast<size_t>(row) * (2 * inter);
  const float g = __bfloat162float(src[col]);
  const float u = __bfloat162float(src[col + inter]);
  const float silu = g / (1.0f + expf(-g));
  out[idx] = __float2bfloat16(silu * u);
}

// Exact Aligner 3x3 unfold matching vision.py::Aligner::forward:
//   x = x.view(n_h, n_w, C).permute(2, 0, 1)  # [C, n_h, n_w]
//   x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
//   x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
// Output [n_llm_h * n_llm_w, C * r * r] ordered as [c, dy, dx] (channel-first!).
__global__ void aligner_unfold_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                           __nv_bfloat16* __restrict__ out,
                                           int n_vit_h, int n_vit_w,
                                           int n_llm_h, int n_llm_w, int C,
                                           int r) {
  const int out_tok = blockIdx.x;
  const int n_out = n_llm_h * n_llm_w;
  if (out_tok >= n_out) return;

  const int oh = out_tok / n_llm_w;
  const int ow = out_tok % n_llm_w;
  const int r2 = r * r;
  const int out_dim = C * r2;
  __nv_bfloat16* dst = out + static_cast<size_t>(out_tok) * out_dim;

  for (int idx = threadIdx.x; idx < out_dim; idx += blockDim.x) {
    const int c = idx / r2;
    const int rem = idx % r2;
    const int dy = rem / r;
    const int dx = rem % r;
    const int ih = oh * r + dy;
    const int iw = ow * r + dx;
    if (ih < n_vit_h && iw < n_vit_w) {
      dst[idx] =
          in[(static_cast<size_t>(ih) * n_vit_w + static_cast<size_t>(iw)) * C +
             c];
    } else {
      dst[idx] = __float2bfloat16(0.0f);
    }
  }
}

// Exact erf GELU + bias matching F.gelu(w1(x) + b1, approximate='none').
__global__ void bias_gelu_erf_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                          const __nv_bfloat16* __restrict__ bias,
                                          int N, int D) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(N) * D;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % static_cast<size_t>(D));
  const float x = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
  const float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
  y[idx] = __float2bfloat16(g);
}

// Assemble full image span [n_llm_h * (n_llm_w + 1) + 2, 5120] on device.
__global__ void build_image_span_bf16_kernel(
    const __nv_bfloat16* __restrict__ aligned,
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_newline,
    const __nv_bfloat16* __restrict__ img_end, __nv_bfloat16* __restrict__ out,
    int n_llm_h, int n_llm_w, int D) {
  const int span_pos = blockIdx.x;
  const int total_span = n_llm_h * (n_llm_w + 1) + 2;
  if (span_pos >= total_span) return;

  const __nv_bfloat16* src = nullptr;
  if (span_pos == 0) {
    src = img_start;
  } else if (span_pos == total_span - 1) {
    src = img_end;
  } else {
    const int rel = span_pos - 1;
    const int row = rel / (n_llm_w + 1);
    const int col = rel % (n_llm_w + 1);
    if (col == n_llm_w) {
      src = img_newline;
    } else {
      src = aligned +
            static_cast<size_t>(row * n_llm_w + col) * static_cast<size_t>(D);
    }
  }
  __nv_bfloat16* dst = out + static_cast<size_t>(span_pos) * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ in,
                                    float* __restrict__ out, size_t n) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __bfloat162float(in[idx]);
}

// ---- Wave 165: Zero-NCCL CUDA-Graph-Safe NVLink P2P AllReduce for TP ViT ----
//
// Each rank owns `d_local_gen` (monotonically incremented on GPU inside the
// barrier so CUDA Graph replays advance generations automatically) and
// `d_p2p_flags[4]` (written remotely via st.release.sys.global.u32).

__device__ __forceinline__ uint4 vit_ldg_cg_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__global__ void vit_p2p_barrier_kernel(uint32_t* __restrict__ d_local_gen,
                                       uint32_t* __restrict__ d_local_flags,
                                       uint32_t* f0, uint32_t* f1,
                                       uint32_t* f2, uint32_t* f3,
                                       int my_rank, int world) {
  uint32_t gen = 0u;
  if (threadIdx.x == 0) {
    gen = (*d_local_gen) + 1u;
    *d_local_gen = gen;
  }
  gen = __shfl_sync(0xFFFFFFFFu, gen, 0);
  uint32_t* peers[4] = {f0, f1, f2, f3};
  if (threadIdx.x < world) {
    uint32_t* dst = peers[threadIdx.x] + my_rank;
    asm volatile("st.release.sys.global.u32 [%0], %1;\n"
                 :: "l"(dst), "r"(gen) : "memory");
  }
  if (threadIdx.x < world) {
    uint32_t* src = d_local_flags + threadIdx.x;
    uint32_t seen = 0u;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n"
                   : "=r"(seen) : "l"(src) : "memory");
    } while (static_cast<int32_t>(seen - gen) < 0);
  }
  __syncwarp();
}

// Vectorized 16-byte (8x BF16) P2P AllReduce + optional bias + residual add:
//   x[i] = bf16(x[i] + sum_{r=0..world-1}(peer[r][i]) + (bias ? bias[col] : 0))
__global__ void vit_p2p_allreduce_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* p0,
    const __nv_bfloat16* p1, const __nv_bfloat16* p2, const __nv_bfloat16* p3,
    const __nv_bfloat16* __restrict__ bias, int N, int D, int world) {
  const size_t n_vec = (static_cast<size_t>(N) * D) >> 3;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) return;
  const __nv_bfloat16* peers[4] = {p0, p1, p2, p3};

  const uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
  const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
  float acc[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 f = __bfloat1622float2(xh[q]);
    acc[2 * q] = f.x;
    acc[2 * q + 1] = f.y;
  }
  for (int r = 0; r < world; ++r) {
    const uint4 pv =
        vit_ldg_cg_u4(reinterpret_cast<const uint4*>(peers[r]) + idx);
    const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(ph[q]);
      acc[2 * q] += f.x;
      acc[2 * q + 1] += f.y;
    }
  }
  if (bias != nullptr) {
    const int col8 = static_cast<int>((idx << 3) % static_cast<size_t>(D));
    const uint4 bv = *reinterpret_cast<const uint4*>(bias + col8);
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bh[q]);
      acc[2 * q] += f.x;
      acc[2 * q + 1] += f.y;
    }
  }
  uint4 ov;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    oh[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
  }
  reinterpret_cast<uint4*>(x)[idx] = ov;
}

// Vectorized 16-byte (8x BF16) P2P AllReduce + bias write (for align_w2):
//   out[i] = bf16(sum_{r=0..world-1}(peer[r][i]) + bias[col])
__global__ void vit_p2p_allreduce_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* p0,
    const __nv_bfloat16* p1, const __nv_bfloat16* p2, const __nv_bfloat16* p3,
    const __nv_bfloat16* __restrict__ bias, int N, int D, int world) {
  const size_t n_vec = (static_cast<size_t>(N) * D) >> 3;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) return;
  const __nv_bfloat16* peers[4] = {p0, p1, p2, p3};

  float acc[8] = {};
  for (int r = 0; r < world; ++r) {
    const uint4 pv =
        vit_ldg_cg_u4(reinterpret_cast<const uint4*>(peers[r]) + idx);
    const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(ph[q]);
      acc[2 * q] += f.x;
      acc[2 * q + 1] += f.y;
    }
  }
  if (bias != nullptr) {
    const int col8 = static_cast<int>((idx << 3) % static_cast<size_t>(D));
    const uint4 bv = *reinterpret_cast<const uint4*>(bias + col8);
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bh[q]);
      acc[2 * q] += f.x;
      acc[2 * q + 1] += f.y;
    }
  }
  uint4 ov;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    oh[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
  }
  reinterpret_cast<uint4*>(out)[idx] = ov;
}

struct Fp8Weight {
  uint8_t* data = nullptr;
  float* scale_dev = nullptr;
};

__global__ void vit_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                     size_t n, float* __restrict__ d_amax) {
  float local_max = 0.0f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t n4 = n >> 2;
  const uint2* x4 = reinterpret_cast<const uint2*>(x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n4; i += stride) {
    const uint2 v = x4[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b[0]);
    const float2 f1 = __bfloat1622float2(b[1]);
    local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0 && v > 0.0f) {
      atomicMax(reinterpret_cast<int*>(d_amax), __float_as_int(v));
    }
  }
}

__global__ void vit_bf16_to_fp8_e4m3_kernel(const __nv_bfloat16* __restrict__ x,
                                            size_t n,
                                            const float* __restrict__ d_amax,
                                            float* __restrict__ d_scale,
                                            uint8_t* __restrict__ out) {
  const float amax = *d_amax;
  const float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx == 0) *d_scale = scale;
  const size_t n4 = n >> 2;
  if (idx >= n4) return;
  const uint2 v = reinterpret_cast<const uint2*>(x)[idx];
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
  const float2 f0 = __bfloat1622float2(b[0]);
  const float2 f1 = __bfloat1622float2(b[1]);
  __nv_fp8_e4m3 q0(f0.x * inv_scale);
  __nv_fp8_e4m3 q1(f0.y * inv_scale);
  __nv_fp8_e4m3 q2(f1.x * inv_scale);
  __nv_fp8_e4m3 q3(f1.y * inv_scale);
  const uint32_t packed =
      static_cast<uint32_t>(q0.__x) |
      (static_cast<uint32_t>(q1.__x) << 8) |
      (static_cast<uint32_t>(q2.__x) << 16) |
      (static_cast<uint32_t>(q3.__x) << 24);
  reinterpret_cast<uint32_t*>(out)[idx] = packed;
}

struct VitBlockWeights {
  __nv_bfloat16* norm1_w = nullptr;  // [1024]
  __nv_bfloat16* wqkv_w = nullptr;   // [3072, 1024]
  __nv_bfloat16* wqkv_b = nullptr;   // [3072]
  __nv_bfloat16* wo_w = nullptr;     // [1024, 1024]
  __nv_bfloat16* wo_b = nullptr;     // [1024]
  __nv_bfloat16* norm2_w = nullptr;  // [1024]
  __nv_bfloat16* mlp_w1 = nullptr;   // [5632, 1024]
  __nv_bfloat16* mlp_w2 = nullptr;   // [1024, 2816]
  Fp8Weight wqkv_fp8{};
  Fp8Weight wo_fp8{};
  Fp8Weight mlp_w1_fp8{};
  Fp8Weight mlp_w2_fp8{};
};

struct GemmKey {
  int M, N, K;
  int out_f32 = 0;
  bool operator==(const GemmKey& o) const {
    return M == o.M && N == o.N && K == o.K && out_f32 == o.out_f32;
  }
};
struct GemmKeyHash {
  size_t operator()(const GemmKey& k) const {
    return (static_cast<size_t>(k.M) * 73856093ULL) ^
           (static_cast<size_t>(k.N) * 19349663ULL) ^
           (static_cast<size_t>(k.K) * 83492791ULL) ^
           (static_cast<size_t>(k.out_f32) * 2654435761ULL);
  }
};
struct CachedGemmPlan {
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
};

}  // namespace

// ---- Host preprocessing API -------------------------------------------------

VisionImagePlan plan_vision_image_grid(int width, int height,
                                       const Dsv41VisionConfig& vc) {
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("vision image dimensions must be positive");
  }
  const int p = vc.patch_size;
  const int r = vc.downsample_ratio;
  const int max_n_token = vc.max_image_tokens;

  int w = width;
  int h = height;
  if (vc.max_wh_ratio.has_value() &&
      static_cast<double>(w) > static_cast<double>(h) * (*vc.max_wh_ratio)) {
    w = static_cast<int>(static_cast<double>(h) * (*vc.max_wh_ratio));
  }
  int eff_min_pixels = vc.min_pixels;
  if (const char* env_mp = std::getenv("UMM_DSV41_MIN_PIXELS");
      env_mp != nullptr && *env_mp != '\0') {
    const int parsed = std::atoi(env_mp);
    if (parsed >= p * r * p * r && parsed <= vc.min_pixels) {
      eff_min_pixels = parsed;
    }
  }
  if (static_cast<int64_t>(w) * static_cast<int64_t>(h) < eff_min_pixels) {
    const double ratio =
        std::sqrt(static_cast<double>(eff_min_pixels) /
                  (static_cast<double>(w) * static_cast<double>(h)));
    w = static_cast<int>(static_cast<double>(w) * ratio);
    h = static_cast<int>(static_cast<double>(h) * ratio);
  }
  int best_w = ((w + p - 1) / p) * p;
  int best_h = ((h + p - 1) / p) * p;

  auto llm_grid = [&](int bh, int bw) -> std::pair<int, int> {
    return {((bh / p) + r - 1) / r, ((bw / p) + r - 1) / r};
  };
  auto num_tok = [](int nh, int nw) -> int { return nh * (nw + 1) + 2; };

  auto [n_llm_h, n_llm_w] = llm_grid(best_h, best_w);
  if (num_tok(n_llm_h, n_llm_w) > max_n_token) {
    const double asp = static_cast<double>(h) / static_cast<double>(w);
    const double max_w_f =
        std::sqrt(static_cast<double>(max_n_token - 2) / asp + 0.25) - 0.5;
    const double max_h_f = max_w_f * asp;
    const int cell = p * r;
    if (max_w_f < 1.0) {
      best_h = ((max_n_token - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_n_token - 3) * cell;
    } else {
      const double beta =
          std::min(std::floor(max_w_f) * cell / static_cast<double>(w),
                   std::floor(max_h_f) * cell / static_cast<double>(h));
      best_h = std::max(p, static_cast<int>(std::floor(h * beta / p)) * p);
      best_w = std::max(p, static_cast<int>(std::floor(w * beta / p)) * p);
    }
    std::tie(n_llm_h, n_llm_w) = llm_grid(best_h, best_w);
  }

  VisionImagePlan plan;
  plan.orig_width = width;
  plan.orig_height = height;
  plan.best_width = best_w;
  plan.best_height = best_h;
  plan.n_vit_h = best_h / p;
  plan.n_vit_w = best_w / p;
  plan.n_llm_h = n_llm_h;
  plan.n_llm_w = n_llm_w;
  return plan;
}

std::vector<ImageTokenType> build_image_token_types(int n_llm_h, int n_llm_w) {
  std::vector<ImageTokenType> types;
  types.reserve(static_cast<size_t>(n_llm_h * (n_llm_w + 1) + 2));
  types.push_back(ImageTokenType::ImageStart);
  for (int r = 0; r < n_llm_h; ++r) {
    for (int c = 0; c < n_llm_w; ++c) types.push_back(ImageTokenType::Image);
    types.push_back(ImageTokenType::ImageNewLine);
  }
  types.push_back(ImageTokenType::ImageEnd);
  return types;
}

PreprocessedVisionImage preprocess_rgb_to_vision_patches(
    const uint8_t* rgb_hwc, int height, int width,
    const Dsv41VisionConfig& vc) {
  PreprocessedVisionImage out;
  out.plan = plan_vision_image_grid(width, height, vc);
  out.token_types =
      build_image_token_types(out.plan.n_llm_h, out.plan.n_llm_w);

  const int bw = out.plan.best_width;
  const int bh = out.plan.best_height;
  const int p = vc.patch_size;

  std::vector<uint8_t> canvas;
  if (vc.max_wh_ratio.has_value() &&
      static_cast<double>(width) >= (*vc.max_wh_ratio) * height) {
    canvas = resize_rgb_bicubic(rgb_hwc, height, width, bh, bw);
  } else {
    // PIL ImageOps.pad(image, (bw, bh), color=(127, 127, 127), centering=(0.5, 0.5))
    const double x_ratio = static_cast<double>(bw) / static_cast<double>(width);
    const double y_ratio = static_cast<double>(bh) / static_cast<double>(height);
    int rw = bw, rh = bh;
    if (x_ratio < y_ratio) {
      rw = bw;
      rh = std::max(1, std::min(bh, static_cast<int>(std::llround(height * x_ratio))));
    } else {
      rh = bh;
      rw = std::max(1, std::min(bw, static_cast<int>(std::llround(width * y_ratio))));
    }
    auto resized = resize_rgb_bicubic(rgb_hwc, height, width, rh, rw);
    canvas.assign(static_cast<size_t>(bh) * static_cast<size_t>(bw) * 3, 127u);
    const int off_x = (bw - rw) / 2;
    const int off_y = (bh - rh) / 2;
    for (int y = 0; y < rh; ++y) {
      std::memcpy(
          canvas.data() +
              (static_cast<size_t>(off_y + y) * bw + off_x) * 3,
          resized.data() + static_cast<size_t>(y) * rw * 3,
          static_cast<size_t>(rw) * 3);
    }
  }

  // Normalize ((x / 255.0) - 0.5) / 0.5 -> BF16 and reshape to [n_vit_h * n_vit_w, 3, p, p].
  const int n_patches = out.plan.num_vit_patches();
  const int patch_dim = 3 * p * p;
  out.patches_bf16.resize(static_cast<size_t>(n_patches) * patch_dim);
  parallel_rows(n_patches, [&](int patch_idx) {
    const int ph = patch_idx / out.plan.n_vit_w;
    const int pw = patch_idx % out.plan.n_vit_w;
    uint16_t* dst =
        out.patches_bf16.data() +
        static_cast<size_t>(ph * out.plan.n_vit_w + pw) * patch_dim;
    for (int c = 0; c < 3; ++c) {
      for (int py = 0; py < p; ++py) {
        const int sy = ph * p + py;
        for (int px = 0; px < p; ++px) {
          const int sx = pw * p + px;
          const uint8_t u =
              canvas[(static_cast<size_t>(sy) * bw + sx) * 3 + c];
          const float norm = ((static_cast<float>(u) / 255.0f) - 0.5f) / 0.5f;
          dst[(c * p + py) * p + px] = float_to_bf16_bits(norm);
        }
      }
    }
  });
  return out;
}

// ---- CUDA Vision Encoder Implementation -------------------------------------

struct Dsv41VisionEncoder::Impl {
  Dsv41Config cfg;
  int device_id = 0;
  int tp_rank = 0;
  int tp_world = 1;
  bool tp_linked = false;

  static constexpr int kTpMaxPatches = 24576;
  static constexpr int kTpMaxLlm = 3072;

  cublasLtHandle_t lt_handle = nullptr;
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatmulDesc_t op_desc_fp8 = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  void* lt_ws = nullptr;
  size_t lt_ws_bytes = 32u << 20;
  cudaStream_t own_stream = nullptr;
  bool use_fp8_vit = true;

  std::vector<void*> weight_allocs;
  size_t weights_vram_bytes = 0;

  // Fixed-cap NVLink P2P AllReduce buffers (BF16: 27.6 ms, 2.43x speedup, cos=0.99968!).
  __nv_bfloat16* ws_proj_a = nullptr;     // [kTpMaxPatches, D]
  __nv_bfloat16* ws_proj_b = nullptr;     // [kTpMaxPatches, D]
  __nv_bfloat16* ws_align_p2p = nullptr;  // [kTpMaxLlm, Ldim]
  uint32_t* d_p2p_flags = nullptr;        // [4]
  uint32_t* d_local_gen = nullptr;        // [1]
  const __nv_bfloat16* peer_proj_a[4] = {};
  const __nv_bfloat16* peer_proj_b[4] = {};
  const __nv_bfloat16* peer_align_p2p[4] = {};
  uint32_t* peer_flags[4] = {};

  // Weights on device (BF16)
  __nv_bfloat16* patch_w = nullptr;       // [1024, 588]
  __nv_bfloat16* patch_b = nullptr;       // [1024]
  std::vector<VitBlockWeights> blocks;    // 32 layers
  __nv_bfloat16* final_norm_w = nullptr;  // [1024]
  __nv_bfloat16* align_w1 = nullptr;      // [5120, 9216]
  __nv_bfloat16* align_b1 = nullptr;      // [5120]
  __nv_bfloat16* align_w2 = nullptr;      // [5120, 5120]
  __nv_bfloat16* align_b2 = nullptr;      // [5120]
  Fp8Weight align_w1_fp8{};
  Fp8Weight align_w2_fp8{};

  // Optional learned span delimiters [5120]
  __nv_bfloat16* image_start = nullptr;
  __nv_bfloat16* image_newline = nullptr;
  __nv_bfloat16* image_end = nullptr;

  // Grow-only reusable workspace
  int ws_cap_patches = 0;
  int ws_cap_llm_toks = 0;
  int ws_cap_span_toks = 0;
  size_t ws_vram_bytes = 0;

  __nv_bfloat16* ws_patches = nullptr;     // [N, 588]
  __nv_bfloat16* ws_hidden = nullptr;      // [N, 1024]
  __nv_bfloat16* ws_norm = nullptr;        // [N, 1024]
  __nv_bfloat16* ws_qkv = nullptr;         // [N, 3072]
  __nv_bfloat16* ws_q = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_k = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_v = nullptr;           // [16, N, 64]
  __nv_bfloat16* ws_attn_out = nullptr;    // [N, 1024]
  __nv_bfloat16* ws_proj = nullptr;        // [N, 1024]
  __nv_bfloat16* ws_mlp_w1 = nullptr;      // [N, 5632]
  __nv_bfloat16* ws_mlp_act = nullptr;     // [N, 2816]
  float* ws_cos = nullptr;                 // [N, 32]
  float* ws_sin = nullptr;                 // [N, 32]
  __nv_bfloat16* ws_unfold = nullptr;      // [M_llm, 9216]
  __nv_bfloat16* ws_align_mid = nullptr;   // [M_llm, 5120]
  __nv_bfloat16* ws_align_out = nullptr;   // [M_llm, 5120]
  __nv_bfloat16* ws_span_out = nullptr;    // [M_span, 5120]
  uint8_t* ws_x_fp8 = nullptr;             // [max(N*I_loc, M_llm*Adim)]
  float* ws_act_amax = nullptr;            // [1]
  float* ws_act_scale = nullptr;           // [1]
  float* ws_fp32_out = nullptr;            // [M_llm, 5120] (lazy-allocated)
  size_t ws_fp32_out_elems = 0;

  std::unordered_map<GemmKey, CachedGemmPlan, GemmKeyHash> gemm_cache;
  std::unordered_map<GemmKey, CachedGemmPlan, GemmKeyHash> gemm_fp8_cache;

  // Pinned staging for host patches (one reusable buffer). Callers synchronize
  // the stream before issuing the next encode (engine prepare_vision_inputs
  // syncs; host-fp32 helpers sync internally), so the captured H2D that reads
  // this buffer has completed before the next host copy overwrites it.
  uint16_t* pinned_patches = nullptr;
  size_t pinned_patches_elems = 0;

  // Wave 166 GPU preprocess scratch buffers (raw RGB H2D + separable bicubic).
  uint8_t* pinned_rgb = nullptr;
  size_t pinned_rgb_bytes = 0;
  uint8_t* ws_rgb_u8 = nullptr;
  size_t ws_rgb_bytes = 0;
  float* ws_resize_tmp = nullptr;
  size_t ws_resize_tmp_elems = 0;

  struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::unordered_map<uint64_t, GraphEntry> vit_graphs;

  static uint64_t shape_key(int n_vit_h, int n_vit_w) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(n_vit_h)) << 32) |
           static_cast<uint32_t>(n_vit_w);
  }

  void clear_vit_graphs() {
    for (auto& kv : vit_graphs) {
      if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
      if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    vit_graphs.clear();
  }

  void ensure_pinned(size_t elems) {
    if (elems <= pinned_patches_elems) return;
    if (pinned_patches) cudaFreeHost(pinned_patches);
    DSV41_CUDA_CHECK(
        cudaHostAlloc(reinterpret_cast<void**>(&pinned_patches),
                      elems * sizeof(uint16_t), cudaHostAllocDefault));
    pinned_patches_elems = elems;
  }

  void ensure_gpu_preprocess(size_t rgb_bytes, size_t tmp_elems) {
    if (rgb_bytes > pinned_rgb_bytes) {
      if (pinned_rgb) cudaFreeHost(pinned_rgb);
      DSV41_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&pinned_rgb),
                                     rgb_bytes, cudaHostAllocDefault));
      pinned_rgb_bytes = rgb_bytes;
    }
    if (rgb_bytes > ws_rgb_bytes) {
      if (ws_rgb_u8) cudaFree(ws_rgb_u8);
      DSV41_CUDA_CHECK(cudaMalloc(&ws_rgb_u8, rgb_bytes));
      ws_rgb_bytes = rgb_bytes;
    }
    if (tmp_elems > ws_resize_tmp_elems) {
      if (ws_resize_tmp) cudaFree(ws_resize_tmp);
      DSV41_CUDA_CHECK(
          cudaMalloc(&ws_resize_tmp, tmp_elems * sizeof(float)));
      ws_resize_tmp_elems = tmp_elems;
    }
  }

  ~Impl() {
    cudaSetDevice(device_id);
    clear_vit_graphs();
    for (auto& kv : gemm_cache) {
      if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
      if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
      if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
    }
    gemm_cache.clear();
    for (auto& kv : gemm_fp8_cache) {
      if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
      if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
      if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
    }
    gemm_fp8_cache.clear();
    if (op_desc_fp8) cublasLtMatmulDescDestroy(op_desc_fp8);
    free_workspace();
    if (ws_proj_a) cudaFree(ws_proj_a);
    if (ws_proj_b) cudaFree(ws_proj_b);
    if (ws_align_p2p) cudaFree(ws_align_p2p);
    if (d_p2p_flags) cudaFree(d_p2p_flags);
    if (d_local_gen) cudaFree(d_local_gen);
    if (pinned_patches) cudaFreeHost(pinned_patches);
    if (pinned_rgb) cudaFreeHost(pinned_rgb);
    if (ws_rgb_u8) cudaFree(ws_rgb_u8);
    if (ws_resize_tmp) cudaFree(ws_resize_tmp);
    for (void* p : weight_allocs) {
      if (p) cudaFree(p);
    }
    if (lt_ws) cudaFree(lt_ws);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    if (lt_handle) cublasLtDestroy(lt_handle);
    if (own_stream) cudaStreamDestroy(own_stream);
  }

  void free_workspace() {
    clear_vit_graphs();  // graphs embed workspace device pointers
    auto df = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    df(ws_patches);
    df(ws_hidden);
    df(ws_norm);
    df(ws_qkv);
    df(ws_q);
    df(ws_k);
    df(ws_v);
    df(ws_attn_out);
    df(ws_proj);
    df(ws_mlp_w1);
    df(ws_mlp_act);
    df(ws_cos);
    df(ws_sin);
    df(ws_unfold);
    df(ws_align_mid);
    df(ws_align_out);
    df(ws_span_out);
    df(ws_x_fp8);
    df(ws_act_amax);
    df(ws_act_scale);
    df(ws_fp32_out);
    ws_cap_patches = 0;
    ws_cap_llm_toks = 0;
    ws_cap_span_toks = 0;
    ws_vram_bytes = 0;
  }

  __nv_bfloat16* upload_bf16(const Dsv41Safetensors& st,
                             const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("vision weight not BF16: " + name);
    }
    void* dev = nullptr;
    DSV41_CUDA_CHECK(cudaMalloc(&dev, info.byte_size));
    weight_allocs.push_back(dev);
    weights_vram_bytes += info.byte_size;
    DSV41_CUDA_CHECK(
        cudaMemcpy(dev, st.host_ptr(info), info.byte_size, cudaMemcpyHostToDevice));
    return static_cast<__nv_bfloat16*>(dev);
  }

  // Upload `n_bands` row-sharded bands: each band has `band_rows` rows of `cols`
  // BF16 elements; rank `tp_rank` keeps rows [tp_rank*sub .. (tp_rank+1)*sub).
  __nv_bfloat16* upload_bf16_row_bands(const Dsv41Safetensors& st,
                                       const std::string& name, int n_bands,
                                       int band_rows, int cols) {
    if (tp_world <= 1) return upload_bf16(st, name);
    const auto& info = st.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("vision weight not BF16: " + name);
    }
    const int sub_rows = band_rows / tp_world;
    const size_t total_elems =
        static_cast<size_t>(n_bands) * sub_rows * cols;
    std::vector<uint16_t> host(total_elems);
    const uint16_t* src = static_cast<const uint16_t*>(st.host_ptr(info));
    for (int b = 0; b < n_bands; ++b) {
      const size_t src_row0 =
          static_cast<size_t>(b) * band_rows +
          static_cast<size_t>(tp_rank) * sub_rows;
      const size_t dst_row0 = static_cast<size_t>(b) * sub_rows;
      std::memcpy(host.data() + dst_row0 * cols,
                  src + src_row0 * cols,
                  static_cast<size_t>(sub_rows) * cols * sizeof(uint16_t));
    }
    void* dev = nullptr;
    const size_t bytes = total_elems * sizeof(uint16_t);
    DSV41_CUDA_CHECK(cudaMalloc(&dev, bytes));
    weight_allocs.push_back(dev);
    weights_vram_bytes += bytes;
    DSV41_CUDA_CHECK(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice));
    return static_cast<__nv_bfloat16*>(dev);
  }

  // Upload column-sharded matrix [rows, full_cols] -> [rows, full_cols / tp_world].
  __nv_bfloat16* upload_bf16_col_slice(const Dsv41Safetensors& st,
                                       const std::string& name, int rows,
                                       int full_cols) {
    if (tp_world <= 1) return upload_bf16(st, name);
    const auto& info = st.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("vision weight not BF16: " + name);
    }
    const int sub_cols = full_cols / tp_world;
    const int col0 = tp_rank * sub_cols;
    const size_t total_elems = static_cast<size_t>(rows) * sub_cols;
    std::vector<uint16_t> host(total_elems);
    const uint16_t* src = static_cast<const uint16_t*>(st.host_ptr(info));
    for (int r = 0; r < rows; ++r) {
      std::memcpy(host.data() + static_cast<size_t>(r) * sub_cols,
                  src + static_cast<size_t>(r) * full_cols + col0,
                  static_cast<size_t>(sub_cols) * sizeof(uint16_t));
    }
    void* dev = nullptr;
    const size_t bytes = total_elems * sizeof(uint16_t);
    DSV41_CUDA_CHECK(cudaMalloc(&dev, bytes));
    weight_allocs.push_back(dev);
    weights_vram_bytes += bytes;
    DSV41_CUDA_CHECK(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice));
    return static_cast<__nv_bfloat16*>(dev);
  }

  void init_cublas() {
    DSV41_CUDA_CHECK(cudaSetDevice(device_id));
    DSV41_CUDA_CHECK(cudaStreamCreate(&own_stream));
    DSV41_CUBLAS_CHECK(cublasLtCreate(&lt_handle));
    DSV41_CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    const char* fp8_env = std::getenv("UMM_DSV41_VIT_FP8");
    use_fp8_vit = !(fp8_env != nullptr && fp8_env[0] == '0' && fp8_env[1] == '\0');
    DSV41_CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&op_desc_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    const int8_t fast_accum = 1;
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
        sizeof(fast_accum)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    DSV41_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
        sizeof(lt_ws_bytes)));
    DSV41_CUDA_CHECK(cudaMalloc(&lt_ws, lt_ws_bytes));
  }

  void load_weights(const Dsv41Safetensors& st) {
    const auto& vc = cfg.vision_config;
    const int D = vc.hidden_size;            // 1024
    const int I = vc.intermediate_size;      // 2816
    const int Adim = vc.aligner_in_dim();    // 9216
    const int Ldim = cfg.text_config.hidden_size;  // 5120
    if (tp_world > 1) {
      if ((vc.num_attention_heads % tp_world) != 0 || (D % tp_world) != 0 ||
          (I % tp_world) != 0 || (Ldim % tp_world) != 0) {
        throw std::invalid_argument("vision TP world must divide H, D, I, Ldim");
      }
    }
    auto quantize_weight_fp8 = [&](const __nv_bfloat16* w_bf16,
                                   size_t elems) -> Fp8Weight {
      Fp8Weight fw{};
      if (!use_fp8_vit || elems == 0 || (elems & 3u) != 0u) return fw;
      void* d_q = nullptr;
      void* d_sc = nullptr;
      void* d_am = nullptr;
      DSV41_CUDA_CHECK(cudaMalloc(&d_q, elems));
      DSV41_CUDA_CHECK(cudaMalloc(&d_sc, sizeof(float)));
      DSV41_CUDA_CHECK(cudaMalloc(&d_am, sizeof(float)));
      weight_allocs.push_back(d_q);
      weight_allocs.push_back(d_sc);
      weights_vram_bytes += elems + sizeof(float);
      DSV41_CUDA_CHECK(cudaMemsetAsync(d_am, 0, sizeof(float), own_stream));
      vit_amax_bf16_kernel<<<64, 256, 0, own_stream>>>(
          w_bf16, elems, static_cast<float*>(d_am));
      const size_t n4 = elems >> 2;
      vit_bf16_to_fp8_e4m3_kernel<<<static_cast<unsigned>((n4 + 255) / 256),
                                    256, 0, own_stream>>>(
          w_bf16, elems, static_cast<float*>(d_am), static_cast<float*>(d_sc),
          static_cast<uint8_t*>(d_q));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(own_stream));
      cudaFree(d_am);
      fw.data = static_cast<uint8_t*>(d_q);
      fw.scale_dev = static_cast<float*>(d_sc);
      return fw;
    };

    patch_w = upload_bf16(st, "vision.patch_embed.proj.weight");
    patch_b = upload_bf16(st, "vision.patch_embed.proj.bias");
    const size_t d_loc = static_cast<size_t>(D / tp_world);
    const size_t i_loc = static_cast<size_t>(I / tp_world);
    const size_t l_loc = static_cast<size_t>(Ldim / tp_world);
    blocks.resize(static_cast<size_t>(vc.num_hidden_layers));
    for (int l = 0; l < vc.num_hidden_layers; ++l) {
      const std::string pfx = "vision.blocks." + std::to_string(l) + ".";
      auto& b = blocks[static_cast<size_t>(l)];
      b.norm1_w = upload_bf16(st, pfx + "norm1.weight");
      b.wqkv_w = upload_bf16_row_bands(st, pfx + "attn.wqkv.weight", 3, D, D);
      b.wqkv_b = upload_bf16_row_bands(st, pfx + "attn.wqkv.bias", 3, D, 1);
      b.wo_w = upload_bf16_col_slice(st, pfx + "attn.wo.weight", D, D);
      b.wo_b = upload_bf16(st, pfx + "attn.wo.bias");
      b.norm2_w = upload_bf16(st, pfx + "norm2.weight");
      b.mlp_w1 = upload_bf16_row_bands(st, pfx + "mlp.w1.weight", 2, I, D);
      b.mlp_w2 = upload_bf16_col_slice(st, pfx + "mlp.w2.weight", D, I);
      b.wqkv_fp8 = quantize_weight_fp8(b.wqkv_w, 3u * d_loc * D);
      b.wo_fp8 = quantize_weight_fp8(b.wo_w, static_cast<size_t>(D) * d_loc);
      b.mlp_w1_fp8 = quantize_weight_fp8(b.mlp_w1, 2u * i_loc * D);
      b.mlp_w2_fp8 = quantize_weight_fp8(b.mlp_w2, static_cast<size_t>(D) * i_loc);
    }
    final_norm_w = upload_bf16(st, "vision.norm.weight");
    align_w1 = upload_bf16_row_bands(st, "aligner.w1.weight", 1, Ldim, Adim);
    align_b1 = upload_bf16_row_bands(st, "aligner.w1.bias", 1, Ldim, 1);
    align_w2 = upload_bf16_col_slice(st, "aligner.w2.weight", Ldim, Ldim);
    align_b2 = upload_bf16(st, "aligner.w2.bias");
    align_w1_fp8 = quantize_weight_fp8(align_w1, l_loc * Adim);
    align_w2_fp8 = quantize_weight_fp8(align_w2, static_cast<size_t>(Ldim) * l_loc);

    if (st.contains("image_start") && st.contains("image_newline") &&
        st.contains("image_end")) {
      image_start = upload_bf16(st, "image_start");
      image_newline = upload_bf16(st, "image_newline");
      image_end = upload_bf16(st, "image_end");
    }
  }

  void ensure_workspace(int n_patches, int n_llm_toks, int n_span_toks) {
    if (n_patches <= ws_cap_patches && n_llm_toks <= ws_cap_llm_toks &&
        n_span_toks <= ws_cap_span_toks) {
      return;
    }
    free_workspace();
    const auto& vc = cfg.vision_config;
    const int D = vc.hidden_size;            // 1024
    const int D_loc = D / tp_world;
    const int I = vc.intermediate_size;      // 2816
    const int I_loc = I / tp_world;
    const int Pdim = vc.patch_in_dim();      // 588
    const int Adim = vc.aligner_in_dim();    // 9216
    const int Ldim = cfg.text_config.hidden_size;  // 5120
    const int Ldim_loc = Ldim / tp_world;

    ws_cap_patches = std::max(n_patches, 1024);
    ws_cap_llm_toks = std::max(n_llm_toks, 256);
    ws_cap_span_toks = std::max(n_span_toks, 512);

    auto dalloc = [&](auto*& ptr, size_t elems) {
      const size_t bytes = elems * sizeof(*ptr);
      DSV41_CUDA_CHECK(cudaMalloc(&ptr, bytes));
      ws_vram_bytes += bytes;
    };

    const size_t np = static_cast<size_t>(ws_cap_patches);
    const size_t nl = static_cast<size_t>(ws_cap_llm_toks);
    const size_t ns = static_cast<size_t>(ws_cap_span_toks);

    dalloc(ws_patches, np * Pdim);
    dalloc(ws_hidden, np * D);
    dalloc(ws_norm, np * D);
    dalloc(ws_qkv, np * 3 * D_loc);
    dalloc(ws_q, np * D_loc);
    dalloc(ws_k, np * D_loc);
    dalloc(ws_v, np * D_loc);
    dalloc(ws_attn_out, np * D_loc);
    dalloc(ws_proj, np * D);
    dalloc(ws_mlp_w1, np * 2 * I_loc);
    dalloc(ws_mlp_act, np * I_loc);
    dalloc(ws_cos, np * 32);
    dalloc(ws_sin, np * 32);
    dalloc(ws_unfold, nl * Adim);
    dalloc(ws_align_mid, nl * Ldim_loc);
    dalloc(ws_align_out, nl * Ldim);
    dalloc(ws_span_out, ns * Ldim);
    dalloc(ws_x_fp8, std::max(np * std::max(D, I_loc), nl * Adim));
    dalloc(ws_act_amax, 1);
    dalloc(ws_act_scale, 1);
    // ws_fp32_out (~60 MiB/GPU) is only used by offline FP32 host-parity tests;
    // allocate it lazily inside encode_patches_to_host_fp32().
  }

  // Row-major Y[M, N] = X[M, K] @ W[N, K]^T via cached col-major cuBLASLt plan.
  void gemm_bf16_impl(const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y,
                      int M, int N, int K, bool out_f32, cudaStream_t stream) {
    GemmKey key{M, N, K, out_f32 ? 1 : 0};
    auto it = gemm_cache.find(key);
    if (it == gemm_cache.end()) {
      CachedGemmPlan plan;
      const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K));
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K));
      DSV41_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, c_type, N, M, N));
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      DSV41_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
          lt_handle, op_desc, plan.a_desc, plan.b_desc, plan.c_desc,
          plan.c_desc, pref, 1, &heur, &returned));
      if (returned == 0) {
        cublasLtMatrixLayoutDestroy(plan.a_desc);
        cublasLtMatrixLayoutDestroy(plan.b_desc);
        cublasLtMatrixLayoutDestroy(plan.c_desc);
        throw std::runtime_error("cuBLASLt found no algorithm for vision GEMM");
      }
      plan.algo = heur.algo;
      it = gemm_cache.emplace(key, plan).first;
    }

    const auto& plan = it->second;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    DSV41_CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc, &alpha, W, plan.a_desc,
                                      X, plan.b_desc, &beta, Y, plan.c_desc, Y,
                                      plan.c_desc, &plan.algo, lt_ws,
                                      lt_ws_bytes, stream));
  }

  void gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W,
                 __nv_bfloat16* Y, int M, int N, int K, cudaStream_t stream) {
    gemm_bf16_impl(X, W, Y, M, N, K, false, stream);
  }

  void gemm_bf16_f32out(const __nv_bfloat16* X, const __nv_bfloat16* W,
                        float* Y, int M, int N, int K, cudaStream_t stream) {
    gemm_bf16_impl(X, W, Y, M, N, K, true, stream);
  }

  // Hopper SM90 FP8 E4M3 W8A8 GEMM (2x TensorCore TFLOPS, 100% CUDA-Graph safe).
  // Falls back cleanly to BF16 whenever shapes are not 16-aligned or FP8 disabled.
  void gemm_linear(const __nv_bfloat16* X, const __nv_bfloat16* W_bf16,
                   const Fp8Weight& W_fp8, __nv_bfloat16* Y, int M, int N,
                   int K, cudaStream_t stream) {
    if (!use_fp8_vit || W_fp8.data == nullptr || W_fp8.scale_dev == nullptr ||
        (M & 15) != 0 || (N & 15) != 0 || (K & 15) != 0) {
      gemm_bf16(X, W_bf16, Y, M, N, K, stream);
      return;
    }
    const size_t x_elems = static_cast<size_t>(M) * K;
    DSV41_CUDA_CHECK(cudaMemsetAsync(ws_act_amax, 0, sizeof(float), stream));
    vit_amax_bf16_kernel<<<64, 256, 0, stream>>>(X, x_elems, ws_act_amax);
    const size_t n4 = x_elems >> 2;
    vit_bf16_to_fp8_e4m3_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256,
                                  0, stream>>>(X, x_elems, ws_act_amax,
                                               ws_act_scale, ws_x_fp8);

    GemmKey key{M, N, K, 2};
    auto it = gemm_fp8_cache.find(key);
    if (it == gemm_fp8_cache.end()) {
      CachedGemmPlan plan;
      DSV41_CUBLAS_CHECK(
          cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K));
      DSV41_CUBLAS_CHECK(
          cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M, K));
      DSV41_CUBLAS_CHECK(
          cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M, N));
      const float* a_sc = W_fp8.scale_dev;
      const float* b_sc = ws_act_scale;
      DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          op_desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc,
          sizeof(a_sc)));
      DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          op_desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc,
          sizeof(b_sc)));
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
          lt_handle, op_desc_fp8, plan.a_desc, plan.b_desc, plan.c_desc,
          plan.c_desc, pref, 1, &heur, &returned);
      if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
        cublasLtMatrixLayoutDestroy(plan.a_desc);
        cublasLtMatrixLayoutDestroy(plan.b_desc);
        cublasLtMatrixLayoutDestroy(plan.c_desc);
        gemm_bf16(X, W_bf16, Y, M, N, K, stream);
        return;
      }
      plan.algo = heur.algo;
      it = gemm_fp8_cache.emplace(key, plan).first;
    }
    const auto& plan = it->second;
    const float* a_sc = W_fp8.scale_dev;
    const float* b_sc = ws_act_scale;
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc,
        sizeof(a_sc)));
    DSV41_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc,
        sizeof(b_sc)));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    DSV41_CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc_fp8, &alpha,
                                      W_fp8.data, plan.a_desc, ws_x_fp8,
                                      plan.b_desc, &beta, Y, plan.c_desc, Y,
                                      plan.c_desc, &plan.algo, lt_ws,
                                      lt_ws_bytes, stream));
  }

  void run_vit_body(int n_vit_h, int n_vit_w, cudaStream_t stream) {
    const auto& vc = cfg.vision_config;
    const int D = vc.hidden_size;            // 1024
    const int H = vc.num_attention_heads;    // 16
    const int I = vc.intermediate_size;      // 2816
    const int Pdim = vc.patch_in_dim();      // 588
    const int r = vc.downsample_ratio;       // 3
    const int Adim = vc.aligner_in_dim();    // 9216
    const int Ldim = cfg.text_config.hidden_size;  // 5120
    const int N = n_vit_h * n_vit_w;
    const int n_llm_h = (n_vit_h + r - 1) / r;
    const int n_llm_w = (n_vit_w + r - 1) / r;
    const int M_llm = n_llm_h * n_llm_w;

    const bool use_tp = (tp_world > 1);
    if (use_tp) {
      if (!tp_linked) {
        throw std::runtime_error(
            "Dsv41VisionEncoder: link_tp_peers() must be called when tp_world > 1");
      }
      if (N > kTpMaxPatches || M_llm > kTpMaxLlm) {
        throw std::runtime_error(
            "Dsv41VisionEncoder: image exceeds TP P2P buffer capacity");
      }
    }
    const int H_loc = H / tp_world;
    const int D_loc = D / tp_world;
    const int I_loc = I / tp_world;
    const int Ldim_loc = Ldim / tp_world;

    auto p2p_barrier = [&]() {
      vit_p2p_barrier_kernel<<<1, 32, 0, stream>>>(
          d_local_gen, d_p2p_flags, peer_flags[0], peer_flags[1], peer_flags[2],
          peer_flags[3], tp_rank, tp_world);
    };

    // 1. PatchEmbed (Linear 588 -> 1024 + bias) reading ws_patches directly
    // (populated by caller via H2D or Wave 166 GPU bicubic+patchify).
    gemm_bf16(ws_patches, patch_w, ws_hidden, N, D, Pdim, stream);
    {
      const int total = N * D;
      add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_hidden, patch_b, N, D);
    }

    // 2. Precompute 2D RoPE cos/sin [N, 32]
    compute_vision_rope_kernel<<<N, 32, 0, stream>>>(ws_cos, ws_sin, n_vit_h,
                                                     n_vit_w, vc.rope_theta);

    // 3. 32 Transformer blocks
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(vc.head_dim()));
    constexpr float kVitEps = 1e-6f;
    const size_t n_vec_d = (static_cast<size_t>(N) * D) >> 3;
    for (int l = 0; l < vc.num_hidden_layers; ++l) {
      const auto& blk = blocks[static_cast<size_t>(l)];

      // norm1 -> wqkv -> split + 2D RoPE -> FlashAttn -> wo + bias + residual
      rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, blk.norm1_w,
                                                 ws_norm, N, D, kVitEps);
      gemm_linear(ws_norm, blk.wqkv_w, blk.wqkv_fp8, ws_qkv, N, 3 * D_loc, D,
                  stream);
      split_qkv_rope2d_kernel<<<dim3(N, H_loc), 32, 0, stream>>>(
          ws_qkv, blk.wqkv_b, ws_cos, ws_sin, ws_q, ws_k, ws_v, N, H_loc);
      {
        const float scale_log2 = attn_scale * 1.4426950408889634f;
        constexpr size_t kWgSmem = 4 * 64 * 64 * sizeof(__nv_bfloat16);
        vision_flash_attn_wgmma_d64_kernel
            <<<dim3((N + 63) / 64, H_loc), 128, kWgSmem, stream>>>(
                ws_q, ws_k, ws_v, ws_attn_out, N, H_loc, scale_log2);
      }
      if (use_tp) {
        gemm_linear(ws_attn_out, blk.wo_w, blk.wo_fp8, ws_proj_a, N, D, D_loc,
                    stream);
        p2p_barrier();
        vit_p2p_allreduce_residual_add_bf16_kernel
            <<<static_cast<unsigned>((n_vec_d + 255) / 256), 256, 0, stream>>>(
                ws_hidden, peer_proj_a[0], peer_proj_a[1], peer_proj_a[2],
                peer_proj_a[3], blk.wo_b, N, D, tp_world);
      } else {
        gemm_linear(ws_attn_out, blk.wo_w, blk.wo_fp8, ws_proj, N, D, D, stream);
        const int total = N * D;
        residual_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_hidden, ws_proj, blk.wo_b, N, D);
      }

      // norm2 -> w1 (no bias) -> SwiGLU -> w2 (no bias) + residual
      rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, blk.norm2_w,
                                                 ws_norm, N, D, kVitEps);
      gemm_linear(ws_norm, blk.mlp_w1, blk.mlp_w1_fp8, ws_mlp_w1, N, 2 * I_loc,
                  D, stream);
      {
        const int total = N * I_loc;
        swiglu_split_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_mlp_w1, ws_mlp_act, N, I_loc);
      }
      if (use_tp) {
        gemm_linear(ws_mlp_act, blk.mlp_w2, blk.mlp_w2_fp8, ws_proj_b, N, D,
                    I_loc, stream);
        p2p_barrier();
        vit_p2p_allreduce_residual_add_bf16_kernel
            <<<static_cast<unsigned>((n_vec_d + 255) / 256), 256, 0, stream>>>(
                ws_hidden, peer_proj_b[0], peer_proj_b[1], peer_proj_b[2],
                peer_proj_b[3], nullptr, N, D, tp_world);
      } else {
        gemm_linear(ws_mlp_act, blk.mlp_w2, blk.mlp_w2_fp8, ws_proj, N, D, I,
                    stream);
        const int total = N * D;
        residual_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            ws_hidden, ws_proj, nullptr, N, D);
      }
    }

    // 4. Final ViT RMSNorm (eps=1e-6)
    rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(ws_hidden, final_norm_w,
                                               ws_norm, N, D, kVitEps);

    // 5. Aligner: 3x3 channel-first unfold -> w1 + b1 + erf-GELU -> w2 + b2
    aligner_unfold_bf16_kernel<<<M_llm, 256, 0, stream>>>(
        ws_norm, ws_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w, D, r);
    gemm_linear(ws_unfold, align_w1, align_w1_fp8, ws_align_mid, M_llm,
                Ldim_loc, Adim, stream);
    {
      const int total = M_llm * Ldim_loc;
      bias_gelu_erf_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_align_mid, align_b1, M_llm, Ldim_loc);
    }
    if (use_tp) {
      gemm_linear(ws_align_mid, align_w2, align_w2_fp8, ws_align_p2p, M_llm,
                  Ldim, Ldim_loc, stream);
      p2p_barrier();
      const size_t n_vec_l = (static_cast<size_t>(M_llm) * Ldim) >> 3;
      vit_p2p_allreduce_bias_bf16_kernel
          <<<static_cast<unsigned>((n_vec_l + 255) / 256), 256, 0, stream>>>(
              ws_align_out, peer_align_p2p[0], peer_align_p2p[1],
              peer_align_p2p[2], peer_align_p2p[3], align_b2, M_llm, Ldim,
              tp_world);
      // Trailing barrier guarantees all peers finish reading ws_align_p2p
      // before any peer enters the next frame's graph!
      p2p_barrier();
    } else {
      gemm_linear(ws_align_mid, align_w2, align_w2_fp8, ws_align_out, M_llm,
                  Ldim, Ldim, stream);
      const int total = M_llm * Ldim;
      add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          ws_align_out, align_b2, M_llm, Ldim);
    }
  }

  // Replay a compact per-shape graph covering PatchEmbed + 32 blocks + Aligner.
  // When patches_bf16_host != nullptr, stages & copies patches into ws_patches
  // first; when nullptr, ws_patches is already populated on GPU!
  void run_vit_and_aligner(const uint16_t* patches_bf16_host, int n_vit_h,
                           int n_vit_w, cudaStream_t stream) {
    const auto& vc = cfg.vision_config;
    const int r = vc.downsample_ratio;
    const int N = n_vit_h * n_vit_w;
    const int n_llm_h = (n_vit_h + r - 1) / r;
    const int n_llm_w = (n_vit_w + r - 1) / r;
    const int M_llm = n_llm_h * n_llm_w;
    const int M_span = n_llm_h * (n_llm_w + 1) + 2;
    const size_t patch_elems = static_cast<size_t>(N) * vc.patch_in_dim();

    ensure_workspace(N, M_llm, M_span);
    if (patches_bf16_host != nullptr) {
      ensure_pinned(patch_elems);
      std::memcpy(pinned_patches, patches_bf16_host,
                  patch_elems * sizeof(uint16_t));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          ws_patches, pinned_patches, patch_elems * sizeof(uint16_t),
          cudaMemcpyHostToDevice, stream));
    }

    const uint64_t key = shape_key(n_vit_h, n_vit_w);
    auto it = vit_graphs.find(key);
    if (it == vit_graphs.end()) {
      GraphEntry entry;
      DSV41_CUDA_CHECK(cudaStreamBeginCapture(
          stream, cudaStreamCaptureModeThreadLocal));
      run_vit_body(n_vit_h, n_vit_w, stream);
      DSV41_CUDA_CHECK(cudaStreamEndCapture(stream, &entry.graph));
      DSV41_CUDA_CHECK(
          cudaGraphInstantiateWithFlags(&entry.exec, entry.graph, 0));
      it = vit_graphs.emplace(key, entry).first;
    }
    DSV41_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
  }

  // Wave 166 GPU preprocess: H2D raw uint8 RGB -> separable GPU Catmull-Rom
  // bicubic resize -> gray-127 pad -> [-1,1] BF16 normalize & 14x14 patchify
  // directly into ws_patches (0.15 ms on H20, zero CPU RowPool latency!).
  VisionImagePlan preprocess_rgb_on_gpu(const uint8_t* rgb_hwc_host, int height,
                                        int width, cudaStream_t stream) {
    const auto& vc = cfg.vision_config;
    VisionImagePlan plan = plan_vision_image_grid(width, height, vc);
    const int bw = plan.best_width;
    const int bh = plan.best_height;
    const int p = vc.patch_size;
    const int r = vc.downsample_ratio;
    const int N = plan.num_vit_patches();
    const int M_llm = plan.num_aligner_tokens();
    const int M_span = plan.num_span_tokens();
    ensure_workspace(N, M_llm, M_span);

    int rw = bw, rh = bh, off_x = 0, off_y = 0;
    if (!(vc.max_wh_ratio.has_value() &&
          static_cast<double>(width) >= (*vc.max_wh_ratio) * height)) {
      const double x_ratio = static_cast<double>(bw) / static_cast<double>(width);
      const double y_ratio = static_cast<double>(bh) / static_cast<double>(height);
      if (x_ratio < y_ratio) {
        rw = bw;
        rh = std::max(1, std::min(bh, static_cast<int>(std::llround(height * x_ratio))));
      } else {
        rh = bh;
        rw = std::max(1, std::min(bw, static_cast<int>(std::llround(width * y_ratio))));
      }
      off_x = (bw - rw) / 2;
      off_y = (bh - rh) / 2;
    }

    const size_t rgb_bytes =
        static_cast<size_t>(height) * static_cast<size_t>(width) * 3u;
    const size_t tmp_elems =
        static_cast<size_t>(height) * static_cast<size_t>(rw) * 3u;
    ensure_gpu_preprocess(rgb_bytes, tmp_elems);

    std::memcpy(pinned_rgb, rgb_hwc_host, rgb_bytes);
    DSV41_CUDA_CHECK(cudaMemcpyAsync(ws_rgb_u8, pinned_rgb, rgb_bytes,
                                     cudaMemcpyHostToDevice, stream));
    const dim3 blk(16, 16);
    const dim3 grd_h((rw + 15) / 16, (height + 15) / 16);
    gpu_bicubic_horiz_u8_to_f32_kernel<<<grd_h, blk, 0, stream>>>(
        ws_rgb_u8, ws_resize_tmp, height, width, rw);
    const dim3 grd_v((bw + 15) / 16, (bh + 15) / 16);
    gpu_bicubic_vert_pad_patchify_bf16_kernel<<<grd_v, blk, 0, stream>>>(
        ws_resize_tmp, ws_patches, height, rw, rh, bw, bh, off_x, off_y, p,
        plan.n_vit_w);
    (void)r;
    return plan;
  }
};

Dsv41VisionEncoder::Dsv41VisionEncoder(const Dsv41Config& cfg,
                                       const std::string& model_dir,
                                       int device_id, int tp_rank,
                                       int tp_world) {
  // Open only the shards that hold vision.*, aligner.*, or image_* tensors.
  SafetensorsOpenOptions opts;
  opts.use_mmap = true;
  opts.allow_missing_shards = true;
  const std::string index_path = model_dir + "/model.safetensors.index.json";
  std::ifstream f(index_path, std::ios::binary);
  if (f) {
    nlohmann::json idx = nlohmann::json::parse(f);
    const auto& wm = idx.at("weight_map");
    std::set<std::string> uniq;
    for (auto it = wm.begin(); it != wm.end(); ++it) {
      const std::string& k = it.key();
      if (k.rfind("vision.", 0) == 0 || k.rfind("aligner.", 0) == 0 ||
          k == "image_start" || k == "image_newline" || k == "image_end") {
        uniq.insert(it.value().get<std::string>());
      }
    }
    opts.only_shard_files.assign(uniq.begin(), uniq.end());
  }
  Dsv41Safetensors st(model_dir, opts);
  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg;
  impl_->device_id = device_id;
  impl_->tp_rank = tp_rank;
  impl_->tp_world = tp_world;
  impl_->init_cublas();
  impl_->load_weights(st);
}

Dsv41VisionEncoder::Dsv41VisionEncoder(const Dsv41Config& cfg,
                                       const Dsv41Safetensors& weights,
                                       int device_id, int tp_rank,
                                       int tp_world) {
  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg;
  impl_->device_id = device_id;
  impl_->tp_rank = tp_rank;
  impl_->tp_world = tp_world;
  impl_->init_cublas();
  impl_->load_weights(weights);
}

Dsv41VisionEncoder::~Dsv41VisionEncoder() = default;

void Dsv41VisionEncoder::link_tp_peers(
    const std::vector<Dsv41VisionEncoder*>& peers) {
  const int W = static_cast<int>(peers.size());
  if (W <= 1) return;
  if (W > 4) {
    throw std::invalid_argument("Dsv41VisionEncoder::link_tp_peers max 4 ranks");
  }
  for (int r = 0; r < W; ++r) {
    auto& im = *peers[static_cast<size_t>(r)]->impl_;
    if (im.tp_world != W || im.tp_rank != r) {
      throw std::invalid_argument(
          "Dsv41VisionEncoder::link_tp_peers rank/world mismatch");
    }
    DSV41_CUDA_CHECK(cudaSetDevice(im.device_id));
    im.clear_vit_graphs();
    const int D = im.cfg.vision_config.hidden_size;
    const int Ldim = im.cfg.text_config.hidden_size;
    if (!im.ws_proj_a) {
      const size_t pb = static_cast<size_t>(Impl::kTpMaxPatches) * D *
                        sizeof(__nv_bfloat16);
      const size_t ab = static_cast<size_t>(Impl::kTpMaxLlm) * Ldim *
                        sizeof(__nv_bfloat16);
      DSV41_CUDA_CHECK(cudaMalloc(&im.ws_proj_a, pb));
      DSV41_CUDA_CHECK(cudaMalloc(&im.ws_proj_b, pb));
      DSV41_CUDA_CHECK(cudaMalloc(&im.ws_align_p2p, ab));
      DSV41_CUDA_CHECK(cudaMalloc(&im.d_p2p_flags, 4 * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&im.d_local_gen, sizeof(uint32_t)));
      im.weights_vram_bytes += 2 * pb + ab + 5 * sizeof(uint32_t);
    }
    DSV41_CUDA_CHECK(cudaMemset(im.d_p2p_flags, 0, 4 * sizeof(uint32_t)));
    DSV41_CUDA_CHECK(cudaMemset(im.d_local_gen, 0, sizeof(uint32_t)));
    for (int p = 0; p < W; ++p) {
      if (p == r) continue;
      const int peer_dev = peers[static_cast<size_t>(p)]->impl_->device_id;
      cudaError_t err = cudaDeviceEnablePeerAccess(peer_dev, 0);
      if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        DSV41_CUDA_CHECK(err);
      }
      cudaGetLastError();
    }
  }
  for (int r = 0; r < W; ++r) {
    auto& im = *peers[static_cast<size_t>(r)]->impl_;
    for (int p = 0; p < W; ++p) {
      auto& pim = *peers[static_cast<size_t>(p)]->impl_;
      im.peer_proj_a[p] = pim.ws_proj_a;
      im.peer_proj_b[p] = pim.ws_proj_b;
      im.peer_align_p2p[p] = pim.ws_align_p2p;
      im.peer_flags[p] = pim.d_p2p_flags;
    }
    im.tp_linked = true;
  }
}

int Dsv41VisionEncoder::tp_rank() const { return impl_->tp_rank; }
int Dsv41VisionEncoder::tp_world() const { return impl_->tp_world; }

const Dsv41VisionConfig& Dsv41VisionEncoder::vision_config() const {
  return impl_->cfg.vision_config;
}

bool Dsv41VisionEncoder::has_delimiter_embeddings() const {
  return impl_->image_start != nullptr && impl_->image_newline != nullptr &&
         impl_->image_end != nullptr;
}

size_t Dsv41VisionEncoder::weights_vram_bytes() const {
  return impl_->weights_vram_bytes;
}

size_t Dsv41VisionEncoder::workspace_vram_bytes() const {
  return impl_->ws_vram_bytes;
}

VisionEncodeOutput Dsv41VisionEncoder::encode_patches_to_device_bf16(
    const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
    void* cuda_stream) {
  DSV41_CUDA_CHECK(cudaSetDevice(impl_->device_id));
  cudaStream_t stream =
      cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : impl_->own_stream;

  const auto& vc = impl_->cfg.vision_config;
  const int r = vc.downsample_ratio;

  const auto t0 = std::chrono::steady_clock::now();
  impl_->run_vit_and_aligner(patches_bf16_host, n_vit_h, n_vit_w, stream);
  if (!cuda_stream) {
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto t1 = std::chrono::steady_clock::now();

  VisionEncodeOutput res;
  res.plan.n_vit_h = n_vit_h;
  res.plan.n_vit_w = n_vit_w;
  res.plan.best_height = n_vit_h * vc.patch_size;
  res.plan.best_width = n_vit_w * vc.patch_size;
  res.plan.n_llm_h = (n_vit_h + r - 1) / r;
  res.plan.n_llm_w = (n_vit_w + r - 1) / r;
  res.hidden_size = impl_->cfg.text_config.hidden_size;
  res.embeddings_bf16_dev = impl_->ws_align_out;
  res.num_rows = res.plan.num_aligner_tokens();
  res.vit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

VisionEncodeOutput Dsv41VisionEncoder::encode_patches_span_to_device_bf16(
    const uint16_t* patches_bf16_host, const VisionImagePlan& plan,
    void* cuda_stream) {
  if (!has_delimiter_embeddings()) {
    throw std::runtime_error(
        "encode_patches_span_to_device_bf16 requires image_{start,newline,end} tensors");
  }
  DSV41_CUDA_CHECK(cudaSetDevice(impl_->device_id));
  cudaStream_t stream =
      cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : impl_->own_stream;

  const auto t0 = std::chrono::steady_clock::now();
  impl_->run_vit_and_aligner(patches_bf16_host, plan.n_vit_h, plan.n_vit_w,
                             stream);
  const int Ldim = impl_->cfg.text_config.hidden_size;
  const int n_span = plan.num_span_tokens();
  build_image_span_bf16_kernel<<<n_span, 256, 0, stream>>>(
      impl_->ws_align_out, impl_->image_start, impl_->image_newline,
      impl_->image_end, impl_->ws_span_out, plan.n_llm_h, plan.n_llm_w, Ldim);
  if (!cuda_stream) {
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto t1 = std::chrono::steady_clock::now();

  VisionEncodeOutput res;
  res.plan = plan;
  res.hidden_size = Ldim;
  res.embeddings_bf16_dev = impl_->ws_span_out;
  res.num_rows = n_span;
  res.vit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

VisionEncodeOutput Dsv41VisionEncoder::encode_rgb_span_to_device_bf16(
    const uint8_t* rgb_hwc_host, int height, int width, void* cuda_stream) {
  if (!has_delimiter_embeddings()) {
    throw std::runtime_error(
        "encode_rgb_span_to_device_bf16 requires image_{start,newline,end} tensors");
  }
  DSV41_CUDA_CHECK(cudaSetDevice(impl_->device_id));
  cudaStream_t stream =
      cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : impl_->own_stream;

  const auto t0 = std::chrono::steady_clock::now();
  const VisionImagePlan plan =
      impl_->preprocess_rgb_on_gpu(rgb_hwc_host, height, width, stream);
  impl_->run_vit_and_aligner(nullptr, plan.n_vit_h, plan.n_vit_w, stream);
  const int Ldim = impl_->cfg.text_config.hidden_size;
  const int n_span = plan.num_span_tokens();
  build_image_span_bf16_kernel<<<n_span, 256, 0, stream>>>(
      impl_->ws_align_out, impl_->image_start, impl_->image_newline,
      impl_->image_end, impl_->ws_span_out, plan.n_llm_h, plan.n_llm_w, Ldim);
  if (!cuda_stream) {
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto t1 = std::chrono::steady_clock::now();

  VisionEncodeOutput res;
  res.plan = plan;
  res.hidden_size = Ldim;
  res.embeddings_bf16_dev = impl_->ws_span_out;
  res.num_rows = n_span;
  res.vit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

std::vector<float> Dsv41VisionEncoder::encode_patches_to_host_fp32(
    const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
    VisionImagePlan* out_plan, double* out_ms) {
  auto res = encode_patches_to_device_bf16(patches_bf16_host, n_vit_h, n_vit_w,
                                           nullptr);
  const size_t total =
      static_cast<size_t>(res.num_rows) * static_cast<size_t>(res.hidden_size);
  if (impl_->ws_fp32_out == nullptr || impl_->ws_fp32_out_elems < total) {
    if (impl_->ws_fp32_out) {
      cudaFree(impl_->ws_fp32_out);
      impl_->ws_fp32_out = nullptr;
      impl_->ws_fp32_out_elems = 0;
    }
    DSV41_CUDA_CHECK(cudaMalloc(&impl_->ws_fp32_out, total * sizeof(float)));
    impl_->ws_fp32_out_elems = total;
  }
  bf16_to_fp32_kernel<<<(total + 255) / 256, 256, 0, impl_->own_stream>>>(
      impl_->ws_align_out, impl_->ws_fp32_out, total);
  std::vector<float> host_out(total);
  DSV41_CUDA_CHECK(cudaMemcpyAsync(host_out.data(), impl_->ws_fp32_out,
                                   total * sizeof(float),
                                   cudaMemcpyDeviceToHost, impl_->own_stream));
  DSV41_CUDA_CHECK(cudaStreamSynchronize(impl_->own_stream));
  if (out_plan) *out_plan = res.plan;
  if (out_ms) *out_ms = res.vit_ms;
  return host_out;
}

std::vector<float> Dsv41VisionEncoder::encode_rgb_to_host_fp32(
    const uint8_t* rgb_hwc_host, int height, int width,
    VisionImagePlan* out_plan, double* out_ms) {
  auto pre = preprocess_rgb_to_vision_patches(rgb_hwc_host, height, width,
                                              impl_->cfg.vision_config);
  auto out = encode_patches_to_host_fp32(
      pre.patches_bf16.data(), pre.plan.n_vit_h, pre.plan.n_vit_w, nullptr,
      out_ms);
  if (out_plan) *out_plan = pre.plan;
  return out;
}

}  // namespace umminfer::deepseek_v41
