// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 real-time vision encoder (NaViT SigLIP2 vpm.* + Resampler).
//
// The pure CPU section below reproduces the exact MiniCPM-o preprocessing and
// geometry from modeling_navit_siglip.py / modeling_minicpmo.py /
// processing_minicpmo.py. It is header-inline so the host unit test builds
// without CUDA. The GPU encoder declaration is only visible to nvcc TUs.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace umminfer::minicpmo {

constexpr int kPatch = 14;
constexpr int kVisionDim = 1152;
constexpr int kVisionLayers = 27;
constexpr int kVisionHeads = 16;
constexpr int kVisionInter = 4304;
constexpr int kLlmDim = 4096;
constexpr int kQueries = 64;
constexpr int kResamplerHeads = 32;
constexpr int kPosBuckets = 70;  // SigLIP image_size=980 / patch=14

struct FrameGeometry {
  int src_w = 0, src_h = 0;
  int dst_w = 0, dst_h = 0;  // resized, patch aligned
  int grid_w = 0, grid_h = 0;
  int tokens() const { return grid_w * grid_h; }
};

// Python round() is round-half-to-even on the float ratio.
inline int round_half_even(double x) {
  return static_cast<int>(std::nearbyint(x));  // default FE_TONEAREST
}

// processing_minicpmo.MiniCPMVImageProcessor.ensure_divide.
inline int ensure_divide(int length, int patch_size = kPatch) {
  return std::max(round_half_even(static_cast<double>(length) / patch_size) *
                      patch_size,
                  patch_size);
}

// find_best_resize(original_size, 448, 14, allow_upscale=True).
inline FrameGeometry plan_geometry(int src_w, int src_h,
                                   int scale_resolution = 448,
                                   int patch_size = kPatch) {
  double r = static_cast<double>(src_w) / src_h;
  int h = static_cast<int>(scale_resolution / std::sqrt(r));  // int() trunc
  int w = static_cast<int>(h * r);
  int bw = ensure_divide(w, patch_size);
  int bh = ensure_divide(h, patch_size);
  return {src_w, src_h, bw, bh, bw / patch_size, bh / patch_size};
}

namespace detail {

inline double bicubic_kernel(double x) {
  x = std::fabs(x);
  constexpr double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

struct CoeffRow {
  int xmin;
  std::vector<int> k;  // 2^22 fixed point, normalized weights
};

// precompute_coeffs() for one axis, exact Pillow arithmetic.
inline std::vector<CoeffRow> pil_coeffs(int n_in, int n_out) {
  constexpr double kScale = double(1 << 22);
  const double scale = static_cast<double>(n_in) / n_out;
  const double filterscale = std::max(scale, 1.0);
  const double support = 2.0 * filterscale;
  const double inv_fs = 1.0 / filterscale;
  std::vector<CoeffRow> rows(n_out);
  for (int o = 0; o < n_out; ++o) {
    const double center = (o + 0.5) * scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > n_in) xmax = n_in;
    const int cnt = xmax - xmin;
    std::vector<double> w(cnt);
    double ww = 0.0;
    for (int x = 0; x < cnt; ++x) {
      const int p = x + xmin;
      w[x] = bicubic_kernel((p - center + 0.5) * inv_fs);
      ww += w[x];
    }
    CoeffRow row;
    row.xmin = xmin;
    row.k.resize(cnt);
    for (int x = 0; x < cnt; ++x) {
      // normalize_coeffs_8bpc: signed round to 2^22, then C cast truncates.
      const double nw = ww != 0.0 ? w[x] / ww : 0.0;
      row.k[x] = static_cast<int>(nw * kScale + (nw < 0.0 ? -0.5 : 0.5));
    }
    rows[o] = std::move(row);
  }
  return rows;
}

// Horizontal pass: HxWx3 -> HxWout x3 uint8 with 2^22 rounding. The three
// channels share each tap weight and are accumulated together so the HWC
// bytes load contiguously; integer accumulation order is unchanged.
inline std::vector<uint8_t> pass_horizontal(const uint8_t* src, int h, int w,
                                             int w_out,
                                             const std::vector<CoeffRow>& rows) {
  std::vector<uint8_t> out(static_cast<size_t>(h) * w_out * 3);
  for (int y = 0; y < h; ++y) {
    for (int xo = 0; xo < w_out; ++xo) {
      const CoeffRow& r = rows[xo];
      int64_t ss[3] = {int64_t(1) << 21, int64_t(1) << 21,
                       int64_t(1) << 21};
      for (int x = 0; x < static_cast<int>(r.k.size()); ++x) {
        const uint8_t* p =
            src + (static_cast<size_t>(y) * w + r.xmin + x) * 3;
        const int64_t k = r.k[x];
        ss[0] += int64_t(p[0]) * k;
        ss[1] += int64_t(p[1]) * k;
        ss[2] += int64_t(p[2]) * k;
      }
      uint8_t* o = out.data() + (static_cast<size_t>(y) * w_out + xo) * 3;
      for (int c = 0; c < 3; ++c) {
        int q = static_cast<int>(ss[c] >> 22);
        o[c] = static_cast<uint8_t>(q < 0 ? 0 : (q > 255 ? 255 : q));
      }
    }
  }
  return out;
}

// Vertical pass: HxWx3 -> Hout xW x3 uint8.
inline std::vector<uint8_t> pass_vertical(const uint8_t* src, int w,
                                          int h_out,
                                          const std::vector<CoeffRow>& rows) {
  std::vector<uint8_t> out(static_cast<size_t>(h_out) * w * 3);
  for (int yo = 0; yo < h_out; ++yo) {
    const CoeffRow& r = rows[yo];
    for (int x = 0; x < w; ++x) {
      int64_t ss[3] = {int64_t(1) << 21, int64_t(1) << 21,
                       int64_t(1) << 21};
      for (int y = 0; y < static_cast<int>(r.k.size()); ++y) {
        const uint8_t* p =
            src + (static_cast<size_t>(r.xmin + y) * w + x) * 3;
        const int64_t k = r.k[y];
        ss[0] += int64_t(p[0]) * k;
        ss[1] += int64_t(p[1]) * k;
        ss[2] += int64_t(p[2]) * k;
      }
      uint8_t* o = out.data() + (static_cast<size_t>(yo) * w + x) * 3;
      for (int c = 0; c < 3; ++c) {
        int q = static_cast<int>(ss[c] >> 22);
        o[c] = static_cast<uint8_t>(q < 0 ? 0 : (q > 255 ? 255 : q));
      }
    }
  }
  return out;
}

}  // namespace detail

// Exact Pillow Image.Resampling.BICUBIC resize to uint8 HWC RGB.
inline std::vector<uint8_t> resize_pil_bicubic(const uint8_t* rgb_hwc,
                                               int src_w, int src_h,
                                               int dst_w, int dst_h) {
  const bool horizontal_first =
      !((src_h - dst_h) > 0 && (src_h - dst_h) > (src_w - dst_w) * 2);
  if (horizontal_first) {
    auto hrows = detail::pil_coeffs(src_w, dst_w);
    std::vector<uint8_t> tmp =
        detail::pass_horizontal(rgb_hwc, src_h, src_w, dst_w, hrows);
    auto vrows = detail::pil_coeffs(src_h, dst_h);
    return detail::pass_vertical(tmp.data(), dst_w, dst_h, vrows);
  } else {
    auto vrows = detail::pil_coeffs(src_h, dst_h);
    std::vector<uint8_t> tmp =
        detail::pass_vertical(rgb_hwc, src_w, dst_h, vrows);
    auto hrows = detail::pil_coeffs(src_w, dst_w);
    return detail::pass_horizontal(tmp.data(), dst_h, src_w, dst_w, hrows);
  }
}

// /255 then (x-0.5)/0.5 -> CHW float32 in [-1, 1].
inline std::vector<float> normalize_chw(const uint8_t* rgb_hwc, int w, int h) {
  std::vector<float> chw(static_cast<size_t>(3) * h * w);
  const size_t plane = static_cast<size_t>(h) * w;
  for (int i = 0; i < h * w; ++i) {
    for (int c = 0; c < 3; ++c) {
      float v = static_cast<float>(rgb_hwc[i * 3 + c]) / 255.0f;
      chw[static_cast<size_t>(c) * plane + i] = (v - 0.5f) * 2.0f;
    }
  }
  return chw;
}

// SiglipVisionEmbeddings bucketize position ids for a grid. Row-major token
// order: token index = oh * grid_w + ow. The reference computes fractional
// coords as torch.arange(0, 1-1e-6, 1/nb) where 1/nb is a tensor true-division
// in float32; the float32 multiply form below reproduces its bucket decisions
// exactly at the 70-way boundaries.
inline std::vector<int> navit_position_ids(int grid_h, int grid_w,
                                           int buckets = kPosBuckets) {
  std::vector<int> ids(static_cast<size_t>(grid_h) * grid_w);
  auto bucket = [&](float frac) {
    int b = 0;
    for (int j = 1; j < buckets; ++j) {
      float boundary = static_cast<float>(j) / static_cast<float>(buckets);
      // torch.bucketize(..., right=True): first index where frac < boundary.
      if (frac < boundary) return b;
      ++b;
    }
    return buckets - 1;
  };
  const float step_h = 1.0f / static_cast<float>(grid_h);
  const float step_w = 1.0f / static_cast<float>(grid_w);
  for (int ih = 0; ih < grid_h; ++ih) {
    float fh = static_cast<float>(ih) * step_h;
    int bh = bucket(fh);
    for (int iw = 0; iw < grid_w; ++iw) {
      float fw = static_cast<float>(iw) * step_w;
      int bw = bucket(fw);
      ids[static_cast<size_t>(ih) * grid_w + iw] = bh * buckets + bw;
    }
  }
  return ids;
}

namespace detail {

// One axis encoding of length axis_dim (= embed_dim/2): [sin(m) | cos(m)],
// m = axis_dim/2 frequencies omega = arange(m)/m, 1/10000^omega.
inline std::vector<float> sincos_1d(int axis_dim, const float* pos, int n) {
  const int m = axis_dim / 2;
  std::vector<float> freq(m);
  for (int d = 0; d < m; ++d) {
    float omega = static_cast<float>(d) / static_cast<float>(m);
    freq[d] = 1.0f / std::pow(10000.0f, omega);
  }
  std::vector<float> out(static_cast<size_t>(n) * axis_dim);
  for (int i = 0; i < n; ++i) {
    float* row = out.data() + static_cast<size_t>(i) * axis_dim;
    for (int d = 0; d < m; ++d) {
      float a = pos[i] * freq[d];
      row[d] = std::sin(a);
      row[m + d] = std::cos(a);
    }
  }
  return out;
}

}  // namespace detail

// Resampler 2D sincos table [max_h][max_w][dim]. Reference meshgrid is
// (grid_w, grid_h), so the first dim/2 encodes width and the second height.
inline std::vector<float> resampler_sincos_table(int dim = kLlmDim,
                                                 int max_size = kPosBuckets) {
  const int axis_dim = dim / 2;
  std::vector<float> table(static_cast<size_t>(max_size) * max_size * dim);
  std::vector<float> coords(max_size);
  for (int i = 0; i < max_size; ++i) coords[i] = static_cast<float>(i);
  auto enc_w = detail::sincos_1d(axis_dim, coords.data(), max_size);
  auto enc_h = detail::sincos_1d(axis_dim, coords.data(), max_size);
  for (int h = 0; h < max_size; ++h) {
    for (int w = 0; w < max_size; ++w) {
      float* dst = &table[(static_cast<size_t>(h) * max_size + w) * dim];
      const float* ew = &enc_w[static_cast<size_t>(w) * axis_dim];
      const float* eh = &enc_h[static_cast<size_t>(h) * axis_dim];
      for (int d = 0; d < axis_dim; ++d) {
        dst[d] = ew[d];            // width: [sin|cos]
        dst[axis_dim + d] = eh[d];  // height: [sin|cos]
      }
    }
  }
  return table;
}

// im2col patchify of normalized CHW float [3,h,w] into token-major
// [N][3*patch*patch], column order (c, kh, kw) matching F.unfold / Conv2d.
inline std::vector<float> patchify_chw(const float* chw, int h, int w,
                                       int patch = kPatch) {
  const int gh = h / patch, gw = w / patch;
  const int n = gh * gw;
  std::vector<float> out(static_cast<size_t>(n) * 3 * patch * patch);
  const size_t plane = static_cast<size_t>(h) * w;
  for (int oh = 0; oh < gh; ++oh) {
    for (int ow = 0; ow < gw; ++ow) {
      int tok = oh * gw + ow;
      for (int c = 0; c < 3; ++c) {
        for (int kh = 0; kh < patch; ++kh) {
          for (int kw = 0; kw < patch; ++kw) {
            int col = ((c * patch + kh) * patch + kw);
            out[static_cast<size_t>(tok) * 3 * patch * patch + col] =
                chw[static_cast<size_t>(c) * plane +
                    (oh * patch + kh) * w + (ow * patch + kw)];
          }
        }
      }
    }
  }
  return out;
}

}  // namespace umminfer::minicpmo

#if defined(__CUDACC__)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace umminfer::minicpmo {

// Pure C++/CUDA MiniCPM-o vision tower + 2D perceiver Resampler.
// All weights are BF16; GEMMs accumulate in FP32. Outputs are BF16 on device.
class MinicpmoVisionEncoder {
 public:
  MinicpmoVisionEncoder();
  ~MinicpmoVisionEncoder();

  MinicpmoVisionEncoder(const MinicpmoVisionEncoder&) = delete;
  MinicpmoVisionEncoder& operator=(const MinicpmoVisionEncoder&) = delete;

  // Loads every vpm.* (437) and resampler.* (13) tensor from model_dir.
  bool load(const std::string& model_dir, int gpu_id = 0);

  // Resize/normalize on host, run tower + Resampler, write [64,4096] BF16.
  // Returns token count N (grid_h*grid_w) or -1 on error.
  int encode_rgb_frame(const uint8_t* rgb_hwc, int src_w, int src_h,
                       __nv_bfloat16* d_out_64x4096,
                       cudaStream_t stream = nullptr);

  // Verification hook: also write tower post_layernorm [N,1152] BF16.
  // d_tower must hold N*1152 elements; returns N or -1.
  int encode_tower_rgb(const uint8_t* rgb_hwc, int src_w, int src_h,
                       __nv_bfloat16* d_tower,
                       __nv_bfloat16* d_out_64x4096,
                       cudaStream_t stream = nullptr);

  int last_tokens() const { return last_n_; }
  size_t device_bytes() const { return device_bytes_; }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  int gpu_id_ = 0;
  int last_n_ = 0;
  size_t device_bytes_ = 0;
};

}  // namespace umminfer::minicpmo
#endif
