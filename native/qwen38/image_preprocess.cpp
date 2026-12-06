// SPDX-License-Identifier: Apache-2.0
// Still-image decode/resize/pack is shared in native_common. This TU keeps
// the qwen38-specific multi-frame video packer and thin namespace forwarders.
#include "image_preprocess.hpp"

#include <algorithm>
#include <stdexcept>

namespace umminfer::qwen38 {

PreprocessedImage preprocess_image(const std::string& path, int min_pixels,
                                   int max_pixels) {
  return native_common::preprocess_image(path, min_pixels, max_pixels);
}

PreprocessedImage preprocess_rgb(const uint8_t* rgb, int src_h, int src_w,
                                 int min_pixels, int max_pixels) {
  return native_common::preprocess_rgb(rgb, src_h, src_w, min_pixels, max_pixels);
}

std::vector<float> resize_image_rgb(const uint8_t* rgb, int src_h, int src_w,
                                    int dst_h, int dst_w) {
  return native_common::resize_image_rgb(rgb, src_h, src_w, dst_h, dst_w);
}

std::vector<uint8_t> decode_image_rgb(const std::string& path, int* h, int* w) {
  return native_common::decode_image_rgb(path, h, w);
}

void smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int* out_h, int* out_w) {
  native_common::smart_resize(height, width, factor, min_pixels, max_pixels,
                              out_h, out_w);
}

PreprocessedImage preprocess_video_frames(
    const std::vector<std::vector<uint8_t>>& frames, int src_h, int src_w,
    int min_pixels, int max_frame_pixels, int max_total_patches) {
  constexpr int kPatch = 16, kMerge = 2, kTemporal = 2, kFactor = 32;
  if (frames.empty() || src_h <= 0 || src_w <= 0) {
    throw std::invalid_argument("preprocess_video_frames requires non-empty frames and positive dimensions");
  }
  const size_t expected_bytes = static_cast<size_t>(src_h) * src_w * 3;
  for (const auto& f : frames) {
    if (f.size() != expected_bytes) {
      throw std::invalid_argument("video frame RGB buffer size mismatch");
    }
  }
  const int n_even = static_cast<int>((frames.size() + 1) / 2) * 2;
  const int grid_t = n_even / kTemporal;
  if (grid_t <= 0) {
    throw std::invalid_argument("video frame count must produce at least 1 temporal slice");
  }
  const int per_slice_patches = std::max(4, max_total_patches / grid_t);
  const int effective_max_pixels =
      std::min(max_frame_pixels, per_slice_patches * kPatch * kPatch);
  const int effective_min_pixels = std::min(min_pixels, effective_max_pixels);
  int dh = 0, dw = 0;
  native_common::smart_resize(src_h, src_w, kFactor, effective_min_pixels,
                              effective_max_pixels, &dh, &dw);
  if (dh % kPatch || dw % kPatch) {
    throw std::runtime_error("smart_resize video output not divisible by patch size");
  }

  const int grid_h = dh / kPatch, grid_w = dw / kPatch;
  const int gh2 = grid_h / kMerge, gw2 = grid_w / kMerge;
  const bool exact_size = (src_h == dh && src_w == dw);
  std::vector<std::vector<float>> resized_frames;
  if (!exact_size) {
    resized_frames.reserve(static_cast<size_t>(n_even));
    std::vector<float> src(expected_bytes);
    for (int i = 0; i < n_even; ++i) {
      const auto& raw =
          frames[std::min<size_t>(static_cast<size_t>(i), frames.size() - 1)];
      for (size_t k = 0; k < expected_bytes; ++k) src[k] = raw[k];
      resized_frames.push_back(native_common::bicubic_resize(src, src_h, src_w, dh, dw));
    }
  }

  PreprocessedImage out;
  out.grid_t = grid_t;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.resized_h = dh;
  out.resized_w = dw;
  out.is_video = true;
  out.pixel_values.resize(static_cast<size_t>(grid_t) * grid_h * grid_w *
                          PreprocessedImage::kPatchDim);

  auto pack_slice = [&](int t, auto read_pixel) {
    for (int gh = 0; gh < gh2; ++gh) {
      for (int gw = 0; gw < gw2; ++gw) {
        for (int msh = 0; msh < kMerge; ++msh) {
          for (int msw = 0; msw < kMerge; ++msw) {
            const int row =
                (((t * gh2 + gh) * gw2 + gw) * kMerge + msh) * kMerge + msw;
            for (int c = 0; c < 3; ++c) {
              for (int ts = 0; ts < kTemporal; ++ts) {
                for (int py = 0; py < kPatch; ++py) {
                  for (int px = 0; px < kPatch; ++px) {
                    const int y = gh * kMerge * kPatch + msh * kPatch + py;
                    const int x = gw * kMerge * kPatch + msw * kPatch + px;
                    const int fidx =
                        (((c * kTemporal + ts) * kPatch + py) * kPatch + px);
                    const float v =
                        read_pixel(ts, (static_cast<size_t>(y) * dw + x) * 3 + c);
                    out.pixel_values[static_cast<size_t>(row) *
                                         PreprocessedImage::kPatchDim +
                                     fidx] = v / 127.5f - 1.0f;
                  }
                }
              }
            }
          }
        }
      }
    }
  };

  for (int t = 0; t < grid_t; ++t) {
    if (exact_size) {
      const auto& f0 =
          frames[std::min<size_t>(static_cast<size_t>(t * 2), frames.size() - 1)];
      const auto& f1 = frames[std::min<size_t>(static_cast<size_t>(t * 2 + 1),
                                               frames.size() - 1)];
      pack_slice(t, [&](int ts, size_t idx) -> float {
        return static_cast<float>((ts == 0 ? f0 : f1)[idx]);
      });
    } else {
      const std::vector<float>& f0 = resized_frames[static_cast<size_t>(t * 2)];
      const std::vector<float>& f1 = resized_frames[static_cast<size_t>(t * 2 + 1)];
      pack_slice(t, [&](int ts, size_t idx) -> float {
        return (ts == 0 ? f0 : f1)[idx];
      });
    }
  }
  return out;
}

}  // namespace umminfer::qwen38
