// SPDX-License-Identifier: Apache-2.0
// Shared Qwen2-VL style image preprocessing: stb decode, smart_resize,
// torchvision antialias bicubic resize and merged temporal-2 patch packing.
// omni and qwen38 share the still-image path; qwen38 adds video frames in its
// own adapter on top of bicubic_resize.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace umminfer::native_common {

struct PreprocessedImage {
  // Pre-merge patch rows: grid_t * grid_h * grid_w rows of 1536 (864 for the
  // reference image). The vision tower merger does the 2x2 merge.
  std::vector<float> pixel_values;
  int grid_t = 0, grid_h = 0, grid_w = 0;
  int resized_h = 0, resized_w = 0;
  bool is_video = false;
  int rows() const { return grid_t * grid_h * grid_w; }
  static constexpr int kPatchDim = 3 * 2 * 16 * 16;  // 1536
};

// smart_resize from image_processing_qwen2_vl.py: factor = patch * merge = 32.
void smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int* out_h, int* out_w);

// Resize/normalize/reorder an in-memory RGB image into merged patch rows.
PreprocessedImage preprocess_rgb(const uint8_t* rgb, int src_h, int src_w,
                                 int min_pixels, int max_pixels);

// Decode an image file then run preprocess_rgb with the given bounds.
PreprocessedImage preprocess_image(const std::string& path, int min_pixels,
                                   int max_pixels);

// Separable antialias bicubic over an HxWx3 RGB float buffer (0..255).
std::vector<float> bicubic_resize(const std::vector<float>& src, int sh, int sw,
                                  int dh, int dw);

// Decode + bicubic resize only; returns HxWx3 uint8-equivalent floats.
std::vector<float> resize_image_rgb(const uint8_t* rgb, int src_h, int src_w,
                                    int dst_h, int dst_w);

// Decode an image file to tightly packed HxWx3 RGB bytes.
std::vector<uint8_t> decode_image_rgb(const std::string& path, int* h, int* w);

}  // namespace umminfer::native_common
