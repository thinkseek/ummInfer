// SPDX-License-Identifier: Apache-2.0
// Minimal PNG writer plus the H3 pixel convention. H3 VAE output is
// ImageNet-normalized RGB over a [0,1] base (not [-1,1]), and the reference
// quantizes by truncation after un-normalizing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace umminfer::h3 {

struct RgbaImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgba;  // width*height*4, row-major, top-left origin

  RgbaImage() = default;
  RgbaImage(int w, int h) : width(w), height(h), rgba(static_cast<size_t>(w) * h * 4) {}
};

// 8-bit RGBA PNG, no interlace, filter 0, zlib deflate.
std::string encode_png(const RgbaImage& img);

// Convert ImageNet-normalized CHW float RGB to RGBA bytes.
//   pixel = clamp(raw * std[c] + mean[c], 0, 1); byte = trunc(pixel * 255)
// matching decoders.py uint8 truncation. Alpha is fixed at 255.
RgbaImage imagenet_chw_to_rgba(const float* chw, int height, int width);

}  // namespace umminfer::h3
