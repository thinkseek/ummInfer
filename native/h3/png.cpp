// SPDX-License-Identifier: Apache-2.0
#include "png.hpp"

#include <zlib.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace umminfer::h3 {
namespace {

uint32_t be32(uint32_t v) {
  return ((v & 0xffu) << 24) | (((v >> 8) & 0xffu) << 16) |
         (((v >> 16) & 0xffu) << 8) | ((v >> 24) & 0xffu);
}

void append_u32(std::string& out, uint32_t v) {
  uint32_t b = be32(v);
  out.append(reinterpret_cast<const char*>(&b), 4);
}

void append_chunk(std::string& out, const char type[4],
                  const std::vector<uint8_t>& data) {
  append_u32(out, static_cast<uint32_t>(data.size()));
  const size_t pos = out.size();
  out.append(type, 4);
  out.append(reinterpret_cast<const char*>(data.data()), data.size());
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, reinterpret_cast<const Bytef*>(out.data() + pos),
              4 + data.size());
  append_u32(out, static_cast<uint32_t>(crc));
}

constexpr float kPixelMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kPixelStd[3] = {0.229f, 0.224f, 0.225f};

}  // namespace

std::string encode_png(const RgbaImage& img) {
  if (img.width <= 0 || img.height <= 0)
    throw std::invalid_argument("png: bad dimensions");
  if (img.rgba.size() != static_cast<size_t>(img.width) * img.height * 4)
    throw std::invalid_argument("png: rgba buffer size mismatch");

  const size_t row_bytes = static_cast<size_t>(img.width) * 4;
  std::vector<uint8_t> raw((row_bytes + 1) * img.height);
  for (int y = 0; y < img.height; ++y) {
    raw[y * (row_bytes + 1)] = 0;
    std::memcpy(raw.data() + y * (row_bytes + 1) + 1,
                img.rgba.data() + y * row_bytes, row_bytes);
  }

  uLong bound = compressBound(raw.size());
  std::vector<uint8_t> compressed(bound);
  int rc =
      compress2(compressed.data(), &bound, raw.data(), raw.size(),
                Z_DEFAULT_COMPRESSION);
  if (rc != Z_OK) throw std::runtime_error("png: zlib compress failed");
  compressed.resize(bound);

  std::string out;
  static const uint8_t signature[8] = {0x89, 'P', 'N', 'G',
                                       0x0d, 0x0a, 0x1a, 0x0a};
  out.append(reinterpret_cast<const char*>(signature), 8);

  std::vector<uint8_t> ihdr(13, 0);
  uint32_t w = be32(static_cast<uint32_t>(img.width));
  uint32_t h = be32(static_cast<uint32_t>(img.height));
  std::memcpy(ihdr.data(), &w, 4);
  std::memcpy(ihdr.data() + 4, &h, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  append_chunk(out, "IHDR", ihdr);
  append_chunk(out, "IDAT", compressed);

  std::vector<uint8_t> empty;
  append_chunk(out, "IEND", empty);
  return out;
}

RgbaImage imagenet_chw_to_rgba(const float* chw, int height, int width) {
  RgbaImage out(width, height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      uint8_t* px = out.rgba.data() +
                    (static_cast<size_t>(y) * width + x) * 4;
      for (int c = 0; c < 3; ++c) {
        float v = chw[(static_cast<size_t>(c) * height + y) * width + x] *
                      kPixelStd[c] +
                  kPixelMean[c];
        v = std::fmin(1.0f, std::fmax(0.0f, v));
        // Reference: (v * 255).clamp(0,255).to(uint8), i.e. truncation.
        px[c] = static_cast<uint8_t>(v * 255.0f);
      }
      px[3] = 255;
    }
  return out;
}

}  // namespace umminfer::h3
