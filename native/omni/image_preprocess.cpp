// SPDX-License-Identifier: Apache-2.0
// Thin forwarding layer. The decode/resize/pack implementation is shared in
// native_common; stb_image's single implementation is compiled there.
#include "image_preprocess.hpp"

namespace umminfer::omni {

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

}  // namespace umminfer::omni
