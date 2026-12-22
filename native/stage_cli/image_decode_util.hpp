// SPDX-License-Identifier: Apache-2.0
// Shared RGB image decoding and video-frame conversion helpers for all native
// multimodal stages (requires stb_image.h and stage_common.hpp to be included).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__) && __has_include(<nvjpeg.h>) && __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nvjpeg.h>
#define UMM_HAS_NVJPEG_LOADER 1
#endif

#include "common/stb_image.h"
#include "qwen38/video_input.hpp"
#include "stage_common.hpp"
#include "umminfer/proto/wire.hpp"

namespace umminfer::stage {

#if defined(UMM_HAS_NVJPEG_LOADER)
namespace detail {

class DynamicNvJpegDecoder {
 public:
  static DynamicNvJpegDecoder& instance() {
    static DynamicNvJpegDecoder dec;
    return dec;
  }

  bool decode_rgb_hwc(const uint8_t* data, size_t len, int& width, int& height,
                      std::vector<uint8_t>& out_rgb) {
    if (!ready_ || len < 3 || data[0] != 0xFF || data[1] != 0xD8) return false;
    std::lock_guard<std::mutex> lk(mu_);
    int prev_dev = 0;
    const bool restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess &&
                              prev_dev != dev_id_);
    if (restore_dev) {
      if (cudaSetDevice(dev_id_) != cudaSuccess) return false;
    }
    auto restore = [&]() {
      if (restore_dev) (void)cudaSetDevice(prev_dev);
    };

    int ncomp = 0;
    nvjpegChromaSubsampling_t subsamp = NVJPEG_CSS_UNKNOWN;
    int widths[NVJPEG_MAX_COMPONENT] = {};
    int heights[NVJPEG_MAX_COMPONENT] = {};
    if (fn_get_info_(handle_, data, len, &ncomp, &subsamp, widths, heights) !=
        NVJPEG_STATUS_SUCCESS) {
      restore();
      return false;
    }
    if (widths[0] <= 0 || heights[0] <= 0 || widths[0] > 8192 ||
        heights[0] > 8192) {
      restore();
      return false;
    }
    const size_t nbytes = static_cast<size_t>(widths[0]) *
                          static_cast<size_t>(heights[0]) * 3u;
    if (nbytes > d_buf_cap_) {
      if (d_buf_) cudaFree(d_buf_);
      d_buf_ = nullptr;
      d_buf_cap_ = 0;
      const size_t alloc_bytes = std::max<size_t>(nbytes, 16u << 20);
      if (cudaMalloc(&d_buf_, alloc_bytes) != cudaSuccess) {
        restore();
        return false;
      }
      d_buf_cap_ = alloc_bytes;
    }
    nvjpegImage_t dst{};
    dst.channel[0] = d_buf_;
    dst.pitch[0] = static_cast<size_t>(widths[0]) * 3u;
    if (fn_decode_(handle_, state_, data, len, NVJPEG_OUTPUT_RGBI, &dst,
                   stream_) != NVJPEG_STATUS_SUCCESS) {
      restore();
      return false;
    }
    out_rgb.resize(nbytes);
    if (cudaMemcpyAsync(out_rgb.data(), d_buf_, nbytes, cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
      restore();
      return false;
    }
    width = widths[0];
    height = heights[0];
    restore();
    return true;
  }

 private:
  DynamicNvJpegDecoder() {
    const char* env = std::getenv("UMM_DISABLE_NVJPEG");
    if (env != nullptr && env[0] == '1' && env[1] == '\0') return;
    lib_ = dlopen("libnvjpeg.so.13", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) lib_ = dlopen("libnvjpeg.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) return;
    fn_create_ = reinterpret_cast<FnCreate>(dlsym(lib_, "nvjpegCreateSimple"));
    fn_state_create_ =
        reinterpret_cast<FnStateCreate>(dlsym(lib_, "nvjpegJpegStateCreate"));
    fn_get_info_ =
        reinterpret_cast<FnGetInfo>(dlsym(lib_, "nvjpegGetImageInfo"));
    fn_decode_ = reinterpret_cast<FnDecode>(dlsym(lib_, "nvjpegDecode"));
    if (!fn_create_ || !fn_state_create_ || !fn_get_info_ || !fn_decode_) return;
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return;
    if (cudaGetDevice(&dev_id_) != cudaSuccess) dev_id_ = 0;
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
      return;
    }
    if (fn_create_(&handle_) != NVJPEG_STATUS_SUCCESS) return;
    if (fn_state_create_(handle_, &state_) != NVJPEG_STATUS_SUCCESS) return;
    ready_ = true;
  }

  using FnCreate = nvjpegStatus_t (*)(nvjpegHandle_t*);
  using FnStateCreate = nvjpegStatus_t (*)(nvjpegHandle_t, nvjpegJpegState_t*);
  using FnGetInfo = nvjpegStatus_t (*)(nvjpegHandle_t, const unsigned char*,
                                       size_t, int*, nvjpegChromaSubsampling_t*,
                                       int*, int*);
  using FnDecode = nvjpegStatus_t (*)(nvjpegHandle_t, nvjpegJpegState_t,
                                      const unsigned char*, size_t,
                                      nvjpegOutputFormat_t, nvjpegImage_t*,
                                      cudaStream_t);

  void* lib_ = nullptr;
  FnCreate fn_create_ = nullptr;
  FnStateCreate fn_state_create_ = nullptr;
  FnGetInfo fn_get_info_ = nullptr;
  FnDecode fn_decode_ = nullptr;
  nvjpegHandle_t handle_ = nullptr;
  nvjpegJpegState_t state_ = nullptr;
  cudaStream_t stream_ = nullptr;
  uint8_t* d_buf_ = nullptr;
  size_t d_buf_cap_ = 0;
  int dev_id_ = 0;
  bool ready_ = false;
  std::mutex mu_;
};

}  // namespace detail
#endif

template <typename ImageInputT>
inline ImageInputT decode_rgb_image_from_url(const std::string& url,
                                             const char* stage_label) {
  const std::string bytes = load_image_bytes(url);
  int width = 0, height = 0, channels = 0;
#if defined(UMM_HAS_NVJPEG_LOADER)
  if (bytes.size() >= 3 && static_cast<uint8_t>(bytes[0]) == 0xFF &&
      static_cast<uint8_t>(bytes[1]) == 0xD8) {
    ImageInputT img;
    if (detail::DynamicNvJpegDecoder::instance().decode_rgb_hwc(
            reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
            width, height, img.rgb_hwc)) {
      img.width = width;
      img.height = height;
      return img;
    }
  }
#endif
  stbi_uc* pixels = stbi_load_from_memory(
      reinterpret_cast<const stbi_uc*>(bytes.data()),
      static_cast<int>(bytes.size()), &width, &height, &channels, 3);
  if (pixels == nullptr || width <= 0 || height <= 0) {
    throw ProtocolError(std::string(stage_label) + " image decode failed: " +
                        (stbi_failure_reason() ? stbi_failure_reason()
                                               : "invalid dimensions"));
  }
  ImageInputT img;
  img.width = width;
  img.height = height;
  const size_t nbytes =
      static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
  img.rgb_hwc.assign(pixels, pixels + nbytes);
  stbi_image_free(pixels);
  return img;
}

inline qwen38::VideoFrameSelection to_video_frame_selection(
    const VideoFrameSelectionWork& selection) {
  qwen38::VideoFrameSelection out;
  out.policy = selection.temporal ? qwen38::VideoFramePolicy::kTemporal
                                  : qwen38::VideoFramePolicy::kUniform;
  out.max_frames = selection.max_frames;
  out.motion_threshold = selection.motion_threshold;
  out.scene_threshold = selection.scene_threshold;
  return out;
}

template <typename ImageInputT>
inline std::vector<ImageInputT> convert_video_frames(
    const qwen38::DecodedVideoFrames& decoded, const char* stage_label) {
  std::vector<ImageInputT> out;
  out.reserve(decoded.frames.size());
  for (const qwen38::VideoFrame& frame : decoded.frames) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.rgb.size() != static_cast<size_t>(frame.width) *
                                static_cast<size_t>(frame.height) * 3u) {
      throw ProtocolError(std::string(stage_label) +
                          " video frame has invalid RGB dimensions");
    }
    ImageInputT img;
    img.width = frame.width;
    img.height = frame.height;
    img.rgb_hwc = frame.rgb;
    out.push_back(std::move(img));
  }
  if (out.empty()) {
    throw ProtocolError(std::string(stage_label) +
                        " video decode produced zero frames");
  }
  return out;
}

}  // namespace umminfer::stage
