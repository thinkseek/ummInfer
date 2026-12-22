// SPDX-License-Identifier: Apache-2.0
// Shared RGB image decoding and video-frame conversion helpers for all native
// multimodal stages (requires stb_image.h and stage_common.hpp to be included).
#pragma once

#include <string>
#include <vector>

#include "common/stb_image.h"
#include "qwen38/video_input.hpp"
#include "stage_common.hpp"
#include "umminfer/proto/wire.hpp"

namespace umminfer::stage {

template <typename ImageInputT>
inline ImageInputT decode_rgb_image_from_url(const std::string& url,
                                             const char* stage_label) {
  const std::string bytes = load_image_bytes(url);
  int width = 0, height = 0, channels = 0;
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
