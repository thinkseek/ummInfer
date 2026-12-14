// SPDX-License-Identifier: Apache-2.0
// Shared fail-closed media input helpers for MiniMax-H3 stages (standalone
// h3-image, standalone h3-video, and co-resident h3-unified).
// Enforces single strongly-typed wiring across all H3 stage entrypoints.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "stage_common.hpp"

namespace umminfer::stage {

// Parse optional edit reference image(s) from inputs.image / inputs.images.
// A string is a data: URL or raw base64; a binary value is raw PNG/JPEG bytes.
// Fail closed on empty or non-string/non-binary payloads.
inline std::vector<std::string> parse_h3_ref_images(const Value& work) {
  const Value& inputs = unwrap_inputs(work);
  std::vector<std::string> refs;
  auto append_one = [&](const Value& v) {
    if (v.is_str()) {
      const std::string s = v.as_str();
      if (s.empty()) throw ProtocolError("h3-image inputs.image is empty");
      refs.push_back(s.rfind("data:", 0) == 0 ? load_image_bytes(s)
                                              : base64_decode(s));
    } else if (v.is_bin()) {
      std::string bytes = v.as_bin();
      if (bytes.empty()) throw ProtocolError("h3-image inputs.image is empty");
      refs.push_back(std::move(bytes));
    } else {
      throw ProtocolError("h3-image inputs.image must be a string or binary");
    }
  };
  if (const Value* image = inputs.find("image");
      image != nullptr && !image->is_nil()) {
    append_one(*image);
  }
  if (const Value* images = inputs.find("images");
      images != nullptr && !images->is_nil()) {
    if (!images->is_array()) {
      throw ProtocolError("h3-image inputs.images must be an array");
    }
    for (const Value& v : images->as_array()) append_one(v);
  }
  return refs;
}

struct H3VideoAnchorProvenance {
  std::string first_frame_bytes;
  bool anchor_explicit = false;
  std::string anchor_sha256;
};

// Extract first-frame I2V anchor provenance from a parsed VideoWork and the
// raw stage request envelope (matching parse_video_work's unwrap_inputs).
// Fail closed when anchor_explicit is set without image bytes.
inline H3VideoAnchorProvenance extract_h3_video_anchor(
    const Value& work, const VideoWork& parsed) {
  H3VideoAnchorProvenance out;
  out.first_frame_bytes = parsed.init_image_bytes;
  const Value& anchor_src = unwrap_inputs(work);
  if (const Value* explicit_anchor = anchor_src.find("anchor_explicit");
      explicit_anchor != nullptr && explicit_anchor->is_bool()) {
    out.anchor_explicit = explicit_anchor->as_bool();
  }
  if (const Value* anchor_sha = anchor_src.find("anchor_sha256");
      anchor_sha != nullptr && anchor_sha->is_str()) {
    out.anchor_sha256 = anchor_sha->as_str();
  }
  if (out.anchor_explicit && out.first_frame_bytes.empty()) {
    throw ProtocolError("explicit I2V anchor requires video.image bytes");
  }
  return out;
}

// Snap a 16-pixel-aligned broadcast video dimension (e.g. 1280x720 from the
// backend-agnostic OpenAI gateway default) down to H3 DiT/VAE's 32-pixel
// spatial alignment without mutating the gateway wire contract.
inline int align_h3_video_dim(int dim) {
  const int aligned = (dim / 32) * 32;
  return aligned >= 128 ? aligned : 128;
}

}  // namespace umminfer::stage
