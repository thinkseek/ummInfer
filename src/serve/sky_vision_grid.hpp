// SPDX-License-Identifier: Apache-2.0
// Pure adaptive vision-grid geometry solver for multimodal screen/camera capture
// (shared by OpenAI /v1/models capability handshake and Sky Computer-Use DSL).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <utility>

namespace umminfer::serve_detail {

struct SkyVisionGridSpec {
  int patch_size = 14;
  int merge_size = 3;
  int cell_px = 42;
  int max_image_tokens = 1024;
  bool row_newline = true;
  std::string coord_mode = "image_pixels";
};

inline SkyVisionGridSpec infer_sky_vision_grid_spec(std::string_view model_hint) {
  std::string low;
  low.reserve(model_hint.size());
  for (char ch : model_hint) {
    low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  SkyVisionGridSpec spec;
  if (low.find("inkling") != std::string::npos ||
      low.find("tinker") != std::string::npos) {
    spec.patch_size = 20;
    spec.merge_size = 2;
    spec.cell_px = 40;
    spec.max_image_tokens = 1024;
    spec.row_newline = false;
  } else if (low.find("deepseek") != std::string::npos ||
             low.find("dsv4") != std::string::npos) {
    spec.patch_size = 14;
    spec.merge_size = 3;
    spec.cell_px = 42;
    spec.max_image_tokens = 1024;
    spec.row_newline = true;
  } else if (low.find("minicpm") != std::string::npos ||
             low.find("qwen") != std::string::npos) {
    spec.patch_size = 14;
    spec.merge_size = 2;
    spec.cell_px = 28;
    spec.max_image_tokens = 1024;
    spec.row_newline = false;
  } else {
    spec.patch_size = 14;
    spec.merge_size = 2;
    spec.cell_px = 28;
    spec.max_image_tokens = 1024;
    spec.row_newline = false;
  }
  spec.coord_mode = "image_pixels";
  return spec;
}

inline nlohmann::json sky_vision_grid_to_json(const SkyVisionGridSpec& spec) {
  return {
      {"patch_size", spec.patch_size},
      {"merge_size", spec.merge_size},
      {"cell_px", spec.cell_px},
      {"max_image_tokens", spec.max_image_tokens},
      {"row_newline", spec.row_newline},
      {"coord_mode", spec.coord_mode},
  };
}

inline int sky_vision_token_count(int width, int height,
                                  const SkyVisionGridSpec& spec) noexcept {
  const int cell = std::max(1, spec.cell_px);
  const int nw = (std::max(1, width) + cell - 1) / cell;
  const int nh = (std::max(1, height) + cell - 1) / cell;
  return spec.row_newline ? (nh * (nw + 1) + 2) : (nh * nw);
}

// Pure universal adaptive capture-size solver:
// - If the user's logical display already fits inside `spec.max_image_tokens`
//   (e.g. 1440x900, 1512x982), returns exact 1:1 even logical dimensions.
// - Otherwise solves the largest `cell_px`-aligned grid fitting strictly within
//   `spec.max_image_tokens` with minimal aspect-ratio distortion (zero gray
//   border padding and zero ViT/aligner edge padding for ANY display & VLM).
inline std::pair<int, int> plan_adaptive_vision_size(
    int logical_w, int logical_h, const SkyVisionGridSpec& spec) noexcept {
  if (logical_w <= 0 || logical_h <= 0) return {1280, 720};
  const int cell = std::max(2, spec.cell_px);
  const int max_tok = std::max(64, spec.max_image_tokens);
  if (sky_vision_token_count(logical_w, logical_h, spec) <= max_tok) {
    return {std::max(2, logical_w & ~1), std::max(2, logical_h & ~1)};
  }
  const double aspect = static_cast<double>(logical_w) / static_cast<double>(logical_h);
  const int nl = spec.row_newline ? 1 : 0;
  const int extra = spec.row_newline ? 2 : 0;
  const int min_util_tok = static_cast<int>(std::floor(max_tok * 0.88));
  int best_nw = 1;
  int best_nh = 1;
  double best_dist = 1e9;
  int best_toks = 0;

  auto consider = [&](int nw, int nh, bool require_util) {
    if (nw < 1 || nh < 1) return;
    const int toks = nh * (nw + nl) + extra;
    if (toks > max_tok) return;
    if (require_util && toks < min_util_tok) return;
    const double grid_aspect = static_cast<double>(nw) / static_cast<double>(nh);
    const double dist = std::fabs(grid_aspect - aspect) / aspect;
    if (dist + 1e-6 < best_dist ||
        (std::fabs(dist - best_dist) <= 1e-6 && toks > best_toks)) {
      best_dist = dist;
      best_toks = toks;
      best_nw = nw;
      best_nh = nh;
    }
  };

  for (int pass = 0; pass < 2 && best_toks == 0; ++pass) {
    const bool req_util = (pass == 0);
    for (int nh = 1; nh <= max_tok; ++nh) {
      const int max_nw = ((max_tok - extra) / nh) - nl;
      if (max_nw < 1) break;
      const int ideal = static_cast<int>(std::llround(aspect * static_cast<double>(nh)));
      for (int d = -2; d <= 2; ++d) {
        const int nw = std::clamp(ideal + d, 1, max_nw);
        consider(nw, nh, req_util);
      }
      consider(max_nw, nh, req_util);
    }
  }
  return {best_nw * cell, best_nh * cell};
}

}  // namespace umminfer::serve_detail
