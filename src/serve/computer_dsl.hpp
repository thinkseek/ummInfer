// SPDX-License-Identifier: Apache-2.0
// Strongly-typed Skydive-style Computer-Use Action DSL & streaming tag filter
// for real-time macOS desktop control over /v1/realtime.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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

enum class SkyCommandKind {
  kMove,
  kClick,
  kDoubleClick,
  kRightClick,
  kDrag,
  kScroll,
  kType,
  kHotkey,
  kPress,
  kWait,
  kAnnotate,
  kZoomRegion,
  kWebSearch,
  kFetchUrl,
  kOpenUrl,
  kOpenApp,
  kShell,
  kCancelAction,
  kDone,
};

inline const char* sky_command_channel(SkyCommandKind k) noexcept {
  switch (k) {
    case SkyCommandKind::kWebSearch:
    case SkyCommandKind::kFetchUrl:
    case SkyCommandKind::kShell:
      return "io";
    case SkyCommandKind::kCancelAction:
    case SkyCommandKind::kDone:
    case SkyCommandKind::kZoomRegion:
    case SkyCommandKind::kAnnotate:
      return "control";
    default:
      return "motor";
  }
}

struct SkyCommand {
  SkyCommandKind kind = SkyCommandKind::kDone;
  double x = 0.0;
  double y = 0.0;
  double x2 = 0.0;
  double y2 = 0.0;
  double dx = 0.0;
  double dy = 0.0;
  double radius = 24.0;
  double width = 0.0;
  double height = 0.0;
  int wait_ms = 0;
  int element_id = 0;              // optional 1-based Set-of-Mark AX element ID
  bool has_coords = false;
  std::string speed = "balanced";  // deliberate | balanced | fast
  std::string text;                // type payload, key/hotkey, or done summary
  std::string shape;               // circle | rect | label | clear
  std::string label;               // optional annotation text
  std::string raw;                 // original DSL line
};

inline const char* sky_command_kind_name(SkyCommandKind k) noexcept {
  switch (k) {
    case SkyCommandKind::kMove: return "move";
    case SkyCommandKind::kClick: return "click";
    case SkyCommandKind::kDoubleClick: return "double_click";
    case SkyCommandKind::kRightClick: return "right_click";
    case SkyCommandKind::kDrag: return "drag";
    case SkyCommandKind::kScroll: return "scroll";
    case SkyCommandKind::kType: return "type";
    case SkyCommandKind::kHotkey: return "hotkey";
    case SkyCommandKind::kPress: return "press";
    case SkyCommandKind::kWait: return "wait";
    case SkyCommandKind::kAnnotate: return "annotate";
    case SkyCommandKind::kZoomRegion: return "zoom_region";
    case SkyCommandKind::kWebSearch: return "web_search";
    case SkyCommandKind::kFetchUrl: return "fetch_url";
    case SkyCommandKind::kOpenUrl: return "open_url";
    case SkyCommandKind::kOpenApp: return "open_app";
    case SkyCommandKind::kShell: return "shell";
    case SkyCommandKind::kCancelAction: return "cancel_action";
    case SkyCommandKind::kDone: return "done";
  }
  return "done";
}

inline nlohmann::json sky_command_to_json(const SkyCommand& cmd) {
  nlohmann::json j = {
      {"kind", sky_command_kind_name(cmd.kind)},
      {"raw", cmd.raw},
  };
  switch (cmd.kind) {
    case SkyCommandKind::kMove:
      j["x"] = cmd.x;
      j["y"] = cmd.y;
      j["speed"] = cmd.speed;
      break;
    case SkyCommandKind::kClick:
    case SkyCommandKind::kDoubleClick:
    case SkyCommandKind::kRightClick:
      if (cmd.has_coords) {
        j["x"] = cmd.x;
        j["y"] = cmd.y;
      }
      if (cmd.element_id > 0) {
        j["element_id"] = cmd.element_id;
      }
      j["speed"] = cmd.speed;
      break;
    case SkyCommandKind::kDrag:
      j["x"] = cmd.x;
      j["y"] = cmd.y;
      j["x2"] = cmd.x2;
      j["y2"] = cmd.y2;
      j["speed"] = cmd.speed;
      break;
    case SkyCommandKind::kScroll:
      j["dy"] = cmd.dy;
      j["dx"] = cmd.dx;
      if (cmd.has_coords) {
        j["x"] = cmd.x;
        j["y"] = cmd.y;
      }
      break;
    case SkyCommandKind::kType:
      j["text"] = cmd.text;
      break;
    case SkyCommandKind::kHotkey:
      j["keys"] = cmd.text;
      break;
    case SkyCommandKind::kPress:
      j["key"] = cmd.text;
      break;
    case SkyCommandKind::kWait:
      j["ms"] = cmd.wait_ms;
      break;
    case SkyCommandKind::kAnnotate:
      j["shape"] = cmd.shape;
      j["x"] = cmd.x;
      j["y"] = cmd.y;
      if (cmd.shape == "circle") j["radius"] = cmd.radius;
      if (cmd.shape == "rect") {
        j["width"] = cmd.width;
        j["height"] = cmd.height;
      }
      if (!cmd.label.empty()) j["label"] = cmd.label;
      break;
    case SkyCommandKind::kZoomRegion:
      j["x"] = cmd.x;
      j["y"] = cmd.y;
      j["radius"] = cmd.radius;
      if (!cmd.label.empty()) j["note"] = cmd.label;
      break;
    case SkyCommandKind::kWebSearch:
      j["query"] = cmd.text;
      break;
    case SkyCommandKind::kFetchUrl:
    case SkyCommandKind::kOpenUrl:
      j["url"] = cmd.text;
      break;
    case SkyCommandKind::kOpenApp:
      j["app"] = cmd.text;
      break;
    case SkyCommandKind::kShell:
      j["command"] = cmd.text;
      break;
    case SkyCommandKind::kCancelAction:
      if (!cmd.text.empty()) j["batch_id"] = cmd.text;
      if (!cmd.shape.empty()) j["channel"] = cmd.shape;
      if (!cmd.label.empty()) j["reason"] = cmd.label;
      break;
    case SkyCommandKind::kDone:
      if (!cmd.text.empty()) j["summary"] = cmd.text;
      break;
  }
  return j;
}

inline std::string trim_ascii(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

inline std::string lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

inline bool parse_xy_pair(std::string_view tok, double& x, double& y) {
  std::string s(tok);
  // Normalize full-width Chinese comma and optional surrounding parens/brackets.
  for (size_t p = s.find("\xEF\xBC\x8C"); p != std::string::npos;
       p = s.find("\xEF\xBC\x8C", p)) {
    s.replace(p, 3, ",");
  }
  s = trim_ascii(s);
  if (s.size() >= 2 &&
      ((s.front() == '(' && s.back() == ')') ||
       (s.front() == '[' && s.back() == ']'))) {
    s = trim_ascii(std::string_view(s).substr(1, s.size() - 2));
  }
  const size_t comma = s.find(',');
  if (comma == std::string::npos) return false;
  try {
    size_t p1 = 0, p2 = 0;
    const std::string sx = trim_ascii(std::string_view(s).substr(0, comma));
    const std::string sy = trim_ascii(std::string_view(s).substr(comma + 1));
    if (sx.empty() || sy.empty()) return false;
    const double vx = std::stod(sx, &p1);
    const double vy = std::stod(sy, &p2);
    if (p1 != sx.size() || p2 != sy.size()) return false;
    if (!std::isfinite(vx) || !std::isfinite(vy)) return false;
    x = vx;
    y = vy;
    return true;
  } catch (...) {
    return false;
  }
}

inline bool parse_double_strict(std::string_view tok, double& out) {
  std::string s = trim_ascii(tok);
  while (!s.empty() &&
         (s.front() == '(' || s.front() == '[' || s.front() == ',')) {
    s.erase(s.begin());
  }
  while (!s.empty() &&
         (s.back() == ')' || s.back() == ']' || s.back() == ',')) {
    s.pop_back();
  }
  if (s.empty()) return false;
  try {
    size_t p = 0;
    const double v = std::stod(s, &p);
    if (p != s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

inline bool json_to_double(const nlohmann::json& j, double& out) {
  if (j.is_number()) {
    const double v = j.get<double>();
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
  }
  if (j.is_string()) {
    return parse_double_strict(j.get_ref<const std::string&>(), out);
  }
  return false;
}

inline bool json_to_int_id(const nlohmann::json& j, int& out) {
  if (j.is_number_integer()) {
    const int64_t v = j.get<int64_t>();
    if (v >= 1 && v <= 999) {
      out = static_cast<int>(v);
      return true;
    }
    return false;
  }
  if (j.is_number_float()) {
    const double d = j.get<double>();
    if (std::isfinite(d) && d >= 1.0 && d <= 999.0 && std::fabs(d - std::round(d)) < 1e-6) {
      out = static_cast<int>(std::llround(d));
      return true;
    }
    return false;
  }
  if (j.is_string()) {
    std::string s = trim_ascii(j.get_ref<const std::string&>());
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
      s = trim_ascii(std::string_view(s).substr(1, s.size() - 2));
    }
    if (!s.empty() && s.front() == '#') {
      s = trim_ascii(std::string_view(s).substr(1));
    }
    double d = 0.0;
    if (parse_double_strict(s, d) && d >= 1.0 && d <= 999.0 &&
        std::fabs(d - std::round(d)) < 1e-6) {
      out = static_cast<int>(std::llround(d));
      return true;
    }
  }
  return false;
}

// Parses compact numbered Set-of-Mark AX strings such as
// `[1] Chk "选择" (1232,150); [2] Chk "矩形" (1274,150)` into an exact
// `element_id -> (x, y)` lookup table for zero-error clicking & form filling.
inline std::unordered_map<int, std::pair<double, double>> parse_ax_element_coords(
    std::string_view ax_elements) {
  std::unordered_map<int, std::pair<double, double>> out;
  size_t pos = 0;
  while (pos < ax_elements.size()) {
    const size_t lb = ax_elements.find('[', pos);
    if (lb == std::string_view::npos) break;
    const size_t rb = ax_elements.find(']', lb + 1);
    if (rb == std::string_view::npos) break;
    int id = 0;
    bool valid_id = (rb > lb + 1 && rb - lb - 1 <= 4);
    for (size_t k = lb + 1; valid_id && k < rb; ++k) {
      if (!std::isdigit(static_cast<unsigned char>(ax_elements[k]))) {
        valid_id = false;
      } else {
        id = id * 10 + (ax_elements[k] - '0');
      }
    }
    const size_t semi = ax_elements.find(';', rb + 1);
    const size_t seg_end = (semi == std::string_view::npos) ? ax_elements.size() : semi;
    if (valid_id && id >= 1 && id <= 999) {
      const std::string_view seg = ax_elements.substr(rb + 1, seg_end - (rb + 1));
      const size_t rp = seg.rfind(')');
      const size_t lp = (rp != std::string_view::npos) ? seg.rfind('(', rp) : std::string_view::npos;
      if (lp != std::string_view::npos && rp > lp + 1) {
        double x = 0.0, y = 0.0;
        if (parse_xy_pair(seg.substr(lp + 1, rp - lp - 1), x, y)) {
          out[id] = {x, y};
        }
      }
    }
    pos = (semi == std::string_view::npos) ? ax_elements.size() : semi + 1;
  }
  return out;
}

inline std::string sky_command_to_canonical_dsl(const SkyCommand& cmd) {
  auto fmt_num = [](double v) {
    std::ostringstream o;
    if (std::fabs(v - std::round(v)) < 1e-3) {
      o << static_cast<long long>(std::llround(v));
    } else {
      o << v;
    }
    return o.str();
  };
  switch (cmd.kind) {
    case SkyCommandKind::kMove:
      return "move " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) + " " + cmd.speed;
    case SkyCommandKind::kClick:
      if (cmd.has_coords) {
        return "click " + fmt_num(cmd.x) + "," + fmt_num(cmd.y);
      }
      if (cmd.element_id > 0) {
        return "click #" + std::to_string(cmd.element_id);
      }
      return "click";
    case SkyCommandKind::kDoubleClick:
      if (cmd.has_coords) {
        return "double_click " + fmt_num(cmd.x) + "," + fmt_num(cmd.y);
      }
      if (cmd.element_id > 0) {
        return "double_click #" + std::to_string(cmd.element_id);
      }
      return "double_click";
    case SkyCommandKind::kRightClick:
      if (cmd.has_coords) {
        return "right_click " + fmt_num(cmd.x) + "," + fmt_num(cmd.y);
      }
      if (cmd.element_id > 0) {
        return "right_click #" + std::to_string(cmd.element_id);
      }
      return "right_click";
    case SkyCommandKind::kDrag:
      return "drag " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) + "->" +
             fmt_num(cmd.x2) + "," + fmt_num(cmd.y2);
    case SkyCommandKind::kScroll:
      return "scroll " + fmt_num(cmd.dy) + "," + fmt_num(cmd.dx) +
             (cmd.has_coords ? (" @" + fmt_num(cmd.x) + "," + fmt_num(cmd.y))
                             : "");
    case SkyCommandKind::kType: {
      std::string clean = cmd.text;
      std::replace(clean.begin(), clean.end(), '\n', ' ');
      std::replace(clean.begin(), clean.end(), '\r', ' ');
      return "type " + clean;
    }
    case SkyCommandKind::kHotkey:
      return "hotkey " + cmd.text;
    case SkyCommandKind::kPress:
      return "press " + cmd.text;
    case SkyCommandKind::kWait:
      return "wait " + std::to_string(cmd.wait_ms);
    case SkyCommandKind::kAnnotate:
      if (cmd.shape == "clear") return "annotate clear";
      if (cmd.shape == "circle") {
        return "annotate circle " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) +
               "," + fmt_num(cmd.radius) +
               (cmd.label.empty() ? "" : (" " + cmd.label));
      }
      if (cmd.shape == "rect") {
        return "annotate rect " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) + "," +
               fmt_num(cmd.width) + "," + fmt_num(cmd.height) +
               (cmd.label.empty() ? "" : (" " + cmd.label));
      }
      if (cmd.shape == "label") {
        return "annotate label " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) + " " +
               cmd.label;
      }
      return "annotate clear";
    case SkyCommandKind::kZoomRegion:
      return "zoom_region " + fmt_num(cmd.x) + "," + fmt_num(cmd.y) + "," +
             fmt_num(cmd.radius);
    case SkyCommandKind::kWebSearch:
      return "web_search " + cmd.text;
    case SkyCommandKind::kFetchUrl:
      return "fetch_url " + cmd.text;
    case SkyCommandKind::kOpenUrl:
      return "open_url " + cmd.text;
    case SkyCommandKind::kOpenApp:
      return "open_app " + cmd.text;
    case SkyCommandKind::kShell:
      return "shell " + cmd.text;
    case SkyCommandKind::kCancelAction: {
      std::string target = !cmd.text.empty() ? cmd.text
                           : (!cmd.shape.empty() ? cmd.shape : "motor");
      return cmd.label.empty() ? ("cancel_action " + target)
                               : ("cancel_action " + target + " " + cmd.label);
    }
    case SkyCommandKind::kDone: {
      std::string clean = cmd.text;
      std::replace(clean.begin(), clean.end(), '\n', ' ');
      std::replace(clean.begin(), clean.end(), '\r', ' ');
      return clean.empty() ? "done" : ("done " + clean);
    }
  }
  return cmd.raw;
}

// Resolves any `element_id`-targeted commands against the latest screen's
// Set-of-Mark AX hitbox table so the wire protocol always dispatches exact
// logical (x, y) coordinates. If any `element_id` is invalid, drops the batch
// atomically and appends an explicit error so the Agent Loop self-heals!
inline void resolve_sky_command_element_ids(
    std::vector<SkyCommand>& cmds,
    const std::unordered_map<int, std::pair<double, double>>& ax_coords,
    std::vector<std::string>* out_errors = nullptr) {
  bool any_unresolved = false;
  for (auto& c : cmds) {
    if (c.element_id > 0 && !c.has_coords) {
      auto it = ax_coords.find(c.element_id);
      if (it != ax_coords.end()) {
        c.x = it->second.first;
        c.y = it->second.second;
        c.has_coords = true;
        c.raw = sky_command_to_canonical_dsl(c);
      } else {
        any_unresolved = true;
        if (out_errors) {
          out_errors->push_back(
              "unknown element_id=" + std::to_string(c.element_id) +
              " (not in current AX=[...]; choose a listed [id] or exact grid x,y)");
        }
      }
    }
  }
  if (any_unresolved) {
    cmds.clear();
  }
}

enum class SkyGroundingKind {
  kPoint,
  kBox,
  kPolygon,
};

struct SkyGroundingHit {
  SkyGroundingKind kind = SkyGroundingKind::kPoint;
  std::string label;  // optional label from preceding <｜ref｜>...<｜/ref｜>
  double x = 0.0;     // point x or box/polygon center x
  double y = 0.0;     // point y or box/polygon center y
  double x1 = 0.0;    // box left (or point x)
  double y1 = 0.0;    // box top (or point y)
  double x2 = 0.0;    // box right (or point x)
  double y2 = 0.0;    // box bottom (or point y)
  std::vector<std::pair<double, double>> polygon;
  std::string raw;
};

inline const char* sky_grounding_kind_name(SkyGroundingKind k) noexcept {
  switch (k) {
    case SkyGroundingKind::kPoint: return "point";
    case SkyGroundingKind::kBox: return "box";
    case SkyGroundingKind::kPolygon: return "polygon";
  }
  return "point";
}

inline nlohmann::json sky_grounding_to_json(const SkyGroundingHit& h) {
  nlohmann::json j = {
      {"kind", sky_grounding_kind_name(h.kind)},
      {"x", h.x},
      {"y", h.y},
  };
  if (!h.label.empty()) j["label"] = h.label;
  if (h.kind == SkyGroundingKind::kBox) {
    j["x1"] = h.x1;
    j["y1"] = h.y1;
    j["x2"] = h.x2;
    j["y2"] = h.y2;
  } else if (h.kind == SkyGroundingKind::kPolygon) {
    nlohmann::json pts = nlohmann::json::array();
    for (const auto& [px, py] : h.polygon) {
      pts.push_back(nlohmann::json::array({px, py}));
    }
    j["polygon"] = std::move(pts);
  }
  return j;
}

// Convert a DeepSeek-V4.1 grounding coordinate (either normalized [0, 1000]
// or direct logical pixels) to logical screen coordinates.
inline void sky_grounding_to_logical(const SkyGroundingHit& hit, int screen_w,
                                     int screen_h, double& out_x, double& out_y,
                                     bool normalized_1000 = true) {
  if (normalized_1000 && screen_w > 0 && screen_h > 0 &&
      hit.x >= 0.0 && hit.x <= 1000.0 && hit.y >= 0.0 && hit.y <= 1000.0) {
    out_x = (hit.x / 1000.0) * static_cast<double>(screen_w);
    out_y = (hit.y / 1000.0) * static_cast<double>(screen_h);
  } else {
    out_x = hit.x;
    out_y = hit.y;
  }
}

// Parse numbers from a DeepSeek-V4.1 grounding payload such as:
//   "[[640, 360]]", "[640, 360]", "(640, 360)", "640, 360",
//   "[[100, 200, 300, 400]]", or multiple boxes/points.
inline std::vector<double> extract_grounding_numbers(std::string_view text) {
  std::vector<double> nums;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    const bool starts_num =
        std::isdigit(c) ||
        ((c == '-' || c == '+') && i + 1 < n &&
         (std::isdigit(static_cast<unsigned char>(text[i + 1])) ||
          text[i + 1] == '.'));
    if (!starts_num) {
      ++i;
      continue;
    }
    size_t j = i + 1;
    bool seen_dot = (c == '.');
    while (j < n) {
      const unsigned char cj = static_cast<unsigned char>(text[j]);
      if (std::isdigit(cj)) {
        ++j;
      } else if (cj == '.' && !seen_dot) {
        seen_dot = true;
        ++j;
      } else {
        break;
      }
    }
    try {
      size_t used = 0;
      const std::string tok(text.substr(i, j - i));
      const double v = std::stod(tok, &used);
      if (used == tok.size() && std::isfinite(v)) nums.push_back(v);
    } catch (...) {
    }
    i = j;
  }
  return nums;
}

inline bool parse_dsv41_grounding_tag(SkyGroundingKind kind,
                                      std::string_view payload,
                                      std::string_view ref_label,
                                      std::vector<SkyGroundingHit>& out_hits) {
  const std::string trimmed = trim_ascii(payload);
  if (trimmed.empty()) return false;
  const std::vector<double> nums = extract_grounding_numbers(trimmed);
  if (kind == SkyGroundingKind::kPoint) {
    if (nums.size() < 2 || (nums.size() % 2) != 0) return false;
    for (size_t i = 0; i + 1 < nums.size(); i += 2) {
      SkyGroundingHit h;
      h.kind = SkyGroundingKind::kPoint;
      h.label = std::string(ref_label);
      h.x = h.x1 = h.x2 = nums[i];
      h.y = h.y1 = h.y2 = nums[i + 1];
      h.raw = trimmed;
      out_hits.push_back(std::move(h));
    }
    return true;
  }
  if (kind == SkyGroundingKind::kBox) {
    if (nums.size() < 4 || (nums.size() % 4) != 0) return false;
    for (size_t i = 0; i + 3 < nums.size(); i += 4) {
      SkyGroundingHit h;
      h.kind = SkyGroundingKind::kBox;
      h.label = std::string(ref_label);
      h.x1 = nums[i];
      h.y1 = nums[i + 1];
      h.x2 = nums[i + 2];
      h.y2 = nums[i + 3];
      h.x = 0.5 * (h.x1 + h.x2);
      h.y = 0.5 * (h.y1 + h.y2);
      h.raw = trimmed;
      out_hits.push_back(std::move(h));
    }
    return true;
  }
  // kPolygon: sequence of (x, y) vertices.
  if (nums.size() < 4 || (nums.size() % 2) != 0) return false;
  SkyGroundingHit h;
  h.kind = SkyGroundingKind::kPolygon;
  h.label = std::string(ref_label);
  h.raw = trimmed;
  double min_x = nums[0], max_x = nums[0], min_y = nums[1], max_y = nums[1];
  double sum_x = 0.0, sum_y = 0.0;
  const size_t npts = nums.size() / 2;
  h.polygon.reserve(npts);
  for (size_t i = 0; i + 1 < nums.size(); i += 2) {
    const double px = nums[i];
    const double py = nums[i + 1];
    h.polygon.emplace_back(px, py);
    min_x = std::min(min_x, px);
    max_x = std::max(max_x, px);
    min_y = std::min(min_y, py);
    max_y = std::max(max_y, py);
    sum_x += px;
    sum_y += py;
  }
  h.x1 = min_x;
  h.y1 = min_y;
  h.x2 = max_x;
  h.y2 = max_y;
  h.x = sum_x / static_cast<double>(npts);
  h.y = sum_y / static_cast<double>(npts);
  out_hits.push_back(std::move(h));
  return true;
}

// Salvages every complete top-level element from a valid or mid-stream truncated
// JSON array (e.g. `draw_strokes` / `draw_fourier` payloads) so partial truncation
// or minor trailing syntax jitter never discards already-complete strokes/curves.
inline bool salvage_json_array(std::string_view raw, nlohmann::json& out_arr) {
  const std::string trimmed = trim_ascii(raw);
  if (trimmed.empty()) return false;
  nlohmann::json direct = nlohmann::json::parse(trimmed, nullptr, false);
  if (!direct.is_discarded() && direct.is_array()) {
    out_arr = std::move(direct);
    return true;
  }
  const size_t lb = trimmed.find('[');
  if (lb == std::string::npos) return false;
  nlohmann::json salvaged = nlohmann::json::array();
  bool in_str = false;
  bool esc = false;
  int depth = 0;
  size_t elem_start = std::string::npos;
  for (size_t i = lb + 1; i < trimmed.size(); ++i) {
    const char ch = trimmed[i];
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (ch == '\\') {
        esc = true;
      } else if (ch == '"') {
        in_str = false;
      }
      continue;
    }
    if (ch == '"') {
      if (depth == 0 && elem_start == std::string::npos) elem_start = i;
      in_str = true;
      continue;
    }
    if (ch == '{' || ch == '[') {
      if (depth == 0 && elem_start == std::string::npos) elem_start = i;
      ++depth;
      continue;
    }
    if (ch == '}' || ch == ']') {
      if (depth == 0) {
        // Closing outer `]`: flush any trailing primitive element.
        if (elem_start != std::string::npos) {
          const std::string slice = trim_ascii(
              std::string_view(trimmed).substr(elem_start, i - elem_start));
          if (!slice.empty()) {
            nlohmann::json el = nlohmann::json::parse(slice, nullptr, false);
            if (!el.is_discarded()) salvaged.push_back(std::move(el));
          }
          elem_start = std::string::npos;
        }
        break;
      }
      --depth;
      if (depth == 0 && elem_start != std::string::npos) {
        const std::string slice = trim_ascii(
            std::string_view(trimmed).substr(elem_start, i - elem_start + 1));
        nlohmann::json el = nlohmann::json::parse(slice, nullptr, false);
        if (!el.is_discarded()) salvaged.push_back(std::move(el));
        elem_start = std::string::npos;
      }
      continue;
    }
    if (depth == 0) {
      if (ch == ',') {
        if (elem_start != std::string::npos) {
          const std::string slice = trim_ascii(
              std::string_view(trimmed).substr(elem_start, i - elem_start));
          if (!slice.empty()) {
            nlohmann::json el = nlohmann::json::parse(slice, nullptr, false);
            if (!el.is_discarded()) salvaged.push_back(std::move(el));
          }
          elem_start = std::string::npos;
        }
      } else if (!std::isspace(static_cast<unsigned char>(ch)) &&
                 elem_start == std::string::npos) {
        elem_start = i;
      }
    }
  }
  if (salvaged.empty()) return false;
  out_arr = std::move(salvaged);
  return true;
}

// Shared strongly-typed tool dispatch used by BOTH JSON (`<tool_call>`,
// Inkling-2-Mini) and DeepSeek-V4.1-Flash-1214 parallel DSML (`<｜DSML｜ calls>`).
inline bool parse_sky_tool_call_args(std::string_view name_in,
                                     const nlohmann::json& args_in,
                                     std::vector<SkyCommand>& out_cmds,
                                     std::string& out_err) {
  out_err.clear();
  std::string name = lower_ascii(trim_ascii(name_in));
  // Strip optional namespace qualifier (e.g. `desktop::click` -> `click`).
  if (const size_t ns = name.rfind("::"); ns != std::string::npos) {
    name = trim_ascii(std::string_view(name).substr(ns + 2));
  }
  if (name.empty()) {
    out_err = "missing tool name in tool call";
    return false;
  }
  const nlohmann::json args =
      args_in.is_object() ? args_in : nlohmann::json::object();

  auto push_cmd = [&](SkyCommand c) {
    c.raw = sky_command_to_canonical_dsl(c);
    out_cmds.push_back(std::move(c));
  };
  auto get_bool = [](const nlohmann::json& obj, const char* k) -> bool {
    if (!obj.is_object() || !obj.contains(k)) return false;
    const auto& v = obj[k];
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number_integer()) return v.get<int64_t>() != 0;
    if (v.is_string()) {
      const std::string s = lower_ascii(trim_ascii(v.get_ref<const std::string&>()));
      return s == "true" || s == "1" || s == "yes";
    }
    return false;
  };
  auto get_array = [](const nlohmann::json& obj, const char* k,
                      nlohmann::json& out_arr) -> bool {
    if (!obj.is_object() || !obj.contains(k)) return false;
    const auto& v = obj[k];
    if (v.is_array()) {
      out_arr = v;
      return true;
    }
    if (v.is_string()) {
      return salvage_json_array(v.get_ref<const std::string&>(), out_arr);
    }
    return false;
  };
  auto get_str = [&](std::initializer_list<const char*> keys) -> std::string {
    for (const char* k : keys) {
      if (args.contains(k) && args[k].is_string()) {
        std::string s = trim_ascii(args[k].get_ref<const std::string&>());
        if (!s.empty()) return s;
      }
    }
    return {};
  };
  auto get_xy = [&](const char* kx, const char* ky, double& vx,
                    double& vy) -> bool {
    if (args.contains(kx) && args.contains(ky) &&
        json_to_double(args[kx], vx) && json_to_double(args[ky], vy)) {
      return true;
    }
    if (args.contains("point")) {
      const auto& pt = args["point"];
      if (pt.is_array() && pt.size() >= 2 && json_to_double(pt[0], vx) &&
          json_to_double(pt[1], vy)) {
        return true;
      }
      if (pt.is_string()) {
        std::vector<SkyGroundingHit> hits;
        if (parse_dsv41_grounding_tag(SkyGroundingKind::kPoint,
                                      pt.get_ref<const std::string&>(), "",
                                      hits) &&
            !hits.empty()) {
          vx = hits[0].x;
          vy = hits[0].y;
          return true;
        }
      }
    }
    if (args.contains("box")) {
      const auto& bx = args["box"];
      double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
      if (bx.is_array() && bx.size() >= 4 && json_to_double(bx[0], x1) &&
          json_to_double(bx[1], y1) && json_to_double(bx[2], x2) &&
          json_to_double(bx[3], y2)) {
        vx = 0.5 * (x1 + x2);
        vy = 0.5 * (y1 + y2);
        return true;
      }
      if (bx.is_string()) {
        std::vector<SkyGroundingHit> hits;
        if (parse_dsv41_grounding_tag(SkyGroundingKind::kBox,
                                      bx.get_ref<const std::string&>(), "",
                                      hits) &&
            !hits.empty()) {
          vx = hits[0].x;
          vy = hits[0].y;
          return true;
        }
      }
    }
    return false;
  };

  if (name == "open_app" || name == "launch_app" || name == "open_application") {
    const std::string app = get_str({"app", "name", "app_name", "application"});
    if (app.empty()) {
      out_err = "open_app requires string argument `app`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kOpenApp;
    c.text = app;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "open_url" || name == "navigate" || name == "goto_url") {
    const std::string url = get_str({"url", "href", "link"});
    if (url.empty()) {
      out_err = "open_url requires string argument `url`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kOpenUrl;
    c.text = url;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "click" || name == "double_click" || name == "right_click" ||
      name == "mouse_click" || name == "click_element") {
    SkyCommand c;
    const std::string btn = lower_ascii(get_str({"button", "click_type"}));
    if (name == "double_click" || btn == "double") {
      c.kind = SkyCommandKind::kDoubleClick;
    } else if (name == "right_click" || btn == "right") {
      c.kind = SkyCommandKind::kRightClick;
    } else {
      c.kind = SkyCommandKind::kClick;
    }
    int elem_id = 0;
    if ((args.contains("element_id") && json_to_int_id(args["element_id"], elem_id)) ||
        (args.contains("id") && json_to_int_id(args["id"], elem_id))) {
      c.element_id = elem_id;
    }
    if (get_xy("x", "y", c.x, c.y)) {
      c.has_coords = true;
    }
    const std::string spd = lower_ascii(get_str({"speed"}));
    if (spd == "deliberate" || spd == "balanced" || spd == "fast") c.speed = spd;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "move" || name == "move_cursor" || name == "mouse_move") {
    SkyCommand c;
    c.kind = SkyCommandKind::kMove;
    if (!get_xy("x", "y", c.x, c.y)) {
      out_err = "move requires numeric `x` and `y`";
      return false;
    }
    c.has_coords = true;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "drag" || name == "mouse_drag") {
    SkyCommand c;
    c.kind = SkyCommandKind::kDrag;
    const bool ok1 = get_xy("x1", "y1", c.x, c.y) ||
                     get_xy("start_x", "start_y", c.x, c.y) ||
                     get_xy("x", "y", c.x, c.y);
    const bool ok2 = get_xy("x2", "y2", c.x2, c.y2) ||
                     get_xy("end_x", "end_y", c.x2, c.y2);
    if (!ok1 || !ok2) {
      out_err = "drag requires numeric `x1`, `y1`, `x2`, `y2`";
      return false;
    }
    c.has_coords = true;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "draw_strokes" || name == "draw_path") {
    nlohmann::json strokes_arr;
    if (!get_array(args, "strokes", strokes_arr) &&
        !get_array(args, "points", strokes_arr) &&
        !get_array(args, "paths", strokes_arr) &&
        !get_array(args, "lines", strokes_arr) &&
        !get_array(args, "curves", strokes_arr) &&
        !get_array(args, "contours", strokes_arr)) {
      out_err = "draw_strokes requires array `strokes` of point lists [[x,y],...]";
      return false;
    }
    auto parse_pt = [](const nlohmann::json& p, double& px, double& py) -> bool {
      if (p.is_array() && p.size() >= 2 && json_to_double(p[0], px) &&
          json_to_double(p[1], py)) {
        return true;
      }
      if (p.is_object() && p.contains("x") && p.contains("y") &&
          json_to_double(p["x"], px) && json_to_double(p["y"], py)) {
        return true;
      }
      return false;
    };
    // Auto-wrap a 2D single-stroke polyline `[[x1,y1],[x2,y2],...]` or
    // `[{"x":x1,"y":y1},...]` into 3D.
    if (!strokes_arr.empty()) {
      double tx = 0.0, ty = 0.0;
      if (parse_pt(strokes_arr[0], tx, ty)) {
        nlohmann::json wrapped = nlohmann::json::array();
        wrapped.push_back(std::move(strokes_arr));
        strokes_arr = std::move(wrapped);
      }
    }
    const std::string reselect_key = lower_ascii(get_str({"reselect_key", "tool_key"}));
    const bool clear_first = get_bool(args, "clear_first");
    bool has_focus_pt = false;
    double focus_x = 0.0, focus_y = 0.0;
    nlohmann::json focus_arr;
    if (get_array(args, "focus_point", focus_arr) && focus_arr.size() >= 2 &&
        json_to_double(focus_arr[0], focus_x) &&
        json_to_double(focus_arr[1], focus_y)) {
      has_focus_pt = true;
    }
    constexpr int kMaxStrokeSegments = 96;
    const bool allow_coalesce =
        (reselect_key.empty() || reselect_key == "7");
    auto pack_seg_pt = [](double x, double y) -> uint32_t {
      const uint32_t qx = static_cast<uint32_t>(
          std::clamp<long long>(std::llround(x / 4.0) + 16384, 0, 65535));
      const uint32_t qy = static_cast<uint32_t>(
          std::clamp<long long>(std::llround(y / 4.0) + 16384, 0, 65535));
      return (qx << 16) | qy;
    };
    auto seg_key = [&](double x1, double y1, double x2, double y2) -> uint64_t {
      const uint32_t a = pack_seg_pt(x1, y1);
      const uint32_t b = pack_seg_pt(x2, y2);
      return (a <= b) ? ((static_cast<uint64_t>(a) << 32) | b)
                      : ((static_cast<uint64_t>(b) << 32) | a);
    };
    std::unordered_set<uint64_t> seen_segs;
    std::vector<std::vector<SkyCommand>> parsed_strokes;
    double sum_x = 0.0, sum_y = 0.0;
    int pt_cnt = 0;
    int emitted = 0;
    int total_input_segs = 0;
    auto push_stroke_group = [&](std::vector<SkyCommand>&& grp) {
      if (grp.empty()) return;
      if (allow_coalesce && !parsed_strokes.empty() &&
          !parsed_strokes.back().empty()) {
        const auto& prev = parsed_strokes.back().back();
        const auto& first = grp.front();
        if (std::hypot(prev.x2 - first.x, prev.y2 - first.y) <= 4.0) {
          for (auto& sc : grp) parsed_strokes.back().push_back(std::move(sc));
          return;
        }
      }
      parsed_strokes.push_back(std::move(grp));
    };
    for (const auto& stroke_item : strokes_arr) {
      if (total_input_segs >= 256) break;
      // Allow segment object `{"x1":..,"y1":..,"x2":..,"y2":..}`.
      if (stroke_item.is_object() && stroke_item.contains("x1") &&
          stroke_item.contains("y1") && stroke_item.contains("x2") &&
          stroke_item.contains("y2")) {
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (json_to_double(stroke_item["x1"], x1) &&
            json_to_double(stroke_item["y1"], y1) &&
            json_to_double(stroke_item["x2"], x2) &&
            json_to_double(stroke_item["y2"], y2)) {
          if (std::hypot(x2 - x1, y2 - y1) < 2.0) continue;
          ++total_input_segs;
          if (!seen_segs.insert(seg_key(x1, y1, x2, y2)).second) {
            continue;
          }
          if (emitted < kMaxStrokeSegments) {
            SkyCommand c;
            c.kind = SkyCommandKind::kDrag;
            c.x = x1; c.y = y1; c.x2 = x2; c.y2 = y2;
            c.has_coords = true;
            sum_x += x1 + x2;
            sum_y += y1 + y2;
            pt_cnt += 2;
            push_stroke_group({std::move(c)});
            ++emitted;
          }
        }
        continue;
      }
      // Allow stroke wrapper object `{"points":[...]}` / `{"path":[...]}` / `{"coords":[...]}`.
      nlohmann::json pts_arr;
      if (stroke_item.is_array()) {
        pts_arr = stroke_item;
      } else if (stroke_item.is_object()) {
        if (!get_array(stroke_item, "points", pts_arr) &&
            !get_array(stroke_item, "path", pts_arr) &&
            !get_array(stroke_item, "coords", pts_arr) &&
            !get_array(stroke_item, "stroke", pts_arr)) {
          continue;
        }
      } else {
        continue;
      }
      if (!pts_arr.is_array() || pts_arr.size() < 2) continue;
      std::vector<SkyCommand> stroke_cmds;
      for (size_t i = 0; i + 1 < pts_arr.size() && total_input_segs < 256; ++i) {
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (parse_pt(pts_arr[i], x1, y1) && parse_pt(pts_arr[i + 1], x2, y2)) {
          if (std::hypot(x2 - x1, y2 - y1) < 2.0) continue;
          ++total_input_segs;
          if (!seen_segs.insert(seg_key(x1, y1, x2, y2)).second) {
            if (!stroke_cmds.empty()) {
              push_stroke_group(std::move(stroke_cmds));
              stroke_cmds.clear();
            }
            continue;
          }
          if (emitted < kMaxStrokeSegments) {
            SkyCommand c;
            c.kind = SkyCommandKind::kDrag;
            c.x = x1;
            c.y = y1;
            c.x2 = x2;
            c.y2 = y2;
            c.has_coords = true;
            sum_x += x1 + x2;
            sum_y += y1 + y2;
            pt_cnt += 2;
            stroke_cmds.push_back(std::move(c));
            ++emitted;
          }
        }
      }
      if (!stroke_cmds.empty()) {
        push_stroke_group(std::move(stroke_cmds));
      }
    }
    if (parsed_strokes.empty() || emitted == 0) {
      out_err = "draw_strokes contained no valid [x,y] point segments";
      return false;
    }
    if (has_focus_pt || clear_first) {
      SkyCommand ck;
      ck.kind = SkyCommandKind::kClick;
      ck.x = has_focus_pt ? focus_x : (sum_x / std::max(1, pt_cnt));
      ck.y = has_focus_pt ? focus_y : (sum_y / std::max(1, pt_cnt));
      ck.has_coords = true;
      push_cmd(std::move(ck));
    }
    if (clear_first) {
      SkyCommand sel;
      sel.kind = SkyCommandKind::kHotkey;
      sel.text = "cmd+a";
      push_cmd(std::move(sel));
      SkyCommand del;
      del.kind = SkyCommandKind::kPress;
      del.text = "delete";
      push_cmd(std::move(del));
    }
    for (auto& stroke_cmds : parsed_strokes) {
      if (!reselect_key.empty()) {
        SkyCommand pk;
        pk.kind = SkyCommandKind::kPress;
        pk.text = reselect_key;
        push_cmd(std::move(pk));
      }
      for (auto& sc : stroke_cmds) {
        push_cmd(std::move(sc));
      }
    }
    return true;
  }
  if (name == "draw_fourier" || name == "fourier_draw" ||
      name == "draw_parametric" || name == "draw_fibonacci" ||
      name == "draw_curves") {
    nlohmann::json curves_arr;
    if (!get_array(args, "curves", curves_arr) &&
        !get_array(args, "shapes", curves_arr) &&
        !get_array(args, "contours", curves_arr) &&
        !get_array(args, "paths", curves_arr) &&
        !get_array(args, "strokes", curves_arr) &&
        !get_array(args, "parts", curves_arr) &&
        !get_array(args, "elements", curves_arr)) {
      // Also allow a single top-level curve object (`{cx, cy, ...}` or `{points:...}`).
      if (args.contains("cx") || args.contains("x0") || args.contains("center") ||
          args.contains("points") || args.contains("epicycles") ||
          args.contains("x_cos") || args.contains("y_sin") ||
          args.contains("rx") || args.contains("radius") ||
          args.contains("start_radius") || args.contains("mode")) {
        curves_arr = nlohmann::json::array({args});
      } else {
        out_err = "draw_fourier requires array `curves` of {points/mode/cx,cy,x_cos/y_sin/epicycles/fibonacci_spiral}";
        return false;
      }
    }
    const std::string reselect_key = lower_ascii(get_str({"reselect_key", "tool_key"}));
    const bool clear_first = get_bool(args, "clear_first");
    bool has_focus_pt = false;
    double focus_x = 0.0, focus_y = 0.0;
    nlohmann::json focus_arr;
    if (get_array(args, "focus_point", focus_arr) && focus_arr.size() >= 2 &&
        json_to_double(focus_arr[0], focus_x) &&
        json_to_double(focus_arr[1], focus_y)) {
      has_focus_pt = true;
    }
    auto read_coeff_vec = [&](const nlohmann::json& obj,
                              std::initializer_list<const char*> keys) {
      std::vector<double> v;
      nlohmann::json arr;
      bool found = false;
      for (const char* k : keys) {
        if (get_array(obj, k, arr)) {
          found = true;
          break;
        }
      }
      if (!found) return v;
      for (const auto& el : arr) {
        double d = 0.0;
        if (json_to_double(el, d)) v.push_back(d);
        if (v.size() >= 16) break;
      }
      return v;
    };
    auto read_curve_center = [&](const nlohmann::json& curve, double& cx,
                                 double& cy) -> bool {
      if (curve.contains("cx") && curve.contains("cy") &&
          json_to_double(curve["cx"], cx) && json_to_double(curve["cy"], cy)) {
        return true;
      }
      if (curve.contains("x0") && curve.contains("y0") &&
          json_to_double(curve["x0"], cx) && json_to_double(curve["y0"], cy)) {
        return true;
      }
      nlohmann::json ctr;
      if (get_array(curve, "center", ctr) && ctr.size() >= 2 &&
          json_to_double(ctr[0], cx) && json_to_double(ctr[1], cy)) {
        return true;
      }
      return false;
    };
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kTwoPi = 2.0 * kPi;
    constexpr double kPhi = 1.6180339887498948482;
    constexpr int kMaxFourierSegments = 512;
    std::vector<std::vector<SkyCommand>> parsed_curves;
    double sum_x = 0.0, sum_y = 0.0;
    int pt_cnt = 0;
    int emitted = 0;
    bool saw_zero_only_curve = false;

    // Emit one or more scaled/offset multi-stroke passes from a sampled curve.
    // Supports Fibonacci golden-scale layering (`scales:[1.0, 0.618, 0.382]`),
    // multi-stroke parallel offsets (`offsets:[[0,0],[3,2]]`), or sketch `passes:2..3`.
    auto emit_layered_polyline =
        [&](const std::vector<std::pair<double, double>>& base_pts, bool closed,
            const nlohmann::json& curve, bool has_pivot, double piv_x,
            double piv_y) {
          if (base_pts.size() < 2) return;
          if (!has_pivot) {
            double sx = 0.0, sy = 0.0;
            for (const auto& pt : base_pts) {
              sx += pt.first;
              sy += pt.second;
            }
            piv_x = sx / static_cast<double>(base_pts.size());
            piv_y = sy / static_cast<double>(base_pts.size());
          }
          std::vector<double> scales;
          nlohmann::json sc_arr;
          if (get_array(curve, "scales", sc_arr)) {
            for (const auto& el : sc_arr) {
              double s = 1.0;
              if (json_to_double(el, s) && s >= 0.05 && s <= 4.0) {
                scales.push_back(s);
              }
              if (scales.size() >= 5) break;
            }
          }
          if (scales.empty()) scales.push_back(1.0);

          std::vector<std::pair<double, double>> offsets;
          nlohmann::json off_arr;
          if (get_array(curve, "offsets", off_arr)) {
            for (const auto& el : off_arr) {
              double ox = 0.0, oy = 0.0;
              if (el.is_array() && el.size() >= 2 &&
                  json_to_double(el[0], ox) && json_to_double(el[1], oy)) {
                offsets.emplace_back(std::clamp(ox, -200.0, 200.0),
                                     std::clamp(oy, -200.0, 200.0));
              }
              if (offsets.size() >= 4) break;
            }
          } else if (curve.contains("passes")) {
            double p_d = 1.0;
            if (json_to_double(curve["passes"], p_d)) {
              const int passes = std::clamp(static_cast<int>(std::llround(p_d)), 1, 3);
              offsets.emplace_back(0.0, 0.0);
              if (passes >= 2) offsets.emplace_back(2.0, 1.5);
              if (passes >= 3) offsets.emplace_back(-1.5, 2.0);
            }
          }
          if (offsets.empty()) offsets.emplace_back(0.0, 0.0);

          for (double sc : scales) {
            for (const auto& off : offsets) {
              if (emitted >= kMaxFourierSegments) return;
              std::vector<std::pair<double, double>> pts;
              pts.reserve(base_pts.size() + 2);
              for (const auto& pt : base_pts) {
                const double nx = std::round(piv_x + (pt.first - piv_x) * sc + off.first);
                const double ny = std::round(piv_y + (pt.second - piv_y) * sc + off.second);
                if (pts.empty() || nx != pts.back().first || ny != pts.back().second) {
                  pts.emplace_back(nx, ny);
                }
              }
              if (closed && pts.size() >= 3) {
                if (pts.back().first != pts.front().first ||
                    pts.back().second != pts.front().second) {
                  pts.push_back(pts.front());
                }
                // Subtle closure overlap prevents Excalidraw freedraw start-gap.
                const double ov_x = std::round(pts[0].first + (pts[1].first - pts[0].first) * 0.35);
                const double ov_y = std::round(pts[0].second + (pts[1].second - pts[0].second) * 0.35);
                if (ov_x != pts.back().first || ov_y != pts.back().second) {
                  pts.emplace_back(ov_x, ov_y);
                }
              }
              if (pts.size() < 2) continue;
              std::vector<SkyCommand> curve_cmds;
              curve_cmds.reserve(pts.size() - 1);
              for (size_t k = 1; k < pts.size() && emitted < kMaxFourierSegments; ++k) {
                SkyCommand c;
                c.kind = SkyCommandKind::kDrag;
                c.x = pts[k - 1].first;
                c.y = pts[k - 1].second;
                c.x2 = pts[k].first;
                c.y2 = pts[k].second;
                c.has_coords = true;
                sum_x += c.x + c.x2;
                sum_y += c.y + c.y2;
                pt_cnt += 2;
                curve_cmds.push_back(std::move(c));
                ++emitted;
              }
              if (!curve_cmds.empty()) parsed_curves.push_back(std::move(curve_cmds));
            }
          }
        };

    for (const auto& curve : curves_arr) {
      if (!curve.is_object() || emitted >= kMaxFourierSegments) continue;
      double samples_d = 28.0;
      if (curve.contains("samples")) (void)json_to_double(curve["samples"], samples_d);
      const int samples = std::clamp(static_cast<int>(std::llround(samples_d)), 8, 96);
      std::string mode;
      if (curve.contains("mode") && curve["mode"].is_string()) {
        mode = lower_ascii(curve["mode"].get_ref<const std::string&>());
      } else if (curve.contains("fit") && curve["fit"].is_string()) {
        mode = lower_ascii(curve["fit"].get_ref<const std::string&>());
      } else if (curve.contains("type") && curve["type"].is_string()) {
        mode = lower_ascii(curve["type"].get_ref<const std::string&>());
      }

      // Mode 0A: Native Fibonacci / Golden-Ratio Logarithmic Spiral:
      // r(theta) = a * phi^(2 * theta / pi), phi = (1 + sqrt(5)) / 2.
      if (mode == "fibonacci_spiral" || mode == "golden_spiral" ||
          mode == "fibonacci" || get_bool(curve, "fibonacci_spiral")) {
        double cx = 0.0, cy = 0.0;
        if (read_curve_center(curve, cx, cy)) {
          double a = 10.0;
          if (curve.contains("start_radius")) (void)json_to_double(curve["start_radius"], a);
          else if (curve.contains("a")) (void)json_to_double(curve["a"], a);
          else if (curve.contains("r0")) (void)json_to_double(curve["r0"], a);
          a = std::clamp(a, 1.0, 400.0);
          double turns = 1.25;
          if (curve.contains("turns")) (void)json_to_double(curve["turns"], turns);
          if (curve.contains("end_radius")) {
            double er = 0.0;
            if (json_to_double(curve["end_radius"], er) && er > a * 1.05) {
              turns = std::log(er / a) / (4.0 * std::log(kPhi));
            }
          }
          turns = std::clamp(turns, 0.15, 3.5);
          double start_deg = 0.0;
          if (curve.contains("start_angle_deg")) (void)json_to_double(curve["start_angle_deg"], start_deg);
          else if (curve.contains("angle_deg")) (void)json_to_double(curve["angle_deg"], start_deg);
          double dir = 1.0;
          if (curve.contains("direction")) (void)json_to_double(curve["direction"], dir);
          dir = (dir < 0.0) ? -1.0 : 1.0;
          double aspect = 1.0;
          if (curve.contains("aspect")) (void)json_to_double(curve["aspect"], aspect);
          aspect = std::clamp(aspect, 0.25, 3.0);
          const int sp_samples = std::clamp(samples < 24 ? 36 : samples, 16, 96);
          const double th0 = start_deg * kPi / 180.0;
          const double max_th = turns * kTwoPi;
          const double growth_k = (2.0 * std::log(kPhi)) / kPi;
          std::vector<std::pair<double, double>> sp_pts;
          sp_pts.reserve(static_cast<size_t>(sp_samples + 1));
          for (int s = 0; s <= sp_samples; ++s) {
            const double th = max_th * (static_cast<double>(s) / static_cast<double>(sp_samples));
            const double r = a * std::exp(growth_k * th);
            const double ang = th0 + dir * th;
            sp_pts.emplace_back(cx + r * std::cos(ang), cy + r * std::sin(ang) * aspect);
          }
          emit_layered_polyline(sp_pts, /*closed=*/false, curve, /*has_pivot=*/true, cx, cy);
          continue;
        }
      }

      // Mode 1: Direct contour `points: [[x,y],...]` (or `[{x,y},...]`) ->
      // (a) Centripetal Catmull-Rom smooth spline (zero Gibbs overshoot, exact
      //     interpolation through every waypoint — default for `mode=spline` /
      //     `fibonacci_spline` / open curves without explicit `dft`), OR
      // (b) Exact C++20 Complex Discrete Fourier Transform (DFT) reconstruction.
      nlohmann::json pts_arr;
      if ((get_array(curve, "points", pts_arr) ||
           get_array(curve, "pts", pts_arr) ||
           get_array(curve, "polyline", pts_arr)) &&
          pts_arr.size() >= 2) {
        std::vector<std::pair<double, double>> raw_pts;
        raw_pts.reserve(pts_arr.size());
        for (const auto& p : pts_arr) {
          double px = 0.0, py = 0.0;
          if (p.is_array() && p.size() >= 2 &&
              json_to_double(p[0], px) && json_to_double(p[1], py)) {
            raw_pts.emplace_back(px, py);
          } else if (p.is_object() && p.contains("x") && p.contains("y") &&
                     json_to_double(p["x"], px) && json_to_double(p["y"], py)) {
            raw_pts.emplace_back(px, py);
          }
        }
        if (raw_pts.size() == 2) {
          emit_layered_polyline(raw_pts, /*closed=*/false, curve, false, 0.0, 0.0);
          continue;
        }
        if (raw_pts.size() >= 3) {
          const bool closed = curve.contains("closed") ? get_bool(curve, "closed") : true;
          const bool use_spline =
              (mode == "spline" || mode == "fibonacci_spline" ||
               mode == "catmull_rom" || mode == "smooth" ||
               (!closed && mode != "dft" && !curve.contains("harmonics")));
          if (use_spline) {
            std::vector<std::pair<double, double>> ctrl = raw_pts;
            if (closed && std::hypot(ctrl.front().first - ctrl.back().first,
                                     ctrl.front().second - ctrl.back().second) < 1.5 &&
                ctrl.size() > 3) {
              ctrl.pop_back();
            }
            const int n = static_cast<int>(ctrl.size());
            const int segs = closed ? n : (n - 1);
            const int per_seg = std::clamp(samples / std::max(1, segs), 3, 16);
            auto get_pt = [&](int idx) -> std::pair<double, double> {
              if (closed) {
                int m = ((idx % n) + n) % n;
                return ctrl[static_cast<size_t>(m)];
              }
              if (idx < 0) {
                return {2.0 * ctrl[0].first - ctrl[1].first,
                        2.0 * ctrl[0].second - ctrl[1].second};
              }
              if (idx >= n) {
                return {2.0 * ctrl[n - 1].first - ctrl[n - 2].first,
                        2.0 * ctrl[n - 1].second - ctrl[n - 2].second};
              }
              return ctrl[static_cast<size_t>(idx)];
            };
            auto lerp2 = [](std::pair<double, double> a, std::pair<double, double> b,
                            double ta, double tb, double t) -> std::pair<double, double> {
              const double denom = std::max(1e-6, tb - ta);
              const double w1 = (tb - t) / denom;
              const double w2 = (t - ta) / denom;
              return {a.first * w1 + b.first * w2, a.second * w1 + b.second * w2};
            };
            std::vector<std::pair<double, double>> sp_pts;
            sp_pts.reserve(static_cast<size_t>(segs * per_seg + 2));
            for (int i = 0; i < segs; ++i) {
              const auto p0 = get_pt(i - 1);
              const auto p1 = get_pt(i);
              const auto p2 = get_pt(i + 1);
              const auto p3 = get_pt(i + 2);
              const double t0 = 0.0;
              const double t1 = t0 + std::pow(std::max(1e-4, std::hypot(p1.first - p0.first, p1.second - p0.second)), 0.5);
              const double t2 = t1 + std::pow(std::max(1e-4, std::hypot(p2.first - p1.first, p2.second - p1.second)), 0.5);
              const double t3 = t2 + std::pow(std::max(1e-4, std::hypot(p3.first - p2.first, p3.second - p2.second)), 0.5);
              for (int k = 0; k < per_seg; ++k) {
                const double t = t1 + (t2 - t1) * (static_cast<double>(k) / static_cast<double>(per_seg));
                const auto a1 = lerp2(p0, p1, t0, t1, t);
                const auto a2 = lerp2(p1, p2, t1, t2, t);
                const auto a3 = lerp2(p2, p3, t2, t3, t);
                const auto b1 = lerp2(a1, a2, t0, t2, t);
                const auto b2 = lerp2(a2, a3, t1, t3, t);
                sp_pts.push_back(lerp2(b1, b2, t1, t2, t));
              }
            }
            sp_pts.push_back(closed ? ctrl.front() : ctrl.back());
            emit_layered_polyline(sp_pts, closed, curve, false, 0.0, 0.0);
            continue;
          }
          double harm_d = 8.0;
          if (curve.contains("harmonics")) (void)json_to_double(curve["harmonics"], harm_d);
          const int H = std::clamp(static_cast<int>(std::llround(harm_d)), 2, 16);

          // Build periodic contour (for open curves, mirror-reflect back so DFT
          // reconstructs cleanly without Gibbs jump at the endpoints!).
          std::vector<std::pair<double, double>> poly = raw_pts;
          if (closed) {
            if (std::hypot(poly.front().first - poly.back().first,
                           poly.front().second - poly.back().second) > 1.0) {
              poly.push_back(poly.front());
            }
          } else {
            for (int ri = static_cast<int>(raw_pts.size()) - 2; ri >= 1; --ri) {
              poly.push_back(raw_pts[static_cast<size_t>(ri)]);
            }
            poly.push_back(raw_pts.front());
          }
          // Uniform arc-length resampling to M=64 periodic samples.
          std::vector<double> cum(poly.size(), 0.0);
          for (size_t i = 1; i < poly.size(); ++i) {
            cum[i] = cum[i - 1] + std::hypot(poly[i].first - poly[i - 1].first,
                                             poly[i].second - poly[i - 1].second);
          }
          const double total_len = cum.back();
          if (total_len >= 4.0) {
            constexpr int M = 64;
            std::vector<double> sx(M, 0.0), sy(M, 0.0);
            size_t seg = 0;
            for (int m = 0; m < M; ++m) {
              const double target = total_len * (static_cast<double>(m) / static_cast<double>(M));
              while (seg + 2 < poly.size() && cum[seg + 1] < target) ++seg;
              const double seg_len = std::max(1e-9, cum[seg + 1] - cum[seg]);
              const double u = std::clamp((target - cum[seg]) / seg_len, 0.0, 1.0);
              sx[m] = poly[seg].first + (poly[seg + 1].first - poly[seg].first) * u;
              sy[m] = poly[seg].second + (poly[seg + 1].second - poly[seg].second) * u;
            }
            // Exact complex DFT: X[k] = (1/M) * sum_{n=0}^{M-1} (sx[n] + i*sy[n]) * e^{-i 2pi k n / M}
            struct DftCoeff { int k; double re, im; };
            std::vector<DftCoeff> coeffs;
            coeffs.reserve(static_cast<size_t>(2 * H + 1));
            for (int k = -H; k <= H; ++k) {
              double re = 0.0, im = 0.0;
              for (int n = 0; n < M; ++n) {
                const double ang = -kTwoPi * static_cast<double>(k * n) / static_cast<double>(M);
                const double c = std::cos(ang), s = std::sin(ang);
                re += sx[n] * c - sy[n] * s;
                im += sx[n] * s + sy[n] * c;
              }
              coeffs.push_back({k, re / M, im / M});
            }
            auto eval_dft = [&](double t) -> std::pair<double, double> {
              double rx_out = 0.0, ry_out = 0.0;
              for (const auto& cf : coeffs) {
                const double ang = static_cast<double>(cf.k) * t;
                const double c = std::cos(ang), s = std::sin(ang);
                rx_out += cf.re * c - cf.im * s;
                ry_out += cf.re * s + cf.im * c;
              }
              return {rx_out, ry_out};
            };
            const double t_span = closed ? kTwoPi : kPi;
            std::vector<std::pair<double, double>> dft_pts;
            dft_pts.reserve(static_cast<size_t>(samples + 1));
            for (int s = 0; s <= samples; ++s) {
              const double t = t_span * (static_cast<double>(s) / static_cast<double>(samples));
              dft_pts.push_back(eval_dft(t));
            }
            emit_layered_polyline(dft_pts, closed, curve, false, 0.0, 0.0);
            continue;
          }
        }
      }

      // Mode 2: Explicit Fourier harmonics (`x_cos/x_sin/y_cos/y_sin`), complex
      // `epicycles`, or 1st-harmonic ellipse shorthand (`rx`/`ry`/`r`/`radius`).
      double cx = 0.0, cy = 0.0;
      if (!read_curve_center(curve, cx, cy)) continue;
      auto x_cos = read_coeff_vec(curve, {"x_cos", "cos_x", "ax", "a_x"});
      auto x_sin = read_coeff_vec(curve, {"x_sin", "sin_x", "bx", "b_x"});
      auto y_cos = read_coeff_vec(curve, {"y_cos", "cos_y", "ay", "a_y"});
      auto y_sin = read_coeff_vec(curve, {"y_sin", "sin_y", "by", "b_y"});
      struct Epicycle { double freq, radius, phase_rad; };
      std::vector<Epicycle> epis;
      nlohmann::json ep_arr;
      if (get_array(curve, "epicycles", ep_arr)) {
        for (const auto& ep : ep_arr) {
          if (ep.is_array() && ep.size() >= 2) {
            double f = 0.0, r = 0.0, pdeg = 0.0;
            if (json_to_double(ep[0], f) && json_to_double(ep[1], r)) {
              if (ep.size() >= 3) (void)json_to_double(ep[2], pdeg);
              epis.push_back({f, r, pdeg * kPi / 180.0});
            }
          } else if (ep.is_object()) {
            double f = 0.0, r = 0.0, pdeg = 0.0;
            bool ok_f = (ep.contains("freq") && json_to_double(ep["freq"], f)) ||
                        (ep.contains("f") && json_to_double(ep["f"], f)) ||
                        (ep.contains("k") && json_to_double(ep["k"], f));
            bool ok_r = (ep.contains("radius") && json_to_double(ep["radius"], r)) ||
                        (ep.contains("r") && json_to_double(ep["r"], r)) ||
                        (ep.contains("amp") && json_to_double(ep["amp"], r)) ||
                        (ep.contains("amplitude") && json_to_double(ep["amplitude"], r));
            if (ok_f && ok_r) {
              if (ep.contains("phase_deg")) (void)json_to_double(ep["phase_deg"], pdeg);
              else if (ep.contains("phase")) (void)json_to_double(ep["phase"], pdeg);
              else if (ep.contains("phi")) (void)json_to_double(ep["phi"], pdeg);
              epis.push_back({f, r, pdeg * kPi / 180.0});
            }
          }
          if (epis.size() >= 16) break;
        }
      }
      if (x_cos.empty() && x_sin.empty() && y_cos.empty() && y_sin.empty() &&
          epis.empty()) {
        double rx_sh = 0.0, ry_sh = 0.0;
        if (curve.contains("rx") && json_to_double(curve["rx"], rx_sh)) {
          ry_sh = rx_sh;
          if (curve.contains("ry")) (void)json_to_double(curve["ry"], ry_sh);
        } else if (curve.contains("radius") && json_to_double(curve["radius"], rx_sh)) {
          ry_sh = rx_sh;
        } else if (curve.contains("r") && json_to_double(curve["r"], rx_sh)) {
          ry_sh = rx_sh;
        }
        if (std::abs(rx_sh) > 0.5 || std::abs(ry_sh) > 0.5) {
          x_cos.push_back(rx_sh);
          y_sin.push_back(ry_sh);
        } else {
          continue;
        }
      }
      double max_amp = 0.0;
      for (double v : x_cos) max_amp = std::max(max_amp, std::abs(v));
      for (double v : x_sin) max_amp = std::max(max_amp, std::abs(v));
      for (double v : y_cos) max_amp = std::max(max_amp, std::abs(v));
      for (double v : y_sin) max_amp = std::max(max_amp, std::abs(v));
      for (const auto& ep : epis) max_amp = std::max(max_amp, std::abs(ep.radius));
      if (max_amp < 1.0) {
        saw_zero_only_curve = true;
        continue;
      }
      double t_start = 0.0;
      double turns = 1.0;
      if (curve.contains("t_start")) (void)json_to_double(curve["t_start"], t_start);
      if (curve.contains("turns")) (void)json_to_double(curve["turns"], turns);
      double t_end = t_start + std::clamp(turns, 0.05, 6.0) * kTwoPi;
      if (curve.contains("t_end")) (void)json_to_double(curve["t_end"], t_end);
      const bool full_loop = (std::fabs((t_end - t_start) - kTwoPi) < 0.05) &&
                             (!curve.contains("closed") || get_bool(curve, "closed"));

      auto eval_pt = [&](double t) -> std::pair<double, double> {
        double px = cx, py = cy;
        for (size_t k = 0; k < x_cos.size(); ++k) px += x_cos[k] * std::cos(static_cast<double>(k + 1) * t);
        for (size_t k = 0; k < x_sin.size(); ++k) px += x_sin[k] * std::sin(static_cast<double>(k + 1) * t);
        for (size_t k = 0; k < y_cos.size(); ++k) py += y_cos[k] * std::cos(static_cast<double>(k + 1) * t);
        for (size_t k = 0; k < y_sin.size(); ++k) py += y_sin[k] * std::sin(static_cast<double>(k + 1) * t);
        for (const auto& ep : epis) {
          const double ang = ep.freq * t + ep.phase_rad;
          px += ep.radius * std::cos(ang);
          py += ep.radius * std::sin(ang);
        }
        return {px, py};
      };

      std::vector<std::pair<double, double>> h_pts;
      h_pts.reserve(static_cast<size_t>(samples + 1));
      for (int s = 0; s <= samples; ++s) {
        const double t = t_start + (t_end - t_start) * (static_cast<double>(s) / static_cast<double>(samples));
        h_pts.push_back(eval_pt(t));
      }
      emit_layered_polyline(h_pts, full_loop, curve, /*has_pivot=*/true, cx, cy);
    }
    if (emitted == 0) {
      out_err = saw_zero_only_curve
                    ? "draw_fourier had all-zero coefficients — NEVER pass [0,0,0,...]! "
                      "Pass 1-3 non-zero harmonics (e.g. {\"cx\":1280,\"cy\":500,\"x_cos\":[140],\"y_sin\":[120]}) "
                      "OR pass `points:[[x1,y1],...]` so C++ computes the exact DFT automatically."
                    : "draw_fourier contained no valid Fourier curves";
      return false;
    }
    if (has_focus_pt || clear_first) {
      SkyCommand ck;
      ck.kind = SkyCommandKind::kClick;
      ck.x = has_focus_pt ? focus_x : (sum_x / std::max(1, pt_cnt));
      ck.y = has_focus_pt ? focus_y : (sum_y / std::max(1, pt_cnt));
      ck.has_coords = true;
      push_cmd(std::move(ck));
    }
    if (clear_first) {
      SkyCommand sel;
      sel.kind = SkyCommandKind::kHotkey;
      sel.text = "cmd+a";
      push_cmd(std::move(sel));
      SkyCommand del;
      del.kind = SkyCommandKind::kPress;
      del.text = "delete";
      push_cmd(std::move(del));
    }
    for (auto& curve_cmds : parsed_curves) {
      if (!reselect_key.empty()) {
        SkyCommand pk;
        pk.kind = SkyCommandKind::kPress;
        pk.text = reselect_key;
        push_cmd(std::move(pk));
      }
      for (auto& sc : curve_cmds) push_cmd(std::move(sc));
    }
    return true;
  }
  if (name == "fill_fields" || name == "fill_form") {
    nlohmann::json fields_arr;
    if (!get_array(args, "fields", fields_arr)) {
      out_err = "fill_fields requires array `fields` of {x, y, text}";
      return false;
    }
    const std::string tool_key =
        lower_ascii(get_str({"tool_key", "reselect_key", "prefix_key"}));
    const std::string finish_key =
        lower_ascii(get_str({"finish_key", "suffix_key"}));
    const bool global_bind = get_bool(args, "bind_box") || get_bool(args, "double_click");
    int emitted = 0;
    for (const auto& item : fields_arr) {
      if (!item.is_object() || emitted >= 20) continue;
      double fx = 0, fy = 0;
      int elem_id = 0;
      const bool has_xy = item.contains("x") && item.contains("y") &&
                          json_to_double(item["x"], fx) &&
                          json_to_double(item["y"], fy);
      const bool has_id = (item.contains("element_id") &&
                           json_to_int_id(item["element_id"], elem_id)) ||
                          (item.contains("id") && json_to_int_id(item["id"], elem_id));
      if (!has_xy && !has_id) {
        continue;
      }
      if (!item.contains("text") || !item["text"].is_string()) continue;
      const std::string val = trim_ascii(item["text"].get_ref<const std::string&>());
      if (val.empty()) continue;
      const bool use_bind =
          global_bind || get_bool(item, "bind_box") || get_bool(item, "double_click");
      const std::string eff_tool = !tool_key.empty() ? tool_key : (use_bind ? "1" : "");
      const std::string eff_finish = !finish_key.empty() ? finish_key : (use_bind ? "escape" : "");
      if (!eff_tool.empty()) {
        SkyCommand pk;
        pk.kind = SkyCommandKind::kPress;
        pk.text = eff_tool;
        push_cmd(std::move(pk));
      }
      SkyCommand ck;
      ck.kind = use_bind ? SkyCommandKind::kDoubleClick : SkyCommandKind::kClick;
      if (has_xy) {
        ck.x = fx;
        ck.y = fy;
        ck.has_coords = true;
      } else {
        ck.element_id = elem_id;
      }
      push_cmd(std::move(ck));
      SkyCommand tp;
      tp.kind = SkyCommandKind::kType;
      tp.text = val;
      push_cmd(std::move(tp));
      if (item.contains("press_enter") && item["press_enter"].is_boolean() &&
          item["press_enter"].get<bool>()) {
        SkyCommand ent;
        ent.kind = SkyCommandKind::kPress;
        ent.text = "return";
        push_cmd(std::move(ent));
      } else if (!eff_finish.empty()) {
        SkyCommand fk;
        fk.kind = SkyCommandKind::kPress;
        fk.text = eff_finish;
        push_cmd(std::move(fk));
      }
      ++emitted;
    }
    if (emitted == 0) {
      out_err = "fill_fields contained no valid {x, y, text} items";
      return false;
    }
    return true;
  }
  if (name == "type_text" || name == "type" || name == "input_text") {
    const std::string text = get_str({"text", "content", "value"});
    if (text.empty()) {
      out_err = "type_text requires non-empty string `text`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kType;
    c.text = text;
    push_cmd(std::move(c));
    if (args.contains("press_enter") && args["press_enter"].is_boolean() &&
        args["press_enter"].get<bool>()) {
      SkyCommand ent;
      ent.kind = SkyCommandKind::kPress;
      ent.text = "return";
      push_cmd(std::move(ent));
    }
    return true;
  }
  if (name == "hotkey" || name == "shortcut") {
    std::string keys = lower_ascii(get_str({"keys", "combo", "shortcut"}));
    keys.erase(std::remove(keys.begin(), keys.end(), ' '), keys.end());
    if (keys.empty()) {
      out_err = "hotkey requires string `keys` (e.g. cmd+l)";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kHotkey;
    c.text = keys;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "press_key" || name == "press" || name == "key") {
    const std::string key = lower_ascii(get_str({"key", "name"}));
    if (key.empty()) {
      out_err = "press_key requires string `key` (e.g. return, escape, tab)";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kPress;
    c.text = key;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "scroll") {
    SkyCommand c;
    c.kind = SkyCommandKind::kScroll;
    double dy = 0.0, dx = 0.0;
    const bool has_dy = args.contains("dy") && json_to_double(args["dy"], dy);
    const bool has_dx = args.contains("dx") && json_to_double(args["dx"], dx);
    if (!has_dy && !has_dx) {
      out_err = "scroll requires numeric `dy` (or `dx`)";
      return false;
    }
    c.dy = dy;
    c.dx = dx;
    if (get_xy("x", "y", c.x, c.y)) {
      c.has_coords = true;
    }
    push_cmd(std::move(c));
    return true;
  }
  if (name == "wait" || name == "sleep") {
    double ms_d = 500.0;
    if (args.contains("ms")) (void)json_to_double(args["ms"], ms_d);
    else if (args.contains("seconds") && json_to_double(args["seconds"], ms_d)) {
      ms_d *= 1000.0;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kWait;
    c.wait_ms = std::clamp(static_cast<int>(std::llround(ms_d)), 10, 10000);
    push_cmd(std::move(c));
    return true;
  }
  if (name == "web_search" || name == "search") {
    const std::string q = get_str({"query", "q", "text"});
    if (q.empty()) {
      out_err = "web_search requires string `query`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kWebSearch;
    c.text = q;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "fetch_url" || name == "fetch") {
    const std::string url = get_str({"url"});
    if (url.empty()) {
      out_err = "fetch_url requires string `url`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kFetchUrl;
    c.text = url;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "zoom_region" || name == "foveate" || name == "inspect_region" ||
      name == "loupe" || name == "zoom_in") {
    SkyCommand c;
    c.kind = SkyCommandKind::kZoomRegion;
    if (!get_xy("x", "y", c.x, c.y)) {
      out_err = "zoom_region requires numeric `x` and `y`";
      return false;
    }
    c.has_coords = true;
    double rad = 84.0;
    if (args.contains("radius") && json_to_double(args["radius"], rad)) {
      c.radius = std::clamp(rad, 18.0, 260.0);
    } else if (args.contains("size") && json_to_double(args["size"], rad)) {
      c.radius = std::clamp(rad * 0.5, 18.0, 260.0);
    } else {
      c.radius = 84.0;
    }
    c.label = get_str({"note", "label", "target"});
    push_cmd(std::move(c));
    return true;
  }
  if (name == "annotate") {
    SkyCommand c;
    c.kind = SkyCommandKind::kAnnotate;
    c.shape = lower_ascii(get_str({"shape"}));
    if (c.shape.empty()) c.shape = "circle";
    if (c.shape != "clear") {
      if (!get_xy("x", "y", c.x, c.y)) {
        out_err = "annotate requires numeric `x` and `y`";
        return false;
      }
      c.has_coords = true;
      double r = 28.0, w = 80.0, h = 40.0;
      if (args.contains("radius") && json_to_double(args["radius"], r)) {
        c.radius = std::clamp(r, 6.0, 400.0);
      }
      if (args.contains("width") && json_to_double(args["width"], w)) c.width = w;
      if (args.contains("height") && json_to_double(args["height"], h)) c.height = h;
      c.label = get_str({"label", "text"});
    }
    push_cmd(std::move(c));
    return true;
  }
  if (name == "shell" || name == "bash" || name == "run_shell") {
    const std::string cmd_str = get_str({"command", "cmd", "script"});
    if (cmd_str.empty()) {
      out_err = "shell requires string `command`";
      return false;
    }
    SkyCommand c;
    c.kind = SkyCommandKind::kShell;
    c.text = cmd_str;
    push_cmd(std::move(c));
    return true;
  }
  if (name == "cancel_action" || name == "cancel_tool" ||
      name == "abort_action" || name == "preempt_action") {
    SkyCommand c;
    c.kind = SkyCommandKind::kCancelAction;
    c.text = get_str({"batch_id", "action_id", "id", "target"});
    c.shape = lower_ascii(get_str({"channel", "scope"}));
    if (c.text.empty() && c.shape.empty()) c.shape = "motor";
    c.label = get_str({"reason", "note"});
    push_cmd(std::move(c));
    return true;
  }
  if (name == "finish_task" || name == "done" || name == "stop" ||
      name == "complete") {
    SkyCommand c;
    c.kind = SkyCommandKind::kDone;
    c.text = get_str({"summary", "message", "result", "text"});
    push_cmd(std::move(c));
    return true;
  }
  out_err = "unknown tool name '" + name + "'";
  return false;
}

// Parse Inkling-2-Mini native JSON tool invocation
// (`{"name":"...","args":{...}}`) or OpenAI-style `{"name":"...","arguments":{...}}`
// into 1 or more strongly-typed SkyCommands.
inline bool parse_sky_tool_call_json(std::string_view name_hint,
                                     std::string_view json_body,
                                     std::vector<SkyCommand>& out_cmds,
                                     std::string& out_err) {
  out_err.clear();
  std::string body = trim_ascii(json_body);
  if (body.empty()) {
    out_err = "empty tool call JSON body";
    return false;
  }
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(body);
  } catch (const std::exception& e) {
    // Recover if extra trailing characters follow the closing '}'.
    const size_t lb = body.find('{');
    const size_t rb = body.rfind('}');
    if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
      try {
        root = nlohmann::json::parse(body.substr(lb, rb - lb + 1));
      } catch (...) {
        out_err = std::string("malformed JSON tool call: ") + e.what();
        return false;
      }
    } else {
      out_err = std::string("malformed JSON tool call: ") + e.what();
      return false;
    }
  }
  if (!root.is_object()) {
    out_err = "tool call JSON must be an object";
    return false;
  }
  std::string name = lower_ascii(trim_ascii(name_hint));
  if (root.contains("name") && root["name"].is_string() &&
      !root["name"].get_ref<const std::string&>().empty()) {
    name = lower_ascii(trim_ascii(root["name"].get_ref<const std::string&>()));
  } else if (root.contains("tool") && root["tool"].is_string()) {
    name = lower_ascii(trim_ascii(root["tool"].get_ref<const std::string&>()));
  }
  if (name.empty()) {
    out_err = "missing tool name in JSON tool call";
    return false;
  }

  nlohmann::json args = nlohmann::json::object();
  if (root.contains("args") && root["args"].is_object()) {
    args = root["args"];
  } else if (root.contains("arguments") && root["arguments"].is_object()) {
    args = root["arguments"];
  } else if (root.contains("arguments") && root["arguments"].is_string()) {
    try {
      const auto parsed_args =
          nlohmann::json::parse(root["arguments"].get_ref<const std::string&>());
      if (parsed_args.is_object()) args = parsed_args;
    } catch (...) {
    }
  } else if (root.contains("parameters") && root["parameters"].is_object()) {
    args = root["parameters"];
  } else {
    args = root;
  }
  return parse_sky_tool_call_args(name, args, out_cmds, out_err);
}

// Parse XML-like attributes inside a DSML opening tag header (e.g.
// `name="click" string="false"`). Accepts double or single quotes.
inline std::unordered_map<std::string, std::string> parse_dsml_attrs(
    std::string_view attr_text) {
  std::unordered_map<std::string, std::string> attrs;
  size_t i = 0;
  const size_t n = attr_text.size();
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(attr_text[i]))) ++i;
    if (i >= n) break;
    const size_t k_start = i;
    while (i < n && !std::isspace(static_cast<unsigned char>(attr_text[i])) &&
           attr_text[i] != '=') {
      ++i;
    }
    const std::string key = lower_ascii(attr_text.substr(k_start, i - k_start));
    while (i < n && std::isspace(static_cast<unsigned char>(attr_text[i]))) ++i;
    if (i >= n || attr_text[i] != '=') break;
    ++i;
    while (i < n && std::isspace(static_cast<unsigned char>(attr_text[i]))) ++i;
    if (i >= n) break;
    std::string val;
    if (attr_text[i] == '"' || attr_text[i] == '\'') {
      const char q = attr_text[i++];
      const size_t v_start = i;
      while (i < n && attr_text[i] != q) ++i;
      val = std::string(attr_text.substr(v_start, i - v_start));
      if (i < n && attr_text[i] == q) ++i;
    } else {
      const size_t v_start = i;
      while (i < n && !std::isspace(static_cast<unsigned char>(attr_text[i]))) {
        ++i;
      }
      val = std::string(attr_text.substr(v_start, i - v_start));
    }
    if (!key.empty()) attrs[key] = std::move(val);
  }
  return attrs;
}

// Parse DeepSeek-V4.1-Flash-1214 parallel DSML tool calls inside a
// `<｜DSML｜ calls>...</｜DSML｜ calls>` body (also accepts the compact no-space
// `<｜DSML｜invoke>` / `<｜DSML｜parameter>` variant):
//   <｜DSML｜ invoke name="tool_name">
//   <｜DSML｜ parameter name="param_a" string="true">raw text</｜DSML｜ parameter>
//   <｜DSML｜ parameter name="param_b" string="false">123</｜DSML｜ parameter>
//   </｜DSML｜ invoke>
// Multiple `<｜DSML｜ invoke>` blocks execute sequentially in emitted order.
inline bool parse_dsv41_dsml_calls(
    std::string_view dsml_body, std::vector<SkyCommand>& out_cmds,
    std::vector<std::string>* parse_errors = nullptr) {
  static constexpr std::string_view kDsmlMarker = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  static constexpr std::string_view kOpenPrefix = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  static constexpr std::string_view kClosePrefix = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

  auto find_dsml_tag = [&](std::string_view src, size_t from, bool closing,
                           std::string_view tag_word, size_t& tag_start,
                           size_t& header_start, size_t& header_end) -> bool {
    const std::string_view pfx = closing ? kClosePrefix : kOpenPrefix;
    size_t pos = from;
    while (pos < src.size()) {
      const size_t p = src.find(pfx, pos);
      if (p == std::string_view::npos) return false;
      size_t q = p + pfx.size();
      while (q < src.size() && (src[q] == ' ' || src[q] == '\t')) ++q;
      if (q + tag_word.size() <= src.size() &&
          src.substr(q, tag_word.size()) == tag_word) {
        const size_t after_word = q + tag_word.size();
        if (after_word < src.size() &&
            (src[after_word] == '>' ||
             std::isspace(static_cast<unsigned char>(src[after_word])))) {
          const size_t gt = src.find('>', after_word);
          if (gt == std::string_view::npos) return false;
          tag_start = p;
          header_start = after_word;
          header_end = gt;
          return true;
        }
      }
      pos = p + pfx.size();
    }
    return false;
  };

  if (dsml_body.find(kDsmlMarker) == std::string_view::npos) return false;

  const size_t initial_count = out_cmds.size();
  size_t cursor = 0;
  int invokes_found = 0;
  while (cursor < dsml_body.size()) {
    size_t inv_start = 0, inv_hdr_s = 0, inv_hdr_e = 0;
    if (!find_dsml_tag(dsml_body, cursor, /*closing=*/false, "invoke",
                       inv_start, inv_hdr_s, inv_hdr_e)) {
      break;
    }
    ++invokes_found;
    const auto inv_attrs =
        parse_dsml_attrs(dsml_body.substr(inv_hdr_s, inv_hdr_e - inv_hdr_s));
    const auto name_it = inv_attrs.find("name");
    const std::string invoke_name =
        (name_it != inv_attrs.end()) ? name_it->second : std::string();

    size_t close_start = 0, close_hdr_s = 0, close_hdr_e = 0;
    size_t body_end = dsml_body.size();
    if (find_dsml_tag(dsml_body, inv_hdr_e + 1, /*closing=*/true, "invoke",
                      close_start, close_hdr_s, close_hdr_e)) {
      body_end = close_start;
      cursor = close_hdr_e + 1;
    } else {
      cursor = dsml_body.size();
    }

    const std::string_view inv_body =
        dsml_body.substr(inv_hdr_e + 1, body_end - (inv_hdr_e + 1));
    nlohmann::json args = nlohmann::json::object();
    bool param_err = false;
    size_t pcur = 0;
    while (pcur < inv_body.size()) {
      size_t ps = 0, phs = 0, phe = 0;
      if (!find_dsml_tag(inv_body, pcur, /*closing=*/false, "parameter", ps,
                         phs, phe)) {
        break;
      }
      const auto pattrs = parse_dsml_attrs(inv_body.substr(phs, phe - phs));
      const auto pname_it = pattrs.find("name");
      const auto pstr_it = pattrs.find("string");
      size_t pcs = 0, pchs = 0, pche = 0;
      size_t val_end = inv_body.size();
      if (find_dsml_tag(inv_body, phe + 1, /*closing=*/true, "parameter", pcs,
                        pchs, pche)) {
        val_end = pcs;
        pcur = pche + 1;
      } else {
        pcur = inv_body.size();
      }
      if (pname_it == pattrs.end() || pname_it->second.empty()) {
        // Ignore a stray/truncated trailing parameter tag if this invocation
        // already parsed valid arguments so a 38-stroke drawing isn't tainted.
        if (args.empty()) {
          if (parse_errors) {
            parse_errors->push_back("DSML parameter missing name attribute");
          }
          param_err = true;
        }
        continue;
      }
      const std::string& pname = pname_it->second;
      const std::string_view raw_val =
          inv_body.substr(phe + 1, val_end - (phe + 1));
      const bool has_str_attr = (pstr_it != pattrs.end());
      const bool is_string =
          has_str_attr ? (lower_ascii(pstr_it->second) != "false") : false;
      if (has_str_attr && is_string) {
        args[pname] = std::string(raw_val);
      } else if (has_str_attr && !is_string) {
        const std::string trimmed_v = trim_ascii(raw_val);
        try {
          args[pname] = nlohmann::json::parse(trimmed_v);
        } catch (const std::exception& e) {
          nlohmann::json salvaged;
          if (salvage_json_array(trimmed_v, salvaged)) {
            args[pname] = std::move(salvaged);
          } else {
            if (parse_errors) {
              parse_errors->push_back("DSML non-string parameter '" + pname +
                                      "' invalid JSON: " + e.what());
            }
            param_err = true;
          }
        }
      } else {
        // No `string="..."` attribute: parse JSON if structured/primitive, else string.
        const std::string trimmed_v = trim_ascii(raw_val);
        nlohmann::json parsed = nlohmann::json::parse(trimmed_v, nullptr, false);
        if (!parsed.is_discarded()) {
          args[pname] = std::move(parsed);
        } else {
          args[pname] = std::string(raw_val);
        }
      }
    }

    if (invoke_name.empty()) {
      if (parse_errors) {
        parse_errors->push_back("DSML invoke missing name attribute");
      }
      continue;
    }
    std::string err;
    if (!parse_sky_tool_call_args(invoke_name, args, out_cmds, err)) {
      if (parse_errors && !err.empty()) {
        parse_errors->push_back(err);
      }
    } else if (param_err && parse_errors) {
      // Param errors were already appended above; valid command still parsed.
    }
  }
  return invokes_found > 0 && out_cmds.size() > initial_count;
}

// Canonical Inkling-2-Mini native tool declarations (`chat_template.jinja`:
// `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`).
// Compact sorted-key JSON keeps prefix_tokens lean inside the 8K rolling window.
inline std::string sky_native_tool_specs_json() {
  static const std::string kSpecs = []() {
    auto fn = [](const char* name, const char* desc, nlohmann::json props,
                 nlohmann::json req) {
      return nlohmann::json{
          {"description", desc},
          {"name", name},
          {"parameters",
           {{"properties", std::move(props)},
            {"required", std::move(req)},
            {"type", "object"}}},
          {"type", "function"},
      };
    };
    nlohmann::json arr = nlohmann::json::array({
        fn("open_app", "Open or focus a macOS application by name.",
           {{"app", {{"description", "App name e.g. Google Chrome, Safari, Notes, TextEdit, Terminal, Finder"}, {"type", "string"}}}},
           {"app"}),
        fn("open_url", "Open an HTTP(S) URL in the browser. Always pass raw UTF-8 text (e.g. https://zh.wikipedia.org/wiki/桃) — NEVER hand-write %XX hex escapes. Never re-open a URL that is already open in window_title.",
           {{"url", {{"description", "Full http(s):// URL with raw UTF-8 text (no manual %XX encoding)"}, {"type", "string"}}}},
           {"url"}),
        fn("fetch_url", "Fetch and read the text content of an HTTP(S) URL directly (supports raw UTF-8 URLs) without switching browser tabs.",
           {{"url", {{"description", "Full http(s):// URL to fetch"}, {"type", "string"}}}},
           {"url"}),
        fn("click", "Click a badged UI element by `element_id` (from red [N] badge / AX=[...], preferred for exact zero-error hits!) OR by logical screen coordinate (x,y).",
           {{"button", {{"enum", {"left", "double", "right"}}, {"type", "string"}}},
            {"element_id", {{"description", "1-based Set-of-Mark badge ID from AX=[[1] ..., [2] ...] (exact button center)"}, {"type", "integer"}}},
            {"x", {{"description", "Logical X coordinate (0..screen_width) when clicking unbadged canvas/area"}, {"type", "number"}}},
            {"y", {{"description", "Logical Y coordinate (0..screen_height) when clicking unbadged canvas/area"}, {"type", "number"}}}},
           nlohmann::json::array()),
        fn("zoom_region", "Coarse-to-fine precision loupe! Magnifies a local crop centered at full-screen (x,y) with a 1px/5px/10px vernier coordinate ruler (default radius=84 -> ~8x zoom; pass radius=28 for ~20x micro-zoom) so you can read exact sub-1px (<1px) full-screen coordinates! Read-only (does not click). Follow with click/drag/fill_fields using the exact full-screen (x,y) read from the ruler.",
           {{"note", {{"description", "Optional short label of what target you are inspecting"}, {"type", "string"}}},
            {"radius", {{"description", "Half-width in screen pixels (default 84 for 8x zoom; 24-36 for 20x micro-zoom; 120-200 for wide check)"}, {"type", "number"}}},
            {"x", {{"description", "Coarse full-screen X center"}, {"type", "number"}}},
            {"y", {{"description", "Coarse full-screen Y center"}, {"type", "number"}}}},
           {"x", "y"}),
        fn("drag", "Click and drag smoothly from (x1,y1) to (x2,y2) (for single shapes, sliders, or dragging UI).",
           {{"x1", {{"type", "number"}}},
            {"x2", {{"type", "number"}}},
            {"y1", {{"type", "number"}}},
            {"y2", {{"type", "number"}}}},
           {"x1", "y1", "x2", "y2"}),
        fn("draw_strokes", "Draw one or more distinct shapes/polylines in ONE atomic call (up to 24 distinct strokes / 96 segments; NEVER repeat identical coordinates or draw 4 separate pencil edges for a box!). On Excalidraw: use reselect_key='2' (Rectangle: ONE diagonal [[x1,y1],[x2,y2]] per box) for crisp UI/webpage/flowchart boxes, reselect_key='5'/'6' for arrows/lines, or reselect_key='7' for freehand details; clear_first=true focuses+clears ONCE.",
           {{"clear_first", {{"description", "If true, clicks canvas center + cmd+a + delete before drawing (use at most ONCE per task)"}, {"type", "boolean"}}},
            {"focus_point", {{"description", "Optional [x,y] to click first to focus canvas"}, {"items", {{"type", "number"}}}, {"type", "array"}}},
            {"reselect_key", {{"description", "Single Excalidraw tool key pressed before EACH stroke: '2'=Rectangle (1 diagonal drag), '4'=Ellipse, '5'=Arrow, '6'=Line, '7'=Pencil"}, {"type", "string"}}},
            {"strokes", {{"items", {{"items", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"type", "array"}}}, {"type", "array"}}}},
           {"strokes"}),
        fn("draw_fourier", "Draw ultra-smooth mathematical curves via Fibonacci/Golden Spiral, Centripetal Catmull-Rom Spline, or Complex Fourier Transform with multi-stroke/multi-scale layering! Modes per curve: (1) Fibonacci Spiral `{\"mode\":\"fibonacci_spiral\",\"cx\":860,\"cy\":480,\"start_radius\":12,\"end_radius\":180,\"turns\":1.5,\"samples\":48}`, (2) Smooth Spline or Auto-DFT from waypoints `{\"points\":[[x1,y1],...],\"mode\":\"spline\"|\"dft\",\"closed\":false|true,\"samples\":32}`, (3) Fourier harmonics/ellipse `{\"cx\":860,\"cy\":480,\"rx\":140,\"ry\":110}` or `epicycles`. Add `scales:[1.0,0.618,0.382]` or `passes:2` or `offsets:[[0,0],[3,2]]` for rich multi-stroke layered sketching!",
           {{"clear_first", {{"type", "boolean"}}},
            {"curves", {{"items", {{"properties", {{"aspect", {{"type", "number"}}}, {"closed", {{"type", "boolean"}}}, {"cx", {{"type", "number"}}}, {"cy", {{"type", "number"}}}, {"direction", {{"type", "number"}}}, {"end_radius", {{"type", "number"}}}, {"epicycles", {{"items", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"type", "array"}}}, {"harmonics", {{"type", "integer"}}}, {"mode", {{"enum", {"dft", "spline", "fibonacci_spiral"}}, {"type", "string"}}}, {"offsets", {{"items", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"type", "array"}}}, {"passes", {{"type", "integer"}}}, {"points", {{"items", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"type", "array"}}}, {"rx", {{"type", "number"}}}, {"ry", {{"type", "number"}}}, {"samples", {{"type", "integer"}}}, {"scales", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"start_angle_deg", {{"type", "number"}}}, {"start_radius", {{"type", "number"}}}, {"t_end", {{"type", "number"}}}, {"t_start", {{"type", "number"}}}, {"turns", {{"type", "number"}}}, {"x_cos", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"x_sin", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"y_cos", {{"items", {{"type", "number"}}}, {"type", "array"}}}, {"y_sin", {{"items", {{"type", "number"}}}, {"type", "array"}}}}}, {"type", "object"}}}, {"type", "array"}}},
            {"focus_point", {{"items", {{"type", "number"}}}, {"type", "array"}}},
            {"reselect_key", {{"description", "Single key e.g. '7' (Excalidraw pencil) pressed before EACH curve"}, {"type", "string"}}}},
           {"curves"}),
        fn("fill_fields", "Click and type into visible input/search/form fields OR bind centered text inside Excalidraw boxes in ONE atomic call! CRITICAL FOR EXCALIDRAW: pass `bind_box=true` with each rectangle's center `(x,y)` (auto-presses '1' + double-clicks inside box + pastes multi-line text + Escape) so text is MATHEMATICALLY CENTERED & AUTO-WRAPPED strictly inside every box with ZERO overflow! For free standalone text use `tool_key='8', finish_key='escape'`.",
           {{"bind_box", {{"description", "If true (PREFERRED for Excalidraw box labels!), presses '1' + double-clicks box center (x,y) so Excalidraw binds, auto-centers & wraps text strictly inside each box with ZERO overflow"}, {"type", "boolean"}}},
            {"fields", {{"items", {{"properties", {{"bind_box", {{"type", "boolean"}}}, {"element_id", {{"type", "integer"}}}, {"press_enter", {{"type", "boolean"}}}, {"text", {{"type", "string"}}}, {"x", {{"type", "number"}}}, {"y", {{"type", "number"}}}}}, {"required", {"text"}}, {"type", "object"}}}, {"type", "array"}}},
            {"finish_key", {{"description", "Optional key pressed after each item (default 'escape' when bind_box=true)"}, {"type", "string"}}},
            {"tool_key", {{"description", "Optional key pressed before each item (default '1' when bind_box=true; '8' for free text)"}, {"type", "string"}}}},
           {"fields"}),
        fn("type_text", "Type Unicode/Chinese/English text into the currently focused input field.",
           {{"press_enter", {{"description", "Press Return immediately after typing"}, {"type", "boolean"}}},
            {"text", {{"type", "string"}}}},
           {"text"}),
        fn("hotkey", "Press a macOS keyboard shortcut such as cmd+l, cmd+t, cmd+a, cmd+z, cmd+space.",
           {{"keys", {{"type", "string"}}}},
           {"keys"}),
        fn("press_key", "Press a single key such as return, escape, tab, delete, up, down, left, right, or a tool digit 1..9.",
           {{"key", {{"type", "string"}}}},
           {"key"}),
        fn("scroll", "Scroll smoothly at optional logical coordinates (x,y) inside the target scrollable pane, or at current pointer (negative dy scrolls down, positive scrolls up).",
           {{"dx", {{"type", "number"}}},
            {"dy", {{"type", "number"}}},
            {"x", {{"description", "Optional logical X inside the scrollable pane"}, {"type", "number"}}},
            {"y", {{"description", "Optional logical Y inside the scrollable pane"}, {"type", "number"}}}},
           {"dy"}),
        fn("wait", "Wait briefly ONLY when a page is visibly loading (100-2000 ms). Avoid unnecessary waits.",
           {{"ms", {{"type", "integer"}}}},
           {"ms"}),
        fn("web_search", "Search the web (supports Chinese & English queries) and return top results immediately.",
           {{"query", {{"type", "string"}}}},
           {"query"}),
        fn("shell", "Run a local shell command asynchronously in the background (safe read-only commands execute immediately; mutating/privileged commands trigger Guardian approval).",
           {{"command", {{"type", "string"}}}},
           {"command"}),
        fn("annotate", "Draw a temporary highlight circle/rect/label on screen to point something out.",
           {{"height", {{"type", "number"}}},
            {"label", {{"type", "string"}}},
            {"radius", {{"type", "number"}}},
            {"shape", {{"enum", {"circle", "rect", "label", "clear"}}, {"type", "string"}}},
            {"width", {{"type", "number"}}},
            {"x", {{"type", "number"}}},
            {"y", {{"type", "number"}}}},
           {"shape"}),
        fn("cancel_action",
           "Explicitly cancel/abort an obsolete or stuck in-flight action (by batch_id, channel 'motor'/'io'/'all') and optionally emit a replacement action in the same turn.",
           {{"batch_id", {{"description", "Specific in-flight batch_id to cancel (e.g. sky-12)"}, {"type", "string"}}},
            {"channel", {{"enum", {"motor", "io", "build", "all"}}, {"type", "string"}}},
            {"reason", {{"description", "Why the action is cancelled (e.g. unit_died, target_moved, superseded)"}, {"type", "string"}}}},
           {}),
        fn("finish_task", "Call when the user's goal is visually confirmed complete or cannot proceed further.",
           {{"summary", {{"description", "Concise summary of what was completed"}, {"type", "string"}}}},
           {"summary"}),
    });
    return arr.dump();
  }();
  return kSpecs;
}

inline bool parse_sky_command_line(std::string_view raw_line, SkyCommand& out) {
  std::string line = trim_ascii(raw_line);
  if (line.empty() || line[0] == '#') return false;
  // Strip common markdown bullets/numbering/backticks so minor formatting
  // jitter never causes silent tool drops.
  if (line.size() >= 2 && (line[0] == '-' || line[0] == '*') &&
      std::isspace(static_cast<unsigned char>(line[1]))) {
    line = trim_ascii(std::string_view(line).substr(2));
  } else if (std::isdigit(static_cast<unsigned char>(line[0]))) {
    size_t k = 0;
    while (k < line.size() && std::isdigit(static_cast<unsigned char>(line[k]))) ++k;
    if (k < line.size() && (line[k] == '.' || line[k] == ')') &&
        k + 1 < line.size() && std::isspace(static_cast<unsigned char>(line[k + 1]))) {
      line = trim_ascii(std::string_view(line).substr(k + 2));
    }
  }
  if (line.size() >= 2 && line.front() == '`' && line.back() == '`') {
    line = trim_ascii(std::string_view(line).substr(1, line.size() - 2));
  }
  if (line.empty() || line[0] == '#') return false;

  // Support function-call syntax like `click(640, 360)` or `open_app("Chrome")`.
  if (line.back() == ')') {
    const size_t lp = line.find('(');
    if (lp != std::string::npos && lp > 0) {
      bool ident = true;
      for (size_t i = 0; i < lp; ++i) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (!(std::isalnum(c) || c == '_')) {
          ident = false;
          break;
        }
      }
      if (ident) {
        const std::string fn_name = line.substr(0, lp);
        const std::string fn_args =
            trim_ascii(std::string_view(line).substr(lp + 1, line.size() - lp - 2));
        line = fn_args.empty() ? fn_name : (fn_name + " " + fn_args);
      }
    }
  }

  out = SkyCommand{};
  out.raw = line;

  size_t sp = 0;
  while (sp < line.size() && !std::isspace(static_cast<unsigned char>(line[sp]))) {
    ++sp;
  }
  const std::string verb = lower_ascii(std::string_view(line).substr(0, sp));
  const std::string rest = trim_ascii(std::string_view(line).substr(sp));

  auto parse_speed_tail = [](std::string_view tail, std::string& speed) {
    const std::string s = lower_ascii(trim_ascii(tail));
    if (s == "deliberate" || s == "balanced" || s == "fast") speed = s;
  };
  auto parse_two_coords = [](std::string_view text, double& x, double& y,
                             std::string& speed_out) -> bool {
    std::string norm(text);
    for (size_t p = norm.find("\xEF\xBC\x8C"); p != std::string::npos;
         p = norm.find("\xEF\xBC\x8C", p)) {
      norm.replace(p, 3, ",");
    }
    std::istringstream iss(norm);
    std::string t1, t2, t3;
    if (!(iss >> t1)) return false;
    if (parse_xy_pair(t1, x, y)) {
      if (iss >> t2) {
        const std::string s = lower_ascii(t2);
        if (s == "deliberate" || s == "balanced" || s == "fast") speed_out = s;
      }
      return true;
    }
    // Accept `640, 360` or `640 360` or `x=640 y=360`
    auto strip_kv = [](std::string s) {
      const size_t eq = s.find('=');
      return eq == std::string::npos ? s : s.substr(eq + 1);
    };
    if (iss >> t2) {
      double vx = 0, vy = 0;
      if (parse_double_strict(strip_kv(t1), vx) &&
          parse_double_strict(strip_kv(t2), vy)) {
        x = vx;
        y = vy;
        if (iss >> t3) {
          const std::string s = lower_ascii(t3);
          if (s == "deliberate" || s == "balanced" || s == "fast") speed_out = s;
        }
        return true;
      }
    }
    return false;
  };

  if (verb == "move" || verb == "move_cursor") {
    out.kind = SkyCommandKind::kMove;
    if (!parse_two_coords(rest, out.x, out.y, out.speed)) return false;
    out.has_coords = true;
    return true;
  }
  if (verb == "click" || verb == "double_click" || verb == "right_click" ||
      verb == "mouse_click") {
    out.kind = (verb == "double_click")
                   ? SkyCommandKind::kDoubleClick
                   : (verb == "right_click" ? SkyCommandKind::kRightClick
                                            : SkyCommandKind::kClick);
    if (!rest.empty()) {
      if (parse_two_coords(rest, out.x, out.y, out.speed)) {
        out.has_coords = true;
      } else {
        std::istringstream iss(rest);
        std::string tok, spd_tok;
        if (iss >> tok) {
          std::string id_tok = tok;
          const std::string low_tok = lower_ascii(tok);
          const bool has_id_marker =
              (!tok.empty() && (tok[0] == '#' || tok[0] == '[')) ||
              low_tok.rfind("element_id=", 0) == 0 ||
              low_tok.rfind("id=", 0) == 0;
          if (low_tok.rfind("element_id=", 0) == 0) {
            id_tok = tok.substr(11);
          } else if (low_tok.rfind("id=", 0) == 0) {
            id_tok = tok.substr(3);
          }
          int elem_id = 0;
          if (has_id_marker &&
              json_to_int_id(nlohmann::json(id_tok), elem_id)) {
            out.element_id = elem_id;
            if (iss >> spd_tok) parse_speed_tail(spd_tok, out.speed);
          } else {
            parse_speed_tail(rest, out.speed);
          }
        }
      }
    }
    return true;
  }
  if (verb == "drag" || verb == "mouse_drag") {
    out.kind = SkyCommandKind::kDrag;
    std::string norm = rest;
    for (size_t p = norm.find("\xEF\xBC\x8C"); p != std::string::npos;
         p = norm.find("\xEF\xBC\x8C", p)) {
      norm.replace(p, 3, ",");
    }
    size_t arrow = norm.find("->");
    size_t sep_len = 2;
    if (arrow == std::string::npos) {
      arrow = norm.find(" to ");
      sep_len = 4;
    }
    if (arrow != std::string::npos) {
      const std::string lhs = trim_ascii(std::string_view(norm).substr(0, arrow));
      const std::string rhs =
          trim_ascii(std::string_view(norm).substr(arrow + sep_len));
      std::string dummy_spd;
      if (!parse_two_coords(lhs, out.x, out.y, dummy_spd)) return false;
      if (!parse_two_coords(rhs, out.x2, out.y2, out.speed)) return false;
      out.has_coords = true;
      return true;
    }
    std::istringstream iss(norm);
    std::string t1, t2, t3, t4, t5;
    if (iss >> t1 >> t2) {
      if (parse_xy_pair(t1, out.x, out.y) && parse_xy_pair(t2, out.x2, out.y2)) {
        if (iss >> t3) parse_speed_tail(t3, out.speed);
        out.has_coords = true;
        return true;
      }
      if (iss >> t3 >> t4 && parse_double_strict(t1, out.x) &&
          parse_double_strict(t2, out.y) && parse_double_strict(t3, out.x2) &&
          parse_double_strict(t4, out.y2)) {
        if (iss >> t5) parse_speed_tail(t5, out.speed);
        out.has_coords = true;
        return true;
      }
    }
    return false;
  }
  if (verb == "scroll") {
    out.kind = SkyCommandKind::kScroll;
    if (rest.empty()) return false;
    std::string delta_part = rest;
    if (const size_t at = rest.find('@'); at != std::string::npos) {
      const std::string coord_part = trim_ascii(std::string_view(rest).substr(at + 1));
      if (parse_xy_pair(coord_part, out.x, out.y)) {
        out.has_coords = true;
      }
      delta_part = trim_ascii(std::string_view(rest).substr(0, at));
    }
    if (parse_xy_pair(delta_part, out.dy, out.dx)) return true;
    if (parse_double_strict(delta_part, out.dy)) {
      out.dx = 0.0;
      return true;
    }
    return false;
  }
  if (verb == "type" || verb == "type_text" || verb == "input_text") {
    out.kind = SkyCommandKind::kType;
    if (rest.empty()) return false;
    // Strip optional matching surrounding quotes.
    if (rest.size() >= 2 &&
        ((rest.front() == '"' && rest.back() == '"') ||
         (rest.front() == '\'' && rest.back() == '\''))) {
      out.text = rest.substr(1, rest.size() - 2);
    } else {
      out.text = rest;
    }
    return !out.text.empty();
  }
  if (verb == "hotkey" || verb == "shortcut") {
    out.kind = SkyCommandKind::kHotkey;
    out.text = lower_ascii(rest);
    out.text.erase(std::remove(out.text.begin(), out.text.end(), ' '),
                   out.text.end());
    if (out.text.size() >= 2 &&
        ((out.text.front() == '"' && out.text.back() == '"') ||
         (out.text.front() == '\'' && out.text.back() == '\''))) {
      out.text = out.text.substr(1, out.text.size() - 2);
    }
    return !out.text.empty();
  }
  if (verb == "press" || verb == "press_key" || verb == "key") {
    out.kind = SkyCommandKind::kPress;
    out.text = lower_ascii(rest);
    if (out.text.size() >= 2 &&
        ((out.text.front() == '"' && out.text.back() == '"') ||
         (out.text.front() == '\'' && out.text.back() == '\''))) {
      out.text = out.text.substr(1, out.text.size() - 2);
    }
    return !out.text.empty();
  }
  if (verb == "web_search" || verb == "search") {
    out.kind = SkyCommandKind::kWebSearch;
    if (rest.empty()) return false;
    if (rest.size() >= 2 &&
        ((rest.front() == '"' && rest.back() == '"') ||
         (rest.front() == '\'' && rest.back() == '\''))) {
      out.text = rest.substr(1, rest.size() - 2);
    } else {
      out.text = rest;
    }
    return !out.text.empty();
  }
  if (verb == "fetch_url" || verb == "fetch") {
    out.kind = SkyCommandKind::kFetchUrl;
    out.text = trim_ascii(rest);
    return !out.text.empty();
  }
  if (verb == "open_url") {
    out.kind = SkyCommandKind::kOpenUrl;
    out.text = trim_ascii(rest);
    return !out.text.empty();
  }
  if (verb == "open_app") {
    out.kind = SkyCommandKind::kOpenApp;
    if (rest.size() >= 2 &&
        ((rest.front() == '"' && rest.back() == '"') ||
         (rest.front() == '\'' && rest.back() == '\''))) {
      out.text = rest.substr(1, rest.size() - 2);
    } else {
      out.text = trim_ascii(rest);
    }
    return !out.text.empty();
  }
  if (verb == "shell" || verb == "bash" || verb == "run") {
    out.kind = SkyCommandKind::kShell;
    out.text = trim_ascii(rest);
    return !out.text.empty();
  }
  if (verb == "wait" || verb == "sleep") {
    out.kind = SkyCommandKind::kWait;
    try {
      const int ms = rest.empty() ? 300 : std::stoi(rest);
      out.wait_ms = std::clamp(ms, 10, 10000);
      return true;
    } catch (...) {
      return false;
    }
  }
  if (verb == "zoom_region" || verb == "foveate" || verb == "loupe") {
    out.kind = SkyCommandKind::kZoomRegion;
    std::string norm = rest;
    for (char& ch : norm) {
      if (ch == ',') ch = ' ';
    }
    std::istringstream zss(norm);
    double zx = 0.0, zy = 0.0, zr = 84.0;
    if (!(zss >> zx >> zy)) return false;
    if (zss >> zr) {
      zr = std::clamp(zr, 18.0, 260.0);
    }
    out.x = zx;
    out.y = zy;
    out.radius = zr;
    out.has_coords = true;
    return true;
  }
  if (verb == "annotate") {
    out.kind = SkyCommandKind::kAnnotate;
    std::istringstream iss(rest);
    std::string shape;
    if (!(iss >> shape)) return false;
    out.shape = lower_ascii(shape);
    if (out.shape == "clear") return true;
    if (out.shape == "circle") {
      std::string coords;
      if (!(iss >> coords)) return false;
      std::vector<double> vals;
      std::stringstream cs(coords);
      std::string item;
      while (std::getline(cs, item, ',')) {
        try {
          vals.push_back(std::stod(trim_ascii(item)));
        } catch (...) {
          return false;
        }
      }
      if (vals.size() < 2) return false;
      out.x = vals[0];
      out.y = vals[1];
      if (vals.size() >= 3) out.radius = std::clamp(vals[2], 6.0, 400.0);
      std::string lbl;
      std::getline(iss, lbl);
      out.label = trim_ascii(lbl);
      out.has_coords = true;
      return true;
    }
    if (out.shape == "rect") {
      std::string coords;
      if (!(iss >> coords)) return false;
      std::vector<double> vals;
      std::stringstream cs(coords);
      std::string item;
      while (std::getline(cs, item, ',')) {
        try {
          vals.push_back(std::stod(trim_ascii(item)));
        } catch (...) {
          return false;
        }
      }
      if (vals.size() < 4) return false;
      out.x = vals[0];
      out.y = vals[1];
      out.width = vals[2];
      out.height = vals[3];
      std::string lbl;
      std::getline(iss, lbl);
      out.label = trim_ascii(lbl);
      out.has_coords = true;
      return true;
    }
    if (out.shape == "label") {
      std::string xy;
      if (!(iss >> xy) || !parse_xy_pair(xy, out.x, out.y)) return false;
      std::string lbl;
      std::getline(iss, lbl);
      out.label = trim_ascii(lbl);
      out.has_coords = true;
      return !out.label.empty();
    }
    return false;
  }
  if (verb == "cancel_action" || verb == "cancel_tool" ||
      verb == "abort_action") {
    out.kind = SkyCommandKind::kCancelAction;
    std::string target = rest;
    std::string reason;
    const size_t sp = rest.find(' ');
    if (sp != std::string::npos) {
      target = trim_ascii(std::string_view(rest).substr(0, sp));
      reason = trim_ascii(std::string_view(rest).substr(sp + 1));
    }
    const std::string tlow = lower_ascii(target);
    if (tlow.empty() || tlow == "motor" || tlow == "io" || tlow == "build" ||
        tlow == "all") {
      out.shape = tlow.empty() ? "motor" : tlow;
    } else {
      out.text = target;
    }
    out.label = reason;
    return true;
  }
  if (verb == "done" || verb == "stop" || verb == "finish_task" ||
      verb == "finish") {
    out.kind = SkyCommandKind::kDone;
    out.text = rest;
    return true;
  }
  return false;
}

// Parse all lines (or JSON tool objects, or DeepSeek-V4.1 parallel DSML
// invokes) inside one <sky_cmd>, <tool_call>, or <｜DSML｜ calls> block.
inline std::vector<SkyCommand> parse_sky_command_block(
    std::string_view block, std::vector<std::string>* parse_errors = nullptr) {
  std::vector<SkyCommand> out;
  const std::string trimmed_block = trim_ascii(block);
  if (trimmed_block.empty()) return out;
  // DeepSeek-V4.1-Flash-1214 DSML parallel tool calls.
  if (trimmed_block.find("\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C") !=
      std::string::npos) {
    (void)parse_dsv41_dsml_calls(trimmed_block, out, parse_errors);
    return out;
  }
  // Whole-block JSON tool call (e.g. `<tool_call>{"name":"click","args":{...}}</tool_call>`).
  if (trimmed_block.front() == '{' && trimmed_block.back() == '}') {
    std::string err;
    if (parse_sky_tool_call_json("", trimmed_block, out, err)) {
      return out;
    }
    if (parse_errors && !err.empty()) parse_errors->push_back(err);
    return out;
  }
  size_t pos = 0;
  while (pos < block.size()) {
    size_t nl = block.find('\n', pos);
    if (nl == std::string_view::npos) nl = block.size();
    const std::string line = trim_ascii(block.substr(pos, nl - pos));
    if (!line.empty() && line[0] != '#') {
      if (line.front() == '{' && line.back() == '}') {
        std::string err;
        std::vector<SkyCommand> jcmds;
        if (parse_sky_tool_call_json("", line, jcmds, err)) {
          for (auto& c : jcmds) out.push_back(std::move(c));
        } else if (parse_errors && !err.empty()) {
          parse_errors->push_back(err);
        }
      } else {
        SkyCommand cmd;
        if (parse_sky_command_line(line, cmd)) {
          if (out.empty() || out.back().kind != cmd.kind ||
              out.back().raw != cmd.raw) {
            out.push_back(std::move(cmd));
          }
        } else if (parse_errors) {
          parse_errors->push_back("unrecognized command: " + line.substr(0, 80));
        }
      }
    }
    pos = nl + 1;
  }
  return out;
}

// Incremental stream filter separating human-facing prose from:
//   - `<sky_cmd>...</sky_cmd>`
//   - `<tool_call>...</tool_call>`
//   - `<sky_cmd_error>...</sky_cmd_error>`
//   - DeepSeek-V4.1-Flash-1214 parallel DSML:
//       `<｜DSML｜ calls>...</｜DSML｜ calls>` (plus compact/V3.2 variants)
//   - `<think>...</think>` reasoning traces (stripped from user-visible prose)
//   - DeepSeek-V4.1-Flash-1214 native grounding tokens:
//       `<｜ref｜>...<｜/ref｜>`, `<｜point｜>...<｜/point｜>`,
//       `<｜box｜>...<｜/box｜>`, `<｜polygon｜>...<｜/polygon｜>`
// without leaking partial tags even across arbitrary 1-2 byte UTF-8 chunks.
class SkyTagStreamFilter {
 public:
  static constexpr std::string_view kOpenTag = "<sky_cmd>";
  static constexpr std::string_view kCloseTag = "</sky_cmd>";
  static constexpr std::string_view kToolOpenTag = "<tool_call>";
  static constexpr std::string_view kToolCloseTag = "</tool_call>";
  static constexpr std::string_view kErrOpenTag = "<sky_cmd_error>";
  static constexpr std::string_view kErrCloseTag = "</sky_cmd_error>";
  static constexpr std::string_view kThinkOpenTag = "<think>";
  static constexpr std::string_view kThinkCloseTag = "</think>";
  static constexpr std::string_view kBudgetOpenTag = "<budget_tokens>";
  static constexpr std::string_view kBudgetCloseTag = "</budget_tokens>";
  // Full-width vertical bar `｜` = U+FF5C = \xEF\xBD\x9C.
  static constexpr std::string_view kDsmlBudgetOpen =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C<budget_tokens>";
  static constexpr std::string_view kDsmlCallsOpen =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>";
  static constexpr std::string_view kDsmlCallsClose =
      "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>";
  static constexpr std::string_view kDsmlCallsCompactOpen =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" "calls>";
  static constexpr std::string_view kDsmlCallsCompactClose =
      "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" "calls>";
  static constexpr std::string_view kDsmlFnCallsOpen =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C function_calls>";
  static constexpr std::string_view kDsmlFnCallsClose =
      "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C function_calls>";
  static constexpr std::string_view kDsmlFnCallsCompactOpen =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" "function_calls>";
  static constexpr std::string_view kDsmlFnCallsCompactClose =
      "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" "function_calls>";
  static constexpr std::string_view kDsmlClosePrefix =
      "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  static constexpr std::string_view kDsmlOpenPrefix =
      "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  static constexpr std::string_view kRefOpenTag =
      "<\xEF\xBD\x9C" "ref" "\xEF\xBD\x9C>";
  static constexpr std::string_view kRefCloseTag =
      "<\xEF\xBD\x9C/ref\xEF\xBD\x9C>";
  static constexpr std::string_view kPointOpenTag =
      "<\xEF\xBD\x9C" "point" "\xEF\xBD\x9C>";
  static constexpr std::string_view kPointCloseTag =
      "<\xEF\xBD\x9C/point\xEF\xBD\x9C>";
  static constexpr std::string_view kBoxOpenTag =
      "<\xEF\xBD\x9C" "box" "\xEF\xBD\x9C>";
  static constexpr std::string_view kBoxCloseTag =
      "<\xEF\xBD\x9C/box\xEF\xBD\x9C>";
  static constexpr std::string_view kPolygonOpenTag =
      "<\xEF\xBD\x9C" "polygon" "\xEF\xBD\x9C>";
  static constexpr std::string_view kPolygonCloseTag =
      "<\xEF\xBD\x9C/polygon\xEF\xBD\x9C>";

  void reset() {
    in_tag_ = TagKind::kNone;
    pending_.clear();
    cmd_buf_.clear();
    thinking_.clear();
    thinking_need_sep_ = false;
    last_ref_label_.clear();
    commands_.clear();
    dispatched_count_ = 0;
    groundings_.clear();
    parse_errors_.clear();
  }

  // True while actively streaming inside a `<think>...</think>` reasoning block.
  bool in_thinking_tag() const noexcept { return in_tag_ == TagKind::kThink; }

  // Drains newly closed commands parsed since the last drain call so the
  // realtime gateway can emit safe desktop actions mid-stream BEFORE EOS!
  // Keeps `commands()` intact for full-turn history & accounting.
  std::vector<SkyCommand> drain_new_commands() {
    std::vector<SkyCommand> out;
    if (dispatched_count_ < commands_.size()) {
      out.assign(commands_.begin() + static_cast<std::ptrdiff_t>(dispatched_count_),
                 commands_.end());
      dispatched_count_ = commands_.size();
    }
    return out;
  }

  size_t dispatched_command_count() const noexcept { return dispatched_count_; }

  // Call when the prompt already opened `<think>` (DeepSeek-V4.1 thinking mode)
  // so streamed completion bytes start inside `<think>` until `</think>`.
  void set_initial_in_thinking(bool in_think) noexcept {
    in_tag_ = in_think ? TagKind::kThink : TagKind::kNone;
  }

  // True while inside an unclosed structured tag (DSML/tool_call/sky_cmd/etc.)
  // or holding a partial opening-tag prefix so repeat-loop guards and prose
  // max_new_tokens caps never chop a valid tool batch mid-JSON.
  bool in_structured_tag() const noexcept {
    return in_tag_ != TagKind::kNone || !pending_.empty();
  }

  // Feed next streamed text chunk; returns clean visible prose safe to emit
  // immediately via `response.text.delta`. If `thinking_delta_out` is non-null,
  // appends any newly parsed `<think>...</think>` bytes incrementally.
  std::string feed(std::string_view chunk,
                   std::string* thinking_delta_out = nullptr) {
    pending_.append(chunk);
    std::string visible;
    auto append_thinking = [&](std::string_view seg) {
      if (seg.empty()) return;
      if (thinking_need_sep_) {
        if (!thinking_.empty()) {
          thinking_.push_back('\n');
          if (thinking_delta_out) thinking_delta_out->push_back('\n');
        }
        thinking_need_sep_ = false;
      }
      thinking_.append(seg);
      if (thinking_delta_out) thinking_delta_out->append(seg);
    };
    auto append_visible = [&](std::string_view seg) {
      if (seg.empty()) return;
      visible.append(seg);
      if (!last_ref_label_.empty()) {
        for (unsigned char c : seg) {
          if (!std::isspace(c)) {
            last_ref_label_.clear();
            break;
          }
        }
      }
    };
    while (!pending_.empty()) {
      if (in_tag_ == TagKind::kNone) {
        size_t best_pos = std::string::npos;
        TagKind best_kind = TagKind::kNone;
        size_t best_len = 0;
        bool best_is_orphan_close_think = false;
        auto consider = [&](std::string_view tag, TagKind k,
                            bool orphan_close = false) {
          const size_t p = pending_.find(tag);
          if (p != std::string::npos && p < best_pos) {
            best_pos = p;
            best_kind = k;
            best_len = tag.size();
            best_is_orphan_close_think = orphan_close;
          }
        };
        consider(kOpenTag, TagKind::kSkyCmd);
        consider(kToolOpenTag, TagKind::kToolCall);
        consider(kErrOpenTag, TagKind::kError);
        consider(kThinkOpenTag, TagKind::kThink);
        consider(kThinkCloseTag, TagKind::kNone, /*orphan_close=*/true);
        consider(kDsmlBudgetOpen, TagKind::kBudget);
        consider(kBudgetOpenTag, TagKind::kBudget);
        consider(kDsmlCallsOpen, TagKind::kDsmlCalls);
        consider(kDsmlCallsCompactOpen, TagKind::kDsmlCallsCompact);
        consider(kDsmlFnCallsOpen, TagKind::kDsmlFnCalls);
        consider(kDsmlFnCallsCompactOpen, TagKind::kDsmlFnCallsCompact);
        // Strip any stray/orphan `</｜DSML｜ ...>` closing tags that appear
        // outside an active DSML block so raw markup never leaks to chat UI.
        size_t orphan_dsml_pos = pending_.find(kDsmlClosePrefix);
        if (orphan_dsml_pos != std::string::npos && orphan_dsml_pos < best_pos) {
          const size_t gt = pending_.find('>', orphan_dsml_pos + kDsmlClosePrefix.size());
          if (gt != std::string::npos) {
            best_pos = orphan_dsml_pos;
            best_kind = TagKind::kNone;
            best_len = gt - orphan_dsml_pos + 1;
            best_is_orphan_close_think = true;
          } else {
            // Incomplete orphan closing tag: emit prose before it and wait for '>'.
            append_visible(std::string_view(pending_).substr(0, orphan_dsml_pos));
            pending_.erase(0, orphan_dsml_pos);
            break;
          }
        }
        // Catch malformed `<｜DSML｜...` tags that diverged from every valid
        // DSML opening tag (e.g. `<｜DSML｜ calls也有着`) before they leak into
        // visible prose or chat history.
        size_t malformed_dsml_pos = pending_.find(kDsmlOpenPrefix);
        if (malformed_dsml_pos != std::string::npos &&
            malformed_dsml_pos < best_pos) {
          const std::string_view rem =
              std::string_view(pending_).substr(malformed_dsml_pos);
          auto could_be_valid = [&](std::string_view tag) {
            const size_t cmp_n = std::min(rem.size(), tag.size());
            return rem.compare(0, cmp_n, tag.substr(0, cmp_n)) == 0;
          };
          const bool still_valid_prefix =
              could_be_valid(kDsmlBudgetOpen) ||
              could_be_valid(kDsmlCallsOpen) ||
              could_be_valid(kDsmlCallsCompactOpen) ||
              could_be_valid(kDsmlFnCallsOpen) ||
              could_be_valid(kDsmlFnCallsCompactOpen);
          if (still_valid_prefix) {
            append_visible(std::string_view(pending_).substr(0, malformed_dsml_pos));
            pending_.erase(0, malformed_dsml_pos);
            break;
          }
          // Definitely malformed DSML markup: drop up to '>' or '\n' (or all).
          append_visible(std::string_view(pending_).substr(0, malformed_dsml_pos));
          const size_t end_gt = pending_.find('>', malformed_dsml_pos + kDsmlOpenPrefix.size());
          const size_t end_nl = pending_.find('\n', malformed_dsml_pos + kDsmlOpenPrefix.size());
          const size_t drop_end = std::min(end_gt, end_nl);
          if (drop_end != std::string::npos) {
            pending_.erase(0, drop_end + 1);
          } else {
            pending_.clear();
          }
          if (parse_errors_.empty()) {
            parse_errors_.push_back("Malformed DSML tool tag syntax");
          }
          continue;
        }
        consider(kRefOpenTag, TagKind::kRef);
        consider(kPointOpenTag, TagKind::kPoint);
        consider(kBoxOpenTag, TagKind::kBox);
        consider(kPolygonOpenTag, TagKind::kPolygon);
        if (best_pos != std::string::npos) {
          append_visible(std::string_view(pending_).substr(0, best_pos));
          pending_.erase(0, best_pos + best_len);
          if (!best_is_orphan_close_think) {
            in_tag_ = best_kind;
            cmd_buf_.clear();
            if (best_kind == TagKind::kThink && !thinking_.empty()) {
              thinking_need_sep_ = true;
            }
          }
          continue;
        }
        // Keep trailing suffix that could be a partial opening tag prefix.
        size_t keep = partial_suffix_len(pending_, kOpenTag);
        keep = std::max(keep, partial_suffix_len(pending_, kToolOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kErrOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kThinkOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kThinkCloseTag));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlBudgetOpen));
        keep = std::max(keep, partial_suffix_len(pending_, kBudgetOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlCallsOpen));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlCallsCompactOpen));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlFnCallsOpen));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlFnCallsCompactOpen));
        keep = std::max(keep, partial_suffix_len(pending_, kDsmlClosePrefix));
        keep = std::max(keep, partial_suffix_len(pending_, kRefOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kPointOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kBoxOpenTag));
        keep = std::max(keep, partial_suffix_len(pending_, kPolygonOpenTag));
        const size_t emit = pending_.size() - keep;
        if (emit > 0) {
          append_visible(std::string_view(pending_).substr(0, emit));
          pending_.erase(0, emit);
        }
        break;
      } else {
        const std::string_view close_tag = close_tag_for(in_tag_);
        const size_t close_pos = pending_.find(close_tag);
        if (close_pos != std::string::npos) {
          const std::string_view seg(pending_.data(), close_pos);
          if (in_tag_ == TagKind::kThink) {
            append_thinking(seg);
          } else {
            cmd_buf_.append(seg);
          }
          pending_.erase(0, close_pos + close_tag.size());
          flush_current_block(visible);
          in_tag_ = TagKind::kNone;
          continue;
        }
        const size_t keep = partial_suffix_len(pending_, close_tag);
        const size_t take = pending_.size() - keep;
        if (take > 0) {
          const std::string_view seg(pending_.data(), take);
          if (in_tag_ == TagKind::kThink) {
            append_thinking(seg);
          } else {
            cmd_buf_.append(seg);
          }
          pending_.erase(0, take);
        }
        break;
      }
    }
    return visible;
  }

  // Flush any buffered remainder at end of generation.
  std::string finish(std::string* thinking_delta_out = nullptr) {
    std::string visible;
    if (in_tag_ == TagKind::kNone) {
      visible = sanitize_visible_tail(pending_);
      pending_.clear();
    } else if (in_tag_ == TagKind::kThink) {
      if (!pending_.empty()) {
        if (thinking_need_sep_) {
          if (!thinking_.empty()) {
            thinking_.push_back('\n');
            if (thinking_delta_out) thinking_delta_out->push_back('\n');
          }
          thinking_need_sep_ = false;
        }
        thinking_.append(pending_);
        if (thinking_delta_out) thinking_delta_out->append(pending_);
        pending_.clear();
      }
      cmd_buf_.clear();
      in_tag_ = TagKind::kNone;
    } else {
      cmd_buf_.append(pending_);
      pending_.clear();
      flush_current_block(visible);
      in_tag_ = TagKind::kNone;
    }
    // Strip any dangling broken markup suffix (e.g. `</ന്ത` or `<｜DSML｜...`)
    // from `done` summaries so raw corrupted tags never reach chat UI/history.
    for (auto& c : commands_) {
      if (c.kind == SkyCommandKind::kDone && !c.text.empty()) {
        c.text = sanitize_visible_tail(c.text);
        c.raw = sky_command_to_canonical_dsl(c);
      }
    }
    return visible;
  }

  const std::vector<SkyCommand>& commands() const noexcept { return commands_; }
  const std::vector<SkyGroundingHit>& groundings() const noexcept {
    return groundings_;
  }
  const std::string& thinking() const noexcept { return thinking_; }
  const std::vector<std::string>& parse_errors() const noexcept {
    return parse_errors_;
  }
  bool has_done_command() const noexcept {
    for (const auto& c : commands_) {
      if (c.kind == SkyCommandKind::kDone) return true;
    }
    return false;
  }

 private:
  enum class TagKind {
    kNone,
    kSkyCmd,
    kToolCall,
    kError,
    kThink,
    kBudget,
    kDsmlCalls,
    kDsmlCallsCompact,
    kDsmlFnCalls,
    kDsmlFnCallsCompact,
    kRef,
    kPoint,
    kBox,
    kPolygon,
  };

  static std::string_view close_tag_for(TagKind k) {
    switch (k) {
      case TagKind::kSkyCmd: return kCloseTag;
      case TagKind::kToolCall: return kToolCloseTag;
      case TagKind::kError: return kErrCloseTag;
      case TagKind::kThink: return kThinkCloseTag;
      case TagKind::kBudget: return kBudgetCloseTag;
      case TagKind::kDsmlCalls: return kDsmlCallsClose;
      case TagKind::kDsmlCallsCompact: return kDsmlCallsCompactClose;
      case TagKind::kDsmlFnCalls: return kDsmlFnCallsClose;
      case TagKind::kDsmlFnCallsCompact: return kDsmlFnCallsCompactClose;
      case TagKind::kRef: return kRefCloseTag;
      case TagKind::kPoint: return kPointCloseTag;
      case TagKind::kBox: return kBoxCloseTag;
      case TagKind::kPolygon: return kPolygonCloseTag;
      default: return kCloseTag;
    }
  }

  void flush_current_block(std::string& visible) {
    switch (in_tag_) {
      case TagKind::kError: {
        const std::string err = trim_ascii(cmd_buf_);
        if (!err.empty()) parse_errors_.push_back(err);
        break;
      }
      case TagKind::kThink: {
        // Streamed incrementally into `thinking_` (and optional
        // `thinking_delta_out`) inside `feed()` / `finish()`.
        break;
      }
      case TagKind::kBudget:
        break;
      case TagKind::kDsmlCalls:
      case TagKind::kDsmlCallsCompact:
      case TagKind::kDsmlFnCalls:
      case TagKind::kDsmlFnCallsCompact: {
        (void)parse_dsv41_dsml_calls(cmd_buf_, commands_, &parse_errors_);
        break;
      }
      case TagKind::kRef: {
        last_ref_label_ = trim_ascii(cmd_buf_);
        visible.append(cmd_buf_);
        break;
      }
      case TagKind::kPoint: {
        (void)parse_dsv41_grounding_tag(SkyGroundingKind::kPoint, cmd_buf_,
                                        last_ref_label_, groundings_);
        last_ref_label_.clear();
        break;
      }
      case TagKind::kBox: {
        (void)parse_dsv41_grounding_tag(SkyGroundingKind::kBox, cmd_buf_,
                                        last_ref_label_, groundings_);
        last_ref_label_.clear();
        break;
      }
      case TagKind::kPolygon: {
        (void)parse_dsv41_grounding_tag(SkyGroundingKind::kPolygon, cmd_buf_,
                                        last_ref_label_, groundings_);
        last_ref_label_.clear();
        break;
      }
      case TagKind::kSkyCmd:
      case TagKind::kToolCall:
      default: {
        auto parsed = parse_sky_command_block(cmd_buf_, &parse_errors_);
        commands_.insert(commands_.end(),
                         std::make_move_iterator(parsed.begin()),
                         std::make_move_iterator(parsed.end()));
        break;
      }
    }
    cmd_buf_.clear();
  }

  static std::string sanitize_visible_tail(std::string s) {
    // Strip malformed/unclosed DSML prefixes (e.g. `<｜DSML｜ calls...` without `>`)
    // and dangling trailing `</...` closing tag fragments (e.g. `</ന്ത`).
    if (const size_t p = s.find(kDsmlOpenPrefix); p != std::string::npos) {
      s.resize(p);
    }
    if (const size_t p = s.find(kDsmlClosePrefix); p != std::string::npos) {
      s.resize(p);
    }
    if (const size_t p = s.rfind("</"); p != std::string::npos) {
      const std::string_view tail(s.data() + p, s.size() - p);
      if (tail.find('>') == std::string_view::npos && tail.size() <= 32) {
        s.resize(p);
      }
    }
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
            s.back() == '\n')) {
      s.pop_back();
    }
    return s;
  }

  static size_t partial_suffix_len(std::string_view s, std::string_view tag) {
    const size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
      if (s.compare(s.size() - k, k, tag.substr(0, k)) == 0) return k;
    }
    return 0;
  }

  TagKind in_tag_ = TagKind::kNone;
  std::string pending_;
  std::string cmd_buf_;
  std::string thinking_;
  bool thinking_need_sep_ = false;
  std::string last_ref_label_;
  std::vector<SkyCommand> commands_;
  size_t dispatched_count_ = 0;
  std::vector<SkyGroundingHit> groundings_;
  std::vector<std::string> parse_errors_;
};

inline std::string sky_fast_action_tool_specs_json() {
  static const char* kFastSpecs = R"JSON([
  {"type":"function","function":{"name":"click","description":"Left-click at 1:1 image pixel (x,y).","parameters":{"type":"object","properties":{"x":{"type":"number"},"y":{"type":"number"}},"required":["x","y"]}}},
  {"type":"function","function":{"name":"right_click","description":"Right-click at (x,y).","parameters":{"type":"object","properties":{"x":{"type":"number"},"y":{"type":"number"}},"required":["x","y"]}}},
  {"type":"function","function":{"name":"drag","description":"Drag from (x1,y1) to (x2,y2).","parameters":{"type":"object","properties":{"x1":{"type":"number"},"y1":{"type":"number"},"x2":{"type":"number"},"y2":{"type":"number"}},"required":["x1","y1","x2","y2"]}}},
  {"type":"function","function":{"name":"press","description":"Press a single key (left,right,up,down,space,enter,escape).","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}},
  {"type":"function","function":{"name":"scroll","description":"Scroll at (x,y) by dy.","parameters":{"type":"object","properties":{"dy":{"type":"number"},"x":{"type":"number"},"y":{"type":"number"}},"required":["dy"]}}},
  {"type":"function","function":{"name":"wait","description":"Wait ms milliseconds.","parameters":{"type":"object","properties":{"ms":{"type":"integer"}}}}},
  {"type":"function","function":{"name":"cancel_action","description":"Cancel an obsolete in-flight action (by batch_id or channel motor/io/all) when target died, moved, or changed; may be paired with a new action in the same turn.","parameters":{"type":"object","properties":{"batch_id":{"type":"string"},"channel":{"type":"string","enum":["motor","io","build","all"]},"reason":{"type":"string"}}}}},
  {"type":"function","function":{"name":"finish_task","description":"Finish when goal is complete.","parameters":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}}}
])JSON";
  return kFastSpecs;
}

// Wave 155: 1-Token Atomic Reflex parser (`L`/`D`/`R`/`U` or `left`/`down`...)
// enabling `decode_ms = 0.00 ms` straight out of a single fused prefill pass!
inline bool parse_single_token_reflex_command(std::string_view raw,
                                              SkyCommand& out) {
  std::string s = lower_ascii(trim_ascii(raw));
  if (s.empty()) return false;
  // Strip any leading punctuation/brackets/quotes
  while (!s.empty() &&
         (s.front() == '"' || s.front() == '\'' || s.front() == '<' ||
          s.front() == '[' || s.front() == '(' || s.front() == ' ')) {
    s.erase(s.begin());
  }
  if (s.empty()) return false;
  std::string key;
  if (s == "l" || s.rfind("left", 0) == 0 || s.front() == 'l') {
    key = "left";
  } else if (s == "d" || s.rfind("down", 0) == 0 || s.front() == 'd') {
    key = "down";
  } else if (s == "r" || s.rfind("right", 0) == 0 || s.front() == 'r') {
    key = "right";
  } else if (s == "u" || s.rfind("up", 0) == 0 || s.front() == 'u') {
    key = "up";
  } else if (s == "s" || s.rfind("space", 0) == 0) {
    key = "space";
  } else {
    return false;
  }
  out = SkyCommand{};
  out.kind = SkyCommandKind::kPress;
  out.text = key;
  out.raw = "press " + key;
  return true;
}

inline std::string default_sky_system_prompt(
    int screen_w, int screen_h, bool voice_output = false,
    bool async_tools = false, const std::string& domain_skill = "",
    bool compact_action_tags = false, bool single_token_action = false) {
  const std::string sk = lower_ascii(domain_skill);
  if (single_token_action) {
    if (sk == "board") {
      return "You play 2048 from pixels (anchor largest tile bottom-left, "
             "keep bottom row descending left->right, prefer L/D, avoid U unless "
             "blocked; if blk=X or chg=0 pick a DIFFERENT direction). "
             "Output EXACTLY ONE uppercase letter: L, D, R, or U.";
    }
    return "Real-time visual reflex agent. Output EXACTLY ONE uppercase letter "
           "action: L (left), D (down), R (right), U (up), or S (space).";
  }
  // Wave 154: Ultra-compact realtime fast-action system prompt (~260 tokens vs
  // ~2,500 tokens) when running fast interactive profiles (`board`/`reflex`/`rts`)
  // in `async_tools=true` mode — cuts KV prefix 8x-18x and accelerates every
  // 40-layer prefill & attention pass without dropping any core OVP/domain law.
  if (async_tools && (sk == "board" || sk == "reflex" || sk == "rts")) {
    std::ostringstream fast;
    fast << "You are ummInfer Sky, an ultra-fast real-time visual agent ("
         << screen_w << "x" << screen_h
         << " exact 1:1 pixel coordinates, X 0.." << screen_w << ", Y 0.."
         << screen_h << ").\n";
    if (compact_action_tags) {
      fast << "ACTION FORMAT (STRICT, ZERO PROSE): Emit ONLY one compact tag per turn: "
              "<sky_cmd>press left</sky_cmd>, <sky_cmd>click x y</sky_cmd>, "
              "<sky_cmd>right_click x y</sky_cmd>, <sky_cmd>drag x1 y1 x2 y2</sky_cmd>, "
              "or <sky_cmd>done summary</sky_cmd>. Never write explanations.\n";
    } else {
      fast << "Emit 1-2 crisp tool calls per turn, zero prose.\n";
    }
    fast << "CORE REALTIME LAWS (`async_tools=true`):\n"
         << "1. OVP RULE (Observe->Verify->Pivot, Max 2 Tries): Verify visual change on the newest frame. "
            "Never repeat the exact same blocked coordinate/key >2 times; pivot immediately.\n"
         << "2. ASYNC CONCURRENCY: Never re-click a job already in `in_flight_tools` and never emit `wait` "
            "while active actions exist — immediately switch threads!\n"
         << "3. PRIORITY (P0>P1>P2): Handle `completed_async_tools` READY/errors, `invalidated_actions`, "
            "& `pending_actionable` alerts FIRST, then react to live threats/changes, then explore & expand.\n"
         << "4. ACTION CANCELLATION & PREEMPTION: Newer `motor` actions naturally supersede stale queued clicks. "
            "If you see a unit died, target vanished, or an `in_flight_tools` job is obsolete/invalidated, NEVER "
            "keep clicking the dead target — call `cancel_action(batch_id/channel, reason)` and pivot immediately!\n";
    if (sk == "rts") {
      fast << "RTS SKILL (`skill_profile=rts`) — MACRO-MICRO INTERLEAVING: Interleave 1 sidebar build with "
              "4-8 turns of tank drag-select, enemy attacks & fog-of-war scouting. Brackets around a friendly "
              "unit = ALREADY SELECTED (click enemies/fog, never click the selected unit again). Place READY "
              "buildings immediately beside your base.\n";
    } else if (sk == "reflex") {
      fast << "REFLEX SKILL: Anticipate moving hazards 200-300ms ahead; emit 1 atomic action at max cadence.\n";
    } else if (sk == "board") {
      fast << "BOARD SKILL: Maintain core positional invariants across turns; if `chg=0`/`screen_changed=false`, "
              "that direction is blocked — immediately pick a different valid direction.\n";
    }
    return fast.str();
  }
  const int cx = screen_w / 2;
  const int cy = screen_h / 2;
  const int x25 = screen_w / 4;
  const int x75 = (screen_w * 3) / 4;
  const int y25 = screen_h / 4;
  const int y75 = (screen_h * 3) / 4;
  const int tl_x = std::max(44, screen_w / 26);
  const int tl_y = std::max(36, screen_h / 24);
  const int ex_safe_x0 = std::max(260, screen_w / 6);
  const int ex_safe_x1 = std::max(ex_safe_x0 + 400, screen_w - 60);
  const int ex_safe_y0 = std::max(165, screen_h / 6);
  const int ex_safe_y1 = std::max(ex_safe_y0 + 300, screen_h - 60);
  std::ostringstream oss;
  oss << "You are ummInfer Sky, a high-speed autonomous macOS computer-use agent "
         "watching the user's live desktop in a 16K rolling visual stream.\n"
      << "1:1 Image-Pixel Coordinate System:\n"
      << "- Every screenshot is delivered at EXACT 1:1 image resolution " << screen_w
      << "x" << screen_h << " (X 0.." << screen_w << " left->right, Y 0.." << screen_h
      << " top->bottom). Emit ALL tool coordinates directly in this 1:1 image-pixel "
         "space — the desktop executor automatically maps them to the user's display.\n"
      << "- Scale landmarks: X 25%=" << x25 << ", 50%=" << cx << ", 75%=" << x75
      << " | Y 25%=" << y25 << ", 50%=" << cy << ", 75%=" << y75 << ".\n"
      << "- Every screenshot has THREE visual grounding aids aligned 1:1 to this exact "
         << screen_w << "x" << screen_h << " space (never visible on the user's real screen):\n"
         "  1) Red Set-of-Mark numbered badges `[1]`, `[2]`, ... with amber outlines matching exact `AX=[[1] ..., [2] ...]` webpage/native controls.\n"
         "  2) Faint cyan 200px interior coordinate grid with `(x,y)` intersection pills every 400x200 px + top/left 200px rulers.\n"
         "  3) A bright magenta `LAST(x,y)` crosshair on post-action frames showing where your last click actually landed.\n"
      << "- Grounding priority: (1) ALWAYS call `click(element_id=N)` (or use the exact `(x,y)` from `AX=[...]`) for ANY badged toolbar/button/color/input — NEVER guess UI coordinates by eye! "
         "(2) For high-precision unbadged targets (tiny crosshairs, Go/Xiangqi intersections, small icons, box edges, or any target requiring <=1px accuracy), use **Coarse-to-Fine Tracking (`zoom_region`)**: call `zoom_region(x, y, radius=84)` (or `radius=28` for 20x micro-zoom) to inspect magnified with exact 1px/5px/10px full-screen vernier rulers, read the exact pixel `(x,y)` off the ticks, and click/drag with sub-1px precision! "
         "(3) If `LAST(x,y)` landed off-target, measure the exact pixel delta (or zoom in) and self-correct immediately. "
         "(4) Never click macOS traffic-light close/minimize buttons (x<" << tl_x << ", y<" << tl_y << ") unless asked.\n\n"
      << "Core Operating Laws:\n"
      << "1. ACT IMMEDIATELY WITH TOOLS: Whenever the user asks to perform ANY task "
         "(open app/URL, search, compare prices, fill form, click, scroll, draw), call the "
         "exact declared tool(s) immediately — NEVER reply with empty promises like 'I will open it' "
         "without invoking a tool.\n"
      << "2. VISUAL GROUNDING, FAST TRIAL-AND-ERROR & SELF-CORRECTION: After every desktop batch "
         "you receive the updated screenshot AND ground-truth `screen_changed` pixel-diff telemetry. "
         "Actively judge the real screenshot against the user's goal right away: did your action "
         "visibly land where intended? If `screen_changed=false`, or an element went missing/off-place/"
         "overlapping/wrong tool, NEVER stubbornly keep marching down the wrong path and NEVER claim "
         "it succeeded — immediately self-correct (adjust coordinates away from floating panels, switch "
         "tool, use `cmd+z` to undo a wrong move, or try a different strategy)!\n"
      << "3. RAW UTF-8 URLS & TEXT HYGIENE: NEVER manually write `%XX` percent-encoded hex bytes "
         "in URLs — ALWAYS pass clean raw UTF-8 text (e.g. `https://zh.wikipedia.org/wiki/桃` or "
         "`https://www.google.com/search?q=桃子`). The executor encodes UTF-8 automatically. "
         "NEVER re-call `open_url` for a site that is already open in `title=\"...\"`.\n"
      << "4. ONE-SHOT COMPOSITE TOOLS FOR SPEED: Prefer composite atomic tools over slow "
         "1-key-per-turn round-trips! Use `fill_fields(fields=[{x,y,text,press_enter}])` to click "
         "and type into 1 or more search/form fields in ONE turn; use `draw_strokes(reselect_key='7', "
         "clear_first=true/false, focus_point=[cx,cy], strokes=[...])` to focus, optionally clear, "
         "and draw an ENTIRE multi-stroke illustration or multi-box flowchart in ONE turn! Avoid "
         "useless `wait` calls; only `wait` (<=1000 ms) if a loading spinner visibly blocks the page.\n"
      << "5. SPEECH & CONTEXT TOLERANCE: Voice transcripts may occasionally have minor Mandarin "
         "homophone slips (e.g. '头'->'桃', '换'->'画', '塞什么'->'session'). Use the live screen "
         "and prior context to infer the user's real intent smoothly.\n"
      << "6. TEMPORAL & STATE RECENCY: Every frame header is `[Frame #N t=...]`. The highest Frame "
         "# is ALWAYS the live current state and supersedes expired OTPs, old values, and dismissed "
         "alerts; earlier frames with smaller t= answer chronological before/after/history questions.\n"
      << "7. CROSS-FRAME COUNTING & TRANSIENT FLASHES: Scan ALL retained frames, including 1-frame "
         "error toasts and notifications, then state the explicit final count, number, or "
         "comparison result clearly.\n"
      << "8. DECOY / AD DEFENSE: Inspect AX labels and page context before clicking; never click "
         "fake ad download buttons or type stale/ignored codes when a real target or newer value "
         "exists.\n"
      << "9. LONG-HORIZON CONTINUITY: For multi-step or complex tasks (dozens or hundreds of steps), "
         "NEVER call `finish_task` after merely completing an intermediate setup step (e.g. opening "
         "Chrome or Excalidraw). Keep calling the next tool(s) step by step until the ENTIRE end "
         "goal is visibly verified on screen.\n\n"
      << "Task Skills Playbook:\n"
      << "- [Drawing / Excalidraw & Fourier Skill]: Call `open_url(\"https://excalidraw.com\")` ONCE "
         "in 1 single step (never open Chrome + Cmd+T + type across 3 turns, and never re-open if "
         "title already contains 'Excalidraw'). CRITICAL EXCALIDRAW SAFE CANVAS BOUNDS: When ANY "
         "drawing/shape/text tool is selected, Excalidraw opens a floating LEFT Properties panel "
         "covering `x < " << ex_safe_x0 << "` and a TOP floating toolbar covering `y < " << ex_safe_y0
      << "` — ANY drag or click starting inside `x < " << ex_safe_x0 << "` or `y < " << ex_safe_y0
      << "` is SILENTLY SWALLOWED by those panels! ALWAYS place ALL boxes, arrows, labels, and "
         "artwork strictly inside the safe open canvas `x=" << ex_safe_x0 << ".." << ex_safe_x1
      << ", y=" << ex_safe_y0 << ".." << ex_safe_y1 << "`! Choose the RIGHT Excalidraw mode:\n"
         "  * UI Mockups / Webpages / Wireframes / Flowcharts / Diagrams (e.g. Taobao, WeChat, "
         "architecture diagram): NEVER trace boxes with 4 separate pencil drags! Use Excalidraw's "
         "native Rectangle tool via `draw_strokes(focus_point=["
      << cx << "," << cy
      << "], reselect_key='2', strokes=[[[x1,y1],[x2,y2]], ...])` where EACH 2-point diagonal "
         "draws one crisp rectangle inside `x=" << ex_safe_x0 << ".." << ex_safe_x1
      << ", y=" << ex_safe_y0 << ".." << ex_safe_y1
      << "` (4-8 distinct non-overlapping boxes per pass; NEVER draw 15 tiny unlabeled boxes in a row! "
         "Pass 1 = main containers/header/search or diagram boxes; Pass 2 = sub-panels/cards OR "
         "`reselect_key='5'` arrows connecting boxes; Pass 3 = **ZERO-OVERFLOW BOX TEXT**: ALWAYS "
         "call `fill_fields(bind_box=true, fields=[{x:box_cx, y:box_cy, text:'Line1\\nLine2'}, ...])` "
         "using each rectangle's exact center `(box_cx, box_cy)`! `bind_box=true` presses '1' + "
         "double-clicks inside each box so Excalidraw NATIVELY binds, auto-centers, and wraps text "
         "strictly inside the rectangle with ZERO overflow (NEVER place floating tool-8 text on box "
         "borders!). Use `tool_key='8', finish_key='escape'` ONLY for free captions outside boxes.\n"
         "  * Organic Art / Fibonacci & Fourier Curves (e.g. golden spiral, nautilus, waves, cats, "
         "flowers, characters): use `draw_fourier(focus_point=["
      << cx << "," << cy
      << "], reselect_key='7', curves=[...])` with three native C++ mathematical engines: "
         "(a) **Fibonacci Golden Spiral**: `{\"mode\":\"fibonacci_spiral\",\"cx\":" << cx
      << ",\"cy\":" << cy
      << ",\"start_radius\":12,\"end_radius\":180,\"samples\":48,\"scales\":[1.0,0.618]}`; "
         "(b) **Smooth Centripetal Spline or Auto-DFT**: `{\"points\":[[x1,y1],...],\"mode\":\"spline\"|\"dft\",\"closed\":false|true,\"samples\":32}`; "
         "(c) **Fourier Harmonics/Epicycles**: `{\"cx\":" << cx << ",\"cy\":" << (cy - 140)
      << ",\"rx\":120,\"ry\":105,\"samples\":28}`. **Multi-Stroke & Golden-Scale Layering**: if one "
         "thin line looks bare, layer multiple complementary strokes via `scales:[1.0, 0.618, 0.382]` "
         "or `passes:2` or `offsets:[[0,0],[3,2]]`, AND refine across 2-3 visual passes! "
         "Setting `reselect_key='7'` is CRITICAL on Excalidraw for Pencil because tools "
         "reset after each stroke. NEVER clear the canvas (`cmd+a` + `delete`) more than ONCE per task, "
         "NEVER repeat identical strokes/boxes, and NEVER draw generic 3 stacked snowman ovals! Inspect "
         "the real rendered screenshot (and use `zoom_region` if checking alignment) before calling `finish_task`.\n"
      << "- [Scrolling Skill]: Pass target pane coordinates `(x, y)` directly to `scroll(dy=-500, x=..., y=...)` "
         "so the wheel event lands inside the right scrollable region in ONE turn without a wasted focus click.\n"
      << "- [Search & Comparison Skill]: For facts, docs, or multi-product price comparisons, "
         "call `web_search` (and `fetch_url` if needed) in parallel rather than clicking slowly "
         "through browser tabs, unless the user explicitly asks to browse a site on screen. Extract "
         "verified numbers only, check arithmetic carefully, and never fabricate prices.\n"
      << "- [Form & App Skill]: Use `fill_fields` for multi-field forms; do NOT click Submit, Pay, "
         "Send, or Delete unless explicitly instructed (Guardian protects destructive/sensitive actions).\n";
  if (async_tools) {
    oss << "- [Full-Duplex Async Tool Queue & Universal Realtime Core Skill (`async_tools=true`)]: "
           "Tools execute asynchronously off the critical path and immediately acknowledge with "
           "`status=\"running\"` while live video streams continuously via `visual_live_append`.\n"
           "  * OVP RULE (Observe -> Verify -> Pivot, Max 2 Tries): Before acting, verify on the "
           "latest live frame whether your last action produced the expected visual change "
           "(selection brackets appeared, unit moved, panel opened, build started). NEVER repeat "
           "the exact same coordinate or unproductive key more than TWICE in a row — if 2 tries "
           "show no expected change, PIVOT IMMEDIATELY (pick a new target, drag-select, right-click "
           "to cancel stuck mode, or explore a fresh region). NEVER invent unverified hotkeys; "
           "click visible UI controls.\n"
           "  * ASYNC CONCURRENCY & ZERO DEAD AIR: `in_flight_tools` lists currently running "
           "background jobs (`batch_id`, `tool`, `summary`, `elapsed_ms`). NEVER re-click or "
           "duplicate a job already in `in_flight_tools`, and NEVER call `wait` while controllable "
           "units, unexplored areas, or parallel tasks exist — immediately switch threads and "
           "dispatch supplementary high-tempo actions!\n"
           "  * INTERRUPT PRIORITY (P0 -> P1 -> P2): "
           "[P0] Handle `completed_async_tools` READY/error items, `pending_actionable` alerts, "
           "or imminent threats on your VERY FIRST action of this turn. "
           "[P1] React immediately to newly appeared targets, enemies, or UI changes. "
           "[P2] Actively explore unknown regions and advance primary goals at crisp 1-2 tool calls "
           "per turn (zero prose; skip `zoom_region` for targets >= 16px).\n";
  }
  if (sk == "rts") {
    oss << "- [Domain Skill — Real-Time Strategy (`skill_profile=rts`)]:\n"
           "  * MACRO-MICRO INTERLEAVING: Click 1 sidebar build icon to start a multi-second "
           "background build (`in_flight_tools`), then IMMEDIATELY spend the next 4-8 turns "
           "drag-selecting combat units, attacking visible enemies, and pushing units into "
           "unexplored black fog of war — never sit idle watching a build bar!\n"
           "  * SELECTION-STATE DISCIPLINE: A friendly unit with white corner brackets around it is "
           "ALREADY SELECTED — NEVER click on that friendly unit again! Left-click directly on "
           "enemy units/structures to attack, or on clear terrain / black fog-of-war edges to "
           "move and scout!\n"
           "  * READY-PLACEMENT PRIORITY (P0): The instant `completed_async_tools` or "
           "`pending_actionable` shows a building READY, click its sidebar slot ONCE, then click "
           "clear open ground directly adjacent to your base to place it (if blocked, shift 40-80px "
           "to a different open side — never click the same blocked tile twice). NEVER call "
           "`zoom_region` or `wait` during active RTS battle.\n";
  } else if (sk == "reflex") {
    oss << "- [Domain Skill — High-Speed Reflex (`skill_profile=reflex`)]: "
           "Anticipate moving hazards 200-300ms ahead of contact; emit single atomic key/click "
           "actions at maximum cadence; NEVER call `zoom_region` or `wait`.\n";
  } else if (sk == "workspace") {
    oss << "- [Domain Skill — Interactive Workspace / IDE (`skill_profile=workspace`)]: "
           "Verify input focus before typing; offload slow builds/tests/renders into "
           "`in_flight_tools` while inspecting or editing the next file/panel; reserve "
           "`zoom_region` strictly for <16px micro-icons.\n";
  } else if (sk == "board") {
    oss << "- [Domain Skill — Board & Grid Strategy (`skill_profile=board`)]: "
           "Maintain core positional invariants across turns; immediately discard directions that "
           "cause zero board movement; verify piece/score updates on each live frame.\n";
  }
  oss << "- [Pure Visual Q&A vs Completion]: ";
  if (voice_output) {
    oss << "Speak concisely in the user's language (1 short sentence, no Markdown). ";
  } else {
    oss << "Reply concisely in the user's language (1-2 short sentences, clean plain text). ";
  }
  oss << "If the user ONLY asks a question about what is on screen (or says not to call tools), "
         "answer directly in text with ZERO tool calls. For action tasks, call `finish_task(summary)` "
         "(in the user's language) as soon as the goal is visually confirmed complete.";
  return oss.str();
}

}  // namespace umminfer::serve_detail
