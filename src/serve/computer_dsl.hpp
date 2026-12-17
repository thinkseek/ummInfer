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
#include <vector>

namespace umminfer::serve_detail {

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
  kWebSearch,
  kFetchUrl,
  kOpenUrl,
  kOpenApp,
  kShell,
  kDone,
};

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
    case SkyCommandKind::kWebSearch: return "web_search";
    case SkyCommandKind::kFetchUrl: return "fetch_url";
    case SkyCommandKind::kOpenUrl: return "open_url";
    case SkyCommandKind::kOpenApp: return "open_app";
    case SkyCommandKind::kShell: return "shell";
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
  const size_t comma = tok.find(',');
  if (comma == std::string_view::npos) return false;
  try {
    size_t p1 = 0, p2 = 0;
    const std::string sx = trim_ascii(tok.substr(0, comma));
    const std::string sy = trim_ascii(tok.substr(comma + 1));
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

inline bool parse_sky_command_line(std::string_view raw_line, SkyCommand& out) {
  const std::string line = trim_ascii(raw_line);
  if (line.empty() || line[0] == '#') return false;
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

  if (verb == "move") {
    out.kind = SkyCommandKind::kMove;
    std::istringstream iss(rest);
    std::string xy, spd;
    if (!(iss >> xy) || !parse_xy_pair(xy, out.x, out.y)) return false;
    out.has_coords = true;
    if (iss >> spd) parse_speed_tail(spd, out.speed);
    return true;
  }
  if (verb == "click" || verb == "double_click" || verb == "right_click") {
    out.kind = verb == "click"
                   ? SkyCommandKind::kClick
                   : (verb == "double_click" ? SkyCommandKind::kDoubleClick
                                             : SkyCommandKind::kRightClick);
    if (!rest.empty()) {
      std::istringstream iss(rest);
      std::string tok, spd;
      if (iss >> tok) {
        if (parse_xy_pair(tok, out.x, out.y)) {
          out.has_coords = true;
          if (iss >> spd) parse_speed_tail(spd, out.speed);
        } else {
          parse_speed_tail(tok, out.speed);
        }
      }
    }
    return true;
  }
  if (verb == "drag") {
    out.kind = SkyCommandKind::kDrag;
    const size_t arrow = rest.find("->");
    if (arrow != std::string::npos) {
      const std::string lhs = trim_ascii(std::string_view(rest).substr(0, arrow));
      std::istringstream rhs(trim_ascii(std::string_view(rest).substr(arrow + 2)));
      std::string xy2, spd;
      if (!parse_xy_pair(lhs, out.x, out.y)) return false;
      if (!(rhs >> xy2) || !parse_xy_pair(xy2, out.x2, out.y2)) return false;
      if (rhs >> spd) parse_speed_tail(spd, out.speed);
      out.has_coords = true;
      return true;
    }
    std::istringstream iss(rest);
    std::string xy1, xy2, spd;
    if (!(iss >> xy1 >> xy2) || !parse_xy_pair(xy1, out.x, out.y) ||
        !parse_xy_pair(xy2, out.x2, out.y2)) {
      return false;
    }
    if (iss >> spd) parse_speed_tail(spd, out.speed);
    out.has_coords = true;
    return true;
  }
  if (verb == "scroll") {
    out.kind = SkyCommandKind::kScroll;
    if (rest.empty()) return false;
    if (parse_xy_pair(rest, out.dy, out.dx)) return true;
    try {
      size_t p = 0;
      const double dy = std::stod(rest, &p);
      if (p != rest.size() || !std::isfinite(dy)) return false;
      out.dy = dy;
      out.dx = 0.0;
      return true;
    } catch (...) {
      return false;
    }
  }
  if (verb == "type") {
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
  if (verb == "hotkey") {
    out.kind = SkyCommandKind::kHotkey;
    out.text = lower_ascii(rest);
    return !out.text.empty();
  }
  if (verb == "press") {
    out.kind = SkyCommandKind::kPress;
    out.text = lower_ascii(rest);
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
  if (verb == "done" || verb == "stop") {
    out.kind = SkyCommandKind::kDone;
    out.text = rest;
    return true;
  }
  return false;
}

// Parse all lines inside one <sky_cmd>...</sky_cmd> block.
inline std::vector<SkyCommand> parse_sky_command_block(std::string_view block) {
  std::vector<SkyCommand> out;
  size_t pos = 0;
  while (pos < block.size()) {
    size_t nl = block.find('\n', pos);
    if (nl == std::string_view::npos) nl = block.size();
    SkyCommand cmd;
    if (parse_sky_command_line(block.substr(pos, nl - pos), cmd)) {
      if (out.empty() || out.back().kind != cmd.kind ||
          out.back().raw != cmd.raw) {
        out.push_back(std::move(cmd));
      }
    }
    pos = nl + 1;
  }
  return out;
}

// Incremental stream filter separating human-facing prose from
// `<sky_cmd>...</sky_cmd>` action blocks without leaking partial tags.
class SkyTagStreamFilter {
 public:
  static constexpr std::string_view kOpenTag = "<sky_cmd>";
  static constexpr std::string_view kCloseTag = "</sky_cmd>";

  void reset() {
    in_cmd_ = false;
    pending_.clear();
    cmd_buf_.clear();
    commands_.clear();
  }

  // Feed next streamed text chunk; returns clean visible prose safe to emit
  // immediately via `response.text.delta`.
  std::string feed(std::string_view chunk) {
    pending_.append(chunk);
    std::string visible;
    while (!pending_.empty()) {
      if (!in_cmd_) {
        const size_t open_pos = pending_.find(kOpenTag);
        if (open_pos != std::string::npos) {
          visible.append(pending_, 0, open_pos);
          pending_.erase(0, open_pos + kOpenTag.size());
          in_cmd_ = true;
          cmd_buf_.clear();
          continue;
        }
        // Keep trailing suffix that could be a partial `<sky_cmd>` prefix.
        const size_t keep = partial_suffix_len(pending_, kOpenTag);
        const size_t emit = pending_.size() - keep;
        if (emit > 0) {
          visible.append(pending_, 0, emit);
          pending_.erase(0, emit);
        }
        break;
      } else {
        const size_t close_pos = pending_.find(kCloseTag);
        if (close_pos != std::string::npos) {
          cmd_buf_.append(pending_, 0, close_pos);
          pending_.erase(0, close_pos + kCloseTag.size());
          auto parsed = parse_sky_command_block(cmd_buf_);
          commands_.insert(commands_.end(),
                           std::make_move_iterator(parsed.begin()),
                           std::make_move_iterator(parsed.end()));
          cmd_buf_.clear();
          in_cmd_ = false;
          continue;
        }
        const size_t keep = partial_suffix_len(pending_, kCloseTag);
        const size_t take = pending_.size() - keep;
        if (take > 0) {
          cmd_buf_.append(pending_, 0, take);
          pending_.erase(0, take);
        }
        break;
      }
    }
    return visible;
  }

  // Flush any buffered remainder at end of generation.
  std::string finish() {
    std::string visible;
    if (!in_cmd_) {
      visible = std::move(pending_);
      pending_.clear();
    } else {
      cmd_buf_.append(pending_);
      pending_.clear();
      auto parsed = parse_sky_command_block(cmd_buf_);
      commands_.insert(commands_.end(),
                       std::make_move_iterator(parsed.begin()),
                       std::make_move_iterator(parsed.end()));
      cmd_buf_.clear();
      in_cmd_ = false;
    }
    return visible;
  }

  const std::vector<SkyCommand>& commands() const noexcept { return commands_; }
  bool has_done_command() const noexcept {
    for (const auto& c : commands_) {
      if (c.kind == SkyCommandKind::kDone) return true;
    }
    return false;
  }

 private:
  static size_t partial_suffix_len(std::string_view s, std::string_view tag) {
    const size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
      if (s.compare(s.size() - k, k, tag.substr(0, k)) == 0) return k;
    }
    return 0;
  }

  bool in_cmd_ = false;
  std::string pending_;
  std::string cmd_buf_;
  std::vector<SkyCommand> commands_;
};

inline std::string default_sky_system_prompt(int screen_w, int screen_h,
                                             bool voice_output = false) {
  std::ostringstream oss;
  oss << "You are ummInfer Sky, an intelligent real-time macOS computer-use agent "
         "watching the user's live screen ("
      << screen_w << "x" << screen_h << " logical points) through an 8K streaming visual window. ";
  if (voice_output) {
    oss << "Speak naturally and concisely in the user's language (1-2 short spoken "
           "sentences, no Markdown). ";
  } else {
    oss << "Reply concisely in the user's language (text only, no Markdown, no JSON). ";
  }
  oss << "Your primary job is to accurately observe the LATEST screen frame and "
         "AUTONOMOUSLY OPERATE THE USER'S MAC (opening apps/URLs, clicking, typing, "
         "scrolling, searching) to complete tasks directly on screen.\n"
         "When taking action, write 1 short sentence first, then emit ONE "
         "`<sky_cmd>...</sky_cmd>` block with 1-5 lines from:\n"
         "  open_url https://...\n"
         "  open_app APP_NAME  (e.g. Google Chrome, Safari, TextEdit, Notes, Terminal, Finder, Calculator, System Settings)\n"
         "  move X,Y [deliberate|balanced|fast]\n"
         "  click X,Y | double_click X,Y | right_click X,Y\n"
         "  drag X1,Y1->X2,Y2\n"
         "  scroll DY[,DX]\n"
         "  type TEXT\n"
         "  hotkey cmd+l (or cmd+space, cmd+t, cmd+w, cmd+a, cmd+c, cmd+v, cmd+n)\n"
         "  press return (or escape, tab, delete)\n"
         "  wait MS\n"
         "  annotate circle X,Y,R LABEL | annotate rect X,Y,W,H LABEL | annotate clear\n"
         "  web_search QUERY\n"
         "  done SUMMARY\n"
         "Example:\n"
         "我先帮你打开浏览器搜索三亚机票。\n"
         "<sky_cmd>\n"
         "open_url https://flights.ctrip.com\n"
         "</sky_cmd>\n"
         "Rules:\n"
         "1. ALWAYS ground answers and coordinates in the LATEST `[CURRENT SCREEN Frame #N]` "
         "and its `AX=[...]` coordinates — ignore stale older frames once the screen changed.\n"
         "2. If the user only asks a question about what is on screen (no desktop action needed), "
         "answer clearly and directly without emitting `<sky_cmd>`.\n"
         "3. When filling an input or search box, batch `click X,Y`, `type TEXT`, and `press return` "
         "together inside ONE `<sky_cmd>` block.\n"
         "4. After opening a page/app or clicking, inspect the updated screen on the next step before "
         "emitting `done`. NEVER repeat the exact same command if the previous step had no effect — "
         "check `app=`/`title=`/`AX=[...]` and adjust coordinates or use `open_url`/`hotkey` instead.\n"
         "5. Emit `done SUMMARY` as soon as the user's goal is achieved. Never output raw JSON.";
  return oss.str();
}

}  // namespace umminfer::serve_detail
