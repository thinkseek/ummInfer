// SPDX-License-Identifier: Apache-2.0
// W4 NS-04: conservative streaming early-warmup gate for realtime barge-in.
//
// The gate decides when a provisional VLM->TTS response may start while the
// user's interruption is still being transcribed incrementally. It never
// emits audio. RealtimeApi submits the provisional response in held mode and
// flushes its wire frames only after the authoritative turn-final ASR text
// normalizes to the same command. A mismatch cancels the provisional response
// without recording history and falls back to the ordinary final path.
//
// Safety model: the final-confirmation commit is the only path that makes the
// speculative response public. An unstable, partial or wrong preview can only
// waste compute; it cannot produce an audible wrong answer or a history write.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace umminfer::serve_detail {

struct EarlyWarmupConfig {
  // Consecutive identical normalized completed previews required to arm.
  // Two is the W4 calibration: Task #83 required three and spent one extra
  // preview cycle (~300-500 ms) before the provisional VLM submit.
  int required_stable_previews = 2;
  size_t min_codepoints = 4;
  size_t max_codepoints = 96;
  bool require_terminal_punctuation = true;
};

struct EarlyWarmupObservation {
  bool eligible = false;
  int stable_count = 0;
  std::string normalized;
};

// True for well-formed UTF-8 without U+FFFD.
inline bool warmup_valid_utf8(std::string_view text) {
  for (size_t i = 0; i < text.size();) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    size_t length = 1;
    if (c < 0x80) length = 1;
    else if ((c & 0xe0) == 0xc0) length = 2;
    else if ((c & 0xf0) == 0xe0) length = 3;
    else if ((c & 0xf8) == 0xf0) length = 4;
    else return false;
    if (i + length > text.size()) return false;
    for (size_t j = 1; j < length; ++j) {
      const unsigned char continuation =
          static_cast<unsigned char>(text[i + j]);
      if ((continuation & 0xc0) != 0x80) return false;
    }
    i += length;
  }
  return true;
}

inline size_t warmup_utf8_codepoints(std::string_view text) {
  size_t count = 0;
  for (const unsigned char c : text) {
    if ((c & 0xc0) != 0x80) ++count;
  }
  return count;
}

// Trims ASCII whitespace and the ideographic space U+3000, maps ASCII comma
// to the CJK comma, and canonicalizes terminal sentence punctuation
// (。！？!? all become 。). Preview-window and full-turn transcriptions then
// compare equal across ASR punctuation variants; word differences still reject.
// No case folding.
inline std::string normalize_warmup_text(std::string_view raw) {
  size_t begin = 0;
  size_t end = raw.size();
  auto is_space = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
  };
  while (begin < end && is_space(static_cast<unsigned char>(raw[begin]))) {
    ++begin;
  }
  while (end > begin && is_space(static_cast<unsigned char>(raw[end - 1]))) {
    --end;
  }
  std::string out;
  out.reserve(end - begin);
  for (size_t i = begin; i < end;) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    // U+3000 E3 80 80 -> space (skip).
    if (c == 0xe3 && i + 2 < end &&
        static_cast<unsigned char>(raw[i + 1]) == 0x80 &&
        static_cast<unsigned char>(raw[i + 2]) == 0x80) {
      i += 3;
      continue;
    }
    if (c == ',') { out += "\xef\xbc\x8c"; ++i; continue; }  // , -> ，
    if (c == '!' || c == '?') { out += "\xe3\x80\x82"; ++i; continue; }  // ! ? -> 。
    out.push_back(raw[i]);
    ++i;
  }
  // Canonicalize a trailing CJK terminal mark (！ EF BC 81 / ？ EF BC 9F) to 。.
  if (out.size() >= 3) {
    const size_t tail = out.size() - 3;
    if ((out.compare(tail, 3, "\xef\xbc\x81") == 0) ||
        (out.compare(tail, 3, "\xef\xbc\x9f") == 0)) {
      out.replace(tail, 3, "\xe3\x80\x82");
    }
  }
  return out;
}

// A safe complete command shape: valid UTF-8, one line, bounded codepoint
// count, no replacement character, and (optionally) terminal punctuation.
inline bool warmup_text_is_complete_command(const std::string& normalized,
                                            const EarlyWarmupConfig& config) {
  if (normalized.empty() || !warmup_valid_utf8(normalized)) return false;
  if (normalized.find('\n') != std::string::npos ||
      normalized.find('\r') != std::string::npos) {
    return false;
  }
  if (normalized.find("\xef\xbf\xbd") != std::string::npos) return false;
  const size_t codepoints = warmup_utf8_codepoints(normalized);
  if (codepoints < config.min_codepoints ||
      codepoints > config.max_codepoints) {
    return false;
  }
  if (config.require_terminal_punctuation) {
    const size_t size = normalized.size();
    const bool cjk_terminal =
        size >= 3 &&
        (normalized.compare(size - 3, 3, "\xe3\x80\x82") == 0 ||  // 。
         normalized.compare(size - 3, 3, "\xef\xbc\x81") == 0 ||  // ！
         normalized.compare(size - 3, 3, "\xef\xbc\x9f") == 0);  // ？
    const bool ascii_terminal =
        normalized.back() == '!' || normalized.back() == '?';
    if (!cjk_terminal && !ascii_terminal) return false;
  }
  return true;
}

class EarlyWarmupGate {
 public:
  explicit EarlyWarmupGate(EarlyWarmupConfig config = EarlyWarmupConfig{})
      : config_(config) {}

  void reset() {
    candidate_.clear();
    stable_count_ = 0;
    armed_ = false;
    eligible_text_.clear();
  }

  // Feeds one completed preview's cumulative text. Once armed, every later
  // observation reports eligible with the same identity.
  EarlyWarmupObservation observe_preview(std::string_view raw_text) {
    EarlyWarmupObservation out;
    out.normalized = normalize_warmup_text(raw_text);
    if (armed_) {
      out.eligible = true;
      out.stable_count = config_.required_stable_previews;
      return out;
    }
    if (!out.normalized.empty() && out.normalized == candidate_) {
      ++stable_count_;
    } else {
      candidate_ = out.normalized;
      stable_count_ = 1;
    }
    out.stable_count = stable_count_;
    if (stable_count_ >= config_.required_stable_previews &&
        warmup_text_is_complete_command(out.normalized, config_)) {
      armed_ = true;
      eligible_text_ = out.normalized;
      out.eligible = true;
    }
    return out;
  }

  // The authoritative final transcript must normalize to the armed command.
  bool confirm_final(std::string_view final_text) const {
    return armed_ && !eligible_text_.empty() &&
           normalize_warmup_text(final_text) == eligible_text_;
  }

  bool armed() const { return armed_; }
  const std::string& eligible_text() const { return eligible_text_; }
  int stable_count() const { return stable_count_; }

 private:
  EarlyWarmupConfig config_;
  std::string candidate_;
  int stable_count_ = 0;
  bool armed_ = false;
  std::string eligible_text_;
};

}  // namespace umminfer::serve_detail
