// SPDX-License-Identifier: Apache-2.0
#include "inkling2_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

#include "inkling_unicode.hpp"

namespace umminfer::inkling2 {
namespace {

std::string read_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::invalid_argument("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// --- UTF-8 -----------------------------------------------------------------
uint32_t next_cp(const std::string& s, size_t* i) {
  const unsigned char c = static_cast<unsigned char>(s[*i]);
  uint32_t cp = 0;
  int len = 1;
  if (c < 0x80) {
    cp = c;
  } else if ((c & 0xe0) == 0xc0) {
    cp = c & 0x1f;
    len = 2;
  } else if ((c & 0xf0) == 0xe0) {
    cp = c & 0x0f;
    len = 3;
  } else if ((c & 0xf8) == 0xf0) {
    cp = c & 0x07;
    len = 4;
  } else {
    *i += 1;
    return 0xFFFD;
  }
  for (int k = 1; k < len; ++k) {
    if (*i + k >= s.size()) {
      *i = s.size();
      return 0xFFFD;
    }
    cp = (cp << 6) | (static_cast<unsigned char>(s[*i + k]) & 0x3f);
  }
  *i += len;
  return cp;
}

void append_cp(std::string* out, uint32_t cp) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

// Codepoint at byte position p without advancing; 0 at/past the end.
uint32_t peek_cp(const std::string& s, size_t p) {
  if (p >= s.size()) return 0;
  size_t q = p;
  return next_cp(s, &q);
}

bool in_table(uint32_t cp, const uint32_t (&table)[][2], size_t n) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cp < table[mid][0])
      hi = mid;
    else if (cp > table[mid][1])
      lo = mid + 1;
    else
      return true;
  }
  return false;
}

#define INK_CAT(name, table)                                                     \
  bool is_##name(uint32_t cp) {                                                  \
    return in_table(cp, table, sizeof(table) / sizeof(table[0]));                \
  }
INK_CAT(lu, kLuRanges)
INK_CAT(lt, kLtRanges)
INK_CAT(lm, kLmRanges)
INK_CAT(lo, kLoRanges)
INK_CAT(ll, kLlRanges)
INK_CAT(mark, kMRanges)
INK_CAT(num, kNRanges)
INK_CAT(wspace, kWhiteSpaceRanges)
#undef INK_CAT

bool is_letter_any(uint32_t cp) {
  return is_lu(cp) || is_lt(cp) || is_lm(cp) || is_lo(cp) || is_ll(cp);
}
bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }
// [^\r\n\p{L}\p{N}]
bool is_lead_char(uint32_t cp) {
  return !is_crlf(cp) && !is_letter_any(cp) && !is_num(cp);
}
// {Lu,Lt,Lm,Lo,M}
bool is_upper_group(uint32_t cp) {
  return is_lu(cp) || is_lt(cp) || is_lm(cp) || is_lo(cp) || is_mark(cp);
}
// {Ll,Lm,Lo,M}
bool is_lower_group(uint32_t cp) {
  return is_ll(cp) || is_lm(cp) || is_lo(cp) || is_mark(cp);
}
// [^\s\p{L}\p{N}]
bool is_punct_run_char(uint32_t cp) {
  return !is_wspace(cp) && !is_letter_any(cp) && !is_num(cp);
}

// Case-insensitive ASCII contraction suffix. Returns suffix length or 0.
int contraction_len(const std::string& s, size_t i) {
  static constexpr std::array<const char*, 7> kContractions = {
      "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
  for (const char* lit : kContractions) {
    size_t n = std::char_traits<char>::length(lit);
    if (i + n > s.size()) continue;
    bool ok = true;
    for (size_t k = 0; k < n; ++k) {
      if (std::tolower(static_cast<unsigned char>(s[i + k])) !=
          std::tolower(static_cast<unsigned char>(lit[k]))) {
        ok = false;
        break;
      }
    }
    if (ok) return static_cast<int>(n);
  }
  return 0;
}

std::string base64_decode(const std::string& in) {
  struct Table {
    int8_t a[256];
    Table() {
      std::fill_n(a, 256, int8_t(-1));
      const char* alpha =
          "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      for (int i = 0; i < 64; ++i) a[static_cast<unsigned char>(alpha[i])] = int8_t(i);
    }
  };
  static const Table tbl;
  std::string out;
  int val = 0, bits = 0;
  for (char c : in) {
    if (c == '=') break;
    int8_t d = tbl.a[static_cast<unsigned char>(c)];
    if (d < 0) continue;
    val = (val << 6) | d;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((val >> bits) & 0xff));
    }
  }
  return out;
}

}  // namespace

std::vector<std::string> InklingTokenizer::pretokenize(const std::string& text) const {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < text.size()) {
    const size_t start = i;
    const uint32_t cp0 = peek_cp(text, i);

    // A1: optional lead, upper-group*, lower-group+, contraction?
    {
      size_t q = i;
      if (is_lead_char(peek_cp(text, q))) next_cp(text, &q);
      size_t upper_end = q;
      while (upper_end < text.size() && is_upper_group(peek_cp(text, upper_end)))
        next_cp(text, &upper_end);
      size_t end = upper_end;
      while (end < text.size() && is_lower_group(peek_cp(text, end)))
        next_cp(text, &end);
      if (end > upper_end) {
        end += static_cast<size_t>(contraction_len(text, end));
        out.push_back(text.substr(start, end - start));
        i = end;
        continue;
      }
    }

    // A2: optional lead, upper-group+, lower-group*, contraction?
    {
      size_t q = i;
      if (is_lead_char(peek_cp(text, q))) next_cp(text, &q);
      size_t up_end = q;
      while (up_end < text.size() && is_upper_group(peek_cp(text, up_end)))
        next_cp(text, &up_end);
      if (up_end > q) {
        size_t end = up_end;
        while (end < text.size() && is_lower_group(peek_cp(text, end)))
          next_cp(text, &end);
        end += static_cast<size_t>(contraction_len(text, end));
        out.push_back(text.substr(start, end - start));
        i = end;
        continue;
      }
    }

    // A3: \p{N}{1,3}
    if (is_num(cp0)) {
      size_t q = i;
      int cnt = 0;
      while (cnt < 3 && q < text.size() && is_num(peek_cp(text, q))) {
        next_cp(text, &q);
        ++cnt;
      }
      out.push_back(text.substr(i, q - i));
      i = q;
      continue;
    }

    // A4: optional ASCII space, punct/symbol run, trailing [\r\n/]*
    {
      size_t q = i;
      size_t body = i;
      if (cp0 == ' ') {
        next_cp(text, &q);
        body = q;
      }
      size_t r = q;
      while (r < text.size() && is_punct_run_char(peek_cp(text, r)))
        next_cp(text, &r);
      if (r > body) {
        while (r < text.size()) {
          const uint32_t c2 = peek_cp(text, r);
          if (!is_crlf(c2) && c2 != '/') break;
          next_cp(text, &r);
        }
        out.push_back(text.substr(i, r - i));
        i = r;
        continue;
      }
    }

    // A5: \s*[\r\n]+ — a whitespace run ending in CR/LF is one chunk.
    if (is_wspace(cp0)) {
      size_t q = i;
      int run_cps = 0;
      while (q < text.size() && is_wspace(peek_cp(text, q))) {
        next_cp(text, &q);
        ++run_cps;
      }
      size_t nl = q;
      while (nl < text.size() && is_crlf(peek_cp(text, nl))) next_cp(text, &nl);
      if (nl > q) {
        out.push_back(text.substr(i, nl - i));
        i = nl;
        continue;
      }
      if (q < text.size() && run_cps >= 2) {
        // A6 \s+(?!\S) backtracks: drop the final codepoint so the
        // lookahead sees the preceding whitespace; A7 takes it next loop.
        size_t last_start = i;
        size_t walk = i;
        while (walk < q) {
          last_start = walk;
          next_cp(text, &walk);
        }
        out.push_back(text.substr(i, last_start - i));
        i = last_start;
      } else {
        // A6 at end of string, or A7 \s+ for a single point before a
        // non-whitespace char.
        out.push_back(text.substr(i, q - i));
        i = q;
      }
      continue;
    }

    // Defensive: always advance (unreachable for well-formed input).
    next_cp(text, &i);
  }
  return out;
}

std::vector<int> InklingTokenizer::bpe_chunk(const std::string& bytes) const {
  if (auto full = rank_.find(bytes); full != rank_.end()) {
    return {full->second};
  }
  std::vector<std::string> syms;
  syms.reserve(bytes.size());
  for (unsigned char b : bytes) syms.emplace_back(1, static_cast<char>(b));
  while (syms.size() >= 2) {
    int best_rank = std::numeric_limits<int>::max();
    size_t best_pos = 0;
    bool found = false;
    for (size_t j = 0; j + 1 < syms.size(); ++j) {
      auto it = rank_.find(syms[j] + syms[j + 1]);
      if (it != rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = j;
        found = true;
      }
    }
    if (!found) break;
    syms[best_pos] += syms[best_pos + 1];
    syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos) + 1);
  }
  std::vector<int> ids;
  ids.reserve(syms.size());
  for (const auto& s : syms) {
    auto it = rank_.find(s);
    if (it != rank_.end()) ids.push_back(it->second);
  }
  return ids;
}

void InklingTokenizer::load_tiktoken(const std::string& model_path) {
  std::ifstream f(model_path, std::ios::binary);
  if (!f) throw std::invalid_argument("cannot open " + model_path);
  std::string line;
  int max_id = -1;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    std::string raw = base64_decode(line.substr(0, sp));
    int id = std::stoi(line.substr(sp + 1));
    rank_.emplace(std::move(raw), id);
    max_id = std::max(max_id, id);
  }
  id_to_bytes_.resize(static_cast<size_t>(max_id) + 1);
  for (const auto& [bytes, id] : rank_) id_to_bytes_[static_cast<size_t>(id)] = bytes;
  // Ranks 199998..200057 are the 60 special-token literals.
  for (int id = 199998; id <= 200057; ++id) {
    if (id < static_cast<int>(id_to_bytes_.size()) && !id_to_bytes_[id].empty())
      specials_.emplace(id_to_bytes_[id], id);
  }
}

void InklingTokenizer::load_specials(const std::string& tokenizer_json_path) {
  // tiktoken.model already carries the special literals; tokenizer.json only
  // confirms the EOS id.
  const nlohmann::json j = nlohmann::json::parse(read_text(tokenizer_json_path));
  (void)j;
  auto it = specials_.find("<|content_model_end_sampling|>");
  if (it != specials_.end()) eos_id_ = it->second;
}

InklingTokenizer::InklingTokenizer(const std::string& model_dir) {
  load_tiktoken(model_dir + "/tiktoken/tokenizer.model");
  load_specials(model_dir + "/tokenizer.json");
}

std::vector<int> InklingTokenizer::encode(const std::string& text) const {
  std::vector<int> ids;
  size_t i = 0;
  while (i < text.size()) {
    // Earliest special literal at or after i.
    size_t hit = std::string::npos;
    int hit_id = -1;
    for (const auto& [literal, id] : specials_) {
      size_t p = text.find(literal, i);
      if (p != std::string::npos && (hit == std::string::npos || p < hit)) {
        hit = p;
        hit_id = id;
      }
    }
    if (hit == std::string::npos) {
      for (const auto& chunk : pretokenize(text.substr(i))) {
        auto piece = bpe_chunk(chunk);
        ids.insert(ids.end(), piece.begin(), piece.end());
      }
      break;
    }
    if (hit > i) {
      for (const auto& chunk : pretokenize(text.substr(i, hit - i))) {
        auto piece = bpe_chunk(chunk);
        ids.insert(ids.end(), piece.begin(), piece.end());
      }
    }
    // Longest special when several literals share the same start position.
    const std::string* longest = nullptr;
    for (const auto& [literal, id] : specials_) {
      if (text.compare(hit, literal.size(), literal) == 0) {
        if (!longest || literal.size() > longest->size()) longest = &literal;
      }
    }
    ids.push_back(hit_id);
    i = hit + (longest ? longest->size() : 1);
  }
  return ids;
}

std::string InklingTokenizer::decode(const std::vector<int>& ids,
                                     bool skip_special) const {
  std::string bytes;
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(id_to_bytes_.size())) continue;
    if (skip_special && id >= 199998 && id <= 200057) continue;
    bytes += id_to_bytes_[static_cast<size_t>(id)];
  }
  // Validate UTF-8, buffering incomplete tails and dropping malformed bytes.
  std::string out;
  size_t i = 0;
  while (i < bytes.size()) {
    size_t nx = i;
    uint32_t cp = next_cp(bytes, &nx);
    if (cp == 0xFFFD) {
      // Keep a valid encoding of the replacement only for genuinely bad
      // lead bytes; incomplete tails at the end are dropped silently.
      if (i + 1 < bytes.size()) append_cp(&out, 0xFFFD);
      i += 1;
    } else {
      out.append(bytes, i, nx - i);
      i = nx;
    }
  }
  return out;
}

int InklingTokenizer::id_of(const std::string& literal) const {
  auto it = specials_.find(literal);
  return it == specials_.end() ? -1 : it->second;
}

std::vector<int> InklingTokenizer::render_chat(
    const std::vector<ChatMessage>& messages, float effort) const {
  static const std::string kSystem = "<|message_system|>";
  static const std::string kUser = "<|message_user|>";
  static const std::string kAssistant = "<|message_model|>";
  static const std::string kTool = "<|message_tool|>";
  static const std::string kText = "<|content_text|>";
  static const std::string kImage = "<|content_image|>";
  static const std::string kImageTok = "<|unused_200054|>";
  static const std::string kEnd = "<|end_message|>";
  static const std::string kEos = "<|content_model_end_sampling|>";

  std::string rendered;
  bool effort_emitted = false;
  auto emit_effort = [&] {
    char num[32];
    if (effort == 0.0f)
      std::snprintf(num, sizeof(num), "0");
    else
      std::snprintf(num, sizeof(num), "%g", static_cast<double>(effort));
    rendered += kSystem + kText + "Thinking effort level: " + num + kEnd;
    effort_emitted = true;
  };

  for (const auto& msg : messages) {
    const std::string* role = nullptr;
    if (msg.role == "user")
      role = &kUser;
    else if (msg.role == "assistant")
      role = &kAssistant;
    else if (msg.role == "system")
      role = &kSystem;
    else if (msg.role == "tool")
      role = &kTool;
    else
      throw std::invalid_argument("unknown chat role: " + msg.role);

    if (!effort_emitted && msg.role != "system") emit_effort();
    for (const auto& part : msg.parts) {
      rendered += *role;
      if (part.type == "image") {
        if (msg.role != "user" && msg.role != "tool")
          throw std::invalid_argument("image parts require user/tool role");
        rendered += kImage + kImageTok + kEnd;
      } else {
        rendered += kText + part.text + kEnd;
      }
    }
    if (msg.role == "assistant") rendered += kEos;
  }
  if (!effort_emitted) emit_effort();
  return encode(rendered);
}

}  // namespace umminfer::inkling2
