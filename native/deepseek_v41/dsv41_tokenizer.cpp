// SPDX-License-Identifier: Apache-2.0
#include "dsv41_tokenizer.hpp"
#include "dsv41_unicode.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace umminfer::deepseek_v41 {
namespace {

uint32_t next_cp(std::string_view s, size_t* i) {
  const unsigned char c = static_cast<unsigned char>(s[*i]);
  uint32_t cp = 0;
  int len = 1;
  if (c < 0x80u) {
    cp = c;
  } else if ((c & 0xE0u) == 0xC0u) {
    cp = c & 0x1Fu;
    len = 2;
  } else if ((c & 0xF0u) == 0xE0u) {
    cp = c & 0x0Fu;
    len = 3;
  } else if ((c & 0xF8u) == 0xF0u) {
    cp = c & 0x07u;
    len = 4;
  } else {
    *i += 1;
    return 0xFFFDu;
  }
  if (*i + static_cast<size_t>(len) > s.size()) {
    *i += 1;
    return 0xFFFDu;
  }
  for (int k = 1; k < len; ++k) {
    const unsigned char cc = static_cast<unsigned char>(s[*i + k]);
    if ((cc & 0xC0u) != 0x80u) {
      *i += 1;
      return 0xFFFDu;
    }
    cp = (cp << 6) | (cc & 0x3Fu);
  }
  *i += static_cast<size_t>(len);
  return cp;
}

uint32_t peek_cp(std::string_view s, size_t pos, size_t* next_pos = nullptr) {
  size_t q = pos;
  uint32_t cp = next_cp(s, &q);
  if (next_pos) *next_pos = q;
  return cp;
}

void append_cp(std::string& out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

bool is_cjk_kana(uint32_t cp) {
  return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) ||
         (cp >= 0x30A0u && cp <= 0x30FFu);
}

bool is_ascii_alpha(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]
bool is_ascii_punct_alt1(uint32_t cp) {
  return (cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
         (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu);
}

bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }

bool is_ps(uint32_t cp) {
  return unicode::is_punct(cp) || unicode::is_symbol(cp);
}

bool is_lm(uint32_t cp) {
  return unicode::is_letter(cp) || unicode::is_mark(cp);
}

// Split step A: \p{N}{1,3} (Isolated)
void split_numbers_1_to_3(std::string_view s, std::vector<std::string_view>& out) {
  size_t i = 0;
  size_t gap_start = 0;
  while (i < s.size()) {
    size_t nx = i;
    uint32_t cp = next_cp(s, &nx);
    if (unicode::is_number(cp)) {
      if (i > gap_start) out.push_back(s.substr(gap_start, i - gap_start));
      size_t run_end = nx;
      int cnt = 1;
      while (cnt < 3 && run_end < s.size()) {
        size_t q = run_end;
        if (!unicode::is_number(next_cp(s, &q))) break;
        run_end = q;
        ++cnt;
      }
      out.push_back(s.substr(i, run_end - i));
      i = run_end;
      gap_start = i;
    } else {
      i = nx;
    }
  }
  if (gap_start < s.size()) out.push_back(s.substr(gap_start));
}

// Split step B: [一-龥぀-ゟ゠-ヿ]+ (Isolated)
void split_cjk_kana(std::string_view s, std::vector<std::string_view>& out) {
  size_t i = 0;
  size_t gap_start = 0;
  while (i < s.size()) {
    size_t nx = i;
    uint32_t cp = next_cp(s, &nx);
    if (is_cjk_kana(cp)) {
      if (i > gap_start) out.push_back(s.substr(gap_start, i - gap_start));
      size_t run_end = nx;
      while (run_end < s.size()) {
        size_t q = run_end;
        if (!is_cjk_kana(next_cp(s, &q))) break;
        run_end = q;
      }
      out.push_back(s.substr(i, run_end - i));
      i = run_end;
      gap_start = i;
    } else {
      i = nx;
    }
  }
  if (gap_start < s.size()) out.push_back(s.substr(gap_start));
}

// Split step C (Isolated):
//   [ascii_punct][A-Za-z]+
// | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
// |  ?[\p{P}\p{S}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
void split_main_regex(std::string_view s, std::vector<std::string>& out) {
  size_t i = 0;
  size_t unmatched_start = std::string_view::npos;
  auto flush_unmatched = [&](size_t end) {
    if (unmatched_start != std::string_view::npos) {
      out.emplace_back(s.substr(unmatched_start, end - unmatched_start));
      unmatched_start = std::string_view::npos;
    }
  };

  while (i < s.size()) {
    size_t nx = i;
    const uint32_t cp0 = next_cp(s, &nx);

    // Alt 1: [ascii_punct][A-Za-z]+
    if (is_ascii_punct_alt1(cp0) && nx < s.size()) {
      size_t q = nx;
      if (is_ascii_alpha(peek_cp(s, q))) {
        while (q < s.size()) {
          size_t r = q;
          if (!is_ascii_alpha(next_cp(s, &r))) break;
          q = r;
        }
        flush_unmatched(i);
        out.emplace_back(s.substr(i, q - i));
        i = q;
        continue;
      }
    }

    // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    {
      size_t body = i;
      bool can_lead = false;
      if (is_lm(cp0)) {
        // Greedy optional prefix: if cp0 is \p{M} (not \p{L},\p{P},\p{S},\r,\n),
        // it can match as the optional lead AND still require [\p{L}\p{M}]+
        // after, or match directly as [\p{L}\p{M}]+ (same total span!).
        body = i;
        can_lead = true;
      } else if (!is_crlf(cp0) && !unicode::is_letter(cp0) && !is_ps(cp0)) {
        body = nx;
        can_lead = true;
      }
      if (can_lead && body < s.size()) {
        size_t q = body;
        if (is_lm(next_cp(s, &q))) {
          while (q < s.size()) {
            size_t r = q;
            if (!is_lm(next_cp(s, &r))) break;
            q = r;
          }
          flush_unmatched(i);
          out.emplace_back(s.substr(i, q - i));
          i = q;
          continue;
        }
      }
    }

    // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
    {
      size_t body = (cp0 == ' ') ? nx : i;
      size_t q = body;
      while (q < s.size()) {
        size_t r = q;
        if (!is_ps(next_cp(s, &r))) break;
        q = r;
      }
      if (q > body) {
        while (q < s.size()) {
          size_t r = q;
          if (!is_crlf(next_cp(s, &r))) break;
          q = r;
        }
        flush_unmatched(i);
        out.emplace_back(s.substr(i, q - i));
        i = q;
        continue;
      }
    }

    // Alts 4, 5, 6: whitespace runs
    if (unicode::is_whitespace(cp0)) {
      size_t run_end = nx;
      size_t last_crlf_end = is_crlf(cp0) ? nx : 0;
      int run_cps = 1;
      while (run_end < s.size()) {
        size_t r = run_end;
        uint32_t c = next_cp(s, &r);
        if (!unicode::is_whitespace(c)) break;
        if (is_crlf(c)) last_crlf_end = r;
        run_end = r;
        ++run_cps;
      }

      // Alt 4: \s*[\r\n]+ (greedy to last CR/LF inside whitespace run)
      if (last_crlf_end > 0) {
        flush_unmatched(i);
        out.emplace_back(s.substr(i, last_crlf_end - i));
        i = last_crlf_end;
        continue;
      }

      // Alt 5: \s+(?!\S)
      if (run_end == s.size()) {
        flush_unmatched(i);
        out.emplace_back(s.substr(i, run_end - i));
        i = run_end;
        continue;
      }
      if (run_cps >= 2) {
        // Backtrack by 1 codepoint so the trailing space stays available for next token.
        size_t walk = i;
        size_t prev = i;
        while (walk < run_end) {
          prev = walk;
          next_cp(s, &walk);
        }
        flush_unmatched(i);
        out.emplace_back(s.substr(i, prev - i));
        i = prev;
        continue;
      }

      // Alt 6: \s+
      flush_unmatched(i);
      out.emplace_back(s.substr(i, run_end - i));
      i = run_end;
      continue;
    }

    // Unmatched codepoint: accumulate gap verbatim (Isolated behavior).
    if (unmatched_start == std::string_view::npos) unmatched_start = i;
    i = nx;
  }
  flush_unmatched(s.size());
}

// ---- Python-compatible JSON dumping (matches json.dumps(..., ensure_ascii=False)) ----

void write_json_string(std::string& out, std::string_view s) {
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

void write_python_json(std::string& out, const nlohmann::ordered_json& j) {
  if (j.is_null()) {
    out += "null";
  } else if (j.is_boolean()) {
    out += j.get<bool>() ? "true" : "false";
  } else if (j.is_number_integer()) {
    out += std::to_string(j.get<int64_t>());
  } else if (j.is_number_unsigned()) {
    out += std::to_string(j.get<uint64_t>());
  } else if (j.is_number_float()) {
    out += j.dump();
  } else if (j.is_string()) {
    write_json_string(out, j.get_ref<const std::string&>());
  } else if (j.is_array()) {
    out.push_back('[');
    for (size_t i = 0; i < j.size(); ++i) {
      if (i > 0) out += ", ";
      write_python_json(out, j[i]);
    }
    out.push_back(']');
  } else if (j.is_object()) {
    out.push_back('{');
    bool first = true;
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (!first) out += ", ";
      first = false;
      write_json_string(out, it.key());
      out += ": ";
      write_python_json(out, it.value());
    }
    out.push_back('}');
  }
}

std::pair<std::string, std::string> split_qualified_name(
    const std::string& raw_name, const std::string& explicit_ns) {
  std::string ns = explicit_ns;
  std::string name = raw_name;
  const size_t sep = name.find("::");
  if (sep != std::string::npos) {
    std::string prefix = name.substr(0, sep);
    std::string bare = name.substr(sep + 2);
    if (!ns.empty() && ns != prefix) {
      throw std::invalid_argument("Conflicting tool namespaces: " + ns +
                                  " != " + prefix);
    }
    ns = std::move(prefix);
    name = std::move(bare);
  }
  if (name.find("::") != std::string::npos) {
    throw std::invalid_argument("Tool name must not contain '::': " + name);
  }
  if (!ns.empty() && ns.find("::") != std::string::npos) {
    throw std::invalid_argument("Tool namespace must not contain '::': " + ns);
  }
  return {ns, name};
}

std::string qualified_tool_name(const std::string& raw_name,
                                const std::string& explicit_ns) {
  auto [ns, name] = split_qualified_name(raw_name, explicit_ns);
  return ns.empty() ? name : (ns + "::" + name);
}

std::string join_with(const std::vector<std::string>& parts,
                      std::string_view sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out.append(sep);
    out.append(parts[i]);
  }
  return out;
}

std::string render_tools_section(const std::vector<Dsv41ToolDef>& tools) {
  std::vector<std::string> schemas;
  schemas.reserve(tools.size());
  for (const auto& t : tools) {
    nlohmann::ordered_json d = nlohmann::ordered_json::object();
    d["name"] = qualified_tool_name(t.name, t.ns_name);
    if (!t.ns_desc.empty()) {
      d["description"] = t.ns_desc + "\n" + t.description;
    } else if (!t.description.empty()) {
      d["description"] = t.description;
    }
    if (!t.parameters.is_null()) {
      d["parameters"] = t.parameters;
    }
    if (t.extra_fields.is_object()) {
      for (auto it = t.extra_fields.begin(); it != t.extra_fields.end(); ++it) {
        if (it.key() == "namespace" || it.key() == "name" ||
            it.key() == "description" || it.key() == "parameters") {
          continue;
        }
        d[it.key()] = it.value();
      }
    }
    schemas.push_back(dsv41_to_json(d));
  }

  std::string out =
      "## Tools\n\n"
      "You have access to a set of tools to help answer the user's question. "
      "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the "
      "following:\n\n"
      "<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
      "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
      "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
      "...\n"
      "</｜DSML｜ invoke>\n"
      "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
      "...\n"
      "</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>\n\n"
      "String parameters should be specified as is and set `string=\"true\"`. "
      "For all other types (numbers, booleans, arrays, objects), pass the "
      "value in JSON format and set `string=\"false\"`.\n\n"
      "If thinking_mode is enabled (triggered by <think>), you MUST output "
      "your complete reasoning inside <think>...</think> BEFORE any tool calls "
      "or final response.\n\n"
      "Otherwise, output directly after </think> with tool calls or final "
      "response.\n\n"
      "### Available Tool Schemas\n\n";
  out += join_with(schemas, "\n");
  out +=
      "\n\nYou MUST strictly follow the above defined tool name and parameter "
      "schemas to invoke tool calls.\n";
  return out;
}

std::string joined_text_blocks(const std::vector<Dsv41ContentBlock>& blocks) {
  std::vector<std::string> parts;
  for (const auto& b : blocks) {
    if (b.type == "text") {
      if (b.text.find(kImgPlaceholder) != std::string::npos) {
        throw std::invalid_argument(
            "Text block contains image placeholder <｜deepseek_image｜>");
      }
      parts.push_back(b.text);
    } else if (b.type == "image" || b.type == "image_url") {
      parts.emplace_back(kImgPlaceholder);
    }
  }
  return join_with(parts, "\n\n");
}

}  // namespace

std::string dsv41_to_json(const nlohmann::ordered_json& j) {
  std::string out;
  write_python_json(out, j);
  return out;
}

std::vector<std::string> Dsv41Tokenizer::pretokenize(std::string_view text) {
  std::vector<std::string_view> step1;
  split_numbers_1_to_3(text, step1);

  std::vector<std::string_view> step2;
  step2.reserve(step1.size());
  for (std::string_view p : step1) split_cjk_kana(p, step2);

  std::vector<std::string> step3;
  step3.reserve(step2.size() * 2);
  for (std::string_view p : step2) split_main_regex(p, step3);
  return step3;
}

Dsv41Tokenizer::Dsv41Tokenizer(const std::string& model_dir_or_json) {
  namespace fs = std::filesystem;
  std::string path = model_dir_or_json;
  if (fs::is_directory(path)) {
    path += "/tokenizer.json";
  }
  load_tokenizer_json(path);
  build_added_matcher();
}

void Dsv41Tokenizer::load_tokenizer_json(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::invalid_argument("cannot open tokenizer.json: " + path);
  nlohmann::json tj = nlohmann::json::parse(f);

  const auto& model = tj.at("model");
  const auto& vocab = model.at("vocab");

  int32_t max_id = -1;
  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    max_id = std::max(max_id, it.value().get<int32_t>());
  }
  if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
    for (const auto& at : tj["added_tokens"]) {
      max_id = std::max(max_id, at.at("id").get<int32_t>());
    }
  }

  const size_t vsz = static_cast<size_t>(max_id + 1);
  id_to_token_.resize(vsz);
  is_special_.assign(vsz, 0);
  is_added_.assign(vsz, 0);
  token_to_id_.reserve(vsz + vsz / 4);

  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    const int32_t id = it.value().get<int32_t>();
    token_to_id_.emplace(it.key(), id);
    id_to_token_[static_cast<size_t>(id)] = it.key();
  }
  if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
    for (const auto& at : tj["added_tokens"]) {
      const int32_t id = at.at("id").get<int32_t>();
      const std::string content = at.at("content").get<std::string>();
      const bool sp = at.value("special", false);
      token_to_id_[content] = id;
      id_to_token_[static_cast<size_t>(id)] = content;
      is_special_[static_cast<size_t>(id)] = sp ? 1 : 0;
      is_added_[static_cast<size_t>(id)] = 1;
      added_entries_.push_back({content, id});
    }
  }

  // Load BPE merges into uint64_t-keyed hash table for O(1) integer-ID merging.
  const auto& merges = model.at("merges");
  merges_.reserve(merges.size() + merges.size() / 4);
  int32_t rank = 0;
  for (const auto& m : merges) {
    std::string a, b;
    if (m.is_string()) {
      const std::string& ms = m.get_ref<const std::string&>();
      const size_t sp = ms.find(' ');
      if (sp == std::string::npos) continue;
      a = ms.substr(0, sp);
      b = ms.substr(sp + 1);
    } else if (m.is_array() && m.size() == 2) {
      a = m[0].get<std::string>();
      b = m[1].get<std::string>();
    } else {
      continue;
    }
    auto ita = token_to_id_.find(a);
    auto itb = token_to_id_.find(b);
    auto itab = token_to_id_.find(a + b);
    if (ita != token_to_id_.end() && itb != token_to_id_.end() &&
        itab != token_to_id_.end()) {
      const uint64_t key =
          (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
          static_cast<uint32_t>(itb->second);
      merges_.emplace(key, MergeResult{rank, itab->second});
    }
    ++rank;
  }

  // GPT-2 ByteLevel byte <-> unicode tables.
  std::vector<int> bs;
  for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
  for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
  for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  }
  std::fill_n(byte_to_token_id_, 256, -1);
  for (size_t i = 0; i < bs.size(); ++i) {
    const uint8_t b = static_cast<uint8_t>(bs[i]);
    const uint32_t cp = static_cast<uint32_t>(cs[i]);
    unicode_to_byte_.emplace(cp, b);
    std::string sym;
    append_cp(sym, cp);
    auto it = token_to_id_.find(sym);
    if (it != token_to_id_.end()) {
      byte_to_token_id_[b] = it->second;
    }
  }

  auto lookup_opt = [&](const char* lit, int32_t def) -> int32_t {
    auto it = token_to_id_.find(lit);
    return it == token_to_id_.end() ? def : it->second;
  };
  bos_id_ = lookup_opt("<｜begin▁of▁sentence｜>", kBosTokenId);
  eos_id_ = lookup_opt("<｜end▁of▁sentence｜>", kEosTokenId);
  pad_id_ = lookup_opt("<｜▁pad▁｜>", kPadTokenId);
  image_token_id_ = lookup_opt(kImgPlaceholder, kImageTokenId);
}

void Dsv41Tokenizer::build_added_matcher() {
  trie_.clear();
  trie_.emplace_back();
  std::fill_n(first_byte_mask_, 256, false);

  for (const auto& entry : added_entries_) {
    if (entry.literal.empty()) continue;
    first_byte_mask_[static_cast<uint8_t>(entry.literal[0])] = true;
    int node = 0;
    for (unsigned char ch : entry.literal) {
      auto it = trie_[static_cast<size_t>(node)].next.find(ch);
      if (it == trie_[static_cast<size_t>(node)].next.end()) {
        int next_idx = static_cast<int>(trie_.size());
        trie_[static_cast<size_t>(node)].next.emplace(ch, next_idx);
        trie_.emplace_back();
        node = next_idx;
      } else {
        node = it->second;
      }
    }
    if (static_cast<int>(entry.literal.size()) >
        trie_[static_cast<size_t>(node)].match_len) {
      trie_[static_cast<size_t>(node)].match_id = entry.id;
      trie_[static_cast<size_t>(node)].match_len =
          static_cast<int>(entry.literal.size());
    }
  }
}

void Dsv41Tokenizer::bpe_piece(std::string_view piece,
                               std::vector<int32_t>& out) const {
  if (piece.empty()) return;
  std::vector<int32_t> syms;
  syms.reserve(piece.size());
  for (unsigned char b : piece) {
    const int32_t id = byte_to_token_id_[b];
    if (id < 0) {
      throw std::runtime_error("missing byte token in BPE vocab");
    }
    syms.push_back(id);
  }
  while (syms.size() >= 2) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    int32_t best_merged = -1;
    size_t best_pos = 0;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      const uint64_t key =
          (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
          static_cast<uint32_t>(syms[i + 1]);
      auto it = merges_.find(key);
      if (it != merges_.end() && it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_merged = it->second.merged_id;
        best_pos = i;
      }
    }
    if (best_merged < 0) break;
    // Merge all non-overlapping occurrences of the winning pair left-to-right
    // (matches HuggingFace BPE word merge semantics).
    const int32_t left_id = syms[best_pos];
    const int32_t right_id = syms[best_pos + 1];
    size_t w = 0;
    size_t r = 0;
    while (r < syms.size()) {
      if (r + 1 < syms.size() && syms[r] == left_id &&
          syms[r + 1] == right_id) {
        syms[w++] = best_merged;
        r += 2;
      } else {
        syms[w++] = syms[r++];
      }
    }
    syms.resize(w);
  }
  out.insert(out.end(), syms.begin(), syms.end());
}

void Dsv41Tokenizer::encode_normal_segment(std::string_view seg,
                                           std::vector<int32_t>& out) const {
  if (seg.empty()) return;
  for (const std::string& piece : pretokenize(seg)) {
    bpe_piece(piece, out);
  }
}

std::vector<int32_t> Dsv41Tokenizer::encode(std::string_view text,
                                            bool match_added_tokens) const {
  std::vector<int32_t> ids;
  ids.reserve(text.size() / 3 + 8);
  if (!match_added_tokens) {
    encode_normal_segment(text, ids);
    return ids;
  }
  size_t seg_start = 0;
  size_t i = 0;
  while (i < text.size()) {
    const uint8_t b = static_cast<uint8_t>(text[i]);
    if (first_byte_mask_[b]) {
      // Longest match starting at position i (LeftmostLongest).
      int node = 0;
      int best_id = -1;
      size_t best_len = 0;
      for (size_t j = i; j < text.size(); ++j) {
        auto it =
            trie_[static_cast<size_t>(node)].next.find(static_cast<uint8_t>(text[j]));
        if (it == trie_[static_cast<size_t>(node)].next.end()) break;
        node = it->second;
        if (trie_[static_cast<size_t>(node)].match_id >= 0) {
          best_id = trie_[static_cast<size_t>(node)].match_id;
          best_len = static_cast<size_t>(trie_[static_cast<size_t>(node)].match_len);
        }
      }
      if (best_id >= 0) {
        if (i > seg_start) {
          encode_normal_segment(text.substr(seg_start, i - seg_start), ids);
        }
        ids.push_back(best_id);
        i += best_len;
        seg_start = i;
        continue;
      }
    }
    ++i;
  }
  if (seg_start < text.size()) {
    encode_normal_segment(text.substr(seg_start), ids);
  }
  return ids;
}

std::string Dsv41Tokenizer::decode_one(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
  if (skip_special && is_special_[static_cast<size_t>(id)]) return {};
  const std::string& tok = id_to_token_[static_cast<size_t>(id)];
  if (is_added_[static_cast<size_t>(id)]) return tok;
  std::string bytes;
  bytes.reserve(tok.size());
  size_t i = 0;
  while (i < tok.size()) {
    const uint32_t cp = next_cp(tok, &i);
    auto it = unicode_to_byte_.find(cp);
    if (it != unicode_to_byte_.end()) {
      bytes.push_back(static_cast<char>(it->second));
    } else {
      append_cp(bytes, cp);
    }
  }
  return bytes;
}

std::string Dsv41Tokenizer::decode(const std::vector<int32_t>& ids,
                                   bool skip_special) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (int32_t id : ids) {
    out += decode_one(id, skip_special);
  }
  return out;
}

int32_t Dsv41Tokenizer::token_to_id(std::string_view token) const {
  auto it = token_to_id_.find(std::string(token));
  return it == token_to_id_.end() ? -1 : it->second;
}

const std::string& Dsv41Tokenizer::id_to_token(int32_t id) const {
  return id_to_token_.at(static_cast<size_t>(id));
}

bool Dsv41Tokenizer::is_special(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
  return is_special_[static_cast<size_t>(id)] != 0;
}

std::vector<int32_t> Dsv41Tokenizer::expand_image_placeholders(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int>& image_span_lengths,
    std::vector<size_t>* out_image_start_offsets) {
  size_t placeholders = 0;
  for (int32_t id : prompt_ids) {
    if (id == kImageTokenId) ++placeholders;
  }
  if (placeholders != image_span_lengths.size()) {
    throw std::invalid_argument(
        "expand_image_placeholders: placeholder count mismatch");
  }
  std::vector<int32_t> expanded;
  size_t total = prompt_ids.size();
  for (int len : image_span_lengths) total += static_cast<size_t>(len);
  expanded.reserve(total);
  if (out_image_start_offsets) out_image_start_offsets->clear();

  size_t img_idx = 0;
  for (int32_t id : prompt_ids) {
    if (id != kImageTokenId) {
      expanded.push_back(id);
    } else {
      if (out_image_start_offsets) {
        out_image_start_offsets->push_back(expanded.size());
      }
      const int span_len = image_span_lengths[img_idx++];
      expanded.insert(expanded.end(), static_cast<size_t>(span_len),
                      kImageTokenId);
    }
  }
  return expanded;
}

// ---- Exact DeepSeek-V4.1-Flash-1214 Chat Template ---------------------------

std::string Dsv41Tokenizer::render_chat_string(
    const std::vector<Dsv41ChatMessage>& raw_messages,
    const Dsv41ChatOptions& opts) {
  // Resolve thinking_mode and numeric reasoning budget per 1214 chat_template.jinja.
  ThinkingMode mode;
  if (opts.thinking_mode.has_value()) {
    mode = *opts.thinking_mode;
  } else {
    mode = (opts.reasoning_effort == "none") ? ThinkingMode::Chat
                                             : ThinkingMode::Thinking;
  }
  const bool thinking = (mode == ThinkingMode::Thinking);

  int budget = 75;
  if (opts.reasoning_budget > 0) {
    if (opts.reasoning_budget < 1 || opts.reasoning_budget > 100) {
      throw std::invalid_argument("reasoning_budget must be in [1, 100]");
    }
    budget = opts.reasoning_budget;
  } else {
    static const std::unordered_map<std::string, int> kEffortMap = {
        {"none", 75}, {"minimal", 50}, {"low", 50},  {"medium", 75},
        {"high", 75}, {"xhigh", 75},   {"max", 100},
    };
    auto it = kEffortMap.find(opts.reasoning_effort);
    if (it == kEffortMap.end()) {
      throw std::invalid_argument("Invalid reasoning_effort: " +
                                  opts.reasoning_effort);
    }
    budget = it->second;
  }

  // 1. Validate & merge tool messages and consecutive user turns.
  std::vector<Dsv41ChatMessage> merged;
  for (const auto& orig : raw_messages) {
    if (orig.content_blocks.empty() &&
        orig.content.find(kImgPlaceholder) != std::string::npos) {
      throw std::invalid_argument(
          "Message content contains <｜deepseek_image｜>; use image content blocks");
    }
    if (orig.reasoning_content.find(kImgPlaceholder) != std::string::npos) {
      throw std::invalid_argument(
          "reasoning_content contains <｜deepseek_image｜>");
    }

    if (orig.role == "tool") {
      Dsv41ContentBlock tb;
      tb.type = "tool_result";
      tb.tool_use_id = orig.tool_call_id;
      if (!orig.content_blocks.empty()) {
        tb.nested_blocks = orig.content_blocks;
      } else {
        tb.text = orig.content;
      }
      if (!merged.empty() && merged.back().role == "user") {
        merged.back().content_blocks.push_back(std::move(tb));
      } else {
        Dsv41ChatMessage u;
        u.role = "user";
        u.content_blocks.push_back(std::move(tb));
        merged.push_back(std::move(u));
      }
    } else if (orig.role == "user") {
      std::vector<Dsv41ContentBlock> blocks = orig.content_blocks;
      if (blocks.empty()) {
        Dsv41ContentBlock b;
        b.type = "text";
        b.text = orig.content;
        blocks.push_back(std::move(b));
      }
      if (!merged.empty() && merged.back().role == "user" &&
          !merged.back().task.has_value()) {
        auto& dst = merged.back().content_blocks;
        dst.insert(dst.end(), std::make_move_iterator(blocks.begin()),
                   std::make_move_iterator(blocks.end()));
      } else {
        Dsv41ChatMessage m = orig;
        m.content_blocks = std::move(blocks);
        merged.push_back(std::move(m));
      }
    } else {
      merged.push_back(orig);
    }
  }

  // Attach top-level tools to leading system message or prepend empty system message.
  if (!opts.tools.empty()) {
    if (!merged.empty() && merged[0].role == "system") {
      if (merged[0].tools.empty()) merged[0].tools = opts.tools;
    } else {
      Dsv41ChatMessage sys;
      sys.role = "system";
      sys.tools = opts.tools;
      merged.insert(merged.begin(), std::move(sys));
    }
  }

  // 2. Reorder tool_result blocks to match preceding assistant tool_calls order.
  std::vector<std::string> last_tc_ids;
  for (auto& m : merged) {
    if (m.role == "assistant" && !m.tool_calls.empty()) {
      last_tc_ids.clear();
      for (const auto& tc : m.tool_calls) last_tc_ids.push_back(tc.id);
    } else if (m.role == "user" && !m.content_blocks.empty()) {
      std::vector<std::pair<int, Dsv41ContentBlock>> tblocks;
      for (const auto& b : m.content_blocks) {
        if (b.type == "tool_result") {
          int order = 0;
          for (size_t k = 0; k < last_tc_ids.size(); ++k) {
            if (!last_tc_ids[k].empty() && last_tc_ids[k] == b.tool_use_id) {
              order = static_cast<int>(k);
            }
          }
          tblocks.emplace_back(order, b);
        }
      }
      if (tblocks.size() > 1) {
        std::stable_sort(tblocks.begin(), tblocks.end(),
                         [](const auto& a, const auto& b) {
                           return a.first < b.first;
                         });
        size_t ti = 0;
        for (auto& b : m.content_blocks) {
          if (b.type == "tool_result") b = std::move(tblocks[ti++].second);
        }
      }
    }
  }

  // Compute last_user and has_tools (tools anywhere disable drop_thinking).
  int last_user = -1;
  bool has_tools = false;
  for (size_t idx = 0; idx < merged.size(); ++idx) {
    const auto& m = merged[idx];
    bool starts_turn = (m.role == "system" && idx > 0);
    if (m.role == "user") {
      bool found = m.content_blocks.empty();
      for (const auto& b : m.content_blocks) {
        if (b.type == "text" || b.type == "image" || b.type == "image_url") {
          found = true;
        }
      }
      starts_turn = found;
    }
    if (starts_turn) last_user = static_cast<int>(idx);
    if (!m.tools.empty()) has_tools = true;
  }
  const bool effective_drop = opts.drop_thinking && !has_tools;

  // 3. Render messages.
  std::string out = "<｜begin▁of▁sentence｜>";
  for (size_t idx = 0; idx < merged.size(); ++idx) {
    const auto& m = merged[idx];
    const bool is_last = (idx + 1 == merged.size());

    std::string content_str = m.content;
    if (m.role != "user" && !m.content_blocks.empty()) {
      content_str = joined_text_blocks(m.content_blocks);
    }

    if (idx == 0) {
      if (thinking || m.role == "system") out += "<｜System｜>";
      if (thinking) {
        out += "Reasoning Effort: " + std::to_string(budget) +
               " (range 1-100, the higher the value, the more thorough the "
               "reasoning)\n\n";
      }
    }

    if (m.role == "system") {
      if (idx > 0) out += "<｜System｜>";
      out += content_str;
      if (!m.tools.empty()) {
        out += "\n\n" + render_tools_section(m.tools);
      }
      if (m.response_format.has_value()) {
        out +=
            "\n\n## Response Format:\n\nYou MUST strictly adhere to the "
            "following schema to reply:\n" +
            dsv41_to_json(*m.response_format);
      }
    } else if (m.role == "user") {
      out += "<｜User｜>";
      std::vector<std::string> parts;
      for (const auto& b : m.content_blocks) {
        if (b.type == "text") {
          if (b.text.find(kImgPlaceholder) != std::string::npos) {
            throw std::invalid_argument(
                "Text block contains image placeholder <｜deepseek_image｜>");
          }
          parts.push_back(b.text);
        } else if (b.type == "image" || b.type == "image_url") {
          parts.emplace_back(kImgPlaceholder);
        } else if (b.type == "tool_result") {
          std::string tc = b.text;
          if (!b.nested_blocks.empty()) {
            std::vector<std::string> sub;
            for (const auto& s : b.nested_blocks) {
              if (s.type == "text") {
                if (s.text.find(kImgPlaceholder) != std::string::npos) {
                  throw std::invalid_argument(
                      "Text block contains image placeholder");
                }
                sub.push_back(s.text);
              } else if (s.type == "image" || s.type == "image_url") {
                sub.emplace_back(kImgPlaceholder);
              } else {
                sub.push_back("[Unsupported " + s.type + "]");
              }
            }
            tc = join_with(sub, "\n\n");
          }
          parts.push_back("<tool_result>" + tc + "</tool_result>");
        } else {
          parts.push_back("[Unsupported " + b.type + "]");
        }
      }
      out += join_with(parts, "\n\n");
    } else if (m.role == "latest_reminder") {
      out += "<｜latest_reminder｜>" + content_str;
    } else if (m.role == "assistant") {
      const bool prev_has_task =
          (idx > 0 && merged[idx - 1].task.has_value());
      if (thinking && !prev_has_task &&
          (!effective_drop || static_cast<int>(idx) > last_user)) {
        out += m.reasoning_content + "</think>";
      }
      out += content_str;
      if (!m.tool_calls.empty()) {
        std::vector<std::string> invokes;
        invokes.reserve(m.tool_calls.size());
        for (const auto& tc : m.tool_calls) {
          nlohmann::ordered_json args = tc.arguments;
          if (args.is_string()) {
            throw std::invalid_argument(
                "Tool call arguments must be a dict, not a JSON string");
          }
          if (!args.is_object()) {
            nlohmann::ordered_json wrap = nlohmann::ordered_json::object();
            wrap["arguments"] = args;
            args = std::move(wrap);
          }
          std::vector<std::string> params;
          for (auto it = args.begin(); it != args.end(); ++it) {
            const bool is_str = it.value().is_string();
            const std::string val =
                is_str ? it.value().get<std::string>() : dsv41_to_json(it.value());
            params.push_back(std::string("<") + kDsmlMarker +
                             " parameter name=\"" + it.key() + "\" string=\"" +
                             (is_str ? "true" : "false") + "\">" + val + "</" +
                             kDsmlMarker + " parameter>");
          }
          const std::string qname = qualified_tool_name(tc.name, tc.ns);
          invokes.push_back(std::string("<") + kDsmlMarker +
                            " invoke name=\"" + qname + "\">\n" +
                            join_with(params, "\n") + "\n</" + kDsmlMarker +
                            " invoke>");
        }
        out += std::string("\n\n<") + kDsmlMarker + " calls>\n" +
               join_with(invokes, "\n") + "\n</" + kDsmlMarker + " calls>";
      }
      if (!m.wo_eos) out += "<｜end▁of▁sentence｜>";
    } else {
      throw std::invalid_argument("Unknown role: " + m.role);
    }

    // Transition tokens.
    const bool next_is_asst_or_rem =
        !is_last && (merged[idx + 1].role == "assistant" ||
                     merged[idx + 1].role == "latest_reminder");
    if (is_last || next_is_asst_or_rem) {
      if (m.task.has_value()) {
        static const std::unordered_map<std::string, std::string> kTaskTokens = {
            {"action", "<｜action｜>"},
            {"query", "<｜query｜>"},
            {"authority", "<｜authority｜>"},
            {"domain", "<｜domain｜>"},
            {"title", "<｜title｜>"},
            {"read_url", "<｜read_url｜>"},
        };
        auto it = kTaskTokens.find(*m.task);
        if (it == kTaskTokens.end()) {
          throw std::invalid_argument("Invalid task: " + *m.task);
        }
        if (*m.task == "action") {
          out += "<｜Assistant｜>";
          out += (thinking ? "<think>" : "</think>");
        }
        out += it->second;
      } else if ((m.role == "user" || (m.role == "system" && idx > 0)) &&
                 (opts.add_generation_prompt || !is_last)) {
        out += "<｜Assistant｜>";
        const bool open_think =
            thinking && (!effective_drop || static_cast<int>(idx) >= last_user);
        out += (open_think ? "<think>" : "</think>");
      }
    }
  }
  return out;
}

std::vector<int32_t> Dsv41Tokenizer::render_chat(
    const std::vector<Dsv41ChatMessage>& messages,
    const Dsv41ChatOptions& opts) const {
  return encode(render_chat_string(messages, opts));
}

// ---- Streaming reasoning & parallel DSML tool-call parser -------------------

Dsv41StreamParser::Dsv41StreamParser(ThinkingMode mode) { reset(mode); }

void Dsv41StreamParser::reset(ThinkingMode mode) {
  mode_ = mode;
  state_ = (mode == ThinkingMode::Thinking) ? State::InThinking : State::InContent;
  pending_.clear();
  parsed_ = Dsv41ParsedCompletion{};
}

size_t Dsv41StreamParser::longest_suffix_prefix_match(std::string_view buf,
                                                      std::string_view marker) {
  const size_t max_len = std::min(buf.size(), marker.size() - 1);
  for (size_t len = max_len; len > 0; --len) {
    if (buf.compare(buf.size() - len, len, marker.data(), len) == 0) {
      return len;
    }
  }
  return 0;
}

void Dsv41StreamParser::parse_dsml_calls_block(
    std::string_view block, std::vector<Dsv41ToolCall>& out_calls) {
  const std::string invoke_open = std::string("<") + kDsmlMarker + " invoke";
  const std::string invoke_close = std::string("</") + kDsmlMarker + " invoke>";
  const std::string param_open = std::string("<") + kDsmlMarker + " parameter";
  const std::string param_close =
      std::string("</") + kDsmlMarker + " parameter>";

  size_t pos = 0;
  while (pos < block.size()) {
    const size_t inv_pos = block.find(invoke_open, pos);
    if (inv_pos == std::string_view::npos) break;
    const size_t hdr_start = inv_pos + invoke_open.size();
    const size_t inv_end = block.find(invoke_close, hdr_start);
    if (inv_end == std::string_view::npos) {
      parsed_.valid_format = false;
      parsed_.error = "unterminated DSML invoke block";
      return;
    }

    const size_t name_key = block.find("name=\"", hdr_start);
    if (name_key == std::string_view::npos || name_key >= inv_end) {
      parsed_.valid_format = false;
      parsed_.error = "missing invoke name attribute";
      return;
    }
    const size_t name_val_start = name_key + 6;
    const size_t name_val_end = block.find('"', name_val_start);
    if (name_val_end == std::string_view::npos || name_val_end >= inv_end) {
      parsed_.valid_format = false;
      parsed_.error = "unterminated invoke name";
      return;
    }
    const std::string raw_name(
        block.substr(name_val_start, name_val_end - name_val_start));
    const size_t body_gt = block.find('>', name_val_end);
    if (body_gt == std::string_view::npos || body_gt >= inv_end) {
      parsed_.valid_format = false;
      parsed_.error = "missing '>' in invoke header";
      return;
    }

    auto [ns, bare_name] = split_qualified_name(raw_name, "");
    Dsv41ToolCall tc;
    tc.name = std::move(bare_name);
    tc.ns = std::move(ns);
    tc.arguments = nlohmann::ordered_json::object();

    std::vector<std::string> json_pairs;
    size_t p = body_gt + 1;
    while (p < inv_end) {
      const size_t p_pos = block.find(param_open, p);
      if (p_pos == std::string_view::npos || p_pos >= inv_end) break;
      const size_t p_hdr = p_pos + param_open.size();
      const size_t p_end = block.find(param_close, p_hdr);
      if (p_end == std::string_view::npos || p_end > inv_end) {
        parsed_.valid_format = false;
        parsed_.error = "unterminated DSML parameter";
        return;
      }

      const size_t nk = block.find("name=\"", p_hdr);
      const size_t sk = block.find("string=\"", p_hdr);
      const size_t gt = block.find('>', p_hdr);
      if (nk == std::string_view::npos || sk == std::string_view::npos ||
          gt == std::string_view::npos || gt >= p_end) {
        parsed_.valid_format = false;
        parsed_.error = "malformed DSML parameter attributes";
        return;
      }
      const size_t n_start = nk + 6;
      const size_t n_end = block.find('"', n_start);
      const size_t s_start = sk + 8;
      const size_t s_end = block.find('"', s_start);
      if (n_end == std::string_view::npos || s_end == std::string_view::npos ||
          n_end >= gt || s_end >= gt) {
        parsed_.valid_format = false;
        parsed_.error = "malformed DSML parameter quote";
        return;
      }
      const std::string pname(block.substr(n_start, n_end - n_start));
      const std::string_view sflag = block.substr(s_start, s_end - s_start);
      const bool is_str = (sflag == "true");
      const std::string pval(block.substr(gt + 1, p_end - (gt + 1)));

      std::string key_json;
      write_json_string(key_json, pname);
      if (is_str) {
        tc.arguments[pname] = pval;
        std::string val_json;
        write_json_string(val_json, pval);
        json_pairs.push_back(key_json + ": " + val_json);
      } else {
        try {
          tc.arguments[pname] = nlohmann::ordered_json::parse(pval);
        } catch (...) {
          tc.arguments[pname] = pval;
        }
        json_pairs.push_back(key_json + ": " + pval);
      }
      p = p_end + param_close.size();
    }

    tc.arguments_json = "{" + join_with(json_pairs, ", ") + "}";
    out_calls.push_back(std::move(tc));
    pos = inv_end + invoke_close.size();
  }
}

Dsv41StreamDelta Dsv41StreamParser::feed_text(std::string_view chunk) {
  Dsv41StreamDelta delta;
  if (state_ == State::Done || chunk.empty()) return delta;

  static const std::string kThinkEnd = "</think>";
  static const std::string kEos = "<｜end▁of▁sentence｜>";
  static const std::string kCallsOpenNl =
      std::string("\n\n<") + kDsmlMarker + " calls>";
  static const std::string kCallsOpenBare =
      std::string("<") + kDsmlMarker + " calls>";
  static const std::string kCallsClose =
      std::string("</") + kDsmlMarker + " calls>";

  pending_.append(chunk);

  bool progress = true;
  while (progress && state_ != State::Done) {
    progress = false;

    if (state_ == State::InThinking) {
      const size_t te = pending_.find(kThinkEnd);
      if (te != std::string::npos) {
        if (te > 0) {
          delta.reasoning_delta.append(pending_, 0, te);
          parsed_.reasoning_content.append(pending_, 0, te);
        }
        pending_.erase(0, te + kThinkEnd.size());
        state_ = State::InContent;
        delta.finished_thinking = true;
        progress = true;
      } else {
        const size_t keep = longest_suffix_prefix_match(pending_, kThinkEnd);
        const size_t emit = pending_.size() - keep;
        if (emit > 0) {
          delta.reasoning_delta.append(pending_, 0, emit);
          parsed_.reasoning_content.append(pending_, 0, emit);
          pending_.erase(0, emit);
        }
      }
    } else if (state_ == State::InContent) {
      const size_t p_nl = pending_.find(kCallsOpenNl);
      const size_t p_bare = pending_.find(kCallsOpenBare);
      const size_t p_eos = pending_.find(kEos);

      // Prefer "\n\n<｜DSML｜ calls>" if it starts before or at p_bare.
      size_t calls_pos = std::string::npos;
      size_t calls_len = 0;
      if (p_nl != std::string::npos &&
          (p_bare == std::string::npos || p_nl <= p_bare)) {
        calls_pos = p_nl;
        calls_len = kCallsOpenNl.size();
      } else if (p_bare != std::string::npos) {
        calls_pos = p_bare;
        calls_len = kCallsOpenBare.size();
      }

      if (p_eos != std::string::npos &&
          (calls_pos == std::string::npos || p_eos < calls_pos)) {
        if (p_eos > 0) {
          delta.content_delta.append(pending_, 0, p_eos);
          parsed_.content.append(pending_, 0, p_eos);
        }
        pending_.erase(0, p_eos + kEos.size());
        state_ = State::Done;
        delta.finished = true;
        break;
      }
      if (calls_pos != std::string::npos) {
        if (calls_pos > 0) {
          delta.content_delta.append(pending_, 0, calls_pos);
          parsed_.content.append(pending_, 0, calls_pos);
        }
        pending_.erase(0, calls_pos + calls_len);
        state_ = State::InToolCalls;
        progress = true;
      } else {
        size_t keep = longest_suffix_prefix_match(pending_, kCallsOpenNl);
        keep = std::max(keep,
                        longest_suffix_prefix_match(pending_, kCallsOpenBare));
        keep = std::max(keep, longest_suffix_prefix_match(pending_, kEos));
        const size_t emit = pending_.size() - keep;
        if (emit > 0) {
          delta.content_delta.append(pending_, 0, emit);
          parsed_.content.append(pending_, 0, emit);
          pending_.erase(0, emit);
        }
      }
    } else if (state_ == State::InToolCalls) {
      const size_t close_pos = pending_.find(kCallsClose);
      if (close_pos != std::string::npos) {
        std::vector<Dsv41ToolCall> calls;
        parse_dsml_calls_block(
            std::string_view(pending_.data(), close_pos), calls);
        for (auto& c : calls) {
          parsed_.tool_calls.push_back(c);
          delta.completed_tool_calls.push_back(std::move(c));
        }
        pending_.erase(0, close_pos + kCallsClose.size());
        // Strip optional trailing EOS.
        const size_t eos_pos = pending_.find(kEos);
        if (eos_pos != std::string::npos) {
          pending_.erase(0, eos_pos + kEos.size());
        }
        state_ = State::Done;
        delta.finished = true;
      }
    }
  }
  return delta;
}

Dsv41StreamDelta Dsv41StreamParser::finish() {
  Dsv41StreamDelta delta;
  if (state_ == State::Done) {
    delta.finished = true;
    return delta;
  }
  if (state_ == State::InThinking) {
    if (!pending_.empty()) {
      delta.reasoning_delta += pending_;
      parsed_.reasoning_content += pending_;
      pending_.clear();
    }
    parsed_.valid_format = false;
    parsed_.error = "missing </think> before EOS";
  } else if (state_ == State::InContent) {
    if (!pending_.empty()) {
      delta.content_delta += pending_;
      parsed_.content += pending_;
      pending_.clear();
    }
  } else if (state_ == State::InToolCalls) {
    parsed_.valid_format = false;
    parsed_.error = "unterminated <｜DSML｜ calls> block";
    pending_.clear();
  }
  state_ = State::Done;
  delta.finished = true;
  return delta;
}

Dsv41ParsedCompletion Dsv41StreamParser::parse_completion(std::string_view text,
                                                          ThinkingMode mode) {
  Dsv41StreamParser parser(mode);
  parser.feed_text(text);
  parser.finish();
  return parser.result();
}

}  // namespace umminfer::deepseek_v41
