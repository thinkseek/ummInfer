// SPDX-License-Identifier: Apache-2.0
// Shared Qwen-Image byte-level BPE engine. The image (Qwen2, 2512) and
// image2 (Qwen3, 2.1) stages share the regex pretokenizer, GPT-2 byte map and
// bigram merge loop. Prompt templates, truncation and prefix-drop policy
// differ and stay in the stage adapters.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace umminfer::native_common {

class ImageBpeCore {
 public:
  // Loads vocab.json, merges.txt and added_tokens.json from tokenizer_dir.
  explicit ImageBpeCore(const std::string& tokenizer_dir);

  // Regex pretokenization of a raw string (no template, no specials).
  std::vector<std::string> pretokenize(const std::string& chunk) const;
  // BPE over raw text; special tokens are treated as ordinary bytes.
  std::vector<int> encode_text(const std::string& text) const;
  // Splits special tokens (longest-first literal scan), BPE for the rest.
  std::vector<int> encode_with_specials(const std::string& text) const;

  const std::unordered_set<std::string>& special_tokens() const { return specials_; }

 private:
  std::vector<int> bpe_word(const std::string& word_utf8) const;

  std::unordered_map<std::string, int> vocab_;        // unicode-token string -> id
  std::unordered_map<std::string, int> added_ids_;    // special tokens
  std::unordered_map<std::string, int> merge_ranks_;  // "A B" -> rank
  std::vector<std::string> byte_to_uni_;              // 0..255 -> utf8 char
  std::unordered_set<std::string> specials_;
};

}  // namespace umminfer::native_common
