// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/image_bpe_tokenizer.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace umminfer::image2 {

// Qwen3 byte-level BPE tokenizer, runtime slice needed for image prompts.
// The regex/BPE engine is shared in native_common; this adapter owns the
// Qwen-Image-2.1 system prompt and its derived prefix-drop count.
class Qwen2BpeTokenizer {
 public:
  explicit Qwen2BpeTokenizer(const std::string& tokenizer_dir) : core_(tokenizer_dir) {}

  // Raw template used by QwenImage21Pipeline for text-to-image (no condition
  // image). The system block is tokenized on its own to derive the drop count.
  static const char* kSystemPrompt();
  static std::string prompt_template();

  // Tokenize a raw user prompt: applies the template, splits specials, BPE.
  // No truncation or padding for a single sequence.
  std::vector<int> encode_prompt(const std::string& user_prompt) const;

  // Number of leading tokens the pipeline drops (the system block, including
  // its trailing newline), derived from tokenizing that block.
  int system_prefix_tokens() const;

  // Debug: regex pretokenization of a raw string (no template, no specials).
  std::vector<std::string> debug_pretokens(const std::string& text) const {
    return core_.pretokenize(text);
  }

  const std::unordered_set<std::string>& special_tokens() const {
    return core_.special_tokens();
  }

 private:
  native_common::ImageBpeCore core_;
};

}  // namespace umminfer::image2
