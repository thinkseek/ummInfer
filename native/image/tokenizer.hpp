// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/image_bpe_tokenizer.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace umminfer::image {

// Qwen2 byte-level BPE tokenizer, runtime slice needed for image prompts.
// The regex/BPE engine is shared in native_common; this adapter owns the
// 2512 pipeline template and its fixed truncation policy.
class Qwen2BpeTokenizer {
 public:
  explicit Qwen2BpeTokenizer(const std::string& tokenizer_dir) : core_(tokenizer_dir) {}

  // Full pipeline template used by QwenImagePipeline._get_qwen_prompt_embeds.
  static constexpr const char* kPromptTemplate =
      "<|im_start|>system\nDescribe the image by detailing the color, shape, "
      "size, texture, quantity, text, spatial relationships of the objects and "
      "background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";
  // prompt_template_encode_start_idx: hidden states of the first 34 tokens
  // (the fixed system/user prefix) are discarded by the pipeline.
  static constexpr int kTemplatePrefixTokens = 34;
  static constexpr int kMaxSeqLen = 1024;  // post-drop cap; truncation at 1058 raw

  // Tokenize a raw user prompt: applies the template, splits specials, BPE.
  // Returns raw template token ids (length includes the 34 prefix rows).
  std::vector<int> encode_prompt(const std::string& user_prompt) const;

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

}  // namespace umminfer::image
