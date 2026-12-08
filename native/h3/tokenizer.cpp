// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"

#include "../common/qwen_bpe_tokenizer.hpp"

#include <stdexcept>

namespace umminfer::h3 {

H3Tokenizer::H3Tokenizer(const std::string& tokenizer_dir)
    : core_(std::make_unique<native_common::Qwen2BpeCore>(
          native_common::QwenBpeTokenizerSource::from_files(
              tokenizer_dir + "/vocab.json", tokenizer_dir + "/merges.txt",
              tokenizer_dir + "/tokenizer_config.json"))) {}

H3Tokenizer::~H3Tokenizer() = default;

std::vector<int> H3Tokenizer::encode_prompt(const std::string& prompt) const {
  if (prompt.empty()) throw std::invalid_argument("prompt must be non-empty");
  // add_special_tokens=False: encode() still recognizes and protects any
  // literal special token in the text, matching the HF fast tokenizer.
  std::vector<int> ids = core_->encode(prompt);
  if (static_cast<int>(ids.size()) > kMaxPromptTokens)
    ids.resize(kMaxPromptTokens);
  return ids;
}

}  // namespace umminfer::h3
