// SPDX-License-Identifier: Apache-2.0
// H3 prompt tokenization. The reference passes add_special_tokens=False with
// no chat template and truncates at 4096; all BPE mechanics are the shared
// Qwen2 byte-level engine.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace umminfer::native_common {
class Qwen2BpeCore;
}

namespace umminfer::h3 {

constexpr int kMaxPromptTokens = 4096;

class H3Tokenizer {
 public:
  explicit H3Tokenizer(const std::string& tokenizer_dir);
  ~H3Tokenizer();
  H3Tokenizer(const H3Tokenizer&) = delete;
  H3Tokenizer& operator=(const H3Tokenizer&) = delete;

  // Verbatim prompt ids, no BOS/EOS/chat template, truncated to 4096.
  std::vector<int> encode_prompt(const std::string& prompt) const;

 private:
  std::unique_ptr<native_common::Qwen2BpeCore> core_;
};

}  // namespace umminfer::h3
