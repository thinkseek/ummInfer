// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"

#include <stdexcept>

namespace umminfer::image {

std::vector<int> Qwen2BpeTokenizer::encode_prompt(const std::string& user_prompt) const {
  std::string templated = kPromptTemplate;
  const size_t ph = templated.find("{}");
  if (ph == std::string::npos) throw std::runtime_error("template placeholder missing");
  templated.replace(ph, 2, user_prompt);

  std::vector<int> ids = core_.encode_with_specials(templated);
  // tokenizer(..., max_length=1024+34, truncation=True): hard cap, no padding
  // for a single sequence.
  if (static_cast<int>(ids.size()) > kMaxSeqLen + kTemplatePrefixTokens)
    ids.resize(kMaxSeqLen + kTemplatePrefixTokens);
  return ids;
}

}  // namespace umminfer::image
