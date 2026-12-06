// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"

#include <stdexcept>

namespace umminfer::image2 {

const char* Qwen2BpeTokenizer::kSystemPrompt() {
  return "Comprehend and analyze the provided prompt.";
}

std::string Qwen2BpeTokenizer::prompt_template() {
  return std::string("<|im_start|>system\n") + kSystemPrompt() +
         "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";
}

std::vector<int> Qwen2BpeTokenizer::encode_prompt(const std::string& user_prompt) const {
  std::string templated = prompt_template();
  const size_t ph = templated.find("{}");
  if (ph == std::string::npos) throw std::runtime_error("template placeholder missing");
  templated.replace(ph, 2, user_prompt);
  return core_.encode_with_specials(templated);
}

int Qwen2BpeTokenizer::system_prefix_tokens() const {
  // apply_chat_template renders the system message as
  // "<|im_start|>system\n<content><|im_end|>\n".
  return static_cast<int>(core_.encode_with_specials(
      std::string("<|im_start|>system\n") + kSystemPrompt() + "<|im_end|>\n").size());
}

}  // namespace umminfer::image2
