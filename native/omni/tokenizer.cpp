// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"

#include <stdexcept>
#include <string>

namespace umminfer::omni {

Qwen2BpeTokenizer::Qwen2BpeTokenizer(const std::string& vocab_json,
                                     const std::string& merges_txt,
                                     const std::string& tokenizer_config_json)
    : core_(vocab_json, merges_txt, tokenizer_config_json) {
  // Real checkpoint: 151643 base entries plus 33 added tokens ending 151675.
  if (core_.vocab_size() > 150000 && core_.max_token_id() != 151675)
    throw std::invalid_argument("unexpected Qwen2 vocab max id: " +
                                std::to_string(core_.max_token_id()));
}

}  // namespace umminfer::omni
