// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/qwen_bpe_tokenizer.hpp"

namespace umminfer::omni {

// Qwen2 byte-level BPE tokenizer, encode + decode slice. The parse/BPE engine
// is shared in native_common; this adapter pins this checkpoint's token ids
// and its vocab shape check.
class Qwen2BpeTokenizer {
 public:
  Qwen2BpeTokenizer(const std::string& vocab_json, const std::string& merges_txt,
                    const std::string& tokenizer_config_json);

  static constexpr int kImStart = 151644;
  static constexpr int kImEnd = 151645;
  static constexpr int kEndOfText = 151643;
  static constexpr int kVisionStart = 151652;
  static constexpr int kVisionEnd = 151653;
  static constexpr int kImagePad = 151655;
  static constexpr int kUserToken = 872;
  static constexpr int kAssistantToken = 77091;
  static constexpr int kSystemToken = 8948;
  static constexpr int kNewline = 198;

  // Full text -> ids. Special tokens (<|...|>) are recognized and protected.
  std::vector<int> encode(const std::string& text) const { return core_.encode(text); }
  // Inverse byte-level decode; special ids are skipped.
  std::string decode(const std::vector<int>& ids) const { return core_.decode(ids); }

  bool is_eos(int id) const { return id == kImEnd || id == kEndOfText; }

 private:
  native_common::Qwen2BpeCore core_;
};

}  // namespace umminfer::omni
