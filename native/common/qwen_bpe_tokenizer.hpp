// SPDX-License-Identifier: Apache-2.0
// Shared Qwen2 byte-level BPE engine. The omni and qwen38 stages differ only
// in token-id policy (hard-coded constants vs tokenizer_config.json) and a
// vocab shape check; the parse, pretokenize, merge and decode machinery is
// identical and lives here.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::native_common {

// Already-read tokenizer files. Constructing from buffers lets a stage bind a
// digest without a second filesystem read or a TOCTOU window.
struct QwenBpeTokenizerSource {
  std::string vocab_json;
  std::string merges_txt;
  std::string tokenizer_config_json;

  static QwenBpeTokenizerSource from_files(
      const std::string& vocab_json_path, const std::string& merges_txt_path,
      const std::string& tokenizer_config_json_path);
};

class Qwen2BpeCore {
 public:
  Qwen2BpeCore(const std::string& vocab_json, const std::string& merges_txt,
               const std::string& tokenizer_config_json);
  explicit Qwen2BpeCore(QwenBpeTokenizerSource source);

  // Full text -> ids. Special tokens (<|...|>) are recognized and protected.
  std::vector<int> encode(const std::string& text) const;
  // Inverse byte-level decode; special ids are skipped.
  std::string decode(const std::vector<int>& ids) const;

  // Id of a special token declared in tokenizer_config.json; throws if absent.
  int id_of(const std::string& token) const;
  // EOS from config: <|im_end|> or <|endoftext|>. Missing specials map to -1.
  bool is_eos(int id) const;

  // Vocabulary shape, for stages that pin a specific checkpoint layout.
  int max_token_id() const { return static_cast<int>(id_to_token_.size()) - 1; }
  size_t vocab_size() const { return token_to_id_.size(); }

 private:
  void load(QwenBpeTokenizerSource source);

  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_rank_;
  std::unordered_map<std::string, int> specials_;  // literal -> id
  std::unordered_map<uint32_t, unsigned char> unicode_to_byte_;
  std::unordered_map<unsigned char, uint32_t> byte_to_unicode_;
};

}  // namespace umminfer::native_common
