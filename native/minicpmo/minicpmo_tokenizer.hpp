// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 exact tokenizer loader.
//
// The checked-in merges.txt ships 134,935 merges while tokenizer.json carries
// all 151,387 BPE merges as [left, right] pairs. Loading merges.txt alone
// mis-tokenizes CJK text. This loader prefers the HuggingFace fast
// tokenizer.json (model.vocab + model.merges + added_tokens) and falls back to
// vocab.json/merges.txt/tokenizer_config.json only when tokenizer.json is
// absent. The byte-level GPT-2 BPE machinery is the shared Qwen2BpeCore.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::native_common {
class Qwen2BpeCore;
}

namespace umminfer::minicpmo {

class MinicpmoTokenizer {
 public:
  MinicpmoTokenizer();
  ~MinicpmoTokenizer();
  MinicpmoTokenizer(const MinicpmoTokenizer&) = delete;
  MinicpmoTokenizer& operator=(const MinicpmoTokenizer&) = delete;

  // Loads <model_dir>/tokenizer.json when present, otherwise the slow
  // vocab.json + merges.txt + tokenizer_config.json trio. Returns nullptr and
  // fills *error on failure.
  static std::unique_ptr<MinicpmoTokenizer> load(const std::string& model_dir,
                                                std::string* error = nullptr);

  std::vector<int> encode(const std::string& utf8_text) const;
  std::string decode(const std::vector<int>& ids) const;
  int id_of(const std::string& special_literal) const;
  bool is_eos(int id) const;
  size_t vocab_size() const;
  bool loaded_from_tokenizer_json() const { return fast_json_; }

 private:
  std::unique_ptr<native_common::Qwen2BpeCore> core_;
  bool fast_json_ = false;
};

}  // namespace umminfer::minicpmo
