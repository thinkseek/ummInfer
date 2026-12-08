// SPDX-License-Identifier: Apache-2.0
// Pure C++ Inkling-2-Mini tokenizer: tiktoken BPE (raw-byte ranks) with the
// exact GPT-4-style pretokenize regex from tokenizer.json, plus the chat
// template subset used by the native CLI (system/user/assistant text turns,
// image placeholders, thinking-effort block). No Python dependency.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::inkling2 {

struct ChatPart {
  // "text" or "image". Image parts render one <|content_image|><|unused_200054|>
  // <|end_message|> envelope; the caller expands the single 200054 to K copies.
  std::string type = "text";
  std::string text;
};

struct ChatMessage {
  std::string role;  // "system" | "user" | "assistant" | "tool"
  std::vector<ChatPart> parts;
};

class InklingTokenizer {
 public:
  // model_dir holds tokenizer.json and tiktoken/tokenizer.model.
  explicit InklingTokenizer(const std::string& model_dir);

  // Plain text -> ids. Special tokens are recognized as literals and never
  // split by BPE. No BOS/EOS is added.
  std::vector<int> encode(const std::string& text) const;
  // ids -> UTF-8 text. Special ids 199998..200057 are skipped when
  // skip_special is true.
  std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

  // Chat template (chat_template.jinja semantics). effort is the numeric
  // reasoning_effort in [0.0, 0.99]; the default in the template is 0.9.
  std::vector<int> render_chat(const std::vector<ChatMessage>& messages,
                               float effort = 0.9f) const;

  int id_of(const std::string& literal) const;
  int eos_id() const { return eos_id_; }
  int image_token_id() const { return 200054; }
  size_t vocab_size() const { return id_to_bytes_.size(); }

 private:
  void load_tiktoken(const std::string& model_path);
  void load_specials(const std::string& tokenizer_json_path);
  // Regex pretokenize -> UTF-8 byte chunks.
  std::vector<std::string> pretokenize(const std::string& text) const;
  // tiktoken greedy BPE over one UTF-8 byte chunk -> rank ids.
  std::vector<int> bpe_chunk(const std::string& bytes) const;

  // rank of a raw byte sequence; absent => no merge / no token.
  std::unordered_map<std::string, int> rank_;
  std::vector<std::string> id_to_bytes_;       // rank -> raw bytes
  std::unordered_map<std::string, int> specials_;  // literal -> id
  int eos_id_ = 200006;
};

}  // namespace umminfer::inkling2
