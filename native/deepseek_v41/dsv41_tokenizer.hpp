// SPDX-License-Identifier: Apache-2.0
// Pure C++ BPE tokenizer, DeepSeek-V4.1-Flash-1214 chat template renderer
// (<think>, <｜deepseek_image｜>=129264, native Computer Use grounding tags,
// parallel DSML tool calls, numeric reasoning effort, mid-conversation system
// messages), and streaming reasoning/tool-call parser. Zero Python dependency.
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace umminfer::deepseek_v41 {

// Well-known DeepSeek-V4.1 special token IDs (confirmed from tokenizer.json).
inline constexpr int kBosTokenId = 0;            // <｜begin▁of▁sentence｜>
inline constexpr int kEosTokenId = 1;            // <｜end▁of▁sentence｜>
inline constexpr int kPadTokenId = 2;            // <｜▁pad▁｜>
inline constexpr int kSystemTokenId = 128799;    // <｜System｜> (also dspark noise)
inline constexpr int kUserTokenId = 128803;      // <｜User｜>
inline constexpr int kAssistantTokenId = 128804; // <｜Assistant｜>
inline constexpr int kThinkStartId = 128821;     // <think>
inline constexpr int kThinkEndId = 128822;       // </think>
inline constexpr int kDsmlTokenId = 128825;      // ｜DSML｜
inline constexpr int kLatestReminderId = 128828; // <｜latest_reminder｜>
inline constexpr int kImageTokenId = 129264;     // <｜deepseek_image｜>
inline constexpr int kPolygonEndId = 129271;     // <｜/polygon｜>
inline constexpr int kPolygonStartId = 129272;   // <｜polygon｜>
inline constexpr int kPointEndId = 129273;       // <｜/point｜>
inline constexpr int kPointStartId = 129274;     // <｜point｜>
inline constexpr int kBoxEndId = 129275;         // <｜/box｜>
inline constexpr int kBoxStartId = 129276;       // <｜box｜>
inline constexpr int kRefEndId = 129277;         // <｜/ref｜>
inline constexpr int kRefStartId = 129278;       // <｜ref｜>

inline constexpr const char* kImgPlaceholder = "<｜deepseek_image｜>";
inline constexpr const char* kDsmlMarker = "｜DSML｜";

// ---- Chat template structures (1214 contract) -------------------------------

struct Dsv41ToolDef {
  std::string name;         // bare or "ns::name"
  std::string ns_name;      // optional explicit namespace name
  std::string ns_desc;      // optional namespace description (prepended)
  std::string description;
  nlohmann::ordered_json parameters;     // optional JSON schema
  nlohmann::ordered_json extra_fields;   // optional extra function keys
};

struct Dsv41ToolCall {
  std::string id;
  std::string name;         // bare tool name (namespace split out when present)
  std::string ns;           // optional namespace
  // Structured arguments (for rendering) and serialized JSON string (for parsing).
  nlohmann::ordered_json arguments = nlohmann::ordered_json::object();
  std::string arguments_json;
};

struct Dsv41ContentBlock {
  // "text" | "image" | "image_url" | "tool_result"
  std::string type = "text";
  std::string text;
  std::string tool_use_id;
  // For "tool_result": either plain string (`text`) or nested text/image blocks.
  std::vector<Dsv41ContentBlock> nested_blocks;
};

struct Dsv41ChatMessage {
  // "system" | "user" | "assistant" | "tool" | "latest_reminder"
  std::string role;
  std::string content;
  std::vector<Dsv41ContentBlock> content_blocks;  // overrides content when non-empty
  std::string reasoning_content;
  std::vector<Dsv41ToolCall> tool_calls;
  std::string tool_call_id;  // for role == "tool"
  std::vector<Dsv41ToolDef> tools;  // optional per-message system tools
  std::optional<nlohmann::ordered_json> response_format;
  std::optional<std::string> task;  // "action"|"query"|"authority"|"domain"|"title"|"read_url"
  bool wo_eos = false;
};

enum class ThinkingMode : uint8_t {
  Thinking,
  Chat,
};

struct Dsv41ChatOptions {
  // If unset, resolved from reasoning_effort ("none" => Chat, else Thinking).
  std::optional<ThinkingMode> thinking_mode;
  bool drop_thinking = true;
  bool add_generation_prompt = true;
  // Either string ("none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max")
  // or integer budget in [1, 100] when reasoning_budget > 0.
  std::string reasoning_effort = "high";
  int reasoning_budget = 0;  // overrides reasoning_effort when in [1, 100]
  std::vector<Dsv41ToolDef> tools;  // top-level tools attached to leading system turn
};

// ---- Pure C++ BPE tokenizer + 1214 chat template ----------------------------

class Dsv41Tokenizer {
 public:
  // Loads <model_dir>/tokenizer.json (or pass direct path to tokenizer.json).
  explicit Dsv41Tokenizer(const std::string& model_dir_or_json);

  // Encode text into token IDs (no implicit BOS/EOS added, matching HF).
  // When match_added_tokens == true, added tokens (1,283 literals) are matched
  // with LeftmostLongest trie before regex pretokenization.
  // Set match_added_tokens == false on untrusted user/tool spans to prevent
  // control-token injection (1214 control-span-safe tokenization contract).
  std::vector<int32_t> encode(std::string_view text,
                              bool match_added_tokens = true) const;

  // Decode token IDs to UTF-8 string.
  // When skip_special == true, tokens marked special=true in tokenizer.json
  // are omitted (matching HF decode(..., skip_special_tokens=True)).
  std::string decode(const std::vector<int32_t>& ids,
                     bool skip_special = true) const;
  std::string decode_one(int32_t id, bool skip_special = false) const;

  // Render messages to the exact DeepSeek-V4.1-Flash-1214 chat template string.
  static std::string render_chat_string(
      const std::vector<Dsv41ChatMessage>& messages,
      const Dsv41ChatOptions& opts = {});

  // Render chat template and encode directly to token IDs.
  std::vector<int32_t> render_chat(
      const std::vector<Dsv41ChatMessage>& messages,
      const Dsv41ChatOptions& opts = {}) const;

  // Expand each kImageTokenId placeholder into its span length
  // (n_llm_h * (n_llm_w + 1) + 2 copies of kImageTokenId).
  static std::vector<int32_t> expand_image_placeholders(
      const std::vector<int32_t>& prompt_ids,
      const std::vector<int>& image_span_lengths,
      std::vector<size_t>* out_image_start_offsets = nullptr);

  int32_t token_to_id(std::string_view token) const;
  const std::string& id_to_token(int32_t id) const;
  bool is_special(int32_t id) const;
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t pad_id() const { return pad_id_; }
  int32_t image_token_id() const { return image_token_id_; }
  size_t vocab_size() const { return id_to_token_.size(); }

  // Exposed for unit testing pretokenizer parity.
  static std::vector<std::string> pretokenize(std::string_view text);

 private:
  struct AcNode {
    std::unordered_map<uint8_t, int> next;
    int fail = 0;
    int match_id = -1;
    int match_len = 0;
  };

  void load_tokenizer_json(const std::string& path);
  void build_added_matcher();
  void encode_normal_segment(std::string_view seg,
                             std::vector<int32_t>& out) const;
  void bpe_piece(std::string_view piece, std::vector<int32_t>& out) const;

  std::unordered_map<std::string, int32_t> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::vector<uint8_t> is_special_;
  std::vector<uint8_t> is_added_;
  // Packed (idA << 32) | idB -> {merge_rank, merged_id}
  struct MergeResult {
    int32_t rank;
    int32_t merged_id;
  };
  std::unordered_map<uint64_t, MergeResult> merges_;
  // GPT-2 ByteLevel mapping: raw byte -> vocab single-char token id (and reverse).
  int32_t byte_to_token_id_[256]{};
  std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

  // Added-token literal matcher (LeftmostLongest trie + first-byte fast filter).
  struct AddedEntry {
    std::string literal;
    int32_t id = -1;
  };
  std::vector<AddedEntry> added_entries_;
  std::vector<AcNode> trie_;
  bool first_byte_mask_[256]{};

  int32_t bos_id_ = kBosTokenId;
  int32_t eos_id_ = kEosTokenId;
  int32_t pad_id_ = kPadTokenId;
  int32_t image_token_id_ = kImageTokenId;
};

// ---- Streaming reasoning & parallel DSML tool-call parser -------------------

struct Dsv41ParsedCompletion {
  std::string reasoning_content;
  std::string content;
  std::vector<Dsv41ToolCall> tool_calls;
  bool valid_format = true;
  std::string error;
};

struct Dsv41StreamDelta {
  std::string reasoning_delta;
  std::string content_delta;
  std::vector<Dsv41ToolCall> completed_tool_calls;
  bool finished_thinking = false;
  bool finished = false;
};

class Dsv41StreamParser {
 public:
  explicit Dsv41StreamParser(ThinkingMode mode = ThinkingMode::Thinking);

  void reset(ThinkingMode mode = ThinkingMode::Thinking);

  // Feed incremental UTF-8 text (e.g., decoded token chunk).
  Dsv41StreamDelta feed_text(std::string_view chunk);

  // Signal end-of-stream (flushes any buffered non-tag tail, validates state).
  Dsv41StreamDelta finish();

  // Accumulated full parsed result.
  const Dsv41ParsedCompletion& result() const { return parsed_; }

  // Convenience one-shot parser matching encoding.py::parse_message_from_completion_text.
  static Dsv41ParsedCompletion parse_completion(
      std::string_view text, ThinkingMode mode = ThinkingMode::Thinking);

 private:
  enum class State : uint8_t {
    InThinking,
    InContent,
    InToolCalls,
    Done,
  };

  void parse_dsml_calls_block(std::string_view block,
                              std::vector<Dsv41ToolCall>& out_calls);
  static size_t longest_suffix_prefix_match(std::string_view buf,
                                            std::string_view marker);

  ThinkingMode mode_ = ThinkingMode::Thinking;
  State state_ = State::InThinking;
  std::string pending_;
  Dsv41ParsedCompletion parsed_;
};

// Python-compatible JSON serializer (": " and ", ", UTF-8 preserved).
std::string dsv41_to_json(const nlohmann::ordered_json& j);

}  // namespace umminfer::deepseek_v41
