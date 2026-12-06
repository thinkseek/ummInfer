// SPDX-License-Identifier: Apache-2.0
#include "harness.hpp"

namespace umminfer {
namespace uctest {

int g_failures = 0;
const char* g_current_test = "<none>";

void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << " [" << g_current_test << "]\n";
    ++g_failures;
  }
}

void wait_until(const std::function<bool()>& condition, const char* message) {
  const auto deadline = std::chrono::steady_clock::now() + kStateWait;
  while (std::chrono::steady_clock::now() < deadline) {
    if (condition()) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  // Reaching this line means the condition stayed false for the whole budget,
  // not that the check ran too early.
  std::cerr << "DIAG: condition still false after " << kStateWait.count()
            << " s: " << message << "\n";
  check(false, message);
}

Value::Map part(const std::string& type) {
  Value::Map out;
  out["type"] = Value(type);
  return out;
}


StagePayload audio_request(const std::string& modality ) {
  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  Value::Array content;
  content.push_back(Value(part("input_audio")));
  message["content"] = Value(std::move(content));
  Value::Array messages;
  messages.push_back(Value(std::move(message)));
  Value::Array modalities;
  modalities.push_back(Value(modality));
  Value::Map inputs;
  inputs["messages"] = Value(std::move(messages));
  inputs["modalities"] = Value(std::move(modalities));
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


Value image_part(const std::string& url ) {
  Value::Map image_url;
  image_url["url"] = Value(url);
  Value::Map out = part("image_url");
  out["image_url"] = Value(std::move(image_url));
  return Value(std::move(out));
}


StagePayload image_part_request(const std::string& url ) {
  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  Value::Array content;
  content.push_back(image_part(url));
  message["content"] = Value(std::move(content));
  Value::Array messages;
  messages.push_back(Value(std::move(message)));
  Value::Map inputs;
  inputs["messages"] = Value(std::move(messages));
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


StagePayload joint_request(const std::string& session_id ,
                           const std::string& image_url ) {
  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  Value::Array content;
  content.push_back(image_part(image_url.empty() ? "data:image/png;base64,AA"
                                                 : image_url));
  content.push_back(Value(part("input_audio")));
  message["content"] = Value(std::move(content));
  Value::Array messages;
  messages.push_back(Value(std::move(message)));
  Value::Array modalities;
  modalities.push_back(Value("audio"));
  modalities.push_back(Value("image"));
  Value::Map inputs;
  inputs["messages"] = Value(std::move(messages));
  inputs["modalities"] = Value(std::move(modalities));
  inputs["audio"] = Value::bin(std::string(800, '\0'));
  if (!session_id.empty()) inputs["session_id"] = Value(session_id);
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


StagePayload audio_leg_request(bool asr_partials) {
  StagePayload payload = audio_request();
  Value::Map inputs = payload.request.inputs.as_map();
  inputs["audio"] = Value::bin(std::string(800, '\0'));
  if (asr_partials) inputs["asr_partials"] = Value(true);
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


Value::Map text_chunk(const std::string& text, bool is_final) {
  Value::Map chunk;
  chunk["text"] = Value(text);
  if (is_final) chunk["is_final"] = Value(true);
  return chunk;
}


Value::Map text_result(const std::string& text) {
  Value::Map result;
  result["text"] = Value(text);
  return result;
}


StagePayload mixed_request(bool want_image, bool want_audio,
                           const std::string& image_prompt ,
                           const std::string& voice ,
                           bool want_video ,
                           const std::string& video_prompt ,
                           const std::string& session_id ) {
  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  message["content"] = Value("describe the scene");
  Value::Array messages;
  messages.push_back(Value(std::move(message)));
  Value::Array selected;
  selected.push_back(Value("text"));
  if (want_image) selected.push_back(Value("image"));
  if (want_audio) selected.push_back(Value("audio"));
  if (want_video) selected.push_back(Value("video"));
  Value::Map inputs;
  inputs["messages"] = Value(std::move(messages));
  inputs["output_modalities"] = Value(std::move(selected));
  if (!session_id.empty()) inputs["session_id"] = Value(session_id);
  if (want_image) {
    Value::Map options;
    if (!image_prompt.empty()) options["prompt"] = Value(image_prompt);
    options["size"] = Value("1024x1024");
    options["output_format"] = Value("png");
    inputs["image_options"] = Value(std::move(options));
  }
  if (want_audio) {
    Value::Map options;
    options["voice"] = Value(voice);
    options["format"] = Value("wav");
    options["sample_rate"] = Value(int64_t{24000});
    inputs["audio_options"] = Value(std::move(options));
  }
  if (want_video) {
    Value::Map options;
    if (!video_prompt.empty()) options["prompt"] = Value(video_prompt);
    options["size"] = Value("1280x720");
    options["seconds"] = Value(int64_t{4});
    options["fps"] = Value(int64_t{24});
    options["output_format"] = Value("mp4");
    inputs["video_options"] = Value(std::move(options));
  }
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


Value artifact_result(const std::string& media_type,
                      const std::string& mime_type, std::string bytes,
                      Value::Map extra ) {
  Value::Map result = std::move(extra);
  result["media_type"] = Value(media_type);
  result["mime_type"] = Value(mime_type);
  result["data"] = Value::bin(std::move(bytes));
  return Value(std::move(result));
}


std::vector<std::pair<std::string, std::string>> prompt_roles(
    const StagePayload& vlm_payload) {
  std::vector<std::pair<std::string, std::string>> out;
  const Value* messages = vlm_payload.request.inputs.find("messages");
  if (messages == nullptr) return out;
  for (const Value& message : messages->as_array()) {
    const Value& content = *message.find("content");
    // History turns carry plain strings; the current turn may carry the
    // content-part array, whose last text part is the transcript.
    std::string text;
    if (content.is_str()) {
      text = content.as_str();
    } else {
      for (const Value& part : content.as_array()) {
        const Value* part_text = part.find("text");
        if (part_text != nullptr) text = part_text->as_str();
      }
    }
    out.emplace_back(message.find("role")->as_str(), text);
  }
  return out;
}


StagePayload vlm_only_request(bool as_string, bool with_image) {
  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  if (as_string) {
    message["content"] = Value("what is two plus two");
  } else {
    Value::Array content;
    Value::Map text;
    text["type"] = Value("text");
    text["text"] = Value("describe this image");
    content.push_back(Value(std::move(text)));
    if (with_image) content.push_back(image_part());
    message["content"] = Value(std::move(content));
  }
  Value::Array messages;
  messages.push_back(Value(std::move(message)));
  Value::Map inputs;
  inputs["messages"] = Value(std::move(messages));
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


size_t occurrences(const std::string& text, const std::string& needle) {
  size_t count = 0;
  for (size_t pos = text.find(needle); pos != std::string::npos;
       pos = text.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}


nlohmann::json public_audio_body(int max_tokens ) {
  const std::string pcm(800, '\0');
  const std::string wav = audio::wav_from_pcm16(pcm);
  nlohmann::json audio_part = {
      {"type", "input_audio"},
      {"input_audio", {{"data", util::base64_encode(wav)}, {"format", "wav"}}}};
  nlohmann::json message = {{"role", "user"},
                            {"content", nlohmann::json::array({audio_part})}};
  return {{"model", "qwen3-unified"},
          {"messages", nlohmann::json::array({message})},
          {"stream", true},
          {"max_tokens", max_tokens},
          {"temperature", 0.0}};
}


UnifiedConfig history_config(size_t max_turns, size_t max_chars) {
  UnifiedConfig config;
  config.session_history.enabled = true;
  config.session_history.max_turns = max_turns;
  config.session_history.max_chars = max_chars;
  return config;
}


std::vector<std::string> sse_data_payloads(const std::string& body) {
  std::vector<std::string> payloads;
  size_t pos = 0;
  while (pos < body.size()) {
    const size_t line_end = body.find('\n', pos);
    std::string line = body.substr(
        pos, line_end == std::string::npos ? std::string::npos
                                          : line_end - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("data: ", 0) == 0) {
      std::string data = line.substr(6);
      if (data != "[DONE]") payloads.push_back(std::move(data));
    }
    if (line_end == std::string::npos) break;
    pos = line_end + 1;
  }
  return payloads;
}


StagePayload streamed_audio_request() {
  StagePayload payload = mixed_request(false, true);
  Value::Map inputs = payload.request.inputs.as_map();
  Value::Map options = inputs.at("audio_options").as_map();
  options["stream"] = Value(true);
  inputs["audio_options"] = Value(std::move(options));
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


StagePayload realtime_playback_request(const std::string& session_id) {
  StagePayload payload = streamed_audio_request();
  Value::Map inputs = payload.request.inputs.as_map();
  inputs["session_id"] = Value(session_id);
  inputs["session_history"] = Value(true);
  inputs["realtime_playback_ack"] = Value(true);
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


UnifiedConfig realtime_history_config(const Harness& h) {
  UnifiedConfig config = h.mixed_config();
  config.session_history.enabled = true;
  return config;
}


StagePayload narrative_request(bool want_image, bool want_video,
                               bool want_audio,
                               const std::string& visual_mode, int max_slots,
                               bool audio_stream ) {
  StagePayload payload =
      mixed_request(want_image, want_audio, "", "Tina", want_video);
  Value::Map inputs = payload.request.inputs.as_map();
  if (want_audio && audio_stream) {
    Value::Map options = inputs.at("audio_options").as_map();
    options["stream"] = Value(true);
    inputs["audio_options"] = Value(std::move(options));
  }
  Value::Map narrative;
  narrative["enabled"] = Value(true);
  narrative["visual_mode"] = Value(visual_mode);
  narrative["max_slots"] = Value(static_cast<int64_t>(max_slots));
  inputs["narrative"] = Value(std::move(narrative));
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


size_t count_kind(EventLog& log, UnifiedEvent::Kind kind) {
  size_t n = 0;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind == kind) ++n;
  }
  return n;
}


std::string online_test_value(const std::string& key,
                              const openai_detail::OnlineScheduleEntry& entry,
                              int attempt) {
  if (key == "contract") return "1";
  if (key == "generation") return "fresh";
  if (key == "batch_id") return entry.batch_id;
  if (key == "group_id") return entry.group_id;
  if (key == "rollout_id") return entry.rollout_id;
  if (key == "rollout_index") return std::to_string(entry.rollout_index);
  if (key == "attempt") return std::to_string(attempt);
  if (key == "request_sha256") return entry.request_sha256;
  if (key == "behavior_policy_sha256") return entry.behavior_policy_sha256;
  if (key == "behavior_policy_revision") return entry.behavior_policy_revision;
  if (key == "model_id") return entry.model_id;
  if (key == "model_revision") return entry.model_revision;
  if (key == "model_sha256") return entry.model_sha256;
  if (key == "model_config_sha256") return entry.model_config_sha256;
  if (key == "sampling_sha256") return entry.sampling_sha256;
  if (key == "behavior_evidence") return "not_exposed";
  throw std::runtime_error("unknown online test header");
}


}  // namespace uctest
}  // namespace umminfer
