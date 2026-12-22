// SPDX-License-Identifier: Apache-2.0
#include "api_stage.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>

#include "client/http.hpp"
#include "openai_internal.hpp"

namespace umminfer {
namespace {
using nlohmann::json;
using openai_detail::json_to_value;
using openai_detail::value_to_json;
namespace http = client::detail;
using Clock = std::chrono::steady_clock;

std::string bearer(const std::string& name) {
  for (const char* key : {name.c_str(), "UMMINFER_UPSTREAM_API_KEY", "FIREWORKS_API_KEY"}) {
    if (*key) {
      if (const char* value = std::getenv(key); value && *value) return value;
    }
  }
  return {};
}

void validate_image(const std::string& url) {
  if (!url.starts_with("data:image/") && !url.starts_with("https://") &&
      !url.starts_with("http://")) throw ProtocolError("invalid image URL");
}

void append_image(json& message, const std::string& url) {
  auto& content = message.at("content");
  if (content.is_string()) content = json::array({{{"type", "text"}, {"text", content}}});
  validate_image(url);
  content.push_back({{"type", "image_url"}, {"image_url", {{"url", url}}}});
}

struct Session {
  std::string system, tools;
  std::deque<std::string> frames;
  std::deque<json> history;
  Clock::time_point last_use = Clock::now();
  int64_t frames_ingested = 0, committed_turns = 0, frame_seq = 0;
  NLOHMANN_DEFINE_TYPE_INTRUSIVE(Session, system, tools, frames, history,
                                 frames_ingested, committed_turns, frame_seq)
};

// Visual memory is explicit. Ordinary chat history belongs to UnifiedEngine.
// Store frame URLs separately so old images cannot survive ring eviction.
class ApiStage {
 public:
  explicit ApiStage(ApiStageOptions options)
      : opt(std::move(options)), key(bearer(opt.key_env)) {
    opt.base_url = http::validate_base_url(opt.base_url, false);
    if (opt.model.empty()) throw ProtocolError("api-model is required");
    if (opt.ctrl_endpoint.empty()) return;
    socket.reset(zmq_socket(ControlPlaneContext::get(), ZMQ_REP));
    const int timeout = 50, linger = 0;
    const int64_t limit = 64 << 20;
    if (!socket || zmq_setsockopt(socket.get(), ZMQ_RCVTIMEO, &timeout, sizeof(timeout)) ||
        zmq_setsockopt(socket.get(), ZMQ_SNDTIMEO, &timeout, sizeof(timeout)) ||
        zmq_setsockopt(socket.get(), ZMQ_LINGER, &linger, sizeof(linger)) ||
        zmq_setsockopt(socket.get(), ZMQ_MAXMSGSIZE, &limit, sizeof(limit)) ||
        zmq_bind(socket.get(), opt.ctrl_endpoint.c_str())) {
      throw ProtocolError("cannot bind api-stage control socket");
    }
    listener = std::thread([this] { listen(); });
  }

  ~ApiStage() {
    stopped = true;
    if (listener.joinable()) listener.join();
  }

  Value compute(const Value& input, const AbortCheck& abort);

 private:
  ApiStageOptions opt;
  std::string key;
  std::unique_ptr<void, decltype(&zmq_close)> socket{nullptr, zmq_close};
  std::thread listener;
  std::atomic<bool> stopped{false};
  std::atomic<int64_t> active{0}, cancelled{0};
  std::mutex mu;
  std::map<std::string, std::shared_ptr<Session>> sessions;
  static constexpr size_t kHistory = 16;  // eight user/assistant pairs

  std::shared_ptr<Session> session(const std::string& sid) {
    if (sid.empty()) throw ProtocolError("visual session id required");
    if (!sessions.contains(sid)) {
      if (sessions.size() >= 256) {
        auto oldest = std::min_element(sessions.begin(), sessions.end(), [](const auto& a, const auto& b) {
          return a.second->last_use < b.second->last_use;
        });
        sessions.erase(oldest);
      }
      sessions[sid] = std::make_shared<Session>();
    }
    sessions.at(sid)->last_use = Clock::now();
    return sessions.at(sid);
  }

  void append(Session& s, const std::string& url) {
    validate_image(url);
    s.frames.push_back(url);
    if (s.frames.size() > opt.max_visual_frames) s.frames.pop_front();
    ++s.frames_ingested;
  }

  json control(const json& req) {
    const auto op = req.at("op").get<std::string>();
    const auto sid = req.at("session_id").get<std::string>();
    std::lock_guard lock(mu);
    json reply = {{"status", "ok"}, {"session_id", sid},
                  {"active", active.load()}, {"cancelled", cancelled.load()}};
    if (op == "visual_live_clear" || op == "clear" || op == "drop") {
      sessions.erase(sid);
      return reply;
    }
    if (op == "init" || op == "reset") sessions.erase(sid);
    auto state = session(sid);
    if (op == "kv_import_ipc") {
      auto next = req.at("logical_snapshot").get<Session>();
      if (next.history.size() > kHistory || next.frames.size() > opt.max_visual_frames)
        throw ProtocolError("oversized logical snapshot");
      // A newer live screen may already have arrived on the target lane.
      if (state->frame_seq > next.frame_seq) {
        next.frames = state->frames;
        next.frame_seq = state->frame_seq;
        next.frames_ingested = state->frames_ingested;
      }
      // An in-flight query must never commit into a replacement session.
      state = sessions[sid] = std::make_shared<Session>(std::move(next));
    } else if (op == "kv_export_ipc") {
      reply["logical_snapshot"] = *state;
    } else if (op == "visual_live_append" || op == "append_frame" ||
               op == "init" || op == "reset") {
      const auto seq = req.value("frame_seq", int64_t{0});
      if (op != "init" && op != "reset" && (!seq || seq > state->frame_seq)) {
        append(*state, req.at("image_url"));
        if (seq) state->frame_seq = seq;
      }
      state->system = req.value("system_prompt", state->system);
      state->tools = req.value("tools_json", state->tools);
    } else if (op != "visual_status" && op != "status" && op != "visual_session_stats") {
      throw ProtocolError("unknown visual operation");
    }
    if (req.contains("frame_seq")) reply["frame_seq"] = req.at("frame_seq");
    reply["frames_ingested"] = state->frames_ingested;
    reply["committed_turns"] = state->committed_turns;
    reply["frames"] = state->frames.size();
    return reply;
  }

  void listen() {
    while (!stopped) {
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int n = zmq_msg_recv(&msg, socket.get(), 0);
      if (n < 0) {
        zmq_msg_close(&msg);
        continue;
      }
      std::string response;
      try {
        const auto* data = static_cast<const char*>(zmq_msg_data(&msg));
        response = control(json::parse(data, data + n)).dump();
      } catch (const std::exception&) {
        response = R"({"status":"error","error":"invalid visual control request"})";
      }
      zmq_msg_close(&msg);
      if (zmq_send(socket.get(), response.data(), response.size(), 0) < 0) break;
    }
  }

  json stream(json body, const std::string& affinity, const AbortCheck& abort);
};

json ApiStage::stream(json body, const std::string& affinity, const AbortCheck& abort) {
  http::HttpRequest request;
  request.url = opt.base_url + "/chat/completions";
  request.no_proxy = opt.base_url.starts_with("http://");
  request.bearer = key;
  request.headers.emplace("Content-Type", "application/json");
  if (affinity.find_first_of("\r\n\0", 0, 3) != std::string::npos)
    throw ProtocolError("invalid session id");
  if (!affinity.empty()) request.headers.emplace("x-session-affinity", affinity);
  request.body = body.dump();
  request.timeout = std::chrono::milliseconds(opt.http_timeout_ms);
  request.require_content_type = "text/event-stream";
  request.stream_limit = 32u << 20;
  std::atomic<bool> cancel{false};
  request.cancel = &cancel;
  request.poll_cancel = [&] { if (abort()) cancel = true; };
  const auto start = Clock::now();
  auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
  std::string text;
  json result = {{"served_model", opt.model}};
  std::map<int, json> tools;
  bool done = false;
  auto emit = [&](const char* field, const std::string& value) {
    if (value.empty()) return;
    if (abort()) throw RequestAborted();
    if (!result.contains("ttft_ms")) result["ttft_ms"] = ms();
    emit_stage_stream(Value::Map{{field, value}});
  };
  http::SSEParser parser;
  auto event = [&](std::string_view data) {
    if (data == "[DONE]") {
      done = true;
      return false;
    }
    const auto packet = json::parse(data);
    if (packet.contains("error")) throw ProtocolError("upstream SSE error");
    if (packet.contains("model")) result["served_model"] = packet.at("model");
    if (packet.contains("usage") && packet.at("usage").is_object()) {
      const auto& usage = packet.at("usage");
      if (usage.contains("completion_tokens"))
        result["generated_token_count"] = result["tokens_generated"] = usage.at("completion_tokens");
      for (const char* field : {"prompt_tokens", "cached_tokens"})
        if (usage.contains(field)) result[field] = usage.at(field);
      if (usage.contains("prompt_tokens_details")) {
        const auto& details = usage.at("prompt_tokens_details");
        if (details.contains("cached_tokens")) result["cached_tokens"] = details.at("cached_tokens");
      }
    }
    if (!packet.contains("choices") || packet.at("choices").empty()) return true;
    const auto& choice = packet.at("choices").at(0);
    if (choice.contains("finish_reason") && choice.at("finish_reason").is_string())
      result["finish_reason"] = choice.at("finish_reason");
    if (!choice.contains("delta") || !choice.at("delta").is_object()) return true;
    const auto& delta = choice.at("delta");
    if (delta.contains("reasoning_content") && delta.at("reasoning_content").is_string())
      emit("thinking", delta.at("reasoning_content"));
    if (delta.contains("content") && delta.at("content").is_string()) {
      const auto& content = delta.at("content").get_ref<const std::string&>();
      emit("text", content);
      text += content;
    }
    if (delta.contains("tool_calls")) {
      for (const auto& part : delta.at("tool_calls")) {
        auto& call = tools[part.value("index", 0)];
        call["type"] = "function";
        if (part.contains("id") && part.at("id").is_string()) call["id"] = part.at("id");
        if (!part.contains("function")) continue;
        const auto& f = part.at("function");
        auto& fn = call["function"];
        if (fn.is_null()) fn = {{"name", ""}, {"arguments", ""}};
        for (const char* k : {"name", "arguments"})
          if (f.contains(k) && f.at(k).is_string()) fn[k].get_ref<std::string&>() += f.at(k);
      }
    }
    return true;
  };
  request.on_body = [&](std::string_view bytes) { return parser.feed(bytes, event); };
  try {
    struct ActiveTransfer {
      std::atomic<int64_t>& count;
      ~ActiveTransfer() { --count; }
    } transfer{active};
    ++active;
    if (abort()) throw RequestAborted();
    http::perform(request);
    if (!done) parser.finish(event);
  } catch (const client::Error& error) {
    if (cancel || abort()) throw RequestAborted();
    throw ProtocolError("upstream HTTP failure " + std::to_string(error.status()));
  } catch (const json::exception&) {
    throw ProtocolError("malformed upstream SSE");
  }
  if (abort()) throw RequestAborted();
  if (!done || !result.contains("finish_reason")) throw ProtocolError("incomplete upstream SSE");
  for (const auto& [index, call] : tools) {
    const auto& fn = call.at("function");
    json args = json::parse(fn.at("arguments").get_ref<const std::string&>(), nullptr, false);
    if (!args.is_object()) throw ProtocolError("invalid tool arguments");
    json cmd = {{"name", fn.at("name")}, {"args", std::move(args)}};
    const auto block = "<sky_cmd>" + cmd.dump() + "</sky_cmd>";
    emit("text", block);
    text += block;
    result["tool_calls"].push_back(call);
  }
  result["text"] = std::move(text);
  result["elapsed_ms"] = ms();
  return result;
}

Value ApiStage::compute(const Value& input, const AbortCheck& abort) {
  if (abort()) throw RequestAborted();
  auto in = value_to_json(input);
  const auto params = value_to_json(bound_request_params());
  const auto op = params.value("visual_session_op", "");
  const auto affinity = in.value("session_id", "");
  const auto sid = params.value("visual_session_id", affinity.empty() ? bound_request_id() : affinity);
  json messages = in.contains("messages") ? std::move(in["messages"]) : json::array();
  if (messages.empty()) messages.push_back({{"role", "user"}, {"content", in.value("text", "")}});
  auto& content = messages.back().at("content");
  std::string url = in.value("image_url", "");
  if (!url.empty()) append_image(messages.back(), url);
  if (content.is_array()) {
    for (const auto& part : content)
      if (part.value("type", "") == "image_url") url = part.at("image_url").at("url");
  }
  std::string system = params.value("visual_system_prompt", "");
  std::string tools = params.value("visual_tools_json", params.value("tools_json", ""));
  if (!op.empty() && op != "query") {
    json req = {{"op", op}, {"session_id", sid}, {"image_url", url}};
    if (!system.empty()) req["system_prompt"] = system;
    if (!tools.empty()) req["tools_json"] = tools;
    return Value::Map{{"text", control(req).dump()}, {"finish_reason", "stop"}};
  }

  std::shared_ptr<Session> state;
  json user;
  int64_t frames_before = 0;
  if (op == "query") {
    user = messages.back();
    if (user.at("content").is_array()) {
      auto& parts = user["content"];
      parts.erase(std::remove_if(parts.begin(), parts.end(), [](const json& part) {
        return part.value("type", "") == "image_url";
      }), parts.end());
    }
    std::lock_guard lock(mu);
    state = session(sid);
    frames_before = state->frames_ingested;
    if (system.empty()) system = state->system;
    if (tools.empty()) tools = state->tools;
    // Caller-supplied multi-turn messages already contain history.
    if (messages.size() == 1 && !state->history.empty()) {
      json history = state->history;
      history.push_back(std::move(messages.back()));
      messages = std::move(history);
    }
    if (!system.empty() && messages.front().value("role", "") != "system")
      messages.insert(messages.begin(), json{{"role", "system"}, {"content", system}});
    if (url.empty())
      for (const auto& frame : state->frames) append_image(messages.back(), frame);
  }
  json body = {{"model", opt.model}, {"stream", true}, {"stream_options", {{"include_usage", true}}},
               {"messages", std::move(messages)}};
  for (const char* field : {"temperature", "top_p", "seed", "max_tokens"})
    if (params.contains(field)) body[field] = params.at(field);
  if (params.contains("max_new_tokens")) body["max_tokens"] = params.at("max_new_tokens");
  const auto effort = params.value("reasoning_effort", opt.reasoning_effort);
  if (!effort.empty()) body["reasoning_effort"] = effort;
  if (!tools.empty()) {
    auto specs = json::parse(tools);
    if (!specs.is_array()) throw ProtocolError("tools_json must be an array");
    for (auto& tool : specs) {
      if (tool.contains("function")) continue;
      tool.erase("type");
      tool = json{{"type", "function"}, {"function", std::move(tool)}};
    }
    body["tools"] = std::move(specs);
  }

  json result;
  try {
    result = stream(std::move(body), affinity.empty() && state ? sid : affinity, abort);
  } catch (const RequestAborted&) {
    ++cancelled;
    throw;
  }
  if (state) {
    std::lock_guard lock(mu);
    if (abort()) throw RequestAborted();
    if (!url.empty() && frames_before == state->frames_ingested &&
        (state->frames.empty() || state->frames.back() != url))
      append(*state, url);
    state->system = std::move(system);
    state->tools = std::move(tools);
    state->history.push_back(std::move(user));
    state->history.push_back({{"role", "assistant"}, {"content", result.at("text")}});
    ++state->committed_turns;
    while (state->history.size() > kHistory) state->history.pop_front();
  }
  return json_to_value(result);
}
}  // namespace

CancellableComputeFn make_api_stage(ApiStageOptions options) {
  return [stage = std::make_shared<ApiStage>(std::move(options))](
             const Value& input, const AbortCheck& abort) {
    return stage->compute(input, abort);
  };
}
}  // namespace umminfer
