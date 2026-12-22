// SPDX-License-Identifier: Apache-2.0
// umm-native-stage-deepseek-v41: 100% pure C++/CUDA DeepSeek-V4.1-Flash-1214
// native stage binary speaking the EXACT same ZMQ/MessagePack Stage protocol
// and PR #1 `visual_shared` + `visual_live_append` control protocol as
// `umm-native-stage-inkling2` (zero gateway hacks; Ironclad Laws #1 & #4).
//
// Features:
//   - Full TP=1/TP=2/TP=4 NVSwitch multi-GPU execution (`--tp-gpus 3,4,5,6`)
//   - 40L CSA2 Sparse MLA + 384-expert MXFP4 MoE + 203 GB Host-RAM Engram
//   - 3-layer DSpark k=5 Markov speculative decoding (`--dspark 1` / `--mtp 1`)
//   - 32-layer Vision ViT + 2-layer Aligner + bounded multi-frame video decode
//   - Native 1214 reasoning effort control (`none|minimal|low|medium|high|max`
//     + hard max-thinking token cap with zero-empty-reply answer continuation)
//   - Parallel DSML tool-call parsing & `<think>` + `<｜point｜>`/`<｜box｜>`
//     filtering via the single strongly-typed `serve_detail::SkyTagStreamFilter`.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "deepseek_v41/engine.hpp"
#include "qwen38/video_input.hpp"
#include "serve/computer_dsl.hpp"
#include "stage_common.hpp"
#include "stage_kind.hpp"

#ifndef UMM_DSV41_FLAG_PARSE_ONLY
#include <cuda_runtime.h>
#include <zmq.h>

#include "common/stb_image.h"
#include "deepseek_v41/dsv41_tokenizer.hpp"
#include "kernel_reload_server.hpp"
#include "request_telemetry_stage.hpp"
#include "umminfer/pipeline/pipeline.hpp"
#endif

namespace umminfer::stage::dsv41_cli {

struct Dsv41StageConfig {
  std::string kind = "deepseek-v41";
  std::string model_dir;
  std::string name;
  std::string recv_endpoint;
  std::string coordinator_endpoint;
  std::string abort_endpoint;
  std::string control_endpoint;
  std::string tp_gpus_csv;
  std::vector<int> tp_gpus;
  std::vector<std::pair<std::string, std::string>> next_stages;
  std::vector<std::pair<std::string, std::string>> peer_stages;
  int gpu = 0;
  int max_new_tokens = 512;
  int max_seq = 1048576;
  bool enable_dspark = true;
  bool use_cuda_graph = true;
  std::string reasoning_effort = "low";
  int max_thinking_tokens = -1;  // -1 => derived from reasoning_effort
};

enum class ParseResult { kOk, kHelp, kError };

inline bool parse_bool_flag(const std::string& value, const char* option) {
  if (value == "1" || value == "true" || value == "on") return true;
  if (value == "0" || value == "false" || value == "off") return false;
  throw std::runtime_error(std::string("invalid ") + option + ": " + value);
}

inline std::vector<int> parse_tp_gpus_list(const std::string& text) {
  if (text.empty()) {
    throw std::runtime_error("invalid --tp-gpus: empty GPU list");
  }
  std::vector<int> out;
  size_t begin = 0;
  while (begin <= text.size()) {
    const size_t comma = text.find(',', begin);
    const std::string item = text.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin);
    if (item.empty() ||
        item.find_first_not_of("0123456789") != std::string::npos) {
      throw std::runtime_error("invalid --tp-gpus: " + text);
    }
    out.push_back(parse_stage_int(item, "--tp-gpus"));
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  if (out.size() != 1 && out.size() != 2 && out.size() != 4) {
    throw std::runtime_error(
        "invalid --tp-gpus: DeepSeek-V4.1 supports 1, 2, or 4 GPUs, got " +
        std::to_string(out.size()));
  }
  return out;
}

inline void print_usage(std::ostream& out) {
  out << "usage: umm-native-stage-deepseek-v41 --kind deepseek-v41 --model DIR "
         "--recv-endpoint EP --coordinator-endpoint EP --abort-endpoint EP "
         "[--name NAME] [--gpu N] [--tp-gpus CSV] [--max-new-tokens M] "
         "[--max-seq N] [--mtp 0|1] [--dspark 0|1] [--cuda-graph 0|1] "
         "[--effort none|minimal|low|medium|high|xhigh|max|F] "
         "[--reasoning-effort SPEC] [--max-thinking-tokens N] "
         "[--kernel-reload-endpoint EP] [--control-endpoint EP] "
         "[--next name=EP] [--peer name=EP]\n";
}

inline ParseResult parse_cli_flags(const std::vector<std::string>& args,
                                   Dsv41StageConfig& cfg, std::string& error) {
  try {
    bool saw_kind = false;
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& arg = args[i];
      if (arg == "--help" || arg == "-h") return ParseResult::kHelp;
      if (arg.rfind("--", 0) != 0 || i + 1 >= args.size()) {
        throw std::runtime_error("unexpected or valueless argument: " + arg);
      }
      const std::string key = arg.substr(2);
      const std::string val = args[++i];
      if (key == "kind") {
        saw_kind = true;
        cfg.kind = val;
      } else if (key == "model") {
        cfg.model_dir = val;
      } else if (key == "name") {
        cfg.name = val;
      } else if (key == "gpu") {
        cfg.gpu = parse_stage_int(val, "--gpu");
      } else if (key == "tp-gpus") {
        cfg.tp_gpus_csv = val;
        cfg.tp_gpus = parse_tp_gpus_list(val);
      } else if (key == "recv-endpoint") {
        cfg.recv_endpoint = val;
      } else if (key == "coordinator-endpoint") {
        cfg.coordinator_endpoint = val;
      } else if (key == "abort-endpoint") {
        cfg.abort_endpoint = val;
      } else if (key == "kernel-reload-endpoint" || key == "control-endpoint") {
        cfg.control_endpoint = val;
      } else if (key == "max-new-tokens") {
        cfg.max_new_tokens = parse_stage_int(val, "--max-new-tokens");
      } else if (key == "max-seq") {
        cfg.max_seq = parse_stage_int(val, "--max-seq");
      } else if (key == "mtp" || key == "dspark") {
        cfg.enable_dspark = parse_bool_flag(val, ("--" + key).c_str());
      } else if (key == "cuda-graph") {
        cfg.use_cuda_graph = parse_bool_flag(val, "--cuda-graph");
      } else if (key == "effort" || key == "reasoning-effort") {
        // Validate immediately against 1214 effort resolver.
        (void)deepseek_v41::resolve_reasoning_control(val);
        cfg.reasoning_effort = val;
      } else if (key == "max-thinking-tokens") {
        cfg.max_thinking_tokens = parse_stage_int(val, "--max-thinking-tokens");
      } else if (key == "next" || key == "peer") {
        const size_t eq = val.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == val.size()) {
          throw std::runtime_error("--" + key + " requires name=endpoint");
        }
        auto pair = std::make_pair(val.substr(0, eq), val.substr(eq + 1));
        if (key == "next") cfg.next_stages.push_back(std::move(pair));
        else cfg.peer_stages.push_back(std::move(pair));
      } else {
        throw std::runtime_error("unknown option: --" + key);
      }
    }

    if (saw_kind && cfg.kind != "deepseek-v41" && cfg.kind != "dsv41" &&
        cfg.kind != "deepseek_v41" && cfg.kind != "vlm") {
      throw std::runtime_error(
          "this executable implements --kind deepseek-v41, got '" + cfg.kind +
          "'");
    }
    if (cfg.model_dir.empty() || cfg.recv_endpoint.empty() ||
        cfg.coordinator_endpoint.empty() || cfg.abort_endpoint.empty()) {
      throw std::runtime_error(
          "missing required --model / --recv-endpoint / --coordinator-endpoint "
          "/ --abort-endpoint");
    }
    if (cfg.name.empty()) cfg.name = cfg.kind;
    if (!cfg.tp_gpus.empty()) cfg.gpu = cfg.tp_gpus[0];
    return ParseResult::kOk;
  } catch (const std::exception& e) {
    error = e.what();
    return ParseResult::kError;
  }
}

// Map shared frame_selection wire spec onto bounded FFmpeg video extractor.
inline qwen38::VideoFrameSelection dsv41_video_selection(
    const VideoFrameSelectionWork& selection) {
  qwen38::VideoFrameSelection out;
  out.policy = selection.temporal ? qwen38::VideoFramePolicy::kTemporal
                                  : qwen38::VideoFramePolicy::kUniform;
  out.max_frames = selection.max_frames;
  out.motion_threshold = selection.motion_threshold;
  out.scene_threshold = selection.scene_threshold;
  return out;
}

inline std::vector<deepseek_v41::ImageInput> dsv41_images_from_video_frames(
    const qwen38::DecodedVideoFrames& decoded) {
  std::vector<deepseek_v41::ImageInput> images;
  images.reserve(decoded.frames.size());
  for (const qwen38::VideoFrame& frame : decoded.frames) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.rgb.size() != static_cast<size_t>(frame.width) *
                                static_cast<size_t>(frame.height) * 3u) {
      throw ProtocolError("deepseek-v41 video frame has invalid RGB dimensions");
    }
    deepseek_v41::ImageInput img;
    img.width = frame.width;
    img.height = frame.height;
    img.rgb_hwc = frame.rgb;
    images.push_back(std::move(img));
  }
  if (images.empty()) {
    throw ProtocolError("deepseek-v41 video decode produced zero frames");
  }
  return images;
}

}  // namespace umminfer::stage::dsv41_cli

#ifndef UMM_DSV41_FLAG_PARSE_ONLY

namespace {

using namespace umminfer;
using namespace umminfer::stage;
using namespace umminfer::stage::dsv41_cli;
namespace dsv = umminfer::deepseek_v41;

std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false, std::memory_order_release); }

void ensure_ipc_parent(const std::string& endpoint) {
  constexpr std::string_view kPrefix = "ipc://";
  if (endpoint.rfind(kPrefix, 0) != 0) return;
  const size_t slash = endpoint.rfind('/');
  if (slash == std::string::npos || slash <= kPrefix.size()) return;
  const std::filesystem::path dir(
      endpoint.substr(kPrefix.size(), slash - kPrefix.size()));
  std::error_code ec;
  const bool existed = std::filesystem::exists(dir, ec);
  std::filesystem::create_directories(dir, ec);
  if (!existed && !ec) {
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace, ec);
  }
}

dsv::ImageInput decode_dsv41_image(const std::string& url) {
  const std::string bytes = load_image_bytes(url);
  int width = 0, height = 0, channels = 0;
  stbi_uc* pixels = stbi_load_from_memory(
      reinterpret_cast<const stbi_uc*>(bytes.data()),
      static_cast<int>(bytes.size()), &width, &height, &channels, 3);
  if (pixels == nullptr || width <= 0 || height <= 0) {
    throw ProtocolError(std::string("deepseek-v41 image decode failed: ") +
                        (stbi_failure_reason() ? stbi_failure_reason()
                                               : "invalid dimensions"));
  }
  dsv::ImageInput img;
  img.width = width;
  img.height = height;
  const size_t nbytes =
      static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
  img.rgb_hwc.assign(pixels, pixels + nbytes);
  stbi_image_free(pixels);
  return img;
}

void require_dsv41_paths(const std::string& model_dir) {
  const std::filesystem::path root(model_dir);
  for (const char* rel : {"config.json", "tokenizer.json"}) {
    std::error_code ec;
    if (!std::filesystem::exists(root / rel, ec)) {
      throw std::runtime_error("deepseek-v41 missing required path '" +
                               (root / rel).string() + "'");
    }
  }
}

// Convert OpenAI/Sky tool schema JSON array (from `sky_native_tool_specs_json()`)
// into strongly-typed `Dsv41ToolDef` entries for the 1214 chat template.
std::vector<dsv::Dsv41ToolDef> parse_tools_json_to_dsv41(
    const std::string& tools_json) {
  std::vector<dsv::Dsv41ToolDef> defs;
  if (tools_json.empty()) return defs;
  const auto arr = nlohmann::ordered_json::parse(tools_json, nullptr, false);
  if (!arr.is_array()) return defs;
  for (const auto& item : arr) {
    if (!item.is_object()) continue;
    const auto& fn = (item.contains("function") && item["function"].is_object())
                         ? item["function"]
                         : item;
    if (!fn.contains("name") || !fn["name"].is_string()) continue;
    dsv::Dsv41ToolDef td;
    td.name = fn["name"].get<std::string>();
    if (fn.contains("description") && fn["description"].is_string()) {
      td.description = fn["description"].get<std::string>();
    }
    if (fn.contains("parameters") && fn["parameters"].is_object()) {
      td.parameters = fn["parameters"];
    }
    defs.push_back(std::move(td));
  }
  return defs;
}

dsv::Dsv41ChatOptions make_chat_options(const dsv::ReasoningControl& rc,
                                        const std::string& tools_json,
                                        bool add_gen_prompt) {
  dsv::Dsv41ChatOptions opts;
  opts.thinking_mode =
      rc.thinking_enabled ? dsv::ThinkingMode::Thinking : dsv::ThinkingMode::Chat;
  opts.reasoning_effort = rc.effort_name;
  opts.reasoning_budget = rc.effort_budget;
  opts.add_generation_prompt = add_gen_prompt;
  opts.drop_thinking = true;
  opts.tools = parse_tools_json_to_dsv41(tools_json);
  return opts;
}

// Convert `std::vector<int32_t>` (tokenizer) <-> `std::vector<int>` (Engine).
std::vector<int> to_int_vec(const std::vector<int32_t>& src) {
  return std::vector<int>(src.begin(), src.end());
}

std::vector<int32_t> to_i32_vec(const std::vector<int>& src) {
  return std::vector<int32_t>(src.begin(), src.end());
}

std::vector<dsv::Dsv41ChatMessage> build_dsv41_messages(const OmniWork& input,
                                                        size_t visual_count) {
  std::vector<dsv::Dsv41ChatMessage> out;
  out.reserve(input.messages.size() + 1);
  bool any_marked = false;
  for (const auto& msg : input.messages) {
    if (msg.has_image || msg.has_video) {
      any_marked = true;
      break;
    }
  }
  size_t visuals_left = visual_count;
  for (size_t i = 0; i < input.messages.size(); ++i) {
    const auto& msg = input.messages[i];
    dsv::Dsv41ChatMessage cm;
    cm.role = msg.role;
    const bool marked = msg.has_image || msg.has_video;
    const bool attach_visual =
        visuals_left > 0 &&
        (marked || (!any_marked && i + 1 == input.messages.size()));
    if (attach_visual) {
      for (size_t k = 0; k < visuals_left; ++k) {
        dsv::Dsv41ContentBlock img_blk;
        img_blk.type = "image";
        cm.content_blocks.push_back(std::move(img_blk));
      }
      visuals_left = 0;
    }
    if (!msg.text.empty() || !attach_visual) {
      const bool interrupted_history =
          msg.role == "assistant" && msg.text.empty() && !attach_visual &&
          i + 1 < input.messages.size();
      const std::string txt = interrupted_history ? "[interrupted]" : msg.text;
      if (!cm.content_blocks.empty()) {
        dsv::Dsv41ContentBlock txt_blk;
        txt_blk.type = "text";
        txt_blk.text = txt;
        cm.content_blocks.push_back(std::move(txt_blk));
      } else {
        cm.content = txt;
      }
    }
    out.push_back(std::move(cm));
  }
  if (out.empty()) {
    dsv::Dsv41ChatMessage cm;
    cm.role = "user";
    if (visual_count > 0) {
      for (size_t k = 0; k < visual_count; ++k) {
        dsv::Dsv41ContentBlock img_blk;
        img_blk.type = "image";
        cm.content_blocks.push_back(std::move(img_blk));
      }
      dsv::Dsv41ContentBlock txt_blk;
      txt_blk.type = "text";
      txt_blk.text = input.text;
      cm.content_blocks.push_back(std::move(txt_blk));
    } else {
      cm.content = input.text;
    }
    out.push_back(std::move(cm));
  }
  return out;
}

// Build DeepSeek-V4.1-Flash-1214 system prefix IDs for a `visual_shared` session
// (exact 1214 BOS + <｜System｜> + Reasoning Effort + system prompt + ## Tools).
std::vector<int> build_visual_system_prefix_ids(
    const dsv::Dsv41Tokenizer& tokenizer, const std::string& sys_prompt,
    const std::string& tools_json, const dsv::ReasoningControl& rc) {
  dsv::Dsv41ChatMessage sys_msg;
  sys_msg.role = "system";
  sys_msg.content = sys_prompt;
  const auto opts =
      make_chat_options(rc, tools_json, /*add_gen_prompt=*/false);
  return to_int_vec(tokenizer.render_chat({sys_msg}, opts));
}

// Encode `text` and append to `dst`. Use `match_added_tokens=true` ONLY for
// trusted template control tags (e.g. `<tool_result>`/`</tool_result>`) and
// `match_added_tokens=false` for untrusted user/screen/tool payloads.
void append_encoded(std::vector<int>& dst, const dsv::Dsv41Tokenizer& tokenizer,
                    std::string_view text, bool match_added_tokens) {
  if (text.empty()) return;
  auto enc = tokenizer.encode(text, match_added_tokens);
  dst.insert(dst.end(), enc.begin(), enc.end());
}

// Build DeepSeek-V4.1-Flash-1214 frame-append token IDs (safe control-span
// encoding so untrusted screen text/AX metadata can never inject control tokens).
std::vector<int> build_visual_frame_ids(const dsv::Dsv41Tokenizer& tokenizer,
                                        const std::string& meta,
                                        bool is_tool_result) {
  std::vector<int> ids;
  ids.push_back(dsv::kUserTokenId);
  if (is_tool_result) {
    append_encoded(ids, tokenizer, "<tool_result>", /*match_added_tokens=*/true);
  }
  ids.push_back(dsv::kImageTokenId);
  if (!meta.empty()) {
    append_encoded(ids, tokenizer, "\n" + meta, /*match_added_tokens=*/false);
  }
  if (is_tool_result) {
    append_encoded(ids, tokenizer, "</tool_result>", /*match_added_tokens=*/true);
  }
  return ids;
}

// Build mid-decode live frame injection bridge IDs (closes active generation
// turn cleanly, injects fresh live screenshot + notice, re-opens direct
// </think> answer channel so raw chain-of-thought never leaks mid-speech!).
std::vector<int> build_live_mid_decode_ids(const dsv::Dsv41Tokenizer& tokenizer,
                                           const std::string& meta) {
  std::vector<int> ids;
  ids.push_back(dsv::kEosTokenId);
  ids.push_back(dsv::kUserTokenId);
  ids.push_back(dsv::kImageTokenId);
  std::string note = "\n[CURRENT SCREEN UPDATED LIVE";
  if (!meta.empty()) note += ": " + meta;
  note +=
      "] The screen just changed! Immediately acknowledge this new frame's "
      "content in the user's language and continue responding.";
  auto nids = tokenizer.encode(note, /*match_added_tokens=*/false);
  ids.insert(ids.end(), nids.begin(), nids.end());
  ids.push_back(dsv::kAssistantTokenId);
  ids.push_back(dsv::kThinkEndId);  // Direct visible continuation (no re-think)
  return ids;
}

nlohmann::json visual_stats_to_json(
    const dsv::Engine::StreamVisualMemoryStats& st) {
  return nlohmann::json{
      {"session_id", st.session_id},
      {"frames_ingested", st.frames_ingested},
      {"cur_tokens", st.cur_tokens},
      {"rope_offset", st.rope_offset},
      {"prefix_tokens", st.prefix_tokens},
      {"budget_tokens", st.budget_tokens},
      {"compactions", st.compactions},
      {"evicted_tokens", st.evicted_tokens},
      {"over_base_max", st.over_base_max},
      {"last_vision_ms", st.last_vision_ms},
      {"last_prefill_ms", st.last_prefill_ms},
      {"last_compact_ms", st.last_compact_ms},
      {"last_entropy_mass", st.last_entropy_mass},
      {"committed_turns", st.committed_turns},
      {"resident_tier", st.resident_tier},
      {"offload_bytes", st.offload_bytes},
      {"last_offload_ms", st.last_offload_ms},
      {"last_reload_ms", st.last_reload_ms},
      {"live_frames_injected", st.live_frames_injected},
      {"stage", "deepseek-v41"},
  };
}

// Background ZMQ REP control listener matching `InklingControlServer` 100%:
//   - status
//   - preload_prefix
//   - visual_session_stats
//   - visual_live_append (full-duplex non-blocking live video append!)
//   - visual_session_offload
class Dsv41ControlServer {
 public:
  Dsv41ControlServer(
      std::shared_ptr<dsv::Engine> engine,
      std::shared_ptr<dsv::Dsv41Tokenizer> tokenizer,
      std::shared_ptr<std::mutex> engine_mu,
      std::shared_ptr<std::unordered_set<std::string>> session_needs_eos,
      std::string endpoint, int gpu, bool use_dspark,
      dsv::ReasoningControl default_rc)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        engine_mu_(std::move(engine_mu)),
        session_needs_eos_(std::move(session_needs_eos)),
        endpoint_(std::move(endpoint)),
        gpu_(gpu),
        use_dspark_(use_dspark),
        default_rc_(std::move(default_rc)) {
    if (!is_safe_local_reload_endpoint(endpoint_)) {
      throw std::runtime_error(
          "--kernel-reload-endpoint must use ipc:// or tcp://127.0.0.1:PORT");
    }
    ensure_ipc_parent(endpoint_);
    ctx_ = zmq_ctx_new();
    sock_ = zmq_socket(ctx_, ZMQ_REP);
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    if (zmq_bind(sock_, endpoint_.c_str()) != 0) {
      const std::string err = zmq_strerror(zmq_errno());
      zmq_close(sock_);
      zmq_ctx_term(ctx_);
      sock_ = nullptr;
      ctx_ = nullptr;
      throw std::runtime_error("failed to bind control endpoint " + endpoint_ +
                               ": " + err);
    }
    thread_ = std::thread([this] { run(); });
    std::cerr << "deepseek-v41 control plane listening on " << endpoint_
              << std::endl;
  }

  ~Dsv41ControlServer() {
    stop_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
  }

  Dsv41ControlServer(const Dsv41ControlServer&) = delete;
  Dsv41ControlServer& operator=(const Dsv41ControlServer&) = delete;

 private:
  void run() {
    (void)cudaSetDevice(gpu_);
    zmq_pollitem_t item{sock_, 0, ZMQ_POLLIN, 0};
    while (!stop_.load(std::memory_order_acquire)) {
      const int rc = zmq_poll(&item, 1, 50);
      if (rc <= 0 || !(item.revents & ZMQ_POLLIN)) continue;
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int n = zmq_msg_recv(&msg, sock_, 0);
      std::string body;
      if (n > 0) {
        body.assign(static_cast<const char*>(zmq_msg_data(&msg)),
                    static_cast<size_t>(n));
      }
      zmq_msg_close(&msg);

      nlohmann::json reply;
      try {
        const auto req = nlohmann::json::parse(body);
        const std::string op = req.value("op", "");
        if (op == "status") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = nlohmann::json::parse(engine_->status_json());
          reply["stage"] = "deepseek-v41";
          reply["reasoning_effort"] = default_rc_.effort_name;
          reply["thinking_mode"] = default_rc_.thinking_mode;
          reply["max_thinking_tokens"] = default_rc_.max_thinking_tokens;
        } else if (op == "preload_prefix") {
          const std::string prompt = req.value("prompt", "");
          dsv::Dsv41ChatMessage cm;
          cm.role = req.value("role", "system");
          cm.content = prompt;
          const auto opts = make_chat_options(default_rc_, "", false);
          const auto ids = to_int_vec(tokenizer_->render_chat({cm}, opts));
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const int cached = engine_->preload_prefix(ids, use_dspark_);
          reply = {{"status", "ok"},
                   {"cached_tokens", cached},
                   {"prompt_tokens", static_cast<int>(ids.size())},
                   {"stage", "deepseek-v41"}};
        } else if (op == "visual_session_stats") {
          const std::string sid = req.value("session_id", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto st = engine_->stream_visual_stats(sid);
          reply = visual_stats_to_json(st);
          reply["status"] = st.session_id.empty() ? "not_found" : "ok";
        } else if (op == "visual_live_append") {
          const std::string sid = req.value("session_id", "");
          const std::string image_url = req.value("image_url", "");
          const std::string meta = req.value("meta", "[Live video frame]");
          const std::string sys_prompt = req.value(
              "system_prompt",
              "You are a real-time multimodal assistant watching the user's live screen.");
          const std::string tools_json = req.value("tools_json", "");
          const int64_t frame_seq = req.value("frame_seq", int64_t{0});
          if (sid.empty() || image_url.empty()) {
            throw std::runtime_error(
                "visual_live_append requires non-empty session_id and image_url");
          }
          const dsv::ImageInput frame_img = decode_dsv41_image(image_url);
          auto idle_ids = build_visual_frame_ids(*tokenizer_, meta, false);
          const auto live_ids = build_live_mid_decode_ids(*tokenizer_, meta);

          const bool wait_idle = req.value("wait_idle", false);
          std::unique_lock<std::mutex> lk(*engine_mu_, std::defer_lock);
          if (wait_idle) lk.lock();
          else (void)lk.try_lock();
          if (lk.owns_lock()) {
            if (engine_->stream_visual_stats(sid).session_id.empty()) {
              dsv::ReasoningControl append_rc = default_rc_;
              const std::string req_effort = req.value("reasoning_effort", "");
              if (!req_effort.empty()) {
                append_rc = dsv::resolve_reasoning_control(req_effort);
              }
              const auto sys_ids = build_visual_system_prefix_ids(
                  *tokenizer_, sys_prompt, tools_json, append_rc);
              dsv::Engine::StreamVisualMemoryConfig cfg;
              int req_budget = req.value("budget_tokens", 131072);
              cfg.budget_tokens = std::max(2048, req_budget);
              cfg.recent_window = std::clamp(cfg.budget_tokens / 4, 1024, 32768);
              cfg.min_recent_visual_chunks =
                  (cfg.budget_tokens >= 131072)
                      ? 16
                      : ((cfg.budget_tokens >= 32768)
                             ? 8
                             : ((cfg.budget_tokens >= 8192) ? 2 : 1));
              cfg.sink_tokens = 8;
              cfg.nonvis_scale = (cfg.budget_tokens >= 8192) ? 1.0f : 0.0f;
              cfg.shared_all = true;
              engine_->stream_visual_reset(sid, sys_ids, cfg);
              session_needs_eos_->erase(sid);
            } else if (session_needs_eos_->erase(sid) > 0) {
              idle_ids.insert(idle_ids.begin(), dsv::kEosTokenId);
            }
            const auto st =
                engine_->stream_visual_append_frame(sid, idle_ids, frame_img);
            reply = visual_stats_to_json(st);
            reply["status"] = "ok";
            reply["mode"] = "idle_direct";
            reply["frame_seq"] = frame_seq;
          } else {
            const uint64_t seq =
                engine_->enqueue_live_visual_frame(sid, live_ids, frame_img);
            reply = {
                {"status", "ok"},
                {"mode", "live_mid_decode_queued"},
                {"session_id", sid},
                {"frame_seq", frame_seq},
                {"seq", seq},
                {"stage", "deepseek-v41"},
            };
          }
        } else if (op == "visual_session_offload") {
          const std::string sid = req.value("session_id", "");
          const bool spill_l3 = req.value("spill_to_l3", false);
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto st = engine_->stream_visual_offload(sid, spill_l3);
          reply = {
              {"status", "ok"},
              {"session_id", st.session_id},
              {"cur_tokens", st.cur_tokens},
              {"committed_turns", st.committed_turns},
              {"resident_tier", st.resident_tier},
              {"offload_bytes", st.offload_bytes},
              {"last_offload_ms", st.last_offload_ms},
              {"stage", "deepseek-v41"},
          };
        } else {
          reply = {{"status", "rejected"},
                   {"committed", false},
                   {"error", "unsupported op: " + op}};
        }
      } catch (const std::exception& e) {
        reply = {{"status", "rejected"},
                 {"committed", false},
                 {"error", e.what()}};
      }

      const std::string out = reply.dump();
      zmq_send(sock_, out.data(), out.size(), 0);
    }
  }

  std::shared_ptr<dsv::Engine> engine_;
  std::shared_ptr<dsv::Dsv41Tokenizer> tokenizer_;
  std::shared_ptr<std::mutex> engine_mu_;
  std::shared_ptr<std::unordered_set<std::string>> session_needs_eos_;
  std::string endpoint_;
  int gpu_ = 0;
  bool use_dspark_ = true;
  dsv::ReasoningControl default_rc_;
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// Repetition-loop detector tuned for structured DSML/tool-calling models:
// requires >= 3x repeats for short/medium spans (6..32 tokens), >= 4x for tiny
// spans (3..5 tokens), and 2x only for long loops (>= 32 tokens) so repeated
// structured clauses never get falsely truncated.
size_t detect_repeat_tail(const std::vector<int>& ids) {
  const size_t n = ids.size();
  const size_t max_k2 = std::min<size_t>(64, n / 2);
  for (size_t k = 32; k <= max_k2; ++k) {
    bool match = true;
    for (size_t j = 0; j < k; ++j) {
      if (ids[n - k + j] != ids[n - 2 * k + j]) {
        match = false;
        break;
      }
    }
    if (match) return k;
  }
  const size_t max_k3 = std::min<size_t>(32, n / 3);
  for (size_t k = 6; k <= max_k3; ++k) {
    bool match = true;
    for (size_t j = 0; j < k; ++j) {
      const int a = ids[n - k + j];
      if (a != ids[n - 2 * k + j] || a != ids[n - 3 * k + j]) {
        match = false;
        break;
      }
    }
    if (match) return k;
  }
  const size_t max_k4 = std::min<size_t>(5, n / 4);
  for (size_t k = 3; k <= max_k4; ++k) {
    bool match = true;
    for (size_t j = 0; j < k; ++j) {
      const int a = ids[n - k + j];
      if (a != ids[n - 2 * k + j] || a != ids[n - 3 * k + j] ||
          a != ids[n - 4 * k + j]) {
        match = false;
        break;
      }
    }
    if (match) return k;
  }
  return 0;
}

// Runaway-loop detector for inside open structured tool tags
// (`<｜DSML｜ calls>` / `<tool_call>` / `<sky_cmd>`):
//   - k in [24, 180]: 3 consecutive identical spans (catches multi-stroke
//     rectangle/box loops of 50-160 tokens immediately at ~180 tokens instead
//     of running away to 1536 tokens and poisoning visual_shared KV)
//   - k in [8, 23]:   4 consecutive identical spans (catches 1-2 stroke loops)
//   - k in [3, 7]:    6 consecutive identical spans (catches tiny `[0,0,...]` loops)
size_t detect_repeat_tail_in_tag(const std::vector<int>& ids) {
  const size_t n = ids.size();
  auto check_range = [&](size_t min_k, size_t max_k_cap,
                         size_t reps) -> size_t {
    const size_t max_k = std::min<size_t>(max_k_cap, n / reps);
    for (size_t k = min_k; k <= max_k; ++k) {
      bool match = true;
      for (size_t j = 0; j < k; ++j) {
        const int a = ids[n - k + j];
        for (size_t rep = 2; rep <= reps; ++rep) {
          if (ids[n - rep * k + j] != a) {
            match = false;
            break;
          }
        }
        if (!match) break;
      }
      if (match) return k;
    }
    return 0;
  };
  if (size_t k = check_range(24, 180, 3); k > 0) return k;
  if (size_t k = check_range(8, 23, 4); k > 0) return k;
  if (size_t k = check_range(3, 7, 6); k > 0) return k;
  return 0;
}

// Resolve per-request ReasoningControl (allows realtime/API callers to override
// `reasoning_effort` or `max_thinking_tokens` per request).
dsv::ReasoningControl resolve_request_reasoning(
    const Value::Map& params, const dsv::ReasoningControl& stage_default) {
  std::string spec = stage_default.effort_name;
  bool request_named_effort = false;
  if (auto it = params.find("reasoning_effort"); it != params.end()) {
    if (it->second.is_str()) spec = it->second.as_str();
    else if (it->second.is_int()) spec = std::to_string(it->second.as_int());
    else if (it->second.is_float()) spec = std::to_string(it->second.as_double());
    request_named_effort = true;
  } else if (auto it2 = params.find("thinking_mode");
             it2 != params.end() && it2->second.is_str()) {
    if (it2->second.as_str() == "chat" || it2->second.as_str() == "none") {
      spec = "none";
      request_named_effort = true;
    }
  }
  // A request-named level owns its canonical cap (minimal=128, ...); only an
  // explicit per-request max_thinking_tokens overrides it. With no request
  // effort, preserve the stage CLI-derived default cap.
  int max_think = -1;
  if (auto it = params.find("max_thinking_tokens");
      it != params.end() && it->second.is_int()) {
    max_think = std::clamp(static_cast<int>(it->second.as_int()), 0, 8192);
  } else if (!request_named_effort) {
    max_think = stage_default.max_thinking_tokens;
  }
  return dsv::resolve_reasoning_control(spec, max_think);
}

CancellableComputeFn make_dsv41_compute(const Dsv41StageConfig& cfg) {
  require_dsv41_paths(cfg.model_dir);
  const int gpu = cfg.gpu;
  const int max_seq = cfg.max_seq > 0 ? cfg.max_seq : 1048576;
  const int default_tokens = cfg.max_new_tokens > 0 ? cfg.max_new_tokens : 512;
  const bool use_dspark = cfg.enable_dspark;
  const dsv::ReasoningControl default_rc = dsv::resolve_reasoning_control(
      cfg.reasoning_effort, cfg.max_thinking_tokens);

  auto tokenizer = std::make_shared<dsv::Dsv41Tokenizer>(cfg.model_dir);
  std::shared_ptr<dsv::Engine> engine;
  if (cfg.tp_gpus.size() >= 2) {
    engine = std::make_shared<dsv::Engine>(cfg.model_dir, cfg.tp_gpus, max_seq,
                                           use_dspark, cfg.use_cuda_graph);
    std::cerr << "deepseek-v41 Full-Model NVSwitch TP enabled world_size="
              << engine->tp_world_size() << " tp_gpus=" << cfg.tp_gpus_csv
              << " dspark=" << (engine->dspark_loaded() ? 1 : 0)
              << " engram=" << (engine->engram_loaded() ? 1 : 0) << std::endl;
  } else {
    engine = std::make_shared<dsv::Engine>(cfg.model_dir, gpu, max_seq,
                                           use_dspark, cfg.use_cuda_graph);
    std::cerr << "deepseek-v41 single-GPU ready gpu=" << gpu
              << " dspark=" << (engine->dspark_loaded() ? 1 : 0)
              << " engram=" << (engine->engram_loaded() ? 1 : 0) << std::endl;
  }
  auto engine_mu = std::make_shared<std::mutex>();
  auto session_needs_eos = std::make_shared<std::unordered_set<std::string>>();

  std::shared_ptr<Dsv41ControlServer> control_server;
  if (!cfg.control_endpoint.empty()) {
    control_server = std::make_shared<Dsv41ControlServer>(
        engine, tokenizer, engine_mu, session_needs_eos, cfg.control_endpoint,
        gpu, use_dspark, default_rc);
  }

  return [tokenizer, engine, engine_mu, session_needs_eos, control_server, gpu,
          max_seq, default_tokens, use_dspark,
          default_rc](const Value& work, const AbortCheck& aborted) {
    (void)control_server;
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    }
    AbortTracker tracker(aborted);
    if (tracker()) {
      log_stage_abort("deepseek-v41", use_dspark ? "dspark" : "graph", req_id,
                      "before_generate", tracker, started);
      throw RequestAborted("aborted before deepseek-v41 generate");
    }

    const OmniWork input = parse_qwen38_work(work);
    const Value::Map& params = bound_request_params();
    const int max_new_tokens =
        resolve_max_new_tokens(params, default_tokens, max_seq);
    const SamplingParams sp = parse_sampling_params(params);
    dsv::SamplingOptions sampling;
    sampling.temperature = sp.temperature;
    sampling.top_p = sp.top_p;
    if (auto it = params.find("min_p"); it != params.end()) {
      if (it->second.is_float()) {
        sampling.min_p = std::clamp(static_cast<float>(it->second.as_double()),
                                    0.0f, 0.99f);
      } else if (it->second.is_int()) {
        sampling.min_p = std::clamp(static_cast<float>(it->second.as_int()),
                                    0.0f, 0.99f);
      }
    }
    sampling.seed = sp.seed;
    sampling.has_seed = sp.has_seed;
    const dsv::ReasoningControl rc = resolve_request_reasoning(params, default_rc);

    auto param_str = [&](const char* k,
                         const std::string& def = "") -> std::string {
      auto it = params.find(k);
      if (it != params.end() && it->second.is_str()) return it->second.as_str();
      return def;
    };
    auto param_int = [&](const char* k, int def) -> int {
      auto it = params.find(k);
      if (it != params.end() && it->second.is_int()) {
        return static_cast<int>(it->second.as_int());
      }
      return def;
    };
    auto param_bool = [&](const char* k, bool def) -> bool {
      auto it = params.find(k);
      if (it == params.end()) return def;
      if (it->second.is_bool()) return it->second.as_bool();
      if (it->second.is_int()) return it->second.as_int() != 0;
      if (it->second.is_str()) {
        const std::string& s = it->second.as_str();
        return s == "1" || s == "true" || s == "on";
      }
      return def;
    };
    auto param_float = [&](const char* k, float def) -> float {
      auto it = params.find(k);
      if (it != params.end() &&
          (it->second.is_float() || it->second.is_int())) {
        return static_cast<float>(it->second.as_double());
      }
      return def;
    };

    const bool stream_thinking = param_bool("stream_thinking", false);
    const StreamFn stream = bound_stream_fn();
    auto emit_stream_text = [&](const std::string& out_chunk) {
      if (out_chunk.empty()) return;
      Value::Map chunk;
      chunk["text"] = Value(out_chunk);
      Value value(std::move(chunk));
      if (stream) stream(req_id, std::move(value));
      else emit_stage_stream(std::move(value));
    };
    auto emit_stream_thinking = [&](const std::string& out_chunk) {
      if (out_chunk.empty()) return;
      Value::Map chunk;
      chunk["thinking"] = Value(out_chunk);
      Value value(std::move(chunk));
      if (stream) stream(req_id, std::move(value));
      else emit_stage_stream(std::move(value));
    };

    // ---- PR #1 `visual_shared` streaming visual KV operations ---------------
    const std::string vs_op = param_str("visual_session_op");
    if (!vs_op.empty()) {
      const std::string sid = param_str("visual_session_id", req_id);
      auto make_vs_cfg = [&]() {
        dsv::Engine::StreamVisualMemoryConfig vcfg;
        const int full_default = std::max(1024, max_seq - 4096);
        int req_budget = param_int("visual_budget_tokens", 131072);
        vcfg.budget_tokens = std::clamp(req_budget, 2048, full_default);
        const int default_recent =
            std::clamp(vcfg.budget_tokens / 4, 1024, 32768);
        vcfg.recent_window = param_int("visual_recent_window", default_recent);
        const int default_min_frames =
            (vcfg.budget_tokens >= 131072)
                ? 16
                : ((vcfg.budget_tokens >= 32768)
                       ? 8
                       : ((vcfg.budget_tokens >= 8192) ? 2 : 1));
        vcfg.min_recent_visual_chunks = param_int(
            "visual_min_recent_frames", default_min_frames);
        vcfg.sink_tokens = param_int("visual_sink_tokens", 8);
        vcfg.nonvis_scale = param_float("visual_nonvis_scale",
                                        vcfg.budget_tokens >= 8192 ? 1.0f : 0.0f);
        vcfg.vnorm_pow = param_float("visual_vnorm_pow", 1.0f);
        vcfg.gate_pow = param_float("visual_gate_pow", 1.0f);
        vcfg.snorm_pow = param_float("visual_snorm_pow", 0.5f);
        vcfg.shared_all = true;
        return vcfg;
      };
      auto build_sys_ids = [&]() {
        std::string sys = param_str("visual_system_prompt", input.text);
        if (sys.empty()) {
          for (const auto& m : input.messages) {
            if (m.role == "system" && !m.text.empty()) {
              sys = m.text;
              break;
            }
          }
        }
        if (sys.empty()) {
          sys = "You are a real-time macOS computer assistant watching the "
                "user's live screen.";
        }
        return build_visual_system_prefix_ids(
            *tokenizer, sys, param_str("visual_tools_json"), rc);
      };

      if (vs_op == "drop") {
        std::lock_guard<std::mutex> lock(*engine_mu);
        engine->stream_visual_drop(sid);
        session_needs_eos->erase(sid);
        return omni_result("{\"dropped\":true}", 0, 0.0, 0.0, "stop");
      }
      if (vs_op == "offload") {
        const bool spill_l3 = param_bool("spill_to_l3", false);
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_offload(sid, spill_l3);
        return omni_result(visual_stats_to_json(st).dump(), 0,
                           st.last_offload_ms, 0.0, "stop");
      }
      if (vs_op == "fork") {
        const std::string src_sid = param_str("visual_src_session_id");
        if (src_sid.empty()) {
          throw ProtocolError("visual_session_op=fork requires visual_src_session_id");
        }
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_fork(src_sid, sid);
        return omni_result(visual_stats_to_json(st).dump(), 0,
                           st.last_prefill_ms, 0.0, "stop");
      }
      if (vs_op == "reset") {
        const auto sys_ids = build_sys_ids();
        const auto vcfg = make_vs_cfg();
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_reset(sid, sys_ids, vcfg);
        session_needs_eos->erase(sid);
        return omni_result(visual_stats_to_json(st).dump(), 0,
                           st.last_prefill_ms, 0.0, "stop");
      }
      if (vs_op == "append_text") {
        std::string txt = input.text;
        if (txt.empty() && !input.messages.empty()) txt = input.messages.back().text;
        if (txt.empty()) {
          throw ProtocolError("visual_session_op=append_text requires text");
        }
        std::vector<int> t_ids;
        t_ids.push_back(dsv::kUserTokenId);
        append_encoded(t_ids, *tokenizer, txt, /*match_added_tokens=*/false);
        std::lock_guard<std::mutex> lock(*engine_mu);
        if (engine->stream_visual_stats(sid).session_id.empty()) {
          engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
          session_needs_eos->erase(sid);
        } else if (session_needs_eos->erase(sid) > 0) {
          t_ids.insert(t_ids.begin(), dsv::kEosTokenId);
        }
        const auto st = engine->stream_visual_append_text(sid, t_ids);
        return omni_result(visual_stats_to_json(st).dump(), 0,
                           st.last_prefill_ms, 0.0, "stop");
      }
      if (vs_op == "append_frame") {
        if (input.image_url.empty()) {
          throw ProtocolError("visual_session_op=append_frame requires image_url");
        }
        const dsv::ImageInput frame_img = decode_dsv41_image(input.image_url);
        const std::string meta =
            !input.text.empty() ? input.text
                                : param_str("visual_frame_meta", "[Live screen frame]");
        auto frame_ids = build_visual_frame_ids(*tokenizer, meta, false);
        std::lock_guard<std::mutex> lock(*engine_mu);
        if (engine->stream_visual_stats(sid).session_id.empty()) {
          engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
          session_needs_eos->erase(sid);
        } else if (session_needs_eos->erase(sid) > 0) {
          frame_ids.insert(frame_ids.begin(), dsv::kEosTokenId);
        }
        const auto st =
            engine->stream_visual_append_frame(sid, frame_ids, frame_img);
        return omni_result(visual_stats_to_json(st).dump(), 0,
                           st.last_prefill_ms, 0.0, "stop");
      }
      if (vs_op == "query") {
        dsv::ImageInput attached_img;
        bool has_attached = false;
        if (!input.image_url.empty()) {
          attached_img = decode_dsv41_image(input.image_url);
          has_attached = true;
        }
        std::vector<std::pair<std::string, std::string>> turns;
        for (const auto& msg : input.messages) {
          if (msg.role == "system" || msg.text.empty()) continue;
          if (msg.role == "user" || msg.role == "assistant" || msg.role == "tool") {
            turns.emplace_back(msg.role, msg.text);
          }
        }
        if (turns.empty()) {
          turns.emplace_back("user",
                             input.text.empty()
                                 ? "Describe what you see and take the next step."
                                 : input.text);
        } else if (!input.text.empty() && turns.back().first != "user" &&
                   turns.back().first != "tool") {
          turns.emplace_back("user", input.text);
        }
        const bool stream_commit = param_bool("visual_stream_commit", true);
        const bool close_aborted_tool =
            param_bool("visual_close_aborted_tool", false);
        const bool close_aborted_think =
            param_bool("visual_close_aborted_think", false);
        const std::string vs_meta = param_str("visual_frame_meta");
        const std::string vs_tools = param_str("visual_tools_json");
        const std::string vs_tool_name = param_str("visual_tool_name");
        const bool has_native_tools = !vs_tools.empty();

        // Single strongly-typed streaming filter (handles <think>, parallel DSML,
        // <tool_call>, <sky_cmd>, and native <｜ref｜>/<｜point｜>/<｜box｜>).
        serve_detail::SkyTagStreamFilter sky_filter;
        sky_filter.set_initial_in_thinking(rc.thinking_enabled);
        bool in_thinking = rc.thinking_enabled;
        int thinking_tokens = 0;
        bool thinking_capped = false;
        bool visible_cap_reached = false;
        bool degenerate_tool_loop = false;
        bool degenerate_loop_failed = false;
        bool suppress_think_stream = false;
        int open_tag_invoke_count = 0;
        std::string invoke_scan_tail;
        std::string pending_utf8;
        std::string pending_think_utf8;
        std::string visible_accum;
        std::vector<int> visible_ids;
        bool seen_non_ws_visible = false;
        std::string raw_visible_dbg;
        // TTFT: stage compute entry (~ZMQ recv) -> first non-empty visible text
        // chunk handed to the stream sink. -1 when no visible token was emitted.
        double first_visible_ttft_ms = -1.0;
        const auto ttft_start = started;

        auto flush_think_utf8 = [&](bool flush_all) {
          if (!stream_thinking || suppress_think_stream ||
              pending_think_utf8.empty()) {
            if (flush_all) pending_think_utf8.clear();
            return;
          }
          if (flush_all) {
            emit_stream_thinking(pending_think_utf8);
            pending_think_utf8.clear();
            return;
          }
          const size_t safe = utf8_complete_prefix(pending_think_utf8);
          if (safe > 0) {
            emit_stream_thinking(pending_think_utf8.substr(0, safe));
            pending_think_utf8.erase(0, safe);
          }
        };

        auto emit_token = [&](int id) -> bool {
          if (tracker()) return false;
          if (id == dsv::kThinkStartId) {
            in_thinking = true;
            return true;
          }
          if (id == dsv::kThinkEndId) {
            flush_think_utf8(/*flush_all=*/true);
            in_thinking = false;
            (void)sky_filter.feed("</think>");
            return true;
          }
          if (in_thinking) {
            ++thinking_tokens;
            if (stream_thinking && !suppress_think_stream) {
              pending_think_utf8 +=
                  tokenizer->decode_one(id, /*skip_special=*/true);
              flush_think_utf8(/*flush_all=*/false);
            }
            if (rc.max_thinking_tokens > 0 &&
                thinking_tokens >= rc.max_thinking_tokens) {
              flush_think_utf8(/*flush_all=*/true);
              thinking_capped = true;
              visible_cap_reached = true;
              return false;
            }
            return true;
          }
          visible_ids.push_back(id);
          // Preserve DSML / grounding special tokens when decoding so
          // SkyTagStreamFilter sees exact `<｜DSML｜ calls>` and `<｜box｜>`.
          const bool keep_markup =
              (id == dsv::kDsmlTokenId ||
               (id >= dsv::kPolygonEndId && id <= dsv::kRefStartId));
          pending_utf8 += tokenizer->decode_one(id, /*skip_special=*/!keep_markup);
          const size_t safe = utf8_complete_prefix(pending_utf8);
          if (safe > 0) {
            const std::string chunk_str = pending_utf8.substr(0, safe);
            pending_utf8.erase(0, safe);
            if (raw_visible_dbg.size() < 240) {
              raw_visible_dbg.append(
                  chunk_str, 0,
                  std::min(chunk_str.size(), 240 - raw_visible_dbg.size()));
            }
            const std::string vis = sky_filter.feed(chunk_str);
            if (sky_filter.in_structured_tag()) {
              invoke_scan_tail.append(chunk_str);
              size_t ipos = 0;
              while ((ipos = invoke_scan_tail.find("invoke name=", ipos)) !=
                     std::string::npos) {
                ++open_tag_invoke_count;
                ipos += 12;
              }
              if (invoke_scan_tail.size() > 24) {
                invoke_scan_tail.erase(0, invoke_scan_tail.size() - 24);
              }
            } else {
              open_tag_invoke_count = 0;
              invoke_scan_tail.clear();
            }
            if (!vis.empty()) {
              if (!seen_non_ws_visible &&
                  !serve_detail::trim_ascii(vis).empty()) {
                seen_non_ws_visible = true;
              }
              if (seen_non_ws_visible) {
                visible_accum += vis;
                if (first_visible_ttft_ms < 0.0) {
                  first_visible_ttft_ms =
                      std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - ttft_start)
                          .count();
                }
                emit_stream_text(vis);
              }
            }
          }
          // Normal prose runs tight repeat cutoff; inside open structured tool
          // tags, run the multi-range runaway brake AND roll back GPU KV so
          // degenerate repetitive JSON loops NEVER poison visual_shared KV.
          const bool in_tag = sky_filter.in_structured_tag();
          // Catch escalating non-identical parallel multi-call loops (e.g. 25x
          // x+=80 text labels inside one tag) well before hitting 1536 tokens.
          if (in_tag && open_tag_invoke_count > 32) {
            visible_cap_reached = true;
            degenerate_tool_loop = true;
            return false;
          }
          const size_t rep_k = in_tag
                                   ? detect_repeat_tail_in_tag(visible_ids)
                                   : detect_repeat_tail(visible_ids);
          if (rep_k > 0) {
            visible_ids.resize(visible_ids.size() - rep_k);
            visible_cap_reached = true;
            if (in_tag) {
              degenerate_tool_loop = true;
            }
            return false;
          }
          // Bounded completion headroom while inside an open structured tool
          // tag (`<｜DSML｜ calls>`, `<tool_call>`, `<sky_cmd>`) so complex
          // tool payloads (e.g. multi-stroke `draw_strokes`) are NEVER chopped
          // mid-JSON by a small prose `max_new_tokens` (e.g. 256). If we still
          // hit the hard cap mid-tag, roll back KV instead of committing broken
          // truncated JSON into visual_shared!
          const int tool_tag_cap = std::max(
              max_new_tokens, std::min(max_new_tokens + 1024, 1536));
          const int active_cap = in_tag ? tool_tag_cap : max_new_tokens;
          if (static_cast<int>(visible_ids.size()) >= active_cap) {
            visible_cap_reached = true;
            if (in_tag) {
              degenerate_tool_loop = true;
            }
            return false;
          }
          return true;
        };

        auto append_history_turn = [&](std::vector<int>& dst,
                                       const std::string& role,
                                       const std::string& body) {
          if (role == "assistant") {
            dst.push_back(dsv::kAssistantTokenId);
            dst.push_back(dsv::kThinkEndId);
            append_encoded(dst, *tokenizer, body, /*match_added_tokens=*/false);
            dst.push_back(dsv::kEosTokenId);
          } else if (role == "tool") {
            dst.push_back(dsv::kUserTokenId);
            append_encoded(dst, *tokenizer, "<tool_result>", true);
            append_encoded(dst, *tokenizer, body, false);
            append_encoded(dst, *tokenizer, "</tool_result>", true);
          } else {
            dst.push_back(dsv::kUserTokenId);
            append_encoded(dst, *tokenizer, body, false);
          }
        };
        auto append_aborted_tool_closure = [&](std::vector<int>& dst) {
          dst.push_back(dsv::kUserTokenId);
          append_encoded(dst, *tokenizer, "<tool_result>", true);
          append_encoded(
              dst, *tokenizer,
              "{\"interrupted\":true,\"note\":\"Previous action cancelled by user.\"}",
              false);
          append_encoded(dst, *tokenizer, "</tool_result>", true);
          dst.push_back(dsv::kAssistantTokenId);
          dst.push_back(dsv::kThinkEndId);
          append_encoded(dst, *tokenizer, "已停止。", false);
          dst.push_back(dsv::kEosTokenId);
        };

        const int tool_tag_cap =
            std::max(max_new_tokens, std::min(max_new_tokens + 1024, 1536));
        const int gen_max = tool_tag_cap + rc.max_thinking_tokens + 256;
        dsv::GenResult gen;
        dsv::Engine::StreamVisualMemoryStats after_st;
        try {
          std::lock_guard<std::mutex> lock(*engine_mu);
          auto cur_st = engine->stream_visual_stats(sid);
          if (cur_st.session_id.empty()) {
            cur_st = engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
            session_needs_eos->erase(sid);
          }
          const int prev_committed = cur_st.committed_turns;
          const bool prepend_eos = (session_needs_eos->erase(sid) > 0);
          size_t start_idx = 0;
          if (stream_commit && prev_committed > 0) {
            start_idx = turns.size() - 1;
          } else if (turns.size() > 32) {
            start_idx = turns.size() - 32;
          }

          const std::string& last_role = turns.back().first;
          const std::string& last_body = turns.back().second;
          const bool last_is_tool =
              (last_role == "tool" || !vs_tool_name.empty());
          const bool need_meta =
              !vs_meta.empty() &&
              last_body.find("[Frame #") == std::string::npos &&
              last_body.find("[CURRENT SCREEN") == std::string::npos;

          std::vector<int> q_ids;
          const dsv::ImageInput* fused_img = nullptr;
          if (has_attached) {
            // Wave 154.2 True Single-Pass CUDA Fused Frame+Query: merge
            // [obs + <image> + <|Assistant|> + </think>] into ONE single
            // 40-layer prefill pass instead of two separate weight-read passes!
            if (prepend_eos) q_ids.push_back(dsv::kEosTokenId);
            if (close_aborted_think && prev_committed > 0 && !prepend_eos) {
              // Hot Thought Steering: close aborted `<think>` cleanly on the
              // existing hot KV cache (zero re-prefill!) before pivoting.
              q_ids.push_back(dsv::kThinkEndId);
              q_ids.push_back(dsv::kEosTokenId);
            }
            if (!last_is_tool && close_aborted_tool && prev_committed > 0) {
              append_aborted_tool_closure(q_ids);
            }
            for (size_t i = start_idx; i + 1 < turns.size(); ++i) {
              append_history_turn(q_ids, turns[i].first, turns[i].second);
            }
            if (last_is_tool) {
              q_ids.push_back(dsv::kUserTokenId);
              append_encoded(q_ids, *tokenizer, "<tool_result>", true);
              std::string tb = last_body;
              if (need_meta) tb += "\n" + vs_meta;
              append_encoded(q_ids, *tokenizer, tb + "\n\n", false);
              q_ids.push_back(dsv::kImageTokenId);
              append_encoded(q_ids, *tokenizer, "</tool_result>", true);
            } else {
              q_ids.push_back(dsv::kUserTokenId);
              std::string ub = last_body;
              if (has_native_tools && need_meta) {
                ub = vs_meta + "\n" + ub;
              }
              append_encoded(q_ids, *tokenizer, ub + "\n", false);
              q_ids.push_back(dsv::kImageTokenId);
            }
            fused_img = &attached_img;
          } else {
            if (prepend_eos) q_ids.push_back(dsv::kEosTokenId);
            if (close_aborted_think && prev_committed > 0 && !prepend_eos) {
              q_ids.push_back(dsv::kThinkEndId);
              q_ids.push_back(dsv::kEosTokenId);
            }
            if (!last_is_tool && close_aborted_tool && prev_committed > 0) {
              append_aborted_tool_closure(q_ids);
            }
            for (size_t i = start_idx; i + 1 < turns.size(); ++i) {
              append_history_turn(q_ids, turns[i].first, turns[i].second);
            }
            if (last_is_tool) {
              q_ids.push_back(dsv::kUserTokenId);
              append_encoded(q_ids, *tokenizer, "<tool_result>", true);
              std::string tb = last_body;
              if (need_meta) tb += "\n" + vs_meta;
              append_encoded(q_ids, *tokenizer, tb, false);
              append_encoded(q_ids, *tokenizer, "</tool_result>", true);
            } else {
              q_ids.push_back(dsv::kUserTokenId);
              std::string ub = last_body;
              if (has_native_tools && need_meta) {
                ub = vs_meta + "\n" + ub;
              }
              append_encoded(q_ids, *tokenizer, ub, false);
            }
          }
          q_ids.push_back(dsv::kAssistantTokenId);
          q_ids.push_back(rc.thinking_enabled ? dsv::kThinkStartId
                                              : dsv::kThinkEndId);

          auto abort_cb = [&tracker, &degenerate_tool_loop]() {
            return tracker() || degenerate_tool_loop;
          };
          auto make_warm_retry_sampling = [&](const dsv::SamplingOptions& base,
                                              int bump) {
            dsv::SamplingOptions rs = base;
            rs.temperature = std::max(base.temperature, 0.35f);
            rs.top_p = (base.top_p > 0.0f && base.top_p < 0.95f) ? base.top_p : 0.92f;
            rs.min_p = std::max(base.min_p, 0.05f);
            rs.has_seed = true;
            rs.seed = (base.has_seed ? base.seed : 42) + bump;
            return rs;
          };
          auto reset_for_clean_retry = [&](bool initial_think) {
            sky_filter = serve_detail::SkyTagStreamFilter();
            sky_filter.set_initial_in_thinking(initial_think);
            in_thinking = initial_think;
            pending_utf8.clear();
            pending_think_utf8.clear();
            visible_ids.clear();
            raw_visible_dbg.clear();
            visible_cap_reached = false;
            degenerate_tool_loop = false;
            open_tag_invoke_count = 0;
            invoke_scan_tail.clear();
          };
          bool live_frame_injected_in_attempt = false;
          auto on_live_frame = [stream, req_id, &in_thinking, &pending_utf8,
                                &pending_think_utf8, &sky_filter, &visible_ids,
                                &live_frame_injected_in_attempt](
                                   const dsv::Engine::StreamVisualMemoryStats& lst) {
            live_frame_injected_in_attempt = true;
            in_thinking = false;
            pending_utf8.clear();
            pending_think_utf8.clear();
            sky_filter.set_initial_in_thinking(false);
            Value::Map chunk;
            chunk["text"] = Value(visible_ids.empty() ? "" : "\n");
            chunk["live_frame_injected"] = Value(true);
            chunk["frames_ingested"] =
                Value(static_cast<int64_t>(lst.frames_ingested));
            chunk["live_frames_injected"] =
                Value(static_cast<int64_t>(lst.live_frames_injected));
            chunk["cur_tokens"] = Value(static_cast<int64_t>(lst.cur_tokens));
            chunk["budget_tokens"] =
                Value(static_cast<int64_t>(lst.budget_tokens));
            Value val(std::move(chunk));
            if (stream) stream(req_id, std::move(val));
            else emit_stage_stream(std::move(val));
          };
          bool closed_kv_explicitly = false;
          for (int attempt = 0; attempt < 2; ++attempt) {
            const dsv::SamplingOptions run_sampling =
                (attempt == 0) ? sampling
                               : make_warm_retry_sampling(sampling, 7919);
            try {
              gen = engine->stream_visual_query(sid, q_ids, gen_max, use_dspark,
                                                emit_token, abort_cb,
                                                stream_commit, on_live_frame,
                                                run_sampling, fused_img);
              break;
            } catch (const dsv::GenerationAborted&) {
              if (tracker()) {
                if (!has_attached && prepend_eos) session_needs_eos->insert(sid);
                throw;
              }
              if (degenerate_tool_loop) {
                std::cerr << "deepseek-v41 degenerate_tool_loop sid=" << sid
                          << " pass=1 attempt=" << (attempt + 1)
                          << " visible_ids=" << visible_ids.size()
                          << " kv_rolled_back=1\n";
                if (attempt == 0 && !live_frame_injected_in_attempt) {
                  suppress_think_stream = true;
                  thinking_capped = false;
                  thinking_tokens = 0;
                  reset_for_clean_retry(rc.thinking_enabled);
                  continue;
                }
                degenerate_loop_failed = true;
                reset_for_clean_retry(false);
                if (stream_commit) {
                  if (has_attached) {
                    std::vector<int> close_ids;
                    close_ids.push_back(dsv::kAssistantTokenId);
                    close_ids.push_back(dsv::kThinkEndId);
                    append_encoded(close_ids, *tokenizer, "已拦截重复输出。", false);
                    close_ids.push_back(dsv::kEosTokenId);
                    engine->stream_visual_append_text(sid, close_ids);
                  } else if (prepend_eos) {
                    session_needs_eos->insert(sid);
                  }
                  closed_kv_explicitly = true;
                }
                break;
              }
              if (!visible_cap_reached) {
                if (!has_attached && prepend_eos) session_needs_eos->insert(sid);
                throw;
              }
              break;
            }
          }
          // Zero-empty-reply thinking-cap recovery: close </think> gracefully and emit answer!
          if (!degenerate_loop_failed && thinking_capped &&
              visible_ids.empty() && !tracker()) {
            flush_think_utf8(/*flush_all=*/true);
            in_thinking = false;
            thinking_capped = false;
            visible_cap_reached = false;
            (void)sky_filter.feed("</think>");
            for (int attempt = 0; attempt < 2; ++attempt) {
              std::vector<int> close_think;
              append_encoded(
                  close_think, *tokenizer,
                  attempt == 0
                      ? "\nNow I will act or answer concisely.\n"
                      : "\nNow I will act concisely with distinct non-repeating "
                        "coordinates or tools (never repeat identical strokes).\n",
                  false);
              close_think.push_back(dsv::kThinkEndId);
              const dsv::SamplingOptions run_sampling =
                  (attempt == 0) ? sampling
                                 : make_warm_retry_sampling(sampling, 15823);
              try {
                auto gen2 = engine->stream_visual_query(
                    sid, close_think, tool_tag_cap + 128, use_dspark, emit_token,
                    abort_cb, stream_commit, on_live_frame, run_sampling);
                gen.decode_ms += gen2.decode_ms;
                gen.decode_steps += gen2.decode_steps;
                gen.mtp_rounds += gen2.mtp_rounds;
                gen.mtp_accepted += gen2.mtp_accepted;
                gen.ids.insert(gen.ids.end(), gen2.ids.begin(), gen2.ids.end());
                break;
              } catch (const dsv::GenerationAborted&) {
                if (tracker()) {
                  // Pass 1 already committed partial assistant tokens; mark EOS needed.
                  if (stream_commit) session_needs_eos->insert(sid);
                  throw;
                }
                if (degenerate_tool_loop) {
                  std::cerr << "deepseek-v41 degenerate_tool_loop sid=" << sid
                            << " pass=2 attempt=" << (attempt + 1)
                            << " visible_ids=" << visible_ids.size()
                            << " kv_rolled_back=1\n";
                  if (attempt == 0 && !live_frame_injected_in_attempt) {
                    reset_for_clean_retry(false);
                    continue;
                  }
                  degenerate_loop_failed = true;
                  reset_for_clean_retry(false);
                  if (stream_commit) {
                    std::vector<int> close_ids;
                    close_ids.push_back(dsv::kThinkEndId);
                    append_encoded(close_ids, *tokenizer, "已拦截重复输出。", false);
                    close_ids.push_back(dsv::kEosTokenId);
                    engine->stream_visual_append_text(sid, close_ids);
                    closed_kv_explicitly = true;
                  }
                  break;
                }
                if (!visible_cap_reached) {
                  if (stream_commit) session_needs_eos->insert(sid);
                  throw;
                }
                break;
              }
            }
          }
          if (stream_commit && !closed_kv_explicitly) {
            session_needs_eos->insert(sid);
          }
          after_st = engine->stream_visual_stats(sid);
        } catch (const dsv::GenerationAborted& err) {
          if ((!visible_cap_reached && !degenerate_loop_failed) || tracker()) {
            throw RequestAborted(err.what());
          }
        }
        if (tracker()) {
          throw RequestAborted("aborted during deepseek-v41 visual_shared query");
        }
        flush_think_utf8(/*flush_all=*/true);

        if (!pending_utf8.empty()) {
          if (raw_visible_dbg.size() < 240) {
            raw_visible_dbg.append(
                pending_utf8, 0,
                std::min(pending_utf8.size(), 240 - raw_visible_dbg.size()));
          }
          const std::string vis = sky_filter.feed(pending_utf8);
          pending_utf8.clear();
          if (!vis.empty()) {
            if (!seen_non_ws_visible &&
                !serve_detail::trim_ascii(vis).empty()) {
              seen_non_ws_visible = true;
            }
            if (seen_non_ws_visible) {
              visible_accum += vis;
              emit_stream_text(vis);
            }
          }
        }
        const std::string tail = sky_filter.finish();
        if (!tail.empty()) {
          if (!seen_non_ws_visible &&
              !serve_detail::trim_ascii(tail).empty()) {
            seen_non_ws_visible = true;
          }
          if (seen_non_ws_visible) {
            visible_accum += tail;
            emit_stream_text(tail);
          }
        }

        // Emit parsed parallel DSML / tool commands in canonical `<sky_cmd>` wire
        // form so realtime_api + unified.hpp TTS stripper work with ZERO hacks!
        std::string cmd_blocks;
        if (degenerate_loop_failed) {
          const std::string eb =
              "\n<sky_cmd_error>degenerate_repeat_loop: blocked runaway "
              "repetitive tool call (KV rolled back cleanly); emit concise "
              "non-repeating elements (e.g. Excalidraw press_key('2')+diagonal "
              "drag for boxes, press_key('8')+click+type_text for labels, or "
              "distinct draw_fourier/draw_strokes).</sky_cmd_error>\n";
          cmd_blocks += eb;
          emit_stream_text(eb);
        } else if (!sky_filter.commands().empty()) {
          cmd_blocks += "\n<sky_cmd>\n";
          for (const auto& c : sky_filter.commands()) {
            cmd_blocks += c.raw + "\n";
          }
          cmd_blocks += "</sky_cmd>\n";
          emit_stream_text(cmd_blocks);
        }
        if (!degenerate_loop_failed) {
          for (const auto& err : sky_filter.parse_errors()) {
            const std::string eb = "\n<sky_cmd_error>" + err + "</sky_cmd_error>\n";
            cmd_blocks += eb;
            emit_stream_text(eb);
          }
        }
        if (visible_ids.size() > 0 && sky_filter.commands().empty() &&
            sky_filter.parse_errors().empty() &&
            serve_detail::trim_ascii(visible_accum).empty()) {
          std::string dbg_escaped;
          dbg_escaped.reserve(raw_visible_dbg.size());
          for (char c : raw_visible_dbg) {
            if (c == '\n') dbg_escaped += "\\n";
            else if (c == '\r') dbg_escaped += "\\r";
            else dbg_escaped.push_back(c);
          }
          std::cerr << "deepseek-v41 empty_visible_after_think sid=" << sid
                    << " vis_ids=" << visible_ids.size()
                    << " raw=\"" << dbg_escaped << "\"\n";
          const std::string eb =
              "\n<sky_cmd_error>Output contained no executable tool call or "
              "answer text after thinking; invoke a valid declared tool or "
              "finish_task concisely now.</sky_cmd_error>\n";
          cmd_blocks += eb;
          emit_stream_text(eb);
        }

        // Suppress pure-whitespace prose (e.g. "\n\n" between DSML blocks or
        // after thinking_capped) so gateway recovery triggers cleanly instead
        // of displaying blank assistant bubbles.
        if (serve_detail::trim_ascii(visible_accum).empty()) {
          visible_accum.clear();
        }
        const std::string final_text = visible_accum + cmd_blocks;
        const bool stopped_eos =
            !gen.ids.empty() && gen.ids.back() == tokenizer->eos_id();
        const double tok_s = gen.decode_ms > 0.0
                                 ? gen.decode_steps * 1000.0 / gen.decode_ms
                                 : 0.0;
        std::cerr << "deepseek-v41 visual_shared query sid=" << sid
                  << " cached_kv=" << gen.prefix_cache_hit_tokens
                  << " query_tokens=" << gen.prefill_tokens
                  << " cur_tokens=" << after_st.cur_tokens << "/"
                  << after_st.budget_tokens
                  << " rope_off=" << after_st.rope_offset
                  << " thinking=" << thinking_tokens
                  << " visible=" << visible_ids.size()
                  << " cmds=" << sky_filter.commands().size()
                  << " dspark_rounds=" << gen.mtp_rounds
                  << " dspark_acc=" << gen.mtp_accepted
                  << " prefill_ms=" << std::fixed << std::setprecision(2)
                  << gen.prefill_ms
                  << " ttft_ms=" << std::setprecision(2)
                  << (first_visible_ttft_ms >= 0.0 ? first_visible_ttft_ms
                                                   : gen.prefill_ms)
                  << " decode_tok_s=" << std::setprecision(1)
                  << tok_s << "\n";
        Value result = omni_result(final_text, static_cast<int>(gen.ids.size()),
                                   gen.prefill_ms, gen.decode_ms,
                                   stopped_eos ? "stop" : "length");
        // Exact stage-recv -> first visible token latency for the TTFT gate.
        result["ttft_ms"] = Value(first_visible_ttft_ms >= 0.0
                                      ? first_visible_ttft_ms
                                      : gen.prefill_ms);
        return result;
      }
      throw ProtocolError("unsupported visual_session_op: " + vs_op);
    }

    // ---- Standard Chat / VQA / Video-QA path --------------------------------
    std::vector<dsv::ImageInput> images;
    if (!input.video_url.empty()) {
      const std::string video_bytes = load_video_bytes(input.video_url);
      const qwen38::VideoFrameSelection sel =
          dsv41_video_selection(input.frame_selection);
      const qwen38::DecodedVideoFrames decoded =
          qwen38::decode_video_frames_bytes(video_bytes, sel);
      images = dsv41_images_from_video_frames(decoded);
    } else if (!input.image_url.empty()) {
      images.push_back(decode_dsv41_image(input.image_url));
    }

    const auto msgs = build_dsv41_messages(input, images.size());
    const auto chat_opts =
        make_chat_options(rc, param_str("tools_json"), /*add_gen_prompt=*/true);
    std::vector<int> prompt_ids =
        to_int_vec(tokenizer->render_chat(msgs, chat_opts));
    if (static_cast<int>(prompt_ids.size()) >= max_seq) {
      throw ProtocolError("prompt tokens exceed deepseek-v41 max_seq");
    }

    bool in_thinking = rc.thinking_enabled;
    int thinking_tokens = 0;
    bool thinking_capped = false;
    bool visible_cap_reached = false;
    std::string pending_utf8;
    std::string pending_think_utf8;
    std::vector<int> visible_ids;
    std::vector<int> all_gen_ids;

    auto flush_think_utf8 = [&](bool flush_all) {
      if (!stream_thinking || pending_think_utf8.empty()) {
        if (flush_all) pending_think_utf8.clear();
        return;
      }
      if (flush_all) {
        emit_stream_thinking(pending_think_utf8);
        pending_think_utf8.clear();
        return;
      }
      const size_t safe = utf8_complete_prefix(pending_think_utf8);
      if (safe > 0) {
        emit_stream_thinking(pending_think_utf8.substr(0, safe));
        pending_think_utf8.erase(0, safe);
      }
    };

    auto emit_token = [&](int id) -> bool {
      if (tracker()) return false;
      all_gen_ids.push_back(id);
      if (id == dsv::kThinkStartId) {
        in_thinking = true;
        return true;
      }
      if (id == dsv::kThinkEndId) {
        flush_think_utf8(/*flush_all=*/true);
        in_thinking = false;
        return true;
      }
      if (in_thinking) {
        ++thinking_tokens;
        if (stream_thinking) {
          pending_think_utf8 +=
              tokenizer->decode_one(id, /*skip_special=*/true);
          flush_think_utf8(/*flush_all=*/false);
        }
        if (rc.max_thinking_tokens > 0 &&
            thinking_tokens >= rc.max_thinking_tokens) {
          flush_think_utf8(/*flush_all=*/true);
          thinking_capped = true;
          visible_cap_reached = true;
          return false;
        }
        return true;
      }
      visible_ids.push_back(id);
      pending_utf8 += tokenizer->decode_one(id, /*skip_special=*/true);
      const size_t safe = utf8_complete_prefix(pending_utf8);
      if (safe > 0) {
        emit_stream_text(pending_utf8.substr(0, safe));
        pending_utf8.erase(0, safe);
      }
      if (static_cast<int>(visible_ids.size()) >= max_new_tokens) {
        visible_cap_reached = true;
        return false;
      }
      return true;
    };

    const int avail = std::max(1, max_seq - static_cast<int>(prompt_ids.size()) - 1);
    const int gen_max =
        std::min(avail, max_new_tokens + rc.max_thinking_tokens + 64);

    dsv::GenResult gen;
    try {
      std::lock_guard<std::mutex> lock(*engine_mu);
      auto abort_cb = [&tracker]() { return tracker(); };
      try {
        if (!images.empty()) {
          gen = engine->generate_with_images(prompt_ids, images, gen_max,
                                             use_dspark, emit_token, abort_cb,
                                             sampling);
        } else {
          gen = engine->generate(prompt_ids, gen_max, use_dspark, emit_token,
                                 abort_cb, sampling);
        }
      } catch (const dsv::GenerationAborted&) {
        if (!visible_cap_reached || tracker()) throw;
      }
      // Zero-empty-reply thinking-cap recovery on standard chat path.
      if (thinking_capped && visible_ids.empty() && !tracker()) {
        flush_think_utf8(/*flush_all=*/true);
        in_thinking = false;
        thinking_capped = false;
        visible_cap_reached = false;
        std::vector<int> cont_ids = prompt_ids;
        cont_ids.insert(cont_ids.end(), all_gen_ids.begin(), all_gen_ids.end());
        cont_ids.push_back(dsv::kThinkEndId);
        if (static_cast<int>(cont_ids.size()) + 16 < max_seq) {
          const int cont_lim = std::min(
              max_new_tokens, max_seq - static_cast<int>(cont_ids.size()) - 1);
          try {
            dsv::GenResult gen2 =
                !images.empty()
                    ? engine->generate_with_images(cont_ids, images, cont_lim,
                                                   use_dspark, emit_token,
                                                   abort_cb, sampling)
                    : engine->generate(cont_ids, cont_lim, use_dspark,
                                       emit_token, abort_cb, sampling);
            gen.decode_ms += gen2.decode_ms;
            gen.decode_steps += gen2.decode_steps;
            gen.mtp_rounds += gen2.mtp_rounds;
            gen.mtp_accepted += gen2.mtp_accepted;
            gen.ids = all_gen_ids;
          } catch (const dsv::GenerationAborted&) {
            if (!visible_cap_reached || tracker()) throw;
            gen.ids = all_gen_ids;
          }
        }
      }
    } catch (const dsv::GenerationAborted& err) {
      if (!visible_cap_reached || tracker()) {
        log_stage_abort("deepseek-v41", use_dspark ? "dspark" : "graph", req_id,
                        err.what(), tracker, started);
        throw RequestAborted(err.what());
      }
    }
    if (tracker()) {
      log_stage_abort("deepseek-v41", use_dspark ? "dspark" : "graph", req_id,
                      "after_generate", tracker, started);
      throw RequestAborted("aborted during deepseek-v41 generate");
    }

    flush_think_utf8(/*flush_all=*/true);
    if (!pending_utf8.empty()) {
      emit_stream_text(pending_utf8);
      pending_utf8.clear();
    }
    const std::string text =
        tokenizer->decode(to_i32_vec(visible_ids), /*skip_special=*/true);
    const bool stopped_eos =
        !gen.ids.empty() && gen.ids.back() == tokenizer->eos_id();
    const double tok_s = gen.decode_ms > 0.0
                             ? gen.decode_steps * 1000.0 / gen.decode_ms
                             : 0.0;
    std::cerr << "deepseek-v41 request mode=" << (use_dspark ? "dspark" : "graph")
              << " request_id=" << req_id
              << " prompt_tokens=" << gen.prefill_tokens
              << " vision_tokens=" << gen.vision_tokens
              << " generated=" << gen.ids.size()
              << " thinking=" << thinking_tokens
              << " visible=" << visible_ids.size()
              << " dspark_rounds=" << gen.mtp_rounds
              << " dspark_acc=" << gen.mtp_accepted
              << " prefill_ms=" << std::fixed << std::setprecision(2)
              << gen.prefill_ms << " decode_ms=" << gen.decode_ms
              << " decode_tok_s=" << tok_s << "\n";
    return omni_result(text, static_cast<int>(gen.ids.size()), gen.prefill_ms,
                       gen.decode_ms, stopped_eos ? "stop" : "length");
  };
}

}  // namespace

namespace umminfer::stage {
const char* compiled_kind() { return "deepseek-v41"; }
}  // namespace umminfer::stage

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  std::vector<std::string> args;
  args.reserve(static_cast<size_t>(std::max(0, argc - 1)));
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

  Dsv41StageConfig cfg;
  std::string err;
  const ParseResult pr = parse_cli_flags(args, cfg, err);
  if (pr == ParseResult::kHelp) {
    print_usage(std::cout);
    return 0;
  }
  if (pr == ParseResult::kError) {
    std::cerr << "deepseek-v41 flag error: " << err << "\n";
    print_usage(std::cerr);
    return 2;
  }

  try {
    umminfer::Stage::Config s_cfg;
    s_cfg.name = cfg.name;
    s_cfg.recv_endpoint = cfg.recv_endpoint;
    s_cfg.coordinator_endpoint = cfg.coordinator_endpoint;
    s_cfg.abort_endpoint = cfg.abort_endpoint;
    s_cfg.gpu_id = cfg.gpu;
    s_cfg.announce_ready = true;
    s_cfg.peer_endpoints[s_cfg.name] = cfg.recv_endpoint;
    for (const auto& [t, ep] : cfg.next_stages) {
      ensure_ipc_parent(ep);
      s_cfg.next_stages[t] = ep;
      s_cfg.peer_endpoints[t] = ep;
    }
    for (const auto& [t, ep] : cfg.peer_stages) {
      ensure_ipc_parent(ep);
      s_cfg.peer_endpoints[t] = ep;
    }
    ensure_ipc_parent(cfg.recv_endpoint);
    ensure_ipc_parent(cfg.coordinator_endpoint);
    ensure_ipc_parent(cfg.abort_endpoint);

    const auto t0 = std::chrono::steady_clock::now();
    umminfer::CancellableComputeFn compute = make_dsv41_compute(cfg);

    StageOptions telemetry_opts;
    telemetry_opts.model_dir = cfg.model_dir;
    telemetry_opts.gpu = cfg.gpu;
    telemetry_opts.max_seq = cfg.max_seq;
    telemetry_opts.max_new_tokens = cfg.max_new_tokens;
    telemetry_opts.tp_gpus = cfg.tp_gpus_csv;
    compute = with_native_request_telemetry(std::move(compute), telemetry_opts,
                                            s_cfg.name, false);

    const auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0);
    std::cout << "native stage model loaded kind=" << cfg.kind
              << " model=" << cfg.model_dir << " gpu=" << cfg.gpu
              << " tp=" << (cfg.tp_gpus.empty() ? 1 : cfg.tp_gpus.size())
              << " load_ms=" << load_ms.count() << std::endl;

    umminfer::Stage stage(s_cfg, std::move(compute));
    stage.start();
    std::cout << "native stage " << s_cfg.name << " ready kind=" << cfg.kind
              << std::endl;

    std::atomic<bool> done{false};
    std::atomic<bool> failed{false};
    std::thread runner([&stage, &done, &failed] {
      try {
        stage.run();
      } catch (const std::exception& e) {
        std::cerr << "deepseek-v41 stage run failed: " << e.what() << "\n";
        failed.store(true, std::memory_order_release);
      }
      done.store(true, std::memory_order_release);
    });
    while (g_running.load(std::memory_order_acquire) &&
           !done.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stage.stop();
    runner.join();
    if (failed.load(std::memory_order_acquire)) return 1;
  } catch (const std::exception& e) {
    std::cerr << "deepseek-v41 native stage failed: " << e.what() << "\n";
    return 1;
  }
  return 0;
}

#endif  // UMM_DSV41_FLAG_PARSE_ONLY
