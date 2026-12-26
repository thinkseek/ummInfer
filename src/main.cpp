// SPDX-License-Identifier: Apache-2.0
// Launcher and stage host for the C++ pipeline runtime.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

#include "umminfer/pipeline/pipeline.hpp"
#include "umminfer/pipeline/unified.hpp"
#include "umminfer/serve/openai_api.hpp"
#include "umminfer/serve/realtime_api.hpp"
#include "client/cli.hpp"

namespace {

using namespace umminfer;

std::atomic<bool> g_running{true};
std::atomic<bool> g_cancelled{false};

void on_signal(int) {
  g_running = false;
  g_cancelled = true;
}

using Flags = std::multimap<std::string, std::string>;

struct FlagError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct ParsedFlags {
  Flags flags;
  bool help = false;
};

struct CommandOptions {
  std::set<std::string> values;
  std::set<std::string> booleans;
  std::set<std::string> repeated;
};

CommandOptions command_options(const std::string& command) {
  if (command == "serve") {
    return {{"port", "host", "model", "api-key", "entry", "entry-endpoint", "completion",
             "abort", "realtime-port", "ipc-dir", "upstream-kind", "upstream-base-url",
             "upstream-model", "upstream-api-key", "upstream-variant",
             "upstream-cb-failures", "upstream-cb-cooldown", "vlm-entry",
             "vlm-entry-endpoint", "vlm-ctrl-endpoint", "vlm-secondary-entry",
             "vlm-secondary-entry-endpoint", "vlm-secondary-ctrl-endpoint",
             "vlm-tertiary-entry", "vlm-tertiary-entry-endpoint",
             "vlm-tertiary-ctrl-endpoint",
             "vlm-quaternary-entry", "vlm-quaternary-entry-endpoint",
             "vlm-quaternary-ctrl-endpoint", "vlm-extra-lane",
             "image-entry", "image-entry-endpoint",
             "tts-entry", "tts-entry-endpoint", "video-entry",
             "video-entry-endpoint", "max-in-flight", "web-root",
             "cors-allow-origin", "session-store-dir",
             "online-rollout-config", "atd-endpoint",
             "realtime-system-prompt"},
            {"demo", "session-history"},
            {"vlm-extra-lane"}};
  }
  // --next, --peer and --peer-gpu carry one name=value pair each and repeat.
  return {{"name", "recv", "coordinator", "abort", "next", "peer", "gpu-id", "peer-gpu"},
          {},
          {"next", "peer", "peer-gpu"}};
}

ParsedFlags parse_flags(const std::string& command, int argc, char** argv, int from) {
  const CommandOptions allowed = command_options(command);
  ParsedFlags parsed;
  std::set<std::string> seen;
  for (int i = from; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      parsed.help = true;
      continue;
    }
    if (arg.rfind("--", 0) != 0) throw FlagError("unexpected argument: " + arg);
    std::string key = arg.substr(2);
    std::string value;
    if (const size_t eq = key.find('='); eq != std::string::npos) {
      value = key.substr(eq + 1);
      key.resize(eq);
      // A boolean is a bare switch. "--demo=false" must not silently enable it.
      if (allowed.booleans.count(key)) {
        throw FlagError("--" + key + " does not take a value");
      }
      if (!allowed.values.count(key)) {
        throw FlagError("unknown option: --" + key);
      }
    } else if (allowed.booleans.count(key)) {
      value = "true";
    } else if (allowed.values.count(key)) {
      if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
        throw FlagError("--" + key + " needs a value");
      }
      value = argv[++i];
    } else {
      throw FlagError("unknown option: --" + key);
    }
    if (!allowed.repeated.count(key) && !seen.insert(key).second) {
      throw FlagError("duplicate option: --" + key);
    }
    parsed.flags.emplace(std::move(key), std::move(value));
  }
  return parsed;
}

std::string flag(const Flags& flags, const char* key,
                 const std::string& fallback = "") {
  auto it = flags.find(key);
  return it == flags.end() ? fallback : it->second;
}

int parse_port(const Flags& flags, const char* key = "port") {
  const std::string text = flag(flags, key, "30000");
  size_t used = 0;
  int port;
  try {
    port = std::stoi(text, &used);
  } catch (const std::exception&) {
    throw ProtocolError("invalid --" + std::string(key) + ": " + text);
  }
  if (used != text.size() || port < 0 || port > 65535) {
    throw ProtocolError("invalid --" + std::string(key) + ": " + text);
  }
  return port;
}

int parse_gpu_id(const std::string& text, const std::string& option) {
  size_t used = 0;
  int id;
  try {
    id = std::stoi(text, &used);
  } catch (const std::exception&) {
    throw ProtocolError("invalid " + option + ": " + text);
  }
  if (used != text.size() || id < 0) {
    throw ProtocolError("invalid " + option + ": " + text);
  }
  return id;
}

// Admission bounds are hard limits, so zero is not a valid value: it would
// reject every request instead of meaning "unbounded".
int parse_positive_int(const std::string& text, const std::string& option) {
  const int value = parse_gpu_id(text, option);
  if (value < 1) throw ProtocolError("invalid " + option + ": " + text);
  return value;
}

// ZMQ binds an ipc path but never creates its parent directory. Restrict newly
// created directories to the owner (0700) so unprivileged local users cannot
// connect to internal ZMQ sockets.
void ensure_ipc_parent(const std::string& endpoint) {
  const std::string prefix = "ipc://";
  if (endpoint.rfind(prefix, 0) != 0) return;
  const size_t slash = endpoint.rfind('/');
  if (slash == std::string::npos || slash <= prefix.size()) return;
  const std::filesystem::path dir(
      endpoint.substr(prefix.size(), slash - prefix.size()));
  std::error_code ec;
  const bool existed = std::filesystem::exists(dir, ec);
  std::filesystem::create_directories(dir, ec);
  if (!existed && !ec) {
    std::filesystem::permissions(
        dir, std::filesystem::perms::owner_all,
        std::filesystem::perm_options::replace, ec);
  }
}

// Reference compute function: echoes the last user message. Replace it with a
// model call; the stage protocol does not change.
Value echo_compute(const Value& payload) {
  // Accept the compute input directly, or a request carrying it under "inputs".
  const Value* inputs = payload.find("inputs");
  const Value& source = inputs != nullptr ? *inputs : payload;
  std::string text;
  if (const Value* messages = source.find("messages"); messages != nullptr) {
    for (const auto& message : messages->as_array()) {
      if (const Value* content = message.find("content");
          content != nullptr && content->is_str()) {
        text = content->as_str();
      }
    }
  } else if (const Value* user = source.find("user");
             user != nullptr && user->is_str()) {
    text = user->as_str();
  }
  Value::Map out;
  out["text"] = Value("echo: " + text);
  // The echo stage returns the whole message in one pass and never truncates it.
  out["finish_reason"] = Value("stop");
  return Value(std::move(out));
}

void print_usage(std::ostream& out) {
  out
      << "usage:\n"
      << "  umm-infer serve --port 30000 [--host 127.0.0.1] [--model omni] "
         "[--api-key K]\n"
      << "      UMMINFER_API_KEY is used when --api-key is absent. "
         "--host 0.0.0.0 or :: is refused unless an API key is set.\n"
      << "      [--entry name --entry-endpoint ipc:///tmp/x/in] "
         "[--completion ipc:///tmp/x/done] [--abort ipc:///tmp/x/abort]\n"
         "      [--vlm-entry name --vlm-entry-endpoint ipc:///tmp/x/vlm]  ASR -> VLM chat\n"
         "      [--vlm-secondary-entry name --vlm-secondary-entry-endpoint ipc:///tmp/x/vlm2]  dual-engine interleaved VLM lane\n"
         "      [--image-entry name --image-entry-endpoint ipc:///tmp/x/image]\n"
         "      [--tts-entry name --tts-entry-endpoint ipc:///tmp/x/tts]\n"
         "      [--video-entry name --video-entry-endpoint ipc:///tmp/x/video]  optional mixed-output legs (never gate /ready)\n"
         "      [--session-history]  enable opt-in multi-turn history (in-process, 256 sessions x 8 turns / 16384 chars)\n"
         "      [--session-store-dir DIR]  persist multi-session history as atomic JSONL across restarts (implies --session-history)\n"
         "      [--cors-allow-origin ORIGIN]  opt-in CORS header & OPTIONS 204 preflight (env: UMMINFER_CORS_ALLOW_ORIGIN)\n"
         "      [--max-in-flight N]  admitted unified requests before overload answers 503 (default 32)\n"
         "      [--realtime-port 30001]  enable the ASR WebSocket listener\n"
         "      [--atd-endpoint ipc:///tmp/x/atd]  opt-in Fish ATD 320 ms semantic turn detector\n"
         "      [--realtime-system-prompt TEXT]  opt-in system prompt for realtime voice turns\n"
         "      [--web-root DIR]  serve DIR as static files at / (off by default)\n"
         "      [--online-rollout-config PATH]  trusted plan + native identity attestation (off by default)\n"
      << "      [--demo]  run one in-process echo stage (development only)\n"
      << "  umm-infer stage --name N --recv EP --coordinator EP --abort EP "
         "[--next name=EP ...] [--peer name=EP ...]\n"
         "      [--gpu-id N --peer-gpu name=N ...]  staged CUDA IPC\n"
      << "  umm-infer chat --prompt TEXT [--url URL --model M --stream] [--seed N]\n"
      << "      [--image-url URL ... | --video-input PATH] [--video-url URL ...] [--audio PATH]\n"
      << "      [--audio-out PATH --voice NAME [--ref-audio PATH]]  speech output\n"
      << "      [--image-out PATH [--image-prompt TEXT] [--image-steps N] [--image-ref PATH]]  image output\n"
      << "      [--video-out PATH [--video-prompt TEXT] [--video-frames N] [--video-steps N]]  video output\n"
      << "  umm-infer speech --url URL --model M --text TEXT --out PATH [--voice NAME] [--format wav|pcm] [--ref-audio PATH]\n"
      << "  umm-infer render --url URL --kind image|video --prompt TEXT --out PATH [--size WxH] [--steps N] [--frames N] [--guidance F] [--seed N] [--teacache-thresh F] [--image PATH]\n"
      << "  umm-infer transcribe --url URL --model M --file audio.wav\n"
      << "  umm-infer realtime --url URL --model M --file audio.wav [--live-result]\n"
      << "  umm-infer voice --url URL --model M [--voice NAME]  opt-in full-duplex microphone + playback\n"
      << "  umm-infer image generate --url URL --model M --prompt TEXT --out PATH\n"
      << "  umm-infer image edit --url URL --model M --prompt TEXT --image PATH ... --out PATH\n"
      << "  umm-infer video create|status|content|delete --url URL [--id ID --out PATH]\n"
      << "      [--variant N]  zero-based output index for video content\n"
      << "\n"
      << "serve upstream options (one upstream per process, no routing):\n"
      << "  --upstream-kind qwen|sglang --upstream-base-url URL --upstream-model M\n"
      << "  --upstream-variant omni|image|video --upstream-api-key K\n"
      << "  UMMINFER_UPSTREAM_API_KEY is used when --upstream-api-key is absent.\n";
}

int usage() {
  print_usage(std::cerr);
  return 2;
}

std::string server_api_key(const Flags& flags) {
  if (flags.count("api-key") != 0) return flag(flags, "api-key", "");
  const char* key = std::getenv("UMMINFER_API_KEY");
  return key == nullptr ? std::string() : std::string(key);
}

int run_demo(const Flags& flags) {
  ApiConfig api_config;
  api_config.host = flag(flags, "host", api_config.host);
  api_config.port = parse_port(flags);
  api_config.model = flag(flags, "model", api_config.model);
  api_config.api_key = server_api_key(flags);
  api_config.web_root = flag(flags, "web-root");
  api_config.cors_allow_origin = flag(flags, "cors-allow-origin");
  if (api_config.cors_allow_origin.empty()) {
    const char* cors_env = std::getenv("UMMINFER_CORS_ALLOW_ORIGIN");
    if (cors_env != nullptr) api_config.cors_allow_origin = cors_env;
  }
  api_config.atd_endpoint = flag(flags, "atd-endpoint");
  api_config.realtime_system_prompt = flag(flags, "realtime-system-prompt");

  const std::string base = flag(flags, "ipc-dir", "/tmp/omni-demo");
  // A killed server leaves its ipc sockets behind and the next bind fails.
  std::error_code ignored;
  for (const auto* name : {"entry", "completion", "abort"}) {
    std::filesystem::remove(base + "/" + name, ignored);
  }
  const std::string entry_ep = "ipc://" + base + "/entry";
  const std::string completion_ep = "ipc://" + base + "/completion";
  const std::string abort_ep = "ipc://" + base + "/abort";
  ensure_ipc_parent(entry_ep);
  ensure_ipc_parent(completion_ep);
  ensure_ipc_parent(abort_ep);

  Coordinator coordinator(completion_ep, abort_ep);
  OpenAIApi api(coordinator, api_config);
  if (!api.bind()) {
    std::cerr << "failed to bind " << api_config.host << ":" << api_config.port << "\n";
    return 1;
  }
  coordinator.register_stage("entry", entry_ep, true);
  coordinator.start();
  std::thread coordinator_thread([&] { coordinator.run(); });

  Stage::Config stage_config;
  stage_config.name = "entry";
  stage_config.recv_endpoint = entry_ep;
  stage_config.coordinator_endpoint = completion_ep;
  stage_config.abort_endpoint = abort_ep;
  stage_config.announce_ready = true;
  stage_config.peer_endpoints["entry"] = entry_ep;
  Stage stage(stage_config, echo_compute);
  stage.start();
  std::thread stage_thread([&stage] { stage.run(); });

  std::atomic<bool> server_failed{false};
  std::thread server_thread([&] {
    if (!api.listen() && g_running.exchange(false)) {
      std::cerr << "HTTP listen failed\n";
      server_failed = true;
    }
  });
  std::cout << "umm-infer demo serving on http://" << api_config.host << ":"
            << api.bound_port() << " (model " << api_config.model << ")" << std::endl;
  while (g_running) std::this_thread::sleep_for(std::chrono::milliseconds(100));

  api.stop();
  coordinator.stop();
  stage.stop();
  server_thread.join();
  stage_thread.join();
  coordinator_thread.join();
  return server_failed ? 1 : 0;
}

int run_serve(const Flags& flags) {
  // Validated for every serve mode: an invalid admission bound is a usage
  // error even when the demo path would never use it.
  const int max_in_flight =
      parse_positive_int(flag(flags, "max-in-flight", "32"), "--max-in-flight");
  if (flags.count("demo")) {
    if (flags.count("online-rollout-config")) {
      std::cerr << "--online-rollout-config requires the unified external VLM stage\n";
      return usage();
    }
    return run_demo(flags);
  }

  ApiConfig api_config;
  api_config.host = flag(flags, "host", api_config.host);
  api_config.port = parse_port(flags);
  api_config.model = flag(flags, "model", api_config.model);
  api_config.api_key = server_api_key(flags);
  api_config.web_root = flag(flags, "web-root");
  api_config.cors_allow_origin = flag(flags, "cors-allow-origin");
  if (api_config.cors_allow_origin.empty()) {
    const char* cors_env = std::getenv("UMMINFER_CORS_ALLOW_ORIGIN");
    if (cors_env != nullptr) api_config.cors_allow_origin = cors_env;
  }
  api_config.atd_endpoint = flag(flags, "atd-endpoint");
  api_config.realtime_system_prompt = flag(flags, "realtime-system-prompt");
  api_config.online_rollout_config = flag(flags, "online-rollout-config");
  if (!api_config.web_root.empty() &&
      !std::filesystem::is_directory(api_config.web_root)) {
    std::cerr << "--web-root is not a directory: " << api_config.web_root << "\n";
    return usage();
  }
  if (flags.count("max-in-flight")) {
    api_config.max_in_flight = static_cast<size_t>(max_in_flight);
  }
  // Fixed upstream: one process serves one upstream, one model and one
  // variant. The upstream key is read from the environment when the flag is
  // absent, so it does not have to appear in the process arguments.
  api_config.upstream_kind = flag(flags, "upstream-kind");
  api_config.upstream_base_url = flag(flags, "upstream-base-url");
  api_config.upstream_model = flag(flags, "upstream-model");
  api_config.upstream_variant = flag(flags, "upstream-variant");
  api_config.upstream_api_key = flag(flags, "upstream-api-key");
  if (flags.count("upstream-cb-failures")) {
    api_config.upstream_circuit_breaker_failures = parse_positive_int(
        flag(flags, "upstream-cb-failures"), "--upstream-cb-failures");
  }
  if (flags.count("upstream-cb-cooldown")) {
    api_config.upstream_circuit_breaker_cooldown_s = static_cast<double>(
        parse_positive_int(flag(flags, "upstream-cb-cooldown"),
                           "--upstream-cb-cooldown"));
  }
  if (api_config.upstream_api_key.empty()) {
    const char* key = std::getenv("UMMINFER_UPSTREAM_API_KEY");
    if (key != nullptr) api_config.upstream_api_key = key;
  }
  const std::string upstream_error = validate_upstream_config(api_config);
  if (!upstream_error.empty()) {
    std::cerr << upstream_error << "\n";
    return usage();
  }
  const bool fixed_upstream = !api_config.upstream_kind.empty();

  const std::string entry_name = flag(flags, "entry", "entry");
  const std::string entry_ep = flag(flags, "entry-endpoint");
  const std::string vlm_name = flag(flags, "vlm-entry", "vlm");
  const std::string vlm_ep = flag(flags, "vlm-entry-endpoint");
  api_config.vlm_ctrl_endpoint = flag(flags, "vlm-ctrl-endpoint");
  if (api_config.vlm_ctrl_endpoint.empty() && vlm_ep.rfind("ipc://", 0) == 0) {
    const std::string cand_ctrl = vlm_ep.substr(6) + "-ctrl";
    std::error_code ctrl_ec;
    if (std::filesystem::exists(cand_ctrl, ctrl_ec)) {
      api_config.vlm_ctrl_endpoint = "ipc://" + cand_ctrl;
    }
  }
  const std::string vlm2_name = flag(flags, "vlm-secondary-entry", "vlm2");
  const std::string vlm2_ep = flag(flags, "vlm-secondary-entry-endpoint");
  api_config.vlm_secondary_ctrl_endpoint =
      flag(flags, "vlm-secondary-ctrl-endpoint");
  if (api_config.vlm_secondary_ctrl_endpoint.empty() &&
      vlm2_ep.rfind("ipc://", 0) == 0) {
    const std::string cand_ctrl2 = vlm2_ep.substr(6) + "-ctrl";
    std::error_code ctrl_ec2;
    if (std::filesystem::exists(cand_ctrl2, ctrl_ec2)) {
      api_config.vlm_secondary_ctrl_endpoint = "ipc://" + cand_ctrl2;
    }
  }
  const std::string vlm3_name = flag(flags, "vlm-tertiary-entry", "vlm3");
  const std::string vlm3_ep = flag(flags, "vlm-tertiary-entry-endpoint");
  api_config.vlm_tertiary_ctrl_endpoint =
      flag(flags, "vlm-tertiary-ctrl-endpoint");
  if (api_config.vlm_tertiary_ctrl_endpoint.empty() &&
      vlm3_ep.rfind("ipc://", 0) == 0) {
    const std::string cand_ctrl3 = vlm3_ep.substr(6) + "-ctrl";
    std::error_code ctrl_ec3;
    if (std::filesystem::exists(cand_ctrl3, ctrl_ec3)) {
      api_config.vlm_tertiary_ctrl_endpoint = "ipc://" + cand_ctrl3;
    }
  }
  const std::string vlm4_name = flag(flags, "vlm-quaternary-entry", "vlm4");
  const std::string vlm4_ep = flag(flags, "vlm-quaternary-entry-endpoint");
  api_config.vlm_quaternary_ctrl_endpoint =
      flag(flags, "vlm-quaternary-ctrl-endpoint");
  if (api_config.vlm_quaternary_ctrl_endpoint.empty() &&
      vlm4_ep.rfind("ipc://", 0) == 0) {
    const std::string cand_ctrl4 = vlm4_ep.substr(6) + "-ctrl";
    std::error_code ctrl_ec4;
    if (std::filesystem::exists(cand_ctrl4, ctrl_ec4)) {
      api_config.vlm_quaternary_ctrl_endpoint = "ipc://" + cand_ctrl4;
    }
  }
  struct ExtraVlmLane {
    std::string name;
    std::string ep;
    std::string ctrl_ep;
  };
  std::vector<ExtraVlmLane> extra_vlm_lanes;
  for (auto [it, end] = flags.equal_range("vlm-extra-lane"); it != end; ++it) {
    const std::string& spec = it->second;
    const size_t eq = spec.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
      std::cerr << "--vlm-extra-lane requires name=endpoint[|ctrl_endpoint]\n";
      return usage();
    }
    ExtraVlmLane lane;
    lane.name = spec.substr(0, eq);
    const std::string rest = spec.substr(eq + 1);
    const size_t bar = rest.find('|');
    if (bar == std::string::npos) {
      lane.ep = rest;
    } else {
      lane.ep = rest.substr(0, bar);
      lane.ctrl_ep = rest.substr(bar + 1);
    }
    if (lane.ctrl_ep.empty() && lane.ep.rfind("ipc://", 0) == 0) {
      const std::string cand = lane.ep.substr(6) + "-ctrl";
      std::error_code ec;
      if (std::filesystem::exists(cand, ec)) lane.ctrl_ep = "ipc://" + cand;
    }
    api_config.vlm_extra_ctrl_endpoints.push_back(lane.ctrl_ep);
    extra_vlm_lanes.push_back(std::move(lane));
  }
  const std::string image_name = flag(flags, "image-entry", "image");
  const std::string image_ep = flag(flags, "image-entry-endpoint");
  const std::string tts_name = flag(flags, "tts-entry", "tts");
  const std::string tts_ep = flag(flags, "tts-entry-endpoint");
  const std::string video_name = flag(flags, "video-entry", "video");
  const std::string video_ep = flag(flags, "video-entry-endpoint");
  const bool unified = !vlm_ep.empty();
  if (flags.count("online-rollout-config") && !unified) {
    std::cerr << "--online-rollout-config requires --vlm-entry-endpoint\n";
    return usage();
  }
  if (flags.count("vlm-entry") && !unified) {
    std::cerr << "--vlm-entry requires --vlm-entry-endpoint\n";
    return usage();
  }
  if ((flags.count("image-entry") > 0) != (!image_ep.empty()) ||
      (flags.count("tts-entry") > 0) != (!tts_ep.empty()) ||
      (flags.count("video-entry") > 0) != (!video_ep.empty())) {
    std::cerr << "optional output stages need both --*-entry and --*-entry-endpoint\n";
    return usage();
  }
  if ((!image_ep.empty() || !tts_ep.empty() || !video_ep.empty()) && !unified) {
    std::cerr << "--image-entry/--tts-entry/--video-entry require the unified VLM entry\n";
    return usage();
  }
  if (unified && fixed_upstream) {
    std::cerr << "--vlm-entry-endpoint cannot be combined with a fixed upstream\n";
    return usage();
  }
  if (unified && (vlm_name == entry_name || vlm_ep == entry_ep)) {
    std::cerr << "unified ASR and VLM stages must have distinct names and endpoints\n";
    return usage();
  }
  // A fixed-upstream process serves only the upstream. Without an entry
  // endpoint it runs no local stage, so nothing is registered and /ready can
  // answer at once.
  if (entry_ep.empty() && !fixed_upstream) {
    std::cerr << "--entry-endpoint is required (or pass --demo)\n";
    return usage();
  }
  if (entry_ep.empty() && flags.count("realtime-port")) {
    std::cerr << "--realtime-port requires --entry-endpoint: realtime needs a local stage\n";
    return usage();
  }
  const std::string completion_ep =
      flag(flags, "completion", "ipc:///tmp/omni/completion");
  const std::string abort_ep = flag(flags, "abort", "ipc:///tmp/omni/abort");
  ensure_ipc_parent(completion_ep);
  ensure_ipc_parent(abort_ep);

  api_config.entry_stage = entry_name;
  // True only when this process waits for an entry stage in another process.
  api_config.external_entry_stage = !entry_ep.empty();
  Coordinator coordinator(completion_ep, abort_ep);
  OpenAIApi api(coordinator, api_config);
  if (!api.bind()) {
    std::cerr << "failed to bind " << api_config.host << ":" << api_config.port << "\n";
    return 1;
  }
  std::unique_ptr<RealtimeApi> realtime;
  if (flags.count("realtime-port")) {
    ApiConfig realtime_config = api_config;
    realtime_config.port = parse_port(flags, "realtime-port");
    realtime = std::make_unique<RealtimeApi>(coordinator, realtime_config);
    if (!realtime->bind()) {
      std::cerr << "failed to bind realtime " << realtime_config.host << ":"
                << realtime_config.port << "\n";
      return 1;
    }
  }
  if (!entry_ep.empty()) {
    ensure_ipc_parent(entry_ep);
    coordinator.register_stage(entry_name, entry_ep, true);
  }
  if (unified) {
    ensure_ipc_parent(vlm_ep);
    coordinator.register_stage(vlm_name, vlm_ep, true);
    if (!vlm2_ep.empty()) {
      ensure_ipc_parent(vlm2_ep);
      coordinator.register_stage(vlm2_name, vlm2_ep, false);
    }
    if (!vlm3_ep.empty()) {
      ensure_ipc_parent(vlm3_ep);
      coordinator.register_stage(vlm3_name, vlm3_ep, false);
    }
    if (!vlm4_ep.empty()) {
      ensure_ipc_parent(vlm4_ep);
      coordinator.register_stage(vlm4_name, vlm4_ep, false);
    }
    for (const auto& lane : extra_vlm_lanes) {
      if (!lane.ep.empty()) {
        ensure_ipc_parent(lane.ep);
        coordinator.register_stage(lane.name, lane.ep, false);
      }
    }
  }
  // Optional output stages never gate /ready: a deployment without the image,
  // tts or video worker stays a healthy text server. require_ready stays false.
  if (!image_ep.empty()) {
    ensure_ipc_parent(image_ep);
    coordinator.register_stage(image_name, image_ep, false);
  }
  if (!tts_ep.empty()) {
    ensure_ipc_parent(tts_ep);
    coordinator.register_stage(tts_name, tts_ep, false);
  }
  if (!video_ep.empty()) {
    ensure_ipc_parent(video_ep);
    coordinator.register_stage(video_name, video_ep, false);
  }
  std::unique_ptr<UnifiedEngine> unified_engine;
  if (unified) {
    UnifiedConfig unified_config;
    unified_config.asr_stage = entry_name;
    unified_config.vlm_stage = vlm_name;
    if (!vlm2_ep.empty()) unified_config.vlm_secondary_stage = vlm2_name;
    if (!vlm3_ep.empty()) unified_config.vlm_extra_stages.push_back(vlm3_name);
    if (!vlm4_ep.empty()) unified_config.vlm_extra_stages.push_back(vlm4_name);
    for (const auto& lane : extra_vlm_lanes) {
      if (!lane.ep.empty()) unified_config.vlm_extra_stages.push_back(lane.name);
    }
    unified_config.max_in_flight = static_cast<size_t>(max_in_flight);
    if (!image_ep.empty()) unified_config.image_stage = image_name;
    if (!tts_ep.empty()) unified_config.tts_stage = tts_name;
    if (!video_ep.empty()) unified_config.video_stage = video_name;
    // Off by default: without this switch session_id stays a grouping label.
    const std::string session_store_dir = flag(flags, "session-store-dir");
    unified_config.session_history.enabled =
        flags.count("session-history") != 0 || !session_store_dir.empty();
    unified_config.session_history.persist_dir = session_store_dir;
    unified_engine = std::make_unique<UnifiedEngine>(coordinator, unified_config);
    api.set_unified_engine(*unified_engine, vlm_name);
    if (realtime) {
      // The realtime listener forwards VLM text and streamed TTS audio to its
      // WebSocket. It stays transcription-only until session.update asks for
      // audio_output.
      realtime->attach_unified(*unified_engine);
      api.set_unified_forwarder([listener = realtime.get()](
                                    const UnifiedEvent& event) {
        listener->forward_event(event);
      });
    }
  }
  // Realtime partials share the one Coordinator event stream. Chain after the
  // HTTP and unified sinks so every consumer still receives the same chunk.
  if (realtime) realtime->install_stream_sink();
  coordinator.start();
  std::thread coordinator_thread([&] { coordinator.run(); });

  std::atomic<bool> server_failed{false};
  std::thread server_thread([&] {
    if (!api.listen()) {
      server_failed = g_running.exchange(false);
    }
  });
  std::thread realtime_thread;
  if (realtime) {
    realtime_thread = std::thread([&] {
      if (!realtime->listen() && g_running.exchange(false)) {
        std::cerr << "realtime listen failed\n";
        server_failed = true;
      }
    });
  }

  std::cout << "umm-infer serving on " << api_config.host << ":" << api.bound_port()
            << std::endl;
  if (realtime) {
    std::cout << "umm-infer realtime serving on " << api_config.host << ":"
              << realtime->bound_port() << std::endl;
  }
  while (g_running) std::this_thread::sleep_for(std::chrono::milliseconds(100));

  if (realtime) realtime->stop();
  api.stop();
  coordinator.stop();
  server_thread.join();
  if (realtime_thread.joinable()) realtime_thread.join();
  coordinator_thread.join();
  return server_failed ? 1 : 0;
}

int run_stage(const Flags& flags) {
  Stage::Config config;
  config.name = flag(flags, "name");
  config.recv_endpoint = flag(flags, "recv");
  config.coordinator_endpoint = flag(flags, "coordinator");
  config.abort_endpoint = flag(flags, "abort");
  config.announce_ready = true;
  if (flags.count("gpu-id")) {
    config.gpu_id = parse_gpu_id(flag(flags, "gpu-id"), "--gpu-id");
  }
  if (config.name.empty() || config.recv_endpoint.empty() ||
      config.coordinator_endpoint.empty() || config.abort_endpoint.empty()) {
    return usage();
  }
  config.peer_endpoints[config.name] = config.recv_endpoint;
  ensure_ipc_parent(config.recv_endpoint);
  ensure_ipc_parent(config.coordinator_endpoint);
  ensure_ipc_parent(config.abort_endpoint);
  for (const auto& [key, value] : flags) {
    if (key != "next" && key != "peer") continue;
    const size_t eq = value.find('=');
    if (eq == std::string::npos) continue;
    const std::string target = value.substr(0, eq);
    const std::string endpoint = value.substr(eq + 1);
    ensure_ipc_parent(endpoint);
    if (key == "next") config.next_stages[target] = endpoint;
    config.peer_endpoints[target] = endpoint;
  }
  for (const auto& [key, value] : flags) {
    if (key != "peer-gpu") continue;
    const size_t eq = value.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 == value.size()) {
      throw ProtocolError("--peer-gpu requires name=N");
    }
    const std::string target = value.substr(0, eq);
    if (!config.peer_endpoints.count(target)) {
      throw ProtocolError("--peer-gpu target needs --next or --peer: " + target);
    }
    if (config.stage_gpu_ids.count(target)) {
      throw ProtocolError("duplicate --peer-gpu target: " + target);
    }
    config.stage_gpu_ids[target] = {
        parse_gpu_id(value.substr(eq + 1), "--peer-gpu")};
  }
  if (!config.stage_gpu_ids.empty() && !config.gpu_id) {
    throw ProtocolError("--peer-gpu requires --gpu-id");
  }
  Stage stage(std::move(config), echo_compute);
  stage.start();
  std::atomic<bool> stage_done{false};
  std::atomic<bool> stage_failed{false};
  std::thread stage_thread([&] {
    try {
      stage.run();
    } catch (const std::exception& exc) {
      std::cerr << "stage failed: " << exc.what() << "\n";
      stage_failed = true;
      g_running = false;
    }
    stage_done = true;
  });
  while (g_running && !stage_done) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  stage.stop();
  stage_thread.join();
  return stage_failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  if (argc < 2) return usage();
  const std::string command = argv[1];
  try {
    if (command == "serve" || command == "stage") {
      const ParsedFlags options = parse_flags(command, argc, argv, 2);
      if (options.help) {
        print_usage(std::cout);
        return 0;
      }
      if (command == "serve") return run_serve(options.flags);
      return run_stage(options.flags);
    }
    if (command == "chat" || command == "speech" || command == "render" ||
        command == "transcribe" || command == "realtime" || command == "voice" ||
        command == "image" || command == "video") {
      return umminfer::client::run_cli(command, argc, argv, &g_cancelled);
    }
  } catch (const FlagError& exc) {
    std::cerr << "error: " << exc.what() << "\n";
    return usage();
  } catch (const std::exception& exc) {
    std::cerr << "error: " << exc.what() << "\n";
    return 1;
  }
  return usage();
}
