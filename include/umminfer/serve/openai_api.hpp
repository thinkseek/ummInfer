// SPDX-License-Identifier: Apache-2.0
// OpenAI-compatible HTTP surface.
//
// Served routes: health, ready, models, chat completions, audio
// transcriptions, audio speech, and abort. /v1/audio/speech submits one text
// to the TTS stage the unified engine already registered and answers wav or
// pcm bytes; it answers 501 when no TTS stage is registered. Realtime uses a
// separate WebSocket route.
//
// The surface accepts only behavior this server implements. Unsupported
// request fields are rejected with HTTP 400 instead of being ignored.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "umminfer/pipeline/pipeline.hpp"

namespace umminfer {

class UnifiedEngine;
struct UnifiedEvent;

struct ApiConfig {
  // Loopback unless the caller picks another address. bind() refuses a
  // wildcard address (0.0.0.0, ::) while api_key is empty.
  std::string host = "127.0.0.1";
  int port = 30000;
  std::string model = "omni";
  std::string served_model_name;  // defaults to model
  std::string entry_stage = "entry";
  std::string api_key;            // empty disables auth
  // True when the entry stage runs in another process. /ready then answers 503
  // until that stage announces stage_ready. The in-process demo keeps false.
  bool external_entry_stage = false;
  double request_timeout_s = 600.0;
  // Realtime WebSocket connection-validity policy. These are libwebsockets'
  // defaults; tests may shorten them to exercise idle expiry deterministically.
  // Active request/response work is governed by request_timeout_s independently.
  size_t realtime_validity_ping_s = 300;
  size_t realtime_validity_hangup_s = 310;
  // Admission cap for non-unified local routes (/v1/audio/transcriptions,
  // non-unified /v1/chat/completions) and fixed-upstream proxy routes. Requests
  // past this cap answer 503 with Retry-After: 1 instead of spawning unbounded
  // worker threads.
  size_t max_in_flight = 64;
  // Opt-in static hosting of a directory (normally the repository `web/`) at
  // "/". Empty keeps the route absent, so a default deployment is unchanged.
  std::string web_root;
  // Opt-in CORS Access-Control-Allow-Origin value (e.g. "*" or
  // "http://localhost:5173"). Empty disables CORS headers and OPTIONS preflight.
  std::string cors_allow_origin;
  // Opt-in Fish Audio Realtime1-Mini ATD ZMQ REP endpoint (ipc://...) for
  // semantic 320 ms turn detection in /v1/realtime. Empty keeps EchoRobustVad.
  std::string atd_endpoint;
  // Opt-in live visual-memory control socket (ipc://...) matching the configured
  // VLM entry stage (`<vlm-entry-endpoint>-ctrl`). Prevents cross-model stale
  // socket pickup when serving DeepSeek-V4.1 alongside an older inkling2 IPC dir.
  std::string vlm_ctrl_endpoint;
  // Wave 154/155/170/172: Opt-in secondary..8th VLM visual-memory control
  // sockets for physical N-Way Shared-KV Interleaved Async (`Lane 1..7`).
  std::string vlm_secondary_ctrl_endpoint;
  std::string vlm_tertiary_ctrl_endpoint;
  std::string vlm_quaternary_ctrl_endpoint;
  std::vector<std::string> vlm_extra_ctrl_endpoints;
  // Opt-in system prompt prepended to realtime spoken turns (e.g. spoken
  // homophone correction & concise conversational style). Empty keeps legacy
  // single-user-message payloads unchanged.
  std::string realtime_system_prompt;
  // Trusted online-rollout server configuration. Empty disables the feature and
  // preserves the default response surface. A non-empty path is fully validated,
  // including native model evidence, before bind() can accept traffic.
  std::string online_rollout_config;

  // Fixed upstream. One process serves one upstream, one model and one
  // variant; there is no routing or fallback between upstreams. All five
  // fields empty keeps every route on its local behavior.
  //   upstream_kind    "qwen" (official DashScope compatible API) or "sglang"
  //   upstream_base_url  HTTP(S) origin plus API prefix, no credentials
  //   upstream_model   the model ID sent to the upstream
  //   upstream_api_key sent to the upstream only, never logged
  //   upstream_variant "omni" for qwen; "image" or "video" for sglang
  // A route outside the configured variant answers 501.
  std::string upstream_kind;
  std::string upstream_base_url;
  std::string upstream_model;
  std::string upstream_api_key;
  std::string upstream_variant;
  // Opt-in upstream circuit breaker (0 disables). When enabled, N consecutive
  // upstream transport or 5xx failures open the circuit for cooldown_s and
  // immediately answer 503 so dead paid APIs are not hammered.
  int upstream_circuit_breaker_failures = 0;
  double upstream_circuit_breaker_cooldown_s = 10.0;

  // Internal P1 hot-reload drain bridge. The OpenAIApi constructor points
  // these at its own drain atomics so the route lambdas in OpenAIApi::Impl
  // (whose layout is fixed in src/serve/openai_internal.hpp) share one gate.
  // Callers leave them null; OpenAIApi always wires them. The members are
  // declared before impl_, so impl_ is destroyed first and the pointers stay
  // valid. drain_flag is the draining boolean; gate_count counts route
  // entries that have passed the gate ticket (admission barrier).
  std::atomic<bool>* drain_flag = nullptr;
  std::atomic<uint64_t>* gate_count = nullptr;
};

// Returns an empty string when the upstream configuration is usable, otherwise
// the reason. Network-free; bind() calls it before reserving the port.
std::string validate_upstream_config(const ApiConfig& config);

class OpenAIApi {
 public:
  OpenAIApi(Coordinator& coordinator, ApiConfig config);
  ~OpenAIApi();

  // Call after construction and before Coordinator::run. Chat then uses the
  // unified ASR -> VLM engine; transcription and realtime stay on the ASR stage.
  void set_unified_engine(UnifiedEngine& engine, std::string vlm_stage);
  // Chains an extra consumer in front of the HTTP SSE path. The realtime
  // listener uses it to forward VLM text and streamed audio to its WebSocket.
  void set_unified_forwarder(std::function<void(const UnifiedEvent&)> forwarder);

  bool bind();     // reserves the configured port without accepting requests
  bool listen();   // binds if needed, then blocks
  void stop();
  int bound_port() const;

  // P1 control-plane hot-reload drain gate. begin_drain() makes /ready answer
  // 503 and every new inference admission answer 503 with Retry-After: 1;
  // requests already admitted run to completion. end_drain() restores normal
  // admissions. The POST /admin/drain and /admin/undrain routes drive this
  // same atomic for the supervisor.
  bool is_draining() const {
    return draining_.load(std::memory_order_acquire);
  }
  void begin_drain() { draining_.store(true, std::memory_order_release); }
  void end_drain() { draining_.store(false, std::memory_order_release); }

 private:
  class Impl;
  // Declared before impl_: Impl route lambdas hold ApiConfig bridge pointers
  // here, and reverse destruction frees impl_ (and its server threads) first.
  std::atomic<bool> draining_{false};
  // Number of gated inference route entries currently inside their route
  // lambda (GateTicket). Covers the admission window before the downstream
  // engine/coordinator/HTTP counters become visible.
  std::atomic<uint64_t> gate_active_{0};
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer
