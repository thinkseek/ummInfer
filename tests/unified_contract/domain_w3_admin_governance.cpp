// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

void test_loopback_default_host_allowlist() {
  Harness h("hostallow");
  ApiConfig open;
  open.host = "0.0.0.0";
  open.port = 0;
  OpenAIApi denied(h.coordinator, open);
  check(!denied.bind(), "wildcard bind without an api key was accepted");
  ApiConfig v6;
  v6.host = "::";
  v6.port = 0;
  OpenAIApi denied_v6(h.coordinator, v6);
  check(!denied_v6.bind(), "ipv6 wildcard bind without an api key was accepted");

  ApiConfig config;
  check(config.host == "127.0.0.1", "default host is not 127.0.0.1");
  config.port = 0;
  config.api_key = "test-key";
  OpenAIApi api(h.coordinator, config);
  check(api.bind(), "loopback server did not bind");
  std::thread server([&] { api.listen(); });
  const std::string url =
      "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/health";
  auto get = [&](const std::string& host_header, const std::string& bearer) {
    test_http::HttpRequest request;
    request.method = test_http::HttpMethod::kGet;
    request.url = url;
    request.allow_http_errors = true;
    request.bearer = bearer;
    if (!host_header.empty()) request.headers.emplace("Host", host_header);
    return test_http::perform(request);
  };
  const auto ok = get("", "test-key");
  check(ok.status == 200, "loopback /health with the api key did not return 200");
  const auto unauth = get("", "");
  check(unauth.status == 401, "missing api key was not rejected");
  const auto evil = get("evil.example", "test-key");
  check(evil.status == 403, "a non-loopback Host was not rejected");
  check(evil.body.find("invalid_host") != std::string::npos,
        "the host rejection did not name invalid_host");
  const auto wrong_port = get("127.0.0.1:1", "test-key");
  check(wrong_port.status == 403,
        "a Host port other than the bound port was accepted");
  const auto local = get("localhost", "test-key");
  check(local.status == 200, "Host localhost was rejected");
  api.stop();
  server.join();
}


void test_w3_cross_layer_unified_wire_surface() {
  // The kind tokens are the cross-layer vocabulary; Swift UnifiedKind and the
  // Web switch map the same strings.
  check(std::string(to_string(UnifiedEvent::Kind::kAsrPartial)) == "asr_partial",
        "asr_partial wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kAsrFinal)) == "asr_final",
        "asr_final wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kVlmDelta)) == "vlm_delta",
        "vlm_delta wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kVisualSlot)) == "visual_slot",
        "visual_slot wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kArtifact)) == "artifact",
        "artifact wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kLegError)) == "leg_error",
        "leg_error wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kComplete)) == "complete",
        "complete wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kError)) == "error",
        "error wire token changed");
  check(std::string(to_string(UnifiedEvent::Kind::kCancelled)) == "cancelled",
        "cancelled wire token changed");

  auto make_event = [](UnifiedEvent::Kind kind, int64_t seq,
                      const std::string& stage) {
    UnifiedEvent event;
    event.request_id = "http-w3-1";
    event.session_id = "w3-session";
    event.stage_id = stage;
    event.kind = kind;
    event.seq = seq;
    event.is_final = true;
    event.text = "t";
    return event;
  };
  const std::string kDigestA =
      "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
  const std::string kDigestC =
      "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

  // Base envelope keys and JSON types. Empty error stays omitted.
  UnifiedEvent delta = make_event(UnifiedEvent::Kind::kVlmDelta, 0, kVlmStageId);
  delta.text = "Black holes bend light.";
  json d = openai_detail::unified_event_json(delta);
  check(d["kind"] == "vlm_delta" && d["stage"] == "vlm", "delta kind/stage");
  check(d["seq"].is_number_integer() && d["seq"] == 0, "delta seq integer");
  check(d["session_id"] == "w3-session", "delta session_id");
  check(d["is_final"].is_boolean() && d["is_final"] == true, "delta is_final bool");
  check(d["text"] == "Black holes bend light.", "delta text");
  check(!d.contains("error"), "empty error must be omitted");
  check(!d.contains("request_id"), "request_id is visual_slot-only");

  // Chained explicit visual_slot: identity, continuity and anchor index/explicit
  // are present; the digest is deliberately absent because the source slot may
  // still be rendering (docs/mixed-output-contract.md).
  UnifiedEvent slot = make_event(UnifiedEvent::Kind::kVisualSlot, 3, kVideoStageId);
  slot.slot_id = "slot-1";
  slot.slot_index = 1;
  slot.prompt = "the lensing diagram animates";
  slot.text_offset = 120;
  slot.continuity_mode = "i2v_chain";
  slot.anchor_slot_index = 0;
  slot.anchor_explicit = true;
  slot.anchor_sha256 = kDigestA;  // must not leak onto the slot event
  json s = openai_detail::unified_event_json(slot);
  check(s["request_id"] == "http-w3-1", "visual_slot carries request_id");
  check(s["slot_id"] == "slot-1" && s["slot_index"] == 1, "visual_slot identity");
  check(s["media_type"] == "video", "visual_slot media_type mirrors stage");
  check(s["prompt"] == "the lensing diagram animates", "visual_slot prompt");
  check(s["text_offset"].is_number_integer() && s["text_offset"] == 120,
        "visual_slot text_offset integer");
  check(s["continuity_mode"] == "i2v_chain", "visual_slot continuity_mode");
  check(s["anchor_slot_index"] == 0 && s["anchor_explicit"] == true,
        "visual_slot anchor index/explicit");
  check(!s.contains("anchor_sha256"),
        "visual_slot must not carry the resolved anchor digest");

  // Artifact event: the descriptor object carries slot and anchor metadata and
  // passes through value_to_json with integer types intact.
  UnifiedEvent art = make_event(UnifiedEvent::Kind::kArtifact, 5, kVideoStageId);
  art.slot_id = "slot-1";
  art.slot_index = 1;
  art.anchor_slot_index = 0;
  art.anchor_explicit = true;
  art.anchor_sha256 = kDigestA;
  Value::Map descriptor;
  descriptor["artifact_id"] = Value("art-1");
  descriptor["media_type"] = Value("video");
  descriptor["mime_type"] = Value("video/mp4");
  descriptor["encoding"] = Value("base64");
  descriptor["index"] = Value(int64_t{0});
  descriptor["total"] = Value(int64_t{1});
  descriptor["slot_id"] = Value("slot-1");
  descriptor["slot_index"] = Value(int64_t{1});
  descriptor["anchor_slot_index"] = Value(int64_t{0});
  descriptor["anchor_explicit"] = Value(true);
  descriptor["anchor_sha256"] = Value(kDigestA);
  art.artifact = Value(std::move(descriptor));
  json a = openai_detail::unified_event_json(art);
  check(a["artifact"]["artifact_id"] == "art-1"
        && a["artifact"]["media_type"] == "video"
        && a["artifact"]["mime_type"] == "video/mp4"
        && a["artifact"]["index"] == 0 && a["artifact"]["total"] == 1
        && a["artifact"]["slot_index"] == 1
        && a["artifact"]["anchor_explicit"] == true
        && a["artifact"]["anchor_sha256"] == kDigestA,
        "artifact descriptor W3 fields");
  check(a["slot_id"] == "slot-1" && a["slot_index"] == 1,
        "artifact envelope repeats slot identity");

  // Slot-attributed leg_error carries the resolved anchor digest at envelope.
  UnifiedEvent leg_error = make_event(UnifiedEvent::Kind::kLegError, 7, kVideoStageId);
  leg_error.error = "referenced anchor image is not completed";
  leg_error.slot_id = "slot-2";
  leg_error.slot_index = 2;
  leg_error.anchor_slot_index = 1;
  leg_error.anchor_explicit = true;
  leg_error.anchor_sha256 = kDigestC;
  json e = openai_detail::unified_event_json(leg_error);
  check(e["error"] == "referenced anchor image is not completed", "leg_error text");
  check(e["slot_id"] == "slot-2" && e["slot_index"] == 2, "leg_error slot identity");
  check(e["anchor_slot_index"] == 1 && e["anchor_explicit"] == true
        && e["anchor_sha256"] == kDigestC,
        "leg_error anchor metadata");

  // Terminal complete carries the legs summary array with per-slot anchor data.
  UnifiedEvent done = make_event(UnifiedEvent::Kind::kComplete, 8, kVlmStageId);
  Value::Array legs;
  Value::Map leg_image;
  leg_image["stage"] = Value("image");
  leg_image["slot_id"] = Value("slot-0");
  leg_image["slot_index"] = Value(int64_t{0});
  leg_image["state"] = Value("completed");
  Value::Map leg_video;
  leg_video["stage"] = Value("video");
  leg_video["slot_id"] = Value("slot-1");
  leg_video["slot_index"] = Value(int64_t{1});
  leg_video["state"] = Value("completed");
  leg_video["anchor_slot_index"] = Value(int64_t{0});
  leg_video["anchor_explicit"] = Value(true);
  leg_video["anchor_sha256"] = Value(kDigestA);
  Value::Map leg_tts;
  leg_tts["stage"] = Value("tts");
  leg_tts["state"] = Value("completed");
  legs.push_back(Value(std::move(leg_image)));
  legs.push_back(Value(std::move(leg_video)));
  legs.push_back(Value(std::move(leg_tts)));
  done.legs = Value(std::move(legs));
  json c = openai_detail::unified_event_json(done);
  check(c["legs"].is_array() && c["legs"].size() == 3, "complete legs array");
  check(c["legs"][1]["slot_id"] == "slot-1" && c["legs"][1]["state"] == "completed"
        && c["legs"][1]["anchor_sha256"] == kDigestA,
        "complete legs video anchor projection");
  check(c["legs"][2]["stage"] == "tts" && c["legs"][2]["state"] == "completed",
        "complete legs tts entry");

  // Cancellation keeps an empty public stage token (the header contract).
  UnifiedEvent cancelled = make_event(UnifiedEvent::Kind::kCancelled, 10, "");
  json x = openai_detail::unified_event_json(cancelled);
  check(x["kind"] == "cancelled" && x["stage"] == "",
        "cancelled event keeps empty stage");
}


void test_w3_artifact_slice_strips_internal_keys() {
  Value::Map result;
  result["media_type"] = Value("image");
  result["mime_type"] = Value("image/png");
  result["data"] = Value::bin(std::string(3, '\x00'));
  result["seed"] = Value(int64_t{42});
  // Stage-supplied colliding values that must not reach any chunk descriptor.
  result["bytes"] = Value(int64_t{999});
  result["sha256"] = Value(std::string(64, 'a'));
  Value::Map telemetry;
  telemetry["sanitized"] = Value(true);
  result[obs::kRequestTelemetryResultKey] = Value(std::move(telemetry));

  size_t artifact_bytes_total = 0;
  int next_artifact = 0;
  int64_t next_seq = 100;
  std::vector<UnifiedEvent> events = unified_detail::slice_artifact_events(
      "req-w3-slice", "sess-w3", kImageStageId, Value(std::move(result)),
      artifact_bytes_total, next_artifact, next_seq);
  check(events.size() == 1, "W3 slice: expected one chunk for 3 bytes");
  if (events.size() != 1) return;
  const Value& descriptor = events[0].artifact;
  check(descriptor.is_map(), "W3 slice: artifact descriptor must be a map");
  for (const char* banned : {"data", "bytes", "sha256",
                            obs::kRequestTelemetryResultKey}) {
    const std::string message =
        std::string("W3 slice: descriptor must not carry internal key ") +
        banned;
    check(descriptor.find(banned) == nullptr, message.c_str());
  }
  const Value* seed = descriptor.find("seed");
  check(seed != nullptr && seed->is_int() && seed->as_int() == 42,
        "W3 slice: ordinary producer metadata (seed) must be preserved");
  check(descriptor.find("artifact_id")->as_str() == "art-0" &&
            descriptor.find("index")->as_int() == 0 &&
            descriptor.find("total")->as_int() == 1 &&
            descriptor.find("media_type")->as_str() == "image",
        "W3 slice: chunk identity fields");
  check(events[0].artifact_bytes != nullptr &&
            events[0].artifact_bytes->size() == 3 &&
            events[0].artifact_offset == 0 && events[0].artifact_length == 3,
        "W3 slice: shared byte buffer and slice bounds");

  const std::string wire =
      openai_detail::unified_event_json(events[0]).dump();
  check(wire.find(obs::kRequestTelemetryResultKey) == std::string::npos &&
            wire.find(std::string(64, 'a')) == std::string::npos &&
            wire.find("\"bytes\"") == std::string::npos,
        "W3 slice: serialized artifact event leaks stripped internal keys");
}


void test_w3_primary_failure_terminal_legs_are_terminal() {
  Harness h("w3primaryfail");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(mixed_request(true, true, "", "Tina", true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "W3 primary-failure: no VLM submit");
  h.complete(vlm->request_id, "vlm", false, Value(),
             std::string("vlm primary boom"));
  check(engine.wait(id, 5.0),
        "W3 primary-failure request did not settle");

  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kError &&
            log.terminal_count(id) == 1,
        "W3 primary-failure: expected exactly one error terminal");
  if (terminal && terminal->legs.is_array()) {
    const Value::Array& legs = terminal->legs.as_array();
    check(legs.size() == 3,
          "W3 primary-failure: expected image, tts and video legs");
    std::map<std::string, std::string> state_by_stage;
    for (const Value& leg : legs) {
      const std::string stage = leg.find("stage")->as_str();
      const std::string state = leg.find("state")->as_str();
      check(state == "completed" || state == "failed" ||
                state == "aborted",
            "W3 primary-failure: terminal leg state outside contract vocabulary");
      state_by_stage[stage] = state;
    }
    check(state_by_stage[kImageStageId] == "aborted",
          "W3 primary-failure: unstarted image leg must be aborted");
    check(state_by_stage[kVideoStageId] == "aborted",
          "W3 primary-failure: unstarted video leg must be aborted");
    check(state_by_stage[kTtsStageId] == "aborted",
          "W3 primary-failure: unstarted TTS aggregate must be aborted");
    const std::string wire =
        openai_detail::unified_event_json(*terminal).dump();
    check(wire.find("\"pending\"") == std::string::npos &&
              wire.find("\"running\"") == std::string::npos,
          "W3 primary-failure: terminal wire must not expose pending/running");
  }
  // Primary failure must not fan out any optional output leg.
  check(h.no_submit(h.image_recv),
        "W3 primary-failure: image leg was submitted after primary failure");
  check(h.no_submit(h.video_recv),
        "W3 primary-failure: video leg was submitted after primary failure");
  check(h.no_submit(h.tts_recv),
        "W3 primary-failure: tts leg was submitted after primary failure");
  check(engine.in_flight() == 0,
        "W3 primary-failure: engine stayed in flight after terminal");
  check(engine.release(id), "W3 primary-failure: release failed");
}


void test_public_http_admin_drain_gate() {
  Harness h("hrdrain");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "drain server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  // /ready also requires the VLM stage's stage_ready heartbeat; the fake stage
  // injects the same message a real stage sends.
  h.event_push.send(Message{StageReadyMessage{"vlm", std::string(64, 'a')}});
  wait_until([&] { return h.coordinator.stage_ready("vlm"); },
             "fake vlm stage did not announce ready");

  const std::string base =
      "http://127.0.0.1:" + std::to_string(api.bound_port());
  auto http_call = [&](test_http::HttpMethod method, const std::string& path,
                       const std::string& body = "") {
    test_http::HttpRequest request;
    request.url = base + path;
    request.method = method;
    request.body = body;
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    request.allow_http_errors = true;
    return test_http::perform(request);
  };

  check(http_call(test_http::HttpMethod::kGet, "/ready").status == 200,
        "pre-drain /ready must be 200");

  const std::string chat_body =
      R"({"model":"qwen3-unified","messages":[{"role":"user","content":"hello"}],"stream":true})";
  auto inflight = std::async(std::launch::async, [&] {
    return http_call(test_http::HttpMethod::kPost,
                     "/v1/chat/completions", chat_body);
  });
  auto vlm_submit = h.next_submit(h.vlm_recv);
  check(vlm_submit.has_value(),
        "the streaming request did not reach the VLM stage");
  wait_until([&] { return engine.in_flight() == 1; },
             "the admitted request must count as one in flight");

  const auto drain = http_call(test_http::HttpMethod::kPost,
                               "/admin/drain", "{}");
  check(drain.status == 200, "POST /admin/drain must answer 200");
  auto drain_json = json::parse(drain.body, nullptr, false);
  // The ledger is an over-approximate barrier (engine + HTTP + gate tickets),
  // so while the stream is live it must be at least the one chat admission.
  check(!drain_json.is_discarded() && drain_json["status"] == "draining" &&
            drain_json["draining"] == true && drain_json["in_flight"] >= 1,
        "drain response must be {status:draining,draining:true,in_flight>=1}");

  const auto health = http_call(test_http::HttpMethod::kGet, "/health");
  check(health.status == 200, "/health must stay 200 while draining");
  auto health_json = json::parse(health.body, nullptr, false);
  check(!health_json.is_discarded() && health_json["status"] == "draining" &&
            health_json["draining"] == true && health_json["in_flight"] >= 1,
        "/health must report status=draining with in_flight>=1");

  const auto ready_draining =
      http_call(test_http::HttpMethod::kGet, "/ready");
  check(ready_draining.status == 503, "draining /ready must answer 503");
  check(ready_draining.body.find("\"status\":\"draining\"") !=
            std::string::npos,
        "draining /ready body must be {\"status\":\"draining\"}");

  const auto rejected = http_call(test_http::HttpMethod::kPost,
                                  "/v1/chat/completions", chat_body);
  check(rejected.status == 503,
        "a new chat request during drain must answer 503");
  check(test_http::retry_after(rejected.headers).count() == 1000,
        "drain rejection must carry Retry-After: 1");
  check(rejected.body.find("\"type\":\"draining\"") != std::string::npos &&
            rejected.body.find("server is draining for hot reload") !=
                std::string::npos,
        "drain rejection body must carry type=draining and the contract message");

  // The rejected admission must not have reached the VLM stage inbox. Drain
  // the inbox briefly and ignore abort frames (a server-side timeout can
  // push one); only a SubmitMessage would mean the gate leaked.
  bool leaked_submit = false;
  const auto leak_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < leak_deadline) {
    auto frame = h.vlm_recv.recv_timeout(50);
    if (!frame) continue;
    if (std::get_if<SubmitMessage>(&*frame) != nullptr) {
      leaked_submit = true;
      break;
    }
  }
  check(!leaked_submit,
        "a request rejected by the drain gate reached the VLM stage");

  // The already-admitted streaming request runs to its terminal complete.
  if (vlm_submit) {
    h.stream(vlm_submit->request_id, "vlm", text_chunk("answer", false));
    auto result = text_result("answer");
    result["finish_reason"] = Value("stop");
    h.complete(vlm_submit->request_id, "vlm", true, std::move(result));
  }
  test_http::HttpResponse done;
  bool stream_threw = false;
  try {
    done = inflight.get();
  } catch (const std::exception& error) {
    stream_threw = true;
    check(false, (std::string("the in-flight stream call threw: ") +
                  error.what())
                     .c_str());
  }
  if (!stream_threw) {
    check(done.status == 200,
          "the in-flight streaming request must complete with HTTP 200");
    check(done.body.find("\"kind\":\"complete\"") != std::string::npos,
          "the in-flight stream must emit the complete event");
  }

  // The ledger count drops to 0 only after the admitted request settles.
  size_t observed = 1;
  wait_until([&] {
    auto r = http_call(test_http::HttpMethod::kGet, "/health");
    if (r.status != 200) return false;
    auto j = json::parse(r.body, nullptr, false);
    if (j.is_discarded() || !j.contains("in_flight")) return false;
    observed = j["in_flight"].get<size_t>();
    return observed == 0;
  }, "/health in_flight did not drop to 0 after completion");
  check(observed == 0, "the drain ledger must report in_flight=0");

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "the completed request did not free the engine slot");
}


void test_public_http_admin_undrain_restores_admissions() {
  Harness h("hrundrain");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "undrain server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  h.event_push.send(Message{StageReadyMessage{"vlm", std::string(64, 'b')}});
  wait_until([&] { return h.coordinator.stage_ready("vlm"); },
             "fake vlm stage did not announce ready");

  const std::string base =
      "http://127.0.0.1:" + std::to_string(api.bound_port());
  auto http_call = [&](test_http::HttpMethod method, const std::string& path,
                       const std::string& body = "") {
    test_http::HttpRequest request;
    request.url = base + path;
    request.method = method;
    request.body = body;
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    request.allow_http_errors = true;
    return test_http::perform(request);
  };

  check(http_call(test_http::HttpMethod::kGet, "/ready").status == 200,
        "pre-drain /ready must be 200");
  check(http_call(test_http::HttpMethod::kPost, "/admin/drain", "{}").status ==
            200,
        "POST /admin/drain must answer 200");
  check(http_call(test_http::HttpMethod::kGet, "/ready").status == 503,
        "/ready must be 503 while draining");

  const auto undrain =
      http_call(test_http::HttpMethod::kPost, "/admin/undrain", "{}");
  check(undrain.status == 200, "POST /admin/undrain must answer 200");
  auto undrain_json = json::parse(undrain.body, nullptr, false);
  check(!undrain_json.is_discarded() && undrain_json["status"] == "ok" &&
            undrain_json["draining"] == false &&
            undrain_json["in_flight"] == 0,
        "undrain response must be {status:ok,draining:false,in_flight:0}");

  const auto ready = http_call(test_http::HttpMethod::kGet, "/ready");
  check(ready.status == 200 &&
            ready.body.find("\"status\":\"ready\"") != std::string::npos,
        "/ready must return 200 ready after undrain");

  const std::string chat_body =
      R"({"model":"qwen3-unified","messages":[{"role":"user","content":"hello"}],"stream":false})";
  auto chat_future = std::async(std::launch::async, [&] {
    return http_call(test_http::HttpMethod::kPost,
                     "/v1/chat/completions", chat_body);
  });
  auto submit = h.next_submit(h.vlm_recv);
  check(submit.has_value(),
        "a chat request after undrain did not reach the VLM stage");
  if (submit) {
    h.complete(submit->request_id, "vlm", true, text_result("answer"));
  }
  test_http::HttpResponse chat;
  bool chat_threw = false;
  try {
    chat = chat_future.get();
  } catch (const std::exception& error) {
    chat_threw = true;
    check(false, (std::string("the post-undrain chat call threw: ") +
                  error.what())
                     .c_str());
  }
  if (!chat_threw) {
    check(chat.status == 200,
          "normal chat completions must return 200 after undrain");
    check(chat.body.find("draining") == std::string::npos,
          "a restored chat response must not carry a drain marker");
  }

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "the post-undrain request did not free its engine slot");
}


void test_public_http_admin_drain_counts_media_inflight() {
  Harness h("hrdrainmedia");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "media-drain server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const std::string base =
      "http://127.0.0.1:" + std::to_string(api.bound_port());
  auto http_call = [&](test_http::HttpMethod method, const std::string& path,
                       const std::string& body = "") {
    test_http::HttpRequest request;
    request.url = base + path;
    request.method = method;
    request.body = body;
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    request.allow_http_errors = true;
    return test_http::perform(request);
  };

  const std::string raw_pcm("\x10\x20\x30\x40\x50\x60", 6);
  const std::string wav = audio::wav_from_pcm16(raw_pcm, 24000);
  Value::Map extra;
  extra["sample_rate"] = Value(int64_t{24000});
  extra["channels"] = Value(int64_t{1});
  const json speech_body = {
      {"model", "qwen3-unified"}, {"input", "hello there"},
      {"voice", "vivian"}, {"response_format", "wav"}};

  auto speech_future = std::async(std::launch::async, [&] {
    return http_call(test_http::HttpMethod::kPost,
                     "/v1/audio/speech", speech_body.dump());
  });
  auto tts_submit = h.next_submit(h.tts_recv);
  check(tts_submit.has_value(),
        "the speech request did not reach the TTS stage");

  const auto drain = http_call(test_http::HttpMethod::kPost,
                               "/admin/drain", "{}");
  check(drain.status == 200, "media-drain POST /admin/drain must answer 200");
  auto drain_json = json::parse(drain.body, nullptr, false);
  check(!drain_json.is_discarded() && drain_json["draining"] == true &&
            drain_json["in_flight"] >= 1,
        "drain ledger must count the in-flight speech request (>=1), not 0");

  const auto health = http_call(test_http::HttpMethod::kGet, "/health");
  auto health_json = json::parse(health.body, nullptr, false);
  check(health.status == 200 && !health_json.is_discarded() &&
            health_json["draining"] == true && health_json["in_flight"] >= 1,
        "/health must keep counting the in-flight speech request");
  check(http_call(test_http::HttpMethod::kGet, "/ready").status == 503,
        "/ready must be 503 while draining");

  // The admitted speech request completes normally once TTS answers.
  if (tts_submit) {
    h.complete(tts_submit->request_id, "tts", true,
              artifact_result("audio", "audio/wav", wav, extra));
  }
  test_http::HttpResponse speech;
  bool speech_threw = false;
  try {
    speech = speech_future.get();
  } catch (const std::exception& error) {
    speech_threw = true;
    check(false, (std::string("the speech call threw: ") + error.what()).c_str());
  }
  if (!speech_threw) {
    check(speech.status == 200,
          "the already-admitted speech request must complete with 200");
    check(speech.body == wav,
          "the speech response must return the TTS bytes unchanged");
  }

  size_t observed = 1;
  wait_until([&] {
    auto r = http_call(test_http::HttpMethod::kGet, "/health");
    if (r.status != 200) return false;
    auto j = json::parse(r.body, nullptr, false);
    if (j.is_discarded() || !j.contains("in_flight")) return false;
    observed = j["in_flight"].get<size_t>();
    return observed == 0;
  }, "media-drain /health in_flight did not return to 0");
  check(observed == 0, "the media drain ledger must reach in_flight=0");

  check(http_call(test_http::HttpMethod::kPost, "/admin/undrain", "{}").status ==
            200,
        "undrain after media drain must answer 200");

  api.stop();
  server_thread.join();
}


}  // namespace uctest
}  // namespace umminfer
