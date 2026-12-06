// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

const LegSnapshot* find_leg(const std::vector<LegSnapshot>& legs,
                            const char* stage_id) {
  for (const LegSnapshot& leg : legs) {
    if (leg.stage_id == stage_id) return &leg;
  }
  return nullptr;
}


void test_mixed_video_lifecycle_and_prompt_rules() {
  Harness h("videolife");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(mixed_request(
      true, true, "explicit image prompt", "Tina", true,
      "explicit video prompt", "sess-all-4"));
  auto vlm_submit = h.next_submit(h.vlm_recv);
  check(vlm_submit.has_value(), "no VLM submit for 4-modality request");
  {
    const auto legs = engine.legs_snapshot(id);
    const auto* vlm_leg = find_leg(legs, kVlmStageId);
    const auto* image_leg = find_leg(legs, kImageStageId);
    const auto* tts_leg = find_leg(legs, kTtsStageId);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(vlm_leg && vlm_leg->modality == UnifiedModality::kText &&
              vlm_leg->state == LegState::kRunning,
          "VLM leg should be running before fan-out");
    check(image_leg && image_leg->modality == UnifiedModality::kImage &&
              image_leg->state == LegState::kPending,
          "image leg should be pending before fan-out");
    check(tts_leg && tts_leg->modality == UnifiedModality::kAudio &&
              tts_leg->state == LegState::kPending,
          "tts leg should be pending before fan-out");
    check(video_leg && video_leg->modality == UnifiedModality::kVideo &&
              video_leg->state == LegState::kPending,
          "video leg should be pending before fan-out");
  }

  h.complete(vlm_submit->request_id, "vlm", true, text_result("the answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  auto video_submit = h.next_submit(h.video_recv);
  check(image_submit && image_submit->request_id == id + ":image",
        "image leg did not get :image child id");
  check(tts_submit && tts_submit->request_id == id + ":tts",
        "tts leg did not get :tts child id");
  check(video_submit && video_submit->request_id == id + ":video",
        "video leg did not get :video child id");
  if (video_submit) {
    StagePayload p = StagePayload::from_value(video_submit->data);
    check(p.request.inputs.find("prompt")->as_str() == "explicit video prompt",
          "explicit video prompt did not win over VLM answer");
    check(p.request.inputs.find("size")->as_str() == "1280x720" &&
              p.request.inputs.find("seconds")->as_int() == 4 &&
              p.request.inputs.find("fps")->as_int() == 24 &&
              p.request.inputs.find("output_format")->as_str() == "mp4",
          "video options were not forwarded to video stage");
    check(p.request.inputs.find("messages") == nullptr,
          "video leg received VLM-only messages");
  }
  {
    const auto legs = engine.legs_snapshot(id);
    const auto* vlm_leg = find_leg(legs, kVlmStageId);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(vlm_leg && vlm_leg->state == LegState::kCompleted,
          "VLM leg should be completed after fan-out");
    check(video_leg && video_leg->state == LegState::kRunning,
          "video leg should be running after fan-out");
  }

  // A stray StreamMessage from the video stage must not leak into ASR handling.
  h.stream(id + ":video", "video", text_chunk("progress", false));

  Value::Map video_meta;
  video_meta["format"] = Value("mp4");
  video_meta["size"] = Value("1280x720");
  video_meta["fps"] = Value(int64_t{24});
  video_meta["seconds"] = Value(int64_t{4});
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(10, '\x89')));
  h.complete(id + ":tts", "tts", true,
             artifact_result("audio", "audio/wav", std::string(20, '\x52')));
  h.complete(id + ":video", "video", true,
             artifact_result("video", "video/mp4", std::string(32, '\x66'),
                             std::move(video_meta)));
  check(engine.wait(id, 5.0), "4-modality request did not complete");

  const auto events = log.snapshot();
  int64_t expected_seq = 0;
  size_t artifacts = 0;
  bool saw_video_artifact = false;
  for (const UnifiedEvent& e : events) {
    check(e.seq == expected_seq++, "4-modality event seq has a gap");
    check(e.session_id == "sess-all-4",
          "4-modality event lost explicit session_id");
    check(e.kind != UnifiedEvent::Kind::kAsrPartial &&
              e.kind != UnifiedEvent::Kind::kAsrFinal,
          "video stage stream leaked into ASR event");
    if (e.kind == UnifiedEvent::Kind::kArtifact) {
      ++artifacts;
      if (e.stage_id == kVideoStageId) {
        saw_video_artifact = true;
        check(e.artifact.find("media_type")->as_str() == "video" &&
                  e.artifact.find("mime_type")->as_str() == "video/mp4",
              "video artifact descriptor mismatch");
      }
    }
  }
  check(artifacts == 3 && saw_video_artifact,
        "expected image, audio and video artifacts");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            terminal->legs.is_array() &&
            terminal->legs.as_array().size() == 3,
        "4-modality terminal missing 3-entry legs array");
  {
    const auto legs = engine.legs_snapshot(id);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(video_leg && video_leg->state == LegState::kCompleted,
          "video leg snapshot not completed at terminal");
  }
  check(engine.in_flight() == 0, "4-modality request stayed in flight");
  check(engine.release(id), "release failed for completed video request");
  check(!h.coordinator.info(id + ":video").has_value(),
        "video child record was not released from coordinator");

  // Fallback prompt rule: omitted video.prompt uses aggregated VLM answer.
  const std::string id2 = engine.submit(
      mixed_request(false, false, "", "Tina", true, "", "sess-all-4"));
  auto vlm2 = h.next_submit(h.vlm_recv);
  check(vlm2.has_value(), "no VLM submit for video fallback prompt");
  h.complete(vlm2->request_id, "vlm", true, text_result("fallback video text"));
  auto vid2 = h.next_submit(h.video_recv);
  check(vid2.has_value(), "no video submit for fallback prompt");
  if (vid2) {
    StagePayload p = StagePayload::from_value(vid2->data);
    check(p.request.inputs.find("prompt")->as_str() == "fallback video text",
          "video leg did not fall back to VLM answer");
  }
  h.complete(id2 + ":video", "video", true,
             artifact_result("video", "video/mp4", std::string(16, '\x66')));
  check(engine.wait(id2, 5.0), "fallback video request did not complete");
  engine.release(id2);
}


void test_mixed_video_failure_and_artifact_limit() {
  Harness h("videofail");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(mixed_request(true, false, "", "Tina", true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "no VLM submit in video failure test");
  h.complete(vlm->request_id, "vlm", true, text_result("scene"));
  check(h.next_submit(h.image_recv).has_value(), "no image submit");
  check(h.next_submit(h.video_recv).has_value(), "no video submit");

  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(8, '\x89')));
  h.complete(id + ":video", "video", false, Value(),
             std::string("video worker crashed"));
  check(engine.wait(id, 5.0), "partial video failure did not settle");

  bool saw_leg_error = false;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind == UnifiedEvent::Kind::kLegError && e.stage_id == kVideoStageId) {
      saw_leg_error = (e.error == "video worker crashed");
    }
  }
  check(saw_leg_error, "missing kLegError for failed video leg");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            log.terminal_count(id) == 1,
        "video leg failure produced wrong terminal");
  if (terminal && terminal->legs.is_array()) {
    bool video_failed = false;
    bool image_completed = false;
    for (const Value& leg : terminal->legs.as_array()) {
      const std::string stage = leg.find("stage")->as_str();
      const std::string state = leg.find("state")->as_str();
      if (stage == kVideoStageId && state == "failed" &&
          leg.find("error") != nullptr) {
        video_failed = true;
      }
      if (stage == kImageStageId && state == "completed") {
        image_completed = true;
      }
    }
    check(video_failed && image_completed,
          "terminal legs did not report video=failed and image=completed");
  }
  {
    const auto legs = engine.legs_snapshot(id);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(video_leg && video_leg->state == LegState::kFailed,
          "video leg snapshot not failed");
  }
  engine.release(id);

  // Oversized video artifact (> 48 MiB) must fail as kLegError without crashing.
  const std::string id2 =
      engine.submit(mixed_request(false, false, "", "Tina", true));
  auto vlm2 = h.next_submit(h.vlm_recv);
  h.complete(vlm2->request_id, "vlm", true, text_result("big"));
  check(h.next_submit(h.video_recv).has_value(), "no video submit for cap");
  h.complete(id2 + ":video", "video", true,
             artifact_result("video", "video/mp4",
                             std::string(kMaxArtifactVideoBytes + 1, '\x00')));
  check(engine.wait(id2, 5.0), "oversized video request did not settle");
  const auto terminal2 = log.terminal_for(id2);
  check(terminal2 && terminal2->kind == UnifiedEvent::Kind::kComplete &&
            terminal2->legs.is_array() &&
            terminal2->legs.as_array()[0].find("state")->as_str() == "failed",
        "oversized video artifact did not become failed leg");
  engine.release(id2);
}


void test_mixed_video_cancel_and_session_ownership() {
  Harness h("videocancel");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(
      mixed_request(false, false, "", "Tina", true, "", "sess-video"));
  auto vlm = h.next_submit(h.vlm_recv);
  h.complete(vlm->request_id, "vlm", true, text_result("clip"));
  check(h.next_submit(h.video_recv).has_value(), "video leg did not start");

  check(engine.cancel_for_session(id, "foreign-session") ==
            UnifiedEngine::CancelStatus::kSessionMismatch,
        "foreign session was allowed to cancel video request");
  check(!h.saw_abort(id + ":video"),
        "foreign session cancel aborted video leg");

  check(engine.cancel_for_session(id, "sess-video") ==
            UnifiedEngine::CancelStatus::kCancelled,
        "owner session cancel failed");
  check(h.wait_abort_on(h.video_recv, id + ":video"),
        "video leg never received abort");
  h.complete(id + ":video", "video", false, Value(),
             std::string("request aborted"));
  check(engine.wait(id, 5.0), "cancelled video request did not settle");

  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled &&
            log.terminal_count(id) == 1,
        "cancelled video request did not produce single kCancelled terminal");
  if (terminal && terminal->legs.is_array()) {
    check(terminal->legs.as_array().size() == 1 &&
              terminal->legs.as_array()[0].find("stage")->as_str() == "video" &&
              terminal->legs.as_array()[0].find("state")->as_str() == "aborted",
          "cancelled terminal did not report video leg as aborted");
  }
  {
    const auto legs = engine.legs_snapshot(id);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(video_leg && video_leg->state == LegState::kAborted,
          "video leg snapshot not aborted");
  }
  check(engine.release(id), "release failed after video cancel");
  check(engine.in_flight() == 0, "in_flight nonzero after video cancel");
  check(!h.coordinator.info(id + ":video").has_value(),
        "video child record leaked after cancel release");

  // Cancel before fan-out: video leg stays unsubmitted and settles as aborted.
  const std::string id2 = engine.submit(
      mixed_request(false, false, "", "Tina", true, "", "sess-video"));
  auto vlm2 = h.next_submit(h.vlm_recv);
  check(vlm2.has_value(), "no VLM submit for pre-fanout cancel");
  check(engine.cancel_for_session(id2, "sess-video") ==
            UnifiedEngine::CancelStatus::kCancelled,
        "pre-fanout cancel failed");
  h.complete(vlm2->request_id, "vlm", false, Value(),
             std::string("request aborted"));
  check(engine.wait(id2, 5.0), "pre-fanout cancelled video did not settle");
  {
    const auto legs = engine.legs_snapshot(id2);
    const auto* video_leg = find_leg(legs, kVideoStageId);
    check(video_leg && video_leg->state == LegState::kAborted,
          "pending video leg was not marked aborted on pre-fanout cancel");
  }
  bool saw_unexpected_video_submit = false;
  while (auto msg = h.video_recv.recv_timeout(100)) {
    if (std::holds_alternative<SubmitMessage>(*msg)) {
      saw_unexpected_video_submit = true;
      break;
    }
  }
  check(!saw_unexpected_video_submit,
        "video leg was submitted despite pre-fanout cancel");
  engine.release(id2);
  check(engine.in_flight() == 0, "in_flight nonzero after pre-fanout cancel");
}


void test_public_http_mixed_video_stream_and_abort() {
  Harness h("publicvideo");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "video HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const std::string base_url =
      "http://127.0.0.1:" + std::to_string(api.bound_port());

  // 1) Streaming 5 MiB fake MP4 video artifact -> 3 base64 chunks + sha256.
  const std::string video_bytes(5u << 20, '\x66');
  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
      {"stream", true},
      {"session_id", "http-video-sess"},
      {"modalities", nlohmann::json::array({"text", "video"})},
      {"video", {{"size", "1280x720"}, {"seconds", 4}, {"fps", 24},
                 {"output_format", "mp4"}}}};

  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = base_url + "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "HTTP video request did not reach VLM");
  h.complete(vlm->request_id, "vlm", true, text_result("the video prompt"));
  auto video_submit = h.next_submit(h.video_recv);
  check(video_submit.has_value(), "HTTP video leg did not start");
  if (video_submit) {
    StagePayload p = StagePayload::from_value(video_submit->data);
    check(p.request.inputs.find("prompt")->as_str() == "the video prompt",
          "HTTP video leg did not use VLM answer as fallback prompt");
    Value::Map extra;
    extra["format"] = Value("mp4");
    extra["size"] = Value("1280x720");
    extra["fps"] = Value(int64_t{24});
    h.complete(video_submit->request_id, "video", true,
               artifact_result("video", "video/mp4", video_bytes,
                               std::move(extra)));
  }

  const auto response = response_future.get();
  check(response.status == 200, "HTTP video SSE returned error");
  check(occurrences(response.body, "data: [DONE]") == 1,
        "HTTP video SSE missing single [DONE]");
  std::string reassembled;
  std::string digest;
  int64_t reported_bytes = 0;
  int64_t last_seq = -1;
  size_t artifact_frames = 0;
  bool terminal_video_completed = false;
  for (const std::string& payload : sse_data_payloads(response.body)) {
    const json frame = json::parse(payload);
    if (!frame.contains("unified")) continue;
    const json& unified = frame["unified"];
    const int64_t seq = unified["seq"].get<int64_t>();
    check(seq == last_seq + 1, "HTTP video unified seq is not gap-free");
    last_seq = seq;
    check(unified["session_id"].get<std::string>() == "http-video-sess",
          "HTTP video event session_id mismatch");
    const std::string kind = unified["kind"].get<std::string>();
    if (kind == "artifact") {
      ++artifact_frames;
      const json& a = unified["artifact"];
      check(a["media_type"].get<std::string>() == "video" &&
                a["mime_type"].get<std::string>() == "video/mp4",
            "HTTP video artifact descriptor mismatch");
      reassembled += util::base64_decode(a["data"].get<std::string>(),
                                         kArtifactChunkTargetBytes + 16);
      if (a.contains("sha256")) {
        digest = a["sha256"].get<std::string>();
        reported_bytes = a["bytes"].get<int64_t>();
      }
    } else if (kind == "complete") {
      if (unified.contains("legs") && unified["legs"].size() == 1 &&
          unified["legs"][0]["stage"] == "video" &&
          unified["legs"][0]["state"] == "completed") {
        terminal_video_completed = true;
      }
    }
  }
  check(artifact_frames == 3, "expected 3 chunks for 5 MiB video artifact");
  check(reassembled == video_bytes &&
            digest == util::sha256_hex(video_bytes) &&
            reported_bytes == static_cast<int64_t>(video_bytes.size()),
        "reassembled HTTP video artifact did not match original bytes/sha256");
  check(terminal_video_completed,
        "HTTP video terminal did not report video leg completed");
  wait_until([&] { return engine.in_flight() == 0; },
             "HTTP video request stayed in flight");

  // 3) /abort with wrong session_id -> 403; matching session_id -> 200 aborts :video.
  auto abort_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = base_url + "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });
  auto vlm_abort = h.next_submit(h.vlm_recv);
  check(vlm_abort.has_value(), "HTTP abort video request did not reach VLM");
  const std::string http_req_id = vlm_abort->request_id;
  h.complete(http_req_id, "vlm", true, text_result("cancel me"));
  auto vid_abort = h.next_submit(h.video_recv);
  check(vid_abort.has_value(), "HTTP abort video leg did not start");

  {
    test_http::HttpRequest bad_abort;
    bad_abort.url = base_url + "/abort";
    bad_abort.body = nlohmann::json{{"request_id", http_req_id},
                                    {"session_id", "wrong-sess"}}
                         .dump();
    bad_abort.headers.emplace("Content-Type", "application/json");
    bool got_403 = false;
    try {
      test_http::perform(bad_abort);
    } catch (const client::Error& err) {
      got_403 = (err.status() == 403);
    }
    check(got_403, "HTTP /abort with wrong session_id did not return 403");
  }
  {
    test_http::HttpRequest good_abort;
    good_abort.url = base_url + "/abort";
    good_abort.body = nlohmann::json{{"request_id", http_req_id},
                                     {"session_id", "http-video-sess"}}
                          .dump();
    good_abort.headers.emplace("Content-Type", "application/json");
    const auto abort_res = test_http::perform(good_abort);
    check(abort_res.status == 200, "HTTP /abort with owner session failed");
  }
  check(h.wait_abort_on(h.video_recv, http_req_id + ":video"),
        "HTTP /abort did not propagate to :video stage");
  h.complete(http_req_id + ":video", "video", false, Value(),
             std::string("request aborted"));
  const auto aborted_resp = abort_future.get();
  check(aborted_resp.status == 200, "aborted HTTP video SSE failed");
  wait_until([&] { return engine.in_flight() == 0; },
             "aborted HTTP video request stayed in flight");

  api.stop();
  server_thread.join();

  // 4) Server without video_stage registered rejects video output with HTTP 400.
  Harness h2("novideo");
  ApiConfig config2;
  config2.host = "127.0.0.1";
  config2.port = 0;
  config2.model = "qwen3-unified";
  OpenAIApi api2(h2.coordinator, config2);
  UnifiedEngine engine2(h2.coordinator, UnifiedConfig{});
  api2.set_unified_engine(engine2, "vlm");
  check(api2.bind(), "no-video HTTP server did not bind");
  h2.start_pump();
  std::thread server2([&] { api2.listen(); });
  {
    test_http::HttpRequest req;
    req.url = "http://127.0.0.1:" + std::to_string(api2.bound_port()) +
              "/v1/chat/completions";
    req.body = body.dump();
    req.headers.emplace("Content-Type", "application/json");
    bool got_400 = false;
    try {
      test_http::perform(req);
    } catch (const client::Error& err) {
      got_400 = (err.status() == 400);
    }
    check(got_400, "unregistered video_stage did not reject video with 400");
  }
  api2.stop();
  server2.join();
}


void test_openai_client_video_and_wire_limit_boundary() {
  Harness h("clientvideo");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 15.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "client video server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  client::OpenAIConfig cfg;
  cfg.base_url = "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/v1";
  cfg.model = "qwen3-unified";
  cfg.max_attempts = 1;
  client::OpenAIClient client(cfg);

  // Client-side validation checks.
  {
    client::ChatRequest bad;
    bad.messages = {client::Message{"user", "clip", {}}};
    bad.modalities = {"text"};
    bad.stream = true;
    bad.video = client::VideoOutput{};
    bool rejected = false;
    try {
      client.chat(bad);
    } catch (const client::Error& err) {
      rejected = (err.code() == client::ErrorCode::kConfig);
    }
    check(rejected, "OpenAIClient accepted video options without video modality");
  }

  // End-to-end OpenAIClient::chat -> OpenAIApi -> UnifiedEngine -> :video.
  const std::string small_mp4(64 * 1024, '\x66');
  client::ChatRequest req;
  req.messages = {client::Message{"user", "make a clip", {}}};
  req.modalities = {"text", "video"};
  req.stream = true;
  client::VideoOutput vopt;
  vopt.prompt = "sunset over sea";
  vopt.size = "1280x720";
  vopt.seconds = 4;
  vopt.fps = 24;
  vopt.seed = 7;
  vopt.output_format = "mp4";
  req.video = vopt;

  auto resp_future = std::async(std::launch::async, [&] {
    try {
      return std::pair<std::optional<client::ChatResponse>, std::string>{
          client.chat(req), ""};
    } catch (const std::exception& err) {
      return std::pair<std::optional<client::ChatResponse>, std::string>{
          std::nullopt, err.what()};
    }
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "OpenAIClient video request did not reach VLM");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("vlm answer"));
  auto vid = vlm ? h.next_submit(h.video_recv) : std::nullopt;
  check(vid.has_value(), "OpenAIClient video request did not reach video stage");
  if (vid) {
    StagePayload p = StagePayload::from_value(vid->data);
    check(p.request.inputs.find("prompt")->as_str() == "sunset over sea" &&
              p.request.inputs.find("size")->as_str() == "1280x720" &&
              p.request.inputs.find("seconds")->as_int() == 4 &&
              p.request.inputs.find("fps")->as_int() == 24 &&
              p.request.inputs.find("seed")->as_int() == 7 &&
              p.request.inputs.find("output_format")->as_str() == "mp4",
          "OpenAIClient did not forward VideoOutput options to video stage");
    Value::Map extra;
    extra["format"] = Value("mp4");
    extra["size"] = Value("1280x720");
    h.complete(vid->request_id, "video", true,
               artifact_result("video", "video/mp4", small_mp4,
                               std::move(extra)));
  }
  const auto [resp_opt, resp_err] = resp_future.get();
  check(resp_opt.has_value(),
        ("OpenAIClient::chat failed: " + resp_err).c_str());
  if (resp_opt) {
    const client::ChatResponse& resp = *resp_opt;
    check(resp.artifacts.size() == 1 &&
              resp.artifacts[0].media_type == "video" &&
              resp.artifacts[0].mime_type == "video/mp4" &&
              resp.artifacts[0].data == small_mp4 &&
              resp.artifacts[0].sha256 == util::sha256_hex(small_mp4),
          "OpenAIClient::chat did not decode and verify video artifact");
    check(resp.legs.is_array() && resp.legs.size() == 1 &&
              resp.legs[0]["stage"] == "video" &&
              resp.legs[0]["state"] == "completed",
          "OpenAIClient::chat terminal legs missing completed video");
  }
  wait_until([&] { return engine.in_flight() == 0; },
             "OpenAIClient video request stayed in flight");

  api.stop();
  server_thread.join();

  // 48 MiB MP4 wire-limit boundary: 48 MiB decoded == 64 MiB base64, so with
  // SSE/JSON envelopes the wire stream exceeds the 64 MiB text-only cap and
  // requires mixed_output to select kMixedStreamWireBytes (96 MiB).
  httplib::Server mock_server;
  constexpr size_t kChunkBytes = 2u << 20;
  constexpr size_t kChunkCount = 24;  // 24 * 2 MiB == 48 MiB exact
  const std::string one_chunk_raw(kChunkBytes, '\x5a');
  const std::string one_chunk_b64 = util::base64_encode(one_chunk_raw);
  const std::string full_48m_sha =
      util::sha256_hex(std::string(kChunkBytes * kChunkCount, '\x5a'));

  mock_server.Post(
      "/v1/chat/completions",
      [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [&](size_t, httplib::DataSink& sink) {
              auto write_frame = [&](const json& j) {
                const std::string line = "data: " + j.dump() + "\n\n";
                return sink.write(line.data(), line.size());
              };
              int64_t seq = 0;
              for (size_t i = 0; i < kChunkCount; ++i) {
                json art = {{"artifact_id", "art-0"},
                            {"media_type", "video"},
                            {"mime_type", "video/mp4"},
                            {"encoding", "base64"},
                            {"data", one_chunk_b64},
                            {"index", static_cast<int64_t>(i)},
                            {"total", static_cast<int64_t>(kChunkCount)},
                            {"format", "mp4"}};
                if (i + 1 == kChunkCount) {
                  art["bytes"] =
                      static_cast<int64_t>(kChunkBytes * kChunkCount);
                  art["sha256"] = full_48m_sha;
                }
                json frame = {
                    {"id", "mock-48m"},
                    {"object", "chat.completion.chunk"},
                    {"created", 0},
                    {"model", "qwen3-unified"},
                    {"choices",
                     {{{"index", 0},
                       {"delta", json::object()},
                       {"finish_reason", nullptr}}}},
                    {"unified",
                     {{"kind", "artifact"},
                      {"stage", "video"},
                      {"seq", seq++},
                      {"session_id", "s-48m"},
                      {"is_final", true},
                      {"text", ""},
                      {"artifact", std::move(art)}}}};
                if (!write_frame(frame)) return false;
              }
              json done = {
                  {"id", "mock-48m"},
                  {"object", "chat.completion.chunk"},
                  {"created", 0},
                  {"model", "qwen3-unified"},
                  {"choices",
                   {{{"index", 0},
                     {"delta", json::object()},
                     {"finish_reason", "stop"}}}},
                  {"unified",
                   {{"kind", "complete"},
                    {"stage", "vlm"},
                    {"seq", seq++},
                    {"session_id", "s-48m"},
                    {"is_final", true},
                    {"text", ""},
                    {"legs",
                     {{{"stage", "video"}, {"state", "completed"}}}}}}};
              if (!write_frame(done)) return false;
              static const std::string kDone = "data: [DONE]\n\n";
              sink.write(kDone.data(), kDone.size());
              sink.done();
              return true;
            });
      });
  const int mock_port = mock_server.bind_to_any_port("127.0.0.1");
  check(mock_port > 0, "mock 48 MiB server failed to bind");
  std::thread mock_thread([&] { mock_server.listen_after_bind(); });

  client::OpenAIConfig cfg48;
  cfg48.base_url = "http://127.0.0.1:" + std::to_string(mock_port) + "/v1";
  cfg48.model = "qwen3-unified";
  cfg48.max_attempts = 1;
  client::OpenAIClient client48(cfg48);
  client::ChatRequest req48;
  req48.messages = {client::Message{"user", "max video", {}}};
  req48.modalities = {"text", "video"};
  req48.stream = true;
  std::optional<client::ChatResponse> resp48;
  std::string err48;
  try {
    resp48 = client48.chat(req48);
  } catch (const std::exception& err) {
    err48 = err.what();
  }
  mock_server.stop();
  mock_thread.join();

  check(resp48.has_value() && resp48->artifacts.size() == 1 &&
            resp48->artifacts[0].media_type == "video" &&
            resp48->artifacts[0].data.size() == kChunkBytes * kChunkCount &&
            resp48->artifacts[0].sha256 == full_48m_sha,
        ("OpenAIClient failed 48 MiB base64+envelope video wire boundary: " +
         err48)
            .c_str());
}


void test_non_unified_null_video_field_compatible() {
  Harness h("nonunifnull");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "legacy-chat";
  config.entry_stage = "vlm";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  check(api.bind(), "non-unified server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const std::string url =
      "http://127.0.0.1:" + std::to_string(api.bound_port()) +
      "/v1/chat/completions";

  // "video": null (plus null modalities/image/audio) must be accepted.
  auto future = std::async(std::launch::async, [&] {
    test_http::HttpRequest req;
    req.url = url;
    req.body = nlohmann::json{
                   {"model", "legacy-chat"},
                   {"messages", nlohmann::json::array(
                                    {nlohmann::json{{"role", "user"},
                                                    {"content", "hello"}}})},
                   {"stream", false},
                   {"modalities", nullptr},
                   {"image", nullptr},
                   {"audio", nullptr},
                   {"video", nullptr}}
                   .dump();
    req.headers.emplace("Content-Type", "application/json");
    try {
      return std::pair<int, std::string>{test_http::perform(req).status, ""};
    } catch (const client::Error& err) {
      return std::pair<int, std::string>{err.status(), err.what()};
    }
  });
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "non-unified request with video:null did not submit");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("ok"));
  const auto [status_null, err_null] = future.get();
  check(status_null == 200,
        ("non-unified request with video:null returned " +
         std::to_string(status_null) + ": " + err_null)
            .c_str());

  // Non-null "video": {} must still be rejected with 400 in non-unified mode.
  {
    test_http::HttpRequest req;
    req.url = url;
    req.body = nlohmann::json{
                   {"model", "legacy-chat"},
                   {"messages", nlohmann::json::array(
                                    {nlohmann::json{{"role", "user"},
                                                    {"content", "hello"}}})},
                   {"stream", true},
                   {"video", nlohmann::json::object()}}
                   .dump();
    req.headers.emplace("Content-Type", "application/json");
    bool got_400 = false;
    try {
      test_http::perform(req);
    } catch (const client::Error& err) {
      got_400 = (err.status() == 400);
    }
    check(got_400, "non-unified request with non-null video was not rejected");
  }

  api.stop();
  server_thread.join();
}


void test_direct_engine_video_input_modality_rejected_even_with_video_stage() {
  Harness h("directvidin");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();

  StagePayload payload;
  Value::Map message;
  message["role"] = Value("user");
  message["content"] = Value("describe video");
  Value::Map inputs;
  inputs["messages"] = Value(Value::Array{Value(std::move(message))});
  inputs["modalities"] = Value(Value::Array{Value("video")});
  payload.request.inputs = Value(std::move(inputs));

  bool rejected = false;
  try {
    engine.submit(std::move(payload));
  } catch (const ProtocolError&) {
    rejected = true;
  }
  check(rejected,
        "direct submit with inputs.modalities=[video] silently degraded to text");
  check(engine.in_flight() == 0, "rejected direct submit leaked in_flight");
}


void test_mixed_artifact_aggregate_60mib_boundary() {
  Harness h("agg60m");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  // Exact 60 MiB: 40 MiB image + 20 MiB video -> both succeed.
  {
    const std::string id =
        engine.submit(mixed_request(true, false, "", "Tina", true));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "no VLM submit for exact 60 MiB test");
    h.complete(vlm->request_id, "vlm", true, text_result("exact 60"));
    check(h.next_submit(h.image_recv).has_value(), "no image submit");
    check(h.next_submit(h.video_recv).has_value(), "no video submit");

    h.complete(id + ":image", "image", true,
               artifact_result("image", "image/png",
                               std::string(40u << 20, '\x89')));
    h.complete(id + ":video", "video", true,
               artifact_result("video", "video/mp4",
                               std::string(20u << 20, '\x66')));
    check(engine.wait(id, 10.0), "exact 60 MiB request did not settle");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() && terminal->legs.as_array().size() == 2,
          "exact 60 MiB request did not complete with two legs");
    if (terminal && terminal->legs.is_array()) {
      for (const Value& leg : terminal->legs.as_array()) {
        check(leg.find("state")->as_str() == "completed",
              "exact 60 MiB leg was not completed");
      }
    }
    engine.release(id);
  }

  // Over 60 MiB: 40 MiB image succeeds, 20 MiB + 1 video fails without emitting
  // any partial video artifact and without aborting the concurrent TTS leg.
  {
    const std::string id =
        engine.submit(mixed_request(true, true, "", "Tina", true));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "no VLM submit for >60 MiB test");
    h.complete(vlm->request_id, "vlm", true, text_result("over 60"));
    check(h.next_submit(h.image_recv).has_value(), "no image submit");
    check(h.next_submit(h.tts_recv).has_value(), "no tts submit");
    check(h.next_submit(h.video_recv).has_value(), "no video submit");

    h.complete(id + ":image", "image", true,
               artifact_result("image", "image/png",
                               std::string(40u << 20, '\x89')));
    h.complete(id + ":video", "video", true,
               artifact_result("video", "video/mp4",
                               std::string((20u << 20) + 1, '\x66')));
    // TTS must NOT be aborted by video exceeding the aggregate cap.
    check(!h.saw_abort(id + ":tts"),
          "video aggregate cap overflow aborted concurrent TTS leg");
    h.complete(id + ":tts", "tts", true,
               artifact_result("audio", "audio/wav", std::string(1024, '\x52')));
    check(engine.wait(id, 10.0), "over-60 MiB request did not settle");

    size_t video_artifacts = 0;
    size_t video_leg_errors = 0;
    size_t tts_artifacts = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.request_id != id) continue;
      if (e.kind == UnifiedEvent::Kind::kArtifact && e.stage_id == kVideoStageId) {
        ++video_artifacts;
      }
      if (e.kind == UnifiedEvent::Kind::kLegError && e.stage_id == kVideoStageId) {
        ++video_leg_errors;
      }
      if (e.kind == UnifiedEvent::Kind::kArtifact && e.stage_id == kTtsStageId) {
        ++tts_artifacts;
      }
    }
    check(video_artifacts == 0,
          "failed >60 MiB video leg emitted partial artifact chunks");
    check(video_leg_errors == 1,
          "failed >60 MiB video leg did not emit kLegError");
    check(tts_artifacts == 1,
          "concurrent TTS leg did not deliver its artifact");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() && terminal->legs.as_array().size() == 3,
          "over-60 MiB terminal missing 3-entry legs array");
    if (terminal && terminal->legs.is_array()) {
      std::map<std::string, std::string> states;
      for (const Value& leg : terminal->legs.as_array()) {
        states[leg.find("stage")->as_str()] = leg.find("state")->as_str();
      }
      check(states["image"] == "completed" && states["tts"] == "completed" &&
                states["video"] == "failed",
            "over-60 MiB terminal leg states mismatch");
    }
    engine.release(id);
    check(engine.in_flight() == 0, "over-60 MiB request stayed in flight");
  }
}


void test_public_http_video_url_input() {
  Harness h("videourl");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "video_url HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const std::string url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                          "/v1/chat/completions";
  const std::string data_vid = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";

  // 1. Valid video_url + text reaches VLM with video_url intact.
  nlohmann::json ok_body = {
      {"model", "qwen3-unified"},
      {"stream", false},
      {"messages", nlohmann::json::array({nlohmann::json{
                       {"role", "user"},
                       {"content",
                        nlohmann::json::array({
                            nlohmann::json{{"type", "video_url"},
                                           {"video_url", {{"url", data_vid}}}},
                            nlohmann::json{{"type", "text"},
                                           {"text", "describe the clip"}},
                        })}}})}};
  auto fut = std::async(std::launch::async, [&] {
    test_http::HttpRequest req;
    req.url = url;
    req.body = ok_body.dump();
    req.headers.emplace("Content-Type", "application/json");
    return test_http::perform(req);
  });
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "video_url request did not reach VLM");
  if (vlm) {
    bool saw_video_part = false;
    const StagePayload payload = StagePayload::from_value(vlm->data);
    const Value* msgs = payload.request.inputs.find("messages");
    if (msgs != nullptr && msgs->is_array()) {
      for (const Value& m : msgs->as_array()) {
        const Value* c = m.find("content");
        if (c != nullptr && c->is_array()) {
          for (const Value& p : c->as_array()) {
            const Value* t = p.find("type");
            const Value* vu = p.find("video_url");
            if (t != nullptr && t->is_str() && t->as_str() == "video_url" &&
                vu != nullptr && vu->is_map() && vu->find("url") != nullptr &&
                vu->find("url")->as_str() == data_vid) {
              saw_video_part = vu->as_map().size() == 1 &&
                               vu->find("frame_selection") == nullptr;
            }
          }
        }
      }
    }
    check(saw_video_part, "VLM submission did not preserve video_url part");
    h.complete(vlm->request_id, "vlm", true, text_result("A glowing lantern."));
  }
  const auto ok_res = fut.get();
  check(ok_res.status == 200 &&
            ok_res.body.find("A glowing lantern.") != std::string::npos,
        "video_url HTTP request did not return VLM answer");

  // Temporal opt-in is preserved end to end; no server-side default option is
  // injected into the legacy request above.
  nlohmann::json temporal_body = ok_body;
  temporal_body["messages"][0]["content"][0]["video_url"]["frame_selection"] = {
      {"policy", "temporal"}, {"motion_threshold", 0.04}, {"scene_threshold", 0.3}};
  auto temporal_fut = std::async(std::launch::async, [&] {
    test_http::HttpRequest req;
    req.url = url;
    req.body = temporal_body.dump();
    req.headers.emplace("Content-Type", "application/json");
    return test_http::perform(req);
  });
  auto temporal_vlm = h.next_submit(h.vlm_recv);
  check(temporal_vlm.has_value(), "temporal video request did not reach VLM");
  if (temporal_vlm) {
    const StagePayload payload = StagePayload::from_value(temporal_vlm->data);
    const Value* msgs = payload.request.inputs.find("messages");
    bool saw_temporal = false;
    if (msgs != nullptr && msgs->is_array() && !msgs->as_array().empty()) {
      const Value* content = msgs->as_array()[0].find("content");
      if (content != nullptr && content->is_array() && !content->as_array().empty()) {
        const Value* video = content->as_array()[0].find("video_url");
        const Value* selection = video != nullptr && video->is_map()
                                     ? video->find("frame_selection")
                                     : nullptr;
        if (selection != nullptr && selection->is_map()) {
          const Value* policy = selection->find("policy");
          const Value* motion = selection->find("motion_threshold");
          const Value* scene = selection->find("scene_threshold");
          saw_temporal = policy != nullptr && policy->as_str() == "temporal" &&
                         motion != nullptr && motion->as_double() == 0.04 &&
                         scene != nullptr && scene->as_double() == 0.3;
        }
      }
    }
    check(saw_temporal, "VLM submission dropped temporal frame_selection options");
    h.complete(temporal_vlm->request_id, "vlm", true, text_result("Scene change."));
  }
  check(temporal_fut.get().status == 200, "temporal video request failed");

  // Explicit 4/8/16 survives both public JSON and SSE and both native policies.
  for (const bool stream : {false, true}) {
    for (const char* policy : {"uniform", "temporal"}) {
      for (const int budget : {4, 8, 16}) {
        nlohmann::json budget_body = ok_body;
        budget_body["stream"] = stream;
        budget_body["messages"][0]["content"][0]["video_url"]["frame_selection"] = {
            {"policy", policy}, {"max_frames", budget}};
        auto budget_fut = std::async(std::launch::async, [&] {
          test_http::HttpRequest req;
          req.url = url;
          req.body = budget_body.dump();
          req.headers.emplace("Content-Type", "application/json");
          return test_http::perform(req);
        });
        auto budget_vlm = h.next_submit(h.vlm_recv);
        check(budget_vlm.has_value(), "budgeted video request did not reach VLM");
        if (budget_vlm) {
          const StagePayload payload = StagePayload::from_value(budget_vlm->data);
          const Value* msgs = payload.request.inputs.find("messages");
          const Value* content = msgs != nullptr && msgs->is_array()
                                     ? msgs->as_array()[0].find("content") : nullptr;
          const Value* video = content != nullptr && content->is_array()
                                   ? content->as_array()[0].find("video_url") : nullptr;
          const Value* selection = video != nullptr && video->is_map()
                                       ? video->find("frame_selection") : nullptr;
          const Value* frames = selection != nullptr && selection->is_map()
                                    ? selection->find("max_frames") : nullptr;
          check(frames != nullptr && frames->is_int() && frames->as_int() == budget,
                "public JSON/SSE dropped or changed the explicit frame budget");
          h.complete(budget_vlm->request_id, "vlm", true, text_result("Budget accepted."));
        }
        const auto response = budget_fut.get();
        check(response.status == 200 &&
                  (!stream || response.body.ends_with("data: [DONE]\n\n")),
              "public JSON/SSE rejected a valid 4/8/16 frame budget");
      }
    }
  }

  // 2. Rejects non-data video_url and image_url + video_url in the same turn.
  const auto expect_400 = [&](const nlohmann::json& bad_body, const char* msg) {
    bool rejected = false;
    try {
      test_http::HttpRequest req;
      req.url = url;
      req.body = bad_body.dump();
      req.headers.emplace("Content-Type", "application/json");
      (void)test_http::perform(req);
    } catch (const client::Error& err) {
      rejected = (err.status() == 400);
    }
    check(rejected, msg);
  };

  expect_400(
      nlohmann::json{
          {"model", "qwen3-unified"},
          {"messages",
           nlohmann::json::array({nlohmann::json{
               {"role", "user"},
               {"content",
                nlohmann::json::array({nlohmann::json{
                    {"type", "video_url"},
                    {"video_url", {{"url", "https://example.com/a.mp4"}}}}})}}})}},
      "non-data video_url was not rejected with 400");

  expect_400(
      nlohmann::json{
          {"model", "qwen3-unified"},
          {"messages",
           nlohmann::json::array({nlohmann::json{
               {"role", "user"},
               {"content",
                nlohmann::json::array({
                    nlohmann::json{
                        {"type", "image_url"},
                        {"image_url", {{"url", "data:image/png;base64,AAAA"}}}},
                    nlohmann::json{{"type", "video_url"},
                                   {"video_url", {{"url", data_vid}}}},
                })}}})}},
      "combining image_url and video_url was not rejected with 400");

  auto selection_body = [&](nlohmann::json selection) {
    nlohmann::json body = ok_body;
    body["messages"][0]["content"][0]["video_url"]["frame_selection"] =
        std::move(selection);
    return body;
  };
  expect_400(selection_body({{"policy", "random"}}),
             "unknown video frame policy was not rejected");
  expect_400(selection_body({{"policy", "temporal"}, {"motion_threshold", -0.01}}),
             "negative motion threshold was not rejected");
  expect_400(selection_body({{"policy", "temporal"}, {"scene_threshold", 1.01}}),
             "scene threshold above one was not rejected");
  expect_400(selection_body({{"policy", "temporal"}, {"max_frames", 1000}}),
             "API frame budget override above sixteen was not rejected");
  for (const nlohmann::json& invalid : std::vector<nlohmann::json>{
           true, 4.0, "4", 0, -4, 3, 17, std::numeric_limits<uint64_t>::max()}) {
    expect_400(selection_body({{"policy", "uniform"}, {"max_frames", invalid}}),
               "non-integer, unsupported, or overflowing frame budget was not rejected");
  }
  expect_400(selection_body({{"policy", "uniform"}, {"motion_threshold", 0.1}}),
             "uniform policy with an ignored threshold was not rejected");
  expect_400(selection_body(nlohmann::json::array()),
             "non-object frame_selection was not rejected");
  expect_400(selection_body({{"policy", "uniform"}, {"unexpected_key", 1}}),
             "unknown frame_selection field was not rejected");
  expect_400(selection_body({{"policy", "temporal"}, {"motion_threshold", "0.02"}}),
             "string motion threshold was not rejected");

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "video_url request stayed in flight");
}


void test_public_http_video_teacache_thresh() {
  Harness h("teacache");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "teacache server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string base =
      "http://127.0.0.1:" + std::to_string(api.bound_port());

  auto post_json = [&](const std::string& path, const nlohmann::json& body) {
    test_http::HttpRequest req;
    req.url = base + path;
    req.body = body.dump();
    req.headers.emplace("Content-Type", "application/json");
    req.timeout = client::Milliseconds{8000};
    try {
      return test_http::perform(req);
    } catch (const client::Error& err) {
      test_http::HttpResponse out;
      out.status = err.status();
      out.body = err.what();
      return out;
    }
  };

  // 1. Omitted video.teacache_thresh must NOT send or override on chat.
  {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "waves"}}})},
        {"stream", false},
        {"modalities", nlohmann::json::array({"text", "video"})},
        {"video", {{"prompt", "ocean waves"}, {"size", "704x480"}}}};
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/chat/completions", body);
    });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "teacache default chat did not reach VLM");
    if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("ok"));
    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "teacache default chat did not reach video stage");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      check(p.request.inputs.find("teacache_thresh") == nullptr,
            "omitted video.teacache_thresh must not be injected");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4DEFAULT"));
    }
    check(fut.get().status == 200, "teacache default chat must return 200");
  }

  // 2. Valid video.teacache_thresh values (0.0, 0.05, 0.25) forward intact.
  for (double thresh : {0.0, 0.05, 0.25}) {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "fast"}}})},
        {"stream", false},
        {"modalities", nlohmann::json::array({"text", "video"})},
        {"video",
         {{"prompt", "fast ocean waves"},
          {"size", "704x480"},
          {"teacache_thresh", thresh}}}};
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/chat/completions", body);
    });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "teacache chat did not reach VLM");
    if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("ok"));
    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "teacache chat did not reach video stage");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      const Value* tc = p.request.inputs.find("teacache_thresh");
      check(tc != nullptr && (tc->is_float() || tc->is_int()) &&
                std::fabs(tc->as_double() - thresh) < 1e-9,
            "video.teacache_thresh did not forward exact value on chat");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4FAST"));
    }
    check(fut.get().status == 200, "valid teacache chat must return 200");
  }

  // 3. Narrative visual_slot video dispatch forwards video.teacache_thresh.
  {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "story"}}})},
        {"stream", true},
        {"modalities", nlohmann::json::array({"text", "video"})},
        {"video", {{"size", "704x480"}, {"teacache_thresh", 0.05}}},
        {"narrative",
         {{"enabled", true}, {"visual_mode", "video"}, {"max_slots", 2}}}};
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/chat/completions", body);
    });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "narrative teacache chat did not reach VLM");
    if (vlm) {
      const std::string reply = "Scene one.\n[[video: waves crashing on rocks]]\nDone.";
      h.stream(vlm->request_id, "vlm", text_chunk(reply, false));
      h.complete(vlm->request_id, "vlm", true, text_result(reply));
    }
    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "narrative video slot did not reach video stage");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      const Value* tc = p.request.inputs.find("teacache_thresh");
      check(tc != nullptr && (tc->is_float() || tc->is_int()) &&
                std::fabs(tc->as_double() - 0.05) < 1e-9,
            "narrative video slot did not forward video.teacache_thresh");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4SLOT"));
    }
    check(fut.get().status == 200, "narrative teacache SSE must return 200");
  }

  // 4. POST /v1/visual/render forwards omitted & valid teacache_thresh on video.
  {
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/visual/render",
                       {{"kind", "video"}, {"prompt", "calm lake"}});
    });
    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "visual render default video did not reach stage");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      check(p.request.inputs.find("teacache_thresh") == nullptr,
            "visual render omitted teacache_thresh must not be injected");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4VR0"));
    }
    check(fut.get().status == 200, "visual render default video must return 200");
  }
  for (double thresh : {0.0, 0.05, 0.25}) {
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/visual/render",
                       {{"kind", "video"},
                        {"prompt", "fast lake"},
                        {"teacache_thresh", thresh}});
    });
    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "visual render teacache video did not reach stage");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      const Value* tc = p.request.inputs.find("teacache_thresh");
      check(tc != nullptr && (tc->is_float() || tc->is_int()) &&
                std::fabs(tc->as_double() - thresh) < 1e-9,
            "visual render teacache_thresh did not forward exact value");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4VR1"));
    }
    check(fut.get().status == 200, "visual render valid teacache must return 200");
  }

  // 5. Reject invalid video.teacache_thresh on both /v1/chat/completions and
  //    /v1/visual/render with HTTP 400.
  auto bad_chat = [&](nlohmann::json tc_val) {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
        {"stream", false},
        {"video", {{"prompt", "x"}, {"teacache_thresh", std::move(tc_val)}}}};
    return post_json("/v1/chat/completions", body).status;
  };
  check(bad_chat(-0.01) == 400, "chat video.teacache_thresh=-0.01 must return 400");
  check(bad_chat(0.30) == 400, "chat video.teacache_thresh=0.30 must return 400");
  check(bad_chat("0.05") == 400, "chat video.teacache_thresh string must return 400");
  check(bad_chat(true) == 400, "chat video.teacache_thresh bool must return 400");

  auto bad_vr = [&](nlohmann::json tc_val) {
    return post_json("/v1/visual/render",
                     {{"kind", "video"},
                      {"prompt", "x"},
                      {"teacache_thresh", std::move(tc_val)}})
        .status;
  };
  check(bad_vr(-0.01) == 400, "visual render teacache_thresh=-0.01 must return 400");
  check(bad_vr(0.30) == 400, "visual render teacache_thresh=0.30 must return 400");
  check(bad_vr("0.05") == 400, "visual render teacache_thresh string must return 400");
  check(bad_vr(true) == 400, "visual render teacache_thresh bool must return 400");
  check(post_json("/v1/visual/render",
                  {{"kind", "image"}, {"prompt", "x"}, {"teacache_thresh", 0.05}})
                .status == 400,
        "visual render teacache_thresh on kind image must return 400");

  // 6. Direct UnifiedEngine schema validation rejects invalid teacache_thresh.
  for (Value bad_val : {Value(-0.01), Value(0.30), Value("0.05"), Value(true)}) {
    StagePayload payload;
    Value::Map inputs;
    Value::Map msg;
    msg["role"] = Value("user");
    msg["content"] = Value("hi");
    inputs["messages"] = Value(Value::Array{Value(std::move(msg))});
    inputs["output_modalities"] = Value(Value::Array{Value("video")});
    Value::Map vopts;
    vopts["teacache_thresh"] = std::move(bad_val);
    inputs["video_options"] = Value(std::move(vopts));
    payload.request.inputs = Value(std::move(inputs));
    bool rejected = false;
    try {
      (void)engine.submit(std::move(payload));
    } catch (const ProtocolError&) {
      rejected = true;
    }
    check(rejected, "UnifiedEngine must reject invalid video_options.teacache_thresh");
  }

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "teacache HTTP requests stayed in flight");
}


}  // namespace uctest
}  // namespace umminfer
