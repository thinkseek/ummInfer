// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

std::vector<StagePayload> reach_output_barrier(
    Harness& h, UnifiedEngine& engine, const std::string& id,
    const std::string& answer, bool expect_tts = true) {
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "mixed request did not reach the VLM");
  h.complete(vlm ? vlm->request_id : id, "vlm", true,
             text_result(answer));
  std::vector<StagePayload> legs;
  // Only the legs the request asked for are awaited: a leg that was never
  // requested would wait out the whole budget and then report a missing
  // submit the contract never promised.
  auto image = h.next_submit(h.image_recv);
  check(image.has_value(), "image leg was not submitted");
  if (image) legs.push_back(StagePayload::from_value(image->data));
  if (!expect_tts) return legs;
  auto tts = h.next_submit(h.tts_recv);
  check(tts.has_value(), "tts leg was not submitted");
  if (tts) legs.push_back(StagePayload::from_value(tts->data));
  return legs;
}


void test_mixed_fanout_join_and_prompt_rules() {
  Harness h("mixedjoin");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(mixed_request(true, true, "explicit prompt"));
  auto vlm_submit = h.next_submit(h.vlm_recv);
  check(vlm_submit.has_value(), "no VLM submit");
  h.complete(vlm_submit->request_id, "vlm", true, text_result("the answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  check(image_submit && image_submit->request_id == id + ":image",
        "image leg id is not the derived :image child id");
  check(tts_submit && tts_submit->request_id == id + ":tts",
        "tts leg id is not the derived :tts child id");
  if (image_submit) {
    StagePayload p = StagePayload::from_value(image_submit->data);
    check(p.request.inputs.find("prompt")->as_str() == "explicit prompt",
          "explicit image prompt did not win over the VLM answer");
    check(p.request.inputs.find("messages") == nullptr,
          "image leg received VLM-only messages");
  }
  if (tts_submit) {
    StagePayload p = StagePayload::from_value(tts_submit->data);
    check(p.request.inputs.find("text")->as_str() == "the answer",
          "tts input is not the aggregated VLM answer");
    check(p.request.inputs.find("voice")->as_str() == "Tina" &&
              p.request.inputs.find("sample_rate")->as_int() == 24000,
          "tts options were not forwarded");
  }

  const std::string image_bytes(10, '\x89');
  const std::string audio_bytes(20, '\x52');
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", image_bytes));
  h.complete(id + ":tts", "tts", true,
             artifact_result("audio", "audio/wav", audio_bytes));
  check(engine.wait(id, 5.0), "mixed request did not complete");

  const auto events = log.snapshot();
  int64_t expected_seq = 0;
  size_t artifacts = 0;
  for (const UnifiedEvent& e : events) {
    check(e.seq == expected_seq++, "mixed event seq has a gap");
    if (e.kind == UnifiedEvent::Kind::kArtifact) {
      ++artifacts;
      check(e.artifact_bytes != nullptr &&
                e.artifact_bytes->substr(e.artifact_offset,
                                         e.artifact_length)
                        .size() == e.artifact_length,
            "artifact chunk does not cover its declared slice");
      check(e.artifact.find("artifact_id") != nullptr,
            "artifact descriptor missing artifact_id");
    }
  }
  check(artifacts == 2, "expected one artifact event per small artifact");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            terminal->legs.is_array() &&
            terminal->legs.as_array().size() == 2,
        "mixed terminal is not one kComplete with a two-entry legs array");
  if (terminal) {
    for (const Value& leg : terminal->legs.as_array()) {
      check(leg.find("state")->as_str() == "completed",
            "a successful leg is not marked completed");
    }
  }
  check(engine.in_flight() == 0, "mixed request stayed in flight");
  engine.release(id);
}


void test_mixed_image_prompt_falls_back_to_answer() {
  Harness h("mixedprompt");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  const std::string id = engine.submit(mixed_request(true, false));
  auto vlm_submit = h.next_submit(h.vlm_recv);
  h.complete(vlm_submit->request_id, "vlm", true,
             text_result("fallback answer"));
  auto image_submit = h.next_submit(h.image_recv);
  check(image_submit.has_value(), "image leg did not start");
  if (image_submit) {
    StagePayload p = StagePayload::from_value(image_submit->data);
    check(p.request.inputs.find("prompt")->as_str() == "fallback answer",
          "image leg did not fall back to the VLM answer");
  }
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(5, 'x')));
  check(engine.wait(id, 5.0), "image-only mixed request did not complete");
  engine.release(id);
}


void test_mixed_partial_leg_failure_keeps_artifacts() {
  Harness h("mixedpartial");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(mixed_request(true, true));
  reach_output_barrier(h, engine, id, "answer");
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(7, 'p')));
  h.complete(id + ":tts", "tts", false, Value(),
             std::string("tts worker down"));
  check(engine.wait(id, 5.0), "partial-failure request did not settle");

  const auto events = log.snapshot();
  size_t leg_errors = 0;
  size_t artifacts = 0;
  for (const UnifiedEvent& e : events) {
    if (e.kind == UnifiedEvent::Kind::kLegError) {
      ++leg_errors;
      check(e.stage_id == kTtsStageId && e.error == "tts worker down",
            "leg_error does not name the failed tts leg");
    }
    if (e.kind == UnifiedEvent::Kind::kArtifact) ++artifacts;
  }
  check(leg_errors == 1 && artifacts == 1,
        "partial failure did not keep the delivered image artifact");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            log.terminal_count(id) == 1,
        "a leg failure produced the wrong terminal or more than one");
  if (terminal) {
    const auto& legs = terminal->legs.as_array();
    check(legs.size() == 2, "terminal legs array does not cover both legs");
    bool tts_failed = false;
    for (const Value& leg : legs) {
      if (leg.find("stage")->as_str() == kTtsStageId) {
        tts_failed = leg.find("state")->as_str() == "failed" &&
                     leg.find("error") != nullptr;
      }
    }
    check(tts_failed, "terminal does not report the failed tts leg");
  }
  engine.release(id);
}


void test_mixed_cancel_aborts_every_submitted_leg() {
  Harness h("mixedcancel");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(mixed_request(true, true));
  reach_output_barrier(h, engine, id, "answer");
  check(engine.cancel(id), "cancel rejected an active mixed request");
  check(h.wait_abort(id + ":image"), "image leg never received abort");
  check(h.wait_abort(id + ":tts"), "tts leg never received abort");
  // Abort completions arrive through the same pump; both legs must settle
  // before the single terminal.
  h.complete(id + ":image", "image", false, Value(),
             std::string("request aborted"));
  h.complete(id + ":tts", "tts", false, Value(),
             std::string("request aborted"));
  check(engine.wait(id, 5.0), "cancelled mixed request did not settle");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled &&
            log.terminal_count(id) == 1,
        "mixed cancel did not produce exactly one cancelled terminal");
  if (terminal && terminal->legs.is_array()) {
    bool image_aborted = false;
    bool tts_aborted = false;
    for (const Value& leg : terminal->legs.as_array()) {
      const Value* stage = leg.find("stage");
      const Value* state = leg.find("state");
      if (stage != nullptr && state != nullptr && stage->is_str() && state->is_str()) {
        if (stage->as_str() == "image" && state->as_str() == "aborted") {
          image_aborted = true;
        }
        if (stage->as_str() == "tts" && state->as_str() == "aborted") {
          tts_aborted = true;
        }
      }
    }
    check(image_aborted, "cancelled mixed terminal did not report image leg as aborted");
    check(tts_aborted, "cancelled mixed terminal did not report tts leg as aborted");
  } else {
    check(false, "cancelled mixed terminal missing legs array");
  }
  engine.release(id);
  check(engine.in_flight() == 0, "in_flight nonzero after cancel and release");
}


void test_streamed_tts_submit_failure_becomes_leg_error() {
  Harness h("streamedttsfail");
  UnifiedConfig cfg = h.mixed_config();
  // Point tts_stage to a stage name that is not registered in Coordinator so
  // Coordinator::submit throws during handle_stream -> drain_sentences_locked.
  cfg.tts_stage = "unregistered_tts";
  UnifiedEngine engine(h.coordinator, cfg);
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  StagePayload req = mixed_request(false, true);
  Value::Map inputs = req.request.inputs.as_map();
  Value::Map audio_opts = inputs["audio_options"].as_map();
  audio_opts["stream"] = Value(true);
  inputs["audio_options"] = Value(std::move(audio_opts));
  req.request.inputs = Value(std::move(inputs));

  const std::string id = engine.submit(std::move(req));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "VLM submit missing for streamed TTS failure test");
  if (!vlm) return;

  // Sentence-ending punctuation triggers drain_sentences_locked inside handle_stream.
  Value::Map delta;
  delta["text"] = Value("Hello world.");
  h.stream(vlm->request_id, "vlm", Value(std::move(delta)));
  h.complete(vlm->request_id, "vlm", true, text_result("Hello world."));

  check(engine.wait(id, 5.0),
        "streamed TTS submit failure must not wedge or kill the coordinator pump");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            log.terminal_count(id) == 1,
        "VLM request must still complete when streamed TTS submit fails");
  bool saw_leg_error = false;
  bool saw_vlm_delta = false;
  {
    std::lock_guard<std::mutex> lock(log.mu);
    for (const auto& e : log.events) {
      if (e.request_id != id) continue;
      if (e.kind == UnifiedEvent::Kind::kLegError && e.stage_id == "tts") {
        saw_leg_error = true;
      }
      if (e.kind == UnifiedEvent::Kind::kVlmDelta && e.text == "Hello world.") {
        saw_vlm_delta = true;
      }
    }
  }
  check(saw_leg_error, "streamed TTS submit failure did not emit kLegError");
  check(saw_vlm_delta, "VLM delta was lost after streamed TTS submit failure");
  bool tts_failed = false;
  if (terminal && terminal->legs.is_array()) {
    for (const Value& leg : terminal->legs.as_array()) {
      const Value* stage = leg.find("stage");
      const Value* state = leg.find("state");
      if (stage != nullptr && state != nullptr && stage->is_str() &&
          state->is_str() && stage->as_str() == "tts" &&
          state->as_str() == "failed") {
        tts_failed = true;
      }
    }
  }
  check(tts_failed, "terminal legs did not report failed tts leg");
  engine.release(id);
}


void test_mixed_cancel_before_fanout_blocks_legs() {
  Harness h("mixednofanout");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  const std::string id = engine.submit(mixed_request(true, true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(engine.cancel(id), "cancel rejected the VLM-phase request");
  check(h.wait_abort(vlm ? vlm->request_id : id),
        "the VLM leg never received abort");
  h.complete(vlm->request_id, "vlm", false, Value(),
             std::string("request aborted"));
  check(engine.wait(id, 5.0), "pre-fanout cancel did not settle");
  check(h.no_submit(h.image_recv), "an image leg started after cancel");
  check(h.no_submit(h.tts_recv), "a tts leg started after cancel");
  engine.release(id);
}


void test_mixed_join_release_then_late_complete() {
  Harness h("mixedrelease");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  const std::string id = engine.submit(mixed_request(true, true));
  reach_output_barrier(h, engine, id, "answer");
  // Release while legs are still running, then let both complete late. The
  // orphan completions must be ignored without a crash and the engine stays
  // usable with in_flight at zero.
  check(engine.release(id), "release rejected the in-flight record");
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(4, 'q')));
  h.complete(id + ":tts", "tts", true,
             artifact_result("audio", "audio/wav", std::string(6, 'w')));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  check(engine.in_flight() == 0, "late completions resurrected a record");
  const std::string next = engine.submit(mixed_request(false, false));
  auto next_vlm = h.next_submit(h.vlm_recv);
  h.complete(next_vlm->request_id, "vlm", true, text_result("recovered"));
  check(engine.wait(next, 5.0), "the request after release did not settle");
  check(engine.in_flight() == 0, "in_flight nonzero after recovery");
  engine.release(next);
}


void test_mixed_artifact_limits_become_leg_errors() {
  Harness h("mixedlimits");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(mixed_request(true, false));
  reach_output_barrier(h, engine, id, "answer", false);
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png",
                             std::string(kMaxArtifactImageBytes + 1, '\x01')));
  check(engine.wait(id, 5.0), "oversized request did not settle");
  bool saw_limit_error = false;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind == UnifiedEvent::Kind::kLegError &&
        e.error.find("limit") != std::string::npos) {
      saw_limit_error = true;
    }
  }
  check(saw_limit_error, "an oversized artifact was not rejected");
  engine.release(id);
}


void test_mixed_chunk_seq_reservation() {
  Harness h("mixedchunks");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(mixed_request(true, false));
  reach_output_barrier(h, engine, id, "answer", false);
  // 5 MiB of fake bytes must split into three 2 MiB-target chunks.
  const std::string bytes(5u << 20, '\xab');
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", bytes));
  check(engine.wait(id, 5.0), "chunked request did not complete");
  std::vector<UnifiedEvent> chunks;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind == UnifiedEvent::Kind::kArtifact) chunks.push_back(e);
  }
  check(chunks.size() == 3, "5 MiB did not produce three artifact chunks");
  if (chunks.size() == 3) {
    check(chunks[0].seq + 1 == chunks[1].seq &&
              chunks[1].seq + 1 == chunks[2].seq,
          "artifact chunk seq values are not contiguous");
    size_t reassembled = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
      check(chunks[i].artifact.find("index")->as_int() ==
                    static_cast<int64_t>(i) &&
                chunks[i].artifact.find("total")->as_int() == 3,
            "artifact chunk index/total is wrong");
      reassembled += chunks[i].artifact_length;
    }
    check(reassembled == bytes.size(),
          "artifact chunks do not reassemble to the full byte count");
  }
  engine.release(id);
}


void test_mixed_previous_stream_tolerates_bin_chunk() {
  Harness h("mixedbin");
  std::promise<const StreamMessage*> forwarded;
  auto future = forwarded.get_future();
  // Attached before engine construction, exactly like the realtime listener:
  // the engine exchanges sinks and this probe becomes its previous_stream.
  h.coordinator.on_stream = [&](const StreamMessage& msg) {
    forwarded.set_value(&msg);
  };
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();

  const std::string id = engine.submit(mixed_request(true, false));
  reach_output_barrier(h, engine, id, "answer", false);
  h.stream(id + ":image", "image", Value::bin(std::string(12, '\x7f')));
  check(future.wait_for(std::chrono::seconds(2)) ==
            std::future_status::ready,
        "a Bin chunk did not pass through the previous_stream chain");
  h.complete(id + ":image", "image", true,
             artifact_result("image", "image/png", std::string(3, 'z')));
  check(engine.wait(id, 5.0), "bin-tolerance request did not complete");
  engine.release(id);
}


void test_public_http_mixed_artifact_stream() {
  Harness h("publicmixed");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "mixed HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  // 5 MiB image forces three chunks; the audio stays in one small chunk.
  const std::string image_bytes(5u << 20, '\x89');
  const std::string audio_bytes(4096, '\x52');
  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
      {"stream", true},
      {"modalities", nlohmann::json::array({"text", "image", "audio"})},
      {"image", {{"output_format", "png"}, {"size", "1024x1024"}}},
      {"audio", {{"voice", "Tina"}, {"format", "wav"},
                 {"sample_rate", 24000}}}};

  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "mixed HTTP request did not reach the VLM");
  h.complete(vlm->request_id, "vlm", true, text_result("the answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  if (image_submit) {
    StagePayload p = StagePayload::from_value(image_submit->data);
    check(p.request.inputs.find("prompt")->as_str() == "the answer",
          "HTTP image leg did not use the VLM answer as its prompt");
    h.complete(image_submit->request_id, "image", true,
               artifact_result("image", "image/png", image_bytes));
  }
  if (tts_submit) {
    StagePayload p = StagePayload::from_value(tts_submit->data);
    check(p.request.inputs.find("text")->as_str() == "the answer",
          "HTTP tts leg did not receive the aggregated VLM answer");
    Value::Map extra;
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    h.complete(tts_submit->request_id, "tts", true,
               artifact_result("audio", "audio/wav", audio_bytes,
                               std::move(extra)));
  }

  const auto response = response_future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200, "mixed SSE returned an HTTP error");
  check(response.body.rfind("data: [DONE]") != std::string::npos &&
            occurrences(response.body, "data: [DONE]") == 1,
        "mixed SSE does not end with exactly one [DONE]");

  std::map<std::string, std::string> reassembled;
  std::map<std::string, std::string> digests;
  std::map<std::string, int64_t> expected_bytes;
  int64_t last_seq = -1;
  size_t terminals = 0;
  size_t artifact_frames = 0;
  for (const std::string& payload : sse_data_payloads(response.body)) {
    const json frame = json::parse(payload);
    if (!frame.contains("unified")) continue;
    const json& unified = frame["unified"];
    const int64_t seq = unified["seq"].get<int64_t>();
    check(seq == last_seq + 1, "HTTP unified seq is not gap-free");
    last_seq = seq;
    const std::string kind = unified["kind"].get<std::string>();
    if (kind == "artifact") {
      ++artifact_frames;
      const json& a = unified["artifact"];
      const std::string id = a["artifact_id"].get<std::string>();
      const std::string data = a["data"].get<std::string>();
      check(data.size() % 4 == 0, "an artifact chunk is not aligned base64");
      reassembled[id] += util::base64_decode(
          data, kArtifactChunkTargetBytes + 16);
      if (a.contains("sha256")) {
        digests[id] = a["sha256"].get<std::string>();
        expected_bytes[id] = a["bytes"].get<int64_t>();
      }
    }
    if (kind == "complete" || kind == "error" || kind == "cancelled") {
      ++terminals;
      check(unified.contains("legs") &&
                unified["legs"].size() == 2,
            "the mixed terminal does not carry two legs");
    }
  }
  check(terminals == 1, "mixed SSE has not exactly one terminal");
  check(artifact_frames == 4, "expected 3 image chunks plus 1 audio chunk");
  check(reassembled.size() == 2, "expected two artifacts");
  for (auto& [id, bytes] : reassembled) {
    check(digests.count(id) == 1 &&
              digests[id] == util::sha256_hex(bytes),
          "an artifact sha256 does not match its reassembled bytes");
    check(expected_bytes[id] == static_cast<int64_t>(bytes.size()),
          "an artifact byte count does not match");
  }
  check(reassembled.begin()->second.size() == image_bytes.size() ||
            reassembled.rbegin()->second.size() == image_bytes.size(),
        "the 5 MiB image was not reassembled intact");
  wait_until([&] { return engine.in_flight() == 0; },
             "mixed HTTP request stayed in flight");
}


void test_public_http_mixed_partial_failure() {
  Harness h("publicmixedfail");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "partial-failure server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
      {"stream", true},
      {"modalities", nlohmann::json::array({"text", "image", "audio"})},
      {"image", nlohmann::json::object()},
      {"audio", {{"voice", "Tina"}, {"format", "wav"}}}};
  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  h.complete(vlm->request_id, "vlm", true, text_result("answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  if (image_submit) {
    h.complete(image_submit->request_id, "image", true,
               artifact_result("image", "image/png", std::string(40, '\x90')));
  }
  if (tts_submit) {
    h.complete(tts_submit->request_id, "tts", false, Value(),
               std::string("tts unavailable"));
  }

  const auto response = response_future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200, "partial-failure SSE returned an HTTP error");
  check(response.body.find("\"kind\":\"leg_error\"") != std::string::npos &&
            response.body.find("tts unavailable") != std::string::npos,
        "the tts leg_error did not reach the public SSE stream");
  check(response.body.find("\"kind\":\"artifact\"") != std::string::npos,
        "the successful image artifact was dropped on partial failure");
  check(occurrences(response.body, "\"kind\":\"complete\"") == 1 &&
            occurrences(response.body, "data: [DONE]") == 1,
        "partial failure did not end with one complete and one [DONE]");
  check(response.body.find("\"state\":\"failed\"") != std::string::npos &&
            response.body.find("\"state\":\"completed\"") != std::string::npos,
        "the terminal legs do not name both states");
  wait_until([&] { return engine.in_flight() == 0; },
             "partial-failure request stayed in flight");
}


void test_public_http_nonstream_mixed_all_modalities() {
  Harness h("nonstreammixed");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "non-streaming mixed server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  // 3 MiB forces two chunks for the image; audio and video stay single-chunk.
  const std::string image_bytes(3u << 20, '\x11');
  const std::string audio_bytes(1024, '\x22');
  const std::string video_bytes(2048, '\x33');
  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
      {"stream", false},
      {"session_id", "nonstream-sess"},
      {"modalities", nlohmann::json::array({"text", "image", "audio", "video"})},
      {"image", {{"output_format", "png"}, {"size", "1024x1024"}}},
      {"audio", {{"voice", "Tina"}, {"format", "wav"}, {"sample_rate", 24000}}},
      {"video", {{"size", "1280x720"}, {"seconds", 4}, {"fps", 24}}}};

  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "non-streaming mixed request did not reach the VLM");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("the answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  auto video_submit = h.next_submit(h.video_recv);
  check(image_submit.has_value() && tts_submit.has_value() &&
            video_submit.has_value(),
        "a non-streaming mixed leg did not start");
  if (image_submit) {
    h.complete(image_submit->request_id, "image", true,
               artifact_result("image", "image/png", image_bytes));
  }
  if (tts_submit) {
    Value::Map extra;
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    h.complete(tts_submit->request_id, "tts", true,
               artifact_result("audio", "audio/wav", audio_bytes,
                               std::move(extra)));
  }
  if (video_submit) {
    Value::Map extra;
    extra["format"] = Value("mp4");
    extra["size"] = Value("1280x720");
    h.complete(video_submit->request_id, "video", true,
               artifact_result("video", "video/mp4", video_bytes,
                               std::move(extra)));
  }

  const auto response = response_future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200,
        "non-streaming mixed request returned an HTTP error");
  check(response.body.find("data: ") == std::string::npos,
        "non-streaming mixed response is not a single JSON body");

  const json out = json::parse(response.body);
  check(out["object"] == "chat.completion" && out["id"].is_string() &&
            out["created"].is_number_integer() &&
            out["model"] == "qwen3-unified",
        "non-streaming mixed response lost a standard OpenAI field");
  check(out["session_id"] == "nonstream-sess",
        "non-streaming mixed response lost its session_id");
  check(out["choices"][0]["message"]["role"] == "assistant" &&
            out["choices"][0]["message"]["content"] == "the answer",
        "non-streaming mixed response lost the VLM text");

  const std::map<std::string, std::string> expected = {
      {"image", image_bytes}, {"audio", audio_bytes}, {"video", video_bytes}};
  std::map<std::string, std::string> decoded;
  check(out["artifacts"].is_array() && out["artifacts"].size() == 3,
        "expected one whole artifact per output modality");
  for (const json& artifact : out["artifacts"]) {
    const std::string media = artifact["media_type"].get<std::string>();
    check(artifact["encoding"] == "base64" &&
              !artifact.contains("index") && !artifact.contains("total"),
          "a whole artifact kept SSE chunk fields or lost its encoding");
    const std::string bytes =
        util::base64_decode(artifact["data"].get<std::string>(),
                            kArtifactChunkTargetBytes * 4);
    check(artifact["bytes"].get<int64_t>() ==
              static_cast<int64_t>(bytes.size()),
          "artifact byte count does not match its decoded data");
    check(artifact["sha256"] == util::sha256_hex(bytes),
          "artifact sha256 does not match its decoded data");
    check(expected.count(media) == 1 && expected.at(media) == bytes,
          "artifact bytes do not match the stage output");
    decoded[media] = bytes;
  }
  check(decoded.size() == 3, "an output modality produced no artifact");

  std::map<std::string, std::string> leg_states;
  check(out["legs"].is_array() && out["legs"].size() == 3,
        "expected one terminal leg per output modality");
  for (const json& leg : out["legs"]) {
    leg_states[leg["stage"].get<std::string>()] = leg["state"].get<std::string>();
  }
  check(leg_states["image"] == "completed" && leg_states["tts"] == "completed" &&
            leg_states["video"] == "completed",
        "a non-streaming mixed leg did not report completed");
  wait_until([&] { return engine.in_flight() == 0; },
             "non-streaming mixed request stayed in flight");
}


void test_public_http_nonstream_mixed_partial_failure() {
  Harness h("nonstreamfail");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "non-streaming partial-failure server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
      {"stream", false},
      {"modalities", nlohmann::json::array({"text", "image", "video"})},
      {"image", nlohmann::json::object()},
      {"video", nlohmann::json::object()}};
  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "partial-failure request did not reach the VLM");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto video_submit = h.next_submit(h.video_recv);
  if (image_submit) {
    h.complete(image_submit->request_id, "image", true,
               artifact_result("image", "image/png", std::string(40, '\x90')));
  }
  if (video_submit) {
    h.complete(video_submit->request_id, "video", false, Value(),
               std::string("video unavailable"));
  }

  const auto response = response_future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200,
        "a failed optional leg dropped the non-streaming HTTP 200");
  const json out = json::parse(response.body);
  check(out["choices"][0]["message"]["content"] == "answer",
        "partial failure dropped the VLM text");
  check(out["artifacts"].size() == 1 &&
            out["artifacts"][0]["media_type"] == "image",
        "partial failure dropped the succeeded artifact");
  std::map<std::string, std::string> leg_states;
  for (const json& leg : out["legs"]) {
    leg_states[leg["stage"].get<std::string>()] = leg["state"].get<std::string>();
    if (leg["stage"] == "video") {
      check(leg.contains("error") &&
                leg["error"].get<std::string>() == "video unavailable",
            "the failed leg did not report its error");
    }
  }
  check(leg_states["image"] == "completed" && leg_states["video"] == "failed",
        "the legs array does not name both final states");
  wait_until([&] { return engine.in_flight() == 0; },
             "partial-failure non-streaming request stayed in flight");
}


void test_public_http_nonstream_mixed_rejections() {
  Harness h("nonstreamreject");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "non-streaming rejection server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  auto post = [&](const nlohmann::json& payload) {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = payload.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{5000};
    try {
      test_http::perform(request);
    } catch (const client::Error& exc) {
      return std::string(exc.what());
    }
    return std::string();
  };
  auto base = [](nlohmann::json extra) {
    extra["model"] = "qwen3-unified";
    extra["stream"] = false;
    extra["messages"] = nlohmann::json::array(
        {nlohmann::json{{"role", "user"}, {"content", "hi"}}});
    return extra;
  };

  std::string error = post(base({{"modalities", nlohmann::json::array({"text", "audio"})},
                                 {"audio", {{"voice", "Tina"}, {"format", "wav"},
                                            {"stream", true}}}}));
  check(error.find("HTTP 400") != std::string::npos &&
            error.find("audio.stream=true requires stream=true") !=
                std::string::npos,
        "non-streaming audio.stream=true was not rejected with 400");

  api.stop();
  server_thread.join();

  // An engine with no optional output stage registered rejects the modality.
  Harness h2("nonstreamnostage");
  ApiConfig config2;
  config2.host = "127.0.0.1";
  config2.port = 0;
  config2.model = "qwen3-unified";
  config2.request_timeout_s = 5.0;
  OpenAIApi api2(h2.coordinator, config2);
  UnifiedEngine engine2(h2.coordinator, UnifiedConfig{});
  api2.set_unified_engine(engine2, "vlm");
  check(api2.bind(), "no-stage non-streaming server did not bind");
  h2.start_pump();
  std::thread server2([&] { api2.listen(); });

  auto post2 = [&](const nlohmann::json& payload) {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api2.bound_port()) +
                  "/v1/chat/completions";
    request.body = payload.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{5000};
    try {
      test_http::perform(request);
    } catch (const client::Error& exc) {
      return std::string(exc.what());
    }
    return std::string();
  };
  for (const auto& [key, value, message] :
       std::vector<std::tuple<std::string, nlohmann::json, std::string>>{
           {"image", nlohmann::json::object(), "image output is not enabled on this server"},
           {"audio", nlohmann::json{{"voice", "Tina"}, {"format", "wav"}}, "audio output is not enabled on this server"},
           {"video", nlohmann::json::object(), "video output is not enabled on this server"}}) {
    std::string rejected =
        post2(base({{"modalities", nlohmann::json::array({"text", key})},
                    {key, value}}));
    const std::string detail =
        "an unregistered " + key + " stage was not rejected with 400";
    check(rejected.find("HTTP 400") != std::string::npos &&
              rejected.find(message) != std::string::npos,
          detail.c_str());
  }
  api2.stop();
  server2.join();
}


void test_public_http_nonstream_text_only_compatible() {
  Harness h("nonstreamtext");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "text-only non-streaming server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  auto response_future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = nlohmann::json{
                       {"model", "qwen3-unified"},
                       {"messages", nlohmann::json::array(
                                        {nlohmann::json{{"role", "user"},
                                                        {"content", "hi"}}})},
                       {"stream", false}}
                       .dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    return test_http::perform(request);
  });
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "text-only non-streaming request did not reach the VLM");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("plain answer"));
  const auto response = response_future.get();
  api.stop();
  server_thread.join();

  check(response.status == 200, "text-only non-streaming request failed");
  const json out = json::parse(response.body);
  check(out["choices"][0]["message"]["content"] == "plain answer",
        "text-only non-streaming text changed");
  check(!out.contains("artifacts") && !out.contains("legs") &&
            !out.contains("session_id"),
        "the text-only non-streaming response gained a mixed-output field");
  wait_until([&] { return engine.in_flight() == 0; },
             "text-only non-streaming request stayed in flight");
}


void test_public_http_top_p_seed_passthrough() {
  Harness h("toppseed");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "top_p/seed server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url =
      "http://127.0.0.1:" + std::to_string(api.bound_port()) +
      "/v1/chat/completions";

  auto make_request = [&](const nlohmann::json& body) {
    test_http::HttpRequest request;
    request.url = url;
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{5000};
    return request;
  };
  auto text_body = [](bool stream) {
    return nlohmann::json{
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"},
                                         {"content", "hello"}}})},
        {"stream", stream}};
  };
  auto has_param = [](const StagePayload& payload, const char* key) {
    return payload.request.params.find(key) != payload.request.params.end();
  };

  // Streaming: top_p 0.9 and seed 42 reach the VLM leg.
  {
    nlohmann::json body = text_body(true);
    body["top_p"] = 0.9;
    body["seed"] = 42;
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "streaming top_p/seed request did not reach the VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(has_param(payload, "top_p") &&
                payload.request.params.at("top_p").is_float() &&
                payload.request.params.at("top_p").as_double() == 0.9 &&
                has_param(payload, "seed") &&
                payload.request.params.at("seed").is_int() &&
                payload.request.params.at("seed").as_int() == 42,
            "streaming top_p/seed did not reach the VLM params");
      h.stream(vlm->request_id, "vlm", text_chunk("hi", false));
      auto result = text_result("hi");
      result["finish_reason"] = Value("stop");
      h.complete(vlm->request_id, "vlm", true, Value(std::move(result)));
    }
    const auto response = future.get();
    check(response.status == 200,
          "streaming top_p/seed request returned an HTTP error");
  }

  // Non-streaming: top_p 1.0 and seed 0 reach the VLM leg.
  {
    nlohmann::json body = text_body(false);
    body["top_p"] = 1.0;
    body["seed"] = 0;
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(),
          "non-streaming top_p/seed request did not reach the VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(has_param(payload, "top_p") &&
                payload.request.params.at("top_p").as_double() == 1.0 &&
                has_param(payload, "seed") &&
                payload.request.params.at("seed").as_int() == 0,
            "non-streaming top_p/seed did not reach the VLM params");
      h.complete(vlm->request_id, "vlm", true, text_result("plain answer"));
    }
    const auto response = future.get();
    check(response.status == 200 &&
              response.body.find("plain answer") != std::string::npos,
          "non-streaming top_p/seed request returned the wrong response");
  }

  // A negative seed is a valid signed int64 and reaches the VLM leg.
  {
    nlohmann::json body = text_body(false);
    body["seed"] = -7;
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "negative seed request did not reach the VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(has_param(payload, "seed") &&
                payload.request.params.at("seed").as_int() == -7,
            "a negative seed was not forwarded");
      h.complete(vlm->request_id, "vlm", true, text_result("neg"));
    }
    const auto response = future.get();
    check(response.status == 200, "a negative seed request was rejected");
  }

  // Omitted and null knobs stay absent from the VLM params.
  for (bool null_knobs : {false, true}) {
    nlohmann::json body = text_body(false);
    if (null_knobs) {
      body["top_p"] = nullptr;
      body["seed"] = nullptr;
    }
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "absent-knob request did not reach the VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(!has_param(payload, "top_p") && !has_param(payload, "seed"),
            "an omitted or null knob was added to the VLM params");
      h.complete(vlm->request_id, "vlm", true, text_result("compat"));
    }
    const auto response = future.get();
    check(response.status == 200,
          "an omitted or null knob request was rejected");
  }

  // Audio: the ASR leg is pinned and never sees top_p/seed; the VLM leg does.
  {
    nlohmann::json body = public_audio_body();
    body["top_p"] = 0.5;
    body["seed"] = 7;
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto asr = h.next_submit(h.asr_recv);
    check(asr.has_value(), "audio top_p/seed request did not reach the ASR leg");
    if (asr) {
      StagePayload payload = StagePayload::from_value(asr->data);
      check(payload.request.params.at("temperature").as_double() == 0.0 &&
                !has_param(payload, "top_p") && !has_param(payload, "seed"),
            "the ASR leg received VLM sampling knobs");
      h.complete(asr->request_id, "asr", true, text_result("spoken"));
    }
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "audio top_p/seed request did not reach the VLM leg");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(has_param(payload, "top_p") &&
                payload.request.params.at("top_p").as_double() == 0.5 &&
                has_param(payload, "seed") &&
                payload.request.params.at("seed").as_int() == 7,
            "the VLM leg lost top_p/seed on the audio path");
      auto result = text_result("answer");
      result["finish_reason"] = Value("stop");
      h.complete(vlm->request_id, "vlm", true, Value(std::move(result)));
    }
    const auto response = future.get();
    check(response.status == 200,
          "audio top_p/seed request returned an HTTP error");
  }

  // Invalid knobs are rejected at the HTTP boundary before any stage submits.
  auto rejected_with_400 = [&](nlohmann::json body) {
    try {
      test_http::perform(make_request(body));
    } catch (const client::Error& exc) {
      return std::string(exc.what()).find("HTTP 400") != std::string::npos;
    }
    return false;
  };
  const std::vector<std::pair<const char*, nlohmann::json>> bad_top_p = {
      {"top_p", 0},   {"top_p", -0.1}, {"top_p", 1.01},
      {"top_p", "0.9"}, {"top_p", true}};
  for (const auto& [key, value] : bad_top_p) {
    nlohmann::json body = text_body(false);
    body[key] = value;
    check(rejected_with_400(body), "an invalid top_p was accepted");
    check(h.no_submit(h.vlm_recv), "an invalid top_p reached the VLM stage");
  }
  const std::vector<std::pair<const char*, nlohmann::json>> bad_seed = {
      {"seed", "42"},
      {"seed", 1.5},
      {"seed", true},
      {"seed", nlohmann::json::parse("99999999999999999999")},
      {"seed", std::numeric_limits<uint64_t>::max()}};
  for (const auto& [key, value] : bad_seed) {
    nlohmann::json body = text_body(false);
    body[key] = value;
    check(rejected_with_400(body), "an invalid seed was accepted");
    check(h.no_submit(h.vlm_recv), "an invalid seed reached the VLM stage");
  }

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "top_p/seed requests stayed in flight");
}


void test_public_http_nonunified_top_p_seed_passthrough() {
  Harness h("nonuniftopp");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "legacy-chat";
  config.entry_stage = "vlm";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  check(api.bind(), "non-unified top_p/seed server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url =
      "http://127.0.0.1:" + std::to_string(api.bound_port()) +
      "/v1/chat/completions";

  auto make_request = [&](const nlohmann::json& body) {
    test_http::HttpRequest request;
    request.url = url;
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{5000};
    return request;
  };
  auto text_body = [](bool stream) {
    return nlohmann::json{
        {"model", "legacy-chat"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"},
                                         {"content", "hello"}}})},
        {"stream", stream}};
  };

  for (bool stream : {false, true}) {
    nlohmann::json body = text_body(stream);
    body["top_p"] = 0.9;
    body["seed"] = 42;
    auto future = std::async(std::launch::async,
                             [&] { return test_http::perform(make_request(body)); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(),
          "non-unified top_p/seed request did not reach the entry stage");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      const Value::Map& params = payload.request.params;
      check(params.find("top_p") != params.end() &&
                params.at("top_p").as_double() == 0.9 &&
                params.find("seed") != params.end() &&
                params.at("seed").as_int() == 42,
            "non-unified mode did not forward top_p/seed");
      auto result = text_result("entry answer");
      result["finish_reason"] = Value("stop");
      if (stream) h.stream(vlm->request_id, "vlm", text_chunk("entry", false));
      h.complete(vlm->request_id, "vlm", true, Value(std::move(result)));
    }
    const auto response = future.get();
    check(response.status == 200,
          "non-unified top_p/seed request returned an HTTP error");
  }

  for (const auto& [key, value] :
       std::vector<std::pair<const char*, nlohmann::json>>{
           {"top_p", 0}, {"top_p", 1.5}, {"seed", 1.5}, {"seed", "42"}}) {
    nlohmann::json body = text_body(false);
    body[key] = value;
    bool rejected = false;
    try {
      test_http::perform(make_request(body));
    } catch (const client::Error& exc) {
      rejected = std::string(exc.what()).find("HTTP 400") != std::string::npos;
    }
    check(rejected, "an invalid knob was accepted in non-unified mode");
    check(h.no_submit(h.vlm_recv),
          "an invalid non-unified request reached the entry stage");
  }

  api.stop();
  server_thread.join();
}


void test_openai_client_nonstream_mixed_roundtrip() {
  Harness h("clientnonstream");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "client non-streaming mixed server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  client::OpenAIConfig cfg;
  cfg.base_url = "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/v1";
  cfg.model = "qwen3-unified";
  cfg.max_attempts = 1;
  client::OpenAIClient client(cfg);

  const std::string image_bytes(256 * 1024, '\x41');
  const std::string audio_bytes(4096, '\x42');
  client::ChatRequest req;
  req.messages = {client::Message{"user", "draw and speak", {}}};
  req.modalities = {"text", "image", "audio"};
  req.stream = false;
  req.image = client::ImageOutput{};
  client::AudioOutput voice;
  voice.voice = "Tina";
  req.audio = voice;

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
  check(vlm.has_value(), "client non-streaming request did not reach the VLM");
  if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("mixed answer"));
  auto image_submit = h.next_submit(h.image_recv);
  auto tts_submit = h.next_submit(h.tts_recv);
  check(image_submit.has_value() && tts_submit.has_value(),
        "a client non-streaming leg did not start");
  if (image_submit) {
    h.complete(image_submit->request_id, "image", true,
               artifact_result("image", "image/png", image_bytes));
  }
  if (tts_submit) {
    h.complete(tts_submit->request_id, "tts", true,
               artifact_result("audio", "audio/wav", audio_bytes));
  }

  auto [response, error] = resp_future.get();
  api.stop();
  server_thread.join();
  const std::string failure = "OpenAIClient rejected a non-streaming mixed response: " + error;
  check(error.empty() && response.has_value(), failure.c_str());
  if (response) {
    check(response->text == "mixed answer",
          "OpenAIClient lost the non-streaming mixed text");
    std::map<std::string, std::string> decoded;
    for (const client::Artifact& artifact : response->artifacts) {
      decoded[artifact.media_type] = artifact.data;
      check(artifact.sha256 == util::sha256_hex(artifact.data),
            "OpenAIClient kept an unverified artifact digest");
    }
    check(decoded.size() == 2 && decoded["image"] == image_bytes &&
              decoded["audio"] == audio_bytes,
          "OpenAIClient did not decode the non-streaming artifacts");
    std::map<std::string, std::string> leg_states;
    for (const json& leg : response->legs) {
      leg_states[leg["stage"].get<std::string>()] =
          leg["state"].get<std::string>();
    }
    check(leg_states["image"] == "completed" && leg_states["tts"] == "completed",
          "OpenAIClient lost the non-streaming legs array");
  }
  wait_until([&] { return engine.in_flight() == 0; },
             "client non-streaming mixed request stayed in flight");
}


}  // namespace uctest
}  // namespace umminfer
