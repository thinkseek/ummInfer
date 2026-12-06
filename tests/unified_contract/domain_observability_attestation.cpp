// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

size_t metric_value(const std::string& text, const std::string& prefix) {
  const size_t at = text.find(prefix);
  if (at == std::string::npos) return 0;
  return static_cast<size_t>(
      std::strtoull(text.c_str() + at + prefix.size(), nullptr, 10));
}


void test_unified_metrics_cancel_race_and_release_gauge() {
  const std::string leg_prefix =
      "umm_leg_requests_total{leg=\"vlm\",request_type=\"chat\",status=\"aborted\"} ";
  const std::string gauge_prefix =
      "umm_queue_depth{queue=\"unified_admission\"} ";
  const size_t aborted_before =
      metric_value(obs::Metrics::instance().render(), leg_prefix);

  Harness h("metrics");
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  h.start_pump();
  EventLog log;
  engine.on_terminal = [&](const UnifiedEvent& event) { log.finish(event); };

  const std::string id = engine.submit(image_part_request());
  check(h.next_submit(h.vlm_recv).has_value(),
        "the metrics request never reached the VLM stage");
  check(metric_value(obs::Metrics::instance().render(), gauge_prefix) == 1,
        "admission was not published at submit");

  check(engine.cancel(id), "cancel rejected the active request");
  // The stage completes after the cancel: the terminal is still kCancelled and
  // the primary leg must be recorded as aborted.
  h.complete(id, "vlm", true, text_result("late answer"));
  wait_until([&] { return log.has_terminal(id); },
             "the cancel-race completion produced no terminal");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled,
        "a completion that raced a cancel was not aborted");

  engine.release(id);
  wait_until([&] { return engine.in_flight() == 0; },
             "the released request kept its admission slot");
  check(metric_value(obs::Metrics::instance().render(), gauge_prefix) == 0,
        "release did not refresh the admission gauge");
  const size_t aborted_after =
      metric_value(obs::Metrics::instance().render(), leg_prefix);
  check(aborted_after == aborted_before + 1,
        "the cancel-race completion did not record the primary leg as aborted");
}


Value native_stage_telemetry(const std::string& request_id,
                             const std::string& lifecycle = "completed") {
  Value::Map out;
  out["schema_version"] = Value(int64_t{1});
  out["coverage"] = Value("COVERED");
  out["scope"] = Value("request-native-cuda-runtime");
  out["request_id"] = Value(request_id);
  out["stage"] = Value("vlm-native");
  out["backend"] = Value("qwen38");
  out["device_index"] = Value(int64_t{0});
  out["lifecycle_status"] = Value(lifecycle);
  out["execution"] = Value(Value::Map{{"mode", Value("serial")},
                                      {"batch_capacity", Value(int64_t{1})}});
  out["epoch"] = Value(Value::Map{
      {"id", Value(int64_t{7})}, {"reset", Value(true)},
      {"semantics", Value("new_allocation_ownership_epoch")}});
  out["allocated_bytes_peak"] = Value(int64_t{8192});
  out["reserved_bytes_peak"] = Value(int64_t{8192});
  out["allocated_bytes_final"] = Value(int64_t{4096});
  out["reserved_bytes_final"] = Value(int64_t{4096});
  out["sample_coverage"] = Value(Value::Map{
      {"allocation_events", Value(int64_t{2})},
      {"free_events", Value(int64_t{1})},
      {"terminal_snapshots", Value(int64_t{1})}});
  out["attribution"] = Value("native fixture");
  return Value(std::move(out));
}


Value asr_native_stage_telemetry(const std::string& request_id,
                                 const std::string& lifecycle = "completed",
                                 int64_t epoch = 7) {
  Value raw = native_stage_telemetry(request_id, lifecycle);
  raw["stage"] = Value("asr");
  raw["backend"] = Value("asr");
  raw["epoch"]["id"] = Value(epoch);
  for (const char* key : {"allocated_bytes_peak", "reserved_bytes_peak",
                          "allocated_bytes_final", "reserved_bytes_final"}) {
    raw[key] = Value(int64_t{0});
  }
  raw["sample_coverage"] = Value(Value::Map{
      {"allocation_events", Value(int64_t{0})},
      {"free_events", Value(int64_t{0})},
      {"terminal_snapshots", Value(int64_t{1})}});
  return raw;
}


void test_public_http_request_native_allocator_telemetry() {
  Harness h("requesttelemetryhttp");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "request telemetry HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url = "http://127.0.0.1:" +
                          std::to_string(api.bound_port()) +
                          "/v1/chat/completions";
  auto post = [&](json body) {
    return std::async(std::launch::async, [url, body = std::move(body)] {
      test_http::HttpRequest request;
      request.url = url;
      request.body = body.dump();
      request.headers.emplace("Content-Type", "application/json");
      request.timeout = client::Milliseconds{15000};
      return test_http::perform(request);
    });
  };
  const json messages = json::array(
      {json{{"role", "user"}, {"content", "telemetry please"}}});

  // Invalid opt-ins fail before a stage request is created.
  httplib::Client raw_client("127.0.0.1", api.bound_port());
  for (const json& telemetry : {json{{"native_allocator", "yes"}},
                                json{{"unknown", true}}, json::array()}) {
    json bad = {{"model", "qwen3-unified"}, {"messages", messages},
                {"stream", false}, {"telemetry", telemetry}};
    auto response = raw_client.Post("/v1/chat/completions", bad.dump(),
                                    "application/json");
    check(response && response->status == 400,
          "malformed telemetry opt-in was not rejected");
  }

  json stream_body = {{"model", "qwen3-unified"}, {"messages", messages},
                      {"stream", true},
                      {"telemetry", {{"native_allocator", true}}}};
  auto stream_future = post(stream_body);
  auto stream_submit = h.next_submit(h.vlm_recv);
  check(stream_submit.has_value(), "telemetry SSE request did not reach VLM");
  StagePayload stream_payload;
  if (stream_submit) {
    stream_payload = StagePayload::from_value(stream_submit->data);
    check(obs::native_allocator_telemetry_requested(stream_payload.request.params),
          "HTTP telemetry opt-in did not reach native stage params");
    Value result = Value(text_result("covered answer"));
    result[obs::kRequestTelemetryResultKey] =
        native_stage_telemetry(stream_submit->request_id);
    h.complete(stream_submit->request_id, "vlm", true, std::move(result));
  }
  const auto stream_response = stream_future.get();
  check(stream_response.status == 200, "telemetry SSE request failed");
  check(stream_response.body.find("\"telemetry\"") != std::string::npos &&
            stream_response.body.find("\"coverage\":\"COVERED\"") !=
                std::string::npos &&
            stream_response.body.find("\"allocated_bytes_peak\":8192") !=
                std::string::npos &&
            stream_response.body.find("\"native_stage\":\"vlm-native\"") !=
                std::string::npos,
        "covered native allocator envelope missing from terminal SSE");
  check(stream_response.body.find("umm_gpu_memory") == std::string::npos,
        "whole-device NVML samples leaked into request allocator telemetry");

  json missing_body = {{"model", "qwen3-unified"}, {"messages", messages},
                       {"stream", false},
                       {"telemetry", {{"native_allocator", true}}}};
  auto missing_future = post(missing_body);
  auto missing_submit = h.next_submit(h.vlm_recv);
  check(missing_submit.has_value(), "missing telemetry request did not reach VLM");
  if (missing_submit) {
    h.complete(missing_submit->request_id, "vlm", true,
               Value(text_result("unsupported answer")));
  }
  const auto missing_response = missing_future.get();
  const json missing = json::parse(missing_response.body);
  check(missing["choices"][0]["message"]["content"] == "unsupported answer" &&
            missing["telemetry"]["coverage"] == "NOT_COVERED" &&
            missing["telemetry"]["stages"][0]["reason"] ==
                "stage_terminal_snapshot_missing" &&
            missing["telemetry"]["stages"][0]["allocated_bytes_peak"].is_null(),
        "unsupported stage did not produce explicit null-byte NOT_COVERED");

  json malformed_body = missing_body;
  auto malformed_future = post(malformed_body);
  auto malformed_submit = h.next_submit(h.vlm_recv);
  check(malformed_submit.has_value(), "malformed telemetry request did not reach VLM");
  if (malformed_submit) {
    Value raw = native_stage_telemetry(malformed_submit->request_id);
    raw["allocated_bytes_peak"] = Value(int64_t{-1});
    raw["model_path"] = Value("/secret/internal/model");
    Value result = Value(text_result("malformed answer"));
    result[obs::kRequestTelemetryResultKey] = std::move(raw);
    h.complete(malformed_submit->request_id, "vlm", true, std::move(result));
  }
  const auto malformed_response = malformed_future.get();
  const json malformed = json::parse(malformed_response.body);
  check(malformed["telemetry"]["coverage"] == "NOT_COVERED" &&
            malformed["telemetry"]["stages"][0]["reason"] ==
                "malformed_native_telemetry" &&
            malformed_response.body.find("/secret/internal/model") ==
                std::string::npos,
        "malformed metrics were not redacted and converted to NOT_COVERED");

  auto failed_future = std::async(std::launch::async, [&] {
    json body = missing_body;
    httplib::Client client("127.0.0.1", api.bound_port());
    return client.Post("/v1/chat/completions", body.dump(), "application/json");
  });
  auto failed_submit = h.next_submit(h.vlm_recv);
  check(failed_submit.has_value(), "failed telemetry request did not reach VLM");
  if (failed_submit) {
    Value result = Value(text_result("unused failed answer"));
    result[obs::kRequestTelemetryResultKey] =
        native_stage_telemetry(failed_submit->request_id, "failed");
    h.complete(failed_submit->request_id, "vlm", false, std::move(result),
               std::string("injected native failure"));
  }
  auto failed_response = failed_future.get();
  check(failed_response && failed_response->status == 500,
        "failed native request did not retain HTTP failure");
  if (failed_response) {
    const json failed = json::parse(failed_response->body);
    check(failed["telemetry"]["coverage"] == "COVERED" &&
              failed["telemetry"]["lifecycle_status"] == "failed" &&
              failed["telemetry"]["stages"][0]["lifecycle_status"] == "failed" &&
              failed["telemetry"]["stages"][0]["allocated_bytes_peak"] == 8192,
          "failed native request lost its covered terminal peak");
  }

  auto cancel_future = post(stream_body);
  auto cancel_submit = h.next_submit(h.vlm_recv);
  check(cancel_submit.has_value(), "cancel telemetry request did not reach VLM");
  if (cancel_submit) {
    check(engine.cancel(cancel_submit->request_id),
          "telemetry cancellation was not accepted");
  }
  const auto cancel_response = cancel_future.get();
  check(cancel_response.body.find("\"kind\":\"cancelled\"") != std::string::npos &&
            cancel_response.body.find("\"lifecycle_status\":\"cancelled\"") !=
                std::string::npos &&
            cancel_response.body.find("stage_terminal_snapshot_missing") !=
                std::string::npos,
        "immediate public cancellation did not retain truthful status/coverage");

  json default_body = {{"model", "qwen3-unified"}, {"messages", messages},
                       {"stream", false}};
  auto default_future = post(default_body);
  auto default_submit = h.next_submit(h.vlm_recv);
  check(default_submit.has_value(), "default telemetry regression request missing");
  if (default_submit) {
    StagePayload payload = StagePayload::from_value(default_submit->data);
    check(!obs::native_allocator_telemetry_requested(payload.request.params),
          "default request unexpectedly enabled native telemetry");
    h.complete(default_submit->request_id, "vlm", true,
               Value(text_result("legacy answer")));
  }
  const auto default_response = default_future.get();
  const json legacy = json::parse(default_response.body);
  check(!legacy.contains("telemetry") &&
            legacy["choices"][0]["message"]["content"] == "legacy answer",
        "default public JSON gained telemetry or changed its content");

  json mixed_body = missing_body;
  mixed_body["modalities"] = json::array({"text", "image"});
  mixed_body["image"] = {{"output_format", "png"}, {"size", "256x256"}};
  auto mixed_future = post(mixed_body);
  auto mixed_vlm = h.next_submit(h.vlm_recv);
  check(mixed_vlm.has_value(), "mixed telemetry request did not reach VLM");
  if (mixed_vlm) {
    Value result = Value(text_result("mixed answer"));
    result[obs::kRequestTelemetryResultKey] =
        native_stage_telemetry(mixed_vlm->request_id);
    h.complete(mixed_vlm->request_id, "vlm", true, std::move(result));
  }
  auto mixed_image = h.next_submit(h.image_recv);
  check(mixed_image.has_value(), "mixed telemetry request did not reach image");
  if (mixed_image) {
    Value result = artifact_result("image", "image/png", "PNG");
    Value raw = native_stage_telemetry(mixed_image->request_id);
    raw["stage"] = Value("image");
    raw["native_stage"] = Value("image");
    raw["backend"] = Value("image2");
    result[obs::kRequestTelemetryResultKey] = std::move(raw);
    h.complete(mixed_image->request_id, "image", true, std::move(result));
  }
  const auto mixed_response = mixed_future.get();
  const json mixed = json::parse(mixed_response.body);
  check(mixed_response.status == 200 && mixed.contains("telemetry") &&
            mixed["artifacts"].size() == 1 &&
            !mixed["artifacts"][0].contains(obs::kRequestTelemetryResultKey) &&
            mixed_response.body.find(obs::kRequestTelemetryResultKey) ==
                std::string::npos,
        "internal stage telemetry leaked through a nonstream artifact");

  // TTS off/on requests preserve the complete public JSON/SSE shape and exact
  // audio bytes. The fake native terminal intentionally models a warm TTS
  // request: no new direct allocations, covered zero bytes, and zero events.
  struct AudioTelemetryRun {
    test_http::HttpResponse response;
    std::string media_bytes;
    json normalized;
  };
  std::string pcm_bytes(4096, '\0');
  for (size_t i = 0; i < pcm_bytes.size(); ++i) {
    pcm_bytes[i] = static_cast<char>((i * 37 + 11) & 0xff);
  }
  const std::string wav_bytes = audio::wav_from_pcm16(pcm_bytes, 24000);
  auto run_tts_audio = [&](bool enabled, bool streamed) {
    json body = {
        {"model", "qwen3-unified"}, {"messages", messages},
        {"stream", streamed},
        {"modalities", json::array({"text", "audio"})},
        {"audio", {{"voice", "vivian"}, {"format", "wav"},
                   {"stream", streamed}}}};
    if (enabled) body["telemetry"] = {{"native_allocator", true}};
    auto future = post(body);
    auto vlm_submit = h.next_submit(h.vlm_recv);
    check(vlm_submit.has_value(), "TTS telemetry request did not reach VLM");
    StagePayload vlm_payload = StagePayload::from_value(vlm_submit->data);
    check(obs::native_allocator_telemetry_requested(vlm_payload.request.params) ==
              enabled,
          "TTS request changed the VLM telemetry opt-in");
    Value vlm_result = text_result("PCM parity.");
    if (enabled) {
      vlm_result[obs::kRequestTelemetryResultKey] =
          native_stage_telemetry(vlm_submit->request_id);
    }
    h.complete(vlm_submit->request_id, "vlm", true, std::move(vlm_result));

    auto tts_submit = h.next_submit(h.tts_recv);
    check(tts_submit.has_value(), "TTS telemetry request did not reach TTS");
    StagePayload tts_payload = StagePayload::from_value(tts_submit->data);
    check(obs::native_allocator_telemetry_requested(tts_payload.request.params) ==
              enabled,
          "TTS output leg did not preserve its telemetry opt-in");
    if (streamed) {
      Value::Map chunk;
      chunk["audio"] = Value::bin(pcm_bytes);
      chunk["index"] = Value(int64_t{0});
      chunk["first_frame"] = Value(int64_t{0});
      chunk["frames"] = Value(int64_t{1});
      chunk["sample_rate"] = Value(int64_t{24000});
      chunk["channels"] = Value(int64_t{1});
      chunk["format"] = Value("pcm16");
      h.stream(tts_submit->request_id, "tts", Value(std::move(chunk)));
    }
    Value::Map extra;
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    extra["streamed"] = Value(streamed);
    Value tts_result = artifact_result("audio", "audio/wav", wav_bytes,
                                       std::move(extra));
    if (enabled) {
      Value raw = native_stage_telemetry(tts_submit->request_id);
      raw["stage"] = Value("tts");
      raw["backend"] = Value("tts");
      for (const char* key : {"allocated_bytes_peak", "reserved_bytes_peak",
                              "allocated_bytes_final", "reserved_bytes_final"}) {
        raw[key] = Value(int64_t{0});
      }
      raw["sample_coverage"] = Value(Value::Map{
          {"allocation_events", Value(int64_t{0})},
          {"free_events", Value(int64_t{0})},
          {"terminal_snapshots", Value(int64_t{1})}});
      tts_result[obs::kRequestTelemetryResultKey] = std::move(raw);
    }
    h.complete(tts_submit->request_id, "tts", true, std::move(tts_result));
    const auto response = future.get();
    check(response.status == 200, "TTS off/on public request failed");

    AudioTelemetryRun out{response, {}, {}};
    json public_body;
    std::string public_id;
    if (streamed) {
      public_body = json::array();
      for (const std::string& payload : sse_data_payloads(response.body)) {
        if (payload == "[DONE]") continue;
        json frame = json::parse(payload);
        if (public_id.empty() && frame.contains("id")) {
          public_id = frame["id"].get<std::string>();
        }
        if (frame.contains("unified") &&
            frame["unified"].value("kind", "") == "artifact") {
          const json& artifact = frame["unified"]["artifact"];
          if (artifact.value("mime_type", "") == "audio/pcm") {
            out.media_bytes += util::base64_decode(
                artifact["data"].get<std::string>(), pcm_bytes.size() + 16);
          }
        }
        public_body.push_back(std::move(frame));
      }
      check(out.media_bytes == pcm_bytes,
            "streamed public PCM changed under telemetry");
    } else {
      public_body = json::parse(response.body);
      public_id = public_body["id"].get<std::string>();
      check(public_body["artifacts"].size() == 1 &&
                !public_body["artifacts"][0].contains(
                    obs::kRequestTelemetryResultKey),
            "nonstream TTS telemetry leaked into its artifact");
      out.media_bytes = util::base64_decode(
          public_body["artifacts"][0]["data"].get<std::string>(),
          wav_bytes.size() + 16);
      check(out.media_bytes == wav_bytes, "nonstream TTS WAV changed");
    }
    check((response.body.find("\"telemetry\"") != std::string::npos) == enabled,
          "TTS telemetry field presence differs from its opt-in");
    if (enabled) {
      check(response.body.find("\"native_stage\":\"tts\"") != std::string::npos &&
                response.body.find("\"allocated_bytes_peak\":0") !=
                    std::string::npos,
            "covered warm TTS terminal telemetry is missing");
    }

    std::function<json(const json&)> normalize = [&](const json& value) -> json {
      if (value.is_object()) {
        json object = json::object();
        for (auto it = value.begin(); it != value.end(); ++it) {
          if (it.key() == "created" || it.key() == "session_id" ||
              it.key() == "telemetry") {
            continue;
          }
          object[it.key()] = normalize(it.value());
        }
        return object;
      }
      if (value.is_array()) {
        json array = json::array();
        for (const json& item : value) array.push_back(normalize(item));
        return array;
      }
      if (value.is_string()) {
        std::string text = value.get<std::string>();
        for (const std::string& id : {public_id, vlm_submit->request_id}) {
          if (id.empty()) continue;
          size_t at = 0;
          while ((at = text.find(id, at)) != std::string::npos) {
            text.replace(at, id.size(), "<request>");
            at += 9;
          }
        }
        return text;
      }
      return value;
    };
    out.normalized = normalize(public_body);
    return out;
  };

  const auto audio_off = run_tts_audio(false, false);
  const auto audio_on = run_tts_audio(true, false);
  const auto audio_warm = run_tts_audio(true, false);
  check(audio_off.normalized == audio_on.normalized &&
            audio_on.normalized == audio_warm.normalized &&
            audio_off.media_bytes == audio_on.media_bytes &&
            audio_on.media_bytes == audio_warm.media_bytes,
        "TTS JSON/repeated-warm protocol or audio parity failed");
  const auto pcm_off = run_tts_audio(false, true);
  const auto pcm_on = run_tts_audio(true, true);
  check(pcm_off.normalized == pcm_on.normalized &&
            pcm_off.media_bytes == pcm_on.media_bytes &&
            util::sha256_hex(pcm_off.media_bytes) ==
                util::sha256_hex(pcm_on.media_bytes),
        "TTS SSE/PCM off-on protocol parity failed");

  api.stop();
  server_thread.join();
}


void test_public_http_asr_request_native_allocator_telemetry() {
  Harness h("asrrequesttelemetryhttp");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "ASR request telemetry HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url = "http://127.0.0.1:" +
                          std::to_string(api.bound_port()) +
                          "/v1/chat/completions";
  auto post = [&](json body) {
    return std::async(std::launch::async, [url, body = std::move(body)] {
      test_http::HttpRequest request;
      request.url = url;
      request.body = body.dump();
      request.headers.emplace("Content-Type", "application/json");
      request.timeout = client::Milliseconds{15000};
      return test_http::perform(request);
    });
  };

  std::string pcm(3200, '\0');
  for (size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = static_cast<char>((i * 29 + 7) & 0xff);
  }
  const std::string wav = audio::wav_from_pcm16(pcm, 16000);
  const json audio_part = {
      {"type", "input_audio"},
      {"input_audio", {{"data", util::base64_encode(wav)}, {"format", "wav"}}}};
  const json messages = json::array(
      {json{{"role", "user"}, {"content", json::array({audio_part})}}});
  auto body_for = [&](bool enabled, bool streamed) {
    json body = {{"model", "qwen3-unified"}, {"messages", messages},
                 {"stream", streamed}, {"max_tokens", 16}, {"temperature", 0}};
    if (enabled) body["telemetry"] = {{"native_allocator", true}};
    return body;
  };

  struct AsrTelemetryRun {
    test_http::HttpResponse response;
    json normalized;
    std::string transcript;
    std::string answer;
  };
  int64_t next_epoch = 20;
  auto run_asr = [&](bool enabled, bool streamed) {
    auto future = post(body_for(enabled, streamed));
    auto asr_submit = h.next_submit(h.asr_recv);
    check(asr_submit.has_value(), "ASR telemetry request did not reach ASR");
    StagePayload asr_payload = StagePayload::from_value(asr_submit->data);
    check(asr_payload.request.inputs.find("audio")->as_bin() == pcm &&
              obs::native_allocator_telemetry_requested(asr_payload.request.params) ==
                  enabled,
          "ASR telemetry changed PCM or its stage opt-in");
    Value asr_result = text_result("allocator transcript");
    if (enabled) {
      asr_result[obs::kRequestTelemetryResultKey] = asr_native_stage_telemetry(
          asr_submit->request_id, "completed", next_epoch++);
    }
    h.complete(asr_submit->request_id, "asr", true, std::move(asr_result));

    auto vlm_submit = h.next_submit(h.vlm_recv);
    check(vlm_submit.has_value(), "ASR telemetry request did not reach VLM");
    StagePayload vlm_payload = StagePayload::from_value(vlm_submit->data);
    const Value& vlm_messages = *vlm_payload.request.inputs.find("messages");
    check(vlm_messages.as_array().at(0).find("content")->as_str() ==
              "allocator transcript" &&
              obs::native_allocator_telemetry_requested(vlm_payload.request.params) ==
                  enabled,
          "ASR transcript or VLM telemetry opt-in changed");
    if (streamed) {
      h.stream(vlm_submit->request_id, "vlm", text_chunk("telemetry answer", false));
    }
    Value vlm_result = text_result("telemetry answer");
    vlm_result["finish_reason"] = Value("stop");
    if (enabled) {
      vlm_result[obs::kRequestTelemetryResultKey] =
          native_stage_telemetry(vlm_submit->request_id);
    }
    h.complete(vlm_submit->request_id, "vlm", true, std::move(vlm_result));

    AsrTelemetryRun out{future.get(), json(), {}, {}};
    check(out.response.status == 200, "ASR off/on public request failed");
    json public_body;
    std::string public_id;
    if (streamed) {
      public_body = json::array();
      for (const std::string& payload : sse_data_payloads(out.response.body)) {
        if (payload == "[DONE]") continue;
        json frame = json::parse(payload);
        if (public_id.empty() && frame.contains("id")) {
          public_id = frame["id"].get<std::string>();
        }
        if (frame.contains("unified")) {
          const json& unified = frame["unified"];
          if (unified.value("kind", "") == "asr_final") {
            out.transcript = unified.value("text", "");
          }
        }
        if (frame.contains("choices") && !frame["choices"].empty() &&
            frame["choices"][0].contains("delta")) {
          out.answer += frame["choices"][0]["delta"].value("content", "");
        }
        public_body.push_back(std::move(frame));
      }
    } else {
      public_body = json::parse(out.response.body);
      public_id = public_body["id"].get<std::string>();
      out.transcript = vlm_messages.as_array().at(0).find("content")->as_str();
      out.answer = public_body["choices"][0]["message"]["content"];
    }
    check(out.transcript == "allocator transcript" &&
              out.answer == "telemetry answer",
          "ASR off/on transcript or answer changed");
    check((out.response.body.find("\"telemetry\"") != std::string::npos) == enabled,
          "ASR telemetry field presence differs from its opt-in");
    if (enabled) {
      check(out.response.body.find("\"native_stage\":\"asr\"") != std::string::npos &&
                out.response.body.find("\"allocated_bytes_peak\":0") !=
                    std::string::npos,
            "covered warm ASR zero-event telemetry is missing");
    }

    std::function<json(const json&)> normalize = [&](const json& value) -> json {
      if (value.is_object()) {
        json object = json::object();
        for (auto it = value.begin(); it != value.end(); ++it) {
          if (it.key() == "created" || it.key() == "session_id" ||
              it.key() == "telemetry") {
            continue;
          }
          object[it.key()] = normalize(it.value());
        }
        return object;
      }
      if (value.is_array()) {
        json array = json::array();
        for (const json& item : value) array.push_back(normalize(item));
        return array;
      }
      if (value.is_string()) {
        std::string text = value.get<std::string>();
        for (const std::string& id :
             {public_id, asr_submit->request_id, vlm_submit->request_id}) {
          if (id.empty()) continue;
          size_t at = 0;
          while ((at = text.find(id, at)) != std::string::npos) {
            text.replace(at, id.size(), "<request>");
            at += 9;
          }
        }
        return text;
      }
      return value;
    };
    out.normalized = normalize(public_body);
    return out;
  };

  const auto json_off = run_asr(false, false);
  const auto json_on = run_asr(true, false);
  const auto json_warm = run_asr(true, false);
  check(json_off.normalized == json_on.normalized &&
            json_on.normalized == json_warm.normalized,
        "ASR JSON/repeated-warm protocol parity failed");
  const auto sse_off = run_asr(false, true);
  const auto sse_on = run_asr(true, true);
  check(sse_off.normalized == sse_on.normalized,
        "ASR SSE/transcript off-on protocol parity failed");

  // A covered native ASR failure retains its observed terminal record and never
  // starts VLM. The zero values mean no new allocations, not missing coverage.
  auto failed_future = std::async(std::launch::async, [&] {
    json body = body_for(true, false);
    httplib::Client client("127.0.0.1", api.bound_port());
    return client.Post("/v1/chat/completions", body.dump(), "application/json");
  });
  auto failed_submit = h.next_submit(h.asr_recv);
  check(failed_submit.has_value(), "failed ASR telemetry request missing");
  Value failed_result = text_result("unused failed transcript");
  failed_result[obs::kRequestTelemetryResultKey] = asr_native_stage_telemetry(
      failed_submit->request_id, "failed", next_epoch++);
  h.complete(failed_submit->request_id, "asr", false, std::move(failed_result),
             std::string("injected invalid native audio"));
  const auto failed_response = failed_future.get();
  check(failed_response && failed_response->status == 500 &&
            failed_response->body.find("\"native_stage\":\"asr\"") !=
                std::string::npos &&
            failed_response->body.find("\"lifecycle_status\":\"failed\"") !=
                std::string::npos &&
            failed_response->body.find("\"allocated_bytes_peak\":0") !=
                std::string::npos,
        "failed ASR request lost its covered terminal telemetry");

  // Malformed ASR telemetry is allow-list sanitized at the public projection;
  // native paths and negative byte counts never escape into the response.
  auto malformed_future = post(body_for(true, false));
  auto malformed_submit = h.next_submit(h.asr_recv);
  check(malformed_submit.has_value(), "malformed ASR telemetry request missing");
  Value malformed = asr_native_stage_telemetry(malformed_submit->request_id);
  malformed["allocated_bytes_peak"] = Value(int64_t{-1});
  malformed["model_path"] = Value("/secret/internal/asr-model");
  Value malformed_result = text_result("sanitized transcript");
  malformed_result[obs::kRequestTelemetryResultKey] = std::move(malformed);
  h.complete(malformed_submit->request_id, "asr", true, std::move(malformed_result));
  auto malformed_vlm = h.next_submit(h.vlm_recv);
  check(malformed_vlm.has_value(), "sanitization request did not reach VLM");
  Value sanitized_vlm_result = text_result("sanitized answer");
  sanitized_vlm_result[obs::kRequestTelemetryResultKey] =
      native_stage_telemetry(malformed_vlm->request_id);
  h.complete(malformed_vlm->request_id, "vlm", true,
             std::move(sanitized_vlm_result));
  const auto malformed_response = malformed_future.get();
  check(malformed_response.status == 200 &&
            malformed_response.body.find("malformed_native_telemetry") !=
                std::string::npos &&
            malformed_response.body.find("/secret/internal/asr-model") ==
                std::string::npos,
        "malformed ASR telemetry was not sanitized to NOT_COVERED");

  // Immediate public cancellation is truthful about the missing native terminal
  // instead of inventing a late covered ASR allocation snapshot.
  auto cancel_future = post(body_for(true, true));
  auto cancel_submit = h.next_submit(h.asr_recv);
  check(cancel_submit.has_value(), "cancel ASR telemetry request missing");
  check(engine.cancel(cancel_submit->request_id),
        "ASR telemetry cancellation was not accepted");
  const auto cancel_response = cancel_future.get();
  check(cancel_response.body.find("\"kind\":\"cancelled\"") != std::string::npos &&
            cancel_response.body.find("\"lifecycle_status\":\"cancelled\"") !=
                std::string::npos &&
            cancel_response.body.find("stage_terminal_snapshot_missing") !=
                std::string::npos,
        "ASR immediate cancellation did not retain truthful status/coverage");

  api.stop();
  server_thread.join();
}


void test_openai_client_teacache_and_narrative() {
  Harness h("clientparity");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "client parity server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  client::OpenAIConfig cfg;
  cfg.base_url = "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/v1";
  cfg.model = "qwen3-unified";
  cfg.timeout = client::Milliseconds{8000};
  client::OpenAIClient cli(cfg);

  auto expect_config_error = [&](const client::ChatRequest& req,
                                 const char* label) {
    bool caught = false;
    try {
      (void)cli.chat(req);
    } catch (const client::Error& err) {
      caught = err.code() == client::ErrorCode::kConfig;
    }
    check(caught, label);
  };

  // 1. Fail-closed client-side validation for video.teacache_thresh and narrative.
  for (double bad_thresh :
       {-0.01, 0.251, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()}) {
    client::ChatRequest req;
    req.messages.push_back({"user", "bad thresh"});
    req.modalities = {"text", "video"};
    client::VideoOutput vo;
    vo.teacache_thresh = bad_thresh;
    req.video = vo;
    expect_config_error(req, "OpenAIClient accepted invalid video.teacache_thresh");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "bad visual_mode"});
    req.stream = true;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    n.visual_mode = "audio";
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted invalid narrative.visual_mode");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "bad continuity"});
    req.stream = true;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    n.continuity_mode = "chain";
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted invalid narrative.continuity_mode");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "bad max_slots"});
    req.stream = true;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    n.max_slots = 7;
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted out-of-range narrative.max_slots");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "oversized style_anchor"});
    req.stream = true;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    n.style_anchor = std::string(257, 'x');
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted >256-byte narrative.style_anchor");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "nonstream narrative"});
    req.stream = false;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted narrative without stream=true");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "no visual modality"});
    req.stream = true;
    req.modalities = {"text"};
    client::NarrativeOptions n;
    n.enabled = true;
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted narrative without visual modality");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "mismatched mode"});
    req.stream = true;
    req.modalities = {"text", "image"};
    client::NarrativeOptions n;
    n.enabled = true;
    n.visual_mode = "video";
    req.narrative = n;
    expect_config_error(req, "OpenAIClient accepted narrative.visual_mode=video without video modality");
  }

  // 2. VideoOutput without teacache_thresh omits it; with teacache_thresh forwards it.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "default video"});
    req.modalities = {"text", "video"};
    req.video = client::VideoOutput{};
    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    if (auto vlm = h.next_submit(h.vlm_recv)) {
      h.complete(vlm->request_id, "vlm", true, text_result("ok"));
    }
    if (auto vid = h.next_submit(h.video_recv)) {
      StagePayload p = StagePayload::from_value(vid->data);
      check(p.request.inputs.find("teacache_thresh") == nullptr,
            "OpenAIClient injected teacache_thresh when unset");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4DEF"));
    }
    check(fut.get().artifacts.size() == 1,
          "OpenAIClient default video roundtrip failed");
  }
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "fast video"});
    req.modalities = {"text", "video"};
    client::VideoOutput vo;
    vo.teacache_thresh = 0.05;
    req.video = vo;
    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    if (auto vlm = h.next_submit(h.vlm_recv)) {
      h.complete(vlm->request_id, "vlm", true, text_result("fast"));
    }
    if (auto vid = h.next_submit(h.video_recv)) {
      StagePayload p = StagePayload::from_value(vid->data);
      const Value* thresh = p.request.inputs.find("teacache_thresh");
      check(thresh != nullptr && std::abs(thresh->as_double() - 0.05) < 1e-9,
            "OpenAIClient did not forward video.teacache_thresh=0.05");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4FAST"));
    }
    check(fut.get().artifacts.size() == 1,
          "OpenAIClient fast video roundtrip failed");
  }

  // 3. Streaming narrative with continuity_mode, style_anchor, allow_text_only,
  //    and video.teacache_thresh roundtrips end-to-end through UnifiedEngine.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "tell a story"});
    req.stream = true;
    req.modalities = {"text", "image", "video"};
    client::VideoOutput vo;
    vo.teacache_thresh = 0.05;
    req.video = vo;
    client::NarrativeOptions n;
    n.enabled = true;
    n.visual_mode = "auto";
    n.allow_text_only = false;
    n.continuity_mode = "i2v_chain";
    n.style_anchor = "  35mm film grain  ";
    req.narrative = n;

    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "OpenAIClient narrative request did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("Scene one. [[image: warm lantern]] Scene two. [[video: drifting boat]]",
                          false));
      auto img = h.next_submit(h.image_recv);
      check(img.has_value(), "OpenAIClient narrative slot 0 image missing");
      if (img) {
        StagePayload p = StagePayload::from_value(img->data);
        check(p.request.inputs.find("prompt")->as_str().find("35mm film grain") !=
                  std::string::npos,
              "OpenAIClient narrative style_anchor did not reach slot 0");
        h.complete(img->request_id, "image", true,
                   artifact_result("image", "image/png", "PNG_KEYFRAME"));
      }
      auto vid = h.next_submit(h.video_recv);
      check(vid.has_value(), "OpenAIClient narrative slot 1 video missing");
      if (vid) {
        StagePayload p = StagePayload::from_value(vid->data);
        const Value* thresh = p.request.inputs.find("teacache_thresh");
        check(thresh != nullptr && std::abs(thresh->as_double() - 0.05) < 1e-9,
              "OpenAIClient narrative video slot missing teacache_thresh=0.05");
        check(p.request.inputs.find("image") != nullptr &&
                  p.request.inputs.find("image")->as_str().rfind(
                      "data:image/png;base64,", 0) == 0,
              "OpenAIClient narrative i2v_chain did not attach slot 0 image");
        h.complete(vid->request_id, "video", true,
                   artifact_result("video", "video/mp4", "MP4_CHAIN"));
      }
      h.complete(vlm->request_id, "vlm", true, text_result("Scene one. Scene two."));
    }
    const client::ChatResponse resp = fut.get();
    check(resp.text == "Scene one.  Scene two. " &&
              resp.text.find("[[") == std::string::npos,
          ("OpenAIClient narrative clean prose mismatch: '" + resp.text + "'")
              .c_str());
    check(resp.artifacts.size() == 2,
          "OpenAIClient narrative expected 2 artifacts");
  }

  api.stop();
  server_thread.join();
  wait_until([&]() -> bool { return engine.in_flight() == 0; },
             "client parity requests stayed in flight");
}


Value native_behavior_result(const std::string& text, int64_t count = 3) {
  Value result = Value(text_result(text));
  result["generated_token_count"] = Value(count);
  result["finish_reason"] = Value("stop");
  result[obs::kBehaviorLogprobsResultKey] = obs::behavior_logprobs_value(
      {11, 12, 13}, {-0.125, -0.25, -0.5}, {1, 0, 1}, std::string(64, 'a'));
  return result;
}


std::string behavior_response_header(const test_http::HttpResponse& response,
                                     const std::string& name) {
  for (const auto& [key, value] : response.headers) {
    std::string lower = key;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (lower == name) return value;
  }
  return {};
}


void test_public_http_behavior_logprobs() {
  Harness h("behaviorlogprobshttp");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "behavior HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url = "http://127.0.0.1:" +
                          std::to_string(api.bound_port()) +
                          "/v1/chat/completions";
  auto post = [&](json body, std::map<std::string, std::string> headers = {}) {
    return std::async(std::launch::async,
                      [url, body = std::move(body), headers = std::move(headers)] {
      test_http::HttpRequest request;
      request.url = url;
      request.body = body.dump();
      request.headers = headers;
      request.headers.emplace("Content-Type", "application/json");
      request.timeout = client::Milliseconds{15000};
      return test_http::perform(request);
    });
  };
  const json messages = json::array(
      {json{{"role", "user"}, {"content", "show evidence"}}});
  const json base = {{"model", "qwen3-unified"}, {"messages", messages},
                     {"stream", true}};
  const std::map<std::string, std::string> attestation = {
      {"x-umminfer-online-rollout-contract", "1"},
      {"x-umminfer-rollout-generation", "fresh"},
      {"x-umminfer-rollout-batch-id", "batch-42"},
      {"x-umminfer-rollout-group-id", "group-42"},
      {"x-umminfer-rollout-id", "rollout-42"},
      {"x-umminfer-rollout-index", "0"},
      {"x-umminfer-rollout-attempt", "0"},
      {"x-umminfer-request-sha256", std::string(64, '1')},
      {"x-umminfer-behavior-policy-sha256", std::string(64, '2')},
      {"x-umminfer-behavior-policy-revision", "policy-v1"},
      {"x-umminfer-behavior-model-id", "qwen3-unified"},
      {"x-umminfer-behavior-model-revision", "UNKNOWN"},
      {"x-umminfer-behavior-model-sha256", std::string(64, '3')},
      {"x-umminfer-behavior-model-config-sha256", std::string(64, '4')},
      {"x-umminfer-sampling-sha256", std::string(64, '5')},
  };

  httplib::Client raw_client("127.0.0.1", api.bound_port());
  for (const json& behavior : {json{{"logprobs", "yes"}},
                               json{{"unknown", true}}, json::array()}) {
    json bad = base;
    bad["behavior"] = behavior;
    httplib::Headers headers;
    for (const auto& [key, value] : attestation) headers.emplace(key, value);
    auto response = raw_client.Post("/v1/chat/completions", headers, bad.dump(),
                                    "application/json");
    check(response && response->status == 400 &&
              response->get_header_value("x-umminfer-behavior-evidence") ==
                  "not_exposed" &&
              response->get_header_value("x-umminfer-online-rollout-contract") == "1",
          "malformed behavior opt-in failed closed with attestation");
  }
  json nonstream = base;
  nonstream["stream"] = false;
  nonstream["behavior"] = json{{"logprobs", true}};
  auto nonstream_response = raw_client.Post(
      "/v1/chat/completions", nonstream.dump(), "application/json");
  check(nonstream_response && nonstream_response->status == 400,
        "behavior evidence requires the final SSE contract");

  json covered_body = base;
  covered_body["behavior"] = json{{"logprobs", true}};
  auto covered_future = post(covered_body, attestation);
  auto covered_submit = h.next_submit(h.vlm_recv);
  check(covered_submit.has_value(), "covered behavior request did not reach VLM");
  if (covered_submit) {
    StagePayload payload = StagePayload::from_value(covered_submit->data);
    check(obs::behavior_logprobs_requested(payload.request.params) &&
              !payload.request.params.contains(obs::kBehaviorNarrativeParam),
          "text behavior opt-in reached only the native VLM parameters");
    h.stream(covered_submit->request_id, "vlm", text_chunk("covered", false));
    h.complete(covered_submit->request_id, "vlm", true,
               native_behavior_result("covered"));
  }
  const auto covered = covered_future.get();
  check(covered.status == 200 &&
            behavior_response_header(covered, "x-umminfer-behavior-evidence") ==
                "exposed" &&
            behavior_response_header(covered, "x-umminfer-rollout-id") ==
                "rollout-42" &&
            behavior_response_header(covered, "x-umminfer-sampling-sha256") ==
                std::string(64, '5'),
        "covered response preserved exact online attestation headers");
  const auto covered_frames = sse_data_payloads(covered.body);
  size_t behavior_blocks = 0;
  for (size_t i = 0; i < covered_frames.size(); ++i) {
    const json frame = json::parse(covered_frames[i]);
    if (frame.contains("behavior")) {
      ++behavior_blocks;
      check(i + 1 == covered_frames.size() &&
                frame["behavior"].size() == 5 &&
                frame["behavior"]["format"] == obs::kBehaviorLogprobsFormat &&
                frame["behavior"]["token_ids"] == json::array({11, 12, 13}) &&
                frame["behavior"]["mask"] == json::array({1, 0, 1}),
            "behavior evidence was not the exact final five-field block");
    }
  }
  check(behavior_blocks == 1 && covered.body.ends_with("data: [DONE]\n\n"),
        "covered SSE contains one final behavior block before DONE");

  auto default_future = post(base);
  auto default_submit = h.next_submit(h.vlm_recv);
  if (default_submit) {
    StagePayload payload = StagePayload::from_value(default_submit->data);
    check(!obs::behavior_logprobs_requested(payload.request.params),
          "default request unexpectedly enabled behavior capture");
    h.complete(default_submit->request_id, "vlm", true,
               native_behavior_result("legacy"));
  }
  const auto legacy = default_future.get();
  check(legacy.status == 200 && legacy.body.find("\"behavior\"") == std::string::npos &&
            behavior_response_header(legacy, "x-umminfer-behavior-evidence").empty(),
        "default protocol projected unsolicited native behavior fields");

  std::vector<Value> invalid;
  Value missing = Value(text_result("missing"));
  missing["generated_token_count"] = Value(int64_t{3});
  missing["finish_reason"] = Value("stop");
  invalid.push_back(std::move(missing));
  Value truncated = native_behavior_result("truncated");
  truncated["finish_reason"] = Value("length");
  invalid.push_back(std::move(truncated));
  Value positive = native_behavior_result("positive");
  {
    Value::Map evidence = positive["behavior"].as_map();
    evidence["logprobs"] = Value(Value::Array{Value(0.1), Value(-0.2), Value(-0.3)});
    positive["behavior"] = Value(std::move(evidence));
  }
  invalid.push_back(std::move(positive));
  Value misaligned = native_behavior_result("misaligned");
  {
    Value::Map evidence = misaligned["behavior"].as_map();
    evidence["mask"] = Value(Value::Array{Value(int64_t{1})});
    misaligned["behavior"] = Value(std::move(evidence));
  }
  invalid.push_back(std::move(misaligned));
  Value zero_mask = native_behavior_result("zero-mask");
  {
    Value::Map evidence = zero_mask["behavior"].as_map();
    evidence["mask"] = Value(Value::Array{Value(int64_t{0}), Value(int64_t{0}),
                                          Value(int64_t{0})});
    zero_mask["behavior"] = Value(std::move(evidence));
  }
  invalid.push_back(std::move(zero_mask));
  Value bad_hash = native_behavior_result("bad-hash");
  {
    Value::Map evidence = bad_hash["behavior"].as_map();
    evidence["tokenizer_sha256"] = Value("bad");
    bad_hash["behavior"] = Value(std::move(evidence));
  }
  invalid.push_back(std::move(bad_hash));
  Value bad_count = native_behavior_result("bad-count", 2);
  invalid.push_back(std::move(bad_count));
  for (Value& result : invalid) {
    auto future = post(covered_body);
    auto submit = h.next_submit(h.vlm_recv);
    check(submit.has_value(), "invalid behavior case did not reach VLM");
    if (submit) h.complete(submit->request_id, "vlm", true, std::move(result));
    const auto response = future.get();
    check(response.status == 200 &&
              behavior_response_header(response, "x-umminfer-behavior-evidence") ==
                  "not_exposed" &&
              response.body.find("\"behavior\"") == std::string::npos,
          "invalid/truncated evidence did not fail closed to not_exposed");
  }

  auto cancel_future = post(covered_body);
  auto cancel_submit = h.next_submit(h.vlm_recv);
  if (cancel_submit) {
    check(engine.cancel(cancel_submit->request_id),
          "behavior cancellation was not accepted");
  }
  const auto cancelled = cancel_future.get();
  check(cancelled.body.find("\"kind\":\"cancelled\"") != std::string::npos &&
            cancelled.body.find("\"behavior\"") == std::string::npos &&
            behavior_response_header(cancelled, "x-umminfer-behavior-evidence") ==
                "not_exposed",
        "cancelled behavior stream retained partial or misleading evidence");

  json narrative_body = covered_body;
  narrative_body["modalities"] = json::array({"text", "image"});
  narrative_body["image"] = json{{"output_format", "png"}, {"size", "256x256"}};
  narrative_body["narrative"] = json{{"enabled", true}, {"visual_mode", "image"},
                                     {"max_slots", 1}};
  auto narrative_future = post(narrative_body);
  auto narrative_vlm = h.next_submit(h.vlm_recv);
  if (narrative_vlm) {
    StagePayload payload = StagePayload::from_value(narrative_vlm->data);
    check(payload.request.params.contains(obs::kBehaviorNarrativeParam),
          "narrative behavior alignment flag did not reach the VLM");
    h.stream(narrative_vlm->request_id, "vlm",
             text_chunk("A. [[image: red boat]] Tail", false));
  }
  auto narrative_image = h.next_submit(h.image_recv);
  if (narrative_image) {
    StagePayload payload = StagePayload::from_value(narrative_image->data);
    check(!obs::behavior_logprobs_requested(payload.request.params),
          "behavior capture leaked into the image output leg");
    h.complete(narrative_image->request_id, "image", true,
               artifact_result("image", "image/png", "PNG"));
  }
  if (narrative_vlm) {
    Value result = native_behavior_result("A. [[image: red boat]] Tail", 4);
    Value::Map evidence = result["behavior"].as_map();
    evidence["token_ids"] = Value(Value::Array{
        Value(int64_t{21}), Value(int64_t{22}), Value(int64_t{23}), Value(int64_t{24})});
    evidence["logprobs"] = Value(Value::Array{
        Value(-0.1), Value(-0.2), Value(-0.3), Value(-0.4)});
    evidence["mask"] = Value(Value::Array{
        Value(int64_t{1}), Value(int64_t{0}), Value(int64_t{0}), Value(int64_t{1})});
    result["behavior"] = Value(std::move(evidence));
    h.complete(narrative_vlm->request_id, "vlm", true, std::move(result));
  }
  const auto narrative = narrative_future.get();
  check(narrative.status == 200 &&
            behavior_response_header(narrative, "x-umminfer-behavior-evidence") ==
                "exposed" &&
            narrative.body.find("\"mask\":[1,0,0,1]") != std::string::npos &&
            narrative.body.find("\"kind\":\"artifact\"") != std::string::npos,
        "supported interleaved image narrative lost its aligned behavior mask");

  api.stop();
  server_thread.join();
}


void test_openai_client_behavior_logprobs() {
  Harness h("clientbehaviorlogprobs");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "client behavior logprobs server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  client::OpenAIConfig cfg;
  cfg.base_url = "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/v1";
  cfg.model = "qwen3-unified";
  cfg.timeout = client::Milliseconds{8000};
  client::OpenAIClient cli(cfg);

  // 1. Default OFF: omits "behavior" from request, receives no header or block.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "default off"});
    req.stream = true;
    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "default-off behavior request did not reach VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(!obs::behavior_logprobs_requested(payload.request.params),
            "OpenAIClient default-off request enabled behavior_logprobs");
      h.stream(vlm->request_id, "vlm", text_chunk("plain", false));
      h.complete(vlm->request_id, "vlm", true, native_behavior_result("plain"));
    }
    const client::ChatResponse resp = fut.get();
    check(resp.text == "plain", "default-off client text mismatch");
    check(resp.behavior_evidence_header.empty(),
          "default-off response unexpectedly populated behavior_evidence_header");
    check(!resp.behavior_evidence.has_value() && resp.behavior_evidence_json.empty(),
          "default-off response unexpectedly populated behavior_evidence");
  }

  // 2. Opt-in with stream=false passes through and surfaces server HTTP 400.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "nonstream behavior"});
    req.stream = false;
    req.behavior_logprobs = true;
    bool caught_400 = false;
    try {
      (void)cli.chat(req);
    } catch (const client::Error& err) {
      caught_400 = err.code() == client::ErrorCode::kBadRequest &&
                   err.status() == 400 &&
                   std::string(err.what()).find("stream=true") != std::string::npos;
    }
    check(caught_400,
          "OpenAIClient behavior_logprobs with stream=false did not surface HTTP 400");
  }

  // 3. Opt-in with stream=true and valid native evidence -> header=exposed + exact 5-field block.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "exposed behavior"});
    req.stream = true;
    req.behavior_logprobs = true;
    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "exposed behavior request did not reach VLM");
    if (vlm) {
      StagePayload payload = StagePayload::from_value(vlm->data);
      check(obs::behavior_logprobs_requested(payload.request.params),
            "OpenAIClient did not serialize behavior.logprobs=true");
      h.stream(vlm->request_id, "vlm", text_chunk("covered", false));
      h.complete(vlm->request_id, "vlm", true, native_behavior_result("covered"));
    }
    const client::ChatResponse resp = fut.get();
    check(resp.text == "covered", "exposed behavior client text mismatch");
    check(resp.behavior_evidence_header == "exposed",
          "OpenAIClient did not capture x-umminfer-behavior-evidence=exposed");
    check(resp.behavior_evidence.has_value() && !resp.behavior_evidence_json.empty(),
          "OpenAIClient did not capture exposed behavior payload");
    if (resp.behavior_evidence) {
      const json& ev = *resp.behavior_evidence;
      check(ev.size() == 5 &&
                ev["format"] == obs::kBehaviorLogprobsFormat &&
                ev["tokenizer_sha256"] == std::string(64, 'a') &&
                ev["token_ids"] == json::array({11, 12, 13}) &&
                ev["logprobs"] == json::array({-0.125, -0.25, -0.5}) &&
                ev["mask"] == json::array({1, 0, 1}),
            "OpenAIClient behavior_evidence fields did not match server contract");
      check(json::parse(resp.behavior_evidence_json) == ev,
            "OpenAIClient behavior_evidence_json did not round-trip to behavior_evidence");
    }
  }

  // 4. Opt-in with stream=true and truncated/missing evidence -> header=not_exposed, zero fabrication.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "truncated behavior"});
    req.stream = true;
    req.behavior_logprobs = true;
    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "not_exposed behavior request did not reach VLM");
    if (vlm) {
      Value truncated = native_behavior_result("cut");
      truncated["finish_reason"] = Value("length");
      h.stream(vlm->request_id, "vlm", text_chunk("cut", false));
      h.complete(vlm->request_id, "vlm", true, std::move(truncated));
    }
    const client::ChatResponse resp = fut.get();
    check(resp.text == "cut" && resp.finish_reason == "length",
          "not_exposed behavior client text/finish mismatch");
    check(resp.behavior_evidence_header == "not_exposed",
          "OpenAIClient did not capture x-umminfer-behavior-evidence=not_exposed");
    check(!resp.behavior_evidence.has_value() && resp.behavior_evidence_json.empty(),
          "OpenAIClient fabricated behavior evidence on not_exposed");
  }

  // 5. Opt-in with interleaved image narrative captures exposed masked behavior + artifact.
  {
    client::ChatRequest req;
    req.messages.push_back({"user", "narrative behavior"});
    req.stream = true;
    req.behavior_logprobs = true;
    req.modalities = {"text", "image"};
    client::ImageOutput img_out;
    img_out.size = "256x256";
    img_out.output_format = "png";
    req.image = img_out;
    client::NarrativeOptions n;
    n.enabled = true;
    n.visual_mode = "image";
    n.max_slots = 1;
    req.narrative = n;

    auto fut = std::async(std::launch::async, [&] { return cli.chat(req); });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "narrative behavior request did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("A. [[image: red boat]] Tail", false));
    }
    auto img = h.next_submit(h.image_recv);
    check(img.has_value(), "narrative behavior image slot missing");
    if (img) {
      h.complete(img->request_id, "image", true,
                 artifact_result("image", "image/png", "PNG_BEH"));
    }
    if (vlm) {
      Value result = native_behavior_result("A. [[image: red boat]] Tail", 4);
      Value::Map evidence = result["behavior"].as_map();
      evidence["token_ids"] = Value(Value::Array{
          Value(int64_t{21}), Value(int64_t{22}), Value(int64_t{23}), Value(int64_t{24})});
      evidence["logprobs"] = Value(Value::Array{
          Value(-0.1), Value(-0.2), Value(-0.3), Value(-0.4)});
      evidence["mask"] = Value(Value::Array{
          Value(int64_t{1}), Value(int64_t{0}), Value(int64_t{0}), Value(int64_t{1})});
      result["behavior"] = Value(std::move(evidence));
      h.complete(vlm->request_id, "vlm", true, std::move(result));
    }
    const client::ChatResponse resp = fut.get();
    check(resp.behavior_evidence_header == "exposed" &&
              resp.behavior_evidence.has_value() &&
              (*resp.behavior_evidence)["mask"] == json::array({1, 0, 0, 1}) &&
              resp.artifacts.size() == 1 &&
              resp.text.find("[[") == std::string::npos,
          "OpenAIClient narrative behavior roundtrip mismatch");
  }

  api.stop();
  server_thread.join();
  wait_until([&]() -> bool { return engine.in_flight() == 0; },
             "client behavior logprobs requests stayed in flight");
}


void test_online_attestation_python_canonical_fixtures() {
  std::ifstream input("tests/online_attestation_canonical_fixtures.json",
                      std::ios::binary);
  check(input.good(), "Python canonical attestation fixtures are missing");
  const json fixtures = json::parse(input);
  check(fixtures.at("schema") ==
            "umminfer-online-attestation-canonical-fixtures-v1",
        "unexpected canonical fixture schema");
  check(fixtures.at("cases").size() == 3,
        "canonical fixture coverage was reduced");
  for (const auto& fixture : fixtures.at("cases")) {
    const json body = json::parse(fixture.at("input").get<std::string>());
    const std::string canonical = openai_detail::online_canonical_json(body);
    check(canonical == fixture.at("canonical").get<std::string>(),
          "C++ canonical JSON differs from the independent Python fixture");
    check(util::sha256_hex(canonical) == fixture.at("sha256").get<std::string>(),
          "C++ canonical request SHA-256 differs from Python");
    check(canonical.find(std::filesystem::temp_directory_path().string()) ==
              std::string::npos,
          "canonical request bytes leaked a host temporary path");
  }
  json nonfinite = json::object();
  nonfinite["temperature"] = std::numeric_limits<double>::infinity();
  bool rejected = false;
  try {
    (void)openai_detail::online_canonical_json(nonfinite);
  } catch (const std::exception&) {
    rejected = true;
  }
  check(rejected, "canonical JSON accepted a non-finite float");
}


OnlineCppFixture make_online_cpp_fixture() {
  namespace fs = std::filesystem;
  OnlineCppFixture fixture;
  fixture.root = fs::temp_directory_path() /
                 ("umminfer-online-attestation-cpp-" + std::to_string(getpid()));
  fs::remove_all(fixture.root);
  fs::create_directories(fixture.root / "model");
  const std::string config_bytes = "{\"model_type\":\"fake-contract\"}\n";
  const std::string weight_bytes("fake native weights\0\xff\n", 22);
  {
    std::ofstream(fixture.root / "model/config.json", std::ios::binary)
        << config_bytes;
    std::ofstream out(fixture.root / "model/weights.safetensors", std::ios::binary);
    out.write(weight_bytes.data(), weight_bytes.size());
  }
  json weight_files = {
      {"weights.safetensors",
       {{"sha256", util::sha256_hex(weight_bytes)},
        {"bytes", static_cast<int64_t>(weight_bytes.size())}}}};
  const std::string weight_set_sha =
      util::sha256_hex(openai_detail::online_canonical_json(weight_files));
  const std::string model_config_sha = util::sha256_hex(config_bytes);
  fixture.plan = {
      {"schema", "umminfer-online-grpo-plan-v1"},
      {"batch_id", "cpp-attestation-batch"},
      {"behavior_policy",
       {{"policy_id", "cpp-policy"},
        {"revision", "cpp-policy-revision"},
        {"model_id", "qwen3-unified"},
        {"model_revision", "cpp-native-revision"},
        {"model_sha256", weight_set_sha},
        {"model_config_sha256", model_config_sha}}},
      {"sampling", {{"max_tokens", 16}, {"temperature", 0.25}, {"top_p", 0.9}}},
      {"request_template", json::object()},
      {"reward", {{"spec", "fixture:reward"}}},
      {"split_seed", "cpp-split"},
      {"eval_ratio", 0.0},
      {"transport",
       {{"timeout_s", 2.0}, {"max_attempts", 3},
        {"retry_statuses", {503}}, {"retry_transport", false},
        {"retry_timeouts", false}}},
      {"groups",
       {{{"prompt_id", "cpp-group"},
         {"messages", {{{"role", "user"}, {"content", "held VLM request"}}}},
         {"expected_visual_modalities", json::array()},
         {"seeds", {-42, 43}}}}},
  };
  fixture.schedule = openai_detail::online_derive_schedule(fixture.plan);
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
  const json identity = {
      {"schema", "umminfer-native-stage-identity-v1"},
      {"stage_name", "vlm"}, {"state", "loaded"},
      {"loaded_at_epoch_ms", now},
      {"model_id", "qwen3-unified"},
      {"model_revision", "cpp-native-revision"},
      {"model_root", "model"},
      {"config", {{"path", "config.json"}, {"sha256", model_config_sha},
                  {"bytes", static_cast<int64_t>(config_bytes.size())}}},
      {"weight_files", weight_files},
      {"model_sha256", weight_set_sha},
  };
  json server = {
      {"schema", "umminfer-online-rollout-server-v1"},
      {"plan_path", "plan.json"},
      {"native_identity_path", "identity.json"},
      {"native_stage_name", "vlm"},
      {"max_identity_age_ms", 300000},
  };
  const auto write_document = [&](const char* name, const json& value) {
    const std::string bytes = openai_detail::online_canonical_json(value) + "\n";
    std::ofstream out(fixture.root / name, std::ios::binary);
    out.write(bytes.data(), bytes.size());
    out.close();
    return util::sha256_hex(bytes);
  };
  server["plan_sha256"] = write_document("plan.json", fixture.plan);
  server["native_identity_sha256"] = write_document("identity.json", identity);
  (void)write_document("server.json", server);
  fixture.config_path = (fixture.root / "server.json").string();
  return fixture;
}


OnlineCppFixture make_online_cpp_process_fixture() {
  auto fixture = make_online_cpp_fixture();
  namespace fs = std::filesystem;
#if defined(__APPLE__)
  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, ::getpid()};
  struct kinfo_proc proc_info {};
  size_t info_size = sizeof(proc_info);
  check(::sysctl(mib, 4, &proc_info, &info_size, nullptr, 0) == 0 &&
            info_size >= sizeof(proc_info),
        "could not read own process start time");
  const int64_t start_ticks =
      static_cast<int64_t>(proc_info.kp_proc.p_starttime.tv_sec) * 1000000LL +
      static_cast<int64_t>(proc_info.kp_proc.p_starttime.tv_usec);
  char exe_path[PROC_PIDPATHINFO_MAXSIZE];
  const int exe_size = ::proc_pidpath(::getpid(), exe_path, sizeof(exe_path));
  check(exe_size > 0, "could not resolve own executable");
  const std::string executable(exe_path, static_cast<size_t>(exe_size));
#else
  std::ifstream stat_input("/proc/self/stat");
  std::string stat;
  std::getline(stat_input, stat);
  const size_t close = stat.rfind(')');
  check(close != std::string::npos, "could not parse own process stat");
  std::istringstream fields(stat.substr(close + 1));
  std::vector<std::string> values;
  for (std::string value; fields >> value;) values.push_back(value);
  check(values.size() > 19, "own process stat lacks starttime");
  const int64_t start_ticks = std::stoll(values[19]);
  char exe_path[4096];
  const ssize_t exe_size = ::readlink("/proc/self/exe", exe_path,
                                      sizeof(exe_path) - 1);
  check(exe_size > 0, "could not resolve own executable");
  const std::string executable(exe_path, static_cast<size_t>(exe_size));
#endif
  std::ifstream exe_input(executable, std::ios::binary);
  const std::string exe_bytes((std::istreambuf_iterator<char>(exe_input)),
                              std::istreambuf_iterator<char>());
  json identity;
  {
    std::ifstream input(fixture.root / "identity.json", std::ios::binary);
    input >> identity;
  }
  identity["schema"] = "umminfer-native-stage-identity-v2";
  identity["process"] = {
      {"pid", static_cast<int64_t>(getpid())},
      {"start_time_ticks", start_ticks},
      {"executable_path", executable},
      {"executable_sha256", util::sha256_hex(exe_bytes)},
      {"executable_bytes", static_cast<int64_t>(exe_bytes.size())},
  };
  identity["stage_config"] = {
      {"kind", "qwen38"}, {"gpu", 7}, {"batch_size", 1},
      {"max_new_tokens", 512}, {"max_seq", 8192},
  };
  json server;
  {
    std::ifstream input(fixture.root / "server.json", std::ios::binary);
    input >> server;
  }
  server["schema"] = "umminfer-online-rollout-server-v2";
  const auto write_document = [&](const fs::path& path, const json& value) {
    const std::string bytes = openai_detail::online_canonical_json(value) + "\n";
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), bytes.size());
    out.close();
    return util::sha256_hex(bytes);
  };
  server["native_identity_sha256"] = write_document(
      fixture.root / "identity.json", identity);
  (void)write_document(fixture.root / "server.json", server);
  return fixture;
}


test_http::HttpRequest online_test_request(
    int port, const openai_detail::OnlineScheduleEntry& entry, int attempt,
    bool marked = true) {
  test_http::HttpRequest request;
  request.url = "http://127.0.0.1:" + std::to_string(port) +
                "/v1/chat/completions";
  request.body = openai_detail::online_canonical_json(entry.body);
  request.headers.emplace("Content-Type", "application/json");
  request.allow_http_errors = true;
  if (marked) {
    for (const auto& [key, header] : openai_detail::online_response_headers()) {
      if (key != "behavior_evidence") {
        request.headers.emplace(header, online_test_value(key, entry, attempt));
      }
    }
  }
  return request;
}


void check_online_test_headers(
    const test_http::HttpResponse& response,
    const openai_detail::OnlineScheduleEntry& entry, int attempt) {
  for (const auto& [key, header] : openai_detail::online_response_headers()) {
    const auto found = response.headers.find(header);
    check(found != response.headers.end() &&
              found->second == online_test_value(key, entry, attempt),
          ("online response attestation mismatch for " + key).c_str());
  }
}


void test_public_http_online_attestation_retry_cancel() {
  auto fixture = make_online_cpp_fixture();
  Harness h("onlineattestation");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  config.online_rollout_config = fixture.config_path;
  OpenAIApi api(h.coordinator, config);
  UnifiedConfig engine_config;
  engine_config.max_in_flight = 1;
  UnifiedEngine engine(h.coordinator, engine_config);
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "online attestation server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const auto& first_entry = fixture.schedule[0];
  const auto& retry_entry = fixture.schedule[1];
  auto first = std::async(std::launch::async, [&] {
    return test_http::perform(online_test_request(api.bound_port(), first_entry, 0));
  });
  auto first_submit = h.next_submit(h.vlm_recv);
  check(first_submit.has_value(), "first attested request did not reach the fake VLM");

  const auto overloaded = test_http::perform(
      online_test_request(api.bound_port(), retry_entry, 0));
  check(overloaded.status == 503, "full unified admission did not answer 503");
  check_online_test_headers(overloaded, retry_entry, 0);
  const auto duplicate = test_http::perform(
      online_test_request(api.bound_port(), retry_entry, 0));
  check(duplicate.status == 409, "duplicate rollout attempt was not rejected");
  check_online_test_headers(duplicate, retry_entry, 0);

  if (first_submit) {
    auto result = text_result("first answer");
    result["finish_reason"] = Value("stop");
    h.complete(first_submit->request_id, "vlm", true, std::move(result));
  }
  const auto first_response = first.get();
  check(first_response.status == 200, "first attested stream did not complete");
  check_online_test_headers(first_response, first_entry, 0);

  auto cancelled = std::async(std::launch::async, [&] {
    return test_http::perform(online_test_request(api.bound_port(), retry_entry, 1));
  });
  auto cancel_submit = h.next_submit(h.vlm_recv);
  check(cancel_submit.has_value(), "retry attempt did not reach the fake VLM");
  if (cancel_submit) {
    test_http::HttpRequest abort;
    abort.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) + "/abort";
    abort.body = json{{"request_id", cancel_submit->request_id}}.dump();
    abort.allow_http_errors = true;
    const auto abort_response = test_http::perform(abort);
    check(abort_response.status == 200, "public abort did not accept the retry id");
    h.complete(cancel_submit->request_id, "vlm", false, Value{}, "request aborted");
  }
  const auto cancelled_response = cancelled.get();
  check(cancelled_response.status == 200, "cancelled stream changed HTTP status");
  check_online_test_headers(cancelled_response, retry_entry, 1);
  check(cancelled_response.body.find("\"kind\":\"cancelled\"") != std::string::npos,
        "cancelled attested stream lacks its cancelled terminal");

  auto recovered = std::async(std::launch::async, [&] {
    return test_http::perform(online_test_request(api.bound_port(), retry_entry, 2));
  });
  auto recovered_submit = h.next_submit(h.vlm_recv);
  check(recovered_submit.has_value(), "second retry did not reach the fake VLM");
  if (recovered_submit) {
    auto result = text_result("retry answer");
    result["finish_reason"] = Value("stop");
    h.complete(recovered_submit->request_id, "vlm", true, std::move(result));
  }
  const auto recovered_response = recovered.get();
  check(recovered_response.status == 200, "successful retry did not complete");
  check_online_test_headers(recovered_response, retry_entry, 2);
  check(recovered_response.body.find("retry answer") != std::string::npos,
        "successful retry lost its generated text");

  auto ordinary = std::async(std::launch::async, [&] {
    return test_http::perform(
        online_test_request(api.bound_port(), first_entry, 0, false));
  });
  auto ordinary_submit = h.next_submit(h.vlm_recv);
  check(ordinary_submit.has_value(), "ordinary request did not reach the fake VLM");
  if (ordinary_submit) {
    auto result = text_result("ordinary answer");
    result["finish_reason"] = Value("stop");
    h.complete(ordinary_submit->request_id, "vlm", true, std::move(result));
  }
  const auto ordinary_response = ordinary.get();
  check(ordinary_response.status == 200, "ordinary request failed on an opted-in server");
  for (const auto& [key, header] : openai_detail::online_response_headers()) {
    (void)key;
    check(ordinary_response.headers.find(header) == ordinary_response.headers.end(),
          "ordinary default response gained an attestation header");
  }

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "online attestation requests stayed in flight");
}


void test_public_http_process_bound_stage_identity() {
  auto fixture = make_online_cpp_process_fixture();
  Harness h("onlineprocessidentity");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  config.online_rollout_config = fixture.config_path;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "process-bound attestation server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const auto& entry = fixture.schedule[0];
  json server;
  {
    std::ifstream input(fixture.root / "server.json", std::ios::binary);
    input >> server;
  }
  const std::string identity_sha = server["native_identity_sha256"];
  const auto no_proof = [](const test_http::HttpResponse& response) {
    for (const auto& [key, header] : openai_detail::online_response_headers()) {
      (void)key;
      check(response.headers.find(header) == response.headers.end(),
            "missing/mismatched live identity produced client-echoed proof");
    }
  };

  const auto missing = test_http::perform(
      online_test_request(api.bound_port(), entry, 0));
  check(missing.status == 503, "missing live stage identity was accepted");
  no_proof(missing);
  h.event_push.send(Message{StageReadyMessage{"vlm", std::string(64, '0')}});
  wait_until([&] {
    return h.coordinator.stage_native_identity("vlm") ==
           std::optional<std::string>(std::string(64, '0'));
  }, "incorrect test stage identity was not registered");
  const auto mismatched = test_http::perform(
      online_test_request(api.bound_port(), entry, 0));
  check(mismatched.status == 503, "mismatched live stage identity was accepted");
  no_proof(mismatched);

  h.event_push.send(Message{StageReadyMessage{"vlm", identity_sha}});
  wait_until([&] {
    return h.coordinator.stage_native_identity("vlm") ==
           std::optional<std::string>(identity_sha);
  }, "matching test stage identity was not registered");
  auto accepted = std::async(std::launch::async, [&] {
    return test_http::perform(online_test_request(api.bound_port(), entry, 0));
  });
  auto submit = h.next_submit(h.vlm_recv);
  check(submit.has_value(),
        "matching native/gateway/live identity did not admit the scheduled request");
  if (submit) {
    auto result = text_result("process bound answer");
    result["finish_reason"] = Value("stop");
    h.complete(submit->request_id, "vlm", true, std::move(result));
  }
  const auto response = accepted.get();
  check(response.status == 200, "matching process-bound request did not complete");
  check_online_test_headers(response, entry, 0);

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "process-bound identity requests stayed in flight");
}


}  // namespace uctest
}  // namespace umminfer
