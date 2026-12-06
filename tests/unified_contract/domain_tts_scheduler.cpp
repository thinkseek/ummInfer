// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

void test_public_http_audio_speech() {
  Harness h("httpspeech");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "speech server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string url = "http://127.0.0.1:" +
                          std::to_string(api.bound_port()) + "/v1/audio/speech";

  auto post = [&](const json& body) {
    test_http::HttpRequest request;
    request.url = url;
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    return test_http::perform(request);
  };
  auto post_status = [&](const json& body) -> long {
    try {
      return post(body).status;
    } catch (const client::Error& error) {
      return static_cast<long>(error.status());
    }
  };
  auto content_type = [](const test_http::HttpResponse& response) {
    for (const auto& [key, value] : response.headers) {
      std::string lower = key;
      std::transform(lower.begin(), lower.end(), lower.begin(),
                     [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                     });
      if (lower == "content-type") return value;
    }
    return std::string();
  };

  const std::string raw_pcm("\x10\x20\x30\x40\x50\x60", 6);
  const std::string wav = audio::wav_from_pcm16(raw_pcm, 24000);
  Value::Map extra;
  extra["sample_rate"] = Value(int64_t{24000});
  extra["channels"] = Value(int64_t{1});

  auto serve = [&](const std::string& format) {
    auto future = std::async(std::launch::async, [&] {
      return post(json{{"model", "qwen3-unified"},
                       {"input", "hello there"},
                       {"voice", "vivian"},
                       {"response_format", format}});
    });
    auto submit = h.next_submit(h.tts_recv);
    check(submit.has_value(), "speech request did not reach the TTS stage");
    if (submit) {
      StagePayload p = StagePayload::from_value(submit->data);
      check(p.request.inputs.find("text")->as_str() == "hello there",
            "speech request did not forward the input text");
      check(p.request.inputs.find("voice")->as_str() == "vivian",
            "speech request did not forward the voice");
      h.complete(submit->request_id, "tts", true,
                 artifact_result("audio", "audio/wav", wav, extra));
    }
    return future.get();
  };

  const auto wav_response = serve("wav");
  check(wav_response.status == 200, "wav speech did not answer 200");
  check(wav_response.body == wav,
        "wav speech did not return the stage bytes unchanged");
  check(content_type(wav_response).rfind("audio/wav", 0) == 0,
        "wav speech did not answer audio/wav");

  const auto pcm_response = serve("pcm");
  check(pcm_response.status == 200, "pcm speech did not answer 200");
  check(pcm_response.body == raw_pcm,
        "pcm speech did not strip the RIFF container");
  check(content_type(pcm_response).rfind("audio/pcm", 0) == 0,
        "pcm speech did not answer audio/pcm");

  // Contract errors answer 400 before any stage submit.
  check(post_status(json::object()) == 400,
        "a missing input did not answer 400");
  check(post_status(json{{"input", ""}}) == 400,
        "an empty input did not answer 400");
  check(post_status(json{{"input", "hi"}, {"response_format", "mp3"}}) == 400,
        "an unsupported response_format did not answer 400");
  check(post_status(json{{"input", "hi"}, {"speed", 1.5}}) == 400,
        "an unsupported field did not answer 400");
  check(post_status(json{{"input", "hi"}, {"model", "other"}}) == 400,
        "an unserved model did not answer 400");
  check(h.no_submit(h.tts_recv),
        "a rejected speech request still submitted to the TTS stage");

  api.stop();
  server_thread.join();
}


void test_public_http_audio_speech_without_tts() {
  Harness h("httpspeechnone");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, UnifiedConfig{});
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "no-tts speech server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  test_http::HttpRequest request;
  request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                "/v1/audio/speech";
  request.body = json{{"input", "hello"}}.dump();
  request.headers.emplace("Content-Type", "application/json");
  request.timeout = client::Milliseconds{5000};
  long status = 0;
  std::string body;
  try {
    const auto response = test_http::perform(request);
    status = response.status;
    body = response.body;
  } catch (const client::Error& error) {
    status = static_cast<long>(error.status());
    body = error.what();
  }
  check(status == 501, "speech without a TTS stage did not answer 501");
  check(body.find("TTS stage") != std::string::npos,
        "the 501 body does not name the missing TTS stage");
  api.stop();
  server_thread.join();
}


void test_streamed_tts_sentence_fanout() {
  Harness h("ttsfanout");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(streamed_audio_request());
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "the streamed request did not reach the VLM");
  const std::string vlm_id = vlm ? vlm->request_id : id;

  h.stream(vlm_id, "vlm", text_chunk("Hello there. ", false));
  h.stream(vlm_id, "vlm", text_chunk("How are you? ", false));
  h.stream(vlm_id, "vlm", text_chunk("Fine.", false));

  const std::vector<std::string> expected = {"Hello there.", "How are you?",
                                             "Fine."};
  std::vector<std::string> leg_ids;
  std::vector<std::string> texts;
  for (size_t i = 0; i < expected.size(); ++i) {
    auto leg = h.next_submit(h.tts_recv);
    check(leg.has_value(), "a streamed sentence leg was not submitted");
    if (!leg) break;
    leg_ids.push_back(leg->request_id);
    texts.push_back(StagePayload::from_value(leg->data)
                        .request.inputs.find("text")
                        ->as_str());
  }
  check(texts == expected,
        "streamed TTS legs do not carry the sentences in order");
  for (size_t i = 0; i < leg_ids.size(); ++i) {
    check(leg_ids[i] == id + ":tts:" + std::to_string(i),
          "a streamed TTS leg id is not the ordered :tts:N child id");
  }

  h.complete(vlm_id, "vlm", true, text_result("Hello there. How are you? Fine."));
  Value::Map extra;
  extra["sample_rate"] = Value(int64_t{24000});
  extra["channels"] = Value(int64_t{1});
  for (const std::string& leg_id : leg_ids) {
    h.complete(leg_id, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16(std::string(4, '\x01'),
                                                     24000),
                               extra));
  }
  check(engine.wait(id, 5.0), "the streamed request did not complete");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
        "the streamed request did not end in one complete terminal");
  check(h.no_submit(h.tts_recv),
        "a fourth TTS leg started after the stream was flushed");
  engine.release(id);
}


void test_streamed_tts_markdown_spans_and_cursors() {
  Harness h("ttsmarkdown");
  UnifiedEngine engine(h.coordinator, realtime_history_config(h));
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::vector<std::string> spans = {
      "### 1. 黑洞吸积盘：accretion disk\n",
      "**示意图：**\n",
      "---\n",
      "`event horizon` 与 **gravitational lensing**。\n",
      "*重点。*\n",
      "_下划线_。\n",
      "计算 2 * 3 * 4，2*3*4。\n",
  };
  const std::vector<std::string> expected_speech = {
      "1. 黑洞吸积盘：accretion disk",
      "示意图：",
      "event horizon 与 gravitational lensing。",
      "重点。",
      "下划线。",
      "计算 2 * 3 * 4，2*3*4。",
  };
  std::string full;
  for (const std::string& span : spans) full += span;
  const std::string id = engine.submit(realtime_playback_request("markdown-spans"));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "Markdown request did not reach VLM");
  const std::string vlm_id = vlm ? vlm->request_id : id + ":vlm";
  for (const std::string& span : spans) {
    h.stream(vlm_id, "vlm", text_chunk(span, false));
  }

  std::vector<std::string> leg_ids;
  std::vector<std::string> actual_speech;
  for (size_t i = 0; i < expected_speech.size(); ++i) {
    auto submit = h.next_submit(h.tts_recv);
    check(submit.has_value(), "a speakable Markdown span did not reach TTS");
    if (!submit) break;
    leg_ids.push_back(submit->request_id);
    actual_speech.push_back(StagePayload::from_value(submit->data)
                                .request.inputs.find("text")->as_str());
  }
  check(actual_speech == expected_speech,
        "native TTS received Markdown presentation tokens or dropped prose");
  check(h.no_submit(h.tts_recv),
        "the horizontal-rule-only span incorrectly started a native TTS leg");
  h.complete(vlm_id, "vlm", true, text_result(full));

  for (size_t i = 0; i < leg_ids.size(); ++i) {
    const std::string pcm(8, static_cast<char>(i + 1));
    Value::Map chunk;
    chunk["audio"] = Value::bin(pcm);
    chunk["index"] = Value(int64_t{0});
    chunk["sample_rate"] = Value(int64_t{24000});
    chunk["channels"] = Value(int64_t{1});
    h.stream(leg_ids[i], "tts", Value(std::move(chunk)));
    Value::Map extra;
    extra["streamed"] = Value(true);
    h.complete(leg_ids[i], "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16(pcm, 24000), extra));
  }
  check(engine.wait(id, 5.0), "Markdown stream did not complete");

  size_t raw_begin = 0;
  size_t speech_index = 0;
  size_t audio_events = 0;
  std::string public_text;
  for (const UnifiedEvent& event : log.snapshot()) {
    if (event.kind == UnifiedEvent::Kind::kVlmDelta) public_text += event.text;
    if (event.kind != UnifiedEvent::Kind::kArtifact) continue;
    ++audio_events;
    while (speech_index + 1 < spans.size() && spans[speech_index] == "---\n") {
      raw_begin += spans[speech_index].size();
      ++speech_index;
    }
    check(speech_index < spans.size(), "audio has no source Markdown span");
    if (speech_index >= spans.size()) break;
    const Value* begin = event.artifact.find("text_cursor");
    const Value* end = event.artifact.find("text_end_cursor");
    const size_t span_end = raw_begin + spans[speech_index].size();
    check(begin != nullptr && end != nullptr &&
              begin->as_int() == static_cast<int64_t>(raw_begin) &&
              end->as_int() > static_cast<int64_t>(raw_begin) &&
              end->as_int() <= static_cast<int64_t>(span_end) &&
              (speech_index >= 4 ||
               end->as_int() == static_cast<int64_t>(span_end)),
          "speech normalization corrupted original playback ACK cursors");
    raw_begin = span_end;
    ++speech_index;
  }
  check(public_text == full, "Markdown was removed from the public prose stream");
  check(audio_events == expected_speech.size() && raw_begin == full.size(),
        "a Markdown span or its source range was dropped");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            terminal->text == full,
        "Markdown request terminal changed public text");
  check(engine.complete_realtime_playback(id, "markdown-spans", full.size()),
        "final playback ACK did not cover the complete original text");
  engine.release(id);

  // A markup-only response has no intended narration leg and must still finish.
  const std::string markup_id = engine.submit(streamed_audio_request());
  auto markup_vlm = h.next_submit(h.vlm_recv);
  check(markup_vlm.has_value(), "markup-only request did not reach VLM");
  h.stream(markup_vlm->request_id, "vlm", text_chunk("---\n", false));
  h.complete(markup_vlm->request_id, "vlm", true, text_result("---\n"));
  check(h.no_submit(h.tts_recv), "markup-only response started native TTS");
  check(engine.wait(markup_id, 5.0),
        "markup-only response did not reach a terminal without native TTS");
  engine.release(markup_id);
}


void test_streamed_tts_long_stream_drains_past_aggregate_cap() {
  Harness h("ttslongstream");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(streamed_audio_request());
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "long stream did not reach VLM");
  const std::string vlm_id = vlm ? vlm->request_id : id + ":vlm";
  h.stream(vlm_id, "vlm", text_chunk("Long narration. ", false));
  auto leg = h.next_submit(h.tts_recv);
  check(leg.has_value(), "long stream did not start TTS");
  const std::string leg_id = leg ? leg->request_id : id + ":tts:0";

  constexpr size_t kChunks = 31;
  constexpr size_t kChunkBytes = 2u << 20;
  std::string expected;
  expected.reserve(kChunks * kChunkBytes);
  for (size_t index = 0; index < kChunks; ++index) {
    const std::string pcm(kChunkBytes, static_cast<char>(index));
    expected += pcm;
    Value::Map chunk;
    chunk["audio"] = Value::bin(pcm);
    chunk["index"] = Value(static_cast<int64_t>(index));
    chunk["sample_rate"] = Value(int64_t{24000});
    chunk["channels"] = Value(int64_t{1});
    h.stream(leg_id, "tts", Value(std::move(chunk)));
  }
  check(!h.saw_abort(leg_id),
        "independent streamed chunks incorrectly exhausted the terminal aggregate cap");
  h.complete(vlm_id, "vlm", true, text_result("Long narration. "));
  Value::Map extra;
  extra["streamed"] = Value(true);
  h.complete(leg_id, "tts", true,
             artifact_result("audio", "audio/wav", audio::wav_from_pcm16("PCMM", 24000),
                             extra));
  check(engine.wait(id, 10.0), "long lossless stream did not settle");

  std::string actual;
  actual.reserve(expected.size());
  size_t artifacts = 0;
  size_t errors = 0;
  for (const UnifiedEvent& event : log.snapshot()) {
    if (event.kind == UnifiedEvent::Kind::kLegError) ++errors;
    if (event.kind != UnifiedEvent::Kind::kArtifact) continue;
    ++artifacts;
    check(event.artifact_bytes && event.artifact_offset == 0 &&
              event.artifact_length == kChunkBytes,
          "long-stream chunk was sliced, dropped, or coalesced");
    actual.append(event.artifact_bytes->data(), event.artifact_length);
  }
  check(errors == 0 && artifacts == kChunks && actual == expected &&
            util::sha256_hex(actual) == util::sha256_hex(expected),
        "long streamed PCM did not drain byte-for-byte");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
        "long streamed PCM did not end complete");
  engine.release(id);
}


void test_streamed_tts_active_bound_drains_all_sentences() {
  Harness h("ttsactivebound");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  constexpr size_t kSentences = 40;
  std::vector<std::string> expected;
  std::string full;
  for (size_t index = 0; index < kSentences; ++index) {
    expected.push_back("第" + std::to_string(index) + "段。");
    full += expected.back() + "\n";
  }
  const std::string id = engine.submit(streamed_audio_request());
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "active-bound request did not reach VLM");
  h.stream(vlm->request_id, "vlm", text_chunk(full, false));

  std::vector<std::string> pending;
  std::vector<std::string> actual;
  auto collect = [&] {
    while (auto message = h.tts_recv.recv_timeout(20)) {
      if (!std::holds_alternative<SubmitMessage>(*message)) continue;
      const StagePayload payload = StagePayload::from_value(
          std::get<SubmitMessage>(*message).data);
      pending.push_back(std::get<SubmitMessage>(*message).request_id);
      actual.push_back(payload.request.inputs.find("text")->as_str());
    }
  };
  collect();
  check(pending.size() == kMaxStreamedTtsLegs,
        "streamed TTS did not respect its 32-active-child high-water mark");
  h.complete(vlm->request_id, "vlm", true, text_result(full));
  collect();
  check(actual.size() == kMaxStreamedTtsLegs,
        "VLM EOF bypassed the active bound or coalesced a giant final tail");

  size_t settled = 0;
  size_t high_water = pending.size();
  while (!pending.empty()) {
    const std::string child = pending.front();
    pending.erase(pending.begin());
    Value::Map extra;
    extra["streamed"] = Value(true);
    h.complete(child, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16("PCMM", 24000), extra));
    ++settled;
    collect();
    high_water = std::max(high_water, pending.size());
    check(high_water <= kMaxStreamedTtsLegs,
          "completed TTS children did not release bounded capacity");
  }
  check(settled == kSentences && actual == expected,
        "long narration dropped, reordered, or coalesced a sentence leg");
  check(engine.wait(id, 5.0), "bounded long narration did not complete");
  engine.release(id);
}


void test_streamed_tts_chunk_limit_aborts() {
  Harness h("ttslimit");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id = engine.submit(streamed_audio_request());
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "the limited request did not reach the VLM");
  const std::string vlm_id = vlm ? vlm->request_id : id;
  h.stream(vlm_id, "vlm", text_chunk("Hello there. ", false));
  auto leg = h.next_submit(h.tts_recv);
  check(leg.has_value(), "the first streamed leg was not submitted");
  const std::string leg_id = leg ? leg->request_id : id + ":tts:0";

  Value::Map chunk;
  chunk["audio"] = Value::bin(std::string(kMaxArtifactAudioBytes + 1, '\x05'));
  chunk["index"] = Value(int64_t{0});
  h.stream(leg_id, "tts", Value(std::move(chunk)));
  check(h.wait_abort_on(h.tts_recv, leg_id),
        "an oversized streamed chunk did not abort the TTS leg");

  h.complete(vlm_id, "vlm", true, text_result("Hello there. "));
  h.complete(leg_id, "tts", false, Value(), std::string("request aborted"));
  check(engine.wait(id, 6.0), "the oversized stream did not settle");

  bool saw_limit = false;
  size_t artifacts = 0;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind == UnifiedEvent::Kind::kLegError &&
        e.error.find("artifact limit") != std::string::npos) {
      saw_limit = true;
    }
    if (e.kind == UnifiedEvent::Kind::kArtifact) ++artifacts;
  }
  check(saw_limit, "the oversized stream did not report an artifact-limit error");
  check(artifacts == 0, "an oversized streamed chunk was forwarded as an artifact");
  const auto terminal = log.terminal_for(id);
  bool tts_failed = false;
  if (terminal && terminal->legs.is_array()) {
    for (const Value& reported : terminal->legs.as_array()) {
      if (reported.find("stage")->as_str() == kTtsStageId) {
        tts_failed = reported.find("state")->as_str() == "failed";
      }
    }
  }
  check(tts_failed, "the terminal does not report the failed TTS leg");
  engine.release(id);
}


void test_simple_scheduler_batch_and_abort_tombstone() {
  std::mutex mu;
  std::vector<std::vector<std::string>> batches;
  auto compute = [](const Value&) { return Value(std::string("single")); };
  auto batch_fn = [&](const std::vector<Value>& inputs) {
    std::vector<std::string> ids;
    std::vector<Value> results;
    for (const Value& input : inputs) {
      ids.push_back(input.as_str());
      results.push_back(Value("b:" + input.as_str()));
    }
    std::lock_guard<std::mutex> lock(mu);
    batches.push_back(std::move(ids));
    return results;
  };
  SimpleScheduler scheduler(compute, batch_fn, /*max_batch_size=*/4,
                            /*max_batch_wait_ms=*/200,
                            /*batch_wait_when_idle=*/true);
  std::thread runner([&] { scheduler.start(); });

  scheduler.abort("gone");
  scheduler.enqueue(
      IncomingMessage{"gone", "new_request", Value(std::string("gone"))});
  for (const char* id : {"a", "b", "c"}) {
    scheduler.enqueue(
        IncomingMessage{id, "new_request", Value(std::string(id))});
  }

  std::map<std::string, std::string> results;
  const auto deadline = std::chrono::steady_clock::now() + kStateWait;
  while (results.size() < 3 && std::chrono::steady_clock::now() < deadline) {
    auto msg = scheduler.outbox().get(0.1);
    if (!msg) continue;
    results[msg->request_id] =
        msg->data.is_str() ? msg->data.as_str() : std::string();
  }
  check(results.size() == 3, "the queued requests did not all answer");
  check(results.count("gone") == 0, "an aborted request produced a result");
  check(results["a"] == "b:a" && results["b"] == "b:b" &&
            results["c"] == "b:c",
        "batch results did not map back to their request ids");
  {
    std::lock_guard<std::mutex> lock(mu);
    check(batches.size() == 1 && batches[0].size() == 3,
          "the waiting requests were not collected into one batch");
  }
  scheduler.stop();
  runner.join();
}


}  // namespace uctest
}  // namespace umminfer
