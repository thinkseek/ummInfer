// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

#include <unistd.h>
#include <zmq.h>

#include <array>
#include <cstring>
#include <random>

#include "umminfer/duplex/speaker_verifier.hpp"
#include "serve/computer_dsl.hpp"
#include "serve/computer_safety.hpp"
#include "serve/sky_intent.hpp"

namespace umminfer {
namespace uctest {

void run_realtime_spoken_audio_format_and_leg_error_subtest(
    Harness& h, UnifiedEngine& engine, RealtimeApi& realtime) {
  std::atomic<bool> cancel{false};
  const std::string ws_url =
      "ws://127.0.0.1:" + std::to_string(realtime.bound_port()) +
      "/v1/realtime?intent=transcription&model=qwen3-unified";
  test_http::WebSocket ws(ws_url, client::Milliseconds{5000}, &cancel);

  std::mutex ws_mu;
  std::condition_variable ws_cv;
  std::deque<json> ws_events;
  std::thread ws_reader([&] {
    try {
      ws.run([&](std::string_view msg) {
        json parsed = json::parse(msg, nullptr, false);
        if (parsed.is_discarded()) return;
        {
          std::lock_guard<std::mutex> lock(ws_mu);
          ws_events.push_back(std::move(parsed));
        }
        ws_cv.notify_all();
      });
    } catch (...) {
    }
  });

  auto next_ws_event = [&](double timeout_s = 5.0) -> std::optional<json> {
    std::unique_lock<std::mutex> lock(ws_mu);
    if (!ws_cv.wait_for(lock, std::chrono::duration<double>(timeout_s),
                        [&] { return !ws_events.empty(); })) {
      return std::nullopt;
    }
    json ev = std::move(ws_events.front());
    ws_events.pop_front();
    return ev;
  };

  ws.send_text(json{{"type", "session.update"},
                    {"session",
                     {{"input_audio_format", "pcm16"},
                      {"turn_detection",
                       {{"type", "server_vad"}, {"silence_ms", 100}}},
                      {"audio_output", {{"voice", "vivian"}}}}}}
                   .dump());
  auto updated = next_ws_event();
  if (updated.has_value() &&
      (*updated).value("type", "") == "transcription_session.created") {
    updated = next_ws_event();
  }
  check(updated.has_value() &&
            (*updated)["type"] == "transcription_session.updated",
        "realtime session.update did not echo transcription_session.updated");
  check(updated.has_value() &&
            !(*updated)["session"]["turn_detection"].contains("echo_suppression"),
        "default echo protection changed the session.updated wire shape");

  // 120 ms voiced 440 Hz PCM16 at 16 kHz (3840 bytes, < 6400 preview window)
  // followed by 150 ms digital silence (4800 bytes) to commit one VAD turn.
  std::string voiced(3840, '\0');
  for (int i = 0; i < 1920; ++i) {
    const auto sample = static_cast<int16_t>(
        6000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
    voiced[static_cast<size_t>(i) * 2] = static_cast<char>(sample & 0xff);
    voiced[static_cast<size_t>(i) * 2 + 1] =
        static_cast<char>((static_cast<uint16_t>(sample) >> 8) & 0xff);
  }
  const std::string quiet(4800, '\0');

  auto send_utterance = [&] {
    ws.send_text(json{{"type", "input_audio_buffer.append"},
                      {"audio", util::base64_encode(voiced)}}
                     .dump());
    ws.send_text(json{{"type", "input_audio_buffer.append"},
                      {"audio", util::base64_encode(quiet)}}
                     .dump());
    while (auto req = h.next_submit(h.asr_recv)) {
      if (req->request_id.rfind("realtime-preview-", 0) == 0) {
        h.complete(req->request_id, "asr", true, text_result("he"));
        continue;
      }
      h.complete(req->request_id, "asr", true, text_result("hello"));
      break;
    }
    auto vlm_req = h.next_submit(h.vlm_recv);
    check(vlm_req.has_value(), "realtime spoken turn did not submit to VLM");
    if (vlm_req) {
      h.complete(vlm_req->request_id, "vlm", true, text_result("world"));
    }
    return h.next_submit(h.tts_recv);
  };

  // Turn 0: non-streaming TTS stage returns a RIFF WAV without streamed=true.
  // RealtimeApi must unwrap the RIFF header and emit genuine headerless PCM16.
  if (auto tts_req = send_utterance()) {
    const std::string raw_pcm = "\x11\x22\x33\x44\x55\x66\x77\x08";
    const std::string wav = audio::wav_from_pcm16(raw_pcm, 24000);
    Value::Map extra;
    extra["format"] = Value("wav");
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    h.complete(tts_req->request_id, "tts", true,
               artifact_result("audio", "audio/wav", wav, std::move(extra)));

    std::string collected_pcm;
    bool saw_audio_done = false;
    bool saw_completed = false;
    while (auto ev = next_ws_event()) {
      const std::string type = ev->value("type", "");
      if (type == "audio.delta") {
        check(ev->value("format", "") == "pcm16",
              "fallback WAV turn did not label audio.delta as pcm16");
        check(ev->value("sample_rate", 0) == 24000 &&
                  ev->value("channels", 0) == 1,
              "fallback WAV turn did not report WAV sample_rate/channels");
        collected_pcm +=
            util::base64_decode(ev->at("audio").get<std::string>(), 1u << 20);
      } else if (type == "audio.done") {
        saw_audio_done = true;
      } else if (type == "response.completed") {
        saw_completed = true;
        break;
      } else if (type == "response.failed") {
        check(false, "fallback WAV turn unexpectedly failed");
        break;
      }
    }
    check(collected_pcm == raw_pcm && collected_pcm.rfind("RIFF", 0) != 0,
          "fallback WAV turn leaked RIFF header bytes into pcm16 audio.delta");
    check(saw_audio_done && saw_completed,
          "fallback WAV turn did not emit audio.done and response.completed");
  } else {
    check(false, "turn 0 did not submit to TTS");
  }

  // Turn 1: streaming TTS stage emits PCM16 chunks and sets streamed=true on
  // its terminal WAV. RealtimeApi must emit the streamed chunks once and skip
  // the terminal WAV.
  if (auto tts_req = send_utterance()) {
    const std::string c0("\x01\x00\x02\x00", 4);
    const std::string c1("\x03\x00\x04\x00", 4);
    auto pcm_chunk = [](const std::string& bytes, int64_t idx) {
      Value::Map m;
      m["audio"] = Value::bin(bytes);
      m["index"] = Value(idx);
      m["sample_rate"] = Value(int64_t{24000});
      m["channels"] = Value(int64_t{1});
      m["format"] = Value("pcm16");
      return Value(std::move(m));
    };
    h.stream(tts_req->request_id, "tts", pcm_chunk(c0, 0));
    h.stream(tts_req->request_id, "tts", pcm_chunk(c1, 1));
    Value::Map extra;
    extra["format"] = Value("wav");
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    extra["streamed"] = Value(true);
    h.complete(
        tts_req->request_id, "tts", true,
        artifact_result("audio", "audio/wav",
                        audio::wav_from_pcm16(c0 + c1, 24000),
                        std::move(extra)));

    std::string collected_pcm;
    bool saw_completed = false;
    while (auto ev = next_ws_event()) {
      const std::string type = ev->value("type", "");
      if (type == "audio.delta") {
        collected_pcm +=
            util::base64_decode(ev->at("audio").get<std::string>(), 1u << 20);
      } else if (type == "response.completed") {
        saw_completed = true;
        break;
      }
    }
    check(saw_completed && collected_pcm == c0 + c1,
          "streamed TTS turn duplicated or altered PCM16 audio");
  } else {
    check(false, "turn 1 did not submit to TTS");
  }

  // Turn 2: TTS leg fails after VLM succeeds (kLegError). RealtimeApi must
  // report response.failed instead of claiming audio.done/response.completed.
  if (auto tts_req = send_utterance()) {
    h.complete(tts_req->request_id, "tts", false, Value(),
               std::string("tts worker crashed"));
    bool saw_audio_done = false;
    bool saw_completed = false;
    std::string failed_error;
    while (auto ev = next_ws_event()) {
      const std::string type = ev->value("type", "");
      if (type == "audio.done") {
        saw_audio_done = true;
      } else if (type == "response.completed") {
        saw_completed = true;
        break;
      } else if (type == "response.failed") {
        failed_error = ev->value("error", "");
        break;
      }
    }
    check(!saw_audio_done && !saw_completed &&
              failed_error == "tts worker crashed",
          "TTS leg failure did not surface as realtime response.failed");
  } else {
    check(false, "turn 2 did not submit to TTS");
  }

  // Turn 3: actual audio.delta emission seeds this session's far-end ring.
  // Echoed assistant audio alone must not cancel the response; adding an
  // independent near-end signal during playback must cancel it immediately.
  if (auto tts_req = send_utterance()) {
    constexpr size_t kFrames = 50;
    constexpr size_t kSamples = kFrames * 160;
    auto bytes_of = [](const std::vector<int16_t>& samples) {
      std::string bytes(samples.size() * 2, '\0');
      for (size_t i = 0; i < samples.size(); ++i) {
        const auto value = static_cast<uint16_t>(samples[i]);
        bytes[i * 2] = static_cast<char>(value & 0xff);
        bytes[i * 2 + 1] = static_cast<char>((value >> 8) & 0xff);
      }
      return bytes;
    };
    auto append_pcm = [&](const std::string& pcm) {
      ws.send_text(json{{"type", "input_audio_buffer.append"},
                        {"audio", util::base64_encode(pcm)}}
                       .dump());
    };
    auto send_reference = [&](const std::vector<int16_t>& pcm, int64_t index) {
      Value::Map chunk;
      chunk["audio"] = Value::bin(bytes_of(pcm));
      chunk["index"] = Value(index);
      chunk["sample_rate"] = Value(int64_t{16000});
      chunk["channels"] = Value(int64_t{1});
      chunk["format"] = Value("pcm16");
      h.stream(tts_req->request_id, "tts", Value(std::move(chunk)));
      bool delivered = false;
      while (auto event = next_ws_event()) {
        if (event->value("type", "") == "audio.delta") {
          delivered = true;
          break;
        }
      }
      check(delivered, "synthetic far-end PCM was not emitted as audio.delta");
    };

    std::vector<int16_t> reference(kSamples);
    std::vector<int16_t> echo(kSamples, 0);
    constexpr size_t kDelay = 800;  // 50 ms, deliberately not frame aligned.
    for (size_t i = 0; i < kSamples; ++i) {
      reference[i] = static_cast<int16_t>(
          7000.0 * std::sin(2.0 * 3.14159265358979323846 * 397.0 * i / 16000.0) +
          4000.0 * std::sin(2.0 * 3.14159265358979323846 * 1153.0 * i / 16000.0));
      if (i >= kDelay) echo[i] = static_cast<int16_t>(0.6 * reference[i - kDelay]);
    }
    send_reference(reference, 0);
    const std::string echo_bytes = bytes_of(echo);
    for (size_t frame = 0; frame < kFrames; ++frame) {
      append_pcm(echo_bytes.substr(frame * 320, 320));
    }
    bool false_barge_in = false;
    while (auto event = next_ws_event(0.25)) {
      const std::string type = event->value("type", "");
      if (type == "input_audio_buffer.speech_started" ||
          type == "response.cancelled") {
        false_barge_in = true;
      }
    }
    check(!false_barge_in,
          "wire-level assistant echo falsely interrupted the active response");

    std::vector<int16_t> double_talk(kSamples);
    for (size_t i = 0; i < kSamples; ++i) {
      const int16_t near = static_cast<int16_t>(
          6500.0 * std::sin(2.0 * 3.14159265358979323846 * 733.0 * i / 16000.0) +
          3500.0 * std::sin(2.0 * 3.14159265358979323846 * 1297.0 * i / 16000.0));
      double_talk[i] = static_cast<int16_t>(std::clamp(
          static_cast<int>(0.6 * reference[i] + near), -32768, 32767));
    }
    send_reference(reference, 1);
    const std::string double_bytes = bytes_of(double_talk);
    append_pcm(double_bytes.substr(0, 320));
    bool saw_speech_start = false;
    bool saw_response_cancel = false;
    for (int i = 0; i < 16 && !(saw_speech_start && saw_response_cancel); ++i) {
      auto event = next_ws_event();
      if (!event) break;
      saw_speech_start |=
          event->value("type", "") == "input_audio_buffer.speech_started";
      saw_response_cancel |= event->value("type", "") == "response.cancelled";
    }
    check(saw_speech_start && saw_response_cancel,
          "wire-level double-talk did not promptly cancel the response");
    append_pcm(quiet);
    bool drained_final = false;
    while (auto req = h.next_submit(h.asr_recv)) {
      if (req->request_id.rfind("realtime-preview-", 0) == 0) {
        h.complete(req->request_id, "asr", true, text_result(""));
        continue;
      }
      h.complete(req->request_id, "asr", true, text_result(""));
      drained_final = true;
      break;
    }
    check(drained_final,
          "double-talk cleanup did not drain its preview and final ASR requests");
    std::cout << "REALTIME_ECHO_WIRE echo_only_false_barge_ins=0/50 "
                 "double_talk_cancel=PASS\n";
  } else {
    check(false, "turn 3 echo-robustness turn did not submit to TTS");
  }

  // Turn 4: the real-model A/B harness toggles only echo_suppression while an
  // acknowledged response remains active. Prove that this narrow update keeps
  // the response alive, reports the effective baseline, and replays exactly the
  // same PCM into the old energy-VAD behavior. Default suppression stayed on
  // for the first half and no other active-session setting is changed.
  if (auto tts_req = send_utterance()) {
    auto bytes_of = [](const std::vector<int16_t>& samples) {
      std::string bytes(samples.size() * 2, '\0');
      for (size_t i = 0; i < samples.size(); ++i) {
        const auto value = static_cast<uint16_t>(samples[i]);
        bytes[i * 2] = static_cast<char>(value & 0xff);
        bytes[i * 2 + 1] = static_cast<char>((value >> 8) & 0xff);
      }
      return bytes;
    };
    auto append_pcm = [&](const std::string& pcm) {
      ws.send_text(json{{"type", "input_audio_buffer.append"},
                        {"audio", util::base64_encode(pcm)}}
                       .dump());
    };
    constexpr size_t kFrames = 50;
    constexpr size_t kDelay = 800;
    std::vector<int16_t> reference(kFrames * 160);
    std::vector<int16_t> echo(kFrames * 160, 0);
    for (size_t i = 0; i < reference.size(); ++i) {
      reference[i] = static_cast<int16_t>(
          7000.0 * std::sin(2.0 * 3.14159265358979323846 * 397.0 * i / 16000.0) +
          4000.0 * std::sin(2.0 * 3.14159265358979323846 * 1153.0 * i / 16000.0));
      if (i >= kDelay) echo[i] = static_cast<int16_t>(0.6 * reference[i - kDelay]);
    }
    Value::Map chunk;
    chunk["audio"] = Value::bin(bytes_of(reference));
    chunk["index"] = Value(int64_t{0});
    chunk["sample_rate"] = Value(int64_t{16000});
    chunk["channels"] = Value(int64_t{1});
    chunk["format"] = Value("pcm16");
    h.stream(tts_req->request_id, "tts", Value(std::move(chunk)));
    bool delivered = false;
    while (auto event = next_ws_event()) {
      if (event->value("type", "") == "audio.delta") {
        delivered = true;
        break;
      }
    }
    check(delivered, "A/B real-response fixture did not emit audio.delta");
    const std::string echo_bytes = bytes_of(echo);
    for (size_t frame = 0; frame < kFrames; ++frame) {
      append_pcm(echo_bytes.substr(frame * 320, 320));
    }
    bool protected_cutin = false;
    while (auto event = next_ws_event(0.25)) {
      const std::string type = event->value("type", "");
      protected_cutin |= type == "input_audio_buffer.speech_started" ||
                         type == "response.cancelled";
    }
    check(!protected_cutin, "protected A/B echo cut into its own response");

    ws.send_text(json{{"type", "session.update"},
                      {"session",
                       {{"turn_detection",
                         {{"type", "server_vad"}, {"silence_ms", 100},
                          {"echo_suppression", false}}}}}}
                     .dump());
    std::optional<json> baseline_update;
    while (auto event = next_ws_event()) {
      if (event->value("type", "") == "transcription_session.updated") {
        baseline_update = *event;
        break;
      }
    }
    check(baseline_update.has_value() &&
              (*baseline_update)["session"]["turn_detection"].value(
                  "echo_suppression", true) == false,
          "active echo-only A/B update was not applied and reported");

    for (size_t frame = 0; frame < kFrames; ++frame) {
      append_pcm(echo_bytes.substr(frame * 320, 320));
    }
    bool baseline_start = false;
    bool baseline_cancel = false;
    for (int i = 0; i < 16 && !(baseline_start && baseline_cancel); ++i) {
      auto event = next_ws_event();
      if (!event) break;
      baseline_start |=
          event->value("type", "") == "input_audio_buffer.speech_started";
      baseline_cancel |= event->value("type", "") == "response.cancelled";
    }
    check(baseline_start && baseline_cancel,
          "identical PCM did not exercise the echo-disabled A/B baseline");
    append_pcm(quiet);
    bool drained_final = false;
    while (auto req = h.next_submit(h.asr_recv)) {
      h.complete(req->request_id, "asr", true, text_result(""));
      if (req->request_id.rfind("realtime-preview-", 0) != 0) {
        drained_final = true;
        break;
      }
    }
    check(drained_final, "echo A/B baseline did not endpoint and drain ASR");
    std::cout << "REALTIME_ECHO_ACTIVE_AB same_pcm=1 protected_cutins=0 "
                 "baseline_cutins=1 default_unchanged=1\n";
  } else {
    check(false, "turn 4 active echo A/B turn did not submit to TTS");
  }

  wait_until([&] { return engine.in_flight() == 0; },
             "realtime spoken requests stayed in flight");
  cancel.store(true, std::memory_order_relaxed);
  ws.close();
  if (ws_reader.joinable()) ws_reader.join();
}


void run_realtime_barge_in_playback_ack_wire_subtest(
    Harness& h, UnifiedEngine& engine, RealtimeApi& realtime) {

  struct Client {
    std::atomic<bool> cancel{false};
    test_http::WebSocket ws;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<json> events;
    std::vector<json> observed;
    std::thread reader;

    explicit Client(const std::string& url)
        : ws(url, client::Milliseconds{5000}, &cancel),
          reader([this] {
            try {
              ws.run([this](std::string_view message) {
                json event = json::parse(message, nullptr, false);
                if (event.is_discarded()) return;
                {
                  std::lock_guard<std::mutex> lock(mu);
                  events.push_back(std::move(event));
                }
                cv.notify_all();
              });
            } catch (...) {
            }
          }) {}
    ~Client() {
      cancel.store(true, std::memory_order_relaxed);
      ws.close();
      if (reader.joinable()) reader.join();
    }
    void send(const json& event) { ws.send_text(event.dump()); }
    std::optional<json> next() {
      std::unique_lock<std::mutex> lock(mu);
      if (!cv.wait_for(lock, std::chrono::seconds(5),
                       [&] { return !events.empty(); })) {
        return std::nullopt;
      }
      json event = std::move(events.front());
      events.pop_front();
      lock.unlock();
      observed.push_back(event);
      return event;
    }
  };

  auto wait_event = [](Client& client, const std::string& type,
                       const std::function<bool(const json&)>& predicate =
                           [](const json&) { return true; }) {
    for (int i = 0; i < 128; ++i) {
      auto event = client.next();
      if (!event) return std::optional<json>{};
      if (event->value("type", "") == type && predicate(*event)) return event;
    }
    return std::optional<json>{};
  };

  const std::string ws_url =
      "ws://127.0.0.1:" + std::to_string(realtime.bound_port()) +
      "/v1/realtime?intent=transcription&model=qwen3-unified";
  std::string voiced(3840, '\0');
  for (int i = 0; i < 1920; ++i) {
    const auto sample = static_cast<int16_t>(
        6000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
    voiced[static_cast<size_t>(i) * 2] = static_cast<char>(sample & 0xff);
    voiced[static_cast<size_t>(i) * 2 + 1] =
        static_cast<char>((static_cast<uint16_t>(sample) >> 8) & 0xff);
  }
  const std::string quiet(4800, '\0');
  auto append = [](Client& client, const std::string& pcm) {
    client.send({{"type", "input_audio_buffer.append"},
                 {"audio", util::base64_encode(pcm)}});
  };
  auto configure = [&](Client& client) {
    client.send({{"type", "session.update"},
                 {"session",
                  {{"input_audio_format", "pcm16"},
                   {"max_new_tokens", 177},
                   {"turn_detection",
                    {{"type", "server_vad"}, {"silence_ms", 100}}},
                   {"audio_output",
                    {{"voice", "vivian"}, {"playback_ack", true}}}}}});
    auto updated = wait_event(client, "transcription_session.updated");
    check(updated.has_value() &&
              (*updated)["session"]["audio_output"]["playback_ack"] == true &&
              (*updated)["session"]["max_new_tokens"] == 177,
          "realtime playback acknowledgement mode was not negotiated");
  };
  auto start_turn = [&](Client& client, const std::string& transcript)
      -> std::optional<SubmitMessage> {
    append(client, voiced);
    append(client, quiet);
    auto asr = h.next_submit(h.asr_recv);
    check(asr.has_value(), "barge-in turn did not submit final ASR");
    if (asr) h.complete(asr->request_id, "asr", true, text_result(transcript));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "barge-in turn did not submit VLM");
    return vlm;
  };
  auto pcm_chunk = [](const std::string& bytes, int64_t index) {
    Value::Map chunk;
    chunk["audio"] = Value::bin(bytes);
    chunk["index"] = Value(index);
    chunk["sample_rate"] = Value(int64_t{24000});
    chunk["channels"] = Value(int64_t{1});
    chunk["format"] = Value("pcm16");
    return Value(std::move(chunk));
  };
  auto ack = [](Client& client, const std::string& response_id, size_t cursor) {
    client.send({{"type", "output_audio_buffer.playback_ack"},
                 {"response_id", response_id},
                 {"text_cursor", cursor}});
  };

  {
    Client a(ws_url);
    configure(a);

    // Partial TTS: the second sentence's audio carries the end of the first
    // sentence as its safe acknowledgement cursor. The generated suffix is
    // deliberately longer than anything the client acknowledged.
    auto first_vlm = start_turn(a, "first question");
    StagePayload first_payload;
    if (first_vlm) first_payload = StagePayload::from_value(first_vlm->data);
    check(prompt_roles(first_payload).size() == 1,
          "the first realtime prompt unexpectedly contained history");
    check(first_payload.request.params.count("max_new_tokens") == 1 &&
              first_payload.request.params.at("max_new_tokens").is_int() &&
              first_payload.request.params.at("max_new_tokens").as_int() == 177,
          "realtime VLM request did not forward session.update max_new_tokens");
    const std::string first_id = first_vlm ? first_vlm->request_id : "";
    const std::string answer =
        "First sentence. Second sentence. unplayed suffix";
    const std::string acknowledged = "First sentence.";
    h.stream(first_id, "vlm", text_chunk(answer, false));
    auto tts0 = h.next_submit(h.tts_recv);
    auto tts1 = h.next_submit(h.tts_recv);
    check(tts0.has_value() && tts1.has_value(),
          "partial TTS did not create the first two sentence legs");
    if (tts0) {
      h.stream(tts0->request_id, "tts",
               pcm_chunk(std::string("\x01\x00\x02\x00", 4), 0));
    }
    if (tts1) {
      h.stream(tts1->request_id, "tts",
               pcm_chunk(std::string("\x03\x00\x04\x00", 4), 0));
    }
    auto audio = wait_event(a, "audio.delta", [&](const json& event) {
      return event.value("response_id", "") == first_id &&
             event.value("text_cursor", size_t{0}) == acknowledged.size();
    });
    check(audio.has_value() &&
              audio->value("text_end_cursor", size_t{0}) >
                  acknowledged.size(),
          "audio.delta did not carry a conservative playback text cursor");
    ack(a, first_id, acknowledged.size());
    auto acked = wait_event(a, "response.playback_ack", [&](const json& event) {
      return event.value("response_id", "") == first_id &&
             event.value("text_cursor", size_t{0}) == acknowledged.size() &&
             !event.value("final", true);
    });
    check(acked.has_value(), "the server did not accept the playback cursor");

    append(a, voiced);  // barge-in while VLM and partial TTS are active
    auto cancelled = wait_event(a, "response.cancelled", [&](const json& event) {
      return event.value("response_id", "") == first_id;
    });
    check(cancelled.has_value() &&
              cancelled->value("acknowledged_text", "") == acknowledged &&
              cancelled->value("text_cursor", size_t{0}) == acknowledged.size() &&
              cancelled->value("history_recorded", false),
          "barge-in did not report exactly the acknowledged history prefix");
    const size_t after_cancel = a.observed.size();

    // Late VLM/TTS events and a late ack belong to the released response and
    // must not reach the next turn or change its acknowledged prefix.
    h.stream(first_id, "vlm", text_chunk("LATE UNPLAYED", false));
    if (tts1) {
      h.stream(tts1->request_id, "tts",
               pcm_chunk(std::string("\x05\x00\x06\x00", 4), 1));
    }
    h.complete(first_id, "vlm", false, Value{}, std::string("aborted"));
    if (tts0) h.complete(tts0->request_id, "tts", false, Value{}, "aborted");
    if (tts1) h.complete(tts1->request_id, "tts", false, Value{}, "aborted");
    ack(a, first_id, answer.size());

    append(a, quiet);
    auto second_asr = h.next_submit(h.asr_recv);
    check(second_asr.has_value(), "the turn after barge-in did not reach ASR");
    if (second_asr) {
      h.complete(second_asr->request_id, "asr", true, text_result("second question"));
    }
    auto second_vlm = h.next_submit(h.vlm_recv);
    check(second_vlm.has_value(), "the turn after barge-in did not reach VLM");
    StagePayload second_payload;
    if (second_vlm) second_payload = StagePayload::from_value(second_vlm->data);
    auto roles = prompt_roles(second_payload);
    check(roles.size() == 3 && roles[0].second == "first question" &&
              roles[1].second == acknowledged && roles[2].second == "second question",
          "the next VLM prompt did not preserve exactly the acknowledged prefix");
    check(std::none_of(roles.begin(), roles.end(), [](const auto& role) {
            return role.second.find("Second sentence") != std::string::npos ||
                   role.second.find("unplayed suffix") != std::string::npos ||
                   role.second.find("LATE UNPLAYED") != std::string::npos;
          }),
          "the next VLM prompt leaked unplayed or late assistant text");
    for (size_t i = after_cancel; i < a.observed.size(); ++i) {
      const json& event = a.observed[i];
      check(!(event.value("response_id", "") == first_id &&
              (event.value("type", "") == "audio.delta" ||
               event.value("type", "") == "response.text.delta" ||
               event.value("type", "") == "audio.done" ||
               event.value("type", "") == "response.completed")),
            "stale response audio or text arrived after response.cancelled");
    }

    // Barge-in before any VLM delta: retain the second user turn once, with an
    // empty assistant prefix rather than the whole or a fabricated answer.
    const std::string second_id = second_vlm ? second_vlm->request_id : "";
    append(a, voiced);
    auto second_cancel = wait_event(a, "response.cancelled", [&](const json& event) {
      return event.value("response_id", "") == second_id;
    });
    check(second_cancel.has_value() &&
              second_cancel->value("acknowledged_text", "nonempty").empty() &&
              second_cancel->value("history_recorded", false),
          "pre-VLM barge-in did not retain an empty assistant prefix");
    append(a, quiet);
    auto third_asr = h.next_submit(h.asr_recv);
    if (third_asr) {
      h.complete(third_asr->request_id, "asr", true, text_result("third question"));
    }
    auto third_vlm = h.next_submit(h.vlm_recv);
    check(third_vlm.has_value(), "the third turn did not reach VLM");
    StagePayload third_payload;
    if (third_vlm) third_payload = StagePayload::from_value(third_vlm->data);
    roles = prompt_roles(third_payload);
    check(roles.size() == 5 && roles[1].second == acknowledged &&
              roles[2].second == "second question" && roles[3].second.empty() &&
              roles[4].second == "third question",
          "repeated barge-in duplicated or reordered interrupted turns");

    // Complete the third response, then acknowledge its audio.done cursor.
    // This releases the retained terminal record and commits the full answer.
    const std::string third_id = third_vlm ? third_vlm->request_id : "";
    const std::string third_answer = "fully played answer";
    h.complete(third_id, "vlm", true, text_result(third_answer));
    auto third_tts = h.next_submit(h.tts_recv);
    check(third_tts.has_value(), "the completed response had no TTS tail");
    Value::Map extra;
    extra["streamed"] = Value(true);
    if (third_tts) {
      h.complete(third_tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav",
                                 audio::wav_from_pcm16(std::string(4, '\x01'), 24000),
                                 extra));
    }
    auto done = wait_event(a, "audio.done", [&](const json& event) {
      return event.value("response_id", "") == third_id;
    });
    check(done.has_value() &&
              done->value("text_cursor", size_t{0}) == third_answer.size(),
          "audio.done did not carry the final playback cursor");
    wait_until([&] { return engine.in_flight() == 0; },
               "generation stayed in flight after response.completed");
    ack(a, third_id, third_answer.size());
    auto final_ack = wait_event(a, "response.playback_ack", [&](const json& event) {
      return event.value("response_id", "") == third_id &&
             event.value("final", false);
    });
    check(final_ack.has_value(), "final playback acknowledgement did not finish");

    // A separate WebSocket/session must not see either interrupted turn or the
    // completed one, even though all requests share one UnifiedEngine store.
    Client b(ws_url);
    configure(b);
    auto other_vlm = start_turn(b, "other session question");
    StagePayload other_payload;
    if (other_vlm) other_payload = StagePayload::from_value(other_vlm->data);
    check(prompt_roles(other_payload).size() == 1,
          "realtime playback history leaked across WebSocket sessions");
    ack(b, third_id, third_answer.size());  // stale cross-session ack: ignored
  }
}


void run_realtime_early_warmup_wire_subtests(
    Harness& h, UnifiedEngine& engine, RealtimeApi& realtime) {
  struct WarmClient {
    std::atomic<bool> cancel{false};
    test_http::WebSocket ws;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<json> queue;
    std::vector<json> seen;
    std::thread reader;

    explicit WarmClient(const std::string& url)
        : ws(url, client::Milliseconds{5000}, &cancel),
          reader([this] {
            try {
              ws.run([this](std::string_view message) {
                json event = json::parse(message, nullptr, false);
                if (event.is_discarded()) return;
                {
                  std::lock_guard<std::mutex> lock(mu);
                  seen.push_back(event);
                  queue.push_back(std::move(event));
                }
                cv.notify_all();
              });
            } catch (...) {
            }
          }) {}
    ~WarmClient() {
      cancel.store(true, std::memory_order_relaxed);
      ws.close();
      if (reader.joinable()) reader.join();
    }
    void send(const json& event) { ws.send_text(event.dump()); }
    std::vector<json> snapshot() {
      std::lock_guard<std::mutex> lock(mu);
      return seen;
    }
    std::optional<json> wait_for(
        const std::string& type,
        const std::function<bool(const json&)>& predicate =
            [](const json&) { return true; },
        double timeout_s = 15.0) {
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(timeout_s));
      while (std::chrono::steady_clock::now() < deadline) {
        json event;
        {
          std::unique_lock<std::mutex> lock(mu);
          if (queue.empty()) {
            cv.wait_for(lock, std::chrono::milliseconds(20));
            continue;
          }
          event = std::move(queue.front());
          queue.pop_front();
        }
        if (event.value("type", "") == type && predicate(event)) return event;
      }
      return std::nullopt;
    }
    bool seen_response(const std::string& response_id,
                       const std::string& type) {
      std::lock_guard<std::mutex> lock(mu);
      return std::any_of(seen.begin(), seen.end(), [&](const json& event) {
        return event.value("response_id", "") == response_id &&
               event.value("type", "") == type;
      });
    }
  };

  const std::string ws_url =
      "ws://127.0.0.1:" + std::to_string(realtime.bound_port()) +
      "/v1/realtime?intent=transcription&model=qwen3-unified";
  const std::string cmd = "停一下，直接讲土星环。";
  const std::string revised = "停一下，直接讲木星环。";
  const std::string english = "换成英文讲。";
  const std::string answer = "土星环由冰粒组成。";
  const std::string revised_answer = "木星环由尘埃组成。";

  auto voiced_window = []() {
    // 6400 bytes = 200 ms of 16 kHz PCM16, exactly one preview window.
    std::string pcm(6400, '\0');
    for (int i = 0; i < 3200; ++i) {
      const auto sample = static_cast<int16_t>(
          6000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
      pcm[static_cast<size_t>(i) * 2] = static_cast<char>(sample & 0xff);
      pcm[static_cast<size_t>(i) * 2 + 1] =
          static_cast<char>((static_cast<uint16_t>(sample) >> 8) & 0xff);
    }
    return pcm;
  };
  std::string voiced_short(3840, '\0');
  {
    for (int i = 0; i < 1920; ++i) {
      const auto sample = static_cast<int16_t>(
          6000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
      voiced_short[static_cast<size_t>(i) * 2] =
          static_cast<char>(sample & 0xff);
      voiced_short[static_cast<size_t>(i) * 2 + 1] =
          static_cast<char>((static_cast<uint16_t>(sample) >> 8) & 0xff);
    }
  }
  const std::string quiet(4800, '\0');
  auto append = [](WarmClient& client, const std::string& pcm) {
    client.send({{"type", "input_audio_buffer.append"},
                 {"audio", util::base64_encode(pcm)}});
  };
  auto configure = [&](WarmClient& client) {
    client.send({{"type", "session.update"},
                 {"session",
                  {{"input_audio_format", "pcm16"},
                   {"turn_detection",
                    {{"type", "server_vad"}, {"silence_ms", 100}}},
                   {"audio_output",
                    {{"voice", "vivian"}, {"playback_ack", true}}}}}});
    auto updated = client.wait_for("transcription_session.updated");
    check(updated.has_value() &&
              (*updated)["session"]["audio_output"]["playback_ack"] == true,
          "warmup test: playback_ack session was not negotiated");
  };
  auto pcm_stream_chunk = [](const std::string& bytes) {
    Value::Map chunk;
    chunk["audio"] = Value::bin(bytes);
    chunk["index"] = Value(0);
    chunk["sample_rate"] = Value(int64_t{24000});
    chunk["channels"] = Value(int64_t{1});
    chunk["format"] = Value("pcm16");
    return Value(std::move(chunk));
  };
  auto ack_playback = [](WarmClient& client, const std::string& id,
                         size_t cursor) {
    client.send({{"type", "output_audio_buffer.playback_ack"},
                 {"response_id", id},
                 {"text_cursor", cursor}});
  };
  // Services one ordinary final ASR turn (short audio, no preview cycle) and
  // drives its VLM/TTS to a fully acknowledged completion. Returns the VLM
  // submit payload so the caller can assert the exact prompt history.
  auto complete_plain_turn = [&](WarmClient& client,
                                 const std::string& transcript,
                                 const std::string& reply)
      -> std::optional<StagePayload> {
    append(client, voiced_short);
    append(client, quiet);
    auto asr = h.next_submit(h.asr_recv);
    check(asr.has_value() &&
              asr->request_id.rfind("realtime-preview-", 0) != 0,
          "plain turn did not commit a final ASR");
    if (asr) h.complete(asr->request_id, "asr", true, text_result(transcript));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "plain turn did not submit VLM");
    if (!vlm) return std::nullopt;
    StagePayload payload = StagePayload::from_value(vlm->data);
    const std::string id = vlm->request_id;
    h.complete(vlm->request_id, "vlm", true, text_result(reply));
    auto tts = h.next_submit(h.tts_recv);
    check(tts.has_value(), "plain turn did not submit TTS");
    if (tts) {
      Value::Map extra;
      extra["streamed"] = Value(true);
      h.complete(tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav",
                                 audio::wav_from_pcm16(std::string(4, '\x01'), 24000),
                                 std::move(extra)));
    }
    auto done = client.wait_for("audio.done", [&](const json& event) {
      return event.value("response_id", "") == id;
    });
    check(done.has_value() &&
              done->value("text_cursor", size_t{0}) == reply.size(),
          "plain turn audio.done cursor mismatch");
    ack_playback(client, id, reply.size());
    auto final_ack = client.wait_for("response.playback_ack",
                                     [&](const json& event) {
                                       return event.value("response_id", "") == id &&
                                              event.value("final", false);
                                     });
    check(final_ack.has_value(), "plain turn final playback ack missing");
    return payload;
  };

  // Scenario A: two stable previews arm warmup; the provisional response runs
  // ahead of the final ASR but stays invisible until exact final confirmation.
  {
    WarmClient client(ws_url);
    configure(client);

    append(client, voiced_window());
    auto preview1 = h.next_submit(h.asr_recv);
    check(preview1.has_value() &&
              preview1->request_id.rfind("realtime-preview-", 0) == 0,
          "warmup scenario A: first audio window did not submit a preview");
    if (preview1) {
      h.complete(preview1->request_id, "asr", true, text_result(cmd));
    }
    auto segment1 = client.wait_for("transcription.segment",
                                    [](const json& event) {
                                      return !event.value("is_final", true);
                                    });
    check(segment1.has_value() && segment1->value("text", "") == cmd,
          "warmup scenario A: first stable preview text mismatch");

    append(client, voiced_window());
    auto preview2 = h.next_submit(h.asr_recv);
    check(preview2.has_value() &&
              preview2->request_id.rfind("realtime-preview-", 0) == 0 &&
              preview2->request_id != preview1->request_id,
          "warmup scenario A: second preview was not a distinct request");
    if (preview2) {
      h.complete(preview2->request_id, "asr", true, text_result(cmd));
    }
    auto segment2 = client.wait_for("transcription.segment",
                                     [](const json& event) {
                                       return !event.value("is_final", true);
                                     });
    check(segment2.has_value() && segment2->value("text", "") == cmd,
          "warmup scenario A: second stable preview text mismatch");

    auto warm_vlm = h.next_submit(h.vlm_recv);
    check(warm_vlm.has_value(),
          "two identical complete previews did not arm the warmup VLM");
    const std::string warm_id = warm_vlm ? warm_vlm->request_id : "";
    if (warm_vlm) {
      StagePayload payload = StagePayload::from_value(warm_vlm->data);
      auto roles = prompt_roles(payload);
      check(roles.size() == 1 && roles[0].second == cmd,
            "warmup VLM prompt must be the eligible command itself");
    }
    // The endpoint/final ASR must not exist yet: warmup overlaps the tail.
    check(h.no_submit(h.asr_recv),
          "final ASR was submitted before the endpoint while warmup was armed");

    // Run the provisional VLM/TTS ahead of final confirmation. Its frames must
    // be held server-side and never reach the client.
    h.stream(warm_id, "vlm", text_chunk(answer, false));
    auto warm_tts = h.next_submit(h.tts_recv);
    check(warm_tts.has_value(), "warmup VLM did not fan out a TTS leg");
    const std::string warm_tts_id = warm_tts ? warm_tts->request_id : "";
    if (warm_tts) {
      h.stream(warm_tts_id, "tts", pcm_stream_chunk(std::string("\x01\x00\x02\x00", 4)));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    check(!client.seen_response(warm_id, "audio.delta") &&
              !client.seen_response(warm_id, "response.text.delta"),
          "provisional warmup frames reached the client before final confirmation");

    // Endpoint commits the authoritative final ASR with the same command.
    append(client, quiet);
    auto final_asr = h.next_submit(h.asr_recv);
    check(final_asr.has_value() &&
              final_asr->request_id.rfind("realtime-preview-", 0) != 0,
          "warmup scenario A: endpoint did not commit the final ASR");
    if (final_asr) {
      h.complete(final_asr->request_id, "asr", true, text_result(cmd));
    }

    auto flushed_audio = client.wait_for(
        "audio.delta", [&](const json& event) {
          return event.value("response_id", "") == warm_id;
        });
    check(flushed_audio.has_value(),
          "confirmed warmup did not flush held audio after the final ASR");
    if (flushed_audio) {
      const std::string pcm = util::base64_decode(
          flushed_audio->at("audio").get<std::string>(), 1u << 20);
      check(pcm == std::string("\x01\x00\x02\x00", 4),
            "flushed warmup PCM bytes changed while held");
    }
    // Wire order: the final transcription events precede the warmup response.
    {
      const auto seen = client.snapshot();
      size_t completed_index = seen.size();
      size_t response_index = seen.size();
      for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i].value("type", "") == "transcription.completed" &&
            completed_index == seen.size()) {
          completed_index = i;
        }
        if (seen[i].value("response_id", "") == warm_id &&
            (seen[i].value("type", "") == "audio.delta" ||
             seen[i].value("type", "") == "response.text.delta") &&
            response_index == seen.size()) {
          response_index = i;
        }
      }
      check(completed_index < response_index,
            "warmup response frames were flushed before transcription.completed");
    }

    h.complete(warm_id, "vlm", true, text_result(answer));
    if (warm_tts) {
      Value::Map extra;
      extra["streamed"] = Value(true);
      h.complete(warm_tts_id, "tts", true,
                 artifact_result("audio", "audio/wav",
                                 audio::wav_from_pcm16(std::string(4, '\x01'), 24000),
                                 std::move(extra)));
    }
    auto audio_done = client.wait_for("audio.done", [&](const json& event) {
      return event.value("response_id", "") == warm_id;
    });
    check(audio_done.has_value() &&
              audio_done->value("text_cursor", size_t{0}) == answer.size(),
          "committed warmup audio.done cursor mismatch");
    ack_playback(client, warm_id, answer.size());
    auto warm_ack = client.wait_for("response.playback_ack",
                                    [&](const json& event) {
                                      return event.value("response_id", "") == warm_id &&
                                             event.value("final", false);
                                    });
    check(warm_ack.has_value(), "committed warmup final playback ack missing");

    // The next ordinary turn must see exactly the committed warmup turn in
    // session history: eligible command as user, full answer as assistant.
    auto english_payload = complete_plain_turn(client, english, "English Saturn answer");
    check(english_payload.has_value(),
          "post-warmup English turn VLM payload missing");
    if (english_payload) {
      auto roles = prompt_roles(*english_payload);
      check(roles.size() == 3 && roles[0].second == cmd &&
                roles[1].second == answer && roles[2].second == english,
            "committed warmup history was not exact in the next VLM prompt");
    }
    wait_until([&] { return engine.in_flight() == 0; },
               "warmup commit scenario left requests in flight");
  }

  // Scenario B: the authoritative final revises the command. The provisional
  // response is cancelled silently (no wire event for its id) and the ordinary
  // final path submits a fresh VLM with the revised text.
  {
    WarmClient client(ws_url);
    configure(client);

    append(client, voiced_window());
    auto preview1 = h.next_submit(h.asr_recv);
    check(preview1.has_value(), "warmup revision: preview 1 missing");
    if (preview1) h.complete(preview1->request_id, "asr", true, text_result(cmd));
    client.wait_for("transcription.segment",
                    [](const json& event) { return !event.value("is_final", true); });

    append(client, voiced_window());
    auto preview2 = h.next_submit(h.asr_recv);
    check(preview2.has_value(), "warmup revision: preview 2 missing");
    if (preview2) h.complete(preview2->request_id, "asr", true, text_result(cmd));
    client.wait_for("transcription.segment",
                    [](const json& event) { return !event.value("is_final", true); });

    auto warm_vlm = h.next_submit(h.vlm_recv);
    check(warm_vlm.has_value(), "warmup revision: provisional VLM missing");
    const std::string warm_id = warm_vlm ? warm_vlm->request_id : "";

    append(client, quiet);
    auto final_asr = h.next_submit(h.asr_recv);
    check(final_asr.has_value(), "warmup revision: final ASR missing");
    if (final_asr) {
      h.complete(final_asr->request_id, "asr", true, text_result(revised));
    }

    // The next VLM submit skips the abort frame for the discarded provisional.
    auto revised_vlm = h.next_submit(h.vlm_recv);
    check(revised_vlm.has_value(),
          "revision fallback did not submit the ordinary final VLM");
    const std::string revised_id = revised_vlm ? revised_vlm->request_id : "";
    if (revised_vlm) {
      StagePayload payload = StagePayload::from_value(revised_vlm->data);
      auto roles = prompt_roles(payload);
      check(!roles.empty() && roles.back().second == revised,
            "revision fallback VLM did not use the authoritative final text");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto seen = client.snapshot();
    check(std::none_of(seen.begin(), seen.end(), [&](const json& event) {
            return event.value("response_id", "") == warm_id;
          }),
          "discarded provisional warmup id reached the client");

    h.complete(revised_id, "vlm", true, text_result(revised_answer));
    auto revised_tts = h.next_submit(h.tts_recv);
    check(revised_tts.has_value(), "revision fallback TTS missing");
    if (revised_tts) {
      Value::Map extra;
      extra["streamed"] = Value(true);
      h.complete(revised_tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav",
                                 audio::wav_from_pcm16(std::string(4, '\x02'), 24000),
                                 std::move(extra)));
    }
    auto done = client.wait_for("audio.done", [&](const json& event) {
      return event.value("response_id", "") == revised_id;
    });
    check(done.has_value() &&
              done->value("text_cursor", size_t{0}) == revised_answer.size(),
          "revision fallback audio.done cursor mismatch");
    ack_playback(client, revised_id, revised_answer.size());
    auto final_ack = client.wait_for("response.playback_ack",
                                     [&](const json& event) {
                                       return event.value("response_id", "") == revised_id &&
                                              event.value("final", false);
                                     });
    check(final_ack.has_value(), "revision fallback final ack missing");
    wait_until([&] { return engine.in_flight() == 0; },
               "warmup revision scenario left requests in flight");
  }
}


void run_realtime_transport_validity_lifecycle_subtest(
    Harness& h, UnifiedEngine& engine, RealtimeApi& realtime) {
  std::atomic<bool> cancel{false};
  const std::string ws_url =
      "ws://127.0.0.1:" + std::to_string(realtime.bound_port()) +
      "/v1/realtime?intent=transcription&model=qwen3-unified";
  struct WireLog {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<json> events;
    size_t next = 0;
    bool done = false;
  };
  auto start_reader = [](test_http::WebSocket& ws, WireLog& log) {
    return std::thread([&] {
      ws.run([&](std::string_view message) {
        json event = json::parse(message, nullptr, false);
        if (event.is_discarded()) return;
        {
          std::lock_guard<std::mutex> lock(log.mu);
          log.events.push_back(std::move(event));
        }
        log.cv.notify_all();
      });
      {
        std::lock_guard<std::mutex> lock(log.mu);
        log.done = true;
      }
      log.cv.notify_all();
    });
  };
  auto wait_type = [](WireLog& log, const std::string& type,
                      double timeout_s = 5.0) -> std::optional<json> {
    std::unique_lock<std::mutex> lock(log.mu);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(timeout_s));
    while (true) {
      for (size_t i = log.next; i < log.events.size(); ++i) {
        if (log.events[i].value("type", "") != type) continue;
        json found = log.events[i];
        log.next = i + 1;
        return found;
      }
      if (log.done || log.cv.wait_until(lock, deadline) == std::cv_status::timeout) {
        return std::nullopt;
      }
    }
  };
  auto wait_done = [](WireLog& log, double timeout_s) {
    std::unique_lock<std::mutex> lock(log.mu);
    return log.cv.wait_for(lock, std::chrono::duration<double>(timeout_s),
                           [&] { return log.done; });
  };
  auto count_type = [](WireLog& log, const std::string& type) {
    std::lock_guard<std::mutex> lock(log.mu);
    return static_cast<size_t>(std::count_if(
        log.events.begin(), log.events.end(), [&](const json& event) {
          return event.value("type", "") == type;
        }));
  };

  std::string voiced(3840, '\0');
  for (int i = 0; i < 1920; ++i) {
    const auto sample = static_cast<int16_t>(
        6000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
    voiced[static_cast<size_t>(i) * 2] = static_cast<char>(sample & 0xff);
    voiced[static_cast<size_t>(i) * 2 + 1] =
        static_cast<char>((static_cast<uint16_t>(sample) >> 8) & 0xff);
  }
  const std::string quiet(4800, '\0');
  auto drive_turn = [&](test_http::WebSocket& ws) {
    ws.send_text(json{{"type", "session.update"},
                      {"session",
                       {{"input_audio_format", "pcm16"},
                        {"turn_detection",
                         {{"type", "server_vad"}, {"silence_ms", 100}}},
                        {"audio_output",
                         {{"voice", "vivian"}, {"playback_ack", true}}}}}}
                     .dump());
    ws.send_text(json{{"type", "input_audio_buffer.append"},
                      {"audio", util::base64_encode(voiced)}}
                     .dump());
    ws.send_text(json{{"type", "input_audio_buffer.append"},
                      {"audio", util::base64_encode(quiet)}}
                     .dump());
    while (auto request = h.next_submit(h.asr_recv)) {
      if (request->request_id.rfind("realtime-preview-", 0) == 0) {
        h.complete(request->request_id, "asr", true, text_result("he"));
        continue;
      }
      h.complete(request->request_id, "asr", true, text_result("hello"));
      break;
    }
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "transport-validity turn did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm", text_chunk("world", false));
      h.complete(vlm->request_id, "vlm", true, text_result("world"));
    }
    return h.next_submit(h.tts_recv);
  };
  auto pcm_chunk = [](const std::string& bytes, int64_t index) {
    Value::Map chunk;
    chunk["audio"] = Value::bin(bytes);
    chunk["index"] = Value(index);
    chunk["sample_rate"] = Value(int64_t{24000});
    chunk["channels"] = Value(int64_t{1});
    chunk["format"] = Value("pcm16");
    return Value(std::move(chunk));
  };

  // Active response work must survive beyond PING=1s / hangup=2s even when the
  // consumer intentionally sends no PONG. request_timeout_s remains 10s.
  test_http::WebSocket paused(ws_url, client::Milliseconds{120000}, &cancel);
  auto paused_tts = drive_turn(paused);
  std::this_thread::sleep_for(std::chrono::milliseconds(3200));
  check(engine.in_flight() == 1,
        "transport idle expiry released an active response before terminal");
  const std::string c0("\x01\x00\x02\x00", 4);
  const std::string c1("\x03\x00\x04\x00", 4);
  // One delayed long narration exceeds the 1,024-frame per-socket high-water
  // boundary. Backpressure must retain and later drain every event, not reset.
  constexpr size_t kDelayedAudioChunks = 1025;
  std::string delayed_pcm;
  if (paused_tts && engine.in_flight() != 0) {
    for (size_t index = 0; index < kDelayedAudioChunks; ++index) {
      std::string bytes(8192, static_cast<char>(index));
      const uint16_t first = static_cast<uint16_t>(index);
      const uint16_t second = static_cast<uint16_t>(index ^ 0x5a5a);
      bytes[0] = static_cast<char>(first & 0xff);
      bytes[1] = static_cast<char>(first >> 8);
      bytes[2] = static_cast<char>(second & 0xff);
      bytes[3] = static_cast<char>(second >> 8);
      delayed_pcm += bytes;
      h.stream(paused_tts->request_id, "tts", pcm_chunk(bytes, index));
    }
    Value::Map extra;
    extra["streamed"] = Value(true);
    h.complete(paused_tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16(delayed_pcm, 24000), extra));
  }
  WireLog paused_log;
  auto paused_reader = start_reader(paused, paused_log);
  auto completed = wait_type(paused_log, "response.completed", 60.0);
  check(completed.has_value(),
        "active response lost response.completed after delayed reads");
  if (completed) {
    check(completed->value("text_cursor", size_t{0}) == 5,
          "active response terminal carried the wrong final cursor");
    paused.send_text(json{{"type", "output_audio_buffer.playback_ack"},
                          {"response_id", completed->at("response_id")},
                          {"text_cursor", 5}}
                         .dump());
    auto final_ack = wait_type(paused_log, "response.playback_ack", 2.0);
    check(final_ack && final_ack->value("final", false) &&
              final_ack->value("text_cursor", size_t{0}) == 5,
          "active response did not finish with one final playback ACK");
    if (final_ack) {
      paused.send_text(json{{"type", "output_audio_buffer.playback_ack"},
                            {"response_id", completed->at("response_id")},
                            {"text_cursor", 5}}
                           .dump());
    }
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::string joined_pcm;
  std::string joined_text;
  size_t previous_cursor = 0;
  {
    std::lock_guard<std::mutex> lock(paused_log.mu);
    for (const json& event : paused_log.events) {
      const std::string type = event.value("type", "");
      if (type == "audio.delta") {
        joined_pcm += util::base64_decode(event.at("audio").get<std::string>(),
                                         1u << 20);
        const size_t cursor = event.value("text_cursor", size_t{0});
        check(cursor >= previous_cursor, "realtime PCM cursors decreased");
        previous_cursor = cursor;
      } else if (type == "response.text.delta") {
        joined_text += event.value("text", "");
      }
    }
  }
  if (joined_pcm != delayed_pcm || joined_text != "world") {
    std::cerr << "DIAG: transport reconstruction pcm_bytes=" << joined_pcm.size()
              << " expected_bytes=" << delayed_pcm.size()
              << " text=" << json(joined_text).dump() << "\n";
  }
  check(joined_pcm == delayed_pcm && joined_text == "world",
        "active response changed or lost native text/PCM after idle hold");
  check(count_type(paused_log, "audio.delta") == kDelayedAudioChunks,
        "delayed long narration did not drain all 1,025 public audio events");
  check(count_type(paused_log, "response.completed") == 1 &&
            count_type(paused_log, "response.failed") == 0 &&
            count_type(paused_log, "response.playback_ack") == 1,
        "active response emitted duplicate or failed terminal events");
  paused.close();
  paused_reader.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "active response stayed in flight after final ACK");

  // With no response activity, the unchanged 10s application deadline must
  // still win; the transport hold must not refresh response_deadline.
  test_http::WebSocket stalled(ws_url, client::Milliseconds{5000}, &cancel);
  auto stalled_tts = drive_turn(stalled);
  const auto stall_started = std::chrono::steady_clock::now();
  wait_until([&] { return engine.in_flight() == 0; },
             "stalled response did not leave flight at its application deadline");
  const double stall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - stall_started).count();
  check(stall_s >= 8.0 && stall_s <= 20.0,
        "transport lifecycle changed the 10s response-stall deadline");
  WireLog stalled_log;
  auto stalled_reader = start_reader(stalled, stalled_log);
  auto failed = wait_type(stalled_log, "response.failed", 2.0);
  check(failed && failed->value("error", "") == "spoken response timed out",
        "stalled response did not emit its application timeout terminal");
  if (stalled_tts) {
    h.complete(stalled_tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16(c0, 24000)));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  check(count_type(stalled_log, "response.completed") == 0 &&
            count_type(stalled_log, "audio.delta") == 0 &&
            count_type(stalled_log, "response.failed") == 1,
        "stalled response emitted stale audio or duplicate terminals");
  stalled.close();
  stalled_reader.join();

  // Once no request/response work is owned, ordinary idle expiry must return.
  test_http::WebSocket idle(ws_url, client::Milliseconds{5000}, &cancel);
  std::this_thread::sleep_for(std::chrono::milliseconds(3200));
  WireLog idle_log;
  auto idle_reader = start_reader(idle, idle_log);
  check(wait_done(idle_log, 5.0),
        "idle session remained open after active-work ownership ended");
  idle.close();
  idle_reader.join();
  check(count_type(idle_log, "response.completed") == 0 &&
            count_type(idle_log, "response.failed") == 0,
        "idle validity cleanup emitted a synthetic response terminal");
}


// ===========================================================================
// W130-1: unified duplex speaker voiceprint + 300 ms pre-roll
// ===========================================================================

std::vector<int16_t> w130_formant_samples(float f0,
                                         const std::array<float, 3>& formants,
                                         double duration_s, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const int count = static_cast<int>(16000.0 * duration_s);
  std::vector<int16_t> out(static_cast<std::size_t>(count));
  std::array<float, 64> phase{};
  for (float& p : phase) {
    p = (rng() % 1000) / 1000.0f * 6.2831853f;
  }
  for (int i = 0; i < count; ++i) {
    const float t = static_cast<float>(i) / 16000.0f;
    float sum = 0.0f;
    const int harmonics = std::min(70, static_cast<int>(8000.0f / f0));
    for (int h = 1; h <= harmonics; ++h) {
      const float freq = h * f0;
      float amp = 0.0f;
      const float bandwidth[3] = {80.0f, 100.0f, 130.0f};
      for (int j = 0; j < 3; ++j) {
        const float d = (freq - formants[static_cast<std::size_t>(j)]) /
                        bandwidth[j];
        amp += std::exp(-d * d);
      }
      amp /= static_cast<float>(h);
      sum += 0.9f * amp *
             std::sin(6.2831853f * freq * t +
                      phase[static_cast<std::size_t>(h % 64)]);
    }
    float envelope = 1.0f;
    const int attack = 400;
    const int release = 900;
    if (i < attack) envelope = static_cast<float>(i) / attack;
    if (i > count - release)
      envelope = static_cast<float>(count - i) / release;
    const float value = std::clamp(sum * envelope * 0.5f, -1.0f, 1.0f);
    out[static_cast<std::size_t>(i)] =
        static_cast<int16_t>(value * 30000.0f);
  }
  return out;
}

std::vector<int16_t> w130_noise_samples(double duration_s, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int count = static_cast<int>(16000.0 * duration_s);
  std::vector<int16_t> out(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] =
        static_cast<int16_t>(dist(rng) * 22000.0f);
  }
  return out;
}

std::string w130_pcm16_bytes(const std::vector<int16_t>& samples) {
  std::string bytes(samples.size() * 2, '\0');
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const auto value = static_cast<uint16_t>(samples[i]);
    bytes[i * 2] = static_cast<char>(value & 0xffu);
    bytes[i * 2 + 1] = static_cast<char>((value >> 8) & 0xffu);
  }
  return bytes;
}

void run_w130_speaker_verifier_unit_subtest() {
  using duplex::MfccSpeakerVerifier;
  const std::array<float, 3> male = {620.0f, 1120.0f, 2500.0f};
  const std::array<float, 3> female = {1000.0f, 1850.0f, 3200.0f};

  const std::vector<int16_t> male_enroll =
      w130_formant_samples(120.0f, male, 1.2, 101);
  const std::vector<int16_t> male_same =
      w130_formant_samples(120.0f, male, 1.1, 202);
  const std::vector<int16_t> female_other =
      w130_formant_samples(240.0f, female, 1.1, 404);
  const std::vector<int16_t> noise = w130_noise_samples(1.2, 77);

  MfccSpeakerVerifier verifier;
  check(verifier.enroll(male_enroll.data(), male_enroll.size(), 16000),
        "W130 male formant enrollment failed");
  check(verifier.enrolled(), "W130 enrolled flag was not set");

  const duplex::SpeakerMatch same =
      verifier.verify(male_same.data(), male_same.size(), 16000);
  const duplex::SpeakerMatch other =
      verifier.verify(female_other.data(), female_other.size(), 16000);
  const duplex::SpeakerMatch noise_match =
      verifier.verify(noise.data(), noise.size(), 16000);
  std::cout << "W130_SPEAKER same=" << same.score << " other=" << other.score
            << " noise=" << noise_match.score
            << " threshold=" << same.threshold << "\n";
  check(same.score > 0.90f, "W130 same-speaker score did not exceed 0.90");
  check(other.score < 0.65f,
        "W130 different-speaker score did not fall below 0.65");
  check(other.score < other.threshold && !other.accepted,
        "W130 different speaker was accepted");
  check(noise_match.score < noise_match.threshold && !noise_match.accepted,
        "W130 white noise was accepted as the enrolled speaker");

  const std::vector<int16_t> too_short =
      w130_formant_samples(120.0f, male, 0.2, 9);
  const std::vector<int16_t> silence(16000, 0);
  MfccSpeakerVerifier rejected;
  check(!rejected.enroll(too_short.data(), too_short.size(), 16000),
        "W130 sub-0.4 s enrollment was accepted");
  check(!rejected.enroll(silence.data(), silence.size(), 16000),
        "W130 silent enrollment was accepted");
  check(!rejected.enrolled(), "W130 failed enrollment reported enrolled");

  verifier.set_threshold(0.0f);
  check(verifier.threshold() >= 0.199f && verifier.threshold() <= 0.201f,
        "W130 threshold was not clamped to the lower bound");
  verifier.set_threshold(9.0f);
  check(verifier.threshold() >= 0.979f && verifier.threshold() <= 0.981f,
        "W130 threshold was not clamped to the upper bound");

  verifier.clear();
  check(!verifier.enrolled(), "W130 clear did not clear the voiceprint");
  const duplex::SpeakerMatch after_clear =
      verifier.verify(male_same.data(), male_same.size(), 16000);
  check(!after_clear.accepted, "W130 verify after clear was accepted");
}

struct W130WsClient {
  std::atomic<bool> cancel{false};
  test_http::WebSocket ws;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<json> queue;
  std::thread reader;

  explicit W130WsClient(const std::string& url)
      : ws(url, client::Milliseconds{5000}, &cancel),
        reader([this] {
          try {
            ws.run([this](std::string_view message) {
              json event = json::parse(message, nullptr, false);
              if (event.is_discarded()) return;
              {
                std::lock_guard<std::mutex> lock(mu);
                queue.push_back(std::move(event));
              }
              cv.notify_all();
            });
          } catch (...) {
          }
        }) {}
  ~W130WsClient() {
    cancel.store(true, std::memory_order_relaxed);
    ws.close();
    if (reader.joinable()) reader.join();
  }
  void send(const json& event) { ws.send_text(event.dump()); }
  std::optional<json> wait_for(
      const std::string& type,
      const std::function<bool(const json&)>& predicate =
          [](const json&) { return true; },
      double timeout_s = 8.0) {
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(timeout_s));
    std::unique_lock<std::mutex> lock(mu);
    while (std::chrono::steady_clock::now() < deadline) {
      if (queue.empty()) {
        cv.wait_for(lock, std::chrono::milliseconds(20));
        continue;
      }
      json event = std::move(queue.front());
      queue.pop_front();
      if (event.value("type", "") == type && predicate(event)) return event;
    }
    return std::nullopt;
  }
};

void run_w130_preroll_and_speaker_wire_subtest(Harness& h,
                                               RealtimeApi& realtime) {
  const std::string ws_url =
      "ws://127.0.0.1:" + std::to_string(realtime.bound_port()) +
      "/v1/realtime?intent=transcription&model=qwen3-unified";
  const std::array<float, 3> male = {620.0f, 1120.0f, 2500.0f};
  const std::array<float, 3> female = {1000.0f, 1850.0f, 3200.0f};
  const std::string quiet(4800, '\0');

  auto configure = [&](W130WsClient& client) {
    client.send(json{{"type", "session.update"},
                     {"session",
                      {{"input_audio_format", "pcm16"},
                       {"turn_detection",
                        {{"type", "server_vad"}, {"silence_ms", 100}}}}}});
    auto updated = client.wait_for("transcription_session.updated");
    check(updated.has_value(), "W130 session.update was not acknowledged");
  };
  auto send_pcm = [&](W130WsClient& client, const std::string& pcm) {
    client.send(json{{"type", "input_audio_buffer.append"},
                     {"audio", util::base64_encode(pcm)}});
  };
  auto drain_asr = [&] {
    for (int i = 0; i < 8; ++i) {
      if (h.no_submit(h.asr_recv)) break;
    }
  };

  // --- 300 ms pre-roll: a low-level 400 ms marker precedes the loud onset. ---
  {
    W130WsClient client(ws_url);
    configure(client);

    // 400 ms of a sub-VAD-floor deterministic marker (peak |sample| <= 24).
    std::vector<int16_t> marker(6400);
    const int16_t pattern[6] = {8, -8, 16, -16, 24, -24};
    for (std::size_t i = 0; i < marker.size(); ++i) {
      marker[i] = pattern[i % 6];
    }
    // 300 ms loud 440 Hz onset.
    std::vector<int16_t> tone(4800);
    for (int i = 0; i < 4800; ++i) {
      tone[i] = static_cast<int16_t>(
          6000.0 *
          std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0));
    }
    const std::string payload = w130_pcm16_bytes(marker) +
                                 w130_pcm16_bytes(tone) + quiet;
    send_pcm(client, payload);

    std::optional<SubmitMessage> final_request;
    while (auto request = h.next_submit(h.asr_recv)) {
      if (request->request_id.rfind("realtime-preview-", 0) == 0) {
        h.complete(request->request_id, "asr", true, text_result("he"));
        continue;
      }
      final_request = *request;
      break;
    }
    check(final_request.has_value(),
          "W130 pre-roll turn did not submit a final ASR request");
    if (final_request) {
      StagePayload asr_payload =
          StagePayload::from_value(final_request->data);
      const std::string got =
          asr_payload.request.inputs.find("audio")->as_bin();
      check(got.size() >= 2 && got.size() % 2 == 0,
            "W130 pre-roll ASR payload is not aligned PCM16");
      std::vector<int16_t> samples(got.size() / 2);
      std::memcpy(samples.data(), got.data(), got.size());
      std::size_t first_loud = samples.size();
      for (std::size_t i = 0; i < samples.size(); ++i) {
        if (std::abs(static_cast<int>(samples[i])) > 1000) {
          first_loud = i;
          break;
        }
      }
      // Onset is at sample 6400; the 300 ms window starts at sample 1760, so
      // roughly 4640 low marker samples must precede the loud tone.
      check(first_loud >= 4000,
            "W130 pre-roll did not retain audio before VAD onset");
      check(!samples.empty() &&
                std::abs(static_cast<int>(samples.front())) < 200,
            "W130 pre-roll slice did not start inside the pre-onset marker");
      h.complete(final_request->request_id, "asr", true,
                 text_result("preroll"));
    }
  }

  // --- Speaker enrollment lock: bystander rejected, owner accepted. ---
  {
    W130WsClient client(ws_url);
    configure(client);
    drain_asr();

    const std::string male_pcm =
        w130_pcm16_bytes(w130_formant_samples(120.0f, male, 1.2, 101));
    client.send(json{{"type", "input_audio_buffer.enroll_speaker"},
                     {"audio", util::base64_encode(male_pcm)},
                     {"threshold", 0.72}});
    auto enrolled = client.wait_for("speaker.enrolled");
    check(enrolled.has_value(), "W130 speaker.enrolled was not sent");
    if (enrolled) {
      const double threshold = enrolled->value("threshold", 0.0);
      check(threshold > 0.719 && threshold < 0.721,
            "W130 speaker.enrolled reported the wrong threshold");
    }

    // A distinct female bystander must be rejected with no ASR submission.
    const std::string female_pcm =
        w130_pcm16_bytes(w130_formant_samples(240.0f, female, 1.1, 404));
    send_pcm(client, female_pcm + quiet);
    auto rejected = client.wait_for("speaker.rejected");
    check(rejected.has_value(), "W130 bystander utterance was not rejected");
    if (rejected) {
      const double score = rejected->value("score", 1.0);
      const double threshold = rejected->value("threshold", 0.0);
      check(score < threshold,
            "W130 speaker.rejected score was not below threshold");
      check(threshold > 0.719 && threshold < 0.721,
            "W130 speaker.rejected carried the wrong threshold");
      check(rejected->value("segment_id", int64_t{-1}) >= 0,
            "W130 speaker.rejected missing segment_id");
    }
    check(h.no_submit(h.asr_recv),
          "W130 rejected bystander turn reached the ASR stage");

    // The enrolled owner passes and transcription.completed carries the score.
    const std::string owner_pcm =
        w130_pcm16_bytes(w130_formant_samples(120.0f, male, 1.0, 202));
    send_pcm(client, owner_pcm + quiet);
    std::optional<SubmitMessage> owner_asr;
    while (auto request = h.next_submit(h.asr_recv)) {
      if (request->request_id.rfind("realtime-preview-", 0) == 0) {
        h.complete(request->request_id, "asr", true, text_result("he"));
        continue;
      }
      owner_asr = *request;
      break;
    }
    check(owner_asr.has_value(),
          "W130 enrolled speaker did not submit ASR");
    if (owner_asr) {
      h.complete(owner_asr->request_id, "asr", true,
                 text_result("owner speaking"));
    }
    auto completed = client.wait_for("transcription.completed");
    check(completed.has_value(),
          "W130 enrolled speaker did not complete transcription");
    if (completed) {
      check(completed->contains("speaker_score"),
            "W130 transcription.completed omitted speaker_score");
      const double speaker_score = completed->value("speaker_score", 0.0);
      check(speaker_score >= 0.72,
            "W130 speaker_score was below the acceptance threshold");
    }

    // Clearing restores the default wire shape (no speaker_score field).
    client.send(json{{"type", "input_audio_buffer.enroll_speaker"},
                     {"audio", nullptr}});
    auto cleared = client.wait_for("speaker.cleared");
    check(cleared.has_value(), "W130 speaker.cleared was not sent");

    send_pcm(client, owner_pcm + quiet);
    auto post_asr = h.next_submit(h.asr_recv);
    check(post_asr.has_value(), "W130 post-clear turn did not submit ASR");
    if (post_asr) {
      h.complete(post_asr->request_id, "asr", true, text_result("again"));
    }
    auto post_completed = client.wait_for("transcription.completed");
    check(post_completed.has_value(),
          "W130 post-clear transcription did not complete");
    if (post_completed) {
      check(!post_completed->contains("speaker_score"),
            "W130 cleared session still emitted speaker_score");
    }
  }
  // A rejection inside one VAD batch must not invalidate later offsets or
  // close the socket; a follow-up owner turn on a fresh message still works.
  {
    W130WsClient client(ws_url);
    configure(client);
    drain_asr();
    const std::string male_pcm =
        w130_pcm16_bytes(w130_formant_samples(120.0f, male, 1.2, 101));
    client.send(json{{"type", "input_audio_buffer.enroll_speaker"},
                     {"audio", util::base64_encode(male_pcm)}});
    check(client.wait_for("speaker.enrolled").has_value(),
          "W130 batch recovery: enrollment failed");

    const std::string female_burst =
        w130_pcm16_bytes(w130_formant_samples(240.0f, female, 0.6, 404));
    const std::string male_burst =
        w130_pcm16_bytes(w130_formant_samples(120.0f, male, 0.6, 202));
    const std::string gap(3840, '\0');  // 120 ms, > 100 ms endpoint
    send_pcm(client, female_burst + gap + male_burst);
    check(client.wait_for("speaker.rejected").has_value(),
          "W130 batch recovery: first bystander turn not rejected");
    check(h.no_submit(h.asr_recv),
          "W130 batch recovery: rejected batch reached ASR");

    // A new message with the owner must recover cleanly and be accepted.
    send_pcm(client, male_burst + quiet);
    auto owner_asr = h.next_submit(h.asr_recv);
    check(owner_asr.has_value(),
          "W130 batch recovery: owner turn after reset did not submit ASR");
    if (owner_asr) {
      h.complete(owner_asr->request_id, "asr", true,
                 text_result("recovered owner"));
    }
    auto completed = client.wait_for("transcription.completed");
    check(completed.has_value() && completed->contains("speaker_score"),
          "W130 batch recovery: owner did not complete with a score");
  }

  // The legacy transcription.done path must honour the speaker lock too.
  {
    W130WsClient client(ws_url);
    client.send(json{{"type", "session.update"},
                     {"session",
                      {{"input_audio_format", "pcm16"},
                       {"turn_detection", nullptr}}}});
    check(client.wait_for("transcription_session.updated").has_value(),
          "W130 done-lock: session.update not acknowledged");
    drain_asr();
    const std::string male_pcm =
        w130_pcm16_bytes(w130_formant_samples(120.0f, male, 1.2, 101));
    client.send(json{{"type", "input_audio_buffer.enroll_speaker"},
                     {"audio", util::base64_encode(male_pcm)}});
    check(client.wait_for("speaker.enrolled").has_value(),
          "W130 done-lock: enrollment failed");
    const std::string female_pcm =
        w130_pcm16_bytes(w130_formant_samples(240.0f, female, 1.0, 404));
    send_pcm(client, female_pcm);
    client.send(json{{"type", "transcription.done"}});
    check(client.wait_for("speaker.rejected").has_value(),
          "W130 done-lock: bystander transcription.done was not rejected");
    check(h.no_submit(h.asr_recv),
          "W130 done-lock: rejected done turn reached ASR");
  }

  std::cout << "W130_DUPLEX_WIRE preroll=PASS speaker_lock=PASS clear=PASS\n";
}


void run_w169_sky_intent_and_tts_stripper_unit_subtest() {
  using namespace serve_detail;
  // 1. Visual understanding / VQA questions must NEVER be hijacked into action
  //    goals even when containing substrings like "type", "run", "open", "画", "改".
  check(!sky_looks_like_action_goal("What type of chart is this?"),
        "W169 VQA 'What type of chart is this?' misclassified as action goal");
  check(!sky_looks_like_action_goal("What is running on the left?"),
        "W169 VQA 'What is running' misclassified as action goal");
  check(!sky_looks_like_action_goal("What does the open dialog say?"),
        "W169 VQA 'open dialog' misclassified as action goal");
  check(!sky_looks_like_action_goal("Compare these two photos"),
        "W169 VQA 'Compare these two photos' misclassified as action goal");
  check(!sky_looks_like_action_goal("这幅画是谁画的？"),
        "W169 ZH VQA '这幅画是谁画的？' misclassified as action goal");
  check(!sky_looks_like_action_goal("为什么这个按钮是打开的？"),
        "W169 ZH VQA '打开的？' misclassified as action goal");
  check(!sky_looks_like_action_goal("这个界面怎么修改字体？"),
        "W169 ZH VQA '怎么修改字体？' misclassified as action goal");
  check(!sky_looks_like_action_goal("不要调用工具，打开看看这是什么"),
        "W169 explicit no-tools phrase ignored");

  // Genuine action imperatives remain action goals.
  check(sky_looks_like_action_goal("帮我打开浏览器并搜索天气"),
        "W169 ZH action goal missed");
  check(sky_looks_like_action_goal("Open Chrome and click Submit"),
        "W169 EN action goal missed");
  check(sky_looks_like_action_goal("Draw a red circle on the canvas"),
        "W169 EN draw action goal missed");
  check(sky_looks_like_action_goal("帮我打开设置好吗？"),
        "W169 polite imperative missed");

  // 2. Stop detection must NOT trigger on questions or compound nouns with "停".
  check(!sky_is_explicit_stop_command("这个停车场叫什么？"),
        "W169 '停车场' falsely triggered stop");
  check(!sky_is_explicit_stop_command("为什么视频暂停了？"),
        "W169 '暂停了？' falsely triggered stop");
  check(!sky_is_explicit_stop_command("这下可以了吗？"),
        "W169 '可以了吗？' falsely triggered stop");
  check(!sky_is_explicit_stop_command("不要停，继续"),
        "W169 negated stop falsely triggered stop");
  check(sky_is_explicit_stop_command("停下"), "W169 '停下' missed");
  check(sky_is_explicit_stop_command("停！"), "W169 '停！' missed");
  check(sky_is_explicit_stop_command("stop"), "W169 'stop' missed");
  check(sky_is_explicit_stop_command("好了"), "W169 '好了' missed");

  // 3. Mixed live Q&A during active tasks must NOT pivot or wipe task state.
  check(!sky_live_input_pivots_task("为什么不要点那个？"),
        "W169 live Q&A '为什么不要点那个？' falsely pivoted task");
  check(!sky_live_input_pivots_task("怎么改字体？"),
        "W169 live Q&A '怎么改字体？' falsely pivoted task");
  check(!sky_live_input_pivots_task("Who sent that message?"),
        "W169 EN live Q&A falsely pivoted task");
  check(sky_live_input_pivots_task("不要画了，帮我打开终端"),
        "W169 real ZH task pivot missed");
  check(sky_live_input_pivots_task("Switch to dark mode instead"),
        "W169 real EN task pivot missed");

  // 4. ServedModelProfile resolves consistently across model vs served_model_name.
  const auto ds_prof =
      resolve_served_model_profile("vlm", "deepseek-v41-native");
  check(ds_prof.is_deepseek_v41 && ds_prof.default_visual_budget_tokens == 131072 &&
            ds_prof.ctrl_socket_basename == "dsv41-ctrl",
        "W169 DeepSeek served_model_name profile mismatch");
  const auto ink_prof =
      resolve_served_model_profile("inkling2-native", "my-custom-alias");
  check(ink_prof.is_inkling2 && ink_prof.default_visual_budget_tokens == 24576 &&
            ink_prof.ctrl_socket_basename == "inkling2-ctrl",
        "W169 Inkling model profile mismatch");
  check(sky_same_action_limit("workspace", true) == 5 &&
            sky_same_action_limit("rts", true) == 3,
        "W169 sky_same_action_limit mismatch");

  // 5. SkyCmdTtsStripper strips <think>, <tool_call>, <sky_cmd>, and DSML
  //    even when delivered 1 byte at a time.
  const std::string raw =
      "<think>internal plan</think>Hello "
      "<｜DSML｜function_calls><｜DSML｜invoke name=\"click\"/></｜DSML｜function_calls>"
      "world <tool_call>{\"name\":\"click\"}</tool_call>"
      "<sky_cmd>click 10,20</sky_cmd>!";
  SkyCmdTtsStripper stripper;
  std::string spoken;
  for (char c : raw) {
    spoken += stripper.feed(std::string_view(&c, 1));
  }
  spoken += stripper.flush();
  const std::string msg = "W169 SkyCmdTtsStripper leaked markup into TTS: [" + spoken + "]";
  check(spoken == "Hello world !", msg.c_str());
  std::cout << "W169_SKY_INTENT_VQA_TTS_STRIPPER=PASS\n";
}

void run_w133_sky_computer_use_wire_subtest(Harness& h4, RealtimeApi& rt4);
void run_w155_tri_lane_reflex_subtest();

void test_realtime_spoken_audio_format_and_leg_error() {
  run_w169_sky_intent_and_tts_stripper_unit_subtest();
  run_w130_speaker_verifier_unit_subtest();
  Harness h("rtspoken");
  ApiConfig rt_config;
  rt_config.host = "127.0.0.1";
  rt_config.port = 0;
  rt_config.model = "qwen3-unified";
  rt_config.entry_stage = "asr";
  rt_config.request_timeout_s = 10.0;
  rt_config.realtime_validity_ping_s = 1;
  rt_config.realtime_validity_hangup_s = 2;
  UnifiedEngine engine(h.coordinator, realtime_history_config(h));
  RealtimeApi realtime(h.coordinator, rt_config);
  realtime.attach_unified(engine);
  engine.on_event = [&](const UnifiedEvent& event) {
    realtime.forward_event(event);
  };
  realtime.install_stream_sink();
  check(realtime.bind(), "realtime server did not bind");
  h.start_pump();
  std::thread rt_thread([&] { realtime.listen(); });

  run_realtime_spoken_audio_format_and_leg_error_subtest(h, engine, realtime);
  run_realtime_barge_in_playback_ack_wire_subtest(h, engine, realtime);
  run_realtime_early_warmup_wire_subtests(h, engine, realtime);
  run_realtime_transport_validity_lifecycle_subtest(h, engine, realtime);
  run_w130_preroll_and_speaker_wire_subtest(h, realtime);
  run_w133_sky_computer_use_wire_subtest(h, realtime);

  realtime.stop();
  rt_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "realtime wire tests ended with requests in flight");

  // W131: Fish ATD semantic turn-detection wire contract + realtime_system_prompt.
  {
    const std::string atd_ep =
        "ipc:///tmp/umminfer-w131-atd-test-" + std::to_string(::getpid());
    std::atomic<bool> atd_stop{false};
    std::atomic<int> atd_step_idx{0};
    // Scripted ATD token sequence across 6 chunks:
    //   0: <|user_turn_taken|>         -> opens turn 0
    //   1: <|user_turn_end|>           -> commits turn 0 -> ASR -> VLM(with system prompt)
    //   2: <|user_backchannel|>        -> MUST NOT interrupt active response
    //   3: <|background_third_party|>  -> MUST NOT interrupt active response
    //   4: <|user_turn_taken|>         -> real semantic barge-in -> response.cancelled
    //   5: <|user_turn_end|>           -> commits turn 1
    const std::vector<std::string> script = {
        "<|user_turn_taken|>",       "<|user_turn_end|>",
        "<|user_backchannel|>",      "<|background_third_party|>",
        "<|user_turn_taken|>",       "<|user_turn_end|>",
    };
    void* zctx = zmq_ctx_new();
    void* zrep = zmq_socket(zctx, ZMQ_REP);
    const int linger = 0;
    const int rcvtimeo = 50;
    zmq_setsockopt(zrep, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(zrep, ZMQ_RCVTIMEO, &rcvtimeo, sizeof(rcvtimeo));
    check(zmq_bind(zrep, atd_ep.c_str()) == 0, "W131 mock ATD bind failed");

    std::thread mock_atd([&] {
      while (!atd_stop.load(std::memory_order_acquire)) {
        zmq_msg_t msg;
        zmq_msg_init(&msg);
        if (zmq_msg_recv(&msg, zrep, 0) < 0) {
          zmq_msg_close(&msg);
          continue;
        }
        const std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                              zmq_msg_size(&msg));
        zmq_msg_close(&msg);
        const Value req = unpack(raw);
        const std::string op =
            req.is_map() && req.find("op") && req.find("op")->is_str()
                ? req.find("op")->as_str()
                : "";
        Value::Map out;
        out["ok"] = Value(true);
        if (op == "step") {
          const int idx = atd_step_idx.fetch_add(1, std::memory_order_relaxed);
          const std::string tok =
              idx < static_cast<int>(script.size())
                  ? script[idx]
                  : std::string("<|background_user_silent|>");
          out["decoded_token"] = Value(tok);
          out["raw_token"] = Value(tok);
          out["step_ms"] = Value(14.2);
        }
        const std::string enc = pack(Value(std::move(out)));
        zmq_send(zrep, enc.data(), enc.size(), 0);
      }
    });

    Harness h2("w131-atd");
    ApiConfig atd_cfg;
    atd_cfg.port = 0;
    atd_cfg.model = "omni";
    atd_cfg.entry_stage = "asr";
    atd_cfg.atd_endpoint = atd_ep;
    atd_cfg.realtime_system_prompt = "VOICE_SYSTEM_PROMPT_W131";
    UnifiedEngine eng2(h2.coordinator, realtime_history_config(h2));
    RealtimeApi rt2(h2.coordinator, atd_cfg);
    rt2.attach_unified(eng2);
    eng2.on_event = [&](const UnifiedEvent& ev) { rt2.forward_event(ev); };
    rt2.install_stream_sink();
    check(rt2.bind(), "W131 ATD realtime server did not bind");
    h2.start_pump();
    std::thread rt2_thread([&] { rt2.listen(); });

    const std::string ws_url2 =
        "ws://127.0.0.1:" + std::to_string(rt2.bound_port()) +
        "/v1/realtime?intent=transcription&model=omni";
    {
      W130WsClient client(ws_url2);
      client.send(json{{"type", "session.update"},
                       {"session",
                        {{"input_audio_format", "pcm16"},
                         {"turn_detection",
                          {{"type", "server_vad"}, {"silence_ms", 400}}},
                         {"audio_output",
                          {{"voice", "vivian"}, {"playback_ack", true}}}}}});
      auto updated = client.wait_for("transcription_session.updated");
      check(updated.has_value() &&
                (*updated)["session"]["turn_detection"].value("semantic_atd",
                                                              false) == true,
            "W131 session.updated did not report semantic_atd=true");

      // Chunk 0 (5360 samples = 10720 bytes): <|user_turn_taken|>
      // Chunk 1 (5120 samples = 10240 bytes): <|user_turn_end|>
      const std::string c0(10720, '\x01');
      const std::string c1(10240, '\x01');
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c0)}});
      check(client.wait_for("input_audio_buffer.speech_started").has_value(),
            "W131 ATD <|user_turn_taken|> did not emit speech_started");
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      check(client.wait_for("input_audio_buffer.speech_stopped").has_value(),
            "W131 ATD <|user_turn_end|> did not emit speech_stopped");

      // Complete final ASR (skip any previews) -> inspect VLM system prompt.
      std::optional<SubmitMessage> final_asr;
      while (auto req = h2.next_submit(h2.asr_recv)) {
        if (req->request_id.rfind("realtime-preview-", 0) == 0) {
          h2.complete(req->request_id, "asr", true, text_result("hi"));
          continue;
        }
        final_asr = *req;
        break;
      }
      check(final_asr.has_value(), "W131 ATD turn 0 did not submit ASR");
      if (final_asr) {
        h2.complete(final_asr->request_id, "asr", true, text_result("hello"));
      }
      auto vlm0 = h2.next_submit(h2.vlm_recv);
      check(vlm0.has_value(), "W131 ATD turn 0 did not submit VLM");
      if (vlm0) {
        StagePayload vp = StagePayload::from_value(vlm0->data);
        const Value* msgs = vp.request.inputs.find("messages");
        check(msgs != nullptr && msgs->is_array() && msgs->as_array().size() >= 2,
              "W131 VLM payload missing prepended system message");
        if (msgs && msgs->is_array() && msgs->as_array().size() >= 2) {
          auto msg_text = [](const Value& m) -> std::string {
            const Value* c = m.find("content");
            if (!c) return "";
            if (c->is_str()) return c->as_str();
            if (c->is_array() && !c->as_array().empty()) {
              const Value* t = c->as_array()[0].find("text");
              if (t && t->is_str()) return t->as_str();
            }
            return "";
          };
          const Value& m0 = msgs->as_array()[0];
          const Value& m1 = msgs->as_array()[1];
          check(m0.find("role")->as_str() == "system" &&
                    msg_text(m0) == "VOICE_SYSTEM_PROMPT_W131",
                "W131 realtime_system_prompt was not prepended verbatim");
          check(m1.find("role")->as_str() == "user" && msg_text(m1) == "hello",
                "W131 user turn did not follow system prompt");
        }
      }

      // Chunks 2 & 3 while VLM0 is active: <|user_backchannel|> and
      // <|background_third_party|> must NOT trigger response.cancelled.
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      wait_until([&] { return atd_step_idx.load() >= 4; },
                 "W131 mock ATD did not process backchannel + third-party chunks");
      check(!client.wait_for("response.cancelled", [](const json&) { return true; },
                             0.25)
                 .has_value(),
            "W131 backchannel or third-party voice falsely cancelled active response");

      // Chunk 4: <|user_turn_taken|> -> real semantic barge-in!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      auto cancelled = client.wait_for("response.cancelled");
      check(cancelled.has_value(),
            "W131 ATD <|user_turn_taken|> did not barge in active response");
      if (vlm0) h2.complete(vlm0->request_id, "vlm", false, Value{}, "aborted");
    }

    rt2.stop();
    rt2_thread.join();
    wait_until([&] { return eng2.in_flight() == 0; },
               "W131 ATD test ended with requests in flight");
    atd_stop.store(true, std::memory_order_release);
    mock_atd.join();
    zmq_close(zrep);
    zmq_ctx_term(zctx);
    std::cout << "W131_ATD_WIRE semantic_atd=PASS backchannel_no_barge=PASS "
                 "third_party_no_barge=PASS turn_taken_barge=PASS "
                 "system_prompt=PASS\n";
  }

  // W149.2: TRUE Full-Duplex Text-Only Sky ("完全不停、边做边听、无缝融入执行"):
  //   1. Non-destructive live steering during active Mac batch (speech_started
  //      with non_interrupting=true, NO computer.interrupted, live_input_queued,
  //      results accepted while listening, live_user_message injected into next VLM).
  //   2. Explicit voice stop ("停下来别画了") -> immediate computer.interrupted
  //      (reason="user_voice_stop") + "好的，已停下。", stale results dropped,
  //      and next fresh turn closes aborted tool call + preserves thinking channel.
  //   3. Stop button (computer.interrupt reason="stop_button") cancels BOTH VLM
  //      AND open voice turn/ASR so zero delayed turns launch on late turn_end.
  {
    const std::string ep =
        "ipc:///tmp/umminfer-w149-sky-barge-" + std::to_string(::getpid());
    std::atomic<bool> stop_flag{false};
    std::atomic<int> step_idx{0};
    std::atomic<bool> saw_playing_true{false};
    const std::vector<std::string> script = {
        // Scenario 1: live steering while executing ("顺便把帽子画大一点")
        "<|background_user_speak|>",
        "<|background_user_speak|>",
        "<|user_turn_end|>",
        // Scenario 2: explicit voice stop ("停下来别画了")
        "<|background_user_speak|>",
        "<|background_user_speak|>",
        "<|user_turn_end|>",
        // Scenario 3: stop_button while VLM + open voice/ASR are both active
        "<|background_user_speak|>",
        "<|background_user_speak|>",
        "<|user_turn_end|>",
    };
    void* zctx = zmq_ctx_new();
    void* zrep = zmq_socket(zctx, ZMQ_REP);
    const int linger = 0;
    const int rcvtimeo = 50;
    zmq_setsockopt(zrep, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(zrep, ZMQ_RCVTIMEO, &rcvtimeo, sizeof(rcvtimeo));
    check(zmq_bind(zrep, ep.c_str()) == 0, "W149.2 mock ATD bind failed");

    std::thread mock_atd([&] {
      while (!stop_flag.load(std::memory_order_acquire)) {
        zmq_msg_t msg;
        zmq_msg_init(&msg);
        if (zmq_msg_recv(&msg, zrep, 0) < 0) {
          zmq_msg_close(&msg);
          continue;
        }
        const std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                              zmq_msg_size(&msg));
        zmq_msg_close(&msg);
        const Value req = unpack(raw);
        const std::string op =
            req.is_map() && req.find("op") && req.find("op")->is_str()
                ? req.find("op")->as_str()
                : "";
        Value::Map out;
        out["ok"] = Value(true);
        if (op == "step") {
          if (req.find("playing") && req.find("playing")->is_bool() &&
              req.find("playing")->as_bool()) {
            saw_playing_true.store(true, std::memory_order_relaxed);
          }
          const int idx = step_idx.fetch_add(1, std::memory_order_relaxed);
          const std::string tok =
              idx < static_cast<int>(script.size())
                  ? script[idx]
                  : std::string("<|background_user_silent|>");
          out["decoded_token"] = Value(tok);
          out["raw_token"] = Value(tok);
          out["step_ms"] = Value(14.0);
        }
        const std::string enc = pack(Value(std::move(out)));
        zmq_send(zrep, enc.data(), enc.size(), 0);
      }
    });

    Harness hs("w149-sky-barge");
    ApiConfig scfg;
    scfg.port = 0;
    scfg.model = "omni";
    scfg.entry_stage = "asr";
    scfg.atd_endpoint = ep;
    UnifiedEngine engs(hs.coordinator, realtime_history_config(hs));
    RealtimeApi rts(hs.coordinator, scfg);
    rts.attach_unified(engs);
    engs.on_event = [&](const UnifiedEvent& ev) { rts.forward_event(ev); };
    rts.install_stream_sink();
    check(rts.bind(), "W149.2 Sky full-duplex server did not bind");
    hs.start_pump();
    std::thread rts_thread([&] { rts.listen(); });

    const std::string ws_url_s =
        "ws://127.0.0.1:" + std::to_string(rts.bound_port()) +
        "/v1/realtime?intent=transcription&model=omni";
    auto extract_last_user_text = [](const StagePayload& sp) -> std::string {
      const auto& msgs = sp.request.inputs.as_map().at("messages").as_array();
      const Value& last_c = msgs.back().as_map().at("content");
      std::string out;
      if (last_c.is_str()) {
        out = last_c.as_str();
      } else if (last_c.is_array()) {
        for (const auto& part : last_c.as_array()) {
          if (part.is_map() && part.find("text") != nullptr &&
              part.find("text")->is_str()) {
            out += part.find("text")->as_str();
          }
        }
      }
      return out;
    };
    {
      W130WsClient client(ws_url_s);
      client.send(json{
          {"type", "session.update"},
          {"session",
           {{"input_audio_format", "pcm16"},
            {"turn_detection", {{"type", "server_vad"}, {"silence_ms", 600}}},
            {"audio_output", nullptr},
            {"reasoning_effort", "low"},
            {"computer_use",
             {{"enabled", true},
              {"screen_width", 2560},
              {"screen_height", 1440},
              {"visual_budget_tokens", 16384}}}}}});
      check(client.wait_for("transcription_session.updated").has_value(),
            "W149.2 Sky session.update failed");

      // Trigger Sky drawing batch so server enters SkyAgentLoop::Phase::kWaitingTool
      // and sets has_unclosed_tool_call=true. Also verify reasoning_effort="low"
      // passes max_thinking_tokens=512 for Sky!
      client.send(json{{"type", "input_text"}, {"text", "画一只唐老鸭"}});
      auto vlm0 = hs.next_submit(hs.vlm_recv);
      check(vlm0.has_value(), "W149.2 Sky did not submit VLM");
      if (vlm0) {
        const StagePayload sp0 = StagePayload::from_value(vlm0->data);
        const auto st_it = sp0.request.params.find("stream_thinking");
        check(st_it != sp0.request.params.end() && st_it->second.is_int() &&
                  st_it->second.as_int() == 1,
              "W149.2 Sky turn did not set stream_thinking=1");
        const auto mt_it = sp0.request.params.find("max_thinking_tokens");
        check(mt_it != sp0.request.params.end() && mt_it->second.is_int() &&
                  mt_it->second.as_int() == 512,
              "W149.2 Sky reasoning_effort=low did not set max_thinking_tokens=512");
        check(sp0.request.params.find("visual_close_aborted_tool") ==
                  sp0.request.params.end(),
              "W149.2 initial Sky turn unexpectedly set visual_close_aborted_tool");
        hs.complete(vlm0->request_id, "vlm", true,
                    text_result("<sky_cmd>drag 100,100 -> 200,200</sky_cmd>"));
      }
      auto cmds_ev1 = client.wait_for("computer.commands");
      check(cmds_ev1.has_value(), "W149.2 Sky did not emit computer.commands");
      const std::string batch_id1 =
          cmds_ev1 ? cmds_ev1->value("batch_id", std::string("sky-1")) : "sky-1";
      check(client.wait_for("response.completed").has_value(),
            "W149.2 initial Sky draw turn did not emit response.completed");

      // --- Scenario 1: Non-destructive full-duplex live steering ---
      // Chunk 0 (1x <|background_user_speak|>) must NOT open speech or interrupt.
      const std::string c0(10720, '\x10');
      const std::string c1(10240, '\x10');
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c0)}});
      wait_until([&] { return step_idx.load() >= 1; },
                 "W149.2 mock ATD did not process chunk 0");
      check(!client.wait_for("computer.interrupted",
                             [](const json&) { return true; }, 0.15)
                 .has_value(),
            "W149.2 single 320ms noise chunk falsely interrupted Sky");

      // Chunk 1 (2nd <|background_user_speak|>) opens NON-INTERRUPTING speech!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      auto sp_started1 = client.wait_for("input_audio_buffer.speech_started");
      check(sp_started1.has_value() &&
                sp_started1->value("non_interrupting", false),
            "W149.2 full-duplex listen did not emit speech_started(non_interrupting=true)");
      check(!client.wait_for("computer.interrupted",
                             [](const json&) { return true; }, 0.15)
                 .has_value(),
            "W149.2 non-destructive live steering falsely emitted computer.interrupted");
      check(!saw_playing_true.load(),
            "W149.2 text-only Sky falsely reported playing=true to ATD");

      // Chunk 2 (<|user_turn_end|>) -> ASR returns "顺便把帽子画大一点" -> queued!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      std::optional<SubmitMessage> asr1;
      while (auto req = hs.next_submit(hs.asr_recv)) {
        if (req->request_id.rfind("realtime-preview-", 0) == 0) {
          hs.complete(req->request_id, "asr", true, text_result("顺便把帽子"));
          continue;
        }
        asr1 = *req;
        break;
      }
      check(asr1.has_value(), "W149.2 live steering turn did not submit final ASR");
      if (asr1) {
        hs.complete(asr1->request_id, "asr", true,
                    text_result("顺便把帽子画大一点"));
      }
      auto queued_ev = client.wait_for("computer.live_input_queued");
      check(queued_ev.has_value() &&
                queued_ev->value("text", "") == "顺便把帽子画大一点" &&
                queued_ev->value("queued", 0) == 1,
            "W149.2 live steering did not emit computer.live_input_queued");
      check(hs.no_submit(hs.vlm_recv),
            "W149.2 live steering interrupted waiting Mac batch prematurely");

      // Mac completes batch 1 -> handle_computer_results accepts cleanly and
      // injects "顺便把帽子画大一点" (`live_user_message`) into VERY NEXT VLM!
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", batch_id1},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      auto vlm1 = hs.next_submit(hs.vlm_recv);
      check(vlm1.has_value(),
            "W149.2 handle_computer_results after live steering did not launch VLM");
      if (vlm1) {
        const StagePayload sp1 = StagePayload::from_value(vlm1->data);
        const std::string obs1 = extract_last_user_text(sp1);
        check(obs1.find("live_user_message") != std::string::npos &&
                  obs1.find("顺便把帽子画大一点") != std::string::npos &&
                  obs1.find("Seamlessly incorporate") != std::string::npos,
              "W149.2 live_user_message was not injected into next VLM turn");
        hs.complete(vlm1->request_id, "vlm", true,
                    text_result("<sky_cmd>drag 200,200 -> 300,300</sky_cmd>"));
      }
      auto cmds_ev2 = client.wait_for("computer.commands");
      check(cmds_ev2.has_value(), "W149.2 steered VLM turn did not emit computer.commands");
      const std::string batch_id2 =
          cmds_ev2 ? cmds_ev2->value("batch_id", std::string("sky-2")) : "sky-2";
      check(client.wait_for("response.completed").has_value(),
            "W149.2 steered VLM turn did not complete");

      // --- Scenario 2: Explicit voice stop ("停下来别画了") while executing ---
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      auto sp_started2 = client.wait_for("input_audio_buffer.speech_started");
      check(sp_started2.has_value() &&
                sp_started2->value("non_interrupting", false),
            "W149.2 Scenario 2 did not emit non-interrupting speech_started");
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      std::optional<SubmitMessage> asr2;
      while (auto req = hs.next_submit(hs.asr_recv)) {
        if (req->request_id.rfind("realtime-preview-", 0) == 0) {
          hs.complete(req->request_id, "asr", true, text_result("停下"));
          continue;
        }
        asr2 = *req;
        break;
      }
      check(asr2.has_value(), "W149.2 explicit voice stop did not submit ASR");
      if (asr2) {
        hs.complete(asr2->request_id, "asr", true, text_result("停下来别画了"));
      }
      auto stop_intr = client.wait_for("computer.interrupted");
      check(stop_intr.has_value() &&
                stop_intr->value("reason", "") == "user_voice_stop",
            "W149.2 explicit voice stop did not emit computer.interrupted(user_voice_stop)");
      auto stop_ack = client.wait_for("response.text.delta");
      check(stop_ack.has_value() &&
                stop_ack->value("text", "") == "好的，已停下。",
            "W149.2 explicit voice stop missing clean confirmation text");
      check(client.wait_for("response.completed").has_value(),
            "W149.2 explicit voice stop missing response.completed");
      check(hs.no_submit(hs.vlm_recv),
            "W149.2 explicit voice stop unexpectedly launched a new VLM task");

      // Stale in-flight computer.command.results from aborted batch_id2 must be dropped!
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", batch_id2},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      check(hs.no_submit(hs.vlm_recv),
            "W149.2 stale computer.command.results launched a ghost step after voice stop");

      // Next fresh user turn closes aborted tool call cleanly + exercises thinking channel!
      client.send(json{{"type", "input_text"}, {"text", "现在画一只小猫"}});
      auto vlm2 = hs.next_submit(hs.vlm_recv);
      check(vlm2.has_value(), "W149.2 fresh turn after voice stop did not reach VLM");
      if (vlm2) {
        const StagePayload sp2 = StagePayload::from_value(vlm2->data);
        const auto cat_it = sp2.request.params.find("visual_close_aborted_tool");
        check(cat_it != sp2.request.params.end() && cat_it->second.is_bool() &&
                  cat_it->second.as_bool(),
              "W149.2 fresh turn after voice stop did not set visual_close_aborted_tool=true");
        Value::Map think_chunk;
        think_chunk["thinking"] = Value("先画小猫头部轮廓。");
        hs.stream(vlm2->request_id, "vlm", Value(std::move(think_chunk)));
        hs.stream(vlm2->request_id, "vlm", text_chunk("好的，开始画小猫。", false));
        hs.stream(vlm2->request_id, "vlm",
                  text_chunk("<sky_cmd>drag 10,10 -> 20,20</sky_cmd>", false));
        hs.complete(vlm2->request_id, "vlm", true,
                    text_result("好的，开始画小猫。<sky_cmd>drag 10,10 -> 20,20</sky_cmd>"));
      }
      auto think_ev = client.wait_for("response.thinking.delta");
      check(think_ev.has_value() &&
                think_ev->value("delta", "") == "先画小猫头部轮廓。" &&
                think_ev->value("text", "") == "先画小猫头部轮廓。",
            "W149.2 dedicated kVlmThinkingDelta did not stream response.thinking.delta");
      auto text_ev = client.wait_for("response.text.delta");
      check(text_ev.has_value() &&
                text_ev->value("text", "") == "好的，开始画小猫。" &&
                text_ev->value("text", "").find("先画小猫头部轮廓") == std::string::npos,
            "W149.2 response.text.delta missing prose or leaked thinking bytes");
      auto cmds_ev3 = client.wait_for("computer.commands");
      check(cmds_ev3.has_value(), "W149.2 fresh turn did not emit computer.commands");
      const std::string batch_id3 =
          cmds_ev3 ? cmds_ev3->value("batch_id", std::string("sky-3")) : "sky-3";
      check(client.wait_for("response.completed").has_value(),
            "W149.2 fresh turn after voice stop did not complete");

      // --- Scenario 3: Stop button cancels BOTH active VLM AND open voice/ASR ---
      // Trigger active VLM turn (`vlm3`) and leave it running.
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", batch_id3},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      auto vlm3 = hs.next_submit(hs.vlm_recv);
      check(vlm3.has_value(), "W149.2 Scenario 3 did not start active VLM");

      // While VLM is actively running, open a voice turn so speech_open=true + preview ASR runs.
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      auto sp_started3 = client.wait_for("input_audio_buffer.speech_started");
      check(sp_started3.has_value() &&
                sp_started3->value("non_interrupting", false),
            "W149.2 Scenario 3 did not open voice turn while VLM active");
      auto asr_prev = hs.next_submit(hs.asr_recv);
      check(asr_prev.has_value(),
            "W149.2 Scenario 3 did not have in-flight preview ASR");

      // Click Stop button -> MUST cancel BOTH VLM AND ASR + reset speech_open!
      client.send(json{{"type", "computer.interrupt"},
                       {"reason", "stop_button"}});
      auto vlm3_cancelled = client.wait_for("response.cancelled");
      check(vlm3_cancelled.has_value(),
            "W149.2 stop_button did not cancel active VLM");
      auto btn_intr = client.wait_for("computer.interrupted");
      check(btn_intr.has_value() &&
                btn_intr->value("reason", "") == "stop_button",
            "W149.2 stop_button did not emit computer.interrupted(stop_button)");

      // Late <|user_turn_end|> arriving 100ms after Stop MUST NOT launch ASR or VLM!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      wait_until([&] { return step_idx.load() >= 9; },
                 "W149.2 mock ATD did not process post-stop turn_end chunk");
      check(hs.no_submit(hs.asr_recv),
            "W149.2 post-stop <|user_turn_end|> falsely submitted delayed ASR");
      check(hs.no_submit(hs.vlm_recv),
            "W149.2 post-stop <|user_turn_end|> falsely launched delayed VLM turn");

      if (vlm3) hs.complete(vlm3->request_id, "vlm", false, Value{}, "aborted");
    }

    rts.stop();
    rts_thread.join();
    wait_until([&] { return engs.in_flight() == 0; },
               "W149.2 Sky full-duplex test ended with requests in flight");
    stop_flag.store(true, std::memory_order_release);
    mock_atd.join();
    zmq_close(zrep);
    zmq_ctx_term(zctx);
    std::cout << "W149_2_SKY_VOICE_BARGEIN_WIRE playing_honest=PASS "
                 "low_think_512=PASS full_duplex_live_steer=PASS "
                 "explicit_voice_stop=PASS stale_results_dropped=PASS "
                 "aborted_tool_closed=PASS thinking_delta_channel=PASS "
                 "stop_button_cancels_vlm_and_asr=PASS\n";
  }

  // W132: Audio Front-End wire contract (GTCRN clean_audio -> ASR, CAM++
  // neural speaker enrollment/verification, pre-barge-in bystander rejection).
  {
    const std::string af_ep =
        "ipc:///tmp/umminfer-w132-af-test-" + std::to_string(::getpid());
    std::atomic<bool> af_stop{false};
    std::atomic<int> af_step_idx{0};
    void* zctx = zmq_ctx_new();
    void* zrep = zmq_socket(zctx, ZMQ_REP);
    const int linger = 0;
    const int rcvtimeo = 50;
    zmq_setsockopt(zrep, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(zrep, ZMQ_RCVTIMEO, &rcvtimeo, sizeof(rcvtimeo));
    check(zmq_bind(zrep, af_ep.c_str()) == 0, "W132 mock AudioFront bind failed");

    std::thread mock_af([&] {
      while (!af_stop.load(std::memory_order_acquire)) {
        zmq_msg_t msg;
        zmq_msg_init(&msg);
        if (zmq_msg_recv(&msg, zrep, 0) < 0) {
          zmq_msg_close(&msg);
          continue;
        }
        const std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                              zmq_msg_size(&msg));
        zmq_msg_close(&msg);
        const Value req = unpack(raw);
        const std::string op =
            req.is_map() && req.find("op") && req.find("op")->is_str()
                ? req.find("op")->as_str()
                : "";
        Value::Map out;
        out["ok"] = Value(true);
        if (op == "health") {
          out["denoise"] = Value(true);
          out["neural_speaker"] = Value(true);
          out["speaker_default_threshold"] = Value(0.50);
        } else if (op == "enroll_speaker") {
          out["threshold"] = Value(0.50);
        } else if (op == "verify_speaker") {
          out["accepted"] = Value(true);
          out["score"] = Value(0.84);
          out["threshold"] = Value(0.50);
        } else if (op == "step") {
          const int idx = af_step_idx.fetch_add(1, std::memory_order_relaxed);
          const Value* audio_v = req.find("audio");
          const size_t nbytes =
              (audio_v && audio_v->is_bin()) ? audio_v->as_bin().size() : 10240;
          // Distinct byte marker 0x2A proves GTCRN clean_audio reached ASR.
          out["clean_audio"] = Value::bin(std::string(nbytes, '\x2A'));
          out["denoise_ms"] = Value(1.2);
          out["step_ms"] = Value(14.1);
          if (idx == 0) {
            out["decoded_token"] = Value("<|user_turn_taken|>");
            out["raw_token"] = Value("<|user_turn_taken|>");
          } else if (idx == 1) {
            out["decoded_token"] = Value("<|user_turn_end|>");
            out["raw_token"] = Value("<|user_turn_end|>");
          } else if (idx == 2) {
            // Bystander tries to barge in during active AI playback -> blocked!
            out["decoded_token"] = Value("<|user_turn_taken|>");
            out["raw_token"] = Value("<|user_turn_taken|>");
            out["barge_in_rejected"] = Value(true);
            out["speaker_score"] = Value(0.21);
            out["speaker_threshold"] = Value(0.50);
          } else if (idx == 3) {
            // Enrolled owner barges in -> allowed!
            out["decoded_token"] = Value("<|user_turn_taken|>");
            out["raw_token"] = Value("<|user_turn_taken|>");
            out["speaker_score"] = Value(0.86);
            out["speaker_threshold"] = Value(0.50);
          } else {
            out["decoded_token"] = Value("<|background_user_silent|>");
            out["raw_token"] = Value("<|background_user_silent|>");
          }
        }
        const std::string enc = pack(Value(std::move(out)));
        zmq_send(zrep, enc.data(), enc.size(), 0);
      }
    });

    Harness h3("w132-af");
    ApiConfig af_cfg;
    af_cfg.port = 0;
    af_cfg.model = "omni";
    af_cfg.entry_stage = "asr";
    af_cfg.atd_endpoint = af_ep;
    UnifiedEngine eng3(h3.coordinator, realtime_history_config(h3));
    RealtimeApi rt3(h3.coordinator, af_cfg);
    rt3.attach_unified(eng3);
    eng3.on_event = [&](const UnifiedEvent& ev) { rt3.forward_event(ev); };
    rt3.install_stream_sink();
    check(rt3.bind(), "W132 AudioFront realtime server did not bind");
    h3.start_pump();
    std::thread rt3_thread([&] { rt3.listen(); });

    // Opt into GTCRN-to-ASR forwarding for this contract test (default off for
    // FireRedASR2-LLM to avoid smearing quiet consonants on clean mic input).
    struct ScopedGtcrnEnv {
      ScopedGtcrnEnv() { setenv("UMM_ASR_USE_GTCRN", "1", 1); }
      ~ScopedGtcrnEnv() { unsetenv("UMM_ASR_USE_GTCRN"); }
    } scoped_gtcrn;
    const std::string ws_url3 =
        "ws://127.0.0.1:" + std::to_string(rt3.bound_port()) +
        "/v1/realtime?intent=transcription&model=omni";
    {
      W130WsClient client(ws_url3);
      client.send(json{{"type", "session.update"},
                       {"session",
                        {{"input_audio_format", "pcm16"},
                         {"turn_detection",
                          {{"type", "server_vad"}, {"silence_ms", 400}}},
                         {"audio_output",
                          {{"voice", "vivian"}, {"playback_ack", true}}}}}});
      auto updated = client.wait_for("transcription_session.updated");
      check(updated.has_value() &&
                (*updated)["session"]["audio_front"].value("denoise", false) ==
                    true &&
                (*updated)["session"]["audio_front"].value("neural_speaker",
                                                           false) == true,
            "W132 session.updated missing audio_front capabilities");

      // Enroll neural speaker (omit threshold -> server applies CAM++ 0.50).
      client.send(json{{"type", "input_audio_buffer.enroll_speaker"},
                       {"audio", util::base64_encode(std::string(16000, '\x11'))}});
      auto enrolled = client.wait_for("speaker.enrolled");
      check(enrolled.has_value() &&
                enrolled->value("backend", "") == "campplus" &&
                std::abs(enrolled->value("threshold", 0.0) - 0.50) < 1e-3,
            "W132 neural speaker enrollment did not report campplus 0.50");

      // Turn 0: send raw bytes filled with 0x01; verify ASR receives 0x2A clean_audio!
      const std::string c0(10720, '\x01');
      const std::string c1(10240, '\x01');
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c0)}});
      check(client.wait_for("input_audio_buffer.speech_started").has_value(),
            "W132 turn 0 speech_started missing");
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      check(client.wait_for("input_audio_buffer.speech_stopped").has_value(),
            "W132 turn 0 speech_stopped missing");

      auto asr0 = h3.next_submit(h3.asr_recv);
      check(asr0.has_value(), "W132 turn 0 did not submit ASR");
      if (asr0) {
        StagePayload ap = StagePayload::from_value(asr0->data);
        const std::string got = ap.request.inputs.find("audio")->as_bin();
        check(!got.empty() && got[0] == '\x2A' && got.back() == '\x2A',
              "W132 ASR did not receive GTCRN-denoised clean_audio");
        h3.complete(asr0->request_id, "asr", true, text_result("denoised hi"));
      }
      auto vlm0 = h3.next_submit(h3.vlm_recv);
      check(vlm0.has_value(), "W132 turn 0 did not start VLM");

      // Chunk 2: bystander tries to barge in while VLM0 is active -> rejected!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      auto rej = client.wait_for("speaker.rejected");
      check(rej.has_value() && rej->value("reason", "") == "barge_in_blocked",
            "W132 bystander barge-in did not emit speaker.rejected(barge_in_blocked)");
      check(!client.wait_for("response.cancelled", [](const json&) { return true; },
                             0.25)
                 .has_value(),
            "W132 blocked bystander barge-in still cancelled active response");

      // Chunk 3: enrolled owner barges in -> cancels VLM0 cleanly!
      client.send(json{{"type", "input_audio_buffer.append"},
                       {"audio", util::base64_encode(c1)}});
      check(client.wait_for("response.cancelled").has_value(),
            "W132 enrolled owner barge-in did not cancel active response");
      if (vlm0) h3.complete(vlm0->request_id, "vlm", false, Value{}, "aborted");
    }

    rt3.stop();
    rt3_thread.join();
    wait_until([&] { return eng3.in_flight() == 0; },
               "W132 AudioFront test ended with requests in flight");
    af_stop.store(true, std::memory_order_release);
    mock_af.join();
    zmq_close(zrep);
    zmq_ctx_term(zctx);
    std::cout << "W132_AUDIO_FRONT_WIRE denoise_to_asr=PASS campplus_enroll=PASS "
                 "pre_barge_in_block=PASS owner_barge_in=PASS\n";
  }
}

void run_w133_sky_computer_use_wire_subtest(Harness& h4, RealtimeApi& rt4) {
  // --- Wave 133: Sky Computer-Use + PR #1 `visual_shared` streaming wire ---
  // Verifies: (1) SkyTagStreamFilter splits <sky_cmd> cleanly across 2-byte
  // chunks without leaking tags; (2) Guardian safety classifies password/rm -rf;
  // (3) text-only computer_use /v1/realtime session (audio_output=null skips
  // TTS even when TTS is configured!) ingests live screen frames into
  // visual_shared KV, executes typed prompts, emits typed computer.commands,
  // enforces Guardian hold/allow, and handles human-priority computer.interrupt.
  {
    serve_detail::SkyTagStreamFilter f;
    const std::string sample =
        "正在点击运行。<sky_cmd>\nmove 640,360 balanced\nclick 640,360\n"
        "annotate circle 640,360,28 Run\ndone 已点击\n</sky_cmd>完成！";
    std::string vis;
    for (size_t i = 0; i < sample.size(); i += 2) {
      vis += f.feed(std::string_view(sample).substr(
          i, std::min<size_t>(2, sample.size() - i)));
    }
    vis += f.finish();
    check(vis == "正在点击运行。完成！",
          "W133 SkyTagStreamFilter leaked tag or dropped prose");
    check(f.commands().size() == 4 && f.has_done_command(),
          "W133 SkyTagStreamFilter parsed unexpected command count");
    check(f.commands()[0].kind == serve_detail::SkyCommandKind::kMove &&
              f.commands()[0].x == 640.0 && f.commands()[0].y == 360.0,
          "W133 move command parse mismatch");
    check(f.commands()[2].kind == serve_detail::SkyCommandKind::kAnnotate &&
              f.commands()[2].shape == "circle" && f.commands()[2].label == "Run",
          "W133 annotate circle parse mismatch");

    // Wave 141: Native Inkling-2-Mini JSON tool calls (`draw_strokes`,
    // `type_text` with `press_enter`), tolerant DSL syntax (`click(640, 360)`,
    // Chinese comma, bullets), and `<sky_cmd_error>` self-repair tracking.
    {
      std::vector<serve_detail::SkyCommand> jcmds;
      std::string jerr;
      check(serve_detail::parse_sky_tool_call_json(
                "draw_strokes",
                R"({"name":"draw_strokes","args":{"strokes":[[[400,300],[600,300],[600,500]]]}})",
                jcmds, jerr) &&
                jcmds.size() == 2 &&
                jcmds[0].kind == serve_detail::SkyCommandKind::kDrag &&
                jcmds[1].x2 == 600.0 && jcmds[1].y2 == 500.0,
            "W141 native draw_strokes JSON tool parse failed");
      jcmds.clear();
      check(serve_detail::parse_sky_tool_call_json(
                "fill_fields",
                R"({"name":"fill_fields","args":{"fields":[{"x":390,"y":154,"text":"张明"},{"x":390,"y":238,"text":"北京"}]}})",
                jcmds, jerr) &&
                jcmds.size() == 4 &&
                jcmds[0].kind == serve_detail::SkyCommandKind::kClick &&
                jcmds[1].kind == serve_detail::SkyCommandKind::kType &&
                jcmds[1].text == "张明" &&
                jcmds[3].text == "北京",
            "W141 native fill_fields JSON tool parse failed");
      jcmds.clear();
      check(serve_detail::parse_sky_tool_call_json(
                "type_text",
                R"({"name":"type_text","args":{"text":"excalidraw","press_enter":true}})",
                jcmds, jerr) &&
                jcmds.size() == 2 &&
                jcmds[0].kind == serve_detail::SkyCommandKind::kType &&
                jcmds[1].kind == serve_detail::SkyCommandKind::kPress &&
                jcmds[1].text == "return",
            "W141 native type_text+press_enter JSON tool parse failed");
      serve_detail::SkyCommand tol_cmd;
      check(serve_detail::parse_sky_command_line("- click(640，360)", tol_cmd) &&
                tol_cmd.kind == serve_detail::SkyCommandKind::kClick &&
                tol_cmd.x == 640.0 && tol_cmd.y == 360.0,
            "W141 tolerant click(x,y) parse failed");
      serve_detail::SkyTagStreamFilter ef;
      const std::string evis =
          ef.feed("尝试调用。<sky_cmd_error>unknown tool</sky_cmd_error>") +
          ef.finish();
      check(evis == "尝试调用。" && ef.parse_errors().size() == 1,
            "W141 SkyTagStreamFilter failed to capture <sky_cmd_error>");
      const std::string specs = serve_detail::sky_native_tool_specs_json();
      check(!specs.empty() && specs.find("fetch_url") != std::string::npos &&
                specs.find("reselect_key") != std::string::npos,
            "W142 sky_native_tool_specs_json missing fetch_url or reselect_key");
      jcmds.clear();
      // Multi-stroke draw_strokes with clear_first=true + reselect_key='7' and 20 segments (> legacy 16 cap)
      std::string big_stroke = R"({"name":"draw_strokes","args":{"clear_first":true,"focus_point":[640,360],"reselect_key":"7","strokes":[[)";
      for (int k = 0; k <= 12; ++k) {
        if (k > 0) big_stroke += ",";
        big_stroke += "[" + std::to_string(400 + k * 20) + ",300]";
      }
      big_stroke += "],[";
      for (int k = 0; k <= 8; ++k) {
        if (k > 0) big_stroke += ",";
        big_stroke += "[520," + std::to_string(300 + k * 25) + "]";
      }
      big_stroke += "]]}}";
      check(serve_detail::parse_sky_tool_call_json("draw_strokes", big_stroke,
                                                   jcmds, jerr) &&
                jcmds.size() == 25 &&  // click + cmd+a + delete + 2 press('7') + 12 + 8 drags
                jcmds[0].kind == serve_detail::SkyCommandKind::kClick &&
                jcmds[1].kind == serve_detail::SkyCommandKind::kHotkey &&
                jcmds[2].kind == serve_detail::SkyCommandKind::kPress &&
                jcmds[3].kind == serve_detail::SkyCommandKind::kPress &&
                jcmds[3].text == "7" &&
                jcmds[16].kind == serve_detail::SkyCommandKind::kPress &&
                jcmds[16].text == "7",
            "W142 draw_strokes clear_first + reselect_key + 64-segment cap failed");
      const std::string sys_p =
          serve_detail::default_sky_system_prompt(2560, 1440, false);
      check(sys_p.find("25%=640") != std::string::npos &&
                sys_p.find("screen_changed=false") != std::string::npos &&
                sys_p.find("reselect_key='7'") != std::string::npos &&
                sys_p.find("raw UTF-8") != std::string::npos &&
                sys_p.find("click(element_id=N)") != std::string::npos &&
                sys_p.find("LAST(x,y)") != std::string::npos,
            "W142 enhanced English Sky skill/scale/SoM system prompt missing key directives");

      // Set-of-Mark AX hitbox parsing & `element_id` resolution:
      const auto som_map = serve_detail::parse_ax_element_coords(
          "[1] Chk \"选择\" (1232,150); [2] Chk \"椭圆\" (1358,150); [3] Pop \"描边\" (426,239)");
      check(som_map.size() == 3 && som_map.at(1).first == 1232 &&
                som_map.at(2).first == 1358 && som_map.at(2).second == 150 &&
                som_map.at(3).first == 426 && som_map.at(3).second == 239,
            "W143 parse_ax_element_coords failed to parse numbered SoM AX entries");
      jcmds.clear();
      check(serve_detail::parse_sky_tool_call_json(
                "click", R"({"name":"click","args":{"element_id":2}})", jcmds, jerr) &&
                jcmds.size() == 1 && jcmds[0].element_id == 2 && !jcmds[0].has_coords,
            "W143 click(element_id=2) parse failed");
      std::vector<std::string> res_errs;
      serve_detail::resolve_sky_command_element_ids(jcmds, som_map, &res_errs);
      check(res_errs.empty() && jcmds.size() == 1 && jcmds[0].has_coords &&
                jcmds[0].x == 1358 && jcmds[0].y == 150 &&
                jcmds[0].raw == "click 1358,150",
            "W143 click(element_id=2) failed to resolve to exact (1358,150)");
      jcmds.clear();
      check(serve_detail::parse_sky_tool_call_json(
                "fill_fields",
                R"({"name":"fill_fields","args":{"fields":[{"element_id":"[3]","text":"桃子","press_enter":true}]}})",
                jcmds, jerr) &&
                jcmds.size() == 3,
            "W143 fill_fields with element_id parse failed");
      serve_detail::resolve_sky_command_element_ids(jcmds, som_map, &res_errs);
      check(res_errs.empty() && jcmds.size() == 3 && jcmds[0].has_coords &&
                jcmds[0].x == 426 && jcmds[0].y == 239 &&
                jcmds[1].text == "桃子",
            "W143 fill_fields element_id resolution failed");
      jcmds.clear();
      check(serve_detail::parse_sky_tool_call_json(
                "click", R"({"name":"click","args":{"element_id":99}})", jcmds, jerr),
            "W143 invalid element_id parse failed");
      serve_detail::resolve_sky_command_element_ids(jcmds, som_map, &res_errs);
      check(jcmds.empty() && !res_errs.empty() &&
                res_errs[0].find("unknown element_id=99") != std::string::npos,
            "W143 unknown element_id must drop batch cleanly and report error");

      // DeepSeek-V4.1-Flash-1214 parallel DSML tool calls + <think> stripping
      // + native <｜ref｜>/<｜point｜>/<｜box｜>/<｜polygon｜> grounding tags.
      {
        serve_detail::SkyTagStreamFilter dsml_f;
        const std::string dsml_stream =
            "<think>先检查两个价格再点击运行按钮。</think>"
            "我来并行查询并点击运行。\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"web_search\">\n"
            "<｜DSML｜ parameter name=\"query\" string=\"true\">桃子 价格</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"desktop::click\">\n"
            "<｜DSML｜ parameter name=\"element_id\" string=\"false\">2</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"type_text\">\n"
            "<｜DSML｜ parameter name=\"text\" string=\"true\">hello 世界</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"press_enter\" string=\"false\">true</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"draw_strokes\">\n"
            "<｜DSML｜ parameter name=\"reselect_key\" string=\"true\">7</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"strokes\" string=\"false\">[[[400,300],[600,300],[600,500]]]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>";
        std::string dsml_vis;
        // Feed 2 bytes at a time to stress-test multi-byte UTF-8 partial tag holdback.
        for (size_t i = 0; i < dsml_stream.size(); i += 2) {
          dsml_vis += dsml_f.feed(std::string_view(dsml_stream).substr(
              i, std::min<size_t>(2, dsml_stream.size() - i)));
        }
        dsml_vis += dsml_f.finish();
        check(dsml_vis == "我来并行查询并点击运行。\n\n",
              "DSV41 DSML filter leaked <think> or DSML bytes into visible prose");
        check(dsml_f.thinking() == "先检查两个价格再点击运行按钮。",
              "DSV41 DSML filter did not capture <think> reasoning content");
        check(dsml_f.parse_errors().empty(),
              "DSV41 valid parallel DSML calls produced unexpected parse errors");
        // Expected commands: web_search (1) + click(element_id=2) (1) +
        // type_text+press_enter (2) + draw_strokes(press '7' + 2 drags) (3) = 7.
        check(dsml_f.commands().size() == 7 &&
                  dsml_f.commands()[0].kind == serve_detail::SkyCommandKind::kWebSearch &&
                  dsml_f.commands()[0].text == "桃子 价格" &&
                  dsml_f.commands()[1].kind == serve_detail::SkyCommandKind::kClick &&
                  dsml_f.commands()[1].element_id == 2 &&
                  dsml_f.commands()[1].raw == "click #2" &&
                  dsml_f.commands()[2].kind == serve_detail::SkyCommandKind::kType &&
                  dsml_f.commands()[2].text == "hello 世界" &&
                  dsml_f.commands()[3].kind == serve_detail::SkyCommandKind::kPress &&
                  dsml_f.commands()[3].text == "return" &&
                  dsml_f.commands()[4].kind == serve_detail::SkyCommandKind::kPress &&
                  dsml_f.commands()[4].text == "7" &&
                  dsml_f.commands()[5].kind == serve_detail::SkyCommandKind::kDrag &&
                  dsml_f.commands()[6].x2 == 600.0 && dsml_f.commands()[6].y2 == 500.0,
              "DSV41 parallel DSML command parsing mismatch");

        // W148 regression: Stage -> ZMQ `<sky_cmd>` -> realtime_api round-trip
        // MUST preserve `element_id` (`click #N`, `double_click #N`, `right_click #N`)
        // so Set-of-Mark resolution maps to exact logical (x, y).
        {
          std::string wire = "<sky_cmd>\n";
          for (const auto& c : dsml_f.commands()) wire += c.raw + "\n";
          wire += "double_click #3\nright_click #1 fast\nclick(element_id=2)\n</sky_cmd>\n";
          serve_detail::SkyTagStreamFilter rt_f;
          (void)rt_f.feed(wire);
          (void)rt_f.finish();
          auto rt_cmds = rt_f.commands();
          std::vector<std::string> rt_errs;
          serve_detail::resolve_sky_command_element_ids(rt_cmds, som_map, &rt_errs);
          const auto click_j = serve_detail::sky_command_to_json(rt_cmds[1]);
          check(rt_errs.empty() && rt_cmds.size() == 10 &&
                    rt_cmds[1].has_coords && rt_cmds[1].element_id == 2 &&
                    rt_cmds[1].x == 1358 && rt_cmds[1].y == 150 &&
                    click_j.value("element_id", 0) == 2 &&
                    click_j.value("x", 0.0) == 1358.0 &&
                    rt_cmds[7].kind == serve_detail::SkyCommandKind::kDoubleClick &&
                    rt_cmds[7].has_coords && rt_cmds[7].x == 426 && rt_cmds[7].y == 239 &&
                    rt_cmds[8].kind == serve_detail::SkyCommandKind::kRightClick &&
                    rt_cmds[8].has_coords && rt_cmds[8].x == 1232 && rt_cmds[8].speed == "fast" &&
                    rt_cmds[9].kind == serve_detail::SkyCommandKind::kClick &&
                    rt_cmds[9].has_coords && rt_cmds[9].x == 1358 && rt_cmds[9].y == 150,
                "W148 <sky_cmd> ZMQ round-trip lost element_id on click/double_click/right_click");
        }

        // W148.1 regression: in_structured_tag() stays true across partial
        // `<｜DSML｜` opening prefix AND inside open DSML calls so low prose
        // `max_new_tokens` (e.g. 256) never chops `draw_strokes` mid-JSON.
        {
          serve_detail::SkyTagStreamFilter cap_f;
          (void)cap_f.feed("开始画唐老鸭。");
          check(!cap_f.in_structured_tag(),
                "W148.1 plain prose must not report in_structured_tag");
          (void)cap_f.feed("<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C");
          check(cap_f.in_structured_tag(),
                "W148.1 partial DSML opening prefix must hold in_structured_tag");
          (void)cap_f.feed(" calls>\n<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke name=\"draw_strokes\">\n"
                           "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter name=\"strokes\" string=\"false\">[[[400,300],[500,300]]]</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter>\n"
                           "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke>");
          check(cap_f.in_structured_tag(),
                "W148.1 open DSML calls block must keep in_structured_tag");
          (void)cap_f.feed("\n</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>");
          check(!cap_f.in_structured_tag() && cap_f.commands().size() == 1 &&
                    cap_f.parse_errors().empty(),
                "W148.1 closing DSML calls must clear in_structured_tag with parsed stroke");
        }

        // W149 regression: `draw_fourier` compiles BOTH real Fourier harmonics
        // and complex epicycles into connected canonical drag polylines.
        {
          serve_detail::SkyTagStreamFilter ff;
          const std::string f_dsml =
              "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>\n"
              "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke name=\"draw_fourier\">\n"
              "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter name=\"reselect_key\" string=\"true\">7</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter>\n"
              "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter name=\"clear_first\" string=\"false\">true</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter>\n"
              "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter name=\"curves\" string=\"false\">"
              "[{\"cx\":640,\"cy\":360,\"x_sin\":[120,0,-40],\"y_cos\":[-130,50,20,10],\"samples\":16},"
              "{\"cx\":640,\"cy\":240,\"epicycles\":[[1,50,0],[2,15,90]],\"samples\":12}]"
              "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter>\n"
              "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke>\n"
              "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>";
          (void)ff.feed(f_dsml);
          (void)ff.finish();
          int drags = 0, press7 = 0;
          for (const auto& c : ff.commands()) {
            if (c.kind == serve_detail::SkyCommandKind::kDrag) ++drags;
            if (c.kind == serve_detail::SkyCommandKind::kPress && c.text == "7") ++press7;
          }
          check(ff.parse_errors().empty() && drags == 30 && press7 == 2 &&
                    ff.commands()[0].kind == serve_detail::SkyCommandKind::kClick &&
                    ff.commands()[1].kind == serve_detail::SkyCommandKind::kHotkey &&
                    ff.commands()[2].kind == serve_detail::SkyCommandKind::kPress,
                "W149 draw_fourier failed to compile real harmonics + epicycles to 30 drags (incl. closed-loop overlap)");
        }

        // Initial-in-thinking mode (prompt ended with <think>) + unclosed think safety.
        serve_detail::SkyTagStreamFilter init_think;
        init_think.set_initial_in_thinking(true);
        const std::string it_vis =
            init_think.feed("internal plan</think>可见回复") + init_think.finish();
        check(it_vis == "可见回复" && init_think.thinking() == "internal plan",
              "DSV41 set_initial_in_thinking failed to strip leading reasoning");

        serve_detail::SkyTagStreamFilter unclosed_think;
        const std::string ut_vis =
            unclosed_think.feed("<think>truncated mid-thought") +
            unclosed_think.finish();
        check(ut_vis.empty() && unclosed_think.thinking() == "truncated mid-thought",
              "DSV41 unclosed <think> leaked reasoning into visible prose");

        // Native <｜ref｜>/<｜box｜>/<｜point｜>/<｜polygon｜> grounding tags.
        serve_detail::SkyTagStreamFilter g_filter;
        const std::string g_stream =
            "点击<｜ref｜>运行按钮<｜/ref｜><｜box｜>[[100, 200, 300, 400]]<｜/box｜>"
            "和坐标<｜point｜>[[500, 250]]<｜/point｜>"
            "<｜polygon｜>[[0, 0], [100, 0], [100, 100], [0, 100]]<｜/polygon｜>。";
        std::string g_vis;
        for (size_t i = 0; i < g_stream.size(); i += 3) {
          g_vis += g_filter.feed(std::string_view(g_stream).substr(
              i, std::min<size_t>(3, g_stream.size() - i)));
        }
        g_vis += g_filter.finish();
        check(g_vis == "点击运行按钮和坐标。",
              "DSV41 grounding tags leaked into visible prose or dropped ref text");
        check(g_filter.groundings().size() == 3 &&
                  g_filter.groundings()[0].kind == serve_detail::SkyGroundingKind::kBox &&
                  g_filter.groundings()[0].label == "运行按钮" &&
                  g_filter.groundings()[0].x == 200.0 &&
                  g_filter.groundings()[0].y == 300.0 &&
                  g_filter.groundings()[1].kind == serve_detail::SkyGroundingKind::kPoint &&
                  g_filter.groundings()[1].label.empty() &&
                  g_filter.groundings()[1].x == 500.0 &&
                  g_filter.groundings()[1].y == 250.0 &&
                  g_filter.groundings()[2].kind == serve_detail::SkyGroundingKind::kPolygon &&
                  g_filter.groundings()[2].polygon.size() == 4,
              "DSV41 native grounding parsing mismatch");
        double lx = 0.0, ly = 0.0;
        serve_detail::sky_grounding_to_logical(g_filter.groundings()[1], 1440, 900,
                                               lx, ly, /*normalized_1000=*/true);
        check(std::fabs(lx - 720.0) < 1e-6 && std::fabs(ly - 225.0) < 1e-6,
              "DSV41 sky_grounding_to_logical normalized-1000 conversion mismatch");

        // DSML click with native grounding point/box parameter + malformed DSML error capture.
        serve_detail::SkyTagStreamFilter g_cmd_f;
        (void)g_cmd_f.feed(
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"click\">\n"
            "<｜DSML｜ parameter name=\"point\" string=\"true\"><｜point｜>[[640, 360]]<｜/point｜></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"move\">\n"
            "<｜DSML｜ parameter name=\"box\" string=\"false\">[100, 200, 300, 400]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"nonexistent_tool\">\n"
            "<｜DSML｜ parameter name=\"bad\" string=\"false\">{not_json</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>");
        (void)g_cmd_f.finish();
        check(g_cmd_f.commands().size() == 2 &&
                  g_cmd_f.commands()[0].kind == serve_detail::SkyCommandKind::kClick &&
                  g_cmd_f.commands()[0].x == 640.0 && g_cmd_f.commands()[0].y == 360.0 &&
                  g_cmd_f.commands()[1].kind == serve_detail::SkyCommandKind::kMove &&
                  g_cmd_f.commands()[1].x == 200.0 && g_cmd_f.commands()[1].y == 300.0 &&
                  g_cmd_f.parse_errors().size() >= 2,
              "DSV41 DSML grounding coord extraction or error capture mismatch");

        // W149.1: Stringified JSON arrays (`string="true"`), mid-array truncated
        // JSON salvage, 2D single-stroke auto-wrap, and Fourier alias tolerance.
        serve_detail::SkyTagStreamFilter salvage_f;
        (void)salvage_f.feed(
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"draw_fourier\">\n"
            "<｜DSML｜ parameter name=\"reselect_key\" string=\"true\">7</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"curves\" string=\"true\">"
            "[{\"center\":[640,360],\"ax\":[80],\"by\":[60],\"samples\":10},"
            "{\"cx\":800,\"cy\":360,\"epicycles\":[{\"f\":1,\"r\":40,\"phase\":0}],\"samples\":8},"
            "{\"cx\":900,\"cy\":360,\"x_cos\":[30,TRUNCATED</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"draw_strokes\">\n"
            "<｜DSML｜ parameter name=\"strokes\" string=\"false\">"
            "[[100,100],[200,150],[250,200]]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>");
        (void)salvage_f.finish();
        int salvaged_drags = 0;
        for (const auto& c : salvage_f.commands()) {
          if (c.kind == serve_detail::SkyCommandKind::kDrag) ++salvaged_drags;
        }
        check(salvage_f.parse_errors().empty() && salvaged_drags == 22,
              "W149.1 DSML stringified/truncated array salvage & 2D stroke wrap failed");

        // W149.2: Real C++20 complex DFT from `points`, `rx/ry` shorthand, and
        // explicit all-zero rejection diagnostic.
        serve_detail::SkyTagStreamFilter dft_f;
        (void)dft_f.feed(
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"draw_fourier\">\n"
            "<｜DSML｜ parameter name=\"reselect_key\" string=\"true\">7</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"curves\" string=\"false\">"
            "[{\"points\":[[500,300],[600,260],[700,300],[680,420],[520,420]],\"harmonics\":5,\"closed\":true,\"samples\":16},"
            "{\"cx\":600,\"cy\":340,\"rx\":60,\"ry\":40,\"samples\":12}]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>");
        (void)dft_f.finish();
        int dft_drags = 0;
        for (const auto& c : dft_f.commands()) {
          if (c.kind == serve_detail::SkyCommandKind::kDrag) ++dft_drags;
        }
        check(dft_f.parse_errors().empty() && dft_drags == 30,
              "W149.2 draw_fourier C++20 DFT points & rx/ry shorthand failed");

        serve_detail::SkyTagStreamFilter zero_f;
        (void)zero_f.feed(
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"draw_fourier\">\n"
            "<｜DSML｜ parameter name=\"curves\" string=\"false\">"
            "[{\"cx\":640,\"cy\":360,\"x_cos\":[0,0,0,0],\"y_sin\":[0,0,0,0]}]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>");
        (void)zero_f.finish();
        check(zero_f.commands().empty() && !zero_f.parse_errors().empty() &&
                  zero_f.parse_errors()[0].find("all-zero") != std::string::npos,
              "W149.2 draw_fourier all-zero diagnostic missing");

        // W149.2: Orphan closing DSML markup must never leak into visible chat bubbles.
        serve_detail::SkyTagStreamFilter orphan_f;
        const std::string v_orphan =
            orphan_f.feed("画好了！</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>") +
            orphan_f.finish();
        check(v_orphan.find("DSML") == std::string::npos &&
                  v_orphan.find("画好了！") != std::string::npos,
              "W149.2 orphan DSML closing tag leaked into visible prose");

        // W150: Incremental `<think>...</think>` streaming via 2-arg feed() + finish()
        // without leaking into visible prose or double-appending thinking().
        {
          serve_detail::SkyTagStreamFilter tf;
          const std::string s = "<think>第一段思考</think>回复一<think>第二段</think>回复二";
          std::string vis_acc;
          std::string think_acc;
          int think_chunks = 0;
          for (size_t i = 0; i < s.size(); i += 2) {
            std::string td;
            vis_acc += tf.feed(
                std::string_view(s).substr(i, std::min<size_t>(2, s.size() - i)),
                &td);
            if (!td.empty()) {
              think_acc += td;
              ++think_chunks;
            }
          }
          std::string td_end;
          vis_acc += tf.finish(&td_end);
          think_acc += td_end;
          check(vis_acc == "回复一回复二" &&
                    think_acc == "第一段思考\n第二段" &&
                    tf.thinking() == "第一段思考\n第二段" &&
                    think_chunks >= 3,
                "W150 SkyTagStreamFilter incremental thinking_delta_out mismatch");
        }
      }
    }

    serve_detail::ScreenContext sec_ctx;
    sec_ctx.front_app = "1Password";
    sec_ctx.secure_input = true;
    serve_detail::SkyCommand type_cmd;
    check(serve_detail::parse_sky_command_line("type hunter2", type_cmd),
          "W133 type parse failed");
    const auto sec_verdict =
        serve_detail::evaluate_sky_batch_safety({type_cmd}, sec_ctx);
    check(sec_verdict.decision == serve_detail::GuardianDecision::kRequiresApproval,
          "W133 Guardian failed to gate secure_input typing");

    serve_detail::SkyCommand rm_cmd;
    check(serve_detail::parse_sky_command_line("type rm -rf /tmp/foo", rm_cmd),
          "W133 rm type parse failed");
    const auto rm_verdict = serve_detail::evaluate_sky_batch_safety(
        {rm_cmd}, serve_detail::ScreenContext{});
    check(rm_verdict.decision == serve_detail::GuardianDecision::kRequiresApproval,
          "W133 Guardian failed to gate destructive rm -rf command");

    const std::string sky_ws_url =
        "ws://127.0.0.1:" + std::to_string(rt4.bound_port()) +
        "/v1/realtime?intent=transcription&model=qwen3-unified";
    {
      W130WsClient client(sky_ws_url);
      client.send(json{
          {"type", "session.update"},
          {"session",
           {{"input_audio_format", "pcm16"},
            {"turn_detection", {{"type", "server_vad"}, {"silence_ms", 400}}},
            {"audio_output", nullptr},
            {"computer_use",
             {{"enabled", true},
              {"visual_budget_tokens", 2048},
              {"max_steps", 4},
              {"screen_width", 1440},
              {"screen_height", 900}}}}}});
      const auto updated = client.wait_for("transcription_session.updated");
      check(updated.has_value() &&
                (*updated)["session"].contains("computer_use") &&
                (*updated)["session"]["computer_use"]["visual_memory"] ==
                    "visual_shared",
            "W133 session.updated missing visual_shared computer_use descriptor");

      // 1. Live screen frame -> background visual_session_op="append_frame",
      // including a >420-byte Chinese UTF-8 ax_elements string that must be
      // safely truncated on a UTF-8 codepoint boundary (never slicing 3-byte CJK!).
      std::string long_zh_ax;
      for (int k = 0; k < 25; ++k) {
        long_zh_ax += "Button \"打开浏览器搜索桃子\" (640,360); ";
      }
      client.send(json{{"type", "input_screen_frame"},
                       {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                       {"width", 1440},
                       {"height", 900},
                       {"cursor_x", 500},
                       {"cursor_y", 300},
                       {"front_app", "Xcode"},
                       {"ax_elements", long_zh_ax},
                       {"frame_seq", 1}});
      const auto ingest_req = h4.next_submit(h4.vlm_recv);
      check(ingest_req.has_value(),
            "W133 input_screen_frame did not submit visual_shared append_frame");
      if (ingest_req) {
        const StagePayload sp = StagePayload::from_value(ingest_req->data);
        const Value* op = sp.request.params.count("visual_session_op")
                              ? &sp.request.params.at("visual_session_op")
                              : nullptr;
        check(op != nullptr && op->is_str() && op->as_str() == "append_frame",
              "W133 screen frame did not pass visual_session_op=append_frame");
        h4.complete(ingest_req->request_id, "vlm", true,
                    text_result("{\"frames_ingested\":1,\"cur_tokens\":312,"
                                "\"budget_tokens\":2048,\"compactions\":0,"
                                "\"over_base_max\":0}"));
      }
      const auto mem_ev = client.wait_for("screen.memory.updated");
      check(mem_ev.has_value() && (*mem_ev)["frames_ingested"] == 1 &&
                (*mem_ev)["over_base_max"] == 0,
            "W133 did not receive screen.memory.updated");

      // 2. Typed prompt -> text-only query + safe computer.commands (NO TTS!).
      client.send(json{{"type", "input_text"}, {"text", "点击运行按钮"}});
      const auto q_req = h4.next_submit(h4.vlm_recv);
      check(q_req.has_value(), "W133 input_text did not submit visual_shared query");
      if (q_req) {
        const StagePayload sp = StagePayload::from_value(q_req->data);
        const Value* op = sp.request.params.count("visual_session_op")
                              ? &sp.request.params.at("visual_session_op")
                              : nullptr;
        check(op != nullptr && op->is_str() && op->as_str() == "query",
              "W133 input_text did not pass visual_session_op=query");
        const std::string reply =
            "好的，点击运行。<sky_cmd>\nclick 640,360\ndone 已运行\n</sky_cmd>";
        h4.complete(q_req->request_id, "vlm", true, text_result(reply));
      }
      check(h4.no_submit(h4.tts_recv),
            "W133 text-only Sky query unexpectedly invoked TTS stage");
      const auto cmds_ev = client.wait_for("computer.commands");
      check(cmds_ev.has_value() && (*cmds_ev)["commands"].size() == 2 &&
                (*cmds_ev)["commands"][0]["kind"] == "click" &&
                (*cmds_ev)["has_done"] == true,
            "W133 safe computer.commands not emitted properly");
      const auto comp_ev = client.wait_for("response.completed");
      check(comp_ev.has_value(), "W133 text-only response.completed missing");

      // 3. Guardian approval gate when secure_input is active.
      client.send(json{{"type", "input_screen_frame"},
                       {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                       {"front_app", "1Password"},
                       {"secure_input", true},
                       {"frame_seq", 2}});
      if (auto ing2 = h4.next_submit(h4.vlm_recv)) {
        h4.complete(ing2->request_id, "vlm", true,
                    text_result("{\"frames_ingested\":2,\"cur_tokens\":600,"
                                "\"budget_tokens\":2048,\"compactions\":0,"
                                "\"over_base_max\":0}"));
      }
      (void)client.wait_for("screen.memory.updated");
      client.send(json{{"type", "input_text"}, {"text", "输入密码"}});
      if (auto q2 = h4.next_submit(h4.vlm_recv)) {
        h4.complete(q2->request_id, "vlm", true,
                    text_result("需要输入密码。<sky_cmd>\ntype secret123\n</sky_cmd>"));
      }
      const auto guard_ev = client.wait_for("computer.safety.started");
      check(guard_ev.has_value() && (*guard_ev).contains("check_id"),
            "W133 Guardian did not hold risky password typing");
      if (guard_ev) {
        client.send(json{{"type", "computer.safety.decision"},
                         {"check_id", (*guard_ev)["check_id"]},
                         {"decision", "allow"}});
        const auto fin = client.wait_for("computer.safety.finished");
        check(fin.has_value() && (*fin)["outcome"] == "allowed",
              "W133 Guardian allow did not emit safety.finished");
        const auto released = client.wait_for("computer.commands");
        check(released.has_value() &&
                  (*released)["commands"][0]["kind"] == "type",
              "W133 Guardian allow did not release computer.commands");
      }

      // 3b. Wave 174: Voice/text Guardian safety approval & classifier parity.
      {
        using umminfer::serve_detail::SkySafetyVoiceDecision;
        using umminfer::serve_detail::sky_classify_safety_decision;
        check(sky_classify_safety_decision("允许。") == SkySafetyVoiceDecision::kAllow,
              "W174 voice safety classifier allow zh failed");
        check(sky_classify_safety_decision("可以") == SkySafetyVoiceDecision::kAllow,
              "W174 voice safety classifier allow zh2 failed");
        check(sky_classify_safety_decision("yes, go ahead!") == SkySafetyVoiceDecision::kAllow,
              "W174 voice safety classifier allow en failed");
        check(sky_classify_safety_decision("不允许") == SkySafetyVoiceDecision::kDeny,
              "W174 voice safety classifier deny-precedence zh failed");
        check(sky_classify_safety_decision("不要继续") == SkySafetyVoiceDecision::kDeny,
              "W174 voice safety classifier deny-precedence zh2 failed");
        check(sky_classify_safety_decision("cancel") == SkySafetyVoiceDecision::kDeny,
              "W174 voice safety classifier deny en failed");
        check(sky_classify_safety_decision("帮我打开终端") == SkySafetyVoiceDecision::kNone,
              "W174 voice safety classifier neutral utterance failed");

        // Clear previous waiting_tool state from step 3 (`type secret123`, done=0)
        // before testing voice Guardian approval.
        client.send(json{{"type", "computer.interrupt"}, {"reason", "test_reset"}});
        (void)client.wait_for("computer.interrupted");

        // Trigger Guardian again and approve via spoken/text "允许"
        client.send(json{{"type", "input_text"}, {"text", "删除文件"}});
        if (auto q2v = h4.next_submit(h4.vlm_recv)) {
          h4.complete(q2v->request_id, "vlm", true,
                      text_result("需要删除。<sky_cmd>\nkey cmd+delete\n</sky_cmd>"));
        }
        const auto guard_v = client.wait_for("computer.safety.started");
        check(guard_v.has_value() && (*guard_v).contains("check_id"),
              "W174 Guardian did not hold cmd+delete");
        if (guard_v) {
          client.send(json{{"type", "input_text"}, {"text", "允许"}});
          const auto fin_v = client.wait_for("computer.safety.finished");
          check(fin_v.has_value() && (*fin_v)["outcome"] == "allowed" &&
                    (*fin_v).value("source", "") == "voice",
                "W174 voice allow did not emit safety.finished(source=voice)");
          const auto rel_v = client.wait_for("computer.commands");
          check(rel_v.has_value() &&
                    (*rel_v)["commands"][0]["kind"] == "press",
                "W174 voice allow did not release computer.commands");
        }

        // Clear waiting_tool state before testing voice deny ("取消")
        client.send(json{{"type", "computer.interrupt"}, {"reason", "test_reset2"}});
        (void)client.wait_for("computer.interrupted");

        // Trigger Guardian and deny via spoken/text "取消"
        client.send(json{{"type", "input_text"}, {"text", "再删一次"}});
        if (auto q2d = h4.next_submit(h4.vlm_recv)) {
          h4.complete(q2d->request_id, "vlm", true,
                      text_result("确认删除。<sky_cmd>\nkey cmd+delete\n</sky_cmd>"));
        }
        const auto guard_d = client.wait_for("computer.safety.started");
        check(guard_d.has_value(), "W174 Guardian did not hold second cmd+delete");
        if (guard_d) {
          client.send(json{{"type", "input_text"}, {"text", "取消"}});
          const auto fin_d = client.wait_for("computer.safety.finished");
          check(fin_d.has_value() && (*fin_d)["outcome"] == "blocked" &&
                    (*fin_d).value("source", "") == "voice",
                "W174 voice deny did not emit safety.finished(blocked, voice)");
          std::cout << "W174_VOICE_SAFETY_APPROVAL=PASS\n";
        }
      }

      // 4. Human-priority interrupt.
      client.send(json{{"type", "computer.interrupt"},
                       {"reason", "double_escape"}});
      const auto intr = client.wait_for("computer.interrupted");
      check(intr.has_value() && (*intr)["reason"] == "double_escape",
            "W133 computer.interrupt did not emit computer.interrupted");

      // 5. Wave 136: Full-Duplex Skydive (computer_use + audio_output + ax_elements)
      //    verifies TTS receives ONLY clean spoken prose (zero <sky_cmd> spoken!).
      client.send(json{
          {"type", "session.update"},
          {"session",
           {{"audio_output", {{"voice", "vivian"}, {"playback_ack", true}}},
            {"computer_use",
             {{"enabled", true},
              {"visual_budget_tokens", 2048},
              {"max_steps", 4},
              {"screen_width", 1440},
              {"screen_height", 900}}}}}});
      const auto fd_upd = client.wait_for("transcription_session.updated");
      check(fd_upd.has_value() &&
                (*fd_upd)["session"].contains("audio_output") &&
                (*fd_upd)["session"].contains("computer_use"),
            "W136 full-duplex Skydive session.update missing audio_output+computer_use");

      client.send(json{{"type", "input_screen_frame"},
                       {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                       {"front_app", "Safari"},
                       {"ax_elements", "Button \"Settings\" (120,45)"},
                       {"secure_input", false},
                       {"frame_seq", 3}});
      if (auto ing3 = h4.next_submit(h4.vlm_recv)) {
        const StagePayload sp = StagePayload::from_value(ing3->data);
        const auto& msgs = sp.request.inputs.as_map().at("messages").as_array();
        const auto& parts = msgs[0].as_map().at("content").as_array();
        const std::string meta = parts[1].as_map().at("text").as_str();
        check(meta.find("AX=[Button \"Settings\" (120,45)]") != std::string::npos,
              "W136 ax_elements missing from visual_shared frame metadata");
        h4.complete(ing3->request_id, "vlm", true,
                    text_result("{\"frames_ingested\":3,\"cur_tokens\":900,"
                                "\"budget_tokens\":2048,\"compactions\":0,"
                                "\"over_base_max\":0}"));
      }
      (void)client.wait_for("screen.memory.updated");

      client.send(json{{"type", "input_text"}, {"text", "打开设置"}});
      if (auto q3 = h4.next_submit(h4.vlm_recv)) {
        h4.stream(q3->request_id, "vlm", text_chunk("好的，我帮你点设置。", false));
        h4.stream(q3->request_id, "vlm",
                  text_chunk("<sky_cmd>\nclick 120,45\ndone 已打开\n</sky_cmd>", false));
        h4.complete(q3->request_id, "vlm", true,
                    text_result("好的，我帮你点设置。<sky_cmd>\nclick 120,45\ndone 已打开\n</sky_cmd>"));
      }
      const auto tts_req = h4.next_submit(h4.tts_recv);
      check(tts_req.has_value(),
            "W136 full-duplex Skydive did not invoke TTS for spoken narration");
      if (tts_req) {
        const StagePayload tsp = StagePayload::from_value(tts_req->data);
        const std::string spoken =
            tsp.request.inputs.as_map().at("text").as_str();
        check(spoken.find("<sky_cmd>") == std::string::npos &&
                  spoken.find("click 120,45") == std::string::npos &&
                  spoken.find("好的，我帮你点设置") != std::string::npos,
              "W136 TTS received leaked <sky_cmd> tags");
        const std::string wav =
            audio::wav_from_pcm16(std::string(480, '\x01'), 24000);
        Value::Map extra;
        extra["format"] = Value("wav");
        extra["sample_rate"] = Value(int64_t{24000});
        extra["channels"] = Value(int64_t{1});
        h4.complete(tts_req->request_id, "tts", true,
                    artifact_result("audio", "audio/wav", wav, std::move(extra)));
      }
      const auto fd_cmds = client.wait_for("computer.commands");
      check(fd_cmds.has_value() && (*fd_cmds)["commands"][0]["kind"] == "click",
            "W136 full-duplex Skydive did not emit computer.commands alongside TTS");
      const auto fd_adone = client.wait_for("audio.done");
      check(fd_adone.has_value(), "W136 full-duplex Skydive missing audio.done");

      // Step 6: Tool calling DSL + Guardian shell gate + multi-turn history +
      // rich tool output round-trip back into VLM.
      {
        serve_detail::SkyTagStreamFilter tf;
        (void)tf.feed("我来查一下。<sky_cmd>\nweb_search 春节 三亚 机票\n"
                      "open_url https://flights.ctrip.com\nshell date\n</sky_cmd>");
        (void)tf.finish();
        check(tf.commands().size() == 3 &&
                  tf.commands()[0].kind == serve_detail::SkyCommandKind::kWebSearch &&
                  tf.commands()[1].kind == serve_detail::SkyCommandKind::kOpenUrl &&
                  tf.commands()[2].kind == serve_detail::SkyCommandKind::kShell,
              "W137 tool-calling DSL verbs did not parse");
        serve_detail::ScreenContext sctx;
        const auto safe_v = serve_detail::evaluate_sky_batch_safety(tf.commands(), sctx);
        check(safe_v.decision == serve_detail::GuardianDecision::kAllowed,
              "W137 safe read-only web_search/open_url/shell date was unexpectedly blocked");
        serve_detail::SkyCommand risky_sh;
        risky_sh.kind = serve_detail::SkyCommandKind::kShell;
        risky_sh.text = "rm -rf /tmp/demo";
        const auto risky_v = serve_detail::evaluate_sky_batch_safety({risky_sh}, sctx);
        check(risky_v.decision == serve_detail::GuardianDecision::kRequiresApproval,
              "W137 destructive shell tool was not gated by Guardian");
      }

      // Send tool results from Step 5 and verify both history and tool output
      // reach the next VLM turn.
      client.send(json{
          {"type", "computer.command.results"},
          {"batch_id", "sky-tool-1"},
          {"aborted", false},
          {"has_done", false},
          {"results",
           json::array({{{"index", 0},
                         {"kind", "web_search"},
                         {"ok", true},
                         {"output", "1. 春节三亚机票约1800元"}}})}});
      if (auto q4 = h4.next_submit(h4.vlm_recv)) {
        const StagePayload sp4 = StagePayload::from_value(q4->data);
        const auto& msgs4 = sp4.request.inputs.as_map().at("messages").as_array();
        check(msgs4.size() >= 3,
              "W137 multi-turn sky_history was not forwarded to VLM query");
        const Value& last_content = msgs4.back().as_map().at("content");
        std::string last_user;
        if (last_content.is_str()) {
          last_user = last_content.as_str();
        } else if (last_content.is_array()) {
          for (const auto& part : last_content.as_array()) {
            if (part.is_map() && part.find("text") != nullptr &&
                part.find("text")->is_str()) {
              last_user += part.find("text")->as_str();
            }
          }
        }
        check(last_user.find("春节三亚机票约1800元") != std::string::npos,
              "W137 tool output was not injected into follow-up VLM prompt");
        h4.complete(q4->request_id, "vlm", true,
                    text_result("查到了，春节三亚机票约1800元。<sky_cmd>\ndone 完成\n</sky_cmd>"));
      }
      if (auto tts4 = h4.next_submit(h4.tts_recv)) {
        const std::string wav =
            audio::wav_from_pcm16(std::string(480, '\x01'), 24000);
        Value::Map extra;
        extra["format"] = Value("wav");
        extra["sample_rate"] = Value(int64_t{24000});
        extra["channels"] = Value(int64_t{1});
        h4.complete(tts4->request_id, "tts", true,
                    artifact_result("audio", "audio/wav", wav, std::move(extra)));
      }
      const auto done_evt = client.wait_for("response.completed");
      check(done_evt.has_value(), "W137 tool-result follow-up turn did not complete");
    }

    // Step 7 (W150): Lean handle_computer_results (no raw drag coordinate output
    // dumps + compact completed_steps), monotonic frame_seq guard, <think> wire
    // streaming, and duplicate draw breakout/loop-guard interception.
    {
      W130WsClient client(sky_ws_url);
      client.send(json{
          {"type", "session.update"},
          {"session",
           {{"input_audio_format", "pcm16"},
            {"turn_detection", {{"type", "server_vad"}, {"silence_ms", 400}}},
            {"audio_output", nullptr},
            {"computer_use",
             {{"enabled", true},
              {"visual_budget_tokens", 2048},
              {"max_steps", 8},
              {"screen_width", 1440},
              {"screen_height", 900}}}}}});
      check(client.wait_for("transcription_session.updated").has_value(),
            "W150 session.update failed");

      // Monotonic frame_seq guard: ingest seq=10, then older out-of-order seq=5
      // must be ignored (no second append_frame submitted).
      client.send(json{{"type", "input_screen_frame"},
                       {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                       {"front_app", "Excalidraw"},
                       {"frame_seq", 10}});
      if (auto ing10 = h4.next_submit(h4.vlm_recv)) {
        h4.complete(ing10->request_id, "vlm", true,
                    text_result("{\"frames_ingested\":1,\"cur_tokens\":300,"
                                "\"budget_tokens\":2048,\"compactions\":0,"
                                "\"over_base_max\":0}"));
      }
      check(client.wait_for("screen.memory.updated").has_value(),
            "W150 frame_seq=10 ingest missing");
      client.send(json{{"type", "input_screen_frame"},
                       {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                       {"front_app", "StaleApp"},
                       {"frame_seq", 5}});
      check(h4.no_submit(h4.vlm_recv),
            "W150 out-of-order older frame_seq=5 was not dropped");

      // 1) `<think>` streamed through SkyTagStreamFilter emits `response.thinking.delta`
      //    and never leaks into `response.text.delta`; first draw dispatches cleanly.
      client.send(json{{"type", "input_text"}, {"text", "画一个圆"}});
      if (auto q_draw1 = h4.next_submit(h4.vlm_recv)) {
        h4.stream(q_draw1->request_id, "vlm",
                  text_chunk("<think>先画主轮廓圆。</think>开始画圆。<sky_cmd>\ndrag 400,300->500,300\n</sky_cmd>", false));
        h4.complete(q_draw1->request_id, "vlm", true,
                    text_result("<think>先画主轮廓圆。</think>开始画圆。<sky_cmd>\ndrag 400,300->500,300\n</sky_cmd>"));
      }
      auto th_ev = client.wait_for("response.thinking.delta");
      check(th_ev.has_value() && th_ev->value("delta", "") == "先画主轮廓圆。",
            "W150 <think> tag did not stream response.thinking.delta");
      auto tx_ev = client.wait_for("response.text.delta");
      check(tx_ev.has_value() && tx_ev->value("text", "") == "开始画圆。" &&
                tx_ev->value("text", "").find("主轮廓圆") == std::string::npos,
            "W150 <think> leaked into response.text.delta");
      auto cmd1 = client.wait_for("computer.commands");
      check(cmd1.has_value(), "W150 first draw batch did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150 first draw turn did not complete");

      // 2) Lean `handle_computer_results`: send interleaved press + drag results
      //    with verbose raw coordinate `output` strings and verify they are NOT
      //    dumped into the follow-up VLM prompt AND summary is compact `draw(N):ok`.
      json noisy_res = json::array();
      for (int k = 0; k < 6; ++k) {
        noisy_res.push_back({{"index", k * 2},
                             {"kind", "press"},
                             {"ok", true},
                             {"output", "pressed key 7 at tick " + std::to_string(k)}});
        noisy_res.push_back({{"index", k * 2 + 1},
                             {"kind", "drag"},
                             {"ok", true},
                             {"output", "RAW_DRAG_COORD_DUMP_400_300_TO_500_300"}});
      }
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", "sky-1"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", noisy_res}});
      auto q_draw2 = h4.next_submit(h4.vlm_recv);
      check(q_draw2.has_value(), "W150 lean tool result did not trigger VLM");
      if (q_draw2) {
        const StagePayload sp = StagePayload::from_value(q_draw2->data);
        const auto& msgs = sp.request.inputs.as_map().at("messages").as_array();
        const Value& last_c = msgs.back().as_map().at("content");
        std::string obs_str;
        if (last_c.is_str()) {
          obs_str = last_c.as_str();
        } else if (last_c.is_array()) {
          for (const auto& part : last_c.as_array()) {
            if (part.is_map() && part.find("text") != nullptr &&
                part.find("text")->is_str()) {
              obs_str += part.find("text")->as_str();
            }
          }
        }
        check(obs_str.find("RAW_DRAG_COORD_DUMP") == std::string::npos &&
                  obs_str.find("pressed key 7") == std::string::npos &&
                  obs_str.find("draw(12):ok") != std::string::npos,
              "W150 handle_computer_results leaked desktop drag/press outputs or missed compact draw summary");
        // Emit the EXACT SAME draw batch a 2nd time -> must DISPATCH (zero
        // forceful blocking!) and emit non-blocking `repeat_hint` status +
        // inject advisory `hint` into next observation for intelligent self-correction!
        h4.complete(q_draw2->request_id, "vlm", true,
                    text_result("<sky_cmd>\ndrag 400,300->500,300\n</sky_cmd>"));
      }
      auto d2_cmd = client.wait_for("computer.commands");
      check(d2_cmd.has_value(),
            "W150 repeated draw batch must still dispatch (non-blocking advisory)");
      check(client.wait_for("response.completed").has_value(),
            "W150 repeated draw turn did not emit response.completed");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", d2_cmd ? d2_cmd->value("batch_id", "b2") : "b2"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      auto hint_st = client.wait_for("computer.status", [](const json& e) {
        return e.value("phase", "") == "repeat_hint";
      });
      check(hint_st.has_value(),
            "W150 repeated draw batch did not emit non-blocking repeat_hint status");
      auto q_hint = h4.next_submit(h4.vlm_recv);
      check(q_hint.has_value(),
            "W150 repeat_hint did not launch next VLM turn");
      if (q_hint) {
        const StagePayload sph = StagePayload::from_value(q_hint->data);
        const auto& hmsgs = sph.request.inputs.as_map().at("messages").as_array();
        const Value& hc = hmsgs.back().as_map().at("content");
        std::string htxt;
        if (hc.is_str()) htxt = hc.as_str();
        else if (hc.is_array()) {
          for (const auto& p : hc.as_array()) {
            if (p.is_map() && p.find("text") != nullptr && p.find("text")->is_str()) {
              htxt += p.find("text")->as_str();
            }
          }
        }
        check(htxt.find("ADVISORY (non-blocking)") != std::string::npos,
              "W150 repeat observation missing non-blocking ADVISORY hint");
        // Emit duplicate draw a 3rd time -> STILL dispatches (never hard-kills!)
        // and raises exploration temperature on the subsequent observation.
        h4.complete(q_hint->request_id, "vlm", true,
                    text_result("<sky_cmd>\ndrag 400,300->500,300\n</sky_cmd>"));
      }
      auto d3_cmd = client.wait_for("computer.commands");
      check(d3_cmd.has_value(),
            "W150 3rd repeated draw must dispatch cleanly without hard-kill");
      check(client.wait_for("response.completed").has_value(),
            "W150 3rd repeated draw did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", d3_cmd ? d3_cmd->value("batch_id", "b3") : "b3"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      if (auto q_warm = h4.next_submit(h4.vlm_recv)) {
        const StagePayload spw = StagePayload::from_value(q_warm->data);
        const auto temp_it = spw.request.params.find("temperature");
        const auto mp_it = spw.request.params.find("min_p");
        check(temp_it != spw.request.params.end() && temp_it->second.is_float() &&
                  temp_it->second.as_double() > 0.3 &&
                  mp_it != spw.request.params.end() && mp_it->second.is_float() &&
                  mp_it->second.as_double() > 0.01,
              "W150 consecutive repeat observation did not raise temperature + min_p");
        h4.complete(q_warm->request_id, "vlm", true,
                    text_result("<sky_cmd>\ndone 已调整完成\n</sky_cmd>"));
      }
      check(client.wait_for("computer.commands").has_value(),
            "W150 finish_task after advisory hint did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150 finish_task did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", "done-w150"},
                       {"aborted", false},
                       {"has_done", true},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});

      // 3) Zoom hotkey repeated 3x MUST dispatch cleanly (no hard-kill!) while
      //    injecting advisory hint, AND empty-response stall raises temp to 0.35!
      client.send(json{{"type", "input_text"}, {"text", "帮我放大网页看看"}});
      if (auto q_z1 = h4.next_submit(h4.vlm_recv)) {
        // First emit whitespace-only response -> agent_loop stall nudge MUST use temp=0.35!
        h4.complete(q_z1->request_id, "vlm", true, text_result("   \n\n  "));
      }
      auto q_z1_retry = h4.next_submit(h4.vlm_recv);
      check(q_z1_retry.has_value(),
            "W150 whitespace-only Sky turn did not trigger agent_loop nudge");
      if (q_z1_retry) {
        const StagePayload spz = StagePayload::from_value(q_z1_retry->data);
        const auto t_it = spz.request.params.find("temperature");
        check(t_it != spz.request.params.end() && t_it->second.is_float() &&
                  t_it->second.as_double() >= 0.3,
              "W150 empty-response agent_loop nudge did not raise temperature to 0.35");
        h4.complete(q_z1_retry->request_id, "vlm", true,
                    text_result("<sky_cmd>hotkey cmd+=</sky_cmd>"));
      }
      auto zcmd1 = client.wait_for("computer.commands");
      check(zcmd1.has_value(), "W150 zoom hotkey 1 did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150 zoom hotkey 1 did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", zcmd1 ? zcmd1->value("batch_id", "z1") : "z1"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "hotkey"}, {"ok", true}}})}});
      if (auto q_z2 = h4.next_submit(h4.vlm_recv)) {
        h4.complete(q_z2->request_id, "vlm", true,
                    text_result("<sky_cmd>hotkey cmd+=</sky_cmd>"));
      }
      auto zcmd2 = client.wait_for("computer.commands");
      check(zcmd2.has_value(), "W150 zoom hotkey 2 did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150 zoom hotkey 2 did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", zcmd2 ? zcmd2->value("batch_id", "z2") : "z2"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "hotkey"}, {"ok", true}}})}});
      if (auto q_z3 = h4.next_submit(h4.vlm_recv)) {
        h4.complete(q_z3->request_id, "vlm", true,
                    text_result("<sky_cmd>hotkey cmd+=</sky_cmd>"));
      }
      auto zcmd3 = client.wait_for("computer.commands");
      check(zcmd3.has_value(),
            "W150 3rd zoom hotkey cmd+= must dispatch cleanly (zero hard-kill)");
      check(client.wait_for("response.completed").has_value(),
            "W150 3rd zoom hotkey did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", zcmd3 ? zcmd3->value("batch_id", "z3") : "z3"},
                       {"aborted", false},
                       {"has_done", true},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});

      // 4) Wave 150.2: draw_fourier aliases (contours, 2-pt segment, {x,y} objs),
      //    trailing truncated DSML parameter tolerance, AND fresh image tail-attach
      //    on user turns even when latest_screen_dirty was already cleared!
      {
        serve_detail::SkyTagStreamFilter ff;
        (void)ff.feed(
            "<｜DSML｜function_calls>"
            "<｜DSML｜invoke name=\"draw_fourier\">"
            "<｜DSML｜parameter name=\"contours\" string=\"false\">"
            "[{\"points\":[{\"x\":100,\"y\":200},{\"x\":300,\"y\":200}]}]"
            "</｜DSML｜parameter>"
            "<｜DSML｜parameter broken_trunc>ignored</｜DSML｜parameter>"
            "</｜DSML｜invoke>"
            "</｜DSML｜function_calls>");
        (void)ff.finish();
        check(ff.commands().size() == 1 &&
                  ff.commands()[0].kind == serve_detail::SkyCommandKind::kDrag &&
                  ff.parse_errors().empty(),
              "W150.2 draw_fourier contours/2-pt/{x,y} + trailing truncated DSML tag failed");
      }
      client.send(json{{"type", "input_text"}, {"text", "现在图上画了什么"}});
      if (auto q_tail = h4.next_submit(h4.vlm_recv)) {
        const StagePayload spt = StagePayload::from_value(q_tail->data);
        const auto& tmsgs = spt.request.inputs.as_map().at("messages").as_array();
        const auto& last_c = tmsgs.back().as_map().at("content");
        bool has_tail_img = false;
        if (last_c.is_array()) {
          for (const auto& p : last_c.as_array()) {
            if (p.is_map() && p.as_map().count("type") &&
                p.as_map().at("type").as_str() == "image_url") {
              has_tail_img = true;
            }
          }
        }
        check(has_tail_img,
              "W150.2 user turn did not attach latest screenshot at prompt tail");
        h4.complete(q_tail->request_id, "vlm", true, text_result("图上是一条线段。"));
      }
      check(client.wait_for("response.completed").has_value(),
            "W150.2 tail-attached user turn did not complete");

      // 5) Wave 150.3: Forgiving draw_strokes ({points}/{x,y}/{x1,y1,x2,y2}),
      //    scroll(x,y) targeting, malformed DSML / trailing `</ന്ത` anti-leak,
      //    canonical stroke-level signature-evasion repeat_breakout + min_p=0.05
      //    + adaptive minimal thinking + compact retry AX stripping!
      {
        serve_detail::SkyTagStreamFilter f3;
        const std::string vis1 = f3.feed(
            "<｜DSML｜function_calls>"
            "<｜DSML｜invoke name=\"draw_strokes\">"
            "<｜DSML｜parameter name=\"strokes\" string=\"false\">"
            "[{\"points\":[{\"x\":100,\"y\":200},{\"x\":250,\"y\":200}]},"
            "{\"x1\":300,\"y1\":300,\"x2\":400,\"y2\":350}]"
            "</｜DSML｜parameter>"
            "</｜DSML｜invoke>"
            "<｜DSML｜invoke name=\"scroll\">"
            "<｜DSML｜parameter name=\"dy\" string=\"false\">-500</｜DSML｜parameter>"
            "<｜DSML｜parameter name=\"x\" string=\"false\">800</｜DSML｜parameter>"
            "<｜DSML｜parameter name=\"y\" string=\"false\">350</｜DSML｜parameter>"
            "</｜DSML｜invoke>"
            "<｜DSML｜invoke name=\"finish_task\">"
            "<｜DSML｜parameter name=\"summary\" string=\"true\">完成啦。</ന്ത</｜DSML｜parameter>"
            "</｜DSML｜invoke>"
            "</｜DSML｜function_calls>");
        const std::string vis2 = f3.finish();
        check(vis1.empty() && vis2.empty() && f3.parse_errors().empty() &&
                  f3.commands().size() == 4 &&
                  f3.commands()[0].kind == serve_detail::SkyCommandKind::kDrag &&
                  f3.commands()[1].kind == serve_detail::SkyCommandKind::kDrag &&
                  f3.commands()[2].kind == serve_detail::SkyCommandKind::kScroll &&
                  f3.commands()[2].has_coords &&
                  f3.commands()[2].x == 800.0 && f3.commands()[2].y == 350.0 &&
                  f3.commands()[3].kind == serve_detail::SkyCommandKind::kDone &&
                  f3.commands()[3].text == "完成啦。",
              "W150.3 forgiving draw_strokes / scroll(x,y) / done tail sanitize failed");

        // Malformed `<｜DSML｜ calls也有着  ` MUST NOT leak into visible text!
        serve_detail::SkyTagStreamFilter f_bad;
        const std::string b1 = f_bad.feed("<｜DSML｜ calls也有着  ");
        const std::string b2 = f_bad.finish();
        check(b1.empty() && b2.empty() && !f_bad.parse_errors().empty(),
              "W150.3 malformed DSML prefix leaked into visible output");
      }

      // Signature-evasion test: clear_first+draw followed by identical draw
      // WITHOUT clear_first MUST trigger repeat_breakout immediately (zero 2nd draw),
      // with min_p=0.05, adaptive minimal thinking, and compact retry screen meta!
      client.send(json{
          {"type", "session.update"},
          {"session",
           {{"input_audio_format", "pcm16"},
            {"turn_detection", {{"type", "server_vad"}, {"silence_ms", 400}}},
            {"audio_output", nullptr},
            {"reasoning_effort", "none"},
            {"computer_use",
             {{"enabled", true},
              {"visual_budget_tokens", 2048},
              {"max_steps", 8},
              {"screen_width", 2560},
              {"screen_height", 1440},
              {"reasoning_effort", "none"}}}}}});
      const auto upd4 = client.wait_for("transcription_session.updated");
      check(upd4.has_value(),
            "W150.3 session.update reasoning_effort=none failed");
      client.send(json{{"type", "input_text"}, {"text", "帮我画一个唐老鸭"}});
      if (auto q_d1 = h4.next_submit(h4.vlm_recv)) {
        const StagePayload spd1 = StagePayload::from_value(q_d1->data);
        // Drawing goal auto-upgrades none -> minimal (192 think tokens)!
        const auto eff_it = spd1.request.params.find("reasoning_effort");
        const auto cap_it = spd1.request.params.find("max_thinking_tokens");
        check(eff_it != spd1.request.params.end() &&
                  eff_it->second.as_str() == "minimal" &&
                  cap_it != spd1.request.params.end() &&
                  cap_it->second.as_int() == 192,
              "W150.3 drawing goal did not auto-enable compact 192-tok thinking");
        h4.complete(q_d1->request_id, "vlm", true,
                    text_result("<sky_cmd>\nclick 1280,720\nhotkey cmd+a\npress delete\n"
                                "press 7\ndrag 1200,300->1100,400\ndrag 1100,400->1200,500\n"
                                "</sky_cmd>"));
      }
      auto dcmd1 = client.wait_for("computer.commands");
      check(dcmd1.has_value(), "W150.3 draw 1 did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150.3 draw 1 did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", dcmd1 ? dcmd1->value("batch_id", "d1") : "d1"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      if (auto q_d2 = h4.next_submit(h4.vlm_recv)) {
        // Same strokes WITHOUT `hotkey cmd+a; press delete` -> MUST dispatch
        // (zero forceful blocking!) and attach a non-blocking repeat advisory hint!
        h4.complete(q_d2->request_id, "vlm", true,
                    text_result("<sky_cmd>\nclick 1280,720\npress 7\n"
                                "drag 1200,300->1100,400\ndrag 1100,400->1200,500\n"
                                "</sky_cmd>"));
      }
      auto dcmd_rep = client.wait_for("computer.commands");
      check(dcmd_rep.has_value(),
            "W150.3 repeated strokes must dispatch cleanly (hint-driven, zero block)");
      check(client.wait_for("response.completed").has_value(),
            "W150.3 repeated strokes turn did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", dcmd_rep ? dcmd_rep->value("batch_id", "d2") : "d2"},
                       {"aborted", false},
                       {"has_done", false},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
      auto br_hint = client.wait_for("computer.status", [](const json& e) {
        return e.value("phase", "") == "repeat_hint";
      });
      check(br_hint.has_value(),
            "W150.3 signature-evasion redraw did not emit non-blocking repeat_hint");
      if (auto q_br = h4.next_submit(h4.vlm_recv)) {
        const StagePayload spbr = StagePayload::from_value(q_br->data);
        const auto& bmsgs = spbr.request.inputs.as_map().at("messages").as_array();
        const auto& bcontent = bmsgs.back().as_map().at("content");
        std::string br_txt;
        if (bcontent.is_str()) br_txt = bcontent.as_str();
        else if (bcontent.is_array()) {
          for (const auto& p : bcontent.as_array()) {
            if (p.is_map() && p.as_map().count("text")) {
              br_txt += p.as_map().at("text").as_str();
            }
          }
        }
        check(br_txt.find("repeated_same_strokes") != std::string::npos &&
                  br_txt.find("ADVISORY (non-blocking)") != std::string::npos,
              "W150.3 repeat observation missing repeated_same_strokes advisory hint");
        // Emit genuinely NEW strokes -> dispatches cleanly!
        h4.complete(q_br->request_id, "vlm", true,
                    text_result("<sky_cmd>\npress 7\ndrag 1220,380->1260,380\n</sky_cmd>"));
      }
      auto dcmd2 = client.wait_for("computer.commands");
      check(dcmd2.has_value(), "W150.3 new detail stroke after hint did not dispatch");
      check(client.wait_for("response.completed").has_value(),
            "W150.3 new detail stroke did not complete");
      client.send(json{{"type", "computer.command.results"},
                       {"batch_id", dcmd2 ? dcmd2->value("batch_id", "d3") : "d3"},
                       {"aborted", false},
                       {"has_done", true},
                       {"screen_changed", true},
                       {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});

      // W150.4: Universal multi-model adaptive vision_grid capability contract
      // + 1:1 image-pixel sizing across DeepSeek-V4.1 (cell=42), Inkling-2-Mini
      // (cell=40), and MiniCPM-o (cell=28), plus full 900B AX preservation.
      {
        const auto dsv = serve_detail::infer_sky_vision_grid_spec("deepseek-v41-native");
        check(dsv.cell_px == 42 && dsv.max_image_tokens == 1024 && dsv.row_newline,
              "W150.4 DeepSeek-V4.1 vision_grid spec mismatch");
        const auto ink = serve_detail::infer_sky_vision_grid_spec("inkling2-native");
        check(ink.cell_px == 40 && ink.max_image_tokens == 1024 && !ink.row_newline,
              "W150.4 Inkling-2-Mini vision_grid spec mismatch");
        const auto cpm = serve_detail::infer_sky_vision_grid_spec("minicpm-o-4.5");
        check(cpm.cell_px == 28 && cpm.max_image_tokens == 1024 && !cpm.row_newline,
              "W150.4 MiniCPM-o vision_grid spec mismatch");

        // 2560x1440 (16:9) -> 1722x966 for DSV4.1 (968 tok), 1640x920 for Inkling-2 (943 tok)
        const auto dsv_2k = serve_detail::plan_adaptive_vision_size(2560, 1440, dsv);
        check(dsv_2k.first == 1722 && dsv_2k.second == 966 &&
                  serve_detail::sky_vision_token_count(dsv_2k.first, dsv_2k.second, dsv) <= 1024,
              "W150.4 DSV4.1 2560x1440 adaptive capture grid mismatch");
        const auto ink_2k = serve_detail::plan_adaptive_vision_size(2560, 1440, ink);
        check(ink_2k.first == 1640 && ink_2k.second == 920 &&
                  serve_detail::sky_vision_token_count(ink_2k.first, ink_2k.second, ink) <= 1024,
              "W150.4 Inkling-2 2560x1440 adaptive capture grid mismatch");

        // MacBook 1512x982 & 1440x900 fit in <= 1024 tokens -> exact 1:1 logical!
        const auto dsv_mbp = serve_detail::plan_adaptive_vision_size(1512, 982, dsv);
        check(dsv_mbp.first == 1512 && dsv_mbp.second == 982,
              "W150.4 MacBook 1512x982 must stay exact 1:1 logical");
        const auto ink_mbp = serve_detail::plan_adaptive_vision_size(1512, 982, ink);
        check(ink_mbp.first == 1512 && ink_mbp.second == 982,
              "W150.4 Inkling-2 MacBook 1512x982 must stay exact 1:1 logical");

        // 21:9 Ultrawide 3440x1440 & 9:16 Portrait 1440x2560
        const auto dsv_uw = serve_detail::plan_adaptive_vision_size(3440, 1440, dsv);
        check(dsv_uw.first == 2016 && dsv_uw.second == 840 &&
                  serve_detail::sky_vision_token_count(dsv_uw.first, dsv_uw.second, dsv) <= 1024,
              "W150.4 DSV4.1 3440x1440 ultrawide grid mismatch");
        const auto dsv_port = serve_detail::plan_adaptive_vision_size(1440, 2560, dsv);
        check(dsv_port.first == 966 && dsv_port.second == 1722 &&
                  serve_detail::sky_vision_token_count(dsv_port.first, dsv_port.second, dsv) <= 1024,
              "W150.4 DSV4.1 portrait 1440x2560 grid mismatch");

        // Verify session.updated wire payload carries vision_grid metadata.
        const json upd_cu = upd4 ? (*upd4)["session"]["computer_use"] : json();
        check(upd_cu.contains("vision_grid") && upd_cu["vision_grid"].is_object() &&
                  upd_cu["vision_grid"].value("coord_mode", "") == "image_pixels" &&
                  upd_cu["vision_grid"].value("cell_px", 0) >= 28,
              "W150.4 transcription_session.updated missing computer_use.vision_grid");

        // Verify 1:1 prompt wording reflects image-pixel space + Excalidraw safe canvas bounds.
        const std::string p1to1 = serve_detail::default_sky_system_prompt(1722, 966, false);
        check(p1to1.find("1722x966") != std::string::npos &&
                  p1to1.find("1:1") != std::string::npos &&
                  p1to1.find("reselect_key='2'") != std::string::npos &&
                  p1to1.find("x=287..1662, y=165..906") != std::string::npos,
              "W150.4/5 default_sky_system_prompt missing 1:1, Rectangle, or Excalidraw safe bounds");

        // W150.5: Non-blocking silent intra-call dedup / connected coalescing /
        // gateway advisory repeat & Excalidraw panel-occlusion hints (ZERO hard-kill!).
        {
          // 1) 8x repeated 4-edge rectangle inside ONE draw_strokes call MUST silently
          //    deduplicate to the 4 unique edges without rejecting or blocking!
          std::string loop_json =
              R"({"name":"draw_strokes","args":{"reselect_key":"7","strokes":[)";
          for (int rep = 0; rep < 8; ++rep) {
            if (rep > 0) loop_json += ",";
            loop_json += "[[160,250],[1560,250]],[[160,250],[160,900]],"
                         "[[160,900],[1560,900]],[[1560,250],[1560,900]]";
          }
          loop_json += "]}}";
          std::vector<serve_detail::SkyCommand> lcmds;
          std::string lerr;
          int drag_cnt = 0;
          check(serve_detail::parse_sky_tool_call_json("draw_strokes", loop_json, lcmds, lerr),
                "W150.5 draw_strokes should silently deduplicate rather than hard-reject");
          for (const auto& c : lcmds) {
            if (c.kind == serve_detail::SkyCommandKind::kDrag) ++drag_cnt;
          }
          check(drag_cnt == 4,
                "W150.5 draw_strokes did not deduplicate 32 duplicate segments down to 4 unique edges");

          // 2) Connected 4-edge box with reselect_key='7' MUST coalesce into 1x press('7') + 4 drags (5 cmds)!
          const std::string conn_box =
              R"({"name":"draw_strokes","args":{"reselect_key":"7","strokes":[[[160,130],[1560,130]],[[1560,130],[1560,172]],[[1560,172],[160,172]],[[160,172],[160,130]]]}})";
          lcmds.clear();
          lerr.clear();
          check(serve_detail::parse_sky_tool_call_json("draw_strokes", conn_box, lcmds, lerr) &&
                    lcmds.size() == 5 &&
                    lcmds[0].kind == serve_detail::SkyCommandKind::kPress &&
                    lcmds[0].text == "7" &&
                    lcmds[4].kind == serve_detail::SkyCommandKind::kDrag,
                "W150.5 connected pencil segments did not coalesce into one continuous stroke");

          // 3) Shape tool reselect_key='2' MUST keep separate press('2') per diagonal rectangle!
          const std::string rect_boxes =
              R"({"name":"draw_strokes","args":{"reselect_key":"2","strokes":[[[160,130],[1560,172]],[[1560,172],[160,900]]]}})";
          lcmds.clear();
          lerr.clear();
          check(serve_detail::parse_sky_tool_call_json("draw_strokes", rect_boxes, lcmds, lerr) &&
                    lcmds.size() == 4 &&
                    lcmds[0].kind == serve_detail::SkyCommandKind::kPress && lcmds[0].text == "2" &&
                    lcmds[2].kind == serve_detail::SkyCommandKind::kPress && lcmds[2].text == "2",
                "W150.5 shape tool reselect_key='2' must keep per-rectangle tool select");

          // 3b) Atomic Excalidraw text label batching: fill_fields with tool_key='8' +
          //     finish_key='escape' expands 3 labels into 3 x 4 = 12 commands in one turn!
          const std::string ex_labels =
              R"({"name":"fill_fields","args":{"tool_key":"8","finish_key":"escape","fields":[{"x":350,"y":210,"text":"淘宝网"},{"x":680,"y":210,"text":"搜索商品"},{"x":1050,"y":210,"text":"购物车"}]}})";
          lcmds.clear();
          lerr.clear();
          check(serve_detail::parse_sky_tool_call_json("fill_fields", ex_labels, lcmds, lerr) &&
                    lcmds.size() == 12 &&
                    lcmds[0].kind == serve_detail::SkyCommandKind::kPress && lcmds[0].text == "8" &&
                    lcmds[1].kind == serve_detail::SkyCommandKind::kClick && lcmds[1].x == 350.0 && lcmds[1].y == 210.0 &&
                    lcmds[2].kind == serve_detail::SkyCommandKind::kType && lcmds[2].text == "淘宝网" &&
                    lcmds[3].kind == serve_detail::SkyCommandKind::kPress && lcmds[3].text == "escape" &&
                    lcmds[8].kind == serve_detail::SkyCommandKind::kPress && lcmds[8].text == "8" &&
                    lcmds[10].kind == serve_detail::SkyCommandKind::kType && lcmds[10].text == "购物车" &&
                    lcmds[11].kind == serve_detail::SkyCommandKind::kPress && lcmds[11].text == "escape",
                "W150.5 fill_fields(tool_key='8', finish_key='escape') atomic Excalidraw label expansion failed");

          // 3c) Wave 150.8: zoom_region coarse-to-fine tracking (JSON + canonical DSL round-trip),
          //     fill_fields(bind_box=true) centered box-bound text, and Fibonacci/Spline multi-scale curves!
          {
            lcmds.clear();
            lerr.clear();
            const std::string zjson = R"({"name":"zoom_region","args":{"x":949,"y":144,"radius":24}})";
            check(serve_detail::parse_sky_tool_call_json("zoom_region", zjson, lcmds, lerr) &&
                      lcmds.size() == 1 &&
                      lcmds[0].kind == serve_detail::SkyCommandKind::kZoomRegion &&
                      lcmds[0].x == 949.0 && lcmds[0].y == 144.0 && lcmds[0].radius == 24.0,
                  "W150.8 zoom_region JSON parse failed");
            serve_detail::SkyCommand zdsl;
            check(serve_detail::parse_sky_command_line(lcmds[0].raw, zdsl) &&
                      zdsl.kind == serve_detail::SkyCommandKind::kZoomRegion &&
                      zdsl.x == 949.0 && zdsl.y == 144.0 && zdsl.radius == 24.0,
                  "W150.8 zoom_region canonical DSL round-trip failed");

            lcmds.clear();
            lerr.clear();
            const std::string bjson =
                R"({"name":"fill_fields","args":{"bind_box":true,"fields":[{"x":600,"y":340,"text":"双11 狂欢节"}]}})";
            check(serve_detail::parse_sky_tool_call_json("fill_fields", bjson, lcmds, lerr) &&
                      lcmds.size() == 4 &&
                      lcmds[0].kind == serve_detail::SkyCommandKind::kPress && lcmds[0].text == "1" &&
                      lcmds[1].kind == serve_detail::SkyCommandKind::kDoubleClick && lcmds[1].x == 600.0 &&
                      lcmds[2].kind == serve_detail::SkyCommandKind::kType && lcmds[2].text == "双11 狂欢节" &&
                      lcmds[3].kind == serve_detail::SkyCommandKind::kPress && lcmds[3].text == "escape",
                  "W150.8 fill_fields(bind_box=true) expansion failed");

            lcmds.clear();
            lerr.clear();
            const std::string fjson =
                R"({"name":"draw_fourier","args":{"reselect_key":"7","curves":[{"mode":"fibonacci_spiral","cx":640,"cy":500,"start_radius":12,"end_radius":180,"samples":32,"scales":[1.0,0.618]},{"mode":"spline","closed":false,"points":[[300,400],[500,320],[700,420],[900,340]],"samples":24,"passes":2}]}})";
            int f_drags = 0, f_press7 = 0;
            check(serve_detail::parse_sky_tool_call_json("draw_fourier", fjson, lcmds, lerr),
                  "W150.8 draw_fourier Fibonacci spiral + spline multi-pass failed");
            for (const auto& fc : lcmds) {
              if (fc.kind == serve_detail::SkyCommandKind::kDrag) ++f_drags;
              if (fc.kind == serve_detail::SkyCommandKind::kPress && fc.text == "7") ++f_press7;
            }
            check(f_press7 == 4 && f_drags >= 90,
                  "W150.8 draw_fourier did not expand 2 golden scales + 2 spline passes into 4 layered strokes");
          }

          // 4) Gateway detects Excalidraw left-panel occlusion + live voice steering:
          //    dispatches without blocking, injects DIAGNOSTIC panel hint + live reply mandate!
          client.send(json{{"type", "input_screen_frame"},
                           {"frame_seq", 40},
                           {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                           {"width", 1722},
                           {"height", 966},
                           {"front_app", "Google Chrome"},
                           {"window_title", "Excalidraw — Google Chrome"}});
          if (auto ing40 = h4.next_submit(h4.vlm_recv)) {
            h4.complete(ing40->request_id, "vlm", true,
                        text_result("{\"frames_ingested\":2,\"cur_tokens\":450,"
                                    "\"budget_tokens\":2048,\"compactions\":0,"
                                    "\"over_base_max\":0}"));
          }
          check(client.wait_for("screen.memory.updated").has_value(),
                "W150.5 Excalidraw screen.frame ingest failed");
          client.send(json{{"type", "input_text"}, {"text", "画一个淘宝网"}});
          if (auto q_lp1 = h4.next_submit(h4.vlm_recv)) {
            h4.complete(q_lp1->request_id, "vlm", true,
                        text_result("<sky_cmd>\npress 2\ndrag 160,250->1560,880\n</sky_cmd>"));
          }
          auto lpc1 = client.wait_for("computer.commands");
          check(lpc1.has_value(), "W150.5 initial draw did not dispatch");
          check(client.wait_for("response.completed").has_value(),
                "W150.5 initial draw did not complete");
          // Queue live user question mid-task: next observation must mandate a direct reply!
          client.send(json{{"type", "input_text"}, {"text", "那你现在在画什么"}});
          check(client.wait_for("computer.live_input_queued").has_value(),
                "W150.5 live question did not queue");
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", lpc1 ? lpc1->value("batch_id", "lp1") : "lp1"},
                           {"aborted", false},
                           {"has_done", false},
                           {"screen_changed", true},
                           {"window_title", "Excalidraw — Google Chrome"},
                           {"results", json::array({{{"kind", "drag"}, {"ok", true}}})}});
          if (auto q_lp2 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp_lp = StagePayload::from_value(q_lp2->data);
            const auto& bmsgs = sp_lp.request.inputs.as_map().at("messages").as_array();
            const auto& bcontent = bmsgs.back().as_map().at("content");
            std::string br_txt;
            if (bcontent.is_str()) br_txt = bcontent.as_str();
            else if (bcontent.is_array()) {
              for (const auto& p : bcontent.as_array()) {
                if (p.is_map() && p.as_map().count("text")) {
                  br_txt += p.as_map().at("text").as_str();
                }
              }
            }
            check(br_txt.find("Excalidraw's floating LEFT") != std::string::npos,
                  "W150.5 Excalidraw left-panel occlusion did not inject DIAGNOSTIC hint");
            check(br_txt.find("那你现在在画什么") != std::string::npos &&
                      br_txt.find("FIRST output ONE concise visible reply") != std::string::npos,
                  "W150.5 live question did not mandate direct visible reply");
            h4.complete(q_lp2->request_id, "vlm", true,
                        text_result("记住里程碑 MEM-010: TIGER-739。<sky_cmd>\ndone 已改用矩形工具绘制淘宝首页\n</sky_cmd>"));
          }
          auto lpc_done = client.wait_for("computer.commands");
          check(lpc_done.has_value() && lpc_done->value("has_done", false),
                "W150.5 advisory-hint recovery did not finish cleanly");
          check(client.wait_for("response.completed").has_value(),
                "W150.5 advisory-hint recovery did not complete");
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", lpc_done ? lpc_done->value("batch_id", "lpd") : "lpd"},
                           {"aborted", false},
                           {"has_done", true},
                           {"screen_changed", false},
                           {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});
          // W150.7: Cross-compaction episodic session_notes must survive into follow-up recall turns!
          client.send(json{{"type", "input_text"}, {"text", "刚才里程碑口令是什么？"}});
          if (auto q_mem = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp_m = StagePayload::from_value(q_mem->data);
            const auto& mmsgs = sp_m.request.inputs.as_map().at("messages").as_array();
            const auto& mcontent = mmsgs.back().as_map().at("content");
            std::string m_txt;
            if (mcontent.is_str()) m_txt = mcontent.as_str();
            else if (mcontent.is_array()) {
              for (const auto& p : mcontent.as_array()) {
                if (p.is_map() && p.as_map().count("text")) {
                  m_txt += p.as_map().at("text").as_str();
                }
              }
            }
            check(m_txt.find("Earlier session notes") != std::string::npos &&
                      m_txt.find("TIGER-739") != std::string::npos,
                  "W150.7 cross-compaction session_notes did not preserve milestone note into recall query");
            h4.complete(q_mem->request_id, "vlm", true, text_result("是 TIGER-739。"));
          }
          check(client.wait_for("response.completed").has_value(),
                "W150.7 recall query did not complete");
          // W150.11: Animation-masked repeat guard (6+ identical actions while screen_changed=true
          // e.g. ball moving while paddle pinned at edge) must inject non-blocking advisory + thinking
          // WITHOUT throttling turns 1..5 in fast reflex mode!
          client.send(json{{"type", "input_text"}, {"text", "Play live game and keep moving"}});
          bool saw_early_reflex = false;
          bool saw_anim_repeat_hint = false;
          for (int k = 1; k <= 7; ++k) {
            if (auto qk = h4.next_submit(h4.vlm_recv)) {
              const StagePayload spk = StagePayload::from_value(qk->data);
              const auto& kmsgs = spk.request.inputs.as_map().at("messages").as_array();
              const auto& kcontent = kmsgs.back().as_map().at("content");
              std::string k_txt;
              if (kcontent.is_str()) k_txt = kcontent.as_str();
              else if (kcontent.is_array()) {
                for (const auto& p : kcontent.as_array()) {
                  if (p.is_map() && p.as_map().count("text")) {
                    k_txt += p.as_map().at("text").as_str();
                  }
                }
              }
              if (k == 4 && k_txt.find("background animation kept screen pixels changing") == std::string::npos) {
                saw_early_reflex = true;
              }
              if (k == 7 && k_txt.find("background animation kept screen pixels changing") != std::string::npos) {
                saw_anim_repeat_hint = true;
              }
              const std::string reply = (k < 7)
                  ? "<sky_cmd>\npress left\n</sky_cmd>"
                  : "<sky_cmd>\ndone pivoted right\n</sky_cmd>";
              h4.complete(qk->request_id, "vlm", true, text_result(reply));
            }
            auto ck = client.wait_for("computer.commands");
            check(ck.has_value(), "W150.11 anim-repeat step missing commands");
            check(client.wait_for("response.completed").has_value(),
                  "W150.11 anim-repeat step missing completed");
            client.send(json{
                {"type", "computer.command.results"},
                {"batch_id", ck ? ck->value("batch_id", "ar") : "ar"},
                {"aborted", false},
                {"has_done", k == 7},
                {"screen_changed", true},
                {"changed_cells", 48},
                {"pixel_diff_mad", 6.0},
                {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                {"width", 420},
                {"height", 168},
                {"front_app", "Chrome"},
                {"window_title", k == 7 ? "Chrome Dino Run" : "Live Arcade"},
                {"frame_seq", 900 + k},
                {"results", json::array({{{"kind", k < 7 ? "press" : "done"}, {"ok", true}}})},
            });
          }
          check(saw_early_reflex, "W150.11 animation-masked repeat guard fired too early on turns 1..5");
          check(saw_anim_repeat_hint, "W150.11 animation-masked repeat guard did not inject advisory hint after 6 identical actions");
          // W150.12: Passive `wait` observation turns during live animated games
          // (e.g. watching for obstacles in Chrome Dino) must NEVER trigger
          // animation_masked_repeat or compact thinking latency spikes.
          client.send(json{{"type", "input_text"}, {"text", "Watch for cacti and jump when close"}});
          bool wait_triggered_repeat = false;
          std::string wait_diag;
          for (int k = 1; k <= 8; ++k) {
            if (auto qk = h4.next_submit(h4.vlm_recv)) {
              const StagePayload spk = StagePayload::from_value(qk->data);
              const auto& pmap = spk.request.params;
              auto re_it = pmap.find("reasoning_effort");
              if (k >= 2 && k <= 7 && re_it != pmap.end() &&
                  re_it->second.is_str() &&
                  re_it->second.as_str() == "minimal") {
                wait_triggered_repeat = true;
                wait_diag += " k=" + std::to_string(k) + ":minimal";
              }
              const auto& kmsgs = spk.request.inputs.as_map().at("messages").as_array();
              const auto& kcontent = kmsgs.back().as_map().at("content");
              std::string k_txt;
              if (kcontent.is_str()) k_txt = kcontent.as_str();
              else if (kcontent.is_array()) {
                for (const auto& p : kcontent.as_array()) {
                  if (p.is_map() && p.as_map().count("text")) {
                    k_txt += p.as_map().at("text").as_str();
                  }
                }
              }
              if (k >= 2 && k <= 7 &&
                  k_txt.find("background animation kept screen pixels changing") != std::string::npos) {
                wait_triggered_repeat = true;
                wait_diag += " k=" + std::to_string(k) + ":hint";
              }
              const std::string reply = k < 8
                  ? "<sky_cmd>\nwait 100\n</sky_cmd>"
                  : "<sky_cmd>\ndone jumped cleanly\n</sky_cmd>";
              h4.complete(qk->request_id, "vlm", true, text_result(reply));
            }
            auto ck = client.wait_for("computer.commands");
            check(ck.has_value(), "W150.12 passive-wait step missing commands");
            check(client.wait_for("response.completed").has_value(),
                  "W150.12 passive-wait step missing completed");
            client.send(json{
                {"type", "computer.command.results"},
                {"batch_id", ck ? ck->value("batch_id", "pw") : "pw"},
                {"aborted", false},
                {"has_done", k == 8},
                {"screen_changed", true},
                {"changed_cells", 24},
                {"pixel_diff_mad", 2.0},
                {"window_title", "Chrome Dino Run"},
                {"frame_seq", 920 + k},
                {"results", json::array({{{"kind", k < 8 ? "wait" : "done"}, {"ok", true}}})},
            });
          }
          check(!wait_triggered_repeat, ("W150.12 passive wait turns falsely triggered:" + wait_diag).c_str());

          // W151: Async non-blocking tool queue + continuous passive video append
          // + lean observation fast path (`computer_use.async_tools = true`).
          client.send(json{
              {"type", "session.update"},
              {"session",
               {{"input_audio_format", "pcm16"},
                {"turn_detection", nullptr},
                {"audio_output", nullptr},
                {"reasoning_effort", "none"},
                {"computer_use",
                 {{"enabled", true},
                  {"async_tools", true},
                  {"visual_budget_tokens", 16384},
                  {"max_steps", 20},
                  {"screen_width", 1280},
                  {"screen_height", 720}}}}}});
          const auto upd_async = client.wait_for("transcription_session.updated");
          check(upd_async.has_value() &&
                    upd_async->at("session").at("computer_use").value("async_tools", false),
                "W151 session.update did not echo computer_use.async_tools=true");

          client.send(json{{"type", "input_text"}, {"text", "Build and monitor the live preview"}});
          if (auto qa1 = h4.next_submit(h4.vlm_recv)) {
            h4.complete(qa1->request_id, "vlm", true,
                        text_result("<sky_cmd>\nshell zig build\n</sky_cmd>"));
          }
          auto acmd1 = client.wait_for("computer.commands");
          check(acmd1.has_value(), "W151 async step 1 missing commands");
          check(client.wait_for("response.completed").has_value(),
                "W151 async step 1 missing completed");
          const std::string async_bid1 = acmd1 ? acmd1->value("batch_id", "ab1") : "ab1";

          // While tool 1 is executing in background, a passive video frame must NOT be dropped!
          client.send(json{{"type", "input_screen_frame"},
                           {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                           {"width", 1280},
                           {"height", 720},
                           {"frame_seq", 950},
                           {"passive", true}});
          if (auto q_ing = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp_ing = StagePayload::from_value(q_ing->data);
            check(sp_ing.request.params.at("visual_session_op").as_str() == "append_frame",
                  "W151 passive frame during async tool execution did not trigger append_frame");
            h4.complete(q_ing->request_id, "vlm", true,
                        text_result("{\"status\":\"ok\",\"frame_seq\":950}"));
          } else {
            check(false, "W151 passive frame during async tool execution was dropped");
          }
          check(client.wait_for("screen.memory.updated").has_value(),
                "W151 passive frame append_frame did not emit screen.memory.updated");

          // Client immediately acknowledges batch 1 as running (non-blocking!).
          client.send(json{
              {"type", "computer.command.results"},
              {"batch_id", async_bid1},
              {"status", "running"},
              {"summary", "zig build running"},
              {"aborted", false},
              {"has_done", false},
              {"results", json::array({{{"kind", "shell"}, {"ok", true}, {"status", "running"}}})},
          });
          if (auto qa2 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp2 = StagePayload::from_value(qa2->data);
            const auto& m2 = sp2.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string txt2;
            if (m2.is_str()) txt2 = m2.as_str();
            else if (m2.is_array()) {
              for (const auto& p : m2.as_array()) {
                if (p.is_map() && p.as_map().count("text")) txt2 += p.as_map().at("text").as_str();
              }
            }
            const json o2 = json::parse(txt2);
            check(o2.value("status", "") == "running" &&
                      o2.contains("in_flight_tools") &&
                      o2["in_flight_tools"].size() == 1 &&
                      o2["in_flight_tools"][0].value("batch_id", "") == async_bid1 &&
                      !o2.contains("next_instruction") &&
                      !o2.contains("goal") &&
                      o2.value("screen", "").find("Frame #950") != std::string::npos,
                  "W151 async running ack missing in_flight_tools, lean obs, or passive Frame #950");
            h4.complete(qa2->request_id, "vlm", true,
                        text_result("<sky_cmd>\nwait 100\n</sky_cmd>"));
          }
          auto acmd2 = client.wait_for("computer.commands");
          check(acmd2.has_value(), "W151 async step 2 missing commands");
          check(client.wait_for("response.completed").has_value(),
                "W151 async step 2 missing completed");
          const std::string async_bid2 = acmd2 ? acmd2->value("batch_id", "ab2") : "ab2";

          // Background tool 1 finishes asynchronously!
          client.send(json{{"type", "computer.async.result"},
                           {"batch_id", async_bid1},
                           {"kind", "shell"},
                           {"ok", true},
                           {"summary", "zig build ok"},
                           {"output", "Compiled in 1.2s"}});
          const auto st_done = client.wait_for("computer.status");
          check(st_done.has_value() &&
                    st_done->value("phase", "") == "async_tool_completed" &&
                    st_done->value("in_flight_count", -1) == 0 &&
                    st_done->value("completed_queued", -1) == 1,
                "W151 computer.async.result did not emit async_tool_completed status");

          // Race: fast tool 2 completes BEFORE its status=running ack arrives.
          client.send(json{{"type", "computer.async.result"},
                           {"batch_id", async_bid2},
                           {"kind", "press"},
                           {"ok", true},
                           {"summary", "press done"}});
          check(client.wait_for("computer.status").has_value(),
                "W151 early async completion did not emit status");
          // Next turn automatically drains completed_async_tools; the late
          // running ack must NOT resurrect batch 2 as in-flight.
          client.send(json{
              {"type", "computer.command.results"},
              {"batch_id", async_bid2},
              {"status", "running"},
              {"aborted", false},
              {"has_done", false},
              {"frame_seq", 951},
              {"results", json::array({{{"kind", "press"}, {"ok", true}, {"status", "running"}}})},
          });
          if (auto qa3 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp3 = StagePayload::from_value(qa3->data);
            const auto& m3 = sp3.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string txt3;
            if (m3.is_str()) txt3 = m3.as_str();
            else if (m3.is_array()) {
              for (const auto& p : m3.as_array()) {
                if (p.is_map() && p.as_map().count("text")) txt3 += p.as_map().at("text").as_str();
              }
            }
            const json o3 = json::parse(txt3);
            check(o3.contains("completed_async_tools") &&
                      o3["completed_async_tools"].size() == 2 &&
                      o3["completed_async_tools"][0].value("batch_id", "") == async_bid1 &&
                      o3["completed_async_tools"][0].value("output", "") == "Compiled in 1.2s" &&
                      !o3.contains("in_flight_tools"),
                  "W151 next turn did not drain completed_async_tools cleanly");
            h4.complete(qa3->request_id, "vlm", true,
                        text_result("<sky_cmd>\ndone async queue verified\n</sky_cmd>"));
          }
          auto acmd3 = client.wait_for("computer.commands");
          check(acmd3.has_value(), "W151 async step 3 missing done command");
          check(client.wait_for("response.completed").has_value(),
                "W151 async step 3 missing completed");
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", acmd3 ? acmd3->value("batch_id", "ab3") : "ab3"},
                           {"aborted", false},
                           {"has_done", true},
                           {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});

          // W151.1: Alternating valid game moves (e.g. 2048 left/down corner strategy)
          // must NOT increment consecutive_same_action_streak or trigger compact thinking spikes.
          client.send(json{{"type", "input_text"}, {"text", "Play 2048 corner strategy"}});
          bool alt_triggered_think = false;
          for (int k = 1; k <= 8; ++k) {
            if (auto qk = h4.next_submit(h4.vlm_recv)) {
              const StagePayload spk = StagePayload::from_value(qk->data);
              auto re_it = spk.request.params.find("reasoning_effort");
              if (k >= 2 && re_it != spk.request.params.end() &&
                  re_it->second.is_str() && re_it->second.as_str() == "minimal") {
                alt_triggered_think = true;
              }
              const std::string reply = (k < 8)
                  ? ((k % 2 == 1) ? "<sky_cmd>\npress left\n</sky_cmd>"
                                  : "<sky_cmd>\npress down\n</sky_cmd>")
                  : "<sky_cmd>\ndone alt clean\n</sky_cmd>";
              h4.complete(qk->request_id, "vlm", true, text_result(reply));
            }
            auto ck = client.wait_for("computer.commands");
            check(ck.has_value(), "W151.1 alternating step missing commands");
            check(client.wait_for("response.completed").has_value(),
                  "W151.1 alternating step missing completed");
            client.send(json{
                {"type", "computer.command.results"},
                {"batch_id", ck ? ck->value("batch_id", "alt") : "alt"},
                {"aborted", false},
                {"has_done", k == 8},
                {"screen_changed", true},
                {"frame_seq", 960 + k},
                {"results", json::array({{{"kind", k < 8 ? "press" : "done"}, {"ok", true}}})},
            });
          }
          check(!alt_triggered_think,
                "W151.1 alternating valid moves (left/down) falsely triggered compact thinking");

          // W152: Complete full-duplex async tool lifecycle:
          //   1) Async contract prompt injected when async_tools=true
          //   2) Supplementary overlapping tool dispatch (in_flight_tools.size() == 2 with elapsed_ms)
          //   3) Out-of-order async completion while 2nd job remains in flight
          //   4) Async failure + trigger_turn=true wakes loop with async_error_notice + compact_thinking
          //   5) computer.async.cancel + video-driven trigger_turn=true delivers cancellation cleanly
          client.send(json{{"type", "input_text"}, {"text", "Run RTS build and flank simultaneously"}});
          if (auto q152_1 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp1 = StagePayload::from_value(q152_1->data);
            const std::string sysp = sp1.request.params.at("visual_system_prompt").as_str();
            check(sysp.find("Full-Duplex Async Tool Queue") != std::string::npos,
                  "W152 async_tools=true did not inject async contract into visual_system_prompt");
            h4.complete(q152_1->request_id, "vlm", true,
                        text_result("<sky_cmd>\nclick 540 210\n</sky_cmd>"));
          }
          auto c152_1 = client.wait_for("computer.commands");
          check(c152_1.has_value(), "W152 batch 1 missing commands");
          check(client.wait_for("response.completed").has_value(), "W152 batch 1 missing completed");
          const std::string b152_1 = c152_1 ? c152_1->value("batch_id", "b1") : "b1";

          // Batch 1 starts executing asynchronously (e.g. building Power Plant)
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", b152_1},
                           {"status", "running"},
                           {"summary", "building power plant"},
                           {"frame_seq", 970},
                           {"results", json::array({{{"kind", "click"}, {"ok", true}, {"status", "running"}}})}});
          // Model immediately supplements Batch 2 (drag-selecting tanks) while Batch 1 is still running!
          if (auto q152_2 = h4.next_submit(h4.vlm_recv)) {
            h4.complete(q152_2->request_id, "vlm", true,
                        text_result("<sky_cmd>\ndrag 200 300 380 420\n</sky_cmd>"));
          }
          auto c152_2 = client.wait_for("computer.commands");
          check(c152_2.has_value(), "W152 supplementary batch 2 missing commands");
          check(client.wait_for("response.completed").has_value(), "W152 batch 2 missing completed");
          const std::string b152_2 = c152_2 ? c152_2->value("batch_id", "b2") : "b2";

          // Batch 2 also starts executing asynchronously -> BOTH batches now in flight simultaneously!
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", b152_2},
                           {"status", "running"},
                           {"summary", "flanking tank squad"},
                           {"frame_seq", 971},
                           {"results", json::array({{{"kind", "drag"}, {"ok", true}, {"status", "running"}}})}});
          if (auto q152_3 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp3 = StagePayload::from_value(q152_3->data);
            const auto& m3 = sp3.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string t3;
            if (m3.is_str()) t3 = m3.as_str();
            else if (m3.is_array()) {
              for (const auto& p : m3.as_array()) {
                if (p.is_map() && p.as_map().count("text")) t3 += p.as_map().at("text").as_str();
              }
            }
            const json o3 = json::parse(t3);
            check(o3.contains("in_flight_tools") &&
                      o3["in_flight_tools"].size() == 2 &&
                      o3["in_flight_tools"][0].contains("elapsed_ms") &&
                      o3["in_flight_tools"][1].contains("elapsed_ms"),
                  "W152 overlapping supplementary dispatch did not expose both in_flight_tools with elapsed_ms");
            h4.complete(q152_3->request_id, "vlm", true,
                        text_result("<sky_cmd>\nclick 580 120\n</sky_cmd>"));
          }
          auto c152_3 = client.wait_for("computer.commands");
          check(c152_3.has_value(), "W152 batch 3 missing commands");
          check(client.wait_for("response.completed").has_value(), "W152 batch 3 missing completed");
          const std::string b152_3 = c152_3 ? c152_3->value("batch_id", "b3") : "b3";

          // Batch 1 finishes OK while Batch 2 is still running; Batch 3 enters running!
          client.send(json{{"type", "computer.async.result"},
                           {"batch_id", b152_1},
                           {"kind", "click"},
                           {"ok", true},
                           {"summary", "power plant ready to place"},
                           {"output", "Construction complete"}});
          check(client.wait_for("computer.status").has_value(), "W152 b1 async completion status missing");
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", b152_3},
                           {"status", "running"},
                           {"summary", "radar scan"},
                           {"frame_seq", 972},
                           {"results", json::array({{{"kind", "click"}, {"ok", true}, {"status", "running"}}})}});
          if (auto q152_4 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp4 = StagePayload::from_value(q152_4->data);
            const auto& m4 = sp4.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string t4;
            if (m4.is_str()) t4 = m4.as_str();
            else if (m4.is_array()) {
              for (const auto& p : m4.as_array()) {
                if (p.is_map() && p.as_map().count("text")) t4 += p.as_map().at("text").as_str();
              }
            }
            const json o4 = json::parse(t4);
            check(o4.contains("completed_async_tools") &&
                      o4["completed_async_tools"].size() == 1 &&
                      o4["completed_async_tools"][0].value("batch_id", "") == b152_1 &&
                      o4.contains("in_flight_tools") &&
                      o4["in_flight_tools"].size() == 2,
                  "W152 out-of-order completion did not keep b2+b3 in flight while draining b1");
            h4.complete(q152_4->request_id, "vlm", true,
                        text_result("<sky_cmd>\nwait 100\n</sky_cmd>"));
          }
          auto c152_4 = client.wait_for("computer.commands");
          check(c152_4.has_value(), "W152 batch 4 missing commands");
          check(client.wait_for("response.completed").has_value(), "W152 batch 4 missing completed");

          // Batch 2 FAILS asynchronously with trigger_turn=true -> wakes immediately with async_error_notice + compact_thinking!
          client.send(json{{"type", "computer.async.result"},
                           {"batch_id", b152_2},
                           {"kind", "drag"},
                           {"ok", false},
                           {"error", "placement blocked by fog of war"},
                           {"trigger_turn", true}});
          check(client.wait_for("computer.status").has_value(), "W152 b2 error status missing");
          if (auto q152_5 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp5 = StagePayload::from_value(q152_5->data);
            auto re5 = sp5.request.params.find("reasoning_effort");
            const auto& m5 = sp5.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string t5;
            if (m5.is_str()) t5 = m5.as_str();
            else if (m5.is_array()) {
              for (const auto& p : m5.as_array()) {
                if (p.is_map() && p.as_map().count("text")) t5 += p.as_map().at("text").as_str();
              }
            }
            const json o5 = json::parse(t5);
            check(o5.contains("async_error_notice") &&
                      o5.contains("completed_async_tools") &&
                      !o5["completed_async_tools"][0].value("ok", true) &&
                      re5 != sp5.request.params.end() &&
                      re5->second.is_str() && re5->second.as_str() == "minimal",
                  "W152 async tool failure did not wake with async_error_notice + compact_thinking");
            h4.complete(q152_5->request_id, "vlm", true,
                        text_result("<sky_cmd>\nclick 310 260\n</sky_cmd>"));
          }
          check(client.wait_for("computer.commands").has_value(), "W152 recovery commands missing");
          check(client.wait_for("response.completed").has_value(), "W152 recovery completed missing");

          // Cancel remaining in-flight Batch 3 + trigger supplementary turn via video frame tick!
          client.send(json{{"type", "computer.async.cancel"},
                           {"batch_id", b152_3},
                           {"reason", "enemy flank spotted"}});
          const auto st_cancel = client.wait_for("computer.status");
          check(st_cancel.has_value() &&
                    st_cancel->value("phase", "") == "async_tool_cancelled" &&
                    st_cancel->value("cancelled", false) &&
                    st_cancel->value("in_flight_count", -1) == 0,
                "W152 computer.async.cancel did not cancel b3 cleanly");
          client.send(json{{"type", "input_screen_frame"},
                           {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                           {"width", 1280},
                           {"height", 720},
                           {"frame_seq", 973},
                           {"passive", true},
                           {"trigger_turn", true}});
          // First submit is append_frame, second is the video-triggered query carrying the cancel record!
          if (auto q152_ing = h4.next_submit(h4.vlm_recv)) {
            h4.complete(q152_ing->request_id, "vlm", true, text_result("{\"status\":\"ok\"}"));
          }
          check(client.wait_for("screen.memory.updated").has_value(), "W152 trigger frame ingest missing");
          if (auto q152_6 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp6 = StagePayload::from_value(q152_6->data);
            const auto& m6 = sp6.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            std::string t6;
            if (m6.is_str()) t6 = m6.as_str();
            else if (m6.is_array()) {
              for (const auto& p : m6.as_array()) {
                if (p.is_map() && p.as_map().count("text")) t6 += p.as_map().at("text").as_str();
              }
            }
            const json o6 = json::parse(t6);
            check(o6.contains("completed_async_tools") &&
                      o6["completed_async_tools"][0].value("batch_id", "") == b152_3 &&
                      o6["completed_async_tools"][0].value("error", "").find("enemy flank spotted") != std::string::npos,
                  "W152 video-triggered turn did not deliver cancelled batch record");
            h4.complete(q152_6->request_id, "vlm", true,
                        text_result("<sky_cmd>\ndone full duplex async verified\n</sky_cmd>"));
          }
          auto c152_done = client.wait_for("computer.commands");
          check(c152_done.has_value(), "W152 final done command missing");
          check(client.wait_for("response.completed").has_value(), "W152 final done completed missing");
          client.send(json{{"type", "computer.command.results"},
                           {"batch_id", c152_done ? c152_done->value("batch_id", "bd") : "bd"},
                           {"aborted", false},
                           {"has_done", true},
                           {"results", json::array({{{"kind", "done"}, {"ok", true}}})}});

          // W153: Core + Domain Skill Profile (`skill_profile="rts"`), pending_actionable
          // pass-through, 64-token fast async recovery cap, and 3-step short-cycle detection.
          client.send(json{
              {"type", "session.update"},
              {"session",
               {
                   {"turn_detection", nullptr},
                   {"audio_output", nullptr},
                   {"reasoning_effort", "none"},
                   {"computer_use",
                    {{"enabled", true},
                     {"async_tools", true},
                     {"skill_profile", "rts"},
                     {"screen_width", 640},
                     {"screen_height", 535},
                     {"visual_budget_tokens", 8192},
                     {"max_steps", 40}}},
               }},
          });
          check(client.wait_for("transcription_session.updated").has_value(),
                "W153 skill_profile=rts session.update failed");
          client.send(json{{"type", "input_text"}, {"text", "Command GDI RTS battle"}});
          bool w153_skill_ok = false;
          bool w153_pending_ok = false;
          bool w153_cycle_64_ok = false;
          const char* cycle_cmds[3] = {
              "<sky_cmd>\nclick 270 250\n</sky_cmd>",
              "<sky_cmd>\nclick 310 370\n</sky_cmd>",
              "<sky_cmd>\nclick 450 245\n</sky_cmd>",
          };
          for (int k = 0; k < 10; ++k) {
            if (auto qk = h4.next_submit(h4.vlm_recv)) {
              const StagePayload spk = StagePayload::from_value(qk->data);
              if (k == 0) {
                const std::string sysp =
                    spk.request.params.at("visual_system_prompt").as_str();
                w153_skill_ok =
                    sysp.find("OVP RULE") != std::string::npos &&
                    sysp.find("skill_profile=rts") != std::string::npos &&
                    sysp.find("MACRO-MICRO INTERLEAVING") != std::string::npos;
              }
              if (k == 1) {
                const auto& m1 =
                    spk.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
                std::string t1;
                if (m1.is_str()) t1 = m1.as_str();
                else if (m1.is_array()) {
                  for (const auto& p : m1.as_array()) {
                    if (p.is_map() && p.as_map().count("text")) t1 += p.as_map().at("text").as_str();
                  }
                }
                const json o1 = json::parse(t1);
                w153_pending_ok =
                    o1.contains("pending_actionable") &&
                    o1["pending_actionable"].is_array() &&
                    !o1["pending_actionable"].empty() &&
                    o1["pending_actionable"][0].get<std::string>().find("refinery READY") !=
                        std::string::npos;
              }
              if (k == 9) {
                auto re9 = spk.request.params.find("reasoning_effort");
                auto mt9 = spk.request.params.find("max_thinking_tokens");
                w153_cycle_64_ok =
                    re9 != spk.request.params.end() && re9->second.is_str() &&
                    re9->second.as_str() == "minimal" &&
                    mt9 != spk.request.params.end() && mt9->second.is_int() &&
                    mt9->second.as_int() == 64;
              }
              h4.complete(qk->request_id, "vlm", true,
                          text_result(k < 9 ? cycle_cmds[k % 3]
                                            : "<sky_cmd>\ndone w153 verified\n</sky_cmd>"));
            }
            auto ck = client.wait_for("computer.commands");
            check(ck.has_value(), "W153 step missing commands");
            check(client.wait_for("response.completed").has_value(),
                  "W153 step missing completed");
            json res = {
                {"type", "computer.command.results"},
                {"batch_id", ck ? ck->value("batch_id", "w153") : "w153"},
                {"aborted", false},
                {"has_done", k == 9},
                {"screen_changed", true},
                {"frame_seq", 980 + k},
                {"results", json::array({{{"kind", k < 9 ? "click" : "done"}, {"ok", true}}})},
            };
            if (k == 0) {
              res["pending_actionable"] = json::array(
                  {"refinery READY — click (532,319) then green grass beside base"});
            }
            client.send(res);
          }
          check(w153_skill_ok,
                "W153 skill_profile=rts did not inject Core OVP + RTS Domain Skill");
          check(w153_pending_ok,
                "W153 pending_actionable was not forwarded to VLM observation");
          check(w153_cycle_64_ok,
                "W153 3-step short-cycle loop did not trigger 64-token fast recovery");

          // W154.1: Fused Single-Prefill + Compact Prompt/Action Tags + Ultra-Lean Obs
          // + 10,000+ step cap + O(1) infinite video latest-wins coalescing.
          client.send(json{
              {"type", "session.update"},
              {"session",
               {
                   {"turn_detection", nullptr},
                   {"audio_output", nullptr},
                   {"reasoning_effort", "none"},
                   {"computer_use",
                    {{"enabled", true},
                     {"async_tools", true},
                     {"fuse_frame_query", true},
                     {"compact_action_tags", true},
                     {"skill_profile", "board"},
                     {"screen_width", 448},
                     {"screen_height", 448},
                     {"visual_budget_tokens", 2048},
                     {"max_steps", 10000}}},
               }},
          });
          const auto upd_w154 = client.wait_for("transcription_session.updated");
          check(upd_w154.has_value() &&
                    upd_w154->at("session").at("computer_use").value("fuse_frame_query", false) &&
                    upd_w154->at("session").at("computer_use").value("compact_action_tags", false) &&
                    upd_w154->at("session").at("computer_use").value("max_steps", 0) == 10000,
                "W154.1 session.update did not echo fuse_frame_query / compact_action_tags / max_steps=10000");

          // Stream 2 rapid passive frames: with fuse_frame_query=true, ZERO separate
          // append_frame RPCs should fire (O(1) latest-wins coalescing)!
          client.send(json{{"type", "input_screen_frame"},
                           {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                           {"width", 448},
                           {"height", 448},
                           {"frame_seq", 1001},
                           {"passive", true}});
          client.send(json{{"type", "input_screen_frame"},
                           {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAB"},
                           {"width", 448},
                           {"height", 448},
                           {"frame_seq", 1002},
                           {"passive", true}});
          check(h4.no_submit(h4.vlm_recv),
                "W154.1 fuse_frame_query=true unexpectedly sent separate append_frame prefill");

          client.send(json{{"type", "input_text"}, {"text", "Play 2048 to 2048"}});
          if (auto q154_1 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp = StagePayload::from_value(q154_1->data);
            const std::string sysp = sp.request.params.at("visual_system_prompt").as_str();
            const std::string tjson = sp.request.params.at("visual_tools_json").as_str();
            const auto& content =
                sp.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            bool has_inline_img = false;
            if (content.is_array()) {
              for (const auto& p : content.as_array()) {
                if (p.is_map() && p.as_map().count("type") &&
                    p.as_map().at("type").as_str() == "image_url") {
                  has_inline_img = true;
                }
              }
            }
            check(sp.request.params.at("visual_session_op").as_str() == "query" &&
                      sysp.size() < 1600 && tjson.empty() && has_inline_img,
                  "W154.1 fused compact query missing compact prompt, empty tools_json, or inline image");
            h4.complete(q154_1->request_id, "vlm", true,
                        text_result("<sky_cmd>press left</sky_cmd>"));
          } else {
            check(false, "W154.1 fused query did not arrive");
          }
          auto c154_1 = client.wait_for("computer.commands");
          check(c154_1.has_value() &&
                    c154_1->at("commands")[0].value("kind", "") == "press" &&
                    c154_1->at("commands")[0].value("key", "") == "left",
                "W154.1 compact <sky_cmd>press left</sky_cmd> did not parse");
          check(client.wait_for("response.completed").has_value(),
                "W154.1 turn 1 missing response.completed");

          // Step 2: send result + fresh frame inline -> must produce ultra-lean JSON
          // `{"s":...,"chg":1}` + inline image in a SINGLE fused query!
          client.send(json{
              {"type", "computer.command.results"},
              {"batch_id", c154_1 ? c154_1->value("batch_id", "f1") : "f1"},
              {"aborted", false},
              {"has_done", false},
              {"screen_changed", true},
              {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAC"},
              {"width", 448},
              {"height", 448},
              {"frame_seq", 1003},
              {"results", json::array({{{"kind", "press"}, {"ok", true}}})},
          });
          if (auto q154_2 = h4.next_submit(h4.vlm_recv)) {
            const StagePayload sp = StagePayload::from_value(q154_2->data);
            const auto& content =
                sp.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
            bool has_img = false;
            std::string txt;
            if (content.is_array()) {
              for (const auto& p : content.as_array()) {
                if (!p.is_map()) continue;
                if (p.as_map().count("type") && p.as_map().at("type").as_str() == "image_url") {
                  has_img = true;
                }
                if (p.as_map().count("text")) txt += p.as_map().at("text").as_str();
              }
            }
            const json uo = json::parse(txt);
            check(has_img && uo.contains("s") && uo.value("chg", -1) == 1 &&
                      !uo.contains("screen") && !uo.contains("batch_id"),
                  "W154.1 step 2 did not produce ultra-lean obs + fused inline image");
            h4.complete(q154_2->request_id, "vlm", true,
                        text_result("<sky_cmd>done fused ok</sky_cmd>"));
          }
          check(client.wait_for("computer.commands").has_value(),
                "W154.1 turn 2 done commands missing");
          check(client.wait_for("response.completed").has_value(),
                "W154.1 turn 2 completed missing");
        }
      }
    }

    // W154.2: Dual-Engine Shared-KV Interleaved Async Pool (`vlm` + `vlm2`):
    // proves BOTH physical engines run concurrently in flight simultaneously,
    // monotonic interleave_seq commit + stale out-of-order drop, and Shared-KV
    // `[kv e=N prev=...]` action-delta synchronization across engines!
    {
      Harness h_dual("w154-dual-engine");
      UnifiedConfig ucfg;
      ucfg.vlm_stage = "vlm";
      ucfg.vlm_secondary_stage = "vlm2";
      UnifiedEngine engine(h_dual.coordinator, ucfg);
      check(engine.has_dual_vlm(), "W154.2 UnifiedEngine::has_dual_vlm() must be true");
      ApiConfig acfg;
      acfg.host = "127.0.0.1";
      acfg.port = 0;
      acfg.model = "deepseek-v41-native";
      acfg.entry_stage = "asr";
      acfg.request_timeout_s = 10.0;
      RealtimeApi rt(h_dual.coordinator, acfg);
      rt.attach_unified(engine);
      engine.on_event = [&](const UnifiedEvent& event) {
        rt.forward_event(event);
      };
      rt.install_stream_sink();
      check(rt.bind(), "W154.2 dual-engine realtime server did not bind");
      h_dual.start_pump();
      std::thread rt_thread([&] { rt.listen(); });
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=deepseek-v41-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"reasoning_effort", "none"},
              {"computer_use",
               {{"enabled", true},
                {"async_tools", true},
                {"fuse_frame_query", true},
                {"compact_action_tags", true},
                {"interleaved_dual_engine", true},
                {"skill_profile", "board"},
                {"screen_width", 448},
                {"screen_height", 448},
                {"visual_budget_tokens", 2048},
                {"max_steps", 10000}}}}}});
        const auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("interleaved_dual_engine", false),
              "W154.2 session.update did not enable interleaved_dual_engine=true");

        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                         {"width", 448},
                         {"height", 448},
                         {"frame_seq", 1}});
        client.send(json{{"type", "input_text"}, {"text", "Play 2048 dual"}});
        auto q_lane0 = h_dual.next_submit(h_dual.vlm_recv);
        check(q_lane0.has_value(), "W154.2 turn 1 did not route to primary vlm (lane 0)");
        if (q_lane0) {
          const StagePayload sp0 = StagePayload::from_value(q_lane0->data);
          check(sp0.request.params.at("vlm_lane").as_int() == 0 &&
                    sp0.request.params.at("interleave_seq").as_int() == 1 &&
                    sp0.request.params.at("visual_session_id").as_str().find(":lane0") !=
                        std::string::npos,
                "W154.2 lane 0 metadata mismatch");
        }

        // WHILE Lane 0 is STILL RUNNING (uncompleted!), push Frame #2 with trigger_turn=true!
        // Lane 1 (`vlm2`) MUST start executing CONCURRENTLY without cancelling Lane 0!
        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAB"},
                         {"width", 448},
                         {"height", 448},
                         {"frame_seq", 2},
                         {"trigger_turn", true}});
        auto q_lane1 = h_dual.next_submit(h_dual.vlm2_recv);
        check(q_lane1.has_value(),
              "W154.2 overlapping frame did not concurrently dispatch to secondary vlm2 (lane 1)");
        if (q_lane1) {
          const StagePayload sp1 = StagePayload::from_value(q_lane1->data);
          check(sp1.request.params.at("vlm_lane").as_int() == 1 &&
                    sp1.request.params.at("interleave_seq").as_int() == 2 &&
                    sp1.request.params.at("visual_session_id").as_str().find(":lane1") !=
                        std::string::npos,
                "W154.2 lane 1 metadata mismatch");
        }

        // Out-of-order completion: Lane 1 (seq=2) finishes BEFORE Lane 0 (seq=1)!
        if (q_lane1) {
          h_dual.complete(q_lane1->request_id, "vlm2", true,
                          text_result("<sky_cmd>press down</sky_cmd>"));
        }
        auto cmd_l1 = client.wait_for("computer.commands");
        check(cmd_l1.has_value() && cmd_l1->value("lane", -1) == 1 &&
                  cmd_l1->value("interleave_seq", 0) == 2 &&
                  cmd_l1->value("shared_kv_epoch", 0) == 1,
              "W154.2 lane 1 commit missing lane=1 / interleave_seq=2 / shared_kv_epoch=1");
        auto done_l1 = client.wait_for("response.completed");
        check(done_l1.has_value() && !done_l1->value("superseded", true),
              "W154.2 lane 1 response.completed should not be superseded");

        // Now stale Lane 0 (seq=1) finishes AFTER Lane 1 committed seq=2 ->
        // MUST be dropped as superseded=true with NO stale commands emitted!
        if (q_lane0) {
          h_dual.complete(q_lane0->request_id, "vlm", true,
                          text_result("<sky_cmd>press left</sky_cmd>"));
        }
        auto done_l0 = client.wait_for("response.completed");
        check(done_l0.has_value() && done_l0->value("lane", -1) == 0 &&
                  done_l0->value("interleave_seq", 0) == 1 &&
                  done_l0->value("superseded", false),
              "W154.2 stale lane 0 completion was not marked superseded=true");

        // Next tool result routes back to now-free Lane 0 and carries Shared-KV sync delta!
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", cmd_l1 ? cmd_l1->value("batch_id", "d1") : "d1"},
            {"aborted", false},
            {"has_done", false},
            {"screen_changed", true},
            {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAC"},
            {"width", 448},
            {"height", 448},
            {"frame_seq", 3},
            {"results", json::array({{{"kind", "press"}, {"ok", true}}})},
        });
        auto q_lane0_sync = h_dual.next_submit(h_dual.vlm_recv);
        check(q_lane0_sync.has_value(),
              "W154.2 post-commit turn did not dispatch back to free lane 0");
        if (q_lane0_sync) {
          const StagePayload sps = StagePayload::from_value(q_lane0_sync->data);
          const auto& content =
              sps.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string txt;
          if (content.is_array()) {
            for (const auto& p : content.as_array()) {
              if (p.is_map() && p.as_map().count("text")) txt += p.as_map().at("text").as_str();
            }
          }
          check(sps.request.params.at("shared_kv_epoch").as_int() == 1 &&
                    txt.find("[kv e=1 prev=press down]") != std::string::npos,
                "W154.2 shared-KV action delta [kv e=1 prev=press down] missing on peer lane");
          h_dual.complete(q_lane0_sync->request_id, "vlm", true,
                          text_result("<sky_cmd>done dual verified</sky_cmd>"));
        }
        auto cmd_done = client.wait_for("computer.commands");
        check(cmd_done.has_value() && cmd_done->value("lane", -1) == 0 &&
                  cmd_done->value("shared_kv_epoch", 0) == 2 &&
                  cmd_done->value("has_done", false),
              "W154.2 final dual lane done command mismatch");
        check(client.wait_for("response.completed").has_value(),
              "W154.2 final dual lane response.completed missing");
      }
      rt.stop();
      rt_thread.join();
      wait_until([&] { return engine.in_flight() == 0; },
                 "W154.2 dual engine left requests in flight");
    }
    std::cout << "W133_SKY_COMPUTER_USE_WIRE dsl_stream=PASS visual_shared_wire=PASS "
                 "text_only=PASS guardian_gate=PASS interrupt=PASS full_duplex_tts_strip=PASS "
                 "ax_tree=PASS tool_calling=PASS multi_turn_history=PASS "
                 "w150_lean_obs=PASS w150_thinking_delta=PASS w150_repeat_breakout=PASS "
                 "w150_monotonic_frame_seq=PASS w150_2_tail_visual_attach=PASS "
                 "w150_3_stroke_fp_minp_think=PASS w150_4_adaptive_vision_grid=PASS "
                 "w150_5_anti_loop_dedup=PASS w151_async_tool_queue=PASS "
                 "w154_fused_dual_interleaved=PASS\n";
  }
}

void run_w155_tri_lane_reflex_subtest() {
    // W155: 1-Token Atomic Reflex (`single_token_action=true`, `max_new_tokens=1`,
    // zero blocked-move bloat `chg=0, blk=1`) + 3-Lane Shared-KV Interleaved Pool
    // (`vlm` + `vlm2` + `vlm3`) + `max_thinking_tokens` forwarding!
    {
      auto h_tri_ptr = std::make_unique<Harness>("w155-tri-lane-reflex", false, true);
      auto& h_tri = *h_tri_ptr;
      UnifiedConfig ucfg;
      ucfg.vlm_stage = "vlm";
      ucfg.vlm_secondary_stage = "vlm2";
      ucfg.vlm_extra_stages = {"vlm3"};
      auto engine_ptr = std::make_unique<UnifiedEngine>(h_tri.coordinator, ucfg);
      auto& engine = *engine_ptr;
      check(engine.has_dual_vlm() && engine.vlm_lane_count() == 3,
            "W155 UnifiedEngine::vlm_lane_count() must be 3");
      ApiConfig acfg;
      acfg.host = "127.0.0.1";
      acfg.port = 0;
      acfg.model = "inkling2-native";
      acfg.entry_stage = "asr";
      acfg.request_timeout_s = 10.0;
      auto rt_ptr = std::make_unique<RealtimeApi>(h_tri.coordinator, acfg);
      auto& rt = *rt_ptr;
      rt.attach_unified(engine);
      engine.on_event = [&](const UnifiedEvent& event) {
        rt.forward_event(event);
      };
      rt.install_stream_sink();
      check(rt.bind(), "W155 3-lane realtime server did not bind");
      h_tri.start_pump();
      std::thread rt_thread([&] { rt.listen(); });
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"reasoning_effort", "none"},
              {"computer_use",
               {{"enabled", true},
                {"async_tools", true},
                {"fuse_frame_query", true},
                {"single_token_action", true},
                {"interleaved_dual_engine", true},
                {"skill_profile", "board"},
                {"screen_width", 160},
                {"screen_height", 160},
                {"visual_budget_tokens", 2048},
                {"max_steps", 20000}}}}}});
        const auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("single_token_action", false) &&
                  upd->at("session").at("computer_use").value("interleaved_dual_engine", false),
              "W155 session.update did not echo single_token_action=true");

        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                         {"width", 160},
                         {"height", 160},
                         {"frame_seq", 1}});
        client.send(json{{"type", "input_text"}, {"text", "2048 L/D/R/U"}});
        auto q0 = h_tri.next_submit(h_tri.vlm_recv);
        check(q0.has_value(), "W155 turn 1 did not route to lane 0");
        if (q0) {
          const StagePayload sp0 = StagePayload::from_value(q0->data);
          check(sp0.request.params.at("max_new_tokens").as_int() == 1 &&
                    sp0.request.params.at("vlm_lane").as_int() == 0 &&
                    sp0.request.params.at("visual_tools_json").as_str().empty(),
                "W155 single_token_action must force max_new_tokens=1 and empty tools_json");
        }
        // Concurrently saturate Lane 1 AND Lane 2 while Lane 0 is still in flight!
        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAB"},
                         {"width", 160},
                         {"height", 160},
                         {"frame_seq", 2},
                         {"trigger_turn", true}});
        auto q1 = h_tri.next_submit(h_tri.vlm2_recv);
        check(q1.has_value(), "W155 overlapping frame 2 did not dispatch to lane 1");
        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAC"},
                         {"width", 160},
                         {"height", 160},
                         {"frame_seq", 3},
                         {"trigger_turn", true}});
        auto q2 = h_tri.next_submit(*h_tri.vlm3_recv);
        check(q2.has_value(), "W155 overlapping frame 3 did not dispatch to lane 2 (vlm3)");
        if (q2) {
          const StagePayload sp2 = StagePayload::from_value(q2->data);
          check(sp2.request.params.at("vlm_lane").as_int() == 2 &&
                    sp2.request.params.at("visual_session_id").as_str().find(":lane2") !=
                        std::string::npos,
                "W155 lane 2 metadata mismatch");
          // Complete Lane 2 with single raw token "L" -> parses as `press left`!
          h_tri.complete(q2->request_id, "vlm3", true, text_result("L"));
        }
        auto cmd2 = client.wait_for("computer.commands");
        check(cmd2.has_value() && cmd2->value("lane", -1) == 2 &&
                  cmd2->at("commands").size() == 1 &&
                  cmd2->at("commands")[0].value("kind", "") == "press" &&
                  cmd2->at("commands")[0].value("key", "") == "left",
              "W155 1-token reflex 'L' did not parse to press left on lane 2");
        check(client.wait_for("response.completed").has_value(),
              "W155 lane 2 missing response.completed");
        // Drain lanes 0 and 1 as superseded.
        if (q0) h_tri.complete(q0->request_id, "vlm", true, text_result("D"));
        if (q1) h_tri.complete(q1->request_id, "vlm2", true, text_result("R"));
        check(client.wait_for("response.completed").has_value(),
              "W155 stale lane 0 missing response.completed");
        check(client.wait_for("response.completed").has_value(),
              "W155 stale lane 1 missing response.completed");

        // Blocked move (screen_changed=false) MUST emit ultra-lean {"s":1,"chg":0,"blk":1}
        // with ZERO verbose visual_warning bloat!
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", cmd2 ? cmd2->value("batch_id", "t1") : "t1"},
            {"aborted", false},
            {"has_done", false},
            {"screen_changed", false},
            {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAD"},
            {"width", 160},
            {"height", 160},
            {"frame_seq", 4},
            {"results", json::array({{{"kind", "press"}, {"ok", true}}})},
        });
        auto q_blk = h_tri.next_submit(h_tri.vlm_recv);
        check(q_blk.has_value(), "W155 blocked move did not route back to free lane 0");
        if (q_blk) {
          const StagePayload spb = StagePayload::from_value(q_blk->data);
          const auto& content =
              spb.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string txt;
          if (content.is_array()) {
            for (const auto& p : content.as_array()) {
              if (p.is_map() && p.as_map().count("text")) txt += p.as_map().at("text").as_str();
            }
          }
          check(txt.find("\"chg\":0") != std::string::npos &&
                    txt.find("\"blk\":1") != std::string::npos &&
                    txt.find("WARNING:") == std::string::npos,
                "W155 blocked move bloated instead of ultra-lean chg=0/blk=1");
          h_tri.complete(q_blk->request_id, "vlm", true, text_result("D"));
        }
        auto cmd_blk = client.wait_for("computer.commands");
        check(cmd_blk.has_value() &&
                  cmd_blk->at("commands")[0].value("key", "") == "down",
              "W155 blocked recovery 'D' did not parse to press down");
        check(client.wait_for("response.completed").has_value(),
              "W155 blocked recovery missing response.completed");
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", cmd_blk ? cmd_blk->value("batch_id", "t2") : "t2"},
            {"aborted", false},
            {"has_done", true},
            {"screen_changed", true},
            {"results", json::array({{{"kind", "done"}, {"ok", true}}})},
        });
      }
      run_w157_action_cancel_preempt_subtest(h_tri, engine, rt);
      rt.stop();
      rt_thread.join();
      wait_until([&] { return engine.in_flight() == 0; },
                 "W155 3-lane engine left requests in flight");
      rt_ptr.reset();
      engine_ptr.reset();
      h_tri_ptr.reset();
    }
    std::cout << "W155_TRI_LANE_1TOK_REFLEX=PASS\n";
}

void run_w157_action_cancel_preempt_subtest(
    Harness& h, UnifiedEngine& engine, RealtimeApi& rt) {
    // Wave 157: Full-duplex bidirectional action cancellation, natural `motor`
    // channel preemption, world-state invalidation (`status="invalidated"`),
    // and single-turn model-triggered `cancel_action` + replacement action!
    using json = nlohmann::json;
    {
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session", {
                {"input_audio_format", "pcm16"},
                {"audio_output", nullptr},
                {"computer_use", {
                    {"enabled", true},
                    {"visual_budget_tokens", 2048},
                    {"max_steps", 50},
                    {"screen_width", 640},
                    {"screen_height", 480},
                    {"async_tools", true},
                    {"fuse_frame_query", true},
                    {"action_preemption", true},
                    {"action_ttl_ms", 4000},
                    {"skill_profile", "rts"},
                }},
            }},
        });
        auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("action_preemption", false) &&
                  upd->at("session").at("computer_use").value("action_ttl_ms", 0) == 4000,
              "W157 session.update did not negotiate action_preemption=true / action_ttl_ms=4000");

        // 1) Initial turn emits a motor action `click 230,405`.
        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAA"},
                         {"width", 640}, {"height", 480}, {"frame_seq", 1}});
        client.send(json{{"type", "input_text"}, {"text", "Attack enemy"}});
        auto q1 = h.next_submit(h.vlm_recv);
        check(q1.has_value(), "W157 turn 1 did not reach VLM");
        if (q1) {
          h.complete(q1->request_id, "vlm", true,
                     text_result("<sky_cmd>\nclick 230,405\n</sky_cmd>"));
        }
        auto cmd1 = client.wait_for("computer.commands");
        check(cmd1.has_value() && cmd1->value("channel", "") == "motor" &&
                  cmd1->value("action_epoch", 0) >= 1,
              "W157 cmd1 missing motor channel or action_epoch");
        check(client.wait_for("response.completed").has_value(),
              "W157 turn 1 missing response.completed");
        const std::string bid1 = cmd1 ? cmd1->value("batch_id", "sky-1") : "sky-1";

        // 2) Client acks bid1 as running on `motor` channel; next VLM turn emits
        // a NEW `motor` action `click 410,220` -> MUST naturally preempt bid1!
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", bid1},
            {"status", "running"},
            {"channel", "motor"},
            {"aborted", false},
            {"has_done", false},
            {"results", json::array({{{"kind", "click"}, {"ok", true}, {"status", "running"}}})},
        });
        auto q2 = h.next_submit(h.vlm_recv);
        check(q2.has_value(), "W157 turn 2 did not reach VLM");
        if (q2) {
          h.complete(q2->request_id, "vlm", true,
                     text_result("<sky_cmd>\nclick 410,220\n</sky_cmd>"));
        }
        auto cancel_preempt = client.wait_for("computer.action.cancel");
        check(cancel_preempt.has_value() &&
                  cancel_preempt->value("mode", "") == "preempt" &&
                  cancel_preempt->value("channel", "") == "motor" &&
                  cancel_preempt->at("batch_ids").size() == 1 &&
                  cancel_preempt->at("batch_ids")[0] == bid1,
              "W157 newer motor action did not emit natural computer.action.cancel(mode=preempt)");
        auto cmd2 = client.wait_for("computer.commands");
        check(cmd2.has_value() && cmd2->contains("supersedes") &&
                  cmd2->at("supersedes").size() == 1 &&
                  cmd2->at("supersedes")[0] == bid1,
              "W157 cmd2 missing supersedes=[bid1]");
        check(client.wait_for("response.completed").has_value(),
              "W157 turn 2 missing response.completed");
        const std::string bid2 = cmd2 ? cmd2->value("batch_id", "sky-2") : "sky-2";

        // 3) Client reports world precondition invalidation (unit died!) on bid2
        // AND has an orthogonal `io` job running -> model must see `invalidated_actions`
        // + `invalidated_notice`, and then explicitly emit `cancel_action` + replacement!
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", bid2},
            {"status", "invalidated"},
            {"invalidation_reason", "unit_died_selected_0"},
            {"aborted", false},
            {"has_done", false},
            {"screen_changed", true},
            {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRgAB"},
            {"width", 640}, {"height", 480}, {"frame_seq", 2},
            {"results", json::array({{{"kind", "click"}, {"ok", false}, {"status", "invalidated"}}})},
        });
        auto q3 = h.next_submit(h.vlm_recv);
        check(q3.has_value(), "W157 invalidated turn did not reach VLM");
        if (q3) {
          const StagePayload sp3 = StagePayload::from_value(q3->data);
          const auto& c3 = sp3.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string t3;
          if (c3.is_str()) t3 = c3.as_str();
          else if (c3.is_array()) {
            for (const auto& p : c3.as_array()) {
              if (p.is_map() && p.as_map().count("text")) t3 += p.as_map().at("text").as_str();
            }
          }
          check(t3.find("invalidated_actions") != std::string::npos &&
                    t3.find("unit_died_selected_0") != std::string::npos &&
                    t3.find("invalidated_notice") != std::string::npos &&
                    t3.find("async_error_notice") == std::string::npos,
                "W157 invalidated feedback missing or clean preempt falsely triggered async_error_notice");
          // Model explicitly calls `cancel_action` + replacement `drag` in the SAME turn!
          h.complete(q3->request_id, "vlm", true,
                     text_result("<sky_cmd>\ncancel_action motor unit_died\ndrag 100,100 220,220\n</sky_cmd>"));
        }
        auto cancel_exp = client.wait_for("computer.action.cancel");
        check(cancel_exp.has_value() &&
                  cancel_exp->value("mode", "") == "explicit" &&
                  cancel_exp->value("reason", "") == "unit_died",
              "W157 model-triggered cancel_action did not emit computer.action.cancel(mode=explicit)");
        auto cmd3 = client.wait_for("computer.commands");
        check(cmd3.has_value() && cmd3->at("commands").size() == 1 &&
                  cmd3->at("commands")[0].value("kind", "") == "drag",
              "W157 single-turn Cancel + Re-Execute did not dispatch replacement drag");
        check(client.wait_for("response.completed").has_value(),
              "W157 turn 3 missing response.completed");
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", cmd3 ? cmd3->value("batch_id", "sky-3") : "sky-3"},
            {"aborted", false},
            {"has_done", true},
            {"screen_changed", true},
            {"results", json::array({{{"kind", "done"}, {"ok", true}}})},
        });
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "W157 engine left requests in flight");
    }
    std::cout << "W157_ACTION_CANCEL_PREEMPT_INVALIDATE=PASS\n";

    // Wave 158: Session 12/13/14 forensic fixes — workspace profile does NOT
    // force spurious nudges on standby replies, fuse_frame_query preserves tool
    // results/screen metadata in workspace mode, zoom_region crop never clobbers
    // latest full-screen frame, async I/O completion waits for active motor
    // batch, live task pivot replaces stale goal, and casual "行了 ok 了" halts!
    {
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"input_audio_format", "pcm16"},
              {"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"computer_use",
               {{"enabled", true},
                {"fuse_frame_query", true},
                {"async_tools", true},
                {"skill_profile", "workspace"},
                {"screen_width", 1722},
                {"screen_height", 966}}}}},
        });
        check(client.wait_for("transcription_session.updated").has_value(),
              "W158 missing session.updated");

        const std::string full_img = "data:image/jpeg;base64,/9j/4AAQFULLSCREEN01";
        const std::string zoom_img = "data:image/jpeg;base64,/9j/4AAQZOOMCROP9999";
        client.send(json{
            {"type", "input_screen_frame"},
            {"image", full_img},
            {"width", 1722},
            {"height", 966},
            {"front_app", "Google Chrome"},
            {"frame_seq", 1},
        });

        // 1) Standby reply in workspace mode must NOT trigger sky_nudge!
        client.send(json{{"type", "input_text"}, {"text", "你别动我测试一下"}});
        auto q_chat = h.next_submit(h.vlm_recv);
        check(q_chat.has_value(), "W158 standby query missing");
        if (q_chat) {
          h.complete(q_chat->request_id, "vlm", true,
                     text_result("好的，我不动了，你继续。"));
        }
        check(client.wait_for("response.completed").has_value(),
              "W158 standby response.completed missing");
        check(!h.vlm_recv.recv_timeout(120).has_value(),
              "W158 standby reply falsely triggered sky_nudge!");

        // 2) Start an action task -> verify workspace fuse_frame_query keeps
        //    `results` & `screen`, zoom_region does NOT clobber full_img, and
        //    async I/O completion while motor batch is running does NOT race!
        client.send(json{{"type", "input_text"}, {"text", "帮我打开飞书录个屏"}});
        auto q1 = h.next_submit(h.vlm_recv);
        check(q1.has_value(), "W158 action turn 1 missing");
        if (q1) {
          h.complete(q1->request_id, "vlm", true,
                     text_result("<sky_cmd>\nopen_app Lark\n</sky_cmd>"));
        }
        auto cmd1 = client.wait_for("computer.commands");
        check(cmd1.has_value(), "W158 cmd1 missing");
        check(client.wait_for("response.completed").has_value(),
              "W158 turn 1 response.completed missing");
        const std::string b1 = cmd1 ? cmd1->value("batch_id", "sky-1") : "sky-1";
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", b1},
            {"aborted", false},
            {"has_done", false},
            {"screen_changed", true},
            {"image", full_img},
            {"width", 1722},
            {"height", 966},
            {"front_app", "Lark"},
            {"frame_seq", 2},
            {"results", json::array({{{"kind", "open_app"},
                                      {"ok", true},
                                      {"output", "Opened app 'Lark' (frontmost: Lark)"}}})},
        });
        auto q2 = h.next_submit(h.vlm_recv);
        check(q2.has_value(), "W158 turn 2 missing");
        if (q2) {
          const StagePayload sp2 = StagePayload::from_value(q2->data);
          const auto& c2 = sp2.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string t2;
          if (c2.is_array()) {
            for (const auto& p : c2.as_array()) {
              if (p.is_map() && p.as_map().count("text")) t2 += p.as_map().at("text").as_str();
            }
          }
          check(t2.find("Opened app 'Lark'") != std::string::npos &&
                    t2.find("\"screen\"") != std::string::npos,
                "W158 workspace fuse_frame_query stripped open_app results/screen into ultra!");
          h.complete(q2->request_id, "vlm", true,
                     text_result("<sky_cmd>\nzoom_region 900,500 84\n</sky_cmd>"));
        }
        auto cmd2 = client.wait_for("computer.commands");
        check(cmd2.has_value(), "W158 zoom cmd2 missing");
        check(client.wait_for("response.completed").has_value(),
              "W158 turn 2 response.completed missing");
        const std::string b2 = cmd2 ? cmd2->value("batch_id", "sky-2") : "sky-2";
        // Return zoom crop with is_zoom_crop=true + send a live TASK PIVOT!
        client.send(json{{"type", "input_text"},
                         {"text", "行了不要录飞书了打开Chrome看淘宝"}});
        check(client.wait_for("computer.live_input_queued").has_value(),
              "W158 stop+pivot utterance should queue as pivot, not halt!");
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", b2},
            {"aborted", false},
            {"has_done", false},
            {"is_zoom_crop", true},
            {"image", zoom_img},
            {"width", 1722},
            {"height", 966},
            {"frame_seq", 3},
            {"results", json::array({{{"kind", "zoom_region"},
                                      {"ok", true},
                                      {"output", "ZOOM 8x crop"}}})},
        });
        auto q3 = h.next_submit(h.vlm_recv);
        check(q3.has_value(), "W158 turn 3 (zoom + pivot) missing");
        if (q3) {
          const StagePayload sp3 = StagePayload::from_value(q3->data);
          const auto& c3 = sp3.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string t3, img3;
          if (c3.is_array()) {
            for (const auto& p : c3.as_array()) {
              if (!p.is_map()) continue;
              if (p.as_map().count("text")) t3 += p.as_map().at("text").as_str();
              if (p.as_map().count("image_url")) {
                img3 = p.as_map().at("image_url").as_map().at("url").as_str();
              }
            }
          }
          check(img3 == zoom_img,
                "W158 zoom_region turn did not attach zoom crop");
          check(t3.find("USER TASK PIVOT") != std::string::npos &&
                    t3.find("帮我打开飞书录个屏") == std::string::npos,
                "W158 live task pivot did not replace stale goal!");
          // Now emit web_search (async IO) so we can test async+motor race!
          h.complete(q3->request_id, "vlm", true,
                     text_result("<sky_cmd>\nweb_search taobao\n</sky_cmd>"));
        }
        auto cmd3 = client.wait_for("computer.commands");
        check(cmd3.has_value(), "W158 cmd3 missing");
        check(client.wait_for("response.completed").has_value(),
              "W158 turn 3 response.completed missing");
        const std::string b3 = cmd3 ? cmd3->value("batch_id", "sky-3") : "sky-3";
        // Ack web_search as running -> VLM emits motor `hotkey cmd+l`.
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", b3},
            {"status", "running"},
            {"aborted", false},
            {"has_done", false},
            {"results", json::array({{{"kind", "web_search"},
                                      {"ok", true},
                                      {"status", "running"}}})},
        });
        auto q4 = h.next_submit(h.vlm_recv);
        check(q4.has_value(), "W158 turn 4 missing");
        if (q4) {
          // Verify latest_screen_image_url stayed full_img (NOT clobbered by zoom_img!).
          const StagePayload sp4 = StagePayload::from_value(q4->data);
          const auto& c4 = sp4.request.inputs.as_map().at("messages").as_array().back().as_map().at("content");
          std::string img4;
          if (c4.is_array()) {
            for (const auto& p : c4.as_array()) {
              if (p.is_map() && p.as_map().count("image_url")) {
                img4 = p.as_map().at("image_url").as_map().at("url").as_str();
              }
            }
          }
          check(img4 == full_img,
                "W158 zoom_region permanently clobbered latest_screen_image_url!");
          h.complete(q4->request_id, "vlm", true,
                     text_result("<sky_cmd>\nhotkey cmd+l\n</sky_cmd>"));
        }
        auto cmd4 = client.wait_for("computer.commands");
        check(cmd4.has_value(), "W158 cmd4 missing");
        check(client.wait_for("response.completed").has_value(),
              "W158 turn 4 response.completed missing");
        // While motor batch cmd4 is executing (waiting_tool), async b3 finishes!
        // Server MUST NOT fire a premature VLM turn before cmd4's results arrive!
        client.send(json{
            {"type", "computer.async.result"},
            {"batch_id", b3},
            {"kind", "web_search"},
            {"ok", true},
            {"output", "Taobao homepage"},
            {"trigger_turn", true},
        });
        check(client.wait_for("computer.status").has_value(),
              "W158 async_tool_completed status missing");
        check(!h.vlm_recv.recv_timeout(120).has_value(),
              "W158 async completion prematurely raced ahead of in-flight motor batch!");

        // 3) Casual pure stop "行了 ok 了" while motor batch is running MUST halt!
        client.send(json{{"type", "input_text"}, {"text", "行了 ok 了"}});
        auto inter = client.wait_for("computer.interrupted");
        check(inter.has_value() &&
                  inter->value("reason", "") == "user_voice_stop",
              "W158 casual stop '行了 ok 了' did not immediately trigger user_voice_stop!");
        check(client.wait_for("response.completed").has_value(),
              "W158 stop acknowledgment missing response.completed");
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "W158 engine left requests in flight");
    }
    std::cout << "W158_VISUAL_SYNC_STOP_PIVOT_ZOOM_ASYNC=PASS\n";

    // Wave 162: Extreme Single-Model Full-Duplex Contract:
    //   1) Mid-Stream Early Action Dispatch (command fires during kVlmDelta BEFORE EOS, zero double-emit on kComplete)
    //   2) Hot Thought Steering (`computer.thought_steered` + `visual_close_aborted_think=true` on hot KV)
    //   3) Same-Model Speculative Dual-Branch Decode (`speculative_verify=true` -> Branch B rollback + replacement)
    {
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"reasoning_effort", "minimal"},
              {"computer_use",
               {{"enabled", true},
                {"fuse_frame_query", true},
                {"early_dispatch", true},
                {"screen_width", 1440},
                {"screen_height", 900}}}}}});
        auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("early_dispatch", false),
              "W162 session.update did not negotiate early_dispatch=true");

        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                         {"width", 1440},
                         {"height", 900},
                         {"app", "Finder"},
                         {"frame_seq", 1}});

        // 1) Mid-Stream Early Action Dispatch: fire command during delta BEFORE EOS!
        client.send(json{{"type", "input_text"}, {"text", "点击打开按钮"}});
        auto q1 = h.next_submit(h.vlm_recv);
        check(q1.has_value(), "W162 early-dispatch turn did not reach VLM");
        if (q1.has_value()) {
          h.stream(q1->request_id, "vlm",
                   text_chunk("我来点一下。<sky_cmd>\nclick 200 300\n</sky_cmd>",
                              false));
          // MUST emit computer.commands IMMEDIATELY before h.complete()!
          auto early_cmd = client.wait_for("computer.commands");
          check(early_cmd.has_value() &&
                    early_cmd->at("commands").size() == 1 &&
                    early_cmd->at("commands")[0].value("kind", "") == "click",
                "W162 Mid-Stream Early Dispatch did not fire command before EOS!");
          // Now stream trailing prose + complete: MUST NOT double-emit computer.commands!
          h.stream(q1->request_id, "vlm", text_chunk(" 已经点击完成。", false));
          h.complete(q1->request_id, "vlm", true,
                     text_result("我来点一下。<sky_cmd>\nclick 200 300\n</sky_cmd> 已经点击完成。"));
          auto done1 = client.wait_for("response.completed");
          check(done1.has_value(), "W162 early-dispatch missing response.completed");
        }

        // Complete motor batch so we return cleanly to ready state, then test Hot Thought Steering!
        client.send(json{
            {"type", "computer.command.results"},
            {"batch_id", "sky-1"},
            {"results", json::array({{{"kind", "click"}, {"ok", true}}})},
            {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
            {"width", 1440},
            {"height", 900},
            {"app", "Finder"},
            {"frame_seq", 2},
        });
        auto q2 = h.next_submit(h.vlm_recv);
        check(q2.has_value(), "W162 thought-steering turn did not reach VLM");
        if (q2.has_value()) {
          // Model enters active <think> without emitting any command yet.
          h.stream(q2->request_id, "vlm",
                   text_chunk("<think>正在慢慢分析界面布局...", false));
          auto th_delta = client.wait_for("response.thinking.delta");
          check(th_delta.has_value(), "W162 thinking delta missing");
          // User live-steers mid-thought!
          client.send(json{{"type", "input_text"}, {"text", "不用了，改打开 Safari"}});
          auto steered = client.wait_for("computer.thought_steered");
          check(steered.has_value(),
                "W162 Hot Thought Steering did not emit computer.thought_steered!");
          // Complete aborted q2 cleanly (simulating inter-layer abort)
          h.complete(q2->request_id, "vlm", false, Value{}, "aborted");
          auto q3 = h.next_submit(h.vlm_recv);
          check(q3.has_value(), "W162 steered replacement turn did not reach VLM");
          if (q3.has_value()) {
            const StagePayload sp3 = StagePayload::from_value(q3->data);
            const Value* cat = sp3.request.params.count("visual_close_aborted_think")
                                   ? &sp3.request.params.at("visual_close_aborted_think")
                                   : nullptr;
            check(cat != nullptr && cat->is_bool() && cat->as_bool(),
                  "W162 Hot Thought Steering did not set visual_close_aborted_think=true!");
            h.complete(q3->request_id, "vlm", true,
                       text_result("<sky_cmd>\nopen_app Safari\n</sky_cmd>"));
          }
          auto cmd3 = client.wait_for("computer.commands");
          check(cmd3.has_value(), "W162 steered command missing");
          check(client.wait_for("response.completed").has_value(),
                "W162 steered turn response.completed missing");
        }
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "W162 single-lane engine left requests in flight");
    }

    // 3) Same-Model Speculative Dual-Branch Decode + Rollback (reusing live 3-lane `rt`)
    {
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"reasoning_effort", "none"},
              {"computer_use",
               {{"enabled", true},
                {"fuse_frame_query", true},
                {"interleaved_dual_engine", true},
                {"early_dispatch", true},
                {"speculative_verify", true},
                {"screen_width", 1440},
                {"screen_height", 900}}}}}});
        auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("speculative_verify", false),
              "W162 session.update did not negotiate speculative_verify=true");

        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                         {"width", 1440},
                         {"height", 900},
                         {"app", "Browser"},
                         {"frame_seq", 1}});
        client.send(json{{"type", "input_text"}, {"text", "点击搜索框"}});

        // Branch A (fast reflex on lane 0 / vlm)
        auto qa = h.next_submit(h.vlm_recv);
        check(qa.has_value(), "W162 Branch A did not reach lane 0");
        std::string fast_bid;
        if (qa.has_value()) {
          h.complete(qa->request_id, "vlm", true,
                     text_result("<sky_cmd>\nclick 100 100\n</sky_cmd>"));
          auto cmd_a = client.wait_for("computer.commands");
          check(cmd_a.has_value(), "W162 Branch A command missing");
          if (cmd_a.has_value()) fast_bid = cmd_a->value("batch_id", "");
          check(client.wait_for("response.completed").has_value(),
                "W162 Branch A response.completed missing");
        }

        // Branch B (same-model verifier on lane 1 / vlm2) MUST launch automatically!
        auto qb = h.next_submit(h.vlm2_recv);
        check(qb.has_value(),
              "W162 Same-Model Speculative Verifier Branch B did not launch on lane 1!");
        if (qb.has_value()) {
          const StagePayload spb = StagePayload::from_value(qb->data);
          const auto& vp = spb.request.params;
          check(vp.count("speculative_verify") &&
                    vp.at("speculative_verify").as_bool() &&
                    vp.count("reasoning_effort") &&
                    vp.at("reasoning_effort").as_str() == "minimal" &&
                    vp.count("visual_stream_commit") &&
                    vp.at("visual_stream_commit").as_int() == 0,
                "W162 Verifier Branch B missing minimal/read-only KV contract!");
          // Verifier catches misclick -> rolls back Branch A & issues corrected click!
          h.complete(qb->request_id, "vlm2", true,
                     text_result("<sky_cmd>\ncancel_action " + fast_bid +
                                 " reason=\"misclick\"\nclick 500 500\n</sky_cmd>"));
          auto rb = client.wait_for("computer.action.cancel");
          check(rb.has_value() &&
                    rb->value("mode", "") == "speculative_rollback" &&
                    rb->value("target_batch_id", "") == fast_bid,
                "W162 Speculative Verifier did not emit computer.action.cancel(mode=speculative_rollback)!");
          auto ver = client.wait_for("computer.speculative.verified");
          check(ver.has_value() && ver->value("verdict", "") == "rolled_back",
                "W162 missing computer.speculative.verified(verdict=rolled_back)!");
          auto rep_cmd = client.wait_for("computer.commands");
          check(rep_cmd.has_value() &&
                    rep_cmd->at("commands").size() == 1 &&
                    rep_cmd->at("commands")[0].value("x", 0) == 500,
                "W162 Speculative Verifier did not emit corrective replacement command!");
        }
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "W162 spec-verify engine left requests in flight");
    }
    std::cout << "W162_EXTREME_DUPLEX_EARLY_HOTSTEER_NVLINK_SPECVERIFY=PASS\n";

    // Wave 164: DeepSeek-V4.1 Full-Duplex Async Tools Closure:
    //   1) Mixed io+motor orthogonal batch split (`channel=io` + `channel=motor`)
    //   2) Early-dispatch fast `status="running"` ACK deferred cleanly until EOS
    //      (ZERO mid-decode `barge_in` / KV rollback!)
    //   3) Waiting quietly for `async_in_flight` NEVER triggers false stall nudge
    //   4) `computer.async.result(trigger_turn=true)` arriving mid-reply wakes
    //      immediately on `kComplete` via `pending_async_wake`!
    {
      {
        W130WsClient client(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        client.send(json{
            {"type", "session.update"},
            {"session",
             {{"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"reasoning_effort", "none"},
              {"computer_use",
               {{"enabled", true},
                {"async_tools", true},
                {"fuse_frame_query", true},
                {"early_dispatch", true},
                {"action_preemption", true},
                {"screen_width", 1280},
                {"screen_height", 720}}}}}});
        auto upd = client.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  upd->at("session").at("computer_use").value("async_tools", false) &&
                  upd->at("session").at("computer_use").value("early_dispatch", false),
              "W164 session.update did not negotiate async_tools + early_dispatch");

        client.send(json{{"type", "input_screen_frame"},
                         {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
                         {"width", 1280},
                         {"height", 720},
                         {"app", "Terminal"},
                         {"frame_seq", 1}});
        client.send(json{{"type", "input_text"}, {"text", "跑一下构建并点开窗口"}});
        auto q1 = h.next_submit(h.vlm_recv);
        check(q1.has_value(), "W164 turn 1 did not reach VLM");
        std::string io_bid;
        if (q1.has_value()) {
          h.stream(q1->request_id, "vlm",
                   text_chunk("<sky_cmd>\nshell echo build_ok\nclick 400 300\n</sky_cmd>",
                              false));
          auto c_io = client.wait_for("computer.commands");
          check(c_io.has_value() &&
                    c_io->value("channel", "") == "io" &&
                    c_io->at("commands").size() == 1 &&
                    c_io->at("commands")[0].value("kind", "") == "shell",
                "W164 mixed batch did not split orthogonal channel=io first!");
          if (c_io.has_value()) io_bid = c_io->value("batch_id", "");
          auto c_motor = client.wait_for("computer.commands");
          check(c_motor.has_value() &&
                    c_motor->value("channel", "") == "motor" &&
                    c_motor->at("commands").size() == 1 &&
                    c_motor->at("commands")[0].value("kind", "") == "click",
                "W164 mixed batch did not emit orthogonal channel=motor second!");

          // Client replies `status="running"` BEFORE EOS completes!
          client.send(json{
              {"type", "computer.command.results"},
              {"batch_id", io_bid},
              {"channel", "io"},
              {"status", "running"},
              {"results", json::array({{{"kind", "shell"}, {"ok", true}, {"status", "running"}}})},
          });
          // Must NOT trigger a premature second VLM request before q1 completes!
          check(h.no_submit(h.vlm_recv),
                "W164 fast running ACK after early_dispatch barged into active EOS!");
          h.complete(q1->request_id, "vlm", true,
                     text_result("<sky_cmd>\nshell echo build_ok\nclick 400 300\n</sky_cmd>"));
          check(client.wait_for("response.completed").has_value(),
                "W164 turn 1 missing response.completed after deferred ACK");
        }

        auto extract_msg_text = [](const Value& c) -> std::string {
          if (c.is_str()) return c.as_str();
          if (c.is_array()) {
            for (const auto& p : c.as_array()) {
              if (p.is_map() && p.as_map().count("text") &&
                  p.as_map().at("text").is_str()) {
                return p.as_map().at("text").as_str();
              }
            }
          }
          return "";
        };

        // Deferred `status="running"` result must now fire q2 cleanly!
        auto q2 = h.next_submit(h.vlm_recv);
        check(q2.has_value(), "W164 deferred running ACK did not start turn 2 after EOS!");
        if (q2.has_value()) {
          const StagePayload sp2 = StagePayload::from_value(q2->data);
          const std::string q2_txt = extract_msg_text(
              sp2.request.inputs.as_map()
                  .at("messages")
                  .as_array()
                  .back()
                  .as_map()
                  .at("content"));
          check(q2_txt.find("in_flight_tools") != std::string::npos &&
                    q2_txt.find(io_bid) != std::string::npos,
                "W164 turn 2 missing in_flight_tools for background shell!");
          // Model streams quiet wait prose (NO tool call) while shell completes mid-reply!
          h.stream(q2->request_id, "vlm",
                   text_chunk("命令正在后台执行，完成后我会继续。", false));
          client.send(json{
              {"type", "computer.async.result"},
              {"batch_id", io_bid},
              {"kind", "shell"},
              {"ok", true},
              {"summary", "shell finished"},
              {"output", "W164_BUILD_OK"},
              {"trigger_turn", true},
          });
          auto ast = client.wait_for("computer.status");
          check(ast.has_value() &&
                    ast->value("phase", "") == "async_tool_completed",
                "W164 missing async_tool_completed status!");
          h.complete(q2->request_id, "vlm", true,
                     text_result("命令正在后台执行，完成后我会继续。"));
          check(client.wait_for("response.completed").has_value(),
                "W164 turn 2 missing response.completed");
        }

        // `pending_async_wake` must immediately trigger q3 with W164_BUILD_OK (NO stall nudge!)
        auto q3 = h.next_submit(h.vlm_recv);
        check(q3.has_value(),
              "W164 mid-reply computer.async.result did not wake turn 3 on kComplete!");
        if (q3.has_value()) {
          const StagePayload sp3 = StagePayload::from_value(q3->data);
          const std::string q3_txt = extract_msg_text(
              sp3.request.inputs.as_map()
                  .at("messages")
                  .as_array()
                  .back()
                  .as_map()
                  .at("content"));
          check(q3_txt.find("W164_BUILD_OK") != std::string::npos &&
                    q3_txt.find("no_tool_called") == std::string::npos,
                "W164 turn 3 did not carry W164_BUILD_OK or falsely nudged stall!");
          h.complete(q3->request_id, "vlm", true,
                     text_result("<sky_cmd>\ndone \"构建完成：W164_BUILD_OK\"\n</sky_cmd>"));
          auto c_done = client.wait_for("computer.commands");
          check(c_done.has_value() && c_done->value("has_done", false),
                "W164 turn 3 missing final done command");
          check(client.wait_for("response.completed").has_value(),
                "W164 turn 3 missing response.completed");
        }
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "W164 engine left requests in flight");
    }
    std::cout << "W164_DSV41_DUPLEX_ASYNC_SPLIT_DEFER_WAKE=PASS\n";

    // Embodied profile & unconfounded compact prompt regression checks.
    {
      const std::string emb_prompt = serve_detail::default_sky_system_prompt(
          160, 120, false, false, "embodied", true, false);
      check(emb_prompt.size() < 320 &&
                emb_prompt.find("macOS") == std::string::npos &&
                emb_prompt.find("AX=[") == std::string::npos,
            "embodied prompt leaked desktop instructions");
      const std::string blk_reflex = serve_detail::default_sky_system_prompt(
          160, 120, false, false, "reflex", true, false);
      const std::string dup_reflex = serve_detail::default_sky_system_prompt(
          160, 120, false, true, "reflex", true, false);
      check(blk_reflex == dup_reflex,
            "compact_action_tags=true diverged between async_tools=false and true");
      serve_detail::SkyCommand cmd;
      check(serve_detail::parse_single_token_reflex_command("F", cmd) &&
                cmd.text == "space",
            "single-token reflex failed to map F -> space");
      check(serve_detail::parse_single_token_reflex_command("W", cmd) &&
                cmd.text == "up",
            "single-token reflex failed to map W -> up");
      check(serve_detail::parse_single_token_reflex_command("A", cmd) &&
                cmd.text == "left",
            "single-token reflex failed to map A -> left");

      {
        W130WsClient emb_cli(
            "ws://127.0.0.1:" + std::to_string(rt.bound_port()) +
            "/v1/realtime?intent=transcription&model=inkling2-native");
        emb_cli.send(json{
            {"type", "session.update"},
            {"session",
             {{"input_audio_format", "pcm16"},
              {"turn_detection", nullptr},
              {"audio_output", nullptr},
              {"computer_use",
               {{"enabled", true},
                {"async_tools", false},
                {"fuse_frame_query", false},
                {"compact_action_tags", true},
                {"skill_profile", "embodied"},
                {"instructions", "CUSTOM_EMBODIED_PROMPT_ONLY"},
                {"screen_width", 160},
                {"screen_height", 120}}}}}});
        auto upd = emb_cli.wait_for("transcription_session.updated");
        check(upd.has_value() &&
                  (*upd)["session"]["computer_use"]["skill_profile"] == "embodied" &&
                  (*upd)["session"]["computer_use"]["instructions"] ==
                      "CUSTOM_EMBODIED_PROMPT_ONLY",
              "embodied session.update did not echo skill_profile/instructions");
        emb_cli.send(json{
            {"type", "input_screen_frame"},
            {"image", "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
            {"width", 160},
            {"height", 120},
            {"frame_seq", 1}});
        // Unfused blocking path (`fuse_frame_query=false`) submits background
        // visual ingest first; complete it before submitting the query turn.
        auto q_ing = h.next_submit(h.vlm_recv);
        check(q_ing.has_value(), "embodied unfused frame ingest did not reach VLM");
        if (q_ing) h.complete(q_ing->request_id, "vlm", true, text_result("ok"));
        emb_cli.send(json{{"type", "input_text"}, {"text", "obs0"}});
        auto q_emb = h.next_submit(h.vlm_recv);
        check(q_emb.has_value(), "embodied turn did not reach VLM");
        if (q_emb) {
          const StagePayload sp = StagePayload::from_value(q_emb->data);
          const auto sys_it = sp.request.params.find("visual_system_prompt");
          const auto tools_it = sp.request.params.find("visual_tools_json");
          check(sys_it != sp.request.params.end() &&
                    sys_it->second.as_str() == "CUSTOM_EMBODIED_PROMPT_ONLY",
                "embodied VLM leg did not receive custom instructions");
          check(tools_it == sp.request.params.end() ||
                    tools_it->second.as_str().empty(),
                "embodied VLM leg leaked desktop visual_tools_json");
          h.complete(q_emb->request_id, "vlm", true,
                     text_result("<sky_cmd>press space</sky_cmd>"));
          auto c_emb = emb_cli.wait_for("computer.commands");
          check(c_emb.has_value(), "embodied turn missing computer.commands");
          check(emb_cli.wait_for("response.completed").has_value(),
                "embodied turn missing response.completed");
        }
      }
      wait_until([&] { return engine.in_flight() == 0; },
                 "embodied test left requests in flight");
    }
}


StagePayload realtime_audio_playback_request(const std::string& session_id) {
  StagePayload payload = audio_leg_request(true);
  Value::Map inputs = payload.request.inputs.as_map();
  Value::Array outputs{Value("text"), Value("audio")};
  inputs["output_modalities"] = Value(std::move(outputs));
  Value::Map audio;
  audio["voice"] = Value("vivian");
  audio["stream"] = Value(true);
  inputs["audio_options"] = Value(std::move(audio));
  inputs["session_id"] = Value(session_id);
  inputs["session_history"] = Value(true);
  inputs["realtime_playback_ack"] = Value(true);
  payload.request.inputs = Value(std::move(inputs));
  return payload;
}


std::vector<size_t> realtime_stress_permutation(uint64_t seed, size_t count) {
  std::vector<size_t> order(count);
  for (size_t i = 0; i < count; ++i) order[i] = i;
  auto next = [&seed] {
    uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  };
  for (size_t i = count; i > 1; --i) {
    std::swap(order[i - 1], order[static_cast<size_t>(next() % i)]);
  }
  return order;
}


StagePayload inspect_history_probe(Harness& h, UnifiedEngine& engine,
                                   const std::string& session_id) {
  StagePayload request = vlm_only_request(true, false);
  Value::Map inputs = request.request.inputs.as_map();
  inputs["session_id"] = Value(session_id);
  inputs["session_history"] = Value(true);
  request.request.inputs = Value(std::move(inputs));
  const std::string id = engine.submit(std::move(request));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "history probe did not reach the VLM");
  StagePayload payload;
  if (vlm) payload = StagePayload::from_value(vlm->data);
  check(engine.cancel(id), "history probe cancellation was rejected");
  h.complete(id, "vlm", false, Value{}, std::string("aborted"));
  check(engine.wait(id, 5.0), "history probe did not settle");
  engine.release(id);
  return payload;
}


void test_realtime_barge_in_history_before_and_after_vlm() {
  Harness h("rt-history-engine");
  UnifiedEngine engine(h.coordinator, realtime_history_config(h));
  h.start_pump();

  const std::string before = engine.submit(realtime_playback_request("rt-before"));
  check(h.next_submit(h.vlm_recv).has_value(),
        "pre-VLM barge-in request did not reach the VLM inbox");
  auto first = engine.cancel_realtime_barge_in(before, "rt-before", 0);
  check(first.accepted && first.generation_cancelled && first.history_recorded &&
            first.assistant_prefix.empty(),
        "pre-VLM barge-in did not retain an empty acknowledged prefix");
  auto repeated = engine.cancel_realtime_barge_in(before, "rt-before", 0);
  check(repeated.accepted && !repeated.history_recorded,
        "repeated pre-VLM cancellation recorded a duplicate turn");
  h.complete(before, "vlm", false, Value{}, std::string("aborted"));
  check(engine.wait(before, 5.0), "pre-VLM barge-in did not settle");
  engine.release(before);

  StagePayload probe = inspect_history_probe(h, engine, "rt-before");
  auto roles = prompt_roles(probe);
  check(roles.size() == 3 && roles[0].first == "user" &&
            roles[0].second == "describe the scene" &&
            roles[1].first == "assistant" && roles[1].second.empty() &&
            roles[2].first == "user",
        "pre-VLM barge-in history is missing, duplicated, or out of order");

  const std::string after = engine.submit(realtime_playback_request("rt-after"));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "post-VLM barge-in request did not reach the VLM");
  const std::string answer = "Played prefix. unplayed suffix";
  const std::string acknowledged = "Played prefix. ";
  h.stream(after, "vlm", text_chunk(answer, false));
  check(h.next_submit(h.tts_recv).has_value(),
        "post-VLM barge-in did not observe the streamed answer");
  auto cancelled = engine.cancel_realtime_barge_in(
      after, "rt-after", acknowledged.size());
  check(cancelled.accepted && cancelled.history_recorded &&
            cancelled.assistant_prefix == acknowledged,
        "post-VLM barge-in did not retain the exact acknowledged prefix");
  auto cancelled_again = engine.cancel_realtime_barge_in(
      after, "rt-after", answer.size());
  check(!cancelled_again.history_recorded &&
            cancelled_again.assistant_prefix == acknowledged,
        "repeated cancellation extended the already acknowledged prefix");
  h.complete(after, "vlm", false, Value{}, std::string("aborted"));
  check(engine.wait(after, 5.0), "post-VLM barge-in did not settle");
  engine.release(after);

  probe = inspect_history_probe(h, engine, "rt-after");
  roles = prompt_roles(probe);
  check(roles.size() == 3 && roles[0].second == "describe the scene" &&
            roles[1].second == acknowledged && roles[2].first == "user",
        "the next prompt does not contain exactly one acknowledged prefix");
  check(std::none_of(roles.begin(), roles.end(), [](const auto& role) {
          return role.second.find("unplayed suffix") != std::string::npos;
        }),
        "the next prompt leaked the unplayed assistant suffix");
}


void test_realtime_playback_completion_and_default_exclusion() {
  Harness h("rt-playback-engine");
  UnifiedEngine engine(h.coordinator, realtime_history_config(h));
  h.start_pump();

  const std::string id = engine.submit(realtime_playback_request("rt-complete"));
  check(h.next_submit(h.vlm_recv).has_value(), "completion request missing VLM");
  const std::string answer = "complete but not yet played";
  h.complete(id, "vlm", true, text_result(answer));
  auto tts = h.next_submit(h.tts_recv);
  check(tts.has_value(), "completion request missing its TTS tail");
  Value::Map extra;
  extra["streamed"] = Value(true);
  if (tts) {
    h.complete(tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16(std::string(4, '\x01'), 24000),
                               extra));
  }
  check(engine.wait(id, 5.0), "completion request did not settle");
  check(!engine.complete_realtime_playback(id, "rt-complete", 4),
        "a partial playback cursor committed a complete answer");

  StagePayload probe = inspect_history_probe(h, engine, "rt-complete");
  check(prompt_roles(probe).size() == 1,
        "server emission entered history before playback acknowledgement");
  check(engine.complete_realtime_playback(id, "rt-complete", answer.size()),
        "the final playback cursor did not commit the completed turn");
  check(engine.complete_realtime_playback(id, "rt-complete", answer.size()),
        "repeating a final playback ack was not idempotent");
  engine.release(id);
  probe = inspect_history_probe(h, engine, "rt-complete");
  auto roles = prompt_roles(probe);
  check(roles.size() == 3 && roles[1].second == answer,
        "final playback acknowledgement did not record exactly one full turn");

  const std::string ordinary =
      engine.submit(realtime_playback_request("rt-default-cancel"));
  check(h.next_submit(h.vlm_recv).has_value(), "ordinary cancel missing VLM");
  h.stream(ordinary, "vlm", text_chunk("must not be retained", false));
  check(engine.cancel(ordinary), "ordinary cancellation was rejected");
  h.complete(ordinary, "vlm", false, Value{}, std::string("aborted"));
  check(engine.wait(ordinary, 5.0), "ordinary cancellation did not settle");
  engine.release(ordinary);
  probe = inspect_history_probe(h, engine, "rt-default-cancel");
  check(prompt_roles(probe).size() == 1,
        "ordinary cancel globally enabled cancelled-request history");

  const std::string foreign =
      engine.submit(realtime_playback_request("rt-session-a"));
  check(h.next_submit(h.vlm_recv).has_value(), "foreign-session request missing VLM");
  auto wrong = engine.cancel_realtime_barge_in(foreign, "rt-session-b", 0);
  check(!wrong.accepted && !wrong.history_recorded,
        "a foreign session accepted a realtime barge-in cancellation");
  check(engine.cancel(foreign), "cleanup cancellation failed");
  h.complete(foreign, "vlm", false, Value{}, std::string("aborted"));
  check(engine.wait(foreign, 5.0), "foreign-session request did not settle");
  engine.release(foreign);
  probe = inspect_history_probe(h, engine, "rt-session-b");
  check(prompt_roles(probe).size() == 1,
        "realtime history leaked across session ids");
}


void test_realtime_deterministic_coordinator_history_stress() {
  constexpr size_t kSessions = 6;
  constexpr size_t kRounds = 3;
  constexpr uint64_t kSeed = 0x38c001dULL;
  Harness h("rt-history-stress");
  UnifiedConfig config = realtime_history_config(h);
  config.max_in_flight = kSessions;
  config.session_history.max_sessions = 16;
  config.session_history.max_turns = 64;
  config.session_history.max_chars = 65536;
  UnifiedEngine engine(h.coordinator, config);
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& event) { log.add(event); };
  engine.on_terminal = [&](const UnifiedEvent& event) { log.finish(event); };

  struct ExpectedTurn {
    std::string user;
    std::string assistant;
  };
  struct Turn {
    size_t session = 0;
    size_t round = 0;
    std::string id;
    std::string vlm_id;
    std::string transcript;
    std::string answer;
    size_t acknowledged = 0;
    bool cancel = false;
    std::vector<std::string> tts_ids;
  };
  std::vector<std::vector<ExpectedTurn>> expected(kSessions);
  std::vector<std::pair<std::string, size_t>> owners;

  for (size_t round = 0; round < kRounds; ++round) {
    std::vector<Turn> turns(kSessions);
    const auto submit_order =
        realtime_stress_permutation(kSeed + round * 101 + 1, kSessions);
    for (const size_t session : submit_order) {
      Turn& turn = turns[session];
      turn.session = session;
      turn.round = round;
      turn.cancel = ((session + round) % 2) == 0;
      const std::string tag = "s" + std::to_string(session) + "r" +
                              std::to_string(round);
      turn.transcript = tag + " microphone transcript";
      turn.answer = tag + " played. " + tag + " unplayed suffix.";
      turn.acknowledged = turn.answer.find(tag + " unplayed");
      turn.id = engine.submit(realtime_audio_playback_request("stress-s" +
          std::to_string(session)));
      owners.emplace_back(turn.id, session);
    }

    if (round == 0) {
      bool full = false;
      try {
        (void)engine.submit(realtime_audio_playback_request("stress-overflow"));
      } catch (const QueueFullError&) {
        full = true;
      }
      check(full, "saturated unified admission did not fail closed");
    }

    std::vector<SubmitMessage> asr_submits;
    for (size_t i = 0; i < kSessions; ++i) {
      auto submit = h.next_submit(h.asr_recv);
      check(submit.has_value(), "stress ASR submit was not received");
      if (!submit) return;
      asr_submits.push_back(*submit);
    }
    if (round == 0) {
      check(h.no_submit(h.asr_recv),
            "an over-capacity realtime request reached the ASR backend");
    }
    const auto asr_finish_order =
        realtime_stress_permutation(kSeed + round * 101 + 2, kSessions);
    for (const size_t index : asr_finish_order) {
      const SubmitMessage& submit = asr_submits[index];
      // Locate by public request id rather than relying on completion order.
      auto owner = std::find_if(turns.begin(), turns.end(), [&](const Turn& turn) {
        return turn.id == submit.request_id;
      });
      check(owner != turns.end(), "ASR submit has a foreign request id");
      if (owner == turns.end()) return;
      h.stream(submit.request_id, "asr", text_chunk(owner->transcript, false));
      h.complete(submit.request_id, "asr", true, text_result(owner->transcript));
    }

    // Completion messages ride one ordered PUSH socket. Consume each resulting
    // VLM submit, but permute which ASR final was sent above.
    for (size_t index = 0; index < kSessions; ++index) {
      auto submit = h.next_submit(h.vlm_recv);
      check(submit.has_value(), "stress VLM submit was not received");
      if (!submit) return;
      auto owner = std::find_if(turns.begin(), turns.end(), [&](const Turn& turn) {
        return turn.id + ":vlm" == submit->request_id;
      });
      check(owner != turns.end(), "VLM submit has a foreign or duplicate request id");
      if (owner == turns.end()) return;
      owner->vlm_id = submit->request_id;
      StagePayload payload = StagePayload::from_value(submit->data);
      const auto roles = prompt_roles(payload);
      const auto& history = expected[owner->session];
      check(roles.size() == history.size() * 2 + 1,
            "realtime history has a missing or duplicate turn");
      if (roles.size() != history.size() * 2 + 1) return;
      for (size_t item = 0; item < history.size(); ++item) {
        check(roles[item * 2].first == "user" &&
                  roles[item * 2].second == history[item].user &&
                  roles[item * 2 + 1].first == "assistant" &&
                  roles[item * 2 + 1].second == history[item].assistant,
              "realtime history order/content differs from its acknowledged model");
        check(roles[item * 2].second.find("stress-s") == std::string::npos ||
                  roles[item * 2].second.find(
                      "s" + std::to_string(owner->session) + "r") == 0,
              "history text crossed realtime sessions");
      }
      check(roles.back().first == "user" &&
                roles.back().second == owner->transcript,
            "ASR final did not become exactly the current VLM user turn");
    }

    const auto stream_order =
        realtime_stress_permutation(kSeed + round * 101 + 4, kSessions);
    for (const size_t session : stream_order) {
      Turn& turn = turns[session];
      h.stream(turn.vlm_id, "vlm", text_chunk(turn.answer, false));
      for (size_t sentence = 0; sentence < 2; ++sentence) {
        auto tts = h.next_submit(h.tts_recv);
        check(tts.has_value(), "streamed response did not create both TTS legs");
        if (!tts) return;
        check(tts->request_id.rfind(turn.id + ":tts:", 0) == 0,
              "TTS leg crossed request ownership");
        turn.tts_ids.push_back(tts->request_id);
        Value::Map chunk;
        const std::string bytes = "PCM-" + std::to_string(session) + "-" +
                                  std::to_string(round) + "-" +
                                  std::to_string(sentence);
        chunk["audio"] = Value::bin(bytes);
        chunk["index"] = Value(int64_t{0});
        chunk["sample_rate"] = Value(int64_t{16000});
        chunk["channels"] = Value(int64_t{1});
        chunk["format"] = Value("pcm16");
        h.stream(tts->request_id, "tts", Value(std::move(chunk)));
      }
    }

    const auto settle_order =
        realtime_stress_permutation(kSeed + round * 101 + 5, kSessions);
    for (const size_t session : settle_order) {
      Turn& turn = turns[session];
      const std::string session_id = "stress-s" + std::to_string(session);
      if (turn.cancel) {
        auto foreign = engine.cancel_realtime_barge_in(
            turn.id, "stress-s-other", turn.acknowledged);
        check(!foreign.accepted && !foreign.history_recorded,
              "foreign realtime session cancelled or recorded history");
        auto cancelled = engine.cancel_realtime_barge_in(
            turn.id, session_id, turn.acknowledged);
        check(cancelled.accepted && cancelled.history_recorded &&
                  cancelled.assistant_prefix ==
                      turn.answer.substr(0, turn.acknowledged),
              "barge-in did not retain the exact acknowledged prefix");
        auto repeated = engine.cancel_realtime_barge_in(
            turn.id, session_id, turn.answer.size());
        check(repeated.accepted && !repeated.history_recorded &&
                  repeated.assistant_prefix == cancelled.assistant_prefix,
              "delayed duplicate barge-in extended or duplicated history");
        expected[session].push_back(
            ExpectedTurn{turn.transcript, cancelled.assistant_prefix});
        // RealtimeApi releases immediately after sending response.cancelled.
        // Backend work is deliberately still in flight at this point.
        engine.release(turn.id);
        h.stream(turn.vlm_id, "vlm", text_chunk("LATE-TEXT-" + session_id, false));
        for (const std::string& tts : turn.tts_ids) {
          Value::Map late;
          late["audio"] = Value::bin("LATE-PCM-" + session_id);
          late["index"] = Value(int64_t{1});
          late["sample_rate"] = Value(int64_t{16000});
          late["channels"] = Value(int64_t{1});
          late["format"] = Value("pcm16");
          h.stream(tts, "tts", Value(std::move(late)));
          h.complete(tts, "tts", false, Value{}, "aborted");
        }
        h.complete(turn.vlm_id, "vlm", false, Value{}, "aborted");
        h.complete(turn.vlm_id, "vlm", true, text_result("LATE-COMPLETE"));
      } else {
        h.complete(turn.vlm_id, "vlm", true, text_result(turn.answer));
        h.complete(turn.vlm_id, "vlm", true, text_result("DUPLICATE-COMPLETE"));
        for (const std::string& tts : turn.tts_ids) {
          Value::Map extra;
          extra["streamed"] = Value(true);
          h.complete(tts, "tts", true,
                     artifact_result("audio", "audio/wav",
                                     audio::wav_from_pcm16(std::string(4, '\x01'), 16000),
                                     extra));
          h.complete(tts, "tts", true, Value{});
        }
        check(engine.wait(turn.id, 5.0), "completed stress response did not settle");
        check(!engine.complete_realtime_playback(
                  turn.id, session_id, turn.acknowledged),
              "partial playback cursor committed a complete answer");
        check(engine.complete_realtime_playback(turn.id, session_id, turn.answer.size()),
              "monotonic final playback cursor was rejected");
        check(engine.complete_realtime_playback(turn.id, session_id, turn.answer.size()),
              "delayed duplicate final playback cursor was not idempotent");
        expected[session].push_back(ExpectedTurn{turn.transcript, turn.answer});
        engine.release(turn.id);
      }
    }
  }

  wait_until([&] { return engine.in_flight() == 0; },
             "realtime history stress left unified requests in flight");
  check(h.coordinator.in_flight() == 0,
        "realtime history stress left Coordinator requests in flight");
  std::set<std::string> counted;
  for (const auto& [id, session] : owners) {
    check(log.terminal_count(id) <= 1,
          "duplicate backend terminal produced double completion");
    counted.insert(id + ":" + std::to_string(session));
  }
  check(counted.size() == kSessions * kRounds,
        "request ids were reused or crossed sessions");
  for (const UnifiedEvent& event : log.snapshot()) {
    const auto owner = std::find_if(owners.begin(), owners.end(), [&](const auto& item) {
      return item.first == event.request_id;
    });
    check(owner != owners.end(), "an event has no realtime session owner");
    if (owner == owners.end()) continue;
    check(event.session_id == "stress-s" + std::to_string(owner->second),
          "an event crossed realtime session ids");
    check(event.text.find("LATE-") == std::string::npos &&
              event.text.find("DUPLICATE-COMPLETE") == std::string::npos,
          "stale or duplicate backend text was emitted after cancellation/terminal");
    if (event.artifact_bytes != nullptr) {
      check(event.artifact_bytes->find("LATE-PCM-") == std::string::npos,
            "stale TTS PCM was emitted after cancellation/release");
    }
  }
  std::cout << "REALTIME_COORDINATOR_STRESS PASS seed=" << kSeed
            << " sessions=" << kSessions << " rounds=" << kRounds
            << " requests=" << owners.size()
            << " history_exact=1 terminal_double=0 stale_after_release=0\n";
}


}  // namespace uctest
}  // namespace umminfer
