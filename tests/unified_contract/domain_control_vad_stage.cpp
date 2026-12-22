// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"
#include "umminfer/relay/gdr_rdma.hpp"

namespace umminfer {
namespace uctest {

void test_control_message_parse_contract() {
  const auto parse = [](Value::Map fields) {
    return parse_message(Value(std::move(fields)));
  };

  {
    Value::Map ref;
    ref["object_id"] = Value("obj-1");
    Value::Map m;
    m["type"] = Value("data_ready");
    m["request_id"] = Value("req-dr");
    m["from_stage"] = Value("asr");
    m["to_stage"] = Value("vlm");
    m["data_ref"] = Value(std::move(ref));
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<DataReadyMessage>(msg),
          "data_ready did not parse");
    check(std::get<DataReadyMessage>(msg).request_id == "req-dr" &&
              std::get<DataReadyMessage>(msg).to_stage == "vlm",
          "data_ready lost its routing fields");
  }
  {
    Value::Map chunk;
    chunk["text"] = Value("hello");
    Value::Map m;
    m["type"] = Value("stream");
    m["request_id"] = Value("req-stream");
    m["from_stage"] = Value("vlm");
    m["chunk"] = Value(std::move(chunk));
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<StreamMessage>(msg), "stream did not parse");
    check(std::get<StreamMessage>(msg).chunk.find("text")->as_str() == "hello",
          "stream lost its chunk");
  }
  {
    Value::Map m;
    m["type"] = Value("complete");
    m["request_id"] = Value("req-complete");
    m["from_stage"] = Value("vlm");
    m["success"] = Value(true);
    m["result"] = Value(text_result("answer"));
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<CompleteMessage>(msg),
          "complete did not parse");
    check(std::get<CompleteMessage>(msg).success,
          "complete lost its success flag");
  }
  {
    Value::Map data;
    data["request_id"] = Value("req-submit");
    Value::Map m;
    m["type"] = Value("submit");
    m["request_id"] = Value("req-submit");
    m["data"] = Value(std::move(data));
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<SubmitMessage>(msg), "submit did not parse");
    check(std::get<SubmitMessage>(msg).request_id == "req-submit",
          "submit lost its request_id");
  }
  {
    Value::Map m;
    m["type"] = Value("abort");
    m["request_id"] = Value("req-abort");
    check(std::holds_alternative<AbortMessage>(parse(std::move(m))),
          "abort did not parse");
  }
  {
    Value::Map m;
    m["type"] = Value("stage_ready");
    m["from_stage"] = Value("tts");
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<StageReadyMessage>(msg),
          "stage_ready did not parse");
    check(std::get<StageReadyMessage>(msg).from_stage == "tts",
          "stage_ready lost its stage name");
    check(!std::get<StageReadyMessage>(msg).to_value().find(
              "native_identity_sha256"),
          "default stage_ready gained an identity field");
  }
  {
    StageReadyMessage ready{"vlm", std::string(64, 'a')};
    const Message msg = parse(ready.to_value().as_map());
    check(std::holds_alternative<StageReadyMessage>(msg) &&
              std::get<StageReadyMessage>(msg).native_identity_sha256 ==
                  std::string(64, 'a'),
          "stage_ready lost its native identity digest");
  }
  {
    Value::Map operation;
    operation["op_id"] = Value("op-1");
    operation["action"] = Value("model_info");
    Value::Map m;
    m["type"] = Value("admin");
    m["operation"] = Value(std::move(operation));
    const Message msg = parse(std::move(m));
    check(std::holds_alternative<AdminMessage>(msg), "admin did not parse");
    check(std::get<AdminMessage>(msg).operation.action == "model_info",
          "admin lost its action");
  }

  const auto rejects = [&](Value::Map m, const char* why) {
    bool threw = false;
    try {
      (void)parse(std::move(m));
    } catch (const ProtocolError&) {
      threw = true;
    }
    check(threw, why);
  };
  Value::Map bad_version;
  bad_version["type"] = Value("abort");
  bad_version["request_id"] = Value("r");
  bad_version["protocol_version"] = Value(int64_t{2});
  rejects(std::move(bad_version), "protocol_version 2 was accepted");
  Value::Map string_version;
  string_version["type"] = Value("abort");
  string_version["request_id"] = Value("r");
  string_version["protocol_version"] = Value("1");
  rejects(std::move(string_version), "a string protocol_version was accepted");
  Value::Map unknown;
  unknown["type"] = Value("nonesuch");
  rejects(std::move(unknown), "an unknown message type was accepted");
  Value::Map missing;
  missing["request_id"] = Value("r");
  rejects(std::move(missing), "a message without a type was accepted");
}


std::string make_pcm_frame(int16_t sample, size_t samples) {
  std::string bytes(samples * 2, '\0');
  for (size_t i = 0; i < samples; ++i) {
    const auto value = static_cast<uint16_t>(sample);
    bytes[i * 2] = static_cast<char>(value & 0xFF);
    bytes[i * 2 + 1] = static_cast<char>((value >> 8) & 0xFF);
  }
  return bytes;
}


void test_early_warmup_gate_policy() {
  using serve_detail::EarlyWarmupGate;
  using serve_detail::normalize_warmup_text;
  const std::string saturn = "停一下，直接讲土星环。";
  const std::string english = "换成英文讲。";

  check(normalize_warmup_text("  停一下,直接讲土星环!  ") == saturn,
        "warmup normalization trims whitespace and maps ASCII punctuation");
  check(normalize_warmup_text("换成英文讲?") == english,
        "warmup normalization maps ASCII question mark");

  {
    EarlyWarmupGate gate;
    check(!gate.observe_preview("停一下，直接。").eligible,
          "a partial preview never arms");
    check(!gate.observe_preview("停一下，直接讲土星。").eligible,
          "a growing preview resets the stability streak");
    const auto first = gate.observe_preview(saturn);
    check(!first.eligible && first.stable_count == 1,
          "the first complete preview only starts the stability count");
    const auto second = gate.observe_preview(saturn);
    check(second.eligible && gate.armed() && gate.eligible_text() == saturn,
          "two identical complete previews arm the warmup");
    check(gate.confirm_final(saturn), "exact final transcript confirms");
    check(gate.confirm_final("停一下,直接讲土星环!"),
          "punctuation-variant final confirms after normalization");
    check(!gate.confirm_final("停一下，直接讲木星环。"),
          "a revised final rejects the provisional command");
    check(gate.observe_preview(saturn).eligible,
          "an armed gate keeps reporting eligibility");
    gate.reset();
    check(!gate.armed() && !gate.confirm_final(saturn),
          "reset clears the armed identity");
  }

  {
    EarlyWarmupGate gate;
    // Missing terminal punctuation is not a complete command.
    gate.observe_preview("换成英文讲");
    check(!gate.observe_preview("换成英文讲").eligible,
          "unterminated command never arms");
    // Replacement character and over-long / too-short text are rejected.
    check(!gate.observe_preview("停一下，直接讲土星环�。").eligible,
          "replacement character blocks arming");
    check(!gate.observe_preview("好的。").eligible, "too-short command blocked");
    std::string long_text;
    for (int i = 0; i < 100; ++i) long_text += "字";
    check(!gate.observe_preview(long_text + "。").eligible,
          "over-long command blocked");
    // A newline makes the preview multi-line and ineligible.
    check(!gate.observe_preview("换成英文\n讲。").eligible,
          "multi-line preview blocked");
    // The frozen English command arms on two stable complete previews.
    check(!gate.observe_preview(english).eligible,
          "English command first observation does not arm");
    check(gate.observe_preview(english).eligible,
          "English command arms on the second stable preview");
    check(gate.confirm_final("换成英文讲。"), "English final confirms");
  }
}


void test_energy_vad_speech_transitions() {
  constexpr size_t kFrameSamples = 160;
  constexpr size_t kFrameBytes = kFrameSamples * 2;
  serve_detail::VadConfig config;
  config.frame_ms = 10;
  config.silence_ms = 100;  // ten frames
  serve_detail::EnergyVad vad(config);
  check(vad.frame_bytes() == kFrameBytes, "a 10 ms frame is not 320 bytes");

  const std::string silence = make_pcm_frame(0, kFrameSamples);
  const std::string speech = make_pcm_frame(8000, kFrameSamples);

  std::string warmup;
  for (int i = 0; i < 20; ++i) warmup += silence;
  check(vad.push(warmup.data(), warmup.size()).empty(),
        "silence before speech reported an event");
  check(!vad.speech(), "the VAD started in speech");

  const auto started = vad.push(speech.data(), speech.size());
  check(started.size() == 1 &&
            started[0].event == serve_detail::EnergyVad::Event::kSpeechStarted,
        "a loud frame did not start speech");
  check(!started.empty() && started[0].bytes_consumed == kFrameBytes,
        "speech start did not report its frame boundary");
  check(vad.speech(), "the VAD did not enter speech");

  for (int i = 0; i < 5; ++i) {
    check(vad.push(speech.data(), speech.size()).empty(),
          "a continuing loud frame reported an event");
  }

  // One frame short of the window must not close the turn.
  for (int i = 0; i < 9; ++i) {
    check(vad.push(silence.data(), silence.size()).empty(),
          "an early silent frame ended the turn");
  }
  check(vad.speech(), "the turn ended before the silence window elapsed");

  const auto stopped = vad.push(silence.data(), silence.size());
  check(stopped.size() == 1 &&
            stopped[0].event == serve_detail::EnergyVad::Event::kSpeechStopped,
        "the silence window did not end the turn");
  check(!stopped.empty() && stopped[0].bytes_consumed == kFrameBytes,
        "speech stop was not reported at the window boundary");
  check(!vad.speech(), "the VAD stayed in speech after the stop");
}


std::vector<int16_t> make_echo_reference(size_t samples, uint32_t seed) {
  std::vector<int16_t> out(samples);
  uint32_t state = seed;
  int32_t filtered = 0;
  for (size_t i = 0; i < samples; ++i) {
    state = state * 1664525u + 1013904223u;
    const int32_t noise = static_cast<int32_t>((state >> 16) & 0xffffu) - 32768;
    filtered = (filtered * 3 + noise) / 4;
    const double tone = 2500.0 * std::sin(2.0 * 3.14159265358979323846 *
                                         431.0 * i / 16000.0);
    out[i] = static_cast<int16_t>(std::clamp(
        static_cast<int>(filtered / 3 + static_cast<int>(tone)), -14000, 14000));
  }
  return out;
}


std::vector<int16_t> make_near_end_user(size_t samples) {
  std::vector<int16_t> out(samples);
  for (size_t i = 0; i < samples; ++i) {
    out[i] = static_cast<int16_t>(
        6500.0 * std::sin(2.0 * 3.14159265358979323846 * 733.0 * i / 16000.0) +
        3500.0 * std::sin(2.0 * 3.14159265358979323846 * 1297.0 * i / 16000.0));
  }
  return out;
}


std::string echo_pcm_slice(const std::vector<int16_t>& samples, size_t begin,
                           size_t count) {
  std::string bytes(count * 2, '\0');
  for (size_t i = 0; i < count; ++i) {
    const auto value = static_cast<uint16_t>(samples[begin + i]);
    bytes[i * 2] = static_cast<char>(value & 0xff);
    bytes[i * 2 + 1] = static_cast<char>((value >> 8) & 0xff);
  }
  return bytes;
}


std::vector<int16_t> make_synthetic_near(
    const std::vector<int16_t>& reference,
    const std::vector<int16_t>& user,
    const std::function<size_t(size_t)>& delay_for_frame, double echo_gain,
    int clip_limit = 0, size_t user_first_frame = std::numeric_limits<size_t>::max(),
    size_t user_last_frame = 0) {
  std::vector<int16_t> near(reference.size(), 0);
  for (size_t i = 0; i < reference.size(); ++i) {
    const size_t frame = i / 160;
    const size_t delay = delay_for_frame(frame);
    double value = 0.0;
    if (i >= delay) value += echo_gain * reference[i - delay];
    if (frame >= user_first_frame && frame < user_last_frame) value += user[i];
    if (clip_limit > 0) {
      value = std::clamp(value, static_cast<double>(-clip_limit),
                         static_cast<double>(clip_limit));
    }
    near[i] = static_cast<int16_t>(std::clamp(
        static_cast<int>(std::lround(value)), -32768, 32767));
  }
  return near;
}


SyntheticVadResult run_synthetic_vad(serve_detail::EchoRobustVad& vad,
                                     const std::vector<int16_t>& reference,
                                     const std::vector<int16_t>& near,
                                     int reference_rate = 16000) {
  check(reference.empty() || reference.size() == near.size() ||
            (reference_rate == 24000 && reference.size() == near.size() * 3 / 2),
        "synthetic VAD input lengths do not match");
  constexpr size_t kNearFrame = 160;
  const size_t reference_frame = static_cast<size_t>(reference_rate / 100);
  SyntheticVadResult result;
  for (size_t frame = 0; frame < near.size() / kNearFrame; ++frame) {
    if (!reference.empty()) {
      const std::string bytes =
          echo_pcm_slice(reference, frame * reference_frame, reference_frame);
      check(vad.push_reference(bytes.data(), bytes.size(), reference_rate),
            "valid synthetic playback reference was rejected");
    }
    const std::string bytes = echo_pcm_slice(near, frame * kNearFrame, kNearFrame);
    for (const auto& event : vad.push(bytes.data(), bytes.size())) {
      if (event.event == serve_detail::EnergyVad::Event::kSpeechStarted) {
        result.starts.push_back(frame);
        check(event.bytes_consumed == bytes.size(),
              "echo VAD speech start did not map to the current input frame");
      } else if (event.event == serve_detail::EnergyVad::Event::kSpeechStopped) {
        result.stops.push_back(frame);
      }
    }
    result.max_candidates =
        std::max(result.max_candidates, vad.last_alignment().candidate_evaluations);
    result.max_reference_samples =
        std::max(result.max_reference_samples, vad.reference_size());
  }
  return result;
}


void test_echo_robust_vad_echo_and_double_talk() {
  serve_detail::VadConfig vad_config;
  vad_config.silence_ms = 100;
  serve_detail::EchoVadConfig echo_config;
  serve_detail::EchoRobustVad vad(vad_config, echo_config);
  check(vad.reference_capacity() == 16000 && vad.max_delay_samples() == 8000,
        "echo VAD defaults do not provide the documented 1 s / 500 ms bounds");

  constexpr size_t kFrames = 100;
  const auto reference = make_echo_reference(kFrames * 160, 0x12345678);
  const auto user = make_near_end_user(kFrames * 160);
  const auto echo = make_synthetic_near(
      reference, user, [](size_t) { return size_t{1168}; }, 0.55);

  // No reference is a strict compatibility fallback: the same echo is speech
  // to the old energy detector, which proves the echo-only fixture is active.
  serve_detail::EchoRobustVad no_reference(vad_config, echo_config);
  const auto fallback =
      run_synthetic_vad(no_reference, {}, echo);
  check(fallback.starts.size() == 1 && fallback.starts[0] == 7,
        "missing playback reference did not preserve energy-VAD behavior");

  const auto echo_only = run_synthetic_vad(vad, reference, echo);
  check(echo_only.starts.empty() && echo_only.stops.empty(),
        "delayed assistant echo caused a false barge-in");
  check(echo_only.max_candidates <= 8050,
        "echo alignment exceeded its per-frame candidate bound");
  check(echo_only.max_reference_samples == 16000,
        "echo reference ring did not reach and stay at its bounded capacity");

  serve_detail::EchoRobustVad double_talk_vad(vad_config, echo_config);
  const auto double_talk = make_synthetic_near(
      reference, user, [](size_t) { return size_t{1457}; }, 0.65, 0, 30, 60);
  const auto simultaneous =
      run_synthetic_vad(double_talk_vad, reference, double_talk);
  check(simultaneous.starts.size() == 1 && simultaneous.starts[0] == 30,
        "genuine double-talk did not interrupt on its first 10 ms frame");
  check(simultaneous.stops.size() == 1 && simultaneous.stops[0] == 69,
        "echo after near-end speech prevented the 100 ms endpoint");

  serve_detail::EchoRobustVad near_only_vad(vad_config, echo_config);
  const auto near_only = make_synthetic_near(
      reference, user, [](size_t) { return size_t{0}; }, 0.0, 0, 30, 60);
  const auto near_result = run_synthetic_vad(near_only_vad, reference, near_only);
  check(near_result.starts.size() == 1 && near_result.starts[0] == 30,
        "unrelated playback suppressed near-end-only speech");

  serve_detail::EchoRobustVad silence_vad(vad_config, echo_config);
  const std::vector<int16_t> silence(kFrames * 160, 0);
  const auto silent = run_synthetic_vad(silence_vad, reference, silence);
  check(silent.starts.empty() && silent.stops.empty(),
        "playback plus digital microphone silence produced a VAD event");

  for (const auto& test_case : std::vector<std::pair<double, int>>{
           {0.08, 0}, {0.35, 0}, {1.4, 0}, {1.0, 4500}}) {
    serve_detail::EchoRobustVad scaled_vad(vad_config, echo_config);
    const auto scaled = make_synthetic_near(
        reference, user, [](size_t) { return size_t{2027}; }, test_case.first,
        test_case.second);
    const auto result = run_synthetic_vad(scaled_vad, reference, scaled);
    check(result.starts.empty(),
          "attenuated, amplified, or moderately clipped echo started a turn");
  }

  // A completed frame split over two calls reports an offset in the second
  // call, preserving RealtimeApi's turn-cut contract for arbitrary chunking.
  serve_detail::EchoRobustVad chunked(vad_config, echo_config);
  const std::string speech = echo_pcm_slice(user, 0, 160);
  check(chunked.push(speech.data(), 100).empty(),
        "a partial near-end frame emitted an early event");
  const auto chunk_events = chunked.push(speech.data() + 100, speech.size() - 100);
  check(chunk_events.size() == 1 && chunk_events[0].bytes_consumed == 220,
        "split-frame speech start offset was not relative to the current push");

  std::cout << "ECHO_VAD_SYNTHETIC echo_only_false_starts=0/100 "
               "double_talk_detection_ms=10 near_only_detection_ms=10 "
               "double_talk_endpoint_ms=100 attenuation_clipping_cases=4/4\n";
}


void test_echo_robust_vad_delay_bounds_and_session_isolation() {
  serve_detail::VadConfig vad_config;
  vad_config.silence_ms = 100;
  serve_detail::EchoVadConfig echo_config;
  constexpr size_t kFrames = 1000;
  const auto reference = make_echo_reference(kFrames * 160, 0x87654321);
  const auto user = make_near_end_user(kFrames * 160);
  const auto delays = std::vector<size_t>{208, 1872, 3984, 7984, 1441};
  const auto jittered = make_synthetic_near(
      reference, user,
      [&](size_t frame) { return delays[(frame / 20) % delays.size()]; }, 0.45);
  serve_detail::EchoRobustVad jitter_vad(vad_config, echo_config);
  const auto begin = std::chrono::steady_clock::now();
  const auto jitter = run_synthetic_vad(jitter_vad, reference, jittered);
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
  check(jitter.starts.empty() && jitter.stops.empty(),
        "delay jumps inside the 500 ms search window caused false speech");
  check(jitter.max_candidates <= 8050,
        "jitter search exceeded the bounded candidate count");

  // Beyond the explicit alignment window the mechanism deliberately falls
  // back to energy VAD instead of claiming an uncertain echo match.
  const auto too_late = make_synthetic_near(
      reference, user, [](size_t) { return size_t{8800}; }, 0.6);
  serve_detail::EchoRobustVad outside_vad(vad_config, echo_config);
  const auto outside = run_synthetic_vad(outside_vad, reference, too_late);
  check(outside.starts.size() == 1 && outside.starts[0] == 55,
        "insufficient alignment did not gracefully use the energy fallback");

  // Three independent responses can each be interrupted once. Resetting the
  // reference at each response boundary neither duplicates events nor leaks
  // the preceding response's waveform into the next alignment search.
  serve_detail::EchoRobustVad repeated_vad(vad_config, echo_config);
  size_t repeated_starts = 0;
  size_t repeated_stops = 0;
  for (size_t cycle = 0; cycle < 3; ++cycle) {
    repeated_vad.reset_reference();
    check(repeated_vad.reference_size() == 0,
          "response reset retained stale playback samples");
    const auto response = make_echo_reference(30 * 160, 0x1000 + cycle);
    const auto response_user = make_near_end_user(30 * 160);
    const auto near = make_synthetic_near(
        response, response_user, [](size_t) { return size_t{319}; }, 0.5, 0, 10, 20);
    const auto result = run_synthetic_vad(repeated_vad, response, near);
    check(result.starts == std::vector<size_t>{10} &&
              result.stops == std::vector<size_t>{29},
          "repeated barge-in did not start and stop exactly once per response");
    repeated_starts += result.starts.size();
    repeated_stops += result.stops.size();
  }

  // Old-response audio is intentionally not suppressed after a response reset.
  const auto old_response = make_echo_reference(80 * 160, 0xaaa);
  const auto new_response = make_echo_reference(80 * 160, 0xbbb);
  const auto response_user = make_near_end_user(80 * 160);
  const auto old_echo = make_synthetic_near(
      old_response, response_user, [](size_t) { return size_t{640}; }, 0.5);
  repeated_vad.reset_reference();
  const auto stale = run_synthetic_vad(repeated_vad, new_response, old_echo);
  check(stale.starts.size() == 1 && stale.starts[0] == 4,
        "stale playback reference leaked across response generations");

  serve_detail::EchoRobustVad session_a(vad_config, echo_config);
  serve_detail::EchoRobustVad session_b(vad_config, echo_config);
  const auto isolated_a = run_synthetic_vad(session_a, reference, jittered);
  const auto isolated_b = run_synthetic_vad(session_b, {}, jittered);
  check(isolated_a.starts.empty() && !isolated_b.starts.empty(),
        "playback reference or suppression state leaked across sessions");

  // Native TTS commonly emits 24 kHz. Analytic bandlimited tones provide an
  // independent 16 kHz near-end signal while the wrapper resamples 24 kHz PCM.
  constexpr size_t kResampleFrames = 100;
  std::vector<int16_t> reference_24k(kResampleFrames * 240);
  std::vector<int16_t> near_16k(kResampleFrames * 160, 0);
  const auto analytic = [](double seconds) {
    return 7000.0 * std::sin(2.0 * 3.14159265358979323846 * 397.0 * seconds) +
           4000.0 * std::sin(2.0 * 3.14159265358979323846 * 1153.0 * seconds);
  };
  for (size_t i = 0; i < reference_24k.size(); ++i) {
    reference_24k[i] = static_cast<int16_t>(analytic(i / 24000.0));
  }
  constexpr size_t kDelay = 1168;
  for (size_t i = kDelay; i < near_16k.size(); ++i) {
    near_16k[i] = static_cast<int16_t>(0.6 * analytic((i - kDelay) / 16000.0));
  }
  serve_detail::EchoRobustVad resampled(vad_config, echo_config);
  const auto resample_result =
      run_synthetic_vad(resampled, reference_24k, near_16k, 24000);
  check(resample_result.starts.empty() && resample_result.stops.empty(),
        "24 kHz playback reference did not suppress its 16 kHz echo");
  check(resampled.last_alignment().aligned,
        "24 kHz reference did not produce a final alignment");

  std::cout << "ECHO_VAD_SYNTHETIC delay_jitter_false_starts=0/1000 "
               "jitter_audio_ms=10000 processing_ms="
            << elapsed_ms
            << " max_candidates=" << jitter.max_candidates
            << " out_of_window_fallback_detection_ms=10 repeated_barge_ins="
            << repeated_starts << "/" << repeated_stops
            << " session_isolation=PASS response_reset=PASS resample_24k=PASS\n";
}


void test_stage_submit_fallback_and_failure_completion() {
  IpcDir dir = IpcDir::create("stagesubmit");
  PubSocket aborts(dir.endpoint("abort"));
  aborts.bind();
  PullSocket completions(dir.endpoint("done"), /*bind=*/true);
  completions.start();

  std::mutex mu;
  std::vector<Value> work;
  auto compute = [&](const Value& input) {
    std::lock_guard<std::mutex> lock(mu);
    work.push_back(input);
    return input;
  };
  Stage::Config config;
  config.name = "entry";
  config.recv_endpoint = dir.endpoint("asr");
  config.coordinator_endpoint = dir.endpoint("done");
  config.abort_endpoint = dir.endpoint("abort");
  Stage stage(config, ComputeFn(compute));
  std::thread stage_thread([&] { stage.run(); });
  PushSocket submits(config.recv_endpoint);
  submits.connect();

  Value::Map fallback_inputs;
  fallback_inputs["probe"] = Value("inputs-fallback");
  StagePayload fallback;
  fallback.request_id = "stage-fallback";
  fallback.request.inputs = Value(std::move(fallback_inputs));
  SubmitMessage first;
  first.request_id = "stage-fallback";
  first.data = fallback.to_value();
  submits.send(Message{first});

  StagePayload mismatched;
  mismatched.request_id = "other-id";
  SubmitMessage second;
  second.request_id = "stage-mismatch";
  second.data = mismatched.to_value();
  submits.send(Message{second});

  std::vector<CompleteMessage> done;
  const auto deadline = std::chrono::steady_clock::now() + kStateWait;
  while (done.size() < 2 && std::chrono::steady_clock::now() < deadline) {
    auto msg = completions.recv_timeout(50);
    if (!msg) continue;
    if (auto* complete = std::get_if<CompleteMessage>(&*msg)) {
      done.push_back(*complete);
    }
  }
  check(done.size() == 2, "the stage did not complete both submits");
  if (done.size() == 2) {
    // The id mismatch fails on the receive thread while the valid request runs
    // on the scheduler. Either terminal may therefore arrive first.
    const auto fallback_done = std::find_if(
        done.begin(), done.end(), [](const CompleteMessage& complete) {
          return complete.request_id == "stage-fallback";
        });
    const auto mismatch_done = std::find_if(
        done.begin(), done.end(), [](const CompleteMessage& complete) {
          return complete.request_id == "stage-mismatch";
        });
    check(fallback_done != done.end() && fallback_done->success,
          "the fallback submit did not complete successfully");
    if (fallback_done != done.end()) {
      const Value* probe = fallback_done->result.find("probe");
      check(probe != nullptr && probe->as_str() == "inputs-fallback",
            "a submit without payload.data did not compute on request.inputs");
    }
    check(work.size() == 1 && work[0].find("probe") != nullptr,
          "the scheduler received the wrong fallback input");
    check(mismatch_done != done.end() && !mismatch_done->success,
          "a payload request_id mismatch did not fail its request");
    check(mismatch_done != done.end() && mismatch_done->error &&
              mismatch_done->error->find("differs") != std::string::npos,
          "the failure completion lost its reason");
  }
  stage.stop();
  stage_thread.join();
  submits.close();
  completions.close();
  aborts.close();
}


void test_stage_dual_channel_abort_emits_one_terminal() {
  IpcDir dir = IpcDir::create("stagedualabort");
  PubSocket aborts(dir.endpoint("abort"));
  aborts.bind();
  PullSocket completions(dir.endpoint("done"), /*bind=*/true);
  completions.start();
  std::promise<void> entered;
  auto entered_future = entered.get_future();
  CancellableComputeFn compute = [&](const Value& input, const AbortCheck& abort) {
    if (input.as_str() == "block") {
      entered.set_value();
      while (!abort || !abort()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      throw RequestAborted("deterministic dual-channel abort");
    }
    return input;
  };
  Stage::Config config;
  config.name = "video";
  config.recv_endpoint = dir.endpoint("video");
  config.coordinator_endpoint = dir.endpoint("done");
  config.abort_endpoint = dir.endpoint("abort");
  Stage stage(config, std::move(compute));
  std::thread stage_thread([&] { stage.run(); });
  PushSocket controls(config.recv_endpoint);
  controls.connect();
  auto submit = [&](const std::string& id, const std::string& input) {
    StagePayload payload;
    payload.request_id = id;
    payload.request.inputs = Value(input);
    SubmitMessage message;
    message.request_id = id;
    message.data = payload.to_value();
    controls.send(Message{message});
  };
  submit("dual-abort", "block");
  check(entered_future.wait_for(kStateWait) == std::future_status::ready,
        "cancellable Stage request did not enter compute");
  // Let the SUB subscription propagate, then exercise both channels repeatedly.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  for (int index = 0; index < 3; ++index) {
    controls.send(Message{AbortMessage{"dual-abort"}});
    aborts.publish(AbortMessage{"dual-abort"});
  }

  std::vector<CompleteMessage> done;
  auto receive_until = [&](const std::string& id) {
    const auto deadline = std::chrono::steady_clock::now() + kStateWait;
    while (std::chrono::steady_clock::now() < deadline) {
      auto message = completions.recv_timeout(50);
      if (!message) continue;
      if (auto* complete = std::get_if<CompleteMessage>(&*message)) {
        done.push_back(*complete);
        if (complete->request_id == id) return;
      }
    }
    check(false, ("Stage did not settle " + id).c_str());
  };
  receive_until("dual-abort");
  submit("abort-recovery", "recovered");
  receive_until("abort-recovery");
  // Drain delayed PUB deliveries before asserting the raw terminal count.
  const auto quiet_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
  while (std::chrono::steady_clock::now() < quiet_deadline) {
    auto message = completions.recv_timeout(20);
    if (message && std::holds_alternative<CompleteMessage>(*message)) {
      done.push_back(std::get<CompleteMessage>(*message));
    }
  }
  stage.stop();
  stage_thread.join();
  controls.close();
  completions.close();
  aborts.close();

  const size_t abort_terminals = static_cast<size_t>(std::count_if(
      done.begin(), done.end(), [](const CompleteMessage& complete) {
        return complete.request_id == "dual-abort" && !complete.success;
      }));
  check(abort_terminals == 1,
        ("dual-channel abort emitted " + std::to_string(abort_terminals) +
         " native terminals instead of one").c_str());
  const auto recovery = std::find_if(
      done.begin(), done.end(), [](const CompleteMessage& complete) {
        return complete.request_id == "abort-recovery";
      });
  check(recovery != done.end() && recovery->success &&
            recovery->result.as_str() == "recovered",
        "Stage was not usable after duplicate abort delivery");
}


void test_stage_heartbeat_reregisters_after_coordinator_restart() {
  IpcDir dir = IpcDir::create("stageheartbeat");
  auto compute = [](const Value& input) { return input; };
  Stage::Config config;
  config.name = "entry";
  config.recv_endpoint = dir.endpoint("asr");
  config.coordinator_endpoint = dir.endpoint("done");
  config.abort_endpoint = dir.endpoint("abort");
  config.announce_ready = true;
  config.ready_heartbeat_ms = 50;
  Stage stage(config, ComputeFn(compute));
  std::thread stage_thread([&] { stage.run(); });

  auto run_request = [](Coordinator& coordinator) {
    StagePayload payload;
    Value::Map inputs;
    inputs["probe"] = Value("heartbeat");
    payload.request.inputs = Value(std::move(inputs));
    const std::string id = coordinator.submit(std::move(payload), "entry");
    if (!coordinator.wait(id, static_cast<double>(kStateWait.count()))) {
      return false;
    }
    const auto info = coordinator.info(id);
    const bool completed = info && info->state == "completed";
    coordinator.release(id);
    return completed;
  };

  {
    Coordinator first(dir.endpoint("done"), dir.endpoint("abort"));
    first.register_stage("entry", dir.endpoint("asr"), /*require_ready=*/true);
    first.start();
    std::thread pump([&] { first.run(); });
    wait_until([&] { return first.stage_ready("entry"); },
               "coordinator #1 never saw the stage ready");
    check(run_request(first), "request through coordinator #1 did not complete");
    first.stop();
    pump.join();
  }  // The destructor closes and unbinds the completion and abort endpoints.

  // Same endpoints, new process identity: the stage is still running.
  Coordinator second(dir.endpoint("done"), dir.endpoint("abort"));
  second.register_stage("entry", dir.endpoint("asr"), /*require_ready=*/true);
  second.start();
  std::thread pump([&] { second.run(); });
  wait_until([&] { return second.stage_ready("entry"); },
             "the running stage did not re-register with coordinator #2");
  check(run_request(second), "request through coordinator #2 did not complete");
  second.stop();
  pump.join();

  stage.stop();
  stage_thread.join();
}


void test_upstream_media_proxy_routes() {
  httplib::Server upstream;
  std::mutex mu;
  std::vector<std::string> seen;
  std::string edit_model;
  auto note = [&](const char* route) {
    std::lock_guard<std::mutex> lock(mu);
    seen.push_back(route);
  };
  const std::string mp4 = std::string("\0\0\0\x18", 4) + "ftypmp42video";
  upstream.Post("/v1/images/generations",
                [&](const httplib::Request& req, httplib::Response& res) {
                  const json body = json::parse(req.body, nullptr, false);
                  note("POST /v1/images/generations");
                  if (body.is_discarded() || !body.is_object() ||
                      body.value("prompt", "") == "teapot") {
                    res.status = 418;
                    res.set_content(
                        R"({"error":{"message":"upstream teapot"}})",
                        "application/json");
                    return;
                  }
                  if (body.value("model", "") != "upstream-image") {
                    res.status = 400;
                    res.set_content(
                        R"({"error":{"message":"model was not replaced"}})",
                        "application/json");
                    return;
                  }
                  res.set_content(R"({"data":[{"b64_json":"aW1n"}]})",
                                  "application/json");
                });
  upstream.Post("/v1/images/edits",
                [&](const httplib::Request& req, httplib::Response& res) {
                  {
                    std::lock_guard<std::mutex> lock(mu);
                    seen.push_back("POST /v1/images/edits");
                    edit_model = req.form.get_field("model");
                  }
                  if (!req.is_multipart_form_data() ||
                      !req.form.has_file("image")) {
                    res.status = 400;
                    res.set_content(
                        R"({"error":{"message":"missing multipart image"}})",
                        "application/json");
                    return;
                  }
                  res.set_content(R"({"data":[{"b64_json":"ZWRpdA=="}]})",
                                  "application/json");
                });
  upstream.Post("/v1/videos",
                [&](const httplib::Request&, httplib::Response& res) {
                  note("POST /v1/videos");
                  res.set_content(
                      R"({"id":"vid-1","object":"video","status":"queued"})",
                      "application/json");
                });
  upstream.Get(R"(/v1/videos/([A-Za-z0-9_\-]{1,128}))",
               [&](const httplib::Request&, httplib::Response& res) {
                 note("GET /v1/videos/{id}");
                 res.set_content(
                     R"({"id":"vid-1","object":"video","status":"completed"})",
                     "application/json");
               });
  upstream.Get(R"(/v1/videos/([A-Za-z0-9_\-]{1,128})/content)",
               [&](const httplib::Request&, httplib::Response& res) {
                 note("GET /v1/videos/{id}/content");
                 res.set_content(mp4, "video/mp4");
               });
  upstream.Delete(R"(/v1/videos/([A-Za-z0-9_\-]{1,128}))",
                  [&](const httplib::Request&, httplib::Response& res) {
                    note("DELETE /v1/videos/{id}");
                    res.set_content(R"({"id":"vid-1","deleted":true})",
                                    "application/json");
                  });

  const int upstream_port = upstream.bind_to_any_port("127.0.0.1");
  check(upstream_port > 0, "the mock upstream did not bind");
  std::thread upstream_thread([&] { upstream.listen_after_bind(); });

  Harness h("upstreamproxy");
  const std::string upstream_base =
      "http://127.0.0.1:" + std::to_string(upstream_port);

  ApiConfig image_config;
  image_config.host = "127.0.0.1";
  image_config.port = 0;
  image_config.model = "local-image";
  image_config.upstream_kind = "sglang";
  image_config.upstream_base_url = upstream_base;
  image_config.upstream_model = "upstream-image";
  image_config.upstream_variant = "image";
  OpenAIApi image_api(h.coordinator, image_config);
  check(image_api.bind(), "the image proxy did not bind");
  std::thread image_thread([&] { image_api.listen(); });

  httplib::Client image_client("127.0.0.1", image_api.bound_port());
  image_client.set_read_timeout(10, 0);
  const auto generated = image_client.Post(
      "/v1/images/generations",
      json{{"model", "local-image"}, {"prompt", "a cat"}}.dump(),
      "application/json");
  check(generated && generated->status == 200,
        "image generation did not forward the upstream 200");
  check(generated && generated->body.find("b64_json") != std::string::npos,
        "image generation lost the upstream body");

  httplib::UploadFormDataItems edit_items = {
      {"image", std::string("img-bytes"), "a.png", "image/png"},
      {"prompt", "edit it", "", "text/plain"},
      {"model", "local-image", "", "text/plain"},
  };
  const auto edited = image_client.Post("/v1/images/edits", edit_items);
  check(edited && edited->status == 200,
        "image edit did not forward the upstream 200");
  {
    std::lock_guard<std::mutex> lock(mu);
    check(edit_model == "upstream-image",
          "image edit did not replace the model with the upstream model");
  }

  const auto teapot = image_client.Post(
      "/v1/images/generations", json{{"prompt", "teapot"}}.dump(),
      "application/json");
  check(teapot && teapot->status == 418,
        "an upstream 4xx did not reach the caller unchanged");
  check(teapot && teapot->body.find("\"type\":\"upstream_error\"") !=
                      std::string::npos,
        "an upstream error lost its error type");

  ApiConfig video_config = image_config;
  video_config.model = "local-video";
  video_config.upstream_model = "upstream-video";
  video_config.upstream_variant = "video";
  OpenAIApi video_api(h.coordinator, video_config);
  check(video_api.bind(), "the video proxy did not bind");
  std::thread video_thread([&] { video_api.listen(); });

  httplib::Client video_client("127.0.0.1", video_api.bound_port());
  video_client.set_read_timeout(10, 0);
  const auto created = video_client.Post(
      "/v1/videos", json{{"model", "local-video"}, {"prompt", "a river"}}.dump(),
      "application/json");
  check(created && created->status == 200 &&
            created->body.find("\"id\":\"vid-1\"") != std::string::npos,
        "video create did not forward the upstream job");
  const auto video_status = video_client.Get("/v1/videos/vid-1");
  check(video_status && video_status->status == 200 &&
            video_status->body.find("completed") != std::string::npos,
        "video status did not forward the upstream job state");
  const auto content = video_client.Get("/v1/videos/vid-1/content");
  check(content && content->status == 200 &&
            content->body.find("ftypmp42") != std::string::npos,
        "video content did not stream the upstream bytes");
  check(content &&
            content->get_header_value("Content-Type").rfind("video/mp4", 0) == 0,
        "video content lost its media type");
  const auto removed = video_client.Delete("/v1/videos/vid-1");
  check(removed && removed->status == 200 &&
            removed->body.find("\"deleted\":true") != std::string::npos,
        "video delete did not forward the upstream response");

  {
    std::lock_guard<std::mutex> lock(mu);
    for (const char* route :
         {"POST /v1/images/generations", "POST /v1/images/edits",
          "POST /v1/videos", "GET /v1/videos/{id}",
          "GET /v1/videos/{id}/content", "DELETE /v1/videos/{id}"}) {
      bool found = false;
      for (const std::string& entry : seen) found = found || entry == route;
      check(found, "a proxy route never reached the upstream");
    }
  }

  image_api.stop();
  video_api.stop();
  image_thread.join();
  video_thread.join();
  upstream.stop();
  upstream_thread.join();
}

void test_gdr_rdma_config_stripes_and_wire_schema() {
  // 1. Config parsing + validation
  std::map<std::string, Value> cfg_map;
  cfg_map["ib_dev"] = Value("mlx5_1");
  cfg_map["ib_port"] = Value(1);
  cfg_map["gid_index"] = Value(3);
  cfg_map["device"] = Value(1);
  cfg_map["traffic_class"] = Value(236);
  cfg_map["num_qps"] = Value(4);
  const gdr::GdrTransportConfig cfg = gdr_config_from_map(cfg_map);
  check(cfg.ib_dev == "mlx5_1" && cfg.gid_index == 3 && cfg.cuda_device == 1 &&
            cfg.traffic_class == 236 && cfg.num_qps == 4,
        "gdr_config_from_map lost fields");

  bool bad_threw = false;
  try {
    std::map<std::string, Value> bad = cfg_map;
    bad["num_qps"] = Value(0);
    (void)gdr_config_from_map(bad);
  } catch (const ProtocolError&) {
    bad_threw = true;
  }
  check(bad_threw, "invalid num_qps=0 must throw ProtocolError");

  // 2. Stripe planner alignment & full coverage
  const auto small_stripes = gdr::plan_gdr_stripes(4096, 4);
  check(small_stripes.size() == 1 && small_stripes[0].offset == 0 &&
            small_stripes[0].length == 4096,
        "small payload below min_stripe_bytes should stay on 1 QP");

  const size_t total_big = (16u << 20) + 123;
  const auto big_stripes = gdr::plan_gdr_stripes(total_big, 4, 65536, 4096);
  check(big_stripes.size() == 4, "16 MiB payload should stripe across 4 QPs");
  size_t covered = 0;
  for (size_t i = 0; i < big_stripes.size(); ++i) {
    check(big_stripes[i].offset == covered, "stripe offset discontinuity");
    if (i + 1 < big_stripes.size()) {
      check((big_stripes[i].length % 4096) == 0,
            "non-final stripe must be 4 KiB MTU-aligned");
    }
    covered += big_stripes[i].length;
  }
  check(covered == total_big, "stripes did not cover exact payload length");

  // 3. MessagePack wire round-trip for GdrEndpointInfo + GID formatting
  gdr::GdrEndpointInfo ep;
  ep.gid = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 26, 46, 242, 66};
  ep.lid = 0;
  ep.psn = 0x123456;
  ep.mtu = 4096;
  ep.ib_port = 1;
  ep.gid_index = 3;
  ep.traffic_class = 236;
  ep.qp_nums = {101, 102, 103, 104};
  ep.remote_addr = 0x7f1234560000ull;
  ep.rkey = 0xdeadbeefu;
  ep.buffer_bytes = 256ull << 20;

  check(gdr::format_gid(ep.gid) == "::ffff:26.46.242.66",
        "IPv4-mapped RoCEv2 GID formatting mismatch");
  const Value packed_val = unpack(pack(gdr_endpoint_to_value(ep)));
  const gdr::GdrEndpointInfo rt = gdr_endpoint_from_value(packed_val);
  check(rt.gid == ep.gid && rt.psn == ep.psn && rt.mtu == ep.mtu &&
            rt.traffic_class == ep.traffic_class && rt.qp_nums == ep.qp_nums &&
            rt.remote_addr == ep.remote_addr && rt.rkey == ep.rkey &&
            rt.buffer_bytes == ep.buffer_bytes,
        "GdrEndpointInfo MessagePack round-trip mismatch");

  // 4. Factory error contract on non-RDMA builds
  if (!gdr::gdr_compiled_in()) {
    bool factory_threw = false;
    try {
      (void)create_relay("gdr_rdma", cfg_map);
    } catch (const ProtocolError&) {
      factory_threw = true;
    }
    check(factory_threw,
          "create_relay(gdr_rdma) must raise ProtocolError when not compiled in");
  }
}


}  // namespace uctest
}  // namespace umminfer
