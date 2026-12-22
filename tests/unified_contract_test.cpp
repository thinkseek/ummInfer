// SPDX-License-Identifier: Apache-2.0
// Lean entry: scanner-pinned regression tests plus main() registering
// every modular domain slice through the shared harness header.
#include "unified_contract/harness.hpp"

namespace umminfer {
namespace uctest {

void test_public_http_wave7_media_passthrough_and_tts_chunk_meta() {
  Harness h("wave7media");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "wave7 server did not bind");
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

  const std::string sample_pcm(64, '\x11');
  const std::string sample_wav = audio::wav_from_pcm16(sample_pcm, 24000);
  const std::string wav_b64 = util::base64_encode(sample_wav);
  const std::string wav_data_url = "data:audio/wav;base64," + wav_b64;
  const std::string img_data_url =
      "data:image/png;base64," + util::base64_encode("PNGDATA");
  const std::string vid_img_data_url =
      "data:image/jpeg;base64," + util::base64_encode("VIDFRAME");

  // 1. Mixed chat with image.steps/image.image, video.num_frames/steps/guidance_scale,
  //    and audio.ref_audio forwards every field intact.
  {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"},
                                         {"content", "remix"}}})},
        {"stream", false},
        {"modalities", nlohmann::json::array({"text", "image", "audio", "video"})},
        {"image",
         {{"prompt", "lantern"},
          {"size", "1024x1024"},
          {"steps", 4},
          {"seed", 42},
          {"image", img_data_url},
          {"output_format", "png"}}},
        {"audio",
         {{"voice", "clone"},
          {"format", "wav"},
          {"ref_audio", wav_data_url}}},
        {"video",
         {{"prompt", "waves"},
          {"size", "704x480"},
          {"seconds", 2},
          {"fps", 16},
          {"num_frames", 17},
          {"steps", 15},
          {"guidance_scale", 4.5},
          {"seed", 7},
          {"image", vid_img_data_url},
          {"output_format", "mp4"}}}};
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/chat/completions", body);
    });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "wave7 mixed request did not reach VLM");
    if (vlm) h.complete(vlm->request_id, "vlm", true, text_result("ok"));

    auto img = h.next_submit(h.image_recv);
    check(img.has_value(), "wave7 image leg not submitted");
    if (img) {
      StagePayload p = StagePayload::from_value(img->data);
      const Value& in = p.request.inputs;
      check(in.find("steps") && in.find("steps")->as_int() == 4,
            "image.steps did not reach image stage");
      check(in.find("image") && in.find("image")->as_str() == img_data_url,
            "image.image data URL did not reach image stage");
      h.complete(img->request_id, "image", true,
                 artifact_result("image", "image/png", "PNG1"));
    }

    auto tts = h.next_submit(h.tts_recv);
    check(tts.has_value(), "wave7 tts leg not submitted");
    if (tts) {
      StagePayload p = StagePayload::from_value(tts->data);
      const Value& in = p.request.inputs;
      check(in.find("ref_audio") && in.find("ref_audio")->is_bin() &&
                in.find("ref_audio")->as_bin() == sample_wav,
            "audio.ref_audio binary WAV did not reach tts stage");
      h.complete(tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav", sample_wav));
    }

    auto vid = h.next_submit(h.video_recv);
    check(vid.has_value(), "wave7 video leg not submitted");
    if (vid) {
      StagePayload p = StagePayload::from_value(vid->data);
      const Value& in = p.request.inputs;
      check(in.find("num_frames") && in.find("num_frames")->as_int() == 17,
            "video.num_frames did not reach video stage");
      check(in.find("steps") && in.find("steps")->as_int() == 15,
            "video.steps did not reach video stage");
      check(in.find("guidance_scale") &&
                in.find("guidance_scale")->as_double() == 4.5,
            "video.guidance_scale did not reach video stage");
      check(in.find("image") && in.find("image")->as_str() == vid_img_data_url,
            "video.image data URL did not reach video stage");
      h.complete(vid->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4DATA"));
    }

    const auto resp = fut.get();
    check(resp.status == 200, "wave7 mixed request did not return 200");
  }

  // 2. POST /v1/audio/speech accepts ref_audio (raw base64 WAV) and rejects bad WAV.
  {
    const auto bad = post_json("/v1/audio/speech",
                               {{"model", "qwen3-unified"},
                                {"input", "hello"},
                                {"ref_audio", util::base64_encode("not-a-wav")}});
    check(bad.status == 400, "speech must reject invalid ref_audio WAV");

    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/audio/speech",
                       {{"model", "qwen3-unified"},
                        {"input", "clone me"},
                        {"voice", "clone"},
                        {"ref_audio", wav_b64}});
    });
    auto tts = h.next_submit(h.tts_recv);
    check(tts.has_value(), "speech ref_audio did not reach tts stage");
    if (tts) {
      StagePayload p = StagePayload::from_value(tts->data);
      const Value& in = p.request.inputs;
      check(in.find("ref_audio") && in.find("ref_audio")->is_bin() &&
                in.find("ref_audio")->as_bin() == sample_wav,
            "speech ref_audio binary WAV did not reach tts stage");
      h.complete(tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav", sample_wav));
    }
    const auto resp = fut.get();
    check(resp.status == 200 && resp.body == sample_wav,
          "speech with ref_audio did not return WAV");
  }

  // 3. Invalid image.steps / image.image / video.steps / video.guidance_scale -> 400.
  {
    auto bad_chat = [&](nlohmann::json patch) {
      nlohmann::json body = {
          {"model", "qwen3-unified"},
          {"messages", nlohmann::json::array(
                           {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
          {"stream", false}};
      for (auto it = patch.begin(); it != patch.end(); ++it) {
        body[it.key()] = it.value();
      }
      return post_json("/v1/chat/completions", body).status;
    };
    check(bad_chat({{"image", {{"steps", 0}}}}) == 400,
          "image.steps=0 must return 400");
    check(bad_chat({{"image", {{"image", "http://example.com/a.png"}}}}) == 400,
          "image.image http URL must return 400");
    check(bad_chat({{"video", {{"num_frames", 0}}}}) == 400,
          "video.num_frames=0 must return 400");
    check(bad_chat({{"video", {{"num_frames", 242}}}}) == 400,
          "video.num_frames=242 must return 400 (contract ceiling 241)");
    check(bad_chat({{"video", {{"steps", 101}}}}) == 400,
          "video.steps=101 must return 400");
    check(bad_chat({{"video", {{"guidance_scale", -1.0}}}}) == 400,
          "negative video.guidance_scale must return 400");
    check(bad_chat({{"video", {{"guidance_scale", 31.0}}}}) == 400,
          "video.guidance_scale=31 must return 400 (contract ceiling 30)");
    check(bad_chat({{"video",
                     {{"seed", nlohmann::json(
                         std::numeric_limits<uint64_t>::max())}}}}) == 400,
          "video.seed above signed 64-bit must return 400");
    check(bad_chat({{"image",
                     {{"seed", nlohmann::json(
                         std::numeric_limits<uint64_t>::max())}}}}) == 400,
          "image.seed above signed 64-bit must return 400");
    check(bad_chat({{"video", {{"image", "http://example.com/f.png"}}}}) == 400,
          "video.image http URL must return 400");
    check(bad_chat({{"video", {{"image", 42}}}}) == 400,
          "video.image non-string must return 400");
  }

  // 4. Streamed TTS chunk dynamically propagates sample_rate and channels.
  {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "hi"}}})},
        {"stream", true},
        {"modalities", nlohmann::json::array({"text", "audio"})},
        {"audio", {{"voice", "vivian"}, {"format", "wav"}, {"stream", true}}}};
    auto fut = std::async(std::launch::async, [&] {
      return post_json("/v1/chat/completions", body);
    });
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "streamed tts meta test did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm", text_chunk("Hello world.", false));
      h.complete(vlm->request_id, "vlm", true, text_result("Hello world."));
    }
    auto tts = h.next_submit(h.tts_recv);
    check(tts.has_value(), "streamed tts meta test did not reach TTS");
    if (tts) {
      Value::Map chunk;
      chunk["audio"] = Value::bin(std::string(32, '\x01'));
      chunk["index"] = Value(int64_t{0});
      chunk["sample_rate"] = Value(int64_t{48000});
      chunk["channels"] = Value(int64_t{2});
      h.stream(tts->request_id, "tts", Value(std::move(chunk)));
      Value::Map extra;
      extra["streamed"] = Value(true);
      h.complete(tts->request_id, "tts", true,
                 artifact_result("audio", "audio/wav", sample_wav,
                                 std::move(extra)));
    }
    const auto resp = fut.get();
    check(resp.status == 200 &&
              resp.body.find("\"sample_rate\":48000") != std::string::npos &&
              resp.body.find("\"channels\":2") != std::string::npos,
          "streamed TTS chunk did not propagate dynamic sample_rate/channels");
  }

  // 5. C++ OpenAIClient::speech and OpenAIClient::chat Wave 9 struct parity.
  {
    client::OpenAIConfig cfg;
    cfg.base_url = base + "/v1";
    cfg.model = "qwen3-unified";
    cfg.timeout = client::Milliseconds{8000};
    client::OpenAIClient cli(cfg);

    // OpenAIClient::speech with ref_audio
    {
      client::SpeechRequest sreq;
      sreq.input = "hello clone";
      sreq.voice = "clone";
      sreq.response_format = "wav";
      sreq.ref_audio = wav_data_url;
      auto fut = std::async(std::launch::async, [&] { return cli.speech(sreq); });
      auto tts = h.next_submit(h.tts_recv);
      check(tts.has_value(), "OpenAIClient::speech did not reach tts stage");
      if (tts) {
        StagePayload p = StagePayload::from_value(tts->data);
        check(p.request.inputs.find("ref_audio") &&
                  p.request.inputs.find("ref_audio")->as_bin() == sample_wav,
              "OpenAIClient::speech ref_audio binary WAV mismatch");
        h.complete(tts->request_id, "tts", true,
                   artifact_result("audio", "audio/wav", sample_wav));
      }
      check(fut.get() == sample_wav, "OpenAIClient::speech WAV bytes mismatch");
    }

    // OpenAIClient::chat with ImageOutput{steps,image}, AudioOutput{ref_audio},
    // VideoOutput{num_frames,steps,guidance_scale}
    {
      client::ChatRequest creq;
      creq.messages.push_back({"user", "all"});
      creq.modalities = {"text", "image", "audio", "video"};
      client::ImageOutput io;
      io.prompt = "lantern";
      io.size = "512x512";
      io.steps = 4;
      io.image = img_data_url;
      creq.image = io;
      client::AudioOutput ao;
      ao.voice = "clone";
      ao.ref_audio = wav_b64;
      creq.audio = ao;
      client::VideoOutput vo;
      vo.prompt = "waves";
      vo.size = "480x320";
      vo.num_frames = 13;
      vo.steps = 15;
      vo.guidance_scale = 5.0;
      creq.video = vo;
      auto fut = std::async(std::launch::async, [&] { return cli.chat(creq); });
      if (auto vlm = h.next_submit(h.vlm_recv)) {
        h.complete(vlm->request_id, "vlm", true, text_result("ok"));
      }
      if (auto img = h.next_submit(h.image_recv)) {
        StagePayload p = StagePayload::from_value(img->data);
        check(p.request.inputs.find("steps")->as_int() == 4 &&
                  p.request.inputs.find("image")->as_str() == img_data_url,
              "OpenAIClient::chat image fields mismatch");
        h.complete(img->request_id, "image", true,
                   artifact_result("image", "image/png", "PNG1"));
      }
      if (auto tts = h.next_submit(h.tts_recv)) {
        StagePayload p = StagePayload::from_value(tts->data);
        check(p.request.inputs.find("ref_audio")->as_bin() == sample_wav,
              "OpenAIClient::chat audio.ref_audio mismatch");
        h.complete(tts->request_id, "tts", true,
                   artifact_result("audio", "audio/wav", sample_wav));
      }
      if (auto vid = h.next_submit(h.video_recv)) {
        StagePayload p = StagePayload::from_value(vid->data);
        check(p.request.inputs.find("num_frames")->as_int() == 13 &&
                  p.request.inputs.find("steps")->as_int() == 15 &&
                  p.request.inputs.find("guidance_scale")->as_double() == 5.0,
              "OpenAIClient::chat video fields mismatch");
        h.complete(vid->request_id, "video", true,
                   artifact_result("video", "video/mp4", "MP4DATA"));
      }
      const client::ChatResponse cresp = fut.get();
      check(cresp.artifacts.size() == 3, "OpenAIClient::chat expected 3 artifacts");
    }
  }

  api.stop();
  server_thread.join();
  wait_until([&]() -> bool { return engine.in_flight() == 0; },
             "wave7 requests stayed in flight");
}


void test_narrative_semantic_route_corpus() {
  struct ExpectedRoute {
    const char* id;
    NarrativeRoute route;
    bool explicit_decision;
    bool single_visual;
  };
  const ExpectedRoute kExpected[] = {
      {"dev-text-01", NarrativeRoute::kTextOnly, true, false},
      {"dev-text-02", NarrativeRoute::kTextOnly, true, false},
      {"dev-text-03", NarrativeRoute::kTextOnly, true, false},
      {"dev-text-04", NarrativeRoute::kTextOnly, true, false},
      {"dev-text-05", NarrativeRoute::kTextOnly, true, false},
      {"dev-static-01", NarrativeRoute::kStaticImage, true, true},
      {"dev-static-02", NarrativeRoute::kStaticImage, true, true},
      {"dev-static-03", NarrativeRoute::kStaticImage, true, true},
      {"dev-static-04", NarrativeRoute::kStaticImage, true, true},
      {"dev-static-05", NarrativeRoute::kStaticImage, true, true},
      {"dev-dynamic-01", NarrativeRoute::kDynamicVideo, true, true},
      {"dev-dynamic-02", NarrativeRoute::kDynamicVideo, true, true},
      {"dev-dynamic-03", NarrativeRoute::kDynamicVideo, true, true},
      {"dev-dynamic-04", NarrativeRoute::kDynamicVideo, true, true},
      {"dev-dynamic-05", NarrativeRoute::kDynamicVideo, true, true},
      {"dev-followup-01", NarrativeRoute::kTextOnly, false, false},
      {"dev-followup-02", NarrativeRoute::kTextOnly, false, false},
      {"dev-followup-03", NarrativeRoute::kTextOnly, false, false},
      {"dev-followup-04", NarrativeRoute::kTextOnly, false, false},
      {"dev-followup-05", NarrativeRoute::kTextOnly, true, false},
      {"hold-text-01", NarrativeRoute::kTextOnly, true, false},
      {"hold-text-02", NarrativeRoute::kTextOnly, true, false},
      {"hold-text-03", NarrativeRoute::kTextOnly, true, false},
      {"hold-text-04", NarrativeRoute::kTextOnly, true, false},
      {"hold-text-05", NarrativeRoute::kTextOnly, true, false},
      {"hold-static-01", NarrativeRoute::kStaticImage, true, true},
      {"hold-static-02", NarrativeRoute::kStaticImage, true, true},
      {"hold-static-03", NarrativeRoute::kStaticImage, true, true},
      {"hold-static-04", NarrativeRoute::kStaticImage, true, true},
      {"hold-static-05", NarrativeRoute::kStaticImage, true, true},
      {"hold-dynamic-01", NarrativeRoute::kDynamicVideo, true, true},
      {"hold-dynamic-02", NarrativeRoute::kDynamicVideo, true, true},
      {"hold-dynamic-03", NarrativeRoute::kDynamicVideo, true, true},
      {"hold-dynamic-04", NarrativeRoute::kDynamicVideo, true, true},
      {"hold-dynamic-05", NarrativeRoute::kDynamicVideo, true, true},
      {"hold-followup-01", NarrativeRoute::kTextOnly, false, false},
      {"hold-followup-02", NarrativeRoute::kTextOnly, false, false},
      {"hold-followup-03", NarrativeRoute::kTextOnly, false, false},
      {"hold-followup-04", NarrativeRoute::kTextOnly, false, false},
      {"hold-followup-05", NarrativeRoute::kTextOnly, false, false},
  };

  std::ifstream suite_file("benchmarks/ns03-routing/suite.json");
  if (suite_file.good()) {
    json suite = json::parse(suite_file);
    std::map<std::string, std::string> prompts;
    for (const auto& case_value : suite["cases"]) {
      prompts[case_value["id"].get<std::string>()] =
          case_value["prompt"].get<std::string>();
    }
    check(prompts.size() == 40, "W2 corpus: frozen suite must contain 40 cases");
    for (const ExpectedRoute& expected : kExpected) {
      const auto it = prompts.find(expected.id);
      check(it != prompts.end(),
            (std::string("W2 corpus missing frozen case ") + expected.id).c_str());
      if (it == prompts.end()) continue;
      const NarrativeRouteDecision decision =
          narrative_semantic_route(it->second);
      check(decision.route == expected.route,
            (std::string("W2 route mismatch for ") + expected.id + " got " +
             narrative_route_name(decision.route))
                .c_str());
      check(decision.explicit_decision == expected.explicit_decision,
            (std::string("W2 explicit-decision mismatch for ") + expected.id)
                .c_str());
      check(decision.single_visual == expected.single_visual,
            (std::string("W2 single-cardinality mismatch for ") + expected.id)
                .c_str());
    }
  }

  // Generic rules beyond the frozen wording: temporal evolution without the
  // word "video" still routes to a dynamic slot; the NS-01 opening requests
  // both a still diagram and a dynamic demonstration (mixed, not cardinality
  // bound); a neutral scene prompt stays non-explicit.
  const NarrativeRouteDecision evolution = narrative_semantic_route(
      "Demonstrate the full evolution of a double pendulum chaotic motion "
      "with moving trajectories");
  check(evolution.route == NarrativeRoute::kDynamicVideo &&
            evolution.explicit_decision,
        "W2 generic evolution rule did not route a motion process to video");
  const NarrativeRouteDecision ns01 = narrative_semantic_route(
      "用通俗方式讲清黑洞吸积盘和引力透镜，配示意图和动态演示");
  check(ns01.route == NarrativeRoute::kMixedVisual && !ns01.single_visual,
        "W2 NS-01 mixed image+motion request was not classified mixed");
  const NarrativeRouteDecision neutral =
      narrative_semantic_route("describe the scene");
  check(neutral.route == NarrativeRoute::kTextOnly &&
            !neutral.explicit_decision,
        "W2 neutral prompt must stay non-explicit so markers stay authoritative");

  // Opening-readiness gate for early admission.
  check(!narrative_opening_ready(""), "W2 opening-ready accepted empty prose");
  check(!narrative_opening_ready("Hi."),
        "W2 opening-ready accepted a two-codepoint fragment");
  check(narrative_opening_ready(
            "Masked self-attention lets every token attend only to earlier positions."),
        "W2 opening-ready rejected a complete opening sentence");
  check(narrative_opening_ready(std::string(48, 'a')),
        "W2 opening-ready rejected a long unpunctuated clause");
}


void test_narrative_semantic_alignment_w2() {
  const std::string kStatic01 =
      "Explain Transformer masked self-attention and include exactly one "
      "clear structure diagram showing tokens, the causal mask, attention "
      "weights, and output.";
  const std::string kDynamic02Zh =
      "用一段原生视频演示一滴墨水滴入清水后扩散的全过程，再简要解释扩散与混合。";
  const std::string kDynamic03 =
      "Show one video of a four-stroke engine completing intake, "
      "compression, power, and exhaust, with the piston and valves moving "
      "in sync.";
  const std::string kText01 =
      "Prove that there are infinitely many prime numbers. Give a rigorous "
      "proof in prose and equations.";
  const std::string kNs01Opening =
      "用通俗方式讲清黑洞吸积盘和引力透镜，配示意图和动态演示";

  auto make_autonomous_request = [&](const std::string& prompt,
                                     int max_slots = 3) {
    StagePayload req = narrative_request(true, true, false, "auto", max_slots);
    Value::Array messages;
    Value::Map user_message;
    user_message["role"] = Value("user");
    user_message["content"] = Value(prompt);
    messages.push_back(Value(std::move(user_message)));
    req.request.inputs["messages"] = Value(std::move(messages));
    req.request.inputs["narrative"]["allow_text_only"] = Value(true);
    return req;
  };
  auto wait_delta_text = [](EventLog& log, const std::string& needle) {
    wait_until(
        [&] {
          for (const UnifiedEvent& event : log.snapshot()) {
            if (event.kind == UnifiedEvent::Kind::kVlmDelta &&
                event.text.find(needle) != std::string::npos) {
              return true;
            }
          }
          return false;
        },
        "W2 streamed prose did not reach the event log");
  };

  // A. dev-static-01 shape: explicit one-image request, VLM emits zero
  // markers. W6: mid-stream semantic preemption is removed (Bug 1A); the
  // stream stays director-only, and the EOF policy recovers slot-0 image
  // with the generator-ready English user instruction as prompt.
  {
    Harness h("w6staticeof");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(make_autonomous_request(kStatic01));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 static request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("Masked self-attention restricts each token to "
                        "earlier positions. ",
                        false));
    wait_delta_text(log, "Masked self-attention");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6 stream path must not semantically preempt the VLM");
    check(h.no_submit(h.image_recv),
          "W6 static request must not admit an image slot mid-stream");

    h.complete(vlm->request_id, "vlm", true,
               text_result("Masked self-attention restricts each token to "
                           "earlier positions."));
    auto image = h.next_submit(h.image_recv);
    check(image.has_value() && image->request_id == id + ":slot:0",
          "W6 EOF recovery image child id is not <id>:slot:0");
    if (image) {
      StagePayload payload = StagePayload::from_value(image->data);
      check(payload.request.inputs.find("prompt")->as_str() == kStatic01,
            "W6 EOF image prompt must be the concrete English user instruction");
    }
    bool slot_event_ok = false;
    int64_t opening_seq = -1;
    int64_t slot_seq = -1;
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVlmDelta &&
          event.text.find("Masked self-attention") != std::string::npos) {
        opening_seq = event.seq;
      }
      if (event.kind == UnifiedEvent::Kind::kVisualSlot &&
          event.slot_id == "slot-0") {
        slot_seq = event.seq;
        slot_event_ok = event.stage_id == std::string(kImageStageId) &&
                        event.text_offset > 0 && event.prompt == kStatic01;
      }
    }
    check(slot_event_ok && opening_seq >= 0 && slot_seq > opening_seq,
          "W6 EOF image slot event metadata or ordering is wrong");
    check(h.no_submit(h.video_recv),
          "W2 static route must not submit a video leg");

    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "W2STATIC"));
    check(engine.wait(id, 5.0), "W2 static EOF request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              log.terminal_count(id) == 1 && terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "W2 static EOF terminal must carry exactly one image leg");
    engine.release(id);
  }

  // B. dev-dynamic-02 shape: explicit Chinese one-video request, zero markers.
  // W6 EOF recovery creates slot-0 video. The raw conversational/non-ASCII
  // instruction is not forwarded verbatim; the policy uses the VLM's clean
  // declarative prose as the recovery prompt.
  {
    Harness h("w6dynamiceofzh");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(make_autonomous_request(kDynamic02Zh));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 zh dynamic request did not reach the VLM");
    if (!vlm) return;
    const std::string kZhProse = "一滴墨水滴入清水后，深色羽流会缓慢扩散。";
    h.stream(vlm->request_id, "vlm", text_chunk(kZhProse, false));
    wait_delta_text(log, "一滴墨水");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6 zh dynamic request must not early-admit mid-stream");
    check(h.no_submit(h.video_recv),
          "W6 zh dynamic request must not submit a video slot mid-stream");

    h.complete(vlm->request_id, "vlm", true, text_result(kZhProse));
    auto video = h.next_submit(h.video_recv);
    check(video.has_value() && video->request_id == id + ":slot:0",
          "W6 EOF zh video child id is not <id>:slot:0");
    if (video) {
      StagePayload payload = StagePayload::from_value(video->data);
      check(payload.request.inputs.find("prompt")->as_str() == kZhProse,
            "W6 EOF zh recovery prompt must be the clean VLM prose, not the "
            "raw conversational instruction");
    }
    bool video_slot_event = false;
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVisualSlot &&
          event.slot_id == "slot-0") {
        video_slot_event = event.stage_id == std::string(kVideoStageId) &&
                           event.prompt == kZhProse;
      }
    }
    check(video_slot_event, "W6 EOF zh slot event is not a video slot");
    check(h.no_submit(h.image_recv),
          "W2 dynamic route must not submit an image leg");

    h.complete(id + ":slot:0", "video", true,
               artifact_result("video", "video/mp4", "W2DYNZH"));
    check(engine.wait(id, 5.0), "W2 zh dynamic EOF request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "W2 zh dynamic EOF terminal must carry exactly one video leg");
    engine.release(id);
  }

  // C. dev-dynamic-03 shape: explicit one-video request but the VLM emits two
  // [[image:]] markers mid-answer. W6 stream path admits no semantic slot;
  // both wrong-modality image markers are calibrated away (tags still
  // stripped from prose). At EOF the policy recovers the single video slot
  // with the English user instruction, leaving exactly one video slot.
  {
    Harness h("w6calibratewrongmodality");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(make_autonomous_request(kDynamic03));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 calibration request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("The four-stroke cycle has four synchronized strokes. ",
                        false));
    wait_delta_text(log, "four synchronized strokes");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6 calibration: no semantic slot may preempt the stream");

    h.stream(vlm->request_id, "vlm",
             text_chunk("The intake stroke draws in the fuel-air mixture. "
                        "[[image: four-stroke engine intake diagram]]",
                        false));
    wait_delta_text(log, "intake stroke draws");
    h.stream(vlm->request_id, "vlm",
             text_chunk("The power stroke ignites the mixture. "
                        "[[image: four-stroke power diagram]]",
                        false));
    wait_delta_text(log, "power stroke ignites");

    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6 calibration: two wrong-modality image markers must be suppressed");
    check(h.no_submit(h.image_recv),
          "W6 calibration: suppressed image markers reached the image stage");

    h.complete(vlm->request_id, "vlm", true,
               text_result("The four-stroke cycle has four synchronized "
                           "strokes. The intake stroke draws in the fuel-air "
                           "mixture. The power stroke ignites the mixture."));
    auto video = h.next_submit(h.video_recv);
    check(video.has_value() && video->request_id == id + ":slot:0",
          "W6 calibration: EOF recovery slot-0 must be the semantic video child");
    if (video) {
      StagePayload payload = StagePayload::from_value(video->data);
      check(payload.request.inputs.find("prompt")->as_str() == kDynamic03,
            "W6 calibration: EOF video prompt must be the English instruction");
    }

    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1,
          "W6 calibration: EOF recovery created more than one slot");
    bool only_video_slot = false;
    bool clean_prose = true;
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVisualSlot &&
          event.slot_id == "slot-0") {
        only_video_slot = event.stage_id == std::string(kVideoStageId);
      }
      if (event.kind == UnifiedEvent::Kind::kVlmDelta &&
          event.text.find("[[") != std::string::npos) {
        clean_prose = false;
      }
    }
    check(only_video_slot && clean_prose,
          "W6 calibration: the surviving slot is not the video route or a tag leaked");
    check(h.no_submit(h.image_recv),
          "W2 calibration: suppressed image markers still reached the image stage");

    h.complete(id + ":slot:0", "video", true,
               artifact_result("video", "video/mp4", "W2CALVID"));
    check(engine.wait(id, 5.0), "W2 calibration request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1 &&
              terminal->legs.as_array().at(0).find("stage")->as_str() ==
                  std::string(kVideoStageId),
          "W2 calibration terminal must carry exactly one video leg");
    engine.release(id);
  }

  // D. dev-text-01 shape: explicit proof/text-only request; a rogue model
  // image marker is suppressed by the semantic gate and the turn completes
  // with zero visual slots.
  {
    Harness h("w2textonlysuppress");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(make_autonomous_request(kText01));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 text-only request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("Euclid's argument is classical. "
                        "[[image: primes and infinity diagram]] "
                        "The contradiction is clear.",
                        false));
    wait_delta_text(log, "Euclid's argument");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W2 explicit text-only route must suppress a model image marker");
    check(h.no_submit(h.image_recv),
          "W2 text-only suppression still submitted an image leg");
    check(h.no_submit(h.video_recv),
          "W2 text-only suppression still submitted a video leg");

    h.complete(vlm->request_id, "vlm", true,
               text_result("Euclid's argument is classical. "
                           "The contradiction is clear."));
    check(engine.wait(id, 5.0), "W2 text-only request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              log.terminal_count(id) == 1,
          "W2 text-only request did not terminate with one complete");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W2 text-only EOF semantic net created a slot");
    engine.release(id);
  }

  // E. Neutral prompt under allow_text_only=true: the model's own marker stays
  // authoritative (the semantic layer is a gate, not a router override).
  {
    Harness h("w2neutralmodelauthority");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 2);
    req.request.inputs["narrative"]["allow_text_only"] = Value(true);
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 neutral request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("A quiet harbor at dawn. [[image: harbor at dawn]]",
                        false));
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
        "W2 neutral prompt dropped the model's image directive");
    auto image = h.next_submit(h.image_recv);
    check(image.has_value() && image->request_id == id + ":slot:0",
          "W2 neutral model directive child id is wrong");
    if (image) {
      StagePayload payload = StagePayload::from_value(image->data);
      check(payload.request.inputs.find("prompt")->as_str() == "harbor at dawn",
            "W2 neutral path must keep the model directive prompt");
    }
    h.complete(vlm->request_id, "vlm", true,
               text_result("A quiet harbor at dawn."));
    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "W2NEUTRAL"));
    check(engine.wait(id, 5.0), "W2 neutral request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "W2 neutral terminal must carry the one model-directed image leg");
    engine.release(id);
  }

  // F. NS-01 mixed opening with only the model's video directive in stream.
  // W6: no raw Chinese semantic image preempts the director (Bug 1A). The
  // model's English video directive is slot-0; at EOF the mixed-complement
  // policy recovers the missing image as slot-1 using the director's clean
  // English sibling subject, so the mixed request ends with image plus video.
  {
    Harness h("w6ns01mixedcomplement");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(make_autonomous_request(kNs01Opening, 2));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W2 NS-01 mixed request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("黑洞是时空曲率极大的天体，连光也无法逃逸。", false));
    wait_delta_text(log, "黑洞是时空");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6 NS-01 mixed opening must not early-admit a raw Chinese image");
    check(h.no_submit(h.image_recv),
          "W6 NS-01 must not submit the raw user text as an image mid-stream");

    const std::string kVideoDirective =
        "accretion disk rotating, camera slowly pulls back";
    h.stream(vlm->request_id, "vlm",
             text_chunk(std::string("\n[[video: ") + kVideoDirective + "]]",
                        false));
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
        "W6 NS-01 mixed route dropped the model video directive");
    auto video = h.next_submit(h.video_recv);
    check(video.has_value() && video->request_id == id + ":slot:0",
          "W6 NS-01 model video must become slot-0");
    if (video) {
      StagePayload payload = StagePayload::from_value(video->data);
      check(payload.request.inputs.find("prompt")->as_str() == kVideoDirective,
            "W6 NS-01 video slot must keep the VLM English directive prompt");
    }

    h.complete(vlm->request_id, "vlm", true,
               text_result("黑洞是时空曲率极大的天体，连光也无法逃逸。"));
    auto image = h.next_submit(h.image_recv);
    check(image.has_value() && image->request_id == id + ":slot:1",
          "W6 NS-01 EOF complement image must become slot-1");
    if (image) {
      StagePayload payload = StagePayload::from_value(image->data);
      const std::string prompt =
          payload.request.inputs.find("prompt")->as_str();
      check(prompt == kVideoDirective,
            "W6 NS-01 complement image must use the clean English director "
            "subject, not the raw Chinese user text");
    }

    h.complete(id + ":slot:0", "video", true,
               artifact_result("video", "video/mp4", "W2NS01VID"));
    h.complete(id + ":slot:1", "image", true,
               artifact_result("image", "image/png", "W2NS01IMG"));
    check(engine.wait(id, 5.0), "W2 NS-01 mixed request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 2,
          "W2 NS-01 mixed terminal must carry image plus video legs");
    engine.release(id);
  }
}


}  // namespace uctest
}  // namespace umminfer

using namespace umminfer::uctest;

int main() {
  // Hard stop for a wedged run. Measured wall time for the whole suite: 38 s
  // idle and 41 s under 13 CPU-bound processes; 300 s leaves 7x headroom for a
  // parallel `zig build test` run. Each individual wait is bounded by
  // kStateWait, so this only catches a run that stops making progress.
  alarm(300);
  RUN(test_streaming_asr_to_vlm());
  RUN(test_asr_partials_opt_in());
  RUN(test_asr_partials_default_off());
  RUN(test_asr_partials_cancel());
  RUN(test_asr_partials_error());
  RUN(test_nonstream_asr_synthesizes_final());
  RUN(test_asr_plain_string_result());
  RUN(test_asr_malformed_result_fails());
  RUN(test_streaming_asr_malformed_final_fails());
  RUN(test_unknown_id_wait_fails());
  RUN(test_cancel_propagates_to_both_stages());
  RUN(test_asr_failure());
  RUN(test_vlm_failure());
  RUN(test_vlm_result_text_contract());
  RUN(test_queue_cap_backpressure());
  RUN(test_queue_cap_concurrent_submit());
  RUN(test_duplicate_final_and_out_of_order());
  RUN(test_joint_image_audio());
  RUN(test_joint_image_remote_url());
  RUN(test_media_contract_errors());
  RUN(test_vlm_only_string_content());
  RUN(test_vlm_only_image_text());
  RUN(test_vlm_only_session_history());
  RUN(test_session_reuse());
  RUN(test_session_reuse_concurrent());
  RUN(test_session_history_order());
  RUN(test_session_history_default_off());
  RUN(test_session_history_isolation());
  RUN(test_session_history_cancel_error_excluded());
  RUN(test_session_history_turn_eviction());
  RUN(test_session_history_char_eviction());
  RUN(test_session_history_session_eviction());
  RUN(test_session_history_concurrent());
  RUN(test_session_history_restart_drops());
  RUN(test_cancel_before_pumped_completion());
  RUN(test_cancel_after_asr_completed_swallows_vlm());
  RUN(test_cancel_handoff_race_stress());
  RUN(test_previous_sink_reentry_does_not_deadlock());
  RUN(test_cancel_cannot_overtake_partial_dispatch());
  RUN(test_forwarded_sink_cancel_order(false));
  RUN(test_forwarded_sink_cancel_order(true));
  RUN(test_construction_after_pump_start_rejected());
  RUN(test_destructor_synchronizes_inflight_callback());
  RUN(test_retire_wait_fallback_order());
  RUN(test_retired_cross_thread_order());
  RUN(test_retired_same_thread_reentry());
  RUN(test_active_reentry_exception_drains());
  RUN(test_retired_reentry_exception_drains());
  RUN(test_destructor_suppresses_previous_sink_exception());
  RUN(test_public_http_unified_sse());
  RUN(test_public_http_overload_503());
  RUN(test_loopback_default_host_allowlist());
  RUN(test_w3_cross_layer_unified_wire_surface());
  RUN(test_w3_artifact_slice_strips_internal_keys());
  RUN(test_w3_primary_failure_terminal_legs_are_terminal());
  RUN(test_public_http_cancel_during_vlm());
  RUN(test_public_http_asr_model_failure());
  RUN(test_public_http_joint_input());
  RUN(test_public_http_vlm_only());
  RUN(test_public_http_vlm_only_stream());
  RUN(test_public_http_top_p_seed_passthrough());
  RUN(test_public_http_nonunified_top_p_seed_passthrough());
  RUN(test_public_http_unified_errors());
  RUN(test_public_http_session_history());
  RUN(test_public_http_session_id_requires_unified());
  RUN(test_mixed_fanout_join_and_prompt_rules());
  RUN(test_mixed_image_prompt_falls_back_to_answer());
  RUN(test_mixed_partial_leg_failure_keeps_artifacts());
  RUN(test_mixed_cancel_aborts_every_submitted_leg());
  RUN(test_streamed_tts_submit_failure_becomes_leg_error());
  RUN(test_mixed_cancel_before_fanout_blocks_legs());
  RUN(test_mixed_join_release_then_late_complete());
  RUN(test_mixed_artifact_limits_become_leg_errors());
  RUN(test_mixed_chunk_seq_reservation());
  RUN(test_mixed_previous_stream_tolerates_bin_chunk());
  RUN(test_public_http_mixed_artifact_stream());
  RUN(test_public_http_mixed_partial_failure());
  RUN(test_public_http_nonstream_mixed_all_modalities());
  RUN(test_public_http_nonstream_mixed_partial_failure());
  RUN(test_public_http_nonstream_mixed_rejections());
  RUN(test_public_http_nonstream_text_only_compatible());
  RUN(test_openai_client_nonstream_mixed_roundtrip());
  ControlPlaneContext::close();
  RUN(test_realtime_spoken_audio_format_and_leg_error());
  ControlPlaneContext::close();
  RUN(run_w155_tri_lane_reflex_subtest());
  RUN(test_realtime_barge_in_history_before_and_after_vlm());
  RUN(test_realtime_playback_completion_and_default_exclusion());
  RUN(test_realtime_deterministic_coordinator_history_stress());
  RUN(test_public_http_finish_reason_length_and_router_reset());
  RUN(test_public_http_audio_speech());
  RUN(test_public_http_audio_speech_without_tts());
  RUN(test_cancel_for_session_rejects_foreign_session());
  RUN(test_streamed_tts_long_stream_drains_past_aggregate_cap());
  RUN(test_streamed_tts_active_bound_drains_all_sentences());
  RUN(test_streamed_tts_sentence_fanout());
  RUN(test_streamed_tts_markdown_spans_and_cursors());
  RUN(test_streamed_tts_chunk_limit_aborts());
  RUN(test_simple_scheduler_batch_and_abort_tombstone());
  RUN(test_mixed_video_lifecycle_and_prompt_rules());
  RUN(test_mixed_video_failure_and_artifact_limit());
  RUN(test_mixed_video_cancel_and_session_ownership());
  RUN(test_public_http_mixed_video_stream_and_abort());
  RUN(test_openai_client_video_and_wire_limit_boundary());
  RUN(test_non_unified_null_video_field_compatible());
  RUN(test_direct_engine_video_input_modality_rejected_even_with_video_stage());
  RUN(test_mixed_artifact_aggregate_60mib_boundary());
  RUN(test_narrative_parser_unit());
  RUN(test_narrative_streaming_opening_director_prompt());
  RUN(test_narrative_streaming_opening_slots_and_tts());
  RUN(test_narrative_interleaved_slots_and_streaming_tts());
  RUN(test_narrative_max_slots_and_zero_marker_fallback());
  RUN(test_narrative_semantic_route_corpus());
  RUN(test_narrative_semantic_alignment_w2());
  RUN(test_w6_oneshot_semantics());
  RUN(test_narrative_cancel_aborts_slots_and_tts());
  RUN(test_narrative_unterminated_directive_never_reaches_tts());
  RUN(test_narrative_eof_and_terminal_result());
  RUN(test_narrative_vlm_failure_aborts_slots());
  RUN(test_public_http_narrative_validation());
  RUN(test_public_http_visual_render());
  RUN(test_public_http_narrative_sse());
  RUN(test_public_http_video_url_input());
  RUN(test_unified_multiturn_engine_and_schema());
  RUN(test_public_http_multiturn_multimodal());
  RUN(test_control_message_parse_contract());
  RUN(test_early_warmup_gate_policy());
  RUN(test_energy_vad_speech_transitions());
  RUN(test_echo_robust_vad_echo_and_double_talk());
  RUN(test_echo_robust_vad_delay_bounds_and_session_isolation());
  RUN(test_stage_submit_fallback_and_failure_completion());
  RUN(test_stage_dual_channel_abort_emits_one_terminal());
  RUN(test_stage_heartbeat_reregisters_after_coordinator_restart());
  RUN(test_upstream_media_proxy_routes());
  RUN(test_unified_metrics_cancel_race_and_release_gauge());
  RUN(test_public_http_wave7_media_passthrough_and_tts_chunk_meta());
  RUN(test_public_http_video_teacache_thresh());
  RUN(test_narrative_continuity_http_and_engine());
  RUN(test_explicit_anchor_completion());
  RUN(test_explicit_image_reference_chain());
  RUN(test_explicit_anchor_failure_cancel_and_validation());
  RUN(test_explicit_anchor_http_wire());
  RUN(test_public_http_request_native_allocator_telemetry());
  RUN(test_public_http_asr_request_native_allocator_telemetry());
  RUN(test_openai_client_teacache_and_narrative());
  RUN(test_public_http_behavior_logprobs());
  RUN(test_openai_client_behavior_logprobs());
  RUN(test_online_attestation_python_canonical_fixtures());
  RUN(test_public_http_online_attestation_retry_cancel());
  RUN(test_public_http_process_bound_stage_identity());
  RUN(test_public_http_admin_drain_gate());
  RUN(test_public_http_admin_undrain_restores_admissions());
  RUN(test_public_http_admin_drain_counts_media_inflight());
  RUN(test_gdr_rdma_config_stripes_and_wire_schema());
  return g_failures == 0 ? 0 : 1;
}
