// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

void test_unified_multiturn_engine_and_schema() {
  Harness h("mtengine");
  UnifiedEngine engine(h.coordinator, history_config(8, 16384));
  h.start_pump();

  const std::string img_url = "data:image/png;base64,AA";
  const std::string vid_url = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";
  auto make_text_part = [](const std::string& text) {
    Value::Map p;
    p["type"] = Value("text");
    p["text"] = Value(text);
    return Value(std::move(p));
  };
  auto make_video_part = [](const std::string& url) {
    Value::Map vu;
    vu["url"] = Value(url);
    Value::Map p;
    p["type"] = Value("video_url");
    p["video_url"] = Value(std::move(vu));
    return Value(std::move(p));
  };
  auto make_msg = [](const std::string& role, Value content) {
    Value::Map m;
    m["role"] = Value(role);
    m["content"] = std::move(content);
    return Value(std::move(m));
  };

  // 1. Multi-turn video conversation: [user(video+text), assistant, user].
  {
    StagePayload req;
    Value::Array msgs;
    msgs.push_back(make_msg(
        "user", Value::Array{make_video_part(vid_url),
                             make_text_part("Describe this video.")}));
    msgs.push_back(make_msg("assistant", Value("A red lantern sways at night.")));
    msgs.push_back(make_msg("user", Value("What color is the lantern?")));
    Value::Map inputs;
    inputs["messages"] = Value(std::move(msgs));
    inputs["session_id"] = Value("mt-engine-sess");
    inputs["session_history"] = Value(true);
    req.request.inputs = Value(std::move(inputs));

    const std::string id = engine.submit(std::move(req));
    check(h.no_submit(h.asr_recv), "multi-turn video turn reached ASR");
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "multi-turn video turn missed VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 3 &&
                roles[0].first == "user" &&
                roles[0].second == "Describe this video." &&
                roles[1].first == "assistant" &&
                roles[1].second == "A red lantern sways at night." &&
                roles[2].first == "user" &&
                roles[2].second == "What color is the lantern?",
            "multi-turn video did not forward all 3 turns intact");
      const Value& turn0_content =
          *payload.request.inputs.find("messages")->as_array()[0].find("content");
      check(turn0_content.is_array() && turn0_content.as_array().size() == 2 &&
                turn0_content.as_array()[0].find("type")->as_str() == "video_url" &&
                turn0_content.as_array()[0].find("video_url")->find("url")->as_str() ==
                    vid_url,
            "multi-turn video lost video_url on turn 0");
      const Value& modalities = *payload.request.inputs.find("modalities");
      check(modalities.as_array().size() == 1 &&
                modalities.as_array()[0].as_str() == "text",
            "multi-turn video declared unexpected VLM modalities");
    }
    h.complete(id, "vlm", true, text_result("Red."));
    check(engine.wait(id, 5.0), "multi-turn video request did not complete");
    engine.release(id);
  }

  // Verify session_store_ recorded ONLY the latest user turn text ("What color
  // is the lantern?"), not concatenated prior turns.
  {
    StagePayload probe;
    Value::Array msgs;
    msgs.push_back(make_msg("system", Value("Be concise.")));
    msgs.push_back(make_msg("user", Value("Next question")));
    Value::Map inputs;
    inputs["messages"] = Value(std::move(msgs));
    inputs["session_id"] = Value("mt-engine-sess");
    inputs["session_history"] = Value(true);
    probe.request.inputs = Value(std::move(inputs));

    const std::string id = engine.submit(std::move(probe));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "session-history follow-up missed VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 4 &&
                roles[0].first == "system" && roles[0].second == "Be concise." &&
                roles[1].first == "user" &&
                roles[1].second == "What color is the lantern?" &&
                roles[2].first == "assistant" && roles[2].second == "Red." &&
                roles[3].first == "user" && roles[3].second == "Next question",
            "session_history failed to keep leading system or recorded wrong user text");
    }
    h.complete(id, "vlm", true, text_result("Done."));
    check(engine.wait(id, 5.0), "session-history follow-up did not complete");
    engine.release(id);
  }

  // 2. Direct schema rejections: invalid multi-turn / media combinations.
  auto rejects = [&](Value::Array msgs, const char* what) {
    StagePayload req;
    req.request.inputs = Value::Map{{"messages", Value(std::move(msgs))}};
    bool threw = false;
    try {
      (void)engine.submit(std::move(req));
    } catch (const ProtocolError&) {
      threw = true;
    }
    check(threw, what);
  };

  rejects(Value::Array{}, "empty messages array was accepted");
  rejects(Value::Array{make_msg("user", Value("hi")),
                       make_msg("assistant", Value("hello"))},
          "non-user final turn was accepted");
  rejects(Value::Array{make_msg("user", Value("hi")),
                       make_msg("system", Value("late")),
                       make_msg("user", Value("next"))},
          "late system message was accepted");
  rejects(Value::Array{make_msg("tool", Value("out")),
                       make_msg("user", Value("hi"))},
          "unsupported role was accepted");
  rejects(Value::Array{make_msg("user", Value::Array{make_text_part("a"),
                                                     make_text_part("b")})},
          "two text parts in the same message were accepted");
  rejects(Value::Array{make_msg("user", Value::Array{image_part(img_url),
                                                     make_text_part("a")}),
                       make_msg("assistant", Value("b")),
                       make_msg("user", Value::Array{make_video_part(vid_url),
                                                     make_text_part("c")})},
          "image_url + video_url across turns was accepted");
  rejects(Value::Array{make_msg("user", Value::Array{image_part(img_url),
                                                     make_text_part("a")}),
                       make_msg("assistant", Value("b")),
                       make_msg("user", Value::Array{image_part(img_url),
                                                     make_text_part("c")})},
          "two image_urls across turns were accepted");
  rejects(Value::Array{make_msg("user", Value::Array{Value(part("input_audio"))}),
                       make_msg("assistant", Value("ok")),
                       make_msg("user", Value("next"))},
          "input_audio on non-final turn was accepted");
  check(h.no_submit(h.asr_recv) && h.no_submit(h.vlm_recv),
        "a rejected multi-turn engine request reached a stage");
}


void test_public_http_multiturn_multimodal() {
  Harness h("httpmultiturn");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, history_config(8, 16384));
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "multi-turn HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  const std::string url =
      "http://127.0.0.1:" + std::to_string(api.bound_port()) +
      "/v1/chat/completions";
  const std::string data_img = "data:image/png;base64,AAAA";
  const std::string data_vid = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";
  const std::string wav = audio::wav_from_pcm16(std::string(800, '\0'));
  const nlohmann::json img_part = {{"type", "image_url"},
                                   {"image_url", {{"url", data_img}}}};
  const nlohmann::json vid_part = {{"type", "video_url"},
                                   {"video_url", {{"url", data_vid}}}};
  const nlohmann::json audio_part = {
      {"type", "input_audio"},
      {"input_audio", {{"data", util::base64_encode(wav)}, {"format", "wav"}}}};

  auto post = [&](nlohmann::json body) {
    body["model"] = "qwen3-unified";
    body["stream"] = false;
    test_http::HttpRequest req;
    req.url = url;
    req.body = body.dump();
    req.headers.emplace("Content-Type", "application/json");
    req.timeout = client::Milliseconds{10000};
    return test_http::perform(req);
  };
  auto expect_400 = [&](nlohmann::json body, const char* what) {
    bool rejected = false;
    try {
      (void)post(std::move(body));
    } catch (const client::Error& err) {
      rejected = (err.status() == 400);
    }
    check(rejected, what);
  };

  // 1. Multi-turn text: [system, user, assistant, user].
  {
    nlohmann::json body = {
        {"messages",
         nlohmann::json::array({
             nlohmann::json{{"role", "system"}, {"content", "Be concise."}},
             nlohmann::json{{"role", "user"}, {"content", "Hello"}},
             nlohmann::json{{"role", "assistant"}, {"content", "Hi there!"}},
             nlohmann::json{{"role", "user"}, {"content", "What is 2+2?"}},
         })}};
    auto fut = std::async(std::launch::async, [&] { return post(body); });
    check(h.no_submit(h.asr_recv), "multi-turn text reached ASR");
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "multi-turn text did not reach VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 4 &&
                roles[0] == std::pair<std::string, std::string>("system", "Be concise.") &&
                roles[1] == std::pair<std::string, std::string>("user", "Hello") &&
                roles[2] == std::pair<std::string, std::string>("assistant", "Hi there!") &&
                roles[3] == std::pair<std::string, std::string>("user", "What is 2+2?"),
            "multi-turn text did not forward full 4-turn history to VLM");
      h.complete(vlm->request_id, "vlm", true, text_result("4"));
    }
    const auto res = fut.get();
    check(res.status == 200 &&
              res.body.find("\"content\":\"4\"") != std::string::npos,
          "multi-turn text HTTP response failed");
  }

  // 2. Multi-turn image: [user(image_url + text), assistant, user(followup)].
  {
    nlohmann::json body = {
        {"messages",
         nlohmann::json::array({
             nlohmann::json{
                 {"role", "user"},
                 {"content",
                  nlohmann::json::array({
                      img_part,
                      nlohmann::json{{"type", "text"},
                                     {"text", "What is in this photo?"}},
                  })}},
             nlohmann::json{{"role", "assistant"},
                            {"content", "A red lantern hangs outside."}},
             nlohmann::json{{"role", "user"},
                            {"content", "What color is the lantern?"}},
         })}};
    auto fut = std::async(std::launch::async, [&] { return post(body); });
    check(h.no_submit(h.asr_recv), "multi-turn image reached ASR");
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "multi-turn image did not reach VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 3 &&
                roles[0] == std::pair<std::string, std::string>(
                                "user", "What is in this photo?") &&
                roles[1] == std::pair<std::string, std::string>(
                                "assistant", "A red lantern hangs outside.") &&
                roles[2] == std::pair<std::string, std::string>(
                                "user", "What color is the lantern?"),
            "multi-turn image did not forward all 3 turns");
      const Value& msgs = *payload.request.inputs.find("messages");
      const Value& turn0_content = *msgs.as_array()[0].find("content");
      check(turn0_content.is_array() && turn0_content.as_array().size() == 2 &&
                turn0_content.as_array()[0].find("type")->as_str() == "image_url" &&
                turn0_content.as_array()[0].find("image_url")->find("url")->as_str() ==
                    data_img,
            "multi-turn image did not keep image_url on turn 0");
      const Value& modalities = *payload.request.inputs.find("modalities");
      check(modalities.as_array().size() == 2 &&
                modalities.as_array()[0].as_str() == "text" &&
                modalities.as_array()[1].as_str() == "image",
            "multi-turn image did not declare text+image modalities");
      h.complete(vlm->request_id, "vlm", true, text_result("Red."));
    }
    const auto res = fut.get();
    check(res.status == 200 &&
              res.body.find("\"content\":\"Red.\"") != std::string::npos,
          "multi-turn image HTTP response failed");
  }

  // 3. Multi-turn video: [user(video_url + text), assistant, user(followup)].
  {
    nlohmann::json body = {
        {"messages",
         nlohmann::json::array({
             nlohmann::json{
                 {"role", "user"},
                 {"content",
                  nlohmann::json::array({
                      vid_part,
                      nlohmann::json{{"type", "text"},
                                     {"text", "Describe this video."}},
                  })}},
             nlohmann::json{{"role", "assistant"},
                            {"content", "A red lantern sways at night."}},
             nlohmann::json{{"role", "user"},
                            {"content", "What color is the lantern?"}},
         })}};
    auto fut = std::async(std::launch::async, [&] { return post(body); });
    check(h.no_submit(h.asr_recv), "multi-turn video reached ASR");
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "multi-turn video did not reach VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 3 &&
                roles[0] == std::pair<std::string, std::string>(
                                "user", "Describe this video.") &&
                roles[1] == std::pair<std::string, std::string>(
                                "assistant", "A red lantern sways at night.") &&
                roles[2] == std::pair<std::string, std::string>(
                                "user", "What color is the lantern?"),
            "multi-turn video did not forward all 3 turns");
      const Value& msgs = *payload.request.inputs.find("messages");
      const Value& turn0_content = *msgs.as_array()[0].find("content");
      check(turn0_content.is_array() && turn0_content.as_array().size() == 2 &&
                turn0_content.as_array()[0].find("type")->as_str() == "video_url" &&
                turn0_content.as_array()[0].find("video_url")->find("url")->as_str() ==
                    data_vid,
            "multi-turn video did not keep video_url on turn 0");
      h.complete(vlm->request_id, "vlm", true, text_result("Red."));
    }
    const auto res = fut.get();
    check(res.status == 200 &&
              res.body.find("\"content\":\"Red.\"") != std::string::npos,
          "multi-turn video HTTP response failed");
  }

  // 4. Multi-turn with input_audio on the final user turn.
  {
    nlohmann::json body = {
        {"messages",
         nlohmann::json::array({
             nlohmann::json{
                 {"role", "user"},
                 {"content",
                  nlohmann::json::array({
                      img_part,
                      nlohmann::json{{"type", "text"},
                                     {"text", "Look at this cat."}},
                  })}},
             nlohmann::json{{"role", "assistant"},
                            {"content", "I see an orange tabby."}},
             nlohmann::json{{"role", "user"},
                            {"content", nlohmann::json::array({audio_part})}},
         })}};
    auto fut = std::async(std::launch::async, [&] { return post(body); });
    auto asr = h.next_submit(h.asr_recv);
    check(asr.has_value(), "multi-turn audio follow-up did not reach ASR");
    if (asr) {
      h.complete(asr->request_id, "asr", true, text_result("Is it sleeping?"));
    }
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "multi-turn audio follow-up did not reach VLM");
    if (vlm) {
      const StagePayload payload = StagePayload::from_value(vlm->data);
      const auto roles = prompt_roles(payload);
      check(roles.size() == 3 &&
                roles[0].second == "Look at this cat." &&
                roles[1].second == "I see an orange tabby." &&
                roles[2].second == "Is it sleeping?",
            "multi-turn audio follow-up did not preserve history + transcript");
      h.complete(vlm->request_id, "vlm", true, text_result("Yes."));
    }
    const auto res = fut.get();
    check(res.status == 200 &&
              res.body.find("\"content\":\"Yes.\"") != std::string::npos,
          "multi-turn audio follow-up HTTP response failed");
  }

  // 5. session_history: true does not duplicate client-supplied multi-turn
  // messages and preserves leading system messages on single-turn requests.
  {
    auto run_hist = [&](nlohmann::json messages, const std::string& answer) {
      nlohmann::json body = {{"session_id", "http-mt-sess"},
                             {"session_history", true},
                             {"messages", std::move(messages)}};
      auto fut = std::async(std::launch::async, [&] { return post(body); });
      auto vlm = h.next_submit(h.vlm_recv);
      check(vlm.has_value(), "HTTP multi-turn history request missed VLM");
      StagePayload payload;
      if (vlm) {
        payload = StagePayload::from_value(vlm->data);
        h.complete(vlm->request_id, "vlm", true, text_result(answer));
      }
      const auto res = fut.get();
      check(res.status == 200, "HTTP multi-turn history turn failed");
      wait_until([&] { return engine.in_flight() == 0; },
                 "HTTP multi-turn history turn stayed in flight");
      return payload;
    };
    (void)run_hist(nlohmann::json::array({nlohmann::json{
                       {"role", "user"}, {"content", "turn one"}}}),
                   "answer one");
    const StagePayload client_mt = run_hist(
        nlohmann::json::array({
            nlohmann::json{{"role", "user"}, {"content", "turn one"}},
            nlohmann::json{{"role", "assistant"}, {"content", "answer one"}},
            nlohmann::json{{"role", "user"}, {"content", "turn two"}},
        }),
        "answer two");
    const auto roles = prompt_roles(client_mt);
    check(roles.size() == 3 &&
              roles[0].second == "turn one" &&
              roles[1].second == "answer one" &&
              roles[2].second == "turn two",
          "session_history duplicated client-supplied multi-turn messages");
  }

  // 6. Invalid cases must still be rejected with HTTP 400 before any stage.
  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({nlohmann::json{
               {"role", "user"},
               {"content",
                nlohmann::json::array({
                    nlohmann::json{{"type", "text"}, {"text", "first"}},
                    nlohmann::json{{"type", "text"}, {"text", "second"}},
                })}}})}},
      "two text parts in the same user message were not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        img_part,
                        nlohmann::json{{"type", "text"}, {"text", "img turn"}},
                    })}},
               nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        vid_part,
                        nlohmann::json{{"type", "text"}, {"text", "vid turn"}},
                    })}},
           })}},
      "image_url + video_url across turns was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        img_part,
                        nlohmann::json{{"type", "text"}, {"text", "img 1"}},
                    })}},
               nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        img_part,
                        nlohmann::json{{"type", "text"}, {"text", "img 2"}},
                    })}},
           })}},
      "two image_urls across turns were not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        vid_part,
                        nlohmann::json{{"type", "text"}, {"text", "vid 1"}},
                    })}},
               nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        vid_part,
                        nlohmann::json{{"type", "text"}, {"text", "vid 2"}},
                    })}},
           })}},
      "two video_urls across turns were not rejected");

  expect_400(nlohmann::json{{"messages", nlohmann::json::array()}},
             "empty messages array was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "user"}, {"content", "hi"}},
               nlohmann::json{{"role", "assistant"}, {"content", "hello"}},
           })}},
      "non-user final turn (assistant) was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "system"}, {"content", "only system"}},
           })}},
      "non-user final turn (system) was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "user"}, {"content", "hi"}},
               nlohmann::json{{"role", "system"}, {"content", "late system"}},
               nlohmann::json{{"role", "user"}, {"content", "next"}},
           })}},
      "non-leading system message was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "tool"}, {"content", "result"}},
               nlohmann::json{{"role", "user"}, {"content", "next"}},
           })}},
      "unsupported role was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "user"},
                              {"content", nlohmann::json::array({audio_part})}},
               nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
               nlohmann::json{{"role", "user"}, {"content", "followup"}},
           })}},
      "input_audio on non-final turn was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{{"role", "user"}, {"content", "hi"}},
               nlohmann::json{{"role", "assistant"},
                              {"content", nlohmann::json::array({img_part})}},
               nlohmann::json{{"role", "user"}, {"content", "next"}},
           })}},
      "image_url on assistant message was not rejected");

  expect_400(
      nlohmann::json{
          {"messages",
           nlohmann::json::array({
               nlohmann::json{
                   {"role", "user"},
                   {"content",
                    nlohmann::json::array({
                        nlohmann::json{
                            {"type", "video_url"},
                            {"video_url", {{"url", "data:image/png;base64,AAAA"}}}},
                        nlohmann::json{{"type", "text"}, {"text", "bad mime"}},
                    })}},
               nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
               nlohmann::json{{"role", "user"}, {"content", "followup"}},
           })}},
      "invalid video_url MIME in multi-turn was not rejected");

  // Oversized video_url (> 32 MiB decoded payload).
  {
    const std::string oversized_b64(((32u << 20) / 3u + 4u) * 4u, 'A');
    expect_400(
        nlohmann::json{
            {"messages",
             nlohmann::json::array({
                 nlohmann::json{
                     {"role", "user"},
                     {"content",
                      nlohmann::json::array({
                          nlohmann::json{
                              {"type", "video_url"},
                              {"video_url",
                               {{"url", "data:video/mp4;base64," + oversized_b64}}}},
                          nlohmann::json{{"type", "text"}, {"text", "too big"}},
                      })}},
                 nlohmann::json{{"role", "assistant"}, {"content", "ok"}},
                 nlohmann::json{{"role", "user"}, {"content", "followup"}},
             })}},
        "oversized video_url (> 32 MiB) in multi-turn was not rejected");
  }

  check(h.no_submit(h.asr_recv) && h.no_submit(h.vlm_recv),
        "a rejected multi-turn HTTP request reached a stage");

  api.stop();
  server_thread.join();
  wait_until([&] { return engine.in_flight() == 0; },
             "multi-turn HTTP requests stayed in flight");
}


void test_narrative_continuity_http_and_engine() {
  // Helper to verify valid UTF-8 (no truncated multi-byte sequences).
  auto is_valid_utf8 = [](const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[i]);
      size_t len = 0;
      if (c < 0x80) {
        len = 1;
      } else if ((c & 0xE0) == 0xC0) {
        len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        len = 4;
      } else {
        return false;
      }
      if (i + len > s.size()) return false;
      for (size_t j = 1; j < len; ++j) {
        if ((static_cast<unsigned char>(s[i + j]) & 0xC0) != 0x80) return false;
      }
      i += len;
    }
    return true;
  };

  // 1. Direct UnifiedEngine: "off" leaves slot prompts untouched and omits
  //    continuity metadata.
  {
    Harness h("contoff");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 3);
    // Explicit "off" with style_anchor must still disable continuity.
    req.request.inputs["narrative"]["continuity_mode"] = Value("off");
    req.request.inputs["narrative"]["style_anchor"] = Value("watercolor ink");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "continuity=off did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("One. [[image: red fox]] Two. [[video: fox leaps]]",
                          false));
      auto s0 = h.next_submit(h.image_recv);
      auto s1 = h.next_submit(h.video_recv);
      check(s0.has_value() && s1.has_value(),
            "continuity=off did not submit both slots immediately");
      if (s0) {
        StagePayload p = StagePayload::from_value(s0->data);
        check(p.request.inputs.find("prompt")->as_str() == "red fox",
              "continuity=off altered slot 0 prompt");
        h.complete(s0->request_id, "image", true,
                   artifact_result("image", "image/png", "PNG0"));
      }
      if (s1) {
        StagePayload p = StagePayload::from_value(s1->data);
        check(p.request.inputs.find("prompt")->as_str() == "fox leaps",
              "continuity=off altered slot 1 prompt");
        check(p.request.inputs.find("image") == nullptr,
              "continuity=off must not attach I2V image");
        h.complete(s1->request_id, "video", true,
                   artifact_result("video", "video/mp4", "MP41"));
      }
      h.complete(vlm->request_id, "vlm", true, text_result("One. Two."));
    }
    check(engine.wait(id, 5.0), "continuity=off request did not complete");
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) {
        check(e.continuity_mode.empty() && e.anchor_slot_index == -1,
              "continuity=off must leave event continuity fields empty/-1");
      }
    }
    engine.release(id);
  }

  // 2. Direct UnifiedEngine: "prompt_anchor" injects style_anchor + UTF-8-safe
  //    truncated Chinese Slot 0 anchor prompt into Slot 1.
  {
    Harness h("contprompt");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    // 50 Chinese characters = 150 UTF-8 bytes (> 140 bytes); 46 chars = 138 bytes.
    std::string long_zh;
    const std::string zh_char = "\xE7\x81\xAF";  // "灯" (3 UTF-8 bytes)
    for (int i = 0; i < 50; ++i) long_zh += zh_char;
    std::string expected_zh_trunc;
    for (int i = 0; i < 46; ++i) expected_zh_trunc += zh_char;

    StagePayload req = narrative_request(true, true, false, "auto", 3);
    // Omitted continuity_mode + non-empty style_anchor defaults to prompt_anchor.
    req.request.inputs["narrative"]["style_anchor"] =
        Value("  warm Ghibli gouache  ");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "prompt_anchor did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("Scene 1. [[image: " + long_zh +
                              "]] Scene 2. [[video: lantern rises]]",
                          false));
      auto s0 = h.next_submit(h.image_recv);
      auto s1 = h.next_submit(h.video_recv);
      check(s0.has_value() && s1.has_value(),
            "prompt_anchor did not dispatch both slots");
      if (s0) {
        StagePayload p = StagePayload::from_value(s0->data);
        const std::string got = p.request.inputs.find("prompt")->as_str();
        check(got == long_zh + " | Style continuity: warm Ghibli gouache",
              "prompt_anchor slot 0 prompt mismatch");
        h.complete(s0->request_id, "image", true,
                   artifact_result("image", "image/png", "P0"));
      }
      if (s1) {
        StagePayload p = StagePayload::from_value(s1->data);
        const std::string got = p.request.inputs.find("prompt")->as_str();
        const std::string expected =
            "lantern rises | Style continuity: warm Ghibli gouache"
            " | Maintain character and scene continuity with opening visual: " +
            expected_zh_trunc;
        check(is_valid_utf8(got),
              "prompt_anchor UTF-8 truncation split a multi-byte codepoint");
        check(got == expected,
              "prompt_anchor slot 1 prompt did not inject style + truncated Chinese anchor");
        check(p.request.inputs.find("image") == nullptr,
              "prompt_anchor must not attach I2V image");
        h.complete(s1->request_id, "video", true,
                   artifact_result("video", "video/mp4", "V1"));
      }
      h.complete(vlm->request_id, "vlm", true, text_result("Scene 1. Scene 2."));
    }
    check(engine.wait(id, 5.0), "prompt_anchor request did not complete");
    size_t slot_events = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) {
        ++slot_events;
        check(e.continuity_mode == "prompt_anchor" && e.anchor_slot_index == -1,
              "prompt_anchor visual_slot continuity metadata wrong");
      }
    }
    check(slot_events == 2, "prompt_anchor expected 2 visual_slot events");
    engine.release(id);
  }

  // 3. Direct UnifiedEngine: "i2v_chain" Case C (slow image Slot 0 + video Slot 1)
  //    and Case B (completed image Slot 0 + video Slot 2).
  {
    Harness h("conti2v");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 3);
    req.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
    req.request.inputs["narrative"]["style_anchor"] = Value("cinematic 35mm");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "i2v_chain did not reach VLM");
    const std::string fake_png = "\x89PNG\r\n\x1a\nSLOT0BYTES";
    const std::string expected_data_url =
        "data:image/png;base64," + util::base64_encode(fake_png);
    if (vlm) {
      // Emit image Slot 0 and video Slot 1 while Slot 0 is still running.
      h.stream(vlm->request_id, "vlm",
               text_chunk("Opening. [[image: silver fox on snowy bridge]] "
                          "Motion. [[video: fox trots across bridge]]",
                          false));
      wait_until(
          [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 2; },
          "i2v_chain did not emit both visual_slot events mid-stream");
      auto s0 = h.next_submit(h.image_recv);
      check(s0.has_value() && s0->request_id == id + ":slot:0",
            "i2v_chain image slot 0 did not submit");
      // Video Slot 1 MUST wait until image Slot 0 completes!
      check(h.no_submit(h.video_recv),
            "i2v_chain submitted video slot 1 before anchor image slot 0 finished");

      // Complete slow image Slot 0 -> video Slot 1 must now be released with
      // exact I2V init-image data URL!
      h.complete(id + ":slot:0", "image", true,
                 artifact_result("image", "image/png", fake_png));
      auto s1 = h.next_submit(h.video_recv);
      check(s1.has_value() && s1->request_id == id + ":slot:1",
            "i2v_chain did not release video slot 1 after image slot 0 completed");
      if (s1) {
        StagePayload p = StagePayload::from_value(s1->data);
        const Value* img = p.request.inputs.find("image");
        check(img != nullptr && img->is_str() &&
                  img->as_str() == expected_data_url,
              "i2v_chain video slot 1 did not receive exact Slot 0 PNG data URL");
        const std::string prompt = p.request.inputs.find("prompt")->as_str();
        check(prompt.find("Style continuity: cinematic 35mm") != std::string::npos &&
                  prompt.find("silver fox on snowy bridge") != std::string::npos,
              "i2v_chain video slot 1 missing continuity prompt");
        h.complete(s1->request_id, "video", true,
                   artifact_result("video", "video/mp4", "I2V1"));
      }

      // Now emit video Slot 2 while Slot 0 is ALREADY completed (Case B).
      h.stream(vlm->request_id, "vlm",
               text_chunk(" Finale. [[video: camera orbits the fox]]", false));
      auto s2 = h.next_submit(h.video_recv);
      check(s2.has_value() && s2->request_id == id + ":slot:2",
            "i2v_chain Case B video slot 2 did not submit immediately");
      if (s2) {
        StagePayload p = StagePayload::from_value(s2->data);
        const Value* img = p.request.inputs.find("image");
        check(img != nullptr && img->is_str() &&
                  img->as_str() == expected_data_url,
              "i2v_chain Case B video slot 2 missing Slot 0 PNG data URL");
        h.complete(s2->request_id, "video", true,
                   artifact_result("video", "video/mp4", "I2V2"));
      }
      h.complete(vlm->request_id, "vlm", true,
                 text_result("Opening. Motion. Finale."));
    }
    check(engine.wait(id, 5.0), "i2v_chain request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
          "i2v_chain did not end complete");
    int anchored_slots = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) {
        check(e.continuity_mode == "i2v_chain",
              "i2v_chain visual_slot missing continuity_mode");
        if (e.slot_index == 0) {
          check(e.anchor_slot_index == -1,
                "i2v_chain image slot 0 must have anchor_slot_index == -1");
        } else {
          check(e.anchor_slot_index == 0,
                "i2v_chain chained video slot must emit anchor_slot_index == 0");
          ++anchored_slots;
        }
      }
    }
    check(anchored_slots == 2, "i2v_chain expected 2 anchored video slots");
    check(engine.in_flight() == 0, "i2v_chain left request in flight");
    engine.release(id);
  }

  // 4. Direct UnifiedEngine: "i2v_chain" Case A (no earlier image slot) submits
  //    T2V immediately with anchor_slot_index == -1.
  {
    Harness h("conti2vnoimg");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 2);
    req.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "i2v_chain Case A did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("Start. [[video: waves breaking]]", false));
      auto s0 = h.next_submit(h.video_recv);
      check(s0.has_value() && s0->request_id == id + ":slot:0",
            "i2v_chain Case A video slot 0 did not submit immediately");
      if (s0) {
        StagePayload p = StagePayload::from_value(s0->data);
        check(p.request.inputs.find("image") == nullptr,
              "i2v_chain Case A video slot 0 must not have image input");
        h.complete(s0->request_id, "video", true,
                   artifact_result("video", "video/mp4", "T2V0"));
      }
      h.complete(vlm->request_id, "vlm", true, text_result("Start."));
    }
    check(engine.wait(id, 5.0), "i2v_chain Case A did not complete");
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) {
        check(e.continuity_mode == "i2v_chain" && e.anchor_slot_index == -1,
              "i2v_chain Case A visual_slot metadata wrong");
      }
    }
    engine.release(id);
  }

  // 5. Direct UnifiedEngine: "i2v_chain" when anchor image Slot 0 fails ->
  //    video Slot 1 gracefully falls back to T2V and finishes cleanly.
  {
    Harness h("conti2vfail");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 2);
    req.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "i2v_chain anchor-fail did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("A. [[image: misty valley]] B. [[video: mist drifts]]",
                          false));
      auto s0 = h.next_submit(h.image_recv);
      check(s0.has_value(), "i2v_chain anchor-fail image slot 0 did not submit");
      check(h.no_submit(h.video_recv),
            "i2v_chain anchor-fail submitted video slot 1 before slot 0 failed");
      h.complete(vlm->request_id, "vlm", true, text_result("A. B."));
      // Fail image Slot 0 -> video Slot 1 must fall back to T2V!
      h.complete(id + ":slot:0", "image", false, Value(),
                 std::string("image OOM"));
      auto s1 = h.next_submit(h.video_recv);
      check(s1.has_value() && s1->request_id == id + ":slot:1",
            "i2v_chain did not fall back to T2V when image slot 0 failed");
      if (s1) {
        StagePayload p = StagePayload::from_value(s1->data);
        check(p.request.inputs.find("image") == nullptr,
              "i2v_chain fallback T2V must not carry image key");
        h.complete(s1->request_id, "video", true,
                   artifact_result("video", "video/mp4", "FALLBACKMP4"));
      }
    }
    check(engine.wait(id, 5.0), "i2v_chain anchor-fail request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
          "i2v_chain anchor-fail request must still complete");
    check(engine.in_flight() == 0,
          "i2v_chain anchor-fail left request in flight");
    engine.release(id);
  }

  // 6. Direct UnifiedEngine: "i2v_chain" cancelled while video Slot 1 waits on
  //    image Slot 0 (after VLM finishes): zero zombie submit, clean terminal,
  //    in_flight == 0.
  {
    Harness h("conti2vcancel");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    StagePayload req = narrative_request(true, true, false, "auto", 2);
    req.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "i2v_chain cancel did not reach VLM");
    if (vlm) {
      h.stream(vlm->request_id, "vlm",
               text_chunk("A. [[image: lantern]] B. [[video: lantern glows]]",
                          false));
      wait_until(
          [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 2; },
          "i2v_chain cancel did not emit both slots");
      auto s0 = h.next_submit(h.image_recv);
      check(s0.has_value(), "i2v_chain cancel image slot 0 did not submit");
      h.complete(vlm->request_id, "vlm", true, text_result("A. B."));
      // Wait briefly for VLM completion to transition request into Phase::kOutputs.
      wait_until(
          [&] {
            for (const LegSnapshot& leg : engine.legs_snapshot(id)) {
              if (leg.stage_id == kVlmStageId &&
                  leg.state == LegState::kCompleted) {
                return true;
              }
            }
            return false;
          },
          "i2v_chain cancel VLM leg did not reach kCompleted");
      check(engine.cancel(id), "i2v_chain cancel rejected active request");
      check(h.wait_abort_on(h.image_recv, id + ":slot:0"),
            "i2v_chain cancel did not abort anchor image slot 0");
      h.complete(id + ":slot:0", "image", false, Value(),
                 std::string("request aborted"));
    }
    check(engine.wait(id, 5.0), "i2v_chain cancelled request did not settle");
    check(h.no_submit(h.video_recv),
          "i2v_chain cancel leaked a zombie video submit");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled &&
              log.terminal_count(id) == 1,
          "i2v_chain cancelled request did not end with one kCancelled terminal");
    check(engine.in_flight() == 0,
          "i2v_chain cancelled request left in_flight nonzero");
    engine.release(id);
  }

  // 7. HTTP validation + SSE metadata check for narrative continuity fields.
  {
    Harness h("conthttp");
    ApiConfig config;
    config.host = "127.0.0.1";
    config.port = 0;
    config.model = "qwen3-unified";
    config.request_timeout_s = 10.0;
    OpenAIApi api(h.coordinator, config);
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    api.set_unified_engine(engine, "vlm");
    check(api.bind(), "continuity HTTP server did not bind");
    h.start_pump();
    std::thread server_thread([&] { api.listen(); });
    const std::string base =
        "http://127.0.0.1:" + std::to_string(api.bound_port());

    auto post_chat = [&](const nlohmann::json& narrative_obj) {
      nlohmann::json body = {
          {"model", "qwen3-unified"},
          {"messages", nlohmann::json::array(
                           {nlohmann::json{{"role", "user"}, {"content", "go"}}})},
          {"stream", true},
          {"modalities", nlohmann::json::array({"text", "image", "video"})},
          {"narrative", narrative_obj}};
      test_http::HttpRequest req;
      req.url = base + "/v1/chat/completions";
      req.body = body.dump();
      req.headers.emplace("Content-Type", "application/json");
      req.timeout = client::Milliseconds{10000};
      try {
        return test_http::perform(req);
      } catch (const client::Error& err) {
        test_http::HttpResponse out;
        out.status = err.status();
        out.body = err.what();
        return out;
      }
    };

    // Validation rejections -> HTTP 400 with exact contract messages.
    {
      const auto r1 = post_chat(
          {{"enabled", true}, {"continuity_mode", "bogus"}});
      check(r1.status == 400 &&
                r1.body.find(
                    "narrative.continuity_mode must be 'off', 'prompt_anchor', or 'i2v_chain'") !=
                    std::string::npos,
            "invalid narrative.continuity_mode string must return 400 with contract message");
      const auto r2 = post_chat(
          {{"enabled", true}, {"continuity_mode", 123}});
      check(r2.status == 400 &&
                r2.body.find(
                    "narrative.continuity_mode must be 'off', 'prompt_anchor', or 'i2v_chain'") !=
                    std::string::npos,
            "non-string narrative.continuity_mode must return 400 with contract message");
      const auto r3 = post_chat(
          {{"enabled", true}, {"style_anchor", 42}});
      check(r3.status == 400, "non-string narrative.style_anchor must return 400");
      const auto r4 = post_chat(
          {{"enabled", true}, {"style_anchor", std::string(257, 'a')}});
      check(r4.status == 400,
            "oversized narrative.style_anchor (>256B) must return 400");
    }

    // Default ("off") SSE must omit continuity_mode & anchor_slot_index.
    {
      auto fut = std::async(std::launch::async, [&] {
        return post_chat({{"enabled", true}, {"max_slots", 2}});
      });
      auto vlm = h.next_submit(h.vlm_recv);
      check(vlm.has_value(), "HTTP continuity default did not reach VLM");
      if (vlm) {
        h.stream(vlm->request_id, "vlm",
                 text_chunk("Hi. [[image: a pine tree]]", false));
        auto s0 = h.next_submit(h.image_recv);
        if (s0) {
          h.complete(s0->request_id, "image", true,
                     artifact_result("image", "image/png", "PNGDEF"));
        }
        h.complete(vlm->request_id, "vlm", true, text_result("Hi."));
      }
      const auto res = fut.get();
      check(res.status == 200, "HTTP continuity default SSE failed");
      check(res.body.find("\"continuity_mode\"") == std::string::npos &&
                res.body.find("\"anchor_slot_index\"") == std::string::npos,
            "default continuity_mode=off must omit continuity SSE metadata");
    }

    // i2v_chain SSE must include continuity_mode & anchor_slot_index: 0 on
    // chained video slot, and accept 256-byte style_anchor with outer spaces.
    {
      const std::string padded_256 = "  " + std::string(256, 'x') + "  ";
      auto fut = std::async(std::launch::async, [&] {
        return post_chat({{"enabled", true},
                          {"max_slots", 2},
                          {"continuity_mode", "i2v_chain"},
                          {"style_anchor", padded_256}});
      });
      auto vlm = h.next_submit(h.vlm_recv);
      check(vlm.has_value(), "HTTP i2v_chain did not reach VLM");
      if (vlm) {
        h.stream(vlm->request_id, "vlm",
                 text_chunk("One. [[image: red boat]] Two. [[video: boat sails]]",
                            false));
        auto s0 = h.next_submit(h.image_recv);
        if (s0) {
          h.complete(s0->request_id, "image", true,
                     artifact_result("image", "image/png", "BOATPNG"));
        }
        auto s1 = h.next_submit(h.video_recv);
        if (s1) {
          StagePayload p = StagePayload::from_value(s1->data);
          check(p.request.inputs.find("image") != nullptr &&
                    p.request.inputs.find("image")->as_str() ==
                        "data:image/png;base64," + util::base64_encode("BOATPNG"),
                "HTTP i2v_chain did not pass Slot 0 PNG data URL to video stage");
          h.complete(s1->request_id, "video", true,
                     artifact_result("video", "video/mp4", "BOATMP4"));
        }
        h.complete(vlm->request_id, "vlm", true, text_result("One. Two."));
      }
      const auto res = fut.get();
      check(res.status == 200, "HTTP i2v_chain SSE failed");
      check(res.body.find("\"continuity_mode\":\"i2v_chain\"") != std::string::npos &&
                res.body.find("\"anchor_slot_index\":0") != std::string::npos,
            "HTTP i2v_chain SSE missing continuity_mode or anchor_slot_index");
    }

    api.stop();
    server_thread.join();
    wait_until([&] { return engine.in_flight() == 0; },
               "continuity HTTP requests stayed in flight");
  }
}


StagePayload explicit_anchor_request(int max_slots = 6) {
  StagePayload request = narrative_request(true, true, false, "auto", max_slots);
  request.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
  Value::Map inputs = request.request.inputs.as_map();
  Value::Map video = inputs.at("video_options").as_map();
  video["size"] = Value("704x480");
  video["seed"] = Value(int64_t{42});
  video["steps"] = Value(int64_t{7});
  video["num_frames"] = Value(int64_t{13});
  video["guidance_scale"] = Value(4.5);
  inputs["video_options"] = Value(std::move(video));
  request.request.inputs = Value(std::move(inputs));
  return request;
}


void check_explicit_anchor_submit(const std::optional<SubmitMessage>& submit,
                                  const std::string& child_id,
                                  const std::string& source_bytes,
                                  int source_index) {
  check(submit.has_value() && submit->request_id == child_id,
        "explicitly anchored I2V slot was not submitted");
  if (!submit) return;
  const StagePayload payload = StagePayload::from_value(submit->data);
  const std::string digest = util::sha256_hex(source_bytes);
  const Value* image = payload.request.inputs.find("image");
  const Value* anchor = payload.request.inputs.find("anchor_slot_index");
  const Value* sha = payload.request.inputs.find("anchor_sha256");
  const Value* crop = payload.request.inputs.find("anchor_crop");
  const Value* explicit_flag = payload.request.inputs.find("anchor_explicit");
  check(image != nullptr && image->is_bin() && image->as_bin() == source_bytes &&
            util::sha256_hex(image->as_bin()) == digest,
        "explicit I2V input does not bind exact settled source bytes");
  check(anchor != nullptr && anchor->as_int() == source_index &&
            sha != nullptr && sha->as_str() == digest &&
            crop != nullptr && crop->as_str() == "center_cover" &&
            explicit_flag != nullptr && explicit_flag->as_bool(),
        "explicit I2V input lacks anchor/SHA-256/crop metadata");
  const Value* prompt = payload.request.inputs.find("prompt");
  const Value* size = payload.request.inputs.find("size");
  const Value* seed = payload.request.inputs.find("seed");
  const Value* steps = payload.request.inputs.find("steps");
  const Value* frames = payload.request.inputs.find("num_frames");
  const Value* guidance = payload.request.inputs.find("guidance_scale");
  check(prompt != nullptr && prompt->as_str().find("camera orbits") == 0 &&
            size != nullptr && size->as_str() == "704x480" &&
            seed != nullptr && seed->as_int() == 42 &&
            steps != nullptr && steps->as_int() == 7 &&
            frames != nullptr && frames->as_int() == 13 &&
            guidance != nullptr && guidance->as_double() == 4.5,
        "explicit I2V dispatch dropped prompt/crop-size/seed/settings");
}


void run_explicit_anchor_completion(bool immediate) {
  Harness h(immediate ? "explicitanchorimmediate" : "explicitanchordelayed");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
  const std::string id = engine.submit(explicit_anchor_request());
  auto vlm = h.next_submit(h.vlm_recv);
  if (!vlm) return;
  const std::string first_bytes = "EXPLICIT-SLOT-0";
  const std::string latest_bytes = "EXPLICIT-SLOT-1-NOT-THE-ANCHOR";
  h.stream(vlm->request_id, "vlm", text_chunk("[[image: opening]]", false));
  auto first = h.next_submit(h.image_recv);
  if (immediate && first) {
    h.complete(first->request_id, "image", true,
               artifact_result("image", "image/png", first_bytes));
  }
  h.stream(vlm->request_id, "vlm", text_chunk("[[image: alternate]]", false));
  auto latest = h.next_submit(h.image_recv);
  if (latest) {
    h.complete(latest->request_id, "image", true,
               artifact_result("image", "image/png", latest_bytes));
  }
  h.stream(vlm->request_id, "vlm",
           text_chunk("[[video: camera orbits | source=slot-0]]", false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 3; },
             "explicit source visual_slot was not emitted");
  if (!immediate) {
    check(h.no_submit(h.video_recv),
          "explicit I2V dispatched before its named source completed");
    bool pending = false;
    for (const LegSnapshot& leg : engine.legs_snapshot(id)) {
      if (leg.slot_id == "slot-2") pending = leg.state == LegState::kPending;
    }
    check(pending, "explicit dependent slot is not pending on slot-0");
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    check(log.terminal_for(id) == std::nullopt,
          "request terminated with an explicit dependent still pending");
    if (first) {
      h.complete(first->request_id, "image", true,
                 artifact_result("image", "image/png", first_bytes));
    }
  }
  auto video = h.next_submit(h.video_recv);
  check_explicit_anchor_submit(video, id + ":slot:2", first_bytes, 0);
  if (immediate) h.complete(vlm->request_id, "vlm", true, text_result("clean"));
  if (video) {
    h.complete(video->request_id, "video", true,
               artifact_result("video", "video/mp4", "EXPLICIT-I2V"));
  }
  check(engine.wait(id, 5.0), "explicitly linked narrative did not complete");
  const auto terminal = log.terminal_for(id);
  bool linked_artifact = false;
  bool linked_leg = false;
  int64_t expected_seq = 0;
  for (const UnifiedEvent& event : log.snapshot()) {
    check(event.seq == expected_seq++, "explicit linkage broke event monotonicity");
    if (event.kind == UnifiedEvent::Kind::kVlmDelta) {
      check(event.text.find("source=") == std::string::npos,
            "explicit directive leaked into clean prose");
    }
    if (event.kind == UnifiedEvent::Kind::kVisualSlot &&
        event.slot_id == "slot-2") {
      check(event.continuity_mode == "i2v_chain" &&
                event.anchor_slot_index == 0 && event.anchor_explicit &&
                event.anchor_sha256.empty(),
            "explicit visual_slot metadata is wrong or timing-dependent");
    }
    if (event.kind == UnifiedEvent::Kind::kArtifact &&
        event.artifact.find("slot_id") != nullptr &&
        event.artifact.find("slot_id")->as_str() == "slot-2") {
      linked_artifact = event.artifact.find("anchor_slot_index")->as_int() == 0 &&
                        event.artifact.find("anchor_explicit")->as_bool() &&
                        event.artifact.find("anchor_sha256")->as_str() ==
                            util::sha256_hex(first_bytes);
    }
  }
  if (terminal && terminal->legs.is_array()) {
    check(terminal->legs.as_array().size() == 3,
          "multiple explicit-continuity slots lost terminal identity");
    for (const Value& leg : terminal->legs.as_array()) {
      if (leg.find("slot_id")->as_str() == "slot-2") {
        linked_leg = leg.find("state")->as_str() == "completed" &&
                     leg.find("anchor_slot_index")->as_int() == 0 &&
                     leg.find("anchor_explicit")->as_bool() &&
                     leg.find("anchor_sha256")->as_str() ==
                         util::sha256_hex(first_bytes);
      }
    }
  }
  check(linked_artifact && linked_leg,
        "explicit I2V artifact/terminal leg lacks verified anchor linkage");
  engine.release(id);
}


void test_explicit_anchor_completion() {
  run_explicit_anchor_completion(true);
  run_explicit_anchor_completion(false);
}


void check_explicit_image_submit(const std::optional<SubmitMessage>& submit,
                                 const std::string& child_id,
                                 const std::string& source_bytes,
                                 int source_index) {
  check(submit.has_value() && submit->request_id == child_id,
        "explicit image-edit slot was not submitted");
  if (!submit) return;
  const StagePayload payload = StagePayload::from_value(submit->data);
  const std::string digest = util::sha256_hex(source_bytes);
  const Value* image = payload.request.inputs.find("image");
  const Value* anchor = payload.request.inputs.find("anchor_slot_index");
  const Value* sha = payload.request.inputs.find("anchor_sha256");
  const Value* explicit_flag = payload.request.inputs.find("anchor_explicit");
  check(image != nullptr && image->is_bin() && image->as_bin() == source_bytes &&
            util::sha256_hex(image->as_bin()) == digest,
        "explicit image edit did not bind exact settled source bytes");
  check(anchor != nullptr && anchor->as_int() == source_index &&
            sha != nullptr && sha->as_str() == digest &&
            explicit_flag != nullptr && explicit_flag->as_bool() &&
            payload.request.inputs.find("anchor_crop") == nullptr,
        "explicit image edit has wrong source identity or Wan-only crop metadata");
  const Value* prompt = payload.request.inputs.find("prompt");
  check(prompt != nullptr && prompt->is_str() &&
            prompt->as_str().find("source=") == std::string::npos,
        "explicit image-edit reference leaked into its render prompt");
}


void test_explicit_image_reference_chain() {
  {
    Harness h("explicitimagechain");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(3));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    const std::string source0 = "CHARACTER-STYLE-SLOT-0";
    const std::string source1 = "DEPENDENT-EDIT-SLOT-1";
    h.stream(vlm->request_id, "vlm", text_chunk("[[image: establish]]", false));
    auto first = h.next_submit(h.image_recv);
    if (first) {
      h.complete(first->request_id, "image", true,
                 artifact_result("image", "image/png", source0));
    }
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[image: same character at night | source=slot-0]]", false));
    auto second = h.next_submit(h.image_recv);
    check_explicit_image_submit(second, id + ":slot:1", source0, 0);
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[video: camera orbits | source=slot-1]]", false));
    check(h.no_submit(h.video_recv),
          "I2V dependent dispatched before the selected edited image completed");
    if (second) {
      h.complete(second->request_id, "image", true,
                 artifact_result("image", "image/png", source1));
    }
    auto video = h.next_submit(h.video_recv);
    check_explicit_anchor_submit(video, id + ":slot:2", source1, 1);
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    if (video) {
      h.complete(video->request_id, "video", true,
                 artifact_result("video", "video/mp4", "CHAINED-I2V"));
    }
    check(engine.wait(id, 5.0), "image-edit -> I2V reference chain did not settle");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
              log.terminal_count(id) == 1,
          "image-edit reference chain did not produce exactly one complete terminal");
    if (terminal && terminal->legs.is_array()) {
      check(terminal->legs.as_array().size() == 3,
            "three-slot reference chain lost terminal legs");
      for (const Value& leg : terminal->legs.as_array()) {
        check(leg.find("state")->as_str() == "completed",
              "three-slot reference chain contains a non-completed leg");
        if (leg.find("slot_id")->as_str() == "slot-1") {
          const Value* anchor = leg.find("anchor_slot_index");
          const Value* sha = leg.find("anchor_sha256");
          check(anchor != nullptr && anchor->as_int() == 0 && sha != nullptr &&
                    sha->as_str() == util::sha256_hex(source0),
                "edited image terminal does not name slot-0 and its exact SHA-256");
        }
        if (leg.find("slot_id")->as_str() == "slot-2") {
          const Value* anchor = leg.find("anchor_slot_index");
          const Value* sha = leg.find("anchor_sha256");
          check(anchor != nullptr && anchor->as_int() == 1 && sha != nullptr &&
                    sha->as_str() == util::sha256_hex(source1),
                "I2V terminal does not name slot-1 and its exact SHA-256");
        }
      }
    }
    check(count_kind(log, UnifiedEvent::Kind::kArtifact) == 3,
          "three-slot reference chain did not emit exactly three artifacts");
    engine.release(id);
  }
  {
    // A failed intermediate image must fail its already-pending dependent too;
    // otherwise the public request can never join after the VLM completes.
    Harness h("explicitimagecascadefailure");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(3));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[image: root]]"
                        "[[image: edit | source=slot-0]]"
                        "[[video: move | source=slot-1]]", false));
    auto root = h.next_submit(h.image_recv);
    check(h.no_submit(h.image_recv) && h.no_submit(h.video_recv),
          "dependent chain dispatched before its sources settled");
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    if (root) {
      h.complete(root->request_id, "image", false, Value(),
                 std::string("root source failed"));
    }
    check(engine.wait(id, 5.0), "failed source left a transitive dependent pending");
    check(h.no_submit(h.image_recv) && h.no_submit(h.video_recv),
          "failed source chain generated a dependent artifact");
    const auto terminal = log.terminal_for(id);
    check(terminal && log.terminal_count(id) == 1,
          "failed source chain did not produce exactly one public terminal");
    size_t failed = 0;
    if (terminal && terminal->legs.is_array()) {
      for (const Value& leg : terminal->legs.as_array()) {
        if (leg.find("state")->as_str() == "failed") ++failed;
      }
    }
    check(failed == 3 && count_kind(log, UnifiedEvent::Kind::kLegError) == 3,
          "failed source chain did not finalize every dependent as failed");
    engine.release(id);
  }
}


void test_explicit_anchor_failure_cancel_and_validation() {
  {
    Harness h("explicitanchorfirstself");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(2));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[video: first dynamic | source=slot-0]]", false));
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    check(engine.wait(id, 5.0), "first-video self-reference did not settle");
    check(h.no_submit(h.video_recv) && h.no_submit(h.image_recv),
          "first-video self-reference was rewritten into generation");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
              log.terminal_count(id) == 1 &&
              count_kind(log, UnifiedEvent::Kind::kArtifact) == 0 &&
              count_kind(log, UnifiedEvent::Kind::kLegError) == 1,
          "first-video self-reference did not fail closed with one public terminal");
    bool exact_failure = false;
    if (terminal && terminal->legs.is_array() &&
        terminal->legs.as_array().size() == 1) {
      const Value& leg = terminal->legs.as_array().front();
      exact_failure = leg.find("slot_id")->as_str() == "slot-0" &&
                      leg.find("state")->as_str() == "failed" &&
                      leg.find("error")->as_str() ==
                          "source slot slot-0 is not an earlier slot in this request";
    }
    check(exact_failure, "first-video self-reference lost its exact slot/error identity");
    engine.release(id);
  }
  {
    Harness h("explicitanchorfailure");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(2));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[image: source]][[video: move | source=slot-0]]", false));
    auto image = h.next_submit(h.image_recv);
    check(h.no_submit(h.video_recv), "failed explicit source dispatched early");
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    if (image) {
      h.complete(image->request_id, "image", false, Value(),
                 std::string("image exploded"));
    }
    check(engine.wait(id, 5.0), "explicit dependency failure did not settle");
    check(h.no_submit(h.video_recv),
          "explicit source failure silently fell back to T2V");
    const auto terminal = log.terminal_for(id);
    bool dependent_failed = false;
    if (terminal && terminal->legs.is_array()) {
      for (const Value& leg : terminal->legs.as_array()) {
        if (leg.find("slot_id")->as_str() == "slot-1") {
          dependent_failed = leg.find("state")->as_str() == "failed" &&
                             leg.find("anchor_explicit")->as_bool();
        }
      }
    }
    check(dependent_failed &&
              count_kind(log, UnifiedEvent::Kind::kLegError) == 2,
          "explicit dependency failure did not fail the dependent slot");
    engine.release(id);
  }
  {
    Harness h("explicitanchorlatefailure");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(2));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm", text_chunk("[[image: source]]", false));
    auto image = h.next_submit(h.image_recv);
    if (image) {
      h.complete(image->request_id, "image", false, Value(),
                 std::string("source already failed"));
    }
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[video: late | source=slot-0]]", false));
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    check(engine.wait(id, 5.0), "late explicit reference did not settle");
    check(h.no_submit(h.video_recv),
          "late explicit reference reused a failed source or fell back to T2V");
    const auto terminal = log.terminal_for(id);
    bool dependent_failed = false;
    if (terminal && terminal->legs.is_array()) {
      for (const Value& leg : terminal->legs.as_array()) {
        if (leg.find("slot_id")->as_str() == "slot-1") {
          dependent_failed = leg.find("state")->as_str() == "failed";
        }
      }
    }
    check(dependent_failed, "late reference did not retain a failed dependent leg");
    engine.release(id);
  }
  {
    Harness h("explicitanchorcancel");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(2));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[image: source]][[video: move | source=slot-0]]", false));
    auto image = h.next_submit(h.image_recv);
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    check(engine.cancel(id), "could not cancel pending explicit dependency");
    if (image) {
      check(h.wait_abort_on(h.image_recv, image->request_id),
            "cancel did not abort explicit source image");
      // A source can finish successfully before observing the abort. Its late
      // bytes and any later VLM/directive events must not revive the request.
      h.stream(vlm->request_id, "vlm",
               text_chunk("late [[image: stale slot]]", false));
      h.complete(image->request_id, "image", true,
                 artifact_result("image", "image/png", "LATE-STALE-PNG"));
    }
    check(engine.wait(id, 5.0), "cancelled explicit dependency did not settle");
    const size_t settled_events = log.snapshot().size();
    h.stream(vlm->request_id, "vlm",
             text_chunk("after terminal [[video: stale]]", false));
    if (image) {
      h.complete(image->request_id, "image", true,
                 artifact_result("image", "image/png", "AFTER-TERMINAL-PNG"));
    }
    check(log.snapshot().size() == settled_events,
          "post-terminal late events were not suppressed");
    check(h.no_submit(h.video_recv) && h.no_submit(h.image_recv),
          "cancelled explicit dependency dispatched late work");
    check(count_kind(log, UnifiedEvent::Kind::kArtifact) == 0,
          "late source completion leaked stale image bytes");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled &&
              log.terminal_count(id) == 1,
          "late completion replaced or duplicated the cancellation terminal");
    bool source_aborted = false;
    bool dependent_aborted = false;
    for (const LegSnapshot& leg : engine.legs_snapshot(id)) {
      if (leg.slot_id == "slot-0") source_aborted = leg.state == LegState::kAborted;
      if (leg.slot_id == "slot-1") {
        dependent_aborted = leg.state == LegState::kAborted;
      }
    }
    check(source_aborted, "late source completion did not retain aborted source leg");
    check(dependent_aborted, "cancellation did not abort explicit dependent slot");
    engine.release(id);
  }
  {
    Harness h("explicitanchorinvalid");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request());
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(
        vlm->request_id, "vlm",
        text_chunk(
            "[[video: independent]]"
            "[[video: wrong modality | source=slot-0]]"
            "[[video: missing | source=slot-9]]"
            "[[video: forward | source=slot-4]]"
            "[[video: duplicate | source=slot-0 | source=slot-0]]"
            "[[image: wrong target | source=slot-0]]",
            false));
    auto independent = h.next_submit(h.video_recv);
    check(independent.has_value() && independent->request_id == id + ":slot:0",
          "ordinary i2v_chain auto-tag behavior changed");
    check(h.no_submit(h.video_recv) && h.no_submit(h.image_recv),
          "invalid/wrong/duplicate/forward explicit reference dispatched");
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    if (independent) {
      h.complete(independent->request_id, "video", true,
                 artifact_result("video", "video/mp4", "T2V"));
    }
    check(engine.wait(id, 5.0), "invalid explicit references did not settle");
    const auto terminal = log.terminal_for(id);
    size_t failed = 0;
    if (terminal && terminal->legs.is_array()) {
      check(terminal->legs.as_array().size() == 6,
            "invalid explicit references lost monotonic slot ids");
      for (const Value& leg : terminal->legs.as_array()) {
        if (leg.find("state")->as_str() == "failed") ++failed;
      }
    }
    check(failed == 5 && count_kind(log, UnifiedEvent::Kind::kLegError) == 5,
          "invalid explicit references did not fail all dependent slots");
    engine.release(id);
  }
  {
    Harness h("explicitanchormalformedself");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(2));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[video: malformed | source=slot-]]"
                        "[[video: self | source=slot-1]]", false));
    h.complete(vlm->request_id, "vlm", true, text_result("clean"));
    check(engine.wait(id, 5.0), "malformed/self references did not settle");
    check(h.no_submit(h.video_recv) && h.no_submit(h.image_recv),
          "malformed/self explicit reference dispatched generation");
    check(count_kind(log, UnifiedEvent::Kind::kArtifact) == 0 &&
              count_kind(log, UnifiedEvent::Kind::kLegError) == 2,
          "malformed/self controls produced bytes or missed slot errors");
    const auto terminal = log.terminal_for(id);
    size_t failed = 0;
    if (terminal && terminal->legs.is_array()) {
      check(terminal->legs.as_array().size() == 2,
            "malformed/self controls lost slot identity");
      for (const Value& leg : terminal->legs.as_array()) {
        if (leg.find("state")->as_str() == "failed") ++failed;
      }
    }
    check(failed == 2, "malformed/self controls did not fail closed");
    engine.release(id);
  }
  {
    Harness h("explicitanchoremptyprompt");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    const std::string id = engine.submit(explicit_anchor_request(1));
    auto vlm = h.next_submit(h.vlm_recv);
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("Clean prose. [[video: | source=slot-0]]", false));
    h.complete(vlm->request_id, "vlm", true, text_result("Clean prose."));
    check(engine.wait(id, 5.0), "empty explicit reference did not settle");
    check(h.no_submit(h.image_recv) && h.no_submit(h.video_recv),
          "empty explicit reference triggered an unrelated fallback visual");
    const auto terminal = log.terminal_for(id);
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1 &&
              count_kind(log, UnifiedEvent::Kind::kLegError) == 1 && terminal &&
              terminal->legs.is_array() && terminal->legs.as_array().size() == 1 &&
              terminal->legs.as_array().front().find("state")->as_str() == "failed",
          "empty explicit reference did not produce one failed slot");
    engine.release(id);
  }
  {
    // Session A's completed slot-0 is not a source for session B.
    Harness h("explicitanchorsession");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    StagePayload first = narrative_request(true, false, false, "auto", 1);
    first.request.inputs["session_id"] = Value("session-A");
    const std::string first_id = engine.submit(std::move(first));
    auto first_vlm = h.next_submit(h.vlm_recv);
    if (!first_vlm) return;
    h.stream(first_vlm->request_id, "vlm", text_chunk("[[image: A]]", false));
    auto image = h.next_submit(h.image_recv);
    if (image) {
      h.complete(image->request_id, "image", true,
                 artifact_result("image", "image/png", "SESSION-A"));
    }
    h.complete(first_vlm->request_id, "vlm", true, text_result("A"));
    check(engine.wait(first_id, 5.0), "session A did not complete");
    engine.release(first_id);

    StagePayload second = explicit_anchor_request(1);
    second.request.inputs["session_id"] = Value("session-B");
    const std::string second_id = engine.submit(std::move(second));
    auto second_vlm = h.next_submit(h.vlm_recv);
    if (!second_vlm) return;
    h.stream(second_vlm->request_id, "vlm",
             text_chunk("[[video: cross session | source=slot-0]]", false));
    h.complete(second_vlm->request_id, "vlm", true, text_result("B"));
    check(engine.wait(second_id, 5.0), "cross-session reference did not settle");
    check(h.no_submit(h.video_recv),
          "cross-session explicit reference reused stale bytes");
    engine.release(second_id);
  }
}


void test_explicit_anchor_http_wire() {
  Harness h("explicitanchorhttp");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "explicit-anchor HTTP server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const json body = {
      {"model", "qwen3-unified"},
      {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
      {"stream", true},
      {"modalities", json::array({"text", "image", "video"})},
      {"video", {{"size", "704x480"}, {"seed", 42}, {"steps", 7},
                  {"num_frames", 13}, {"guidance_scale", 4.5}}},
      {"narrative", {{"enabled", true}, {"max_slots", 2},
                      {"continuity_mode", "i2v_chain"}}}};
  auto future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    return test_http::perform(request);
  });
  auto vlm = h.next_submit(h.vlm_recv);
  if (vlm) {
    h.stream(vlm->request_id, "vlm",
             text_chunk("A. [[image: red boat]]", false));
    auto image = h.next_submit(h.image_recv);
    if (image) {
      h.complete(image->request_id, "image", true,
                 artifact_result("image", "image/png", "BOATPNG"));
    }
    h.stream(vlm->request_id, "vlm",
             text_chunk("[[video: camera orbits | source=slot-0]]", false));
    auto video = h.next_submit(h.video_recv);
    check_explicit_anchor_submit(video, vlm->request_id + ":slot:1", "BOATPNG", 0);
    if (video) {
      h.complete(video->request_id, "video", true,
                 artifact_result("video", "video/mp4", "BOATMP4"));
    }
    h.complete(vlm->request_id, "vlm", true, text_result("A."));
  }
  const auto response = future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200, "explicit-anchor HTTP SSE failed");
  bool visual_ok = false;
  bool artifact_ok = false;
  bool terminal_ok = false;
  for (const std::string& payload : sse_data_payloads(response.body)) {
    const json frame = json::parse(payload);
    if (!frame.contains("unified")) continue;
    const json& unified = frame["unified"];
    if (unified["kind"] == "visual_slot" &&
        unified.value("slot_id", "") == "slot-1") {
      visual_ok = unified.value("continuity_mode", "") == "i2v_chain" &&
                  unified.value("anchor_slot_index", -1) == 0 &&
                  unified.value("anchor_explicit", false) &&
                  !unified.contains("anchor_sha256") &&
                  unified["prompt"].get<std::string>().find("source=") ==
                      std::string::npos;
    }
    if (unified["kind"] == "artifact" &&
        unified["artifact"].value("media_type", "") == "video") {
      const json& artifact = unified["artifact"];
      artifact_ok = artifact.value("anchor_slot_index", -1) == 0 &&
                    artifact.value("anchor_explicit", false) &&
                    artifact.value("anchor_sha256", "") ==
                        util::sha256_hex("BOATPNG");
    }
    if (unified["kind"] == "complete" && unified.contains("legs")) {
      for (const json& leg : unified["legs"]) {
        if (leg.value("slot_id", "") == "slot-1") {
          terminal_ok = leg.value("anchor_slot_index", -1) == 0 &&
                        leg.value("anchor_explicit", false) &&
                        leg.value("anchor_sha256", "") ==
                            util::sha256_hex("BOATPNG");
        }
      }
    }
  }
  check(visual_ok && artifact_ok && terminal_ok,
        "explicit-anchor HTTP visual/artifact/terminal wire metadata is incomplete");
}


}  // namespace uctest
}  // namespace umminfer
