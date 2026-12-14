// SPDX-License-Identifier: Apache-2.0
// Modular slice of the unified engine contract suite.
#include "harness.hpp"

namespace umminfer {
namespace uctest {

void test_narrative_parser_unit() {
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    std::string prose = parser.feed("Hello [[ima", out);
    check(prose == "Hello " && out.empty(),
          "parser did not hold a split directive prefix");
    prose = parser.feed("ge: a red fox]] world", out);
    check(prose == " world", "parser prose around a split directive is wrong");
    check(out.size() == 1 && out[0].kind == "image" &&
              out[0].prompt == "a red fox" && out[0].prose_offset == 6,
          "split image directive was not parsed");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    check(parser.feed("a [b] c", out) == "a [b] c",
          "a single stray bracket changed the prose");
    check(out.empty(), "a single bracket produced a directive");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    const std::string prose = parser.feed("[[[image: cat]]]", out);
    check(prose == "[]" && out.size() == 1 && out[0].prompt == "cat",
          "overlapping nested brackets were not handled");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    check(parser.feed("[[note: x]] done", out) == "[[note: x]] done" &&
              out.empty(),
          "an unknown tag was treated as a directive");
    check(parser.feed("[[IMAGE: upper]]", out) == "" && out.size() == 1 &&
              out[0].kind == "image" && out[0].prompt == "upper",
          "tag case insensitivity is wrong");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    check(parser.feed("[[image:   ]]", out).empty() && out.empty(),
          "an empty directive prompt was not dropped");
    check(parser.feed("[[image: unclosed", out).empty() && out.empty(),
          "an unclosed directive leaked into prose before EOF");
    const std::string tail = parser.flush(out);
    check(tail.empty() && out.empty(),
          "EOF leaked an unterminated reserved directive into prose/TTS");
    check(parser.removed_spans().size() == 2 &&
              parser.removed_spans()[1].begin == std::string("[[image:   ]]").size() &&
              parser.removed_spans()[1].end ==
                  std::string("[[image:   ]]").size() +
                      std::string("[[image: unclosed").size(),
          "EOF did not bind the removed directive span after the earlier empty tag");
  }
  {
    // UTF-8 prose split inside a multibyte sequence plus English prompts.
    const std::string chinese = "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C";  // 你好，世界
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    std::string prose = parser.feed(chinese.substr(0, 4), out);
    prose += parser.feed(chinese.substr(4), out);
    check(prose == chinese && out.empty(),
          "UTF-8 prose was corrupted by the parser");
    prose = parser.feed(" [[visual: a red fox in snow]] />", out);
    // 15 UTF-8 bytes of Chinese prose plus the space before the directive.
    check(prose == "  />" && out.size() == 1 && out[0].kind == "visual" &&
              out[0].prompt == "a red fox in snow" && out[0].prose_offset == 16,
          "visual directive after UTF-8 prose is wrong");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    const std::string prose =
        parser.feed("A[[visual: one]]B[[video: two]][[image: three]]C", out);
    check(prose == "ABC" && out.size() == 3 &&
              out[0].kind == "visual" && out[1].kind == "video" &&
              out[2].kind == "image" && out[0].prose_offset == 1 &&
              out[1].prose_offset == 2 && out[2].prose_offset == 2,
          "multiple directives did not keep prose order and offsets");
    check(parser.flush(out).empty() && out.size() == 3,
          "flush after a complete stream produced extra output");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    const std::string prose = parser.feed(
        "Before [[image: still]] middle "
        "[[video: camera rises | source=slot-0]] after",
        out);
    check(prose == "Before  middle  after" && out.size() == 2 &&
              out[1].prompt == "camera rises" &&
              out[1].source_slot == "slot-0" &&
              out[1].reference_error.empty(),
          "explicit image-slot reference was not parsed");
  }
  {
    NarrativeStreamParser parser;
    std::vector<NarrativeDirective> out;
    parser.feed("[[video: one | source=slot-0 | source=slot-0]]"
                "[[video: two | source=bogus]]"
                "[[video: three | source slot-0]]"
                "[[video: a literal | pipe remains]]",
                out);
    check(out.size() == 4 && out[0].reference_error == "duplicate source reference" &&
              out[1].reference_error == "source reference must name slot-N" &&
              out[2].reference_error == "source reference must use source=slot-N" &&
              out[3].source_slot.empty() && out[3].reference_error.empty() &&
              out[3].prompt == "a literal | pipe remains",
          "malformed or duplicate source references did not fail closed");
  }
}


void test_narrative_streaming_opening_director_prompt() {
  const std::string prompt =
      unified_detail::narrative_director_prompt("auto", 2, "i2v_chain");
  check(prompt.find("explicitly requests both a still image/diagram") ==
                std::string::npos &&
            prompt.find("one concise opening sentence") == std::string::npos &&
            prompt.find("Do not shorten or outline the remaining answer") ==
                std::string::npos,
        "the NOT_PROMOTED Task #87 opening candidate remains in default runtime");
  check(prompt.find("pure math, code, logic proofs") != std::string::npos &&
            prompt.find("Only emit visual markers when a visual genuinely") !=
                std::string::npos &&
            prompt.find("source=slot-N") != std::string::npos,
        "restoring the director removed accepted routing or source guardrails");
}


void test_narrative_streaming_opening_slots_and_tts() {
  Harness h("narrativeopening");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  StagePayload request = narrative_request(true, true, true, "auto", 2, true);
  request.request.inputs["narrative"]["continuity_mode"] = Value("i2v_chain");
  const std::string id = engine.submit(std::move(request));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "opening request did not reach the VLM");
  if (!vlm) return;

  h.stream(vlm->request_id, "vlm", text_chunk("Opening sentence.", false));
  auto tts = h.next_submit(h.tts_recv);
  check(tts.has_value(), "the concise opening was not submitted immediately to TTS");
  if (tts) {
    StagePayload payload = StagePayload::from_value(tts->data);
    check(payload.request.inputs.find("text")->as_str() == "Opening sentence.",
          "the first TTS leg is not exactly the concise opening");
  }

  h.stream(vlm->request_id, "vlm", text_chunk("\n[[im", false));
  check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
        "a split image prefix admitted a false visual slot");
  h.stream(vlm->request_id, "vlm",
           text_chunk("age: labeled accretion disk structure]]", false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
             "the opening image did not admit mid-stream");
  auto image = h.next_submit(h.image_recv);
  check(image.has_value() && image->request_id == id + ":slot:0",
        "the opening image slot was not submitted immediately");

  h.stream(vlm->request_id, "vlm",
           text_chunk("\n[[video: animate accretion flow | source=slot-0]]\n", false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 2; },
             "the anchored dynamic slot did not admit mid-stream");
  check(h.no_submit(h.video_recv),
        "I2V started before its exact source image completed");

  bool opening_before_slots = false;
  bool clean = true;
  int64_t opening_seq = -1;
  int64_t image_seq = -1;
  int64_t video_seq = -1;
  for (const UnifiedEvent& event : log.snapshot()) {
    if (event.kind == UnifiedEvent::Kind::kVlmDelta) {
      if (event.text.find("Opening sentence.") != std::string::npos) {
        opening_seq = event.seq;
      }
      clean = clean && event.text.find("[[") == std::string::npos &&
              event.text.find("source=slot") == std::string::npos;
    } else if (event.kind == UnifiedEvent::Kind::kVisualSlot) {
      if (event.slot_id == "slot-0") image_seq = event.seq;
      if (event.slot_id == "slot-1") {
        video_seq = event.seq;
        clean = clean && event.anchor_slot_index == 0 && event.anchor_explicit;
      }
    }
  }
  opening_before_slots = opening_seq >= 0 && opening_seq < image_seq &&
                         image_seq < video_seq;
  check(opening_before_slots && clean,
        "opening/slot ordering, anchor metadata, or clean text regressed");

  const std::string png = "exact-source-png";
  h.complete(id + ":slot:0", "image", true,
             artifact_result("image", "image/png", png));
  auto video = h.next_submit(h.video_recv);
  check(video.has_value() && video->request_id == id + ":slot:1",
        "the deferred I2V slot did not start after its source completed");
  if (video) {
    StagePayload payload = StagePayload::from_value(video->data);
    check(payload.request.inputs.find("image")->as_bin() == png &&
              payload.request.inputs.find("anchor_explicit")->as_bool() &&
              payload.request.inputs.find("anchor_slot_index")->as_int() == 0 &&
              payload.request.inputs.find("anchor_sha256")->as_str() ==
                  util::sha256_hex(png),
          "I2V did not bind the exact slot-0 bytes and digest");
  }

  h.complete(vlm->request_id, "vlm", true, text_result("Opening sentence."));
  h.complete(id + ":slot:1", "video", true,
             artifact_result("video", "video/mp4", "VIDBYTES"));
  if (tts) {
    Value::Map extra;
    extra["sample_rate"] = Value(int64_t{24000});
    extra["channels"] = Value(int64_t{1});
    extra["streamed"] = Value(true);
    h.complete(tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav", std::string(8, '\x02'), extra));
  }
  check(engine.wait(id, 5.0), "the streaming opening request did not complete");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            log.terminal_count(id) == 1,
        "streaming opening produced a false or duplicate terminal");
  engine.release(id);
}


void test_narrative_interleaved_slots_and_streaming_tts() {
  Harness h("narrativeslots");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(narrative_request(true, true, true, "auto", 3, true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "narrative request did not reach the VLM");
  if (!vlm) return;
  {
    StagePayload p = StagePayload::from_value(vlm->data);
    const Value* messages = p.request.inputs.find("messages");
    check(messages != nullptr && messages->is_array() &&
              messages->as_array().size() >= 2 &&
              messages->as_array().front().find("role")->as_str() == "system" &&
              messages->as_array().front()
                      .find("content")
                      ->as_str()
                      .find("[[image:") != std::string::npos,
          "the narrative director system prompt was not prepended");
  }
  const std::string vlm_id = vlm->request_id;

  h.stream(vlm_id, "vlm",
           text_chunk(
               "Lanterns rise over the lake. "
               "[[image: a glowing red lantern over a misty lake]]",
               false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
             "the first visual slot was not emitted mid-stream");
  auto image_slot = h.next_submit(h.image_recv);
  check(image_slot.has_value() &&
            image_slot->request_id == id + ":slot:0",
        "the image slot child id is not <id>:slot:0");
  if (image_slot) {
    StagePayload p = StagePayload::from_value(image_slot->data);
    check(p.request.inputs.find("prompt")->as_str() ==
              "a glowing red lantern over a misty lake",
          "the slot child did not carry the directive prompt");
  }
  check(log.terminal_for(id) == std::nullopt,
        "a terminal appeared before the VLM completed");

  h.stream(vlm_id, "vlm",
           text_chunk(
               "The camera pulls back. "
               "[[video: slow camera pull back over the lake]]",
               false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 2; },
             "the second visual slot was not emitted mid-stream");
  auto video_slot = h.next_submit(h.video_recv);
  check(video_slot.has_value() &&
            video_slot->request_id == id + ":slot:1",
        "the video slot child id is not <id>:slot:1");

  auto tts0 = h.next_submit(h.tts_recv);
  auto tts1 = h.next_submit(h.tts_recv);
  check(tts0.has_value() && tts1.has_value(),
        "global streaming TTS did not start during the narrative");
  std::vector<std::string> tts_ids;
  for (auto* submit : {&tts0, &tts1}) {
    if (!*submit) continue;
    tts_ids.push_back((*submit)->request_id);
    StagePayload p = StagePayload::from_value((*submit)->data);
    const std::string text = p.request.inputs.find("text")->as_str();
    check(text.find("[[") == std::string::npos,
          "a narrative directive leaked into the streaming TTS text");
  }

  // A streamed PCM chunk proves voice runs concurrently with the slots.
  if (!tts_ids.empty()) {
    Value::Map chunk;
    chunk["audio"] = Value::bin(std::string(16, '\x01'));
    chunk["index"] = Value(int64_t{0});
    chunk["sample_rate"] = Value(int64_t{48000});
    chunk["channels"] = Value(int64_t{2});
    h.stream(tts_ids.front(), "tts", Value(std::move(chunk)));
    wait_until(
        [&] {
          for (const UnifiedEvent& e : log.snapshot()) {
            if (e.kind == UnifiedEvent::Kind::kArtifact &&
                e.stage_id == std::string(kTtsStageId) &&
                e.artifact.find("mime_type") != nullptr &&
                e.artifact.find("mime_type")->as_str() == "audio/pcm") {
              return true;
            }
          }
          return false;
        },
        "no streamed audio/pcm artifact was emitted during the narrative");
  }

  {
    size_t deltas = 0;
    size_t slots = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVlmDelta) {
        ++deltas;
        check(e.text.find("[[") == std::string::npos,
              "a directive leaked into vlm_delta");
      }
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) {
        ++slots;
        check(e.text_offset >= 0 && !e.prompt.empty(),
              "a visual_slot event lacks prompt/text_offset");
      }
    }
    check(deltas == 2 && slots == 2,
          "unexpected clean delta or slot count during the narrative");
  }

  h.complete(vlm_id, "vlm", true,
             text_result(
                 "Lanterns rise over the lake. The camera pulls back."));
  h.complete(id + ":slot:0", "image", true,
             artifact_result("image", "image/png", "IMGBYTES"));
  h.complete(id + ":slot:1", "video", true,
             artifact_result("video", "video/mp4", "VIDBYTES"));
  Value::Map tts_extra;
  tts_extra["sample_rate"] = Value(int64_t{24000});
  tts_extra["channels"] = Value(int64_t{1});
  tts_extra["streamed"] = Value(true);
  for (const std::string& leg_id : tts_ids) {
    h.complete(leg_id, "tts", true,
               artifact_result("audio", "audio/wav", std::string(8, '\x02'),
                               tts_extra));
  }
  check(engine.wait(id, 5.0), "the narrative request did not complete");

  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
            log.terminal_count(id) == 1,
        "the narrative request did not end in one complete terminal");
  bool image_leg = false;
  bool video_leg = false;
  bool tts_leg = false;
  if (terminal && terminal->legs.is_array()) {
    const auto& legs = terminal->legs.as_array();
    check(legs.size() == 3,
          "the narrative terminal legs array does not cover slots plus tts");
    for (const Value& leg : legs) {
      const std::string stage = leg.find("stage")->as_str();
      if (stage == "image") {
        image_leg = leg.find("slot_id")->as_str() == "slot-0" &&
                    leg.find("slot_index")->as_int() == 0 &&
                    leg.find("state")->as_str() == "completed";
      } else if (stage == "video") {
        video_leg = leg.find("slot_id")->as_str() == "slot-1" &&
                    leg.find("slot_index")->as_int() == 1 &&
                    leg.find("state")->as_str() == "completed";
      } else if (stage == "tts") {
        tts_leg = leg.find("state")->as_str() == "completed";
      }
    }
  }
  check(image_leg && video_leg && tts_leg,
        "the terminal legs array lacks a slot or tts entry");

  bool image_artifact_tagged = false;
  bool video_artifact_tagged = false;
  for (const UnifiedEvent& e : log.snapshot()) {
    if (e.kind != UnifiedEvent::Kind::kArtifact) continue;
    if (e.stage_id == std::string(kImageStageId)) {
      image_artifact_tagged =
          e.artifact.find("slot_id") != nullptr &&
          e.artifact.find("slot_id")->as_str() == "slot-0" &&
          e.artifact.find("slot_index")->as_int() == 0;
    } else if (e.stage_id == std::string(kVideoStageId)) {
      video_artifact_tagged =
          e.artifact.find("slot_id") != nullptr &&
          e.artifact.find("slot_id")->as_str() == "slot-1" &&
          e.artifact.find("slot_index")->as_int() == 1;
    }
  }
  check(image_artifact_tagged && video_artifact_tagged,
        "slot artifacts do not carry slot_id and slot_index");

  bool snapshot_has_slot = false;
  for (const LegSnapshot& leg : engine.legs_snapshot(id)) {
    if (leg.slot_id == "slot-0" && leg.stage_id == kImageStageId) {
      snapshot_has_slot = true;
    }
  }
  check(snapshot_has_slot, "legs_snapshot does not track a narrative slot leg");
  engine.release(id);
}


void test_narrative_max_slots_and_zero_marker_fallback() {
  {
    Harness h("narrativemax");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(narrative_request(true, false, false, "auto", 1));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "max_slots request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm",
             text_chunk("A [[image: cat]] B [[image: dog]] C", false));
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
        "the first slot beyond max_slots was not dispatched");
    auto slot = h.next_submit(h.image_recv);
    check(slot.has_value() && slot->request_id == id + ":slot:0",
          "the allowed slot child id is wrong");
    check(h.no_submit(h.image_recv),
          "max_slots=1 still dispatched a second visual slot");
    size_t slots = 0;
    size_t prose_bytes = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) ++slots;
      if (e.kind == UnifiedEvent::Kind::kVlmDelta) {
        prose_bytes += e.text.size();
        check(e.text.find("[[") == std::string::npos,
              "a dropped directive leaked into prose");
      }
    }
    check(slots == 1 && prose_bytes == std::string("A  B  C").size(),
          "max_slots stripping or prose output is wrong");
    h.complete(vlm->request_id, "vlm", true, text_result("A B C"));
    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "X"));
    check(engine.wait(id, 5.0), "max_slots request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "max_slots terminal legs are wrong");
    engine.release(id);
  }
  {
    Harness h("narrativefallback");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(narrative_request(true, false, false, "auto", 3));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "fallback request did not reach the VLM");
    if (!vlm) return;
    h.complete(vlm->request_id, "vlm", true,
               text_result("A quiet harbor at dawn."));
    auto slot = h.next_submit(h.image_recv);
    check(slot.has_value() && slot->request_id == id + ":slot:0",
          "the zero-marker fallback slot was not dispatched");
    if (slot) {
      StagePayload p = StagePayload::from_value(slot->data);
      check(p.request.inputs.find("prompt")->as_str() ==
                "A quiet harbor at dawn.",
            "the fallback slot does not use the clean VLM text");
    }
    bool fallback_event = false;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot &&
          e.slot_id == "slot-0" &&
          e.prompt == "A quiet harbor at dawn.") {
        fallback_event = true;
      }
    }
    check(fallback_event, "the fallback visual_slot event is missing");
    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "FB"));
    check(engine.wait(id, 5.0), "fallback request did not complete");
    engine.release(id);
  }
  {
    // Autonomous text-only routing: with allow_text_only=true in auto mode, a
    // zero-marker VLM answer finishes cleanly without dispatching any visual.
    Harness h("narrativeallowtextonly");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };
    StagePayload req = narrative_request(true, true, false, "auto", 2);
    req.request.inputs["narrative"]["allow_text_only"] = Value(true);
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "allow_text_only request did not reach the VLM");
    if (!vlm) return;
    h.complete(vlm->request_id, "vlm", true,
               text_result("sqrt(2) is irrational by integer parity."));
    check(engine.wait(id, 5.0),
          "allow_text_only zero-marker request did not complete immediately");
    size_t visual_slots = 0;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVisualSlot) ++visual_slots;
    }
    check(visual_slots == 0,
          "allow_text_only=true must not dispatch a fallback visual slot");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() && terminal->kind == UnifiedEvent::Kind::kComplete,
          "allow_text_only zero-marker request did not terminate with complete");
    engine.release(id);
  }
}


void test_w6_oneshot_semantics() {
  const std::string kNs01 =
      "用通俗方式讲清黑洞吸积盘和引力透镜，配示意图和动态演示";
  const std::string kNs06 =
      "创作一个3镜头咖啡馆雨夜短片分镜，先讲旁白，再依次生成3个连续画面："
      "镜头1推门进入暖光咖啡馆；镜头2吧台手冲咖啡特写；镜头3窗边望雨景。"
      "保持角色与氛围一致。";

  auto wait_delta_text_w6 = [](EventLog& log, const std::string& needle) {
    wait_until(
        [&log, needle] {
          for (const UnifiedEvent& event : log.snapshot()) {
            if (event.kind == UnifiedEvent::Kind::kVlmDelta &&
                event.text.find(needle) != std::string::npos) {
              return true;
            }
          }
          return false;
        },
        "W6 streamed prose did not reach the event log");
  };
  auto make_w6_request = [&](const std::string& prompt, int max_slots) {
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

  // ---- Part 1: pure classifier cardinality fixes (Bug 1B) ----
  {
    const NarrativeRouteDecision ns06 = narrative_semantic_route(kNs06);
    check(ns06.route == NarrativeRoute::kDynamicVideo &&
              ns06.explicit_decision && !ns06.single_visual &&
              ns06.multi_visual,
          "W6 NS-06 3-shot storyboard must be multi-visual, not single");
    const NarrativeRouteDecision img =
        narrative_semantic_route("画一张示意图");
    check(img.route == NarrativeRoute::kStaticImage && img.single_visual &&
              !img.multi_visual,
          "W6 '画一张示意图' must stay exact-one image");
    const NarrativeRouteDecision en =
        narrative_semantic_route("one clear diagram");
    check(en.route == NarrativeRoute::kStaticImage && en.single_visual &&
              !en.multi_visual,
          "W6 'one clear diagram' must stay exact-one");
    const NarrativeRouteDecision fr =
        narrative_semantic_route("une seule vidéo");
    check(fr.route == NarrativeRoute::kDynamicVideo && fr.single_visual,
          "W6 'une seule vidéo' must stay exact-one video");
    // Frozen suite hold-static-02 counts two piers inside one diagram; the
    // content count must not trigger the multi-shot veto.
    const NarrativeRouteDecision bridge = narrative_semantic_route(
        "用一张清晰的静力结构示意图展示简支桥的桥跨、两个桥墩和向下的载荷，"
        "并用中文简短解释。");
    check(bridge.route == NarrativeRoute::kStaticImage &&
              bridge.single_visual && !bridge.multi_visual,
          "W6 '两个桥墩' content count must not veto the one-diagram request");
    // ASCII word boundary: "shots" inside "screenshots" is not a multi-shot
    // cue and must not veto the explicit one-diagram reading.
    const NarrativeRouteDecision screenshot = narrative_semantic_route(
        "Draw one clear diagram of the app screenshots");
    check(screenshot.route == NarrativeRoute::kStaticImage &&
              screenshot.single_visual && !screenshot.multi_visual,
          "W6 boundary match must not treat 'screenshots' as multi-shot");
    check(is_conversational_or_non_ascii_instruction(kNs01),
          "W6 NS-01 Chinese conversational instruction must be flagged");
    check(!is_conversational_or_non_ascii_instruction("one clear diagram"),
          "W6 English visual instruction must not be flagged");
  }

  // ---- Part 2: pure policy decisions ----
  {
    narrative_policy::SemanticFallbackInput stream;
    stream.at_eof = false;
    stream.decision =
        narrative_semantic_route("Draw exactly one clear diagram.");
    stream.image_enabled = true;
    stream.max_slots = 3;
    check(!narrative_policy::plan_semantic_visual_fallback(stream).has_value(),
          "W6 policy must never plan a semantic slot mid-stream");

    narrative_policy::SemanticFallbackInput eof_static;
    eof_static.at_eof = true;
    eof_static.decision = narrative_semantic_route("one clear diagram");
    eof_static.image_enabled = true;
    eof_static.max_slots = 3;
    eof_static.user_text = "one clear diagram";
    const auto action =
        narrative_policy::plan_semantic_visual_fallback(eof_static);
    check(action.has_value() && action->kind == "image" &&
              action->prompt == "one clear diagram",
          "W6 EOF zero-marker static recovery must use the English instruction");

    narrative_policy::SemanticFallbackInput mixed_complement;
    mixed_complement.at_eof = true;
    mixed_complement.decision = narrative_semantic_route(kNs01);
    mixed_complement.image_enabled = true;
    mixed_complement.video_enabled = true;
    mixed_complement.max_slots = 3;
    mixed_complement.user_text = kNs01;
    mixed_complement.video_slot_count = 1;
    mixed_complement.video_directive_prompts.push_back(
        "A 3D animation of a black hole accretion disk with lensing");
    const auto complement =
        narrative_policy::plan_semantic_visual_fallback(mixed_complement);
    check(complement.has_value() && complement->kind == "image" &&
              complement->prompt ==
                  "A 3D animation of a black hole accretion disk with lensing",
          "W6 mixed complement must use the clean English sibling director "
          "subject, not raw Chinese user text");

    const NarrativeRouteDecision ns06_decision =
        narrative_semantic_route(kNs06);
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns06_decision, "image", "image", true, true, 0) ==
              "image",
          "W6 multi-shot sequence must honor director image kinds");
    const NarrativeRouteDecision one_video =
        narrative_semantic_route("Show one video of an engine.");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", one_video, "image", "image", true, true, 0)
              .empty(),
          "W6 exact-one video route must still suppress a wrong-kind image");

    // W123-2 regression: a nondeterministic director can emit two still
    // markers for a kMixedVisual NS-01 turn and exhaust max_slots=2 before the
    // motion slot. The final budget slot must align to the missing video kind.
    const NarrativeRouteDecision ns01_decision =
        narrative_semantic_route(kNs01);
    check(ns01_decision.route == NarrativeRoute::kMixedVisual &&
              !ns01_decision.multi_visual,
          "W123-2 NS-01 route must be non-multi mixed visual");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns01_decision, "image", "image", true, true, 1,
              /*image_slots=*/1, /*video_slots=*/0, /*max_slots=*/2) ==
              "video",
          "W123-2 mixed final duplicate image must align to video");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns01_decision, "video", "video", true, true, 1, 1, 0,
              2) == "video",
          "W123-2 mixed final video marker must stay video");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns01_decision, "image", "image", true, true, 0, 0, 0,
              2) == "image",
          "W123-2 mixed first image marker must stay image");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns01_decision, "image", "image", true, true, 2, 2, 0,
              3) == "video",
          "W123-2 mixed max_slots=3 last duplicate image must align to video");
    check(narrative_policy::calibrate_narrative_directive(
              "auto", ns01_decision, "image", "image", true, false, 1, 1, 0,
              2) == "image",
          "W123-2 mixed with video stage disabled must keep image");
    check(narrative_policy::resolve_narrative_slot_kind(
              "auto", "visual", true, false) == "image",
          "W6 resolve kind fallback must prefer the enabled image stage");
    check(narrative_policy::compose_continuity_prompt(
              "cat", "off", "anchor", "old", 1) == "cat",
          "W6 continuity off must leave the prompt untouched");

    // Review M1 regression: a non-single dynamic route on an image-only
    // selection (video disabled, image substituted) must be idempotent across
    // the engine's replanning loop: exactly one substitute image.
    {
      narrative_policy::SemanticFallbackInput image_only;
      image_only.at_eof = true;
      image_only.decision = narrative_semantic_route(
          "Demonstrate the diffusion and spread of ink through clear water.");
      image_only.image_enabled = true;
      image_only.video_enabled = false;
      image_only.max_slots = 3;
      image_only.user_text =
          "Demonstrate the diffusion and spread of ink through clear water.";
      int planned = 0;
      int image_count = 0;
      for (int iter = 0; iter < 8; ++iter) {
        image_only.next_slot_index = planned;
        image_only.image_slot_count = image_count;
        const auto action =
            narrative_policy::plan_semantic_visual_fallback(image_only);
        if (!action) break;
        check(action->kind == "image",
              "W6 M1: dynamic route without video must substitute image");
        ++planned;
        ++image_count;
      }
      check(planned == 1,
            "W6 M1: image-substitute EOF fallback must plan exactly one slot");
    }
  }

  // ---- Part 3 (regression a): NS-01 mixed, VLM streams both English
  // directives. slot-0 is the VLM English image prompt, slot-1 the VLM
  // English video prompt; the raw Chinese user text never becomes a slot.
  {
    Harness h("w6aBothDirectives");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id = engine.submit(make_w6_request(kNs01, 3));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W6(a) NS-01 request did not reach the VLM");
    if (!vlm) return;
    const std::string kImageDirective =
        "a labeled diagram of the black hole accretion disk and "
        "gravitational lensing";
    const std::string kVideoDirective =
        "a 3D animation of the accretion disk rotating with lensing";

    h.stream(vlm->request_id, "vlm",
             text_chunk("黑洞是时空曲率极大的天体，连光也无法逃逸。", false));
    wait_delta_text_w6(log, "黑洞是时空");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6(a) semantic layer preempted the VLM before its markers");
    check(h.no_submit(h.image_recv),
          "W6(a) raw Chinese user text was submitted as an image mid-stream");

    h.stream(vlm->request_id, "vlm",
             text_chunk(std::string("Here is the diagram. [[image: ") +
                            kImageDirective + "]]",
                        false));
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
        "W6(a) VLM English image directive was not dispatched");
    auto image = h.next_submit(h.image_recv);
    check(image.has_value() && image->request_id == id + ":slot:0",
          "W6(a) VLM image must be slot-0");
    if (image) {
      StagePayload payload = StagePayload::from_value(image->data);
      check(payload.request.inputs.find("prompt")->as_str() ==
                kImageDirective,
            "W6(a) slot-0 prompt must be the VLM English image directive");
    }

    h.stream(vlm->request_id, "vlm",
             text_chunk(std::string("And the motion. [[video: ") +
                            kVideoDirective + "]]",
                        false));
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 2; },
        "W6(a) VLM English video directive was not dispatched");
    auto video = h.next_submit(h.video_recv);
    check(video.has_value() && video->request_id == id + ":slot:1",
          "W6(a) VLM video must be slot-1");
    if (video) {
      StagePayload payload = StagePayload::from_value(video->data);
      check(payload.request.inputs.find("prompt")->as_str() ==
                kVideoDirective,
            "W6(a) slot-1 prompt must be the VLM English video directive");
    }
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVisualSlot) {
        check(event.prompt != kNs01,
              "W6(a) a visual slot carried the raw Chinese user_text");
      }
    }

    h.complete(vlm->request_id, "vlm", true,
               text_result("黑洞是时空曲率极大的天体，连光也无法逃逸。"));
    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "W6AIMG"));
    h.complete(id + ":slot:1", "video", true,
               artifact_result("video", "video/mp4", "W6AVID"));
    check(engine.wait(id, 5.0), "W6(a) request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 2,
          "W6(a) terminal must carry exactly the VLM image and video legs");
    engine.release(id);
  }

  // ---- Part 4 (regression c): NS-03 explicit Chinese diagram, VLM omits
  // all markers. EOF recovery still dispatches the exact requested image
  // modality (the frozen eight-miss recovery contract).
  {
    Harness h("w6cZeroMarkerDiagram");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string kDiagramRequest =
        "画一张清晰的双层住宅剖面示意图，标出客厅、楼梯、卧室和承重墙。";
    const std::string kCleanProse = "这是一个双层住宅的剖面布局，客厅在下层。";
    const std::string id =
        engine.submit(make_w6_request(kDiagramRequest, 2));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W6(c) diagram request did not reach the VLM");
    if (!vlm) return;
    h.stream(vlm->request_id, "vlm", text_chunk(kCleanProse, false));
    wait_delta_text_w6(log, "双层住宅");
    check(count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 0,
          "W6(c) zero-marker request must stay silent during the stream");
    check(h.no_submit(h.image_recv),
          "W6(c) no image slot may be submitted before VLM EOF");

    h.complete(vlm->request_id, "vlm", true, text_result(kCleanProse));
    auto image = h.next_submit(h.image_recv);
    check(image.has_value() && image->request_id == id + ":slot:0",
          "W6(c) EOF must recover the missing image slot");
    if (image) {
      StagePayload payload = StagePayload::from_value(image->data);
      check(payload.request.inputs.find("prompt")->as_str() == kCleanProse,
            "W6(c) recovery prompt must be the clean VLM prose");
    }
    bool image_event = false;
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVisualSlot &&
          event.slot_id == "slot-0") {
        image_event = event.stage_id == std::string(kImageStageId);
      }
    }
    check(image_event, "W6(c) recovered slot must be the requested image kind");
    check(h.no_submit(h.video_recv),
          "W6(c) diagram route must not recover a video slot");

    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "W6CIMG"));
    check(engine.wait(id, 5.0), "W6(c) request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "W6(c) terminal must carry exactly one image leg");
    engine.release(id);
  }

  // ---- Part 5 (regression d): NS-06 Chinese 3-shot storyboard with
  // "创作一个3镜头...". single_visual is false; three director image
  // keyframes become slot-0/1/2 and none is dropped or modality-aligned.
  {
    Harness h("w6dStoryboard3");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id = engine.submit(make_w6_request(kNs06, 3));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W6(d) NS-06 request did not reach the VLM");
    if (!vlm) return;
    const std::string kShots[3] = {
        "shot 1: pushing open the door into a warm-lit cafe on a rainy night",
        "shot 2: close-up of the barista pouring over coffee",
        "shot 3: window seat looking out at the rain over the street",
    };
    h.stream(vlm->request_id, "vlm",
             text_chunk("雨夜的咖啡馆里，暖光透过玻璃窗。", false));
    wait_delta_text_w6(log, "雨夜的咖啡馆");
    for (int i = 0; i < 3; ++i) {
      h.stream(vlm->request_id, "vlm",
               text_chunk(std::string("镜头") + std::to_string(i + 1) +
                              "：[[image: " + kShots[i] + "]]",
                          false));
    }
    wait_until(
        [&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 3; },
        "W6(d) the three storyboard shots were not all dispatched");
    for (int i = 0; i < 3; ++i) {
      auto shot = h.next_submit(h.image_recv);
      check(shot.has_value() &&
                shot->request_id == id + ":slot:" + std::to_string(i),
            ("W6(d) storyboard slot-" + std::to_string(i) +
             " child id is wrong")
                .c_str());
      if (shot) {
        StagePayload payload = StagePayload::from_value(shot->data);
        check(payload.request.inputs.find("prompt")->as_str() == kShots[i],
              ("W6(d) storyboard slot-" + std::to_string(i) +
               " lost its director prompt")
                  .c_str());
      }
    }
    check(h.no_submit(h.video_recv),
          "W6(d) multi-shot image keyframes must not be aligned to video");
    size_t slot_events = 0;
    for (const UnifiedEvent& event : log.snapshot()) {
      if (event.kind == UnifiedEvent::Kind::kVisualSlot) {
        ++slot_events;
        check(event.stage_id == std::string(kImageStageId),
              "W6(d) every storyboard slot must be an image keyframe");
      }
    }
    check(slot_events == 3, "W6(d) exactly three visual_slot events expected");

    h.complete(vlm->request_id, "vlm", true,
               text_result("雨夜的咖啡馆里，暖光透过玻璃窗。"));
    for (int i = 0; i < 3; ++i) {
      h.complete(id + ":slot:" + std::to_string(i), "image", true,
                 artifact_result("image", "image/png",
                                 std::string("W6D") + std::to_string(i)));
    }
    check(engine.wait(id, 5.0), "W6(d) storyboard request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 3,
          "W6(d) terminal must carry all three storyboard legs");
    engine.release(id);
  }

  // ---- Part 5b (adversarial-review M1): image-only modality selection with
  // a dynamic-route prompt and zero markers. The video route degrades to the
  // enabled image stage; the EOF replanning loop must recover exactly one
  // image (planner idempotency), never max_slots duplicate substitutes.
  {
    Harness h("w6gImageOnlyDynamic");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string kMotionPrompt =
        "Demonstrate the diffusion and spread of ink through clear water.";
    StagePayload req = narrative_request(true, false, false, "auto", 3);
    Value::Array messages;
    Value::Map user_message;
    user_message["role"] = Value("user");
    user_message["content"] = Value(kMotionPrompt);
    messages.push_back(Value(std::move(user_message)));
    req.request.inputs["messages"] = Value(std::move(messages));
    req.request.inputs["narrative"]["allow_text_only"] = Value(true);
    const std::string id = engine.submit(std::move(req));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "W6(g) image-only request did not reach the VLM");
    if (!vlm) return;

    h.complete(vlm->request_id, "vlm", true,
               text_result("Ink spreads through clear water in soft plumes."));
    auto image0 = h.next_submit(h.image_recv);
    check(image0.has_value() && image0->request_id == id + ":slot:0",
          "W6(g) substitute image slot-0 was not dispatched");
    if (image0) {
      StagePayload payload = StagePayload::from_value(image0->data);
      check(payload.request.inputs.find("prompt")->as_str() == kMotionPrompt,
            "W6(g) substitute image prompt must be the user motion request");
    }
    check(h.no_submit(h.image_recv),
          "W6(g) non-idempotent fallback dispatched duplicate image slots");
    check(h.no_submit(h.video_recv),
          "W6(g) image-only selection must not submit a video slot");

    h.complete(id + ":slot:0", "image", true,
               artifact_result("image", "image/png", "W6GIMG"));
    check(engine.wait(id, 5.0), "W6(g) image-only request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal.has_value() &&
              terminal->kind == UnifiedEvent::Kind::kComplete &&
              terminal->legs.is_array() &&
              terminal->legs.as_array().size() == 1,
          "W6(g) terminal must carry exactly one image leg");
    engine.release(id);
  }

  // ---- Part 6: zero-regression sweep over ALL 40 frozen suite cases.
  // The full sealed route/explicit/single table is asserted in
  // test_narrative_semantic_route_corpus; this sweep re-checks the class
  // invariants after the cardinality refinement and prints a count.
  {
    std::ifstream suite_file("benchmarks/ns03-routing/suite.json");
    check(suite_file.good(), "W6 sweep: suite.json is readable from cwd");
    if (suite_file.good()) {
      json suite = json::parse(suite_file);
      size_t case_count = 0;
      size_t visual_count = 0;
      for (const auto& case_value : suite["cases"]) {
        ++case_count;
        const std::string case_id = case_value["id"].get<std::string>();
        const std::string prompt = case_value["prompt"].get<std::string>();
        const std::string cls = case_value.value("class", std::string());
        const NarrativeRouteDecision decision =
            narrative_semantic_route(prompt);
        if (cls == "static") {
          ++visual_count;
          check(decision.route == NarrativeRoute::kStaticImage &&
                    decision.explicit_decision && decision.single_visual,
                ("W6 40-suite static regression for " + case_id).c_str());
        } else if (cls == "dynamic") {
          ++visual_count;
          check(decision.route == NarrativeRoute::kDynamicVideo &&
                    decision.explicit_decision && decision.single_visual,
                ("W6 40-suite dynamic regression for " + case_id).c_str());
        } else {
          check(decision.route == NarrativeRoute::kTextOnly,
                ("W6 40-suite text/followup route regression for " + case_id)
                    .c_str());
        }
      }
      check(case_count == 40, "W6 sweep must cover exactly 40 suite cases");
      check(visual_count == 20, "W6 sweep must cover 20 visual cases");
      std::cout << "W6_SUITE_SWEEP cases=" << case_count
                << " visual=" << visual_count << " OK\n";
    }
  }
}


void test_narrative_cancel_aborts_slots_and_tts() {
  Harness h("narrativecancel");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(narrative_request(true, false, true, "auto", 3, true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "cancel request did not reach the VLM");
  if (!vlm) return;
  h.stream(vlm->request_id, "vlm",
           text_chunk("A lantern. [[image: a red lantern]]", false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
             "cancel request never opened a slot");
  auto slot = h.next_submit(h.image_recv);
  auto tts = h.next_submit(h.tts_recv);
  check(slot.has_value() && tts.has_value(),
        "cancel request did not start its slot and tts legs");

  check(engine.cancel(id), "cancel rejected an active narrative request");
  check(h.wait_abort_on(h.image_recv, id + ":slot:0"),
        "cancel did not abort the narrative slot child");
  if (tts) {
    check(h.wait_abort_on(h.tts_recv, tts->request_id),
          "cancel did not abort the streaming TTS leg");
    h.complete(tts->request_id, "tts", false, Value(),
               std::string("request aborted"));
  }
  if (slot) {
    h.complete(slot->request_id, "image", false, Value(),
               std::string("request aborted"));
  }
  h.complete(vlm->request_id, "vlm", false, Value(),
             std::string("request aborted"));
  check(engine.wait(id, 5.0), "cancelled narrative request did not settle");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kCancelled &&
            log.terminal_count(id) == 1,
        "cancelled narrative request did not produce one cancelled terminal");
  bool cancelled_slot_aborted = false;
  if (terminal && terminal->legs.is_array()) {
    for (const Value& leg : terminal->legs.as_array()) {
      if (leg.find("slot_id") != nullptr &&
          leg.find("slot_id")->as_str() == "slot-0") {
        cancelled_slot_aborted = leg.find("state")->as_str() == "aborted";
      }
    }
  }
  check(cancelled_slot_aborted,
        "cancelled public terminal omitted the finalized aborted slot");
  check(engine.in_flight() == 0,
        "in_flight nonzero after narrative cancel");
  engine.release(id);
}


void test_narrative_unterminated_directive_never_reaches_tts() {
  Harness h("narrativeunterminatedtts");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(narrative_request(true, false, true, "auto", 1, true));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "unterminated narrative request did not reach VLM");
  const std::string raw = "开场。\n[[image: unfinished black-hole diagram";
  h.stream(vlm->request_id, "vlm", text_chunk(raw, false));
  h.complete(vlm->request_id, "vlm", true, text_result(raw));
  auto tts = h.next_submit(h.tts_recv);
  check(tts.has_value(), "clean narration before EOF did not reach TTS");
  if (tts) {
    const StagePayload payload = StagePayload::from_value(tts->data);
    check(payload.request.inputs.find("text")->as_str() == "开场。",
          "an unterminated directive leaked into native TTS");
    Value::Map extra;
    extra["streamed"] = Value(true);
    h.complete(tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav",
                               audio::wav_from_pcm16("PCMM", 24000), extra));
  }
  check(h.no_submit(h.tts_recv), "EOF created a TTS leg for a partial directive");
  auto fallback = h.next_submit(h.image_recv);
  check(fallback.has_value(), "clean-prefix narrative fallback did not start");
  if (fallback) {
    h.complete(fallback->request_id, "image", true,
               artifact_result("image", "image/png", "EOF"));
  }
  check(engine.wait(id, 5.0), "unterminated directive did not settle cleanly");
  std::string public_text;
  for (const UnifiedEvent& event : log.snapshot()) {
    if (event.kind == UnifiedEvent::Kind::kVlmDelta) public_text += event.text;
    check(event.text.find("[[image:") == std::string::npos,
          "unterminated directive leaked into a public event");
  }
  const auto terminal = log.terminal_for(id);
  check(public_text == "开场。\n" && terminal &&
            terminal->kind == UnifiedEvent::Kind::kComplete &&
            terminal->text == public_text,
        "EOF did not preserve exactly the clean narration prefix");
  engine.release(id);
}


void test_narrative_eof_and_terminal_result() {
  {
    Harness h("narrativeeof");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(narrative_request(true, false, false, "auto", 3));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "EOF request did not reach the VLM");
    if (!vlm) return;
    const std::string full = "The list ends here [";
    h.stream(vlm->request_id, "vlm", text_chunk(full, false));
    h.complete(vlm->request_id, "vlm", true, text_result(full));
    // No directive was seen, so the contract fallback renders slot-0.
    auto slot = h.next_submit(h.image_recv);
    check(slot.has_value(), "the fallback slot did not start");
    if (slot) {
      h.complete(slot->request_id, "image", true,
                 artifact_result("image", "image/png", "EOF"));
    }
    check(engine.wait(id, 5.0), "EOF request did not complete");
    std::string emitted;
    for (const UnifiedEvent& e : log.snapshot()) {
      if (e.kind == UnifiedEvent::Kind::kVlmDelta) emitted += e.text;
    }
    check(emitted == full,
          "the parser's held EOF suffix was dropped from the prose stream");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
          "EOF request did not end complete");
    if (terminal) {
      check(terminal->text == full, "terminal text lost the held suffix");
      const Value* text = terminal->result.find("text");
      check(text != nullptr && text->is_str() && text->as_str() == full,
            "terminal result text is not the clean prose");
    }
    engine.release(id);
  }
  {
    Harness h("narrativedironly");
    UnifiedEngine engine(h.coordinator, h.mixed_config());
    h.start_pump();
    EventLog log;
    engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
    engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

    const std::string id =
        engine.submit(narrative_request(true, false, false, "auto", 3));
    auto vlm = h.next_submit(h.vlm_recv);
    check(vlm.has_value(), "directive-only request did not reach the VLM");
    if (!vlm) return;
    const std::string full = "[[image: a red fox]]";
    h.stream(vlm->request_id, "vlm", text_chunk(full, false));
    wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
               "the directive-only slot was not dispatched");
    auto slot = h.next_submit(h.image_recv);
    check(slot.has_value() && slot->request_id == id + ":slot:0",
          "the directive-only slot child id is wrong");
    h.complete(vlm->request_id, "vlm", true, text_result(full));
    check(h.no_submit(h.image_recv),
          "the completion re-parsed the streamed directive and dispatched twice");
    size_t slots = count_kind(log, UnifiedEvent::Kind::kVisualSlot);
    check(slots == 1, "the streamed directive was dispatched twice");
    if (slot) {
      h.complete(slot->request_id, "image", true,
                 artifact_result("image", "image/png", "DIR"));
    }
    check(engine.wait(id, 5.0), "directive-only request did not complete");
    const auto terminal = log.terminal_for(id);
    check(terminal && terminal->kind == UnifiedEvent::Kind::kComplete,
          "directive-only request did not end complete");
    if (terminal) {
      check(terminal->text.empty(), "terminal text kept a raw directive");
      const Value* text = terminal->result.find("text");
      check(text != nullptr && text->is_str() &&
                text->as_str().find("[[") == std::string::npos,
            "terminal result leaked a raw directive to the wire");
    }
    engine.release(id);
  }
}


void test_narrative_vlm_failure_aborts_slots() {
  Harness h("narrativevlmfail");
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  h.start_pump();
  EventLog log;
  engine.on_event = [&](const UnifiedEvent& e) { log.add(e); };
  engine.on_terminal = [&](const UnifiedEvent& e) { log.finish(e); };

  const std::string id =
      engine.submit(narrative_request(true, false, false, "auto", 3));
  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "failure request did not reach the VLM");
  if (!vlm) return;
  h.stream(vlm->request_id, "vlm",
           text_chunk("A lantern. [[image: a red lantern]]", false));
  wait_until([&] { return count_kind(log, UnifiedEvent::Kind::kVisualSlot) == 1; },
             "failure request never opened a slot");
  auto slot = h.next_submit(h.image_recv);
  check(slot.has_value(), "failure request did not start its slot");
  h.complete(vlm->request_id, "vlm", false, Value(), std::string("vlm down"));
  check(h.wait_abort_on(h.image_recv, id + ":slot:0"),
        "a VLM failure did not abort the running slot child");
  if (slot) {
    h.complete(slot->request_id, "image", false, Value(),
               std::string("request aborted"));
  }
  check(engine.wait(id, 5.0), "failed narrative request did not settle");
  const auto terminal = log.terminal_for(id);
  check(terminal && terminal->kind == UnifiedEvent::Kind::kError,
        "failed narrative request did not end in an error terminal");
  bool error_slot_aborted = false;
  if (terminal && terminal->legs.is_array()) {
    for (const Value& leg : terminal->legs.as_array()) {
      if (leg.find("slot_id") != nullptr &&
          leg.find("slot_id")->as_str() == "slot-0") {
        error_slot_aborted = leg.find("state")->as_str() == "aborted";
      }
    }
  }
  check(error_slot_aborted,
        "failed public terminal omitted the finalized aborted slot");
  check(engine.in_flight() == 0,
        "in_flight nonzero after a failed narrative request");
  const auto failed_legs = engine.legs_snapshot(id);
  bool failed_slot_aborted = false;
  for (const LegSnapshot& leg : failed_legs) {
    if (leg.slot_id == "slot-0") {
      failed_slot_aborted = leg.state == LegState::kAborted;
    }
  }
  check(failed_slot_aborted,
        "VLM failure left a running narrative slot in the finalized request");
  engine.release(id);
}


std::string lower_header(const std::map<std::string, std::string>& headers,
                         const std::string& name) {
  for (const auto& [key, value] : headers) {
    std::string lower = key;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    if (lower == name) return value;
  }
  return {};
}


void test_public_http_visual_render() {
  Harness h("visualrender");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "visual render server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });
  const std::string base =
      "http://127.0.0.1:" + std::to_string(api.bound_port());

  auto post = [&](const nlohmann::json& body) {
    test_http::HttpRequest request;
    request.url = base + "/v1/visual/render";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{10000};
    return test_http::perform(request);
  };
  auto status_of = [&](const nlohmann::json& body) {
    try {
      post(body);
    } catch (const client::Error& exc) {
      return exc.status();
    }
    return 200;
  };

  {
    auto future = std::async(std::launch::async, [&] {
      return post({{"kind", "image"},
                   {"prompt", "a red fox in snow"},
                   {"steps", 4},
                   {"size", "512x512"}});
    });
    auto submit = h.next_submit(h.image_recv);
    check(submit.has_value(), "image render did not reach the image stage");
    if (submit) {
      StagePayload p = StagePayload::from_value(submit->data);
      check(p.request.inputs.find("prompt")->as_str() ==
                "a red fox in snow" &&
                p.request.inputs.find("steps")->as_int() == 4,
            "image render inputs were not forwarded");
      h.complete(submit->request_id, "image", true,
                 artifact_result("image", "image/png", "PNGBYTES"));
    }
    const auto response = future.get();
    check(response.status == 200 && response.body == "PNGBYTES",
          "image render did not return the raw PNG bytes");
    check(lower_header(response.headers, "content-type") == "image/png" &&
              lower_header(response.headers, "x-umminfer-kind") == "image",
          "image render response headers are wrong");
  }
  {
    auto future = std::async(std::launch::async, [&] {
      return post({{"kind", "video"},
                   {"prompt", "waves at dusk"},
                   {"num_frames", 13},
                   {"fps", 16},
                   {"guidance_scale", 5.0}});
    });
    auto submit = h.next_submit(h.video_recv);
    check(submit.has_value(), "video render did not reach the video stage");
    if (submit) {
      StagePayload p = StagePayload::from_value(submit->data);
      check(p.request.inputs.find("prompt")->as_str() == "waves at dusk" &&
                p.request.inputs.find("num_frames")->as_int() == 13 &&
                p.request.inputs.find("fps")->as_int() == 16 &&
                p.request.inputs.find("guidance_scale")->as_double() == 5.0,
            "video render inputs were not forwarded");
      h.complete(submit->request_id, "video", true,
                 artifact_result("video", "video/mp4", "MP4BYTES"));
    }
    const auto response = future.get();
    check(response.status == 200 && response.body == "MP4BYTES",
          "video render did not return the raw MP4 bytes");
    check(lower_header(response.headers, "content-type") == "video/mp4" &&
              lower_header(response.headers, "x-umminfer-kind") == "video",
          "video render response headers are wrong");
  }
  check(status_of({{"kind", "image"}}) == 400,
        "visual render without a prompt must return 400");
  check(status_of({{"kind", "image"}, {"prompt", ""}}) == 400,
        "visual render with an empty prompt must return 400");
  check(status_of({{"kind", "audio"}, {"prompt", "x"}}) == 400,
        "visual render with an unknown kind must return 400");
  check(status_of({{"kind", "image"}, {"prompt", "x"}, {"nope", 1}}) == 400,
        "visual render with an unknown field must return 400");
  check(status_of({{"kind", "image"}, {"prompt", "x"}, {"num_frames", 13}}) ==
            400,
        "visual render with a video field on kind image must return 400");
  // Native I2V: a valid image data URL on kind video reaches the video stage
  // with inputs["image"] forwarded.
  {
    const std::string i2v_image =
        "data:image/png;base64," + util::base64_encode("first-frame-png");
    auto future = std::async(std::launch::async, [&] {
      return post({{"kind", "video"},
                   {"prompt", "animate the fox"},
                   {"image", i2v_image}});
    });
    auto submit = h.next_submit(h.video_recv);
    check(submit.has_value(), "I2V video render did not reach the video stage");
    if (submit) {
      StagePayload p = StagePayload::from_value(submit->data);
      check(p.request.inputs.find("image") != nullptr &&
                p.request.inputs.find("image")->as_str() == i2v_image,
            "I2V video render did not forward inputs[\"image\"]");
      h.complete(submit->request_id, "video", true,
                 artifact_result("video", "video/mp4", "I2VMP4"));
    }
    const auto response = future.get();
    check(response.status == 200 && response.body == "I2VMP4" &&
              lower_header(response.headers, "content-type") == "video/mp4",
          "I2V video render did not return video/mp4");
  }
  check(status_of({{"kind", "video"}, {"prompt", "x"},
                   {"image", "data:image/png;base64,AA"}}) == 400,
        "visual render with an invalid image on kind video must return 400");
  check(status_of({{"kind", "video"}, {"prompt", "x"},
                   {"image", "not-a-data-url"}}) == 400,
        "visual render with a non-data-URL image on kind video must return 400");
  check(status_of({{"kind", "image"}, {"prompt", "x"}, {"steps", 0}}) == 400,
        "visual render with steps=0 must return 400");
  check(status_of({{"kind", "video"}, {"prompt", "x"},
                   {"guidance_scale", -1.0}}) == 400,
        "visual render with a negative guidance must return 400");

  api.stop();
  server_thread.join();

  // No registered stage answers 501.
  Harness h2("visualnostage");
  ApiConfig config2;
  config2.host = "127.0.0.1";
  config2.port = 0;
  config2.model = "qwen3-unified";
  OpenAIApi api2(h2.coordinator, config2);
  UnifiedEngine engine2(h2.coordinator, UnifiedConfig{});
  api2.set_unified_engine(engine2, "vlm");
  check(api2.bind(), "no-stage visual server did not bind");
  h2.start_pump();
  std::thread server2([&] { api2.listen(); });
  auto status2 = [&](const nlohmann::json& body) {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api2.bound_port()) +
                  "/v1/visual/render";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    try {
      test_http::perform(request);
    } catch (const client::Error& exc) {
      return exc.status();
    }
    return 200;
  };
  check(status2({{"kind", "image"}, {"prompt", "x"}}) == 501,
        "image render without an image stage must return 501");
  check(status2({{"kind", "video"}, {"prompt", "x"}}) == 501,
        "video render without a video stage must return 501");
  api2.stop();
  server2.join();
}


void test_public_http_narrative_validation() {
  Harness h("narrativevalidate");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 5.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "narrative validation server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  auto status_of = [&](const nlohmann::json& extra) {
    nlohmann::json body = {
        {"model", "qwen3-unified"},
        {"messages", nlohmann::json::array(
                         {nlohmann::json{{"role", "user"}, {"content", "hi"}}})}};
    for (auto it = extra.begin(); it != extra.end(); ++it) {
      body[it.key()] = it.value();
    }
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    try {
      test_http::perform(request);
    } catch (const client::Error& exc) {
      return exc.status();
    }
    return 200;
  };
  const nlohmann::json enabled = {{"enabled", true}};
  check(status_of({{"stream", true},
                   {"narrative", "not-an-object"}}) == 400,
        "a non-object narrative must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", {{"enabled", "yes"}}}}) == 400,
        "a non-boolean narrative.enabled must return 400");
  check(status_of({{"stream", false},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", enabled}}) == 400,
        "narrative without stream=true must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text"})},
                   {"narrative", enabled}}) == 400,
        "narrative without a visual modality must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", {{"enabled", true},
                                  {"visual_mode", "video"}}}}) == 400,
        "narrative visual_mode=video without video must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", {{"enabled", true}, {"visual_mode", "bogus"}}}}) ==
            400,
        "an unknown narrative.visual_mode must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", {{"enabled", true}, {"max_slots", 0}}}}) == 400,
        "narrative.max_slots=0 must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text", "image"})},
                   {"narrative", {{"enabled", true}, {"max_slots", 7}}}}) == 400,
        "narrative.max_slots=7 must return 400");
  check(status_of({{"stream", true},
                   {"modalities", nlohmann::json::array({"text"})},
                   {"image", {{"size", "512x512"}}},
                   {"narrative", enabled}}) == 400,
        "narrative must require image/video in modalities, not just an image object");

  api.stop();
  server_thread.join();
}


void test_public_http_narrative_sse() {
  Harness h("narrativesse");
  ApiConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model = "qwen3-unified";
  config.request_timeout_s = 10.0;
  OpenAIApi api(h.coordinator, config);
  UnifiedEngine engine(h.coordinator, h.mixed_config());
  api.set_unified_engine(engine, "vlm");
  check(api.bind(), "narrative SSE server did not bind");
  h.start_pump();
  std::thread server_thread([&] { api.listen(); });

  nlohmann::json body = {
      {"model", "qwen3-unified"},
      {"messages", nlohmann::json::array(
                       {nlohmann::json{{"role", "user"},
                                       {"content", "tell a story"}}})},
      {"stream", true},
      {"modalities", nlohmann::json::array({"text", "image", "audio"})},
      {"audio", {{"voice", "Tina"}, {"format", "wav"}, {"stream", true}}},
      {"narrative", {{"enabled", true},
                     {"visual_mode", "auto"},
                     {"max_slots", 2}}}};
  auto future = std::async(std::launch::async, [&] {
    test_http::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(api.bound_port()) +
                  "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace("Content-Type", "application/json");
    request.timeout = client::Milliseconds{15000};
    return test_http::perform(request);
  });

  auto vlm = h.next_submit(h.vlm_recv);
  check(vlm.has_value(), "narrative SSE request did not reach the VLM");
  if (!vlm) {
    api.stop();
    server_thread.join();
    return;
  }
  const std::string vlm_id = vlm->request_id;
  h.stream(vlm_id, "vlm",
           text_chunk("A hooded traveler walks north. "
                      "[[image: a hooded traveler under a pale moon]]",
                      false));
  auto slot = h.next_submit(h.image_recv);
  check(slot.has_value() && slot->request_id == vlm_id + ":slot:0",
        "the HTTP narrative slot was not dispatched with <request>:slot:0");
  if (slot) {
    h.complete(slot->request_id, "image", true,
               artifact_result("image", "image/png", "SSEIMG"));
  }
  auto tts = h.next_submit(h.tts_recv);
  check(tts.has_value(), "HTTP narrative did not start streaming TTS");
  if (tts) {
    Value::Map chunk;
    chunk["audio"] = Value::bin(std::string(16, '\x03'));
    chunk["index"] = Value(int64_t{0});
    h.stream(tts->request_id, "tts", Value(std::move(chunk)));
    Value::Map extra;
    extra["streamed"] = Value(true);
    h.complete(tts->request_id, "tts", true,
               artifact_result("audio", "audio/wav", std::string(8, '\x04'),
                               extra));
  }
  h.complete(vlm_id, "vlm", true,
             text_result("A hooded traveler walks north."));
  const auto response = future.get();
  api.stop();
  server_thread.join();
  check(response.status == 200 && occurrences(response.body, "[DONE]") == 1,
        "narrative SSE did not end with one [DONE]");

  size_t visual_slot_frames = 0;
  size_t clean_deltas = 0;
  bool slot_frame_ok = false;
  bool audio_pcm = false;
  bool image_tagged = false;
  bool terminal_ok = false;
  int64_t last_seq = -1;
  for (const std::string& payload : sse_data_payloads(response.body)) {
    const json frame = json::parse(payload);
    if (!frame.contains("unified")) continue;
    const json& unified = frame["unified"];
    const int64_t seq = unified["seq"].get<int64_t>();
    check(seq == last_seq + 1, "HTTP narrative seq is not gap-free");
    last_seq = seq;
    const std::string kind = unified["kind"].get<std::string>();
    if (kind == "vlm_delta") {
      ++clean_deltas;
      check(unified["text"].get<std::string>().find("[[") == std::string::npos,
            "HTTP vlm_delta leaked a directive");
    } else if (kind == "visual_slot") {
      ++visual_slot_frames;
      slot_frame_ok =
          unified["stage"].get<std::string>() == "image" &&
          unified["slot_id"].get<std::string>() == "slot-0" &&
          unified["slot_index"].get<int64_t>() == 0 &&
          unified["media_type"].get<std::string>() == "image" &&
          unified["prompt"].get<std::string>() ==
              "a hooded traveler under a pale moon" &&
          unified.contains("text_offset");
    } else if (kind == "artifact") {
      const json& artifact = unified["artifact"];
      if (artifact.value("mime_type", std::string()) == "audio/pcm") {
        audio_pcm = true;
      }
      if (artifact.value("media_type", std::string()) == "image") {
        image_tagged = artifact.value("slot_id", std::string()) == "slot-0" &&
                       artifact.value("slot_index", int64_t{-1}) == 0;
      }
    } else if (kind == "complete") {
      terminal_ok = unified.contains("legs") &&
                    unified["legs"].size() == 2;
    }
  }
  check(visual_slot_frames == 1 && clean_deltas == 1 && slot_frame_ok,
        "HTTP narrative visual_slot frame does not match the wire contract");
  check(audio_pcm, "HTTP narrative did not stream audio/pcm concurrently");
  check(image_tagged, "HTTP narrative image artifact lacks slot attribution");
  check(terminal_ok, "HTTP narrative terminal legs array is wrong");
  wait_until([&] { return engine.in_flight() == 0; },
             "narrative SSE request stayed in flight");
}


}  // namespace uctest
}  // namespace umminfer
