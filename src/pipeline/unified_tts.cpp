// SPDX-License-Identifier: Apache-2.0
// Optional-output subsystem: TTS sentence buffering, CJK/punctuation
// segmentation dispatch, voice stage fan-out, streamed audio chunk assembly,
// single-shot leg submission, artifact emission and leg lifecycle settlement.
//
// Every definition here is a UnifiedEngine private member function declared in
// include/umminfer/pipeline/unified.hpp. Splitting the definitions across
// translation units changes no visibility or behavior.
#include "umminfer/pipeline/unified.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pipeline/unified_schema.hpp"
#include "umminfer/obs/behavior_evidence.hpp"
#include "umminfer/obs/metrics.hpp"
#include "umminfer/pipeline/sentence_split.hpp"

namespace umminfer {
namespace {

// ASCII whitespace trim used before a TTS sentence is dispatched.
std::string trim_ascii_ws(std::string_view text) {
  const size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const size_t last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

}  // namespace

std::vector<LegSnapshot> UnifiedEngine::legs_snapshot_locked(
    const Record& record) const {
  std::vector<LegSnapshot> out;
  if (record.has_audio) {
    out.push_back({UnifiedModality::kAudio, kAsrStageId, record.asr_state,
                   record.asr_error, {}});
  }
  out.push_back({UnifiedModality::kText, kVlmStageId, record.vlm_state,
                 record.vlm_error, {}});
  if (record.image_leg.enabled && !record.narrative_enabled) {
    out.push_back({record.image_leg.modality, record.image_leg.stage_id,
                   record.image_leg.state, record.image_leg.error, {}});
  }
  if (record.tts_enabled) {
    LegState tts_state = LegState::kPending;
    if (record.tts_failed) {
      tts_state = LegState::kFailed;
    } else if (record.tts_legs.empty()) {
      tts_state = record.phase == Phase::kDone && record.cancel_requested
                      ? LegState::kAborted
                      : LegState::kPending;
    } else {
      bool any_running = false;
      bool all_aborted = true;
      for (const OutputLeg& leg : record.tts_legs) {
        if (leg.state == LegState::kRunning || leg.state == LegState::kPending) {
          any_running = true;
        }
        if (leg.state != LegState::kAborted) all_aborted = false;
      }
      tts_state = any_running ? LegState::kRunning
                : all_aborted ? LegState::kAborted
                              : LegState::kCompleted;
    }
    out.push_back({UnifiedModality::kAudio, kTtsStageId, tts_state,
                   record.tts_failed ? record.tts_error : std::string{}, {}});
  }
  if (record.video_leg.enabled && !record.narrative_enabled) {
    out.push_back({record.video_leg.modality, record.video_leg.stage_id,
                   record.video_leg.state, record.video_leg.error, {}});
  }
  for (const OutputLeg& leg : record.slot_legs) {
    out.push_back({leg.modality, leg.stage_id, leg.state, leg.error,
                   leg.slot_id});
  }
  return out;
}

void UnifiedEngine::trace_legs_locked(const std::string& request_id,
                                      const char* phase,
                                      const Record& record) const {
  if (!obs::Metrics::instance().trace_enabled()) return;
  const std::vector<LegSnapshot> legs = legs_snapshot_locked(record);
  std::vector<obs::TraceLegSnapshot> out;
  out.reserve(legs.size());
  for (const LegSnapshot& leg : legs) {
    out.push_back({to_string(leg.modality), leg.stage_id, to_string(leg.state),
                   leg.error});
  }
  obs::Metrics::instance().trace_legs_snapshot(request_id, phase, out);
}

std::vector<LegSnapshot> UnifiedEngine::legs_snapshot(
    const std::string& request_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = records_.find(request_id);
  if (it == records_.end()) return {};
  return legs_snapshot_locked(it->second);
}
bool UnifiedEngine::release(const std::string& request_id) {
  std::vector<std::string> child_ids;
  bool removed = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = records_.find(request_id);
    if (it == records_.end()) return false;
    if (!it->second.vlm_id.empty()) {
      child_ids.push_back(it->second.vlm_id);
      if (it->second.vlm_id != request_id) {
        child_to_unified_.erase(it->second.vlm_id);
      }
    }
    it->second.for_each_single_output_leg([&](const OutputLeg& leg) {
      if (leg.submitted) {
        child_ids.push_back(leg.child_id);
        child_to_unified_.erase(leg.child_id);
      }
    });
    for (const OutputLeg& leg : it->second.slot_legs) {
      if (leg.submitted) {
        child_ids.push_back(leg.child_id);
        child_to_unified_.erase(leg.child_id);
      }
    }
    for (const OutputLeg& leg : it->second.tts_legs) {
      if (leg.submitted) {
        child_ids.push_back(leg.child_id);
        child_to_unified_.erase(leg.child_id);
      }
    }
    records_.erase(it);
    for (auto queue_it = admission_.begin(); queue_it != admission_.end();
         ++queue_it) {
      if (*queue_it == request_id) {
        admission_.erase(queue_it);
        break;
      }
    }
    obs::Metrics::instance().queue_depth("unified_admission", admission_.size());
    removed = true;
  }
  coordinator_.release(request_id);
  for (const std::string& id : child_ids) {
    if (!id.empty()) coordinator_.release(id);
  }
  return removed;
}

void UnifiedEngine::submit_single_output_leg_locked(
    const std::string& request_id, Record& record, OutputLeg& leg,
    const char* suffix, Value inputs) {
  leg.child_id = request_id + suffix;
  child_to_unified_[leg.child_id] = request_id;
  StagePayload payload;
  payload.request_id = leg.child_id;
  payload.request.inputs = std::move(inputs);
  payload.request.params = record.vlm_params;
  payload.request.params.erase(obs::kBehaviorLogprobsParam);
  payload.request.params.erase(obs::kBehaviorNarrativeParam);
  payload.request.metadata = record.vlm_metadata;
  leg.submitted = true;
  leg.state = LegState::kRunning;
  leg.started = std::chrono::steady_clock::now();
  try {
    coordinator_.submit(payload, leg.stage_name);
  } catch (...) {
    leg.submitted = false;
    leg.state = LegState::kFailed;
    child_to_unified_.erase(leg.child_id);
    throw;
  }
  ++record.legs_remaining;
}

void UnifiedEngine::start_tts_locked(const std::string& request_id,
                                     Record& record, std::string text,
                                     bool first, size_t text_begin,
                                     size_t text_end) {
  text = speech_text_from_markdown(text, record.tts_single_star_open,
                                   record.tts_single_underscore_open);
  if (trim_ascii_ws(text).empty()) return;
  OutputLeg leg;
  leg.modality = UnifiedModality::kAudio;
  leg.enabled = true;
  leg.stage_name = config_.tts_stage;
  leg.stage_id = kTtsStageId;
  leg.text_begin = text_begin;
  leg.text_end = text_end;
  leg.child_id = (!record.tts_stream && first)
                     ? request_id + kTtsSuffix
                     : request_id + kTtsSuffix + ":" +
                           std::to_string(record.tts_legs.size());
  child_to_unified_[leg.child_id] = request_id;
  StagePayload payload;
  payload.request_id = leg.child_id;
  payload.request.inputs = unified_detail::build_tts_inputs(
      record.audio_options, text, record.tts_stream);
  payload.request.params = record.vlm_params;
  payload.request.params.erase(obs::kBehaviorLogprobsParam);
  payload.request.params.erase(obs::kBehaviorNarrativeParam);
  payload.request.metadata = record.vlm_metadata;
  leg.submitted = true;
  leg.state = LegState::kRunning;
  leg.started = std::chrono::steady_clock::now();
  try {
    coordinator_.submit(payload, leg.stage_name);
  } catch (...) {
    child_to_unified_.erase(leg.child_id);
    throw;
  }
  record.tts_legs.push_back(std::move(leg));
  ++record.tts_active;
  ++record.legs_remaining;
}

void UnifiedEngine::drain_sentences_locked(const std::string& request_id,
                                           Record& record) {
  constexpr size_t kMaxSentenceCodepoints = 48;
  constexpr size_t kFirstClauseCodepoints = 8;
  // Bound active native work without dropping later sentences. A completion
  // releases one slot and handle_complete resumes this exact buffered cursor.
  while (record.tts_active < kMaxStreamedTtsLegs) {
    size_t cut = sentence_cut(record.sentence_buf, kMaxSentenceCodepoints);
    if (cut == 0 && record.tts_legs.empty()) {
      cut = clause_cut(record.sentence_buf, kFirstClauseCodepoints);
    }
    if (cut == 0) break;
    std::string sentence = record.sentence_buf.substr(0, cut);
    record.sentence_buf.erase(0, cut);
    const size_t text_begin = record.tts_text_cursor;
    record.tts_text_cursor += cut;
    const size_t begin = sentence.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) continue;
    sentence = sentence.substr(
        begin, sentence.find_last_not_of(" \t\r\n") - begin + 1);
    start_tts_locked(request_id, record, std::move(sentence), false, text_begin,
                     record.tts_text_cursor);
  }
}

void UnifiedEngine::flush_sentences_locked(const std::string& request_id,
                                           Record& record) {
  if (record.tts_failed) {
    record.sentence_buf.clear();
    return;
  }
  // Preserve the nonstreamed-stage fallback, then apply the same bounded cuts as
  // a streaming VLM. If all 32 slots are occupied, later native completions call
  // this again; no suffix is discarded or merged into an oversized tail.
  if (record.strip_sky_cmd_for_tts) {
    if (!record.tts_sky_fed) {
      record.tts_sky_fed = true;
      record.sentence_buf = record.sky_tts_stripper.feed(record.vlm_text);
      record.sentence_buf += record.sky_tts_stripper.flush();
      record.tts_text_cursor = 0;
    } else {
      const std::string tail_flush = record.sky_tts_stripper.flush();
      if (!tail_flush.empty()) record.sentence_buf += tail_flush;
    }
  } else if (record.sentence_buf.find_first_not_of(" \t\r\n") ==
                 std::string::npos &&
             record.tts_legs.empty()) {
    record.sentence_buf = record.vlm_text;
    record.tts_text_cursor = 0;
  }
  while (record.tts_active < kMaxStreamedTtsLegs &&
         !record.sentence_buf.empty()) {
    size_t cut = sentence_cut(record.sentence_buf, 48);
    if (cut == 0) cut = record.sentence_buf.size();
    std::string tail = record.sentence_buf.substr(0, cut);
    record.sentence_buf.erase(0, cut);
    const size_t text_begin = record.tts_text_cursor;
    record.tts_text_cursor += cut;
    const size_t begin = tail.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) continue;
    tail = tail.substr(begin, tail.find_last_not_of(" \t\r\n") - begin + 1);
    start_tts_locked(request_id, record, std::move(tail), record.tts_legs.empty(),
                     text_begin, record.tts_text_cursor);
  }
}

void UnifiedEngine::start_outputs_locked(const std::string& request_id,
                                         Record& record) {
  record.phase = Phase::kOutputs;
  record.public_info.current_stage =
      record.image_leg.enabled   ? kImageStageId
      : record.video_leg.enabled ? kVideoStageId
                                 : kTtsStageId;
  // In narrative mode visuals come from parsed slots, not from the single
  // image/video legs; those modalities only enable the slot stages.
  if (!record.narrative_enabled) {
    if (record.image_leg.enabled) {
      submit_single_output_leg_locked(
          request_id, record, record.image_leg, kImageSuffix,
          unified_detail::build_image_inputs(record.image_options,
                                             record.vlm_text));
    }
    if (record.video_leg.enabled) {
      submit_single_output_leg_locked(
          request_id, record, record.video_leg, kVideoSuffix,
          unified_detail::build_video_inputs(record.video_options,
                                             record.vlm_text));
    }
  }
  if (record.tts_enabled) {
    if (record.tts_stream) {
      flush_sentences_locked(request_id, record);
    } else {
      std::string spoken = record.vlm_text;
      if (record.strip_sky_cmd_for_tts) {
        spoken = record.sky_tts_stripper.feed(record.vlm_text);
        spoken += record.sky_tts_stripper.flush();
      }
      if (spoken.find_first_not_of(" \t\r\n") != std::string::npos) {
        start_tts_locked(request_id, record, spoken, true, 0, spoken.size());
      }
    }
  }
  trace_legs_locked(request_id, "outputs_started", record);
  if (record.legs_remaining == 0) on_legs_drained_locked(request_id, record);
}

void UnifiedEngine::emit_tts_chunk_locked(
    const std::string& request_id, Record& record,
    const std::string& child_id, const Value& chunk,
    std::vector<std::pair<std::string, const char*>>& deferred_aborts) {
  if (record.tts_failed) return;
  const OutputLeg* source_leg = nullptr;
  for (const OutputLeg& leg : record.tts_legs) {
    if (leg.submitted && leg.child_id == child_id) {
      source_leg = &leg;
      break;
    }
  }
  // A chunk for an unknown or already replaced child must never become audio
  // for the current response, nor lend it an acknowledgement cursor.
  if (source_leg == nullptr) return;
  const Value* audio = chunk.find("audio");
  if (audio == nullptr || !audio->is_bin() || audio->as_bin().empty()) return;
  const size_t size = audio->as_bin().size();
  // Each chunk is an independent, immediately consumed artifact under bounded
  // transport backpressure. kMaxArtifactAggregateBytes belongs to terminal
  // aggregate media, not the total duration of a lossless streamed narration.
  if (size > kMaxArtifactAudioBytes ||
      size > std::numeric_limits<size_t>::max() - record.tts_bytes) {
    record.tts_failed = true;
    record.tts_error = size > kMaxArtifactAudioBytes
                           ? "streamed audio exceeds the artifact limit"
                           : "streamed audio byte counter overflow";
    collect_tts_aborts_locked(record, "artifact_limit", deferred_aborts);
    return;
  }
  record.tts_bytes += size;
  Value::Map descriptor;
  descriptor["artifact_id"] =
      Value("art-" + std::to_string(record.next_artifact++));
  descriptor["media_type"] = Value("audio");
  descriptor["mime_type"] = Value("audio/pcm");
  descriptor["format"] = Value("pcm16");
  int64_t sample_rate = 24000;
  if (const Value* rate = chunk.find("sample_rate");
      rate != nullptr && rate->is_int() && rate->as_int() > 0) {
    sample_rate = rate->as_int();
  }
  int64_t channels = 1;
  if (const Value* ch = chunk.find("channels");
      ch != nullptr && ch->is_int() && ch->as_int() > 0) {
    channels = ch->as_int();
  }
  descriptor["sample_rate"] = Value(sample_rate);
  descriptor["channels"] = Value(channels);
  if (record.realtime_playback_ack) {
    descriptor["text_cursor"] =
        Value(static_cast<int64_t>(source_leg->text_begin));
    descriptor["text_end_cursor"] =
        Value(static_cast<int64_t>(source_leg->text_end));
  }
  descriptor["index"] = Value(static_cast<int64_t>(0));
  descriptor["total"] = Value(static_cast<int64_t>(1));
  if (const Value* index = chunk.find("index")) {
    descriptor["stream_index"] = *index;
  }
  UnifiedEvent event;
  event.request_id = request_id;
  event.session_id = record.session_id;
  event.stage_id = kTtsStageId;
  event.kind = UnifiedEvent::Kind::kArtifact;
  event.seq = record.next_seq++;
  event.is_final = true;
  event.artifact = Value(std::move(descriptor));
  event.artifact_bytes = std::make_shared<const std::string>(audio->as_bin());
  event.artifact_offset = 0;
  event.artifact_length = size;
  dispatch_queue_.push_back(std::move(event));
}

void UnifiedEngine::collect_tts_aborts_locked(
    const Record& record, const char* reason,
    std::vector<std::pair<std::string, const char*>>& out) {
  for (const OutputLeg& leg : record.tts_legs) {
    if (leg.submitted && leg.state == LegState::kRunning) {
      out.emplace_back(leg.child_id, reason);
    }
  }
}
void UnifiedEngine::emit_artifact_locked(const std::string& request_id,
                                         Record& record,
                                         const OutputLeg& leg,
                                         const Value& result) {
  std::vector<UnifiedEvent> events = unified_detail::slice_artifact_events(
      request_id, record.session_id, leg.stage_id, result,
      record.artifact_bytes_total, record.next_artifact, record.next_seq);
  for (UnifiedEvent& event : events) {
    if (record.realtime_playback_ack && leg.stage_id == kTtsStageId &&
        event.artifact.is_map()) {
      Value::Map descriptor = event.artifact.as_map();
      descriptor["text_cursor"] = Value(static_cast<int64_t>(leg.text_begin));
      descriptor["text_end_cursor"] = Value(static_cast<int64_t>(leg.text_end));
      event.artifact = Value(std::move(descriptor));
    }
    if (leg.slot_index >= 0 && event.artifact.is_map()) {
      Value::Map descriptor = event.artifact.as_map();
      descriptor["slot_id"] = Value(leg.slot_id);
      descriptor["slot_index"] = Value(static_cast<int64_t>(leg.slot_index));
      if (leg.anchor_slot_index >= 0) {
        descriptor["anchor_slot_index"] =
            Value(static_cast<int64_t>(leg.anchor_slot_index));
        descriptor["anchor_explicit"] = Value(leg.anchor_explicit);
        if (!leg.anchor_sha256.empty()) {
          descriptor["anchor_sha256"] = Value(leg.anchor_sha256);
        }
      }
      event.anchor_slot_index = leg.anchor_slot_index;
      event.anchor_explicit = leg.anchor_explicit;
      event.anchor_sha256 = leg.anchor_sha256;
      event.artifact = Value(std::move(descriptor));
    }
    dispatch_queue_.push_back(std::move(event));
  }
}

void UnifiedEngine::settle_output_leg_locked(
    const std::string& request_id, Record& record, OutputLeg& leg,
    UnifiedEvent::Kind kind, std::string error) {
  const bool aborted_for_limit =
      kind == UnifiedEvent::Kind::kCancelled && !record.cancel_requested &&
      record.tts_failed;
  const bool releases_tts_slot =
      leg.stage_id == kTtsStageId && leg.state == LegState::kRunning;
  leg.state = kind == UnifiedEvent::Kind::kComplete ? LegState::kCompleted
            : (kind == UnifiedEvent::Kind::kCancelled && !aborted_for_limit)
                ? LegState::kAborted
                : LegState::kFailed;
  if (aborted_for_limit && !record.tts_error.empty()) {
    error = record.tts_error;
  }
  leg.error = error;
  {
    const double ms = ms_since(leg.started);
    const char* leg_name = leg.stage_id.c_str();
    if (leg.stage_id == kTtsStageId) {
      record.tts_ms = ms;
    } else if (leg.stage_id == kVideoStageId) {
      record.video_ms = ms;
    } else {
      record.image_ms = ms;
    }
    obs::Metrics::instance().leg(leg_name, record.request_type,
                                 to_string(leg.state), ms / 1000.0);
    obs::Metrics::instance().trace_leg(request_id, leg_name,
                                       to_string(leg.state), ms);
  }
  trace_legs_locked(request_id, "leg_settled", record);
  if (kind != UnifiedEvent::Kind::kComplete) {
    if (leg.stage_id == kTtsStageId && leg.state == LegState::kFailed) {
      record.tts_failed = true;
      if (record.tts_error.empty()) record.tts_error = error;
    }
    UnifiedEvent event;
    event.request_id = request_id;
    event.session_id = record.session_id;
    event.stage_id = leg.stage_id;
    event.kind = UnifiedEvent::Kind::kLegError;
    event.seq = record.next_seq++;
    event.error = std::move(error);
    event.slot_id = leg.slot_id;
    event.slot_index = leg.slot_index;
    event.anchor_slot_index = leg.anchor_slot_index;
    event.anchor_explicit = leg.anchor_explicit;
    event.anchor_sha256 = leg.anchor_sha256;
    dispatch_queue_.push_back(std::move(event));
  }
  const bool is_image_slot =
      leg.modality == UnifiedModality::kImage && leg.slot_index >= 0;
  const int settled_slot_index = leg.slot_index;
  const std::string anchor_image_url =
      (is_image_slot && leg.state == LegState::kCompleted)
          ? leg.rendered_image_data_url
          : std::string{};
  --record.legs_remaining;
  if (releases_tts_slot) {
    if (record.tts_active == 0) {
      throw ProtocolError("streamed TTS active-child accounting underflow");
    }
    --record.tts_active;
  }
  if (is_image_slot) {
    release_chained_slots_locked(request_id, record, settled_slot_index,
                                 anchor_image_url);
  }
  // A successful streamed-TTS completion may release capacity for buffered
  // prose. handle_complete drains it before allowing the public terminal.
  const bool resume_streamed_tts =
      leg.stage_id == kTtsStageId && record.tts_stream &&
      !record.cancel_requested && !record.tts_failed;
  if (!resume_streamed_tts && record.vlm_done && record.legs_remaining == 0 &&
      record.phase != Phase::kDone) {
    on_legs_drained_locked(request_id, record);
  }
}
void UnifiedEngine::on_legs_drained_locked(const std::string& request_id,
                                           Record& record) {
  const UnifiedEvent::Kind kind = record.cancel_requested
                                      ? UnifiedEvent::Kind::kCancelled
                                      : UnifiedEvent::Kind::kComplete;
  UnifiedEvent event =
      finish_locked(request_id, record, kind, {}, record.vlm_result);
  event.legs = legs_value_locked(record);
  dispatch_queue_.push_back(std::move(event));
  if (kind == UnifiedEvent::Kind::kComplete && record.history_requested &&
      !record.realtime_playback_ack) {
    record_session_turn_locked(record);
  }
}

}  // namespace umminfer
