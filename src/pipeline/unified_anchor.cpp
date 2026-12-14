// SPDX-License-Identifier: Apache-2.0
// Stage B i2v narrative anchor subsystem: slot kind resolution, semantic
// calibration/admission, continuity/style anchor binding, image/video
// reference attachment and deferred chained-slot release.
//
// Every definition here is a UnifiedEngine private member function declared in
// include/umminfer/pipeline/unified.hpp. Splitting the definitions across
// translation units changes no visibility or behavior.
#include "umminfer/pipeline/unified.hpp"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pipeline/narrative_policy.hpp"
#include "umminfer/obs/behavior_evidence.hpp"
#include "umminfer/util/codec.hpp"

namespace umminfer {

std::string UnifiedEngine::slot_kind_locked(
    const Record& record, const std::string& directive_kind) const {
  return narrative_policy::resolve_narrative_slot_kind(
      record.narrative_visual_mode, directive_kind,
      record.image_leg.enabled, record.video_leg.enabled);
}

std::string UnifiedEngine::calibrate_narrative_directive_locked(
    Record& record, const std::string& directive_kind,
    const std::string& mapped_kind) {
  int image_slots = 0;
  int video_slots = 0;
  for (const OutputLeg& leg : record.slot_legs) {
    if (leg.modality == UnifiedModality::kImage) {
      ++image_slots;
    } else if (leg.modality == UnifiedModality::kVideo) {
      ++video_slots;
    }
  }
  return narrative_policy::calibrate_narrative_directive(
      record.narrative_visual_mode, record.narrative_semantic_decision,
      directive_kind, mapped_kind, record.image_leg.enabled,
      record.video_leg.enabled, record.narrative_next_slot, image_slots,
      video_slots, record.narrative_max_slots);
}

void UnifiedEngine::maybe_semantic_visual_slot_locked(
    const std::string& request_id, Record& record, bool at_eof) {
  // W6: stream-time semantic admission is disabled by contract
  // (narrative_policy::plan_semantic_visual_fallback returns nullopt unless
  // at_eof). The VLM's own closed directives are the only mid-stream slot
  // source; returning here avoids copying the accumulated prose on every
  // delta. The call site in handle_stream stays wired so the stream/EOF
  // split is explicit and pinned by the routing contract tests.
  if (!at_eof) return;

  // EOF semantic net: every decision is a pure policy call over plain values.
  // The policy plans missing-modality and mixed-complement recovery; the loop
  // emits one slot per action until the policy is satisfied or max_slots is
  // reached.
  narrative_policy::SemanticFallbackInput input;
  input.at_eof = at_eof;
  input.visual_mode = record.narrative_visual_mode;
  input.decision = record.narrative_semantic_decision;
  input.image_enabled = record.image_leg.enabled;
  input.video_enabled = record.video_leg.enabled;
  input.max_slots = record.narrative_max_slots;
  input.user_text = record.user_text;
  input.vlm_prose = record.vlm_text;
  // Director prompts already admitted before this EOF net. Captured once so
  // a recovery slot cannot become its own sibling prompt source.
  for (const OutputLeg& leg : record.slot_legs) {
    if (leg.modality == UnifiedModality::kImage) {
      input.image_directive_prompts.push_back(leg.directive_prompt);
    } else if (leg.modality == UnifiedModality::kVideo) {
      input.video_directive_prompts.push_back(leg.directive_prompt);
    }
  }

  auto count_slots = [&] {
    input.image_slot_count = 0;
    input.video_slot_count = 0;
    for (const OutputLeg& leg : record.slot_legs) {
      if (leg.modality == UnifiedModality::kImage) {
        ++input.image_slot_count;
      } else if (leg.modality == UnifiedModality::kVideo) {
        ++input.video_slot_count;
      }
    }
  };

  while (record.narrative_next_slot < record.narrative_max_slots) {
    input.next_slot_index = record.narrative_next_slot;
    count_slots();
    const auto action =
        narrative_policy::plan_semantic_visual_fallback(input);
    if (!action) break;
    dispatch_narrative_slot_locked(
        request_id, record, action->kind, action->prompt,
        static_cast<size_t>(action->prose_offset));
  }
}

bool UnifiedEngine::bind_chained_anchor_locked(
    Record& record, OutputLeg& leg, Value::Map& inputs,
    std::string& error) const {
  const OutputLeg* source = nullptr;
  for (const OutputLeg& candidate : record.slot_legs) {
    if (candidate.slot_index == leg.anchor_slot_index) {
      source = &candidate;
      break;
    }
  }
  if (source == nullptr || source->modality != UnifiedModality::kImage ||
      source->state != LegState::kCompleted ||
      !source->rendered_image_bytes ||
      source->rendered_image_sha256.empty()) {
    error = "referenced anchor image is not completed with settled bytes";
    return false;
  }
  const std::string& bytes = *source->rendered_image_bytes;
  const std::string digest = util::sha256_hex(bytes);
  if (digest != source->rendered_image_sha256) {
    error = "referenced anchor image failed SHA-256 verification";
    return false;
  }
  const std::string expected_url =
      "data:" + source->rendered_image_mime_type + ";base64," +
      util::base64_encode(bytes);
  if (expected_url != source->rendered_image_data_url) {
    error = "referenced anchor image failed content-address binding";
    return false;
  }
  if (leg.anchor_explicit) {
    if (bytes.size() > kMaxI2vAnchorImageBytes) {
      error = "referenced anchor image exceeds the I2V byte limit";
      return false;
    }
    if (source->rendered_image_mime_type != "image/png" &&
        source->rendered_image_mime_type != "image/jpeg") {
      error = "referenced anchor artifact is not PNG or JPEG";
      return false;
    }
    inputs["image"] = Value::bin(bytes);
    inputs["anchor_explicit"] = Value(true);
  } else {
    // Preserve the Wave 21 implicit-chain worker contract byte-for-byte.
    inputs["image"] = Value(source->rendered_image_data_url);
  }
  inputs["anchor_slot_index"] = Value(static_cast<int64_t>(leg.anchor_slot_index));
  inputs["anchor_sha256"] = Value(digest);
  if (leg.modality == UnifiedModality::kVideo) {
    inputs["anchor_crop"] = Value("center_cover");
  }
  leg.anchor_sha256 = digest;
  return true;
}

void UnifiedEngine::dispatch_narrative_slot_locked(
    const std::string& request_id, Record& record, std::string kind,
    const std::string& prompt, size_t prose_offset,
    const std::string& source_slot, const std::string& reference_error) {
  // A cancel broadcast has already gone out; a slot created now would never
  // be aborted and would outlive the request.
  if (record.cancel_requested) return;
  if (record.narrative_next_slot >= record.narrative_max_slots) return;
  if (prompt.empty() && source_slot.empty() && reference_error.empty()) return;
  const bool image = kind == kImageStageId;
  if (!image && kind != kVideoStageId) return;
  const int index = record.narrative_next_slot;
  if (index == 0) {
    record.narrative_anchor_prompt = prompt;
  }
  OutputLeg leg;
  leg.modality = image ? UnifiedModality::kImage : UnifiedModality::kVideo;
  leg.enabled = true;
  leg.stage_name = image ? config_.image_stage : config_.video_stage;
  leg.stage_id = image ? kImageStageId : kVideoStageId;
  leg.slot_id = "slot-" + std::to_string(index);
  leg.slot_index = index;
  leg.child_id = request_id + ":slot:" + std::to_string(index);
  leg.directive_prompt = prompt;
  leg.anchor_explicit = !source_slot.empty() || !reference_error.empty();
  leg.started = std::chrono::steady_clock::now();
  Value::Map options = image ? record.image_options : record.video_options;
  options["prompt"] = Value(narrative_policy::compose_continuity_prompt(
      prompt, record.narrative_continuity_mode, record.narrative_style_anchor,
      record.narrative_anchor_prompt, index));

  bool defer_on_anchor = false;
  std::string dependency_error = reference_error;
  if (dependency_error.empty() && !source_slot.empty()) {
    if (record.narrative_continuity_mode != "i2v_chain") {
      dependency_error =
          "an explicit source reference requires narrative.continuity_mode=i2v_chain";
    } else if (const auto existing = options.find("image");
               existing != options.end() && !existing->second.is_nil()) {
      dependency_error = std::string(image ? "image.image" : "video.image") +
                         " conflicts with an explicit source reference";
    } else {
      const OutputLeg* source = nullptr;
      for (const OutputLeg& candidate : record.slot_legs) {
        if (candidate.slot_id == source_slot) {
          source = &candidate;
          break;
        }
      }
      if (source == nullptr) {
        dependency_error = "source slot " + source_slot +
                           " is not an earlier slot in this request";
      } else {
        leg.anchor_slot_index = source->slot_index;
        if (source->modality != UnifiedModality::kImage) {
          dependency_error = "source slot " + source_slot + " is not an image";
        } else if (source->state == LegState::kFailed ||
                   source->state == LegState::kAborted) {
          dependency_error = "source slot " + source_slot +
                             (source->state == LegState::kAborted
                                  ? " was aborted"
                                  : " failed: " + source->error);
        } else if (source->state == LegState::kCompleted) {
          if (!source->rendered_image_bytes ||
              source->rendered_image_data_url.empty()) {
            dependency_error = "source slot " + source_slot +
                               " has no settled image artifact";
          }
        } else {
          defer_on_anchor = true;
        }
      }
    }
  } else if (!image && index > 0 &&
             record.narrative_continuity_mode == "i2v_chain") {
    // Wave 21 implicit latest-image chaining remains unchanged when no explicit
    // directive suffix is present, including its graceful T2V fallback.
    for (int i = static_cast<int>(record.slot_legs.size()) - 1; i >= 0; --i) {
      const OutputLeg& candidate = record.slot_legs[static_cast<size_t>(i)];
      if (candidate.modality != UnifiedModality::kImage) continue;
      if (candidate.state == LegState::kCompleted &&
          !candidate.rendered_image_data_url.empty()) {
        leg.anchor_slot_index = candidate.slot_index;
      } else if (candidate.state == LegState::kRunning) {
        leg.anchor_slot_index = candidate.slot_index;
        defer_on_anchor = true;
      }
      break;
    }
  }

  if (dependency_error.empty() && leg.anchor_slot_index >= 0 &&
      !defer_on_anchor) {
    std::string binding_error;
    if (!bind_chained_anchor_locked(record, leg, options, binding_error)) {
      if (leg.anchor_explicit) {
        dependency_error = std::move(binding_error);
      } else {
        // An implicit chain retains the mainline T2V fallback on a bad anchor.
        leg.anchor_slot_index = -1;
        leg.anchor_sha256.clear();
        options.erase("image");
        options.erase("anchor_slot_index");
        options.erase("anchor_sha256");
        options.erase("anchor_crop");
      }
    }
  }

  StagePayload payload;
  payload.request_id = leg.child_id;
  payload.request.inputs = Value(std::move(options));
  payload.request.params = record.vlm_params;
  payload.request.params.erase(obs::kBehaviorLogprobsParam);
  payload.request.params.erase(obs::kBehaviorNarrativeParam);
  payload.request.metadata = record.vlm_metadata;

  // The slot event goes out first, at the exact point the directive closed in
  // the prose stream, before the child is even submitted. Its anchor digest is
  // deliberately absent so immediate and delayed sources have identical metadata.
  UnifiedEvent slot_event;
  slot_event.request_id = request_id;
  slot_event.session_id = record.session_id;
  slot_event.stage_id = leg.stage_id;
  slot_event.kind = UnifiedEvent::Kind::kVisualSlot;
  slot_event.seq = record.next_seq++;
  slot_event.slot_id = leg.slot_id;
  slot_event.slot_index = index;
  slot_event.prompt = prompt;
  slot_event.text_offset = static_cast<int64_t>(prose_offset);
  if (record.narrative_continuity_mode != "off") {
    slot_event.continuity_mode = record.narrative_continuity_mode;
  }
  slot_event.anchor_slot_index = leg.anchor_slot_index;
  slot_event.anchor_explicit = leg.anchor_explicit;
  dispatch_queue_.push_back(std::move(slot_event));

  ++record.narrative_next_slot;
  const auto fail_before_submit = [&](const std::string& error) {
    leg.submitted = false;
    leg.state = LegState::kFailed;
    leg.error = error;
    const std::string slot_id = leg.slot_id;
    record.slot_legs.push_back(std::move(leg));
    UnifiedEvent leg_error;
    leg_error.request_id = request_id;
    leg_error.session_id = record.session_id;
    leg_error.stage_id = image ? kImageStageId : kVideoStageId;
    leg_error.kind = UnifiedEvent::Kind::kLegError;
    leg_error.seq = record.next_seq++;
    leg_error.error = error;
    leg_error.slot_id = slot_id;
    leg_error.slot_index = index;
    leg_error.anchor_slot_index = record.slot_legs.back().anchor_slot_index;
    leg_error.anchor_explicit = record.slot_legs.back().anchor_explicit;
    dispatch_queue_.push_back(std::move(leg_error));
  };
  if (!dependency_error.empty()) {
    fail_before_submit(dependency_error);
    return;
  }
  if (defer_on_anchor) {
    leg.submitted = false;
    leg.state = LegState::kPending;
    leg.deferred_chain_anchor_slot = leg.anchor_slot_index;
    leg.deferred_payload = std::move(payload);
    record.slot_legs.push_back(std::move(leg));
    ++record.legs_remaining;
    return;
  }
  leg.submitted = true;
  leg.state = LegState::kRunning;
  child_to_unified_[leg.child_id] = request_id;
  try {
    coordinator_.submit(payload, leg.stage_name);
  } catch (const std::exception& error) {
    child_to_unified_.erase(leg.child_id);
    fail_before_submit(error.what());
    return;
  }
  record.slot_legs.push_back(std::move(leg));
  ++record.legs_remaining;
}

void UnifiedEngine::release_chained_slots_locked(
    const std::string& request_id, Record& record, int anchor_slot_index,
    const std::string& anchor_image_data_url) {
  for (OutputLeg& leg : record.slot_legs) {
    if (leg.state != LegState::kPending ||
        leg.deferred_chain_anchor_slot != anchor_slot_index) {
      continue;
    }
    leg.deferred_chain_anchor_slot = -1;
    std::optional<StagePayload> maybe_payload = std::move(leg.deferred_payload);
    leg.deferred_payload.reset();
    if (record.cancel_requested || record.phase == Phase::kDone ||
        !maybe_payload) {
      leg.state = LegState::kAborted;
      leg.error = "request aborted";
      --record.legs_remaining;
      continue;
    }
    StagePayload payload = std::move(*maybe_payload);
    std::string binding_error;
    if (leg.anchor_explicit && anchor_image_data_url.empty()) {
      binding_error = "explicit source slot " +
                      std::to_string(anchor_slot_index) +
                      " failed or was aborted";
    } else if (!anchor_image_data_url.empty() && payload.request.inputs.is_map()) {
      Value::Map inputs = payload.request.inputs.as_map();
      if (!bind_chained_anchor_locked(record, leg, inputs, binding_error) &&
          !leg.anchor_explicit) {
        // Mainline implicit behavior: a bad anchor degrades to ordinary T2V.
        binding_error.clear();
        leg.anchor_sha256.clear();
        inputs.erase("image");
        inputs.erase("anchor_slot_index");
        inputs.erase("anchor_sha256");
        inputs.erase("anchor_crop");
      }
      payload.request.inputs = Value(std::move(inputs));
    }
    if (!binding_error.empty()) {
      leg.submitted = false;
      leg.state = LegState::kFailed;
      leg.error = binding_error;
      --record.legs_remaining;
      UnifiedEvent leg_error;
      leg_error.request_id = request_id;
      leg_error.session_id = record.session_id;
      leg_error.stage_id = leg.stage_id;
      leg_error.kind = UnifiedEvent::Kind::kLegError;
      leg_error.seq = record.next_seq++;
      leg_error.error = binding_error;
      leg_error.slot_id = leg.slot_id;
      leg_error.slot_index = leg.slot_index;
      leg_error.anchor_slot_index = leg.anchor_slot_index;
      leg_error.anchor_explicit = leg.anchor_explicit;
      dispatch_queue_.push_back(std::move(leg_error));
      // This slot may itself be the selected source of a later image edit or
      // I2V slot. Fail that transitive chain now instead of leaving it pending
      // forever after the VLM has completed.
      release_chained_slots_locked(request_id, record, leg.slot_index, "");
      continue;
    }
    leg.submitted = true;
    leg.state = LegState::kRunning;
    leg.started = std::chrono::steady_clock::now();
    child_to_unified_[leg.child_id] = request_id;
    try {
      coordinator_.submit(payload, leg.stage_name);
    } catch (const std::exception& error) {
      child_to_unified_.erase(leg.child_id);
      leg.submitted = false;
      leg.state = LegState::kFailed;
      leg.error = error.what();
      --record.legs_remaining;
      UnifiedEvent leg_error;
      leg_error.request_id = request_id;
      leg_error.session_id = record.session_id;
      leg_error.stage_id = leg.stage_id;
      leg_error.kind = UnifiedEvent::Kind::kLegError;
      leg_error.seq = record.next_seq++;
      leg_error.error = error.what();
      leg_error.slot_id = leg.slot_id;
      leg_error.slot_index = leg.slot_index;
      leg_error.anchor_slot_index = leg.anchor_slot_index;
      leg_error.anchor_explicit = leg.anchor_explicit;
      dispatch_queue_.push_back(std::move(leg_error));
    }
  }
}

}  // namespace umminfer
