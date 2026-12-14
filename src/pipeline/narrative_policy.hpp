// SPDX-License-Identifier: Apache-2.0
// Narrative orchestration policy (W6): pure, stateless slot-selection and
// prompt-composition decisions.
//
// Every function here takes plain value structs / strings and returns plain
// values. There is no mutex, Coordinator, socket, UnifiedEngine::Record or
// allocation-heavy state. UnifiedEngine owns lifecycle, locks, slot
// submission, anchor SHA-256 binding and event dispatch; it delegates every
// narrative decision to this header. The multilingual classification itself
// stays in narrative_route.hpp; this policy decides what the engine does with
// a NarrativeRouteDecision.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "narrative_route.hpp"
#include "umminfer/pipeline/narrative_types.hpp"

namespace umminfer::narrative_policy {

// Stage kind tokens shared with the engine's kImageStageId / kVideoStageId
// contract values ("image" / "video"). The parser's directive kind "visual"
// is resolved by resolve_narrative_slot_kind like any unknown tag.
inline constexpr const char* kKindImage = "image";
inline constexpr const char* kKindVideo = "video";

// Prompt-derived strings are bounded like the engine's other prompt fields
// (UTF-8 safe truncation).
inline constexpr size_t kFallbackPromptMaxBytes = 1600;
inline constexpr size_t kMaxStyleAnchorBytes = 256;
inline constexpr size_t kMaxAnchorPromptBytes = 140;

inline std::string trim_copy(std::string_view text) {
  const size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const size_t last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

// Truncates `text` to at most `max_bytes` bytes without splitting a
// multi-byte UTF-8 codepoint.
inline std::string truncate_utf8_safe(std::string_view text,
                                      size_t max_bytes) {
  if (text.size() <= max_bytes) return std::string(text);
  size_t len = max_bytes;
  while (len > 0 &&
         (static_cast<unsigned char>(text[len]) & 0xC0) == 0x80) {
    --len;
  }
  return std::string(text.substr(0, len));
}

// Resolves one parsed directive kind ("image" / "video" / "visual") against
// the configured visual_mode and the registered output stages. Returns the
// dispatch kind ("image" / "video") or an empty string when no stage can
// serve it. Exact pure port of the engine's former slot_kind_locked.
inline std::string resolve_narrative_slot_kind(std::string_view visual_mode,
                                               std::string_view directive_kind,
                                               bool image_enabled,
                                               bool video_enabled) {
  if (visual_mode == "image") {
    return image_enabled ? std::string(kKindImage) : std::string{};
  }
  if (visual_mode == "video") {
    return video_enabled ? std::string(kKindVideo) : std::string{};
  }
  if (directive_kind == kKindImage && image_enabled) {
    return std::string(kKindImage);
  }
  if (directive_kind == kKindVideo && video_enabled) {
    return std::string(kKindVideo);
  }
  if (image_enabled) return std::string(kKindImage);
  if (video_enabled) return std::string(kKindVideo);
  return {};
}

// Calibrates a parsed VLM directive against the semantic route of the user
// instruction. Returns the kind to dispatch, or an empty string when the
// directive is suppressed (its tag is already stripped from public prose).
// Only visual_mode="auto" applies semantic calibration; forced modes keep
// their historical behavior.
inline std::string calibrate_narrative_directive(
    std::string_view visual_mode, const NarrativeRouteDecision& decision,
    std::string_view directive_kind, std::string_view mapped_kind,
    bool image_enabled, bool video_enabled, int next_slot_index,
    int image_slot_count = 0, int video_slot_count = 0,
    int max_slots = 0) {
  (void)directive_kind;
  if (visual_mode != "auto") return std::string(mapped_kind);
  // Neutral prompts with no explicit modality decision stay model-driven.
  if (!decision.explicit_decision) return std::string(mapped_kind);
  if (decision.route == NarrativeRoute::kTextOnly) {
    // Explicit text/prose-only request or visual-noun abstention: suppress
    // the marker so a model tag cannot create a redundant visual.
    return {};
  }
  if (decision.route == NarrativeRoute::kMixedVisual) {
    // A turn requesting both a still and motion keeps the marker sequence.
    // Guard against a nondeterministic director spending the whole bounded
    // budget on duplicate stills (two [[image:]] markers for two concepts)
    // and leaving the requested motion slot absent: the EOF complement planner
    // is then blocked by max_slots. Align the final budget slot to the missing
    // complementary modality so a max_slots=2 mixed turn still yields one
    // image plus one video. Multi-shot sequences stay director-authoritative.
    if (!decision.multi_visual && max_slots > 0 &&
        next_slot_index + 1 >= max_slots && image_enabled && video_enabled) {
      const bool has_image =
          image_slot_count > 0 || mapped_kind == kKindImage;
      const bool has_video =
          video_slot_count > 0 || mapped_kind == kKindVideo;
      if (!has_video && mapped_kind == kKindImage) {
        return std::string(kKindVideo);
      }
      if (!has_image && mapped_kind == kKindVideo) {
        return std::string(kKindImage);
      }
    }
    return std::string(mapped_kind);
  }

  const bool want_image = decision.route == NarrativeRoute::kStaticImage;
  const std::string preferred =
      want_image ? std::string(kKindImage) : std::string(kKindVideo);
  const bool preferred_enabled =
      want_image ? image_enabled : video_enabled;

  if (decision.multi_visual) {
    // Multi-shot sequence (storyboard, N frames/shots): the VLM director's
    // per-shot marker kinds are authoritative (a storyboard keyframe is an
    // image even when the request frames a short film). The engine enforces
    // max_slots; no modality alignment and no one-slot cap.
    return std::string(mapped_kind);
  }
  if (decision.single_visual) {
    // Exact-one route: at most one slot, and it must match the requested
    // modality. An earlier semantic slot or matching directive already
    // consumed slot-0; extras and wrong-kind markers are suppressed.
    if (next_slot_index >= 1) return {};
    if (preferred_enabled && mapped_kind != preferred) return {};
  } else if (preferred_enabled && mapped_kind != preferred) {
    // Single-modality route without an explicit cardinality: align modality
    // but leave the count to max_slots and the marker stream.
    return {};
  }
  return std::string(mapped_kind);
}

// Composes a slot generation prompt with Stage B visual continuity context.
// Returns `prompt` untouched when continuity_mode is empty or "off".
inline std::string compose_continuity_prompt(const std::string& prompt,
                                             const std::string& continuity_mode,
                                             const std::string& style_anchor,
                                             const std::string& anchor_prompt,
                                             int slot_index) {
  if (continuity_mode.empty() || continuity_mode == "off") return prompt;
  std::string out = prompt;
  if (!style_anchor.empty()) {
    out += " | Style continuity: ";
    out += truncate_utf8_safe(style_anchor, kMaxStyleAnchorBytes);
  }
  if (slot_index > 0 && !anchor_prompt.empty()) {
    out += " | Maintain character and scene continuity with opening visual: ";
    out += truncate_utf8_safe(anchor_prompt, kMaxAnchorPromptBytes);
  }
  return out;
}

// Plain inputs for the EOF/stream semantic fallback planner. The engine fills
// these from its Record under mu_; the planner never touches engine state.
struct SemanticFallbackInput {
  // False while VLM deltas are still streaming; true at the VLM terminal.
  bool at_eof = true;
  std::string visual_mode = "auto";
  NarrativeRouteDecision decision;
  bool image_enabled = false;
  bool video_enabled = false;
  int max_slots = 0;
  // record.narrative_next_slot before this recovery action.
  int next_slot_index = 0;
  // Slots already dispatched (including model directives) by modality.
  int image_slot_count = 0;
  int video_slot_count = 0;
  // Raw current user instruction and directive-stripped clean VLM prose.
  std::string user_text;
  std::string vlm_prose;
  // Clean English marker prompts the VLM director already emitted, by kind,
  // captured before the EOF recovery loop so a recovered slot never becomes
  // its own sibling source.
  std::vector<std::string> image_directive_prompts;
  std::vector<std::string> video_directive_prompts;
};

struct SemanticFallbackAction {
  // "image" or "video".
  std::string kind;
  std::string prompt;
  // Byte offset in the clean prose where the recovered slot is positioned
  // (EOF recovery sits at the end of the accumulated clean prose).
  size_t prose_offset = 0;
};

// Chooses the prompt for an EOF-recovered slot. The rule fixes W6 Bug 1A's
// prompt-preparation half: a raw conversational/non-ASCII user instruction
// is never forwarded verbatim to an English-biased generator when a cleaner
// director source exists. The VLM's marker prompts are contracted to
// concrete English visual descriptions; a sibling directive of the other
// modality shares the request subject and is the cleanest subject source
// for a complementary recovery. Clean declarative VLM prose is the next
// source; the raw instruction is the last resort (it is the complete spec
// for zero-marker NS-03 recoveries, including Chinese drawing requests).
inline std::string select_fallback_prompt(const SemanticFallbackInput& in,
                                          std::string_view kind) {
  const std::string user = trim_copy(in.user_text);
  const std::string prose = trim_copy(in.vlm_prose);
  if (is_conversational_or_non_ascii_instruction(user)) {
    const std::vector<std::string>& siblings =
        (kind == kKindImage) ? in.video_directive_prompts
                             : in.image_directive_prompts;
    for (auto it = siblings.rbegin(); it != siblings.rend(); ++it) {
      const std::string candidate = trim_copy(*it);
      if (!candidate.empty()) {
        // ponytail: reuses the sibling directive's English subject for the
        // complementary modality; a modality-specific subject distillation
        // (image diagram vs motion clip) is the upgrade path if live quality
        // shows cross-kind wording hurts.
        return truncate_utf8_safe(candidate, kFallbackPromptMaxBytes);
      }
    }
    if (!prose.empty()) {
      return truncate_utf8_safe(prose, kFallbackPromptMaxBytes);
    }
    if (!user.empty()) {
      return truncate_utf8_safe(user, kFallbackPromptMaxBytes);
    }
    return {};
  }
  if (!user.empty()) {
    return truncate_utf8_safe(user, kFallbackPromptMaxBytes);
  }
  return truncate_utf8_safe(prose, kFallbackPromptMaxBytes);
}

// Plans the next semantic recovery action, or nullopt when no semantic slot
// should be admitted. The engine calls this in a loop at EOF until nullopt
// or max_slots is reached, which recovers both missing modalities of a
// kMixedVisual turn one action per iteration.
inline std::optional<SemanticFallbackAction> plan_semantic_visual_fallback(
    const SemanticFallbackInput& in) {
  // W6 Bug 1A: never preempt the active VLM stream with a semantic slot.
  // Mid-stream slots come only from the VLM's own closed directives, whose
  // prompts are the director's clean English descriptions.
  if (!in.at_eof) return std::nullopt;

  const NarrativeRouteDecision& decision = in.decision;
  if (decision.route == NarrativeRoute::kTextOnly) return std::nullopt;
  if (in.max_slots > 0 && in.next_slot_index >= in.max_slots) {
    return std::nullopt;
  }
  if (decision.single_visual && in.next_slot_index >= 1) {
    return std::nullopt;
  }

  std::string kind;
  if (decision.route == NarrativeRoute::kStaticImage) {
    if (in.image_slot_count > 0) return std::nullopt;
    if (!in.image_enabled) return std::nullopt;
    kind = kKindImage;
  } else if (decision.route == NarrativeRoute::kDynamicVideo) {
    if (decision.multi_visual) {
      // A multi-shot sequence already carried by any admitted director slot
      // (image keyframes or video clips) satisfies the request.
      if (in.image_slot_count + in.video_slot_count > 0) {
        return std::nullopt;
      }
    } else if (in.video_enabled) {
      if (in.video_slot_count > 0) return std::nullopt;
    } else {
      // The video stage/modality is unavailable and kind resolution
      // substitutes the enabled image stage. The substitute must be
      // idempotent on the image count, otherwise the engine EOF loop would
      // re-plan the same image until max_slots (review finding W6-M1).
      if (in.image_slot_count > 0) return std::nullopt;
    }
    if (in.video_enabled) {
      kind = kKindVideo;
    } else if (in.image_enabled) {
      kind = kKindImage;
    } else {
      return std::nullopt;
    }
  } else {  // NarrativeRoute::kMixedVisual
    const bool need_image = in.image_slot_count == 0;
    const bool need_video = in.video_slot_count == 0;
    if (!need_image && !need_video) return std::nullopt;
    // Still first: the diagram is the primary opening artifact; the motion
    // recovery follows on the next loop iteration.
    if (need_image && in.image_enabled) {
      kind = kKindImage;
    } else if (need_video && in.video_enabled) {
      kind = kKindVideo;
    } else if (need_image && !in.image_enabled && need_video &&
               in.video_enabled) {
      kind = kKindVideo;
    } else {
      return std::nullopt;
    }
  }

  const std::string prompt = select_fallback_prompt(in, kind);
  if (prompt.empty()) return std::nullopt;

  SemanticFallbackAction action;
  action.kind = std::move(kind);
  action.prompt = std::move(prompt);
  action.prose_offset = in.vlm_prose.size();
  return action;
}

}  // namespace umminfer::narrative_policy
