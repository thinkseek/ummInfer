// SPDX-License-Identifier: Apache-2.0
// Narrative routing value types (W6 strict types/semantics/orchestration split).
//
// This header is the pure value layer: the route enum, the decision struct and
// the route name helper. It contains no classification rules and no engine,
// coordinator, mutex or record dependencies. The multilingual classifier lives
// in src/pipeline/narrative_route.hpp; the stateless orchestration policy lives
// in src/pipeline/narrative_policy.hpp; UnifiedEngine only wires them to its
// lifecycle, locks and slot submission.
#pragma once

#include <string>

namespace umminfer {

// Modality decision for one raw user instruction.
enum class NarrativeRoute {
  // No visual request, or an explicit text-only / abstention instruction.
  kTextOnly,
  // One or more still scenes / diagrams / structure drawings.
  kStaticImage,
  // Video, animation, or temporal physical evolution.
  kDynamicVideo,
  // Both still and motion requested in one turn (NS-01 opening: diagram plus
  // dynamic demonstration). The director emits both marker kinds.
  kMixedVisual,
};

struct NarrativeRouteDecision {
  NarrativeRoute route = NarrativeRoute::kTextOnly;
  // True when the instruction carries an explicit modality decision: a
  // positive media request or an explicit text-only/abstention cue. When
  // false, parsed model directives remain the routing authority.
  bool explicit_decision = false;
  // True when the instruction asks for exactly one visual of the routed
  // single modality ("one diagram", "一张示意图", "une seule vidéo", ...).
  // The policy bounds that route to one slot of the required modality.
  bool single_visual = false;
  // True when the instruction asks for a sequence of multiple visuals /
  // shots (multi-shot storyboard, "3个连续画面", "镜头1/2/3",
  // "storyboard", "three shots", ...). A multi-shot cue vetoes
  // single_visual: the sequence is bounded only by max_slots and the VLM
  // director's per-shot marker kinds stay authoritative.
  bool multi_visual = false;
};

inline std::string narrative_route_name(NarrativeRoute route) {
  switch (route) {
    case NarrativeRoute::kTextOnly:
      return "text_only";
    case NarrativeRoute::kStaticImage:
      return "static_image";
    case NarrativeRoute::kDynamicVideo:
      return "dynamic_video";
    case NarrativeRoute::kMixedVisual:
      return "mixed_visual";
  }
  return "text_only";
}

}  // namespace umminfer
