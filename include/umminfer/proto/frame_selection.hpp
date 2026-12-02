// SPDX-License-Identifier: Apache-2.0
// Single source of truth for the video_url.frame_selection wire contract.
//
// Four gates historically hand-copied the same policy vocabulary, budget
// triple, threshold bounds and error strings:
//   - src/pipeline/unified_schema.cpp   (umminfer::Value engine schema)
//   - src/serve/openai_helpers.cpp      (nlohmann::json HTTP boundary)
//   - native/stage_cli/stage_common.cpp (umminfer::Value native stage)
//   - src/client/openai.cpp              (typed client::VideoFrameSelection)
//
// Rule constants, predicates and canonical messages live here once.
// validate_and_parse_frame_selection is the canonical umminfer::Value gate.
// The nlohmann and typed-struct gates keep their transport traversal but call
// the same predicates and message builders, so allowed values, bounds and
// wording cannot drift. Error strings are frozen by
// tests/cross_layer_schema_contract_test.py and the frame_matrix in
// tests/fixtures/w3_cross_layer_wire.json.
#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

// The repository's Value type is declared in umminfer/proto/wire.hpp; no
// umminfer/proto/value.hpp exists in this tree (verified W7).
#include "umminfer/proto/wire.hpp"

namespace umminfer::frame_selection {

// Frozen max_frames budget triple (w3_cross_layer_wire.json frame_matrix).
inline bool is_valid_frame_selection_budget(int64_t value) {
  return value == 4 || value == 8 || value == 16;
}

// motion_threshold/scene_threshold must be finite fractions in [0, 1].
inline bool is_valid_frame_selection_threshold(double value) {
  return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

inline bool is_valid_policy(std::string_view policy) {
  return policy == "uniform" || policy == "temporal";
}

// Parsed wire shape. Absent optional fields leave each consumer's historical
// defaults untouched (native stage: max_frames=8, motion=0.02, scene=0.25).
struct FrameSelectionSpec {
  std::string policy = "uniform";  // "uniform" | "temporal"
  std::optional<int64_t> max_frames;
  std::optional<double> motion_threshold;
  std::optional<double> scene_threshold;
};

// Canonical error wording. Static messages are constexpr views; keyed
// messages are assembled here so every gate concatenates identical text.
inline constexpr std::string_view kObjectError =
    "video_url.frame_selection must be an object";
inline constexpr std::string_view kPolicyError =
    "video_url.frame_selection.policy must be uniform or temporal";
inline constexpr std::string_view kBudgetIntegerError =
    "video_url.frame_selection.max_frames must be an integer";
inline constexpr std::string_view kBudgetValueError =
    "video_url.frame_selection.max_frames must be exactly 4, 8, or 16";
inline constexpr std::string_view kUniformThresholdError =
    "uniform video frame_selection does not accept temporal thresholds";

inline std::string unknown_field_error(std::string_view key) {
  return "unsupported video_url.frame_selection field: " + std::string(key);
}

inline std::string threshold_number_error(std::string_view key) {
  return std::string("video_url.frame_selection.") + std::string(key) +
         " must be a number";
}

inline std::string threshold_range_error(std::string_view key) {
  return std::string("video_url.frame_selection.") + std::string(key) +
         " must be in [0,1]";
}

// Canonical gate for a decoded umminfer::Value frame_selection object.
// Checks keep the historical precedence order: object -> policy -> allowed
// fields -> budget type/value -> uniform/temporal cross-rule -> thresholds.
// On failure returns false and sets `error` to the exact canonical message.
// On success fills `out` with the normalized spec.
inline bool validate_and_parse_frame_selection(const Value& selection,
                                              FrameSelectionSpec& out,
                                              std::string& error) {
  if (!selection.is_map()) {
    error = kObjectError;
    return false;
  }
  const Value* policy = selection.find("policy");
  if (policy == nullptr || !policy->is_str() ||
      !is_valid_policy(policy->as_str())) {
    error = kPolicyError;
    return false;
  }
  out.policy = policy->as_str();

  for (const auto& [key, value] : selection.as_map()) {
    if (key != "policy" && key != "motion_threshold" &&
        key != "scene_threshold" && key != "max_frames") {
      error = unknown_field_error(key);
      return false;
    }
    (void)value;
  }

  if (const Value* budget = selection.find("max_frames"); budget != nullptr) {
    if (!budget->is_int()) {
      error = kBudgetIntegerError;
      return false;
    }
    const int64_t parsed = budget->as_int();
    if (!is_valid_frame_selection_budget(parsed)) {
      error = kBudgetValueError;
      return false;
    }
    out.max_frames = parsed;
  }

  if (out.policy == "uniform" &&
      (selection.find("motion_threshold") != nullptr ||
       selection.find("scene_threshold") != nullptr)) {
    error = kUniformThresholdError;
    return false;
  }

  for (const char* key : {"motion_threshold", "scene_threshold"}) {
    const Value* threshold = selection.find(key);
    if (threshold == nullptr) continue;
    if (!threshold->is_int() && !threshold->is_float()) {
      error = threshold_number_error(key);
      return false;
    }
    const double value = threshold->as_double();
    if (!is_valid_frame_selection_threshold(value)) {
      error = threshold_range_error(key);
      return false;
    }
    if (std::string_view(key) == "motion_threshold") {
      out.motion_threshold = value;
    } else {
      out.scene_threshold = value;
    }
  }
  return true;
}

}  // namespace umminfer::frame_selection
