// SPDX-License-Identifier: Apache-2.0
// Single source of truth for PR #1 `visual_shared` streaming KV budget policy,
// telemetry JSON serialization, and UTF-8 streaming helpers shared across
// DeepSeek-V4.1 and Inkling-2-Mini native stage adapters.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

#include "stage_cli_util.hpp"

namespace umminfer::stage {

struct VisualBudgetPolicy {
  int default_budget = 8192;
  bool promote_legacy_4k_env = false;
  bool deepseek_tiering = false;

  static VisualBudgetPolicy deepseek_v41() {
    VisualBudgetPolicy p;
    p.default_budget = 131072;
    p.promote_legacy_4k_env = false;
    p.deepseek_tiering = true;
    return p;
  }

  static VisualBudgetPolicy inkling2() {
    VisualBudgetPolicy p;
    p.default_budget = 8192;
    p.promote_legacy_4k_env = true;
    p.deepseek_tiering = false;
    return p;
  }
};

// Canonical StreamVisualMemoryConfig builder eliminating the 5 divergent copies
// across compute & control-plane handlers. Pass `max_seq <= 0` when upper clamp
// is not bounded by a per-request context cap.
template <typename CfgT>
inline CfgT build_visual_memory_config(const VisualBudgetPolicy& policy,
                                       int req_budget, int max_seq = 0,
                                       int explicit_recent = -1,
                                       int explicit_min_chunks = -1,
                                       int sink_tokens = 8,
                                       float explicit_nonvis_scale = -1.0f,
                                       float vnorm_pow = 1.0f,
                                       float gate_pow = 1.0f,
                                       float snorm_pow = 0.5f) {
  if (policy.promote_legacy_4k_env && req_budget <= 4096) {
    const char* full_ctx_env = std::getenv("UMM_STREAM_FULL_CTX");
    const bool promote_legacy =
        (full_ctx_env == nullptr) || (std::string_view(full_ctx_env) != "0");
    if (promote_legacy) req_budget = 8192;
  }
  CfgT cfg;
  if (max_seq > 0) {
    const int full_default = std::max(2048, max_seq - 4096);
    cfg.budget_tokens = std::clamp(req_budget, 2048, full_default);
  } else {
    cfg.budget_tokens = std::max(2048, req_budget);
  }
  const int default_recent =
      policy.deepseek_tiering
          ? std::clamp(cfg.budget_tokens / 4, 1024, 32768)
          : ((cfg.budget_tokens >= 24576)
                 ? 6144
                 : ((cfg.budget_tokens >= 16384)
                        ? 4608
                        : std::clamp(cfg.budget_tokens / 4, 512, 2048)));
  const int default_min_chunks =
      policy.deepseek_tiering
          ? ((cfg.budget_tokens >= 131072)
                 ? 16
                 : ((cfg.budget_tokens >= 32768)
                        ? 8
                        : ((cfg.budget_tokens >= 8192) ? 2 : 1)))
          : ((cfg.budget_tokens >= 24576)
                 ? 4
                 : ((cfg.budget_tokens >= 8192) ? 2 : 1));
  cfg.recent_window =
      (explicit_recent > 0) ? explicit_recent : default_recent;
  cfg.min_recent_visual_chunks =
      (explicit_min_chunks > 0) ? explicit_min_chunks : default_min_chunks;
  cfg.sink_tokens = sink_tokens;
  cfg.nonvis_scale = (explicit_nonvis_scale >= 0.0f)
                         ? explicit_nonvis_scale
                         : (cfg.budget_tokens >= 8192 ? 1.0f : 0.0f);
  cfg.vnorm_pow = vnorm_pow;
  cfg.gate_pow = gate_pow;
  cfg.snorm_pow = snorm_pow;
  cfg.shared_all = true;
  return cfg;
}

template <typename CfgT>
inline CfgT build_visual_memory_config_from_params(
    const VisualBudgetPolicy& policy, const StageParamReader& reader,
    int max_seq) {
  const int req_budget =
      reader.int_val("visual_budget_tokens", policy.default_budget);
  const int explicit_recent = reader.int_val("visual_recent_window", -1);
  // Accept BOTH canonical `visual_min_recent_frames` and legacy
  // `visual_min_recent_visual_chunks` across every VLM stage.
  const int explicit_min_chunks = reader.int_any(
      "visual_min_recent_frames", "visual_min_recent_visual_chunks", -1);
  const int sink_tokens = reader.int_val("visual_sink_tokens", 8);
  const float nonvis = reader.float_val("visual_nonvis_scale", -1.0f);
  const float vnorm = reader.float_val("visual_vnorm_pow", 1.0f);
  const float gate = reader.float_val("visual_gate_pow", 1.0f);
  const float snorm = reader.float_val("visual_snorm_pow", 0.5f);
  return build_visual_memory_config<CfgT>(
      policy, req_budget, max_seq, explicit_recent, explicit_min_chunks,
      sink_tokens, nonvis, vnorm, gate, snorm);
}

// Unified telemetry serializer for `StreamVisualMemoryStats` across both
// DeepSeek-V4.1 (which includes `rope_offset`) and Inkling-2-Mini.
template <typename StatsT>
inline nlohmann::json visual_stats_to_json_common(const StatsT& st,
                                                  const char* stage_name) {
  nlohmann::json j = {
      {"session_id", st.session_id},
      {"frames_ingested", st.frames_ingested},
      {"cur_tokens", st.cur_tokens},
      {"prefix_tokens", st.prefix_tokens},
      {"budget_tokens", st.budget_tokens},
      {"compactions", st.compactions},
      {"evicted_tokens", st.evicted_tokens},
      {"over_base_max", st.over_base_max},
      {"last_vision_ms", st.last_vision_ms},
      {"last_prefill_ms", st.last_prefill_ms},
      {"last_compact_ms", st.last_compact_ms},
      {"last_entropy_mass", st.last_entropy_mass},
      {"committed_turns", st.committed_turns},
      {"resident_tier", st.resident_tier},
      {"offload_bytes", st.offload_bytes},
      {"last_offload_ms", st.last_offload_ms},
      {"last_reload_ms", st.last_reload_ms},
      {"live_frames_injected", st.live_frames_injected},
      {"stage", stage_name},
  };
  if constexpr (requires { st.rope_offset; }) {
    j["rope_offset"] = st.rope_offset;
  }
  return j;
}

}  // namespace umminfer::stage
