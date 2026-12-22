// SPDX-License-Identifier: Apache-2.0
// Pure Sky Agent Loop state machine, stroke-repeat fingerprinting, and
// non-blocking async action ledger (ROS2 terminal states + BT conditional
// invalidation + RTC channel preemption). Decoupled from lws/ZMQ for direct
// unit testing and clean module boundaries.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "computer_dsl.hpp"
#include "sky_intent.hpp"

namespace umminfer::serve_detail {

struct SkyAgentLoop {
  enum class Phase { kIdle, kThinking, kWaitingTool, kWaitingSafety };

  Phase phase = Phase::kIdle;
  uint64_t run_epoch = 0;
  // Set true when the VLM emits a non-done tool batch into visual KV without
  // a matching `<tool_result>` yet; cleared on normal `handle_computer_results`
  // processing or when `start_response` sends `visual_close_aborted_tool=true`.
  bool has_unclosed_tool_call = false;
  // Set true on `interrupt()` so stale in-flight `computer.command.results`
  // are dropped cleanly; cleared on `emit_sky_commands()` / `begin_user_turn()`.
  bool stale_batch_discard = false;
  // True while executing a multi-step action goal (vs pure visual Q&A).
  bool task_active = false;

  std::string goal;
  std::string last_batch_sig;
  std::string prev_prev_batch_sig;
  std::deque<std::string> recent_sigs;
  std::unordered_set<std::string> drawn_stroke_sigs;
  std::string last_draw_region_summary;
  std::string last_repeat_kind;
  bool last_batch_draw_or_clear = false;
  bool last_batch_was_alternating_cycle = false;
  bool last_batch_is_zoom_hotkey = false;
  bool last_batch_is_scroll = false;
  bool last_batch_hit_excalidraw_panel = false;
  bool last_batch_screen_changed = true;
  int canvas_clear_count = 0;
  int consecutive_repeat_batches = 0;
  int consecutive_same_action_streak = 0;
  int consecutive_pingpong_streak = 0;
  int consecutive_short_cycle_streak = 0;
  int consecutive_no_change_batches = 0;
  bool repeat_batch_warning_pending = false;
  int nudge_count = 0;
  int retry_count = 0;
  std::vector<std::string> executed_steps;
  std::vector<std::string> session_notes;
  std::vector<std::string> pending_live_utterances;
  std::string last_live_user_message;

  struct AsyncToolRecord {
    std::string batch_id;
    std::string kind;
    std::string channel = "motor";           // motor | io | build | control
    std::string terminal_status = "running"; // running | succeeded | failed | canceled | preempted | invalidated | expired
    std::string summary;
    std::string output;
    std::string error;
    int step = 0;
    uint64_t action_epoch = 0;
    int64_t frame_epoch = 0;
    int ttl_ms = 4000;
    bool ok = true;
    int64_t ts_ms = 0;
  };
  std::deque<AsyncToolRecord> async_in_flight;
  std::deque<AsyncToolRecord> async_completed;
  std::deque<std::string> recent_completed_ids;
  bool last_async_had_error = false;
  bool last_async_had_invalidated = false;

  void clear_async_queue() {
    async_in_flight.clear();
    async_completed.clear();
    recent_completed_ids.clear();
    last_async_had_error = false;
    last_async_had_invalidated = false;
  }

  void track_async_in_flight(AsyncToolRecord rec) {
    if (rec.batch_id.empty()) return;
    for (const auto& done : async_completed) {
      if (done.batch_id == rec.batch_id) return;
    }
    for (const auto& done_id : recent_completed_ids) {
      if (done_id == rec.batch_id) return;
    }
    for (auto& existing : async_in_flight) {
      if (existing.batch_id == rec.batch_id) {
        existing = std::move(rec);
        return;
      }
    }
    async_in_flight.push_back(std::move(rec));
    while (async_in_flight.size() > 16) {
      async_in_flight.pop_front();
    }
  }

  void complete_async_tool(const std::string& batch_id,
                           const std::string& kind, bool ok,
                           const std::string& summary, std::string output,
                           const std::string& error, int64_t now_ms,
                           const std::string& terminal_status = "") {
    AsyncToolRecord rec;
    rec.batch_id = batch_id;
    rec.kind = kind.empty() ? std::string("tool") : kind;
    rec.summary = summary;
    rec.ok = ok;
    rec.terminal_status = terminal_status.empty()
                              ? (ok ? std::string("succeeded") : std::string("failed"))
                              : terminal_status;
    rec.output = std::move(output);
    rec.error = error;
    rec.ts_ms = now_ms;
    for (auto it = async_in_flight.begin(); it != async_in_flight.end(); ++it) {
      if (!batch_id.empty() && it->batch_id == batch_id) {
        rec.step = it->step;
        rec.channel = it->channel;
        rec.action_epoch = it->action_epoch;
        rec.frame_epoch = it->frame_epoch;
        if (rec.kind == "tool" && !it->kind.empty()) rec.kind = it->kind;
        if (rec.summary.empty()) rec.summary = it->summary;
        async_in_flight.erase(it);
        break;
      }
    }
    if (!batch_id.empty()) {
      recent_completed_ids.push_back(batch_id);
      while (recent_completed_ids.size() > 32) recent_completed_ids.pop_front();
    }
    async_completed.push_back(std::move(rec));
    while (async_completed.size() > 16) {
      async_completed.pop_front();
    }
  }

  std::vector<std::string> cancel_or_preempt_actions(
      const std::string& batch_id, const std::string& channel,
      const std::string& terminal_status, const std::string& reason,
      int64_t now_ms) {
    std::vector<std::string> affected;
    const bool match_all = (batch_id.empty() && (channel.empty() || channel == "all"));
    const bool clean_cancel =
        (terminal_status == "preempted" || terminal_status == "canceled");
    for (auto it = async_in_flight.begin(); it != async_in_flight.end();) {
      const bool match_id = (!batch_id.empty() && it->batch_id == batch_id);
      const bool match_ch =
          (batch_id.empty() && !channel.empty() && it->channel == channel);
      if (match_all || match_id || match_ch) {
        AsyncToolRecord rec = std::move(*it);
        it = async_in_flight.erase(it);
        affected.push_back(rec.batch_id);
        rec.terminal_status = terminal_status;
        rec.ok = clean_cancel;
        rec.error = reason.empty() ? terminal_status
                                   : (terminal_status + ": " + reason);
        rec.ts_ms = now_ms;
        if (!rec.batch_id.empty()) {
          recent_completed_ids.push_back(rec.batch_id);
          while (recent_completed_ids.size() > 32) recent_completed_ids.pop_front();
        }
        async_completed.push_back(std::move(rec));
        while (async_completed.size() > 16) async_completed.pop_front();
      } else {
        ++it;
      }
    }
    return affected;
  }

  std::vector<std::string> expire_stale_actions(int64_t now_ms) {
    std::vector<std::string> expired;
    for (auto it = async_in_flight.begin(); it != async_in_flight.end();) {
      if (it->ttl_ms > 0 && it->ts_ms > 0 && (now_ms - it->ts_ms) > it->ttl_ms) {
        AsyncToolRecord rec = std::move(*it);
        it = async_in_flight.erase(it);
        expired.push_back(rec.batch_id);
        rec.terminal_status = "expired";
        rec.ok = false;
        rec.error = "lease_expired";
        rec.ts_ms = now_ms;
        if (!rec.batch_id.empty()) {
          recent_completed_ids.push_back(rec.batch_id);
          while (recent_completed_ids.size() > 32) recent_completed_ids.pop_front();
        }
        async_completed.push_back(std::move(rec));
        while (async_completed.size() > 16) async_completed.pop_front();
      } else {
        ++it;
      }
    }
    return expired;
  }

  bool cancel_async_tool(const std::string& batch_id,
                         const std::string& reason, int64_t now_ms) {
    if (batch_id.empty()) return false;
    auto ids = cancel_or_preempt_actions(batch_id, "", "canceled", reason, now_ms);
    return !ids.empty();
  }

  static void extract_stroke_fingerprints(
      const std::vector<SkyCommand>& cmds,
      std::vector<std::string>& out_fps, std::string& out_region) {
    out_fps.clear();
    out_region.clear();
    std::vector<std::vector<std::pair<double, double>>> strokes;
    double min_x = 1e9, min_y = 1e9, max_x = -1e9, max_y = -1e9;
    for (const auto& c : cmds) {
      if (c.kind != SkyCommandKind::kDrag) {
        if (!strokes.empty() && !strokes.back().empty()) {
          strokes.emplace_back();
        }
        continue;
      }
      min_x = std::min({min_x, c.x, c.x2});
      min_y = std::min({min_y, c.y, c.y2});
      max_x = std::max({max_x, c.x, c.x2});
      max_y = std::max({max_y, c.y, c.y2});
      bool cont = false;
      if (!strokes.empty() && !strokes.back().empty()) {
        const auto& prev = strokes.back().back();
        if (std::hypot(prev.first - c.x, prev.second - c.y) <= 5.0) {
          strokes.back().emplace_back(c.x2, c.y2);
          cont = true;
        }
      }
      if (!cont) {
        if (strokes.empty() || !strokes.back().empty()) {
          strokes.emplace_back();
        }
        strokes.back().emplace_back(c.x, c.y);
        strokes.back().emplace_back(c.x2, c.y2);
      }
    }
    auto q_step = [](double v, double step) {
      return static_cast<int>(std::llround(v / step));
    };
    int non_empty = 0;
    for (const auto& st : strokes) {
      if (st.size() < 2) continue;
      ++non_empty;
      const auto& p0 = st.front();
      const auto& pm = st[st.size() / 2];
      const auto& p1 = st.back();
      const double span = std::hypot(p1.first - p0.first, p1.second - p0.second);
      const double step = (st.size() == 2 && span >= 400.0) ? 64.0 : 12.0;
      int x0 = q_step(p0.first, step), y0 = q_step(p0.second, step);
      int xm = q_step(pm.first, step), ym = q_step(pm.second, step);
      int x1 = q_step(p1.first, step), y1 = q_step(p1.second, step);
      if (st.size() == 2 && (x1 < x0 || (x1 == x0 && y1 < y0))) {
        std::swap(x0, x1);
        std::swap(y0, y1);
        xm = x1;
        ym = y1;
      }
      std::ostringstream oss;
      oss << (step > 20.0 ? "L:" : "S:") << x0 << "," << y0 << ":"
          << xm << "," << ym << ":" << x1 << "," << y1;
      out_fps.push_back(oss.str());
    }
    if (non_empty > 0 && min_x <= max_x && min_y <= max_y) {
      std::ostringstream r;
      r << non_empty << " strokes @ x=" << static_cast<int>(std::llround(min_x))
        << ".." << static_cast<int>(std::llround(max_x))
        << ",y=" << static_cast<int>(std::llround(min_y))
        << ".." << static_cast<int>(std::llround(max_y));
      out_region = r.str();
    }
  }

  static bool sig_is_zoom_hotkey(const std::string& sig) {
    if (sig.empty()) return false;
    const std::string low = lower_ascii(sig);
    return low.find("hotkey cmd+=") != std::string::npos ||
           low.find("hotkey cmd+-") != std::string::npos ||
           low.find("hotkey cmd++") != std::string::npos ||
           low.find("hotkey ctrl+=") != std::string::npos ||
           low.find("hotkey ctrl+-") != std::string::npos ||
           low.find("hotkey ctrl++") != std::string::npos;
  }

  bool is_busy() const noexcept { return phase != Phase::kIdle || task_active; }
  bool waiting_tool() const noexcept { return phase == Phase::kWaitingTool; }
  bool waiting_safety() const noexcept { return phase == Phase::kWaitingSafety; }

  void reset_batch_guards() {
    last_batch_sig.clear();
    prev_prev_batch_sig.clear();
    recent_sigs.clear();
    drawn_stroke_sigs.clear();
    last_draw_region_summary.clear();
    last_repeat_kind.clear();
    last_batch_draw_or_clear = false;
    last_batch_was_alternating_cycle = false;
    last_batch_is_zoom_hotkey = false;
    last_batch_is_scroll = false;
    last_batch_hit_excalidraw_panel = false;
    last_batch_screen_changed = true;
    canvas_clear_count = 0;
    consecutive_repeat_batches = 0;
    consecutive_same_action_streak = 0;
    consecutive_pingpong_streak = 0;
    consecutive_short_cycle_streak = 0;
    consecutive_no_change_batches = 0;
    repeat_batch_warning_pending = false;
    nudge_count = 0;
    retry_count = 0;
  }

  void begin_user_turn(const std::string& new_goal, bool is_continuation) {
    ++run_epoch;
    reset_batch_guards();
    pending_live_utterances.clear();
    last_live_user_message.clear();
    stale_batch_discard = false;
    phase = Phase::kThinking;
    if (is_continuation) {
      task_active = true;
    } else {
      goal = new_goal;
      executed_steps.clear();
      clear_async_queue();
      task_active = sky_looks_like_action_goal(new_goal);
    }
  }

  void interrupt() {
    ++run_epoch;
    phase = Phase::kIdle;
    task_active = false;
    reset_batch_guards();
    pending_live_utterances.clear();
    last_live_user_message.clear();
    clear_async_queue();
    stale_batch_discard = true;
  }

  void stop_task() {
    phase = Phase::kIdle;
    task_active = false;
    nudge_count = 0;
    retry_count = 0;
    pending_live_utterances.clear();
    last_live_user_message.clear();
    clear_async_queue();
  }

  void push_executed_step(std::string summary) {
    if (summary.empty()) return;
    executed_steps.push_back(std::move(summary));
    if (executed_steps.size() > 4) {
      executed_steps.erase(executed_steps.begin());
    }
  }

  void record_dispatched_batch(
      const std::string& sig, bool has_done, bool batch_draw_or_clear,
      bool batch_is_clear, bool batch_is_scroll = false,
      const std::vector<std::string>& stroke_fps = {},
      const std::string& draw_region = "",
      bool hit_excalidraw_panel = false) {
    last_batch_draw_or_clear = batch_draw_or_clear;
    last_batch_is_zoom_hotkey = sig_is_zoom_hotkey(sig);
    last_batch_is_scroll = batch_is_scroll;
    last_batch_hit_excalidraw_panel = hit_excalidraw_panel;
    const bool second_clear_attempt =
        !has_done && batch_is_clear && canvas_clear_count >= 1;
    size_t dup_strokes = 0;
    if (!has_done && !stroke_fps.empty() && !drawn_stroke_sigs.empty() &&
        (!batch_is_clear || second_clear_attempt)) {
      for (const auto& fp : stroke_fps) {
        if (drawn_stroke_sigs.count(fp) > 0) ++dup_strokes;
      }
    }
    size_t intra_dup_strokes = 0;
    if (!has_done && stroke_fps.size() >= 6) {
      std::unordered_set<std::string> seen_in_batch;
      seen_in_batch.reserve(stroke_fps.size());
      for (const auto& fp : stroke_fps) {
        if (!seen_in_batch.insert(fp).second) ++intra_dup_strokes;
      }
    }
    const bool intra_batch_stroke_loop =
        !has_done && stroke_fps.size() >= 6 &&
        (intra_dup_strokes * 2 >= stroke_fps.size());
    const bool canonical_stroke_repeat =
        !stroke_fps.empty() &&
        (dup_strokes * 100 >= stroke_fps.size() * 65);
    const bool seen_in_recent_cycle =
        !sig.empty() &&
        std::find(recent_sigs.begin(), recent_sigs.end(), sig) !=
            recent_sigs.end();
    const bool same_as_prev = !sig.empty() && (sig == last_batch_sig);
    const bool exact_pingpong = !sig.empty() && !same_as_prev &&
                                (sig == prev_prev_batch_sig);
    bool exact_short_cycle = false;
    if (!sig.empty() && !same_as_prev && !exact_pingpong) {
      const size_t n = recent_sigs.size();
      if ((n >= 3 && recent_sigs[n - 3] == sig) ||
          (n >= 4 && recent_sigs[n - 4] == sig)) {
        exact_short_cycle = true;
      }
    }
    const bool is_alternating = !same_as_prev && seen_in_recent_cycle;
    if (!has_done && !batch_is_scroll && same_as_prev) {
      consecutive_same_action_streak += 1;
    } else {
      consecutive_same_action_streak = 0;
    }
    if (!has_done && !batch_is_scroll && exact_pingpong) {
      consecutive_pingpong_streak += 1;
    } else {
      consecutive_pingpong_streak = 0;
    }
    if (!has_done && !batch_is_scroll && exact_short_cycle) {
      consecutive_short_cycle_streak += 1;
    } else {
      consecutive_short_cycle_streak = 0;
    }
    const bool is_repeat = !has_done &&
                           (same_as_prev || seen_in_recent_cycle ||
                            canonical_stroke_repeat ||
                            intra_batch_stroke_loop || second_clear_attempt);
    last_batch_was_alternating_cycle =
        !has_done && is_alternating && !batch_is_scroll;
    if (is_repeat) {
      consecutive_repeat_batches += 1;
      if (second_clear_attempt) {
        last_repeat_kind = "repeated_canvas_clear";
      } else if (intra_batch_stroke_loop) {
        last_repeat_kind = "intra_batch_duplicate_strokes";
      } else if (canonical_stroke_repeat) {
        last_repeat_kind = "repeated_same_strokes";
      } else if (is_alternating) {
        last_repeat_kind = "alternating_action_cycle";
      } else {
        last_repeat_kind = "repeated_same_action";
      }
    } else {
      consecutive_repeat_batches = 0;
      last_repeat_kind.clear();
      last_live_user_message.clear();
    }

    if (batch_is_clear) {
      canvas_clear_count += 1;
      drawn_stroke_sigs.clear();
    }
    for (const auto& fp : stroke_fps) {
      if (drawn_stroke_sigs.size() < 128) drawn_stroke_sigs.insert(fp);
    }
    if (!draw_region.empty()) {
      last_draw_region_summary = draw_region;
    }
    prev_prev_batch_sig = last_batch_sig;
    last_batch_sig = sig;
    if (!sig.empty()) {
      recent_sigs.push_back(sig);
      if (recent_sigs.size() > 12) {
        recent_sigs.pop_front();
      }
    }
    stale_batch_discard = false;
    if (!has_done) {
      phase = Phase::kWaitingTool;
      task_active = true;
      has_unclosed_tool_call = true;
    } else {
      phase = Phase::kIdle;
      task_active = false;
      has_unclosed_tool_call = false;
    }
    repeat_batch_warning_pending =
        !has_done &&
        ((is_repeat && !batch_is_scroll) ||
         (is_repeat && batch_is_scroll && consecutive_repeat_batches >= 4) ||
         hit_excalidraw_panel);
  }
};

}  // namespace umminfer::serve_detail
