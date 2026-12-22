// SPDX-License-Identifier: Apache-2.0
#include "umminfer/serve/realtime_api.hpp"

#include <libwebsockets.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "asr_common.hpp"
#include "atd_client.hpp"
#include "computer_dsl.hpp"
#include "computer_safety.hpp"
#include "early_warmup.hpp"
#include "echo_robust_vad.hpp"
#include "energy_vad.hpp"
#include "umminfer/audio/audio.hpp"
#include "umminfer/duplex/speaker_verifier.hpp"
#include "umminfer/pipeline/unified.hpp"
#include "umminfer/util/codec.hpp"

namespace umminfer {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

// Truncate a UTF-8 string to at most `max_bytes` WITHOUT ever slicing a
// multi-byte Chinese/Unicode code point in half (which crashes strict UTF-8
// JSON serializers like nlohmann::json::dump() with type_error.316!).
inline void utf8_truncate_safe(std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return;
  size_t n = max_bytes;
  // Walk back over any UTF-8 continuation bytes (10xxxxxx).
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) {
    --n;
  }
  // Verify the code point starting at the last lead byte fits within max_bytes.
  if (n > 0) {
    // Check if s[n - 1] starts a multi-byte sequence truncated at max_bytes.
    size_t lead = n;
    while (lead > 0 && (static_cast<unsigned char>(s[lead - 1]) & 0xC0) == 0x80) {
      --lead;
    }
    if (lead > 0) {
      const unsigned char b = static_cast<unsigned char>(s[lead - 1]);
      size_t need = 1;
      if ((b & 0xE0) == 0xC0) need = 2;
      else if ((b & 0xF0) == 0xE0) need = 3;
      else if ((b & 0xF8) == 0xF0) need = 4;
      if ((lead - 1) + need > n) {
        n = lead - 1;
      }
    }
  }
  s.resize(n);
}

inline std::string json_dump_safe(const json& j) {
  return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

constexpr size_t kMaxMessageBytes = 1u << 20;
constexpr size_t kMaxAudioBytes = 64u << 20;
// 200 ms of PCM16 mono 16 kHz. A preview request is submitted for every window
// of new audio while no request is in flight.
constexpr size_t kPreviewWindowBytes = 6400;
// Bound preview re-transcription to the most recent 15 s (16 kHz mono PCM16)
// so a long monologue stays O(1) per preview instead of O(N^2), and bound final
// commit to the trailing 45 s so long ambient-noise holds never exceed ASR
// positional-encoding limits or OOM.
constexpr size_t kMaxPreviewSpanBytes = 32000u * 15u;
constexpr size_t kMaxFinalSpanBytes = 32000u * 45u;
constexpr size_t kMaxRealtimeSessions = 64;
constexpr size_t kMaxOutboundFrames = 1024;
constexpr size_t kMaxRealtimeAudioDeltaPcmBytes = 256u << 10;
// 300 ms of PCM16 mono 16 kHz = 9,600 bytes. On VAD onset the turn slice
// starts this far before the onset frame so initial consonants are retained.
constexpr size_t kPreRollBytes = 16000 * 2 * 300 / 1000;
// Bounded idle audio retention (2 s of 16 kHz PCM16) when Fish ATD drives turn
// detection so an open idle session stays O(1) memory while keeping full pre-roll.
constexpr size_t kAtdIdleKeepBytes = 16000 * 2 * 2;

// Wave 140: Non-blocking ZMQ REQ/REP worker pushing live video frames straight
// into InklingControlServer (`visual_live_append`) WITHOUT blocking the
// libwebsockets loop or waiting for an active generation turn to finish!
class LiveVisualCtrlClient {
 public:
  struct FrameJob {
    std::string session_id;
    std::string image_url;
    std::string meta;
    std::string system_prompt;
    std::string tools_json;
    int budget_tokens = 16384;
    int64_t frame_seq = 0;
    bool wait_idle = false;
    std::string reasoning_effort;
  };
  using ReplyCallback = std::function<void(std::string session_id, json reply)>;

  bool start(std::string endpoint, ReplyCallback on_reply) {
    stop();
    if (endpoint.empty()) return false;
    endpoint_ = std::move(endpoint);
    on_reply_ = std::move(on_reply);
    stop_flag_.store(false, std::memory_order_release);
    enabled_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() { run_loop(); });
    return true;
  }

  void stop() {
    if (!enabled_.exchange(false, std::memory_order_acq_rel)) return;
    stop_flag_.store(true, std::memory_order_release);
    cv_.notify_all();
    inflight_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  bool enabled() const { return enabled_.load(std::memory_order_acquire); }
  const std::string& endpoint() const { return endpoint_; }

  // Coalesces per session so rapid screen/camera frames always push the freshest
  // frame without growing a backlog.
  void enqueue(FrameJob job) {
    if (!enabled()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++frames_received_;
      const std::string sid = job.session_id;
      if (pending_by_sid_.find(sid) == pending_by_sid_.end()) {
        order_.push_back(sid);
      } else {
        ++frames_coalesced_;
      }
      pending_by_sid_[sid] = std::move(job);
    }
    cv_.notify_one();
  }

  void copy_stats(uint64_t& received, uint64_t& coalesced,
                  uint64_t& ingested) {
    std::lock_guard<std::mutex> lk(mu_);
    received = frames_received_;
    coalesced = frames_coalesced_;
    ingested = frames_ingested_;
  }

  // Synchronizes pending/in-flight background frame ingestion for `sid` right
  // before a query runs so `query` NEVER races ahead of the latest screen frame
  // and never ingests the same frame_seq twice.
  // Returns true if the caller should attach `latest_screen_image_url` directly
  // on the query (because we cancelled an unstarted pending job or latest_seq
  // has not been ingested yet).
  bool prepare_for_query(const std::string& sid, int64_t latest_seq) {
    if (!enabled()) return true;
    std::unique_lock<std::mutex> lk(mu_);
    // Drop any queued-but-not-yet-sent job for this session; query will attach
    // the exact latest frame synchronously in one shot.
    if (pending_by_sid_.erase(sid) > 0) {
      return true;
    }
    // If the worker is currently mid-RPC for `sid`, wait briefly (~45ms at 8K)
    // so that frame finishes landing cleanly in KV before query acquires the engine.
    if (inflight_sid_ == sid) {
      inflight_cv_.wait_for(lk, std::chrono::milliseconds(600), [&]() {
        return inflight_sid_ != sid || stop_flag_.load(std::memory_order_acquire);
      });
    }
    auto it = last_ingested_seq_by_sid_.find(sid);
    const int64_t done_seq = (it != last_ingested_seq_by_sid_.end()) ? it->second : 0;
    return latest_seq > done_seq;
  }

  void mark_ingested(const std::string& sid, int64_t seq) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& cur = last_ingested_seq_by_sid_[sid];
    if (seq > cur) cur = seq;
  }

  void drop_session(const std::string& sid) {
    std::lock_guard<std::mutex> lk(mu_);
    pending_by_sid_.erase(sid);
    last_ingested_seq_by_sid_.erase(sid);
  }

 private:
  void run_loop() {
    void* ctx = zmq_ctx_new();
    void* sock = nullptr;
    auto reset_sock = [&]() {
      if (sock) {
        zmq_close(sock);
        sock = nullptr;
      }
      sock = zmq_socket(ctx, ZMQ_REQ);
      const int linger = 0;
      const int rcv_to = 3000;
      const int snd_to = 3000;
      zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof(linger));
      zmq_setsockopt(sock, ZMQ_RCVTIMEO, &rcv_to, sizeof(rcv_to));
      zmq_setsockopt(sock, ZMQ_SNDTIMEO, &snd_to, sizeof(snd_to));
      zmq_connect(sock, endpoint_.c_str());
    };
    reset_sock();
    while (!stop_flag_.load(std::memory_order_acquire)) {
      FrameJob job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
          return stop_flag_.load(std::memory_order_acquire) || !order_.empty();
        });
        if (stop_flag_.load(std::memory_order_acquire)) break;
        const std::string sid = std::move(order_.front());
        order_.pop_front();
        auto it = pending_by_sid_.find(sid);
        if (it == pending_by_sid_.end()) continue;
        job = std::move(it->second);
        pending_by_sid_.erase(it);
        inflight_sid_ = job.session_id;
        inflight_seq_ = job.frame_seq;
      }
      auto clear_inflight = [&](bool ok_ingested) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (ok_ingested && job.frame_seq > 0) {
            ++frames_ingested_;
            auto& cur = last_ingested_seq_by_sid_[job.session_id];
            if (job.frame_seq > cur) cur = job.frame_seq;
          }
          inflight_sid_.clear();
          inflight_seq_ = 0;
        }
        inflight_cv_.notify_all();
      };
      std::string body;
      try {
        json req = {
            {"op", "visual_live_append"},
            {"session_id", job.session_id},
            {"image_url", job.image_url},
            {"meta", job.meta},
            {"system_prompt", job.system_prompt},
            {"tools_json", job.tools_json},
            {"budget_tokens", job.budget_tokens},
            {"frame_seq", job.frame_seq},
            {"wait_idle", job.wait_idle},
        };
        if (!job.reasoning_effort.empty()) {
          req["reasoning_effort"] = job.reasoning_effort;
        }
        body = json_dump_safe(req);
      } catch (const std::exception& e) {
        std::cerr << "realtime LiveVisualCtrlClient serialize error: " << e.what() << "\n";
        clear_inflight(false);
        continue;
      }
      if (zmq_send(sock, body.data(), body.size(), 0) < 0) {
        clear_inflight(false);
        reset_sock();
        continue;
      }
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int rc = zmq_msg_recv(&msg, sock, 0);
      if (rc <= 0) {
        zmq_msg_close(&msg);
        clear_inflight(false);
        reset_sock();
        continue;
      }
      std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                      static_cast<size_t>(rc));
      zmq_msg_close(&msg);
      bool ok_ingested = false;
      try {
        json rep = json::parse(raw);
        ok_ingested = (rep.value("status", "") == "ok");
        clear_inflight(ok_ingested);
        if (on_reply_) on_reply_(job.session_id, std::move(rep));
      } catch (...) {
        clear_inflight(false);
      }
    }
    if (sock) zmq_close(sock);
    if (ctx) zmq_ctx_term(ctx);
  }

  std::string endpoint_;
  ReplyCallback on_reply_;
  std::atomic<bool> enabled_{false};
  std::atomic<bool> stop_flag_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable inflight_cv_;
  std::deque<std::string> order_;
  std::unordered_map<std::string, FrameJob> pending_by_sid_;
  std::string inflight_sid_;
  int64_t inflight_seq_ = 0;
  std::unordered_map<std::string, int64_t> last_ingested_seq_by_sid_;
  uint64_t frames_received_ = 0;
  uint64_t frames_coalesced_ = 0;
  uint64_t frames_ingested_ = 0;
  std::thread worker_;
};

// Wave 162 Tier 2: Background Hopper NVLink CUDA IPC physical KV sync pool.
// Syncs same-model visual KV pages directly across GPU lanes (`kv_export_ipc`
// -> `kv_import_ipc`, < 0.5 ms over NVLink P2P) without blocking libwebsockets
// or contending with the live video-frame control channel.
class KvIpcSyncPool {
 public:
  static constexpr int kMaxLanes = 4;
  struct SyncJob {
    std::string session_base;
    int src_lane = 0;
    std::string src_sid;
    std::vector<int> dst_lanes;
    std::vector<std::string> dst_sids;
    int budget_tokens = 8192;
    uint64_t kv_epoch = 0;
  };

  bool start(const std::array<std::string, kMaxLanes>& endpoints) {
    stop();
    int count = 0;
    for (int i = 0; i < kMaxLanes; ++i) {
      endpoints_[i] = endpoints[i];
      if (!endpoints_[i].empty()) ++count;
    }
    if (count < 2) return false;
    stop_flag_.store(false, std::memory_order_release);
    enabled_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() { run_loop(); });
    return true;
  }

  void stop() {
    if (!enabled_.exchange(false, std::memory_order_acq_rel)) return;
    stop_flag_.store(true, std::memory_order_release);
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  bool enabled() const { return enabled_.load(std::memory_order_acquire); }

  void enqueue_sync(SyncJob job) {
    if (!enabled() || job.dst_lanes.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      const std::string key = job.session_base;
      if (pending_.find(key) == pending_.end()) {
        order_.push_back(key);
      }
      pending_[key] = std::move(job);
    }
    cv_.notify_one();
  }

  uint64_t synced_epoch(const std::string& dst_sid) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = synced_epoch_by_sid_.find(dst_sid);
    return it != synced_epoch_by_sid_.end() ? it->second : 0;
  }

  void drop_session(const std::string& session_base) {
    std::lock_guard<std::mutex> lk(mu_);
    pending_.erase(session_base);
    for (int i = 0; i < kMaxLanes; ++i) {
      synced_epoch_by_sid_.erase(session_base + ":lane" + std::to_string(i));
    }
  }

 private:
  void run_loop() {
    void* ctx = zmq_ctx_new();
    std::array<void*, kMaxLanes> socks{};
    auto ensure_sock = [&](int lane) -> void* {
      if (lane < 0 || lane >= kMaxLanes || endpoints_[lane].empty()) return nullptr;
      if (!socks[lane]) {
        void* s = zmq_socket(ctx, ZMQ_REQ);
        const int linger = 0;
        const int to_ms = 250;
        zmq_setsockopt(s, ZMQ_LINGER, &linger, sizeof(linger));
        zmq_setsockopt(s, ZMQ_RCVTIMEO, &to_ms, sizeof(to_ms));
        zmq_setsockopt(s, ZMQ_SNDTIMEO, &to_ms, sizeof(to_ms));
        zmq_connect(s, endpoints_[lane].c_str());
        socks[lane] = s;
      }
      return socks[lane];
    };
    auto reset_sock = [&](int lane) {
      if (lane < 0 || lane >= kMaxLanes) return;
      if (socks[lane]) {
        zmq_close(socks[lane]);
        socks[lane] = nullptr;
      }
    };
    auto rpc = [&](int lane, const json& req, json& rep) -> bool {
      void* s = ensure_sock(lane);
      if (!s) return false;
      const std::string body = json_dump_safe(req);
      if (zmq_send(s, body.data(), body.size(), 0) < 0) {
        reset_sock(lane);
        return false;
      }
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int rc = zmq_msg_recv(&msg, s, 0);
      if (rc <= 0) {
        zmq_msg_close(&msg);
        reset_sock(lane);
        return false;
      }
      std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                      static_cast<size_t>(rc));
      zmq_msg_close(&msg);
      try {
        rep = json::parse(raw);
        return rep.value("status", "") == "ok";
      } catch (...) {
        return false;
      }
    };

    while (!stop_flag_.load(std::memory_order_acquire)) {
      SyncJob job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
          return stop_flag_.load(std::memory_order_acquire) || !order_.empty();
        });
        if (stop_flag_.load(std::memory_order_acquire)) break;
        const std::string key = std::move(order_.front());
        order_.pop_front();
        auto it = pending_.find(key);
        if (it == pending_.end()) continue;
        job = std::move(it->second);
        pending_.erase(it);
      }
      json exp_rep;
      if (!rpc(job.src_lane,
               {{"op", "kv_export_ipc"},
                {"session_id", job.src_sid},
                {"wait_idle", false}},
               exp_rep)) {
        continue;
      }
      const double export_ms = exp_rep.value("transfer_ms", 0.0);
      for (size_t i = 0; i < job.dst_lanes.size() && i < job.dst_sids.size(); ++i) {
        const int dst_lane = job.dst_lanes[i];
        const std::string& dst_sid = job.dst_sids[i];
        if (dst_lane == job.src_lane) continue;
        json imp_req = {
            {"op", "kv_import_ipc"},
            {"session_id", dst_sid},
            {"ipc_handle_hex", exp_rep.value("ipc_handle_hex", "")},
            {"src_gpu", exp_rep.value("src_gpu", 0)},
            {"cur_tokens", exp_rep.value("cur_tokens", 0)},
            {"frames_ingested", exp_rep.value("frames_ingested", 0)},
            {"committed_turns", exp_rep.value("committed_turns", 0)},
            {"fp8_kv", exp_rep.value("fp8_kv", false)},
            {"has_mtp", exp_rep.value("has_mtp", false)},
            {"has_dflash2", exp_rep.value("has_dflash2", false)},
            {"total_bytes", exp_rep.value("total_bytes", size_t{0})},
            {"total_saved_pages", exp_rep.value("total_saved_pages", size_t{0})},
            {"budget_tokens", job.budget_tokens},
            {"wait_idle", false},
        };
        if (exp_rep.contains("slot_saved_blocks")) {
          imp_req["slot_saved_blocks"] = exp_rep["slot_saved_blocks"];
        }
        json imp_rep;
        if (rpc(dst_lane, imp_req, imp_rep)) {
          {
            std::lock_guard<std::mutex> lk(mu_);
            auto& cur = synced_epoch_by_sid_[dst_sid];
            if (job.kv_epoch > cur) cur = job.kv_epoch;
          }
          std::cerr << "realtime kv_ipc_sync src_lane=" << job.src_lane
                    << " dst_lane=" << dst_lane
                    << " sid=" << dst_sid
                    << " epoch=" << job.kv_epoch
                    << " tokens=" << exp_rep.value("cur_tokens", 0)
                    << " bytes=" << exp_rep.value("total_bytes", size_t{0})
                    << " export_ms=" << std::fixed << std::setprecision(2) << export_ms
                    << " import_ms=" << imp_rep.value("import_ms", 0.0) << "\n";
        }
      }
    }
    for (int i = 0; i < kMaxLanes; ++i) {
      if (socks[i]) zmq_close(socks[i]);
    }
    if (ctx) zmq_ctx_term(ctx);
  }

  std::array<std::string, kMaxLanes> endpoints_{};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> stop_flag_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> order_;
  std::unordered_map<std::string, SyncJob> pending_;
  std::unordered_map<std::string, uint64_t> synced_epoch_by_sid_;
  std::thread worker_;
};

inline bool sky_looks_like_action_goal(std::string_view text);

struct RealtimeSession {
  std::string incoming;
  // PCM appended by the client. With server VAD the completed turns are
  // erased, so this holds the current turn only.
  std::string audio;
  std::string request_id;
  // Cumulative text the stage has streamed so far. Partial events carry the
  // cumulative value: the client Assembler replaces its provisional segment.
  std::string partial_text;
  std::deque<std::string> outbound;
  Clock::time_point deadline;
  int64_t max_tokens = 128;
  // Per-session reasoning effort forwarded to the stage as the existing
  // `reasoning_effort` request param. Empty leaves the stage default (low).
  // Realtime instant turns set "none" to skip the hidden <think> stall.
  std::string reasoning_effort;
  bool ready = false;
  bool close_after_write = false;

  // Incremental submission and interruption state.
  bool request_is_final = false;
  size_t committed_audio = 0;  // bytes already sent in the last submit
  // Bytes owned by the turn that was just committed. reset_turn erases
  // exactly these; audio appended after the final submit starts the next
  // turn. Without this the buffer grew across turns (turn_audio_start is 0
  // on a normal turn, so erase(0, 0) kept everything).
  size_t final_committed = 0;
  size_t turn_audio_start = 0; // offset of the current turn in `audio`
  // Monotonic byte count erased from the front of `audio`, so async Fish ATD
  // chunk coordinates map cleanly back into `audio` across turn resets.
  size_t audio_base_offset = 0;
  // Parallel GTCRN-denoised 16 kHz PCM16 ring aligned to absolute byte offsets.
  std::string clean_audio;
  size_t clean_audio_base_offset = 0;
  std::string atd_pending_pcm;
  bool atd_started = false;
  bool atd_need_first_chunk = true;
  uint64_t atd_generation = 0;
  int64_t segment_id = 0;      // increments per turn under server VAD
  int64_t partial_count = 0;
  bool speech_open = false;
  std::unique_ptr<serve_detail::EchoRobustVad> vad;
  Clock::time_point first_audio_at;
  bool have_first_audio = false;
  bool first_partial_logged = false;
  long long turn_started_ms = 0;
  long long last_interrupt_ms = 0;

  // Optional wire-enrolled speaker lock. When enrolled, a turn is submitted to
  // ASR only after its voiceprint matches; an unmatched turn is discarded.
  duplex::MfccSpeakerVerifier speaker_verifier;
  bool neural_speaker_enrolled = false;
  bool turn_speaker_verified = false;
  bool turn_speaker_rejected = false;
  float last_speaker_score = 0.0f;
  bool speaker_score_valid = false;

  // Spoken response. The realtime listener stays a pure ASR surface unless
  // session.update enables audio_output and a unified engine is attached.
  bool audio_output = false;
  bool playback_ack = false;
  bool echo_suppression = true;
  std::string voice = "vivian";
  std::string unified_session;
  std::string response_request_id;
  std::string response_leg_error;
  Clock::time_point response_deadline{};
  int64_t response_segment = -1;
  // Playback acknowledgement belongs to one response id. Only cursors carried
  // by audio.delta/audio.done are valid; response.text.delta emission is not
  // evidence that any audio was played.
  bool response_generation_complete = false;
  std::string response_text;
  std::set<size_t> response_issued_cursors{0};
  size_t response_ack_cursor = 0;

  // W4 NS-04 streaming early warmup. A stable incremental ASR preview arms a
  // provisional VLM->TTS response before the turn-final ASR. While held, its
  // serialized wire frames stay in held_outbound instead of the socket queue;
  // commit flushes them only after the final transcript confirms the command.
  bool warmup_held = false;
  std::string warmup_eligible_text;
  std::deque<std::string> held_outbound;
  serve_detail::EarlyWarmupGate warmup_gate;

  // Wave 133: Real-time Sky Computer-Use + PR #1 `visual_shared` live screen
  // watching (text-first, zero TTS overhead when audio_output == false).
  bool computer_use = false;
  bool computer_async_tools = false;
  bool computer_fuse_frame_query = false;
  bool computer_compact_action_tags = false;
  bool computer_single_token_action = false;
  bool computer_interleaved_dual_engine = false;
  bool computer_action_preemption = false;
  bool computer_early_dispatch = true;
  bool computer_speculative_verify = false;
  int computer_action_ttl_ms = 4000;
  uint64_t next_action_epoch = 0;
  int computer_max_thinking_tokens = 0;
  std::string computer_skill_profile;
  int visual_budget_tokens = 16384;
  int max_computer_steps = 1000;
  int computer_step_count = 0;
  uint64_t video_frames_received = 0;
  uint64_t video_frames_coalesced = 0;

  // Wave 154/155: N-Way Shared-KV Interleaved Async Pool (up to 4 physical VLM
  // lanes). Only active when `computer_interleaved_dual_engine` is requested
  // AND `unified_->has_dual_vlm()` is true so single-GPU deployments never
  // suffer lock contention or latency regression.
  static constexpr int kMaxVlmLanes = 4;
  struct DualLaneState {
    std::string request_id;
    int64_t segment = -1;
    uint64_t interleave_seq = 0;
    int64_t frame_seq = 0;
    Clock::time_point deadline{};
    std::string response_text;
    serve_detail::SkyTagStreamFilter sky_filter;
    bool generation_complete = false;
    bool early_dispatched = false;
    bool is_speculative_verify = false;
    std::string verify_target_batch_id;
    std::string verify_target_cmd_sig;
    std::string verify_target_response_id;

    bool active() const { return !request_id.empty(); }
    void reset() {
      request_id.clear();
      segment = -1;
      interleave_seq = 0;
      frame_seq = 0;
      deadline = {};
      response_text.clear();
      sky_filter.reset();
      generation_complete = false;
      early_dispatched = false;
      is_speculative_verify = false;
      verify_target_batch_id.clear();
      verify_target_cmd_sig.clear();
      verify_target_response_id.clear();
    }
  };
  DualLaneState dual_lanes[kMaxVlmLanes];
  int64_t dual_lane_last_frame_seq[kMaxVlmLanes] = {0, 0, 0, 0};
  bool dual_lane_seeded[kMaxVlmLanes] = {false, false, false, false};
  int next_vlm_lane = 0;
  uint64_t interleave_seq_counter = 0;
  uint64_t last_committed_interleave_seq = 0;
  uint64_t shared_kv_epoch = 0;
  std::string last_committed_action_delta;
  serve_detail::ScreenContext screen_ctx;
  // Fallback clock for desktop clients that omit timestamp_sec: elapsed since
  // the first screen frame of this session.
  Clock::time_point visual_clock_start{};
  bool visual_clock_started = false;
  std::string latest_screen_image_url;
  bool latest_screen_dirty = false;
  // Single-use vernier zoom crop attached ONLY to the immediate next query
  // without clobbering the persistent full-screen `latest_screen_image_url`.
  std::string pending_zoom_image_url;
  int64_t last_query_attached_frame_seq = 0;
  int sky_turns_since_attached_img = 0;
  std::string visual_ingest_request_id;
  bool visual_memory_active = false;
  serve_detail::SkyTagStreamFilter sky_filter;
  std::string pending_safety_check_id;
  std::string pending_safety_response_id;
  std::vector<serve_detail::SkyCommand> pending_safety_commands;
  uint64_t next_sky_batch_no = 0;
  std::string active_sky_user_text;
  std::vector<std::pair<std::string, std::string>> sky_history;
  int atd_active_speak_chunks = 0;
  bool response_in_thinking = false;
  bool response_early_dispatched = false;
  bool preview_stop_fired = false;
  bool visual_close_aborted_think = false;
  std::optional<json> pending_early_tool_result;
  bool pending_async_wake = false;
  std::string last_response_role = "user";
  std::string last_response_tool;

  // Single strongly-typed Sky Agent Loop state machine (replaces scattered
  // ad-hoc booleans & guards with explicit Phase + monotonic run_epoch +
  // unclosed-tool-call KV tracking).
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

    // Wave 151: Non-blocking asynchronous tool queue. Tools may acknowledge
    // immediately with status="running" while executing off the critical path;
    // their completions arrive later via `computer.async.result` and drain
    // automatically into the very next VLM turn alongside live video frames.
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
        const std::vector<serve_detail::SkyCommand>& cmds,
        std::vector<std::string>& out_fps, std::string& out_region) {
      out_fps.clear();
      out_region.clear();
      std::vector<std::vector<std::pair<double, double>>> strokes;
      double min_x = 1e9, min_y = 1e9, max_x = -1e9, max_y = -1e9;
      for (const auto& c : cmds) {
        if (c.kind != serve_detail::SkyCommandKind::kDrag) {
          // Non-drag command (e.g. press 7) separates strokes.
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
        // Use 64px coarse quantization for long single-span box edges (>=400px)
        // so 40px-shifted giant rectangle redraws cannot evade loop detection,
        // while keeping crisp 12px resolution for normal strokes/details.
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
      const std::string low = serve_detail::lower_ascii(sig);
      return low.find("hotkey cmd+=") != std::string::npos ||
             low.find("hotkey cmd+-") != std::string::npos ||
             low.find("hotkey cmd++") != std::string::npos ||
             low.find("hotkey ctrl+=") != std::string::npos ||
             low.find("hotkey ctrl+-") != std::string::npos ||
             low.find("hotkey ctrl++") != std::string::npos;
    }

    bool is_busy() const noexcept {
      return phase != Phase::kIdle || task_active;
    }
    bool waiting_tool() const noexcept { return phase == Phase::kWaitingTool; }
    bool waiting_safety() const noexcept {
      return phase == Phase::kWaitingSafety;
    }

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
      // Keep `has_unclosed_tool_call` intact so `start_response` can close any
      // dangling DSML tool call via `visual_close_aborted_tool=true`.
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
      // Keep `has_unclosed_tool_call` intact so the next user turn closes KV.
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

    // Non-blocking diagnostic telemetry tracker: NEVER blocks or kills valid
    // model tool calls! Always dispatches and records factual repeat/occlusion
    // observations so the model receives crisp hints and self-corrects.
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
  } sky;
};

inline bool sky_is_continuation_utterance(std::string_view raw) {
  std::string s = serve_detail::trim_ascii(raw);
  std::string low = serve_detail::lower_ascii(s);
  if (low == "continue" || low == "go on" || low == "keep going" ||
      low == "next" || low == "resume") {
    return true;
  }
  static const char* kCont[] = {
      "继续", "继续呀", "继续啊", "继续吧", "接着做", "接着画", "继续画",
      "往下走", "继续操作", "接着来"};
  for (const char* p : kCont) {
    if (s == p || (s.size() <= 18 && s.find(p) != std::string::npos)) {
      return true;
    }
  }
  return false;
}

// High-precision stop detector for streaming Partial-ASR previews (~150 ms):
// triggers immediate sub-200ms halt ONLY on unambiguous explicit stops with
// zero negation and zero pivot follow-up verb.
inline bool sky_is_early_preview_stop_command(std::string_view raw) {
  const std::string s = serve_detail::trim_ascii(raw);
  if (s.empty() || s.size() > 36) return false;
  const std::string low = serve_detail::lower_ascii(s);
  static const char* kNegations[] = {
      "不要停", "别停", "不停", "don't stop", "don’t stop",
      "dont stop", "do not stop", "keep going"};
  for (const char* neg : kNegations) {
    if (s.find(neg) != std::string::npos ||
        low.find(neg) != std::string::npos) {
      return false;
    }
  }
  static const char* kPivotFollowup[] = {
      "把", "打开", "关掉", "关闭", "换", "搞个", "帮我", "重录",
      "重新", "再打开", "切到", "切回", "搜索", "改画", "改成", "画个",
      "open ", "close ", "switch ", "instead", "search ", "draw "};
  for (const char* pf : kPivotFollowup) {
    if (s.find(pf) != std::string::npos ||
        low.find(pf) != std::string::npos) {
      return false;
    }
  }
  static const char* kHardZhStops[] = {
      "停下", "停一下", "停下来", "停一停", "停止", "先停", "停手", "打住",
      "别动", "不要动", "别画了", "不要画了", "别点了", "不要点了",
      "别关了", "不要关了", "别玩了", "不要玩了", "不玩了", "取消", "暂停"};
  if (s == "停" || s == "停！" || s == "停。" || s == "停!") return true;
  for (const char* kw : kHardZhStops) {
    if (s.find(kw) != std::string::npos) return true;
  }
  static const char* kHardEnStops[] = {"stop", "cancel", "halt", "abort", "freeze"};
  for (const char* kw : kHardEnStops) {
    const std::string_view k(kw);
    size_t pos = 0;
    while ((pos = low.find(k, pos)) != std::string::npos) {
      const bool left_ok =
          (pos == 0 ||
           !std::isalnum(static_cast<unsigned char>(low[pos - 1])));
      const size_t end = pos + k.size();
      const bool right_ok =
          (end == low.size() ||
           !std::isalnum(static_cast<unsigned char>(low[end])));
      if (left_ok && right_ok) return true;
      pos += 1;
    }
  }
  return false;
}

inline bool sky_is_explicit_stop_command(std::string_view raw) {
  const std::string s = serve_detail::trim_ascii(raw);
  if (s.empty()) return false;
  const std::string low = serve_detail::lower_ascii(s);
  static const char* kNegations[] = {
      "不要停", "别停", "不停", "don't stop", "don’t stop",
      "dont stop", "do not stop", "keep going"};
  for (const char* neg : kNegations) {
    if (s.find(neg) != std::string::npos ||
        low.find(neg) != std::string::npos) {
      return false;
    }
  }
  // If the utterance combines a stop/abandon phrase WITH a new concrete action
  // imperative (e.g. "停止吧不要玩儿了把那个多余的 tab 都关掉",
  // "行了不要录飞书了打开chrome"), treat it as a TASK PIVOT rather than a full
  // halt so Sky immediately switches to the new instruction!
  static const char* kPivotFollowup[] = {
      "把", "打开", "关掉", "关闭", "换", "搞个", "帮我", "重录",
      "重新", "再打开", "切到", "切回", "搜索", "改画", "改成", "画个", "画一",
      "open ", "close ", "switch ", "instead", "search ", "draw "};
  const bool has_followup_action = [&]() {
    for (const char* pf : kPivotFollowup) {
      if (s.find(pf) != std::string::npos ||
          low.find(pf) != std::string::npos) {
        return true;
      }
    }
    return false;
  }();
  static const char* kZhStops[] = {
      "停", "停下", "停一下", "停一停", "停止", "先停", "停手", "打住",
      "别画了", "不要画了", "别乱画", "别动", "不要动", "别点了", "不要点了",
      "别关了", "不要关了", "别玩了", "不要玩了", "不玩了", "别操作了",
      "暂停", "取消", "不要操作", "结束吧"};
  for (const char* kw : kZhStops) {
    if (s == kw) return true;
    if (!has_followup_action && s.size() <= 48 &&
        s.find(kw) != std::string::npos) {
      return true;
    }
  }
  // Short casual completion/stop acknowledgments (e.g. "行了 ok 了", "好了",
  // "够了", "不用了", "算了") — only trigger pure stop when short and without
  // a new follow-up command.
  static const char* kCasualStops[] = {
      "行了", "好了", "够了", "可以了", "不用了", "算了", "ok了", "ok 了",
      "行了行了", "好了好了"};
  if (!has_followup_action && s.size() <= 30) {
    for (const char* kw : kCasualStops) {
      if (s == kw || low == kw ||
          s.find(kw) != std::string::npos ||
          low.find(kw) != std::string::npos) {
        return true;
      }
    }
  }
  static const char* kEnStops[] = {
      "stop", "pause", "cancel", "halt", "abort", "freeze", "never mind"};
  for (const char* kw : kEnStops) {
    const std::string_view k(kw);
    if (low == k) return true;
    if (!has_followup_action && low.size() <= 40) {
      size_t pos = 0;
      while ((pos = low.find(k, pos)) != std::string::npos) {
        const bool left_ok =
            (pos == 0 ||
             !std::isalnum(static_cast<unsigned char>(low[pos - 1])));
        const size_t end = pos + k.size();
        const bool right_ok =
            (end == low.size() ||
             !std::isalnum(static_cast<unsigned char>(low[end])));
        if (left_ok && right_ok) return true;
        pos += 1;
      }
    }
  }
  return false;
}

inline std::string sky_join_live_utterances(
    const std::vector<std::string>& items) {
  std::string out;
  for (const std::string& u : items) {
    if (u.empty()) continue;
    if (!out.empty()) out += "；";
    out += u;
  }
  return out;
}

inline bool sky_wants_no_tools(std::string_view text) {
  std::string low = serve_detail::lower_ascii(text);
  return text.find("不要调用工具") != std::string_view::npos ||
         text.find("别调用工具") != std::string_view::npos ||
         text.find("不用调用工具") != std::string_view::npos ||
         text.find("只回答") != std::string_view::npos ||
         low.find("do not call") != std::string::npos ||
         low.find("no tool") != std::string::npos;
}

inline bool sky_looks_like_action_goal(std::string_view text) {
  if (sky_wants_no_tools(text)) return false;
  std::string low = serve_detail::lower_ascii(text);
  // Pure visual Q&A questions (e.g. "你能看见你画的东西吗", "你觉得像吗")
  // must NOT be forced into action nudges even if they contain the noun "画".
  static const char* kPureQuestionKw[] = {
      "你能看见", "你觉得", "像不像", "像吗", "是什么", "有什么",
      "画得怎么样", "画的好吗", "几个", "多少个", "can you see",
      "what is on", "what do you see", "does it look"};
  bool has_explicit_imperative =
      text.find("帮我") != std::string_view::npos ||
      text.find("请打开") != std::string_view::npos ||
      text.find("打开") != std::string_view::npos ||
      text.find("重新画") != std::string_view::npos ||
      text.find("重画") != std::string_view::npos ||
      text.find("搜索") != std::string_view::npos ||
      text.find("对比一下") != std::string_view::npos ||
      low.find("open ") != std::string::npos ||
      low.find("draw ") != std::string::npos ||
      low.find("search ") != std::string::npos ||
      low.find("click ") != std::string::npos;
  if (!has_explicit_imperative) {
    for (const char* q : kPureQuestionKw) {
      if (low.find(q) != std::string::npos ||
          text.find(q) != std::string_view::npos) {
        return false;
      }
    }
  }
  static const char* kActionKw[] = {
      "打开", "画", "重画", "点击", "点一下", "搜索", "搜一下", "查一下", "查找",
      "对比", "填色", "上色", "修改", "改一下", "输入", "填", "滚动", "切换",
      "关闭", "新建", "运行", "执行", "帮我", "找一个", "找个", "继续",
      "open", "click", "draw", "sketch", "search", "compare", "type", "fill",
      "scroll", "launch", "run", "navigate"};
  for (const char* kw : kActionKw) {
    if (low.find(kw) != std::string::npos ||
        text.find(kw) != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

inline bool sky_looks_like_unexecuted_action_promise(std::string_view reply) {
  std::string low = serve_detail::lower_ascii(reply);
  // Explicit idle/standby/stop acknowledgments (e.g. "好的，我不动了，你继续。",
  // "好的，我保持不动") are NOT unexecuted action promises and must NEVER
  // trigger an unwanted agent_loop nudge!
  static const char* kStandbyAckKw[] = {
      "不动", "停下", "停手", "保持不动", "不操作", "已暂停", "已停止",
      "等你", "有需要", "随时叫我", "你继续", "i won't touch", "i'll stay still",
      "i will stay", "standing by", "paused"};
  for (const char* ack : kStandbyAckKw) {
    if (low.find(ack) != std::string::npos ||
        reply.find(ack) != std::string_view::npos) {
      return false;
    }
  }
  static const char* kPromiseKw[] = {
      "我来帮你", "我先帮你", "我先打开", "我来打开", "我来点", "我先点",
      "我来画", "我先画", "我来搜索", "接下来我", "好的，我来", "好的,我来",
      "好的，我先", "好的,我先", "好的，我马上", "好的,我马上",
      "马上帮你", "现在帮你", "我帮你", "继续画", "继续操作",
      "i will ", "i'll ", "let me ", "next, i"};
  for (const char* kw : kPromiseKw) {
    if (low.find(kw) != std::string::npos ||
        reply.find(kw) != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

std::string header(lws* wsi, lws_token_indexes token) {
  const int length = lws_hdr_total_length(wsi, token);
  if (length <= 0 || length > 8192) return {};
  std::string value(static_cast<size_t>(length) + 1, '\0');
  if (lws_hdr_copy(wsi, value.data(), length + 1, token) != length) return {};
  value.resize(static_cast<size_t>(length));
  return value;
}

// libwebsockets stores the request path without the query string. The query
// values are available separately, already percent-decoded.
bool query_argument(lws* wsi, const char* name, std::string& out) {
  char buffer[8192];
  const int length =
      lws_get_urlarg_by_name_safe(wsi, name, buffer, sizeof(buffer));
  if (length < 0 || length >= static_cast<int>(sizeof(buffer))) return false;
  out.assign(buffer, static_cast<size_t>(length));
  return true;
}

// The URI lws exposes is normalized: it collapses //, resolves dot segments
// and decodes percent escapes. A different path is rejected, but a normalized
// alias of /v1/realtime is indistinguishable here. That is a known limitation.
bool valid_handshake(lws* wsi, const std::string& served_model,
                     std::string& error) {
  const std::string path = header(wsi, WSI_TOKEN_GET_URI);
  if (path != "/v1/realtime") {
    error = "realtime WebSocket path must be exactly /v1/realtime";
    return false;
  }
  std::string intent;
  if (!query_argument(wsi, "intent", intent) || intent != "transcription") {
    error = "realtime WebSocket intent must be transcription";
    return false;
  }
  std::string model;
  if (!query_argument(wsi, "model", model)) {
    error = "realtime WebSocket requires a model query parameter";
    return false;
  }
  if (model != served_model) {
    error = "realtime WebSocket model does not match the served model '" +
            served_model + "'";
    return false;
  }
  return true;
}

// The session.update reply must describe the configuration the server now
// enforces, not echo fields that were ignored.
json effective_session(const RealtimeSession& session,
                       bool atd_enabled = false, bool atd_denoise = false,
                       bool atd_neural_speaker = false,
                       const std::string& model_hint = {}) {
  json turn = nullptr;
  if (session.vad) {
    turn = {{"type", "server_vad"}, {"silence_ms", session.vad->silence_ms()}};
    // Keep the default session.updated wire shape unchanged. The explicit
    // false value is the opt-in A/B baseline used by the live echo gate.
    if (!session.echo_suppression) turn["echo_suppression"] = false;
    if (atd_enabled) turn["semantic_atd"] = true;
  }
  json effective = {{"input_audio_format", "pcm16"},
                    {"turn_detection", turn},
                    {"max_new_tokens", session.max_tokens}};
  if (!session.reasoning_effort.empty()) {
    effective["reasoning_effort"] = session.reasoning_effort;
  }
  if (session.audio_output) {
    effective["audio_output"] = {{"voice", session.voice}};
    if (session.playback_ack) {
      effective["audio_output"]["playback_ack"] = true;
    }
  }
  if (atd_denoise || atd_neural_speaker) {
    effective["audio_front"] = {{"denoise", atd_denoise},
                                {"neural_speaker", atd_neural_speaker}};
  }
  if (session.computer_use) {
    const auto vgrid = serve_detail::infer_sky_vision_grid_spec(model_hint);
    effective["computer_use"] = {
        {"enabled", true},
        {"visual_memory", "visual_shared"},
        {"visual_budget_tokens", session.visual_budget_tokens},
        {"max_steps", session.max_computer_steps},
        {"screen_width", session.screen_ctx.width},
        {"screen_height", session.screen_ctx.height},
        {"vision_grid", serve_detail::sky_vision_grid_to_json(vgrid)}};
    if (session.computer_async_tools) {
      effective["computer_use"]["async_tools"] = true;
    }
    if (session.computer_fuse_frame_query) {
      effective["computer_use"]["fuse_frame_query"] = true;
    }
    if (session.computer_compact_action_tags) {
      effective["computer_use"]["compact_action_tags"] = true;
    }
    if (session.computer_single_token_action) {
      effective["computer_use"]["single_token_action"] = true;
    }
    if (session.computer_max_thinking_tokens > 0) {
      effective["computer_use"]["max_thinking_tokens"] =
          session.computer_max_thinking_tokens;
    }
    if (session.computer_interleaved_dual_engine) {
      effective["computer_use"]["interleaved_dual_engine"] = true;
    }
    if (session.computer_async_tools) {
      effective["computer_use"]["action_preemption"] =
          session.computer_action_preemption;
      effective["computer_use"]["action_ttl_ms"] =
          session.computer_action_ttl_ms;
    }
    if (session.computer_early_dispatch) {
      effective["computer_use"]["early_dispatch"] = true;
    }
    if (session.computer_speculative_verify) {
      effective["computer_use"]["speculative_verify"] = true;
    }
    if (!session.computer_skill_profile.empty()) {
      effective["computer_use"]["skill_profile"] = session.computer_skill_profile;
    }
  }
  return effective;
}

long long epoch_millis() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// Copies only metadata the stage actually reported. A stage that reports a
// nested generation_metadata map takes precedence over top-level fields.
std::optional<json> live_generation_metadata(const Value& result) {
  const Value* nested = result.find("generation_metadata");
  const Value& source =
      nested != nullptr && nested->is_map() ? *nested : result;
  json out = json::object();
  if (const Value* count = source.find("generated_token_count");
      count != nullptr && count->is_int() && count->as_int() >= 0) {
    out["generated_token_count"] = count->as_int();
  }
  if (const Value* finish = source.find("finish_reason");
      finish != nullptr && finish->is_str() && !finish->as_str().empty()) {
    out["finish_reason"] = finish->as_str();
  }
  if (out.empty()) return std::nullopt;
  return out;
}

int realtime_callback(lws* wsi, lws_callback_reasons reason, void* user,
                      void* in, size_t len);

const lws_protocols protocols[] = {
    {"umminfer-realtime", realtime_callback, sizeof(RealtimeSession), 16384, 0, nullptr, 0},
    LWS_PROTOCOL_LIST_TERM,
};

}  // namespace

class RealtimeApi::Impl {
 public:
  Impl(Coordinator& coordinator, ApiConfig config)
      : coordinator_(coordinator), config_(std::move(config)) {
    if (config_.served_model_name.empty()) {
      config_.served_model_name = config_.model;
    }
    if (!config_.atd_endpoint.empty()) {
      atd_enabled_ = atd_client_.start(
          config_.atd_endpoint, [this](serve_detail::AtdStepResult result) {
            {
              std::lock_guard<std::mutex> lock(atd_mu_);
              if (atd_queue_.size() < 256) atd_queue_.push_back(std::move(result));
            }
            if (running_ && context_) lws_cancel_service(context_);
          });
      if (atd_enabled_) {
        const auto caps = atd_client_.probe_capabilities(1500);
        atd_denoise_enabled_ = caps.denoise;
        atd_neural_speaker_enabled_ = caps.neural_speaker;
        std::cerr << "realtime Fish ATD semantic turn detector enabled endpoint="
                  << config_.atd_endpoint
                  << " denoise=" << (atd_denoise_enabled_ ? 1 : 0)
                  << " neural_speaker=" << (atd_neural_speaker_enabled_ ? 1 : 0)
                  << "\n";
      }
    }
    // Wave 140: Connect to InklingControlServer (`visual_live_append`) for
    // full-duplex non-blocking mid-decode streaming video injection!
    std::string vis_ctrl_ep;
    if (const char* env_ep = std::getenv("UMM_VLM_CONTROL_ENDPOINT");
        env_ep != nullptr && *env_ep != '\0') {
      vis_ctrl_ep = env_ep;
    } else if (!config_.vlm_ctrl_endpoint.empty()) {
      vis_ctrl_ep = config_.vlm_ctrl_endpoint;
    } else if (serve_detail::lower_ascii(config_.model).find("inkling") !=
               std::string::npos) {
      if (const char* env_ep = std::getenv("UMM_INKLING2_CONTROL_ENDPOINT");
          env_ep != nullptr && *env_ep != '\0') {
        vis_ctrl_ep = env_ep;
      } else if (config_.atd_endpoint.rfind("ipc://", 0) == 0) {
        const size_t slash = config_.atd_endpoint.rfind('/');
        if (slash != std::string::npos && slash > 6) {
          const std::string cand_path =
              config_.atd_endpoint.substr(6, slash - 5) + "inkling2-ctrl";
          std::error_code ec;
          if (std::filesystem::exists(cand_path, ec)) {
            vis_ctrl_ep = "ipc://" + cand_path;
          }
        }
      }
    }
    if (!vis_ctrl_ep.empty()) {
      live_visual_ctrl_.start(vis_ctrl_ep, [this](std::string sid, json rep) {
        {
          std::lock_guard<std::mutex> lk(live_vis_reply_mu_);
          if (live_vis_replies_.size() < 128) {
            live_vis_replies_.emplace_back(std::move(sid), std::move(rep));
          }
        }
        if (running_ && context_) lws_cancel_service(context_);
      });
      std::cerr << "realtime live streaming-video control channel enabled endpoint="
                << vis_ctrl_ep << "\n";
    }
    std::string vis_ctrl_ep_secondary;
    if (const char* env_ep2 = std::getenv("UMM_VLM_SECONDARY_CONTROL_ENDPOINT");
        env_ep2 != nullptr && *env_ep2 != '\0') {
      vis_ctrl_ep_secondary = env_ep2;
    } else if (!config_.vlm_secondary_ctrl_endpoint.empty()) {
      vis_ctrl_ep_secondary = config_.vlm_secondary_ctrl_endpoint;
    }
    if (!vis_ctrl_ep_secondary.empty()) {
      live_visual_ctrl_secondary_.start(
          vis_ctrl_ep_secondary, [this](std::string sid, json rep) {
            {
              std::lock_guard<std::mutex> lk(live_vis_reply_mu_);
              if (live_vis_replies_.size() < 128) {
                live_vis_replies_.emplace_back(std::move(sid), std::move(rep));
              }
            }
            if (running_ && context_) lws_cancel_service(context_);
          });
      std::cerr
          << "realtime secondary live streaming-video control channel enabled endpoint="
          << vis_ctrl_ep_secondary << "\n";
    }
    std::string vis_ctrl_ep_tertiary;
    if (const char* env_ep3 = std::getenv("UMM_VLM_TERTIARY_CONTROL_ENDPOINT");
        env_ep3 != nullptr && *env_ep3 != '\0') {
      vis_ctrl_ep_tertiary = env_ep3;
    } else if (!config_.vlm_tertiary_ctrl_endpoint.empty()) {
      vis_ctrl_ep_tertiary = config_.vlm_tertiary_ctrl_endpoint;
    }
    if (!vis_ctrl_ep_tertiary.empty()) {
      live_visual_ctrl_tertiary_.start(
          vis_ctrl_ep_tertiary, [this](std::string sid, json rep) {
            {
              std::lock_guard<std::mutex> lk(live_vis_reply_mu_);
              if (live_vis_replies_.size() < 128) {
                live_vis_replies_.emplace_back(std::move(sid), std::move(rep));
              }
            }
            if (running_ && context_) lws_cancel_service(context_);
          });
      std::cerr
          << "realtime tertiary live streaming-video control channel enabled endpoint="
          << vis_ctrl_ep_tertiary << "\n";
    }
    std::array<std::string, KvIpcSyncPool::kMaxLanes> ipc_eps{};
    if (live_visual_ctrl_.enabled()) ipc_eps[0] = live_visual_ctrl_.endpoint();
    if (live_visual_ctrl_secondary_.enabled()) {
      ipc_eps[1] = live_visual_ctrl_secondary_.endpoint();
    }
    if (live_visual_ctrl_tertiary_.enabled()) {
      ipc_eps[2] = live_visual_ctrl_tertiary_.endpoint();
    }
    if (kv_ipc_sync_.start(ipc_eps)) {
      std::cerr << "realtime same-model NVLink CUDA IPC physical KV sync pool enabled\n";
    }
  }

  ~Impl() {
    kv_ipc_sync_.stop();
    live_visual_ctrl_.stop();
    live_visual_ctrl_secondary_.stop();
    live_visual_ctrl_tertiary_.stop();
    atd_client_.stop();
    if (context_) lws_context_destroy(context_);
  }

  // Chains this listener in front of the sinks already installed by OpenAIApi
  // (and the unified engine, when present). Must run before Coordinator::run;
  // exchange_sinks_before_run enforces that. Every other consumer still
  // receives the same messages.
  void install_stream_sink() {
    auto previous = coordinator_.exchange_sinks_before_run(
        [this](const StreamMessage& msg) {
          enqueue_partial(msg);
          if (previous_stream_) previous_stream_(msg);
        },
        [this](const RequestInfo& info) {
          if (previous_complete_) previous_complete_(info);
        });
    previous_stream_ = std::move(previous.first);
    previous_complete_ = std::move(previous.second);
  }

  // Called on the coordinator thread. WebSocket session state belongs to the
  // libwebsockets thread, so this only queues the delta.
  void enqueue_partial(const StreamMessage& msg) {
    if (!msg.chunk.is_map()) return;
    if (const Value* final = msg.chunk.find("is_final");
        final != nullptr && final->is_bool() && final->as_bool()) {
      return;
    }
    const Value* text = msg.chunk.find("text");
    if (text == nullptr || !text->is_str() || text->as_str().empty()) return;
    std::lock_guard<std::mutex> lock(partial_mu_);
    // ponytail: fixed cap; a stalled WebSocket must not grow the control plane.
    if (partial_queue_.size() >= 4096) return;
    partial_queue_.emplace_back(msg.request_id, text->as_str());
    // Wake the lws event loop now so the first delta is flushed without waiting
    // for the 2 ms poll timer (removes a 0..2 ms TTFT stall).
    if (running_ && context_) lws_cancel_service(context_);
  }

  // Called on the libwebsockets thread only. Converts stage deltas into
  // cumulative, non-final segments for the matching session.
  void drain_partials() {
    std::deque<std::pair<std::string, std::string>> batch;
    {
      std::lock_guard<std::mutex> lock(partial_mu_);
      batch.swap(partial_queue_);
    }
    for (auto& [request_id, delta] : batch) {
      const auto active = active_request_sessions_.find(request_id);
      if (active == active_request_sessions_.end()) continue;
      lws* wsi = active->second;
      auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
      if (session == nullptr || session->request_id != request_id ||
          session->close_after_write) {
        continue;
      }
      session->partial_text += delta;
      // ponytail: drop preview events under outbound backpressure; the final
      // segment still carries the complete text.
      if (session->outbound.size() >= 512) continue;
      send(wsi, session, {{"type", "transcription.segment"},
                          {"event_index", 0},
                          {"segment_id", session->segment_id},
                          {"text", session->partial_text},
                          {"is_final", false}});
    }
  }

  bool bind() {
    if (context_) return true;
    if (config_.realtime_validity_ping_s == 0 ||
        config_.realtime_validity_ping_s >= config_.realtime_validity_hangup_s ||
        config_.realtime_validity_hangup_s > 65535) {
      return false;
    }
    validity_policy_.secs_since_valid_ping =
        static_cast<uint16_t>(config_.realtime_validity_ping_s);
    validity_policy_.secs_since_valid_hangup =
        static_cast<uint16_t>(config_.realtime_validity_hangup_s);
    lws_context_creation_info info{};
    info.port = config_.port;
    info.iface = config_.host.empty() ? nullptr : config_.host.c_str();
    info.protocols = protocols;
    info.user = this;
    info.vhost_name = "umminfer";
    info.retry_and_idle_policy = &validity_policy_;
    info.options = LWS_SERVER_OPTION_DISABLE_IPV6;
    context_ = lws_create_context(&info);
    if (!context_) return false;
    lws_vhost* vhost = lws_get_vhost_by_name(context_, "umminfer");
    if (!vhost) return false;
    bound_port_ = config_.port == 0 ? lws_get_vhost_listen_port(vhost)
                                    : config_.port;
    return bound_port_ >= 0;
  }

  bool listen() {
    if (!context_ && !bind()) return false;
    running_ = true;
    schedule_poll();
    bool ok = true;
    while (running_) {
      if (lws_service(context_, 0) < 0) {
        ok = false;
        break;
      }
    }
    lws_sul_cancel(&poll_sul_.sul);
    return ok;
  }

  void schedule_poll() {
    poll_sul_.self = this;
    lws_sul_schedule(context_, 0, &poll_sul_.sul, poll_timer, 2 * LWS_US_PER_MS);
  }

  static void poll_timer(lws_sorted_usec_list_t* sul) {
    auto* holder = lws_container_of(sul, PollSul, sul);
    auto* self = holder->self;
    self->poll_sessions();
    if (self->running_) self->schedule_poll();
  }

  void stop() {
    running_ = false;
    atd_client_.stop();
    unified_cv_.notify_all();
    if (context_) lws_cancel_service(context_);
  }

  int bound_port() const { return bound_port_; }

  bool authorized(lws* wsi) const {
    if (config_.api_key.empty()) return true;
    const std::string expected = "Bearer " + config_.api_key;
    return util::constant_time_equals(header(wsi, WSI_TOKEN_HTTP_AUTHORIZATION),
                                      expected);
  }

  bool at_session_capacity() const {
    return active_session_count_.load(std::memory_order_relaxed) >=
           kMaxRealtimeSessions;
  }

  // Unified requests this listener submitted. Ownership is tracked explicitly
  // so a terminal event is released only when this WebSocket path created it;
  // the HTTP SSE path owns its own ids. libwebsockets thread only.
  void own_unified_response(const std::string& id) { unified_owned_.insert(id); }
  bool owns_unified_response(const std::string& id) const {
    return unified_owned_.count(id) != 0;
  }
  void disown_unified_response(const std::string& id) {
    unified_owned_.erase(id);
  }

  void reset_response_tracking(RealtimeSession* session) {
    session->response_in_thinking = false;
    session->response_early_dispatched = false;
    session->pending_early_tool_result.reset();
    session->response_leg_error.clear();
    session->response_generation_complete = false;
    session->response_text.clear();
    session->response_issued_cursors = {0};
    session->response_ack_cursor = 0;
  }

  void drop_queued_response_events(RealtimeSession* session,
                                   const std::string& response_id) {
    session->outbound.erase(
        std::remove_if(session->outbound.begin(), session->outbound.end(),
                       [&](const std::string& frame) {
          const json event = json::parse(frame, nullptr, false);
          if (event.is_discarded() ||
              event.value("response_id", "") != response_id) {
            return false;
          }
          const std::string type = event.value("type", "");
          return type == "audio.delta" || type == "audio.done" ||
                 type == "response.text.delta" ||
                 type == "response.thinking.delta" ||
                 type == "response.playback_ack" ||
                 type == "response.completed" || type == "response.failed";
        }),
        session->outbound.end());
  }

  std::string sky_system_prompt(const RealtimeSession* session) const {
    return serve_detail::default_sky_system_prompt(
        session->screen_ctx.width, session->screen_ctx.height,
        session->audio_output, session->computer_async_tools,
        session->computer_skill_profile,
        session->computer_compact_action_tags,
        session->computer_single_token_action);
  }

  std::string sky_tools_json(const RealtimeSession* session) const {
    if (session->computer_compact_action_tags ||
        session->computer_single_token_action) {
      return std::string("");
    }
    const bool fast_profile =
        session->computer_async_tools &&
        (session->computer_skill_profile == "board" ||
         session->computer_skill_profile == "reflex" ||
         session->computer_skill_profile == "rts");
    if (fast_profile) {
      return serve_detail::sky_fast_action_tool_specs_json();
    }
    return serve_detail::sky_native_tool_specs_json();
  }

  int effective_visual_budget_tokens(const RealtimeSession* session) const {
    if (session->computer_single_token_action) {
      return std::max(512, session->visual_budget_tokens);
    }
    const bool compact_prompt =
        session->computer_compact_action_tags ||
        (session->computer_async_tools &&
         (session->computer_skill_profile == "board" ||
          session->computer_skill_profile == "reflex" ||
          session->computer_skill_profile == "rts"));
    const int floor_tokens = compact_prompt ? 2048 : 8192;
    int budget = std::max(floor_tokens, session->visual_budget_tokens);
    // Wave 166: With SM90 FP8 WGMMA Indexer + O(1) masked candidate gather +
    // exact block-max top-512, 128K rolling visual KV runs faster than Wave 165
    // at 4K with zero extra VRAM (1M KV pre-allocated on DeepSeek-V4.1 -> 200+
    // lossless HD frames; 24K on 32K-ctx Inkling-2-Mini) without overriding
    // explicit tight benchmark budgets (<= 8192).
    if (!compact_prompt && budget == 16384) {
      const std::string ml = serve_detail::lower_ascii(config_.model);
      if (ml.find("deepseek") != std::string::npos ||
          ml.find("dsv41") != std::string::npos) {
        budget = 131072;
      } else if (ml.find("inkling") != std::string::npos) {
        budget = 24576;
      }
    }
    return budget;
  }

  int num_vlm_lanes() const {
    if (unified_ == nullptr) return 1;
    return std::clamp(unified_->vlm_lane_count(), 1,
                      RealtimeSession::kMaxVlmLanes);
  }

  LiveVisualCtrlClient* ctrl_for_lane(int lane) {
    if (lane == 1 && live_visual_ctrl_secondary_.enabled()) {
      return &live_visual_ctrl_secondary_;
    }
    if (lane == 2 && live_visual_ctrl_tertiary_.enabled()) {
      return &live_visual_ctrl_tertiary_;
    }
    if (lane == 0 && live_visual_ctrl_.enabled()) {
      return &live_visual_ctrl_;
    }
    return nullptr;
  }

  bool interleaved_dual_active(const RealtimeSession* session) const {
    return session != nullptr && session->computer_use &&
           session->computer_interleaved_dual_engine &&
           !session->audio_output && unified_ != nullptr &&
           unified_->has_dual_vlm();
  }

  bool any_dual_lane_active(const RealtimeSession* session) const {
    if (session == nullptr) return false;
    const int nlanes = num_vlm_lanes();
    for (int li = 0; li < nlanes; ++li) {
      if (session->dual_lanes[li].active()) return true;
    }
    return false;
  }

  int pick_free_dual_lane(const RealtimeSession* session) const {
    if (session == nullptr) return -1;
    const int nlanes = num_vlm_lanes();
    const int pref = ((session->next_vlm_lane % nlanes) + nlanes) % nlanes;
    for (int off = 0; off < nlanes; ++off) {
      const int cand = (pref + off) % nlanes;
      if (!session->dual_lanes[cand].active()) return cand;
    }
    return -1;
  }

  void cancel_dual_lanes(RealtimeSession* session, const char* reason) {
    if (session == nullptr) return;
    for (int li = 0; li < RealtimeSession::kMaxVlmLanes; ++li) {
      auto& lane = session->dual_lanes[li];
      if (!lane.active()) continue;
      const std::string id = std::move(lane.request_id);
      lane.reset();
      drop_queued_response_events(session, id);
      if (unified_ != nullptr) {
        unified_->cancel(id, reason);
        unified_->release(id);
      }
      disown_unified_response(id);
    }
  }

  bool barge_in_dual_lanes(lws* wsi, RealtimeSession* session) {
    if (session == nullptr) return false;
    bool cancelled_any = false;
    for (int li = 0; li < RealtimeSession::kMaxVlmLanes; ++li) {
      auto& lane = session->dual_lanes[li];
      if (!lane.active()) continue;
      cancelled_any = true;
      const std::string id = std::move(lane.request_id);
      const int64_t seg = lane.segment;
      lane.reset();
      drop_queued_response_events(session, id);
      if (unified_ != nullptr) {
        unified_->cancel(id, "barge_in");
        unified_->release(id);
      }
      disown_unified_response(id);
      send(wsi, session,
           {{"type", "response.cancelled"},
            {"response_id", id},
            {"segment_id", seg},
            {"lane", li},
            {"reason", "barge_in"}});
    }
    return cancelled_any;
  }

  void cancel_and_release_response(RealtimeSession* session,
                                   const char* reason) {
    if (session->vad) session->vad->reset_reference();
    cancel_dual_lanes(session, reason);
    if (session->response_request_id.empty()) {
      reset_response_tracking(session);
      return;
    }
    const std::string id = std::move(session->response_request_id);
    session->response_request_id.clear();
    drop_queued_response_events(session, id);
    if (unified_ != nullptr) {
      unified_->cancel(id, reason);
      unified_->release(id);
    }
    disown_unified_response(id);
    reset_response_tracking(session);
  }

  // A new utterance is the only path that may retain a cancelled realtime
  // prefix. Emission and playback completion are deliberately separate: the
  // cursor passed here is the last client acknowledgement, never the amount of
  // text or PCM the server happened to emit.
  bool barge_in_response(lws* wsi, RealtimeSession* session) {
    const bool dual_cancelled = barge_in_dual_lanes(wsi, session);
    if (session->response_request_id.empty()) return dual_cancelled;
    const std::string id = session->response_request_id;
    const int64_t segment = session->response_segment;
    const bool playback_ack = session->playback_ack;
    const size_t ack_cursor = session->response_ack_cursor;
    UnifiedEngine::BargeInResult result;
    if (unified_ != nullptr) {
      if (playback_ack) {
        result = unified_->cancel_realtime_barge_in(
            id, session->unified_session, ack_cursor);
        if (!result.accepted) unified_->cancel(id, "barge_in");
      } else {
        unified_->cancel(id, "barge_in");
      }
      unified_->release(id);
    }
    drop_queued_response_events(session, id);
    // Queued PCM that did not reach playback must not become reference audio
    // for the new turn. Acoustic tail handling is bounded by the client's
    // response.cancelled playback stop, not by leaking this response's ring.
    if (session->vad) session->vad->reset_reference();
    session->response_request_id.clear();
    disown_unified_response(id);
    json cancelled = {{"type", "response.cancelled"},
                      {"response_id", id},
                      {"segment_id", segment},
                      {"reason", "barge_in"}};
    if (playback_ack) {
      cancelled["text_cursor"] = ack_cursor;
      cancelled["acknowledged_text"] = result.assistant_prefix;
      cancelled["history_recorded"] = result.history_recorded;
    }
    reset_response_tracking(session);
    send(wsi, session, cancelled);
    return true;
  }

  void established(lws* wsi, RealtimeSession* session) {
    new (session) RealtimeSession;
    session->unified_session = "realtime-" + std::to_string(boot_nonce_) + "-" +
                               std::to_string(++next_session_no_);
    if (atd_enabled_) {
      // Lazily start/reset Fish ATD on the first actual audio append so
      // non-audio / text / benchmark connections never wipe an active voice
      // session's ATD state!
      session->atd_started = false;
      session->atd_generation = 0;
      session->atd_need_first_chunk = true;
    }
    sessions_.insert(wsi);
    active_session_count_.store(sessions_.size(), std::memory_order_relaxed);
  }

  void closed(lws* wsi, RealtimeSession* session) {
    // Rejected handshakes can reach CLOSED without ESTABLISHED. Their protocol
    // bytes do not contain a constructed RealtimeSession and must not be read.
    if (sessions_.find(wsi) == sessions_.end()) return;
    if (!session->request_id.empty()) {
      active_request_sessions_.erase(session->request_id);
      coordinator_.abort(session->request_id);
      coordinator_.release(session->request_id);
    }
    cancel_and_release_response(session, "shutdown");
    if (!session->visual_ingest_request_id.empty() && unified_ != nullptr) {
      unified_->cancel(session->visual_ingest_request_id);
      unified_->release(session->visual_ingest_request_id);
      disown_unified_response(session->visual_ingest_request_id);
      session->visual_ingest_request_id.clear();
    }
    if (live_visual_ctrl_.enabled() && !session->unified_session.empty()) {
      live_visual_ctrl_.drop_session(session->unified_session);
      live_visual_ctrl_.drop_session(session->unified_session + ":lane0");
    }
    if (live_visual_ctrl_secondary_.enabled() &&
        !session->unified_session.empty()) {
      live_visual_ctrl_secondary_.drop_session(session->unified_session);
      live_visual_ctrl_secondary_.drop_session(session->unified_session +
                                               ":lane1");
    }
    if (live_visual_ctrl_tertiary_.enabled() &&
        !session->unified_session.empty()) {
      live_visual_ctrl_tertiary_.drop_session(session->unified_session);
      live_visual_ctrl_tertiary_.drop_session(session->unified_session +
                                              ":lane2");
    }
    if (kv_ipc_sync_.enabled() && !session->unified_session.empty()) {
      kv_ipc_sync_.drop_session(session->unified_session);
    }
    session->visual_memory_active = false;
    sessions_.erase(wsi);
    active_session_count_.store(sessions_.size(), std::memory_order_relaxed);
    session->~RealtimeSession();
  }

  bool send(lws* wsi, RealtimeSession* session, const json& event) {
    if (session->outbound.size() >= kMaxOutboundFrames) {
      session->close_after_write = true;
      return false;
    }
    std::string frame = json_dump_safe(event);
    // A held warmup response is speculative: buffer its frames server-side
    // until the final ASR confirms the intent. The client never sees a
    // provisional response id or any of its audio/text.
    if (session->warmup_held && !session->response_request_id.empty() &&
        event.contains("response_id") && event["response_id"].is_string() &&
        event["response_id"].get<std::string>() == session->response_request_id) {
      if (session->held_outbound.size() >= kMaxOutboundFrames) {
        session->close_after_write = true;
        return false;
      }
      session->held_outbound.push_back(std::move(frame));
      return true;
    }
    session->outbound.push_back(std::move(frame));
    lws_callback_on_writable(wsi);
    return true;
  }

  void fail(lws* wsi, RealtimeSession* session, const std::string& message) {
    if (session->close_after_write) return;
    if (session->outbound.size() >= kMaxOutboundFrames &&
        !session->outbound.empty()) {
      session->outbound.pop_back();
    }
    send(wsi, session,
         {{"type", "error"}, {"error", {{"code", "request_error"}, {"message", message}}}});
    session->close_after_write = true;
  }

  // Stops the in-flight request at the stage's next boundary and drops its
  // record. libwebsockets thread only.
  void interrupt_request(RealtimeSession* session, const char* reason) {
    if (session->request_id.empty()) return;
    const std::string request_id = session->request_id;
    session->last_interrupt_ms = epoch_millis();
    coordinator_.abort(request_id);
    coordinator_.release(request_id);
    active_request_sessions_.erase(session->request_id);
    session->request_id.clear();
    session->request_is_final = false;
    std::cerr << "realtime interrupt reason=" << reason
              << " request=" << request_id
              << " epoch_ms=" << session->last_interrupt_ms << "\n";
  }

  // transcription.done: the caller explicitly ends the turn. This stays the
  // compatibility path for clients that do not enable server VAD.
  void submit_final(lws* wsi, RealtimeSession* session) {
    const size_t length = session->audio.size() - session->turn_audio_start;
    if (!session->ready || length == 0 || length % 2 != 0 ||
        session->request_is_final || session->close_after_write) {
      fail(wsi, session,
           "transcription.done requires an accepted session and PCM16 audio");
      return;
    }
    // The manual done path must honour the same speaker lock as VAD endpoint.
    if (!enforce_speaker_lock(wsi, session)) return;
    submit_request(wsi, session, true);
  }

  // Starts one ASR request over the current turn's audio. Returns false when
  // the session cannot accept it. A final request preempts a preview.
  bool submit_request(lws* wsi, RealtimeSession* session, bool final) {
    if (!session->ready || session->close_after_write) return false;
    if (!session->request_id.empty()) {
      if (!final) return false;
      interrupt_request(session, "final_commit");
    }
    const size_t length = session->audio.size() - session->turn_audio_start;
    if (length == 0 || length % 2 != 0) return false;
    try {
      size_t slice_offset = session->turn_audio_start;
      const size_t max_span = final ? kMaxFinalSpanBytes : kMaxPreviewSpanBytes;
      if (length > max_span) {
        slice_offset = session->audio.size() - max_span;
        if ((slice_offset - session->turn_audio_start) % 2 != 0) ++slice_offset;
      }
      // Feed raw PCM16 (+ clean adaptive gain below) directly to FireRedASR2-LLM
      // 8.3B by default: aggressive DNS3 denoising (GTCRN) smears soft Mandarin
      // consonants on quiet laptop mics. Opt in via UMM_ASR_USE_GTCRN=1 if needed.
      std::string raw_pcm = session->audio.substr(slice_offset);
      std::string asr_pcm;
      const char* use_gtcrn_env = std::getenv("UMM_ASR_USE_GTCRN");
      const bool use_gtcrn_for_asr =
          (use_gtcrn_env != nullptr && std::string_view(use_gtcrn_env) == "1");
      if (use_gtcrn_for_asr && atd_denoise_enabled_ && !session->clean_audio.empty()) {
        const size_t abs_begin = session->audio_base_offset + slice_offset;
        const size_t abs_end =
            session->audio_base_offset + session->audio.size();
        const size_t clean_begin = session->clean_audio_base_offset;
        const size_t clean_end = clean_begin + session->clean_audio.size();
        const size_t ov_begin = std::max(abs_begin, clean_begin);
        const size_t ov_end = std::min(abs_end, clean_end);
        const size_t want = abs_end - abs_begin;
        if (ov_end > ov_begin && (ov_end - ov_begin) * 2 >= want) {
          size_t rel_off = (ov_begin - clean_begin) & ~size_t{1};
          size_t rel_len = (ov_end - (clean_begin + rel_off)) & ~size_t{1};
          if (rel_len >= 2 &&
              rel_off + rel_len <= session->clean_audio.size()) {
            std::string cand = session->clean_audio.substr(rel_off, rel_len);
            auto calc_rms = [](const std::string& p) {
              const size_t n = p.size() / 2;
              if (n == 0) return 0.0;
              const auto* s = reinterpret_cast<const int16_t*>(p.data());
              double sq = 0.0;
              for (size_t i = 0; i < n; ++i) sq += double(s[i]) * double(s[i]);
              return std::sqrt(sq / double(n));
            };
            const double raw_rms = calc_rms(raw_pcm);
            const double clean_rms = calc_rms(cand);
            if (raw_rms < 120.0 || clean_rms >= raw_rms * 0.25) {
              asr_pcm = std::move(cand);
            }
          }
        }
      }
      if (asr_pcm.empty()) asr_pcm = std::move(raw_pcm);
      // Trim leading silence on long turns (> 2.0 s) and apply gentle adaptive
      // gain on ALL utterances (>= 0.2 s) so quiet external/laptop mics are
      // always crisp for ASR (both Qwen3-ASR-1.7B and FireRedASR2-LLM 8.3B).
      if (asr_pcm.size() >= 6400 && (asr_pcm.size() % 2) == 0) {
        const size_t n_samples = asr_pcm.size() / 2;
        const auto* samples = reinterpret_cast<const int16_t*>(asr_pcm.data());
        constexpr size_t kFrame = 320;  // 20 ms at 16 kHz
        const size_t n_frames = n_samples / kFrame;
        double peak_rms = 0.0;
        int16_t abs_peak = 0;
        std::vector<double> frame_rms(n_frames, 0.0);
        for (size_t f = 0; f < n_frames; ++f) {
          double sum_sq = 0.0;
          const size_t base = f * kFrame;
          for (size_t i = 0; i < kFrame; ++i) {
            const int v = static_cast<int>(samples[base + i]);
            const int av = v < 0 ? -v : v;
            if (av > abs_peak) abs_peak = static_cast<int16_t>(av);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
          }
          frame_rms[f] = std::sqrt(sum_sq / static_cast<double>(kFrame));
          if (frame_rms[f] > peak_rms) peak_rms = frame_rms[f];
        }
        if (peak_rms > 60.0) {
          if (asr_pcm.size() > 64000) {
            const double thresh = std::max(60.0, peak_rms * 0.14);
            size_t first_active = 0;
            for (size_t f = 0; f < n_frames; ++f) {
              if (frame_rms[f] >= thresh) {
                first_active = f;
                break;
              }
            }
            // Keep 400 ms (20 frames) of pre-roll before speech onset.
            const size_t keep_frame = first_active > 20 ? (first_active - 20) : 0;
            if (keep_frame > 0) {
              asr_pcm.erase(0, keep_frame * kFrame * 2);
            }
          }
          // Clean constant-gain utterance normalization (zero chunk pumping!):
          // lifts quiet laptop/headset mics smoothly to target ~18000 peak (max 14x).
          if (abs_peak >= 80 && abs_peak < 10000) {
            const double gain = std::min(14.0, 18000.0 / static_cast<double>(abs_peak));
            auto* out_s = reinterpret_cast<int16_t*>(asr_pcm.data());
            const size_t out_n = asr_pcm.size() / 2;
            for (size_t i = 0; i < out_n; ++i) {
              const double scaled = static_cast<double>(out_s[i]) * gain;
              out_s[i] = static_cast<int16_t>(
                  std::clamp(scaled, -32767.0, 32767.0));
            }
          }
        }
      }
      StagePayload payload = serve_detail::make_asr_payload(
          std::move(asr_pcm), session->max_tokens, "", "");
      // Ask the stage to stream. A stage that ignores stream sends no chunk;
      // this listener then emits only the final segment, as before.
      payload.request.params["stream"] = Value(true);
      // Previews are internal and are aborted independently, so they use
      // their own id space. Turn ids stay consecutive for clients and logs.
      session->request_id = final
                                ? "realtime-" + std::to_string(++next_request_id_)
                                : "realtime-preview-" + std::to_string(++next_preview_id_);
      payload.request_id = session->request_id;
      session->request_is_final = final;
      session->committed_audio = session->audio.size();
      if (final) session->final_committed = session->audio.size();
      session->deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
          std::chrono::duration<double>(config_.request_timeout_s));
      active_request_sessions_.emplace(session->request_id, wsi);
      coordinator_.submit(std::move(payload), config_.entry_stage);
      return true;
    } catch (const std::exception& error) {
      if (!session->request_id.empty()) coordinator_.release(session->request_id);
      active_request_sessions_.erase(session->request_id);
      session->request_id.clear();
      session->request_is_final = false;
      if (final) fail(wsi, session, error.what());
      return false;
    }
  }

  // Emits one cumulative provisional segment for a completed preview.
  void emit_preview(lws* wsi, RealtimeSession* session, const Value& result) {
    session->partial_text = serve_detail::asr_result_text(result);
    ++session->partial_count;
    if (!session->first_partial_logged) {
      session->first_partial_logged = true;
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          Clock::now() - session->first_audio_at);
      std::cerr << "realtime first_partial_ms=" << elapsed.count()
                << " segment=" << session->segment_id << "\n";
    }
    send(wsi, session, {{"type", "transcription.segment"},
                        {"event_index", 0},
                        {"segment_id", session->segment_id},
                        {"text", session->partial_text},
                        {"is_final", false}});
    // Wave 162 Tier 1A: Sub-150ms Partial-ASR Instant Interrupt!
    // While text-only Sky is actively thinking or executing desktop actions, an
    // unambiguous explicit stop in the streaming preview halts thinking and
    // broadcasts `computer.action.cancel` immediately without waiting 450-600ms
    // for VAD silence + Final ASR!
    if (session->computer_use && !session->audio_output &&
        !session->preview_stop_fired &&
        (session->sky.is_busy() || !session->response_request_id.empty() ||
         any_dual_lane_active(session)) &&
        sky_is_early_preview_stop_command(session->partial_text)) {
      session->preview_stop_fired = true;
      execute_sky_voice_stop(wsi, session,
                             serve_detail::trim_ascii(session->partial_text),
                             /*from_preview=*/true);
    }
  }

  // Prepares the session for the next turn. Audio that arrived after the final
  // submit belongs to that turn and is kept.
  void reset_turn(RealtimeSession* session) {
    session->partial_text.clear();
    session->partial_count = 0;
    session->speech_open = false;
    session->preview_stop_fired = false;
    session->first_partial_logged = false;
    session->speaker_score_valid = false;
    session->warmup_gate.reset();
    session->segment_id += 1;
    const size_t drop = std::min(session->final_committed, session->audio.size());
    session->audio.erase(0, drop);
    session->audio_base_offset += drop;
    if (!session->clean_audio.empty() &&
        session->clean_audio_base_offset < session->audio_base_offset) {
      const size_t cdrop = std::min(
          session->clean_audio.size(),
          session->audio_base_offset - session->clean_audio_base_offset);
      session->clean_audio.erase(0, cdrop);
      session->clean_audio_base_offset += cdrop;
    }
    session->final_committed = 0;
    session->turn_audio_start = 0;
    session->committed_audio = 0;
    if (!session->audio.empty()) {
      session->first_audio_at = Clock::now();
      session->have_first_audio = true;
    } else {
      session->have_first_audio = false;
    }
  }

  // Submits a preview once a new 200 ms window accumulated. Only one request
  // runs at a time; a slower stage therefore coalesces windows instead of
  // queueing them.
  static std::string normalize_quiet_pcm16_copy(std::string pcm) {
    const size_t n = pcm.size() / 2;
    if (n < 160) return pcm;
    auto* s = reinterpret_cast<int16_t*>(pcm.data());
    int16_t abs_peak = 0;
    for (size_t i = 0; i < n; ++i) {
      const int v = static_cast<int>(s[i]);
      const int av = v < 0 ? -v : v;
      if (av > abs_peak) abs_peak = static_cast<int16_t>(av);
    }
    if (abs_peak >= 80 && abs_peak < 10000) {
      const double gain = std::min(16.0, 18000.0 / static_cast<double>(abs_peak));
      for (size_t i = 0; i < n; ++i) {
        const double scaled = static_cast<double>(s[i]) * gain;
        s[i] = static_cast<int16_t>(std::clamp(scaled, -32767.0, 32767.0));
      }
    }
    return pcm;
  }

  void maybe_submit_preview(lws* wsi, RealtimeSession* session) {
    if (!session->ready || session->close_after_write) return;
    if (!session->request_id.empty()) return;
    if (session->vad && !session->speech_open) return;
    const size_t turn_bytes = session->audio.size() - session->turn_audio_start;
    if (session->neural_speaker_enrolled && atd_neural_speaker_enabled_) {
      // Early streaming CAM++ gate: once 0.8 s (25,600 B) of speech arrives,
      // verify speaker (~11 ms) so the enrolled user STILL gets live 200 ms
      // streaming subtitles while bystanders stay muted!
      if (session->turn_speaker_rejected) return;
      if (!session->turn_speaker_verified) {
        if (turn_bytes < 25600) return;
        const size_t nbytes = turn_bytes & ~size_t{1};
        const std::string slice = normalize_quiet_pcm16_copy(
            session->audio.substr(session->turn_audio_start, nbytes));
        duplex::SpeakerMatch match{};
        if (atd_client_.verify_speaker_sync(session->unified_session, slice,
                                            match) &&
            match.accepted) {
          session->turn_speaker_verified = true;
          session->last_speaker_score = match.score;
          session->speaker_score_valid = true;
        } else {
          session->turn_speaker_rejected = true;
          return;
        }
      }
    } else if (session->speaker_verifier.enrolled()) {
      return;
    }
    if (turn_bytes < kPreviewWindowBytes) return;
    if (session->audio.size() - session->committed_audio < kPreviewWindowBytes) {
      return;
    }
    submit_request(wsi, session, false);
  }

  // Clears the provisional segment the client shows for the abandoned turn.
  void clear_preview(lws* wsi, RealtimeSession* session) {
    session->partial_text.clear();
    session->partial_count = 0;
    send(wsi, session, {{"type", "transcription.segment"},
                        {"event_index", 0},
                        {"segment_id", session->segment_id},
                        {"text", ""},
                        {"is_final", false}});
  }

  void on_speech_started(lws* wsi, RealtimeSession* session,
                         size_t speech_offset) {
    // A new onset before the held warmup is confirmed means the provisional
    // command is stale. Tear it down silently (no history write) so the
    // generic barge-in path below sees no active response for this turn.
    if (session->warmup_held) {
      abort_warmup(session, "new_onset_before_confirm");
    }
    const bool sky_running_non_destructive =
        session->computer_use && !session->audio_output &&
        (session->sky.is_busy() || !session->response_request_id.empty());
    std::string interrupted_response_id;
    if (!sky_running_non_destructive) {
      // ASR final has already cleared request_id while VLM/TTS is active, so
      // response cancellation must not be gated on an ASR request being present.
      interrupted_response_id = session->response_request_id;
      barge_in_response(wsi, session);
      if (session->computer_use &&
          (session->sky.is_busy() ||
           !session->pending_safety_check_id.empty() ||
           !interrupted_response_id.empty())) {
        std::cerr << "realtime sky_voice_barge_in sid=" << session->unified_session
                  << " step=" << session->computer_step_count
                  << " waiting_tools=" << (session->sky.waiting_tool() ? 1 : 0)
                  << " epoch=" << session->sky.run_epoch
                  << " resp=" << interrupted_response_id << "\n";
        if (!session->pending_safety_check_id.empty()) {
          const std::string cid = session->pending_safety_check_id;
          const std::string rid = session->pending_safety_response_id;
          session->pending_safety_check_id.clear();
          session->pending_safety_response_id.clear();
          session->pending_safety_commands.clear();
          send(wsi, session,
               {{"type", "computer.safety.finished"},
                {"check_id", cid},
                {"response_id", rid},
                {"outcome", "cancelled"}});
        }
        session->computer_step_count = 0;
        session->sky.interrupt();
        send(wsi, session,
             {{"type", "computer.interrupted"},
              {"reason", "user_voice_barge_in"},
              {"segment_id", session->segment_id}});
      }
    } else {
      std::cerr << "realtime sky_full_duplex_listen sid="
                << session->unified_session
                << " step=" << session->computer_step_count
                << " waiting_tools=" << (session->sky.waiting_tool() ? 1 : 0)
                << " resp=" << session->response_request_id << "\n";
    }
    if (session->vad) session->vad->reset_reference();
    // Barge-in: a new utterance while the previous turn still computes.
    if (!session->request_id.empty()) {
      interrupt_request(session, "barge_in");
      session->segment_id += 1;
      session->committed_audio = session->audio.size();
      session->first_audio_at = Clock::now();
      session->have_first_audio = true;
      clear_preview(wsi, session);
    }
    // A new onset starts a fresh turn: any score recorded for an earlier
    // accepted turn must not attach to this one.
    session->speaker_score_valid = false;
    // Keep up to 300 ms of audio before the onset frame for both a fresh turn
    // and a barge-in. The buffer start is the post-reset suffix, so erased
    // previous-turn bytes cannot be reached; align down to a PCM16 boundary.
    // Clamp to the current buffer: a prior rejection in the same VAD batch can
    // have reset the buffer and invalidated pre-erase event coordinates.
    const size_t onset = std::min(speech_offset, session->audio.size());
    size_t preroll_start = onset >= kPreRollBytes ? onset - kPreRollBytes : 0;
    preroll_start &= ~size_t{1};
    session->turn_audio_start = preroll_start;
    session->turn_speaker_verified = false;
    session->turn_speaker_rejected = false;
    session->speech_open = true;
    session->preview_stop_fired = false;
    json started = {{"type", "input_audio_buffer.speech_started"},
                    {"segment_id", session->segment_id}};
    if (sky_running_non_destructive) {
      started["non_interrupting"] = true;
    }
    if (!interrupted_response_id.empty()) {
      started["interrupted_response_id"] = interrupted_response_id;
    }
    send(wsi, session, started);
  }

  // Applies the enrolled speaker lock at endpoint. Returns false after sending
  // speaker.rejected and resetting the turn, so the caller submits no ASR and
  // starts no response. With no enrolled print this is a no-op and the default
  // path is unchanged.
  bool enforce_speaker_lock(lws* wsi, RealtimeSession* session) {
    const bool use_neural =
        atd_neural_speaker_enabled_ && session->neural_speaker_enrolled;
    if (!use_neural && !session->speaker_verifier.enrolled()) return true;
    if (use_neural && session->turn_speaker_verified) {
      return true;
    }
    const size_t end = session->audio.size();
    const size_t begin = std::min(session->turn_audio_start, end);
    size_t bytes = end - begin;
    bytes &= ~size_t{1};
    duplex::SpeakerMatch match{};
    if (use_neural) {
      const std::string raw_slice = normalize_quiet_pcm16_copy(
          bytes != 0 ? session->audio.substr(begin, bytes) : std::string());
      if (!atd_client_.verify_speaker_sync(session->unified_session, raw_slice,
                                           match)) {
        match.accepted = false;
        match.score = 0.0f;
        match.threshold = 0.50f;
      }
    } else {
      std::vector<int16_t> samples(bytes / 2);
      if (bytes != 0) {
        std::memcpy(samples.data(), session->audio.data() + begin, bytes);
      }
      match = session->speaker_verifier.verify(samples.data(), samples.size(),
                                               16000);
    }
    if (!match.accepted) {
      if (!session->request_id.empty()) {
        interrupt_request(session, "speaker_rejected");
      }
      // Retract any provisional transcript and drop a speculative warmup
      // response so a rejected speaker leaves no text or response behind.
      if (session->warmup_held) abort_warmup(session, "speaker_rejected");
      clear_preview(wsi, session);
      send(wsi, session,
           {{"type", "speaker.rejected"},
            {"segment_id", session->segment_id},
            {"score", match.score},
            {"threshold", match.threshold}});
      // No final ASR was submitted, so final_committed is stale or zero. Set it
      // to the whole buffer so reset_turn() drops this rejected turn cleanly.
      session->final_committed = session->audio.size();
      reset_turn(session);
      return false;
    }
    session->last_speaker_score = match.score;
    session->speaker_score_valid = true;
    return true;
  }

  // Returns false when the turn was rejected and the buffer was reset; the
  // caller must stop consuming further VAD events from the same chunk because
  // their pre-reset offsets no longer address the retained buffer.
  bool on_speech_stopped(lws* wsi, RealtimeSession* session) {
    session->speech_open = false;
    send(wsi, session, {{"type", "input_audio_buffer.speech_stopped"},
                        {"segment_id", session->segment_id},
                        {"audio_ms", static_cast<int64_t>(
                             (session->audio.size() - session->turn_audio_start) /
                             32)}});
    // Speaker lock runs before the final ASR submission. A rejected turn is
    // discarded and never reaches ASR or the VLM response.
    if (!enforce_speaker_lock(wsi, session)) return false;
    // Endpoint: commit the turn without waiting for transcription.done.
    submit_request(wsi, session, true);
    return true;
  }

  void append_audio(lws* wsi, RealtimeSession* session, const std::string& pcm) {
    if (pcm.size() > kMaxAudioBytes - std::min(session->audio.size(), kMaxAudioBytes)) {
      throw ProtocolError("realtime audio exceeds the server limit");
    }
    if (!session->have_first_audio) {
      session->first_audio_at = Clock::now();
      session->have_first_audio = true;
      session->turn_started_ms = epoch_millis();
    }
    session->audio.append(pcm);
    if (session->vad) {
      if (atd_enabled_) {
        if (!session->atd_started) {
          session->atd_started = true;
          session->atd_generation = std::max<uint64_t>(1, session->atd_generation + 1);
          session->atd_need_first_chunk = true;
          atd_client_.enqueue_reset(session->unified_session,
                                    session->atd_generation);
        }
        // Trim idle history while no turn or ASR is active so an always-on
        // duplex session stays O(1) memory while retaining 2 s of pre-roll.
        if (!session->speech_open && session->request_id.empty() &&
            session->audio.size() > kAtdIdleKeepBytes) {
          size_t drop = (session->audio.size() - kAtdIdleKeepBytes) & ~size_t{1};
          session->audio.erase(0, drop);
          session->audio_base_offset += drop;
        }
        session->atd_pending_pcm.append(pcm);
        // A held speculative warmup has not emitted any wire audio yet, and
        // text-only Sky computer_use plays zero speaker audio — report
        // <|asst_idle|> honestly so Fish ATD does not suppress user barge-in.
        const bool playing =
            !(session->computer_use && !session->audio_output) &&
            !session->response_request_id.empty() && !session->warmup_held;
        size_t tail_remaining = session->atd_pending_pcm.size();
        const size_t total_abs =
            session->audio_base_offset + session->audio.size();
        while (true) {
          const size_t need = session->atd_need_first_chunk
                                  ? serve_detail::kAtdFirstChunkBytes
                                  : serve_detail::kAtdChunkBytes;
          if (session->atd_pending_pcm.size() < need) break;
          std::string chunk = session->atd_pending_pcm.substr(0, need);
          session->atd_pending_pcm.erase(0, need);
          session->atd_need_first_chunk = false;
          tail_remaining -= need;
          const size_t chunk_end_abs =
              total_abs >= tail_remaining ? (total_abs - tail_remaining)
                                          : total_abs;
          atd_client_.enqueue_step(session->unified_session,
                                   session->atd_generation, chunk_end_abs,
                                   std::move(chunk), playing);
        }
      } else {
        const size_t base = session->audio.size() - pcm.size();
        for (const auto& frame : session->vad->push(pcm.data(), pcm.size())) {
          if (frame.event == serve_detail::EnergyVad::Event::kSpeechStarted) {
            on_speech_started(wsi, session, base + frame.bytes_consumed);
          } else if (frame.event ==
                     serve_detail::EnergyVad::Event::kSpeechStopped) {
            // A rejected turn resets the buffer; later events in this same chunk
            // carry stale offsets and must not start a ghost turn.
            if (!on_speech_stopped(wsi, session)) break;
          }
        }
      }
    }
    maybe_submit_preview(wsi, session);
  }

  // Accepts only fields this server actually applies. Validation completes
  // before any state changes, so a rejected update leaves the session intact.
  void update_session(lws* wsi, RealtimeSession* session, const json& settings) {
    const bool active =
        !session->request_id.empty() || !session->response_request_id.empty();
    if (active) {
      // The live echo A/B gate must replay identical microphone PCM against
      // the same real TTS response. Permit only an echo_suppression toggle with
      // otherwise identical server_vad settings; every other active update is
      // still rejected. This never changes playback_ack or response ownership.
      const json& turn = settings.contains("turn_detection")
                             ? settings["turn_detection"]
                             : json();
      const bool narrow_shape = settings.size() == 1 && turn.is_object() &&
                                session->vad != nullptr &&
                                turn.contains("echo_suppression") &&
                                turn["echo_suppression"].is_boolean() &&
                                (!turn.contains("type") ||
                                 (turn["type"].is_string() &&
                                  turn["type"].get<std::string>() == "server_vad"));
      bool known_keys = true;
      for (auto it = turn.begin(); turn.is_object() && it != turn.end(); ++it) {
        known_keys &= it.key() == "type" || it.key() == "silence_ms" ||
                      it.key() == "echo_suppression";
      }
      bool same_silence = true;
      if (session->vad != nullptr && turn.is_object() &&
          turn.contains("silence_ms")) {
        const json& silence = turn["silence_ms"];
        same_silence = silence.is_number_integer() &&
                       silence.get<int64_t>() == session->vad->silence_ms();
      }
      if (!narrow_shape || !known_keys || !same_silence) {
        throw ProtocolError(
            "active session.update may only toggle turn_detection.echo_suppression "
            "with otherwise unchanged server_vad settings");
      }
      const bool enabled = turn["echo_suppression"].get<bool>();
      if (session->echo_suppression != enabled) {
        session->echo_suppression = enabled;
        session->vad->reset_reference();
      }
      send(wsi, session,
           {{"type", "transcription_session.updated"},
            {"session", effective_session(*session, atd_enabled_,
                                          atd_denoise_enabled_,
                                          atd_neural_speaker_enabled_,
                                          config_.served_model_name)}});
      return;
    }
    static const std::set<std::string> kAllowed = {
        "input_audio_format", "turn_detection", "max_new_tokens",
        "audio_output", "computer_use", "reasoning_effort"};
    for (auto it = settings.begin(); it != settings.end(); ++it) {
      // The stage never reads these, so accepting them would report a
      // configuration that is not in effect. Presence alone is rejected,
      // including an empty string or null.
      if (it.key() == "language") {
        throw ProtocolError("language is not supported by this server");
      }
      if (it.key() == "prompt") {
        throw ProtocolError("prompt is not supported by this server");
      }
      if (it.key() == "audio_layout") {
        throw ProtocolError(
            "audio_layout is not supported: this backend consumes headerless "
            "PCM16 mono 16 kHz audio and reports no named layout; omit the field");
      }
      if (!kAllowed.count(it.key())) {
        throw ProtocolError("unsupported session field: " + it.key());
      }
    }
    if (settings.contains("input_audio_format")) {
      const json& format = settings["input_audio_format"];
      if (!format.is_string() || format.get<std::string>() != "pcm16") {
        throw ProtocolError("input_audio_format must be pcm16");
      }
    }
    // turn_detection: null disables the server endpoint detector; a
    // {"type":"server_vad","silence_ms":N} object enables it. Absence keeps the
    // current setting, so a max_new_tokens-only update does not turn VAD off.
    const bool apply_turn_detection = settings.contains("turn_detection");
    bool vad_enabled = false;
    bool echo_suppression = session->echo_suppression;
    serve_detail::VadConfig vad_config;
    if (apply_turn_detection && !settings["turn_detection"].is_null()) {
      const json& turn = settings["turn_detection"];
      if (!turn.is_object()) {
        throw ProtocolError("turn_detection must be null or a server_vad object");
      }
      for (auto it = turn.begin(); it != turn.end(); ++it) {
        if (it.key() != "type" && it.key() != "silence_ms" &&
            it.key() != "echo_suppression") {
          throw ProtocolError("unsupported turn_detection field: " + it.key());
        }
      }
      if (!turn.contains("type") || !turn["type"].is_string() ||
          turn["type"].get<std::string>() != "server_vad") {
        throw ProtocolError("turn_detection type must be server_vad");
      }
      if (turn.contains("echo_suppression")) {
        if (!turn["echo_suppression"].is_boolean()) {
          throw ProtocolError("turn_detection echo_suppression must be a boolean");
        }
        echo_suppression = turn["echo_suppression"].get<bool>();
      }
      if (turn.contains("silence_ms")) {
        const json& silence = turn["silence_ms"];
        const bool valid =
            silence.is_number_integer() &&
            (silence.is_number_unsigned()
                 ? silence.get<uint64_t>() >= 100 && silence.get<uint64_t>() <= 5000
                 : silence.get<int64_t>() >= 100 && silence.get<int64_t>() <= 5000);
        if (!valid) {
          throw ProtocolError(
              "turn_detection silence_ms must be between 100 and 5000");
        }
        vad_config.silence_ms = static_cast<int>(
            silence.is_number_unsigned()
                ? silence.get<uint64_t>()
                : static_cast<uint64_t>(silence.get<int64_t>()));
      }
      vad_enabled = true;
    }
    int64_t max_tokens = session->max_tokens;
    if (settings.contains("max_new_tokens")) {
      const json& limit = settings["max_new_tokens"];
      // nlohmann parses a non-negative JSON integer as number_unsigned, so both
      // signed and unsigned values must be accepted when they are in range.
      const bool valid =
          limit.is_number_integer() &&
          (limit.is_number_unsigned()
               ? limit.get<uint64_t>() >= 1 && limit.get<uint64_t>() <= 4096
               : limit.get<int64_t>() >= 1 && limit.get<int64_t>() <= 4096);
      if (!valid) {
        throw ProtocolError("max_new_tokens must be between 1 and 4096");
      }
      max_tokens = limit.is_number_unsigned()
                       ? static_cast<int64_t>(limit.get<uint64_t>())
                       : limit.get<int64_t>();
    }
    // reasoning_effort: forwarded verbatim to the stage's existing
    // `reasoning_effort` contract. Named levels or a 0..100 numeric budget.
    auto valid_reasoning_effort = [](const std::string& s) {
      static const std::set<std::string> kNames = {
          "none", "off", "chat", "disabled", "minimal", "low", "medium",
          "high", "xhigh", "max"};
      std::string t;
      t.reserve(s.size());
      for (char ch : s) t.push_back(static_cast<char>(std::tolower(ch)));
      if (kNames.count(t)) return true;
      if (!t.empty() && std::all_of(t.begin(), t.end(),
                                    [](unsigned char ch) { return std::isdigit(ch) || ch == '.'; })) {
        try {
          double v = std::stod(t);
          return v >= 0.0 && v <= 100.0;
        } catch (...) {
          return false;
        }
      }
      return false;
    };
    std::string reasoning_effort = session->reasoning_effort;
    if (settings.contains("reasoning_effort")) {
      const json& effort = settings["reasoning_effort"];
      if (!effort.is_string() || effort.get<std::string>().empty() ||
          !valid_reasoning_effort(effort.get<std::string>())) {
        throw ProtocolError(
            "reasoning_effort must be one of none/minimal/low/medium/high/"
            "xhigh/max or a numeric 0..100 budget");
      }
      reasoning_effort = effort.get<std::string>();
    }
    // audio_output: null disables the spoken response; an object enables it
    // and may name a voice. It is rejected when this process has no TTS stage.
    bool audio_output = session->audio_output;
    bool playback_ack = session->playback_ack;
    std::string voice = session->voice;
    if (settings.contains("audio_output")) {
      const json& audio = settings["audio_output"];
      if (audio.is_null()) {
        audio_output = false;
        playback_ack = false;
      } else {
        if (!audio.is_object()) {
          throw ProtocolError("audio_output must be null or an object");
        }
        for (auto it = audio.begin(); it != audio.end(); ++it) {
          if (it.key() != "voice" && it.key() != "playback_ack") {
            throw ProtocolError("unsupported audio_output field: " + it.key());
          }
        }
        if (audio.contains("playback_ack")) {
          if (!audio["playback_ack"].is_boolean()) {
            throw ProtocolError("audio_output playback_ack must be a boolean");
          }
          playback_ack = audio["playback_ack"].get<bool>();
        }
        if (audio.contains("voice")) {
          if (!audio["voice"].is_string() ||
              audio["voice"].get<std::string>().empty()) {
            throw ProtocolError("audio_output voice must be a non-empty string");
          }
          voice = audio["voice"].get<std::string>();
        }
        if (unified_ == nullptr || !unified_->tts_enabled()) {
          throw ProtocolError("audio output is not enabled on this server");
        }
        audio_output = true;
      }
    }
    // A spoken response needs the server to know where the turn ended; the
    // legacy transcription.done path closes the socket after one result.
    if (audio_output &&
        !(apply_turn_detection ? vad_enabled : session->vad != nullptr)) {
      throw ProtocolError("audio_output requires turn_detection server_vad");
    }
    bool computer_use = session->computer_use;
    bool computer_async_tools = session->computer_async_tools;
    bool computer_fuse_frame_query = session->computer_fuse_frame_query;
    bool computer_compact_action_tags = session->computer_compact_action_tags;
    bool computer_single_token_action = session->computer_single_token_action;
    bool computer_interleaved_dual_engine =
        session->computer_interleaved_dual_engine;
    bool computer_action_preemption = session->computer_action_preemption;
    bool computer_early_dispatch = session->computer_early_dispatch;
    bool computer_speculative_verify = session->computer_speculative_verify;
    int computer_action_ttl_ms = session->computer_action_ttl_ms;
    int computer_max_thinking_tokens = session->computer_max_thinking_tokens;
    std::string computer_skill_profile = session->computer_skill_profile;
    int visual_budget_tokens = session->visual_budget_tokens;
    int max_computer_steps = session->max_computer_steps;
    int screen_w = session->screen_ctx.width;
    int screen_h = session->screen_ctx.height;
    if (settings.contains("computer_use")) {
      const json& cu = settings["computer_use"];
      if (cu.is_boolean()) {
        computer_use = cu.get<bool>();
      } else if (cu.is_null()) {
        computer_use = false;
      } else if (cu.is_object()) {
        computer_use = cu.value("enabled", true);
        if (cu.contains("visual_budget_tokens")) {
          if (!cu["visual_budget_tokens"].is_number_integer()) {
            throw ProtocolError("computer_use visual_budget_tokens must be an integer");
          }
          visual_budget_tokens = std::clamp(
              static_cast<int>(cu["visual_budget_tokens"].get<int64_t>()), 512,
              1048576);
        }
        if (cu.contains("max_steps")) {
          if (!cu["max_steps"].is_number_integer()) {
            throw ProtocolError("computer_use max_steps must be an integer");
          }
          max_computer_steps =
              std::clamp(static_cast<int>(cu["max_steps"].get<int64_t>()), 1, 20000);
        }
        if (cu.contains("history") && cu["history"].is_array() &&
            session->sky_history.empty()) {
          for (const auto& item : cu["history"]) {
            if (!item.is_object()) continue;
            const std::string role = item.value("role", std::string(""));
            std::string content = item.value("content", std::string(""));
            if ((role != "user" && role != "assistant") || content.empty()) {
              continue;
            }
            utf8_truncate_safe(content, 1200);
            session->sky_history.emplace_back(role, std::move(content));
            while (session->sky_history.size() > 48) {
              session->sky_history.erase(session->sky_history.begin());
            }
          }
          for (auto it = session->sky_history.rbegin();
               it != session->sky_history.rend(); ++it) {
            if (it->first == "user" && !it->second.empty()) {
              session->sky.goal = it->second;
              break;
            }
          }
        }
        if (cu.contains("screen_width") && cu["screen_width"].is_number_integer()) {
          screen_w = std::clamp(
              static_cast<int>(cu["screen_width"].get<int64_t>()), 320, 7680);
        }
        if (cu.contains("screen_height") && cu["screen_height"].is_number_integer()) {
          screen_h = std::clamp(
              static_cast<int>(cu["screen_height"].get<int64_t>()), 240, 4320);
        }
        // computer_use.reasoning_effort overrides the top-level setting for
        // planning turns; instant full-duplex turns can set "none".
        if (cu.contains("reasoning_effort")) {
          if (!cu["reasoning_effort"].is_string() ||
              !valid_reasoning_effort(
                  cu["reasoning_effort"].get<std::string>())) {
            throw ProtocolError(
                "computer_use.reasoning_effort must be a supported effort "
                "level or numeric 0..100");
          }
          reasoning_effort = cu["reasoning_effort"].get<std::string>();
        }
        if (cu.contains("async_tools")) {
          if (!cu["async_tools"].is_boolean()) {
            throw ProtocolError("computer_use.async_tools must be a boolean");
          }
          computer_async_tools = cu["async_tools"].get<bool>();
        }
        if (cu.contains("fuse_frame_query")) {
          if (!cu["fuse_frame_query"].is_boolean()) {
            throw ProtocolError(
                "computer_use.fuse_frame_query must be a boolean");
          }
          computer_fuse_frame_query = cu["fuse_frame_query"].get<bool>();
        }
        if (cu.contains("compact_action_tags")) {
          if (!cu["compact_action_tags"].is_boolean()) {
            throw ProtocolError(
                "computer_use.compact_action_tags must be a boolean");
          }
          computer_compact_action_tags =
              cu["compact_action_tags"].get<bool>();
        }
        if (cu.contains("single_token_action")) {
          if (!cu["single_token_action"].is_boolean()) {
            throw ProtocolError(
                "computer_use.single_token_action must be a boolean");
          }
          computer_single_token_action =
              cu["single_token_action"].get<bool>();
        }
        if (cu.contains("max_thinking_tokens")) {
          if (!cu["max_thinking_tokens"].is_number_integer()) {
            throw ProtocolError(
                "computer_use.max_thinking_tokens must be an integer");
          }
          computer_max_thinking_tokens = std::clamp(
              static_cast<int>(cu["max_thinking_tokens"].get<int64_t>()), 0,
              8192);
        }
        if (cu.contains("interleaved_dual_engine")) {
          if (!cu["interleaved_dual_engine"].is_boolean()) {
            throw ProtocolError(
                "computer_use.interleaved_dual_engine must be a boolean");
          }
          computer_interleaved_dual_engine =
              cu["interleaved_dual_engine"].get<bool>();
        }
        if (cu.contains("action_preemption")) {
          if (!cu["action_preemption"].is_boolean()) {
            throw ProtocolError(
                "computer_use.action_preemption must be a boolean");
          }
          computer_action_preemption = cu["action_preemption"].get<bool>();
        }
        if (cu.contains("early_dispatch")) {
          if (!cu["early_dispatch"].is_boolean()) {
            throw ProtocolError(
                "computer_use.early_dispatch must be a boolean");
          }
          computer_early_dispatch = cu["early_dispatch"].get<bool>();
        }
        if (cu.contains("speculative_verify")) {
          if (!cu["speculative_verify"].is_boolean()) {
            throw ProtocolError(
                "computer_use.speculative_verify must be a boolean");
          }
          computer_speculative_verify = cu["speculative_verify"].get<bool>();
        }
        if (cu.contains("action_ttl_ms")) {
          if (!cu["action_ttl_ms"].is_number_integer()) {
            throw ProtocolError(
                "computer_use.action_ttl_ms must be an integer");
          }
          computer_action_ttl_ms = std::clamp(
              static_cast<int>(cu["action_ttl_ms"].get<int64_t>()), 500, 60000);
        }
        if (cu.contains("skill_profile")) {
          if (!cu["skill_profile"].is_string()) {
            throw ProtocolError("computer_use.skill_profile must be a string");
          }
          const std::string sp =
              serve_detail::lower_ascii(cu["skill_profile"].get<std::string>());
          if (!sp.empty() && sp != "general" && sp != "rts" && sp != "reflex" &&
              sp != "workspace" && sp != "board") {
            throw ProtocolError(
                "computer_use.skill_profile must be one of: general, rts, "
                "reflex, workspace, board");
          }
          computer_skill_profile = (sp == "general") ? std::string("") : sp;
        }
      } else {
        throw ProtocolError("computer_use must be a boolean, null, or object");
      }
      if (computer_use && unified_ == nullptr) {
        throw ProtocolError("computer_use requires an attached unified VLM engine");
      }
    }
    session->max_tokens = max_tokens;
    session->reasoning_effort = reasoning_effort;
    session->audio_output = audio_output;
    session->playback_ack = audio_output && playback_ack;
    session->echo_suppression = echo_suppression;
    session->voice = voice;
    session->computer_use = computer_use;
    session->computer_async_tools = computer_use && computer_async_tools;
    session->computer_fuse_frame_query =
        computer_use && computer_fuse_frame_query;
    session->computer_compact_action_tags =
        computer_use && computer_compact_action_tags;
    session->computer_single_token_action =
        computer_use && computer_single_token_action;
    session->computer_max_thinking_tokens =
        computer_use ? computer_max_thinking_tokens : 0;
    session->computer_interleaved_dual_engine =
        computer_use && computer_interleaved_dual_engine &&
        unified_ != nullptr && unified_->has_dual_vlm();
    session->computer_action_preemption =
        computer_use && computer_action_preemption;
    session->computer_early_dispatch =
        computer_use && computer_early_dispatch;
    session->computer_speculative_verify =
        computer_use && computer_speculative_verify &&
        unified_ != nullptr && unified_->has_dual_vlm();
    session->computer_action_ttl_ms = computer_action_ttl_ms;
    session->computer_skill_profile =
        computer_use ? computer_skill_profile : std::string("");
    session->visual_budget_tokens = visual_budget_tokens;
    session->max_computer_steps = max_computer_steps;
    session->screen_ctx.width = screen_w;
    session->screen_ctx.height = screen_h;
    if (apply_turn_detection) {
      if (vad_enabled) {
        session->vad = std::make_unique<serve_detail::EchoRobustVad>(vad_config);
      } else {
        session->vad.reset();
        session->speech_open = false;
      }
    }
    if (session->vad) session->vad->reset_reference();
    session->ready = true;
    send(wsi, session,
         {{"type", "transcription_session.updated"},
          {"session", effective_session(*session, atd_enabled_,
                                        atd_denoise_enabled_,
                                        atd_neural_speaker_enabled_,
                                        config_.served_model_name)}});
  }

  void acknowledge_playback(lws* wsi, RealtimeSession* session,
                            const json& event) {
    if (!session->playback_ack) {
      throw ProtocolError(
          "playback_ack requires audio_output.playback_ack=true");
    }
    if (!event.contains("response_id") || !event["response_id"].is_string() ||
        !event.contains("text_cursor") ||
        !event["text_cursor"].is_number_integer()) {
      throw ProtocolError(
          "playback_ack requires response_id and an integer text_cursor");
    }
    const std::string response_id = event["response_id"].get<std::string>();
    const json& cursor_json = event["text_cursor"];
    if ((!cursor_json.is_number_unsigned() && cursor_json.get<int64_t>() < 0) ||
        cursor_json.get<uint64_t>() >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      throw ProtocolError("playback_ack text_cursor is out of range");
    }
    // A late ack for a cancelled/replaced response is expected in a duplex
    // stream. It must not mutate the new response or close the socket.
    if (response_id != session->response_request_id) return;
    const size_t cursor = static_cast<size_t>(cursor_json.get<uint64_t>());
    if (cursor < session->response_ack_cursor ||
        session->response_issued_cursors.count(cursor) == 0) {
      return;
    }
    session->response_ack_cursor = cursor;
    const bool final = session->response_generation_complete &&
                       cursor == session->response_text.size();
    if (final) {
      if (unified_ == nullptr ||
          !unified_->complete_realtime_playback(
              response_id, session->unified_session, cursor)) {
        return;
      }
      unified_->release(response_id);
      disown_unified_response(response_id);
      session->response_request_id.clear();
    }
    send(wsi, session, {{"type", "response.playback_ack"},
                        {"response_id", response_id},
                        {"segment_id", session->response_segment},
                        {"text_cursor", cursor},
                        {"final", final}});
    if (final) reset_response_tracking(session);
  }

  // Wire speaker enrollment/clear. A null audio field clears the print; a
  // base64 PCM16 string enrolls it. Enrollment failure is reported as an event
  // and never closes the socket.
  void enroll_speaker(lws* wsi, RealtimeSession* session, const json& event) {
    bool has_threshold = false;
    float req_threshold = 0.50f;
    if (event.contains("threshold") && !event["threshold"].is_null()) {
      const json& threshold = event["threshold"];
      if (!threshold.is_number()) {
        throw ProtocolError("enroll_speaker threshold must be a number");
      }
      has_threshold = true;
      req_threshold = static_cast<float>(threshold.get<double>());
      if (!atd_neural_speaker_enabled_) {
        session->speaker_verifier.set_threshold(req_threshold);
      }
    }
    if (!event.contains("audio") || event["audio"].is_null()) {
      session->speaker_verifier.clear();
      session->neural_speaker_enrolled = false;
      session->speaker_score_valid = false;
      if (atd_neural_speaker_enabled_) {
        atd_client_.clear_speaker_sync(session->unified_session);
      }
      send(wsi, session, {{"type", "speaker.cleared"}});
      return;
    }
    const json& audio = event["audio"];
    if (!audio.is_string()) {
      throw ProtocolError("enroll_speaker audio must be base64 PCM16 or null");
    }
    const std::string pcm = util::base64_decode(
        audio.get_ref<const std::string&>(), kMaxMessageBytes,
        /*require_nonempty=*/true);
    if (pcm.empty() || pcm.size() % 2 != 0) {
      throw ProtocolError("invalid PCM16 enrollment audio");
    }
    if (atd_neural_speaker_enabled_) {
      float applied_threshold = req_threshold;
      std::string err;
      if (!atd_client_.enroll_speaker_sync(session->unified_session, pcm,
                                           has_threshold, req_threshold,
                                           applied_threshold, err)) {
        send(wsi, session,
             {{"type", "speaker.enroll_failed"}, {"error", err}});
        return;
      }
      session->neural_speaker_enrolled = true;
      send(wsi, session,
           {{"type", "speaker.enrolled"},
            {"threshold", applied_threshold},
            {"backend", "campplus"}});
      return;
    }
    std::vector<int16_t> samples(pcm.size() / 2);
    std::memcpy(samples.data(), pcm.data(), pcm.size() & ~size_t{1});
    if (!session->speaker_verifier.enroll(samples.data(), samples.size(),
                                         16000)) {
      send(wsi, session,
           {{"type", "speaker.enroll_failed"},
            {"error", "enrollment requires at least 0.4 s of voiced PCM16 audio"}});
      return;
    }
    send(wsi, session,
         {{"type", "speaker.enrolled"},
          {"threshold", session->speaker_verifier.threshold()}});
  }

  void receive(lws* wsi, RealtimeSession* session, const void* data, size_t length) {
    if (session->close_after_write) return;
    if (length > kMaxMessageBytes - std::min(session->incoming.size(), kMaxMessageBytes)) {
      fail(wsi, session, "realtime message exceeds 1 MiB");
      return;
    }
    session->incoming.append(static_cast<const char*>(data), length);
    if (!lws_is_final_fragment(wsi) || lws_remaining_packet_payload(wsi) > 0) return;
    std::string message = std::move(session->incoming);
    session->incoming.clear();
    try {
      const json event = json::parse(message);
      if (!event.is_object() || !event.contains("type") || !event["type"].is_string()) {
        throw ProtocolError("realtime event requires a type");
      }
      const std::string type = event["type"].get<std::string>();
      if (type == "session.update") {
        if (!event.contains("session") || !event["session"].is_object()) {
          throw ProtocolError("session.update requires a session object");
        }
        update_session(wsi, session, event["session"]);
      } else if (type == "input_audio_buffer.append") {
        // A preview in flight does not block appends: that is what makes the
        // input continuous. With server VAD a final turn must also keep
        // reading, because the next utterance is what interrupts it. Only the
        // legacy no-VAD session refuses audio after its final commit.
        if (session->request_is_final && !session->vad) {
          throw ProtocolError(
              "audio append is not accepted after transcription.done");
        }
        if (!session->ready || !event.contains("audio") || !event["audio"].is_string()) {
          throw ProtocolError("audio append requires a string after session.update");
        }
        std::string pcm = util::base64_decode(
            event["audio"].get_ref<const std::string&>(), kMaxMessageBytes,
            /*require_nonempty=*/true);
        if (pcm.empty() || pcm.size() % 2 != 0) throw ProtocolError("invalid PCM16 audio append");
        append_audio(wsi, session, pcm);
      } else if (type == "input_audio_buffer.enroll_speaker") {
        enroll_speaker(wsi, session, event);
      } else if (type == "output_audio_buffer.playback_ack") {
        acknowledge_playback(wsi, session, event);
      } else if (type == "input_screen_frame") {
        handle_screen_frame(wsi, session, event);
      } else if (type == "input_text") {
        handle_input_text(wsi, session, event);
      } else if (type == "computer.command.results") {
        handle_computer_results(wsi, session, event);
      } else if (type == "computer.async.result") {
        handle_computer_async_result(wsi, session, event);
      } else if (type == "computer.async.cancel") {
        handle_computer_async_cancel(wsi, session, event);
      } else if (type == "computer.safety.decision") {
        handle_safety_decision(wsi, session, event);
      } else if (type == "computer.interrupt") {
        handle_computer_interrupt(wsi, session, event);
      } else if (type == "transcription.done") {
        submit_final(wsi, session);
      } else {
        throw ProtocolError("unsupported realtime event type");
      }
    } catch (const std::exception& error) {
      fail(wsi, session, error.what());
    }
  }

  void drain_atd() {
    if (!atd_enabled_) return;
    std::deque<serve_detail::AtdStepResult> batch;
    {
      std::lock_guard<std::mutex> lock(atd_mu_);
      batch.swap(atd_queue_);
    }
    for (const auto& res : batch) {
      for (lws* wsi : sessions_) {
        auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
        if (!session || session->close_after_write ||
            session->unified_session != res.session_id ||
            session->atd_generation != res.generation || !session->vad) {
          continue;
        }
        if (!res.ok) {
          std::cerr << "realtime atd error session=" << res.session_id
                    << " err=" << res.error << "\n";
          if (res.need_reset) {
            session->atd_generation += 1;
            session->atd_pending_pcm.clear();
            session->atd_need_first_chunk = true;
            atd_client_.enqueue_reset(session->unified_session,
                                      session->atd_generation);
          }
          break;
        }
        if (!res.clean_audio.empty()) {
          const size_t chunk_start_abs =
              res.chunk_end_abs >= res.clean_audio.size()
                  ? (res.chunk_end_abs - res.clean_audio.size())
                  : 0;
          if (session->clean_audio.empty()) {
            session->clean_audio_base_offset = chunk_start_abs;
          } else if (chunk_start_abs !=
                     session->clean_audio_base_offset +
                         session->clean_audio.size()) {
            session->clean_audio.clear();
            session->clean_audio_base_offset = chunk_start_abs;
          }
          session->clean_audio.append(res.clean_audio);
          if (!session->speech_open && session->request_id.empty() &&
              session->clean_audio.size() > kAtdIdleKeepBytes) {
            const size_t cdrop =
                (session->clean_audio.size() - kAtdIdleKeepBytes) & ~size_t{1};
            session->clean_audio.erase(0, cdrop);
            session->clean_audio_base_offset += cdrop;
          }
        }
        if (res.barge_in_rejected) {
          send(wsi, session,
               {{"type", "speaker.rejected"},
                {"segment_id", session->segment_id},
                {"score", res.speaker_score},
                {"threshold", res.speaker_threshold},
                {"reason", "barge_in_blocked"}});
          break;
        }
        const std::string& tok = res.decoded_token;
        if (tok != "<|background_user_silent|>") {
          std::cerr << "realtime atd segment=" << session->segment_id
                    << " token=" << tok << " raw=" << res.raw_token
                    << " playing=" << (res.playing_when_sent ? 1 : 0)
                    << " step_ms=" << res.step_ms << "\n";
        }
        const bool tts_playing =
            !(session->computer_use && !session->audio_output) &&
            !session->response_request_id.empty() && !session->warmup_held;
        const bool sky_busy =
            session->computer_use && !session->audio_output &&
            ((!session->response_request_id.empty() && !session->warmup_held) ||
             session->sky.is_busy());
        const size_t chunk_end_rel =
            res.chunk_end_abs > session->audio_base_offset
                ? std::min(session->audio.size(),
                           res.chunk_end_abs - session->audio_base_offset)
                : session->audio.size();
        size_t onset = chunk_end_rel >= serve_detail::kAtdChunkBytes
                           ? (chunk_end_rel - serve_detail::kAtdChunkBytes)
                           : 0;
        onset &= ~size_t{1};
        auto check_sky_barge_in_speaker = [&](int speak_chunks,
                                              bool allow_short_wait) -> int {
          // Returns: 1 = allow barge-in, 0 = defer 1 chunk for >=0.35s voice,
          // -1 = bystander rejected by CAM++.
          if (!sky_busy || !atd_neural_speaker_enabled_ ||
              !session->neural_speaker_enrolled) {
            return 1;
          }
          const size_t want_bytes = std::min<size_t>(
              static_cast<size_t>(std::max(1, speak_chunks)) *
                      serve_detail::kAtdChunkBytes +
                  3200,  // +100ms onset lead-in, avoiding dead silence dilution
              30720);
          if (allow_short_wait && want_bytes < 14000 && speak_chunks < 2) {
            return 0;  // Wait 1 more 320ms chunk so CAM++ gets >=0.64s speech
          }
          const size_t end = session->audio.size();
          const size_t slice_bytes = std::min(end, std::max<size_t>(want_bytes, 14000)) & ~size_t{1};
          if (slice_bytes < 11200) return 1;
          const std::string raw_slice = normalize_quiet_pcm16_copy(
              session->audio.substr(end - slice_bytes, slice_bytes));
          duplex::SpeakerMatch match{};
          if (atd_client_.verify_speaker_sync(session->unified_session,
                                              raw_slice, match)) {
            if (!match.accepted) {
              send(wsi, session,
                   {{"type", "speaker.rejected"},
                    {"segment_id", session->segment_id},
                    {"score", match.score},
                    {"threshold", match.threshold},
                    {"reason", "barge_in_blocked"}});
              session->atd_active_speak_chunks = 0;
              return -1;
            }
            session->turn_speaker_verified = true;
            session->last_speaker_score = match.score;
            session->speaker_score_valid = true;
          }
          return 1;
        };
        if (tok == "<|user_turn_taken|>") {
          // Semantic turn onset / real user barge-in. Backchannels and
          // third-party voices emit separate tokens and never enter here.
          session->atd_active_speak_chunks += 1;
          if (!session->speech_open &&
              check_sky_barge_in_speaker(session->atd_active_speak_chunks,
                                         /*allow_short_wait=*/true) == 1) {
            const size_t back_bytes =
                static_cast<size_t>(std::max(1, session->atd_active_speak_chunks)) *
                serve_detail::kAtdChunkBytes;
            const size_t adj_onset =
                (chunk_end_rel >= back_bytes ? (chunk_end_rel - back_bytes) : 0) & ~size_t{1};
            on_speech_started(wsi, session, adj_onset);
          }
        } else if (tok == "<|user_turn_resumed|>" ||
                   tok == "<|background_user_speak|>") {
          session->atd_active_speak_chunks += 1;
          // While idle: open immediately on chunk 1.
          // While text-only Sky is active (speaker is silent, zero echo):
          // allow full-duplex voice barge-in immediately on <|user_turn_resumed|>
          // or after 2 consecutive <|background_user_speak|> chunks (640 ms) so
          // a single desk tap does not interrupt, while real speech interrupts fast.
          // While TTS voice audio is playing: require explicit <|user_turn_taken|>.
          const bool allow_sky_barge =
              sky_busy && (tok == "<|user_turn_resumed|>" ||
                           session->atd_active_speak_chunks >= 2);
          if (!session->speech_open &&
              ((!tts_playing && !sky_busy) || allow_sky_barge)) {
            const int spk_ok =
                allow_sky_barge
                    ? check_sky_barge_in_speaker(session->atd_active_speak_chunks,
                                                 /*allow_short_wait=*/true)
                    : 1;
            if (spk_ok == 1) {
              const size_t back_bytes =
                  static_cast<size_t>(std::max(1, session->atd_active_speak_chunks)) *
                  serve_detail::kAtdChunkBytes;
              const size_t adj_onset =
                  (chunk_end_rel >= back_bytes ? (chunk_end_rel - back_bytes) : 0) & ~size_t{1};
              on_speech_started(wsi, session, adj_onset);
            }
          }
        } else if (tok == "<|user_turn_end|>") {
          const int prev_chunks = session->atd_active_speak_chunks;
          session->atd_active_speak_chunks = 0;
          // Short crisp barge-in command (e.g. "停下!" lasting ~0.5s) where chunk 1
          // deferred for CAM++ and chunk 2 immediately ended the utterance.
          if (!session->speech_open && sky_busy && prev_chunks >= 1 &&
              check_sky_barge_in_speaker(prev_chunks + 1,
                                         /*allow_short_wait=*/false) == 1) {
            const size_t back_bytes =
                static_cast<size_t>(prev_chunks + 1) * serve_detail::kAtdChunkBytes;
            const size_t adj_onset =
                (chunk_end_rel >= back_bytes ? (chunk_end_rel - back_bytes) : 0) & ~size_t{1};
            on_speech_started(wsi, session, adj_onset);
          }
          if (session->speech_open) {
            on_speech_stopped(wsi, session);
          }
        } else if (tok == "<|user_turn_end_eager|>" &&
                   session->computer_use && !session->audio_output) {
          if (!session->speech_open && sky_busy &&
              session->atd_active_speak_chunks >= 1 &&
              check_sky_barge_in_speaker(session->atd_active_speak_chunks + 1,
                                         /*allow_short_wait=*/false) == 1) {
            const size_t back_bytes =
                static_cast<size_t>(session->atd_active_speak_chunks + 1) *
                serve_detail::kAtdChunkBytes;
            const size_t adj_onset =
                (chunk_end_rel >= back_bytes ? (chunk_end_rel - back_bytes) : 0) & ~size_t{1};
            on_speech_started(wsi, session, adj_onset);
          }
          // Text-first Skydive commits on Fish ATD's semantic eager turn-end
          // once at least 0.5 s of speech and a non-empty preview exist,
          // shaving ~320-400 ms off voice-to-action latency.
          if (session->speech_open) {
            const size_t spoken_bytes =
                session->audio.size() > session->turn_audio_start
                    ? (session->audio.size() - session->turn_audio_start)
                    : 0;
            if (spoken_bytes >= 16000 && !session->partial_text.empty()) {
              on_speech_stopped(wsi, session);
            }
          }
        } else if (tok == "<|background_user_silent|>" ||
                   tok == "<|background_third_party|>") {
          session->atd_active_speak_chunks = 0;
        }
        // <|user_backchannel|>, <|background_third_party|>, and
        // <|background_user_silent|> intentionally neither interrupt playback
        // nor prematurely chop an active utterance.
        if (session->speech_open) {
          maybe_submit_preview(wsi, session);
        }
        break;
      }
    }
  }

  void poll_sessions() {
    drain_atd();
    drain_partials();
    drain_live_visual_replies();
    drain_unified();
    const auto now = Clock::now();
    for (lws* wsi : sessions_) {
      auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
      if (!session) continue;
      // libwebsockets otherwise applies its connection-validity hangup even
      // while intentional delayed reads/backpressure leave application work
      // active. Keep transport idle expiry separate from request progress: this
      // never creates or extends a no-output response_deadline. A completed
      // ACK-mode response is covered only until its existing final-ACK deadline;
      // once that passes or ownership is released, ordinary idle policy resumes.
      const bool playback_ack_pending =
          session->playback_ack && session->response_generation_complete &&
          !session->response_request_id.empty() && now < session->response_deadline;
      const bool active_response =
          (!session->response_request_id.empty() &&
           (!session->response_generation_complete || !session->outbound.empty() ||
            playback_ack_pending)) ||
          any_dual_lane_active(session);
      if (!session->close_after_write &&
          (!session->request_id.empty() || active_response)) {
        lws_validity_confirmed(wsi);
      }
      for (int li = 0; li < RealtimeSession::kMaxVlmLanes; ++li) {
        auto& lane = session->dual_lanes[li];
        if (lane.active() && !lane.generation_complete &&
            now >= lane.deadline) {
          const std::string lid = std::move(lane.request_id);
          const int64_t lseg = lane.segment;
          lane.reset();
          drop_queued_response_events(session, lid);
          if (unified_ != nullptr) {
            unified_->cancel(lid, "timeout");
            unified_->release(lid);
          }
          disown_unified_response(lid);
          send(wsi, session,
               {{"type", "response.failed"},
                {"response_id", lid},
                {"segment_id", lseg},
                {"lane", li},
                {"error", "interleaved vlm lane timed out"}});
        }
      }
      if (!session->response_request_id.empty() &&
          !session->response_generation_complete &&
          now >= session->response_deadline) {
        const int64_t segment = session->response_segment;
        cancel_and_release_response(session, "timeout");
        if (session->computer_use) session->sky.stop_task();
        send(wsi, session, {{"type", "response.failed"},
                            {"segment_id", segment},
                            {"error", "spoken response timed out"}});
      }
      if (session->request_id.empty()) continue;
      const std::string request_id = session->request_id;
      if (!coordinator_.wait(request_id, 0)) {
        if (now >= session->deadline) {
          coordinator_.abort(request_id);
          coordinator_.release(request_id);
          active_request_sessions_.erase(session->request_id);
          session->request_id.clear();
          // A preview that overruns its deadline is dropped; only a committed
          // final turn times the session out.
          if (session->request_is_final) {
            session->request_is_final = false;
            fail(wsi, session, "realtime transcription timed out");
          }
        }
        continue;
      }
      auto info = coordinator_.info(request_id);
      coordinator_.release(request_id);
      active_request_sessions_.erase(session->request_id);
      session->request_id.clear();
      if (!session->request_is_final) {
        // A preview failure is not a turn failure: the next window retries.
        if (info && info->state == "completed") {
          try {
            emit_preview(wsi, session, info->result);
            maybe_arm_warmup(wsi, session, session->partial_text);
          } catch (const std::exception& error) {
            std::cerr << "realtime preview dropped: " << error.what() << "\n";
          }
        }
        maybe_submit_preview(wsi, session);
        continue;
      }
      session->request_is_final = false;
      if (!info || info->state != "completed") {
        fail(wsi, session, info ? info->error : "request result disappeared");
        continue;
      }
      try {
        const std::string text = serve_detail::asr_result_text(info->result);
        send(wsi, session, {{"type", "transcription.segment"},
                            {"event_index", 1},
                            {"segment_id", session->segment_id},
                            {"text", text},
                            {"is_final", true}});
        json completed = {{"type", "transcription.completed"},
                          {"text", text},
                          {"segment_id", session->segment_id}};
        if (session->speaker_score_valid) {
          completed["speaker_score"] = session->last_speaker_score;
        }
        if (const auto metadata = live_generation_metadata(info->result)) {
          completed["generation_metadata"] = *metadata;
        }
        send(wsi, session, completed);
        if (session->warmup_held) {
          // The provisional VLM/TTS response has been running behind the hold
          // barrier. Exact normalized intent identity is the commit gate; a
          // revision discards it silently and uses the ordinary final path.
          if (session->warmup_gate.confirm_final(text)) {
            commit_warmup(wsi, session);
          } else {
            std::cerr << "realtime warmup_revise segment=" << session->segment_id
                      << " eligible=" << session->warmup_eligible_text.size()
                      << " final_chars=" << text.size() << "\n";
            abort_warmup(session, "warmup_final_mismatch");
            if (!handle_sky_live_user_input(wsi, session, text)) {
              start_response(wsi, session, text);
            }
          }
        } else {
          if (session->preview_stop_fired) {
            session->preview_stop_fired = false;
            if (sky_is_explicit_stop_command(text) ||
                sky_is_early_preview_stop_command(text)) {
              // Already halted ~450ms early on streaming ASR preview; suppress
              // duplicate stop ack and do NOT launch a spurious turn.
            } else if (!handle_sky_live_user_input(wsi, session, text)) {
              start_response(wsi, session, text);
            }
          } else if (!handle_sky_live_user_input(wsi, session, text)) {
            start_response(wsi, session, text);
          }
        }
        std::cerr << "realtime turn_done segment=" << session->segment_id
                  << " previews=" << session->partial_count
                  << " chars=" << text.size() << "\n";
      } catch (const std::exception& error) {
        fail(wsi, session, error.what());
        continue;
      }
      if (session->vad) {
        // Server VAD keeps the session open; the next utterance is a new turn.
        reset_turn(session);
      } else {
        session->close_after_write = true;
      }
    }
  }

  // Compact temporal tag: explicit PTS -> t=MM:SS or t=H:MM:SS; server live
  // elapsed -> t=+MM:SS.d (t=+H:MM:SS.d past one hour). One decimal digit.
  static std::string format_timestamp_tag(double sec, bool live) {
    if (!std::isfinite(sec) || sec < 0.0) return {};
    const long long tenths =
        static_cast<long long>(std::floor(std::max(0.0, sec) * 10.0 + 0.5));
    const long long frac = tenths % 10;
    const long long total_sec = tenths / 10;
    const long long hours = total_sec / 3600;
    const long long mins = (total_sec % 3600) / 60;
    const long long secs = total_sec % 60;
    std::ostringstream t;
    t << (live ? "+" : "");
    if (hours > 0) {
      t << hours << ":" << std::setw(2) << std::setfill('0') << mins << ":"
        << std::setw(2) << secs;
    } else {
      t << std::setw(2) << std::setfill('0') << mins << ":" << std::setw(2)
        << secs;
    }
    if (live) t << "." << frac;
    return t.str();
  }

  static std::string format_screen_meta(const serve_detail::ScreenContext& ctx,
                                        bool include_ax = true) {
    std::ostringstream oss;
    oss << "[Frame #" << ctx.frame_seq;
    if (ctx.timestamp_sec >= 0.0 && std::isfinite(ctx.timestamp_sec)) {
      oss << " t=" << format_timestamp_tag(ctx.timestamp_sec, ctx.timestamp_live);
    }
    oss << " " << ctx.width << "x" << ctx.height;
    // Zero cursor is the common untracked case; drop the token pair entirely.
    if (ctx.cursor_x != 0.0 || ctx.cursor_y != 0.0) {
      oss << " cursor=(" << static_cast<int>(ctx.cursor_x) << ","
          << static_cast<int>(ctx.cursor_y) << ")";
    }
    if (!ctx.front_app.empty()) oss << " app=" << ctx.front_app;
    if (!ctx.window_title.empty()) oss << " title=\"" << ctx.window_title << "\"";
    if (!ctx.focused_role.empty()) oss << " focus=" << ctx.focused_role;
    if (ctx.secure_input) oss << " SECURE_INPUT=1";
    if (include_ax && !ctx.ax_elements.empty()) {
      oss << " AX=[" << ctx.ax_elements << "]";
    }
    oss << "]";
    return oss.str();
  }

  static std::string normalize_image_data_url(const json& event) {
    if (!event.contains("image") || !event["image"].is_string()) return {};
    const std::string& raw = event["image"].get_ref<const std::string&>();
    if (raw.empty()) return {};
    if (raw.rfind("data:", 0) == 0) return raw;
    const std::string mime = event.value("mime_type", std::string("image/jpeg"));
    return "data:" + mime + ";base64," + raw;
  }

  // Returns false when the incoming frame carries an out-of-order older
  // `frame_seq` and must be dropped so newer screen state is never clobbered.
  static bool update_screen_context_from_json(serve_detail::ScreenContext& ctx,
                                              const json& event,
                                              bool& explicit_timestamp) {
    explicit_timestamp = false;
    if (event.contains("frame_seq") && event["frame_seq"].is_number_integer()) {
      const int64_t incoming_seq = event["frame_seq"].get<int64_t>();
      if (incoming_seq > 0 && incoming_seq < ctx.frame_seq) {
        return false;
      }
    }
    if (event.contains("timestamp_sec") && event["timestamp_sec"].is_number()) {
      const double ts = event["timestamp_sec"].get<double>();
      if (std::isfinite(ts) && ts >= 0.0) {
        ctx.timestamp_sec = ts;
        ctx.timestamp_live = false;
        explicit_timestamp = true;
      }
    }
    if (event.contains("width") && event["width"].is_number_integer()) {
      ctx.width = std::clamp(static_cast<int>(event["width"].get<int64_t>()),
                             1, 16384);
    }
    if (event.contains("height") && event["height"].is_number_integer()) {
      ctx.height = std::clamp(static_cast<int>(event["height"].get<int64_t>()),
                              1, 16384);
    }
    if (event.contains("cursor_x") && event["cursor_x"].is_number()) {
      ctx.cursor_x = event["cursor_x"].get<double>();
    }
    if (event.contains("cursor_y") && event["cursor_y"].is_number()) {
      ctx.cursor_y = event["cursor_y"].get<double>();
    }
    if (event.contains("front_app") && event["front_app"].is_string()) {
      ctx.front_app = event["front_app"].get<std::string>();
    }
    if (event.contains("window_title") && event["window_title"].is_string()) {
      ctx.window_title = event["window_title"].get<std::string>();
    }
    if (event.contains("focused_role") && event["focused_role"].is_string()) {
      ctx.focused_role = event["focused_role"].get<std::string>();
    }
    if (event.contains("ax_elements") && event["ax_elements"].is_string()) {
      std::string ax = event["ax_elements"].get<std::string>();
      utf8_truncate_safe(ax, 1024);
      ctx.ax_id_coords = serve_detail::parse_ax_element_coords(ax);
      ctx.ax_elements = std::move(ax);
    }
    if (event.contains("secure_input") && event["secure_input"].is_boolean()) {
      ctx.secure_input = event["secure_input"].get<bool>();
    }
    if (event.contains("frame_seq") && event["frame_seq"].is_number_integer()) {
      ctx.frame_seq = event["frame_seq"].get<int64_t>();
    } else {
      ctx.frame_seq += 1;
    }
    return true;
  }

  // Apply the server-side live clock when the client did not supply an
  // explicit video PTS. The clock starts at the first frame of the session.
  static void apply_frame_timestamp(RealtimeSession* session,
                                     bool explicit_timestamp) {
    auto& ctx = session->screen_ctx;
    if (explicit_timestamp) return;
    const auto now = Clock::now();
    if (!session->visual_clock_started) {
      session->visual_clock_start = now;
      session->visual_clock_started = true;
    }
    ctx.timestamp_sec =
        std::chrono::duration<double>(now - session->visual_clock_start).count();
    ctx.timestamp_live = true;
  }

  void drain_live_visual_replies() {
    std::deque<std::pair<std::string, json>> batch;
    {
      std::lock_guard<std::mutex> lk(live_vis_reply_mu_);
      batch.swap(live_vis_replies_);
    }
    for (auto& [sid, rep] : batch) {
      auto matches_sid = [](const RealtimeSession* s, const std::string& rsid) {
        if (s->unified_session == rsid) return true;
        const std::string pfx = s->unified_session + ":lane";
        return rsid.rfind(pfx, 0) == 0;
      };
      if (rep.value("status", "") != "ok") {
        const std::string err = rep.value("error", std::string("visual ingest error"));
        std::cerr << "realtime visual_live_append error sid=" << sid
                  << " err=" << err << "\n";
        for (lws* wsi : sessions_) {
          auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
          if (session != nullptr && !session->close_after_write &&
              matches_sid(session, sid)) {
            send(wsi, session,
                 {{"type", "computer.status"},
                  {"phase", "visual_error"},
                  {"detail", "屏幕帧注入失败：" + err}});
            break;
          }
        }
        continue;
      }
      for (lws* wsi : sessions_) {
        auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
        if (session == nullptr || session->close_after_write ||
            !matches_sid(session, sid)) {
          continue;
        }
        if (rep.contains("frame_seq") && rep["frame_seq"].is_number_integer()) {
          const int64_t rseq = rep["frame_seq"].get<int64_t>();
          if (rseq >= session->screen_ctx.frame_seq) {
            session->latest_screen_dirty = false;
          }
        }
        uint64_t rx = 0, coal = 0, ing = 0;
        live_visual_ctrl_.copy_stats(rx, coal, ing);
        if (live_visual_ctrl_secondary_.enabled()) {
          uint64_t rx2 = 0, coal2 = 0, ing2 = 0;
          live_visual_ctrl_secondary_.copy_stats(rx2, coal2, ing2);
          rx += rx2;
          coal += coal2;
          ing += ing2;
        }
        if (live_visual_ctrl_tertiary_.enabled()) {
          uint64_t rx3 = 0, coal3 = 0, ing3 = 0;
          live_visual_ctrl_tertiary_.copy_stats(rx3, coal3, ing3);
          rx += rx3;
          coal += coal3;
          ing += ing3;
        }
        rep["frames_received"] = rx;
        rep["coalesced_frames"] = coal;
        rep["frames_ingested"] = ing;
        rep["type"] = "screen.memory.updated";
        send(wsi, session, rep);
        break;
      }
    }
  }

  void submit_background_visual_ingest(RealtimeSession* session) {
    if (unified_ == nullptr || !session->computer_use) return;
    if (!session->visual_ingest_request_id.empty()) return;
    if (!session->response_request_id.empty()) return;
    if (!session->latest_screen_dirty || session->latest_screen_image_url.empty()) {
      return;
    }
    Value::Map inputs;
    Value::Array messages;
    Value::Map user_msg;
    user_msg["role"] = Value("user");
    Value::Array parts;
    Value::Map img_part;
    img_part["type"] = Value("image_url");
    Value::Map img_url;
    img_url["url"] = Value(session->latest_screen_image_url);
    img_part["image_url"] = Value(std::move(img_url));
    parts.push_back(Value(std::move(img_part)));
    Value::Map txt_part;
    txt_part["type"] = Value("text");
    txt_part["text"] = Value(format_screen_meta(session->screen_ctx));
    parts.push_back(Value(std::move(txt_part)));
    user_msg["content"] = Value(std::move(parts));
    messages.push_back(Value(std::move(user_msg)));
    inputs["messages"] = Value(std::move(messages));
    Value::Array modalities;
    modalities.push_back(Value("text"));
    inputs["output_modalities"] = Value(std::move(modalities));
    StagePayload payload;
    payload.request.inputs = Value(std::move(inputs));
    payload.request.params["max_new_tokens"] = Value(int64_t{1});
    payload.request.params["visual_session_op"] = Value("append_frame");
    payload.request.params["visual_session_id"] = Value(session->unified_session);
    payload.request.params["visual_budget_tokens"] =
        Value(static_cast<int64_t>(effective_visual_budget_tokens(session)));
    payload.request.params["visual_system_prompt"] =
        Value(sky_system_prompt(session));
    payload.request.params["visual_tools_json"] =
        Value(sky_tools_json(session));
    payload.request.metadata["request_type"] = Value("chat");
    try {
      session->visual_ingest_request_id = unified_->submit(std::move(payload));
      own_unified_response(session->visual_ingest_request_id);
      session->latest_screen_dirty = false;
      session->visual_memory_active = true;
    } catch (const std::exception& err) {
      std::cerr << "realtime visual_ingest failed: " << err.what() << "\n";
    }
  }

  void handle_screen_frame(lws* wsi, RealtimeSession* session,
                           const json& event) {
    if (!session->ready || !session->computer_use) {
      throw ProtocolError(
          "input_screen_frame requires session.update with computer_use=true");
    }
    const std::string data_url = normalize_image_data_url(event);
    if (data_url.empty()) {
      throw ProtocolError("input_screen_frame requires a non-empty image");
    }
    bool explicit_ts = false;
    if (!update_screen_context_from_json(session->screen_ctx, event,
                                         explicit_ts)) {
      return;
    }
    apply_frame_timestamp(session, explicit_ts);
    if (session->latest_screen_dirty) {
      session->video_frames_coalesced += 1;
    }
    session->video_frames_received += 1;
    session->latest_screen_image_url = data_url;
    session->latest_screen_dirty = true;
    const bool want_interrupt = event.value("interrupt", false);
    const bool is_passive = event.value("passive", false);
    const bool want_trigger_turn = event.value("trigger_turn", false);
    const bool dual_interleaved = interleaved_dual_active(session);
    if (want_interrupt &&
        (!session->response_request_id.empty() ||
         any_dual_lane_active(session))) {
      barge_in_response(wsi, session);
    }
    // Passive desktop watcher polls must NEVER hijack an active generation or
    // burn KV compaction churn while a synchronous tool batch is running.
    // In Wave 151 `async_tools` mode, live video frames ALWAYS stream straight
    // into `visual_live_append` non-blockingly while tools execute in parallel!
    if (is_passive &&
        (session->sky.waiting_safety() ||
         (!session->computer_async_tools &&
          (!session->response_request_id.empty() ||
           any_dual_lane_active(session) ||
           session->sky.waiting_tool())))) {
      return;
    }
    // Wave 154 Fused Single-Prefill Fast Path: during active rapid task loops,
    // `fuse_frame_query=true` keeps the latest streaming video frame in O(1)
    // latest-wins memory (zero extra 40-layer `visual_live_append` prefill!)
    // and fuses it directly into the single `query` prefill on dispatch.
    // Wave 164 Idle Pre-Warm: when a dedicated live control channel
    // (`dsv41-ctrl` / `ink2-ctrl`) is connected and the session is IDLE
    // (watching screen / waiting for voice), still pre-ingest live frames into
    // the 64K/24K visual KV so voice-to-action starts at ~110ms with zero ViT wait!
    const bool idle_live_prewarm =
        session->computer_fuse_frame_query &&
        !dual_interleaved &&
        live_visual_ctrl_.enabled() &&
        !session->sky.task_active &&
        session->response_request_id.empty() &&
        !any_dual_lane_active(session);
    if (!session->computer_fuse_frame_query || idle_live_prewarm) {
      if (dual_interleaved) {
        // Warm whichever engine lane is currently idle with live video frames
        // so both KV caches stay fresh without stalling the busy lane!
        const int idle_lane = pick_free_dual_lane(session);
        LiveVisualCtrlClient* ctrl =
            (idle_lane >= 0) ? ctrl_for_lane(idle_lane) : nullptr;
        if (ctrl != nullptr) {
          LiveVisualCtrlClient::FrameJob job;
          job.session_id =
              session->unified_session + ":lane" + std::to_string(idle_lane);
          job.image_url = data_url;
          job.meta = format_screen_meta(session->screen_ctx);
          job.system_prompt = sky_system_prompt(session);
          job.tools_json = sky_tools_json(session);
          job.budget_tokens = effective_visual_budget_tokens(session);
          job.frame_seq = session->screen_ctx.frame_seq;
          job.wait_idle = want_interrupt;
          job.reasoning_effort = session->reasoning_effort;
          ctrl->enqueue(std::move(job));
          session->visual_memory_active = true;
        }
      } else if (live_visual_ctrl_.enabled()) {
        LiveVisualCtrlClient::FrameJob job;
        job.session_id = session->unified_session;
        job.image_url = data_url;
        job.meta = format_screen_meta(session->screen_ctx);
        job.system_prompt = sky_system_prompt(session);
        job.tools_json = sky_tools_json(session);
        job.budget_tokens = effective_visual_budget_tokens(session);
        job.frame_seq = session->screen_ctx.frame_seq;
        job.wait_idle = want_interrupt;
        job.reasoning_effort = session->reasoning_effort;
        live_visual_ctrl_.enqueue(std::move(job));
        session->visual_memory_active = true;
      } else {
        submit_background_visual_ingest(session);
      }
    }
    // Wave 152/154: Video-driven supplementary turn trigger. In dual-engine
    // interleaved mode, a fresh video frame dispatches IMMEDIATELY on the free
    // engine lane while the other engine is still generating!
    const bool can_dispatch_turn =
        dual_interleaved ? (pick_free_dual_lane(session) >= 0)
                         : session->response_request_id.empty();
    if ((session->computer_async_tools || dual_interleaved) &&
        want_trigger_turn && can_dispatch_turn &&
        !session->sky.waiting_safety() &&
        !session->sky.stale_batch_discard &&
        (session->sky.task_active ||
         (dual_interleaved && any_dual_lane_active(session))) &&
        session->computer_step_count < session->max_computer_steps) {
      trigger_async_observation_turn(wsi, session, "video_tick");
    }
  }

  void execute_sky_voice_stop(lws* wsi, RealtimeSession* session,
                              const std::string& trimmed,
                              bool from_preview = false) {
    std::cerr << "realtime sky_voice_stop sid=" << session->unified_session
              << " early_preview=" << (from_preview ? 1 : 0)
              << " text=\"" << trimmed << "\"\n";
    barge_in_response(wsi, session);
    auto cancelled_all = session->sky.cancel_or_preempt_actions(
        "", "all", "canceled",
        from_preview ? "voice_preview_stop" : "user_voice_stop",
        epoch_millis());
    if (!cancelled_all.empty()) {
      session->next_action_epoch += 1;
      send(wsi, session,
           {{"type", "computer.action.cancel"},
            {"mode", "interrupt"},
            {"batch_ids", cancelled_all},
            {"channel", "all"},
            {"reason", from_preview ? "voice_preview_stop" : "user_voice_stop"},
            {"action_epoch", session->next_action_epoch}});
    }
    if (!session->pending_safety_check_id.empty()) {
      const std::string cid = session->pending_safety_check_id;
      const std::string rid = session->pending_safety_response_id;
      session->pending_safety_check_id.clear();
      session->pending_safety_response_id.clear();
      session->pending_safety_commands.clear();
      send(wsi, session,
           {{"type", "computer.safety.finished"},
            {"check_id", cid},
            {"response_id", rid},
            {"outcome", "cancelled"}});
    }
    session->computer_step_count = 0;
    session->sky.interrupt();
    session->sky.pending_live_utterances.clear();
    session->pending_early_tool_result.reset();
    session->pending_async_wake = false;
    json intr = {{"type", "computer.interrupted"},
                 {"reason", "user_voice_stop"},
                 {"segment_id", session->segment_id}};
    if (from_preview) intr["early_preview"] = true;
    send(wsi, session, intr);
    const std::string stop_resp_id =
        "sky-stop-" + std::to_string(++next_request_id_);
    send(wsi, session,
         {{"type", "response.text.delta"},
          {"response_id", stop_resp_id},
          {"segment_id", session->segment_id},
          {"text", "好的，已停下。"}});
    send(wsi, session,
         {{"type", "response.completed"},
          {"response_id", stop_resp_id},
          {"segment_id", session->segment_id}});
  }

  // True Full-Duplex Sky live input router: while text-only Sky is actively
  // thinking or executing a Mac batch, explicit stop commands halt immediately
  // without launching a new tool task; live steering during active `<think>`
  // performs zero-re-prefill Hot Thought Steering; all other spoken/typed
  // utterances queue non-destructively into `pending_live_utterances` for
  // seamless folding into the very next step!
  bool handle_sky_live_user_input(lws* wsi, RealtimeSession* session,
                                  const std::string& text) {
    if (!(session->computer_use && !session->audio_output &&
          (session->sky.is_busy() || !session->response_request_id.empty() ||
           any_dual_lane_active(session) ||
           (!session->sky.async_in_flight.empty() &&
            sky_is_explicit_stop_command(serve_detail::trim_ascii(text)))))) {
      return false;
    }
    const std::string trimmed = serve_detail::trim_ascii(text);
    if (trimmed.empty()) {
      return true;
    }
    if (sky_is_explicit_stop_command(trimmed)) {
      execute_sky_voice_stop(wsi, session, trimmed, /*from_preview=*/false);
      return true;
    }
    // Wave 162 Tier 1A: Hot Thought Steering (prefix-preserving thinking
    // interruption)! When the model is actively inside `<think>` and has NOT
    // yet emitted any command, immediately preempt the stale reasoning stream,
    // keep the hot KV prefix alive (`visual_close_aborted_think=true`), and
    // steer onto the user's new instruction in ~15-25 ms with zero re-prefill!
    if (!session->response_request_id.empty() &&
        session->response_in_thinking &&
        !session->response_early_dispatched &&
        session->sky_filter.commands().empty() &&
        !interleaved_dual_active(session)) {
      std::cerr << "realtime sky_hot_thought_steer sid="
                << session->unified_session << " text=\"" << trimmed << "\"\n";
      barge_in_response(wsi, session);
      session->visual_close_aborted_think = true;
      session->sky.goal = trimmed;
      session->sky.reset_batch_guards();
      session->sky.pending_live_utterances.clear();
      send(wsi, session,
           {{"type", "computer.thought_steered"},
            {"text", trimmed},
            {"segment_id", session->segment_id}});
      const std::string steer_prompt =
          "[USER INTERRUPTED THINKING — PIVOT IMMEDIATELY]: " + trimmed +
          "\nStop the previous line of thought and act directly on this new "
          "user instruction right now.";
      start_response(wsi, session, steer_prompt, /*role_override=*/"user");
      return true;
    }
    std::cerr << "realtime sky_live_input_queued sid="
              << session->unified_session << " text=\"" << trimmed << "\"\n";
    session->sky.pending_live_utterances.push_back(trimmed);
    while (session->sky.pending_live_utterances.size() > 6) {
      session->sky.pending_live_utterances.erase(
          session->sky.pending_live_utterances.begin());
    }
    send(wsi, session,
         {{"type", "computer.live_input_queued"},
          {"text", trimmed},
          {"queued", session->sky.pending_live_utterances.size()}});
    return true;
  }

  void handle_input_text(lws* wsi, RealtimeSession* session,
                         const json& event) {
    if (!session->ready) {
      throw ProtocolError("input_text requires session.update first");
    }
    if (!event.contains("text") || !event["text"].is_string() ||
        event["text"].get_ref<const std::string&>().empty()) {
      throw ProtocolError("input_text requires a non-empty text string");
    }
    const std::string text = event["text"].get<std::string>();
    session->segment_id += 1;
    if (handle_sky_live_user_input(wsi, session, text)) {
      return;
    }
    session->pending_safety_check_id.clear();
    session->pending_safety_response_id.clear();
    session->pending_safety_commands.clear();
    std::string user_prompt = text;
    if (session->computer_use && !session->sky.session_notes.empty()) {
      std::string notes_block =
          "[Earlier session notes (preserved across 16K rolling visual KV compactions):\n";
      // Always prioritize [DONE] task-completion milestones first so 1,000+ step
      // runs never lose earlier act outcomes, then append recent mid-task notes.
      for (const auto& n : session->sky.session_notes) {
        if (n.rfind("[DONE] ", 0) != 0) continue;
        if (notes_block.size() + n.size() + 4 > 4000) break;
        notes_block += "- " + n + "\n";
      }
      for (const auto& n : session->sky.session_notes) {
        if (n.rfind("[DONE] ", 0) == 0) continue;
        if (notes_block.size() + n.size() + 4 > 4000) break;
        notes_block += "- " + n + "\n";
      }
      notes_block += "]\n";
      user_prompt = notes_block + text;
    }
    start_response(wsi, session, user_prompt);
  }

  static bool sky_needs_compact_thinking(const RealtimeSession* session,
                                         const std::string& tool_name) {
    if (!session->computer_use) return false;
    // Only auto-upgrade when client defaulted to `none` (fast reflex mode);
    // explicit `low`/`medium`/`high` caller settings are preserved verbatim.
    if (serve_detail::lower_ascii(session->reasoning_effort) != "none") {
      return false;
    }
    const bool stuck_or_draw_repeat =
        session->sky.consecutive_repeat_batches >= 1 &&
        (!session->sky.last_batch_screen_changed ||
         session->sky.last_batch_draw_or_clear ||
         session->sky.last_batch_is_zoom_hotkey);
    const bool board_valid_move =
        session->computer_skill_profile == "board" &&
        session->sky.last_batch_screen_changed;
    const bool animated_game_profile =
        session->computer_skill_profile == "rts" ||
        session->computer_skill_profile == "reflex";
    // Wave 168: Only animated game profiles (rts/reflex) need the tight 3-click
    // repeat guard; desktop/workspace UIs legitimately click pagination/Next
    // buttons at the same (x,y) while the screen genuinely advances!
    const int same_action_limit =
        animated_game_profile ? (session->computer_async_tools ? 3 : 5) : 6;
    const bool animation_masked_repeat =
        !board_valid_move &&
        (session->sky.consecutive_same_action_streak >= same_action_limit ||
         session->sky.consecutive_pingpong_streak >= 6 ||
         session->sky.consecutive_short_cycle_streak >= 6) &&
        !session->sky.last_batch_is_scroll;
    // Desktop focus/dropdown clicks often cause small/zero pixel diffs for 1
    // turn before typing/selecting; require 2 consecutive zero-change turns in
    // workspace/general async mode to eliminate false >1000ms p99 spikes.
    const int no_change_think_limit =
        (!animated_game_profile && session->computer_async_tools) ? 2 : 1;
    if (tool_name == "tool_error" ||
        session->sky.last_async_had_error ||
        session->sky.consecutive_no_change_batches >= no_change_think_limit ||
        stuck_or_draw_repeat ||
        animation_masked_repeat ||
        session->sky.last_batch_hit_excalidraw_panel) {
      return true;
    }
    if (!session->sky.task_active) return false;
    const std::string g_low = serve_detail::lower_ascii(session->sky.goal);
    const std::string t_low =
        serve_detail::lower_ascii(session->screen_ctx.window_title);
    if (t_low.find("excalidraw") != std::string::npos) return true;
    static const char* kDrawHints[] = {
        "画", "绘", "草图", "流程图", "傅里叶", "唐老鸭", "简笔画",
        "draw", "sketch", "paint", "diagram", "flowchart", "fourier", "canvas"};
    for (const char* kw : kDrawHints) {
      if (session->sky.goal.find(kw) != std::string::npos ||
          g_low.find(kw) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  std::string emit_sky_commands(
      lws* wsi, RealtimeSession* session, const std::string& response_id,
      const std::vector<serve_detail::SkyCommand>& cmds, int lane = -1,
      uint64_t interleave_seq = 0, uint64_t shared_kv_epoch = 0) {
    const int64_t now_ms = epoch_millis();
    // Wave 157: Expire any overdue leases first and notify client cleanly.
    auto expired_ids = session->sky.expire_stale_actions(now_ms);
    if (!expired_ids.empty()) {
      session->next_action_epoch += 1;
      send(wsi, session,
           {{"type", "computer.action.cancel"},
            {"mode", "expired"},
            {"batch_ids", expired_ids},
            {"channel", "all"},
            {"reason", "lease_expired"},
            {"action_epoch", session->next_action_epoch}});
    }
    // Wave 157: Handle model-triggered explicit `cancel_action` verbs first,
    // allowing single-turn Cancel + Re-Execute when paired with new commands!
    std::vector<serve_detail::SkyCommand> exec_cmds;
    exec_cmds.reserve(cmds.size());
    for (const auto& c : cmds) {
      if (c.kind == serve_detail::SkyCommandKind::kCancelAction) {
        const std::string target_id = c.text;
        const std::string target_ch =
            c.shape.empty() ? (target_id.empty() ? "motor" : "") : c.shape;
        const std::string reason =
            c.label.empty() ? "model_cancelled" : c.label;
        auto cancelled_ids = session->sky.cancel_or_preempt_actions(
            target_id, target_ch, "canceled", reason, now_ms);
        session->next_action_epoch += 1;
        json cancel_ev = {{"type", "computer.action.cancel"},
                          {"mode", "explicit"},
                          {"batch_ids", cancelled_ids},
                          {"channel", target_ch.empty() ? "batch" : target_ch},
                          {"reason", reason},
                          {"action_epoch", session->next_action_epoch}};
        if (!target_id.empty()) cancel_ev["target_batch_id"] = target_id;
        send(wsi, session, cancel_ev);
        std::cerr << "realtime sky_model_cancel sid=" << session->unified_session
                  << " target=\"" << (target_id.empty() ? target_ch : target_id)
                  << "\" count=" << cancelled_ids.size()
                  << " reason=\"" << reason << "\"\n";
      } else {
        exec_cmds.push_back(c);
      }
    }
    if (exec_cmds.empty()) {
      session->computer_step_count += 1;
      send(wsi, session,
           {{"type", "computer.status"},
            {"phase", "action_cancelled"},
            {"step", session->computer_step_count},
            {"detail", "Model explicitly cancelled obsolete in-flight action(s)."}});
      return "";
    }
    // Wave 164 Orthogonal Channel Split: when `async_tools=true` and a single
    // model turn mixes non-blocking `io` tools (`shell`/`web_search`/`fetch_url`)
    // with desktop `motor`/`control` commands, emit the `io` sub-batch first so
    // background I/O runs non-blockingly and is NEVER killed by motor preemption.
    if (session->computer_async_tools && exec_cmds.size() >= 2) {
      std::vector<serve_detail::SkyCommand> io_cmds;
      std::vector<serve_detail::SkyCommand> non_io_cmds;
      for (const auto& c : exec_cmds) {
        if (serve_detail::sky_command_channel(c.kind) == "io") {
          io_cmds.push_back(c);
        } else {
          non_io_cmds.push_back(c);
        }
      }
      if (!io_cmds.empty() && !non_io_cmds.empty()) {
        (void)emit_sky_commands(wsi, session, response_id, io_cmds, lane,
                                interleave_seq, shared_kv_epoch);
        exec_cmds = std::move(non_io_cmds);
      }
    }
    json arr = json::array();
    bool has_done = false;
    bool has_drag = false;
    bool has_scroll = false;
    bool has_non_scroll = false;
    bool has_select_all = false;
    bool has_delete_key = false;
    bool all_io = true;
    bool all_control = true;
    const bool on_excalidraw =
        serve_detail::lower_ascii(session->screen_ctx.window_title)
            .find("excalidraw") != std::string::npos;
    const int safe_x = std::max(260, session->screen_ctx.width / 6);
    const int safe_y = std::max(165, session->screen_ctx.height / 6);
    bool hit_excalidraw_panel = false;
    std::string sig;
    for (const auto& c : exec_cmds) {
      arr.push_back(serve_detail::sky_command_to_json(c));
      const std::string ch = serve_detail::sky_command_channel(c.kind);
      if (ch != "io") all_io = false;
      if (ch != "control") all_control = false;
      if (c.kind == serve_detail::SkyCommandKind::kDone) has_done = true;
      if (c.kind == serve_detail::SkyCommandKind::kDrag) {
        has_drag = true;
        if (on_excalidraw && (c.x < safe_x || c.y < safe_y)) {
          hit_excalidraw_panel = true;
        }
      }
      if (c.kind == serve_detail::SkyCommandKind::kScroll ||
          c.kind == serve_detail::SkyCommandKind::kWait) {
        has_scroll = true;
      } else {
        has_non_scroll = true;
      }
      if (c.kind == serve_detail::SkyCommandKind::kHotkey &&
          serve_detail::lower_ascii(c.text).find("+a") != std::string::npos) {
        has_select_all = true;
      }
      if (c.kind == serve_detail::SkyCommandKind::kPress) {
        const std::string pk = serve_detail::lower_ascii(c.text);
        if (pk == "delete" || pk == "backspace") has_delete_key = true;
      }
      if (!sig.empty()) sig += "; ";
      sig += c.raw;
    }
    const std::string batch_channel =
        all_io ? "io" : (all_control ? "control" : "motor");
    const bool batch_is_clear = has_select_all && has_delete_key;
    const bool batch_draw_or_clear = has_drag || batch_is_clear;
    const bool batch_is_scroll = has_scroll && !has_non_scroll;
    std::vector<std::string> stroke_fps;
    std::string draw_region;
    if (has_drag) {
      RealtimeSession::SkyAgentLoop::extract_stroke_fingerprints(
          exec_cmds, stroke_fps, draw_region);
    }
    session->sky.record_dispatched_batch(
        sig, has_done, batch_draw_or_clear, batch_is_clear, batch_is_scroll,
        stroke_fps, draw_region, hit_excalidraw_panel);
    if (session->sky.consecutive_repeat_batches >= 1 && !batch_is_scroll) {
      std::cerr << "realtime sky_repeat_hint sid=" << session->unified_session
                << " kind=" << session->sky.last_repeat_kind
                << " count=" << session->sky.consecutive_repeat_batches << "\n";
    }
    session->next_sky_batch_no += 1;
    session->next_action_epoch += 1;
    session->computer_step_count += 1;
    const std::string batch_id =
        "sky-" + std::to_string(session->next_sky_batch_no);
    // Wave 157 Natural Channel Preemption: a fresh `motor` batch automatically
    // supersedes any stale in-flight `motor` batch (orthogonal `io`/`build`
    // tasks stay running concurrently!).
    std::vector<std::string> superseded_ids;
    if (session->computer_async_tools && session->computer_action_preemption &&
        batch_channel == "motor") {
      superseded_ids = session->sky.cancel_or_preempt_actions(
          "", "motor", "preempted", "superseded_by_" + batch_id, now_ms);
      if (!superseded_ids.empty()) {
        send(wsi, session,
             {{"type", "computer.action.cancel"},
              {"mode", "preempt"},
              {"batch_ids", superseded_ids},
              {"channel", "motor"},
              {"superseded_by", batch_id},
              {"reason", "superseded_by_newer_motor_action"},
              {"action_epoch", session->next_action_epoch}});
      }
    }
    const int batch_ttl_ms =
        (batch_channel == "io")
            ? std::max(session->computer_action_ttl_ms, 30000)
            : session->computer_action_ttl_ms;
    std::cerr << "realtime sky_cmds sid=" << session->unified_session
              << " batch=" << batch_id
              << " ch=" << batch_channel
              << " epoch=" << session->next_action_epoch
              << " step=" << session->computer_step_count << "/"
              << session->max_computer_steps
              << " done=" << (has_done ? 1 : 0)
              << " preempted=" << superseded_ids.size()
              << " cmds=\"" << sig << "\"\n";
    json cmd_ev = {{"type", "computer.commands"},
                   {"batch_id", batch_id},
                   {"action_epoch", session->next_action_epoch},
                   {"frame_epoch", session->screen_ctx.frame_seq},
                   {"channel", batch_channel},
                   {"ttl_ms", batch_ttl_ms},
                   {"response_id", response_id},
                   {"segment_id", session->response_segment},
                   {"step", session->computer_step_count},
                   {"max_steps", session->max_computer_steps},
                   {"has_done", has_done},
                   {"commands", arr}};
    if (!superseded_ids.empty()) {
      cmd_ev["supersedes"] = superseded_ids;
    }
    if (lane >= 0) {
      cmd_ev["lane"] = lane;
      cmd_ev["interleave_seq"] = interleave_seq;
      cmd_ev["shared_kv_epoch"] = shared_kv_epoch;
    }
    send(wsi, session, cmd_ev);
    return batch_id;
  }

  // Wave 162 Tier 2: Fan out same-model physical KV pages over Hopper NVLink
  // CUDA IPC from `src_lane` to all idle sibling lanes of the SAME model.
  void trigger_nvlink_kv_sync(RealtimeSession* session, int src_lane) {
    if (session == nullptr || !kv_ipc_sync_.enabled() ||
        session->unified_session.empty()) {
      return;
    }
    const int nlanes = num_vlm_lanes();
    if (nlanes < 2 || src_lane < 0 || src_lane >= nlanes) return;
    KvIpcSyncPool::SyncJob job;
    job.session_base = session->unified_session;
    job.src_lane = src_lane;
    job.src_sid = session->unified_session + ":lane" + std::to_string(src_lane);
    job.budget_tokens = effective_visual_budget_tokens(session);
    job.kv_epoch = session->shared_kv_epoch;
    for (int li = 0; li < nlanes; ++li) {
      if (li == src_lane) continue;
      if (session->dual_lanes[li].active()) continue;
      if (ctrl_for_lane(li) == nullptr) continue;
      job.dst_lanes.push_back(li);
      job.dst_sids.push_back(session->unified_session + ":lane" +
                             std::to_string(li));
    }
    if (!job.dst_lanes.empty()) {
      kv_ipc_sync_.enqueue_sync(std::move(job));
    }
  }

  // Wave 162 Tier 3: Same-Model Speculative Dual-Branch Decode!
  // Branch A (fast reflex `effort=none`) already dispatched `batch_id` onto the
  // desktop. Immediately launch Branch B of the SAME model (`effort=minimal`,
  // 64-tok thinking cap) on an idle sibling lane sharing the exact same hot
  // physical KV prefix. If Branch B confirms -> zero overhead. If Branch B
  // catches a misclick/error -> emit `computer.action.cancel(mode="speculative_rollback")`
  // plus corrective replacement command!
  void launch_same_model_speculative_verifier(
      lws* wsi, RealtimeSession* session, int src_lane,
      const std::string& batch_id, const std::string& cmd_sig,
      const std::string& fast_response_id) {
    (void)wsi;
    if (session == nullptr || unified_ == nullptr ||
        !session->computer_speculative_verify ||
        !interleaved_dual_active(session) || batch_id.empty()) {
      return;
    }
    const int nlanes = num_vlm_lanes();
    int v_lane = -1;
    for (int off = 1; off < nlanes; ++off) {
      const int cand = (src_lane + off) % nlanes;
      if (!session->dual_lanes[cand].active()) {
        v_lane = cand;
        break;
      }
    }
    if (v_lane < 0) return;

    // Sync physical KV prefix from Branch A -> Branch B over NVLink if available.
    if (kv_ipc_sync_.enabled() && ctrl_for_lane(src_lane) != nullptr &&
        ctrl_for_lane(v_lane) != nullptr) {
      KvIpcSyncPool::SyncJob job;
      job.session_base = session->unified_session;
      job.src_lane = src_lane;
      job.src_sid =
          session->unified_session + ":lane" + std::to_string(src_lane);
      job.dst_lanes = {v_lane};
      job.dst_sids = {session->unified_session + ":lane" +
                      std::to_string(v_lane)};
      job.budget_tokens = effective_visual_budget_tokens(session);
      job.kv_epoch = session->shared_kv_epoch;
      kv_ipc_sync_.enqueue_sync(std::move(job));
    }

    const std::string verify_prompt =
        "[SPECULATIVE VERIFY batch=" + batch_id +
        "] Fast branch of the same model just dispatched: " + cmd_sig +
        ". Verify against the current screen and user goal \"" +
        session->sky.goal +
        "\". If accurate and safe, reply OK with no commands. If misclicked, "
        "wrong target, or harmful, immediately emit <sky_cmd>cancel_action " +
        batch_id +
        " reason=\"speculative_mismatch\"</sky_cmd> followed by the corrected "
        "command.";

    Value::Map inputs;
    Value::Array messages;
    Value::Map message;
    message["role"] = Value("user");
    if (!session->latest_screen_image_url.empty()) {
      Value::Array parts;
      Value::Map img_part;
      img_part["type"] = Value("image_url");
      Value::Map img_url;
      img_url["url"] = Value(session->latest_screen_image_url);
      img_part["image_url"] = Value(std::move(img_url));
      parts.push_back(Value(std::move(img_part)));
      Value::Map txt_part;
      txt_part["type"] = Value("text");
      txt_part["text"] = Value(verify_prompt);
      parts.push_back(Value(std::move(txt_part)));
      message["content"] = Value(std::move(parts));
    } else {
      message["content"] = Value(verify_prompt);
    }
    messages.push_back(Value(std::move(message)));
    inputs["messages"] = Value(std::move(messages));
    Value::Array modalities;
    modalities.push_back(Value("text"));
    inputs["output_modalities"] = Value(std::move(modalities));
    inputs["session_id"] = Value(session->unified_session);

    StagePayload payload;
    payload.request.inputs = Value(std::move(inputs));
    payload.request.params["max_new_tokens"] = Value(int64_t{128});
    payload.request.params["reasoning_effort"] = Value("minimal");
    payload.request.params["max_thinking_tokens"] = Value(int64_t{64});
    payload.request.params["visual_session_op"] = Value("query");
    payload.request.params["visual_session_id"] =
        Value(session->unified_session + ":lane" + std::to_string(v_lane));
    payload.request.params["visual_stream_commit"] = Value(int64_t{0});
    payload.request.params["visual_budget_tokens"] =
        Value(static_cast<int64_t>(effective_visual_budget_tokens(session)));
    payload.request.params["visual_frame_meta"] =
        Value(format_screen_meta(session->screen_ctx));
    payload.request.params["visual_system_prompt"] =
        Value(sky_system_prompt(session));
    payload.request.params["visual_tools_json"] = Value(sky_tools_json(session));
    payload.request.params["vlm_lane"] = Value(static_cast<int64_t>(v_lane));
    payload.request.params["speculative_verify"] = Value(true);
    payload.request.params["verify_target_batch_id"] = Value(batch_id);
    payload.request.metadata["request_type"] = Value("chat");

    try {
      auto& vlane = session->dual_lanes[v_lane];
      vlane.reset();
      vlane.request_id = unified_->submit(std::move(payload));
      own_unified_response(vlane.request_id);
      vlane.segment = session->segment_id;
      vlane.interleave_seq = session->interleave_seq_counter;
      vlane.frame_seq = session->screen_ctx.frame_seq;
      vlane.is_speculative_verify = true;
      vlane.verify_target_batch_id = batch_id;
      vlane.verify_target_cmd_sig = cmd_sig;
      vlane.verify_target_response_id = fast_response_id;
      vlane.deadline =
          Clock::now() +
          std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(config_.request_timeout_s));
      std::cerr << "realtime speculative_verify_start src_lane=" << src_lane
                << " verify_lane=" << v_lane << " batch=" << batch_id
                << " request=" << vlane.request_id << "\n";
    } catch (const std::exception& e) {
      std::cerr << "realtime speculative_verify_error: " << e.what() << "\n";
    }
  }

  void handle_computer_results(lws* wsi, RealtimeSession* session,
                               const json& event) {
    if (!session->ready || !session->computer_use) {
      throw ProtocolError(
          "computer.command.results requires session.update with computer_use=true");
    }
    const std::string fresh_img = normalize_image_data_url(event);
    const bool is_zoom_crop = [&]() {
      if (event.value("is_zoom_crop", false)) return true;
      if (event.contains("results") && event["results"].is_array() &&
          !event["results"].empty()) {
        bool all_zoom = true;
        for (const auto& r : event["results"]) {
          if (!r.is_object() ||
              r.value("kind", std::string("")) != "zoom_region") {
            all_zoom = false;
            break;
          }
        }
        if (all_zoom) return true;
      }
      return false;
    }();
    if (!fresh_img.empty()) {
      if (is_zoom_crop) {
        // Attach the vernier loupe crop ONLY to the immediate next turn so
        // `latest_screen_image_url` stays a valid full-screen frame forever!
        session->pending_zoom_image_url = fresh_img;
      } else {
        bool explicit_ts = false;
        if (update_screen_context_from_json(session->screen_ctx, event,
                                            explicit_ts)) {
          apply_frame_timestamp(session, explicit_ts);
          session->latest_screen_image_url = fresh_img;
          session->latest_screen_dirty = true;
        }
      }
    }
    const bool res_aborted = event.value("aborted", false);
    const bool res_has_done = event.value("has_done", false);
    const size_t res_count =
        (event.contains("results") && event["results"].is_array())
            ? event["results"].size()
            : 0;
    std::cerr << "realtime sky_results sid=" << session->unified_session
              << " batch=" << event.value("batch_id", std::string(""))
              << " aborted=" << (res_aborted ? 1 : 0)
              << " done=" << (res_has_done ? 1 : 0)
              << " changed=" << (event.value("screen_changed", true) ? 1 : 0)
              << " count=" << res_count << "\n";
    if (res_aborted || res_has_done) {
      std::string deferred_live;
      if (res_has_done && !session->sky.pending_live_utterances.empty()) {
        deferred_live =
            sky_join_live_utterances(session->sky.pending_live_utterances);
      }
      session->sky.stop_task();
      if (res_has_done) {
        session->sky.has_unclosed_tool_call = false;
        session->sky.stale_batch_discard = false;
      }
      if (!deferred_live.empty()) {
        start_response(wsi, session, deferred_live);
      }
      return;
    }
    // Wave 164: When Mid-Stream Early Action Dispatch fired before EOS and the
    // client already replied (e.g., <1ms async `status="running"` ACK), defer
    // starting the next VLM turn until `kComplete` commits the active turn's
    // KV cache cleanly — preventing `barge_in_response` from aborting EOS!
    if (!interleaved_dual_active(session) &&
        !session->response_request_id.empty() &&
        session->response_early_dispatched &&
        !session->sky.stale_batch_discard) {
      session->pending_early_tool_result = event;
      std::cerr << "realtime sky_results_deferred_until_eos sid="
                << session->unified_session
                << " batch=" << event.value("batch_id", std::string(""))
                << "\n";
      return;
    }
    // Only drop stale results when an explicit stop / physical interrupt /
    // voice stop (or TTS barge-in) set `stale_batch_discard` — NEVER simply
    // because `session->speech_open == true` during non-destructive full-duplex!
    // In Wave 154 dual-engine interleaved mode, allow immediate dispatch onto
    // the idle lane even while the peer lane is still thinking!
    const bool dual_can_overlap =
        interleaved_dual_active(session) && pick_free_dual_lane(session) >= 0;
    if (session->sky.stale_batch_discard ||
        (!dual_can_overlap &&
         session->sky.phase == RealtimeSession::SkyAgentLoop::Phase::kThinking) ||
        session->sky.phase ==
            RealtimeSession::SkyAgentLoop::Phase::kWaitingSafety) {
      std::cerr << "realtime sky_results_dropped_after_barge_in sid="
                << session->unified_session
                << " batch=" << event.value("batch_id", std::string(""))
                << " speech_open=" << (session->speech_open ? 1 : 0)
                << " stale_discard=" << (session->sky.stale_batch_discard ? 1 : 0)
                << "\n";
      return;
    }
    if (session->computer_step_count >= session->max_computer_steps) {
      session->sky.stop_task();
      send(wsi, session,
           {{"type", "computer.step_limit_reached"},
            {"steps", session->computer_step_count},
            {"max_steps", session->max_computer_steps},
            {"goal", session->sky.goal},
            {"completed_steps", session->sky.executed_steps}});
      return;
    }
    // Normal tool results are about to be fed back into KV as `<tool_result>`,
    // closing the outstanding tool call cleanly.
    session->sky.has_unclosed_tool_call = false;
    session->sky.phase = RealtimeSession::SkyAgentLoop::Phase::kThinking;

    auto is_info_tool = [](const std::string& kind) {
      return kind == "web_search" || kind == "fetch_url" || kind == "shell" ||
             kind == "open_url" || kind == "open_app" || kind == "zoom_region";
    };

    // Keep tool-turn context lean (~150 tokens instead of ~3,000):
    //   1. Suppress verbose desktop coordinate `output` strings on `ok==true`
    //      desktop actions; keep `output` ONLY for info-returning tools or errors.
    //   2. Collapse consecutive identical `ok` actions, AND collapse interleaved
    //      desktop-only batches (e.g. `press('7')` + `drag` x 25 repeated 8x)
    //      into per-kind totals when all succeeded with no info outputs.
    //   3. Store at most 4 concise `completed_steps` (e.g. `#4 draw(136):ok`).
    json results_arr = json::array();
    std::string primary_tool = "desktop";
    std::string step_brief;
    size_t total_out_chars = 0;
    size_t total_cmds = 0;
    size_t drag_cmds = 0;
    size_t failed_cmds = 0;
    bool ran_desktop_mutating = false;
    bool all_ok_desktop_only = true;
    std::vector<std::string> kind_order;
    std::unordered_map<std::string, size_t> kind_totals;
    if (event.contains("results") && event["results"].is_array()) {
      const auto& raw_res = event["results"];
      size_t i = 0;
      while (i < raw_res.size()) {
        const auto& r = raw_res[i];
        const std::string kind = r.value("kind", std::string("cmd"));
        const bool ok = r.value("ok", true);
        const bool keep_out = !ok || is_info_tool(kind);
        primary_tool = kind;
        if (!ok || is_info_tool(kind)) all_ok_desktop_only = false;
        if (kind == "click" || kind == "double_click" || kind == "right_click" ||
            kind == "drag" || kind == "type" || kind == "press" ||
            kind == "hotkey" || kind == "scroll") {
          ran_desktop_mutating = true;
        }
        size_t j = i + 1;
        std::string merged_out = keep_out ? r.value("output", std::string("")) : "";
        if (ok) {
          while (j < raw_res.size() &&
                 raw_res[j].value("kind", std::string("")) == kind &&
                 raw_res[j].value("ok", false)) {
            if (keep_out) {
              std::string jo = raw_res[j].value("output", std::string(""));
              if (!jo.empty()) {
                if (!merged_out.empty()) merged_out += "; ";
                merged_out += jo;
              }
            }
            ++j;
          }
        }
        const size_t count = j - i;
        total_cmds += count;
        if (kind == "drag") drag_cmds += count;
        if (!ok) failed_cmds += count;
        if (kind_totals.find(kind) == kind_totals.end()) {
          kind_order.push_back(kind);
        }
        kind_totals[kind] += count;

        json item = {{"tool", kind}, {"ok", ok}};
        if (count > 1) {
          item["count"] = count;
        } else {
          item["index"] = r.value("index", static_cast<int>(i));
        }
        if (!ok) {
          item["error"] = r.value("error", std::string("failed"));
        }
        if (keep_out && !merged_out.empty() && total_out_chars < 2400) {
          const size_t avail = std::min<size_t>(1400, 2400 - total_out_chars);
          utf8_truncate_safe(merged_out, avail);
          total_out_chars += merged_out.size();
          item["output"] = merged_out;
        }
        if (!step_brief.empty()) step_brief += "; ";
        step_brief += kind;
        if (count > 1) step_brief += "x" + std::to_string(count);
        step_brief += (ok ? ":ok" : ":err");
        results_arr.push_back(std::move(item));
        i = j;
      }
    }
    if (all_ok_desktop_only && results_arr.size() > 4) {
      json compact = json::array();
      for (const std::string& k : kind_order) {
        compact.push_back(json{{"tool", k}, {"ok", true}, {"count", kind_totals[k]}});
      }
      results_arr = std::move(compact);
    }
    const std::string batch_id = event.value("batch_id", std::string(""));
    const std::string event_status =
        serve_detail::lower_ascii(event.value("status", std::string("")));
    bool is_async_running =
        (event_status == "running" || event_status == "pending" ||
         event_status == "queued" || event.value("async_pending", false));
    if (!is_async_running && event.contains("results") &&
        event["results"].is_array()) {
      for (const auto& r : event["results"]) {
        if (!r.is_object()) continue;
        const std::string rs =
            serve_detail::lower_ascii(r.value("status", std::string("")));
        if (rs == "running" || rs == "pending" || rs == "queued") {
          is_async_running = true;
          break;
        }
      }
    }
    if (total_cmds > 0) {
      std::string compact_step;
      if (drag_cmds > 0 && failed_cmds == 0) {
        compact_step = "#" + std::to_string(session->computer_step_count) +
                       " draw(" + std::to_string(total_cmds) + "):ok";
      } else if (results_arr.size() > 3 || step_brief.size() > 64) {
        compact_step = "#" + std::to_string(session->computer_step_count) +
                       " " + primary_tool + "(" + std::to_string(total_cmds) +
                       "):" +
                       (is_async_running ? "running"
                                         : (failed_cmds == 0 ? "ok" : "err"));
      } else {
        compact_step =
            "#" + std::to_string(session->computer_step_count) + " " +
            step_brief + (is_async_running ? "(running)" : "");
      }
      session->sky.push_executed_step(std::move(compact_step));
    }
    if (is_async_running) {
      RealtimeSession::SkyAgentLoop::AsyncToolRecord rec;
      rec.batch_id = batch_id.empty()
                         ? ("step-" + std::to_string(session->computer_step_count))
                         : batch_id;
      rec.kind = primary_tool;
      const std::string ev_ch =
          serve_detail::lower_ascii(event.value("channel", std::string("")));
      if (ev_ch == "motor" || ev_ch == "io" || ev_ch == "build" ||
          ev_ch == "control") {
        rec.channel = ev_ch;
      } else if (primary_tool == "web_search" || primary_tool == "fetch_url" ||
                 primary_tool == "shell") {
        rec.channel = "io";
      } else {
        rec.channel = "motor";
      }
      rec.summary = event.value("summary", step_brief);
      rec.step = session->computer_step_count;
      rec.action_epoch = session->next_action_epoch;
      rec.frame_epoch = session->screen_ctx.frame_seq;
      rec.ttl_ms = event.value(
          "ttl_ms",
          (rec.channel == "io")
              ? std::max(session->computer_action_ttl_ms, 30000)
              : session->computer_action_ttl_ms);
      rec.ok = true;
      rec.ts_ms = epoch_millis();
      session->sky.track_async_in_flight(std::move(rec));
    }
    const bool has_visual_diff =
        !is_async_running && event.contains("screen_changed") &&
        event["screen_changed"].is_boolean();
    const bool screen_changed =
        has_visual_diff ? event["screen_changed"].get<bool>() : true;
    session->sky.last_batch_screen_changed = screen_changed;
    if (is_async_running) {
      session->sky.consecutive_no_change_batches = 0;
      session->sky.repeat_batch_warning_pending = false;
    } else if (has_visual_diff && ran_desktop_mutating && !screen_changed) {
      session->sky.consecutive_no_change_batches += 1;
    } else if (screen_changed) {
      session->sky.consecutive_no_change_batches = 0;
      // Genuine visual progress on Period-1 non-drawing navigation (e.g.
      // scrolling a long page or clicking Next 35x) is NOT a stuck loop;
      // identical draw/clear batches, A->B->A->B alternating cycles, and
      // repeated zoom hotkeys MUST NOT reset the repeat counter even when
      // pixels change!
      if (!session->sky.last_batch_draw_or_clear &&
          !session->sky.last_batch_was_alternating_cycle &&
          !session->sky.last_batch_is_zoom_hotkey) {
        session->sky.consecutive_repeat_batches = 0;
        session->sky.repeat_batch_warning_pending = false;
      }
    }
    const int64_t now_ms = epoch_millis();
    auto expired_on_res = session->sky.expire_stale_actions(now_ms);
    if (!expired_on_res.empty()) {
      session->next_action_epoch += 1;
      send(wsi, session,
           {{"type", "computer.action.cancel"},
            {"mode", "expired"},
            {"batch_ids", expired_on_res},
            {"channel", "all"},
            {"reason", "lease_expired"},
            {"action_epoch", session->next_action_epoch}});
    }
    bool completed_async_has_error = false;
    bool completed_async_has_invalidated = false;
    json completed_async_arr = json::array();
    json invalidated_async_arr = json::array();
    if (event_status == "invalidated" || event_status == "expired") {
      completed_async_has_invalidated = true;
      invalidated_async_arr.push_back(
          {{"batch_id", batch_id},
           {"tool", primary_tool},
           {"status", event_status},
           {"reason", event.value("invalidation_reason",
                                  event.value("error", std::string("precondition_failed")))}});
    }
    while (!session->sky.async_completed.empty()) {
      auto done_rec = std::move(session->sky.async_completed.front());
      session->sky.async_completed.pop_front();
      const bool is_inv = (done_rec.terminal_status == "invalidated" ||
                           done_rec.terminal_status == "expired");
      const bool is_clean_cancel =
          (done_rec.terminal_status == "preempted" ||
           done_rec.terminal_status == "canceled");
      if (is_inv) {
        completed_async_has_invalidated = true;
        invalidated_async_arr.push_back(
            {{"batch_id", done_rec.batch_id},
             {"tool", done_rec.kind},
             {"status", done_rec.terminal_status},
             {"reason", done_rec.error.empty() ? done_rec.terminal_status
                                               : done_rec.error}});
      }
      if (!done_rec.ok && !is_clean_cancel) completed_async_has_error = true;
      json cj = {{"batch_id", done_rec.batch_id},
                 {"tool", done_rec.kind},
                 {"status", done_rec.terminal_status},
                 {"ok", done_rec.ok}};
      if (!done_rec.summary.empty()) cj["summary"] = done_rec.summary;
      if (!done_rec.output.empty()) cj["output"] = done_rec.output;
      if (!done_rec.error.empty() && (!done_rec.ok || is_clean_cancel || is_inv)) {
        cj["error"] = done_rec.error;
      }
      completed_async_arr.push_back(std::move(cj));
    }
    session->sky.last_async_had_error = completed_async_has_error;
    session->sky.last_async_had_invalidated = completed_async_has_invalidated;
    json in_flight_arr = json::array();
    for (const auto& infl : session->sky.async_in_flight) {
      json ij = {{"batch_id", infl.batch_id},
                 {"tool", infl.kind},
                 {"channel", infl.channel},
                 {"status", "running"},
                 {"elapsed_ms", std::max<int64_t>(0, now_ms - infl.ts_ms)}};
      if (!infl.summary.empty()) ij["summary"] = infl.summary;
      in_flight_arr.push_back(std::move(ij));
    }
    const bool ultra_fast_reflex =
        session->computer_single_token_action ||
        (session->computer_compact_action_tags &&
         (session->computer_skill_profile == "board" ||
          session->computer_skill_profile == "reflex"));
    const bool lean_async_obs =
        (session->computer_async_tools || ultra_fast_reflex) &&
        failed_cmds == 0 && !completed_async_has_error &&
        !completed_async_has_invalidated &&
        session->sky.pending_live_utterances.empty() &&
        (ultra_fast_reflex ||
         !(has_visual_diff && ran_desktop_mutating && !screen_changed)) &&
        primary_tool != "zoom_region";
    json obs = {
        {"batch_id", batch_id},
        {"step", session->computer_step_count},
        {"results", std::move(results_arr)},
        {"screen", format_screen_meta(session->screen_ctx)},
    };
    if (is_async_running) {
      obs["status"] = "running";
      if (completed_async_arr.empty() && !ultra_fast_reflex) {
        obs["async_hint"] =
            "The in_flight_tools above are ALREADY running asynchronously in "
            "the background — do NOT re-invoke the same tool/query! Either "
            "issue an independent desktop action in parallel now, or reply "
            "briefly in one sentence that you are waiting for the background "
            "result.";
      }
    }
    if (!in_flight_arr.empty()) {
      obs["in_flight_tools"] = std::move(in_flight_arr);
    }
    if (!completed_async_arr.empty()) {
      obs["completed_async_tools"] = std::move(completed_async_arr);
    }
    if (!invalidated_async_arr.empty()) {
      obs["invalidated_actions"] = std::move(invalidated_async_arr);
    }
    if (completed_async_has_invalidated) {
      obs["invalidated_notice"] =
          "One or more prior actions were INVALIDATED (target died, moved, "
          "blocked, or lease expired — see invalidated_actions). DO NOT repeat "
          "the invalidated click/target; inspect the newest 30 FPS frame and "
          "pivot to a valid live target immediately.";
    }
    if (completed_async_has_error) {
      obs["async_error_notice"] =
          "One or more background async tools FAILED (see "
          "completed_async_tools). Diagnose the error and issue corrective "
          "tool call(s) immediately.";
    }
    if (event.contains("pending_actionable") &&
        event["pending_actionable"].is_array() &&
        !event["pending_actionable"].empty()) {
      json pa = json::array();
      for (const auto& item : event["pending_actionable"]) {
        if (!item.is_string()) continue;
        std::string s = item.get<std::string>();
        if (s.empty()) continue;
        if (s.size() > 240) utf8_truncate_safe(s, 240);
        pa.push_back(std::move(s));
        if (pa.size() >= 4) break;
      }
      if (!pa.empty()) obs["pending_actionable"] = std::move(pa);
    }
    if (!lean_async_obs) {
      obs["max_steps"] = session->max_computer_steps;
      obs["goal"] = session->sky.goal;
    }
    if (has_visual_diff) {
      obs["screen_changed"] = screen_changed;
      if (event.contains("changed_cells") &&
          event["changed_cells"].is_number_integer()) {
        obs["changed_cells"] = event["changed_cells"].get<int64_t>();
      }
      if (event.contains("pixel_diff_mad") &&
          event["pixel_diff_mad"].is_number()) {
        obs["pixel_diff_mad"] = event["pixel_diff_mad"].get<double>();
      }
    }
    if (!lean_async_obs && !session->sky.executed_steps.empty()) {
      obs["completed_steps"] = session->sky.executed_steps;
    }
    if (!session->sky.last_draw_region_summary.empty() && drag_cmds > 0) {
      obs["canvas_drawn"] = session->sky.last_draw_region_summary;
    }
    if (has_visual_diff && ran_desktop_mutating && !screen_changed &&
        !ultra_fast_reflex) {
      std::string vw =
          "WARNING: ZERO visible screen pixels changed after your desktop action! "
          "The click/drag/key did NOT take effect (unfocused window/canvas, wrong "
          "drawing tool, already at scroll boundary, or missed coordinates). NEVER "
          "claim the action succeeded — visually inspect the screenshot, pass "
          "explicit (x,y) to scroll/click or reselect_key='7' on Excalidraw, and "
          "retry differently.";
      if (session->sky.consecutive_no_change_batches >= 2) {
        vw += " Two consecutive actions produced zero pixel change: verify front_app, "
              "window_title, scroll position, and exact ruler/AX coordinates before acting.";
      }
      obs["visual_warning"] = std::move(vw);
      send(wsi, session,
           {{"type", "computer.status"},
            {"phase", "no_pixel_change"},
            {"step", session->computer_step_count},
            {"detail", "操作未引起屏幕像素变化，正在自动校准焦点/工具重试…"}});
    }
    // Keep DSpark greedy 550-615 tok/s on normal & progressing reflex turns;
    // gently raise exploration temperature (with kernel min_p=0.05) only when
    // actually stalled (zero pixel change) or repeating identical draw/zoom
    // loops — NEVER throttling progressing 1x reflex actions like games/grids!
    const bool progressing_reflex =
        screen_changed && !session->sky.last_batch_draw_or_clear &&
        !session->sky.last_batch_is_zoom_hotkey;
    const bool board_valid_move =
        session->computer_skill_profile == "board" && screen_changed;
    const bool animated_game_profile =
        session->computer_skill_profile == "rts" ||
        session->computer_skill_profile == "reflex";
    const int same_action_limit =
        animated_game_profile ? (session->computer_async_tools ? 3 : 5) : 6;
    const bool animation_masked_repeat =
        !board_valid_move &&
        (session->sky.consecutive_same_action_streak >= same_action_limit ||
         session->sky.consecutive_pingpong_streak >= 6 ||
         session->sky.consecutive_short_cycle_streak >= 6) &&
        !session->sky.last_batch_is_scroll;
    const bool need_temp_explore =
        (ultra_fast_reflex && has_visual_diff && ran_desktop_mutating &&
         !screen_changed) ||
        (session->sky.consecutive_repeat_batches >= 2 &&
         !session->sky.last_batch_is_scroll && !progressing_reflex) ||
        animation_masked_repeat ||
        (session->sky.consecutive_no_change_batches >= 2);
    std::string advisory_hint;
    if (session->sky.last_batch_hit_excalidraw_panel) {
      const int safe_x = std::max(260, session->screen_ctx.width / 6);
      const int safe_y = std::max(165, session->screen_ctx.height / 6);
      advisory_hint +=
          "DIAGNOSTIC: One or more drags started inside Excalidraw's floating LEFT "
          "Properties panel (x<" + std::to_string(safe_x) + ") or TOP toolbar (y<" +
          std::to_string(safe_y) + "), which swallows mouse-downs. Inspect the "
          "updated screenshot — if any box/stroke did not appear, shift it into the "
          "open canvas (x>=" + std::to_string(safe_x) + ", y>=" +
          std::to_string(safe_y) + ")! ";
    }
    if (session->sky.repeat_batch_warning_pending) {
      session->sky.repeat_batch_warning_pending = false;
      if (session->sky.consecutive_repeat_batches >= 1 && !progressing_reflex) {
        advisory_hint +=
            "ADVISORY (non-blocking): You have executed a similar/repeated batch "
            "(" + (session->sky.last_repeat_kind.empty()
                       ? std::string("repeated_action")
                       : session->sky.last_repeat_kind) +
            ", count=" + std::to_string(session->sky.consecutive_repeat_batches) +
            "). Repeating is completely allowed if it is visibly making real progress "
            "(e.g. scrolling, stepping, or retrying after fixing focus/coordinates). "
            "However, inspect the updated screenshot carefully right now: if you are "
            "drifting off-track or repeating without progress, pivot immediately "
            "(try different coordinates/tool, cmd+z undo, or call finish_task if complete).";
        send(wsi, session,
             {{"type", "computer.status"},
              {"phase", "repeat_hint"},
              {"count", session->sky.consecutive_repeat_batches},
              {"detail", "检测到相似操作，已附带画面诊断提示由模型自主判断是否换方案…"}});
      }
    }
    if (advisory_hint.empty() && animation_masked_repeat) {
      if (session->sky.consecutive_short_cycle_streak >= 6) {
        advisory_hint +=
            "ADVISORY (non-blocking): You repeated the same 3-4 step action loop (" +
            std::to_string(session->sky.consecutive_short_cycle_streak) +
            " turns in a row) while background animation kept pixels changing. "
            "Break the cycle RIGHT NOW: check `pending_actionable` / sidebar READY icons / "
            "live enemies, and execute a completely different target or drag-select move!";
      } else if (session->sky.consecutive_pingpong_streak >= 6) {
        advisory_hint +=
            "ADVISORY (non-blocking): You alternated back and forth between the same two actions " +
            std::to_string(session->sky.consecutive_pingpong_streak) +
            " turns in a row while background animation kept screen pixels changing. "
            "Inspect the latest screenshot carefully right now: verify whether your target/building/unit "
            "is still there or already destroyed/blocked, and pivot to a genuinely new tactic immediately.";
      } else {
        advisory_hint +=
            "ADVISORY (non-blocking): You repeated the exact same action " +
            std::to_string(session->sky.consecutive_same_action_streak) +
            " turns in a row while background animation kept screen pixels changing. "
            "Inspect the latest screenshot carefully right now: check whether your "
            "controlled object/paddle/cursor is actually moving toward the target or "
            "pinned at an edge, and pivot direction or tool immediately if needed.";
      }
    }
    if (!advisory_hint.empty()) {
      obs["hint"] = advisory_hint;
      obs["warning"] = advisory_hint;
    }
    // Periodic ultra-long-horizon goal re-anchor (every 20 steps, 0 tokens on
    // 19/20 steps): prevents the overarching mission from scrolling past the
    // 16K rolling KV dialogue pin cap on 100-1000 step marathons.
    if (session->computer_step_count > 0 &&
        (session->computer_step_count % 20) == 0 &&
        !session->sky.goal.empty()) {
      std::string g_clip = session->sky.goal;
      utf8_truncate_safe(g_clip, 260);
      obs["active_goal"] = std::move(g_clip);
    }
    std::string live_msg;
    if (!session->sky.pending_live_utterances.empty()) {
      live_msg = sky_join_live_utterances(session->sky.pending_live_utterances);
      session->sky.pending_live_utterances.clear();
    }
    if (!live_msg.empty()) {
      const std::string lm_low = serve_detail::lower_ascii(live_msg);
      const bool live_pivots_task =
          live_msg.find("不要") != std::string::npos ||
          live_msg.find("别") != std::string::npos ||
          live_msg.find("停止") != std::string::npos ||
          live_msg.find("算了") != std::string::npos ||
          live_msg.find("不玩了") != std::string::npos ||
          live_msg.find("不登录") != std::string::npos ||
          live_msg.find("换") != std::string::npos ||
          live_msg.find("再打开") != std::string::npos ||
          live_msg.find("打开") != std::string::npos ||
          live_msg.find("搞个") != std::string::npos ||
          live_msg.find("关掉") != std::string::npos ||
          live_msg.find("退出") != std::string::npos ||
          live_msg.find("切回") != std::string::npos ||
          live_msg.find("清空") != std::string::npos ||
          live_msg.find("重新") != std::string::npos ||
          live_msg.find("重画") != std::string::npos ||
          live_msg.find("改") != std::string::npos ||
          lm_low.find("clear") != std::string::npos ||
          lm_low.find("instead") != std::string::npos ||
          lm_low.find("switch to") != std::string::npos ||
          lm_low.find("open ") != std::string::npos ||
          lm_low.find("draw ") != std::string::npos;
      if (live_pivots_task) {
        session->sky.canvas_clear_count = 0;
        session->sky.drawn_stroke_sigs.clear();
        session->sky.reset_batch_guards();
        session->sky.executed_steps.clear();
      }
      const bool live_is_question =
          live_msg.find("什么") != std::string::npos ||
          live_msg.find("啥") != std::string::npos ||
          live_msg.find("干嘛") != std::string::npos ||
          live_msg.find("干什么") != std::string::npos ||
          live_msg.find("为什么") != std::string::npos ||
          live_msg.find("在哪") != std::string::npos ||
          live_msg.find("吗") != std::string::npos ||
          live_msg.find("？") != std::string::npos ||
          live_msg.find('?') != std::string::npos ||
          lm_low.find("what") != std::string::npos ||
          lm_low.find("why") != std::string::npos ||
          lm_low.find("how") != std::string::npos;
      if (session->sky.goal.empty() || live_pivots_task) {
        // Replace stale abandoned goals cleanly on explicit task pivots so
        // periodic step%20 active_goal re-anchors NEVER drag Sky back to an
        // old game/app from 10 minutes ago!
        std::string fresh_goal = live_msg;
        utf8_truncate_safe(fresh_goal, 400);
        session->sky.goal = std::move(fresh_goal);
      } else if (session->sky.goal.find(live_msg) == std::string::npos) {
        std::string merged_goal = session->sky.goal + "；" + live_msg;
        utf8_truncate_safe(merged_goal, 400);
        session->sky.goal = std::move(merged_goal);
      }
      obs["goal"] = session->sky.goal;
      obs["live_user_message"] = live_msg;
      session->sky.last_live_user_message = live_msg;
      obs["next_instruction"] =
          live_is_question
              ? ("The user just asked you live while executing: '" + live_msg +
                 "'. FIRST output ONE concise visible reply sentence directly "
                 "answering their question BEFORE invoking your next tool call "
                 "(do NOT stay silent!), then continue or adjust your actions.")
              : (live_pivots_task
                     ? ("USER TASK PIVOT: Abandon the previous task immediately "
                        "and switch exclusively to the user's new instruction: '" +
                        live_msg +
                        "'. Do NOT resume or return to the old task. Act on the "
                        "new instruction right now (or call finish_task if the "
                        "user simply wants to stop/leave it as-is).")
                     : ("The user just spoke/sent live input while you were "
                        "executing: '" +
                        live_msg +
                        "'. Seamlessly incorporate their request in your VERY "
                        "NEXT tool call!"));
    } else if (primary_tool == "zoom_region" && failed_cmds == 0) {
      obs["next_instruction"] =
          "The latest frame is your MAGNIFIED vernier zoom crop with exact 1px/5px/10px "
          "full-screen coordinate rulers! Read the exact full-screen (x,y) straight off the "
          "numbered ticks (sub-1px accuracy) and execute your precise click/drag/fill_fields "
          "immediately (or call zoom_region with smaller radius=28 if you need 20x micro-zoom).";
    } else if (!lean_async_obs) {
      obs["next_instruction"] =
          (has_visual_diff && ran_desktop_mutating && !screen_changed)
              ? "Screen pixels did NOT change! Do NOT call finish_task claiming success; "
                "diagnose why the action had no effect and invoke corrective tool(s) now."
              : "Observe the updated screenshot and tool outputs above. Invoke the next "
                "tool(s) immediately to advance the goal, or call finish_task(summary) "
                "only when the goal is visibly complete.";
    }
    // Only collapse observations down to ultra-minimal `{"s":N,"chg":1}` in
    // explicit reflex/compact benchmark modes (`compact_action_tags`,
    // `single_token_action`, `board`, `reflex`) — NEVER strip `results` /
    // `screen` in interactive desktop `workspace`/`general` sessions just
    // because `fuse_frame_query` (single-pass ViT fusion) is enabled!
    if ((lean_async_obs && advisory_hint.empty() && !obs.contains("active_goal") &&
         (session->computer_compact_action_tags ||
          session->computer_single_token_action)) ||
        (ultra_fast_reflex && lean_async_obs)) {
      json ultra = {{"s", session->computer_step_count},
                    {"chg", screen_changed ? 1 : 0}};
      if (!screen_changed) ultra["blk"] = 1;
      if (is_async_running) ultra["st"] = "run";
      if (obs.contains("in_flight_tools")) {
        ultra["infl"] = std::move(obs["in_flight_tools"]);
      }
      if (obs.contains("completed_async_tools")) {
        ultra["done"] = std::move(obs["completed_async_tools"]);
      }
      if (obs.contains("pending_actionable")) {
        ultra["pa"] = std::move(obs["pending_actionable"]);
      }
      obs = std::move(ultra);
    }
    const double eff_temp =
        need_temp_explore ? (session->computer_single_token_action ? 0.55 : 0.35)
                          : 0.0;
    start_response(wsi, session, json_dump_safe(obs), /*role_override=*/"tool",
                   primary_tool,
                   /*temperature_override=*/eff_temp);
  }

  // Shared helper for Wave 152 async wakeups (`computer.async.result`,
  // `computer.async.cancel`, or `input_screen_frame` with `trigger_turn=true`).
  void trigger_async_observation_turn(lws* wsi, RealtimeSession* session,
                                      const std::string& tool_name) {
    const int64_t now_ms = epoch_millis();
    bool completed_async_has_error = false;
    json done_arr = json::array();
    while (!session->sky.async_completed.empty()) {
      auto done_rec = std::move(session->sky.async_completed.front());
      session->sky.async_completed.pop_front();
      const bool is_real_error =
          (!done_rec.ok && done_rec.terminal_status != "preempted" &&
           done_rec.terminal_status != "canceled");
      if (is_real_error) completed_async_has_error = true;
      json cj = {{"batch_id", done_rec.batch_id},
                 {"tool", done_rec.kind},
                 {"ok", done_rec.ok}};
      if (!done_rec.terminal_status.empty()) cj["status"] = done_rec.terminal_status;
      if (!done_rec.summary.empty()) cj["summary"] = done_rec.summary;
      if (!done_rec.output.empty()) cj["output"] = done_rec.output;
      if (!done_rec.error.empty()) cj["error"] = done_rec.error;
      done_arr.push_back(std::move(cj));
    }
    session->sky.last_async_had_error = completed_async_has_error;
    const bool ultra_lean_tick =
        (session->computer_fuse_frame_query ||
         session->computer_compact_action_tags ||
         session->computer_single_token_action) &&
        !completed_async_has_error &&
        session->sky.pending_live_utterances.empty();
    json obs = ultra_lean_tick
                   ? json{{"s", session->computer_step_count}, {"tick", 1}}
                   : json{{"step", session->computer_step_count},
                          {"screen", format_screen_meta(session->screen_ctx)}};
    if (!done_arr.empty()) {
      obs[ultra_lean_tick ? "done" : "completed_async_tools"] =
          std::move(done_arr);
    }
    if (!session->sky.async_in_flight.empty()) {
      json infl_arr = json::array();
      for (const auto& infl : session->sky.async_in_flight) {
        json ij = {{"batch_id", infl.batch_id},
                   {"tool", infl.kind},
                   {"status", "running"},
                   {"elapsed_ms", std::max<int64_t>(0, now_ms - infl.ts_ms)}};
        if (!infl.summary.empty()) ij["summary"] = infl.summary;
        infl_arr.push_back(std::move(ij));
      }
      obs[ultra_lean_tick ? "infl" : "in_flight_tools"] = std::move(infl_arr);
    }
    if (completed_async_has_error) {
      obs["async_error_notice"] =
          "One or more background async tools FAILED or were cancelled (see "
          "completed_async_tools). Diagnose the error and issue corrective "
          "tool call(s) immediately.";
    }
    if (!session->sky.pending_live_utterances.empty()) {
      const std::string live_msg =
          sky_join_live_utterances(session->sky.pending_live_utterances);
      session->sky.pending_live_utterances.clear();
      obs["live_user_message"] = live_msg;
    }
    session->sky.has_unclosed_tool_call = false;
    start_response(wsi, session, json_dump_safe(obs), /*role_override=*/"tool",
                   tool_name.empty() ? std::string("async") : tool_name,
                   /*temperature_override=*/0.0);
  }

  // Wave 151/152: Non-blocking asynchronous tool completion delivery. Records
  // the completed result without ever interrupting an active generation; the
  // next VLM turn drains `async_completed` automatically (or wakes immediately
  // if `trigger_turn=true` while the loop is idle/waiting).
  void handle_computer_async_result(lws* wsi, RealtimeSession* session,
                                    const json& event) {
    if (!session->ready || !session->computer_use) {
      throw ProtocolError(
          "computer.async.result requires session.update with computer_use=true");
    }
    const std::string fresh_img = normalize_image_data_url(event);
    if (!fresh_img.empty()) {
      bool explicit_ts = false;
      if (update_screen_context_from_json(session->screen_ctx, event,
                                          explicit_ts)) {
        apply_frame_timestamp(session, explicit_ts);
        session->latest_screen_image_url = fresh_img;
        session->latest_screen_dirty = true;
        if (!session->computer_fuse_frame_query && live_visual_ctrl_.enabled()) {
          LiveVisualCtrlClient::FrameJob job;
          job.session_id = session->unified_session;
          job.image_url = fresh_img;
          job.meta = format_screen_meta(session->screen_ctx);
          job.system_prompt = sky_system_prompt(session);
          job.tools_json = sky_tools_json(session);
          job.budget_tokens = effective_visual_budget_tokens(session);
          job.frame_seq = session->screen_ctx.frame_seq;
          job.reasoning_effort = session->reasoning_effort;
          live_visual_ctrl_.enqueue(std::move(job));
          session->visual_memory_active = true;
        }
      }
    }
    const std::string batch_id = event.value("batch_id", std::string(""));
    const std::string kind = event.value("kind", std::string("tool"));
    const std::string term_status =
        serve_detail::lower_ascii(event.value("status", std::string("")));
    const bool ok =
        (term_status == "preempted" || term_status == "canceled")
            ? true
            : ((term_status == "invalidated" || term_status == "expired")
                   ? false
                   : event.value("ok", true));
    const std::string summary = event.value("summary", std::string(""));
    std::string output = event.value("output", std::string(""));
    if (output.size() > 1400) utf8_truncate_safe(output, 1400);
    const std::string error = event.value(
        "invalidation_reason", event.value("error", std::string("")));
    session->sky.complete_async_tool(batch_id, kind, ok, summary,
                                     std::move(output), error, epoch_millis(),
                                     term_status);
    std::cerr << "realtime sky_async_done sid=" << session->unified_session
              << " batch=" << batch_id << " kind=" << kind
              << " ok=" << (ok ? 1 : 0)
              << " in_flight=" << session->sky.async_in_flight.size()
              << " completed_q=" << session->sky.async_completed.size() << "\n";
    send(wsi, session,
         {{"type", "computer.status"},
          {"phase", "async_tool_completed"},
          {"batch_id", batch_id},
          {"kind", kind},
          {"ok", ok},
          {"in_flight_count", session->sky.async_in_flight.size()},
          {"completed_queued", session->sky.async_completed.size()}});
    const bool async_wake_ready =
        interleaved_dual_active(session)
            ? (pick_free_dual_lane(session) >= 0)
            : (session->response_request_id.empty() &&
               (!ok || !session->sky.waiting_tool()));
    if (event.value("trigger_turn", false) &&
        !session->sky.waiting_safety() &&
        !session->sky.stale_batch_discard &&
        session->computer_step_count < session->max_computer_steps) {
      if (async_wake_ready) {
        session->pending_async_wake = false;
        trigger_async_observation_turn(wsi, session, kind);
      } else if (!interleaved_dual_active(session) &&
                 !session->response_request_id.empty()) {
        // Active VLM reply is still streaming: remember to wake immediately on
        // `kComplete` so the completed async tool result is never stranded!
        session->pending_async_wake = true;
      }
    }
  }

  // Wave 152: Cancel a specific in-flight async background tool cleanly.
  void handle_computer_async_cancel(lws* wsi, RealtimeSession* session,
                                    const json& event) {
    if (!session->ready || !session->computer_use) {
      throw ProtocolError(
          "computer.async.cancel requires session.update with computer_use=true");
    }
    const std::string batch_id = event.value("batch_id", std::string(""));
    const std::string reason = event.value("reason", std::string("user_cancelled"));
    const bool cancelled =
        session->sky.cancel_async_tool(batch_id, reason, epoch_millis());
    std::cerr << "realtime sky_async_cancel sid=" << session->unified_session
              << " batch=" << batch_id << " found=" << (cancelled ? 1 : 0)
              << " in_flight=" << session->sky.async_in_flight.size() << "\n";
    send(wsi, session,
         {{"type", "computer.status"},
          {"phase", "async_tool_cancelled"},
          {"batch_id", batch_id},
          {"cancelled", cancelled},
          {"in_flight_count", session->sky.async_in_flight.size()},
          {"completed_queued", session->sky.async_completed.size()}});
    if (cancelled && event.value("trigger_turn", false) &&
        session->response_request_id.empty() &&
        !session->sky.waiting_safety() &&
        !session->sky.stale_batch_discard &&
        session->computer_step_count < session->max_computer_steps) {
      trigger_async_observation_turn(wsi, session, "async_cancel");
    }
  }

  void handle_safety_decision(lws* wsi, RealtimeSession* session,
                              const json& event) {
    if (!session->ready || !session->computer_use) {
      throw ProtocolError(
          "computer.safety.decision requires computer_use=true");
    }
    const std::string check_id = event.value("check_id", std::string(""));
    const std::string decision = event.value("decision", std::string(""));
    if (check_id.empty() || check_id != session->pending_safety_check_id) {
      throw ProtocolError("unknown or expired safety check_id");
    }
    const bool allow = (decision == "allow" || decision == "approved");
    const std::string resp_id = session->pending_safety_response_id;
    auto cmds = std::move(session->pending_safety_commands);
    session->pending_safety_check_id.clear();
    session->pending_safety_response_id.clear();
    session->pending_safety_commands.clear();
    send(wsi, session,
         {{"type", "computer.safety.finished"},
          {"check_id", check_id},
          {"response_id", resp_id},
          {"outcome", allow ? "allowed" : "blocked"}});
    if (allow && !cmds.empty()) {
      emit_sky_commands(wsi, session, resp_id, cmds);
    } else if (!allow) {
      session->sky.stop_task();
      send(wsi, session,
           {{"type", "computer.status"},
            {"phase", "safety_blocked"},
            {"detail", "已按你的决定拦截该敏感操作，任务已安全暂停。"}});
    }
  }

  void handle_computer_interrupt(lws* wsi, RealtimeSession* session,
                                 const json& event) {
    const std::string reason =
        event.value("reason", std::string("user_physical_input"));
    std::cerr << "realtime sky_interrupt sid=" << session->unified_session
              << " reason=\"" << reason << "\"\n";
    if (session->warmup_held) {
      abort_warmup(session, "computer_interrupt");
    }
    session->pending_early_tool_result.reset();
    session->pending_async_wake = false;
    barge_in_response(wsi, session);
    if (!session->request_id.empty()) {
      interrupt_request(session, "computer_interrupt");
    }
    session->speech_open = false;
    session->atd_active_speak_chunks = 0;
    clear_preview(wsi, session);
    session->final_committed = session->audio.size();
    reset_turn(session);
    auto cancelled_all = session->sky.cancel_or_preempt_actions(
        "", "all", "canceled", reason, epoch_millis());
    if (!cancelled_all.empty()) {
      session->next_action_epoch += 1;
      send(wsi, session,
           {{"type", "computer.action.cancel"},
            {"mode", "interrupt"},
            {"batch_ids", cancelled_all},
            {"channel", "all"},
            {"reason", reason},
            {"action_epoch", session->next_action_epoch}});
    }
    session->sky.interrupt();
    session->sky.pending_live_utterances.clear();
    if (!session->pending_safety_check_id.empty()) {
      const std::string cid = session->pending_safety_check_id;
      const std::string rid = session->pending_safety_response_id;
      session->pending_safety_check_id.clear();
      session->pending_safety_response_id.clear();
      session->pending_safety_commands.clear();
      send(wsi, session,
           {{"type", "computer.safety.finished"},
            {"check_id", cid},
            {"response_id", rid},
            {"outcome", "cancelled"}});
    }
    session->computer_step_count = 0;
    send(wsi, session,
         {{"type", "computer.interrupted"},
          {"reason", reason},
          {"segment_id", session->segment_id}});
  }

  // Starts the VLM (-> optional TTS) turn for the transcript, typed prompt, or
  // native tool observation. In Sky computer_use mode without audio_output,
  // runs VLM text+native-tools with zero TTS latency over live 8K visual_shared!
  void start_response(lws* wsi, RealtimeSession* session,
                      const std::string& text,
                      const std::string& role_override = "user",
                      const std::string& tool_name = "",
                      double temperature_override = 0.0,
                      bool is_retry = false) {
    const bool stream_all =
        std::getenv("UMM_STREAM_ALL_MODALITIES") != nullptr &&
        std::string_view(std::getenv("UMM_STREAM_ALL_MODALITIES")) == "1";
    if (unified_ == nullptr ||
        (!session->audio_output && !session->computer_use && !stream_all) ||
        text.empty()) {
      return;
    }
    const bool dual_interleaved = interleaved_dual_active(session);
    int chosen_lane = -1;
    if (dual_interleaved) {
      if (role_override == "user" && !is_retry) {
        barge_in_response(wsi, session);
        chosen_lane = 0;
      } else {
        chosen_lane = pick_free_dual_lane(session);
        if (chosen_lane < 0) {
          // Both physical VLM lanes are already actively generating; skip
          // overlapping dispatch rather than contending or dropping in-flight work.
          return;
        }
      }
      session->dual_lanes[chosen_lane].reset();
    } else {
      barge_in_response(wsi, session);
      if (session->vad) session->vad->reset_reference();
      reset_response_tracking(session);
      session->sky_filter.reset();
    }
    std::string effective_text = text;
    bool close_aborted_tool = false;
    if (session->computer_use) {
      if (role_override == "user" && !is_retry) {
        session->pending_safety_check_id.clear();
        session->pending_safety_response_id.clear();
        session->pending_safety_commands.clear();
        std::string clean_goal = text;
        if (clean_goal.rfind("[Earlier session notes", 0) == 0) {
          const size_t close_pos = clean_goal.find("]\n");
          if (close_pos != std::string::npos) {
            clean_goal = clean_goal.substr(close_pos + 2);
          }
        }
        const bool is_cont = !session->sky.goal.empty() &&
                             sky_is_continuation_utterance(clean_goal);
        if (!is_cont) {
          session->computer_step_count = 0;
        }
        session->sky.begin_user_turn(is_cont ? session->sky.goal : clean_goal,
                                     is_cont);
        const bool is_benchmark_loop_profile =
            (session->computer_skill_profile == "rts" ||
             session->computer_skill_profile == "reflex" ||
             session->computer_skill_profile == "board");
        if (dual_interleaved || is_benchmark_loop_profile) {
          session->sky.task_active = true;
        }
        if (dual_interleaved) {
          for (int li = 0; li < RealtimeSession::kMaxVlmLanes; ++li) {
            session->dual_lane_seeded[li] = false;
          }
          session->dual_lane_seeded[chosen_lane] = true;
        }
        if (is_cont) {
          effective_text =
              "[继续任务] 原目标：「" + session->sky.goal +
              "」。请观察最新画面并直接调用下一步工具推进任务；若目标已完成请调用 finish_task。";
        }
        if (session->sky.has_unclosed_tool_call) {
          close_aborted_tool = true;
          session->sky.has_unclosed_tool_call = false;
        }
      } else {
        session->sky.phase = RealtimeSession::SkyAgentLoop::Phase::kThinking;
      }
      const std::string chosen_sid =
          dual_interleaved
              ? (session->unified_session + ":lane" + std::to_string(chosen_lane))
              : session->unified_session;
      const bool nvlink_synced =
          dual_interleaved && kv_ipc_sync_.enabled() &&
          session->shared_kv_epoch > 0 &&
          kv_ipc_sync_.synced_epoch(chosen_sid) >= session->shared_kv_epoch;
      if (nvlink_synced) {
        session->dual_lane_seeded[chosen_lane] = true;
      } else if (dual_interleaved && role_override == "tool" &&
                 session->shared_kv_epoch > 0 &&
                 !session->last_committed_action_delta.empty()) {
        effective_text = "[kv e=" + std::to_string(session->shared_kv_epoch) +
                         " prev=" + session->last_committed_action_delta +
                         "]\n" + effective_text;
      }
      if (dual_interleaved && !session->dual_lane_seeded[chosen_lane] &&
          !session->sky.goal.empty()) {
        effective_text = session->sky.goal + "\n" + effective_text;
        session->dual_lane_seeded[chosen_lane] = true;
      }
      session->active_sky_user_text = effective_text;
      session->last_response_role = role_override;
      session->last_response_tool = tool_name;
    }
    Value::Map inputs;
    Value::Array messages;
    if (!session->computer_use && !config_.realtime_system_prompt.empty()) {
      Value::Map sys;
      sys["role"] = Value("system");
      sys["content"] = Value(config_.realtime_system_prompt);
      messages.push_back(Value(std::move(sys)));
    }
    if (session->computer_use && !session->sky_history.empty()) {
      for (const auto& [role, content] : session->sky_history) {
        if (content.empty()) continue;
        Value::Map hmsg;
        hmsg["role"] = Value(role);
        hmsg["content"] = Value(content);
        messages.push_back(Value(std::move(hmsg)));
      }
    }
    Value::Map message;
    message["role"] = Value("user");
    const std::string visual_sid =
        dual_interleaved
            ? (session->unified_session + ":lane" + std::to_string(chosen_lane))
            : session->unified_session;
    LiveVisualCtrlClient* lane_ctrl =
        dual_interleaved ? ctrl_for_lane(chosen_lane) : &live_visual_ctrl_;
    const bool lane_ctrl_enabled =
        lane_ctrl != nullptr && lane_ctrl->enabled();
    const bool lane_needs_frame =
        dual_interleaved && !session->latest_screen_image_url.empty() &&
        session->screen_ctx.frame_seq >
            session->dual_lane_last_frame_seq[chosen_lane];
    const bool has_pending_zoom =
        session->computer_use && !session->pending_zoom_image_url.empty();
    std::string zoom_img_for_turn;
    if (has_pending_zoom) {
      zoom_img_for_turn = std::move(session->pending_zoom_image_url);
      session->pending_zoom_image_url.clear();
    }
    bool attach_screen =
        has_pending_zoom ||
        (session->computer_use &&
         (session->latest_screen_dirty || lane_needs_frame) &&
         !session->latest_screen_image_url.empty());
    bool already_live_ingested = false;
    if (!has_pending_zoom && lane_ctrl_enabled) {
      if (attach_screen) {
        attach_screen = lane_ctrl->prepare_for_query(
            visual_sid, session->screen_ctx.frame_seq);
        if (!attach_screen) {
          session->latest_screen_dirty = false;
          if (dual_interleaved) {
            session->dual_lane_last_frame_seq[chosen_lane] =
                session->screen_ctx.frame_seq;
          }
          already_live_ingested = true;
        }
      } else if (session->computer_use && session->screen_ctx.frame_seq > 0) {
        already_live_ingested = !lane_ctrl->prepare_for_query(
            visual_sid, session->screen_ctx.frame_seq);
      }
    }
    // Always place the freshest full screenshot right at the tail of user turns
    // and repeat-breakout/multi-turn retries when NOT already freshly ingested
    // by `visual_live_append` (avoiding redundant +100ms ViT re-encode spikes!).
    if (!attach_screen && !already_live_ingested && session->computer_use &&
        !session->latest_screen_image_url.empty() &&
        (role_override == "user" ||
         session->sky_turns_since_attached_img >= 2) &&
        (session->last_query_attached_frame_seq != session->screen_ctx.frame_seq ||
         session->sky_turns_since_attached_img >= 1)) {
      if (lane_ctrl_enabled) {
        (void)lane_ctrl->prepare_for_query(
            visual_sid, session->screen_ctx.frame_seq);
      }
      attach_screen = true;
    }
    if (attach_screen) {
      Value::Array parts;
      Value::Map img_part;
      img_part["type"] = Value("image_url");
      Value::Map img_url;
      img_url["url"] = Value(has_pending_zoom ? zoom_img_for_turn
                                              : session->latest_screen_image_url);
      img_part["image_url"] = Value(std::move(img_url));
      parts.push_back(Value(std::move(img_part)));
      Value::Map txt_part;
      txt_part["type"] = Value("text");
      txt_part["text"] = Value(effective_text);
      parts.push_back(Value(std::move(txt_part)));
      message["content"] = Value(std::move(parts));
      if (!has_pending_zoom) {
        session->latest_screen_dirty = false;
        session->last_query_attached_frame_seq = session->screen_ctx.frame_seq;
        session->sky_turns_since_attached_img = 0;
        if (dual_interleaved) {
          session->dual_lane_last_frame_seq[chosen_lane] =
              session->screen_ctx.frame_seq;
        }
        if (lane_ctrl_enabled && session->screen_ctx.frame_seq > 0) {
          lane_ctrl->mark_ingested(visual_sid, session->screen_ctx.frame_seq);
        }
      } else {
        // Keep the persistent full-screen frame marked dirty so the next turn
        // after precision zoom sees the live desktop again if no new frame arrived.
        session->latest_screen_dirty = !session->latest_screen_image_url.empty();
      }
    } else {
      message["content"] = Value(effective_text);
      if (session->computer_use) {
        session->sky_turns_since_attached_img += 1;
      }
    }
    messages.push_back(Value(std::move(message)));
    inputs["messages"] = Value(std::move(messages));
    Value::Array modalities;
    modalities.push_back(Value("text"));
    if (session->audio_output) {
      modalities.push_back(Value("audio"));
      Value::Map audio;
      audio["voice"] = Value(session->voice);
      audio["stream"] = Value(true);
      inputs["audio_options"] = Value(std::move(audio));
    }
    inputs["output_modalities"] = Value(std::move(modalities));
    inputs["session_id"] = Value(session->unified_session);
    if (!session->computer_use && unified_->history_enabled() &&
        !session->unified_session.empty()) {
      inputs["session_history"] = Value(true);
    }
    if (session->playback_ack) inputs["realtime_playback_ack"] = Value(true);
    StagePayload payload;
    payload.request.inputs = Value(std::move(inputs));
    payload.request.params["max_new_tokens"] = Value(session->max_tokens);
    if (temperature_override > 0.0) {
      payload.request.params["temperature"] = Value(temperature_override);
      payload.request.params["top_p"] = Value(0.92);
      payload.request.params["min_p"] = Value(0.05);
      const int64_t retry_seed =
          static_cast<int64_t>(session->sky.nudge_count +
                               session->sky.consecutive_repeat_batches) *
              7919 +
          static_cast<int64_t>(session->computer_step_count) * 131 + 17;
      payload.request.params["seed"] = Value(retry_seed);
    }
    // Reuse the stage's existing reasoning_effort contract (zero new params).
    // "none" keeps routine actions instant (7 ms TTFT, 600 tok/s); complex
    // drawing/recovery turns automatically get a compact 192-token thinking
    // scratchpad (~0.35s) for crisp multi-part geometry & self-correction.
    const bool adaptive_think = !session->computer_single_token_action &&
                                sky_needs_compact_thinking(session, tool_name);
    if (session->computer_single_token_action) {
      payload.request.params["max_new_tokens"] = Value(int64_t{1});
      payload.request.params["reasoning_effort"] = Value("none");
    } else if (adaptive_think) {
      const int64_t think_budget = session->computer_async_tools ? 64 : 192;
      payload.request.params["reasoning_effort"] = Value("minimal");
      payload.request.params["max_thinking_tokens"] = Value(think_budget);
      // Reserve headroom beyond thinking tokens so DSML tool calls never
      // truncate mid-tag when the client configured a tight max_new_tokens!
      payload.request.params["max_new_tokens"] =
          Value(std::max<int64_t>(session->max_tokens, think_budget + 96));
    } else if (!session->reasoning_effort.empty()) {
      payload.request.params["reasoning_effort"] =
          Value(session->reasoning_effort);
    }
    if (session->computer_use && !session->computer_single_token_action &&
        !adaptive_think) {
      if (session->computer_max_thinking_tokens > 0) {
        const int64_t mt =
            static_cast<int64_t>(session->computer_max_thinking_tokens);
        payload.request.params["max_thinking_tokens"] = Value(mt);
        payload.request.params["max_new_tokens"] =
            Value(std::max<int64_t>(session->max_tokens, mt + 128));
      } else if (serve_detail::lower_ascii(session->reasoning_effort) == "low") {
        payload.request.params["max_thinking_tokens"] = Value(int64_t{512});
      }
    }
    if (session->computer_use) {
      payload.request.params["visual_session_op"] = Value("query");
      payload.request.params["visual_session_id"] = Value(visual_sid);
      payload.request.params["visual_stream_commit"] = Value(int64_t{1});
      payload.request.params["stream_thinking"] = Value(int64_t{1});
      if (close_aborted_tool) {
        payload.request.params["visual_close_aborted_tool"] = Value(true);
      }
      if (session->visual_close_aborted_think) {
        payload.request.params["visual_close_aborted_think"] = Value(true);
        session->visual_close_aborted_think = false;
      }
      payload.request.params["visual_budget_tokens"] =
          Value(static_cast<int64_t>(effective_visual_budget_tokens(session)));
      payload.request.params["visual_frame_meta"] = Value(
          session->computer_single_token_action
              ? ("#" + std::to_string(session->screen_ctx.frame_seq))
              : format_screen_meta(session->screen_ctx));
      payload.request.params["visual_system_prompt"] =
          Value(sky_system_prompt(session));
      payload.request.params["visual_tools_json"] =
          Value(sky_tools_json(session));
      if (role_override == "tool" && !tool_name.empty()) {
        payload.request.params["visual_tool_name"] = Value(tool_name);
      }
      if (session->audio_output) {
        payload.request.params["strip_sky_cmd_for_tts"] = Value(true);
      }
      if (dual_interleaved) {
        const uint64_t iseq = ++session->interleave_seq_counter;
        payload.request.params["vlm_lane"] =
            Value(static_cast<int64_t>(chosen_lane));
        payload.request.params["interleave_seq"] =
            Value(static_cast<int64_t>(iseq));
        payload.request.params["shared_kv_epoch"] =
            Value(static_cast<int64_t>(session->shared_kv_epoch));
        const int nlanes = num_vlm_lanes();
        session->next_vlm_lane = (chosen_lane + 1) % nlanes;
        session->dual_lanes[chosen_lane].interleave_seq = iseq;
        session->dual_lanes[chosen_lane].frame_seq =
            session->screen_ctx.frame_seq;
      }
      session->visual_memory_active = true;
    } else if (!session->unified_session.empty() &&
               std::getenv("UMM_STREAM_ALL_MODALITIES") != nullptr &&
               std::string_view(std::getenv("UMM_STREAM_ALL_MODALITIES")) == "1") {
      // Unified all-modality 1M streaming KV for pure voice & text sessions too
      // (zero conversation history re-prefill, automatic L1/L2/L3 KV offload).
      payload.request.params["visual_session_op"] = Value("query");
      payload.request.params["visual_session_id"] =
          Value(session->unified_session);
      payload.request.params["visual_stream_commit"] = Value(int64_t{1});
      payload.request.params["visual_budget_tokens"] = Value(int64_t{1044480});
      if (!config_.realtime_system_prompt.empty()) {
        payload.request.params["visual_system_prompt"] =
            Value(config_.realtime_system_prompt);
      }
      session->visual_memory_active = true;
    }
    payload.request.metadata["request_type"] = Value("chat");
    try {
      if (dual_interleaved) {
        auto& lane = session->dual_lanes[chosen_lane];
        lane.request_id = unified_->submit(std::move(payload));
        own_unified_response(lane.request_id);
        lane.segment = session->segment_id;
        lane.deadline =
            Clock::now() +
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(config_.request_timeout_s));
        std::cerr << "realtime dual_lane_start lane=" << chosen_lane
                  << " seq=" << lane.interleave_seq
                  << " kv_epoch=" << session->shared_kv_epoch
                  << " segment=" << session->segment_id
                  << " request=" << lane.request_id << "\n";
      } else {
        session->response_in_thinking = false;
    session->response_early_dispatched = false;
    session->response_leg_error.clear();
        session->response_request_id = unified_->submit(std::move(payload));
        own_unified_response(session->response_request_id);
        session->response_segment = session->segment_id;
        session->response_deadline =
            Clock::now() +
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(config_.request_timeout_s));
        std::cerr << "realtime response_start segment=" << session->segment_id
                  << " request=" << session->response_request_id << "\n";
      }
    } catch (const std::exception& error) {
      session->response_request_id.clear();
      session->sky.stop_task();
      reset_response_tracking(session);
      std::cerr << "realtime response_start failed: " << error.what() << "\n";
      send(wsi, session,
           {{"type", "response.failed"},
            {"segment_id", session->segment_id},
            {"error", std::string("推理提交失败：") + error.what()}});
    }
  }

  // Arms the W4 early warmup from a stable completed preview. The response is
  // submitted through the normal path (full session history, ACK cursors and
  // lifecycle) but every wire frame is held by send() until commit.
  void maybe_arm_warmup(lws* wsi, RealtimeSession* session,
                        const std::string& preview_text) {
    if (!session->ready || !session->audio_output || session->computer_use ||
        unified_ == nullptr) return;
    if (!session->vad || !session->speech_open) return;
    if (session->warmup_held || !session->response_request_id.empty()) return;
    const serve_detail::EarlyWarmupObservation observation =
        session->warmup_gate.observe_preview(preview_text);
    if (!observation.eligible) return;
    const std::string eligible = observation.normalized;
    std::cerr << "realtime warmup_arm segment=" << session->segment_id
              << " stable=" << observation.stable_count
              << " chars=" << eligible.size() << "\n";
    start_response(wsi, session, eligible);
    if (session->response_request_id.empty()) {
      session->warmup_gate.reset();
      return;
    }
    session->warmup_held = true;
    session->warmup_eligible_text = eligible;
  }

  // Releases the held provisional frames in original order after the final
  // ASR confirmed the command. The response id is already the session's
  // active response, so the client sees one continuous response stream.
  void commit_warmup(lws* wsi, RealtimeSession* session) {
    session->warmup_held = false;
    session->warmup_eligible_text.clear();
    const size_t flushed = session->held_outbound.size();
    for (std::string& frame : session->held_outbound) {
      session->outbound.push_back(std::move(frame));
    }
    session->held_outbound.clear();
    if (flushed != 0) lws_callback_on_writable(wsi);
    std::cerr << "realtime warmup_commit segment=" << session->segment_id
              << " held_frames=" << flushed << "\n";
  }

  // Drops an unconfirmed provisional response without a history write.
  // cancel_and_release_response() cancels the unified record via cancel()
  // (not cancel_realtime_barge_in), so no session turn is recorded.
  void abort_warmup(RealtimeSession* session, const char* reason) {
    session->warmup_held = false;
    session->warmup_eligible_text.clear();
    session->held_outbound.clear();
    session->warmup_gate.reset();
    cancel_and_release_response(session, reason);
  }

  void emit_audio_deltas(lws* wsi, RealtimeSession* session, int64_t segment,
                         std::string_view pcm, int64_t sample_rate,
                         int64_t channels, size_t text_cursor,
                         size_t text_end_cursor) {
    const size_t frame_bytes = static_cast<size_t>(channels) * 2u;
    const size_t max_chunk =
        std::max(frame_bytes,
                 (kMaxRealtimeAudioDeltaPcmBytes / frame_bytes) * frame_bytes);
    for (size_t offset = 0; offset < pcm.size(); offset += max_chunk) {
      const size_t step = std::min(max_chunk, pcm.size() - offset);
      json delta = {{"type", "audio.delta"},
                    {"response_id", session->response_request_id},
                    {"segment_id", segment},
                    {"format", "pcm16"},
                    {"sample_rate", sample_rate},
                    {"channels", channels},
                    {"audio", util::base64_encode(pcm.substr(offset, step))}};
      if (session->playback_ack) {
        delta["text_cursor"] = text_cursor;
        delta["text_end_cursor"] = text_end_cursor;
        session->response_issued_cursors.insert(text_cursor);
      }
      if (send(wsi, session, delta) && session->vad &&
          session->echo_suppression) {
        session->vad->push_reference(pcm.data() + offset, step,
                                     static_cast<int>(sample_rate),
                                     static_cast<int>(channels));
      }
    }
  }

  // Converts queued unified events into WebSocket events. libwebsockets
  // thread only.
  void drain_unified() {
    std::deque<UnifiedEvent> batch;
    {
      std::lock_guard<std::mutex> lock(unified_mu_);
      batch.swap(unified_queue_);
    }
    const auto timeout_span = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config_.request_timeout_s));
    for (size_t batch_index = 0; batch_index < batch.size(); ++batch_index) {
      const UnifiedEvent& event = batch[batch_index];
      const bool terminal = event.kind == UnifiedEvent::Kind::kComplete ||
                            event.kind == UnifiedEvent::Kind::kError ||
                            event.kind == UnifiedEvent::Kind::kCancelled;
      bool matched = false;
      for (lws* wsi : sessions_) {
        auto* session = static_cast<RealtimeSession*>(lws_wsi_user(wsi));
        if (session != nullptr &&
            !session->visual_ingest_request_id.empty() &&
            session->visual_ingest_request_id == event.request_id) {
          matched = true;
          if (terminal) {
            if (event.kind == UnifiedEvent::Kind::kComplete &&
                !session->close_after_write && !event.text.empty()) {
              try {
                json st = json::parse(event.text);
                st["type"] = "screen.memory.updated";
                send(wsi, session, st);
              } catch (...) {
              }
            }
            if (unified_ != nullptr) unified_->release(event.request_id);
            disown_unified_response(event.request_id);
            session->visual_ingest_request_id.clear();
            // If another newer frame arrived while this ingest was running,
            // immediately pipeline the next incremental frame!
            if (!session->close_after_write && session->latest_screen_dirty) {
              submit_background_visual_ingest(session);
            }
          }
          break;
        }
        // Wave 154/155: N-Way Shared-KV Interleaved Async Pool event handler.
        int matched_lane = -1;
        if (session != nullptr) {
          for (int li = 0; li < RealtimeSession::kMaxVlmLanes; ++li) {
            if (session->dual_lanes[li].active() &&
                session->dual_lanes[li].request_id == event.request_id) {
              matched_lane = li;
              break;
            }
          }
        }
        if (matched_lane >= 0) {
          matched = true;
          auto& lane = session->dual_lanes[matched_lane];
          if (session->close_after_write) {
            if (terminal) {
              if (unified_ != nullptr) unified_->release(event.request_id);
              disown_unified_response(event.request_id);
              lane.reset();
            }
            break;
          }
          const int64_t lseg = lane.segment;
          switch (event.kind) {
            case UnifiedEvent::Kind::kVlmThinkingDelta:
              lane.deadline = Clock::now() + timeout_span;
              if (!lane.is_speculative_verify && !event.text.empty()) {
                send(wsi, session,
                     {{"type", "response.thinking.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", lseg},
                      {"lane", matched_lane},
                      {"interleave_seq", lane.interleave_seq},
                      {"delta", event.text},
                      {"text", event.text}});
              }
              break;
            case UnifiedEvent::Kind::kVlmDelta:
              lane.deadline = Clock::now() + timeout_span;
              if (!event.text.empty()) {
                std::string thinking_delta;
                const std::string visible =
                    lane.sky_filter.feed(event.text, &thinking_delta);
                if (!lane.is_speculative_verify) {
                  if (!thinking_delta.empty()) {
                    send(wsi, session,
                         {{"type", "response.thinking.delta"},
                          {"response_id", event.request_id},
                          {"segment_id", lseg},
                          {"lane", matched_lane},
                          {"interleave_seq", lane.interleave_seq},
                          {"delta", thinking_delta},
                          {"text", thinking_delta}});
                  }
                  if (!visible.empty()) {
                    const bool all_ws = std::all_of(
                        visible.begin(), visible.end(),
                        [](unsigned char c) { return std::isspace(c) != 0; });
                    if (!lane.response_text.empty() || !all_ws) {
                      lane.response_text += visible;
                      send(wsi, session,
                           {{"type", "response.text.delta"},
                            {"response_id", event.request_id},
                            {"segment_id", lseg},
                            {"lane", matched_lane},
                            {"interleave_seq", lane.interleave_seq},
                            {"text", visible}});
                    }
                  }
                  // Wave 162 Tier 1A: Dual-Lane Mid-Stream Early Action Dispatch!
                  if (session->computer_early_dispatch &&
                      !lane.early_dispatched &&
                      lane.interleave_seq >=
                          session->last_committed_interleave_seq &&
                      session->pending_safety_check_id.empty()) {
                    auto ready_cmds = lane.sky_filter.drain_new_commands();
                    if (!ready_cmds.empty()) {
                      std::vector<std::string> early_perrs;
                      serve_detail::resolve_sky_command_element_ids(
                          ready_cmds, session->screen_ctx.ax_id_coords,
                          &early_perrs);
                      const bool has_done_early = std::any_of(
                          ready_cmds.begin(), ready_cmds.end(),
                          [](const auto& c) {
                            return c.kind == serve_detail::SkyCommandKind::kDone;
                          });
                      const auto early_verdict =
                          serve_detail::evaluate_sky_batch_safety(
                              ready_cmds, session->screen_ctx,
                              lane.response_text);
                      if (!has_done_early && early_perrs.empty() &&
                          early_verdict.decision !=
                              serve_detail::GuardianDecision::kRequiresApproval) {
                        lane.early_dispatched = true;
                        session->last_committed_interleave_seq =
                            lane.interleave_seq;
                        session->shared_kv_epoch += 1;
                        session->last_committed_action_delta =
                            ready_cmds.front().raw;
                        session->sky.nudge_count = 0;
                        session->sky.retry_count = 0;
                        const std::string bid = emit_sky_commands(
                            wsi, session, event.request_id, ready_cmds,
                            matched_lane, lane.interleave_seq,
                            session->shared_kv_epoch);
                        if (session->computer_speculative_verify &&
                            !bid.empty()) {
                          std::string cmd_sig;
                          for (const auto& c : ready_cmds) {
                            if (!cmd_sig.empty()) cmd_sig += "; ";
                            cmd_sig += c.raw;
                          }
                          launch_same_model_speculative_verifier(
                              wsi, session, matched_lane, bid, cmd_sig,
                              event.request_id);
                        }
                      }
                    }
                  }
                } else if (!visible.empty()) {
                  lane.response_text += visible;
                }
              }
              break;
            case UnifiedEvent::Kind::kComplete: {
              if (lane.is_speculative_verify) {
                // Wave 162 Tier 3: Same-Model Speculative Dual-Branch Verdict!
                std::string vthink;
                if (lane.response_text.empty() &&
                    lane.sky_filter.commands().empty() && !event.text.empty()) {
                  lane.response_text += lane.sky_filter.feed(event.text, &vthink);
                }
                lane.response_text += lane.sky_filter.finish(&vthink);
                auto vcmds = lane.sky_filter.commands();
                std::vector<std::string> vperrs = lane.sky_filter.parse_errors();
                serve_detail::resolve_sky_command_element_ids(
                    vcmds, session->screen_ctx.ax_id_coords, &vperrs);
                std::vector<serve_detail::SkyCommand> replacement_cmds;
                bool explicit_cancel = false;
                for (const auto& c : vcmds) {
                  if (c.kind == serve_detail::SkyCommandKind::kCancelAction) {
                    explicit_cancel = true;
                  } else if (c.kind != serve_detail::SkyCommandKind::kDone) {
                    replacement_cmds.push_back(c);
                  }
                }
                std::string rep_sig;
                for (const auto& c : replacement_cmds) {
                  if (!rep_sig.empty()) rep_sig += "; ";
                  rep_sig += c.raw;
                }
                const bool mismatch =
                    explicit_cancel ||
                    (!replacement_cmds.empty() &&
                     rep_sig != lane.verify_target_cmd_sig);
                const std::string target_bid = lane.verify_target_batch_id;
                if (mismatch) {
                  const int64_t now_ms = epoch_millis();
                  auto cancelled_ids = session->sky.cancel_or_preempt_actions(
                      target_bid, "motor", "speculative_rollback",
                      "same_model_verifier_mismatch", now_ms);
                  if (cancelled_ids.empty() && !target_bid.empty()) {
                    cancelled_ids.push_back(target_bid);
                  }
                  session->next_action_epoch += 1;
                  send(wsi, session,
                       {{"type", "computer.action.cancel"},
                        {"mode", "speculative_rollback"},
                        {"batch_ids", cancelled_ids},
                        {"target_batch_id", target_bid},
                        {"channel", "motor"},
                        {"reason", "same_model_verifier_mismatch"},
                        {"lane", matched_lane},
                        {"action_epoch", session->next_action_epoch}});
                  send(wsi, session,
                       {{"type", "computer.speculative.verified"},
                        {"batch_id", target_bid},
                        {"verdict", "rolled_back"},
                        {"lane", matched_lane},
                        {"replacement_count", replacement_cmds.size()}});
                  std::cerr << "realtime speculative_rollback batch="
                            << target_bid << " verify_lane=" << matched_lane
                            << " replacements=" << replacement_cmds.size()
                            << "\n";
                  if (!replacement_cmds.empty()) {
                    const auto verdict = serve_detail::evaluate_sky_batch_safety(
                        replacement_cmds, session->screen_ctx,
                        lane.response_text);
                    if (verdict.decision ==
                        serve_detail::GuardianDecision::kRequiresApproval) {
                      session->next_sky_batch_no += 1;
                      const std::string check_id =
                          "guard-" + std::to_string(session->next_sky_batch_no);
                      session->pending_safety_check_id = check_id;
                      session->pending_safety_response_id = event.request_id;
                      session->pending_safety_commands = replacement_cmds;
                      session->sky.phase =
                          RealtimeSession::SkyAgentLoop::Phase::kWaitingSafety;
                      json arr = json::array();
                      for (const auto& c : replacement_cmds) {
                        arr.push_back(serve_detail::sky_command_to_json(c));
                      }
                      send(wsi, session,
                           {{"type", "computer.safety.started"},
                            {"check_id", check_id},
                            {"response_id", event.request_id},
                            {"segment_id", lseg},
                            {"lane", matched_lane},
                            {"reason", verdict.reason},
                            {"risky_index", verdict.risky_command_index},
                            {"commands", arr}});
                    } else {
                      session->shared_kv_epoch += 1;
                      session->last_committed_action_delta =
                          replacement_cmds.front().raw;
                      emit_sky_commands(wsi, session, event.request_id,
                                        replacement_cmds, matched_lane,
                                        lane.interleave_seq,
                                        session->shared_kv_epoch);
                    }
                  }
                } else {
                  send(wsi, session,
                       {{"type", "computer.speculative.verified"},
                        {"batch_id", target_bid},
                        {"verdict", "confirmed"},
                        {"lane", matched_lane}});
                }
                if (unified_ != nullptr) unified_->release(event.request_id);
                disown_unified_response(event.request_id);
                lane.reset();
                break;
              }
              std::string thinking_tail;
              if (lane.response_text.empty() &&
                  lane.sky_filter.commands().empty() &&
                  lane.sky_filter.parse_errors().empty() &&
                  lane.sky_filter.thinking().empty() && !event.text.empty()) {
                const std::string visible =
                    lane.sky_filter.feed(event.text, &thinking_tail);
                if (!thinking_tail.empty()) {
                  send(wsi, session,
                       {{"type", "response.thinking.delta"},
                        {"response_id", event.request_id},
                        {"segment_id", lseg},
                        {"lane", matched_lane},
                        {"interleave_seq", lane.interleave_seq},
                        {"delta", thinking_tail},
                        {"text", thinking_tail}});
                  thinking_tail.clear();
                }
                if (!visible.empty()) {
                  lane.response_text += visible;
                  send(wsi, session,
                       {{"type", "response.text.delta"},
                        {"response_id", event.request_id},
                        {"segment_id", lseg},
                        {"lane", matched_lane},
                        {"interleave_seq", lane.interleave_seq},
                        {"text", visible}});
                }
              }
              const std::string tail = lane.sky_filter.finish(&thinking_tail);
              if (!thinking_tail.empty()) {
                send(wsi, session,
                     {{"type", "response.thinking.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", lseg},
                      {"lane", matched_lane},
                      {"interleave_seq", lane.interleave_seq},
                      {"delta", thinking_tail},
                      {"text", thinking_tail}});
              }
              if (!tail.empty()) {
                lane.response_text += tail;
                send(wsi, session,
                     {{"type", "response.text.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", lseg},
                      {"lane", matched_lane},
                      {"interleave_seq", lane.interleave_seq},
                      {"text", tail}});
              }
              auto cmds = lane.sky_filter.commands();
              auto perrs = lane.sky_filter.parse_errors();
              if (cmds.empty() && session->computer_single_token_action) {
                serve_detail::SkyCommand reflex_cmd;
                const std::string& raw_reflex =
                    !lane.response_text.empty() ? lane.response_text
                                                : event.text;
                if (serve_detail::parse_single_token_reflex_command(
                        raw_reflex, reflex_cmd)) {
                  cmds.push_back(std::move(reflex_cmd));
                  perrs.clear();
                }
              }
              serve_detail::resolve_sky_command_element_ids(
                  cmds, session->screen_ctx.ax_id_coords, &perrs);
              const bool superseded =
                  (lane.interleave_seq < session->last_committed_interleave_seq);
              const uint64_t lseq = lane.interleave_seq;
              const bool already_early = lane.early_dispatched;
              std::string dispatched_bid;
              std::string dispatched_sig;
              bool dispatched_has_done = false;
              if (!superseded && !already_early && !cmds.empty()) {
                session->last_committed_interleave_seq = lseq;
                session->shared_kv_epoch += 1;
                session->last_committed_action_delta = cmds.front().raw;
                session->sky.nudge_count = 0;
                session->sky.retry_count = 0;
                const auto verdict = serve_detail::evaluate_sky_batch_safety(
                    cmds, session->screen_ctx, lane.response_text);
                if (verdict.decision ==
                    serve_detail::GuardianDecision::kRequiresApproval) {
                  session->next_sky_batch_no += 1;
                  const std::string check_id =
                      "guard-" + std::to_string(session->next_sky_batch_no);
                  session->pending_safety_check_id = check_id;
                  session->pending_safety_response_id = event.request_id;
                  session->pending_safety_commands = cmds;
                  session->sky.phase =
                      RealtimeSession::SkyAgentLoop::Phase::kWaitingSafety;
                  json arr = json::array();
                  for (const auto& c : cmds) {
                    arr.push_back(serve_detail::sky_command_to_json(c));
                  }
                  send(wsi, session,
                       {{"type", "computer.safety.started"},
                        {"check_id", check_id},
                        {"response_id", event.request_id},
                        {"segment_id", lseg},
                        {"lane", matched_lane},
                        {"reason", verdict.reason},
                        {"risky_index", verdict.risky_command_index},
                        {"commands", arr}});
                } else {
                  for (const auto& c : cmds) {
                    if (c.kind == serve_detail::SkyCommandKind::kDone) {
                      dispatched_has_done = true;
                    }
                    if (!dispatched_sig.empty()) dispatched_sig += "; ";
                    dispatched_sig += c.raw;
                  }
                  dispatched_bid = emit_sky_commands(
                      wsi, session, event.request_id, cmds, matched_lane, lseq,
                      session->shared_kv_epoch);
                }
              }
              send(wsi, session,
                   {{"type", "response.completed"},
                    {"response_id", event.request_id},
                    {"segment_id", lseg},
                    {"lane", matched_lane},
                    {"interleave_seq", lseq},
                    {"shared_kv_epoch", session->shared_kv_epoch},
                    {"superseded", superseded}});
              if (unified_ != nullptr) unified_->release(event.request_id);
              disown_unified_response(event.request_id);
              lane.reset();
              if (!superseded) {
                if (session->computer_speculative_verify &&
                    !dispatched_bid.empty() && !dispatched_has_done) {
                  launch_same_model_speculative_verifier(
                      wsi, session, matched_lane, dispatched_bid,
                      dispatched_sig, event.request_id);
                } else {
                  trigger_nvlink_kv_sync(session, matched_lane);
                }
              }
              break;
            }
            case UnifiedEvent::Kind::kError: {
              const std::string err_text =
                  event.error.empty() ? "VLM lane returned an error"
                                      : event.error;
              if (unified_ != nullptr) unified_->release(event.request_id);
              disown_unified_response(event.request_id);
              lane.reset();
              send(wsi, session,
                   {{"type", "response.failed"},
                    {"response_id", event.request_id},
                    {"segment_id", lseg},
                    {"lane", matched_lane},
                    {"error", err_text}});
              break;
            }
            case UnifiedEvent::Kind::kCancelled:
              if (unified_ != nullptr) unified_->release(event.request_id);
              disown_unified_response(event.request_id);
              lane.reset();
              break;
            default:
              break;
          }
          break;
        }
        if (session == nullptr ||
            session->response_request_id != event.request_id) {
          continue;
        }
        matched = true;
        if (session->close_after_write) {
          if (terminal) {
            if (unified_ != nullptr) unified_->release(event.request_id);
            disown_unified_response(event.request_id);
            session->response_request_id.clear();
            reset_response_tracking(session);
          }
          break;
        }
        // Do not turn slow-reader backpressure into a reset. Keep the exact
        // suffix ordered in unified_queue_ and retry after the socket drains.
        // Completion reserves audio.done + response.completed together.
        size_t required_outbound = terminal ? 2 : 1;
        if (event.kind == UnifiedEvent::Kind::kArtifact &&
            event.artifact_bytes != nullptr) {
          int64_t channels = 1;
          if (event.artifact.is_map()) {
            if (const Value* ch = event.artifact.find("channels");
                ch != nullptr && ch->is_int() && ch->as_int() > 0 &&
                ch->as_int() <= 32) {
              channels = ch->as_int();
            }
          }
          const size_t frame_bytes = static_cast<size_t>(channels) * 2u;
          const size_t max_chunk =
              std::max(frame_bytes,
                       (kMaxRealtimeAudioDeltaPcmBytes / frame_bytes) * frame_bytes);
          size_t payload_bytes = event.artifact_length;
          const std::string_view full_bytes(*event.artifact_bytes);
          if (full_bytes.size() >= 12 && full_bytes.substr(0, 4) == "RIFF" &&
              full_bytes.substr(8, 4) == "WAVE") {
            payload_bytes = full_bytes.size();
          }
          required_outbound = std::max(
              required_outbound,
              payload_bytes == 0 ? size_t{0}
                                 : (payload_bytes + max_chunk - 1) / max_chunk);
        }
        if (required_outbound > kMaxOutboundFrames ||
            session->outbound.size() > kMaxOutboundFrames - required_outbound) {
          // No socket progress means no deadline refresh: a deliberately stalled
          // reader still reaches the unchanged application response deadline.
          // Actual event/socket progress refreshes it in the ordinary paths.
          std::lock_guard<std::mutex> lock(unified_mu_);
          for (size_t index = batch.size(); index-- > batch_index;) {
            unified_queue_.push_front(std::move(batch[index]));
          }
          return;
        }
        const int64_t segment = session->response_segment;
        switch (event.kind) {
          case UnifiedEvent::Kind::kVlmThinkingDelta:
            session->response_deadline = Clock::now() + timeout_span;
            session->response_in_thinking = true;
            if (!event.text.empty()) {
              send(wsi, session,
                   {{"type", "response.thinking.delta"},
                    {"response_id", event.request_id},
                    {"segment_id", segment},
                    {"delta", event.text},
                    {"text", event.text}});
            }
            break;
          case UnifiedEvent::Kind::kVlmDelta:
            session->response_deadline = Clock::now() + timeout_span;
            if (!event.text.empty()) {
              std::string thinking_delta;
              const std::string visible =
                  session->computer_use
                      ? session->sky_filter.feed(event.text, &thinking_delta)
                      : event.text;
              if (!thinking_delta.empty()) {
                session->response_in_thinking = true;
                send(wsi, session,
                     {{"type", "response.thinking.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", segment},
                      {"delta", thinking_delta},
                      {"text", thinking_delta}});
              } else if (session->computer_use &&
                         !session->sky_filter.in_thinking_tag()) {
                session->response_in_thinking = false;
              }
              if (!visible.empty()) {
                session->response_in_thinking = false;
                // Avoid spawning whitespace-only bubbles when native tool calls emit
                // without leading prose.
                const bool all_ws =
                    std::all_of(visible.begin(), visible.end(), [](unsigned char c) {
                      return std::isspace(c) != 0;
                    });
                if (!session->response_text.empty() || !all_ws) {
                  session->response_text += visible;
                  json delta = {{"type", "response.text.delta"},
                                {"response_id", event.request_id},
                                {"segment_id", segment},
                                {"text", visible}};
                  if (session->playback_ack) {
                    // Informational only: this cursor is not registered as a valid
                    // playback acknowledgement until audio carries it.
                    delta["text_cursor"] = session->response_text.size();
                  }
                  send(wsi, session, delta);
                }
              }
              // Wave 162 Tier 1A: Mid-Stream Early Action Dispatch!
              // The millisecond a complete command block closes during streaming
              // (before EOS / trailing explanation prose), check Guardian safety
              // and emit safe non-terminal desktop commands IMMEDIATELY!
              if (session->computer_use && session->computer_early_dispatch &&
                  !session->response_early_dispatched &&
                  !session->audio_output &&
                  session->pending_safety_check_id.empty()) {
                auto ready_cmds = session->sky_filter.drain_new_commands();
                if (!ready_cmds.empty()) {
                  std::vector<std::string> early_perrs;
                  serve_detail::resolve_sky_command_element_ids(
                      ready_cmds, session->screen_ctx.ax_id_coords, &early_perrs);
                  const bool has_done_early = std::any_of(
                      ready_cmds.begin(), ready_cmds.end(), [](const auto& c) {
                        return c.kind == serve_detail::SkyCommandKind::kDone;
                      });
                  const auto early_verdict =
                      serve_detail::evaluate_sky_batch_safety(
                          ready_cmds, session->screen_ctx,
                          session->response_text);
                  if (!has_done_early && early_perrs.empty() &&
                      early_verdict.decision !=
                          serve_detail::GuardianDecision::kRequiresApproval) {
                    session->response_early_dispatched = true;
                    session->sky.nudge_count = 0;
                    session->sky.retry_count = 0;
                    std::cerr << "realtime sky_early_dispatch sid="
                              << session->unified_session
                              << " req=" << event.request_id
                              << " cmds=" << ready_cmds.size() << "\n";
                    emit_sky_commands(wsi, session, event.request_id,
                                      ready_cmds);
                  } else {
                    // Hold `done` or Guardian-gated commands for normal kComplete
                    // handling by leaving `response_early_dispatched = false`.
                  }
                }
              }
            }
            break;
          case UnifiedEvent::Kind::kArtifact: {
            session->response_deadline = Clock::now() + timeout_span;
            if (!session->response_leg_error.empty()) break;
            std::string format_str;
            std::string mime_str;
            int64_t sample_rate = 24000;
            int64_t channels = 1;
            size_t text_cursor = 0;
            size_t text_end_cursor = 0;
            if (event.artifact.is_map()) {
              if (const Value* media = event.artifact.find("media_type");
                  media != nullptr && media->is_str() &&
                  media->as_str() != "audio") {
                break;
              }
              if (const Value* fmt = event.artifact.find("format");
                  fmt != nullptr && fmt->is_str()) {
                format_str = fmt->as_str();
              }
              if (const Value* mime = event.artifact.find("mime_type");
                  mime != nullptr && mime->is_str()) {
                mime_str = mime->as_str();
              }
              if (const Value* rate = event.artifact.find("sample_rate");
                  rate != nullptr && rate->is_int()) {
                sample_rate = rate->as_int();
              }
              if (const Value* ch = event.artifact.find("channels");
                  ch != nullptr && ch->is_int()) {
                channels = ch->as_int();
              }
              if (const Value* cursor = event.artifact.find("text_cursor");
                  cursor != nullptr && cursor->is_int() && cursor->as_int() >= 0) {
                text_cursor = static_cast<size_t>(cursor->as_int());
              }
              if (const Value* cursor = event.artifact.find("text_end_cursor");
                  cursor != nullptr && cursor->is_int() && cursor->as_int() >= 0) {
                text_end_cursor = static_cast<size_t>(cursor->as_int());
              }
            }
            if (event.artifact_bytes == nullptr || event.artifact_length == 0) break;
            if (event.artifact_offset > event.artifact_bytes->size() ||
                event.artifact_length >
                    event.artifact_bytes->size() - event.artifact_offset) {
              session->response_leg_error = "invalid audio artifact slice";
              break;
            }
            const std::string_view full_bytes(*event.artifact_bytes);
            const bool has_riff_header = full_bytes.size() >= 12 &&
                                         full_bytes.substr(0, 4) == "RIFF" &&
                                         full_bytes.substr(8, 4) == "WAVE";
            const bool is_wav =
                format_str == "wav" || mime_str == "audio/wav" ||
                (format_str.empty() && mime_str.empty() && has_riff_header);
            const bool is_pcm16 =
                !is_wav && (format_str == "pcm16" || mime_str == "audio/pcm" ||
                            (format_str.empty() && mime_str.empty()));
            if (is_wav) {
              // slice_artifact_events shares the complete WAV buffer across
              // every chunk; parse and emit the headerless PCM payload once on
              // the leading chunk so multi-channel sample frames never split.
              if (event.artifact_offset > 0) break;
              try {
                const audio::WavPcm16View wav = audio::parse_wav_pcm16(full_bytes);
                if (!wav.pcm.empty()) {
                  emit_audio_deltas(wsi, session, segment, wav.pcm,
                                    static_cast<int64_t>(wav.sample_rate),
                                    static_cast<int64_t>(wav.channels),
                                    text_cursor, text_end_cursor);
                }
              } catch (const std::exception& error) {
                session->response_leg_error = error.what();
              }
            } else if (is_pcm16) {
              if (sample_rate <= 0 || channels < 1 || channels > 32) {
                session->response_leg_error = "invalid PCM16 audio metadata";
                break;
              }
              const size_t frame_bytes = static_cast<size_t>(channels) * 2u;
              if (event.artifact_length % frame_bytes != 0) {
                session->response_leg_error =
                    "PCM16 audio chunk is not sample-aligned";
                break;
              }
              emit_audio_deltas(
                  wsi, session, segment,
                  full_bytes.substr(event.artifact_offset, event.artifact_length),
                  sample_rate, channels, text_cursor, text_end_cursor);
            } else {
              session->response_leg_error =
                  "unsupported realtime audio format";
            }
            break;
          }
          case UnifiedEvent::Kind::kLegError:
            session->response_deadline = Clock::now() + timeout_span;
            if ((event.stage_id.empty() || event.stage_id == kTtsStageId) &&
                session->response_leg_error.empty()) {
              session->response_leg_error =
                  event.error.empty() ? "spoken response audio failed"
                                      : event.error;
            }
            break;
          case UnifiedEvent::Kind::kComplete: {
            if (session->computer_use) {
              // If the VLM stage did not stream deltas (e.g. non-streaming fake
              // stage in contract tests), feed event.text now so tags parse identically.
              std::string thinking_tail;
              if (session->response_text.empty() &&
                  session->sky_filter.commands().empty() &&
                  session->sky_filter.parse_errors().empty() &&
                  session->sky_filter.thinking().empty() &&
                  !event.text.empty()) {
                const std::string visible =
                    session->sky_filter.feed(event.text, &thinking_tail);
                if (!thinking_tail.empty()) {
                  send(wsi, session,
                       {{"type", "response.thinking.delta"},
                        {"response_id", event.request_id},
                        {"segment_id", segment},
                        {"delta", thinking_tail},
                        {"text", thinking_tail}});
                  thinking_tail.clear();
                }
                if (!visible.empty()) {
                  session->response_text += visible;
                  send(wsi, session,
                       {{"type", "response.text.delta"},
                        {"response_id", event.request_id},
                        {"segment_id", segment},
                        {"text", visible}});
                }
              }
              const std::string tail = session->sky_filter.finish(&thinking_tail);
              if (!thinking_tail.empty()) {
                send(wsi, session,
                     {{"type", "response.thinking.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", segment},
                      {"delta", thinking_tail},
                      {"text", thinking_tail}});
              }
              if (!tail.empty()) {
                session->response_text += tail;
                send(wsi, session,
                     {{"type", "response.text.delta"},
                      {"response_id", event.request_id},
                      {"segment_id", segment},
                      {"text", tail}});
              }
            } else {
              session->response_text = event.text;
            }
            if (session->response_leg_error.empty() && event.legs.is_array()) {
              for (const Value& leg : event.legs.as_array()) {
                if (!leg.is_map()) continue;
                const Value* stage = leg.find("stage");
                const Value* state = leg.find("state");
                if (stage != nullptr && stage->is_str() &&
                    stage->as_str() == kTtsStageId && state != nullptr &&
                    state->is_str() && state->as_str() == "failed") {
                  const Value* err = leg.find("error");
                  session->response_leg_error =
                      (err != nullptr && err->is_str() && !err->as_str().empty())
                          ? err->as_str()
                          : "spoken response audio failed";
                  break;
                }
              }
            }
            if (!session->response_leg_error.empty()) {
              send(wsi, session, {{"type", "response.failed"},
                                  {"response_id", event.request_id},
                                  {"segment_id", segment},
                                  {"error", session->response_leg_error}});
            } else {
              session->response_generation_complete = true;
              if (session->computer_use) {
                auto append_hist = [&](const std::string& role, std::string body) {
                  if (body.empty()) return;
                  if (const size_t axp = body.find("AX=["); axp != std::string::npos) {
                    body.resize(axp);
                  }
                  if (const size_t scp = body.find("[Screen "); scp != std::string::npos) {
                    body.resize(scp);
                  }
                  while (!body.empty() &&
                         (body.back() == ' ' || body.back() == '\n' || body.back() == '\r')) {
                    body.pop_back();
                  }
                  if (body.empty()) return;
                  utf8_truncate_safe(body, 1200);
                  session->sky_history.emplace_back(role, std::move(body));
                  while (session->sky_history.size() > 48) {
                    session->sky_history.erase(session->sky_history.begin());
                  }
                };
                if (!session->active_sky_user_text.empty()) {
                  append_hist("user", session->active_sky_user_text);
                  session->active_sky_user_text.clear();
                }
                {
                  const bool is_done_turn = session->sky_filter.has_done_command();
                  std::string vis_note =
                      serve_detail::trim_ascii(session->response_text);
                  if (vis_note.size() < 4 || is_done_turn) {
                    for (const auto& c : session->sky_filter.commands()) {
                      if (c.kind == serve_detail::SkyCommandKind::kDone &&
                          !c.text.empty()) {
                        const std::string done_txt =
                            serve_detail::trim_ascii(c.text);
                        if (vis_note.size() < 4) {
                          vis_note = done_txt;
                        } else if (!done_txt.empty() &&
                                   vis_note.find(done_txt) == std::string::npos &&
                                   done_txt.find(vis_note) == std::string::npos) {
                          vis_note += " | " + done_txt;
                        } else if (done_txt.size() > vis_note.size()) {
                          vis_note = done_txt;
                        }
                        break;
                      }
                    }
                  }
                  if (vis_note.size() >= 4 &&
                      (session->sky.task_active || is_done_turn)) {
                    std::replace(vis_note.begin(), vis_note.end(), '\n', ' ');
                    utf8_truncate_safe(vis_note, 480);
                    const std::string entry =
                        (is_done_turn ? "[DONE] Step " : "Step ") +
                        std::to_string(session->computer_step_count) + ": " +
                        vis_note;
                    if (session->sky.session_notes.empty() ||
                        session->sky.session_notes.back() != entry) {
                      session->sky.session_notes.push_back(entry);
                      while (session->sky.session_notes.size() > 24) {
                        auto evict_it = std::find_if(
                            session->sky.session_notes.begin(),
                            session->sky.session_notes.end(),
                            [](const std::string& s) {
                              return s.rfind("[DONE] ", 0) != 0;
                            });
                        if (evict_it != session->sky.session_notes.end()) {
                          session->sky.session_notes.erase(evict_it);
                        } else {
                          session->sky.session_notes.erase(
                              session->sky.session_notes.begin());
                        }
                      }
                    }
                  }
                }
                std::string asst_mem = session->response_text;
                if (!session->sky_filter.commands().empty()) {
                  asst_mem += "\n<sky_cmd>";
                  for (const auto& c : session->sky_filter.commands()) {
                    asst_mem += "\n" + c.raw;
                  }
                  asst_mem += "\n</sky_cmd>";
                }
                append_hist("assistant", std::move(asst_mem));
              }
              // Wave 133/141: Mature Agent Loop dispatch + self-healing recovery.
              std::string auto_nudge_prompt;
              std::string auto_nudge_tool;
              bool auto_nudge_empty_think_stall = false;
              std::string deferred_live_input;
              if (session->computer_use) {
                auto cmds = session->response_early_dispatched
                                ? session->sky_filter.drain_new_commands()
                                : session->sky_filter.commands();
                auto perrs = session->sky_filter.parse_errors();
                if (cmds.empty() && !session->response_early_dispatched &&
                    session->computer_single_token_action) {
                  serve_detail::SkyCommand reflex_cmd;
                  const std::string& raw_reflex =
                      !session->response_text.empty() ? session->response_text
                                                      : event.text;
                  if (serve_detail::parse_single_token_reflex_command(
                          raw_reflex, reflex_cmd)) {
                    cmds.push_back(std::move(reflex_cmd));
                    perrs.clear();
                  }
                }
                serve_detail::resolve_sky_command_element_ids(
                    cmds, session->screen_ctx.ax_id_coords, &perrs);
                std::string prev = session->response_text;
                std::replace(prev.begin(), prev.end(), '\n', ' ');
                utf8_truncate_safe(prev, 72);
                std::cerr << "realtime sky_turn sid=" << session->unified_session
                          << " req=" << event.request_id
                          << " step=" << session->computer_step_count << "/"
                          << session->max_computer_steps
                          << " cmds=" << (session->response_early_dispatched
                                              ? session->sky_filter.commands().size()
                                              : cmds.size())
                          << " early=" << (session->response_early_dispatched ? 1 : 0)
                          << " parse_errs=" << perrs.size()
                          << " nudge=" << session->sky.nudge_count
                          << " text=\"" << prev << "\"";
                if (!perrs.empty()) {
                  std::string pe_log;
                  for (const auto& pe : perrs) {
                    if (!pe_log.empty()) pe_log += "; ";
                    pe_log += pe;
                  }
                  utf8_truncate_safe(pe_log, 300);
                  std::cerr << " errs=\"" << pe_log << "\"";
                }
                std::cerr << "\n";
                if (!cmds.empty()) {
                  session->sky.nudge_count = 0;
                  session->sky.retry_count = 0;
                  const bool has_done = session->sky_filter.has_done_command();
                  if (has_done &&
                      serve_detail::trim_ascii(session->response_text).empty()) {
                    for (const auto& c : cmds) {
                      if (c.kind == serve_detail::SkyCommandKind::kDone &&
                          !c.text.empty()) {
                        session->response_text = c.text;
                        send(wsi, session,
                             {{"type", "response.text.delta"},
                              {"response_id", event.request_id},
                              {"segment_id", segment},
                              {"text", c.text}});
                        break;
                      }
                    }
                  }
                  const auto verdict = serve_detail::evaluate_sky_batch_safety(
                      cmds, session->screen_ctx, session->response_text);
                  if (verdict.decision ==
                      serve_detail::GuardianDecision::kRequiresApproval) {
                    session->next_sky_batch_no += 1;
                    const std::string check_id =
                        "guard-" + std::to_string(session->next_sky_batch_no);
                    session->pending_safety_check_id = check_id;
                    session->pending_safety_response_id = event.request_id;
                    session->pending_safety_commands = cmds;
                    session->sky.phase =
                        RealtimeSession::SkyAgentLoop::Phase::kWaitingSafety;
                    session->sky.task_active = !has_done;
                    if (!has_done) session->sky.has_unclosed_tool_call = true;
                    json arr = json::array();
                    for (const auto& c : cmds) {
                      arr.push_back(serve_detail::sky_command_to_json(c));
                    }
                    send(wsi, session,
                         {{"type", "computer.safety.started"},
                          {"check_id", check_id},
                          {"response_id", event.request_id},
                          {"segment_id", segment},
                          {"reason", verdict.reason},
                          {"risky_index", verdict.risky_command_index},
                          {"commands", arr}});
                  } else {
                    emit_sky_commands(wsi, session, event.request_id, cmds);
                  }
                } else if (session->response_early_dispatched) {
                  // Commands were already dispatched mid-stream before EOS —
                  // nothing more to emit or nudge on kComplete!
                } else {
                  const bool has_parse_err = !perrs.empty();
                  const bool has_live_input =
                      !session->sky.pending_live_utterances.empty();
                  const std::string trimmed_reply =
                      serve_detail::trim_ascii(session->response_text);
                  const bool answered_after_readonly_inspect =
                      (session->last_response_tool == "zoom_region" ||
                       session->last_response_tool == "web_search" ||
                       session->last_response_tool == "fetch_url") &&
                      trimmed_reply.size() >= 12 &&
                      !sky_looks_like_unexecuted_action_promise(trimmed_reply);
                  const bool has_in_flight_async =
                      !session->sky.async_in_flight.empty() ||
                      !session->sky.async_completed.empty();
                  const bool mid_task_stall =
                      (session->computer_step_count > 0 &&
                       session->sky.task_active &&
                       !answered_after_readonly_inspect &&
                       !has_in_flight_async);
                  const bool action_prose_stall =
                      (session->sky.task_active &&
                       !has_in_flight_async &&
                       session->computer_step_count == 0 &&
                       !sky_wants_no_tools(session->sky.goal) &&
                       (trimmed_reply.empty() ||
                        sky_looks_like_unexecuted_action_promise(
                            session->response_text)));
                  if (has_live_input && !has_parse_err) {
                    deferred_live_input = sky_join_live_utterances(
                        session->sky.pending_live_utterances);
                    session->sky.stop_task();
                  } else if (session->sky.nudge_count < 2 &&
                      session->computer_step_count <
                          session->max_computer_steps) {
                    if (has_parse_err) {
                      std::string err_summary;
                      for (const auto& pe : perrs) {
                        if (!err_summary.empty()) err_summary += "; ";
                        err_summary += pe;
                        if (pe.find("empty_visible_after_think") !=
                            std::string::npos) {
                          auto_nudge_empty_think_stall = true;
                        }
                      }
                      auto_nudge_tool = "tool_error";
                      auto_nudge_prompt = json_dump_safe(
                          json{{"error", "Tool invocation parse failed: " + err_summary},
                               {"goal", session->sky.goal},
                               {"screen", format_screen_meta(session->screen_ctx,
                                                             /*include_ax=*/false)},
                               {"next_instruction",
                                "Invoke a valid declared tool now (e.g. open_app, "
                                "open_url, click, zoom_region, drag, draw_fourier, draw_strokes, "
                                "fill_fields, type_text, hotkey, press_key, web_search, "
                                "finish_task). NEVER emit all-zero arrays like [0,0,0,...]! "
                                "For draw_fourier pass fibonacci_spiral, spline/DFT points, or "
                                "short non-zero harmonics (rx/ry, x_cos/y_sin, scales/passes)."}});
                    } else if (mid_task_stall || action_prose_stall) {
                      auto_nudge_tool = "agent_loop";
                      auto_nudge_prompt = json_dump_safe(
                          json{{"status", "no_tool_called"},
                               {"goal", session->sky.goal},
                               {"step", session->computer_step_count},
                               {"screen", format_screen_meta(session->screen_ctx,
                                                             /*include_ax=*/false)},
                               {"next_instruction",
                                "You responded with text only and invoked no tool. "
                                "Call the exact tool(s) now to carry out the action, "
                                "or call finish_task(summary) if the goal is already "
                                "complete or cannot proceed."}});
                    } else if (has_in_flight_async) {
                      // Background async I/O tool(s) still running and no
                      // synchronous desktop motor batch is blocking: keep
                      // `task_active=true` with `phase=kIdle` so
                      // `computer.async.result(trigger_turn=true)` wakes
                      // the VLM immediately!
                      session->sky.phase =
                          RealtimeSession::SkyAgentLoop::Phase::kIdle;
                    } else {
                      session->sky.stop_task();
                    }
                  } else if (has_parse_err || mid_task_stall || action_prose_stall) {
                    // Retries exhausted: NEVER die silently — report exact failure
                    // reason both as structured computer.status and visible prose!
                    if (has_live_input) {
                      deferred_live_input = sky_join_live_utterances(
                          session->sky.pending_live_utterances);
                    }
                    session->sky.stop_task();
                    std::string reason = has_parse_err
                        ? ("工具调用格式连续重试失败：" + perrs.front())
                        : "连续 2 次提醒后未发出下一步工具调用，已暂停当前任务（可说「继续」重试）";
                    send(wsi, session,
                         {{"type", "computer.status"},
                          {"phase", "stopped_after_retries"},
                          {"detail", reason}});
                    if (serve_detail::trim_ascii(session->response_text).empty()) {
                      const std::string fallback = "⚠️ " + reason;
                      session->response_text = fallback;
                      send(wsi, session,
                           {{"type", "response.text.delta"},
                            {"response_id", event.request_id},
                            {"segment_id", segment},
                            {"text", fallback}});
                    }
                  } else {
                    if (has_live_input) {
                      deferred_live_input = sky_join_live_utterances(
                          session->sky.pending_live_utterances);
                    }
                    session->sky.stop_task();
                  }
                }
              }
              json completed = {{"type", "response.completed"},
                                {"response_id", event.request_id},
                                {"segment_id", segment}};
              if (session->audio_output) {
                json audio_done = {{"type", "audio.done"},
                                   {"response_id", event.request_id},
                                   {"segment_id", segment}};
                if (session->playback_ack) {
                  const size_t cursor = session->response_text.size();
                  session->response_issued_cursors.insert(cursor);
                  audio_done["text_cursor"] = cursor;
                  completed["text_cursor"] = cursor;
                }
                send(wsi, session, audio_done);
              }
              send(wsi, session, completed);
              const bool empty_response_text =
                  serve_detail::trim_ascii(session->response_text).empty();
              if (!auto_nudge_prompt.empty() && !session->playback_ack) {
                if (unified_ != nullptr) unified_->release(event.request_id);
                disown_unified_response(event.request_id);
                session->response_request_id.clear();
                reset_response_tracking(session);
                session->sky.nudge_count += 1;
                std::cerr << "realtime sky_nudge sid=" << session->unified_session
                          << " reason=" << auto_nudge_tool
                          << " attempt=" << session->sky.nudge_count << "\n";
                send(wsi, session,
                     {{"type", "computer.status"},
                      {"phase", auto_nudge_tool == "tool_error"
                                    ? "nudging_parse_error"
                                    : "nudging_stall"},
                      {"attempt", session->sky.nudge_count},
                      {"detail", auto_nudge_tool == "tool_error"
                                     ? "检测到工具参数格式异常，正在自动修正重试 (#" +
                                           std::to_string(session->sky.nudge_count) + ")…"
                                     : "任务尚未完成，正在自动推进下一步工具调用 (#" +
                                           std::to_string(session->sky.nudge_count) + ")…"}});
                // Break deterministic greedy T=0 repeat loops on empty-response
                // / empty-think stalls and 2nd parse-error retry; keep greedy
                // T=0 on 1st normal tool_error retry (prompt already changed
                // with error details, preserving DSpark 550+ tok/s and exact
                // ASCII tool names).
                const bool need_temp_nudge =
                    auto_nudge_empty_think_stall ||
                    (auto_nudge_tool == "agent_loop" && empty_response_text) ||
                    (auto_nudge_tool == "tool_error" &&
                     session->sky.nudge_count >= 2);
                const double retry_temp = need_temp_nudge ? 0.35 : 0.0;
                start_response(wsi, session, auto_nudge_prompt,
                               /*role_override=*/"tool", auto_nudge_tool,
                               retry_temp);
                break;
              }
              if (!deferred_live_input.empty() && !session->playback_ack) {
                if (unified_ != nullptr) unified_->release(event.request_id);
                disown_unified_response(event.request_id);
                session->response_request_id.clear();
                reset_response_tracking(session);
                start_response(wsi, session, deferred_live_input);
                break;
              }
            }
            if (session->playback_ack) {
              session->response_deadline = Clock::now() + timeout_span;
              lws_validity_confirmed(wsi);
            }
            if (!session->playback_ack ||
                !session->response_leg_error.empty()) {
              std::optional<json> deferred_early_res =
                  std::move(session->pending_early_tool_result);
              session->pending_early_tool_result.reset();
              const bool want_async_wake =
                  session->pending_async_wake &&
                  !session->sky.async_completed.empty();
              if (unified_ != nullptr) unified_->release(event.request_id);
              disown_unified_response(event.request_id);
              session->response_request_id.clear();
              reset_response_tracking(session);
              if (deferred_early_res.has_value() &&
                  !session->sky.stale_batch_discard &&
                  !session->sky.waiting_safety()) {
                handle_computer_results(wsi, session, *deferred_early_res);
              } else if (want_async_wake &&
                         !session->sky.stale_batch_discard &&
                         !session->sky.waiting_safety() &&
                         session->computer_step_count <
                             session->max_computer_steps) {
                session->pending_async_wake = false;
                trigger_async_observation_turn(wsi, session, "async_result");
              } else if (session->computer_use && session->latest_screen_dirty &&
                         !session->sky.waiting_tool() &&
                         !session->sky.waiting_safety()) {
                if ((!session->computer_fuse_frame_query ||
                     !session->sky.task_active) &&
                    live_visual_ctrl_.enabled() &&
                    !session->latest_screen_image_url.empty()) {
                  LiveVisualCtrlClient::FrameJob job;
                  job.session_id = session->unified_session;
                  job.image_url = session->latest_screen_image_url;
                  job.meta = format_screen_meta(session->screen_ctx);
                  job.system_prompt = sky_system_prompt(session);
                  job.tools_json = sky_tools_json(session);
                  job.budget_tokens = effective_visual_budget_tokens(session);
                  job.frame_seq = session->screen_ctx.frame_seq;
                  job.reasoning_effort = session->reasoning_effort;
                  live_visual_ctrl_.enqueue(std::move(job));
                } else if (!session->computer_fuse_frame_query) {
                  submit_background_visual_ingest(session);
                }
              }
            } else {
              session->response_in_thinking = false;
              session->response_early_dispatched = false;
              session->pending_early_tool_result.reset();
              session->response_leg_error.clear();
            }
            break;
          }
          case UnifiedEvent::Kind::kError: {
            const std::string err_text =
                event.error.empty() ? "VLM stage returned an error" : event.error;
            if (unified_ != nullptr) unified_->release(event.request_id);
            disown_unified_response(event.request_id);
            session->response_request_id.clear();
            reset_response_tracking(session);
            // Automatic 1x retry on transient inference error during active Sky
            // computer_use turns — with explicit user-visible status notification!
            if (session->computer_use && !session->playback_ack &&
                session->sky.retry_count < 1 &&
                !session->active_sky_user_text.empty()) {
              session->sky.retry_count += 1;
              const std::string retry_text = session->active_sky_user_text;
              const std::string retry_role = session->last_response_role;
              const std::string retry_tool = session->last_response_tool;
              std::cerr << "realtime sky_error_retry sid=" << session->unified_session
                        << " attempt=" << session->sky.retry_count
                        << " err=\"" << err_text << "\"\n";
              send(wsi, session,
                   {{"type", "computer.status"},
                    {"phase", "retrying_error"},
                    {"attempt", session->sky.retry_count},
                    {"detail", "推理阶段出现瞬时错误（" + err_text + "），正在自动重试…"}});
              start_response(wsi, session, retry_text, retry_role, retry_tool,
                             /*temperature_override=*/0.0, /*is_retry=*/true);
              break;
            }
            session->sky.stop_task();
            send(wsi, session, {{"type", "response.failed"},
                                {"response_id", event.request_id},
                                {"segment_id", segment},
                                {"error", err_text}});
            break;
          }
          case UnifiedEvent::Kind::kCancelled:
            if (unified_ != nullptr) unified_->release(event.request_id);
            disown_unified_response(event.request_id);
            session->response_request_id.clear();
            reset_response_tracking(session);
            if (session->sky.phase ==
                RealtimeSession::SkyAgentLoop::Phase::kThinking) {
              session->sky.phase = RealtimeSession::SkyAgentLoop::Phase::kIdle;
            }
            break;
          default:
            break;
        }
        break;
      }
      if (!matched && terminal && unified_ != nullptr &&
          owns_unified_response(event.request_id)) {
        // Release a realtime response whose session closed or moved on before
        // the terminal event was drained. Only ids this listener submitted are
        // eligible; an HTTP SSE id is never released here.
        if (const auto info = unified_->info(event.request_id);
            info && info->state != "running" && info->state != "pending") {
          unified_->release(event.request_id);
        }
        disown_unified_response(event.request_id);
      }
    }
    // Only a completely consumed batch releases producers. A requeued suffix
    // intentionally keeps the unified-queue bound closed until socket progress.
    unified_cv_.notify_all();
  }

  void forward_event(const UnifiedEvent& event) {
    const bool must_deliver = event.kind == UnifiedEvent::Kind::kComplete ||
                              event.kind == UnifiedEvent::Kind::kError ||
                              event.kind == UnifiedEvent::Kind::kCancelled ||
                              event.kind == UnifiedEvent::Kind::kLegError;
    std::unique_lock<std::mutex> lock(unified_mu_);
    if (!must_deliver) {
      // Preserve every VLM/PCM event under saturation. Blocking this Coordinator
      // callback applies bounded backpressure to native producers; the lws thread
      // swaps at most 4096 queued events plus one bounded batch. Terminal events
      // still bypass the wait, and shutdown always releases a blocked producer.
      unified_cv_.wait(lock, [&] {
        return !running_ || unified_queue_.size() < 4096;
      });
      if (!running_) return;
    }
    unified_queue_.push_back(event);
    // Immediate wake so the lws thread drains the first VLM delta instead of
    // waiting up to the 2 ms poll timer on the TTFT critical path.
    if (running_ && context_) lws_cancel_service(context_);
  }

  void attach_unified(UnifiedEngine& engine) { unified_ = &engine; }

  Coordinator& coordinator_;
  ApiConfig config_;
  lws_context* context_ = nullptr;
  lws_retry_bo_t validity_policy_{};
  struct PollSul {
    lws_sorted_usec_list_t sul{};
    Impl* self = nullptr;
  };
  PollSul poll_sul_{};
  std::atomic<bool> running_{false};
  std::atomic<size_t> active_session_count_{0};
  std::set<lws*> sessions_;
  // Request ownership is resolved on the libwebsockets thread only.
  std::unordered_map<std::string, lws*> active_request_sessions_;
  Coordinator::StreamSink previous_stream_;
  Coordinator::CompleteSink previous_complete_;
  std::mutex partial_mu_;
  std::deque<std::pair<std::string, std::string>> partial_queue_;
  uint64_t next_request_id_ = 0;
  uint64_t next_preview_id_ = 0;
  uint64_t next_session_no_ = 0;
  uint64_t boot_nonce_ = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count() %
      1000000000LL);
  UnifiedEngine* unified_ = nullptr;
  std::mutex unified_mu_;
  std::condition_variable unified_cv_;
  std::deque<UnifiedEvent> unified_queue_;
  std::set<std::string> unified_owned_;
  bool atd_enabled_ = false;
  bool atd_denoise_enabled_ = false;
  bool atd_neural_speaker_enabled_ = false;
  serve_detail::AtdClient atd_client_;
  std::mutex atd_mu_;
  std::deque<serve_detail::AtdStepResult> atd_queue_;
  LiveVisualCtrlClient live_visual_ctrl_;
  LiveVisualCtrlClient live_visual_ctrl_secondary_;
  LiveVisualCtrlClient live_visual_ctrl_tertiary_;
  KvIpcSyncPool kv_ipc_sync_;
  std::mutex live_vis_reply_mu_;
  std::deque<std::pair<std::string, json>> live_vis_replies_;
  int bound_port_ = -1;
};

namespace {

int realtime_callback(lws* wsi, lws_callback_reasons reason, void* user,
                      void* in, size_t len) {
  auto* self = static_cast<RealtimeApi::Impl*>(lws_context_user(lws_get_context(wsi)));
  auto* session = static_cast<RealtimeSession*>(user);
  switch (reason) {
    case LWS_CALLBACK_FILTER_PROTOCOL_CONNECTION:
      if (!self->authorized(wsi)) {
        lws_return_http_status(wsi, HTTP_STATUS_UNAUTHORIZED, "invalid api key");
        return -1;
      }
      if (self->at_session_capacity()) {
        lws_return_http_status(wsi, HTTP_STATUS_SERVICE_UNAVAILABLE,
                               "realtime session capacity reached");
        return -1;
      }
      {
        std::string error;
        if (!valid_handshake(wsi, self->config_.served_model_name, error)) {
          lws_return_http_status(wsi, HTTP_STATUS_BAD_REQUEST, error.c_str());
          return -1;
        }
      }
      return 0;
    case LWS_CALLBACK_HTTP:
      lws_return_http_status(wsi, HTTP_STATUS_NOT_FOUND, "realtime WebSocket only");
      return -1;
    case LWS_CALLBACK_ESTABLISHED:
      self->established(wsi, session);
      return 0;
    case LWS_CALLBACK_CLOSED:
      self->closed(wsi, session);
      return 0;
    case LWS_CALLBACK_RECEIVE:
      self->receive(wsi, session, in, len);
      return 0;
    case LWS_CALLBACK_SERVER_WRITEABLE: {
      if (!session || session->outbound.empty()) return 0;
      std::string message = std::move(session->outbound.front());
      session->outbound.pop_front();
      std::vector<unsigned char> buffer(LWS_PRE + message.size());
      std::memcpy(buffer.data() + LWS_PRE, message.data(), message.size());
      if (lws_write(wsi, buffer.data() + LWS_PRE, message.size(), LWS_WRITE_TEXT) <
          static_cast<int>(message.size())) {
        return -1;
      }
      if (!session->outbound.empty()) lws_callback_on_writable(wsi);
      if (session->close_after_write && session->outbound.empty()) {
        lws_close_reason(wsi, LWS_CLOSE_STATUS_NORMAL, nullptr, 0);
        return -1;
      }
      return 0;
    }
    case LWS_CALLBACK_EVENT_WAIT_CANCELLED:
      // Producer threads call lws_cancel_service when a delta/event is queued.
      // Drain on the lws thread immediately instead of waiting for the 2 ms sul
      // poll timer (removes the 0..2 ms TTFT scheduling wait). Idempotent.
      self->poll_sessions();
      return 0;
    default:
      return 0;
  }
}

}  // namespace

RealtimeApi::RealtimeApi(Coordinator& coordinator, ApiConfig config)
    : impl_(std::make_unique<Impl>(coordinator, std::move(config))) {}
RealtimeApi::~RealtimeApi() = default;
void RealtimeApi::install_stream_sink() { impl_->install_stream_sink(); }
void RealtimeApi::attach_unified(UnifiedEngine& engine) {
  impl_->attach_unified(engine);
}
void RealtimeApi::forward_event(const UnifiedEvent& event) {
  impl_->forward_event(event);
}
bool RealtimeApi::bind() { return impl_->bind(); }
bool RealtimeApi::listen() { return impl_->listen(); }
void RealtimeApi::stop() { impl_->stop(); }
int RealtimeApi::bound_port() const { return impl_->bound_port(); }

}  // namespace umminfer
