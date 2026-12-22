// SPDX-License-Identifier: Apache-2.0
// Non-blocking ZMQ REQ/REP visual-frame control client (`visual_live_append`)
// and Hopper NVLink CUDA IPC physical KV sync pool (`kv_export_ipc` ->
// `kv_import_ipc`) sharing one canonical ZmqReqChannel helper.
#pragma once

#include <zmq.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace umminfer::serve_detail {

// Truncates `s` to at most `max_bytes` without ever splitting a multi-byte
// UTF-8 codepoint.
inline void utf8_truncate_safe(std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return;
  size_t n = max_bytes;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
    --n;
  }
  if (n > 0) {
    size_t lead = n;
    while (lead > 0 &&
           (static_cast<unsigned char>(s[lead - 1]) & 0xC0u) == 0x80u) {
      --lead;
    }
    if (lead > 0) {
      const unsigned char b = static_cast<unsigned char>(s[lead - 1]);
      size_t need = 1;
      if ((b & 0xE0u) == 0xC0u) need = 2;
      else if ((b & 0xF0u) == 0xE0u) need = 3;
      else if ((b & 0xF8u) == 0xF0u) need = 4;
      if ((lead - 1) + need > n) n = lead - 1;
    }
  }
  s.resize(n);
}

// UTF-8-safe JSON serializer: replaces any stray invalid byte with U+FFFD
// instead of throwing nlohmann::json::type_error.316 on the WS hot path.
inline std::string json_dump_safe(const nlohmann::json& j) {
  return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// Single strongly-typed ZMQ REQ channel with automatic reconnect-on-timeout.
class ZmqReqChannel {
 public:
  ZmqReqChannel() = default;
  ~ZmqReqChannel() { close(); }

  ZmqReqChannel(const ZmqReqChannel&) = delete;
  ZmqReqChannel& operator=(const ZmqReqChannel&) = delete;

  void init(void* ctx, std::string endpoint, int timeout_ms) {
    close();
    ctx_ = ctx;
    endpoint_ = std::move(endpoint);
    timeout_ms_ = timeout_ms;
  }

  void close() {
    if (sock_ != nullptr) {
      zmq_close(sock_);
      sock_ = nullptr;
    }
  }

  void reset() {
    close();
    if (ctx_ == nullptr || endpoint_.empty()) return;
    sock_ = zmq_socket(ctx_, ZMQ_REQ);
    if (!sock_) return;
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(sock_, ZMQ_RCVTIMEO, &timeout_ms_, sizeof(timeout_ms_));
    zmq_setsockopt(sock_, ZMQ_SNDTIMEO, &timeout_ms_, sizeof(timeout_ms_));
    zmq_connect(sock_, endpoint_.c_str());
  }

  bool call_json(const nlohmann::json& req, nlohmann::json& rep) {
    if (ctx_ == nullptr || endpoint_.empty()) return false;
    if (sock_ == nullptr) reset();
    if (sock_ == nullptr) return false;
    std::string body;
    try {
      body = json_dump_safe(req);
    } catch (...) {
      return false;
    }
    if (zmq_send(sock_, body.data(), body.size(), 0) < 0) {
      reset();
      return false;
    }
    zmq_msg_t msg;
    zmq_msg_init(&msg);
    const int rc = zmq_msg_recv(&msg, sock_, 0);
    if (rc <= 0) {
      zmq_msg_close(&msg);
      reset();
      return false;
    }
    std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                    static_cast<size_t>(rc));
    zmq_msg_close(&msg);
    try {
      rep = nlohmann::json::parse(raw);
      return true;
    } catch (...) {
      return false;
    }
  }

 private:
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::string endpoint_;
  int timeout_ms_ = 3000;
};

// Non-blocking ZMQ REQ/REP worker pushing live video frames straight into
// VisualControlServer (`visual_live_append`) without blocking libwebsockets.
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
  using ReplyCallback =
      std::function<void(std::string session_id, nlohmann::json reply)>;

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

  bool prepare_for_query(const std::string& sid, int64_t latest_seq) {
    if (!enabled()) return true;
    std::unique_lock<std::mutex> lk(mu_);
    if (pending_by_sid_.erase(sid) > 0) {
      return true;
    }
    if (inflight_sid_ == sid) {
      inflight_cv_.wait_for(lk, std::chrono::milliseconds(600), [&]() {
        return inflight_sid_ != sid || stop_flag_.load(std::memory_order_acquire);
      });
    }
    auto it = last_ingested_seq_by_sid_.find(sid);
    const int64_t done_seq =
        (it != last_ingested_seq_by_sid_.end()) ? it->second : 0;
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
    ZmqReqChannel chan;
    chan.init(ctx, endpoint_, 3000);
    chan.reset();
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
      nlohmann::json req = {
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
      nlohmann::json rep;
      if (!chan.call_json(req, rep)) {
        clear_inflight(false);
        continue;
      }
      const bool ok_ingested = (rep.value("status", "") == "ok");
      clear_inflight(ok_ingested);
      if (on_reply_) on_reply_(job.session_id, std::move(rep));
    }
    chan.close();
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

// Background Hopper NVLink CUDA IPC physical KV sync pool across up to 4 lanes.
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
    std::array<ZmqReqChannel, kMaxLanes> chans;
    for (int i = 0; i < kMaxLanes; ++i) {
      if (!endpoints_[i].empty()) chans[i].init(ctx, endpoints_[i], 250);
    }
    auto rpc_ok = [&](int lane, const nlohmann::json& req, nlohmann::json& rep) -> bool {
      if (lane < 0 || lane >= kMaxLanes) return false;
      return chans[lane].call_json(req, rep) && rep.value("status", "") == "ok";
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
      nlohmann::json exp_rep;
      if (!rpc_ok(job.src_lane,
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
        nlohmann::json imp_req = {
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
        if (exp_rep.contains("logical_snapshot")) {
          imp_req["logical_snapshot"] = exp_rep.at("logical_snapshot");
        }
        if (exp_rep.contains("slot_saved_blocks")) {
          imp_req["slot_saved_blocks"] = exp_rep["slot_saved_blocks"];
        }
        nlohmann::json imp_rep;
        if (rpc_ok(dst_lane, imp_req, imp_rep)) {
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
    for (int i = 0; i < kMaxLanes; ++i) chans[i].close();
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

}  // namespace umminfer::serve_detail
