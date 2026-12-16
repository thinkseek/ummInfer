// SPDX-License-Identifier: Apache-2.0
// Async ZMQ REQ/REP client for the pure C++/CUDA Fish Audio Realtime1-Mini ATD
// + optional GTCRN denoiser + optional 3D-Speaker CAM++ neural speaker verifier
// stage (`umm-native-stage-atd`).
//
// Runs on a single dedicated worker thread so the libwebsockets realtime event
// loop never blocks on GPU inference (~14.3 ms per 320 ms chunk). Control calls
// (health, enroll_speaker, clear_speaker, verify_speaker) serialize cleanly
// through the same ZMQ REQ worker via promise/future with bounded timeouts.
#pragma once

#include <zmq.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "umminfer/duplex/duplex_interfaces.hpp"
#include "umminfer/proto/wire.hpp"

namespace umminfer::serve_detail {

// Fish Audio Realtime1-Mini ATD framing contract (16 kHz mono PCM16).
inline constexpr size_t kAtdFirstChunkSamples = 5360;  // 5120 + 240 overhang
inline constexpr size_t kAtdChunkSamples = 5120;       // 320 ms
inline constexpr size_t kAtdFirstChunkBytes = kAtdFirstChunkSamples * 2;
inline constexpr size_t kAtdChunkBytes = kAtdChunkSamples * 2;

struct AtdCapabilities {
  bool reachable = false;
  bool denoise = false;
  bool neural_speaker = false;
  float speaker_default_threshold = 0.50f;
};

struct AtdStepResult {
  std::string session_id;
  uint64_t generation = 0;
  size_t chunk_end_abs = 0;
  bool playing_when_sent = false;
  bool ok = false;
  bool need_reset = false;
  std::string decoded_token;
  std::string raw_token;
  double step_ms = 0.0;
  double denoise_ms = 0.0;
  std::string clean_audio;
  bool barge_in_rejected = false;
  bool has_speaker_score = false;
  float speaker_score = 0.0f;
  float speaker_threshold = 0.50f;
  std::string error;
};

class AtdClient {
 public:
  using ResultCallback = std::function<void(AtdStepResult)>;

  AtdClient() = default;
  ~AtdClient() { stop(); }

  AtdClient(const AtdClient&) = delete;
  AtdClient& operator=(const AtdClient&) = delete;

  bool start(std::string endpoint, ResultCallback on_result) {
    if (endpoint.empty()) return false;
    stop();
    endpoint_ = std::move(endpoint);
    on_result_ = std::move(on_result);
    stopping_.store(false, std::memory_order_release);
    worker_ = std::thread([this] { run(); });
    return true;
  }

  void stop() {
    stopping_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto& t : queue_) {
        if (t.sync_promise) {
          Value::Map err;
          err["ok"] = Value(false);
          err["error"] = Value("atd client stopped");
          t.sync_promise->set_value(Value(std::move(err)));
        }
      }
      queue_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  AtdCapabilities probe_capabilities(int timeout_ms = 1200) {
    AtdCapabilities caps;
    Value::Map req;
    req["op"] = Value("health");
    const Value rep = call_sync(std::move(req), timeout_ms);
    if (!rep.is_map()) return caps;
    const Value* ok = rep.find("ok");
    if (!ok || !ok->is_bool() || !ok->as_bool()) return caps;
    caps.reachable = true;
    if (const Value* d = rep.find("denoise"); d && d->is_bool()) {
      caps.denoise = d->as_bool();
    }
    if (const Value* ns = rep.find("neural_speaker"); ns && ns->is_bool()) {
      caps.neural_speaker = ns->as_bool();
    }
    if (const Value* th = rep.find("speaker_default_threshold");
        th && (th->is_float() || th->is_int())) {
      caps.speaker_default_threshold = static_cast<float>(th->as_double());
    }
    return caps;
  }

  bool enroll_speaker_sync(const std::string& session_id,
                           const std::string& pcm16, bool has_threshold,
                           float threshold, float& out_threshold,
                           std::string& out_error, int timeout_ms = 2000) {
    Value::Map req;
    req["op"] = Value("enroll_speaker");
    req["session_id"] = Value(session_id);
    req["audio"] = Value::bin(pcm16);
    if (has_threshold) req["threshold"] = Value(static_cast<double>(threshold));
    const Value rep = call_sync(std::move(req), timeout_ms);
    if (!rep.is_map()) {
      out_error = "neural speaker service unavailable";
      return false;
    }
    const Value* ok = rep.find("ok");
    if (!ok || !ok->is_bool() || !ok->as_bool()) {
      const Value* err = rep.find("error");
      out_error = (err && err->is_str()) ? err->as_str()
                                         : "neural speaker enrollment failed";
      return false;
    }
    if (const Value* th = rep.find("threshold");
        th && (th->is_float() || th->is_int())) {
      out_threshold = static_cast<float>(th->as_double());
    }
    return true;
  }

  bool clear_speaker_sync(const std::string& session_id,
                          int timeout_ms = 1200) {
    Value::Map req;
    req["op"] = Value("clear_speaker");
    req["session_id"] = Value(session_id);
    const Value rep = call_sync(std::move(req), timeout_ms);
    if (!rep.is_map()) return false;
    const Value* ok = rep.find("ok");
    return ok && ok->is_bool() && ok->as_bool();
  }

  bool verify_speaker_sync(const std::string& session_id,
                           const std::string& pcm16,
                           duplex::SpeakerMatch& out_match,
                           int timeout_ms = 2000) {
    Value::Map req;
    req["op"] = Value("verify_speaker");
    req["session_id"] = Value(session_id);
    req["audio"] = Value::bin(pcm16);
    const Value rep = call_sync(std::move(req), timeout_ms);
    if (!rep.is_map()) return false;
    const Value* ok = rep.find("ok");
    if (!ok || !ok->is_bool() || !ok->as_bool()) return false;
    if (const Value* acc = rep.find("accepted"); acc && acc->is_bool()) {
      out_match.accepted = acc->as_bool();
    }
    if (const Value* sc = rep.find("score");
        sc && (sc->is_float() || sc->is_int())) {
      out_match.score = static_cast<float>(sc->as_double());
    }
    if (const Value* th = rep.find("threshold");
        th && (th->is_float() || th->is_int())) {
      out_match.threshold = static_cast<float>(th->as_double());
    }
    return true;
  }

  void enqueue_reset(const std::string& session_id, uint64_t generation) {
    Task t;
    t.kind = Task::Kind::kReset;
    t.session_id = session_id;
    t.generation = generation;
    push_task(std::move(t));
  }

  void enqueue_step(const std::string& session_id, uint64_t generation,
                    size_t chunk_end_abs, std::string pcm16_bytes,
                    bool playing) {
    Task t;
    t.kind = Task::Kind::kStep;
    t.session_id = session_id;
    t.generation = generation;
    t.chunk_end_abs = chunk_end_abs;
    t.pcm16 = std::move(pcm16_bytes);
    t.playing = playing;
    push_task(std::move(t));
  }

  const std::string& endpoint() const { return endpoint_; }

 private:
  struct Task {
    enum class Kind { kStep, kReset, kSync };
    Kind kind = Kind::kStep;
    std::string session_id;
    uint64_t generation = 0;
    size_t chunk_end_abs = 0;
    std::string pcm16;
    bool playing = false;
    Value sync_req;
    std::shared_ptr<std::promise<Value>> sync_promise;
  };

  static constexpr size_t kMaxQueuedTasks = 64;

  Value call_sync(Value::Map req_map, int timeout_ms) {
    if (stopping_.load(std::memory_order_acquire) || !worker_.joinable()) {
      return Value{};
    }
    auto prom = std::make_shared<std::promise<Value>>();
    auto fut = prom->get_future();
    Task t;
    t.kind = Task::Kind::kSync;
    t.sync_req = Value(std::move(req_map));
    t.sync_promise = prom;
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_front(std::move(t));
    }
    cv_.notify_one();
    if (fut.wait_for(std::chrono::milliseconds(timeout_ms)) !=
        std::future_status::ready) {
      return Value{};
    }
    return fut.get();
  }

  void push_task(Task task) {
    if (stopping_.load(std::memory_order_acquire)) return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (queue_.size() >= kMaxQueuedTasks &&
          queue_.front().kind != Task::Kind::kSync) {
        queue_.pop_front();
      }
      queue_.push_back(std::move(task));
    }
    cv_.notify_one();
  }

  void* open_socket(void* ctx) {
    void* sock = zmq_socket(ctx, ZMQ_REQ);
    if (!sock) return nullptr;
    const int linger = 0;
    const int rcvtimeo = 1500;
    const int sndtimeo = 1000;
    zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(sock, ZMQ_RCVTIMEO, &rcvtimeo, sizeof(rcvtimeo));
    zmq_setsockopt(sock, ZMQ_SNDTIMEO, &sndtimeo, sizeof(sndtimeo));
    if (zmq_connect(sock, endpoint_.c_str()) != 0) {
      zmq_close(sock);
      return nullptr;
    }
    return sock;
  }

  void run() {
    void* ctx = zmq_ctx_new();
    void* sock = open_socket(ctx);
    while (!stopping_.load(std::memory_order_acquire)) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] {
          return stopping_.load(std::memory_order_acquire) || !queue_.empty();
        });
        if (stopping_.load(std::memory_order_acquire)) break;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      if (!sock) sock = open_socket(ctx);
      if (!sock) {
        if (task.sync_promise) task.sync_promise->set_value(Value{});
        continue;
      }

      std::string encoded;
      if (task.kind == Task::Kind::kSync) {
        encoded = pack(task.sync_req);
      } else {
        Value::Map req;
        req["op"] = Value(task.kind == Task::Kind::kReset ? "reset" : "step");
        req["session_id"] = Value(task.session_id);
        if (task.kind == Task::Kind::kStep) {
          req["playing"] = Value(task.playing);
          req["audio"] = Value::bin(std::move(task.pcm16));
        }
        encoded = pack(Value(std::move(req)));
      }

      if (zmq_send(sock, encoded.data(), encoded.size(), 0) < 0) {
        zmq_close(sock);
        sock = nullptr;
        if (task.sync_promise) task.sync_promise->set_value(Value{});
        continue;
      }

      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int rc = zmq_msg_recv(&msg, sock, 0);
      if (rc < 0) {
        zmq_msg_close(&msg);
        zmq_close(sock);
        sock = nullptr;
        if (task.sync_promise) {
          task.sync_promise->set_value(Value{});
        } else if (task.kind == Task::Kind::kStep && on_result_) {
          AtdStepResult res;
          res.session_id = task.session_id;
          res.generation = task.generation;
          res.chunk_end_abs = task.chunk_end_abs;
          res.playing_when_sent = task.playing;
          res.ok = false;
          res.need_reset = true;
          res.error = "atd recv timeout";
          on_result_(std::move(res));
        }
        continue;
      }
      const std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                            zmq_msg_size(&msg));
      zmq_msg_close(&msg);

      if (task.kind == Task::Kind::kSync) {
        Value parsed;
        try {
          parsed = unpack(raw);
        } catch (...) {
        }
        if (task.sync_promise) task.sync_promise->set_value(std::move(parsed));
        continue;
      }
      if (task.kind == Task::Kind::kReset || !on_result_) continue;

      AtdStepResult res;
      res.session_id = task.session_id;
      res.generation = task.generation;
      res.chunk_end_abs = task.chunk_end_abs;
      res.playing_when_sent = task.playing;
      try {
        const Value reply = unpack(raw);
        if (reply.is_map()) {
          if (const Value* ok = reply.find("ok"); ok && ok->is_bool()) {
            res.ok = ok->as_bool();
          }
          if (const Value* nr = reply.find("need_reset");
              nr && nr->is_bool()) {
            res.need_reset = nr->as_bool();
          }
          if (const Value* dt = reply.find("decoded_token");
              dt && dt->is_str()) {
            res.decoded_token = dt->as_str();
          }
          if (const Value* rt = reply.find("raw_token"); rt && rt->is_str()) {
            res.raw_token = rt->as_str();
          }
          if (const Value* ms = reply.find("step_ms");
              ms && (ms->is_float() || ms->is_int())) {
            res.step_ms = ms->as_double();
          }
          if (const Value* dms = reply.find("denoise_ms");
              dms && (dms->is_float() || dms->is_int())) {
            res.denoise_ms = dms->as_double();
          }
          if (const Value* ca = reply.find("clean_audio"); ca && ca->is_bin()) {
            res.clean_audio = ca->as_bin();
          }
          if (const Value* br = reply.find("barge_in_rejected");
              br && br->is_bool()) {
            res.barge_in_rejected = br->as_bool();
          }
          if (const Value* sc = reply.find("speaker_score");
              sc && (sc->is_float() || sc->is_int())) {
            res.has_speaker_score = true;
            res.speaker_score = static_cast<float>(sc->as_double());
          }
          if (const Value* th = reply.find("speaker_threshold");
              th && (th->is_float() || th->is_int())) {
            res.speaker_threshold = static_cast<float>(th->as_double());
          }
          if (const Value* err = reply.find("error"); err && err->is_str()) {
            res.error = err->as_str();
          }
        }
      } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
      }
      on_result_(std::move(res));
    }
    if (sock) zmq_close(sock);
    if (ctx) zmq_ctx_term(ctx);
  }

  std::string endpoint_;
  ResultCallback on_result_;
  std::atomic<bool> stopping_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Task> queue_;
  std::thread worker_;
};

}  // namespace umminfer::serve_detail
