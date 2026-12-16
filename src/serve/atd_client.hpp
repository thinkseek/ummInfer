// SPDX-License-Identifier: Apache-2.0
// Async ZMQ REQ/REP client for the pure C++/CUDA Fish Audio Realtime1-Mini ATD
// semantic turn-detection stage (`umm-native-stage-atd`).
//
// Runs on a single dedicated worker thread so the libwebsockets realtime event
// loop never blocks on GPU inference (~14.3 ms per 320 ms chunk). Results are
// delivered via a thread-safe callback that wakes the lws poll loop.
#pragma once

#include <zmq.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "umminfer/proto/wire.hpp"

namespace umminfer::serve_detail {

// Fish Audio Realtime1-Mini ATD framing contract (16 kHz mono PCM16).
inline constexpr size_t kAtdFirstChunkSamples = 5360;  // 5120 + 240 overhang
inline constexpr size_t kAtdChunkSamples = 5120;       // 320 ms
inline constexpr size_t kAtdFirstChunkBytes = kAtdFirstChunkSamples * 2;
inline constexpr size_t kAtdChunkBytes = kAtdChunkSamples * 2;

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
      queue_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void enqueue_reset(const std::string& session_id, uint64_t generation) {
    Task t;
    t.is_reset = true;
    t.session_id = session_id;
    t.generation = generation;
    push_task(std::move(t));
  }

  void enqueue_step(const std::string& session_id, uint64_t generation,
                    size_t chunk_end_abs, std::string pcm16_bytes,
                    bool playing) {
    Task t;
    t.is_reset = false;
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
    bool is_reset = false;
    std::string session_id;
    uint64_t generation = 0;
    size_t chunk_end_abs = 0;
    std::string pcm16;
    bool playing = false;
  };

  static constexpr size_t kMaxQueuedTasks = 64;

  void push_task(Task task) {
    if (stopping_.load(std::memory_order_acquire)) return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      // Bound queue under overload so audio stays real-time.
      if (queue_.size() >= kMaxQueuedTasks) queue_.pop_front();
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
      if (!sock) continue;

      Value::Map req;
      req["op"] = Value(task.is_reset ? "reset" : "step");
      req["session_id"] = Value(task.session_id);
      if (!task.is_reset) {
        req["playing"] = Value(task.playing);
        req["audio"] = Value::bin(std::move(task.pcm16));
      }
      const std::string encoded = pack(Value(std::move(req)));
      if (zmq_send(sock, encoded.data(), encoded.size(), 0) < 0) {
        // REQ socket state machine is dirty after a failed send/recv; recreate.
        zmq_close(sock);
        sock = nullptr;
        continue;
      }

      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int rc = zmq_msg_recv(&msg, sock, 0);
      if (rc < 0) {
        zmq_msg_close(&msg);
        zmq_close(sock);
        sock = nullptr;
        if (!task.is_reset && on_result_) {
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

      if (task.is_reset || !on_result_) continue;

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
