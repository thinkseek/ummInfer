// SPDX-License-Identifier: Apache-2.0
// Universal P3b L3 native CUDA .cubin live hot-reload ZMQ REP control server
// shared by all pure C++/CUDA flagship stages (asr, tts, inkling2, h3-image,
// h3-video). Keeps one single strongly-typed JSON wire contract matching
// tools/umminfer_kernel_iterate.py and tools/umminfer_rsi_loop.py.
#pragma once

#include <zmq.h>

#include <atomic>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "umminfer/native/hot_reload_abi.hpp"

namespace umminfer::stage {

inline bool is_safe_local_reload_endpoint(const std::string& ep) {
  return ep.rfind("ipc://", 0) == 0 || ep.rfind("tcp://127.0.0.1:", 0) == 0;
}

inline nlohmann::json hot_reload_guard_stats_json(
    const umminfer::native_hot_reload::CudaGraphGuardStats& st) {
  return nlohmann::json{
      {"replays", st.replays},
      {"captures", st.captures},
      {"guard_invalidations", st.guard_invalidations},
      {"active_logic_gen", st.active_logic_gen},
      {"active_layout_epoch", st.active_layout_epoch},
  };
}

template <typename ReloadResultT>
inline nlohmann::json hot_reload_result_json(const ReloadResultT& r) {
  return nlohmann::json{
      {"status", r.committed ? "committed" : "rejected"},
      {"committed", r.committed},
      {"logic_generation", r.logic_generation},
      {"incarnation", r.incarnation},
      {"drain_ms", r.drain_ms},
      {"load_ms", r.load_ms},
      {"total_ms", r.total_ms},
      {"sha256", r.sha256},
      {"error", r.error},
      {"weights_preserved", true},
      {"guard_stats", hot_reload_guard_stats_json(r.guard_stats)},
  };
}

// Background ZMQ REP listener exposing the universal P3b hot-reload protocol:
//   - {"op": "status"}
//   - {"op": "reload_cubin", "cubin_path": "...", "expected_sha256": "..."}
//   - {"op": "rollback"}
// All engine calls are serialized with inference through engine_mu so live
// reloads never race with in-flight GPU work or CUDA Graph capture/replay.
template <typename EngineT>
class StageKernelReloadServer {
 public:
  StageKernelReloadServer(std::shared_ptr<EngineT> engine,
                          std::shared_ptr<std::mutex> engine_mu,
                          std::string stage_name, std::string endpoint,
                          std::function<void()> on_thread_start = {})
      : engine_(std::move(engine)),
        engine_mu_(std::move(engine_mu)),
        stage_name_(std::move(stage_name)),
        endpoint_(std::move(endpoint)),
        on_thread_start_(std::move(on_thread_start)) {
    if (!engine_ || !engine_mu_) {
      throw std::runtime_error("StageKernelReloadServer requires engine and mutex");
    }
    if (!is_safe_local_reload_endpoint(endpoint_)) {
      throw std::runtime_error(
          "--kernel-reload-endpoint must use ipc:// or tcp://127.0.0.1:PORT");
    }
    if (endpoint_.rfind("ipc://", 0) == 0) {
      const size_t slash = endpoint_.rfind('/');
      if (slash != std::string::npos && slash > 6) {
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path(endpoint_.substr(6, slash - 6)), ec);
      }
    }
    ctx_ = zmq_ctx_new();
    sock_ = zmq_socket(ctx_, ZMQ_REP);
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    if (zmq_bind(sock_, endpoint_.c_str()) != 0) {
      const std::string err = zmq_strerror(zmq_errno());
      zmq_close(sock_);
      zmq_ctx_term(ctx_);
      sock_ = nullptr;
      ctx_ = nullptr;
      throw std::runtime_error("failed to bind --kernel-reload-endpoint " +
                               endpoint_ + ": " + err);
    }
    thread_ = std::thread([this] { run(); });
    std::cerr << stage_name_ << " kernel reload control plane listening on "
              << endpoint_ << std::endl;
  }

  ~StageKernelReloadServer() {
    stop_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
  }

  StageKernelReloadServer(const StageKernelReloadServer&) = delete;
  StageKernelReloadServer& operator=(const StageKernelReloadServer&) = delete;

 private:
  void run() {
    if (on_thread_start_) on_thread_start_();
    zmq_pollitem_t item{sock_, 0, ZMQ_POLLIN, 0};
    while (!stop_.load(std::memory_order_acquire)) {
      const int rc = zmq_poll(&item, 1, 50);
      if (rc <= 0 || !(item.revents & ZMQ_POLLIN)) continue;
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int n = zmq_msg_recv(&msg, sock_, 0);
      std::string body;
      if (n > 0) {
        body.assign(static_cast<const char*>(zmq_msg_data(&msg)),
                    static_cast<size_t>(n));
      }
      zmq_msg_close(&msg);

      nlohmann::json reply;
      try {
        const auto req = nlohmann::json::parse(body);
        const std::string op = req.value("op", "");
        if (op == "status") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = nlohmann::json::parse(engine_->hot_reload_status_json());
          reply["stage"] = stage_name_;
        } else if (op == "reload_cubin") {
          const std::string path = req.value("cubin_path", "");
          const std::string sha = req.value("expected_sha256", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = hot_reload_result_json(
              engine_->reload_kernels_cubin(path, sha));
          reply["stage"] = stage_name_;
        } else if (op == "rollback") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = hot_reload_result_json(engine_->rollback_kernels_cubin());
          reply["stage"] = stage_name_;
        } else {
          reply = {{"status", "rejected"},
                   {"committed", false},
                   {"stage", stage_name_},
                   {"error", "unsupported op: " + op}};
        }
      } catch (const std::exception& e) {
        reply = {{"status", "rejected"},
                 {"committed", false},
                 {"stage", stage_name_},
                 {"error", e.what()}};
      }

      const std::string out = reply.dump();
      zmq_send(sock_, out.data(), out.size(), 0);
    }
  }

  std::shared_ptr<EngineT> engine_;
  std::shared_ptr<std::mutex> engine_mu_;
  std::string stage_name_;
  std::string endpoint_;
  std::function<void()> on_thread_start_;
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace umminfer::stage
