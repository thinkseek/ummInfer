// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Fish Audio Realtime1-Mini ATD stage daemon.
//
// Serves streaming 320 ms semantic turn-detection chunks over a dedicated ZMQ
// REP MsgPack endpoint (`--endpoint ipc:///...`). Each step receives 16 kHz
// mono PCM16 bytes (5360 samples on the first chunk after reset, 5120 samples
// thereafter) plus `playing: bool` and returns the exact decoded Fish ATD
// semantic token (`<|user_turn_taken|>`, `<|user_turn_end|>`,
// `<|user_backchannel|>`, `<|background_third_party|>`, etc.).
#include <cuda_runtime.h>
#include <zmq.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fish_atd_audio.hpp"
#include "fish_atd_engine.hpp"
#include "umminfer/proto/wire.hpp"

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }

void ensure_ipc_parent(const std::string& endpoint) {
  constexpr std::string_view kPrefix = "ipc://";
  if (endpoint.rfind(kPrefix, 0) != 0) return;
  const std::filesystem::path p(endpoint.substr(kPrefix.size()));
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
}

umminfer::Value make_error(const std::string& msg, bool need_reset = false) {
  umminfer::Value::Map m;
  m["ok"] = umminfer::Value(false);
  m["error"] = umminfer::Value(msg);
  if (need_reset) m["need_reset"] = umminfer::Value(true);
  return umminfer::Value(std::move(m));
}

void print_usage(std::ostream& out) {
  out << "usage: umm-native-stage-atd --model DIR --endpoint EP "
         "[--gpu N] [--preroll N]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string endpoint;
  int gpu = 0;
  int preroll = -1;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string(flag) + " requires a value");
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      print_usage(std::cout);
      return 0;
    } else if (arg == "--model") {
      model_dir = next_val("--model");
    } else if (arg == "--endpoint") {
      endpoint = next_val("--endpoint");
    } else if (arg == "--gpu") {
      gpu = std::stoi(next_val("--gpu"));
    } else if (arg == "--preroll") {
      preroll = std::stoi(next_val("--preroll"));
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      print_usage(std::cerr);
      return 2;
    }
  }
  if (model_dir.empty() || endpoint.empty()) {
    print_usage(std::cerr);
    return 2;
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  try {
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw std::runtime_error("cudaSetDevice(" + std::to_string(gpu) +
                               ") failed");
    }
    const auto t0 = std::chrono::steady_clock::now();
    fish_atd::FishAtdEngine engine;
    engine.load(model_dir, preroll);
    engine.warmup(2);
    const double load_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    std::cerr << "atd stage ready model=" << model_dir << " gpu=" << gpu
              << " endpoint=" << endpoint
              << " preroll=" << (preroll < 0 ? engine.config().preroll_chunks_default : preroll)
              << " load_ms=" << load_ms << std::endl;

    ensure_ipc_parent(endpoint);
    void* ctx = zmq_ctx_new();
    void* sock = zmq_socket(ctx, ZMQ_REP);
    const int linger = 0;
    const int rcvtimeo = 200;
    zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_setsockopt(sock, ZMQ_RCVTIMEO, &rcvtimeo, sizeof(rcvtimeo));
    if (zmq_bind(sock, endpoint.c_str()) != 0) {
      const std::string err = zmq_strerror(zmq_errno());
      zmq_close(sock);
      zmq_ctx_term(ctx);
      throw std::runtime_error("zmq_bind(" + endpoint + ") failed: " + err);
    }

    std::string active_session;
    std::vector<float> pcm_f32;
    pcm_f32.reserve(fish_atd::kChunkSamples + fish_atd::kOverhang);

    while (!g_stop.load(std::memory_order_acquire)) {
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int rc = zmq_msg_recv(&msg, sock, 0);
      if (rc < 0) {
        zmq_msg_close(&msg);
        if (zmq_errno() == EAGAIN || zmq_errno() == EINTR) continue;
        std::cerr << "atd zmq_msg_recv error: " << zmq_strerror(zmq_errno())
                  << "\n";
        break;
      }
      const std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                            zmq_msg_size(&msg));
      zmq_msg_close(&msg);

      umminfer::Value reply;
      try {
        const umminfer::Value req = umminfer::unpack(raw);
        if (!req.is_map()) {
          reply = make_error("request must be a map");
        } else {
          const umminfer::Value* op_v = req.find("op");
          const std::string op =
              (op_v != nullptr && op_v->is_str()) ? op_v->as_str() : "";
          const umminfer::Value* sid_v = req.find("session_id");
          const std::string session_id =
              (sid_v != nullptr && sid_v->is_str()) ? sid_v->as_str() : "";

          if (op == "health") {
            umminfer::Value::Map out;
            out["ok"] = umminfer::Value(true);
            out["model"] = umminfer::Value("fish-realtime1-mini-atd");
            out["chunk_samples"] =
                umminfer::Value(static_cast<int64_t>(fish_atd::kChunkSamples));
            out["first_chunk_samples"] = umminfer::Value(static_cast<int64_t>(
                fish_atd::kChunkSamples + fish_atd::kOverhang));
            reply = umminfer::Value(std::move(out));
          } else if (op == "reset") {
            engine.reset(preroll);
            active_session = session_id;
            umminfer::Value::Map out;
            out["ok"] = umminfer::Value(true);
            reply = umminfer::Value(std::move(out));
          } else if (op == "step") {
            const umminfer::Value* audio_v = req.find("audio");
            if (audio_v == nullptr || !audio_v->is_bin()) {
              reply = make_error("step requires binary PCM16 audio");
            } else {
              const std::string& bytes = audio_v->as_bin();
              if (bytes.size() % 2 != 0) {
                reply = make_error("PCM16 byte count must be even");
              } else {
                const umminfer::Value* play_v = req.find("playing");
                const bool playing =
                    play_v != nullptr && play_v->is_bool() && play_v->as_bool();
                if (session_id != active_session) {
                  engine.reset(preroll);
                  active_session = session_id;
                }
                const size_t n = bytes.size() / 2;
                pcm_f32.resize(n);
                constexpr float kScale = 1.0f / 32768.0f;
                for (size_t i = 0; i < n; ++i) {
                  const auto lo =
                      static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2]));
                  const auto hi = static_cast<uint16_t>(
                      static_cast<uint8_t>(bytes[i * 2 + 1]));
                  const auto s16 = static_cast<int16_t>(lo | (hi << 8));
                  pcm_f32[i] = static_cast<float>(s16) * kScale;
                }
                try {
                  const fish_atd::ChunkOutput co =
                      engine.step(pcm_f32.data(), static_cast<int>(n), playing);
                  umminfer::Value::Map out;
                  out["ok"] = umminfer::Value(true);
                  out["decoded_token"] = umminfer::Value(co.decoded_token);
                  out["raw_token"] = umminfer::Value(co.raw_token);
                  out["aggregated_token"] =
                      umminfer::Value(co.aggregated_token);
                  out["step_ms"] = umminfer::Value(co.step_ms);
                  out["chunk"] = umminfer::Value(static_cast<int64_t>(co.chunk));
                  reply = umminfer::Value(std::move(out));
                } catch (const std::exception& step_err) {
                  // Sample count mismatch after restart/session switch: reset
                  // cleanly and ask caller to resync with a 5360-sample chunk.
                  engine.reset(preroll);
                  active_session.clear();
                  reply = make_error(step_err.what(), /*need_reset=*/true);
                }
              }
            }
          } else {
            reply = make_error("unsupported op: " + op);
          }
        }
      } catch (const std::exception& e) {
        reply = make_error(e.what());
      }

      const std::string encoded = umminfer::pack(reply);
      zmq_send(sock, encoded.data(), encoded.size(), 0);
    }

    zmq_close(sock);
    zmq_ctx_term(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "atd stage fatal: " << e.what() << "\n";
    return 1;
  }
}
