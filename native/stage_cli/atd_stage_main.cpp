// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Full-Duplex Audio Front-End + Fish Audio Realtime1-Mini ATD
// stage daemon (`umm-native-stage-atd`).
//
// Serves streaming 320 ms semantic turn-detection chunks + optional real-time
// causal GTCRN DNS3 speech enhancement (`--denoise-model`) + optional 3D-Speaker
// CAM++ 192-dim neural speaker verification & pre-barge-in gate
// (`--speaker-model`) over one dedicated ZMQ REP MsgPack endpoint.
#include <cuda_runtime.h>
#include <zmq.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "campplus_verifier.hpp"
#include "fish_atd_audio.hpp"
#include "fish_atd_engine.hpp"
#include "gtcrn_denoiser.hpp"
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

void decode_pcm16_to_f32(const std::string& bytes, std::vector<float>& out) {
  const size_t n = bytes.size() / 2;
  out.resize(n);
  constexpr float kScale = 1.0f / 32768.0f;
  for (size_t i = 0; i < n; ++i) {
    const auto lo = static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2]));
    const auto hi =
        static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2 + 1]));
    const auto s16 = static_cast<int16_t>(lo | (hi << 8));
    out[i] = static_cast<float>(s16) * kScale;
  }
}

std::string encode_f32_to_pcm16(const std::vector<float>& samples) {
  std::string out(samples.size() * 2, '\0');
  for (size_t i = 0; i < samples.size(); ++i) {
    long v = std::lrintf(std::clamp(samples[i], -1.0f, 1.0f) * 32767.0f);
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    const auto u = static_cast<uint16_t>(static_cast<int16_t>(v));
    out[i * 2] = static_cast<char>(u & 0xff);
    out[i * 2 + 1] = static_cast<char>((u >> 8) & 0xff);
  }
  return out;
}

void print_usage(std::ostream& out) {
  out << "usage: umm-native-stage-atd --model DIR --endpoint EP "
         "[--gpu N] [--preroll N] [--denoise-model PATH] "
         "[--speaker-model PATH]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string endpoint;
  std::string denoise_model;
  std::string speaker_model;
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
    } else if (arg == "--denoise-model") {
      denoise_model = next_val("--denoise-model");
    } else if (arg == "--speaker-model") {
      speaker_model = next_val("--speaker-model");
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

    umminfer::audio_front::GtcrnDenoiser denoiser;
    if (!denoise_model.empty()) {
      denoiser.load(denoise_model);
    }

    umminfer::audio_front::CampplusVerifier speaker;
    if (!speaker_model.empty()) {
      speaker.load(speaker_model, gpu);
      // Warm up cuBLAS & CUDA kernels on GPU with a dummy 0.5 s buffer.
      std::vector<float> dummy(8000, 0.01f);
      std::array<float, umminfer::audio_front::CampplusVerifier::kEmbedDim> tmp{};
      speaker.extract_embedding(dummy.data(), dummy.size(), tmp, nullptr);
    }

    const double load_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    std::cerr << "atd stage ready model=" << model_dir << " gpu=" << gpu
              << " endpoint=" << endpoint
              << " preroll="
              << (preroll < 0 ? engine.config().preroll_chunks_default : preroll)
              << " denoise=" << (denoiser.loaded() ? 1 : 0)
              << " neural_speaker=" << (speaker.loaded() ? 1 : 0)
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
    std::string speaker_session;
    std::vector<float> pcm_f32;
    std::vector<float> clean_f32;
    // Rolling 1.28 s raw audio ring for CAM++ pre-barge-in speaker verification.
    constexpr size_t kPreBargeWindowSamples = 16000 * 128 / 100;  // 20480
    std::vector<float> raw_ring;
    raw_ring.reserve(kPreBargeWindowSamples + 6000);
    pcm_f32.reserve(fish_atd::kChunkSamples + fish_atd::kOverhang);
    clean_f32.reserve(fish_atd::kChunkSamples + fish_atd::kOverhang);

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
            out["denoise"] = umminfer::Value(denoiser.loaded());
            out["neural_speaker"] = umminfer::Value(speaker.loaded());
            out["speaker_default_threshold"] =
                umminfer::Value(static_cast<double>(
                    umminfer::audio_front::CampplusVerifier::kDefaultThreshold));
            out["chunk_samples"] =
                umminfer::Value(static_cast<int64_t>(fish_atd::kChunkSamples));
            out["first_chunk_samples"] = umminfer::Value(static_cast<int64_t>(
                fish_atd::kChunkSamples + fish_atd::kOverhang));
            reply = umminfer::Value(std::move(out));
          } else if (op == "reset") {
            engine.reset(preroll);
            if (denoiser.loaded()) denoiser.reset();
            raw_ring.clear();
            if (!session_id.empty() && session_id != speaker_session) {
              speaker.clear();
              speaker_session = session_id;
            }
            active_session = session_id;
            umminfer::Value::Map out;
            out["ok"] = umminfer::Value(true);
            reply = umminfer::Value(std::move(out));
          } else if (op == "enroll_speaker") {
            if (!speaker.loaded()) {
              reply = make_error("neural speaker model is not loaded");
            } else {
              if (const umminfer::Value* th = req.find("threshold");
                  th != nullptr && (th->is_float() || th->is_int())) {
                speaker.set_threshold(static_cast<float>(th->as_double()));
              } else {
                speaker.set_threshold(
                    umminfer::audio_front::CampplusVerifier::kDefaultThreshold);
              }
              const umminfer::Value* audio_v = req.find("audio");
              if (audio_v == nullptr || !audio_v->is_bin() ||
                  audio_v->as_bin().size() % 2 != 0) {
                reply = make_error("enroll_speaker requires even PCM16 binary");
              } else {
                std::vector<float> enroll_f32;
                decode_pcm16_to_f32(audio_v->as_bin(), enroll_f32);
                if (!speaker.enroll_f32(enroll_f32.data(), enroll_f32.size())) {
                  reply = make_error(
                      "neural speaker enrollment requires at least 0.5 s of "
                      "voiced PCM16 audio");
                } else {
                  speaker_session = session_id;
                  umminfer::Value::Map out;
                  out["ok"] = umminfer::Value(true);
                  out["threshold"] =
                      umminfer::Value(static_cast<double>(speaker.threshold()));
                  reply = umminfer::Value(std::move(out));
                }
              }
            }
          } else if (op == "clear_speaker") {
            speaker.clear();
            speaker_session = session_id;
            umminfer::Value::Map out;
            out["ok"] = umminfer::Value(true);
            reply = umminfer::Value(std::move(out));
          } else if (op == "verify_speaker") {
            if (!speaker.loaded()) {
              reply = make_error("neural speaker model is not loaded");
            } else if (!speaker.enrolled() ||
                       (!session_id.empty() && session_id != speaker_session)) {
              umminfer::Value::Map out;
              out["ok"] = umminfer::Value(true);
              out["accepted"] = umminfer::Value(true);
              out["score"] = umminfer::Value(1.0);
              out["threshold"] =
                  umminfer::Value(static_cast<double>(speaker.threshold()));
              reply = umminfer::Value(std::move(out));
            } else {
              const umminfer::Value* audio_v = req.find("audio");
              if (audio_v == nullptr || !audio_v->is_bin() ||
                  audio_v->as_bin().size() % 2 != 0) {
                reply = make_error("verify_speaker requires even PCM16 binary");
              } else {
                std::vector<float> vf32;
                decode_pcm16_to_f32(audio_v->as_bin(), vf32);
                double sv_ms = 0.0;
                const auto m =
                    speaker.verify_f32(vf32.data(), vf32.size(), &sv_ms);
                std::cerr << "atd cam++ verify session=" << session_id
                          << " score=" << m.score << " thresh=" << m.threshold
                          << " accepted=" << (m.accepted ? 1 : 0)
                          << " ms=" << sv_ms << "\n";
                umminfer::Value::Map out;
                out["ok"] = umminfer::Value(true);
                out["accepted"] = umminfer::Value(m.accepted);
                out["score"] = umminfer::Value(static_cast<double>(m.score));
                out["threshold"] =
                    umminfer::Value(static_cast<double>(m.threshold));
                out["verify_ms"] = umminfer::Value(sv_ms);
                reply = umminfer::Value(std::move(out));
              }
            }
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
                bool session_just_reset = false;
                if (session_id != active_session) {
                  engine.reset(preroll);
                  if (denoiser.loaded()) denoiser.reset();
                  raw_ring.clear();
                  if (!session_id.empty() && session_id != speaker_session) {
                    speaker.clear();
                    speaker_session = session_id;
                  }
                  active_session = session_id;
                  session_just_reset = true;
                }
                decode_pcm16_to_f32(bytes, pcm_f32);
                // If an active voice stream resumes right after an implicit
                // session reset with a steady-state 5120-sample (320 ms) chunk,
                // prepend 240 silent overhang samples so Fish ATD's 5360-sample
                // first-chunk contract succeeds cleanly without dropping audio.
                if (session_just_reset && pcm_f32.size() == 5120) {
                  pcm_f32.insert(pcm_f32.begin(), 240, 0.0f);
                }
                // Keep rolling 1.28 s raw audio for CAM++ pre-barge-in gate.
                raw_ring.insert(raw_ring.end(), pcm_f32.begin(), pcm_f32.end());
                if (raw_ring.size() > kPreBargeWindowSamples) {
                  raw_ring.erase(
                      raw_ring.begin(),
                      raw_ring.begin() + static_cast<std::ptrdiff_t>(
                                             raw_ring.size() -
                                             kPreBargeWindowSamples));
                }

                // 1. Optional causal GTCRN DNS3 denoising before ATD & ASR.
                double denoise_ms = 0.0;
                const float* atd_in = pcm_f32.data();
                std::string clean_pcm16;
                if (denoiser.loaded()) {
                  const auto td0 = std::chrono::steady_clock::now();
                  clean_f32.resize(pcm_f32.size());
                  denoiser.process_stream(pcm_f32.data(), clean_f32.data(),
                                          pcm_f32.size());
                  denoise_ms =
                      std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - td0)
                          .count();
                  atd_in = clean_f32.data();
                  clean_pcm16 = encode_f32_to_pcm16(clean_f32);
                }

                try {
                  const fish_atd::ChunkOutput co = engine.step(
                      atd_in, static_cast<int>(pcm_f32.size()), playing);
                  umminfer::Value::Map out;
                  out["ok"] = umminfer::Value(true);
                  out["decoded_token"] = umminfer::Value(co.decoded_token);
                  out["raw_token"] = umminfer::Value(co.raw_token);
                  out["aggregated_token"] =
                      umminfer::Value(co.aggregated_token);
                  out["step_ms"] = umminfer::Value(co.step_ms);
                  out["chunk"] =
                      umminfer::Value(static_cast<int64_t>(co.chunk));
                  if (!clean_pcm16.empty()) {
                    out["clean_audio"] =
                        umminfer::Value::bin(std::move(clean_pcm16));
                    out["denoise_ms"] = umminfer::Value(denoise_ms);
                  }

                  // 2. Pre-barge-in neural speaker gate: when AI is actively
                  // speaking and ATD fires <|user_turn_taken|>, check CAM++ on
                  // raw audio before allowing a bystander to interrupt!
                  if (playing && co.decoded_token == fish_atd::kEvTaken &&
                      speaker.loaded() && speaker.enrolled() &&
                      session_id == speaker_session &&
                      raw_ring.size() >=
                          umminfer::audio_front::CampplusVerifier::
                              kMinVerifySamples) {
                    double sv_ms = 0.0;
                    const auto match = speaker.verify_f32(
                        raw_ring.data(), raw_ring.size(), &sv_ms);
                    out["speaker_score"] =
                        umminfer::Value(static_cast<double>(match.score));
                    out["speaker_threshold"] =
                        umminfer::Value(static_cast<double>(match.threshold));
                    if (!match.accepted) {
                      out["barge_in_rejected"] = umminfer::Value(true);
                      std::cerr << "atd pre_barge_in_rejected session="
                                << session_id << " score=" << match.score
                                << " thresh=" << match.threshold
                                << " ms=" << sv_ms << "\n";
                    }
                  }
                  reply = umminfer::Value(std::move(out));
                } catch (const std::exception& step_err) {
                  engine.reset(preroll);
                  if (denoiser.loaded()) denoiser.reset();
                  raw_ring.clear();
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
