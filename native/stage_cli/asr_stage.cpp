// SPDX-License-Identifier: Apache-2.0
// ASR kind: Qwen3-ASR 0.6B behind the Stage protocol.
//
// Cancellation: the Coordinator broadcast aborts the request record and the
// stage settles it as failed immediately; the accepted AsrEngine exposes no
// per-token abort hook, so an in-flight decode runs to its own end and its
// result is discarded. Modifying native/umm_asr_native is out of scope here.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "firered_asr2/engine.hpp"
#include "kernel_reload_server.hpp"
#include "stage_common.hpp"
#include "stage_kind.hpp"
#include "umm_asr_native/engine.hpp"
#include "umm_asr_native/feature_frontend.hpp"
#include "umm_asr_native/tokenizer.hpp"

namespace umminfer::stage {
namespace {

constexpr int kDefaultMaxNewTokens = 256;

}  // namespace

const char* compiled_kind() { return "asr"; }

const char* stage_usage_flags() {
  return "[--max-new-tokens N] [--kernel-reload-endpoint EP] ";
}

bool parse_stage_flag(const std::string& key, const std::string& value,
                      StageOptions& options) {
  if (key == "max-new-tokens") {
    options.max_new_tokens = parse_stage_int(value, "--max-new-tokens");
    return true;
  }
  if (key == "kernel-reload-endpoint") {
    options.kernel_reload_endpoint = value;
    return true;
  }
  return false;
}

CancellableComputeFn make_compute(const StageOptions& options) {
  const int max_new_tokens =
      options.max_new_tokens > 0 ? options.max_new_tokens : kDefaultMaxNewTokens;
  const int gpu = options.gpu;
  auto tokenizer =
      std::make_shared<native::QwenTokenizer>(options.model_dir + "/vocab.json");

  // Single strongly-typed ASR dispatch: FireRedASR2-LLM (8.3B pure C++/CUDA)
  // when manifest.json declares firered_asr2_llm_native_v1, else Qwen3-ASR.
  if (firered_asr2::FireRedAsr2Engine::is_firered_asr2_dir(options.model_dir)) {
    auto engine = std::make_shared<firered_asr2::FireRedAsr2Engine>(
        options.model_dir, gpu);
    auto engine_mu = std::make_shared<std::mutex>();
    std::cerr << "asr backend=firered_asr2_llm_native_v1 model="
              << options.model_dir << " gpu=" << gpu << "\n";
    return [engine, engine_mu, tokenizer, max_new_tokens, gpu](
               const Value& work, const AbortCheck& aborted) {
      const auto started = std::chrono::steady_clock::now();
      const std::string req_id = bound_request_id();
      if (cudaSetDevice(gpu) != cudaSuccess) {
        throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) +
                            ") failed");
      }
      AbortTracker tracker(aborted);
      const AsrWork input = parse_asr_work(work);
      std::vector<int> ids;
      try {
        std::lock_guard<std::mutex> lock(*engine_mu);
        ids = engine->transcribe_tokens(input.samples, max_new_tokens,
                                        [&tracker] { return tracker(); });
      } catch (const firered_asr2::RequestAborted& error) {
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started);
        std::cerr << "asr request aborted request_id=" << req_id
                  << " boundary=\"" << error.what() << "\""
                  << " abort_epoch_ms=" << tracker.detected_epoch_ms()
                  << " exit_epoch_ms=" << epoch_millis()
                  << " compute_ms=" << elapsed.count() << "\n";
        throw RequestAborted(error.what());
      }
      const int generated = static_cast<int>(ids.size());
      const std::string text = tokenizer->decode(ids);
      const auto elapsed =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - started);
      std::cerr << "asr request backend=firered_asr2 request_id=" << req_id
                << " audio_samples=" << input.samples.size()
                << " generated_tokens=" << generated
                << " chars=" << text.size()
                << " elapsed_ms=" << elapsed.count()
                << " text=\"" << text << "\"\n";
      return asr_result(text, generated,
                        generated >= max_new_tokens ? "length" : "stop");
    };
  }

  auto engine = std::make_shared<native::AsrEngine>(options.model_dir, gpu);
  auto engine_mu = std::make_shared<std::mutex>();
  auto frontend = std::make_shared<native::WhisperMel>();

  std::shared_ptr<StageKernelReloadServer<native::AsrEngine>> reload_server;
  if (!options.kernel_reload_endpoint.empty()) {
    reload_server =
        std::make_shared<StageKernelReloadServer<native::AsrEngine>>(
            engine, engine_mu, "asr", options.kernel_reload_endpoint,
            [gpu] { (void)cudaSetDevice(gpu); });
  }

  return [engine, engine_mu, reload_server, tokenizer, frontend, max_new_tokens,
          gpu](const Value& work, const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    // The compute function runs on the Stage scheduler thread, whose CUDA
    // current device defaults to 0. The engine's buffers belong to --gpu.
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    }
    AbortTracker tracker(aborted);
    const AsrWork input = parse_asr_work(work);
    const native::MelFeatures mel = frontend->compute(input.samples);
    std::vector<int> ids;
    try {
      std::lock_guard<std::mutex> lock(*engine_mu);
      ids = engine->transcribe_tokens(mel, max_new_tokens,
                                      [&tracker] { return tracker(); });
    } catch (const native::RequestAborted& error) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - started);
      std::cerr << "asr request aborted request_id=" << req_id
                << " boundary=\"" << error.what() << "\""
                << " abort_epoch_ms=" << tracker.detected_epoch_ms()
                << " exit_epoch_ms=" << epoch_millis()
                << " compute_ms=" << elapsed.count() << "\n";
      throw RequestAborted(error.what());
    }
    const int generated = static_cast<int>(ids.size());
    // Strip the official Qwen3-ASR metadata prefix ("language <Name><asr_text>")
    // cleanly up through <asr_text> (handles multi-token language names too).
    auto asr_it = std::find(ids.begin(), ids.end(), native::QwenTokenizer::kAsrText);
    if (asr_it != ids.end()) {
      ids.erase(ids.begin(), asr_it + 1);
    } else if (ids.size() >= 2 && ids[0] == native::QwenTokenizer::kLanguage) {
      ids.erase(ids.begin(), ids.begin() + 2);
    }
    const std::string text = tokenizer->decode(ids);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "asr request request_id=" << req_id
              << " audio_samples=" << input.samples.size()
              << " generated_tokens=" << generated << " chars=" << text.size()
              << " elapsed_ms=" << elapsed.count()
              << " text=\"" << text << "\"\n";
    return asr_result(text, generated,
                      generated >= max_new_tokens ? "length" : "stop");
  };
}

}  // namespace umminfer::stage
