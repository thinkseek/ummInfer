// SPDX-License-Identifier: Apache-2.0
// h3-image kind: 100% pure C++/CUDA MiniMax-H3-Image (Qwen3VL-32B + 50-layer
// H3DiT + 24-layer Transformer VAE) behind the single strongly-typed Stage
// protocol. Emits the exact same image_result artifact map as image_stage.cpp.
#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "h3/engine.hpp"
#include "stage_common.hpp"
#include "stage_kind.hpp"

namespace umminfer::stage {
namespace {

bool parse_bool_flag(const std::string& value, const char* option) {
  if (value == "1" || value == "true" || value == "on") return true;
  if (value == "0" || value == "false" || value == "off") return false;
  throw std::runtime_error(std::string("invalid ") + option + ": " + value);
}

void require_h3_paths(const std::string& model_dir) {
  const std::filesystem::path root(model_dir);
  for (const char* rel :
       {"tokenizer", "text_encoder", "transformer_diffusers", "vae_diffusers"}) {
    std::error_code ec;
    if (!std::filesystem::exists(root / rel, ec)) {
      throw std::runtime_error("h3-image missing required path '" +
                               (root / rel).string() + "'");
    }
  }
}

}  // namespace

const char* compiled_kind() { return "h3-image"; }

const char* stage_usage_flags() {
  return "[--text-gpu N] [--fp8 0|1] [--size WxH] ";
}

bool parse_stage_flag(const std::string& key, const std::string& value,
                      StageOptions& options) {
  if (key == "text-gpu") {
    options.text_gpu = parse_stage_int(value, "--text-gpu");
    return true;
  }
  if (key == "fp8") {
    options.h3_fp8 = parse_bool_flag(value, "--fp8");
    return true;
  }
  if (key == "size") {
    options.image_size = value;
    return true;
  }
  return false;
}

CancellableComputeFn make_compute(const StageOptions& options) {
  require_h3_paths(options.model_dir);
  const int gpu = options.gpu;
  const int text_gpu = options.text_gpu >= 0 ? options.text_gpu : gpu;
  auto engine = std::make_shared<h3::H3ResidentEngine>(
      options.model_dir, gpu, text_gpu, options.h3_fp8);
  const bool fp8 = options.h3_fp8;

  return [engine, gpu, fp8](const Value& work, const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    }
    AbortTracker tracker(aborted);
    if (tracker()) {
      log_stage_abort("h3-image", fp8 ? "fp8" : "bf16", req_id, "before_render",
                      tracker, started);
      throw RequestAborted("aborted before h3-image render");
    }
    const ImageWork input = parse_image_work(work);
    const int width = input.width > 0 ? input.width : 1024;
    const int height = input.height > 0 ? input.height : 1024;
    h3::H3Timings timings{};
    std::string png =
        engine->generate_png(input.prompt, width, height, input.seed, &timings);
    if (tracker()) {
      log_stage_abort("h3-image", fp8 ? "fp8" : "bf16", req_id, "after_render",
                      tracker, started);
      throw RequestAborted("aborted during h3-image render");
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "h3-image request prec=" << (fp8 ? "fp8" : "bf16")
              << " request_id=" << req_id << " size=" << width << "x" << height
              << " steps=6 seed=" << input.seed << " png_bytes=" << png.size()
              << " encode_ms=" << timings.encode_ms
              << " denoise_ms=" << timings.denoise_ms
              << " vae_ms=" << timings.vae_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    return image_result(std::move(png), width, height, input.seed, 6,
                        static_cast<double>(timings.denoise_ms));
  };
}

}  // namespace umminfer::stage
