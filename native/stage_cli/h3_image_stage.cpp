// SPDX-License-Identifier: Apache-2.0
// h3-image kind: 100% pure C++/CUDA MiniMax-H3-Image (Qwen3VL-32B + 50-layer
// H3DiT + 24-layer Transformer VAE) behind the single strongly-typed Stage
// protocol. Emits the exact same image_result artifact map as image_stage.cpp.
#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "h3/engine.hpp"
#include "kernel_reload_server.hpp"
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

std::pair<int, int> parse_h3_size(const std::string& text) {
  const size_t x = text.find('x');
  if (x == std::string::npos || x == 0 || x + 1 == text.size() ||
      text.find('x', x + 1) != std::string::npos) {
    throw ProtocolError("h3-image size must be WIDTHxHEIGHT, got " + text);
  }
  const int w = parse_stage_int(text.substr(0, x), "image.size width");
  const int h = parse_stage_int(text.substr(x + 1), "image.size height");
  if (w < 256 || h < 256 || w > 2048 || h > 2048 || (w % 64) != 0 ||
      (h % 64) != 0) {
    throw ProtocolError(
        "h3-image size must be 64-aligned in [256, 2048], got " + text);
  }
  return {w, h};
}

ImageWork parse_h3_image_work(const Value& work, int default_w, int default_h) {
  const Value* inputs_ptr = work.find("inputs");
  const Value& inputs =
      (inputs_ptr != nullptr && inputs_ptr->is_map()) ? *inputs_ptr : work;
  ImageWork out;
  out.width = default_w;
  out.height = default_h;
  const Value* prompt = inputs.find("prompt");
  if (prompt == nullptr || !prompt->is_str() || prompt->as_str().empty()) {
    throw ProtocolError("h3-image inputs require a nonempty prompt");
  }
  out.prompt = prompt->as_str();
  if (const Value* seed = inputs.find("seed"); seed != nullptr) {
    if (!seed->is_int() || seed->as_int() < 0) {
      throw ProtocolError("h3-image seed must be a non-negative integer");
    }
    out.seed = static_cast<uint64_t>(seed->as_int());
  }
  if (const Value* size = inputs.find("size");
      size != nullptr && !size->is_nil()) {
    if (!size->is_str()) {
      throw ProtocolError("h3-image size must be a string");
    }
    const auto [w, h] = parse_h3_size(size->as_str());
    out.width = w;
    out.height = h;
  }
  return out;
}

// Parse optional edit reference image(s) from inputs.image / inputs.images.
// A string is a data: URL or raw base64; a binary value is raw PNG/JPEG bytes.
// Fail closed on corrupt/unsupported payloads.
std::vector<std::string> parse_h3_ref_images(const Value& work) {
  const Value* inputs_ptr = work.find("inputs");
  const Value& inputs =
      (inputs_ptr != nullptr && inputs_ptr->is_map()) ? *inputs_ptr : work;
  std::vector<std::string> refs;
  auto append_one = [&](const Value& v) {
    if (v.is_str()) {
      const std::string s = v.as_str();
      if (s.empty()) throw ProtocolError("h3-image inputs.image is empty");
      refs.push_back(s.rfind("data:", 0) == 0 ? load_image_bytes(s)
                                            : base64_decode(s));
    } else if (v.is_bin()) {
      std::string bytes = v.as_bin();
      if (bytes.empty()) throw ProtocolError("h3-image inputs.image is empty");
      refs.push_back(std::move(bytes));
    } else {
      throw ProtocolError("h3-image inputs.image must be a string or binary");
    }
  };
  if (const Value* image = inputs.find("image");
      image != nullptr && !image->is_nil()) {
    append_one(*image);
  }
  if (const Value* images = inputs.find("images");
      images != nullptr && !images->is_nil()) {
    if (!images->is_array())
      throw ProtocolError("h3-image inputs.images must be an array");
    for (const Value& v : images->as_array()) append_one(v);
  }
  return refs;
}

}  // namespace

const char* compiled_kind() { return "h3-image"; }

const char* stage_usage_flags() {
  return "[--text-gpu N] [--dit-gpu2 N] [--dit-gpus 0,1,2,3] [--fp8 0|1] "
         "[--size WxH] [--kernel-reload-endpoint EP] ";
}

bool parse_stage_flag(const std::string& key, const std::string& value,
                      StageOptions& options) {
  if (key == "text-gpu") {
    options.text_gpu = parse_stage_int(value, "--text-gpu");
    return true;
  }
  if (key == "dit-gpu2") {
    options.dit_gpu2 = parse_stage_int(value, "--dit-gpu2");
    return true;
  }
  if (key == "dit-gpus") {
    // Fail-closed syntax/shape gate; topology is validated by the engine.
    (void)h3::parse_dit_gpus_flag(value, "--dit-gpus");
    options.tp_gpus = value;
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
  if (key == "kernel-reload-endpoint") {
    options.kernel_reload_endpoint = value;
    return true;
  }
  return false;
}

CancellableComputeFn make_compute(const StageOptions& options) {
  require_h3_paths(options.model_dir);
  const int gpu = options.gpu;
  const int text_gpu = options.text_gpu >= 0 ? options.text_gpu : gpu;
  const int dit_gpu2 = options.dit_gpu2;
  const std::vector<int> dit_gpus =
      options.tp_gpus.empty()
          ? std::vector<int>{}
          : h3::parse_dit_gpus_flag(options.tp_gpus, "--dit-gpus");
  int default_w = 1024;
  int default_h = 1024;
  if (!options.image_size.empty()) {
    std::tie(default_w, default_h) = parse_h3_size(options.image_size);
  }
  auto engine = std::make_shared<h3::H3ResidentEngine>(
      options.model_dir, gpu, text_gpu, options.h3_fp8, dit_gpu2,
      /*shared_text=*/nullptr, dit_gpus);
  auto engine_mu = std::make_shared<std::mutex>();
  std::shared_ptr<StageKernelReloadServer<h3::H3ResidentEngine>> reload_server;
  if (!options.kernel_reload_endpoint.empty()) {
    reload_server =
        std::make_shared<StageKernelReloadServer<h3::H3ResidentEngine>>(
            engine, engine_mu, "h3-image", options.kernel_reload_endpoint,
            [gpu] { (void)cudaSetDevice(gpu); });
  }
  const bool fp8 = options.h3_fp8;

  return [engine, engine_mu, reload_server, gpu, fp8, default_w, default_h](
             const Value& work, const AbortCheck& aborted) {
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
    const ImageWork input = parse_h3_image_work(work, default_w, default_h);
    const int width = input.width;
    const int height = input.height;
    const std::vector<std::string> ref_images = parse_h3_ref_images(work);
    h3::H3Timings timings{};
    std::string png;
    {
      std::lock_guard<std::mutex> lock(*engine_mu);
      if (ref_images.empty()) {
        png = engine->generate_png(input.prompt, width, height, input.seed,
                                   &timings);
      } else {
        png = engine->generate_edit_png(input.prompt, ref_images, width, height,
                                        input.seed, &timings);
      }
    }
    if (tracker()) {
      log_stage_abort("h3-image", fp8 ? "fp8" : "bf16", req_id, "after_render",
                      tracker, started);
      throw RequestAborted("aborted during h3-image render");
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "h3-image request prec=" << (fp8 ? "fp8" : "bf16")
              << " request_id=" << req_id << " size=" << width << "x" << height
              << " steps=6 seed=" << input.seed
              << " edit_refs=" << ref_images.size()
              << " png_bytes=" << png.size()
              << " encode_ms=" << timings.encode_ms
              << " denoise_ms=" << timings.denoise_ms
              << " vae_ms=" << timings.vae_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    return image_result(std::move(png), width, height, input.seed, 6,
                        static_cast<double>(timings.denoise_ms));
  };
}

}  // namespace umminfer::stage
