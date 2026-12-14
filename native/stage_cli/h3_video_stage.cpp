// SPDX-License-Identifier: Apache-2.0
// h3-video kind: 100% pure C++/CUDA MiniMax-H3 Video+Audio (shared Qwen3VL-32B
// + 3-modality 50L H3VideoDiT w/ Hopper VEC128 FP8 + 36L 3D ViT Video VAE +
// BigVGAN Stereo 32 kHz Audio VAE) behind the single strongly-typed Stage
// protocol. Emits the exact same video_result artifact map as video_stage.cpp.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "h3/engine.hpp"
#include "h3_video/video_engine.hpp"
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

void require_h3_video_paths(const std::string& model_dir) {
  const std::filesystem::path root(model_dir);
  for (const char* rel :
       {"tokenizer", "text_encoder", "transformer", "vae", "audio_vae"}) {
    std::error_code ec;
    if (!std::filesystem::exists(root / rel, ec)) {
      throw std::runtime_error("h3-video missing required path '" +
                               (root / rel).string() + "'");
    }
  }
}

std::string read_file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read generated video: " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

const char* compiled_kind() { return "h3-video"; }

const char* stage_usage_flags() {
  return "[--text-gpu N] [--dit-gpu2 N] [--dit-gpus 0,1,2,3] [--steps N] "
         "[--fp8 0|1] [--teacache F] [--size WxH] "
         "[--kernel-reload-endpoint EP] ";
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
  if (key == "steps") {
    options.steps = parse_stage_int(value, "--steps");
    return true;
  }
  if (key == "fp8") {
    options.h3_fp8 = parse_bool_flag(value, "--fp8");
    return true;
  }
  if (key == "teacache") {
    options.video_teacache_thresh =
        parse_stage_float_range(value, "--teacache", 0.0f, 1.0f);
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
  require_h3_video_paths(options.model_dir);
  const std::string model_dir = options.model_dir;
  const int gpu = options.gpu;
  const int text_gpu = options.text_gpu >= 0 ? options.text_gpu : -1;
  const int dit_gpu2 = options.dit_gpu2;
  const std::vector<int> dit_gpus =
      options.tp_gpus.empty()
          ? std::vector<int>{}
          : h3::parse_dit_gpus_flag(options.tp_gpus, "--dit-gpus");
  const bool fp8 = options.h3_fp8;
  const int default_steps = options.steps > 0 ? options.steps : 20;
  const float teacache_thresh = options.video_teacache_thresh;

  auto engine = std::make_shared<h3_video::H3VideoResidentEngine>(
      model_dir, gpu, text_gpu, fp8, /*prompt_cache_capacity=*/16, dit_gpu2,
      dit_gpus);
  auto engine_mu = std::make_shared<std::mutex>();
  std::shared_ptr<StageKernelReloadServer<h3_video::H3VideoResidentEngine>>
      reload_server;
  if (!options.kernel_reload_endpoint.empty()) {
    reload_server = std::make_shared<
        StageKernelReloadServer<h3_video::H3VideoResidentEngine>>(
        engine, engine_mu, "h3-video", options.kernel_reload_endpoint,
        [gpu] { (void)cudaSetDevice(gpu); });
  }

  return [engine, engine_mu, reload_server, model_dir, gpu, text_gpu, dit_gpu2,
          dit_gpus, fp8, default_steps, teacache_thresh](const Value& work,
                                               const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    }
    AbortTracker tracker(aborted);
    if (tracker()) {
      log_stage_abort("h3-video", fp8 ? "fp8" : "bf16", req_id, "before_render",
                      tracker, started);
      throw RequestAborted("aborted before h3-video render");
    }

    const VideoWork input = parse_video_work(
        work, /*default_width=*/512, /*default_height=*/288,
        /*spatial_align=*/32, /*default_seconds=*/1, /*max_seconds=*/10,
        /*default_fps=*/24, /*max_frames=*/124, /*temporal_stride=*/1,
        default_steps, /*max_steps=*/100);

    const std::filesystem::path tmp_mp4 =
        std::filesystem::temp_directory_path() /
        ("umminfer_h3_video_" + std::to_string(epoch_millis()) + ".mp4");
    h3_video::H3VideoParams params;
    params.model_dir = model_dir;
    params.prompt = input.prompt;
    params.out_mp4_path = tmp_mp4.string();
    params.width = input.width;
    params.height = input.height;
    params.frames = input.num_frames > 0 ? input.num_frames : 22;
    params.steps = input.steps > 0 ? input.steps : default_steps;
    params.seed = input.has_seed ? input.seed : 42ULL;
    params.fp8 = fp8;
    params.gpu = gpu;
    params.text_gpu = text_gpu;
    params.dit_gpu2 = dit_gpu2;
    params.dit_gpus = dit_gpus;
    params.teacache_thresh = teacache_thresh;

    // FL2VA first-frame anchor. parse_video_work already validated the
    // image/SHA boundary; pass the provenance through so the resident engine
    // re-verifies fail-closed at the native boundary.
    params.first_frame_bytes = input.init_image_bytes;
    // Match parse_video_work's envelope unwrap so a wrapped {"inputs": {...}}
    // request still carries the anchor provenance to the engine re-check.
    const Value& anchor_src = unwrap_inputs(work);
    if (const Value* explicit_anchor = anchor_src.find("anchor_explicit");
        explicit_anchor != nullptr && explicit_anchor->is_bool()) {
      params.anchor_explicit = explicit_anchor->as_bool();
    }
    if (const Value* anchor_sha = anchor_src.find("anchor_sha256");
        anchor_sha != nullptr && anchor_sha->is_str()) {
      params.anchor_sha256 = anchor_sha->as_str();
    }
    if (params.anchor_explicit && params.first_frame_bytes.empty()) {
      throw ProtocolError("explicit I2V anchor requires video.image bytes");
    }

    h3_video::H3VideoTimings timings{};
    std::string mp4_bytes;
    try {
      {
        std::lock_guard<std::mutex> lock(*engine_mu);
        engine->generate(params, &timings);
      }
      mp4_bytes = read_file_bytes(tmp_mp4);
    } catch (...) {
      std::error_code ec;
      std::filesystem::remove(tmp_mp4, ec);
      throw;
    }
    std::error_code ec;
    std::filesystem::remove(tmp_mp4, ec);

    if (tracker()) {
      log_stage_abort("h3-video", fp8 ? "fp8" : "bf16", req_id, "after_render",
                      tracker, started);
      throw RequestAborted("aborted during h3-video render");
    }

    const int frames =
        timings.resolved_frames > 0 ? timings.resolved_frames : params.frames;
    const double seconds = static_cast<double>(frames) / 24.0;
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "h3-video request prec=" << (fp8 ? "fp8" : "bf16")
              << " request_id=" << req_id << " i2v="
              << (input.init_image_bytes.empty() ? 0 : 1)
              << " anchor_explicit=" << (params.anchor_explicit ? 1 : 0)
              << " size=" << params.width << "x"
              << params.height << " frames=" << frames << " steps=" << params.steps
              << " dit_evals=" << timings.dit_evals
              << " prompt_cache_hit=" << (timings.prompt_cache_hit ? 1 : 0)
              << " mp4_bytes=" << mp4_bytes.size()
              << " dit_ms=" << timings.dit_ms
              << " video_vae_ms=" << timings.video_vae_ms
              << " vae_encode_ms=" << timings.vae_encode_ms
              << " audio_vae_ms=" << timings.audio_vae_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    return video_result(std::move(mp4_bytes), params.width, params.height, 24,
                        frames, seconds, params.seed, params.steps,
                        "MiniMax-H3", "native", fp8 ? "cuda-fp8" : "cuda-bf16",
                        static_cast<double>(timings.dit_ms),
                        static_cast<double>(timings.mux_ms));
  };
}

}  // namespace umminfer::stage
