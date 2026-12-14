// SPDX-License-Identifier: Apache-2.0
// h3-unified: one pure C++/CUDA process sharing ONE Qwen3VL-32B text encoder
// between h3::H3ResidentEngine (image) and h3_video::H3VideoResidentEngine
// (video+audio). Two Stage legs ("image"/"video") keep the Stage protocol and
// emit the same result maps as the standalone h3-image/h3-video binaries.
// The flag contract is CUDA-free (h3_unified_flag_test); runtime uses nvcc.
#ifndef UMM_H3_UNIFIED_FLAG_TEST
#include <cuda_runtime.h>
#endif
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "h3/engine.hpp"
#include "stage_kind.hpp"
namespace umminfer::stage {
const char* compiled_kind() { return "h3-unified"; }
namespace unified {
struct UnifiedConfig {
  std::string kind;  // must be explicitly "h3-unified"
  std::string image_model, video_model;
  std::string image_name = "image", video_name = "video";
  std::string image_recv, video_recv, coordinator, abort_endpoint;
  int text_gpu = -1, image_gpu = -1, video_gpu = -1;
  int image_dit_gpu2 = -1, video_dit_gpu2 = -1;
  std::string image_dit_gpus, video_dit_gpus;  // optional "0,1,2,3" CSV
  bool fp8 = false;
  // When true the image leg loads its own Qwen3-VL text tower + vision
  // encoder on image_gpu instead of sharing the text-only tower with the
  // video leg. Required for reference-image I2I edit (generate_edit_png),
  // which needs the resident vision encoder and edit text encoding.
  bool image_private_text = false;
  std::string image_size = "1024x1024", video_size = "512x288";
  int video_steps = 20;
  float teacache = 0.0f;
  // Run one representative image + I2V request before serving so first real
  // requests pay no lazy DiT/VAE graph capture, cublasLt selection, encoder
  // arena growth or weight loading. Startup time rises; single-stream TTFT
  // falls. --warmup 0 disables.
  bool warmup = true;
  int warmup_frames = 39;
  std::string image_reload, video_reload;
};
enum class FlagParse { Ok, Help, Error };
inline bool parse_bool_flag(const std::string& v, const char* opt) {
  if (v == "1" || v == "true" || v == "on") return true;
  if (v == "0" || v == "false" || v == "off") return false;
  throw std::runtime_error(std::string("invalid ") + opt + ": " + v);
}
// Same gates as h3_image_stage.cpp (64-aligned [256,2048]) and
// parse_video_work (32-aligned [128,1280]).
inline std::pair<int, int> parse_size(const std::string& text, int lo, int hi,
                                     int align, const char* label) {
  const size_t x = text.find('x');
  if (x == std::string::npos || x == 0 || x + 1 == text.size() ||
      text.find('x', x + 1) != std::string::npos)
    throw std::runtime_error(std::string(label) + " size must be WIDTHxHEIGHT: " + text);
  const int w = parse_stage_int(text.substr(0, x), "width");
  const int h = parse_stage_int(text.substr(x + 1), "height");
  if (w < lo || h < lo || w > hi || h > hi || w % align || h % align)
    throw std::runtime_error(std::string(label) + " size out of range/alignment: " + text);
  return {w, h};
}
inline bool valid_reload_endpoint(const std::string& ep) {
  return ep.rfind("ipc:///", 0) == 0 || ep.rfind("tcp://127.0.0.1:", 0) == 0;
}
inline void validate_name(const std::string& name, const char* label) {
  if (name.empty() || name.find('/') != std::string::npos || name.find(' ') != std::string::npos)
    throw std::runtime_error(std::string(label) + " must be a single path segment");
}
inline void print_usage(std::ostream& out) {
  out << "usage: umm-native-stage-h3-unified --kind h3-unified --image-model DIR --video-model DIR "
         "--image-recv-endpoint EP --video-recv-endpoint EP --coordinator-endpoint EP "
         "--abort-endpoint EP --text-gpu N --image-gpu N --video-gpu N [--image-name N] "
         "[--video-name N] [--image-dit-gpu2 N] [--video-dit-gpu2 N] "
         "[--image-dit-gpus 0,1,2,3] [--video-dit-gpus 0,1,2,3] [--fp8 0|1] "
         "[--image-size WxH] [--video-size WxH] [--video-steps N] [--teacache F] "
         "[--warmup 0|1] [--warmup-frames N] "
         "[--image-kernel-reload-endpoint EP] [--video-kernel-reload-endpoint EP] [-h|--help]\n";
}
inline FlagParse parse_unified_flags(const std::vector<std::string>& args,
                                     UnifiedConfig& cfg, std::string& error) {
  try {
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& arg = args[i];
      if (arg == "--help" || arg == "-h") return FlagParse::Help;
      if (arg.rfind("--", 0) != 0 || i + 1 >= args.size())
        throw std::runtime_error("unexpected or valueless argument: " + arg);
      const std::string key = arg.substr(2), value = args[++i];
      if (key == "kind") cfg.kind = value;
      else if (key == "image-model") cfg.image_model = value;
      else if (key == "video-model") cfg.video_model = value;
      else if (key == "image-name") cfg.image_name = value;
      else if (key == "video-name") cfg.video_name = value;
      else if (key == "image-recv-endpoint") cfg.image_recv = value;
      else if (key == "video-recv-endpoint") cfg.video_recv = value;
      else if (key == "coordinator-endpoint") cfg.coordinator = value;
      else if (key == "abort-endpoint") cfg.abort_endpoint = value;
      else if (key == "text-gpu") cfg.text_gpu = parse_stage_int(value, "--text-gpu");
      else if (key == "image-gpu") cfg.image_gpu = parse_stage_int(value, "--image-gpu");
      else if (key == "video-gpu") cfg.video_gpu = parse_stage_int(value, "--video-gpu");
      else if (key == "image-dit-gpu2") cfg.image_dit_gpu2 = parse_stage_int(value, "--image-dit-gpu2");
      else if (key == "video-dit-gpu2") cfg.video_dit_gpu2 = parse_stage_int(value, "--video-dit-gpu2");
      else if (key == "image-dit-gpus") {
        (void)h3::parse_dit_gpus_flag(value, "--image-dit-gpus");
        cfg.image_dit_gpus = value;
      }
      else if (key == "video-dit-gpus") {
        (void)h3::parse_dit_gpus_flag(value, "--video-dit-gpus");
        cfg.video_dit_gpus = value;
      }
      else if (key == "fp8") cfg.fp8 = parse_bool_flag(value, "--fp8");
      else if (key == "image-private-text")
        cfg.image_private_text = parse_bool_flag(value, "--image-private-text");
      else if (key == "image-size") { parse_size(value, 256, 2048, 64, "image"); cfg.image_size = value; }
      else if (key == "video-size") { parse_size(value, 128, 1280, 32, "video"); cfg.video_size = value; }
      else if (key == "video-steps") {
        cfg.video_steps = parse_stage_int(value, "--video-steps");
        if (cfg.video_steps < 1 || cfg.video_steps > 100)
          throw std::runtime_error("--video-steps must be in [1,100]");
      } else if (key == "teacache") cfg.teacache = parse_stage_float_range(value, "--teacache", 0.0f, 1.0f);
      else if (key == "warmup") cfg.warmup = parse_bool_flag(value, "--warmup");
      else if (key == "warmup-frames") {
        cfg.warmup_frames = parse_stage_int(value, "--warmup-frames");
        if (cfg.warmup_frames < 1 || cfg.warmup_frames > 128)
          throw std::runtime_error("--warmup-frames must be in [1,128]");
      }
      else if (key == "image-kernel-reload-endpoint") cfg.image_reload = value;
      else if (key == "video-kernel-reload-endpoint") cfg.video_reload = value;
      else throw std::runtime_error("unknown option: --" + key);
    }
    if (cfg.kind != "h3-unified")
      throw std::runtime_error("this executable implements --kind h3-unified");
    auto req = [](const std::string& v, const char* label) {
      if (v.empty()) throw std::runtime_error(std::string("missing required ") + label);
    };
    req(cfg.image_model, "--image-model"); req(cfg.video_model, "--video-model");
    req(cfg.image_recv, "--image-recv-endpoint"); req(cfg.video_recv, "--video-recv-endpoint");
    req(cfg.coordinator, "--coordinator-endpoint"); req(cfg.abort_endpoint, "--abort-endpoint");
    if (cfg.text_gpu < 0 || cfg.image_gpu < 0 || cfg.video_gpu < 0)
      throw std::runtime_error("--text-gpu/--image-gpu/--video-gpu required");
    validate_name(cfg.image_name, "--image-name"); validate_name(cfg.video_name, "--video-name");
    parse_size(cfg.image_size, 256, 2048, 64, "image");
    parse_size(cfg.video_size, 128, 1280, 32, "video");
    if (!cfg.image_reload.empty() && !valid_reload_endpoint(cfg.image_reload))
      throw std::runtime_error("--image-kernel-reload-endpoint must be ipc:/// or tcp://127.0.0.1:");
    if (!cfg.video_reload.empty() && !valid_reload_endpoint(cfg.video_reload))
      throw std::runtime_error("--video-kernel-reload-endpoint must be ipc:/// or tcp://127.0.0.1:");
    return FlagParse::Ok;
  } catch (const std::exception& e) { error = e.what(); return FlagParse::Error; }
}
}  // namespace unified
}  // namespace umminfer::stage
#ifndef UMM_H3_UNIFIED_FLAG_TEST
#include "h3/engine.hpp"
#include "h3_media_inputs.hpp"
#include "h3_video/video_engine.hpp"
#include "kernel_reload_server.hpp"
#include "request_telemetry_stage.hpp"
#include "stage_common.hpp"
namespace umminfer::stage {
namespace {
std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false); }
void ensure_ipc_parent(const std::string& endpoint) {
  if (endpoint.rfind("ipc://", 0) != 0) return;
  const size_t slash = endpoint.rfind('/');
  if (slash == std::string::npos || slash <= 6) return;
  const std::filesystem::path dir(endpoint.substr(6, slash - 6));
  std::error_code ec;
  const bool existed = std::filesystem::exists(dir, ec);
  std::filesystem::create_directories(dir, ec);
  if (!existed && !ec)
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace, ec);
}
void require_paths(const std::string& model_dir, const std::vector<const char*>& rels,
                   const char* label) {
  const std::filesystem::path root(model_dir);
  for (const char* rel : rels) {
    std::error_code ec;
    if (!std::filesystem::exists(root / rel, ec))
      throw std::runtime_error(std::string(label) + " missing '" + (root / rel).string() + "'");
  }
}
std::string read_file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read generated video: " + path.string());
  std::ostringstream ss; ss << in.rdbuf(); return ss.str();
}
// Mirror of parse_h3_image_work in h3_image_stage.cpp (ImageWork.seed defaults 0).
struct ImageRequest { std::string prompt; uint64_t seed = 0; int width = 1024, height = 1024; };
ImageRequest parse_image_request(const Value& work, int dw, int dh) {
  const Value* in = work.find("inputs");
  const Value& inputs = (in && in->is_map()) ? *in : work;
  ImageRequest out; out.width = dw; out.height = dh;
  const Value* prompt = inputs.find("prompt");
  if (!prompt || !prompt->is_str() || prompt->as_str().empty())
    throw ProtocolError("h3-image inputs require a nonempty prompt");
  out.prompt = prompt->as_str();
  if (const Value* seed = inputs.find("seed"); seed != nullptr) {
    if (!seed->is_int() || seed->as_int() < 0)
      throw ProtocolError("h3-image seed must be a non-negative integer");
    out.seed = static_cast<uint64_t>(seed->as_int());
  }
  if (const Value* size = inputs.find("size"); size && !size->is_nil()) {
    if (!size->is_str()) throw ProtocolError("h3-image size must be a string");
    const auto [w, h] = unified::parse_size(size->as_str(), 256, 2048, 64, "image");
    out.width = w; out.height = h;
  }
  return out;
}
// Shared preamble: device pin, abort gate. Returns the tracker for post-work check.
AbortTracker enter_request(int gpu, const char* kind, const char* prec,
                           const std::string& req_id, const AbortCheck& aborted,
                           std::chrono::steady_clock::time_point started) {
  if (cudaSetDevice(gpu) != cudaSuccess)
    throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
  AbortTracker tracker(aborted);
  if (tracker()) {
    log_stage_abort(kind, prec, req_id, "before_render", tracker, started);
    throw RequestAborted(std::string("aborted before ") + kind + " render");
  }
  return tracker;
}
CancellableComputeFn make_image_compute(const unified::UnifiedConfig& cfg,
                                        std::shared_ptr<h3::H3ResidentEngine> engine,
                                        std::shared_ptr<std::mutex> mu) {
  const int gpu = cfg.image_gpu;
  const bool fp8 = cfg.fp8;
  const auto [dw, dh] = unified::parse_size(cfg.image_size, 256, 2048, 64, "image");
  return [=](const Value& work, const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    AbortTracker tracker = enter_request(gpu, "h3-image", fp8 ? "fp8" : "bf16",
                                        req_id, aborted, started);
    const ImageRequest in = parse_image_request(work, dw, dh);
    const std::vector<std::string> ref_images = parse_h3_ref_images(work);
    h3::H3Timings timings{};
    std::string png;
    {
      std::lock_guard<std::mutex> lock(*mu);
      if (ref_images.empty()) {
        png = engine->generate_png(in.prompt, in.width, in.height, in.seed, &timings);
      } else {
        png = engine->generate_edit_png(in.prompt, ref_images, in.width, in.height,
                                        in.seed, &timings);
      }
    }
    if (tracker()) {
      log_stage_abort("h3-image", fp8 ? "fp8" : "bf16", req_id, "after_render", tracker, started);
      throw RequestAborted("aborted during h3-image render");
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    std::cerr << "h3-image request prec=" << (fp8 ? "fp8" : "bf16") << " id=" << req_id
              << " " << in.width << "x" << in.height << " seed=" << in.seed
              << " edit_refs=" << ref_images.size()
              << " png_bytes=" << png.size() << " denoise_ms=" << timings.denoise_ms
              << " elapsed_ms=" << ms << "\n";
    return image_result(std::move(png), in.width, in.height, in.seed, 6,
                        static_cast<double>(timings.denoise_ms));
  };
}
CancellableComputeFn make_video_compute(const unified::UnifiedConfig& cfg,
                                        std::shared_ptr<h3_video::H3VideoResidentEngine> engine,
                                        std::shared_ptr<std::mutex> mu) {
  const std::string model_dir = cfg.video_model;
  const int gpu = cfg.video_gpu, text_gpu = cfg.text_gpu, gpu2 = cfg.video_dit_gpu2;
  const std::vector<int> dit_gpus =
      cfg.video_dit_gpus.empty()
          ? std::vector<int>{}
          : h3::parse_dit_gpus_flag(cfg.video_dit_gpus, "--video-dit-gpus");
  const bool fp8 = cfg.fp8;
  const int steps = cfg.video_steps;
  const float teacache = cfg.teacache;
  const auto [dw, dh] = unified::parse_size(cfg.video_size, 128, 1280, 32, "video");
  return [=](const Value& work, const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    AbortTracker tracker = enter_request(gpu, "h3-video", fp8 ? "fp8" : "bf16",
                                         req_id, aborted, started);
    const VideoWork in = parse_video_work(work, dw, dh, 16, 1, 10, 24, 124, 1, steps, 100);
    const auto tmp = std::filesystem::temp_directory_path() /
                     ("umminfer_h3_unified_video_" + std::to_string(epoch_millis()) + ".mp4");
    h3_video::H3VideoParams p;
    p.model_dir = model_dir; p.prompt = in.prompt; p.out_mp4_path = tmp.string();
    p.width = align_h3_video_dim(in.width);
    p.height = align_h3_video_dim(in.height);
    p.frames = in.num_frames > 0 ? in.num_frames : 22;
    p.steps = in.steps > 0 ? in.steps : steps;
    p.seed = in.has_seed ? in.seed : 42ULL; p.fp8 = fp8; p.gpu = gpu;
    p.text_gpu = text_gpu; p.dit_gpu2 = gpu2; p.dit_gpus = dit_gpus;
    p.teacache_thresh = teacache;
    const H3VideoAnchorProvenance anchor = extract_h3_video_anchor(work, in);
    p.first_frame_bytes = anchor.first_frame_bytes;
    p.anchor_explicit = anchor.anchor_explicit;
    p.anchor_sha256 = anchor.anchor_sha256;
    h3_video::H3VideoTimings t{};
    std::string mp4;
    try {
      { std::lock_guard<std::mutex> lock(*mu); engine->generate(p, &t); }
      mp4 = read_file_bytes(tmp);
    } catch (...) {
      std::error_code ec; std::filesystem::remove(tmp, ec); throw;
    }
    std::error_code ec; std::filesystem::remove(tmp, ec);
    if (tracker()) {
      log_stage_abort("h3-video", fp8 ? "fp8" : "bf16", req_id, "after_render", tracker, started);
      throw RequestAborted("aborted during h3-video render");
    }
    const int frames = t.resolved_frames > 0 ? t.resolved_frames : p.frames;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    std::cerr << "h3-video request prec=" << (fp8 ? "fp8" : "bf16") << " id=" << req_id
              << " i2v=" << (p.first_frame_bytes.empty() ? 0 : 1)
              << " " << p.width << "x" << p.height << " frames=" << frames
              << " steps=" << p.steps << " mp4_bytes=" << mp4.size() << " dit_ms=" << t.dit_ms
              << " elapsed_ms=" << ms << "\n";
    return video_result(std::move(mp4), p.width, p.height, 24, frames,
                        static_cast<double>(frames) / 24.0, p.seed, p.steps,
                        "MiniMax-H3", "native", fp8 ? "cuda-fp8" : "cuda-bf16",
                        static_cast<double>(t.dit_ms), static_cast<double>(t.mux_ms));
  };
}
Stage::Config stage_config(const unified::UnifiedConfig& cfg, const std::string& name,
                           const std::string& recv, int gpu) {
  Stage::Config c;
  c.name = name; c.recv_endpoint = recv; c.coordinator_endpoint = cfg.coordinator;
  c.abort_endpoint = cfg.abort_endpoint; c.gpu_id = gpu;
  c.announce_ready = true; c.peer_endpoints[name] = recv;
  return c;
}
}  // namespace
}  // namespace umminfer::stage
using namespace umminfer;
using namespace umminfer::stage;

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  unified::UnifiedConfig cfg;
  std::string error;
  const auto status = unified::parse_unified_flags(args, cfg, error);
  if (status == unified::FlagParse::Help) { unified::print_usage(std::cout); return 0; }
  if (status == unified::FlagParse::Error) {
    std::cerr << "h3-unified: " << error << "\n"; unified::print_usage(std::cerr); return 2;
  }
  try {
    require_paths(cfg.image_model,
                  {"tokenizer", "text_encoder", "transformer_diffusers", "vae_diffusers"}, "h3-image");
    require_paths(cfg.video_model,
                  {"tokenizer", "text_encoder", "transformer", "vae", "audio_vae"}, "h3-video");
    for (const auto& ep : {cfg.image_recv, cfg.video_recv, cfg.coordinator, cfg.abort_endpoint})
      ensure_ipc_parent(ep);
    const auto t0 = std::chrono::steady_clock::now();
    // One Qwen3VL-32B tower shared by both resident engines.
    auto shared_text = h3::create_shared_h3_text_encoder(cfg.image_model, cfg.text_gpu, cfg.fp8);
    const std::vector<int> image_dit_gpus =
        cfg.image_dit_gpus.empty()
            ? std::vector<int>{}
            : h3::parse_dit_gpus_flag(cfg.image_dit_gpus, "--image-dit-gpus");
    const std::vector<int> video_dit_gpus =
        cfg.video_dit_gpus.empty()
            ? std::vector<int>{}
            : h3::parse_dit_gpus_flag(cfg.video_dit_gpus, "--video-dit-gpus");
    // I2I edit needs the resident vision encoder + edit text tower, which the
    // text-only shared encoder does not expose. Give the image leg a private
    // tower on its own DiT GPU (the resident free-memory gate loads it).
    const std::shared_ptr<h3::SharedH3TextEncoder> image_shared =
        cfg.image_private_text ? nullptr : shared_text;
    const int image_text_gpu =
        cfg.image_private_text ? cfg.image_gpu : cfg.text_gpu;
    auto image_engine = std::make_shared<h3::H3ResidentEngine>(
        cfg.image_model, cfg.image_gpu, image_text_gpu, cfg.fp8,
        cfg.image_dit_gpu2, image_shared, image_dit_gpus);
    auto video_engine = std::make_shared<h3_video::H3VideoResidentEngine>(
        cfg.video_model, cfg.video_gpu, cfg.text_gpu, cfg.fp8, 16,
        cfg.video_dit_gpu2, video_dit_gpus, shared_text);
    const auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    std::cout << "h3-unified loaded text_gpu=" << cfg.text_gpu << " image_gpu=" << cfg.image_gpu
              << " video_gpu=" << cfg.video_gpu << " fp8=" << (cfg.fp8 ? 1 : 0)
              << " load_ms=" << load_ms << "\n";
    // Both legs drive TP4 collectives and workspace reallocation on the same
    // four physical GPUs. Concurrent cross-leg collectives deadlock the P2P
    // barriers (observed: image stuck in cuStreamSynchronize while video is
    // stuck in cudaFree during VAE workspace grow). Serialize all visual work
    // and cubin reloads on one lock; HTTP requests stay concurrent and queue.
    auto visual_mu = std::make_shared<std::mutex>();
    if (cfg.warmup) {
      // Move lazy one-time costs (DiT weight load, FP8/cublasLt selection,
      // CUDA graph capture, VAE workspace grow, encoder arena) out of the
      // first served request. Serialized on visual_mu exactly like requests.
      const auto w0 = std::chrono::steady_clock::now();
      const auto [iw, ih] = unified::parse_size(cfg.image_size, 256, 2048, 64, "image");
      const auto [vw, vh] = unified::parse_size(cfg.video_size, 128, 1280, 32, "video");
      std::string anchor_png;
      h3::H3Timings it{};
      h3_video::H3VideoTimings wt{};
      {
        std::lock_guard<std::mutex> lk(*visual_mu);
        anchor_png = image_engine->generate_png(
            "warmup keyframe, neutral studio light", iw, ih, 0, &it);
      }
      const auto warm_mp4 =
          std::filesystem::temp_directory_path() /
          ("umminfer_h3_warmup_" + std::to_string(epoch_millis()) + ".mp4");
      {
        std::lock_guard<std::mutex> lk(*visual_mu);
        h3_video::H3VideoParams wp;
        wp.model_dir = cfg.video_model;
        wp.prompt = "warmup";
        wp.out_mp4_path = warm_mp4.string();
        wp.width = align_h3_video_dim(vw);
        wp.height = align_h3_video_dim(vh);
        wp.frames = cfg.warmup_frames;
        wp.steps = 2;  // shape/graph warmup only; real requests use cfg.video_steps
        wp.seed = 0;
        wp.fp8 = cfg.fp8;
        wp.gpu = cfg.video_gpu;
        wp.text_gpu = cfg.text_gpu;
        wp.dit_gpu2 = cfg.video_dit_gpu2;
        wp.dit_gpus = cfg.video_dit_gpus.empty()
                          ? std::vector<int>{}
                          : h3::parse_dit_gpus_flag(cfg.video_dit_gpus,
                                                    "--video-dit-gpus");
        wp.teacache_thresh = cfg.teacache;
        wp.first_frame_bytes = anchor_png;
        wp.anchor_explicit = true;
        video_engine->generate(wp, &wt);
      }
      std::error_code wec;
      std::filesystem::remove(warm_mp4, wec);
      const auto wms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - w0)
                           .count();
      std::cout << "h3-unified warmup done ms=" << wms
                << " image_denoise_ms=" << it.denoise_ms
                << " video_dit_ms=" << wt.dit_ms << "\n";
    }
    std::shared_ptr<StageKernelReloadServer<h3::H3ResidentEngine>> image_reload;
    std::shared_ptr<StageKernelReloadServer<h3_video::H3VideoResidentEngine>> video_reload;
    if (!cfg.image_reload.empty())
      image_reload = std::make_shared<StageKernelReloadServer<h3::H3ResidentEngine>>(
          image_engine, visual_mu, "h3-image", cfg.image_reload,
          [g = cfg.image_gpu] { (void)cudaSetDevice(g); });
    if (!cfg.video_reload.empty())
      video_reload = std::make_shared<StageKernelReloadServer<h3_video::H3VideoResidentEngine>>(
          video_engine, visual_mu, "h3-video", cfg.video_reload,
          [g = cfg.video_gpu] { (void)cudaSetDevice(g); });
    StageOptions io, vo;
    io.model_dir = cfg.image_model; io.gpu = cfg.image_gpu; io.text_gpu = cfg.text_gpu;
    io.dit_gpu2 = cfg.image_dit_gpu2; io.tp_gpus = cfg.image_dit_gpus;
    io.h3_fp8 = cfg.fp8; io.image_size = cfg.image_size;
    vo.model_dir = cfg.video_model; vo.gpu = cfg.video_gpu; vo.text_gpu = cfg.text_gpu;
    vo.dit_gpu2 = cfg.video_dit_gpu2; vo.tp_gpus = cfg.video_dit_gpus;
    vo.h3_fp8 = cfg.fp8; vo.steps = cfg.video_steps;
    vo.video_teacache_thresh = cfg.teacache; vo.image_size = cfg.video_size;
    Stage image_stage(stage_config(cfg, cfg.image_name, cfg.image_recv, cfg.image_gpu),
                      with_native_request_telemetry(make_image_compute(cfg, image_engine, visual_mu),
                                                    io, cfg.image_name, false));
    Stage video_stage(stage_config(cfg, cfg.video_name, cfg.video_recv, cfg.video_gpu),
                      with_native_request_telemetry(make_video_compute(cfg, video_engine, visual_mu),
                                                  vo, cfg.video_name, false));
    image_stage.start(); video_stage.start();
    std::cout << "h3-unified stage " << cfg.image_name << " ready\n";
    std::cout << "h3-unified stage " << cfg.video_name << " ready\n";
    std::atomic<bool> image_done{false}, video_done{false}, failed{false};
    std::thread image_runner([&] {
      try { image_stage.run(); }
      catch (const std::exception& e) { std::cerr << "image run failed: " << e.what() << "\n"; failed = true; }
      image_done = true;
    });
    std::thread video_runner([&] {
      try { video_stage.run(); }
      catch (const std::exception& e) { std::cerr << "video run failed: " << e.what() << "\n"; failed = true; }
      video_done = true;
    });
    // Either leg stopping tears the whole process down instead of leaving a half-serving child.
    while (g_running.load() && !image_done.load() && !video_done.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    image_stage.stop(); video_stage.stop();
    image_runner.join(); video_runner.join();
    image_reload.reset(); video_reload.reset();
    return failed.load() ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "h3-unified failed: " << e.what() << "\n";
    return 1;
  }
}
#endif  // UMM_H3_UNIFIED_FLAG_TEST
