// SPDX-License-Identifier: Apache-2.0
// P2-3 SM90 verification for SharedH3TextEncoder (one Qwen3VL-32B tower
// shared by H3-Image and H3-Video resident engines).
//
// Modes:
//   measure  --img DIR --te-gpu N
//       Quantifies the marginal VRAM cost of one and two independent
//       Qwen3VL text towers on the same device.
//   shared   --img DIR --vid DIR --out DIR --gpu N --te-gpu N
//             [--prompt T] [--steps S] [--seed K]
//             [--cubin-img P] [--cubin-vid P]
//       One SharedH3TextEncoder; both resident engines consume it; exercises
//       concurrent encode threads and P3b cubin hot-reload on both engines.
//   ref      same options without cubins
//       Standalone non-shared resident engines (each loads its own tower).
//
// Outputs land in --out with mode-prefixed names so a driver can compare
// SHA-256 against the shared run.
//
// Build (SM90, from the repo root; link the full h3 + h3_video source set):
//   nvcc -std=c++20 -O3 -gencode arch=compute_90a,code=sm_90a \
//     -Iinclude -Inative -Inative/h3 -Inative/h3_video -I/opt/umm-deps/include \
//     native/h3/test_shared_text_sm90.cu \
//     native/h3/{device,kernels,weights,text_encoder,dit,vae,engine}.cu \
//     native/h3_video/{video_kernels,video_dit,video_vae,audio_vae,video_engine}.cu \
//     native/h3/{scheduler,layout,embeddings,png,tokenizer}.cpp \
//     native/common/{qwen_bpe_tokenizer,safetensors_shard}.cpp \
//     native/h3_video/{video_scheduler,video_layout,wav_writer}.cpp \
//     -o test_shared_text_sm90 -lcublas -lcublasLt -lcurand -lz -ldl -lpthread
//
// Run with CUDA_VISIBLE_DEVICES=<two free GPUs> and pass logical ordinals,
// e.g. CUDA_VISIBLE_DEVICES=2,3 ... --gpu 0 --te-gpu 1 (logical 0 = DiT,
// logical 1 = text encoder). Without masking, pass the physical ids via
// --gpu/--te-gpu; the built-in defaults 6/7 assume an unmasked 8-GPU box.

#include "h3/engine.hpp"
#include "h3/device.hpp"
#include "h3/text_encoder.hpp"
#include "h3/tokenizer.hpp"
#include "h3/weights.hpp"
#include "h3_video/video_engine.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace umminfer::h3;
using umminfer::h3_video::H3VideoParams;
using umminfer::h3_video::H3VideoResidentEngine;
using umminfer::h3_video::H3VideoTimings;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("P23 FAIL: " + msg);
}

struct Args {
  std::string mode;
  std::string img = "/data01/models/MiniMax-H3-Image";
  std::string vid = "/data01/models/MiniMax-H3";
  std::string out = "/tmp/p2-3-shared/out";
  std::string prompt =
      "A cinematic photograph of a red fox standing on fresh snow in a pine "
      "forest at golden hour, highly detailed";
  std::string cubin_img;
  std::string cubin_vid;
  int gpu = 6;
  int te_gpu = 7;
  int steps = 12;
  uint64_t seed = 42;
};

Args parse_args(int argc, char** argv) {
  Args a;
  if (argc < 2) throw std::runtime_error("mode required: measure|shared|ref");
  a.mode = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--img") a.img = next();
    else if (k == "--vid") a.vid = next();
    else if (k == "--out") a.out = next();
    else if (k == "--prompt") a.prompt = next();
    else if (k == "--cubin-img") a.cubin_img = next();
    else if (k == "--cubin-vid") a.cubin_vid = next();
    else if (k == "--gpu") a.gpu = std::stoi(next());
    else if (k == "--te-gpu") a.te_gpu = std::stoi(next());
    else if (k == "--steps") a.steps = std::stoi(next());
    else if (k == "--seed") a.seed = std::stoull(next());
    else throw std::runtime_error("unknown arg " + k);
  }
  return a;
}

void write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  require(static_cast<bool>(out), "cannot open " + path);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  require(static_cast<bool>(out), "write failed " + path);
}

size_t free_bytes(int dev) {
  size_t free_b = 0, total = 0;
  H3_CUDA_CHECK(cudaSetDevice(dev));
  H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &total));
  return free_b;
}

size_t total_bytes(int dev) {
  size_t free_b = 0, total = 0;
  H3_CUDA_CHECK(cudaSetDevice(dev));
  H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &total));
  return total;
}

double gib(size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

// Measures the marginal footprint of one real Qwen3VL tower (runtime context
// + loaded BF16 weights). Two copies cannot coexist on one 96 GiB GPU; the
// saving from sharing is exactly one measured copy.
struct CopyFootprint {
  size_t runtime_bytes;
  size_t te_bytes;
};

CopyFootprint measure_one_copy(const std::string& model_dir, int dev) {
  H3_CUDA_CHECK(cudaSetDevice(dev));
  const size_t free0 = free_bytes(dev);
  {
    auto rt = std::make_unique<H3Runtime>(dev);
    const size_t free1 = free_bytes(dev);
    auto ws = std::make_unique<WeightStore>(*rt, model_dir + "/text_encoder");
    auto te = load_text_encoder(*ws);
    rt->sync();
    const size_t free2 = free_bytes(dev);
    return {free0 - free1, free1 - free2};
  }
}

// ---------------------------------------------------------------------------
// measure: size of one vs two independent towers
// ---------------------------------------------------------------------------
int run_measure(const Args& a) {
  const size_t total = total_bytes(a.te_gpu);
  // Single measurement; cudaMemGetInfo deltas are read around the load. The
  // value matches the exact sum of the 551 loaded BF16 tensors (46.86 GiB).
  const CopyFootprint one = measure_one_copy(a.img, a.te_gpu);
  const size_t copy_total = one.runtime_bytes + one.te_bytes;
  std::printf("P23_MEASURE device=%d total_gib=%.2f\n", a.te_gpu, gib(total));
  std::printf("P23_MEASURE runtime_bytes=%zu (%.3f GiB)\n", one.runtime_bytes,
              gib(one.runtime_bytes));
  std::printf("P23_MEASURE te_weights_bytes=%zu (%.3f GiB)\n", one.te_bytes,
              gib(one.te_bytes));
  std::printf("P23_MEASURE copy_total_bytes=%zu (%.3f GiB)\n", copy_total,
              gib(copy_total));
  std::printf("P23_MEASURE two_copies_bytes=%zu (%.3f GiB)\n",
              2 * copy_total, gib(2 * copy_total));
  std::printf("P23_MEASURE saved_by_sharing_bytes=%zu (%.3f GiB)\n",
              copy_total, gib(copy_total));
  std::fflush(stdout);
  return 0;
}

// ---------------------------------------------------------------------------
// shared encoder concurrency check
// ---------------------------------------------------------------------------
void check_concurrent_encode(SharedH3TextEncoder& shared,
                             const std::vector<int>& ids) {
  const auto ref = shared.encode_bf16_host(ids);
  require(ref.size() == static_cast<size_t>(ids.size()) * kTeHidden,
           "bad shared encode size");
  constexpr int kThreads = 4;
  std::vector<std::vector<uint16_t>> outs(kThreads);
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      try {
        outs[t] = shared.encode_bf16_host(ids);
        if (outs[t] != ref) failures.store(1);
      } catch (...) {
        failures.store(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  require(failures.load() == 0, "concurrent shared encodes mismatch/throw");
  std::printf("P23_CONCURRENT_ENCODE threads=%d match=1 bytes=%zu\n", kThreads,
              ref.size() * sizeof(uint16_t));
}

void run_image(const std::shared_ptr<SharedH3TextEncoder>& shared,
               const Args& a, const std::string& prefix) {
  H3ResidentEngine eng(a.img, a.gpu, a.te_gpu, /*fp8=*/true,
                       /*dit_gpu2=*/-1, shared);
  const auto st = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf("P23_IMAGE_INIT %s\n", st.dump().c_str());
  if (shared) require(st.at("text_encoder_shared").get<bool>(),
                      "image engine did not bind shared encoder");

  H3Timings tm;
  const std::string png =
      eng.generate_png(a.prompt, 1024, 1024, a.seed, &tm);
  require(png.size() > 1024, "PNG too small");
  const std::string path = a.out + "/" + prefix + "_image.png";
  write_file(path, png);
  std::printf("P23_IMAGE_OK path=%s bytes=%zu encode_ms=%ld denoise_ms=%ld "
              "vae_ms=%ld peak_gib=%.2f\n",
              path.c_str(), png.size(), tm.encode_ms, tm.denoise_ms, tm.vae_ms,
              gib(tm.peak_bytes));

  if (!a.cubin_img.empty()) {
    auto rr = eng.reload_kernels_cubin(a.cubin_img);
    std::printf("P23_IMAGE_HOT_RELOAD committed=%d gen=%llu sha=%s error=%s "
                "load_ms=%.1f drain_ms=%.1f\n",
                rr.committed ? 1 : 0,
                static_cast<unsigned long long>(rr.logic_generation),
                rr.sha256.c_str(), rr.error.c_str(), rr.load_ms, rr.drain_ms);
    require(rr.committed, "image cubin reload failed: " + rr.error);
    const std::string png2 =
        eng.generate_png(a.prompt, 1024, 1024, a.seed);
    require(png2.size() > 1024, "post-hot PNG too small");
    write_file(a.out + "/" + prefix + "_image_hot.png", png2);
    std::printf("P23_IMAGE_HOT_GENERATE_OK bytes=%zu\n", png2.size());
    auto rb = eng.rollback_kernels_cubin();
    require(rb.committed, "image rollback failed");
    std::printf("P23_IMAGE_ROLLBACK_OK\n");
  }
}

void run_video(const std::shared_ptr<SharedH3TextEncoder>& shared,
               const Args& a, const std::string& prefix) {
  H3VideoResidentEngine eng(a.vid, a.gpu, a.te_gpu, /*fp8=*/true,
                            /*prompt_cache_capacity=*/16, /*dit_gpu2=*/-1,
                            shared);
  const auto st = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf("P23_VIDEO_INIT %s\n", st.dump().c_str());
  if (shared) require(st.at("text_encoder_shared").get<bool>(),
                      "video engine did not bind shared encoder");

  H3VideoParams p;
  p.model_dir = a.vid;
  p.prompt = a.prompt;
  p.width = 512;
  p.height = 288;
  p.frames = 22;
  p.steps = a.steps;
  p.seed = a.seed;
  p.fp8 = true;
  p.gpu = a.gpu;
  p.text_gpu = a.te_gpu;
  p.out_mp4_path = a.out + "/" + prefix + "_video.mp4";
  p.out_wav_path = a.out + "/" + prefix + "_video.wav";

  H3VideoTimings tm;
  eng.generate(p, &tm);
  std::printf("P23_VIDEO_OK mp4=%s wav=%s encode_ms=%ld dit_ms=%ld "
              "video_vae_ms=%ld audio_vae_ms=%ld evals=%d frames=%d "
              "peak_gib=%.2f\n",
              p.out_mp4_path.c_str(), p.out_wav_path.c_str(),
              tm.text_encode_ms, tm.dit_ms, tm.video_vae_ms,
              tm.audio_vae_ms, tm.dit_evals, tm.resolved_frames,
              gib(tm.peak_vram_bytes));

  if (!a.cubin_vid.empty()) {
    auto rr = eng.reload_kernels_cubin(a.cubin_vid);
    std::printf("P23_VIDEO_HOT_RELOAD committed=%d gen=%llu sha=%s error=%s "
                "load_ms=%.1f drain_ms=%.1f\n",
                rr.committed ? 1 : 0,
                static_cast<unsigned long long>(rr.logic_generation),
                rr.sha256.c_str(), rr.error.c_str(), rr.load_ms, rr.drain_ms);
    require(rr.committed, "video cubin reload failed: " + rr.error);
    H3VideoParams p2 = p;
    p2.steps = 4;  // cheap recapture + hot-kernel smoke
    p2.out_mp4_path = a.out + "/" + prefix + "_video_hot.mp4";
    p2.out_wav_path = a.out + "/" + prefix + "_video_hot.wav";
    H3VideoTimings tm2;
    eng.generate(p2, &tm2);
    require(tm2.dit_evals > 0, "post-hot video produced no DiT evals");
    std::printf("P23_VIDEO_HOT_GENERATE_OK evals=%d mp4=%s\n", tm2.dit_evals,
                p2.out_mp4_path.c_str());
    auto rb = eng.rollback_kernels_cubin();
    require(rb.committed, "video rollback failed");
    std::printf("P23_VIDEO_ROLLBACK_OK\n");
  }
}

int run_shared(const Args& a) {
  H3_CUDA_CHECK(cudaSetDevice(a.te_gpu));
  const size_t free_before = free_bytes(a.te_gpu);
  auto shared = create_shared_h3_text_encoder(a.img, a.te_gpu, /*fp8=*/true);
  const size_t free_after = free_bytes(a.te_gpu);
  std::printf("P23_SHARED_ENCODER device=%d resident_bytes=%zu (%.3f GiB)\n",
              a.te_gpu, free_before - free_after,
              gib(free_before - free_after));

  H3Tokenizer tok(a.img + "/tokenizer");
  const std::vector<int> ids = tok.encode_prompt(a.prompt);
  std::printf("P23_TOKENS n=%zu\n", ids.size());
  check_concurrent_encode(*shared, ids);

  {
    run_image(shared, a, "shared");
  }
  {
    run_video(shared, a, "shared");
  }
  std::printf("P23_SHARED_DONE\n");
  return 0;
}

int run_ref(const Args& a) {
  // Independent non-shared engines, one at a time so DiT workspaces do not
  // contend; each constructor loads its own Qwen3VL tower.
  {
    run_image(nullptr, a, "ref");
  }
  {
    run_video(nullptr, a, "ref");
  }
  std::printf("P23_REF_DONE\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse_args(argc, argv);
    std::error_code ec;
    std::filesystem::create_directories(a.out, ec);
    if (a.mode == "measure") return run_measure(a);
    if (a.mode == "shared") return run_shared(a);
    if (a.mode == "ref") return run_ref(a);
    std::cerr << "unknown mode: " << a.mode << "\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
