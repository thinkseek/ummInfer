// SPDX-License-Identifier: Apache-2.0
// SM90 Wan2.2 single-stream benchmark and pixel-fidelity gate.
//
//   umm-video-bench bench --model DIR --gpu N --out DIR \
//     [--repeats N] [--warmup N] [--teacache F] [--schedule legacy|boundary2|w4]
//   umm-video-bench compare --ref DIR --cand DIR --out DIR
//
// bench: fixed seed=42, 29 frames, 15 steps, three shapes (704x480, 480x704,
// 512x512). Emits flat JSONL stats and raw RGB24 frame dumps of the first
// measured run per shape. compare: PSNR / global-luma SSIM / max abs diff.
#include "video/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using umminfer::video::GenerateParams;
using umminfer::video::GenerateResult;
using umminfer::video::VideoBackendMode;
using umminfer::video::VideoEngine;
using umminfer::video::VideoEngineConfig;

namespace {

struct Shape {
  int width;
  int height;
  const char* tag;
};

constexpr Shape kShapes[] = {
    {704, 480, "704x480"},
    {480, 704, "480x704"},
    {512, 512, "512x512"},
};
constexpr int kFrames = 29;
constexpr int kSteps = 15;
constexpr uint64_t kSeed = 42;
constexpr const char* kPrompt =
    "a serene mountain lake at dawn, mist drifting over the water, "
    "cinematic, high detail";

struct Args {
  std::string model;
  std::string out;
  std::string ref;
  std::string cand;
  std::string schedule = "legacy";
  std::string only_shape;
  int gpu = 0;
  int repeats = 3;
  int warmup = 1;
  float teacache = 0.0f;
};

std::string get_flag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) return argv[i + 1];
  }
  return {};
}

Args parse_args(int argc, char** argv, const char* mode) {
  Args a;
  a.model = get_flag(argc, argv, "--model");
  a.out = get_flag(argc, argv, "--out");
  a.ref = get_flag(argc, argv, "--ref");
  a.cand = get_flag(argc, argv, "--cand");
  if (auto v = get_flag(argc, argv, "--gpu"); !v.empty()) a.gpu = std::stoi(v);
  if (auto v = get_flag(argc, argv, "--repeats"); !v.empty())
    a.repeats = std::stoi(v);
  if (auto v = get_flag(argc, argv, "--warmup"); !v.empty())
    a.warmup = std::stoi(v);
  if (auto v = get_flag(argc, argv, "--teacache"); !v.empty())
    a.teacache = std::stof(v);
  if (auto v = get_flag(argc, argv, "--schedule"); !v.empty()) a.schedule = v;
  if (auto v = get_flag(argc, argv, "--shape"); !v.empty()) a.only_shape = v;
  if (std::strcmp(mode, "bench") == 0 && (a.model.empty() || a.out.empty())) {
    throw std::runtime_error("bench requires --model and --out");
  }
  if (std::strcmp(mode, "compare") == 0 &&
      (a.ref.empty() || a.cand.empty() || a.out.empty())) {
    throw std::runtime_error("compare requires --ref --cand --out");
  }
  return a;
}

fs::path frame_path(const fs::path& dir, const char* tag) {
  return dir / (std::string("frames_") + tag + ".rgb24");
}

void dump_frames(const fs::path& dir, const Shape& s,
                 const std::vector<std::vector<uint8_t>>& frames) {
  std::ofstream out(frame_path(dir, s.tag), std::ios::binary);
  if (!out) throw std::runtime_error("cannot write frames for " + std::string(s.tag));
  for (const auto& f : frames) {
    out.write(reinterpret_cast<const char*>(f.data()),
              static_cast<std::streamsize>(f.size()));
  }
}

std::vector<uint8_t> read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot read " + p.string());
  const auto n = in.tellg();
  in.seekg(0);
  std::vector<uint8_t> buf(static_cast<size_t>(n));
  in.read(reinterpret_cast<char*>(buf.data()), n);
  return buf;
}

double median_ms(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void emit_stats(std::ofstream& jsonl, const Shape& s, int run,
                const GenerateResult& r, double wall_ms) {
  jsonl << "{\"shape\":\"" << s.tag << "\",\"run\":" << run
        << ",\"wall_ms\":" << wall_ms << ",\"umt5_ms\":" << r.umt5_ms
        << ",\"dit_ms\":" << r.dit_ms << ",\"vae_ms\":" << r.vae_ms
        << ",\"vae_decode_ms\":" << r.vae_decode_ms
        << ",\"vae_encode_ms\":" << r.vae_encode_ms
        << ",\"latent_init_ms\":" << r.latent_init_ms
        << ",\"encode_ms\":" << r.encode_ms
        << ",\"denoise_ms\":" << r.denoise_ms
        << ",\"peak_gpu_bytes\":" << r.peak_gpu_bytes
        << ",\"teacache_hits\":" << r.teacache_hits
        << ",\"teacache_total\":" << r.teacache_total_calls << "}\n";
}

int run_bench(int argc, char** argv) {
  const Args a = parse_args(argc, argv, "bench");
  fs::create_directories(a.out);

  VideoEngineConfig cfg;
  cfg.gpu = a.gpu;
  cfg.model_dir = a.model;
  cfg.mode = VideoBackendMode::kCuda;
  cfg.teacache_thresh = a.teacache;
  cfg.teacache_schedule = a.schedule;
  VideoEngine engine(cfg);

  std::ofstream jsonl(fs::path(a.out) / "stats.jsonl", std::ios::app);
  if (!jsonl) throw std::runtime_error("cannot open stats.jsonl");

  for (const Shape& s : kShapes) {
    if (!a.only_shape.empty() && a.only_shape != s.tag) continue;
    GenerateParams p;
    p.prompt = kPrompt;
    p.negative_prompt = "blurry, low quality, distorted";
    p.width = s.width;
    p.height = s.height;
    p.num_frames = kFrames;
    p.fps = 16;
    p.steps = kSteps;
    p.guidance_scale = 5.0f;
    p.seed = kSeed;
    p.capture_frames = true;
    if (a.teacache > 0.0f) {
      p.teacache_thresh = a.teacache;
      p.teacache_schedule = a.schedule;
    }

    std::vector<double> walls;
    for (int run = -a.warmup; run < a.repeats; ++run) {
      const auto t0 = std::chrono::steady_clock::now();
      GenerateResult r = engine.generate(p);
      const auto t1 = std::chrono::steady_clock::now();
      const double wall =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (run < 0) continue;  // warmup trains graph cache + cuBLAS heuristics
      walls.push_back(wall);
      emit_stats(jsonl, s, run, r, wall);
      if (run == 0) dump_frames(a.out, s, r.raw_frames);
    }
    std::cout << s.tag << " median_wall_ms=" << median_ms(walls) << " runs="
              << walls.size() << "\n";
  }
  return 0;
}

int run_compare(int argc, char** argv) {
  const Args a = parse_args(argc, argv, "compare");
  fs::create_directories(a.out);
  std::ofstream report(fs::path(a.out) / "fidelity.jsonl");
  for (const Shape& s : kShapes) {
    const auto ref = read_bytes(frame_path(a.ref, s.tag));
    const auto cand = read_bytes(frame_path(a.cand, s.tag));
    if (ref.size() != cand.size())
      throw std::runtime_error(std::string("size mismatch ") + s.tag);
    const size_t n = ref.size();
    double sq = 0.0;
    int max_abs = 0;
    for (size_t i = 0; i < n; ++i) {
      const int d = static_cast<int>(cand[i]) - static_cast<int>(ref[i]);
      sq += static_cast<double>(d) * d;
      max_abs = std::max(max_abs, std::abs(d));
    }
    const double mse = sq / static_cast<double>(n);
    const double psnr =
        mse <= 0.0 ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);

    // Global-luma SSIM: one window per frame, luma = mean(R,G,B).
    const size_t plane = static_cast<size_t>(s.width) * s.height;
    double ssim_sum = 0.0;
    for (int f = 0; f < kFrames; ++f) {
      const uint8_t* rp = ref.data() + f * plane * 3;
      const uint8_t* cp = cand.data() + f * plane * 3;
      double mr = 0.0, mc = 0.0, vr = 0.0, vc = 0.0, cov = 0.0;
      for (size_t i = 0; i < plane; ++i) {
        mr += (rp[i * 3] + rp[i * 3 + 1] + rp[i * 3 + 2]) / 3.0 / 255.0;
        mc += (cp[i * 3] + cp[i * 3 + 1] + cp[i * 3 + 2]) / 3.0 / 255.0;
      }
      mr /= plane;
      mc /= plane;
      for (size_t i = 0; i < plane; ++i) {
        const double lr =
            (rp[i * 3] + rp[i * 3 + 1] + rp[i * 3 + 2]) / 3.0 / 255.0;
        const double lc =
            (cp[i * 3] + cp[i * 3 + 1] + cp[i * 3 + 2]) / 3.0 / 255.0;
        const double dr = lr - mr;
        const double dc = lc - mc;
        vr += dr * dr;
        vc += dc * dc;
        cov += dr * dc;
      }
      vr /= plane;
      vc /= plane;
      cov /= plane;
      constexpr double c1 = 0.01 * 0.01;
      constexpr double c2 = 0.03 * 0.03;
      ssim_sum += ((2 * mr * mc + c1) * (2 * cov + c2)) /
                  ((mr * mr + mc * mc + c1) * (vr + vc + c2));
    }
    const double ssim_mean = ssim_sum / kFrames;
    report << "{\"shape\":\"" << s.tag << "\",\"psnr_db\":" << psnr
           << ",\"ssim_global_luma\":" << ssim_mean
           << ",\"max_abs_diff\":" << max_abs << "}\n";
    std::cout << s.tag << " psnr_db=" << psnr
              << " ssim=" << ssim_mean << " max_abs=" << max_abs << "\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: umm-video-bench bench|compare ...\n";
    return 2;
  }
  try {
    if (std::strcmp(argv[1], "bench") == 0) return run_bench(argc, argv);
    if (std::strcmp(argv[1], "compare") == 0) return run_compare(argc, argv);
    std::cerr << "unknown mode: " << argv[1] << "\n";
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "umm-video-bench failed: " << ex.what() << "\n";
    return 1;
  }
}
