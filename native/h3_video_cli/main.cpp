// SPDX-License-Identifier: Apache-2.0
#include "h3_video/video_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

using namespace umminfer::h3_video;

int main(int argc, char** argv) {
  H3VideoParams p;
  for (int i = 1; i < argc; ++i) {
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string(name) + " needs a value");
      }
      return argv[++i];
    };
    if (!std::strcmp(argv[i], "--model")) {
      p.model_dir = need("--model");
    } else if (!std::strcmp(argv[i], "--prompt")) {
      p.prompt = need("--prompt");
    } else if (!std::strcmp(argv[i], "--out")) {
      p.out_mp4_path = need("--out");
    } else if (!std::strcmp(argv[i], "--wav-out")) {
      p.out_wav_path = need("--wav-out");
    } else if (!std::strcmp(argv[i], "--width")) {
      p.width = std::stoi(need("--width"));
    } else if (!std::strcmp(argv[i], "--height")) {
      p.height = std::stoi(need("--height"));
    } else if (!std::strcmp(argv[i], "--frames")) {
      p.frames = std::stoi(need("--frames"));
    } else if (!std::strcmp(argv[i], "--steps")) {
      p.steps = std::stoi(need("--steps"));
    } else if (!std::strcmp(argv[i], "--seed")) {
      p.seed = std::stoull(need("--seed"));
    } else if (!std::strcmp(argv[i], "--prec")) {
      const std::string v = need("--prec");
      if (v == "fp8") {
        p.fp8 = true;
      } else if (v == "bf16") {
        p.fp8 = false;
      } else {
        throw std::runtime_error("--prec must be bf16 or fp8");
      }
    } else if (!std::strcmp(argv[i], "--gpu")) {
      p.gpu = std::stoi(need("--gpu"));
    } else if (!std::strcmp(argv[i], "--no-tiling")) {
      p.use_vae_tiling = false;
    } else if (!std::strcmp(argv[i], "--warmup")) {
      p.warmup_runs = std::stoi(need("--warmup"));
    } else if (!std::strcmp(argv[i], "--init-video-latent")) {
      p.init_video_latent_npy = need("--init-video-latent");
    } else if (!std::strcmp(argv[i], "--init-audio-latent")) {
      p.init_audio_latent_npy = need("--init-audio-latent");
    } else {
      throw std::runtime_error(std::string("unknown arg ") + argv[i]);
    }
  }

  if (p.model_dir.empty() || p.prompt.empty() || p.out_mp4_path.empty()) {
    std::fprintf(
        stderr,
        "usage: umm-h3-video-native --model DIR --prompt TEXT --out out.mp4 "
        "[--width 512 --height 288 --frames 22 --steps 50 --seed 42 "
        "--prec bf16|fp8 --gpu 0 --wav-out out.wav --warmup 0]\n");
    return 2;
  }

  H3VideoTimings tm;
  try {
    run_h3_video(p, &tm);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "h3-video failed: %s\n", e.what());
    return 1;
  }

  const long infer_ms =
      tm.text_encode_ms + tm.dit_ms + tm.video_vae_ms + tm.audio_vae_ms;
  std::printf(
      "h3-video done: %dx%dx%df (%d steps, seq=%d, prec=%s)\n"
      "timings_ms: load=%ld text_encode=%ld dit=%ld video_vae=%ld "
      "audio_vae=%ld mux=%ld infer=%ld total=%ld\n"
      "peak_vram_gib=%.2f\n",
      p.width, p.height, tm.resolved_frames, tm.dit_steps, tm.seq_len,
      p.fp8 ? "fp8" : "bf16", tm.load_ms, tm.text_encode_ms, tm.dit_ms,
      tm.video_vae_ms, tm.audio_vae_ms, tm.mux_ms, infer_ms, tm.total_ms,
      static_cast<double>(tm.peak_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
  return 0;
}
