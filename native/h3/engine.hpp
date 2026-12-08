// SPDX-License-Identifier: Apache-2.0
// End-to-end MiniMax-H3-Image engine. Supports dual-GPU (text tower on one
// GPU, DiT+VAE on another) or single-GPU (text tower unloaded before DiT+VAE),
// in BF16 reference or Hopper SM90 FP8 E4M3 precision (UMM_H3_FP8=1 / --prec fp8).
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace umminfer::h3 {

struct H3Params {
  std::string model_dir;
  std::string prompt;
  std::string out_path;
  std::string init_latent_npy;  // optional F32 [24, lh, lw] npy for parity
  int width = 1024;
  int height = 1024;
  uint64_t seed = 42;
  bool fp8 = false;
  int gpu = 0;            // DiT + VAE device
  int text_gpu = 0;       // text encoder device (same as gpu = single-GPU)
  int dit_gpu2 = -1;      // optional 2nd DiT GPU for NVLink TP=2 (-1 = off)
  int warmup_runs = 0;    // optional warm runs before timed measurement
};

struct H3Timings {
  long load_ms = 0;
  long encode_ms = 0;
  long denoise_ms = 0;
  long vae_ms = 0;
  long total_ms = 0;
  size_t peak_bytes = 0;
};

int run_h3(const H3Params& p, H3Timings* t);
int run_h3_png(const H3Params& p, std::string* png_out, H3Timings* t);

// Resident MiniMax-H3-Image engine for production serving (loads tokenizer,
// DiT, VAE, and—when text_gpu != gpu—Qwen3VL text tower once at startup so
// warm 1024x1024 6-step requests run in ~1.6 s with zero weight reloads).
class H3ResidentEngine {
 public:
  H3ResidentEngine(const std::string& model_dir, int gpu, int text_gpu,
                   bool fp8, int dit_gpu2 = -1);
  ~H3ResidentEngine();
  H3ResidentEngine(const H3ResidentEngine&) = delete;
  H3ResidentEngine& operator=(const H3ResidentEngine&) = delete;

  std::string generate_png(const std::string& prompt, int width, int height,
                           uint64_t seed, H3Timings* t = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::h3
