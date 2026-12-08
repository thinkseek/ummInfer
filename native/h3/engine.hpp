// SPDX-License-Identifier: Apache-2.0
// End-to-end MiniMax-H3-Image engine. Supports dual-GPU (text tower on one
// GPU, DiT+VAE on another) or single-GPU (text tower unloaded before DiT+VAE),
// in BF16 reference or Hopper SM90 FP8 E4M3 precision (UMM_H3_FP8=1 / --prec fp8).
#pragma once

#include <cstdint>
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

}  // namespace umminfer::h3
