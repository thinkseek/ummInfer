// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA end-to-end MiniMax-H3 Video+Audio inference engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace umminfer::h3_video {

struct H3VideoParams {
  std::string model_dir;
  std::string prompt;
  std::string out_mp4_path;
  std::string out_wav_path;          // Optional explicit WAV path
  std::string init_video_latent_npy; // Optional F32 [1,24,lf,lh,lw] or [24,lf,lh,lw]
  std::string init_audio_latent_npy; // Optional F32 [2,32,na] or [2*na,32]
  int width = 512;
  int height = 288;
  int frames = 22;                   // Aligned up to 17 * n + 5
  int steps = 50;                    // Scheduler grid points (steps - 1 DiT evals)
  uint64_t seed = 42;
  bool fp8 = false;
  bool use_vae_tiling = true;
  int gpu = 0;
  int warmup_runs = 0;
};

struct H3VideoTimings {
  long load_ms = 0;
  long text_encode_ms = 0;
  long dit_ms = 0;
  long video_vae_ms = 0;
  long audio_vae_ms = 0;
  long mux_ms = 0;
  long total_ms = 0;
  size_t peak_vram_bytes = 0;
  int resolved_frames = 0;
  int dit_steps = 0;
  int seq_len = 0;
};

// Runs full text -> 3-modality H3VideoDiT -> 3D Video VAE + Audio VAE -> WAV/MP4.
void run_h3_video(const H3VideoParams& params,
                  H3VideoTimings* timings = nullptr);

}  // namespace umminfer::h3_video
