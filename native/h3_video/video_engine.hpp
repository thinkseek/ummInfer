// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA end-to-end MiniMax-H3 Video+Audio inference engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "umminfer/native/hot_reload_abi.hpp"

namespace umminfer::h3 {
class SharedH3TextEncoder;
}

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
  int text_gpu = -1;                 // < 0 => same as gpu; != gpu => resident dual-GPU Qwen3VL
  int dit_gpu2 = -1;                 // >= 0 && != gpu (or UMM_H3_VIDEO_TP=2) => NVLink TP=2 DiT
  // Explicit generalized TP=N DiT GPU list, size 1/2/4, rank 0 on `gpu`.
  // Non-empty wins over dit_gpu2 and UMM_H3_VIDEO_DIT_GPUS.
  std::vector<int> dit_gpus;
  float teacache_thresh = 0.0f;      // 0 = exact (OFF); >0 (e.g. 0.06/0.10) = TeaCache step reuse
  // FL2VA first-frame I2V. first_frame_bytes is encoded PNG/JPEG. Empty means
  // T2V and must keep the historical path bit-exact.
  std::string first_frame_bytes;
  bool anchor_explicit = false;      // fail-closed anchor provenance gate
  std::string anchor_sha256;          // optional lowercase hex digest of bytes
};

struct H3VideoTimings {
  long load_ms = 0;
  long text_encode_ms = 0;
  long dit_ms = 0;
  long video_vae_ms = 0;
  long vae_encode_ms = 0;   // FL2VA first-frame encoder (0 for T2V)
  long audio_vae_ms = 0;
  long mux_ms = 0;
  long total_ms = 0;
  size_t peak_vram_bytes = 0;
  int resolved_frames = 0;
  int dit_steps = 0;
  int seq_len = 0;
  int dit_evals = 0;                 // Actual DiT forwards (< dit_steps when TeaCache skips)
  bool prompt_cache_hit = false;
};

// Runs full text -> 3-modality H3VideoDiT -> 3D Video VAE + Audio VAE -> WAV/MP4.
void run_h3_video(const H3VideoParams& params,
                  H3VideoTimings* timings = nullptr);

// P3b L3 native CUDA kernel hot-reload result (matches inkling2/qwen38 ABI).
struct H3VideoKernelReloadResult {
  bool committed = false;
  uint64_t logic_generation = 1;
  uint64_t incarnation = 1;
  double drain_ms = 0.0;
  double load_ms = 0.0;
  double total_ms = 0.0;
  std::string sha256;
  std::string error;
  umminfer::native_hot_reload::CudaGraphGuardStats guard_stats;
};

// Resident MiniMax-H3 Video+Audio engine for production serving.
// Keeps H3VideoDiT + 3D Video VAE (FP8/BF16) + BigVGAN Audio VAE + CUDA Graph
// workspaces 100% resident in GPU VRAM, plus an LRU prompt-embedding cache
// (default 16 prompts) and optional dual-GPU resident Qwen3VL text encoder.
// Warm requests run with load_ms = 0 and zero weight reloads.
class H3VideoResidentEngine {
 public:
  H3VideoResidentEngine(const std::string& model_dir, int gpu = 0,
                        int text_gpu = -1, bool fp8 = true,
                        size_t prompt_cache_capacity = 16,
                        int dit_gpu2 = -1,
                        const std::vector<int>& dit_gpus = {},
                        std::shared_ptr<h3::SharedH3TextEncoder> shared_text =
                            nullptr);

  // Source-compatibility overload: pre-existing callers pass shared_text as
  // the seventh positional argument (before dit_gpus was inserted).
  H3VideoResidentEngine(const std::string& model_dir, int gpu, int text_gpu,
                        bool fp8, size_t prompt_cache_capacity, int dit_gpu2,
                        std::shared_ptr<h3::SharedH3TextEncoder> shared_text);
  ~H3VideoResidentEngine();
  H3VideoResidentEngine(const H3VideoResidentEngine&) = delete;
  H3VideoResidentEngine& operator=(const H3VideoResidentEngine&) = delete;

  // Pre-encodes and caches prompt embeddings in a single Qwen3VL pass.
  void preencode_prompts(const std::vector<std::string>& prompts);

  // Test/parity seam: inject a raw Qwen3VL hidden-state [num_tokens, 5120]
  // BF16 embedding for `prompt` into the LRU cache. Used by the SM90 I2V
  // parity harness to feed reference FL2VA presentation embeddings.
  void test_seed_prompt_embedding(const std::string& prompt,
                                  const uint16_t* hidden_bf16, int num_tokens);

  // Generates MP4+WAV reusing resident models, workspaces, and prompt cache.
  void generate(const H3VideoParams& params, H3VideoTimings* timings = nullptr);

  // P3b L3 live .cubin hot-reload: drains active GPU stream(s), validates
  // SHA-256 and required kernel symbols (fail-closed), invalidates captured
  // VideoDitWorkspace & VideoVaeTileWorkspace CUDA Graphs via CudaGraphGuard,
  // swaps CUfunction dispatch pointers, advances logic_generation via 2PC, and
  // unloads retired CUmodule — ZERO weight reload.
  H3VideoKernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256 = "");

  // Reverts hot kernel dispatch back to statically linked built-in CUDA kernels.
  H3VideoKernelReloadResult rollback_kernels_cubin();

  // Structured JSON status of P3b hot-reload state, CudaGraphGuard stats, and
  // weight residency.
  std::string hot_reload_status_json() const;

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const;
  uint64_t bump_logic_generation();
  uint64_t bump_layout_epoch();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::h3_video
