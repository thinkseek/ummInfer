// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "feature_frontend.hpp"

#if defined(__has_include)
#if __has_include("umminfer/native/hot_reload_abi.hpp")
#include "umminfer/native/hot_reload_abi.hpp"
#else
#include "../../include/umminfer/native/hot_reload_abi.hpp"
#endif
#else
#include "../../include/umminfer/native/hot_reload_abi.hpp"
#endif

namespace umminfer::native {

// True once the caller's request was aborted. Empty means never abort.
using AbortCheck = std::function<bool()>;

// Raised at a cancellation boundary. The caller settles the request on its
// existing abort path.
class RequestAborted : public std::runtime_error {
 public:
  explicit RequestAborted(std::string message)
      : std::runtime_error(std::move(message)) {}
};

// P3b L3 native CUDA kernel hot-reload result (matches inkling2::Engine ABI).
struct AsrKernelReloadResult {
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

// Loads the real Qwen3-ASR checkpoint (BF16 safetensors) onto one GPU and
// runs greedy transcription. No framework: cuBLAS GEMM plus hand-written
// kernels in cuda_kernels.cu.
class AsrEngine {
 public:
  explicit AsrEngine(const std::string& model_dir, int gpu_id = 0);
  ~AsrEngine();
  AsrEngine(const AsrEngine&) = delete;
  AsrEngine& operator=(const AsrEngine&) = delete;

  // Runs the audio tower + decoder and returns generated token ids. The abort
  // check runs at every audio-tower layer, every prefill layer and every
  // generated token; an aborted request raises RequestAborted at that point.
  // An empty check keeps the original behaviour bit for bit.
  std::vector<int> transcribe_tokens(const MelFeatures& mel, int max_new_tokens = 256,
                                     const AbortCheck& abort = {});

  // Drain active GPU stream, validate & load a compiled .cubin
  // (asr_kernels_hot.cu) via CUDA Driver API (cuModuleLoadData), invalidate
  // captured decode CUDA Graph (O(1) CudaGraphGuard recapture on next
  // transcribe), swap CUfunction pointers, bump logic_generation via 2PC, and
  // unload retired CUmodule — ZERO weight reload.
  AsrKernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256 = "");

  // Revert ASR decode dispatch back to statically linked built-in CUDA kernels.
  AsrKernelReloadResult rollback_kernels_cubin();

  // Structured JSON status of P3b hot-reload state, CudaGraphGuard stats, and
  // weight residency.
  std::string hot_reload_status_json() const;

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const;
  uint64_t bump_logic_generation();
  uint64_t bump_layout_epoch();

  // Number of audio placeholder tokens for a valid-frame count, matching
  // transformers _get_feat_extract_output_lengths.
  static int audio_token_count(int valid_frames);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::native
