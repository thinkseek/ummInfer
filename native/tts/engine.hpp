// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "abort.hpp"
#include "umminfer/native/hot_reload_abi.hpp"

namespace umminfer::native {

// P3b L3 native CUDA kernel hot-reload result (matches inkling2/qwen38 ABI).
struct TtsKernelReloadResult {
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

// Loads the two Qwen3-TTS checkpoints onto one GPU and runs greedy
// CustomVoice synthesis to 24 kHz float samples. No framework: hand-written
// CUDA kernels only; talker in BF16 with FP32 norm/softmax, codec in FP32.
class TtsEngine {
 public:
  explicit TtsEngine(const std::string& model_dir, int gpu_id = 0);
  ~TtsEngine();
  TtsEngine(const TtsEngine&) = delete;
  TtsEngine& operator=(const TtsEngine&) = delete;

  // Optional phase times, measured by the engine in milliseconds. first_frame
  // is the time to the first generated codec frame; first_audio is the time to
  // the first emitted sample when a stream sink is installed.
  struct SynthTimings {
    double first_frame_ms = -1;
    double first_audio_ms = -1;
    double total_ms = -1;
    // Observability only: these fields never change decode or public schemas.
    int generated_frames = 0;
    bool natural_eos = false;
  };

  // Receives the newly decoded samples at a codec-frame boundary. first_frame
  // is the index of the first codec frame in this chunk; the concatenation of
  // every chunk equals the vector synthesize returns, bit for bit. The final
  // chunk is shortened by the trailing-noise trim and can then hold fewer
  // samples than frames * 1920, so a consumer must size it by the chunk.
  // Chunks are delayed by up to 1.04 s of audio so the end can still be
  // trimmed; the first chunk is not delayed.
  using StreamSink = std::function<void(const std::vector<float>& samples,
                                        int first_frame, int frames)>;

  // text_ids is the full wrapped prompt; language/speaker are codec ids.
  // Greedy synthesis returning 24 kHz mono float samples in [-1, 1]. The abort
  // check runs at every frame boundary; an aborted request raises
  // RequestAborted. An empty check keeps the original behaviour bit for bit.
  // With a stream sink, each chunk decodes the frame prefix produced so far
  // and only its new tail samples are kept, so the returned vector is the
  // concatenation of the chunks by construction. Per-utterance codec state is
  // reset explicitly, and the talker applies repetition penalty once per
  // distinct emitted id rather than racing duplicate history entries. The
  // returned waveform is trimmed of the decoder's trailing noise; a streamed
  // utterance of a single
  // chunk (at most 160 ms of audio) is returned untrimmed.
  std::vector<float> synthesize(const std::vector<int>& text_ids, int language_id,
                                int speaker_id, int max_frames,
                                const AbortCheck& abort = {},
                                SynthTimings* timings = nullptr,
                                const StreamSink& on_chunk = {});

  // True when the loaded checkpoint is a Base voice-cloning model (x-vector).
  bool is_base() const;

  // Base x-vector-only voice cloning from 24 kHz mono FP32 PCM.
  std::vector<float> extract_speaker_embedding(const std::vector<float>& ref_pcm_24k);
  std::vector<float> synthesize_clone(const std::vector<int>& text_ids, int language_id,
                                      const std::vector<float>& speaker_embedding,
                                      int max_frames, const AbortCheck& abort = {},
                                      SynthTimings* timings = nullptr,
                                      const StreamSink& on_chunk = {});

  // P3b L3 live .cubin kernel hot-reload (ZERO weight reload).
  // Drains the active stream, validates SHA-256 and all required kernel symbols
  // fail-closed before mutating live dispatch, invalidates captured Talker and
  // Code Predictor CUDA Graphs (O(1) CudaGraphGuard recapture on next call),
  // advances logic_generation via 2PC, and unloads any retired CUmodule.
  TtsKernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256 = "");

  // Revert hot-swappable dispatch back to statically linked built-in kernels.
  TtsKernelReloadResult rollback_kernels_cubin();

  // Structured JSON status of P3b hot-reload state, CudaGraphGuard counters,
  // and weight residency.
  std::string hot_reload_status_json() const;

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const;

 private:
  std::vector<float> synthesize_impl(const std::vector<int>& text_ids, int language_id,
                                     int speaker_id,
                                     const std::vector<float>* speaker_embedding,
                                     int max_frames, const AbortCheck& abort,
                                     SynthTimings* timings, const StreamSink& on_chunk);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// True when the chunks a stream sink received, concatenated in order, equal
// the waveform the same synthesize call returned. `first_diff` receives the
// index of the first unequal sample, or the common length when one vector is a
// prefix of the other. Host-only and inline so the host tests can check it
// without the CUDA engine.
inline bool stream_matches(const std::vector<float>& streamed,
                           const std::vector<float>& terminal,
                           size_t* first_diff = nullptr) {
  size_t i = 0;
  const size_t common = streamed.size() < terminal.size() ? streamed.size()
                                                          : terminal.size();
  while (i < common && streamed[i] == terminal[i]) ++i;
  if (first_diff != nullptr) *first_diff = i;
  return streamed.size() == terminal.size() && i == common;
}

}  // namespace umminfer::native
