// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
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

// Sampling knobs for the TTS talker c0 (codebook 0) selection. The defaults
// select deterministic greedy argmax, so a default-constructed request runs the
// exact legacy path bit for bit. CP codes 1..15 always stay greedy.
struct TtsSamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint64_t seed = 0;
};

// SplitMix64 mixing finalizer. Used once to expand a user seed into the
// xorshift64* state. Pure and host-only.
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Deterministic host-side top-p (nucleus) sampler for the c0 codec head.
// One instance owns one RNG stream per synthesis call, so successive frames
// draw successive values. No CUDA calls; header-only so host tests can include
// engine.hpp directly.
class TtsTopPSampler {
 public:
  // seed == 0 is replaced by a fixed nonzero constant before mixing because
  // zero is an absorbing xorshift state; the mixed state is guarded as well.
  explicit TtsTopPSampler(uint64_t seed) {
    constexpr uint64_t kZeroSeedSalt = 0x243f6a8885a308d3ULL;
    state_ = splitmix64(seed != 0 ? seed : kZeroSeedSalt);
    if (state_ == 0) state_ = kZeroSeedSalt;
  }

  // Draws one original logits index. temperature <= 0 or non-finite selects
  // argmax; a degenerate probability vector also falls back to argmax.
  int sample(const float* logits, int vocab, float temperature, float top_p) {
    if (logits == nullptr || vocab <= 0) return 0;
    const int greedy = argmax_index(logits, vocab);
    if (!std::isfinite(temperature) || temperature <= 0.0f) return greedy;
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;

    scratch_prob_.resize(static_cast<size_t>(vocab));
    scratch_index_.resize(static_cast<size_t>(vocab));

    const float inv_temp = 1.0f / temperature;
    float max_scaled = -INFINITY;
    for (int i = 0; i < vocab; ++i) {
      const float z = logits[i];
      // NaN is corruption; fall back to argmax. -INFINITY is the kernel's
      // "forbidden token" sentinel (suppress/ban) and becomes zero probability
      // below, so it must not abort the whole sampling step.
      if (std::isnan(z)) return greedy;
      if (std::isinf(z) && z > 0.0f) return greedy;
      const float scaled = z * inv_temp;
      scratch_prob_[i] = scaled;
      if (scaled > max_scaled) max_scaled = scaled;
    }
    if (!std::isfinite(max_scaled)) return greedy;

    float sum = 0.0f;
    for (int i = 0; i < vocab; ++i) {
      if (scratch_prob_[i] == -INFINITY) {
        scratch_prob_[i] = 0.0f;
        continue;
      }
      const float p = expf(scratch_prob_[i] - max_scaled);
      if (!std::isfinite(p)) return greedy;
      scratch_prob_[i] = p;
      sum += p;
    }
    if (!std::isfinite(sum) || sum <= 0.0f) return greedy;

    for (int i = 0; i < vocab; ++i) scratch_index_[i] = i;
    std::sort(scratch_index_.begin(), scratch_index_.end(),
              [this](int a, int b) {
                const float pa = scratch_prob_[a];
                const float pb = scratch_prob_[b];
                if (pa != pb) return pa > pb;  // descending probability
                return a < b;                  // ascending index tie-break
              });

    // Nucleus: keep through the first token whose cumulative mass reaches
    // top_p. Zero-probability sentinel tokens never enter the nucleus.
    int keep = 0;
    float nucleus_sum = 0.0f;
    if (top_p < 1.0f) {
      float cumulative = 0.0f;
      for (int n = 0; n < vocab; ++n) {
        const float p = scratch_prob_[scratch_index_[n]];
        if (p <= 0.0f) break;
        cumulative += p;
        ++keep;
        if (cumulative >= top_p * sum) break;
      }
      nucleus_sum = cumulative;
      if (keep == 0 || !(nucleus_sum > 0.0f) || !std::isfinite(nucleus_sum)) {
        return scratch_index_[0];
      }
    } else {
      // top_p == 1: keep every positive-probability token, excluding the
      // zero-prob tail so the final fallback cannot pick a forbidden id.
      for (int n = 0; n < vocab; ++n) {
        if (scratch_prob_[scratch_index_[n]] <= 0.0f) break;
        ++keep;
      }
      nucleus_sum = sum;
      if (keep == 0) return scratch_index_[0];
    }

    // 53-bit uniform draw in [0, 1): top 53 bits of the next xorshift64* word
    // times 2^-53.
    const uint64_t rng_state = next_u64();
    const double u = static_cast<double>(rng_state >> 11) *
                     (1.0 / 9007199254740992.0);

    // Walk the nucleus cumulative distribution, renormalized to its own mass.
    double cumulative = 0.0;
    for (int n = 0; n < keep; ++n) {
      cumulative += static_cast<double>(scratch_prob_[scratch_index_[n]]) /
                    static_cast<double>(nucleus_sum);
      if (u < cumulative) return scratch_index_[n];
    }
    return scratch_index_[0];
  }

 private:
  // Lowest-index argmax with strict '>', so NaN entries never win.
  static int argmax_index(const float* logits, int vocab) {
    int best = 0;
    for (int i = 1; i < vocab; ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  // xorshift64* transition: updates the carried state with the three
  // xor-shifts and returns the multiplied output word.
  uint64_t next_u64() {
    uint64_t x = state_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state_ = x;
    return x * 0x2545f4914f6cdd1dULL;
  }

  uint64_t state_;
  std::vector<float> scratch_prob_;
  std::vector<int> scratch_index_;
};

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
                                const StreamSink& on_chunk = {},
                                const TtsSamplingParams& sampling = {});

  // True when the loaded checkpoint is a Base voice-cloning model (x-vector).
  bool is_base() const;

  // Base x-vector-only voice cloning from 24 kHz mono FP32 PCM.
  std::vector<float> extract_speaker_embedding(const std::vector<float>& ref_pcm_24k);
  std::vector<float> synthesize_clone(const std::vector<int>& text_ids, int language_id,
                                      const std::vector<float>& speaker_embedding,
                                      int max_frames, const AbortCheck& abort = {},
                                      SynthTimings* timings = nullptr,
                                      const StreamSink& on_chunk = {},
                                      const TtsSamplingParams& sampling = {});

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
                                     SynthTimings* timings, const StreamSink& on_chunk,
                                     const TtsSamplingParams& sampling);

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
