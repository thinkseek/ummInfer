// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA CosyVoice2/Step-Audio token2wav: UpsampleConformer encoder +
// CausalConditionalCFM (16L DiT, 10 Euler steps, CFG 0.7) + HiFT vocoder.
// Host-parseable; CUDA lives in minicpmo_token2wav.cu.
#pragma once

#include "minicpmo_tts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::minicpmo {

inline constexpr float kPi = 3.14159265358979323846f;

// np.hamming(n) / scipy hamming: symmetric window, denominator n-1.
inline std::vector<float> hamming_window_f32(int n) {
  std::vector<float> w(n);
  for (int i = 0; i < n; ++i)
    w[i] = 0.54f - 0.46f * std::cos(2.0f * kPi * i / (n - 1));
  return w;
}

// Periodic Hann window (torch.hann_window(n, periodic=True)), used for the
// HiFT source STFT and inverse STFT.
inline std::vector<float> hann_periodic_f32(int n) {
  std::vector<float> w(n);
  for (int i = 0; i < n; ++i)
    w[i] = 0.5f - 0.5f * std::cos(2.0f * kPi * i / n);
  return w;
}

inline int mel_frames_to_samples(int frames) { return frames * kHiftHop; }

// Fade in/out overlap-add exactly like token2wav.fade_in_out.
// `cur` is the new chunk waveform (length >= overlap); `prev_tail` is the
// previous chunk's cached trailing `overlap` samples. Returns a copy of `cur`
// whose first `overlap` samples are crossfaded with `prev_tail`.
inline std::vector<float> crossfade_overlap(const std::vector<float>& cur,
                                          const std::vector<float>& prev_tail,
                                          const std::vector<float>& window) {
  const int ov = static_cast<int>(window.size()) / 2;
  std::vector<float> out = cur;
  for (int i = 0; i < ov && i < (int)out.size() && i < (int)prev_tail.size();
       ++i) {
    out[i] = cur[i] * window[i] + prev_tail[i] * window[ov + i];
  }
  return out;
}

// One emitted chunk: flow mel (time-major [T,80]) and the post-crossfade PCM
// for this chunk (already trimmed for non-last chunks).
struct Token2WavChunk {
  std::vector<float> mel;   // [T*80], time-major
  int mel_frames = 0;
  std::vector<float> pcm;   // mono 24 kHz float in [-1,1]
  bool last = false;
};

class MinicpmoToken2Wav {
 public:
  struct Impl;  // public so the CUDA translation unit's free runners can name it
  MinicpmoToken2Wav();
  ~MinicpmoToken2Wav();
  MinicpmoToken2Wav(const MinicpmoToken2Wav&) = delete;
  MinicpmoToken2Wav& operator=(const MinicpmoToken2Wav&) = delete;

  // Load flow.safetensors + hift.safetensors from `token2wav_dir`
  // (the assets/token2wav directory). Weights are already FP32 and
  // weight-norm folded by the offline prep step.
  bool load(const std::string& token2wav_dir, int gpu_device = 0,
            std::string* error = nullptr);
  bool loaded() const;

  // Initialise streaming caches from a prompt. prompt_tokens length Tp;
  // prompt_mel is [Tp*2, 80] time-major; spk is 192-d CAM++ embedding.
  void setup(const std::vector<int>& prompt_tokens,
             const std::vector<float>& prompt_mel,
             const std::vector<float>& spk192);

  // Run one planned flow window (<=28 codes) through Flow + HiFT with the
  // cached mel/source/speech state and overlap crossfade. `last` marks the
  // terminal flush (keeps the 160 ms tail).
  Token2WavChunk process_window(const std::vector<int>& window, bool last);

  // Convenience: feed a raw S3 code stream, plan windows exactly like the
  // MiniCPM caller and return concatenated PCM for the whole utterance.
  std::vector<float> synthesize(const std::vector<int>& codes,
                                const std::vector<int>& prompt_tokens,
                                const std::vector<float>& prompt_mel,
                                const std::vector<float>& spk192);

  // Reset HiFT/flow streaming state but keep weights.
  void reset_stream();

  // Inject the deterministic 80 x 30000 noise table used by the reference
  // (parity harness). Runtime otherwise seeds its own.
  void set_noise_table(const std::vector<float>& noise_80x30000);

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::minicpmo
