// SPDX-License-Identifier: Apache-2.0
// Pure C++20 Kaldi-compatible 80-dim log-Mel Fbank + CMVN frontend for
// FireRedASR2-LLM (16 kHz, 25ms frame, 10ms shift, Povey window, preemph 0.97,
// snip_edges=true, remove_dc_offset=true, HTK Mel [20..8000 Hz]).
#pragma once

#include <cstddef>
#include <vector>

namespace umminfer::firered_asr2 {

struct FbankFeatures {
  int num_frames = 0;
  int num_bins = 80;
  std::vector<float> data;  // [num_frames, num_bins], row-major
};

class KaldiFbankFrontend {
 public:
  static constexpr int kSampleRate = 16000;
  static constexpr int kFrameLength = 400;   // 25 ms
  static constexpr int kFrameShift = 160;    // 10 ms
  static constexpr int kFftSize = 512;
  static constexpr int kNumBins = 80;
  static constexpr float kPreemph = 0.97f;
  static constexpr float kLowFreq = 20.0f;
  static constexpr float kHighFreq = 8000.0f;

  KaldiFbankFrontend();

  void set_cmvn(const std::vector<float>& mean,
                const std::vector<float>& inv_std);

  // Computes 80-dim log-Mel Fbank (and applies CMVN if set).
  // Input samples are normalized float32 PCM in [-1, 1] (scaled internally by
  // 32768.0f to match Kaldi/kaldiio int16 waveform scale exactly).
  FbankFeatures compute(const std::vector<float>& samples_norm) const;

 private:
  struct MelBin {
    int first_bin = 0;
    std::vector<float> weights;
  };

  std::vector<float> povey_window_;
  std::vector<MelBin> mel_bins_;
  std::vector<float> cmvn_mean_;
  std::vector<float> cmvn_inv_std_;
  bool has_cmvn_ = false;
};

}  // namespace umminfer::firered_asr2
