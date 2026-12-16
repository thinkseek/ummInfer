// SPDX-License-Identifier: Apache-2.0
// Exact 80-dim Kaldi Fbank frontend matching torchaudio.compliance.kaldi.fbank
// defaults used by Alibaba 3D-Speaker CAM++:
//   sample_frequency=16000, num_mel_bins=80, frame_length=25ms (400),
//   frame_shift=10ms (160), remove_dc_offset=True, preemphasis=0.97,
//   window_type="povey", low_freq=20, high_freq=8000, snip_edges=True,
//   per-utterance CMN mean subtraction.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace umminfer::audio_front {

// Shared in-place radix-2 Cooley-Tukey FFT/iFFT for N = 512.
inline void fft512(float* re, float* im, bool inverse) {
  constexpr int N = 512;
  constexpr double kPi = 3.14159265358979323846;
  // Bit-reversal permutation.
  for (int i = 1, j = 0; i < N; ++i) {
    int bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  const double sign = inverse ? 1.0 : -1.0;
  for (int len = 2; len <= N; len <<= 1) {
    const double ang = sign * 2.0 * kPi / static_cast<double>(len);
    const double wlen_r = std::cos(ang);
    const double wlen_i = std::sin(ang);
    const int half = len >> 1;
    for (int i = 0; i < N; i += len) {
      double wr = 1.0;
      double wi = 0.0;
      for (int j = 0; j < half; ++j) {
        const double ur = re[i + j];
        const double ui = im[i + j];
        const double vr = re[i + j + half] * wr - im[i + j + half] * wi;
        const double vi = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = static_cast<float>(ur + vr);
        im[i + j] = static_cast<float>(ui + vi);
        re[i + j + half] = static_cast<float>(ur - vr);
        im[i + j + half] = static_cast<float>(ui - vi);
        const double nwr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = nwr;
      }
    }
  }
  if (inverse) {
    constexpr float kInvN = 1.0f / static_cast<float>(N);
    for (int i = 0; i < N; ++i) {
      re[i] *= kInvN;
      im[i] *= kInvN;
    }
  }
}

class KaldiFbank80 {
 public:
  static constexpr int kSampleRate = 16000;
  static constexpr int kFrameLen = 400;   // 25 ms
  static constexpr int kFrameShift = 160; // 10 ms
  static constexpr int kFftSize = 512;
  static constexpr int kNumBins = kFftSize / 2 + 1;  // 257
  static constexpr int kNumMels = 80;

  KaldiFbank80() {
    constexpr double kPi = 3.14159265358979323846;
    // Kaldi Povey window: (0.5 - 0.5 * cos(2*pi*n / (N-1)))^0.85
    for (int n = 0; n < kFrameLen; ++n) {
      const double a = 2.0 * kPi * static_cast<double>(n) /
                       static_cast<double>(kFrameLen - 1);
      window_[n] = static_cast<float>(std::pow(0.5 - 0.5 * std::cos(a), 0.85));
    }
    // Kaldi mel filterbank: mel(f) = 1127 * ln(1 + f / 700), low=20, high=8000.
    auto hz_to_mel = [](double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); };
    const double mel_low = hz_to_mel(20.0);
    const double mel_high = hz_to_mel(static_cast<double>(kSampleRate) * 0.5);
    const double mel_delta = (mel_high - mel_low) / static_cast<double>(kNumMels + 1);
    const double fft_bin_width =
        static_cast<double>(kSampleRate) / static_cast<double>(kFftSize);

    mel_fb_.assign(static_cast<size_t>(kNumMels) * kNumBins, 0.0f);
    for (int m = 0; m < kNumMels; ++m) {
      const double left_mel = mel_low + m * mel_delta;
      const double center_mel = mel_low + (m + 1) * mel_delta;
      const double right_mel = mel_low + (m + 2) * mel_delta;
      for (int k = 0; k < kNumBins - 1; ++k) {
        const double mel = hz_to_mel(fft_bin_width * k);
        const double up = (mel - left_mel) / (center_mel - left_mel);
        const double down = (right_mel - mel) / (right_mel - center_mel);
        const double w = std::max(0.0, std::min(up, down));
        mel_fb_[static_cast<size_t>(m) * kNumBins + k] = static_cast<float>(w);
      }
    }
  }

  // Computes [T, 80] CMN-normalized Kaldi log-mel features (row-major [t*80 + m]).
  // Returns number of frames T (0 if n < kFrameLen).
  int compute(const float* pcm_16k, size_t n, std::vector<float>& out_tf,
              bool apply_cmn = true) const {
    if (pcm_16k == nullptr || n < static_cast<size_t>(kFrameLen)) {
      out_tf.clear();
      return 0;
    }
    const int num_frames =
        1 + static_cast<int>((n - kFrameLen) / static_cast<size_t>(kFrameShift));
    out_tf.assign(static_cast<size_t>(num_frames) * kNumMels, 0.0f);

    std::array<float, kFftSize> re{};
    std::array<float, kFftSize> im{};
    std::array<float, kNumBins> power{};
    std::array<double, kNumMels> mean{};
    constexpr float kPreemph = 0.97f;
    constexpr float kEps = 1.1920929e-7f;  // float32 eps matching torchaudio kaldi

    for (int t = 0; t < num_frames; ++t) {
      const float* frame = pcm_16k + static_cast<size_t>(t) * kFrameShift;
      double dc = 0.0;
      for (int i = 0; i < kFrameLen; ++i) dc += frame[i];
      const float dc_f = static_cast<float>(dc / static_cast<double>(kFrameLen));

      // DC removal + pre-emphasis (Kaldi: x[0] = (1 - preemph) * x0,
      // x[i] = x[i] - preemph * x[i-1]) + Povey window.
      float prev = frame[0] - dc_f;
      re[0] = (prev - kPreemph * prev) * window_[0];
      for (int i = 1; i < kFrameLen; ++i) {
        const float cur = frame[i] - dc_f;
        re[i] = (cur - kPreemph * prev) * window_[i];
        prev = cur;
      }
      for (int i = kFrameLen; i < kFftSize; ++i) re[i] = 0.0f;
      im.fill(0.0f);

      fft512(re.data(), im.data(), /*inverse=*/false);
      for (int k = 0; k < kNumBins; ++k) {
        power[k] = re[k] * re[k] + im[k] * im[k];
      }

      float* dst = out_tf.data() + static_cast<size_t>(t) * kNumMels;
      for (int m = 0; m < kNumMels; ++m) {
        const float* fb = mel_fb_.data() + static_cast<size_t>(m) * kNumBins;
        float e = 0.0f;
        for (int k = 0; k < kNumBins - 1; ++k) e += fb[k] * power[k];
        const float v = std::log(std::max(e, kEps));
        dst[m] = v;
        mean[m] += v;
      }
    }

    if (apply_cmn && num_frames > 0) {
      const double inv_t = 1.0 / static_cast<double>(num_frames);
      for (int m = 0; m < kNumMels; ++m) {
        const float mu = static_cast<float>(mean[m] * inv_t);
        for (int t = 0; t < num_frames; ++t) {
          out_tf[static_cast<size_t>(t) * kNumMels + m] -= mu;
        }
      }
    }
    return num_frames;
  }

 private:
  std::array<float, kFrameLen> window_{};
  std::vector<float> mel_fb_;
};

}  // namespace umminfer::audio_front
