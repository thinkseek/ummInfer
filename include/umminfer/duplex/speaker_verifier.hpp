// SPDX-License-Identifier: Apache-2.0
// Deterministic, dependency-free MFCC speaker voiceprint.
//
// Front end: 16 kHz mono PCM16 -> 0.97 pre-emphasis -> 25 ms Hann frames with
// 10 ms hop -> 512-point radix-2 FFT -> 26 triangular Mel bands (80..7600 Hz)
// -> log energies -> DCT-II. The 13 voiceprint coefficients are DCT bins 1..13;
// bin 0 is the frame energy proxy and is omitted because it tracks microphone
// gain rather than vocal-tract shape and collapses cosine separation.
// Thirteen first-difference coefficients complete the 26 per-frame features.
// Only energy-gated voiced frames are pooled (mean and population std), giving
// the 52-dimensional embedding that is L2-normalized before cosine scoring.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "umminfer/duplex/duplex_interfaces.hpp"

namespace umminfer::duplex {

class MfccSpeakerVerifier final : public ISpeakerVerifier {
 public:
  static constexpr float kDefaultThreshold = 0.72f;
  static constexpr float kMinThreshold = 0.20f;
  static constexpr float kMaxThreshold = 0.98f;

  MfccSpeakerVerifier() = default;

  void set_threshold(float threshold) {
    if (!std::isfinite(threshold)) threshold = kDefaultThreshold;
    threshold_ = std::clamp(threshold, kMinThreshold, kMaxThreshold);
  }
  float threshold() const { return threshold_; }

  bool enroll(const std::int16_t* pcm, std::size_t n, int sample_rate) override {
    if (pcm == nullptr || n == 0 || sample_rate <= 0) return false;
    int voiced_frames = 0;
    int voiced_span = 0;
    std::vector<float> embedding =
        extract(pcm, n, sample_rate, &voiced_frames, &voiced_span);
    // Require both cumulative voiced content (a few isolated pulses must not
    // pass) and wall-clock coverage of about 0.4 s.
    if (embedding.empty() || voiced_frames < kMinVoicedFrames ||
        voiced_span < kMinVoicedSpanSamples) {
      return false;
    }
    voiceprint_ = std::move(embedding);
    enrolled_ = true;
    return true;
  }

  void clear() override {
    voiceprint_.clear();
    enrolled_ = false;
  }

  bool enrolled() const override { return enrolled_; }

  SpeakerMatch verify(const std::int16_t* pcm, std::size_t n,
                      int sample_rate) const override {
    if (!enrolled_) return {0.0f, threshold_, false};
    if (pcm == nullptr || n == 0 || sample_rate <= 0) {
      return {0.0f, threshold_, false};
    }
    int voiced_span = 0;
    std::vector<float> embedding =
        extract(pcm, n, sample_rate, nullptr, &voiced_span);
    if (embedding.empty()) return {0.0f, threshold_, false};
    float dot = 0.0f;
    for (std::size_t i = 0; i < embedding.size(); ++i) {
      dot += embedding[i] * voiceprint_[i];
    }
    const float score = std::clamp(dot, -1.0f, 1.0f);
    return {score, threshold_, score >= threshold_};
  }

 private:
  static constexpr int kTargetRate = 16000;
  static constexpr int kWindowSamples = 400;   // 25 ms
  static constexpr int kHopSamples = 160;      // 10 ms
  static constexpr int kFftSize = 512;
  static constexpr int kMelBands = 26;
  static constexpr int kMfccCount = 13;
  static constexpr int kFeatureCount = 2 * kMfccCount;
  static constexpr int kEmbeddingDim = 2 * kFeatureCount;  // mean + std
  static constexpr int kMinVoicedSamples = kTargetRate * 4 / 10;  // 0.4 s
  // Full-window coverage of a nominal 0.4 s input loses the final partial
  // (window - hop) overlap to framing.
  static constexpr int kMinVoicedSpanSamples =
      kMinVoicedSamples - (kWindowSamples - kHopSamples);
  // Cumulative voiced-frame floor. A sparse pair of short pulses can span the
  // 0.4 s window but yields only a handful of frames; this rejects that.
  static constexpr int kMinVoicedFrames = 34;

  struct Frontend {
    std::vector<float> hann;
    std::vector<std::vector<float>> mel_filters;
  };

  static const Frontend& frontend() {
    static const Frontend fe = build_frontend();
    return fe;
  }

  static Frontend build_frontend() {
    Frontend fe;
    fe.hann.resize(kWindowSamples);
    for (int i = 0; i < kWindowSamples; ++i) {
      fe.hann[static_cast<std::size_t>(i)] =
          0.5f - 0.5f * std::cos(2.0f * kPi * i / (kWindowSamples - 1));
    }
    const float low = hz_to_mel(80.0f);
    const float high = hz_to_mel(7600.0f);
    std::array<float, kMelBands + 2> mel_points{};
    for (int i = 0; i < kMelBands + 2; ++i) {
      mel_points[static_cast<std::size_t>(i)] =
          mel_to_hz(low + (high - low) * i / (kMelBands + 1));
    }
    fe.mel_filters.assign(
        kMelBands, std::vector<float>(kFftSize / 2 + 1, 0.0f));
    for (int m = 0; m < kMelBands; ++m) {
      for (int k = 0; k <= kFftSize / 2; ++k) {
        const float freq = static_cast<float>(k) * kTargetRate / kFftSize;
        const float left = mel_points[m];
        const float center = mel_points[m + 1];
        const float right = mel_points[m + 2];
        if (freq >= left && freq <= center) {
          fe.mel_filters[m][static_cast<std::size_t>(k)] =
              (freq - left) / std::max(1e-6f, center - left);
        } else if (freq >= center && freq <= right) {
          fe.mel_filters[m][static_cast<std::size_t>(k)] =
              (right - freq) / std::max(1e-6f, right - center);
        }
      }
    }
    return fe;
  }

  static constexpr float kPi = 3.14159265358979323846f;
  static float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
  }
  static float mel_to_hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
  }

  static void fft_radix2(std::vector<std::complex<float>>& a) {
    const int n = static_cast<int>(a.size());
    for (int i = 1, j = 0; i < n; ++i) {
      int bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
      const std::complex<float> root(
          std::cos(-2.0f * kPi / len), std::sin(-2.0f * kPi / len));
      for (int start = 0; start < n; start += len) {
        std::complex<float> w(1.0f, 0.0f);
        for (int j = 0; j < len / 2; ++j) {
          const std::complex<float> u = a[start + j];
          const std::complex<float> v = a[start + j + len / 2] * w;
          a[start + j] = u + v;
          a[start + j + len / 2] = u - v;
          w *= root;
        }
      }
    }
  }

  // Linear resample to 16 kHz. The wire contract is already 16 kHz; this keeps
  // the sample-rate argument meaningful for direct callers.
  static std::vector<std::int16_t> resample_16k(const std::int16_t* pcm,
                                                 std::size_t n, int sr) {
    if (sr == kTargetRate) return std::vector<std::int16_t>(pcm, pcm + n);
    const std::size_t out_n =
        static_cast<std::size_t>(static_cast<double>(n) * kTargetRate / sr);
    std::vector<std::int16_t> out(out_n);
    for (std::size_t i = 0; i < out_n; ++i) {
      const double pos = static_cast<double>(i) * sr / kTargetRate;
      const std::size_t i0 = static_cast<std::size_t>(pos);
      const float frac = static_cast<float>(pos - static_cast<double>(i0));
      const std::int16_t a = pcm[std::min(i0, n - 1)];
      const std::int16_t b = pcm[std::min(i0 + 1, n - 1)];
      out[i] = static_cast<std::int16_t>(a + (b - a) * frac);
    }
    return out;
  }

  // Returns the L2-normalized 52-dim embedding, or an empty vector when fewer
  // than two voiced frames are available. voiced_span_samples receives the
  // coverage from the first voiced window start to the last voiced window end.
  static std::vector<float> extract(const std::int16_t* pcm, std::size_t n,
                                    int sample_rate, int* voiced_frames,
                                    int* voiced_span_samples) {
    const std::vector<std::int16_t> x = resample_16k(pcm, n, sample_rate);
    if (voiced_frames != nullptr) *voiced_frames = 0;
    if (voiced_span_samples != nullptr) *voiced_span_samples = 0;
    if (x.size() < static_cast<std::size_t>(kWindowSamples)) return {};
    const Frontend& fe = frontend();
    const int frame_count =
        static_cast<int>((x.size() - kWindowSamples) / kHopSamples) + 1;

    std::vector<float> rms(static_cast<std::size_t>(frame_count), 0.0f);
    float peak = 0.0f;
    for (int f = 0; f < frame_count; ++f) {
      double energy = 0.0;
      const std::size_t base = static_cast<std::size_t>(f) * kHopSamples;
      for (int i = 0; i < kWindowSamples; ++i) {
        const float s = static_cast<float>(x[base + i]) / 32768.0f;
        energy += static_cast<double>(s) * s;
      }
      rms[f] = static_cast<float>(std::sqrt(energy / kWindowSamples));
      peak = std::max(peak, rms[f]);
    }
    // Absolute floor rejects digital silence; relative floor keeps soft frames
    // of a loud utterance while dropping gaps.
    const float gate = std::max(0.01f, 0.08f * peak);

    std::vector<std::array<float, kMfccCount>> mfcc;
    mfcc.reserve(static_cast<std::size_t>(frame_count));
    int voiced = 0;
    int first_voiced_start = -1;
    int last_voiced_end = 0;
    for (int f = 0; f < frame_count; ++f) {
      if (rms[f] < gate) continue;
      ++voiced;
      const int frame_start = f * kHopSamples;
      if (first_voiced_start < 0) first_voiced_start = frame_start;
      last_voiced_end = frame_start + kWindowSamples;
      const std::size_t base = static_cast<std::size_t>(frame_start);
      std::vector<std::complex<float>> spec(kFftSize, {0.0f, 0.0f});
      float previous = 0.0f;
      for (int i = 0; i < kWindowSamples; ++i) {
        const float sample = static_cast<float>(x[base + i]) / 32768.0f;
        const float emphasized = sample - 0.97f * previous;
        previous = sample;
        spec[static_cast<std::size_t>(i)] =
            std::complex<float>(emphasized * fe.hann[i], 0.0f);
      }
      fft_radix2(spec);
      std::array<float, kMelBands> mel{};
      for (int m = 0; m < kMelBands; ++m) {
        double sum = 0.0;
        for (int k = 0; k <= kFftSize / 2; ++k) {
          const float power = std::norm(spec[static_cast<std::size_t>(k)]);
          sum += fe.mel_filters[m][static_cast<std::size_t>(k)] * power;
        }
        mel[m] = std::log(static_cast<float>(sum) + 1e-10f);
      }
      std::array<float, kMfccCount> coeff{};
      for (int q = 0; q < kMfccCount; ++q) {
        const int k = q + 1;  // skip DCT bin 0 (energy)
        double sum = 0.0;
        for (int m = 0; m < kMelBands; ++m) {
          sum += mel[m] * std::cos(kPi * k * (m + 0.5f) / kMelBands);
        }
        // Orthonormal DCT-II scale for k >= 1.
        coeff[q] = static_cast<float>(sum * std::sqrt(2.0f / kMelBands));
      }
      mfcc.push_back(coeff);
    }
    if (voiced_frames != nullptr) *voiced_frames = voiced;
    if (voiced_span_samples != nullptr && first_voiced_start >= 0) {
      *voiced_span_samples = last_voiced_end - first_voiced_start;
    }
    const int frames = static_cast<int>(mfcc.size());
    if (frames < 2) return {};

    // Delta coefficients with half-width 2; edge frames clamp to the end.
    std::vector<std::array<float, kMfccCount>> delta(frames);
    for (int t = 0; t < frames; ++t) {
      for (int k = 0; k < kMfccCount; ++k) {
        float numerator = 0.0f;
        for (int j = 1; j <= 2; ++j) {
          const int ahead = std::clamp(t + j, 0, frames - 1);
          const int behind = std::clamp(t - j, 0, frames - 1);
          numerator += static_cast<float>(j) *
                       (mfcc[ahead][k] - mfcc[behind][k]);
        }
        delta[t][k] = numerator / 10.0f;  // 2 * sum(j^2), j=1..2
      }
    }

    auto feature = [&](int t, int d) -> float {
      return d < kMfccCount ? mfcc[t][d] : delta[t][d - kMfccCount];
    };
    std::array<float, kFeatureCount> mean{};
    std::array<float, kFeatureCount> variance{};
    for (int t = 0; t < frames; ++t) {
      for (int d = 0; d < kFeatureCount; ++d) mean[d] += feature(t, d);
    }
    for (float& value : mean) value /= static_cast<float>(frames);
    for (int t = 0; t < frames; ++t) {
      for (int d = 0; d < kFeatureCount; ++d) {
        const float diff = feature(t, d) - mean[d];
        variance[d] += diff * diff;
      }
    }

    std::vector<float> embedding(kEmbeddingDim, 0.0f);
    float norm = 0.0f;
    for (int d = 0; d < kFeatureCount; ++d) {
      const float std_dev = std::sqrt(variance[d] / frames);
      embedding[static_cast<std::size_t>(d)] = mean[d];
      embedding[static_cast<std::size_t>(kFeatureCount + d)] = std_dev;
      norm += mean[d] * mean[d] + std_dev * std_dev;
    }
    norm = std::sqrt(norm);
    if (norm < 1e-12f) return {};
    for (float& value : embedding) value /= norm;
    return embedding;
  }

  float threshold_ = kDefaultThreshold;
  bool enrolled_ = false;
  std::vector<float> voiceprint_;
};

}  // namespace umminfer::duplex
