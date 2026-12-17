// SPDX-License-Identifier: Apache-2.0
#include "firered_asr2/kaldi_fbank.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace umminfer::firered_asr2 {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline float hz_to_mel(float hz) {
  return 1127.0f * std::log(1.0f + hz / 700.0f);
}

// In-place radix-2 Cooley-Tukey FFT (N = 512).
void fft512(float* re, float* im) {
  constexpr int N = KaldiFbankFrontend::kFftSize;
  int j = 0;
  for (int i = 1; i < N; ++i) {
    int bit = N >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (int len = 2; len <= N; len <<= 1) {
    const double ang = -2.0 * kPi / static_cast<double>(len);
    const float wlen_re = static_cast<float>(std::cos(ang));
    const float wlen_im = static_cast<float>(std::sin(ang));
    for (int i = 0; i < N; i += len) {
      float w_re = 1.0f;
      float w_im = 0.0f;
      const int half = len >> 1;
      for (int k = 0; k < half; ++k) {
        const float u_re = re[i + k];
        const float u_im = im[i + k];
        const float v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
        const float v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
        re[i + k] = u_re + v_re;
        im[i + k] = u_im + v_im;
        re[i + k + half] = u_re - v_re;
        im[i + k + half] = u_im - v_im;
        const float next_w_re = w_re * wlen_re - w_im * wlen_im;
        w_im = w_re * wlen_im + w_im * wlen_re;
        w_re = next_w_re;
      }
    }
  }
}

}  // namespace

KaldiFbankFrontend::KaldiFbankFrontend()
    : povey_window_(kFrameLength), mel_bins_(kNumBins) {
  // Exact Kaldi Povey window: (0.5 - 0.5 * cos(2*pi*i / (N-1)))^0.85
  const double a = 2.0 * kPi / static_cast<double>(kFrameLength - 1);
  for (int i = 0; i < kFrameLength; ++i) {
    const double w = 0.5 - 0.5 * std::cos(a * static_cast<double>(i));
    povey_window_[i] = static_cast<float>(std::pow(w, 0.85));
  }

  // Exact Kaldi MelBanks (kaldi-native-fbank / kaldi/src/feat/mel-computations.cc)
  const float nyquist = 0.5f * static_cast<float>(kSampleRate);
  const float fft_bin_width =
      static_cast<float>(kSampleRate) / static_cast<float>(kFftSize);
  const float mel_low = hz_to_mel(kLowFreq);
  const float mel_high = hz_to_mel(kHighFreq);
  const float mel_delta =
      (mel_high - mel_low) / static_cast<float>(kNumBins + 1);
  const int num_fft_bins = kFftSize / 2;

  for (int b = 0; b < kNumBins; ++b) {
    const float left_mel = mel_low + static_cast<float>(b) * mel_delta;
    const float center_mel = mel_low + static_cast<float>(b + 1) * mel_delta;
    const float right_mel = mel_low + static_cast<float>(b + 2) * mel_delta;
    int first_idx = -1;
    int last_idx = -1;
    std::vector<float> tmp(num_fft_bins, 0.0f);
    for (int i = 0; i < num_fft_bins; ++i) {
      const float freq = fft_bin_width * static_cast<float>(i);
      if (freq > nyquist) break;
      const float mel = hz_to_mel(freq);
      if (mel > left_mel && mel < right_mel) {
        float w = (mel <= center_mel)
                      ? ((mel - left_mel) / (center_mel - left_mel))
                      : ((right_mel - mel) / (right_mel - center_mel));
        tmp[i] = w;
        if (first_idx == -1) first_idx = i;
        last_idx = i;
      }
    }
    if (first_idx >= 0) {
      mel_bins_[b].first_bin = first_idx;
      mel_bins_[b].weights.assign(tmp.begin() + first_idx,
                                  tmp.begin() + last_idx + 1);
    }
  }
}

void KaldiFbankFrontend::set_cmvn(const std::vector<float>& mean,
                                  const std::vector<float>& inv_std) {
  if (static_cast<int>(mean.size()) != kNumBins ||
      static_cast<int>(inv_std.size()) != kNumBins) {
    throw std::invalid_argument("KaldiFbankFrontend CMVN size must equal 80");
  }
  cmvn_mean_ = mean;
  cmvn_inv_std_ = inv_std;
  has_cmvn_ = true;
}

FbankFeatures KaldiFbankFrontend::compute(
    const std::vector<float>& samples_norm) const {
  FbankFeatures out;
  out.num_bins = kNumBins;
  const int n = static_cast<int>(samples_norm.size());
  if (n < kFrameLength) {
    return out;
  }
  // Exact Kaldi snip_edges=true frame count.
  const int num_frames = 1 + (n - kFrameLength) / kFrameShift;
  out.num_frames = num_frames;
  out.data.resize(static_cast<size_t>(num_frames) * kNumBins);

  constexpr float kEps = std::numeric_limits<float>::epsilon();  // 1.1920929e-7
  float re[kFftSize];
  float im[kFftSize];
  float power[kFftSize / 2 + 1];

  for (int f = 0; f < num_frames; ++f) {
    const int offset = f * kFrameShift;
    // Scale normalized [-1, 1] PCM to Kaldi int16 float range [-32768, 32767].
    float mean = 0.0f;
    for (int i = 0; i < kFrameLength; ++i) {
      const float s = samples_norm[offset + i] * 32768.0f;
      re[i] = s;
      mean += s;
    }
    mean /= static_cast<float>(kFrameLength);
    // Remove DC offset.
    for (int i = 0; i < kFrameLength; ++i) {
      re[i] -= mean;
    }
    // Kaldi preemphasis (in-place reverse pass; sample 0 uses x[0] - preemph*x[0]).
    for (int i = kFrameLength - 1; i > 0; --i) {
      re[i] -= kPreemph * re[i - 1];
    }
    re[0] -= kPreemph * re[0];

    // Povey window + zero pad to 512.
    for (int i = 0; i < kFrameLength; ++i) {
      re[i] *= povey_window_[i];
      im[i] = 0.0f;
    }
    for (int i = kFrameLength; i < kFftSize; ++i) {
      re[i] = 0.0f;
      im[i] = 0.0f;
    }

    fft512(re, im);

    for (int i = 0; i <= kFftSize / 2; ++i) {
      power[i] = re[i] * re[i] + im[i] * im[i];
    }

    float* dst = out.data.data() + static_cast<size_t>(f) * kNumBins;
    for (int b = 0; b < kNumBins; ++b) {
      const auto& mb = mel_bins_[b];
      float energy = 0.0f;
      for (size_t k = 0; k < mb.weights.size(); ++k) {
        energy += mb.weights[k] * power[mb.first_bin + static_cast<int>(k)];
      }
      if (energy < kEps) energy = kEps;
      float val = std::log(energy);
      if (has_cmvn_) {
        val = (val - cmvn_mean_[b]) * cmvn_inv_std_[b];
      }
      dst[b] = val;
    }
  }
  return out;
}

}  // namespace umminfer::firered_asr2
