// SPDX-License-Identifier: Apache-2.0
// Streaming 128-mel frontend (pure C++ host) plus the CUDA causal audio encoder
// declaration. The host half matches audio_mel.py exactly: center=False STFT,
// periodic 400-sample Hann window, 160 hop, Slaney area-normalized filterbank,
// log10 power, fixed floor and affine normalization.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fish_atd_config.hpp"

namespace fish_atd {

constexpr int kChunkFrames = 32;
constexpr int kChunkSamples = 5120;
constexpr int kOverhang = 240;

inline int frames_available(int64_t n_samples, int n_fft = 400, int hop = 160) {
  if (n_samples < n_fft) return 0;
  return static_cast<int>((n_samples - n_fft) / hop + 1);
}
inline int samples_needed(int n_frames, int n_fft = 400, int hop = 160) {
  if (n_frames <= 0) return 0;
  return (n_frames - 1) * hop + n_fft;
}
inline int chunk_available_at_samples(int chunk) {
  return samples_needed(kChunkFrames * (chunk + 1));
}

// Slaney mel filterbank and DFT tables for the fixed 400/160/128 geometry.
class MelFrontend {
 public:
  explicit MelFrontend(const MelCalibration& cal = MelCalibration{}) : cal_(cal) {
    constexpr double kPi = 3.14159265358979323846;
    const int nfft = cal_.n_fft, mels = cal_.n_mels;
    const int nbins = nfft / 2 + 1;

    window_.resize(nfft);
    for (int n = 0; n < nfft; ++n)
      window_[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * n / nfft));

    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    auto hz_to_mel = [&](double f) {
      if (f >= min_log_hz) return min_log_mel + std::log(f / min_log_hz) / logstep;
      return f / f_sp;
    };
    auto mel_to_hz = [&](double m) {
      double f = f_sp * m;
      if (m >= min_log_mel) f = min_log_hz * std::exp(logstep * (m - min_log_mel));
      return f;
    };

    std::vector<double> f_pts(mels + 2);
    const double m_lo = hz_to_mel(cal_.f_min);
    const double m_hi = hz_to_mel(cal_.f_max);
    for (int i = 0; i < mels + 2; ++i)
      f_pts[i] = mel_to_hz(m_lo + (m_hi - m_lo) * i / (mels + 1));

    std::vector<double> f_diff(mels + 1);
    for (int i = 0; i < mels + 1; ++i) f_diff[i] = f_pts[i + 1] - f_pts[i];

    std::vector<double> fft_freqs(nbins);
    for (int b = 0; b < nbins; ++b) fft_freqs[b] = cal_.sample_rate / 2.0 * b / (nbins - 1);

    fb_.assign(static_cast<size_t>(nbins) * mels, 0.0f);
    for (int b = 0; b < nbins; ++b) {
      for (int m = 0; m < mels; ++m) {
        double down = (fft_freqs[b] - f_pts[m]) / f_diff[m];
        double up = (f_pts[m + 2] - fft_freqs[b]) / f_diff[m + 1];
        double w = std::max(0.0, std::min(down, up));
        double enorm = 2.0 / (f_pts[m + 2] - f_pts[m]);
        fb_[static_cast<size_t>(b) * mels + m] = static_cast<float>(w * enorm);
      }
    }

    dft_cos_.assign(static_cast<size_t>(nbins) * nfft, 0.0f);
    dft_sin_.assign(static_cast<size_t>(nbins) * nfft, 0.0f);
    for (int k = 0; k < nbins; ++k) {
      for (int n = 0; n < nfft; ++n) {
        double ang = 2.0 * kPi * k * n / nfft;
        dft_cos_[static_cast<size_t>(k) * nfft + n] = static_cast<float>(std::cos(ang));
        dft_sin_[static_cast<size_t>(k) * nfft + n] = static_cast<float>(std::sin(ang));
      }
    }
  }

  int frames_final() const { return n_frames_; }
  int chunks_final() const { return n_frames_ / kChunkFrames; }
  int64_t samples_seen() const { return samples_seen_; }

  // Append PCM and finalize all newly complete frames.
  void append(const float* pcm, int n) {
    if (n < 0) throw std::invalid_argument("fish_atd: negative pcm length");
    if (n > 0) pcm_.insert(pcm_.end(), pcm, pcm + n);
    samples_seen_ += n;
    int n_avail = frames_available(samples_seen_, cal_.n_fft, cal_.hop_length);
    int new_count = n_avail - n_frames_;
    if (new_count <= 0) return;

    const int nfft = cal_.n_fft, hop = cal_.hop_length, mels = cal_.n_mels;
    const int nbins = nfft / 2 + 1;
    int lo = n_frames_ * hop - pcm_offset_;
    int hi = (n_avail - 1) * hop + nfft - pcm_offset_;
    if (lo < 0 || hi > static_cast<int>(pcm_.size()) || hi - lo != new_count * hop + 240)
      throw std::runtime_error("fish_atd: internal STFT window bounds error");

    const size_t old_frames = n_frames_;
    raw_log_.resize(static_cast<size_t>(n_avail) * mels);
    std::vector<double> frame(nfft);
    for (int t = 0; t < new_count; ++t) {
      int base = lo + t * hop;
      for (int nn = 0; nn < nfft; ++nn)
        frame[nn] = static_cast<double>(pcm_[base + nn]) * window_[nn];
      // power spectrum
      std::vector<double> power(nbins);
      for (int k = 0; k < nbins; ++k) {
        double re = 0.0, im = 0.0;
        const float* cr = dft_cos_.data() + static_cast<size_t>(k) * nfft;
        const float* sr = dft_sin_.data() + static_cast<size_t>(k) * nfft;
        for (int nn = 0; nn < nfft; ++nn) {
          re += frame[nn] * cr[nn];
          im -= frame[nn] * sr[nn];
        }
        power[k] = re * re + im * im;
      }
      for (int m = 0; m < mels; ++m) {
        double acc = 0.0;
        for (int b = 0; b < nbins; ++b)
          acc += static_cast<double>(fb_[static_cast<size_t>(b) * mels + m]) * power[b];
        if (acc < 1e-10) acc = 1e-10;
        float logv = static_cast<float>(std::log10(acc));
        raw_log_[static_cast<size_t>(old_frames + t) * mels + m] = logv;
      }
    }
    n_frames_ = n_avail;

    int keep_from = n_avail * hop - pcm_offset_;
    if (keep_from > 0) {
      pcm_.erase(pcm_.begin(), pcm_.begin() + keep_from);
      pcm_offset_ += keep_from;
    }
  }

  // Normalized window [frames][128] (frame-major), ending at chunk `chunk`
  // (frames [(chunk+1)*32 - frames, (chunk+1)*32)), left zero padded. Returns
  // false when the chunk is not final yet.
  bool history_window(int chunk, int frames, int start_frame,
                      std::vector<float>& out) const {
    int hi = (chunk + 1) * kChunkFrames;
    if (hi > n_frames_) return false;
    if (start_frame < 0 || start_frame > chunk * kChunkFrames)
      throw std::invalid_argument("fish_atd: bad start_frame");
    int lo = hi - frames;
    int first = std::max(lo, start_frame);
    int pad = first - lo;  // zero columns on the left
    out.assign(static_cast<size_t>(frames) * cal_.n_mels, 0.0f);
    const double floor = cal_.floor, off = cal_.norm_offset, scale = cal_.norm_scale;
    for (int j = 0; j < hi - first; ++j) {
      int f = first + j;
      int dst_t = pad + j;
      for (int m = 0; m < cal_.n_mels; ++m) {
        double v = raw_log_[static_cast<size_t>(f) * cal_.n_mels + m];
        v = std::max(v, floor);
        out[static_cast<size_t>(dst_t) * cal_.n_mels + m] =
            static_cast<float>((v + off) / scale);
      }
    }
    return true;
  }

  // Raw log10 frames [lo, hi), frame-major [n][128] (pre floor/affine).
  void raw_log10(int lo, int hi, std::vector<float>& out) const {
    if (lo < 0 || hi > n_frames_ || lo > hi)
      throw std::invalid_argument("fish_atd: raw frame range unavailable");
    out.assign(static_cast<size_t>(hi - lo) * cal_.n_mels, 0.0f);
    for (int f = lo; f < hi; ++f)
      std::copy(raw_log_.begin() + static_cast<size_t>(f) * cal_.n_mels,
                raw_log_.begin() + static_cast<size_t>(f + 1) * cal_.n_mels,
                out.begin() + static_cast<size_t>(f - lo) * cal_.n_mels);
  }

  void reset_clock() {
    pcm_.clear();
    raw_log_.clear();
    pcm_offset_ = 0;
    n_frames_ = 0;
    samples_seen_ = 0;
  }

 private:
  MelCalibration cal_;
  std::vector<float> window_;
  std::vector<float> fb_;       // [nbins, mels]
  std::vector<float> dft_cos_;  // [nbins, nfft]
  std::vector<float> dft_sin_;
  std::vector<float> pcm_;
  std::vector<float> raw_log_;  // [n_frames][mels] raw log10
  int pcm_offset_ = 0;
  int n_frames_ = 0;
  int64_t samples_seen_ = 0;
};

}  // namespace fish_atd

#ifdef __CUDACC__
#include "fish_atd_cuda.hpp"

namespace fish_atd {

// Device pointers to every audio-encoder weight.
struct AudioWeights {
  const Bf16* conv1_w = nullptr;
  const Bf16* conv1_b = nullptr;
  const Bf16* conv2_w = nullptr;
  const Bf16* conv2_b = nullptr;
  const Bf16* conv3_w = nullptr;
  const Bf16* conv3_b = nullptr;
  const Bf16* conv_out_w = nullptr;  // [1280, 7680]

  struct Layer {
    const Bf16* ln1_w = nullptr;
    const Bf16* ln1_b = nullptr;
    const Bf16* q_w = nullptr;
    const Bf16* q_b = nullptr;
    const Bf16* k_w = nullptr;
    const Bf16* k_b = nullptr;
    const Bf16* v_w = nullptr;
    const Bf16* v_b = nullptr;
    const Bf16* o_w = nullptr;
    const Bf16* o_b = nullptr;
    const Bf16* ln2_w = nullptr;
    const Bf16* ln2_b = nullptr;
    const Bf16* fc1_w = nullptr;
    const Bf16* fc1_b = nullptr;
    const Bf16* fc2_w = nullptr;
    const Bf16* fc2_b = nullptr;
  };
  Layer layers[32];

  const Bf16* ln_post_w = nullptr;
  const Bf16* ln_post_b = nullptr;
  const Bf16* proj1_w = nullptr;
  const Bf16* proj1_b = nullptr;
  const Bf16* proj2_w = nullptr;
  const Bf16* proj2_b = nullptr;
};

// Stateless per-chunk causal audio encoder. Input mel is frame-major
// [300][128] bf16 (already normalized); output is the selected last four
// encoder rows [4][2560] bf16.
class FishAudioEncoder {
 public:
  FishAudioEncoder(cublasHandle_t handle, const FishAtdConfig& cfg);
  ~FishAudioEncoder();
  FishAudioEncoder(const FishAudioEncoder&) = delete;
  FishAudioEncoder& operator=(const FishAudioEncoder&) = delete;

  void set_weights(const AudioWeights& w) { w_ = w; }
  void encode(const Bf16* mel_300x128, Bf16* out_4x2560, cudaStream_t stream);

 private:
  cublasHandle_t handle_;
  FishAtdConfig cfg_;
  AudioWeights w_;
  Bf16 *packed_, *c1_, *c2_, *c3_, *perm_, *hidden_;
  Bf16 *norm_, *q_, *k_, *v_, *attn_, *fc1_, *fc2_;
  Bf16 *proj1_, *proj2_;
  Bf16* rope_cos_;  // [13][32] bf16
  Bf16* rope_sin_;
};

}  // namespace fish_atd
#endif  // __CUDACC__
