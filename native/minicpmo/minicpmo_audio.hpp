// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 streaming audio encoder (apm.* Whisper-medium encoder +
// audio_projection_layer.*). Pure C++20/CUDA.
//
// The CPU mel frontend in this header is the exact Whisper 80-mel used by
// transformers WhisperFeatureExtractor: 16 kHz, n_fft=400, hop=160,
// periodic Hann window, reflect center padding, Slaney mel filters with
// area normalization, power spectrum, log10, dynamic max-8 dB clamp and
// (x + 4) / 4 scaling. It is header-only so the CPU host test builds
// without CUDA.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#else
// Host-only placeholders so the header parses under a plain C++ compiler.
// They must ABI-match the CUDA types: cudaStream_t is `CUstream_st*` and
// __nv_bfloat16 is a 2-byte struct, so signatures mangle identically to the
// nvcc translation unit. The CUDA encoder methods are never called from the
// CPU test.
struct __nv_bfloat16 {
  uint16_t __x = 0;
};
struct CUstream_st;
using cudaStream_t = CUstream_st *;
#endif

namespace umminfer::minicpmo {

constexpr int kSampleRate = 16000;
constexpr int kNfft = 400;
constexpr int kHop = 160;
constexpr int kNMels = 80;
constexpr int kFftBins = kNfft / 2 + 1;  // 201
constexpr int kDModel = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDim = 64;
constexpr int kFfn = 4096;
constexpr int kLayers = 24;
constexpr int kMaxPos = 1500;
constexpr int kPoolStep = 5;

// Slaney mel scale, identical to transformers.audio_utils.hertz_to_mel.
inline double hz_to_mel_slaney(double hz) {
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double logstep = 27.0 / std::log(6.4);
  double mel = 3.0 * hz / 200.0;
  if (hz >= kMinLogHz) mel = kMinLogMel + std::log(hz / kMinLogHz) * logstep;
  return mel;
}

inline double mel_to_hz_slaney(double mel) {
  constexpr double kMinLogMel = 15.0;
  const double logstep = std::log(6.4) / 27.0;
  double hz = 200.0 * mel / 3.0;
  if (mel >= kMinLogMel) hz = 1000.0 * std::exp(logstep * (mel - kMinLogMel));
  return hz;
}

// Returns the Slaney-normalized triangular filter bank as [201][80] row-major
// (bin major). Mirrors mel_filter_bank(norm="slaney", mel_scale="slaney").
inline const std::vector<double> &mel_filter_bank_80() {
  static const std::vector<double> bank = [] {
    const int M = kNMels, B = kFftBins;
    auto linspace = [](double lo, double hi, int n) {
      std::vector<double> v(n);
      const double step = (hi - lo) / (n - 1);
      for (int i = 0; i < n; ++i) v[i] = lo + step * i;
      return v;
    };
    const double mel_min = hz_to_mel_slaney(0.0);
    const double mel_max = hz_to_mel_slaney(8000.0);
    const auto mel_points = linspace(mel_min, mel_max, M + 2);
    std::vector<double> ff(M + 2);
    for (int i = 0; i < M + 2; ++i) ff[i] = mel_to_hz_slaney(mel_points[i]);
    const auto fft_freqs = linspace(0.0, kSampleRate / 2.0, B);
    std::vector<double> diff(M + 1);
    for (int i = 0; i < M + 1; ++i) diff[i] = ff[i + 1] - ff[i];

    std::vector<double> out(static_cast<size_t>(B) * M, 0.0);
    for (int b = 0; b < B; ++b) {
      for (int m = 0; m < M; ++m) {
        const double down = (fft_freqs[b] - ff[m]) / diff[m];
        const double up = (ff[m + 2] - fft_freqs[b]) / diff[m + 1];
        double w = std::min(down, up);
        if (w < 0.0) w = 0.0;
        out[static_cast<size_t>(b) * M + m] = w;
      }
    }
    // Slaney area normalization.
    for (int m = 0; m < M; ++m) {
      const double enorm = 2.0 / (ff[m + 2] - ff[m]);
      for (int b = 0; b < B; ++b) out[static_cast<size_t>(b) * M + m] *= enorm;
    }
    return out;
  }();
  return bank;
}

// In-place mixed-radix complex FFT. n = 400 = 2^4 * 5^2 (also works for any
// n whose prime factors are 2 and 5). Double precision.
inline void fft_2_5(std::vector<double> &re, std::vector<double> &im) {
  const int n = static_cast<int>(re.size());
  if (n <= 1) return;
  int p = 2;
  while (p < n && n % p != 0) ++p;  // smallest prime factor; 400 -> 2/5
  if (p == n) {
    // Prime-length leaf (not reached for n=400): direct DFT.
    std::vector<double> nr(n), ni(n);
    const double pi = std::acos(-1.0);
    for (int k = 0; k < n; ++k) {
      double sr = 0, si = 0;
      for (int t = 0; t < n; ++t) {
        const double a = -2.0 * pi * k * t / n;
        sr += re[t] * std::cos(a) - im[t] * std::sin(a);
        si += re[t] * std::sin(a) + im[t] * std::cos(a);
      }
      nr[k] = sr;
      ni[k] = si;
    }
    re.swap(nr);
    im.swap(ni);
    return;
  }
  const int m = n / p;
  std::vector<std::vector<double>> ar(p), ai(p);
  for (int r = 0; r < p; ++r) {
    ar[r].resize(m);
    ai[r].resize(m);
    for (int k = 0; k < m; ++k) {
      ar[r][k] = re[k * p + r];
      ai[r][k] = im[k * p + r];
    }
    fft_2_5(ar[r], ai[r]);
  }
  std::vector<double> nr(n, 0.0), ni(n, 0.0);
  const double pi = std::acos(-1.0);
  for (int j0 = 0; j0 < m; ++j0) {
    // Y[r] = X_r[j0] * exp(-2pi i r j0 / n)
    std::vector<double> yr(p), yi(p);
    for (int r = 0; r < p; ++r) {
      const double a = -2.0 * pi * r * j0 / n;
      const double c = std::cos(a), s = std::sin(a);
      yr[r] = ar[r][j0] * c - ai[r][j0] * s;
      yi[r] = ar[r][j0] * s + ai[r][j0] * c;
    }
    // p-point DFT across r: X[j0 + m*q]
    for (int q = 0; q < p; ++q) {
      double sr = 0, si = 0;
      for (int r = 0; r < p; ++r) {
        const double a = -2.0 * pi * r * q / p;
        const double c = std::cos(a), s = std::sin(a);
        sr += yr[r] * c - yi[r] * s;
        si += yr[r] * s + yi[r] * c;
      }
      nr[j0 + m * q] = sr;
      ni[j0 + m * q] = si;
    }
  }
  re.swap(nr);
  im.swap(ni);
}

// Exact Whisper 80-mel. Returns [80 * T] row-major (mel bin major), where
// T = floor(n_samples / 160) after reflect-center STFT and dropping the last
// frame. dynamic_norm=true matches HF WhisperFeatureExtractor (max - 8 dB).
inline std::vector<float> whisper_mel_80(const float *pcm, int n_samples,
                                        bool dynamic_norm = true) {
  if (n_samples <= 0 || pcm == nullptr) return {};
  const int half = kNfft / 2;
  // The left reflect lookup at frame 0 reads pcm[half]; require that many
  // samples. Real audio chunks are >= 16000; shorter input has no stable frame.
  if (n_samples < half + 1) return {};
  const int T = n_samples / kHop;  // STFT frames (1 + floor(L/hop)) minus last
  if (T <= 0) return {};

  // Periodic Hann window: np.hanning(401)[:-1] = 0.5 - 0.5 cos(2 pi n / 400).
  constexpr double kPi = 3.14159265358979323846;
  std::vector<double> window(kNfft);
  for (int i = 0; i < kNfft; ++i)
    window[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / kNfft);

  // Reflect-center sample access (numpy pad mode="reflect", edge not repeated).
  auto at = [&](int idx) -> double {
    if (idx >= half && idx < half + n_samples) return pcm[idx - half];
    if (idx < half) return pcm[half - idx];
    const int d = idx - half;
    return pcm[2 * n_samples - 2 - d];
  };

  const auto &bank = mel_filter_bank_80();  // [201][80]
  std::vector<double> logmel(static_cast<size_t>(kNMels) * T);
  double log_max = -std::numeric_limits<double>::infinity();
  std::vector<double> re(kNfft), im(kNfft);

  for (int t = 0; t < T; ++t) {
    const int center = t * kHop;
    for (int n = 0; n < kNfft; ++n) re[n] = at(center + n) * window[n];
    std::fill(im.begin(), im.end(), 0.0);
    fft_2_5(re, im);
    // Power spectrum for bins 0..200.
    double power[kFftBins];
    for (int k = 0; k < kFftBins; ++k) power[k] = re[k] * re[k] + im[k] * im[k];
    for (int m = 0; m < kNMels; ++m) {
      double acc = 0.0;
      for (int b = 0; b < kFftBins; ++b) acc += bank[static_cast<size_t>(b) * kNMels + m] * power[b];
      if (acc < 1e-10) acc = 1e-10;
      const double v = std::log10(acc);
      logmel[static_cast<size_t>(m) * T + t] = v;
      log_max = std::max(log_max, v);
    }
  }

  const double floor_v = dynamic_norm ? log_max - 8.0 : -10.0;
  std::vector<float> out(static_cast<size_t>(kNMels) * T);
  for (size_t i = 0; i < logmel.size(); ++i) {
    const double v = std::max(logmel[i], floor_v);
    out[i] = static_cast<float>((v + 4.0) / 4.0);
  }
  return out;
}

// AvgPool1d(kernel=5, stride=5) output length for an input of T tokens.
inline int avg_pool1d_len(int T, int kernel = kPoolStep, int stride = kPoolStep) {
  if (T < kernel) return 0;
  return (T - kernel) / stride + 1;
}

// Exact AvgPool1d(5, stride 5) over token-major [T][D] rows -> [N][D].
inline void avg_pool1d_5(const float *x, int T, int D, float *out) {
  const int N = avg_pool1d_len(T);
  for (int n = 0; n < N; ++n) {
    const int base = n * kPoolStep;
    for (int d = 0; d < D; ++d) {
      double acc = 0.0;
      for (int j = 0; j < kPoolStep; ++j) acc += x[static_cast<size_t>(base + j) * D + d];
      out[static_cast<size_t>(n) * D + d] = static_cast<float>(acc / kPoolStep);
    }
  }
}

// CNN output length of conv1(s1,p1) then conv2(s2,p1) for M mel frames:
// C = ceil(M / 2) = (M + 1) / 2.
inline int cnn_out_len(int mel_frames) { return (mel_frames + 1) / 2; }

class MinicpmoAudioEncoder {
 public:
  MinicpmoAudioEncoder() = default;
  ~MinicpmoAudioEncoder();
  MinicpmoAudioEncoder(const MinicpmoAudioEncoder &) = delete;
  MinicpmoAudioEncoder &operator=(const MinicpmoAudioEncoder &) = delete;

  // Loads all 367 apm.* and 4 audio_projection_layer.* BF16 tensors.
  bool load(const std::string &model_dir, int gpu_id = 0);

  // Resets streaming KV caches and the position offset.
  void reset_cache();

  // Pure CPU exact Whisper 80-mel. Layout [80][T].
  std::vector<float> extract_mel_80(const float *pcm_16k, int n_samples) const {
    return whisper_mel_80(pcm_16k, n_samples, true);
  }

  // Streaming duplex chunk. Call order drives the reference use_extra_context
  // convention: first call trims 1 CNN frame at the suffix only
  // (prefix_extra_frames=0), later calls trim 1 CNN frame on each side
  // (prefix/suffix_extra_frames=2 -> (2+1)/2 = 1). The PCM window must carry
  // the corresponding CNN context (16000 core samples + ~320 samples margin
  // per side; see logs/w129-2 report). Returns pooled token count N and writes
  // N*4096 BF16 rows to d_out_4096.
  int encode_chunk_streaming(const float *pcm_16k, int n_samples,
                             __nv_bfloat16 *d_out_4096, cudaStream_t stream = nullptr);

  // Explicit variant. prefix/suffix are extra MEL frame counts; the CNN trim is
  // (extra+1)/2 exactly as MiniCPMWhisperEncoder.forward.
  int encode_chunk(const float *pcm_16k, int n_samples, int prefix_extra_mel,
                   int suffix_extra_mel, __nv_bfloat16 *d_out_4096,
                   cudaStream_t stream = nullptr);

  // Offline full-utterance pass: no context trim, no KV cache.
  int encode_offline(const float *pcm_16k, int n_samples,
                     __nv_bfloat16 *d_out_4096, cudaStream_t stream = nullptr);

  int cached_tokens() const { return past_len_; }
  size_t device_bytes() const { return device_bytes_; }
  bool loaded() const { return loaded_; }

 private:
  bool loaded_ = false;
  int gpu_id_ = 0;
  int past_len_ = 0;
  int chunk_calls_ = 0;
  size_t device_bytes_ = 0;
  // Always present (even under a plain host compiler) so the class layout is
  // identical across translation units; Impl is defined only in the .cu.
  struct Impl;
  Impl *impl_ = nullptr;
};

}  // namespace umminfer::minicpmo
