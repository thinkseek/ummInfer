// SPDX-License-Identifier: Apache-2.0
// Pure C++20 strictly-causal streaming GTCRN DNS3 16 kHz speech enhancement
// engine (48K params / 191 KiB safetensors, 512-pt STFT, 256-sample / 16 ms
// hop, zero lookahead).
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::audio_front {

class GtcrnDenoiser {
 public:
  static constexpr int kSampleRate = 16000;
  static constexpr int kFftSize = 512;
  static constexpr int kHopSize = 256;  // 16 ms
  static constexpr int kNumBins = kFftSize / 2 + 1;  // 257

  GtcrnDenoiser();
  ~GtcrnDenoiser();

  GtcrnDenoiser(const GtcrnDenoiser&) = delete;
  GtcrnDenoiser& operator=(const GtcrnDenoiser&) = delete;

  // Loads F32 weights from gtcrn_dns3.safetensors and folds all BatchNorm2d
  // layers into their convolutions once at load time.
  void load(const std::string& safetensors_path);
  bool loaded() const;

  // Resets all streaming STFT overlap buffers, causal Conv2d temporal ring
  // buffers, TRA GRU states, and DPGRNN Inter-RNN states for a new session.
  void reset();

  // Processes one exact 256-sample (16 ms) hop causally, writing 256 denoised
  // float samples in [-1, 1].
  void process_hop(const float* in_256, float* out_256);

  // Processes an arbitrary-length chunk (buffers any non-256 remainder across
  // calls and emits the exact same sample count `n` with 16 ms streaming
  // latency, aligned to hop boundaries when n is a multiple of 256 like 5120).
  void process_stream(const float* in, float* out, size_t n);

  // Offline/batch utility matching torch.stft(center=True) -> GTCRN -> istft
  // bit-tightly for PyTorch parity verification.
  std::vector<float> denoise_utterance(const float* in, size_t n);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::audio_front
