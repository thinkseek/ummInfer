// SPDX-License-Identifier: Apache-2.0
// Pure C++20/CUDA 3D-Speaker CAM++ 192-dim neural speaker verification engine.
// Loads campplus_cn_common.safetensors (F32, 27 MiB) and runs full inference on
// GPU in ~1.5 ms per utterance.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>

#include "umminfer/duplex/duplex_interfaces.hpp"

namespace umminfer::audio_front {

class CampplusVerifier : public duplex::ISpeakerVerifier {
 public:
  static constexpr int kEmbedDim = 192;
  static constexpr int kSampleRate = 16000;
  // Minimum 0.35 s (5600 samples) for reliable neural speaker embedding.
  static constexpr size_t kMinVerifySamples = 5600;
  static constexpr size_t kMinEnrollSamples = 8000;
  // Verified empirical default on 3D-Speaker CAM++ CN-common:
  // same_clean ~0.84, same_noisy5dB ~0.66, diff_speaker ~0.35, noise ~0.05.
  static constexpr float kDefaultThreshold = 0.50f;

  CampplusVerifier();
  ~CampplusVerifier() override;

  CampplusVerifier(const CampplusVerifier&) = delete;
  CampplusVerifier& operator=(const CampplusVerifier&) = delete;

  void load(const std::string& safetensors_path, int gpu = 0);
  bool loaded() const;

  // Extracts a 192-dim L2-normalized speaker embedding from 16 kHz float PCM.
  // Returns false when audio is too short or silent.
  bool extract_embedding(const float* pcm_16k, size_t n,
                         std::array<float, kEmbedDim>& out_embed,
                         double* elapsed_ms = nullptr) const;

  // Computes cosine similarity between two L2-normalized embeddings.
  static float cosine(const std::array<float, kEmbedDim>& a,
                      const std::array<float, kEmbedDim>& b);

  // ISpeakerVerifier contract (16 kHz PCM16).
  bool enroll(const int16_t* pcm, size_t n, int sample_rate) override;
  duplex::SpeakerMatch verify(const int16_t* pcm, size_t n,
                              int sample_rate) const override;
  void clear() override;
  bool enrolled() const override;
  void set_threshold(float threshold);
  float threshold() const;

  // Direct float16k helpers for zero-copy integration in atd_stage_main.
  bool enroll_f32(const float* pcm_16k, size_t n);
  duplex::SpeakerMatch verify_f32(const float* pcm_16k, size_t n,
                                  double* elapsed_ms = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::audio_front
