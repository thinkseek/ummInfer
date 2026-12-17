// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA inference engine for FireRedTeam/FireRedASR2-LLM (8.3B:
// 16-layer RelPos Conformer Encoder + 2x Adapter + Merged-LoRA Qwen2-7B-Instruct
// Hopper SM90 W8A16 Decoder). Zero Python runtime dependencies.
#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "firered_asr2/kaldi_fbank.hpp"

namespace umminfer::firered_asr2 {

class RequestAborted : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

using AbortCallback = std::function<bool()>;

class FireRedAsr2Engine {
 public:
  // Returns true iff model_dir contains a valid firered_asr2_llm_native_v1
  // manifest.json exported by tools/convert_firered_asr2_weights.py.
  static bool is_firered_asr2_dir(const std::string& model_dir);

  FireRedAsr2Engine(const std::string& model_dir, int gpu_id);
  ~FireRedAsr2Engine();

  FireRedAsr2Engine(const FireRedAsr2Engine&) = delete;
  FireRedAsr2Engine& operator=(const FireRedAsr2Engine&) = delete;

  // Transcribe normalized float32 16 kHz mono audio into Qwen2 token IDs
  // (excluding EOS).
  std::vector<int> transcribe_tokens(const std::vector<float>& samples_16k,
                                     int max_new_tokens = 256,
                                     const AbortCallback& aborted = {});

  int gpu_id() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::firered_asr2
