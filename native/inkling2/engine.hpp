// SPDX-License-Identifier: Apache-2.0
// Inkling-2-Mini native inference engine. Expert weights stay quantized in
// device memory (NVFP4 layers 0..19, MXFP8 layers 20..23) and are dequantized
// inside the GEMV kernels; all other tensors are BF16. The 3-pass loop over
// layers 6..17 keeps three independent KV/conv slot sets per core layer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "inkling2_tokenizer.hpp"

namespace umminfer::inkling2 {

// Architecture constants from config.json.
inline constexpr int kHidden = 2304;
inline constexpr int kLayers = 24;
inline constexpr int kQHeads = 24;
inline constexpr int kKVHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kQWidth = kQHeads * kHeadDim;   // 3072
inline constexpr int kKVWidth = kKVHeads * kHeadDim;  // 1024
inline constexpr int kExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kMoeInter = 1152;
inline constexpr int kConvK = 4;
inline constexpr int kLoopStart = 6;
inline constexpr int kLoopEnd = 18;
inline constexpr int kPasses = 3;
inline constexpr int kGateRank = 64;
inline constexpr int kRelExtent = 1024;
inline constexpr int kRelDim = 16;
inline constexpr int kSwaWindow = 1024;
inline constexpr int kVocabPadded = 201024;
inline constexpr int kVocabOut = 200058;
inline constexpr int kEosId = 200006;
inline constexpr int kImageTokenId = 200054;
inline constexpr int kBlockBoundary = 6;
inline constexpr int kTotalCacheSlots = 48;  // 24 + (3-1)*12

// MTP (3-layer Markov DSpark) constants.
inline constexpr int kMtpLayers = 3;
inline constexpr int kMtpInter = 9216;
inline constexpr int kMtpBlockSize = 8;
inline constexpr int kMtpDraftTokens = 7;
inline constexpr int kMtpMarkovRank = 256;

struct GenResult {
  std::vector<int> ids;
  int prefill_tokens = 0;
  double load_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  int mtp_rounds = 0;
  int mtp_accepted = 0;
  size_t peak_bytes = 0;
};

class Engine {
 public:
  // max_seq bounds prompt + generated tokens and sizes the KV cache.
  Engine(const std::string& model_dir, int gpu = 0, int max_seq = 4096,
         bool enable_mtp = false, bool use_cuda_graph = true);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Greedy generation. Stops at EOS or max_new_tokens.
  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_mtp = false);

  // One forward used by parity tests; returns the last-position softcapped
  // logits (kVocabOut floats) and appends to the running cache.
  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call);

  void reset_cache();
  double load_ms() const;
  size_t peak_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::inkling2
