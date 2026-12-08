// SPDX-License-Identifier: Apache-2.0
// Qwen3-VL text tower (language_model only). H3 reads hidden_states[50], so
// only the embedding table and decoder layers 0..49 are loaded; the LM head,
// final norm and layers 50..63 are not needed. GQA 64 Q heads / 8 KV heads.
#pragma once

#include "device.hpp"
#include "weights.hpp"

#include <memory>
#include <vector>

namespace umminfer::h3 {

constexpr int kTeHidden = 5120;
constexpr int kTeHeads = 64;
constexpr int kTeKvHeads = 8;
constexpr int kTeHeadDim = 128;
constexpr int kTeInter = 25600;
constexpr int kTeLayersUsed = 50;  // output is hidden_states[50]
constexpr int kTeVocab = 151936;
constexpr float kTeEps = 1e-6f;

struct TeLayerW {
  DeviceBuf input_norm, post_norm;
  DeviceBuf q_norm, k_norm;
  DeviceBuf q_proj, k_proj, v_proj, o_proj;
  DeviceBuf gate, up, down;
};

struct H3TextEncoder {
  DeviceBuf embed;  // [151936, 5120] BF16
  std::vector<TeLayerW> layers;  // 50
};

std::unique_ptr<H3TextEncoder> load_text_encoder(WeightStore& ws);

// Runs layers 0..49 and returns the hidden state after layer 49, which is
// output_hidden_states[50]. Device output [num_tokens, 5120] BF16.
void text_encode(H3Runtime& rt, const H3TextEncoder& m,
                 const std::vector<int>& token_ids, Bf16* out_hidden);

}  // namespace umminfer::h3
