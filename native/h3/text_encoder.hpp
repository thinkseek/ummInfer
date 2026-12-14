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

// ---- Qwen3-VL vision tower (model.visual.*) for edit conditioning --------
constexpr int kVisHidden = 1152;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;
constexpr int kVisInter = 4304;
constexpr int kVisDepth = 27;
constexpr int kVisPatch = 16;
constexpr int kVisMerge = 2;
constexpr int kVisPatchDim = 3 * 2 * 16 * 16;  // 1536
constexpr int kVisOut = 5120;

struct VisBlockW {
  DeviceBuf norm1_w, norm1_b;  // LayerNorm(1152)
  DeviceBuf norm2_w, norm2_b;
  DeviceBuf qkv_w, qkv_b;      // [3456,1152]
  DeviceBuf proj_w, proj_b;   // [1152,1152]
  DeviceBuf fc1_w, fc1_b;      // [4304,1152]
  DeviceBuf fc2_w, fc2_b;      // [1152,4304]
};

struct VisMergerW {
  int norm_dim = 1152;         // 1152 main, 4608 deepstack (post-shuffle)
  DeviceBuf norm_w, norm_b;
  DeviceBuf fc1_w, fc1_b;      // [4608,4608]
  DeviceBuf fc2_w, fc2_b;      // [5120,4608]
};

struct H3VisionEncoder {
  DeviceBuf patch_w, patch_b;          // [1152,1536] / [1152]
  DeviceBuf pos_embed;                // [2304,1152]
  std::vector<VisBlockW> blocks;      // 27
  VisMergerW merger;                   // main (norm 1152)
  std::vector<VisMergerW> deep;        // 3 deepstack (norm 4608)
};

std::unique_ptr<H3VisionEncoder> load_vision_encoder(WeightStore& ws);

struct VisOutputs {
  DeviceBuf merged;                   // [N/4, 5120] BF16
  std::vector<DeviceBuf> deep;        // 3 x [N/4, 5120] BF16
};

// pixel_values: device BF16 [N,1536] patch rows in the Qwen merge-permuted
// order. gh/gw are patch-grid counts (e.g. 64,64).
VisOutputs vision_encode(H3Runtime& rt, const H3VisionEncoder& m,
                         const Bf16* pixel_values, int n_patches, int gh,
                         int gw);

// Edit presentation LLM pass with Qwen3-VL interleaved MRoPE and DeepStack
// injection after layers 0..2. pos3 is [3*S] row-major (axis*S + s).
void text_encode_edit(H3Runtime& rt, const H3TextEncoder& m,
                      const std::vector<int>& token_ids,
                      const std::vector<int64_t>& pos3,
                      const Bf16* vis_merged, const Bf16* const* deep_feat,
                      const int* vis_pos, int num_vis, Bf16* out_hidden);

// Host builder for the interleaved mrope tables [S,128].
void build_qwen_mrope_tables(const std::vector<int64_t>& pos3, int S,
                             float theta, std::vector<float>* cos_out,
                             std::vector<float>* sin_out);

}  // namespace umminfer::h3
