// SPDX-License-Identifier: Apache-2.0
// Device-resident weight catalog. Expert tensors stay in their packed
// quantized form (NVFP4 layers 0..19, MXFP8 layers 20..23) and are decoded
// inside the MoE kernels; every non-expert tensor is BF16, with the small
// learned attn-res/message queries and router correction biases in F32.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "inkling2_ops.cuh"

namespace umminfer::inkling2 {

// Packed expert weights for one physical layer.
struct ExpertWeights {
  bool nvfp4 = true;  // false => MXFP8 (layers 20..23)
  // NVFP4: w13 U8 [128,2304,1152], w2 U8 [128,2304,576] (2 codes/byte).
  // MXFP8: w13 F8 [128,2304,2304], w2 F8 [128,2304,1152].
  const uint8_t* w13 = nullptr;
  const uint8_t* w13_scale = nullptr;  // F8 E4M3 (NV) or U8 UE8M0 (MX)
  const uint8_t* w2 = nullptr;
  const uint8_t* w2_scale = nullptr;
  const float* w13_amax = nullptr;       // NVFP4 only [128]
  const float* w13_denom = nullptr;      // NVFP4 only [1]
  const float* w2_amax = nullptr;
  const float* w2_denom = nullptr;
  // W126-2: optional load-time exact BF16 expansion code*block_scale for the
  // cuBLAS grouped TensorCore prefill path (NVFP4 layers only).
  dev_bf16* w13_bf16_ps = nullptr;  // [128,2304,2304]
  dev_bf16* w2_bf16_ps = nullptr;   // [128,2304,1152]
  // W135: load-time kInter-sharded m16n8k16 register-direct TensorCore NVFP4
  // layout (~2.80 GiB/GPU on TP=4, ~11.2 GiB on TP=1, zero weight SMEM).
  uint4* w13_tc = nullptr;
  uint2* s13_tc = nullptr;
  uint4* w2_tc = nullptr;
  uint2* s2_tc = nullptr;
};

struct LayerWeights {
  bool is_full = false;       // layers 5,11,17,23
  bool is_loop = false;       // layers 6..17
  // Attention projections (BF16, [out,in]).
  const dev_bf16* wq;   // [3072,2304]
  const dev_bf16* wk;   // [1024,2304]
  const dev_bf16* wv;   // [1024,2304]
  const dev_bf16* wo;   // [2304,3072]
  const dev_bf16* wgate;  // sigmoid output gate [3072,2304]
  const dev_bf16* wsink;  // [24,2304]
  const dev_bf16* wrel;   // relative bias linear [384,2304]
  // Optional row-wise FP8 E4M3 quantized dense attention projections.
  const uint8_t* wq_fp8 = nullptr;
  const float* wq_scale = nullptr;
  const uint8_t* wk_fp8 = nullptr;
  const float* wk_scale = nullptr;
  const uint8_t* wv_fp8 = nullptr;
  const float* wv_scale = nullptr;
  const uint8_t* wo_fp8 = nullptr;
  const float* wo_scale = nullptr;
  const uint8_t* wgate_fp8 = nullptr;
  const float* wgate_scale = nullptr;
  const uint8_t* wrel_fp8 = nullptr;
  const float* wrel_scale = nullptr;
  const dev_bf16* rel_proj;    // [16,1024]
  const dev_bf16* rel_proj_t;  // pre-transposed [1024,16] for coalesced rel_bias loads
  const dev_bf16* q_clip_scale;   // [24,128]
  const dev_bf16* rel_clip_scale; // [24,16]
  // Entry norms.
  const dev_bf16* attn_norm;       // sliding [2304]
  const dev_bf16* q_norm;          // full [2304]
  const dev_bf16* k_norm;          // full
  const dev_bf16* v_norm;          // full
  const dev_bf16* mlp_norm;        // [2304]
  // K/V short conv. Sliding: static weight [1024,1,4]. Full: dynamic
  // static_w [4,1024] + weight_proj [32,2304].
  const dev_bf16* k_sconv;         // sliding static or full static_w
  const dev_bf16* v_sconv;
  const dev_bf16* k_sconv_proj;    // full only
  const dev_bf16* v_sconv_proj;    // full only
  // Post-attention / post-MLP static depthwise convs [2304,1,4].
  const dev_bf16* attn_sconv;
  const dev_bf16* mlp_sconv;
  // Router (gate.weight BF16 used in fp32 math; gate.bias F32).
  const dev_bf16* router_w;   // [128,2304]
  const float* router_bias;   // [128]
  ExpertWeights experts;
  // Loop message controllers (layers 6..17 only), four gates.
  struct Controller {
    const dev_bf16* down;    // [64,4608]
    const dev_bf16* forget;  // [2304,64]
    const dev_bf16* gain;    // [2304,64]
  };
  Controller ctrl[4];  // attn, k, v, mlp
};

struct GlobalWeights {
  const dev_bf16* embed;       // [201024,2304]
  const dev_bf16* embed_norm;  // [2304]
  const dev_bf16* final_norm;  // [2304]
  const dev_bf16* unembed;     // [201024,2304], use first 200058 rows
  const uint8_t* unembed_fp8 = nullptr;  // [200058,2304] row-wise FP8 E4M3
  const float* unembed_scale = nullptr;  // [200058] FP32 row scales
  // Attention-residual learned queries (F32).
  const float* attn_queries[23];   // index j=layer-1; null for layer 0
  const float* mlp_queries[24];    // index = layer
  const float* output_query = nullptr;       // [2304]
  // Pre-restacked [12, 4, 2304] F32 message_input queries:
  // M[l,0]=cross_q[2l], M[l,1]=cross_kv[2l], M[l,2]=cross_kv[2l+1], M[l,3]=cross_q[2l+1].
  const float* message_queries = nullptr;    // [12, 4, 2304]
};

struct MtpLayerWeights {
  bool is_sliding = false;  // layers 0, 2 sliding (1024); layer 1 full
  const dev_bf16* input_norm = nullptr;      // [2304]
  const dev_bf16* post_attn_norm = nullptr;  // [2304]
  const dev_bf16* dflare_norm = nullptr;     // [2304]
  const dev_bf16* wq = nullptr;              // [3072, 2304]
  const dev_bf16* wk = nullptr;              // [1024, 2304]
  const dev_bf16* wv = nullptr;              // [1024, 2304]
  const dev_bf16* wo = nullptr;              // [2304, 3072]
  const dev_bf16* q_norm = nullptr;          // [128]
  const dev_bf16* k_norm = nullptr;          // [128]
  const dev_bf16* wk_ctx = nullptr;          // [1024, 2304]
  const dev_bf16* wv_ctx = nullptr;          // [1024, 2304]
  const dev_bf16* k_norm_ctx = nullptr;      // [128]
  const dev_bf16* wgate = nullptr;           // [9216, 2304]
  const dev_bf16* wup = nullptr;             // [9216, 2304]
  const dev_bf16* wdown = nullptr;           // [2304, 9216]
};

struct MtpWeights {
  bool loaded = false;
  const dev_bf16* fuse_alpha = nullptr;         // [4, 4] BF16 (row-softmaxed)
  const dev_bf16* mask_embed = nullptr;         // [2304]
  const dev_bf16* final_norm = nullptr;         // [2304]
  const dev_bf16* markov_dflare_norm = nullptr; // [2304]
  const dev_bf16* markov_w1 = nullptr;          // [201024, 256]
  const dev_bf16* rnn_w = nullptr;              // [768, 5120]
  const dev_bf16* rnn_b = nullptr;              // [768]
  // Folded output head: Wfold = unembed[:V] @ hidden_out.weight -> [V, 256]
  //                     bfold = unembed[:V] @ hidden_out.bias   -> [V]
  const dev_bf16* w_fold = nullptr;             // [200058, 256] BF16
  const dev_bf16* b_fold = nullptr;             // [200058] BF16
  MtpLayerWeights layers[3];
};

}  // namespace umminfer::inkling2
