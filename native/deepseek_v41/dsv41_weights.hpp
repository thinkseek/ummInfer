// SPDX-License-Identifier: Apache-2.0
// TP=4 device weight catalog, allocator, and parallel safetensors loader for
// DeepSeek-V4.1-Flash (1017 / 1214).
// Packs MXFP4 routed experts (384 backbone, 128 DSpark) and MXFP8 dense weights
// directly into the zero-pad SM90 TensorCore ABI defined in
// kernels/dsv41_kernel_types.hpp (umminfer::dsv41::kernels).
// Engram 203 GB tables stay in Host RAM (dsv41_engram.hpp) — 0 GB VRAM.
#pragma once

#include "dsv41_config.hpp"
#include "dsv41_safetensors.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if __has_include("kernels/dsv41_kernel_types.hpp")
#include "kernels/dsv41_kernel_types.hpp"
#define DSV41_HAS_KERNEL_TYPES_HEADER 1
#else
#define DSV41_HAS_KERNEL_TYPES_HEADER 0
namespace umminfer::dsv41::kernels {

struct Mxfp8TcWeight {
  uint4* w_tc = nullptr;       // [K/16][N/32][32], N*K bytes
  uint8_t* scale_tc = nullptr; // [K/32][N/32], (N/32)*(K/32) bytes (UE8M0)
  int n = 0;                   // multiple of 32 (64 for M<=8 fast path)
  int k = 0;                   // multiple of 32
};

struct Mxfp4MoeTcWeight {
  uint4* w13_tc = nullptr;     // [E][hidden/32][inter_loc/64 * 2][2][32]
  uint2* s13_tc = nullptr;     // [E][hidden/32][inter_loc/64 * 2][8]
  float* ws2_13 = nullptr;     // [E] per-expert W13 scale (2^(s_min_new - 128))
  uint4* w2_tc = nullptr;      // [E][inter_loc/32][hidden/64][2][32]
  uint2* s2_tc = nullptr;      // [E][inter_loc/32][hidden/64][8]
  float* ws2_2 = nullptr;      // [E] per-expert W2 scale (2^(s_min_new - 128))
  int num_experts = 0;         // 384 (backbone) or 128 (DSpark)
  int hidden = 5120;
  int inter_loc = 576;         // 2304 / tp_world
};

void repack_mxfp8_tc(const uint8_t* w_fp8_raw, const uint8_t* scale_ue8m0_raw,
                     Mxfp8TcWeight dst, cudaStream_t stream);
void repack_mxfp8_fused2_tc(const uint8_t* w_a, const uint8_t* s_a, int n_a,
                            const uint8_t* w_b, const uint8_t* s_b, int n_b,
                            Mxfp8TcWeight dst, cudaStream_t stream);
void repack_mxfp4_moe_w13_tc(const uint8_t* w1_raw, const uint8_t* s1_raw,
                             const uint8_t* w3_raw, const uint8_t* s3_raw,
                             Mxfp4MoeTcWeight dst, int expert_idx,
                             cudaStream_t stream);
void repack_mxfp4_moe_w2_tc(const uint8_t* w2_raw, const uint8_t* s2_raw,
                            Mxfp4MoeTcWeight dst, int expert_idx,
                            cudaStream_t stream);
void repack_mxfp4_moe_all_tc(const uint8_t* w1_all, const uint8_t* s1_all,
                             const uint8_t* w3_all, const uint8_t* s3_all,
                             const uint8_t* w2_all, const uint8_t* s2_all,
                             Mxfp4MoeTcWeight dst, cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
#endif

namespace umminfer::deepseek_v41 {

using umminfer::dsv41::kernels::Mxfp4MoeTcWeight;
using umminfer::dsv41::kernels::Mxfp8TcWeight;
#if DSV41_HAS_KERNEL_TYPES_HEADER
using umminfer::dsv41::kernels::TierVqColdLayerWeight;
#else
struct TierVqColdLayerWeight {
  const uint8_t* cold_blobs = nullptr;
  const int32_t* orig_to_hot = nullptr;
  const int32_t* orig_to_cold = nullptr;
  const float* codebook = nullptr;
  int hot_k = 0;
  int num_local_cold = 0;
  int hidden = 5120;
  int inter = 2304;
};
#endif

// Exact byte-size helpers for zero-pad SM90 TensorCore buffers.
inline size_t mxfp8_tc_weight_bytes(int n, int k) {
  return static_cast<size_t>(n) * static_cast<size_t>(k);
}
inline size_t mxfp8_tc_scale_bytes(int n, int k) {
  return static_cast<size_t>(n / 32) * static_cast<size_t>(k / 32);
}
inline size_t mxfp4_moe_w13_bytes(int num_experts, int hidden, int inter_loc) {
  // [E][hidden/16][inter_loc/64 * 2][32] * sizeof(uint4) = E * (2 * inter_loc) * (hidden / 2)
  return static_cast<size_t>(num_experts) * static_cast<size_t>(inter_loc) *
         static_cast<size_t>(hidden);
}
inline size_t mxfp4_moe_s13_bytes(int num_experts, int hidden, int inter_loc) {
  // [E][hidden/32][inter_loc/64 * 2][8] * sizeof(uint2) = E * (2 * inter_loc) * (hidden / 32)
  return static_cast<size_t>(num_experts) * static_cast<size_t>(2 * inter_loc) *
         static_cast<size_t>(hidden / 32);
}
inline size_t mxfp4_moe_w2_bytes(int num_experts, int hidden, int inter_loc) {
  // [E][inter_loc/16][hidden/64][32] * sizeof(uint4) = E * hidden * (inter_loc / 2)
  return static_cast<size_t>(num_experts) * static_cast<size_t>(hidden) *
         static_cast<size_t>(inter_loc / 2);
}
inline size_t mxfp4_moe_s2_bytes(int num_experts, int hidden, int inter_loc) {
  // [E][inter_loc/32][hidden/64][8] * sizeof(uint2) = E * hidden * (inter_loc / 32)
  return static_cast<size_t>(num_experts) * static_cast<size_t>(hidden) *
         static_cast<size_t>(inter_loc / 32);
}

// ---- Strongly-typed per-rank device weight structs --------------------------

struct Dsv41GlobalWeights {
  int tp_rank = 0;
  int tp_size = 1;
  int vocab_start = 0;
  int vocab_loc = 129280;  // 32320 at TP=4

  uint16_t* embed_weight = nullptr;   // BF16 [vocab_loc, 5120]
  uint16_t* head_weight = nullptr;    // BF16 [vocab_loc, 5120]
  uint16_t* final_norm = nullptr;     // BF16 [5120]
  uint16_t* image_start = nullptr;    // BF16 [5120]
  uint16_t* image_newline = nullptr;  // BF16 [5120]
  uint16_t* image_end = nullptr;      // BF16 [5120]
  float* tiervq_codebook = nullptr;   // F32 [256, 8] shared 1-bit VQ codebook (optional)
};

struct Dsv41LayerWeights {
  int layer_id = 0;
  int compress_ratio = 0;
  int kv_source_layer = -1;
  int index_source_layer = -1;
  bool has_compressor = false;
  bool has_compressor_wgate = false;
  bool has_indexer_q = false;
  bool has_indexer_k = false;
  bool has_engram = false;
  int engram_layer_idx = -1;

  // Norms (BF16, replicated)
  uint16_t* attn_norm = nullptr;  // [5120]
  uint16_t* ffn_norm = nullptr;   // [5120]
  uint16_t* q_norm = nullptr;     // [1280]
  uint16_t* kv_norm = nullptr;    // [512]

  // 4-stream delayed Hyper-Connections (F32, replicated)
  float* hc_attn_fn = nullptr;     // [24, 20480]
  float* hc_attn_base = nullptr;   // [24]
  float* hc_attn_scale = nullptr;  // [3]
  float* hc_ffn_fn = nullptr;      // [24, 20480]
  float* hc_ffn_base = nullptr;    // [24]
  float* hc_ffn_scale = nullptr;   // [3]

  // Attention dense MXFP8 (SM90 single-copy TC layout)
  Mxfp8TcWeight wqa_wkv;           // fused [1792, 5120] replicated
  Mxfp8TcWeight wq_b;              // TP4 col-shard [8192, 1280] (16 heads)
  Mxfp8TcWeight wo_a;              // TP4 col-shard [2048, 4096] (2 groups x [1024,4096])
  Mxfp8TcWeight wo_b;              // TP4 row-shard [5120, 2048]
  float* attn_sink = nullptr;      // F32 [64 / tp_size] = [16]

  // Compressor (kv_source layers 2, 8, 14, 20; replicated)
  uint16_t* comp_wkv_bf16 = nullptr;  // [512, 5120] BF16
  float* comp_wkv_f32 = nullptr;      // [512, 5120] F32 (populated for ratio>1)
  float* comp_wgate_f32 = nullptr;    // [512, 5120] F32 (populated for ratio>1; null on L20)
  uint16_t* comp_norm = nullptr;      // [512] BF16

  // Indexer (index_source layers 2,8,14,20,24,28,32,36; REPLICATED across TP4!)
  Mxfp8TcWeight idx_wq_b;              // [4096, 1280] replicated
  uint16_t* idx_weights_proj = nullptr;// [32, 5120] BF16 replicated
  uint16_t* idx_wk = nullptr;          // [128, 512] BF16 (kv_source layers only)
  uint16_t* idx_k_norm = nullptr;      // [128] BF16 (kv_source layers only)

  // Engram GPU weights (layers 1 & 14; 203 GB embed table lives in Host RAM)
  Mxfp8TcWeight engram_wkv;            // [25600, 6144] replicated or [6400, 6144] TP4
  bool engram_wkv_replicated = true;
  uint16_t* engram_q_weight = nullptr; // [4, 5120] BF16
  uint16_t* engram_k_weight = nullptr; // [4, 5120] BF16
  float* engram_qk_f32 = nullptr;      // [4, 5120] F32 pre-multiplied q*k

  // MoE (384 routed experts TP4 inter_loc=576 + 1 shared expert TP4 inter_loc=576)
  uint16_t* gate_weight = nullptr;     // [384, 5120] BF16 replicated
  float* gate_bias = nullptr;          // [384] F32 replicated
  float* gate_bias_vl = nullptr;       // [384] F32 replicated
  Mxfp4MoeTcWeight routed_experts;     // E=384 (or K=hot_k when TierVQ enabled)
  TierVqColdLayerWeight tiervq_cold;   // Optional EP-sharded 1.00-bit Cold 8D-VQ experts
  Mxfp8TcWeight shared_w13;            // fused [2 * inter_loc, 5120] = [1152, 5120]
  Mxfp8TcWeight shared_w2;             // [5120, inter_loc] = [5120, 576]
};

struct Dsv41DsparkLayerWeights {
  int mtp_idx = 0;  // 0..2

  // Norms (BF16, replicated)
  uint16_t* attn_norm = nullptr;  // [5120]
  uint16_t* ffn_norm = nullptr;   // [5120]
  uint16_t* q_norm = nullptr;     // [1280]
  uint16_t* kv_norm = nullptr;    // [512]

  // mHC (F32, replicated)
  float* hc_attn_fn = nullptr;     // [24, 20480]
  float* hc_attn_base = nullptr;   // [24]
  float* hc_attn_scale = nullptr;  // [3]
  float* hc_ffn_fn = nullptr;      // [24, 20480]
  float* hc_ffn_base = nullptr;    // [24]
  float* hc_ffn_scale = nullptr;   // [3]

  // SWA-only Attention (same TP4 sharding as backbone)
  Mxfp8TcWeight wqa_wkv;           // fused [1792, 5120] replicated
  Mxfp8TcWeight wq_b;              // [8192, 1280]
  Mxfp8TcWeight wo_a;              // [2048, 4096]
  Mxfp8TcWeight wo_b;              // [5120, 2048]
  float* attn_sink = nullptr;      // F32 [16]

  // DSpark MoE (128 routed experts, top-3, TP4 inter_loc=576 + shared expert)
  uint16_t* gate_weight = nullptr; // [128, 5120] BF16
  float* gate_bias = nullptr;      // [128] F32
  float* gate_bias_vl = nullptr;   // [128] F32
  Mxfp4MoeTcWeight routed_experts; // E=128, hidden=5120, inter_loc=576
  Mxfp8TcWeight shared_w13;        // [1152, 5120]
  Mxfp8TcWeight shared_w2;         // [5120, 576]
};

struct Dsv41DsparkWeights {
  bool loaded = false;
  // mtp.0 context projection from concatenated target layers [37,38,39]
  Mxfp8TcWeight main_proj;             // [5120, 15360] replicated
  uint16_t* main_norm = nullptr;       // [5120] BF16
  // 3 draft layers (mtp.0..2)
  std::vector<Dsv41DsparkLayerWeights> layers;
  // mtp.2 final norm + Markov head + confidence head
  uint16_t* final_norm = nullptr;      // [5120] BF16
  uint16_t* markov_embed = nullptr;    // [129280, 256] BF16 replicated
  uint16_t* markov_head = nullptr;     // [vocab_loc, 256] BF16 vocab-sharded
  float* confidence_proj_f32 = nullptr;// [5376] F32 pre-promoted from BF16 [1, 5376]
};

struct Dsv41WeightLoadOptions {
  int device_id = 0;
  int tp_rank = 0;
  int tp_size = 4;
  bool load_global = true;
  bool load_dspark = true;
  bool replicate_engram_wkv = true;
  bool prefer_pread = false;
  // Optional partial layer loading for single-layer / subset unit tests:
  // if non-empty, loads ONLY these backbone layer IDs.
  std::vector<int> only_layers;
  // When true (default when linked with kernels/*.cu), runs SM90 TC repack kernels.
  // When false (standalone loader test without kernels/*.cu), copies raw sliced
  // MXFP8/MXFP4 bytes into the allocated TC buffers to validate slicing & VRAM budget.
  bool run_tc_repack = (DSV41_HAS_KERNEL_TYPES_HEADER != 0);
  // Optional TierVQ-MoE binary checkpoint directory (or env UMM_DSV41_TIERVQ_DIR).
  std::string tiervq_dir;
};

struct Dsv41RankWeightStore {
  Dsv41Config cfg;
  int device_id = 0;
  int tp_rank = 0;
  int tp_size = 1;
  bool tiervq_enabled = false;
  int tiervq_hot_k = 0;

  Dsv41GlobalWeights global;
  std::vector<Dsv41LayerWeights> layers;  // indexed by layer_id (0..39)
  Dsv41DsparkWeights dspark;

  size_t total_vram_bytes = 0;
  double load_ms = 0.0;

  // Owns all device allocations; frees cleanly on destruction.
  std::vector<void*> device_allocs;

  Dsv41RankWeightStore() = default;
  ~Dsv41RankWeightStore();
  Dsv41RankWeightStore(const Dsv41RankWeightStore&) = delete;
  Dsv41RankWeightStore& operator=(const Dsv41RankWeightStore&) = delete;
  Dsv41RankWeightStore(Dsv41RankWeightStore&& other) noexcept;
  Dsv41RankWeightStore& operator=(Dsv41RankWeightStore&& other) noexcept;

  void release();
};

// Load one TP rank's complete device weights from an already-opened Dsv41Safetensors.
std::unique_ptr<Dsv41RankWeightStore> load_dsv41_rank_weights(
    const Dsv41Config& cfg, const Dsv41Safetensors& st,
    const Dsv41WeightLoadOptions& opts);

// Convenience: load all TP ranks in parallel across `gpu_ids` (e.g. {0,1,2,3}).
std::vector<std::unique_ptr<Dsv41RankWeightStore>> load_dsv41_tp_weights(
    const Dsv41Config& cfg, const std::string& model_dir,
    const std::vector<int>& gpu_ids, bool load_dspark = true,
    bool prefer_pread = false);

}  // namespace umminfer::deepseek_v41
