// SPDX-License-Identifier: Apache-2.0
//
// Shared ABI, weight layouts, workspace structs, and launch declarations for
// pure C++/CUDA Hopper SM90 DeepSeek-V4.1-Flash-1214 kernels.
//
// Zero Python at build or runtime (AGENTS.md Law #1). Every kernel compiles
// directly with nvcc -arch=sm_90a and operates on single-copy lane-direct
// packed weights (zero Humming padding waste, saving ~7.5 GB/GPU and ~11% HBM
// bandwidth across 4xH20 TP=4).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace umminfer::dsv41::kernels {

using bf16 = __nv_bfloat16;

// ---- Model shape constants (DeepSeek-V4.1-Flash-1214, TP=4) -----------------

constexpr int kHidden = 5120;
constexpr int kVocabSize = 129280;
constexpr int kNumLayers = 40;
constexpr int kNumHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kNopeDim = 448;
constexpr int kRopeDim = 64;
constexpr int kQLoraRank = 1280;
constexpr int kOGroups = 8;
constexpr int kOLoraRank = 1024;
constexpr int kSwaWindow = 128;

constexpr int kIndexHeads = 32;
constexpr int kIndexHeadDim = 128;
constexpr int kIndexTopk = 512;
constexpr int kCandTopkBlocks = 2048;
constexpr int kCandBlockSize = 8;

constexpr int kHcMult = 4;
constexpr int kHcMixDim = kHcMult * (kHcMult + 2);  // 24
constexpr int kHcSinkhornIters = 20;
constexpr float kRmsNormEps = 1e-20f;
constexpr float kHcEps = 1e-6f;

constexpr int kMoeInter = 2304;
constexpr int kBackboneExperts = 384;
constexpr int kBackboneTopK = 6;
constexpr int kDsparkExperts = 128;
constexpr int kDsparkTopK = 3;
constexpr float kRoutedScaling = 1.5f;
constexpr float kSwigluLimit = 10.0f;

constexpr int kDsparkLayers = 3;
constexpr int kDsparkBlockSize = 5;
constexpr int kDsparkMarkovRank = 256;
constexpr int kDsparkNoiseTokenId = 128799;

constexpr int kMaxTpWorld = 4;
constexpr int kDecodeMaxM = 8;  // Register-direct m16n8k16 fast path (M=1..8)

// ---- Single-copy packed weight structs --------------------------------------

// Lane-direct m16n8k16 MXFP8 weight (32x32 UE8M0 block scale, zero padding).
//   w_tc:     uint4[K/16][N/32][32]  (1 uint4/lane = 32 rows x 16 K FP8 = 512B)
//             Total bytes = N * K (1.00x raw checkpoint size).
//   scale_tc: uint8_t[K/32][N/32]    (1 UE8M0 byte per 32x32 block, transposed)
//             Total bytes = (N/32) * (K/32).
// Both decode (M=1..8) and prefill (M>8) read this exact single copy.
struct Mxfp8TcWeight {
  uint4* w_tc = nullptr;
  uint8_t* scale_tc = nullptr;
  int n = 0;  // Output columns (must be multiple of 32; 64 for fast 2-block path)
  int k = 0;  // Input columns (must be multiple of 32)
};

// Single-copy Humming-native kdiv=32 MXFP4 routed-MoE weight (1x32 fused
// UE8M0 scale + per-expert float ws2, zero padding, zero duplicate weights).
// Sharded by TP=world along inter (TP=4 -> inter_loc = 576 = 9 * 64).
//   w13_tc: uint4[E][hidden/32][inter_loc/64 * 2][2][32]  (interleave_mode=2)
//   s13_tc: uint2[E][hidden/32][inter_loc/64 * 2][8]     (shifted 1..12 E8M0)
//   ws2_13: float[E]                                      (2^(s_min_new - 128))
//   w2_tc:  uint4[E][inter_loc/32][hidden/64][2][32]      (interleave_mode=2)
//   s2_tc:  uint2[E][inter_loc/32][hidden/64][8]          (shifted 1..12 E8M0)
//   ws2_2:  float[E]                                      (2^(s_min_new - 128))
struct Mxfp4MoeTcWeight {
  uint4* w13_tc = nullptr;
  uint2* s13_tc = nullptr;
  float* ws2_13 = nullptr;
  uint4* w2_tc = nullptr;
  uint2* s2_tc = nullptr;
  float* ws2_2 = nullptr;
  int num_experts = 0;  // 384 (backbone) or 128 (DSpark)
  int hidden = kHidden;
  int inter_loc = 576;  // kMoeInter / tp_world (576 for TP4, 2304 for TP1)
};

// ---- KV Cache record formats (matching model.py & SuperInfer V4) ------------

// SWA / uncompressed KV cache record: 512 dims quantized per-32 UE8M0 FP8
// (exact match to model.py: act_quant(kv, 32, "ue8m0", inplace=True)).
// Stored contiguously per slot as:
//   data[512]:  uint8_t (float8_e4m3fn)
//   scale[16]:  uint8_t (UE8M0, 1 per 32 dims)
//   pad[16]:    alignment padding to 544 bytes (34 * 16B, 16-byte aligned!)
struct alignas(16) SwaKvRecord {
  uint8_t fp8[kHeadDim];
  uint8_t scale[kHeadDim / 32];
  uint8_t pad[16];
};
static_assert(sizeof(SwaKvRecord) == 544, "SwaKvRecord must be 544 bytes");

// Compressed KV cache record: 512 dims quantized per-16 E4M3 FP4
// (exact match to model.py: fp4_act_quant(latent, 16, True, scale=e4m3)).
// Stored per slot as:
//   fp4[256]:   uint8_t (2 E2M1 nibbles/byte: low=even, high=odd)
//   scale[32]:  uint8_t (float8_e4m3fn, 1 per 16 dims)
// Total = 288 bytes (18 * 16B, 16-byte aligned!).
struct alignas(16) CompKvRecord {
  uint8_t fp4[kHeadDim / 2];
  uint8_t scale_e4m3[kHeadDim / 16];
};
static_assert(sizeof(CompKvRecord) == 288, "CompKvRecord must be 288 bytes");

// Indexer K cache record: 128 dims quantized FP8 (with per-token FP32 scale,
// matching SuperInfer's 132B record, OR FP4-simulated FP8 for exact model.py
// parity). Padded to 144 bytes (9 * 16B) for 16-byte vectorized loads, or
// split into separate [num_slots, 128] uint8 + [num_slots] float for TMA/cp.async.
struct IndexerKCache {
  uint8_t* k_fp8 = nullptr;   // [max_comp_len, 128] float8_e4m3fn (16B aligned)
  float* k_scale = nullptr;   // [max_comp_len] FP32 scale (1.0f if pre-scaled)
  int max_comp_len = 0;
};

// ---- Workspace structs (pre-allocated once, zero alloc in CUDA graphs) ------

struct DenseSplitKWorkspace {
  float* part = nullptr;   // [max_tiles * max_sk * 8 * 64] FP32 partials
  int* counters = nullptr; // [max_tiles] zero-initialized, auto-reset by kernel
  int max_tiles = 0;
  int max_sk = 0;
};

// Contract name for the fused wq_b+RoPE launcher (same split-K storage).
using DenseFp8Workspace = DenseSplitKWorkspace;

struct MoeWorkspace {
  float* router_logits = nullptr;  // [max_m, 384]
  int* topk_ids = nullptr;         // [max_m, 6]
  float* topk_weights = nullptr;   // [max_m, 6]
  // Low-batch (M <= 8) expert-union buffers:
  float* part13 = nullptr;         // [max_union * row_blocks13 * max_chunks * 8 * 128]
  bf16* h_inter = nullptr;         // [max_union * 8 * inter_loc]
  bf16* y_exp = nullptr;           // [max_union * 8 * hidden]
  int* counters = nullptr;         // [max_union * row_blocks13 + row_blocks2]
  bf16* shared_inter = nullptr;    // [max_m * 2 * inter_loc]
  bf16* shared_out = nullptr;      // [max_m * hidden]
  // Prefill (M > 8) grouped-token buffers:
  int* expert_counts = nullptr;    // [384]
  int* expert_offsets = nullptr;   // [385]
  int* token_map = nullptr;        // [max_prefill_m * 6] (slot -> token)
  int* weight_slot = nullptr;      // [max_prefill_m * 6] (slot -> original flat idx)
  bf16* prefill_x = nullptr;       // [max_prefill_m * 6 * hidden]
  bf16* prefill_h = nullptr;       // [max_prefill_m * 6 * inter_loc]
  bf16* prefill_y = nullptr;       // [max_prefill_m * 6 * hidden]
  int max_m = 0;
  int max_union = 48;              // 8 * 6 = 48 max distinct experts for M<=8
  int inter_loc = 576;
};

// Dual-tier TierVQ-MoE Cold 1.00-bit Hadamard 8D-VQ layer weights (EP-sharded
// across tp_world so each GPU holds 336/tp_world complete inter=2304 experts
// in coalesced uint2 layout — zero cross-GPU Hadamard split, zero extra AR!).
struct TierVqColdLayerWeight {
  const uint8_t* cold_blobs = nullptr;   // [num_local_cold * 4,700,160]
  const int32_t* orig_to_hot = nullptr;  // [384] -> [0..hot_k-1] or -1
  const int32_t* orig_to_cold = nullptr; // [384] -> [0..num_local_cold-1] or -1
  const float* codebook = nullptr;       // [256, 8] global 8 KB codebook
  int hot_k = 0;
  int num_local_cold = 0;
  int hidden = kHidden;
  int inter = kMoeInter;
};

struct TierVqWorkspace {
  int* hot_topk_ids = nullptr;     // [max_m * 6]
  int* cold_pair_tok = nullptr;    // [max_m * 6]
  int* cold_pair_cid = nullptr;    // [max_m * 6]
  float* cold_pair_wt = nullptr;   // [max_m * 6]
  int* cold_pair_count = nullptr;  // [1]
  void* lut13 = nullptr;           // __half [8, 640, 256] (2.62 MB)
  float* w13_part = nullptr;       // [48, 4, 4608] FP32 (3.54 MB)
  void* lut2 = nullptr;            // __half [48, 288, 256] (7.08 MB)
  float* w2_out = nullptr;         // [48, 5120] FP32 (0.98 MB)
  bf16* hot_out = nullptr;         // [max_m * 5120] BF16
  int max_m = 0;
};

struct MlaWorkspace {
  float* work_o = nullptr;         // [max_m * max_splits * 16 * 512] FP32 partials
  float* work_ml = nullptr;        // [max_m * max_splits * 16 * 2]  (max, sum_exp)
  int max_m = 0;
  int max_splits = 16;             // 2 SWA + 8 compressed + margin
};

struct IndexerWorkspace {
  float* logits = nullptr;         // [max_m, max_comp_len_aligned]
  float* block_max = nullptr;      // [max_m, ceil(logits_stride / 8)] (Wave 166)
  float* masked_logits = nullptr;  // [max_m, kCandTopkBlocks * kCandBlockSize] compact L2 buffer
  int* cand_blocks = nullptr;      // [max_m, kCandTopkBlocks]
  uint32_t* cand_bits = nullptr;   // [max_m, ceil(max_comp_len / 256)]
  int* topk_indices = nullptr;     // [max_m, kIndexTopk]
  int max_m = 0;
  int logits_stride = 0;           // multiple of 64
  int block_max_stride = 0;        // ceil(logits_stride / 8), multiple of 8
  int cand_bits_stride = 0;        // words per row
};

// ---- TP4 Lamport All-Reduce + mHC symmetric mailbox -------------------------

constexpr int kLamportGens = 3;
constexpr uint16_t kBf16NegZero = 0x8000u;

struct LamportRankMailbox {
  // [3 generations][tp_world][capacity_m * kHidden] BF16 (as uint16_t)
  uint16_t* local = nullptr;
  // Optional NVSwitch multicast address (nullptr -> P2P unicast peers[])
  uint16_t* mcast = nullptr;
  // Peer pointers for unicast NVLink P2P push (valid after cudaDeviceEnablePeerAccess)
  uint16_t* peers[kMaxTpWorld] = {};
  // Device stage_state[2]: [0] = NEXT_STAGE, [1] = ACTIVE_STAGE
  uint32_t* stage_state = nullptr;
  // P2P argmax/Markov exchange slots (64-bit order-preserving keys + epoch tags)
  uint64_t* arg_keys[kMaxTpWorld] = {};   // [2][8][kMaxTpWorld] on each rank
  uint32_t* arg_tags[kMaxTpWorld] = {};   // [2][8][kMaxTpWorld] on each rank
  uint32_t* arg_epoch = nullptr;          // [8] per-slot monotonic launch epochs
  int tp_world = 1;
  int tp_rank = 0;
  int capacity_m = 16;
};

struct MhcWorkspace {
  float* mix_part = nullptr;  // [max_splits * max_m * 24]
  float* sqr_part = nullptr;  // [max_splits * max_m]
  float* pre = nullptr;       // [max_m * 4]
  float* post = nullptr;      // [max_m * 4]
  float* comb = nullptr;      // [max_m * 16]
  int max_m = 0;
  int max_splits = 32;
};

// ---- Load-time GPU Weight Repack API ----------------------------------------

void repack_mxfp8_tc(const uint8_t* w_fp8_raw, const uint8_t* scale_ue8m0_raw,
                     Mxfp8TcWeight dst, cudaStream_t stream);

// Fuse two [N_a, K] + [N_b, K] MXFP8 matrices vertically into [N_a + N_b, K]
// (used for wq_a|wkv [1792, 5120] and shared w1|w3 [1152, 5120]).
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

// Batch repack all E experts when laid out contiguously [E, ...]
void repack_mxfp4_moe_all_tc(const uint8_t* w1_all, const uint8_t* s1_all,
                             const uint8_t* w3_all, const uint8_t* s3_all,
                             const uint8_t* w2_all, const uint8_t* s2_all,
                             Mxfp4MoeTcWeight dst, cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
