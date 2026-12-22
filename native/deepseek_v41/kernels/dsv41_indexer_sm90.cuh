// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA Indexer kernels for DeepSeek-V4.1-Flash-1214:
//   - index_n_heads=32, head_dim=128, topk=512
//   - index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]
//   - candidate_source_layer_id=20 (topk_blocks=2048, block_size=8)
//   - Native SM90 FP8 mma.sync.aligned.m16n8k32 logits kernel sharing each
//     64-position K tile across all M verify tokens!
//   - Single-CTA 4096-bin linear histogram + radix refinement candidate block
//     selector & top-512 selector (ported from SuperInfer IdxSelect2).
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

// Indexer K update (layers 2, 8, 14, 20):
//   latent_pre_rope [n_emitted, 512] -> wk [128, 512] -> k_norm (128, 1e-20) ->
//   GPT-J RoPE on dims 64..127 at pos = (start_comp_idx + j) * ratio ->
//   optional per-32 UE8M0 FP4 rounding (exact model.py:549) ->
//   per-token E4M3 FP8 quant + FP32 scale -> IndexerKCache.
void launch_dsv41_indexer_k_insert(const bf16* k_raw, const bf16* k_norm_w,
                                   float eps, IndexerKCache k_cache,
                                   int start_comp_idx, int n_emitted, int ratio,
                                   const float* cos_sin, bool simulate_fp4,
                                   cudaStream_t stream,
                                   int64_t rope_offset = 0);

// Graph-capturable device-position variant of indexer_k_insert:
// fixed grid ceil(m / ratio), reads start_pos = *d_start_pos (and optional
// logical RoPE offset `*d_rope_offset`, strictly even) on GPU.
void launch_dsv41_indexer_k_insert_devpos(
    const bf16* k_raw, const bf16* k_norm_w, float eps,
    IndexerKCache k_cache, const int* d_start_pos, int m, int ratio,
    const float* cos_sin, bool simulate_fp4, cudaStream_t stream,
    const int64_t* d_rope_offset = nullptr);

// Indexer Q RoPE + per-head E4M3 FP8 quant (with optional per-32 UE8M0 FP4
// rounding to match model.py:556).
//   q_bf16: [M, 32, 128] BF16 -> q_fp8 [M, 32, 128] uint8, q_scale [M, 32] FP32
void launch_dsv41_indexer_q_rope_quant(
    const bf16* q_bf16, uint8_t* q_fp8, float* q_scale,
    const int64_t* positions, const float* cos_sin, int m, bool simulate_fp4,
    cudaStream_t stream);

// SM90 FP8 TensorCore (mma.sync.m16n8k32) Indexer Logits:
//   logits[t, p] = sum_{h=0..31} relu((q[t,h] . k[p]) * q_scale[t,h] * k_scale[p])
//                                * weights[t, h]
//                  for p < comp_lens[t] (and cand_bits[t, p>>8] bit (p>>3)&31 if masked),
//                  else -inf.
void launch_dsv41_indexer_logits(
    const uint8_t* q_fp8, const float* q_scale, const float* weights,
    IndexerKCache k_cache, const int* comp_lens, int max_comp_len, int m,
    bool use_cand_mask, IndexerWorkspace ws, cudaStream_t stream,
    bool enable_pdl = true);

// Graph-capturable persistent fixed-grid variant of indexer_logits:
// fixed grid (78, ceil(m / 8), 1) reads comp_lens[0..m-1] on GPU and loops over
// 64-position tiles dynamically with zero host dependency (reuses Q in SMEM!).
void launch_dsv41_indexer_logits_graph(
    const uint8_t* q_fp8, const float* q_scale, const float* weights,
    IndexerKCache k_cache, const int* comp_lens, int m,
    bool use_cand_mask, IndexerWorkspace ws, cudaStream_t stream,
    bool enable_pdl = true);

// Level-1 Candidate Block Selector (layer 20, topk_blocks=2048, block_size=8):
//   Scores each 8-position block by max(logits), pins newest reachable block
//   (comp_len - 1) / 8 to +inf, selects top-2048 blocks, writes cand_blocks
//   and per-row candidate bitmap ws.cand_bits.
void launch_dsv41_indexer_select_candidates(const int* comp_lens, int m,
                                            int topk_blocks,
                                            IndexerWorkspace ws,
                                            cudaStream_t stream,
                                            bool enable_pdl = true);

// Level-2 Top-512 Position Selector:
//   Selects top-512 positions per row from ws.logits (or O(1) compact
//   ws.masked_logits when use_cand_mask=true), sorted ascending in position
//   order, unreachable entries set to -1.
void launch_dsv41_indexer_topk512(const int* comp_lens, int m, int topk,
                                  IndexerWorkspace ws, cudaStream_t stream,
                                  bool enable_pdl = true,
                                  bool use_cand_mask = false);

}  // namespace umminfer::dsv41::kernels
