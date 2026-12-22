// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA DSpark k=5 Markov Speculative Drafter, Target
// TP4 Argmax/Sampling, Confidence Head, and Speculative Verification kernels.
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

struct DsparkScratch {
  uint64_t* part_keys = nullptr;  // [256] per-CTA 64-bit argmax keys
  int* counter = nullptr;         // [8] auto-reset arrival counters
  float* markov_f32 = nullptr;    // optional scratch
  bf16* markov_embeds = nullptr;  // [kDsparkBlockSize, kDsparkMarkovRank]
};

// Capture target layer attention-input mean across hc_mult streams:
//   h [M, 4, 5120] -> main_hidden [M, 15360] at slot_idx in {0, 1, 2}
//   (called BEFORE layers 37, 38, 39 run, per model.py:1268).
void launch_dsv41_capture_hc_mean(const bf16* h, bf16* main_hidden,
                                  int slot_idx, int m, cudaStream_t stream);

// Embed token_ids [M] from embed_w [vocab_size, 5120] BF16 (replicated or
// vocab-sharded) and expand into [M, 4, 5120] + identity pre_mix [M, 4] = [1,0,0,0].
void launch_dsv41_embed_expand_hc(const int* token_ids, const bf16* embed_w,
                                  bf16* h_out, float* pre_mix_out, int m,
                                  int vocab_start, int vocab_shard,
                                  cudaStream_t stream);

// Prepare DSpark k=5 draft inputs:
//   start_pos: last context KV position already inserted in swa_cache (so
//     ctx_len = min(128, start_pos + 1) covers slots 0..ctx_len-1, and the
//     draft block starts at anchor_pos = start_pos + 1).
//   draft_ids[0] = *anchor_token_dev, draft_ids[1..4] = 128799 (noise token),
//   positions[i] = start_pos + 1 + i,
//   swa_indices[5, total_k] = non-causal [0..ctx_len-1] + [128..128+block_size-1].
void launch_dsv41_dspark_prep_inputs(const int* anchor_token_dev, int start_pos,
                                     int block_size, int noise_token_id,
                                     int* draft_ids_out, int64_t* positions_out,
                                     int* swa_indices_out, int* swa_k_out,
                                     cudaStream_t stream);

// 5-step sequential vocab-sharded Markov head + greedy/Gumbel-max sampling +
// NVSwitch P2P cross-rank winner exchange (zero host sync, CUDA-graph safe!).
//   base_logits_shard: [block_size, shard_vocab] FP32
//   markov_embed:      [129280, 256] BF16 (replicated)
//   markov_head_shard: [shard_vocab, 256] BF16 (vocab-sharded)
//   draft_tokens_out:  [block_size + 1] int32 ([anchor, d1, d2, d3, d4, d5])
//   draft_logits_out:  optional [block_size, shard_vocab] FP32 (for temp > 0)
void launch_dsv41_dspark_markov_5step(
    const float* base_logits_shard, const bf16* markov_embed,
    const bf16* markov_head_shard, const int* anchor_token_dev,
    int* draft_tokens_out, float* draft_logits_out, bf16* markov_embeds_out,
    int block_size, int vocab_start, int shard_vocab, float temperature,
    uint64_t seed, int step_pos, const LamportRankMailbox& mbox,
    DsparkScratch scratch, cudaStream_t stream);

// Confidence head: reads pre-norm collapsed x [block_size, 5120] (BEFORE
// mtp.2.norm!) and markov_embeds [block_size, 256] -> confidence [block_size] FP32.
void launch_dsv41_dspark_confidence(const bf16* x_prenorm,
                                    const bf16* markov_embeds,
                                    const bf16* proj_w, float* confidence_out,
                                    int block_size, cudaStream_t stream);

void launch_dsv41_dspark_confidence_f32(const bf16* x_prenorm,
                                        const bf16* markov_embeds,
                                        const float* proj_w_f32,
                                        float* confidence_out, int block_size,
                                        cudaStream_t stream);

// TP-vocab-sharded argmax / min-p truncated Gumbel-max sampling for target
// lm_head [M, shard_vocab] FP32 -> sampled_tokens [M] int32 (zero host sync,
// bit-identical TP1 == TP4). When `temperature > 0` and `min_p > 0`, masks out
// tail tokens with `logit < global_max_logit + log(min_p)` so 129K vocab tail
// noise never corrupts structured JSON/DSML outputs.
void launch_dsv41_tp_sample_logits(const float* logits_shard,
                                   int* sampled_tokens_out, int m,
                                   int vocab_start, int shard_vocab,
                                   float temperature, float min_p,
                                   uint64_t seed, int step_pos,
                                   const LamportRankMailbox& mbox,
                                   DsparkScratch scratch, cudaStream_t stream);

// Greedy speculative verification on device (zero host sync during graph):
//   draft_tokens:  [k + 1] = [anchor, d1..dk]
//   target_tokens: [k + 1] = target argmax at verify positions [0..k]
//   Writes accepted_out[0..accept_len] (length accept_len + 1, including bonus
//   or corrected token) and *num_accepted_out in [0..k] (so emitted = *num_accepted_out + 1).
void launch_dsv41_spec_verify_greedy(const int* draft_tokens,
                                     const int* target_tokens, int k,
                                     int* accepted_out, int* num_accepted_out,
                                     cudaStream_t stream);

// Lossless stochastic speculative verification (Leviathan/Chen rejection sampling)
// for full-vocab target_logits [k+1, vocab] and draft_logits [k, vocab] FP32.
void launch_dsv41_spec_verify_stochastic(
    const int* draft_tokens, const float* target_logits,
    const float* draft_logits, int k, int vocab_size, float temperature,
    uint64_t seed, int step_pos, int* accepted_out, int* num_accepted_out,
    cudaStream_t stream);

// Wave 171: TP-vocab-sharded lossless Leviathan/Chen stochastic speculative
// verification (works identically for TP=1/2/4 with zero full-vocab AllGather,
// supporting exact target min_p truncation matching tp_sample_logits).
void launch_dsv41_tp_spec_verify_stochastic(
    const int* draft_tokens, const float* target_logits_shard,
    const float* draft_logits_shard, int k, int vocab_start, int shard_vocab,
    float temperature, float min_p, uint64_t seed, int step_pos,
    const LamportRankMailbox& mbox, int* accepted_out, int* num_accepted_out,
    cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
