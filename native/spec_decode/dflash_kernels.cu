// SPDX-License-Identifier: Apache-2.0
//
// dflash_kernels.cu — CUDA implementations of the spec-decode device kernels.
// Every kernel is a pure function of device pointers and scalar config; there
// is no host synchronization, allocation or D2H copy on the launch path, so the
// whole pipeline is CUDA-Graph capturable.

#include "dflash_kernels.cuh"

#include <cstdio>

namespace umm::spec {

namespace {

// ---------------------------------------------------------------------------
// prepare_inputs
// ---------------------------------------------------------------------------

__global__ void prepare_inputs_kernel(SpecShape sh, SpecStepConfig cfg,
                                      SpecPtrs p) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int K = sh.num_steps;
  const int rej = p.suffix_rejected ? p.suffix_rejected[r] : 0;
  const int ctx_base = r * sh.ctx_cap;

  // Mask the rejected context suffix rows to kPadSlotId.
  for (int j = t; j < sh.ctx_cap; j += kReduceLanes) {
    int32_t slot = p.in_ctx_slots[ctx_base + j];
    if (rej > 0 && j >= sh.ctx_cap - rej) slot = kPadSlotId;
    p.out_ctx_slots[ctx_base + j] = slot;
  }

  if (t < K) {
    const int off = t;
    int32_t first;
    if (cfg.sample_from_anchor && p.anchor) {
      first = p.anchor[r];
    } else if (p.bonus) {
      first = p.bonus[r];
    } else if (p.state) {
      first = p.state[r].bonus_token;
    } else {
      first = 0;
    }
    int64_t cur = p.state ? p.state[r].cur_pos : 0;
    int qb = r * K;
    p.query_ids[qb + off] = (off == 0) ? first : cfg.mask_token_id;
    p.query_pos[qb + off] = cur - 1 + off;
    p.query_slots[qb + off] = kPadSlotId;
    p.sample_pos[r * K + off] = cur + off + 1;
    p.sample_mapping[r * K + off] = r;
  }

  // K+1 verification row positions, derived from the device cursor.
  if (t <= K && p.row_pos) {
    p.row_pos[r * (K + 1) + t] = (p.state ? p.state[r].cur_pos : 0) + t;
  }
}

// ---------------------------------------------------------------------------
// DFlash2 sequential candidate walk
// ---------------------------------------------------------------------------

__global__ void selector_walk_kernel(SpecShape sh, SpecStepConfig cfg,
                                    SpecPtrs p) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int K = sh.num_steps;
  const int topk = sh.top_k;

  __shared__ float wf[kReduceLanes];
  __shared__ int wi[kReduceLanes];

  const int rs = p.sample_mapping[r * K];
  if (rs < 0) return;
  const uint64_t seed = p.seeds[rs];
  const float temp = p.temperature ? p.temperature[rs] : 0.0f;
  const bool probabilistic = temp != 0.0f;

  int previous = 0;
  for (int step = 0; step < K; ++step) {
    const int flat = r * K + step;
    const int score_base = (flat * topk + previous) * topk;
    const int cand_base = flat * topk;
    const uint64_t step_seed = spec_step_seed(seed, step);
    const int64_t sample_pos = p.sample_pos[flat] - 1;

    float best = -INFINITY;
    int idx = INT32_MAX;
    if (t < topk) {
      const int k = t;
      const float s = p.walk_scores[score_base + k];
      const int32_t tok = p.cand_ids[cand_base + k];
      p.realized_scores[cand_base + k] = s;
      float v = s;
      if (probabilistic) {
        float g = spec_gumbel_noise(step_seed, sample_pos, tok, true);
        v = s / temp + g;
      }
      best = v;
      idx = k;
    }
    const int index = dev::block_argmax(best, idx, wf, wi);
    if (t == 0) {
      const int32_t token = p.cand_ids[cand_base + index];
      p.draft_tokens[flat] = token;
    }
    previous = index;
  }
}

// ---------------------------------------------------------------------------
// DFlash2 sequential candidate walk — single-warp fast path for top_k <= 32.
// The sequential step dependency stays on one warp; the within-step argmax is
// a shuffle reduction with no barriers. Winner index is tie-min, matching the
// CPU strict scan.
// ---------------------------------------------------------------------------

__global__ void selector_walk_warp_kernel(SpecShape sh, SpecStepConfig cfg,
                                         SpecPtrs p) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int K = sh.num_steps;
  const int topk = sh.top_k;

  const int rs = p.sample_mapping[r * K];
  if (rs < 0) return;
  const uint64_t seed = p.seeds[rs];
  const float temp = p.temperature ? p.temperature[rs] : 0.0f;
  const bool probabilistic = temp != 0.0f;

  int previous = 0;
  for (int step = 0; step < K; ++step) {
    const int flat = r * K + step;
    const int score_base = (flat * topk + previous) * topk;
    const int cand_base = flat * topk;
    const uint64_t step_seed = spec_step_seed(seed, step);
    const int64_t sample_pos = p.sample_pos[flat] - 1;

    float best = -INFINITY;
    int idx = INT32_MAX;
    if (t < topk) {
      const float s = p.walk_scores[score_base + t];
      const int32_t tok = p.cand_ids[cand_base + t];
      p.realized_scores[cand_base + t] = s;
      float v = s;
      if (probabilistic) {
        float g = spec_gumbel_noise(step_seed, sample_pos, tok, true);
        v = s / temp + g;
      }
      best = v;
      idx = t;
    }
    // Warp argmax with smallest-index tie break.
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, best, o);
      int oi = __shfl_down_sync(0xffffffffu, idx, o);
      if (ov > best || (ov == best && oi < idx)) {
        best = ov;
        idx = oi;
      }
    }
    const int index = __shfl_sync(0xffffffffu, idx, 0);
    if (t == 0) p.draft_tokens[flat] = p.cand_ids[cand_base + index];
    previous = index;
  }
}

// ---------------------------------------------------------------------------
// Realized draft-logits cache scatter (one program per (req, step)).
// ---------------------------------------------------------------------------

__global__ void cache_draft_logits_kernel(SpecShape sh, SpecStepConfig cfg,
                                          SpecPtrs p) {
  const int flat = blockIdx.x;
  const int k = threadIdx.x;
  const int K = sh.num_steps;
  const int topk = sh.top_k;
  const int V = sh.vocab;

  const int rs = p.sample_mapping[flat];
  if (rs < 0) return; // block-uniform: every lane returns together
  const int step = flat % K;
  const int cand_base = flat * topk;
  const int cache_base = (rs * K + step) * topk;
  float* logits_row = p.draft_logits + rs * K * V + step * V;

  // Phase 1: erase the previous generation's candidate ids. All lanes reach
  // the barrier; only k < topk touch memory.
  if (k < topk) {
    int32_t old = p.cached_cand[cache_base + k];
    if (old >= 0 && old < V) logits_row[old] = -INFINITY;
  }
  __syncthreads();
  // Phase 2: write the realized scores at the current candidate ids.
  if (k < topk) {
    int32_t tok = p.cand_ids[cand_base + k];
    float s = p.realized_scores[cand_base + k];
    if (tok >= 0 && tok < V) logits_row[tok] = s;
    p.cached_cand[cache_base + k] = tok;
  }
}

// ---------------------------------------------------------------------------
// Rejection sampling + residual resample, one block per request
// ---------------------------------------------------------------------------

__global__ void rejection_sample_kernel(SpecShape sh, SpecStepConfig cfg,
                                        SpecPtrs p) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int K = sh.num_steps;
  const int V = sh.vocab;

  __shared__ float smf[kReduceLanes];
  __shared__ int smi[kReduceLanes];

  const int rs = p.sample_mapping[r * K];
  if (rs < 0) {
    if (t == 0) {
      p.emitted_count[r] = 0;
      p.accepted_drafts[r] = 0;
      p.rejected_step[r] = K;
    }
    return;
  }

  const float temp = p.temperature ? p.temperature[rs] : 0.0f;
  const uint64_t seed = p.seeds[rs];
  const bool greedy = temp == 0.0f;
  const bool has_draft = cfg.has_draft_logits && p.draft_logits != nullptr;

  int accepted = 0;
  int reject_at = K;
  int recovery = 0;
  bool did_reject = false;

  for (int i = 0; i < K; ++i) {
    const int trow = r * (K + 1) + i;
    const float* tlogits = p.target_logits + trow * V;
    int32_t draw = p.draft_tokens_r[r * K + i];
    const bool valid = draw >= 0;
    const int d = draw < 0 ? 0 : draw;

    if (greedy) {
      const int arg = dev::block_argmax_raw(tlogits, V, smf, smi);
      const bool accept = valid && (arg == d);
      if (accept) {
        accepted++;
      } else {
        reject_at = i;
        recovery = arg;
        did_reject = true;
        break;
      }
    } else {
      const float lse_t = dev::block_lse(tlogits, V, temp, smf);
      const float logp_d = tlogits[d] / temp - lse_t;
      float logq_d = 0.0f;
      float lse_q = 0.0f;
      const float* qrow = nullptr;
      if (has_draft) {
        qrow = p.draft_logits + rs * K * V + i * V;
        lse_q = dev::block_lse(qrow, V, temp, smf);
        logq_d = qrow[d] / temp - lse_q;
      }
      const int64_t pos = p.row_pos[trow];
      const float u = spec_accept_uniform(seed, pos);
      const bool accept = valid && (logp_d > spec_logf(u) + logq_d);
      if (!accept) {
        reject_at = i;
        recovery = dev::block_residual_argmax(
            tlogits, qrow, V, lse_t, lse_q, temp, seed, pos, d, has_draft,
            smf, smi);
        did_reject = true;
        break;
      }
      accepted++;
    }
  }

  // Bonus token when every draft was accepted (block-wide reduction).
  int bonus = 0;
  if (!did_reject) {
    const int brow = r * (K + 1) + K;
    const float* blogits = p.target_logits + brow * V;
    if (greedy) {
      bonus = dev::block_argmax_raw(blogits, V, smf, smi);
    } else {
      bonus = dev::block_target_gumbel_argmax(
          blogits, V, temp, seed, p.row_pos[brow], smf, smi);
    }
  }

  if (t == 0) {
    int n = 0;
    for (int i = 0; i < accepted; ++i) {
      p.emitted[r * (K + 1) + n++] = p.draft_tokens_r[r * K + i];
    }
    int last;
    if (did_reject) {
      p.emitted[r * (K + 1) + n++] = recovery;
      last = recovery;
    } else {
      p.emitted[r * (K + 1) + n++] = bonus;
      last = bonus;
    }
    p.emitted_count[r] = n;
    p.accepted_drafts[r] = accepted;
    p.rejected_step[r] = reject_at;

    DeviceSpecState& st = p.state[r];
    st.num_accepted += accepted;
    st.num_rejected += (K - accepted);
    st.bonus_token = last;
    if (p.suffix_rejected) p.suffix_rejected[r] = K - accepted;
  }
}

// ---------------------------------------------------------------------------
// Post update + commit
// ---------------------------------------------------------------------------

__global__ void post_update_commit_kernel(SpecShape sh, SpecStepConfig cfg,
                                          SpecPtrs p) {
  const int r = blockIdx.x;
  if (threadIdx.x != 0) return;
  const int K = sh.num_steps;
  DeviceSpecState& st = p.state[r];
  const int n = p.emitted_count[r];

  bool stop = st.stop_hit != 0;
  const int64_t start = st.cur_pos;
  for (int j = 0; j < n; ++j) {
    const int32_t tok = p.emitted[r * (K + 1) + j];
    const int64_t logical = start + j;
    if (p.history) {
      p.history[r * sh.ring_cap + (logical % sh.ring_cap)] = tok;
    }
    if (cfg.stop_token_id >= 0 && tok == cfg.stop_token_id) stop = true;
  }
  const int64_t new_pos = start + n;
  st.cur_pos = new_pos;
  st.ctx_len = new_pos;
  if (cfg.max_tokens > 0 && new_pos >= cfg.max_tokens) stop = true;
  st.stop_hit = stop ? 1 : 0;
  if (st.lease_remaining > 0) st.lease_remaining -= 1;
  st.epoch += 1;

  if (p.stats) {
    SpecAcceptanceStats& s = p.stats[r];
    s.rounds += 1;
    s.proposed += K;
    s.accepted += p.accepted_drafts[r];
    s.rejected += (K - p.accepted_drafts[r]);
    s.emitted += n;
    s.acceptance_rate =
        s.proposed > 0
            ? static_cast<float>(s.accepted) / static_cast<float>(s.proposed)
            : 0.0f;
  }
}

} // namespace

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

void launch_dflash_prepare_inputs(const SpecShape& shape,
                                  const SpecStepConfig& cfg, SpecPtrs& p,
                                  cudaStream_t stream) {
  prepare_inputs_kernel<<<shape.num_reqs, kReduceLanes, 0, stream>>>(
      shape, cfg, p);
}

void launch_dflash2_candidate_walk(const SpecShape& shape,
                                   const SpecStepConfig& cfg, SpecPtrs& p,
                                   cudaStream_t stream) {
  if (shape.top_k <= 32) {
    selector_walk_warp_kernel<<<shape.num_reqs, 32, 0, stream>>>(shape, cfg, p);
  } else {
    selector_walk_kernel<<<shape.num_reqs, kReduceLanes, 0, stream>>>(
        shape, cfg, p);
  }
  if (p.draft_logits != nullptr && p.cached_cand != nullptr) {
    cache_draft_logits_kernel<<<shape.num_reqs * shape.num_steps, 64, 0,
                               stream>>>(shape, cfg, p);
  }
}

void launch_spec_rejection_sample(const SpecShape& shape,
                                  const SpecStepConfig& cfg, SpecPtrs& p,
                                  cudaStream_t stream) {
  rejection_sample_kernel<<<shape.num_reqs, kReduceLanes, 0, stream>>>(
      shape, cfg, p);
}

void launch_spec_post_update_and_commit(const SpecShape& shape,
                                        const SpecStepConfig& cfg, SpecPtrs& p,
                                        cudaStream_t stream) {
  post_update_commit_kernel<<<shape.num_reqs, kReduceLanes, 0, stream>>>(
      shape, cfg, p);
}

} // namespace umm::spec
