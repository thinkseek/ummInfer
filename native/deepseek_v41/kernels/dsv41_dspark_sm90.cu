// SPDX-License-Identifier: Apache-2.0
//
// Pure C++/CUDA Hopper SM90 DSpark k=5 Markov Speculative Drafter, TP4
// Argmax/Gumbel Sampling, Confidence Head, and Speculative Verification.
#include "dsv41_dspark_sm90.cuh"
#include "dsv41_tc_common.cuh"

#include <cfloat>
#include <cmath>
#include <type_traits>

namespace umminfer::dsv41::kernels {

namespace {

constexpr int kIdBits = 18;  // 129280 < 2^18 = 262144
constexpr uint32_t kIdMask = (1u << kIdBits) - 1u;

// Order-preserving f32 bits -> unsigned sort key; low 18 bits hold inverted
// global vocab id so ties deterministically pick the smallest id (torch.argmax).
__device__ __forceinline__ uint64_t encode_cand_key(float score, int gid) {
  const uint32_t b = __float_as_uint(score);
  const uint32_t ord =
      (b & 0x80000000u) ? (b ^ 0xFFFFFFFFu) : (b | 0x80000000u);
  return (static_cast<uint64_t>(ord) << kIdBits) |
         static_cast<uint64_t>(kIdMask - static_cast<uint32_t>(gid));
}

__device__ __forceinline__ int decode_cand_id(uint64_t key) {
  return static_cast<int>(kIdMask - static_cast<uint32_t>(key & kIdMask));
}

__device__ __forceinline__ float decode_cand_score(uint64_t key) {
  const uint32_t ord = static_cast<uint32_t>(key >> kIdBits);
  const uint32_t b =
      (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (ord ^ 0xFFFFFFFFu);
  return __uint_as_float(b);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int off) {
  uint32_t lo = static_cast<uint32_t>(v);
  uint32_t hi = static_cast<uint32_t>(v >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
  hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint64_t o = shfl_xor_u64(v, off);
    if (o > v) v = o;
  }
  return v;
}

// Fast deterministic counter-based PRNG (SplitMix64) keyed by (seed, pos, vid)
// -> uniform in (0, 1) -> Gumbel noise = -log(-log(u)) -> TP1 == TP4 bitwise!
__device__ __forceinline__ float uniform_01_keyed(uint64_t seed, int pos,
                                                  int vid) {
  uint64_t z = seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ull) ^
               (static_cast<uint64_t>(vid) * 0xBF58476D1CE4E5B9ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z = z ^ (z >> 31);
  // Map top 24 bits to (0, 1) strictly away from 0 and 1.
  const uint32_t r24 = static_cast<uint32_t>(z >> 40);
  return (static_cast<float>(r24) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float gumbel_noise(uint64_t seed, int pos, int vid) {
  const float u = uniform_01_keyed(seed, pos, vid);
  return -logf(-logf(u));
}

// ---- Capture hc_mean [M, 4, 5120] -> main_hidden [M, 15360] -----------------

__global__ void capture_hc_mean_kernel(const bf16* __restrict__ h,
                                       bf16* __restrict__ main_hidden,
                                       int slot_idx, int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319 (2 uint4 = 16 dims/thread = 5120)
  if (t >= m) return;
  const size_t h_base = static_cast<size_t>(t) * kHcMult * kHidden;
  const size_t dst_base = static_cast<size_t>(t) * (3 * kHidden) +
                          static_cast<size_t>(slot_idx) * kHidden;

  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * 320;
    float acc[8] = {};
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) {
      const uint4 rv = ldg_cg_u4(
          reinterpret_cast<const uint4*>(h + h_base + s * kHidden) + frag);
      const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(rh[j]);
        acc[2 * j] += f.x;
        acc[2 * j + 1] += f.y;
      }
    }
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ow[j] = pack_bf16x2(acc[2 * j] * 0.25f, acc[2 * j + 1] * 0.25f);
    }
    reinterpret_cast<uint4*>(main_hidden + dst_base)[frag] = ov;
  }
}

// ---- Embed + Expand to hc_mult=4 + identity pre_mix -------------------------

__global__ void embed_expand_hc_kernel(const int* __restrict__ token_ids,
                                       const bf16* __restrict__ embed_w,
                                       bf16* __restrict__ h_out,
                                       float* __restrict__ pre_mix_out, int m,
                                       int vocab_start, int vocab_shard) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  if (t >= m) return;

  const int tok = token_ids[t];
  const int local_id = tok - vocab_start;
  const bool in_range = (local_id >= 0 && local_id < vocab_shard);

  if (pre_mix_out != nullptr && tid < kHcMult) {
    pre_mix_out[t * kHcMult + tid] = (tid == 0) ? 1.0f : 0.0f;
  }

  const size_t h_base = static_cast<size_t>(t) * kHcMult * kHidden;
  const uint4* src =
      in_range ? reinterpret_cast<const uint4*>(
                     embed_w + static_cast<size_t>(local_id) * kHidden)
               : nullptr;

  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * 320;
    const uint4 v = in_range ? __ldg(src + frag) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) {
      reinterpret_cast<uint4*>(h_out + h_base + s * kHidden)[frag] = v;
    }
  }
}

// ---- DSpark k=5 Input Prep --------------------------------------------------

__global__ void dspark_prep_inputs_kernel(
    const int* __restrict__ anchor_token_dev, int start_pos, int block_size,
    int noise_token_id, int* __restrict__ draft_ids,
    int64_t* __restrict__ positions, int* __restrict__ swa_indices,
    int* __restrict__ swa_k_out) {
  const int tid = threadIdx.x;
  if (tid < block_size) {
    draft_ids[tid] = (tid == 0) ? anchor_token_dev[0] : noise_token_id;
    positions[tid] = static_cast<int64_t>(start_pos + 1 + tid);
  }
  const int ctx_len = min(kSwaWindow, start_pos + 1);
  const int total_k = ctx_len + block_size;
  if (tid == 0 && swa_k_out) *swa_k_out = total_k;
  // Non-causal: every draft token attends to [0..ctx_len-1] + [128..128+block_size-1]
  for (int i = tid; i < block_size * total_k; i += blockDim.x) {
    const int col = i % total_k;
    swa_indices[i] = (col < ctx_len) ? col : (kSwaWindow + (col - ctx_len));
  }
}

// ---- Cross-Rank NVSwitch 64-bit Argmax Exchange -----------------------------

__device__ __forceinline__ uint64_t tp_exchange_max_key(
    uint64_t local_best, int slot_idx, const LamportRankMailbox& mbox) {
  if (mbox.tp_world <= 1) return local_best;
  // Per-slot epoch counter (8 independent uint32s) eliminates any race when
  // multiple token CTAs (t = 0..7) exchange argmax winners concurrently, and
  // ping-pong parity allows back-to-back exchanges (e.g. max-logit then sample).
  const uint32_t epoch = mbox.arg_epoch[slot_idx] + 1u;
  const uint32_t parity = epoch & 1u;
  const int slot_off = (static_cast<int>(parity) * 8 + slot_idx) * kMaxTpWorld;

  for (int r = 0; r < mbox.tp_world; ++r) {
    mbox.arg_keys[r][slot_off + mbox.tp_rank] = local_best;
    st_rel_sys_u32(&mbox.arg_tags[r][slot_off + mbox.tp_rank], epoch);
  }
  uint64_t best = local_best;
  for (int r = 0; r < mbox.tp_world; ++r) {
    if (r == mbox.tp_rank) continue;
    while (ld_acq_sys_u32(&mbox.arg_tags[mbox.tp_rank][slot_off + r]) < epoch) {
    }
    const uint64_t k = mbox.arg_keys[mbox.tp_rank][slot_off + r];
    if (k > best) best = k;
  }
  mbox.arg_epoch[slot_idx] = epoch;
  return best;
}

__device__ __forceinline__ int tp_exchange_winner(
    uint64_t local_best, int slot_idx, const LamportRankMailbox& mbox) {
  return decode_cand_id(tp_exchange_max_key(local_best, slot_idx, mbox));
}

// Deterministic cross-rank sum of two FP32 scalars packed into one uint64 slot.
__device__ __forceinline__ float2 tp_exchange_sum_f32_pair(
    float a, float b, int slot_idx, const LamportRankMailbox& mbox) {
  if (mbox.tp_world <= 1) return make_float2(a, b);
  const uint32_t epoch = mbox.arg_epoch[slot_idx] + 1u;
  const uint32_t parity = epoch & 1u;
  const int slot_off = (static_cast<int>(parity) * 8 + slot_idx) * kMaxTpWorld;
  const uint64_t packed =
      static_cast<uint64_t>(__float_as_uint(a)) |
      (static_cast<uint64_t>(__float_as_uint(b)) << 32);

  for (int r = 0; r < mbox.tp_world; ++r) {
    mbox.arg_keys[r][slot_off + mbox.tp_rank] = packed;
    st_rel_sys_u32(&mbox.arg_tags[r][slot_off + mbox.tp_rank], epoch);
  }
  float sum_a = 0.0f;
  float sum_b = 0.0f;
  for (int r = 0; r < mbox.tp_world; ++r) {
    if (r != mbox.tp_rank) {
      while (ld_acq_sys_u32(&mbox.arg_tags[mbox.tp_rank][slot_off + r]) <
             epoch) {
      }
    }
    const uint64_t v =
        (r == mbox.tp_rank) ? packed : mbox.arg_keys[mbox.tp_rank][slot_off + r];
    sum_a += __uint_as_float(static_cast<uint32_t>(v & 0xFFFFFFFFu));
    sum_b += __uint_as_float(static_cast<uint32_t>(v >> 32));
  }
  mbox.arg_epoch[slot_idx] = epoch;
  return make_float2(sum_a, sum_b);
}

// ---- DSpark Markov Single-Step Vocab-Sharded GEMV + Argmax/Gumbel -----------
//
// Grid: 256 CTAs (matches DsparkScratch::part_keys[256] contract, saturates all
// 78 H20 SMs at 3.3 CTAs/SM), Block: 256 threads (8 warps).
// Each warp processes 4 CONTIGUOUS vocab rows per loop iteration so
// base_row[v0..v0+3] is a single coalesced float4 load and HBM3 lines stay
// contiguous (256 dims = 32 lanes x 8 BF16 = 1 uint4/lane!).

constexpr int kMarkovBlocks = 256;

__global__ void __launch_bounds__(256, 4) dspark_markov_step_kernel(
    const float* __restrict__ base_logits_shard,
    const bf16* __restrict__ markov_embed,
    const bf16* __restrict__ markov_head_shard,
    int* __restrict__ draft_tokens, float* __restrict__ draft_logits_out,
    bf16* __restrict__ markov_embeds_out, int step_i, int vocab_start,
    int shard_vocab, float temperature, uint64_t seed, int step_pos,
    LamportRankMailbox mbox, uint64_t* __restrict__ part_keys,
    int* __restrict__ counter) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage markov_embed[prev] (256 BF16 = 512 B) into SMEM as FP32 (1024 B).
  __shared__ float sm_emb[kDsparkMarkovRank];
  __shared__ uint64_t sm_wbest[8];

  const int prev = draft_tokens[step_i];
  const bf16* emb_row =
      markov_embed + static_cast<size_t>(prev) * kDsparkMarkovRank;
  const bf16 eb = emb_row[tid];
  sm_emb[tid] = __bfloat162float(eb);
  if (blockIdx.x == 0 && markov_embeds_out != nullptr) {
    markov_embeds_out[static_cast<size_t>(step_i) * kDsparkMarkovRank + tid] =
        eb;
  }
  __syncthreads();

  // Load this lane's 8 elements of sm_emb[lane*8 .. lane*8+7] into registers ONCE!
  float e8[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) e8[j] = sm_emb[lane * 8 + j];

  const float* base_row =
      base_logits_shard + static_cast<size_t>(step_i) * shard_vocab;
  float* dlog_row =
      draft_logits_out
          ? (draft_logits_out + static_cast<size_t>(step_i) * shard_vocab)
          : nullptr;

  auto dot_row = [&](const uint4& wv) -> float {
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(wh[j]);
      dot = fmaf(f.x, e8[2 * j], fmaf(f.y, e8[2 * j + 1], dot));
    }
    return warp_sum_f32(dot);
  };

  uint64_t best_key = 0ull;
  const int total_warps = gridDim.x * 8;
  const int gwarp = blockIdx.x * 8 + warp;
  const bool greedy = (temperature <= 0.0f);
  const float inv_temp = greedy ? 1.0f : (1.0f / fmaxf(temperature, 1e-5f));

  auto consider = [&](int v, float base_v, float dot) {
    const float logit = base_v + dot;
    if (dlog_row != nullptr) dlog_row[v] = logit;
    const int gid = vocab_start + v;
    const float score =
        greedy ? logit
               : (logit * inv_temp + gumbel_noise(seed, step_pos + step_i, gid));
    const uint64_t key = encode_cand_key(score, gid);
    if (key > best_key) best_key = key;
  };

  const int stride4 = total_warps * 4;
  for (int v0 = gwarp * 4; v0 < shard_vocab; v0 += stride4) {
    if (v0 + 3 < shard_vocab) {
      const uint4 w0 = ldg_stream_u4(
          reinterpret_cast<const uint4*>(
              markov_head_shard + static_cast<size_t>(v0 + 0) * kDsparkMarkovRank) +
          lane);
      const uint4 w1 = ldg_stream_u4(
          reinterpret_cast<const uint4*>(
              markov_head_shard + static_cast<size_t>(v0 + 1) * kDsparkMarkovRank) +
          lane);
      const uint4 w2 = ldg_stream_u4(
          reinterpret_cast<const uint4*>(
              markov_head_shard + static_cast<size_t>(v0 + 2) * kDsparkMarkovRank) +
          lane);
      const uint4 w3 = ldg_stream_u4(
          reinterpret_cast<const uint4*>(
              markov_head_shard + static_cast<size_t>(v0 + 3) * kDsparkMarkovRank) +
          lane);
      float4 bv{};
      if (lane == 0) {
        if ((reinterpret_cast<uintptr_t>(base_row + v0) & 15u) == 0u) {
          bv = *reinterpret_cast<const float4*>(base_row + v0);
        } else {
          bv = make_float4(base_row[v0], base_row[v0 + 1], base_row[v0 + 2],
                           base_row[v0 + 3]);
        }
      }
      const float d0 = dot_row(w0);
      const float d1 = dot_row(w1);
      const float d2 = dot_row(w2);
      const float d3 = dot_row(w3);
      if (lane == 0) {
        consider(v0 + 0, bv.x, d0);
        consider(v0 + 1, bv.y, d1);
        consider(v0 + 2, bv.z, d2);
        consider(v0 + 3, bv.w, d3);
      }
    } else {
      for (int u = 0; u < 4; ++u) {
        const int v = v0 + u;
        if (v < shard_vocab) {
          const uint4 wv = ldg_stream_u4(
              reinterpret_cast<const uint4*>(
                  markov_head_shard + static_cast<size_t>(v) * kDsparkMarkovRank) +
              lane);
          const float bv = (lane == 0) ? base_row[v] : 0.0f;
          const float d = dot_row(wv);
          if (lane == 0) consider(v, bv, d);
        }
      }
    }
  }

  if (lane == 0) sm_wbest[warp] = best_key;
  __syncthreads();

  if (warp == 0) {
    uint64_t k = (lane < 8) ? sm_wbest[lane] : 0ull;
    k = warp_max_u64(k);
    if (lane == 0) part_keys[blockIdx.x] = k;
  }

  if (!arrive_last_cta(counter, gridDim.x)) return;

  // Last CTA reduces part_keys[0..gridDim.x-1] and exchanges across TP4!
  if (warp == 0) {
    uint64_t k = 0ull;
    for (int i = lane; i < gridDim.x; i += 32) {
      const uint64_t pk = part_keys[i];
      if (pk > k) k = pk;
    }
    k = warp_max_u64(k);
    if (lane == 0) {
      draft_tokens[step_i + 1] = tp_exchange_winner(k, step_i, mbox);
    }
  }
}

// ---- DSpark Confidence Head ([5120 + 256] -> 1 FP32) ------------------------

template <typename WeightT>
__global__ void dspark_confidence_kernel(const bf16* __restrict__ x_prenorm,
                                         const bf16* __restrict__ markov_embeds,
                                         const WeightT* __restrict__ proj_w,
                                         float* __restrict__ confidence_out,
                                         int block_size) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= block_size) return;

  auto w2f = [](WeightT v) -> float {
    if constexpr (std::is_same_v<WeightT, float>) return v;
    else return __bfloat162float(v);
  };

  float acc = 0.0f;
  const bf16* xr = x_prenorm + static_cast<size_t>(t) * kHidden;
  const bf16* mr = markov_embeds + static_cast<size_t>(t) * kDsparkMarkovRank;
  for (int i = tid; i < kHidden; i += blockDim.x) {
    acc = fmaf(__bfloat162float(xr[i]), w2f(__ldg(proj_w + i)), acc);
  }
  for (int i = tid; i < kDsparkMarkovRank; i += blockDim.x) {
    acc = fmaf(__bfloat162float(mr[i]), w2f(__ldg(proj_w + kHidden + i)), acc);
  }
  __shared__ float sm_w[8];
  acc = warp_sum_f32(acc);
  if (lane == 0) sm_w[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? sm_w[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0) confidence_out[t] = s;
  }
}

// ---- Target LM-Head TP4 Vocab-Sharded Argmax / Gumbel-Max -------------------

__global__ void tp_sample_logits_kernel(
    const float* __restrict__ logits_shard, int* __restrict__ sampled_out,
    int m, int vocab_start, int shard_vocab, float temperature, float min_p,
    uint64_t seed, int step_pos, LamportRankMailbox mbox) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits_shard + static_cast<size_t>(t) * shard_vocab;
  const bool greedy = (temperature <= 0.0f);
  const float inv_temp = greedy ? 1.0f : (1.0f / fmaxf(temperature, 1e-5f));
  const bool use_min_p = (!greedy && min_p > 0.0f && min_p < 1.0f);

  __shared__ uint64_t sm_w[8];
  __shared__ float sm_cutoff;

  // Pass 1 (stochastic min-p only): find exact cross-rank global max logit and
  // set logit cutoff = global_max + log(min_p) so 129K vocab tail noise cannot
  // win Gumbel-max draws and corrupt JSON/DSML/UTF-8 tokens.
  if (use_min_p) {
    uint64_t local_max_k = 0ull;
    for (int v = tid; v < shard_vocab; v += blockDim.x) {
      const uint64_t k = encode_cand_key(row[v], 0);
      if (k > local_max_k) local_max_k = k;
    }
    local_max_k = warp_max_u64(local_max_k);
    if (lane == 0) sm_w[warp] = local_max_k;
    __syncthreads();
    if (warp == 0) {
      uint64_t k = (lane < 8) ? sm_w[lane] : 0ull;
      k = warp_max_u64(k);
      if (lane == 0) {
        const uint64_t global_max_k = tp_exchange_max_key(k, t, mbox);
        const float global_max = decode_cand_score(global_max_k);
        // Scale margin by temperature so min_p retains exact relative-probability
        // meaning p(v) >= min_p * p_max under softmax(logit / temperature).
        sm_cutoff = global_max + temperature * logf(min_p);
      }
    }
    __syncthreads();
  }

  const float cutoff = use_min_p ? sm_cutoff : -FLT_MAX;
  uint64_t best = 0ull;
  for (int v = tid; v < shard_vocab; v += blockDim.x) {
    const float logit = row[v];
    if (use_min_p && logit < cutoff) continue;
    const int gid = vocab_start + v;
    const float sc =
        greedy ? logit : (logit * inv_temp + gumbel_noise(seed, step_pos + t, gid));
    const uint64_t k = encode_cand_key(sc, gid);
    if (k > best) best = k;
  }
  best = warp_max_u64(best);
  if (lane == 0) sm_w[warp] = best;
  __syncthreads();
  if (warp == 0) {
    uint64_t k = (lane < 8) ? sm_w[lane] : 0ull;
    k = warp_max_u64(k);
    if (lane == 0) {
      sampled_out[t] = tp_exchange_winner(k, t, mbox);
    }
  }
}

// ---- Speculative Verification (Greedy & Lossless Stochastic) ----------------

__global__ void spec_verify_greedy_kernel(const int* __restrict__ draft_tokens,
                                          const int* __restrict__ target_tokens,
                                          int k, int* __restrict__ accepted_out,
                                          int* __restrict__ num_accepted_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int acc = 0;
  for (int i = 0; i < k; ++i) {
    const int d_tok = draft_tokens[i + 1];
    const int t_tok = target_tokens[i];
    if (d_tok == t_tok) {
      accepted_out[i] = d_tok;
      ++acc;
    } else {
      accepted_out[i] = t_tok;
      *num_accepted_out = acc;
      return;
    }
  }
  // All k draft tokens accepted -> emit bonus (k+1)-th token from target[k]!
  accepted_out[k] = target_tokens[k];
  *num_accepted_out = k;
}

// Single-CTA lossless Leviathan/Chen stochastic rejection sampling over full
// vocab (256 threads).
__global__ void spec_verify_stochastic_kernel(
    const int* __restrict__ draft_tokens,
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits, int k, int vocab_size,
    float temperature, uint64_t seed, int step_pos,
    int* __restrict__ accepted_out, int* __restrict__ num_accepted_out) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);

  __shared__ float sm_red[8];
  __shared__ int sm_stop;
  __shared__ uint64_t sm_best_w[8];

  auto block_max = [&](float x) -> float {
    x = warp_max_f32(x);
    if (lane == 0) sm_red[warp] = x;
    __syncthreads();
    float r = sm_red[0];
    for (int w = 1; w < 8; ++w) r = fmaxf(r, sm_red[w]);
    __syncthreads();
    return r;
  };
  auto block_sum = [&](float x) -> float {
    x = warp_sum_f32(x);
    if (lane == 0) sm_red[warp] = x;
    __syncthreads();
    float r = 0.0f;
    for (int w = 0; w < 8; ++w) r += sm_red[w];
    __syncthreads();
    return r;
  };

  if (tid == 0) sm_stop = 0;
  __syncthreads();

  for (int i = 0; i < k; ++i) {
    const float* t_row = target_logits + static_cast<size_t>(i) * vocab_size;
    const float* d_row = draft_logits + static_cast<size_t>(i) * vocab_size;
    float tmax = -FLT_MAX, dmax = -FLT_MAX;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
      tmax = fmaxf(tmax, t_row[v] * inv_t);
      dmax = fmaxf(dmax, d_row[v] * inv_t);
    }
    tmax = block_max(tmax);
    dmax = block_max(dmax);

    float tsum = 0.0f, dsum = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
      tsum += expf(t_row[v] * inv_t - tmax);
      dsum += expf(d_row[v] * inv_t - dmax);
    }
    tsum = block_sum(tsum);
    dsum = block_sum(dsum);

    const int d_tok = draft_tokens[i + 1];
    if (tid == 0) {
      const float pt = expf(t_row[d_tok] * inv_t - tmax) / tsum;
      const float pd = expf(d_row[d_tok] * inv_t - dmax) / dsum;
      const float ratio = (pd > 0.0f) ? fminf(1.0f, pt / pd) : 1.0f;
      const float u = uniform_01_keyed(seed ^ 0x55AA55AA55AA55AAull,
                                       step_pos + i, d_tok);
      if (u <= ratio) {
        accepted_out[i] = d_tok;
        sm_stop = 0;
      } else {
        sm_stop = 1;
        *num_accepted_out = i;
      }
    }
    __syncthreads();

    if (sm_stop) {
      // Sample residual distribution norm(max(0, pt - pd)) via Gumbel-max on log(res).
      uint64_t best = 0ull;
      for (int v = tid; v < vocab_size; v += blockDim.x) {
        const float pt = expf(t_row[v] * inv_t - tmax) / tsum;
        const float pd = expf(d_row[v] * inv_t - dmax) / dsum;
        const float diff = pt - pd;
        if (diff > 0.0f) {
          const float sc =
              logf(diff) + gumbel_noise(seed ^ 0xA5A5A5A5ull, step_pos + i, v);
          const uint64_t key = encode_cand_key(sc, v);
          if (key > best) best = key;
        }
      }
      best = warp_max_u64(best);
      if (lane == 0) sm_best_w[warp] = best;
      __syncthreads();
      if (warp == 0) {
        uint64_t bk = (lane < 8) ? sm_best_w[lane] : 0ull;
        bk = warp_max_u64(bk);
        if (lane == 0) accepted_out[i] = decode_cand_id(bk);
      }
      return;
    }
  }

  // All k accepted -> sample bonus token from target_logits[k]
  const float* b_row = target_logits + static_cast<size_t>(k) * vocab_size;
  uint64_t best = 0ull;
  for (int v = tid; v < vocab_size; v += blockDim.x) {
    const float sc =
        b_row[v] * inv_t + gumbel_noise(seed ^ 0xCAFEBABEull, step_pos + k, v);
    const uint64_t key = encode_cand_key(sc, v);
    if (key > best) best = key;
  }
  best = warp_max_u64(best);
  if (lane == 0) sm_best_w[warp] = best;
  __syncthreads();
  if (warp == 0) {
    uint64_t bk = (lane < 8) ? sm_best_w[lane] : 0ull;
    bk = warp_max_u64(bk);
    if (lane == 0) {
      accepted_out[k] = decode_cand_id(bk);
      *num_accepted_out = k;
    }
  }
}

}  // namespace

// ---- Host Launchers ---------------------------------------------------------

void launch_dsv41_capture_hc_mean(const bf16* h, bf16* main_hidden,
                                  int slot_idx, int m, cudaStream_t stream) {
  if (m <= 0) return;
  capture_hc_mean_kernel<<<m, 320, 0, stream>>>(h, main_hidden, slot_idx, m);
}

void launch_dsv41_embed_expand_hc(const int* token_ids, const bf16* embed_w,
                                  bf16* h_out, float* pre_mix_out, int m,
                                  int vocab_start, int vocab_shard,
                                  cudaStream_t stream) {
  if (m <= 0) return;
  embed_expand_hc_kernel<<<m, 320, 0, stream>>>(
      token_ids, embed_w, h_out, pre_mix_out, m, vocab_start, vocab_shard);
}

void launch_dsv41_dspark_prep_inputs(const int* anchor_token_dev, int start_pos,
                                     int block_size, int noise_token_id,
                                     int* draft_ids_out, int64_t* positions_out,
                                     int* swa_indices_out, int* swa_k_out,
                                     cudaStream_t stream) {
  dspark_prep_inputs_kernel<<<1, 256, 0, stream>>>(
      anchor_token_dev, start_pos, block_size, noise_token_id, draft_ids_out,
      positions_out, swa_indices_out, swa_k_out);
}

__global__ void copy_anchor_token_kernel(const int* __restrict__ anchor,
                                         int* __restrict__ draft_tokens) {
  if (threadIdx.x == 0) draft_tokens[0] = anchor[0];
}

void launch_dsv41_dspark_markov_5step(
    const float* base_logits_shard, const bf16* markov_embed,
    const bf16* markov_head_shard, const int* anchor_token_dev,
    int* draft_tokens_out, float* draft_logits_out, bf16* markov_embeds_out,
    int block_size, int vocab_start, int shard_vocab, float temperature,
    uint64_t seed, int step_pos, const LamportRankMailbox& mbox,
    DsparkScratch scratch, cudaStream_t stream) {
  if (block_size <= 0) return;
  copy_anchor_token_kernel<<<1, 1, 0, stream>>>(anchor_token_dev,
                                                draft_tokens_out);
  for (int i = 0; i < block_size; ++i) {
    dspark_markov_step_kernel<<<kMarkovBlocks, 256, 0, stream>>>(
        base_logits_shard, markov_embed, markov_head_shard, draft_tokens_out,
        draft_logits_out, markov_embeds_out, i, vocab_start, shard_vocab,
        temperature, seed, step_pos, mbox, scratch.part_keys,
        scratch.counter + i);
  }
}

void launch_dsv41_dspark_confidence(const bf16* x_prenorm,
                                    const bf16* markov_embeds,
                                    const bf16* proj_w, float* confidence_out,
                                    int block_size, cudaStream_t stream) {
  if (block_size <= 0) return;
  dspark_confidence_kernel<bf16><<<block_size, 256, 0, stream>>>(
      x_prenorm, markov_embeds, proj_w, confidence_out, block_size);
}

void launch_dsv41_dspark_confidence_f32(const bf16* x_prenorm,
                                        const bf16* markov_embeds,
                                        const float* proj_w_f32,
                                        float* confidence_out, int block_size,
                                        cudaStream_t stream) {
  if (block_size <= 0) return;
  dspark_confidence_kernel<float><<<block_size, 256, 0, stream>>>(
      x_prenorm, markov_embeds, proj_w_f32, confidence_out, block_size);
}

void launch_dsv41_tp_sample_logits(const float* logits_shard,
                                   int* sampled_tokens_out, int m,
                                   int vocab_start, int shard_vocab,
                                   float temperature, float min_p,
                                   uint64_t seed, int step_pos,
                                   const LamportRankMailbox& mbox,
                                   DsparkScratch scratch, cudaStream_t stream) {
  if (m <= 0) return;
  (void)scratch;
  tp_sample_logits_kernel<<<m, 256, 0, stream>>>(
      logits_shard, sampled_tokens_out, m, vocab_start, shard_vocab,
      temperature, min_p, seed, step_pos, mbox);
}

void launch_dsv41_spec_verify_greedy(const int* draft_tokens,
                                     const int* target_tokens, int k,
                                     int* accepted_out, int* num_accepted_out,
                                     cudaStream_t stream) {
  spec_verify_greedy_kernel<<<1, 1, 0, stream>>>(
      draft_tokens, target_tokens, k, accepted_out, num_accepted_out);
}

// Wave 171: TP-vocab-sharded lossless Leviathan/Chen stochastic speculative
// verification (TP=1/2/4 bitwise-identical, exact target min_p support, zero
// full-vocab AllGather — exchanges only 2-4 uint64 scalars over NVSwitch!).
__global__ void tp_spec_verify_stochastic_kernel(
    const int* __restrict__ draft_tokens,
    const float* __restrict__ target_logits_shard,
    const float* __restrict__ draft_logits_shard, int k, int vocab_start,
    int shard_vocab, float temperature, float min_p, uint64_t seed,
    int step_pos, LamportRankMailbox mbox, int* __restrict__ accepted_out,
    int* __restrict__ num_accepted_out) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float safe_temp = fmaxf(temperature, 1e-4f);
  const float inv_t = 1.0f / safe_temp;
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);

  __shared__ float sm_red[8];
  __shared__ uint64_t sm_best_w[8];
  __shared__ float sm_tmax_glob;
  __shared__ float sm_dmax_glob;
  __shared__ float sm_tsum;
  __shared__ float sm_dsum;
  __shared__ int sm_stop;

  auto block_max = [&](float x) -> float {
    x = warp_max_f32(x);
    if (lane == 0) sm_red[warp] = x;
    __syncthreads();
    float r = sm_red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) r = fmaxf(r, sm_red[w]);
    __syncthreads();
    return r;
  };
  auto block_sum = [&](float x) -> float {
    x = warp_sum_f32(x);
    if (lane == 0) sm_red[warp] = x;
    __syncthreads();
    float r = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) r += sm_red[w];
    __syncthreads();
    return r;
  };
  auto block_max_u64 = [&](uint64_t x) -> uint64_t {
    x = warp_max_u64(x);
    if (lane == 0) sm_best_w[warp] = x;
    __syncthreads();
    uint64_t r = 0ull;
    if (warp == 0) {
      uint64_t v = (lane < 8) ? sm_best_w[lane] : 0ull;
      v = warp_max_u64(v);
      if (lane == 0) sm_best_w[0] = v;
    }
    __syncthreads();
    r = sm_best_w[0];
    __syncthreads();
    return r;
  };

  if (tid == 0) sm_stop = 0;
  __syncthreads();

  for (int i = 0; i < k; ++i) {
    const float* t_row =
        target_logits_shard + static_cast<size_t>(i) * shard_vocab;
    const float* d_row =
        draft_logits_shard + static_cast<size_t>(i) * shard_vocab;

    float tmax_loc = -FLT_MAX;
    float dmax_loc = -FLT_MAX;
    for (int v = tid; v < shard_vocab; v += blockDim.x) {
      tmax_loc = fmaxf(tmax_loc, t_row[v]);
      dmax_loc = fmaxf(dmax_loc, d_row[v]);
    }
    tmax_loc = block_max(tmax_loc);
    dmax_loc = block_max(dmax_loc);

    if (tid == 0) {
      sm_tmax_glob = decode_cand_score(
          tp_exchange_max_key(encode_cand_key(tmax_loc, 0), 0, mbox));
      sm_dmax_glob = decode_cand_score(
          tp_exchange_max_key(encode_cand_key(dmax_loc, 0), 0, mbox));
    }
    __syncthreads();

    const float tmax_g = sm_tmax_glob;
    const float dmax_g = sm_dmax_glob;
    const float t_cutoff =
        use_min_p ? (tmax_g + safe_temp * logf(min_p)) : -FLT_MAX;
    const float tmax_s = tmax_g * inv_t;
    const float dmax_s = dmax_g * inv_t;

    float tsum_loc = 0.0f;
    float dsum_loc = 0.0f;
    for (int v = tid; v < shard_vocab; v += blockDim.x) {
      const float tv = t_row[v];
      if (!use_min_p || tv >= t_cutoff) {
        tsum_loc += expf(tv * inv_t - tmax_s);
      }
      dsum_loc += expf(d_row[v] * inv_t - dmax_s);
    }
    tsum_loc = block_sum(tsum_loc);
    dsum_loc = block_sum(dsum_loc);

    const int d_tok = draft_tokens[i + 1];
    if (tid == 0) {
      const float2 sums = tp_exchange_sum_f32_pair(tsum_loc, dsum_loc, 0, mbox);
      sm_tsum = sums.x;
      sm_dsum = sums.y;

      const int lv = d_tok - vocab_start;
      const bool own = (lv >= 0 && lv < shard_vocab);
      const float pt_num_loc =
          (own && (!use_min_p || t_row[lv] >= t_cutoff))
              ? expf(t_row[lv] * inv_t - tmax_s)
              : 0.0f;
      const float pd_num_loc =
          own ? expf(d_row[lv] * inv_t - dmax_s) : 0.0f;
      const float2 nums =
          tp_exchange_sum_f32_pair(pt_num_loc, pd_num_loc, 0, mbox);

      const float pt_d = (sums.x > 0.0f) ? (nums.x / sums.x) : 0.0f;
      const float pd_d = (sums.y > 0.0f) ? (nums.y / sums.y) : 0.0f;
      const float ratio =
          (pd_d > 0.0f) ? fminf(1.0f, pt_d / pd_d) : ((pt_d > 0.0f) ? 1.0f : 0.0f);
      const float u = uniform_01_keyed(seed ^ 0x55AA55AA55AA55AAull,
                                       step_pos + i, d_tok);
      if (u <= ratio) {
        accepted_out[i] = d_tok;
        sm_stop = 0;
      } else {
        sm_stop = 1;
        *num_accepted_out = i;
      }
    }
    __syncthreads();

    if (sm_stop) {
      const float inv_tsum = (sm_tsum > 0.0f) ? (1.0f / sm_tsum) : 0.0f;
      const float inv_dsum = (sm_dsum > 0.0f) ? (1.0f / sm_dsum) : 0.0f;
      uint64_t best_res = 0ull;
      uint64_t best_fb = 0ull;
      for (int v = tid; v < shard_vocab; v += blockDim.x) {
        const float tv = t_row[v];
        if (use_min_p && tv < t_cutoff) continue;
        const int gid = vocab_start + v;
        const float pt = expf(tv * inv_t - tmax_s) * inv_tsum;
        const float pd = expf(d_row[v] * inv_t - dmax_s) * inv_dsum;
        const float diff = pt - pd;
        if (diff > 0.0f) {
          const float sc =
              logf(diff) + gumbel_noise(seed ^ 0xA5A5A5A5ull, step_pos + i, gid);
          const uint64_t key = encode_cand_key(sc, gid);
          if (key > best_res) best_res = key;
        }
        const float fb_sc =
            tv * inv_t + gumbel_noise(seed ^ 0xA5A5A5A5ull, step_pos + i, gid);
        const uint64_t fb_key = encode_cand_key(fb_sc, gid);
        if (fb_key > best_fb) best_fb = fb_key;
      }
      best_res = block_max_u64(best_res);
      best_fb = block_max_u64(best_fb);
      if (tid == 0) {
        const uint64_t g_res = tp_exchange_max_key(best_res, 0, mbox);
        const uint64_t g_fb = tp_exchange_max_key(best_fb, 0, mbox);
        accepted_out[i] = decode_cand_id(g_res != 0ull ? g_res : g_fb);
      }
      return;
    }
  }

  // All k draft tokens accepted -> sample bonus token from target_logits[k]
  const float* b_row =
      target_logits_shard + static_cast<size_t>(k) * shard_vocab;
  float bmax_loc = -FLT_MAX;
  for (int v = tid; v < shard_vocab; v += blockDim.x) {
    bmax_loc = fmaxf(bmax_loc, b_row[v]);
  }
  bmax_loc = block_max(bmax_loc);
  if (tid == 0) {
    sm_tmax_glob = decode_cand_score(
        tp_exchange_max_key(encode_cand_key(bmax_loc, 0), 0, mbox));
  }
  __syncthreads();
  const float b_cutoff =
      use_min_p ? (sm_tmax_glob + safe_temp * logf(min_p)) : -FLT_MAX;

  uint64_t best = 0ull;
  for (int v = tid; v < shard_vocab; v += blockDim.x) {
    const float bv = b_row[v];
    if (use_min_p && bv < b_cutoff) continue;
    const int gid = vocab_start + v;
    const float sc =
        bv * inv_t + gumbel_noise(seed ^ 0xCAFEBABEull, step_pos + k, gid);
    const uint64_t key = encode_cand_key(sc, gid);
    if (key > best) best = key;
  }
  best = block_max_u64(best);
  if (tid == 0) {
    accepted_out[k] = tp_exchange_winner(best, 0, mbox);
    *num_accepted_out = k;
  }
}

void launch_dsv41_spec_verify_stochastic(
    const int* draft_tokens, const float* target_logits,
    const float* draft_logits, int k, int vocab_size, float temperature,
    uint64_t seed, int step_pos, int* accepted_out, int* num_accepted_out,
    cudaStream_t stream) {
  spec_verify_stochastic_kernel<<<1, 256, 0, stream>>>(
      draft_tokens, target_logits, draft_logits, k, vocab_size, temperature,
      seed, step_pos, accepted_out, num_accepted_out);
}

void launch_dsv41_tp_spec_verify_stochastic(
    const int* draft_tokens, const float* target_logits_shard,
    const float* draft_logits_shard, int k, int vocab_start, int shard_vocab,
    float temperature, float min_p, uint64_t seed, int step_pos,
    const LamportRankMailbox& mbox, int* accepted_out, int* num_accepted_out,
    cudaStream_t stream) {
  tp_spec_verify_stochastic_kernel<<<1, 256, 0, stream>>>(
      draft_tokens, target_logits_shard, draft_logits_shard, k, vocab_start,
      shard_vocab, temperature, min_p, seed, step_pos, mbox, accepted_out,
      num_accepted_out);
}

}  // namespace umminfer::dsv41::kernels
