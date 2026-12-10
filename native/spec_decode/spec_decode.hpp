// SPDX-License-Identifier: Apache-2.0
//
// spec_decode.hpp — pure C++20 ABI and deterministic CPU reference for the
// universal DFlash / DFlash2 / DSpark / MTP speculative-decoding library.
//
// This header contains NO CUDA dependency. The scalar RNG, transcendental
// helpers and reduction trees are shared verbatim by the host reference and by
// the CUDA kernels (see dflash_kernels.cuh). Keeping one operation order is
// what makes GPU-vs-CPU output bitwise identical.
//
// Algorithm sources (clean-room port of the device-side contracts):
//   * DFlash2 sequential Top-K candidate walk + realized-logits cache.
//   * Leviathan/Chen rejection sampling with stable residual resampling.
//   * Device-owned commit / ring / stop / lease state machine.
//
// All arithmetic is float32. Host builds compile with -ffp-contract=off and
// CUDA device builds with --fmad=false so a shared expression rounds to the
// same bits on the CPU and on SM90.

#ifndef UMM_SPEC_DECODE_HPP
#define UMM_SPEC_DECODE_HPP

#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdio>

#if defined(__CUDACC__)
#define UMM_SPEC_HD __host__ __device__
#else
#define UMM_SPEC_HD
#endif

namespace umm::spec {

// ---------------------------------------------------------------------------
// Constants and enumerations
// ---------------------------------------------------------------------------

// Invalid KV-slot sentinel. Rows carrying this id write no KV.
inline constexpr int32_t kPadSlotId = -1;

// Hard bounds for the sequential Top-K walk. K <= 64 is the DFlash2 contract.
inline constexpr int kMaxTopK = 64;
inline constexpr int kMaxSteps = 64;

// Deterministic reduction width. The CPU reference simulates exactly these
// lanes and the same pairwise tree, so the final float bits agree with a block
// reduction on the device.
inline constexpr int kReduceLanes = 128;

// Smallest positive fp32 value emitted by the retained Philox draw, matching
// the reference floor constant.
inline constexpr float kRandMin = 4.6566127342e-10f;

// Draft Gumbel stream salt; keeps draft noise disjoint from target noise.
inline constexpr int64_t kDraftNoiseSalt = int64_t(1) << 30;

enum class SpecMethod : int {
  kDFlash = 0,
  kDFlash2 = 1,
  kDSparkMarkov = 2,
  kMtp = 3,
};

// Per-step configuration. Every field is plain data so the struct is a stable
// cross-boundary ABI.
struct SpecStepConfig {
  int num_steps = 8;          // K draft tokens verified per round
  int top_k = 8;              // candidate width of the DFlash2 walk (<= 64)
  int vocab_size = 32000;     // V
  int ctx_capacity = 4096;    // max context rows addressable per request
  int ring_capacity = 4096;   // token history ring length per request
  int32_t mask_token_id = 0;  // MASK token used in the packed draft block
  int32_t stop_token_id = -1;  // EOS id; < 0 disables stop detection
  int32_t max_tokens = 1 << 30; // absolute cursor at which to stop
  bool sample_from_anchor = false; // DSpark: sample every query position
  bool has_draft_logits = true;    // false => one-hot draft distribution
  bool use_fp64_gumbel = false;    // reserved; the parity path is fp32
  uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

// Per-request device-owned state. Every field lives in device memory and is
// updated only by the kernels; the host never reads it mid-graph for control.
struct DeviceSpecState {
  int64_t cur_pos = 0;         // next token position / committed length
  int64_t ctx_len = 0;        // valid context rows after commit
  int64_t num_accepted = 0;   // cumulative accepted draft tokens
  int64_t num_rejected = 0;   // cumulative rejected draft tokens
  int32_t bonus_token = 0;    // last committed token; next pack anchor
  int32_t stop_hit = 0;       // 1 once EOS / max-length reached
  int32_t lease_remaining = 0; // rounds left in the scheduler lease
  uint32_t epoch = 0;         // commit count; seeds the next device epoch
};

// Cumulative acceptance counters for telemetry.
struct SpecAcceptanceStats {
  int64_t rounds = 0;
  int64_t proposed = 0;
  int64_t accepted = 0;
  int64_t rejected = 0;
  int64_t emitted = 0;
  float acceptance_rate = 0.0f;
};

// Flat pointer bundle. The same POD is used by the host reference (host
// addresses) and by the CUDA launchers (device addresses). Layout is row-major
// and contiguous; dimensions come from SpecShape.
struct SpecShape {
  int num_reqs = 1;
  int num_steps = 8;
  int top_k = 8;
  int vocab = 256;
  int ctx_cap = 4096;
  int ring_cap = 4096;
};

struct SpecPtrs {
  // prepare_inputs
  const int32_t* in_ctx_slots = nullptr; // [R, ctx_cap]
  int32_t* out_ctx_slots = nullptr;      // [R, ctx_cap]
  int32_t* suffix_rejected = nullptr;     // [R] rejected suffix rows (reject->prepare)
  const int32_t* bonus = nullptr;         // [R]
  const int32_t* anchor = nullptr;       // [R] (anchor mode; may equal bonus)
  int32_t* query_ids = nullptr;           // [R, K]
  int64_t* query_pos = nullptr;           // [R, K]
  int32_t* query_slots = nullptr;        // [R, K]
  int64_t* sample_pos = nullptr;          // [R, K] predicted position P
  int32_t* sample_mapping = nullptr;     // [R, K] request-state index

  // dflash2_candidate_walk
  const float* walk_scores = nullptr;    // [R, K, K, K] transition scores
  const int32_t* cand_ids = nullptr;     // [R, K, K] candidate token ids
  float* realized_scores = nullptr;      // [R, K, K] chosen-path scores
  int32_t* draft_tokens = nullptr;       // [R, K]
  float* draft_logits = nullptr;         // [R, K, V] sparse cached logits
  int32_t* cached_cand = nullptr;        // [R, K, K] cache bookkeeping

  // rejection_sample
  const float* target_logits = nullptr;  // [R, K+1, V] raw logits
  const int32_t* draft_tokens_r = nullptr; // [R, K] (alias draft_tokens)
  int64_t* row_pos = nullptr;            // [R, K+1] positions (prepare out)
  int32_t* emitted = nullptr;           // [R, K+1]
  int32_t* emitted_count = nullptr;     // [R]
  int32_t* accepted_drafts = nullptr;   // [R]
  int32_t* rejected_step = nullptr;     // [R] first reject index, K if none

  // post_update_and_commit
  int32_t* history = nullptr;           // [R, ring_cap]
  DeviceSpecState* state = nullptr;     // [R]
  SpecAcceptanceStats* stats = nullptr; // [R]

  // sampling state
  const float* temperature = nullptr;   // [R]
  const uint64_t* seeds = nullptr;      // [R]
};

// ---------------------------------------------------------------------------
// Bit helpers and deterministic scalar math (shared host/device)
// ---------------------------------------------------------------------------

UMM_SPEC_HD inline uint32_t spec_f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

UMM_SPEC_HD inline float spec_u2f(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Convert a full uint32 to a correctly rounded uniform in (0,1] using two
// exact 16-bit halves. Same expression as the reference uniform conversion.
UMM_SPEC_HD inline float spec_u32_to_uniform32(uint32_t r) {
  int32_t hi16 = static_cast<int32_t>(r >> 16);
  int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
  return static_cast<float>(hi16) * 1.52587890625e-05f +
         (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

// Deterministic float exp. Self-contained polynomial so host and device emit
// the same bits (no libm divergence, FMA contraction disabled at build).
UMM_SPEC_HD inline float spec_expf(float x) {
  if (x < -87.3365447f) x = -87.3365447f;
  if (x > 88.7228391f) x = 88.7228391f;
  const float log2e = 1.4426950408889634f;
  const float ln2 = 0.6931471805599453f;
  float t = x * log2e;
  float nf = floorf(t + 0.5f);
  int n = static_cast<int>(nf);
  float r = x - nf * ln2;
  float p = 1.0f / 5040.0f;
  p = 1.0f / 720.0f + r * p;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 0.5f + r * p;
  p = 1.0f + r * p;
  uint32_t bits = static_cast<uint32_t>(n + 127) << 23;
  return p * spec_u2f(bits);
}

// Deterministic float log for positive x (see spec_expf note).
UMM_SPEC_HD inline float spec_logf(float x) {
  if (!(x > 0.0f)) {
    if (x == 0.0f) return -INFINITY;
    return NAN;
  }
  uint32_t b = spec_f2u(x);
  int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
  uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;
  float m = spec_u2f(mb); // m in [1,2)
  float u = (m - 1.0f) / (m + 1.0f);
  float u2 = u * u;
  float term = u;
  float s = u;
  // Reciprocal constants as multiplies keep the serial chain off the division
  // unit. The exact same expression is compiled on host and device.
  term = term * u2;
  s = s + term * 0.3333333432674408f; // 1/3
  term = term * u2;
  s = s + term * 0.20000000298023224f; // 1/5
  term = term * u2;
  s = s + term * 0.1428571492433548f; // 1/7
  term = term * u2;
  s = s + term * 0.1111111119389534f; // 1/9
  term = term * u2;
  s = s + term * 0.09090909361839294f; // 1/11
  term = term * u2;
  s = s + term * 0.07692307978868484f; // 1/13
  float lm = 2.0f * s;
  return static_cast<float>(e) * 0.6931471805599453f + lm;
}

// log(1 + x), accurate for small |x| via the Taylor series and a direct
// spec_logf otherwise. Shared host/device.
UMM_SPEC_HD inline float spec_log1pf(float x) {
  if (x == 0.0f) return 0.0f;
  float ax = x < 0.0f ? -x : x;
  if (ax < 0.25f) {
    // log1p(x) = x - x^2/2 + x^3/3 - ... using reciprocal multiplies.
    const float kInv[13] = {
        0.0f, 1.0f, 0.5f, 0.33333334f, 0.25f, 0.2f, 0.16666667f,
        0.14285715f, 0.125f, 0.11111111f, 0.1f, 0.09090909f, 0.08333333f};
    float term = x;
    float sum = x;
    for (int k = 2; k <= 12; ++k) {
      term = term * x;
      float add = term * kInv[k];
      if ((k & 1) == 0) sum = sum - add;
      else sum = sum + add;
    }
    return sum;
  }
  return spec_logf(1.0f + x);
}

// ---------------------------------------------------------------------------
// Philox4x32-10 (counter-mode PRF). Pure integer math => identical host/device.
// ---------------------------------------------------------------------------

struct Philox4 {
  uint32_t w[4];
};

UMM_SPEC_HD inline uint32_t philox_mul_lo(uint32_t a, uint32_t b,
                                         uint32_t& hi) {
  uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
  hi = static_cast<uint32_t>(p >> 32);
  return static_cast<uint32_t>(p);
}

UMM_SPEC_HD inline void philox_round(uint32_t ctr[4], uint32_t key[2]) {
  uint32_t hi0, hi1;
  uint32_t lo0 = philox_mul_lo(0xD2511F53u, ctr[0], hi0);
  uint32_t lo1 = philox_mul_lo(0xCD9E8D57u, ctr[2], hi1);
  uint32_t n0 = hi1 ^ ctr[1] ^ key[0];
  uint32_t n1 = lo1;
  uint32_t n2 = hi0 ^ ctr[3] ^ key[1];
  uint32_t n3 = lo0;
  ctr[0] = n0;
  ctr[1] = n1;
  ctr[2] = n2;
  ctr[3] = n3;
  key[0] += 0x9E3779B9u;
  key[1] += 0xBB67AE85u;
}

UMM_SPEC_HD inline Philox4 philox4x32(uint64_t seed, uint64_t counter) {
  uint32_t ctr[4] = {static_cast<uint32_t>(counter),
                     static_cast<uint32_t>(counter >> 32), 0u, 0u};
  uint32_t key[2] = {static_cast<uint32_t>(seed),
                     static_cast<uint32_t>(seed >> 32)};
  for (int i = 0; i < 10; ++i) philox_round(ctr, key);
  Philox4 out;
  for (int i = 0; i < 4; ++i) out.w[i] = ctr[i];
  return out;
}

// Deterministic open-uniform draw for the Leviathan acceptance test. Keyed by
// the request seed and the verification row position (Philox family, matching
// the reference tl.rand stream shape).
UMM_SPEC_HD inline float spec_accept_uniform(uint64_t seed, int64_t pos) {
  Philox4 r = philox4x32(seed, static_cast<uint64_t>(pos));
  float u = spec_u32_to_uniform32(r.w[0]);
  return fmaxf(u, kRandMin);
}

// ---------------------------------------------------------------------------
// Murmur3 hash / Gumbel-max (exact port of the DFlash2 walk noise)
// ---------------------------------------------------------------------------

UMM_SPEC_HD inline uint32_t mm_rotl32(uint32_t x, int shift) {
  return (x << shift) | (x >> (32 - shift));
}

UMM_SPEC_HD inline uint32_t mm_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = mm_rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = mm_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

UMM_SPEC_HD inline uint32_t mm_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

UMM_SPEC_HD inline uint32_t murmur3_hash32(uint64_t seed, int64_t pos,
                                           uint32_t offset,
                                           uint32_t domain = 0) {
  uint32_t h = 0u; // (seed ^ seed) truncates to zero
  h ^= domain;
  h = mm_mix(h, static_cast<uint32_t>(seed & 0xFFFFFFFFu));
  h = mm_mix(h, static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFu));
  h = mm_mix(h, static_cast<uint32_t>(pos & 0xFFFFFFFFLL));
  h = mm_mix(h, offset);
  return mm_fmix32(h ^ 16u);
}

UMM_SPEC_HD inline float murmur3_uniform32(uint64_t seed, int64_t pos,
                                          uint32_t offset) {
  uint32_t r = murmur3_hash32(seed, pos, offset, 0u);
  return spec_u32_to_uniform32(r);
}

// spec_step_seed: mix a speculative step into the high bits of the seed.
UMM_SPEC_HD inline uint64_t spec_step_seed(uint64_t seed, int step) {
  return seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(step)) << 32);
}

// Degree-8 series for log1p(-value), stable in the positive-Gumbel tail.
// Exact port of the reference _log1p_neg_stable (fp32 path).
UMM_SPEC_HD inline float spec_log1p_neg_stable(float value) {
  float polynomial = 1.0f / 8.0f;
  polynomial = 1.0f / 7.0f + value * polynomial;
  polynomial = 1.0f / 6.0f + value * polynomial;
  polynomial = 1.0f / 5.0f + value * polynomial;
  polynomial = 1.0f / 4.0f + value * polynomial;
  polynomial = 1.0f / 3.0f + value * polynomial;
  polynomial = 1.0f / 2.0f + value * polynomial;
  polynomial = 1.0f + value * polynomial;
  float series = -value * polynomial;
  float direct = spec_logf(fmaxf(1.0f - value, 5.960464477539063e-8f));
  return value < 0.25f ? series : direct;
}

// Gumbel noise for one token keyed by (seed, pos, token_id). When is_draft the
// stream is shifted by the draft salt.
UMM_SPEC_HD inline float spec_gumbel_noise(uint64_t seed, int64_t pos,
                                           int32_t token_id,
                                           bool is_draft) {
  int64_t p = pos;
  if (is_draft) p += kDraftNoiseSalt;
  float u = murmur3_uniform32(seed, p, static_cast<uint32_t>(token_id));
  float neg_log_1mu = spec_log1p_neg_stable(u); // log(1-u) <= 0
  return -spec_logf(-neg_log_1mu);
}

// ---------------------------------------------------------------------------
// Deterministic block reductions (same association on host and device)
// ---------------------------------------------------------------------------

// Pairwise balanced sum over v[0..N). Leaves the result in v[0].
template <int N>
UMM_SPEC_HD inline void spec_tree_add(float* v) {
  for (int d = N >> 1; d > 0; d >>= 1) {
    for (int i = 0; i < d; ++i) v[i] = v[i] + v[i + d];
  }
}

// Pairwise argmax. Ties resolve to the smallest index, deterministically.
template <int N>
UMM_SPEC_HD inline void spec_tree_argmax(float* mv, int* mi) {
  for (int d = N >> 1; d > 0; d >>= 1) {
    for (int i = 0; i < d; ++i) {
      float a = mv[i];
      float b = mv[i + d];
      int ia = mi[i];
      int ib = mi[i + d];
      if (b > a || (b == a && ib < ia)) {
        mv[i] = b;
        mi[i] = ib;
      }
    }
  }
}

// Log-sum-exp over x[0..V). temp > 0 scales x/temp; temp == 0 is greedy and
// this helper must not be used. Mirrors the device block reduction exactly.
UMM_SPEC_HD inline float spec_lse_cpu(const float* x, int V, float temp) {
  float m = -INFINITY;
  for (int i = 0; i < V; ++i) {
    float z = x[i] / temp;
    if (z > m) m = z;
  }
  float v[kReduceLanes];
  for (int t = 0; t < kReduceLanes; ++t) {
    float s = 0.0f;
    for (int i = t; i < V; i += kReduceLanes) {
      float z = x[i] / temp;
      s += spec_expf(z - m);
    }
    v[t] = s;
  }
  spec_tree_add<kReduceLanes>(v);
  return m + spec_logf(v[0]);
}

// Plain argmax over raw logits; ties keep the smallest index.
UMM_SPEC_HD inline int spec_argmax_cpu(const float* x, int V) {
  float best = -INFINITY;
  int idx = 0;
  for (int i = 0; i < V; ++i) {
    if (x[i] > best) {
      best = x[i];
      idx = i;
    }
  }
  return idx;
}

// ---------------------------------------------------------------------------
// CPU reference: prepare inputs
// ---------------------------------------------------------------------------

// Mask rejected context suffix rows to kPadSlotId and pack the query block as
// [bonus (or anchor), MASK*(K-1)]. Also derives walk sample positions and the
// K+1 verification row positions from the device cursor.
inline void spec_prepare_cpu(const SpecShape& sh, const SpecStepConfig& cfg,
                             SpecPtrs& p) {
  const int R = sh.num_reqs;
  const int K = sh.num_steps;
  for (int r = 0; r < R; ++r) {
    int32_t rej = p.suffix_rejected ? p.suffix_rejected[r] : 0;
    int32_t base = r * sh.ctx_cap;
    for (int j = 0; j < sh.ctx_cap; ++j) {
      int32_t slot = p.in_ctx_slots[base + j];
      // The last `rej` context rows are the rejected suffix -> no KV write.
      if (rej > 0 && j >= sh.ctx_cap - rej) slot = kPadSlotId;
      p.out_ctx_slots[base + j] = slot;
    }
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
    int qb = r * K;
    int64_t cur = p.state ? p.state[r].cur_pos : 0;
    for (int off = 0; off < K; ++off) {
      p.query_ids[qb + off] = (off == 0) ? first : cfg.mask_token_id;
      p.query_pos[qb + off] = cur - 1 + off;
      p.query_slots[qb + off] = kPadSlotId;
      // Predicted position P for draft step off; the walk hashes P-1.
      p.sample_pos[r * K + off] = cur + off + 1;
      p.sample_mapping[r * K + off] = r;
    }
    // K+1 target verification rows: K drafts plus the bonus row.
    if (p.row_pos) {
      for (int i = 0; i <= K; ++i) p.row_pos[r * (K + 1) + i] = cur + i;
    }
  }
}

// ---------------------------------------------------------------------------
// CPU reference: DFlash2 sequential candidate walk + logits cache
// ---------------------------------------------------------------------------

inline void spec_walk_cpu(const SpecShape& sh, const SpecStepConfig& /*cfg*/,
                          SpecPtrs& p) {
  const int R = sh.num_reqs;
  const int K = sh.num_steps;
  const int topk = sh.top_k;
  for (int r = 0; r < R; ++r) {
    int req_state = p.sample_mapping[r * K];
    if (req_state < 0) continue;
    uint64_t seed = p.seeds[req_state];
    float temp = p.temperature ? p.temperature[req_state] : 0.0f;
    bool probabilistic = temp != 0.0f;
    int previous = 0;
    for (int step = 0; step < K; ++step) {
      int flat = r * K + step;
      int score_base = (flat * topk + previous) * topk;
      int cand_base = flat * topk;
      uint64_t step_seed = spec_step_seed(seed, step);
      int64_t sample_pos = p.sample_pos[flat] - 1;
      float best = -INFINITY;
      int index = 0;
      for (int k = 0; k < topk; ++k) {
        float s = p.walk_scores[score_base + k];
        int32_t tok = p.cand_ids[cand_base + k];
        float v;
        if (probabilistic) {
          float g = spec_gumbel_noise(step_seed, sample_pos, tok, true);
          v = s / temp + g;
        } else {
          v = s;
        }
        if (v > best) {
          best = v;
          index = k;
        }
        p.realized_scores[cand_base + k] = s;
      }
      int32_t token = p.cand_ids[cand_base + index];
      p.draft_tokens[flat] = token;
      previous = index;
    }
  }

  // Cache the realized sparse logits (erase previous ids, then write new).
  if (p.draft_logits && p.cached_cand) {
    const int V = sh.vocab;
    for (int flat = 0; flat < R * K; ++flat) {
      int rs = p.sample_mapping[flat];
      if (rs < 0) continue;
      int step = flat % K;
      int cand_base = flat * topk;
      int cache_base = (rs * K + step) * topk;
      float* logits_row = p.draft_logits + rs * K * V + step * V;
      // Phase 1: erase the previous generation's candidate ids.
      for (int k = 0; k < topk; ++k) {
        int32_t old = p.cached_cand[cache_base + k];
        if (old >= 0 && old < V) logits_row[old] = -INFINITY;
      }
      // Phase 2: write the realized scores at the current candidate ids.
      for (int k = 0; k < topk; ++k) {
        int32_t tok = p.cand_ids[cand_base + k];
        float s = p.realized_scores[cand_base + k];
        if (tok >= 0 && tok < V) logits_row[tok] = s;
        p.cached_cand[cache_base + k] = tok;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CPU reference: Leviathan/Chen rejection + residual resample
// ---------------------------------------------------------------------------

// Stable residual logit log r(x) = log(max(p(x)-q(x),0)).
UMM_SPEC_HD inline float spec_residual_logit(float target_lp, float draft_lp) {
  float ratio = spec_expf(draft_lp - target_lp);
  if (ratio < 1.0f) {
    return target_lp + spec_log1pf(-ratio);
  }
  return -INFINITY;
}

// Per-vocab residual Gumbel score. Shared by the CPU reference and the CUDA
// block reduction so every element is evaluated with one operation order.
UMM_SPEC_HD inline float spec_residual_gumbel_score(
    float target_x, float draft_x, float lse_t, float lse_q, float temp,
    uint64_t seed, int64_t pos, int vocab_index, int rejected_token,
    bool has_draft_logits) {
  float rlogit;
  if (!has_draft_logits) {
    rlogit = (vocab_index == rejected_token) ? -INFINITY : target_x / temp;
  } else {
    float lp_x = target_x / temp - lse_t;
    float lq_x = draft_x / temp - lse_q;
    rlogit = spec_residual_logit(lp_x, lq_x);
  }
  float g = spec_gumbel_noise(seed, pos, vocab_index, false);
  return rlogit + g;
}

// Bonus-token Gumbel score over the target distribution (already scaled).
UMM_SPEC_HD inline float spec_target_gumbel_score(
    float target_x, float temp, uint64_t seed, int64_t pos, int vocab_index) {
  return target_x / temp + spec_gumbel_noise(seed, pos, vocab_index, false);
}

inline void spec_rejection_cpu(const SpecShape& sh,
                               const SpecStepConfig& cfg, SpecPtrs& p) {
  const int R = sh.num_reqs;
  const int K = sh.num_steps;
  const int V = sh.vocab;
  for (int r = 0; r < R; ++r) {
    int rs = p.sample_mapping[r * K];
    if (rs < 0) {
      for (int i = 0; i <= K; ++i) p.emitted[r * (K + 1) + i] = 0;
      p.emitted_count[r] = 0;
      p.accepted_drafts[r] = 0;
      p.rejected_step[r] = K;
      continue;
    }
    float temp = p.temperature ? p.temperature[rs] : 0.0f;
    uint64_t seed = p.seeds[rs];
    bool greedy = temp == 0.0f;

    int accepted = 0;
    int reject_at = K;
    int recovery = 0;
    bool did_reject = false;

    for (int i = 0; i < K; ++i) {
      int trow = r * (K + 1) + i;
      const float* tlogits = p.target_logits + trow * V;
      int32_t d = p.draft_tokens_r[r * K + i];
      bool valid = d >= 0;
      if (d < 0) d = 0;

      bool accept = false;
      int target_argmax = spec_argmax_cpu(tlogits, V);
      if (greedy) {
        accept = valid && (target_argmax == d);
        if (!accept) {
          reject_at = i;
          recovery = target_argmax;
          did_reject = true;
          break;
        }
        accepted++;
      } else {
        float lse_t = spec_lse_cpu(tlogits, V, temp);
        float logp_d = tlogits[d] / temp - lse_t;
        float logq_d = 0.0f;
        float lse_q = 0.0f;
        if (cfg.has_draft_logits && p.draft_logits) {
          const float* qrow = p.draft_logits + rs * K * V + i * V;
          lse_q = spec_lse_cpu(qrow, V, temp);
          logq_d = qrow[d] / temp - lse_q;
        }
        int64_t pos = p.row_pos[trow];
        float u = spec_accept_uniform(seed, pos);
        accept = valid && (logp_d > spec_logf(u) + logq_d);
        if (!accept) {
          reject_at = i;
          // Residual resample at the rejected row.
          float mv[kReduceLanes];
          int mi[kReduceLanes];
            for (int t = 0; t < kReduceLanes; ++t) {
            float lb = -INFINITY;
            int li = INT32_MAX;
            for (int x = t; x < V; x += kReduceLanes) {
              float qx = cfg.has_draft_logits && p.draft_logits
                             ? p.draft_logits[rs * K * V + i * V + x]
                             : 0.0f;
              float score = spec_residual_gumbel_score(
                  tlogits[x], qx, lse_t, lse_q, temp, seed, pos, x, d,
                  cfg.has_draft_logits && p.draft_logits != nullptr);
              if (score > lb) {
                lb = score;
                li = x;
              }
            }
            mv[t] = lb;
            mi[t] = li;
          }
          spec_tree_argmax<kReduceLanes>(mv, mi);
          recovery = mi[0];
          did_reject = true;
          break;
        }
        accepted++;
      }
    }

    // Build emitted sequence.
    int n = 0;
    for (int i = 0; i < accepted; ++i) {
      p.emitted[r * (K + 1) + n++] = p.draft_tokens_r[r * K + i];
    }
    int last_token;
    if (did_reject) {
      p.emitted[r * (K + 1) + n++] = recovery;
      last_token = recovery;
    } else {
      // All drafts accepted: sample/argmax the bonus row K.
      int brow = r * (K + 1) + K;
      const float* blogits = p.target_logits + brow * V;
      int bonus;
      if (greedy) {
        bonus = spec_argmax_cpu(blogits, V);
      } else {
        int64_t pos = p.row_pos[brow];
        float mv[kReduceLanes];
        int mi[kReduceLanes];
        for (int t = 0; t < kReduceLanes; ++t) {
          float lb = -INFINITY;
          int li = INT32_MAX;
          for (int x = t; x < V; x += kReduceLanes) {
            float score = spec_target_gumbel_score(blogits[x], temp, seed, pos, x);
            if (score > lb) {
              lb = score;
              li = x;
            }
          }
          mv[t] = lb;
          mi[t] = li;
        }
        spec_tree_argmax<kReduceLanes>(mv, mi);
        bonus = mi[0];
      }
      p.emitted[r * (K + 1) + n++] = bonus;
      last_token = bonus;
    }
    p.emitted_count[r] = n;
    p.accepted_drafts[r] = accepted;
    p.rejected_step[r] = reject_at;

    if (p.state) {
      p.state[r].num_accepted += accepted;
      p.state[r].num_rejected += (K - accepted);
      p.state[r].bonus_token = last_token;
    }
    if (p.suffix_rejected) p.suffix_rejected[r] = K - accepted;
  }
}

// ---------------------------------------------------------------------------
// CPU reference: device commit into the ring + stop/lease/epoch
// ---------------------------------------------------------------------------

inline void spec_commit_cpu(const SpecShape& sh, const SpecStepConfig& cfg,
                             SpecPtrs& p) {
  const int R = sh.num_reqs;
  for (int r = 0; r < R; ++r) {
    DeviceSpecState& st = p.state[r];
    int n = p.emitted_count[r];
    bool stop = st.stop_hit != 0;
    int64_t start = st.cur_pos;
    for (int j = 0; j < n; ++j) {
      int32_t tok = p.emitted[r * (sh.num_steps + 1) + j];
      int64_t logical = start + j;
      if (p.history) p.history[r * sh.ring_cap + (logical % sh.ring_cap)] = tok;
      if (cfg.stop_token_id >= 0 && tok == cfg.stop_token_id) stop = true;
    }
    int64_t new_pos = start + n;
    st.cur_pos = new_pos;
    st.ctx_len = new_pos;
    if (cfg.max_tokens > 0 && new_pos >= cfg.max_tokens) stop = true;
    st.stop_hit = stop ? 1 : 0;
    if (st.lease_remaining > 0) st.lease_remaining -= 1;
    st.epoch += 1;

    if (p.stats) {
      SpecAcceptanceStats& s = p.stats[r];
      s.rounds += 1;
      s.proposed += sh.num_steps;
      s.accepted += p.accepted_drafts[r];
      s.rejected += (sh.num_steps - p.accepted_drafts[r]);
      s.emitted += n;
      s.acceptance_rate =
          s.proposed > 0 ? static_cast<float>(s.accepted) /
                               static_cast<float>(s.proposed)
                         : 0.0f;
    }
  }
}

} // namespace umm::spec

#endif // UMM_SPEC_DECODE_HPP
