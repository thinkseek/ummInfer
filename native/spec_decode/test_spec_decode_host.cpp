// SPDX-License-Identifier: Apache-2.0
//
// Host unit tests for the zero-CUDA spec-decode ABI and CPU reference.
// Builds on macOS (clang) and Linux (g++) with no external test framework.

#include "spec_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>

using namespace umm::spec;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);      \
    }                                                                        \
  } while (0)

#define CHECK_EQ(a, b)                                                       \
  do {                                                                       \
    ++g_checks;                                                              \
    auto _va = (a);                                                          \
    auto _vb = (b);                                                          \
    if (!(_va == _vb)) {                                                     \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,         \
                  __LINE__, #a, #b, (long long)_va, (long long)_vb);        \
    }                                                                        \
  } while (0)

static bool nearly(float a, float b, float eps = 1e-5f) {
  return std::fabs(a - b) <= eps;
}

// Independent known answers computed from a separate Python implementation.
static void test_rng_known_answers() {
  CHECK_EQ(murmur3_hash32(0x123456789ABCDEF0ULL, 7, 42, 0u), 4246161422u);
  CHECK_EQ(murmur3_hash32(0x9E3779B97F4A7C15ULL, 100, 3, 0u), 1737058561u);
  CHECK_EQ(murmur3_hash32(12345ULL, -1, 0, 0u), 3391796016u);

  Philox4 p0 = philox4x32(0x9E3779B97F4A7C15ULL, 100);
  CHECK_EQ(p0.w[0], 1201107234u);
  CHECK_EQ(p0.w[1], 0xCAFECF54u);
  Philox4 p1 = philox4x32(0x123456789ABCDEF0ULL, 7);
  CHECK_EQ(p1.w[0], 706983545u);
  Philox4 p2 = philox4x32(1ULL, 0);
  CHECK_EQ(p2.w[0], 3823634032u);

  // Determinism and range.
  Philox4 a = philox4x32(42, 7);
  Philox4 b = philox4x32(42, 7);
  CHECK(std::memcmp(a.w, b.w, sizeof(a.w)) == 0);
  for (int i = 0; i < 1000; ++i) {
    float u = spec_accept_uniform(1234, i);
    CHECK(u >= kRandMin && u <= 1.0f);
  }
  // Different seeds/counters must (overwhelmingly) differ.
  CHECK(philox4x32(1, 0).w[0] != philox4x32(2, 0).w[0]);
}

static void test_prepare_pack_and_mask() {
  SpecShape sh;
  sh.num_reqs = 1;
  sh.num_steps = 4;
  sh.top_k = 3;
  sh.vocab = 64;
  sh.ctx_cap = 8;
  sh.ring_cap = 16;
  SpecStepConfig cfg;
  cfg.num_steps = 4;
  cfg.mask_token_id = 99;

  std::vector<int32_t> ctx_in(sh.ctx_cap), ctx_out(sh.ctx_cap, 0);
  for (int j = 0; j < sh.ctx_cap; ++j) ctx_in[j] = 100 + j;
  std::vector<int32_t> rej = {2};
  std::vector<int32_t> bonus = {7};
  std::vector<int32_t> anchor = {1};
  std::vector<int32_t> qids(sh.num_steps, -1), qslots(sh.num_steps, 0);
  std::vector<int64_t> qpos(sh.num_steps, 0), spos(sh.num_steps, 0),
      rpos((sh.num_steps + 1), 0);
  std::vector<int32_t> smap(sh.num_steps, -1);
  std::vector<DeviceSpecState> st(1);
  st[0].cur_pos = 10;

  SpecPtrs p;
  p.in_ctx_slots = ctx_in.data();
  p.out_ctx_slots = ctx_out.data();
  p.suffix_rejected = rej.data();
  p.bonus = bonus.data();
  p.anchor = anchor.data();
  p.query_ids = qids.data();
  p.query_pos = qpos.data();
  p.query_slots = qslots.data();
  p.sample_pos = spos.data();
  p.sample_mapping = smap.data();
  p.row_pos = rpos.data();
  p.state = st.data();

  spec_prepare_cpu(sh, cfg, p);

  // Last two context rows masked; earlier rows preserved.
  for (int j = 0; j < 6; ++j) CHECK_EQ(ctx_out[j], 100 + j);
  CHECK_EQ(ctx_out[6], kPadSlotId);
  CHECK_EQ(ctx_out[7], kPadSlotId);
  // Pack [bonus, MASK, MASK, MASK].
  CHECK_EQ(qids[0], 7);
  for (int i = 1; i < 4; ++i) CHECK_EQ(qids[i], 99);
  // Cursor-derived positions.
  CHECK_EQ(qpos[0], 9);
  CHECK_EQ(qpos[3], 12);
  CHECK_EQ(spos[0], 11);
  CHECK_EQ(rpos[0], 10);
  CHECK_EQ(rpos[4], 14);
  for (int i = 0; i < 4; ++i) CHECK_EQ(smap[i], 0);

  // Anchor mode uses the anchor token at offset 0.
  cfg.sample_from_anchor = true;
  qids.assign(4, -1);
  spec_prepare_cpu(sh, cfg, p);
  CHECK_EQ(qids[0], 1);
}

static void test_walk_greedy_path_and_cache() {
  SpecShape sh;
  sh.num_reqs = 1;
  sh.num_steps = 2;
  sh.top_k = 3;
  sh.vocab = 32;
  SpecStepConfig cfg;
  cfg.num_steps = 2;
  cfg.top_k = 3;

  // [flat][previous][k]
  std::vector<float> scores(2 * 3 * 3, -1000.0f);
  // flat0 prev0 row: winner k=1
  scores[0 * 9 + 0 * 3 + 0] = 1.0f;
  scores[0 * 9 + 0 * 3 + 1] = 5.0f;
  scores[0 * 9 + 0 * 3 + 2] = 2.0f;
  // flat1 prev1 row (index base (1*3+1)*3 = 12): winner k=1
  scores[12 + 0] = 3.0f;
  scores[12 + 1] = 9.0f;
  scores[12 + 2] = 1.0f;

  std::vector<int32_t> cand(2 * 3);
  cand[0] = 10; cand[1] = 11; cand[2] = 12;
  cand[3] = 20; cand[4] = 21; cand[5] = 22;
  std::vector<float> realized(2 * 3, 0.0f);
  std::vector<int32_t> tokens(2, -1);
  std::vector<float> draft_logits(1 * 2 * 32, -INFINITY);
  std::vector<int32_t> cached(1 * 2 * 3, 0);
  std::vector<int32_t> mapping(2, 0);
  std::vector<int64_t> sample_pos(2, 100);
  std::vector<float> temp(1, 0.0f);
  std::vector<uint64_t> seed(1, 1234);

  SpecPtrs p;
  p.walk_scores = scores.data();
  p.cand_ids = cand.data();
  p.realized_scores = realized.data();
  p.draft_tokens = tokens.data();
  p.draft_logits = draft_logits.data();
  p.cached_cand = cached.data();
  p.sample_mapping = mapping.data();
  p.sample_pos = sample_pos.data();
  p.temperature = temp.data();
  p.seeds = seed.data();

  spec_walk_cpu(sh, cfg, p);
  CHECK_EQ(tokens[0], 11);
  CHECK_EQ(tokens[1], 21);
  CHECK(nearly(realized[1], 5.0f));
  CHECK(nearly(realized[4], 9.0f));
  // Cache scatters realized scores at candidate ids.
  CHECK(nearly(draft_logits[0 * 32 + 11], 5.0f));
  CHECK(nearly(draft_logits[0 * 32 + 10], 1.0f));
  CHECK(nearly(draft_logits[1 * 32 + 21], 9.0f));
  CHECK(std::isinf(draft_logits[0 * 32 + 5]) &&
        draft_logits[0 * 32 + 5] < 0.0f);
}

static void test_walk_probabilistic_deterministic() {
  SpecShape sh;
  sh.num_reqs = 1;
  sh.num_steps = 1;
  sh.top_k = 4;
  sh.vocab = 16;
  SpecStepConfig cfg;
  cfg.num_steps = 1;
  cfg.top_k = 4;

  std::vector<float> scores(1 * 4 * 4, 0.0f);
  // Dominant candidate k=2 by a huge margin -> always wins under Gumbel.
  scores[0 * 4 + 0 + 2] = 100.0f;
  std::vector<int32_t> cand = {0, 1, 2, 3};
  std::vector<float> realized(4, 0.0f);
  std::vector<int32_t> tokens(1, -1);
  std::vector<int32_t> mapping(1, 0);
  std::vector<int64_t> spos(1, 50);
  std::vector<float> temp(1, 0.6f);
  std::vector<uint64_t> seed(1, 999);

  SpecPtrs p;
  p.walk_scores = scores.data();
  p.cand_ids = cand.data();
  p.realized_scores = realized.data();
  p.draft_tokens = tokens.data();
  p.sample_mapping = mapping.data();
  p.sample_pos = spos.data();
  p.temperature = temp.data();
  p.seeds = seed.data();

  spec_walk_cpu(sh, cfg, p);
  CHECK_EQ(tokens[0], 2);
  int first = tokens[0];
  spec_walk_cpu(sh, cfg, p);
  CHECK_EQ(tokens[0], first); // deterministic replay
}

// Build a K+1 x V target logits matrix whose per-row argmax is `am`.
static std::vector<float> make_targets(int K, int V,
                                      const std::vector<int>& am,
                                      float base = 0.0f) {
  std::vector<float> x((K + 1) * V, base);
  for (int i = 0; i <= K; ++i) x[i * V + am[i]] = 10.0f;
  return x;
}

static void test_rejection_greedy_all_accept_and_reject() {
  const int K = 4, V = 16;
  SpecShape sh;
  sh.num_reqs = 1; sh.num_steps = K; sh.top_k = 4; sh.vocab = V;
  SpecStepConfig cfg;
  cfg.num_steps = K; cfg.has_draft_logits = false;

  // All drafts match target argmax.
  std::vector<int> am = {3, 7, 1, 9, 5}; // K draft rows + bonus
  auto targets = make_targets(K, V, am);
  std::vector<int32_t> drafts = {3, 7, 1, 9};
  std::vector<int64_t> rpos(K + 1);
  for (int i = 0; i <= K; ++i) rpos[i] = 100 + i;
  std::vector<int32_t> emitted(K + 1, -1), cnt(1), acc(1), rejstep(1);
  std::vector<float> temp(1, 0.0f);
  std::vector<uint64_t> seed(1, 1);
  std::vector<DeviceSpecState> st(1);

  SpecPtrs p;
  p.target_logits = targets.data();
  p.draft_tokens_r = drafts.data();
  p.row_pos = rpos.data();
  p.emitted = emitted.data();
  p.emitted_count = cnt.data();
  p.accepted_drafts = acc.data();
  p.rejected_step = rejstep.data();
  p.temperature = temp.data();
  p.seeds = seed.data();
  p.state = st.data();
  p.sample_mapping = nullptr; // set below
  std::vector<int32_t> map(K, 0);
  p.sample_mapping = map.data();

  spec_rejection_cpu(sh, cfg, p);
  CHECK_EQ(acc[0], K);
  CHECK_EQ(cnt[0], K + 1);
  for (int i = 0; i < K; ++i) CHECK_EQ(emitted[i], am[i]);
  CHECK_EQ(emitted[K], am[K]);
  CHECK_EQ(st[0].num_accepted, K);
  CHECK_EQ(st[0].num_rejected, 0);
  CHECK_EQ(st[0].bonus_token, am[K]);

  // Reject at step 2: draft[2] wrong.
  drafts[2] = 15;
  std::fill(emitted.begin(), emitted.end(), -1);
  st[0] = DeviceSpecState{};
  spec_rejection_cpu(sh, cfg, p);
  CHECK_EQ(acc[0], 2);
  CHECK_EQ(rejstep[0], 2);
  CHECK_EQ(cnt[0], 3);
  CHECK_EQ(emitted[0], 3);
  CHECK_EQ(emitted[1], 7);
  CHECK_EQ(emitted[2], am[2]); // recovery = target argmax row2
  CHECK_EQ(st[0].num_rejected, K - 2);
  CHECK_EQ(st[0].bonus_token, am[2]);
}

static void test_rejection_prob_identical_distribution_accepts() {
  const int K = 8, V = 32;
  SpecShape sh;
  sh.num_reqs = 1; sh.num_steps = K; sh.top_k = 8; sh.vocab = V;
  SpecStepConfig cfg;
  cfg.num_steps = K; cfg.has_draft_logits = true;

  // Random-ish but deterministic logits shared by target and draft.
  std::vector<float> logits((K + 1) * V);
  for (int row = 0; row <= K; ++row)
    for (int v = 0; v < V; ++v)
      logits[row * V + v] =
          std::sin(float(row * 131 + v * 17) * 0.17f) * 2.0f +
          std::cos(float(v * 7 + row) * 0.31f);

  std::vector<float> draft_logits(K * V);
  for (int i = 0; i < K; ++i)
    for (int v = 0; v < V; ++v) draft_logits[i * V + v] = logits[i * V + v];

  // Draft tokens are the target argmax of each row.
  std::vector<int32_t> drafts(K);
  for (int i = 0; i < K; ++i) drafts[i] = spec_argmax_cpu(&logits[i * V], V);

  std::vector<int64_t> rpos(K + 1);
  for (int i = 0; i <= K; ++i) rpos[i] = 50 + i;
  std::vector<int32_t> emitted(K + 1), cnt(1), acc(1), rs(1);
  std::vector<float> temp(1, 0.6f);
  std::vector<uint64_t> seed(1, 2024);
  std::vector<int32_t> map(K, 0);
  std::vector<DeviceSpecState> st(1);

  SpecPtrs p;
  p.target_logits = logits.data();
  p.draft_logits = draft_logits.data();
  p.draft_tokens_r = drafts.data();
  p.row_pos = rpos.data();
  p.emitted = emitted.data();
  p.emitted_count = cnt.data();
  p.accepted_drafts = acc.data();
  p.rejected_step = rs.data();
  p.temperature = temp.data();
  p.seeds = seed.data();
  p.sample_mapping = map.data();
  p.state = st.data();

  spec_rejection_cpu(sh, cfg, p);
  // p == q and the chosen token is a mode; ratio test accepts with probability
  // 1 in exact arithmetic; the shared LSE keeps bits identical.
  CHECK_EQ(acc[0], K);
  CHECK_EQ(cnt[0], K + 1);
}

static void test_commit_ring_stop_lease_epoch() {
  const int K = 4, R = 1;
  SpecShape sh;
  sh.num_reqs = R; sh.num_steps = K; sh.vocab = 16; sh.ring_cap = 8;
  SpecStepConfig cfg;
  cfg.num_steps = K;
  cfg.stop_token_id = 42;
  cfg.max_tokens = 100;

  std::vector<int32_t> emitted(K + 1, 0);
  emitted[0] = 1; emitted[1] = 2; emitted[2] = 42; emitted[3] = 4; emitted[4] = 5;
  std::vector<int32_t> cnt(1, 5), accv(1, 3);
  std::vector<int32_t> hist(sh.ring_cap, -1);
  std::vector<DeviceSpecState> st(1);
  st[0].cur_pos = 10;
  st[0].lease_remaining = 7;
  std::vector<SpecAcceptanceStats> stats(1);

  SpecPtrs p;
  p.emitted = emitted.data();
  p.emitted_count = cnt.data();
  p.accepted_drafts = accv.data();
  p.history = hist.data();
  p.state = st.data();
  p.stats = stats.data();

  spec_commit_cpu(sh, cfg, p);
  CHECK_EQ(st[0].cur_pos, 15);
  CHECK_EQ(st[0].ctx_len, 15);
  CHECK_EQ(st[0].stop_hit, 1);
  CHECK_EQ(st[0].lease_remaining, 6);
  CHECK_EQ(static_cast<int64_t>(st[0].epoch), 1);
  for (int j = 0; j < 5; ++j) CHECK_EQ(hist[(10 + j) % 8], emitted[j]);
  CHECK_EQ(stats[0].rounds, 1);
  CHECK_EQ(stats[0].proposed, K);
  CHECK_EQ(stats[0].accepted, 3);

  // Ring wrap.
  st[0].cur_pos = 7; // writes 7,0,1,... modulo 8
  st[0].stop_hit = 0;
  cfg.stop_token_id = -1;
  spec_commit_cpu(sh, cfg, p);
  CHECK_EQ(hist[7], 1);
  CHECK_EQ(hist[0], 2);
  CHECK_EQ(hist[1], 42);
}

// Long CPU loop: invariants and monotonic cursor/ring.
static void test_cpu_loop_invariants() {
  const int R = 2, K = 6, V = 48;
  SpecShape sh;
  sh.num_reqs = R; sh.num_steps = K; sh.top_k = 8; sh.vocab = V;
  sh.ctx_cap = 64; sh.ring_cap = 512;
  SpecStepConfig cfg;
  cfg.num_steps = K; cfg.top_k = 8; cfg.mask_token_id = 0;
  cfg.stop_token_id = -1; cfg.max_tokens = 100000;

  std::vector<DeviceSpecState> st(R);
  std::vector<SpecAcceptanceStats> stats(R);
  std::vector<float> temp(R, 0.8f);
  std::vector<uint64_t> seed(R);
  std::vector<int32_t> bonus(R, 7), anchor(R, 7);
  std::vector<int32_t> suffix(R, 0);
  std::vector<int32_t> ctx_in(R * sh.ctx_cap, 0), ctx_out(R * sh.ctx_cap, 0);
  std::vector<int32_t> qids(R * K), qslots(R * K);
  std::vector<int64_t> qpos(R * K), spos(R * K), rpos(R * (K + 1));
  std::vector<int32_t> smap(R * K);
  std::vector<float> walk_scores(R * K * sh.top_k * sh.top_k);
  std::vector<int32_t> cand(R * K * sh.top_k);
  std::vector<float> realized(R * K * sh.top_k);
  std::vector<int32_t> tokens(R * K);
  std::vector<float> draft_logits(R * K * V, -INFINITY);
  std::vector<int32_t> cached(R * K * sh.top_k, 0);
  std::vector<float> targets(R * (K + 1) * V);
  std::vector<int32_t> emitted(R * (K + 1)), cnt(R), accv(R), rej(R);
  std::vector<int32_t> hist(R * sh.ring_cap, -1);
  std::vector<std::vector<int32_t>> expected(R);

  for (int r = 0; r < R; ++r) {
    st[r].cur_pos = 32 + r;
    st[r].lease_remaining = 1000;
    seed[r] = 0xABCDEF00 + r * 77;
    for (int i = 0; i < K * sh.top_k; ++i) cand[r * K * sh.top_k + i] =
        (i % V) + 1;
    for (int i = 0; i < (int)walk_scores.size(); ++i)
      walk_scores[i] = std::sin(float(i % 97) * 0.23f) * 3.0f;
    for (int i = 0; i < (int)targets.size(); ++i)
      targets[i] = std::cos(float(i % 89) * 0.19f) * 2.0f;
  }

  SpecPtrs p;
  p.in_ctx_slots = ctx_in.data(); p.out_ctx_slots = ctx_out.data();
  p.suffix_rejected = suffix.data(); p.bonus = bonus.data();
  p.anchor = anchor.data(); p.query_ids = qids.data();
  p.query_pos = qpos.data(); p.query_slots = qslots.data();
  p.sample_pos = spos.data(); p.sample_mapping = smap.data();
  p.row_pos = rpos.data();
  p.walk_scores = walk_scores.data(); p.cand_ids = cand.data();
  p.realized_scores = realized.data(); p.draft_tokens = tokens.data();
  p.draft_logits = draft_logits.data(); p.cached_cand = cached.data();
  p.target_logits = targets.data(); p.draft_tokens_r = tokens.data();
  p.emitted = emitted.data(); p.emitted_count = cnt.data();
  p.accepted_drafts = accv.data(); p.rejected_step = rej.data();
  p.history = hist.data(); p.state = st.data(); p.stats = stats.data();
  p.temperature = temp.data(); p.seeds = seed.data();

  int64_t cursor_before[2] = {st[0].cur_pos, st[1].cur_pos};
  for (int cycle = 0; cycle < 120; ++cycle) {
    spec_prepare_cpu(sh, cfg, p);
    spec_walk_cpu(sh, cfg, p);
    spec_rejection_cpu(sh, cfg, p);
    for (int r = 0; r < R; ++r) suffix[r] = K - accv[r];
    spec_commit_cpu(sh, cfg, p);
    for (int r = 0; r < R; ++r) {
      for (int j = 0; j < cnt[r]; ++j)
        expected[r].push_back(emitted[r * (K + 1) + j]);
      CHECK(cnt[r] >= 1 && cnt[r] <= K + 1);
      CHECK(accv[r] >= 0 && accv[r] <= K);
      CHECK(static_cast<int64_t>(st[r].epoch) == cycle + 1);
      CHECK(st[r].cur_pos > cursor_before[r]);
      cursor_before[r] = st[r].cur_pos;
    }
  }
  for (int r = 0; r < R; ++r) {
    CHECK_EQ(st[r].num_accepted + st[r].num_rejected,
             (int64_t)K * 120);
    CHECK_EQ(st[r].lease_remaining, 1000 - 120);
    CHECK(st[r].stop_hit == 0);
    CHECK(stats[r].rounds == 120);
    // Validate the live ring window (last cap tokens) against the recorded
    // commit stream, including wraparound.
    const int total = static_cast<int>(expected[r].size());
    const int first = std::max(0, total - sh.ring_cap);
    for (int i = first; i < total; ++i) {
      int64_t logical = 32 + r + i;
      int32_t got = hist[r * sh.ring_cap + (logical % sh.ring_cap)];
      CHECK_EQ(got, expected[r][i]);
      CHECK(got >= 0 && got < V);
    }
    CHECK_EQ(st[r].cur_pos, 32 + r + total);
  }
}

int main() {
  test_rng_known_answers();
  test_prepare_pack_and_mask();
  test_walk_greedy_path_and_cache();
  test_walk_probabilistic_deterministic();
  test_rejection_greedy_all_accept_and_reject();
  test_rejection_prob_identical_distribution_accepts();
  test_commit_ring_stop_lease_epoch();
  test_cpu_loop_invariants();

  std::printf("spec_decode host tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
