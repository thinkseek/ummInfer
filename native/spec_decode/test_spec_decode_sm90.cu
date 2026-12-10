// SPDX-License-Identifier: Apache-2.0
//
// SM90 GPU test: bitwise GPU-vs-CPU parity for greedy and seeded probabilistic
// rejection (T=0.6/1.0), the DFlash2 candidate walk, primitive float math,
// 100 consecutive CUDA-Graph replays against a CPU recurrence, and a full-loop
// latency benchmark (< 25 us/replay).

#include "dflash_kernels.cuh"
#include "spec_decode.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

using namespace umm::spec;

#define CUDA_CHECK(x)                                                        \
  do {                                                                       \
    cudaError_t _e = (x);                                                    \
    if (_e != cudaSuccess) {                                                 \
      std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorName(_e),      \
                  __FILE__, __LINE__, cudaGetErrorString(_e));               \
      std::exit(2);                                                          \
    }                                                                        \
  } while (0)

static int g_checks = 0;
static int g_failures = 0;
static int g_bit_diffs = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    }                                                                        \
  } while (0)

template <class T>
struct DVec {
  T* d = nullptr;
  size_t n = 0;
  DVec() = default;
  explicit DVec(size_t count) : n(count) {
    if (count) CUDA_CHECK(cudaMalloc(&d, count * sizeof(T)));
  }
  ~DVec() {
    if (d) cudaFree(d);
  }
  DVec(const DVec&) = delete;
  DVec& operator=(const DVec&) = delete;
  void upload(const std::vector<T>& h) {
    if (n) CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(T),
                                cudaMemcpyHostToDevice));
  }
  void download(std::vector<T>& h) const {
    h.resize(n);
    if (n) CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T),
                                cudaMemcpyDeviceToHost));
  }
};

static uint64_t splitmix64(uint64_t& x) {
  x += 0x9E3779B97F4A7C15ULL;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Primitive bit-exact probes
// ---------------------------------------------------------------------------

__global__ void probe_gumbel_kernel(int n, uint64_t seed, int64_t base_pos,
                                   const int32_t* tokens, float* out,
                                   int draft) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = spec_gumbel_noise(seed, base_pos + i, tokens[i], draft != 0);
}

__global__ void probe_uniform_kernel(int n, uint64_t seed, int64_t base_pos,
                                     float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = spec_accept_uniform(seed, base_pos + i);
}

__global__ void probe_lse_kernel(const float* rows, int V, float temp,
                                 int nrows, float* out) {
  int row = blockIdx.x;
  if (row >= nrows) return;
  __shared__ float smf[kReduceLanes];
  out[row] = dev::block_lse(rows + (size_t)row * V, V, temp, smf);
}

static void test_primitive_bits() {
  std::printf("[parity] primitive RNG / math bit probes\n");
  const int N = 4096;
  uint64_t rng = 0x5151;
  std::vector<int32_t> tokens(N);
  for (int i = 0; i < N; ++i) tokens[i] = int32_t(splitmix64(rng) % 50000);

  for (int draft = 0; draft <= 1; ++draft) {
    DVec<int32_t> dt(N);
    DVec<float> do_(N);
    dt.upload(tokens);
    const uint64_t seed = 0xABC123;
    const int64_t base = 777;
    probe_gumbel_kernel<<<(N + 255) / 256, 256>>>(N, seed, base, dt.d,
                                                  do_.d, draft);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got;
    do_.download(got);
    for (int i = 0; i < N; ++i) {
      float ref = spec_gumbel_noise(seed, base + i, tokens[i], draft != 0);
      if (spec_f2u(got[i]) != spec_f2u(ref)) {
        ++g_bit_diffs;
        if (g_bit_diffs <= 5)
          std::printf("  gumbel diff draft=%d i=%d gpu=%08x cpu=%08x\n", draft,
                      i, spec_f2u(got[i]), spec_f2u(ref));
      }
    }
  }

  {
    DVec<float> du(N);
    probe_uniform_kernel<<<(N + 255) / 256, 256>>>(N, 0xDEAD, 4242, du.d);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got;
    du.download(got);
    for (int i = 0; i < N; ++i) {
      float ref = spec_accept_uniform(0xDEAD, 4242 + i);
      if (spec_f2u(got[i]) != spec_f2u(ref)) ++g_bit_diffs;
    }
  }

  // LSE across shapes/temperatures.
  const int Vs[] = {1, 7, 33, 128, 257, 1000};
  const float Ts[] = {0.6f, 1.0f, 1.3f};
  const int nrows = 24;
  for (int V : Vs) {
    for (float T : Ts) {
      std::vector<float> rows((size_t)nrows * V);
      uint64_t r = 7;
      for (auto& x : rows) {
        float u = float(splitmix64(r) % 20000) / 10000.0f - 1.0f;
        x = u * 6.0f;
      }
      DVec<float> dr(rows.size()), dout(nrows);
      dr.upload(rows);
      probe_lse_kernel<<<nrows, kReduceLanes>>>(dr.d, V, T, nrows, dout.d);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> got;
      dout.download(got);
      for (int row = 0; row < nrows; ++row) {
        float ref = spec_lse_cpu(rows.data() + (size_t)row * V, V, T);
        if (spec_f2u(got[row]) != spec_f2u(ref)) {
          ++g_bit_diffs;
          if (g_bit_diffs <= 10)
            std::printf("  lse diff V=%d T=%.2f row=%d gpu=%08x cpu=%08x\n", V,
                        T, row, spec_f2u(got[row]), spec_f2u(ref));
        }
      }
    }
  }
  CHECK(g_bit_diffs == 0);
}

// ---------------------------------------------------------------------------
// Walk parity
// ---------------------------------------------------------------------------

static void test_walk_parity(int R, int K, int topk, int V, float temp,
                              uint64_t seed) {
  SpecShape sh{R, K, topk, V, 64, 256};
  SpecStepConfig cfg;
  cfg.num_steps = K;
  cfg.top_k = topk;
  cfg.vocab_size = V;

  const size_t nscore = (size_t)R * K * topk * topk;
  const size_t ncand = (size_t)R * K * topk;
  std::vector<float> scores(nscore);
  std::vector<int32_t> cand(ncand);
  std::vector<float> realized(ncand, 0.f);
  std::vector<int32_t> tokens(R * K, -1);
  std::vector<float> dlogits((size_t)R * K * V, -INFINITY);
  std::vector<int32_t> cached((size_t)R * K * topk, 0);
  std::vector<int32_t> map(R * K);
  std::vector<int64_t> spos(R * K);
  std::vector<float> tempv(R, temp);
  std::vector<uint64_t> seedv(R, seed);

  uint64_t rng = seed ^ 0x1234;
  for (size_t i = 0; i < nscore; ++i)
    scores[i] = (float)(splitmix64(rng) % 4000) / 1000.0f - 2.0f;
  for (int r = 0; r < R; ++r)
    for (int s = 0; s < K; ++s) {
      std::vector<int> ids(V);
      for (int i = 0; i < V; ++i) ids[i] = i;
      std::shuffle(ids.begin(), ids.end(), std::mt19937_64(seed + r * 31 + s));
      for (int k = 0; k < topk; ++k) cand[(r * K + s) * topk + k] = ids[k];
      map[r * K + s] = r;
      spos[r * K + s] = 200 + r * 1000 + s * 13;
    }

  // CPU reference.
  std::vector<float> cr_real = realized, cr_log = dlogits;
  std::vector<int32_t> cr_tok = tokens, cr_cache = cached;
  SpecPtrs cp;
  cp.walk_scores = scores.data(); cp.cand_ids = cand.data();
  cp.realized_scores = cr_real.data(); cp.draft_tokens = cr_tok.data();
  cp.draft_logits = cr_log.data(); cp.cached_cand = cr_cache.data();
  cp.sample_mapping = map.data(); cp.sample_pos = spos.data();
  cp.temperature = tempv.data(); cp.seeds = seedv.data();
  spec_walk_cpu(sh, cfg, cp);

  // Device.
  DVec<float> dscore(nscore), dreal(ncand), dlog(dlogits.size());
  DVec<int32_t> dcand(ncand), dtok(R * K), dcache(cached.size());
  DVec<int32_t> dmap(R * K);
  DVec<int64_t> dspos(R * K);
  DVec<float> dtemp(R);
  DVec<uint64_t> dseed(R);
  dscore.upload(scores); dcand.upload(cand); dreal.upload(realized);
  dlog.upload(dlogits); dcache.upload(cached); dmap.upload(map);
  dspos.upload(spos); dtemp.upload(tempv); dseed.upload(seedv);

  SpecPtrs dp;
  dp.walk_scores = dscore.d; dp.cand_ids = dcand.d; dp.realized_scores = dreal.d;
  dp.draft_tokens = dtok.d; dp.draft_logits = dlog.d; dp.cached_cand = dcache.d;
  dp.sample_mapping = dmap.d; dp.sample_pos = dspos.d;
  dp.temperature = dtemp.d; dp.seeds = dseed.d;

  launch_dflash2_candidate_walk(sh, cfg, dp, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> g_tok; dtok.download(g_tok);
  std::vector<float> g_real; dreal.download(g_real);
  std::vector<float> g_log; dlog.download(g_log);
  std::vector<int32_t> g_cache; dcache.download(g_cache);

  int local = 0;
  for (size_t i = 0; i < tokens.size(); ++i)
    if (g_tok[i] != cr_tok[i]) { ++local; ++g_bit_diffs; }
  for (size_t i = 0; i < ncand; ++i)
    if (spec_f2u(g_real[i]) != spec_f2u(cr_real[i])) { ++local; ++g_bit_diffs; }
  for (size_t i = 0; i < dlogits.size(); ++i)
    if (spec_f2u(g_log[i]) != spec_f2u(cr_log[i])) { ++local; ++g_bit_diffs; }
  for (size_t i = 0; i < cached.size(); ++i)
    if (g_cache[i] != cr_cache[i]) { ++local; ++g_bit_diffs; }

  CHECK(local == 0);
  if (local)
    std::printf("  walk parity FAIL R=%d K=%d topk=%d V=%d T=%.2f seed=%llu diffs=%d\n",
                R, K, topk, V, temp, (unsigned long long)seed, local);
}

// ---------------------------------------------------------------------------
// Rejection parity
// ---------------------------------------------------------------------------

static void test_rejection_parity(int R, int K, int V, float temp,
                                  uint64_t seed, bool sparse_draft) {
  SpecShape sh{R, K, 8, V, 64, 256};
  SpecStepConfig cfg;
  cfg.num_steps = K;
  cfg.vocab_size = V;
  cfg.has_draft_logits = sparse_draft;

  const size_t nt = (size_t)R * (K + 1) * V;
  std::vector<float> targets(nt);
  std::vector<float> dlogits((size_t)R * K * V, -INFINITY);
  std::vector<int32_t> drafts((size_t)R * K);
  std::vector<int64_t> rpos((size_t)R * (K + 1));
  std::vector<int32_t> map(R * K);
  std::vector<float> tempv(R, temp);
  std::vector<uint64_t> seedv(R);
  std::vector<DeviceSpecState> st0(R);

  uint64_t rng = seed;
  for (size_t i = 0; i < nt; ++i) {
    // Mixed scale logits: sometimes sharp, sometimes near-flat.
    float scale = (splitmix64(rng) % 5 == 0) ? 12.0f : 2.5f;
    targets[i] = (float)(splitmix64(rng) % 10000) / 10000.0f * scale -
                 scale * 0.5f;
  }
  for (int r = 0; r < R; ++r) {
    seedv[r] = seed + r * 1000003ULL;
    st0[r].cur_pos = 500 + r * 17;
    st0[r].bonus_token = 3;
    for (int i = 0; i <= K; ++i)
      rpos[r * (K + 1) + i] = 100000 + r * 5000 + i * 7919;
    for (int f = 0; f < K; ++f) map[r * K + f] = r;
    for (int i = 0; i < K; ++i) {
      if (sparse_draft) {
        // Sparse DFlash2-style row: a few finite candidates, draft one of them.
        int nc = 4 + (splitmix64(rng) % 4);
        int chosen = -1;
        for (int c = 0; c < nc; ++c) {
          int tok = int(splitmix64(rng) % V);
          float val = (float)(splitmix64(rng) % 1000) / 100.0f - 3.0f;
          dlogits[(size_t)r * K * V + i * V + tok] = val;
          if (c == 0) chosen = tok;
        }
        drafts[r * K + i] = chosen;
      } else {
        // One-hot draft: the draft token is a random id; q is implicit one-hot.
        drafts[r * K + i] = int(splitmix64(rng) % V);
      }
    }
  }

  // CPU reference.
  std::vector<int32_t> c_emitted(R * (K + 1), -999), c_cnt(R, 0),
      c_acc(R, 0), c_rej(R, K);
  std::vector<DeviceSpecState> c_st = st0;
  SpecPtrs cp;
  cp.target_logits = targets.data();
  cp.draft_logits = sparse_draft ? dlogits.data() : nullptr;
  cp.draft_tokens_r = drafts.data();
  cp.row_pos = rpos.data();
  cp.emitted = c_emitted.data(); cp.emitted_count = c_cnt.data();
  cp.accepted_drafts = c_acc.data(); cp.rejected_step = c_rej.data();
  cp.temperature = tempv.data(); cp.seeds = seedv.data();
  cp.sample_mapping = map.data(); cp.state = c_st.data();
  spec_rejection_cpu(sh, cfg, cp);

  // Device.
  DVec<float> dt(nt), dq(dlogits.size());
  DVec<int32_t> dd(drafts.size()), de(R * (K + 1)), dc(R), da(R), dr(R);
  DVec<int64_t> drp(rpos.size());
  DVec<int32_t> dmap(R * K);
  DVec<float> dtemp(R);
  DVec<uint64_t> dseed(R);
  DVec<DeviceSpecState> dst(R);
  dt.upload(targets);
  if (sparse_draft) dq.upload(dlogits);
  dd.upload(drafts); drp.upload(rpos); dmap.upload(map);
  dtemp.upload(tempv); dseed.upload(seedv); dst.upload(st0);
  std::vector<int32_t> init_emit(R * (K + 1), -999);
  de.upload(init_emit);

  SpecPtrs dp;
  dp.target_logits = dt.d;
  dp.draft_logits = sparse_draft ? dq.d : nullptr;
  dp.draft_tokens_r = dd.d;
  dp.row_pos = drp.d;
  dp.emitted = de.d; dp.emitted_count = dc.d; dp.accepted_drafts = da.d;
  dp.rejected_step = dr.d; dp.temperature = dtemp.d; dp.seeds = dseed.d;
  dp.sample_mapping = dmap.d; dp.state = dst.d;

  launch_spec_rejection_sample(sh, cfg, dp, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> g_emit, g_cnt, g_acc, g_rej;
  de.download(g_emit); dc.download(g_cnt); da.download(g_acc); dr.download(g_rej);
  std::vector<DeviceSpecState> g_st; dst.download(g_st);

  int local = 0;
  for (size_t i = 0; i < c_emitted.size(); ++i)
    if (g_emit[i] != c_emitted[i]) { ++local; ++g_bit_diffs; }
  for (int r = 0; r < R; ++r) {
    if (g_cnt[r] != c_cnt[r]) { ++local; ++g_bit_diffs; }
    if (g_acc[r] != c_acc[r]) { ++local; ++g_bit_diffs; }
    if (g_rej[r] != c_rej[r]) { ++local; ++g_bit_diffs; }
    if (g_st[r].num_accepted != c_st[r].num_accepted ||
        g_st[r].num_rejected != c_st[r].num_rejected ||
        g_st[r].bonus_token != c_st[r].bonus_token) {
      ++local; ++g_bit_diffs;
    }
  }
  CHECK(local == 0);
  if (local)
    std::printf("  rejection FAIL R=%d K=%d V=%d T=%.2f sparse=%d seed=%llu diffs=%d\n",
                R, K, V, temp, sparse_draft, (unsigned long long)seed, local);
}

static void test_prepare_parity() {
  const int R = 3, K = 8, ctx = 40;
  SpecShape sh{R, K, 8, 256, ctx, 512};
  SpecStepConfig cfg;
  cfg.num_steps = K;
  cfg.mask_token_id = 31;
  std::vector<int32_t> ctx_in(R * ctx), ctx_out(R * ctx, 0);
  std::vector<int32_t> suffix(R);
  std::vector<int32_t> bonus(R), anchor(R);
  std::vector<DeviceSpecState> st(R);
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < ctx; ++j) ctx_in[r * ctx + j] = 10 + j;
    suffix[r] = 2 + r;
    bonus[r] = 70 + r;
    anchor[r] = 80 + r;
    st[r].cur_pos = 200 + r * 10;
  }
  std::vector<int32_t> qid(R * K), qslot(R * K);
  std::vector<int64_t> qpos(R * K), spos(R * K), rpos(R * (K + 1));
  std::vector<int32_t> smap(R * K);

  SpecPtrs cp;
  cp.in_ctx_slots = ctx_in.data(); cp.out_ctx_slots = ctx_out.data();
  cp.suffix_rejected = suffix.data(); cp.bonus = bonus.data();
  cp.anchor = anchor.data(); cp.query_ids = qid.data();
  cp.query_pos = qpos.data(); cp.query_slots = qslot.data();
  cp.sample_pos = spos.data(); cp.sample_mapping = smap.data();
  cp.row_pos = rpos.data(); cp.state = st.data();
  spec_prepare_cpu(sh, cfg, cp);

  // Device.
  DVec<int32_t> dci(ctx_in.size()), dco(ctx_out.size()), dsuf(R), dbon(R),
      dan(R), dqid(R * K), dqsl(R * K), dsmap(R * K);
  DVec<int64_t> dqpos(R * K), dspos(R * K), drpos(R * (K + 1));
  DVec<DeviceSpecState> dst(R);
  dci.upload(ctx_in); dsuf.upload(suffix); dbon.upload(bonus); dan.upload(anchor);
  dst.upload(st);
  SpecPtrs dp;
  dp.in_ctx_slots = dci.d; dp.out_ctx_slots = dco.d; dp.suffix_rejected = dsuf.d;
  dp.bonus = dbon.d; dp.anchor = dan.d; dp.query_ids = dqid.d;
  dp.query_pos = dqpos.d; dp.query_slots = dqsl.d; dp.sample_pos = dspos.d;
  dp.sample_mapping = dsmap.d; dp.row_pos = drpos.d; dp.state = dst.d;
  launch_dflash_prepare_inputs(sh, cfg, dp, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> g_co, g_qid, g_qsl, g_smap;
  std::vector<int64_t> g_qpos, g_spos, g_rpos;
  dco.download(g_co); dqid.download(g_qid); dqsl.download(g_qsl);
  dsmap.download(g_smap); dqpos.download(g_qpos); dspos.download(g_spos);
  drpos.download(g_rpos);

  int diffs = 0;
  for (size_t i = 0; i < ctx_out.size(); ++i)
    if (g_co[i] != ctx_out[i]) ++diffs;
  for (size_t i = 0; i < qid.size(); ++i) {
    if (g_qid[i] != qid[i]) ++diffs;
    if (g_qsl[i] != qslot[i]) ++diffs;
    if (g_smap[i] != smap[i]) ++diffs;
  }
  for (size_t i = 0; i < qpos.size(); ++i) {
    if (g_qpos[i] != qpos[i]) ++diffs;
    if (g_spos[i] != spos[i]) ++diffs;
  }
  for (size_t i = 0; i < rpos.size(); ++i)
    if (g_rpos[i] != rpos[i]) ++diffs;
  CHECK(diffs == 0);
  g_bit_diffs += diffs;
}

// ---------------------------------------------------------------------------
// End-to-end graph recurrence + latency
// ---------------------------------------------------------------------------

struct LoopLab {
  static constexpr int R = 1, K = 8, TK = 8, V = 256, CTX = 64, CAP = 1024;
  SpecShape sh{R, K, TK, V, CTX, CAP};
  SpecStepConfig cfg;

  std::vector<float> scores;
  std::vector<int32_t> cand;
  std::vector<float> targets;

  // Host-side evolving state for the CPU golden.
  std::vector<float> h_dlog;
  std::vector<int32_t> h_cache;
  std::vector<int32_t> h_hist;
  std::vector<int32_t> h_ctx_in;
  std::vector<int32_t> h_ctx_out;
  std::vector<DeviceSpecState> h_st;
  std::vector<SpecAcceptanceStats> h_stats;
  std::vector<int32_t> h_suffix;

  // Device buffers.
  DVec<int32_t> d_ctx_in, d_ctx_out;
  DVec<float> d_score, d_real, d_dlog, d_target;
  DVec<int32_t> d_cand, d_tok, d_cache, d_hist, d_suffix, d_qid, d_qsl,
      d_smap, d_emit, d_cnt, d_acc, d_rej;
  DVec<int64_t> d_qpos, d_spos, d_rpos;
  DVec<float> d_temp;
  DVec<uint64_t> d_seed;
  DVec<DeviceSpecState> d_st;
  DVec<SpecAcceptanceStats> d_stats;

  LoopLab()
      : d_ctx_in(R * CTX), d_ctx_out(R * CTX),
        d_score((size_t)R * K * TK * TK), d_real((size_t)R * K * TK),
        d_dlog((size_t)R * K * V), d_target((size_t)R * (K + 1) * V),
        d_cand((size_t)R * K * TK), d_tok(R * K),
        d_cache((size_t)R * K * TK), d_hist(R * CAP), d_suffix(R),
        d_qid(R * K), d_qsl(R * K), d_smap(R * K),
        d_emit(R * (K + 1)), d_cnt(R), d_acc(R), d_rej(R),
        d_qpos(R * K), d_spos(R * K), d_rpos(R * (K + 1)), d_temp(R),
        d_seed(R), d_st(R), d_stats(R) {
    scores.resize((size_t)R * K * TK * TK);
    cand.resize((size_t)R * K * TK);
    targets.resize((size_t)R * (K + 1) * V);
    h_dlog.assign((size_t)R * K * V, -INFINITY);
    h_cache.assign((size_t)R * K * TK, 0);
    h_hist.assign(R * CAP, -1);
    h_ctx_in.assign(R * CTX, 0);
    h_ctx_out.assign(R * CTX, 0);
    for (int j = 0; j < CTX; ++j) h_ctx_in[j] = 1000 + j;
    h_st.assign(R, DeviceSpecState{});
    h_stats.assign(R, SpecAcceptanceStats{});
    h_suffix.assign(R, 0);

    cfg.num_steps = K;
    cfg.top_k = TK;
    cfg.vocab_size = V;
    cfg.ctx_capacity = CTX;
    cfg.ring_capacity = CAP;
    cfg.mask_token_id = 0;
    cfg.stop_token_id = -1;
    cfg.max_tokens = 1 << 30;
    cfg.has_draft_logits = true;
    init_fixed_inputs();
    reset();
  }

  void init_fixed_inputs() {
    uint64_t rng = 0xC0FFEE;
    for (auto& x : scores)
      x = (float)(splitmix64(rng) % 3000) / 1000.0f - 1.5f;
    for (int s = 0; s < K; ++s) {
      std::vector<int> ids(V);
      for (int i = 0; i < V; ++i) ids[i] = i;
      std::shuffle(ids.begin(), ids.end(), std::mt19937_64(1000 + s));
      for (int k = 0; k < TK; ++k) cand[s * TK + k] = ids[k];
    }
    for (auto& x : targets) {
      float scale = (splitmix64(rng) % 6 == 0) ? 10.0f : 2.0f;
      x = (float)(splitmix64(rng) % 10000) / 10000.0f * scale - scale * 0.5f;
    }
  }

  void reset() {
    h_dlog.assign((size_t)R * K * V, -INFINITY);
    h_cache.assign((size_t)R * K * TK, 0);
    h_hist.assign(R * CAP, -1);
    h_st.assign(R, DeviceSpecState{});
    h_stats.assign(R, SpecAcceptanceStats{});
    h_suffix.assign(R, 0);
    h_st[0].cur_pos = 64;
    h_st[0].ctx_len = 64;
    h_st[0].bonus_token = 11;
    h_st[0].lease_remaining = 1000;

    d_score.upload(scores);
    d_cand.upload(cand);
    d_target.upload(targets);
    d_dlog.upload(h_dlog);
    d_cache.upload(h_cache);
    d_hist.upload(h_hist);
    d_ctx_in.upload(h_ctx_in);
    d_ctx_out.upload(h_ctx_out);
    d_suffix.upload(h_suffix);
    d_st.upload(h_st);
    d_stats.upload(h_stats);
    std::vector<float> temp(R, 0.6f);
    std::vector<uint64_t> seed(R, 0x77AA11);
    d_temp.upload(temp);
    d_seed.upload(seed);
    std::vector<int32_t> neg(R * (K + 1), -1);
    d_emit.upload(neg);
    std::vector<int32_t> zero(R, 0);
    d_cnt.upload(zero); d_acc.upload(zero); d_rej.upload(zero);
    d_real.upload(std::vector<float>((size_t)R * K * TK, 0.f));
    d_tok.upload(std::vector<int32_t>(R * K, 0));
    d_qid.upload(std::vector<int32_t>(R * K, 0));
    d_qsl.upload(std::vector<int32_t>(R * K, 0));
    d_smap.upload(std::vector<int32_t>(R * K, 0));
    d_qpos.upload(std::vector<int64_t>(R * K, 0));
    d_spos.upload(std::vector<int64_t>(R * K, 0));
    d_rpos.upload(std::vector<int64_t>(R * (K + 1), 0));
  }

  // Full host golden cycle with its own scratch vectors.
  void host_cycle(std::vector<float>& real, std::vector<int32_t>& tok,
                  std::vector<int32_t>& qid, std::vector<int32_t>& qsl,
                  std::vector<int64_t>& qpos, std::vector<int64_t>& spos,
                  std::vector<int32_t>& smap, std::vector<int64_t>& rpos,
                  std::vector<int32_t>& emit, std::vector<int32_t>& cnt,
                  std::vector<int32_t>& acc, std::vector<int32_t>& rej,
                  const std::vector<float>& temp,
                  const std::vector<uint64_t>& seed) {
    SpecPtrs p;
    p.in_ctx_slots = h_ctx_in.data();
    p.out_ctx_slots = h_ctx_out.data();
    p.suffix_rejected = h_suffix.data();
    p.query_ids = qid.data(); p.query_pos = qpos.data();
    p.query_slots = qsl.data(); p.sample_pos = spos.data();
    p.sample_mapping = smap.data(); p.row_pos = rpos.data();
    p.walk_scores = scores.data(); p.cand_ids = cand.data();
    p.realized_scores = real.data(); p.draft_tokens = tok.data();
    p.draft_logits = h_dlog.data(); p.cached_cand = h_cache.data();
    p.target_logits = targets.data(); p.draft_tokens_r = tok.data();
    p.emitted = emit.data(); p.emitted_count = cnt.data();
    p.accepted_drafts = acc.data(); p.rejected_step = rej.data();
    p.history = h_hist.data(); p.state = h_st.data(); p.stats = h_stats.data();
    p.temperature = temp.data(); p.seeds = seed.data();
    spec_prepare_cpu(sh, cfg, p);
    spec_walk_cpu(sh, cfg, p);
    spec_rejection_cpu(sh, cfg, p);
    spec_commit_cpu(sh, cfg, p);
  }

  SpecPtrs device_ptrs() {
    SpecPtrs p;
    p.in_ctx_slots = d_ctx_in.d;
    p.out_ctx_slots = d_ctx_out.d;
    p.suffix_rejected = d_suffix.d;
    p.query_ids = d_qid.d; p.query_pos = d_qpos.d; p.query_slots = d_qsl.d;
    p.sample_pos = d_spos.d; p.sample_mapping = d_smap.d; p.row_pos = d_rpos.d;
    p.walk_scores = d_score.d; p.cand_ids = d_cand.d;
    p.realized_scores = d_real.d; p.draft_tokens = d_tok.d;
    p.draft_logits = d_dlog.d; p.cached_cand = d_cache.d;
    p.target_logits = d_target.d; p.draft_tokens_r = d_tok.d;
    p.emitted = d_emit.d; p.emitted_count = d_cnt.d;
    p.accepted_drafts = d_acc.d; p.rejected_step = d_rej.d;
    p.history = d_hist.d; p.state = d_st.d; p.stats = d_stats.d;
    p.temperature = d_temp.d; p.seeds = d_seed.d;
    return p;
  }

  void launch_all(cudaStream_t s) {
    SpecPtrs p = device_ptrs();
    launch_dflash_prepare_inputs(sh, cfg, p, s);
    launch_dflash2_candidate_walk(sh, cfg, p, s);
    launch_spec_rejection_sample(sh, cfg, p, s);
    launch_spec_post_update_and_commit(sh, cfg, p, s);
  }
};

static void test_eager_recurrence() {
  std::printf("[parity] eager 100-cycle CPU-vs-GPU recurrence (T=0.6)\n");
  LoopLab lab;
  const int CYC = 100;
  std::vector<float> temp(1, 0.6f);
  std::vector<uint64_t> seed(1, 0x77AA11);

  // Host scratch.
  std::vector<float> real(LoopLab::R * LoopLab::K * LoopLab::TK, 0.f);
  std::vector<int32_t> tok(LoopLab::R * LoopLab::K, 0);
  std::vector<int32_t> qid(LoopLab::R * LoopLab::K), qsl(LoopLab::R * LoopLab::K);
  std::vector<int64_t> qpos(LoopLab::R * LoopLab::K), spos(LoopLab::R * LoopLab::K);
  std::vector<int32_t> smap(LoopLab::R * LoopLab::K);
  std::vector<int64_t> rpos(LoopLab::R * (LoopLab::K + 1));
  std::vector<int32_t> emit(LoopLab::R * (LoopLab::K + 1)), cnt(1), acc(1), rej(1);

  int diffs = 0;
  for (int c = 0; c < CYC; ++c) {
    lab.host_cycle(real, tok, qid, qsl, qpos, spos, smap, rpos, emit, cnt, acc,
                   rej, temp, seed);
    lab.launch_all(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> g_emit, g_cnt, g_acc;
    lab.d_emit.download(g_emit); lab.d_cnt.download(g_cnt);
    lab.d_acc.download(g_acc);
    std::vector<DeviceSpecState> g_st; lab.d_st.download(g_st);

    if (g_cnt[0] != cnt[0] || g_acc[0] != acc[0]) {
      ++diffs;
      if (diffs <= 5)
        std::printf("  cycle %d count g=%d cpu=%d acc g=%d cpu=%d\n", c,
                    g_cnt[0], cnt[0], g_acc[0], acc[0]);
    }
    for (int j = 0; j < cnt[0]; ++j)
      if (g_emit[j] != emit[j]) {
        ++diffs;
        if (diffs <= 5)
          std::printf("  cycle %d emit[%d] g=%d cpu=%d\n", c, j, g_emit[j],
                      emit[j]);
      }
    if (g_st[0].cur_pos != lab.h_st[0].cur_pos ||
        g_st[0].bonus_token != lab.h_st[0].bonus_token ||
        g_st[0].epoch != lab.h_st[0].epoch) {
      ++diffs;
      if (diffs <= 5)
        std::printf("  cycle %d state mismatch\n", c);
    }
  }
  CHECK(diffs == 0);
  g_bit_diffs += diffs;
  std::printf("  eager recurrence diffs=%d final cur_pos=%lld epoch=%u\n",
              diffs, (long long)lab.h_st[0].cur_pos, lab.h_st[0].epoch);
}

static float test_graph_replay_and_benchmark() {
  std::printf("[graph] capture + 100 replays + latency\n");
  LoopLab lab;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // Warmup one eager cycle before capture.
  lab.launch_all(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  lab.reset();

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  lab.launch_all(stream);
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

  // A few warmup replays, then reset to the identical initial state.
  for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  lab.reset();

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  const int REPLAYS = 100;
  CUDA_CHECK(cudaEventRecord(ev0, stream));
  for (int i = 0; i < REPLAYS; ++i)
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaEventRecord(ev1, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  float us_per = ms * 1000.0f / REPLAYS;

  // CPU golden for exactly 100 cycles.
  std::vector<float> temp(1, 0.6f);
  std::vector<uint64_t> seed(1, 0x77AA11);
  std::vector<float> real(LoopLab::R * LoopLab::K * LoopLab::TK, 0.f);
  std::vector<int32_t> tok(LoopLab::R * LoopLab::K, 0);
  std::vector<int32_t> qid(LoopLab::R * LoopLab::K), qsl(LoopLab::R * LoopLab::K);
  std::vector<int64_t> qpos(LoopLab::R * LoopLab::K), spos(LoopLab::R * LoopLab::K);
  std::vector<int32_t> smap(LoopLab::R * LoopLab::K);
  std::vector<int64_t> rpos(LoopLab::R * (LoopLab::K + 1));
  std::vector<int32_t> emit(LoopLab::R * (LoopLab::K + 1)), cnt(1), acc(1), rej(1);
  for (int c = 0; c < REPLAYS; ++c)
    lab.host_cycle(real, tok, qid, qsl, qpos, spos, smap, rpos, emit, cnt, acc,
                   rej, temp, seed);

  std::vector<DeviceSpecState> g_st; lab.d_st.download(g_st);
  std::vector<int32_t> g_hist; lab.d_hist.download(g_hist);
  std::vector<SpecAcceptanceStats> g_stats; lab.d_stats.download(g_stats);

  int diffs = 0;
  if (g_st[0].cur_pos != lab.h_st[0].cur_pos) ++diffs;
  if (g_st[0].epoch != lab.h_st[0].epoch) ++diffs;
  if (g_st[0].bonus_token != lab.h_st[0].bonus_token) ++diffs;
  if (g_st[0].num_accepted != lab.h_st[0].num_accepted ||
      g_st[0].num_rejected != lab.h_st[0].num_rejected)
    ++diffs;
  if (g_stats[0].rounds != lab.h_stats[0].rounds) ++diffs;
  // Compare every committed logical position at its ring slot (both sides use
  // the same modulo mapping), covering wraparound within the window.
  const int64_t start_pos = 64;
  const int64_t end_pos = lab.h_st[0].cur_pos;
  for (int64_t L = start_pos; L < end_pos; ++L) {
    int slot = static_cast<int>(L % LoopLab::CAP);
    if (g_hist[slot] != lab.h_hist[slot]) ++diffs;
  }
  CHECK(diffs == 0);
  g_bit_diffs += diffs;

  std::printf("  graph 100 replays parity diffs=%d  %.3f us/replay (total %.3f ms)\n",
              diffs, us_per, ms);
  CHECK(us_per < 25.0f);

  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  return us_per;
}

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device %d: %s sm_%d%d, %.1f GB\n", dev, prop.name, prop.major,
              prop.minor, prop.totalGlobalMem / 1e9);
  // Honor the exclusive GPU selection passed via CUDA_VISIBLE_DEVICES.
  CUDA_CHECK(cudaSetDevice(0));

  test_primitive_bits();
  test_prepare_parity();

  // DFlash2 walk parity across greedy and the two required temperatures.
  int walk_cases = 0;
  for (float T : {0.0f, 0.6f, 1.0f}) {
    for (int K : {4, 8}) {
      for (int tk : {5, 8}) {
        test_walk_parity(2, K, tk, 128, T, 0x1000 + walk_cases * 17);
        ++walk_cases;
      }
    }
  }

  // Rejection parity: greedy + T=0.6/1.0, sparse and one-hot drafts, several V.
  int rej_cases = 0;
  for (float T : {0.0f, 0.6f, 1.0f}) {
    for (int V : {33, 256, 1000}) {
      for (bool sparse : {true, false}) {
        test_rejection_parity(3, 8, V, T, 0x2000 + rej_cases * 101, sparse);
        ++rej_cases;
      }
    }
  }
  // Extra K shapes and seeds for the required temperatures.
  for (uint64_t s = 1; s <= 8; ++s) {
    test_rejection_parity(1, 4, 512, 0.6f, 0x3000 + s, true);
    test_rejection_parity(1, 12, 512, 1.0f, 0x4000 + s, true);
  }

  test_eager_recurrence();
  float us = test_graph_replay_and_benchmark();

  std::printf("\n==== spec_decode SM90 summary ====\n");
  std::printf("checks=%d failures=%d bit_diffs=%d latency=%.3f us/replay\n",
              g_checks, g_failures, g_bit_diffs, us);
  if (g_failures || g_bit_diffs) {
    std::printf("RESULT: FAIL\n");
    return 1;
  }
  std::printf("RESULT: PASS (bitwise GPU==CPU, 100 graph replays, <25us)\n");
  return 0;
}
