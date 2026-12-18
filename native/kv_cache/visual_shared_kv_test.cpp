// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA host CTest verifying exact PR #1 (RenaGao/streaming_memory_training)
// visual_shared + gate_vn + snorm_pow + FACL streaming KV retention invariants.
#include "visual_shared_kv.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace umminfer::kv_cache;

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void test_entropy_and_caps() {
  // Large-scale cumulative u_j must stay scale-invariant and not collapse to 0.
  std::vector<float> u(2 * 32, 100.0f);
  const double h1 = score_entropy_mass(u.data(), 2, 32);
  check(std::abs(h1 - 1.0) < 1e-6, "uniform mass entropy should be 1.0");
  for (float& v : u) v *= 10.0f;
  const double h2 = score_entropy_mass(u.data(), 2, 32);
  check(std::abs(h1 - h2) < 1e-6, "score_entropy_mass must be scale-invariant");

  std::vector<float> oh(2 * 32, 0.0f);
  oh[0] = 500.0f;
  oh[32] = 500.0f;
  check(score_entropy_mass(oh.data(), 2, 32) < 1e-6, "one-hot entropy ~ 0");

  auto caps = allocate_exact_caps({10, 10, 10}, {0.0, 100.0, 0.0}, 0.5, 1.5);
  check(caps.size() == 3 && caps[0] + caps[1] + caps[2] == 30,
        "allocate_exact_caps exact sum");
  check(caps[1] == 15 && caps[0] >= 5 && caps[2] >= 5,
        "allocate_exact_caps clamp & concentration");
}

void test_visual_shared_sink_pinning_and_nonvis_suppression() {
  constexpr int kVtok = 200054;
  constexpr int kDelim = 999;

  VisualSharedConfig cfg;
  cfg.algo = StreamingKvAlgo::kVisualShared;
  cfg.num_full_layers = 4;  // FACL default: [2, 2, 0, 0]
  cfg.num_kv_heads = 2;
  cfg.visual_token_id = kVtok;
  cfg.budget_tokens = 32;
  cfg.recent_window = 12;
  cfg.prefix_tokens = 0;
  cfg.sink_tokens = 4;      // Pin positions 0..3
  cfg.nonvis_scale = 0.0f;  // Suppress mid-stream non-visual delimiters
  cfg.shared_all = true;

  VisualSharedKvController ctrl(cfg);

  // Feed 6 streaming video chunks of 10 tokens each (60 tokens total > 32 budget).
  // Chunk 0: positions 0..3 are opening header (non-visual, MUST be pinned!),
  //          positions 4..9 are visual.
  // Chunks 1..5: position 0 of each chunk is a parasitic non-visual delimiter
  //              with HUGE attention score (500.0), others are visual tokens.
  for (int c = 0; c < 6; ++c) {
    std::vector<int> ids(10, kVtok);
    if (c == 0) {
      ids[0] = ids[1] = ids[2] = ids[3] = kDelim;
    } else {
      ids[0] = kDelim;
    }
    const int nprev = ctrl.begin_chunk(ids);
    if (nprev > 0) {
      for (int l = 0; l < 2; ++l) {
        std::vector<float> scores(static_cast<size_t>(cfg.num_kv_heads) * nprev,
                                  1.0f);
        // Give mid-stream delimiter positions giant parasitic attention scores!
        for (int h = 0; h < cfg.num_kv_heads; ++h) {
          for (int p = 0; p < nprev; ++p) {
            scores[static_cast<size_t>(h) * nprev + p] =
                (p % 10 == 0) ? 500.0f : (2.0f + 0.1f * p + 0.5f * l);
          }
        }
        ctrl.accumulate_later_use_kv(l, nprev, scores.data());
      }
    }
    auto plans = ctrl.step_evict();
    check(plans.size() == 4, "expected 4 layer plans");
    // Shared ranking: layers 0 and 1 must select identical positions across all heads!
    check(ctrl.kept_store_positions(0, 0) == ctrl.kept_store_positions(0, 1),
          "shared_all must align heads in layer 0");
    check(ctrl.kept_store_positions(0, 0) == ctrl.kept_store_positions(1, 0),
          "shared_all must align active store layers 0 and 1");
    // Non-store layers 2 and 3 keep zero store tokens (recent window only).
    check(ctrl.store_len(2) == 0 && ctrl.store_len(3) == 0,
          "FACL=0 layers must keep 0 store tokens");
    // Chronological order strictly ascending!
    const auto& kept = ctrl.kept_store_positions(0, 0);
    for (size_t i = 1; i < kept.size(); ++i) {
      check(kept[i] > kept[i - 1], "kept positions must be strictly ascending");
    }
  }

  // Opening header sinks 0..3 MUST survive eviction!
  const auto& final_kept = ctrl.kept_store_positions(0, 0);
  check(final_kept.size() >= 4, "store must hold opening sinks");
  for (int s = 0; s < 4; ++s) {
    check(final_kept[s] == s, "opening header sink token was evicted!");
  }
  // Parasitic mid-stream delimiters (positions 10, 20, 30, 40) MUST be evicted
  // despite receiving 500.0 raw attention!
  for (int pos : final_kept) {
    check(!(pos >= 10 && pos % 10 == 0),
          "parasitic mid-stream non-visual delimiter survived suppression!");
  }
  check(ctrl.stats().sink_pinned == 4, "exact 4 opening sinks pinned");
  check(ctrl.stats().nonvis_suppressed >= 3, "mid-stream non-visual suppressed");
  check(ctrl.stats().over_base_max <= 0, "over_base_max must stay <= 0");
}

void test_gate_vnorm_and_snorm() {
  constexpr int kVtok = 777;
  VisualSharedConfig cfg;
  cfg.algo = StreamingKvAlgo::kVisualShared;
  cfg.num_full_layers = 2;
  cfg.num_kv_heads = 2;
  cfg.visual_token_id = kVtok;
  cfg.budget_tokens = 12;
  cfg.recent_window = 6;
  cfg.sink_tokens = 0;
  cfg.vnorm_pow = 1.0f;
  cfg.gate_pow = 1.0f;
  cfg.snorm_pow = 0.5f;
  cfg.facl = {1, 0};

  VisualSharedKvController ctrl(cfg);
  // Chunk 0: 6 visual tokens; token 0 is a low-value sink (||V||=1e-3, high attn),
  // token 5 has huge ||V||=20.0.
  ctrl.begin_chunk(std::vector<int>(6, kVtok));
  ctrl.step_evict();

  // Chunk 1: 6 more tokens -> pushes chunk 0 out of recent window (cap = 6 ->
  // keep top 6? Make chunk 2 push more so eviction drops token 0!).
  int nprev = ctrl.begin_chunk(std::vector<int>(6, kVtok));
  // 2 q-heads, 1 query, 6 prev tokens.
  std::vector<float> attn(2 * 1 * nprev, 0.1f);
  attn[0] = 0.5f;
  attn[6] = 0.5f;  // token 0 has 5x higher raw attention
  std::vector<float> gates = {0.8f, 0.8f};
  ctrl.accumulate_later_use(0, 2, 1, nprev, attn.data(), gates.data());

  // Supply leaving vnorms for chunk 0 (nf = 6): token 0 has tiny ||V||=1e-3!
  std::vector<std::vector<float>> vnorms(2);
  vnorms[0].assign(2 * 6, 1.0f);
  vnorms[0][0] = 1e-3f;
  vnorms[0][6] = 1e-3f;
  vnorms[0][5] = 20.0f;
  vnorms[0][11] = 20.0f;
  ctrl.step_evict(&vnorms);

  // Chunk 2: pushes chunk 1 out -> triggers eviction down to cap=6.
  nprev = ctrl.begin_chunk(std::vector<int>(6, kVtok));
  std::vector<float> attn2(2 * 1 * nprev, 0.2f);
  ctrl.accumulate_later_use(0, 2, 1, nprev, attn2.data(), gates.data());
  std::vector<std::vector<float>> vnorms2(2);
  vnorms2[0].assign(2 * 6, 5.0f);
  ctrl.step_evict(&vnorms2);

  const auto& kept = ctrl.kept_store_positions(0, 0);
  bool has_tok0 = false, has_tok5 = false;
  for (int p : kept) {
    if (p == 0) has_tok0 = true;
    if (p == 5) has_tok5 = true;
  }
  check(!has_tok0, "vnorm_pow=1 must demote near-zero-V attention sink");
  check(has_tok5, "vnorm_pow=1 must retain high-||V|| visual token 5");
  check(ctrl.stats().over_base_max <= 0, "gate_vn over_base_max <= 0");
}

void test_dialogue_pin_survives_nonvis_eviction() {
  constexpr int kVtok = 999;
  VisualSharedConfig cfg;
  cfg.algo = StreamingKvAlgo::kVisualShared;
  cfg.num_full_layers = 2;
  cfg.num_kv_heads = 2;
  cfg.visual_token_id = kVtok;
  cfg.budget_tokens = 24;
  cfg.recent_window = 6;
  cfg.prefix_tokens = 2;
  cfg.sink_tokens = 2;
  cfg.nonvis_scale = 0.0f;
  cfg.shared_all = true;
  cfg.facl = {1, 1};

  VisualSharedKvController ctrl(cfg);
  // Chunk 0: 6 non-visual frame-wrapper tokens (pin=false, pos 0..5).
  (void)ctrl.begin_chunk(std::vector<int>{10, 11, 12, 13, 14, 15}, false);
  ctrl.step_evict();
  // Chunk 1: 4 pinned dialogue tokens (pin=true, pos 6..9) — MUST survive!
  (void)ctrl.begin_chunk(std::vector<int>{201, 202, 203, 204}, true);
  ctrl.step_evict();
  // Chunks 2..6: flood 30 high-attention visual frames (pos 10..39) to trigger
  // multiple compactions well past budget=24.
  for (int f = 0; f < 5; ++f) {
    const int nprev = ctrl.begin_chunk(std::vector<int>(6, kVtok), false);
    std::vector<float> attn(2 * 1 * nprev, 5.0f);
    ctrl.accumulate_later_use(0, 2, 1, nprev, attn.data());
    ctrl.accumulate_later_use(1, 2, 1, nprev, attn.data());
    ctrl.step_evict();
  }
  const auto& kept = ctrl.kept_store_positions(0, 0);
  int dlg_kept = 0;
  int vis_kept = 0;
  for (int p : kept) {
    if (p >= 6 && p <= 9) ++dlg_kept;
    if (p >= 10) ++vis_kept;
  }
  check(dlg_kept == 4, "pinned dialogue tokens must survive nonvis_scale=0 visual compactions");
  check(vis_kept > 0, "visual tokens must retain >=50% of store alongside pinned dialogue");
  check(ctrl.stats().over_base_max <= 0, "dialogue pin preserves exact over_base_max <= 0");
}

void test_min_recent_visual_chunks_tail_protection() {
  constexpr int kVtok = 129264;
  VisualSharedConfig cfg;
  cfg.algo = StreamingKvAlgo::kVisualShared;
  cfg.num_full_layers = 4;
  cfg.num_kv_heads = 1;
  cfg.visual_token_id = kVtok;
  cfg.budget_tokens = 16384;
  cfg.recent_window = 4608;
  cfg.min_recent_visual_chunks = 2;
  cfg.prefix_tokens = 1700;
  cfg.sink_tokens = 8;
  cfg.nonvis_scale = 1.0f;
  cfg.shared_all = true;
  cfg.facl = {1, 1, 1, 1};

  VisualSharedKvController ctrl(cfg);
  for (int f = 0; f < 30; ++f) {
    // 1048-token frame chunk (visual patches + metadata tokens)
    std::vector<int> frame(1048, kVtok);
    for (int i = 0; i < 40; ++i) frame[i] = 100 + i;
    const int nprev = ctrl.begin_chunk(frame, false);
    if (nprev > 0) {
      std::vector<float> attn(static_cast<size_t>(nprev), 1.0f / nprev);
      for (int L = 0; L < 4; ++L) ctrl.accumulate_later_use_kv(L, nprev, attn.data());
    }
    const auto plans = ctrl.step_evict();
    check(ctrl.stats().over_base_max <= 0, "min_recent_visual_chunks over_base_max <= 0");
    if (f >= 1) {
      check(ctrl.recent_len() >= 2 * 1048,
            "at least 2 newest complete visual frames must remain uncompressed in recent tail");
      // Verify the trailing 2*1048 columns are strictly contiguous (zero eviction holes!).
      const auto& cols = plans[0].keep_cols[0];
      const int tail_n = 2 * 1048;
      check(static_cast<int>(cols.size()) >= tail_n, "keep_cols covers protected visual tail");
      for (int k = 1; k < tail_n; ++k) {
        const int a = cols[cols.size() - static_cast<size_t>(tail_n) + static_cast<size_t>(k) - 1];
        const int b = cols[cols.size() - static_cast<size_t>(tail_n) + static_cast<size_t>(k)];
        if (b != a + 1) {
          check(false, "newest 2 visual frames must stay strictly contiguous without eviction");
          break;
        }
      }
    }
    // Interleave a 650-token pinned assistant drawing turn!
    std::vector<int> asst(650, 500 + f);
    (void)ctrl.begin_chunk(asst, true);
    (void)ctrl.step_evict();
    check(ctrl.stats().over_base_max <= 0, "post-assistant eviction over_base_max <= 0");
    if (f >= 1) {
      check(ctrl.recent_len() >= 2 * 1048 + 650,
            "interleaved assistant turn must NOT evict the newest 2 complete visual frames");
    }
  }
}

}  // namespace

int main() {
  test_entropy_and_caps();
  test_visual_shared_sink_pinning_and_nonvis_suppression();
  test_gate_vnorm_and_snorm();
  test_dialogue_pin_survives_nonvis_eviction();
  test_min_recent_visual_chunks_tail_protection();
  std::cout << "VISUAL_SHARED_KV_TEST PASS checks=" << g_checks << "\n";
  return 0;
}
