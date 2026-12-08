// SPDX-License-Identifier: Apache-2.0
// Pure C++20 host unit tests for Inkling-2-Mini PagedAttention + SWA(1024)
// ring eviction, FP8 E4M3 KV codecs, PrefixCache split/LCP logic, and P3b
// hot-reload SHA-256 + CudaGraphGuard / TwoPhaseCommitMachine invariants.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "inkling2/inkling2_hotload.hpp"
#include "inkling2/inkling2_kv_layout.hpp"
#include "umminfer/native/hot_reload_abi.hpp"

using namespace umminfer::inkling2;
using namespace umminfer::native_hot_reload;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static void test_kv_ring_layout_and_vram() {
  // 1. max_seq = 4096 -> 8 full slots * 256 pages + 40 SWA slots * 64 pages = 4608 pages.
  const auto l4k = KvRingLayout::build(4096);
  CHECK(l4k.full_slot_count == 8);
  CHECK(l4k.swa_slot_count == 40);
  CHECK(l4k.block_table_stride == 256);
  CHECK(l4k.total_pages == 4608);
  CHECK(l4k.total_positions == 4608u * 16u);
  CHECK(l4k.bf16_kv_bytes() == 4608u * 16u * 1024u * 4u);  // 288 MiB
  CHECK(l4k.linear_bf16_kv_bytes() == 48u * 4096u * 1024u * 4u);  // 768 MiB
  // 288 / 768 = 0.375 -> 62.5% savings for BF16 paged ring.
  CHECK(l4k.bf16_kv_bytes() * 8u == l4k.linear_bf16_kv_bytes() * 3u);
  // FP8 KV: 144 MiB data + 4.5 MiB scales = 148.5 MiB (< 20% of linear BF16!).
  CHECK(l4k.fp8_kv_bytes() == 4608u * 16u * (1024u * 2u + 8u * 4u * 2u));
  CHECK(l4k.fp8_kv_bytes() * 5u < l4k.linear_bf16_kv_bytes());

  // Verify exact full-slot positions: layers 5, 11, 17, 23 across 3 loop passes.
  int full_seen = 0;
  int swa_seen = 0;
  for (int s = 0; s < kKvTotalSlots; ++s) {
    if (is_full_slot(s)) {
      CHECK(l4k.slot_blocks[s] == 256);
      CHECK(l4k.slot_mask[s] == 0);
      CHECK(l4k.swa_ordinal[s] == -1);
      ++full_seen;
    } else {
      CHECK(l4k.slot_blocks[s] == 64);
      CHECK(l4k.slot_mask[s] == 1023);
      CHECK(l4k.swa_ordinal[s] == swa_seen);
      ++swa_seen;
    }
  }
  CHECK(full_seen == 8);
  CHECK(swa_seen == 40);

  // Verify default block table covers every page [0..total_pages-1] exactly once.
  const auto bt = l4k.build_default_block_table();
  CHECK(bt.size() == static_cast<size_t>(kKvTotalSlots) * l4k.block_table_stride);
  std::vector<int> seen(l4k.total_pages, 0);
  for (int s = 0; s < kKvTotalSlots; ++s) {
    for (int b = 0; b < l4k.block_table_stride; ++b) {
      const int32_t p = bt[static_cast<size_t>(s) * l4k.block_table_stride + b];
      if (b < l4k.slot_blocks[s]) {
        CHECK(p >= 0 && p < l4k.total_pages);
        seen[p]++;
      } else {
        CHECK(p == -1);
      }
    }
  }
  for (int c : seen) CHECK(c == 1);

  // 2. max_seq = 16384 -> 8 * 1024 + 40 * 64 = 10752 pages (672 MiB vs 3072 MiB = -78.1%).
  const auto l16k = KvRingLayout::build(16384);
  CHECK(l16k.total_pages == 8 * 1024 + 40 * 64);
  CHECK(l16k.bf16_kv_bytes() == 672u * 1024u * 1024u);
  CHECK(l16k.linear_bf16_kv_bytes() == 3072u * 1024u * 1024u);
  CHECK(l16k.fp8_kv_bytes() < 350u * 1024u * 1024u);

  // 3. max_seq = 512 (<= kKvSwaWindow) -> ring_mask is 0 for all slots.
  const auto l512 = KvRingLayout::build(512);
  for (int s = 0; s < kKvTotalSlots; ++s) {
    CHECK(l512.slot_mask[s] == 0);
    CHECK(l512.slot_blocks[s] == 32);
  }
  std::printf("[PASS] test_kv_ring_layout_and_vram\n");
}

static void test_paged_swa_ring_wraparound() {
  // Simulate 2500 tokens (> 2.4x SWA window) under a reversed physical page table.
  constexpr int kPages = kKvSwaWindow / kKvBlockSize;  // 64
  constexpr int kRingMask = kKvSwaWindow - 1;          // 1023
  std::vector<int32_t> bt(kPages);
  for (int b = 0; b < kPages; ++b) bt[b] = (kPages - 1) - b;

  std::vector<int> pool(kPages * kKvBlockSize, -1);
  for (int q = 0; q < 2500; ++q) {
    // Write token q into its paged ring slot.
    const int wb = ring_block_index(q, kRingMask);
    const int wo = ring_block_offset(q, kRingMask);
    CHECK(wb >= 0 && wb < kPages);
    CHECK(wo >= 0 && wo < kKvBlockSize);
    pool[static_cast<size_t>(bt[wb]) * kKvBlockSize + wo] = q * 17 + 3;

    // Every position k in [max(0, q - 1023), q] MUST read back exact value.
    const int start_k = std::max(0, q - (kKvSwaWindow - 1));
    for (int k = start_k; k <= q; ++k) {
      const int rb = ring_block_index(k, kRingMask);
      const int ro = ring_block_offset(k, kRingMask);
      const int got = pool[static_cast<size_t>(bt[rb]) * kKvBlockSize + ro];
      CHECK(got == k * 17 + 3);
    }
  }
  std::printf("[PASS] test_paged_swa_ring_wraparound\n");
}

static void test_fp8_e4m3_host_codec() {
  // Boundary & exact representable values.
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(0.0f)) == 0.0f);
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(1.0f)) == 1.0f);
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(-1.5f)) == -1.5f);
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(448.0f)) == 448.0f);
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(-1000.0f)) == -448.0f);
  CHECK(decode_fp8_e4m3_host(encode_fp8_e4m3_host(1000.0f)) == 448.0f);

  // Per-head scaled KV quantization cosine similarity > 0.999 on 128-dim head.
  std::vector<float> v(128);
  float amax = 0.0f;
  for (int i = 0; i < 128; ++i) {
    v[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.2f +
           std::cos(static_cast<float>(i) * 1.13f) * 0.8f;
    amax = std::max(amax, std::fabs(v[i]));
  }
  const float scale = std::max(amax, 1e-12f) / 448.0f;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (int i = 0; i < 128; ++i) {
    const uint8_t q = encode_fp8_e4m3_host(v[i] / scale);
    const float dq = decode_fp8_e4m3_host(q) * scale;
    dot += static_cast<double>(v[i]) * dq;
    na += static_cast<double>(v[i]) * v[i];
    nb += static_cast<double>(dq) * dq;
  }
  const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  CHECK(cos_sim > 0.999);
  std::printf("[PASS] test_fp8_e4m3_host_codec (cos=%.6f)\n", cos_sim);
}

static void test_prefix_cache_matching() {
  std::vector<int> a = {1, 2, 3, 4, 5, 6};
  std::vector<int> b = {1, 2, 3, 9, 5, 6};
  CHECK(longest_common_prefix_len(a, b) == 3);
  CHECK(longest_common_prefix_len(a, a) == 6);

  // Multi-turn chat prompt: system(30 toks) + <|end_message|> + <|message_user|> + user(20 toks).
  std::vector<int> chat;
  for (int i = 0; i < 30; ++i) chat.push_back(100 + i);
  chat.push_back(kKvEndMessageId);
  const int expected_split = static_cast<int>(chat.size());  // 31
  chat.push_back(kKvMessageUserId);
  for (int i = 0; i < 20; ++i) chat.push_back(500 + i);
  CHECK(find_prefix_split_pos(chat) == expected_split);

  // Raw long non-chat prompt (300 tokens) -> 256-token aligned split.
  std::vector<int> raw(300);
  std::iota(raw.begin(), raw.end(), 10);
  CHECK(find_prefix_split_pos(raw) == 256);

  // Too short prompt -> no split.
  std::vector<int> tiny(10, 42);
  CHECK(find_prefix_split_pos(tiny) == 0);
  std::printf("[PASS] test_prefix_cache_matching\n");
}

static void test_hotload_sha256_and_graph_guard() {
  // NIST FIPS 180-4 SHA-256 test vectors.
  CHECK(cubin_sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(cubin_sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(cubin_sha256_hex(
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

  // CudaGraphGuard O(1) generation & layout-epoch tracking.
  CudaGraphGuard guard{};
  CHECK(!guard.is_valid(1, 1));
  guard.mark_captured(1, 1);
  CHECK(guard.is_valid(1, 1));
  // Logic generation bump invalidates guard in O(1).
  CHECK(!guard.is_valid(2, 1));
  guard.reset();
  CHECK(!guard.is_valid(1, 1));
  guard.mark_captured(2, 1);
  CHECK(guard.is_valid(2, 1));
  // Layout epoch bump also invalidates guard.
  CHECK(!guard.is_valid(2, 2));

  // TwoPhaseCommitMachine prepare / commit / abort / fail-closed transitions.
  TwoPhaseCommitMachine tpc{};
  std::string err;
  CHECK(tpc.state() == TwoPhaseState::kIdle);
  CHECK(tpc.active_logic_generation() == 1);
  CHECK(tpc.incarnation() == 1);
  // Fail-closed: L4 cold restart refused in place.
  CHECK(!tpc.prepare(1, 2, 1, HotReloadRung::kColdRestart, err));
  CHECK(!err.empty());
  CHECK(tpc.state() == TwoPhaseState::kIdle);
  // Valid L3 kernel hot-reload prepare + commit.
  CHECK(tpc.prepare(1, 2, 1, HotReloadRung::kNativeKernel, err));
  CHECK(tpc.state() == TwoPhaseState::kPrepared);
  CHECK(tpc.commit(1, err));
  CHECK(tpc.state() == TwoPhaseState::kIdle);
  CHECK(tpc.last_outcome() == TwoPhaseState::kCommitted);
  CHECK(tpc.active_logic_generation() == 2);
  CHECK(tpc.incarnation() == 2);
  // Abort discards staged transaction without advancing incarnation.
  CHECK(tpc.prepare(2, 3, 1, HotReloadRung::kNativeKernel, err));
  tpc.abort(2);
  CHECK(tpc.state() == TwoPhaseState::kIdle);
  CHECK(tpc.last_outcome() == TwoPhaseState::kAborted);
  CHECK(tpc.active_logic_generation() == 2);
  CHECK(tpc.incarnation() == 2);
  std::printf("[PASS] test_hotload_sha256_and_graph_guard\n");
}

int main() {
  test_kv_ring_layout_and_vram();
  test_paged_swa_ring_wraparound();
  test_fp8_e4m3_host_codec();
  test_prefix_cache_matching();
  test_hotload_sha256_and_graph_guard();
  std::printf("ALL OPT-1 HOST TESTS PASSED!\n");
  return 0;
}
