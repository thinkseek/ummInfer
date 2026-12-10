// SPDX-License-Identifier: Apache-2.0
// Pure-C++ host test suite for 3-Tier Hierarchical PagedAttention KV Cache.
#include "tiered_kv_cache.hpp"
#include "fused_indexer.cuh"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace umminfer::kv_cache;

namespace {

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL: " #cond " at " << __FILE__ << ":" << __LINE__        \
                << std::endl;                                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const std::string& tag) {
    auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("umm_kv_test_" + tag + "_" + std::to_string(now));
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

// Small fast page config for host tests (data = 2*2*16*2*128*2 = 32 KiB BF16,
// or 16 KiB + 512 B scales FP8).
TieredKvConfig make_small_cfg(int l1_blocks, int l2_blocks, int l3_blocks,
                              const std::string& l3_dir, bool fp8_kv = false) {
  TieredKvConfig cfg;
  cfg.num_slots = 2;
  cfg.kv_heads = 2;
  cfg.head_dim = 128;
  cfg.block_size = 16;
  cfg.fp8_kv = fp8_kv;
  cfg.enable_cuda = false;
  cfg.l1_budget_bytes = static_cast<uint64_t>(l1_blocks) * cfg.bytes_per_page();
  cfg.l2_ram_budget_bytes =
      static_cast<uint64_t>(l2_blocks) * cfg.bytes_per_page();
  cfg.l3_disk_budget_bytes =
      static_cast<uint64_t>(l3_blocks) * cfg.disk_bytes_per_page();
  cfg.l3_disk_dir = l3_dir;
  return cfg;
}

std::vector<uint8_t> make_pattern_bytes(size_t n, uint64_t seed) {
  std::vector<uint8_t> out(n);
  uint64_t x = seed ^ 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    out[i] = static_cast<uint8_t>(x & 0xFFu);
  }
  return out;
}

std::vector<float> make_pattern_scales(size_t n, uint64_t seed) {
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = 0.001f * static_cast<float>(((seed * 31 + i * 17) % 1000) + 1);
  }
  return out;
}

std::vector<int> make_tokens(int base, int count) {
  std::vector<int> toks(count);
  for (int i = 0; i < count; ++i) toks[i] = base + i;
  return toks;
}

size_t count_l3_disk_bytes(const std::filesystem::path& dir) {
  size_t total = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.is_regular_file() && e.path().extension() == ".kvblk") {
      total += e.file_size();
    }
  }
  return total;
}

// 1. Exact tier budget enforcement & config helpers.
void test_budget_enforcement() {
  TempDir tmp("budget");
  TieredKvConfig cfg = make_small_cfg(3, 2, 2, tmp.path.string(), false);
  // Add fractional headroom that must floor down cleanly.
  cfg.l1_budget_bytes += cfg.bytes_per_page() / 2;
  cfg.l2_ram_budget_bytes += cfg.bytes_per_page() / 3;
  cfg.l3_disk_budget_bytes += cfg.disk_bytes_per_page() - 1;

  TieredPagedKvCache cache(cfg);
  auto st = cache.stats();
  CHECK(st.l1_blocks_total == 3);
  CHECK(st.l2_blocks_total == 2);
  CHECK(st.l3_blocks_total == 2);

  // Push 12 distinct committed blocks through the 3-tier cache.
  for (int i = 0; i < 12; ++i) {
    auto toks = make_tokens(10000 + i * 100, 16);
    auto hashes = cache.compute_prefix_hashes(toks);
    int32_t blk = cache.allocate_block();
    auto data = make_pattern_bytes(cache.data_bytes_per_page(), i + 1);
    cache.write_l1_block_from_host(blk, data.data());
    blk = cache.commit_block(blk, hashes[0]);
    cache.release_sequence_blocks({blk});
  }
  cache.flush_async();

  st = cache.stats();
  CHECK(st.l1_blocks_used <= 3);
  CHECK(st.l1_bytes_used <= cfg.l1_budget_bytes);
  CHECK(st.l2_blocks_used <= 2);
  CHECK(st.l2_bytes_used <= cfg.l2_ram_budget_bytes);
  CHECK(st.l3_blocks_used <= 2);
  CHECK(st.l3_bytes_used <= cfg.l3_disk_budget_bytes);
  CHECK(count_l3_disk_bytes(tmp.path) <= cfg.l3_disk_budget_bytes);
  CHECK(st.evictions_l3_drop >= 5);

  // Verify Inkling-2-Mini preset & from_env().
  auto ink = TieredKvConfig::inkling2_default(256, 512, 1024, tmp.path.string(), true);
  CHECK(ink.num_slots == 48);
  CHECK(ink.kv_heads == 8);
  CHECK(ink.head_dim == 128);
  CHECK(ink.block_size == 16);
  CHECK(ink.num_swa_slots() == 40);
  CHECK(ink.num_global_slots() == 8);

  setenv("UMM_KV_L1_MB", "128", 1);
  setenv("UMM_KV_L2_MB", "256", 1);
  setenv("UMM_KV_L3_MB", "512", 1);
  setenv("UMM_KV_BLOCK_SIZE", "16", 1);
  setenv("UMM_KV_FP8", "1", 1);
  auto env_cfg = TieredKvConfig::from_env();
  CHECK(env_cfg.l1_budget_bytes == 128ull * 1024 * 1024);
  CHECK(env_cfg.l2_ram_budget_bytes == 256ull * 1024 * 1024);
  CHECK(env_cfg.l3_disk_budget_bytes == 512ull * 1024 * 1024);
  CHECK(env_cfg.block_size == 16);
  CHECK(env_cfg.fp8_kv == true);
  unsetenv("UMM_KV_L1_MB");
  unsetenv("UMM_KV_L2_MB");
  unsetenv("UMM_KV_L3_MB");
  unsetenv("UMM_KV_BLOCK_SIZE");
  unsetenv("UMM_KV_FP8");

  std::cout << "[PASS] test_budget_enforcement\n";
}

// 2. Automatic cascading L1 -> L2 -> L3 LRU eviction order.
void test_cascading_lru_eviction() {
  TempDir tmp("cascade");
  auto cfg = make_small_cfg(2, 2, 2, tmp.path.string(), false);
  TieredPagedKvCache cache(cfg);

  std::vector<BlockHash> hashes;
  for (int i = 0; i < 6; ++i) {
    auto toks = make_tokens(2000 + i * 32, 16);
    BlockHash h = cache.compute_prefix_hashes(toks)[0];
    hashes.push_back(h);

    int32_t blk = cache.allocate_block();
    auto pat = make_pattern_bytes(cache.data_bytes_per_page(), 50 + i);
    cache.write_l1_block_from_host(blk, pat.data());
    blk = cache.commit_block(blk, h);
    cache.release_sequence_blocks({blk});
  }
  cache.flush_async();

  // Exact LRU state after 6 blocks with (L1=2, L2=2, L3=2):
  //   L1: {4, 5}, L2: {2, 3}, L3: {0, 1}
  CHECK(cache.locate_block_tier(hashes[5]) == 1);
  CHECK(cache.locate_block_tier(hashes[4]) == 1);
  CHECK(cache.locate_block_tier(hashes[3]) == 2);
  CHECK(cache.locate_block_tier(hashes[2]) == 2);
  CHECK(cache.locate_block_tier(hashes[1]) == 3);
  CHECK(cache.locate_block_tier(hashes[0]) == 3);

  // Add block 6 -> block 0 must be dropped from L3!
  auto toks6 = make_tokens(2000 + 6 * 32, 16);
  BlockHash h6 = cache.compute_prefix_hashes(toks6)[0];
  int32_t blk6 = cache.allocate_block();
  cache.commit_block(blk6, h6);
  cache.release_sequence_blocks({blk6});
  cache.flush_async();

  CHECK(cache.locate_block_tier(hashes[0]) == 0);
  CHECK(cache.locate_block_tier(hashes[1]) == 3);
  CHECK(cache.locate_block_tier(hashes[2]) == 3);
  CHECK(cache.locate_block_tier(hashes[3]) == 2);
  CHECK(cache.locate_block_tier(hashes[4]) == 2);
  CHECK(cache.locate_block_tier(hashes[5]) == 1);
  CHECK(cache.locate_block_tier(h6) == 1);

  auto st = cache.stats();
  CHECK(st.evictions_l1_to_l2 == 5);
  CHECK(st.evictions_l2_to_l3 == 3);
  CHECK(st.evictions_l3_drop == 1);
  std::cout << "[PASS] test_cascading_lru_eviction\n";
}

// 3. Bit-exact L2 -> L1 promotion & L3 (disk) -> L2 -> L1 async preload (BF16 + FP8).
void test_bit_exact_l2_and_l3_preload(bool fp8_kv) {
  TempDir tmp(fp8_kv ? "preload_fp8" : "preload_bf16");
  // L1=4 blocks (fits full 4-block prefix), L2=4 blocks, L3=8 blocks.
  auto cfg = make_small_cfg(4, 4, 8, tmp.path.string(), fp8_kv);
  TieredPagedKvCache cache(cfg);

  const auto prefix = make_tokens(777, 64);  // 4 blocks
  const auto hashes = cache.compute_prefix_hashes(prefix);
  CHECK(hashes.size() == 4);

  std::vector<std::vector<uint8_t>> expected_data(4);
  std::vector<std::vector<float>> expected_scales(4);
  const size_t n_scales = cache.scale_bytes_per_page() / sizeof(float);

  std::vector<int32_t> blks;
  for (int i = 0; i < 4; ++i) {
    int32_t b = cache.allocate_block();
    expected_data[i] = make_pattern_bytes(cache.data_bytes_per_page(), 900 + i);
    if (fp8_kv) {
      expected_scales[i] = make_pattern_scales(n_scales, 900 + i);
    }
    cache.write_l1_block_from_host(
        b, expected_data[i].data(),
        fp8_kv ? expected_scales[i].data() : nullptr);
    b = cache.commit_block(b, hashes[i]);
    blks.push_back(b);
  }
  // Release in order 0,1,2,3 so 0 is oldest LRU and 3 is newest MRU.
  for (int i = 0; i < 4; ++i) {
    cache.release_sequence_blocks({blks[i]});
  }

  // Push 2 committed dummies (evicts h0, h1 to L2), then 4 uncommitted scratch
  // blocks held simultaneously (evicts h2, h3 and d0, d1 to L2, cascading h0, h1
  // to L3!). Releasing the 4 uncommitted scratch blocks returns all 4 slots to
  // the L1 free list so preload hits L3(2) + L2(2) cleanly with zero churn!
  for (int d = 0; d < 2; ++d) {
    auto dtoks = make_tokens(50000 + d * 100, 16);
    BlockHash dh = cache.compute_prefix_hashes(dtoks)[0];
    int32_t db = cache.allocate_block();
    cache.commit_block(db, dh);
    cache.release_sequence_blocks({db});
  }
  {
    std::vector<int32_t> scratch;
    for (int s = 0; s < 4; ++s) scratch.push_back(cache.allocate_block());
    cache.release_sequence_blocks(scratch);
  }
  cache.flush_async();

  // Exact state:
  //   L1: 4 free slots
  //   L2: {h2, h3, d0, d1}
  //   L3: {h0, h1}
  CHECK(cache.locate_block_tier(hashes[0]) == 3);
  CHECK(cache.locate_block_tier(hashes[1]) == 3);
  CHECK(cache.locate_block_tier(hashes[2]) == 2);
  CHECK(cache.locate_block_tier(hashes[3]) == 2);

  // Trigger proactive async preload!
  auto handle = cache.preload_prefix(prefix);
  PreloadResult res = cache.await_preload(handle);

  CHECK(res.matched_prefix_tokens == 64);
  CHECK(res.block_table.size() == 4);
  CHECK(res.l3_hits == 2);
  CHECK(res.l2_hits == 2);
  CHECK(res.l1_hits == 0);
  CHECK(res.misses == 0);

  // Bit-exact verification of data AND FP8 scales!
  std::vector<uint8_t> got_data(cache.data_bytes_per_page());
  std::vector<float> got_scales(n_scales);
  for (int i = 0; i < 4; ++i) {
    cache.read_l1_block_to_host(res.block_table[i], got_data.data(),
                                fp8_kv ? got_scales.data() : nullptr);
    CHECK(got_data == expected_data[i]);
    if (fp8_kv) {
      CHECK(got_scales == expected_scales[i]);
    }
  }
  cache.release_sequence_blocks(res.block_table);

  auto st = cache.stats();
  CHECK(st.preloads_issued == 1);
  CHECK(st.preloads_completed == 1);
  CHECK(st.bytes_h2d == 4 * cache.bytes_per_page());
  CHECK(st.bytes_disk_read == 2 * cfg.disk_bytes_per_page());
  std::cout << "[PASS] test_bit_exact_l2_and_l3_preload("
            << (fp8_kv ? "FP8" : "BF16") << ")\n";
}

// 4. Disk persistence across process restarts + CRC corruption resilience.
void test_disk_persistence_across_restart() {
  TempDir tmp("persist");
  const auto prefix = make_tokens(4242, 48);  // 3 blocks
  std::vector<std::vector<uint8_t>> expected_data(3);
  std::vector<std::vector<float>> expected_scales(3);
  std::vector<BlockHash> hashes;

  {
    auto cfg = make_small_cfg(2, 1, 6, tmp.path.string(), true);
    TieredPagedKvCache cache(cfg);
    hashes = cache.compute_prefix_hashes(prefix);
    const size_t n_scales = cache.scale_bytes_per_page() / sizeof(float);

    for (int i = 0; i < 3; ++i) {
      int32_t b = cache.allocate_block();
      expected_data[i] = make_pattern_bytes(cache.data_bytes_per_page(), 300 + i);
      expected_scales[i] = make_pattern_scales(n_scales, 300 + i);
      cache.write_l1_block_from_host(b, expected_data[i].data(),
                                     expected_scales[i].data());
      b = cache.commit_block(b, hashes[i]);
      cache.release_sequence_blocks({b});
    }
    // Evict all 3 prefix blocks out of L1 and L2 onto L3 disk.
    for (int d = 0; d < 3; ++d) {
      auto dtoks = make_tokens(99000 + d * 100, 16);
      int32_t db = cache.allocate_block();
      cache.commit_block(db, cache.compute_prefix_hashes(dtoks)[0]);
      cache.release_sequence_blocks({db});
    }
    // Destructor flushes async spills cleanly!
  }

  // Recreate a brand-new cache instance pointing to the same L3 directory.
  {
    auto cfg = make_small_cfg(4, 2, 6, tmp.path.string(), true);
    TieredPagedKvCache cache2(cfg);
    auto st = cache2.stats();
    CHECK(st.l3_blocks_used >= 3);

    auto handle = cache2.preload_prefix(prefix);
    auto res = cache2.await_preload(handle);
    CHECK(res.matched_prefix_tokens == 48);
    CHECK(res.l3_hits == 3);

    const size_t n_scales = cache2.scale_bytes_per_page() / sizeof(float);
    std::vector<uint8_t> got_data(cache2.data_bytes_per_page());
    std::vector<float> got_scales(n_scales);
    for (int i = 0; i < 3; ++i) {
      cache2.read_l1_block_to_host(res.block_table[i], got_data.data(),
                                   got_scales.data());
      CHECK(got_data == expected_data[i]);
      CHECK(got_scales == expected_scales[i]);
    }
    cache2.release_sequence_blocks(res.block_table);
  }

  // Corrupt block 1 on disk and verify checksum catches it cleanly on restart.
  {
    char fname[32];
    std::snprintf(fname, sizeof(fname), "%016llx.kvblk",
                  static_cast<unsigned long long>(hashes[1]));
    auto fpath = tmp.path / fname;
    std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.is_open());
    f.seekp(sizeof(DiskBlockHeader) + 123);
    char bad = 0;
    f.read(&bad, 1);
    bad ^= 0x5A;
    f.seekp(sizeof(DiskBlockHeader) + 123);
    f.write(&bad, 1);
    f.close();

    auto cfg = make_small_cfg(4, 2, 6, tmp.path.string(), true);
    TieredPagedKvCache cache3(cfg);
    auto handle = cache3.preload_prefix(prefix);
    auto res = cache3.await_preload(handle);
    // Block 0 succeeds, block 1 fails checksum -> prefix cleanly stops at 16 tokens!
    CHECK(res.matched_prefix_tokens == 16);
    CHECK(res.l3_hits == 1);
    CHECK(res.misses == 1);
    cache3.release_sequence_blocks(res.block_table);
  }
  std::cout << "[PASS] test_disk_persistence_across_restart\n";
}

// 5. Prefix Radix hash sharing across divergent sequences.
void test_radix_prefix_sharing() {
  TempDir tmp("radix");
  auto cfg = make_small_cfg(10, 4, 4, tmp.path.string(), false);
  TieredPagedKvCache cache(cfg);

  std::vector<int> seq_a = make_tokens(1, 48);  // shared prefix (3 blocks)
  for (int i = 0; i < 32; ++i) seq_a.push_back(1000 + i);  // suffix A (2 blocks)

  std::vector<int> seq_b = make_tokens(1, 48);  // identical shared prefix
  for (int i = 0; i < 32; ++i) seq_b.push_back(2000 + i);  // suffix B (2 blocks)

  auto alloc_a = cache.resolve_sequence_blocks(seq_a);
  CHECK(alloc_a.matched_prefix_tokens == 0);
  CHECK(alloc_a.block_table.size() == 5);
  cache.commit_sequence_blocks(alloc_a.block_table, seq_a);

  // While A is STILL pinned in L1, resolve B -> must share exact physical blocks 0..2!
  auto alloc_b = cache.resolve_sequence_blocks(seq_b);
  CHECK(alloc_b.matched_prefix_tokens == 48);
  CHECK(alloc_b.l1_hits == 3);
  CHECK(alloc_b.block_table.size() == 5);
  for (int i = 0; i < 3; ++i) {
    CHECK(alloc_b.block_table[i] == alloc_a.block_table[i]);
  }
  CHECK(alloc_b.block_table[3] != alloc_a.block_table[3]);
  CHECK(alloc_b.block_table[4] != alloc_a.block_table[4]);

  // Release A; B still holds pins on shared blocks 0..2 (3 + 2 = 5 blocks pinned).
  cache.release_sequence_blocks(alloc_a.block_table);
  auto st = cache.stats();
  CHECK(st.l1_blocks_pinned == 5);

  cache.release_sequence_blocks(alloc_b.block_table);
  st = cache.stats();
  CHECK(st.l1_blocks_pinned == 0);
  std::cout << "[PASS] test_radix_prefix_sharing\n";
}

// 6. SWA-1024 window block release & concurrent multi-threaded stress test.
void test_swa_expiration_and_concurrent_stress() {
  TempDir tmp("swa_stress");
  auto cfg = make_small_cfg(16, 16, 32, tmp.path.string(), false);
  TieredPagedKvCache cache(cfg);

  // Check SWA-1024 expiration math.
  auto exp0 = cache.expired_swa_logical_blocks(1024, 1024);
  CHECK(exp0.empty());
  auto exp1 = cache.expired_swa_logical_blocks(1100, 1024);
  // 1100 - 1024 = 76 tokens -> 76 / 16 = 4 expired full blocks [0, 1, 2, 3].
  CHECK(exp1.size() == 4);
  CHECK(exp1[0] == 0 && exp1[3] == 3);

  std::vector<int32_t> swa_bt;
  for (int i = 0; i < 8; ++i) swa_bt.push_back(cache.allocate_block());
  CHECK(cache.stats().l1_blocks_used == 8);
  int rel = cache.release_swa_expired_blocks(swa_bt, 1100, 1024, true);
  CHECK(rel == 4);
  CHECK(swa_bt[0] == -1 && swa_bt[3] == -1 && swa_bt[4] >= 0);
  CHECK(cache.stats().l1_blocks_used == 4);  // Freed directly to L1 free list!
  CHECK(cache.stats().evictions_l1_to_l2 == 0);
  cache.release_sequence_blocks(swa_bt);
  CHECK(cache.stats().l1_blocks_used == 0);

  // Pre-seed 8 shared prompt prefixes.
  std::vector<std::vector<int>> prompts(8);
  std::vector<std::vector<uint8_t>> golden(8);
  for (int p = 0; p < 8; ++p) {
    prompts[p] = make_tokens(30000 + p * 50, 16);
    golden[p] = make_pattern_bytes(cache.data_bytes_per_page(), 700 + p);
    auto a = cache.resolve_sequence_blocks(prompts[p]);
    cache.write_l1_block_from_host(a.block_table[0], golden[p].data());
    cache.commit_sequence_blocks(a.block_table, prompts[p]);
    cache.release_sequence_blocks(a.block_table);
  }
  cache.flush_async();

  // 4 concurrent worker threads resolving, verifying, and churning blocks.
  std::atomic<bool> failed{false};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t]() {
      std::mt19937 rng(1234 + t);
      std::vector<uint8_t> buf(cache.data_bytes_per_page());
      for (int iter = 0; iter < 40; ++iter) {
        int p = static_cast<int>(rng() % prompts.size());
        auto h = cache.preload_prefix(prompts[p]);
        auto res = cache.await_preload(h);
        if (res.matched_prefix_tokens == 16) {
          cache.read_l1_block_to_host(res.block_table[0], buf.data());
          if (buf != golden[p]) {
            failed.store(true);
          }
          cache.release_sequence_blocks(res.block_table);
        } else {
          // If evicted or uncached, write & re-commit cleanly.
          auto a = cache.resolve_sequence_blocks(prompts[p]);
          if (a.matched_prefix_tokens == 0) {
            cache.write_l1_block_from_host(a.block_table[0], golden[p].data());
            cache.commit_sequence_blocks(a.block_table, prompts[p]);
          }
          cache.release_sequence_blocks(a.block_table);
        }
        // Also churn an ephemeral unique block to exercise eviction paths.
        auto uniq = make_tokens(800000 + t * 10000 + iter * 20, 16);
        auto u = cache.resolve_sequence_blocks(uniq);
        cache.commit_sequence_blocks(u.block_table, uniq);
        cache.release_sequence_blocks(u.block_table);
      }
    });
  }
  for (auto& w : workers) w.join();
  cache.flush_async();

  CHECK(!failed.load());
  auto st = cache.stats();
  CHECK(st.l1_blocks_pinned == 0);
  CHECK(st.l1_blocks_used <= 16);
  CHECK(st.l2_blocks_used <= 16);
  CHECK(st.l3_blocks_used <= 32);
  std::cout << "[PASS] test_swa_expiration_and_concurrent_stress\n";
}

// ===========================================================================
// SI-4 Single-Pass Streaming Fused Sparse Indexer: zero-CUDA host checks.
// ===========================================================================
using si4::CpuIndexerInput;
using si4::FusedIndexerConfig;

static uint64_t si4_xorshift64(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

// Independent brute-force total-order top-K used as the host oracle-of-record
// for the streaming heap simulation.
static std::vector<int32_t> si4_bruteforce_topk(const std::vector<float>& s,
                                               int K) {
  std::vector<std::pair<float, int32_t>> v;
  v.reserve(s.size());
  for (int i = 0; i < (int)s.size(); ++i) v.emplace_back(s[i], i);
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
    return si4::si4_better(a.first, a.second, b.first, b.second);
  });
  std::vector<int32_t> out(K, -1);
  int n = std::min(K, (int)v.size());
  for (int i = 0; i < n; ++i) out[i] = v[i].second;
  return out;
}

void test_si4_e4m3_decode_exact() {
  CHECK(si4::si4_decode_e4m3(0x00) == 0.0f);
  CHECK(std::signbit(si4::si4_decode_e4m3(0x80)));
  CHECK(si4::si4_decode_e4m3(0x38) == 1.0f);
  CHECK(si4::si4_decode_e4m3(0x01) == (1.0f / 512.0f));
  CHECK(si4::si4_decode_e4m3(0x7E) == 448.0f);
  CHECK(si4::si4_decode_e4m3(0xFE) == -448.0f);
  CHECK(si4::si4_decode_e4m3(0x40) == 2.0f);   // e=8,m=0 -> 2^(1)
  // 0x3F: e=7 (exp field 7 -> unbiased 0), m=7 -> 1 + 7/8 = 1.875.
  CHECK(si4::si4_decode_e4m3(0x3F) == 1.875f);
  std::cout << "[PASS] test_si4_e4m3_decode_exact\n";
}

void test_si4_total_order_and_keys() {
  // Score desc, pos asc.
  CHECK(si4::si4_better(1.0f, 10, 1.0f, 20));
  CHECK(!si4::si4_better(1.0f, 20, 1.0f, 10));
  CHECK(si4::si4_better(2.0f, 99, 1.0f, 0));
  // Rank keys are unique per position even on equal scores.
  uint64_t k0 = si4::si4_rank_key(0.5f, 0);
  uint64_t k1 = si4::si4_rank_key(0.5f, 1);
  CHECK(k0 > k1);
  CHECK(si4::si4_rank_key(1.0f, 100) > si4::si4_rank_key(0.9f, 0));
  // Order-preserving float key monotonic across the interesting range.
  std::vector<float> vals = {-INFINITY, -100.0f, -1.0f, -0.0f, 0.0f,
                             1e-6f, 1.0f, 100.0f, INFINITY};
  for (size_t i = 1; i < vals.size(); ++i) {
    CHECK(si4::si4_fp32_order_key(vals[i - 1]) <
          si4::si4_fp32_order_key(vals[i]));
  }
  std::cout << "[PASS] test_si4_total_order_and_keys\n";
}

// The streaming heap filter must equal brute force for every score shape,
// chunk size and boundary length. This is the algorithmic core of the GPU
// kernel and the place the 1024-entry tie overflow would surface.
void test_si4_streaming_filter_parity() {
  const int Ks[] = {512, 2048};
  const int chunks[] = {8, 64, 256, 1024, 4096};
  const int lens[] = {1, 7, 8, 511, 512, 513, 1023, 1024, 1025, 4095,
                      4096, 4097, 5000, 12000};
  uint64_t seed = 0x51A4ULL ^ 0x9e3779b97f4a7c15ULL;
  for (int K : Ks) {
    for (int len : lens) {
      std::vector<float> rnd(len), six(len), tied(len), masked(len);
      for (int i = 0; i < len; ++i) {
        uint64_t x = si4_xorshift64(seed);
        rnd[i] = static_cast<float>((x >> 11) % 100000) * 1e-4f;
        static const float sixv[6] = {0.1f, 0.3f, 0.7f, 1.5f, 3.0f, 7.0f};
        six[i] = sixv[i % 6];
        tied[i] = 2.5f;
        uint64_t y = si4_xorshift64(seed);
        masked[i] = ((y & 3u) == 0) ? rnd[i] : -INFINITY;  // ~75% masked
      }
      const std::vector<float>* shapes[4] = {&rnd, &six, &tied, &masked};
      for (const std::vector<float>* s : shapes) {
        std::vector<int32_t> expect = si4_bruteforce_topk(*s, K);
        for (int chunk : chunks) {
          std::vector<int32_t> got;
          std::vector<float> gots;
          si4::cpu_streaming_topk(s->data(), len, K, chunk, &got, &gots);
          CHECK(got.size() == (size_t)K);
          for (int i = 0; i < K; ++i) {
            CHECK(got[i] == expect[i]);
          }
        }
      }
    }
  }
  std::cout << "[PASS] test_si4_streaming_filter_parity\n";
}

// Reproduce the SuperInfer IdxSelect2 failure class: a boundary tie group far
// larger than the 1024-entry candidate buffer. The new selector must return
// the smallest positions in the tie group in exact order.
void test_si4_boundary_tie_overflow_fix() {
  // 1000 high blocks, then 4000 equal boundary blocks, K=2048.
  const int nb = 5000;
  std::vector<float> bs(nb, 0.5f);
  for (int i = 0; i < 1000; ++i) bs[i] = 9.0f;
  std::vector<int32_t> blocks;
  std::vector<uint32_t> bits;
  si4::cpu_select_blocks(bs.data(), nb, si4::kBlockTopK, &blocks, &bits,
                         (nb + 31) / 32);
  CHECK(blocks.size() == (size_t)si4::kBlockTopK);
  for (int i = 0; i < 1000; ++i) CHECK(blocks[i] == i);
  for (int i = 1000; i < 2048; ++i) CHECK(blocks[i] == i);  // 1000..2047
  // Bitmap has exactly the selected 2048 bits.
  int pop = 0;
  for (uint32_t w : bits) {
    pop += __builtin_popcount(w);
  }
  CHECK(pop == 2048);

  // All-equal giant group: first 2048 positions win.
  std::vector<float> all_equal(12000, 1.0f);
  std::vector<int32_t> b2;
  si4::cpu_select_blocks(all_equal.data(), 12000, si4::kBlockTopK, &b2,
                          nullptr, 0);
  for (int i = 0; i < 2048; ++i) CHECK(b2[i] == i);
  std::cout << "[PASS] test_si4_boundary_tie_overflow_fix\n";
}

// Independent paged-cache oracle check: unique per-page constant K bytes make
// the expected score a hand-computable formula, exercising block-table indirection
// and the record layout (K bytes then FP32 scales).
void test_si4_cpu_oracle_paged_layout() {
  const int H = si4::kHeads;
  const int D = si4::kHeadDim;
  const int P = 8;  // small page for the host test
  const int rows = 2;
  const int L = 20;
  const int npages = (L + P - 1) / P;  // 3
  const int phys_pages = 6;
  const int record = P * D + P * 4;

  std::vector<uint8_t> kcache((size_t)phys_pages * record, 0);
  std::vector<float> scales(phys_pages * P, 1.0f);
  // Every physical page uses one constant E4M3 byte; page 0..5 map to values.
  const uint8_t page_byte[6] = {0x20, 0x28, 0x30, 0x38, 0x40, 0x48};
  for (int pg = 0; pg < phys_pages; ++pg) {
    uint8_t* rec = kcache.data() + (size_t)pg * record;
    for (int o = 0; o < P; ++o) {
      std::memset(rec + (size_t)o * D, page_byte[pg], D);
      float* sp = reinterpret_cast<float*>(rec + (size_t)P * D);
      sp[o] = 1.0f;
    }
  }

  // Q: all heads/dims byte 0x38 (1.0). W: all 1.0.
  std::vector<uint8_t> q((size_t)rows * H * D, 0x38);
  std::vector<float> w((size_t)rows * H, 1.0f);

  // Logical page -> physical permutation per row.
  std::vector<int32_t> btab((size_t)rows * 4);
  btab[0] = 5;
  btab[1] = 2;
  btab[2] = 0;  // row 0 logical pages 0,1,2 -> phys 5,2,0
  btab[4] = 1;
  btab[5] = 4;
  btab[6] = 3;  // row 1 -> phys 1,4,3

  std::vector<int32_t> seq(rows, L);
  CpuIndexerInput in;
  in.rows = rows;
  in.max_len = L;
  in.q = q.data();
  in.w = w.data();
  in.k_cache = kcache.data();
  in.record_bytes = record;
  in.block_table = btab.data();
  in.block_table_stride = 4;
  in.seq_lens = seq.data();
  in.page_tokens = P;

  for (int row = 0; row < rows; ++row) {
    std::vector<int32_t> idx;
    std::vector<float> scores;
    si4::cpu_oracle_topk(in, row, si4::kTopK, &idx, &scores);
    // Only L=20 real positions; the rest are -1 padding.
    for (int i = 0; i < L; ++i) CHECK(idx[i] >= 0);
    for (int i = L; i < si4::kTopK; ++i) CHECK(idx[i] == -1);

    // Hand formula for each position: k byte is page_byte[phys]; q=1.0;
    // dot uses the same 8-way blocked order as the device/host oracle.
    for (int p = 0; p < L; ++p) {
      int lp = p / P;
      int phys = btab[row * 4 + lp];
      std::vector<uint8_t> kv(D, page_byte[phys]);
      std::vector<uint8_t> qv(D, 0x38);
      float dot = si4::si4_dot128_host(kv.data(), qv.data());
      float vh[H];
      for (int h = 0; h < H; ++h) vh[h] = dot;  // q=1, kscale=1, w=1
      float expect = si4::si4_head_sum_host(vh);
      CHECK(si4::cpu_score_at(in, row, p) == expect);
    }

    // Block oracle: 3 blocks; last (block 2) pinned +inf.
    std::vector<float> bs = si4::cpu_block_scores(in, row);
    CHECK((int)bs.size() == npages);
    CHECK(std::isinf(bs[npages - 1]) && bs[npages - 1] > 0);
  }

  // Mask: clear ~half the bits; oracle must emit -inf scores for masked p.
  std::vector<uint32_t> mask((size_t)rows * 1, 0x55555555u);
  in.token_mask = mask.data();
  in.mask_words = 1;
  std::vector<float> s0;
  std::vector<int32_t> i0;
  si4::cpu_oracle_topk(in, 0, si4::kTopK, &i0, &s0);
  for (int p = 0; p < L; ++p) {
    bool valid = ((mask[p >> 5] >> (p & 31)) & 1u) != 0;
    // Find p's score via the oracle scorer directly.
    float sp = si4::cpu_score_at(in, 0, p);
    if (!valid) CHECK(sp == -INFINITY);
  }
  std::cout << "[PASS] test_si4_cpu_oracle_paged_layout\n";
}

}  // namespace

int main() {
  test_budget_enforcement();
  test_cascading_lru_eviction();
  test_bit_exact_l2_and_l3_preload(false);
  test_bit_exact_l2_and_l3_preload(true);
  test_disk_persistence_across_restart();
  test_radix_prefix_sharing();
  test_swa_expiration_and_concurrent_stress();
  test_si4_e4m3_decode_exact();
  test_si4_total_order_and_keys();
  test_si4_streaming_filter_parity();
  test_si4_boundary_tie_overflow_fix();
  test_si4_cpu_oracle_paged_layout();
  std::cout << "ALL HOST KV CACHE TESTS PASSED!\n";
  return 0;
}
