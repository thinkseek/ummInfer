// SPDX-License-Identifier: Apache-2.0
// 3-Tier Hierarchical PagedAttention KV Cache:
//   L1 (GPU HBM3 / device slab) <-> L2 (Pinned Host RAM) <-> L3 (NVMe Disk Store)
//
// Features:
// - Fixed-size paged slab [num_l1_blocks, num_slots, 2, block_size, kv_heads, head_dim]
//   plus optional FP8 E4M3 per-head-token scales [num_l1_blocks, num_slots, 2, block_size, kv_heads].
// - Strict byte-budget enforcement across L1, L2, and L3.
// - Content-addressed chained 64-bit prefix hashing for O(1) Radix prefix sharing.
// - Automatic cascading LRU eviction (L1 -> L2 async D2H DMA -> L3 async disk spill).
// - Proactive asynchronous preload pipeline (L3 NVMe -> L2 Pinned RAM -> L1 HBM3).
// - SWA ring-aware slot partitioning & expired-block reclamation.
// - Compiles cleanly with zero CUDA dependency for host tests and CI.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::kv_cache {

using BlockHash = uint64_t;
inline constexpr BlockHash kInvalidBlockHash = 0;

// On-disk integrity header stored at the start of every L3 `.kvblk` file.
struct alignas(8) DiskBlockHeader {
  uint32_t magic = 0x554D4B56u;  // "UMKV"
  uint32_t version = 1u;
  uint64_t block_hash = 0;
  uint64_t model_fingerprint = 0;
  uint16_t num_slots = 0;
  uint16_t block_size = 0;
  uint16_t kv_heads = 0;
  uint16_t head_dim = 0;
  uint32_t fp8_kv = 0;
  uint32_t reserved = 0;
  uint64_t data_bytes = 0;
  uint64_t scale_bytes = 0;
  uint64_t payload_checksum = 0;
};
static_assert(sizeof(DiskBlockHeader) == 64, "DiskBlockHeader must be 64 bytes");

struct TieredKvConfig {
  // Paged tensor geometry (defaults match flagship Inkling-2-Mini).
  int num_slots = 48;
  int kv_heads = 8;
  int head_dim = 128;
  int block_size = 16;
  bool fp8_kv = false;

  // Explicit per-tier byte budgets.
  // Physical block counts are computed via floor(budget / page_bytes), so
  // allocated storage NEVER exceeds the configured budget on any tier.
  uint64_t l1_budget_bytes = 256ull * 1024 * 1024;
  uint64_t l2_ram_budget_bytes = 512ull * 1024 * 1024;
  uint64_t l3_disk_budget_bytes = 0;
  std::string l3_disk_dir;
  bool l3_fsync = false;

  // Model / quantization salt folded into prefix block hashes.
  uint64_t model_fingerprint = 0x494E4B324D494E49ull;  // "INK2MINI"

  // CUDA execution controls (ignored in pure-host builds).
  int cuda_device = 0;
  bool enable_cuda = true;

  // Optional per-slot SWA window sizes (empty => all Global; otherwise length
  // num_slots where 0 = Global attention and >0 = SWA window tokens, e.g. 1024).
  std::vector<int> slot_swa_windows;

  size_t elem_bytes() const { return fp8_kv ? 1u : 2u; }

  size_t data_bytes_per_page() const {
    return static_cast<size_t>(num_slots) * 2u *
           static_cast<size_t>(block_size) *
           static_cast<size_t>(kv_heads) *
           static_cast<size_t>(head_dim) * elem_bytes();
  }

  size_t scale_bytes_per_page() const {
    if (!fp8_kv) return 0u;
    return static_cast<size_t>(num_slots) * 2u *
           static_cast<size_t>(block_size) *
           static_cast<size_t>(kv_heads) * sizeof(float);
  }

  size_t bytes_per_page() const {
    return data_bytes_per_page() + scale_bytes_per_page();
  }

  size_t disk_bytes_per_page() const {
    return sizeof(DiskBlockHeader) + bytes_per_page();
  }

  bool is_swa_slot(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slot_swa_windows.size())) {
      return false;
    }
    return slot_swa_windows[slot] > 0;
  }

  int swa_window_for_slot(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slot_swa_windows.size())) {
      return 0;
    }
    return slot_swa_windows[slot];
  }

  int num_swa_slots() const {
    int count = 0;
    for (int w : slot_swa_windows) {
      if (w > 0) ++count;
    }
    return count;
  }

  int num_global_slots() const { return num_slots - num_swa_slots(); }

  // Overlay environment variables:
  //   UMM_KV_L1_MB, UMM_KV_L2_MB, UMM_KV_L3_MB, UMM_KV_L3_DIR,
  //   UMM_KV_BLOCK_SIZE, UMM_KV_FP8
  static TieredKvConfig from_env();
  static TieredKvConfig from_env(const TieredKvConfig& defaults);

  // Preset matching flagship Inkling-2-Mini (48 cache slots, 8 KV heads,
  // head_dim=128, block_size=16, SWA-1024 + Global slot layout).
  static TieredKvConfig inkling2_default(uint64_t l1_mb = 256,
                                         uint64_t l2_mb = 512,
                                         uint64_t l3_mb = 0,
                                         const std::string& l3_dir = "",
                                         bool fp8_kv = false);
};

struct TieredKvStats {
  uint64_t l1_blocks_total = 0;
  uint64_t l1_blocks_used = 0;
  uint64_t l1_blocks_pinned = 0;
  uint64_t l1_bytes_used = 0;

  uint64_t l2_blocks_total = 0;
  uint64_t l2_blocks_used = 0;
  uint64_t l2_bytes_used = 0;

  uint64_t l3_blocks_total = 0;
  uint64_t l3_blocks_used = 0;
  uint64_t l3_bytes_used = 0;

  uint64_t l1_hits = 0;
  uint64_t l2_hits = 0;
  uint64_t l3_hits = 0;
  uint64_t misses = 0;

  uint64_t evictions_l1_to_l2 = 0;
  uint64_t evictions_l2_to_l3 = 0;
  uint64_t evictions_l3_drop = 0;

  uint64_t preloads_issued = 0;
  uint64_t preloads_completed = 0;

  uint64_t bytes_h2d = 0;
  uint64_t bytes_d2h = 0;
  uint64_t bytes_disk_read = 0;
  uint64_t bytes_disk_write = 0;

  double avg_preload_ms = 0.0;
};

struct PreloadResult {
  // Pinned physical L1 block IDs for each matched full prefix block [0..N-1].
  // Caller owns one pin reference per returned block and MUST later call
  // release_sequence_blocks(block_table).
  std::vector<int32_t> block_table;
  int matched_prefix_tokens = 0;
  int l1_hits = 0;
  int l2_hits = 0;
  int l3_hits = 0;
  int misses = 0;
  double elapsed_ms = 0.0;
};

struct SequenceAllocation {
  // Complete pinned physical L1 block table covering
  // matched_prefix_tokens + uncached tail + requested extra_tokens.
  std::vector<int32_t> block_table;
  int matched_prefix_tokens = 0;
  int total_blocks = 0;
  int l1_hits = 0;
  int l2_hits = 0;
  int l3_hits = 0;
  int misses = 0;
  double preload_ms = 0.0;
};

struct PreloadTask;

class PreloadHandle {
 public:
  PreloadHandle() = default;
  explicit PreloadHandle(std::shared_ptr<PreloadTask> task)
      : task_(std::move(task)) {}

  bool valid() const { return task_ != nullptr; }
  bool is_ready() const;

 private:
  friend class TieredPagedKvCache;
  std::shared_ptr<PreloadTask> task_;
};

class TieredPagedKvCache {
 public:
  explicit TieredPagedKvCache(const TieredKvConfig& cfg);
  ~TieredPagedKvCache();

  TieredPagedKvCache(const TieredPagedKvCache&) = delete;
  TieredPagedKvCache& operator=(const TieredPagedKvCache&) = delete;

  const TieredKvConfig& config() const;
  bool is_cuda_backed() const;

  size_t data_bytes_per_page() const;
  size_t scale_bytes_per_page() const;
  size_t bytes_per_page() const;

  // Device pointer (when CUDA-backed) or host-emulated pointer (when host-only)
  // to contiguous L1 KV slab:
  //   data:   [num_l1_blocks, num_slots, 2, block_size, kv_heads, head_dim]
  //   scales: [num_l1_blocks, num_slots, 2, block_size, kv_heads] (FP32, nullptr if !fp8_kv)
  void* l1_data_ptr();
  const void* l1_data_ptr() const;
  float* l1_scales_ptr();
  const float* l1_scales_ptr() const;

  // Byte offset of physical block `phys_block` within l1_data_ptr() / l1_scales_ptr().
  size_t l1_data_offset(int32_t phys_block) const;
  size_t l1_scale_offset(int32_t phys_block) const;

  // Content-addressed chained 64-bit prefix hashing.
  BlockHash seed_hash() const;
  static BlockHash hash_block_step(BlockHash parent_hash, const int* tokens,
                                   int count);
  std::vector<BlockHash> compute_prefix_hashes(
      const std::vector<int>& token_ids) const;

  // ---- Block Allocation, Commit & Release ----------------------------------

  // Allocate one fresh private (unindexed, pinned) physical L1 block.
  // Automatically evicts LRU unpinned L1 blocks -> L2 -> L3 if L1 is full.
  // If `cuda_stream` is provided in CUDA mode, orders any prior D2H eviction
  // on this recycled slot ahead of work on `cuda_stream` without CPU stall.
  int32_t allocate_block(void* cuda_stream = nullptr);

  // Publish a full private L1 block under `block_hash` into the content-addressed
  // prefix index. If `block_hash` already exists in L1, deduplicates: pins the
  // canonical block, frees `phys_block`, and returns the canonical block ID.
  // Otherwise binds `phys_block` to `block_hash` and returns `phys_block`.
  int32_t commit_block(int32_t phys_block, BlockHash block_hash);

  // Commit all newly-completed full prefix blocks in `block_table` matching
  // `token_ids` starting at logical block `start_logical_block`. Updates
  // `block_table[lb]` in place if deduplication occurs.
  void commit_sequence_blocks(std::vector<int32_t>& block_table,
                              const std::vector<int>& token_ids,
                              int start_logical_block = 0);

  // Decrement pin count on every non-negative block ID in `block_table`.
  // Blocks reaching pin_count == 0 move to the L1 LRU evictable list (staying
  // warm in L1 if committed, or returning immediately to the free list if private).
  void release_sequence_blocks(const std::vector<int32_t>& block_table);

  // ---- Proactive 3-Tier Async Preload & Resolution -------------------------

  // Asynchronously hashes full prefix blocks of `token_ids`, checks L1 -> L2 -> L3,
  // and pipelines L3 (NVMe) -> L2 (Pinned RAM) -> L1 (HBM3) in background.
  PreloadHandle preload_prefix(const std::vector<int>& token_ids);

  // Waits for a preload handle to finish. If `cuda_stream` is non-null in CUDA
  // mode, inserts GPU-side event waits on `cuda_stream` so H2D transfers finish
  // before downstream attention kernels; if `cuda_stream == nullptr`, ensures
  // H2D transfers have completed on host before returning.
  PreloadResult await_preload(PreloadHandle& handle,
                              void* cuda_stream = nullptr);

  // Convenience synchronous resolution: preloads matching prefix blocks across
  // L1/L2/L3 and allocates fresh L1 blocks for any remaining tail + extra tokens.
  SequenceAllocation resolve_sequence_blocks(const std::vector<int>& token_ids,
                                             int extra_tokens = 0,
                                             void* cuda_stream = nullptr);

  // ---- SWA Ring-Aware Expiration Helpers -----------------------------------

  // Returns logical block indices completely outside `swa_window` for `seq_len`.
  std::vector<int> expired_swa_logical_blocks(int seq_len,
                                              int swa_window) const;

  // Releases logical blocks in `block_table` expired beyond `swa_window` and
  // sets their entries in `block_table` to -1. When `discard_without_spill` is
  // true and an expired block has no other pins, returns it directly to the L1
  // free list without wasting L2/L3 eviction bandwidth.
  int release_swa_expired_blocks(std::vector<int32_t>& block_table, int seq_len,
                                 int swa_window,
                                 bool discard_without_spill = true);

  // ---- Host <-> L1 Data Helpers & Sync -------------------------------------

  // Copy full page payload between host memory and physical L1 block.
  void write_l1_block_from_host(int32_t phys_block, const void* data,
                                const float* scales = nullptr,
                                void* cuda_stream = nullptr);
  void read_l1_block_to_host(int32_t phys_block, void* data,
                             float* scales = nullptr,
                             void* cuda_stream = nullptr) const;

  // Copy a host block_table to device memory (or memcpy in host-only mode).
  void sync_block_table_to_device(const std::vector<int32_t>& block_table,
                                  int32_t* dst_block_table,
                                  void* cuda_stream = nullptr) const;

  // Wait for all in-flight async D2H/H2D transfers and L2 -> L3 disk spills.
  void flush_async();

  // Check which tier currently holds `block_hash`: 1 (L1), 2 (L2), 3 (L3), or 0 (miss).
  int locate_block_tier(BlockHash block_hash) const;

  // Thread-safe telemetry snapshot.
  TieredKvStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Utility checksum (FNV-1a 64-bit mixed with length) used for L3 disk integrity.
uint64_t compute_payload_checksum(const void* data, size_t data_bytes,
                                  const void* scales, size_t scale_bytes);

}  // namespace umminfer::kv_cache
