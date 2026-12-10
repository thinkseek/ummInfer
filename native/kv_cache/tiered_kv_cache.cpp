// SPDX-License-Identifier: Apache-2.0
#include "tiered_kv_cache.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <list>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#ifdef UMM_KV_CACHE_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace umminfer::kv_cache {

namespace {

constexpr uint32_t kDiskMagic = 0x554D4B56u;  // "UMKV"
constexpr uint32_t kDiskVersion = 1u;
constexpr size_t kMaxPendingSpills = 64;

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

inline uint64_t fnv1a_bytes(const void* ptr, size_t len,
                            uint64_t h = 14695981039346656037ull) {
  const auto* p = static_cast<const uint8_t*>(ptr);
  // Process 8 bytes at a time for high throughput on multi-MB KV pages.
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, sizeof(word));
    h ^= word;
    h *= 1099511628211ull;
    h ^= (h >> 33);
  }
  for (; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

void* alloc_aligned_host(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  const size_t align = 64;
  const size_t padded = ((bytes + align - 1) / align) * align;
  if (posix_memalign(&ptr, align, padded) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  std::memset(ptr, 0, padded);
  return ptr;
}

bool pwrite_all(int fd, const void* buf, size_t len, off_t offset) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pwrite(fd, p + done, len - done,
                         offset + static_cast<off_t>(done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool pread_all(int fd, void* buf, size_t len, off_t offset) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pread(fd, p + done, len - done,
                        offset + static_cast<off_t>(done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

std::string hash_to_hex(BlockHash h) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(h));
  return std::string(buf);
}

bool parse_hex_hash(const std::string& stem, BlockHash& out) {
  if (stem.size() != 16) return false;
  uint64_t val = 0;
  for (char c : stem) {
    val <<= 4;
    if (c >= '0' && c <= '9') {
      val |= static_cast<uint64_t>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      val |= static_cast<uint64_t>(10 + (c - 'a'));
    } else if (c >= 'A' && c <= 'F') {
      val |= static_cast<uint64_t>(10 + (c - 'A'));
    } else {
      return false;
    }
  }
  out = val;
  return val != kInvalidBlockHash;
}

bool parse_env_u64(const char* name, uint64_t& out) {
  const char* v = std::getenv(name);
  if (!v || !*v) return false;
  char* end = nullptr;
  unsigned long long parsed = std::strtoull(v, &end, 10);
  if (end == v) return false;
  out = static_cast<uint64_t>(parsed);
  return true;
}

bool parse_env_bool(const char* name, bool& out) {
  const char* v = std::getenv(name);
  if (!v || !*v) return false;
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
      std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
      std::strcmp(v, "on") == 0) {
    out = true;
    return true;
  }
  if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
      std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
      std::strcmp(v, "off") == 0) {
    out = false;
    return true;
  }
  return false;
}

#ifdef UMM_KV_CACHE_HAS_CUDA
#define KV_CUDA_CHECK(expr)                                          \
  do {                                                               \
    cudaError_t err__ = (expr);                                      \
    if (err__ != cudaSuccess) {                                      \
      throw std::runtime_error(std::string("KV CUDA error: ") +      \
                               cudaGetErrorString(err__) + " @ " +   \
                               __FILE__ + ":" +                      \
                               std::to_string(__LINE__));            \
    }                                                                \
  } while (0)
#endif

}  // namespace

uint64_t compute_payload_checksum(const void* data, size_t data_bytes,
                                  const void* scales, size_t scale_bytes) {
  uint64_t h = fnv1a_bytes(data, data_bytes);
  if (scales != nullptr && scale_bytes > 0) {
    h = fnv1a_bytes(scales, scale_bytes, h ^ 0x517CC1B727220A95ull);
  }
  return splitmix64(h ^ (static_cast<uint64_t>(data_bytes) << 1) ^
                    static_cast<uint64_t>(scale_bytes));
}

TieredKvConfig TieredKvConfig::from_env() {
  return from_env(TieredKvConfig{});
}

TieredKvConfig TieredKvConfig::from_env(const TieredKvConfig& defaults) {
  TieredKvConfig cfg = defaults;
  uint64_t mb = 0;
  if (parse_env_u64("UMM_KV_L1_MB", mb)) {
    cfg.l1_budget_bytes = mb * 1024ull * 1024ull;
  }
  if (parse_env_u64("UMM_KV_L2_MB", mb)) {
    cfg.l2_ram_budget_bytes = mb * 1024ull * 1024ull;
  }
  if (parse_env_u64("UMM_KV_L3_MB", mb)) {
    cfg.l3_disk_budget_bytes = mb * 1024ull * 1024ull;
  }
  if (const char* dir = std::getenv("UMM_KV_L3_DIR"); dir && *dir) {
    cfg.l3_disk_dir = dir;
  }
  uint64_t bs = 0;
  if (parse_env_u64("UMM_KV_BLOCK_SIZE", bs) && bs > 0) {
    cfg.block_size = static_cast<int>(bs);
  }
  bool fp8 = cfg.fp8_kv;
  if (parse_env_bool("UMM_KV_FP8", fp8)) {
    cfg.fp8_kv = fp8;
  }
  return cfg;
}

TieredKvConfig TieredKvConfig::inkling2_default(uint64_t l1_mb, uint64_t l2_mb,
                                                uint64_t l3_mb,
                                                const std::string& l3_dir,
                                                bool fp8_kv) {
  TieredKvConfig cfg;
  cfg.num_slots = 48;
  cfg.kv_heads = 8;
  cfg.head_dim = 128;
  cfg.block_size = 16;
  cfg.fp8_kv = fp8_kv;
  cfg.l1_budget_bytes = l1_mb * 1024ull * 1024ull;
  cfg.l2_ram_budget_bytes = l2_mb * 1024ull * 1024ull;
  cfg.l3_disk_budget_bytes = l3_mb * 1024ull * 1024ull;
  cfg.l3_disk_dir = l3_dir;
  // Flagship Inkling-2-Mini 3-pass Loop Transformer slot layout:
  // 24 base slots (layers 0..23) + 12 pass-1 slots (layers 6..17) +
  // 12 pass-2 slots (layers 6..17). Full attention every 6th layer ((i+1)%6==0).
  cfg.slot_swa_windows.assign(48, 1024);
  for (int i = 0; i < 24; ++i) {
    if ((i + 1) % 6 == 0) cfg.slot_swa_windows[i] = 0;
  }
  for (int p = 1; p < 3; ++p) {
    const int offset = 24 + (p - 1) * 12;
    for (int l = 0; l < 12; ++l) {
      const int layer = 6 + l;
      if ((layer + 1) % 6 == 0) cfg.slot_swa_windows[offset + l] = 0;
    }
  }
  return cfg;
}

struct PreloadTask {
  std::vector<int> token_ids;
  std::chrono::steady_clock::time_point issued_at;

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  std::exception_ptr error;
  PreloadResult result;

#ifdef UMM_KV_CACHE_HAS_CUDA
  cudaEvent_t h2d_done_event = nullptr;
  bool has_h2d_event = false;
  ~PreloadTask() {
    if (h2d_done_event != nullptr) {
      cudaEventDestroy(h2d_done_event);
      h2d_done_event = nullptr;
    }
  }
#endif
};

bool PreloadHandle::is_ready() const {
  if (!task_) return false;
  std::lock_guard<std::mutex> lk(task_->mu);
  return task_->done;
}

struct TieredPagedKvCache::Impl {
  struct L1Slot {
    int32_t id = -1;
    BlockHash hash = kInvalidBlockHash;
    int pin_count = 0;
    bool in_use = false;
    bool in_lru = false;
    std::list<int32_t>::iterator lru_it;
#ifdef UMM_KV_CACHE_HAS_CUDA
    cudaEvent_t evict_done_event = nullptr;
    bool has_evict_event = false;
    cudaEvent_t write_done_event = nullptr;
    bool has_write_event = false;
#endif
  };

  struct L2Slot {
    int32_t id = -1;
    BlockHash hash = kInvalidBlockHash;
    int pin_count = 0;
    bool in_use = false;
    bool in_lru = false;
    std::list<int32_t>::iterator lru_it;
#ifdef UMM_KV_CACHE_HAS_CUDA
    cudaEvent_t d2h_done_event = nullptr;
    bool has_d2h_event = false;
#endif
  };

  struct L3Entry {
    BlockHash hash = kInvalidBlockHash;
    std::string path;
    std::list<BlockHash>::iterator lru_it;
  };

  struct SpillJob {
    BlockHash hash = kInvalidBlockHash;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scales;
    // FIFO sequence assigned at enqueue. Parallel workers may finish writes in
    // any order; L3 LRU registration must follow this order so budget eviction
    // drops the logically oldest block rather than the slowest-written one.
    uint64_t order_seq = 0;
  };

  TieredKvConfig cfg;
  bool cuda_backed = false;
  size_t data_bytes = 0;
  size_t scale_bytes = 0;
  size_t page_bytes = 0;
  size_t disk_page_bytes = 0;
  BlockHash seed = 0;

  uint64_t num_l1 = 0;
  uint64_t num_l2 = 0;
  uint64_t num_l3 = 0;

  // Storage slabs
  uint8_t* l1_data = nullptr;
  float* l1_scales = nullptr;
  uint8_t* l2_data = nullptr;
  float* l2_scales = nullptr;

  // Double-buffered parallel-wave pinned staging buffers for L3 -> L2 -> L1 preload pipeline.
  // Wave `w` in {0, 1} holds `preload_wave_slots` contiguous disk-page staging buffers so up to
  // `preload_wave_slots` L3 blocks are read & checksum-verified in parallel across CPU threads
  // while the previous wave's H2D PCIe Gen5 DMA is in flight on `h2d_stream`.
  size_t preload_wave_slots = 1;
  std::vector<uint8_t*> preload_stage_raw;  // size = 2 * preload_wave_slots
#ifdef UMM_KV_CACHE_HAS_CUDA
  cudaStream_t h2d_stream = nullptr;
  cudaStream_t d2h_stream = nullptr;
  cudaEvent_t preload_wave_ev[2] = {nullptr, nullptr};
  bool preload_wave_busy[2] = {false, false};
#endif

  // Parallel L3 I/O reader worker pool (only spawned when num_l3 > 0).
  struct L3ReadItem {
    BlockHash hash = kInvalidBlockHash;
    std::shared_ptr<SpillJob> spill_hit;
    std::string l3_path;
    uint8_t* dst_raw = nullptr;
    bool from_disk = false;
    bool read_ok = false;
  };
  struct L3ReadBatch {
    std::vector<L3ReadItem> items;
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_count{0};
  };
  std::mutex l3_io_mu;
  std::condition_variable l3_io_cv;
  std::condition_variable l3_io_done_cv;
  L3ReadBatch* active_l3_batch = nullptr;
  uint64_t l3_batch_epoch = 0;
  std::vector<std::thread> l3_read_threads;

  // Protected by mu_
  mutable std::mutex mu;
  std::vector<L1Slot> l1_slots;
  std::vector<int32_t> l1_free;
  std::list<int32_t> l1_lru;  // front = MRU, back = LRU (only unpinned blocks)
  std::unordered_map<BlockHash, int32_t> l1_index;

  std::vector<L2Slot> l2_slots;
  std::vector<int32_t> l2_free;
  std::list<int32_t> l2_lru;  // front = MRU, back = LRU
  std::unordered_map<BlockHash, int32_t> l2_index;

  std::list<BlockHash> l3_lru;  // front = MRU, back = LRU
  std::unordered_map<BlockHash, L3Entry> l3_index;

  // In-flight L2 -> L3 spill jobs so preload never misses a recently evicted block
  std::unordered_map<BlockHash, std::shared_ptr<SpillJob>> inflight_spills;

  TieredKvStats stats;
  double total_preload_ms = 0.0;

  // Parallel spill background workers + recycled staging buffers (avoids per-eviction mmap/TLB shootdowns).
  std::mutex spill_mu;
  std::condition_variable spill_cv;
  std::deque<std::shared_ptr<SpillJob>> spill_queue;
  std::vector<std::vector<uint8_t>> spill_data_pool;
  std::vector<std::vector<uint8_t>> spill_scale_pool;
  size_t spill_active = 0;
  bool stop_workers = false;
  uint64_t next_spill_seq = 0;
  std::atomic<uint64_t> tmp_file_seq{0};
  std::mutex l3_rename_mu;
  // Enqueue-order gate: spill workers write in parallel but register L3 LRU
  // entries in enqueue order, so completion order cannot reorder LRU eviction.
  std::mutex order_mu;
  std::condition_variable order_cv;
  uint64_t next_reg_seq = 0;
  std::vector<std::thread> spill_threads;

  // Preload background worker
  std::mutex preload_mu;
  std::condition_variable preload_cv;
  std::deque<std::shared_ptr<PreloadTask>> preload_queue;
  size_t preload_active = 0;
  std::thread preload_thread;

  explicit Impl(const TieredKvConfig& config) : cfg(config) {
    if (cfg.num_slots <= 0 || cfg.kv_heads <= 0 || cfg.head_dim <= 0 ||
        cfg.block_size <= 0) {
      throw std::invalid_argument(
          "TieredKvConfig geometry parameters must all be positive");
    }
    data_bytes = cfg.data_bytes_per_page();
    scale_bytes = cfg.scale_bytes_per_page();
    page_bytes = cfg.bytes_per_page();
    disk_page_bytes = cfg.disk_bytes_per_page();

    num_l1 = cfg.l1_budget_bytes / page_bytes;
    if (num_l1 == 0) {
      throw std::invalid_argument(
          "l1_budget_bytes (" + std::to_string(cfg.l1_budget_bytes) +
          ") is smaller than 1 page (" + std::to_string(page_bytes) + " bytes)");
    }
    num_l2 = cfg.l2_ram_budget_bytes / page_bytes;
    if (!cfg.l3_disk_dir.empty() && cfg.l3_disk_budget_bytes >= disk_page_bytes) {
      num_l3 = cfg.l3_disk_budget_bytes / disk_page_bytes;
    } else {
      num_l3 = 0;
    }

    // Seed hash binds model_fingerprint + KV layout + dtype.
    uint64_t layout_words[6] = {
        cfg.model_fingerprint,
        static_cast<uint64_t>(cfg.num_slots),
        static_cast<uint64_t>(cfg.kv_heads),
        static_cast<uint64_t>(cfg.head_dim),
        static_cast<uint64_t>(cfg.block_size),
        static_cast<uint64_t>(cfg.fp8_kv ? 1 : 0),
    };
    seed = splitmix64(fnv1a_bytes(layout_words, sizeof(layout_words)));
    if (seed == kInvalidBlockHash) seed = 0x123456789ABCDEF0ull;

#ifdef UMM_KV_CACHE_HAS_CUDA
    cuda_backed = cfg.enable_cuda;
#else
    cuda_backed = false;
#endif

    // Size double-buffered wave staging: 8 parallel slots/wave for pages <= 8 MiB,
    // 2 slots/wave for larger pages.
    preload_wave_slots =
        (disk_page_bytes <= 8ull * 1024 * 1024) ? 8u : 2u;

    allocate_slabs();
    init_tables();
    if (num_l3 > 0) {
      init_l3_directory();
      const unsigned hw = std::thread::hardware_concurrency();
      const size_t n_io = std::min<size_t>(
          preload_wave_slots,
          std::max<size_t>(4u, hw >= 16 ? 8u : (hw > 1 ? hw / 2u : 2u)));
      l3_read_threads.reserve(n_io);
      for (size_t i = 0; i < n_io; ++i) {
        l3_read_threads.emplace_back([this]() { l3_io_worker_loop(); });
      }
      const size_t n_spill =
          std::max<size_t>(4u, hw >= 16 ? 8u : (hw > 1 ? hw / 2u : 2u));
      spill_threads.reserve(n_spill);
      for (size_t i = 0; i < n_spill; ++i) {
        spill_threads.emplace_back([this]() { spill_worker_loop(); });
      }
    }

    stats.l1_blocks_total = num_l1;
    stats.l2_blocks_total = num_l2;
    stats.l3_blocks_total = num_l3;

    preload_thread = std::thread([this]() { preload_worker_loop(); });
  }

  ~Impl() {
    try {
      flush_async();
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> lk1(spill_mu);
      std::lock_guard<std::mutex> lk2(preload_mu);
      std::lock_guard<std::mutex> lk3(l3_io_mu);
      stop_workers = true;
    }
    spill_cv.notify_all();
    preload_cv.notify_all();
    l3_io_cv.notify_all();
    for (auto& t : spill_threads) {
      if (t.joinable()) t.join();
    }
    if (preload_thread.joinable()) preload_thread.join();
    for (auto& t : l3_read_threads) {
      if (t.joinable()) t.join();
    }
    free_slabs();
  }

  void allocate_slabs() {
    const size_t total_stage = 2u * preload_wave_slots;
    preload_stage_raw.assign(total_stage, nullptr);
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed) {
      KV_CUDA_CHECK(cudaSetDevice(cfg.cuda_device));
      KV_CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking));
      KV_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));

      KV_CUDA_CHECK(cudaMalloc(&l1_data, num_l1 * data_bytes));
      KV_CUDA_CHECK(cudaMemset(l1_data, 0, num_l1 * data_bytes));
      if (scale_bytes > 0) {
        KV_CUDA_CHECK(cudaMalloc(&l1_scales, num_l1 * scale_bytes));
        KV_CUDA_CHECK(cudaMemset(l1_scales, 0, num_l1 * scale_bytes));
      }
      if (num_l2 > 0) {
        KV_CUDA_CHECK(
            cudaHostAlloc(&l2_data, num_l2 * data_bytes, cudaHostAllocPortable));
        std::memset(l2_data, 0, num_l2 * data_bytes);
        if (scale_bytes > 0) {
          KV_CUDA_CHECK(cudaHostAlloc(&l2_scales, num_l2 * scale_bytes,
                                      cudaHostAllocPortable));
          std::memset(l2_scales, 0, num_l2 * scale_bytes);
        }
      }
      for (size_t i = 0; i < total_stage; ++i) {
        KV_CUDA_CHECK(cudaHostAlloc(&preload_stage_raw[i], disk_page_bytes,
                                    cudaHostAllocPortable));
      }
      for (int w = 0; w < 2; ++w) {
        KV_CUDA_CHECK(
            cudaEventCreateWithFlags(&preload_wave_ev[w], cudaEventDisableTiming));
      }
      return;
    }
#endif
    l1_data = static_cast<uint8_t*>(alloc_aligned_host(num_l1 * data_bytes));
    if (scale_bytes > 0) {
      l1_scales = static_cast<float*>(alloc_aligned_host(num_l1 * scale_bytes));
    }
    if (num_l2 > 0) {
      l2_data = static_cast<uint8_t*>(alloc_aligned_host(num_l2 * data_bytes));
      if (scale_bytes > 0) {
        l2_scales =
            static_cast<float*>(alloc_aligned_host(num_l2 * scale_bytes));
      }
    }
    for (size_t i = 0; i < total_stage; ++i) {
      preload_stage_raw[i] =
          static_cast<uint8_t*>(alloc_aligned_host(disk_page_bytes));
    }
  }

  void free_slabs() {
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed) {
      cudaSetDevice(cfg.cuda_device);
      if (h2d_stream) cudaStreamSynchronize(h2d_stream);
      if (d2h_stream) cudaStreamSynchronize(d2h_stream);
      for (auto& s : l1_slots) {
        if (s.evict_done_event) cudaEventDestroy(s.evict_done_event);
        if (s.write_done_event) cudaEventDestroy(s.write_done_event);
      }
      for (auto& s : l2_slots) {
        if (s.d2h_done_event) cudaEventDestroy(s.d2h_done_event);
      }
      for (int w = 0; w < 2; ++w) {
        if (preload_wave_ev[w]) cudaEventDestroy(preload_wave_ev[w]);
      }
      for (uint8_t* ptr : preload_stage_raw) {
        if (ptr) cudaFreeHost(ptr);
      }
      preload_stage_raw.clear();
      if (l1_data) cudaFree(l1_data);
      if (l1_scales) cudaFree(l1_scales);
      if (l2_data) cudaFreeHost(l2_data);
      if (l2_scales) cudaFreeHost(l2_scales);
      if (h2d_stream) cudaStreamDestroy(h2d_stream);
      if (d2h_stream) cudaStreamDestroy(d2h_stream);
      return;
    }
#endif
    for (uint8_t* ptr : preload_stage_raw) {
      std::free(ptr);
    }
    preload_stage_raw.clear();
    std::free(l1_data);
    std::free(l1_scales);
    std::free(l2_data);
    std::free(l2_scales);
  }

  void init_tables() {
    l1_slots.resize(num_l1);
    l1_free.reserve(num_l1);
    for (int32_t i = static_cast<int32_t>(num_l1) - 1; i >= 0; --i) {
      l1_slots[i].id = i;
#ifdef UMM_KV_CACHE_HAS_CUDA
      if (cuda_backed) {
        KV_CUDA_CHECK(cudaEventCreateWithFlags(&l1_slots[i].evict_done_event,
                                               cudaEventDisableTiming));
        KV_CUDA_CHECK(cudaEventCreateWithFlags(&l1_slots[i].write_done_event,
                                               cudaEventDisableTiming));
      }
#endif
      l1_free.push_back(i);
    }

    l2_slots.resize(num_l2);
    l2_free.reserve(num_l2);
    for (int32_t i = static_cast<int32_t>(num_l2) - 1; i >= 0; --i) {
      l2_slots[i].id = i;
#ifdef UMM_KV_CACHE_HAS_CUDA
      if (cuda_backed) {
        KV_CUDA_CHECK(cudaEventCreateWithFlags(&l2_slots[i].d2h_done_event,
                                               cudaEventDisableTiming));
      }
#endif
      l2_free.push_back(i);
    }
  }

  std::string l3_path_for(BlockHash h) const {
    return (std::filesystem::path(cfg.l3_disk_dir) /
            (hash_to_hex(h) + ".kvblk"))
        .string();
  }

  bool header_matches_config(const DiskBlockHeader& hdr, BlockHash expected_hash) const {
    return hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
           hdr.block_hash == expected_hash &&
           hdr.model_fingerprint == cfg.model_fingerprint &&
           hdr.num_slots == static_cast<uint16_t>(cfg.num_slots) &&
           hdr.block_size == static_cast<uint16_t>(cfg.block_size) &&
           hdr.kv_heads == static_cast<uint16_t>(cfg.kv_heads) &&
           hdr.head_dim == static_cast<uint16_t>(cfg.head_dim) &&
           hdr.fp8_kv == static_cast<uint32_t>(cfg.fp8_kv ? 1 : 0) &&
           hdr.data_bytes == data_bytes && hdr.scale_bytes == scale_bytes;
  }

  void init_l3_directory() {
    namespace fs = std::filesystem;
    fs::create_directories(cfg.l3_disk_dir);

    struct Discovered {
      BlockHash hash;
      std::string path;
      fs::file_time_type mtime;
    };
    std::vector<Discovered> found;

    for (const auto& entry : fs::directory_iterator(cfg.l3_disk_dir)) {
      if (!entry.is_regular_file()) continue;
      const auto fname = entry.path().filename().string();
      // Remove orphaned temporary files left by any crashed process.
      if (fname.find(".kvblk.tmp.") != std::string::npos) {
        std::error_code ec;
        fs::remove(entry.path(), ec);
        continue;
      }
      if (entry.path().extension() != ".kvblk") continue;
      BlockHash h = 0;
      if (!parse_hex_hash(entry.path().stem().string(), h)) continue;

      std::error_code ec;
      const auto fsize = entry.file_size(ec);
      if (ec || fsize != disk_page_bytes) {
        fs::remove(entry.path(), ec);
        continue;
      }
      int fd = ::open(entry.path().c_str(), O_RDONLY);
      if (fd < 0) continue;
      DiskBlockHeader hdr{};
      bool ok = pread_all(fd, &hdr, sizeof(hdr), 0) && header_matches_config(hdr, h);
      ::close(fd);
      if (!ok) {
        // Leave blocks belonging to a different model_fingerprint untouched,
        // only unlink corrupt/truncated files.
        if (hdr.magic != kDiskMagic || hdr.version != kDiskVersion) {
          fs::remove(entry.path(), ec);
        }
        continue;
      }
      found.push_back(Discovered{h, entry.path().string(), entry.last_write_time(ec)});
    }

    // Oldest first so newest ends up at front (MRU) of l3_lru.
    std::sort(found.begin(), found.end(),
              [](const Discovered& a, const Discovered& b) {
                return a.mtime < b.mtime;
              });

    for (const auto& d : found) {
      l3_lru.push_front(d.hash);
      l3_index[d.hash] = L3Entry{d.hash, d.path, l3_lru.begin()};
    }

    // Enforce l3 budget strictly even across restarts.
    while (l3_index.size() > num_l3) {
      BlockHash victim = l3_lru.back();
      l3_lru.pop_back();
      auto it = l3_index.find(victim);
      if (it != l3_index.end()) {
        std::error_code ec;
        fs::remove(it->second.path, ec);
        l3_index.erase(it);
        ++stats.evictions_l3_drop;
      }
    }
    stats.l3_blocks_used = l3_index.size();
    stats.l3_bytes_used = stats.l3_blocks_used * disk_page_bytes;
  }

  // ---- LRU list helpers (caller holds mu) ----------------------------------
  void l1_lru_remove_locked(int32_t id) {
    auto& s = l1_slots[id];
    if (s.in_lru) {
      l1_lru.erase(s.lru_it);
      s.in_lru = false;
    }
  }

  void l1_lru_push_mru_locked(int32_t id) {
    auto& s = l1_slots[id];
    if (s.in_lru) {
      l1_lru.splice(l1_lru.begin(), l1_lru, s.lru_it);
    } else {
      l1_lru.push_front(id);
      s.lru_it = l1_lru.begin();
      s.in_lru = true;
    }
  }

  void l2_lru_remove_locked(int32_t id) {
    auto& s = l2_slots[id];
    if (s.in_lru) {
      l2_lru.erase(s.lru_it);
      s.in_lru = false;
    }
  }

  void l2_lru_push_mru_locked(int32_t id) {
    auto& s = l2_slots[id];
    if (s.in_lru) {
      l2_lru.splice(l2_lru.begin(), l2_lru, s.lru_it);
    } else {
      l2_lru.push_front(id);
      s.lru_it = l2_lru.begin();
      s.in_lru = true;
    }
  }

  std::shared_ptr<SpillJob> alloc_spill_job(BlockHash hash) {
    auto job = std::make_shared<SpillJob>();
    job->hash = hash;
    {
      std::lock_guard<std::mutex> slk(spill_mu);
      if (!spill_data_pool.empty()) {
        job->data = std::move(spill_data_pool.back());
        spill_data_pool.pop_back();
      }
      if (scale_bytes > 0 && !spill_scale_pool.empty()) {
        job->scales = std::move(spill_scale_pool.back());
        spill_scale_pool.pop_back();
      }
    }
    if (job->data.size() != data_bytes) job->data.resize(data_bytes);
    if (scale_bytes > 0 && job->scales.size() != scale_bytes) {
      job->scales.resize(scale_bytes);
    }
    return job;
  }

  void recycle_spill_job(std::shared_ptr<SpillJob>& job) {
    if (!job) return;
    // Only recycle once no inflight_spills reader holds a shared_ptr copy.
    if (job.use_count() == 1) {
      std::lock_guard<std::mutex> slk(spill_mu);
      if (spill_data_pool.size() < kMaxPendingSpills) {
        spill_data_pool.push_back(std::move(job->data));
      }
      if (scale_bytes > 0 && spill_scale_pool.size() < kMaxPendingSpills) {
        spill_scale_pool.push_back(std::move(job->scales));
      }
    }
    job.reset();
  }

  void enqueue_spill_job(std::shared_ptr<SpillJob> job) {
    {
      std::unique_lock<std::mutex> slk(spill_mu);
      spill_cv.wait(slk, [this]() {
        return spill_queue.size() < kMaxPendingSpills || stop_workers;
      });
      if (stop_workers) return;
      job->order_seq = next_spill_seq++;
      spill_queue.push_back(std::move(job));
    }
    spill_cv.notify_all();
  }

  // Evict an L2 slot (if full) to L3 disk and return a free L2 slot ID (pinned!).
  // Caller holds `mu` (may temporarily unlock `mu` while synchronizing D2H or
  // waiting on spill backpressure). Returns -1 if L2 is disabled or all pinned.
  int32_t acquire_l2_slot_locked(std::unique_lock<std::mutex>& lk) {
    if (num_l2 == 0) return -1;
    while (true) {
      if (!l2_free.empty()) {
        int32_t id = l2_free.back();
        l2_free.pop_back();
        auto& s = l2_slots[id];
        s.in_use = true;
        s.pin_count = 1;
        s.hash = kInvalidBlockHash;
        s.in_lru = false;
        ++stats.l2_blocks_used;
        stats.l2_bytes_used = stats.l2_blocks_used * page_bytes;
        return id;
      }
      if (l2_lru.empty()) {
        return -1;
      }
      int32_t victim_id = l2_lru.back();
      l2_lru_remove_locked(victim_id);
      auto& vs = l2_slots[victim_id];
      const BlockHash victim_hash = vs.hash;
      // Pin victim while we snapshot it for L3 spill.
      vs.pin_count = 1;
      if (victim_hash != kInvalidBlockHash) {
        l2_index.erase(victim_hash);
      }

      const bool should_spill =
          (num_l3 > 0 && victim_hash != kInvalidBlockHash &&
           l3_index.find(victim_hash) == l3_index.end() &&
           inflight_spills.find(victim_hash) == inflight_spills.end());

#ifdef UMM_KV_CACHE_HAS_CUDA
      cudaEvent_t wait_ev =
          (cuda_backed && vs.has_d2h_event) ? vs.d2h_done_event : nullptr;
      vs.has_d2h_event = false;
#endif
      std::shared_ptr<SpillJob> job;
      if (should_spill) {
        lk.unlock();
#ifdef UMM_KV_CACHE_HAS_CUDA
        if (wait_ev) {
          KV_CUDA_CHECK(cudaEventSynchronize(wait_ev));
        }
#endif
        job = alloc_spill_job(victim_hash);
        std::memcpy(job->data.data(),
                    l2_data + static_cast<size_t>(victim_id) * data_bytes,
                    data_bytes);
        if (scale_bytes > 0) {
          std::memcpy(job->scales.data(),
                      reinterpret_cast<const uint8_t*>(l2_scales) +
                          static_cast<size_t>(victim_id) * scale_bytes,
                      scale_bytes);
        }
        lk.lock();
        if (l3_index.find(victim_hash) == l3_index.end() &&
            inflight_spills.find(victim_hash) == inflight_spills.end()) {
          inflight_spills[victim_hash] = job;
          ++stats.evictions_l2_to_l3;
        } else {
          job.reset();
        }
      } else {
#ifdef UMM_KV_CACHE_HAS_CUDA
        if (wait_ev) {
          lk.unlock();
          KV_CUDA_CHECK(cudaEventSynchronize(wait_ev));
          lk.lock();
        }
#endif
      }

      vs.hash = kInvalidBlockHash;
      vs.in_use = true;
      // Enqueue spill outside `mu` so backpressure wait cannot deadlock spill_thread.
      if (job) {
        lk.unlock();
        enqueue_spill_job(std::move(job));
        lk.lock();
      }
      return victim_id;
    }
  }

  // Acquire a fresh private L1 slot (pinned with pin_count = 1).
  // Caller holds `mu`. Returns -1 if all L1 blocks are pinned.
  int32_t acquire_l1_slot_locked(std::unique_lock<std::mutex>& lk,
                                 bool allow_throw) {
    if (!l1_free.empty()) {
      int32_t id = l1_free.back();
      l1_free.pop_back();
      auto& s = l1_slots[id];
      s.in_use = true;
      s.pin_count = 1;
      s.hash = kInvalidBlockHash;
      s.in_lru = false;
      ++stats.l1_blocks_used;
      ++stats.l1_blocks_pinned;
      stats.l1_bytes_used = stats.l1_blocks_used * page_bytes;
      return id;
    }

    if (l1_lru.empty()) {
      if (allow_throw) {
        throw std::runtime_error(
            "TieredPagedKvCache L1 exhausted: all " + std::to_string(num_l1) +
            " physical blocks are pinned");
      }
      return -1;
    }

    int32_t victim_id = l1_lru.back();
    l1_lru_remove_locked(victim_id);
    auto& vs = l1_slots[victim_id];
    const BlockHash victim_hash = vs.hash;
    vs.pin_count = 1;
    ++stats.l1_blocks_pinned;
    if (victim_hash != kInvalidBlockHash) {
      l1_index.erase(victim_hash);
    }

    // Demote committed victim L1 -> L2 (or directly L1 -> L3 if L2 disabled).
    if (victim_hash != kInvalidBlockHash) {
      const bool already_in_l2 = (l2_index.find(victim_hash) != l2_index.end());
      if (num_l2 > 0 && !already_in_l2) {
        int32_t l2_id = acquire_l2_slot_locked(lk);
        if (l2_id >= 0) {
          auto& l2s = l2_slots[l2_id];
          l2s.hash = victim_hash;
          l2_index[victim_hash] = l2_id;
          ++stats.evictions_l1_to_l2;
          stats.bytes_d2h += page_bytes;

#ifdef UMM_KV_CACHE_HAS_CUDA
          if (cuda_backed) {
            if (vs.has_write_event) {
              KV_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, vs.write_done_event, 0));
            }
            KV_CUDA_CHECK(cudaMemcpyAsync(
                l2_data + static_cast<size_t>(l2_id) * data_bytes,
                l1_data + static_cast<size_t>(victim_id) * data_bytes,
                data_bytes, cudaMemcpyDeviceToHost, d2h_stream));
            if (scale_bytes > 0) {
              KV_CUDA_CHECK(cudaMemcpyAsync(
                  reinterpret_cast<uint8_t*>(l2_scales) +
                      static_cast<size_t>(l2_id) * scale_bytes,
                  reinterpret_cast<const uint8_t*>(l1_scales) +
                      static_cast<size_t>(victim_id) * scale_bytes,
                  scale_bytes, cudaMemcpyDeviceToHost, d2h_stream));
            }
            KV_CUDA_CHECK(cudaEventRecord(vs.evict_done_event, d2h_stream));
            vs.has_evict_event = true;
            KV_CUDA_CHECK(cudaEventRecord(l2s.d2h_done_event, d2h_stream));
            l2s.has_d2h_event = true;
          } else
#endif
          {
            std::memcpy(l2_data + static_cast<size_t>(l2_id) * data_bytes,
                        l1_data + static_cast<size_t>(victim_id) * data_bytes,
                        data_bytes);
            if (scale_bytes > 0) {
              std::memcpy(reinterpret_cast<uint8_t*>(l2_scales) +
                              static_cast<size_t>(l2_id) * scale_bytes,
                          reinterpret_cast<const uint8_t*>(l1_scales) +
                              static_cast<size_t>(victim_id) * scale_bytes,
                          scale_bytes);
            }
          }
          // Release pin on L2 slot and place at MRU.
          l2s.pin_count = 0;
          l2_lru_push_mru_locked(l2_id);
        }
      } else if (num_l2 == 0 && num_l3 > 0 &&
                 l3_index.find(victim_hash) == l3_index.end() &&
                 inflight_spills.find(victim_hash) == inflight_spills.end()) {
        // Direct L1 -> L3 spill when L2 budget is 0.
        auto job = std::make_shared<SpillJob>();
        job->hash = victim_hash;
        job->data.resize(data_bytes);
        if (scale_bytes > 0) job->scales.resize(scale_bytes);
        ++stats.evictions_l2_to_l3;
        stats.bytes_d2h += page_bytes;
#ifdef UMM_KV_CACHE_HAS_CUDA
        if (cuda_backed) {
          if (vs.has_write_event) {
            KV_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, vs.write_done_event, 0));
          }
          KV_CUDA_CHECK(cudaMemcpyAsync(
              job->data.data(),
              l1_data + static_cast<size_t>(victim_id) * data_bytes,
              data_bytes, cudaMemcpyDeviceToHost, d2h_stream));
          if (scale_bytes > 0) {
            KV_CUDA_CHECK(cudaMemcpyAsync(
                job->scales.data(),
                reinterpret_cast<const uint8_t*>(l1_scales) +
                    static_cast<size_t>(victim_id) * scale_bytes,
                scale_bytes, cudaMemcpyDeviceToHost, d2h_stream));
          }
          KV_CUDA_CHECK(cudaEventRecord(vs.evict_done_event, d2h_stream));
          vs.has_evict_event = true;
          cudaEvent_t ev = vs.evict_done_event;
          lk.unlock();
          KV_CUDA_CHECK(cudaEventSynchronize(ev));
          lk.lock();
        } else
#endif
        {
          std::memcpy(job->data.data(),
                      l1_data + static_cast<size_t>(victim_id) * data_bytes,
                      data_bytes);
          if (scale_bytes > 0) {
            std::memcpy(job->scales.data(),
                        reinterpret_cast<const uint8_t*>(l1_scales) +
                            static_cast<size_t>(victim_id) * scale_bytes,
                        scale_bytes);
          }
        }
        inflight_spills[victim_hash] = job;
        lk.unlock();
        enqueue_spill_job(std::move(job));
        lk.lock();
      }
    }

    vs.hash = kInvalidBlockHash;
    vs.in_use = true;
    return victim_id;
  }

  void order_l1_reuse(int32_t id, void* cuda_stream) {
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (!cuda_backed) return;
    cudaEvent_t ev = nullptr;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (l1_slots[id].has_evict_event) {
        ev = l1_slots[id].evict_done_event;
        l1_slots[id].has_evict_event = false;
      }
    }
    if (ev != nullptr) {
      if (cuda_stream != nullptr) {
        KV_CUDA_CHECK(
            cudaStreamWaitEvent(static_cast<cudaStream_t>(cuda_stream), ev, 0));
      } else {
        KV_CUDA_CHECK(cudaEventSynchronize(ev));
      }
    }
#else
    (void)id;
    (void)cuda_stream;
#endif
  }

  // ---- Background L2 -> L3 Disk Spill Worker -------------------------------
  void spill_worker_loop() {
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed) {
      cudaSetDevice(cfg.cuda_device);
    }
#endif
    while (true) {
      std::shared_ptr<SpillJob> job;
      {
        std::unique_lock<std::mutex> slk(spill_mu);
        spill_cv.wait(slk, [this]() {
          return !spill_queue.empty() || stop_workers;
        });
        if (stop_workers && spill_queue.empty()) break;
        job = std::move(spill_queue.front());
        spill_queue.pop_front();
        ++spill_active;
      }
      spill_cv.notify_all();
      const uint64_t order_seq = job->order_seq;

      const std::string final_path = l3_path_for(job->hash);
      const uint64_t seq = tmp_file_seq.fetch_add(1, std::memory_order_relaxed);
      const std::string tmp_path = final_path + ".tmp." + std::to_string(seq);

      DiskBlockHeader hdr{};
      hdr.magic = kDiskMagic;
      hdr.version = kDiskVersion;
      hdr.block_hash = job->hash;
      hdr.model_fingerprint = cfg.model_fingerprint;
      hdr.num_slots = static_cast<uint16_t>(cfg.num_slots);
      hdr.block_size = static_cast<uint16_t>(cfg.block_size);
      hdr.kv_heads = static_cast<uint16_t>(cfg.kv_heads);
      hdr.head_dim = static_cast<uint16_t>(cfg.head_dim);
      hdr.fp8_kv = static_cast<uint32_t>(cfg.fp8_kv ? 1 : 0);
      hdr.data_bytes = data_bytes;
      hdr.scale_bytes = scale_bytes;
      hdr.payload_checksum = compute_payload_checksum(
          job->data.data(), data_bytes,
          scale_bytes > 0 ? job->scales.data() : nullptr, scale_bytes);

      bool write_ok = false;
      int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0) {
        write_ok = pwrite_all(fd, &hdr, sizeof(hdr), 0) &&
                   pwrite_all(fd, job->data.data(), data_bytes,
                              static_cast<off_t>(sizeof(hdr)));
        if (write_ok && scale_bytes > 0) {
          write_ok = pwrite_all(
              fd, job->scales.data(), scale_bytes,
              static_cast<off_t>(sizeof(hdr) + data_bytes));
        }
        if (write_ok && cfg.l3_fsync) {
          write_ok = (::fsync(fd) == 0);
        }
        ::close(fd);
      }

      // Wait for this job's enqueue turn so L3 LRU registration follows logical
      // spill order regardless of parallel write completion order.
      {
        std::unique_lock<std::mutex> olk(order_mu);
        order_cv.wait(olk, [this, order_seq]() { return next_reg_seq == order_seq; });
      }

      if (write_ok) {
        // Serialize budget eviction + atomic rename across parallel spill
        // workers so total files on disk NEVER exceed num_l3!
        std::lock_guard<std::mutex> rlk(l3_rename_mu);
        std::vector<std::string> to_unlink;
        {
          std::lock_guard<std::mutex> lk(mu);
          if (l3_index.find(job->hash) == l3_index.end()) {
            while (l3_index.size() >= num_l3 && !l3_lru.empty()) {
              BlockHash ev_hash = l3_lru.back();
              l3_lru.pop_back();
              auto it = l3_index.find(ev_hash);
              if (it != l3_index.end()) {
                to_unlink.push_back(it->second.path);
                l3_index.erase(it);
                ++stats.evictions_l3_drop;
              }
            }
          }
        }
        for (const auto& p : to_unlink) {
          std::error_code ec;
          std::filesystem::remove(p, ec);
        }

        if (::rename(tmp_path.c_str(), final_path.c_str()) == 0) {
          std::lock_guard<std::mutex> lk(mu);
          auto it = l3_index.find(job->hash);
          if (it != l3_index.end()) {
            l3_lru.splice(l3_lru.begin(), l3_lru, it->second.lru_it);
          } else {
            l3_lru.push_front(job->hash);
            l3_index[job->hash] =
                L3Entry{job->hash, final_path, l3_lru.begin()};
          }
          stats.l3_blocks_used = l3_index.size();
          stats.l3_bytes_used = stats.l3_blocks_used * disk_page_bytes;
          stats.bytes_disk_write += disk_page_bytes;
          inflight_spills.erase(job->hash);
        } else {
          std::error_code ec;
          std::filesystem::remove(tmp_path, ec);
          std::lock_guard<std::mutex> lk(mu);
          inflight_spills.erase(job->hash);
        }
      } else {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        std::lock_guard<std::mutex> lk(mu);
        inflight_spills.erase(job->hash);
      }

      // Release the registration turn. Every popped job advances exactly once,
      // including write failures, so the sequence never stalls.
      {
        std::lock_guard<std::mutex> olk(order_mu);
        ++next_reg_seq;
      }
      order_cv.notify_all();

      recycle_spill_job(job);
      {
        std::lock_guard<std::mutex> slk(spill_mu);
        --spill_active;
      }
      spill_cv.notify_all();
    }
  }

  // ---- Parallel L3 Disk Reader Pool ----------------------------------------
  void read_one_l3_item(L3ReadItem& item) const {
    uint8_t* raw = item.dst_raw;
    uint8_t* dst_data = raw + sizeof(DiskBlockHeader);
    float* dst_scales = reinterpret_cast<float*>(dst_data + data_bytes);
    if (item.spill_hit) {
      std::memcpy(dst_data, item.spill_hit->data.data(), data_bytes);
      if (scale_bytes > 0) {
        std::memcpy(dst_scales, item.spill_hit->scales.data(), scale_bytes);
      }
      item.from_disk = false;
      item.read_ok = true;
      return;
    }
    item.from_disk = true;
    int fd = ::open(item.l3_path.c_str(), O_RDONLY);
    if (fd < 0) {
      item.read_ok = false;
      return;
    }
    // Single contiguous pread() of header + data + scales into 64B-aligned pinned buffer!
    const bool ok = pread_all(fd, raw, disk_page_bytes, 0);
    ::close(fd);
    if (!ok) {
      item.read_ok = false;
      return;
    }
    DiskBlockHeader hdr{};
    std::memcpy(&hdr, raw, sizeof(hdr));
    if (!header_matches_config(hdr, item.hash)) {
      item.read_ok = false;
      return;
    }
    const uint64_t cksum = compute_payload_checksum(
        dst_data, data_bytes, scale_bytes > 0 ? dst_scales : nullptr,
        scale_bytes);
    item.read_ok = (cksum == hdr.payload_checksum);
  }

  void l3_io_worker_loop() {
    uint64_t my_epoch = 0;
    while (true) {
      L3ReadBatch* batch = nullptr;
      {
        std::unique_lock<std::mutex> lk(l3_io_mu);
        l3_io_cv.wait(lk, [this, my_epoch]() {
          return stop_workers ||
                 (active_l3_batch != nullptr && l3_batch_epoch != my_epoch);
        });
        if (stop_workers) return;
        batch = active_l3_batch;
        my_epoch = l3_batch_epoch;
      }
      const size_t n = batch->items.size();
      while (true) {
        const size_t k = batch->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (k >= n) break;
        read_one_l3_item(batch->items[k]);
        if (batch->done_count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
          std::lock_guard<std::mutex> dlk(l3_io_mu);
          l3_io_done_cv.notify_one();
        }
      }
    }
  }

  void run_l3_read_batch(L3ReadBatch& batch) {
    const size_t n = batch.items.size();
    if (n == 0) return;
    if (n == 1 || l3_read_threads.empty()) {
      for (size_t i = 0; i < n; ++i) {
        read_one_l3_item(batch.items[i]);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(l3_io_mu);
      active_l3_batch = &batch;
      ++l3_batch_epoch;
    }
    l3_io_cv.notify_all();

    // Preload thread participates directly alongside worker threads.
    while (true) {
      const size_t k = batch.next_idx.fetch_add(1, std::memory_order_relaxed);
      if (k >= n) break;
      read_one_l3_item(batch.items[k]);
      batch.done_count.fetch_add(1, std::memory_order_acq_rel);
    }

    std::unique_lock<std::mutex> lk(l3_io_mu);
    l3_io_done_cv.wait(lk, [&batch, n]() {
      return batch.done_count.load(std::memory_order_acquire) >= n;
    });
    active_l3_batch = nullptr;
  }

  // ---- Background L3 -> L2 -> L1 Preload Pipeline Worker -------------------
  void preload_worker_loop() {
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed) {
      cudaSetDevice(cfg.cuda_device);
    }
#endif
    while (true) {
      std::shared_ptr<PreloadTask> task;
      {
        std::unique_lock<std::mutex> plk(preload_mu);
        preload_cv.wait(plk, [this]() {
          return !preload_queue.empty() || stop_workers;
        });
        if (stop_workers && preload_queue.empty()) break;
        task = std::move(preload_queue.front());
        preload_queue.pop_front();
        ++preload_active;
      }

      try {
        execute_preload_task(task);
      } catch (...) {
        std::lock_guard<std::mutex> tlk(task->mu);
        task->error = std::current_exception();
        task->done = true;
        task->cv.notify_all();
      }

      {
        std::lock_guard<std::mutex> plk(preload_mu);
        --preload_active;
      }
      preload_cv.notify_all();
    }
  }

  void execute_preload_task(const std::shared_ptr<PreloadTask>& task) {
    const auto hashes = compute_prefix_hashes(task->token_ids);
    PreloadResult res;
    res.block_table.reserve(hashes.size());

    int wave_idx = 0;
    bool issued_h2d = false;
    const size_t n_hashes = hashes.size();

    for (size_t idx = 0; idx < n_hashes;) {
      const BlockHash h = hashes[idx];
      std::unique_lock<std::mutex> lk(mu);

      // 1. Check L1 hit
      if (auto it = l1_index.find(h); it != l1_index.end()) {
        int32_t l1_id = it->second;
        auto& s = l1_slots[l1_id];
        if (s.pin_count == 0) {
          l1_lru_remove_locked(l1_id);
          ++stats.l1_blocks_pinned;
        }
        ++s.pin_count;
        ++stats.l1_hits;
        ++res.l1_hits;
        res.block_table.push_back(l1_id);
        ++idx;
        continue;
      }

      // 2. Check L2 hit (Exclusive L1/L2 promotion: moves block from L2 -> L1)
      if (auto it2 = l2_index.find(h); it2 != l2_index.end()) {
        int32_t l2_id = it2->second;
        auto& l2s = l2_slots[l2_id];
        if (l2s.pin_count == 0) {
          l2_lru_remove_locked(l2_id);
        }
        ++l2s.pin_count;

        const bool need_swap_stage = (l1_free.empty() && l2_free.empty());
        bool used_stage = false;
        uint8_t* stage_data =
            preload_stage_raw[static_cast<size_t>(wave_idx) * preload_wave_slots] +
            sizeof(DiskBlockHeader);
        uint8_t* stage_scales = stage_data + data_bytes;

        if (need_swap_stage) {
          l2_index.erase(h);
          l2s.hash = kInvalidBlockHash;
#ifdef UMM_KV_CACHE_HAS_CUDA
          cudaEvent_t wait_d2h =
              (cuda_backed && l2s.has_d2h_event) ? l2s.d2h_done_event : nullptr;
          l2s.has_d2h_event = false;
#endif
          lk.unlock();
#ifdef UMM_KV_CACHE_HAS_CUDA
          if (wait_d2h) {
            KV_CUDA_CHECK(cudaEventSynchronize(wait_d2h));
          }
          if (cuda_backed && preload_wave_busy[wave_idx]) {
            KV_CUDA_CHECK(cudaEventSynchronize(preload_wave_ev[wave_idx]));
            preload_wave_busy[wave_idx] = false;
          }
#endif
          std::memcpy(stage_data,
                      l2_data + static_cast<size_t>(l2_id) * data_bytes,
                      data_bytes);
          if (scale_bytes > 0) {
            std::memcpy(stage_scales,
                        reinterpret_cast<const uint8_t*>(l2_scales) +
                            static_cast<size_t>(l2_id) * scale_bytes,
                        scale_bytes);
          }
          lk.lock();
          --l2s.pin_count;
          if (l2s.pin_count == 0) {
            l2s.in_use = false;
            l2_free.push_back(l2_id);
            --stats.l2_blocks_used;
            stats.l2_bytes_used = stats.l2_blocks_used * page_bytes;
          }
          used_stage = true;
        }

        int32_t l1_id = acquire_l1_slot_locked(lk, /*allow_throw=*/false);
        if (l1_id < 0) {
          if (!used_stage) {
            --l2s.pin_count;
            if (l2s.pin_count == 0) l2_lru_push_mru_locked(l2_id);
          }
          ++stats.misses;
          ++res.misses;
          break;
        }

        if (auto dup = l1_index.find(h); dup != l1_index.end()) {
          int32_t canon = dup->second;
          release_l1_slot_locked(l1_id, /*discard_without_spill=*/true);
          auto& cs = l1_slots[canon];
          if (cs.pin_count == 0) {
            l1_lru_remove_locked(canon);
            ++stats.l1_blocks_pinned;
          }
          ++cs.pin_count;
          if (!used_stage) {
            --l2s.pin_count;
            if (l2s.pin_count == 0) l2_lru_push_mru_locked(l2_id);
          }
          ++stats.l1_hits;
          ++res.l1_hits;
          res.block_table.push_back(canon);
          ++idx;
          continue;
        }

        auto& l1s = l1_slots[l1_id];
        l1s.hash = h;
        l1_index[h] = l1_id;
        ++stats.l2_hits;
        ++res.l2_hits;
        stats.bytes_h2d += page_bytes;

        const uint8_t* src_data =
            used_stage ? stage_data
                       : (l2_data + static_cast<size_t>(l2_id) * data_bytes);
        const uint8_t* src_scales =
            used_stage ? stage_scales
                       : (reinterpret_cast<const uint8_t*>(l2_scales) +
                          static_cast<size_t>(l2_id) * scale_bytes);

#ifdef UMM_KV_CACHE_HAS_CUDA
        if (cuda_backed) {
          if (l1s.has_evict_event) {
            KV_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, l1s.evict_done_event, 0));
            l1s.has_evict_event = false;
          }
          if (!used_stage && l2s.has_d2h_event) {
            KV_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, l2s.d2h_done_event, 0));
          }
          KV_CUDA_CHECK(cudaMemcpyAsync(
              l1_data + static_cast<size_t>(l1_id) * data_bytes, src_data,
              data_bytes, cudaMemcpyHostToDevice, h2d_stream));
          if (scale_bytes > 0) {
            KV_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(l1_scales) +
                    static_cast<size_t>(l1_id) * scale_bytes,
                src_scales, scale_bytes, cudaMemcpyHostToDevice, h2d_stream));
          }
          if (used_stage) {
            KV_CUDA_CHECK(cudaEventRecord(preload_wave_ev[wave_idx], h2d_stream));
            preload_wave_busy[wave_idx] = true;
          } else {
            KV_CUDA_CHECK(cudaEventRecord(l2s.d2h_done_event, h2d_stream));
            l2s.has_d2h_event = true;
          }
          issued_h2d = true;
        } else
#endif
        {
          std::memcpy(l1_data + static_cast<size_t>(l1_id) * data_bytes,
                      src_data, data_bytes);
          if (scale_bytes > 0) {
            std::memcpy(reinterpret_cast<uint8_t*>(l1_scales) +
                            static_cast<size_t>(l1_id) * scale_bytes,
                        src_scales, scale_bytes);
          }
        }

        if (used_stage) {
          wave_idx ^= 1;
        } else {
          --l2s.pin_count;
          if (l2s.pin_count == 0) l2_lru_push_mru_locked(l2_id);
        }
        res.block_table.push_back(l1_id);
        ++idx;
        continue;
      }

      // 3 & 4. Parallel Multi-Thread Wave for consecutive L3 / in-flight spill blocks!
      const size_t max_wave = std::min<size_t>(
          preload_wave_slots,
          std::min<size_t>(n_hashes - idx, static_cast<size_t>(num_l1)));
      L3ReadBatch batch;
      batch.items.reserve(max_wave);
      const size_t wave_base_slot =
          static_cast<size_t>(wave_idx) * preload_wave_slots;

      for (size_t j = 0; j < max_wave; ++j) {
        const BlockHash hj = hashes[idx + j];
        if (l1_index.find(hj) != l1_index.end() ||
            l2_index.find(hj) != l2_index.end()) {
          break;
        }
        L3ReadItem item;
        item.hash = hj;
        item.dst_raw = preload_stage_raw[wave_base_slot + j];
        if (auto sit = inflight_spills.find(hj); sit != inflight_spills.end()) {
          item.spill_hit = sit->second;
          batch.items.push_back(std::move(item));
        } else if (auto it3 = l3_index.find(hj); it3 != l3_index.end()) {
          item.l3_path = it3->second.path;
          batch.items.push_back(std::move(item));
        } else {
          break;
        }
      }

      if (batch.items.empty()) {
        ++stats.misses;
        ++res.misses;
        break;
      }

      // Release `mu` while reading & verifying the entire wave in parallel across
      // `l3_read_threads`, overlapped with the previous wave's H2D PCIe Gen5 DMA!
      lk.unlock();

#ifdef UMM_KV_CACHE_HAS_CUDA
      if (cuda_backed && preload_wave_busy[wave_idx]) {
        KV_CUDA_CHECK(cudaEventSynchronize(preload_wave_ev[wave_idx]));
        preload_wave_busy[wave_idx] = false;
      }
#endif

      run_l3_read_batch(batch);

      // Commit the wave strictly in prefix order so corruption/OOM stops cleanly!
      lk.lock();
      bool stop_prefix = false;
      bool wave_issued_h2d = false;

      for (size_t j = 0; j < batch.items.size(); ++j) {
        const auto& item = batch.items[j];
        const BlockHash hj = item.hash;
        if (!item.read_ok) {
          if (auto it3 = l3_index.find(hj); it3 != l3_index.end()) {
            l3_lru.erase(it3->second.lru_it);
            l3_index.erase(it3);
            stats.l3_blocks_used = l3_index.size();
            stats.l3_bytes_used = stats.l3_blocks_used * disk_page_bytes;
          }
          if (!item.l3_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(item.l3_path, ec);
          }
          ++stats.misses;
          ++res.misses;
          stop_prefix = true;
          break;
        }

        if (item.from_disk) {
          stats.bytes_disk_read += disk_page_bytes;
          if (auto it3 = l3_index.find(hj); it3 != l3_index.end()) {
            l3_lru.splice(l3_lru.begin(), l3_lru, it3->second.lru_it);
          }
        }

        if (auto dup = l1_index.find(hj); dup != l1_index.end()) {
          int32_t canon = dup->second;
          auto& cs = l1_slots[canon];
          if (cs.pin_count == 0) {
            l1_lru_remove_locked(canon);
            ++stats.l1_blocks_pinned;
          }
          ++cs.pin_count;
          ++stats.l1_hits;
          ++res.l1_hits;
          res.block_table.push_back(canon);
          ++idx;
          continue;
        }

        int32_t l1_id = acquire_l1_slot_locked(lk, /*allow_throw=*/false);
        if (l1_id < 0) {
          ++stats.misses;
          ++res.misses;
          stop_prefix = true;
          break;
        }

        const uint8_t* dst_data = item.dst_raw + sizeof(DiskBlockHeader);
        const uint8_t* dst_scales = dst_data + data_bytes;

        if (num_l2 > 0 && !l2_free.empty() &&
            l2_index.find(hj) == l2_index.end()) {
          int32_t warm_l2_id = acquire_l2_slot_locked(lk);
          if (warm_l2_id >= 0) {
            auto& l2s = l2_slots[warm_l2_id];
            l2s.hash = hj;
            l2_index[hj] = warm_l2_id;
            std::memcpy(l2_data + static_cast<size_t>(warm_l2_id) * data_bytes,
                        dst_data, data_bytes);
            if (scale_bytes > 0) {
              std::memcpy(reinterpret_cast<uint8_t*>(l2_scales) +
                              static_cast<size_t>(warm_l2_id) * scale_bytes,
                          dst_scales, scale_bytes);
            }
            l2s.pin_count = 0;
            l2_lru_push_mru_locked(warm_l2_id);
          }
        }

        auto& l1s = l1_slots[l1_id];
        l1s.hash = hj;
        l1_index[hj] = l1_id;
        ++stats.l3_hits;
        ++res.l3_hits;
        stats.bytes_h2d += page_bytes;

#ifdef UMM_KV_CACHE_HAS_CUDA
        if (cuda_backed) {
          if (l1s.has_evict_event) {
            KV_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, l1s.evict_done_event, 0));
            l1s.has_evict_event = false;
          }
          KV_CUDA_CHECK(cudaMemcpyAsync(
              l1_data + static_cast<size_t>(l1_id) * data_bytes, dst_data,
              data_bytes, cudaMemcpyHostToDevice, h2d_stream));
          if (scale_bytes > 0) {
            KV_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(l1_scales) +
                    static_cast<size_t>(l1_id) * scale_bytes,
                dst_scales, scale_bytes, cudaMemcpyHostToDevice, h2d_stream));
          }
          wave_issued_h2d = true;
          issued_h2d = true;
        } else
#endif
        {
          std::memcpy(l1_data + static_cast<size_t>(l1_id) * data_bytes,
                      dst_data, data_bytes);
          if (scale_bytes > 0) {
            std::memcpy(reinterpret_cast<uint8_t*>(l1_scales) +
                            static_cast<size_t>(l1_id) * scale_bytes,
                        dst_scales, scale_bytes);
          }
        }

        res.block_table.push_back(l1_id);
        ++idx;
      }

#ifdef UMM_KV_CACHE_HAS_CUDA
      if (cuda_backed && wave_issued_h2d) {
        KV_CUDA_CHECK(cudaEventRecord(preload_wave_ev[wave_idx], h2d_stream));
        preload_wave_busy[wave_idx] = true;
        wave_idx ^= 1;
      }
#else
      (void)wave_issued_h2d;
      wave_idx ^= 1;
#endif
      if (stop_prefix) break;
    }

#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed && issued_h2d) {
      KV_CUDA_CHECK(cudaEventRecord(task->h2d_done_event, h2d_stream));
      task->has_h2d_event = true;
    }
#else
    (void)issued_h2d;
#endif

    res.matched_prefix_tokens =
        static_cast<int>(res.block_table.size()) * cfg.block_size;
    const auto now = std::chrono::steady_clock::now();
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(now - task->issued_at).count();

    {
      std::lock_guard<std::mutex> lk(mu);
      ++stats.preloads_completed;
      total_preload_ms += res.elapsed_ms;
      stats.avg_preload_ms =
          total_preload_ms / static_cast<double>(stats.preloads_completed);
    }
    {
      std::lock_guard<std::mutex> tlk(task->mu);
      task->result = std::move(res);
      task->done = true;
    }
    task->cv.notify_all();
  }

  void release_l1_slot_locked(int32_t id, bool discard_without_spill) {
    if (id < 0 || static_cast<uint64_t>(id) >= num_l1) return;
    auto& s = l1_slots[id];
    if (!s.in_use || s.pin_count <= 0) return;
    --s.pin_count;
    if (s.pin_count > 0) return;
    --stats.l1_blocks_pinned;

    if (s.hash == kInvalidBlockHash || discard_without_spill) {
      if (s.hash != kInvalidBlockHash) {
        l1_index.erase(s.hash);
        s.hash = kInvalidBlockHash;
      }
      l1_lru_remove_locked(id);
      s.in_use = false;
      l1_free.push_back(id);
      --stats.l1_blocks_used;
      stats.l1_bytes_used = stats.l1_blocks_used * page_bytes;
    } else {
      l1_lru_push_mru_locked(id);
    }
  }

  std::vector<BlockHash> compute_prefix_hashes(
      const std::vector<int>& token_ids) const {
    const size_t n_blocks = token_ids.size() / static_cast<size_t>(cfg.block_size);
    std::vector<BlockHash> out;
    out.reserve(n_blocks);
    BlockHash cur = seed;
    for (size_t b = 0; b < n_blocks; ++b) {
      cur = TieredPagedKvCache::hash_block_step(
          cur, token_ids.data() + b * static_cast<size_t>(cfg.block_size),
          cfg.block_size);
      out.push_back(cur);
    }
    return out;
  }

  void flush_async() {
    // 1. Wait for all queued/active preloads.
    {
      std::unique_lock<std::mutex> plk(preload_mu);
      preload_cv.wait(plk, [this]() {
        return preload_queue.empty() && preload_active == 0;
      });
    }
    // 2. Wait for GPU transfer streams.
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (cuda_backed) {
      KV_CUDA_CHECK(cudaSetDevice(cfg.cuda_device));
      if (d2h_stream) KV_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
      if (h2d_stream) KV_CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
    }
#endif
    // 3. Wait for all queued/active L2 -> L3 disk spills.
    {
      std::unique_lock<std::mutex> slk(spill_mu);
      spill_cv.wait(slk, [this]() {
        return spill_queue.empty() && spill_active == 0;
      });
    }
  }
};

// ---- Public TieredPagedKvCache Implementation -------------------------------

TieredPagedKvCache::TieredPagedKvCache(const TieredKvConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

TieredPagedKvCache::~TieredPagedKvCache() = default;

const TieredKvConfig& TieredPagedKvCache::config() const { return impl_->cfg; }

bool TieredPagedKvCache::is_cuda_backed() const { return impl_->cuda_backed; }

size_t TieredPagedKvCache::data_bytes_per_page() const {
  return impl_->data_bytes;
}

size_t TieredPagedKvCache::scale_bytes_per_page() const {
  return impl_->scale_bytes;
}

size_t TieredPagedKvCache::bytes_per_page() const { return impl_->page_bytes; }

void* TieredPagedKvCache::l1_data_ptr() { return impl_->l1_data; }

const void* TieredPagedKvCache::l1_data_ptr() const { return impl_->l1_data; }

float* TieredPagedKvCache::l1_scales_ptr() { return impl_->l1_scales; }

const float* TieredPagedKvCache::l1_scales_ptr() const {
  return impl_->l1_scales;
}

size_t TieredPagedKvCache::l1_data_offset(int32_t phys_block) const {
  return static_cast<size_t>(phys_block) * impl_->data_bytes;
}

size_t TieredPagedKvCache::l1_scale_offset(int32_t phys_block) const {
  return static_cast<size_t>(phys_block) *
         (impl_->scale_bytes / sizeof(float));
}

BlockHash TieredPagedKvCache::seed_hash() const { return impl_->seed; }

BlockHash TieredPagedKvCache::hash_block_step(BlockHash parent_hash,
                                              const int* tokens, int count) {
  uint64_t h = splitmix64(parent_hash ^ 0xA0761D6478BD642Full);
  for (int i = 0; i < count; ++i) {
    const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
    h = splitmix64(h ^ (tok + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1)));
  }
  return (h == kInvalidBlockHash) ? 1ull : h;
}

std::vector<BlockHash> TieredPagedKvCache::compute_prefix_hashes(
    const std::vector<int>& token_ids) const {
  return impl_->compute_prefix_hashes(token_ids);
}

int32_t TieredPagedKvCache::allocate_block(void* cuda_stream) {
  int32_t id = -1;
  {
    std::unique_lock<std::mutex> lk(impl_->mu);
    id = impl_->acquire_l1_slot_locked(lk, /*allow_throw=*/true);
  }
  impl_->order_l1_reuse(id, cuda_stream);
  return id;
}

int32_t TieredPagedKvCache::commit_block(int32_t phys_block,
                                         BlockHash block_hash) {
  if (block_hash == kInvalidBlockHash) {
    throw std::invalid_argument("commit_block: invalid zero hash");
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (phys_block < 0 || static_cast<uint64_t>(phys_block) >= impl_->num_l1) {
    throw std::out_of_range("commit_block: phys_block out of range");
  }
  auto& s = impl_->l1_slots[phys_block];
  if (!s.in_use || s.pin_count <= 0) {
    throw std::logic_error("commit_block: block is not pinned/in-use");
  }
  if (s.hash == block_hash) {
    return phys_block;
  }
  // Deduplicate if another sequence already committed the exact same prefix block!
  if (auto it = impl_->l1_index.find(block_hash); it != impl_->l1_index.end()) {
    int32_t canon = it->second;
    if (canon != phys_block) {
      auto& cs = impl_->l1_slots[canon];
      if (cs.pin_count == 0) {
        impl_->l1_lru_remove_locked(canon);
        ++impl_->stats.l1_blocks_pinned;
      }
      ++cs.pin_count;
      impl_->release_l1_slot_locked(phys_block, /*discard_without_spill=*/true);
      return canon;
    }
  }
  if (s.hash != kInvalidBlockHash) {
    impl_->l1_index.erase(s.hash);
  }
  s.hash = block_hash;
  impl_->l1_index[block_hash] = phys_block;
  return phys_block;
}

void TieredPagedKvCache::commit_sequence_blocks(
    std::vector<int32_t>& block_table, const std::vector<int>& token_ids,
    int start_logical_block) {
  const auto hashes = compute_prefix_hashes(token_ids);
  const int n_commit =
      std::min(static_cast<int>(hashes.size()), static_cast<int>(block_table.size()));
  for (int lb = std::max(0, start_logical_block); lb < n_commit; ++lb) {
    if (block_table[lb] >= 0) {
      block_table[lb] = commit_block(block_table[lb], hashes[lb]);
    }
  }
}

void TieredPagedKvCache::release_sequence_blocks(
    const std::vector<int32_t>& block_table) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  for (int32_t id : block_table) {
    if (id >= 0) {
      impl_->release_l1_slot_locked(id, /*discard_without_spill=*/false);
    }
  }
}

PreloadHandle TieredPagedKvCache::preload_prefix(
    const std::vector<int>& token_ids) {
  auto task = std::make_shared<PreloadTask>();
  task->token_ids = token_ids;
  task->issued_at = std::chrono::steady_clock::now();
#ifdef UMM_KV_CACHE_HAS_CUDA
  if (impl_->cuda_backed) {
    KV_CUDA_CHECK(cudaSetDevice(impl_->cfg.cuda_device));
    KV_CUDA_CHECK(cudaEventCreateWithFlags(&task->h2d_done_event,
                                           cudaEventDisableTiming));
  }
#endif
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    ++impl_->stats.preloads_issued;
  }
  {
    std::lock_guard<std::mutex> plk(impl_->preload_mu);
    impl_->preload_queue.push_back(task);
  }
  impl_->preload_cv.notify_one();
  return PreloadHandle(std::move(task));
}

PreloadResult TieredPagedKvCache::await_preload(PreloadHandle& handle,
                                                void* cuda_stream) {
  if (!handle.valid()) {
    throw std::invalid_argument("await_preload: invalid PreloadHandle");
  }
  auto task = handle.task_;
  {
    std::unique_lock<std::mutex> tlk(task->mu);
    task->cv.wait(tlk, [&task]() { return task->done; });
  }
  if (task->error) {
#ifdef UMM_KV_CACHE_HAS_CUDA
    if (task->h2d_done_event) {
      cudaEventDestroy(task->h2d_done_event);
      task->h2d_done_event = nullptr;
    }
#endif
    std::rethrow_exception(task->error);
  }

#ifdef UMM_KV_CACHE_HAS_CUDA
  if (impl_->cuda_backed && task->h2d_done_event != nullptr) {
    if (task->has_h2d_event) {
      if (cuda_stream != nullptr) {
        KV_CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(cuda_stream),
                                          task->h2d_done_event, 0));
      } else {
        KV_CUDA_CHECK(cudaEventSynchronize(task->h2d_done_event));
      }
      task->has_h2d_event = false;
    }
    cudaEventDestroy(task->h2d_done_event);
    task->h2d_done_event = nullptr;
  }
#else
  (void)cuda_stream;
#endif

  return task->result;
}

SequenceAllocation TieredPagedKvCache::resolve_sequence_blocks(
    const std::vector<int>& token_ids, int extra_tokens, void* cuda_stream) {
  auto h = preload_prefix(token_ids);
  PreloadResult pre = await_preload(h, cuda_stream);

  const int total_tokens =
      static_cast<int>(token_ids.size()) + std::max(0, extra_tokens);
  const int needed_blocks =
      (total_tokens + impl_->cfg.block_size - 1) / impl_->cfg.block_size;

  SequenceAllocation alloc;
  alloc.block_table = std::move(pre.block_table);
  alloc.matched_prefix_tokens = pre.matched_prefix_tokens;
  alloc.l1_hits = pre.l1_hits;
  alloc.l2_hits = pre.l2_hits;
  alloc.l3_hits = pre.l3_hits;
  alloc.misses = pre.misses;
  alloc.preload_ms = pre.elapsed_ms;

  try {
    while (static_cast<int>(alloc.block_table.size()) < needed_blocks) {
      alloc.block_table.push_back(allocate_block(cuda_stream));
    }
  } catch (...) {
    release_sequence_blocks(alloc.block_table);
    throw;
  }
  alloc.total_blocks = static_cast<int>(alloc.block_table.size());
  return alloc;
}

std::vector<int> TieredPagedKvCache::expired_swa_logical_blocks(
    int seq_len, int swa_window) const {
  std::vector<int> expired;
  if (swa_window <= 0 || seq_len <= swa_window) return expired;
  const int cutoff = seq_len - swa_window;
  const int n_expired = cutoff / impl_->cfg.block_size;
  expired.reserve(n_expired);
  for (int b = 0; b < n_expired; ++b) {
    expired.push_back(b);
  }
  return expired;
}

int TieredPagedKvCache::release_swa_expired_blocks(
    std::vector<int32_t>& block_table, int seq_len, int swa_window,
    bool discard_without_spill) {
  const auto expired = expired_swa_logical_blocks(seq_len, swa_window);
  int released = 0;
  std::lock_guard<std::mutex> lk(impl_->mu);
  for (int lb : expired) {
    if (lb >= 0 && lb < static_cast<int>(block_table.size()) &&
        block_table[lb] >= 0) {
      impl_->release_l1_slot_locked(block_table[lb], discard_without_spill);
      block_table[lb] = -1;
      ++released;
    }
  }
  return released;
}

void TieredPagedKvCache::write_l1_block_from_host(int32_t phys_block,
                                                  const void* data,
                                                  const float* scales,
                                                  void* cuda_stream) {
  if (phys_block < 0 || static_cast<uint64_t>(phys_block) >= impl_->num_l1) {
    throw std::out_of_range("write_l1_block_from_host: phys_block out of range");
  }
  impl_->order_l1_reuse(phys_block, cuda_stream);
#ifdef UMM_KV_CACHE_HAS_CUDA
  if (impl_->cuda_backed) {
    KV_CUDA_CHECK(cudaSetDevice(impl_->cfg.cuda_device));
    if (cuda_stream != nullptr) {
      auto st = static_cast<cudaStream_t>(cuda_stream);
      KV_CUDA_CHECK(cudaMemcpyAsync(
          impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
          data, impl_->data_bytes, cudaMemcpyHostToDevice, st));
      if (impl_->scale_bytes > 0 && scales != nullptr) {
        KV_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(impl_->l1_scales) +
                static_cast<size_t>(phys_block) * impl_->scale_bytes,
            scales, impl_->scale_bytes, cudaMemcpyHostToDevice, st));
      }
      std::lock_guard<std::mutex> lk(impl_->mu);
      KV_CUDA_CHECK(
          cudaEventRecord(impl_->l1_slots[phys_block].write_done_event, st));
      impl_->l1_slots[phys_block].has_write_event = true;
    } else {
      KV_CUDA_CHECK(cudaMemcpy(
          impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
          data, impl_->data_bytes, cudaMemcpyHostToDevice));
      if (impl_->scale_bytes > 0 && scales != nullptr) {
        KV_CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<uint8_t*>(impl_->l1_scales) +
                static_cast<size_t>(phys_block) * impl_->scale_bytes,
            scales, impl_->scale_bytes, cudaMemcpyHostToDevice));
      }
    }
    return;
  }
#else
  (void)cuda_stream;
#endif
  std::memcpy(
      impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
      data, impl_->data_bytes);
  if (impl_->scale_bytes > 0 && scales != nullptr) {
    std::memcpy(reinterpret_cast<uint8_t*>(impl_->l1_scales) +
                    static_cast<size_t>(phys_block) * impl_->scale_bytes,
                scales, impl_->scale_bytes);
  }
}

void TieredPagedKvCache::read_l1_block_to_host(int32_t phys_block, void* data,
                                               float* scales,
                                               void* cuda_stream) const {
  if (phys_block < 0 || static_cast<uint64_t>(phys_block) >= impl_->num_l1) {
    throw std::out_of_range("read_l1_block_to_host: phys_block out of range");
  }
#ifdef UMM_KV_CACHE_HAS_CUDA
  if (impl_->cuda_backed) {
    KV_CUDA_CHECK(cudaSetDevice(impl_->cfg.cuda_device));
    if (cuda_stream != nullptr) {
      auto st = static_cast<cudaStream_t>(cuda_stream);
      KV_CUDA_CHECK(cudaMemcpyAsync(
          data,
          impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
          impl_->data_bytes, cudaMemcpyDeviceToHost, st));
      if (impl_->scale_bytes > 0 && scales != nullptr) {
        KV_CUDA_CHECK(cudaMemcpyAsync(
            scales,
            reinterpret_cast<const uint8_t*>(impl_->l1_scales) +
                static_cast<size_t>(phys_block) * impl_->scale_bytes,
            impl_->scale_bytes, cudaMemcpyDeviceToHost, st));
      }
      KV_CUDA_CHECK(cudaStreamSynchronize(st));
    } else {
      KV_CUDA_CHECK(cudaMemcpy(
          data,
          impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
          impl_->data_bytes, cudaMemcpyDeviceToHost));
      if (impl_->scale_bytes > 0 && scales != nullptr) {
        KV_CUDA_CHECK(cudaMemcpy(
            scales,
            reinterpret_cast<const uint8_t*>(impl_->l1_scales) +
                static_cast<size_t>(phys_block) * impl_->scale_bytes,
            impl_->scale_bytes, cudaMemcpyDeviceToHost));
      }
    }
    return;
  }
#else
  (void)cuda_stream;
#endif
  std::memcpy(
      data,
      impl_->l1_data + static_cast<size_t>(phys_block) * impl_->data_bytes,
      impl_->data_bytes);
  if (impl_->scale_bytes > 0 && scales != nullptr) {
    std::memcpy(scales,
                reinterpret_cast<const uint8_t*>(impl_->l1_scales) +
                    static_cast<size_t>(phys_block) * impl_->scale_bytes,
                impl_->scale_bytes);
  }
}

void TieredPagedKvCache::sync_block_table_to_device(
    const std::vector<int32_t>& block_table, int32_t* dst_block_table,
    void* cuda_stream) const {
  if (block_table.empty()) return;
  const size_t bytes = block_table.size() * sizeof(int32_t);
#ifdef UMM_KV_CACHE_HAS_CUDA
  if (impl_->cuda_backed) {
    if (cuda_stream != nullptr) {
      KV_CUDA_CHECK(cudaMemcpyAsync(dst_block_table, block_table.data(), bytes,
                                    cudaMemcpyHostToDevice,
                                    static_cast<cudaStream_t>(cuda_stream)));
    } else {
      KV_CUDA_CHECK(cudaMemcpy(dst_block_table, block_table.data(), bytes,
                               cudaMemcpyHostToDevice));
    }
    return;
  }
#else
  (void)cuda_stream;
#endif
  std::memcpy(dst_block_table, block_table.data(), bytes);
}

void TieredPagedKvCache::flush_async() { impl_->flush_async(); }

int TieredPagedKvCache::locate_block_tier(BlockHash block_hash) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->l1_index.find(block_hash) != impl_->l1_index.end()) return 1;
  if (impl_->l2_index.find(block_hash) != impl_->l2_index.end()) return 2;
  if (impl_->l3_index.find(block_hash) != impl_->l3_index.end() ||
      impl_->inflight_spills.find(block_hash) != impl_->inflight_spills.end()) {
    return 3;
  }
  return 0;
}

TieredKvStats TieredPagedKvCache::stats() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->stats;
}

}  // namespace umminfer::kv_cache
