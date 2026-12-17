// SPDX-License-Identifier: Apache-2.0
// Pure C++ host-resident Engram conditional memory engine for DeepSeek-V4.1.
// Holds the ~203 GB FP8 E4M3 + UE8M0 embedding tables (layers 1 & 14) in host
// RAM via mmap (with MADV_RANDOM / optional hugepages / pinned staging output),
// implements bit-exact compressed vocab mapping, NumPy PCG64 hash multipliers,
// disjoint prime bucket layout, and multi-head N-gram lookup matching
// inference/engram.py & inference/model.py.
#pragma once

#include "dsv41_config.hpp"
#include "dsv41_safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::deepseek_v41 {

struct EngramOptions {
  bool madvise_random = true;
  bool madvise_hugepage = true;
  bool mlock_tables = false;  // pin 203 GB pages in RAM (requires RLIMIT_MEMLOCK)
  bool load_tables = true;    // false => hash-only mode (no 203 GB shards needed)
  // Parallel host-RAM pre-warm: pulls all ~203 GB Engram tables into Linux
  // page cache and populates every process PTE during init so decode lookup
  // hits zero page faults (< 0.1 ms/step). Auto-skipped if available host RAM
  // is below (table_bytes + prewarm_min_headroom_bytes) unless force_prewarm.
  bool prewarm_tables = true;
  bool force_prewarm = false;
  int prewarm_threads = 0;  // 0 => auto (min(32, max(8, hw_threads)))
  size_t prewarm_chunk_bytes = 32ULL << 20;        // 32 MiB work-stealing chunks
  size_t prewarm_min_headroom_bytes = 64ULL << 30; // 64 GiB RAM safety margin
  bool prewarm_log = true;  // emit one-line pre-warm summary to stderr
};

// Disjoint prime bucket layout + per-layer PCG64 hash multipliers.
struct EngramLayout {
  int max_ngram_size = 4;
  int n_heads = 8;
  int head_dim = 256;
  int n_hash_cols = 24;  // (max_ngram_size - 1) * n_heads
  std::vector<int> layer_ids;
  std::vector<int64_t> num_embeddings;
  // primes[layer_idx][ngram_idx (0..max_ngram-2)][head (0..n_heads-1)]
  std::vector<std::vector<std::vector<int64_t>>> primes;
  // offsets[layer_idx][col (0..n_hash_cols-1)]
  std::vector<std::vector<int64_t>> offsets;
  // multipliers[layer_idx][shift (0..max_ngram_size-1)]
  std::vector<std::vector<int64_t>> multipliers;

  static EngramLayout build(const Dsv41TextConfig& tc);
};

// Exact compressed token vocabulary map (vocab_size -> 99092).
struct EngramTokenMap {
  std::vector<int32_t> lookup;  // [vocab_size]
  int compressed_vocab_size = 0;
  int32_t pad_compressed_id = 0;

  // Build directly from HuggingFace tokenizer.json (pure C++, zero Python).
  static EngramTokenMap build_from_tokenizer_json(const std::string& tokenizer_json_path,
                                                  int pad_token_id,
                                                  int expected_compressed_vocab_size = 0);
};

// Deterministic Miller-Rabin primality test & prime finder (matches sympy.isprime).
bool engram_is_prime(uint64_t n);
int64_t engram_find_next_prime(int64_t start, std::vector<int64_t>& seen_sorted);

// Exact NumPy default_rng(10007 * layer_id) PCG64 hash multipliers.
std::vector<std::vector<int64_t>> compute_engram_hash_multipliers(
    const std::vector<int>& layer_ids, int max_ngram_size,
    int compressed_vocab_size);

// Pure C++ Unicode normalizer matching HuggingFace Rust tokenizers Sequence:
// NFKC -> NFD -> StripAccents(M*) -> Lowercase -> [ \t\r\n]+ -> " " -> Strip -> sentinel.
std::string engram_normalize_token_str(const std::string& utf8_text);

// Per-sequence N-gram compressed-token lookback cache (prefill + incremental decode).
class EngramHashSession {
 public:
  static constexpr int32_t kDead = -1;

  EngramHashSession(const EngramLayout& layout, const EngramTokenMap& token_map,
                    int max_seq_len = 131072);

  void reset();

  // Hash `seqlen` tokens starting at `start_pos`.
  // `token_mask`: optional [seqlen] bool array (false => DEAD, e.g. image spans).
  // `out_hash_ids`: [seqlen * n_engram_layers * n_hash_cols] int64_t, layout
  //                 [pos, engram_layer_idx, col].
  void hash_tokens(const int32_t* input_ids, int seqlen, int start_pos,
                   const uint8_t* token_mask, int64_t* out_hash_ids);

  // Convenience overload returning vector.
  std::vector<int64_t> hash_tokens(const std::vector<int32_t>& input_ids,
                                   int start_pos = 0,
                                   const std::vector<uint8_t>& token_mask = {});

  int num_layers() const { return static_cast<int>(layout_.layer_ids.size()); }
  int num_hash_cols() const { return layout_.n_hash_cols; }

 private:
  const EngramLayout& layout_;
  const EngramTokenMap& token_map_;
  std::vector<int32_t> cache_;
};

// Host-resident view of one Engram layer's quantized embedding table.
struct EngramLayerTable {
  int layer_id = -1;
  int64_t num_embeddings = 0;
  int head_dim = 256;
  int scale_cols = 8;  // head_dim / 32
  // Non-owning pointers into mmap'd shard (or test buffer).
  const uint8_t* weight_fp8 = nullptr;   // [num_embeddings, 256] F8_E4M3
  const uint8_t* scale_ue8m0 = nullptr;  // [num_embeddings, 8] F8_E8M0
  size_t total_bytes = 0;
};

// Full 203 GB host-resident Engram engine (hasher + mmap'd tables + fast lookup).
class Dsv41EngramEngine {
 public:
  Dsv41EngramEngine(const Dsv41Config& cfg, const std::string& model_dir,
                    const EngramOptions& opts = {});
  ~Dsv41EngramEngine();
  Dsv41EngramEngine(const Dsv41EngramEngine&) = delete;
  Dsv41EngramEngine& operator=(const Dsv41EngramEngine&) = delete;

  const EngramLayout& layout() const { return layout_; }
  const EngramTokenMap& token_map() const { return token_map_; }
  int num_engram_layers() const { return static_cast<int>(tables_.size()); }
  const EngramLayerTable& table(int engram_layer_idx) const {
    return tables_.at(static_cast<size_t>(engram_layer_idx));
  }
  bool tables_loaded() const { return tables_loaded_; }
  bool tables_prewarmed() const { return tables_prewarmed_; }
  double prewarm_ms() const { return prewarm_ms_; }
  double prewarm_gbps() const {
    return (prewarm_ms_ > 0.0 && tables_prewarmed_)
               ? (static_cast<double>(total_table_bytes_) / (prewarm_ms_ * 1e6))
               : 0.0;
  }
  size_t resident_table_bytes() const { return total_table_bytes_; }

  // Explicitly pre-warm all loaded Engram tables into Linux page cache and
  // populate process PTEs using parallel sequential readahead + page touches.
  // Returns elapsed wall time in milliseconds.
  double prewarm_host_ram(int num_threads = 0,
                          size_t chunk_bytes = 32ULL << 20);

  // Create a per-request hash state session.
  EngramHashSession create_session(int max_seq_len = 131072) const {
    return EngramHashSession(layout_, token_map_, max_seq_len);
  }

  // Gather & dequantize `num_tokens * n_hash_cols` rows for one engram layer.
  // `hash_ids_all`: [num_tokens, n_engram_layers, n_hash_cols] from EngramHashSession,
  //                 or if `stride_layers == false`, [num_tokens, n_hash_cols] for this layer.
  // `out_bf16`: [num_tokens, n_hash_cols * head_dim] (i.e. [num_tokens, 6144]) BF16 bits.
  // Designed to write directly into pinned host staging memory for async H2D copy.
  void lookup_bf16(int engram_layer_idx, const int64_t* hash_ids,
                   int num_tokens, uint16_t* out_bf16,
                   bool strided_by_all_layers = true) const;

  // Same lookup returning FP32 [num_tokens, n_hash_cols * head_dim] (for verification).
  void lookup_fp32(int engram_layer_idx, const int64_t* hash_ids,
                   int num_tokens, float* out_fp32,
                   bool strided_by_all_layers = true) const;

  // Zero-dequant raw gather into packed MXFP8 host staging buffers:
  // `out_fp8`:   [num_tokens, n_hash_cols * head_dim] F8_E4M3 bytes
  // `out_scale`: [num_tokens, n_hash_cols * (head_dim / 32)] UE8M0 bytes
  void lookup_raw_mxfp8(int engram_layer_idx, const int64_t* hash_ids,
                        int num_tokens, uint8_t* out_fp8, uint8_t* out_scale,
                        bool strided_by_all_layers = true) const;

  // Bind an external table (for synthetic unit tests without 203 GB shards).
  void attach_external_table(int engram_layer_idx, const uint8_t* weight_fp8,
                             const uint8_t* scale_ue8m0,
                             int64_t num_embeddings);

 private:
  struct PrewarmRegion {
    int fd = -1;
    const uint8_t* ptr = nullptr;
    size_t file_off = 0;
    size_t len = 0;
  };

  Dsv41TextConfig text_cfg_;
  EngramLayout layout_;
  EngramTokenMap token_map_;
  std::unique_ptr<Dsv41Safetensors> engram_shards_;
  std::vector<EngramLayerTable> tables_;
  std::vector<PrewarmRegion> prewarm_regions_;
  bool tables_loaded_ = false;
  bool tables_prewarmed_ = false;
  bool madvise_random_ = true;
  [[maybe_unused]] bool madvise_hugepage_ = true;
  bool mlocked_ = false;
  double prewarm_ms_ = 0.0;
  uint64_t prewarm_checksum_ = 0;
  size_t total_table_bytes_ = 0;
};

}  // namespace umminfer::deepseek_v41
