// SPDX-License-Identifier: Apache-2.0
// SI-4: Single-Pass Streaming Fused Sparse Indexer.
//
// Pure host/device ABI plus the CPU reference oracle. The CUDA implementation
// lives in fused_indexer.cu; the zero-CUDA host tests include only this header.
//
// Scoring contract (bit-exact between the CUDA kernel and the CPU oracle):
//
//   dot_h(p)   = sum_{d=0..127} k[p,h? no: k[p,d]] * q[row,h,d]
//   s_h(p)     = relu(dot_h(p) * kscale[p]) * w[row,h]
//   score(p)   = sum_{h=0..31} s_h(p)
//
// Each dot is 8 independent correctly-rounded FMA chains in fixed d order,
// followed by one fixed pairwise add tree; the 32 head values then go through
// the same fixed shuffle tree. Device uses __fmaf_rn/__fadd_rn and the host
// oracle uses std::fmaf with -ffp-contract=off, so both round identically.
//
// Selection order is the strict total order (score descending, position
// ascending). The composite uint64 rank key
//
//   key = (fp32_order_key(score) << 32) | (~uint32(position))
//
// is unique per position inside a row, so radix selection has no tie cap and
// no boundary-bin overflow.
//
// Block candidates group CB=8 positions. A block score is the max of the eight
// position scores; the final block of a row is pinned to +infinity, matching
// the reference indexer semantics.

#ifndef UMM_SI4_FUSED_INDEXER_CUH
#define UMM_SI4_FUSED_INDEXER_CUH

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#define SI4_HD __host__ __device__
#define SI4_D __device__
#include <cuda_fp8.h>
#else
#define SI4_HD
#define SI4_D
#endif

namespace umminfer {
namespace kv_cache {
namespace si4 {

// ---------------------------------------------------------------------------
// Frozen shape constants (DeepSeek-style indexer: D=128, H=32, Top-512).
// ---------------------------------------------------------------------------
constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kTopK = 512;
constexpr int kBlockTokens = 8;
constexpr int kBlockTopK = 2048;
constexpr int kPageTokens = 64;
constexpr int kChunkTokens = 4096;  // positions per scoring CTA (512 blocks)
constexpr int kBlockChunkBlocks = 4096;  // blocks per standalone select CTA
constexpr int kThreads = 128;
constexpr int kMaxRows = 8;

// Sentinel score for positions outside the valid domain.
constexpr float kNegInf = -INFINITY;
constexpr float kPosInf = INFINITY;

// ---------------------------------------------------------------------------
// Configuration and workspace ABI.
// ---------------------------------------------------------------------------
struct FusedIndexerConfig {
  int rows = 1;
  int heads = kHeads;
  int head_dim = kHeadDim;
  int topk = kTopK;
  int block_tokens = kBlockTokens;
  int block_topk = kBlockTopK;
  int page_tokens = kPageTokens;
  int chunk_tokens = kChunkTokens;
  int block_chunk_blocks = kBlockChunkBlocks;
  int threads = kThreads;
  int max_len = 0;  // padded logical width for every row

  SI4_HD int max_ctas() const {
    return (max_len + chunk_tokens - 1) / chunk_tokens;
  }
  SI4_HD int max_blocks() const {
    return (max_len + block_tokens - 1) / block_tokens;
  }
  SI4_HD int blocks_per_chunk() const { return chunk_tokens / block_tokens; }
  SI4_HD int max_block_ctas() const {
    return (max_blocks() + block_chunk_blocks - 1) / block_chunk_blocks;
  }
  SI4_HD int mask_words() const { return (max_len + 31) / 32; }
  SI4_HD int block_bit_words() const { return (max_blocks() + 31) / 32; }
  SI4_HD int record_bytes() const {
    return page_tokens * head_dim + page_tokens * static_cast<int>(sizeof(float));
  }
};

// One survivor entry. The epoch tags the generation that wrote it so a CUDA
// Graph replay cannot read slots left by an earlier replay.
struct TaggedCandidate {
  float score;
  int32_t pos;
  uint32_t epoch;
};

struct FusedIndexerWorkspace {
  int max_rows = 0;
  int max_ctas = 0;
  int max_block_ctas = 0;
  int max_blocks = 0;
  int surv_cap = 0;  // bounded token candidates per row (<= kTokenCandCap)
  int tok_stride = 0;  // round_up(surv_cap, topk), merge scan stride
  int block_stride = 0;  // round_up(max_blocks, kKeepBlocks)
  uint32_t* epoch = nullptr;
  uint32_t* surv_count = nullptr;  // [max_rows]
  // [rows, tok_stride] rescored candidates from kept blocks
  TaggedCandidate* token_surv = nullptr;
  // [rows, max_block_ctas, block_topk] locked-heap block candidates (block API)
  TaggedCandidate* block_surv = nullptr;
  // [rows, max_blocks] raw block maxima
  float* block_scores = nullptr;
  // [rows, block_stride] dense block maxima for the token-prune radix merge
  TaggedCandidate* block_cand = nullptr;
  // [rows, kKeepBlocks] selected block ids consumed by the rescore pass
  int32_t* kept_blocks = nullptr;
  // Direct low-row-count path: fused packed keys + CUB key sort.
  uint64_t* dir_keys = nullptr;
  uint64_t* dir_keys_out = nullptr;
  void* cub_temp = nullptr;
  size_t cub_temp_bytes = 0;
  size_t bytes = 0;
};

struct FusedIndexerParams {
  FusedIndexerConfig cfg;
  const uint8_t* q = nullptr;             // [rows, heads, head_dim] e4m3
  const float* w = nullptr;               // [rows, heads]
  const uint8_t* k_cache = nullptr;        // paged records, record_bytes each
  const int32_t* block_table = nullptr;    // [rows, block_table_stride]
  int block_table_stride = 0;
  const int32_t* seq_lens = nullptr;      // [rows]
  const uint32_t* token_mask = nullptr;    // [rows, mask_words], 1 = valid
  int32_t* out_topk = nullptr;            // [rows, topk]
  float* out_scores = nullptr;            // [rows, topk] optional
  FusedIndexerWorkspace* ws = nullptr;
  void* stream = nullptr;                 // cudaStream_t
};

struct BlockSelectParams {
  FusedIndexerConfig cfg;
  const float* block_scores = nullptr;  // [rows, score_stride]
  int score_stride = 0;
  const int32_t* seq_lens = nullptr;   // [rows]; null -> cfg.max_len
  int32_t* out_blocks = nullptr;        // [rows, block_topk]
  uint32_t* out_bits = nullptr;        // [rows, block_bit_words] optional
  FusedIndexerWorkspace* ws = nullptr;
  void* stream = nullptr;
};

// Workspace allocation / release (CUDA implementation in fused_indexer.cu).
FusedIndexerWorkspace fused_indexer_workspace_create(
    const FusedIndexerConfig& cfg, int max_rows);
void fused_indexer_workspace_destroy(FusedIndexerWorkspace& ws);

// Enqueues the single-pass scoring + in-CTA top-K filter + deterministic
// total-order merge. Also materializes per-block maxima for the block stage.
// Returns 0 on success, otherwise a CUDA error code.
int launch_fused_sparse_indexer_fp8(const FusedIndexerParams& params);

// Tie-safe per-row Block Top-2048 selection over block maxima. The composite
// 64-bit key makes every tie group exact regardless of size; there is no
// 1024-entry boundary buffer.
int launch_idx_select_blocks(const BlockSelectParams& params);

// Low-row-count direct path: derive per-block maxima from the packed token
// keys produced by launch_fused_sparse_indexer_fp8, filling ws->block_scores.
// The hierarchical path already fills block_scores directly.
int launch_block_scores_from_keys(const FusedIndexerParams& params);

// ---------------------------------------------------------------------------
// FP8 E4M3 decode. The CUDA path converts through fp16; every e4m3 value is
// exactly representable in fp32, so this manual decode is bit-identical.
// ---------------------------------------------------------------------------
SI4_HD inline float si4_decode_e4m3(uint8_t b) {
  const uint32_t sign = (b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0x0Fu;
  const uint32_t m = b & 0x07u;
  uint32_t bits;
  if (e == 0) {
    // Subnormal: m * 2^-9. Normalize the 3-bit mantissa into fp32.
    if (m == 0) {
      bits = sign;  // +/- zero
    } else {
      uint32_t hi = 2;
      if (m < 4) hi = 1;
      if (m < 2) hi = 0;
      const uint32_t expf = hi + 118u;  // unbiased hi-9, fp32 bias 127
      const uint32_t mant = (m - (1u << hi)) << (23 - hi);
      bits = sign | (expf << 23) | mant;
    }
  } else if (e == 15 && m == 7) {
    bits = sign | 0x7FC00000u;  // NaN (never produced by the generators)
  } else {
    // Normal: (1 + m/8) * 2^(e-7); fp32 exponent field = e + 120.
    const uint32_t expf = e + 120u;
    const uint32_t mant = m << 20;  // 3 fraction bits land at 22..20
    bits = sign | (expf << 23) | mant;
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Branchless hardware E4M3 decode for the device hot loop. The value is exactly
// the same fp32 number as si4_decode_e4m3 (e4m3 -> fp16 -> fp32 is exact).
#if defined(__CUDACC__)
SI4_D inline float si4_decode_e4m3_dev(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
  return __half2float(h);
}

// 8-way independent-accumulator FMA dot over D=128 already-decoded FP32
// vectors. The interleaved chains break the add dependency so the warp hides
// latency; the fixed combine tree is mirrored exactly by si4_dot128_host.
// Correctly-rounded FMA (single rounding of product+add) matches std::fmaf.
// Pre-decoding Q once per CTA and K once per position removes redundant FP8
// conversion from the per-position inner loop.
SI4_D inline float si4_dot128_f32(const float* kf, const float* qf) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int d = 0; d < kHeadDim; d += 8) {
    a0 = __fmaf_rn(kf[d], qf[d], a0);
    a1 = __fmaf_rn(kf[d + 1], qf[d + 1], a1);
    a2 = __fmaf_rn(kf[d + 2], qf[d + 2], a2);
    a3 = __fmaf_rn(kf[d + 3], qf[d + 3], a3);
    a4 = __fmaf_rn(kf[d + 4], qf[d + 4], a4);
    a5 = __fmaf_rn(kf[d + 5], qf[d + 5], a5);
    a6 = __fmaf_rn(kf[d + 6], qf[d + 6], a6);
    a7 = __fmaf_rn(kf[d + 7], qf[d + 7], a7);
  }
  float s01 = __fadd_rn(a0, a1);
  float s23 = __fadd_rn(a2, a3);
  float s45 = __fadd_rn(a4, a5);
  float s67 = __fadd_rn(a6, a7);
  float t0 = __fadd_rn(s01, s23);
  float t1 = __fadd_rn(s45, s67);
  return __fadd_rn(t0, t1);
}

// Warp tree reduction of the 32 per-head values. Lane h starts with head h's
// value; lane 0 holds the total. The exact pairwise association is mirrored by
// si4_head_sum_host, so GPU and CPU stay bit-identical. Every add is RN.
SI4_D inline float si4_head_sum_dev(float x) {
  x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, 16));
  x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, 8));
  x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, 4));
  x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, 2));
  x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, 1));
  return x;
}
#endif

// Host mirror of si4_dot128_f32: same 8 FMA chains and combine tree, with the
// e4m3 decode done inline. std::fmaf is correctly rounded like __fmaf_rn.
inline float si4_dot128_host(const uint8_t* k, const uint8_t* q) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int d = 0; d < kHeadDim; d += 8) {
    a0 = std::fmaf(si4_decode_e4m3(k[d]), si4_decode_e4m3(q[d]), a0);
    a1 = std::fmaf(si4_decode_e4m3(k[d + 1]), si4_decode_e4m3(q[d + 1]), a1);
    a2 = std::fmaf(si4_decode_e4m3(k[d + 2]), si4_decode_e4m3(q[d + 2]), a2);
    a3 = std::fmaf(si4_decode_e4m3(k[d + 3]), si4_decode_e4m3(q[d + 3]), a3);
    a4 = std::fmaf(si4_decode_e4m3(k[d + 4]), si4_decode_e4m3(q[d + 4]), a4);
    a5 = std::fmaf(si4_decode_e4m3(k[d + 5]), si4_decode_e4m3(q[d + 5]), a5);
    a6 = std::fmaf(si4_decode_e4m3(k[d + 6]), si4_decode_e4m3(q[d + 6]), a6);
    a7 = std::fmaf(si4_decode_e4m3(k[d + 7]), si4_decode_e4m3(q[d + 7]), a7);
  }
  float s01 = a0 + a1;
  float s23 = a2 + a3;
  float s45 = a4 + a5;
  float s67 = a6 + a7;
  float t0 = s01 + s23;
  float t1 = s45 + s67;
  return t0 + t1;
}

// Host mirror of si4_head_sum_dev: emulate the in-register shfl_down tree with
// the same pairwise association. Ascending in-place updates read a partner
// that has not yet been updated at this offset, matching the shuffle snapshot.
inline float si4_head_sum_host(const float v[kHeads]) {
  float x[kHeads];
  for (int h = 0; h < kHeads; ++h) x[h] = v[h];
  for (int off = 16; off > 0; off >>= 1) {
    for (int l = 0; l + off < kHeads; ++l) {
      x[l] = x[l] + x[l + off];
    }
  }
  return x[0];
}

// Order-preserving fp32 -> uint32: larger float -> larger unsigned key.
SI4_HD inline uint32_t si4_fp32_order_key(float x) {
  uint32_t b;
  std::memcpy(&b, &x, sizeof(b));
  if (b & 0x80000000u) {
    return b ^ 0xFFFFFFFFu;
  }
  return b | 0x80000000u;
}

// Strict total-order rank key: larger means better. Low word inverts the
// position so equal scores rank smaller positions first.
SI4_HD inline uint64_t si4_rank_key(float score, int32_t pos) {
  return (static_cast<uint64_t>(si4_fp32_order_key(score)) << 32) |
         static_cast<uint32_t>(~static_cast<uint32_t>(pos));
}

// True iff (sa, pa) ranks above (sb, pb) under (score desc, pos asc).
SI4_HD inline bool si4_better(float sa, int32_t pa, float sb, int32_t pb) {
  if (sa != sb) {
    return sa > sb;
  }
  return pa < pb;
}

// Canonicalize signed zero so +/-0 compare and hash identically.
SI4_HD inline float si4_canonical_zero(float s) {
  if (s == 0.0f) {
    return 0.0f;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Bounded min-heap of K candidates. Root is the worst kept candidate. The heap
// is the running K-th threshold: an incoming item that does not beat the root
// is discarded without storage. Exact under the total order, so arbitrary tie
// multiplicities are safe (no fixed boundary bin).
// ---------------------------------------------------------------------------
SI4_HD inline void si4_heap_sift_up(float* hs, int32_t* hp, int i) {
  while (i > 0) {
    int parent = (i - 1) >> 1;
    // Min-heap by rank: if parent is better than child, swap.
    if (si4_better(hs[parent], hp[parent], hs[i], hp[i])) {
      float ts = hs[parent];
      hs[parent] = hs[i];
      hs[i] = ts;
      int32_t tp = hp[parent];
      hp[parent] = hp[i];
      hp[i] = tp;
      i = parent;
    } else {
      break;
    }
  }
}

SI4_HD inline void si4_heap_sift_down(float* hs, int32_t* hp, int n, int i) {
  for (;;) {
    int left = i * 2 + 1;
    int right = left + 1;
    int worst = i;
    // Worst = lowest rank. Pick the worse of i and children.
    if (left < n && si4_better(hs[worst], hp[worst], hs[left], hp[left])) {
      worst = left;
    }
    if (right < n && si4_better(hs[worst], hp[worst], hs[right], hp[right])) {
      worst = right;
    }
    if (worst == i) {
      break;
    }
    float ts = hs[worst];
    hs[worst] = hs[i];
    hs[i] = ts;
    int32_t tp = hp[worst];
    hp[worst] = hp[i];
    hp[i] = tp;
    i = worst;
  }
}

// Insert one candidate into a heap of capacity K. `n` is the current size.
// Returns the new size. Caller serializes access when shared.
SI4_HD inline int si4_heap_insert(float* hs, int32_t* hp, int n, int K,
                                   float score, int32_t pos) {
  if (n < K) {
    hs[n] = score;
    hp[n] = pos;
    si4_heap_sift_up(hs, hp, n);
    return n + 1;
  }
  if (si4_better(score, pos, hs[0], hp[0])) {
    hs[0] = score;
    hp[0] = pos;
    si4_heap_sift_down(hs, hp, n, 0);
  }
  return n;
}

// ---------------------------------------------------------------------------
// CPU reference oracle. These functions define the exact expected outputs.
// ---------------------------------------------------------------------------
struct CpuIndexerInput {
  int rows = 1;
  int max_len = 0;
  const uint8_t* q = nullptr;            // [rows, heads, dim]
  const float* w = nullptr;              // [rows, heads]
  const uint8_t* k_cache = nullptr;
  int record_bytes = 0;
  const int32_t* block_table = nullptr;
  int block_table_stride = 0;
  const int32_t* seq_lens = nullptr;
  const uint32_t* token_mask = nullptr;
  int mask_words = 0;
  int page_tokens = kPageTokens;
};

// Exact score for one logical position of one row.
inline float cpu_score_at(const CpuIndexerInput& in, int row, int p) {
  const int H = kHeads;
  const int D = kHeadDim;
  const int L = in.seq_lens ? in.seq_lens[row] : in.max_len;
  if (p < 0 || p >= L) {
    return kNegInf;
  }
  if (in.token_mask != nullptr) {
    uint32_t word = in.token_mask[row * in.mask_words + (p >> 5)];
    if (((word >> (p & 31)) & 1u) == 0) {
      return kNegInf;
    }
  }
  const int page = p / in.page_tokens;
  const int off = p % in.page_tokens;
  const int32_t phys = in.block_table[row * in.block_table_stride + page];
  const uint8_t* rec = in.k_cache + static_cast<size_t>(phys) * in.record_bytes;
  const uint8_t* kp = rec + static_cast<size_t>(off) * D;
  const float* scales = reinterpret_cast<const float*>(
      rec + static_cast<size_t>(in.page_tokens) * D);
  const float kscale = scales[off];

  float vh[kHeads];
  const uint8_t* qrow = in.q + static_cast<size_t>(row) * H * D;
  const float* wrow = in.w + static_cast<size_t>(row) * H;
  for (int h = 0; h < H; ++h) {
    const uint8_t* qh = qrow + static_cast<size_t>(h) * D;
    float dot = si4_dot128_host(kp, qh);
    float v = dot * kscale;
    v = (v > 0.0f) ? v : 0.0f;
    vh[h] = v * wrow[h];
  }
  return si4_canonical_zero(si4_head_sum_host(vh));
}

// Brute-force total-order top-K over positions [0, L). Returns indices in
// best-first order and their scores. Pads with -1 / -inf to K.
inline void cpu_oracle_topk(const CpuIndexerInput& in, int row, int K,
                            std::vector<int32_t>* out_idx,
                            std::vector<float>* out_score) {
  const int L = in.seq_lens ? in.seq_lens[row] : in.max_len;
  std::vector<std::pair<float, int32_t>> all;
  all.reserve(static_cast<size_t>(L));
  for (int p = 0; p < L; ++p) {
    all.emplace_back(cpu_score_at(in, row, p), p);
  }
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
    return si4_better(a.first, a.second, b.first, b.second);
  });
  out_idx->assign(K, -1);
  if (out_score) {
    out_score->assign(K, kNegInf);
  }
  int n = std::min(K, static_cast<int>(all.size()));
  for (int i = 0; i < n; ++i) {
    (*out_idx)[i] = all[i].second;
    if (out_score) {
      (*out_score)[i] = all[i].first;
    }
  }
}

// Block maxima for one row: max of CB position scores, last block pinned +inf.
inline std::vector<float> cpu_block_scores(const CpuIndexerInput& in, int row) {
  const int L = in.seq_lens ? in.seq_lens[row] : in.max_len;
  const int nb = (L + kBlockTokens - 1) / kBlockTokens;
  std::vector<float> bs(nb, kNegInf);
  for (int b = 0; b < nb; ++b) {
    float mx = kNegInf;
    for (int e = 0; e < kBlockTokens; ++e) {
      int p = b * kBlockTokens + e;
      if (p < L) {
        float s = cpu_score_at(in, row, p);
        if (s > mx) {
          mx = s;
        }
      }
    }
    bs[b] = mx;
  }
  if (nb > 0) {
    bs[(L - 1) / kBlockTokens] = kPosInf;
  }
  return bs;
}

// Exact top-BlockTopK blocks from a block-score array, best-first, padded -1.
inline void cpu_select_blocks(const float* block_scores, int nb, int K,
                              std::vector<int32_t>* out_blocks,
                              std::vector<uint32_t>* out_bits,
                              int bit_words) {
  std::vector<std::pair<float, int32_t>> all;
  all.reserve(nb);
  for (int b = 0; b < nb; ++b) {
    all.emplace_back(block_scores[b], b);
  }
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
    return si4_better(a.first, a.second, b.first, b.second);
  });
  out_blocks->assign(K, -1);
  int n = std::min(K, nb);
  for (int i = 0; i < n; ++i) {
    (*out_blocks)[i] = all[i].second;
  }
  if (out_bits) {
    out_bits->assign(bit_words, 0u);
    for (int i = 0; i < n; ++i) {
      int b = (*out_blocks)[i];
      (*out_bits)[b >> 5] |= (1u << (b & 31));
    }
  }
}

// Host simulation of the streaming chunk-filter + merge pipeline. Uses the
// same bounded heap as the device CTA and the same total order. This validates
// the algorithm (including tie overflow) without a GPU.
inline void cpu_streaming_topk(const float* scores, int len, int K,
                               int chunk, std::vector<int32_t>* out_idx,
                               std::vector<float>* out_score) {
  std::vector<std::pair<float, int32_t>> survivors;
  for (int start = 0; start < len; start += chunk) {
    int n = std::min(chunk, len - start);
    std::vector<float> hs(K, kNegInf);
    std::vector<int32_t> hp(K, -1);
    int hn = 0;
    for (int i = 0; i < n; ++i) {
      int p = start + i;
      hn = si4_heap_insert(hs.data(), hp.data(), hn, K, scores[p], p);
    }
    for (int i = 0; i < hn; ++i) {
      survivors.emplace_back(hs[i], hp[i]);
    }
  }
  std::sort(survivors.begin(), survivors.end(), [](const auto& a,
                                                   const auto& b) {
    return si4_better(a.first, a.second, b.first, b.second);
  });
  out_idx->assign(K, -1);
  if (out_score) {
    out_score->assign(K, kNegInf);
  }
  int n = std::min(K, static_cast<int>(survivors.size()));
  for (int i = 0; i < n; ++i) {
    (*out_idx)[i] = survivors[i].second;
    if (out_score) {
      (*out_score)[i] = survivors[i].first;
    }
  }
}

}  // namespace si4
}  // namespace kv_cache
}  // namespace umminfer

#endif  // UMM_SI4_FUSED_INDEXER_CUH
