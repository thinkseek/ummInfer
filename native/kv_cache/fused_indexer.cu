// SPDX-License-Identifier: Apache-2.0
// SI-4: Hopper SM90 single-pass streaming fused sparse indexer.
//
// Two stages:
//   1. fused_score_filter_kernel: one CTA per (row, position chunk). Each warp
//      scores one position with 32 lanes mapped to the 32 heads (exact
//      RN mul/add order shared with the CPU oracle). Each warp keeps a running
//      top-512 threshold heap; the CTA reduces four warp lists to exactly 512
//      tagged survivors. Block maxima (8 positions) are written for the block
//      selector. No M x L fp32 logits buffer is ever written.
//   2. merge_radix_kernel<K>: one CTA per row. An 8-digit radix selection over
//      the unique 64-bit total-order rank key finds the K-th threshold with no
//      tie cap, then a bitonic sort emits best-first order.
//
// The block path is launch_idx_select_blocks: locked bounded heap filter over
// block maxima followed by the same radix merge. Composite keys make every
// tie multiplicity exact; the SuperInfer 1024-entry boundary-bin cap does not
// exist here.

#include "fused_indexer.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <cstdint>

namespace umminfer {
namespace kv_cache {
namespace si4 {

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;  // 4
// Float Q row stride: 133 floats per 128-wide row pads the bank mapping so the
// 32 head lanes at a fixed element spread across distinct banks.
constexpr int kQFStride = 133;
// Tie-safe block pruning bound. The token top-K is contained in the top
// kKeepBlocks blocks by (bmax desc, block pos asc): at most kTopK-1 blocks sit
// strictly above the K-th block max, and the boundary score can tie across at
// most kTopK further blocks (each contributes >=1 tied token). 2*kTopK covers
// both. Rescoring their kBlockTokens tokens yields a fixed candidate cap.
constexpr int kKeepBlocks = 2 * kTopK;
constexpr int kTokenCandCap = kKeepBlocks * kBlockTokens;  // 8192

#define SI4_CUDA_CHECK(call)                                                    \
  do {                                                                          \
    cudaError_t _e = (call);                                                    \
    if (_e != cudaSuccess) {                                                    \
      return static_cast<int>(_e);                                              \
    }                                                                           \
  } while (0)

struct Candidate {
  float score;
  int32_t pos;
};

__device__ __forceinline__ int si4_clamp_len(int raw, int hi) {
  if (raw < 0) return 0;
  if (raw > hi) return hi;
  return raw;
}

__device__ __forceinline__ bool cand_better(float sa, int32_t pa, float sb,
                                            int32_t pb) {
  return si4_better(sa, pa, sb, pb);
}

// Descending bitonic sort of n power-of-two candidates. Best first under the
// total order. Uses one __syncthreads per compare stage.
__device__ void bitonic_sort_desc(Candidate* a, int n, int tid, int nthreads) {
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < n; i += nthreads) {
        int j = i ^ stride;
        if (j > i) {
          bool low = ((i & size) == 0);
          bool ib = cand_better(a[i].score, a[i].pos, a[j].score, a[j].pos);
          bool jb = cand_better(a[j].score, a[j].pos, a[i].score, a[i].pos);
          if (low) {
            if (jb) {
              Candidate t = a[i];
              a[i] = a[j];
              a[j] = t;
            }
          } else {
            if (ib) {
              Candidate t = a[i];
              a[i] = a[j];
              a[j] = t;
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ void epoch_bump_kernel(uint32_t* epoch) {
  atomicAdd(epoch, 1u);
}

// ---------------------------------------------------------------------------
// Hierarchical fused indexer.
//
// Pass 1 (score_blockmax_kernel) scores every token with the exact FP8 dot and
// reduces each 8-token block to its maximum. It keeps no per-token state, so it
// runs at full occupancy and writes only L/8 block maxima (no M x L logits).
// A radix sort ranks blocks by (bmax desc, block pos asc); the tie-safe prefix
// of kKeepBlocks blocks is rescored in pass 2 and sorted to the token Top-K.
// ---------------------------------------------------------------------------
struct ScoreSmem {
  // Q decoded once to FP32 (exact e4m3 decode), bank-conflict-free stride.
  float sQf[kHeads][kQFStride];
  float sW[kHeads];
  // Current position K pre-decoded once per position.
  alignas(16) float sKf[kWarps][kHeadDim];
};

// Score one position. All 32 lanes of the warp call this together; lane h owns
// head h. Every lane returns the identical total score. Q is pre-decoded FP32;
// K is decoded cooperatively once into sKf by the caller's warp.
__device__ float score_position_f32(
    int p, bool valid, const uint8_t* k_cache, int record_bytes,
    int page_tokens, const int32_t* btab_row, int warp, int lane,
    ScoreSmem* sm) {
  if (!valid) {
    return kNegInf;
  }
  const int page = p / page_tokens;
  const int off = p % page_tokens;
  const int32_t phys = btab_row[page];
  const uint8_t* rec =
      k_cache + static_cast<size_t>(phys) * static_cast<size_t>(record_bytes);
  const uint8_t* kp = rec + static_cast<size_t>(off) * kHeadDim;
  const float* scales = reinterpret_cast<const float*>(
      rec + static_cast<size_t>(page_tokens) * kHeadDim);
  const float kscale = scales[off];

  // Cooperative K load + one-time FP8 decode into FP32 smem. Each lane decodes
  // four distinct bytes; the 32 head-dots then reuse sKf instead of decoding
  // the same K bytes 32 times.
  uint32_t kv;
  std::memcpy(&kv, kp + lane * 4, sizeof(kv));
  sm->sKf[warp][lane * 4 + 0] = si4_decode_e4m3_dev((uint8_t)kv);
  sm->sKf[warp][lane * 4 + 1] = si4_decode_e4m3_dev((uint8_t)(kv >> 8));
  sm->sKf[warp][lane * 4 + 2] = si4_decode_e4m3_dev((uint8_t)(kv >> 16));
  sm->sKf[warp][lane * 4 + 3] = si4_decode_e4m3_dev((uint8_t)(kv >> 24));
  __syncwarp();

  float dot = si4_dot128_f32(sm->sKf[warp], sm->sQf[lane]);
  float v = __fmul_rn(dot, kscale);
  v = (v > 0.0f) ? v : 0.0f;
  v = __fmul_rn(v, sm->sW[lane]);
  // Warp tree over heads; lane 0 holds the total, bit-identical to the host
  // si4_head_sum_host association.
  return si4_canonical_zero(si4_head_sum_dev(v));
}

// Load one row's Q/W into the scoring smem.
__device__ void load_qw(FusedIndexerParams p, int row, ScoreSmem* sm) {
  const int tid = threadIdx.x;
  const uint8_t* qrow = p.q + static_cast<size_t>(row) * kHeads * kHeadDim;
  const float* wrow = p.w + static_cast<size_t>(row) * kHeads;
  for (int i = tid; i < kHeads * kHeadDim; i += kThreads) {
    sm->sQf[i / kHeadDim][i % kHeadDim] = si4_decode_e4m3_dev(qrow[i]);
  }
  for (int h = tid; h < kHeads; h += kThreads) {
    sm->sW[h] = wrow[h];
  }
  __syncthreads();
}

// Pass 1: score every token in the CTA's block range and write block maxima.
__global__ void score_blockmax_kernel(FusedIndexerParams p,
                                      float* block_scores_dev) {
  __shared__ ScoreSmem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const FusedIndexerConfig& cfg = p.cfg;

  load_qw(p, row, &sm);

  const int Lraw = p.seq_lens ? p.seq_lens[row] : cfg.max_len;
  const int L = si4_clamp_len(Lraw, cfg.max_len);
  const int max_blocks = cfg.max_blocks();
  const int bpc = cfg.blocks_per_chunk();

  const int last_block = (L > 0) ? (L - 1) / kBlockTokens : -1;
  float* block_row =
      block_scores_dev + static_cast<size_t>(row) * max_blocks;
  const int32_t* btab_row =
      p.block_table + static_cast<size_t>(row) * p.block_table_stride;

  for (int cb = warp; cb < bpc; cb += kWarps) {
    const int cbg = cta * bpc + cb;  // global block id
    const int p0 = cbg * kBlockTokens;
    float bmax = kNegInf;
    for (int e = 0; e < kBlockTokens; ++e) {
      const int pos = p0 + e;
      const bool in_domain = pos < L;
      bool scored = in_domain;
      if (scored && p.token_mask != nullptr) {
        uint32_t word =
            p.token_mask[static_cast<size_t>(row) * cfg.mask_words() +
                         (pos >> 5)];
        scored = ((word >> (pos & 31)) & 1u) != 0;
      }
      float score = score_position_f32(
          pos, scored, p.k_cache, cfg.record_bytes(), cfg.page_tokens,
          btab_row, warp, lane, &sm);
      if (score > bmax) bmax = score;
    }
    if (lane == 0) {
      if (cbg == last_block) bmax = kPosInf;  // newest block pinned
      if (cbg < max_blocks) block_row[cbg] = bmax;
    }
    __syncwarp();
  }
}

// Lean direct pack for few rows: same position-stride traversal as the 2-pass
// scoring kernel, but writes the total-order key directly (fusing the key-build
// pass). No FP32 logits buffer. Block maxima are derived separately.
__global__ void direct_pack_kernel(FusedIndexerParams p, uint64_t* keys) {
  __shared__ ScoreSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const FusedIndexerConfig& cfg = p.cfg;
  load_qw(p, row, &sm);

  const int Lraw = p.seq_lens ? p.seq_lens[row] : cfg.max_len;
  const int L = si4_clamp_len(Lraw, cfg.max_len);
  const int start = cta * cfg.chunk_tokens;
  const int end = min(start + cfg.chunk_tokens, L);
  const int32_t* btab_row =
      p.block_table + static_cast<size_t>(row) * p.block_table_stride;

  for (int pos = start + warp; pos < end; pos += kWarps) {
    bool scored = true;
    if (p.token_mask != nullptr) {
      uint32_t word =
          p.token_mask[static_cast<size_t>(row) * cfg.mask_words() +
                       (pos >> 5)];
      scored = ((word >> (pos & 31)) & 1u) != 0;
    }
    float score = score_position_f32(
        pos, scored, p.k_cache, cfg.record_bytes(), cfg.page_tokens,
        btab_row, warp, lane, &sm);
    if (lane == 0) {
      keys[static_cast<size_t>(row) * cfg.max_len + pos] =
          ~si4_rank_key(score, pos);
    }
    __syncwarp();
  }
}

// Inverse of si4_fp32_order_key on the high word of the inverted rank key.
__device__ __forceinline__ float si4_key_to_score(uint64_t key) {
  uint32_t ok = static_cast<uint32_t>(~(key >> 32));
  uint32_t bits;
  if (ok & 0x80000000u) {
    bits = ok ^ 0x80000000u;
  } else {
    bits = ok ^ 0xFFFFFFFFu;
  }
  float s;
  std::memcpy(&s, &bits, sizeof(s));
  return s;
}

// Derive per-block maxima from the packed position-order keys. Used by the
// low-row-count path to keep the coupled block selector fed without coupling
// the hot pack loop to block reduction.
__global__ void blockmax_from_keys_kernel(FusedIndexerParams p,
                                          const uint64_t* keys,
                                          float* block_scores) {
  const int row = blockIdx.y;
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  const FusedIndexerConfig& cfg = p.cfg;
  const int max_blocks = cfg.max_blocks();
  if (b >= max_blocks) return;
  const int Lraw = p.seq_lens ? p.seq_lens[row] : cfg.max_len;
  const int L = si4_clamp_len(Lraw, cfg.max_len);
  const int p0 = b * kBlockTokens;
  float bmax = kNegInf;
  for (int e = 0; e < kBlockTokens; ++e) {
    int pos = p0 + e;
    if (pos < L) {
      bmax = fmaxf(bmax, si4_key_to_score(
                            keys[static_cast<size_t>(row) * cfg.max_len + pos]));
    }
  }
  if (b == (L - 1) / kBlockTokens) bmax = kPosInf;
  block_scores[static_cast<size_t>(row) * max_blocks + b] = bmax;
}

// Pack raw block maxima into epoch-tagged dense candidates for the radix merge.
// Out-of-range slots are left zeroed by the launcher memset (epoch 0 != current).
__global__ void pack_block_candidates_kernel(const float* block_scores,
                                             int max_blocks,
                                             int block_stride,
                                             const uint32_t* epoch_ptr,
                                             TaggedCandidate* block_cand) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= block_stride || i >= max_blocks) return;
  const uint32_t ep = *epoch_ptr;
  block_cand[static_cast<size_t>(row) * block_stride + i] = {
      block_scores[static_cast<size_t>(row) * max_blocks + i], i, ep};
}

// Pass 2: rescore the kept top-prefix blocks and append their in-domain tokens
// to the per-row candidate buffer. The prefix is tie-safe (see kKeepBlocks).
// CTAs partition the kept-block slots so the rescoring spreads over SMs.
constexpr int kRescoreBlocksPerCta = 16;
__global__ void rescore_kept_blocks_kernel(FusedIndexerParams p,
                                          const int32_t* kept_ids,
                                          int max_blocks, int keep_n,
                                          TaggedCandidate* surv,
                                          uint32_t* surv_count,
                                          uint32_t* epoch_ptr, int cap) {
  __shared__ ScoreSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const FusedIndexerConfig& cfg = p.cfg;

  load_qw(p, row, &sm);
  const uint32_t cur_epoch = *epoch_ptr;

  const int Lraw = p.seq_lens ? p.seq_lens[row] : cfg.max_len;
  const int L = si4_clamp_len(Lraw, cfg.max_len);
  const int nb = (L + kBlockTokens - 1) / kBlockTokens;
  const int nkeep = min(keep_n, nb);
  const int32_t* btab_row =
      p.block_table + static_cast<size_t>(row) * p.block_table_stride;
  TaggedCandidate* row_out = surv + static_cast<size_t>(row) * cap;
  uint32_t* row_count = surv_count + row;

  const int base = cta * kRescoreBlocksPerCta;
  const int end = min(base + kRescoreBlocksPerCta, nkeep);
  for (int slot = base + warp; slot < end; slot += kWarps) {
    const int bid = static_cast<int>(
        kept_ids[static_cast<size_t>(row) * max_blocks + slot]);
    if (bid < 0 || bid >= nb) continue;
    const int p0 = bid * kBlockTokens;
    for (int e = 0; e < kBlockTokens; ++e) {
      const int pos = p0 + e;
      const bool in_domain = pos < L;
      bool scored = in_domain;
      if (scored && p.token_mask != nullptr) {
        uint32_t word =
            p.token_mask[static_cast<size_t>(row) * cfg.mask_words() +
                         (pos >> 5)];
        scored = ((word >> (pos & 31)) & 1u) != 0;
      }
      float score = score_position_f32(
          pos, scored, p.k_cache, cfg.record_bytes(), cfg.page_tokens,
          btab_row, warp, lane, &sm);
      if (lane == 0 && in_domain) {
        uint32_t idx = atomicAdd(row_count, 1u);
        if (idx < static_cast<uint32_t>(cap)) {
          row_out[idx] = {score, pos, cur_epoch};
        }
      }
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// Deterministic radix final merge over tagged survivors.
// ---------------------------------------------------------------------------
template <int K>
__global__ void merge_radix_kernel(const TaggedCandidate* surv,
                                   int surv_per_row, int nctas,
                                   const uint32_t* epoch_ptr,
                                   int32_t* out_idx, float* out_score,
                                   int out_stride, uint32_t* out_bits,
                                   int bit_words) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  __shared__ int hist[256];
  __shared__ Candidate win[K];
  __shared__ int s_count;
  __shared__ int s_nvalid;
  __shared__ uint64_t s_pref;
  __shared__ int s_rem;
  __shared__ int red[32];

  const TaggedCandidate* base =
      surv + static_cast<size_t>(row) * surv_per_row;
  const uint32_t cur_epoch = *epoch_ptr;
  const int N = nctas * K;

  // Count valid, current-generation survivors.
  int local = 0;
  for (int i = tid; i < N; i += nthreads) {
    if (base[i].pos >= 0 && base[i].epoch == cur_epoch) {
      ++local;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    local += __shfl_down_sync(0xffffffff, local, o);
  }
  if ((tid & 31) == 0) {
    red[tid >> 5] = local;
  }
  __syncthreads();
  if (tid == 0) {
    int total = 0;
    for (int w = 0; w < nthreads / 32; ++w) {
      total += red[w];
    }
    s_nvalid = total;
    s_count = 0;
  }
  __syncthreads();
  const int nvalid = s_nvalid;

  auto load_candidate = [&](int i) -> Candidate {
    return {base[i].score, base[i].pos};
  };

  if (nvalid <= K) {
    for (int i = tid; i < K; i += nthreads) {
      win[i] = {kNegInf, 0x7fffffff};
    }
    __syncthreads();
    for (int i = tid; i < N; i += nthreads) {
      if (base[i].pos >= 0 && base[i].epoch == cur_epoch) {
        int idx = atomicAdd(&s_count, 1);
        if (idx < K) {
          win[idx] = load_candidate(i);
        }
      }
    }
    __syncthreads();
  } else {
    uint64_t pref = 0;
    int rem = K;
    for (int sh = 56; sh >= 0; sh -= 8) {
      if (tid < 256) {
        hist[tid] = 0;
      }
      __syncthreads();
      for (int i = tid; i < N; i += nthreads) {
        if (base[i].pos < 0 || base[i].epoch != cur_epoch) {
          continue;
        }
        uint64_t key = si4_rank_key(base[i].score, base[i].pos);
        if (sh < 56) {
          uint64_t high_key = key >> (sh + 8);
          uint64_t high_pref = pref >> (sh + 8);
          if (high_key != high_pref) {
            continue;
          }
        }
        int digit = static_cast<int>((key >> sh) & 0xFFu);
        atomicAdd(&hist[digit], 1);
      }
      __syncthreads();
      if (tid == 0) {
        int gt = 0;
        int dstar = 0;
        for (int d = 255; d >= 0; --d) {
          int h = hist[d];
          if (gt < rem && gt + h >= rem) {
            dstar = d;
            break;
          }
          gt += h;
        }
        pref |= static_cast<uint64_t>(dstar) << sh;
        rem -= gt;
        s_pref = pref;
        s_rem = rem;
      }
      __syncthreads();
      pref = s_pref;
      rem = s_rem;
    }
    const uint64_t pivot = s_pref;
    for (int i = tid; i < N; i += nthreads) {
      if (base[i].pos < 0 || base[i].epoch != cur_epoch) {
        continue;
      }
      uint64_t key = si4_rank_key(base[i].score, base[i].pos);
      if (key >= pivot) {
        int idx = atomicAdd(&s_count, 1);
        if (idx < K) {
          win[idx] = load_candidate(i);
        }
      }
    }
    __syncthreads();
  }

  bitonic_sort_desc(win, K, tid, nthreads);
  __syncthreads();

  int32_t* orow = out_idx + static_cast<size_t>(row) * out_stride;
  float* srow = out_score ? out_score + static_cast<size_t>(row) * out_stride
                          : nullptr;
  for (int i = tid; i < K; i += nthreads) {
    int32_t pos = (win[i].pos == 0x7fffffff) ? -1 : win[i].pos;
    orow[i] = pos;
    if (srow != nullptr) {
      srow[i] = (pos >= 0) ? win[i].score : kNegInf;
    }
  }
  if (out_bits != nullptr) {
    uint32_t* brow = out_bits + static_cast<size_t>(row) * bit_words;
    for (int i = tid; i < K; i += nthreads) {
      int32_t pos = win[i].pos;
      if (pos >= 0 && pos != 0x7fffffff) {
        atomicOr(&brow[pos >> 5], 1u << (pos & 31));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Block selection: locked bounded heap filter over block maxima.
// ---------------------------------------------------------------------------
__device__ void block_lock_acquire(int* lock) {
  while (atomicCAS(lock, 0, 1) != 0) {
  }
  __threadfence_block();
}

__device__ void block_lock_release(int* lock) {
  __threadfence_block();
  atomicExch(lock, 0);
}

__global__ void block_filter_kernel(BlockSelectParams p, TaggedCandidate* bsurv,
                                   uint32_t* epoch_ptr) {
  __shared__ float hs[kBlockTopK];
  __shared__ int32_t hp[kBlockTopK];
  __shared__ int n;
  __shared__ int lock;
  __shared__ uint32_t cur_epoch_s;

  const int tid = threadIdx.x;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const FusedIndexerConfig& cfg = p.cfg;
  if (tid == 0) {
    n = 0;
    lock = 0;
    cur_epoch_s = *epoch_ptr;
  }
  __syncthreads();
  const uint32_t cur_epoch = cur_epoch_s;

  const int Lraw = p.seq_lens ? p.seq_lens[row] : cfg.max_len;
  const int L = si4_clamp_len(Lraw, cfg.max_len);
  const int nb = (L + kBlockTokens - 1) / kBlockTokens;
  const int bchunk = cfg.block_chunk_blocks;
  const int bstart = cta * bchunk;
  int bend = bstart + bchunk;
  if (bend > nb) bend = nb;
  const float* srow =
      p.block_scores + static_cast<size_t>(row) * p.score_stride;

  for (int b = bstart + tid; b < bend; b += kThreads) {
    float score = srow[b];
    block_lock_acquire(&lock);
    n = si4_heap_insert(hs, hp, n, kBlockTopK, score, b);
    block_lock_release(&lock);
  }
  __syncthreads();

  TaggedCandidate* out =
      bsurv +
      (static_cast<size_t>(row) * cfg.max_block_ctas() + cta) * kBlockTopK;
  for (int i = tid; i < kBlockTopK; i += kThreads) {
    if (i < n) {
      out[i] = {hs[i], hp[i], cur_epoch};
    } else {
      out[i] = {kNegInf, -1, cur_epoch};
    }
  }
}

}  // namespace

// Emit Top-K from sorted keys only. The low 32 bits of the inverted rank key
// are the position; the high word encodes the exact fp32 score order.
__global__ void emit_topk_keys_kernel(const uint64_t* keys_out, int L, int K,
                                      int32_t* out_idx, float* out_score) {
  const int row = blockIdx.x;
  const int i = threadIdx.x;
  if (i >= K) return;
  int32_t pos = -1;
  float score = kNegInf;
  if (i < L) {
    uint64_t key = keys_out[static_cast<size_t>(row) * L + i];
    pos = static_cast<int32_t>(static_cast<uint32_t>(key));
    score = si4_key_to_score(key);
  }
  out_idx[static_cast<size_t>(row) * K + i] = pos;
  if (out_score != nullptr) {
    out_score[static_cast<size_t>(row) * K + i] = score;
  }
}

// ---------------------------------------------------------------------------
// Workspace lifecycle.
// ---------------------------------------------------------------------------
FusedIndexerWorkspace fused_indexer_workspace_create(
    const FusedIndexerConfig& cfg, int max_rows) {
  FusedIndexerWorkspace ws;
  ws.max_rows = max_rows;
  ws.max_ctas = cfg.max_ctas();
  ws.max_block_ctas = cfg.max_block_ctas();
  ws.max_blocks = cfg.max_blocks();
  // Pass 2 rescors at most kKeepBlocks blocks (tie-safe) => fixed candidate cap.
  ws.surv_cap = cfg.max_len < kTokenCandCap ? cfg.max_len : kTokenCandCap;
  // merge_radix scans nctas*kTopK entries; pad the per-row stride to kTopK.
  ws.tok_stride = ((ws.surv_cap + kTopK - 1) / kTopK) * kTopK;
  ws.block_stride =
      ((ws.max_blocks + kKeepBlocks - 1) / kKeepBlocks) * kKeepBlocks;

  size_t epoch_bytes = sizeof(uint32_t);
  size_t count_bytes = static_cast<size_t>(max_rows) * sizeof(uint32_t);
  size_t token_bytes =
      static_cast<size_t>(max_rows) * ws.tok_stride * sizeof(TaggedCandidate);
  size_t block_bytes = static_cast<size_t>(max_rows) * ws.max_block_ctas *
                       kBlockTopK * sizeof(TaggedCandidate);
  size_t bcand_bytes =
      static_cast<size_t>(max_rows) * ws.block_stride * sizeof(TaggedCandidate);
  size_t kept_bytes =
      static_cast<size_t>(max_rows) * kKeepBlocks * sizeof(int32_t);
  size_t score_bytes =
      static_cast<size_t>(max_rows) * ws.max_blocks * sizeof(float);
  size_t dir_bytes =
      static_cast<size_t>(max_rows) * cfg.max_len * sizeof(uint64_t);

  cudaMalloc(&ws.epoch, epoch_bytes);
  cudaMemset(ws.epoch, 0, epoch_bytes);
  cudaMalloc(&ws.surv_count, count_bytes);
  cudaMalloc(&ws.token_surv, token_bytes);
  cudaMalloc(&ws.block_surv, block_bytes);
  cudaMalloc(&ws.block_cand, bcand_bytes);
  cudaMalloc(&ws.kept_blocks, kept_bytes);
  cudaMalloc(&ws.block_scores, score_bytes);
  cudaMalloc(&ws.dir_keys, dir_bytes);
  cudaMalloc(&ws.dir_keys_out, dir_bytes);

  cub::DeviceRadixSort::SortKeys(
      nullptr, ws.cub_temp_bytes, ws.dir_keys, ws.dir_keys_out, cfg.max_len);
  cudaMalloc(&ws.cub_temp, ws.cub_temp_bytes);

  ws.bytes = epoch_bytes + count_bytes + token_bytes + block_bytes +
             bcand_bytes + kept_bytes + score_bytes + 2 * dir_bytes +
             ws.cub_temp_bytes;
  return ws;
}

void fused_indexer_workspace_destroy(FusedIndexerWorkspace& ws) {
  if (ws.epoch) cudaFree(ws.epoch);
  if (ws.surv_count) cudaFree(ws.surv_count);
  if (ws.token_surv) cudaFree(ws.token_surv);
  if (ws.block_surv) cudaFree(ws.block_surv);
  if (ws.block_cand) cudaFree(ws.block_cand);
  if (ws.kept_blocks) cudaFree(ws.kept_blocks);
  if (ws.block_scores) cudaFree(ws.block_scores);
  if (ws.dir_keys) cudaFree(ws.dir_keys);
  if (ws.dir_keys_out) cudaFree(ws.dir_keys_out);
  if (ws.cub_temp) cudaFree(ws.cub_temp);
  ws = FusedIndexerWorkspace{};
}

// ---------------------------------------------------------------------------
// Launchers.
// ---------------------------------------------------------------------------
int launch_fused_sparse_indexer_fp8(const FusedIndexerParams& params) {
  const FusedIndexerConfig& cfg = params.cfg;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(params.stream);
  FusedIndexerWorkspace* ws = params.ws;
  if (ws == nullptr || params.q == nullptr || params.w == nullptr ||
      params.k_cache == nullptr || params.block_table == nullptr ||
      params.seq_lens == nullptr || params.out_topk == nullptr) {
    return 1;
  }

  // Low row count: one fused scoring pack + a single CUB sort per row. The
  // block-prune hierarchy pays for itself only when many rows' sorts can run
  // as parallel per-row merges; for one row CUB's parallel radix is faster than
  // the single-CTA block selection.
  if (cfg.rows <= 2) {
    const int L = cfg.max_len;
    direct_pack_kernel<<<dim3(cfg.max_ctas(), cfg.rows), kThreads, 0,
                         stream>>>(params, ws->dir_keys);
    for (int r = 0; r < cfg.rows; ++r) {
      SI4_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
          ws->cub_temp, ws->cub_temp_bytes,
          ws->dir_keys + static_cast<size_t>(r) * L,
          ws->dir_keys_out + static_cast<size_t>(r) * L, L, 0,
          static_cast<int>(sizeof(uint64_t) * 8), stream));
    }
    emit_topk_keys_kernel<<<cfg.rows, kTopK, 0, stream>>>(
        ws->dir_keys_out, L, cfg.topk, params.out_topk, params.out_scores);
    return static_cast<int>(cudaGetLastError());
  }

  SI4_CUDA_CHECK(cudaMemsetAsync(ws->surv_count, 0,
                                 static_cast<size_t>(cfg.rows) *
                                     sizeof(uint32_t),
                                 stream));
  // Zero candidate slots so stale entries carry epoch 0 and are rejected by the
  // epoch-tagged merge after the epoch bump (first bump yields epoch >= 1).
  SI4_CUDA_CHECK(cudaMemsetAsync(
      ws->token_surv, 0,
      static_cast<size_t>(cfg.rows) * ws->tok_stride * sizeof(TaggedCandidate),
      stream));
  SI4_CUDA_CHECK(cudaMemsetAsync(
      ws->block_cand, 0,
      static_cast<size_t>(cfg.rows) * ws->block_stride *
          sizeof(TaggedCandidate),
      stream));

  epoch_bump_kernel<<<1, 1, 0, stream>>>(ws->epoch);

  // Pass 1: exact token scores -> per-block maxima (no M x L logits).
  score_blockmax_kernel<<<dim3(cfg.max_ctas(), cfg.rows), kThreads, 0,
                          stream>>>(params, ws->block_scores);

  // Rank blocks: dense pack then one radix merge per row. The merge uses 1024
  // threads (the radix histogram/scan is the bottleneck); rows run in parallel.
  // The top kKeepBlocks prefix is tie-safe; block ids land in kept_blocks.
  const int mb = ws->max_blocks;
  pack_block_candidates_kernel<<<dim3((ws->block_stride + 255) / 256, cfg.rows),
                                 256, 0, stream>>>(
      ws->block_scores, mb, ws->block_stride, ws->epoch, ws->block_cand);
  merge_radix_kernel<kKeepBlocks><<<cfg.rows, 1024, 0, stream>>>(
      ws->block_cand, ws->block_stride, ws->block_stride / kKeepBlocks,
      ws->epoch, ws->kept_blocks, nullptr, kKeepBlocks, nullptr, 0);

  // Pass 2: rescore the kept block prefix into a fixed bounded candidate set.
  const int keep_n = kKeepBlocks < mb ? kKeepBlocks : mb;
  const int rctas =
      (keep_n + kRescoreBlocksPerCta - 1) / kRescoreBlocksPerCta;
  rescore_kept_blocks_kernel<<<dim3(rctas, cfg.rows), kThreads, 0, stream>>>(
      params, ws->kept_blocks, kKeepBlocks, keep_n, ws->token_surv,
      ws->surv_count, ws->epoch, ws->tok_stride);

  // Deterministic total-order token Top-K in one radix merge per row.
  const int nctas = ws->tok_stride / kTopK;
  merge_radix_kernel<kTopK><<<cfg.rows, 256, 0, stream>>>(
      ws->token_surv, ws->tok_stride, nctas, ws->epoch, params.out_topk,
      params.out_scores, cfg.topk, nullptr, 0);
  return static_cast<int>(cudaGetLastError());
}

int launch_block_scores_from_keys(const FusedIndexerParams& params) {
  const FusedIndexerConfig& cfg = params.cfg;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(params.stream);
  FusedIndexerWorkspace* ws = params.ws;
  if (ws == nullptr || params.seq_lens == nullptr) return 1;
  const int mb = ws->max_blocks;
  blockmax_from_keys_kernel<<<dim3((mb + 255) / 256, cfg.rows), 256, 0,
                              stream>>>(params, ws->dir_keys, ws->block_scores);
  return static_cast<int>(cudaGetLastError());
}

int launch_idx_select_blocks(const BlockSelectParams& params) {
  const FusedIndexerConfig& cfg = params.cfg;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(params.stream);
  FusedIndexerWorkspace* ws = params.ws;
  if (ws == nullptr || params.block_scores == nullptr ||
      params.out_blocks == nullptr) {
    return 1;
  }

  if (params.out_bits != nullptr) {
    size_t bits_bytes =
        static_cast<size_t>(cfg.rows) * cfg.block_bit_words() * sizeof(uint32_t);
    SI4_CUDA_CHECK(cudaMemsetAsync(params.out_bits, 0, bits_bytes, stream));
  }

  epoch_bump_kernel<<<1, 1, 0, stream>>>(ws->epoch);

  dim3 grid(cfg.max_block_ctas(), cfg.rows);
  dim3 block(kThreads);
  block_filter_kernel<<<grid, block, 0, stream>>>(params, ws->block_surv,
                                                  ws->epoch);

  merge_radix_kernel<kBlockTopK><<<cfg.rows, 256, 0, stream>>>(
      ws->block_surv, ws->max_block_ctas * kBlockTopK, ws->max_block_ctas,
      ws->epoch, params.out_blocks, nullptr, cfg.block_topk,
      params.out_bits, cfg.block_bit_words());
  return static_cast<int>(cudaGetLastError());
}

}  // namespace si4
}  // namespace kv_cache
}  // namespace umminfer
