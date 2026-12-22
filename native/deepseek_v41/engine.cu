// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Hopper SM90 inference engine for DeepSeek-V4.1-Flash-1214.
//
// Zero Python in the inference path (Ironclad Law #1). Single strongly-typed
// execution path across TP=1/TP=2/TP=4 NVSwitch (Ironclad Law #4):
//   - 40 Transformer layers with delayed 4-stream mHC (hc_mult=4, 20-iter
//     Sinkhorn, concurrent mHC side stream)
//   - CSA2 Sparse MLA + SWA-128:
//       * kv_source_layer_ids    = [2, 8, 14, 20] (ratios 2, 2, 2, 1)
//       * index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36] (Top-512)
//       * candidate_source_layer = 20 (Top-2048 blocks of 8 -> 16384 pos)
//   - 384-expert Top-6 MXFP4 MoE + 1 shared MXFP8 expert (zero-pad SM90 TC ABI)
//   - Async Host-RAM Engram conditional memory (layers 1 & 14, 202.76 GB in
//     host RAM, 0 GB VRAM, overlapped H2D prefetch via engram_h2d_stream_)
//   - 3-layer DSpark k=5 Markov speculative drafter (mtp.0..2, 128-expert Top-3
//     MXFP4 MoE, vocab-sharded TP4 Markov head, M=6 verify with SWA &
//     compressor state rollback)
//   - Segmented static CUDA Graphs for decode (M=1) and DSpark verify (M=6)
//   - Lazy-loaded pure C++/CUDA 32-layer Vision ViT + 2-layer Aligner
//   - Full PR #1 `visual_shared` streaming visual KV memory + lock-free
//     mid-decode live video append matching `umm-native-stage-inkling2` 100%.
#include "engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_engram.hpp"
#include "dsv41_safetensors.hpp"
#include "dsv41_vision.cuh"
#include "dsv41_weights.hpp"
#include "kernels/dsv41_dense_fp8_sm90.cuh"
#include "kernels/dsv41_dspark_sm90.cuh"
#include "kernels/dsv41_indexer_sm90.cuh"
#include "kernels/dsv41_kernel_types.hpp"
#include "kernels/dsv41_mhc_ar_sm90.cuh"
#include "kernels/dsv41_mla_sm90.cuh"
#include "kernels/dsv41_moe_sm90.cuh"
#include "kv_cache/visual_shared_kv.hpp"

namespace umminfer::deepseek_v41 {

namespace K = umminfer::dsv41::kernels;
using bf16 = __nv_bfloat16;

namespace {

#define DSV41_CUDA_CHECK(call)                                                \
  do {                                                                        \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
      throw std::runtime_error(std::string("dsv41 CUDA error at ") +          \
                               __FILE__ + ":" + std::to_string(__LINE__) +    \
                               ": " + cudaGetErrorString(err__));             \
    }                                                                         \
  } while (0)

inline double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

inline bool env_flag(const char* name, bool default_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return default_val;
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
      std::strcmp(v, "on") == 0 || std::strcmp(v, "TRUE") == 0) {
    return true;
  }
  if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
      std::strcmp(v, "off") == 0 || std::strcmp(v, "FALSE") == 0) {
    return false;
  }
  return default_val;
}

inline int align_up(int v, int align) { return ((v + align - 1) / align) * align; }

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
  asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// Wave 163: Full-frame single-pass prefill chunk (1536 tokens covers full
// 1280x720 [~618 tok] and 1722x966 Retina [~1,350 tok] desktop frames in ONE
// 384-expert weight-read pass instead of 2-3 redundant passes!).
constexpr int kMaxPrefillChunk = 1536;
// Lamport mailbox capacity (tokens per generation). Sized to a full 1536-token
// prefill chunk so plain BF16 all-reduce completes in ONE NVSwitch barrier;
// the fused GEMM-publish decode/verify path stays restricted to m<=kDecodeMaxM.
constexpr int kLamportCapM = kMaxPrefillChunk;
// Eager-prefill indexer logits/candidate scratch rows. Only the 64-row logits
// window is materialized at 1M context (~256 MB vs 2.0 GiB for M=512); the
// indexer is micro-batched in chunks of this size. topk_indices stays full M
// because sparse attention consumes every row of the chunk.
constexpr int kPrefillIdxBatch = 64;
// Backbone SWA ring capacity: power-of-2 > kMaxPrefillChunk (1536) + kSwaWindow (128) = 1664
// so neither M=6 verify nor 1536-token single-pass prefill can ever overwrite live causal
// SWA slots before sparse_mla reads them (40 * 2048 * 544B = 44.6 MB VRAM total).
constexpr int kSwaRingSlots = 2048;
constexpr int kSwaRingMask = kSwaRingSlots - 1;
constexpr int kDsparkSwaSlots = kSwaWindow + kDsparkBlockSize;  // 133
constexpr size_t kMaxPrefixEntries = 16;
// Minimum reusable LCP for a partial prefix-cache hit (below this a full
// recompute is cheaper than the restore + SWA warmup).
constexpr int kPrefixLcpMin = 256;

// ---- Device helper kernels (embed scatter, SWA/CompKV backup & compaction) --

// Vocab-sharded partial BF16 embedding lookup: [M, 5120] (0 for out-of-range).
__global__ void dsv41_embed_lookup_partial_kernel(
    const int* __restrict__ token_ids, const bf16* __restrict__ embed_w,
    bf16* __restrict__ out, int m, int vocab_start, int vocab_shard) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319 (2 uint4 = 16 BF16/thread = 5120)
  if (t >= m) return;
  const int local_id = token_ids[t] - vocab_start;
  const bool in_range = (local_id >= 0 && local_id < vocab_shard);
  const uint4* src =
      in_range ? reinterpret_cast<const uint4*>(
                     embed_w + static_cast<size_t>(local_id) * kHidden)
               : nullptr;
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kHidden);
  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * 320;
    dst[frag] = in_range ? __ldg(src + frag) : make_uint4(0, 0, 0, 0);
  }
}

// Scatter encoded vision span rows [n_vis, 5120] into [M, 5120] at vis_pos[i].
__global__ void dsv41_scatter_vision_embeds_kernel(
    bf16* __restrict__ embeds, const bf16* __restrict__ vis_embeds,
    const int* __restrict__ vis_pos, int n_vis) {
  const int idx = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  if (idx >= n_vis) return;
  const int dst_row = vis_pos[idx];
  const uint4* src =
      reinterpret_cast<const uint4*>(vis_embeds + static_cast<size_t>(idx) * kHidden);
  uint4* dst =
      reinterpret_cast<uint4*>(embeds + static_cast<size_t>(dst_row) * kHidden);
  dst[tid] = __ldg(src + tid);
  dst[tid + 320] = __ldg(src + tid + 320);
}

// Expand [M, 5120] -> [M, 4, 5120] and initialize identity pre_mix [M, 4] = [1,0,0,0].
__global__ void dsv41_expand_hc_identity_kernel(
    const bf16* __restrict__ x, bf16* __restrict__ h_out,
    float* __restrict__ pre_mix_out, int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  if (t >= m) return;
  if (pre_mix_out != nullptr && tid < kHcMult) {
    pre_mix_out[t * kHcMult + tid] = (tid == 0) ? 1.0f : 0.0f;
  }
  const uint4* src =
      reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * kHidden);
  const size_t h_base = static_cast<size_t>(t) * kHcMult * kHidden;
  const uint4 v0 = __ldg(src + tid);
  const uint4 v1 = __ldg(src + tid + 320);
#pragma unroll
  for (int s = 0; s < kHcMult; ++s) {
    uint4* dst = reinterpret_cast<uint4*>(h_out + h_base + s * kHidden);
    dst[tid] = v0;
    dst[tid + 320] = v1;
  }
}

// Standalone BF16 Lamport collect (all-reduce without mHC post; used for
// vocab-sharded embedding reduction & chunked prefill all-reduce).
__device__ __forceinline__ bool u4_has_negzero_bf16(uint4 x) {
  auto has = [](uint32_t w) {
    return (w & 0xFFFFu) == K::kBf16NegZero || (w >> 16) == K::kBf16NegZero;
  };
  return has(x.x) || has(x.y) || has(x.z) || has(x.w);
}

__global__ void dsv41_lamport_collect_plain_bf16_kernel(
    K::LamportRankMailbox mbox, bf16* __restrict__ out, int m) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  if (t >= m) return;

  uint32_t active_stage;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(active_stage)
               : "l"(mbox.stage_state + 1));
  const uint4 sentinel_u4 =
      make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);

  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kHidden);
  for (int trip = 0; trip < 2; ++trip) {
    const int frag = tid + trip * 320;
    float acc[8] = {};
    for (int r = 0; r < mbox.tp_world; ++r) {
      const size_t slot_u4 =
          ((static_cast<size_t>(active_stage * mbox.tp_world + r) *
                mbox.capacity_m +
            t) *
           kHidden) >>
          3;
      const uint4* ptr =
          reinterpret_cast<const uint4*>(mbox.local) + slot_u4 + frag;
      uint4 v;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
      } while (u4_has_negzero_bf16(v));
      const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(rh[j]);
        acc[2 * j] += f.x;
        acc[2 * j + 1] += f.y;
      }
      reinterpret_cast<uint4*>(mbox.local)[slot_u4 + frag] = sentinel_u4;
    }
    uint4 ov;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      oh[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }
    dst[frag] = ov;
  }
  if (t == 0 && tid == 0) {
    mbox.stage_state[0] = (active_stage + 1u) % K::kLamportGens;
  }
}

// Build per-token positions, backbone SWA ring write slots (`pos & 1023`),
// causal SWA-128 attention indices [M, 128] (mapped mod 1024, padded with -1),
// compressed lengths [M] for ratio 2 & 1, and scalar `*step_start_pos` for
// graph-capturable devpos compressor/indexer kernels.
__global__ void dsv41_build_step_meta_kernel(
    int start_pos, int64_t rope_offset, int m, int64_t* __restrict__ positions,
    int* __restrict__ swa_slots, int* __restrict__ swa_indices,
    int* __restrict__ comp_lens_r2, int* __restrict__ comp_lens_r1,
    int* __restrict__ step_start_pos, int64_t* __restrict__ step_rope_offset) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  if (t >= m) return;
  const int pos = start_pos + t;
  if (tid == 0) {
    if (t == 0 && step_start_pos != nullptr) {
      *step_start_pos = start_pos;
    }
    if (t == 0 && step_rope_offset != nullptr) {
      *step_rope_offset = rope_offset;
    }
    positions[t] = static_cast<int64_t>(pos) + rope_offset;
    swa_slots[t] = pos & kSwaRingMask;
    comp_lens_r2[t] = (pos + 1) / 2;
    comp_lens_r1[t] = pos + 1;
  }
  // Causal SWA-128 window: attend to [max(0, pos - 127) .. pos] mapped mod 1024.
  const int win_start = (pos >= kSwaWindow - 1) ? (pos - (kSwaWindow - 1)) : 0;
  const int win_len = pos - win_start + 1;
  if (tid < kSwaWindow) {
    swa_indices[t * kSwaWindow + tid] =
        (tid < win_len) ? ((win_start + tid) & kSwaRingMask) : -1;
  }
}

// Single-block DSpark context metadata for `dspark_swa_` (128-slot context ring).
__global__ void dsv41_dspark_ctx_meta_kernel(int start_pos, int64_t rope_offset,
                                             int count,
                                             int64_t* __restrict__ positions,
                                             int* __restrict__ swa_slots) {
  const int t = threadIdx.x;
  if (t >= count) return;
  const int pos = start_pos + t;
  positions[t] = static_cast<int64_t>(pos) + rope_offset;
  swa_slots[t] = pos & (kSwaWindow - 1);
}

// Fixed-stride-133 DSpark k=5 input preparation (CUDA-graph invariant stride!).
// `anchor_tok` is passed directly as a scalar (eliminating a host->dev memcpy!);
// `anchor_pos` (= cur_pos_) is the physical slot of `anchor_tok`, while
// `anchor_pos + rope_offset` is its monotonic logical RoPE position.
__global__ void dsv41_dspark_prep_fixed133_kernel(
    int anchor_tok, int* __restrict__ anchor_token_dev, int anchor_pos,
    int64_t rope_offset, int block_size, int noise_token_id,
    int* __restrict__ draft_ids, int64_t* __restrict__ positions,
    int* __restrict__ draft_swa_slots, int* __restrict__ swa_indices_133) {
  const int tid = threadIdx.x;  // 0..255
  if (tid == 0) anchor_token_dev[0] = anchor_tok;
  if (tid < block_size) {
    draft_ids[tid] = (tid == 0) ? anchor_tok : noise_token_id;
    positions[tid] = static_cast<int64_t>(anchor_pos + tid) + rope_offset;
    draft_swa_slots[tid] = kSwaWindow + tid;
  }
  const int ctx_len = (anchor_pos < kSwaWindow) ? anchor_pos : kSwaWindow;
  const int total_slots = kDsparkSwaSlots;  // 133
  for (int i = tid; i < block_size * total_slots; i += blockDim.x) {
    const int col = i % total_slots;
    if (col < ctx_len) {
      swa_indices_133[i] = col;
    } else if (col < kSwaWindow) {
      swa_indices_133[i] = -1;
    } else {
      swa_indices_133[i] = col;  // 128..132 (all 5 draft tokens bidirectional!)
    }
  }
}

// O(1) ratio=2 compressor carry-state restoration after partial verify when
// `(anchor_pos + commit_len)` is odd: copies the single even tail token
// `row_idx = commit_len - 1` from `d_comp_kv_raw_[0..2]` / `d_comp_sc_raw_[0..2]`
// into slot 0 of `comp_kv_state_` / `comp_sc_state_` (layers 2, 8, 14).
// Requires ZERO pre-verify backup and ZERO compressor replay!
__global__ void dsv41_set_comp_carry_kernel(
    const float* __restrict__ kv0, const float* __restrict__ kv1,
    const float* __restrict__ kv2, const float* __restrict__ sc0,
    const float* __restrict__ sc1, const float* __restrict__ sc2,
    float* __restrict__ comp_kv_state, float* __restrict__ comp_sc_state,
    int row_idx) {
  const int slot = blockIdx.x;  // 0..2
  const int d = threadIdx.x;    // 0..511
  if (slot >= 3 || d >= kHeadDim) return;
  const float* kv_src = (slot == 0) ? kv0 : ((slot == 1) ? kv1 : kv2);
  const float* sc_src = (slot == 0) ? sc0 : ((slot == 1) ? sc1 : sc2);
  const size_t src_off = static_cast<size_t>(row_idx) * kHeadDim + d;
  const size_t dst_off = static_cast<size_t>(slot) * 2 * kHeadDim + d;
  comp_kv_state[dst_off] = kv_src[src_off];
  comp_sc_state[dst_off] = sc_src[src_off];
}

// Compact CompKvRecord array [old_len] -> [keep_count] via keep_idx[0..keep_count-1].
__global__ void dsv41_compact_comp_kv_kernel(
    const K::CompKvRecord* __restrict__ src, K::CompKvRecord* __restrict__ tmp,
    const int* __restrict__ keep_idx, int keep_count) {
  const int i = blockIdx.x;
  const int tid = threadIdx.x;  // 0..17 (18 x 16B = 288B exact)
  if (i >= keep_count || tid >= 18) return;
  const int old_i = keep_idx[i];
  const uint4* s = reinterpret_cast<const uint4*>(src + old_i);
  uint4* d = reinterpret_cast<uint4*>(tmp + i);
  d[tid] = s[tid];
}

// Compact IndexerKCache ([max_comp_len, 128] FP8 + [max_comp_len] FP32 scale).
__global__ void dsv41_compact_idx_k_kernel(
    const uint8_t* __restrict__ src_fp8, const float* __restrict__ src_sc,
    uint8_t* __restrict__ tmp_fp8, float* __restrict__ tmp_sc,
    const int* __restrict__ keep_idx, int keep_count) {
  const int i = blockIdx.x;
  const int tid = threadIdx.x;  // 0..7 (8 x 16B = 128B exact)
  if (i >= keep_count || tid >= 8) return;
  const int old_i = keep_idx[i];
  reinterpret_cast<uint4*>(tmp_fp8 + static_cast<size_t>(i) * 128)[tid] =
      reinterpret_cast<const uint4*>(src_fp8 + static_cast<size_t>(old_i) * 128)[tid];
  if (tid == 0) tmp_sc[i] = src_sc[old_i];
}

// Realign SWA ring after visual_shared compaction so the `win = min(keep_count, 128)`
// tail tokens are staged into `swa_tmp[layer * 128 + k]` and copied back to
// `(keep_count - win + k) % ring_slots` (works for both 1024-slot backbone and 128-slot DSpark!).
__global__ void dsv41_realign_swa_ring_kernel(
    const K::SwaKvRecord* __restrict__ swa_in,
    K::SwaKvRecord* __restrict__ swa_tmp, const int* __restrict__ keep_cols,
    int keep_count, int stride_records, int ring_slots) {
  const int layer = blockIdx.x;
  const int k = blockIdx.y;     // 0..win-1
  const int tid = threadIdx.x;  // 0..33 (544B)
  const int win = (keep_count < kSwaWindow) ? keep_count : kSwaWindow;
  if (k >= win || tid >= 34) return;
  const int new_pos = keep_count - win + k;
  const int old_pos = keep_cols[new_pos];
  const int old_slot = old_pos % ring_slots;
  const uint4* s = reinterpret_cast<const uint4*>(
      swa_in + static_cast<size_t>(layer) * stride_records + old_slot);
  uint4* d = reinterpret_cast<uint4*>(
      swa_tmp + static_cast<size_t>(layer) * kSwaWindow + k);
  d[tid] = s[tid];
}

__global__ void dsv41_copy_swa_ring_back_kernel(
    K::SwaKvRecord* __restrict__ swa_out,
    const K::SwaKvRecord* __restrict__ swa_tmp, int keep_count,
    int stride_records, int ring_slots) {
  const int layer = blockIdx.x;
  const int k = blockIdx.y;     // 0..win-1
  const int tid = threadIdx.x;  // 0..33
  const int win = (keep_count < kSwaWindow) ? keep_count : kSwaWindow;
  if (k >= win || tid >= 34) return;
  const int new_slot = (keep_count - win + k) % ring_slots;
  const uint4* s = reinterpret_cast<const uint4*>(
      swa_tmp + static_cast<size_t>(layer) * kSwaWindow + k);
  uint4* d = reinterpret_cast<uint4*>(
      swa_out + static_cast<size_t>(layer) * stride_records + new_slot);
  d[tid] = s[tid];
}

// Gather/scatter 16-head slice [m, nh, 512] <-> [m, total_heads, 512] for TP<4 prefill.
__global__ void dsv41_slice_heads_kernel(
    const bf16* __restrict__ src, bf16* __restrict__ dst, int m,
    int total_heads, int h0, int nh) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63 (64 x 8 BF16 = 512 exact)
  if (t >= m || h >= nh || tid >= 64) return;
  const uint4* s = reinterpret_cast<const uint4*>(
      src + (static_cast<size_t>(t) * total_heads + (h0 + h)) * kHeadDim);
  uint4* d = reinterpret_cast<uint4*>(
      dst + (static_cast<size_t>(t) * nh + h) * kHeadDim);
  d[tid] = s[tid];
}

__global__ void dsv41_unslice_heads_kernel(
    const bf16* __restrict__ src, bf16* __restrict__ dst, int m,
    int total_heads, int h0, int nh) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63
  if (t >= m || h >= nh || tid >= 64) return;
  const uint4* s = reinterpret_cast<const uint4*>(
      src + (static_cast<size_t>(t) * nh + h) * kHeadDim);
  uint4* d = reinterpret_cast<uint4*>(
      dst + (static_cast<size_t>(t) * total_heads + (h0 + h)) * kHeadDim);
  d[tid] = s[tid];
}

// ---- NVSwitch P2P Symmetric Group across TP ranks ---------------------------

struct Dsv41TpGroup {
  int world = 1;
  int dev_id[K::kMaxTpWorld] = {0, 1, 2, 3};
  K::LamportRankMailbox mbox[K::kMaxTpWorld]{};

  void init(const std::vector<int>& gpus) {
    world = static_cast<int>(gpus.size());
    if (world < 1 || world > K::kMaxTpWorld) {
      throw std::invalid_argument("dsv41 TP requires 1..4 GPUs");
    }
    for (int r = 0; r < world; ++r) dev_id[r] = gpus[r];
    for (int r = 0; r < world; ++r) {
      DSV41_CUDA_CHECK(cudaSetDevice(dev_id[r]));
      for (int q = 0; q < world; ++q) {
        if (q == r) continue;
        int can = 0;
        DSV41_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dev_id[r], dev_id[q]));
        if (!can) {
          throw std::runtime_error("dsv41 NVLink P2P unavailable between GPU " +
                                   std::to_string(dev_id[r]) + " and " +
                                   std::to_string(dev_id[q]));
        }
        cudaError_t e = cudaDeviceEnablePeerAccess(dev_id[q], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
          DSV41_CUDA_CHECK(e);
        }
      }
    }

    const size_t lam_elems = static_cast<size_t>(K::kLamportGens) * world *
                             kLamportCapM * kHidden;
    const size_t arg_slots = 2u * 8u * K::kMaxTpWorld;

    uint16_t* locals[K::kMaxTpWorld]{};
    uint64_t* akeys[K::kMaxTpWorld]{};
    uint32_t* atags[K::kMaxTpWorld]{};

    for (int r = 0; r < world; ++r) {
      DSV41_CUDA_CHECK(cudaSetDevice(dev_id[r]));
      DSV41_CUDA_CHECK(cudaMalloc(&locals[r], lam_elems * sizeof(uint16_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&mbox[r].stage_state, 2 * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&akeys[r], arg_slots * sizeof(uint64_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&atags[r], arg_slots * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&mbox[r].arg_epoch, 8 * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMemset(akeys[r], 0, arg_slots * sizeof(uint64_t)));
      DSV41_CUDA_CHECK(cudaMemset(atags[r], 0, arg_slots * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMemset(mbox[r].arg_epoch, 0, 8 * sizeof(uint32_t)));
    }
    for (int r = 0; r < world; ++r) {
      mbox[r].local = locals[r];
      mbox[r].mcast = nullptr;  // P2P unicast peers[] over NVSwitch
      mbox[r].tp_world = world;
      mbox[r].tp_rank = r;
      mbox[r].capacity_m = kLamportCapM;
      for (int q = 0; q < world; ++q) {
        mbox[r].peers[q] = locals[q];
        mbox[r].arg_keys[q] = akeys[q];
        mbox[r].arg_tags[q] = atags[q];
      }
      DSV41_CUDA_CHECK(cudaSetDevice(dev_id[r]));
      K::launch_dsv41_lamport_init(mbox[r], nullptr);
      DSV41_CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  void destroy() noexcept {
    for (int r = 0; r < world; ++r) {
      cudaSetDevice(dev_id[r]);
      if (mbox[r].local) cudaFree(mbox[r].local);
      if (mbox[r].stage_state) cudaFree(mbox[r].stage_state);
      if (mbox[r].arg_keys[r]) cudaFree(mbox[r].arg_keys[r]);
      if (mbox[r].arg_tags[r]) cudaFree(mbox[r].arg_tags[r]);
      if (mbox[r].arg_epoch) cudaFree(mbox[r].arg_epoch);
      mbox[r] = K::LamportRankMailbox{};
    }
    world = 0;
  }
};

// Snapshot of live KV state (for PrefixCache and visual_shared L1/L2/L3 offload).
struct Dsv41KvSnapshot {
  std::vector<int> token_ids;
  int len = 0;
  int64_t rope_offset = 0;
  bool has_dspark = false;
  bool host_pinned = false;
  size_t total_bytes = 0;
  std::string l3_file;
  bool has_first_tok = false;
  int first_gen_tok = 0;

  // 40 backbone SWA rings [40 * 128]
  K::SwaKvRecord* swa = nullptr;
  // 4 compressed KV caches (slot s has len / ratio(s) records)
  std::array<int, kNumKvSourceSlots> comp_len{};
  std::array<K::CompKvRecord*, kNumKvSourceSlots> comp_kv{};
  std::array<uint8_t*, kNumKvSourceSlots> idx_k_fp8{};
  std::array<float*, kNumKvSourceSlots> idx_k_scale{};
  // Compressor carry states for layers 2, 8, 14 ([3][2 * 512] F32 each)
  float* comp_kv_state = nullptr;
  float* comp_sc_state = nullptr;
  // Optional 3 DSpark SWA rings [3 * 128]
  K::SwaKvRecord* dspark_swa = nullptr;
  // Engram tail tokens (last 4 token IDs + masks before `len`)
  std::vector<int32_t> engram_history_ids;
  std::vector<uint8_t> engram_history_mask;

  Dsv41KvSnapshot() = default;
  ~Dsv41KvSnapshot() { release(); }
  Dsv41KvSnapshot(const Dsv41KvSnapshot&) = delete;
  Dsv41KvSnapshot& operator=(const Dsv41KvSnapshot&) = delete;
  Dsv41KvSnapshot(Dsv41KvSnapshot&& o) noexcept { *this = std::move(o); }
  Dsv41KvSnapshot& operator=(Dsv41KvSnapshot&& o) noexcept {
    if (this != &o) {
      release();
      token_ids = std::move(o.token_ids);
      len = o.len;
      rope_offset = o.rope_offset;
      has_dspark = o.has_dspark;
      host_pinned = o.host_pinned;
      total_bytes = o.total_bytes;
      l3_file = std::move(o.l3_file);
      has_first_tok = o.has_first_tok;
      first_gen_tok = o.first_gen_tok;
      swa = o.swa; o.swa = nullptr;
      comp_len = o.comp_len;
      comp_kv = o.comp_kv; o.comp_kv.fill(nullptr);
      idx_k_fp8 = o.idx_k_fp8; o.idx_k_fp8.fill(nullptr);
      idx_k_scale = o.idx_k_scale; o.idx_k_scale.fill(nullptr);
      comp_kv_state = o.comp_kv_state; o.comp_kv_state = nullptr;
      comp_sc_state = o.comp_sc_state; o.comp_sc_state = nullptr;
      dspark_swa = o.dspark_swa; o.dspark_swa = nullptr;
      engram_history_ids = std::move(o.engram_history_ids);
      engram_history_mask = std::move(o.engram_history_mask);
    }
    return *this;
  }

  void release() noexcept {
    const bool pinned = host_pinned;
    auto cf = [pinned](auto*& p) {
      if (p) {
        if (pinned) cudaFreeHost(p);
        else cudaFree(p);
        p = nullptr;
      }
    };
    cf(swa);
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      cf(comp_kv[s]);
      cf(idx_k_fp8[s]);
      cf(idx_k_scale[s]);
    }
    cf(comp_kv_state);
    cf(comp_sc_state);
    cf(dspark_swa);
    host_pinned = false;
    total_bytes = 0;
  }
};

struct PreparedVision {
  std::vector<int> expanded_ids;
  std::vector<uint8_t> is_image_mask;   // 1 = image span, 0 = text
  std::vector<uint8_t> engram_mask;     // 1 = text (active), 0 = image (DEAD)
  std::vector<int> vision_positions;    // positions in expanded_ids
  int num_vision_tokens = 0;
  double vision_ms = 0.0;
};

struct TpRankContext {
  int rank = 0;
  int world = 1;
  K::LamportRankMailbox mbox{};
  std::shared_ptr<Dsv41EngramEngine> shared_engram;
};

// Two-graph CUDA Graph cache for one fixed batch width M (1 or 6):
//   Seg 0: Embed + L0 (~230 us, overlaps 100% of CPU Engram lookup + H2D DMA!)
//   Seg 1: MONOLITHIC L1..L39 (all 8 devpos compressors + persistent FP8
//          indexers inline!) + LM Head (+ greedy TP4 sample & verify) ->
//          ZERO mid-step eager kernels, ZERO 4-thread launch skew across L1..L39!
struct SegmentedGraphSet {
  static constexpr int kNumSegments = 2;
  bool captured = false;
  bool greedy_tail = false;
  int m = 0;
  cudaGraph_t graphs[kNumSegments]{};
  cudaGraphExec_t execs[kNumSegments]{};

  void destroy() noexcept {
    for (int i = 0; i < kNumSegments; ++i) {
      if (execs[i]) {
        cudaGraphExecDestroy(execs[i]);
        execs[i] = nullptr;
      }
      if (graphs[i]) {
        cudaGraphDestroy(graphs[i]);
        graphs[i] = nullptr;
      }
    }
    captured = false;
    greedy_tail = false;
    m = 0;
  }
  ~SegmentedGraphSet() { destroy(); }
};

}  // namespace

// ---- Per-Rank Engine Implementation -----------------------------------------

struct Engine::Impl {
  std::string model_dir_;
  Dsv41Config cfg_;
  int gpu_ = 0;
  int tp_rank_ = 0;
  int tp_world_ = 1;
  int max_seq_ = 16384;
  // Logical RoPE table length decoupled from physical KV `max_seq_` so rolling
  // `visual_shared` sessions can run 1,000–3,000+ steps (>4M cumulative tokens)
  // with strictly monotonic `cur_pos_ + rope_offset_` while physical KV stays bounded.
  int rope_max_pos_ = 16384;
  bool enable_dspark_ = true;
  bool use_cuda_graph_ = true;

  int n_heads_loc_ = kQHeads;
  int o_groups_loc_ = kOGroups;
  int inter_loc_ = kMoeInter;
  int vocab_start_ = 0;
  int vocab_loc_ = kVocabSize;

  double load_ms_ = 0.0;
  size_t peak_bytes_ = 0;

  cudaStream_t stream_ = nullptr;
  cudaStream_t mhc_stream_ = nullptr;
  cudaStream_t shared_stream_ = nullptr;  // concurrent shared-expert MLP
  cudaStream_t engram_h2d_stream_ = nullptr;
  cudaEvent_t main_to_mhc_ev_ = nullptr;
  cudaEvent_t mhc_to_main_ev_ = nullptr;
  cudaEvent_t shared_fork_ev_ = nullptr;
  cudaEvent_t shared_done_ev_ = nullptr;
  cudaEvent_t engram_ready_ev_[2]{};
  cudaEvent_t step_done_ev_ = nullptr;

  K::LamportRankMailbox mbox_{};
  bool owns_single_mbox_ = false;

  // Weights, Host-RAM Engram, and lazy Vision ViT (rank 0).
  std::unique_ptr<Dsv41RankWeightStore> weights_;
  std::shared_ptr<Dsv41EngramEngine> engram_;
  std::unique_ptr<EngramHashSession> engram_session_;
  std::unique_ptr<Dsv41VisionEncoder> vision_;
  std::vector<int32_t> engram_hist_ids_;
  std::vector<uint8_t> engram_hist_mask_;

  // RoPE tables [max_seq, 64] FP32.
  float* cos_sin_base_ = nullptr;  // theta=10000, no YaRN (L=0,1 & DSpark)
  float* cos_sin_yarn_ = nullptr;  // theta=160000, YaRN factor=16 (L=2..39)

  // Persistent KV caches.
  K::SwaKvRecord* swa_cache_ = nullptr;       // [40 * 1024] collision-free ring
  K::SwaKvRecord* dspark_swa_ = nullptr;      // [3 * 133] (128 ctx + 5 draft)
  std::array<int, kNumKvSourceSlots> comp_cap_{};
  std::array<K::CompKvRecord*, kNumKvSourceSlots> comp_kv_{};
  std::array<K::IndexerKCache, kNumKvSourceSlots> idx_k_cache_{};
  // Compressor carry state for ratio=2 layers (slots 0,1,2 = layers 2,8,14).
  float* comp_kv_state_ = nullptr;       // [3 * 2 * 512]
  float* comp_sc_state_ = nullptr;       // [3 * 2 * 512]

  // Dynamic workspaces (grown monotonically up to max_m_).
  int ws_max_m_ = 0;
  K::DenseSplitKWorkspace dense_ws_{};
  // Small private split-K workspace for shared_mlp on shared_stream_ (must not
  // share dense_ws_.counters/partials with the main-stream GEMMs).
  K::DenseSplitKWorkspace shared_dense_ws_{};
  K::MoeWorkspace moe_ws_{};
  K::MlaWorkspace mla_ws_{};
  K::IndexerWorkspace idx_ws_{};
  K::MhcWorkspace mhc_ws_{};
  K::DsparkScratch dspark_scratch_{};

  // Activation buffers.
  int* d_ids_ = nullptr;
  int64_t* d_positions_ = nullptr;
  int* d_step_start_pos_ = nullptr;
  int64_t* d_step_rope_offset_ = nullptr;
  int* d_swa_slots_ = nullptr;
  int* d_swa_indices_ = nullptr;
  int* d_comp_lens_r2_ = nullptr;
  int* d_comp_lens_r1_ = nullptr;
  uint8_t* d_is_image_mask_ = nullptr;
  uint8_t* d_engram_mask_ = nullptr;

  bf16* d_embed_tmp_ = nullptr;      // [max_m, 5120]
  bf16* d_h_a_ = nullptr;            // [max_m, 4, 5120]
  bf16* d_h_b_ = nullptr;            // [max_m, 4, 5120]
  float* d_pre_mix_ = nullptr;       // [max_m, 4]
  float* d_saved_pre_mix_ = nullptr; // [max_m, 4]
  bf16* d_x_ = nullptr;              // [max_m, 5120]
  bf16* d_qkv_ = nullptr;            // [max_m, 1792]
  bf16* d_qr_ = nullptr;             // [max_m, 1280]
  bf16* d_q_ = nullptr;              // [max_m, n_heads_loc * 512]
  bf16* d_attn_out_ = nullptr;       // [max_m, n_heads_loc * 512]
  bf16* d_q_slice16_ = nullptr;      // [max_m, 16 * 512] (only when n_heads_loc > 16)
  bf16* d_o_slice16_ = nullptr;      // [max_m, 16 * 512] (only when n_heads_loc > 16)
  bf16* d_wo_a_out_ = nullptr;       // [max_m, o_groups_loc * 1024]
  bf16* d_y_tmp_ = nullptr;          // [max_m, 5120]

  // Compressor & Indexer scratch.
  std::array<float*, kNumKvSourceSlots> d_comp_kv_raw_{};  // [max_m, 512]
  std::array<float*, 3> d_comp_sc_raw_{};                  // [max_m, 512]
  bf16* d_comp_latent_ = nullptr;                          // [max_m, 512]
  bf16* d_idx_k_raw_ = nullptr;                            // [max_m, 128]
  bf16* d_idx_q_bf16_ = nullptr;                           // [max_m, 4096]
  uint8_t* d_idx_q_fp8_ = nullptr;                         // [max_m, 4096]
  float* d_idx_q_scale_ = nullptr;                         // [max_m, 32]
  float* d_idx_weights_ = nullptr;                         // [max_m, 32]

  // Async Host-RAM Engram staging (2 layers x pinned host + device).
  int engram_stage_cap_m_ = 0;
  uint16_t* h_engram_pinned_[2]{};   // [cap_m, 6144] pinned host
  bf16* d_engram_staged_[2]{};       // [cap_m, 6144] device
  bf16* d_engram_kv_ = nullptr;      // [cap_m, 25600] device
  std::vector<int64_t> h_engram_hashes_;

  // Prefill-only ping-pong host banks [2 banks][2 engram layers] + events that
  // guard host-bank reuse (H2D done) and device-staging reuse (GPU consumed).
  int pf_bank_cap_ = 0;
  uint16_t* h_pf_bank_[2][2]{};
  cudaEvent_t pf_bank_done_ev_[2]{};
  cudaEvent_t pf_gpu_done_ev_ = nullptr;

  // LM Head & DSpark buffers.
  float* d_logits_shard_ = nullptr;  // [kDsparkVerifyWidth, vocab_loc]
  int* d_sampled_tokens_ = nullptr;  // [kDsparkVerifyWidth]
  bf16* d_main_hidden_ = nullptr;    // [max_m, 15360] (target layers 37,38,39)
  bf16* d_main_x_ = nullptr;         // [max_m, 5120]
  int* d_dspark_anchor_ = nullptr;   // [1]
  int* d_dspark_ids_ = nullptr;      // [kDsparkBlockSize]
  int64_t* d_dspark_pos_ = nullptr;  // [kDsparkBlockSize]
  int* d_dspark_swa_slots_ = nullptr;// [kDsparkBlockSize]
  int* d_dspark_swa_idx_ = nullptr;  // [kDsparkBlockSize * 133]
  int* d_draft_tokens_ = nullptr;    // [kDsparkVerifyWidth] ([anchor, d1..d5])
  bf16* d_dspark_prenorm_ = nullptr; // [kDsparkBlockSize, 5120]
  bf16* d_dspark_norm_ = nullptr;    // [kDsparkBlockSize, 5120]
  float* d_dspark_conf_ = nullptr;   // [kDsparkBlockSize]
  int* d_accepted_out_ = nullptr;    // [kDsparkVerifyWidth]
  int* d_num_accepted_ = nullptr;    // [1]

  // Vision scatter device staging.
  int vision_buf_cap_ = 0;
  bf16* vision_embeds_dev_ = nullptr;
  int* vision_pos_dev_ = nullptr;

  // Compaction scratch buffers (for visual_shared).
  int compact_cap_ = 0;
  int* d_keep_cols_ = nullptr;
  K::CompKvRecord* d_compact_comp_tmp_ = nullptr;
  uint8_t* d_compact_idx_fp8_tmp_ = nullptr;
  float* d_compact_idx_sc_tmp_ = nullptr;
  K::SwaKvRecord* d_compact_swa_tmp_ = nullptr;  // [40 * 128]
  // Lightweight device rollback buffers for bit-exact external-abort recovery
  // on committed streaming visual sessions (even when sess.snapshot.len == 0).
  K::SwaKvRecord* d_rollback_swa_ = nullptr;         // [40 * 1024]
  K::SwaKvRecord* d_rollback_dspark_swa_ = nullptr;  // [3 * 133]
  float* d_rollback_comp_kv_state_ = nullptr;        // [3 * 2 * 512]
  float* d_rollback_comp_sc_state_ = nullptr;        // [3 * 2 * 512]

  // Pinned host readbacks.
  int* h_pinned_out_ = nullptr;      // [16] (argmax / accepted tokens + count)
  int* h_pinned_draft_ = nullptr;    // [8]  ([anchor, d1..d5] for CPU Engram)

  // Static segmented CUDA graphs for decode M=1, verify M=6, DSpark draft, and
  // per-commit-len (1..6) DSpark context injection.
  SegmentedGraphSet graph_m1_;
  SegmentedGraphSet graph_m6_;
  cudaGraph_t dspark_graph_ = nullptr;
  cudaGraphExec_t dspark_graph_exec_ = nullptr;
  bool dspark_graph_greedy_ = false;
  cudaGraph_t dspark_inject_graphs_[kDsparkVerifyWidth]{};
  cudaGraphExec_t dspark_inject_execs_[kDsparkVerifyWidth]{};

  void destroy_dspark_inject_graphs() noexcept {
    for (int i = 0; i < kDsparkVerifyWidth; ++i) {
      if (dspark_inject_execs_[i]) {
        cudaGraphExecDestroy(dspark_inject_execs_[i]);
        dspark_inject_execs_[i] = nullptr;
      }
      if (dspark_inject_graphs_[i]) {
        cudaGraphDestroy(dspark_inject_graphs_[i]);
        dspark_inject_graphs_[i] = nullptr;
      }
    }
  }

  int cur_pos_ = 0;
  // Strictly monotonic non-negative EVEN RoPE offset accumulated across
  // `visual_shared` KV compactions so every compacted/newly-ingested frame
  // retains strictly causal, non-colliding logical RoPE positions
  // (`rope_pos = cur_pos_ + rope_offset_`) across all 40 layers, all 8 sparse
  // indexers, and all 3 DSpark layers!
  int64_t rope_offset_ = 0;
  int64_t rollback_rope_offset_ = 0;

  // Cross-request PrefixCache + PR #1 visual_shared streaming sessions.
  std::vector<Dsv41KvSnapshot> prefix_cache_;

  struct StreamVisualSession {
    Engine::StreamVisualMemoryConfig cfg;
    Engine::StreamVisualMemoryStats stats;
    std::unique_ptr<kv_cache::VisualSharedKvController> ctrl;
    Dsv41KvSnapshot snapshot;
    int live_len = 0;
    int64_t live_rope_offset = 0;
    bool track_dspark = false;
  };
  std::unordered_map<std::string, StreamVisualSession> visual_sessions_;
  std::string live_visual_session_id_;

  // Thread-safe lock-free/coalescing live frame mailbox (matches inkling2).
  struct PendingLiveVisualFrame {
    std::string session_id;
    std::vector<int> frame_token_ids;
    ImageInput image;
    uint64_t seq = 0;
  };
  mutable std::mutex live_frame_mu_;
  std::atomic<bool> has_live_frame_{false};
  std::atomic<uint64_t> live_frame_seq_{0};
  std::unordered_map<std::string, PendingLiveVisualFrame> pending_live_frames_;

  Impl(const std::string& model_dir, int gpu, int max_seq, bool enable_dspark,
       bool use_cuda_graph, const TpRankContext& tp_ctx,
       std::unique_ptr<Dsv41RankWeightStore> preloaded_weights = nullptr)
      : model_dir_(model_dir),
        gpu_(gpu),
        tp_rank_(tp_ctx.rank),
        tp_world_(tp_ctx.world),
        max_seq_(std::max(256, max_seq)),
        rope_max_pos_(max_seq >= 131072 ? std::max(max_seq, 4 * 1024 * 1024)
                                        : std::max(256, max_seq)),
        enable_dspark_(enable_dspark),
        use_cuda_graph_(use_cuda_graph),
        mbox_(tp_ctx.mbox),
        engram_(tp_ctx.shared_engram) {
    const auto t0 = std::chrono::steady_clock::now();
    DSV41_CUDA_CHECK(cudaSetDevice(gpu_));
    cfg_ = Dsv41Config::from_model_dir(model_dir_);

    if (kQHeads % tp_world_ != 0 || kOGroups % tp_world_ != 0 ||
        kMoeInter % tp_world_ != 0) {
      throw std::invalid_argument("dsv41: tp_world must divide 64, 8, and 2304");
    }
    n_heads_loc_ = cfg_.text_config.num_attention_heads / tp_world_;
    o_groups_loc_ = cfg_.text_config.o_groups / tp_world_;
    inter_loc_ = cfg_.text_config.moe_intermediate_size / tp_world_;

    DSV41_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    DSV41_CUDA_CHECK(
        cudaStreamCreateWithFlags(&mhc_stream_, cudaStreamNonBlocking));
    DSV41_CUDA_CHECK(
        cudaStreamCreateWithFlags(&shared_stream_, cudaStreamNonBlocking));
    DSV41_CUDA_CHECK(
        cudaStreamCreateWithFlags(&engram_h2d_stream_, cudaStreamNonBlocking));
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&main_to_mhc_ev_, cudaEventDisableTiming));
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&mhc_to_main_ev_, cudaEventDisableTiming));
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&shared_fork_ev_, cudaEventDisableTiming));
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&shared_done_ev_, cudaEventDisableTiming));
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&pf_gpu_done_ev_, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      DSV41_CUDA_CHECK(
          cudaEventCreateWithFlags(&engram_ready_ev_[i], cudaEventDisableTiming));
      DSV41_CUDA_CHECK(
          cudaEventCreateWithFlags(&pf_bank_done_ev_[i], cudaEventDisableTiming));
    }
    DSV41_CUDA_CHECK(
        cudaEventCreateWithFlags(&step_done_ev_, cudaEventDisableTiming));

    // Single-GPU fallback mailbox for TP=1 argmax/sampling helpers.
    if (tp_world_ == 1 && mbox_.local == nullptr) {
      owns_single_mbox_ = true;
      mbox_.tp_world = 1;
      mbox_.tp_rank = 0;
      mbox_.capacity_m = kLamportCapM;
      const size_t lam_elems =
          static_cast<size_t>(K::kLamportGens) * kLamportCapM * kHidden;
      DSV41_CUDA_CHECK(cudaMalloc(&mbox_.local, lam_elems * sizeof(uint16_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&mbox_.stage_state, 2 * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMalloc(&mbox_.arg_epoch, 8 * sizeof(uint32_t)));
      DSV41_CUDA_CHECK(cudaMemset(mbox_.arg_epoch, 0, 8 * sizeof(uint32_t)));
      mbox_.peers[0] = mbox_.local;
      K::launch_dsv41_lamport_init(mbox_, stream_);
    }

    // Load per-rank weights (either preloaded in parallel or loaded directly).
    if (preloaded_weights) {
      weights_ = std::move(preloaded_weights);
    } else {
      Dsv41Safetensors st(model_dir_);
      Dsv41WeightLoadOptions wopts;
      wopts.device_id = gpu_;
      wopts.tp_rank = tp_rank_;
      wopts.tp_size = tp_world_;
      wopts.load_global = true;
      wopts.load_dspark = enable_dspark_;
      wopts.replicate_engram_wkv = true;
      wopts.run_tc_repack = true;
      weights_ = load_dsv41_rank_weights(cfg_, st, wopts);
    }
    vocab_start_ = weights_->global.vocab_start;
    vocab_loc_ = weights_->global.vocab_loc;

    // Host-RAM Engram engine (shared across all TP ranks -> 0 extra RAM!).
    if (!engram_ && !cfg_.text_config.engram_layer_ids.empty()) {
      EngramOptions eopts;
      eopts.madvise_random = true;
      eopts.madvise_hugepage = true;
      eopts.mlock_tables = env_flag("UMM_DSV41_ENGRAM_MLOCK", true);
      eopts.load_tables = env_flag("UMM_DSV41_ENGRAM_LOAD", true);
      engram_ = std::make_shared<Dsv41EngramEngine>(cfg_, model_dir_, eopts);
    }
    if (engram_) {
      engram_session_ = std::make_unique<EngramHashSession>(
          engram_->create_session(max_seq_ + 64));
    }

    allocate_static_caches();
    ensure_workspace(std::min(max_seq_, kMaxPrefillChunk));
    ensure_engram_staging(kMaxPrefillChunk);

    // Eager-load 32-layer Vision ViT + 2-layer Aligner (~1.1 GB VRAM, ~0.5 s)
    // so status reports `vision_loaded: true` immediately and first-frame Sky
    // visual turns incur zero cold-load spike. When Full-TP Vision is active
    // (tp_world_ > 1 && UMM_DSV41_TP_VISION=1), FullTpCluster loads all sharded
    // TP vision ranks in parallel and links their NVLink P2P buffers instead.
    if (tp_rank_ == 0 && cfg_.vision_config.enabled() &&
        env_flag("UMM_DSV41_LOAD_VISION", true) &&
        (tp_world_ <= 1 || !env_flag("UMM_DSV41_TP_VISION", true))) {
      try {
        ensure_vision_loaded();
      } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "dsv41: eager vision load skipped (%s); will lazy-load on first image\n",
                     e.what());
      }
    }

    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    load_ms_ = ms_since(t0);

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      peak_bytes_ = total_b - free_b;
    } else {
      peak_bytes_ = weights_->total_vram_bytes;
    }
  }

  ~Impl() {
    cudaSetDevice(gpu_);
    if (stream_) cudaStreamSynchronize(stream_);
    if (mhc_stream_) cudaStreamSynchronize(mhc_stream_);
    if (shared_stream_) cudaStreamSynchronize(shared_stream_);
    if (engram_h2d_stream_) cudaStreamSynchronize(engram_h2d_stream_);

    graph_m1_.destroy();
    graph_m6_.destroy();
    if (dspark_graph_exec_) cudaGraphExecDestroy(dspark_graph_exec_);
    if (dspark_graph_) cudaGraphDestroy(dspark_graph_);
    destroy_dspark_inject_graphs();

    prefix_cache_.clear();
    visual_sessions_.clear();

    free_workspace();
    free_static_caches();

    if (owns_single_mbox_) {
      if (mbox_.local) cudaFree(mbox_.local);
      if (mbox_.stage_state) cudaFree(mbox_.stage_state);
      if (mbox_.arg_epoch) cudaFree(mbox_.arg_epoch);
    }
    if (step_done_ev_) cudaEventDestroy(step_done_ev_);
    for (int i = 0; i < 2; ++i) {
      if (engram_ready_ev_[i]) cudaEventDestroy(engram_ready_ev_[i]);
      if (pf_bank_done_ev_[i]) cudaEventDestroy(pf_bank_done_ev_[i]);
    }
    if (pf_gpu_done_ev_) cudaEventDestroy(pf_gpu_done_ev_);
    if (shared_fork_ev_) cudaEventDestroy(shared_fork_ev_);
    if (shared_done_ev_) cudaEventDestroy(shared_done_ev_);
    if (mhc_to_main_ev_) cudaEventDestroy(mhc_to_main_ev_);
    if (main_to_mhc_ev_) cudaEventDestroy(main_to_mhc_ev_);
    if (engram_h2d_stream_) cudaStreamDestroy(engram_h2d_stream_);
    if (shared_stream_) cudaStreamDestroy(shared_stream_);
    if (mhc_stream_) cudaStreamDestroy(mhc_stream_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  void allocate_static_caches() {
    // Base RoPE (theta=10000, no YaRN) and YaRN RoPE (theta=160000, factor=16).
    const size_t rope_bytes =
        static_cast<size_t>(rope_max_pos_ + 64) * kRopeDim * sizeof(float);
    DSV41_CUDA_CHECK(cudaMalloc(&cos_sin_base_, rope_bytes));
    DSV41_CUDA_CHECK(cudaMalloc(&cos_sin_yarn_, rope_bytes));
    K::launch_dsv41_build_rope_table(
        cos_sin_base_, rope_max_pos_ + 64, kRopeDim,
        static_cast<float>(cfg_.text_config.rope_theta), 0, 1.0f, 32.0f, 1.0f,
        stream_);
    K::launch_dsv41_build_rope_table(
        cos_sin_yarn_, rope_max_pos_ + 64, kRopeDim,
        static_cast<float>(cfg_.text_config.compress_rope_theta),
        cfg_.text_config.rope_scaling.original_max_position_embeddings,
        static_cast<float>(cfg_.text_config.rope_scaling.factor),
        static_cast<float>(cfg_.text_config.rope_scaling.beta_fast),
        static_cast<float>(cfg_.text_config.rope_scaling.beta_slow), stream_);

    // SWA rings: 40 backbone layers x 1024 slots (collision-free across M=6 verify
    // & 512-token prefill) + 3 DSpark layers x 133 slots (128 ctx + 5 draft).
    DSV41_CUDA_CHECK(
        cudaMalloc(&swa_cache_, static_cast<size_t>(kLayers) * kSwaRingSlots *
                                    sizeof(K::SwaKvRecord)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&dspark_swa_, static_cast<size_t>(kDsparkLayers) *
                                     kDsparkSwaSlots * sizeof(K::SwaKvRecord)));

    // 4 Compressed KV caches + 4 Indexer K caches (layers 2, 8, 14, 20).
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      const int ratio = (s < 3) ? 2 : 1;
      comp_cap_[s] = align_up((max_seq_ + 64) / ratio + 16, 64);
      DSV41_CUDA_CHECK(cudaMalloc(
          &comp_kv_[s], static_cast<size_t>(comp_cap_[s]) * sizeof(K::CompKvRecord)));
      idx_k_cache_[s].max_comp_len = comp_cap_[s];
      DSV41_CUDA_CHECK(cudaMalloc(
          &idx_k_cache_[s].k_fp8, static_cast<size_t>(comp_cap_[s]) * kIndexHeadDim));
      DSV41_CUDA_CHECK(cudaMalloc(
          &idx_k_cache_[s].k_scale, static_cast<size_t>(comp_cap_[s]) * sizeof(float)));
    }

    // Ratio=2 compressor carry state (layers 2, 8, 14).
    const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
    DSV41_CUDA_CHECK(cudaMalloc(&comp_kv_state_, st_bytes));
    DSV41_CUDA_CHECK(cudaMalloc(&comp_sc_state_, st_bytes));

    // Fixed-size LM head + DSpark scratch.
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_logits_shard_, static_cast<size_t>(kDsparkVerifyWidth) * vocab_loc_ * sizeof(float)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_sampled_tokens_, kDsparkVerifyWidth * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_dspark_anchor_, sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_dspark_ids_, kDsparkBlockSize * sizeof(int)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_dspark_pos_, kDsparkBlockSize * sizeof(int64_t)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_dspark_swa_slots_, kDsparkBlockSize * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_dspark_swa_idx_, kDsparkBlockSize * kDsparkSwaSlots * sizeof(int)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_draft_tokens_, kDsparkVerifyWidth * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_dspark_prenorm_, static_cast<size_t>(kDsparkBlockSize) * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_dspark_norm_, static_cast<size_t>(kDsparkBlockSize) * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_dspark_conf_, kDsparkBlockSize * sizeof(float)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_accepted_out_, kDsparkVerifyWidth * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_num_accepted_, sizeof(int)));

    DSV41_CUDA_CHECK(cudaMalloc(&dspark_scratch_.part_keys, 256 * sizeof(uint64_t)));
    DSV41_CUDA_CHECK(cudaMalloc(&dspark_scratch_.counter, 8 * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMemset(dspark_scratch_.counter, 0, 8 * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &dspark_scratch_.markov_embeds,
        static_cast<size_t>(kDsparkBlockSize) * kDsparkMarkovRank * sizeof(bf16)));

    DSV41_CUDA_CHECK(cudaMallocHost(&h_pinned_out_, 16 * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMallocHost(&h_pinned_draft_, 8 * sizeof(int)));
    reset_cache();
  }

  void free_static_caches() noexcept {
    auto cf = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    cf(cos_sin_base_);
    cf(cos_sin_yarn_);
    cf(swa_cache_);
    cf(dspark_swa_);
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      cf(comp_kv_[s]);
      cf(idx_k_cache_[s].k_fp8);
      cf(idx_k_cache_[s].k_scale);
    }
    cf(comp_kv_state_);
    cf(comp_sc_state_);
    cf(d_logits_shard_);
    cf(d_sampled_tokens_);
    cf(d_dspark_anchor_);
    cf(d_dspark_ids_);
    cf(d_dspark_pos_);
    cf(d_dspark_swa_slots_);
    cf(d_dspark_swa_idx_);
    cf(d_draft_tokens_);
    cf(d_dspark_prenorm_);
    cf(d_dspark_norm_);
    cf(d_dspark_conf_);
    cf(d_accepted_out_);
    cf(d_num_accepted_);
    cf(dspark_scratch_.part_keys);
    cf(dspark_scratch_.counter);
    cf(dspark_scratch_.markov_embeds);
    cf(vision_embeds_dev_);
    cf(vision_pos_dev_);
    cf(d_keep_cols_);
    cf(d_compact_comp_tmp_);
    cf(d_compact_idx_fp8_tmp_);
    cf(d_compact_idx_sc_tmp_);
    cf(d_compact_swa_tmp_);
    cf(d_rollback_swa_);
    cf(d_rollback_dspark_swa_);
    cf(d_rollback_comp_kv_state_);
    cf(d_rollback_comp_sc_state_);
    for (int i = 0; i < 2; ++i) {
      if (h_engram_pinned_[i]) {
        cudaFreeHost(h_engram_pinned_[i]);
        h_engram_pinned_[i] = nullptr;
      }
      cf(d_engram_staged_[i]);
    }
    for (int b = 0; b < 2; ++b) {
      for (int s = 0; s < 2; ++s) {
        if (h_pf_bank_[b][s]) {
          cudaFreeHost(h_pf_bank_[b][s]);
          h_pf_bank_[b][s] = nullptr;
        }
      }
    }
    pf_bank_cap_ = 0;
    cf(d_engram_kv_);
    if (h_pinned_out_) { cudaFreeHost(h_pinned_out_); h_pinned_out_ = nullptr; }
    if (h_pinned_draft_) { cudaFreeHost(h_pinned_draft_); h_pinned_draft_ = nullptr; }
  }

  void ensure_engram_staging(int need_m) {
    if (need_m <= engram_stage_cap_m_) return;
    const int cap = std::max(need_m, 64);
    for (int i = 0; i < 2; ++i) {
      if (h_engram_pinned_[i]) cudaFreeHost(h_engram_pinned_[i]);
      if (d_engram_staged_[i]) cudaFree(d_engram_staged_[i]);
      DSV41_CUDA_CHECK(cudaHostAlloc(
          &h_engram_pinned_[i],
          static_cast<size_t>(cap) * kEngramEmbedDim * sizeof(uint16_t),
          cudaHostAllocPortable));
      DSV41_CUDA_CHECK(cudaMalloc(
          &d_engram_staged_[i],
          static_cast<size_t>(cap) * kEngramEmbedDim * sizeof(bf16)));
    }
    if (d_engram_kv_) cudaFree(d_engram_kv_);
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_engram_kv_, static_cast<size_t>(cap) * (kHcMult + 1) * kHidden * sizeof(bf16)));
    engram_stage_cap_m_ = cap;
  }

  // Two ping-pong pinned host banks for background prefill Engram lookup.
  void ensure_pf_banks(int need_m) {
    if (need_m <= pf_bank_cap_) return;
    const int cap = std::max(need_m, kMaxPrefillChunk);
    for (int b = 0; b < 2; ++b) {
      for (int s = 0; s < 2; ++s) {
        if (h_pf_bank_[b][s]) cudaFreeHost(h_pf_bank_[b][s]);
        DSV41_CUDA_CHECK(cudaHostAlloc(
            &h_pf_bank_[b][s],
            static_cast<size_t>(cap) * kEngramEmbedDim * sizeof(uint16_t),
            cudaHostAllocPortable));
      }
    }
    pf_bank_cap_ = cap;
  }

  void free_workspace() noexcept {
    auto cf = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    cf(dense_ws_.part);
    cf(dense_ws_.counters);
    cf(shared_dense_ws_.part);
    cf(shared_dense_ws_.counters);
    cf(moe_ws_.router_logits);
    cf(moe_ws_.topk_ids);
    cf(moe_ws_.topk_weights);
    cf(moe_ws_.part13);
    cf(moe_ws_.h_inter);
    cf(moe_ws_.y_exp);
    cf(moe_ws_.counters);
    cf(moe_ws_.shared_inter);
    cf(moe_ws_.shared_out);
    cf(moe_ws_.expert_counts);
    cf(moe_ws_.expert_offsets);
    cf(moe_ws_.token_map);
    cf(moe_ws_.weight_slot);
    cf(moe_ws_.prefill_x);
    cf(moe_ws_.prefill_h);
    cf(moe_ws_.prefill_y);
    cf(mla_ws_.work_o);
    cf(mla_ws_.work_ml);
    cf(idx_ws_.logits);
    cf(idx_ws_.block_max);
    cf(idx_ws_.masked_logits);
    cf(idx_ws_.cand_blocks);
    cf(idx_ws_.cand_bits);
    cf(idx_ws_.topk_indices);
    cf(mhc_ws_.mix_part);
    cf(mhc_ws_.sqr_part);
    cf(mhc_ws_.pre);
    cf(mhc_ws_.post);
    cf(mhc_ws_.comb);
    cf(d_ids_);
    cf(d_positions_);
    cf(d_step_start_pos_);
    cf(d_step_rope_offset_);
    cf(d_swa_slots_);
    cf(d_swa_indices_);
    cf(d_comp_lens_r2_);
    cf(d_comp_lens_r1_);
    cf(d_is_image_mask_);
    cf(d_engram_mask_);
    cf(d_embed_tmp_);
    cf(d_h_a_);
    cf(d_h_b_);
    cf(d_pre_mix_);
    cf(d_saved_pre_mix_);
    cf(d_x_);
    cf(d_qkv_);
    cf(d_qr_);
    cf(d_q_);
    cf(d_attn_out_);
    cf(d_q_slice16_);
    cf(d_o_slice16_);
    cf(d_wo_a_out_);
    cf(d_y_tmp_);
    for (int s = 0; s < kNumKvSourceSlots; ++s) cf(d_comp_kv_raw_[s]);
    for (int s = 0; s < 3; ++s) cf(d_comp_sc_raw_[s]);
    cf(d_comp_latent_);
    cf(d_idx_k_raw_);
    cf(d_idx_q_bf16_);
    cf(d_idx_q_fp8_);
    cf(d_idx_q_scale_);
    cf(d_idx_weights_);
    cf(d_main_hidden_);
    cf(d_main_x_);
    ws_max_m_ = 0;
  }

  void ensure_workspace(int need_m) {
    const int req_m = std::max(need_m, K::kDecodeMaxM);
    if (req_m <= ws_max_m_) return;

    // Invalidate captured graphs if workspace addresses change.
    graph_m1_.destroy();
    graph_m6_.destroy();
    if (dspark_graph_exec_) {
      cudaGraphExecDestroy(dspark_graph_exec_);
      dspark_graph_exec_ = nullptr;
    }
    if (dspark_graph_) {
      cudaGraphDestroy(dspark_graph_);
      dspark_graph_ = nullptr;
    }
    dspark_graph_greedy_ = false;
    destroy_dspark_inject_graphs();
    free_workspace();

    ws_max_m_ = req_m;
    const size_t M = static_cast<size_t>(ws_max_m_);

    // Dense Split-K workspace (max_n = 25600 for engram_wkv -> 400 64-col tiles).
    dense_ws_.max_tiles = 512;
    dense_ws_.max_sk = 16;
    DSV41_CUDA_CHECK(cudaMalloc(
        &dense_ws_.part,
        static_cast<size_t>(dense_ws_.max_tiles) * dense_ws_.max_sk * 8 * 64 * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&dense_ws_.counters,
                                static_cast<size_t>(dense_ws_.max_tiles) * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMemset(dense_ws_.counters, 0,
                                static_cast<size_t>(dense_ws_.max_tiles) * sizeof(int)));

    // MoE workspace (decode M<=8 expert-union + prefill grouped buffers).
    moe_ws_.max_m = ws_max_m_;
    moe_ws_.max_union = 48;
    moe_ws_.inter_loc = inter_loc_;
    const int rb13 = (inter_loc_ / 64) * 2;
    const int rb2 = kHidden / 64;
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.router_logits, M * kExperts * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.topk_ids, M * kTopK * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.topk_weights, M * kTopK * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &moe_ws_.part13,
        static_cast<size_t>(moe_ws_.max_union) * rb13 * 16 * 8 * 128 * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &moe_ws_.h_inter, static_cast<size_t>(moe_ws_.max_union) * 8 * inter_loc_ * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &moe_ws_.y_exp, static_cast<size_t>(moe_ws_.max_union) * 8 * kHidden * sizeof(bf16)));
    const size_t moe_cnt = static_cast<size_t>(moe_ws_.max_union) * rb13 + rb2;
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.counters, moe_cnt * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMemset(moe_ws_.counters, 0, moe_cnt * sizeof(int)));
    // Generic m>8 shared_mlp lays gate_up [m,2I] then act [m,I] contiguously
    // (act offset m*2I), so reserve 3*I rows; the m<=8 kernel uses only 2I.
    DSV41_CUDA_CHECK(
        cudaMalloc(&moe_ws_.shared_inter, M * 3 * inter_loc_ * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.shared_out, M * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.expert_counts, kExperts * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.expert_offsets, (kExperts + 1) * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.token_map, M * kTopK * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.weight_slot, M * kTopK * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.prefill_x, M * kTopK * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.prefill_h, M * kTopK * inter_loc_ * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&moe_ws_.prefill_y, M * kTopK * kHidden * sizeof(bf16)));

    // Sparse MLA workspace.
    mla_ws_.max_m = ws_max_m_;
    mla_ws_.max_splits = 16;
    DSV41_CUDA_CHECK(cudaMalloc(
        &mla_ws_.work_o, M * mla_ws_.max_splits * 16 * kHeadDim * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &mla_ws_.work_ml, M * mla_ws_.max_splits * 16 * 2 * sizeof(float)));

    // Indexer workspace (stride = comp_cap_[3], max for ratio=1 layer 20).
    // At max_seq=1M the logits row is ~1 MiB; materializing M=512 rows would
    // cost 2.0 GiB. Only kPrefillIdxBatch=64 rows are resident; eager prefill
    // micro-batches the indexer in 64-row chunks (see run_indexer_batch).
    // cand_blocks/cand_bits stay full-M: the L=20 candidate bitmap is consumed
    // by the masked logits at L=24/28/32/36 across the layer loop.
    idx_ws_.max_m = ws_max_m_;
    idx_ws_.logits_stride = align_up(comp_cap_[3], 64);
    idx_ws_.block_max_stride = align_up((idx_ws_.logits_stride + 7) / 8, 8);
    idx_ws_.cand_bits_stride = (idx_ws_.logits_stride + 255) / 256;
    const int idx_rows = std::max(kPrefillIdxBatch, K::kDecodeMaxM);
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.logits,
        static_cast<size_t>(idx_rows) * idx_ws_.logits_stride * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.block_max,
        static_cast<size_t>(idx_rows) * idx_ws_.block_max_stride * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.masked_logits,
        static_cast<size_t>(idx_rows) * (kCandTopKBlocks * K::kCandBlockSize) *
            sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.cand_blocks, M * kCandTopKBlocks * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.cand_bits, M * idx_ws_.cand_bits_stride * sizeof(uint32_t)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &idx_ws_.topk_indices, M * kIndexTopK * sizeof(int)));

    // Dedicated small split-K workspace for shared_mlp on shared_stream_.
    // Largest shared GEMM N is kHidden=5120 -> 80 64-col tiles (TP1/TP4).
    shared_dense_ws_.max_tiles = 128;
    shared_dense_ws_.max_sk = 16;
    DSV41_CUDA_CHECK(cudaMalloc(
        &shared_dense_ws_.part,
        static_cast<size_t>(shared_dense_ws_.max_tiles) *
            shared_dense_ws_.max_sk * 8 * 64 * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&shared_dense_ws_.counters,
                                static_cast<size_t>(shared_dense_ws_.max_tiles) *
                                    sizeof(int)));
    DSV41_CUDA_CHECK(cudaMemset(
        shared_dense_ws_.counters, 0,
        static_cast<size_t>(shared_dense_ws_.max_tiles) * sizeof(int)));

    // mHC workspace.
    mhc_ws_.max_m = ws_max_m_;
    mhc_ws_.max_splits = 32;
    DSV41_CUDA_CHECK(cudaMalloc(
        &mhc_ws_.mix_part, static_cast<size_t>(mhc_ws_.max_splits) * M * kHcMixOut * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &mhc_ws_.sqr_part, static_cast<size_t>(mhc_ws_.max_splits) * M * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&mhc_ws_.pre, M * kHcMult * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&mhc_ws_.post, M * kHcMult * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&mhc_ws_.comb, M * kHcMult * kHcMult * sizeof(float)));

    // Step metadata & activations.
    DSV41_CUDA_CHECK(cudaMalloc(&d_ids_, M * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_positions_, M * sizeof(int64_t)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_step_start_pos_, sizeof(int)));
    DSV41_CUDA_CHECK(cudaMemset(d_step_start_pos_, 0, sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_step_rope_offset_, sizeof(int64_t)));
    DSV41_CUDA_CHECK(cudaMemset(d_step_rope_offset_, 0, sizeof(int64_t)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_swa_slots_, M * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_swa_indices_, M * kSwaWindow * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_comp_lens_r2_, M * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_comp_lens_r1_, M * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_is_image_mask_, M * sizeof(uint8_t)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_engram_mask_, M * sizeof(uint8_t)));

    DSV41_CUDA_CHECK(cudaMalloc(&d_embed_tmp_, M * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_h_a_, M * kHcMult * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_h_b_, M * kHcMult * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_pre_mix_, M * kHcMult * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_saved_pre_mix_, M * kHcMult * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_x_, M * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_qkv_, M * (kQLoraRank + kHeadDim) * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_qr_, M * kQLoraRank * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_q_, M * n_heads_loc_ * kHeadDim * sizeof(bf16)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_attn_out_, M * n_heads_loc_ * kHeadDim * sizeof(bf16)));
    if (n_heads_loc_ > 16) {
      DSV41_CUDA_CHECK(
          cudaMalloc(&d_q_slice16_, M * 16 * kHeadDim * sizeof(bf16)));
      DSV41_CUDA_CHECK(
          cudaMalloc(&d_o_slice16_, M * 16 * kHeadDim * sizeof(bf16)));
    }
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_wo_a_out_, M * o_groups_loc_ * kOLoraRank * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_y_tmp_, M * kHidden * sizeof(bf16)));

    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      DSV41_CUDA_CHECK(cudaMalloc(&d_comp_kv_raw_[s], M * kHeadDim * sizeof(float)));
    }
    for (int s = 0; s < 3; ++s) {
      DSV41_CUDA_CHECK(cudaMalloc(&d_comp_sc_raw_[s], M * kHeadDim * sizeof(float)));
    }
    DSV41_CUDA_CHECK(cudaMalloc(&d_comp_latent_, M * kHeadDim * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMemset(d_comp_latent_, 0, M * kHeadDim * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_idx_k_raw_, M * kIndexHeadDim * sizeof(bf16)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_idx_q_bf16_, M * kIndexHeads * kIndexHeadDim * sizeof(bf16)));
    DSV41_CUDA_CHECK(
        cudaMalloc(&d_idx_q_fp8_, M * kIndexHeads * kIndexHeadDim * sizeof(uint8_t)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_idx_q_scale_, M * kIndexHeads * sizeof(float)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_idx_weights_, M * kIndexHeads * sizeof(float)));

    DSV41_CUDA_CHECK(cudaMalloc(&d_main_hidden_, M * 3 * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&d_main_x_, M * kHidden * sizeof(bf16)));
  }

  void ensure_vision_buf(int n_vis) {
    if (n_vis <= vision_buf_cap_) return;
    if (vision_embeds_dev_) cudaFree(vision_embeds_dev_);
    if (vision_pos_dev_) cudaFree(vision_pos_dev_);
    const int cap = std::max(n_vis, 1024);
    DSV41_CUDA_CHECK(cudaMalloc(
        &vision_embeds_dev_, static_cast<size_t>(cap) * kHidden * sizeof(bf16)));
    DSV41_CUDA_CHECK(cudaMalloc(&vision_pos_dev_, static_cast<size_t>(cap) * sizeof(int)));
    vision_buf_cap_ = cap;
  }

  void ensure_compact_scratch(int keep_count) {
    if (keep_count <= compact_cap_) return;
    if (d_keep_cols_) cudaFree(d_keep_cols_);
    if (d_compact_comp_tmp_) cudaFree(d_compact_comp_tmp_);
    if (d_compact_idx_fp8_tmp_) cudaFree(d_compact_idx_fp8_tmp_);
    if (d_compact_idx_sc_tmp_) cudaFree(d_compact_idx_sc_tmp_);
    if (!d_compact_swa_tmp_) {
      DSV41_CUDA_CHECK(cudaMalloc(
          &d_compact_swa_tmp_,
          static_cast<size_t>(kLayers) * kSwaWindow * sizeof(K::SwaKvRecord)));
    }
    const int cap = std::max(keep_count, 2048);
    DSV41_CUDA_CHECK(cudaMalloc(&d_keep_cols_, static_cast<size_t>(cap) * sizeof(int)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_compact_comp_tmp_, static_cast<size_t>(cap) * sizeof(K::CompKvRecord)));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_compact_idx_fp8_tmp_, static_cast<size_t>(cap) * kIndexHeadDim));
    DSV41_CUDA_CHECK(cudaMalloc(
        &d_compact_idx_sc_tmp_, static_cast<size_t>(cap) * sizeof(float)));
    compact_cap_ = cap;
  }

  void reset_cache() {
    cur_pos_ = 0;
    rope_offset_ = 0;
    rollback_rope_offset_ = 0;
    engram_hist_ids_.clear();
    engram_hist_mask_.clear();
    if (engram_session_) engram_session_->reset();
    DSV41_CUDA_CHECK(cudaMemsetAsync(
        comp_kv_state_, 0, 3u * 2u * kHeadDim * sizeof(float), stream_));
    DSV41_CUDA_CHECK(cudaMemsetAsync(
        comp_sc_state_, 0, 3u * 2u * kHeadDim * sizeof(float), stream_));
    DSV41_CUDA_CHECK(cudaMemsetAsync(
        dspark_swa_, 0,
        static_cast<size_t>(kDsparkLayers) * kDsparkSwaSlots *
            sizeof(K::SwaKvRecord),
        stream_));
  }

  void init_text_decode_masks(int m) {
    DSV41_CUDA_CHECK(cudaMemsetAsync(d_is_image_mask_, 0, m, stream_));
    DSV41_CUDA_CHECK(cudaMemsetAsync(d_engram_mask_, 1, m, stream_));
  }

  // Lazy-load 32-layer Vision ViT + 2-layer Aligner on first image request.
  void ensure_vision_loaded() {
    if (vision_) return;
    DSV41_CUDA_CHECK(cudaSetDevice(gpu_));
    vision_ = std::make_unique<Dsv41VisionEncoder>(cfg_, model_dir_, gpu_);
  }

  // Encode images on rank 0 and expand kImgTokenId (129264) placeholders.
  PreparedVision prepare_vision_inputs(const std::vector<int>& prompt_ids,
                                       const std::vector<ImageInput>& images) {
    PreparedVision pv;
    if (images.empty()) {
      pv.expanded_ids = prompt_ids;
      pv.is_image_mask.assign(prompt_ids.size(), 0);
      pv.engram_mask.assign(prompt_ids.size(), 1);
      return pv;
    }
    ensure_vision_loaded();
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<VisionEncodeOutput> encoded;
    std::vector<int> span_lens;
    encoded.reserve(images.size());
    span_lens.reserve(images.size());
    std::vector<std::vector<uint16_t>> host_copies;
    host_copies.reserve(images.size());

    int total_vis_rows = 0;
    for (const auto& img : images) {
      if (img.width <= 0 || img.height <= 0 ||
          img.rgb_hwc.size() !=
              static_cast<size_t>(img.width) * img.height * 3u) {
        throw std::invalid_argument("dsv41: invalid ImageInput dimensions");
      }
      VisionEncodeOutput out = vision_->encode_rgb_span_to_device_bf16(
          img.rgb_hwc.data(), img.height, img.width, stream_);
      const int rows = out.num_rows;
      span_lens.push_back(rows);
      total_vis_rows += rows;
      // Copy into temporary buffer because vision_ reuses one workspace across calls.
      if (images.size() > 1) {
        std::vector<uint16_t> buf(static_cast<size_t>(rows) * kHidden);
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            buf.data(), out.embeddings_bf16_dev,
            buf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        host_copies.push_back(std::move(buf));
      }
      encoded.push_back(out);
    }

    ensure_vision_buf(total_vis_rows);
    if (images.size() == 1) {
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          vision_embeds_dev_, encoded[0].embeddings_bf16_dev,
          static_cast<size_t>(total_vis_rows) * kHidden * sizeof(bf16),
          cudaMemcpyDeviceToDevice, stream_));
    } else {
      size_t row_off = 0;
      for (size_t i = 0; i < host_copies.size(); ++i) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            vision_embeds_dev_ + row_off * kHidden, host_copies[i].data(),
            host_copies[i].size() * sizeof(uint16_t), cudaMemcpyHostToDevice,
            stream_));
        row_off += static_cast<size_t>(span_lens[i]);
      }
    }

    // Expand placeholders or match already-expanded kImgTokenId runs.
    int placeholder_count = 0;
    for (int id : prompt_ids) {
      if (id == kImgTokenId) ++placeholder_count;
    }
    if (placeholder_count == static_cast<int>(images.size())) {
      pv.expanded_ids.reserve(prompt_ids.size() + total_vis_rows);
      size_t img_i = 0;
      for (int id : prompt_ids) {
        if (id == kImgTokenId && img_i < span_lens.size()) {
          const int sl = span_lens[img_i++];
          for (int k = 0; k < sl; ++k) {
            pv.vision_positions.push_back(static_cast<int>(pv.expanded_ids.size()));
            pv.expanded_ids.push_back(kImgTokenId);
          }
        } else {
          pv.expanded_ids.push_back(id);
        }
      }
    } else if (placeholder_count == total_vis_rows) {
      pv.expanded_ids = prompt_ids;
      pv.vision_positions.reserve(total_vis_rows);
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == kImgTokenId) {
          pv.vision_positions.push_back(static_cast<int>(i));
        }
      }
    } else {
      throw std::invalid_argument(
          "dsv41: image placeholder count mismatch in prompt_ids");
    }

    pv.num_vision_tokens = total_vis_rows;
    pv.is_image_mask.assign(pv.expanded_ids.size(), 0);
    pv.engram_mask.assign(pv.expanded_ids.size(), 1);
    for (int p : pv.vision_positions) {
      pv.is_image_mask[static_cast<size_t>(p)] = 1;
      pv.engram_mask[static_cast<size_t>(p)] = 0;
    }
    DSV41_CUDA_CHECK(cudaMemcpyAsync(
        vision_pos_dev_, pv.vision_positions.data(),
        static_cast<size_t>(total_vis_rows) * sizeof(int),
        cudaMemcpyHostToDevice, stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    pv.vision_ms = ms_since(t0);
    return pv;
  }

  // CPU-only Host-RAM Engram hash + BF16 table gather into `h_engram_pinned_[0..1]`.
  // In TP=2/4, ONLY rank 0 calls this (eliminating 4x redundant 203 GB RAM reads!);
  // all ranks then DMA from rank 0's portable pinned buffer on `engram_h2d_stream_`.
  double compute_engram_cpu_only(const int* token_ids,
                                 const uint8_t* engram_mask, int start_pos,
                                 int m, bool record_history) {
    if (!engram_ || !engram_->tables_loaded() || !engram_session_ || m <= 0) {
      return 0.0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ensure_engram_staging(m);

    if (record_history) {
      if (static_cast<int>(engram_hist_ids_.size()) < start_pos + m) {
        engram_hist_ids_.resize(static_cast<size_t>(start_pos + m), kPadId);
        engram_hist_mask_.resize(static_cast<size_t>(start_pos + m), 1);
      }
      for (int i = 0; i < m; ++i) {
        engram_hist_ids_[static_cast<size_t>(start_pos + i)] = token_ids[i];
        engram_hist_mask_[static_cast<size_t>(start_pos + i)] =
            engram_mask ? engram_mask[i] : 1;
      }
    }

    const int n_eng = engram_->num_engram_layers();
    const int n_cols = engram_session_->num_hash_cols();
    h_engram_hashes_.resize(static_cast<size_t>(m) * n_eng * n_cols);
    engram_session_->hash_tokens(token_ids, m, start_pos, engram_mask,
                                 h_engram_hashes_.data());

    for (int slot = 0; slot < std::min(n_eng, 2); ++slot) {
      engram_->lookup_bf16(slot, h_engram_hashes_.data(), m,
                           h_engram_pinned_[slot],
                           /*strided_by_all_layers=*/true);
    }
    return ms_since(t0);
  }

  // Enqueue async H2D DMA from a portable pinned host source `[2]` onto this
  // rank's `engram_h2d_stream_` and record `engram_ready_ev_[0..1]`.
  void upload_engram_async_from_host(uint16_t* const pinned_src[2], int m) {
    if (!engram_ || !engram_->tables_loaded() || m <= 0) return;
    ensure_engram_staging(m);
    const int n_eng = std::min(engram_->num_engram_layers(), 2);
    const size_t copy_bytes =
        static_cast<size_t>(m) * kEngramEmbedDim * sizeof(uint16_t);
    for (int slot = 0; slot < n_eng; ++slot) {
      DSV41_CUDA_CHECK(cudaMemcpyAsync(d_engram_staged_[slot], pinned_src[slot],
                                       copy_bytes, cudaMemcpyHostToDevice,
                                       engram_h2d_stream_));
      DSV41_CUDA_CHECK(
          cudaEventRecord(engram_ready_ev_[slot], engram_h2d_stream_));
    }
  }

  // Kick off async CPU Host-RAM Engram lookup + H2D memcpy on engram_h2d_stream_
  // BEFORE launching GPU layer 0 (overlaps L0 for slot 0 and L1..L13 for slot 1!).
  double prefetch_engram_async(const int* token_ids, const uint8_t* engram_mask,
                               int start_pos, int m, bool record_history) {
    if (!engram_ || !engram_->tables_loaded() || !engram_session_ || m <= 0) {
      return 0.0;
    }
    const double cpu_ms =
        compute_engram_cpu_only(token_ids, engram_mask, start_pos, m,
                                record_history);
    upload_engram_async_from_host(h_engram_pinned_, m);
    return cpu_ms;
  }

  // Record chunk token ids into the rolling Engram history (main thread, in
  // token order). The expensive hash/lookup itself runs on the prefetch worker.
  void record_engram_history(const int* token_ids, const uint8_t* engram_mask,
                             int start_pos, int m) {
    if (static_cast<int>(engram_hist_ids_.size()) < start_pos + m) {
      engram_hist_ids_.resize(static_cast<size_t>(start_pos + m), kPadId);
      engram_hist_mask_.resize(static_cast<size_t>(start_pos + m), 1);
    }
    for (int i = 0; i < m; ++i) {
      engram_hist_ids_[static_cast<size_t>(start_pos + i)] = token_ids[i];
      engram_hist_mask_[static_cast<size_t>(start_pos + i)] =
          engram_mask ? engram_mask[i] : 1;
    }
  }

  // CPU hash + Host-RAM table gather into one ping-pong pinned bank. Runs on
  // the prefetch task; the main thread observes it via future.get() so worker
  // exceptions propagate. Syncs the bank's previous H2D completion before
  // overwriting it (the DMA source must stay valid). Returns CPU ms.
  double engram_cpu_into_bank(const int* token_ids, const uint8_t* engram_mask,
                            int start_pos, int m, int bank) {
    if (!engram_ || !engram_->tables_loaded() || !engram_session_ || m <= 0) {
      return 0.0;
    }
    cudaSetDevice(gpu_);
    const auto t0 = std::chrono::steady_clock::now();
    if (pf_bank_done_ev_[bank]) {
      cudaEventSynchronize(pf_bank_done_ev_[bank]);
    }
    const int n_eng = engram_->num_engram_layers();
    const int n_cols = engram_session_->num_hash_cols();
    std::vector<int64_t> hashes(static_cast<size_t>(m) * n_eng * n_cols);
    engram_session_->hash_tokens(token_ids, m, start_pos, engram_mask,
                                  hashes.data());
    for (int slot = 0; slot < std::min(n_eng, 2); ++slot) {
      engram_->lookup_bf16(slot, hashes.data(), m, h_pf_bank_[bank][slot],
                           /*strided_by_all_layers=*/true);
    }
    return ms_since(t0);
  }

  // Plain BF16 All-Reduce for arbitrary m (chunks via Lamport when m > kLamportCapM).
  void all_reduce_bf16_inplace(bf16* buf, int m) {
    if (tp_world_ <= 1 || m <= 0) return;
    for (int off = 0; off < m; off += kLamportCapM) {
      const int chunk = std::min(kLamportCapM, m - off);
      bf16* ptr = buf + static_cast<size_t>(off) * kHidden;
      K::launch_dsv41_lamport_publish(ptr, chunk, mbox_, stream_,
                                      /*enable_pdl=*/false);
      dsv41_lamport_collect_plain_bf16_kernel<<<chunk, 320, 0, stream_>>>(
          mbox_, ptr, chunk);
    }
  }

  // Fused wq_b LoRA GEMM (1280 -> n_heads*512) + interleaved GPT-J Q RoPE on
  // all 40 backbone layers (indexer reads d_qr_, never pre-RoPE d_q_).
  void run_wq_b_qrope(int L, int m, const float* rope_tbl) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    K::launch_dsv41_mxfp8_gemm_q_rope(
        d_qr_, kQLoraRank, lw.wq_b, d_q_, n_heads_loc_ * kHeadDim, m,
        d_positions_, rope_tbl, n_heads_loc_, dense_ws_, stream_);
  }

  // Run one backbone layer `L` (`0..39`) pre-attention block eagerly.
  void run_backbone_layer_pre_attn(int L, int m, int start_pos,
                                   bool has_engram_staged, bf16*& h_cur,
                                   float* pre_cur, float* pre_next) {
    (void)start_pos;
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    // (a) Engram at layers 1 & 14 (BEFORE DSpark capture & BEFORE attention!)
    if (lw.has_engram && has_engram_staged) {
      const int eslot = lw.engram_layer_idx;
      if (eslot >= 0 && eslot < 2) {
        DSV41_CUDA_CHECK(
            cudaStreamWaitEvent(stream_, engram_ready_ev_[eslot], 0));
        K::launch_dsv41_mxfp8_gemm(
            d_engram_staged_[eslot], kEngramEmbedDim, lw.engram_wkv,
            d_engram_kv_, (kHcMult + 1) * kHidden, m, dense_ws_, stream_);
        K::launch_dsv41_engram_gate(
            h_cur, d_engram_kv_, reinterpret_cast<const bf16*>(lw.engram_q_weight),
            reinterpret_cast<const bf16*>(lw.engram_k_weight), d_engram_mask_,
            kRmsNormEps, h_cur, m, stream_);
      }
    }
    // (b) DSpark target layer capture BEFORE layers 37, 38, 39 run!
    if (enable_dspark_ && weights_->dspark.loaded &&
        L >= kDsparkTargetLayers[0] && L <= kDsparkTargetLayers[2]) {
      K::launch_dsv41_capture_hc_mean(h_cur, d_main_hidden_,
                                      L - kDsparkTargetLayers[0], m, stream_);
    }
    // (c1) Attention mHC mixes (on concurrent mhc_stream_ -> writes `pre_next`)
    //      + pre-RMSNorm (reads `pre_cur`, zero D2D copy!) + wqa_wkv + wq_b.
    DSV41_CUDA_CHECK(cudaEventRecord(main_to_mhc_ev_, stream_));
    DSV41_CUDA_CHECK(cudaStreamWaitEvent(mhc_stream_, main_to_mhc_ev_, 0));
    K::MhcWorkspace mws = mhc_ws_;
    mws.pre = pre_next;
    K::launch_dsv41_hc_mixes(h_cur, lw.hc_attn_fn, lw.hc_attn_scale,
                             lw.hc_attn_base, m, kRmsNormEps, kHcEps,
                             kHcSinkhornIters, mws, mhc_stream_);
    DSV41_CUDA_CHECK(cudaEventRecord(mhc_to_main_ev_, mhc_stream_));

    K::launch_dsv41_hc_pre_rmsnorm(
        h_cur, pre_cur, reinterpret_cast<const bf16*>(lw.attn_norm),
        kRmsNormEps, d_x_, nullptr, m, stream_);

    const float* rope_tbl = (lw.compress_ratio > 0) ? cos_sin_yarn_ : cos_sin_base_;
    K::launch_dsv41_mxfp8_gemm(d_x_, kHidden, lw.wqa_wkv, d_qkv_,
                               kQLoraRank + kHeadDim, m, dense_ws_, stream_);
    K::launch_dsv41_qkv_norm_rope_insert(
        d_qkv_, kQLoraRank + kHeadDim, d_qr_, kQLoraRank,
        reinterpret_cast<const bf16*>(lw.q_norm),
        reinterpret_cast<const bf16*>(lw.kv_norm), kRmsNormEps,
        swa_cache_ + static_cast<size_t>(L) * kSwaRingSlots, d_swa_slots_,
        d_positions_, rope_tbl, m, stream_);
    run_wq_b_qrope(L, m, rope_tbl);
  }

  // Static-shape compressor & indexer projections (100% CUDA-Graph capturable!).
  // Depends only on `d_x_`, `d_qr_`, and `d_positions_` (independent of start_pos).
  void run_backbone_layer_comp_and_indexer_static(int L, int m) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    const int slot = layer_kv_source_slot(L);
    const int ratio = lw.compress_ratio;
    if (slot < 0 || ratio <= 0) return;

    if (lw.has_compressor) {
      if (ratio > 1) {
        K::launch_dsv41_bf16_f32w_linear_f32(
            d_x_, kHidden, lw.comp_wkv_f32, d_comp_kv_raw_[slot], kHeadDim, m,
            kHeadDim, kHidden, stream_);
        K::launch_dsv41_bf16_f32w_linear_f32(
            d_x_, kHidden, lw.comp_wgate_f32, d_comp_sc_raw_[slot], kHeadDim, m,
            kHeadDim, kHidden, stream_);
      } else {
        K::launch_dsv41_bf16_linear_f32(
            d_x_, kHidden, reinterpret_cast<const bf16*>(lw.comp_wkv_bf16),
            d_comp_kv_raw_[slot], kHeadDim, m, kHeadDim, kHidden, stream_);
      }
    }

    if (lw.has_indexer_q) {
      K::launch_dsv41_mxfp8_gemm(d_qr_, kQLoraRank, lw.idx_wq_b,
                                 d_idx_q_bf16_, kIndexHeads * kIndexHeadDim, m,
                                 dense_ws_, stream_);
      K::launch_dsv41_indexer_q_rope_quant(
          d_idx_q_bf16_, d_idx_q_fp8_, d_idx_q_scale_, d_positions_,
          cos_sin_yarn_, m, /*simulate_fp4=*/true, stream_);
      K::launch_dsv41_bf16_linear_f32(
          d_x_, kHidden, reinterpret_cast<const bf16*>(lw.idx_weights_proj),
          d_idx_weights_, kIndexHeads, m, kIndexHeads, kHidden, stream_,
          /*out_scale=*/1.0f / 64.0f);
    }
  }

  // Eager indexer logits/candidate/topk for one layer, micro-batched in
  // kPrefillIdxBatch-row windows so the per-query logits scratch stays at 64
  // rows even for a 512-token chunk (the 1M-context VRAM win). Every batch is
  // independent per query row; candidate/topk pointers are offset to the batch
  // so the full-M cand/topk arrays are populated at the correct global rows.
  void run_indexer_dynamic_batches(int L, int m, int start_pos) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    const int slot = layer_kv_source_slot(L);
    const int ratio = lw.compress_ratio;
    const bool use_cand_mask = (L > kCandSourceLayer);
    const int* comp_lens_all =
        (ratio == 2) ? d_comp_lens_r2_ : d_comp_lens_r1_;
    for (int b = 0; b < m; b += kPrefillIdxBatch) {
      const int mb = std::min(kPrefillIdxBatch, m - b);
      const int max_comp_len = (start_pos + b + mb) / ratio;
      K::IndexerWorkspace iws = idx_ws_;
      iws.cand_blocks =
          idx_ws_.cand_blocks + static_cast<size_t>(b) * kCandTopKBlocks;
      iws.cand_bits =
          idx_ws_.cand_bits + static_cast<size_t>(b) * idx_ws_.cand_bits_stride;
      iws.topk_indices =
          idx_ws_.topk_indices + static_cast<size_t>(b) * kIndexTopK;
      K::launch_dsv41_indexer_logits(
          d_idx_q_fp8_ + static_cast<size_t>(b) * kIndexHeads * kIndexHeadDim,
          d_idx_q_scale_ + static_cast<size_t>(b) * kIndexHeads,
          d_idx_weights_ + static_cast<size_t>(b) * kIndexHeads,
          idx_k_cache_[slot], comp_lens_all + b, max_comp_len, mb,
          use_cand_mask, iws, stream_);
      if (L == kCandSourceLayer) {
        K::launch_dsv41_indexer_select_candidates(
            comp_lens_all + b, mb, kCandTopKBlocks, iws, stream_);
      }
      K::launch_dsv41_indexer_topk512(comp_lens_all + b, mb, kIndexTopK, iws,
                                      stream_, /*enable_pdl=*/true,
                                      use_cand_mask);
    }
  }

  // Dynamic position-dependent compressor pool/insert & indexer logits/topk
  // (called between static graph segments at L in {2,8,14,20,24,28,32,36}).
  void run_backbone_layer_comp_and_indexer_dynamic(int L, int m, int start_pos) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    const int slot = layer_kv_source_slot(L);
    const int ratio = lw.compress_ratio;
    if (slot < 0 || ratio <= 0) return;

    // Compressor carry-pool & cache insert at kv_source layers [2, 8, 14, 20].
    if (lw.has_compressor) {
      float* kv_st = (ratio > 1) ? (comp_kv_state_ + slot * 2 * kHeadDim) : nullptr;
      float* sc_st = (ratio > 1) ? (comp_sc_state_ + slot * 2 * kHeadDim) : nullptr;
      const int n_emitted = K::launch_dsv41_compressor_pool_norm(
          d_comp_kv_raw_[slot], (ratio > 1) ? d_comp_sc_raw_[slot] : nullptr,
          kv_st, sc_st, reinterpret_cast<const bf16*>(lw.comp_norm), kRmsNormEps,
          d_comp_latent_, start_pos, m, ratio, stream_);
      if (n_emitted > 0) {
        const int start_comp_idx = start_pos / ratio;
        // CRITICAL ordering (spec §5.3): Indexer K reads PRE-RoPE latent FIRST,
        // THEN CompKV applies RoPE + FP4 quant and writes comp_kv_[slot]!
        K::launch_dsv41_bf16_linear_bf16(
            d_comp_latent_, kHeadDim, reinterpret_cast<const bf16*>(lw.idx_wk),
            d_idx_k_raw_, kIndexHeadDim, n_emitted, kIndexHeadDim, kHeadDim,
            stream_);
        K::launch_dsv41_indexer_k_insert(
            d_idx_k_raw_, reinterpret_cast<const bf16*>(lw.idx_k_norm),
            kRmsNormEps, idx_k_cache_[slot], start_comp_idx, n_emitted, ratio,
            cos_sin_yarn_, /*simulate_fp4=*/true, stream_, rope_offset_);
        K::launch_dsv41_comp_kv_rope_insert(
            d_comp_latent_, comp_kv_[slot], start_comp_idx, n_emitted, ratio,
            cos_sin_yarn_, stream_, rope_offset_);
      }
    }

    // Indexer logits + candidate/topk selection at [2, 8, 14, 20, 24, 28, 32, 36].
    if (lw.has_indexer_q) {
      const int max_comp_len = (start_pos + m) / ratio;
      if (max_comp_len > 0) {
        run_indexer_dynamic_batches(L, m, start_pos);
      } else {
        DSV41_CUDA_CHECK(cudaMemsetAsync(
            idx_ws_.topk_indices, 0xFF,
            static_cast<size_t>(m) * kIndexTopK * sizeof(int), stream_));
      }
    }
  }

  void run_backbone_layer_comp_and_indexer(int L, int m, int start_pos) {
    run_backbone_layer_comp_and_indexer_static(L, m);
    run_backbone_layer_comp_and_indexer_dynamic(L, m, start_pos);
  }

  // 100% CUDA-Graph capturable compressor + persistent FP8 indexer pipeline
  // (reads `*d_step_start_pos_` and `comp_lens` on device -> zero host-dependent
  // launch shapes so ALL 39 layers L1..L39 capture into ONE monolithic Seg 1!).
  void run_backbone_layer_comp_and_indexer_graph(int L, int m) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    const int slot = layer_kv_source_slot(L);
    const int ratio = lw.compress_ratio;
    if (slot < 0 || ratio <= 0) return;

    run_backbone_layer_comp_and_indexer_static(L, m);

    // Compressor carry-pool & cache insert at kv_source layers [2, 8, 14, 20].
    if (lw.has_compressor) {
      float* kv_st = (ratio > 1) ? (comp_kv_state_ + slot * 2 * kHeadDim) : nullptr;
      float* sc_st = (ratio > 1) ? (comp_sc_state_ + slot * 2 * kHeadDim) : nullptr;
      K::launch_dsv41_compressor_pool_norm_devpos(
          d_comp_kv_raw_[slot], (ratio > 1) ? d_comp_sc_raw_[slot] : nullptr,
          kv_st, sc_st, reinterpret_cast<const bf16*>(lw.comp_norm), kRmsNormEps,
          d_comp_latent_, d_step_start_pos_, m, ratio, stream_);
      const int max_emitted = (m + ratio - 1) / ratio;
      // CRITICAL ordering (spec §5.3): Indexer K reads PRE-RoPE latent FIRST,
      // THEN CompKV applies RoPE + FP4 quant and writes comp_kv_[slot]!
      K::launch_dsv41_bf16_linear_bf16(
          d_comp_latent_, kHeadDim, reinterpret_cast<const bf16*>(lw.idx_wk),
          d_idx_k_raw_, kIndexHeadDim, max_emitted, kIndexHeadDim, kHeadDim,
          stream_);
      K::launch_dsv41_indexer_k_insert_devpos(
          d_idx_k_raw_, reinterpret_cast<const bf16*>(lw.idx_k_norm),
          kRmsNormEps, idx_k_cache_[slot], d_step_start_pos_, m, ratio,
          cos_sin_yarn_, /*simulate_fp4=*/true, stream_, d_step_rope_offset_);
      K::launch_dsv41_comp_kv_rope_insert_devpos(
          d_comp_latent_, comp_kv_[slot], d_step_start_pos_, m, ratio,
          cos_sin_yarn_, stream_, d_step_rope_offset_);
    }

    // Persistent fixed-grid FP8 indexer logits + candidate/topk selection at
    // [2, 8, 14, 20, 24, 28, 32, 36] (handles comp_len == 0 cleanly on device!).
    if (lw.has_indexer_q) {
      const int* comp_lens = (ratio == 2) ? d_comp_lens_r2_ : d_comp_lens_r1_;
      const bool use_cand_mask = (L > kCandSourceLayer);
      K::launch_dsv41_indexer_logits_graph(
          d_idx_q_fp8_, d_idx_q_scale_, d_idx_weights_, idx_k_cache_[slot],
          comp_lens, m, use_cand_mask, idx_ws_, stream_);
      if (L == kCandSourceLayer) {
        K::launch_dsv41_indexer_select_candidates(
            comp_lens, m, kCandTopKBlocks, idx_ws_, stream_);
      }
      K::launch_dsv41_indexer_topk512(comp_lens, m, kIndexTopK, idx_ws_,
                                      stream_, /*enable_pdl=*/true,
                                      use_cand_mask);
    }
  }

  // Post-indexer Attention (Sparse MLA -> wo_a -> wo_b -> AR+mHC) + MoE FFN.
  // Double-buffers `pre_cur` / `pre_next` via pointer swap (ZERO D2D memcpy!).
  void run_backbone_layer_post_idx_and_moe(int L, int m, bf16*& h_cur,
                                           bf16*& h_alt, float*& pre_cur,
                                           float*& pre_next,
                                           bool use_fast_lamport,
                                           bool mhc_already_joined = false) {
    const auto& lw = weights_->layers[static_cast<size_t>(L)];
    const int slot = layer_kv_source_slot(L);
    const float* rope_tbl = (lw.compress_ratio > 0) ? cos_sin_yarn_ : cos_sin_base_;
    constexpr float kSoftmaxScale = 0.04419417382415922f;  // 1 / sqrt(512)

    const K::CompKvRecord* comp_ptr = (slot >= 0) ? comp_kv_[slot] : nullptr;
    const int* comp_idx_ptr = (slot >= 0) ? idx_ws_.topk_indices : nullptr;
    const int comp_k = (slot >= 0) ? kIndexTopK : 0;

    // Sparse MLA (zero-copy single launch at TP=4 where n_heads_loc_ == 16;
    // 16-head strided slices for TP=1/TP=2).
    if (n_heads_loc_ <= 16) {
      K::launch_dsv41_sparse_mla(
          d_q_, swa_cache_ + static_cast<size_t>(L) * kSwaRingSlots, d_swa_indices_,
          kSwaWindow, comp_ptr, comp_idx_ptr, comp_k, lw.attn_sink,
          kSoftmaxScale, d_positions_, rope_tbl, d_attn_out_, m, n_heads_loc_,
          mla_ws_, stream_, /*apply_inv_rope=*/true);
    } else if (m == 1) {
      for (int h0 = 0; h0 < n_heads_loc_; h0 += 16) {
        const int nh = std::min(16, n_heads_loc_ - h0);
        K::launch_dsv41_sparse_mla(
            d_q_ + static_cast<size_t>(h0) * kHeadDim,
            swa_cache_ + static_cast<size_t>(L) * kSwaRingSlots, d_swa_indices_,
            kSwaWindow, comp_ptr, comp_idx_ptr, comp_k, lw.attn_sink + h0,
            kSoftmaxScale, d_positions_, rope_tbl,
            d_attn_out_ + static_cast<size_t>(h0) * kHeadDim, 1, nh, mla_ws_,
            stream_, /*apply_inv_rope=*/true);
      }
    } else {
      for (int h0 = 0; h0 < n_heads_loc_; h0 += 16) {
        const int nh = std::min(16, n_heads_loc_ - h0);
        dsv41_slice_heads_kernel<<<dim3(m, nh, 1), 64, 0, stream_>>>(
            d_q_, d_q_slice16_, m, n_heads_loc_, h0, nh);
        K::launch_dsv41_sparse_mla(
            d_q_slice16_, swa_cache_ + static_cast<size_t>(L) * kSwaRingSlots,
            d_swa_indices_, kSwaWindow, comp_ptr, comp_idx_ptr, comp_k,
            lw.attn_sink + h0, kSoftmaxScale, d_positions_, rope_tbl,
            d_o_slice16_, m, nh, mla_ws_, stream_, /*apply_inv_rope=*/true);
        dsv41_unslice_heads_kernel<<<dim3(m, nh, 1), 64, 0, stream_>>>(
            d_o_slice16_, d_attn_out_, m, n_heads_loc_, h0, nh);
      }
    }

    // Grouped wo_a ([o_groups_loc * 1024, 4096]) -> wo_b ([5120, o_groups_loc * 1024]).
    K::launch_dsv41_mxfp8_gemm(
        d_attn_out_, n_heads_loc_ * kHeadDim, lw.wo_a, d_wo_a_out_,
        o_groups_loc_ * kOLoraRank, m, dense_ws_, stream_,
        /*n_group=*/kOLoraRank, /*x_gstride=*/8 * kHeadDim);

    if (use_fast_lamport && tp_world_ > 1) {
      K::launch_dsv41_mxfp8_gemm(
          d_wo_a_out_, o_groups_loc_ * kOLoraRank, lw.wo_b, d_y_tmp_, kHidden,
          m, dense_ws_, stream_, 0, 0, /*publish_mbox=*/&mbox_);
      // Join attn mHC mixes AFTER wo_b so wo_b also overlaps with mhc_stream_!
      if (!mhc_already_joined) {
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
      }
      // Fused Lamport AR + attn mHC post + FFN hc_pre(pre_next) + ffn_norm!
      K::launch_dsv41_lamport_collect_mhc_rmsnorm(
          mbox_, h_cur, mhc_ws_.post, mhc_ws_.comb, pre_next,
          reinterpret_cast<const bf16*>(lw.ffn_norm), kRmsNormEps, h_alt, d_x_,
          m, /*residual_only=*/false, stream_);
      std::swap(h_cur, h_alt);
    } else {
      K::launch_dsv41_mxfp8_gemm(d_wo_a_out_, o_groups_loc_ * kOLoraRank,
                                 lw.wo_b, d_y_tmp_, kHidden, m, dense_ws_,
                                 stream_);
      if (tp_world_ > 1) all_reduce_bf16_inplace(d_y_tmp_, m);
      if (!mhc_already_joined) {
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
      }
      K::launch_dsv41_hc_post(d_y_tmp_, h_cur, mhc_ws_.post, mhc_ws_.comb,
                              h_alt, m, stream_);
      std::swap(h_cur, h_alt);
      K::launch_dsv41_hc_pre_rmsnorm(
          h_cur, pre_next, reinterpret_cast<const bf16*>(lw.ffn_norm),
          kRmsNormEps, d_x_, nullptr, m, stream_);
    }
    // `pre_next` (attn_pre) is now consumed; swap so FFN hc_mixes writes `pre_next`!
    std::swap(pre_cur, pre_next);

    // (d) FFN sub-block: concurrent FFN mHC mixes (writes `pre_next`) + Shared + MoE.
    // Fork the shared expert onto its own stream with a private split-K workspace
    // so it overlaps the FFN mHC Sinkhorn mixes and the router. It joins back
    // below, before moe_routed's W2 kernel reads `shared_out`.
    DSV41_CUDA_CHECK(cudaEventRecord(shared_fork_ev_, stream_));
    DSV41_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, shared_fork_ev_, 0));
    K::launch_dsv41_shared_mlp(d_x_, lw.shared_w13, lw.shared_w2,
                               moe_ws_.shared_inter, moe_ws_.shared_out, m,
                               kSwigluLimit, shared_dense_ws_, shared_stream_);
    DSV41_CUDA_CHECK(cudaEventRecord(shared_done_ev_, shared_stream_));

    DSV41_CUDA_CHECK(cudaEventRecord(main_to_mhc_ev_, stream_));
    DSV41_CUDA_CHECK(cudaStreamWaitEvent(mhc_stream_, main_to_mhc_ev_, 0));
    K::MhcWorkspace mws = mhc_ws_;
    mws.pre = pre_next;
    K::launch_dsv41_hc_mixes(h_cur, lw.hc_ffn_fn, lw.hc_ffn_scale,
                             lw.hc_ffn_base, m, kRmsNormEps, kHcEps,
                             kHcSinkhornIters, mws, mhc_stream_);
    DSV41_CUDA_CHECK(cudaEventRecord(mhc_to_main_ev_, mhc_stream_));

    K::launch_dsv41_moe_route(
        d_x_, reinterpret_cast<const bf16*>(lw.gate_weight), lw.gate_bias,
        lw.gate_bias_vl, d_is_image_mask_, m, kExperts, kTopK,
        kRoutedScalingFactor, moe_ws_, stream_);

    // Join the shared expert before the routed W2 reduction consumes shared_out.
    DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, shared_done_ev_, 0));

    if (use_fast_lamport && tp_world_ > 1) {
      K::launch_dsv41_moe_routed(d_x_, lw.routed_experts, moe_ws_.shared_out,
                                 d_y_tmp_, m, kTopK, kSwigluLimit, moe_ws_,
                                 stream_, /*publish_mbox=*/&mbox_);
      DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
      const bool is_last = (L + 1 == kLayers);
      K::launch_dsv41_lamport_collect_mhc_rmsnorm(
          mbox_, h_cur, mhc_ws_.post, mhc_ws_.comb, pre_next,
          is_last ? reinterpret_cast<const bf16*>(weights_->global.final_norm)
                  : nullptr,
          kRmsNormEps, h_alt, is_last ? d_x_ : nullptr, m,
          /*residual_only=*/!is_last, stream_);
      std::swap(h_cur, h_alt);
    } else {
      K::launch_dsv41_moe_routed(d_x_, lw.routed_experts, moe_ws_.shared_out,
                                 d_y_tmp_, m, kTopK, kSwigluLimit, moe_ws_,
                                 stream_);
      if (tp_world_ > 1) all_reduce_bf16_inplace(d_y_tmp_, m);
      DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
      K::launch_dsv41_hc_post(d_y_tmp_, h_cur, mhc_ws_.post, mhc_ws_.comb,
                              h_alt, m, stream_);
      std::swap(h_cur, h_alt);
      if (L + 1 == kLayers) {
        K::launch_dsv41_hc_pre_rmsnorm(
            h_cur, pre_next,
            reinterpret_cast<const bf16*>(weights_->global.final_norm),
            kRmsNormEps, d_x_, nullptr, m, stream_);
      }
    }

    // Zero-copy double-buffer flip: next layer's `pre_cur` IS this layer's `pre_next`!
    std::swap(pre_cur, pre_next);
  }

  // Embed `m` tokens from `ids_dev` (+ optional vision scatter) -> `d_h_a_` & identity `d_pre_mix_`.
  void run_embed_and_expand(int m, const int* ids_dev, const bf16* vis_embeds,
                            const int* vis_pos, int n_vis,
                            bool use_fast_lamport) {
    if (tp_world_ == 1 && n_vis == 0) {
      K::launch_dsv41_embed_expand_hc(
          ids_dev, reinterpret_cast<const bf16*>(weights_->global.embed_weight),
          d_h_a_, d_pre_mix_, m, vocab_start_, vocab_loc_, stream_);
      return;
    }
    dsv41_embed_lookup_partial_kernel<<<m, 320, 0, stream_>>>(
        ids_dev, reinterpret_cast<const bf16*>(weights_->global.embed_weight),
        d_embed_tmp_, m, vocab_start_, vocab_loc_);
    if (tp_world_ > 1) {
      if (use_fast_lamport && m <= K::kDecodeMaxM) {
        K::launch_dsv41_lamport_publish(d_embed_tmp_, m, mbox_, stream_,
                                        /*enable_pdl=*/false);
        dsv41_lamport_collect_plain_bf16_kernel<<<m, 320, 0, stream_>>>(
            mbox_, d_embed_tmp_, m);
      } else {
        all_reduce_bf16_inplace(d_embed_tmp_, m);
      }
    }
    if (n_vis > 0 && vis_embeds != nullptr && vis_pos != nullptr) {
      dsv41_scatter_vision_embeds_kernel<<<n_vis, 320, 0, stream_>>>(
          d_embed_tmp_, vis_embeds, vis_pos, n_vis);
    }
    dsv41_expand_hc_identity_kernel<<<m, 320, 0, stream_>>>(
        d_embed_tmp_, d_h_a_, d_pre_mix_, m);
  }

  // Capture the 2-graph decode/verify pass for fixed `m` (1 or 6):
  //   Seg 0: Embed + L0 (~230 us -> hides 100% of CPU Engram + both-layer H2D!)
  //   Seg 1: MONOLITHIC L1..L39 (all 8 devpos compressors + persistent FP8
  //          indexers inline!) + LM Head (+ greedy TP4 sample & verify)
  // Every layer forks and joins `mhc_stream_` cleanly inside its own segment.
  void ensure_segmented_graph(SegmentedGraphSet& gs, int m,
                              bool capture_greedy_tail) {
    if (gs.captured && gs.m == m && gs.greedy_tail == capture_greedy_tail) {
      return;
    }
    gs.destroy();
    gs.m = m;
    gs.greedy_tail = capture_greedy_tail;
    const bool fast_lam = (tp_world_ > 1 && m <= K::kDecodeMaxM);
    const bool has_eng = (engram_ && engram_->tables_loaded());

    bf16* h_cur = d_h_a_;
    bf16* h_alt = d_h_b_;
    float* pre_cur = d_pre_mix_;
    float* pre_next = mhc_ws_.pre;

    auto begin_cap = [&]() {
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(mhc_stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(shared_stream_));
      DSV41_CUDA_CHECK(
          cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
    };
    auto end_cap = [&](int seg_idx) {
      DSV41_CUDA_CHECK(cudaStreamEndCapture(stream_, &gs.graphs[seg_idx]));
      DSV41_CUDA_CHECK(cudaGraphInstantiate(&gs.execs[seg_idx],
                                            gs.graphs[seg_idx], nullptr,
                                            nullptr, 0));
    };

    auto run_pre_for_graph = [&](int L) {
      const auto& lw = weights_->layers[static_cast<size_t>(L)];
      if (lw.has_engram && has_eng) {
        const int eslot = lw.engram_layer_idx;
        if (eslot >= 0 && eslot < 2) {
          K::launch_dsv41_mxfp8_gemm(
              d_engram_staged_[eslot], kEngramEmbedDim, lw.engram_wkv,
              d_engram_kv_, (kHcMult + 1) * kHidden, m, dense_ws_, stream_);
          K::launch_dsv41_engram_gate(
              h_cur, d_engram_kv_,
              reinterpret_cast<const bf16*>(lw.engram_q_weight),
              reinterpret_cast<const bf16*>(lw.engram_k_weight), d_engram_mask_,
              kRmsNormEps, h_cur, m, stream_);
        }
      }
      if (enable_dspark_ && weights_->dspark.loaded &&
          L >= kDsparkTargetLayers[0] && L <= kDsparkTargetLayers[2]) {
        K::launch_dsv41_capture_hc_mean(h_cur, d_main_hidden_,
                                        L - kDsparkTargetLayers[0], m, stream_);
      }
      DSV41_CUDA_CHECK(cudaEventRecord(main_to_mhc_ev_, stream_));
      DSV41_CUDA_CHECK(cudaStreamWaitEvent(mhc_stream_, main_to_mhc_ev_, 0));
      K::MhcWorkspace mws = mhc_ws_;
      mws.pre = pre_next;
      K::launch_dsv41_hc_mixes(h_cur, lw.hc_attn_fn, lw.hc_attn_scale,
                               lw.hc_attn_base, m, kRmsNormEps, kHcEps,
                               kHcSinkhornIters, mws, mhc_stream_);
      DSV41_CUDA_CHECK(cudaEventRecord(mhc_to_main_ev_, mhc_stream_));

      K::launch_dsv41_hc_pre_rmsnorm(
          h_cur, pre_cur, reinterpret_cast<const bf16*>(lw.attn_norm),
          kRmsNormEps, d_x_, nullptr, m, stream_);
      const float* rope_tbl = (lw.compress_ratio > 0) ? cos_sin_yarn_ : cos_sin_base_;
      K::launch_dsv41_mxfp8_gemm(d_x_, kHidden, lw.wqa_wkv, d_qkv_,
                                 kQLoraRank + kHeadDim, m, dense_ws_, stream_);
      K::launch_dsv41_qkv_norm_rope_insert(
          d_qkv_, kQLoraRank + kHeadDim, d_qr_, kQLoraRank,
          reinterpret_cast<const bf16*>(lw.q_norm),
          reinterpret_cast<const bf16*>(lw.kv_norm), kRmsNormEps,
          swa_cache_ + static_cast<size_t>(L) * kSwaRingSlots, d_swa_slots_,
          d_positions_, rope_tbl, m, stream_);
      run_wq_b_qrope(L, m, rope_tbl);
    };

    // Seg 0: Embed + L0 (reads `d_draft_tokens_` directly for M=6 verify -> zero copy!)
    const int* graph_ids = (m == kDsparkVerifyWidth) ? d_draft_tokens_ : d_ids_;
    begin_cap();
    run_embed_and_expand(m, graph_ids, nullptr, nullptr, 0, fast_lam);
    run_pre_for_graph(0);
    run_backbone_layer_post_idx_and_moe(0, m, h_cur, h_alt, pre_cur, pre_next,
                                        fast_lam, /*mhc_already_joined=*/false);
    end_cap(0);

    // Seg 1: MONOLITHIC L1..L39 + all 8 compressors/indexers + LM Head (+ greedy tail)!
    begin_cap();
    for (int L = 1; L < kLayers; ++L) {
      run_pre_for_graph(L);
      run_backbone_layer_comp_and_indexer_graph(L, m);
      run_backbone_layer_post_idx_and_moe(L, m, h_cur, h_alt, pre_cur, pre_next,
                                          fast_lam, /*mhc_already_joined=*/false);
    }
    K::launch_dsv41_bf16_linear_f32(
        d_x_, kHidden, reinterpret_cast<const bf16*>(weights_->global.head_weight),
        d_logits_shard_, vocab_loc_, m, vocab_loc_, kHidden, stream_);
    if (capture_greedy_tail) {
      K::launch_dsv41_tp_sample_logits(
          d_logits_shard_, d_sampled_tokens_, m, vocab_start_, vocab_loc_,
          /*temperature=*/0.0f, /*min_p=*/0.0f, /*seed=*/0, /*step_pos=*/0,
          mbox_, dspark_scratch_, stream_);
      if (m == kDsparkVerifyWidth) {
        K::launch_dsv41_spec_verify_greedy(
            d_draft_tokens_, d_sampled_tokens_, kDsparkBlockSize,
            d_accepted_out_, d_num_accepted_, stream_);
      }
    }
    end_cap(1);

    gs.captured = true;
  }

  // Two-phase graphed decode/verify launchers so CPU Host-RAM Engram lookup (~66 us)
  // + both-layer H2D DMA (~12 us) execute CONCURRENTLY while all GPUs run Seg 0
  // (Embed + L0, ~230 us -> 0 us critical-path Engram stall!), followed by ONE
  // monolithic `cudaGraphLaunch(gs.execs[1])` covering ALL of L1..L39 + tail!
  void launch_decode_seg0(int m, int start_pos, bool capture_greedy_tail) {
    dsv41_build_step_meta_kernel<<<m, 128, 0, stream_>>>(
        start_pos, rope_offset_, m, d_positions_, d_swa_slots_, d_swa_indices_,
        d_comp_lens_r2_, d_comp_lens_r1_, d_step_start_pos_,
        d_step_rope_offset_);
    SegmentedGraphSet& gs = (m == 1) ? graph_m1_ : graph_m6_;
    ensure_segmented_graph(gs, m, capture_greedy_tail);
    DSV41_CUDA_CHECK(cudaGraphLaunch(gs.execs[0], stream_));
  }

  void launch_decode_seg1_to_9(int m, int start_pos, bool has_engram_staged,
                               const SamplingOptions& sampling, int step_pos,
                               bool run_greedy_verify_if_m6) {
    (void)start_pos;
    SegmentedGraphSet& gs = (m == 1) ? graph_m1_ : graph_m6_;
    if (has_engram_staged && engram_) {
      // Both L1 & L14 H2D DMAs execute in-order on `engram_h2d_stream_`, so
      // waiting once on the last slot's event guarantees BOTH are resident!
      const int last_ev = std::min(engram_->num_engram_layers(), 2) - 1;
      if (last_ev >= 0) {
        DSV41_CUDA_CHECK(
            cudaStreamWaitEvent(stream_, engram_ready_ev_[last_ev], 0));
      }
    }
    // Single monolithic graph launch for ALL 39 layers (L1..L39) + 8 indexers + LM Head!
    DSV41_CUDA_CHECK(cudaGraphLaunch(gs.execs[1], stream_));
    if (gs.greedy_tail) return;

    K::launch_dsv41_tp_sample_logits(
        d_logits_shard_, d_sampled_tokens_, m, vocab_start_, vocab_loc_,
        sampling.temperature, sampling.min_p, sampling.seed, step_pos, mbox_,
        dspark_scratch_, stream_);
    if (run_greedy_verify_if_m6 && m == kDsparkVerifyWidth) {
      K::launch_dsv41_spec_verify_greedy(
          d_draft_tokens_, d_sampled_tokens_, kDsparkBlockSize,
          d_accepted_out_, d_num_accepted_, stream_);
    }
  }

  // Forward pass for decode/verify `m` in [1..6] using captured 2-segment graphs
  // (or eager fallback when `use_cuda_graph_ == false`).
  // Assumes text decode masks (`d_is_image_mask_=0`, `d_engram_mask_=1`) are
  // already initialized by `init_text_decode_masks()`.
  void forward_decode_or_verify(int m, int start_pos, bool has_engram_staged,
                                const SamplingOptions& sampling, int step_pos,
                                bool run_greedy_verify_if_m6 = false) {
    const bool greedy = (sampling.temperature <= 0.0f);
    const bool can_graph = use_cuda_graph_ && (m == 1 || m == kDsparkVerifyWidth);
    const bool graph_greedy_tail =
        can_graph && greedy && (m == 1 || run_greedy_verify_if_m6);
    if (can_graph) {
      launch_decode_seg0(m, start_pos, graph_greedy_tail);
      launch_decode_seg1_to_9(m, start_pos, has_engram_staged, sampling,
                              step_pos, run_greedy_verify_if_m6);
      return;
    }

    dsv41_build_step_meta_kernel<<<m, 128, 0, stream_>>>(
        start_pos, rope_offset_, m, d_positions_, d_swa_slots_, d_swa_indices_,
        d_comp_lens_r2_, d_comp_lens_r1_, d_step_start_pos_,
        d_step_rope_offset_);
    const bool fast_lam = (tp_world_ > 1 && m <= K::kDecodeMaxM);
    bf16* h_cur = d_h_a_;
    bf16* h_alt = d_h_b_;
    float* pre_cur = d_pre_mix_;
    float* pre_next = mhc_ws_.pre;
    const int* ids_dev = (m == kDsparkVerifyWidth) ? d_draft_tokens_ : d_ids_;
    run_embed_and_expand(m, ids_dev, nullptr, nullptr, 0, fast_lam);
    for (int L = 0; L < kLayers; ++L) {
      run_backbone_layer_pre_attn(L, m, start_pos, has_engram_staged, h_cur,
                                  pre_cur, pre_next);
      run_backbone_layer_comp_and_indexer(L, m, start_pos);
      run_backbone_layer_post_idx_and_moe(L, m, h_cur, h_alt, pre_cur,
                                          pre_next, fast_lam);
    }
    K::launch_dsv41_bf16_linear_f32(
        d_x_, kHidden, reinterpret_cast<const bf16*>(weights_->global.head_weight),
        d_logits_shard_, vocab_loc_, m, vocab_loc_, kHidden, stream_);

    // Vocab-sharded TP4 argmax / Gumbel-max sampling (+ optional greedy verify).
    K::launch_dsv41_tp_sample_logits(
        d_logits_shard_, d_sampled_tokens_, m, vocab_start_, vocab_loc_,
        sampling.temperature, sampling.min_p, sampling.seed, step_pos, mbox_,
        dspark_scratch_, stream_);
    if (run_greedy_verify_if_m6 && m == kDsparkVerifyWidth) {
      K::launch_dsv41_spec_verify_greedy(
          d_draft_tokens_, d_sampled_tokens_, kDsparkBlockSize,
          d_accepted_out_, d_num_accepted_, stream_);
    }
  }

  // Lockstep sense-reversing host barrier for TP>1 inter-layer prefill abort:
  // rank 0 polls `abort_cb()` once per 8 layers and publishes the exact boolean
  // to all ranks so every TP shard exits cleanly in lockstep with zero deadlock.
  struct TpPrefillAbortSync {
    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};
    std::atomic<bool> should_abort{false};

    bool check_and_sync(int rank, int world, const AbortCallback& abort_cb) {
      if (world <= 1) return (abort_cb && abort_cb());
      if (rank == 0) {
        should_abort.store(abort_cb && abort_cb(), std::memory_order_release);
      }
      const int my_gen = generation.load(std::memory_order_acquire);
      if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == world) {
        arrived.store(0, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_release);
      } else {
        while (generation.load(std::memory_order_acquire) == my_gen) {
          std::this_thread::yield();
        }
      }
      return should_abort.load(std::memory_order_acquire);
    }
  };

  // Prefill slice [start_pos .. start_pos + m - 1] (chunked cleanly for large prompts).
  // Computes last-position logits into `d_logits_shard_[0]` and samples into `d_sampled_tokens_[0]`.
  void prefill_slice(const int* ids, const uint8_t* is_image_mask,
                     const uint8_t* engram_mask, int start_pos, int total_m,
                     bool inject_dspark_ctx, bool compute_last_logits,
                     const SamplingOptions& sampling, const bf16* vis_embeds,
                     const int* vis_pos, int n_vis, double* out_engram_ms = nullptr,
                     const AbortCallback& abort_cb = {},
                     TpPrefillAbortSync* tp_abort_sync = nullptr) {
    if (total_m <= 0) return;
    int pos_cursor = start_pos;
    int offset = 0;
    double eng_ms_acc = 0.0;

    // Read full vision position table ONCE before chunking so per-chunk writes
    // into `vision_pos_dev_` never clobber subsequent chunks' positions.
    std::vector<int> h_vis_pos;
    if (n_vis > 0 && vis_embeds != nullptr && vis_pos != nullptr) {
      h_vis_pos.resize(static_cast<size_t>(n_vis));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          h_vis_pos.data(), vis_pos, static_cast<size_t>(n_vis) * sizeof(int),
          cudaMemcpyDeviceToHost, stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Zero-stall double-buffered Engram prefetch: chunk c+1's CPU hash/lookup
    // runs on a background task into ping-pong bank (c+1)&1 while the GPU runs
    // chunk c. The main thread observes each task with get() at the top of the
    // next iteration, which both propagates worker exceptions and keeps the
    // engram_session_ calls strictly sequential in token order.
    const bool pf_eng =
        engram_ && engram_->tables_loaded() && engram_session_;
    if (pf_eng) {
      ensure_pf_banks(kMaxPrefillChunk);
      DSV41_CUDA_CHECK(cudaEventRecord(pf_gpu_done_ev_, stream_));
      for (int b = 0; b < 2; ++b) {
        DSV41_CUDA_CHECK(cudaEventRecord(pf_bank_done_ev_[b],
                                         engram_h2d_stream_));
      }
    }
    std::future<double> pf_fut;
    int pf_idx = 0;
    auto launch_pf_cpu = [&](int cidx, int off, int pos, int m) {
      const int bank = cidx & 1;
      const uint8_t* msk = engram_mask ? (engram_mask + off) : nullptr;
      const int* ids_p = ids + off;
      pf_fut = std::async(std::launch::async,
                          [this, ids_p, msk, pos, m, bank]() {
                            return engram_cpu_into_bank(ids_p, msk, pos, m,
                                                       bank);
                          });
    };
    if (pf_eng) {
      launch_pf_cpu(0, 0, start_pos, std::min(kMaxPrefillChunk, total_m));
    }

    while (offset < total_m) {
      const int chunk = std::min(kMaxPrefillChunk, total_m - offset);
      ensure_workspace(chunk);

      if (pf_eng) {
        eng_ms_acc += pf_fut.get();  // propagate worker errors + CPU ms
        record_engram_history(ids + offset,
                             engram_mask ? (engram_mask + offset) : nullptr,
                             pos_cursor, chunk);
        // Wait for the previous chunk's GPU read of the single device staging
        // buffer before DMA-ing this chunk into it.
        DSV41_CUDA_CHECK(
            cudaStreamWaitEvent(engram_h2d_stream_, pf_gpu_done_ev_, 0));
        uint16_t* src[2] = {h_pf_bank_[pf_idx & 1][0],
                             h_pf_bank_[pf_idx & 1][1]};
        upload_engram_async_from_host(src, chunk);
        DSV41_CUDA_CHECK(cudaEventRecord(pf_bank_done_ev_[pf_idx & 1],
                                       engram_h2d_stream_));
      }

      DSV41_CUDA_CHECK(cudaMemcpyAsync(d_ids_, ids + offset,
                                       static_cast<size_t>(chunk) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
      if (is_image_mask) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            d_is_image_mask_, is_image_mask + offset, chunk,
            cudaMemcpyHostToDevice, stream_));
      } else {
        DSV41_CUDA_CHECK(cudaMemsetAsync(d_is_image_mask_, 0, chunk, stream_));
      }
      if (engram_mask) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(d_engram_mask_, engram_mask + offset,
                                         chunk, cudaMemcpyHostToDevice, stream_));
      } else {
        DSV41_CUDA_CHECK(cudaMemsetAsync(d_engram_mask_, 1, chunk, stream_));
      }

      dsv41_build_step_meta_kernel<<<chunk, 128, 0, stream_>>>(
          pos_cursor, rope_offset_, chunk, d_positions_, d_swa_slots_,
          d_swa_indices_, d_comp_lens_r2_, d_comp_lens_r1_, d_step_start_pos_,
          d_step_rope_offset_);

      // Extract vision positions belonging to this chunk [offset .. offset + chunk).
      const bf16* chunk_vis_emb = nullptr;
      int chunk_n_vis = 0;
      std::vector<int> rel_vis_pos;
      if (!h_vis_pos.empty()) {
        int first_idx = -1;
        for (int i = 0; i < n_vis; ++i) {
          if (h_vis_pos[i] >= offset && h_vis_pos[i] < offset + chunk) {
            if (first_idx < 0) first_idx = i;
            rel_vis_pos.push_back(h_vis_pos[i] - offset);
          }
        }
        chunk_n_vis = static_cast<int>(rel_vis_pos.size());
        if (chunk_n_vis > 0) {
          chunk_vis_emb =
              vis_embeds + static_cast<size_t>(first_idx) * kHidden;
          DSV41_CUDA_CHECK(cudaMemcpyAsync(
              vision_pos_dev_, rel_vis_pos.data(),
              static_cast<size_t>(chunk_n_vis) * sizeof(int),
              cudaMemcpyHostToDevice, stream_));
        }
      }

      // Fused GEMM-publish Lamport epilogue is only valid for decode/verify
      // M<=8; 512-token prefill uses the plain single-barrier all_reduce.
      const bool fast_lam = (tp_world_ > 1 && chunk <= K::kDecodeMaxM);
      const bool has_eng = (engram_ && engram_->tables_loaded());
      bf16* h_cur = d_h_a_;
      bf16* h_alt = d_h_b_;
      float* pre_cur = d_pre_mix_;
      float* pre_next = mhc_ws_.pre;

      run_embed_and_expand(chunk, d_ids_, chunk_vis_emb,
                           chunk_n_vis > 0 ? vision_pos_dev_ : nullptr,
                           chunk_n_vis, fast_lam);
      for (int L = 0; L < kLayers; ++L) {
        // Wave 162 Tier 1B: Sub-2ms inter-layer atomic abort inside prefill!
        // Single-GPU polls every 4 layers; TP>1 uses lockstep host barrier
        // every 8 layers so all shards abort together with zero deadlock.
        if (L > 0) {
          if (tp_world_ == 1 && (L & 3) == 0 && abort_cb && abort_cb()) {
            DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (pf_fut.valid()) {
              try { (void)pf_fut.get(); } catch (...) {}
            }
            throw GenerationAborted("aborted mid-prefill layer " + std::to_string(L));
          } else if (tp_world_ > 1 && tp_abort_sync != nullptr && (L & 7) == 0 &&
                     tp_abort_sync->check_and_sync(tp_rank_, tp_world_, abort_cb)) {
            DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (pf_fut.valid()) {
              try { (void)pf_fut.get(); } catch (...) {}
            }
            throw GenerationAborted("aborted mid-TP-prefill layer " + std::to_string(L));
          }
        }
        run_backbone_layer_pre_attn(L, chunk, pos_cursor, has_eng, h_cur,
                                    pre_cur, pre_next);
        run_backbone_layer_comp_and_indexer(L, chunk, pos_cursor);
        run_backbone_layer_post_idx_and_moe(L, chunk, h_cur, h_alt, pre_cur,
                                            pre_next, fast_lam);
      }
      // All engram device reads (layers 1 & 14) are enqueued on stream_; let
      // the next chunk's H2D overwrite the staging buffer only after this.
      if (pf_eng) {
        DSV41_CUDA_CHECK(cudaEventRecord(pf_gpu_done_ev_, stream_));
      }

      if (inject_dspark_ctx && enable_dspark_ && weights_->dspark.loaded) {
        dspark_inject_context(pos_cursor, chunk);
      }

      const bool is_last_chunk = (offset + chunk >= total_m);
      if (is_last_chunk && compute_last_logits) {
        // Compute logits for the last token of the prompt only.
        K::launch_dsv41_bf16_linear_f32(
            d_x_ + static_cast<size_t>(chunk - 1) * kHidden, kHidden,
            reinterpret_cast<const bf16*>(weights_->global.head_weight),
            d_logits_shard_, vocab_loc_, 1, vocab_loc_, kHidden, stream_);
        K::launch_dsv41_tp_sample_logits(
            d_logits_shard_, d_sampled_tokens_, 1, vocab_start_, vocab_loc_,
            sampling.temperature, sampling.min_p, sampling.seed,
            pos_cursor + chunk - 1, mbox_, dspark_scratch_, stream_);
      }

      pos_cursor += chunk;
      offset += chunk;
      ++pf_idx;
      if (pf_eng && offset < total_m) {
        const int next_chunk = std::min(kMaxPrefillChunk, total_m - offset);
        launch_pf_cpu(pf_idx, offset, pos_cursor, next_chunk);
      }
    }
    cur_pos_ = pos_cursor;
    if (out_engram_ms) *out_engram_ms = eng_ms_acc;
  }

  // ---- DSpark k=5 Markov Speculative Drafter (mtp.0..2) ---------------------

  // Body of DSpark context injection (100% static for fixed `eff_count`, captured
  // into `dspark_inject_graphs_[0..5]` for decode commit_len=1..6!).
  void run_dspark_inject_body(const bf16* mh_ptr, int eff_count) {
    const auto& ds = weights_->dspark;
    // main_x = main_norm(main_proj(main_hidden))  ([eff_count, 15360] -> [eff_count, 5120])
    K::launch_dsv41_mxfp8_gemm(mh_ptr, 3 * kHidden, ds.main_proj,
                               d_y_tmp_, kHidden, eff_count, dense_ws_, stream_);
    K::launch_dsv41_rmsnorm(d_y_tmp_, reinterpret_cast<const bf16*>(ds.main_norm),
                            kRmsNormEps, d_main_x_, eff_count, kHidden, stream_);

    for (int ml = 0; ml < kDsparkLayers; ++ml) {
      const auto& mlw = ds.layers[static_cast<size_t>(ml)];
      K::launch_dsv41_mxfp8_gemm(d_main_x_, kHidden, mlw.wqa_wkv, d_qkv_,
                                 kQLoraRank + kHeadDim, eff_count, dense_ws_,
                                 stream_);
      K::launch_dsv41_kv_norm_rope_insert(
          d_qkv_ + kQLoraRank, kQLoraRank + kHeadDim,
          reinterpret_cast<const bf16*>(mlw.kv_norm), kRmsNormEps,
          dspark_swa_ + static_cast<size_t>(ml) * kDsparkSwaSlots, d_swa_slots_,
          d_positions_, cos_sin_base_, eff_count, stream_);
    }
  }

  // Project captured target hidden states d_main_hidden_[0..count-1] into all 3
  // DSpark layers' SWA-128 context rings at positions [ctx_start_pos..+count-1].
  // When count > 128 (long prefill chunks), slice to ONLY the last 128 tokens so
  // concurrent threads never race on overlapping `pos % 128` ring slots!
  void dspark_inject_context(int ctx_start_pos, int count) {
    if (!weights_->dspark.loaded || count <= 0) return;
    const int skip = (count > kSwaWindow) ? (count - kSwaWindow) : 0;
    const int eff_count = count - skip;
    const int eff_start = ctx_start_pos + skip;
    const bf16* mh_ptr =
        d_main_hidden_ + static_cast<size_t>(skip) * (3 * kHidden);

    dsv41_dspark_ctx_meta_kernel<<<1, eff_count, 0, stream_>>>(
        eff_start, rope_offset_, eff_count, d_positions_, d_swa_slots_);

    if (use_cuda_graph_ && skip == 0 && eff_count >= 1 &&
        eff_count <= kDsparkVerifyWidth) {
      const int idx = eff_count - 1;
      if (dspark_inject_execs_[idx] == nullptr) {
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        DSV41_CUDA_CHECK(
            cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        run_dspark_inject_body(d_main_hidden_, eff_count);
        DSV41_CUDA_CHECK(
            cudaStreamEndCapture(stream_, &dspark_inject_graphs_[idx]));
        DSV41_CUDA_CHECK(cudaGraphInstantiate(&dspark_inject_execs_[idx],
                                              dspark_inject_graphs_[idx],
                                              nullptr, nullptr, 0));
      }
      DSV41_CUDA_CHECK(cudaGraphLaunch(dspark_inject_execs_[idx], stream_));
      return;
    }
    run_dspark_inject_body(mh_ptr, eff_count);
  }

  void ensure_dspark_inject_graphs() {
    if (!use_cuda_graph_ || !weights_->dspark.loaded) return;
    bool any_missing = false;
    for (int i = 0; i < kDsparkVerifyWidth; ++i) {
      if (dspark_inject_execs_[i] == nullptr) any_missing = true;
    }
    if (!any_missing) return;
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int c = 1; c <= kDsparkVerifyWidth; ++c) {
      const int idx = c - 1;
      if (dspark_inject_execs_[idx] != nullptr) continue;
      DSV41_CUDA_CHECK(
          cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      run_dspark_inject_body(d_main_hidden_, c);
      DSV41_CUDA_CHECK(
          cudaStreamEndCapture(stream_, &dspark_inject_graphs_[idx]));
      DSV41_CUDA_CHECK(cudaGraphInstantiate(&dspark_inject_execs_[idx],
                                            dspark_inject_graphs_[idx],
                                            nullptr, nullptr, 0));
    }
  }

  // Run the 3 DSpark layers + final norm + lm_head on the 5 draft tokens
  // (double-buffered pre_mix -> zero D2D copies; optionally fused with greedy
  // 5-step Markov head inside a single CUDA Graph!).
  void run_dspark_body_and_base_logits(bool include_greedy_markov = false) {
    const auto& ds = weights_->dspark;
    constexpr int B = kDsparkBlockSize;  // 5
    const bool fast_lam = (tp_world_ > 1);
    constexpr float kSoftmaxScale = 0.04419417382415922f;

    bf16* h_cur = d_h_a_;
    bf16* h_alt = d_h_b_;
    float* pre_cur = d_pre_mix_;
    float* pre_next = mhc_ws_.pre;

    // Embed 5 draft tokens [anchor, 128799, 128799, 128799, 128799].
    if (tp_world_ == 1) {
      K::launch_dsv41_embed_expand_hc(
          d_dspark_ids_,
          reinterpret_cast<const bf16*>(weights_->global.embed_weight), h_cur,
          pre_cur, B, vocab_start_, vocab_loc_, stream_);
    } else {
      dsv41_embed_lookup_partial_kernel<<<B, 320, 0, stream_>>>(
          d_dspark_ids_,
          reinterpret_cast<const bf16*>(weights_->global.embed_weight),
          d_embed_tmp_, B, vocab_start_, vocab_loc_);
      K::launch_dsv41_lamport_publish(d_embed_tmp_, B, mbox_, stream_,
                                      /*enable_pdl=*/false);
      dsv41_lamport_collect_plain_bf16_kernel<<<B, 320, 0, stream_>>>(
          mbox_, d_embed_tmp_, B);
      dsv41_expand_hc_identity_kernel<<<B, 320, 0, stream_>>>(
          d_embed_tmp_, h_cur, pre_cur, B);
    }

    for (int ml = 0; ml < kDsparkLayers; ++ml) {
      const auto& mlw = ds.layers[static_cast<size_t>(ml)];
      K::SwaKvRecord* layer_swa =
          dspark_swa_ + static_cast<size_t>(ml) * kDsparkSwaSlots;

      // Attention sub-block (SWA-128 context + 5 draft tokens bidirectional).
      DSV41_CUDA_CHECK(cudaEventRecord(main_to_mhc_ev_, stream_));
      DSV41_CUDA_CHECK(cudaStreamWaitEvent(mhc_stream_, main_to_mhc_ev_, 0));
      K::MhcWorkspace mws = mhc_ws_;
      mws.pre = pre_next;
      K::launch_dsv41_hc_mixes(h_cur, mlw.hc_attn_fn, mlw.hc_attn_scale,
                               mlw.hc_attn_base, B, kRmsNormEps, kHcEps,
                               kHcSinkhornIters, mws, mhc_stream_);
      DSV41_CUDA_CHECK(cudaEventRecord(mhc_to_main_ev_, mhc_stream_));

      K::launch_dsv41_hc_pre_rmsnorm(
          h_cur, pre_cur, reinterpret_cast<const bf16*>(mlw.attn_norm),
          kRmsNormEps, d_x_, nullptr, B, stream_);
      K::launch_dsv41_mxfp8_gemm(d_x_, kHidden, mlw.wqa_wkv, d_qkv_,
                                 kQLoraRank + kHeadDim, B, dense_ws_, stream_);
      K::launch_dsv41_qkv_norm_rope_insert(
          d_qkv_, kQLoraRank + kHeadDim, d_qr_, kQLoraRank,
          reinterpret_cast<const bf16*>(mlw.q_norm),
          reinterpret_cast<const bf16*>(mlw.kv_norm), kRmsNormEps, layer_swa,
          d_dspark_swa_slots_, d_dspark_pos_, cos_sin_base_, B, stream_);
      K::launch_dsv41_mxfp8_gemm_q_rope(
          d_qr_, kQLoraRank, mlw.wq_b, d_q_, n_heads_loc_ * kHeadDim, B,
          d_dspark_pos_, cos_sin_base_, n_heads_loc_, dense_ws_, stream_);

      if (n_heads_loc_ <= 16) {
        K::launch_dsv41_sparse_mla(
            d_q_, layer_swa, d_dspark_swa_idx_, kDsparkSwaSlots, nullptr,
            nullptr, 0, mlw.attn_sink, kSoftmaxScale, d_dspark_pos_,
            cos_sin_base_, d_attn_out_, B, n_heads_loc_, mla_ws_, stream_,
            /*apply_inv_rope=*/true);
      } else {
        for (int h0 = 0; h0 < n_heads_loc_; h0 += 16) {
          const int nh = std::min(16, n_heads_loc_ - h0);
          dsv41_slice_heads_kernel<<<dim3(B, nh, 1), 64, 0, stream_>>>(
              d_q_, d_q_slice16_, B, n_heads_loc_, h0, nh);
          K::launch_dsv41_sparse_mla(
              d_q_slice16_, layer_swa, d_dspark_swa_idx_, kDsparkSwaSlots,
              nullptr, nullptr, 0, mlw.attn_sink + h0, kSoftmaxScale,
              d_dspark_pos_, cos_sin_base_, d_o_slice16_, B, nh, mla_ws_,
              stream_, /*apply_inv_rope=*/true);
          dsv41_unslice_heads_kernel<<<dim3(B, nh, 1), 64, 0, stream_>>>(
              d_o_slice16_, d_attn_out_, B, n_heads_loc_, h0, nh);
        }
      }

      K::launch_dsv41_mxfp8_gemm(
          d_attn_out_, n_heads_loc_ * kHeadDim, mlw.wo_a, d_wo_a_out_,
          o_groups_loc_ * kOLoraRank, B, dense_ws_, stream_,
          /*n_group=*/kOLoraRank, /*x_gstride=*/8 * kHeadDim);

      if (fast_lam) {
        K::launch_dsv41_mxfp8_gemm(
            d_wo_a_out_, o_groups_loc_ * kOLoraRank, mlw.wo_b, d_y_tmp_,
            kHidden, B, dense_ws_, stream_, 0, 0, /*publish_mbox=*/&mbox_);
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
        K::launch_dsv41_lamport_collect_mhc_rmsnorm(
            mbox_, h_cur, mhc_ws_.post, mhc_ws_.comb, pre_next,
            reinterpret_cast<const bf16*>(mlw.ffn_norm), kRmsNormEps, h_alt,
            d_x_, B, /*residual_only=*/false, stream_);
        std::swap(h_cur, h_alt);
      } else {
        K::launch_dsv41_mxfp8_gemm(d_wo_a_out_, o_groups_loc_ * kOLoraRank,
                                   mlw.wo_b, d_y_tmp_, kHidden, B, dense_ws_,
                                   stream_);
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
        K::launch_dsv41_hc_post(d_y_tmp_, h_cur, mhc_ws_.post, mhc_ws_.comb,
                                h_alt, B, stream_);
        std::swap(h_cur, h_alt);
        K::launch_dsv41_hc_pre_rmsnorm(
            h_cur, pre_next, reinterpret_cast<const bf16*>(mlw.ffn_norm),
            kRmsNormEps, d_x_, nullptr, B, stream_);
      }
      std::swap(pre_cur, pre_next);

      // MoE sub-block (128 experts, Top-3, routed_scaling=1.5, no VL bias).
      DSV41_CUDA_CHECK(cudaEventRecord(main_to_mhc_ev_, stream_));
      DSV41_CUDA_CHECK(cudaStreamWaitEvent(mhc_stream_, main_to_mhc_ev_, 0));
      mws.pre = pre_next;
      K::launch_dsv41_hc_mixes(h_cur, mlw.hc_ffn_fn, mlw.hc_ffn_scale,
                               mlw.hc_ffn_base, B, kRmsNormEps, kHcEps,
                               kHcSinkhornIters, mws, mhc_stream_);
      DSV41_CUDA_CHECK(cudaEventRecord(mhc_to_main_ev_, mhc_stream_));

      K::launch_dsv41_shared_mlp(d_x_, mlw.shared_w13, mlw.shared_w2,
                                 moe_ws_.shared_inter, moe_ws_.shared_out, B,
                                 kSwigluLimit, dense_ws_, stream_);
      K::launch_dsv41_moe_route(
          d_x_, reinterpret_cast<const bf16*>(mlw.gate_weight), mlw.gate_bias,
          nullptr, nullptr, B, kDsparkExperts, kDsparkTopK,
          kRoutedScalingFactor, moe_ws_, stream_);

      const bool is_last_ml = (ml + 1 == kDsparkLayers);
      if (fast_lam) {
        K::launch_dsv41_moe_routed(d_x_, mlw.routed_experts, moe_ws_.shared_out,
                                   d_y_tmp_, B, kDsparkTopK, kSwigluLimit,
                                   moe_ws_, stream_, /*publish_mbox=*/&mbox_);
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
        if (is_last_ml && include_greedy_markov) {
          // Fuse last DSpark Lamport AR + mHC post + collapse + mtp.2.norm!
          K::launch_dsv41_lamport_collect_mhc_rmsnorm(
              mbox_, h_cur, mhc_ws_.post, mhc_ws_.comb, pre_next,
              reinterpret_cast<const bf16*>(ds.final_norm), kRmsNormEps, h_alt,
              d_dspark_norm_, B, /*residual_only=*/false, stream_);
        } else {
          K::launch_dsv41_lamport_collect_mhc_rmsnorm(
              mbox_, h_cur, mhc_ws_.post, mhc_ws_.comb, nullptr, nullptr,
              kRmsNormEps, h_alt, nullptr, B, /*residual_only=*/true, stream_);
        }
        std::swap(h_cur, h_alt);
      } else {
        K::launch_dsv41_moe_routed(d_x_, mlw.routed_experts, moe_ws_.shared_out,
                                   d_y_tmp_, B, kDsparkTopK, kSwigluLimit,
                                   moe_ws_, stream_);
        DSV41_CUDA_CHECK(cudaStreamWaitEvent(stream_, mhc_to_main_ev_, 0));
        K::launch_dsv41_hc_post(d_y_tmp_, h_cur, mhc_ws_.post, mhc_ws_.comb,
                                h_alt, B, stream_);
        std::swap(h_cur, h_alt);
      }
      std::swap(pre_cur, pre_next);
    }

    if (!(fast_lam && include_greedy_markov)) {
      K::launch_dsv41_hc_pre_rmsnorm(
          h_cur, pre_cur, reinterpret_cast<const bf16*>(ds.final_norm),
          kRmsNormEps, d_dspark_norm_, d_dspark_prenorm_, B, stream_);
    }
    K::launch_dsv41_bf16_linear_f32(
        d_dspark_norm_, kHidden,
        reinterpret_cast<const bf16*>(weights_->global.head_weight),
        d_logits_shard_, vocab_loc_, B, vocab_loc_, kHidden, stream_);

    if (include_greedy_markov) {
      K::launch_dsv41_dspark_markov_5step(
          d_logits_shard_, reinterpret_cast<const bf16*>(ds.markov_embed),
          reinterpret_cast<const bf16*>(ds.markov_head), d_dspark_anchor_,
          d_draft_tokens_, nullptr, nullptr, kDsparkBlockSize, vocab_start_,
          vocab_loc_, /*temperature=*/0.0f, /*seed=*/0, /*step_pos=*/0, mbox_,
          dspark_scratch_, stream_);
    }
  }

  void ensure_dspark_graph(bool capture_greedy_markov) {
    if (dspark_graph_exec_ != nullptr &&
        dspark_graph_greedy_ == capture_greedy_markov) {
      return;
    }
    if (dspark_graph_exec_) {
      cudaGraphExecDestroy(dspark_graph_exec_);
      dspark_graph_exec_ = nullptr;
    }
    if (dspark_graph_) {
      cudaGraphDestroy(dspark_graph_);
      dspark_graph_ = nullptr;
    }
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(mhc_stream_));
    DSV41_CUDA_CHECK(
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
    run_dspark_body_and_base_logits(capture_greedy_markov);
    DSV41_CUDA_CHECK(cudaStreamEndCapture(stream_, &dspark_graph_));
    DSV41_CUDA_CHECK(cudaGraphInstantiate(&dspark_graph_exec_, dspark_graph_,
                                          nullptr, nullptr, 0));
    dspark_graph_greedy_ = capture_greedy_markov;
  }

  // Run DSpark k=5 draft step, producing 6 verify tokens `[anchor, d1..d5]` in
  // `d_draft_tokens_` (optionally copied to `h_pinned_draft_[0..5]` and synced).
  void run_dspark_draft(int anchor_tok, int anchor_pos,
                        const SamplingOptions& sampling,
                        bool copy_to_host = true, bool sync_host = true) {
    const auto& ds = weights_->dspark;
    const bool greedy = (sampling.temperature <= 0.0f);
    dsv41_dspark_prep_fixed133_kernel<<<1, 256, 0, stream_>>>(
        anchor_tok, d_dspark_anchor_, anchor_pos, rope_offset_, kDsparkBlockSize,
        kDsparkNoiseTokenId, d_dspark_ids_, d_dspark_pos_, d_dspark_swa_slots_,
        d_dspark_swa_idx_);

    if (use_cuda_graph_) {
      ensure_dspark_graph(greedy);
      DSV41_CUDA_CHECK(cudaGraphLaunch(dspark_graph_exec_, stream_));
      if (!greedy) {
        K::launch_dsv41_dspark_markov_5step(
            d_logits_shard_, reinterpret_cast<const bf16*>(ds.markov_embed),
            reinterpret_cast<const bf16*>(ds.markov_head), d_dspark_anchor_,
            d_draft_tokens_, nullptr, dspark_scratch_.markov_embeds,
            kDsparkBlockSize, vocab_start_, vocab_loc_, sampling.temperature,
            sampling.seed, anchor_pos + 1, mbox_, dspark_scratch_, stream_);
      }
    } else {
      run_dspark_body_and_base_logits(/*include_greedy_markov=*/greedy);
      if (!greedy) {
        K::launch_dsv41_dspark_markov_5step(
            d_logits_shard_, reinterpret_cast<const bf16*>(ds.markov_embed),
            reinterpret_cast<const bf16*>(ds.markov_head), d_dspark_anchor_,
            d_draft_tokens_, nullptr, dspark_scratch_.markov_embeds,
            kDsparkBlockSize, vocab_start_, vocab_loc_, sampling.temperature,
            sampling.seed, anchor_pos + 1, mbox_, dspark_scratch_, stream_);
      }
    }

    if (copy_to_host) {
      DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_draft_, d_draft_tokens_,
                                       kDsparkVerifyWidth * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
    }
    if (sync_host) {
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
  }

  // Finalize M=6 speculative verify state and inject committed tokens into DSpark SWA:
  //   - Backbone SWA ring has 1024 slots (> 128 + 6), so ZERO SWA backup or restore!
  //   - Ratio=2 compressor carry state is only needed when `(anchor_pos + commit_len)`
  //     is odd and `commit_len < 6`: O(1) 3-block copy of `row = commit_len - 1`!
  void finalize_verify_state(int anchor_pos, int commit_len) {
    if (commit_len < kDsparkVerifyWidth && (((anchor_pos + commit_len) & 1) == 1)) {
      dsv41_set_comp_carry_kernel<<<3, kHeadDim, 0, stream_>>>(
          d_comp_kv_raw_[0], d_comp_kv_raw_[1], d_comp_kv_raw_[2],
          d_comp_sc_raw_[0], d_comp_sc_raw_[1], d_comp_sc_raw_[2],
          comp_kv_state_, comp_sc_state_, commit_len - 1);
    }
    // Inject ONLY the committed tokens' captured hidden states into DSpark SWA!
    if (enable_dspark_ && weights_->dspark.loaded) {
      dspark_inject_context(anchor_pos, commit_len);
    }
    cur_pos_ = anchor_pos + commit_len;
  }

  // Single-GPU decode loop (used when tp_world == 1).
  void run_decode_loop_single(int first_tok, int max_new_tokens, bool use_dspark,
                              GenResult& res, const TokenCallback& on_token,
                              const AbortCallback& abort_cb,
                              const SamplingOptions& sampling,
                              const std::string* live_sid = nullptr,
                              const Engine::LiveFrameCallback& on_live_frame = nullptr) {
    if (max_new_tokens <= 0) return;
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before first decode token");
    }
    int cur_tok = first_tok;
    res.ids.push_back(cur_tok);
    if (cur_tok != kEosId && on_token && !on_token(cur_tok)) {
      throw GenerationAborted("aborted by stream callback on first token");
    }
    if (cur_tok == kEosId || static_cast<int>(res.ids.size()) >= max_new_tokens) {
      return;
    }

    const bool can_dspark = use_dspark && enable_dspark_ &&
                            weights_->dspark.loaded &&
                            sampling.temperature <= 0.0f;
    const bool has_eng = (engram_ && engram_->tables_loaded());
    const bool greedy = (sampling.temperature <= 0.0f);
    init_text_decode_masks(can_dspark ? kDsparkVerifyWidth : 1);

    if (use_cuda_graph_) {
      if (can_dspark) {
        ensure_segmented_graph(graph_m6_, kDsparkVerifyWidth, greedy);
        ensure_dspark_graph(greedy);
        ensure_dspark_inject_graphs();
      } else {
        ensure_segmented_graph(graph_m1_, 1, greedy);
      }
    }

    const auto t_dec = std::chrono::steady_clock::now();
    bool draft_ready = false;
    if (can_dspark && cur_pos_ + kDsparkVerifyWidth < max_seq_ &&
        cur_pos_ + rope_offset_ + kDsparkVerifyWidth < rope_max_pos_) {
      run_dspark_draft(cur_tok, cur_pos_, sampling, /*copy_to_host=*/true,
                       /*sync_host=*/true);
      draft_ready = true;
    }

    while (static_cast<int>(res.ids.size()) < max_new_tokens) {
      if (abort_cb && abort_cb()) {
        throw GenerationAborted("aborted during decode");
      }
      if (cur_pos_ + kDsparkVerifyWidth >= max_seq_ ||
          cur_pos_ + rope_offset_ + kDsparkVerifyWidth >= rope_max_pos_) {
        break;
      }

      // Full-duplex mid-decode live video frame injection!
      if (live_sid != nullptr && res.decode_steps >= 1 &&
          has_live_frame_.load(std::memory_order_acquire)) {
        PendingLiveVisualFrame live_f;
        if (take_pending_live_frame(*live_sid, live_f)) {
          int next_tok = -1;
          if (inject_live_frame_mid_decode_single(*live_sid, cur_tok, live_f,
                                                  can_dspark, sampling, next_tok) &&
              next_tok >= 0) {
            init_text_decode_masks(can_dspark ? kDsparkVerifyWidth : 1);
            if (on_live_frame) {
              on_live_frame(visual_sessions_.at(*live_sid).stats);
            }
            cur_tok = next_tok;
            res.ids.push_back(cur_tok);
            ++res.decode_steps;
            draft_ready = false;
            if (cur_tok == kEosId) break;
            if (on_token && !on_token(cur_tok)) {
              throw GenerationAborted("aborted by callback after live frame");
            }
            if (can_dspark && cur_pos_ + kDsparkVerifyWidth < max_seq_ &&
                cur_pos_ + rope_offset_ + kDsparkVerifyWidth < rope_max_pos_) {
              run_dspark_draft(cur_tok, cur_pos_, sampling, true, true);
              draft_ready = true;
            }
            continue;
          }
        }
      }

      if (!can_dspark) {
        const int pos = cur_pos_;
        DSV41_CUDA_CHECK(cudaMemcpyAsync(d_ids_, &cur_tok, sizeof(int),
                                         cudaMemcpyHostToDevice, stream_));
        if (use_cuda_graph_) {
          launch_decode_seg0(1, pos, greedy);
          if (has_eng) {
            res.engram_h2d_ms +=
                prefetch_engram_async(&cur_tok, nullptr, pos, 1,
                                      /*record_history=*/true);
          }
          launch_decode_seg1_to_9(1, pos, has_eng, sampling, pos, false);
        } else {
          res.engram_h2d_ms +=
              prefetch_engram_async(&cur_tok, nullptr, pos, 1,
                                    /*record_history=*/true);
          forward_decode_or_verify(1, pos, has_eng, sampling, pos);
        }
        DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                         sizeof(int), cudaMemcpyDeviceToHost,
                                         stream_));
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_pos_ = pos + 1;
        cur_tok = h_pinned_out_[0];
        res.ids.push_back(cur_tok);
        ++res.decode_steps;
        if (cur_tok == kEosId) break;
        if (on_token && !on_token(cur_tok)) {
          res.decode_ms = ms_since(t_dec);
          res.peak_bytes = peak_bytes_;
          throw GenerationAborted("aborted by stream callback during m=1 decode");
        }
      } else {
        const int anchor_pos = cur_pos_;
        if (!draft_ready) {
          run_dspark_draft(cur_tok, anchor_pos, sampling, true, true);
          draft_ready = true;
        }
        if (use_cuda_graph_) {
          // Kick off Seg 0 (Embed + L0) BEFORE CPU Engram gather so 100% of CPU
          // lookup + H2D DMA hides behind L0 (~210 us GPU)!
          launch_decode_seg0(kDsparkVerifyWidth, anchor_pos, greedy);
          if (has_eng) {
            res.engram_h2d_ms += prefetch_engram_async(
                h_pinned_draft_, nullptr, anchor_pos, kDsparkVerifyWidth,
                /*record_history=*/false);
          }
          launch_decode_seg1_to_9(kDsparkVerifyWidth, anchor_pos, has_eng,
                                  sampling, anchor_pos,
                                  /*run_greedy_verify_if_m6=*/true);
        } else {
          res.engram_h2d_ms += prefetch_engram_async(
              h_pinned_draft_, nullptr, anchor_pos, kDsparkVerifyWidth,
              /*record_history=*/false);
          forward_decode_or_verify(kDsparkVerifyWidth, anchor_pos, has_eng,
                                   sampling, anchor_pos,
                                   /*run_greedy_verify_if_m6=*/true);
        }
        DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_accepted_out_,
                                         kDsparkVerifyWidth * sizeof(int),
                                         cudaMemcpyDeviceToHost, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_ + kDsparkVerifyWidth,
                                         d_num_accepted_, sizeof(int),
                                         cudaMemcpyDeviceToHost, stream_));
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));

        const int n_acc =
            std::clamp(h_pinned_out_[kDsparkVerifyWidth], 0, kDsparkBlockSize);
        const int commit_len = n_acc + 1;
        ++res.mtp_rounds;
        res.mtp_accepted += n_acc;

        bool hit_eos = false;
        bool cb_abort = false;
        int emitted_in_step = 0;
        for (int k = 0; k < commit_len; ++k) {
          if (static_cast<int>(res.ids.size()) >= max_new_tokens) break;
          const int tok = h_pinned_out_[k];
          res.ids.push_back(tok);
          ++res.decode_steps;
          ++emitted_in_step;
          if (tok == kEosId) {
            hit_eos = true;
            break;
          }
          if (on_token && !on_token(tok)) {
            cb_abort = true;
            break;
          }
        }
        const int actual_commit = std::min(commit_len, emitted_in_step);
        if (actual_commit > 0) {
          // Record ONLY the actually committed tokens in Engram history & GPU KV
          // so early stops (e.g. thinking_capped / hit_eos mid-draft) keep GPU
          // cur_pos_ in bit-exact lockstep with visual_shared ctrl!
          if (engram_session_) {
            engram_hist_ids_.resize(
                static_cast<size_t>(anchor_pos + actual_commit), kPadId);
            engram_hist_mask_.resize(
                static_cast<size_t>(anchor_pos + actual_commit), 1);
            for (int k = 0; k < actual_commit; ++k) {
              engram_hist_ids_[static_cast<size_t>(anchor_pos + k)] =
                  h_pinned_draft_[k];
              engram_hist_mask_[static_cast<size_t>(anchor_pos + k)] = 1;
            }
          }
          cur_tok = h_pinned_out_[actual_commit - 1];
          const int next_pos = anchor_pos + actual_commit;
          const bool continue_decode =
              !hit_eos && !cb_abort &&
              static_cast<int>(res.ids.size()) < max_new_tokens &&
              (next_pos + kDsparkVerifyWidth < max_seq_) &&
              !(abort_cb && abort_cb());

          // Fused finalize + next draft on the same stream (zero idle gap!).
          finalize_verify_state(anchor_pos, actual_commit);
          if (continue_decode) {
            run_dspark_draft(cur_tok, next_pos, sampling, true, true);
            draft_ready = true;
          } else {
            draft_ready = false;
            DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
          }
        } else {
          draft_ready = false;
        }
        if (cb_abort) {
          res.decode_ms = ms_since(t_dec);
          res.peak_bytes = peak_bytes_;
          throw GenerationAborted("aborted by stream callback during DSpark");
        }
        if (hit_eos) break;
      }
    }
    res.decode_ms = ms_since(t_dec);
    res.peak_bytes = peak_bytes_;
  }

  // ---- Snapshot / Restore / Compaction (PrefixCache & visual_shared) --------

  void snapshot_live_kv_into(Dsv41KvSnapshot& snap, int len, bool save_dspark,
                             bool to_host) {
    snap.release();
    snap.len = len;
    snap.rope_offset = rope_offset_;
    snap.has_dspark = save_dspark && enable_dspark_ && weights_->dspark.loaded;
    snap.host_pinned = to_host;
    snap.engram_history_ids = engram_hist_ids_;
    snap.engram_history_mask = engram_hist_mask_;
    const cudaMemcpyKind kind =
        to_host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;

    auto alloc_buf = [to_host](auto*& ptr, size_t bytes) -> size_t {
      if (bytes == 0) return 0;
      if (to_host) DSV41_CUDA_CHECK(cudaMallocHost(&ptr, bytes));
      else DSV41_CUDA_CHECK(cudaMalloc(&ptr, bytes));
      return bytes;
    };

    size_t tot = 0;
    const size_t swa_bytes =
        static_cast<size_t>(kLayers) * kSwaRingSlots * sizeof(K::SwaKvRecord);
    tot += alloc_buf(snap.swa, swa_bytes);
    DSV41_CUDA_CHECK(cudaMemcpyAsync(snap.swa, swa_cache_, swa_bytes, kind, stream_));

    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      const int ratio = (s < 3) ? 2 : 1;
      const int clen = len / ratio;
      snap.comp_len[s] = clen;
      if (clen > 0) {
        const size_t cb = static_cast<size_t>(clen) * sizeof(K::CompKvRecord);
        const size_t fb = static_cast<size_t>(clen) * kIndexHeadDim;
        const size_t sb = static_cast<size_t>(clen) * sizeof(float);
        tot += alloc_buf(snap.comp_kv[s], cb);
        tot += alloc_buf(snap.idx_k_fp8[s], fb);
        tot += alloc_buf(snap.idx_k_scale[s], sb);
        DSV41_CUDA_CHECK(
            cudaMemcpyAsync(snap.comp_kv[s], comp_kv_[s], cb, kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            snap.idx_k_fp8[s], idx_k_cache_[s].k_fp8, fb, kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            snap.idx_k_scale[s], idx_k_cache_[s].k_scale, sb, kind, stream_));
      }
    }

    const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
    tot += alloc_buf(snap.comp_kv_state, st_bytes);
    tot += alloc_buf(snap.comp_sc_state, st_bytes);
    DSV41_CUDA_CHECK(
        cudaMemcpyAsync(snap.comp_kv_state, comp_kv_state_, st_bytes, kind, stream_));
    DSV41_CUDA_CHECK(
        cudaMemcpyAsync(snap.comp_sc_state, comp_sc_state_, st_bytes, kind, stream_));

    if (snap.has_dspark) {
      const size_t ds_bytes =
          static_cast<size_t>(kDsparkLayers) * kDsparkSwaSlots * sizeof(K::SwaKvRecord);
      tot += alloc_buf(snap.dspark_swa, ds_bytes);
      DSV41_CUDA_CHECK(
          cudaMemcpyAsync(snap.dspark_swa, dspark_swa_, ds_bytes, kind, stream_));
    }
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    snap.total_bytes = tot;
  }

  void restore_live_kv_from(const Dsv41KvSnapshot& snap) {
    const cudaMemcpyKind kind =
        snap.host_pinned ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    const size_t swa_bytes =
        static_cast<size_t>(kLayers) * kSwaRingSlots * sizeof(K::SwaKvRecord);
    if (snap.swa) {
      DSV41_CUDA_CHECK(
          cudaMemcpyAsync(swa_cache_, snap.swa, swa_bytes, kind, stream_));
    }
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      const int clen = snap.comp_len[s];
      if (clen > 0 && snap.comp_kv[s]) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            comp_kv_[s], snap.comp_kv[s],
            static_cast<size_t>(clen) * sizeof(K::CompKvRecord), kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_fp8, snap.idx_k_fp8[s],
            static_cast<size_t>(clen) * kIndexHeadDim, kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_scale, snap.idx_k_scale[s],
            static_cast<size_t>(clen) * sizeof(float), kind, stream_));
      }
    }
    const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
    if (snap.comp_kv_state) {
      DSV41_CUDA_CHECK(cudaMemcpyAsync(comp_kv_state_, snap.comp_kv_state,
                                       st_bytes, kind, stream_));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(comp_sc_state_, snap.comp_sc_state,
                                       st_bytes, kind, stream_));
    }
    if (snap.has_dspark && snap.dspark_swa) {
      const size_t ds_bytes =
          static_cast<size_t>(kDsparkLayers) * kDsparkSwaSlots * sizeof(K::SwaKvRecord);
      DSV41_CUDA_CHECK(
          cudaMemcpyAsync(dspark_swa_, snap.dspark_swa, ds_bytes, kind, stream_));
    }
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = snap.len;
    rope_offset_ = snap.rope_offset;

    // Replay compacted Engram history into EngramHashSession cleanly.
    engram_hist_ids_ = snap.engram_history_ids;
    engram_hist_mask_ = snap.engram_history_mask;
    if (engram_session_) {
      engram_session_->reset();
      if (!engram_hist_ids_.empty()) {
        std::vector<int64_t> dummy(
            engram_hist_ids_.size() *
            static_cast<size_t>(engram_session_->num_layers() *
                                engram_session_->num_hash_cols()));
        engram_session_->hash_tokens(
            engram_hist_ids_.data(), static_cast<int>(engram_hist_ids_.size()), 0,
            engram_hist_mask_.empty() ? nullptr : engram_hist_mask_.data(),
            dummy.data());
      }
    }
  }

  // Save O(1) mutable ring/carry state before a committed visual_shared query
  // so an external abort (voice barge-in / client disconnect) rolls GPU KV and
  // Engram history back to exact `base_len` even when no host snapshot exists.
  void save_rollback_tail(bool save_dspark) {
    rollback_rope_offset_ = rope_offset_;
    const size_t swa_bytes =
        static_cast<size_t>(kLayers) * kSwaRingSlots * sizeof(K::SwaKvRecord);
    const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
    if (!d_rollback_swa_) {
      DSV41_CUDA_CHECK(cudaMalloc(&d_rollback_swa_, swa_bytes));
      DSV41_CUDA_CHECK(cudaMalloc(&d_rollback_comp_kv_state_, st_bytes));
      DSV41_CUDA_CHECK(cudaMalloc(&d_rollback_comp_sc_state_, st_bytes));
    }
    if (save_dspark && !d_rollback_dspark_swa_ && enable_dspark_ && weights_ &&
        weights_->dspark.loaded) {
      const size_t ds_bytes = static_cast<size_t>(kDsparkLayers) *
                              kDsparkSwaSlots * sizeof(K::SwaKvRecord);
      DSV41_CUDA_CHECK(cudaMalloc(&d_rollback_dspark_swa_, ds_bytes));
    }
    DSV41_CUDA_CHECK(cudaMemcpyAsync(d_rollback_swa_, swa_cache_, swa_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
    DSV41_CUDA_CHECK(cudaMemcpyAsync(d_rollback_comp_kv_state_, comp_kv_state_,
                                     st_bytes, cudaMemcpyDeviceToDevice, stream_));
    DSV41_CUDA_CHECK(cudaMemcpyAsync(d_rollback_comp_sc_state_, comp_sc_state_,
                                     st_bytes, cudaMemcpyDeviceToDevice, stream_));
    if (save_dspark && d_rollback_dspark_swa_) {
      const size_t ds_bytes = static_cast<size_t>(kDsparkLayers) *
                              kDsparkSwaSlots * sizeof(K::SwaKvRecord);
      DSV41_CUDA_CHECK(cudaMemcpyAsync(d_rollback_dspark_swa_, dspark_swa_,
                                       ds_bytes, cudaMemcpyDeviceToDevice, stream_));
    }
  }

  void rollback_live_kv_to(int base_len, bool restore_dspark) {
    if (d_rollback_swa_) {
      const size_t swa_bytes =
          static_cast<size_t>(kLayers) * kSwaRingSlots * sizeof(K::SwaKvRecord);
      const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
      DSV41_CUDA_CHECK(cudaMemcpyAsync(swa_cache_, d_rollback_swa_, swa_bytes,
                                       cudaMemcpyDeviceToDevice, stream_));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(comp_kv_state_, d_rollback_comp_kv_state_,
                                       st_bytes, cudaMemcpyDeviceToDevice, stream_));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(comp_sc_state_, d_rollback_comp_sc_state_,
                                       st_bytes, cudaMemcpyDeviceToDevice, stream_));
      if (restore_dspark && d_rollback_dspark_swa_) {
        const size_t ds_bytes = static_cast<size_t>(kDsparkLayers) *
                                kDsparkSwaSlots * sizeof(K::SwaKvRecord);
        DSV41_CUDA_CHECK(cudaMemcpyAsync(dspark_swa_, d_rollback_dspark_swa_,
                                         ds_bytes, cudaMemcpyDeviceToDevice, stream_));
      }
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    cur_pos_ = base_len;
    rope_offset_ = rollback_rope_offset_;
    if (static_cast<int>(engram_hist_ids_.size()) > base_len) {
      engram_hist_ids_.resize(static_cast<size_t>(base_len));
    }
    if (static_cast<int>(engram_hist_mask_.size()) > base_len) {
      engram_hist_mask_.resize(static_cast<size_t>(base_len));
    }
    if (engram_session_) {
      engram_session_->reset();
      if (!engram_hist_ids_.empty()) {
        const int n = static_cast<int>(engram_hist_ids_.size());
        const int tail_start = std::max(0, n - 16);
        const int tail_n = n - tail_start;
        std::vector<int64_t> dummy(
            static_cast<size_t>(tail_n) *
            static_cast<size_t>(engram_session_->num_layers() *
                                engram_session_->num_hash_cols()));
        engram_session_->hash_tokens(
            engram_hist_ids_.data() + tail_start, tail_n, tail_start,
            engram_hist_mask_.empty() ? nullptr : engram_hist_mask_.data() + tail_start,
            dummy.data());
      }
    }
  }

  // Physical GPU KV compaction for PR #1 `visual_shared` sliding window.
  void compact_live_kv_with_keep_cols(const std::vector<int>& keep_cols,
                                      int old_len, bool compact_dspark) {
    const int keep_count = static_cast<int>(keep_cols.size());
    if (keep_count <= 0 || keep_count >= old_len) return;
    ensure_compact_scratch(keep_count);

    DSV41_CUDA_CHECK(cudaMemcpyAsync(
        d_keep_cols_, keep_cols.data(),
        static_cast<size_t>(keep_count) * sizeof(int), cudaMemcpyHostToDevice,
        stream_));

    // 1. Compact ratio=1 slot 3 (Layer 20) CompKV + IndexerK directly.
    {
      const int s = 3;
      dsv41_compact_comp_kv_kernel<<<keep_count, 32, 0, stream_>>>(
          comp_kv_[s], d_compact_comp_tmp_, d_keep_cols_, keep_count);
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          comp_kv_[s], d_compact_comp_tmp_,
          static_cast<size_t>(keep_count) * sizeof(K::CompKvRecord),
          cudaMemcpyDeviceToDevice, stream_));
      dsv41_compact_idx_k_kernel<<<keep_count, 32, 0, stream_>>>(
          idx_k_cache_[s].k_fp8, idx_k_cache_[s].k_scale,
          d_compact_idx_fp8_tmp_, d_compact_idx_sc_tmp_, d_keep_cols_,
          keep_count);
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          idx_k_cache_[s].k_fp8, d_compact_idx_fp8_tmp_,
          static_cast<size_t>(keep_count) * kIndexHeadDim,
          cudaMemcpyDeviceToDevice, stream_));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          idx_k_cache_[s].k_scale, d_compact_idx_sc_tmp_,
          static_cast<size_t>(keep_count) * sizeof(float),
          cudaMemcpyDeviceToDevice, stream_));
    }

    // 2. Compact ratio=2 slots 0,1,2 (Layers 2, 8, 14) on paired compressed indices.
    const int keep_r2 = keep_count / 2;
    if (keep_r2 > 0) {
      std::vector<int> r2_idx(static_cast<size_t>(keep_r2));
      const int max_old_r2 = std::max(0, (old_len / 2) - 1);
      for (int j = 0; j < keep_r2; ++j) {
        r2_idx[static_cast<size_t>(j)] =
            std::min(keep_cols[static_cast<size_t>(2 * j)] / 2, max_old_r2);
      }
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          d_keep_cols_, r2_idx.data(), static_cast<size_t>(keep_r2) * sizeof(int),
          cudaMemcpyHostToDevice, stream_));
      for (int s = 0; s < 3; ++s) {
        dsv41_compact_comp_kv_kernel<<<keep_r2, 32, 0, stream_>>>(
            comp_kv_[s], d_compact_comp_tmp_, d_keep_cols_, keep_r2);
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            comp_kv_[s], d_compact_comp_tmp_,
            static_cast<size_t>(keep_r2) * sizeof(K::CompKvRecord),
            cudaMemcpyDeviceToDevice, stream_));
        dsv41_compact_idx_k_kernel<<<keep_r2, 32, 0, stream_>>>(
            idx_k_cache_[s].k_fp8, idx_k_cache_[s].k_scale,
            d_compact_idx_fp8_tmp_, d_compact_idx_sc_tmp_, d_keep_cols_, keep_r2);
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_fp8, d_compact_idx_fp8_tmp_,
            static_cast<size_t>(keep_r2) * kIndexHeadDim,
            cudaMemcpyDeviceToDevice, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_scale, d_compact_idx_sc_tmp_,
            static_cast<size_t>(keep_r2) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream_));
      }
      // Restore full keep_cols for SWA realignment below.
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          d_keep_cols_, keep_cols.data(),
          static_cast<size_t>(keep_count) * sizeof(int), cudaMemcpyHostToDevice,
          stream_));
    }

    // 3. Realign all 40 backbone SWA-1024 rings + optional 3 DSpark SWA-128 rings.
    const int win = std::min(keep_count, kSwaWindow);
    dsv41_realign_swa_ring_kernel<<<dim3(kLayers, win, 1), 64, 0, stream_>>>(
        swa_cache_, d_compact_swa_tmp_, d_keep_cols_, keep_count, kSwaRingSlots,
        kSwaRingSlots);
    dsv41_copy_swa_ring_back_kernel<<<dim3(kLayers, win, 1), 64, 0, stream_>>>(
        swa_cache_, d_compact_swa_tmp_, keep_count, kSwaRingSlots, kSwaRingSlots);

    if (compact_dspark && enable_dspark_ && weights_->dspark.loaded) {
      dsv41_realign_swa_ring_kernel<<<dim3(kDsparkLayers, win, 1), 64, 0, stream_>>>(
          dspark_swa_, d_compact_swa_tmp_, d_keep_cols_, keep_count,
          kDsparkSwaSlots, kSwaWindow);
      dsv41_copy_swa_ring_back_kernel<<<dim3(kDsparkLayers, win, 1), 64, 0,
                                        stream_>>>(
          dspark_swa_, d_compact_swa_tmp_, keep_count, kDsparkSwaSlots,
          kSwaWindow);
    }

    // 4. Compact host-side Engram rolling token history cleanly.
    if (!engram_hist_ids_.empty()) {
      std::vector<int32_t> new_ids(static_cast<size_t>(keep_count), kPadId);
      std::vector<uint8_t> new_msk(static_cast<size_t>(keep_count), 1);
      for (int i = 0; i < keep_count; ++i) {
        const int old_i = keep_cols[static_cast<size_t>(i)];
        if (old_i >= 0 && old_i < static_cast<int>(engram_hist_ids_.size())) {
          new_ids[static_cast<size_t>(i)] = engram_hist_ids_[static_cast<size_t>(old_i)];
          new_msk[static_cast<size_t>(i)] = engram_hist_mask_[static_cast<size_t>(old_i)];
        }
      }
      engram_hist_ids_ = std::move(new_ids);
      engram_hist_mask_ = std::move(new_msk);
      if (engram_session_) {
        engram_session_->reset();
        const int tail_start = std::max(0, keep_count - 16);
        const int tail_n = keep_count - tail_start;
        std::vector<int64_t> dummy(
            static_cast<size_t>(tail_n) *
            static_cast<size_t>(engram_session_->num_layers() *
                                engram_session_->num_hash_cols()));
        engram_session_->hash_tokens(
            engram_hist_ids_.data() + tail_start, tail_n, tail_start,
            engram_hist_mask_.data() + tail_start, dummy.data());
      }
    }

    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    // Advance monotonic RoPE offset by evicted token count (rounded up to EVEN
    // so ratio=2 compressor pair parity `(pos + rope_offset_) % 2 == pos % 2`
    // holds strictly across all 4 KV source layers!) — prevents newly compacted
    // frames from having future/colliding RoPE positions relative to queries!
    const int64_t evicted = static_cast<int64_t>(old_len - keep_count);
    if (evicted > 0) {
      rope_offset_ += evicted;
      if ((rope_offset_ & 1) != 0) rope_offset_ += 1;
    }
    cur_pos_ = keep_count;
  }

  // ---- Lock-free live visual frame mailbox ----------------------------------

  uint64_t enqueue_live_visual_frame(const std::string& session_id,
                                     std::vector<int> frame_token_ids,
                                     ImageInput frame_image) {
    const uint64_t seq = live_frame_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
    {
      std::lock_guard<std::mutex> lk(live_frame_mu_);
      PendingLiveVisualFrame f;
      f.session_id = session_id;
      f.frame_token_ids = std::move(frame_token_ids);
      f.image = std::move(frame_image);
      f.seq = seq;
      pending_live_frames_[session_id] = std::move(f);
      has_live_frame_.store(true, std::memory_order_release);
    }
    return seq;
  }

  bool take_pending_live_frame(const std::string& session_id,
                               PendingLiveVisualFrame& out) {
    std::lock_guard<std::mutex> lk(live_frame_mu_);
    auto it = pending_live_frames_.find(session_id);
    if (it == pending_live_frames_.end()) return false;
    out = std::move(it->second);
    pending_live_frames_.erase(it);
    if (pending_live_frames_.empty()) {
      has_live_frame_.store(false, std::memory_order_release);
    }
    return true;
  }

  void clear_pending_live_frame(const std::string& session_id) {
    std::lock_guard<std::mutex> lk(live_frame_mu_);
    pending_live_frames_.erase(session_id);
    if (pending_live_frames_.empty()) {
      has_live_frame_.store(false, std::memory_order_release);
    }
  }

  // ---- Visual Shared Session Operations (PR #1) -----------------------------

  void offload_live_visual_session(bool spill_to_l3) {
    if (live_visual_session_id_.empty()) return;
    auto it = visual_sessions_.find(live_visual_session_id_);
    if (it == visual_sessions_.end()) {
      live_visual_session_id_.clear();
      return;
    }
    auto& sess = it->second;
    const auto t0 = std::chrono::steady_clock::now();
    size_t free_b = 0, total_b = 0;
    const bool keep_hbm3 =
        !spill_to_l3 && (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
        free_b > (4ULL << 30);
    snapshot_live_kv_into(sess.snapshot, cur_pos_, sess.track_dspark,
                          /*to_host=*/!keep_hbm3);
    sess.stats.offload_bytes = sess.snapshot.total_bytes;
    sess.stats.last_offload_ms = ms_since(t0);
    sess.stats.resident_tier =
        spill_to_l3 ? "L3_NVME" : (keep_hbm3 ? "L1_HBM3_POOL" : "L2_PINNED_RAM");
    live_visual_session_id_.clear();
  }

  void ensure_visual_session_resident(const std::string& session_id) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("dsv41: unknown visual session " + session_id);
    }
    if (live_visual_session_id_ == session_id) {
      it->second.stats.last_reload_ms = 0.0;
      return;
    }
    if (!live_visual_session_id_.empty()) {
      offload_live_visual_session(/*spill_to_l3=*/false);
    }
    auto& sess = it->second;
    const auto t0 = std::chrono::steady_clock::now();
    restore_live_kv_from(sess.snapshot);
    sess.stats.last_reload_ms = ms_since(t0);
    sess.stats.resident_tier = "L1_HBM3";
    live_visual_session_id_ = session_id;
  }

  Engine::StreamVisualMemoryStats stream_visual_reset(
      const std::string& session_id, const std::vector<int>& system_prefix_ids,
      const Engine::StreamVisualMemoryConfig& cfg, int forced_hit_idx = -2,
      int forced_best_lcp = 0) {
    if (session_id.empty()) {
      throw std::invalid_argument("stream_visual_reset: empty session_id");
    }
    const int p_len = static_cast<int>(system_prefix_ids.size());
    if (p_len <= 0) {
      throw std::invalid_argument("stream_visual_reset: empty system_prefix_ids");
    }
    const int max_budget = std::max(p_len + 256, max_seq_ - 768);
    const int budget = std::min(cfg.budget_tokens, max_budget);
    if (p_len >= budget) {
      throw std::runtime_error("stream_visual_reset: prefix exceeds budget");
    }

    StreamVisualSession sess;
    sess.cfg = cfg;
    sess.cfg.budget_tokens = budget;

    kv_cache::VisualSharedConfig vcfg;
    vcfg.algo = kv_cache::StreamingKvAlgo::kVisualShared;
    vcfg.num_full_layers = kNumKvSourceSlots;
    vcfg.num_kv_heads = 1;
    vcfg.visual_token_id = kImgTokenId;
    vcfg.budget_tokens = budget;
    vcfg.recent_window =
        std::min(cfg.recent_window, std::max(64, (budget - p_len) / 2));
    vcfg.min_recent_visual_chunks = std::max(0, cfg.min_recent_visual_chunks);
    vcfg.prefix_tokens = p_len;
    vcfg.nonvis_scale = cfg.nonvis_scale;
    vcfg.sink_tokens = cfg.sink_tokens;
    vcfg.shared_all = true;
    vcfg.gate_pow = 0.0f;
    vcfg.vnorm_pow = 0.0f;
    vcfg.snorm_pow = cfg.snorm_pow;
    vcfg.facl.assign(kNumKvSourceSlots, 1);
    sess.ctrl = std::make_unique<kv_cache::VisualSharedKvController>(vcfg);

    if (!live_visual_session_id_.empty() &&
        live_visual_session_id_ != session_id) {
      offload_live_visual_session(/*spill_to_l3=*/false);
    }
    const bool track_ds = enable_dspark_ && weights_->dspark.loaded;
    reset_cache();
    const auto t0 = std::chrono::steady_clock::now();
    // Wave 168: L1 HBM3 prefix cache lookup & auto-save inside stream_visual_reset
    // eliminates ~1.1s cold-start system-prompt re-prefill on new WS sessions!
    int best_lcp = forced_best_lcp;
    int hit_idx = forced_hit_idx;
    if (forced_hit_idx == -2) {
      hit_idx = find_best_prefix_hit(system_prefix_ids, track_ds, &best_lcp);
    }
    if (hit_idx >= 0 &&
        hit_idx < static_cast<int>(prefix_cache_.size()) &&
        best_lcp == p_len &&
        prefix_cache_[static_cast<size_t>(hit_idx)].len == p_len) {
      restore_live_kv_from(prefix_cache_[static_cast<size_t>(hit_idx)]);
    } else if (hit_idx >= 0 &&
               hit_idx < static_cast<int>(prefix_cache_.size()) &&
               best_lcp >= kSwaWindow + 64) {
      const int restore_len = ((best_lcp - kSwaWindow) / 2) * 2;
      restore_prefix_live_kv_from(prefix_cache_[static_cast<size_t>(hit_idx)],
                                  restore_len);
      const int rem = p_len - restore_len;
      if (rem > 0) {
        prefill_slice(system_prefix_ids.data() + restore_len, nullptr, nullptr,
                      restore_len, rem, track_ds, /*compute_last_logits=*/false,
                      SamplingOptions{}, nullptr, nullptr, 0);
      }
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
      save_prefix_snapshot(system_prefix_ids, track_ds, /*has_first=*/false, 0);
    } else {
      prefill_slice(system_prefix_ids.data(), nullptr, nullptr, 0, p_len, track_ds,
                    /*compute_last_logits=*/false, SamplingOptions{}, nullptr,
                    nullptr, 0);
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
      save_prefix_snapshot(system_prefix_ids, track_ds, /*has_first=*/false, 0);
    }
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const double pre_ms = ms_since(t0);

    live_visual_session_id_ = session_id;
    sess.live_len = p_len;
    sess.live_rope_offset = rope_offset_;
    sess.track_dspark = track_ds;
    sess.stats.session_id = session_id;
    sess.stats.frames_ingested = 0;
    sess.stats.cur_tokens = p_len;
    sess.stats.rope_offset = rope_offset_;
    sess.stats.prefix_tokens = p_len;
    sess.stats.budget_tokens = budget;
    sess.stats.last_prefill_ms = pre_ms;
    sess.stats.resident_tier = "L1_HBM3";
    auto ret = sess.stats;
    visual_sessions_[session_id] = std::move(sess);
    return ret;
  }

  // Feed Layer-20 indexer importance scores for the previous recent tokens into
  // VisualSharedKvController so visual eviction prioritizes high-salience patches.
  double feed_indexer_scores_to_controller(StreamVisualSession& sess,
                                           int prev_start, int nprev, int m) {
    if (nprev <= 0 || m <= 0 || !sess.ctrl) return 0.0;
    const int stride = idx_ws_.logits_stride;
    if (prev_start + nprev > stride) return 0.0;
    // The resident logits window holds only the final kPrefillIdxBatch rows of
    // the last micro-batch; map the sampled trailing query rows into it.
    const int last_b = (m - 1) / kPrefillIdxBatch * kPrefillIdxBatch;
    const int nq = std::min(std::min(m, std::max(1, sess.cfg.sample_queries)),
                            m - last_b);

    std::vector<float> row_scores(static_cast<size_t>(nprev), 0.0f);
    std::vector<float> host_row(static_cast<size_t>(nprev), 0.0f);
    for (int qi = 0; qi < nq; ++qi) {
      const int row_idx = (m - nq + qi) - last_b;
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          host_row.data(),
          idx_ws_.logits + static_cast<size_t>(row_idx) * stride + prev_start,
          static_cast<size_t>(nprev) * sizeof(float), cudaMemcpyDeviceToHost,
          stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
      float max_v = -1e30f;
      for (float v : host_row) {
        if (std::isfinite(v) && v > max_v) max_v = v;
      }
      if (max_v > -1e20f) {
        double sum_e = 0.0;
        for (int i = 0; i < nprev; ++i) {
          const float e = std::isfinite(host_row[i])
                              ? std::exp(std::max(-30.0f, host_row[i] - max_v))
                              : 0.0f;
          host_row[i] = e;
          sum_e += e;
        }
        const float inv = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
        for (int i = 0; i < nprev; ++i) row_scores[i] += host_row[i] * inv;
      }
    }
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      sess.ctrl->accumulate_later_use_kv(s, nprev, row_scores.data());
    }
    return kv_cache::score_entropy_mass(row_scores.data(), 1, nprev);
  }

  Engine::StreamVisualMemoryStats stream_visual_append_frame(
      const std::string& session_id, const std::vector<int>& frame_token_ids,
      const ImageInput& frame_image) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_frame: unknown session " +
                               session_id);
    }
    clear_pending_live_frame(session_id);
    StreamVisualSession& sess = it->second;
    ensure_visual_session_resident(session_id);

    const std::vector<ImageInput> imgs{frame_image};
    const PreparedVision pv = prepare_vision_inputs(frame_token_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (cur_pos_ + m + 32 > max_seq_ ||
        cur_pos_ + rope_offset_ + m + 32 > rope_max_pos_) {
      throw std::runtime_error(
          "stream_visual_append_frame: frame exceeds max_seq/rope headroom");
    }

    const int store_len_before = sess.ctrl->store_len(0);
    const int nprev = sess.ctrl->begin_chunk(pv.expanded_ids);
    const int prev_start = sess.stats.prefix_tokens + store_len_before;

    const auto t_pre0 = std::chrono::steady_clock::now();
    prefill_slice(pv.expanded_ids.data(), pv.is_image_mask.data(),
                  pv.engram_mask.data(), cur_pos_, m, sess.track_dspark,
                  /*compute_last_logits=*/false, SamplingOptions{},
                  vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens);
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const double prefill_ms = ms_since(t_pre0);

    const auto t_cmp0 = std::chrono::steady_clock::now();
    const double ent = feed_indexer_scores_to_controller(sess, prev_start, nprev, m);
    const auto plans = sess.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = cur_pos_;
      compact_live_kv_with_keep_cols(keep_cols, old_len, sess.track_dspark);
      sess.stats.compactions += 1;
      sess.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    const double compact_ms = ms_since(t_cmp0);

    sess.live_len = cur_pos_;
    sess.live_rope_offset = rope_offset_;
    live_visual_session_id_ = session_id;
    sess.stats.frames_ingested += 1;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.rope_offset = rope_offset_;
    sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
    sess.stats.last_vision_ms = pv.vision_ms;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.last_compact_ms = compact_ms;
    sess.stats.last_entropy_mass = ent;
    sess.stats.resident_tier = "L1_HBM3";
    return sess.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_text: unknown session " +
                               session_id);
    }
    if (text_token_ids.empty()) return it->second.stats;
    StreamVisualSession& sess = it->second;
    ensure_visual_session_resident(session_id);

    const int m = static_cast<int>(text_token_ids.size());
    if (cur_pos_ + m + 64 > max_seq_ ||
        cur_pos_ + rope_offset_ + m + 64 > rope_max_pos_) {
      throw std::runtime_error(
          "stream_visual_append_text: tokens exceed max_seq/rope headroom");
    }
    const auto t0 = std::chrono::steady_clock::now();
    prefill_slice(text_token_ids.data(), nullptr, nullptr, cur_pos_, m,
                  sess.track_dspark, /*compute_last_logits=*/false,
                  SamplingOptions{}, nullptr, nullptr, 0);
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const double prefill_ms = ms_since(t0);

    (void)sess.ctrl->begin_chunk(text_token_ids);
    const auto plans = sess.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = cur_pos_;
      compact_live_kv_with_keep_cols(keep_cols, old_len, sess.track_dspark);
      sess.stats.compactions += 1;
      sess.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    sess.live_len = cur_pos_;
    sess.live_rope_offset = rope_offset_;
    live_visual_session_id_ = session_id;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.rope_offset = rope_offset_;
    sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.resident_tier = "L1_HBM3";
    return sess.stats;
  }

  bool inject_live_frame_mid_decode_single(
      const std::string& session_id, int cur_tok,
      const PendingLiveVisualFrame& live_f, bool track_dspark,
      const SamplingOptions& sampling, int& next_tok_out) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) return false;
    StreamVisualSession& sess = it->second;

    std::vector<int> bridge_ids;
    bridge_ids.reserve(live_f.frame_token_ids.size() + 2);
    if (cur_tok >= 0 && cur_tok != kEosId) bridge_ids.push_back(cur_tok);
    bridge_ids.insert(bridge_ids.end(), live_f.frame_token_ids.begin(),
                      live_f.frame_token_ids.end());

    const std::vector<ImageInput> imgs{live_f.image};
    const PreparedVision pv = prepare_vision_inputs(bridge_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (cur_pos_ + m + 32 > max_seq_ ||
        cur_pos_ + rope_offset_ + m + 32 > rope_max_pos_) {
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    prefill_slice(pv.expanded_ids.data(), pv.is_image_mask.data(),
                  pv.engram_mask.data(), cur_pos_, m, track_dspark,
                  /*compute_last_logits=*/true, sampling, vision_embeds_dev_,
                  vision_pos_dev_, pv.num_vision_tokens);
    DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                     sizeof(int), cudaMemcpyDeviceToHost,
                                     stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const double prefill_ms = ms_since(t0);

    if (sess.ctrl) {
      (void)sess.ctrl->begin_chunk(pv.expanded_ids);
      const auto plans = sess.ctrl->step_evict(nullptr);
      if (!plans.empty() && plans[0].changed) {
        const auto& keep_cols = plans[0].keep_cols[0];
        const int old_len = cur_pos_;
        compact_live_kv_with_keep_cols(keep_cols, old_len, track_dspark);
        sess.stats.compactions += 1;
        sess.stats.evicted_tokens +=
            std::max(0, old_len - static_cast<int>(keep_cols.size()));
      }
    }
    sess.live_len = cur_pos_;
    sess.live_rope_offset = rope_offset_;
    save_rollback_tail(track_dspark);
    sess.stats.frames_ingested += 1;
    sess.stats.live_frames_injected += 1;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.rope_offset = rope_offset_;
    sess.stats.last_vision_ms = pv.vision_ms;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.over_base_max = sess.ctrl ? sess.ctrl->stats().over_base_max : 0;
    next_tok_out = h_pinned_out_[0];
    return true;
  }

  Engine::StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_offload: unknown session " +
                               session_id);
    }
    if (live_visual_session_id_ == session_id) {
      offload_live_visual_session(spill_to_l3);
    }
    return it->second.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_stats(
      const std::string& session_id) const {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) return {};
    return it->second.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_fork(
      const std::string& src_session_id, const std::string& dst_session_id) {
    auto it = visual_sessions_.find(src_session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_fork: unknown source session " +
                               src_session_id);
    }
    if (src_session_id == dst_session_id) {
      return it->second.stats;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ensure_visual_session_resident(src_session_id);
    auto& src = visual_sessions_.at(src_session_id);
    StreamVisualSession dst;
    dst.cfg = src.cfg;
    dst.stats = src.stats;
    dst.stats.session_id = dst_session_id;
    dst.live_len = cur_pos_;
    dst.live_rope_offset = rope_offset_;
    dst.track_dspark = src.track_dspark;
    if (src.ctrl) {
      kv_cache::VisualSharedConfig vc;
      vc.algo = kv_cache::StreamingKvAlgo::kVisualShared;
      vc.num_full_layers = kNumKvSourceSlots;
      vc.num_kv_heads = 1;
      vc.visual_token_id = kImgTokenId;
      vc.budget_tokens = dst.cfg.budget_tokens;
      vc.sink_tokens = dst.cfg.sink_tokens;
      vc.recent_window = dst.cfg.recent_window;
      vc.min_recent_visual_chunks = dst.cfg.min_recent_visual_chunks;
      vc.prefix_tokens = src.stats.prefix_tokens;
      vc.nonvis_scale = dst.cfg.nonvis_scale;
      vc.vnorm_pow = 0.0f;
      vc.gate_pow = 0.0f;
      vc.snorm_pow = dst.cfg.snorm_pow;
      vc.shared_all = true;
      dst.ctrl = std::make_unique<kv_cache::VisualSharedKvController>(vc);
    }
    // Pure HBM3 D2D snapshot (<0.15 ms on H20) — zero ViT, zero 40-layer prefill!
    snapshot_live_kv_into(dst.snapshot, cur_pos_, src.track_dspark,
                          /*to_host=*/false);
    dst.stats.offload_bytes = dst.snapshot.total_bytes;
    dst.stats.resident_tier = "L1_HBM3_FORK";
    dst.stats.last_reload_ms = ms_since(t0);
    dst.stats.last_prefill_ms = dst.stats.last_reload_ms;
    auto stats_copy = dst.stats;
    visual_sessions_[dst_session_id] = std::move(dst);
    return stats_copy;
  }

  void stream_visual_drop(const std::string& session_id) {
    clear_pending_live_frame(session_id);
    if (live_visual_session_id_ == session_id) live_visual_session_id_.clear();
    visual_sessions_.erase(session_id);
  }

  // ---- Standard generate / forward_logits / prefix cache --------------------

  // Find the cached entry with the longest common prefix. Returns the index
  // (or -1) and writes the LCP length to *out_lcp. An exact full snapshot match
  // (lcp == pe.len) restores zero-recompute; a partial hit (kPrefixLcpMin <=
  // lcp < pe.len) restores a truncated even prefix and replays only the tail.
  int find_best_prefix_hit(const std::vector<int>& prompt_ids,
                           bool need_dspark, int* out_lcp = nullptr) const {
    int best_idx = -1;
    int best_lcp = 0;
    bool best_exact = false;
    const int n = static_cast<int>(prompt_ids.size());
    for (int i = 0; i < static_cast<int>(prefix_cache_.size()); ++i) {
      const auto& pe = prefix_cache_[static_cast<size_t>(i)];
      if (need_dspark && !pe.has_dspark) continue;
      if (pe.len <= 0) continue;
      // LCP is bounded by the new prompt; a snapshot longer than the query is
      // still a valid partial hit (the shared prefix is the reusable part).
      int match = 0;
      const int lim = std::min({pe.len, static_cast<int>(pe.token_ids.size()), n});
      while (match < lim && pe.token_ids[match] == prompt_ids[match]) ++match;
      if (match < kPrefixLcpMin) continue;
      const bool exact = (match == pe.len);
      if (match > best_lcp || (match == best_lcp && exact && !best_exact)) {
        best_lcp = match;
        best_idx = i;
        best_exact = exact;
      }
    }
    if (out_lcp) *out_lcp = best_lcp;
    return best_idx;
  }

  // Restore only the first `restore_len` tokens of a snapshot's compressed KV +
  // Indexer K, with an EMPTY ratio-2 carry (restore_len is even). The SWA ring
  // is intentionally not restored: prefill of [restore_len, lcp) (~128 tokens)
  // warms it and every token of the new suffix has a fully fresh SWA window.
  // Engram history is truncated and replayed in token order.
  void restore_prefix_live_kv_from(const Dsv41KvSnapshot& snap,
                                    int restore_len) {
    const cudaMemcpyKind kind =
        snap.host_pinned ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    for (int s = 0; s < kNumKvSourceSlots; ++s) {
      const int ratio = (s < 3) ? 2 : 1;
      const int clen = restore_len / ratio;
      if (clen > 0 && snap.comp_kv[s]) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            comp_kv_[s], snap.comp_kv[s],
            static_cast<size_t>(clen) * sizeof(K::CompKvRecord), kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_fp8, snap.idx_k_fp8[s],
            static_cast<size_t>(clen) * kIndexHeadDim, kind, stream_));
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            idx_k_cache_[s].k_scale, snap.idx_k_scale[s],
            static_cast<size_t>(clen) * sizeof(float), kind, stream_));
      }
    }
    // Even restore_len => no pending odd ratio-2 carry token.
    const size_t st_bytes = 3u * 2u * kHeadDim * sizeof(float);
    DSV41_CUDA_CHECK(cudaMemsetAsync(comp_kv_state_, 0, st_bytes, stream_));
    DSV41_CUDA_CHECK(cudaMemsetAsync(comp_sc_state_, 0, st_bytes, stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = restore_len;

    engram_hist_ids_.assign(
        snap.engram_history_ids.begin(),
        snap.engram_history_ids.begin() +
            std::min<size_t>(restore_len, snap.engram_history_ids.size()));
    engram_hist_mask_.assign(
        snap.engram_history_mask.begin(),
        snap.engram_history_mask.begin() +
            std::min<size_t>(restore_len, snap.engram_history_mask.size()));
    if (engram_session_) {
      engram_session_->reset();
      if (!engram_hist_ids_.empty()) {
        std::vector<int64_t> dummy(
            engram_hist_ids_.size() *
            static_cast<size_t>(engram_session_->num_layers() *
                                engram_session_->num_hash_cols()));
        engram_session_->hash_tokens(
            engram_hist_ids_.data(),
            static_cast<int>(engram_hist_ids_.size()), 0,
            engram_hist_mask_.empty() ? nullptr : engram_hist_mask_.data(),
            dummy.data());
      }
    }
  }

  void save_prefix_snapshot(const std::vector<int>& prompt_ids, bool has_dspark,
                            bool has_first, int first_tok) {
    if (prompt_ids.size() < 16) return;
    if (prefix_cache_.size() >= kMaxPrefixEntries) {
      prefix_cache_.erase(prefix_cache_.begin());
    }
    Dsv41KvSnapshot snap;
    snap.token_ids = prompt_ids;
    snap.has_first_tok = has_first;
    snap.first_gen_tok = first_tok;
    size_t free_b = 0, total_b = 0;
    const bool keep_hbm3 =
        (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
        free_b > (4ULL << 30);
    snapshot_live_kv_into(snap, static_cast<int>(prompt_ids.size()), has_dspark,
                          /*to_host=*/!keep_hbm3);
    prefix_cache_.push_back(std::move(snap));
  }

  GenResult generate_single(const std::vector<int>& prompt_ids,
                            const std::vector<ImageInput>& images,
                            int max_new_tokens, bool use_dspark,
                            const TokenCallback& on_token,
                            const AbortCallback& abort_cb,
                            const SamplingOptions& sampling) {
    if (prompt_ids.empty()) {
      throw std::invalid_argument("dsv41: empty prompt_ids");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before generate");
    }
    if (!live_visual_session_id_.empty()) {
      offload_live_visual_session(/*spill_to_l3=*/false);
    }

    GenResult res;
    res.load_ms = load_ms_;
    const bool run_ds = use_dspark && enable_dspark_ && weights_->dspark.loaded;

    PreparedVision pv = prepare_vision_inputs(prompt_ids, images);
    res.vision_ms = pv.vision_ms;
    res.vision_tokens = pv.num_vision_tokens;
    const int p_len = static_cast<int>(pv.expanded_ids.size());
    if (p_len >= max_seq_) {
      throw std::runtime_error("dsv41: prompt exceeds max_seq");
    }

    int first_tok = 0;
    const auto t_pre = std::chrono::steady_clock::now();
    int best_lcp = 0;
    int hit_idx = images.empty()
                       ? find_best_prefix_hit(pv.expanded_ids, run_ds, &best_lcp)
                       : -1;
    if (hit_idx >= 0) {
      const auto& pe = prefix_cache_[static_cast<size_t>(hit_idx)];
      const bool exact_hit = (best_lcp == pe.len);
      int restore_len = pe.len;
      if (exact_hit) {
        restore_live_kv_from(pe);
      } else {
        // Even restore point ~128 tokens before the LCP tail: empty ratio-2
        // carry plus a 128-token SWA warmup inside the recomputed suffix.
        restore_len = ((best_lcp - kSwaWindow) / 2) * 2;
        restore_prefix_live_kv_from(pe, restore_len);
      }
      res.prefix_cache_hit_tokens = restore_len;
      const int rem = p_len - restore_len;
      if (exact_hit && rem == 0 && pe.has_first_tok &&
          sampling.temperature <= 0.0f) {
        first_tok = pe.first_gen_tok;
        res.prefill_tokens = 0;
      } else if (rem > 0) {
        res.prefill_tokens = rem;
        double eng_ms = 0.0;
        prefill_slice(pv.expanded_ids.data() + restore_len, nullptr, nullptr,
                      restore_len, rem, run_ds, /*compute_last_logits=*/true,
                      sampling, nullptr, nullptr, 0, &eng_ms);
        res.engram_h2d_ms += eng_ms;
        DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                         sizeof(int), cudaMemcpyDeviceToHost,
                                         stream_));
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        first_tok = h_pinned_out_[0];
      } else {
        // Re-sample last token if temperature > 0.
        reset_cache();
        res.prefix_cache_hit_tokens = 0;
        res.prefill_tokens = p_len;
        double eng_ms = 0.0;
        prefill_slice(pv.expanded_ids.data(), nullptr, nullptr, 0, p_len,
                      run_ds, /*compute_last_logits=*/true, sampling, nullptr,
                      nullptr, 0, &eng_ms);
        res.engram_h2d_ms += eng_ms;
        DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                         sizeof(int), cudaMemcpyDeviceToHost,
                                         stream_));
        DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        first_tok = h_pinned_out_[0];
      }
    } else {
      reset_cache();
      res.prefill_tokens = p_len;
      double eng_ms = 0.0;
      prefill_slice(pv.expanded_ids.data(),
                    pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
                    pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr,
                    0, p_len, run_ds, /*compute_last_logits=*/true, sampling,
                    pv.num_vision_tokens > 0 ? vision_embeds_dev_ : nullptr,
                    pv.num_vision_tokens > 0 ? vision_pos_dev_ : nullptr,
                    pv.num_vision_tokens, &eng_ms);
      res.engram_h2d_ms += eng_ms;
      DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                       sizeof(int), cudaMemcpyDeviceToHost,
                                       stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
      first_tok = h_pinned_out_[0];
    }
    // Time prefill/TTFT before the host-side prefix snapshot copy so the metric
    // excludes the cache-save cost (large at 1M context).
    res.prefill_ms = ms_since(t_pre);
    if (hit_idx < 0 && images.empty() && sampling.temperature <= 0.0f) {
      save_prefix_snapshot(pv.expanded_ids, run_ds, true, first_tok);
    }

    run_decode_loop_single(first_tok, max_new_tokens, run_ds, res, on_token,
                           abort_cb, sampling);
    return res;
  }

  GenResult stream_visual_query_single(
      const std::string& session_id, const std::vector<int>& query_token_ids,
      int max_new_tokens, bool use_dspark, const TokenCallback& on_token,
      const AbortCallback& abort_cb, bool commit_to_stream,
      const Engine::LiveFrameCallback& on_live_frame,
      const SamplingOptions& sampling,
      const ImageInput* attached_image = nullptr) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_query: unknown session " +
                               session_id);
    }
    if (query_token_ids.empty()) {
      throw std::invalid_argument("stream_visual_query: empty query_token_ids");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before stream_visual_query");
    }
    clear_pending_live_frame(session_id);
    StreamVisualSession& sess = it->second;
    const bool run_ds =
        use_dspark && enable_dspark_ && weights_->dspark.loaded && sess.track_dspark;
    ensure_visual_session_resident(session_id);

    if (!commit_to_stream &&
        (sess.snapshot.len != sess.live_len ||
         sess.snapshot.rope_offset != sess.live_rope_offset)) {
      size_t free_b = 0, total_b = 0;
      const bool keep_hbm3 =
          (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
          free_b > (4ULL << 30);
      snapshot_live_kv_into(sess.snapshot, cur_pos_, sess.track_dspark,
                            /*to_host=*/!keep_hbm3);
      sess.stats.offload_bytes = sess.snapshot.total_bytes;
      live_visual_session_id_.clear();
    }

    PreparedVision pv;
    const std::vector<int>* eff_ids = &query_token_ids;
    if (attached_image != nullptr) {
      const std::vector<ImageInput> imgs{*attached_image};
      pv = prepare_vision_inputs(query_token_ids, imgs);
      eff_ids = &pv.expanded_ids;
    }

    const int base_len = cur_pos_;
    const int initial_live_frames = sess.stats.live_frames_injected;
    if (commit_to_stream) {
      save_rollback_tail(run_ds);
    }
    const int q_len = static_cast<int>(eff_ids->size());
    {
      const int64_t phys_avail =
          static_cast<int64_t>(max_seq_) - base_len - q_len - kDsparkVerifyWidth;
      const int64_t rope_avail =
          static_cast<int64_t>(rope_max_pos_) - base_len - rope_offset_ - q_len -
          kDsparkVerifyWidth;
      const int64_t avail = std::max<int64_t>(1, std::min(phys_avail, rope_avail));
      if (max_new_tokens > avail) {
        max_new_tokens = static_cast<int>(avail);
      }
    }

    GenResult res;
    res.load_ms = load_ms_;
    res.prefill_tokens = q_len;
    res.prefix_cache_hit_tokens = base_len;
    const auto t_pre = std::chrono::steady_clock::now();
    double eng_ms = 0.0;
    try {
      prefill_slice(eff_ids->data(),
                    pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
                    pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr,
                    base_len, q_len, run_ds, /*compute_last_logits=*/true,
                    sampling,
                    pv.num_vision_tokens > 0 ? vision_embeds_dev_ : nullptr,
                    pv.num_vision_tokens > 0 ? vision_pos_dev_ : nullptr,
                    pv.num_vision_tokens, &eng_ms, abort_cb);
    } catch (const GenerationAborted&) {
      if (commit_to_stream) {
        if (sess.snapshot.len == base_len &&
            sess.snapshot.rope_offset == rollback_rope_offset_) {
          restore_live_kv_from(sess.snapshot);
        } else {
          rollback_live_kv_to(base_len, run_ds);
        }
        sess.live_len = cur_pos_;
        sess.live_rope_offset = rope_offset_;
        sess.stats.cur_tokens = cur_pos_;
        sess.stats.rope_offset = rope_offset_;
      }
      throw;
    }
    res.engram_h2d_ms += eng_ms;
    DSV41_CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_sampled_tokens_,
                                     sizeof(int), cudaMemcpyDeviceToHost,
                                     stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    res.prefill_ms = ms_since(t_pre);
    if (attached_image != nullptr) {
      sess.stats.frames_ingested += 1;
      sess.stats.last_vision_ms = pv.vision_ms;
      sess.stats.last_prefill_ms = res.prefill_ms;
    }
    const int first_tok = h_pinned_out_[0];

    bool external_aborted = false;
    try {
      run_decode_loop_single(first_tok, max_new_tokens, run_ds, res, on_token,
                             abort_cb, sampling,
                             commit_to_stream ? &session_id : nullptr,
                             on_live_frame);
    } catch (const GenerationAborted&) {
      if (abort_cb && abort_cb()) external_aborted = true;
      // Non-external callback stop (e.g. thinking_capped / visible_cap_reached):
      // commit written KV cleanly so ctrl stays in exact lockstep with cur_pos_.
    }

    if (commit_to_stream) {
      if (external_aborted) {
        const bool live_injected =
            (sess.stats.live_frames_injected != initial_live_frames);
        const int target_len = live_injected ? sess.live_len : base_len;
        if (!live_injected && sess.snapshot.len == base_len &&
            sess.snapshot.rope_offset == rollback_rope_offset_) {
          restore_live_kv_from(sess.snapshot);
        } else {
          rollback_live_kv_to(target_len, run_ds);
        }
        sess.live_len = cur_pos_;
        sess.live_rope_offset = rope_offset_;
        sess.stats.cur_tokens = cur_pos_;
        sess.stats.rope_offset = rope_offset_;
        throw GenerationAborted("aborted during stream_visual_query");
      }
      if (sess.ctrl) {
        const int gen_in_kv = std::max(0, cur_pos_ - (base_len + q_len));
        const int n_append =
            std::min(gen_in_kv, static_cast<int>(res.ids.size()));
        if (attached_image != nullptr) {
          // Keep visual frame chunks evictable under rolling visual_budget_tokens
          // while pinning the short assistant action tokens!
          (void)sess.ctrl->begin_chunk(*eff_ids, /*pin=*/false);
          if (n_append > 0) {
            std::vector<int> gen_only(res.ids.begin(),
                                      res.ids.begin() + n_append);
            (void)sess.ctrl->begin_chunk(gen_only, /*pin=*/true);
          }
        } else {
          std::vector<int> committed = *eff_ids;
          committed.insert(committed.end(), res.ids.begin(),
                           res.ids.begin() + n_append);
          (void)sess.ctrl->begin_chunk(committed, /*pin=*/true);
        }
        const auto plans = sess.ctrl->step_evict(nullptr);
        if (!plans.empty() && plans[0].changed) {
          const auto& keep_cols = plans[0].keep_cols[0];
          const int old_len = cur_pos_;
          compact_live_kv_with_keep_cols(keep_cols, old_len, run_ds);
          sess.stats.compactions += 1;
          sess.stats.evicted_tokens +=
              std::max(0, old_len - static_cast<int>(keep_cols.size()));
        }
        sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
      }
      sess.live_len = cur_pos_;
      sess.live_rope_offset = rope_offset_;
      sess.stats.cur_tokens = cur_pos_;
      sess.stats.rope_offset = rope_offset_;
      sess.stats.committed_turns += 1;
      sess.stats.resident_tier = "L1_HBM3";
      live_visual_session_id_ = session_id;
    }
    return res;
  }

  std::vector<float> forward_logits_single(const std::vector<int>& ids,
                                           const std::vector<ImageInput>& images,
                                           bool first_call) {
    if (ids.empty()) throw std::invalid_argument("dsv41: empty ids");
    if (first_call) reset_cache();
    PreparedVision pv = prepare_vision_inputs(ids, images);
    const int m = static_cast<int>(pv.expanded_ids.size());
    prefill_slice(pv.expanded_ids.data(),
                  pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
                  pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr,
                  cur_pos_, m, /*inject_dspark_ctx=*/false,
                  /*compute_last_logits=*/true, SamplingOptions{},
                  pv.num_vision_tokens > 0 ? vision_embeds_dev_ : nullptr,
                  pv.num_vision_tokens > 0 ? vision_pos_dev_ : nullptr,
                  pv.num_vision_tokens);
    std::vector<float> logits(static_cast<size_t>(vocab_loc_));
    DSV41_CUDA_CHECK(cudaMemcpyAsync(
        logits.data(), d_logits_shard_,
        static_cast<size_t>(vocab_loc_) * sizeof(float), cudaMemcpyDeviceToHost,
        stream_));
    DSV41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return logits;
  }

  std::string status_json() const {
    nlohmann::json j = {
        {"model", "deepseek_v41"},
        {"tp_world", tp_world_},
        {"gpu", gpu_},
        {"max_seq", max_seq_},
        {"cur_pos", cur_pos_},
        {"cuda_graph", use_cuda_graph_},
        {"dspark_loaded", enable_dspark_ && weights_ && weights_->dspark.loaded},
        {"vision_loaded", vision_ != nullptr},
        {"engram_loaded", engram_ != nullptr && engram_->tables_loaded()},
        {"engram_host_bytes",
         engram_ ? engram_->resident_table_bytes() : size_t{0}},
        {"weights_vram_bytes",
         weights_ ? weights_->total_vram_bytes : size_t{0}},
        {"peak_bytes", peak_bytes_},
        {"load_ms", load_ms_},
        {"visual_sessions", static_cast<int>(visual_sessions_.size())},
    };
    return j.dump();
  }
};

// ---- Full-Model Multi-GPU TP=2 / TP=4 Persistent Thread Pool Cluster --------

struct Engine::FullTpCluster {
  int world = 1;
  std::vector<int> gpus;
  Dsv41TpGroup group;
  std::shared_ptr<Dsv41EngramEngine> shared_engram;
  std::vector<Engine::Impl*> ranks;
  std::vector<std::unique_ptr<Engine::Impl>> peers;

  // Persistent spin-barrier worker pool for ranks 1..W-1 (zero thread spawn).
  std::vector<std::thread> workers;
  std::atomic<bool> stop_pool{false};
  std::atomic<bool> fast_spin{false};
  std::atomic<uint64_t> job_epoch{0};
  std::atomic<int> done_cnt{0};
  std::function<void(int)> cur_fn;
  std::vector<std::exception_ptr> rank_exc;

  FullTpCluster(const std::string& model_dir, const std::vector<int>& tp_gpus,
                int max_seq, bool enable_dspark, bool use_cuda_graph,
                std::unique_ptr<Engine::Impl>& rank0_out)
      : world(static_cast<int>(tp_gpus.size())), gpus(tp_gpus) {
    if (world != 2 && world != 4) {
      throw std::invalid_argument("dsv41 FullTpCluster requires 2 or 4 GPUs");
    }
    group.init(gpus);
    ranks.resize(static_cast<size_t>(world), nullptr);
    peers.resize(static_cast<size_t>(world - 1));
    rank_exc.resize(static_cast<size_t>(world));

    const Dsv41Config cfg = Dsv41Config::from_model_dir(model_dir);

    // Load the single shared 203 GB Host-RAM Engram engine ONCE across all TP ranks!
    if (!cfg.text_config.engram_layer_ids.empty()) {
      EngramOptions eopts;
      eopts.madvise_random = true;
      eopts.madvise_hugepage = true;
      eopts.mlock_tables = env_flag("UMM_DSV41_ENGRAM_MLOCK", true);
      eopts.load_tables = env_flag("UMM_DSV41_ENGRAM_LOAD", true);
      shared_engram = std::make_shared<Dsv41EngramEngine>(cfg, model_dir, eopts);
    }

    // Load all TP ranks' device weights in parallel via load_dsv41_tp_weights.
    auto weight_stores =
        load_dsv41_tp_weights(cfg, model_dir, gpus, enable_dspark);

    // Construct all W rank Impls in parallel.
    std::vector<std::thread> init_threads;
    std::vector<std::exception_ptr> init_exc(static_cast<size_t>(world));
    for (int r = 1; r < world; ++r) {
      init_threads.emplace_back([&, r]() {
        try {
          TpRankContext ctx{r, world, group.mbox[r], shared_engram};
          peers[static_cast<size_t>(r - 1)] = std::make_unique<Engine::Impl>(
              model_dir, gpus[static_cast<size_t>(r)], max_seq, enable_dspark,
              use_cuda_graph, ctx,
              std::move(weight_stores[static_cast<size_t>(r)]));
          ranks[static_cast<size_t>(r)] = peers[static_cast<size_t>(r - 1)].get();
        } catch (...) {
          init_exc[static_cast<size_t>(r)] = std::current_exception();
        }
      });
    }
    try {
      TpRankContext ctx0{0, world, group.mbox[0], shared_engram};
      rank0_out = std::make_unique<Engine::Impl>(
          model_dir, gpus[0], max_seq, enable_dspark, use_cuda_graph, ctx0,
          std::move(weight_stores[0]));
      ranks[0] = rank0_out.get();
    } catch (...) {
      init_exc[0] = std::current_exception();
    }
    for (auto& t : init_threads) t.join();
    for (int r = 0; r < world; ++r) {
      if (init_exc[static_cast<size_t>(r)]) {
        peers.clear();
        rank0_out.reset();
        group.destroy();
        std::rethrow_exception(init_exc[static_cast<size_t>(r)]);
      }
    }

    // Launch persistent worker threads for ranks 1..W-1.
    for (int r = 1; r < world; ++r) {
      workers.emplace_back([this, r]() {
        cudaSetDevice(gpus[static_cast<size_t>(r)]);
        uint64_t seen_job = 0;
        while (true) {
          uint64_t cur = job_epoch.load(std::memory_order_acquire);
          while (cur == seen_job) {
            if (stop_pool.load(std::memory_order_acquire)) return;
            if (fast_spin.load(std::memory_order_relaxed)) cpu_relax();
            else std::this_thread::yield();
            cur = job_epoch.load(std::memory_order_acquire);
          }
          seen_job = cur;
          rank_exc[static_cast<size_t>(r)] = nullptr;
          try {
            cudaSetDevice(gpus[static_cast<size_t>(r)]);
            cur_fn(r);
          } catch (...) {
            rank_exc[static_cast<size_t>(r)] = std::current_exception();
          }
          done_cnt.fetch_add(1, std::memory_order_release);
        }
      });
    }

    // Eager-load 4-GPU TP Vision ViT + Aligner across all ranks so first-frame
    // Sky visual turns incur zero cold-load spike.
    if (ranks[0]->cfg_.vision_config.enabled() &&
        env_flag("UMM_DSV41_LOAD_VISION", true) &&
        env_flag("UMM_DSV41_TP_VISION", true)) {
      try {
        ensure_tp_vision_loaded();
      } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "dsv41: eager TP vision load skipped (%s); will lazy-load on first image\n",
                     e.what());
      }
    }
  }

  ~FullTpCluster() {
    stop_pool.store(true, std::memory_order_release);
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    peers.clear();
    group.destroy();
  }

  void shutdown_ranks(std::unique_ptr<Engine::Impl>& rank0) {
    stop_pool.store(true, std::memory_order_release);
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
    peers.clear();
    rank0.reset();
  }

  void run_parallel(std::function<void(int)> fn) {
    cur_fn = std::move(fn);
    done_cnt.store(0, std::memory_order_relaxed);
    rank_exc[0] = nullptr;
    job_epoch.fetch_add(1, std::memory_order_release);
    try {
      cudaSetDevice(gpus[0]);
      cur_fn(0);
    } catch (...) {
      rank_exc[0] = std::current_exception();
    }
    while (done_cnt.load(std::memory_order_acquire) < world - 1) {
      if (fast_spin.load(std::memory_order_relaxed)) cpu_relax();
      else std::this_thread::yield();
    }
    for (int r = 0; r < world; ++r) {
      if (rank_exc[static_cast<size_t>(r)]) {
        std::rethrow_exception(rank_exc[static_cast<size_t>(r)]);
      }
    }
  }

  // Lazily load 4-GPU Tensor-Parallel ViT + Aligner across all ranks and wire
  // zero-NCCL NVLink P2P AllReduce buffers (Wave 165: ~3x ViT speedup!).
  bool tp_vision_linked = false;
  void ensure_tp_vision_loaded() {
    if (tp_vision_linked) return;
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      if (!impl->vision_) {
        DSV41_CUDA_CHECK(cudaSetDevice(impl->gpu_));
        impl->vision_ = std::make_unique<Dsv41VisionEncoder>(
            impl->cfg_, impl->model_dir_, impl->gpu_, r, world);
      }
    });
    std::vector<Dsv41VisionEncoder*> encs(static_cast<size_t>(world));
    for (int r = 0; r < world; ++r) {
      encs[static_cast<size_t>(r)] = ranks[static_cast<size_t>(r)]->vision_.get();
    }
    Dsv41VisionEncoder::link_tp_peers(encs);
    tp_vision_linked = true;
  }

  // Preprocess images ONCE on host, encode in parallel across all TP ranks via
  // 4-GPU TP ViT + Aligner (every rank gets identical full [M_span, 5120] BF16
  // embeddings in local HBM3 — zero rank0->peers broadcast!).
  PreparedVision prepare_vision_inputs_tp(const std::vector<int>& prompt_ids,
                                          const std::vector<ImageInput>& images) {
    if (!env_flag("UMM_DSV41_TP_VISION", true)) {
      DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
      PreparedVision pv = ranks[0]->prepare_vision_inputs(prompt_ids, images);
      broadcast_vision_from_rank0(pv.num_vision_tokens);
      return pv;
    }
    PreparedVision pv;
    if (images.empty()) {
      pv.expanded_ids = prompt_ids;
      pv.is_image_mask.assign(prompt_ids.size(), 0);
      pv.engram_mask.assign(prompt_ids.size(), 1);
      return pv;
    }
    ensure_tp_vision_loaded();
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int> span_lens;
    span_lens.reserve(images.size());
    int total_vis_rows = 0;
    for (const auto& img : images) {
      if (img.width <= 0 || img.height <= 0 ||
          img.rgb_hwc.size() !=
              static_cast<size_t>(img.width) * img.height * 3u) {
        throw std::invalid_argument("dsv41: invalid ImageInput dimensions");
      }
      const VisionImagePlan plan = plan_vision_image_grid(
          img.width, img.height, ranks[0]->cfg_.vision_config);
      const int rows = plan.num_span_tokens();
      span_lens.push_back(rows);
      total_vis_rows += rows;
    }

    // Expand placeholders or match already-expanded kImgTokenId runs.
    int placeholder_count = 0;
    for (int id : prompt_ids) {
      if (id == kImgTokenId) ++placeholder_count;
    }
    if (placeholder_count == static_cast<int>(images.size())) {
      pv.expanded_ids.reserve(prompt_ids.size() + total_vis_rows);
      size_t img_i = 0;
      for (int id : prompt_ids) {
        if (id == kImgTokenId && img_i < span_lens.size()) {
          const int sl = span_lens[img_i++];
          for (int k = 0; k < sl; ++k) {
            pv.vision_positions.push_back(
                static_cast<int>(pv.expanded_ids.size()));
            pv.expanded_ids.push_back(kImgTokenId);
          }
        } else {
          pv.expanded_ids.push_back(id);
        }
      }
    } else if (placeholder_count == total_vis_rows) {
      pv.expanded_ids = prompt_ids;
      pv.vision_positions.reserve(total_vis_rows);
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == kImgTokenId) {
          pv.vision_positions.push_back(static_cast<int>(i));
        }
      }
    } else {
      throw std::invalid_argument(
          "dsv41: image placeholder count mismatch in prompt_ids");
    }

    pv.num_vision_tokens = total_vis_rows;
    pv.is_image_mask.assign(pv.expanded_ids.size(), 0);
    pv.engram_mask.assign(pv.expanded_ids.size(), 1);
    for (int p : pv.vision_positions) {
      pv.is_image_mask[static_cast<size_t>(p)] = 1;
      pv.engram_mask[static_cast<size_t>(p)] = 0;
    }

    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->ensure_vision_buf(total_vis_rows);
      size_t row_off = 0;
      for (size_t i = 0; i < images.size(); ++i) {
        VisionEncodeOutput out = impl->vision_->encode_rgb_span_to_device_bf16(
            images[i].rgb_hwc.data(), images[i].height, images[i].width,
            impl->stream_);
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            impl->vision_embeds_dev_ + row_off * kHidden,
            out.embeddings_bf16_dev,
            static_cast<size_t>(out.num_rows) * kHidden * sizeof(bf16),
            cudaMemcpyDeviceToDevice, impl->stream_));
        row_off += static_cast<size_t>(out.num_rows);
      }
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          impl->vision_pos_dev_, pv.vision_positions.data(),
          static_cast<size_t>(total_vis_rows) * sizeof(int),
          cudaMemcpyHostToDevice, impl->stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    pv.vision_ms = ms_since(t0);
    return pv;
  }

  // Broadcast rank 0's encoded vision embeddings + positions to ranks 1..W-1 over NVLink P2P.
  void broadcast_vision_from_rank0(int n_vis) {
    if (n_vis <= 0) return;
    const size_t emb_bytes = static_cast<size_t>(n_vis) * kHidden * sizeof(bf16);
    const size_t pos_bytes = static_cast<size_t>(n_vis) * sizeof(int);
    run_parallel([&](int r) {
      if (r == 0) return;
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->ensure_vision_buf(n_vis);
      DSV41_CUDA_CHECK(cudaMemcpyPeerAsync(
          impl->vision_embeds_dev_, gpus[static_cast<size_t>(r)],
          ranks[0]->vision_embeds_dev_, gpus[0], emb_bytes, impl->stream_));
      DSV41_CUDA_CHECK(cudaMemcpyPeerAsync(
          impl->vision_pos_dev_, gpus[static_cast<size_t>(r)],
          ranks[0]->vision_pos_dev_, gpus[0], pos_bytes, impl->stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
  }

  // Lockstep TP=2/TP=4 decode loop with fast spin-sync, async Host-RAM Engram
  // prefetch overlapped with L0/L1..L13, DSpark k=5 verify, and mid-decode live frame inject.
  void run_decode_loop_tp(int first_tok, int max_new_tokens, bool use_dspark,
                          GenResult& res, const TokenCallback& on_token,
                          const AbortCallback& abort_cb,
                          const SamplingOptions& sampling,
                          const std::string* live_sid = nullptr,
                          const Engine::LiveFrameCallback& on_live_frame = nullptr) {
    if (max_new_tokens <= 0) return;
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before first decode token");
    }
    int cur_tok = first_tok;
    res.ids.push_back(cur_tok);
    if (cur_tok != kEosId && on_token && !on_token(cur_tok)) {
      throw GenerationAborted("aborted by stream callback on first token");
    }
    if (cur_tok == kEosId || static_cast<int>(res.ids.size()) >= max_new_tokens) {
      res.peak_bytes = ranks[0]->peak_bytes_;
      return;
    }

    const bool can_dspark = use_dspark && ranks[0]->enable_dspark_ &&
                            ranks[0]->weights_->dspark.loaded &&
                            sampling.temperature <= 0.0f;
    const bool has_eng =
        (ranks[0]->engram_ && ranks[0]->engram_->tables_loaded());
    const bool greedy = (sampling.temperature <= 0.0f);

    // Initialize text decode masks & pre-capture segmented CUDA Graphs on all
    // ranks in lockstep before step 0!
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->init_text_decode_masks(can_dspark ? kDsparkVerifyWidth : 1);
      if (impl->use_cuda_graph_) {
        if (can_dspark) {
          impl->ensure_segmented_graph(impl->graph_m6_, kDsparkVerifyWidth,
                                       greedy);
          impl->ensure_dspark_graph(greedy);
          impl->ensure_dspark_inject_graphs();
        } else {
          impl->ensure_segmented_graph(impl->graph_m1_, 1, greedy);
        }
      }
    });

    struct SpinGuard {
      FullTpCluster* self;
      ~SpinGuard() { self->fast_spin.store(false, std::memory_order_release); }
    } spin_guard{this};
    fast_spin.store(true, std::memory_order_release);

    const bool use_graph = ranks[0]->use_cuda_graph_;
    const bool prof_steps = env_flag("UMM_DSV41_PROFILE_STEPS", false);
    cudaEvent_t ev_v0 = nullptr, ev_v1 = nullptr, ev_v2 = nullptr;
    cudaEvent_t ev_f0 = nullptr, ev_f1 = nullptr, ev_f2 = nullptr;
    double prof_seg0_ms = 0.0, prof_seg1_9_ms = 0.0;
    double prof_inject_ms = 0.0, prof_draft_ms = 0.0;
    int prof_verify_n = 0, prof_draft_n = 0;
    struct ProfGuard {
      int dev0;
      cudaEvent_t *a, *b, *c, *d, *e, *f;
      ~ProfGuard() {
        if (*a) {
          cudaSetDevice(dev0);
          cudaEventDestroy(*a);
          cudaEventDestroy(*b);
          cudaEventDestroy(*c);
          cudaEventDestroy(*d);
          cudaEventDestroy(*e);
          cudaEventDestroy(*f);
        }
      }
    } prof_guard{gpus[0], &ev_v0, &ev_v1, &ev_v2, &ev_f0, &ev_f1, &ev_f2};
    if (prof_steps) {
      DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_v0));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_v1));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_v2));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_f0));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_f1));
      DSV41_CUDA_CHECK(cudaEventCreate(&ev_f2));
    }

    const auto t_dec = std::chrono::steady_clock::now();
    bool draft_ready = false;
    if (can_dspark &&
        ranks[0]->cur_pos_ + kDsparkVerifyWidth < ranks[0]->max_seq_ &&
        ranks[0]->cur_pos_ + ranks[0]->rope_offset_ + kDsparkVerifyWidth <
            ranks[0]->rope_max_pos_) {
      const int init_pos = ranks[0]->cur_pos_;
      run_parallel([&](int r) {
        ranks[static_cast<size_t>(r)]->run_dspark_draft(
            cur_tok, init_pos, sampling, /*copy_to_host=*/(r == 0),
            /*sync_host=*/(r == 0));
      });
      draft_ready = true;
    }

    while (static_cast<int>(res.ids.size()) < max_new_tokens) {
      if (abort_cb && abort_cb()) {
        throw GenerationAborted("aborted during TP decode");
      }
      if (ranks[0]->cur_pos_ + kDsparkVerifyWidth >= ranks[0]->max_seq_ ||
          ranks[0]->cur_pos_ + ranks[0]->rope_offset_ + kDsparkVerifyWidth >=
              ranks[0]->rope_max_pos_) {
        break;
      }

      // Full-duplex mid-decode live video frame injection across all TP ranks!
      if (live_sid != nullptr && res.decode_steps >= 1 &&
          ranks[0]->has_live_frame_.load(std::memory_order_acquire)) {
        Engine::Impl::PendingLiveVisualFrame live_f;
        if (ranks[0]->take_pending_live_frame(*live_sid, live_f)) {
          fast_spin.store(false, std::memory_order_release);
          int next_tok = -1;
          if (inject_live_frame_mid_decode_tp(*live_sid, cur_tok, live_f,
                                              can_dspark, sampling, next_tok) &&
              next_tok >= 0) {
            if (on_live_frame) {
              on_live_frame(ranks[0]->visual_sessions_.at(*live_sid).stats);
            }
            cur_tok = next_tok;
            res.ids.push_back(cur_tok);
            ++res.decode_steps;
            draft_ready = false;
            if (cur_tok == kEosId) break;
            if (on_token && !on_token(cur_tok)) {
              throw GenerationAborted("aborted by callback after live frame");
            }
            fast_spin.store(true, std::memory_order_release);
            const int new_pos = ranks[0]->cur_pos_;
            run_parallel([&](int r) {
              auto* impl = ranks[static_cast<size_t>(r)];
              impl->init_text_decode_masks(can_dspark ? kDsparkVerifyWidth : 1);
              if (can_dspark &&
                  new_pos + kDsparkVerifyWidth < impl->max_seq_ &&
                  new_pos + impl->rope_offset_ + kDsparkVerifyWidth <
                      impl->rope_max_pos_) {
                impl->run_dspark_draft(cur_tok, new_pos, sampling, (r == 0),
                                       (r == 0));
              }
            });
            draft_ready =
                (can_dspark &&
                 new_pos + kDsparkVerifyWidth < ranks[0]->max_seq_ &&
                 new_pos + ranks[0]->rope_offset_ + kDsparkVerifyWidth <
                     ranks[0]->rope_max_pos_);
            continue;
          }
          fast_spin.store(true, std::memory_order_release);
        }
      }

      if (!can_dspark) {
        const int pos = ranks[0]->cur_pos_;
        if (use_graph) {
          // Kick off Seg 0 (Embed + L0) on all 4 GPUs BEFORE CPU Engram gather!
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            DSV41_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, &cur_tok, sizeof(int),
                                             cudaMemcpyHostToDevice,
                                             impl->stream_));
            impl->launch_decode_seg0(1, pos, greedy);
          });
          if (has_eng) {
            DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
            res.engram_h2d_ms += ranks[0]->compute_engram_cpu_only(
                &cur_tok, nullptr, pos, 1, /*record_history=*/true);
          }
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (has_eng) {
              if (r != 0 && impl->engram_session_) {
                if (static_cast<int>(impl->engram_hist_ids_.size()) < pos + 1) {
                  impl->engram_hist_ids_.resize(static_cast<size_t>(pos + 1), kPadId);
                  impl->engram_hist_mask_.resize(static_cast<size_t>(pos + 1), 1);
                }
                impl->engram_hist_ids_[static_cast<size_t>(pos)] = cur_tok;
                impl->engram_hist_mask_[static_cast<size_t>(pos)] = 1;
              }
              impl->upload_engram_async_from_host(ranks[0]->h_engram_pinned_, 1);
            }
            impl->launch_decode_seg1_to_9(1, pos, has_eng, sampling, pos, false);
            if (r == 0) {
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
                  cudaMemcpyDeviceToHost, impl->stream_));
              DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
            }
            impl->cur_pos_ = pos + 1;
          });
        } else {
          if (has_eng) {
            DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
            res.engram_h2d_ms += ranks[0]->compute_engram_cpu_only(
                &cur_tok, nullptr, pos, 1, /*record_history=*/true);
          }
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (has_eng) {
              if (r != 0 && impl->engram_session_) {
                if (static_cast<int>(impl->engram_hist_ids_.size()) < pos + 1) {
                  impl->engram_hist_ids_.resize(static_cast<size_t>(pos + 1), kPadId);
                  impl->engram_hist_mask_.resize(static_cast<size_t>(pos + 1), 1);
                }
                impl->engram_hist_ids_[static_cast<size_t>(pos)] = cur_tok;
                impl->engram_hist_mask_[static_cast<size_t>(pos)] = 1;
              }
              impl->upload_engram_async_from_host(ranks[0]->h_engram_pinned_, 1);
            }
            DSV41_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, &cur_tok, sizeof(int),
                                             cudaMemcpyHostToDevice,
                                             impl->stream_));
            impl->forward_decode_or_verify(1, pos, has_eng, sampling, pos);
            if (r == 0) {
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
                  cudaMemcpyDeviceToHost, impl->stream_));
              DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
            }
            impl->cur_pos_ = pos + 1;
          });
        }
        cur_tok = ranks[0]->h_pinned_out_[0];
        res.ids.push_back(cur_tok);
        ++res.decode_steps;
        if (cur_tok == kEosId) break;
        if (on_token && !on_token(cur_tok)) {
          run_parallel([&](int r) {
            DSV41_CUDA_CHECK(cudaStreamSynchronize(
                ranks[static_cast<size_t>(r)]->stream_));
          });
          res.decode_ms = ms_since(t_dec);
          res.peak_bytes = ranks[0]->peak_bytes_;
          throw GenerationAborted("aborted by stream callback during TP m=1");
        }
      } else {
        const int anchor_pos = ranks[0]->cur_pos_;
        if (!draft_ready) {
          run_parallel([&](int r) {
            ranks[static_cast<size_t>(r)]->run_dspark_draft(
                cur_tok, anchor_pos, sampling, (r == 0), (r == 0));
          });
          draft_ready = true;
        }
        if (use_graph) {
          // 1a. Kick off Seg 0 (Embed + L0, ~210 us GPU) on all 4 GPUs FIRST,
          //     reading `d_draft_tokens_` directly (zero d_ids_ copy, zero SWA backup!).
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (prof_steps && r == 0) {
              DSV41_CUDA_CHECK(cudaEventRecord(ev_v0, impl->stream_));
            }
            impl->launch_decode_seg0(kDsparkVerifyWidth, anchor_pos, greedy);
            if (prof_steps && r == 0) {
              DSV41_CUDA_CHECK(cudaEventRecord(ev_v1, impl->stream_));
            }
          });
          // 1b. CONCURRENTLY while GPUs execute Embed + L0, Rank 0 CPU hashes &
          //     gathers 288 Engram rows (~51 us << 210 us -> 0.00 us critical path!).
          if (has_eng) {
            DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
            res.engram_h2d_ms += ranks[0]->compute_engram_cpu_only(
                ranks[0]->h_pinned_draft_, nullptr, anchor_pos,
                kDsparkVerifyWidth, /*record_history=*/false);
          }
          // 2. Upload 73.7 KB Engram on side stream + launch monolithic Seg 1
          //    (ALL L1..L39 + 8 devpos compressors/indexers + LM Head + greedy
          //    tp_sample & spec_verify in ONE graph launch!). Only rank 0 syncs!
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (has_eng) {
              impl->upload_engram_async_from_host(ranks[0]->h_engram_pinned_,
                                                  kDsparkVerifyWidth);
            }
            impl->launch_decode_seg1_to_9(kDsparkVerifyWidth, anchor_pos,
                                          has_eng, sampling, anchor_pos,
                                          /*run_greedy_verify_if_m6=*/true);
            if (r == 0) {
              if (prof_steps) {
                DSV41_CUDA_CHECK(cudaEventRecord(ev_v2, impl->stream_));
              }
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_, impl->d_accepted_out_,
                  kDsparkVerifyWidth * sizeof(int), cudaMemcpyDeviceToHost,
                  impl->stream_));
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_ + kDsparkVerifyWidth,
                  impl->d_num_accepted_, sizeof(int), cudaMemcpyDeviceToHost,
                  impl->stream_));
              DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
            }
          });
          if (prof_steps) {
            float ms0 = 0.0f, ms19 = 0.0f;
            DSV41_CUDA_CHECK(cudaEventElapsedTime(&ms0, ev_v0, ev_v1));
            DSV41_CUDA_CHECK(cudaEventElapsedTime(&ms19, ev_v1, ev_v2));
            prof_seg0_ms += ms0;
            prof_seg1_9_ms += ms19;
            ++prof_verify_n;
          }
        } else {
          if (has_eng) {
            DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
            res.engram_h2d_ms += ranks[0]->compute_engram_cpu_only(
                ranks[0]->h_pinned_draft_, nullptr, anchor_pos,
                kDsparkVerifyWidth, /*record_history=*/false);
          }
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (has_eng) {
              impl->upload_engram_async_from_host(ranks[0]->h_engram_pinned_,
                                                  kDsparkVerifyWidth);
            }
            impl->forward_decode_or_verify(kDsparkVerifyWidth, anchor_pos,
                                           has_eng, sampling, anchor_pos,
                                           /*run_greedy_verify_if_m6=*/true);
            if (r == 0) {
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_, impl->d_accepted_out_,
                  kDsparkVerifyWidth * sizeof(int), cudaMemcpyDeviceToHost,
                  impl->stream_));
              DSV41_CUDA_CHECK(cudaMemcpyAsync(
                  impl->h_pinned_out_ + kDsparkVerifyWidth,
                  impl->d_num_accepted_, sizeof(int), cudaMemcpyDeviceToHost,
                  impl->stream_));
              DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
            }
          });
        }

        const int n_acc = std::clamp(
            ranks[0]->h_pinned_out_[kDsparkVerifyWidth], 0, kDsparkBlockSize);
        const int commit_len = n_acc + 1;
        ++res.mtp_rounds;
        res.mtp_accepted += n_acc;

        bool hit_eos = false;
        bool cb_abort = false;
        int emitted_in_step = 0;
        for (int k = 0; k < commit_len; ++k) {
          if (static_cast<int>(res.ids.size()) >= max_new_tokens) break;
          const int tok = ranks[0]->h_pinned_out_[k];
          res.ids.push_back(tok);
          ++res.decode_steps;
          ++emitted_in_step;
          if (tok == kEosId) {
            hit_eos = true;
            break;
          }
          if (on_token && !on_token(tok)) {
            cb_abort = true;
            break;
          }
        }
        const int actual_commit = std::min(commit_len, emitted_in_step);
        if (actual_commit > 0) {
          cur_tok = ranks[0]->h_pinned_out_[actual_commit - 1];
          const int next_pos = anchor_pos + actual_commit;
          const bool continue_decode =
              !hit_eos && !cb_abort &&
              static_cast<int>(res.ids.size()) < max_new_tokens &&
              (next_pos + kDsparkVerifyWidth < ranks[0]->max_seq_) &&
              !(abort_cb && abort_cb());

          // 3. Fused Finalize (O(1) comp carry + graphed dspark_inject_context) +
          //    Next Round's DSpark k=5 Draft in ONE `run_parallel` with ZERO gap!
          //    Commit ONLY `actual_commit` tokens so mid-batch stops (thinking cap
          //    or EOS) keep GPU `cur_pos_` in exact lockstep with `sess.ctrl`!
          run_parallel([&](int r) {
            auto* impl = ranks[static_cast<size_t>(r)];
            if (impl->engram_session_) {
              impl->engram_hist_ids_.resize(
                  static_cast<size_t>(anchor_pos + actual_commit), kPadId);
              impl->engram_hist_mask_.resize(
                  static_cast<size_t>(anchor_pos + actual_commit), 1);
              for (int k = 0; k < actual_commit; ++k) {
                impl->engram_hist_ids_[static_cast<size_t>(anchor_pos + k)] =
                    ranks[0]->h_pinned_draft_[k];
                impl->engram_hist_mask_[static_cast<size_t>(anchor_pos + k)] = 1;
              }
            }
            if (prof_steps && r == 0) {
              DSV41_CUDA_CHECK(cudaEventRecord(ev_f0, impl->stream_));
            }
            impl->finalize_verify_state(anchor_pos, actual_commit);
            if (prof_steps && r == 0) {
              DSV41_CUDA_CHECK(cudaEventRecord(ev_f1, impl->stream_));
            }
            if (continue_decode) {
              impl->run_dspark_draft(cur_tok, next_pos, sampling,
                                     /*copy_to_host=*/(r == 0),
                                     /*sync_host=*/false);
              if (prof_steps && r == 0) {
                DSV41_CUDA_CHECK(cudaEventRecord(ev_f2, impl->stream_));
              }
              if (r == 0) {
                DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
              }
            } else {
              DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
            }
          });
          if (prof_steps && continue_decode) {
            float msi = 0.0f, msd = 0.0f;
            DSV41_CUDA_CHECK(cudaEventElapsedTime(&msi, ev_f0, ev_f1));
            DSV41_CUDA_CHECK(cudaEventElapsedTime(&msd, ev_f1, ev_f2));
            prof_inject_ms += msi;
            prof_draft_ms += msd;
            ++prof_draft_n;
          }
          draft_ready = continue_decode;
        } else {
          draft_ready = false;
        }

        if (cb_abort) {
          res.decode_ms = ms_since(t_dec);
          res.peak_bytes = ranks[0]->peak_bytes_;
          throw GenerationAborted("aborted by stream callback during TP DSpark");
        }
        if (hit_eos) break;
      }
    }
    if (!can_dspark) {
      run_parallel([&](int r) {
        DSV41_CUDA_CHECK(
            cudaStreamSynchronize(ranks[static_cast<size_t>(r)]->stream_));
      });
    }
    res.decode_ms = ms_since(t_dec);
    res.peak_bytes = ranks[0]->peak_bytes_;
    if (prof_steps && prof_verify_n > 0) {
      const double dn = std::max(1, prof_draft_n);
      const double vn = static_cast<double>(prof_verify_n);
      std::fprintf(
          stderr,
          "[dsv41-prof] rounds=%d avg_ms: wall=%.3f seg0=%.3f seg1_9=%.3f "
          "inject=%.3f draft=%.3f engram_cpu_overlapped=%.3f\n",
          prof_verify_n, res.decode_ms / vn, prof_seg0_ms / vn,
          prof_seg1_9_ms / vn, prof_inject_ms / dn, prof_draft_ms / dn,
          res.engram_h2d_ms / vn);
    }
  }

  GenResult generate(const std::vector<int>& prompt_ids,
                     const std::vector<ImageInput>& images, int max_new_tokens,
                     bool use_dspark, const TokenCallback& on_token,
                     const AbortCallback& abort_cb,
                     const SamplingOptions& sampling) {
    if (prompt_ids.empty()) {
      throw std::invalid_argument("dsv41: empty prompt_ids");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before TP generate");
    }
    run_parallel([&](int r) {
      if (!ranks[static_cast<size_t>(r)]->live_visual_session_id_.empty()) {
        ranks[static_cast<size_t>(r)]->offload_live_visual_session(false);
      }
    });

    const PreparedVision pv = prepare_vision_inputs_tp(prompt_ids, images);

    const int p_len = static_cast<int>(pv.expanded_ids.size());
    if (p_len >= ranks[0]->max_seq_) {
      throw std::runtime_error("dsv41: prompt exceeds max_seq");
    }

    const bool run_ds =
        use_dspark && ranks[0]->enable_dspark_ && ranks[0]->weights_->dspark.loaded;
    GenResult res;
    res.load_ms = ranks[0]->load_ms_;
    res.vision_ms = pv.vision_ms;
    res.vision_tokens = pv.num_vision_tokens;

    const auto t_pre = std::chrono::steady_clock::now();
    int best_lcp = 0;
    const int hit_idx =
        images.empty()
            ? ranks[0]->find_best_prefix_hit(pv.expanded_ids, run_ds, &best_lcp)
            : -1;
    int first_tok = 0;

    if (hit_idx >= 0 && sampling.temperature <= 0.0f) {
      const auto& pe0 =
          ranks[0]->prefix_cache_[static_cast<size_t>(hit_idx)];
      const bool full_match = (best_lcp == pe0.len);
      const bool zero_reuse =
          full_match && pe0.len == p_len && pe0.has_first_tok;
      const int restore_len =
          full_match ? pe0.len : std::max(0, ((best_lcp - kSwaWindow) / 2) * 2);
      res.prefix_cache_hit_tokens = restore_len;
      res.prefill_tokens = p_len - restore_len;
      run_parallel([&](int r) {
        auto* impl = ranks[static_cast<size_t>(r)];
        const auto& pe = impl->prefix_cache_[static_cast<size_t>(hit_idx)];
        if (full_match) {
          impl->restore_live_kv_from(pe);
        } else {
          impl->restore_prefix_live_kv_from(pe, restore_len);
        }
        if (!zero_reuse && p_len > restore_len) {
          impl->prefill_slice(pv.expanded_ids.data() + restore_len, nullptr,
                              nullptr, restore_len, p_len - restore_len, run_ds,
                              /*compute_last_logits=*/true, sampling, nullptr,
                              nullptr, 0);
          if (r == 0) {
            DSV41_CUDA_CHECK(cudaMemcpyAsync(
                impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
                cudaMemcpyDeviceToHost, impl->stream_));
          }
          DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
        }
      });
      first_tok = zero_reuse
                      ? ranks[0]
                            ->prefix_cache_[static_cast<size_t>(hit_idx)]
                            .first_gen_tok
                      : ranks[0]->h_pinned_out_[0];
    } else {
      res.prefill_tokens = p_len;
      double eng_ms = 0.0;
      run_parallel([&](int r) {
        auto* impl = ranks[static_cast<size_t>(r)];
        impl->reset_cache();
        double em = 0.0;
        impl->prefill_slice(
            pv.expanded_ids.data(),
            pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
            pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr, 0, p_len,
            run_ds, /*compute_last_logits=*/true, sampling,
            pv.num_vision_tokens > 0 ? impl->vision_embeds_dev_ : nullptr,
            pv.num_vision_tokens > 0 ? impl->vision_pos_dev_ : nullptr,
            pv.num_vision_tokens, &em);
        if (r == 0) {
          eng_ms = em;
          DSV41_CUDA_CHECK(cudaMemcpyAsync(
              impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
              cudaMemcpyDeviceToHost, impl->stream_));
        }
        DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      });
      res.engram_h2d_ms += eng_ms;
      first_tok = ranks[0]->h_pinned_out_[0];
    }
    // Exclude the host prefix-snapshot copy from prefill/TTFT timing.
    res.prefill_ms = ms_since(t_pre);
    if (hit_idx < 0 && images.empty() && sampling.temperature <= 0.0f) {
      run_parallel([&](int r) {
        ranks[static_cast<size_t>(r)]->save_prefix_snapshot(
            pv.expanded_ids, run_ds, true, first_tok);
      });
    }

    run_decode_loop_tp(first_tok, max_new_tokens, run_ds, res, on_token,
                       abort_cb, sampling);
    return res;
  }

  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    const std::vector<ImageInput>& images,
                                    bool first_call) {
    const PreparedVision pv = prepare_vision_inputs_tp(ids, images);
    std::vector<std::vector<float>> shards(static_cast<size_t>(world));
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      if (first_call) impl->reset_cache();
      const int m = static_cast<int>(pv.expanded_ids.size());
      impl->prefill_slice(
          pv.expanded_ids.data(),
          pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
          pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr,
          impl->cur_pos_, m, /*inject_dspark_ctx=*/false,
          /*compute_last_logits=*/true, SamplingOptions{},
          pv.num_vision_tokens > 0 ? impl->vision_embeds_dev_ : nullptr,
          pv.num_vision_tokens > 0 ? impl->vision_pos_dev_ : nullptr,
          pv.num_vision_tokens);
      shards[static_cast<size_t>(r)].resize(
          static_cast<size_t>(impl->vocab_loc_));
      DSV41_CUDA_CHECK(cudaMemcpyAsync(
          shards[static_cast<size_t>(r)].data(), impl->d_logits_shard_,
          static_cast<size_t>(impl->vocab_loc_) * sizeof(float),
          cudaMemcpyDeviceToHost, impl->stream_));
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    std::vector<float> full(kVocabSize, 0.0f);
    for (int r = 0; r < world; ++r) {
      const auto* impl = ranks[static_cast<size_t>(r)];
      std::memcpy(full.data() + impl->vocab_start_,
                  shards[static_cast<size_t>(r)].data(),
                  static_cast<size_t>(impl->vocab_loc_) * sizeof(float));
    }
    return full;
  }

  int preload_prefix(const std::vector<int>& prefix_ids, bool use_dspark) {
    const int n = static_cast<int>(prefix_ids.size());
    if (n <= 0 || n >= ranks[0]->max_seq_) return 0;
    const bool run_ds =
        use_dspark && ranks[0]->enable_dspark_ && ranks[0]->weights_->dspark.loaded;
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->reset_cache();
      impl->prefill_slice(prefix_ids.data(), nullptr, nullptr, 0, n, run_ds,
                          /*compute_last_logits=*/true, SamplingOptions{},
                          nullptr, nullptr, 0);
      if (r == 0) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
            cudaMemcpyDeviceToHost, impl->stream_));
      }
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    const int first_tok = ranks[0]->h_pinned_out_[0];
    run_parallel([&](int r) {
      ranks[static_cast<size_t>(r)]->save_prefix_snapshot(prefix_ids, run_ds,
                                                          true, first_tok);
    });
    return n;
  }

  // ---- TP=2/TP=4 PR #1 visual_shared streaming methods ----------------------

  Engine::StreamVisualMemoryStats stream_visual_reset(
      const std::string& session_id, const std::vector<int>& system_prefix_ids,
      const Engine::StreamVisualMemoryConfig& cfg) {
    // Lockstep prefix-cache decision on rank 0 so all 4 TP ranks take the exact
    // same restore/prefill branch (zero NVSwitch collective divergence!).
    const bool track_ds = ranks[0]->enable_dspark_ && ranks[0]->weights_->dspark.loaded;
    int best_lcp = 0;
    int hit_idx = ranks[0]->find_best_prefix_hit(system_prefix_ids, track_ds, &best_lcp);
    if (hit_idx >= 0) {
      // Verify every rank holds the matching prefix entry before lockstep restore.
      const int expect_len = ranks[0]->prefix_cache_[static_cast<size_t>(hit_idx)].len;
      for (int r = 1; r < static_cast<int>(ranks.size()); ++r) {
        if (hit_idx >= static_cast<int>(ranks[static_cast<size_t>(r)]->prefix_cache_.size()) ||
            ranks[static_cast<size_t>(r)]->prefix_cache_[static_cast<size_t>(hit_idx)].len != expect_len) {
          hit_idx = -1;
          best_lcp = 0;
          break;
        }
      }
    }
    Engine::StreamVisualMemoryStats s0;
    run_parallel([&](int r) {
      auto st = ranks[static_cast<size_t>(r)]->stream_visual_reset(
          session_id, system_prefix_ids, cfg, hit_idx, best_lcp);
      if (r == 0) s0 = std::move(st);
    });
    return s0;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_frame(
      const std::string& session_id, const std::vector<int>& frame_token_ids,
      const ImageInput& frame_image) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_frame: unknown session " +
                               session_id);
    }
    ranks[0]->clear_pending_live_frame(session_id);
    auto& sess0 = it0->second;

    const std::vector<ImageInput> imgs{frame_image};
    const PreparedVision pv = prepare_vision_inputs_tp(frame_token_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());

    const int store_len_before = sess0.ctrl->store_len(0);
    const int nprev = sess0.ctrl->begin_chunk(pv.expanded_ids);
    const int prev_start = sess0.stats.prefix_tokens + store_len_before;

    const auto t_pre0 = std::chrono::steady_clock::now();
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->ensure_visual_session_resident(session_id);
      if (impl->cur_pos_ + m + 32 > impl->max_seq_ ||
          impl->cur_pos_ + impl->rope_offset_ + m + 32 > impl->rope_max_pos_) {
        throw std::runtime_error(
            "stream_visual_append_frame: frame exceeds max_seq/rope headroom");
      }
      impl->prefill_slice(
          pv.expanded_ids.data(), pv.is_image_mask.data(), pv.engram_mask.data(),
          impl->cur_pos_, m, sess0.track_dspark, /*compute_last_logits=*/false,
          SamplingOptions{}, impl->vision_embeds_dev_, impl->vision_pos_dev_,
          pv.num_vision_tokens);
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    const double prefill_ms = ms_since(t_pre0);

    const auto t_cmp0 = std::chrono::steady_clock::now();
    DSV41_CUDA_CHECK(cudaSetDevice(gpus[0]));
    const double ent =
        ranks[0]->feed_indexer_scores_to_controller(sess0, prev_start, nprev, m);
    const auto plans = sess0.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = ranks[0]->cur_pos_;
      run_parallel([&](int r) {
        ranks[static_cast<size_t>(r)]->compact_live_kv_with_keep_cols(
            keep_cols, old_len, sess0.track_dspark);
      });
      sess0.stats.compactions += 1;
      sess0.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    const double compact_ms = ms_since(t_cmp0);

    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      auto& sess = impl->visual_sessions_.at(session_id);
      sess.live_len = impl->cur_pos_;
      sess.live_rope_offset = impl->rope_offset_;
      impl->live_visual_session_id_ = session_id;
    });

    sess0.stats.frames_ingested += 1;
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.rope_offset = ranks[0]->rope_offset_;
    sess0.stats.over_base_max = sess0.ctrl->stats().over_base_max;
    sess0.stats.last_vision_ms = pv.vision_ms;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.last_compact_ms = compact_ms;
    sess0.stats.last_entropy_mass = ent;
    sess0.stats.resident_tier = "L1_HBM3";
    return sess0.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_text: unknown session " +
                               session_id);
    }
    if (text_token_ids.empty()) return it0->second.stats;
    auto& sess0 = it0->second;
    const int m = static_cast<int>(text_token_ids.size());

    const auto t0 = std::chrono::steady_clock::now();
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->ensure_visual_session_resident(session_id);
      if (impl->cur_pos_ + m + 64 > impl->max_seq_ ||
          impl->cur_pos_ + impl->rope_offset_ + m + 64 > impl->rope_max_pos_) {
        throw std::runtime_error(
            "stream_visual_append_text: tokens exceed max_seq/rope headroom");
      }
      impl->prefill_slice(text_token_ids.data(), nullptr, nullptr,
                          impl->cur_pos_, m, sess0.track_dspark,
                          /*compute_last_logits=*/false, SamplingOptions{},
                          nullptr, nullptr, 0);
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    const double prefill_ms = ms_since(t0);

    (void)sess0.ctrl->begin_chunk(text_token_ids);
    const auto plans = sess0.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = ranks[0]->cur_pos_;
      run_parallel([&](int r) {
        ranks[static_cast<size_t>(r)]->compact_live_kv_with_keep_cols(
            keep_cols, old_len, sess0.track_dspark);
      });
      sess0.stats.compactions += 1;
      sess0.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      auto& sess = impl->visual_sessions_.at(session_id);
      sess.live_len = impl->cur_pos_;
      sess.live_rope_offset = impl->rope_offset_;
      impl->live_visual_session_id_ = session_id;
    });
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.rope_offset = ranks[0]->rope_offset_;
    sess0.stats.over_base_max = sess0.ctrl->stats().over_base_max;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.resident_tier = "L1_HBM3";
    return sess0.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3) {
    size_t total_bytes = 0;
    std::vector<size_t> rank_bytes(static_cast<size_t>(world), 0);
    Engine::StreamVisualMemoryStats s0;
    run_parallel([&](int r) {
      auto st = ranks[static_cast<size_t>(r)]->stream_visual_offload(
          session_id, spill_to_l3);
      rank_bytes[static_cast<size_t>(r)] = st.offload_bytes;
      if (r == 0) s0 = std::move(st);
    });
    for (size_t b : rank_bytes) total_bytes += b;
    s0.offload_bytes = total_bytes;
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 != ranks[0]->visual_sessions_.end()) {
      it0->second.stats.offload_bytes = total_bytes;
    }
    return s0;
  }

  bool inject_live_frame_mid_decode_tp(
      const std::string& session_id, int cur_tok,
      const Engine::Impl::PendingLiveVisualFrame& live_f, bool track_dspark,
      const SamplingOptions& sampling, int& next_tok_out) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) return false;
    auto& sess0 = it0->second;

    std::vector<int> bridge_ids;
    bridge_ids.reserve(live_f.frame_token_ids.size() + 2);
    if (cur_tok >= 0 && cur_tok != kEosId) bridge_ids.push_back(cur_tok);
    bridge_ids.insert(bridge_ids.end(), live_f.frame_token_ids.begin(),
                      live_f.frame_token_ids.end());

    const std::vector<ImageInput> imgs{live_f.image};
    const PreparedVision pv = prepare_vision_inputs_tp(bridge_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (ranks[0]->cur_pos_ + m + 32 > ranks[0]->max_seq_ ||
        ranks[0]->cur_pos_ + ranks[0]->rope_offset_ + m + 32 >
            ranks[0]->rope_max_pos_) {
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->prefill_slice(
          pv.expanded_ids.data(), pv.is_image_mask.data(), pv.engram_mask.data(),
          impl->cur_pos_, m, track_dspark, /*compute_last_logits=*/true,
          sampling, impl->vision_embeds_dev_, impl->vision_pos_dev_,
          pv.num_vision_tokens);
      if (r == 0) {
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
            cudaMemcpyDeviceToHost, impl->stream_));
      }
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      impl->visual_sessions_.at(session_id).live_len = impl->cur_pos_;
      impl->visual_sessions_.at(session_id).live_rope_offset = impl->rope_offset_;
      impl->live_visual_session_id_ = session_id;
    });
    const double prefill_ms = ms_since(t0);

    if (sess0.ctrl) {
      (void)sess0.ctrl->begin_chunk(pv.expanded_ids);
      const auto plans = sess0.ctrl->step_evict(nullptr);
      if (!plans.empty() && plans[0].changed) {
        const auto& keep_cols = plans[0].keep_cols[0];
        const int old_len = ranks[0]->cur_pos_;
        run_parallel([&](int r) {
          auto* impl = ranks[static_cast<size_t>(r)];
          impl->compact_live_kv_with_keep_cols(keep_cols, old_len, track_dspark);
          impl->visual_sessions_.at(session_id).live_len = impl->cur_pos_;
          impl->visual_sessions_.at(session_id).live_rope_offset =
              impl->rope_offset_;
          impl->live_visual_session_id_ = session_id;
        });
        sess0.stats.compactions += 1;
        sess0.stats.evicted_tokens +=
            std::max(0, old_len - static_cast<int>(keep_cols.size()));
      }
    }
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->save_rollback_tail(track_dspark);
    });
    sess0.stats.frames_ingested += 1;
    sess0.stats.live_frames_injected += 1;
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.rope_offset = ranks[0]->rope_offset_;
    sess0.stats.last_vision_ms = pv.vision_ms;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.over_base_max = sess0.ctrl ? sess0.ctrl->stats().over_base_max : 0;
    next_tok_out = ranks[0]->h_pinned_out_[0];
    return true;
  }

  GenResult stream_visual_query(
      const std::string& session_id, const std::vector<int>& query_token_ids,
      int max_new_tokens, bool use_dspark, const TokenCallback& on_token,
      const AbortCallback& abort_cb, bool commit_to_stream,
      const Engine::LiveFrameCallback& on_live_frame,
      const SamplingOptions& sampling,
      const ImageInput* attached_image = nullptr) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_query: unknown session " +
                               session_id);
    }
    if (query_token_ids.empty()) {
      throw std::invalid_argument("stream_visual_query: empty query_token_ids");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before TP stream_visual_query");
    }
    ranks[0]->clear_pending_live_frame(session_id);
    auto& sess0 = it0->second;
    const bool run_ds = use_dspark && ranks[0]->enable_dspark_ &&
                        ranks[0]->weights_->dspark.loaded && sess0.track_dspark;

    PreparedVision pv;
    const std::vector<int>* eff_ids = &query_token_ids;
    if (attached_image != nullptr) {
      const std::vector<ImageInput> imgs{*attached_image};
      pv = prepare_vision_inputs_tp(query_token_ids, imgs);
      eff_ids = &pv.expanded_ids;
    }

    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      impl->ensure_visual_session_resident(session_id);
      if (!commit_to_stream) {
        auto& sr = impl->visual_sessions_.at(session_id);
        if (sr.snapshot.len != sr.live_len ||
            sr.snapshot.rope_offset != sr.live_rope_offset) {
          impl->snapshot_live_kv_into(sr.snapshot, impl->cur_pos_,
                                      sr.track_dspark, /*to_host=*/true);
          sr.stats.offload_bytes = sr.snapshot.total_bytes;
        }
        impl->live_visual_session_id_.clear();
      }
    });

    const int base_len = ranks[0]->cur_pos_;
    const int64_t base_rope_off = ranks[0]->rope_offset_;
    const int initial_live_frames = sess0.stats.live_frames_injected;
    const int q_len = static_cast<int>(eff_ids->size());
    int clamped_max_new = max_new_tokens;
    {
      const int64_t phys_avail = static_cast<int64_t>(ranks[0]->max_seq_) -
                                 base_len - q_len - kDsparkVerifyWidth;
      const int64_t rope_avail = static_cast<int64_t>(ranks[0]->rope_max_pos_) -
                                 base_len - base_rope_off - q_len -
                                 kDsparkVerifyWidth;
      const int64_t avail = std::max<int64_t>(1, std::min(phys_avail, rope_avail));
      if (clamped_max_new > avail) {
        clamped_max_new = static_cast<int>(avail);
      }
    }

    GenResult res;
    res.load_ms = ranks[0]->load_ms_;
    res.prefill_tokens = q_len;
    res.prefix_cache_hit_tokens = base_len;
    const auto t_pre = std::chrono::steady_clock::now();
    double eng_ms = 0.0;
    Impl::TpPrefillAbortSync tp_abort_sync;
    std::atomic<bool> prefill_aborted{false};
    run_parallel([&](int r) {
      auto* impl = ranks[static_cast<size_t>(r)];
      if (commit_to_stream) {
        impl->save_rollback_tail(run_ds);
      }
      double em = 0.0;
      try {
        impl->prefill_slice(
            eff_ids->data(),
            pv.num_vision_tokens > 0 ? pv.is_image_mask.data() : nullptr,
            pv.num_vision_tokens > 0 ? pv.engram_mask.data() : nullptr, base_len,
            q_len, run_ds, /*compute_last_logits=*/true, sampling,
            pv.num_vision_tokens > 0 ? impl->vision_embeds_dev_ : nullptr,
            pv.num_vision_tokens > 0 ? impl->vision_pos_dev_ : nullptr,
            pv.num_vision_tokens, &em, (r == 0) ? abort_cb : AbortCallback{},
            &tp_abort_sync);
      } catch (const GenerationAborted&) {
        prefill_aborted.store(true, std::memory_order_release);
        return;
      }
      if (r == 0) {
        eng_ms = em;
        DSV41_CUDA_CHECK(cudaMemcpyAsync(
            impl->h_pinned_out_, impl->d_sampled_tokens_, sizeof(int),
            cudaMemcpyDeviceToHost, impl->stream_));
      }
      DSV41_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
    });
    if (prefill_aborted.load(std::memory_order_acquire)) {
      if (commit_to_stream) {
        run_parallel([&](int r) {
          auto* impl = ranks[static_cast<size_t>(r)];
          auto& sr = impl->visual_sessions_.at(session_id);
          if (sr.snapshot.len == base_len &&
              sr.snapshot.rope_offset == impl->rollback_rope_offset_) {
            impl->restore_live_kv_from(sr.snapshot);
          } else {
            impl->rollback_live_kv_to(base_len, run_ds);
          }
          sr.live_len = impl->cur_pos_;
          sr.live_rope_offset = impl->rope_offset_;
          sr.stats.cur_tokens = impl->cur_pos_;
          sr.stats.rope_offset = impl->rope_offset_;
        });
      }
      throw GenerationAborted("aborted mid-TP-prefill");
    }
    res.engram_h2d_ms += eng_ms;
    res.prefill_ms = ms_since(t_pre);
    if (attached_image != nullptr) {
      sess0.stats.frames_ingested += 1;
      sess0.stats.last_vision_ms = pv.vision_ms;
      sess0.stats.last_prefill_ms = res.prefill_ms;
    }
    const int first_tok = ranks[0]->h_pinned_out_[0];

    bool external_aborted = false;
    try {
      run_decode_loop_tp(first_tok, clamped_max_new, run_ds, res, on_token,
                         abort_cb, sampling,
                         commit_to_stream ? &session_id : nullptr,
                         on_live_frame);
    } catch (const GenerationAborted&) {
      if (abort_cb && abort_cb()) external_aborted = true;
      // Non-external callback stop (e.g. thinking_capped / visible_cap_reached):
      // commit written KV cleanly so ctrl stays in exact lockstep with cur_pos_.
    }

    if (commit_to_stream) {
      if (external_aborted) {
        const bool live_injected =
            (sess0.stats.live_frames_injected != initial_live_frames);
        run_parallel([&](int r) {
          auto* impl = ranks[static_cast<size_t>(r)];
          auto& sr = impl->visual_sessions_.at(session_id);
          const int target_len = live_injected ? sr.live_len : base_len;
          if (!live_injected && sr.snapshot.len == base_len &&
              sr.snapshot.rope_offset == impl->rollback_rope_offset_) {
            impl->restore_live_kv_from(sr.snapshot);
          } else {
            impl->rollback_live_kv_to(target_len, run_ds);
          }
          sr.live_len = impl->cur_pos_;
          sr.live_rope_offset = impl->rope_offset_;
          sr.stats.cur_tokens = impl->cur_pos_;
          sr.stats.rope_offset = impl->rope_offset_;
        });
        throw GenerationAborted("aborted during TP stream_visual_query");
      }
      if (sess0.ctrl) {
        const int gen_in_kv =
            std::max(0, ranks[0]->cur_pos_ - (base_len + q_len));
        const int n_append =
            std::min(gen_in_kv, static_cast<int>(res.ids.size()));
        if (attached_image != nullptr) {
          (void)sess0.ctrl->begin_chunk(*eff_ids, /*pin=*/false);
          if (n_append > 0) {
            std::vector<int> gen_only(res.ids.begin(),
                                      res.ids.begin() + n_append);
            (void)sess0.ctrl->begin_chunk(gen_only, /*pin=*/true);
          }
        } else {
          std::vector<int> committed = *eff_ids;
          committed.insert(committed.end(), res.ids.begin(),
                           res.ids.begin() + n_append);
          (void)sess0.ctrl->begin_chunk(committed, /*pin=*/true);
        }
        const auto plans = sess0.ctrl->step_evict(nullptr);
        if (!plans.empty() && plans[0].changed) {
          const auto& keep_cols = plans[0].keep_cols[0];
          const int old_len = ranks[0]->cur_pos_;
          run_parallel([&](int r) {
            ranks[static_cast<size_t>(r)]->compact_live_kv_with_keep_cols(
                keep_cols, old_len, run_ds);
          });
          sess0.stats.compactions += 1;
          sess0.stats.evicted_tokens +=
              std::max(0, old_len - static_cast<int>(keep_cols.size()));
        }
        sess0.stats.over_base_max = sess0.ctrl->stats().over_base_max;
      }
      run_parallel([&](int r) {
        auto* impl = ranks[static_cast<size_t>(r)];
        auto& sr = impl->visual_sessions_.at(session_id);
        sr.live_len = impl->cur_pos_;
        sr.live_rope_offset = impl->rope_offset_;
        sr.stats.cur_tokens = impl->cur_pos_;
        sr.stats.rope_offset = impl->rope_offset_;
        sr.stats.committed_turns += 1;
        sr.stats.resident_tier = "L1_HBM3";
        impl->live_visual_session_id_ = session_id;
      });
    }
    return res;
  }
};

// ---- Public Engine Forwarding Methods ---------------------------------------

Engine::Engine(const std::string& model_dir, int gpu, int max_seq,
               bool enable_dspark, bool use_cuda_graph) {
  TpRankContext ctx;
  ctx.rank = 0;
  ctx.world = 1;
  impl_ = std::make_unique<Impl>(model_dir, gpu, max_seq, enable_dspark,
                                 use_cuda_graph, ctx);
}

Engine::Engine(const std::string& model_dir, const std::vector<int>& tp_gpus,
               int max_seq, bool enable_dspark, bool use_cuda_graph) {
  if (tp_gpus.size() <= 1) {
    const int gpu = tp_gpus.empty() ? 0 : tp_gpus[0];
    TpRankContext ctx;
    ctx.rank = 0;
    ctx.world = 1;
    impl_ = std::make_unique<Impl>(model_dir, gpu, max_seq, enable_dspark,
                                   use_cuda_graph, ctx);
  } else {
    full_tp_ = std::make_unique<FullTpCluster>(
        model_dir, tp_gpus, max_seq, enable_dspark, use_cuda_graph, impl_);
  }
}

Engine::~Engine() {
  if (full_tp_) {
    full_tp_->shutdown_ranks(impl_);
    full_tp_.reset();
  } else {
    impl_.reset();
  }
}

GenResult Engine::generate(const std::vector<int>& prompt_ids,
                           int max_new_tokens, bool use_dspark,
                           TokenCallback on_token, AbortCallback abort_cb,
                           const SamplingOptions& sampling) {
  const std::vector<ImageInput> no_images;
  if (full_tp_) {
    return full_tp_->generate(prompt_ids, no_images, max_new_tokens, use_dspark,
                              on_token, abort_cb, sampling);
  }
  return impl_->generate_single(prompt_ids, no_images, max_new_tokens,
                                use_dspark, on_token, abort_cb, sampling);
}

GenResult Engine::generate_with_images(const std::vector<int>& prompt_ids,
                                       const std::vector<ImageInput>& images,
                                       int max_new_tokens, bool use_dspark,
                                       TokenCallback on_token,
                                       AbortCallback abort_cb,
                                       const SamplingOptions& sampling) {
  if (full_tp_) {
    return full_tp_->generate(prompt_ids, images, max_new_tokens, use_dspark,
                              on_token, abort_cb, sampling);
  }
  return impl_->generate_single(prompt_ids, images, max_new_tokens, use_dspark,
                                on_token, abort_cb, sampling);
}

std::vector<float> Engine::forward_logits(const std::vector<int>& ids,
                                          bool first_call) {
  const std::vector<ImageInput> no_images;
  if (full_tp_) return full_tp_->forward_logits(ids, no_images, first_call);
  return impl_->forward_logits_single(ids, no_images, first_call);
}

std::vector<float> Engine::forward_logits_with_images(
    const std::vector<int>& prompt_ids, const std::vector<ImageInput>& images,
    bool first_call) {
  if (full_tp_) return full_tp_->forward_logits(prompt_ids, images, first_call);
  return impl_->forward_logits_single(prompt_ids, images, first_call);
}

bool Engine::vision_encoder_loaded() const { return impl_->vision_ != nullptr; }

bool Engine::dspark_loaded() const {
  return impl_->enable_dspark_ && impl_->weights_ &&
         impl_->weights_->dspark.loaded;
}

bool Engine::engram_loaded() const {
  return impl_->engram_ != nullptr && impl_->engram_->tables_loaded();
}

int Engine::tp_world_size() const {
  return full_tp_ ? full_tp_->world : 1;
}

int Engine::max_seq() const { return impl_->max_seq_; }

void Engine::clear_prefix_cache() {
  if (full_tp_) {
    full_tp_->run_parallel(
        [&](int r) { full_tp_->ranks[static_cast<size_t>(r)]->prefix_cache_.clear(); });
  } else {
    impl_->prefix_cache_.clear();
  }
}

int Engine::preload_prefix(const std::vector<int>& prefix_ids, bool use_dspark) {
  if (full_tp_) return full_tp_->preload_prefix(prefix_ids, use_dspark);
  const int n = static_cast<int>(prefix_ids.size());
  if (n <= 0 || n >= impl_->max_seq_) return 0;
  const bool run_ds =
      use_dspark && impl_->enable_dspark_ && impl_->weights_->dspark.loaded;
  impl_->reset_cache();
  impl_->prefill_slice(prefix_ids.data(), nullptr, nullptr, 0, n, run_ds,
                       /*compute_last_logits=*/true, SamplingOptions{}, nullptr,
                       nullptr, 0);
  DSV41_CUDA_CHECK(cudaMemcpyAsync(impl_->h_pinned_out_, impl_->d_sampled_tokens_,
                                   sizeof(int), cudaMemcpyDeviceToHost,
                                   impl_->stream_));
  DSV41_CUDA_CHECK(cudaStreamSynchronize(impl_->stream_));
  impl_->save_prefix_snapshot(prefix_ids, run_ds, true, impl_->h_pinned_out_[0]);
  return n;
}

double Engine::load_ms() const { return impl_->load_ms_; }
size_t Engine::peak_bytes() const { return impl_->peak_bytes_; }
std::string Engine::status_json() const { return impl_->status_json(); }

Engine::StreamVisualMemoryStats Engine::stream_visual_reset(
    const std::string& session_id, const std::vector<int>& system_prefix_ids,
    const StreamVisualMemoryConfig& cfg) {
  if (full_tp_) {
    return full_tp_->stream_visual_reset(session_id, system_prefix_ids, cfg);
  }
  return impl_->stream_visual_reset(session_id, system_prefix_ids, cfg);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_append_frame(
    const std::string& session_id, const std::vector<int>& frame_token_ids,
    const ImageInput& frame_image) {
  if (full_tp_) {
    return full_tp_->stream_visual_append_frame(session_id, frame_token_ids,
                                                frame_image);
  }
  return impl_->stream_visual_append_frame(session_id, frame_token_ids,
                                           frame_image);
}

uint64_t Engine::enqueue_live_visual_frame(const std::string& session_id,
                                           std::vector<int> frame_token_ids,
                                           ImageInput frame_image) {
  return impl_->enqueue_live_visual_frame(
      session_id, std::move(frame_token_ids), std::move(frame_image));
}

Engine::StreamVisualMemoryStats Engine::stream_visual_append_text(
    const std::string& session_id, const std::vector<int>& text_token_ids) {
  if (full_tp_) {
    return full_tp_->stream_visual_append_text(session_id, text_token_ids);
  }
  return impl_->stream_visual_append_text(session_id, text_token_ids);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_offload(
    const std::string& session_id, bool spill_to_l3) {
  if (full_tp_) return full_tp_->stream_visual_offload(session_id, spill_to_l3);
  return impl_->stream_visual_offload(session_id, spill_to_l3);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_fork(
    const std::string& src_session_id, const std::string& dst_session_id) {
  if (full_tp_) {
    Engine::StreamVisualMemoryStats out;
    full_tp_->run_parallel([&](int r) {
      auto st = full_tp_->ranks[static_cast<size_t>(r)]->stream_visual_fork(
          src_session_id, dst_session_id);
      if (r == 0) out = std::move(st);
    });
    return out;
  }
  return impl_->stream_visual_fork(src_session_id, dst_session_id);
}

GenResult Engine::stream_visual_query(const std::string& session_id,
                                      const std::vector<int>& query_token_ids,
                                      int max_new_tokens, bool use_dspark,
                                      TokenCallback on_token,
                                      AbortCallback abort_cb,
                                      bool commit_to_stream,
                                      LiveFrameCallback on_live_frame,
                                      const SamplingOptions& sampling,
                                      const ImageInput* attached_image) {
  if (full_tp_) {
    return full_tp_->stream_visual_query(
        session_id, query_token_ids, max_new_tokens, use_dspark, on_token,
        abort_cb, commit_to_stream, on_live_frame, sampling, attached_image);
  }
  return impl_->stream_visual_query_single(
      session_id, query_token_ids, max_new_tokens, use_dspark, on_token,
      abort_cb, commit_to_stream, on_live_frame, sampling, attached_image);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_stats(
    const std::string& session_id) const {
  return impl_->stream_visual_stats(session_id);
}

void Engine::stream_visual_drop(const std::string& session_id) {
  if (full_tp_) {
    full_tp_->run_parallel([&](int r) {
      full_tp_->ranks[static_cast<size_t>(r)]->stream_visual_drop(session_id);
    });
  } else {
    impl_->stream_visual_drop(session_id);
  }
}

}  // namespace umminfer::deepseek_v41
