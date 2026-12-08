// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 Split-KV PagedAttention Decode & Paged KV Append Kernels.
//
// Features:
// - 100% CUDA-Graph safe (device-scalar `*d_pos` + device `block_table`).
// - Supports m=1 single-stream decode AND m=1..8 multi-query speculative verify.
// - GQA-grouped Split-KV across SMs (specialized for 24:8 Inkling-2-Mini + general GQA).
// - Supports SWA (swa_window > 0) and Global (swa_window == 0) layers.
// - Supports optional on-the-fly Relative Position Bias (`rel_s`, `rel_proj_t`),
//   optional learned Attention Sink (`sinks`), and optional fused Sigmoid Output Gate (`gate_raw`).
// - Supports both BF16 and FP8 E4M3 (`__nv_fp8_e4m3` + per-head-token FP32 scale) KV pages.
//
// Physical page slab layout:
//   kv_data:   [num_l1_blocks, num_slots, 2, block_size, kv_heads, head_dim]
//   kv_scales: [num_l1_blocks, num_slots, 2, block_size, kv_heads] (FP32, when fp8_kv=true)
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace umminfer::kv_cache {

using dev_bf16 = __nv_bfloat16;

// Pre-allocated workspace for Split-KV Stage 1 -> Stage 2 reduction.
// Allocate once per engine to keep attention 100% CUDA-Graph safe.
struct PagedAttentionWorkspace {
  float* split_m = nullptr;       // [max_m, max_q_heads, max_splits]
  float* split_l = nullptr;       // [max_m, max_q_heads, max_splits]
  float* split_acc = nullptr;     // [max_m, max_q_heads, max_splits, head_dim]
  int* split_counters = nullptr;  // [max_m, max_q_heads] zero-init atomic barriers (optional)
  int max_m = 0;
  int max_q_heads = 0;
  int max_splits = 0;
  int head_dim = 128;
};

// RAII owner for PagedAttentionWorkspace on the current CUDA device.
class PagedAttentionScratch {
 public:
  PagedAttentionScratch() = default;
  PagedAttentionScratch(int max_m, int max_q_heads, int max_splits,
                        int head_dim = 128);
  ~PagedAttentionScratch();

  PagedAttentionScratch(const PagedAttentionScratch&) = delete;
  PagedAttentionScratch& operator=(const PagedAttentionScratch&) = delete;
  PagedAttentionScratch(PagedAttentionScratch&& other) noexcept;
  PagedAttentionScratch& operator=(PagedAttentionScratch&& other) noexcept;

  const PagedAttentionWorkspace& view() const { return ws_; }

 private:
  void release() noexcept;
  PagedAttentionWorkspace ws_{};
};

struct PagedAttentionParams {
  // Query & output: [m, num_q_heads, head_dim] BF16.
  const dev_bf16* q = nullptr;
  dev_bf16* out = nullptr;

  // Contiguous paged KV slab from TieredPagedKvCache.
  const void* kv_data = nullptr;
  const float* kv_scales = nullptr;  // Required when fp8_kv == true.
  const int32_t* block_table = nullptr;  // Device pointer [max_logical_blocks].

  // Optional Inkling-2-Mini attention modifiers (all nullable).
  const dev_bf16* rel_s = nullptr;       // [m, num_q_heads, rel_dim(16)] BF16
  const dev_bf16* rel_proj_t = nullptr;  // [rel_extent, rel_dim(16)] BF16
  const dev_bf16* sinks = nullptr;       // [m, num_q_heads] BF16
  const dev_bf16* gate_raw = nullptr;    // [m, num_q_heads, head_dim] BF16

  // Sequence position & geometry.
  int m = 1;                  // Number of query tokens (1 for decode, 1..8 verify)
  int start_pos = 0;          // Used when d_pos == nullptr
  const int* d_pos = nullptr; // Device scalar base position (CUDA-Graph safe!)

  int slot_idx = 0;
  int num_slots = 48;
  int num_q_heads = 24;
  int num_kv_heads = 8;
  int head_dim = 128;
  int block_size = 16;

  int swa_window = 0;         // 0 = Global attention; >0 = sliding window size
  int rel_extent = 0;         // e.g. 1024 when rel_s & rel_proj_t are provided
  bool fp8_kv = false;

  // Split-KV tuning:
  //   0 => auto-select based on start_pos (non-graph) or fixed 16 (CUDA Graph)
  //  >0 => explicit split count (clamped to workspace.max_splits)
  int num_splits = 0;
  PagedAttentionWorkspace workspace{};
};

// Append m tokens of K and V ([m, kv_heads, head_dim] BF16) into the paged KV
// slab at logical positions [pos .. pos + m - 1], quantizing on-the-fly to
// FP8 E4M3 + per-head-token FP32 scale when `fp8_kv == true`.
// 100% CUDA-Graph safe when `d_pos != nullptr`.
void launch_paged_kv_append(const dev_bf16* k, const dev_bf16* v, void* kv_data,
                            float* kv_scales, const int32_t* block_table,
                            int slot_idx, int num_slots, int kv_heads,
                            int head_dim, int block_size, int m, int start_pos,
                            const int* d_pos, bool fp8_kv, cudaStream_t stream);

// Launch Hopper SM90 GQA-Grouped Split-KV PagedAttention.
void launch_paged_attention(const PagedAttentionParams& params,
                            cudaStream_t stream);

}  // namespace umminfer::kv_cache
