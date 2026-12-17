// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA implementation of `incoai/Inkling-2-Mini-DFlash2`:
//   - 5-layer Qwen3-style non-causal block-diffusion drafter (block_size=8)
//   - Two-tap GroupedDynamicCausalConv (kernel_size=2, group_size=16) around
//     both Attention and SwiGLU MLP sublayers
//   - Full NVSwitch TP=2/4 sharding with fused QKV/KV/GateUp cuBLAS BF16
//     TensorCore GEMMs, fused Q/K RMSNorm+RoPE+ring kernels, and 5-slot
//     zero-barrier Lamport NVSwitch PUSH AllReduce fused with dynamic conv +
//     residual add (10 MiB/GPU KV ring at 1M ctx!)
//   - Low-rank bilinear CandidateSelector (rank=256, top_k=16) with zero-NCCL
//     NVSwitch TP=2/4 top-16 merge directly inside CUDA Graphs.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "bf16.hpp"
#include "inkling2_ops.cuh"
#include "inkling2_safetensors.hpp"
#include "inkling2_tp.cuh"

namespace umminfer::inkling2::dflash2 {

inline constexpr int kLayers = 5;
inline constexpr int kHidden = 2304;
inline constexpr int kTapConcat = 4 * kHidden;  // 9216 ([5, 23, 41, 48])
inline constexpr int kQHeads = 32;
inline constexpr int kKVHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kQWidth = kQHeads * kHeadDim;    // 4096
inline constexpr int kKVWidth = kKVHeads * kHeadDim;  // 1024
inline constexpr int kInter = 6912;
inline constexpr int kBlockSize = 8;
inline constexpr int kDraftTokens = kBlockSize - 1;   // 7
inline constexpr int kMaskTokenId = 200056;
inline constexpr int kValidVocab = 200058;
inline constexpr int kVocabStorage = 201024;
inline constexpr int kWindow = 2048;
inline constexpr int kWindowMask = kWindow - 1;       // 2047
inline constexpr int kConvKernel = 2;
inline constexpr int kConvGroup = 16;
inline constexpr int kConvGroups = kHidden / kConvGroup;  // 144
inline constexpr int kConvProjOut = 2 * kConvKernel * kConvGroups;  // 576
inline constexpr int kSelRank = 256;
inline constexpr int kSelTopK = 16;
inline constexpr float kRopeTheta = 10000.0f;

struct LayerWeights {
  dev_bf16* input_norm = nullptr;       // [2304]
  dev_bf16* post_norm = nullptr;        // [2304]
  dev_bf16* wqkv = nullptr;             // [q_width_loc + 2*kv_width_loc, 2304]
  dev_bf16* wkv = nullptr;              // alias into wqkv + q_width_loc*2304
  dev_bf16* wo = nullptr;               // [2304, q_width_loc]
  dev_bf16* q_norm = nullptr;           // [128]
  dev_bf16* k_norm = nullptr;           // [128]
  dev_bf16* attn_base_k = nullptr;      // [2, 2, 2304]
  dev_bf16* attn_kproj = nullptr;       // [576, 2304]
  dev_bf16* wgateup = nullptr;          // [2*inter_loc, 2304]
  dev_bf16* wdown = nullptr;            // [2304, inter_loc]
  dev_bf16* mlp_base_k = nullptr;       // [2, 2, 2304]
  dev_bf16* mlp_kproj = nullptr;        // [576, 2304]
};

struct Weights {
  bool loaded = false;
  int rank = 0;
  int world = 1;
  int q_heads_loc = kQHeads;
  int kv_heads_loc = kKVHeads;
  int q_width_loc = kQWidth;
  int kv_width_loc = kKVWidth;
  int qkv_width_loc = kQWidth + 2 * kKVWidth;
  int inter_loc = kInter;

  dev_bf16* fc = nullptr;               // [2304, 9216]
  dev_bf16* hidden_norm = nullptr;      // [2304]
  dev_bf16* norm = nullptr;             // [2304]
  dev_bf16* sel_hproj = nullptr;        // [256, 2304]
  dev_bf16* sel_pred_cb = nullptr;      // [201024, 256]
  dev_bf16* sel_succ_cb = nullptr;      // [201024, 256]
  LayerWeights layers[kLayers]{};
  std::vector<void*> owned_allocs;

  void release() noexcept {
    for (void* p : owned_allocs) {
      if (p) cudaFree(p);
    }
    owned_allocs.clear();
    loaded = false;
  }

  dev_bf16* load_bf16(const SafetensorsFile& sf, const std::string& name,
                      cudaStream_t st) {
    const StTensor& info = sf.info(name);
    dev_bf16* ptr = nullptr;
    if (cudaMalloc(&ptr, info.byte_size) != cudaSuccess) {
      throw std::runtime_error("DFlash2 cudaMalloc failed for " + name);
    }
    owned_allocs.push_back(ptr);
    if (cudaMemcpyAsync(ptr, sf.host_ptr(info), info.byte_size,
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
      throw std::runtime_error("DFlash2 cudaMemcpyAsync failed for " + name);
    }
    return ptr;
  }

  static void copy_bf16_slice(const SafetensorsFile& sf,
                              const std::string& name, int row_start, int rows,
                              int col_start, int cols, int full_cols,
                              uint8_t* dst) {
    const StTensor& info = sf.info(name);
    const uint8_t* base = static_cast<const uint8_t*>(sf.host_ptr(info));
    if (col_start == 0 && cols == full_cols) {
      const size_t off =
          static_cast<size_t>(row_start) * full_cols * sizeof(dev_bf16);
      const size_t bytes =
          static_cast<size_t>(rows) * full_cols * sizeof(dev_bf16);
      std::memcpy(dst, base + off, bytes);
    } else {
      const size_t src_stride = static_cast<size_t>(full_cols) * sizeof(dev_bf16);
      const size_t dst_stride = static_cast<size_t>(cols) * sizeof(dev_bf16);
      const size_t col_off = static_cast<size_t>(col_start) * sizeof(dev_bf16);
      for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * dst_stride,
                    base + static_cast<size_t>(row_start + r) * src_stride +
                        col_off,
                    dst_stride);
      }
    }
  }

  dev_bf16* load_bf16_slice(const SafetensorsFile& sf, const std::string& name,
                            int row_start, int rows, int col_start, int cols,
                            int full_cols, cudaStream_t st) {
    const size_t bf_bytes =
        static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(dev_bf16);
    std::vector<uint8_t> host_buf(bf_bytes);
    copy_bf16_slice(sf, name, row_start, rows, col_start, cols, full_cols,
                    host_buf.data());
    dev_bf16* ptr = nullptr;
    if (cudaMalloc(&ptr, bf_bytes) != cudaSuccess) {
      throw std::runtime_error("DFlash2 slice cudaMalloc failed for " + name);
    }
    owned_allocs.push_back(ptr);
    cudaMemcpyAsync(ptr, host_buf.data(), bf_bytes, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    return ptr;
  }

  dev_bf16* load_bf16_concat_rows(const SafetensorsFile& sf,
                                  const std::vector<std::string>& names,
                                  const std::vector<int>& row_starts,
                                  const std::vector<int>& row_counts, int cols,
                                  cudaStream_t st) {
    int total_rows = 0;
    for (int rc : row_counts) total_rows += rc;
    const size_t total_bytes =
        static_cast<size_t>(total_rows) * static_cast<size_t>(cols) *
        sizeof(dev_bf16);
    std::vector<uint8_t> host_buf(total_bytes);
    size_t dst_off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
      copy_bf16_slice(sf, names[i], row_starts[i], row_counts[i], 0, cols, cols,
                      host_buf.data() + dst_off);
      dst_off += static_cast<size_t>(row_counts[i]) * cols * sizeof(dev_bf16);
    }
    dev_bf16* ptr = nullptr;
    if (cudaMalloc(&ptr, total_bytes) != cudaSuccess) {
      throw std::runtime_error("DFlash2 concat cudaMalloc failed");
    }
    owned_allocs.push_back(ptr);
    cudaMemcpyAsync(ptr, host_buf.data(), total_bytes, cudaMemcpyHostToDevice,
                    st);
    cudaStreamSynchronize(st);
    return ptr;
  }

  void load(const std::string& dir, int tp_rank, int tp_world, cudaStream_t st) {
    release();
    rank = tp_rank;
    world = std::max(1, tp_world);
    q_heads_loc = kQHeads / world;
    kv_heads_loc = kKVHeads / world;
    q_width_loc = q_heads_loc * kHeadDim;
    kv_width_loc = kv_heads_loc * kHeadDim;
    qkv_width_loc = q_width_loc + 2 * kv_width_loc;
    inter_loc = kInter / world;

    const std::string path = dir + "/model.safetensors";
    SafetensorsFile sf(path);
    fc = load_bf16(sf, "fc.weight", st);
    hidden_norm = load_bf16(sf, "hidden_norm.weight", st);
    norm = load_bf16(sf, "norm.weight", st);
    sel_hproj = load_bf16(sf, "candidate_selector.hidden_projection.weight", st);
    sel_pred_cb = load_bf16(sf, "candidate_selector.predecessor_codebook", st);
    sel_succ_cb = load_bf16(sf, "candidate_selector.successor_codebook", st);
    for (int i = 0; i < kLayers; ++i) {
      const std::string p = "layers." + std::to_string(i) + ".";
      auto& l = layers[i];
      l.input_norm = load_bf16(sf, p + "input_layernorm.weight", st);
      l.post_norm = load_bf16(sf, p + "post_attention_layernorm.weight", st);
      l.wqkv = load_bf16_concat_rows(
          sf,
          {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
           p + "self_attn.v_proj.weight"},
          {rank * q_width_loc, rank * kv_width_loc, rank * kv_width_loc},
          {q_width_loc, kv_width_loc, kv_width_loc}, kHidden, st);
      l.wkv = l.wqkv + static_cast<size_t>(q_width_loc) * kHidden;
      l.wo = load_bf16_slice(sf, p + "self_attn.o_proj.weight", 0, kHidden,
                             rank * q_width_loc, q_width_loc, kQWidth, st);
      l.q_norm = load_bf16(sf, p + "self_attn.q_norm.weight", st);
      l.k_norm = load_bf16(sf, p + "self_attn.k_norm.weight", st);
      l.attn_base_k = load_bf16(sf, p + "attention_conv.base_kernel", st);
      l.attn_kproj =
          load_bf16(sf, p + "attention_conv.kernel_projection.weight", st);
      l.wgateup = load_bf16_concat_rows(
          sf, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
          {rank * inter_loc, rank * inter_loc}, {inter_loc, inter_loc}, kHidden,
          st);
      l.wdown = load_bf16_slice(sf, p + "mlp.down_proj.weight", 0, kHidden,
                                rank * inter_loc, inter_loc, kInter, st);
      l.mlp_base_k = load_bf16(sf, p + "mlp_conv.base_kernel", st);
      l.mlp_kproj = load_bf16(sf, p + "mlp_conv.kernel_projection.weight", st);
    }
    cudaStreamSynchronize(st);
    loaded = true;
  }
};

// ---- DFlash2 Fused CUDA Kernels -------------------------------------------

__global__ void fill_mask_ids_kernel(int* __restrict__ ids, int mask_id) {
  const int t = threadIdx.x;
  if (t >= 1 && t < kBlockSize) ids[t] = mask_id;
}

__global__ void grouped_dynamic_conv_b8_kernel(
    const dev_bf16* __restrict__ hidden, const dev_bf16* __restrict__ dyn,
    const dev_bf16* __restrict__ base_kernel, dev_bf16* __restrict__ out,
    int branch) {
  const int t = blockIdx.x;  // 0..7
  const dev_bf16* b0 =
      base_kernel + static_cast<size_t>(branch * 2 + 0) * kHidden;
  const dev_bf16* b1 =
      base_kernel + static_cast<size_t>(branch * 2 + 1) * kHidden;
  const dev_bf16* d0 =
      dyn + (static_cast<size_t>(t) * 4 + branch * 2 + 0) * kConvGroups;
  const dev_bf16* d1 =
      dyn + (static_cast<size_t>(t) * 4 + branch * 2 + 1) * kConvGroups;
  const dev_bf16* h_cur = hidden + static_cast<size_t>(t) * kHidden;
  const dev_bf16* h_prv =
      (t > 0) ? (hidden + static_cast<size_t>(t - 1) * kHidden) : nullptr;
  dev_bf16* y = out + static_cast<size_t>(t) * kHidden;

  for (int c = threadIdx.x; c < kHidden; c += blockDim.x) {
    const int g = c >> 4;
    const float v0 = __bfloat162float(h_cur[c]);
    float acc = (__bfloat162float(b0[c]) + __bfloat162float(d0[g])) * v0;
    if (t > 0) {
      const float v1 = __bfloat162float(h_prv[c]);
      acc += (__bfloat162float(b1[c]) + __bfloat162float(d1[g])) * v1;
    }
    y[c] = __float2bfloat16(acc);
  }
}

// Zero-barrier 5-slot Lamport NVSwitch PUSH AllReduce + two-tap dynamic conv
// (branch=1) + in-place residual add to `x`. Replaces 3 kernels (barrier
// allreduce + conv + add) with 1 pipelined kernel. 18 CTAs x 32 threads = 576
// threads, each owning 4 contiguous channels in one conv group across t=0..7.
__global__ void tp_lamport_conv_add_b8_kernel(
    const tp::TpRankRes* __restrict__ res, int world, int rank, int lam_slot,
    const dev_bf16* __restrict__ o_local, const dev_bf16* __restrict__ dyn,
    const dev_bf16* __restrict__ base_kernel, dev_bf16* __restrict__ x) {
  const int v = blockIdx.x * 32 + threadIdx.x;  // 0..575
  const int c = v * 4;                          // 0..2300 (multiple of 4)
  const int g = v >> 2;                         // 0..143 (c >> 4)

  const dev_bf16* b0p = base_kernel + static_cast<size_t>(2) * kHidden + c;
  const dev_bf16* b1p = base_kernel + static_cast<size_t>(3) * kHidden + c;
  const __nv_bfloat162 b0_01 = *reinterpret_cast<const __nv_bfloat162*>(b0p);
  const __nv_bfloat162 b0_23 = *reinterpret_cast<const __nv_bfloat162*>(b0p + 2);
  const __nv_bfloat162 b1_01 = *reinterpret_cast<const __nv_bfloat162*>(b1p);
  const __nv_bfloat162 b1_23 = *reinterpret_cast<const __nv_bfloat162*>(b1p + 2);
  const float b0[4] = {__bfloat162float(b0_01.x), __bfloat162float(b0_01.y),
                       __bfloat162float(b0_23.x), __bfloat162float(b0_23.y)};
  const float b1[4] = {__bfloat162float(b1_01.x), __bfloat162float(b1_01.y),
                       __bfloat162float(b1_23.x), __bfloat162float(b1_23.y)};

  float loc[kBlockSize][4];
  #pragma unroll
  for (int t = 0; t < kBlockSize; ++t) {
    const dev_bf16* op = o_local + static_cast<size_t>(t) * kHidden + c;
    const __nv_bfloat162 o01 = *reinterpret_cast<const __nv_bfloat162*>(op);
    const __nv_bfloat162 o23 = *reinterpret_cast<const __nv_bfloat162*>(op + 2);
    loc[t][0] = __bfloat162float(o01.x);
    loc[t][1] = __bfloat162float(o01.y);
    loc[t][2] = __bfloat162float(o23.x);
    loc[t][3] = __bfloat162float(o23.y);
  }

  if (world > 1) {
    // 1. Pipeline all 8 tokens' NVSwitch pushes before any poll.
    #pragma unroll
    for (int t = 0; t < kBlockSize; ++t) {
      const uint4 pkt = make_uint4(
          tp::tp_lamport_sanitize_f32(loc[t][0]),
          tp::tp_lamport_sanitize_f32(loc[t][1]),
          tp::tp_lamport_sanitize_f32(loc[t][2]),
          tp::tp_lamport_sanitize_f32(loc[t][3]));
      const int off = t * kHidden + c;
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        *reinterpret_cast<uint4*>(
            &res[p].ar->df_lamport[lam_slot][rank][off]) = pkt;
      }
    }
    // 2. While NVSwitch writes are in flight, clear slot from 2 steps ago.
    const int clr_slot = (lam_slot + 3) % 5;
    const uint4 sentinel =
        make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    #pragma unroll
    for (int t = 0; t < kBlockSize; ++t) {
      const int off = t * kHidden + c;
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        *reinterpret_cast<uint4*>(
            &res[rank].ar->df_lamport[clr_slot][p][off]) = sentinel;
      }
    }
    // 3. Poll local df_lamport[lam_slot], sum, apply conv(branch=1), add to x.
    float prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int t = 0; t < kBlockSize; ++t) {
      float s0 = loc[t][0], s1 = loc[t][1], s2 = loc[t][2], s3 = loc[t][3];
      const int off = t * kHidden + c;
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const uint4* src = reinterpret_cast<const uint4*>(
            &res[rank].ar->df_lamport[lam_slot][p][off]);
        uint4 rx;
        do {
          rx = tp::tp_ld_volatile_u4(src);
        } while (tp::tp_u4_has_negzero(rx));
        s0 += __uint_as_float(rx.x);
        s1 += __uint_as_float(rx.y);
        s2 += __uint_as_float(rx.z);
        s3 += __uint_as_float(rx.w);
      }
      const float d0 =
          __bfloat162float(dyn[(static_cast<size_t>(t) * 4 + 2) * kConvGroups + g]);
      const float d1 =
          __bfloat162float(dyn[(static_cast<size_t>(t) * 4 + 3) * kConvGroups + g]);
      dev_bf16* xp = x + static_cast<size_t>(t) * kHidden + c;
      const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(xp);
      const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(xp + 2);
      float y0 = (b0[0] + d0) * s0 + ((t > 0) ? (b1[0] + d1) * prev[0] : 0.0f);
      float y1 = (b0[1] + d0) * s1 + ((t > 0) ? (b1[1] + d1) * prev[1] : 0.0f);
      float y2 = (b0[2] + d0) * s2 + ((t > 0) ? (b1[2] + d1) * prev[2] : 0.0f);
      float y3 = (b0[3] + d0) * s3 + ((t > 0) ? (b1[3] + d1) * prev[3] : 0.0f);
      *reinterpret_cast<__nv_bfloat162*>(xp) = make_bfloat162(
          __float2bfloat16(__bfloat162float(x01.x) + y0),
          __float2bfloat16(__bfloat162float(x01.y) + y1));
      *reinterpret_cast<__nv_bfloat162*>(xp + 2) = make_bfloat162(
          __float2bfloat16(__bfloat162float(x23.x) + y2),
          __float2bfloat16(__bfloat162float(x23.y) + y3));
      prev[0] = s0; prev[1] = s1; prev[2] = s2; prev[3] = s3;
    }
  } else {
    float prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int t = 0; t < kBlockSize; ++t) {
      const float s0 = loc[t][0], s1 = loc[t][1], s2 = loc[t][2], s3 = loc[t][3];
      const float d0 =
          __bfloat162float(dyn[(static_cast<size_t>(t) * 4 + 2) * kConvGroups + g]);
      const float d1 =
          __bfloat162float(dyn[(static_cast<size_t>(t) * 4 + 3) * kConvGroups + g]);
      dev_bf16* xp = x + static_cast<size_t>(t) * kHidden + c;
      const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(xp);
      const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(xp + 2);
      float y0 = (b0[0] + d0) * s0 + ((t > 0) ? (b1[0] + d1) * prev[0] : 0.0f);
      float y1 = (b0[1] + d0) * s1 + ((t > 0) ? (b1[1] + d1) * prev[1] : 0.0f);
      float y2 = (b0[2] + d0) * s2 + ((t > 0) ? (b1[2] + d1) * prev[2] : 0.0f);
      float y3 = (b0[3] + d0) * s3 + ((t > 0) ? (b1[3] + d1) * prev[3] : 0.0f);
      *reinterpret_cast<__nv_bfloat162*>(xp) = make_bfloat162(
          __float2bfloat16(__bfloat162float(x01.x) + y0),
          __float2bfloat16(__bfloat162float(x01.y) + y1));
      *reinterpret_cast<__nv_bfloat162*>(xp + 2) = make_bfloat162(
          __float2bfloat16(__bfloat162float(x23.x) + y2),
          __float2bfloat16(__bfloat162float(x23.y) + y3));
      prev[0] = s0; prev[1] = s1; prev[2] = s2; prev[3] = s3;
    }
  }
}

// Fused Q/K RMSNorm + NeoX RoPE + QKV split from fused `[8, qkv_width_loc]`.
// Grid: dim3(q_heads_loc + 2*kv_heads_loc, 8), Block: 64 threads (pairs d, d+64).
__global__ void fused_qkv_norm_rope_b8_kernel(
    const dev_bf16* __restrict__ qkv, const dev_bf16* __restrict__ q_norm,
    const dev_bf16* __restrict__ k_norm, dev_bf16* __restrict__ q_out,
    dev_bf16* __restrict__ k_out, dev_bf16* __restrict__ v_out,
    const int* __restrict__ d_anchor_pos, int q_heads_loc, int kv_heads_loc) {
  const int b = blockIdx.x;   // 0 .. q_heads_loc + 2*kv_heads_loc - 1
  const int t = blockIdx.y;   // 0..7
  const int d = threadIdx.x;  // 0..63
  const int qkv_heads = q_heads_loc + 2 * kv_heads_loc;
  const dev_bf16* src =
      qkv + (static_cast<size_t>(t) * qkv_heads + b) * kHeadDim;

  const float x0 = __bfloat162float(src[d]);
  const float x1 = __bfloat162float(src[d + 64]);

  if (b >= q_heads_loc + kv_heads_loc) {
    const int vh = b - (q_heads_loc + kv_heads_loc);
    dev_bf16* dst = v_out + (static_cast<size_t>(t) * kv_heads_loc + vh) * kHeadDim;
    dst[d] = __float2bfloat16(x0);
    dst[d + 64] = __float2bfloat16(x1);
    return;
  }

  float ss = x0 * x0 + x1 * x1;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[2];
  if ((d & 31) == 0) s_w[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + 1e-6f);

  const bool is_q = (b < q_heads_loc);
  const dev_bf16* gamma = is_q ? q_norm : k_norm;
  const float n0 = x0 * inv * __bfloat162float(gamma[d]);
  const float n1 = x1 * inv * __bfloat162float(gamma[d + 64]);

  const float pos = static_cast<float>((*d_anchor_pos) + t);
  const float ang =
      pos / powf(kRopeTheta, static_cast<float>(2 * d) / static_cast<float>(kHeadDim));
  float s, c;
  sincosf(ang, &s, &c);

  dev_bf16* dst =
      is_q ? (q_out + (static_cast<size_t>(t) * q_heads_loc + b) * kHeadDim)
           : (k_out + (static_cast<size_t>(t) * kv_heads_loc + (b - q_heads_loc)) *
                          kHeadDim);
  dst[d] = __float2bfloat16(n0 * c - n1 * s);
  dst[d + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// Fused K RMSNorm + NeoX RoPE + ring-buffer scatter for BOTH K and V from fused
// `[m, 2*kv_width_loc]` (devlen version for CUDA Graph round injection).
__global__ void fused_kv_norm_rope_ring_devlen_kernel(
    const dev_bf16* __restrict__ kv, const dev_bf16* __restrict__ k_norm,
    dev_bf16* __restrict__ ck_ring, dev_bf16* __restrict__ cv_ring,
    const int* __restrict__ d_base_pos, const int* __restrict__ d_commit_len,
    int kv_heads_loc) {
  const int b = blockIdx.x;   // 0 .. 2*kv_heads_loc - 1
  const int t = blockIdx.y;   // 0..7
  if (t >= *d_commit_len) return;
  const int d = threadIdx.x;  // 0..63
  const int kv2_heads = 2 * kv_heads_loc;
  const dev_bf16* src = kv + (static_cast<size_t>(t) * kv2_heads + b) * kHeadDim;
  const int pos = (*d_base_pos) + t;
  const int phys = pos & kWindowMask;

  const float x0 = __bfloat162float(src[d]);
  const float x1 = __bfloat162float(src[d + 64]);

  if (b >= kv_heads_loc) {
    const int vh = b - kv_heads_loc;
    dev_bf16* dst =
        cv_ring + (static_cast<size_t>(phys) * kv_heads_loc + vh) * kHeadDim;
    dst[d] = __float2bfloat16(x0);
    dst[d + 64] = __float2bfloat16(x1);
    return;
  }

  float ss = x0 * x0 + x1 * x1;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[2];
  if ((d & 31) == 0) s_w[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + 1e-6f);
  const float n0 = x0 * inv * __bfloat162float(k_norm[d]);
  const float n1 = x1 * inv * __bfloat162float(k_norm[d + 64]);

  const float ang =
      static_cast<float>(pos) /
      powf(kRopeTheta, static_cast<float>(2 * d) / static_cast<float>(kHeadDim));
  float s, c;
  sincosf(ang, &s, &c);
  dev_bf16* dst =
      ck_ring + (static_cast<size_t>(phys) * kv_heads_loc + b) * kHeadDim;
  dst[d] = __float2bfloat16(n0 * c - n1 * s);
  dst[d + 64] = __float2bfloat16(n1 * c + n0 * s);
}

__global__ void fused_kv_norm_rope_ring_hostlen_kernel(
    const dev_bf16* __restrict__ kv, const dev_bf16* __restrict__ k_norm,
    dev_bf16* __restrict__ ck_ring, dev_bf16* __restrict__ cv_ring,
    int base_pos, int n, int kv_heads_loc) {
  const int b = blockIdx.x;   // 0 .. 2*kv_heads_loc - 1
  const int t = blockIdx.y;   // 0 .. n-1
  if (t >= n) return;
  const int d = threadIdx.x;  // 0..63
  const int kv2_heads = 2 * kv_heads_loc;
  const dev_bf16* src = kv + (static_cast<size_t>(t) * kv2_heads + b) * kHeadDim;
  const int pos = base_pos + t;
  const int phys = pos & kWindowMask;

  const float x0 = __bfloat162float(src[d]);
  const float x1 = __bfloat162float(src[d + 64]);

  if (b >= kv_heads_loc) {
    const int vh = b - kv_heads_loc;
    dev_bf16* dst =
        cv_ring + (static_cast<size_t>(phys) * kv_heads_loc + vh) * kHeadDim;
    dst[d] = __float2bfloat16(x0);
    dst[d + 64] = __float2bfloat16(x1);
    return;
  }

  float ss = x0 * x0 + x1 * x1;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[2];
  if ((d & 31) == 0) s_w[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + 1e-6f);
  const float n0 = x0 * inv * __bfloat162float(k_norm[d]);
  const float n1 = x1 * inv * __bfloat162float(k_norm[d + 64]);

  const float ang =
      static_cast<float>(pos) /
      powf(kRopeTheta, static_cast<float>(2 * d) / static_cast<float>(kHeadDim));
  float s, c;
  sincosf(ang, &s, &c);
  dev_bf16* dst =
      ck_ring + (static_cast<size_t>(phys) * kv_heads_loc + b) * kHeadDim;
  dst[d] = __float2bfloat16(n0 * c - n1 * s);
  dst[d + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// Fused SwiGLU directly on fused `[8, 2*inter_loc]` gateup output.
__global__ void fused_swiglu_b8_kernel(const dev_bf16* __restrict__ gateup,
                                       dev_bf16* __restrict__ out,
                                       int inter_loc) {
  const int t = blockIdx.x;  // 0..7
  const dev_bf16* g = gateup + static_cast<size_t>(t) * (2 * inter_loc);
  const dev_bf16* u = g + inter_loc;
  dev_bf16* y = out + static_cast<size_t>(t) * inter_loc;
  for (int i = threadIdx.x; i < inter_loc; i += blockDim.x) {
    const float gv = __bfloat162float(g[i]);
    const float uv = __bfloat162float(u[i]);
    const float silu = gv / (1.0f + expf(-gv));
    y[i] = __float2bfloat16(silu * uv);
  }
}

// Vectorized 8-warp non-causal sliding-window attention (uint2 = 4 BF16/load).
__global__ void noncausal_swa_attn_b8_kernel(
    const dev_bf16* __restrict__ q, const dev_bf16* __restrict__ ctx_k,
    const dev_bf16* __restrict__ ctx_v, const dev_bf16* __restrict__ self_k,
    const dev_bf16* __restrict__ self_v, dev_bf16* __restrict__ out,
    const int* __restrict__ d_ctx_len, int q_heads_loc, int kv_heads_loc) {
  constexpr int kWarps = 8;
  const int h = blockIdx.x;   // 0..q_heads_loc-1
  const int mi = blockIdx.y;  // 0..7
  const int kv_h = h >> 2;    // GQA = 4
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int ctx_len = *d_ctx_len;
  const int total_kv = ctx_len + kBlockSize;
  const int q_pos = ctx_len + mi;
  const int kv_start = max(0, q_pos - kWindow + 1);

  const dev_bf16* q_row =
      q + (static_cast<size_t>(mi) * q_heads_loc + h) * kHeadDim;
  const __nv_bfloat162 q01 =
      *reinterpret_cast<const __nv_bfloat162*>(q_row + lane * 4);
  const __nv_bfloat162 q23 =
      *reinterpret_cast<const __nv_bfloat162*>(q_row + lane * 4 + 2);
  const float q0 = __bfloat162float(q01.x);
  const float q1 = __bfloat162float(q01.y);
  const float q2 = __bfloat162float(q23.x);
  const float q3 = __bfloat162float(q23.y);

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = kv_start + warp_id; kp < total_kv; kp += kWarps) {
    const dev_bf16* kp_ptr;
    const dev_bf16* vp_ptr;
    if (kp < ctx_len) {
      const int phys = kp & kWindowMask;
      const size_t base =
          (static_cast<size_t>(phys) * kv_heads_loc + kv_h) * kHeadDim;
      kp_ptr = ctx_k + base;
      vp_ptr = ctx_v + base;
    } else {
      const size_t base =
          (static_cast<size_t>(kp - ctx_len) * kv_heads_loc + kv_h) * kHeadDim;
      kp_ptr = self_k + base;
      vp_ptr = self_v + base;
    }
    const __nv_bfloat162 k01 =
        *reinterpret_cast<const __nv_bfloat162*>(kp_ptr + lane * 4);
    const __nv_bfloat162 k23 =
        *reinterpret_cast<const __nv_bfloat162*>(kp_ptr + lane * 4 + 2);
    float dot = q0 * __bfloat162float(k01.x) + q1 * __bfloat162float(k01.y) +
                q2 * __bfloat162float(k23.x) + q3 * __bfloat162float(k23.y);
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    const float score = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);
    const float new_m = fmaxf(m_w, score);
    const float eo = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - new_m);
    const float ec = expf(score - new_m);
    l_w = l_w * eo + ec;
    const __nv_bfloat162 v01 =
        *reinterpret_cast<const __nv_bfloat162*>(vp_ptr + lane * 4);
    const __nv_bfloat162 v23 =
        *reinterpret_cast<const __nv_bfloat162*>(vp_ptr + lane * 4 + 2);
    a0 = a0 * eo + ec * __bfloat162float(v01.x);
    a1 = a1 * eo + ec * __bfloat162float(v01.y);
    a2 = a2 * eo + ec * __bfloat162float(v23.x);
    a3 = a3 * eo + ec * __bfloat162float(v23.y);
    m_w = new_m;
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_a[kWarps][kHeadDim];
  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  s_a[warp_id][lane * 4 + 0] = a0;
  s_a[warp_id][lane * 4 + 1] = a1;
  s_a[warp_id][lane * 4 + 2] = a2;
  s_a[warp_id][lane * 4 + 3] = a3;
  __syncthreads();

  if (threadIdx.x < kHeadDim) {
    float gm = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f;
    float ga = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float e = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - gm);
      gl += s_l[w] * e;
      ga += s_a[w][threadIdx.x] * e;
    }
    const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(static_cast<size_t>(mi) * q_heads_loc + h) * kHeadDim + threadIdx.x] =
        __float2bfloat16(ga * inv);
  }
}

__device__ __forceinline__ uint64_t pack_topk_key(float score, int gid) {
  return tp::tp_candidate_key(score, gid);
}
__device__ __forceinline__ float unpack_topk_score(uint64_t key) {
  const uint32_t ord = static_cast<uint32_t>(key >> tp::kIdBits);
  const uint32_t b = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu)
                                         : (ord ^ 0xFFFFFFFFu);
  return __uint_as_float(b);
}

__global__ void local_topk16_kernel(
    const dev_bf16* __restrict__ logits, int vocab_v0, int vocab_S,
    int valid_vocab, uint64_t* __restrict__ out_keys) {
  const int pos = blockIdx.x;  // 0..6
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const dev_bf16* row = logits + static_cast<size_t>(pos) * vocab_S;
  const int lim = min(vocab_S, max(0, valid_vocab - vocab_v0));

  uint64_t t0 = 0, t1 = 0;
  auto push_cand = [&](uint64_t k) {
    if (k > t0) {
      t1 = t0;
      t0 = k;
    } else if (k > t1) {
      t1 = k;
    }
  };
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row);
  const int align_skip =
      (addr & 15u) ? static_cast<int>((16u - (addr & 15u)) / sizeof(dev_bf16))
                   : 0;
  const int head_lim = min(lim, align_skip);
  for (int i = tid; i < head_lim; i += 256) {
    push_cand(pack_topk_key(__bfloat162float(row[i]), vocab_v0 + i));
  }
  const int vec_start = head_lim;
  const int vec_lim = vec_start + ((lim - vec_start) & ~7);
  for (int i = vec_start + tid * 8; i < vec_lim; i += 256 * 8) {
    const uint4 raw = *reinterpret_cast<const uint4*>(row + i);
    const dev_bf16* vals = reinterpret_cast<const dev_bf16*>(&raw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      push_cand(pack_topk_key(__bfloat162float(vals[j]), vocab_v0 + i + j));
    }
  }
  for (int i = vec_lim + tid; i < lim; i += 256) {
    push_cand(pack_topk_key(__bfloat162float(row[i]), vocab_v0 + i));
  }

  __shared__ uint64_t pool[512];
  pool[tid] = t0;
  pool[256 + tid] = t1;
  __syncthreads();

  __shared__ uint64_t wmax[8];
  __shared__ int widx[8];
  for (int k = 0; k < kSelTopK; ++k) {
    uint64_t best_v = pool[tid];
    int best_i = tid;
    if (pool[256 + tid] > best_v) {
      best_v = pool[256 + tid];
      best_i = 256 + tid;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const uint64_t ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
      const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
      if (ov > best_v) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      wmax[wid] = best_v;
      widx[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      uint64_t gv = wmax[0];
      int gi = widx[0];
      for (int w = 1; w < 8; ++w) {
        if (wmax[w] > gv) {
          gv = wmax[w];
          gi = widx[w];
        }
      }
      out_keys[pos * kSelTopK + k] = gv;
      pool[gi] = 0;
    }
    __syncthreads();
  }
}

__global__ void merge_and_select_path_kernel(
    const tp::TpRankRes* __restrict__ res, int rank, int world,
    const uint64_t* __restrict__ local_keys,
    const dev_bf16* __restrict__ h_proj,
    const dev_bf16* __restrict__ pred_cb,
    const dev_bf16* __restrict__ succ_cb,
    int* __restrict__ d_ids) {
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint64_t g_keys[kDraftTokens][kSelTopK];

  if (world > 1) {
    __shared__ uint32_t s_epoch;
    if (tid == 0) {
      const uint32_t next_ep = res[rank].ctl->df_seq + 1u;
      res[rank].ctl->df_seq = next_ep;
      s_epoch = next_ep;
    }
    __syncthreads();
    const uint32_t ep = s_epoch;
    const uint32_t parity = ep & 1u;

    if (tid < kDraftTokens * kSelTopK) {
      const int pos = tid / kSelTopK;
      const int k = tid % kSelTopK;
      const uint64_t val = local_keys[tid];
      for (int p = 0; p < world; ++p) {
        res[p].mbox->df_topk[parity][pos][rank][k] = val;
      }
    }
    __syncthreads();
    if (tid < world) {
      __threadfence_system();
      tp::tp_st_rel_sys_u32(&res[tid].mbox->df_tag[parity][rank], ep);
    }
    if (tid < world) {
      while (tp::tp_ld_acq_sys_u32(&res[rank].mbox->df_tag[parity][tid]) != ep) {
      }
    }
    __syncthreads();

    __shared__ uint64_t cand_pool[64];
    const int n_cand = world * kSelTopK;
    for (int pos = 0; pos < kDraftTokens; ++pos) {
      if (tid < n_cand) {
        const int r = tid / kSelTopK;
        const int k = tid % kSelTopK;
        cand_pool[tid] = res[rank].mbox->df_topk[parity][pos][r][k];
      }
      __syncthreads();
      if (tid == 0) {
        for (int out_k = 0; out_k < kSelTopK; ++out_k) {
          uint64_t bv = 0;
          int bi = 0;
          for (int i = 0; i < n_cand; ++i) {
            if (cand_pool[i] > bv) {
              bv = cand_pool[i];
              bi = i;
            }
          }
          g_keys[pos][out_k] = bv;
          cand_pool[bi] = 0;
        }
      }
      __syncthreads();
    }
  } else {
    if (tid < kDraftTokens * kSelTopK) {
      g_keys[tid / kSelTopK][tid % kSelTopK] = local_keys[tid];
    }
    __syncthreads();
  }

  __shared__ int s_pred;
  __shared__ float s_wsum[8];
  __shared__ float s_scores[kSelTopK];
  if (tid == 0) s_pred = d_ids[0];
  __syncthreads();

  for (int pos = 0; pos < kDraftTokens; ++pos) {
    const int pred = s_pred;
    const float a_r =
        __bfloat162float(pred_cb[static_cast<size_t>(pred) * kSelRank + tid]) *
        __bfloat162float(h_proj[static_cast<size_t>(pos) * kSelRank + tid]);

    for (int k = 0; k < kSelTopK; ++k) {
      const uint64_t key = g_keys[pos][k];
      const int cid = tp::tp_key_id(key);
      float prod =
          a_r * __bfloat162float(succ_cb[static_cast<size_t>(cid) * kSelRank + tid]);
      for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
      }
      if (lane == 0) s_wsum[wid] = prod;
      __syncthreads();
      if (tid == 0) {
        float dot = 0.0f;
        for (int w = 0; w < 8; ++w) dot += s_wsum[w];
        s_scores[k] = unpack_topk_score(key) + dot;
      }
      __syncthreads();
    }
    if (tid == 0) {
      int best_k = 0;
      float best_s = s_scores[0];
      for (int k = 1; k < kSelTopK; ++k) {
        if (s_scores[k] > best_s) {
          best_s = s_scores[k];
          best_k = k;
        }
      }
      const int chosen = tp::tp_key_id(g_keys[pos][best_k]);
      d_ids[pos + 1] = chosen;
      s_pred = chosen;
    }
    __syncthreads();
  }
}

struct State {
  Weights w;
  dev_bf16* ctx_k = nullptr;     // [5 * 2048 * kv_width_loc] (5 MiB on TP=4)
  dev_bf16* ctx_v = nullptr;     // [5 * 2048 * kv_width_loc] (5 MiB on TP=4)
  dev_bf16* x = nullptr;         // [8, 2304]
  dev_bf16* h = nullptr;         // [8, 2304]
  dev_bf16* h_conv = nullptr;    // [8, 2304]
  dev_bf16* dyn = nullptr;       // [8, 576]
  dev_bf16* qkv = nullptr;       // [8, qkv_width_loc]
  dev_bf16* q = nullptr;         // [8, q_width_loc]
  dev_bf16* k = nullptr;         // [8, kv_width_loc]
  dev_bf16* v = nullptr;         // [8, kv_width_loc]
  dev_bf16* attn = nullptr;      // [8, q_width_loc]
  dev_bf16* o = nullptr;         // [8, 2304]
  dev_bf16* gateup = nullptr;    // [8, 2*inter_loc]
  dev_bf16* gate = nullptr;      // [8, inter_loc]
  dev_bf16* h_proj = nullptr;    // [7, 256]
  uint64_t* local_topk = nullptr;  // [7, 16]
  dev_bf16* ctx_proj = nullptr;  // [ctx_cap, 2304] (prefill-only growable)
  dev_bf16* ctx_kv = nullptr;    // [ctx_cap, 2*kv_width_loc] (prefill-only growable)
  dev_bf16* round_ctx_proj = nullptr;  // [8, 2304] fixed CUDA-graph-safe decode buffer
  dev_bf16* round_ctx_kv = nullptr;    // [8, 2*kv_width_loc] fixed CUDA-graph-safe decode buffer
  int ctx_cap = 0;

  size_t kv_ring_bytes() const noexcept {
    return static_cast<size_t>(kLayers) * kWindow *
           static_cast<size_t>(w.kv_width_loc) * sizeof(dev_bf16);
  }

  void release() noexcept {
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(ctx_k); cf(ctx_v); cf(x); cf(h); cf(h_conv); cf(dyn);
    cf(qkv); cf(q); cf(k); cf(v); cf(attn); cf(o); cf(gateup); cf(gate);
    cf(h_proj); cf(local_topk); cf(ctx_proj); cf(ctx_kv);
    cf(round_ctx_proj); cf(round_ctx_kv);
    ctx_cap = 0;
    w.release();
  }

  void alloc_fixed() {
    auto ca = [](auto** p, size_t bytes) {
      if (cudaMalloc(reinterpret_cast<void**>(p), bytes) != cudaSuccess) {
        throw std::runtime_error("DFlash2 workspace cudaMalloc failed");
      }
    };
    const size_t kvb = kv_ring_bytes();
    ca(&ctx_k, kvb);
    ca(&ctx_v, kvb);
    ca(&x, kBlockSize * kHidden * sizeof(dev_bf16));
    ca(&h, kBlockSize * kHidden * sizeof(dev_bf16));
    ca(&h_conv, kBlockSize * kHidden * sizeof(dev_bf16));
    ca(&dyn, kBlockSize * kConvProjOut * sizeof(dev_bf16));
    ca(&qkv, kBlockSize * w.qkv_width_loc * sizeof(dev_bf16));
    ca(&q, kBlockSize * w.q_width_loc * sizeof(dev_bf16));
    ca(&k, kBlockSize * w.kv_width_loc * sizeof(dev_bf16));
    ca(&v, kBlockSize * w.kv_width_loc * sizeof(dev_bf16));
    ca(&attn, kBlockSize * w.q_width_loc * sizeof(dev_bf16));
    ca(&o, kBlockSize * kHidden * sizeof(dev_bf16));
    ca(&gateup, kBlockSize * (2 * w.inter_loc) * sizeof(dev_bf16));
    ca(&gate, kBlockSize * w.inter_loc * sizeof(dev_bf16));
    ca(&h_proj, kDraftTokens * kSelRank * sizeof(dev_bf16));
    ca(&local_topk, kDraftTokens * kSelTopK * sizeof(uint64_t));
    ca(&round_ctx_proj, kBlockSize * kHidden * sizeof(dev_bf16));
    ca(&round_ctx_kv, kBlockSize * (2 * w.kv_width_loc) * sizeof(dev_bf16));
  }

  void ensure_ctx_cap(int m) {
    if (m <= ctx_cap) return;
    if (ctx_proj) cudaFree(ctx_proj);
    if (ctx_kv) cudaFree(ctx_kv);
    const int cap = std::max(m, 256);
    if (cudaMalloc(&ctx_proj, static_cast<size_t>(cap) * kHidden * sizeof(dev_bf16)) != cudaSuccess ||
        cudaMalloc(&ctx_kv, static_cast<size_t>(cap) * (2 * w.kv_width_loc) * sizeof(dev_bf16)) != cudaSuccess) {
      throw std::runtime_error("DFlash2 ctx workspace cudaMalloc failed");
    }
    ctx_cap = cap;
  }

  void inject_ctx_prefill(cublasHandle_t cublas, const dev_bf16* taps,
                          int start_pos, int n_commit, cudaStream_t st) {
    if (n_commit <= 0) return;
    const int skip = std::max(0, n_commit - kWindow);
    const int n = n_commit - skip;
    const int pos0 = start_pos + skip;
    const dev_bf16* taps_eff =
        taps + static_cast<size_t>(skip) * kTapConcat;
    ensure_ctx_cap(n);

    launch_linear_bf16(cublas, taps_eff, w.fc, ctx_proj, n, kTapConcat, kHidden, st);
    launch_rmsnorm(ctx_proj, w.hidden_norm, ctx_proj, n, kHidden, st);

    for (int i = 0; i < kLayers; ++i) {
      const auto& lw = w.layers[i];
      dev_bf16* ck_ring =
          ctx_k + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      dev_bf16* cv_ring =
          ctx_v + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      launch_linear_bf16(cublas, ctx_proj, lw.wkv, ctx_kv, n, kHidden,
                         2 * w.kv_width_loc, st);
      fused_kv_norm_rope_ring_hostlen_kernel<<<dim3(2 * w.kv_heads_loc, n), 64,
                                               0, st>>>(
          ctx_kv, lw.k_norm, ck_ring, cv_ring, pos0, n, w.kv_heads_loc);
    }
  }

  void inject_round_dev(cublasHandle_t cublas, const dev_bf16* taps,
                        const int* d_anchor_pos, const int* d_commit_len,
                        cudaStream_t st) {
    // Use fixed graph-safe round_ctx_proj/round_ctx_kv so prefill's growable
    // ensure_ctx_cap() can never free buffers referenced by captured CUDA graphs.
    launch_linear_bf16(cublas, taps, w.fc, round_ctx_proj, kBlockSize, kTapConcat,
                       kHidden, st);
    launch_rmsnorm(round_ctx_proj, w.hidden_norm, round_ctx_proj, kBlockSize,
                   kHidden, st);

    for (int i = 0; i < kLayers; ++i) {
      const auto& lw = w.layers[i];
      dev_bf16* ck_ring =
          ctx_k + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      dev_bf16* cv_ring =
          ctx_v + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      launch_linear_bf16(cublas, round_ctx_proj, lw.wkv, round_ctx_kv,
                         kBlockSize, kHidden, 2 * w.kv_width_loc, st);
      fused_kv_norm_rope_ring_devlen_kernel<<<dim3(2 * w.kv_heads_loc,
                                                   kBlockSize),
                                              64, 0, st>>>(
          round_ctx_kv, lw.k_norm, ck_ring, cv_ring, d_anchor_pos, d_commit_len,
          w.kv_heads_loc);
    }
  }

  void propose_dev(cublasHandle_t cublas, const dev_bf16* embed,
                   const dev_bf16* embed_norm, const uint8_t* unembed_fp8,
                   const float* unembed_scale, dev_bf16* z_base,
                   int vocab_v0, int vocab_S, int* d_ids,
                   const int* d_anchor_pos, const int* d_ctx_len,
                   const tp::NvSwitchP2pGroup* ftp_group, int ftp_rank,
                   int ftp_world, cudaStream_t st) {
    fill_mask_ids_kernel<<<1, 32, 0, st>>>(d_ids, kMaskTokenId);
    launch_embed_norm(d_ids, embed, embed_norm, x, kBlockSize, kHidden, st);

    const tp::TpRankRes* dres =
        (ftp_world > 1 && ftp_group != nullptr) ? ftp_group->dres[ftp_rank]
                                                : nullptr;

    for (int i = 0; i < kLayers; ++i) {
      const auto& lw = w.layers[i];
      // 1. Attention sublayer: fused QKV GEMM + fused Q/K Norm+RoPE + 8-warp
      //    vec4 SWA + Wo + zero-barrier Lamport AllReduce + Conv + Residual.
      launch_rmsnorm(x, lw.input_norm, h, kBlockSize, kHidden, st);
      launch_linear_bf16(cublas, h, lw.attn_kproj, dyn, kBlockSize, kHidden,
                         kConvProjOut, st);
      grouped_dynamic_conv_b8_kernel<<<kBlockSize, 256, 0, st>>>(
          h, dyn, lw.attn_base_k, h_conv, /*branch=*/0);

      launch_linear_bf16(cublas, h_conv, lw.wqkv, qkv, kBlockSize, kHidden,
                         w.qkv_width_loc, st);
      fused_qkv_norm_rope_b8_kernel<<<
          dim3(w.q_heads_loc + 2 * w.kv_heads_loc, kBlockSize), 64, 0, st>>>(
          qkv, lw.q_norm, lw.k_norm, q, k, v, d_anchor_pos, w.q_heads_loc,
          w.kv_heads_loc);

      const dev_bf16* ck_ring =
          ctx_k + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      const dev_bf16* cv_ring =
          ctx_v + static_cast<size_t>(i) * kWindow * w.kv_width_loc;
      noncausal_swa_attn_b8_kernel<<<dim3(w.q_heads_loc, kBlockSize), 256, 0, st>>>(
          q, ck_ring, cv_ring, k, v, attn, d_ctx_len, w.q_heads_loc,
          w.kv_heads_loc);

      launch_linear_bf16(cublas, attn, lw.wo, o, kBlockSize, w.q_width_loc,
                         kHidden, st);
      tp_lamport_conv_add_b8_kernel<<<18, 32, 0, st>>>(
          dres, ftp_world, ftp_rank, (i * 2 + 0) % 5, o, dyn, lw.attn_base_k, x);

      // 2. SwiGLU MLP sublayer: fused Gate+Up GEMM + fused SwiGLU + Wdown +
      //    zero-barrier Lamport AllReduce + Conv + Residual.
      launch_rmsnorm(x, lw.post_norm, h, kBlockSize, kHidden, st);
      launch_linear_bf16(cublas, h, lw.mlp_kproj, dyn, kBlockSize, kHidden,
                         kConvProjOut, st);
      grouped_dynamic_conv_b8_kernel<<<kBlockSize, 256, 0, st>>>(
          h, dyn, lw.mlp_base_k, h_conv, /*branch=*/0);

      launch_linear_bf16(cublas, h_conv, lw.wgateup, gateup, kBlockSize,
                         kHidden, 2 * w.inter_loc, st);
      fused_swiglu_b8_kernel<<<kBlockSize, 256, 0, st>>>(gateup, gate,
                                                         w.inter_loc);
      launch_linear_bf16(cublas, gate, lw.wdown, o, kBlockSize, w.inter_loc,
                         kHidden, st);
      tp_lamport_conv_add_b8_kernel<<<18, 32, 0, st>>>(
          dres, ftp_world, ftp_rank, (i * 2 + 1) % 5, o, dyn, lw.mlp_base_k, x);
    }

    // 3. Final RMSNorm -> sharded FP8 unembed -> vec8 local top-16 -> NVSwitch
    //    merge -> 7-step bilinear CandidateSelector walk!
    launch_rmsnorm(x + kHidden, w.norm, h, kDraftTokens, kHidden, st);
    launch_unembed_fp8_bf16out_batched(h, unembed_fp8, unembed_scale, z_base,
                                       kDraftTokens, kHidden, vocab_S, st);
    launch_linear_bf16(cublas, h, w.sel_hproj, h_proj, kDraftTokens, kHidden,
                       kSelRank, st);
    local_topk16_kernel<<<kDraftTokens, 256, 0, st>>>(
        z_base, vocab_v0, vocab_S, kValidVocab, local_topk);
    merge_and_select_path_kernel<<<1, 256, 0, st>>>(
        dres, ftp_rank, ftp_world, local_topk, h_proj, w.sel_pred_cb,
        w.sel_succ_cb, d_ids);
  }
};

}  // namespace umminfer::inkling2::dflash2
