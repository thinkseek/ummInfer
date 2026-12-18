// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA CSA2 Sparse MLA + Compressor + RoPE kernels for
// DeepSeek-V4.1-Flash-1214:
//   - YaRN & base GPT-J RoPE table builder (64 RoPE dims on 512 head_dim)
//   - Fused Q/KV RMSNorm (eps=1e-20) + KV RoPE + SWA-128 FP8 UE8M0 cache insert
//   - Fused Q RoPE ([M, n_local_heads, 512])
//   - Streaming KV Compressor (ratio=2 FP32 softmax pooling + ratio=1) +
//     compressed KV FP4 (per-16 E4M3) cache insert
//   - Split-KV TensorCore Sparse MLA (m16n8k16, zero head padding for TP4 16H)
//   - Fused Split-Combine + Attention Sink + Inverse GPT-J RoPE -> wo_a layout
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

// Build cos/sin table [max_seq_len, 64] FP32 (first 32 = cos, next 32 = sin).
//   - compress_ratio == 0: base=10000, original_seq_len=0 (no YaRN)
//   - compress_ratio > 0:  base=160000, original_seq_len=65536, factor=16,
//                          beta_fast=32, beta_slow=1 (YaRN)
void launch_dsv41_build_rope_table(float* cos_sin_out, int max_seq_len,
                                   int rope_dim, float base_theta,
                                   int original_seq_len, float factor,
                                   float beta_fast, float beta_slow,
                                   cudaStream_t stream);

// Fused Q/KV RMSNorm + KV GPT-J RoPE + per-32 UE8M0 FP8 quant + SWA insert.
//   qkv_in:   [M, 1792] BF16 (first 1280 = q_lora, last 512 = kv)
//   qr_out:   [M, 1280] BF16 (normalized q_lora)
//   swa_cache: array of SwaKvRecord indexed by swa_slots[t] (skip if slot < 0)
void launch_dsv41_qkv_norm_rope_insert(
    const bf16* qkv_in, int ld_qkv, bf16* qr_out, int ld_qr,
    const bf16* q_norm_w, const bf16* kv_norm_w, float eps,
    SwaKvRecord* swa_cache, const int* swa_slots, const int64_t* positions,
    const float* cos_sin, int m, cudaStream_t stream, bool enable_pdl = true);

// KV-only RMSNorm + RoPE + SWA insert (used by DSpark context KV from main_x).
void launch_dsv41_kv_norm_rope_insert(
    const bf16* kv_in, int ld_kv, const bf16* kv_norm_w, float eps,
    SwaKvRecord* swa_cache, const int* swa_slots, const int64_t* positions,
    const float* cos_sin, int m, cudaStream_t stream);

// Apply GPT-J RoPE in-place (or out-of-place) to dims 448..511 of q [M, H, 512].
void launch_dsv41_q_rope(const bf16* q_in, bf16* q_out,
                         const int64_t* positions, const float* cos_sin, int m,
                         int n_heads, cudaStream_t stream,
                         bool enable_pdl = true);

// Streaming Compressor (ratio=2 FP32 softmax pool, or ratio=1 pass-through) +
// RMSNorm(512, eps=1e-20).
//   kv_raw:    [M, 512] FP32 (from wkv)
//   score_raw: [M, 512] FP32 (from wgate; nullptr when ratio == 1)
//   kv_state:  [2, 512] FP32 carry state across steps (ratio == 2)
//   sc_state:  [2, 512] FP32 carry state across steps (ratio == 2)
//   latent_out:[n_emitted, 512] BF16 (pre-RoPE normalized compressed latents)
//   Returns n_emitted = ((start_pos + m) / ratio) - (start_pos / ratio).
int launch_dsv41_compressor_pool_norm(
    const float* kv_raw, const float* score_raw, float* kv_state,
    float* sc_state, const bf16* norm_w, float eps, bf16* latent_out,
    int start_pos, int m, int ratio, cudaStream_t stream);

// Graph-capturable device-position variant of compressor_pool_norm:
// reads start_pos = *d_start_pos on GPU and computes n_emitted internally.
void launch_dsv41_compressor_pool_norm_devpos(
    const float* kv_raw, const float* score_raw, float* kv_state,
    float* sc_state, const bf16* norm_w, float eps, bf16* latent_out,
    const int* d_start_pos, int m, int ratio, cudaStream_t stream);

// RoPE compressed latents at pos = (start_comp_idx + j) * ratio + rope_offset,
// quantize per-16 E4M3 FP4 (exact model.py:761), and insert into CompKvRecord
// physical slot `start_comp_idx + j`.
void launch_dsv41_comp_kv_rope_insert(const bf16* latent_pre_rope,
                                      CompKvRecord* comp_cache,
                                      int start_comp_idx, int n_emitted,
                                      int ratio, const float* cos_sin,
                                      cudaStream_t stream,
                                      int64_t rope_offset = 0);

// Graph-capturable device-position variant of comp_kv_rope_insert:
// fixed grid ceil(m / ratio), reads start_pos = *d_start_pos (and optional
// logical RoPE offset `*d_rope_offset`, strictly even) on GPU.
void launch_dsv41_comp_kv_rope_insert_devpos(
    const bf16* latent_pre_rope, CompKvRecord* comp_cache,
    const int* d_start_pos, int m, int ratio, const float* cos_sin,
    cudaStream_t stream, const int64_t* d_rope_offset = nullptr);

// Split-KV TensorCore Sparse MLA + Fused Combine + Attention Sink + Inverse
// GPT-J RoPE -> out_rot [M, n_local_groups, (n_heads/groups)*512].
//   n_heads must be 16 (TP4; or <= 16 padded).
//   swa_indices:  [M, swa_k] int32 (-1 = masked)
//   comp_indices: [M, comp_k] int32 (-1 = masked; nullptr when comp_k == 0)
//   If apply_inv_rope == true, writes inverse-rotated output ready for wo_a.
void launch_dsv41_sparse_mla(
    const bf16* q, const SwaKvRecord* swa_cache, const int* swa_indices,
    int swa_k, const CompKvRecord* comp_cache, const int* comp_indices,
    int comp_k, const float* attn_sink, float softmax_scale,
    const int64_t* positions, const float* cos_sin, bf16* out, int m,
    int n_heads, MlaWorkspace ws, cudaStream_t stream,
    bool apply_inv_rope = true, bool enable_pdl = true);

}  // namespace umminfer::dsv41::kernels
