// SPDX-License-Identifier: Apache-2.0
// Pure host/device dispatch, swizzle, window-bounds, and frontend helpers for
// Qwen3-ASR. Kept free of CUDA runtime headers so offline host unit tests can
// verify every CTA swizzle bijection, row mapping, and boundary condition.
#pragma once

#include <cstddef>

#ifdef __CUDACC__
#define UMM_ASR_HD __host__ __device__ __forceinline__
#else
#define UMM_ASR_HD inline
#endif

namespace umminfer::native {

// Proven SM90 K-unroll split for decode GEMV: m = 1..2 are latency-bound and
// benefit from four 128-bit streaming weight loads in flight; larger m are
// issue-bound.
UMM_ASR_HD constexpr int asr_gemv_unroll_for(int m) { return m <= 2 ? 4 : 1; }

// Dual-weight SwiGLU GEMV loads both gate and up rows per K step, so kUnroll=2
// already keeps four 128-bit weight loads in flight at m = 1..2.
UMM_ASR_HD constexpr int asr_swiglu_unroll_for(int m) { return m <= 2 ? 2 : 1; }

// Default Split-KV degree for single-token (m==1) FlashDecoding on Hopper SM90.
// With n_kv_heads=8 and 2:1 GQA head sharing, 8 splits x 8 warps/CTA yields
// 64 CTAs (512 warps) across Hopper SMs while halving KV cache reads.
inline constexpr int kAsrDecodeAttnSplits = 8;

// Use SM90 32x64x64 3-stage MMA GEMM when m >= 16 and 64x64 grid leaves
// Hopper SMs under-subscribed or suffers high M-padding waste.
UMM_ASR_HD constexpr bool asr_use_mma_32x64(int m, int n, int k) {
  if (!(m >= 16 && (k & 7) == 0 && (n & 1) == 0 && k > 0 && n > 0)) return false;
  const int tiles_64 = ((m + 63) / 64) * ((n + 63) / 64);
  return tiles_64 <= 160;
}

// Eligibility predicate for Hopper SM90 FP8 E4M3 row-wise weight-only (W8A16)
// single-stream (m==1) decode: requires text_head_dim == 128 and all decoder
// projection K dims divisible by 16 for 128-bit uint4 streaming FP8 loads.
UMM_ASR_HD constexpr bool asr_can_use_fp8_decode(int text_h, int text_inter,
                                                 int text_q_heads,
                                                 int text_head_dim) {
  const int q_dim = text_q_heads * text_head_dim;
  return text_head_dim == 128 && text_h > 0 && text_inter > 0 && q_dim > 0 &&
         (text_h & 15) == 0 && (text_inter & 15) == 0 && (q_dim & 15) == 0;
}

// Use SM90 64x64x64 BF16 Tensor Core MMA when m >= 16 and shapes allow 128-bit
// cp.async K-staging plus bf162 stores. Smaller m stays on 1-warp/row GEMV.
UMM_ASR_HD constexpr bool asr_use_mma_gemm(int m, int n, int k) {
  return m >= 16 && (k & 7) == 0 && (n & 1) == 0 && k > 0 && n > 0;
}

// Use fused 3-way Q/K/V MMA GEMM when m >= 16 and each projection's N is a
// positive multiple of tile_bn (64) so every CTA belongs cleanly to one proj.
UMM_ASR_HD constexpr bool asr_use_qkv_mma_gemm(int m, int n0, int n1, int n2,
                                               int k, int tile_bn = 64) {
  return m >= 16 && k > 0 && (k & 7) == 0 && tile_bn > 0 && n0 > 0 && n1 > 0 &&
         n2 > 0 && (n0 % tile_bn) == 0 && (n1 % tile_bn) == 0 &&
         (n2 % tile_bn) == 0;
}

// Use fused dual-output SwiGLU MMA GEMM (64x32x64) when m >= 16 and shapes
// satisfy 128-bit cp.async staging plus bf162 stores.
UMM_ASR_HD constexpr bool asr_use_swiglu_mma_gemm(int m, int n, int k) {
  return m >= 16 && (k & 7) == 0 && (n & 1) == 0 && k > 0 && n > 0;
}

// Use SM90 implicit-GEMM BF16 Tensor Core Conv2d 3x3s2 when both channel dims
// are large enough to amortize MMA tile staging (conv2d2/conv2d3: 480->480).
UMM_ASR_HD constexpr bool asr_use_mma_conv(int ci, int co) {
  return ci >= 16 && co >= 16;
}

struct AsrGemmTileCoord {
  int tile_n;
  int tile_m;
};

// Bijective L2-friendly CTA swizzle over [0, grid_x) x [0, grid_y).
// Groups up to `group_m` M-tiles together before advancing along N so each
// weight tile loaded into L2 is reused across multiple M-tiles during prefill
// and audio-encoder forward passes.
UMM_ASR_HD AsrGemmTileCoord asr_swizzle_gemm_cta(int block_x, int block_y,
                                                 int grid_x, int grid_y,
                                                 int group_m = 8) {
  if (grid_y <= 1 || group_m <= 1) return AsrGemmTileCoord{block_x, block_y};
  const int linear = block_y * grid_x + block_x;
  const int group_size = group_m * grid_x;
  const int group_id = linear / group_size;
  const int first_m = group_id * group_m;
  const int rem_m = grid_y - first_m;
  const int actual_gm = rem_m < group_m ? rem_m : group_m;
  const int in_group = linear - group_id * group_size;
  return AsrGemmTileCoord{in_group / actual_gm, first_m + (in_group % actual_gm)};
}

struct AsrMultiGemvRowLoc {
  int proj;
  int local_row;
};

// Maps a flat output row in [0, sum(n_outs)) across up to 3 fused projections
// sharing the same input vector x (e.g. Q, K, V). Returns {-1, -1} out of range.
UMM_ASR_HD AsrMultiGemvRowLoc asr_multi_gemv_locate_row(int global_row,
                                                        const int* n_outs,
                                                        int count) {
  if (global_row < 0) return AsrMultiGemvRowLoc{-1, -1};
  int r = global_row;
  for (int p = 0; p < count; ++p) {
    if (r < n_outs[p]) return AsrMultiGemvRowLoc{p, r};
    r -= n_outs[p];
  }
  return AsrMultiGemvRowLoc{-1, -1};
}

struct AsrAttnWindow {
  int lo;
  int hi;
};

// Bidirectional non-overlapping fixed-window attention bounds for the Whisper-
// style audio tower (window_len = 104 for both Qwen3-ASR 0.6B and 1.7B).
UMM_ASR_HD AsrAttnWindow asr_audio_attn_window_bounds(int qi, int nkv,
                                                      int window_len) {
  if (window_len <= 0 || nkv <= 0) return AsrAttnWindow{0, 0};
  const int wstart = (qi / window_len) * window_len;
  const int wend = wstart + window_len;
  return AsrAttnWindow{wstart, wend < nkv ? wend : nkv};
}

// Contiguous Split-KV token range [lo, hi) for split `sp` out of `num_splits`
// covering [0, seq_len). Guarantees partition completeness with zero overlap.
UMM_ASR_HD AsrAttnWindow asr_split_kv_bounds(int seq_len, int sp,
                                             int num_splits) {
  if (seq_len <= 0 || num_splits <= 0 || sp < 0 || sp >= num_splits) {
    return AsrAttnWindow{0, 0};
  }
  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int lo = sp * chunk;
  if (lo >= seq_len) return AsrAttnWindow{seq_len, seq_len};
  const int hi = lo + chunk;
  return AsrAttnWindow{lo, hi < seq_len ? hi : seq_len};
}

// Maps a flat N-tile index in [0, sum(n_outs)/tile_bn) across 3 fused Q/K/V
// projections (each n_out[p] a multiple of tile_bn) to {proj, local_n0}.
UMM_ASR_HD AsrMultiGemvRowLoc asr_qkv_mma_locate_tile(int tile_n,
                                                      const int* n_outs,
                                                      int tile_bn = 64) {
  if (tile_n < 0 || tile_bn <= 0) return AsrMultiGemvRowLoc{-1, -1};
  int t = tile_n;
  for (int p = 0; p < 3; ++p) {
    const int tiles_p = n_outs[p] / tile_bn;
    if (t < tiles_p) return AsrMultiGemvRowLoc{p, t * tile_bn};
    t -= tiles_p;
  }
  return AsrMultiGemvRowLoc{-1, -1};
}

// Number of leading STFT frames (out of k_chunk_frames) that can touch any
// non-zero sample in a zero-padded 30s waveform of `real_samples` samples.
// Frames at t >= active_frames see exclusively zero samples and therefore
// produce exact log10(1e-10) = -10.0 across all mel bands.
UMM_ASR_HD int asr_mel_active_frames(int real_samples, int k_chunk_frames,
                                     int k_nfft, int k_hop) {
  if (real_samples <= 0 || k_chunk_frames <= 0 || k_hop <= 0) return 0;
  const int n = (real_samples + (k_nfft / 2) + k_hop - 1) / k_hop;
  return n < k_chunk_frames ? n : k_chunk_frames;
}

}  // namespace umminfer::native

#undef UMM_ASR_HD
