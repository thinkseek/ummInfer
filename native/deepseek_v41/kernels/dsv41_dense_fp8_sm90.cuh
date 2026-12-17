// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA Dense MXFP8 (W8A16) and BF16 GEMM/GEMV kernels for
// DeepSeek-V4.1-Flash-1214:
//   - wq_a|wkv (5120->1792), wq_b (1280->8192 TP4), wo_a (2x[4096->1024] TP4),
//     wo_b (2048->5120 TP4 + optional fused Lamport publish),
//     shared_w13 (5120->1152 TP4), shared_w2 (576->5120 TP4),
//     indexer.wq_b (1280->4096), engram.wkv (6144->25600),
//     mtp.0.main_proj (15360->5120), lm_head (5120->32320 TP4 BF16->FP32).
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

// General MXFP8 W8A16 GEMM: Y[M, N] = X[M, K] @ dequant(W)^T.
//   - M <= 8: Hopper SM90 register-direct m16n8k16 Split-K + PDL.
//   - M > 8:  Hopper SM90 tiled BM=32 BN=128 m16n8k16 reading the exact same W.
// Grouped mode (wo_a): set n_group > 0 (e.g. 1024) and x_gstride (e.g. 4096);
//   output columns [g*n_group, (g+1)*n_group) read X[t, g*x_gstride + 0..K-1].
// Optional Lamport publish (wo_b): when publish_mbox != nullptr (M <= 8),
//   epilogue also sanitizes -0.0 and pushes into the Lamport all-reduce mailbox.
void launch_dsv41_mxfp8_gemm(
    const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y, int ldy, int m,
    DenseSplitKWorkspace ws, cudaStream_t stream, int n_group = 0,
    int x_gstride = 0, const LamportRankMailbox* publish_mbox = nullptr,
    bool enable_pdl = true, int force_sk = 0);

// Fused wq_b GEMM + GPT-J RoPE for the decode path (M <= 8). Each 512-dim
// head's last 64 dims (columns 448..511, the 8th 64-col tile: tile_n & 7 == 7)
// rotate the half-split pairs (d, d+32) in the FP32 reduction before BF16 store.
// cos_sin layout: [pos*64 + i] = cos, [pos*64 + 32 + i] = sin for i in 0..31.
void launch_dsv41_mxfp8_gemm_q_rope(
    const bf16* x, int ldx, Mxfp8TcWeight w, bf16* y, int ldy, int m,
    const int64_t* positions, const float* cos_sin, int n_heads,
    DenseFp8Workspace ws, cudaStream_t stream, bool enable_pdl = true);

// Fast BF16 linear (row-major W[N, K] BF16 -> FP32 or BF16 output):
//   Used for lm_head (N=32320 TP4, K=5120), router gate (N=384/128, K=5120),
//   compressor wkv/wgate (N=512, K=5120), indexer wk (N=128, K=512) &
//   weights_proj (N=32, K=5120).
void launch_dsv41_bf16_linear_f32(const bf16* x, int ldx, const bf16* w,
                                  float* y, int ldy, int m, int n, int k,
                                  cudaStream_t stream, float out_scale = 1.0f);

void launch_dsv41_bf16_linear_bf16(const bf16* x, int ldx, const bf16* w,
                                   bf16* y, int ldy, int m, int n, int k,
                                   cudaStream_t stream);

// BF16 activation x FP32 weight [N, K] -> FP32 output (compressor ratio=2 wkv/wgate).
void launch_dsv41_bf16_f32w_linear_f32(const bf16* x, int ldx, const float* w,
                                       float* y, int ldy, int m, int n, int k,
                                       cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
