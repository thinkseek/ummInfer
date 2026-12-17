// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA 4-Stream Hyper-Connections (mHC), Engram Gate,
// RMSNorm, and Fused TP4 NVSwitch Lamport All-Reduce + mHC + RMSNorm kernels.
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

// Compute mHC coefficients (pre [M,4], post [M,4], comb [M,4,4]) from 4-stream
// residual [M, 4, 5120] BF16 via Split-K FP32 projection + 20-iter Sinkhorn.
// Designed to execute on side stream `mhc_stream` overlapped with Attn/MoE.
void launch_dsv41_hc_mixes(const bf16* residual, const float* hc_fn,
                           const float* hc_scale, const float* hc_base, int m,
                           float norm_eps, float hc_eps, int sinkhorn_iters,
                           MhcWorkspace ws, cudaStream_t stream);

// Collapse 4-stream residual [M, 4, 5120] with pre_mix [M, 4] and optionally
// apply RMSNorm (eps=1e-20).
//   - If norm_w != nullptr: writes normalized output to `norm_out`
//     (and pre-norm collapsed output to `collapsed_out` if non-null).
//   - If norm_w == nullptr: writes collapsed output to `collapsed_out` (or `norm_out`).
void launch_dsv41_hc_pre_rmsnorm(const bf16* residual, const float* pre_mix,
                                 const bf16* norm_w, float eps,
                                 bf16* norm_out, bf16* collapsed_out, int m,
                                 cudaStream_t stream);

// Standalone mHC post-mix (for prefill or unfused path):
//   out[t, dst, d] = bf16(post[t,dst]*x[t,d] + sum_src comb[t,src,dst]*res[t,src,d])
void launch_dsv41_hc_post(const bf16* x, const bf16* residual,
                          const float* post, const float* comb,
                          bf16* residual_out, int m, cudaStream_t stream);

// Standalone RMSNorm [M, dim] BF16 -> BF16 (dim must be a multiple of 8).
void launch_dsv41_rmsnorm(const bf16* x, const bf16* norm_w, float eps, bf16* y,
                          int m, int dim, cudaStream_t stream);

// Engram gating & residual add at layers 1 and 14:
//   h: [M, 4, 5120] BF16 (in-place or out-of-place -> h_out)
//   kv: [M, 25600] BF16 (first 20480 = key[M,4,5120], last 5120 = value[M,5120])
//   engram_mask: [M] uint8 (optional; 0 -> gate=0 for image tokens)
void launch_dsv41_engram_gate(const bf16* h_in, const bf16* kv,
                              const bf16* q_weight, const bf16* k_weight,
                              const uint8_t* engram_mask, float eps,
                              bf16* h_out, int m, cudaStream_t stream);

// Initialize a rank's 3-generation Lamport mailbox to BF16 -0.0 (0x8000) and
// reset stage_state = {0, 0}.
void launch_dsv41_lamport_init(const LamportRankMailbox& mbox,
                               cudaStream_t stream);

// Standalone Lamport publisher (pushes [M, 5120] BF16 to mcast or peers[]).
void launch_dsv41_lamport_publish(const bf16* x, int m,
                                  const LamportRankMailbox& mbox,
                                  cudaStream_t stream, bool enable_pdl = true);

// Fused Lamport All-Reduce + mHC Post + Collapse + RMSNorm (eps=1e-20).
//   - Spins on 3-gen Lamport BF16 mailbox until all `tp_world` ranks land,
//     sums in FP32 -> BF16, applies mHC post -> `residual_out [M,4,5120]`,
//     resets consumed mailbox slots to 0x8000, advances NEXT_STAGE.
//   - If !residual_only: collapses with `pre_mix` and computes RMSNorm with
//     `norm_w` -> `norm_out [M,5120]`.
void launch_dsv41_lamport_collect_mhc_rmsnorm(
    const LamportRankMailbox& mbox, const bf16* residual_in, const float* post,
    const float* comb, const float* pre_mix, const bf16* norm_w, float eps,
    bf16* residual_out, bf16* norm_out, int m, bool residual_only,
    cudaStream_t stream, bool enable_pdl = true);

}  // namespace umminfer::dsv41::kernels
