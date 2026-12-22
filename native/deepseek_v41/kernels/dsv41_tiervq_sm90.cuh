// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Dual-Tier TierVQ-MoE (Hot MXFP4 TP-sharded + Cold 1.00-bit
// Hadamard 8D-VQ EP-sharded EF-SC-LUT) routed MoE dispatcher for DeepSeek-V4.1.
//
// Architecture:
//   - Hot experts (K=48, MXFP4, TP=world inter_loc=2304/world): native SM90
//     dsv41_moe_sm90.cu on `stream`.
//   - Cold experts (336/world per rank, full inter=2304 intact for FWHT-256):
//     zero-multiply byte-aligned uint8 EF-SC-LUT on `cold_stream` in parallel!
//   - Final fused epilogue combines Hot + Cold + Shared -> `out` and publishes
//     into the Lamport NVLink P2P mailbox (100% CUDA Graph capture-safe!).
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

void launch_dsv41_tiervq_moe_routed(
    const bf16* x, Mxfp4MoeTcWeight hot_w, TierVqColdLayerWeight cold_w,
    const bf16* shared_out, bf16* out, int m, int top_k, float swiglu_limit,
    MoeWorkspace moe_ws, TierVqWorkspace tvq_ws, cudaStream_t stream,
    cudaStream_t cold_stream, cudaEvent_t start_ev, cudaEvent_t done_ev,
    const LamportRankMailbox* publish_mbox = nullptr, bool enable_pdl = true);

}  // namespace umminfer::dsv41::kernels
