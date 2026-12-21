// SPDX-License-Identifier: Apache-2.0
// Internal declarations for Humming 0.1.18 pure C++/CUDA Hopper SM90 WGMMA
// MXFP4 W4A16 MoE kernels (zero padding, zero Python/PyTorch, shared weights
// with Mxfp4MoeTcWeight).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace umminfer::dsv41::kernels {

// Humming SM90 WGMMA BF16 x MXFP4 W13 (N=1152, K=5120, E=384, BM=16, BN=128, BK=64, Stream-K).
void launch_dsv41_humming_moe_w13_tp4(
    const void* x_bf16, const void* w13_tc, const void* s13_tc,
    void* gate_up_bf16, const uint32_t* sorted_ids,
    const uint32_t* expert_ids, const uint32_t* num_tokens_padded,
    int32_t* locks, int m, int top_k, cudaStream_t stream);

// Humming SM90 WGMMA BF16 x MXFP4 W2 (N=5120, K=576, E=384, BM=16, BN=256, BK=64).
void launch_dsv41_humming_moe_w2_tp4(
    const void* act_bf16, const void* w2_tc, const void* s2_tc,
    void* prefill_y_bf16, const uint32_t* sorted_ids,
    const uint32_t* expert_ids, const uint32_t* num_tokens_padded,
    int slots, cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
