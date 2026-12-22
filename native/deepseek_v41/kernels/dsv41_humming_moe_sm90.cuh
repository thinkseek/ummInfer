// SPDX-License-Identifier: Apache-2.0
// Internal declarations for Humming 0.1.18 pure C++/CUDA Hopper SM90 FP8 WGMMA
// MXFP4 W4A8 MoE kernels (NO-TMA, DynamicToken FP8 activations, fused E8M0
// scale + per-expert ws2, zero padding, zero duplicate weights, zero Python).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace umminfer::dsv41::kernels {

// Humming SM90 FP8 WGMMA W4A8 W13 (N=1152, K=5120, E=384, BM=16, BN=128, BK=128,
// 3 stages, 3 CTAs/SM, Stream-K, 128 threads, NO-TMA).
void launch_dsv41_humming_moe_w13_tp4(
    const void* x_fp8, const float* x_scale, const void* w13_tc,
    const void* s13_tc, const float* ws2_13, void* gate_up_bf16,
    const uint32_t* sorted_ids, const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded, int32_t* locks, int m, int top_k,
    cudaStream_t stream);

// Humming SM90 FP8 WGMMA W4A8 W2 (N=5120, K=576, E=384, BM=16, BN=128, BK=64,
// 5 stages, 3 CTAs/SM, 128 threads, NO-TMA).
void launch_dsv41_humming_moe_w2_tp4(
    const void* act_fp8, const float* act_scale, const void* w2_tc,
    const void* s2_tc, const float* ws2_2, void* prefill_y_bf16,
    const uint32_t* sorted_ids, const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded, int slots, cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
