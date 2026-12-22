// SPDX-License-Identifier: Apache-2.0
// Internal declaration for Humming 0.1.18 pure C++/CUDA Hopper SM90 FP8 WGMMA
// MXFP8 W8A8 Dense prefill kernels (NO-TMA, DynamicToken FP8 activations,
// flat_weight layout, Stream-K, zero Python/PyTorch).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace umminfer::dsv41::kernels {

// Returns true if (n, k) matched a specialized DeepSeek-V4.1 TP=4 shape and
// launched the SM90 FP8 WGMMA W8A8 kernel; false lets caller fall back.
bool launch_dsv41_humming_dense_w8a8_sm90(
    const void* x_fp8, const float* x_scale, const void* w_flat_fp8,
    const void* s_hm_e8m0, void* y_bf16, int32_t* locks, int m, int n, int k,
    cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
