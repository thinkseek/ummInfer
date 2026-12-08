// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 CUDA kernels for Inkling-2-Mini native vision encoder.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace umminfer::inkling2_vision {

// Fused RGB uint8 -> pad(-1.0) -> rescale -> normalize -> spatial-merge-block
// patches [num_patches, 1200] BF16.
void launch_rgb_to_patches_bf16(const uint8_t* rgb_u8_dev, int height,
                                int width, int grid_h, int grid_w,
                                float rescale_factor, float mean0, float mean1,
                                float mean2, float std0, float std1, float std2,
                                float pad_value_raw,
                                __nv_bfloat16* patches_out_dev,
                                cudaStream_t stream);

// Convert HF pixel_values [num_tokens, 40, 40, 3] FP32 -> [num_patches, 1200] BF16.
void launch_pixel_values_to_patches_bf16(const float* pixel_values_dev,
                                         int num_tokens,
                                         __nv_bfloat16* patches_out_dev,
                                         cudaStream_t stream);

// Fused: bilinear 32x32 pos_emb interpolation + add to patch_emb + prepend CLS
// token + pre_layernorm -> hidden_states [seq_len, 1024] + layer0 ln_1 ->
// norm_out [seq_len, 1024].
void launch_posemb_cls_pre_ln_and_ln1(
    const __nv_bfloat16* patch_emb,      // [num_patches, 1024]
    const __nv_bfloat16* pos_emb_table,  // [1024, 1024] (32x32)
    const __nv_bfloat16* class_emb,      // [1024]
    const __nv_bfloat16* cls_pos_emb,    // [1024]
    const __nv_bfloat16* ln_pre_w,       // [1024]
    const __nv_bfloat16* ln_pre_b,       // [1024]
    const __nv_bfloat16* ln1_0_w,        // [1024]
    const __nv_bfloat16* ln1_0_b,        // [1024]
    int grid_h, int grid_w, float eps,
    __nv_bfloat16* hidden_states_out,    // [seq_len, 1024]
    __nv_bfloat16* norm_out,             // [seq_len, 1024]
    cudaStream_t stream);

// Precompute axial 2D RoPE (cos, sin) pairs [seq_len, 32] float2 on GPU.
void launch_precompute_axial_rope(int grid_h, int grid_w, float rope_theta,
                                  float2* cos_sin_out, cudaStream_t stream);

// In-place pairwise Axial 2D RoPE on Q and K slices of packed QKV
// [seq_len, 3072] BF16 (bias already fused in cuBLASLt epilogue; V untouched).
void launch_qk_rope_inplace(__nv_bfloat16* qkv,    // [seq_len, 3072]
                            const float2* cos_sin,  // [seq_len, 32]
                            int seq_len, cudaStream_t stream);

// Hopper SM90 Register-Tiled Tensor Core FlashAttention-2 (head_dim=64,
// num_heads=16, bidirectional, zero S^2 materialization).
// Reads Q/K/V directly from strided packed qkv [seq_len, 3072] BF16 and writes
// attn_out [seq_len, 1024] BF16.
void launch_vision_flash_attn_bf16(const __nv_bfloat16* qkv,  // [seq_len, 3072]
                                   __nv_bfloat16* attn_out,   // [seq_len, 1024]
                                   int seq_len, int num_heads,
                                   cudaStream_t stream);

// Fused: residual += ls_gamma * proj AND optional LayerNorm(residual) ->
// norm_out (for D=1024). Bias already fused in cuBLASLt epilogue.
// If ln_w == nullptr, skips LayerNorm.
void launch_fused_ls_residual_ln(
    const __nv_bfloat16* proj,       // [seq_len, 1024]
    const __nv_bfloat16* ls_gamma,   // [1024]
    __nv_bfloat16* residual,         // [seq_len, 1024] in/out
    const __nv_bfloat16* ln_w,       // [1024] or nullptr
    const __nv_bfloat16* ln_b,       // [1024] or nullptr
    float eps,
    __nv_bfloat16* norm_out,         // [seq_len, 1024] or nullptr
    int seq_len, cudaStream_t stream);

// Exact GELU (erf) in-place on [rows, cols] BF16 (bias already fused in
// cuBLASLt epilogue when present).
void launch_gelu_inplace(__nv_bfloat16* x, int rows, int cols,
                         cudaStream_t stream);

// Dynamic per-tensor BF16 -> FP8 E4M3 quantization (zero host sync).
// Writes scale_dev[0] = max(amax, 1e-12) / 448.0f and fp8_out[n].
void launch_bf16_to_fp8_e4m3_dynamic(const __nv_bfloat16* src,
                                     __nv_fp8_e4m3* dst,
                                     float* amax_scratch_dev,
                                     float* scale_out_dev, int numel,
                                     cudaStream_t stream);

// Convert BF16 -> FP32 on device.
void launch_bf16_to_fp32(const __nv_bfloat16* src, float* dst, int numel,
                         cudaStream_t stream);

}  // namespace umminfer::inkling2_vision
