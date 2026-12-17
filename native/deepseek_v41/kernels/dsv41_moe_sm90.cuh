// SPDX-License-Identifier: Apache-2.0
//
// Hopper SM90 Pure C++/CUDA MXFP4 MoE + Router + Shared Expert kernels for
// DeepSeek-V4.1-Flash-1214:
//   - Backbone: 384 routed experts, top-6, hidden=5120, inter_loc=576 (TP4),
//     sqrtsoftplus + noaux_tc bias + bias_vl, routed_scaling=1.5, swiglu_limit=10.
//   - DSpark:   128 routed experts, top-3, hidden=5120, inter_loc=576 (TP4).
//   - Both M=1..8 register-direct Expert-Union fast path (with Hopper PDL +
//     optional fused Lamport publish) and M>8 grouped prefill path reading the
//     exact same single-copy Mxfp4MoeTcWeight.
#pragma once

#include "dsv41_kernel_types.hpp"

namespace umminfer::dsv41::kernels {

// Router: logits = x_f32 @ gate_w_f32^T -> sqrt(softplus(logits)) ->
// top-k on (scores + bias_or_vl) -> gather unbiased scores -> normalize ->
// scale by routed_scaling.
void launch_dsv41_moe_route(const bf16* x, const bf16* gate_w,
                            const float* bias, const float* bias_vl,
                            const uint8_t* is_image_mask, int m,
                            int num_experts, int top_k, float routed_scaling,
                            MoeWorkspace ws, cudaStream_t stream);

// Routed MoE forward (consumes ws.topk_ids / ws.topk_weights).
// If shared_out != nullptr, adds shared_out[t, c] before BF16 round.
// If publish_mbox != nullptr (M <= 8), also sanitizes -0.0 and publishes
// directly into the TP4 Lamport all-reduce mailbox.
void launch_dsv41_moe_routed(const bf16* x, Mxfp4MoeTcWeight w,
                             const bf16* shared_out, bf16* out, int m,
                             int top_k, float swiglu_limit, MoeWorkspace ws,
                             cudaStream_t stream,
                             const LamportRankMailbox* publish_mbox = nullptr,
                             bool enable_pdl = true);

// Shared expert MLP: gate_up (MXFP8 [2*inter_loc, 5120]) -> clamped SwiGLU ->
// down (MXFP8 [5120, inter_loc]).
void launch_dsv41_shared_mlp(const bf16* x, Mxfp8TcWeight w13_shared,
                             Mxfp8TcWeight w2_shared, bf16* inter_buf,
                             bf16* out, int m, float swiglu_limit,
                             DenseSplitKWorkspace dense_ws,
                             cudaStream_t stream, bool enable_pdl = true);

// Standalone clamped SwiGLU on concatenated [M, 2*inter] (gate = [0..inter),
// up = [inter..2*inter)) -> [M, inter] BF16.
void launch_dsv41_clamped_swiglu(const bf16* gate_up, bf16* out, int m,
                                 int inter, float limit, cudaStream_t stream);

}  // namespace umminfer::dsv41::kernels
