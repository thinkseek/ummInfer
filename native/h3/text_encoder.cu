// SPDX-License-Identifier: Apache-2.0
#include "text_encoder.hpp"

#include "embeddings.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

namespace umminfer::h3 {
namespace {
std::string L(int i) { return "model.language_model.layers." + std::to_string(i) + "."; }
}  // namespace

std::unique_ptr<H3TextEncoder> load_text_encoder(WeightStore& ws) {
  auto m = std::make_unique<H3TextEncoder>();
  m->embed = ws.load_bf16("model.language_model.embed_tokens.weight");
  m->layers.reserve(kTeLayersUsed);
  for (int i = 0; i < kTeLayersUsed; ++i) {
    const std::string p = L(i);
    TeLayerW w;    w.input_norm = ws.load_bf16(p + "input_layernorm.weight");
    w.post_norm = ws.load_bf16(p + "post_attention_layernorm.weight");
    w.q_norm = ws.load_bf16(p + "self_attn.q_norm.weight");
    w.k_norm = ws.load_bf16(p + "self_attn.k_norm.weight");
    w.q_proj = ws.load_bf16(p + "self_attn.q_proj.weight");
    w.k_proj = ws.load_bf16(p + "self_attn.k_proj.weight");
    w.v_proj = ws.load_bf16(p + "self_attn.v_proj.weight");
    w.o_proj = ws.load_bf16(p + "self_attn.o_proj.weight");
    w.gate = ws.load_bf16(p + "mlp.gate_proj.weight");
    w.up = ws.load_bf16(p + "mlp.up_proj.weight");
    w.down = ws.load_bf16(p + "mlp.down_proj.weight");
    m->layers.push_back(std::move(w));
  }
  return m;
}

void text_encode(H3Runtime& rt, const H3TextEncoder& m,
                 const std::vector<int>& token_ids, Bf16* out_hidden) {
  cudaStream_t s = rt.stream;
  cudaSetDevice(rt.device);
  const int N = static_cast<int>(token_ids.size());
  const int H = kTeHidden, Qw = kTeHeads * kTeHeadDim;   // 8192
  const int Kw = kTeKvHeads * kTeHeadDim;                // 1024

  DeviceBuf ids({N}, DType::kF32);  // 4-byte storage read as int
  H3_CUDA_CHECK(cudaMemcpy(ids.data, token_ids.data(), N * sizeof(int),
                           cudaMemcpyHostToDevice));
  DeviceBuf hidden({N, H}, DType::kBF16);
  gather_embed_bf16(hidden.bf16(), m.embed.bf16(),
                    static_cast<const int*>(ids.data), N, H, s);

  const RotaryTable rot = build_text_rotary(N, kTeHeadDim, 5000000.0f);
  DeviceBuf cos({N, kTeHeadDim}, DType::kF32);
  DeviceBuf sin({N, kTeHeadDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos.data, rot.cos.data(),
                           rot.cos.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin.data, rot.sin.data(),
                           rot.sin.size() * sizeof(float),
                           cudaMemcpyHostToDevice));

  DeviceBuf normed({N, H}, DType::kBF16);
  DeviceBuf q({N, Qw}, DType::kBF16);
  DeviceBuf kk({N, Kw}, DType::kBF16);
  DeviceBuf vv({N, Kw}, DType::kBF16);
  DeviceBuf attn_wide({N, Qw}, DType::kBF16);
  DeviceBuf attn({N, H}, DType::kBF16);
  DeviceBuf gate({N, kTeInter}, DType::kBF16);
  DeviceBuf up({N, kTeInter}, DType::kBF16);
  DeviceBuf ff({N, kTeInter}, DType::kBF16);

  for (int li = 0; li < kTeLayersUsed; ++li) {
    const TeLayerW& w = m.layers[li];
    // attention
    rms_norm_bf16(hidden.bf16(), w.input_norm.bf16(), normed.bf16(), N, H,
                  kTeEps, s);
    gemm_bf16(rt, normed.bf16(), w.q_proj.bf16(), nullptr, q.bf16(), N, Qw, H);
    gemm_bf16(rt, normed.bf16(), w.k_proj.bf16(), nullptr, kk.bf16(), N, Kw, H);
    gemm_bf16(rt, normed.bf16(), w.v_proj.bf16(), nullptr, vv.bf16(), N, Kw, H);
    rms_norm_bf16(q.bf16(), w.q_norm.bf16(), q.bf16(), N * kTeHeads,
                  kTeHeadDim, kTeEps, s);
    rms_norm_bf16(kk.bf16(), w.k_norm.bf16(), kk.bf16(), N * kTeKvHeads,
                  kTeHeadDim, kTeEps, s);
    rope_rotate_half_bf16(q.bf16(), cos.f32(), sin.f32(), N, kTeHeads,
                          kTeHeadDim, kTeHeadDim, s);
    rope_rotate_half_bf16(kk.bf16(), cos.f32(), sin.f32(), N, kTeKvHeads,
                          kTeHeadDim, kTeHeadDim, s);
    flash_attn_bf16_gqa(q.bf16(), kk.bf16(), vv.bf16(), attn_wide.bf16(), N,
                        kTeHeads, kTeKvHeads, kTeHeadDim, true, s);
    gemm_bf16(rt, attn_wide.bf16(), w.o_proj.bf16(), nullptr, attn.bf16(), N, H,
              Qw);
    add_residual_bf16(hidden.bf16(), attn.bf16(), N * H, s);

    // MLP
    rms_norm_bf16(hidden.bf16(), w.post_norm.bf16(), normed.bf16(), N, H,
                  kTeEps, s);
    gemm_bf16(rt, normed.bf16(), w.gate.bf16(), nullptr, gate.bf16(), N,
              kTeInter, H);
    gemm_bf16(rt, normed.bf16(), w.up.bf16(), nullptr, up.bf16(), N, kTeInter,
              H);
    silu_mul_bf16(ff.bf16(), gate.bf16(), up.bf16(), N * kTeInter, s);
    gemm_bf16(rt, ff.bf16(), w.down.bf16(), nullptr, attn.bf16(), N, H,
              kTeInter);
    add_residual_bf16(hidden.bf16(), attn.bf16(), N * H, s);
  }
  H3_CUDA_CHECK(cudaMemcpy(out_hidden, hidden.bf16(),
                           (size_t)N * H * sizeof(Bf16),
                           cudaMemcpyDeviceToDevice));
  rt.sync();
}

}  // namespace umminfer::h3
