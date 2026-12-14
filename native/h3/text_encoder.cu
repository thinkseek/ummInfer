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

// ============================================================================
// Qwen3-VL vision tower + deepstack mergers
// ============================================================================
namespace {

__global__ void vis_layernorm_k(const Bf16* __restrict__ x,
                                const Bf16* __restrict__ w,
                                const Bf16* __restrict__ b,
                                Bf16* __restrict__ y, int rows, int dim,
                                float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const Bf16* xr = x + (size_t)row * dim;
  Bf16* yr = y + (size_t)row * dim;
  float sum = 0.0f, sq = 0.0f;
  for (int j = tid; j < dim; j += blockDim.x) {
    float v = __bfloat162float(xr[j]);
    sum += v;
    sq += v * v;
  }
  __shared__ float rs[256], rq[256];
  rs[tid] = sum;
  rq[tid] = sq;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) {
      rs[tid] += rs[tid + off];
      rq[tid] += rq[tid + off];
    }
    __syncthreads();
  }
  __shared__ float inv;
  if (tid == 0) {
    float mean = rs[0] / dim;
    inv = rsqrtf(rq[0] / dim - mean * mean + eps);
    rs[0] = mean;
  }
  __syncthreads();
  const float mean = rs[0];
  for (int j = tid; j < dim; j += blockDim.x) {
    float v = __bfloat162float(xr[j]);
    yr[j] = __float2bfloat16((v - mean) * inv * __bfloat162float(w[j]) +
                              __bfloat162float(b[j]));
  }
}

__global__ void vis_gelu_tanh_k(Bf16* x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    float v = __bfloat162float(x[i]);
    float g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                                        (v + 0.044715f * v * v * v)));
    x[i] = __float2bfloat16(g);
  }
}

__global__ void vis_gelu_exact_k(Bf16* x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865476f)));
  }
}

__global__ void vis_add_k(Bf16* y, const Bf16* r, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    y[i] = __float2bfloat16(__bfloat162float(y[i]) + __bfloat162float(r[i]));
}

// [N,3,16,72] qkv -> compact q/k/v [N,16,72].
__global__ void vis_split_qkv_k(const Bf16* __restrict__ qkv,
                                Bf16* __restrict__ q, Bf16* __restrict__ k,
                                Bf16* __restrict__ v, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = N * kVisHeads * kVisHeadDim;
  if (i >= total) return;
  const int d = i % kVisHeadDim;
  const int h = (i / kVisHeadDim) % kVisHeads;
  const int n = i / (kVisHeads * kVisHeadDim);
  const size_t src = ((size_t)n * 3 * kVisHeads + 0) * kVisHeadDim +
                     (size_t)h * kVisHeadDim + d;
  // qkv layout per token: [3, heads, head_dim]
  const size_t base = (size_t)n * 3 * kVisHeads * kVisHeadDim +
                      (size_t)h * kVisHeadDim + d;
  q[i] = qkv[base + 0 * kVisHeads * kVisHeadDim];
  k[i] = qkv[base + 1 * kVisHeads * kVisHeadDim];
  v[i] = qkv[base + 2 * kVisHeads * kVisHeadDim];
  (void)src;
}

// Interpolate the 48x48 learned position table to gh x gw raster, then emit
// merge-permuted BF16 [N,1152] host data.
std::vector<uint16_t> build_vis_pos_host(const DeviceBuf& pos_embed_dev,
                                         int gh, int gw) {
  const int SIDE = 48, D = kVisHidden;
  std::vector<uint16_t> pe_bits(pos_embed_dev.numel);
  H3_CUDA_CHECK(cudaMemcpy(pe_bits.data(), pos_embed_dev.data,
                           pos_embed_dev.bytes(), cudaMemcpyDeviceToHost));
  std::vector<float> pe(pos_embed_dev.numel);
  for (size_t i = 0; i < pe.size(); ++i)
    pe[i] = bits_to_bf16_float(pe_bits[i]);
  auto linspace = [](int n, int end) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = static_cast<float>(i) * end / (n - 1);
    return v;
  };
  const std::vector<float> hi = linspace(gh, SIDE - 1);
  const std::vector<float> wi = linspace(gw, SIDE - 1);
  // Raster interpolated table R[gh*gw, D].
  std::vector<float> R(static_cast<size_t>(gh) * gw * D, 0.0f);
  for (int y = 0; y < gh; ++y) {
    int y0 = static_cast<int>(std::floor(hi[y]));
    int y1 = std::min(y0 + 1, SIDE - 1);
    float dy = hi[y] - y0;
    for (int x = 0; x < gw; ++x) {
      int x0 = static_cast<int>(std::floor(wi[x]));
      int x1 = std::min(x0 + 1, SIDE - 1);
      float dx = wi[x] - x0;
      const float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx;
      const float w10 = dy * (1 - dx), w11 = dy * dx;
      const float* p00 = pe.data() + (y0 * SIDE + x0) * D;
      const float* p01 = pe.data() + (y0 * SIDE + x1) * D;
      const float* p10 = pe.data() + (y1 * SIDE + x0) * D;
      const float* p11 = pe.data() + (y1 * SIDE + x1) * D;
      float* out = R.data() + (static_cast<size_t>(y) * gw + x) * D;
      for (int d = 0; d < D; ++d)
        out[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
    }
  }
  // Merge permutation -> patch row order.
  std::vector<uint16_t> out(static_cast<size_t>(gh) * gw * D);
  int row = 0;
  for (int bh = 0; bh < gh / 2; ++bh)
    for (int bw = 0; bw < gw / 2; ++bw)
      for (int ih = 0; ih < 2; ++ih)
        for (int iw = 0; iw < 2; ++iw) {
          const int y = bh * 2 + ih, x = bw * 2 + iw;
          const float* src = R.data() + (static_cast<size_t>(y) * gw + x) * D;
          for (int d = 0; d < D; ++d)
            out[static_cast<size_t>(row) * D + d] = bf16_to_bits(src[d]);
          ++row;
        }
  return out;
}

DeviceBuf run_vis_merger(H3Runtime& rt, const VisMergerW& mw,
                         const Bf16* x, int N) {
  cudaStream_t s = rt.stream;
  const int M = N / 4;
  DeviceBuf fc1({M, 4608}, DType::kBF16);
  if (mw.norm_dim == kVisHidden) {
    // Main merger: LayerNorm(1152) over all N patch rows, then group 4 rows
    // into one 4608 vector (logical view, no copy).
    DeviceBuf normed({N, kVisHidden}, DType::kBF16);
    vis_layernorm_k<<<N, 256, 0, s>>>(x, mw.norm_w.bf16(), mw.norm_b.bf16(),
                                     normed.bf16(), N, kVisHidden, 1e-6f);
    gemm_bf16(rt, normed.bf16(), mw.fc1_w.bf16(), mw.fc1_b.bf16(),
              fc1.bf16(), M, 4608, 4 * kVisHidden);
  } else {
    // Deepstack merger: post-shuffle LayerNorm(4608) on the grouped rows.
    DeviceBuf normed({M, 4608}, DType::kBF16);
    vis_layernorm_k<<<M, 256, 0, s>>>(x, mw.norm_w.bf16(), mw.norm_b.bf16(),
                                     normed.bf16(), M, 4608, 1e-6f);
    gemm_bf16(rt, normed.bf16(), mw.fc1_w.bf16(), mw.fc1_b.bf16(),
              fc1.bf16(), M, 4608, 4608);
  }
  vis_gelu_exact_k<<<(M * 4608 + 255) / 256, 256, 0, s>>>(fc1.bf16(),
                                                           M * 4608);
  DeviceBuf out({M, kVisOut}, DType::kBF16);
  gemm_bf16(rt, fc1.bf16(), mw.fc2_w.bf16(), mw.fc2_b.bf16(),
            out.bf16(), M, kVisOut, 4608);
  return out;
}

}  // namespace

std::unique_ptr<H3VisionEncoder> load_vision_encoder(WeightStore& ws) {
  auto m = std::make_unique<H3VisionEncoder>();
  m->patch_w = ws.load_bf16("model.visual.patch_embed.proj.weight");
  m->patch_b = ws.load_bf16("model.visual.patch_embed.proj.bias");
  m->pos_embed = ws.load_bf16("model.visual.pos_embed.weight");
  m->blocks.resize(kVisDepth);
  for (int i = 0; i < kVisDepth; ++i) {
    const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
    VisBlockW& b = m->blocks[i];
    b.norm1_w = ws.load_bf16(p + "norm1.weight");
    b.norm1_b = ws.load_bf16(p + "norm1.bias");
    b.norm2_w = ws.load_bf16(p + "norm2.weight");
    b.norm2_b = ws.load_bf16(p + "norm2.bias");
    b.qkv_w = ws.load_bf16(p + "attn.qkv.weight");
    b.qkv_b = ws.load_bf16(p + "attn.qkv.bias");
    b.proj_w = ws.load_bf16(p + "attn.proj.weight");
    b.proj_b = ws.load_bf16(p + "attn.proj.bias");
    b.fc1_w = ws.load_bf16(p + "mlp.linear_fc1.weight");
    b.fc1_b = ws.load_bf16(p + "mlp.linear_fc1.bias");
    b.fc2_w = ws.load_bf16(p + "mlp.linear_fc2.weight");
    b.fc2_b = ws.load_bf16(p + "mlp.linear_fc2.bias");
  }
  auto load_merger = [&](const std::string& p, int norm_dim) {
    VisMergerW mw;
    mw.norm_dim = norm_dim;
    mw.norm_w = ws.load_bf16(p + "norm.weight");
    mw.norm_b = ws.load_bf16(p + "norm.bias");
    mw.fc1_w = ws.load_bf16(p + "linear_fc1.weight");
    mw.fc1_b = ws.load_bf16(p + "linear_fc1.bias");
    mw.fc2_w = ws.load_bf16(p + "linear_fc2.weight");
    mw.fc2_b = ws.load_bf16(p + "linear_fc2.bias");
    return mw;
  };
  m->merger = load_merger("model.visual.merger.", kVisHidden);
  m->deep.resize(3);
  for (int j = 0; j < 3; ++j)
    m->deep[j] = load_merger(
        "model.visual.deepstack_merger_list." + std::to_string(j) + ".",
        4 * kVisHidden);
  return m;
}

VisOutputs vision_encode(H3Runtime& rt, const H3VisionEncoder& m,
                         const Bf16* pixel_values, int N, int gh, int gw) {
  cudaStream_t s = rt.stream;
  VisOutputs out;
  DeviceBuf emb({N, kVisHidden}, DType::kBF16);
  // Patch embedding: pixel rows are already [1536] patches; weight is
  // [1152,1536] (the Conv3d kernel flattened).
  gemm_bf16(rt, pixel_values, m.patch_w.bf16(), m.patch_b.bf16(),
            emb.bf16(), N, kVisHidden, kVisPatchDim);
  // Interpolated + merge-permuted position embedding.
  std::vector<uint16_t> pos_host = build_vis_pos_host(m.pos_embed, gh, gw);
  DeviceBuf pos_d({N, kVisHidden}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpyAsync(pos_d.data, pos_host.data(),
                                pos_host.size() * 2,
                                cudaMemcpyHostToDevice, s));
  vis_add_k<<<(N * kVisHidden + 255) / 256, 256, 0, s>>>(
      emb.bf16(), pos_d.bf16(), N * kVisHidden);

  // Vision rotary table.
  // Build both cos and sin via a small helper that returns interleaved pair.
  std::vector<float> cos_v(N * 72), sin_v(N * 72);
  {
    const int max_hw = std::max(gh, gw);
    std::vector<float> inv(18);
    for (int i = 0; i < 18; ++i)
      inv[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 36.0f);
    std::vector<float> freq(max_hw * 18);
    for (int p = 0; p < max_hw; ++p)
      for (int i = 0; i < 18; ++i) freq[p * 18 + i] = p * inv[i];
    int row = 0;
    for (int bh = 0; bh < gh / 2; ++bh)
      for (int bw = 0; bw < gw / 2; ++bw)
        for (int ih = 0; ih < 2; ++ih)
          for (int iw = 0; iw < 2; ++iw) {
            const int py = bh * 2 + ih, px = bw * 2 + iw;
            for (int i = 0; i < 18; ++i) {
              const float a = freq[py * 18 + i], b = freq[px * 18 + i];
              cos_v[row * 72 + i] = std::cos(a);
              sin_v[row * 72 + i] = std::sin(a);
              cos_v[row * 72 + 18 + i] = std::cos(b);
              sin_v[row * 72 + 18 + i] = std::sin(b);
              cos_v[row * 72 + 36 + i] = cos_v[row * 72 + i];
              sin_v[row * 72 + 36 + i] = sin_v[row * 72 + i];
              cos_v[row * 72 + 54 + i] = cos_v[row * 72 + 18 + i];
              sin_v[row * 72 + 54 + i] = sin_v[row * 72 + 18 + i];
            }
            ++row;
          }
  }
  DeviceBuf cos_d({N, 72}, DType::kF32), sin_d({N, 72}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpyAsync(cos_d.data, cos_v.data(), cos_v.size() * 4,
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(sin_d.data, sin_v.data(), sin_v.size() * 4,
                                cudaMemcpyHostToDevice, s));

  DeviceBuf qkv({N, 3 * kVisHidden}, DType::kBF16);
  DeviceBuf q({N, kVisHeads * kVisHeadDim}, DType::kBF16);
  DeviceBuf kq({N, kVisHeads * kVisHeadDim}, DType::kBF16);
  DeviceBuf vv({N, kVisHeads * kVisHeadDim}, DType::kBF16);
  DeviceBuf attn_out({N, kVisHidden}, DType::kBF16);
  DeviceBuf scores({static_cast<int64_t>((size_t)kVisHeads * N * N)},
                  DType::kF32);
  DeviceBuf probs({static_cast<int64_t>((size_t)kVisHeads * N * N)},
                 DType::kBF16);
  DeviceBuf normed({N, kVisHidden}, DType::kBF16);
  DeviceBuf fc1({N, kVisInter}, DType::kBF16);
  DeviceBuf fc2({N, kVisHidden}, DType::kBF16);

  int deep_idx = 0;
  for (int li = 0; li < kVisDepth; ++li) {
    const VisBlockW& b = m.blocks[li];
    vis_layernorm_k<<<N, 256, 0, s>>>(emb.bf16(), b.norm1_w.bf16(),
                                      b.norm1_b.bf16(), normed.bf16(), N,
                                      kVisHidden, 1e-6f);
    gemm_bf16(rt, normed.bf16(), b.qkv_w.bf16(), b.qkv_b.bf16(),
              qkv.bf16(), N, 3 * kVisHidden, kVisHidden);
    vis_split_qkv_k<<<(N * kVisHeads * kVisHeadDim + 255) / 256, 256, 0, s>>>(
        qkv.bf16(), q.bf16(), kq.bf16(), vv.bf16(), N);
    rope_rotate_half_bf16(q.bf16(), cos_d.f32(), sin_d.f32(), N, kVisHeads,
                          kVisHeadDim, kVisHeadDim, s);
    rope_rotate_half_bf16(kq.bf16(), cos_d.f32(), sin_d.f32(), N, kVisHeads,
                          kVisHeadDim, kVisHeadDim, s);
    mha_attn_bf16(rt, q.bf16(), kq.bf16(), vv.bf16(), attn_out.bf16(),
                  scores.f32(), probs.bf16(), N, kVisHeads, kVisHeadDim,
                  /*causal=*/false);
    gemm_bf16(rt, attn_out.bf16(), b.proj_w.bf16(), b.proj_b.bf16(),
              fc2.bf16(), N, kVisHidden, kVisHidden);
    vis_add_k<<<(N * kVisHidden + 255) / 256, 256, 0, s>>>(
        emb.bf16(), fc2.bf16(), N * kVisHidden);

    vis_layernorm_k<<<N, 256, 0, s>>>(emb.bf16(), b.norm2_w.bf16(),
                                      b.norm2_b.bf16(), normed.bf16(), N,
                                      kVisHidden, 1e-6f);
    gemm_bf16(rt, normed.bf16(), b.fc1_w.bf16(), b.fc1_b.bf16(),
              fc1.bf16(), N, kVisInter, kVisHidden);
    vis_gelu_tanh_k<<<(N * kVisInter + 255) / 256, 256, 0, s>>>(
        fc1.bf16(), N * kVisInter);
    gemm_bf16(rt, fc1.bf16(), b.fc2_w.bf16(), b.fc2_b.bf16(),
              fc2.bf16(), N, kVisHidden, kVisInter);
    vis_add_k<<<(N * kVisHidden + 255) / 256, 256, 0, s>>>(
        emb.bf16(), fc2.bf16(), N * kVisHidden);

    if (li == 8 || li == 16 || li == 24)
      out.deep.push_back(run_vis_merger(rt, m.deep[deep_idx++],
                                        emb.bf16(), N));
  }
  out.merged = run_vis_merger(rt, m.merger, emb.bf16(), N);
  rt.sync();
  return out;
}

// ---- Edit presentation LLM encode: interleaved MRoPE + DeepStack ----------

// Build Qwen3-VL interleaved mrope cos/sin [S,128] from per-row (t,h,w) ids.
void build_qwen_mrope_tables(const std::vector<int64_t>& pos3, int S,
                             float theta, std::vector<float>* cos_out,
                             std::vector<float>* sin_out) {
  const int HD = kTeHeadDim, F = HD / 2;
  std::vector<float> inv(F);
  for (int i = 0; i < F; ++i)
    inv[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / HD);
  std::vector<float> fr(3 * S * F);
  for (int a = 0; a < 3; ++a)
    for (int s = 0; s < S; ++s) {
      const float p = static_cast<float>(pos3[static_cast<size_t>(a) * S + s]);
      for (int i = 0; i < F; ++i)
        fr[(static_cast<size_t>(a) * S + s) * F + i] = p * inv[i];
    }
  const int section[3] = {24, 20, 20};
  std::vector<float> mixed(S * F);
  for (int s = 0; s < S; ++s)
    for (int i = 0; i < F; ++i) mixed[s * F + i] = fr[s * F + i];
  for (int dim = 1; dim <= 2; ++dim) {
    // Interleaved MRoPE: H (dim=1) takes indices 1 mod 3, W (dim=2) 2 mod 3.
    const int length = section[dim] * 3;
    for (int i = dim; i < length; i += 3)
      for (int s = 0; s < S; ++s)
        mixed[s * F + i] = fr[(dim * S + s) * F + i];
  }
  cos_out->assign(S * HD, 0.0f);
  sin_out->assign(S * HD, 0.0f);
  for (int s = 0; s < S; ++s)
    for (int i = 0; i < F; ++i) {
      const float f = mixed[s * F + i];
      (*cos_out)[s * HD + i] = (*cos_out)[s * HD + F + i] = std::cos(f);
      (*sin_out)[s * HD + i] = (*sin_out)[s * HD + F + i] = std::sin(f);
    }
}

__global__ void vis_scatter_embed_k(Bf16* hidden, const Bf16* vis,
                                    const int* vis_pos, int num_vis, int H) {
  const int v = blockIdx.y;
  if (v >= num_vis) return;
  const int pos = vis_pos[v];
  const Bf16* frow = vis + (size_t)v * H;
  Bf16* hrow = hidden + (size_t)pos * H;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < H;
       j += gridDim.x * blockDim.x)
    hrow[j] = frow[j];
}

__global__ void deepstack_add_k(Bf16* hidden, const Bf16* feat,
                                const int* vis_pos, int num_vis, int H) {
  const int v = blockIdx.y;
  if (v >= num_vis) return;
  const int pos = vis_pos[v];
  Bf16* hrow = hidden + (size_t)pos * H;
  const Bf16* frow = feat + (size_t)v * H;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < H;
       j += gridDim.x * blockDim.x)
    hrow[j] = __float2bfloat16(__bfloat162float(hrow[j]) +
                               __bfloat162float(frow[j]));
}

void text_encode_edit(H3Runtime& rt, const H3TextEncoder& m,
                      const std::vector<int>& token_ids,
                      const std::vector<int64_t>& pos3,
                      const Bf16* vis_merged, const Bf16* const* deep_feat,
                      const int* vis_pos, int num_vis, Bf16* out_hidden) {
  cudaStream_t s = rt.stream;
  const int N = static_cast<int>(token_ids.size());
  const int H = kTeHidden, Qw = kTeHeads * kTeHeadDim;

  DeviceBuf ids({N}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(ids.data, token_ids.data(), N * sizeof(int),
                           cudaMemcpyHostToDevice));
  DeviceBuf hidden({N, H}, DType::kBF16);
  gather_embed_bf16(hidden.bf16(), m.embed.bf16(),
                    static_cast<const int*>(ids.data), N, H, s);
  // Scatter merged vision embeddings at image-pad positions.
  DeviceBuf vis_pos_d;
  if (num_vis > 0 && vis_merged) {
    vis_pos_d = DeviceBuf({num_vis}, DType::kI32);
    H3_CUDA_CHECK(cudaMemcpyAsync(vis_pos_d.data, vis_pos,
                                  num_vis * sizeof(int),
                                  cudaMemcpyHostToDevice, s));
    dim3 grid((H + 255) / 256, num_vis);
    vis_scatter_embed_k<<<grid, 256, 0, s>>>(
        hidden.bf16(), vis_merged, vis_pos_d.i32(), num_vis, H);
  }

  std::vector<float> cos_h, sin_h;
  build_qwen_mrope_tables(pos3, N, 5000000.0f, &cos_h, &sin_h);
  DeviceBuf cos({N, kTeHeadDim}, DType::kF32);
  DeviceBuf sin({N, kTeHeadDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos.data, cos_h.data(), cos_h.size() * 4,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin.data, sin_h.data(), sin_h.size() * 4,
                           cudaMemcpyHostToDevice));

  DeviceBuf normed({N, H}, DType::kBF16);
  DeviceBuf q({N, Qw}, DType::kBF16);
  DeviceBuf kk({N, kTeKvHeads * kTeHeadDim}, DType::kBF16);
  DeviceBuf vv({N, kTeKvHeads * kTeHeadDim}, DType::kBF16);
  DeviceBuf attn_wide({N, Qw}, DType::kBF16);
  DeviceBuf attn({N, H}, DType::kBF16);
  DeviceBuf gate({N, kTeInter}, DType::kBF16);
  DeviceBuf up({N, kTeInter}, DType::kBF16);
  DeviceBuf ff({N, kTeInter}, DType::kBF16);

  for (int li = 0; li < kTeLayersUsed; ++li) {
    const TeLayerW& w = m.layers[li];
    rms_norm_bf16(hidden.bf16(), w.input_norm.bf16(), normed.bf16(), N, H,
                  kTeEps, s);
    gemm_bf16(rt, normed.bf16(), w.q_proj.bf16(), nullptr, q.bf16(), N, Qw, H);
    gemm_bf16(rt, normed.bf16(), w.k_proj.bf16(), nullptr, kk.bf16(), N,
              kTeKvHeads * kTeHeadDim, H);
    gemm_bf16(rt, normed.bf16(), w.v_proj.bf16(), nullptr, vv.bf16(), N,
              kTeKvHeads * kTeHeadDim, H);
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

    // DeepStack injection after LLM layers 0,1,2.
    if (li < 3 && deep_feat[li] && vis_pos && num_vis > 0) {
      dim3 grid((H + 255) / 256, num_vis);
      deepstack_add_k<<<grid, 256, 0, s>>>(hidden.bf16(), deep_feat[li],
                                           vis_pos_d.i32(), num_vis, H);
    }
  }
  H3_CUDA_CHECK(cudaMemcpy(out_hidden, hidden.bf16(),
                           (size_t)N * H * sizeof(Bf16),
                           cudaMemcpyDeviceToDevice));
  rt.sync();
}

}  // namespace umminfer::h3
