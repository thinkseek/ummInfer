// SPDX-License-Identifier: Apache-2.0
#include "dit.hpp"

#include "embeddings.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "scheduler.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace umminfer::h3 {
namespace {

constexpr int kMhaBmmMaxSeq = 2048;

__global__ void scatter2_k(Bf16* packed, const Bf16* text, const Bf16* image,
                           int num_txt, int num_img, int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (num_txt + num_img) * dim) return;
  int row = idx / dim, j = idx % dim;
  packed[idx] = row < num_txt ? text[row * dim + j]
                              : image[(row - num_txt) * dim + j];
}

// Plain pre-norm refiner block over text rows only; no RoPE, no AdaLN.
void refiner_block(H3Runtime& rt, const DitBlockW& b, Bf16* x, int n,
                   Bf16* normed, Bf16* q, Bf16* k, Bf16* v, Bf16* attn_wide,
                   Bf16* attn, Bf16* fused, Bf16* ff) {
  const int H = kDitHidden;
  rms_norm_f32mul_bf16(x, b.norm1.bf16(), normed, n, H, kDitEps, rt.stream);
  gemm_bf16(rt, normed, b.to_q.bf16(), nullptr, q, n, kDitInner, H);
  gemm_bf16(rt, normed, b.to_k.bf16(), nullptr, k, n, kDitInner, H);
  gemm_bf16(rt, normed, b.to_v.bf16(), nullptr, v, n, kDitInner, H);
  rms_norm_f32mul_bf16(q, b.norm_q.bf16(), q, n * kDitHeads, kDitHeadDim,
                       kDitEps, rt.stream);
  rms_norm_f32mul_bf16(k, b.norm_k.bf16(), k, n * kDitHeads, kDitHeadDim,
                       kDitEps, rt.stream);
  flash_attn_bf16(q, k, v, attn_wide, n, kDitHeads, kDitHeadDim, false,
                  rt.stream);
  gemm_bf16(rt, attn_wide, b.to_out.bf16(), nullptr, attn, n, H, kDitInner);
  add_residual_bf16(x, attn, n * H, rt.stream);

  rms_norm_f32mul_bf16(x, b.norm2.bf16(), normed, n, H, kDitEps, rt.stream);
  gemm_bf16(rt, normed, b.ff_proj.bf16(), nullptr, fused, n, kDitFfnFused, H);
  swiglu_fused_bf16(ff, fused, n, kDitFfn, rt.stream);
  gemm_bf16(rt, ff, b.ff_down.bf16(), nullptr, attn, n, H, kDitFfn);
  add_residual_bf16(x, attn, n * H, rt.stream);
}

// Runs the 50-block DiT stack + norm_out + image row F32 cast. All pointers
// are fixed device buffers, so this entire function is CUDA-Graph-capturable.
void run_dit_body(H3Runtime& rt, const H3DiT& m, DitWorkspace& w, int Nt,
                  int Ni, const float* cos, const float* sin, const int* tags) {
  cudaStream_t s = rt.stream;
  const int H = kDitHidden;
  const int S = Nt + Ni;
  const int S_pad = (S + 15) & ~15;

  compute_max_tag_i32(tags, S, w.max_tag.i32(), s);

  for (int li = 0; li < kDitBlocks; ++li) {
    const DitBlockW& b = m.blocks[li];
    // AdaLN projection -> [active_modalities, 6H]; temb is [1, 2688].
    if (m.fp8) {
      adaln_gemv_fp8_w8a16_bias(b.adaln_fp8_row.w.fp8(),
                                b.adaln_fp8_row.scales.f32(), b.adaln_b.bf16(),
                                w.temb_bf16.bf16(), w.max_tag.i32(),
                                w.adaln.bf16(), 6 * H, kDitTimeDim, rt.sm_count,
                                s);
    } else {
      gemm_bf16(rt, w.temb_bf16.bf16(), b.adaln_w.bf16(), b.adaln_b.bf16(),
                w.adaln.bf16(), 1, w.active_modalities * 6 * H, kDitTimeDim);
    }
    const Bf16* adaln_t = w.adaln.bf16();

    // Attention branch: fused RMSNorm + AdaLN (+ 1-pass zero-barrier blk128 FP8)
    if (m.fp8) {
      rms_norm_adaln_to_fp8_blk128(w.packed.bf16(), b.norm1.bf16(), adaln_t,
                                   tags, w.act_fp8.fp8(),
                                   w.act_scales_blk.f32(), S, S_pad, H, 0, 1,
                                   kDitEps, s);
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.qkv_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.qkv_fp8_blk.scales.f32(),
                      w.qkv_fused.bf16(), S_pad, 3 * kDitInner, H);
      split_qkv_norm_rope_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                               w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                               cos, sin, S, kDitHeads, 96, kDitEps, s);
    } else {
      rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm1.bf16(), adaln_t, tags,
                                w.normed.bf16(), S, H, 0, 1, kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr,
                w.qkv_fused.bf16(), S, 3 * kDitInner, H);
      split_qkv_norm_rope_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                               w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                               cos, sin, S, kDitHeads, 96, kDitEps, s);
    }

    // Hopper SM90a WGMMA FlashAttention-3 (zero materialized SxS score buffers!)
    flash_attn_mma_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                        w.attn_wide.bf16(), 1, S, kDitHeads, kDitHeadDim, false,
                        s);

    if (m.fp8) {
      quantize_fp8_blk128_bf16(w.attn_wide.bf16(), w.act_fp8.fp8(),
                               w.act_scales_blk.f32(), S, S_pad, kDitInner, s);
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.to_out_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.to_out_fp8_blk.scales.f32(),
                      w.attn.bf16(), S_pad, H, kDitInner);
      // Fused Attention gated residual + FFN RMSNorm + AdaLN + 1x128 FP8 quant!
      gated_residual_rms_norm_adaln_to_fp8_blk128(
          w.packed.bf16(), w.attn.bf16(), b.norm2.bf16(), adaln_t, tags,
          w.act_fp8.fp8(), w.act_scales_blk.f32(), S, S_pad, H, 2, 3, 4,
          kDitEps, s);
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.ff_proj_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.ff_proj_fp8_blk.scales.f32(),
                      w.fused.bf16(), S_pad, kDitFfnFused, H);
    } else {
      gemm_bf16(rt, w.attn_wide.bf16(), b.to_out.bf16(), nullptr, w.attn.bf16(),
                S, H, kDitInner);
      // Fused Attention gated residual + FFN RMSNorm + AdaLN!
      gated_residual_rms_norm_adaln_bf16(w.packed.bf16(), w.attn.bf16(),
                                         b.norm2.bf16(), adaln_t, tags,
                                         w.normed.bf16(), S, H, 2, 3, 4,
                                         kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kDitFfnFused, H);
    }

    if (m.fp8) {
      // Fused SwiGLU + 1x128 blockwise FP8 quant -> Hopper BLK128x128 FP8 GEMM!
      swiglu_fused_to_fp8_blk128(w.fused.bf16(), w.act_fp8.fp8(),
                                 w.act_scales_blk.f32(), S, S_pad, kDitFfn, s);
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.ff_down_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.ff_down_fp8_blk.scales.f32(),
                      w.attn.bf16(), S_pad, H, kDitFfn);
    } else {
      swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kDitFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn.bf16(), S, H,
                kDitFfn);
    }
    gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, tags, S, H, 5,
                         s);
  }

  // ---- norm_out + image row F32 cast for PDD head ------------------------
  rms_norm_f32mul_bf16(w.packed.bf16(), m.norm_out_norm.bf16(), w.normed.bf16(),
                       S, H, kDitEps, s);
  gemm_bf16(rt, w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
            m.norm_out_lin_b.bf16(), w.out_mod.bf16(), 1, 2 * H, kDitTimeDim);
  norm_out_modulate_bf16(w.packed.bf16(), w.normed.bf16(), w.out_mod.bf16(), S,
                         H, s);
  bf16_to_f32(w.packed.bf16() + static_cast<size_t>(Nt) * H,
              w.packed_f32.f32(), Ni * H, s);
}

}  // namespace

DitWorkspace::~DitWorkspace() { reset_graph(); }

void DitWorkspace::reset_graph() {
  if (body_graph) {
    if (device >= 0) cudaSetDevice(device);
    cudaGraphExecDestroy(body_graph);
    body_graph = nullptr;
  }
  warmed = false;
  graph_model = nullptr;
  graph_cos = nullptr;
  graph_sin = nullptr;
  graph_tags = nullptr;
  checked_tags = nullptr;
}

void DitWorkspace::ensure(int dev, int num_txt, int num_img, bool fp8_mode) {
  const int S = num_txt + num_img;
  const int S_pad = (S + 15) & ~15;
  const bool want_bmm = (S <= kMhaBmmMaxSeq);
  if (device == dev && cap_txt == num_txt && cap_img == num_img &&
      cap_seq_pad == S_pad && use_mha_bmm == want_bmm && fp8 == fp8_mode) {
    return;
  }
  reset_graph();
  H3_CUDA_CHECK(cudaSetDevice(dev));
  device = dev;
  cap_txt = num_txt;
  cap_img = num_img;
  cap_seq_pad = S_pad;
  use_mha_bmm = want_bmm;
  fp8 = fp8_mode;

  const int H = kDitHidden;
  img_emb_f32 = DeviceBuf({num_img, H}, DType::kF32);
  img_emb = DeviceBuf({num_img, H}, DType::kBF16);
  txt_emb = DeviceBuf({num_txt, H}, DType::kBF16);

  r_normed = DeviceBuf({num_txt, H}, DType::kBF16);
  r_q = DeviceBuf({num_txt, kDitInner}, DType::kBF16);
  r_k = DeviceBuf({num_txt, kDitInner}, DType::kBF16);
  r_v = DeviceBuf({num_txt, kDitInner}, DType::kBF16);
  r_wide = DeviceBuf({num_txt, kDitInner}, DType::kBF16);
  r_attn = DeviceBuf({num_txt, H}, DType::kBF16);
  r_fused = DeviceBuf({num_txt, kDitFfnFused}, DType::kBF16);
  r_ff = DeviceBuf({num_txt, kDitFfn}, DType::kBF16);

  packed = DeviceBuf({S, H}, DType::kBF16);
  temb_silu = DeviceBuf({1, kDitTimeDim}, DType::kF32);
  temb_bf16 = DeviceBuf({1, kDitTimeDim}, DType::kBF16);
  max_tag = DeviceBuf({1}, DType::kI32);

  normed = DeviceBuf({S_pad, H}, DType::kBF16);
  q = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  kk = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  vv = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn_wide = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn = DeviceBuf({S_pad, H}, DType::kBF16);
  fused = DeviceBuf({S_pad, kDitFfnFused}, DType::kBF16);
  ff = DeviceBuf({S_pad, kDitFfn}, DType::kBF16);
  adaln = DeviceBuf({1, 6 * H * kDitModality}, DType::kBF16);
  out_mod = DeviceBuf({1, 2 * H}, DType::kBF16);
  packed_f32 = DeviceBuf({num_img, H}, DType::kF32);

  qkv_fused = DeviceBuf({S_pad, 3 * kDitInner}, DType::kBF16);

  // Hopper SM90a WGMMA FA3 needs zero materialized [H, S, S] attention buffers!
  attn_scores_f32 = DeviceBuf();
  attn_probs_bf16 = DeviceBuf();

  if (fp8_mode) {
    const int max_in_cols = std::max({H, kDitInner, kDitFfn});
    act_fp8 = DeviceBuf({S_pad, max_in_cols}, DType::kFP8);
    act_scales_blk = DeviceBuf({kDitFfn / 128, S_pad}, DType::kF32);
  } else {
    act_fp8 = DeviceBuf();
    act_scales_blk = DeviceBuf();
  }
}

std::unique_ptr<H3DiT> load_dit(WeightStore& ws, bool fp8) {
  auto m = std::make_unique<H3DiT>();
  m->fp8 = fp8;
  // F32 globals.
  m->proj_in_w = ws.load_f32("proj_in.weight");
  m->proj_in_b = ws.load_f32("proj_in.bias");
  m->time_l1_w = ws.load_f32("time_embedder.linear_1.weight");
  m->time_l1_b = ws.load_f32("time_embedder.linear_1.bias");
  m->time_l2_w = ws.load_f32("time_embedder.linear_2.weight");
  m->time_l2_b = ws.load_f32("time_embedder.linear_2.bias");
  for (int i = 0; i < kNumPddHeads; ++i) {
    m->pdd_w.push_back(
        ws.load_f32("pdd_proj_out." + std::to_string(i) + ".weight"));
    m->pdd_b.push_back(
        ws.load_f32("pdd_proj_out." + std::to_string(i) + ".bias"));
  }
  // BF16 globals.
  m->ctx_w = ws.load_bf16("context_embedder.weight");
  m->ctx_b = ws.load_bf16("context_embedder.bias");
  m->norm_out_norm = ws.load_bf16("norm_out.norm.weight");
  m->norm_out_lin_w = ws.load_bf16("norm_out.linear.weight");
  m->norm_out_lin_b = ws.load_bf16("norm_out.linear.bias");
  m->refiner_final_norm = ws.load_bf16("token_refiner.final_norm.weight");

  auto load_block = [&](const std::string& p, bool quantize_fp8,
                        bool fuse_qkv_bf16) {
    DitBlockW b;
    b.norm1 = ws.load_bf16(p + "norm1.weight");
    b.norm2 = ws.load_bf16(p + "norm2.weight");
    b.norm_q = ws.load_bf16(p + "attn.norm_q.weight");
    b.norm_k = ws.load_bf16(p + "attn.norm_k.weight");
    if (quantize_fp8) {
      b.qkv_fp8_blk = ws.load_fp8_blk128_qkv(
          p + "attn.to_q.weight", p + "attn.to_k.weight",
          p + "attn.to_v.weight");
      b.to_out_fp8_blk = ws.load_fp8_blk128(p + "attn.to_out.0.weight");
      b.ff_proj_fp8_blk = ws.load_fp8_blk128(p + "ff.net.0.proj.weight");
      b.ff_down_fp8_blk = ws.load_fp8_blk128(p + "ff.net.2.weight");
    } else {
      if (fuse_qkv_bf16) {
        DeviceBuf wq = ws.load_bf16(p + "attn.to_q.weight");
        DeviceBuf wk = ws.load_bf16(p + "attn.to_k.weight");
        DeviceBuf wv = ws.load_bf16(p + "attn.to_v.weight");
        b.qkv_w = DeviceBuf({3 * kDitInner, kDitHidden}, DType::kBF16);
        const size_t slice_bytes =
            static_cast<size_t>(kDitInner) * kDitHidden * sizeof(Bf16);
        H3_CUDA_CHECK(cudaMemcpy(b.qkv_w.bf16(), wq.bf16(), slice_bytes,
                                 cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(b.qkv_w.bf16() + static_cast<size_t>(kDitInner) * kDitHidden,
                                 wk.bf16(), slice_bytes,
                                 cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(b.qkv_w.bf16() + static_cast<size_t>(2 * kDitInner) * kDitHidden,
                                 wv.bf16(), slice_bytes,
                                 cudaMemcpyDeviceToDevice));
      } else {
        b.to_q = ws.load_bf16(p + "attn.to_q.weight");
        b.to_k = ws.load_bf16(p + "attn.to_k.weight");
        b.to_v = ws.load_bf16(p + "attn.to_v.weight");
      }
      b.to_out = ws.load_bf16(p + "attn.to_out.0.weight");
      b.ff_proj = ws.load_bf16(p + "ff.net.0.proj.weight");
      b.ff_down = ws.load_bf16(p + "ff.net.2.weight");
    }
    return b;
  };

  for (int i = 0; i < kDitRefinerBlocks; ++i) {
    DitBlockW b = load_block(
        "token_refiner.refiner_blocks." + std::to_string(i) + ".", false,
        false);
    m->refiner.push_back(std::move(b));
  }
  for (int i = 0; i < kDitBlocks; ++i) {
    DitBlockW b =
        load_block("transformer_blocks." + std::to_string(i) + ".", fp8, !fp8);
    const std::string adaln_p =
        "transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.";
    if (fp8) {
      b.adaln_fp8_row = ws.load_fp8_rowwise(adaln_p + "weight");
    } else {
      b.adaln_w = ws.load_bf16(adaln_p + "weight");
    }
    b.adaln_b = ws.load_bf16(adaln_p + "bias");
    m->blocks.push_back(std::move(b));
  }
  return m;
}

void dit_forward(H3Runtime& rt, const H3DiT& m, const float* image_rows,
                 const Bf16* text_rows, int num_txt, int num_img,
                 const float* temb, const float* cos, const float* sin,
                 const int* tags, int pdd_step, float* velocity,
                 DitWorkspace* ws_ptr) {
  cudaStream_t s = rt.stream;
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  const int H = kDitHidden, S = num_txt + num_img, Ni = num_img, Nt = num_txt;

  DitWorkspace local_ws;
  DitWorkspace& w = ws_ptr ? *ws_ptr : local_ws;
  w.ensure(rt.device, Nt, Ni, m.fp8);

  // ---- project modalities ------------------------------------------------
  gemm_f32(rt, image_rows, m.proj_in_w.f32(), m.proj_in_b.f32(),
           w.img_emb_f32.f32(), Ni, H, kPatchDim);
  f32_to_bf16(w.img_emb_f32.f32(), w.img_emb.bf16(), Ni * H, s);

  gemm_bf16(rt, text_rows, m.ctx_w.bf16(), m.ctx_b.bf16(), w.txt_emb.bf16(), Nt,
            H, kDitTextDim);

  // ---- two refiner blocks over text only ---------------------------------
  for (const DitBlockW& b : m.refiner)
    refiner_block(rt, b, w.txt_emb.bf16(), Nt, w.r_normed.bf16(), w.r_q.bf16(),
                  w.r_k.bf16(), w.r_v.bf16(), w.r_wide.bf16(), w.r_attn.bf16(),
                  w.r_fused.bf16(), w.r_ff.bf16());
  rms_norm_f32mul_bf16(w.txt_emb.bf16(), m.refiner_final_norm.bf16(),
                       w.txt_emb.bf16(), Nt, H, kDitEps, s);

  // ---- pack + shared SiLU(temb) ------------------------------------------
  scatter2_k<<<(S * H + 255) / 256, 256, 0, s>>>(
      w.packed.bf16(), w.txt_emb.bf16(), w.img_emb.bf16(), Nt, Ni, H);
  H3_CUDA_CHECK(cudaMemcpyAsync(w.temb_silu.data, temb,
                                kDitTimeDim * sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
  silu_inplace_f32(w.temb_silu.f32(), kDitTimeDim, s);
  f32_to_bf16(w.temb_silu.f32(), w.temb_bf16.bf16(), kDitTimeDim, s);

  // Detect active modality count (2 for image+text, 3 if tag>=2) once per tags ptr.
  if (!m.fp8 && w.checked_tags != tags) {
    compute_max_tag_i32(tags, S, w.max_tag.i32(), s);
    int h_max_tag = 1;
    H3_CUDA_CHECK(cudaMemcpyAsync(&h_max_tag, w.max_tag.data, sizeof(int),
                                  cudaMemcpyDeviceToHost, s));
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    w.active_modalities = (h_max_tag >= 2) ? kDitModality : 2;
    w.checked_tags = tags;
  }

  // ---- 50-block DiT stack + norm_out (with CUDA Graph caching) -----------
  const bool can_graph = (ws_ptr != nullptr);
  if (can_graph && w.body_graph && w.graph_model == &m && w.graph_cos == cos &&
      w.graph_sin == sin && w.graph_tags == tags) {
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else if (can_graph && w.warmed) {
    // All cuBLASLt heuristics are cached from the warmup pass -> capture graph
    w.reset_graph();
    w.warmed = true;
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_dit_body(rt, m, w, Nt, Ni, cos, sin, tags);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_tags = tags;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else {
    run_dit_body(rt, m, w, Nt, Ni, cos, sin, tags);
    if (can_graph) w.warmed = true;
  }

  // ---- F32 PDD head over image rows only ---------------------------------
  gemm_f32(rt, w.packed_f32.f32(), m.pdd_w[pdd_step].f32(),
           m.pdd_b[pdd_step].f32(), velocity, Ni, kPatchDim, H);
}

}  // namespace umminfer::h3
