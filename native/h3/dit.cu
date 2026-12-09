// SPDX-License-Identifier: Apache-2.0
#include "dit.hpp"

#include "embeddings.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "scheduler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>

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

  const size_t adaln_stride = static_cast<size_t>(6) * H * kDitModality;
  for (int li = 0; li < kDitBlocks; ++li) {
    const DitBlockW& b = m.blocks[li];
    Bf16* adaln_cur = w.adaln.bf16() + (li & 1) * adaln_stride;
    const Bf16* adaln_prev = w.adaln.bf16() + ((li - 1) & 1) * adaln_stride;
    // AdaLN projection -> [active_modalities, 6H]; temb is [1, 2688].
    if (m.fp8) {
      adaln_gemv_fp8_w8a16_bias(b.adaln_fp8_row.w.fp8(),
                                b.adaln_fp8_row.scales.f32(), b.adaln_b.bf16(),
                                w.temb_bf16.bf16(), w.max_tag.i32(), adaln_cur,
                                6 * H, kDitTimeDim, rt.sm_count, s);
    } else {
      gemm_bf16(rt, w.temb_bf16.bf16(), b.adaln_w.bf16(), b.adaln_b.bf16(),
                adaln_cur, 1, w.active_modalities * 6 * H, kDitTimeDim);
    }
    const Bf16* adaln_t = adaln_cur;

    // Attention branch: fused (prev-layer FFN gated residual +) RMSNorm + AdaLN
    // (+ 1-pass zero-barrier blk128 FP8 quant).
    if (m.fp8) {
      if (li == 0) {
        rms_norm_adaln_to_fp8_blk128(w.packed.bf16(), b.norm1.bf16(), adaln_t,
                                     tags, w.act_fp8.fp8(),
                                     w.act_scales_blk.f32(), S, S_pad, H, 0, 1,
                                     kDitEps, s);
      } else {
        gated_residual_rms_norm_adaln_to_fp8_blk128(
            w.packed.bf16(), w.attn.bf16(), b.norm1.bf16(), adaln_t, tags,
            w.act_fp8.fp8(), w.act_scales_blk.f32(), S, S_pad, H, 5, 0, 1,
            kDitEps, s, adaln_prev);
      }
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.qkv_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.qkv_fp8_blk.scales.f32(),
                      w.qkv_fused.bf16(), S_pad, 3 * kDitInner, H);
      split_qkv_norm_rope_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                               w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                               cos, sin, S, kDitHeads, 96, kDitEps, s);
      // Hopper SM90a WGMMA FA3 with fused 1x128 FP8 BLK128 epilogue (zero BF16
      // attn_wide round-trip!).
      flash_attn_mma_bf16_to_fp8_blk128(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                                        w.act_fp8.fp8(), w.act_scales_blk.f32(),
                                        S, S_pad, kDitHeads, s);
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
      // Fused SwiGLU + 1x128 blockwise FP8 quant -> Hopper BLK128x128 FP8 GEMM!
      swiglu_fused_to_fp8_blk128(w.fused.bf16(), w.act_fp8.fp8(),
                                 w.act_scales_blk.f32(), S, S_pad, kDitFfn, s);
      gemm_fp8_blk128(rt, w.act_fp8.fp8(), b.ff_down_fp8_blk.w.fp8(),
                      w.act_scales_blk.f32(), b.ff_down_fp8_blk.scales.f32(),
                      w.attn.bf16(), S_pad, H, kDitFfn);
      if (li == kDitBlocks - 1) {
        gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, tags, S,
                             H, 5, s);
      }
    } else {
      rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm1.bf16(), adaln_t, tags,
                                w.normed.bf16(), S, H, 0, 1, kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr,
                w.qkv_fused.bf16(), S, 3 * kDitInner, H);
      split_qkv_norm_rope_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                               w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                               cos, sin, S, kDitHeads, 96, kDitEps, s);
      flash_attn_mma_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                          w.attn_wide.bf16(), 1, S, kDitHeads, kDitHeadDim,
                          false, s);
      gemm_bf16(rt, w.attn_wide.bf16(), b.to_out.bf16(), nullptr, w.attn.bf16(),
                S, H, kDitInner);
      gated_residual_rms_norm_adaln_bf16(w.packed.bf16(), w.attn.bf16(),
                                         b.norm2.bf16(), adaln_t, tags,
                                         w.normed.bf16(), S, H, 2, 3, 4,
                                         kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kDitFfnFused, H);
      swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kDitFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn.bf16(), S, H,
                kDitFfn);
      gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, tags, S, H,
                           5, s);
    }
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

void DitWorkspace::reset_graph(bool count_invalidation, bool keep_warmed) {
  if (body_graph) {
    if (device >= 0) cudaSetDevice(device);
    cudaGraphExecDestroy(body_graph);
    body_graph = nullptr;
    if (count_invalidation) ++graph_stats.guard_invalidations;
  }
  graph_guard.reset();
  if (!keep_warmed) warmed = false;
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
  adaln = DeviceBuf({2, 6 * H * kDitModality}, DType::kBF16);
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
                 DitWorkspace* ws_ptr, bool reuse_refined_text,
                 uint64_t logic_gen, uint64_t layout_epoch) {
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

  if (!reuse_refined_text || !ws_ptr) {
    gemm_bf16(rt, text_rows, m.ctx_w.bf16(), m.ctx_b.bf16(), w.txt_emb.bf16(),
              Nt, H, kDitTextDim);

    // ---- two refiner blocks over text only ---------------------------------
    for (const DitBlockW& b : m.refiner)
      refiner_block(rt, b, w.txt_emb.bf16(), Nt, w.r_normed.bf16(),
                    w.r_q.bf16(), w.r_k.bf16(), w.r_v.bf16(), w.r_wide.bf16(),
                    w.r_attn.bf16(), w.r_fused.bf16(), w.r_ff.bf16());
    rms_norm_f32mul_bf16(w.txt_emb.bf16(), m.refiner_final_norm.bf16(),
                         w.txt_emb.bf16(), Nt, H, kDitEps, s);
  }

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

  // ---- 50-block DiT stack + norm_out (with O(1) CudaGraphGuard) ----------
  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_valid = w.graph_guard.is_valid(logic_gen, layout_epoch);
  if (can_graph && w.body_graph && guard_valid && w.graph_model == &m &&
      w.graph_cos == cos && w.graph_sin == sin && w.graph_tags == tags) {
    ++w.graph_stats.replays;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else if (can_graph && w.warmed) {
    // All cuBLASLt heuristics are cached from the warmup pass -> capture graph
    const bool stale_gen = (w.body_graph != nullptr && !guard_valid);
    w.reset_graph(/*count_invalidation=*/stale_gen, /*keep_warmed=*/true);
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_dit_body(rt, m, w, Nt, Ni, cos, sin, tags);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_guard.mark_captured(logic_gen, layout_epoch);
    ++w.graph_stats.captures;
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

// ============================================================================
// Dual-GPU NVLink Tensor-Parallel (TP=2) DiT
// ============================================================================
namespace {

void enable_nvlink_p2p(int gpu0, int gpu1) {
  int can01 = 0, can10 = 0;
  H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, gpu0, gpu1));
  H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, gpu1, gpu0));
  if (!can01 || !can10) {
    throw std::runtime_error(
        "H3DiT TP=2 requires bidirectional P2P NVLink access between GPUs " +
        std::to_string(gpu0) + " and " + std::to_string(gpu1));
  }
  H3_CUDA_CHECK(cudaSetDevice(gpu0));
  cudaError_t e0 = cudaDeviceEnablePeerAccess(gpu1, 0);
  if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
  else H3_CUDA_CHECK(e0);

  H3_CUDA_CHECK(cudaSetDevice(gpu1));
  cudaError_t e1 = cudaDeviceEnablePeerAccess(gpu0, 0);
  if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
  else H3_CUDA_CHECK(e1);
}

std::unique_ptr<H3DiT> load_dit_tp2_shard(WeightStore& ws, int dev, bool fp8,
                                          int tp_rank) {
  if (!fp8) {
    throw std::runtime_error(
        "H3DiT TP=2 currently requires FP8 mode (UMM_H3_FP8=1 / --prec fp8)");
  }
  H3_CUDA_CHECK(cudaSetDevice(dev));
  auto m = std::make_unique<H3DiT>();
  m->fp8 = true;

  if (tp_rank == 0) {
    // Globals + text refiner live on rank 0 only.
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
    m->ctx_w = ws.load_bf16("context_embedder.weight");
    m->ctx_b = ws.load_bf16("context_embedder.bias");
    m->norm_out_norm = ws.load_bf16("norm_out.norm.weight");
    m->norm_out_lin_w = ws.load_bf16("norm_out.linear.weight");
    m->norm_out_lin_b = ws.load_bf16("norm_out.linear.bias");
    m->refiner_final_norm = ws.load_bf16("token_refiner.final_norm.weight");

    for (int i = 0; i < kDitRefinerBlocks; ++i) {
      const std::string p =
          "token_refiner.refiner_blocks." + std::to_string(i) + ".";
      DitBlockW b;
      b.norm1 = ws.load_bf16(p + "norm1.weight");
      b.norm2 = ws.load_bf16(p + "norm2.weight");
      b.norm_q = ws.load_bf16(p + "attn.norm_q.weight");
      b.norm_k = ws.load_bf16(p + "attn.norm_k.weight");
      b.to_q = ws.load_bf16(p + "attn.to_q.weight");
      b.to_k = ws.load_bf16(p + "attn.to_k.weight");
      b.to_v = ws.load_bf16(p + "attn.to_v.weight");
      b.to_out = ws.load_bf16(p + "attn.to_out.0.weight");
      b.ff_proj = ws.load_bf16(p + "ff.net.0.proj.weight");
      b.ff_down = ws.load_bf16(p + "ff.net.2.weight");
      m->refiner.push_back(std::move(b));
    }
  }

  m->blocks.reserve(kDitBlocks);
  for (int i = 0; i < kDitBlocks; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    DitBlockW b;
    b.norm1 = ws.load_bf16(p + "norm1.weight");
    b.norm2 = ws.load_bf16(p + "norm2.weight");
    b.norm_q = ws.load_bf16(p + "attn.norm_q.weight");
    b.norm_k = ws.load_bf16(p + "attn.norm_k.weight");
    b.qkv_fp8_blk = ws.load_fp8_blk128_qkv_shard(
        p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight",
        tp_rank, 2);
    b.to_out_fp8_blk =
        ws.load_fp8_blk128_col_shard(p + "attn.to_out.0.weight", tp_rank, 2);
    b.ff_proj_fp8_blk =
        ws.load_fp8_blk128_ff_proj_shard(p + "ff.net.0.proj.weight", tp_rank, 2);
    b.ff_down_fp8_blk =
        ws.load_fp8_blk128_col_shard(p + "ff.net.2.weight", tp_rank, 2);
    const std::string adaln_p = p + "adaln_proj.linear.";
    b.adaln_fp8_row = ws.load_fp8_rowwise_adaln_shard(
        adaln_p + "weight", tp_rank, 2, kDitModality);
    b.adaln_b = ws.load_bf16_adaln_bias_shard(adaln_p + "bias", tp_rank, 2,
                                              kDitModality);
    m->blocks.push_back(std::move(b));
  }
  return m;
}

// Runs one rank (0 or 1) of the 50-block TP=2 DiT body. All device pointers
// (local + peer P2P) are fixed, so each rank's entire body captures into one
// standalone CUDA Graph with in-stream NVLink barriers (zero host sync!).
void run_dit_body_tp2_rank(int rank, H3Runtime& rt, const H3DiT& m,
                           DitWorkspace& my_w, DitWorkspace& peer_w,
                           uint32_t* my_slots, uint32_t* peer_slots,
                           uint32_t* my_epoch, int Nt, int Ni, const float* cos,
                           const float* sin, const int* tags) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  cudaStream_t s = rt.stream;
  constexpr int H = kDitHidden;
  constexpr int kHeadsLocal = kDitHeads / 2;   // 28
  constexpr int kInnerLocal = kDitInner / 2;   // 3584
  constexpr int kFfnLocal = kDitFfn / 2;       // 7168
  constexpr int kFfnFusedLocal = 2 * kFfnLocal;  // 14336
  const int S = Nt + Ni;
  const int S_pad = (S + 15) & ~15;
  const size_t adaln_stride = static_cast<size_t>(6) * H * kDitModality;

  tp2_increment_epoch(my_epoch, s);
  compute_max_tag_i32(tags, S, my_w.max_tag.i32(), s);

  // Layer 0 sharded AdaLN (3*H rows/modality) dual-written to local + peer.
  {
    const DitBlockW& b0 = m.blocks[0];
    adaln_gemv_fp8_w8a16_bias_tp2(
        b0.adaln_fp8_row.w.fp8(), b0.adaln_fp8_row.scales.f32(),
        b0.adaln_b.bf16(), my_w.temb_bf16.bf16(), my_w.max_tag.i32(),
        my_w.adaln.bf16(), peer_w.adaln.bf16(), rank, 3 * H, kDitTimeDim,
        rt.sm_count, s);
  }
  // Barrier 0: synchronize Layer 0 full AdaLN across both GPUs.
  tp2_nvlink_barrier(my_slots, peer_slots, my_epoch, 0, s);

  for (int li = 0; li < kDitBlocks; ++li) {
    const DitBlockW& b = m.blocks[li];
    const Bf16* adaln_cur = my_w.adaln.bf16() + (li & 1) * adaln_stride;
    const Bf16* adaln_prev = my_w.adaln.bf16() + ((li - 1) & 1) * adaln_stride;

    // 1. Attention input norm + AdaLN + 1x128 FP8 quant (fused with prev-layer
    //    TP=2 FFN P2P AllReduce + gated residual for li > 0!).
    if (li == 0) {
      rms_norm_adaln_to_fp8_blk128_tp2(my_w.packed.bf16(), b.norm1.bf16(),
                                       adaln_cur, tags, my_w.act_fp8.fp8(),
                                       my_w.act_scales_blk.f32(), S, S_pad, H,
                                       0, 1, kDitEps, s);
    } else {
      gated_residual_tp2_rms_norm_adaln_to_fp8_blk128(
          my_w.packed.bf16(), my_w.attn.bf16(), peer_w.attn.bf16(),
          b.norm1.bf16(), adaln_cur, tags, my_w.act_fp8.fp8(),
          my_w.act_scales_blk.f32(), S, S_pad, H, 5, 0, 1, kDitEps, s,
          adaln_prev);
    }

    // 2. Column-parallel QKV (28 heads) + Split/QK-Norm/RoPE + WGMMA FA3->FP8.
    gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.qkv_fp8_blk.w.fp8(),
                    my_w.act_scales_blk.f32(), b.qkv_fp8_blk.scales.f32(),
                    my_w.qkv_fused.bf16(), S_pad, 3 * kInnerLocal, H);
    split_qkv_norm_rope_bf16(my_w.qkv_fused.bf16(), my_w.q.bf16(),
                             my_w.kk.bf16(), my_w.vv.bf16(), b.norm_q.bf16(),
                             b.norm_k.bf16(), cos, sin, S, kHeadsLocal, 96,
                             kDitEps, s);
    flash_attn_mma_bf16_to_fp8_blk128(my_w.q.bf16(), my_w.kk.bf16(),
                                      my_w.vv.bf16(), my_w.act_fp8.fp8(),
                                      my_w.act_scales_blk.f32(), S, S_pad,
                                      kHeadsLocal, s);

    // 3. Row-parallel O_proj partial -> NVLink Barrier (1 + 2*li).
    gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.to_out_fp8_blk.w.fp8(),
                    my_w.act_scales_blk.f32(), b.to_out_fp8_blk.scales.f32(),
                    my_w.attn.bf16(), S_pad, H, kInnerLocal);
    tp2_nvlink_barrier(my_slots, peer_slots, my_epoch, 1 + 2 * li, s);

    // 4. Fused P2P AllReduce(attn) + Gated Residual + FFN RMSNorm + AdaLN + FP8.
    gated_residual_tp2_rms_norm_adaln_to_fp8_blk128(
        my_w.packed.bf16(), my_w.attn.bf16(), peer_w.attn.bf16(),
        b.norm2.bf16(), adaln_cur, tags, my_w.act_fp8.fp8(),
        my_w.act_scales_blk.f32(), S, S_pad, H, 2, 3, 4, kDitEps, s);

    // 5. Column-parallel FFN gate+up -> SwiGLU->FP8 -> Row-parallel FFN down.
    gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.ff_proj_fp8_blk.w.fp8(),
                    my_w.act_scales_blk.f32(), b.ff_proj_fp8_blk.scales.f32(),
                    my_w.fused.bf16(), S_pad, kFfnFusedLocal, H);
    swiglu_fused_to_fp8_blk128(my_w.fused.bf16(), my_w.act_fp8.fp8(),
                               my_w.act_scales_blk.f32(), S, S_pad, kFfnLocal,
                               s);
    gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.ff_down_fp8_blk.w.fp8(),
                    my_w.act_scales_blk.f32(), b.ff_down_fp8_blk.scales.f32(),
                    my_w.attn.bf16(), S_pad, H, kFfnLocal);

    // 6. Piggyback next layer's sharded AdaLN before Barrier (2 + 2*li)!
    if (li + 1 < kDitBlocks) {
      const DitBlockW& bn = m.blocks[li + 1];
      Bf16* local_next = my_w.adaln.bf16() + ((li + 1) & 1) * adaln_stride;
      Bf16* peer_next = peer_w.adaln.bf16() + ((li + 1) & 1) * adaln_stride;
      adaln_gemv_fp8_w8a16_bias_tp2(
          bn.adaln_fp8_row.w.fp8(), bn.adaln_fp8_row.scales.f32(),
          bn.adaln_b.bf16(), my_w.temb_bf16.bf16(), my_w.max_tag.i32(),
          local_next, peer_next, rank, 3 * H, kDitTimeDim, rt.sm_count, s);
    }
    tp2_nvlink_barrier(my_slots, peer_slots, my_epoch, 2 + 2 * li, s);
  }

  // Final layer 49 FFN AllReduce + gated residual on rank 0, then Barrier 101
  // so rank 1 never overwrites w1.attn before rank 0 finishes reading it.
  if (rank == 0) {
    const Bf16* adaln_last =
        my_w.adaln.bf16() + ((kDitBlocks - 1) & 1) * adaln_stride;
    gated_residual_chunk_tp2(my_w.packed.bf16(), my_w.attn.bf16(),
                             peer_w.attn.bf16(), adaln_last, tags, S, H, 5, s);
  }
  tp2_nvlink_barrier(my_slots, peer_slots, my_epoch, 2 * kDitBlocks + 1, s);

  if (rank == 0) {
    rms_norm_f32mul_bf16(my_w.packed.bf16(), m.norm_out_norm.bf16(),
                         my_w.normed.bf16(), S, H, kDitEps, s);
    gemm_bf16(rt, my_w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
              m.norm_out_lin_b.bf16(), my_w.out_mod.bf16(), 1, 2 * H,
              kDitTimeDim);
    norm_out_modulate_bf16(my_w.packed.bf16(), my_w.normed.bf16(),
                           my_w.out_mod.bf16(), S, H, s);
    bf16_to_f32(my_w.packed.bf16() + static_cast<size_t>(Nt) * H,
                my_w.packed_f32.f32(), Ni * H, s);
  }
}

}  // namespace

DitWorkspaceTp2::~DitWorkspaceTp2() {
  reset_graphs();
  if (copy_done) {
    if (gpu0 >= 0) cudaSetDevice(gpu0);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }
}

void DitWorkspaceTp2::reset_graphs(bool count_invalidation, bool keep_warmed) {
  const bool had_graph = (graph0 != nullptr || graph1 != nullptr);
  if (graph0) {
    if (gpu0 >= 0) cudaSetDevice(gpu0);
    cudaGraphExecDestroy(graph0);
    graph0 = nullptr;
  }
  if (graph1) {
    if (gpu1 >= 0) cudaSetDevice(gpu1);
    cudaGraphExecDestroy(graph1);
    graph1 = nullptr;
  }
  if (had_graph && count_invalidation) ++graph_stats.guard_invalidations;
  graph_guard.reset();
  if (!keep_warmed) warmed = false;
  graph_model = nullptr;
  graph_cos = nullptr;
  graph_sin = nullptr;
  graph_tags = nullptr;
}

void DitWorkspaceTp2::ensure(int dev0, int dev1, int num_txt, int num_img,
                             bool fp8_mode) {
  const int S = num_txt + num_img;
  if (gpu0 == dev0 && gpu1 == dev1 && cap_txt == num_txt && cap_img == num_img) {
    return;
  }
  reset_graphs();
  enable_nvlink_p2p(dev0, dev1);

  if (copy_done) {
    if (gpu0 >= 0) cudaSetDevice(gpu0);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }

  gpu0 = dev0;
  gpu1 = dev1;
  cap_txt = num_txt;
  cap_img = num_img;
  src_cos = nullptr;
  src_sin = nullptr;
  src_tags = nullptr;

  w0.ensure(dev0, num_txt, num_img, fp8_mode);
  w1.ensure(dev1, num_txt, num_img, fp8_mode);

  H3_CUDA_CHECK(cudaSetDevice(dev0));
  H3_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming));
  slots0 = DeviceBuf({128}, DType::kI32);
  epoch0 = DeviceBuf({1}, DType::kI32);
  H3_CUDA_CHECK(cudaMemset(slots0.data, 0, slots0.bytes()));
  H3_CUDA_CHECK(cudaMemset(epoch0.data, 0, epoch0.bytes()));

  H3_CUDA_CHECK(cudaSetDevice(dev1));
  tags1 = DeviceBuf({S}, DType::kI32);
  cos1 = DeviceBuf({S, 96}, DType::kF32);
  sin1 = DeviceBuf({S, 96}, DType::kF32);
  slots1 = DeviceBuf({128}, DType::kI32);
  epoch1 = DeviceBuf({1}, DType::kI32);
  H3_CUDA_CHECK(cudaMemset(slots1.data, 0, slots1.bytes()));
  H3_CUDA_CHECK(cudaMemset(epoch1.data, 0, epoch1.bytes()));
  H3_CUDA_CHECK(cudaSetDevice(dev0));
}

std::unique_ptr<H3DiTTp2> load_dit_tp2(WeightStore& ws0, WeightStore& ws1,
                                       int gpu0, int gpu1, bool fp8) {
  enable_nvlink_p2p(gpu0, gpu1);
  auto out = std::make_unique<H3DiTTp2>();
  out->gpu0 = gpu0;
  out->gpu1 = gpu1;
  out->fp8 = fp8;

  std::exception_ptr ex0 = nullptr, ex1 = nullptr;
  std::thread t0([&]() {
    try {
      out->rank0 = load_dit_tp2_shard(ws0, gpu0, fp8, 0);
    } catch (...) {
      ex0 = std::current_exception();
    }
  });
  std::thread t1([&]() {
    try {
      out->rank1 = load_dit_tp2_shard(ws1, gpu1, fp8, 1);
    } catch (...) {
      ex1 = std::current_exception();
    }
  });
  t0.join();
  t1.join();
  if (ex0) std::rethrow_exception(ex0);
  if (ex1) std::rethrow_exception(ex1);
  H3_CUDA_CHECK(cudaSetDevice(gpu0));
  return out;
}

void dit_forward_tp2(H3Runtime& rt0, H3Runtime& rt1, const H3DiTTp2& m,
                     const float* image_rows, const Bf16* text_rows,
                     int num_txt, int num_img, const float* temb,
                     const float* cos, const float* sin, const int* tags,
                     int pdd_step, float* velocity, DitWorkspaceTp2* ws_ptr,
                     bool reuse_refined_text, uint64_t logic_gen,
                     uint64_t layout_epoch) {
  H3_CUDA_CHECK(cudaSetDevice(rt0.device));
  cudaStream_t s0 = rt0.stream;
  const int H = kDitHidden, S = num_txt + num_img, Ni = num_img, Nt = num_txt;
  const H3DiT& m0 = *m.rank0;
  const H3DiT& m1 = *m.rank1;

  DitWorkspaceTp2 local_ws;
  DitWorkspaceTp2& w = ws_ptr ? *ws_ptr : local_ws;
  w.ensure(rt0.device, rt1.device, Nt, Ni, m.fp8);

  // Copy static layout tables to GPU 1 once when pointers change.
  if (w.src_cos != cos || w.src_sin != sin || w.src_tags != tags) {
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(w.tags1.data, rt1.device, tags,
                                      rt0.device, S * sizeof(int), s0));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(w.cos1.data, rt1.device, cos, rt0.device,
                                      static_cast<size_t>(S) * 96 * sizeof(float),
                                      s0));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(w.sin1.data, rt1.device, sin, rt0.device,
                                      static_cast<size_t>(S) * 96 * sizeof(float),
                                      s0));
    w.src_cos = cos;
    w.src_sin = sin;
    w.src_tags = tags;
  }

  // ---- Rank 0: project modalities + refiner + scatter + SiLU(temb) ---------
  gemm_f32(rt0, image_rows, m0.proj_in_w.f32(), m0.proj_in_b.f32(),
           w.w0.img_emb_f32.f32(), Ni, H, kPatchDim);
  f32_to_bf16(w.w0.img_emb_f32.f32(), w.w0.img_emb.bf16(), Ni * H, s0);

  if (!reuse_refined_text || !ws_ptr) {
    gemm_bf16(rt0, text_rows, m0.ctx_w.bf16(), m0.ctx_b.bf16(),
              w.w0.txt_emb.bf16(), Nt, H, kDitTextDim);
    for (const DitBlockW& b : m0.refiner)
      refiner_block(rt0, b, w.w0.txt_emb.bf16(), Nt, w.w0.r_normed.bf16(),
                    w.w0.r_q.bf16(), w.w0.r_k.bf16(), w.w0.r_v.bf16(),
                    w.w0.r_wide.bf16(), w.w0.r_attn.bf16(), w.w0.r_fused.bf16(),
                    w.w0.r_ff.bf16());
    rms_norm_f32mul_bf16(w.w0.txt_emb.bf16(), m0.refiner_final_norm.bf16(),
                         w.w0.txt_emb.bf16(), Nt, H, kDitEps, s0);
  }

  scatter2_k<<<(S * H + 255) / 256, 256, 0, s0>>>(
      w.w0.packed.bf16(), w.w0.txt_emb.bf16(), w.w0.img_emb.bf16(), Nt, Ni, H);
  H3_CUDA_CHECK(cudaMemcpyAsync(w.w0.temb_silu.data, temb,
                                kDitTimeDim * sizeof(float),
                                cudaMemcpyDeviceToDevice, s0));
  silu_inplace_f32(w.w0.temb_silu.f32(), kDitTimeDim, s0);
  f32_to_bf16(w.w0.temb_silu.f32(), w.w0.temb_bf16.bf16(), kDitTimeDim, s0);

  // Replicate packed [S, H] (~11 MB -> ~28 us over NV18) + temb_bf16 to GPU 1.
  H3_CUDA_CHECK(cudaMemcpyPeerAsync(w.w1.packed.data, rt1.device,
                                    w.w0.packed.data, rt0.device,
                                    static_cast<size_t>(S) * H * sizeof(Bf16),
                                    s0));
  H3_CUDA_CHECK(cudaMemcpyPeerAsync(w.w1.temb_bf16.data, rt1.device,
                                    w.w0.temb_bf16.data, rt0.device,
                                    kDitTimeDim * sizeof(Bf16), s0));
  H3_CUDA_CHECK(cudaEventRecord(w.copy_done, s0));

  H3_CUDA_CHECK(cudaSetDevice(rt1.device));
  H3_CUDA_CHECK(cudaStreamWaitEvent(rt1.stream, w.copy_done, 0));

  // ---- 50-block TP=2 DiT body (dual-GPU CUDA Graph + CudaGraphGuard!) ------
  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_valid = w.graph_guard.is_valid(logic_gen, layout_epoch);
  if (can_graph && w.graph0 && w.graph1 && guard_valid && w.graph_model == &m &&
      w.graph_cos == cos && w.graph_sin == sin && w.graph_tags == tags) {
    ++w.graph_stats.replays;
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w.graph0, rt0.stream));
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w.graph1, rt1.stream));
  } else if (can_graph && w.warmed) {
    const bool stale_gen =
        ((w.graph0 != nullptr || w.graph1 != nullptr) && !guard_valid);
    w.reset_graphs(/*count_invalidation=*/stale_gen, /*keep_warmed=*/true);
    rt0.sync();
    rt1.sync();

    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    cudaGraph_t g0 = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeRelaxed));
    run_dit_body_tp2_rank(0, rt0, m0, w.w0, w.w1, w.slots0.u32(), w.slots1.u32(),
                          w.epoch0.u32(), Nt, Ni, cos, sin, tags);
    H3_CUDA_CHECK(cudaStreamEndCapture(rt0.stream, &g0));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.graph0, g0, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(g0));

    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    cudaGraph_t g1 = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(rt1.stream, cudaStreamCaptureModeRelaxed));
    run_dit_body_tp2_rank(1, rt1, m1, w.w1, w.w0, w.slots1.u32(), w.slots0.u32(),
                          w.epoch1.u32(), Nt, Ni, w.cos1.f32(), w.sin1.f32(),
                          w.tags1.i32());
    H3_CUDA_CHECK(cudaStreamEndCapture(rt1.stream, &g1));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.graph1, g1, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(g1));

    w.graph_guard.mark_captured(logic_gen, layout_epoch);
    ++w.graph_stats.captures;
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_tags = tags;

    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w.graph0, rt0.stream));
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w.graph1, rt1.stream));
  } else {
    // First-run warmup: launch both ranks concurrently so cuBLASLt caches
    // populate in parallel and NVLink barriers rendezvous deadlock-free!
    std::exception_ptr ex0 = nullptr, ex1 = nullptr;
    std::thread th0([&]() {
      try {
        run_dit_body_tp2_rank(0, rt0, m0, w.w0, w.w1, w.slots0.u32(),
                              w.slots1.u32(), w.epoch0.u32(), Nt, Ni, cos, sin,
                              tags);
      } catch (...) {
        ex0 = std::current_exception();
      }
    });
    std::thread th1([&]() {
      try {
        run_dit_body_tp2_rank(1, rt1, m1, w.w1, w.w0, w.slots1.u32(),
                              w.slots0.u32(), w.epoch1.u32(), Nt, Ni,
                              w.cos1.f32(), w.sin1.f32(), w.tags1.i32());
      } catch (...) {
        ex1 = std::current_exception();
      }
    });
    th0.join();
    th1.join();
    if (ex0) std::rethrow_exception(ex0);
    if (ex1) std::rethrow_exception(ex1);
    if (can_graph) w.warmed = true;
  }

  // ---- Rank 0: F32 PDD head over image rows only ---------------------------
  H3_CUDA_CHECK(cudaSetDevice(rt0.device));
  gemm_f32(rt0, w.w0.packed_f32.f32(), m0.pdd_w[pdd_step].f32(),
           m0.pdd_b[pdd_step].f32(), velocity, Ni, kPatchDim, H);
}

}  // namespace umminfer::h3
