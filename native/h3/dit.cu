// SPDX-License-Identifier: Apache-2.0
#include "dit.hpp"

#include "embeddings.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "scheduler.hpp"

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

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
                  int Ni, const float* cos, const float* sin,
                  const int* tags, const DitEditCtx* edit) {
  cudaStream_t s = rt.stream;
  const int H = kDitHidden;
  const int S = Nt + Ni;
  const int S_pad = (S + 15) & ~15;
  const int num_ref = edit ? edit->num_ref : 0;
  const int num_temb = edit ? edit->num_temb : 1;
  const int Ntgt = Ni - num_ref;
  // Per-row AdaLN table selector: edit supplies timestep_group*3+tag; T2I uses
  // the raw modality tag (identical values for the single timestep).
  const int* mod_sel = (edit && edit->adaln_idx) ? edit->adaln_idx : tags;

  compute_max_tag_i32(mod_sel, S, w.max_tag.i32(), s);

  const size_t group_stride = static_cast<size_t>(6) * H;  // one modality group
  const size_t slot_stride = static_cast<size_t>(num_temb) * 3 * group_stride;
  for (int li = 0; li < kDitBlocks; ++li) {
    const DitBlockW& b = m.blocks[li];
    Bf16* adaln_cur = w.adaln.bf16() + (li & 1) * slot_stride;
    const Bf16* adaln_prev = w.adaln.bf16() + ((li - 1) & 1) * slot_stride;
    // AdaLN projection -> [num_temb*3 modality groups, 6H]; temb is
    // [num_temb, 2688]. T2I keeps the exact single-row 2-modality projection.
    if (m.fp8) {
      if (num_temb == 2) {
        for (int tt = 0; tt < 2; ++tt) {
          adaln_gemv_fp8_w8a16_bias(
              b.adaln_fp8_row.w.fp8(), b.adaln_fp8_row.scales.f32(),
              b.adaln_b.bf16(), w.temb_bf16.bf16() + tt * kDitTimeDim,
              w.max_tag.i32(),
              adaln_cur + static_cast<size_t>(tt) * 3 * group_stride,
              6 * H, kDitTimeDim, rt.sm_count, s);
        }
      } else {
        adaln_gemv_fp8_w8a16_bias(b.adaln_fp8_row.w.fp8(),
                                b.adaln_fp8_row.scales.f32(), b.adaln_b.bf16(),
                                w.temb_bf16.bf16(), w.max_tag.i32(), adaln_cur,
                                6 * H, kDitTimeDim, rt.sm_count, s);
      }
    } else if (num_temb == 2) {
      gemm_bf16(rt, w.temb_bf16.bf16(), b.adaln_w.bf16(), b.adaln_b.bf16(),
                adaln_cur, 2, 3 * 6 * H, kDitTimeDim);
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
                                     mod_sel, w.act_fp8.fp8(),
                                     w.act_scales_blk.f32(), S, S_pad, H, 0, 1,
                                     kDitEps, s);
      } else {
        gated_residual_rms_norm_adaln_to_fp8_blk128(
            w.packed.bf16(), w.attn.bf16(), b.norm1.bf16(), adaln_t, mod_sel,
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
          w.packed.bf16(), w.attn.bf16(), b.norm2.bf16(), adaln_t, mod_sel,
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
        gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, mod_sel, S,
                             H, 5, s);
      }
    } else {
      rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm1.bf16(), adaln_t, mod_sel,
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
                                         b.norm2.bf16(), adaln_t, mod_sel,
                                         w.normed.bf16(), S, H, 2, 3, 4,
                                         kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kDitFfnFused, H);
      swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kDitFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn.bf16(), S, H,
                kDitFfn);
      gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, mod_sel, S, H,
                           5, s);
    }
  }

  // ---- norm_out + target image row F32 cast for PDD head -------------------
  // norm_out is modulated from temb row 0 = the target timestep; every target
  // row carries timestep group 0. Reference rows are discarded before the head.
  rms_norm_f32mul_bf16(w.packed.bf16(), m.norm_out_norm.bf16(), w.normed.bf16(),
                       S, H, kDitEps, s);
  gemm_bf16(rt, w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
            m.norm_out_lin_b.bf16(), w.out_mod.bf16(), 1, 2 * H, kDitTimeDim);
  norm_out_modulate_bf16(w.packed.bf16(), w.normed.bf16(), w.out_mod.bf16(), S,
                         H, s);
  bf16_to_f32(w.packed.bf16() + static_cast<size_t>(Nt + num_ref) * H,
              w.packed_f32.f32(), static_cast<size_t>(Ntgt) * H, s);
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
  graph_num_ref = -1;
  graph_num_temb = -1;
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
  // Edit carries up to two distinct timestep rows (target + reference aug).
  temb_silu = DeviceBuf({2, kDitTimeDim}, DType::kF32);
  temb_bf16 = DeviceBuf({2, kDitTimeDim}, DType::kBF16);
  max_tag = DeviceBuf({1}, DType::kI32);

  normed = DeviceBuf({S_pad, H}, DType::kBF16);
  q = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  kk = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  vv = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn_wide = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn = DeviceBuf({S_pad, H}, DType::kBF16);
  attn_f32 = DeviceBuf({S_pad, H}, DType::kF32);
  attn_alt = DeviceBuf({S_pad, H}, DType::kBF16);
  attn_f32_alt = DeviceBuf({S_pad, H}, DType::kF32);
  fused = DeviceBuf({S_pad, kDitFfnFused}, DType::kBF16);
  ff = DeviceBuf({S_pad, kDitFfn}, DType::kBF16);
  // Two ping-pong slots; each slot holds up to two timestep rows of 3 modality
  // groups (edit). T2I uses only the first 18H of each slot.
  adaln = DeviceBuf({2, 2 * 6 * H * kDitModality}, DType::kBF16);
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
                 uint64_t logic_gen, uint64_t layout_epoch,
                 const DitEditCtx* edit) {
  cudaStream_t s = rt.stream;
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  const int H = kDitHidden, S = num_txt + num_img, Ni = num_img, Nt = num_txt;
  const int num_ref = edit ? edit->num_ref : 0;
  const int num_temb = edit ? edit->num_temb : 1;
  const int Ntgt = Ni - num_ref;
  const int* mod_sel = (edit && edit->adaln_idx) ? edit->adaln_idx : tags;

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
                                static_cast<size_t>(num_temb) * kDitTimeDim *
                                    sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
  silu_inplace_f32(w.temb_silu.f32(), num_temb * kDitTimeDim, s);
  f32_to_bf16(w.temb_silu.f32(), w.temb_bf16.bf16(),
              num_temb * kDitTimeDim, s);

  // Detect active modality count (2 for image+text, 3 if selector tag>=2) once
  // per selector pointer. T2I selector == tags and keeps the exact 2-modality
  // projection; edit selects up to group 3 and projects all 3 modalities.
  if (!m.fp8 && w.checked_tags != mod_sel) {
    compute_max_tag_i32(mod_sel, S, w.max_tag.i32(), s);
    int h_max_tag = 1;
    H3_CUDA_CHECK(cudaMemcpyAsync(&h_max_tag, w.max_tag.data, sizeof(int),
                                  cudaMemcpyDeviceToHost, s));
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    w.active_modalities = (h_max_tag >= 2) ? kDitModality : 2;
    w.checked_tags = mod_sel;
  }

  // ---- 50-block DiT stack + norm_out (with O(1) CudaGraphGuard) ----------
  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_valid = w.graph_guard.is_valid(logic_gen, layout_epoch);
  if (can_graph && w.body_graph && guard_valid && w.graph_model == &m &&
      w.graph_cos == cos && w.graph_sin == sin && w.graph_tags == mod_sel &&
      w.graph_num_ref == num_ref && w.graph_num_temb == num_temb) {
    ++w.graph_stats.replays;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else if (can_graph && w.warmed) {
    // All cuBLASLt heuristics are cached from the warmup pass -> capture graph
    const bool stale_gen = (w.body_graph != nullptr && !guard_valid);
    w.reset_graph(/*count_invalidation=*/stale_gen, /*keep_warmed=*/true);
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_dit_body(rt, m, w, Nt, Ni, cos, sin, tags, edit);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_guard.mark_captured(logic_gen, layout_epoch);
    ++w.graph_stats.captures;
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_tags = mod_sel;
    w.graph_num_ref = num_ref;
    w.graph_num_temb = num_temb;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else {
    run_dit_body(rt, m, w, Nt, Ni, cos, sin, tags, edit);
    if (can_graph) w.warmed = true;
  }

  // ---- F32 PDD head over target image rows only ---------------------------
  gemm_f32(rt, w.packed_f32.f32(), m.pdd_w[pdd_step].f32(),
           m.pdd_b[pdd_step].f32(), velocity, Ntgt, kPatchDim, H);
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
  ScopedTpCollective tp_guard(rt);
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
                     uint64_t layout_epoch, const DitEditCtx* edit) {
  if (edit)
    throw std::runtime_error(
        "edit on the legacy dit_gpu2 TP=2 path is not supported; use "
        "--dit-gpus 0,1 (generalized DitTp)");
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

// ============================================================================
// Generalized TP=N (N=1/2/4) DiT
// ============================================================================
namespace {

constexpr float kTpFp8Max = 448.0f;

// Local copies of the inline bit helpers (do not include hopper_gemm.cuh here:
// it emits strong __global__ kernels that duplicate kernels.cu at link).
__device__ __forceinline__ float2 tp_bf16x2_f32(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ uint4 tp_ld_cs_u4(const void* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ __half2 tp_fp8x2_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

// Blockwise FP8 GEMM with FP32 output (no BF16 store rounding), used by the
// high-fidelity TP=N reduction so shard partials stay exact until the single
// residual-side BF16 round. Self-contained cuBLASLt heuristic (cached).
inline void gemm_fp8_blk128_f32(H3Runtime& rt, const Fp8* in, const Fp8* w,
                                const float* in_scales_km,
                                const float* w_scales_nk, float* out, int m,
                                int n, int k) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(rt.cublaslt);
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                 &w_scales_nk, sizeof(w_scales_nk));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                 &in_scales_km, sizeof(in_scales_km));
  cublasLtMatmulMatrixScale_t ma = CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
  cublasLtMatmulMatrixScale_t mb = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &ma,
                                 sizeof(ma));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mb,
                                 sizeof(mb));
  cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, n);

  struct Key {
    int dev, m, n, k;
    bool operator==(const Key& o) const {
      return dev == o.dev && m == o.m && n == o.n && k == o.k;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& x) const noexcept {
      size_t h = std::hash<int>{}(x.dev);
      h ^= std::hash<int>{}(x.m) + 0x9e3779b9u + (h << 6) + (h >> 2);
      h ^= std::hash<int>{}(x.n) + 0x9e3779b9u + (h << 6) + (h >> 2);
      h ^= std::hash<int>{}(x.k) + 0x9e3779b9u + (h << 6) + (h >> 2);
      return h;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, cublasLtMatmulAlgo_t, KeyHash> cache;
  static std::unordered_map<Key, bool, KeyHash> valid;
  Key key{rt.device, m, n, k};
  cublasLtMatmulAlgo_t algo{};
  bool have_algo = false;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end() && valid[key]) {
      algo = it->second;
      have_algo = true;
    }
  }
  if (!have_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &rt.lt_workspace_bytes,
        sizeof(rt.lt_workspace_bytes));
    cublasLtMatmulHeuristicResult_t res[8];
    int got = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        lt, op, la, lb, lc, lc, pref, 8, res, &got);
    cublasLtMatmulPreferenceDestroy(pref);
    bool found = false;
    if (st == CUBLAS_STATUS_SUCCESS) {
      for (int i = 0; i < got; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS &&
            res[i].workspaceSize <= rt.lt_workspace_bytes) {
          algo = res[i].algo;
          found = true;
          break;
        }
      }
    }
    if (!found) throw std::runtime_error("fp8 blk128 f32: no cuBLASLt algo");
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = algo;
    valid[key] = true;
  }
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, op, &alpha, w, la, in, lb, &beta, out, lc, out, lc, &algo,
      rt.lt_workspace, rt.lt_workspace_bytes, rt.stream);
  cublasLtMatmulDescDestroy(op);
  cublasLtMatrixLayoutDestroy(la);
  cublasLtMatrixLayoutDestroy(lb);
  cublasLtMatrixLayoutDestroy(lc);
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cublasLt fp8 blk128 f32 matmul failed");
#else
  (void)rt; (void)in; (void)w; (void)in_scales_km; (void)w_scales_nk;
  (void)out; (void)m; (void)n; (void)k;
  throw std::runtime_error("gemm_fp8_blk128_f32 needs CUDA 12.8+");
#endif
}

__device__ float tp_block_sum(float v) {
  __shared__ float warp_sums[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, off);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffff, v, off);
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

__device__ float tp_block_max(float v) {
  __shared__ float warp_maxs[8];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  if (lane == 0) warp_maxs[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < nwarps) ? warp_maxs[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

void enable_nvlink_p2p_n(const std::vector<int>& gpus) {
  const int n = static_cast<int>(gpus.size());
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int can = 0;
      H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, gpus[i], gpus[j]));
      if (!can) {
        throw std::runtime_error(
            "H3DiT TP=" + std::to_string(n) +
            " requires bidirectional P2P NVLink access between GPU " +
            std::to_string(gpus[i]) + " and " + std::to_string(gpus[j]));
      }
      H3_CUDA_CHECK(cudaSetDevice(gpus[i]));
      cudaError_t e = cudaDeviceEnablePeerAccess(gpus[j], 0);
      if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      else H3_CUDA_CHECK(e);
    }
  }
}

// N-way rendezvous. Each rank writes its monotonic epoch into every peer's
// sender-indexed cell and spins until every peer has written its own cell in
// this rank's slot table. One thread, sys-scope release/acquire (graph safe).
__global__ void tp_n_barrier_k(int world, int rank, uint32_t* b0, uint32_t* b1,
                               uint32_t* b2, uint32_t* b3,
                               const uint32_t* epoch_dev, int slot) {
  uint32_t* bases[kTpMaxWorld] = {b0, b1, b2, b3};
  const uint32_t target = *epoch_dev;
  __threadfence_system();
  for (int q = 0; q < world; ++q) {
    if (q == rank) continue;
    uint32_t* dst = bases[q] + static_cast<size_t>(rank) * kTpBarrierSlots + slot;
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :
                 : "l"(dst), "r"(target)
                 : "memory");
  }
  uint32_t* mine = bases[rank];
  for (int q = 0; q < world; ++q) {
    if (q == rank) continue;
    uint32_t val = 0;
    const uint32_t* src =
        mine + static_cast<size_t>(q) * kTpBarrierSlots + slot;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(val)
                   : "l"(src)
                   : "memory");
    } while (val < target);
  }
}

void tp_n_barrier(int world, int rank, std::vector<DeviceBuf>& slots,
                  const uint32_t* epoch_dev, int slot, cudaStream_t s) {
  uint32_t* bp[kTpMaxWorld] = {nullptr, nullptr, nullptr, nullptr};
  for (int q = 0; q < world; ++q) bp[q] = slots[q].u32();
  tp_n_barrier_k<<<1, 1, 0, s>>>(world, rank, bp[0], bp[1], bp[2], bp[3],
                                 epoch_dev, slot);
}

// Generalized sharded AdaLN GEMV. Each rank owns a contiguous
// rows_per_modality_local slice of the [3*6H, 2688] projection per modality
// and broadcast-writes that slice into every rank's assembled [modality, 6H]
// table. `world` sets the per-modality destination stride.
template <int WORLD>
__global__ void __launch_bounds__(256, 4)
adaln_gemv_fp8_w8a16_tp_n_k(const Fp8* __restrict__ w_fp8,
                             const float* __restrict__ row_scales,
                             const Bf16* __restrict__ bias,
                             const Bf16* __restrict__ x,
                             const int* __restrict__ max_tag_dev,
                             Bf16* __restrict__ o0, Bf16* __restrict__ o1,
                             Bf16* __restrict__ o2, Bf16* __restrict__ o3,
                             int rank, int rows_per_modality_local) {
  constexpr int k = 2688;
  __shared__ __half s_x[k];
  __shared__ float s_x_scale;
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
  }
  const float xmax = tp_block_max(local_max);
  if (threadIdx.x == 0) s_x_scale = (xmax > 0.0f) ? xmax : 1.0f;
  __syncthreads();
  const float x_scale = s_x_scale;
  const float inv_x = (xmax > 0.0f) ? (1.0f / xmax) : 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    s_x[i] = __float2half(__bfloat162float(x[i]) * inv_x);
  }
  __syncthreads();

  const int n_out = ((*max_tag_dev >= 2) ? 3 : 2) * rows_per_modality_local;
  const int full_mod_stride = WORLD * rows_per_modality_local;
  const int rank_off = rank * rows_per_modality_local;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_cta = (n_out + gridDim.x - 1) / gridDim.x;
  const int cta_start = blockIdx.x * rows_per_cta;
  const int cta_end = min(n_out, cta_start + rows_per_cta);
  const __half2* sx2 = reinterpret_cast<const __half2*>(s_x);

  auto dot16_fp8_h2 = [](const uint4& wv, const __half2* xp) -> float {
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv);
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const __half2 w0 = tp_fp8x2_half2(
          static_cast<uint16_t>(wu[p] & 0xFFFFu));
      const __half2 w1 = tp_fp8x2_half2(
          static_cast<uint16_t>(wu[p] >> 16));
      acc = __hfma2(w0, xp[p * 2 + 0], acc);
      acc = __hfma2(w1, xp[p * 2 + 1], acc);
    }
    const float2 f = __half22float2(acc);
    return f.x + f.y;
  };

  Bf16* outs[4] = {o0, o1, o2, o3};
  for (int row = cta_start + wid; row < cta_end; row += 8) {
    const Fp8* wr = w_fp8 + static_cast<size_t>(row) * k;
    uint4 wv[5];
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      wv[step] = tp_ld_cs_u4(wr + step * 512 + lane * 16);
    }
    uint4 wv_tail{};
    if (lane < 8) {
      wv_tail = tp_ld_cs_u4(wr + 2560 + lane * 16);
    }
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      const int idx = step * 512 + lane * 16;
      acc += dot16_fp8_h2(wv[step], sx2 + (idx >> 1));
    }
    if (lane < 8) {
      const int idx = 2560 + lane * 16;
      acc += dot16_fp8_h2(wv_tail, sx2 + (idx >> 1));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      const float rsc = __ldg(row_scales + row);
      const float bval = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      const Bf16 out_v = __float2bfloat16(fmaf(acc, rsc * x_scale, bval));
      const int mod = row / rows_per_modality_local;
      const int in_mod = row - mod * rows_per_modality_local;
      const int dst_idx = mod * full_mod_stride + rank_off + in_mod;
#pragma unroll
      for (int q = 0; q < WORLD; ++q) outs[q][dst_idx] = out_v;
    }
  }
}

void adaln_gemv_fp8_w8a16_bias_tp_n(int world, const Fp8* w_fp8,
                                    const float* row_scales,
                                    const Bf16* bias, const Bf16* x,
                                    const int* max_tag_dev,
                                    const std::vector<Bf16*>& out_bases,
                                    int rank, int rows_per_modality_local,
                                    int sm_count, cudaStream_t s) {
  const int num_ctas = std::max(1, sm_count * 4);
  Bf16* o0 = out_bases.size() > 0 ? out_bases[0] : nullptr;
  Bf16* o1 = out_bases.size() > 1 ? out_bases[1] : nullptr;
  Bf16* o2 = out_bases.size() > 2 ? out_bases[2] : nullptr;
  Bf16* o3 = out_bases.size() > 3 ? out_bases[3] : nullptr;
  if (world == 2) {
    adaln_gemv_fp8_w8a16_tp_n_k<2><<<num_ctas, 256, 0, s>>>(
        w_fp8, row_scales, bias, x, max_tag_dev, o0, o1, o2, o3, rank,
        rows_per_modality_local);
  } else {
    adaln_gemv_fp8_w8a16_tp_n_k<4><<<num_ctas, 256, 0, s>>>(
        w_fp8, row_scales, bias, x, max_tag_dev, o0, o1, o2, o3, rank,
        rows_per_modality_local);
  }
}

__device__ __forceinline__ void tp_n_add_branch(const uint2* __restrict__ bp,
                                                int c4, float2& s0,
                                                float2& s1) {
  const uint2 b = __ldcg(bp + c4);
  const float2 a0 = tp_bf16x2_f32(b.x);
  const float2 a1 = tp_bf16x2_f32(b.y);
  s0.x += a0.x;
  s0.y += a0.y;
  s1.x += a1.x;
  s1.y += a1.y;
}

// Fused one-shot N-way BF16 All-Reduce (sum of all global-rank partials) +
// gated residual + RMSNorm + AdaLN + 1x128 blockwise FP8 quant. The four
// branch pointers are the per-rank `attn` buffers in global rank order, so
// every rank sums in the same order.
template <int WORLD>
__global__ void __launch_bounds__(256, 4)
gated_residual_tp_n_rms_norm_adaln_fp8_k(
    uint2* __restrict__ x,
    const uint2* __restrict__ br0, const uint2* __restrict__ br1,
    const uint2* __restrict__ br2, const uint2* __restrict__ br3,
    const uint2* __restrict__ w, const uint2* __restrict__ gate_table,
    const uint2* __restrict__ table, const int* __restrict__ indices,
    uint32_t* __restrict__ fp8_out, float* __restrict__ scales_km, int rows,
    int rows_pad, int dim, int gate_c, int shift_c, int scale_c, float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = dim >> 7;
  const int dim4 = dim >> 2;

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * dim4;
    for (int bk = wid; bk < kb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * dim4;
  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim4;
  const uint2* gate_p = gate_table + tbase + static_cast<size_t>(gate_c) * dim4;
  const uint2* shift_p = table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p = table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    const float2 x0 = tp_bf16x2_f32(xr.x);
    const float2 x1 = tp_bf16x2_f32(xr.y);
    float2 s0{0.0f, 0.0f}, s1{0.0f, 0.0f};
    tp_n_add_branch(br0 + row_off, c4, s0, s1);
    if constexpr (WORLD >= 2) tp_n_add_branch(br1 + row_off, c4, s0, s1);
    if constexpr (WORLD >= 3) tp_n_add_branch(br2 + row_off, c4, s0, s1);
    if constexpr (WORLD >= 4) tp_n_add_branch(br3 + row_off, c4, s0, s1);
    const uint2 gr = __ldcg(gate_p + c4);
    const float2 g0 = tp_bf16x2_f32(gr.x);
    const float2 g1 = tp_bf16x2_f32(gr.y);
    const __nv_bfloat162 n0 = __floats2bfloat162_rn(
        fmaf(g0.x, s0.x, x0.x), fmaf(g0.y, s0.y, x0.y));
    const __nv_bfloat162 n1 = __floats2bfloat162_rn(
        fmaf(g1.x, s1.x, x1.x), fmaf(g1.y, s1.y, x1.y));
    uint2 upd;
    upd.x = *reinterpret_cast<const uint32_t*>(&n0);
    upd.y = *reinterpret_cast<const uint32_t*>(&n1);
    x_row[c4] = upd;
    const float2 f0 = __bfloat1622float2(n0);
    const float2 f1 = __bfloat1622float2(n1);
    reg[r][0] = f0.x; reg[r][1] = f0.y; reg[r][2] = f1.x; reg[r][3] = f1.y;
    sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
  }

  const float total = tp_block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(w + c4);
    const uint2 shr = __ldcg(shift_p + c4);
    const uint2 scr = __ldcg(scale_p + c4);
    const float2 g0 = tp_bf16x2_f32(wr.x);
    const float2 g1 = tp_bf16x2_f32(wr.y);
    const float2 sh0 = tp_bf16x2_f32(shr.x);
    const float2 sh1 = tp_bf16x2_f32(shr.y);
    const float2 sc0 = tp_bf16x2_f32(scr.x);
    const float2 sc1 = tp_bf16x2_f32(scr.y);

    const float m0 = __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 = __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 = __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 = __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kTpFp8Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0) scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

void gated_residual_tp_n_rms_norm_adaln_to_fp8(
    int world, Bf16* x, const std::vector<const Bf16*>& branches,
    const Bf16* w, const Bf16* table, const int* indices, Fp8* fp8_out,
    float* scales_km, int rows, int rows_pad, int dim, int gate_chunk,
    int shift_chunk, int scale_chunk, float eps, cudaStream_t s,
    const Bf16* gate_table) {
  const Bf16* gt = gate_table ? gate_table : table;
  const uint2* b0 = reinterpret_cast<const uint2*>(branches[0]);
  const uint2* b1 = branches.size() > 1
                        ? reinterpret_cast<const uint2*>(branches[1])
                        : nullptr;
  const uint2* b2 = branches.size() > 2
                        ? reinterpret_cast<const uint2*>(branches[2])
                        : nullptr;
  const uint2* b3 = branches.size() > 3
                        ? reinterpret_cast<const uint2*>(branches[3])
                        : nullptr;
  const auto launch = [&](auto WORLD_C) {
    constexpr int W = decltype(WORLD_C)::value;
    gated_residual_tp_n_rms_norm_adaln_fp8_k<W><<<rows_pad, 256, 0, s>>>(
        reinterpret_cast<uint2*>(x), b0, b1, b2, b3,
        reinterpret_cast<const uint2*>(w), reinterpret_cast<const uint2*>(gt),
        reinterpret_cast<const uint2*>(table), indices,
        reinterpret_cast<uint32_t*>(fp8_out), scales_km, rows, rows_pad, dim,
        gate_chunk, shift_chunk, scale_chunk, eps);
  };
  if (world == 2)
    launch(std::integral_constant<int, 2>{});
  else
    launch(std::integral_constant<int, 4>{});
}

// Final vectorized gated residual with N-way sum (rank 0 only).
template <int WORLD>
__global__ void gated_chunk_tp_n_vec8_k(uint4* __restrict__ residual,
                                        const uint4* __restrict__ br0,
                                        const uint4* __restrict__ br1,
                                        const uint4* __restrict__ br2,
                                        const uint4* __restrict__ br3,
                                        const uint4* __restrict__ table,
                                        const int* __restrict__ indices,
                                        int rows, int dim8, int gate_c) {
  const int row = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim8) return;
  const size_t base = static_cast<size_t>(indices[row]) * 6 * dim8 +
                      static_cast<size_t>(gate_c) * dim8;
  const size_t off = static_cast<size_t>(row) * dim8 + j;
  const uint4 rv = residual[off];
  const uint4 gv = __ldcg(table + base + j);
  const uint32_t* ru = reinterpret_cast<const uint32_t*>(&rv);
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(&gv);
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 r = tp_bf16x2_f32(ru[e]);
    float2 sum{0.0f, 0.0f};
    auto add4 = [&](const uint4* bp) {
      const uint4 bv = __ldcg(bp + off);
      const uint32_t* bu = reinterpret_cast<const uint32_t*>(&bv);
      const float2 t = tp_bf16x2_f32(bu[e]);
      sum.x += t.x;
      sum.y += t.y;
    };
    add4(br0);
    if constexpr (WORLD >= 2) add4(br1);
    if constexpr (WORLD >= 3) add4(br2);
    if constexpr (WORLD >= 4) add4(br3);
    const float2 g = tp_bf16x2_f32(gu[e]);
    ob[e] = __floats2bfloat162_rn(fmaf(g.x, sum.x, r.x),
                                  fmaf(g.y, sum.y, r.y));
  }
  residual[off] = ov;
}

void gated_residual_chunk_tp_n(int world, Bf16* residual,
                                const std::vector<const Bf16*>& branches,
                                const Bf16* table, const int* indices, int rows,
                                int dim, int gate_chunk, cudaStream_t s) {
  const int dim8 = dim >> 3;
  dim3 grid((dim8 + 255) / 256, rows);
  const uint4* b0 = reinterpret_cast<const uint4*>(branches[0]);
  const uint4* b1 = branches.size() > 1 ? reinterpret_cast<const uint4*>(branches[1]) : nullptr;
  const uint4* b2 = branches.size() > 2 ? reinterpret_cast<const uint4*>(branches[2]) : nullptr;
  const uint4* b3 = branches.size() > 3 ? reinterpret_cast<const uint4*>(branches[3]) : nullptr;
  if (world == 2) {
    gated_chunk_tp_n_vec8_k<2><<<grid, 256, 0, s>>>(
        reinterpret_cast<uint4*>(residual), b0, b1, b2, b3,
        reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_chunk);
  } else {
    gated_chunk_tp_n_vec8_k<4><<<grid, 256, 0, s>>>(
        reinterpret_cast<uint4*>(residual), b0, b1, b2, b3,
        reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_chunk);
  }
}

// Sum WORLD FP32 row-parallel partials in FP32 and round once to BF16 (matches
// the single-GPU GEMM's single BF16 output rounding far better than summing
// already-rounded BF16 shards).
__global__ void tp_n_reduce_f32_to_bf16_k(Bf16* __restrict__ out,
                                          const float* __restrict__ p0,
                                          const float* __restrict__ p1,
                                          const float* __restrict__ p2,
                                          const float* __restrict__ p3,
                                          int world, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float s = 0.0f;
  if (world >= 1) s += p0[i];
  if (world >= 2) s += p1[i];
  if (world >= 3) s += p2[i];
  if (world >= 4) s += p3[i];
  out[i] = __float2bfloat16(s);
}

void tp_n_reduce_f32_to_bf16(Bf16* out,
                             const std::vector<const float*>& parts, size_t n,
                             cudaStream_t s) {
  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  const float* p0 = parts.size() > 0 ? parts[0] : nullptr;
  const float* p1 = parts.size() > 1 ? parts[1] : nullptr;
  const float* p2 = parts.size() > 2 ? parts[2] : nullptr;
  const float* p3 = parts.size() > 3 ? parts[3] : nullptr;
  tp_n_reduce_f32_to_bf16_k<<<blocks, threads, 0, s>>>(out, p0, p1, p2, p3,
                                                       static_cast<int>(parts.size()), n);
}

}  // namespace

// ---- Generalized TP=N shard loader ----------------------------------------
std::unique_ptr<H3DiT> load_dit_tp_shard(WeightStore& ws, int dev, bool fp8,
                                          int rank, int world) {
  if (!fp8) {
    throw std::runtime_error(
        "H3DiT TP=N currently requires FP8 mode (UMM_H3_FP8=1 / --prec fp8)");
  }
  H3_CUDA_CHECK(cudaSetDevice(dev));
  auto m = std::make_unique<H3DiT>();
  m->fp8 = true;

  if (rank == 0) {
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
        p + "attn.to_q.weight", p + "attn.to_k.weight",
        p + "attn.to_v.weight", rank, world);
    b.to_out_fp8_blk =
        ws.load_fp8_blk128_col_shard(p + "attn.to_out.0.weight", rank, world);
    b.ff_proj_fp8_blk =
        ws.load_fp8_blk128_ff_proj_shard(p + "ff.net.0.proj.weight", rank, world);
    b.ff_down_fp8_blk =
        ws.load_fp8_blk128_col_shard(p + "ff.net.2.weight", rank, world);
    const std::string adaln_p = p + "adaln_proj.linear.";
    b.adaln_fp8_row = ws.load_fp8_rowwise_adaln_shard(
        adaln_p + "weight", rank, world, kDitModality);
    b.adaln_b = ws.load_bf16_adaln_bias_shard(adaln_p + "bias", rank, world,
                                              kDitModality);
    m->blocks.push_back(std::move(b));
  }
  return m;
}

// Runs one rank of the generalized TP=N 50-block body. All pointers are fixed
// device buffers so the whole body captures into one standalone CUDA Graph.
void run_dit_body_tp_n_rank(int rank, int world, H3Runtime& rt,
                             const H3DiT& m, DitWorkspace& my_w,
                             const std::vector<std::unique_ptr<DitWorkspace>>& all_w,
                             std::vector<DeviceBuf>& slots,
                             uint32_t* my_epoch, int Nt, int Ni,
                             const float* cos, const float* sin,
                             const int* tags, bool fp32_red,
                             const DitEditCtx* edit = nullptr) {
  ScopedTpCollective tp_guard(rt);
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  cudaStream_t s = rt.stream;
  constexpr int H = kDitHidden;
  const int kHeadsLocal = kDitHeads / world;
  const int kInnerLocal = kDitInner / world;
  const int kFfnLocal = kDitFfn / world;
  const int kFfnFusedLocal = 2 * kFfnLocal;
  const int rows_per_mod_local = (6 * H) / world;
  const int num_ref = edit ? edit->num_ref : 0;
  const int num_temb = edit ? edit->num_temb : 1;
  const int Ntgt = Ni - num_ref;
  const int S = Nt + Ni;
  const int S_pad = (S + 15) & ~15;
  const size_t adaln_stride = static_cast<size_t>(6) * H * kDitModality;

  tp2_increment_epoch(my_epoch, s);
  compute_max_tag_i32(tags, S, my_w.max_tag.i32(), s);

  std::vector<const Bf16*> attn_branches(world);
  std::vector<const Bf16*> ffn_branches(world);
  std::vector<const float*> attn_f32_branches(world);
  std::vector<const float*> ffn_f32_branches(world);
  for (int q = 0; q < world; ++q) {
    attn_branches[q] = all_w[q]->attn.bf16();
    ffn_branches[q] = all_w[q]->attn_alt.bf16();
    attn_f32_branches[q] = all_w[q]->attn_f32.f32();
    ffn_f32_branches[q] = all_w[q]->attn_f32_alt.f32();
  }
  // AdaLN ping-pong slot output bases for a given layer parity. Each slot holds
  // num_temb contiguous [3 modality groups x 6H] tables.
  const size_t tp_slot_stride =
      static_cast<size_t>(num_temb) * adaln_stride;
  auto adaln_out_ptrs = [&](int slot) {
    std::vector<Bf16*> outs(world);
    for (int q = 0; q < world; ++q)
      outs[q] = all_w[q]->adaln.bf16() +
                static_cast<size_t>(slot) * tp_slot_stride;
    return outs;
  };

  // Layer 0 sharded AdaLN broadcast-written to every rank; barrier 0.
  // Edit projects both timestep rows (target group 0..2, ref group 3..5).
  {
    const DitBlockW& b0 = m.blocks[0];
    for (int tt = 0; tt < num_temb; ++tt) {
      auto outs0 = adaln_out_ptrs(0);
      for (int q = 0; q < world; ++q)
        outs0[q] += static_cast<size_t>(tt) * adaln_stride;
      adaln_gemv_fp8_w8a16_bias_tp_n(
          world, b0.adaln_fp8_row.w.fp8(), b0.adaln_fp8_row.scales.f32(),
          b0.adaln_b.bf16(),
          my_w.temb_bf16.bf16() + static_cast<size_t>(tt) * kDitTimeDim,
          my_w.max_tag.i32(), outs0, rank, rows_per_mod_local, rt.sm_count, s);
    }
  }
  tp_n_barrier(world, rank, slots, my_epoch, 0, s);

  for (int li = 0; li < kDitBlocks; ++li) {
    const DitBlockW& b = m.blocks[li];
    const Bf16* adaln_cur = my_w.adaln.bf16() + (li & 1) * tp_slot_stride;
    const Bf16* adaln_prev =
        my_w.adaln.bf16() + ((li - 1) & 1) * tp_slot_stride;

    if (li == 0) {
      rms_norm_adaln_to_fp8_blk128_tp2(
          my_w.packed.bf16(), b.norm1.bf16(), adaln_cur, tags,
          my_w.act_fp8.fp8(), my_w.act_scales_blk.f32(), S, S_pad, H, 0, 1,
          kDitEps, s);
    } else if (fp32_red) {
      // Previous layer's FFN-down FP32 partials -> one BF16-rounded sum, then
      // the exact single-GPU fused residual+norm1 kernel.
      tp_n_reduce_f32_to_bf16(my_w.attn.bf16(), ffn_f32_branches,
                              static_cast<size_t>(S_pad) * H, s);
      gated_residual_rms_norm_adaln_to_fp8_blk128(
          my_w.packed.bf16(), my_w.attn.bf16(), b.norm1.bf16(), adaln_cur,
          tags, my_w.act_fp8.fp8(), my_w.act_scales_blk.f32(), S, S_pad, H, 5,
          0, 1, kDitEps, s, adaln_prev);
    } else {
      gated_residual_tp_n_rms_norm_adaln_to_fp8(
          world, my_w.packed.bf16(), ffn_branches, b.norm1.bf16(), adaln_cur,
          tags, my_w.act_fp8.fp8(), my_w.act_scales_blk.f32(), S, S_pad, H, 5,
          0, 1, kDitEps, s, adaln_prev);
    }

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

    if (fp32_red) {
      gemm_fp8_blk128_f32(rt, my_w.act_fp8.fp8(), b.to_out_fp8_blk.w.fp8(),
                          my_w.act_scales_blk.f32(),
                          b.to_out_fp8_blk.scales.f32(),
                          my_w.attn_f32.f32(), S_pad, H, kInnerLocal);
    } else {
      gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.to_out_fp8_blk.w.fp8(),
                      my_w.act_scales_blk.f32(),
                      b.to_out_fp8_blk.scales.f32(),
                      my_w.attn.bf16(), S_pad, H, kInnerLocal);
    }
    tp_n_barrier(world, rank, slots, my_epoch, 1 + 2 * li, s);

    if (fp32_red) {
      tp_n_reduce_f32_to_bf16(my_w.attn.bf16(), attn_f32_branches,
                              static_cast<size_t>(S_pad) * H, s);
      gated_residual_rms_norm_adaln_to_fp8_blk128(
          my_w.packed.bf16(), my_w.attn.bf16(), b.norm2.bf16(), adaln_cur,
          tags, my_w.act_fp8.fp8(), my_w.act_scales_blk.f32(), S, S_pad, H, 2,
          3, 4, kDitEps, s);
    } else {
      gated_residual_tp_n_rms_norm_adaln_to_fp8(
          world, my_w.packed.bf16(), attn_branches, b.norm2.bf16(), adaln_cur,
          tags, my_w.act_fp8.fp8(), my_w.act_scales_blk.f32(), S, S_pad, H, 2,
          3, 4, kDitEps, s, nullptr);
    }

    gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.ff_proj_fp8_blk.w.fp8(),
                    my_w.act_scales_blk.f32(), b.ff_proj_fp8_blk.scales.f32(),
                    my_w.fused.bf16(), S_pad, kFfnFusedLocal, H);
    swiglu_fused_to_fp8_blk128(my_w.fused.bf16(), my_w.act_fp8.fp8(),
                                my_w.act_scales_blk.f32(), S, S_pad, kFfnLocal,
                                s);
    if (fp32_red) {
      gemm_fp8_blk128_f32(rt, my_w.act_fp8.fp8(), b.ff_down_fp8_blk.w.fp8(),
                          my_w.act_scales_blk.f32(),
                          b.ff_down_fp8_blk.scales.f32(),
                          my_w.attn_f32_alt.f32(), S_pad, H, kFfnLocal);
    } else {
      gemm_fp8_blk128(rt, my_w.act_fp8.fp8(), b.ff_down_fp8_blk.w.fp8(),
                      my_w.act_scales_blk.f32(),
                      b.ff_down_fp8_blk.scales.f32(),
                      my_w.attn_alt.bf16(), S_pad, H, kFfnLocal);
    }

    if (li + 1 < kDitBlocks) {
      const DitBlockW& bn = m.blocks[li + 1];
      for (int tt = 0; tt < num_temb; ++tt) {
        auto outs_next = adaln_out_ptrs((li + 1) & 1);
        for (int q = 0; q < world; ++q)
          outs_next[q] += static_cast<size_t>(tt) * adaln_stride;
        adaln_gemv_fp8_w8a16_bias_tp_n(
            world, bn.adaln_fp8_row.w.fp8(), bn.adaln_fp8_row.scales.f32(),
            bn.adaln_b.bf16(),
            my_w.temb_bf16.bf16() + static_cast<size_t>(tt) * kDitTimeDim,
            my_w.max_tag.i32(), outs_next, rank, rows_per_mod_local,
            rt.sm_count, s);
      }
    }
    tp_n_barrier(world, rank, slots, my_epoch, 2 + 2 * li, s);
  }

  if (rank == 0) {
    const Bf16* adaln_last =
        my_w.adaln.bf16() + ((kDitBlocks - 1) & 1) * tp_slot_stride;
    if (fp32_red) {
      tp_n_reduce_f32_to_bf16(my_w.attn.bf16(), ffn_f32_branches,
                              static_cast<size_t>(S) * H, s);
      gated_residual_chunk(my_w.packed.bf16(), my_w.attn.bf16(), adaln_last,
                           tags, S, H, 5, s);
    } else {
      gated_residual_chunk_tp_n(world, my_w.packed.bf16(), ffn_branches,
                                adaln_last, tags, S, H, 5, s);
    }
  }
  tp_n_barrier(world, rank, slots, my_epoch, 2 * kDitBlocks + 1, s);

  if (rank == 0) {
    rms_norm_f32mul_bf16(my_w.packed.bf16(), m.norm_out_norm.bf16(),
                         my_w.normed.bf16(), S, H, kDitEps, s);
    gemm_bf16(rt, my_w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
              m.norm_out_lin_b.bf16(), my_w.out_mod.bf16(), 1, 2 * H,
              kDitTimeDim);
    norm_out_modulate_bf16(my_w.packed.bf16(), my_w.normed.bf16(),
                           my_w.out_mod.bf16(), S, H, s);
    bf16_to_f32(my_w.packed.bf16() +
                    static_cast<size_t>(Nt + num_ref) * H,
                my_w.packed_f32.f32(), static_cast<size_t>(Ntgt) * H, s);
  }
}

// ---- DitWorkspaceTp lifecycle ----------------------------------------------
DitWorkspaceTp::~DitWorkspaceTp() {
  reset_graphs();
  if (copy_done) {
    if (!gpus.empty()) cudaSetDevice(gpus[0]);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }
}

void DitWorkspaceTp::reset_graphs(bool count_invalidation, bool keep_warmed) {
  bool had = false;
  for (auto& g : graphs) {
    if (g) {
      had = true;
      // Graph exec is device-independent once instantiated; destroy on any.
      cudaGraphExecDestroy(g);
      g = nullptr;
    }
  }
  if (had && count_invalidation) ++graph_stats.guard_invalidations;
  graph_guard.reset();
  if (!keep_warmed) warmed = false;
  graph_model = nullptr;
  graph_cos = nullptr;
  graph_sin = nullptr;
  graph_tags = nullptr;
}

void DitWorkspaceTp::ensure(const std::vector<int>& devs, int num_txt,
                            int num_img, bool fp8_mode) {
  const int new_world = static_cast<int>(devs.size());
  if (world == new_world && gpus == devs && cap_txt == num_txt &&
      cap_img == num_img) {
    return;
  }
  reset_graphs();
  enable_nvlink_p2p_n(devs);

  if (copy_done) {
    cudaSetDevice(devs[0]);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }

  world = new_world;
  gpus = devs;
  cap_txt = num_txt;
  cap_img = num_img;

  w.clear();
  w.resize(world);
  tags_rep.clear();
  cos_rep.clear();
  sin_rep.clear();
  slots.clear();
  epoch.clear();
  graphs.assign(world, nullptr);
  tags_rep.resize(world);
  cos_rep.resize(world);
  sin_rep.resize(world);
  slots.resize(world);
  epoch.resize(world);

  const int S = num_txt + num_img;
  for (int i = 0; i < world; ++i) {
    H3_CUDA_CHECK(cudaSetDevice(devs[i]));
    w[i] = std::make_unique<DitWorkspace>();
    w[i]->ensure(devs[i], num_txt, num_img, fp8_mode);
    tags_rep[i] = DeviceBuf({S}, DType::kI32);
    cos_rep[i] = DeviceBuf({S, 96}, DType::kF32);
    sin_rep[i] = DeviceBuf({S, 96}, DType::kF32);
    slots[i] = DeviceBuf({world * kTpBarrierSlots}, DType::kI32);
    epoch[i] = DeviceBuf({1}, DType::kI32);
    H3_CUDA_CHECK(cudaMemset(slots[i].data, 0, slots[i].bytes()));
    H3_CUDA_CHECK(cudaMemset(epoch[i].data, 0, epoch[i].bytes()));
  }

  H3_CUDA_CHECK(cudaSetDevice(devs[0]));
  H3_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming));
}

std::unique_ptr<DitTp> load_dit_tp(std::vector<WeightStore*> ws,
                                  const std::vector<int>& gpus, bool fp8) {
  const int world = static_cast<int>(gpus.size());
  if (world != 2 && world != 4)
    throw std::invalid_argument("DitTp supports world_size 2 or 4 only");
  if (static_cast<int>(ws.size()) != world)
    throw std::invalid_argument("load_dit_tp: one WeightStore per rank required");
  enable_nvlink_p2p_n(gpus);
  auto out = std::make_unique<DitTp>();
  out->gpus = gpus;
  out->world = world;
  out->fp8 = fp8;
  out->ranks.resize(world);

  std::vector<std::exception_ptr> ex(world, nullptr);
  std::vector<std::thread> threads;
  threads.reserve(world);
  for (int r = 0; r < world; ++r) {
    threads.emplace_back([&, r]() {
      try {
        out->ranks[r] = load_dit_tp_shard(*ws[r], gpus[r], fp8, r, world);
      } catch (...) {
        ex[r] = std::current_exception();
      }
    });
  }
  for (auto& th : threads) th.join();
  for (auto& e : ex)
    if (e) std::rethrow_exception(e);
  H3_CUDA_CHECK(cudaSetDevice(gpus[0]));
  return out;
}

void dit_forward_tp(std::vector<H3Runtime*> rts, const DitTp& m,
                    const float* image_rows, const Bf16* text_rows,
                    int num_txt, int num_img, const float* temb,
                    const float* cos, const float* sin, const int* tags,
                    int pdd_step, float* velocity, DitWorkspaceTp* ws_ptr,
                    bool reuse_refined_text, uint64_t logic_gen,
                    uint64_t layout_epoch, const DitEditCtx* edit) {
  const int world = m.world;
  if (static_cast<int>(rts.size()) != world)
    throw std::invalid_argument("dit_forward_tp: runtime count != world");
  H3_CUDA_CHECK(cudaSetDevice(rts[0]->device));
  cudaStream_t s0 = rts[0]->stream;
  const int H = kDitHidden, S = num_txt + num_img, Ni = num_img,
            Nt = num_txt;
  const int num_ref = edit ? edit->num_ref : 0;
  const int num_temb = edit ? edit->num_temb : 1;
  const int Ntgt = Ni - num_ref;
  const int* sel = (edit && edit->adaln_idx) ? edit->adaln_idx : tags;

  DitWorkspaceTp local_ws;
  DitWorkspaceTp& w = ws_ptr ? *ws_ptr : local_ws;
  std::vector<int> devs(world);
  for (int i = 0; i < world; ++i) devs[i] = rts[i]->device;
  w.ensure(devs, Nt, Ni, m.fp8);

  // Replicate rotary/tag-selector tables to ranks 1..world-1 when source
  // pointers move. graph_* doubles as the stable pointer-change marker/key.
  const bool tables_dirty =
      (w.graph_cos != cos || w.graph_sin != sin || w.graph_tags != sel);
  if (tables_dirty) {
    for (int q = 1; q < world; ++q) {
      H3_CUDA_CHECK(cudaMemcpyPeerAsync(
          w.tags_rep[q].data, rts[q]->device, sel, rts[0]->device,
          S * sizeof(int), s0));
      H3_CUDA_CHECK(cudaMemcpyPeerAsync(
          w.cos_rep[q].data, rts[q]->device, cos, rts[0]->device,
          static_cast<size_t>(S) * 96 * sizeof(float), s0));
      H3_CUDA_CHECK(cudaMemcpyPeerAsync(
          w.sin_rep[q].data, rts[q]->device, sin, rts[0]->device,
          static_cast<size_t>(S) * 96 * sizeof(float), s0));
    }
  }

  // Rank 0: project + refiner + scatter + SiLU(temb).
  const H3DiT& m0 = *m.ranks[0];
  gemm_f32(*rts[0], image_rows, m0.proj_in_w.f32(), m0.proj_in_b.f32(),
           w.w[0]->img_emb_f32.f32(), Ni, H, kPatchDim);
  f32_to_bf16(w.w[0]->img_emb_f32.f32(), w.w[0]->img_emb.bf16(), Ni * H, s0);

  if (!reuse_refined_text || !ws_ptr) {
    gemm_bf16(*rts[0], text_rows, m0.ctx_w.bf16(), m0.ctx_b.bf16(),
              w.w[0]->txt_emb.bf16(), Nt, H, kDitTextDim);
    for (const DitBlockW& b : m0.refiner)
      refiner_block(*rts[0], b, w.w[0]->txt_emb.bf16(), Nt,
                    w.w[0]->r_normed.bf16(), w.w[0]->r_q.bf16(),
                    w.w[0]->r_k.bf16(), w.w[0]->r_v.bf16(),
                    w.w[0]->r_wide.bf16(), w.w[0]->r_attn.bf16(),
                    w.w[0]->r_fused.bf16(), w.w[0]->r_ff.bf16());
    rms_norm_f32mul_bf16(w.w[0]->txt_emb.bf16(), m0.refiner_final_norm.bf16(),
                         w.w[0]->txt_emb.bf16(), Nt, H, kDitEps, s0);
  }

  scatter2_k<<<(S * H + 255) / 256, 256, 0, s0>>>(
      w.w[0]->packed.bf16(), w.w[0]->txt_emb.bf16(),
      w.w[0]->img_emb.bf16(), Nt, Ni, H);
  H3_CUDA_CHECK(cudaMemcpyAsync(w.w[0]->temb_silu.data, temb,
                                static_cast<size_t>(num_temb) * kDitTimeDim *
                                    sizeof(float),
                                cudaMemcpyDeviceToDevice, s0));
  silu_inplace_f32(w.w[0]->temb_silu.f32(), num_temb * kDitTimeDim, s0);
  f32_to_bf16(w.w[0]->temb_silu.f32(), w.w[0]->temb_bf16.bf16(),
              num_temb * kDitTimeDim, s0);

  // Replicate packed + temb to every peer.
  for (int q = 1; q < world; ++q) {
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.w[q]->packed.data, rts[q]->device, w.w[0]->packed.data,
        rts[0]->device, static_cast<size_t>(S) * H * sizeof(Bf16), s0));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.w[q]->temb_bf16.data, rts[q]->device, w.w[0]->temb_bf16.data,
        rts[0]->device,
        static_cast<size_t>(num_temb) * kDitTimeDim * sizeof(Bf16), s0));
  }
  H3_CUDA_CHECK(cudaEventRecord(w.copy_done, s0));
  for (int q = 1; q < world; ++q) {
    H3_CUDA_CHECK(cudaSetDevice(rts[q]->device));
    H3_CUDA_CHECK(cudaStreamWaitEvent(rts[q]->stream, w.copy_done, 0));
  }

  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_valid = w.graph_guard.is_valid(logic_gen, layout_epoch);
  const bool graphs_ready = [&] {
    for (auto g : w.graphs)
      if (!g) return false;
    return true;
  }();

  auto launch_all = [&] {
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(rts[r]->device));
      H3_CUDA_CHECK(cudaGraphLaunch(w.graphs[r], rts[r]->stream));
    }
  };

  if (can_graph && graphs_ready && guard_valid && w.graph_model == &m &&
      w.graph_cos == cos && w.graph_sin == sin && w.graph_tags == sel &&
      w.graph_fp32_reduce == w.fp32_reduce &&
      w.graph_num_ref == num_ref && w.graph_num_temb == num_temb) {
    ++w.graph_stats.replays;
    launch_all();
  } else if (can_graph && w.warmed) {
    const bool stale_gen = (graphs_ready && !guard_valid);
    w.reset_graphs(/*count_invalidation=*/stale_gen, /*keep_warmed=*/true);
    for (auto* rt : rts) rt->sync();

    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(rts[r]->device));
      cudaGraph_t g = nullptr;
      H3_CUDA_CHECK(cudaStreamBeginCapture(rts[r]->stream,
                                           cudaStreamCaptureModeRelaxed));
      const float* ccos = (r == 0) ? cos : w.cos_rep[r].f32();
      const float* ssin = (r == 0) ? sin : w.sin_rep[r].f32();
      const int* ttags = (r == 0) ? sel : w.tags_rep[r].i32();
      run_dit_body_tp_n_rank(r, world, *rts[r], *m.ranks[r], *w.w[r], w.w,
                             w.slots, w.epoch[r].u32(), Nt, Ni, ccos, ssin,
                             ttags, w.fp32_reduce, edit);
      H3_CUDA_CHECK(cudaStreamEndCapture(rts[r]->stream, &g));
      H3_CUDA_CHECK(cudaGraphInstantiate(&w.graphs[r], g, 0));
      H3_CUDA_CHECK(cudaGraphDestroy(g));
    }
    w.graph_guard.mark_captured(logic_gen, layout_epoch);
    ++w.graph_stats.captures;
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_tags = sel;
    w.graph_fp32_reduce = w.fp32_reduce;
    w.graph_num_ref = num_ref;
    w.graph_num_temb = num_temb;
    launch_all();
  } else {
    std::vector<std::exception_ptr> ex(world, nullptr);
    std::vector<std::thread> threads;
    threads.reserve(world);
    for (int r = 0; r < world; ++r) {
      threads.emplace_back([&, r]() {
        try {
          const float* ccos = (r == 0) ? cos : w.cos_rep[r].f32();
          const float* ssin = (r == 0) ? sin : w.sin_rep[r].f32();
          const int* ttags = (r == 0) ? sel : w.tags_rep[r].i32();
          run_dit_body_tp_n_rank(r, world, *rts[r], *m.ranks[r], *w.w[r], w.w,
                                 w.slots, w.epoch[r].u32(), Nt, Ni, ccos, ssin,
                                 ttags, w.fp32_reduce, edit);
        } catch (...) {
          ex[r] = std::current_exception();
        }
      });
    }
    for (auto& th : threads) th.join();
    for (auto& e : ex)
      if (e) std::rethrow_exception(e);
    if (can_graph) w.warmed = true;
  }

  H3_CUDA_CHECK(cudaSetDevice(rts[0]->device));
  gemm_f32(*rts[0], w.w[0]->packed_f32.f32(), m0.pdd_w[pdd_step].f32(),
           m0.pdd_b[pdd_step].f32(), velocity, Ntgt, kPatchDim, H);
}

}  // namespace umminfer::h3
