// SPDX-License-Identifier: Apache-2.0
#include "video_dit.hpp"

#include "h3/kernels.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace umminfer::h3_video {
namespace {

using namespace umminfer::h3;

constexpr int kFullMhaMaxSeq = 2048;

void refiner_block(H3Runtime& rt, const VideoDitBlockW& b, Bf16* x, int n,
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

// Runs the 50-block DiT body + indexed norm_out + F32 casts for audio/video rows.
// All pointers are fixed device buffers so this function is 100% CUDA Graph safe.
void run_video_dit_body(H3Runtime& rt, const H3VideoDiT& m,
                        VideoDitWorkspace& w, int Nt, int Na, int Nv,
                        int num_t, const float* cos, const float* sin,
                        const int* adaln_indices, const int* ts_indices) {
  cudaStream_t s = rt.stream;
  const int H = kDitHidden;
  const int S = Nt + Na + Nv;
  const int S_pad = (S + 15) & ~15;

  for (int li = 0; li < kDitBlocks; ++li) {
    const VideoDitBlockW& b = m.blocks[li];
    // AdaLN projection: [num_t, 2688] -> [num_t, 6 * H * 3] = [num_t * 3, 6 * H]
    gemm_bf16(rt, w.temb_bf16.bf16(), b.adaln_w.bf16(), b.adaln_b.bf16(),
              w.adaln.bf16(), num_t, 6 * H * kDitModality, kDitTimeDim);
    const Bf16* adaln_t = w.adaln.bf16();

    // Attention branch: fused RMSNorm + AdaLN modulation
    rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm1.bf16(), adaln_t,
                              adaln_indices, w.normed.bf16(), S, H, 0, 1,
                              kDitEps, s);

    if (m.fp8) {
      quantize_fp8_vec128_bf16(w.normed.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), S, S_pad, H, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.qkv_fp8.w.fp8(),
                      w.act_scales.f32(), b.qkv_fp8.scale.f32(),
                      w.qkv_fused.bf16(), S_pad, 3 * kDitInner, H);
    } else {
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr,
                w.qkv_fused.bf16(), S, 3 * kDitInner, H);
    }
    split_qkv_norm_rope_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                             w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                             cos, sin, S, kDitHeads, 96, kDitEps, s);

    if (w.use_full_mha) {
      mha_attn_bf16(rt, w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                    w.attn_wide.bf16(), w.attn_scores_f32.f32(),
                    w.attn_probs_bf16.bf16(), S, kDitHeads, kDitHeadDim, false);
    } else {
      mha_attn_tiled_bf16(rt, w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                          w.attn_wide.bf16(), w.attn_scores_f32.f32(),
                          w.attn_probs_bf16.bf16(), w.attn_acc_f32.f32(),
                          w.attn_tile_out_bf16.bf16(), w.attn_run_max.f32(),
                          w.attn_run_sum.f32(), w.attn_alpha.f32(), S,
                          kDitHeads, kDitHeadDim, w.attn_bq, w.attn_bk);
    }

    if (m.fp8) {
      quantize_fp8_vec128_bf16(w.attn_wide.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), S, S_pad, kDitInner, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.to_out_fp8.w.fp8(),
                      w.act_scales.f32(), b.to_out_fp8.scale.f32(),
                      w.attn.bf16(), S_pad, H, kDitInner);
    } else {
      gemm_bf16(rt, w.attn_wide.bf16(), b.to_out.bf16(), nullptr, w.attn.bf16(),
                S, H, kDitInner);
    }
    gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, adaln_indices,
                         S, H, 2, s);

    // FFN branch: fused RMSNorm + AdaLN modulation
    rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm2.bf16(), adaln_t,
                              adaln_indices, w.normed.bf16(), S, H, 3, 4,
                              kDitEps, s);

    if (m.fp8) {
      quantize_fp8_vec128_bf16(w.normed.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), S, S_pad, H, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                      w.fused.bf16(), S_pad, kDitFfnFused, H);
    } else {
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kDitFfnFused, H);
    }

    swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kDitFfn, s);

    if (m.fp8 && b.ff_down_fp8.w.data) {
      quantize_fp8_vec128_bf16(w.ff.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), S, S_pad, kDitFfn, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                      w.attn.bf16(), S_pad, H, kDitFfn);
    } else {
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn.bf16(), S, H,
                kDitFfn);
    }
    gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t, adaln_indices,
                         S, H, 5, s);
  }

  // ---- Indexed final norm_out + F32 slice casts --------------------------
  rms_norm_f32mul_bf16(w.packed.bf16(), m.norm_out_norm.bf16(), w.normed.bf16(),
                       S, H, kDitEps, s);
  gemm_bf16(rt, w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
            m.norm_out_lin_b.bf16(), w.out_mod.bf16(), num_t, 2 * H,
            kDitTimeDim);
  norm_out_modulate_indexed_bf16(w.packed.bf16(), w.normed.bf16(),
                                 w.out_mod.bf16(), ts_indices, S, H, s);
  bf16_to_f32(w.packed.bf16() + static_cast<size_t>(Nt) * H,
              w.audio_out_f32.f32(), Na * H, s);
  bf16_to_f32(w.packed.bf16() + static_cast<size_t>(Nt + Na) * H,
              w.video_out_f32.f32(), Nv * H, s);
}

}  // namespace

VideoDitWorkspace::~VideoDitWorkspace() { reset_graph(); }

void VideoDitWorkspace::reset_graph() {
  if (body_graph) {
    if (device >= 0) cudaSetDevice(device);
    cudaGraphExecDestroy(body_graph);
    body_graph = nullptr;
  }
  warmed = false;
  graph_model = nullptr;
  graph_cos = nullptr;
  graph_sin = nullptr;
  graph_adaln_idx = nullptr;
  graph_ts_idx = nullptr;
}

void VideoDitWorkspace::ensure(int dev, int num_txt, int num_aud, int num_vid,
                               int num_t, bool fp8_mode) {
  const int S = num_txt + num_aud + num_vid;
  const int S_pad = (S + 15) & ~15;
  const bool want_full = (S <= kFullMhaMaxSeq);
  if (device == dev && cap_txt == num_txt && cap_aud == num_aud &&
      cap_vid == num_vid && cap_num_t == num_t && cap_seq_pad == S_pad &&
      use_full_mha == want_full && fp8 == fp8_mode) {
    return;
  }
  reset_graph();
  H3_CUDA_CHECK(cudaSetDevice(dev));
  device = dev;
  cap_txt = num_txt;
  cap_aud = num_aud;
  cap_vid = num_vid;
  cap_num_t = num_t;
  cap_seq_pad = S_pad;
  use_full_mha = want_full;
  fp8 = fp8_mode;

  const int H = kDitHidden;
  vid_emb_f32 = DeviceBuf({num_vid, H}, DType::kF32);
  vid_emb = DeviceBuf({num_vid, H}, DType::kBF16);
  aud_emb_f32 = DeviceBuf({num_aud, H}, DType::kF32);
  aud_emb = DeviceBuf({num_aud, H}, DType::kBF16);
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
  temb_silu = DeviceBuf({num_t, kDitTimeDim}, DType::kF32);
  temb_bf16 = DeviceBuf({num_t, kDitTimeDim}, DType::kBF16);

  normed = DeviceBuf({S_pad, H}, DType::kBF16);
  q = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  kk = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  vv = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn_wide = DeviceBuf({S_pad, kDitInner}, DType::kBF16);
  attn = DeviceBuf({S_pad, H}, DType::kBF16);
  fused = DeviceBuf({S_pad, kDitFfnFused}, DType::kBF16);
  ff = DeviceBuf({S_pad, kDitFfn}, DType::kBF16);
  adaln = DeviceBuf({num_t, 6 * H * kDitModality}, DType::kBF16);
  out_mod = DeviceBuf({num_t, 2 * H}, DType::kBF16);
  video_out_f32 = DeviceBuf({num_vid, H}, DType::kF32);
  audio_out_f32 = DeviceBuf({num_aud, H}, DType::kF32);

  qkv_fused = DeviceBuf({S_pad, 3 * kDitInner}, DType::kBF16);

  if (want_full) {
    attn_scores_f32 = DeviceBuf({kDitHeads, S, S}, DType::kF32);
    attn_probs_bf16 = DeviceBuf({kDitHeads, S, S}, DType::kBF16);
    attn_acc_f32 = DeviceBuf();
    attn_tile_out_bf16 = DeviceBuf();
    attn_run_max = DeviceBuf();
    attn_run_sum = DeviceBuf();
    attn_alpha = DeviceBuf();
  } else {
    attn_bq = 512;
    attn_bk = 1024;
    attn_scores_f32 = DeviceBuf({kDitHeads, attn_bq, attn_bk}, DType::kF32);
    attn_probs_bf16 = DeviceBuf({kDitHeads, attn_bq, attn_bk}, DType::kBF16);
    attn_acc_f32 = DeviceBuf({attn_bq, kDitInner}, DType::kF32);
    attn_tile_out_bf16 = DeviceBuf({attn_bq, kDitInner}, DType::kBF16);
    attn_run_max = DeviceBuf({kDitHeads, attn_bq}, DType::kF32);
    attn_run_sum = DeviceBuf({kDitHeads, attn_bq}, DType::kF32);
    attn_alpha = DeviceBuf({kDitHeads, attn_bq}, DType::kF32);
  }

  if (fp8_mode) {
    const int max_in_cols = std::max({H, kDitInner, kDitFfn});
    act_fp8 = DeviceBuf({S_pad, max_in_cols}, DType::kFP8);
    act_scales = DeviceBuf({max_in_cols / 128, S_pad}, DType::kF32);
  } else {
    act_fp8 = DeviceBuf();
    act_scales = DeviceBuf();
  }
}

std::unique_ptr<H3VideoDiT> load_video_dit(WeightStore& ws, bool fp8) {
  auto m = std::make_unique<H3VideoDiT>();
  m->fp8 = fp8;

  // F32 I/O & time MLP globals.
  m->proj_in_w = ws.load_f32("proj_in.weight");
  m->proj_in_b = ws.load_f32("proj_in.bias");
  m->audio_proj_in_w = ws.load_f32("audio_proj_in.weight");
  m->audio_proj_in_b = ws.load_f32("audio_proj_in.bias");
  m->time_l1_w = ws.load_f32("time_embedder.linear_1.weight");
  m->time_l1_b = ws.load_f32("time_embedder.linear_1.bias");
  m->time_l2_w = ws.load_f32("time_embedder.linear_2.weight");
  m->time_l2_b = ws.load_f32("time_embedder.linear_2.bias");
  m->proj_out_w = ws.load_f32("proj_out.weight");
  m->proj_out_b = ws.load_f32("proj_out.bias");
  m->audio_proj_out_w = ws.load_f32("audio_proj_out.weight");
  m->audio_proj_out_b = ws.load_f32("audio_proj_out.bias");

  // BF16 globals.
  m->ctx_w = ws.load_bf16("context_embedder.weight");
  m->ctx_b = ws.load_bf16("context_embedder.bias");
  m->norm_out_norm = ws.load_bf16("norm_out.norm.weight");
  m->norm_out_lin_w = ws.load_bf16("norm_out.linear.weight");
  m->norm_out_lin_b = ws.load_bf16("norm_out.linear.bias");
  m->refiner_final_norm = ws.load_bf16("token_refiner.final_norm.weight");

  auto quantize_weight_vec128 = [](const DeviceBuf& bf16_w, int out_rows,
                                   int in_cols) -> Fp8ChannelWeight {
    Fp8ChannelWeight fw;
    fw.w = DeviceBuf({out_rows, in_cols}, DType::kFP8);
    fw.scale = DeviceBuf({in_cols / 128, out_rows}, DType::kF32);
    quantize_fp8_vec128_bf16(bf16_w.bf16(), fw.w.fp8(), fw.scale.f32(),
                             out_rows, out_rows, in_cols, nullptr);
    H3_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return fw;
  };

  auto load_block = [&](const std::string& p, bool quantize_fp8,
                        bool fuse_qkv_bf16) {
    VideoDitBlockW b;
    b.norm1 = ws.load_bf16(p + "norm1.weight");
    b.norm2 = ws.load_bf16(p + "norm2.weight");
    b.norm_q = ws.load_bf16(p + "attn.norm_q.weight");
    b.norm_k = ws.load_bf16(p + "attn.norm_k.weight");
    if (quantize_fp8) {
      DeviceBuf wq = ws.load_bf16(p + "attn.to_q.weight");
      DeviceBuf wk = ws.load_bf16(p + "attn.to_k.weight");
      DeviceBuf wv = ws.load_bf16(p + "attn.to_v.weight");
      DeviceBuf qkv_tmp({3 * kDitInner, kDitHidden}, DType::kBF16);
      const size_t slice_bytes =
          static_cast<size_t>(kDitInner) * kDitHidden * sizeof(Bf16);
      H3_CUDA_CHECK(cudaMemcpy(qkv_tmp.bf16(), wq.bf16(), slice_bytes,
                               cudaMemcpyDeviceToDevice));
      H3_CUDA_CHECK(cudaMemcpy(
          qkv_tmp.bf16() + static_cast<size_t>(kDitInner) * kDitHidden,
          wk.bf16(), slice_bytes, cudaMemcpyDeviceToDevice));
      H3_CUDA_CHECK(cudaMemcpy(
          qkv_tmp.bf16() + static_cast<size_t>(2 * kDitInner) * kDitHidden,
          wv.bf16(), slice_bytes, cudaMemcpyDeviceToDevice));
      b.qkv_fp8 =
          quantize_weight_vec128(qkv_tmp, 3 * kDitInner, kDitHidden);

      DeviceBuf wout = ws.load_bf16(p + "attn.to_out.0.weight");
      b.to_out_fp8 = quantize_weight_vec128(wout, kDitHidden, kDitInner);

      DeviceBuf wffp = ws.load_bf16(p + "ff.net.0.proj.weight");
      b.ff_proj_fp8 =
          quantize_weight_vec128(wffp, kDitFfnFused, kDitHidden);

      DeviceBuf wffd = ws.load_bf16(p + "ff.net.2.weight");
      b.ff_down_fp8 = quantize_weight_vec128(wffd, kDitHidden, kDitFfn);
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
        H3_CUDA_CHECK(cudaMemcpy(
            b.qkv_w.bf16() + static_cast<size_t>(kDitInner) * kDitHidden,
            wk.bf16(), slice_bytes, cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(
            b.qkv_w.bf16() + static_cast<size_t>(2 * kDitInner) * kDitHidden,
            wv.bf16(), slice_bytes, cudaMemcpyDeviceToDevice));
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
    m->refiner.push_back(load_block(
        "token_refiner.refiner_blocks." + std::to_string(i) + ".", false,
        false));
  }
  for (int i = 0; i < kDitBlocks; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    VideoDitBlockW b = load_block(p, fp8, !fp8);
    b.adaln_w = ws.load_bf16(p + "adaln_proj.linear.weight");
    b.adaln_b = ws.load_bf16(p + "adaln_proj.linear.bias");
    m->blocks.push_back(std::move(b));
  }
  return m;
}

void video_dit_refine_text(H3Runtime& rt, const H3VideoDiT& m,
                           const Bf16* text_rows, int num_txt,
                           Bf16* refined_text_out, VideoDitWorkspace& w) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  gemm_bf16(rt, text_rows, m.ctx_w.bf16(), m.ctx_b.bf16(), refined_text_out,
            num_txt, kDitHidden, kDitTextDim);
  for (const VideoDitBlockW& b : m.refiner) {
    refiner_block(rt, b, refined_text_out, num_txt, w.r_normed.bf16(),
                  w.r_q.bf16(), w.r_k.bf16(), w.r_v.bf16(), w.r_wide.bf16(),
                  w.r_attn.bf16(), w.r_fused.bf16(), w.r_ff.bf16());
  }
  rms_norm_f32mul_bf16(refined_text_out, m.refiner_final_norm.bf16(),
                       refined_text_out, num_txt, kDitHidden, kDitEps,
                       rt.stream);
}

void video_dit_time_embed(H3Runtime& rt, const H3VideoDiT& m,
                          const float* sin_emb_dev, int num_t,
                          float* temb_hidden_dev, float* temb_out_dev) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  gemm_f32(rt, sin_emb_dev, m.time_l1_w.f32(), m.time_l1_b.f32(),
           temb_hidden_dev, num_t, kDitTimeHidden, kDitFreqDim);
  silu_inplace_f32(temb_hidden_dev, num_t * kDitTimeHidden, rt.stream);
  gemm_f32(rt, temb_hidden_dev, m.time_l2_w.f32(), m.time_l2_b.f32(),
           temb_out_dev, num_t, kDitTimeDim, kDitTimeHidden);
}

void video_dit_forward(H3Runtime& rt, const H3VideoDiT& m,
                       const float* video_rows, const float* audio_rows,
                       const Bf16* refined_text, int num_txt, int num_aud,
                       int num_vid, const float* temb, int num_t,
                       const float* cos, const float* sin,
                       const int* adaln_indices, const int* ts_indices,
                       float* video_vel_out, float* audio_vel_out,
                       VideoDitWorkspace* ws_ptr) {
  cudaStream_t s = rt.stream;
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  const int H = kDitHidden;

  VideoDitWorkspace local_ws;
  VideoDitWorkspace& w = ws_ptr ? *ws_ptr : local_ws;
  w.ensure(rt.device, num_txt, num_aud, num_vid, num_t, m.fp8);

  // 1. Project video & audio modalities in FP32 -> BF16
  gemm_f32(rt, video_rows, m.proj_in_w.f32(), m.proj_in_b.f32(),
           w.vid_emb_f32.f32(), num_vid, H, kVideoPatchDim);
  f32_to_bf16(w.vid_emb_f32.f32(), w.vid_emb.bf16(), num_vid * H, s);

  gemm_f32(rt, audio_rows, m.audio_proj_in_w.f32(), m.audio_proj_in_b.f32(),
           w.aud_emb_f32.f32(), num_aud, H, kAudioLatentChannels);
  f32_to_bf16(w.aud_emb_f32.f32(), w.aud_emb.bf16(), num_aud * H, s);

  // 2. Pack [text | audio | video] + shared F32 SiLU(temb) -> BF16
  scatter3_bf16(w.packed.bf16(), refined_text, w.aud_emb.bf16(),
                w.vid_emb.bf16(), num_txt, num_aud, num_vid, H, s);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      w.temb_silu.data, temb,
      static_cast<size_t>(num_t) * kDitTimeDim * sizeof(float),
      cudaMemcpyDeviceToDevice, s));
  silu_inplace_f32(w.temb_silu.f32(), num_t * kDitTimeDim, s);
  f32_to_bf16(w.temb_silu.f32(), w.temb_bf16.bf16(), num_t * kDitTimeDim, s);

  // 3. 50-block DiT stack + indexed norm_out (with CUDA Graph caching)
  const bool can_graph = (ws_ptr != nullptr);
  if (can_graph && w.body_graph && w.graph_model == &m && w.graph_cos == cos &&
      w.graph_sin == sin && w.graph_adaln_idx == adaln_indices &&
      w.graph_ts_idx == ts_indices) {
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else if (can_graph && w.warmed) {
    w.reset_graph();
    w.warmed = true;
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_video_dit_body(rt, m, w, num_txt, num_aud, num_vid, num_t, cos, sin,
                       adaln_indices, ts_indices);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_adaln_idx = adaln_indices;
    w.graph_ts_idx = ts_indices;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else {
    run_video_dit_body(rt, m, w, num_txt, num_aud, num_vid, num_t, cos, sin,
                       adaln_indices, ts_indices);
    if (can_graph) w.warmed = true;
  }

  // 4. F32 output heads for video and audio rows
  gemm_f32(rt, w.video_out_f32.f32(), m.proj_out_w.f32(), m.proj_out_b.f32(),
           video_vel_out, num_vid, kVideoPatchDim, H);
  gemm_f32(rt, w.audio_out_f32.f32(), m.audio_proj_out_w.f32(),
           m.audio_proj_out_b.f32(), audio_vel_out, num_aud,
           kAudioLatentChannels, H);
}

}  // namespace umminfer::h3_video
