// SPDX-License-Identifier: Apache-2.0
#include "video_dit.hpp"

#include "h3/kernels.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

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

  const int adaln_out_dim = 6 * H * kDitModality;
  Bf16* adaln_bufs[2] = {w.adaln.bf16(), w.adaln_alt.bf16()};

  if (m.fp8) {
    // Prime layer 0 AdaLN + fused RMSNorm + AdaLN + 1x128 FP8 quant
    const VideoDitBlockW& b0 = m.blocks[0];
    adaln_gemv_fp8_w8a16_multi_t_bias(
        b0.adaln_fp8_row.w.fp8(), b0.adaln_fp8_row.scales.f32(),
        b0.adaln_b.bf16(), w.temb_bf16.bf16(), adaln_bufs[0], num_t,
        adaln_out_dim, kDitTimeDim, rt.sm_count, s);
    rms_norm_adaln_quant_fp8_vec128(
        w.packed.bf16(), b0.norm1.bf16(), adaln_bufs[0], adaln_indices,
        w.act_fp8.fp8(), w.act_scales.f32(), S, S_pad, H, 0, 1, kDitEps, s);

    for (int li = 0; li < kDitBlocks; ++li) {
      const VideoDitBlockW& b = m.blocks[li];
      const Bf16* adaln_t = adaln_bufs[li & 1];

      // Attention branch: VEC128 FP8 QKV -> coalesced warp-shuffle RoPE ->
      // Hopper SM90a WGMMA FA3 + inline VEC128 FP8 -> to_out FP8 GEMM.
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.qkv_fp8.w.fp8(),
                      w.act_scales.f32(), b.qkv_fp8.scale.f32(),
                      w.qkv_fused.bf16(), S_pad, 3 * kDitInner, H);
      split_qkv_norm_rope_vec_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                                   w.vv.bf16(), b.norm_q.bf16(),
                                   b.norm_k.bf16(), cos, sin, S, kDitHeads, 96,
                                   kDitEps, s);
      flash_attn_sm90_d128_fp8_vec128(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                                      w.act_fp8.fp8(), w.act_scales.f32(), S,
                                      S_pad, kDitHeads, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.to_out_fp8.w.fp8(),
                      w.act_scales.f32(), b.to_out_fp8.scale.f32(),
                      w.attn.bf16(), S_pad, H, kDitInner);

      // Fused Attn gated residual + FFN RMSNorm + AdaLN + 1x128 FP8 quant!
      gated_residual_next_rms_norm_adaln_fp8_vec128(
          w.packed.bf16(), w.attn.bf16(), adaln_t, 2, b.norm2.bf16(), adaln_t,
          3, 4, adaln_indices, w.act_fp8.fp8(), w.act_scales.f32(), S, S_pad, H,
          kDitEps, s);

      // FFN branch: ff_proj FP8 -> coalesced SwiGLU+FP8 -> ff_down FP8
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                      w.fused.bf16(), S_pad, kDitFfnFused, H);
      swiglu_quant_fp8_vec128_bf16(w.fused.bf16(), w.act_fp8.fp8(),
                                   w.act_scales.f32(), S, S_pad, kDitFfn, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                      w.attn.bf16(), S_pad, H, kDitFfn);

      if (li + 1 < kDitBlocks) {
        // Compute next block's AdaLN into alt buffer, then fuse prev FFN gated
        // residual + next norm1 + next AdaLN + 1x128 FP8 quant in 1 pass!
        const VideoDitBlockW& b_next = m.blocks[li + 1];
        Bf16* adaln_nxt = adaln_bufs[(li + 1) & 1];
        adaln_gemv_fp8_w8a16_multi_t_bias(
            b_next.adaln_fp8_row.w.fp8(), b_next.adaln_fp8_row.scales.f32(),
            b_next.adaln_b.bf16(), w.temb_bf16.bf16(), adaln_nxt, num_t,
            adaln_out_dim, kDitTimeDim, rt.sm_count, s);
        gated_residual_next_rms_norm_adaln_fp8_vec128(
            w.packed.bf16(), w.attn.bf16(), adaln_t, 5, b_next.norm1.bf16(),
            adaln_nxt, 0, 1, adaln_indices, w.act_fp8.fp8(), w.act_scales.f32(),
            S, S_pad, H, kDitEps, s);
      } else {
        gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t,
                             adaln_indices, S, H, 5, s);
      }
    }
  } else {
    for (int li = 0; li < kDitBlocks; ++li) {
      const VideoDitBlockW& b = m.blocks[li];
      gemm_bf16(rt, w.temb_bf16.bf16(), b.adaln_w.bf16(), b.adaln_b.bf16(),
                w.adaln.bf16(), num_t, adaln_out_dim, kDitTimeDim);
      const Bf16* adaln_t = w.adaln.bf16();

      rms_norm_adaln_chunk_bf16(w.packed.bf16(), b.norm1.bf16(), adaln_t,
                                adaln_indices, w.normed.bf16(), S, H, 0, 1,
                                kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr,
                w.qkv_fused.bf16(), S, 3 * kDitInner, H);
      split_qkv_norm_rope_vec_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                                   w.vv.bf16(), b.norm_q.bf16(),
                                   b.norm_k.bf16(), cos, sin, S, kDitHeads, 96,
                                   kDitEps, s);
      flash_attn_sm90_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                           w.attn_wide.bf16(), S, kDitHeads, kDitHeadDim, s);
      gemm_bf16(rt, w.attn_wide.bf16(), b.to_out.bf16(), nullptr, w.attn.bf16(),
                S, H, kDitInner);
      gated_residual_rms_norm_adaln_bf16(w.packed.bf16(), w.attn.bf16(),
                                         b.norm2.bf16(), adaln_t, adaln_indices,
                                         w.normed.bf16(), S, H, 2, 3, 4,
                                         kDitEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kDitFfnFused, H);
      swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kDitFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn.bf16(), S, H,
                kDitFfn);
      gated_residual_chunk(w.packed.bf16(), w.attn.bf16(), adaln_t,
                           adaln_indices, S, H, 5, s);
    }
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

constexpr int kTp2P2pFlags = 2 * kDitBlocks + 2;  // 102 flags (0..100 used)

void enable_nvlink_p2p(int dev0, int dev1) {
  int can01 = 0, can10 = 0;
  H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
  H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
  if (!can01 || !can10) {
    throw std::runtime_error(
        "TP=2 requires NVLink/P2P access between GPUs " + std::to_string(dev0) +
        " and " + std::to_string(dev1));
  }
  H3_CUDA_CHECK(cudaSetDevice(dev0));
  cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
  if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) {
    H3_CUDA_CHECK(e0);
  }
  if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

  H3_CUDA_CHECK(cudaSetDevice(dev1));
  cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
  if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) {
    H3_CUDA_CHECK(e1);
  }
  if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
}

// Runs one rank's half of the 50-block TP=2 DiT body (100% CUDA Graph safe!).
void run_video_dit_body_tp2_rank(
    H3Runtime& rt, const H3VideoDiT& m, VideoDitWorkspace& w,
    VideoDitWorkspace& peer_w, int rank, int Nt, int Na, int Nv, int num_t,
    const float* cos, const float* sin, const int* adaln_indices,
    const int* ts_indices) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  cudaStream_t s = rt.stream;
  const int H = kDitHidden;
  const int S = Nt + Na + Nv;
  const int S_pad = (S + 15) & ~15;
  const int heads_tp = kDitHeads / 2;   // 28
  const int inner_tp = kDitInner / 2;   // 3584
  const int ffn_tp = kDitFfn / 2;       // 7168
  const int adaln_full = 6 * H * kDitModality;
  const int adaln_tp = adaln_full / 2;  // 48384
  const int adaln_off = rank * adaln_tp;

  Bf16* local_adaln[2] = {w.adaln.bf16(), w.adaln_alt.bf16()};
  Bf16* peer_adaln[2] = {peer_w.adaln.bf16(), peer_w.adaln_alt.bf16()};
  Bf16* local_attn[2] = {w.attn.bf16(), w.attn_alt.bf16()};
  Bf16* peer_attn[2] = {peer_w.attn.bf16(), peer_w.attn_alt.bf16()};
  int* local_flags = w.p2p_flags.i32();
  int* peer_flags = peer_w.p2p_flags.i32();

  // Prime layer 0 split AdaLN + P2P barrier 0 + norm1/AdaLN/FP8 quant
  const VideoDitBlockW& b0 = m.blocks[0];
  adaln_gemv_fp8_w8a16_tp2_dual_write(
      b0.adaln_fp8_row.w.fp8(), b0.adaln_fp8_row.scales.f32(),
      b0.adaln_b.bf16(), w.temb_bf16.bf16(), local_adaln[0], peer_adaln[0],
      num_t, adaln_tp, adaln_off, adaln_full, rt.sm_count, s);
  p2p_signal_and_wait(local_flags + 0, peer_flags + 0, s);
  rms_norm_adaln_quant_fp8_vec128(w.packed.bf16(), b0.norm1.bf16(),
                                  local_adaln[0], adaln_indices,
                                  w.act_fp8.fp8(), w.act_scales.f32(), S, S_pad,
                                  H, 0, 1, kDitEps, s);

  for (int li = 0; li < kDitBlocks; ++li) {
    const VideoDitBlockW& b = m.blocks[li];
    const Bf16* adaln_cur = local_adaln[li & 1];

    // Column-parallel QKV -> 28-head RoPE -> 28-head WGMMA FA3+FP8 ->
    // Row-parallel to_out into local_attn[0].
    gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.qkv_fp8.w.fp8(), w.act_scales.f32(),
                    b.qkv_fp8.scale.f32(), w.qkv_fused.bf16(), S_pad,
                    3 * inner_tp, H);
    split_qkv_norm_rope_vec_bf16(w.qkv_fused.bf16(), w.q.bf16(), w.kk.bf16(),
                                 w.vv.bf16(), b.norm_q.bf16(), b.norm_k.bf16(),
                                 cos, sin, S, heads_tp, 96, kDitEps, s);
    flash_attn_sm90_d128_fp8_vec128(w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
                                    w.act_fp8.fp8(), w.act_scales.f32(), S,
                                    S_pad, heads_tp, s);
    gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.to_out_fp8.w.fp8(),
                    w.act_scales.f32(), b.to_out_fp8.scale.f32(), local_attn[0],
                    S_pad, H, inner_tp);

    // P2P barrier + fused all-reduce + Attn residual + FFN norm2 + AdaLN + FP8!
    const int f_attn = 1 + 2 * li;
    p2p_signal_and_wait(local_flags + f_attn, peer_flags + f_attn, s);
    gated_residual_p2p_next_rms_norm_adaln_fp8_vec128(
        w.packed.bf16(), local_attn[0], peer_attn[0], adaln_cur, 2,
        b.norm2.bf16(), adaln_cur, 3, 4, adaln_indices, w.act_fp8.fp8(),
        w.act_scales.f32(), S, S_pad, H, kDitEps, s);

    // Column-parallel ff_proj -> SwiGLU+FP8 (7168) -> Row-parallel ff_down into
    // local_attn[1].
    gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                    w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                    w.fused.bf16(), S_pad, 2 * ffn_tp, H);
    swiglu_quant_fp8_vec128_bf16(w.fused.bf16(), w.act_fp8.fp8(),
                                 w.act_scales.f32(), S, S_pad, ffn_tp, s);
    gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                    w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                    local_attn[1], S_pad, H, ffn_tp);

    const int f_ffn = 2 + 2 * li;
    if (li + 1 < kDitBlocks) {
      // Compute half of next layer's AdaLN with dual NVLink write BEFORE the
      // FFN barrier so ONE barrier synchronizes both attn_alt AND adaln_nxt!
      const VideoDitBlockW& b_next = m.blocks[li + 1];
      Bf16* l_nxt = local_adaln[(li + 1) & 1];
      Bf16* p_nxt = peer_adaln[(li + 1) & 1];
      adaln_gemv_fp8_w8a16_tp2_dual_write(
          b_next.adaln_fp8_row.w.fp8(), b_next.adaln_fp8_row.scales.f32(),
          b_next.adaln_b.bf16(), w.temb_bf16.bf16(), l_nxt, p_nxt, num_t,
          adaln_tp, adaln_off, adaln_full, rt.sm_count, s);
      p2p_signal_and_wait(local_flags + f_ffn, peer_flags + f_ffn, s);
      gated_residual_p2p_next_rms_norm_adaln_fp8_vec128(
          w.packed.bf16(), local_attn[1], peer_attn[1], adaln_cur, 5,
          b_next.norm1.bf16(), l_nxt, 0, 1, adaln_indices, w.act_fp8.fp8(),
          w.act_scales.f32(), S, S_pad, H, kDitEps, s);
    } else {
      p2p_signal_and_wait(local_flags + f_ffn, peer_flags + f_ffn, s);
      if (rank == 0) {
        gated_residual_p2p_chunk_bf16(w.packed.bf16(), local_attn[1],
                                      peer_attn[1], adaln_cur, adaln_indices, S,
                                      H, 5, s);
      }
    }
  }

  if (rank == 0) {
    rms_norm_f32mul_bf16(w.packed.bf16(), m.norm_out_norm.bf16(),
                         w.normed.bf16(), S, H, kDitEps, s);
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
}

}  // namespace

VideoDitWorkspace::~VideoDitWorkspace() {
  reset_graph();
  if (sync_ev) {
    if (device >= 0) cudaSetDevice(device);
    cudaEventDestroy(sync_ev);
    sync_ev = nullptr;
  }
}

void VideoDitWorkspace::reset_graph(bool count_invalidation,
                                    bool preserve_warmed) {
  const bool had_graph = (body_graph != nullptr) || graph_guard.captured;
  if (body_graph) {
    if (device >= 0) cudaSetDevice(device);
    cudaGraphExecDestroy(body_graph);
    body_graph = nullptr;
  }
  if (count_invalidation && had_graph) {
    ++graph_guard_stats.guard_invalidations;
  }
  graph_guard.reset();
  if (!preserve_warmed) warmed = false;
  graph_model = nullptr;
  graph_cos = nullptr;
  graph_sin = nullptr;
  graph_adaln_idx = nullptr;
  graph_ts_idx = nullptr;
  graph_peer_ws = nullptr;
}

void VideoDitWorkspace::ensure(int dev, int num_txt, int num_aud, int num_vid,
                               int num_t, bool fp8_mode, int tp_size) {
  const int S = num_txt + num_aud + num_vid;
  const int S_pad = (S + 15) & ~15;
  const bool want_full = (S <= kFullMhaMaxSeq);
  if (device == dev && cap_txt == num_txt && cap_aud == num_aud &&
      cap_vid == num_vid && cap_num_t == num_t && cap_seq_pad == S_pad &&
      cap_tp_size == tp_size && use_full_mha == want_full && fp8 == fp8_mode) {
    return;
  }
  reset_graph();
  if (sync_ev) {
    if (device >= 0) cudaSetDevice(device);
    cudaEventDestroy(sync_ev);
    sync_ev = nullptr;
  }
  H3_CUDA_CHECK(cudaSetDevice(dev));
  device = dev;
  cap_txt = num_txt;
  cap_aud = num_aud;
  cap_vid = num_vid;
  cap_num_t = num_t;
  cap_seq_pad = S_pad;
  cap_tp_size = tp_size;
  use_full_mha = want_full;
  fp8 = fp8_mode;

  const int H = kDitHidden;
  const int inner_tp = kDitInner / tp_size;
  const int ffn_tp = kDitFfn / tp_size;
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
  q = DeviceBuf({S_pad, inner_tp}, DType::kBF16);
  kk = DeviceBuf({S_pad, inner_tp}, DType::kBF16);
  vv = DeviceBuf({S_pad, inner_tp}, DType::kBF16);
  attn_wide = fp8_mode ? DeviceBuf() : DeviceBuf({S_pad, inner_tp}, DType::kBF16);
  attn = DeviceBuf({S_pad, H}, DType::kBF16);
  attn_alt =
      (tp_size > 1) ? DeviceBuf({S_pad, H}, DType::kBF16) : DeviceBuf();
  fused = DeviceBuf({S_pad, 2 * ffn_tp}, DType::kBF16);
  ff = fp8_mode ? DeviceBuf() : DeviceBuf({S_pad, ffn_tp}, DType::kBF16);
  adaln = DeviceBuf({num_t, 6 * H * kDitModality}, DType::kBF16);
  adaln_alt =
      fp8_mode ? DeviceBuf({num_t, 6 * H * kDitModality}, DType::kBF16)
               : DeviceBuf();
  out_mod = DeviceBuf({num_t, 2 * H}, DType::kBF16);
  video_out_f32 = DeviceBuf({num_vid, H}, DType::kF32);
  audio_out_f32 = DeviceBuf({num_aud, H}, DType::kF32);

  qkv_fused = DeviceBuf({S_pad, 3 * inner_tp}, DType::kBF16);

  if (tp_size > 1) {
    p2p_flags = DeviceBuf({kTp2P2pFlags}, DType::kI32);
    p2p_flags.zeros_();
    H3_CUDA_CHECK(cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming));
  } else {
    p2p_flags = DeviceBuf();
  }

  // Hopper SM90a WGMMA FA3 needs zero S^2 HBM scratch buffers.
  attn_scores_f32 = DeviceBuf();
  attn_probs_bf16 = DeviceBuf();
  attn_acc_f32 = DeviceBuf();
  attn_tile_out_bf16 = DeviceBuf();
  attn_run_max = DeviceBuf();
  attn_run_sum = DeviceBuf();
  attn_alpha = DeviceBuf();

  if (fp8_mode) {
    const int max_in_cols = std::max({H, inner_tp, ffn_tp});
    act_fp8 = DeviceBuf({S_pad, max_in_cols}, DType::kFP8);
    act_scales = DeviceBuf({max_in_cols / 128, S_pad}, DType::kF32);
  } else {
    act_fp8 = DeviceBuf();
    act_scales = DeviceBuf();
  }
}

std::unique_ptr<H3VideoDiT> load_video_dit(WeightStore& ws, bool fp8,
                                         int tp_rank, int tp_size) {
  auto m = std::make_unique<H3VideoDiT>();
  const bool use_fp8 = fp8 && has_fp8_vec128_support();
  if (tp_size != 1 && tp_size != 2) {
    throw std::invalid_argument("H3VideoDiT tp_size must be 1 or 2");
  }
  if (tp_size == 2 && !use_fp8) {
    throw std::runtime_error("H3VideoDiT TP=2 requires FP8 VEC128 support");
  }
  m->fp8 = use_fp8;
  m->tp_rank = tp_rank;
  m->tp_size = tp_size;

  // F32 I/O & time MLP globals (needed on rank 0; skip on rank 1 to save VRAM).
  if (tp_rank == 0) {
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
  }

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
                        bool fuse_qkv_bf16, int blk_tp_rank, int blk_tp_size) {
    VideoDitBlockW b;
    b.norm1 = ws.load_bf16(p + "norm1.weight");
    b.norm2 = ws.load_bf16(p + "norm2.weight");
    b.norm_q = ws.load_bf16(p + "attn.norm_q.weight");
    b.norm_k = ws.load_bf16(p + "attn.norm_k.weight");
    if (quantize_fp8 && blk_tp_size == 2) {
      const int inner_tp = kDitInner / 2;  // 3584
      const int ffn_tp = kDitFfn / 2;      // 7168
      const size_t qkv_row_off =
          static_cast<size_t>(blk_tp_rank) * inner_tp * kDitHidden;
      const size_t qkv_slice_bytes =
          static_cast<size_t>(inner_tp) * kDitHidden * sizeof(Bf16);
      {
        DeviceBuf wq = ws.load_bf16(p + "attn.to_q.weight");
        DeviceBuf wk = ws.load_bf16(p + "attn.to_k.weight");
        DeviceBuf wv = ws.load_bf16(p + "attn.to_v.weight");
        DeviceBuf qkv_tmp({3 * inner_tp, kDitHidden}, DType::kBF16);
        H3_CUDA_CHECK(cudaMemcpy(qkv_tmp.bf16(), wq.bf16() + qkv_row_off,
                                 qkv_slice_bytes, cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(
            qkv_tmp.bf16() + static_cast<size_t>(inner_tp) * kDitHidden,
            wk.bf16() + qkv_row_off, qkv_slice_bytes,
            cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(
            qkv_tmp.bf16() + static_cast<size_t>(2 * inner_tp) * kDitHidden,
            wv.bf16() + qkv_row_off, qkv_slice_bytes,
            cudaMemcpyDeviceToDevice));
        b.qkv_fp8 =
            quantize_weight_vec128(qkv_tmp, 3 * inner_tp, kDitHidden);
      }
      {
        DeviceBuf wout = ws.load_bf16(p + "attn.to_out.0.weight");
        DeviceBuf out_tmp({kDitHidden, inner_tp}, DType::kBF16);
        H3_CUDA_CHECK(cudaMemcpy2D(
            out_tmp.bf16(), inner_tp * sizeof(Bf16),
            wout.bf16() + blk_tp_rank * inner_tp, kDitInner * sizeof(Bf16),
            inner_tp * sizeof(Bf16), kDitHidden, cudaMemcpyDeviceToDevice));
        b.to_out_fp8 = quantize_weight_vec128(out_tmp, kDitHidden, inner_tp);
      }
      {
        // Diffusers ff.net.0.proj is [up(14336); gate(14336)] x 5376.
        DeviceBuf wffp = ws.load_bf16(p + "ff.net.0.proj.weight");
        DeviceBuf ffp_tmp({2 * ffn_tp, kDitHidden}, DType::kBF16);
        const size_t half_bytes =
            static_cast<size_t>(ffn_tp) * kDitHidden * sizeof(Bf16);
        H3_CUDA_CHECK(cudaMemcpy(
            ffp_tmp.bf16(),
            wffp.bf16() + static_cast<size_t>(blk_tp_rank) * ffn_tp * kDitHidden,
            half_bytes, cudaMemcpyDeviceToDevice));
        H3_CUDA_CHECK(cudaMemcpy(
            ffp_tmp.bf16() + static_cast<size_t>(ffn_tp) * kDitHidden,
            wffp.bf16() +
                static_cast<size_t>(kDitFfn + blk_tp_rank * ffn_tp) * kDitHidden,
            half_bytes, cudaMemcpyDeviceToDevice));
        b.ff_proj_fp8 =
            quantize_weight_vec128(ffp_tmp, 2 * ffn_tp, kDitHidden);
      }
      {
        DeviceBuf wffd = ws.load_bf16(p + "ff.net.2.weight");
        DeviceBuf ffd_tmp({kDitHidden, ffn_tp}, DType::kBF16);
        H3_CUDA_CHECK(cudaMemcpy2D(
            ffd_tmp.bf16(), ffn_tp * sizeof(Bf16),
            wffd.bf16() + blk_tp_rank * ffn_tp, kDitFfn * sizeof(Bf16),
            ffn_tp * sizeof(Bf16), kDitHidden, cudaMemcpyDeviceToDevice));
        b.ff_down_fp8 = quantize_weight_vec128(ffd_tmp, kDitHidden, ffn_tp);
      }
    } else if (quantize_fp8) {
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

  if (tp_rank == 0) {
    for (int i = 0; i < kDitRefinerBlocks; ++i) {
      m->refiner.push_back(load_block(
          "token_refiner.refiner_blocks." + std::to_string(i) + ".", false,
          false, 0, 1));
    }
  }
  for (int i = 0; i < kDitBlocks; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    VideoDitBlockW b = load_block(p, use_fp8, !use_fp8, tp_rank, tp_size);
    if (use_fp8 && tp_size == 2) {
      const int adaln_full = 6 * kDitHidden * kDitModality;
      const int adaln_tp = adaln_full / 2;
      DeviceBuf aw_full = ws.load_bf16(p + "adaln_proj.linear.weight");
      DeviceBuf ab_full = ws.load_bf16(p + "adaln_proj.linear.bias");
      b.adaln_fp8_row.n_out = adaln_tp;
      b.adaln_fp8_row.k = kDitTimeDim;
      b.adaln_fp8_row.w = DeviceBuf({adaln_tp, kDitTimeDim}, DType::kFP8);
      b.adaln_fp8_row.scales = DeviceBuf({adaln_tp}, DType::kF32);
      quantize_bf16_to_fp8_rowwise_h3(
          aw_full.bf16() + static_cast<size_t>(tp_rank) * adaln_tp * kDitTimeDim,
          b.adaln_fp8_row.w.fp8(), b.adaln_fp8_row.scales.f32(), adaln_tp,
          kDitTimeDim, nullptr);
      b.adaln_b = DeviceBuf({adaln_tp}, DType::kBF16);
      H3_CUDA_CHECK(cudaMemcpy(
          b.adaln_b.bf16(), ab_full.bf16() + tp_rank * adaln_tp,
          static_cast<size_t>(adaln_tp) * sizeof(Bf16),
          cudaMemcpyDeviceToDevice));
      H3_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    } else if (use_fp8) {
      b.adaln_fp8_row = ws.load_fp8_rowwise(p + "adaln_proj.linear.weight");
      b.adaln_b = ws.load_bf16(p + "adaln_proj.linear.bias");
    } else {
      b.adaln_w = ws.load_bf16(p + "adaln_proj.linear.weight");
      b.adaln_b = ws.load_bf16(p + "adaln_proj.linear.bias");
    }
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
                       VideoDitWorkspace* ws_ptr, uint64_t active_logic_gen,
                       uint64_t active_layout_epoch) {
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

  // 3. 50-block DiT stack + indexed norm_out (O(1) CudaGraphGuard)
  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_ok =
      w.graph_guard.is_valid(active_logic_gen, active_layout_epoch);
  if (can_graph && w.body_graph && guard_ok && w.graph_model == &m &&
      w.graph_cos == cos && w.graph_sin == sin &&
      w.graph_adaln_idx == adaln_indices && w.graph_ts_idx == ts_indices) {
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
    ++w.graph_guard_stats.replays;
  } else if (can_graph && w.warmed) {
    const bool stale_capture = w.graph_guard.captured && !guard_ok;
    w.reset_graph(/*count_invalidation=*/stale_capture,
                  /*preserve_warmed=*/true);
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
    w.graph_guard.mark_captured(active_logic_gen, active_layout_epoch);
    ++w.graph_guard_stats.captures;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else {
    if (can_graph && w.graph_guard.captured && !guard_ok) {
      w.reset_graph(/*count_invalidation=*/true, /*preserve_warmed=*/false);
    }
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

void video_dit_forward_tp2(
    H3Runtime& rt0, H3Runtime& rt1, const H3VideoDiT& m0, const H3VideoDiT& m1,
    const float* video_rows_0, const float* audio_rows_0,
    const Bf16* refined_text_0, int num_txt, int num_aud, int num_vid,
    const float* temb_0, int num_t, const float* cos0, const float* sin0,
    const int* adaln_indices0, const int* ts_indices0, const float* cos1,
    const float* sin1, const int* adaln_indices1, float* video_vel_out_0,
    float* audio_vel_out_0, VideoDitWorkspace& w0, VideoDitWorkspace& w1,
    uint64_t active_logic_gen, uint64_t active_layout_epoch) {
  enable_nvlink_p2p(rt0.device, rt1.device);

  const int H = kDitHidden;
  const int S = num_txt + num_aud + num_vid;
  w0.ensure(rt0.device, num_txt, num_aud, num_vid, num_t, m0.fp8, 2);
  w1.ensure(rt1.device, num_txt, num_aud, num_vid, num_t, m1.fp8, 2);

  // 1. Project modalities & pack [text | audio | video] on GPU 0
  H3_CUDA_CHECK(cudaSetDevice(rt0.device));
  cudaStream_t s0 = rt0.stream;
  cudaStream_t s1 = rt1.stream;

  gemm_f32(rt0, video_rows_0, m0.proj_in_w.f32(), m0.proj_in_b.f32(),
           w0.vid_emb_f32.f32(), num_vid, H, kVideoPatchDim);
  f32_to_bf16(w0.vid_emb_f32.f32(), w0.vid_emb.bf16(), num_vid * H, s0);

  gemm_f32(rt0, audio_rows_0, m0.audio_proj_in_w.f32(),
           m0.audio_proj_in_b.f32(), w0.aud_emb_f32.f32(), num_aud, H,
           kAudioLatentChannels);
  f32_to_bf16(w0.aud_emb_f32.f32(), w0.aud_emb.bf16(), num_aud * H, s0);

  scatter3_bf16(w0.packed.bf16(), refined_text_0, w0.aud_emb.bf16(),
                w0.vid_emb.bf16(), num_txt, num_aud, num_vid, H, s0);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      w0.temb_silu.data, temb_0,
      static_cast<size_t>(num_t) * kDitTimeDim * sizeof(float),
      cudaMemcpyDeviceToDevice, s0));
  silu_inplace_f32(w0.temb_silu.f32(), num_t * kDitTimeDim, s0);
  f32_to_bf16(w0.temb_silu.f32(), w0.temb_bf16.bf16(), num_t * kDitTimeDim, s0);

  // 2. Broadcast packed + temb_bf16 to GPU 1 over NVLink & zero P2P flags
  H3_CUDA_CHECK(cudaMemsetAsync(w0.p2p_flags.data, 0,
                                kTp2P2pFlags * sizeof(int), s0));
  H3_CUDA_CHECK(cudaMemcpyPeerAsync(w1.packed.data, rt1.device, w0.packed.data,
                                    rt0.device,
                                    static_cast<size_t>(S) * H * sizeof(Bf16),
                                    s0));
  H3_CUDA_CHECK(cudaMemcpyPeerAsync(
      w1.temb_bf16.data, rt1.device, w0.temb_bf16.data, rt0.device,
      static_cast<size_t>(num_t) * kDitTimeDim * sizeof(Bf16), s0));
  H3_CUDA_CHECK(cudaEventRecord(w0.sync_ev, s0));

  H3_CUDA_CHECK(cudaSetDevice(rt1.device));
  H3_CUDA_CHECK(cudaMemsetAsync(w1.p2p_flags.data, 0,
                                kTp2P2pFlags * sizeof(int), s1));
  H3_CUDA_CHECK(cudaEventRecord(w1.sync_ev, s1));

  // Cross-stream sync ensures both GPUs have inputs + zeroed flags before body.
  H3_CUDA_CHECK(cudaStreamWaitEvent(s1, w0.sync_ev, 0));
  H3_CUDA_CHECK(cudaSetDevice(rt0.device));
  H3_CUDA_CHECK(cudaStreamWaitEvent(s0, w1.sync_ev, 0));

  // 3. Synchronized dual-GPU 50-block TP=2 DiT body (two CUDA Graphs!)
  const bool guard0_ok =
      w0.graph_guard.is_valid(active_logic_gen, active_layout_epoch);
  const bool guard1_ok =
      w1.graph_guard.is_valid(active_logic_gen, active_layout_epoch);
  const bool graph_match =
      w0.body_graph && w1.body_graph && guard0_ok && guard1_ok &&
      w0.graph_model == &m0 && w1.graph_model == &m1 && w0.graph_cos == cos0 &&
      w0.graph_sin == sin0 && w0.graph_adaln_idx == adaln_indices0 &&
      w0.graph_ts_idx == ts_indices0 && w0.graph_peer_ws == &w1 &&
      w1.graph_cos == cos1 && w1.graph_sin == sin1 &&
      w1.graph_adaln_idx == adaln_indices1 && w1.graph_peer_ws == &w0;

  if (graph_match) {
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w0.body_graph, s0));
    ++w0.graph_guard_stats.replays;
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w1.body_graph, s1));
    ++w1.graph_guard_stats.replays;
  } else if (w0.warmed && w1.warmed) {
    w0.reset_graph(/*count_invalidation=*/w0.graph_guard.captured && !guard0_ok,
                   /*preserve_warmed=*/true);
    w1.reset_graph(/*count_invalidation=*/w1.graph_guard.captured && !guard1_ok,
                   /*preserve_warmed=*/true);
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaStreamSynchronize(s0));
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    H3_CUDA_CHECK(cudaStreamSynchronize(s1));

    // Capture graph0 on GPU 0 (no GPU execution during capture -> no deadlock!)
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    cudaGraph_t g0 = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
    run_video_dit_body_tp2_rank(rt0, m0, w0, w1, 0, num_txt, num_aud, num_vid,
                                num_t, cos0, sin0, adaln_indices0, ts_indices0);
    H3_CUDA_CHECK(cudaStreamEndCapture(s0, &g0));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w0.body_graph, g0, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(g0));
    w0.graph_model = &m0;
    w0.graph_cos = cos0;
    w0.graph_sin = sin0;
    w0.graph_adaln_idx = adaln_indices0;
    w0.graph_ts_idx = ts_indices0;
    w0.graph_peer_ws = &w1;
    w0.graph_guard.mark_captured(active_logic_gen, active_layout_epoch);
    ++w0.graph_guard_stats.captures;

    // Capture graph1 on GPU 1
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    cudaGraph_t g1 = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    run_video_dit_body_tp2_rank(rt1, m1, w1, w0, 1, num_txt, num_aud, num_vid,
                                num_t, cos1, sin1, adaln_indices1, nullptr);
    H3_CUDA_CHECK(cudaStreamEndCapture(s1, &g1));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w1.body_graph, g1, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(g1));
    w1.graph_model = &m1;
    w1.graph_cos = cos1;
    w1.graph_sin = sin1;
    w1.graph_adaln_idx = adaln_indices1;
    w1.graph_peer_ws = &w0;
    w1.graph_guard.mark_captured(active_logic_gen, active_layout_epoch);
    ++w1.graph_guard_stats.captures;

    // Launch both graphs concurrently!
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w0.body_graph, s0));
    H3_CUDA_CHECK(cudaSetDevice(rt1.device));
    H3_CUDA_CHECK(cudaGraphLaunch(w1.body_graph, s1));
  } else {
    // Eager warmup (autotunes cuBLASLt on both GPUs concurrently via 2 threads)
    std::exception_ptr err1;
    std::thread t1([&]() {
      try {
        run_video_dit_body_tp2_rank(rt1, m1, w1, w0, 1, num_txt, num_aud,
                                    num_vid, num_t, cos1, sin1, adaln_indices1,
                                    nullptr);
      } catch (...) {
        err1 = std::current_exception();
      }
    });
    run_video_dit_body_tp2_rank(rt0, m0, w0, w1, 0, num_txt, num_aud, num_vid,
                                num_t, cos0, sin0, adaln_indices0, ts_indices0);
    t1.join();
    if (err1) std::rethrow_exception(err1);
    w0.warmed = true;
    w1.warmed = true;
  }

  // 4. F32 output heads on GPU 0
  H3_CUDA_CHECK(cudaSetDevice(rt0.device));
  gemm_f32(rt0, w0.video_out_f32.f32(), m0.proj_out_w.f32(),
           m0.proj_out_b.f32(), video_vel_out_0, num_vid, kVideoPatchDim, H);
  gemm_f32(rt0, w0.audio_out_f32.f32(), m0.audio_proj_out_w.f32(),
           m0.audio_proj_out_b.f32(), audio_vel_out_0, num_aud,
           kAudioLatentChannels, H);
}

}  // namespace umminfer::h3_video
