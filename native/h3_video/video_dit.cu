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
  h3::ScopedTpCollective tp_guard(rt);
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
  if (tp_size != 1 && tp_size != 2 && tp_size != 4) {
    throw std::invalid_argument("H3VideoDiT tp_size must be 1, 2 or 4");
  }
  if (tp_size > 1 && !use_fp8) {
    throw std::runtime_error("H3VideoDiT TP=N requires FP8 VEC128 support");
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
    if (quantize_fp8 && blk_tp_size >= 2) {
      const int inner_tp = kDitInner / blk_tp_size;  // TP2 3584 / TP4 1792
      const int ffn_tp = kDitFfn / blk_tp_size;      // TP2 7168 / TP4 3584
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
    if (use_fp8 && tp_size >= 2) {
      const int adaln_full = 6 * kDitHidden * kDitModality;
      const int adaln_tp = adaln_full / tp_size;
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

// ============================================================================
// Generalized TP=N (N=2/4) video DiT
//
// Local N-way kernels are kept in this TU (do NOT include
// hopper_gemm.cuh here: it emits strong __global__ kernels that duplicate
// kernels.cu at link). They generalize the proven video TP=2 kernels above;
// the WORLD=2 instantiations execute the same arithmetic in global rank order.
// ============================================================================

namespace {

using namespace umminfer::h3;

constexpr float kVnFp8Max = 448.0f;

__device__ __forceinline__ float2 vn_bf16x2_f32(uint32_t pair) {
  float2 out;
  out.x = __uint_as_float(pair << 16);
  out.y = __uint_as_float(pair & 0xffff0000u);
  return out;
}

__device__ __forceinline__ __half2 vn_fp8x2_half2(uint16_t raw_pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(raw_pair), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&hr);
}

__device__ float vn_block_sum(float v) {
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

void vn_enable_p2p_n(const std::vector<int>& gpus) {
  const int n = static_cast<int>(gpus.size());
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int can = 0;
      H3_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, gpus[i], gpus[j]));
      if (!can) {
        throw std::runtime_error(
            "H3VideoDiT TP=" + std::to_string(n) +
            " requires bidirectional P2P access between GPU " +
            std::to_string(gpus[i]) + " and " + std::to_string(gpus[j]));
      }
      H3_CUDA_CHECK(cudaSetDevice(gpus[i]));
      cudaError_t e = cudaDeviceEnablePeerAccess(gpus[j], 0);
      if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      else H3_CUDA_CHECK(e);
    }
  }
}

// Sender-indexed monotonic-epoch rendezvous (same protocol as image DitTp).
__global__ void vn_barrier_k(int world, int rank, uint32_t* b0, uint32_t* b1,
                             uint32_t* b2, uint32_t* b3,
                             const uint32_t* epoch_dev, int slot) {
  uint32_t* bases[kVideoTpMaxWorld] = {b0, b1, b2, b3};
  const uint32_t target = *epoch_dev;
  __threadfence_system();
  for (int q = 0; q < world; ++q) {
    if (q == rank) continue;
    uint32_t* dst =
        bases[q] + static_cast<size_t>(rank) * kVideoTpBarrierSlots + slot;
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
        mine + static_cast<size_t>(q) * kVideoTpBarrierSlots + slot;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(val)
                   : "l"(src)
                   : "memory");
    } while (val < target);
  }
}

void vn_barrier(int world, int rank, std::vector<DeviceBuf>& slots,
                const uint32_t* epoch_dev, int slot, cudaStream_t s) {
  uint32_t* bp[kVideoTpMaxWorld] = {nullptr, nullptr, nullptr, nullptr};
  for (int q = 0; q < world; ++q) bp[q] = slots[q].u32();
  vn_barrier_k<<<1, 1, 0, s>>>(world, rank, bp[0], bp[1], bp[2], bp[3],
                              epoch_dev, slot);
}

// Sharded video AdaLN GEMV, broadcast-written to every rank's assembled
// [num_t, full_n_out] table at [t * full_n_out + row_offset + row]. Copy of
// the proven video TP=2 kernel with WORLD broadcast destinations.
template <int WORLD, int kBatchT>
__global__ void __launch_bounds__(256, 2)
vn_adaln_gemv_tp_n_k(const Fp8* __restrict__ w_fp8,
                     const float* __restrict__ row_scales,
                     const Bf16* __restrict__ bias,
                     const Bf16* __restrict__ x, Bf16* o0, Bf16* o1,
                     Bf16* o2, Bf16* o3, int local_n_out, int row_offset,
                     int full_n_out) {
  constexpr int k = 2688;
  constexpr int k4 = k / 4;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  Bf16* outs[kVideoTpMaxWorld] = {o0, o1, o2, o3};
  auto put = [&](size_t idx, Bf16 v) {
#pragma unroll
    for (int q = 0; q < WORLD; ++q) outs[q][idx] = v;
  };

  float x0_f[21][4];
  float x1_f[21][4];
  float max0 = 0.0f, max1 = 0.0f;
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    const int base = (s * 32 + lane) * 4;
    const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(x + base));
    const float2 p0 = vn_bf16x2_f32(r0.x);
    const float2 p1 = vn_bf16x2_f32(r0.y);
    x0_f[s][0] = p0.x;
    x0_f[s][1] = p0.y;
    x0_f[s][2] = p1.x;
    x0_f[s][3] = p1.y;
    max0 = fmaxf(max0, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                             fmaxf(fabsf(p1.x), fabsf(p1.y))));
    if constexpr (kBatchT == 2) {
      const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(x + k + base));
      const float2 q0 = vn_bf16x2_f32(r1.x);
      const float2 q1 = vn_bf16x2_f32(r1.y);
      x1_f[s][0] = q0.x;
      x1_f[s][1] = q0.y;
      x1_f[s][2] = q1.x;
      x1_f[s][3] = q1.y;
      max1 = fmaxf(max1, fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)),
                               fmaxf(fabsf(q1.x), fabsf(q1.y))));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, off));
    if constexpr (kBatchT == 2)
      max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, off));
  }
  const float x_scale0 = (max0 > 0.0f) ? max0 : 1.0f;
  const float inv_x0 = (max0 > 0.0f) ? (1.0f / max0) : 0.0f;
  const float x_scale1 = (kBatchT == 2 && max1 > 0.0f) ? max1 : 1.0f;
  const float inv_x1 = (kBatchT == 2 && max1 > 0.0f) ? (1.0f / max1) : 0.0f;

  __half2 rx0_a[21], rx0_b[21];
  __half2 rx1_a[21], rx1_b[21];
#pragma unroll
  for (int s = 0; s < 21; ++s) {
    rx0_a[s] = __floats2half2_rn(x0_f[s][0] * inv_x0, x0_f[s][1] * inv_x0);
    rx0_b[s] = __floats2half2_rn(x0_f[s][2] * inv_x0, x0_f[s][3] * inv_x0);
    if constexpr (kBatchT == 2) {
      rx1_a[s] = __floats2half2_rn(x1_f[s][0] * inv_x1, x1_f[s][1] * inv_x1);
      rx1_b[s] = __floats2half2_rn(x1_f[s][2] * inv_x1, x1_f[s][3] * inv_x1);
    }
  }

  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w_fp8);
  const int row0 = (blockIdx.x * 8 + wid) * 2;
  const int stride = gridDim.x * 16;
  for (int row = row0; row < local_n_out; row += stride) {
    const bool has_r1 = (row + 1 < local_n_out);
    const uint32_t* wr0 = w4 + static_cast<size_t>(row) * k4;
    const uint32_t* wr1 =
        has_r1 ? (w4 + static_cast<size_t>(row + 1) * k4) : wr0;

    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
    __half2 h00 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h10 = __floats2half2_rn(0.0f, 0.0f);
    __half2 h11 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 21; ++s) {
      const uint32_t wu0 = __ldcs(wr0 + s * 32 + lane);
      const uint32_t wu1 = __ldcs(wr1 + s * 32 + lane);
      const __half2 w0a =
          vn_fp8x2_half2(static_cast<uint16_t>(wu0 & 0xFFFFu));
      const __half2 w0b =
          vn_fp8x2_half2(static_cast<uint16_t>(wu0 >> 16));
      const __half2 w1a =
          vn_fp8x2_half2(static_cast<uint16_t>(wu1 & 0xFFFFu));
      const __half2 w1b =
          vn_fp8x2_half2(static_cast<uint16_t>(wu1 >> 16));
      h00 = __hfma2(w0a, rx0_a[s], h00);
      h00 = __hfma2(w0b, rx0_b[s], h00);
      h10 = __hfma2(w1a, rx0_a[s], h10);
      h10 = __hfma2(w1b, rx0_b[s], h10);
      if constexpr (kBatchT == 2) {
        h01 = __hfma2(w0a, rx1_a[s], h01);
        h01 = __hfma2(w0b, rx1_b[s], h01);
        h11 = __hfma2(w1a, rx1_a[s], h11);
        h11 = __hfma2(w1b, rx1_b[s], h11);
      }
      if ((s & 3) == 3 || s == 20) {
        const float2 f00 = __half22float2(h00);
        const float2 f10 = __half22float2(h10);
        a00 += f00.x + f00.y;
        a10 += f10.x + f10.y;
        h00 = __floats2half2_rn(0.0f, 0.0f);
        h10 = __floats2half2_rn(0.0f, 0.0f);
        if constexpr (kBatchT == 2) {
          const float2 f01 = __half22float2(h01);
          const float2 f11 = __half22float2(h11);
          a01 += f01.x + f01.y;
          a11 += f11.x + f11.y;
          h01 = __floats2half2_rn(0.0f, 0.0f);
          h11 = __floats2half2_rn(0.0f, 0.0f);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a00 += __shfl_down_sync(0xffffffffu, a00, off);
      a10 += __shfl_down_sync(0xffffffffu, a10, off);
      if constexpr (kBatchT == 2) {
        a01 += __shfl_down_sync(0xffffffffu, a01, off);
        a11 += __shfl_down_sync(0xffffffffu, a11, off);
      }
    }
    if (lane == 0) {
      const size_t dst0 = static_cast<size_t>(row_offset) + row;
      const float sc0 = __ldg(row_scales + row);
      const float bv0 = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
      const Bf16 v00 = __float2bfloat16(fmaf(a00, sc0 * x_scale0, bv0));
      put(dst0, v00);
      if constexpr (kBatchT == 2) {
        const Bf16 v01 =
            __float2bfloat16(fmaf(a01, sc0 * x_scale1, bv0));
        put(static_cast<size_t>(full_n_out) + dst0, v01);
      }
      if (has_r1) {
        const size_t dst1 = dst0 + 1;
        const float sc1 = __ldg(row_scales + row + 1);
        const float bv1 =
            bias ? __bfloat162float(__ldg(bias + row + 1)) : 0.0f;
        const Bf16 v10 =
            __float2bfloat16(fmaf(a10, sc1 * x_scale0, bv1));
        put(dst1, v10);
        if constexpr (kBatchT == 2) {
          const Bf16 v11 =
              __float2bfloat16(fmaf(a11, sc1 * x_scale1, bv1));
          put(static_cast<size_t>(full_n_out) + dst1, v11);
        }
      }
    }
  }
}

void vn_adaln_launch(int world, const Fp8* w_fp8, const float* row_scales,
                     const Bf16* bias, const Bf16* x,
                     const std::vector<Bf16*>& outs, int num_t,
                     int local_n_out, int row_offset, int full_n_out,
                     int sm_count, cudaStream_t s) {
  const int num_ctas = std::max(1, sm_count * 4);
  Bf16* o0 = outs.size() > 0 ? outs[0] : nullptr;
  Bf16* o1 = outs.size() > 1 ? outs[1] : nullptr;
  Bf16* o2 = outs.size() > 2 ? outs[2] : nullptr;
  Bf16* o3 = outs.size() > 3 ? outs[3] : nullptr;
  for (int t = 0; t < num_t; t += 2) {
    const Bf16* xt = x + static_cast<size_t>(t) * 2688;
    // Destination bases already include the timestep block offset (caller
    // passes one base per rank positioned at t * full_n_out).
    Bf16* p0 = o0 + static_cast<size_t>(t) * full_n_out;
    Bf16* p1 = o1 + static_cast<size_t>(t) * full_n_out;
    Bf16* p2 = o2 + static_cast<size_t>(t) * full_n_out;
    Bf16* p3 = o3 + static_cast<size_t>(t) * full_n_out;
    if (world == 2) {
      if (t + 1 < num_t)
        vn_adaln_gemv_tp_n_k<2, 2><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, p0, p1, p2, p3, local_n_out,
            row_offset, full_n_out);
      else
        vn_adaln_gemv_tp_n_k<2, 1><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, p0, p1, p2, p3, local_n_out,
            row_offset, full_n_out);
    } else {
      if (t + 1 < num_t)
        vn_adaln_gemv_tp_n_k<4, 2><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, p0, p1, p2, p3, local_n_out,
            row_offset, full_n_out);
      else
        vn_adaln_gemv_tp_n_k<4, 1><<<num_ctas, 256, 0, s>>>(
            w_fp8, row_scales, bias, xt, p0, p1, p2, p3, local_n_out,
            row_offset, full_n_out);
    }
  }
}

__device__ __forceinline__ void vn_add_branch(const uint2* __restrict__ bp,
                                              size_t row_off, int c4,
                                              float2& s0, float2& s1) {
  const uint2 b = __ldcg(bp + row_off + c4);
  const float2 a0 = vn_bf16x2_f32(b.x);
  const float2 a1 = vn_bf16x2_f32(b.y);
  s0.x += a0.x;
  s0.y += a0.y;
  s1.x += a1.x;
  s1.y += a1.y;
}

// N-way version of gated_residual_p2p_next_rms_norm_adaln_fp8_k. Sums all
// WORLD global-rank partials in rank order, then performs the same gated
// residual + RMSNorm + (next) AdaLN + VEC128 FP8 quant.
template <int WORLD>
__global__ void __launch_bounds__(256, 4)
vn_gated_next_n_k(
    uint2* __restrict__ x, const uint2* __restrict__ br0,
    const uint2* __restrict__ br1, const uint2* __restrict__ br2,
    const uint2* __restrict__ br3, const uint2* __restrict__ prev_table,
    int gate_c, const uint2* __restrict__ next_w,
    const uint2* __restrict__ next_table, int shift_c, int scale_c,
    const int* __restrict__ indices, uint32_t* __restrict__ fp8_out,
    float* __restrict__ scales_km, int rows, int rows_pad, int dim,
    float eps) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = dim >> 7;
  const int dim4 = dim >> 2;

  if (row >= rows) {
    uint32_t* dst_r = fp8_out + static_cast<size_t>(row) * dim4;
    for (int bk = wid; bk < kb; bk += 8) {
      dst_r[(bk << 5) + lane] = 0u;
      if (lane == 0)
        scales_km[static_cast<size_t>(bk) * rows_pad + row] = 1.0f;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * dim4;
  const size_t tbase = static_cast<size_t>(indices[row]) * 6 * dim4;
  const uint2* gate_p =
      prev_table + tbase + static_cast<size_t>(gate_c) * dim4;
  const uint2* shift_p =
      next_table + tbase + static_cast<size_t>(shift_c) * dim4;
  const uint2* scale_p =
      next_table + tbase + static_cast<size_t>(scale_c) * dim4;
  uint2* x_row = x + row_off;
  uint32_t* dst_r = fp8_out + row_off;

  float reg[6][4];
  float sum = 0.0f;
  int r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 xr = x_row[c4];
    const float2 x0 = vn_bf16x2_f32(xr.x);
    const float2 x1 = vn_bf16x2_f32(xr.y);
    float2 s0{0.0f, 0.0f}, s1{0.0f, 0.0f};
    vn_add_branch(br0, row_off, c4, s0, s1);
    if constexpr (WORLD >= 2) vn_add_branch(br1, row_off, c4, s0, s1);
    if constexpr (WORLD >= 3) vn_add_branch(br2, row_off, c4, s0, s1);
    if constexpr (WORLD >= 4) vn_add_branch(br3, row_off, c4, s0, s1);
    const uint2 gr = __ldcg(gate_p + c4);
    const float2 g0 = vn_bf16x2_f32(gr.x);
    const float2 g1 = vn_bf16x2_f32(gr.y);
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
    reg[r][0] = f0.x;
    reg[r][1] = f0.y;
    reg[r][2] = f1.x;
    reg[r][3] = f1.y;
    sum = fmaf(f0.x, f0.x,
               fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum))));
  }

  const float total = vn_block_sum(sum);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  r = 0;
  for (int bk = wid; bk < kb; bk += 8, ++r) {
    const int c4 = (bk << 5) + lane;
    const uint2 wr = __ldg(next_w + c4);
    const uint2 shr = __ldcg(shift_p + c4);
    const uint2 scr = __ldcg(scale_p + c4);
    const float2 g0 = vn_bf16x2_f32(wr.x);
    const float2 g1 = vn_bf16x2_f32(wr.y);
    const float2 sh0 = vn_bf16x2_f32(shr.x);
    const float2 sh1 = vn_bf16x2_f32(shr.y);
    const float2 sc0 = vn_bf16x2_f32(scr.x);
    const float2 sc1 = vn_bf16x2_f32(scr.y);

    const float m0 =
        __bfloat162float(__float2bfloat16(reg[r][0] * inv_rms * g0.x));
    const float m1 =
        __bfloat162float(__float2bfloat16(reg[r][1] * inv_rms * g0.y));
    const float m2 =
        __bfloat162float(__float2bfloat16(reg[r][2] * inv_rms * g1.x));
    const float m3 =
        __bfloat162float(__float2bfloat16(reg[r][3] * inv_rms * g1.y));
    const float y0 = fmaf(m0, 1.0f + sc0.x, sh0.x);
    const float y1 = fmaf(m1, 1.0f + sc0.y, sh0.y);
    const float y2 = fmaf(m2, 1.0f + sc1.x, sh1.x);
    const float y3 = fmaf(m3, 1.0f + sc1.y, sh1.y);

    float amax =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax / kVnFp8Max, 1e-12f);
    const float inv = 1.0f / scale;
    if (lane == 0)
      scales_km[static_cast<size_t>(bk) * rows_pad + row] = scale;

    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y0 * inv, y1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(y2 * inv, y3 * inv), __NV_SATFINITE, __NV_E4M3));
    dst_r[c4] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

void vn_gated_next_launch(
    int world, Bf16* x, const std::vector<const Bf16*>& branches,
    const Bf16* prev_table, int gate_c, const Bf16* next_w,
    const Bf16* next_table, int shift_c, int scale_c, const int* indices,
    Fp8* dst, float* scales, int rows, int rows_pad, int dim, float eps,
    cudaStream_t s) {
  const uint2* b[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int q = 0; q < world && q < 4; ++q)
    b[q] = reinterpret_cast<const uint2*>(branches[q]);
  if (world == 2) {
    vn_gated_next_n_k<2><<<rows_pad, 256, 0, s>>>(
        reinterpret_cast<uint2*>(x), b[0], b[1], b[2], b[3],
        reinterpret_cast<const uint2*>(prev_table), gate_c,
        reinterpret_cast<const uint2*>(next_w),
        reinterpret_cast<const uint2*>(next_table), shift_c, scale_c, indices,
        reinterpret_cast<uint32_t*>(dst), scales, rows, rows_pad, dim, eps);
  } else {
    vn_gated_next_n_k<4><<<rows_pad, 256, 0, s>>>(
        reinterpret_cast<uint2*>(x), b[0], b[1], b[2], b[3],
        reinterpret_cast<const uint2*>(prev_table), gate_c,
        reinterpret_cast<const uint2*>(next_w),
        reinterpret_cast<const uint2*>(next_table), shift_c, scale_c, indices,
        reinterpret_cast<uint32_t*>(dst), scales, rows, rows_pad, dim, eps);
  }
}

// Final N-way gated residual chunk (rank 0 only).
template <int WORLD>
__global__ void vn_chunk_n_vec8_k(
    uint4* __restrict__ residual, const uint4* __restrict__ br0,
    const uint4* __restrict__ br1, const uint4* __restrict__ br2,
    const uint4* __restrict__ br3, const uint4* __restrict__ table,
    const int* __restrict__ indices, int rows, int dim8, int gate_c) {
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
    const float2 r = vn_bf16x2_f32(ru[e]);
    float2 sum{0.0f, 0.0f};
    auto add4 = [&](const uint4* bp) {
      const uint4 bv = __ldcg(bp + off);
      const uint32_t* bu = reinterpret_cast<const uint32_t*>(&bv);
      const float2 t = vn_bf16x2_f32(bu[e]);
      sum.x += t.x;
      sum.y += t.y;
    };
    add4(br0);
    if constexpr (WORLD >= 2) add4(br1);
    if constexpr (WORLD >= 3) add4(br2);
    if constexpr (WORLD >= 4) add4(br3);
    const float2 g = vn_bf16x2_f32(gu[e]);
    ob[e] = __floats2bfloat162_rn(fmaf(g.x, sum.x, r.x),
                                  fmaf(g.y, sum.y, r.y));
  }
  residual[off] = ov;
}

void vn_chunk_launch(int world, Bf16* residual,
                     const std::vector<const Bf16*>& branches,
                     const Bf16* table, const int* indices, int rows, int dim,
                     int gate_c, cudaStream_t s) {
  const int dim8 = dim >> 3;
  const dim3 grid((dim8 + 255) / 256, rows);
  const uint4* b[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int q = 0; q < world && q < 4; ++q)
    b[q] = reinterpret_cast<const uint4*>(branches[q]);
  if (world == 2)
    vn_chunk_n_vec8_k<2><<<grid, 256, 0, s>>>(
        reinterpret_cast<uint4*>(residual), b[0], b[1], b[2], b[3],
        reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_c);
  else
    vn_chunk_n_vec8_k<4><<<grid, 256, 0, s>>>(
        reinterpret_cast<uint4*>(residual), b[0], b[1], b[2], b[3],
        reinterpret_cast<const uint4*>(table), indices, rows, dim8, gate_c);
}

// One rank of the generalized TP=N 50-block video body. Fixed device pointers
// throughout -> captures into one standalone graph.
void run_video_dit_body_tp_n_rank(
    int rank, int world, H3Runtime& rt, const H3VideoDiT& m,
    VideoDitWorkspace& my_w,
    const std::vector<std::unique_ptr<VideoDitWorkspace>>& all_w,
    std::vector<DeviceBuf>& slots, uint32_t* my_epoch, int Nt, int Na, int Nv,
    int num_t, const float* cos, const float* sin, const int* adaln_indices,
    const int* ts_indices) {
  h3::ScopedTpCollective tp_guard(rt);
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  cudaStream_t s = rt.stream;
  const int H = kDitHidden;
  const int S = Nt + Na + Nv;
  const int S_pad = (S + 15) & ~15;
  const int heads_tp = kDitHeads / world;
  const int inner_tp = kDitInner / world;
  const int ffn_tp = kDitFfn / world;
  const int adaln_full = 6 * H * kDitModality;
  const int adaln_local = adaln_full / world;
  const int adaln_off = rank * adaln_local;

  tp2_increment_epoch(my_epoch, s);

  // AdaLN parity bases (video uses two separate full-table allocations).
  auto adaln_bases = [&](int parity) {
    std::vector<Bf16*> outs(world);
    for (int q = 0; q < world; ++q)
      outs[q] = parity ? all_w[q]->adaln_alt.bf16()
                       : all_w[q]->adaln.bf16();
    return outs;
  };
  std::vector<const Bf16*> attn_branches(world);
  std::vector<const Bf16*> ffn_branches(world);
  for (int q = 0; q < world; ++q) {
    attn_branches[q] = all_w[q]->attn.bf16();
    ffn_branches[q] = all_w[q]->attn_alt.bf16();
  }

  // Prime layer-0 sharded AdaLN (parity 0), barrier slot 0, then norm1.
  {
    const VideoDitBlockW& b0 = m.blocks[0];
    std::vector<Bf16*> outs0 = adaln_bases(0);
    vn_adaln_launch(world, b0.adaln_fp8_row.w.fp8(),
                    b0.adaln_fp8_row.scales.f32(), b0.adaln_b.bf16(),
                    my_w.temb_bf16.bf16(), outs0, num_t, adaln_local,
                    adaln_off, adaln_full, rt.sm_count, s);
  }
  vn_barrier(world, rank, slots, my_epoch, 0, s);
  rms_norm_adaln_quant_fp8_vec128(
      my_w.packed.bf16(), m.blocks[0].norm1.bf16(), my_w.adaln.bf16(),
      adaln_indices, my_w.act_fp8.fp8(), my_w.act_scales.f32(), S, S_pad, H,
      0, 1, kDitEps, s);

  for (int li = 0; li < kDitBlocks; ++li) {
    const VideoDitBlockW& b = m.blocks[li];
    const Bf16* adaln_cur =
        (li & 1) ? my_w.adaln_alt.bf16() : my_w.adaln.bf16();

    gemm_fp8_vec128(rt, my_w.act_fp8.fp8(), b.qkv_fp8.w.fp8(),
                    my_w.act_scales.f32(), b.qkv_fp8.scale.f32(),
                    my_w.qkv_fused.bf16(), S_pad, 3 * inner_tp, H);
    split_qkv_norm_rope_vec_bf16(
        my_w.qkv_fused.bf16(), my_w.q.bf16(), my_w.kk.bf16(), my_w.vv.bf16(),
        b.norm_q.bf16(), b.norm_k.bf16(), cos, sin, S, heads_tp, 96,
        kDitEps, s);
    flash_attn_sm90_d128_fp8_vec128(
        my_w.q.bf16(), my_w.kk.bf16(), my_w.vv.bf16(),
        my_w.act_fp8.fp8(), my_w.act_scales.f32(), S, S_pad, heads_tp, s);
    gemm_fp8_vec128(rt, my_w.act_fp8.fp8(), b.to_out_fp8.w.fp8(),
                    my_w.act_scales.f32(), b.to_out_fp8.scale.f32(),
                    my_w.attn.bf16(), S_pad, H, inner_tp);

    vn_barrier(world, rank, slots, my_epoch, 1 + 2 * li, s);
    vn_gated_next_launch(
        world, my_w.packed.bf16(), attn_branches, adaln_cur, 2,
        b.norm2.bf16(), adaln_cur, 3, 4, adaln_indices, my_w.act_fp8.fp8(),
        my_w.act_scales.f32(), S, S_pad, H, kDitEps, s);

    gemm_fp8_vec128(rt, my_w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                    my_w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                    my_w.fused.bf16(), S_pad, 2 * ffn_tp, H);
    swiglu_quant_fp8_vec128_bf16(my_w.fused.bf16(), my_w.act_fp8.fp8(),
                                 my_w.act_scales.f32(), S, S_pad, ffn_tp, s);
    gemm_fp8_vec128(rt, my_w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                    my_w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                    my_w.attn_alt.bf16(), S_pad, H, ffn_tp);

    if (li + 1 < kDitBlocks) {
      const VideoDitBlockW& b_next = m.blocks[li + 1];
      const int next_parity = (li + 1) & 1;
      std::vector<Bf16*> outs_next = adaln_bases(next_parity);
      vn_adaln_launch(world, b_next.adaln_fp8_row.w.fp8(),
                      b_next.adaln_fp8_row.scales.f32(),
                      b_next.adaln_b.bf16(), my_w.temb_bf16.bf16(), outs_next,
                      num_t, adaln_local, adaln_off, adaln_full, rt.sm_count,
                      s);
      vn_barrier(world, rank, slots, my_epoch, 2 + 2 * li, s);
      const Bf16* adaln_next = next_parity ? my_w.adaln_alt.bf16()
                                           : my_w.adaln.bf16();
      vn_gated_next_launch(
          world, my_w.packed.bf16(), ffn_branches, adaln_cur, 5,
          b_next.norm1.bf16(), adaln_next, 0, 1, adaln_indices,
          my_w.act_fp8.fp8(), my_w.act_scales.f32(), S, S_pad, H, kDitEps,
          s);
    } else {
      vn_barrier(world, rank, slots, my_epoch, 2 + 2 * li, s);
      if (rank == 0) {
        vn_chunk_launch(world, my_w.packed.bf16(), ffn_branches, adaln_cur,
                         adaln_indices, S, H, 5, s);
      }
    }
  }

  // Full rendezvous before graph end so no rank can race into the next
  // forward and overwrite a partial another rank may still consume.
  vn_barrier(world, rank, slots, my_epoch, 2 * kDitBlocks + 1, s);

  if (rank == 0) {
    rms_norm_f32mul_bf16(my_w.packed.bf16(), m.norm_out_norm.bf16(),
                         my_w.normed.bf16(), S, H, kDitEps, s);
    gemm_bf16(rt, my_w.temb_bf16.bf16(), m.norm_out_lin_w.bf16(),
              m.norm_out_lin_b.bf16(), my_w.out_mod.bf16(), num_t, 2 * H,
              kDitTimeDim);
    norm_out_modulate_indexed_bf16(my_w.packed.bf16(), my_w.normed.bf16(),
                                   my_w.out_mod.bf16(), ts_indices, S, H, s);
    bf16_to_f32(my_w.packed.bf16() + static_cast<size_t>(Nt) * H,
                my_w.audio_out_f32.f32(), Na * H, s);
    bf16_to_f32(my_w.packed.bf16() + static_cast<size_t>(Nt + Na) * H,
                my_w.video_out_f32.f32(), Nv * H, s);
  }
}

}  // namespace

// ---- VideoDitWorkspaceTp lifecycle -----------------------------------------
VideoDitWorkspaceTp::~VideoDitWorkspaceTp() {
  reset_graphs();
  if (copy_done) {
    if (!gpus.empty()) cudaSetDevice(gpus[0]);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }
}

void VideoDitWorkspaceTp::reset_graphs(bool count_invalidation,
                                      bool keep_warmed) {
  bool had = false;
  // Preserve the vector cardinality: the recapture path assigns graphs[r]
  // without re-running ensure()/assign().
  for (auto& g : graphs) {
    if (g) {
      had = true;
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
  graph_adaln_idx = nullptr;
  graph_ts_idx = nullptr;
}

void VideoDitWorkspaceTp::ensure(const std::vector<int>& devs, int num_txt,
                                 int num_aud, int num_vid, int num_t,
                                 bool fp8_mode) {
  const int new_world = static_cast<int>(devs.size());
  if (world == new_world && gpus == devs && cap_txt == num_txt &&
      cap_aud == num_aud && cap_vid == num_vid && cap_num_t == num_t) {
    return;
  }
  reset_graphs();
  vn_enable_p2p_n(devs);

  if (copy_done) {
    cudaSetDevice(devs[0]);
    cudaEventDestroy(copy_done);
    copy_done = nullptr;
  }

  world = new_world;
  gpus = devs;
  cap_txt = num_txt;
  cap_aud = num_aud;
  cap_vid = num_vid;
  cap_num_t = num_t;

  w.clear();
  w.resize(world);
  adaln_idx_rep.clear();
  ts_idx_rep.clear();
  cos_rep.clear();
  sin_rep.clear();
  slots.clear();
  epoch.clear();
  graphs.assign(world, nullptr);
  adaln_idx_rep.resize(world);
  ts_idx_rep.resize(world);
  cos_rep.resize(world);
  sin_rep.resize(world);
  slots.resize(world);
  epoch.resize(world);

  const int S = num_txt + num_aud + num_vid;
  for (int i = 0; i < world; ++i) {
    H3_CUDA_CHECK(cudaSetDevice(devs[i]));
    w[i] = std::make_unique<VideoDitWorkspace>();
    w[i]->ensure(devs[i], num_txt, num_aud, num_vid, num_t, fp8_mode, world);
    adaln_idx_rep[i] = DeviceBuf({S}, DType::kI32);
    ts_idx_rep[i] = DeviceBuf({S}, DType::kI32);
    cos_rep[i] = DeviceBuf({S, 96}, DType::kF32);
    sin_rep[i] = DeviceBuf({S, 96}, DType::kF32);
    slots[i] = DeviceBuf({world * kVideoTpBarrierSlots}, DType::kI32);
    epoch[i] = DeviceBuf({1}, DType::kI32);
    H3_CUDA_CHECK(cudaMemset(slots[i].data, 0, slots[i].bytes()));
    H3_CUDA_CHECK(cudaMemset(epoch[i].data, 0, epoch[i].bytes()));
  }

  H3_CUDA_CHECK(cudaSetDevice(devs[0]));
  H3_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming));
}

std::unique_ptr<VideoDitTp> load_video_dit_tp(
    std::vector<WeightStore*> ws, const std::vector<int>& gpus, bool fp8) {
  const int world = static_cast<int>(gpus.size());
  if (world != 2 && world != 4)
    throw std::invalid_argument("load_video_dit_tp supports world 2 or 4");
  if (static_cast<int>(ws.size()) != world)
    throw std::invalid_argument(
        "load_video_dit_tp: one WeightStore per rank required");
  vn_enable_p2p_n(gpus);
  auto out = std::make_unique<VideoDitTp>();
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
        H3_CUDA_CHECK(cudaSetDevice(gpus[r]));
        out->ranks[r] = load_video_dit(*ws[r], fp8, r, world);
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

void video_dit_forward_tpN(
    std::vector<H3Runtime*> rts, const VideoDitTp& m,
    const float* video_rows, const float* audio_rows,
    const Bf16* refined_text, int num_txt, int num_aud, int num_vid,
    const float* temb, int num_t, const float* cos, const float* sin,
    const int* adaln_indices, const int* ts_indices,
    float* video_vel_out, float* audio_vel_out, VideoDitWorkspaceTp* ws_ptr,
    uint64_t active_logic_gen, uint64_t active_layout_epoch) {
  const int world = m.world;
  if (static_cast<int>(rts.size()) != world)
    throw std::invalid_argument("video_dit_forward_tpN: runtime != world");
  H3_CUDA_CHECK(cudaSetDevice(rts[0]->device));
  cudaStream_t s0 = rts[0]->stream;
  const int H = kDitHidden;
  const int S = num_txt + num_aud + num_vid;

  VideoDitWorkspaceTp local_ws;
  VideoDitWorkspaceTp& w = ws_ptr ? *ws_ptr : local_ws;
  std::vector<int> devs(world);
  for (int i = 0; i < world; ++i) devs[i] = rts[i]->device;
  w.ensure(devs, num_txt, num_aud, num_vid, num_t, m.fp8);

  // Replicate index/rotary tables into fixed peer buffers.
  for (int q = 1; q < world; ++q) {
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.adaln_idx_rep[q].data, rts[q]->device, adaln_indices,
        rts[0]->device, static_cast<size_t>(S) * sizeof(int), s0));
    if (ts_indices) {
      H3_CUDA_CHECK(cudaMemcpyPeerAsync(
          w.ts_idx_rep[q].data, rts[q]->device, ts_indices, rts[0]->device,
          static_cast<size_t>(S) * sizeof(int), s0));
    }
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.cos_rep[q].data, rts[q]->device, cos, rts[0]->device,
        static_cast<size_t>(S) * 96 * sizeof(float), s0));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.sin_rep[q].data, rts[q]->device, sin, rts[0]->device,
        static_cast<size_t>(S) * 96 * sizeof(float), s0));
  }

  // Rank 0: project modalities, pack [text|audio|video], SiLU(temb).
  const H3VideoDiT& m0 = *m.ranks[0];
  VideoDitWorkspace& w0 = *w.w[0];
  gemm_f32(*rts[0], video_rows, m0.proj_in_w.f32(), m0.proj_in_b.f32(),
           w0.vid_emb_f32.f32(), num_vid, H, kVideoPatchDim);
  f32_to_bf16(w0.vid_emb_f32.f32(), w0.vid_emb.bf16(), num_vid * H, s0);
  gemm_f32(*rts[0], audio_rows, m0.audio_proj_in_w.f32(),
           m0.audio_proj_in_b.f32(), w0.aud_emb_f32.f32(), num_aud, H,
           kAudioLatentChannels);
  f32_to_bf16(w0.aud_emb_f32.f32(), w0.aud_emb.bf16(), num_aud * H, s0);
  scatter3_bf16(w0.packed.bf16(), refined_text, w0.aud_emb.bf16(),
                w0.vid_emb.bf16(), num_txt, num_aud, num_vid, H, s0);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      w0.temb_silu.data, temb,
      static_cast<size_t>(num_t) * kDitTimeDim * sizeof(float),
      cudaMemcpyDeviceToDevice, s0));
  silu_inplace_f32(w0.temb_silu.f32(), num_t * kDitTimeDim, s0);
  f32_to_bf16(w0.temb_silu.f32(), w0.temb_bf16.bf16(),
              num_t * kDitTimeDim, s0);

  // Broadcast packed + temb to every peer.
  for (int q = 1; q < world; ++q) {
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.w[q]->packed.data, rts[q]->device, w0.packed.data, rts[0]->device,
        static_cast<size_t>(S) * H * sizeof(Bf16), s0));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(
        w.w[q]->temb_bf16.data, rts[q]->device, w0.temb_bf16.data,
        rts[0]->device,
        static_cast<size_t>(num_t) * kDitTimeDim * sizeof(Bf16), s0));
  }
  H3_CUDA_CHECK(cudaEventRecord(w.copy_done, s0));
  for (int q = 1; q < world; ++q) {
    H3_CUDA_CHECK(cudaSetDevice(rts[q]->device));
    H3_CUDA_CHECK(cudaStreamWaitEvent(rts[q]->stream, w.copy_done, 0));
  }
  H3_CUDA_CHECK(cudaSetDevice(rts[0]->device));

  const bool can_graph = (ws_ptr != nullptr);
  const bool guard_valid =
      w.graph_guard.is_valid(active_logic_gen, active_layout_epoch);
  bool graphs_ready = true;
  for (auto g : w.graphs)
    if (!g) graphs_ready = false;

  auto ptrs_match = [&] {
    return w.graph_model == &m && w.graph_cos == cos &&
           w.graph_sin == sin && w.graph_adaln_idx == adaln_indices &&
           w.graph_ts_idx == ts_indices;
  };

  auto launch_all = [&] {
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(rts[r]->device));
      H3_CUDA_CHECK(cudaGraphLaunch(w.graphs[r], rts[r]->stream));
    }
  };

  if (can_graph && graphs_ready && guard_valid && ptrs_match()) {
    ++w.graph_stats.replays;
    launch_all();
  } else if (can_graph && w.warmed) {
    const bool stale_gen = graphs_ready && !guard_valid;
    w.reset_graphs(/*count_invalidation=*/stale_gen, /*keep_warmed=*/true);
    for (auto* rt : rts) rt->sync();

    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(rts[r]->device));
      cudaGraph_t g = nullptr;
      H3_CUDA_CHECK(cudaStreamBeginCapture(rts[r]->stream,
                                           cudaStreamCaptureModeRelaxed));
      const float* ccos = (r == 0) ? cos : w.cos_rep[r].f32();
      const float* ssin = (r == 0) ? sin : w.sin_rep[r].f32();
      const int* aidx =
          (r == 0) ? adaln_indices : w.adaln_idx_rep[r].i32();
      const int* tidx = (r == 0) ? ts_indices : w.ts_idx_rep[r].i32();
      run_video_dit_body_tp_n_rank(
          r, world, *rts[r], *m.ranks[r], *w.w[r], w.w, w.slots,
          w.epoch[r].u32(), num_txt, num_aud, num_vid, num_t, ccos, ssin,
          aidx, tidx);
      H3_CUDA_CHECK(cudaStreamEndCapture(rts[r]->stream, &g));
      H3_CUDA_CHECK(cudaGraphInstantiate(&w.graphs[r], g, 0));
      H3_CUDA_CHECK(cudaGraphDestroy(g));
    }
    w.graph_guard.mark_captured(active_logic_gen, active_layout_epoch);
    ++w.graph_stats.captures;
    w.graph_model = &m;
    w.graph_cos = cos;
    w.graph_sin = sin;
    w.graph_adaln_idx = adaln_indices;
    w.graph_ts_idx = ts_indices;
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
          const int* aidx =
              (r == 0) ? adaln_indices : w.adaln_idx_rep[r].i32();
          const int* tidx =
              (r == 0) ? ts_indices : w.ts_idx_rep[r].i32();
          run_video_dit_body_tp_n_rank(
              r, world, *rts[r], *m.ranks[r], *w.w[r], w.w, w.slots,
              w.epoch[r].u32(), num_txt, num_aud, num_vid, num_t, ccos, ssin,
              aidx, tidx);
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

  // Rank-0 F32 output heads.
  H3_CUDA_CHECK(cudaSetDevice(rts[0]->device));
  gemm_f32(*rts[0], w0.video_out_f32.f32(), m0.proj_out_w.f32(),
           m0.proj_out_b.f32(), video_vel_out, num_vid, kVideoPatchDim, H);
  gemm_f32(*rts[0], w0.audio_out_f32.f32(), m0.audio_proj_out_w.f32(),
           m0.audio_proj_out_b.f32(), audio_vel_out, num_aud,
           kAudioLatentChannels, H);
}

}  // namespace umminfer::h3_video
