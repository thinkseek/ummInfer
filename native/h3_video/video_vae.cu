// SPDX-License-Identifier: Apache-2.0
#include "video_vae.hpp"

#include "h3/kernels.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace umminfer::h3_video {
namespace {

using namespace umminfer::h3;

struct TileSplit {
  std::vector<int> starts;
  std::vector<int> lengths;
  std::vector<int> overlaps;
};

TileSplit split_tiles(int length, int tile_size, int min_overlap, int ratio) {
  TileSplit out;
  if (tile_size >= length) {
    out.starts = {0};
    out.lengths = {length};
    return out;
  }
  int num_tiles = (length + tile_size - 1) / tile_size;
  while (tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0) {
    ++num_tiles;
  }
  out.overlaps.assign(num_tiles - 1, min_overlap);
  int sum_ov = min_overlap * (num_tiles - 1);
  int remaining = tile_size * num_tiles - sum_ov - length;
  for (int i = 0; i < remaining / ratio; ++i) {
    out.overlaps[i % (num_tiles - 1)] += ratio;
  }
  out.starts.push_back(0);
  for (int i = 0; i < num_tiles - 1; ++i) {
    out.starts.push_back(out.starts.back() + tile_size - out.overlaps[i]);
  }
  out.lengths.assign(num_tiles, tile_size);
  return out;
}

// 4D clip [3, t, h, w] on host.
struct VideoClip {
  int t = 0, h = 0, w = 0;
  std::vector<float> cthw;
};

VideoClip blend_dim_t(const VideoClip& a, const VideoClip& b, int extent) {
  extent = std::min({a.t, b.t, extent});
  VideoClip out = b;
  const size_t hw = static_cast<size_t>(b.h) * b.w;
  for (int c = 0; c < 3; ++c) {
    for (int f = 0; f < extent; ++f) {
      const float wb = static_cast<float>(f) / static_cast<float>(extent);
      const float wa = 1.0f - wb;
      const int fa = a.t - extent + f;
      const float* pa =
          a.cthw.data() + (static_cast<size_t>(c) * a.t + fa) * hw;
      const float* pb = b.cthw.data() + (static_cast<size_t>(c) * b.t + f) * hw;
      float* po = out.cthw.data() + (static_cast<size_t>(c) * out.t + f) * hw;
      for (size_t p = 0; p < hw; ++p) {
        po[p] = pa[p] * wa + pb[p] * wb;
      }
    }
  }
  return out;
}

VideoClip slice_time(const VideoClip& src, int t_start, int t_end) {
  t_start = std::max(0, t_start);
  t_end = std::min(src.t, t_end);
  const int nt = std::max(0, t_end - t_start);
  VideoClip out{nt, src.h, src.w, {}};
  const size_t hw = static_cast<size_t>(src.h) * src.w;
  out.cthw.resize(static_cast<size_t>(3) * nt * hw);
  for (int c = 0; c < 3; ++c) {
    const float* ps =
        src.cthw.data() + (static_cast<size_t>(c) * src.t + t_start) * hw;
    float* pd = out.cthw.data() + static_cast<size_t>(c) * nt * hw;
    std::memcpy(pd, ps, static_cast<size_t>(nt) * hw * sizeof(float));
  }
  return out;
}

void run_video_vae_vit_body_batched(H3Runtime& rt, const H3VideoVae& m,
                                    VideoVaeTileWorkspace& w, int num_tiles,
                                    int ny, int nx, int nt, int lh_t, int lw_t,
                                    int H, int W, bool do_stitch = true) {
  cudaStream_t s = rt.stream;
  const int npix = nt * lh_t * lw_t;
  const int C = kVideoLatentChannels, D = kVideoVaeDim;
  const int S = npix + kVideoVaeRegisters + 1;
  const int M_pix = num_tiles * npix;
  const int M_all = num_tiles * S;
  const int M_all_pad = (M_all + 15) & ~15;

  // 1. Batched post_quant_conv + proj_in in BF16 -> assemble F32 hidden stream
  gemm_bf16(rt, w.z_rows_bf16.bf16(), m.post_w.bf16(), m.post_b.bf16(),
            w.post_bf16.bf16(), M_pix, C, C);
  gemm_bf16(rt, w.post_bf16.bf16(), m.proj_in_w.bf16(), m.proj_in_b.bf16(),
            w.proj_bf16.bf16(), M_pix, D, C);
  assemble_video_vae_hidden_f32(w.proj_bf16.bf16(), m.register_tokens.f32(),
                                w.hidden_f32.f32(), num_tiles, npix,
                                kVideoVaeRegisters, S, D, s);

  // 2. Prime layer 0 norm1 (+ inline FP8 quant in FP8 mode)
  if (m.fp8) {
    rms_norm_f32_to_fp8_vec128(w.hidden_f32.f32(), m.blocks[0].norm1.f32(),
                               w.act_fp8.fp8(), w.act_scales.f32(), M_all,
                               M_all_pad, D, kVideoVaeEps, s);
  } else {
    rms_norm_f32_to_bf16(w.hidden_f32.f32(), m.blocks[0].norm1.f32(),
                         w.normed.bf16(), M_all, D, kVideoVaeEps, s);
  }

  // 3. 36-layer Batched Hopper SM90a Transformer VAE stack
  for (int li = 0; li < kVideoVaeLayers; ++li) {
    const VideoVaeBlockW& b = m.blocks[li];

    // Attention branch: batched QKV GEMM -> zero-SMEM coalesced bias+QK-norm+3D RoPE
    // -> Batched Hopper WGMMA FA3 (D=64) -> batched out GEMM ->
    // fused bias + F32 scale1 residual + FFN norm2 (+ inline FP8 quant)!
    if (m.fp8) {
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.qkv_fp8.w.fp8(),
                      w.act_scales.f32(), b.qkv_fp8.scale.f32(), w.qkv.bf16(),
                      M_all_pad, 3 * D, D);
    } else {
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr, w.qkv.bf16(),
                M_all, 3 * D, D);
    }

    split_qkv_bias_norm_rope_vae_bf16(
        w.qkv.bf16(), b.qkv_b.bf16(), w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
        w.cos.f32(), w.sin.f32(), S, kVideoVaeHeads, kVideoVaeRotaryDim,
        kVideoVaeEps, s, num_tiles);

    flash_attn_sm90_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(), w.attn_in.bf16(),
                         S, kVideoVaeHeads, kVideoVaeHeadDim, s, num_tiles);

    if (m.fp8) {
      quantize_fp8_blk128_bf16(w.attn_in.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), M_all, M_all_pad, D, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.out_fp8.w.fp8(),
                      w.act_scales.f32(), b.out_fp8.scale.f32(),
                      w.attn_out.bf16(), M_all_pad, D, D);
      vae_bias_scale_res_rms_norm_to_fp8_vec128(
          w.hidden_f32.f32(), w.attn_out.bf16(), b.out_b.bf16(), b.scale1.f32(),
          b.norm2.f32(), w.act_fp8.fp8(), w.act_scales.f32(), M_all, M_all_pad,
          D, kVideoVaeEps, s);
    } else {
      gemm_bf16(rt, w.attn_in.bf16(), b.out.bf16(), nullptr, w.attn_out.bf16(),
                M_all, D, D);
      vae_bias_scale_res_rms_norm_f32_to_bf16(
          w.hidden_f32.f32(), w.attn_out.bf16(), b.out_b.bf16(), b.scale1.f32(),
          b.norm2.f32(), w.normed.bf16(), M_all, D, kVideoVaeEps, s);
    }

    // FFN branch: batched ff_proj -> coalesced bias+SwiGLU (+ FP8 quant) ->
    // batched ff_down -> fused bias + F32 scale2 residual + next norm1!
    if (m.fp8) {
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                      w.fused.bf16(), M_all_pad, kVideoVaeFfnFused, D);
      bias_swiglu_quant_fp8_vec128_bf16(w.fused.bf16(), b.ff_proj_b.bf16(),
                                        w.act_fp8.fp8(), w.act_scales.f32(),
                                        M_all, M_all_pad, kVideoVaeFfn, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                      w.attn_out.bf16(), M_all_pad, D, kVideoVaeFfn);
      if (li + 1 < kVideoVaeLayers) {
        vae_bias_scale_res_rms_norm_to_fp8_vec128(
            w.hidden_f32.f32(), w.attn_out.bf16(), b.ff_down_b.bf16(),
            b.scale2.f32(), m.blocks[li + 1].norm1.f32(), w.act_fp8.fp8(),
            w.act_scales.f32(), M_all, M_all_pad, D, kVideoVaeEps, s);
      } else {
        bias_scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                                     b.ff_down_b.bf16(), b.scale2.f32(), M_all,
                                     D, s);
      }
    } else {
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                M_all, kVideoVaeFfnFused, D);
      bias_swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), b.ff_proj_b.bf16(),
                             M_all, kVideoVaeFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn_out.bf16(),
                M_all, D, kVideoVaeFfn);
      if (li + 1 < kVideoVaeLayers) {
        vae_bias_scale_res_rms_norm_f32_to_bf16(
            w.hidden_f32.f32(), w.attn_out.bf16(), b.ff_down_b.bf16(),
            b.scale2.f32(), m.blocks[li + 1].norm1.f32(), w.normed.bf16(),
            M_all, D, kVideoVaeEps, s);
      } else {
        bias_scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                                     b.ff_down_b.bf16(), b.scale2.f32(), M_all,
                                     D, s);
      }
    }
  }

  // 4. Batched F32 LayerNorm over patch tokens -> BF16 proj_out -> GPU 3D stitch!
  layer_norm_f32_to_bf16_tiles(w.hidden_f32.f32(), m.norm_out_w.f32(),
                               m.norm_out_b.f32(), w.normed_out_bf16.bf16(),
                               num_tiles, npix, S, D, kVideoVaeEps, s);
  gemm_bf16(rt, w.normed_out_bf16.bf16(), m.proj_out_w.bf16(),
            m.proj_out_b.bf16(), w.out_bf16.bf16(), M_pix, kVideoVaeOutPatchDim,
            D);
  if (do_stitch) {
    video_vae_stitch_3d_tiles_gpu(
        w.out_bf16.bf16(), w.video_f32.f32(), w.y_dst_d.i32(), w.x_dst_d.i32(),
        w.keep_h_d.i32(), w.keep_w_d.i32(), w.ov_y_d.i32(), w.ov_x_d.i32(), ny,
        nx, nt, lh_t, lw_t, H, W, kVaeTemporalCompression,
        kVaeSpatialCompression, s);
  }
}

// Executes the ViT body as a replayed CUDA Graph after warmup; first call runs
// eager, second captures, later calls replay. do_stitch=false is used by
// data-parallel ranks that only produce proj_out patch rows.
void launch_vae_body(H3Runtime& rt, const H3VideoVae& m,
                     VideoVaeTileWorkspace& w, int num_tiles, int ny, int nx,
                     int nt, int lh_t, int lw_t, int H, int W, bool do_stitch,
                     uint64_t active_logic_gen, uint64_t active_layout_epoch) {
  cudaStream_t s = rt.stream;
  const bool guard_ok =
      w.graph_guard.is_valid(active_logic_gen, active_layout_epoch);
  if (w.body_graph && guard_ok && w.graph_model == &m) {
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
    ++w.graph_guard_stats.replays;
    return;
  }
  if (w.warmed) {
    const bool stale_capture = w.graph_guard.captured && !guard_ok;
    w.reset_graph(/*count_invalidation=*/stale_capture,
                  /*preserve_warmed=*/true);
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_video_vae_vit_body_batched(rt, m, w, num_tiles, ny, nx, nt, lh_t,
                                   lw_t, H, W, do_stitch);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_model = &m;
    w.graph_guard.mark_captured(active_logic_gen, active_layout_epoch);
    ++w.graph_guard_stats.captures;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
    return;
  }
  if (w.graph_guard.captured && !guard_ok) {
    w.reset_graph(/*count_invalidation=*/true, /*preserve_warmed=*/false);
  }
  run_video_vae_vit_body_batched(rt, m, w, num_tiles, ny, nx, nt, lh_t, lw_t,
                                 H, W, do_stitch);
  w.warmed = true;
}

// Executes batched 3D tile decoding on GPU and copies [3, out_t, H, W] into
// w.pinned_clip via high-speed pinned DMA (zero pageable page-faults).
const float* decode_clip_spatially_tiled_pinned(
    H3Runtime& rt, const H3VideoVae& m, VideoVaeTileWorkspace& w,
    const float* latents_dev, int nt_full, int lh_full, int lw_full, int t0,
    int nt, bool use_tiling, int* out_t_out, int* out_h_out, int* out_w_out,
    uint64_t active_logic_gen, uint64_t active_layout_epoch) {
  cudaStream_t s = rt.stream;
  const int ratio = kVaeSpatialCompression;
  const int H = lh_full * ratio;
  const int W = lw_full * ratio;

  TileSplit ys, xs;
  if (!use_tiling || (H <= kVideoVaeTileSize && W <= kVideoVaeTileSize)) {
    ys.starts = {0};
    ys.lengths = {H};
    xs.starts = {0};
    xs.lengths = {W};
  } else {
    ys = split_tiles(H, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
    xs = split_tiles(W, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
  }

  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());
  const int num_tiles = ny * nx;
  const int th = ys.lengths[0];
  const int tw = xs.lengths[0];
  const int lh_t = th / ratio;
  const int lw_t = tw / ratio;

  w.ensure(rt.device, num_tiles, ny, nx, nt, lh_t, lw_t, H, W, m.fp8);

  // Build tile coordinates & GPU stitch metadata and upload async.
  std::vector<int> h_ty(num_tiles), h_tx(num_tiles);
  for (int i = 0; i < ny; ++i) {
    for (int j = 0; j < nx; ++j) {
      h_ty[i * nx + j] = ys.starts[i] / ratio;
      h_tx[i * nx + j] = xs.starts[j] / ratio;
    }
  }
  std::vector<int> h_ydst(ny), h_kh(ny), h_ovy(ny);
  int y_cur = 0;
  for (int i = 0; i < ny; ++i) {
    h_ydst[i] = y_cur;
    h_kh[i] = (i < ny - 1) ? (th - ys.overlaps[i]) : th;
    h_ovy[i] = (i > 0) ? ys.overlaps[i - 1] : 0;
    y_cur += h_kh[i];
  }
  std::vector<int> h_xdst(nx), h_kw(nx), h_ovx(nx);
  int x_cur = 0;
  for (int j = 0; j < nx; ++j) {
    h_xdst[j] = x_cur;
    h_kw[j] = (j < nx - 1) ? (tw - xs.overlaps[j]) : tw;
    h_ovx[j] = (j > 0) ? xs.overlaps[j - 1] : 0;
    x_cur += h_kw[j];
  }
  H3_CUDA_CHECK(cudaMemcpyAsync(w.tile_y0.data, h_ty.data(),
                                num_tiles * sizeof(int), cudaMemcpyHostToDevice,
                                s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.tile_x0.data, h_tx.data(),
                                num_tiles * sizeof(int), cudaMemcpyHostToDevice,
                                s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.y_dst_d.data, h_ydst.data(), ny * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.keep_h_d.data, h_kh.data(), ny * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.ov_y_d.data, h_ovy.data(), ny * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.x_dst_d.data, h_xdst.data(), nx * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.keep_w_d.data, h_kw.data(), nx * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.ov_x_d.data, h_ovx.data(), nx * sizeof(int),
                                cudaMemcpyHostToDevice, s));

  // Crop all ny * nx 3D tiles for temporal slice t0 into batched z_rows_bf16.
  crop_batched_cthw_to_rows_bf16(latents_dev, w.z_rows_bf16.bf16(),
                                 w.tile_y0.i32(), w.tile_x0.i32(), num_tiles,
                                 kVideoLatentChannels, nt_full, lh_full,
                                 lw_full, t0, nt, lh_t, lw_t, s);

  // Execute all 36 layers + GPU 3D stitch as ONE CUDA Graph (O(1) CudaGraphGuard)!
  launch_vae_body(rt, m, w, num_tiles, ny, nx, nt, lh_t, lw_t, H, W,
                  /*do_stitch=*/true, active_logic_gen, active_layout_epoch);

  const int out_t = nt * kVaeTemporalCompression;
  const size_t clip_elems = static_cast<size_t>(3) * out_t * H * W;
  H3_CUDA_CHECK(cudaMemcpyAsync(w.pinned_clip, w.video_f32.data,
                                clip_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  rt.sync();
  *out_t_out = out_t;
  *out_h_out = H;
  *out_w_out = W;
  return w.pinned_clip;
}

// Balanced contiguous partition of `num_tiles` tiles across `world` ranks:
// first `rem` ranks take one extra tile. Returns per-rank count and start.
void partition_tiles_balanced(int num_tiles, int world,
                              std::vector<int>* counts,
                              std::vector<int>* starts) {
  counts->assign(world, 0);
  starts->assign(world, 0);
  const int base = num_tiles / world;
  const int rem = num_tiles % world;
  int acc = 0;
  for (int r = 0; r < world; ++r) {
    (*counts)[r] = base + (r < rem ? 1 : 0);
    (*starts)[r] = acc;
    acc += (*counts)[r];
  }
}

void enable_cluster_peer_access(const VideoVaeCluster& cl) {
  for (int i = 0; i < cl.world(); ++i) {
    for (int j = 0; j < cl.world(); ++j) {
      if (i == j) continue;
      int can = 0;
      if (cudaDeviceCanAccessPeer(&can, cl.gpus[i], cl.gpus[j]) !=
              cudaSuccess ||
          !can) {
        throw std::runtime_error(
            "VideoVAE DP requires bidirectional P2P access between GPU " +
            std::to_string(cl.gpus[i]) + " and " +
            std::to_string(cl.gpus[j]));
      }
      H3_CUDA_CHECK(cudaSetDevice(cl.gpus[i]));
      cudaError_t e = cudaDeviceEnablePeerAccess(cl.gpus[j], 0);
      if (e == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else {
        H3_CUDA_CHECK(e);
      }
    }
  }
}

// Data-parallel tile decode: each rank runs its contiguous tile subset through
// the 36-layer ViT body (own CUDA Graph), then rank 0 gathers proj_out rows
// and runs the exact GPU 3D stitch. Returns rank-0 pinned clip pointer.
const float* decode_clip_multigpu_pinned(
    VideoVaeCluster& cl, int nt_full, int lh_full, int lw_full, int t0,
    int nt, bool use_tiling, int* out_t_out, int* out_h_out, int* out_w_out,
    uint64_t active_logic_gen, uint64_t active_layout_epoch) {
  const int world = cl.world();
  const int ratio = kVaeSpatialCompression;
  const int H = lh_full * ratio;
  const int W = lw_full * ratio;

  TileSplit ys, xs;
  if (!use_tiling || (H <= kVideoVaeTileSize && W <= kVideoVaeTileSize)) {
    ys.starts = {0};
    ys.lengths = {H};
    xs.starts = {0};
    xs.lengths = {W};
  } else {
    ys = split_tiles(H, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
    xs = split_tiles(W, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
  }

  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());
  const int num_tiles = ny * nx;
  const int th = ys.lengths[0];
  const int tw = xs.lengths[0];
  const int lh_t = th / ratio;
  const int lw_t = tw / ratio;
  const int npix = nt * lh_t * lw_t;

  std::vector<int> counts, starts;
  partition_tiles_balanced(num_tiles, world, &counts, &starts);

  // Global tile crop origins.
  std::vector<int> h_ty(num_tiles), h_tx(num_tiles);
  for (int i = 0; i < ny; ++i) {
    for (int j = 0; j < nx; ++j) {
      h_ty[i * nx + j] = ys.starts[i] / ratio;
      h_tx[i * nx + j] = xs.starts[j] / ratio;
    }
  }
  // Stitch metadata (identical construction to the single-GPU path).
  std::vector<int> h_ydst(ny), h_kh(ny), h_ovy(ny);
  int y_cur = 0;
  for (int i = 0; i < ny; ++i) {
    h_ydst[i] = y_cur;
    h_kh[i] = (i < ny - 1) ? (th - ys.overlaps[i]) : th;
    h_ovy[i] = (i > 0) ? ys.overlaps[i - 1] : 0;
    y_cur += h_kh[i];
  }
  std::vector<int> h_xdst(nx), h_kw(nx), h_ovx(nx);
  int x_cur = 0;
  for (int j = 0; j < nx; ++j) {
    h_xdst[j] = x_cur;
    h_kw[j] = (j < nx - 1) ? (tw - xs.overlaps[j]) : tw;
    h_ovx[j] = (j > 0) ? xs.overlaps[j - 1] : 0;
    x_cur += h_kw[j];
  }

  // Launch every rank's crop + ViT body independently. No cross-GPU sync
  // occurs inside the 36-layer forward.
  for (int r = 0; r < world; ++r) {
    const int k = counts[r];
    if (k <= 0) continue;
    H3Runtime& rt = *cl.rts[r];
    const H3VideoVae& m = *cl.models[r];
    VideoVaeTileWorkspace& w = *cl.ws[r];
    H3_CUDA_CHECK(cudaSetDevice(cl.gpus[r]));
    w.ensure(cl.gpus[r], k, ny, nx, nt, lh_t, lw_t, H, W, m.fp8);

    std::vector<int> lty(k), ltx(k);
    for (int i = 0; i < k; ++i) {
      const int g = starts[r] + i;
      lty[i] = h_ty[g];
      ltx[i] = h_tx[g];
    }
    H3_CUDA_CHECK(cudaMemcpyAsync(w.tile_y0.data, lty.data(),
                                  k * sizeof(int), cudaMemcpyHostToDevice,
                                  rt.stream));
    H3_CUDA_CHECK(cudaMemcpyAsync(w.tile_x0.data, ltx.data(),
                                  k * sizeof(int), cudaMemcpyHostToDevice,
                                  rt.stream));
    crop_batched_cthw_to_rows_bf16(
        w.z_dev.f32(), w.z_rows_bf16.bf16(), w.tile_y0.i32(),
        w.tile_x0.i32(), k, kVideoLatentChannels, nt_full, lh_full, lw_full,
        t0, nt, lh_t, lw_t, rt.stream);
    launch_vae_body(rt, m, w, k, ny, nx, nt, lh_t, lw_t, H, W,
                     /*do_stitch=*/false, active_logic_gen,
                     active_layout_epoch);
  }

  // Join all ranks before gathering.
  for (int r = 0; r < world; ++r) {
    if (counts[r] > 0) cl.rts[r]->sync();
  }
  enable_cluster_peer_access(cl);

  VideoVaeTileWorkspace& w0 = *cl.ws[0];
  H3Runtime& rt0 = *cl.rts[0];
  H3_CUDA_CHECK(cudaSetDevice(cl.gpus[0]));
  w0.ensure_gather(cl.gpus[0], num_tiles, npix, kVideoVaeOutPatchDim);
  const size_t tile_elems =
      static_cast<size_t>(npix) * kVideoVaeOutPatchDim;
  const size_t tile_bytes = tile_elems * sizeof(Bf16);
  for (int r = 0; r < world; ++r) {
    const int k = counts[r];
    if (k <= 0) continue;
    Bf16* dst = w0.gather_out_bf16.bf16() +
                static_cast<size_t>(starts[r]) * tile_elems;
    const Bf16* src = cl.ws[r]->out_bf16.bf16();
    const size_t bytes = static_cast<size_t>(k) * tile_bytes;
    if (r == 0) {
      H3_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                                   rt0.stream));
    } else {
      H3_CUDA_CHECK(cudaMemcpyPeerAsync(dst, cl.gpus[0], src, cl.gpus[r],
                                       bytes, rt0.stream));
    }
  }

  H3_CUDA_CHECK(cudaMemcpyAsync(w0.y_dst_d.data, h_ydst.data(),
                                ny * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.keep_h_d.data, h_kh.data(),
                                ny * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.ov_y_d.data, h_ovy.data(),
                                ny * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.x_dst_d.data, h_xdst.data(),
                                nx * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.keep_w_d.data, h_kw.data(),
                                nx * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.ov_x_d.data, h_ovx.data(),
                                nx * sizeof(int), cudaMemcpyHostToDevice,
                                rt0.stream));
  video_vae_stitch_3d_tiles_gpu(
      w0.gather_out_bf16.bf16(), w0.video_f32.f32(), w0.y_dst_d.i32(),
      w0.x_dst_d.i32(), w0.keep_h_d.i32(), w0.keep_w_d.i32(),
      w0.ov_y_d.i32(), w0.ov_x_d.i32(), ny, nx, nt, lh_t, lw_t, H, W,
      kVaeTemporalCompression, kVaeSpatialCompression, rt0.stream);

  const int out_t = nt * kVaeTemporalCompression;
  const size_t clip_elems = static_cast<size_t>(3) * out_t * H * W;
  H3_CUDA_CHECK(cudaMemcpyAsync(w0.pinned_clip, w0.video_f32.data,
                                clip_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, rt0.stream));
  rt0.sync();
  *out_t_out = out_t;
  *out_h_out = H;
  *out_w_out = W;
  return w0.pinned_clip;
}

}  // namespace

VideoVaeTileWorkspace::~VideoVaeTileWorkspace() {
  reset_graph();
  if (pinned_clip) {
    cudaFreeHost(pinned_clip);
    pinned_clip = nullptr;
    pinned_clip_elems = 0;
  }
}

void VideoVaeTileWorkspace::ensure_z_dev(int dev, size_t elems) {
  if (device == dev && z_dev_cap >= elems && z_dev.data) return;
  H3_CUDA_CHECK(cudaSetDevice(dev));
  z_dev = DeviceBuf({static_cast<int64_t>(elems)}, DType::kF32);
  z_dev_cap = elems;
}

void VideoVaeTileWorkspace::ensure_gather(int dev, int num_tiles, int npix,
                                           int out_dim) {
  const int need_rows = num_tiles * npix;
  if (device == dev && gather_cap_rows >= need_rows &&
      gather_cap_dim >= out_dim && gather_out_bf16.data)
    return;
  H3_CUDA_CHECK(cudaSetDevice(dev));
  gather_out_bf16 =
      DeviceBuf({static_cast<int64_t>(need_rows), out_dim}, DType::kBF16);
  gather_cap_rows = need_rows;
  gather_cap_dim = out_dim;
}

void VideoVaeTileWorkspace::reset_graph(bool count_invalidation,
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
}

void VideoVaeTileWorkspace::ensure(int dev, int num_tiles, int ny, int nx,
                                   int nt, int lh_t, int lw_t, int H, int W,
                                   bool fp8_mode) {
  if (device == dev && cap_tiles == num_tiles && cap_ny == ny && cap_nx == nx &&
      cap_nt == nt && cap_lh == lh_t && cap_lw == lw_t && cap_H == H &&
      cap_W == W && fp8 == fp8_mode) {
    return;
  }
  reset_graph();
  H3_CUDA_CHECK(cudaSetDevice(dev));
  device = dev;
  cap_tiles = num_tiles;
  cap_ny = ny;
  cap_nx = nx;
  cap_nt = nt;
  cap_lh = lh_t;
  cap_lw = lw_t;
  cap_H = H;
  cap_W = W;
  fp8 = fp8_mode;

  const int npix = nt * lh_t * lw_t;
  const int C = kVideoLatentChannels, D = kVideoVaeDim;
  const int S = npix + kVideoVaeRegisters + 1;
  const int M_pix = num_tiles * npix;
  const int M_all = num_tiles * S;
  const int M_all_pad = (M_all + 15) & ~15;
  const int out_t = nt * kVaeTemporalCompression;

  tile_y0 = DeviceBuf({num_tiles}, DType::kI32);
  tile_x0 = DeviceBuf({num_tiles}, DType::kI32);
  y_dst_d = DeviceBuf({ny}, DType::kI32);
  x_dst_d = DeviceBuf({nx}, DType::kI32);
  keep_h_d = DeviceBuf({ny}, DType::kI32);
  keep_w_d = DeviceBuf({nx}, DType::kI32);
  ov_y_d = DeviceBuf({ny}, DType::kI32);
  ov_x_d = DeviceBuf({nx}, DType::kI32);

  z_rows_bf16 = DeviceBuf({M_pix, C}, DType::kBF16);
  post_bf16 = DeviceBuf({M_pix, C}, DType::kBF16);
  proj_bf16 = DeviceBuf({M_pix, D}, DType::kBF16);
  hidden_f32 = DeviceBuf({M_all, D}, DType::kF32);
  cos = DeviceBuf({S, kVideoVaeRotaryDim}, DType::kF32);
  sin = DeviceBuf({S, kVideoVaeRotaryDim}, DType::kF32);

  normed = fp8_mode ? DeviceBuf() : DeviceBuf({M_all_pad, D}, DType::kBF16);
  qkv = DeviceBuf({M_all_pad, 3 * D}, DType::kBF16);
  q = DeviceBuf({M_all, D}, DType::kBF16);
  kk = DeviceBuf({M_all, D}, DType::kBF16);
  vv = DeviceBuf({M_all, D}, DType::kBF16);
  attn_in = DeviceBuf({M_all, D}, DType::kBF16);
  attn_out = DeviceBuf({M_all_pad, D}, DType::kBF16);
  fused = DeviceBuf({M_all_pad, kVideoVaeFfnFused}, DType::kBF16);
  ff = fp8_mode ? DeviceBuf() : DeviceBuf({M_all_pad, kVideoVaeFfn}, DType::kBF16);

  if (fp8_mode) {
    act_fp8 = DeviceBuf({M_all_pad, kVideoVaeFfn}, DType::kFP8);
    act_scales = DeviceBuf({kVideoVaeFfn / 128, M_all_pad}, DType::kF32);
  } else {
    act_fp8 = DeviceBuf();
    act_scales = DeviceBuf();
  }

  normed_out_bf16 = DeviceBuf({M_pix, D}, DType::kBF16);
  out_bf16 = DeviceBuf({M_pix, kVideoVaeOutPatchDim}, DType::kBF16);
  video_f32 = DeviceBuf({3, out_t, H, W}, DType::kF32);

  const size_t need_pinned = static_cast<size_t>(3) * out_t * H * W;
  if (pinned_clip_elems < need_pinned) {
    if (pinned_clip) cudaFreeHost(pinned_clip);
    pinned_clip = nullptr;
    H3_CUDA_CHECK(cudaHostAlloc(&pinned_clip, need_pinned * sizeof(float),
                                cudaHostAllocDefault));
    pinned_clip_elems = need_pinned;
  }

  const RotaryTable rot =
      build_video_vae_rotary_3d(nt, lh_t, lw_t, kVideoVaeRegisters, 100.0f);
  H3_CUDA_CHECK(cudaMemcpy(cos.data, rot.cos.data(),
                           rot.cos.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin.data, rot.sin.data(),
                           rot.sin.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
}

std::unique_ptr<H3VideoVae> load_video_vae(WeightStore& ws, bool fp8) {
  auto m = std::make_unique<H3VideoVae>();
  const bool use_fp8 = fp8 && has_fp8_vec128_support();
  m->fp8 = use_fp8;

  m->post_w = ws.load_f32_as_bf16("post_quant_conv.weight");
  m->post_b = ws.load_f32_as_bf16("post_quant_conv.bias");
  m->proj_in_w = ws.load_f32_as_bf16("decoder.proj_in.weight");
  m->proj_in_b = ws.load_f32_as_bf16("decoder.proj_in.bias");
  // Match diffusers BF16 register_tokens rounded to BF16 then promoted to F32
  {
    DeviceBuf reg_bf16 = ws.load_f32_as_bf16("decoder.register_tokens");
    m->register_tokens = DeviceBuf({kVideoVaeRegisters, kVideoVaeDim}, DType::kF32);
    bf16_to_f32(reg_bf16.bf16(), m->register_tokens.f32(),
                kVideoVaeRegisters * kVideoVaeDim, nullptr);
  }
  m->norm_out_w = ws.load_f32("decoder.norm_out.weight");
  m->norm_out_b = ws.load_f32("decoder.norm_out.bias");
  m->proj_out_w = ws.load_f32_as_bf16("decoder.proj_out.weight");
  m->proj_out_b = ws.load_f32_as_bf16("decoder.proj_out.bias");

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

  m->blocks.reserve(kVideoVaeLayers);
  for (int i = 0; i < kVideoVaeLayers; ++i) {
    const std::string p =
        "decoder.transformer_blocks." + std::to_string(i) + ".";
    VideoVaeBlockW b;
    b.norm1 = ws.load_f32(p + "norm1.weight");
    b.norm2 = ws.load_f32(p + "norm2.weight");
    b.scale1 = ws.load_f32(p + "scale1");
    b.scale2 = ws.load_f32(p + "scale2");

    // Fuse Q/K/V weights and biases for 1 GEMM instead of 3.
    DeviceBuf wq = ws.load_f32_as_bf16(p + "attn.to_q.weight");
    DeviceBuf wk = ws.load_f32_as_bf16(p + "attn.to_k.weight");
    DeviceBuf wv = ws.load_f32_as_bf16(p + "attn.to_v.weight");
    DeviceBuf qkv_tmp({3 * kVideoVaeDim, kVideoVaeDim}, DType::kBF16);
    const size_t w_bytes =
        static_cast<size_t>(kVideoVaeDim) * kVideoVaeDim * sizeof(Bf16);
    H3_CUDA_CHECK(cudaMemcpy(qkv_tmp.bf16(), wq.bf16(), w_bytes,
                             cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(
        qkv_tmp.bf16() + static_cast<size_t>(kVideoVaeDim) * kVideoVaeDim,
        wk.bf16(), w_bytes, cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(
        qkv_tmp.bf16() + static_cast<size_t>(2 * kVideoVaeDim) * kVideoVaeDim,
        wv.bf16(), w_bytes, cudaMemcpyDeviceToDevice));

    DeviceBuf bq = ws.load_f32_as_bf16(p + "attn.to_q.bias");
    DeviceBuf bk = ws.load_f32_as_bf16(p + "attn.to_k.bias");
    DeviceBuf bv = ws.load_f32_as_bf16(p + "attn.to_v.bias");
    b.qkv_b = DeviceBuf({3 * kVideoVaeDim}, DType::kBF16);
    const size_t b_bytes = static_cast<size_t>(kVideoVaeDim) * sizeof(Bf16);
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16(), bq.bf16(), b_bytes,
                             cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16() + kVideoVaeDim, bk.bf16(), b_bytes,
                             cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16() + 2 * kVideoVaeDim, bv.bf16(),
                             b_bytes, cudaMemcpyDeviceToDevice));

    b.out_b = ws.load_f32_as_bf16(p + "attn.to_out.0.bias");
    b.ff_proj_b = ws.load_f32_as_bf16(p + "ff.net.0.proj.bias");
    b.ff_down_b = ws.load_f32_as_bf16(p + "ff.net.2.bias");

    if (use_fp8) {
      b.qkv_fp8 = quantize_weight_vec128(qkv_tmp, 3 * kVideoVaeDim, kVideoVaeDim);
      DeviceBuf wout = ws.load_f32_as_bf16(p + "attn.to_out.0.weight");
      b.out_fp8 = quantize_weight_vec128(wout, kVideoVaeDim, kVideoVaeDim);
      DeviceBuf wffp = ws.load_f32_as_bf16(p + "ff.net.0.proj.weight");
      b.ff_proj_fp8 =
          quantize_weight_vec128(wffp, kVideoVaeFfnFused, kVideoVaeDim);
      DeviceBuf wffd = ws.load_f32_as_bf16(p + "ff.net.2.weight");
      b.ff_down_fp8 = quantize_weight_vec128(wffd, kVideoVaeDim, kVideoVaeFfn);
    } else {
      b.qkv_w = std::move(qkv_tmp);
      b.out = ws.load_f32_as_bf16(p + "attn.to_out.0.weight");
      b.ff_proj = ws.load_f32_as_bf16(p + "ff.net.0.proj.weight");
      b.ff_down = ws.load_f32_as_bf16(p + "ff.net.2.weight");
    }
    m->blocks.push_back(std::move(b));
  }
  return m;
}

std::vector<float> video_vae_decode(H3Runtime& rt, const H3VideoVae& m,
                                    const float* latents_host, int nt, int lh,
                                    int lw, int* out_frames, bool use_tiling,
                                    VideoVaeTileWorkspace* ws_ptr,
                                    uint64_t active_logic_gen,
                                    uint64_t active_layout_epoch,
                                    VideoVaeCluster* cluster) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));

  // Exact AutoencoderKLMiniMaxH3._decode temporal chunking + cross-fade.
  const int tokens_chunk = kVaeTokensChunkSize;        // 5
  const int token_drop = kVaeTokenDrop;                // 3
  const int temporal_ratio = kVaeTemporalCompression;  // 4
  const int chunk_num_frames = tokens_chunk * temporal_ratio;  // 20

  const int num_tokens = nt + token_drop;
  const int pad_tokens = (tokens_chunk - (num_tokens % tokens_chunk)) % tokens_chunk;
  const int num_chunks = (num_tokens + pad_tokens) / tokens_chunk - (token_drop > 0 ? 1 : 0);
  const int nt_padded = nt + pad_tokens;

  VideoVaeTileWorkspace local_ws;
  VideoVaeTileWorkspace& ws = ws_ptr ? *ws_ptr : local_ws;
  const size_t z_elems =
      static_cast<size_t>(kVideoLatentChannels) * nt_padded * lh * lw;
  // Build the padded latent host buffer once (small: ~0.4 MiB for 22 frames).
  std::vector<float> z_host(z_elems);
  if (pad_tokens == 0) {
    std::memcpy(z_host.data(), latents_host, z_elems * sizeof(float));
  } else {
    const size_t hw = static_cast<size_t>(lh) * lw;
    for (int c = 0; c < kVideoLatentChannels; ++c) {
      const float* src_c = latents_host + static_cast<size_t>(c) * nt * hw;
      float* dst_c = z_host.data() + static_cast<size_t>(c) * nt_padded * hw;
      std::memcpy(dst_c, src_c, static_cast<size_t>(nt) * hw * sizeof(float));
      for (int p = 0; p < pad_tokens; ++p) {
        std::memcpy(dst_c + static_cast<size_t>(nt + p) * hw,
                    src_c + static_cast<size_t>(nt - 1) * hw,
                    hw * sizeof(float));
      }
    }
  }
  const bool use_cluster = (cluster != nullptr && cluster->world() >= 2);
  if (use_cluster) {
    for (int r = 0; r < cluster->world(); ++r) {
      VideoVaeTileWorkspace& wr = *cluster->ws[r];
      wr.ensure_z_dev(cluster->gpus[r], z_elems);
      H3_CUDA_CHECK(cudaSetDevice(cluster->gpus[r]));
      H3_CUDA_CHECK(cudaMemcpyAsync(wr.z_dev.data, z_host.data(),
                                    z_elems * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    cluster->rts[r]->stream));
    }
    H3_CUDA_CHECK(cudaSetDevice(rt.device));
  } else {
    ws.ensure_z_dev(rt.device, z_elems);
    H3_CUDA_CHECK(cudaMemcpyAsync(ws.z_dev.data, z_host.data(),
                                  z_elems * sizeof(float),
                                  cudaMemcpyHostToDevice, rt.stream));
  }

  // Clip backend dispatch: data-parallel multi-GPU tiles or the exact
  // single-GPU batched path. Both return a pinned [3,out_t,H,W] clip.
  auto run_clip = [&](int t0, int clip_nt, int* out_t, int* out_h,
                      int* out_w) -> const float* {
    if (use_cluster) {
      return decode_clip_multigpu_pinned(
          *cluster, nt_padded, lh, lw, t0, clip_nt, use_tiling, out_t, out_h,
          out_w, active_logic_gen, active_layout_epoch);
    }
    return decode_clip_spatially_tiled_pinned(
        rt, m, ws, ws.z_dev.f32(), nt_padded, lh, lw, t0, clip_nt, use_tiling,
        out_t, out_h, out_w, active_logic_gen, active_layout_epoch);
  };

  const int H = lh * kVaeSpatialCompression;
  const int W = lw * kVaeSpatialCompression;
  const size_t pix_hw = static_cast<size_t>(H) * W;

  // Fast zero-temporary path for single temporal chunk (e.g., 22 frames).
  if (num_chunks == 1) {
    const int clip_nt = std::min(tokens_chunk + kVaeTokenOverlap, nt_padded);
    int out_t = 0, out_h = 0, out_w = 0;
    const float* clip_ptr = run_clip(0, clip_nt, &out_t, &out_h, &out_w);
    const int sub0_start = kVaeFramePrePadding;
    const int sub0_len =
        std::max(0, std::min(chunk_num_frames, out_t) - kVaeFramePrePadding);
    const int sub1_start = chunk_num_frames + kVaeFramePrePadding;
    const int sub1_len =
        (token_drop > 0) ? std::max(0, out_t - sub1_start) : 0;
    const int total_frames = sub0_len + sub1_len;
    int keep_frames = total_frames;
    if (pad_tokens > 0) {
      const int intra_tail = kVaeClipLength % temporal_ratio;
      int pad_frames = 0;
      for (int k = 0; k < pad_tokens; ++k) {
        pad_frames +=
            (intra_tail && ((nt + k) % tokens_chunk == 0)) ? intra_tail
                                                           : temporal_ratio;
      }
      keep_frames = std::max(0, total_frames - pad_frames);
    }
    std::vector<float> out(static_cast<size_t>(3) * keep_frames * pix_hw);
    for (int c = 0; c < 3; ++c) {
      const float* src_c = clip_ptr + static_cast<size_t>(c) * out_t * pix_hw;
      float* dst_c = out.data() + static_cast<size_t>(c) * keep_frames * pix_hw;
      const int k0 = std::min(sub0_len, keep_frames);
      if (k0 > 0) {
        std::memcpy(dst_c, src_c + static_cast<size_t>(sub0_start) * pix_hw,
                    static_cast<size_t>(k0) * pix_hw * sizeof(float));
      }
      const int k1 = std::min(sub1_len, keep_frames - k0);
      if (k1 > 0) {
        std::memcpy(dst_c + static_cast<size_t>(k0) * pix_hw,
                    src_c + static_cast<size_t>(sub1_start) * pix_hw,
                    static_cast<size_t>(k1) * pix_hw * sizeof(float));
      }
    }
    if (out_frames) *out_frames = keep_frames;
    return out;
  }

  std::vector<VideoClip> decoded_chunks;
  bool has_overlap = false;
  VideoClip overlap;

  for (int i = 0; i < num_chunks; ++i) {
    const int start = i * tokens_chunk;
    const int clip_nt = std::min(tokens_chunk + kVaeTokenOverlap, nt_padded - start);
    int out_t = 0, out_h = 0, out_w = 0;
    const float* clip_ptr = run_clip(start, clip_nt, &out_t, &out_h, &out_w);
    VideoClip clip{out_t, out_h, out_w, {}};
    clip.cthw.assign(clip_ptr,
                     clip_ptr + static_cast<size_t>(3) * out_t * out_h * out_w);
    const int num_sub = (token_drop > 0) ? 2 : 1;
    for (int j = 0; j < num_sub; ++j) {
      const int frame_start = j * chunk_num_frames;
      VideoClip sub = slice_time(clip, frame_start, frame_start + chunk_num_frames);
      sub = slice_time(sub, kVaeFramePrePadding, sub.t);
      if (j == 0) {
        if (has_overlap) {
          sub = blend_dim_t(overlap, sub, kVaeFrameOverlap);
        }
        decoded_chunks.push_back(std::move(sub));
      } else {
        overlap = std::move(sub);
        has_overlap = true;
      }
    }
  }
  if (has_overlap) {
    decoded_chunks.push_back(std::move(overlap));
  }

  int total_frames = 0;
  for (const auto& c : decoded_chunks) total_frames += c.t;

  // Trim trailing frames produced by pad_tokens.
  int keep_frames = total_frames;
  if (pad_tokens > 0) {
    const int intra_tail = kVaeClipLength % temporal_ratio;  // 1
    int pad_frames = 0;
    for (int k = 0; k < pad_tokens; ++k) {
      if (intra_tail && ((nt + k) % tokens_chunk == 0)) {
        pad_frames += intra_tail;
      } else {
        pad_frames += temporal_ratio;
      }
    }
    keep_frames = std::max(0, total_frames - pad_frames);
  }

  std::vector<float> out(static_cast<size_t>(3) * keep_frames * pix_hw);

  int dst_f = 0;
  for (const auto& chunk : decoded_chunks) {
    const int copy_f = std::min(chunk.t, keep_frames - dst_f);
    if (copy_f <= 0) break;
    for (int c = 0; c < 3; ++c) {
      const float* src = chunk.cthw.data() + static_cast<size_t>(c) * chunk.t * pix_hw;
      float* dst = out.data() + (static_cast<size_t>(c) * keep_frames + dst_f) * pix_hw;
      std::memcpy(dst, src, static_cast<size_t>(copy_f) * pix_hw * sizeof(float));
    }
    dst_f += copy_f;
  }

  if (out_frames) *out_frames = keep_frames;
  return out;
}

}  // namespace umminfer::h3_video
