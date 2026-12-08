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

VideoClip blend_dim_h(const VideoClip& a, const VideoClip& b, int extent) {
  extent = std::min({a.h, b.h, extent});
  VideoClip out = b;
  const size_t ahw = static_cast<size_t>(a.h) * a.w;
  const size_t bhw = static_cast<size_t>(b.h) * b.w;
  for (int c = 0; c < 3; ++c) {
    for (int f = 0; f < b.t; ++f) {
      const float* pa =
          a.cthw.data() + (static_cast<size_t>(c) * a.t + f) * ahw;
      const float* pb =
          b.cthw.data() + (static_cast<size_t>(c) * b.t + f) * bhw;
      float* po = out.cthw.data() + (static_cast<size_t>(c) * out.t + f) * bhw;
      for (int y = 0; y < extent; ++y) {
        const float wb = static_cast<float>(y) / static_cast<float>(extent);
        const float wa = 1.0f - wb;
        const int ya = a.h - extent + y;
        for (int x = 0; x < b.w; ++x) {
          po[y * b.w + x] = pa[ya * a.w + x] * wa + pb[y * b.w + x] * wb;
        }
      }
    }
  }
  return out;
}

VideoClip blend_dim_w(const VideoClip& a, const VideoClip& b, int extent) {
  extent = std::min({a.w, b.w, extent});
  VideoClip out = b;
  const size_t ahw = static_cast<size_t>(a.h) * a.w;
  const size_t bhw = static_cast<size_t>(b.h) * b.w;
  for (int c = 0; c < 3; ++c) {
    for (int f = 0; f < b.t; ++f) {
      const float* pa =
          a.cthw.data() + (static_cast<size_t>(c) * a.t + f) * ahw;
      const float* pb =
          b.cthw.data() + (static_cast<size_t>(c) * b.t + f) * bhw;
      float* po = out.cthw.data() + (static_cast<size_t>(c) * out.t + f) * bhw;
      for (int y = 0; y < b.h; ++y) {
        for (int x = 0; x < extent; ++x) {
          const float wb = static_cast<float>(x) / static_cast<float>(extent);
          const float wa = 1.0f - wb;
          const int xa = a.w - extent + x;
          po[y * b.w + x] = pa[y * a.w + xa] * wa + pb[y * b.w + x] * wb;
        }
      }
    }
  }
  return out;
}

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

void run_video_vae_vit_body(H3Runtime& rt, const H3VideoVae& m,
                            VideoVaeTileWorkspace& w, int nt, int lh, int lw) {
  cudaStream_t s = rt.stream;
  const int npix = nt * lh * lw;
  const int C = kVideoLatentChannels, D = kVideoVaeDim;
  const int S = npix + kVideoVaeRegisters + 1;
  const int S_pad = (S + 15) & ~15;

  // post_quant_conv + proj_in in BF16 (matching diffusers torch_dtype=bfloat16)
  gemm_bf16(rt, w.z_rows_bf16.bf16(), m.post_w.bf16(), m.post_b.bf16(),
            w.post_bf16.bf16(), npix, C, C);
  gemm_bf16(rt, w.post_bf16.bf16(), m.proj_in_w.bf16(), m.proj_in_b.bf16(),
            w.proj_bf16.bf16(), npix, D, C);

  // Assemble F32 residual stream: [patches(npix), register_tokens(4), zero(1)]
  bf16_to_f32(w.proj_bf16.bf16(), w.hidden_f32.f32(), npix * D, s);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      w.hidden_f32.f32() + static_cast<size_t>(npix) * D,
      m.register_tokens.f32(),
      static_cast<size_t>(kVideoVaeRegisters) * D * sizeof(float),
      cudaMemcpyDeviceToDevice, s));
  H3_CUDA_CHECK(cudaMemsetAsync(
      w.hidden_f32.f32() + static_cast<size_t>(npix + kVideoVaeRegisters) * D,
      0, static_cast<size_t>(D) * sizeof(float), s));

  for (int li = 0; li < kVideoVaeLayers; ++li) {
    const VideoVaeBlockW& b = m.blocks[li];

    // Attention branch:
    //   F32 norm1 (+ inline FP8 quant) -> QKV GEMM -> fused bias+split+QK-norm+3D RoPE
    //   -> SM90 Tensor-Core FlashAttention-2 -> out GEMM -> fused bias+F32 scale1 residual
    if (m.fp8) {
      rms_norm_f32_to_fp8_vec128(w.hidden_f32.f32(), b.norm1.f32(),
                                 w.act_fp8.fp8(), w.act_scales.f32(), S, S_pad,
                                 D, kVideoVaeEps, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.qkv_fp8.w.fp8(),
                      w.act_scales.f32(), b.qkv_fp8.scale.f32(), w.qkv.bf16(),
                      S_pad, 3 * D, D);
    } else {
      rms_norm_f32_to_bf16(w.hidden_f32.f32(), b.norm1.f32(), w.normed.bf16(),
                           S, D, kVideoVaeEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.qkv_w.bf16(), nullptr, w.qkv.bf16(), S,
                3 * D, D);
    }

    split_qkv_bias_norm_rope_vae_bf16(
        w.qkv.bf16(), b.qkv_b.bf16(), w.q.bf16(), w.kk.bf16(), w.vv.bf16(),
        w.cos.f32(), w.sin.f32(), S, kVideoVaeHeads, kVideoVaeRotaryDim,
        kVideoVaeEps, s);

    flash_attn_sm90_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(), w.attn_in.bf16(),
                         S, kVideoVaeHeads, kVideoVaeHeadDim, s);

    if (m.fp8) {
      quantize_fp8_vec128_bf16(w.attn_in.bf16(), w.act_fp8.fp8(),
                               w.act_scales.f32(), S, S_pad, D, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.out_fp8.w.fp8(),
                      w.act_scales.f32(), b.out_fp8.scale.f32(),
                      w.attn_out.bf16(), S_pad, D, D);
    } else {
      gemm_bf16(rt, w.attn_in.bf16(), b.out.bf16(), nullptr, w.attn_out.bf16(),
                S, D, D);
    }
    bias_scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                                 b.out_b.bf16(), b.scale1.f32(), S, D, s);

    // FFN branch:
    //   F32 norm2 (+ inline FP8 quant) -> ff_proj GEMM -> fused bias+SwiGLU (+ inline FP8 quant)
    //   -> ff_down GEMM -> fused bias+F32 scale2 residual
    if (m.fp8) {
      rms_norm_f32_to_fp8_vec128(w.hidden_f32.f32(), b.norm2.f32(),
                                 w.act_fp8.fp8(), w.act_scales.f32(), S, S_pad,
                                 D, kVideoVaeEps, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_proj_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_proj_fp8.scale.f32(),
                      w.fused.bf16(), S_pad, kVideoVaeFfnFused, D);
      bias_swiglu_quant_fp8_vec128_bf16(w.fused.bf16(), b.ff_proj_b.bf16(),
                                        w.act_fp8.fp8(), w.act_scales.f32(), S,
                                        S_pad, kVideoVaeFfn, s);
      gemm_fp8_vec128(rt, w.act_fp8.fp8(), b.ff_down_fp8.w.fp8(),
                      w.act_scales.f32(), b.ff_down_fp8.scale.f32(),
                      w.attn_out.bf16(), S_pad, D, kVideoVaeFfn);
    } else {
      rms_norm_f32_to_bf16(w.hidden_f32.f32(), b.norm2.f32(), w.normed.bf16(),
                           S, D, kVideoVaeEps, s);
      gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), nullptr, w.fused.bf16(),
                S, kVideoVaeFfnFused, D);
      bias_swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), b.ff_proj_b.bf16(), S,
                             kVideoVaeFfn, s);
      gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), nullptr, w.attn_out.bf16(),
                S, D, kVideoVaeFfn);
    }
    bias_scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                                 b.ff_down_b.bf16(), b.scale2.f32(), S, D, s);
  }

  // F32 LayerNorm -> BF16 proj_out over the first npix tokens only
  layer_norm_f32_to_bf16(w.hidden_f32.f32(), m.norm_out_w.f32(),
                         m.norm_out_b.f32(), w.normed_out_bf16.bf16(), npix, D,
                         kVideoVaeEps, s);
  gemm_bf16(rt, w.normed_out_bf16.bf16(), m.proj_out_w.bf16(),
            m.proj_out_b.bf16(), w.out_bf16.bf16(), npix, kVideoVaeOutPatchDim,
            D);
  video_rows_bf16_to_cthw_f32(w.out_bf16.bf16(), w.video_f32.f32(), nt, lh, lw,
                              kVaeTemporalCompression, kVaeSpatialCompression,
                              s);
}

VideoClip decode_single_3d_tile(H3Runtime& rt, const H3VideoVae& m,
                                VideoVaeTileWorkspace& w,
                                const float* latents_dev, int nt_full,
                                int lh_full, int lw_full, int t0, int y0,
                                int x0, int nt, int lh, int lw) {
  cudaStream_t s = rt.stream;
  w.ensure(rt.device, nt, lh, lw, m.fp8);

  crop_cthw_to_rows_bf16(latents_dev, w.z_rows_bf16.bf16(),
                         kVideoLatentChannels, nt_full, lh_full, lw_full, t0,
                         y0, x0, nt, lh, lw, s);

  if (w.body_graph && w.graph_model == &m) {
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else if (w.warmed) {
    w.reset_graph();
    w.warmed = true;
    H3_CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph = nullptr;
    H3_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    run_video_vae_vit_body(rt, m, w, nt, lh, lw);
    H3_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    H3_CUDA_CHECK(cudaGraphInstantiate(&w.body_graph, graph, 0));
    H3_CUDA_CHECK(cudaGraphDestroy(graph));
    w.graph_model = &m;
    H3_CUDA_CHECK(cudaGraphLaunch(w.body_graph, s));
  } else {
    run_video_vae_vit_body(rt, m, w, nt, lh, lw);
    w.warmed = true;
  }

  const int out_t = nt * kVaeTemporalCompression;
  const int out_h = lh * kVaeSpatialCompression;
  const int out_w = lw * kVaeSpatialCompression;
  VideoClip clip{out_t, out_h, out_w, {}};
  clip.cthw.resize(static_cast<size_t>(3) * out_t * out_h * out_w);
  H3_CUDA_CHECK(cudaMemcpyAsync(clip.cthw.data(), w.video_f32.data,
                                clip.cthw.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  rt.sync();
  return clip;
}

VideoClip decode_clip_spatially_tiled(H3Runtime& rt, const H3VideoVae& m,
                                      VideoVaeTileWorkspace& w,
                                      const float* latents_dev, int nt_full,
                                      int lh_full, int lw_full, int t0, int nt,
                                      bool use_tiling) {
  const int ratio = kVaeSpatialCompression;
  const int H = lh_full * ratio;
  const int W = lw_full * ratio;
  if (!use_tiling || (H <= kVideoVaeTileSize && W <= kVideoVaeTileSize)) {
    return decode_single_3d_tile(rt, m, w, latents_dev, nt_full, lh_full,
                                 lw_full, t0, 0, 0, nt, lh_full, lw_full);
  }

  const TileSplit ys =
      split_tiles(H, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
  const TileSplit xs =
      split_tiles(W, kVideoVaeTileSize, kVideoVaeTileMinOverlap, ratio);
  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());

  std::vector<std::vector<VideoClip>> tiles(ny, std::vector<VideoClip>(nx));
  for (int i = 0; i < ny; ++i) {
    for (int j = 0; j < nx; ++j) {
      tiles[i][j] = decode_single_3d_tile(
          rt, m, w, latents_dev, nt_full, lh_full, lw_full, t0,
          ys.starts[i] / ratio, xs.starts[j] / ratio, nt, ys.lengths[i] / ratio,
          xs.lengths[j] / ratio);
    }
  }

  const int out_t = nt * kVaeTemporalCompression;
  VideoClip out{out_t, H, W, {}};
  out.cthw.resize(static_cast<size_t>(3) * out_t * H * W);

  int y_dst = 0;
  for (int i = 0; i < ny; ++i) {
    int x_dst = 0;
    int row_h = 0;
    for (int j = 0; j < nx; ++j) {
      VideoClip t = tiles[i][j];
      if (i > 0) t = blend_dim_h(tiles[i - 1][j], t, ys.overlaps[i - 1]);
      if (j > 0) t = blend_dim_w(tiles[i][j - 1], t, xs.overlaps[j - 1]);
      const int keep_h = (i < ny - 1) ? (t.h - ys.overlaps[i]) : t.h;
      const int keep_w = (j < nx - 1) ? (t.w - xs.overlaps[j]) : t.w;
      for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < out_t; ++f) {
          const float* src =
              t.cthw.data() + (static_cast<size_t>(c) * out_t + f) * t.h * t.w;
          float* dst =
              out.cthw.data() + (static_cast<size_t>(c) * out_t + f) * H * W;
          for (int yy = 0; yy < keep_h; ++yy) {
            std::copy_n(src + static_cast<size_t>(yy) * t.w, keep_w,
                        dst + static_cast<size_t>(y_dst + yy) * W + x_dst);
          }
        }
      }
      x_dst += keep_w;
      row_h = keep_h;
    }
    y_dst += row_h;
  }
  return out;
}

}  // namespace

VideoVaeTileWorkspace::~VideoVaeTileWorkspace() { reset_graph(); }

void VideoVaeTileWorkspace::reset_graph() {
  if (body_graph) {
    if (device >= 0) cudaSetDevice(device);
    cudaGraphExecDestroy(body_graph);
    body_graph = nullptr;
  }
  warmed = false;
  graph_model = nullptr;
}

void VideoVaeTileWorkspace::ensure(int dev, int nt, int lh, int lw,
                                   bool fp8_mode) {
  if (device == dev && cap_nt == nt && cap_lh == lh && cap_lw == lw &&
      fp8 == fp8_mode) {
    return;
  }
  reset_graph();
  H3_CUDA_CHECK(cudaSetDevice(dev));
  device = dev;
  cap_nt = nt;
  cap_lh = lh;
  cap_lw = lw;
  fp8 = fp8_mode;

  const int npix = nt * lh * lw;
  const int C = kVideoLatentChannels, D = kVideoVaeDim;
  const int S = npix + kVideoVaeRegisters + 1;
  const int S_pad = (S + 15) & ~15;
  const int out_t = nt * kVaeTemporalCompression;
  const int out_h = lh * kVaeSpatialCompression;
  const int out_w = lw * kVaeSpatialCompression;

  z_rows_bf16 = DeviceBuf({npix, C}, DType::kBF16);
  post_bf16 = DeviceBuf({npix, C}, DType::kBF16);
  proj_bf16 = DeviceBuf({npix, D}, DType::kBF16);
  hidden_f32 = DeviceBuf({S, D}, DType::kF32);
  cos = DeviceBuf({S, kVideoVaeRotaryDim}, DType::kF32);
  sin = DeviceBuf({S, kVideoVaeRotaryDim}, DType::kF32);

  normed = fp8_mode ? DeviceBuf() : DeviceBuf({S_pad, D}, DType::kBF16);
  qkv = DeviceBuf({S_pad, 3 * D}, DType::kBF16);
  q = DeviceBuf({S, D}, DType::kBF16);
  kk = DeviceBuf({S, D}, DType::kBF16);
  vv = DeviceBuf({S, D}, DType::kBF16);
  attn_in = DeviceBuf({S, D}, DType::kBF16);
  attn_out = DeviceBuf({S_pad, D}, DType::kBF16);
  fused = DeviceBuf({S_pad, kVideoVaeFfnFused}, DType::kBF16);
  ff = fp8_mode ? DeviceBuf() : DeviceBuf({S_pad, kVideoVaeFfn}, DType::kBF16);

  if (fp8_mode) {
    act_fp8 = DeviceBuf({S_pad, kVideoVaeFfn}, DType::kFP8);
    act_scales = DeviceBuf({kVideoVaeFfn / 128, S_pad}, DType::kF32);
  } else {
    act_fp8 = DeviceBuf();
    act_scales = DeviceBuf();
  }

  normed_out_bf16 = DeviceBuf({npix, D}, DType::kBF16);
  out_bf16 = DeviceBuf({npix, kVideoVaeOutPatchDim}, DType::kBF16);
  video_f32 = DeviceBuf({3, out_t, out_h, out_w}, DType::kF32);

  const RotaryTable rot =
      build_video_vae_rotary_3d(nt, lh, lw, kVideoVaeRegisters, 100.0f);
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
                                    VideoVaeTileWorkspace* ws_ptr) {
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

  // Pad latent frames by repeating last frame if needed.
  std::vector<float> z_pad(static_cast<size_t>(kVideoLatentChannels) * nt_padded * lh * lw);
  const size_t hw = static_cast<size_t>(lh) * lw;
  for (int c = 0; c < kVideoLatentChannels; ++c) {
    const float* src_c = latents_host + static_cast<size_t>(c) * nt * hw;
    float* dst_c = z_pad.data() + static_cast<size_t>(c) * nt_padded * hw;
    std::memcpy(dst_c, src_c, static_cast<size_t>(nt) * hw * sizeof(float));
    for (int p = 0; p < pad_tokens; ++p) {
      std::memcpy(dst_c + static_cast<size_t>(nt + p) * hw,
                  src_c + static_cast<size_t>(nt - 1) * hw,
                  hw * sizeof(float));
    }
  }

  DeviceBuf z_dev({kVideoLatentChannels, nt_padded, lh, lw}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(z_dev.data, z_pad.data(),
                           z_pad.size() * sizeof(float),
                           cudaMemcpyHostToDevice));

  VideoVaeTileWorkspace local_ws;
  VideoVaeTileWorkspace& ws = ws_ptr ? *ws_ptr : local_ws;
  std::vector<VideoClip> decoded_chunks;
  bool has_overlap = false;
  VideoClip overlap;

  for (int i = 0; i < num_chunks; ++i) {
    const int start = i * tokens_chunk;
    const int clip_nt = std::min(tokens_chunk + kVaeTokenOverlap, nt_padded - start);
    VideoClip clip = decode_clip_spatially_tiled(
        rt, m, ws, z_dev.f32(), nt_padded, lh, lw, start, clip_nt, use_tiling);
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

  const int H = lh * kVaeSpatialCompression;
  const int W = lw * kVaeSpatialCompression;
  const size_t pix_hw = static_cast<size_t>(H) * W;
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
