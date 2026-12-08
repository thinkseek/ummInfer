// SPDX-License-Identifier: Apache-2.0
#include "vae.hpp"

#include "embeddings.hpp"
#include "kernels.hpp"
#include "layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace umminfer::h3 {
namespace {

// Extract tile [c, lh_t, lw_t] from full latent [c, lh_full, lw_full] into
// row-major tokens [lh_t * lw_t, c].
__global__ void crop_chw_to_rows_k(const float* chw, float* rows, int c,
                                   int lh_full, int lw_full, int y0, int x0,
                                   int lh_t, int lw_t) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int npix = lh_t * lw_t;
  if (idx >= npix * c) return;
  int token = idx / c;
  int cc = idx % c;
  int ty = token / lw_t;
  int tx = token % lw_t;
  rows[idx] =
      chw[(static_cast<size_t>(cc) * lh_full + (y0 + ty)) * lw_full + (x0 + tx)];
}

// rows [H*W, 3*16*16] -> CHW RGB [3, H*16, W*16], patch view/permute.
__global__ void rows_to_image_k(const float* rows, float* rgb, int lh, int lw,
                                int ps) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int out_pix = lh * ps * lw * ps * 3;
  if (idx >= out_pix) return;
  const int c = idx / (lh * ps * lw * ps);
  int rem = idx % (lh * ps * lw * ps);
  const int oy = rem / (lw * ps);
  const int ox = rem % (lw * ps);
  const int iy = oy / ps, dy = oy % ps;
  const int ix = ox / ps, dx = ox % ps;
  const int token = iy * lw + ix;
  const int feat = c * ps * ps + dy * ps + dx;
  rgb[idx] = rows[static_cast<size_t>(token) * (3 * ps * ps) + feat];
}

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
  while (tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0)
    ++num_tiles;
  out.overlaps.assign(num_tiles - 1, min_overlap);
  int sum_ov = min_overlap * (num_tiles - 1);
  int remaining = tile_size * num_tiles - sum_ov - length;
  for (int i = 0; i < remaining / ratio; ++i)
    out.overlaps[i % (num_tiles - 1)] += ratio;
  out.starts.push_back(0);
  for (int i = 0; i < num_tiles - 1; ++i)
    out.starts.push_back(out.starts.back() + tile_size - out.overlaps[i]);
  out.lengths.assign(num_tiles, tile_size);
  return out;
}

struct TileImg {
  int h = 0, w = 0;
  std::vector<float> chw;  // [3, h, w]
};

TileImg blend_h(const TileImg& a, const TileImg& b, int extent) {
  extent = std::min({a.h, b.h, extent});
  TileImg out{b.h, b.w, b.chw};
  for (int c = 0; c < 3; ++c) {
    const float* pa = a.chw.data() + static_cast<size_t>(c) * a.h * a.w;
    const float* pb = b.chw.data() + static_cast<size_t>(c) * b.h * b.w;
    float* po = out.chw.data() + static_cast<size_t>(c) * out.h * out.w;
    for (int y = 0; y < extent; ++y) {
      const float wb = static_cast<float>(y) / static_cast<float>(extent);
      const float wa = 1.0f - wb;
      const int ya = a.h - extent + y;
      for (int x = 0; x < b.w; ++x)
        po[y * b.w + x] = pa[ya * a.w + x] * wa + pb[y * b.w + x] * wb;
    }
  }
  return out;
}

TileImg blend_w(const TileImg& a, const TileImg& b, int extent) {
  extent = std::min({a.w, b.w, extent});
  TileImg out{b.h, b.w, b.chw};
  for (int c = 0; c < 3; ++c) {
    const float* pa = a.chw.data() + static_cast<size_t>(c) * a.h * a.w;
    const float* pb = b.chw.data() + static_cast<size_t>(c) * b.h * b.w;
    float* po = out.chw.data() + static_cast<size_t>(c) * out.h * out.w;
    for (int y = 0; y < b.h; ++y) {
      for (int x = 0; x < extent; ++x) {
        const float wb = static_cast<float>(x) / static_cast<float>(extent);
        const float wa = 1.0f - wb;
        const int xa = a.w - extent + x;
        po[y * b.w + x] = pa[y * a.w + xa] * wa + pb[y * b.w + x] * wb;
      }
    }
  }
  return out;
}

struct VaeTileWorkspace {
  int cap_lh = 0, cap_lw = 0;
  DeviceBuf z_rows, post, proj, hidden_f32;
  DeviceBuf cos, sin;
  DeviceBuf normed, q, kk, vv, attn_in, attn_out, fused, ff;
  DeviceBuf scores_f32, probs_bf16;
  DeviceBuf normed_f32, out_f32, rgb;

  void ensure(int device, int lh, int lw) {
    if (cap_lh == lh && cap_lw == lw) return;
    H3_CUDA_CHECK(cudaSetDevice(device));
    cap_lh = lh;
    cap_lw = lw;
    const int npix = lh * lw;
    const int C = kLatentChannels, D = kVaeDim;
    const int S = npix + kVaeRegisters + 1;
    const int H = lh * kVaeCompression, W = lw * kVaeCompression;

    z_rows = DeviceBuf({npix, C}, DType::kF32);
    post = DeviceBuf({npix, C}, DType::kF32);
    proj = DeviceBuf({npix, D}, DType::kF32);
    hidden_f32 = DeviceBuf({S, D}, DType::kF32);
    cos = DeviceBuf({S, 32}, DType::kF32);
    sin = DeviceBuf({S, 32}, DType::kF32);

    normed = DeviceBuf({S, D}, DType::kBF16);
    q = DeviceBuf({S, D}, DType::kBF16);
    kk = DeviceBuf({S, D}, DType::kBF16);
    vv = DeviceBuf({S, D}, DType::kBF16);
    attn_in = DeviceBuf({S, D}, DType::kBF16);
    attn_out = DeviceBuf({S, D}, DType::kBF16);
    fused = DeviceBuf({S, kVaeFfnFused}, DType::kBF16);
    ff = DeviceBuf({S, kVaeFfn}, DType::kBF16);
    if (S <= 2048) {
      scores_f32 = DeviceBuf({kVaeHeads, S, S}, DType::kF32);
      probs_bf16 = DeviceBuf({kVaeHeads, S, S}, DType::kBF16);
    } else {
      scores_f32 = DeviceBuf();
      probs_bf16 = DeviceBuf();
    }
    normed_f32 = DeviceBuf({S, D}, DType::kF32);
    out_f32 = DeviceBuf({npix, 3 * kVaeCompression * kVaeCompression},
                        DType::kF32);
    rgb = DeviceBuf({3 * H * W}, DType::kF32);

    // Precompute 2D half-pixel rotary table for this (lh, lw) tile shape.
    std::vector<float> pos2d(static_cast<size_t>(S) * 2, 0.0f);
    for (int i = 0; i < lh; ++i)
      for (int j = 0; j < lw; ++j) {
        const int t = i * lw + j;
        pos2d[t * 2] = 2.0f * ((i + 0.5f) / lh) - 1.0f;
        pos2d[t * 2 + 1] = 2.0f * ((j + 0.5f) / lw) - 1.0f;
      }
    const RotaryTable rot = build_vae_rotary(pos2d, S);
    H3_CUDA_CHECK(cudaMemcpy(cos.data, rot.cos.data(),
                             rot.cos.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin.data, rot.sin.data(),
                             rot.sin.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
  }
};

void decode_single_tile(H3Runtime& rt, const H3Vae& m, VaeTileWorkspace& w,
                        const float* latents_full, int lh_full, int lw_full,
                        int y0, int x0, int lh, int lw, float* rgb_host) {
  cudaStream_t s = rt.stream;
  w.ensure(rt.device, lh, lw);

  const int npix = lh * lw;
  const int C = kLatentChannels, D = kVaeDim;
  const int S = npix + kVaeRegisters + 1;

  crop_chw_to_rows_k<<<(npix * C + 255) / 256, 256, 0, s>>>(
      latents_full, w.z_rows.f32(), C, lh_full, lw_full, y0, x0, lh, lw);
  gemm_f32(rt, w.z_rows.f32(), m.post_w.f32(), m.post_b.f32(), w.post.f32(),
           npix, C, C);
  gemm_f32(rt, w.post.f32(), m.proj_in_w.f32(), m.proj_in_b.f32(),
           w.proj.f32(), npix, D, C);

  // Assemble F32 residual stream: [patches(npix), register_tokens(4), zero(1)]
  H3_CUDA_CHECK(cudaMemcpyAsync(w.hidden_f32.f32(), w.proj.f32(),
                                static_cast<size_t>(npix) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(
      w.hidden_f32.f32() + static_cast<size_t>(npix) * D,
      m.register_tokens.f32(),
      static_cast<size_t>(kVaeRegisters) * D * sizeof(float),
      cudaMemcpyDeviceToDevice, s));
  H3_CUDA_CHECK(cudaMemsetAsync(
      w.hidden_f32.f32() + static_cast<size_t>(npix + kVaeRegisters) * D, 0,
      static_cast<size_t>(D) * sizeof(float), s));

  for (int li = 0; li < kVaeLayers; ++li) {
    const VaeBlockW& b = m.blocks[li];
    // Attention branch: F32 norm -> BF16 projections/attn -> F32 scaled add
    rms_norm_f32_to_bf16(w.hidden_f32.f32(), b.norm1.f32(), w.normed.bf16(), S,
                         D, kVaeEps, s);
    gemm_bf16(rt, w.normed.bf16(), b.q.bf16(), b.q_b.bf16(), w.q.bf16(), S, D,
              D);
    gemm_bf16(rt, w.normed.bf16(), b.k.bf16(), b.k_b.bf16(), w.kk.bf16(), S, D,
              D);
    gemm_bf16(rt, w.normed.bf16(), b.v.bf16(), b.v_b.bf16(), w.vv.bf16(), S, D,
              D);
    rms_norm_noaffine_bf16(w.q.bf16(), w.q.bf16(), S * kVaeHeads, kVaeHeadDim,
                           kVaeEps, s);
    rms_norm_noaffine_bf16(w.kk.bf16(), w.kk.bf16(), S * kVaeHeads, kVaeHeadDim,
                           kVaeEps, s);
    rope_rotate_half_bf16(w.q.bf16(), w.cos.f32(), w.sin.f32(), S, kVaeHeads,
                          kVaeHeadDim, 32, s);
    rope_rotate_half_bf16(w.kk.bf16(), w.cos.f32(), w.sin.f32(), S, kVaeHeads,
                          kVaeHeadDim, 32, s);
    if (w.scores_f32.data) {
      mha_attn_bf16(rt, w.q.bf16(), w.kk.bf16(), w.vv.bf16(), w.attn_in.bf16(),
                    w.scores_f32.f32(), w.probs_bf16.bf16(), S, kVaeHeads,
                    kVaeHeadDim, false);
    } else {
      flash_attn_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(), w.attn_in.bf16(), S,
                      kVaeHeads, kVaeHeadDim, false, s);
    }
    gemm_bf16(rt, w.attn_in.bf16(), b.out.bf16(), b.out_b.bf16(),
              w.attn_out.bf16(), S, D, D);
    scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                            b.scale1.f32(), S, D, s);

    // FFN branch: F32 norm -> BF16 SwiGLU FFN -> F32 scaled add
    rms_norm_f32_to_bf16(w.hidden_f32.f32(), b.norm2.f32(), w.normed.bf16(), S,
                         D, kVaeEps, s);
    gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), b.ff_proj_b.bf16(),
              w.fused.bf16(), S, kVaeFfnFused, D);
    swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), S, kVaeFfn, s);
    gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), b.ff_down_b.bf16(),
              w.attn_out.bf16(), S, D, kVaeFfn);
    scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                            b.scale2.f32(), S, D, s);
  }

  // F32 LayerNorm then F32 proj_out over the first npix tokens only.
  layer_norm_f32(w.hidden_f32.f32(), m.norm_out_w.f32(), m.norm_out_b.f32(),
                 w.normed_f32.f32(), npix, D, kVaeEps, s);
  gemm_f32(rt, w.normed_f32.f32(), m.proj_out_w.f32(), m.proj_out_b.f32(),
           w.out_f32.f32(), npix, 3 * kVaeCompression * kVaeCompression, D);

  const int H = lh * kVaeCompression, W = lw * kVaeCompression;
  rows_to_image_k<<<(3 * H * W + 255) / 256, 256, 0, s>>>(
      w.out_f32.f32(), w.rgb.f32(), lh, lw, kVaeCompression);
  H3_CUDA_CHECK(cudaMemcpyAsync(rgb_host, w.rgb.data,
                                static_cast<size_t>(3) * H * W * sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  rt.sync();
}

}  // namespace

std::unique_ptr<H3Vae> load_vae(WeightStore& ws) {
  auto m = std::make_unique<H3Vae>();
  m->post_w = ws.load_f32("post_quant_conv.weight");
  m->post_b = ws.load_f32("post_quant_conv.bias");
  m->proj_in_w = ws.load_f32("decoder.proj_in.weight");
  m->proj_in_b = ws.load_f32("decoder.proj_in.bias");
  m->register_tokens = ws.load_f32("decoder.register_tokens");
  m->norm_out_w = ws.load_f32("decoder.norm_out.weight");
  m->norm_out_b = ws.load_f32("decoder.norm_out.bias");
  m->proj_out_w = ws.load_f32("decoder.proj_out.weight");
  m->proj_out_b = ws.load_f32("decoder.proj_out.bias");
  m->blocks.reserve(kVaeLayers);
  for (int i = 0; i < kVaeLayers; ++i) {
    const std::string p =
        "decoder.transformer_blocks." + std::to_string(i) + ".";
    VaeBlockW b;
    b.norm1 = ws.load_f32(p + "norm1.weight");
    b.norm2 = ws.load_f32(p + "norm2.weight");
    b.scale1 = ws.load_f32(p + "scale1");
    b.scale2 = ws.load_f32(p + "scale2");
    b.q = ws.load_f32_as_bf16(p + "attn.to_q.weight");
    b.k = ws.load_f32_as_bf16(p + "attn.to_k.weight");
    b.v = ws.load_f32_as_bf16(p + "attn.to_v.weight");
    b.out = ws.load_f32_as_bf16(p + "attn.to_out.0.weight");
    b.q_b = ws.load_f32_as_bf16(p + "attn.to_q.bias");
    b.k_b = ws.load_f32_as_bf16(p + "attn.to_k.bias");
    b.v_b = ws.load_f32_as_bf16(p + "attn.to_v.bias");
    b.out_b = ws.load_f32_as_bf16(p + "attn.to_out.0.bias");
    b.ff_proj = ws.load_f32_as_bf16(p + "ff.net.0.proj.weight");
    b.ff_down = ws.load_f32_as_bf16(p + "ff.net.2.weight");
    b.ff_proj_b = ws.load_f32_as_bf16(p + "ff.net.0.proj.bias");
    b.ff_down_b = ws.load_f32_as_bf16(p + "ff.net.2.bias");
    m->blocks.push_back(std::move(b));
  }
  return m;
}

void vae_decode(H3Runtime& rt, const H3Vae& m, const float* latents,
                int lh, int lw, float* rgb_host, bool use_tiling) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  VaeTileWorkspace ws;
  const int ratio = kVaeCompression;
  const int H = lh * ratio, W = lw * ratio;

  if (!use_tiling || (H <= kVaeTileSize && W <= kVaeTileSize)) {
    decode_single_tile(rt, m, ws, latents, lh, lw, 0, 0, lh, lw, rgb_host);
    return;
  }

  const TileSplit ys = split_tiles(H, kVaeTileSize, kVaeTileMinOverlap, ratio);
  const TileSplit xs = split_tiles(W, kVaeTileSize, kVaeTileMinOverlap, ratio);
  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());

  std::vector<std::vector<TileImg>> tiles(ny, std::vector<TileImg>(nx));
  for (int i = 0; i < ny; ++i) {
    for (int j = 0; j < nx; ++j) {
      const int th = ys.lengths[i], tw = xs.lengths[j];
      tiles[i][j].h = th;
      tiles[i][j].w = tw;
      tiles[i][j].chw.resize(static_cast<size_t>(3) * th * tw);
      decode_single_tile(rt, m, ws, latents, lh, lw, ys.starts[i] / ratio,
                         xs.starts[j] / ratio, th / ratio, tw / ratio,
                         tiles[i][j].chw.data());
    }
  }

  // Exact match to AutoencoderKLMiniMaxH3Image._stitch_tiles
  int y_dst = 0;
  for (int i = 0; i < ny; ++i) {
    int x_dst = 0;
    int row_h = 0;
    for (int j = 0; j < nx; ++j) {
      TileImg t = tiles[i][j];
      if (i > 0) t = blend_h(tiles[i - 1][j], t, ys.overlaps[i - 1]);
      if (j > 0) t = blend_w(tiles[i][j - 1], t, xs.overlaps[j - 1]);
      const int keep_h = (i < ny - 1) ? (t.h - ys.overlaps[i]) : t.h;
      const int keep_w = (j < nx - 1) ? (t.w - xs.overlaps[j]) : t.w;
      for (int c = 0; c < 3; ++c) {
        const float* src = t.chw.data() + static_cast<size_t>(c) * t.h * t.w;
        float* dst = rgb_host + static_cast<size_t>(c) * H * W;
        for (int yy = 0; yy < keep_h; ++yy) {
          std::copy_n(src + static_cast<size_t>(yy) * t.w, keep_w,
                      dst + static_cast<size_t>(y_dst + yy) * W + x_dst);
        }
      }
      x_dst += keep_w;
      row_h = keep_h;
    }
    y_dst += row_h;
  }
}

}  // namespace umminfer::h3
