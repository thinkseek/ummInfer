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

// Cached per-VAE batched workspace (zero per-call malloc/free or rotary rebuild).
struct VaeBatchWorkspace {
  int device = -1;
  int cap_tiles = 0;
  int cap_lh_t = 0;
  int cap_lw_t = 0;
  int cap_H = 0;
  int cap_W = 0;

  DeviceBuf tile_y0, tile_x0;
  DeviceBuf y_dst_d, x_dst_d, keep_h_d, keep_w_d, ov_y_d, ov_x_d;
  DeviceBuf z_rows, post, proj, hidden_f32;
  DeviceBuf cos, sin;
  DeviceBuf normed, qkv, q, kk, vv, attn_in, attn_out, fused, ff;
  DeviceBuf normed_f32, out_f32, rgb;

  void ensure(int dev, int num_tiles, int lh_t, int lw_t, int ny, int nx,
              int H, int W) {
    if (device == dev && cap_tiles == num_tiles && cap_lh_t == lh_t &&
        cap_lw_t == lw_t && cap_H == H && cap_W == W) {
      return;
    }
    H3_CUDA_CHECK(cudaSetDevice(dev));
    device = dev;
    cap_tiles = num_tiles;
    cap_lh_t = lh_t;
    cap_lw_t = lw_t;
    cap_H = H;
    cap_W = W;

    const int npix = lh_t * lw_t;
    const int C = kLatentChannels;
    const int D = kVaeDim;
    const int S = npix + kVaeRegisters + 1;
    const int M_pix = num_tiles * npix;
    const int M_all = num_tiles * S;

    tile_y0 = DeviceBuf({num_tiles}, DType::kI32);
    tile_x0 = DeviceBuf({num_tiles}, DType::kI32);
    y_dst_d = DeviceBuf({ny}, DType::kI32);
    x_dst_d = DeviceBuf({nx}, DType::kI32);
    keep_h_d = DeviceBuf({ny}, DType::kI32);
    keep_w_d = DeviceBuf({nx}, DType::kI32);
    ov_y_d = DeviceBuf({ny}, DType::kI32);
    ov_x_d = DeviceBuf({nx}, DType::kI32);

    z_rows = DeviceBuf({M_pix, C}, DType::kF32);
    post = DeviceBuf({M_pix, C}, DType::kF32);
    proj = DeviceBuf({M_pix, D}, DType::kF32);
    hidden_f32 = DeviceBuf({M_all, D}, DType::kF32);
    cos = DeviceBuf({S, 32}, DType::kF32);
    sin = DeviceBuf({S, 32}, DType::kF32);

    normed = DeviceBuf({M_all, D}, DType::kBF16);
    qkv = DeviceBuf({M_all, 3 * D}, DType::kBF16);
    q = DeviceBuf({M_all, D}, DType::kBF16);
    kk = DeviceBuf({M_all, D}, DType::kBF16);
    vv = DeviceBuf({M_all, D}, DType::kBF16);
    attn_in = DeviceBuf({M_all, D}, DType::kBF16);
    attn_out = DeviceBuf({M_all, D}, DType::kBF16);
    fused = DeviceBuf({M_all, kVaeFfnFused}, DType::kBF16);
    ff = DeviceBuf({M_all, kVaeFfn}, DType::kBF16);
    normed_f32 = DeviceBuf({M_pix, D}, DType::kF32);
    out_f32 = DeviceBuf({M_pix, 3 * kVaeCompression * kVaeCompression},
                        DType::kF32);
    rgb = DeviceBuf({3 * H * W}, DType::kF32);

    // Precompute shared 2D half-pixel rotary table for (lh_t, lw_t).
    std::vector<float> pos2d(static_cast<size_t>(S) * 2, 0.0f);
    for (int i = 0; i < lh_t; ++i)
      for (int j = 0; j < lw_t; ++j) {
        const int t = i * lw_t + j;
        pos2d[t * 2] = 2.0f * ((i + 0.5f) / lh_t) - 1.0f;
        pos2d[t * 2 + 1] = 2.0f * ((j + 0.5f) / lw_t) - 1.0f;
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

H3Vae::H3Vae() = default;
H3Vae::~H3Vae() = default;
H3Vae::H3Vae(H3Vae&&) noexcept = default;
H3Vae& H3Vae::operator=(H3Vae&&) noexcept = default;

namespace {

// Extract all T latent tiles [C, lh_t, lw_t] from full [C, lh_full, lw_full]
// into batched row-major tokens [T * npix, C].
__global__ void crop_batched_chw_to_rows_k(const float* __restrict__ chw,
                                           float* __restrict__ rows,
                                           const int* __restrict__ tile_y0,
                                           const int* __restrict__ tile_x0,
                                           int num_tiles, int c, int lh_full,
                                           int lw_full, int lh_t, int lw_t) {
  const int npix = lh_t * lw_t;
  const int total = num_tiles * npix * c;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int cc = idx % c;
  const int tmp = idx / c;
  const int t = tmp / npix;
  const int tok = tmp % npix;
  const int ty = tok / lw_t;
  const int tx = tok % lw_t;
  const int y = tile_y0[t] + ty;
  const int x = tile_x0[t] + tx;
  rows[idx] =
      chw[(static_cast<size_t>(cc) * lh_full + y) * lw_full + x];
}

// Assemble F32 residual stream [T, S, D]: [patches(npix), registers(4), zero(1)].
__global__ void assemble_vae_hidden_k(const float* __restrict__ proj,
                                      const float* __restrict__ reg_tokens,
                                      float* __restrict__ hidden_f32,
                                      int num_tiles, int npix, int seq,
                                      int dim) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tiles) * seq * dim;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  const size_t row = idx / dim;
  const int t = static_cast<int>(row / seq);
  const int pos = static_cast<int>(row % seq);
  if (pos < npix) {
    hidden_f32[idx] =
        proj[(static_cast<size_t>(t) * npix + pos) * dim + d];
  } else if (pos < npix + kVaeRegisters) {
    hidden_f32[idx] =
        reg_tokens[static_cast<size_t>(pos - npix) * dim + d];
  } else {
    hidden_f32[idx] = 0.0f;
  }
}

// Fast zero-loop F32 LayerNorm over the first `npix` rows of each tile in
// hidden_f32 [T, S, 1024] -> normed_f32 [T * npix, 1024].
__global__ void layer_norm_f32_tiles_1024_k(const float4* __restrict__ hidden,
                                            const float4* __restrict__ w,
                                            const float4* __restrict__ bias,
                                            float4* __restrict__ out, int npix,
                                            int seq, float eps) {
  const int global_tok = blockIdx.x;
  const int t = global_tok / npix;
  const int pos = global_tok % npix;
  const int j = threadIdx.x;  // 0..255 -> 256 * 4 = 1024
  const size_t src_off =
      (static_cast<size_t>(t) * seq + pos) * 256 + j;
  const size_t dst_off = static_cast<size_t>(global_tok) * 256 + j;

  const float4 x = hidden[src_off];
  float s = x.x + x.y + x.z + x.w;
  // Block sum across 256 threads
  __shared__ float sm[8];
  const int lane = j & 31, wid = j >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    s += __shfl_xor_sync(0xffffffffu, s, off);
  if (lane == 0) sm[wid] = s;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sm[0] = v * (1.0f / 1024.0f);
  }
  __syncthreads();
  const float mean = sm[0];

  const float dx = x.x - mean, dy = x.y - mean, dz = x.z - mean,
              dw = x.w - mean;
  float vs = dx * dx + dy * dy + dz * dz + dw * dw;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    vs += __shfl_xor_sync(0xffffffffu, vs, off);
  if (lane == 0) sm[wid] = vs;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sm[0] = rsqrtf(v * (1.0f / 1024.0f) + eps);
  }
  __syncthreads();
  const float inv = sm[0];

  const float4 gw = __ldg(w + j);
  const float4 gb = __ldg(bias + j);
  float4 y;
  y.x = dx * inv * gw.x + gb.x;
  y.y = dy * inv * gw.y + gb.y;
  y.z = dz * inv * gw.z + gb.z;
  y.w = dw * inv * gw.w + gb.w;
  out[dst_off] = y;
}

__device__ __forceinline__ float sample_tile_pixel(
    const float* __restrict__ out_f32, int tile_idx, int c, int y, int x,
    int lh_t, int lw_t, int ps) {
  const int iy = y / ps, dy = y % ps;
  const int ix = x / ps, dx = x % ps;
  const int tok = tile_idx * (lh_t * lw_t) + iy * lw_t + ix;
  const int feat = (c * ps + dy) * ps + dx;
  return out_f32[static_cast<size_t>(tok) * (3 * ps * ps) + feat];
}

// GPU unpatchify + exact match to AutoencoderKLMiniMaxH3Image._stitch_tiles
// (blends top overlap with raw tile (i-1, j), then left overlap with raw tile
// (i, j-1), and writes directly into output CHW RGB [3, H, W]).
__global__ void vae_stitch_tiles_gpu_k(
    const float* __restrict__ out_f32, float* __restrict__ rgb,
    const int* __restrict__ y_dst_arr, const int* __restrict__ x_dst_arr,
    const int* __restrict__ keep_h_arr, const int* __restrict__ keep_w_arr,
    const int* __restrict__ ov_y_arr, const int* __restrict__ ov_x_arr, int ny,
    int nx, int lh_t, int lw_t, int H, int W, int ps) {
  const int tile_idx = blockIdx.z;
  const int i = tile_idx / nx;
  const int j = tile_idx % nx;
  const int keep_h = keep_h_arr[i];
  const int keep_w = keep_w_arr[j];
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= keep_w || y >= keep_h) return;

  const int th = lh_t * ps;
  const int tw = lw_t * ps;
  const int ov_y = ov_y_arr[i];
  const int ov_x = ov_x_arr[j];
  const int y_dst = y_dst_arr[i] + y;
  const int x_dst = x_dst_arr[j] + x;

  #pragma unroll
  for (int c = 0; c < 3; ++c) {
    float v = sample_tile_pixel(out_f32, tile_idx, c, y, x, lh_t, lw_t, ps);
    if (i > 0 && y < ov_y) {
      const float wb = static_cast<float>(y) / static_cast<float>(ov_y);
      const float wa = 1.0f - wb;
      const float va = sample_tile_pixel(out_f32, (i - 1) * nx + j, c,
                                         th - ov_y + y, x, lh_t, lw_t, ps);
      v = va * wa + v * wb;
    }
    if (j > 0 && x < ov_x) {
      const float wb = static_cast<float>(x) / static_cast<float>(ov_x);
      const float wa = 1.0f - wb;
      const float va = sample_tile_pixel(out_f32, i * nx + (j - 1), c, y,
                                         tw - ov_x + x, lh_t, lw_t, ps);
      v = va * wa + v * wb;
    }
    rgb[(static_cast<size_t>(c) * H + y_dst) * W + x_dst] = v;
  }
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

    // Fuse to_q, to_k, to_v weights & biases into contiguous [3*D, D] / [3*D].
    DeviceBuf wq = ws.load_f32_as_bf16(p + "attn.to_q.weight");
    DeviceBuf wk = ws.load_f32_as_bf16(p + "attn.to_k.weight");
    DeviceBuf wv = ws.load_f32_as_bf16(p + "attn.to_v.weight");
    b.qkv = DeviceBuf({3 * kVaeDim, kVaeDim}, DType::kBF16);
    const size_t w_slice = static_cast<size_t>(kVaeDim) * kVaeDim;
    H3_CUDA_CHECK(cudaMemcpy(b.qkv.bf16(), wq.bf16(), w_slice * sizeof(Bf16),
                             cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv.bf16() + w_slice, wk.bf16(),
                             w_slice * sizeof(Bf16), cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv.bf16() + 2 * w_slice, wv.bf16(),
                             w_slice * sizeof(Bf16), cudaMemcpyDeviceToDevice));

    DeviceBuf bq = ws.load_f32_as_bf16(p + "attn.to_q.bias");
    DeviceBuf bk = ws.load_f32_as_bf16(p + "attn.to_k.bias");
    DeviceBuf bv = ws.load_f32_as_bf16(p + "attn.to_v.bias");
    b.qkv_b = DeviceBuf({3 * kVaeDim}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16(), bq.bf16(), kVaeDim * sizeof(Bf16),
                             cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16() + kVaeDim, bk.bf16(),
                             kVaeDim * sizeof(Bf16), cudaMemcpyDeviceToDevice));
    H3_CUDA_CHECK(cudaMemcpy(b.qkv_b.bf16() + 2 * kVaeDim, bv.bf16(),
                             kVaeDim * sizeof(Bf16), cudaMemcpyDeviceToDevice));

    b.out = ws.load_f32_as_bf16(p + "attn.to_out.0.weight");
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
  cudaStream_t s = rt.stream;
  const int ratio = kVaeCompression;
  const int H = lh * ratio, W = lw * ratio;

  TileSplit ys, xs;
  if (!use_tiling || (H <= kVaeTileSize && W <= kVaeTileSize)) {
    ys.starts = {0};
    ys.lengths = {H};
    xs.starts = {0};
    xs.lengths = {W};
  } else {
    ys = split_tiles(H, kVaeTileSize, kVaeTileMinOverlap, ratio);
    xs = split_tiles(W, kVaeTileSize, kVaeTileMinOverlap, ratio);
  }

  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());
  const int num_tiles = ny * nx;
  const int th = ys.lengths[0];
  const int tw = xs.lengths[0];
  const int lh_t = th / ratio;
  const int lw_t = tw / ratio;
  const int npix = lh_t * lw_t;
  const int C = kLatentChannels;
  const int D = kVaeDim;
  const int S = npix + kVaeRegisters + 1;
  const int M_pix = num_tiles * npix;
  const int M_all = num_tiles * S;

  if (!m.ws) m.ws = std::make_unique<VaeBatchWorkspace>();
  VaeBatchWorkspace& w = *m.ws;
  w.ensure(rt.device, num_tiles, lh_t, lw_t, ny, nx, H, W);

  // Build tile coordinates + stitch metadata on host and upload async.
  std::vector<int> h_ty(num_tiles), h_tx(num_tiles);
  for (int i = 0; i < ny; ++i)
    for (int j = 0; j < nx; ++j) {
      h_ty[i * nx + j] = ys.starts[i] / ratio;
      h_tx[i * nx + j] = xs.starts[j] / ratio;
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
  H3_CUDA_CHECK(cudaMemcpyAsync(w.y_dst_d.data, h_ydst.data(),
                                ny * sizeof(int), cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.keep_h_d.data, h_kh.data(), ny * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.ov_y_d.data, h_ovy.data(), ny * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.x_dst_d.data, h_xdst.data(),
                                nx * sizeof(int), cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.keep_w_d.data, h_kw.data(), nx * sizeof(int),
                                cudaMemcpyHostToDevice, s));
  H3_CUDA_CHECK(cudaMemcpyAsync(w.ov_x_d.data, h_ovx.data(), nx * sizeof(int),
                                cudaMemcpyHostToDevice, s));

  // 1. Batched latent crop -> post_quant_conv -> proj_in -> assemble hidden_f32.
  crop_batched_chw_to_rows_k<<<(M_pix * C + 255) / 256, 256, 0, s>>>(
      latents, w.z_rows.f32(), w.tile_y0.i32(), w.tile_x0.i32(), num_tiles, C,
      lh, lw, lh_t, lw_t);
  gemm_f32(rt, w.z_rows.f32(), m.post_w.f32(), m.post_b.f32(), w.post.f32(),
           M_pix, C, C);
  gemm_f32(rt, w.post.f32(), m.proj_in_w.f32(), m.proj_in_b.f32(),
           w.proj.f32(), M_pix, D, C);
  assemble_vae_hidden_k<<<
      static_cast<unsigned>((static_cast<size_t>(M_all) * D + 255) / 256), 256,
      0, s>>>(w.proj.f32(), m.register_tokens.f32(), w.hidden_f32.f32(),
              num_tiles, npix, S, D);

  // 2. 24-layer Batched Hopper Transformer VAE stack (100% lossless BF16/F32).
  rms_norm_f32_to_bf16(w.hidden_f32.f32(), m.blocks[0].norm1.f32(),
                       w.normed.bf16(), M_all, D, kVaeEps, s);
  for (int li = 0; li < kVaeLayers; ++li) {
    const VaeBlockW& b = m.blocks[li];
    // Fused QKV GEMM with cuBLASLt bias epilogue -> fused split + QK-norm + RoPE.
    gemm_bf16(rt, w.normed.bf16(), b.qkv.bf16(), b.qkv_b.bf16(), w.qkv.bf16(),
              M_all, 3 * D, D);
    vae_split_qkv_norm_rope_bf16(w.qkv.bf16(), w.q.bf16(), w.kk.bf16(),
                                 w.vv.bf16(), w.cos.f32(), w.sin.f32(),
                                 num_tiles, S, kVaeHeads, 32, kVaeEps, s);
    // Hopper SM90a WGMMA FlashAttention-3 batched over all T tiles!
    flash_attn_mma_bf16(w.q.bf16(), w.kk.bf16(), w.vv.bf16(), w.attn_in.bf16(),
                        num_tiles, S, kVaeHeads, kVaeHeadDim, false, s);
    gemm_bf16(rt, w.attn_in.bf16(), b.out.bf16(), b.out_b.bf16(),
              w.attn_out.bf16(), M_all, D, D);
    // Fused Attention scaled residual + FFN RMSNorm!
    vae_scale_res_rms_norm_f32_to_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                                       b.scale1.f32(), b.norm2.f32(),
                                       w.normed.bf16(), M_all, D, kVaeEps, s);
    // FFN SwiGLU branch with fused bias epilogue
    gemm_bf16(rt, w.normed.bf16(), b.ff_proj.bf16(), b.ff_proj_b.bf16(),
              w.fused.bf16(), M_all, kVaeFfnFused, D);
    swiglu_fused_bf16(w.ff.bf16(), w.fused.bf16(), M_all, kVaeFfn, s);
    gemm_bf16(rt, w.ff.bf16(), b.ff_down.bf16(), b.ff_down_b.bf16(),
              w.attn_out.bf16(), M_all, D, kVaeFfn);
    if (li + 1 < kVaeLayers) {
      // Fuse FFN scaled residual directly with next layer's norm1!
      vae_scale_res_rms_norm_f32_to_bf16(
          w.hidden_f32.f32(), w.attn_out.bf16(), b.scale2.f32(),
          m.blocks[li + 1].norm1.f32(), w.normed.bf16(), M_all, D, kVaeEps, s);
    } else {
      scale_residual_f32_bf16(w.hidden_f32.f32(), w.attn_out.bf16(),
                              b.scale2.f32(), M_all, D, s);
    }
  }

  // 3. F32 LayerNorm over patch tokens only -> F32 proj_out -> GPU stitch!
  layer_norm_f32_tiles_1024_k<<<M_pix, 256, 0, s>>>(
      reinterpret_cast<const float4*>(w.hidden_f32.f32()),
      reinterpret_cast<const float4*>(m.norm_out_w.f32()),
      reinterpret_cast<const float4*>(m.norm_out_b.f32()),
      reinterpret_cast<float4*>(w.normed_f32.f32()), npix, S, kVaeEps);
  gemm_f32(rt, w.normed_f32.f32(), m.proj_out_w.f32(), m.proj_out_b.f32(),
           w.out_f32.f32(), M_pix, 3 * ratio * ratio, D);

  dim3 stitch_block(16, 16);
  dim3 stitch_grid((tw + 15) / 16, (th + 15) / 16, num_tiles);
  vae_stitch_tiles_gpu_k<<<stitch_grid, stitch_block, 0, s>>>(
      w.out_f32.f32(), w.rgb.f32(), w.y_dst_d.i32(), w.x_dst_d.i32(),
      w.keep_h_d.i32(), w.keep_w_d.i32(), w.ov_y_d.i32(), w.ov_x_d.i32(), ny,
      nx, lh_t, lw_t, H, W, ratio);

  H3_CUDA_CHECK(cudaMemcpyAsync(rgb_host, w.rgb.data,
                                static_cast<size_t>(3) * H * W * sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  rt.sync();
}

// ============================================================================
// Reference encoder: causal 3D CNN reduced to FP32 2D reflect convs for the
// single-image (T=1) case. See vae.hpp for the temporal-slice reasoning.
// ============================================================================
namespace {

__device__ __forceinline__ int enc_reflect_idx(int x, int n) {
  int guard = 0;
  while ((x < 0 || x >= n) && guard++ < 8) {
    if (x < 0) x = -x;
    else x = 2 * (n - 1) - x;
  }
  return x;
}

// src [OC, IC, kT, kH, kW] -> dst [OC, IC*kH*kW] selecting temporal slice kt.
__global__ void enc_extract_slice_k(const float* __restrict__ src,
                                    float* __restrict__ dst, int OC, int IC,
                                    int kT, int kHW, int kt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = OC * IC * kHW;
  if (i >= total) return;
  const int khw = i % kHW;
  const int q = i / kHW;
  const int ic = q % IC;
  const int oc = q / IC;
  dst[i] = src[((oc * IC + ic) * kT + kt) * kHW + khw];
}

// im2col for one 2D conv. col is [OH*OW, IC*kH*kW] row-major; K order is
// (ic, kh, kw), matching the extracted weight flattening.
__global__ void enc_im2col_k(const float* __restrict__ x,
                             float* __restrict__ col, int C, int H, int W,
                             int OH, int OW, int kh, int kw, int sh, int sw,
                             int pt, int pl, int K) {
  const long total = static_cast<long>(OH) * OW * K;
  for (long idx = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       idx < total; idx += static_cast<long>(gridDim.x) * blockDim.x) {
    const int k = static_cast<int>(idx % K);
    const int pos = static_cast<int>(idx / K);
    const int ow = pos % OW;
    const int oh = pos / OW;
    const int kwl = k % kw;
    const int q = k / kw;
    const int khl = q % kh;
    const int ic = q / kh;
    const int ih = enc_reflect_idx(oh * sh + khl - pt, H);
    const int iw = enc_reflect_idx(ow * sw + kwl - pl, W);
    col[idx] = x[(static_cast<size_t>(ic) * H + ih) * W + iw];
  }
}

__global__ void enc_add_bias_k(float* __restrict__ y,
                                const float* __restrict__ b, int OC,
                                int npix) {
  const int oc = blockIdx.y;
  const float bv = b[oc];
  float* row = y + static_cast<size_t>(oc) * npix;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < npix;
       i += gridDim.x * blockDim.x)
    row[i] += bv;
}

__global__ void enc_add_inplace_k(float* __restrict__ y,
                                  const float* __restrict__ r, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    y[i] += r[i];
}

// One block per (batch=1, group). FP32 statistics, affine in FP32.
__global__ void enc_group_norm_k(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 float* __restrict__ y, int C, int H, int W,
                                 int G, float eps) {
  const int g = blockIdx.x;
  const int cpg = C / G;
  const int hw = H * W;
  const int n = cpg * hw;
  float sum = 0.0f, sq = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int c = g * cpg + i / hw;
    const float v = x[static_cast<size_t>(c) * hw + (i % hw)];
    sum += v;
    sq += v * v;
  }
  __shared__ float rs[256];
  rs[threadIdx.x] = sum;
  __shared__ float rq[256];
  rq[threadIdx.x] = sq;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      rs[threadIdx.x] += rs[threadIdx.x + off];
      rq[threadIdx.x] += rq[threadIdx.x + off];
    }
    __syncthreads();
  }
  __shared__ float inv;
  if (threadIdx.x == 0) {
    const float mean = rs[0] / n;
    const float var = rq[0] / n - mean * mean;
    inv = rsqrtf(var + eps);
  }
  __syncthreads();
  const float mean = rs[0] / n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int c = g * cpg + i / hw;
    const int p = i % hw;
    const float v = x[static_cast<size_t>(c) * hw + p];
    y[static_cast<size_t>(c) * hw + p] = (v - mean) * inv * w[c] + b[c];
  }
}

VaeEncConvW enc_load_conv(WeightStore& ws, const std::string& wp,
                          const std::string& bp, int kt, int kT, int kh,
                          int kw) {
  VaeEncConvW c;
  DeviceBuf full = ws.load_f32(wp);
  c.oc = static_cast<int>(full.shape[0]);
  c.ic = static_cast<int>(full.shape[1]);
  c.kh = kh;
  c.kw = kw;
  const int kHW = kh * kw;
  c.w = DeviceBuf({c.oc, c.ic * kHW}, DType::kF32);
  const int total = c.oc * c.ic * kHW;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  enc_extract_slice_k<<<blocks, threads>>>(full.f32(), c.w.f32(), c.oc, c.ic,
                                          kT, kHW, kt);
  c.b = ws.load_f32(bp);
  return c;
}

// Reflect-padded 2D convolution. Returns [OC, OH, OW] F32.
DeviceBuf enc_conv(H3Runtime& rt, const VaeEncConvW& c, const float* x,
                   int C, int H, int W, int stride, int pt, int pb, int pl,
                   int pr) {
  cudaStream_t s = rt.stream;
  const int kh = c.kh, kw = c.kw;
  const int OH = (H + pt + pb - kh) / stride + 1;
  const int OW = (W + pl + pr - kw) / stride + 1;
  const int K = c.ic * kh * kw;
  const int npix = OH * OW;
  DeviceBuf col({npix, K}, DType::kF32);
  const int threads = 256;
  const long total = static_cast<long>(npix) * K;
  const int blocks = static_cast<int>(std::min<long>(
      (total + threads - 1) / threads, 4096));
  enc_im2col_k<<<blocks, threads, 0, s>>>(x, col.f32(), C, H, W, OH, OW, kh,
                                          kw, stride, stride, pt, pl, K);
  DeviceBuf y({c.oc, npix}, DType::kF32);
  gemm_f32(rt, c.w.f32(), col.f32(), nullptr, y.f32(), c.oc, npix, K);
  dim3 bias_grid((npix + 255) / 256, c.oc);
  enc_add_bias_k<<<bias_grid, 256, 0, s>>>(y.f32(), c.b.f32(), c.oc, npix);
  return y;
}

void enc_group_norm(H3Runtime& rt, const DeviceBuf& x, DeviceBuf& y,
                    const DeviceBuf& w, const DeviceBuf& b, int C, int H,
                    int W) {
  enc_group_norm_k<<<32, 256, 0, rt.stream>>>(
      x.f32(), w.f32(), b.f32(), y.f32(), C, H, W, 32, 1e-6f);
}

}  // namespace

std::unique_ptr<H3VaeEncoder> load_vae_encoder(WeightStore& ws) {
  auto m = std::make_unique<H3VaeEncoder>();
  auto load3 = [&](const std::string& p, int kt, int kT, int kh, int kw) {
    return enc_load_conv(ws, p + ".weight", p + ".bias", kt, kT, kh, kw);
  };
  m->conv_in = load3("encoder.conv_in", 2, 3, 3, 3);
  const int ch[6] = {128, 256, 256, 512, 512, 1024};
  const int spatial_ds[6] = {2, 2, 2, 2, 1, 1};
  const int temporal_ds[6] = {1, 2, 2, 1, 1, 1};
  m->blocks.resize(6);
  m->downs.resize(6);
  int in_ch = 128;  // conv_in output = block0 in
  for (int i = 0; i < 6; ++i) {
    const int out_ch = ch[i];
    m->blocks[i].resize(2);
    for (int r = 0; r < 2; ++r) {
      VaeEncResnetW& rb = m->blocks[i][r];
      const int cin = (r == 0) ? in_ch : out_ch;
      const std::string bp =
          "encoder.down_blocks." + std::to_string(i) + ".resnets." +
          std::to_string(r) + ".";
      rb.n1_w = ws.load_f32(bp + "norm1.weight");
      rb.n1_b = ws.load_f32(bp + "norm1.bias");
      rb.n2_w = ws.load_f32(bp + "norm2.weight");
      rb.n2_b = ws.load_f32(bp + "norm2.bias");
      rb.conv1 = load3(bp + "conv1", 2, 3, 3, 3);
      rb.conv2 = load3(bp + "conv2", 2, 3, 3, 3);
      if (cin != out_ch) {
        rb.has_shortcut = true;
        rb.shortcut = load3(bp + "conv_shortcut", 0, 1, 1, 1);
      }
    }
    if (spatial_ds[i] * temporal_ds[i] > 1) {
      const std::string dp = "encoder.down_blocks." + std::to_string(i) +
                             ".downsamplers.0.conv";
      m->downs[i] =
          std::make_unique<VaeEncConvW>(load3(dp, 2, 3, 3, 3));
    }
    in_ch = out_ch;
  }
  m->norm_out_w = ws.load_f32("encoder.norm_out.weight");
  m->norm_out_b = ws.load_f32("encoder.norm_out.bias");
  m->conv_out = load3("encoder.conv_out", 2, 3, 3, 3);
  m->quant_conv = load3("quant_conv", 0, 1, 1, 1);
  return m;
}

void vae_encode(H3Runtime& rt, const H3VaeEncoder& m, const float* rgb_chw,
                int H, int W, float* moments_out) {
  cudaStream_t s = rt.stream;
  DeviceBuf x = enc_conv(rt, m.conv_in, rgb_chw, 3, H, W, 1, 1, 1, 1, 1);
  int C = 128, h = H, w = W;
  const int ch[6] = {128, 256, 256, 512, 512, 1024};
  for (int i = 0; i < 6; ++i) {
    for (int r = 0; r < 2; ++r) {
      const VaeEncResnetW& rb = m.blocks[i][r];
      DeviceBuf gn1({C, h, w}, DType::kF32);
      enc_group_norm(rt, x, gn1, rb.n1_w, rb.n1_b, C, h, w);
      silu_inplace_f32(gn1.f32(), C * h * w, s);
      DeviceBuf c1 = enc_conv(rt, rb.conv1, gn1.f32(), C, h, w, 1, 1, 1, 1, 1);
      DeviceBuf gn2({ch[i], h, w}, DType::kF32);
      enc_group_norm(rt, c1, gn2, rb.n2_w, rb.n2_b, ch[i], h, w);
      silu_inplace_f32(gn2.f32(), ch[i] * h * w, s);
      DeviceBuf c2 = enc_conv(rt, rb.conv2, gn2.f32(), ch[i], h, w, 1, 1, 1, 1,
                              1);
      DeviceBuf residual;
      if (rb.has_shortcut) {
        residual = enc_conv(rt, rb.shortcut, x.f32(), C, h, w, 1, 0, 0, 0, 0);
      } else {
        residual = DeviceBuf({ch[i], h, w}, DType::kF32);
        H3_CUDA_CHECK(cudaMemcpyAsync(residual.data, x.data,
                                      residual.bytes(),
                                      cudaMemcpyDeviceToDevice, s));
      }
      enc_add_inplace_k<<<(ch[i] * h * w + 255) / 256, 256, 0, s>>>(
          c2.f32(), residual.f32(), ch[i] * h * w);
      x = std::move(c2);
      C = ch[i];
    }
    if (m.downs[i]) {
      DeviceBuf d = enc_conv(rt, *m.downs[i], x.f32(), C, h, w, 2, 0, 1, 0, 1);
      h = (h + 1 - 3) / 2 + 1;
      w = (w + 1 - 3) / 2 + 1;
      x = std::move(d);
    }
  }
  DeviceBuf gn_out({C, h, w}, DType::kF32);
  enc_group_norm(rt, x, gn_out, m.norm_out_w, m.norm_out_b, C, h, w);
  silu_inplace_f32(gn_out.f32(), C * h * w, s);
  DeviceBuf cout = enc_conv(rt, m.conv_out, gn_out.f32(), C, h, w, 1, 1, 1, 1,
                            1);
  DeviceBuf q = enc_conv(rt, m.quant_conv, cout.f32(), 48, h, w, 1, 0, 0, 0, 0);
  H3_CUDA_CHECK(cudaMemcpyAsync(moments_out, q.data, q.bytes(),
                                cudaMemcpyDeviceToDevice, s));
  rt.sync();
}

}  // namespace umminfer::h3
