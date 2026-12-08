// SPDX-License-Identifier: Apache-2.0
#include "vae.hpp"

#include "cuda_kernels.hpp"
#include "weights.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace umminfer::image {
namespace {
constexpr int kMid = 384;  // base 96 * dim_mult 4

struct Conv2dW {
  DeviceTensor w, b;
};
struct ResnetW {
  DeviceTensor g1, g2;
  Conv2dW c1, c2, shortcut;
  bool has_shortcut = false;
};

Conv2dW load_conv3d(const ShardedSafeTensors& st, const std::string& prefix) {
  DeviceTensor w5 = load_bf16(st, prefix + ".weight");
  const auto& shape5 = w5.shape;  // [co,ci,kd,kh,kw]
  const int co = shape5[0], ci = shape5[1], kd = shape5[2], kh = shape5[3],
            kw = shape5[4];
  const int time_idx = kd == 1 ? 0 : 2;
  DeviceTensor w4({co, ci, kh, kw});
  auto host5 = w5.to_host_u16();
  std::vector<uint16_t> host4((size_t)co * ci * kh * kw);
  const size_t plane = (size_t)kh * kw;
  for (int o = 0; o < co; ++o)
    for (int c = 0; c < ci; ++c) {
      const size_t src = (((size_t)o * ci + c) * kd + time_idx) * plane;
      const size_t dst = ((size_t)o * ci + c) * plane;
      std::copy_n(host5.begin() + src, plane, host4.begin() + dst);
    }
  w4.copy_from_host(host4.data());
  return {std::move(w4), load_bf16(st, prefix + ".bias")};
}

Conv2dW load_conv2d(const ShardedSafeTensors& st, const std::string& prefix) {
  return {load_bf16(st, prefix + ".weight"), load_bf16(st, prefix + ".bias")};
}

ResnetW load_resnet(const ShardedSafeTensors& st, const std::string& p, bool shortcut) {
  ResnetW r;
  r.g1 = load_bf16(st, p + ".norm1.gamma");
  r.g2 = load_bf16(st, p + ".norm2.gamma");
  r.c1 = load_conv3d(st, p + ".conv1");
  r.c2 = load_conv3d(st, p + ".conv2");
  r.has_shortcut = shortcut;
  if (shortcut) r.shortcut = load_conv3d(st, p + ".conv_shortcut");
  return r;
}

DeviceTensor run_resnet(CudaRuntime& rt, const ResnetW& w, const DeviceTensor& x, int n,
                        int ci, int co, int hh, int ww) {
  auto& s = rt.stream;
  const size_t out_n = (size_t)n * co * hh * ww;
  DeviceTensor shortcut;
  if (w.has_shortcut) {
    shortcut = DeviceTensor({n, co, hh, ww});
    conv2d_1x1_cublas(rt, x.data, w.shortcut.w.data, w.shortcut.b.data, shortcut.data,
                      ci, co, hh * ww);
  }
  DeviceTensor normed({n, ci, hh, ww});
  rms_norm_nchw_silu(x.data, w.g1.data, normed.data, n, ci, hh * ww, s);
  DeviceTensor h1({n, co, hh, ww});
  conv2d_3x3_cublas(rt, normed.data, w.c1.w.data, w.c1.b.data, h1.data, ci, co, hh, ww);
  DeviceTensor normed2({n, co, hh, ww});
  rms_norm_nchw_silu(h1.data, w.g2.data, normed2.data, n, co, hh * ww, s);
  DeviceTensor h2({n, co, hh, ww});
  conv2d_3x3_cublas(rt, normed2.data, w.c2.w.data, w.c2.b.data, h2.data, co, co, hh, ww);
  if (w.has_shortcut)
    add_residual(h2.data, shortcut.data, out_n, s);
  else
    add_residual(h2.data, x.data, out_n, s);
  return h2;
}

}  // namespace

struct VaeDecoder::Weights {
  DeviceTensor pq_w, pq_b;
  Conv2dW conv_in;
  ResnetW mid_res0, mid_res1;
  DeviceTensor mid_attn_gamma;
  Conv2dW mid_attn_qkv, mid_attn_proj;
  struct UpStageW {
    std::array<ResnetW, 3> resnets;
    Conv2dW upsample;
  };
  std::array<UpStageW, 3> up_stages;
  std::array<ResnetW, 3> up3_resnets;
  DeviceTensor norm_out_gamma;
  Conv2dW conv_out;
};

VaeDecoder::VaeDecoder(CudaRuntime& rt, const std::string& dir)
    : rt_(rt), w_(std::make_unique<Weights>()) {
  ShardedSafeTensors st(dir);
  w_->pq_w = load_bf16(st, "post_quant_conv.weight");
  w_->pq_b = load_bf16(st, "post_quant_conv.bias");
  w_->conv_in = load_conv3d(st, "decoder.conv_in");

  w_->mid_res0 = load_resnet(st, "decoder.mid_block.resnets.0", false);
  w_->mid_attn_gamma = load_bf16(st, "decoder.mid_block.attentions.0.norm.gamma");
  w_->mid_attn_qkv = load_conv2d(st, "decoder.mid_block.attentions.0.to_qkv");
  w_->mid_attn_proj = load_conv2d(st, "decoder.mid_block.attentions.0.proj");
  w_->mid_res1 = load_resnet(st, "decoder.mid_block.resnets.1", false);

  const bool sc0[3] = {false, true, false};
  for (int i = 0; i < 3; ++i) {
    const std::string bp = "decoder.up_blocks." + std::to_string(i);
    w_->up_stages[i].resnets[0] = load_resnet(st, bp + ".resnets.0", sc0[i]);
    w_->up_stages[i].resnets[1] = load_resnet(st, bp + ".resnets.1", false);
    w_->up_stages[i].resnets[2] = load_resnet(st, bp + ".resnets.2", false);
    w_->up_stages[i].upsample = load_conv2d(st, bp + ".upsamplers.0.resample.1");
  }
  for (int r = 0; r < 3; ++r) {
    w_->up3_resnets[r] =
        load_resnet(st, "decoder.up_blocks.3.resnets." + std::to_string(r), false);
  }
  w_->norm_out_gamma = load_bf16(st, "decoder.norm_out.gamma");
  w_->conv_out = load_conv3d(st, "decoder.conv_out");
}

VaeDecoder::~VaeDecoder() = default;

DeviceTensor VaeDecoder::decode(const DeviceTensor& lat, int h, int w) {
  auto& s = rt_.stream;
  const int n = 1;
  const int H8 = h * 8, W8 = w * 8;

  DeviceTensor x({n, kZ, h, w});
  conv2d_1x1_cublas(rt_, lat.data, w_->pq_w.data, w_->pq_b.data, x.data, kZ, kZ, h * w);

  DeviceTensor feat({n, kMid, h, w});
  conv2d_3x3_cublas(rt_, x.data, w_->conv_in.w.data, w_->conv_in.b.data, feat.data, kZ,
                    kMid, h, w);

  DeviceTensor out_buf({n, kMid, h, w});
  feat = run_resnet(rt_, w_->mid_res0, feat, n, kMid, kMid, h, w);
  {
    const int hw = h * w;
    rms_norm_nchw(feat.data, w_->mid_attn_gamma.data, out_buf.data, n, kMid, hw, s);
    DeviceTensor qkv_t({n, 3 * kMid, h, w});
    conv2d_1x1_cublas(rt_, out_buf.data, w_->mid_attn_qkv.w.data, w_->mid_attn_qkv.b.data,
                      qkv_t.data, kMid, 3 * kMid, hw);
    DeviceTensor q({n, kMid, h, w}), kk({n, kMid, h, w}), vv({n, kMid, h, w});
    split_qkv_nchw(qkv_t.data, q.data, kk.data, vv.data, n, kMid, hw, s);
    DeviceTensor attn({hw, kMid});
    flash_attn(q.data, kk.data, vv.data, attn.data, 1, 1, hw, hw, kMid, s);
    DeviceTensor attn_nchw({n, kMid, h, w});
    IMG_CUDA_CHECK(cudaMemcpyAsync(attn_nchw.data, attn.data,
                                   (size_t)kMid * hw * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice, s));
    conv2d_1x1_cublas(rt_, attn_nchw.data, w_->mid_attn_proj.w.data,
                      w_->mid_attn_proj.b.data, out_buf.data, kMid, kMid, hw);
    add_residual(feat.data, out_buf.data, (size_t)kMid * hw, s);
  }
  feat = run_resnet(rt_, w_->mid_res1, feat, n, kMid, kMid, h, w);

  struct Stage { int ci0, co, r; };
  const Stage stages[3] = {{kMid, kMid, 1}, {192, kMid, 2}, {192, 192, 4}};
  for (int i = 0; i < 3; ++i) {
    const Stage& stg = stages[i];
    const auto& uw = w_->up_stages[i];
    const int hh = h * stg.r, ww = w * stg.r;
    feat = run_resnet(rt_, uw.resnets[0], feat, n, stg.ci0, stg.co, hh, ww);
    feat = run_resnet(rt_, uw.resnets[1], feat, n, stg.co, stg.co, hh, ww);
    feat = run_resnet(rt_, uw.resnets[2], feat, n, stg.co, stg.co, hh, ww);
    const int ch = stg.co, out_ch = ch / 2;
    DeviceTensor up({n, ch, hh * 2, ww * 2});
    upsample_nearest_2x(feat.data, up.data, n, ch, hh * 2, ww * 2, s);
    DeviceTensor up_conv({n, out_ch, hh * 2, ww * 2});
    conv2d_3x3_cublas(rt_, up.data, uw.upsample.w.data, uw.upsample.b.data, up_conv.data,
                      ch, out_ch, hh * 2, ww * 2);
    feat = std::move(up_conv);
  }
  for (int r = 0; r < 3; ++r) {
    feat = run_resnet(rt_, w_->up3_resnets[r], feat, n, 96, 96, H8, W8);
  }

  DeviceTensor normed({n, 96, H8, W8});
  rms_norm_nchw_silu(feat.data, w_->norm_out_gamma.data, normed.data, n, 96, H8 * W8, s);
  DeviceTensor rgb({n, 3, H8, W8});
  conv2d_3x3_cublas(rt_, normed.data, w_->conv_out.w.data, w_->conv_out.b.data, rgb.data,
                    96, 3, H8, W8);
  clamp_n1p1(rgb.data, rgb.numel, s);
  rt_.sync();
  return rgb;
}

}  // namespace umminfer::image
