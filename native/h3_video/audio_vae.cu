// SPDX-License-Identifier: Apache-2.0
#include "audio_vae.hpp"

#include "video_kernels.hpp"
#include "video_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace umminfer::h3_video {
namespace {

using namespace umminfer::h3;

constexpr int kUpRates[kAudioVaeNumUps] = {5, 5, 2, 2, 2, 2, 2};
constexpr int kUpKernels[kAudioVaeNumUps] = {9, 9, 4, 4, 4, 4, 4};
constexpr int kResKernels[kAudioVaeNumKernels] = {3, 7, 11};
constexpr int kResDilations[kAudioVaeNumDilations] = {1, 3, 5};

AudioConv1dW load_weight_norm_conv(H3Runtime& rt, WeightStore& ws,
                                   const std::string& prefix, int c_in,
                                   int c_out, int kernel, int stride, int pad,
                                   int dilation, bool has_bias,
                                   bool is_transpose) {
  AudioConv1dW c;
  c.c_in = c_in;
  c.c_out = c_out;
  c.kernel = kernel;
  c.stride = stride;
  c.pad = pad;
  c.dilation = dilation;

  DeviceBuf wg = ws.load_f32(prefix + ".weight_g");
  DeviceBuf wv = ws.load_f32(prefix + ".weight_v");
  const int outer = is_transpose ? c_in : c_out;
  const int inner = (is_transpose ? c_out : c_in) * kernel;
  c.weight = DeviceBuf({outer, inner}, DType::kF32);
  weight_norm_materialize_f32(wg.f32(), wv.f32(), c.weight.f32(), outer, inner,
                              rt.stream);
  if (has_bias) {
    c.bias = ws.load_f32(prefix + ".bias");
  }
  return c;
}

AudioAct1dW load_act1d(WeightStore& ws, const std::string& prefix) {
  AudioAct1dW a;
  a.alpha = ws.load_f32(prefix + ".act.alpha");
  a.beta = ws.load_f32(prefix + ".act.beta");
  a.up_filter = ws.load_f32(prefix + ".upsample.filter");
  a.down_filter = ws.load_f32(prefix + ".downsample.lowpass.filter");
  return a;
}

}  // namespace

std::unique_ptr<H3AudioVae> load_audio_vae(H3Runtime& rt, WeightStore& ws) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  auto m = std::make_unique<H3AudioVae>();

  // dec_in_proj: regular Conv1d(32 -> 2048, k=1)
  m->dec_in_proj.weight = ws.load_f32("dec_in_proj.weight");
  m->dec_in_proj.bias = ws.load_f32("dec_in_proj.bias");
  m->dec_in_proj.c_in = kAudioVaeLatentCh;
  m->dec_in_proj.c_out = kAudioVaeLatentDim;
  m->dec_in_proj.kernel = 1;

  // conv_pre: weight_norm Conv1d(2048 -> 1024, k=7, p=3)
  m->conv_pre = load_weight_norm_conv(
      rt, ws, "decoder.conv_pre", kAudioVaeLatentDim, kAudioVaeDecDim, 7, 1, 3,
      1, true, false);

  // 7 upsamplers + 21 AMPBlocks
  m->resblocks.reserve(kAudioVaeNumUps * kAudioVaeNumKernels);
  for (int i = 0; i < kAudioVaeNumUps; ++i) {
    const int c_in = kAudioVaeDecDim >> i;
    const int c_out = kAudioVaeDecDim >> (i + 1);
    const int rate = kUpRates[i];
    const int k = kUpKernels[i];
    const int pad = (k - rate) / 2;
    m->ups[i] = load_weight_norm_conv(
        rt, ws, "decoder.ups." + std::to_string(i) + ".0", c_in, c_out, k, rate,
        pad, 1, true, true);

    for (int j = 0; j < kAudioVaeNumKernels; ++j) {
      const int rb_idx = i * kAudioVaeNumKernels + j;
      const int rk = kResKernels[j];
      const std::string p = "decoder.resblocks." + std::to_string(rb_idx) + ".";
      AudioAmpBlockW blk;
      for (int d = 0; d < kAudioVaeNumDilations; ++d) {
        const int dil = kResDilations[d];
        blk.convs1[d] = load_weight_norm_conv(
            rt, ws, p + "convs1." + std::to_string(d), c_out, c_out, rk, 1,
            (rk * dil - dil) / 2, dil, true, false);
        blk.convs2[d] = load_weight_norm_conv(
            rt, ws, p + "convs2." + std::to_string(d), c_out, c_out, rk, 1,
            (rk - 1) / 2, 1, true, false);
      }
      for (int a = 0; a < 2 * kAudioVaeNumDilations; ++a) {
        blk.acts[a] = load_act1d(ws, p + "activations." + std::to_string(a));
      }
      m->resblocks.push_back(std::move(blk));
    }
  }

  const int final_ch = kAudioVaeDecDim >> kAudioVaeNumUps;  // 8
  m->act_post = load_act1d(ws, "decoder.activation_post");
  m->conv_post = load_weight_norm_conv(rt, ws, "decoder.conv_post", final_ch, 1,
                                       7, 1, 3, 1, false, false);
  rt.sync();
  return m;
}

std::vector<float> audio_vae_decode(H3Runtime& rt, const H3AudioVae& m,
                                    const float* latents_host, int batch,
                                    int num_latents) {
  H3_CUDA_CHECK(cudaSetDevice(rt.device));
  cudaStream_t s = rt.stream;

  // Compute worst-case scratch sizes across all 7 stages so we allocate once!
  size_t max_act = static_cast<size_t>(batch) * kAudioVaeLatentDim * num_latents;
  size_t max_col = static_cast<size_t>(kAudioVaeLatentDim) * 7 * num_latents;
  int cur_l = num_latents;
  for (int i = 0; i < kAudioVaeNumUps; ++i) {
    const int c_out = kAudioVaeDecDim >> (i + 1);
    const size_t col_up = static_cast<size_t>(c_out) * kUpKernels[i] * cur_l;
    max_col = std::max(max_col, col_up);
    cur_l *= kUpRates[i];
    const size_t act_n = static_cast<size_t>(batch) * c_out * cur_l;
    max_act = std::max(max_act, act_n);
    const size_t col_res = static_cast<size_t>(c_out) * 11 * cur_l;
    max_col = std::max(max_col, col_res);
  }
  const int out_samples = cur_l;  // num_latents * 800

  DeviceBuf x_in({batch, kAudioVaeLatentCh, num_latents}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      x_in.data, latents_host,
      static_cast<size_t>(batch) * kAudioVaeLatentCh * num_latents * sizeof(float),
      cudaMemcpyHostToDevice, s));

  DeviceBuf buf_h({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_up({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_acc({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_blk({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_res({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_tmp({static_cast<int64_t>(max_act)}, DType::kF32);
  DeviceBuf buf_mid({static_cast<int64_t>(max_act * 2)}, DType::kF32);
  DeviceBuf col_buf({static_cast<int64_t>(max_col)}, DType::kF32);

  // 1. dec_in_proj: [B, 32, T] -> [B, 2048, T]
  conv1d_f32(rt, x_in.f32(), m.dec_in_proj.weight.f32(),
             m.dec_in_proj.bias.f32(), buf_up.f32(), col_buf.f32(), batch,
             m.dec_in_proj.c_in, m.dec_in_proj.c_out, num_latents, 1, 1, 0, 1);

  // 2. conv_pre: [B, 2048, T] -> [B, 1024, T]
  conv1d_f32(rt, buf_up.f32(), m.conv_pre.weight.f32(), m.conv_pre.bias.f32(),
             buf_h.f32(), col_buf.f32(), batch, m.conv_pre.c_in,
             m.conv_pre.c_out, num_latents, 7, 1, 3, 1);

  // 3. 7 upsample + 3x AMPBlock stages
  int length = num_latents;
  for (int i = 0; i < kAudioVaeNumUps; ++i) {
    const AudioConv1dW& up = m.ups[i];
    conv_transpose1d_f32(rt, buf_h.f32(), up.weight.f32(), up.bias.f32(),
                         buf_up.f32(), col_buf.f32(), batch, up.c_in, up.c_out,
                         length, up.kernel, up.stride, up.pad);
    length *= up.stride;
    const int ch = up.c_out;
    const size_t n_el = static_cast<size_t>(batch) * ch * length;

    H3_CUDA_CHECK(cudaMemsetAsync(buf_acc.data, 0, n_el * sizeof(float), s));

    for (int j = 0; j < kAudioVaeNumKernels; ++j) {
      const AudioAmpBlockW& blk = m.resblocks[i * kAudioVaeNumKernels + j];
      H3_CUDA_CHECK(cudaMemcpyAsync(buf_blk.data, buf_up.data,
                                    n_el * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s));
      for (int d = 0; d < kAudioVaeNumDilations; ++d) {
        const AudioAct1dW& a1 = blk.acts[2 * d];
        const AudioAct1dW& a2 = blk.acts[2 * d + 1];
        const AudioConv1dW& c1 = blk.convs1[d];
        const AudioConv1dW& c2 = blk.convs2[d];

        audio_activation1d_snake_beta_f32(
            buf_blk.f32(), a1.up_filter.f32(), a1.alpha.f32(), a1.beta.f32(),
            a1.down_filter.f32(), buf_mid.f32(), buf_tmp.f32(), batch, ch,
            length, s);
        conv1d_f32(rt, buf_tmp.f32(), c1.weight.f32(), c1.bias.f32(),
                   buf_res.f32(), col_buf.f32(), batch, ch, ch, length,
                   c1.kernel, 1, c1.pad, c1.dilation);

        audio_activation1d_snake_beta_f32(
            buf_res.f32(), a2.up_filter.f32(), a2.alpha.f32(), a2.beta.f32(),
            a2.down_filter.f32(), buf_mid.f32(), buf_tmp.f32(), batch, ch,
            length, s);
        conv1d_f32(rt, buf_tmp.f32(), c2.weight.f32(), c2.bias.f32(),
                   buf_res.f32(), col_buf.f32(), batch, ch, ch, length,
                   c2.kernel, 1, c2.pad, c2.dilation);

        add_inplace_f32(buf_blk.f32(), buf_res.f32(), n_el, s);
      }
      add_inplace_f32(buf_acc.f32(), buf_blk.f32(), n_el, s);
    }

    scale_inplace_f32(buf_acc.f32(),
                      1.0f / static_cast<float>(kAudioVaeNumKernels), n_el, s);
    std::swap(buf_h, buf_acc);
  }

  // 4. activation_post + conv_post + clamp(-1, 1)
  const int final_ch = kAudioVaeDecDim >> kAudioVaeNumUps;  // 8
  audio_activation1d_snake_beta_f32(
      buf_h.f32(), m.act_post.up_filter.f32(), m.act_post.alpha.f32(),
      m.act_post.beta.f32(), m.act_post.down_filter.f32(), buf_mid.f32(),
      buf_tmp.f32(), batch, final_ch, length, s);
  conv1d_f32(rt, buf_tmp.f32(), m.conv_post.weight.f32(), nullptr, buf_up.f32(),
             col_buf.f32(), batch, final_ch, 1, length, 7, 1, 3, 1);

  const size_t total_out = static_cast<size_t>(batch) * out_samples;
  clamp_inplace_f32(buf_up.f32(), -1.0f, 1.0f, total_out, s);

  std::vector<float> out(total_out);
  H3_CUDA_CHECK(cudaMemcpyAsync(out.data(), buf_up.data,
                                total_out * sizeof(float),
                                cudaMemcpyDeviceToHost, s));
  rt.sync();
  return out;
}

}  // namespace umminfer::h3_video
