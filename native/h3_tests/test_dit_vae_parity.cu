// SPDX-License-Identifier: Apache-2.0
// DiT single-step and Transformer VAE decoder parity tests against PyTorch
// golden .npy tensors. Skipped unless H3_MODEL_DIR and H3_GOLDEN_DIR are set.
#include "h3/dit.hpp"
#include "h3/embeddings.hpp"
#include "h3/kernels.hpp"
#include "h3/layout.hpp"
#include "h3/npy.hpp"
#include "h3/scheduler.hpp"
#include "h3/vae.hpp"
#include "h3/weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace umminfer::h3;

namespace {

struct Metrics {
  double cos = 0.0;
  double max_abs = 0.0;
  double psnr = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n,
                    double peak_range = 1.0) {
  double dot = 0, na = 0, nb = 0, mse = 0, max_abs = 0;
  for (size_t i = 0; i < n; ++i) {
    double a = got[i], b = ref[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    double d = a - b;
    mse += d * d;
    if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
  }
  mse /= static_cast<double>(n);
  Metrics m;
  m.cos = dot / (std::sqrt(na) * std::sqrt(nb));
  m.max_abs = max_abs;
  m.psnr = (mse > 0.0) ? (10.0 * std::log10((peak_range * peak_range) / mse))
                       : 999.0;
  return m;
}

}  // namespace

int main() {
  const char* model = std::getenv("H3_MODEL_DIR");
  const char* golden = std::getenv("H3_GOLDEN_DIR");
  if (!model || !golden) {
    std::printf("h3_dit_vae_parity: skipped\n");
    return 0;
  }

  bool fp8 = false;
  if (const char* e = std::getenv("UMM_H3_FP8")) {
    if (std::strcmp(e, "1") == 0) fp8 = true;
  }

  H3Runtime rt(0);

  // ---- 1. VAE decoder parity (tiled, 1024x1024) --------------------------
  {
    const NpyArray z_npy = read_npy(std::string(golden) + "/vae_latent_in.npy");
    const NpyArray ref_npy = read_npy(std::string(golden) + "/vae_rgb_out.npy");
    const int lh = static_cast<int>(z_npy.shape[z_npy.shape.size() - 2]);
    const int lw = static_cast<int>(z_npy.shape[z_npy.shape.size() - 1]);
    const int H = lh * kVaeCompression, W = lw * kVaeCompression;

    WeightStore vws(rt, std::string(model) + "/vae_diffusers");
    auto vae = load_vae(vws);
    DeviceBuf z_dev({kLatentChannels, lh, lw}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(z_dev.data, z_npy.f32(),
                             z_npy.numel() * sizeof(float),
                             cudaMemcpyHostToDevice));
    std::vector<float> rgb(static_cast<size_t>(3) * H * W);
    vae_decode(rt, *vae, z_dev.f32(), lh, lw, rgb.data(), true);

    // Compare in [0, 1] pixel space for standard PSNR as well as raw ImageNet
    // space for cosine.
    const Metrics raw_m = compare_f32(rgb.data(), ref_npy.f32(), rgb.size());
    constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> p_got(rgb.size()), p_ref(rgb.size());
    for (int c = 0; c < 3; ++c) {
      for (int i = 0; i < H * W; ++i) {
        size_t idx = static_cast<size_t>(c) * H * W + i;
        p_got[idx] = std::fmin(1.0f, std::fmax(0.0f, rgb[idx] * kStd[c] + kMean[c]));
        p_ref[idx] = std::fmin(1.0f, std::fmax(0.0f, ref_npy.f32()[idx] * kStd[c] + kMean[c]));
      }
    }
    const Metrics pix_m = compare_f32(p_got.data(), p_ref.data(), p_got.size(), 1.0);
    std::printf("vae decode (%dx%d): cos=%.6f max_abs=%.5f pixel_PSNR=%.2f dB\n",
                W, H, raw_m.cos, raw_m.max_abs, pix_m.psnr);
    if (raw_m.cos < 0.999 && pix_m.psnr < 45.0) {
      std::fprintf(stderr, "vae parity below threshold\n");
      return 1;
    }
  }

  // ---- 2. DiT single-step parity -----------------------------------------
  {
    const NpyArray txt_npy = read_npy(std::string(golden) + "/text_hidden50.npy");
    const NpyArray lat_npy = read_npy(std::string(golden) + "/dit_step0_latent_in.npy");
    const NpyArray vel_ref = read_npy(std::string(golden) + "/dit_step0_vel_out.npy");

    const int Nt = static_cast<int>(txt_npy.shape[1]);
    const int lh = static_cast<int>(lat_npy.shape[lat_npy.shape.size() - 2]);
    const int lw = static_cast<int>(lat_npy.shape[lat_npy.shape.size() - 1]);
    const int H = lh * kVaeCompression, W = lw * kVaeCompression;
    const PackedLayout layout = build_text2image_layout(Nt, H, W);
    const int Ni = layout.num_image_rows, S = layout.seq_len;

    std::vector<float> pos_f(S * 3);
    for (int i = 0; i < S * 3; ++i)
      pos_f[i] = static_cast<float>(layout.position_ids[i]);
    const RotaryTable rot = build_dit_rotary(pos_f, S, 16, 10000.0f);
    const H3Schedule sched = build_h3_schedule();

    WeightStore dws(rt, std::string(model) + "/transformer_diffusers");
    auto dit = load_dit(dws, fp8);

    // Upload text hidden states as BF16
    std::vector<uint16_t> txt_bf16(txt_npy.numel());
    for (size_t i = 0; i < txt_bf16.size(); ++i)
      txt_bf16[i] = bf16_to_bits(txt_npy.f32()[i]);
    DeviceBuf txt_dev({Nt, kDitTextDim}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(txt_dev.data, txt_bf16.data(),
                             txt_bf16.size() * 2, cudaMemcpyHostToDevice));

    DeviceBuf lat_dev({kLatentChannels, lh, lw}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(lat_dev.data, lat_npy.f32(),
                             lat_npy.numel() * 4, cudaMemcpyHostToDevice));
    DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
    patchify_2x2_f32(lat_dev.f32(), rows.f32(), kLatentChannels, lh, lw,
                     rt.stream);

    DeviceBuf tags({S}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(tags.data, layout.token_tags.data(),
                             S * sizeof(int), cudaMemcpyHostToDevice));
    DeviceBuf cos_d({S, 96}, DType::kF32), sin_d({S, 96}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(cos_d.data, rot.cos.data(), rot.cos.size() * 4,
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin_d.data, rot.sin.data(), rot.sin.size() * 4,
                             cudaMemcpyHostToDevice));

    const std::vector<float> te_in =
        sinusoidal_time_embed(std::vector<float>{sched.timesteps[0]}, kDitFreqDim);
    DeviceBuf time_emb({1, kDitFreqDim}, DType::kF32);
    DeviceBuf temb_hidden({1, kDitTimeHidden}, DType::kF32);
    DeviceBuf temb({1, kDitTimeDim}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(time_emb.data, te_in.data(), kDitFreqDim * 4,
                             cudaMemcpyHostToDevice));
    gemm_f32(rt, time_emb.f32(), dit->time_l1_w.f32(), dit->time_l1_b.f32(),
             temb_hidden.f32(), 1, kDitTimeHidden, kDitFreqDim);
    silu_inplace_f32(temb_hidden.f32(), kDitTimeHidden, rt.stream);
    gemm_f32(rt, temb_hidden.f32(), dit->time_l2_w.f32(),
             dit->time_l2_b.f32(), temb.f32(), 1, kDitTimeDim, kDitTimeHidden);

    DeviceBuf vel_dev({Ni, kPatchDim}, DType::kF32);
    dit_forward(rt, *dit, rows.f32(), txt_dev.bf16(), Nt, Ni, temb.f32(),
                cos_d.f32(), sin_d.f32(), static_cast<const int*>(tags.data),
                0, vel_dev.f32());
    rt.sync();

    std::vector<float> vel_got(static_cast<size_t>(Ni) * kPatchDim);
    H3_CUDA_CHECK(cudaMemcpy(vel_got.data(), vel_dev.data,
                             vel_got.size() * 4, cudaMemcpyDeviceToHost));

    const Metrics m = compare_f32(vel_got.data(), vel_ref.f32(), vel_got.size());
    std::printf("dit step0 (%s): cos=%.6f max_abs=%.5f\n",
                fp8 ? "fp8" : "bf16", m.cos, m.max_abs);
    if (!fp8 && m.cos < 0.999) {
      std::fprintf(stderr, "dit bf16 parity below threshold\n");
      return 1;
    }
  }

  std::printf("h3_dit_vae_parity: ok\n");
  return 0;
}
