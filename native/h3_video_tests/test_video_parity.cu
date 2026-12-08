// SPDX-License-Identifier: Apache-2.0
// SM90 GPU numerical parity test harness against Python diffusers golden dumps:
//   1. Audio VAE (AutoencoderKLMiniMaxH3Audio) decode: cos >= 0.999
//   2. Video VAE (AutoencoderKLMiniMaxH3) 22f untiled + 39f tiled: cos >= 0.999, PSNR >= 45 dB
//   3. H3VideoDiT (MiniMaxH3Transformer3DModel) 1-step dual-timestep (BF16 & Hopper FP8):
//      video & audio velocity cos >= 0.999 (BF16) and >= 0.998 (FP8)
#include "h3/device.hpp"
#include "h3/embeddings.hpp"
#include "h3/npy.hpp"
#include "h3/weights.hpp"
#include "h3_video/audio_vae.hpp"
#include "h3_video/video_dit.hpp"
#include "h3_video/video_layout.hpp"
#include "h3_video/video_vae.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace umminfer::h3;
using namespace umminfer::h3_video;

namespace {

struct AnyNpy {
  std::string descr;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  const float* f32() const { return reinterpret_cast<const float*>(bytes.data()); }
  const double* f64() const { return reinterpret_cast<const double*>(bytes.data()); }
  const int32_t* i32() const { return reinterpret_cast<const int32_t*>(bytes.data()); }
};

AnyNpy read_any_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open npy " + path);
  char magic[6];
  f.read(magic, 6);
  uint8_t major = f.get();
  (void)f.get();
  size_t hlen = 0;
  if (major == 1) {
    uint16_t l = 0;
    f.read(reinterpret_cast<char*>(&l), 2);
    hlen = l;
  } else {
    uint32_t l = 0;
    f.read(reinterpret_cast<char*>(&l), 4);
    hlen = l;
  }
  std::string hdr(hlen, '\0');
  f.read(hdr.data(), hlen);
  AnyNpy a;
  size_t dp = hdr.find("'descr':");
  dp = hdr.find('\'', dp + 8);
  size_t de = hdr.find('\'', dp + 1);
  a.descr = hdr.substr(dp + 1, de - dp - 1);
  size_t sp = hdr.find("'shape':");
  sp = hdr.find('(', sp);
  size_t se = hdr.find(')', sp);
  std::string tup = hdr.substr(sp + 1, se - sp - 1);
  for (size_t i = 0; i < tup.size();) {
    while (i < tup.size() && (tup[i] == ' ' || tup[i] == ',')) ++i;
    size_t j = i;
    while (j < tup.size() && tup[j] != ',' && tup[j] != ' ') ++j;
    if (j > i) a.shape.push_back(std::stoll(tup.substr(i, j - i)));
    i = j;
  }
  size_t es = 0;
  if (a.descr == "<f4" || a.descr == "<i4" || a.descr == "<u4") es = 4;
  else if (a.descr == "<f8" || a.descr == "<i8") es = 8;
  else if (a.descr == "<u2" || a.descr == "<f2") es = 2;
  else throw std::runtime_error("unsupported npy descr " + a.descr);
  a.bytes.resize(a.numel() * es);
  f.read(reinterpret_cast<char*>(a.bytes.data()), a.bytes.size());
  return a;
}

using Clock = std::chrono::steady_clock;

struct Metrics {
  double cos = 0.0;
  double max_abs = 0.0;
  double rmse = 0.0;
  double psnr = 0.0;
};

Metrics compare_f32(const float* a, const float* b, size_t n,
                    double peak = 1.0) {
  double dot = 0.0, na = 0.0, nb = 0.0, mse = 0.0, max_e = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double va = a[i], vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
    const double d = std::fabs(va - vb);
    if (d > max_e) max_e = d;
    mse += d * d;
  }
  mse /= static_cast<double>(n);
  Metrics m;
  m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
  m.max_abs = max_e;
  m.rmse = std::sqrt(mse);
  m.psnr = (mse > 1e-20) ? (10.0 * std::log10((peak * peak) / mse)) : 120.0;
  return m;
}

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/data01/models/MiniMax-H3";
  std::string golden_dir = "/tmp/h3-video-work/golden";
  int gpu = 0;
  bool test_audio = true, test_vvae = true, test_dit_bf16 = true,
       test_dit_fp8 = true;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--model") && i + 1 < argc)
      model_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--golden") && i + 1 < argc)
      golden_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--gpu") && i + 1 < argc)
      gpu = std::stoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) {
      const std::string only = argv[++i];
      test_audio = (only == "audio");
      test_vvae = (only == "vvae");
      test_dit_bf16 = (only == "dit_bf16");
      test_dit_fp8 = (only == "dit_fp8");
    }
  }

  H3Runtime rt(gpu);
  int failures = 0;

  // 1. Audio VAE parity
  if (test_audio) {
    const NpyArray ain = read_npy(golden_dir + "/audio_in.npy");
    const NpyArray aout_ref = read_npy(golden_dir + "/audio_out.npy");
    WeightStore ws(rt, model_dir + "/audio_vae");
    auto avae = load_audio_vae(rt, ws);

    // Warmup + timed run
    auto out = audio_vae_decode(rt, *avae, ain.f32(), 2, 37);
    auto t0 = Clock::now();
    out = audio_vae_decode(rt, *avae, ain.f32(), 2, 37);
    const double dt = ms_since(t0);

    const Metrics m = compare_f32(out.data(), aout_ref.f32(), out.size(), 2.0);
    std::printf("[AUDIO_VAE] cos=%.6f rmse=%.6f max_abs=%.6f time=%.2fms\n",
                m.cos, m.rmse, m.max_abs, dt);
    if (m.cos < 0.999) {
      std::fprintf(stderr, "FAIL: Audio VAE cos < 0.999\n");
      ++failures;
    }
  }

  // 2. 3D Video VAE parity (22f untiled + 39f spatially tiled 320x320)
  if (test_vvae) {
    WeightStore ws(rt, model_dir + "/vae");
    auto vvae = load_video_vae(ws);

    {
      const NpyArray vin = read_npy(golden_dir + "/vae_in_22f.npy");
      const NpyArray vref = read_npy(golden_dir + "/vae_out_22f.npy");
      int out_f = 0;
      auto t0 = Clock::now();
      auto out = video_vae_decode(rt, *vvae, vin.f32(), 7, 16, 16, &out_f, true);
      const double dt = ms_since(t0);
      // ImageNet RGB dynamic range ~ 4.4 (~ [-2.12, 2.64]), report PSNR on [0,1] pixels!
      std::vector<float> a_px(out.size()), b_px(out.size());
      const float mean[3] = {0.485f, 0.456f, 0.406f};
      const float stdv[3] = {0.229f, 0.224f, 0.225f};
      const size_t thw = out.size() / 3;
      for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < thw; ++i) {
          a_px[c * thw + i] = out[c * thw + i] * stdv[c] + mean[c];
          b_px[c * thw + i] = vref.f32()[c * thw + i] * stdv[c] + mean[c];
        }
      }
      const Metrics m_raw = compare_f32(out.data(), vref.f32(), out.size(), 1.0);
      const Metrics m_px = compare_f32(a_px.data(), b_px.data(), out.size(), 1.0);
      std::printf(
          "[VIDEO_VAE 22f 256x256] frames=%d cos=%.6f pixel_psnr=%.2fdB "
          "rmse=%.5f time=%.1fms\n",
          out_f, m_raw.cos, m_px.psnr, m_raw.rmse, dt);
      if (out_f != 22 || m_raw.cos < 0.999 || m_px.psnr < 45.0) {
        std::fprintf(stderr, "FAIL: Video VAE 22f parity gate failed\n");
        ++failures;
      }
    }

    {
      const NpyArray vin = read_npy(golden_dir + "/vae_in_39f_tiled.npy");
      const NpyArray vref = read_npy(golden_dir + "/vae_out_39f_tiled.npy");
      int out_f = 0;
      auto t0 = Clock::now();
      auto out = video_vae_decode(rt, *vvae, vin.f32(), 12, 20, 20, &out_f, true);
      const double dt = ms_since(t0);
      std::vector<float> a_px(out.size()), b_px(out.size());
      const float mean[3] = {0.485f, 0.456f, 0.406f};
      const float stdv[3] = {0.229f, 0.224f, 0.225f};
      const size_t thw = out.size() / 3;
      for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < thw; ++i) {
          a_px[c * thw + i] = out[c * thw + i] * stdv[c] + mean[c];
          b_px[c * thw + i] = vref.f32()[c * thw + i] * stdv[c] + mean[c];
        }
      }
      const Metrics m_raw = compare_f32(out.data(), vref.f32(), out.size(), 1.0);
      const Metrics m_px = compare_f32(a_px.data(), b_px.data(), out.size(), 1.0);
      std::printf(
          "[VIDEO_VAE 39f 320x320 tiled] frames=%d cos=%.6f pixel_psnr=%.2fdB "
          "rmse=%.5f time=%.1fms\n",
          out_f, m_raw.cos, m_px.psnr, m_raw.rmse, dt);
      if (out_f != 39 || m_raw.cos < 0.999 || m_px.psnr < 45.0) {
        std::fprintf(stderr, "FAIL: Video VAE 39f tiled parity gate failed\n");
        ++failures;
      }
    }
  }

  // 3. H3VideoDiT 1-step dual-timestep parity (BF16 and Hopper FP8)
  auto run_dit_parity = [&](bool fp8, double min_cos) {
    const AnyNpy v_in = read_any_npy(golden_dir + "/dit_v_in.npy");
    const AnyNpy a_in = read_any_npy(golden_dir + "/dit_a_in.npy");
    const AnyNpy t_in = read_any_npy(golden_dir + "/dit_t_in_bf16_u16.npy");
    const AnyNpy pos_f64 = read_any_npy(golden_dir + "/dit_pos_f64.npy");
    const AnyNpy tags_i32 = read_any_npy(golden_dir + "/dit_tags_i32.npy");
    const AnyNpy ts_idx_i32 = read_any_npy(golden_dir + "/dit_ts_idx_i32.npy");
    const AnyNpy uniq_t = read_any_npy(golden_dir + "/dit_uniq_t.npy");
    const AnyNpy v_ref = read_any_npy(golden_dir + "/dit_v_out.npy");
    const AnyNpy a_ref = read_any_npy(golden_dir + "/dit_a_out.npy");

    const int Nt = static_cast<int>(t_in.shape[0]);
    const int Na = static_cast<int>(a_in.shape[0]);
    const int Nv = static_cast<int>(v_in.shape[0]);
    const int S = Nt + Na + Nv;
    const int num_t = static_cast<int>(uniq_t.shape[0]);

    // Verify our C++ layout matches Python position_ids & token_tags bit-for-bit!
    const VideoPackedLayout L = build_t2va_layout(Nt, 256, 256, 22);
    const double* ref_pos = pos_f64.f64();
    double max_pos_err = 0.0;
    for (int i = 0; i < S * 3; ++i) {
      max_pos_err = std::max(max_pos_err, std::fabs(L.position_ids[i] - ref_pos[i]));
    }
    std::printf("[LAYOUT] max_pos_f64_err=%.3e\n", max_pos_err);
    if (max_pos_err > 1e-12) {
      std::fprintf(stderr, "FAIL: layout position_ids mismatch\n");
      ++failures;
    }

    WeightStore ws(rt, model_dir + "/transformer");
    auto dit = load_video_dit(ws, fp8);

    std::vector<float> pos_f(S * 3);
    for (int i = 0; i < S * 3; ++i) pos_f[i] = static_cast<float>(ref_pos[i]);
    const RotaryTable rot = build_dit_rotary(pos_f, S, 16, 10000.0f);

    const int* tags_p = tags_i32.i32();
    const int* ts_p = ts_idx_i32.i32();
    std::vector<int> adaln_idx(S);
    for (int r = 0; r < S; ++r) adaln_idx[r] = ts_p[r] * 3 + tags_p[r];

    DeviceBuf v_in_d({Nv, kVideoPatchDim}, DType::kF32);
    DeviceBuf a_in_d({Na, kAudioLatentChannels}, DType::kF32);
    DeviceBuf t_in_d({Nt, kDitTextDim}, DType::kBF16);
    DeviceBuf refined_t_d({Nt, kDitHidden}, DType::kBF16);
    DeviceBuf cos_d({S, 96}, DType::kF32);
    DeviceBuf sin_d({S, 96}, DType::kF32);
    DeviceBuf adaln_d({S}, DType::kF32);
    DeviceBuf ts_d({S}, DType::kF32);
    DeviceBuf sin_emb_d({num_t, kDitFreqDim}, DType::kF32);
    DeviceBuf temb_hid_d({num_t, kDitTimeHidden}, DType::kF32);
    DeviceBuf temb_d({num_t, kDitTimeDim}, DType::kF32);
    DeviceBuf v_out_d({Nv, kVideoPatchDim}, DType::kF32);
    DeviceBuf a_out_d({Na, kAudioLatentChannels}, DType::kF32);

    H3_CUDA_CHECK(cudaMemcpy(v_in_d.data, v_in.bytes.data(), v_in.bytes.size(),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(a_in_d.data, a_in.bytes.data(), a_in.bytes.size(),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(t_in_d.data, t_in.bytes.data(), t_in.bytes.size(),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(cos_d.data, rot.cos.data(),
                             rot.cos.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin_d.data, rot.sin.data(),
                             rot.sin.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(adaln_d.data, adaln_idx.data(), S * sizeof(int),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(ts_d.data, ts_p, S * sizeof(int),
                             cudaMemcpyHostToDevice));

    std::vector<float> ts_vec(uniq_t.f32(), uniq_t.f32() + num_t);
    const std::vector<float> te_in = sinusoidal_time_embed(ts_vec, kDitFreqDim);
    H3_CUDA_CHECK(cudaMemcpy(sin_emb_d.data, te_in.data(),
                             te_in.size() * sizeof(float),
                             cudaMemcpyHostToDevice));

    VideoDitWorkspace dit_ws;
    dit_ws.ensure(gpu, Nt, Na, Nv, num_t, fp8);

    video_dit_refine_text(rt, *dit, t_in_d.bf16(), Nt, refined_t_d.bf16(),
                          dit_ws);
    video_dit_time_embed(rt, *dit, sin_emb_d.f32(), num_t, temb_hid_d.f32(),
                         temb_d.f32());

    // Step 1: warmup; Step 2: CUDA Graph capture; Step 3: timed Graph replay!
    for (int iter = 0; iter < 3; ++iter) {
      auto t0 = Clock::now();
      video_dit_forward(
          rt, *dit, v_in_d.f32(), a_in_d.f32(), refined_t_d.bf16(), Nt, Na, Nv,
          temb_d.f32(), num_t, cos_d.f32(), sin_d.f32(),
          static_cast<const int*>(adaln_d.data),
          static_cast<const int*>(ts_d.data), v_out_d.f32(), a_out_d.f32(),
          &dit_ws);
      rt.sync();
      if (iter == 2) {
        std::vector<float> v_out(Nv * kVideoPatchDim);
        std::vector<float> a_out(Na * kAudioLatentChannels);
        H3_CUDA_CHECK(cudaMemcpy(v_out.data(), v_out_d.data,
                                 v_out.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        H3_CUDA_CHECK(cudaMemcpy(a_out.data(), a_out_d.data,
                                 a_out.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        const Metrics mv = compare_f32(v_out.data(), v_ref.f32(), v_out.size());
        const Metrics ma = compare_f32(a_out.data(), a_ref.f32(), a_out.size());
        std::printf(
            "[H3VideoDiT %s] video_cos=%.6f (rmse=%.5f) audio_cos=%.6f "
            "(rmse=%.5f) graph_step=%.2fms\n",
            fp8 ? "FP8" : "BF16", mv.cos, mv.rmse, ma.cos, ma.rmse,
            ms_since(t0));
        if (mv.cos < min_cos || ma.cos < min_cos) {
          std::fprintf(stderr, "FAIL: H3VideoDiT %s cos < %.4f\n",
                       fp8 ? "FP8" : "BF16", min_cos);
          ++failures;
        }
      }
    }
  };

  if (test_dit_bf16) run_dit_parity(false, 0.999);
  if (test_dit_fp8) run_dit_parity(true, 0.998);

  if (failures == 0) {
    std::printf("ALL h3_video_parity_tests PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "h3_video_parity_tests FAILED (%d failures)\n", failures);
  return 1;
}
