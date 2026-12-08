// SPDX-License-Identifier: Apache-2.0
#include "video_engine.hpp"

#include "audio_vae.hpp"
#include "h3/device.hpp"
#include "h3/embeddings.hpp"
#include "h3/kernels.hpp"
#include "h3/npy.hpp"
#include "h3/text_encoder.hpp"
#include "h3/tokenizer.hpp"
#include "h3/weights.hpp"
#include "video_dit.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"
#include "video_scheduler.hpp"
#include "video_vae.hpp"
#include "wav_writer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

namespace umminfer::h3_video {
namespace {

using namespace umminfer::h3;
using Clock = std::chrono::steady_clock;

long elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0)
      .count();
}

}  // namespace

void run_h3_video(const H3VideoParams& p, H3VideoTimings* tm) {
  const auto t_total0 = Clock::now();
  if (p.width % kCanvasMultiple != 0 || p.height % kCanvasMultiple != 0) {
    throw std::invalid_argument("width and height must be multiples of 32");
  }
  if (p.steps < 2) {
    throw std::invalid_argument("steps must be >= 2");
  }

  bool use_fp8 = p.fp8;
  if (const char* env = std::getenv("UMM_H3_VIDEO_FP8")) {
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0) {
      use_fp8 = true;
    }
  }

  // 1. Tokenize prompt & build packed 3-modality layout + dual schedules.
  H3Tokenizer tokenizer(p.model_dir + "/tokenizer");
  const std::vector<int> token_ids = tokenizer.encode_prompt(p.prompt);
  const int Nt = static_cast<int>(token_ids.size());
  const int aligned_frames = align_num_frames(p.frames);

  const VideoPackedLayout layout =
      build_t2va_layout(Nt, p.height, p.width, aligned_frames);
  const int lf = layout.num_latent_frames;
  const int lh = layout.latent_h;
  const int lw = layout.latent_w;
  const int Na_per_ch = layout.num_audio_latents;
  const int Na = layout.num_audio_rows;
  const int Nv = layout.num_video_rows;
  const int S = layout.seq_len;

  std::vector<float> pos_f(static_cast<size_t>(S) * 3);
  for (size_t i = 0; i < pos_f.size(); ++i) {
    pos_f[i] = static_cast<float>(layout.position_ids[i]);
  }
  const RotaryTable dit_rot = build_dit_rotary(pos_f, S, 16, 10000.0f);

  // Build dual rectified-flow schedules (video shift=12, audio shift=3).
  const FlowSchedule v_sched = build_flow_schedule(p.steps, kVideoFlowShift);
  const FlowSchedule a_sched = build_flow_schedule(p.steps, kAudioFlowShift);
  const int num_denoise_steps = static_cast<int>(
      std::min(v_sched.timesteps.size(), a_sched.timesteps.size()));

  // Read VAE normalization stats.
  std::vector<float> vae_mean(kVideoLatentChannels), vae_std(kVideoLatentChannels);
  {
    std::ifstream f(p.model_dir + "/vae/config.json");
    if (!f) throw std::runtime_error("cannot open vae/config.json");
    nlohmann::json j;
    f >> j;
    vae_mean = j.at("latents_mean").get<std::vector<float>>();
    vae_std = j.at("latents_std").get<std::vector<float>>();
  }
  std::vector<float> audio_mean(kAudioLatentChannels),
      audio_std(kAudioLatentChannels);
  {
    std::ifstream f(p.model_dir + "/audio_vae/config.json");
    if (!f) throw std::runtime_error("cannot open audio_vae/config.json");
    nlohmann::json j;
    f >> j;
    audio_mean = j.at("latents_mean").get<std::vector<float>>();
    audio_std = j.at("latents_std").get<std::vector<float>>();
  }

  H3Runtime rt(p.gpu);
  size_t total_vram = 0, min_free_vram = 0;
  auto sample_vram = [&]() {
    H3_CUDA_CHECK(cudaSetDevice(p.gpu));
    size_t fr = 0, tot = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    total_vram = tot;
    if (min_free_vram == 0 || fr < min_free_vram) min_free_vram = fr;
  };
  sample_vram();

  long load_ms = 0;
  long text_encode_ms = 0;
  long dit_ms = 0;
  long video_vae_ms = 0;
  long audio_vae_ms = 0;
  long mux_ms = 0;

  // 2. Text Encoder (Qwen3-VL-32B, hidden_states[50]) -> unload after encoding.
  std::vector<uint16_t> text_hidden_host(static_cast<size_t>(Nt) * kTeHidden);
  {
    auto t0 = Clock::now();
    WeightStore te_ws(rt, p.model_dir + "/text_encoder");
    auto te = load_text_encoder(te_ws);
    rt.sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

    auto t1 = Clock::now();
    DeviceBuf text_dev({Nt, kTeHidden}, DType::kBF16);
    text_encode(rt, *te, token_ids, text_dev.bf16());
    rt.sync();
    text_encode_ms = elapsed_ms(t1);

    H3_CUDA_CHECK(cudaMemcpy(text_hidden_host.data(), text_dev.data,
                             text_hidden_host.size() * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost));
  }

  // Optional pre-generated initial noise from .npy
  std::vector<float> init_vid_host;
  if (!p.init_video_latent_npy.empty()) {
    const NpyArray arr = read_npy(p.init_video_latent_npy);
    const size_t expected =
        static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw;
    if (arr.descr != "<f4" || arr.numel() != expected) {
      throw std::runtime_error("init_video_latent_npy shape/dtype mismatch");
    }
    init_vid_host.assign(arr.f32(), arr.f32() + expected);
  }
  std::vector<float> init_aud_host;
  if (!p.init_audio_latent_npy.empty()) {
    const NpyArray arr = read_npy(p.init_audio_latent_npy);
    const size_t expected = static_cast<size_t>(Na) * kAudioLatentChannels;
    if (arr.descr != "<f4" || arr.numel() != expected) {
      throw std::runtime_error("init_audio_latent_npy shape/dtype mismatch");
    }
    init_aud_host.assign(arr.f32(), arr.f32() + expected);
  }

  // 3. 3-Modality H3VideoDiT denoising -> unload after denoising.
  std::vector<float> denoised_video_latents_host(
      static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw);
  std::vector<float> denoised_audio_latents_host(
      static_cast<size_t>(kAudioChannels) * kAudioLatentChannels * Na_per_ch);
  {
    auto t0 = Clock::now();
    WeightStore dit_ws(rt, p.model_dir + "/transformer");
    auto dit = load_video_dit(dit_ws, use_fp8);
    rt.sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

    // Upload static layout tensors. We always use num_t = 2 ([t_video, t_audio])
    // so ts_indices & adaln_indices are 100% invariant across all steps and
    // one single CUDA Graph executes the entire 50-block stack!
    constexpr int kNumT = 2;
    std::vector<int> ts_indices_host(S, 0);
    std::vector<int> adaln_indices_host(S, 0);
    for (int r = 0; r < S; ++r) {
      const int tag = layout.token_tags[r];
      const int t_idx = (tag == kAudioTag) ? 1 : 0;
      ts_indices_host[r] = t_idx;
      adaln_indices_host[r] = t_idx * kDitModality + tag;
    }

    DeviceBuf ts_idx_d({S}, DType::kF32);
    DeviceBuf adaln_idx_d({S}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(ts_idx_d.data, ts_indices_host.data(),
                             S * sizeof(int), cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(adaln_idx_d.data, adaln_indices_host.data(),
                             S * sizeof(int), cudaMemcpyHostToDevice));

    DeviceBuf cos_d({S, 96}, DType::kF32);
    DeviceBuf sin_d({S, 96}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(cos_d.data, dit_rot.cos.data(),
                             dit_rot.cos.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin_d.data, dit_rot.sin.data(),
                             dit_rot.sin.size() * sizeof(float),
                             cudaMemcpyHostToDevice));

    DeviceBuf text_raw_d({Nt, kTeHidden}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(text_raw_d.data, text_hidden_host.data(),
                             text_hidden_host.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice));
    DeviceBuf refined_text_d({Nt, kDitHidden}, DType::kBF16);

    DeviceBuf v_latent_d({kVideoLatentChannels, lf, lh, lw}, DType::kF32);
    DeviceBuf v_rows_d({Nv, kVideoPatchDim}, DType::kF32);
    DeviceBuf v_vel_d({Nv, kVideoPatchDim}, DType::kF32);

    DeviceBuf a_rows_d({Na, kAudioLatentChannels}, DType::kF32);
    DeviceBuf a_vel_d({Na, kAudioLatentChannels}, DType::kF32);
    DeviceBuf a_planar_d({kAudioChannels, kAudioLatentChannels, Na_per_ch},
                         DType::kF32);

    DeviceBuf sin_emb_d({kNumT, kDitFreqDim}, DType::kF32);
    DeviceBuf temb_hid_d({kNumT, kDitTimeHidden}, DType::kF32);
    DeviceBuf temb_d({kNumT, kDitTimeDim}, DType::kF32);

    DeviceBuf v_mean_d({kVideoLatentChannels}, DType::kF32);
    DeviceBuf v_std_d({kVideoLatentChannels}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(v_mean_d.data, vae_mean.data(),
                             kVideoLatentChannels * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(v_std_d.data, vae_std.data(),
                             kVideoLatentChannels * sizeof(float),
                             cudaMemcpyHostToDevice));

    DeviceBuf a_mean_d({kAudioLatentChannels}, DType::kF32);
    DeviceBuf a_std_d({kAudioLatentChannels}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(a_mean_d.data, audio_mean.data(),
                             kAudioLatentChannels * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(a_std_d.data, audio_std.data(),
                             kAudioLatentChannels * sizeof(float),
                             cudaMemcpyHostToDevice));

    VideoDitWorkspace dit_work;
    dit_work.ensure(p.gpu, Nt, Na, Nv, kNumT, use_fp8);
    sample_vram();

    const int total_runs = 1 + std::max(0, p.warmup_runs);
    for (int run = 0; run < total_runs; ++run) {
      if (!init_vid_host.empty()) {
        H3_CUDA_CHECK(cudaMemcpyAsync(v_latent_d.data, init_vid_host.data(),
                                      init_vid_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, rt.stream));
      } else {
        randn_f32_philox(v_latent_d.f32(), p.seed,
                         static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw,
                         rt.stream);
      }
      patchify_video_3d_f32(v_latent_d.f32(), v_rows_d.f32(),
                            kVideoLatentChannels, lf, lh, lw, rt.stream);

      if (!init_aud_host.empty()) {
        H3_CUDA_CHECK(cudaMemcpyAsync(a_rows_d.data, init_aud_host.data(),
                                      init_aud_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, rt.stream));
      } else {
        randn_f32_philox(a_rows_d.f32(), p.seed + 1,
                         static_cast<size_t>(Na) * kAudioLatentChannels,
                         rt.stream);
      }
      rt.sync();

      auto t_den = Clock::now();
      // Refine text once per generation!
      video_dit_refine_text(rt, *dit, text_raw_d.bf16(), Nt,
                            refined_text_d.bf16(), dit_work);

      for (int step = 0; step < num_denoise_steps; ++step) {
        const float tv = v_sched.timesteps[step];
        const float ta = a_sched.timesteps[step];
        const std::vector<float> te_in =
            sinusoidal_time_embed(std::vector<float>{tv, ta}, kDitFreqDim);
        H3_CUDA_CHECK(cudaMemcpyAsync(
            sin_emb_d.data, te_in.data(),
            static_cast<size_t>(kNumT) * kDitFreqDim * sizeof(float),
            cudaMemcpyHostToDevice, rt.stream));
        video_dit_time_embed(rt, *dit, sin_emb_d.f32(), kNumT,
                             temb_hid_d.f32(), temb_d.f32());

        video_dit_forward(
            rt, *dit, v_rows_d.f32(), a_rows_d.f32(), refined_text_d.bf16(),
            Nt, Na, Nv, temb_d.f32(), kNumT, cos_d.f32(), sin_d.f32(),
            static_cast<const int*>(adaln_idx_d.data),
            static_cast<const int*>(ts_idx_d.data), v_vel_d.f32(),
            a_vel_d.f32(), &dit_work);

        euler_blend_step_f32(v_rows_d.f32(), v_vel_d.f32(), tv,
                             v_sched.sigmas[step], v_sched.sigmas[step + 1],
                             static_cast<size_t>(Nv) * kVideoPatchDim,
                             rt.stream);
        euler_blend_step_f32(a_rows_d.f32(), a_vel_d.f32(), ta,
                             a_sched.sigmas[step], a_sched.sigmas[step + 1],
                             static_cast<size_t>(Na) * kAudioLatentChannels,
                             rt.stream);
      }
      rt.sync();
      dit_ms = elapsed_ms(t_den);
    }

    // Unpatchify + denormalize video latents & audio latents.
    unpatchify_video_3d_f32(v_rows_d.f32(), v_latent_d.f32(),
                            kVideoLatentChannels, lf, lh, lw, rt.stream);
    latent_denorm_f32(v_latent_d.f32(), v_mean_d.f32(), v_std_d.f32(),
                      kVideoLatentChannels, lf * lh * lw, rt.stream);

    unpack_denorm_audio_rows_f32(a_rows_d.f32(), a_planar_d.f32(),
                                 a_mean_d.f32(), a_std_d.f32(), kAudioChannels,
                                 Na_per_ch, kAudioLatentChannels, rt.stream);

    H3_CUDA_CHECK(cudaMemcpyAsync(
        denoised_video_latents_host.data(), v_latent_d.data,
        denoised_video_latents_host.size() * sizeof(float),
        cudaMemcpyDeviceToHost, rt.stream));
    H3_CUDA_CHECK(cudaMemcpyAsync(
        denoised_audio_latents_host.data(), a_planar_d.data,
        denoised_audio_latents_host.size() * sizeof(float),
        cudaMemcpyDeviceToHost, rt.stream));
    rt.sync();
  }

  // 4. 3D Video VAE Decode -> unload after decode.
  int decoded_frames = 0;
  std::vector<float> decoded_video_cthw;
  {
    auto t0 = Clock::now();
    WeightStore vae_ws(rt, p.model_dir + "/vae");
    auto vvae = load_video_vae(vae_ws);
    rt.sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

    auto t1 = Clock::now();
    decoded_video_cthw = video_vae_decode(
        rt, *vvae, denoised_video_latents_host.data(), lf, lh, lw,
        &decoded_frames, p.use_vae_tiling);
    video_vae_ms = elapsed_ms(t1);
  }

  // 5. BigVGAN Audio VAE Decode -> unload after decode.
  std::vector<float> decoded_audio_stereo;
  {
    auto t0 = Clock::now();
    WeightStore avae_ws(rt, p.model_dir + "/audio_vae");
    auto avae = load_audio_vae(rt, avae_ws);
    rt.sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

    auto t1 = Clock::now();
    decoded_audio_stereo = audio_vae_decode(
        rt, *avae, denoised_audio_latents_host.data(), kAudioChannels,
        Na_per_ch);
    audio_vae_ms = elapsed_ms(t1);
  }

  // 6. Write WAV + mux video & audio to MP4.
  auto t_mux0 = Clock::now();
  const int audio_samples = Na_per_ch * kAudioHopLength;
  const bool keep_wav = !p.out_wav_path.empty();
  const std::string wav_path =
      keep_wav ? p.out_wav_path : (p.out_mp4_path + ".tmp.wav");
  write_wav_file(wav_path, decoded_audio_stereo.data(), kAudioChannels,
                 audio_samples, kAudioSamplingRate);

  if (!p.out_mp4_path.empty()) {
    const std::vector<uint8_t> rgb24 = video_imagenet_to_rgb24(
        decoded_video_cthw.data(), decoded_frames, p.height, p.width);
    mux_rgb24_and_wav_to_mp4(rgb24.data(), decoded_frames, p.height, p.width,
                             kVideoFps, wav_path, p.out_mp4_path);
    if (!keep_wav) {
      std::remove(wav_path.c_str());
    }
  }
  mux_ms = elapsed_ms(t_mux0);

  if (tm) {
    tm->load_ms = load_ms;
    tm->text_encode_ms = text_encode_ms;
    tm->dit_ms = dit_ms;
    tm->video_vae_ms = video_vae_ms;
    tm->audio_vae_ms = audio_vae_ms;
    tm->mux_ms = mux_ms;
    tm->total_ms = elapsed_ms(t_total0);
    tm->peak_vram_bytes =
        (total_vram > min_free_vram) ? (total_vram - min_free_vram) : 0;
    tm->resolved_frames = decoded_frames;
    tm->dit_steps = num_denoise_steps;
    tm->seq_len = S;
  }
}

}  // namespace umminfer::h3_video
