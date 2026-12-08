// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"

#include "dit.hpp"
#include "embeddings.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "npy.hpp"
#include "png.hpp"
#include "scheduler.hpp"
#include "text_encoder.hpp"
#include "tokenizer.hpp"
#include "vae.hpp"
#include "weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace umminfer::h3 {
namespace {
using Clock = std::chrono::steady_clock;
long ms(Clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                                t0)
      .count();
}
double ms_f(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int resolve_dit_gpu2(int gpu, int text_gpu, int explicit_gpu2, bool use_fp8) {
  int g2 = explicit_gpu2;
  if (g2 < 0) {
    if (const char* env_g2 = std::getenv("UMM_H3_DIT_GPU2");
        env_g2 && env_g2[0] != '\0') {
      g2 = std::atoi(env_g2);
    } else if (const char* env_tp = std::getenv("UMM_H3_TP");
               env_tp && std::strcmp(env_tp, "2") == 0) {
      if (text_gpu != gpu) {
        g2 = text_gpu;
      } else {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
          g2 = (gpu + 1) % ndev;
        }
      }
    }
  }
  if (g2 < 0 || g2 == gpu) return -1;
  if (!use_fp8) {
    throw std::invalid_argument(
        "H3DiT TP=2 (dit_gpu2=" + std::to_string(g2) +
        ") requires FP8 precision (--prec fp8 or UMM_H3_FP8=1)");
  }
  return g2;
}
}  // namespace

int run_h3_png(const H3Params& p, std::string* png_out, H3Timings* t) {
  const auto t0 = Clock::now();
  if (p.width % kCanvasMultiple || p.height % kCanvasMultiple)
    throw std::invalid_argument("width/height must be multiples of 32");

  bool use_fp8 = p.fp8;
  if (const char* env_fp8 = std::getenv("UMM_H3_FP8")) {
    if (std::strcmp(env_fp8, "1") == 0 || std::strcmp(env_fp8, "true") == 0)
      use_fp8 = true;
  }

  // ---- layout and host tables ---------------------------------------------
  H3Tokenizer tokenizer(p.model_dir + "/tokenizer");
  const std::vector<int> ids = tokenizer.encode_prompt(p.prompt);
  const int Nt = static_cast<int>(ids.size());
  const PackedLayout layout =
      build_text2image_layout(Nt, p.height, p.width);
  const int lh = layout.latent_h, lw = layout.latent_w;
  const int Ni = layout.num_image_rows;
  const int S = layout.seq_len;

  std::vector<float> pos_f(S * 3);
  for (int i = 0; i < S * 3; ++i)
    pos_f[i] = static_cast<float>(layout.position_ids[i]);
  const RotaryTable dit_rot = build_dit_rotary(pos_f, S, 16, 10000.0f);
  const H3Schedule sched = build_h3_schedule();

  std::vector<float> vae_mean(kLatentChannels), vae_std(kLatentChannels);
  {
    std::ifstream cfg(p.model_dir + "/vae_diffusers/config.json");
    nlohmann::json j;
    cfg >> j;
    vae_mean = j.at("latents_mean").get<std::vector<float>>();
    vae_std = j.at("latents_std").get<std::vector<float>>();
  }

  const bool single_gpu = (p.gpu == p.text_gpu);
  H3Runtime rt(p.gpu);
  std::unique_ptr<H3Runtime> te_rt_owned;
  H3Runtime* te_rt_ptr = &rt;
  if (!single_gpu) {
    te_rt_owned = std::make_unique<H3Runtime>(p.text_gpu);
    te_rt_ptr = te_rt_owned.get();
  }

  size_t total_vram = 0, min_free_vram = 0;
  auto sample_vram = [&]() {
    H3_CUDA_CHECK(cudaSetDevice(p.gpu));
    size_t f = 0, tot = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&f, &tot));
    total_vram = tot;
    if (min_free_vram == 0 || f < min_free_vram) min_free_vram = f;
  };
  sample_vram();

  // ---- text encode --------------------------------------------------------
  long load_ms_accum = 0;
  long encode_ms_val = 0;
  std::vector<uint16_t> text_hidden_host;
  std::unique_ptr<H3TextEncoder> te_resident;
  DeviceBuf text_hidden_te;

  {
    auto t_load_te = Clock::now();
    WeightStore te_ws(*te_rt_ptr, p.model_dir + "/text_encoder");
    auto te = load_text_encoder(te_ws);
    sample_vram();
    load_ms_accum += ms(t_load_te);

    auto t_enc = Clock::now();
    text_hidden_te = DeviceBuf({Nt, kTeHidden}, DType::kBF16);
    text_encode(*te_rt_ptr, *te, ids, text_hidden_te.bf16());
    te_rt_ptr->sync();
    encode_ms_val = ms(t_enc);

    if (single_gpu) {
      // Stash small [Nt, 5120] tensor on host and release the ~50 GB text tower
      // before loading the DiT + VAE onto the same GPU.
      text_hidden_host.resize(static_cast<size_t>(Nt) * kTeHidden);
      H3_CUDA_CHECK(cudaMemcpy(text_hidden_host.data(), text_hidden_te.data,
                               text_hidden_host.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost));
      text_hidden_te = DeviceBuf();
    } else {
      te_resident = std::move(te);
    }
  }

  // ---- load DiT (1-GPU or NVLink TP=2) and VAE ----------------------------
  const int dit_gpu2 = resolve_dit_gpu2(p.gpu, p.text_gpu, p.dit_gpu2, use_fp8);
  const bool use_tp2 = (dit_gpu2 >= 0);
  std::unique_ptr<H3Runtime> dit_rt1_owned;
  H3Runtime* dit_rt1_ptr = nullptr;
  if (use_tp2) {
    if (!single_gpu && dit_gpu2 == p.text_gpu) {
      dit_rt1_ptr = te_rt_ptr;
    } else {
      dit_rt1_owned = std::make_unique<H3Runtime>(dit_gpu2);
      dit_rt1_ptr = dit_rt1_owned.get();
    }
  }

  H3_CUDA_CHECK(cudaSetDevice(p.gpu));
  auto t_load_dv = Clock::now();
  std::unique_ptr<H3DiT> dit;
  std::unique_ptr<H3DiTTp2> dit_tp2;
  if (use_tp2) {
    WeightStore dit_ws0(rt, p.model_dir + "/transformer_diffusers");
    WeightStore dit_ws1(*dit_rt1_ptr, p.model_dir + "/transformer_diffusers");
    dit_tp2 = load_dit_tp2(dit_ws0, dit_ws1, p.gpu, dit_gpu2, use_fp8);
  } else {
    WeightStore dit_ws(rt, p.model_dir + "/transformer_diffusers");
    dit = load_dit(dit_ws, use_fp8);
  }
  H3_CUDA_CHECK(cudaSetDevice(p.gpu));
  WeightStore vae_ws(rt, p.model_dir + "/vae_diffusers");
  auto vae = load_vae(vae_ws);
  rt.sync();
  if (dit_rt1_ptr) dit_rt1_ptr->sync();
  sample_vram();
  load_ms_accum += ms(t_load_dv);
  if (t) t->load_ms = load_ms_accum;

  // Move text hidden states onto p.gpu
  DeviceBuf text_hidden({Nt, kTeHidden}, DType::kBF16);
  if (single_gpu) {
    H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, text_hidden_host.data(),
                             text_hidden_host.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice));
  } else {
    int can_access = 0;
    cudaDeviceCanAccessPeer(&can_access, p.gpu, p.text_gpu);
    if (can_access) {
      cudaSetDevice(p.gpu);
      cudaError_t pe = cudaDeviceEnablePeerAccess(p.text_gpu, 0);
      if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      H3_CUDA_CHECK(cudaMemcpyPeer(text_hidden.data, p.gpu, text_hidden_te.data,
                                   p.text_gpu,
                                   static_cast<size_t>(Nt) * kTeHidden *
                                       sizeof(Bf16)));
    } else {
      std::vector<uint16_t> host(static_cast<size_t>(Nt) * kTeHidden);
      H3_CUDA_CHECK(cudaSetDevice(p.text_gpu));
      H3_CUDA_CHECK(cudaMemcpy(host.data(), text_hidden_te.data,
                               host.size() * 2, cudaMemcpyDeviceToHost));
      H3_CUDA_CHECK(cudaSetDevice(p.gpu));
      H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, host.data(), host.size() * 2,
                               cudaMemcpyHostToDevice));
    }
  }
  H3_CUDA_CHECK(cudaSetDevice(p.gpu));

  // ---- device layout tables & workspaces ----------------------------------
  DeviceBuf tags({S}, DType::kF32);  // 4-byte storage read as int
  H3_CUDA_CHECK(cudaMemcpy(tags.data, layout.token_tags.data(),
                           S * sizeof(int), cudaMemcpyHostToDevice));
  DeviceBuf cos({S, 96}, DType::kF32), sin({S, 96}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos.data, dit_rot.cos.data(),
                           dit_rot.cos.size() * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin.data, dit_rot.sin.data(),
                           dit_rot.sin.size() * 4, cudaMemcpyHostToDevice));

  DeviceBuf mean_d({kLatentChannels}, DType::kF32);
  DeviceBuf std_d({kLatentChannels}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(mean_d.data, vae_mean.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(std_d.data, vae_std.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));

  std::vector<float> init_latent_host;
  if (!p.init_latent_npy.empty()) {
    const NpyArray arr = read_npy(p.init_latent_npy);
    if (arr.descr != "<f4" ||
        arr.numel() != static_cast<size_t>(kLatentChannels) * lh * lw) {
      throw std::runtime_error("init_latent_npy shape/dtype mismatch");
    }
    init_latent_host.assign(arr.f32(), arr.f32() + arr.numel());
  }

  DeviceBuf latent({kLatentChannels, lh, lw}, DType::kF32);
  DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
  DeviceBuf vel({Ni, kPatchDim}, DType::kF32);
  DeviceBuf time_emb({1, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hidden({1, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({1, kDitTimeDim}, DType::kF32);
  DitWorkspace dit_work;
  DitWorkspaceTp2 dit_work_tp2;
  if (use_tp2) {
    dit_work_tp2.ensure(p.gpu, dit_gpu2, Nt, Ni, use_fp8);
  } else {
    dit_work.ensure(p.gpu, Nt, Ni, use_fp8);
  }
  sample_vram();

  const int H = lh * kVaeCompression, W = lw * kVaeCompression;
  std::vector<float> rgb(static_cast<size_t>(3) * H * W);

  long denoise_ms_val = 0;
  long vae_ms_val = 0;
  const int total_runs = 1 + std::max(0, p.warmup_runs);

  for (int run = 0; run < total_runs; ++run) {
    if (!single_gpu && run > 0) {
      auto t_enc = Clock::now();
      text_encode(*te_rt_ptr, *te_resident, ids, text_hidden_te.bf16());
      te_rt_ptr->sync();
      encode_ms_val = ms(t_enc);
    }

    if (!init_latent_host.empty()) {
      H3_CUDA_CHECK(cudaMemcpyAsync(latent.data, init_latent_host.data(),
                                    init_latent_host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, rt.stream));
    } else {
      randn_f32_philox(latent.f32(), p.seed,
                       static_cast<size_t>(kLatentChannels) * lh * lw,
                       rt.stream);
    }
    patchify_2x2_f32(latent.f32(), rows.f32(), kLatentChannels, lh, lw,
                     rt.stream);
    rt.sync();

    const H3DiT& dit_ref = use_tp2 ? *dit_tp2->rank0 : *dit;
    auto t_den = Clock::now();
    for (int step = 0; step < kNumPddHeads; ++step) {
      const float timestep = sched.timesteps[step];
      const std::vector<float> te_in =
          sinusoidal_time_embed(std::vector<float>{timestep}, kDitFreqDim);
      H3_CUDA_CHECK(cudaMemcpyAsync(time_emb.data, te_in.data(),
                                    kDitFreqDim * 4, cudaMemcpyHostToDevice,
                                    rt.stream));
      gemm_f32(rt, time_emb.f32(), dit_ref.time_l1_w.f32(),
               dit_ref.time_l1_b.f32(), temb_hidden.f32(), 1, kDitTimeHidden,
               kDitFreqDim);
      silu_inplace_f32(temb_hidden.f32(), kDitTimeHidden, rt.stream);
      gemm_f32(rt, temb_hidden.f32(), dit_ref.time_l2_w.f32(),
               dit_ref.time_l2_b.f32(), temb.f32(), 1, kDitTimeDim,
               kDitTimeHidden);

      if (use_tp2) {
        dit_forward_tp2(rt, *dit_rt1_ptr, *dit_tp2, rows.f32(),
                        text_hidden.bf16(), Nt, Ni, temb.f32(), cos.f32(),
                        sin.f32(), static_cast<const int*>(tags.data), step,
                        vel.f32(), &dit_work_tp2,
                        /*reuse_refined_text=*/step > 0);
      } else {
        dit_forward(rt, *dit, rows.f32(), text_hidden.bf16(), Nt, Ni,
                    temb.f32(), cos.f32(), sin.f32(),
                    static_cast<const int*>(tags.data), step, vel.f32(),
                    &dit_work, /*reuse_refined_text=*/step > 0);
      }
      const float delta = sched.sigmas[step] - sched.sigmas[step + 1];
      euler_velocity_step_f32(rows.f32(), vel.f32(), delta, Ni * kPatchDim,
                              rt.stream);
    }
    rt.sync();
    if (dit_rt1_ptr) dit_rt1_ptr->sync();
    denoise_ms_val = ms(t_den);
    sample_vram();

    auto t_vae = Clock::now();
    unpatchify_2x2_f32(rows.f32(), latent.f32(), kLatentChannels, lh, lw,
                       rt.stream);
    latent_denorm_f32(latent.f32(), mean_d.f32(), std_d.f32(), kLatentChannels,
                      lh * lw, rt.stream);
    vae_decode(rt, *vae, latent.f32(), lh, lw, rgb.data(), true);
    vae_ms_val = ms(t_vae);
    sample_vram();

    if (run < total_runs - 1) {
      std::fprintf(stderr,
                   "[warmup %d/%d] encode=%ldms denoise=%.1fms vae=%ldms\n",
                   run + 1, p.warmup_runs, encode_ms_val, ms_f(t_den) - vae_ms_val,
                   vae_ms_val);
    }
  }

  if (t) {
    t->encode_ms = encode_ms_val;
    t->denoise_ms = denoise_ms_val;
    t->vae_ms = vae_ms_val;
    t->peak_bytes = total_vram - min_free_vram;
    t->total_ms = ms(t0);
  }

  // ---- PNG in the H3 ImageNet convention ----------------------------------
  const RgbaImage img = imagenet_chw_to_rgba(rgb.data(), H, W);
  std::string png = encode_png(img);
  if (png_out) {
    *png_out = std::move(png);
  } else {
    std::ofstream out(p.out_path, std::ios::binary);
    out.write(png.data(), static_cast<std::streamsize>(png.size()));
    if (!out) throw std::runtime_error("cannot write " + p.out_path);
    std::printf("h3 image: %dx%d seed=%llu prec=%s -> %s\n", p.width, p.height,
                (unsigned long long)p.seed, use_fp8 ? "fp8" : "bf16",
                p.out_path.c_str());
  }
  return 0;
}

int run_h3(const H3Params& p, H3Timings* t) {
  return run_h3_png(p, nullptr, t);
}

struct H3ResidentEngine::Impl {
  std::string model_dir;
  int gpu = 0;
  int text_gpu = 0;
  int dit_gpu2 = -1;
  bool use_fp8 = false;
  bool dual_gpu = false;
  bool use_tp2 = false;
  std::unique_ptr<H3Tokenizer> tokenizer;
  H3Schedule sched;
  std::vector<float> vae_mean;
  std::vector<float> vae_std;
  std::unique_ptr<H3Runtime> rt;
  std::unique_ptr<H3Runtime> te_rt;
  std::unique_ptr<H3Runtime> dit_rt1_owned;
  H3Runtime* dit_rt1 = nullptr;
  std::unique_ptr<WeightStore> te_ws;
  std::unique_ptr<H3TextEncoder> te;
  std::unique_ptr<WeightStore> dit_ws;
  std::unique_ptr<WeightStore> dit_ws1;
  std::unique_ptr<H3DiT> dit;
  std::unique_ptr<H3DiTTp2> dit_tp2;
  std::unique_ptr<WeightStore> vae_ws;
  std::unique_ptr<H3Vae> vae;
  DeviceBuf mean_d;
  DeviceBuf std_d;
  DitWorkspace dit_work;
  DitWorkspaceTp2 dit_work_tp2;
};

H3ResidentEngine::H3ResidentEngine(const std::string& model_dir, int gpu,
                                   int text_gpu, bool fp8, int dit_gpu2)
    : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.gpu = gpu;
  m.text_gpu = text_gpu;
  m.use_fp8 = fp8;
  if (const char* env_fp8 = std::getenv("UMM_H3_FP8")) {
    if (std::strcmp(env_fp8, "1") == 0 || std::strcmp(env_fp8, "true") == 0)
      m.use_fp8 = true;
  }
  m.dual_gpu = (gpu != text_gpu);
  m.dit_gpu2 = resolve_dit_gpu2(gpu, text_gpu, dit_gpu2, m.use_fp8);
  m.use_tp2 = (m.dit_gpu2 >= 0);
  m.tokenizer = std::make_unique<H3Tokenizer>(model_dir + "/tokenizer");
  m.sched = build_h3_schedule();
  {
    std::ifstream cfg(model_dir + "/vae_diffusers/config.json");
    nlohmann::json j;
    cfg >> j;
    m.vae_mean = j.at("latents_mean").get<std::vector<float>>();
    m.vae_std = j.at("latents_std").get<std::vector<float>>();
  }
  if (m.dual_gpu) {
    m.te_rt = std::make_unique<H3Runtime>(text_gpu);
    m.te_ws = std::make_unique<WeightStore>(*m.te_rt, model_dir + "/text_encoder");
    m.te = load_text_encoder(*m.te_ws);
    m.te_rt->sync();
  }
  H3_CUDA_CHECK(cudaSetDevice(gpu));
  m.rt = std::make_unique<H3Runtime>(gpu);
  m.dit_ws = std::make_unique<WeightStore>(*m.rt, model_dir + "/transformer_diffusers");
  if (m.use_tp2) {
    if (m.dual_gpu && m.dit_gpu2 == text_gpu) {
      m.dit_rt1 = m.te_rt.get();
    } else {
      m.dit_rt1_owned = std::make_unique<H3Runtime>(m.dit_gpu2);
      m.dit_rt1 = m.dit_rt1_owned.get();
    }
    m.dit_ws1 = std::make_unique<WeightStore>(*m.dit_rt1,
                                              model_dir + "/transformer_diffusers");
    m.dit_tp2 = load_dit_tp2(*m.dit_ws, *m.dit_ws1, gpu, m.dit_gpu2, m.use_fp8);
    m.dit_rt1->sync();
  } else {
    m.dit = load_dit(*m.dit_ws, m.use_fp8);
  }
  H3_CUDA_CHECK(cudaSetDevice(gpu));
  m.vae_ws = std::make_unique<WeightStore>(*m.rt, model_dir + "/vae_diffusers");
  m.vae = load_vae(*m.vae_ws);
  m.mean_d = DeviceBuf({kLatentChannels}, DType::kF32);
  m.std_d = DeviceBuf({kLatentChannels}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(m.mean_d.data, m.vae_mean.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(m.std_d.data, m.vae_std.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  m.rt->sync();
}

H3ResidentEngine::~H3ResidentEngine() = default;

std::string H3ResidentEngine::generate_png(const std::string& prompt, int width,
                                           int height, uint64_t seed,
                                           H3Timings* t) {
  Impl& m = *impl_;
  if (!m.dual_gpu) {
    H3Params p;
    p.model_dir = m.model_dir;
    p.prompt = prompt;
    p.width = width;
    p.height = height;
    p.seed = seed;
    p.fp8 = m.use_fp8;
    p.gpu = m.gpu;
    p.text_gpu = m.text_gpu;
    p.dit_gpu2 = m.dit_gpu2;
    std::string png;
    run_h3_png(p, &png, t);
    return png;
  }

  const auto t0 = Clock::now();
  if (width % kCanvasMultiple || height % kCanvasMultiple)
    throw std::invalid_argument("width/height must be multiples of 32");

  const std::vector<int> ids = m.tokenizer->encode_prompt(prompt);
  const int Nt = static_cast<int>(ids.size());
  const PackedLayout layout = build_text2image_layout(Nt, height, width);
  const int lh = layout.latent_h, lw = layout.latent_w;
  const int Ni = layout.num_image_rows;
  const int S = layout.seq_len;

  std::vector<float> pos_f(S * 3);
  for (int i = 0; i < S * 3; ++i)
    pos_f[i] = static_cast<float>(layout.position_ids[i]);
  const RotaryTable dit_rot = build_dit_rotary(pos_f, S, 16, 10000.0f);

  const auto t_enc = Clock::now();
  H3_CUDA_CHECK(cudaSetDevice(m.text_gpu));
  DeviceBuf text_hidden_te({Nt, kTeHidden}, DType::kBF16);
  text_encode(*m.te_rt, *m.te, ids, text_hidden_te.bf16());
  m.te_rt->sync();
  const long encode_ms_val = ms(t_enc);

  H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  DeviceBuf text_hidden({Nt, kTeHidden}, DType::kBF16);
  int can_access = 0;
  cudaDeviceCanAccessPeer(&can_access, m.gpu, m.text_gpu);
  if (can_access) {
    cudaError_t pe = cudaDeviceEnablePeerAccess(m.text_gpu, 0);
    if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    H3_CUDA_CHECK(cudaMemcpyPeer(text_hidden.data, m.gpu, text_hidden_te.data,
                                 m.text_gpu,
                                 static_cast<size_t>(Nt) * kTeHidden * sizeof(Bf16)));
  } else {
    std::vector<uint16_t> host(static_cast<size_t>(Nt) * kTeHidden);
    H3_CUDA_CHECK(cudaSetDevice(m.text_gpu));
    H3_CUDA_CHECK(cudaMemcpy(host.data(), text_hidden_te.data, host.size() * 2,
                             cudaMemcpyDeviceToHost));
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, host.data(), host.size() * 2,
                             cudaMemcpyHostToDevice));
  }

  DeviceBuf tags({S}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(tags.data, layout.token_tags.data(), S * sizeof(int),
                           cudaMemcpyHostToDevice));
  DeviceBuf cos({S, 96}, DType::kF32), sin({S, 96}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos.data, dit_rot.cos.data(), dit_rot.cos.size() * 4,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin.data, dit_rot.sin.data(), dit_rot.sin.size() * 4,
                           cudaMemcpyHostToDevice));

  DeviceBuf latent({kLatentChannels, lh, lw}, DType::kF32);
  DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
  DeviceBuf vel({Ni, kPatchDim}, DType::kF32);
  DeviceBuf time_emb({1, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hidden({1, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({1, kDitTimeDim}, DType::kF32);
  if (m.use_tp2) {
    m.dit_work_tp2.ensure(m.gpu, m.dit_gpu2, Nt, Ni, m.use_fp8);
  } else {
    m.dit_work.ensure(m.gpu, Nt, Ni, m.use_fp8);
  }

  randn_f32_philox(latent.f32(), seed,
                   static_cast<size_t>(kLatentChannels) * lh * lw, m.rt->stream);
  patchify_2x2_f32(latent.f32(), rows.f32(), kLatentChannels, lh, lw,
                   m.rt->stream);
  m.rt->sync();

  const H3DiT& dit_ref = m.use_tp2 ? *m.dit_tp2->rank0 : *m.dit;
  const auto t_den = Clock::now();
  for (int step = 0; step < kNumPddHeads; ++step) {
    const float timestep = m.sched.timesteps[step];
    const std::vector<float> te_in =
        sinusoidal_time_embed(std::vector<float>{timestep}, kDitFreqDim);
    H3_CUDA_CHECK(cudaMemcpyAsync(time_emb.data, te_in.data(), kDitFreqDim * 4,
                                  cudaMemcpyHostToDevice, m.rt->stream));
    gemm_f32(*m.rt, time_emb.f32(), dit_ref.time_l1_w.f32(),
             dit_ref.time_l1_b.f32(), temb_hidden.f32(), 1, kDitTimeHidden,
             kDitFreqDim);
    silu_inplace_f32(temb_hidden.f32(), kDitTimeHidden, m.rt->stream);
    gemm_f32(*m.rt, temb_hidden.f32(), dit_ref.time_l2_w.f32(),
             dit_ref.time_l2_b.f32(), temb.f32(), 1, kDitTimeDim,
             kDitTimeHidden);
    if (m.use_tp2) {
      dit_forward_tp2(*m.rt, *m.dit_rt1, *m.dit_tp2, rows.f32(),
                      text_hidden.bf16(), Nt, Ni, temb.f32(), cos.f32(),
                      sin.f32(), static_cast<const int*>(tags.data), step,
                      vel.f32(), &m.dit_work_tp2,
                      /*reuse_refined_text=*/step > 0);
    } else {
      dit_forward(*m.rt, *m.dit, rows.f32(), text_hidden.bf16(), Nt, Ni,
                  temb.f32(), cos.f32(), sin.f32(),
                  static_cast<const int*>(tags.data), step, vel.f32(),
                  &m.dit_work, /*reuse_refined_text=*/step > 0);
    }
    const float delta = m.sched.sigmas[step] - m.sched.sigmas[step + 1];
    euler_velocity_step_f32(rows.f32(), vel.f32(), delta, Ni * kPatchDim,
                            m.rt->stream);
  }
  m.rt->sync();
  if (m.dit_rt1) m.dit_rt1->sync();
  const long denoise_ms_val = ms(t_den);

  const int H = lh * kVaeCompression, W = lw * kVaeCompression;
  std::vector<float> rgb(static_cast<size_t>(3) * H * W);
  const auto t_vae = Clock::now();
  unpatchify_2x2_f32(rows.f32(), latent.f32(), kLatentChannels, lh, lw,
                     m.rt->stream);
  latent_denorm_f32(latent.f32(), m.mean_d.f32(), m.std_d.f32(), kLatentChannels,
                    lh * lw, m.rt->stream);
  vae_decode(*m.rt, *m.vae, latent.f32(), lh, lw, rgb.data(), true);
  const long vae_ms_val = ms(t_vae);

  if (t) {
    t->encode_ms = encode_ms_val;
    t->denoise_ms = denoise_ms_val;
    t->vae_ms = vae_ms_val;
    t->total_ms = ms(t0);
  }
  return encode_png(imagenet_chw_to_rgba(rgb.data(), H, W));
}

}  // namespace umminfer::h3
