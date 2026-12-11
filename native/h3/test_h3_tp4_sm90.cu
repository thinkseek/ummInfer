// SPDX-License-Identifier: Apache-2.0
// P4-3 SM90 gate: MiniMax-H3-Image generalized NVLink TP=N (1/2/4).
//
// Standalone real-weight benchmark + parity + P3b .cubin hot-reload check.
// Drives the exact production pipeline (tokenizer -> Qwen3VL text encoder ->
// 6-step PDD denoise -> VAE -> PNG) but swaps the DiT backend:
//   tp1  : single-GPU H3DiT (dit_forward)
//   tp2  : proven H3DiTTp2 / dit_forward_tp2 (legacy dit_gpu2 path)
//   tp2n : generalized DitTp world=2
//   tp4  : generalized DitTp world=4
//
// Build (inside umminfer-hopper-dev, repo root copied to /tmp/p4-h3-tp4/src):
//   nvcc -std=c++20 -O3 -gencode arch=compute_90a,code=sm_90a \
//     -Iinclude -Inative -Inative/h3 -I/opt/umm-deps/include \
//     native/h3/test_h3_tp4_sm90.cu \
//     native/h3/device.cu native/h3/kernels.cu native/h3/weights.cu \
//     native/h3/dit.cu native/h3/text_encoder.cu native/h3/vae.cu \
//     native/common/safetensors_shard.cpp \
//     native/h3/scheduler.cpp native/h3/layout.cpp native/h3/embeddings.cpp \
//     native/h3/png.cpp native/h3/tokenizer.cpp \
//     native/common/qwen_bpe_tokenizer.cpp \
//     -o /tmp/p4-h3-tp4/test_h3_tp4_sm90 \
//     -lcublas -lcublasLt -lcurand -lz -ldl -lpthread
//
// Run with CUDA_VISIBLE_DEVICES masking the physical GPUs (binary sees logical
// 0..N-1). The driver passes --gpus as logical ordinals.

#include "dit.hpp"
#include "h3_hotload.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "png.hpp"
#include "scheduler.hpp"
#include "embeddings.hpp"
#include "text_encoder.hpp"
#include "tokenizer.hpp"
#include "vae.hpp"
#include "weights.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace umminfer::h3 {
namespace {

using Clock = std::chrono::steady_clock;

struct Args {
  std::string model = "/data01/models/MiniMax-H3-Image";
  std::string mode = "tp4";  // tp1 | tp2 | tp2n | tp4
  bool fp8 = true;
  std::vector<int> gpus = {0, 1, 2, 3};
  int text_gpu = -1;
  int width = 1024, height = 1024;
  uint64_t seed = 42;
  std::string prompt =
      "A cinematic photograph of a red fox standing on fresh snow in a pine "
      "forest at golden hour";
  int warmup = 3;
  int iters = 6;
  std::string out_png;
  std::string dump_rgba;
  std::string ref_rgba;
  std::string dump_rows;
  std::string ref_rows;
  std::string dump_vel0;
  std::string ref_vel0;
  std::string cubin;
  bool reload_check = false;
  bool fp32_reduce = false;
  bool require_gate = false;  // nonzero exit unless parity (+latency) gates pass
  double max_dit_ms = -1.0;
  double max_total_ms = -1.0;
  std::string json_out;
};

std::vector<int> parse_gpus(const std::string& s) {
  std::vector<int> out;
  std::string cur;
  for (char c : s) {
    if (c == ',') {
      if (!cur.empty()) out.push_back(std::stoi(cur));
      cur.clear();
    } else if (c != ' ') {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) out.push_back(std::stoi(cur));
  return out;
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--model") a.model = next();
    else if (k == "--mode") a.mode = next();
    else if (k == "--prec") a.fp8 = (next() == "fp8");
    else if (k == "--gpus") a.gpus = parse_gpus(next());
    else if (k == "--text-gpu") a.text_gpu = std::stoi(next());
    else if (k == "--width") a.width = std::stoi(next());
    else if (k == "--height") a.height = std::stoi(next());
    else if (k == "--seed") a.seed = std::stoull(next());
    else if (k == "--prompt") a.prompt = next();
    else if (k == "--warmup") a.warmup = std::stoi(next());
    else if (k == "--iters") a.iters = std::stoi(next());
    else if (k == "--out-png") a.out_png = next();
    else if (k == "--dump-rgba") a.dump_rgba = next();
    else if (k == "--ref-rgba") a.ref_rgba = next();
    else if (k == "--dump-rows") a.dump_rows = next();
    else if (k == "--ref-rows") a.ref_rows = next();
    else if (k == "--dump-vel0") a.dump_vel0 = next();
    else if (k == "--ref-vel0") a.ref_vel0 = next();
    else if (k == "--cubin") a.cubin = next();
    else if (k == "--reload-check") a.reload_check = true;
    else if (k == "--fp32-reduce") a.fp32_reduce = true;
    else if (k == "--require-gate") a.require_gate = true;
    else if (k == "--max-dit-ms") a.max_dit_ms = std::stod(next());
    else if (k == "--max-total-ms") a.max_total_ms = std::stod(next());
    else if (k == "--json-out") a.json_out = next();
    else throw std::runtime_error("unknown arg " + k);
  }
  if (a.text_gpu < 0) a.text_gpu = a.gpus.front();
  return a;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::streamsize n = in.tellg();
  in.seekg(0);
  std::string b(static_cast<size_t>(n), '\0');
  if (n > 0 && !in.read(b.data(), n))
    throw std::runtime_error("cannot read " + path);
  return b;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(static_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

// PSNR over signed float tensor; peak = max(|ref|) (standard for outputs
// without a fixed [0,1] range).
double psnr_f32_peakmax(const std::vector<float>& a,
                        const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double se = 0, peak = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = double(a[i]) - b[i];
    se += d * d;
    peak = std::max(peak, std::fabs(double(b[i])));  // peak over reference
  }
  double mse = se / double(a.size());
  if (mse <= 1e-14) return 99.0;
  return 10.0 * std::log10((peak * peak) / mse);
}

// PSNR over RGB bytes (peak 255), matching the image gate.
double psnr_rgba(const std::vector<uint8_t>& a,
                 const std::vector<uint8_t>& b) {
  const size_t px = a.size();
  if (px != b.size() || px == 0) return -1.0;
  double se = 0;
  size_t n = 0;
  for (size_t i = 0; i < px; i += 4) {
    for (int c = 0; c < 3; ++c) {
      double d = double(a[i + c]) - double(b[i + c]);
      se += d * d;
      ++n;
    }
  }
  double mse = se / static_cast<double>(n);
  if (mse <= 1e-12) return 99.0;
  return 10.0 * std::log10(255.0 * 255.0 / mse);
}

struct Metrics {
  double denoise_min = 0, denoise_med = 0;
  double vae_min = 0, vae_med = 0;
  double total_min = 0, total_med = 0;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int run(const Args& args) {
  const int W = args.width, H = args.height;
  if (W % kCanvasMultiple || H % kCanvasMultiple)
    throw std::invalid_argument("w/h must be multiples of 32");
  const int world = (args.mode == "tp1") ? 1
                    : (args.mode == "tp2" || args.mode == "tp2n") ? 2
                                                                   : 4;
  if (static_cast<int>(args.gpus.size()) < world)
    throw std::runtime_error("need " + std::to_string(world) + " gpus");
  std::vector<int> gpus(args.gpus.begin(), args.gpus.begin() + world);

  std::printf("[P4-3] mode=%s world=%d gpus=", args.mode.c_str(), world);
  for (int g : gpus) std::printf("%d,", g);
  std::printf(" model=%s %dx%d seed=%llu\n", args.model.c_str(), W, H,
              (unsigned long long)args.seed);

  // ---- layout / schedule / rotary ------------------------------------------
  H3Tokenizer tokenizer(args.model + "/tokenizer");
  const std::vector<int> ids = tokenizer.encode_prompt(args.prompt);
  const int Nt = static_cast<int>(ids.size());
  const PackedLayout layout = build_text2image_layout(Nt, H, W);
  const int lh = layout.latent_h, lw = layout.latent_w;
  const int Ni = layout.num_image_rows;
  const int S = layout.seq_len;
  std::vector<float> pos_f(S * 3);
  for (int i = 0; i < S * 3; ++i) pos_f[i] = layout.position_ids[i];
  const RotaryTable rot = build_dit_rotary(pos_f, S, 16, 10000.0f);
  const H3Schedule sched = build_h3_schedule();

  std::vector<float> vae_mean(kLatentChannels), vae_std(kLatentChannels);
  {
    std::ifstream cfg(args.model + "/vae_diffusers/config.json");
    nlohmann::json j;
    cfg >> j;
    vae_mean = j.at("latents_mean").get<std::vector<float>>();
    vae_std = j.at("latents_std").get<std::vector<float>>();
  }

  // ---- text encode on the text GPU, then free the ~50 GB tower -------------
  std::vector<uint16_t> text_host(static_cast<size_t>(Nt) * kTeHidden);
  {
    H3Runtime text_rt(args.text_gpu);
    WeightStore te_ws(text_rt, args.model + "/text_encoder");
    auto te = load_text_encoder(te_ws);
    DeviceBuf text_hidden({Nt, kTeHidden}, DType::kBF16);
    text_encode(text_rt, *te, ids, text_hidden.bf16());
    text_rt.sync();
    H3_CUDA_CHECK(cudaMemcpy(text_host.data(), text_hidden.data,
                            text_host.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost));
  }  // text encoder + runtime released here

  // ---- DiT runtimes / weights / model --------------------------------------
  std::vector<std::unique_ptr<H3Runtime>> rts;
  for (int g : gpus) rts.push_back(std::make_unique<H3Runtime>(g));
  H3Runtime& rt0 = *rts[0];

  std::unique_ptr<H3DiT> dit;
  std::unique_ptr<H3DiTTp2> dit_tp2;
  std::unique_ptr<DitTp> dit_tp;
  std::vector<std::unique_ptr<WeightStore>> dit_wss;
  for (int r = 0; r < world; ++r)
    dit_wss.push_back(std::make_unique<WeightStore>(*rts[r],
                                                    args.model +
                                                        "/transformer_diffusers"));

  DitWorkspace dit_ws;
  DitWorkspaceTp2 dit_ws_tp2;
  DitWorkspaceTp dit_ws_tp;
  dit_ws_tp.fp32_reduce = args.fp32_reduce;

  if (args.mode == "tp1") {
    dit = load_dit(*dit_wss[0], args.fp8);
  } else if (args.mode == "tp2") {
    dit_tp2 = load_dit_tp2(*dit_wss[0], *dit_wss[1], gpus[0], gpus[1], true);
  } else {
    std::vector<WeightStore*> ws_ptrs;
    for (int r = 0; r < world; ++r) ws_ptrs.push_back(dit_wss[r].get());
    dit_tp = load_dit_tp(ws_ptrs, gpus, true);
  }

  // ---- VAE on rank 0 -------------------------------------------------------
  WeightStore vae_ws(rt0, args.model + "/vae_diffusers");
  auto vae = load_vae(vae_ws);
  DeviceBuf mean_d({kLatentChannels}, DType::kF32);
  DeviceBuf std_d({kLatentChannels}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(mean_d.data, vae_mean.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(std_d.data, vae_std.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));

  // ---- layout tables + pipeline buffers on rank 0 --------------------------
  DeviceBuf tags_d({S}, DType::kI32);
  DeviceBuf cos_d({S, 96}, DType::kF32);
  DeviceBuf sin_d({S, 96}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(tags_d.data, layout.token_tags.data(),
                           S * sizeof(int), cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(cos_d.data, rot.cos.data(),
                           rot.cos.size() * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin_d.data, rot.sin.data(),
                           rot.sin.size() * 4, cudaMemcpyHostToDevice));

  DeviceBuf text_hidden({Nt, kTeHidden}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, text_host.data(),
                           text_host.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice));

  DeviceBuf latent({kLatentChannels, lh, lw}, DType::kF32);
  DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
  DeviceBuf vel({Ni, kPatchDim}, DType::kF32);
  DeviceBuf time_emb({1, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hidden({1, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({1, kDitTimeDim}, DType::kF32);

  const H3DiT& ref0 = args.mode == "tp1"
                          ? *dit
                          : (args.mode == "tp2" ? *dit_tp2->rank0
                                                : *dit_tp->ranks[0]);

  auto sync_all = [&] {
    for (auto& rt : rts) rt->sync();
  };

  // One full denoise + optional VAE. Leaves `rows` at the final denoised state.
  bool vel0_dumped = false;  // diagnostic vel0 captured once, never in timed loop
  auto run_generation = [&](bool do_vae, std::vector<float>* rgb_out,
                            double* den_ms, double* vae_ms, double* total_ms) {
    randn_f32_philox(latent.f32(), args.seed,
                     static_cast<size_t>(kLatentChannels) * lh * lw,
                     rt0.stream);
    patchify_2x2_f32(latent.f32(), rows.f32(), kLatentChannels, lh, lw,
                     rt0.stream);
    rt0.sync();

    const auto t_den0 = Clock::now();
    for (int step = 0; step < kNumPddHeads; ++step) {
      const float timestep = sched.timesteps[step];
      const std::vector<float> te_in =
          sinusoidal_time_embed(std::vector<float>{timestep}, kDitFreqDim);
      H3_CUDA_CHECK(cudaMemcpyAsync(time_emb.data, te_in.data(),
                                   kDitFreqDim * 4,
                                   cudaMemcpyHostToDevice, rt0.stream));
      gemm_f32(rt0, time_emb.f32(), ref0.time_l1_w.f32(),
               ref0.time_l1_b.f32(), temb_hidden.f32(), 1, kDitTimeHidden,
               kDitFreqDim);
      silu_inplace_f32(temb_hidden.f32(), kDitTimeHidden, rt0.stream);
      gemm_f32(rt0, temb_hidden.f32(), ref0.time_l2_w.f32(),
               ref0.time_l2_b.f32(), temb.f32(), 1, kDitTimeDim,
               kDitTimeHidden);

      if (args.mode == "tp1") {
        dit_forward(rt0, *dit, rows.f32(), text_hidden.bf16(), Nt, Ni,
                    temb.f32(), cos_d.f32(), sin_d.f32(), tags_d.i32(), step,
                    vel.f32(), &dit_ws, /*reuse_refined_text=*/step > 0);
      } else if (args.mode == "tp2") {
        dit_forward_tp2(rt0, *rts[1], *dit_tp2, rows.f32(),
                        text_hidden.bf16(), Nt, Ni, temb.f32(), cos_d.f32(),
                        sin_d.f32(), tags_d.i32(), step, vel.f32(),
                        &dit_ws_tp2, step > 0);
      } else {
        std::vector<H3Runtime*> rp;
        for (auto& rt : rts) rp.push_back(rt.get());
        dit_forward_tp(rp, *dit_tp, rows.f32(), text_hidden.bf16(), Nt, Ni,
                       temb.f32(), cos_d.f32(), sin_d.f32(), tags_d.i32(),
                       step, vel.f32(), &dit_ws_tp, step > 0);
      }
      if (!args.dump_vel0.empty() && step == 0 && !vel0_dumped) {
        std::vector<float> v0(static_cast<size_t>(Ni) * kPatchDim);
        H3_CUDA_CHECK(cudaMemcpy(v0.data(), vel.data, v0.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        write_file(args.dump_vel0, v0.data(), v0.size() * sizeof(float));
        vel0_dumped = true;
      }
      const float delta = sched.sigmas[step] - sched.sigmas[step + 1];
      euler_velocity_step_f32(rows.f32(), vel.f32(), delta, Ni * kPatchDim,
                              rt0.stream);
    }
    sync_all();
    const auto t_den1 = Clock::now();
    if (den_ms)
      *den_ms = std::chrono::duration<double, std::milli>(t_den1 - t_den0)
                    .count();

    double vms = 0;
    if (do_vae) {
      const auto t_v0 = Clock::now();
      unpatchify_2x2_f32(rows.f32(), latent.f32(), kLatentChannels, lh, lw,
                         rt0.stream);
      latent_denorm_f32(latent.f32(), mean_d.f32(), std_d.f32(),
                        kLatentChannels, lh * lw, rt0.stream);
      std::vector<float> rgb(static_cast<size_t>(3) * H * W);
      vae_decode(rt0, *vae, latent.f32(), lh, lw, rgb.data(), true);
      rt0.sync();
      vms = std::chrono::duration<double, std::milli>(Clock::now() - t_v0)
                .count();
      if (rgb_out) *rgb_out = std::move(rgb);
    }
    if (vae_ms) *vae_ms = vms;
    if (total_ms)
      *total_ms = std::chrono::duration<double, std::milli>(
                      Clock::now() - t_den0)
                      .count();
  };

  // ---- warmup (populates cuBLAS heuristics + captures graphs) --------------
  for (int i = 0; i < args.warmup; ++i) {
    std::vector<float> tmp;
    run_generation(/*do_vae=*/(i == args.warmup - 1), &tmp, nullptr, nullptr,
                   nullptr);
  }

  // ---- timed iterations -----------------------------------------------------
  std::vector<double> dns, vss, tts;
  std::vector<float> rgb_final;
  for (int it = 0; it < args.iters; ++it) {
    double dn = 0, vm = 0, tt = 0;
    std::vector<float> rgb;
    run_generation(/*do_vae=*/true, &rgb, &dn, &vm, &tt);
    dns.push_back(dn);
    vss.push_back(vm);
    tts.push_back(tt);
    rgb_final = std::move(rgb);
  }
  Metrics mt;
  mt.denoise_min = *std::min_element(dns.begin(), dns.end());
  mt.denoise_med = median(dns);
  mt.vae_min = *std::min_element(vss.begin(), vss.end());
  mt.vae_med = median(vss);
  mt.total_min = *std::min_element(tts.begin(), tts.end());
  mt.total_med = median(tts);

  // ---- outputs / parity -----------------------------------------------------
  const RgbaImage img = imagenet_chw_to_rgba(rgb_final.data(), H, W);
  std::string png = encode_png(img);
  if (!args.out_png.empty()) write_file(args.out_png, png.data(), png.size());
  if (!args.dump_rgba.empty())
    write_file(args.dump_rgba, img.rgba.data(), img.rgba.size());

  // rows host dump / cosine
  std::vector<float> rows_host(static_cast<size_t>(Ni) * kPatchDim);
  H3_CUDA_CHECK(cudaMemcpy(rows_host.data(), rows.data,
                           rows_host.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
  if (!args.dump_rows.empty())
    write_file(args.dump_rows, rows_host.data(),
               rows_host.size() * sizeof(float));

  double cos_rows = -1.0;
  if (!args.ref_rows.empty()) {
    std::string rb = read_file(args.ref_rows);
    std::vector<float> ref(
        reinterpret_cast<const float*>(rb.data()),
        reinterpret_cast<const float*>(rb.data() + rb.size()));
    cos_rows = cosine_f32(rows_host, ref);
  }
  double psnr = -1.0;
  if (!args.ref_rgba.empty()) {
    std::string rb = read_file(args.ref_rgba);
    std::vector<uint8_t> ref(rb.data(), rb.data() + rb.size());
    psnr = psnr_rgba(img.rgba, ref);
  }

  // DiT step-0 velocity parity (the stable TP fidelity metric used by the
  // repo parity convention; the 6-step distilled sampler amplifies tiny
  // trajectory differences into large end-image texture divergence).
  double vel_cos = -1.0, vel_psnr = -1.0;
  bool vel_compared = false;
  if (!args.ref_vel0.empty() && !args.dump_vel0.empty()) {
    if (args.ref_vel0 == args.dump_vel0)
      throw std::runtime_error(
          "--ref-vel0 and --dump-vel0 must be distinct files (self-compare is vacuous)");
    std::string gb = read_file(args.dump_vel0);
    std::string rb = read_file(args.ref_vel0);
    std::vector<float> got(
        reinterpret_cast<const float*>(gb.data()),
        reinterpret_cast<const float*>(gb.data() + gb.size()));
    std::vector<float> ref(
        reinterpret_cast<const float*>(rb.data()),
        reinterpret_cast<const float*>(rb.data() + rb.size()));
    if (got.size() == ref.size() && !got.empty()) {
      vel_cos = cosine_f32(got, ref);
      vel_psnr = psnr_f32_peakmax(got, ref);
      vel_compared = true;
    }
  }

  std::printf("[P4-3] RESULT mode=%s denoise_min=%.2f denoise_med=%.2f "
              "vae_min=%.2f total_min=%.2f total_med=%.2f cos_rows=%.6f "
              "psnr_rgb=%.2f vel0_cos=%.6f vel0_psnr=%.2f png_bytes=%zu\n",
              args.mode.c_str(), mt.denoise_min, mt.denoise_med, mt.vae_min,
              mt.total_min, mt.total_med, cos_rows, psnr, vel_cos, vel_psnr,
              png.size());

  // DiT parity gate verdict (only meaningful when a vel0 reference is given).
  bool parity_ok = false;
  if (vel_compared) {
    parity_ok = (vel_cos >= 0.998) && (vel_psnr >= 33.0);
    std::printf("[P4-3] GATE_PARITY cos>=0.998 && psnr>=33: %s "
                "(cos=%.6f psnr=%.2f)\n",
                parity_ok ? "PASS" : "FAIL", vel_cos, vel_psnr);
  }

  // ---- P3b .cubin hot-reload on TP4 ----------------------------------------
  std::string hot_status = "skipped";
  if (args.reload_check && world == 4) {
    if (args.cubin.empty()) throw std::runtime_error("--cubin required");
    const std::string cubin_bytes = read_file(args.cubin);
    const std::string sha = cubin_sha256_hex(cubin_bytes);
    const auto required = required_hot_dit_symbols();

    // Pre-reload step-0 velocity (written during timed runs) for a stable
    // same-config parity check that is not amplified by the 6-step sampler.
    std::vector<float> pre_vel0;
    if (!args.dump_vel0.empty()) {
      try {
        std::string pb = read_file(args.dump_vel0);
        pre_vel0.assign(reinterpret_cast<const float*>(pb.data()),
                       reinterpret_cast<const float*>(pb.data() + pb.size()));
      } catch (...) {
        pre_vel0.clear();
      }
    }

    // Load one module per device context and bind per-device tables.
    std::vector<std::unique_ptr<HotCubinModule>> mods(world);
    std::vector<HotDitTable> tables(world);
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(gpus[r]));
      std::string err;
      mods[r] = std::make_unique<HotCubinModule>();
      if (!mods[r]->load_from_file(args.cubin, required, sha, err))
        throw std::runtime_error("cubin load rank " + std::to_string(r) +
                                  " failed: " + err);
      tables[r] = bind_hot_dit_table(*mods[r]);
      set_hot_dit_table_for_device(gpus[r], &tables[r]);
    }

    // Drain, invalidate + count, bump generation, recapture on next forward.
    sync_all();
    const uint64_t inv_before = dit_ws_tp.graph_stats.guard_invalidations;
    const uint64_t cap_before = dit_ws_tp.graph_stats.captures;
    dit_ws_tp.reset_graphs(/*count_invalidation=*/true,
                           /*keep_warmed=*/true);
    const uint64_t gen = 2;
    // Run one generation under the new logic generation -> recapture.
    std::vector<float> rgb_hot;
    // Temporarily run with gen=2 by calling the body through a small wrapper:
    // dit_forward_tp reads logic_gen parameter; pass 2 below via a dedicated
    // step loop reusing run_generation is not parameterized, so do a direct
    // single full denoise here.
    randn_f32_philox(latent.f32(), args.seed,
                     static_cast<size_t>(kLatentChannels) * lh * lw,
                     rt0.stream);
    patchify_2x2_f32(latent.f32(), rows.f32(), kLatentChannels, lh, lw,
                     rt0.stream);
    rt0.sync();
    std::vector<float> hot_vel0(static_cast<size_t>(Ni) * kPatchDim);
    for (int step = 0; step < kNumPddHeads; ++step) {
      const float timestep = sched.timesteps[step];
      std::vector<float> te_in =
          sinusoidal_time_embed(std::vector<float>{timestep}, kDitFreqDim);
      H3_CUDA_CHECK(cudaMemcpyAsync(time_emb.data, te_in.data(),
                                   kDitFreqDim * 4,
                                   cudaMemcpyHostToDevice, rt0.stream));
      gemm_f32(rt0, time_emb.f32(), ref0.time_l1_w.f32(),
               ref0.time_l1_b.f32(), temb_hidden.f32(), 1, kDitTimeHidden,
               kDitFreqDim);
      silu_inplace_f32(temb_hidden.f32(), kDitTimeHidden, rt0.stream);
      gemm_f32(rt0, temb_hidden.f32(), ref0.time_l2_w.f32(),
               ref0.time_l2_b.f32(), temb.f32(), 1, kDitTimeDim,
               kDitTimeHidden);
      std::vector<H3Runtime*> rp;
      for (auto& rt : rts) rp.push_back(rt.get());
      dit_forward_tp(rp, *dit_tp, rows.f32(), text_hidden.bf16(), Nt, Ni,
                     temb.f32(), cos_d.f32(), sin_d.f32(), tags_d.i32(), step,
                     vel.f32(), &dit_ws_tp, step > 0, gen, /*epoch=*/1);
      if (step == 0) {
        H3_CUDA_CHECK(cudaMemcpy(hot_vel0.data(), vel.data,
                                hot_vel0.size() * sizeof(float),
                                cudaMemcpyDeviceToHost));
      }
      const float delta = sched.sigmas[step] - sched.sigmas[step + 1];
      euler_velocity_step_f32(rows.f32(), vel.f32(), delta, Ni * kPatchDim,
                              rt0.stream);
    }
    sync_all();
    H3_CUDA_CHECK(cudaMemcpy(rows_host.data(), rows.data,
                             rows_host.size() * sizeof(float),
                             cudaMemcpyDeviceToHost));
    double cos_hot = 1.0;
    bool have_hot_parity = false;
    if (!pre_vel0.empty() && pre_vel0.size() == hot_vel0.size()) {
      cos_hot = cosine_f32(hot_vel0, pre_vel0);
      have_hot_parity = true;
    }
    const uint64_t inv_after = dit_ws_tp.graph_stats.guard_invalidations;
    const uint64_t cap_after = dit_ws_tp.graph_stats.captures;
    const bool hot_ok = (inv_after > inv_before) && (cap_after > cap_before) &&
                        (!have_hot_parity || cos_hot >= 0.999);
    std::printf("[P4-3] HOTRELOAD committed=true sha=%s invalidations=%llu->"
                "%llu captures=%llu->%llu vel0_cos_prepost=%.6f parity=%s "
                "PASS=%s\n",
                sha.c_str(), (unsigned long long)inv_before,
                (unsigned long long)inv_after,
                (unsigned long long)cap_before,
                (unsigned long long)cap_after, cos_hot,
                have_hot_parity ? "yes" : "n/a", hot_ok ? "YES" : "NO");
    hot_status = hot_ok ? "PASS" : "FAIL";
    clear_hot_dit_tables();
    if (!hot_ok) return 2;
  }

  bool latency_ok = true;
  if (args.max_dit_ms >= 0.0)
    latency_ok = latency_ok && (mt.denoise_med <= args.max_dit_ms);
  if (args.max_total_ms >= 0.0)
    latency_ok = latency_ok && (mt.total_med <= args.max_total_ms);

  bool gate_ok = true;
  if (args.require_gate) {
    if (!vel_compared) {
      gate_ok = false;  // --require-gate needs both --ref-vel0 and --dump-vel0
      std::printf("[P4-3] GATE_FINAL FAIL: no vel0 comparison "
                  "(ref/dump both required)\n");
    } else {
      gate_ok = parity_ok && latency_ok;
      std::printf("[P4-3] GATE_FINAL %s (parity=%s latency=%s "
                  "dit_med=%.2f<=%.1f total_med=%.2f<=%.1f)\n",
                  gate_ok ? "PASS" : "FAIL", parity_ok ? "ok" : "bad",
                  latency_ok ? "ok" : "bad", mt.denoise_med,
                  args.max_dit_ms < 0 ? 1e9 : args.max_dit_ms, mt.total_med,
                  args.max_total_ms < 0 ? 1e9 : args.max_total_ms);
    }
  }

  if (!args.json_out.empty()) {
    nlohmann::json j;
    j["mode"] = args.mode;
    j["world"] = world;
    j["gpus"] = gpus;
    j["width"] = W;
    j["height"] = H;
    j["seed"] = args.seed;
    j["denoise_min_ms"] = mt.denoise_min;
    j["denoise_med_ms"] = mt.denoise_med;
    j["vae_min_ms"] = mt.vae_min;
    j["total_min_ms"] = mt.total_min;
    j["total_med_ms"] = mt.total_med;
    j["cos_rows"] = cos_rows;
    j["psnr_rgb"] = psnr;
    j["vel0_cos"] = vel_cos;
    j["vel0_psnr_db"] = vel_psnr;
    j["gate_parity"] = parity_ok;
    j["gate_latency"] = latency_ok;
    j["gate_pass"] = args.require_gate ? gate_ok : true;
    j["hot_reload"] = hot_status;
    j["png_bytes"] = png.size();
    std::string js = j.dump();
    write_file(args.json_out, js.data(), js.size());
  }
  return (args.require_gate && !gate_ok) ? 3 : 0;
}

}  // namespace umminfer::h3

int main(int argc, char** argv) {
  try {
    umminfer::h3::Args args = umminfer::h3::parse_args(argc, argv);
    return umminfer::h3::run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[P4-3] FATAL: %s\n", e.what());
    return 1;
  }
}
