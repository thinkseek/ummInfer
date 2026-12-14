// SPDX-License-Identifier: Apache-2.0
// W122-2 SM90 gate: MiniMax-H3-Image reference-image EDIT parity.
//
// Two real-weight numerical gates against Diffusers goldens produced by
// /tmp/w122-2/gold_edit.py (exact modular-pipeline math):
//   1. VAE encoder moments vs AutoencoderKLMiniMaxH3Image.encode (FP32).
//   2. Edit DiT step-0 velocity (BF16) vs MiniMaxH3ImageTransformer2DModel
//      edit forward with [text | reference | target] packing + dual timestep.
//
// Build (inside umminfer-hopper-dev; e2e/hotedit link engine.cu too):
//   nvcc -std=c++20 -O3 -gencode arch=compute_90a,code=sm_90a \
//     -Iinclude -Inative -Inative/h3 -I/opt/umm-deps/include \
//     native/h3/test_h3_image_edit_sm90.cu \
//     native/h3/engine.cu native/h3/device.cu native/h3/kernels.cu \
//     native/h3/weights.cu native/h3/dit.cu native/h3/text_encoder.cu \
//     native/h3/vae.cu native/common/safetensors_shard.cpp \
//     native/h3/scheduler.cpp native/h3/layout.cpp native/h3/embeddings.cpp \
//     native/h3/png.cpp native/h3/tokenizer.cpp \
//     native/common/qwen_bpe_tokenizer.cpp \
//     -o /tmp/w122-2/test_h3_image_edit_e2e \
//     -lcublas -lcublasLt -lcurand -lz -ldl -lpthread
//
// Modes: vae | dit (BF16 strict parity) | dit_tp --tp-gpus 0,1 (FP8 sanity)
//        | vision | e2e [--tp-gpus 0,1] [--edit-exact] | hotedit --cubin <path>
//
// Run: CUDA_VISIBLE_DEVICES=3,4,5 ./test_h3_image_edit_e2e \
//        --mode e2e --model /data01/models/MiniMax-H3-Image \
//        --golden /tmp/w122-2/golden --image /tmp/w122-2/input.png \
//        --gpu 0 --text-gpu 2 [--tp-gpus 0,1]
#include "dit.hpp"
#include "embeddings.hpp"
#include "engine.hpp"
#include "h3_hotload.hpp"
#include "kernels.hpp"
#include "layout.hpp"
#include "npy.hpp"
#include "text_encoder.hpp"
#include "vae.hpp"
#include "weights.hpp"

#include "common/stb_image.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace umminfer::h3;

namespace {

struct Metrics {
  double cos = 0.0;
  double max_abs = 0.0;
  double psnr_peakmax = 0.0;
  double psnr_peak1 = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
  double dot = 0, na = 0, nb = 0, mse = 0, max_abs = 0, peak = 1.0;
  for (size_t i = 0; i < n; ++i) {
    double a = got[i], b = ref[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    double d = a - b;
    mse += d * d;
    if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    peak = std::max(peak, std::fabs(b));
  }
  mse /= static_cast<double>(n);
  Metrics m;
  m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
  m.max_abs = max_abs;
  m.psnr_peakmax = (mse > 0) ? 10.0 * std::log10(peak * peak / mse) : 999.0;
  m.psnr_peak1 = (mse > 0) ? 10.0 * std::log10(1.0 / mse) : 999.0;
  return m;
}

std::string arg_value(int argc, char** argv, const std::string& key,
                      const std::string& def) {
  for (int i = 1; i < argc - 1; ++i)
    if (key == argv[i]) return argv[i + 1];
  return def;
}

bool has_flag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i < argc; ++i)
    if (key == argv[i]) return true;
  return false;
}

int run_vae(const std::string& model, const std::string& golden, int gpu) {
  H3Runtime rt(gpu);
  const NpyArray px = read_npy(golden + "/ref_pixels.npy");
  const NpyArray mom_ref = read_npy(golden + "/vae_moments.npy");
  const int H = static_cast<int>(px.shape[2]);
  const int W = static_cast<int>(px.shape[3]);
  const int lh = H / 16, lw = W / 16;
  if (px.numel() != 3ULL * H * W) throw std::runtime_error("bad pixels");

  WeightStore ws(rt, model + "/vae_diffusers");
  auto enc = load_vae_encoder(ws);

  DeviceBuf px_d({3, H, W}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(px_d.data, px.f32(), px.numel() * 4,
                           cudaMemcpyHostToDevice));
  DeviceBuf mom_d({48, lh, lw}, DType::kF32);
  vae_encode(rt, *enc, px_d.f32(), H, W, mom_d.f32());

  std::vector<float> got(mom_d.numel);
  H3_CUDA_CHECK(cudaMemcpy(got.data(), mom_d.data, got.size() * 4,
                           cudaMemcpyDeviceToHost));
  const Metrics m = compare_f32(got.data(), mom_ref.f32(), got.size());
  std::printf("[vae-enc] moments %dx%d cos=%.6f max_abs=%.5f "
              "PSNR(peakmax)=%.2f dB PSNR(peak1)=%.2f dB\n",
              lh, lw, m.cos, m.max_abs, m.psnr_peakmax, m.psnr_peak1);

  // Mean channels only (first 24), which feed the posterior normalization.
  const size_t mean_n = 24ULL * lh * lw;
  const NpyArray mean_ref = read_npy(golden + "/vae_mean.npy");
  const Metrics mm = compare_f32(got.data(), mean_ref.f32(), mean_n);
  std::printf("[vae-enc] mean24   cos=%.6f max_abs=%.5f PSNR=%.2f dB\n",
              mm.cos, mm.max_abs, mm.psnr_peakmax);

  bool ok = m.cos >= 0.9999 && m.psnr_peakmax >= 55.0;
  std::printf("[vae-enc] gate %s (cos>=0.9999, PSNR>=55)\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int run_dit(const std::string& model, const std::string& golden, int gpu,
            bool use_fp8 = false) {
  H3Runtime rt(gpu);
  const NpyArray txt = read_npy(golden + "/edit_text_hidden50.npy");
  const NpyArray rows_in = read_npy(golden + "/edit_image_rows_in.npy");
  const NpyArray vel_ref = read_npy(golden + "/edit_step0_vel.npy");
  const NpyArray text_tags_n = read_npy(golden + "/edit_text_tags.npy");
  const NpyArray pos_n = read_npy(golden + "/edit_position_ids.npy");
  const NpyArray tags_n = read_npy(golden + "/edit_token_tags.npy");
  const NpyArray uniq_n = read_npy(golden + "/edit_unique_t.npy");

  const int Nt = static_cast<int>(txt.shape[1]);
  const int Ni = static_cast<int>(rows_in.shape[0]);
  const int Nr = 1024;  // one 1024x1024 reference -> 32x32 patches
  const int Ntgt = Ni - Nr;
  const int lh = 64, lw = 64;

  // Build the layout with the production host builder and cross-check against
  // the Diffusers numpy grid.
  std::vector<int> text_tags(text_tags_n.i64(),
                             text_tags_n.i64() + text_tags_n.numel());
  EditLayout L = build_edit_layout(text_tags, {{lh, lw}}, lh, lw);
  if (L.seq_len != static_cast<int>(tags_n.numel()))
    throw std::runtime_error("edit layout seq mismatch");
  double pos_max_diff = 0.0;
  const double* pos_ref = reinterpret_cast<const double*>(pos_n.bytes.data());
  for (size_t i = 0; i < L.position_ids.size(); ++i)
    pos_max_diff = std::max(pos_max_diff,
                            std::fabs(L.position_ids[i] - pos_ref[i]));
  int tag_mismatch = 0;
  for (int i = 0; i < L.seq_len; ++i)
    if (L.token_tags[i] != static_cast<int>(tags_n.i64()[i])) ++tag_mismatch;
  std::printf("[dit-edit] S=%d Nt=%d Nr=%d Ntgt=%d pos_max_diff=%.3e "
              "tag_mismatch=%d\n",
              L.seq_len, Nt, Nr, Ntgt, pos_max_diff, tag_mismatch);
  if (pos_max_diff > 1e-9 || tag_mismatch != 0) {
    std::fprintf(stderr, "[dit-edit] layout does not match reference\n");
    return 1;
  }

  // RoPE table.
  std::vector<float> pos_f(L.seq_len * 3);
  for (int i = 0; i < L.seq_len * 3; ++i)
    pos_f[i] = static_cast<float>(L.position_ids[i]);
  const RotaryTable rot = build_dit_rotary(pos_f, L.seq_len, 16, 10000.0f);

  // Timestep embedding for [target t, reference aug t].
  std::vector<float> uniq(uniq_n.f32(), uniq_n.f32() + uniq_n.numel());
  const std::vector<float> te_in = sinusoidal_time_embed(uniq, kDitFreqDim);
  DeviceBuf time_emb({2, kDitFreqDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(time_emb.data, te_in.data(), te_in.size() * 4,
                           cudaMemcpyHostToDevice));

  WeightStore ws(rt, model + "/transformer_diffusers");
  auto dit = load_dit(ws, use_fp8);

  DeviceBuf temb_hidden({2, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({2, kDitTimeDim}, DType::kF32);
  gemm_f32(rt, time_emb.f32(), dit->time_l1_w.f32(), dit->time_l1_b.f32(),
           temb_hidden.f32(), 2, kDitTimeHidden, kDitFreqDim);
  silu_inplace_f32(temb_hidden.f32(), 2 * kDitTimeHidden, rt.stream);
  gemm_f32(rt, temb_hidden.f32(), dit->time_l2_w.f32(),
           dit->time_l2_b.f32(), temb.f32(), 2, kDitTimeDim,
           kDitTimeHidden);

  // Text hidden -> BF16.
  std::vector<uint16_t> txt_bf16(txt.numel());
  for (size_t i = 0; i < txt_bf16.size(); ++i)
    txt_bf16[i] = bf16_to_bits(txt.f32()[i]);
  DeviceBuf txt_d({Nt, kDitTextDim}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(txt_d.data, txt_bf16.data(), txt_bf16.size() * 2,
                           cudaMemcpyHostToDevice));

  DeviceBuf rows_d({Ni, kPatchDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(rows_d.data, rows_in.f32(),
                           rows_in.numel() * 4, cudaMemcpyHostToDevice));
  DeviceBuf tags_d({L.seq_len}, DType::kI32);
  H3_CUDA_CHECK(cudaMemcpy(tags_d.data, L.token_tags.data(),
                           L.seq_len * sizeof(int), cudaMemcpyHostToDevice));
  DeviceBuf idx_d({L.seq_len}, DType::kI32);
  H3_CUDA_CHECK(cudaMemcpy(idx_d.data, L.adaln_idx.data(),
                           L.seq_len * sizeof(int), cudaMemcpyHostToDevice));
  DeviceBuf cos_d({L.seq_len, 96}, DType::kF32);
  DeviceBuf sin_d({L.seq_len, 96}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos_d.data, rot.cos.data(), rot.cos.size() * 4,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin_d.data, rot.sin.data(), rot.sin.size() * 4,
                           cudaMemcpyHostToDevice));

  DeviceBuf vel_d({Ntgt, kPatchDim}, DType::kF32);
  DitEditCtx ctx;
  ctx.num_ref = Nr;
  ctx.num_temb = 2;
  ctx.adaln_idx = idx_d.i32();
  dit_forward(rt, *dit, rows_d.f32(), txt_d.bf16(), Nt, Ni, temb.f32(),
              cos_d.f32(), sin_d.f32(), tags_d.i32(), 0, vel_d.f32(),
              /*ws=*/nullptr, /*reuse=*/false, 1, 1, &ctx);
  rt.sync();

  std::vector<float> vel_got(vel_d.numel);
  H3_CUDA_CHECK(cudaMemcpy(vel_got.data(), vel_d.data, vel_got.size() * 4,
                           cudaMemcpyDeviceToHost));
  // Golden velocity is [1, Ni, 96]; target rows are the trailing Ntgt.
  const float* ref_target = vel_ref.f32() + static_cast<size_t>(Nr) * kPatchDim;
  const Metrics m = compare_f32(vel_got.data(), ref_target, vel_got.size());
  std::printf("[dit-edit] step0 target vel cos=%.6f max_abs=%.5f "
              "PSNR(peakmax)=%.2f dB PSNR(peak1)=%.2f dB\n",
              m.cos, m.max_abs, m.psnr_peakmax, m.psnr_peak1);
  bool ok = m.cos >= 0.995 && m.psnr_peakmax >= 35.0;
  std::printf("[dit-edit] gate %s (cos>=0.995, PSNR>=35)\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int run_dit_tp(const std::string& model, const std::string& golden,
               const std::vector<int>& gpus) {
  const int world = static_cast<int>(gpus.size());
  if (world != 2 && world != 4)
    throw std::invalid_argument("dit_tp needs 2 or 4 logical GPUs");
  const NpyArray txt = read_npy(golden + "/edit_text_hidden50.npy");
  const NpyArray rows_in = read_npy(golden + "/edit_image_rows_in.npy");
  const NpyArray vel_ref = read_npy(golden + "/edit_step0_vel.npy");
  const NpyArray text_tags_n = read_npy(golden + "/edit_text_tags.npy");
  const NpyArray tags_n = read_npy(golden + "/edit_token_tags.npy");
  const NpyArray uniq_n = read_npy(golden + "/edit_unique_t.npy");

  const int Nt = static_cast<int>(txt.shape[1]);
  const int Ni = static_cast<int>(rows_in.shape[0]);
  const int Nr = 1024;
  const int Ntgt = Ni - Nr;
  const int lh = 64, lw = 64;

  std::vector<int> text_tags(text_tags_n.i64(),
                             text_tags_n.i64() + text_tags_n.numel());
  EditLayout L = build_edit_layout(text_tags, {{lh, lw}}, lh, lw);
  std::vector<float> pos_f(L.seq_len * 3);
  for (int i = 0; i < L.seq_len * 3; ++i)
    pos_f[i] = static_cast<float>(L.position_ids[i]);
  const RotaryTable rot = build_dit_rotary(pos_f, L.seq_len, 16, 10000.0f);
  std::vector<float> uniq(uniq_n.f32(), uniq_n.f32() + uniq_n.numel());
  const std::vector<float> te_in = sinusoidal_time_embed(uniq, kDitFreqDim);

  std::vector<std::unique_ptr<H3Runtime>> rts_own(world);
  std::vector<H3Runtime*> rts(world);
  std::vector<std::unique_ptr<WeightStore>> ws_own(world);
  std::vector<WeightStore*> ws_ptrs(world);
  for (int r = 0; r < world; ++r) {
    rts_own[r] = std::make_unique<H3Runtime>(gpus[r]);
    rts[r] = rts_own[r].get();
    ws_own[r] = std::make_unique<WeightStore>(*rts[r],
                                             model + "/transformer_diffusers");
    ws_ptrs[r] = ws_own[r].get();
  }
  auto dit = load_dit_tp(ws_ptrs, gpus, /*fp8=*/true);
  H3Runtime& rt0 = *rts[0];
  const H3DiT& m0 = *dit->ranks[0];

  DeviceBuf time_emb({2, kDitFreqDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(time_emb.data, te_in.data(), te_in.size() * 4,
                           cudaMemcpyHostToDevice));
  DeviceBuf temb_hidden({2, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({2, kDitTimeDim}, DType::kF32);
  gemm_f32(rt0, time_emb.f32(), m0.time_l1_w.f32(), m0.time_l1_b.f32(),
           temb_hidden.f32(), 2, kDitTimeHidden, kDitFreqDim);
  silu_inplace_f32(temb_hidden.f32(), 2 * kDitTimeHidden, rt0.stream);
  gemm_f32(rt0, temb_hidden.f32(), m0.time_l2_w.f32(), m0.time_l2_b.f32(),
           temb.f32(), 2, kDitTimeDim, kDitTimeHidden);

  std::vector<uint16_t> txt_bf16(txt.numel());
  for (size_t i = 0; i < txt_bf16.size(); ++i)
    txt_bf16[i] = bf16_to_bits(txt.f32()[i]);
  DeviceBuf txt_d({Nt, kDitTextDim}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(txt_d.data, txt_bf16.data(), txt_bf16.size() * 2,
                           cudaMemcpyHostToDevice));
  DeviceBuf rows_d({Ni, kPatchDim}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(rows_d.data, rows_in.f32(),
                           rows_in.numel() * 4, cudaMemcpyHostToDevice));
  DeviceBuf tags_d({L.seq_len}, DType::kI32);
  H3_CUDA_CHECK(cudaMemcpy(tags_d.data, L.token_tags.data(),
                           L.seq_len * sizeof(int), cudaMemcpyHostToDevice));
  DeviceBuf idx_d({L.seq_len}, DType::kI32);
  H3_CUDA_CHECK(cudaMemcpy(idx_d.data, L.adaln_idx.data(),
                           L.seq_len * sizeof(int), cudaMemcpyHostToDevice));
  DeviceBuf cos_d({L.seq_len, 96}, DType::kF32);
  DeviceBuf sin_d({L.seq_len, 96}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(cos_d.data, rot.cos.data(), rot.cos.size() * 4,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(sin_d.data, rot.sin.data(), rot.sin.size() * 4,
                           cudaMemcpyHostToDevice));
  DeviceBuf vel_d({Ntgt, kPatchDim}, DType::kF32);

  DitEditCtx ctx;
  ctx.num_ref = Nr;
  ctx.num_temb = 2;
  ctx.adaln_idx = idx_d.i32();
  DitWorkspaceTp ws;
  dit_forward_tp(rts, *dit, rows_d.f32(), txt_d.bf16(), Nt, Ni, temb.f32(),
                 cos_d.f32(), sin_d.f32(), tags_d.i32(), 0, vel_d.f32(), &ws,
                 /*reuse=*/false, 1, 1, &ctx);
  rt0.sync();

  std::vector<float> vel_got(vel_d.numel);
  H3_CUDA_CHECK(cudaMemcpy(vel_got.data(), vel_d.data, vel_got.size() * 4,
                           cudaMemcpyDeviceToHost));
  const float* ref_target =
      vel_ref.f32() + static_cast<size_t>(Nr) * kPatchDim;
  const Metrics m = compare_f32(vel_got.data(), ref_target, vel_got.size());
  std::printf("[dit-tp%d-edit] step0 target vel cos=%.6f max_abs=%.5f "
              "PSNR(peakmax)=%.2f dB\n",
              world, m.cos, m.max_abs, m.psnr_peakmax);
  // TP runs the FP8 BLK128 path, so this is a sharded-FP8 sanity check, not
  // the strict BF16 parity gate (that is mode=dit, cos>=0.995/PSNR>=35).
  bool ok = m.cos >= 0.98 && m.psnr_peakmax >= 25.0;
  std::printf("[dit-tp%d-edit] fp8-tp sanity %s (cos>=0.98, PSNR>=25; strict "
              "BF16 gate is mode=dit)\n",
              world, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int run_vision(const std::string& model, const std::string& golden, int gpu) {
  H3Runtime rt(gpu);
  const NpyArray pv = read_npy(golden + "/pixel_values.npy");
  const NpyArray grid = read_npy(golden + "/image_grid_thw.npy");
  const int N = static_cast<int>(pv.shape[0]);
  const int gh = static_cast<int>(grid.i64()[1]);
  const int gw = static_cast<int>(grid.i64()[2]);
  std::vector<uint16_t> pv_bf16(pv.numel());
  for (size_t i = 0; i < pv_bf16.size(); ++i)
    pv_bf16[i] = bf16_to_bits(pv.f32()[i]);
  DeviceBuf pv_d({N, kVisPatchDim}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(pv_d.data, pv_bf16.data(), pv_bf16.size() * 2,
                           cudaMemcpyHostToDevice));
  WeightStore ws(rt, model + "/text_encoder");
  auto vis = load_vision_encoder(ws);
  VisOutputs vo = vision_encode(rt, *vis, pv_d.bf16(), N, gh, gw);

  auto check = [&](const char* name, const DeviceBuf& got,
                   const std::string& ref_file) {
    const NpyArray ref = read_npy(golden + "/" + ref_file);
    std::vector<uint16_t> bits(got.numel);
    H3_CUDA_CHECK(cudaMemcpy(bits.data(), got.data, bits.size() * 2,
                             cudaMemcpyDeviceToHost));
    std::vector<float> host(got.numel);
    for (size_t i = 0; i < got.numel; ++i)
      host[i] = bits_to_bf16_float(bits[i]);
    const Metrics m = compare_f32(host.data(), ref.f32(), host.size());
    std::printf("[vision-%s] cos=%.6f max_abs=%.4f PSNR=%.2f dB\n", name, m.cos,
                m.max_abs, m.psnr_peakmax);
    return m.cos >= 0.98;
  };
  bool ok = true;
  ok &= check("merged", vo.merged, "vision_merged.npy");
  for (int i = 0; i < 3; ++i)
    ok &= check(("deep" + std::to_string(i)).c_str(), vo.deep[i],
                "vision_deep" + std::to_string(i) + ".npy");
  std::printf("[vision] gate %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

// Full edit LLM parity: Qwen3-VL vision features + DeepStack + interleaved
// MRoPE through all 50 layers vs the Diffusers hidden_states[50] golden.
int run_text(const std::string& model, const std::string& golden, int gpu) {
  H3Runtime rt(gpu);
  const NpyArray ids_n = read_npy(golden + "/edit_token_ids.npy");
  const NpyArray pos_n = read_npy(golden + "/llm_position_ids.npy");
  const NpyArray hid_ref = read_npy(golden + "/edit_text_hidden50.npy");
  const int S = static_cast<int>(ids_n.numel());
  if (static_cast<int>(pos_n.numel()) != 3 * S)
    throw std::runtime_error("llm_position_ids size mismatch");
  std::vector<int> token_ids(S);
  for (int i = 0; i < S; ++i) token_ids[i] = static_cast<int>(ids_n.i64()[i]);
  std::vector<int64_t> pos3(3 * S);
  for (size_t i = 0; i < pos3.size(); ++i)
    pos3[i] = static_cast<int64_t>(pos_n.i64()[i]);

  // Image-pad token positions (151655), same assembly as the engine.
  std::vector<int> vis_pos;
  for (int i = 0; i < S; ++i)
    if (token_ids[i] == 151655) vis_pos.push_back(i);
  const int n_vis = static_cast<int>(vis_pos.size());
  std::vector<int> vis_pos_dev_host = vis_pos;
  DeviceBuf vis_pos_d({n_vis}, DType::kI32);
  H3_CUDA_CHECK(cudaMemcpy(vis_pos_d.data, vis_pos_dev_host.data(),
                           n_vis * sizeof(int), cudaMemcpyHostToDevice));

  auto load_bf16 = [&](const char* name, DeviceBuf& dst) {
    const NpyArray a = read_npy(golden + std::string("/") + name + ".npy");
    std::vector<uint16_t> bits(a.numel());
    for (size_t i = 0; i < a.numel(); ++i)
      bits[i] = bf16_to_bits(a.f32()[i]);
    dst = DeviceBuf({static_cast<int64_t>(a.numel())}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(dst.data, bits.data(), bits.size() * 2,
                             cudaMemcpyHostToDevice));
    return a.numel();
  };
  DeviceBuf merged, deep0, deep1, deep2;
  const size_t nm = load_bf16("vision_merged", merged);
  load_bf16("vision_deep0", deep0);
  load_bf16("vision_deep1", deep1);
  load_bf16("vision_deep2", deep2);
  const Bf16* deep[3] = {deep0.bf16(), deep1.bf16(), deep2.bf16()};

  WeightStore ws(rt, model + "/text_encoder");
  auto te = load_text_encoder(ws);
  DeviceBuf out({S, kTeHidden}, DType::kBF16);
  text_encode_edit(rt, *te, token_ids, pos3, merged.bf16(), deep,
                   vis_pos_d.i32(), n_vis, out.bf16());
  rt.sync();

  std::vector<uint16_t> bits(static_cast<size_t>(S) * kTeHidden);
  H3_CUDA_CHECK(cudaMemcpy(bits.data(), out.data, bits.size() * 2,
                           cudaMemcpyDeviceToHost));
  std::vector<float> got(bits.size());
  for (size_t i = 0; i < bits.size(); ++i)
    got[i] = bits_to_bf16_float(bits[i]);
  const Metrics m = compare_f32(got.data(), hid_ref.f32(), got.size());
  std::printf("[text-edit] S=%d n_vis=%d merged_n=%zu hidden50 cos=%.6f "
              "max_abs=%.4f PSNR(peakmax)=%.2f dB\n",
              S, n_vis, nm, m.cos, m.max_abs, m.psnr_peakmax);
  bool ok = m.cos >= 0.995 && m.psnr_peakmax >= 35.0;
  std::printf("[text-edit] gate %s (cos>=0.995, PSNR>=35)\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

std::string read_file_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

void write_file_bytes(const std::string& path, const std::string& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Mean absolute pixel difference between two encoded images (decoded to RGB).
double l1_diff_bytes(const std::string& a, const std::string& b) {
  int wa = 0, ha = 0, wb = 0, hb = 0, ca = 0, cb = 0;
  unsigned char* pa = stbi_load_from_memory(
      reinterpret_cast<const unsigned char*>(a.data()), (int)a.size(), &wa,
      &ha, &ca, 3);
  unsigned char* pb = stbi_load_from_memory(
      reinterpret_cast<const unsigned char*>(b.data()), (int)b.size(), &wb,
      &hb, &cb, 3);
  if (!pa || !pb) throw std::runtime_error("l1: decode failed");
  if (wa != wb || ha != hb) {
    std::fprintf(stderr, "l1: size mismatch %dx%d vs %dx%d\n", wa, ha, wb, hb);
  }
  const int W = std::min(wa, wb), H = std::min(ha, hb);
  double sum = 0;
  size_t n = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int c = 0; c < 3; ++c) {
        sum += std::fabs(static_cast<double>(pa[(y * wa + x) * 3 + c]) -
                         pb[(y * wb + x) * 3 + c]);
        ++n;
      }
  stbi_image_free(pa);
  stbi_image_free(pb);
  return sum / static_cast<double>(n);
}

// Cosine similarity of two encoded images decoded to RGB float (flat).
double cos_diff_bytes(const std::string& a, const std::string& b) {
  int wa, ha, ca, wb, hb, cb;
  unsigned char* pa = stbi_load_from_memory(
      reinterpret_cast<const unsigned char*>(a.data()), (int)a.size(), &wa,
      &ha, &ca, 3);
  unsigned char* pb = stbi_load_from_memory(
      reinterpret_cast<const unsigned char*>(b.data()), (int)b.size(), &wb,
      &hb, &cb, 3);
  if (!pa || !pb) throw std::runtime_error("cos: decode failed");
  const int W = std::min(wa, wb), H = std::min(ha, hb);
  double dot = 0, na = 0, nb = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int c = 0; c < 3; ++c) {
        double x0 = pa[(y * wa + x) * 3 + c];
        double y0 = pb[(y * wb + x) * 3 + c];
        dot += x0 * y0;
        na += x0 * x0;
        nb += y0 * y0;
      }
  stbi_image_free(pa);
  stbi_image_free(pb);
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int run_e2e(const std::string& model, const std::string& image_path,
            const std::string& out_edit, const std::string& out_t2i,
            const std::string& prompt, int gpu, int text_gpu,
            const std::string& tp_csv, uint64_t seed, int warmup,
            bool edit_exact = false) {
  std::vector<int> tpg;
  if (!tp_csv.empty()) {
    size_t b = 0;
    while (b <= tp_csv.size()) {
      size_t e = tp_csv.find(',', b);
      std::string tok = tp_csv.substr(b, e == std::string::npos ? std::string::npos : e - b);
      if (!tok.empty()) tpg.push_back(std::stoi(tok));
      if (e == std::string::npos) break;
      b = e + 1;
    }
  }
  H3ResidentEngine eng(model, gpu, text_gpu, /*fp8=*/true, -1, nullptr, tpg);
  const std::string in_bytes = read_file_bytes(image_path);
  const std::vector<int> exact_sched = {0, 1, 2, 3, 4, 5};
  const std::vector<int>* sched = edit_exact ? &exact_sched : nullptr;

  for (int i = 0; i < warmup; ++i)
    (void)eng.generate_edit_png(prompt, {in_bytes}, 1024, 1024, seed, nullptr,
                                sched);
  H3Timings tm;
  auto t0 = std::chrono::steady_clock::now();
  std::string edit_png =
      eng.generate_edit_png(prompt, {in_bytes}, 1024, 1024, seed, &tm, sched);
  auto t1 = std::chrono::steady_clock::now();
  const double wall_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  write_file_bytes(out_edit, edit_png);

  std::string t2i_png = eng.generate_png(prompt, 1024, 1024, seed);
  write_file_bytes(out_t2i, t2i_png);

  const double l1 = l1_diff_bytes(in_bytes, edit_png);
  const double l1_t2i = l1_diff_bytes(t2i_png, edit_png);
  std::printf("[e2e-edit] png=%zu bytes wall=%.1f ms denoise=%ld vae=%ld "
              "total_timing=%ld dit_evals=%d l1_vs_input=%.2f l1_vs_t2i=%.2f\n",
              edit_png.size(), wall_ms, tm.denoise_ms, tm.vae_ms, tm.total_ms,
              tm.dit_evals, l1, l1_t2i);
  // l1_vs_t2i must stay clearly positive: an edit path that silently fell back
  // to T2I would produce the same bytes as the independent T2I run (L1 ~= 0).
  const bool quality_ok =
      edit_png.size() > 10000 && l1 >= 15.0 && l1_t2i >= 10.0;
  std::printf("[e2e-edit] quality gate %s (valid png, l1_vs_input>=15, "
              "l1_vs_t2i>=10)\n",
              quality_ok ? "PASS" : "FAIL");
  // Latency gate binds the default TeaCache-accelerated schedule. The exact
  // --edit-exact reference trajectory is reported for parity/ground truth but
  // is not held to the accelerated threshold.
  const long lat_limit = tpg.empty() ? 2200 : 1200;
  const bool lat_ok = tm.denoise_ms <= lat_limit;
  if (edit_exact) {
    std::printf("[e2e-edit] exact reference (not gated): denoise=%ld ms, "
                "dit_evals=%d, denoise+vae=%ld ms, wall=%.0f ms\n",
                tm.denoise_ms, tm.dit_evals, tm.denoise_ms + tm.vae_ms,
                wall_ms);
    return quality_ok ? 0 : 1;
  }
  std::printf("[e2e-edit] latency gate %s (denoise=%ld ms <= %ld ms, "
              "dit_evals=%d, denoise+vae=%ld ms, wall=%.0f ms)\n",
              lat_ok ? "PASS" : "FAIL", tm.denoise_ms, lat_limit,
              tm.dit_evals, tm.denoise_ms + tm.vae_ms, wall_ms);
  return (quality_ok && lat_ok) ? 0 : 1;
}

// P3b .cubin live hot-reload must leave the edit output numerically unchanged
// (cos = 1.0). Runs one edit before and one after reloading the hot kernel
// pack; the post-reload call also forces a CUDA Graph recapture.
int run_hotedit(const std::string& model, const std::string& image_path,
                const std::string& cubin_path, const std::string& prompt,
                int gpu, int text_gpu, uint64_t seed) {
  if (cubin_path.empty()) throw std::runtime_error("hotedit needs --cubin");
  const std::string cubin = read_file_bytes(cubin_path);
  const std::string sha = cubin_sha256_hex(cubin);
  const std::string in_bytes = read_file_bytes(image_path);
  H3ResidentEngine eng(model, gpu, text_gpu, /*fp8=*/true);

  const std::string before =
      eng.generate_edit_png(prompt, {in_bytes}, 1024, 1024, seed);
  const H3KernelReloadResult rel = eng.reload_kernels_cubin(cubin_path, sha);
  if (!rel.committed)
    throw std::runtime_error("cubin reload rejected: " + rel.error);
  const std::string after =
      eng.generate_edit_png(prompt, {in_bytes}, 1024, 1024, seed);

  const double cos = cos_diff_bytes(before, after);
  const double l1 = l1_diff_bytes(before, after);
  std::printf("[hot-edit] reload gen=%llu cos=%.8f mean_l1=%.6f bytes=%zu/%zu\n",
              (unsigned long long)rel.logic_generation, cos, l1, before.size(),
              after.size());
  bool ok = cos >= 0.999999;
  std::printf("[hot-edit] gate %s (cos=1.0)\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model = arg_value(argc, argv, "--model",
                                      "/data01/models/MiniMax-H3-Image");
  const std::string golden = arg_value(argc, argv, "--golden",
                                       "/tmp/w122-2/golden");
  const int gpu = std::stoi(arg_value(argc, argv, "--gpu", "0"));
  const int text_gpu = std::stoi(arg_value(argc, argv, "--text-gpu", "-1"));
  const std::string mode = arg_value(argc, argv, "--mode", "all");
  const std::string image = arg_value(argc, argv, "--image", "/tmp/w122-2/input.png");
  const std::string out_edit = arg_value(argc, argv, "--out-edit", "/tmp/w122-2/edit_out.png");
  const std::string out_t2i = arg_value(argc, argv, "--out-t2i", "/tmp/w122-2/e2e_t2i.png");
  const std::string prompt = arg_value(
      argc, argv, "--prompt",
      "Change the lighting to warm golden sunset and replace the background "
      "with a snowy mountain valley at night. Keep the subject identical.");
  const std::string tp_csv = arg_value(argc, argv, "--tp-gpus", "");
  const uint64_t seed = std::stoull(arg_value(argc, argv, "--seed", "42"));
  const int warmup = std::stoi(arg_value(argc, argv, "--warmup", "2"));
  const bool dit_fp8 = arg_value(argc, argv, "--dit-fp8", "0") == "1";
  bool edit_exact = has_flag(argc, argv, "--edit-exact");
  for (int i = 1; i < argc; ++i)
    if (std::string("--edit-exact") == argv[i] && i + 1 < argc &&
        (std::string("0") == argv[i + 1] ||
         std::string("false") == argv[i + 1]))
      edit_exact = false;
  const std::string cubin = arg_value(argc, argv, "--cubin", "");
  int rc = 0;
  try {
    if (mode == "vae" || mode == "all") rc |= run_vae(model, golden, gpu);
    if (mode == "dit" || mode == "all") rc |= run_dit(model, golden, gpu, dit_fp8);
    if (mode == "dit_tp") {
      std::vector<int> tpg;
      size_t b = 0;
      while (b <= tp_csv.size()) {
        size_t e = tp_csv.find(',', b);
        std::string tok = tp_csv.substr(b, e == std::string::npos ? std::string::npos : e - b);
        if (!tok.empty()) tpg.push_back(std::stoi(tok));
        if (e == std::string::npos) break;
        b = e + 1;
      }
      if (tpg.empty()) tpg = {0, 1};
      rc |= run_dit_tp(model, golden, tpg);
    }
    if (mode == "vision") rc |= run_vision(model, golden, gpu);
    if (mode == "text") rc |= run_text(model, golden, gpu);
    if (mode == "e2e")
      rc |= run_e2e(model, image, out_edit, out_t2i, prompt, gpu,
                    text_gpu < 0 ? gpu : text_gpu, tp_csv, seed, warmup,
                    edit_exact);
    if (mode == "hotedit")
      rc |= run_hotedit(model, image, cubin, prompt, gpu,
                        text_gpu < 0 ? gpu : text_gpu, seed);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_h3_image_edit_sm90: %s\n", e.what());
    return 2;
  }
  std::printf("test_h3_image_edit_sm90: %s\n", rc == 0 ? "OK" : "FAILED");
  return rc;
}
