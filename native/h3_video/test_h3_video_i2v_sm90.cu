// SPDX-License-Identifier: Apache-2.0
// W122-1 SM90 standalone verification for pure-C++/CUDA MiniMax-H3 FL2VA
// first-frame I2V. Modes:
//   encoder <model_dir> <input.npy> <golden_mean.npy>
//       Compare the native FP32 single-frame encoder to the PyTorch golden
//       (cosine + PSNR).
//   preprocess <png> <W> <H> <out_chw.npy>
//       Dump the native center-cover + bilinear + ImageNet-normalize tensor.
//   dit0 <model_dir> <dump_dir>
//       One I2V DiT step-0 velocity parity against dumped reference inputs.
//   e2e <model_dir> <png> <out_mp4> [--tp 1|2] [--steps N] [--frames N]
//       [--seed S] [--sha HEX] [--anchor-explicit] [--reload CUBIN]
//       Full resident-engine I2V generation + fidelity/motion metrics.
//
// Offline numerical parity harness only; the production path is the engine.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "h3/device.hpp"
#include "h3/embeddings.hpp"
#include "h3/npy.hpp"
#include "h3/text_encoder.hpp"
#include "h3/weights.hpp"
#include "video_engine.hpp"
#include "video_layout.hpp"
#include "video_vae.hpp"

using namespace umminfer::h3;
using namespace umminfer::h3_video;

namespace {

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

// PSNR with peak = max absolute reference value (latent-space convention).
double psnr_latent(const std::vector<float>& a, const std::vector<float>& b) {
  double se = 0, peak = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    se += d * d;
    peak = std::max(peak, std::fabs(static_cast<double>(b[i])));
  }
  const double mse = se / static_cast<double>(a.size());
  if (mse <= 1e-30) return 1e9;
  return 10.0 * std::log10((peak * peak) / mse);
}

int mode_encoder(const std::string& model_dir, const std::string& in_npy,
                 const std::string& golden_npy) {
  const NpyArray in = read_npy(in_npy);
  const NpyArray gold = read_npy(golden_npy);
  // Golden input is [3,1,H,W]; squeeze the singleton temporal axis.
  int H = 0, W = 0;
  if (in.shape.size() == 4 && in.shape[1] == 1) {
    H = static_cast<int>(in.shape[2]);
    W = static_cast<int>(in.shape[3]);
  } else if (in.shape.size() == 3) {
    H = static_cast<int>(in.shape[1]);
    W = static_cast<int>(in.shape[2]);
  } else {
    std::cerr << "unexpected input npy shape\n";
    return 2;
  }
  std::cout << "encoder input shape H=" << H << " W=" << W
            << " numel=" << in.numel() << "\n";

  H3Runtime rt(0);
  WeightStore ws(rt, model_dir + "/vae");
  auto enc = load_video_encoder(rt, ws);
  const std::vector<float> out =
      video_vae_encode_first_frame(rt, *enc, in.f32(), H, W);

  if (out.size() != gold.numel()) {
    std::cerr << "size mismatch out=" << out.size()
              << " gold=" << gold.numel() << "\n";
    return 3;
  }
  const double cos = cosine(out, std::vector<float>(gold.f32(),
                                                    gold.f32() + gold.numel()));
  const double psnr =
      psnr_latent(out, std::vector<float>(gold.f32(), gold.f32() + gold.numel()));
  float max_abs = 0.0f;
  for (size_t i = 0; i < out.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(out[i] - gold.f32()[i]));
  }
  std::cout << "ENCODER_PARITY cos=" << std::setprecision(17) << cos
            << " one_minus_cos=" << std::scientific << (1.0 - cos)
            << std::defaultfloat << std::setprecision(6) << " psnr_db=" << psnr
            << " max_abs=" << max_abs << " n=" << out.size() << "\n";
  const bool ok = cos >= 0.9999 && psnr >= 55.0;
  std::cout << (ok ? "ENCODER_PARITY_PASS\n" : "ENCODER_PARITY_FAIL\n");
  return ok ? 0 : 4;
}

struct AnyNpy {
  std::string descr;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  const float* f32() const {
    return reinterpret_cast<const float*>(bytes.data());
  }
  const double* f64() const {
    return reinterpret_cast<const double*>(bytes.data());
  }
  const int32_t* i32() const {
    return reinterpret_cast<const int32_t*>(bytes.data());
  }
};

AnyNpy read_any_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open npy " + path);
  char magic[6];
  f.read(magic, 6);
  if (std::string(magic, 6) != "\x93NUMPY")
    throw std::runtime_error("bad npy magic " + path);
  uint8_t major = 0, minor = 0;
  f.read(reinterpret_cast<char*>(&major), 1);
  f.read(reinterpret_cast<char*>(&minor), 1);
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
  f.seekg(0, std::ios::end);
  const size_t total = static_cast<size_t>(f.tellg());
  f.seekg(10 + hlen, std::ios::beg);
  a.bytes.resize(total - 10 - hlen);
  f.read(reinterpret_cast<char*>(a.bytes.data()),
         static_cast<std::streamsize>(a.bytes.size()));
  return a;
}

// One I2V DiT step-0 velocity parity against the Python reference dump.
int mode_dit0(const std::string& model_dir, const std::string& dump,
              bool fp8) {
  const AnyNpy t_in = read_any_npy(dump + "/i2v_t_in_bf16_u16.npy");
  const AnyNpy v_in = read_any_npy(dump + "/i2v_v_in.npy");
  const AnyNpy a_in = read_any_npy(dump + "/i2v_a_in.npy");
  const AnyNpy pos_ref = read_any_npy(dump + "/i2v_pos_f64.npy");
  const AnyNpy tags_ref = read_any_npy(dump + "/i2v_tags_i32.npy");
  const AnyNpy ts_ref = read_any_npy(dump + "/i2v_ts_idx_i32.npy");
  const AnyNpy uniq_t = read_any_npy(dump + "/i2v_uniq_t.npy");
  const AnyNpy v_ref = read_any_npy(dump + "/i2v_v_out.npy");
  const AnyNpy a_ref = read_any_npy(dump + "/i2v_a_out.npy");

  const int Nt = static_cast<int>(t_in.shape[0]);
  const int Na = static_cast<int>(a_in.shape[0]);
  const int Nv = static_cast<int>(v_in.shape[0]);
  const int Sref = static_cast<int>(pos_ref.shape[0]);
  const int num_t = static_cast<int>(uniq_t.numel());
  // Reference order [text | cond | audio | gen]. Recover block sizes from
  // the v_in layout: Nv = Ncond + NvGen; cond = rows_per_frame of one frame.
  // The dump geom.json carries Ncond; derive from S block boundaries via
  // tags is ambiguous, so read geom.json.
  int Ncond = 0, NvGen = 0;
  {
    std::ifstream gj(dump + "/geom.json");
    std::stringstream ss;
    ss << gj.rdbuf();
    const std::string j = ss.str();
    auto grab = [&](const std::string& k) -> int {
      size_t p = j.find("\"" + k + "\"");
      p = j.find(':', p);
      return std::stoi(j.substr(p + 1));
    };
    Ncond = grab("Ncond");
    NvGen = grab("NvGen");
  }
  if (Ncond + NvGen != Nv) {
    std::cerr << "geom mismatch Ncond=" << Ncond << " NvGen=" << NvGen
              << " Nv=" << Nv << "\n";
    return 2;
  }
  // C++ physical order [text | audio | cond | gen] -> permutation.
  std::vector<int> perm;
  perm.reserve(Sref);
  for (int r = 0; r < Nt; ++r) perm.push_back(r);
  for (int r = Nt + Ncond; r < Nt + Ncond + Na; ++r) perm.push_back(r);
  for (int r = Nt; r < Nt + Ncond; ++r) perm.push_back(r);
  for (int r = Nt + Ncond + Na; r < Sref; ++r) perm.push_back(r);
  if (static_cast<int>(perm.size()) != Sref) return 3;
  const int Scpp = Sref;

  H3Runtime rt(0);
  WeightStore ws(rt, model_dir + "/transformer");
  auto dit = load_video_dit(ws, fp8);

  std::vector<float> pos_f(Scpp * 3);
  std::vector<int> tags(Scpp), tsidx(Scpp), adaln(Scpp);
  for (int c = 0; c < Scpp; ++c) {
    const int src = perm[c];
    for (int k = 0; k < 3; ++k)
      pos_f[c * 3 + k] = static_cast<float>(pos_ref.f64()[src * 3 + k]);
    tags[c] = tags_ref.i32()[src];
    tsidx[c] = ts_ref.i32()[src];
    adaln[c] = tsidx[c] * 3 + tags[c];
  }
  const RotaryTable rot = build_dit_rotary(pos_f, Scpp, 16, 10000.0f);

  DeviceBuf v_in_d({Nv, kVideoPatchDim}, DType::kF32);
  DeviceBuf a_in_d({Na, kAudioLatentChannels}, DType::kF32);
  DeviceBuf t_in_d({Nt, kTeHidden}, DType::kBF16);
  DeviceBuf refined_d({Nt, kDitHidden}, DType::kBF16);
  DeviceBuf cos_d({Scpp, 96}, DType::kF32);
  DeviceBuf sin_d({Scpp, 96}, DType::kF32);
  DeviceBuf adaln_d({Scpp}, DType::kI32);
  DeviceBuf ts_d({Scpp}, DType::kI32);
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
  H3_CUDA_CHECK(cudaMemcpy(adaln_d.data, adaln.data(), Scpp * sizeof(int),
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(ts_d.data, tsidx.data(), Scpp * sizeof(int),
                           cudaMemcpyHostToDevice));
  std::vector<float> uv(uniq_t.f32(), uniq_t.f32() + num_t);
  const std::vector<float> te = sinusoidal_time_embed(uv, kDitFreqDim);
  H3_CUDA_CHECK(cudaMemcpy(sin_emb_d.data, te.data(),
                           te.size() * sizeof(float),
                           cudaMemcpyHostToDevice));

  VideoDitWorkspace ws_dit;
  ws_dit.ensure(0, Nt, Na, Nv, num_t, fp8);
  video_dit_refine_text(rt, *dit, t_in_d.bf16(), Nt, refined_d.bf16(), ws_dit);
  video_dit_time_embed(rt, *dit, sin_emb_d.f32(), num_t, temb_hid_d.f32(),
                       temb_d.f32());
  video_dit_forward(rt, *dit, v_in_d.f32(), a_in_d.f32(), refined_d.bf16(), Nt,
                    Na, Nv, temb_d.f32(), num_t, cos_d.f32(), sin_d.f32(),
                    adaln_d.i32(), ts_d.i32(), v_out_d.f32(), a_out_d.f32(),
                    &ws_dit);
  rt.sync();

  std::vector<float> vhost(Nv * kVideoPatchDim);
  std::vector<float> ahost(Na * kAudioLatentChannels);
  H3_CUDA_CHECK(cudaMemcpy(vhost.data(), v_out_d.data,
                           vhost.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
  H3_CUDA_CHECK(cudaMemcpy(ahost.data(), a_out_d.data,
                           ahost.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
  const std::vector<float> vref(v_ref.f32(), v_ref.f32() + v_ref.numel());
  const std::vector<float> aref(a_ref.f32(), a_ref.f32() + a_ref.numel());
  const double vcos = cosine(vhost, vref);
  const double acos = cosine(ahost, aref);
  float vmax = 0.f;
  for (size_t i = 0; i < vhost.size(); ++i)
    vmax = std::max(vmax, std::fabs(vhost[i] - vref[i]));
  std::cout << "DIT0_PARITY prec=" << (fp8 ? "fp8" : "bf16")
            << " video_cos=" << vcos << " audio_cos=" << acos
            << " video_max_abs=" << vmax << " Nv=" << Nv << " num_t=" << num_t
            << "\n";
  const bool ok = vcos >= 0.995 && acos >= 0.99;
  std::cout << (ok ? "DIT0_PARITY_PASS\n" : "DIT0_PARITY_FAIL\n");
  return ok ? 0 : 4;
}

int mode_preprocess(const std::string& png, int W, int H,
                    const std::string& out_npy) {
  std::ifstream f(png, std::ios::binary);
  if (!f) {
    std::cerr << "cannot read " << png << "\n";
    return 2;
  }
  std::string bytes((std::istreambuf_iterator<char>(f)),
                    std::istreambuf_iterator<char>());
  std::vector<float> chw = prepare_first_frame_chw(bytes, W, H);
  std::ofstream o(out_npy, std::ios::binary);
  // Minimal f32 C-order NPY writer with shape [3,H,W].
  const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
  o.write(magic, 6);
  char ver[2] = {1, 0};
  o.write(ver, 2);
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                      std::to_string(3) + ", " + std::to_string(H) + ", " +
                      std::to_string(W) + "), }";
  while ((10 + header.size()) % 64 != 0) header.push_back(' ');
  uint16_t hlen = static_cast<uint16_t>(header.size());
  o.write(reinterpret_cast<const char*>(&hlen), 2);
  o.write(header.data(), header.size());
  o.write(reinterpret_cast<const char*>(chw.data()),
          chw.size() * sizeof(float));
  std::cout << "PREPROCESS_DUMP " << out_npy << " " << 3 << "x" << H << "x"
            << W << "\n";
  return 0;
}

}  // namespace

// ---- End-to-end resident-engine I2V verification ----
namespace {

std::string read_file_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

std::string run_capture(const std::string& cmd) {
  std::string out;
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return out;
  char buf[4096];
  while (fgets(buf, sizeof(buf), p)) out += buf;
  pclose(p);
  return out;
}

double psnr_rgb(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  double se = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    se += d * d;
  }
  const double mse = se / static_cast<double>(a.size());
  if (mse <= 1e-12) return 1e9;
  return 10.0 * std::log10(255.0 * 255.0 / mse);
}

double cos_rgb(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

double mean_l1_rgb(const std::vector<uint8_t>& a,
                   const std::vector<uint8_t>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    s += std::fabs(static_cast<double>(a[i]) - b[i]);
  return s / static_cast<double>(a.size());
}

struct E2eOpts {
  int tp = 1;
  int steps = 20;
  int frames = 22;
  int width = 512;
  int height = 288;
  uint64_t seed = 42;
  std::string prompt = "A cinematic shot with gentle natural motion.";
  std::string sha;
  bool anchor_explicit = false;
  std::string embeds_u16;  // optional reference FL2VA embeddings for isolation
};

int mode_e2e(const std::string& model_dir, const std::string& png,
             const std::string& mp4, const E2eOpts& o) {
  const std::string bytes = read_file_bytes(png);
  std::vector<int> dit_gpus;
  if (o.tp == 2) dit_gpus = {0, 1};
  H3VideoResidentEngine engine(model_dir, 0, 0, /*fp8=*/true, 16, -1,
                               dit_gpus);
  if (!o.embeds_u16.empty()) {
    const AnyNpy te = read_any_npy(o.embeds_u16);
    const int nt = static_cast<int>(te.shape[0]);
    std::cout << "SEED_EMBEDS nt=" << nt << " descr=" << te.descr << "\n";
    engine.test_seed_prompt_embedding(o.prompt,
                                      reinterpret_cast<const uint16_t*>(
                                          te.bytes.data()),
                                      nt);
  }
  H3VideoParams p;
  p.model_dir = model_dir;
  p.prompt = o.prompt;
  p.out_mp4_path = mp4;
  p.width = o.width;
  p.height = o.height;
  p.frames = o.frames;
  p.steps = o.steps;
  p.seed = o.seed;
  p.fp8 = true;
  p.gpu = 0;
  p.first_frame_bytes = bytes;
  p.anchor_explicit = o.anchor_explicit;
  p.anchor_sha256 = o.sha;

  // Ask the engine to dump its pre-mux RGB24 frames so fidelity is measured
  // on the model output (the same convention as the diffusers reference).
  const std::string engine_raw = mp4 + ".engine.raw";
  setenv("UMM_H3_VIDEO_DUMP_RAW", engine_raw.c_str(), 1);

  H3VideoTimings tm;
  engine.generate(p, &tm);
  std::cout << "E2E_TIMING encoder_ms=" << tm.vae_encode_ms
            << " dit_ms=" << tm.dit_ms << " vae_decode_ms=" << tm.video_vae_ms
            << " audio_ms=" << tm.audio_vae_ms
            << " total_ms=" << tm.total_ms << " frames=" << tm.resolved_frames
            << " seq=" << tm.seq_len << " evals=" << tm.dit_evals << "\n";

  const std::vector<uint8_t> target =
      prepare_first_frame_rgb8(bytes, o.width, o.height);
  const size_t frame_bytes = static_cast<size_t>(o.width) * o.height * 3;

  double raw_psnr = 0, raw_cos = 0, raw_motion = 0;
  auto metrics_from_raw = [&](const std::string& path, const std::string& tag) {
    std::ifstream rf(path, std::ios::binary);
    std::vector<uint8_t> all((std::istreambuf_iterator<char>(rf)),
                             std::istreambuf_iterator<char>());
    const int nframes = tm.resolved_frames > 0
                            ? tm.resolved_frames
                            : static_cast<int>(all.size() / frame_bytes);
    if (all.size() < frame_bytes * 2) {
      std::cerr << tag << " raw frames too few: " << all.size() << "\n";
      return false;
    }
    const std::vector<uint8_t> f0(all.begin(), all.begin() + frame_bytes);
    const size_t last_off =
        static_cast<size_t>(nframes - 1) * frame_bytes;
    const std::vector<uint8_t> flast(all.begin() + last_off,
                                     all.begin() + last_off + frame_bytes);
    const double psnr0 = psnr_rgb(f0, target);
    const double cos0 = cos_rgb(f0, target);
    const double motion = mean_l1_rgb(f0, flast);
    std::cout << "E2E_METRIC_" << tag << " aspect=" << o.width << "x"
              << o.height << " frames=" << nframes << " first_psnr_db=" << psnr0
              << " first_cos=" << cos0 << " frame0_last_l1=" << motion << "\n";
    if (tag == "RAW") {
      // Stash the raw numbers in locals via the lambda return is awkward; use
      // a shared result captured by reference.
      raw_psnr = psnr0;
      raw_cos = cos0;
      raw_motion = motion;
    }
    return true;
  };

  bool raw_ok = metrics_from_raw(engine_raw, "RAW");

  // Also measure the H.264-decoded MP4 frames (delivery artifact).
  const std::string mp4_raw = mp4 + ".mp4.raw";
  const std::string ff =
      "ffmpeg -y -loglevel error -i '" + mp4 +
      "' -f rawvideo -pix_fmt rgb24 '" + mp4_raw + "' 2>/dev/null";
  if (std::system(ff.c_str()) == 0) metrics_from_raw(mp4_raw, "MP4");
  std::remove(engine_raw.c_str());
  std::remove(mp4_raw.c_str());

  // Container/codec checks.
  const std::string probe = run_capture(
      "ffprobe -v error -show_entries stream=codec_name,codec_type,"
      "sample_rate,channels -of default=nw=1 '" + mp4 + "' 2>&1");
  const bool has_h264 = probe.find("h264") != std::string::npos;
  const bool has_aac = probe.find("aac") != std::string::npos;
  const bool has_32k = probe.find("32000") != std::string::npos;
  const bool stereo = probe.find("channels=2") != std::string::npos;
  std::cout << "E2E_PROBE h264=" << has_h264 << " aac=" << has_aac
            << " 32k=" << has_32k << " stereo=" << stereo << "\n";

  const bool ok = raw_ok && raw_psnr >= 26.0 && raw_cos >= 0.98 &&
                  raw_motion >= 12.0 && has_h264 && has_aac && has_32k && stereo;
  std::cout << (ok ? "E2E_PASS\n" : "E2E_FAIL\n");
  return ok ? 0 : 7;
}

// P3b .cubin hot-reload gate: I2V before vs after a live cubin swap must be
// bit-identical (cos = 1.0).
int mode_reload(const std::string& model_dir, const std::string& png,
                 const std::string& cubin, const E2eOpts& o) {
  const std::string bytes = read_file_bytes(png);
  H3VideoResidentEngine engine(model_dir, 0, 0, true, 4);
  auto run_once = [&](const std::string& mp4, const std::string& raw) {
    H3VideoParams p;
    p.model_dir = model_dir;
    p.prompt = o.prompt;
    p.out_mp4_path = mp4;
    p.width = o.width;
    p.height = o.height;
    p.frames = o.frames;
    p.steps = o.steps;
    p.seed = o.seed;
    p.fp8 = true;
    p.gpu = 0;
    p.first_frame_bytes = bytes;
    setenv("UMM_H3_VIDEO_DUMP_RAW", raw.c_str(), 1);
    H3VideoTimings tm;
    engine.generate(p, &tm);
    return tm;
  };
  const std::string raw_a = "/tmp/w122-1/reload_a.raw";
  const std::string raw_b = "/tmp/w122-1/reload_b.raw";
  run_once("/tmp/w122-1/reload_a.mp4", raw_a);
  H3VideoKernelReloadResult rr = engine.reload_kernels_cubin(cubin);
  std::cout << "RELOAD committed=" << rr.committed << " sha="
            << rr.sha256.substr(0, 12) << " drain_ms=" << rr.drain_ms
            << " load_ms=" << rr.load_ms << " error=" << rr.error << "\n";
  if (!rr.committed) return 9;
  run_once("/tmp/w122-1/reload_b.mp4", raw_b);

  std::ifstream fa(raw_a, std::ios::binary);
  std::vector<uint8_t> a((std::istreambuf_iterator<char>(fa)),
                         std::istreambuf_iterator<char>());
  std::ifstream fb(raw_b, std::ios::binary);
  std::vector<uint8_t> b((std::istreambuf_iterator<char>(fb)),
                         std::istreambuf_iterator<char>());
  if (a.size() != b.size() || a.empty()) {
    std::cerr << "raw size mismatch " << a.size() << " vs " << b.size() << "\n";
    return 10;
  }
  std::vector<float> af(a.begin(), a.end()), bf(b.begin(), b.end());
  const double c = cosine(af, bf);
  int max_abs = 0;
  for (size_t i = 0; i < a.size(); ++i)
    max_abs = std::max(max_abs, std::abs(int(a[i]) - int(b[i])));
  std::cout << "RELOAD_PARITY cos=" << c << " max_abs_u8=" << max_abs
            << " bytes=" << a.size() << "\n";
  std::remove(raw_a.c_str());
  std::remove(raw_b.c_str());
  const bool ok = c >= 0.999999 && max_abs == 0;
  std::cout << (ok ? "RELOAD_PASS\n" : "RELOAD_FAIL\n");
  return ok ? 0 : 11;
}

// Fail-closed anchor gate: bad hash / empty image must throw.
int mode_anchor(const std::string& model_dir) {
  H3VideoResidentEngine engine(model_dir, 0, 0, true, 4);
  auto expect_throw = [&](const H3VideoParams& p, const std::string& label) {
    try {
      H3VideoTimings tm;
      engine.generate(p, &tm);
      std::cerr << "ANCHOR_FAIL no-throw for " << label << "\n";
      return false;
    } catch (const std::exception& e) {
      std::cout << "ANCHOR_REJECT " << label << ": " << e.what() << "\n";
      return true;
    }
  };
  H3VideoParams bad_hash;
  bad_hash.model_dir = model_dir;
  bad_hash.prompt = "x";
  bad_hash.width = 512;
  bad_hash.height = 288;
  bad_hash.frames = 22;
  bad_hash.steps = 2;
  bad_hash.first_frame_bytes = std::string(16, 'x');
  bad_hash.anchor_explicit = true;
  bad_hash.anchor_sha256 = std::string(64, '0');
  bool ok = expect_throw(bad_hash, "wrong_sha");

  H3VideoParams empty_img;
  empty_img = bad_hash;
  empty_img.first_frame_bytes.clear();
  empty_img.anchor_sha256.clear();
  ok &= expect_throw(empty_img, "empty_image_explicit");

  std::cout << (ok ? "ANCHOR_PASS\n" : "ANCHOR_FAIL\n");
  return ok ? 0 : 8;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0]
              << " encoder|preprocess|dit0|e2e ...\n";
    return 1;
  }
  const std::string mode = argv[1];
  try {
    if (mode == "encoder") {
      if (argc < 5) return 1;
      return mode_encoder(argv[2], argv[3], argv[4]);
    }
    if (mode == "preprocess") {
      if (argc < 6) return 1;
      return mode_preprocess(argv[2], std::atoi(argv[3]), std::atoi(argv[4]),
                             argv[5]);
    }
    if (mode == "dit0") {
      if (argc < 4) return 1;
      const bool fp8 = argc < 5 || std::string(argv[4]) != "bf16";
      return mode_dit0(argv[2], argv[3], fp8);
    }
    if (mode == "anchor") {
      if (argc < 3) return 1;
      return mode_anchor(argv[2]);
    }
    if (mode == "reload") {
      if (argc < 5) return 1;
      E2eOpts o;
      for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--frames") o.frames = std::atoi(next().c_str());
        else if (a == "--size") {
          const std::string s = next();
          const auto x = s.find('x');
          o.width = std::atoi(s.substr(0, x).c_str());
          o.height = std::atoi(s.substr(x + 1).c_str());
        }
        else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
      }
      return mode_reload(argv[2], argv[3], argv[4], o);
    }
    if (mode == "e2e") {
      if (argc < 5) return 1;
      E2eOpts o;
      for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--tp") o.tp = std::atoi(next().c_str());
        else if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--frames") o.frames = std::atoi(next().c_str());
        else if (a == "--size") {
          const std::string s = next();
          const auto x = s.find('x');
          o.width = std::atoi(s.substr(0, x).c_str());
          o.height = std::atoi(s.substr(x + 1).c_str());
        } else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--prompt") o.prompt = next();
        else if (a == "--sha") o.sha = next();
        else if (a == "--embeds") o.embeds_u16 = next();
        else if (a == "--anchor-explicit") o.anchor_explicit = true;
      }
      return mode_e2e(argv[2], argv[3], argv[4], o);
    }
    std::cerr << "mode not yet implemented in this build: " << mode << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 99;
  }
}
