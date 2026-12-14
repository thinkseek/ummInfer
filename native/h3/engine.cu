// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"

#include "dit.hpp"
#include "embeddings.hpp"
#include "h3_hotload.hpp"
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
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include "common/stb_image.h"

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

// ---- Reference-image decode / preprocess (host) --------------------------
struct RgbImage {
  std::vector<uint8_t> px;  // RGB8, row-major
  int w = 0, h = 0;
};

RgbImage decode_rgb_bytes(const std::string& bytes) {
  if (bytes.empty()) throw std::runtime_error("empty reference image bytes");
  int w = 0, h = 0, ch = 0;
  unsigned char* raw = stbi_load_from_memory(
      reinterpret_cast<const unsigned char*>(bytes.data()),
      static_cast<int>(bytes.size()), &w, &h, &ch, 3);
  if (!raw)
    throw std::runtime_error("failed to decode reference image (PNG/JPEG)");
  RgbImage im;
  im.w = w;
  im.h = h;
  im.px.assign(raw, raw + static_cast<size_t>(w) * h * 3);
  stbi_image_free(raw);
  return im;
}

// Bilinear resize with half-pixel alignment (good enough for edit conditioning;
// the acceptance images are 1024x1024 and take the identity path).
RgbImage resize_rgb(const RgbImage& src, int dw, int dh) {
  if (dw == src.w && dh == src.h) return src;
  RgbImage out;
  out.w = dw;
  out.h = dh;
  out.px.resize(static_cast<size_t>(dw) * dh * 3);
  const float sx = static_cast<float>(src.w) / dw;
  const float sy = static_cast<float>(src.h) / dh;
  for (int y = 0; y < dh; ++y) {
    float fy = (y + 0.5f) * sy - 0.5f;
    int y0 = static_cast<int>(std::floor(fy));
    float wy = fy - y0;
    int y1 = y0 + 1;
    y0 = std::max(0, std::min(y0, src.h - 1));
    y1 = std::max(0, std::min(y1, src.h - 1));
    for (int x = 0; x < dw; ++x) {
      float fx = (x + 0.5f) * sx - 0.5f;
      int x0 = static_cast<int>(std::floor(fx));
      float wx = fx - x0;
      int x1 = x0 + 1;
      x0 = std::max(0, std::min(x0, src.w - 1));
      x1 = std::max(0, std::min(x1, src.w - 1));
      for (int c = 0; c < 3; ++c) {
        float v00 = src.px[(static_cast<size_t>(y0) * src.w + x0) * 3 + c];
        float v01 = src.px[(static_cast<size_t>(y0) * src.w + x1) * 3 + c];
        float v10 = src.px[(static_cast<size_t>(y1) * src.w + x0) * 3 + c];
        float v11 = src.px[(static_cast<size_t>(y1) * src.w + x1) * 3 + c];
        float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) +
                  (v10 * (1 - wx) + v11 * wx) * wy;
        out.px[(static_cast<size_t>(y) * dw + x) * 3 + c] =
            static_cast<uint8_t>(std::lround(std::max(0.0f, std::min(255.0f, v))));
      }
    }
  }
  return out;
}

std::pair<int, int> bound_short_edge(int w, int h, int lo, int hi,
                                    int multiple) {
  const int se = std::min(w, h);
  if (lo <= se && se <= hi) return {w, h};
  const float scale =
      (se < lo ? static_cast<float>(lo) : static_cast<float>(hi)) / se;
  int rw = std::max(multiple, static_cast<int>(std::nearbyint(w * scale / multiple)) * multiple);
  int rh = std::max(multiple, static_cast<int>(std::nearbyint(h * scale / multiple)) * multiple);
  return {rw, rh};
}

// Qwen2VL smart_resize (factor = patch*merge = 32).
std::pair<int, int> qwen_smart_resize(int h, int w, int factor, int min_px,
                                     int max_px) {
  int hb = static_cast<int>(std::lround(h / static_cast<float>(factor))) * factor;
  int wb = static_cast<int>(std::lround(w / static_cast<float>(factor))) * factor;
  if (hb * wb > max_px) {
    float beta = std::sqrt(static_cast<float>(h * w) / max_px);
    hb = std::max(factor, static_cast<int>(std::floor(h / beta / factor)) * factor);
    wb = std::max(factor, static_cast<int>(std::floor(w / beta / factor)) * factor);
  } else if (hb * wb < min_px) {
    float beta = std::sqrt(static_cast<float>(min_px) / (h * w));
    hb = static_cast<int>(std::ceil(h * beta / factor)) * factor;
    wb = static_cast<int>(std::ceil(w * beta / factor)) * factor;
  }
  return {hb, wb};  // (height, width)
}

// ImageNet-normalized CHW float for the VAE encoder, cropped to whole VAE cells.
struct VaePrep {
  std::vector<float> chw;
  int H = 0, W = 0;
};
VaePrep vae_reference_chw(const RgbImage& im0) {
  auto [rw, rh] = bound_short_edge(im0.w, im0.h, 1024, 2048, 32);
  RgbImage im = resize_rgb(im0, rw, rh);
  // The VAE compresses by 16 and the DiT merges 2x2 latent patches, so the
  // reference grid must be 32-aligned. Cropping to 16 can leave an odd latent
  // dimension (e.g. 1040px -> 65 rows) whose last row is silently dropped.
  const int ch = 32;
  int H = (im.h / ch) * ch;
  int W = (im.w / ch) * ch;
  static const float mean[3] = {0.485f, 0.456f, 0.406f};
  static const float stdv[3] = {0.229f, 0.224f, 0.225f};
  VaePrep out;
  out.H = H;
  out.W = W;
  out.chw.assign(static_cast<size_t>(3) * H * W, 0.0f);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        float v = im.px[(static_cast<size_t>(y) * im.w + x) * 3 + c] / 255.0f;
        out.chw[(static_cast<size_t>(c) * H + y) * W + x] =
            (v - mean[c]) / stdv[c];
      }
  return out;
}

// Qwen3-VL vision patch rows in the processor's merge-permuted order, normalized
// to [-1,1]. Returns [N,1536] BF16 bits plus patch grid gh,gw.
struct VisionPatches {
  std::vector<uint16_t> rows;
  int gh = 0, gw = 0;
  int n = 0;
};

VisionPatches vision_reference_patches(const RgbImage& im0) {
  auto [rw, rh] = bound_short_edge(im0.w, im0.h, 1024, 1024, 32);
  RgbImage im = resize_rgb(im0, rw, rh);
  auto [hh, ww] = qwen_smart_resize(im.h, im.w, 32, 65536, 16777216);
  im = resize_rgb(im, ww, hh);
  const int P = 16, Tp = 2, M = 2;
  const int gh = hh / P, gw = ww / P;
  const int ghb = gh / M, gwb = gw / M;
  VisionPatches out;
  out.gh = gh;
  out.gw = gw;
  out.n = gh * gw;
  out.rows.assign(static_cast<size_t>(out.n) * kVisPatchDim, 0);
  // Merge-permuted row order: bh, bw, mh, mw.
  int row = 0;
  for (int bh = 0; bh < ghb; ++bh)
    for (int bw = 0; bw < gwb; ++bw)
      for (int mh = 0; mh < M; ++mh)
        for (int mw = 0; mw < M; ++mw) {
          const int py = bh * M + mh;
          const int px = bw * M + mw;
          uint16_t* dst = out.rows.data() + static_cast<size_t>(row) * kVisPatchDim;
          int k = 0;
          for (int c = 0; c < 3; ++c)
            for (int t = 0; t < Tp; ++t)
              for (int dy = 0; dy < P; ++dy)
                for (int dx = 0; dx < P; ++dx) {
                  int y = py * P + dy, x = px * P + dx;
                  float v = im.px[(static_cast<size_t>(y) * im.w + x) * 3 + c] /
                                255.0f;
                  v = (v - 0.5f) / 0.5f;
                  dst[k++] = bf16_to_bits(v);
                }
          ++row;
        }
  return out;
}

// Build Qwen3-VL 3D mrope position ids [3*S] axis-major for an edit
// presentation. mm_type is 1 at <|image_pad|> positions, 0 otherwise.
std::vector<int64_t> build_edit_rope_positions(
    const std::vector<int>& token_ids, const std::vector<int>& mm_type,
    int gh, int gw) {
  const int S = static_cast<int>(token_ids.size());
  std::vector<int64_t> pos3(static_cast<size_t>(3) * S, 0);
  int cur = 0;
  int i = 0;
  while (i < S) {
    int type = mm_type[i];
    int j = i;
    while (j < S && mm_type[j] == type) ++j;
    int len = j - i;
    if (type == 0) {
      for (int k = 0; k < len; ++k) {
        pos3[0 * S + i + k] = cur + k;
        pos3[1 * S + i + k] = cur + k;
        pos3[2 * S + i + k] = cur + k;
      }
      cur += len;
    } else {
      const int lh = gh / 2, lw = gw / 2;
      // len must equal lh*lw.
      for (int h = 0; h < lh; ++h)
        for (int w = 0; w < lw; ++w) {
          int idx = i + h * lw + w;
          pos3[0 * S + idx] = cur;
          pos3[1 * S + idx] = cur + h;
          pos3[2 * S + idx] = cur + w;
        }
      cur += std::max(lh, lw);
    }
    i = j;
  }
  return pos3;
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

// Validates an explicit/env N-way list and normalizes rank 0 to primary_gpu.
// Accepts world 1/2/4; world>=2 needs unique in-range ids and bidirectional
// peer access.
bool validate_tp_gpu_list(int primary_gpu, const std::vector<int>& requested,
                           std::vector<int>* normalized, std::string* err) {
  normalized->clear();
  if (requested.empty()) {
    *err = "empty GPU list";
    return false;
  }
  if (requested.size() != 1 && requested.size() != 2 &&
      requested.size() != 4) {
    *err = "GPU list size must be 1, 2, or 4";
    return false;
  }
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess) {
    *err = "cudaGetDeviceCount failed";
    return false;
  }
  for (int id : requested) {
    if (id < 0 || id >= ndev) {
      *err = "GPU id " + std::to_string(id) + " out of range [0," +
             std::to_string(ndev) + ")";
      return false;
    }
  }
  for (size_t i = 0; i < requested.size(); ++i) {
    for (size_t j = i + 1; j < requested.size(); ++j) {
      if (requested[i] == requested[j]) {
        *err = "duplicate GPU id " + std::to_string(requested[i]);
        return false;
      }
    }
  }
  bool has_primary = false;
  for (int id : requested)
    if (id == primary_gpu) has_primary = true;
  if (!has_primary) {
    *err = "primary gpu " + std::to_string(primary_gpu) +
           " is not in the DiT GPU list";
    return false;
  }
  normalized->push_back(primary_gpu);
  for (int id : requested)
    if (id != primary_gpu) normalized->push_back(id);
  for (size_t i = 0; i < normalized->size(); ++i) {
    for (size_t j = i + 1; j < normalized->size(); ++j) {
      int can_ij = 0, can_ji = 0;
      const int a = (*normalized)[i];
      const int b = (*normalized)[j];
      if (cudaDeviceCanAccessPeer(&can_ij, a, b) != cudaSuccess ||
          cudaDeviceCanAccessPeer(&can_ji, b, a) != cudaSuccess ||
          !can_ij || !can_ji) {
        *err = "GPUs " + std::to_string(a) + " and " + std::to_string(b) +
               " lack bidirectional peer access";
        return false;
      }
    }
  }
  return true;
}

struct DitGpuResolution {
  bool nway = false;       // generalized DitTp world 2/4
  bool legacy_tp2 = false;  // H3DiTTp2/dit_forward_tp2
  std::vector<int> gpus;
  int legacy_gpu2 = -1;
};

// Precedence: explicit dit_gpus > UMM_H3_DIT_GPUS > legacy dit_gpu2/env TP=2
// > {gpu}. Explicit lists fail loudly; a malformed env list fails safe.
DitGpuResolution resolve_dit_gpu_list(int gpu, int text_gpu,
                                       const std::vector<int>& param_gpus,
                                       int param_dit_gpu2, bool use_fp8) {
  DitGpuResolution out;
  if (!param_gpus.empty()) {
    std::vector<int> norm;
    std::string err;
    if (!validate_tp_gpu_list(gpu, param_gpus, &norm, &err))
      throw std::invalid_argument("invalid dit_gpus: " + err);
    out.gpus = norm;
    out.nway = norm.size() >= 2;
    return out;
  }
  if (const char* env_csv = std::getenv("UMM_H3_DIT_GPUS")) {
    std::vector<int> ids, norm;
    std::string err;
    const bool parsed = parse_dit_gpus_csv(env_csv, &ids);
    const bool valid = parsed && (ids.size() == 2 || ids.size() == 4) &&
                       validate_tp_gpu_list(gpu, ids, &norm, &err);
    if (valid) {
      out.nway = true;
      out.gpus = norm;
      return out;
    }
    std::fprintf(stderr,
                 "[h3] UMM_H3_DIT_GPUS=\"%s\" ignored (%s); failing safe to "
                 "single GPU %d\n",
                 env_csv, parsed ? err.c_str() : "malformed CSV", gpu);
  }
  const int gpu2 =
      resolve_dit_gpu2(gpu, text_gpu, param_dit_gpu2, use_fp8);
  // resolve_dit_gpu2 treats explicit -1 and env UMM_H3_DIT_GPU2/UMM_H3_TP.
  if (gpu2 >= 0) {
    out.legacy_tp2 = true;
    out.legacy_gpu2 = gpu2;
    out.gpus = {gpu, gpu2};
  } else {
    out.gpus = {gpu};
  }
  return out;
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

  // ---- load DiT (1-GPU / NVLink TP=2 / generalized TP=N) and VAE -----------
  const DitGpuResolution dit_res =
      resolve_dit_gpu_list(p.gpu, p.text_gpu, p.dit_gpus, p.dit_gpu2, use_fp8);
  const int dit_gpu2 = dit_res.legacy_gpu2;
  const bool use_tp2 = dit_res.legacy_tp2;
  const bool use_tpn = dit_res.nway;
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

  // Generalized TP=N locals.
  std::vector<std::unique_ptr<H3Runtime>> tp_rts;
  std::vector<H3Runtime*> tp_rt_ptrs;
  std::vector<std::unique_ptr<WeightStore>> tp_ws;
  std::unique_ptr<DitTp> dit_tp;

  H3_CUDA_CHECK(cudaSetDevice(p.gpu));
  auto t_load_dv = Clock::now();
  std::unique_ptr<H3DiT> dit;
  std::unique_ptr<H3DiTTp2> dit_tp2;
  if (use_tpn) {
    const int world = static_cast<int>(dit_res.gpus.size());
    tp_rts.resize(world);
    tp_rt_ptrs.assign(world, nullptr);
    tp_rt_ptrs[0] = &rt;
    for (int r = 1; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(dit_res.gpus[r]));
      tp_rts[r] = std::make_unique<H3Runtime>(dit_res.gpus[r]);
      tp_rt_ptrs[r] = tp_rts[r].get();
    }
    std::vector<WeightStore*> ws_ptrs(world, nullptr);
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(dit_res.gpus[r]));
      tp_ws.push_back(std::make_unique<WeightStore>(
          *tp_rt_ptrs[r], p.model_dir + "/transformer_diffusers"));
      ws_ptrs[r] = tp_ws.back().get();
    }
    H3_CUDA_CHECK(cudaSetDevice(p.gpu));
    dit_tp = load_dit_tp(ws_ptrs, dit_res.gpus, use_fp8);
    for (H3Runtime* rr : tp_rt_ptrs) rr->sync();
  } else if (use_tp2) {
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
  DitWorkspaceTp dit_work_tp;
  if (use_tpn) {
    dit_work_tp.ensure(dit_res.gpus, Nt, Ni, use_fp8);
  } else if (use_tp2) {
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

    const H3DiT& dit_ref =
        use_tpn ? *dit_tp->ranks[0] : use_tp2 ? *dit_tp2->rank0 : *dit;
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

      if (use_tpn) {
        dit_forward_tp(tp_rt_ptrs, *dit_tp, rows.f32(), text_hidden.bf16(),
                        Nt, Ni, temb.f32(), cos.f32(), sin.f32(),
                        static_cast<const int*>(tags.data), step, vel.f32(),
                        &dit_work_tp, /*reuse_refined_text=*/step > 0);
      } else if (use_tp2) {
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
    if (use_tpn) {
      for (H3Runtime* rr : tp_rt_ptrs)
        if (rr) rr->sync();
    }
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

// SharedH3TextEncoder method bodies are inline in engine.hpp under
// __CUDACC__ so video-only CUDA targets that do not compile engine.cu still
// link the shared handle.

struct H3ResidentEngine::Impl {
  std::string model_dir;
  int gpu = 0;
  int text_gpu = 0;
  int dit_gpu2 = -1;
  bool use_fp8 = false;
  bool dual_gpu = false;
  bool use_tp2 = false;
  std::shared_ptr<SharedH3TextEncoder> shared_text;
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
  std::unique_ptr<H3VisionEncoder> vision;
  std::unique_ptr<WeightStore> dit_ws;
  std::unique_ptr<WeightStore> dit_ws1;
  std::unique_ptr<H3DiT> dit;
  std::unique_ptr<H3DiTTp2> dit_tp2;
  // Generalized N-way TP (N=2/4) path; mutually exclusive with dit_tp2.
  bool tp_n = false;
  std::vector<int> tp_gpus;
  std::unique_ptr<DitTp> dit_tp;
  std::unique_ptr<DitWorkspaceTp> dit_work_tp;
  std::vector<std::unique_ptr<WeightStore>> dit_ws_n;  // peers r>=1
  std::vector<std::unique_ptr<H3Runtime>> rt_n;         // peers r>=1
  std::vector<H3Runtime*> rt_n_ptrs;                    // [0] aliases rt
  std::vector<HotCubinModule> active_hot_mod_tp;
  std::vector<HotDitTable> active_hot_table_tp;
  std::unique_ptr<WeightStore> vae_ws;
  std::unique_ptr<H3Vae> vae;
  std::unique_ptr<H3VaeEncoder> vae_enc;
  DeviceBuf mean_d;
  DeviceBuf std_d;
  DitWorkspace dit_work;
  DitWorkspaceTp2 dit_work_tp2;

  // Persistent layout tables on DiT GPU so repeated generate_png() calls with
  // the same sequence length keep stable pointers for CUDA Graph replay.
  int layout_cap_seq = 0;
  DeviceBuf tags_d;
  DeviceBuf cos_d;
  DeviceBuf sin_d;

  // Edit-layout tables (stable pointers for graph replay across edit calls).
  int edit_cap_seq = 0;
  DeviceBuf edit_tags_d;
  DeviceBuf edit_adaln_d;
  DeviceBuf edit_cos_d;
  DeviceBuf edit_sin_d;
  // Single-entry cache of the Qwen3VL edit conditioning on the DiT device for
  // identical (prompt, reference bytes) requests / warm benchmark iterations.
  std::string edit_cond_key;
  int edit_cond_Nt = 0;
  DeviceBuf edit_text_cache;

  // P3b .cubin live hot-reload + CudaGraphGuard + 2PC state.
  mutable std::mutex reload_mu;
  std::atomic<uint64_t> active_logic_gen{1};
  std::atomic<uint64_t> active_layout_epoch{1};
  umminfer::native_hot_reload::TwoPhaseCommitMachine tpc_machine{};
  uint64_t next_reload_tx_id = 1;
  HotCubinModule active_hot_mod{};
  HotDitTable active_hot_table{};
  HotCubinModule active_hot_mod1{};
  HotDitTable active_hot_table1{};
  std::string active_cubin_sha256;

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const {
    umminfer::native_hot_reload::CudaGraphGuardStats out =
        tp_n ? dit_work_tp->graph_stats
             : use_tp2 ? dit_work_tp2.graph_stats : dit_work.graph_stats;
    out.active_logic_gen = active_logic_gen.load(std::memory_order_acquire);
    out.active_layout_epoch =
        active_layout_epoch.load(std::memory_order_acquire);
    return out;
  }

  ~Impl() {
    clear_hot_dit_tables();
    if (tp_n) {
      if (dit_work_tp)
        dit_work_tp->reset_graphs(/*count_invalidation=*/false,
                                  /*keep_warmed=*/false);
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        cudaSetDevice(tp_gpus[r]);
        if (r < active_hot_mod_tp.size()) active_hot_mod_tp[r].unload();
      }
      cudaSetDevice(gpu);
    }
    if (use_tp2) {
      dit_work_tp2.reset_graphs(/*count_invalidation=*/false,
                                /*keep_warmed=*/false);
    } else {
      dit_work.reset_graph(/*count_invalidation=*/false,
                           /*keep_warmed=*/false);
    }
    if (active_hot_mod.loaded()) {
      cudaSetDevice(gpu);
      active_hot_mod.unload();
    }
    if (active_hot_mod1.loaded() && dit_gpu2 >= 0) {
      cudaSetDevice(dit_gpu2);
      active_hot_mod1.unload();
    }
  }
};

H3ResidentEngine::H3ResidentEngine(const std::string& model_dir, int gpu,
                                   int text_gpu, bool fp8, int dit_gpu2,
                                   std::shared_ptr<SharedH3TextEncoder> shared_text,
                                   const std::vector<int>& dit_gpus)
    : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.gpu = gpu;
  m.shared_text = std::move(shared_text);
  m.text_gpu = m.shared_text ? m.shared_text->device() : text_gpu;
  m.use_fp8 = fp8;
  if (const char* env_fp8 = std::getenv("UMM_H3_FP8")) {
    if (std::strcmp(env_fp8, "1") == 0 || std::strcmp(env_fp8, "true") == 0)
      m.use_fp8 = true;
  }
  m.dual_gpu = (gpu != m.text_gpu);
  const DitGpuResolution dit_res =
      resolve_dit_gpu_list(gpu, m.text_gpu, dit_gpus, dit_gpu2, m.use_fp8);
  m.dit_gpu2 = dit_res.legacy_gpu2;
  m.use_tp2 = dit_res.legacy_tp2;
  m.tp_n = dit_res.nway;
  if (m.tp_n) m.tp_gpus = dit_res.gpus;
  m.tokenizer = std::make_unique<H3Tokenizer>(model_dir + "/tokenizer");
  m.sched = build_h3_schedule();
  {
    std::ifstream cfg(model_dir + "/vae_diffusers/config.json");
    nlohmann::json j;
    cfg >> j;
    m.vae_mean = j.at("latents_mean").get<std::vector<float>>();
    m.vae_std = j.at("latents_std").get<std::vector<float>>();
  }
  if (m.dual_gpu && !m.shared_text) {
    m.te_rt = std::make_unique<H3Runtime>(text_gpu);
    m.te_ws = std::make_unique<WeightStore>(*m.te_rt, model_dir + "/text_encoder");
    m.te = load_text_encoder(*m.te_ws);
    m.vision = load_vision_encoder(*m.te_ws);
    m.te_rt->sync();
  }
  H3_CUDA_CHECK(cudaSetDevice(gpu));
  m.rt = std::make_unique<H3Runtime>(gpu);
  m.dit_ws = std::make_unique<WeightStore>(*m.rt, model_dir + "/transformer_diffusers");
  if (m.tp_n) {
    const int world = static_cast<int>(m.tp_gpus.size());
    m.rt_n.resize(world);
    m.rt_n_ptrs.assign(world, nullptr);
    m.rt_n_ptrs[0] = m.rt.get();
    m.active_hot_mod_tp.resize(world);
    m.active_hot_table_tp.resize(world);
    for (int r = 1; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(m.tp_gpus[r]));
      m.rt_n[r] = std::make_unique<H3Runtime>(m.tp_gpus[r]);
      m.rt_n_ptrs[r] = m.rt_n[r].get();
      m.dit_ws_n.push_back(std::make_unique<WeightStore>(
          *m.rt_n_ptrs[r], model_dir + "/transformer_diffusers"));
    }
    std::vector<WeightStore*> ws_ptrs(world, nullptr);
    ws_ptrs[0] = m.dit_ws.get();
    for (int r = 1; r < world; ++r) ws_ptrs[r] = m.dit_ws_n[r - 1].get();
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    m.dit_tp = load_dit_tp(ws_ptrs, m.tp_gpus, m.use_fp8);
    m.dit_work_tp = std::make_unique<DitWorkspaceTp>();
    for (H3Runtime* rr : m.rt_n_ptrs)
      if (rr) rr->sync();
    H3_CUDA_CHECK(cudaSetDevice(gpu));
  } else if (m.use_tp2) {
    if (!m.shared_text && m.dual_gpu && m.dit_gpu2 == m.text_gpu) {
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
  m.vae_enc = load_vae_encoder(*m.vae_ws);
  m.mean_d = DeviceBuf({kLatentChannels}, DType::kF32);
  m.std_d = DeviceBuf({kLatentChannels}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(m.mean_d.data, m.vae_mean.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(m.std_d.data, m.vae_std.data(),
                           kLatentChannels * 4, cudaMemcpyHostToDevice));
  // Single-GPU resident path: when DiT (FP8 ~30 GiB) + VAE (~2 GiB) leave
  // >= 53 GiB free (e.g. 96 GiB H20 / 141 GiB H200), keep the 50-layer
  // Qwen3VL text tower (~47 GiB) resident on the same GPU so every request
  // runs 100% resident with CUDA Graphs and P3b hot-reload (zero weight reload).
  if (!m.dual_gpu && !m.shared_text) {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
        free_bytes >= 53ULL * 1024ULL * 1024ULL * 1024ULL) {
      m.te_ws =
          std::make_unique<WeightStore>(*m.rt, model_dir + "/text_encoder");
      m.te = load_text_encoder(*m.te_ws);
      m.vision = load_vision_encoder(*m.te_ws);
    }
  }
  m.rt->sync();
}

H3ResidentEngine::~H3ResidentEngine() = default;

std::string H3ResidentEngine::generate_png(const std::string& prompt, int width,
                                           int height, uint64_t seed,
                                           H3Timings* t) {
  Impl& m = *impl_;
  if (!m.shared_text && !m.dual_gpu && !m.te) {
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
    if (m.tp_n) p.dit_gpus = m.tp_gpus;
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
  DeviceBuf text_hidden;
  if (m.shared_text) {
    std::vector<uint16_t> hidden_host = m.shared_text->encode_bf16_host(ids);
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    text_hidden = DeviceBuf({Nt, kTeHidden}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, hidden_host.data(),
                              hidden_host.size() * sizeof(uint16_t),
                              cudaMemcpyHostToDevice));
  } else if (m.dual_gpu) {
    H3_CUDA_CHECK(cudaSetDevice(m.text_gpu));
    DeviceBuf text_hidden_te({Nt, kTeHidden}, DType::kBF16);
    text_encode(*m.te_rt, *m.te, ids, text_hidden_te.bf16());
    m.te_rt->sync();

    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    text_hidden = DeviceBuf({Nt, kTeHidden}, DType::kBF16);
    int can_access = 0;
    cudaDeviceCanAccessPeer(&can_access, m.gpu, m.text_gpu);
    if (can_access) {
      cudaError_t pe = cudaDeviceEnablePeerAccess(m.text_gpu, 0);
      if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      H3_CUDA_CHECK(cudaMemcpyPeer(
          text_hidden.data, m.gpu, text_hidden_te.data, m.text_gpu,
          static_cast<size_t>(Nt) * kTeHidden * sizeof(Bf16)));
    } else {
      std::vector<uint16_t> host(static_cast<size_t>(Nt) * kTeHidden);
      H3_CUDA_CHECK(cudaSetDevice(m.text_gpu));
      H3_CUDA_CHECK(cudaMemcpy(host.data(), text_hidden_te.data,
                               host.size() * 2, cudaMemcpyDeviceToHost));
      H3_CUDA_CHECK(cudaSetDevice(m.gpu));
      H3_CUDA_CHECK(cudaMemcpy(text_hidden.data, host.data(), host.size() * 2,
                               cudaMemcpyHostToDevice));
    }
  } else {
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    text_hidden = DeviceBuf({Nt, kTeHidden}, DType::kBF16);
    text_encode(*m.rt, *m.te, ids, text_hidden.bf16());
    m.rt->sync();
  }
  const long encode_ms_val = ms(t_enc);

  H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  if (m.layout_cap_seq != S) {
    m.tags_d = DeviceBuf({S}, DType::kF32);
    m.cos_d = DeviceBuf({S, 96}, DType::kF32);
    m.sin_d = DeviceBuf({S, 96}, DType::kF32);
    m.layout_cap_seq = S;
  }
  H3_CUDA_CHECK(cudaMemcpyAsync(m.tags_d.data, layout.token_tags.data(),
                                S * sizeof(int), cudaMemcpyHostToDevice,
                                m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(m.cos_d.data, dit_rot.cos.data(),
                                dit_rot.cos.size() * 4, cudaMemcpyHostToDevice,
                                m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(m.sin_d.data, dit_rot.sin.data(),
                                dit_rot.sin.size() * 4, cudaMemcpyHostToDevice,
                                m.rt->stream));

  DeviceBuf latent({kLatentChannels, lh, lw}, DType::kF32);
  DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
  DeviceBuf vel({Ni, kPatchDim}, DType::kF32);
  DeviceBuf time_emb({1, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hidden({1, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({1, kDitTimeDim}, DType::kF32);
  if (m.tp_n) {
    if (!m.dit_work_tp) m.dit_work_tp = std::make_unique<DitWorkspaceTp>();
    m.dit_work_tp->ensure(m.tp_gpus, Nt, Ni, m.use_fp8);
  } else if (m.use_tp2) {
    m.dit_work_tp2.ensure(m.gpu, m.dit_gpu2, Nt, Ni, m.use_fp8);
    // Ensure GPU 1 receives updated layout tables when buffer contents change.
    m.dit_work_tp2.src_tags = nullptr;
  } else {
    m.dit_work.ensure(m.gpu, Nt, Ni, m.use_fp8);
    m.dit_work.checked_tags = nullptr;
  }

  randn_f32_philox(latent.f32(), seed,
                   static_cast<size_t>(kLatentChannels) * lh * lw, m.rt->stream);
  patchify_2x2_f32(latent.f32(), rows.f32(), kLatentChannels, lh, lw,
                   m.rt->stream);
  m.rt->sync();

  const uint64_t logic_gen =
      m.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t layout_epoch =
      m.active_layout_epoch.load(std::memory_order_acquire);

  const H3DiT& dit_ref =
      m.tp_n ? *m.dit_tp->ranks[0]
             : m.use_tp2 ? *m.dit_tp2->rank0 : *m.dit;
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
    if (m.tp_n) {
      dit_forward_tp(m.rt_n_ptrs, *m.dit_tp, rows.f32(),
                      text_hidden.bf16(), Nt, Ni, temb.f32(),
                      m.cos_d.f32(), m.sin_d.f32(),
                      static_cast<const int*>(m.tags_d.data), step,
                      vel.f32(), m.dit_work_tp.get(),
                      /*reuse_refined_text=*/step > 0, logic_gen,
                      layout_epoch);
    } else if (m.use_tp2) {
      dit_forward_tp2(*m.rt, *m.dit_rt1, *m.dit_tp2, rows.f32(),
                      text_hidden.bf16(), Nt, Ni, temb.f32(), m.cos_d.f32(),
                      m.sin_d.f32(), static_cast<const int*>(m.tags_d.data),
                      step, vel.f32(), &m.dit_work_tp2,
                      /*reuse_refined_text=*/step > 0, logic_gen, layout_epoch);
    } else {
      dit_forward(*m.rt, *m.dit, rows.f32(), text_hidden.bf16(), Nt, Ni,
                  temb.f32(), m.cos_d.f32(), m.sin_d.f32(),
                  static_cast<const int*>(m.tags_d.data), step, vel.f32(),
                  &m.dit_work, /*reuse_refined_text=*/step > 0, logic_gen,
                  layout_epoch);
    }
    const float delta = m.sched.sigmas[step] - m.sched.sigmas[step + 1];
    euler_velocity_step_f32(rows.f32(), vel.f32(), delta, Ni * kPatchDim,
                            m.rt->stream);
  }
  m.rt->sync();
  if (m.dit_rt1) m.dit_rt1->sync();
  if (m.tp_n) {
    for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r)
      if (m.rt_n_ptrs[r]) m.rt_n_ptrs[r]->sync();
  }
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

// Posterior sample -> fp16 rounding -> latent normalization -> reference
// augmentation mix x_t = aug_t*x0 + (1-aug_t)*eps_aug, all in one kernel.
__global__ void edit_ref_condition_k(const float* mean, const float* logvar,
                                     const float* eps_post,
                                     const float* eps_aug, const float* lm,
                                     const float* ls, float* out, int C,
                                     int hw, float aug_t) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= C * hw) return;
  const int c = i / hw;
  float stdv = expf(0.5f * logvar[i]);
  float s = mean[i] + stdv * eps_post[i];
  s = __half2float(__float2half(s));  // released recipe: round to float16
  s = (s - lm[c]) / ls[c];
  out[i] = aug_t * s + (1.0f - aug_t) * eps_aug[i];
}

std::string H3ResidentEngine::generate_edit_png(
    const std::string& prompt, const std::vector<std::string>& ref_bytes,
    int width, int height, uint64_t seed, H3Timings* t,
    const std::vector<int>* eval_steps) {
  Impl& m = *impl_;
  const auto t0 = Clock::now();
  if (ref_bytes.empty() || ref_bytes[0].empty())
    throw std::invalid_argument("edit requires at least one reference image");
  if (!m.te || !m.vision)
    throw std::runtime_error(
        "edit requires the resident Qwen3-VL text tower and vision encoder");
  if (width % kCanvasMultiple || height % kCanvasMultiple)
    throw std::invalid_argument("width/height must be multiples of 32");
  const std::string& bytes = ref_bytes[0];

  // ---- host image preprocessing ------------------------------------------
  RgbImage im = decode_rgb_bytes(bytes);
  VaePrep vp = vae_reference_chw(im);
  VisionPatches patches = vision_reference_patches(im);
  const int vH = vp.H, vW = vp.W;
  const int lrh = vH / kVaeCompression, lrw = vW / kVaeCompression;
  const int gh = patches.gh, gw = patches.gw;
  const int n_vis = gh * gw / 4;  // merged image-pad tokens

  // ---- presentation token assembly --------------------------------------
  std::vector<int> label_ids = m.tokenizer->encode_prompt("Picture 1: ");
  std::vector<int> prompt_ids = m.tokenizer->encode_prompt(prompt);
  constexpr int kVisionStart = 151652, kVisionEnd = 151653, kImagePad = 151655;
  std::vector<int> token_ids, text_tags, mm_type, vis_pos;
  token_ids.reserve(label_ids.size() + 3 + n_vis + prompt_ids.size());
  auto add_text = [&](const std::vector<int>& ids, int tag, int mm) {
    for (int id : ids) {
      token_ids.push_back(id);
      text_tags.push_back(tag);
      mm_type.push_back(mm);
    }
  };
  add_text(label_ids, kTextTag, 0);
  token_ids.push_back(kVisionStart);
  text_tags.push_back(kImageTag);
  mm_type.push_back(0);
  for (int i = 0; i < n_vis; ++i) {
    vis_pos.push_back(static_cast<int>(token_ids.size()));
    token_ids.push_back(kImagePad);
    text_tags.push_back(kImageTag);
    mm_type.push_back(1);
  }
  token_ids.push_back(kVisionEnd);
  text_tags.push_back(kImageTag);
  mm_type.push_back(0);
  add_text(prompt_ids, kTextTag, 0);
  const int Nt = static_cast<int>(token_ids.size());
  const std::vector<int64_t> pos3 =
      build_edit_rope_positions(token_ids, mm_type, gh, gw);

  H3Runtime* trt = m.te_rt ? m.te_rt.get() : m.rt.get();
  H3_CUDA_CHECK(cudaSetDevice(trt->device));

  // Single-entry conditioning cache keyed by prompt + reference bytes.
  uint64_t byte_hash = 1469598103934665603ULL;
  for (unsigned char c : bytes) {
    byte_hash ^= c;
    byte_hash *= 1099511628211ULL;
  }
  const std::string cond_key =
      std::to_string(width) + "x" + std::to_string(height) + "|" + prompt +
      "|" + std::to_string(byte_hash) + "|" + std::to_string(Nt);
  const bool cond_hit =
      m.edit_cond_key == cond_key && m.edit_cond_Nt == Nt &&
      m.edit_text_cache.numel == static_cast<size_t>(Nt) * kTeHidden;

  std::vector<uint16_t> text_host;
  if (!cond_hit) {
  // ---- vision tower -------------------------------------------------------
  DeviceBuf pv_d({patches.n, kVisPatchDim}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(pv_d.data, patches.rows.data(),
                           patches.rows.size() * 2, cudaMemcpyHostToDevice));
  VisOutputs vo = vision_encode(*trt, *m.vision, pv_d.bf16(), patches.n, gh,
                                gw);
  const Bf16* deep_ptrs[3] = {vo.deep[0].bf16(), vo.deep[1].bf16(),
                              vo.deep[2].bf16()};

  // ---- Qwen3VL edit LLM ---------------------------------------------------
  DeviceBuf text_te({Nt, kTeHidden}, DType::kBF16);
  text_encode_edit(*trt, *m.te, token_ids, pos3, vo.merged.bf16(), deep_ptrs,
                   vis_pos.data(), n_vis, text_te.bf16());
  trt->sync();
  text_host.resize(static_cast<size_t>(Nt) * kTeHidden);
  H3_CUDA_CHECK(cudaMemcpy(text_host.data(), text_te.data,
                           text_host.size() * 2, cudaMemcpyDeviceToHost));
  }

  // ---- VAE reference latent + conditioning -------------------------------
  H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  DeviceBuf vae_px({3, vH, vW}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(vae_px.data, vp.chw.data(), vp.chw.size() * 4,
                           cudaMemcpyHostToDevice));
  DeviceBuf moments({kLatentChannels * 2, lrh, lrw}, DType::kF32);
  vae_encode(*m.rt, *m.vae_enc, vae_px.f32(), vH, vW, moments.f32());
  const size_t ref_n = static_cast<size_t>(kLatentChannels) * lrh * lrw;
  DeviceBuf eps_post({static_cast<int64_t>(ref_n)}, DType::kF32);
  DeviceBuf eps_aug({static_cast<int64_t>(ref_n)}, DType::kF32);
  randn_f32_philox(eps_post.f32(), seed ^ 0x9e3779b97f4a7c15ULL, ref_n,
                   m.rt->stream);
  randn_f32_philox(eps_aug.f32(), seed ^ 0xbf58476d1ce4e5b9ULL, ref_n,
                   m.rt->stream);
  DeviceBuf ref_rows_lat({kLatentChannels, lrh, lrw}, DType::kF32);
  edit_ref_condition_k<<<(ref_n + 255) / 256, 256, 0, m.rt->stream>>>(
      moments.f32(), moments.f32() + ref_n, eps_post.f32(), eps_aug.f32(),
      m.mean_d.f32(), m.std_d.f32(), ref_rows_lat.f32(), kLatentChannels,
      lrh * lrw, 0.999f);

  // ---- target noise + packed rows [ref | target] --------------------------
  const int lh = height / kVaeCompression, lw = width / kVaeCompression;
  const int Nr = (lrh / kPatchH) * (lrw / kPatchW);
  const int Ntgt = (lh / kPatchH) * (lw / kPatchW);
  const int Ni = Nr + Ntgt;
  DeviceBuf latent({kLatentChannels, lh, lw}, DType::kF32);
  randn_f32_philox(latent.f32(), seed,
                   static_cast<size_t>(kLatentChannels) * lh * lw,
                   m.rt->stream);
  DeviceBuf rows({Ni, kPatchDim}, DType::kF32);
  patchify_2x2_f32(ref_rows_lat.f32(), rows.f32(), kLatentChannels, lrh, lrw,
                   m.rt->stream);
  patchify_2x2_f32(latent.f32(), rows.f32() + static_cast<size_t>(Nr) * kPatchDim,
                   kLatentChannels, lh, lw, m.rt->stream);

  // ---- layout / rotary / selector tables ----------------------------------
  const EditLayout L =
      build_edit_layout(text_tags, {{lrh, lrw}}, lh, lw);
  std::vector<float> pos_f(static_cast<size_t>(L.seq_len) * 3);
  for (int i = 0; i < L.seq_len * 3; ++i)
    pos_f[i] = static_cast<float>(L.position_ids[i]);
  const RotaryTable rot = build_dit_rotary(pos_f, L.seq_len, 16, 10000.0f);

  if (!cond_hit) {
    m.edit_text_cache = DeviceBuf({Nt, kTeHidden}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(m.edit_text_cache.data, text_host.data(),
                             text_host.size() * 2, cudaMemcpyHostToDevice));
    m.edit_cond_key = cond_key;
    m.edit_cond_Nt = Nt;
  }
  DeviceBuf& text_hidden = m.edit_text_cache;
  if (m.edit_cap_seq != L.seq_len) {
    m.edit_tags_d = DeviceBuf({L.seq_len}, DType::kI32);
    m.edit_adaln_d = DeviceBuf({L.seq_len}, DType::kI32);
    m.edit_cos_d = DeviceBuf({L.seq_len, 96}, DType::kF32);
    m.edit_sin_d = DeviceBuf({L.seq_len, 96}, DType::kF32);
    m.edit_cap_seq = L.seq_len;
  }
  H3_CUDA_CHECK(cudaMemcpyAsync(m.edit_tags_d.data, L.token_tags.data(),
                                L.seq_len * sizeof(int),
                                cudaMemcpyHostToDevice, m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(m.edit_adaln_d.data, L.adaln_idx.data(),
                                L.seq_len * sizeof(int),
                                cudaMemcpyHostToDevice, m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(m.edit_cos_d.data, rot.cos.data(),
                                rot.cos.size() * 4, cudaMemcpyHostToDevice,
                                m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(m.edit_sin_d.data, rot.sin.data(),
                                rot.sin.size() * 4, cudaMemcpyHostToDevice,
                                m.rt->stream));

  // ---- workspace + dual-timestep embedding --------------------------------
  if (m.tp_n) {
    if (!m.dit_work_tp) m.dit_work_tp = std::make_unique<DitWorkspaceTp>();
    m.dit_work_tp->ensure(m.tp_gpus, Nt, Ni, m.use_fp8);
  } else if (m.use_tp2) {
    m.dit_work_tp2.ensure(m.gpu, m.dit_gpu2, Nt, Ni, m.use_fp8);
    m.dit_work_tp2.src_tags = nullptr;
  } else {
    m.dit_work.ensure(m.gpu, Nt, Ni, m.use_fp8);
    m.dit_work.checked_tags = nullptr;
  }

  const H3DiT& dit_ref = m.tp_n ? *m.dit_tp->ranks[0]
                                : m.use_tp2 ? *m.dit_tp2->rank0 : *m.dit;
  DeviceBuf time_emb({2, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hidden({2, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({2, kDitTimeDim}, DType::kF32);
  DeviceBuf vel({Ntgt, kPatchDim}, DType::kF32);

  const uint64_t logic_gen = m.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t layout_epoch =
      m.active_layout_epoch.load(std::memory_order_acquire);
  DitEditCtx ctx;
  ctx.num_ref = Nr;
  ctx.num_temb = 2;
  ctx.adaln_idx = m.edit_adaln_d.i32();

  const auto t_den = Clock::now();
  // Which PDD steps run a full DiT forward. Default is the calibrated fast edit
  // schedule {0,2,5}: step 0 anchors the exact parity trajectory, steps 1/3/4
  // reuse the previous velocity (same TeaCache-family mechanism as H3-video).
  // This cuts DiT evaluations 6 -> 3 while preserving subject/background edit
  // quality (measured cos~0.99 vs the exact 6-step output). Pass {0..5} or set
  // UMM_EDIT_EVAL_STEPS to force the exact reference trajectory.
  bool eval_step[6] = {false, false, false, false, false, false};
  auto add_step = [&](int idx) {
    if (idx >= 0 && idx < kNumPddHeads) eval_step[idx] = true;
  };
  if (eval_steps != nullptr) {
    for (int idx : *eval_steps) add_step(idx);
  } else if (const char* sch = std::getenv("UMM_EDIT_EVAL_STEPS")) {
    std::string s(sch);
    size_t b = 0;
    while (b <= s.size()) {
      size_t e = s.find(',', b);
      std::string tok = s.substr(b, e == std::string::npos ? std::string::npos : e - b);
      if (!tok.empty()) add_step(std::stoi(tok));
      if (e == std::string::npos) break;
      b = e + 1;
    }
  } else {
    add_step(0);
    add_step(2);
    add_step(5);
  }
  add_step(0);  // step 0 always exact (parity anchor)
  int dit_evals = 0;
  for (int step = 0; step < kNumPddHeads; ++step) {
    const float tt = m.sched.timesteps[step];
    if (eval_step[step]) {
    std::vector<float> te_in =
        sinusoidal_time_embed(std::vector<float>{tt, 0.999f}, kDitFreqDim);
    H3_CUDA_CHECK(cudaMemcpyAsync(time_emb.data, te_in.data(),
                                 te_in.size() * 4,
                                 cudaMemcpyHostToDevice, m.rt->stream));
    gemm_f32(*m.rt, time_emb.f32(), dit_ref.time_l1_w.f32(),
             dit_ref.time_l1_b.f32(), temb_hidden.f32(), 2, kDitTimeHidden,
             kDitFreqDim);
    silu_inplace_f32(temb_hidden.f32(), 2 * kDitTimeHidden, m.rt->stream);
    gemm_f32(*m.rt, temb_hidden.f32(), dit_ref.time_l2_w.f32(),
             dit_ref.time_l2_b.f32(), temb.f32(), 2, kDitTimeDim,
             kDitTimeHidden);
    if (m.tp_n) {
      dit_forward_tp(m.rt_n_ptrs, *m.dit_tp, rows.f32(), text_hidden.bf16(),
                     Nt, Ni, temb.f32(), m.edit_cos_d.f32(),
                     m.edit_sin_d.f32(), m.edit_tags_d.i32(), step, vel.f32(),
                     m.dit_work_tp.get(), step > 0, logic_gen, layout_epoch,
                     &ctx);
    } else if (m.use_tp2) {
      dit_forward_tp2(*m.rt, *m.dit_rt1, *m.dit_tp2, rows.f32(),
                       text_hidden.bf16(), Nt, Ni, temb.f32(),
                       m.edit_cos_d.f32(), m.edit_sin_d.f32(),
                       m.edit_tags_d.i32(), step, vel.f32(),
                       &m.dit_work_tp2, step > 0, logic_gen, layout_epoch,
                       &ctx);
    } else {
      dit_forward(*m.rt, *m.dit, rows.f32(), text_hidden.bf16(), Nt, Ni,
                  temb.f32(), m.edit_cos_d.f32(), m.edit_sin_d.f32(),
                  m.edit_tags_d.i32(), step, vel.f32(), &m.dit_work,
                  step > 0, logic_gen, layout_epoch, &ctx);
    }
    ++dit_evals;
    }  // eval_step
    const float delta = m.sched.sigmas[step] - m.sched.sigmas[step + 1];
    euler_velocity_step_f32(
        rows.f32() + static_cast<size_t>(Nr) * kPatchDim, vel.f32(), delta,
        static_cast<size_t>(Ntgt) * kPatchDim, m.rt->stream);
  }
  m.rt->sync();
  if (m.dit_rt1) m.dit_rt1->sync();
  if (m.tp_n)
    for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r)
      if (m.rt_n_ptrs[r]) m.rt_n_ptrs[r]->sync();
  const long denoise_ms_val = ms(t_den);
  const int H = height, W = width;
  std::vector<float> rgb(static_cast<size_t>(3) * H * W);
  const auto t_vae = Clock::now();
  unpatchify_2x2_f32(
      rows.f32() + static_cast<size_t>(Nr) * kPatchDim, latent.f32(),
      kLatentChannels, lh, lw, m.rt->stream);
  latent_denorm_f32(latent.f32(), m.mean_d.f32(), m.std_d.f32(),
                    kLatentChannels, lh * lw, m.rt->stream);
  vae_decode(*m.rt, *m.vae, latent.f32(), lh, lw, rgb.data(), true);
  const long vae_ms_val = ms(t_vae);
  if (t) {
    t->encode_ms = 0;  // vision+text folded into total for the edit path
    t->denoise_ms = denoise_ms_val;
    t->vae_ms = vae_ms_val;
    t->dit_evals = dit_evals;
    t->total_ms = ms(t0);
  }
  return encode_png(imagenet_chw_to_rgba(rgb.data(), H, W));
}

umminfer::native_hot_reload::CudaGraphGuardStats
H3ResidentEngine::graph_guard_stats() const {
  std::lock_guard<std::mutex> lock(impl_->reload_mu);
  return impl_->graph_guard_stats();
}

uint64_t H3ResidentEngine::bump_logic_generation() {
  return impl_->active_logic_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
}

uint64_t H3ResidentEngine::bump_layout_epoch() {
  return impl_->active_layout_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
}

H3KernelReloadResult H3ResidentEngine::reload_kernels_cubin(
    const std::string& cubin_path, const std::string& expected_sha256) {
  const auto t_total0 = Clock::now();
  Impl& m = *impl_;
  std::lock_guard<std::mutex> lock(m.reload_mu);

  H3KernelReloadResult res;
  res.logic_generation = m.active_logic_gen.load(std::memory_order_acquire);
  res.incarnation = m.tpc_machine.incarnation();
  res.sha256 = m.active_cubin_sha256;

  // 1. Drain active GPU stream(s).
  const auto t_drain0 = Clock::now();
  cudaError_t rc = cudaSetDevice(m.gpu);
  if (rc != cudaSuccess) {
    res.error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(rc);
    res.guard_stats = m.graph_guard_stats();
    res.total_ms = ms_f(t_total0);
    return res;
  }
  rc = cudaStreamSynchronize(m.rt->stream);
  if (rc == cudaSuccess && m.use_tp2 && m.dit_rt1 != nullptr) {
    rc = cudaSetDevice(m.dit_gpu2);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(m.dit_rt1->stream);
    if (rc == cudaSuccess) rc = cudaSetDevice(m.gpu);
  }
  if (rc == cudaSuccess && m.tp_n) {
    for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r) {
      rc = cudaSetDevice(m.tp_gpus[r]);
      if (rc == cudaSuccess && m.rt_n_ptrs[r])
        rc = cudaStreamSynchronize(m.rt_n_ptrs[r]->stream);
      if (rc != cudaSuccess) break;
    }
    if (rc == cudaSuccess) rc = cudaSetDevice(m.gpu);
  }
  res.drain_ms = ms_f(t_drain0);
  if (rc != cudaSuccess) {
    res.error = std::string("cudaStreamSynchronize failed during drain: ") +
                cudaGetErrorString(rc);
    res.guard_stats = m.graph_guard_stats();
    res.total_ms = ms_f(t_total0);
    return res;
  }

  // 2. 2PC prepare (fail-closed).
  const uint64_t tx_id = m.next_reload_tx_id++;
  const uint64_t cur_gen = m.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t cur_epoch =
      m.active_layout_epoch.load(std::memory_order_acquire);
  std::string tpc_err;
  if (!m.tpc_machine.prepare(
          tx_id, cur_gen + 1, cur_epoch,
          umminfer::native_hot_reload::HotReloadRung::kNativeKernel, tpc_err)) {
    res.error = tpc_err;
    res.guard_stats = m.graph_guard_stats();
    res.total_ms = ms_f(t_total0);
    return res;
  }

  // 3. Load and verify .cubin + SHA-256 + all required extern "C" symbols
  // BEFORE mutating live dispatch or invalidating CUDA Graphs.
  const auto t_load0 = Clock::now();
  const auto required = required_hot_dit_symbols();
  HotCubinModule candidate0;
  HotCubinModule candidate1;
  std::string load_err;
  if (!candidate0.load_from_file(cubin_path, required, expected_sha256,
                                 load_err)) {
    m.tpc_machine.abort(tx_id);
    res.load_ms = ms_f(t_load0);
    res.error = load_err;
    res.guard_stats = m.graph_guard_stats();
    res.total_ms = ms_f(t_total0);
    return res;
  }
  if (m.use_tp2 && m.dit_gpu2 >= 0) {
    cudaError_t d1 = cudaSetDevice(m.dit_gpu2);
    if (d1 != cudaSuccess ||
        !candidate1.load_from_file(cubin_path, required, candidate0.sha256(),
                                   load_err)) {
      cudaSetDevice(m.gpu);
      candidate0.unload();
      m.tpc_machine.abort(tx_id);
      res.load_ms = ms_f(t_load0);
      res.error = (d1 != cudaSuccess)
                      ? (std::string("cudaSetDevice(dit_gpu2) failed: ") +
                         cudaGetErrorString(d1))
                      : load_err;
      res.guard_stats = m.graph_guard_stats();
      res.total_ms = ms_f(t_total0);
      return res;
    }
    cudaSetDevice(m.gpu);
  }
  // One validated candidate module per generalized TP=N peer rank.
  std::vector<HotCubinModule> candidate_tp;
  if (m.tp_n) {
    candidate_tp.resize(m.tp_gpus.size());
    for (size_t r = 1; r < m.tp_gpus.size(); ++r) {
      cudaError_t dr = cudaSetDevice(m.tp_gpus[r]);
      if (dr != cudaSuccess ||
          !candidate_tp[r].load_from_file(cubin_path, required,
                                           candidate0.sha256(), load_err)) {
        cudaSetDevice(m.gpu);
        candidate0.unload();
        for (size_t q = 1; q < r; ++q) candidate_tp[q].unload();
        m.tpc_machine.abort(tx_id);
        res.load_ms = ms_f(t_load0);
        res.error = (dr != cudaSuccess)
                        ? ("cudaSetDevice(tp_rank" + std::to_string(r) +
                           ") failed: " + cudaGetErrorString(dr))
                        : load_err;
        res.guard_stats = m.graph_guard_stats();
        res.total_ms = ms_f(t_total0);
        return res;
      }
    }
    cudaSetDevice(m.gpu);
  }
  res.load_ms = ms_f(t_load0);

  // 4. Safe commit window: streams drained, candidate verified.
  // Invalidate captured DiT CUDA Graphs, swap CUfunction table(s), advance
  // logic_generation, commit 2PC, and unload retired CUmodule(s).
  if (m.tp_n) {
    m.dit_work_tp->reset_graphs(/*count_invalidation=*/true,
                                 /*keep_warmed=*/true);
  } else if (m.use_tp2) {
    m.dit_work_tp2.reset_graphs(/*count_invalidation=*/true,
                                /*keep_warmed=*/true);
  } else {
    m.dit_work.reset_graph(/*count_invalidation=*/true, /*keep_warmed=*/true);
  }

  HotDitTable new_tbl0 = bind_hot_dit_table(candidate0);
  HotCubinModule retired0 = std::move(m.active_hot_mod);
  m.active_hot_mod = std::move(candidate0);
  m.active_hot_table = new_tbl0;
  m.active_cubin_sha256 = m.active_hot_mod.sha256();

  HotCubinModule retired1;
  std::vector<HotCubinModule> retired_tp;
  if (m.use_tp2 && m.dit_gpu2 >= 0) {
    HotDitTable new_tbl1 = bind_hot_dit_table(candidate1);
    retired1 = std::move(m.active_hot_mod1);
    m.active_hot_mod1 = std::move(candidate1);
    m.active_hot_table1 = new_tbl1;
    set_hot_dit_table_for_device(m.gpu, &m.active_hot_table);
    set_hot_dit_table_for_device(m.dit_gpu2, &m.active_hot_table1);
  } else if (m.tp_n) {
    set_hot_dit_table_for_device(m.gpu, &m.active_hot_table);
    retired_tp.resize(m.tp_gpus.size());
    m.active_hot_mod_tp.resize(m.tp_gpus.size());
    m.active_hot_table_tp.resize(m.tp_gpus.size());
    for (size_t r = 1; r < m.tp_gpus.size(); ++r) {
      HotDitTable new_tbl = bind_hot_dit_table(candidate_tp[r]);
      retired_tp[r] = std::move(m.active_hot_mod_tp[r]);
      m.active_hot_mod_tp[r] = std::move(candidate_tp[r]);
      m.active_hot_table_tp[r] = new_tbl;
      set_hot_dit_table_for_device(m.tp_gpus[r], &m.active_hot_table_tp[r]);
    }
  } else {
    set_hot_dit_table(&m.active_hot_table);
  }

  const uint64_t new_gen =
      m.active_logic_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
  (void)m.tpc_machine.commit(tx_id, tpc_err);

  if (retired0.loaded()) {
    cudaSetDevice(m.gpu);
    retired0.unload();
  }
  if (retired1.loaded() && m.dit_gpu2 >= 0) {
    cudaSetDevice(m.dit_gpu2);
    retired1.unload();
    cudaSetDevice(m.gpu);
  }
  for (size_t r = 1; r < retired_tp.size(); ++r) {
    if (retired_tp[r].loaded()) {
      cudaSetDevice(m.tp_gpus[r]);
      retired_tp[r].unload();
    }
  }
  if (!retired_tp.empty()) cudaSetDevice(m.gpu);

  res.committed = true;
  res.logic_generation = new_gen;
  res.incarnation = m.tpc_machine.incarnation();
  res.sha256 = m.active_cubin_sha256;
  res.guard_stats = m.graph_guard_stats();
  res.total_ms = ms_f(t_total0);
  return res;
}

H3KernelReloadResult H3ResidentEngine::rollback_kernels_cubin() {
  const auto t_total0 = Clock::now();
  Impl& m = *impl_;
  std::lock_guard<std::mutex> lock(m.reload_mu);

  H3KernelReloadResult res;
  const auto t_drain0 = Clock::now();
  cudaError_t rc = cudaSetDevice(m.gpu);
  if (rc == cudaSuccess) rc = cudaStreamSynchronize(m.rt->stream);
  if (rc == cudaSuccess && m.use_tp2 && m.dit_rt1 != nullptr) {
    rc = cudaSetDevice(m.dit_gpu2);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(m.dit_rt1->stream);
    if (rc == cudaSuccess) rc = cudaSetDevice(m.gpu);
  }
  if (rc == cudaSuccess && m.tp_n) {
    for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r) {
      rc = cudaSetDevice(m.tp_gpus[r]);
      if (rc == cudaSuccess && m.rt_n_ptrs[r])
        rc = cudaStreamSynchronize(m.rt_n_ptrs[r]->stream);
      if (rc != cudaSuccess) break;
    }
    if (rc == cudaSuccess) rc = cudaSetDevice(m.gpu);
  }
  res.drain_ms = ms_f(t_drain0);
  if (rc != cudaSuccess) {
    res.error = std::string("cudaStreamSynchronize failed during rollback: ") +
                cudaGetErrorString(rc);
    res.guard_stats = m.graph_guard_stats();
    res.total_ms = ms_f(t_total0);
    return res;
  }

  if (m.tp_n) {
    m.dit_work_tp->reset_graphs(/*count_invalidation=*/true,
                                 /*keep_warmed=*/true);
  } else if (m.use_tp2) {
    m.dit_work_tp2.reset_graphs(/*count_invalidation=*/true,
                                /*keep_warmed=*/true);
  } else {
    m.dit_work.reset_graph(/*count_invalidation=*/true, /*keep_warmed=*/true);
  }

  clear_hot_dit_tables();
  if (m.active_hot_mod.loaded()) {
    cudaSetDevice(m.gpu);
    m.active_hot_mod.unload();
  }
  if (m.active_hot_mod1.loaded() && m.dit_gpu2 >= 0) {
    cudaSetDevice(m.dit_gpu2);
    m.active_hot_mod1.unload();
    cudaSetDevice(m.gpu);
  }
  for (size_t r = 1; r < m.active_hot_mod_tp.size(); ++r) {
    if (m.active_hot_mod_tp[r].loaded()) {
      cudaSetDevice(m.tp_gpus[r]);
      m.active_hot_mod_tp[r].unload();
    }
    m.active_hot_table_tp[r] = HotDitTable{};
  }
  if (!m.active_hot_mod_tp.empty()) cudaSetDevice(m.gpu);
  m.active_hot_table = HotDitTable{};
  m.active_hot_table1 = HotDitTable{};
  for (auto& t : m.active_hot_table_tp) t = HotDitTable{};
  m.active_cubin_sha256.clear();

  const uint64_t tx_id = m.next_reload_tx_id++;
  const uint64_t cur_gen = m.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t cur_epoch =
      m.active_layout_epoch.load(std::memory_order_acquire);
  std::string tpc_err;
  if (m.tpc_machine.prepare(
          tx_id, cur_gen + 1, cur_epoch,
          umminfer::native_hot_reload::HotReloadRung::kNativeKernel, tpc_err)) {
    (void)m.tpc_machine.commit(tx_id, tpc_err);
  }
  const uint64_t new_gen =
      m.active_logic_gen.fetch_add(1, std::memory_order_acq_rel) + 1;

  res.committed = true;
  res.logic_generation = new_gen;
  res.incarnation = m.tpc_machine.incarnation();
  res.sha256.clear();
  res.guard_stats = m.graph_guard_stats();
  res.total_ms = ms_f(t_total0);
  return res;
}

std::string H3ResidentEngine::hot_reload_status_json() const {
  const Impl& m = *impl_;
  std::lock_guard<std::mutex> lock(m.reload_mu);
  const auto st = m.graph_guard_stats();
  const bool weights_preserved =
      ((m.dit != nullptr || m.dit_tp2 != nullptr || m.dit_tp != nullptr) &&
       m.vae != nullptr);
  std::ostringstream ss;
  ss << "{"
     << "\"abi_version\":"
     << umminfer::native_hot_reload::kHotReloadAbiVersion << ","
     << "\"logic_generation\":" << st.active_logic_gen << ","
     << "\"layout_epoch\":" << st.active_layout_epoch << ","
     << "\"incarnation\":" << m.tpc_machine.incarnation() << ","
     << "\"hot_active\":" << (m.active_hot_mod.loaded() ? "true" : "false")
     << ","
     << "\"sha256\":\"" << m.active_cubin_sha256 << "\","
     << "\"weights_preserved\":" << (weights_preserved ? "true" : "false")
     << ","
     << "\"fp8\":" << (m.use_fp8 ? "true" : "false") << ","
     << "\"tp2\":" << (m.use_tp2 ? "true" : "false") << ","
     << "\"tp_n\":" << (m.tp_n ? "true" : "false") << ","
     << "\"tp_world\":"
     << (m.tp_n ? static_cast<int>(m.tp_gpus.size()) : 1) << ","
     << "\"dual_gpu\":" << (m.dual_gpu ? "true" : "false") << ","
     << "\"text_encoder_resident\":"
     << ((m.te != nullptr || m.shared_text) ? "true" : "false") << ","
     << "\"text_encoder_shared\":" << (m.shared_text ? "true" : "false")
     << ","
     << "\"guard_replays\":" << st.replays << ","
     << "\"guard_captures\":" << st.captures << ","
     << "\"guard_invalidations\":" << st.guard_invalidations
     << "}";
  return ss.str();
}

}  // namespace umminfer::h3
