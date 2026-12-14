// SPDX-License-Identifier: Apache-2.0
#include "video_engine.hpp"

#include "audio_vae.hpp"
#include "h3/device.hpp"
#include "h3/embeddings.hpp"
#include "h3/engine.hpp"
#include "h3/kernels.hpp"
#include "h3/npy.hpp"
#include "h3/text_encoder.hpp"
#include "h3/tokenizer.hpp"
#include "h3/weights.hpp"
#include "h3_video_hotload.hpp"
#include "video_dit.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"
#include "video_scheduler.hpp"
#include "video_vae.hpp"
#include "wav_writer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace umminfer::h3_video {
namespace {

using namespace umminfer::h3;
using Clock = std::chrono::steady_clock;

constexpr size_t kTextEncoderMinFreeBytes = 68ull * 1024ull * 1024ull * 1024ull;

long elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0)
      .count();
}

double elapsed_ms_f64(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool env_flag_enabled(const char* name, bool default_val) {
  if (const char* v = std::getenv(name)) {
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0) {
      return true;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0) {
      return false;
    }
  }
  return default_val;
}

float resolve_teacache_thresh(float param_thresh) {
  if (param_thresh > 0.0f) return param_thresh;
  if (const char* v = std::getenv("UMM_H3_VIDEO_TEACACHE")) {
    const float parsed = std::strtof(v, nullptr);
    if (parsed > 0.0f) return parsed;
  }
  return 0.0f;
}

int resolve_dit_gpu2(int gpu, int param_dit_gpu2, bool use_fp8) {
  if (!use_fp8 || !has_fp8_vec128_support()) return -1;
  int cand = param_dit_gpu2;
  if (cand < 0) {
    if (const char* v = std::getenv("UMM_H3_VIDEO_DIT_GPU2")) {
      cand = std::atoi(v);
    } else if (const char* tp = std::getenv("UMM_H3_VIDEO_TP")) {
      if (std::atoi(tp) >= 2) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
          cand = (gpu == 0) ? 1 : 0;
        }
      }
    }
  }
  if (cand >= 0 && cand != gpu) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && cand < ndev) {
      int can01 = 0, can10 = 0;
      if (cudaDeviceCanAccessPeer(&can01, gpu, cand) == cudaSuccess &&
          cudaDeviceCanAccessPeer(&can10, cand, gpu) == cudaSuccess &&
          can01 && can10) {
        return cand;
      }
    }
  }
  return -1;
}

// Which DiT multi-GPU wiring the resolved GPU list selects.
enum class DitWiringMode {
  kSingle,     // one GPU (`gpu`)
  kLegacyTp2,  // legacy dual-GPU video_dit_forward_tp2 path
  kNWay        // generalized VideoDitTp world=2/4 path
};

struct DitGpuResolution {
  DitWiringMode mode = DitWiringMode::kSingle;
  std::vector<int> gpus;  // full rank list for kLegacyTp2/kNWay
  int legacy_gpu2 = -1;   // resolved peer for kLegacyTp2
};

// Strict comma-separated integer parser for UMM_H3_VIDEO_DIT_GPUS
// (e.g. "0,5,6,7"). Returns false on any malformed token.
bool parse_dit_gpus_csv(const char* env_val, std::vector<int>* out) {
  out->clear();
  if (env_val == nullptr || env_val[0] == '\0') return false;
  std::string token;
  const char* p = env_val;
  while (true) {
    char c = *p;
    if (c == ',' || c == '\0') {
      size_t begin = 0;
      size_t end = token.size();
      while (begin < end && token[begin] == ' ') ++begin;
      while (end > begin && token[end - 1] == ' ') --end;
      if (begin == end) return false;
      int value = 0;
      try {
        size_t used = 0;
        const std::string trimmed = token.substr(begin, end - begin);
        value = std::stoi(trimmed, &used, 10);
        if (used != trimmed.size()) return false;
      } catch (...) {
        return false;
      }
      out->push_back(value);
      token.clear();
      if (c == '\0') break;
    } else if (c == ' ' || (c >= '0' && c <= '9') || c == '-' || c == '+') {
      token.push_back(c);
    } else {
      return false;
    }
    ++p;
  }
  return !out->empty();
}

// Validates an explicit/env N-way list and normalizes it so rank 0 is
// `primary_gpu` (the list is stably reordered when primary appears later).
// Accepts world 1/2/4; world >= 2 requires unique in-range ids and bidirectional
// all-pairs peer access. On failure returns false with an English reason.
bool validate_and_normalize_tp_gpus(int primary_gpu,
                                    const std::vector<int>& requested,
                                    std::vector<int>* normalized,
                                    std::string* err) {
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
  for (int id : requested) {
    if (id == primary_gpu) has_primary = true;
  }
  if (!has_primary) {
    *err = "primary gpu " + std::to_string(primary_gpu) +
           " is not in the DiT GPU list";
    return false;
  }
  normalized->push_back(primary_gpu);
  for (int id : requested) {
    if (id != primary_gpu) normalized->push_back(id);
  }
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

// Single resolution entry point for both run_h3_video and the resident engine.
// Precedence:
//   1. explicit params/ctor dit_gpus (invalid => loud std::invalid_argument);
//   2. UMM_H3_VIDEO_DIT_GPUS CSV (invalid => stderr warning + fail-safe single);
//   3. legacy dit_gpu2 arg / UMM_H3_VIDEO_DIT_GPU2 / UMM_H3_VIDEO_TP=2,
//      semantics unchanged via resolve_dit_gpu2;
//   4. {gpu}.
DitGpuResolution resolve_dit_gpu_list(int gpu,
                                      const std::vector<int>& param_dit_gpus,
                                      int param_dit_gpu2, bool use_fp8) {
  DitGpuResolution out;

  if (!param_dit_gpus.empty()) {
    std::vector<int> norm;
    std::string err;
    if (!validate_and_normalize_tp_gpus(gpu, param_dit_gpus, &norm, &err)) {
      throw std::invalid_argument("invalid dit_gpus: " + err);
    }
    out.gpus = norm;
    if (norm.size() >= 2) {
      out.mode = DitWiringMode::kNWay;
    }
    return out;
  }

  if (const char* env_csv = std::getenv("UMM_H3_VIDEO_DIT_GPUS")) {
    std::vector<int> ids;
    std::vector<int> norm;
    std::string err;
    const bool parse_ok = parse_dit_gpus_csv(env_csv, &ids);
    if (parse_ok && ids.size() != 2 && ids.size() != 4) {
      err = "CSV must list exactly 2 or 4 GPUs";
    }
    const bool valid =
        parse_ok && (ids.size() == 2 || ids.size() == 4) &&
        validate_and_normalize_tp_gpus(gpu, ids, &norm, &err);
    if (valid) {
      out.mode = DitWiringMode::kNWay;
      out.gpus = norm;
      return out;
    }
    std::fprintf(
        stderr,
        "[h3-video] UMM_H3_VIDEO_DIT_GPUS=\"%s\" ignored (%s); failing safe "
        "to single GPU %d\n",
        env_csv,
        parse_ok ? err.c_str()
                 : "malformed CSV, expected e.g. \"0,1,2,3\"",
        gpu);
    out.mode = DitWiringMode::kSingle;
    out.gpus = {gpu};
    return out;
  }

  const int gpu2 = resolve_dit_gpu2(gpu, param_dit_gpu2, use_fp8);
  if (gpu2 >= 0) {
    out.mode = DitWiringMode::kLegacyTp2;
    out.legacy_gpu2 = gpu2;
    out.gpus = {gpu, gpu2};
  } else {
    out.gpus = {gpu};
  }
  return out;
}

void read_norm_stats(const std::string& config_path,
                     std::vector<float>& mean_out,
                     std::vector<float>& std_out) {
  std::ifstream f(config_path);
  if (!f) throw std::runtime_error("cannot open " + config_path);
  nlohmann::json j;
  f >> j;
  mean_out = j.at("latents_mean").get<std::vector<float>>();
  std_out = j.at("latents_std").get<std::vector<float>>();
}

struct CachedPromptEmbed {
  int num_tokens = 0;
  std::vector<uint16_t> hidden_bf16;  // [num_tokens, kTeHidden]
};

class PromptEmbedLruCache {
 public:
  explicit PromptEmbedLruCache(size_t capacity)
      : cap_(std::max<size_t>(1, capacity)) {}

  const CachedPromptEmbed* get(const std::string& prompt) {
    auto it = index_.find(prompt);
    if (it == index_.end()) return nullptr;
    entries_.splice(entries_.begin(), entries_, it->second);
    return &it->second->second;
  }

  const CachedPromptEmbed* put(const std::string& prompt,
                               CachedPromptEmbed val) {
    auto it = index_.find(prompt);
    if (it != index_.end()) {
      it->second->second = std::move(val);
      entries_.splice(entries_.begin(), entries_, it->second);
      return &it->second->second;
    }
    if (entries_.size() >= cap_) {
      index_.erase(entries_.back().first);
      entries_.pop_back();
    }
    entries_.emplace_front(prompt, std::move(val));
    index_[prompt] = entries_.begin();
    return &entries_.front().second;
  }

 private:
  using Entry = std::pair<std::string, CachedPromptEmbed>;
  size_t cap_ = 16;
  std::list<Entry> entries_;
  std::unordered_map<std::string, std::list<Entry>::iterator> index_;
};

// Shared 3-modality denoising loop with optional TeaCache step-delta reuse and
// optional Dual-GPU NVLink TP=2 execution.
// Returns the number of actual DiT forward evaluations executed.

// FL2VA anchor augmentation level: the released model noises keyframes to
// t = 0.999 (just short of clean) and pins that timestep for every step.
constexpr float kCondNoiseAug = 0.999f;

void verify_anchor_integrity(const H3VideoParams& p) {
  if (p.anchor_explicit && p.first_frame_bytes.empty()) {
    throw std::runtime_error(
        "anchor_explicit=true requires non-empty first_frame image bytes");
  }
  if (!p.anchor_sha256.empty()) {
    if (p.first_frame_bytes.empty()) {
      throw std::runtime_error(
          "anchor_sha256 provided but first_frame image bytes are empty");
    }
    const std::string digest = cubin_sha256_hex(p.first_frame_bytes);
    if (digest != p.anchor_sha256) {
      throw std::runtime_error("first_frame anchor_sha256 mismatch");
    }
  }
}

// Per-row timestep/modality tables in the DiT's physical packed order
// [text | audio | video], where the video segment is
// [cond rows (I2V only) | generated rows]. For I2V the cond block is one
// latent frame duplicated from the generated frame-0 coordinates; full
// attention plus per-row RoPE makes this permutation equivalent to the
// reference [text | cond | audio | video] scatter layout.
struct RuntimeTables {
  int S = 0;
  int num_cond = 0;
  int num_t = 2;  // 2 = {video, audio}; 3 adds the pinned cond level
  std::vector<float> pos_f;
  std::vector<int> ts_h;
  std::vector<int> adaln_h;
};

RuntimeTables build_runtime_tables(const VideoPackedLayout& L, int Nt,
                                   bool i2v) {
  RuntimeTables T;
  const int Na = L.num_audio_rows;
  const int Nv = L.num_video_rows;
  const int rpf = L.rows_per_frame;
  T.num_cond = i2v ? rpf : 0;
  T.num_t = i2v ? 3 : 2;
  T.S = L.seq_len + T.num_cond;
  T.pos_f.assign(static_cast<size_t>(T.S) * 3, 0.0f);
  T.ts_h.assign(T.S, 0);
  T.adaln_h.assign(T.S, 0);

  auto copy_row = [&](int dst, int src) {
    for (int c = 0; c < 3; ++c) {
      T.pos_f[static_cast<size_t>(dst) * 3 + c] =
          static_cast<float>(L.position_ids[static_cast<size_t>(src) * 3 + c]);
    }
  };

  int dst = 0;
  // text + audio rows keep their order and coordinates.
  for (int src = 0; src < Nt + Na; ++src) copy_row(dst++, src);
  // cond block = generated frame 0 grid (first rpf video rows).
  const int gen_start = Nt + Na;
  if (i2v) {
    for (int r = 0; r < rpf; ++r) copy_row(dst++, gen_start + r);
  }
  // generated video rows.
  for (int r = 0; r < Nv; ++r) copy_row(dst++, gen_start + r);
  if (dst != T.S) throw std::runtime_error("build_runtime_tables row mismatch");

  const int cond_begin = Nt + Na;
  const int cond_end = cond_begin + T.num_cond;
  for (int r = 0; r < T.S; ++r) {
    const int tag = [&] {
      // Recover the modality tag from the source layout mapping.
      if (r < Nt) return kTextTag;
      if (r < Nt + Na) return kAudioTag;
      return kVideoTag;
    }();
    int t_idx;
    if (tag == kAudioTag) {
      t_idx = 1;
    } else if (i2v && r >= cond_begin && r < cond_end) {
      t_idx = 2;
    } else {
      t_idx = 0;  // text and generated video inherit the video timestep
    }
    T.ts_h[r] = t_idx;
    T.adaln_h[r] = t_idx * kDitModality + tag;
  }
  return T;
}

// z = t*z + (1-t)*noise in place (FL2VA anchor noise augmentation).
__global__ void cond_aug_kernel(float* z, const float* noise, float t,
                                size_t n) {
  const size_t i =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  z[i] = t * z[i] + (1.0f - t) * noise[i];
}

void apply_cond_aug(H3Runtime& rt, float* z, const float* noise, float t,
                    size_t n) {
  const int tb = 256;
  cond_aug_kernel<<<(n + tb - 1) / tb, tb, 0, rt.stream>>>(z, noise, t, n);
}

// Returns the number of actual DiT forward evaluations executed.

int run_dit_denoise_loop(
    H3Runtime& rt, const H3VideoDiT& dit, VideoDitWorkspace* dit_work,
    const FlowSchedule& v_sched, const FlowSchedule& a_sched,
    const Bf16* refined_text_d, int Nt, int Na, int Nv, const float* cos_d,
    const float* sin_d, const int* adaln_idx_d, const int* ts_idx_d,
    float* v_rows_d, float* a_rows_d, float* v_vel_d, float* a_vel_d,
    float* sin_emb_d, float* temb_hid_d, float* temb_d,
    float teacache_thresh, int num_t, int cond_rows = 0,
    H3Runtime* rt2 = nullptr,
    const H3VideoDiT* dit2 = nullptr, VideoDitWorkspace* dit_work2 = nullptr,
    const float* cos_d2 = nullptr, const float* sin_d2 = nullptr,
    const int* adaln_idx_d2 = nullptr, uint64_t active_logic_gen = 1,
    uint64_t active_layout_epoch = 1, VideoDitTp* tp_n = nullptr,
    VideoDitWorkspaceTp* tp_ws = nullptr,
    std::vector<H3Runtime*>* rts_n = nullptr) {
  const int num_denoise_steps = static_cast<int>(
      std::min(v_sched.timesteps.size(), a_sched.timesteps.size()));

  const bool use_teacache =
      (teacache_thresh > 0.0f && num_denoise_steps > 4);
  DeviceBuf temb_prev_d;
  DeviceBuf l1_sums_d;
  if (use_teacache) {
    H3_CUDA_CHECK(cudaSetDevice(rt.device));
    temb_prev_d = DeviceBuf({num_t, kDitTimeDim}, DType::kF32);
    l1_sums_d = DeviceBuf({2}, DType::kF32);
  }

  float accum_rel_delta = 0.0f;
  int consec_skips = 0;
  int dit_evals = 0;
  const bool use_tp2 = (rt2 && dit2 && dit_work2 && cos_d2 && sin_d2 && adaln_idx_d2);

  for (int step = 0; step < num_denoise_steps; ++step) {
    H3_CUDA_CHECK(cudaSetDevice(rt.device));
    const float tv = v_sched.timesteps[step];
    const float ta = a_sched.timesteps[step];
    const float tc = std::max(tv, kCondNoiseAug);
    std::vector<float> raw_t{tv, ta};
    if (num_t >= 3) raw_t.push_back(tc);
    const std::vector<float> te_in =
        sinusoidal_time_embed(raw_t, kDitFreqDim);
    H3_CUDA_CHECK(cudaMemcpyAsync(
        sin_emb_d, te_in.data(),
        static_cast<size_t>(num_t) * kDitFreqDim * sizeof(float),
        cudaMemcpyHostToDevice, rt.stream));
    video_dit_time_embed(rt, dit, sin_emb_d, num_t, temb_hid_d, temb_d);

    bool skip_dit = false;
    if (use_teacache && step >= 2 && step < num_denoise_steps - 2) {
      l1_diff_and_norm_f32(temb_d, temb_prev_d.f32(), l1_sums_d.f32(),
                           static_cast<size_t>(num_t) * kDitTimeDim, rt.stream);
      float host_sums[2] = {0.0f, 0.0f};
      H3_CUDA_CHECK(cudaMemcpyAsync(host_sums, l1_sums_d.data,
                                    2 * sizeof(float), cudaMemcpyDeviceToHost,
                                    rt.stream));
      rt.sync();
      const float step_rel = host_sums[0] / (host_sums[1] + 1e-8f);
      accum_rel_delta += step_rel;
      if (accum_rel_delta < teacache_thresh && consec_skips < 1) {
        skip_dit = true;
        ++consec_skips;
      }
    }

    if (!skip_dit) {
      if (tp_n != nullptr) {
        if (rts_n == nullptr || tp_ws == nullptr) {
          throw std::invalid_argument(
              "run_dit_denoise_loop: tp_n requires tp_ws and rts_n");
        }
        video_dit_forward_tpN(
            *rts_n, *tp_n, v_rows_d, a_rows_d, refined_text_d, Nt, Na, Nv,
            temb_d, num_t, cos_d, sin_d, adaln_idx_d, ts_idx_d, v_vel_d,
            a_vel_d, tp_ws, active_logic_gen, active_layout_epoch);
      } else if (use_tp2) {
        video_dit_forward_tp2(
            rt, *rt2, dit, *dit2, v_rows_d, a_rows_d, refined_text_d, Nt, Na,
            Nv, temb_d, num_t, cos_d, sin_d, adaln_idx_d, ts_idx_d, cos_d2,
            sin_d2, adaln_idx_d2, v_vel_d, a_vel_d, *dit_work, *dit_work2,
            active_logic_gen, active_layout_epoch);
      } else {
        video_dit_forward(rt, dit, v_rows_d, a_rows_d, refined_text_d, Nt, Na,
                          Nv, temb_d, num_t, cos_d, sin_d, adaln_idx_d,
                          ts_idx_d, v_vel_d, a_vel_d, dit_work,
                          active_logic_gen, active_layout_epoch);
      }
      ++dit_evals;
      accum_rel_delta = 0.0f;
      consec_skips = 0;
    }

    H3_CUDA_CHECK(cudaSetDevice(rt.device));
    if (use_teacache) {
      H3_CUDA_CHECK(cudaMemcpyAsync(
          temb_prev_d.data, temb_d,
          static_cast<size_t>(num_t) * kDitTimeDim * sizeof(float),
          cudaMemcpyDeviceToDevice, rt.stream));
    }

    // Conditioning rows are pinned and never stepped; only the generated
    // suffix of the video segment follows the video schedule.
    const int gen_rows = Nv - cond_rows;
    float* vx = v_rows_d + static_cast<size_t>(cond_rows) * kVideoPatchDim;
    const float* vvel =
        v_vel_d + static_cast<size_t>(cond_rows) * kVideoPatchDim;
    euler_blend_step_f32(vx, vvel, tv, v_sched.sigmas[step],
                         v_sched.sigmas[step + 1],
                         static_cast<size_t>(gen_rows) * kVideoPatchDim,
                         rt.stream);
    euler_blend_step_f32(a_rows_d, a_vel_d, ta, a_sched.sigmas[step],
                         a_sched.sigmas[step + 1],
                         static_cast<size_t>(Na) * kAudioLatentChannels,
                         rt.stream);
  }
  return dit_evals;
}

void write_video_and_audio_outputs(const H3VideoParams& p,
                                   const std::vector<float>& decoded_video_cthw,
                                   int decoded_frames,
                                   const std::vector<float>& decoded_audio,
                                   int na_per_ch) {
  const int audio_samples = na_per_ch * kAudioHopLength;
  const bool keep_wav = !p.out_wav_path.empty();
  const std::string wav_path =
      keep_wav ? p.out_wav_path : (p.out_mp4_path + ".tmp.wav");
  if (!wav_path.empty() && wav_path != ".tmp.wav") {
    write_wav_file(wav_path, decoded_audio.data(), kAudioChannels,
                   audio_samples, kAudioSamplingRate);
  }

  if (!p.out_mp4_path.empty()) {
    const std::vector<uint8_t> rgb24 = video_imagenet_to_rgb24(
        decoded_video_cthw.data(), decoded_frames, p.height, p.width);
    if (const char* raw_path = std::getenv("UMM_H3_VIDEO_DUMP_RAW")) {
      if (raw_path[0] != '\0') {
        std::ofstream raw(raw_path, std::ios::binary);
        if (raw) raw.write(reinterpret_cast<const char*>(rgb24.data()),
                           static_cast<std::streamsize>(rgb24.size()));
      }
    }
    mux_rgb24_and_wav_to_mp4(rgb24.data(), decoded_frames, p.height, p.width,
                             kVideoFps, wav_path, p.out_mp4_path);
    if (!keep_wav) {
      std::remove(wav_path.c_str());
    }
  }
}

void load_optional_init_latents(const H3VideoParams& p, int lf, int lh, int lw,
                                int Na, std::vector<float>& init_vid_host,
                                std::vector<float>& init_aud_host) {
  if (!p.init_video_latent_npy.empty()) {
    const NpyArray arr = read_npy(p.init_video_latent_npy);
    const size_t expected =
        static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw;
    if (arr.descr != "<f4" || arr.numel() != expected) {
      throw std::runtime_error("init_video_latent_npy shape/dtype mismatch");
    }
    init_vid_host.assign(arr.f32(), arr.f32() + expected);
  }
  if (!p.init_audio_latent_npy.empty()) {
    const NpyArray arr = read_npy(p.init_audio_latent_npy);
    const size_t expected = static_cast<size_t>(Na) * kAudioLatentChannels;
    if (arr.descr != "<f4" || arr.numel() != expected) {
      throw std::runtime_error("init_audio_latent_npy shape/dtype mismatch");
    }
    init_aud_host.assign(arr.f32(), arr.f32() + expected);
  }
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
  verify_anchor_integrity(p);
  if (!p.first_frame_bytes.empty()) {
    // The production/stage path uses H3VideoResidentEngine, which owns the
    // resident encoder + I2V layout. Keep the one-shot entry T2V-only so its
    // historical path stays byte-identical.
    throw std::runtime_error(
        "run_h3_video (one-shot) is T2V-only; use H3VideoResidentEngine for "
        "first-frame FL2VA");
  }
  const bool use_fp8 = env_flag_enabled("UMM_H3_VIDEO_FP8", p.fp8);
  const bool use_fp8_vae = env_flag_enabled("UMM_H3_VIDEO_FP8_VAE", use_fp8);
  const float teacache_thresh = resolve_teacache_thresh(p.teacache_thresh);

  // Explicit p.dit_gpus > UMM_H3_VIDEO_DIT_GPUS > legacy dit_gpu2/env TP=2.
  // Every multi-GPU resolution (legacy TP2 included) uses the generalized
  // VideoDitTp group on this one-shot path (the free function never had the
  // legacy tp2 wiring).
  const DitGpuResolution dit_res =
      resolve_dit_gpu_list(p.gpu, p.dit_gpus, p.dit_gpu2, use_fp8);
  const bool use_tp_n_free = (dit_res.mode != DitWiringMode::kSingle);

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

  const FlowSchedule v_sched = build_flow_schedule(p.steps, kVideoFlowShift);
  const FlowSchedule a_sched = build_flow_schedule(p.steps, kAudioFlowShift);
  const int num_denoise_steps = static_cast<int>(
      std::min(v_sched.timesteps.size(), a_sched.timesteps.size()));

  std::vector<float> vae_mean, vae_std, audio_mean, audio_std;
  read_norm_stats(p.model_dir + "/vae/config.json", vae_mean, vae_std);
  read_norm_stats(p.model_dir + "/audio_vae/config.json", audio_mean,
                  audio_std);

  const int text_gpu = (p.text_gpu >= 0) ? p.text_gpu : p.gpu;
  H3Runtime rt(p.gpu);
  std::unique_ptr<H3Runtime> te_rt_owned;
  H3Runtime* te_rt = &rt;
  if (text_gpu != p.gpu) {
    te_rt_owned = std::make_unique<H3Runtime>(text_gpu);
    te_rt = te_rt_owned.get();
  }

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
  int dit_evals = 0;

  // 2. Text Encoder (Qwen3-VL-32B, hidden_states[50]) -> unload after encoding.
  std::vector<uint16_t> text_hidden_host(static_cast<size_t>(Nt) * kTeHidden);
  {
    H3_CUDA_CHECK(cudaSetDevice(te_rt->device));
    auto t0 = Clock::now();
    WeightStore te_ws(*te_rt, p.model_dir + "/text_encoder");
    auto te = load_text_encoder(te_ws);
    te_rt->sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

    auto t1 = Clock::now();
    H3_CUDA_CHECK(cudaSetDevice(te_rt->device));
    DeviceBuf text_dev({Nt, kTeHidden}, DType::kBF16);
    text_encode(*te_rt, *te, token_ids, text_dev.bf16());
    te_rt->sync();
    text_encode_ms = elapsed_ms(t1);

    H3_CUDA_CHECK(cudaMemcpy(text_hidden_host.data(), text_dev.data,
                             text_hidden_host.size() * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost));
  }

  H3_CUDA_CHECK(cudaSetDevice(p.gpu));
  std::vector<float> init_vid_host, init_aud_host;
  load_optional_init_latents(p, lf, lh, lw, Na, init_vid_host, init_aud_host);

  // 3. 3-Modality H3VideoDiT denoising -> unload after denoising.
  std::vector<float> denoised_video_latents_host(
      static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw);
  std::vector<float> denoised_audio_latents_host(
      static_cast<size_t>(kAudioChannels) * kAudioLatentChannels * Na_per_ch);
  {
    auto t0 = Clock::now();
    // Generalized TP=N locals. Declaration order enforces safe teardown:
    // workspaces/models/stores are destroyed before peer H3Runtimes.
    std::vector<std::unique_ptr<H3Runtime>> tp_rts;
    std::vector<H3Runtime*> tp_rt_ptrs;
    std::vector<std::unique_ptr<WeightStore>> tp_ws;
    std::unique_ptr<VideoDitTp> dit_tp;
    std::unique_ptr<VideoDitWorkspaceTp> dit_ws_tp;

    std::unique_ptr<WeightStore> dit_ws;
    std::unique_ptr<H3VideoDiT> dit_owned;
    const H3VideoDiT* dit = nullptr;  // single: dit_owned.get(); tpN: ranks[0]

    if (use_tp_n_free) {
      const int world = static_cast<int>(dit_res.gpus.size());
      tp_rts.resize(world);
      tp_rt_ptrs.assign(world, nullptr);
      tp_rt_ptrs[0] = &rt;  // rank 0 is the engine's existing runtime
      for (int r = 1; r < world; ++r) {
        H3_CUDA_CHECK(cudaSetDevice(dit_res.gpus[r]));
        tp_rts[r] = std::make_unique<H3Runtime>(dit_res.gpus[r]);
        tp_rt_ptrs[r] = tp_rts[r].get();
      }
      std::vector<WeightStore*> ws_ptrs(world, nullptr);
      for (int r = 0; r < world; ++r) {
        H3_CUDA_CHECK(cudaSetDevice(dit_res.gpus[r]));
        tp_ws.push_back(std::make_unique<WeightStore>(
            *tp_rt_ptrs[r], p.model_dir + "/transformer"));
        ws_ptrs[r] = tp_ws.back().get();
      }
      H3_CUDA_CHECK(cudaSetDevice(p.gpu));
      dit_tp = load_video_dit_tp(ws_ptrs, dit_res.gpus, use_fp8);
      dit = dit_tp->ranks[0].get();  // no standalone rank-0 reload
      dit_ws_tp = std::make_unique<VideoDitWorkspaceTp>();
      for (H3Runtime* rrt : tp_rt_ptrs) rrt->sync();
    } else {
      dit_ws =
          std::make_unique<WeightStore>(rt, p.model_dir + "/transformer");
      dit_owned = load_video_dit(*dit_ws, use_fp8);
      dit = dit_owned.get();
    }
    rt.sync();
    sample_vram();
    load_ms += elapsed_ms(t0);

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
    if (use_tp_n_free) {
      dit_ws_tp->ensure(dit_res.gpus, Nt, Na, Nv, kNumT, dit_tp->fp8);
    } else {
      dit_work.ensure(p.gpu, Nt, Na, Nv, kNumT, dit->fp8);
    }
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
      VideoDitWorkspace& refine_work =
          use_tp_n_free ? *dit_ws_tp->w[0] : dit_work;
      video_dit_refine_text(rt, *dit, text_raw_d.bf16(), Nt,
                            refined_text_d.bf16(), refine_work);

      dit_evals = run_dit_denoise_loop(
          rt, *dit, use_tp_n_free ? nullptr : &dit_work, v_sched, a_sched,
          refined_text_d.bf16(), Nt, Na, Nv, cos_d.f32(), sin_d.f32(),
          static_cast<const int*>(adaln_idx_d.data),
          static_cast<const int*>(ts_idx_d.data), v_rows_d.f32(),
          a_rows_d.f32(), v_vel_d.f32(), a_vel_d.f32(), sin_emb_d.f32(),
          temb_hid_d.f32(), temb_d.f32(), teacache_thresh,
          /*num_t=*/2, /*cond_rows=*/0,
          /*rt2=*/nullptr, /*dit2=*/nullptr, /*dit_work2=*/nullptr,
          /*cos_d2=*/nullptr, /*sin_d2=*/nullptr,
          /*adaln_idx_d2=*/nullptr, /*active_logic_gen=*/1,
          /*active_layout_epoch=*/1,
          use_tp_n_free ? dit_tp.get() : nullptr,
          use_tp_n_free ? dit_ws_tp.get() : nullptr,
          use_tp_n_free ? &tp_rt_ptrs : nullptr);
      rt.sync();
      if (use_tp_n_free) {
        for (size_t r = 1; r < tp_rt_ptrs.size(); ++r) tp_rt_ptrs[r]->sync();
      }
      dit_ms = elapsed_ms(t_den);
    }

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
    auto vvae = load_video_vae(vae_ws, use_fp8_vae);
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
  write_video_and_audio_outputs(p, decoded_video_cthw, decoded_frames,
                                decoded_audio_stereo, Na_per_ch);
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
    tm->dit_evals = dit_evals;
    tm->prompt_cache_hit = false;
  }
}

// ============================================================================
// H3VideoResidentEngine — 0-reload production serving engine + LRU prompt cache
// ============================================================================

struct H3VideoResidentEngine::Impl {
  std::string model_dir;
  int gpu = 0;
  int text_gpu = 0;
  int dit_gpu2 = -1;
  bool dual_gpu = false;
  bool tp2 = false;

  // Generalized TP=N group (N=2/4), activated by the ctor dit_gpus argument
  // or UMM_H3_VIDEO_DIT_GPUS. Mutually exclusive with the legacy tp2 wiring:
  // legacy dit_gpu2/UMM_H3_VIDEO_TP=2 keeps using rt2/dit2/video_dit_forward_tp2.
  bool tp_n = false;
  std::vector<int> tp_gpus;
  std::unique_ptr<VideoDitTp> dit_tp;
  std::unique_ptr<VideoDitWorkspaceTp> dit_ws_tp;
  std::vector<std::unique_ptr<WeightStore>> dit_ws_n;
  // rt_n[0] is intentionally null: rank 0 aliases the existing `rt`.
  // Ranks >= 1 are owned here; rt_n_ptrs[r] is always the live runtime.
  std::vector<std::unique_ptr<H3Runtime>> rt_n;
  std::vector<H3Runtime*> rt_n_ptrs;
  // TP=N AudioVAE gets a DEDICATED runtime/stream on the last rank device so
  // its kernels never race the DP-VAE rank's CUDA graph capture on the shared
  // rank stream. (TP=2 instead reused the separate legacy rt2.)
  std::unique_ptr<H3Runtime> avae_rt_n;
  // Per-rank hot cubin state indexed by rank (slot 0 unused: rank 0 uses
  // active_hot_mod_/active_hot_table_).
  std::vector<HotCubinModule> active_hot_mod_tp_;
  std::vector<HotVideoKernelTable> active_hot_table_tp_;

  bool use_fp8 = true;
  bool use_fp8_vae = true;

  std::unique_ptr<H3Tokenizer> tokenizer;
  std::unique_ptr<H3Runtime> rt;
  std::unique_ptr<H3Runtime> rt2;
  std::unique_ptr<H3Runtime> te_rt;
  std::shared_ptr<h3::SharedH3TextEncoder> shared_text;

  // Resident models
  std::unique_ptr<WeightStore> te_ws;
  std::unique_ptr<H3TextEncoder> te;
  std::unique_ptr<WeightStore> dit_ws;
  std::unique_ptr<H3VideoDiT> dit;
  std::unique_ptr<WeightStore> dit_ws2;
  std::unique_ptr<H3VideoDiT> dit2;
  std::unique_ptr<WeightStore> vae_ws;
  std::unique_ptr<H3VideoVae> vvae;
  // Data-parallel tile VideoVAE replicas on TP=N peer ranks (rank 0 uses vvae).
  std::vector<std::unique_ptr<WeightStore>> vae_ws_tp;
  std::vector<std::unique_ptr<H3VideoVae>> vvae_tp;
  std::unique_ptr<WeightStore> avae_ws;
  std::unique_ptr<H3AudioVae> avae;

  // Resident FP32 first-frame encoder for FL2VA I2V (loaded on first I2V).
  std::unique_ptr<WeightStore> venc_ws;
  std::unique_ptr<H3VideoEncoder> venc;

  // Resident device normalization stats
  DeviceBuf v_mean_d, v_std_d, a_mean_d, a_std_d;
  std::vector<float> v_mean_host, v_std_host;  // mirrors v_mean_d for encoder

  // Persistent workspaces + CUDA Graphs across requests
  std::unique_ptr<VideoDitWorkspace> dit_work;
  std::unique_ptr<VideoDitWorkspace> dit_work2;
  std::unique_ptr<VideoVaeTileWorkspace> vae_work;
  // One persistent tile workspace per TP=N peer rank (index r-1).
  std::vector<std::unique_ptr<VideoVaeTileWorkspace>> vae_work_peer;

  // Persistent layout tables so CUDA Graph pointer checks stay valid across requests
  int layout_nt = 0, layout_w = 0, layout_h = 0, layout_frames = 0;
  bool layout_i2v = false;
  VideoPackedLayout cached_layout;
  DeviceBuf ts_idx_d, adaln_idx_d, cos_d, sin_d;
  DeviceBuf adaln_idx_d2, cos_d2, sin_d2;

  // LRU prompt embedding cache
  PromptEmbedLruCache prompt_cache;

  // P3b .cubin live hot-reload + CudaGraphGuard + 2PC state
  mutable std::mutex reload_mu_;
  std::atomic<uint64_t> active_logic_gen_{1};
  std::atomic<uint64_t> active_layout_epoch_{1};
  umminfer::native_hot_reload::TwoPhaseCommitMachine tpc_machine_{};
  uint64_t next_reload_tx_id_ = 1;
  HotCubinModule active_hot_mod_{};
  HotCubinModule active_hot_mod_gpu2_{};
  HotVideoKernelTable active_hot_table_{};
  HotVideoKernelTable active_hot_table_gpu2_{};
  std::string active_cubin_sha256_;
  uint64_t retired_replays_ = 0;
  uint64_t retired_captures_ = 0;
  uint64_t retired_invalidations_ = 0;

  explicit Impl(size_t cache_cap) : prompt_cache(cache_cap) {}

  ~Impl() {
    set_hot_video_kernel_table(gpu, nullptr);
    if (tp2 && dit_gpu2 >= 0) {
      set_hot_video_kernel_table(dit_gpu2, nullptr);
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        set_hot_video_kernel_table(tp_gpus[r], nullptr);
      }
    }
    // Destroy CUDA Graphs referencing hot CUfunctions before unloading CUmodule.
    dit_work.reset();
    dit_work2.reset();
    dit_ws_tp.reset();
    vae_work.reset();
    for (auto& pw : vae_work_peer) pw.reset();
    // Release sharded DiT weights/stores while peer runtimes are still alive.
    dit_tp.reset();
    dit_ws_n.clear();
    vvae_tp.clear();
    vae_ws_tp.clear();
    if (rt) {
      (void)cudaSetDevice(gpu);
      active_hot_mod_.unload();
    }
    if (tp2 && rt2 && dit_gpu2 >= 0) {
      (void)cudaSetDevice(dit_gpu2);
      active_hot_mod_gpu2_.unload();
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        (void)cudaSetDevice(tp_gpus[r]);
        if (r < active_hot_mod_tp_.size()) active_hot_mod_tp_[r].unload();
      }
      (void)cudaSetDevice(gpu);
    }
  }

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats_locked()
      const {
    umminfer::native_hot_reload::CudaGraphGuardStats out;
    out.replays = retired_replays_;
    out.captures = retired_captures_;
    out.guard_invalidations = retired_invalidations_;
    if (dit_work) {
      out.replays += dit_work->graph_guard_stats.replays;
      out.captures += dit_work->graph_guard_stats.captures;
      out.guard_invalidations +=
          dit_work->graph_guard_stats.guard_invalidations;
    }
    if (dit_work2) {
      out.replays += dit_work2->graph_guard_stats.replays;
      out.captures += dit_work2->graph_guard_stats.captures;
      out.guard_invalidations +=
          dit_work2->graph_guard_stats.guard_invalidations;
    }
    if (dit_ws_tp) {
      out.replays += dit_ws_tp->graph_stats.replays;
      out.captures += dit_ws_tp->graph_stats.captures;
      out.guard_invalidations +=
          dit_ws_tp->graph_stats.guard_invalidations;
    }
    if (vae_work) {
      out.replays += vae_work->graph_guard_stats.replays;
      out.captures += vae_work->graph_guard_stats.captures;
      out.guard_invalidations +=
          vae_work->graph_guard_stats.guard_invalidations;
    }
    for (const auto& pw : vae_work_peer) {
      if (!pw) continue;
      out.replays += pw->graph_guard_stats.replays;
      out.captures += pw->graph_guard_stats.captures;
      out.guard_invalidations +=
          pw->graph_guard_stats.guard_invalidations;
    }
    out.active_logic_gen = active_logic_gen_.load(std::memory_order_acquire);
    out.active_layout_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    return out;
  }

  void invalidate_all_graphs_for_reload() {
    if (dit_work) {
      dit_work->reset_graph(/*count_invalidation=*/true,
                            /*preserve_warmed=*/true);
    }
    if (dit_work2) {
      dit_work2->reset_graph(/*count_invalidation=*/true,
                             /*preserve_warmed=*/true);
    }
    if (vae_work) {
      vae_work->reset_graph(/*count_invalidation=*/true,
                            /*preserve_warmed=*/true);
    }
    for (auto& pw : vae_work_peer) {
      if (pw) {
        pw->reset_graph(/*count_invalidation=*/true,
                        /*preserve_warmed=*/true);
      }
    }
  }

  H3VideoKernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256) {
    const auto t_total0 = Clock::now();
    std::lock_guard<std::mutex> lock(reload_mu_);
    H3VideoKernelReloadResult res;
    res.logic_generation = active_logic_gen_.load(std::memory_order_acquire);
    res.incarnation = tpc_machine_.incarnation();
    res.sha256 = active_cubin_sha256_;

    const cudaError_t dev_rc = cudaSetDevice(gpu);
    if (dev_rc != cudaSuccess) {
      res.error =
          std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }

    // 1. Drain active GPU stream(s).
    const auto t_drain0 = Clock::now();
    const cudaError_t sync_rc = cudaStreamSynchronize(rt->stream);
    if (sync_rc != cudaSuccess) {
      res.drain_ms = elapsed_ms_f64(t_drain0);
      res.error = std::string("cudaStreamSynchronize failed during drain: ") +
                  cudaGetErrorString(sync_rc);
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }
    if (tp2 && rt2) {
      const cudaError_t dev2_rc = cudaSetDevice(dit_gpu2);
      const cudaError_t sync2_rc =
          (dev2_rc == cudaSuccess) ? cudaStreamSynchronize(rt2->stream)
                                   : dev2_rc;
      if (sync2_rc != cudaSuccess) {
        res.drain_ms = elapsed_ms_f64(t_drain0);
        res.error =
            std::string("cudaStreamSynchronize(gpu2) failed during drain: ") +
            cudaGetErrorString(sync2_rc);
        (void)cudaSetDevice(gpu);
        res.guard_stats = graph_guard_stats_locked();
        res.total_ms = elapsed_ms_f64(t_total0);
        return res;
      }
      (void)cudaSetDevice(gpu);
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        const cudaError_t devr_rc = cudaSetDevice(tp_gpus[r]);
        const cudaError_t syncr_rc =
            (devr_rc == cudaSuccess && r < rt_n_ptrs.size() &&
             rt_n_ptrs[r] != nullptr)
                ? cudaStreamSynchronize(rt_n_ptrs[r]->stream)
                : (devr_rc == cudaSuccess ? cudaErrorUnknown : devr_rc);
        if (syncr_rc != cudaSuccess) {
          res.drain_ms = elapsed_ms_f64(t_drain0);
          res.error = "cudaStreamSynchronize(tp_rank" + std::to_string(r) +
                      ") failed during drain: " +
                      cudaGetErrorString(syncr_rc);
          (void)cudaSetDevice(gpu);
          res.guard_stats = graph_guard_stats_locked();
          res.total_ms = elapsed_ms_f64(t_total0);
          return res;
        }
      }
      (void)cudaSetDevice(gpu);
    }
    res.drain_ms = elapsed_ms_f64(t_drain0);

    // 2. 2PC prepare (fail-closed monotonicity & layout epoch check).
    const uint64_t tx_id = next_reload_tx_id_++;
    const uint64_t cur_gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t cur_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    std::string tpc_err;
    if (!tpc_machine_.prepare(
            tx_id, cur_gen + 1, cur_epoch,
            umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
            tpc_err)) {
      res.error = tpc_err;
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }

    // 3. Fail-closed SHA-256 & symbol validation BEFORE mutating dispatch.
    const auto t_load0 = Clock::now();
    HotCubinModule candidate;
    HotCubinModule candidate2;
    std::string load_err;
    const auto req_syms = required_hot_video_symbols();
    if (!candidate.load_from_file(cubin_path, req_syms, expected_sha256,
                                  load_err)) {
      tpc_machine_.abort(tx_id);
      res.load_ms = elapsed_ms_f64(t_load0);
      res.error = load_err;
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }
    if (tp2 && rt2) {
      const cudaError_t d2 = cudaSetDevice(dit_gpu2);
      if (d2 != cudaSuccess ||
          !candidate2.load_from_file(cubin_path, req_syms, candidate.sha256(),
                                     load_err)) {
        (void)cudaSetDevice(gpu);
        candidate.unload();
        tpc_machine_.abort(tx_id);
        res.load_ms = elapsed_ms_f64(t_load0);
        res.error = (d2 != cudaSuccess)
                        ? (std::string("cudaSetDevice(gpu2) failed: ") +
                           cudaGetErrorString(d2))
                        : load_err;
        res.guard_stats = graph_guard_stats_locked();
        res.total_ms = elapsed_ms_f64(t_total0);
        return res;
      }
      (void)cudaSetDevice(gpu);
    }
    // One validated candidate module per generalized TP=N peer rank.
    std::vector<HotCubinModule> candidate_tp;
    if (tp_n) {
      candidate_tp.resize(tp_gpus.size());
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        const cudaError_t dr = cudaSetDevice(tp_gpus[r]);
        if (dr != cudaSuccess ||
            !candidate_tp[r].load_from_file(cubin_path, req_syms,
                                            candidate.sha256(), load_err)) {
          (void)cudaSetDevice(gpu);
          candidate.unload();
          tpc_machine_.abort(tx_id);
          res.load_ms = elapsed_ms_f64(t_load0);
          res.error = (dr != cudaSuccess)
                          ? ("cudaSetDevice(tp_rank" + std::to_string(r) +
                             ") failed: " + cudaGetErrorString(dr))
                          : load_err;
          res.guard_stats = graph_guard_stats_locked();
          res.total_ms = elapsed_ms_f64(t_total0);
          return res;
        }
      }
      (void)cudaSetDevice(gpu);
    }
    res.load_ms = elapsed_ms_f64(t_load0);

    // 4. Safe commit window: invalidate stale CUDA Graphs, swap CUfunction
    //    dispatch table, advance logic_generation, commit 2PC, unload retired
    //    CUmodule — ZERO weight reload!
    invalidate_all_graphs_for_reload();

    HotVideoKernelTable new_tbl = bind_hot_video_table(candidate);
    HotCubinModule retired = std::move(active_hot_mod_);
    active_hot_mod_ = std::move(candidate);
    active_hot_table_ = new_tbl;
    active_cubin_sha256_ = active_hot_mod_.sha256();
    set_hot_video_kernel_table(gpu, &active_hot_table_);

    HotCubinModule retired2;
    if (tp2 && rt2) {
      HotVideoKernelTable new_tbl2 = bind_hot_video_table(candidate2);
      retired2 = std::move(active_hot_mod_gpu2_);
      active_hot_mod_gpu2_ = std::move(candidate2);
      active_hot_table_gpu2_ = new_tbl2;
      set_hot_video_kernel_table(dit_gpu2, &active_hot_table_gpu2_);
    }

    // Generalized TP=N: install the per-device dispatch table on every peer
    // rank (rank 0 already got active_hot_table_ above) and invalidate captured
    // N-way graphs so the next forward recaptures through the new CUfunctions.
    std::vector<HotCubinModule> retired_tp;
    if (tp_n) {
      active_hot_mod_tp_.resize(tp_gpus.size());
      active_hot_table_tp_.resize(tp_gpus.size());
      retired_tp.resize(tp_gpus.size());
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        HotVideoKernelTable new_tbl = bind_hot_video_table(candidate_tp[r]);
        retired_tp[r] = std::move(active_hot_mod_tp_[r]);
        active_hot_mod_tp_[r] = std::move(candidate_tp[r]);
        active_hot_table_tp_[r] = new_tbl;
        set_hot_video_kernel_table(tp_gpus[r], &active_hot_table_tp_[r]);
      }
      if (dit_ws_tp) {
        dit_ws_tp->reset_graphs(/*count_invalidation=*/true,
                               /*keep_warmed=*/false);
      }
    }

    const uint64_t new_gen =
        active_logic_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    (void)tpc_machine_.commit(tx_id, tpc_err);

    (void)cudaSetDevice(gpu);
    retired.unload();
    if (tp2 && rt2 && retired2.loaded()) {
      (void)cudaSetDevice(dit_gpu2);
      retired2.unload();
      (void)cudaSetDevice(gpu);
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        if (r < retired_tp.size() && retired_tp[r].loaded()) {
          (void)cudaSetDevice(tp_gpus[r]);
          retired_tp[r].unload();
        }
      }
      (void)cudaSetDevice(gpu);
    }

    res.committed = true;
    res.logic_generation = new_gen;
    res.incarnation = tpc_machine_.incarnation();
    res.sha256 = active_cubin_sha256_;
    res.guard_stats = graph_guard_stats_locked();
    res.total_ms = elapsed_ms_f64(t_total0);
    return res;
  }

  H3VideoKernelReloadResult rollback_kernels_cubin() {
    const auto t_total0 = Clock::now();
    std::lock_guard<std::mutex> lock(reload_mu_);
    H3VideoKernelReloadResult res;
    const cudaError_t dev_rc = cudaSetDevice(gpu);
    if (dev_rc != cudaSuccess) {
      res.error =
          std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }

    const auto t_drain0 = Clock::now();
    const cudaError_t sync_rc = cudaStreamSynchronize(rt->stream);
    if (sync_rc != cudaSuccess) {
      res.drain_ms = elapsed_ms_f64(t_drain0);
      res.error =
          std::string("cudaStreamSynchronize failed during rollback: ") +
          cudaGetErrorString(sync_rc);
      res.guard_stats = graph_guard_stats_locked();
      res.total_ms = elapsed_ms_f64(t_total0);
      return res;
    }
    if (tp2 && rt2) {
      (void)cudaSetDevice(dit_gpu2);
      const cudaError_t sync2_rc = cudaStreamSynchronize(rt2->stream);
      (void)cudaSetDevice(gpu);
      if (sync2_rc != cudaSuccess) {
        res.drain_ms = elapsed_ms_f64(t_drain0);
        res.error =
            std::string("cudaStreamSynchronize(gpu2) failed during rollback: ") +
            cudaGetErrorString(sync2_rc);
        res.guard_stats = graph_guard_stats_locked();
        res.total_ms = elapsed_ms_f64(t_total0);
        return res;
      }
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        (void)cudaSetDevice(tp_gpus[r]);
        const cudaError_t syncr_rc =
            (r < rt_n_ptrs.size() && rt_n_ptrs[r] != nullptr)
                ? cudaStreamSynchronize(rt_n_ptrs[r]->stream)
                : cudaErrorUnknown;
        (void)cudaSetDevice(gpu);
        if (syncr_rc != cudaSuccess) {
          res.drain_ms = elapsed_ms_f64(t_drain0);
          res.error = "cudaStreamSynchronize(tp_rank" + std::to_string(r) +
                      ") failed during rollback: " +
                      cudaGetErrorString(syncr_rc);
          res.guard_stats = graph_guard_stats_locked();
          res.total_ms = elapsed_ms_f64(t_total0);
          return res;
        }
      }
    }
    res.drain_ms = elapsed_ms_f64(t_drain0);

    invalidate_all_graphs_for_reload();
    // Destroy N-way graph execs before any rank's hot CUmodule is unloaded
    // (the shared helper only covers the legacy dit/dit2/vae workspaces).
    if (tp_n && dit_ws_tp) {
      dit_ws_tp->reset_graphs(/*count_invalidation=*/true,
                             /*keep_warmed=*/false);
    }
    set_hot_video_kernel_table(gpu, nullptr);
    (void)cudaSetDevice(gpu);
    active_hot_mod_.unload();
    active_hot_table_ = HotVideoKernelTable{};
    if (tp2 && rt2) {
      set_hot_video_kernel_table(dit_gpu2, nullptr);
      (void)cudaSetDevice(dit_gpu2);
      active_hot_mod_gpu2_.unload();
      active_hot_table_gpu2_ = HotVideoKernelTable{};
      (void)cudaSetDevice(gpu);
    }
    if (tp_n) {
      for (size_t r = 1; r < tp_gpus.size(); ++r) {
        set_hot_video_kernel_table(tp_gpus[r], nullptr);
        (void)cudaSetDevice(tp_gpus[r]);
        if (r < active_hot_mod_tp_.size()) active_hot_mod_tp_[r].unload();
        if (r < active_hot_table_tp_.size()) {
          active_hot_table_tp_[r] = HotVideoKernelTable{};
        }
      }
      (void)cudaSetDevice(gpu);
    }
    active_cubin_sha256_.clear();

    const uint64_t tx_id = next_reload_tx_id_++;
    const uint64_t cur_gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t cur_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    std::string tpc_err;
    if (tpc_machine_.prepare(
            tx_id, cur_gen + 1, cur_epoch,
            umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
            tpc_err)) {
      (void)tpc_machine_.commit(tx_id, tpc_err);
    }
    const uint64_t new_gen =
        active_logic_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;

    res.committed = true;
    res.logic_generation = new_gen;
    res.incarnation = tpc_machine_.incarnation();
    res.sha256.clear();
    res.guard_stats = graph_guard_stats_locked();
    res.total_ms = elapsed_ms_f64(t_total0);
    return res;
  }

  std::string hot_reload_status_json() const {
    std::lock_guard<std::mutex> lock(reload_mu_);
    const auto st = graph_guard_stats_locked();
    const bool weights_ok =
        (dit != nullptr || dit_tp != nullptr || vvae != nullptr);
    std::ostringstream ss;
    ss << "{"
       << "\"abi_version\":"
       << umminfer::native_hot_reload::kHotReloadAbiVersion << ","
       << "\"logic_generation\":" << st.active_logic_gen << ","
       << "\"layout_epoch\":" << st.active_layout_epoch << ","
       << "\"incarnation\":" << tpc_machine_.incarnation() << ","
       << "\"hot_active\":" << (active_hot_mod_.loaded() ? "true" : "false")
       << ","
       << "\"sha256\":\"" << active_cubin_sha256_ << "\","
       << "\"weights_preserved\":" << (weights_ok ? "true" : "false") << ","
       << "\"dit_loaded\":"
       << ((dit != nullptr || dit_tp != nullptr) ? "true" : "false") << ","
       << "\"video_vae_loaded\":" << (vvae != nullptr ? "true" : "false") << ","
       << "\"audio_vae_loaded\":" << (avae != nullptr ? "true" : "false") << ","
       << "\"fp8\":" << (use_fp8 ? "true" : "false") << ","
       << "\"fp8_vae\":" << (use_fp8_vae ? "true" : "false") << ","
       << "\"tp2\":" << (tp2 ? "true" : "false") << ","
       << "\"tp_n\":" << (tp_n ? "true" : "false") << ","
       << "\"tp_world\":"
       << (tp_n ? static_cast<int>(tp_gpus.size()) : (tp2 ? 2 : 1)) << ","
       << "\"text_encoder_shared\":" << (shared_text ? "true" : "false") << ","
       << "\"guard_replays\":" << st.replays << ","
       << "\"guard_captures\":" << st.captures << ","
       << "\"guard_invalidations\":" << st.guard_invalidations << "}";
    return ss.str();
  }

  // Loads the generalized N-way sharded DiT group exactly once. Rank 0 reuses
  // `rt`; each peer rank owns an H3Runtime created in the constructor. One
  // device-bound WeightStore is kept alive per rank for the engine lifetime.
  void ensure_dit_tp_loaded(long* load_ms_out = nullptr) {
    if (dit_tp) return;
    if (!tp_n || tp_gpus.size() < 2) {
      throw std::runtime_error("ensure_dit_tp_loaded called without tp_n");
    }
    auto t0 = Clock::now();
    const int world = static_cast<int>(tp_gpus.size());
    if (static_cast<int>(rt_n_ptrs.size()) != world) {
      throw std::runtime_error("TP=N runtime vector not initialized");
    }
    dit_ws_n.clear();
    dit_ws_n.reserve(world);
    std::vector<WeightStore*> ws_ptrs(world, nullptr);
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(tp_gpus[r]));
      dit_ws_n.push_back(std::make_unique<WeightStore>(
          *rt_n_ptrs[r], model_dir + "/transformer"));
      ws_ptrs[r] = dit_ws_n.back().get();
    }
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    dit_tp = load_video_dit_tp(ws_ptrs, tp_gpus, use_fp8);
    dit_ws_tp = std::make_unique<VideoDitWorkspaceTp>();
    for (H3Runtime* rrt : rt_n_ptrs) {
      if (rrt) rrt->sync();
    }
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    if (load_ms_out) *load_ms_out += elapsed_ms(t0);
  }

  void ensure_dit_loaded(long* load_ms_out = nullptr) {
    if (tp_n) {
      ensure_dit_tp_loaded(load_ms_out);
      return;
    }
    if (dit && (!tp2 || dit2)) return;
    auto t0 = Clock::now();
    if (tp2) {
      std::exception_ptr err2;
      std::thread t2([&]() {
        try {
          if (!dit2) {
            H3_CUDA_CHECK(cudaSetDevice(dit_gpu2));
            dit_ws2 = std::make_unique<WeightStore>(*rt2, model_dir + "/transformer");
            dit2 = load_video_dit(*dit_ws2, use_fp8, 1, 2);
            rt2->sync();
          }
        } catch (...) {
          err2 = std::current_exception();
        }
      });
      if (!dit) {
        H3_CUDA_CHECK(cudaSetDevice(gpu));
        dit_ws = std::make_unique<WeightStore>(*rt, model_dir + "/transformer");
        dit = load_video_dit(*dit_ws, use_fp8, 0, 2);
        rt->sync();
      }
      t2.join();
      if (err2) std::rethrow_exception(err2);
    } else {
      H3_CUDA_CHECK(cudaSetDevice(gpu));
      dit_ws = std::make_unique<WeightStore>(*rt, model_dir + "/transformer");
      dit = load_video_dit(*dit_ws, use_fp8, 0, 1);
      rt->sync();
    }
    if (load_ms_out) *load_ms_out += elapsed_ms(t0);
  }

  void ensure_layout(int nt, int width, int height, int aligned_frames,
                     bool i2v) {
    if (layout_nt == nt && layout_w == width && layout_h == height &&
        layout_frames == aligned_frames && layout_i2v == i2v) {
      return;
    }
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    cached_layout = build_t2va_layout(nt, height, width, aligned_frames);
    const RuntimeTables rt = build_runtime_tables(cached_layout, nt, i2v);
    const int S = rt.S;
    const RotaryTable dit_rot =
        build_dit_rotary(rt.pos_f, S, 16, 10000.0f);

    ts_idx_d = DeviceBuf({S}, DType::kF32);
    adaln_idx_d = DeviceBuf({S}, DType::kF32);
    cos_d = DeviceBuf({S, 96}, DType::kF32);
    sin_d = DeviceBuf({S, 96}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(ts_idx_d.data, rt.ts_h.data(), S * sizeof(int),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(adaln_idx_d.data, rt.adaln_h.data(),
                             S * sizeof(int), cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(cos_d.data, dit_rot.cos.data(),
                             dit_rot.cos.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin_d.data, dit_rot.sin.data(),
                             dit_rot.sin.size() * sizeof(float),
                             cudaMemcpyHostToDevice));

    if (tp2) {
      H3_CUDA_CHECK(cudaSetDevice(dit_gpu2));
      adaln_idx_d2 = DeviceBuf({S}, DType::kI32);
      cos_d2 = DeviceBuf({S, 96}, DType::kF32);
      sin_d2 = DeviceBuf({S, 96}, DType::kF32);
      H3_CUDA_CHECK(cudaMemcpy(adaln_idx_d2.data, rt.adaln_h.data(),
                               S * sizeof(int), cudaMemcpyHostToDevice));
      H3_CUDA_CHECK(cudaMemcpy(cos_d2.data, dit_rot.cos.data(),
                               dit_rot.cos.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
      H3_CUDA_CHECK(cudaMemcpy(sin_d2.data, dit_rot.sin.data(),
                               dit_rot.sin.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
      H3_CUDA_CHECK(cudaSetDevice(gpu));
    }

    layout_nt = nt;
    layout_w = width;
    layout_h = height;
    layout_frames = aligned_frames;
    layout_i2v = i2v;
  }

  void ensure_encoder_loaded(long* load_ms_out = nullptr) {
    if (venc) return;
    auto t0 = Clock::now();
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    venc_ws = std::make_unique<WeightStore>(*rt, model_dir + "/vae");
    venc = load_video_encoder(*rt, *venc_ws);
    rt->sync();
    if (load_ms_out) *load_ms_out += elapsed_ms(t0);
  }

  // Encodes a batch of prompts with Qwen3VL and populates prompt_cache.
  // On dual-GPU (or large-VRAM single-GPU), uses resident Qwen3VL with 0 load.
  // On 98 GiB single-GPU, swaps DiT out only if free VRAM < 68 GiB, encodes,
  // and releases Qwen3VL so DiT stays resident afterward.
  void encode_prompts_uncached(const std::vector<std::string>& prompts,
                               long* load_ms_out, long* encode_ms_out) {
    if (prompts.empty()) return;

    if (shared_text) {
      auto t1 = Clock::now();
      for (const std::string& prompt : prompts) {
        const std::vector<int> ids = tokenizer->encode_prompt(prompt);
        CachedPromptEmbed entry;
        entry.num_tokens = static_cast<int>(ids.size());
        entry.hidden_bf16 = shared_text->encode_bf16_host(ids);
        prompt_cache.put(prompt, std::move(entry));
      }
      if (encode_ms_out) *encode_ms_out += elapsed_ms(t1);
      return;
    }

    if (te) {
      H3Runtime& trt = dual_gpu ? *te_rt : *rt;
      H3_CUDA_CHECK(cudaSetDevice(trt.device));
      auto t1 = Clock::now();
      for (const std::string& prompt : prompts) {
        const std::vector<int> ids = tokenizer->encode_prompt(prompt);
        const int nt = static_cast<int>(ids.size());
        DeviceBuf text_dev({nt, kTeHidden}, DType::kBF16);
        text_encode(trt, *te, ids, text_dev.bf16());
        trt.sync();
        CachedPromptEmbed entry;
        entry.num_tokens = nt;
        entry.hidden_bf16.resize(static_cast<size_t>(nt) * kTeHidden);
        H3_CUDA_CHECK(cudaMemcpy(entry.hidden_bf16.data(), text_dev.data,
                                 entry.hidden_bf16.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost));
        prompt_cache.put(prompt, std::move(entry));
      }
      if (encode_ms_out) *encode_ms_out += elapsed_ms(t1);
      return;
    }

    // Single-GPU on-demand text encode (or keep resident if huge VRAM >= 135 GiB)
    H3_CUDA_CHECK(cudaSetDevice(gpu));
    size_t free_b = 0, total_b = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const bool dit_resident = (dit != nullptr || dit_tp != nullptr);
    if (free_b < kTextEncoderMinFreeBytes && dit_resident) {
      // Temporarily release DiT + workspace so 63 GiB Qwen3VL fits cleanly.
      if (dit_work) {
        retired_replays_ += dit_work->graph_guard_stats.replays;
        retired_captures_ += dit_work->graph_guard_stats.captures;
        retired_invalidations_ +=
            dit_work->graph_guard_stats.guard_invalidations;
      }
      if (dit_ws_tp) {
        retired_replays_ += dit_ws_tp->graph_stats.replays;
        retired_captures_ += dit_ws_tp->graph_stats.captures;
        retired_invalidations_ += dit_ws_tp->graph_stats.guard_invalidations;
      }
      dit_work.reset();
      dit.reset();
      dit_ws.reset();
      // Release the whole N-way group; ensure_dit_loaded reloads it on the
      // next generate(). Peer H3Runtimes stay alive.
      dit_ws_tp.reset();
      dit_tp.reset();
      dit_ws_n.clear();
      if (tp_n) {
        for (size_t r = 1; r < rt_n_ptrs.size(); ++r) {
          if (rt_n_ptrs[r]) (void)cudaStreamSynchronize(rt_n_ptrs[r]->stream);
        }
      }
      H3_CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto t0 = Clock::now();
    auto tmp_te_ws = std::make_unique<WeightStore>(*rt, model_dir + "/text_encoder");
    auto tmp_te = load_text_encoder(*tmp_te_ws);
    rt->sync();
    if (load_ms_out) *load_ms_out += elapsed_ms(t0);

    auto t1 = Clock::now();
    for (const std::string& prompt : prompts) {
      const std::vector<int> ids = tokenizer->encode_prompt(prompt);
      const int nt = static_cast<int>(ids.size());
      DeviceBuf text_dev({nt, kTeHidden}, DType::kBF16);
      text_encode(*rt, *tmp_te, ids, text_dev.bf16());
      rt->sync();
      CachedPromptEmbed entry;
      entry.num_tokens = nt;
      entry.hidden_bf16.resize(static_cast<size_t>(nt) * kTeHidden);
      H3_CUDA_CHECK(cudaMemcpy(entry.hidden_bf16.data(), text_dev.data,
                               entry.hidden_bf16.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost));
      prompt_cache.put(prompt, std::move(entry));
    }
    if (encode_ms_out) *encode_ms_out += elapsed_ms(t1);

    // Keep Qwen3VL resident on the same GPU if plenty of VRAM remains for DiT!
    H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b >= 60ull * 1024ull * 1024ull * 1024ull) {
      te_ws = std::move(tmp_te_ws);
      te = std::move(tmp_te);
    }
  }
};

H3VideoResidentEngine::H3VideoResidentEngine(
    const std::string& model_dir, int gpu, int text_gpu, bool fp8,
    size_t prompt_cache_capacity, int dit_gpu2,
    std::shared_ptr<h3::SharedH3TextEncoder> shared_text)
    : H3VideoResidentEngine(model_dir, gpu, text_gpu, fp8,
                            prompt_cache_capacity, dit_gpu2,
                            /*dit_gpus=*/{}, std::move(shared_text)) {}

H3VideoResidentEngine::H3VideoResidentEngine(const std::string& model_dir,
                                             int gpu, int text_gpu, bool fp8,
                                             size_t prompt_cache_capacity,
                                             int dit_gpu2,
                                             const std::vector<int>& dit_gpus,
                                             std::shared_ptr<h3::SharedH3TextEncoder>
                                                 shared_text)
    : impl_(std::make_unique<Impl>(prompt_cache_capacity)) {
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.gpu = gpu;
  m.shared_text = std::move(shared_text);
  m.text_gpu = m.shared_text ? m.shared_text->device()
                             : ((text_gpu >= 0) ? text_gpu : gpu);
  m.dual_gpu = (m.text_gpu != m.gpu);
  m.use_fp8 = env_flag_enabled("UMM_H3_VIDEO_FP8", fp8);
  m.use_fp8_vae = env_flag_enabled("UMM_H3_VIDEO_FP8_VAE", m.use_fp8);

  // Explicit dit_gpus > UMM_H3_VIDEO_DIT_GPUS > legacy dit_gpu2/env TP=2.
  const DitGpuResolution dit_res =
      resolve_dit_gpu_list(gpu, dit_gpus, dit_gpu2, m.use_fp8);
  m.dit_gpu2 = dit_res.legacy_gpu2;
  m.tp2 = (dit_res.mode == DitWiringMode::kLegacyTp2);
  m.tp_n = (dit_res.mode == DitWiringMode::kNWay);
  if (m.tp_n) m.tp_gpus = dit_res.gpus;

  m.tokenizer = std::make_unique<H3Tokenizer>(model_dir + "/tokenizer");

  std::vector<float> vae_mean, vae_std, audio_mean, audio_std;
  read_norm_stats(model_dir + "/vae/config.json", vae_mean, vae_std);
  read_norm_stats(model_dir + "/audio_vae/config.json", audio_mean, audio_std);

  if (m.dual_gpu && !m.shared_text) {
    m.te_rt = std::make_unique<H3Runtime>(m.text_gpu);
    m.te_ws = std::make_unique<WeightStore>(*m.te_rt, model_dir + "/text_encoder");
    m.te = load_text_encoder(*m.te_ws);
    m.te_rt->sync();
  }

  if (m.tp2) {
    m.rt2 = std::make_unique<H3Runtime>(m.dit_gpu2);
  }

  H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  m.rt = std::make_unique<H3Runtime>(m.gpu);

  if (m.tp_n) {
    const int world = static_cast<int>(m.tp_gpus.size());
    m.rt_n.resize(world);
    m.rt_n_ptrs.assign(world, nullptr);
    m.rt_n_ptrs[0] = m.rt.get();  // rank 0 shares the engine runtime
    m.active_hot_mod_tp_.resize(world);
    m.active_hot_table_tp_.resize(world);
    for (int r = 1; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(m.tp_gpus[r]));
      m.rt_n[r] = std::make_unique<H3Runtime>(m.tp_gpus[r]);
      m.rt_n_ptrs[r] = m.rt_n[r].get();
    }
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  }

  m.v_mean_d = DeviceBuf({kVideoLatentChannels}, DType::kF32);
  m.v_std_d = DeviceBuf({kVideoLatentChannels}, DType::kF32);
  m.v_mean_host = vae_mean;
  m.v_std_host = vae_std;
  H3_CUDA_CHECK(cudaMemcpy(m.v_mean_d.data, vae_mean.data(),
                           kVideoLatentChannels * sizeof(float),
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(m.v_std_d.data, vae_std.data(),
                           kVideoLatentChannels * sizeof(float),
                           cudaMemcpyHostToDevice));

  m.a_mean_d = DeviceBuf({kAudioLatentChannels}, DType::kF32);
  m.a_std_d = DeviceBuf({kAudioLatentChannels}, DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(m.a_mean_d.data, audio_mean.data(),
                           kAudioLatentChannels * sizeof(float),
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(m.a_std_d.data, audio_std.data(),
                           kAudioLatentChannels * sizeof(float),
                           cudaMemcpyHostToDevice));

  // Always keep 3D Video VAE (FP8 when enabled) + BigVGAN Audio VAE resident.
  // In TP=2 mode, place Audio VAE on GPU 2 so AudioVAE overlaps 100% with VideoVAE!
  // In TP=N DP tile mode, every DiT peer also holds an FP8 VideoVAE replica
  // (~2 GiB) and AudioVAE is placed on the last rank so its 14 ms decode
  // overlaps the multi-GPU tile ViT critical path.
  m.vae_ws = std::make_unique<WeightStore>(*m.rt, model_dir + "/vae");
  m.vvae = load_video_vae(*m.vae_ws, m.use_fp8_vae);
  if (m.tp_n) {
    const int world = static_cast<int>(m.tp_gpus.size());
    m.vae_ws_tp.resize(world - 1);
    m.vvae_tp.resize(world - 1);
    for (int r = 1; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(m.tp_gpus[r]));
      m.vae_ws_tp[r - 1] = std::make_unique<WeightStore>(
          *m.rt_n_ptrs[r], model_dir + "/vae");
      m.vvae_tp[r - 1] =
          load_video_vae(*m.vae_ws_tp[r - 1], m.use_fp8_vae);
      m.rt_n_ptrs[r]->sync();
    }
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  }
  H3Runtime* avae_rt_ptr = m.rt.get();
  if (m.tp2) {
    avae_rt_ptr = m.rt2.get();
  } else if (m.tp_n) {
    // Dedicated stream/context handle on the last peer device so AudioVAE
    // overlap cannot interfere with that rank's VAE graph capture.
    const int last_gpu = m.tp_gpus[m.tp_gpus.size() - 1];
    H3_CUDA_CHECK(cudaSetDevice(last_gpu));
    m.avae_rt_n = std::make_unique<H3Runtime>(last_gpu);
    avae_rt_ptr = m.avae_rt_n.get();
  }
  H3Runtime& avae_rt = *avae_rt_ptr;
  H3_CUDA_CHECK(cudaSetDevice(avae_rt.device));
  m.avae_ws = std::make_unique<WeightStore>(avae_rt, model_dir + "/audio_vae");
  m.avae = load_audio_vae(avae_rt, *m.avae_ws);
  H3_CUDA_CHECK(cudaSetDevice(m.gpu));

  // On dual-GPU (or large-VRAM single GPU >= 135 GiB), load DiT immediately in
  // constructor. On 98 GiB single-GPU, DiT loads once right after the first
  // prompt encode (avoiding loading DiT twice on cold start) and stays resident
  // for all subsequent requests.
  size_t free_b = 0, total_b = 0;
  H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (m.dual_gpu || free_b >= 130ull * 1024ull * 1024ull * 1024ull) {
    m.ensure_dit_loaded();
  }
  m.rt->sync();
  if (m.rt2) m.rt2->sync();
  if (m.tp_n) {
    for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r) {
      if (m.rt_n_ptrs[r]) m.rt_n_ptrs[r]->sync();
    }
  }
}

H3VideoResidentEngine::~H3VideoResidentEngine() = default;

void H3VideoResidentEngine::preencode_prompts(
    const std::vector<std::string>& prompts) {
  Impl& m = *impl_;
  std::vector<std::string> missing;
  missing.reserve(prompts.size());
  for (const std::string& p : prompts) {
    if (!m.prompt_cache.get(p)) missing.push_back(p);
  }
  if (!missing.empty()) {
    m.encode_prompts_uncached(missing, nullptr, nullptr);
  }
  m.ensure_dit_loaded();
}

void H3VideoResidentEngine::test_seed_prompt_embedding(
    const std::string& prompt, const uint16_t* hidden_bf16, int num_tokens) {
  Impl& m = *impl_;
  CachedPromptEmbed entry;
  entry.num_tokens = num_tokens;
  entry.hidden_bf16.assign(hidden_bf16,
                            hidden_bf16 + static_cast<size_t>(num_tokens) *
                                              kTeHidden);
  m.prompt_cache.put(prompt, std::move(entry));
}

void H3VideoResidentEngine::generate(const H3VideoParams& p,
                                     H3VideoTimings* tm) {
  const auto t_total0 = Clock::now();
  Impl& m = *impl_;
  if (p.width % kCanvasMultiple != 0 || p.height % kCanvasMultiple != 0) {
    throw std::invalid_argument("width and height must be multiples of 32");
  }
  if (p.steps < 2) {
    throw std::invalid_argument("steps must be >= 2");
  }

  const float teacache_thresh = resolve_teacache_thresh(p.teacache_thresh);
  const int aligned_frames = align_num_frames(p.frames);

  // Fail-closed anchor integrity before any model work.
  verify_anchor_integrity(p);
  const bool i2v = !p.first_frame_bytes.empty();
  long vae_encode_ms = 0;

  long load_ms = 0;
  long text_encode_ms = 0;
  bool cache_hit = false;

  const CachedPromptEmbed* cached = m.prompt_cache.get(p.prompt);
  if (cached) {
    cache_hit = true;
  } else {
    m.encode_prompts_uncached({p.prompt}, &load_ms, &text_encode_ms);
    cached = m.prompt_cache.get(p.prompt);
  }

  m.ensure_dit_loaded(&load_ms);
  H3_CUDA_CHECK(cudaSetDevice(m.gpu));

  size_t total_vram = 0, min_free_vram = 0;
  auto sample_vram = [&]() {
    size_t fr = 0, tot = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    total_vram = tot;
    if (min_free_vram == 0 || fr < min_free_vram) min_free_vram = fr;
  };
  sample_vram();

  const int Nt = cached->num_tokens;
  m.ensure_layout(Nt, p.width, p.height, aligned_frames, i2v);
  const VideoPackedLayout& layout = m.cached_layout;
  const int lf = layout.num_latent_frames;
  const int lh = layout.latent_h;
  const int lw = layout.latent_w;
  const int Na_per_ch = layout.num_audio_latents;
  const int Na = layout.num_audio_rows;
  const int Nv_gen = layout.num_video_rows;
  const int Ncond = i2v ? layout.rows_per_frame : 0;
  const int Nv = Nv_gen + Ncond;  // video segment handed to the DiT
  const int num_t = i2v ? 3 : 2;
  const int S = layout.seq_len + Ncond;

  // FL2VA first-frame anchor: decode/crop/resize -> FP32 encoder -> normalize
  // with latents_mean/std -> patchify -> pin at t=0.999 noise augmentation.
  std::vector<float> cond_rows_host;
  if (i2v) {
    auto t_enc0 = Clock::now();
    m.ensure_encoder_loaded(&load_ms);
    std::vector<float> chw =
        prepare_first_frame_chw(p.first_frame_bytes, p.width, p.height);
    std::vector<float> cond_cthw = video_vae_encode_first_frame(
        *m.rt, *m.venc, chw.data(), p.height, p.width);
    // cond_cthw is [24, 1, lh, lw] contiguous.
    std::vector<float> normed(cond_cthw.size());
    for (size_t i = 0; i < cond_cthw.size(); ++i) {
      const int c = static_cast<int>(i / static_cast<size_t>(lh * lw));
      normed[i] = (cond_cthw[i] - m.v_mean_host[c]) / m.v_std_host[c];
    }
    cond_rows_host = patchify_video_latents_host(normed, kVideoLatentChannels,
                                                1, lh, lw);
    vae_encode_ms = elapsed_ms(t_enc0);
  }

  const FlowSchedule v_sched = build_flow_schedule(p.steps, kVideoFlowShift);
  const FlowSchedule a_sched = build_flow_schedule(p.steps, kAudioFlowShift);
  const int num_denoise_steps = static_cast<int>(
      std::min(v_sched.timesteps.size(), a_sched.timesteps.size()));

  std::vector<float> init_vid_host, init_aud_host;
  load_optional_init_latents(p, lf, lh, lw, Na, init_vid_host, init_aud_host);

  DeviceBuf text_raw_d({Nt, kTeHidden}, DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      text_raw_d.data, cached->hidden_bf16.data(),
      cached->hidden_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice,
      m.rt->stream));
  DeviceBuf refined_text_d({Nt, kDitHidden}, DType::kBF16);

  DeviceBuf v_latent_d({kVideoLatentChannels, lf, lh, lw}, DType::kF32);
  DeviceBuf v_rows_d({Nv, kVideoPatchDim}, DType::kF32);
  DeviceBuf v_vel_d({Nv, kVideoPatchDim}, DType::kF32);
  DeviceBuf a_rows_d({Na, kAudioLatentChannels}, DType::kF32);
  DeviceBuf a_vel_d({Na, kAudioLatentChannels}, DType::kF32);
  DeviceBuf a_planar_d({kAudioChannels, kAudioLatentChannels, Na_per_ch},
                       DType::kF32);
  DeviceBuf sin_emb_d({num_t, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hid_d({num_t, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb_d({num_t, kDitTimeDim}, DType::kF32);

  // Anchor rows live in the prefix of v_rows_d and are never stepped.
  DeviceBuf cond_noise_d;
  if (i2v) {
    const size_t cond_elems = static_cast<size_t>(Ncond) * kVideoPatchDim;
    DeviceBuf cond_z_d({Ncond, kVideoPatchDim}, DType::kF32);
    cond_noise_d = DeviceBuf({Ncond, kVideoPatchDim}, DType::kF32);
    H3_CUDA_CHECK(cudaMemcpyAsync(cond_z_d.data, cond_rows_host.data(),
                                  cond_elems * sizeof(float),
                                  cudaMemcpyHostToDevice, m.rt->stream));
    randn_f32_philox(cond_noise_d.f32(), p.seed ^ 0x9e3779b97f4a7c15ULL,
                     cond_elems, m.rt->stream);
    apply_cond_aug(*m.rt, cond_z_d.f32(), cond_noise_d.f32(), kCondNoiseAug,
                   cond_elems);
    H3_CUDA_CHECK(cudaMemcpyAsync(v_rows_d.data, cond_z_d.data,
                                  cond_elems * sizeof(float),
                                  cudaMemcpyDeviceToDevice, m.rt->stream));
  }

  if (m.tp_n) {
    if (!m.dit_ws_tp) m.dit_ws_tp = std::make_unique<VideoDitWorkspaceTp>();
    m.dit_ws_tp->ensure(m.tp_gpus, Nt, Na, Nv, num_t, m.dit_tp->fp8);
  } else {
    if (!m.dit_work) m.dit_work = std::make_unique<VideoDitWorkspace>();
    m.dit_work->ensure(m.gpu, Nt, Na, Nv, num_t, m.dit->fp8,
                       m.tp2 ? 2 : 1);
    if (m.tp2) {
      if (!m.dit_work2) m.dit_work2 = std::make_unique<VideoDitWorkspace>();
      m.dit_work2->ensure(m.dit_gpu2, Nt, Na, Nv, num_t, m.dit2->fp8, 2);
      H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    }
  }
  sample_vram();

  const uint64_t logic_gen =
      m.active_logic_gen_.load(std::memory_order_acquire);
  const uint64_t layout_epoch =
      m.active_layout_epoch_.load(std::memory_order_acquire);

  long dit_ms = 0;
  int dit_evals = 0;
  const int total_runs = 1 + std::max(0, p.warmup_runs);
  for (int run = 0; run < total_runs; ++run) {
    H3_CUDA_CHECK(cudaSetDevice(m.gpu));
    if (!init_vid_host.empty()) {
      H3_CUDA_CHECK(cudaMemcpyAsync(v_latent_d.data, init_vid_host.data(),
                                    init_vid_host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, m.rt->stream));
    } else {
      randn_f32_philox(v_latent_d.f32(), p.seed,
                       static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw,
                       m.rt->stream);
    }
    patchify_video_3d_f32(v_latent_d.f32(),
                          v_rows_d.f32() +
                              static_cast<size_t>(Ncond) * kVideoPatchDim,
                          kVideoLatentChannels, lf, lh, lw, m.rt->stream);

    if (!init_aud_host.empty()) {
      H3_CUDA_CHECK(cudaMemcpyAsync(a_rows_d.data, init_aud_host.data(),
                                    init_aud_host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, m.rt->stream));
    } else {
      randn_f32_philox(a_rows_d.f32(), p.seed + 1,
                       static_cast<size_t>(Na) * kAudioLatentChannels,
                       m.rt->stream);
    }
    m.rt->sync();
    if (m.tp2) m.rt2->sync();
    if (m.tp_n) {
      for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r) {
        if (m.rt_n_ptrs[r]) m.rt_n_ptrs[r]->sync();
      }
    }

    auto t_den = Clock::now();
    const H3VideoDiT& dit_ref =
        m.tp_n ? *m.dit_tp->ranks[0] : *m.dit;
    VideoDitWorkspace& refine_work =
        m.tp_n ? *m.dit_ws_tp->w[0] : *m.dit_work;
    video_dit_refine_text(*m.rt, dit_ref, text_raw_d.bf16(), Nt,
                          refined_text_d.bf16(), refine_work);
    dit_evals = run_dit_denoise_loop(
        *m.rt, dit_ref, m.tp_n ? nullptr : m.dit_work.get(), v_sched,
        a_sched, refined_text_d.bf16(), Nt, Na, Nv, m.cos_d.f32(),
        m.sin_d.f32(), static_cast<const int*>(m.adaln_idx_d.data),
        static_cast<const int*>(m.ts_idx_d.data), v_rows_d.f32(),
        a_rows_d.f32(), v_vel_d.f32(), a_vel_d.f32(), sin_emb_d.f32(),
        temb_hid_d.f32(), temb_d.f32(), teacache_thresh, num_t, Ncond,
        m.tp2 ? m.rt2.get() : nullptr, m.tp2 ? m.dit2.get() : nullptr,
        m.tp2 ? m.dit_work2.get() : nullptr,
        m.tp2 ? m.cos_d2.f32() : nullptr, m.tp2 ? m.sin_d2.f32() : nullptr,
        m.tp2 ? m.adaln_idx_d2.i32() : nullptr, logic_gen, layout_epoch,
        m.tp_n ? m.dit_tp.get() : nullptr,
        m.tp_n ? m.dit_ws_tp.get() : nullptr,
        m.tp_n ? &m.rt_n_ptrs : nullptr);
    m.rt->sync();
    if (m.tp2) m.rt2->sync();
    if (m.tp_n) {
      for (size_t r = 1; r < m.rt_n_ptrs.size(); ++r) {
        if (m.rt_n_ptrs[r]) m.rt_n_ptrs[r]->sync();
      }
    }
    dit_ms = elapsed_ms(t_den);
  }

  H3_CUDA_CHECK(cudaSetDevice(m.gpu));
  unpatchify_video_3d_f32(
      v_rows_d.f32() + static_cast<size_t>(Ncond) * kVideoPatchDim,
      v_latent_d.f32(), kVideoLatentChannels, lf, lh, lw, m.rt->stream);
  latent_denorm_f32(v_latent_d.f32(), m.v_mean_d.f32(), m.v_std_d.f32(),
                    kVideoLatentChannels, lf * lh * lw, m.rt->stream);
  unpack_denorm_audio_rows_f32(a_rows_d.f32(), a_planar_d.f32(),
                               m.a_mean_d.f32(), m.a_std_d.f32(),
                               kAudioChannels, Na_per_ch, kAudioLatentChannels,
                               m.rt->stream);

  std::vector<float> denoised_video_latents_host(
      static_cast<size_t>(kVideoLatentChannels) * lf * lh * lw);
  std::vector<float> denoised_audio_latents_host(
      static_cast<size_t>(kAudioChannels) * kAudioLatentChannels * Na_per_ch);
  H3_CUDA_CHECK(cudaMemcpyAsync(
      denoised_video_latents_host.data(), v_latent_d.data,
      denoised_video_latents_host.size() * sizeof(float),
      cudaMemcpyDeviceToHost, m.rt->stream));
  H3_CUDA_CHECK(cudaMemcpyAsync(
      denoised_audio_latents_host.data(), a_planar_d.data,
      denoised_audio_latents_host.size() * sizeof(float),
      cudaMemcpyDeviceToHost, m.rt->stream));
  m.rt->sync();

  // 3D Video VAE Decode + BigVGAN Audio VAE Decode
  // TP=N: data-parallel spatial tiles across all DiT peers; AudioVAE runs
  // concurrently on the last rank. TP=2: AudioVAE on GPU 2 concurrently.
  if (!m.vae_work) m.vae_work = std::make_unique<VideoVaeTileWorkspace>();
  int decoded_frames = 0;
  long video_vae_ms = 0;
  long audio_vae_ms = 0;
  std::vector<float> decoded_video_cthw;
  std::vector<float> decoded_audio_stereo;

  if (m.tp_n && m.tp_gpus.size() >= 2) {
    const int world = static_cast<int>(m.tp_gpus.size());
    while (static_cast<int>(m.vae_work_peer.size()) < world - 1) {
      m.vae_work_peer.push_back(std::make_unique<VideoVaeTileWorkspace>());
    }
    VideoVaeCluster cl;
    cl.gpus = m.tp_gpus;
    cl.rts = m.rt_n_ptrs;
    cl.models.resize(world);
    cl.ws.resize(world);
    cl.models[0] = m.vvae.get();
    cl.ws[0] = m.vae_work.get();
    for (int r = 1; r < world; ++r) {
      cl.models[r] = m.vvae_tp[r - 1].get();
      cl.ws[r] = m.vae_work_peer[r - 1].get();
    }

    H3Runtime& audio_rt = *m.avae_rt_n;
    std::exception_ptr avae_err;
    auto t_both = Clock::now();
    std::thread audio_thr([&]() {
      try {
        auto t_a0 = Clock::now();
        decoded_audio_stereo = audio_vae_decode(
            audio_rt, *m.avae, denoised_audio_latents_host.data(),
            kAudioChannels, Na_per_ch);
        audio_vae_ms = elapsed_ms(t_a0);
      } catch (...) {
        avae_err = std::current_exception();
      }
    });
    // RAII join so a VAE decode throw cannot leave a joinable thread (which
    // would std::terminate) or escape without joining the audio worker.
    struct JoinGuard {
      std::thread& t;
      ~JoinGuard() {
        if (t.joinable()) t.join();
      }
    } join_guard{audio_thr};
    auto t_vvae = Clock::now();
    decoded_video_cthw = video_vae_decode(
        *m.rt, *m.vvae, denoised_video_latents_host.data(), lf, lh, lw,
        &decoded_frames, p.use_vae_tiling, m.vae_work.get(), logic_gen,
        layout_epoch, &cl);
    video_vae_ms = elapsed_ms(t_vvae);
    audio_thr.join();
    if (avae_err) std::rethrow_exception(avae_err);
    const long both_ms = elapsed_ms(t_both);
    audio_vae_ms = std::max(0L, both_ms - video_vae_ms);
    sample_vram();
  } else if (m.tp2) {
    std::exception_ptr avae_err;
    auto t_both = Clock::now();
    std::thread audio_thr([&]() {
      try {
        auto t_a0 = Clock::now();
        decoded_audio_stereo = audio_vae_decode(
            *m.rt2, *m.avae, denoised_audio_latents_host.data(),
            kAudioChannels, Na_per_ch);
        audio_vae_ms = elapsed_ms(t_a0);
      } catch (...) {
        avae_err = std::current_exception();
      }
    });
    struct JoinGuard2 {
      std::thread& t;
      ~JoinGuard2() {
        if (t.joinable()) t.join();
      }
    } join_guard{audio_thr};
    auto t_vvae = Clock::now();
    decoded_video_cthw = video_vae_decode(
        *m.rt, *m.vvae, denoised_video_latents_host.data(), lf, lh, lw,
        &decoded_frames, p.use_vae_tiling, m.vae_work.get(), logic_gen,
        layout_epoch);
    video_vae_ms = elapsed_ms(t_vvae);
    audio_thr.join();
    if (avae_err) std::rethrow_exception(avae_err);
    // AudioVAE ran overlapped behind VideoVAE; report wall delta if any.
    const long both_ms = elapsed_ms(t_both);
    audio_vae_ms = std::max(0L, both_ms - video_vae_ms);
    sample_vram();
  } else {
    auto t_vvae = Clock::now();
    decoded_video_cthw = video_vae_decode(
        *m.rt, *m.vvae, denoised_video_latents_host.data(), lf, lh, lw,
        &decoded_frames, p.use_vae_tiling, m.vae_work.get(), logic_gen,
        layout_epoch);
    video_vae_ms = elapsed_ms(t_vvae);
    sample_vram();

    auto t_avae = Clock::now();
    decoded_audio_stereo = audio_vae_decode(
        *m.rt, *m.avae, denoised_audio_latents_host.data(), kAudioChannels,
        Na_per_ch);
    audio_vae_ms = elapsed_ms(t_avae);
    sample_vram();
  }

  auto t_mux0 = Clock::now();
  write_video_and_audio_outputs(p, decoded_video_cthw, decoded_frames,
                                decoded_audio_stereo, Na_per_ch);
  const long mux_ms = elapsed_ms(t_mux0);

  if (tm) {
    tm->load_ms = load_ms;
    tm->text_encode_ms = text_encode_ms;
    tm->dit_ms = dit_ms;
    tm->video_vae_ms = video_vae_ms;
    tm->vae_encode_ms = vae_encode_ms;
    tm->audio_vae_ms = audio_vae_ms;
    tm->mux_ms = mux_ms;
    tm->total_ms = elapsed_ms(t_total0);
    tm->peak_vram_bytes =
        (total_vram > min_free_vram) ? (total_vram - min_free_vram) : 0;
    tm->resolved_frames = decoded_frames;
    tm->dit_steps = num_denoise_steps;
    tm->seq_len = S;
    tm->dit_evals = dit_evals;
    tm->prompt_cache_hit = cache_hit;
  }
}

H3VideoKernelReloadResult H3VideoResidentEngine::reload_kernels_cubin(
    const std::string& cubin_path, const std::string& expected_sha256) {
  return impl_->reload_kernels_cubin(cubin_path, expected_sha256);
}

H3VideoKernelReloadResult H3VideoResidentEngine::rollback_kernels_cubin() {
  return impl_->rollback_kernels_cubin();
}

std::string H3VideoResidentEngine::hot_reload_status_json() const {
  return impl_->hot_reload_status_json();
}

umminfer::native_hot_reload::CudaGraphGuardStats
H3VideoResidentEngine::graph_guard_stats() const {
  std::lock_guard<std::mutex> lock(impl_->reload_mu_);
  return impl_->graph_guard_stats_locked();
}

uint64_t H3VideoResidentEngine::bump_logic_generation() {
  return impl_->active_logic_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
}

uint64_t H3VideoResidentEngine::bump_layout_epoch() {
  return impl_->active_layout_epoch_.fetch_add(1, std::memory_order_acq_rel) +
         1;
}

}  // namespace umminfer::h3_video
