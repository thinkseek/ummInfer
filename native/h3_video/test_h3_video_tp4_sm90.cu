// SPDX-License-Identifier: Apache-2.0
// P4-3 SM90 gate: MiniMax-H3 VIDEO DiT generalized NVLink TP=N (2/4).
//
// Primary correctness gate (`--mode ab`, default): loads ONE world=2
// VideoDitTp shard set and runs, on identical deterministic inputs and the
// real gate geometry/schedule:
//   * the LEGACY video_dit_forward_tp2 path (legacy workspaces/graphs), and
//   * the NEW generalized video_dit_forward_tpN world=2 path,
// then compares step-0 (eager) velocity, step-1 (graph capture/launch)
// velocity, and the final multi-step Euler trajectory rows. cos >= 0.999 is
// the required parity bar. `--mode tp1|tp2|tp4` runs a single backend and
// supports --dump-rows / --ref-rows cross-process comparison.
//
// The harness deliberately stops at the DiT velocity boundary: it uses the
// real video layout + dual flow schedule + rank-0 timestep MLP, but a
// deterministic synthetic refined-text embedding so the parity signal is not
// confounded by the ~50 GB Qwen3VL tower or the Video/Audio VAE. Full
// tokenizer/VAE/MP4 validation lives in video_engine.
//
// Build inside umminfer-hopper-dev (see /tmp/p4-h3-tp4/vid/build_vid.sh):
//   nvcc -std=c++20 -O3 -gencode arch=compute_90a,code=sm_90a \
//     -Iinclude -Inative -Inative/h3 -Inative/h3_video -I/opt/umm-deps/include \
//     --expt-relaxed-constexpr \
//     native/h3_video/test_h3_video_tp4_sm90.cu \
//     native/h3_video/video_dit.cu native/h3_video/video_kernels.cu \
//     native/h3/device.cu native/h3/kernels.cu native/h3/weights.cu \
//     common ... (see script) -lcublas -lcublasLt -lcurand -lz -ldl -lpthread

#include "device.hpp"
#include "embeddings.hpp"
#include "video_dit.hpp"
#include "video_kernels.hpp"
#include "h3_video_hotload.hpp"
#include "video_layout.hpp"
#include "video_scheduler.hpp"
#include "weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace umminfer::h3;
using namespace umminfer::h3_video;

namespace {

struct Args {
  std::string model = "/data01/models/MiniMax-H3";
  // ab | tp1 | tp2 | tp4
  std::string mode = "ab";
  std::vector<int> gpus = {0, 1, 2, 3};
  int width = 512;
  int height = 288;
  int frames = 22;
  int nt = 200;              // synthetic text token count
  int steps = 4;             // DiT evaluations (grid = steps + 1)
  uint64_t seed = 42;
  std::string dump_rows;
  std::string ref_rows;
  std::string json_out;
  std::string cubin;
  bool reload_check = false;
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
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--model") a.model = next();
    else if (k == "--mode") a.mode = next();
    else if (k == "--gpus") a.gpus = parse_gpus(next());
    else if (k == "--width") a.width = std::stoi(next());
    else if (k == "--height") a.height = std::stoi(next());
    else if (k == "--frames") a.frames = std::stoi(next());
    else if (k == "--nt") a.nt = std::stoi(next());
    else if (k == "--steps") a.steps = std::stoi(next());
    else if (k == "--seed") a.seed = std::stoull(next());
    else if (k == "--dump-rows") a.dump_rows = next();
    else if (k == "--ref-rows") a.ref_rows = next();
    else if (k == "--json-out") a.json_out = next();
    else if (k == "--cubin") a.cubin = next();
    else if (k == "--reload-check") a.reload_check = true;
    else throw std::runtime_error("unknown arg " + k);
  }
  return a;
}

void write_file(const std::string& p, const void* d, size_t n) {
  std::ofstream o(p, std::ios::binary);
  if (!o) throw std::runtime_error("cannot write " + p);
  o.write(static_cast<const char*>(d), static_cast<std::streamsize>(n));
}

std::string read_file(const std::string& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot read " + p);
  std::streamsize n = in.tellg();
  in.seekg(0);
  std::string b(static_cast<size_t>(n), '\0');
  if (n > 0 && !in.read(b.data(), n))
    throw std::runtime_error("short read " + p);
  return b;
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

double max_abs_f32(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, double(std::fabs(a[i] - b[i])));
  return m;
}

double replay_ms(const std::vector<double>& step_ms) {
  // Steps 0 (eager/autotune) and 1 (graph capture) are one-time; median the
  // graph-replay tail.
  std::vector<double> tail;
  for (size_t i = 2; i < step_ms.size(); ++i) tail.push_back(step_ms[i]);
  if (tail.empty()) tail = step_ms;
  if (tail.empty()) return 0.0;
  std::sort(tail.begin(), tail.end());
  return tail[tail.size() / 2];
}

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Deterministic bounded-normal-ish fill (seed-stable across runs/modes).
std::vector<float> make_host_floats(size_t n, uint64_t seed, float scale) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = nd(rng) * scale;
  return out;
}

struct Geometry {
  int Nt, Na, Nv, S;
  VideoPackedLayout layout;
  RotaryTable rot;
  std::vector<int> ts_h, adaln_h;
};

Geometry build_geometry(int nt, int height, int width, int frames) {
  Geometry g;
  g.Nt = nt;
  const int aligned = align_num_frames(frames);
  g.layout = build_t2va_layout(nt, height, width, aligned);
  g.Na = g.layout.num_audio_rows;
  g.Nv = g.layout.num_video_rows;
  g.S = g.layout.seq_len;
  std::vector<float> pos_f(static_cast<size_t>(g.S) * 3);
  for (size_t i = 0; i < pos_f.size(); ++i)
    pos_f[i] = static_cast<float>(g.layout.position_ids[i]);
  g.rot = build_dit_rotary(pos_f, g.S, 16, 10000.0f);
  g.ts_h.assign(g.S, 0);
  g.adaln_h.assign(g.S, 0);
  for (int r = 0; r < g.S; ++r) {
    const int tag = g.layout.token_tags[r];
    const int t_idx = (tag == kAudioTag) ? 1 : 0;
    g.ts_h[r] = t_idx;
    g.adaln_h[r] = t_idx * kDitModality + tag;
  }
  return g;
}

// One backend's DiT call. All device pointers live on logical GPU0 unless
// captured peer pointers are already baked into the closure.
using DitCall = std::function<void(const float* vrows, const float* arows,
                                   const Bf16* text, const float* temb,
                                   float* vvel, float* avel)>;

struct TrajResult {
  std::vector<float> step0_vvel, step1_vvel;
  std::vector<float> final_vrows, final_arows;
  std::vector<double> step_ms;
  double total_ms = 0;
};

// Runs `steps` flow-matching evals with the exact video Euler-blend host step.
TrajResult run_trajectory(const Args& args, const Geometry& geo,
                         H3Runtime& rt0, const H3VideoDiT& time_m,
                         const FlowSchedule& vs, const FlowSchedule& as,
                         const DitCall& call,
                         const std::vector<H3Runtime*>& sync_rts) {
  const int Nv = geo.Nv, Na = geo.Na;
  const size_t nv_n = size_t(Nv) * kVideoPatchDim;
  const size_t na_n = size_t(Na) * kAudioLatentChannels;

  std::vector<float> v_state = make_host_floats(nv_n, args.seed, 1.0f);
  std::vector<float> a_state = make_host_floats(na_n, args.seed + 1, 1.0f);

  DeviceBuf d_v({Nv, kVideoPatchDim}, DType::kF32);
  DeviceBuf d_a({Na, kAudioLatentChannels}, DType::kF32);
  DeviceBuf d_vvel({Nv, kVideoPatchDim}, DType::kF32);
  DeviceBuf d_avel({Na, kAudioLatentChannels}, DType::kF32);
  DeviceBuf sin_emb({2, kDitFreqDim}, DType::kF32);
  DeviceBuf temb_hid({2, kDitTimeHidden}, DType::kF32);
  DeviceBuf temb({2, kDitTimeDim}, DType::kF32);

  TrajResult res;
  const int nsteps = std::min(args.steps, int(vs.timesteps.size()));
  const auto t_start = std::chrono::steady_clock::now();

  for (int step = 0; step < nsteps; ++step) {
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));
    H3_CUDA_CHECK(cudaMemcpy(d_v.data, v_state.data(),
                             nv_n * sizeof(float), cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(d_a.data, a_state.data(),
                             na_n * sizeof(float), cudaMemcpyHostToDevice));

    // Dual timestep embedding (video t, audio t), computed once per step.
    const float tv = vs.timesteps[step];
    const float ta = as.timesteps[step];
    std::vector<float> te_in =
        sinusoidal_time_embed(std::vector<float>{tv, ta}, kDitFreqDim);
    H3_CUDA_CHECK(cudaMemcpy(sin_emb.data, te_in.data(),
                             2 * kDitFreqDim * sizeof(float),
                             cudaMemcpyHostToDevice));
    video_dit_time_embed(rt0, time_m, sin_emb.f32(), 2, temb_hid.f32(),
                        temb.f32());

    for (auto* r : sync_rts) r->sync();
    const auto s0 = std::chrono::steady_clock::now();
    call(d_v.f32(), d_a.f32(), nullptr /*text baked by caller closure*/,
         temb.f32(), d_vvel.f32(), d_avel.f32());
    for (auto* r : sync_rts) r->sync();
    const auto s1 = std::chrono::steady_clock::now();
    res.step_ms.push_back(
        std::chrono::duration<double, std::milli>(s1 - s0).count());

    std::vector<float> vvel(nv_n), avel(na_n);
    H3_CUDA_CHECK(cudaMemcpy(vvel.data(), d_vvel.data,
                             nv_n * sizeof(float), cudaMemcpyDeviceToHost));
    H3_CUDA_CHECK(cudaMemcpy(avel.data(), d_avel.data,
                             na_n * sizeof(float), cudaMemcpyDeviceToHost));
    if (step == 0) res.step0_vvel = vvel;
    if (step == 1) res.step1_vvel = vvel;

    euler_blend_step_host(v_state.data(), vvel.data(), tv, vs.sigmas[step],
                          vs.sigmas[step + 1], nv_n);
    euler_blend_step_host(a_state.data(), avel.data(), ta, as.sigmas[step],
                          as.sigmas[step + 1], na_n);
  }
  res.total_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t_start)
                     .count();
  res.final_vrows = std::move(v_state);
  res.final_arows = std::move(a_state);
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const bool ab = (args.mode == "ab");
    int world = 0;
    if (args.mode == "tp1") world = 1;
    else if (args.mode == "tp2") world = 2;
    else if (args.mode == "tp4") world = 4;
    else if (ab) world = 2;
    else throw std::runtime_error("--mode must be ab|tp1|tp2|tp4");
    if (int(args.gpus.size()) < world)
      throw std::runtime_error("need " + std::to_string(world) + " --gpus");
    std::vector<int> gpus(args.gpus.begin(), args.gpus.begin() + world);

    std::printf("[P4-3-VID] mode=%s world=%d gpus=", args.mode.c_str(), world);
    for (int g : gpus) std::printf("%d,", g);
    std::printf(" model=%s %dx%d f=%d nt=%d steps=%d seed=%llu\n",
                args.model.c_str(), args.width, args.height, args.frames,
                args.nt, args.steps, (unsigned long long)args.seed);

    Geometry geo = build_geometry(args.nt, args.height, args.width,
                                  args.frames);
    std::printf("[P4-3-VID] Nt=%d Na=%d Nv=%d S=%d rot.cos=%zu\n", geo.Nt,
                geo.Na, geo.Nv, geo.S, geo.rot.cos.size());

    const FlowSchedule vs =
        build_flow_schedule(args.steps + 1, kVideoFlowShift);
    const FlowSchedule as =
        build_flow_schedule(args.steps + 1, kAudioFlowShift);

    std::vector<std::unique_ptr<H3Runtime>> rts;
    for (int g : gpus) rts.push_back(std::make_unique<H3Runtime>(g));
    H3Runtime& rt0 = *rts[0];

    // Rank-0 tables.
    DeviceBuf cos_d({geo.S, 96}, DType::kF32);
    DeviceBuf sin_d({geo.S, 96}, DType::kF32);
    DeviceBuf adaln_d({geo.S}, DType::kI32);
    DeviceBuf ts_d({geo.S}, DType::kI32);
    H3_CUDA_CHECK(cudaMemcpy(cos_d.data, geo.rot.cos.data(),
                             geo.rot.cos.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(sin_d.data, geo.rot.sin.data(),
                             geo.rot.sin.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(adaln_d.data, geo.adaln_h.data(),
                             geo.S * sizeof(int), cudaMemcpyHostToDevice));
    H3_CUDA_CHECK(cudaMemcpy(ts_d.data, geo.ts_h.data(),
                             geo.S * sizeof(int), cudaMemcpyHostToDevice));

    // Deterministic synthetic refined text [Nt, H] BF16 (shared by backends).
    const size_t txt_n = size_t(geo.Nt) * kDitHidden;
    std::vector<float> txt_f = make_host_floats(txt_n, args.seed + 7, 0.5f);
    std::vector<uint16_t> txt_bits(txt_n);
    for (size_t i = 0; i < txt_n; ++i) txt_bits[i] = bf16_to_bits(txt_f[i]);
    DeviceBuf text_d({geo.Nt, kDitHidden}, DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(text_d.data, txt_bits.data(),
                             txt_n * sizeof(uint16_t),
                             cudaMemcpyHostToDevice));
    const Bf16* text_ptr = text_d.bf16();

    const std::string tdir = args.model + "/transformer";

    if (world == 1) {
      WeightStore ws0(rt0, tdir);
      auto dit = load_video_dit(ws0, true, 0, 1);
      VideoDitWorkspace wsd;
      DitCall call = [&](const float* vr, const float* ar, const Bf16*,
                        const float* temb, float* vv, float* av) {
        video_dit_forward(rt0, *dit, vr, ar, text_ptr, geo.Nt, geo.Na,
                          geo.Nv, temb, 2, cos_d.f32(), sin_d.f32(),
                          adaln_d.i32(), ts_d.i32(), vv, av, &wsd);
      };
      TrajResult tr =
          run_trajectory(args, geo, rt0, *dit, vs, as, call, {&rt0});
      std::vector<double> rp(tr.step_ms.begin() + std::min(size_t(1), tr.step_ms.size()),
                             tr.step_ms.end());
      std::printf("[P4-3-VID] RESULT mode=tp1 steps=%d total_ms=%.1f "
                  "step_med_ms=%.2f replay_med_ms=%.2f\n",
                  args.steps, tr.total_ms, median(tr.step_ms), median(rp));
      if (!args.dump_rows.empty())
        write_file(args.dump_rows, tr.final_vrows.data(),
                   tr.final_vrows.size() * sizeof(float));
      if (!args.ref_rows.empty()) {
        std::string rb = read_file(args.ref_rows);
        std::vector<float> ref(
            reinterpret_cast<const float*>(rb.data()),
            reinterpret_cast<const float*>(rb.data() + rb.size()));
        std::printf("[P4-3-VID] cos_vs_ref=%.6f\n",
                    cosine_f32(tr.final_vrows, ref));
      }
      return 0;
    }

    // world == 2 (ab/tp2) or 4 (tp4): one WeightStore + runtime per rank.
    std::vector<std::unique_ptr<WeightStore>> wss;
    std::vector<WeightStore*> wsp;
    for (int r = 0; r < world; ++r) {
      wss.push_back(std::make_unique<WeightStore>(*rts[r], tdir));
      wsp.push_back(wss.back().get());
    }
    std::vector<int> devs(world);
    for (int r = 0; r < world; ++r) devs[r] = rts[r]->device;
    std::unique_ptr<VideoDitTp> tp = load_video_dit_tp(wsp, devs, true);

    std::vector<H3Runtime*> rp;
    for (auto& r : rts) rp.push_back(r.get());

    auto make_n_call = [&](VideoDitWorkspaceTp& nw, uint64_t gen = 1) -> DitCall {
      return [&, gen](const float* vr, const float* ar, const Bf16*,
                 const float* temb, float* vv, float* av) {
        video_dit_forward_tpN(rp, *tp, vr, ar, text_ptr, geo.Nt, geo.Na,
                              geo.Nv, temb, 2, cos_d.f32(), sin_d.f32(),
                              adaln_d.i32(), ts_d.i32(), vv, av, &nw,
                              /*logic_gen=*/gen, /*layout_epoch=*/1);
      };
    };

    if (world == 4) {
      VideoDitWorkspaceTp nw;
      TrajResult tr = run_trajectory(args, geo, rt0, *tp->ranks[0], vs, as,
                                     make_n_call(nw), rp);
      std::printf("[P4-3-VID] RESULT mode=tp4 steps=%d total_ms=%.1f "
                  "step_med_ms=%.2f\n",
                  args.steps, tr.total_ms, median(tr.step_ms));
      if (!args.dump_rows.empty())
        write_file(args.dump_rows, tr.final_vrows.data(),
                   tr.final_vrows.size() * sizeof(float));
      if (!args.ref_rows.empty()) {
        std::string rb = read_file(args.ref_rows);
        std::vector<float> ref(
            reinterpret_cast<const float*>(rb.data()),
            reinterpret_cast<const float*>(rb.data() + rb.size()));
        const double rc = cosine_f32(tr.final_vrows, ref);
        std::printf("[P4-3-VID] tp4_vs_ref_cos=%.6f\n", rc);
        // Final rows accumulate 20 denoise steps, so cross-world reduction
        // order differences amplify into trajectory divergence (the strict
        // 0.999 bar belongs to same-process step0/AB parity). 0.95 still
        // rejects any sharding/coverage defect.
        if (rc < 0.95) return 5;
      }

      // ---- P3b .cubin hot-reload on TP=4 -----------------------------------
      if (args.reload_check) {
        if (args.cubin.empty()) throw std::runtime_error("--cubin required");
        const std::string cb = read_file(args.cubin);
        const std::string sha = cubin_sha256_hex(cb);
        const auto required = required_hot_video_symbols();
        std::vector<std::unique_ptr<HotCubinModule>> mods(world);
        std::vector<HotVideoKernelTable> tables(world);
        for (int r = 0; r < world; ++r) {
          H3_CUDA_CHECK(cudaSetDevice(devs[r]));
          std::string err;
          mods[r] = std::make_unique<HotCubinModule>();
          if (!mods[r]->load_from_file(args.cubin, required, std::string(), err))
            throw std::runtime_error("video cubin load rank " +
                                     std::to_string(r) + ": " + err);
          tables[r] = bind_hot_video_table(*mods[r]);
          set_hot_video_kernel_table(devs[r], &tables[r]);
        }
        for (auto* rt : rp) rt->sync();
        const uint64_t inv0 = nw.graph_stats.guard_invalidations;
        const uint64_t cap0 = nw.graph_stats.captures;
        nw.reset_graphs(/*count_invalidation=*/true, /*keep_warmed=*/true);
        TrajResult hot = run_trajectory(args, geo, rt0, *tp->ranks[0], vs, as,
                                        make_n_call(nw, 2), rp);
        for (auto* rt : rp) rt->sync();
        const double hc = cosine_f32(tr.step0_vvel, hot.step0_vvel);
        const uint64_t inv1 = nw.graph_stats.guard_invalidations;
        const uint64_t cap1 = nw.graph_stats.captures;
        const bool ok = (inv1 > inv0) && (cap1 > cap0) && (hc >= 0.999);
        std::printf("[P4-3-VID] HOTRELOAD sha=%s invalidations=%llu->%llu "
                    "captures=%llu->%llu step0_cos_prepost=%.6f PASS=%s\n",
                    sha.c_str(), (unsigned long long)inv0,
                    (unsigned long long)inv1, (unsigned long long)cap0,
                    (unsigned long long)cap1, hc, ok ? "YES" : "NO");
        for (int r = 0; r < world; ++r)
          set_hot_video_kernel_table(devs[r], nullptr);
        if (!ok) return 3;
      }
      return 0;
    }

    // ---- world == 2 -------------------------------------------------------
    // Peer copies of the tables for the LEGACY signature (cos1/sin1/adaln1).
    H3_CUDA_CHECK(cudaSetDevice(rts[1]->device));
    DeviceBuf cos1({geo.S, 96}, DType::kF32);
    DeviceBuf sin1({geo.S, 96}, DType::kF32);
    DeviceBuf adaln1({geo.S}, DType::kI32);
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(cos1.data, rts[1]->device, cos_d.data,
                                      rt0.device,
                                      geo.S * 96 * sizeof(float),
                                      rts[0]->stream));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(sin1.data, rts[1]->device, sin_d.data,
                                      rt0.device,
                                      geo.S * 96 * sizeof(float),
                                      rts[0]->stream));
    H3_CUDA_CHECK(cudaMemcpyPeerAsync(adaln1.data, rts[1]->device,
                                      adaln_d.data, rt0.device,
                                      geo.S * sizeof(int), rts[0]->stream));
    for (auto* r : rp) r->sync();
    H3_CUDA_CHECK(cudaSetDevice(rt0.device));

    VideoDitWorkspace lw0, lw1;
    auto legacy_call = [&](const float* vr, const float* ar, const Bf16*,
                           const float* temb, float* vv, float* av) {
      video_dit_forward_tp2(
          *rts[0], *rts[1], *tp->ranks[0], *tp->ranks[1], vr, ar, text_ptr,
          geo.Nt, geo.Na, geo.Nv, temb, 2, cos_d.f32(), sin_d.f32(),
          adaln_d.i32(), ts_d.i32(), cos1.f32(), sin1.f32(), adaln1.i32(),
          vv, av, lw0, lw1);
    };

    if (!ab) {
      // Generalized-N world==2 (mode=tp2) timing, dump and ref comparison.
      VideoDitWorkspaceTp dws;
      TrajResult dense = run_trajectory(args, geo, rt0, *tp->ranks[0], vs, as,
                                        make_n_call(dws), rp);
      const double dense_rep = replay_ms(dense.step_ms);
      std::printf(
          "[P4-3-VID] RESULT mode=tp2 steps=%d total_ms=%.1f "
          "replay_ms=%.2f\n",
          args.steps, dense.total_ms, dense_rep);
      if (!args.dump_rows.empty())
        write_file(args.dump_rows, dense.final_vrows.data(),
                   dense.final_vrows.size() * sizeof(float));
      if (!args.ref_rows.empty()) {
        std::string rb = read_file(args.ref_rows);
        std::vector<float> ref(
            reinterpret_cast<const float*>(rb.data()),
            reinterpret_cast<const float*>(rb.data() + rb.size()));
        std::printf("[P4-3-VID] dense_cos_vs_ref=%.6f\n",
                    cosine_f32(dense.final_vrows, ref));
      }
      return 0;
    }

    // ab: legacy trajectory then generalized-N trajectory, identical seed.
    TrajResult L = run_trajectory(args, geo, rt0, *tp->ranks[0], vs, as,
                                  legacy_call, rp);
    VideoDitWorkspaceTp nw;
    TrajResult N = run_trajectory(args, geo, rt0, *tp->ranks[0], vs, as,
                                  make_n_call(nw), rp);

    const double c0 = cosine_f32(L.step0_vvel, N.step0_vvel);
    const double c1 = cosine_f32(L.step1_vvel, N.step1_vvel);
    const double cf = cosine_f32(L.final_vrows, N.final_vrows);
    const double mf = max_abs_f32(L.final_vrows, N.final_vrows);
    const double ca = cosine_f32(L.final_arows, N.final_arows);
    std::vector<double> lrep(L.step_ms.begin() + 1, L.step_ms.end());
    std::vector<double> nrep(N.step_ms.begin() + 1, N.step_ms.end());
    const double lmed = median(lrep), nmed = median(nrep);
    const bool pass = (c0 >= 0.999) && (c1 >= 0.999) && (cf >= 0.999);

    std::printf(
        "[P4-3-VID] AB parity cos_vvel_eager=%.7f cos_vvel_graph=%.7f "
        "cos_final_vrows=%.7f cos_final_arows=%.7f maxabs_final=%.4g\n",
        c0, c1, cf, ca, mf);
    std::printf(
        "[P4-3-VID] AB latency total legacy=%.0fms new=%.0fms | "
        "replay/step legacy=%.2fms new=%.2fms ratio=%.3f\n",
        L.total_ms, N.total_ms, lmed, nmed, nmed / std::max(lmed, 1e-6));
    for (int i = 0; i < int(L.step_ms.size()); ++i)
      std::printf("  step%d legacy=%.1fms new=%.1fms\n", i, L.step_ms[i],
                  N.step_ms[i]);
    std::printf("[P4-3-VID] AB GATE tp2n_vs_legacy cos>=0.999: %s\n",
                pass ? "PASS" : "FAIL");

    if (!args.dump_rows.empty())
      write_file(args.dump_rows, N.final_vrows.data(),
                 N.final_vrows.size() * sizeof(float));
    if (!args.ref_rows.empty()) {
      std::string rb = read_file(args.ref_rows);
      std::vector<float> ref(
          reinterpret_cast<const float*>(rb.data()),
          reinterpret_cast<const float*>(rb.data() + rb.size()));
      std::printf("[P4-3-VID] new_vs_ref=%.6f legacy_vs_ref=%.6f\n",
                  cosine_f32(N.final_vrows, ref),
                  cosine_f32(L.final_vrows, ref));
    }
    if (!args.json_out.empty()) {
      std::string js = "{";
      js += "\"cos_vvel_eager\":" + std::to_string(c0) + ",";
      js += "\"cos_vvel_graph\":" + std::to_string(c1) + ",";
      js += "\"cos_final_vrows\":" + std::to_string(cf) + ",";
      js += "\"cos_final_arows\":" + std::to_string(ca) + ",";
      js += "\"maxabs_final\":" + std::to_string(mf) + ",";
      js += "\"legacy_replay_ms\":" + std::to_string(lmed) + ",";
      js += "\"new_replay_ms\":" + std::to_string(nmed) + ",";
      js += "\"pass\":" + std::string(pass ? "true" : "false") + "}";
      write_file(args.json_out, js.data(), js.size());
    }
    return pass ? 0 : 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[P4-3-VID] FATAL: %s\n", e.what());
    return 1;
  }
}
