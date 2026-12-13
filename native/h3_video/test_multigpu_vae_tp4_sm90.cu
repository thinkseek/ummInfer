// SPDX-License-Identifier: Apache-2.0
// W121-2 SM90 gate: data-parallel multi-GPU tile VideoVAE (TP=2/4).
//
// Loads real FP8 VideoVAE weights on every peer GPU, decodes the real
// 512x288 22-frame geometry with identical deterministic host latents through:
//   * the exact single-GPU batched tiled path (reference), and
//   * the new VideoVaeCluster contiguous tile-partition path.
// Reports 1-GPU vs TP=N wall time, max_abs / PSNR parity, per-rank graph
// replay counts, and an optional P3b .cubin hot-reload cosine check.
//
// Build (inside umminfer-hopper-dev, see /tmp/w121-2/run_vae_harness.sh):
//   nvcc -std=c++20 -O3 -gencode arch=compute_90a,code=sm_90a \
//     -Iinclude -Inative -Inative/h3 -Inative/h3_video -I/opt/umm-deps/include \
//     --expt-relaxed-constexpr -t 0 \
//     native/h3_video/test_multigpu_vae_tp4_sm90.cu \
//     native/h3_video/video_vae.cu native/h3_video/video_kernels.cu \
//     native/h3_video/video_layout.cpp native/h3/device.cu native/h3/kernels.cu \
//     native/h3/weights.cu native/common/safetensors_shard.cpp \
//     -lcublas -lcublasLt -lcurand -lz -ldl -lpthread -o vae_dp_gate
#include "device.hpp"
#include "h3_video_hotload.hpp"
#include "video_kernels.hpp"
#include "video_layout.hpp"
#include "video_vae.hpp"
#include "weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace umminfer::h3;
using namespace umminfer::h3_video;

namespace {
using Clock = std::chrono::steady_clock;

struct Args {
  std::string model = "/data01/models/MiniMax-H3";
  std::vector<int> gpus = {0, 1, 2, 3};
  int width = 512, height = 288, frames = 22;
  int warmup = 3, iters = 6;
  bool fp8 = true;
  std::string cubin;
  std::string json_out;
  double gate_ms = 125.0;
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
    else if (k == "--gpus") a.gpus = parse_gpus(next());
    else if (k == "--width") a.width = std::stoi(next());
    else if (k == "--height") a.height = std::stoi(next());
    else if (k == "--frames") a.frames = std::stoi(next());
    else if (k == "--warmup") a.warmup = std::stoi(next());
    else if (k == "--iters") a.iters = std::stoi(next());
    else if (k == "--fp8") a.fp8 = std::stoi(next()) != 0;
    else if (k == "--cubin") a.cubin = next();
    else if (k == "--json-out") a.json_out = next();
    else if (k == "--gate-ms") a.gate_ms = std::stod(next());
    else throw std::runtime_error("unknown arg " + k);
  }
  return a;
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

double median_ms(const std::vector<double>& v) {
  auto x = v;
  std::sort(x.begin(), x.end());
  return x[x.size() / 2];
}

struct Compare {
  double max_abs = 0.0;
  double mse = 0.0;
  double cos = 0.0;
  double peak = 1.0;
};

Compare compare(const std::vector<float>& a, const std::vector<float>& b) {
  Compare c;
  if (a.size() != b.size())
    throw std::runtime_error("output size mismatch " +
                             std::to_string(a.size()) + " vs " +
                             std::to_string(b.size()));
  double dot = 0, na = 0, nb = 0, se = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    c.max_abs = std::max(c.max_abs, std::abs(d));
    se += d * d;
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
    c.peak = std::max(c.peak, std::abs(static_cast<double>(a[i])));
  }
  c.mse = se / static_cast<double>(a.size());
  c.cos = dot / std::sqrt(na * nb + 1e-30);
  return c;
}

double psnr_db(const Compare& c, double range) {
  if (c.mse <= 1e-30) return 100.0;
  return 10.0 * std::log10(range * range / c.mse);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const int world = static_cast<int>(args.gpus.size());
    if (world != 1 && world != 2 && world != 4)
      throw std::runtime_error("world must be 1/2/4");

    const int aligned_frames = align_num_frames(args.frames);
    const VideoPackedLayout layout =
        build_t2va_layout(1, args.height, args.width, aligned_frames);
    const int nt = layout.num_latent_frames;
    const int lh = layout.latent_h;
    const int lw = layout.latent_w;
    std::printf("geometry frames=%d aligned=%d nt=%d lh=%d lw=%d -> %dx%d\n",
                args.frames, aligned_frames, nt, lh, lw,
                lh * kVaeSpatialCompression, lw * kVaeSpatialCompression);

    // Deterministic bounded latent input (same shape as a real denoised clip).
    const size_t z_elems =
        static_cast<size_t>(kVideoLatentChannels) * nt * lh * lw;
    std::vector<float> latents(z_elems);
    {
      std::mt19937 rng(12345);
      std::normal_distribution<float> dist(0.0f, 0.35f);
      for (float& x : latents) x = dist(rng);
    }

    // ---- Single-GPU reference on rank 0 ----------------------------------
    H3Runtime rt0(args.gpus[0]);
    WeightStore ws0(rt0, args.model + "/vae");
    auto vae0 = load_video_vae(ws0, args.fp8);
    rt0.sync();
    VideoVaeTileWorkspace ref_ws;
    int ref_frames = 0;
    std::vector<float> ref;
    for (int i = 0; i < args.warmup; ++i) {
      ref = video_vae_decode(rt0, *vae0, latents.data(), nt, lh, lw,
                             &ref_frames, true, &ref_ws, 1, 1);
    }
    std::vector<double> ref_times;
    for (int i = 0; i < args.iters; ++i) {
      auto t0 = Clock::now();
      ref = video_vae_decode(rt0, *vae0, latents.data(), nt, lh, lw,
                             &ref_frames, true, &ref_ws, 1, 1);
      ref_times.push_back(
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    const double ref_ms = median_ms(ref_times);
    std::printf("[tp1] decode median %.2f ms (%d frames, fp8=%d)\n", ref_ms,
                ref_frames, vae0->fp8);

    // ---- Multi-GPU cluster -------------------------------------------------
    std::vector<std::unique_ptr<H3Runtime>> rts_owned(world);
    std::vector<H3Runtime*> rts(world, nullptr);
    std::vector<std::unique_ptr<WeightStore>> stores(world);
    std::vector<std::unique_ptr<H3VideoVae>> models(world);
    std::vector<std::unique_ptr<VideoVaeTileWorkspace>> workspaces(world);
    VideoVaeCluster cl;
    cl.gpus = args.gpus;
    cl.rts.resize(world);
    cl.models.resize(world);
    cl.ws.resize(world);
    for (int r = 0; r < world; ++r) {
      H3_CUDA_CHECK(cudaSetDevice(args.gpus[r]));
      if (r == 0) {
        rts[0] = &rt0;
        cl.models[0] = vae0.get();
      } else {
        rts_owned[r] = std::make_unique<H3Runtime>(args.gpus[r]);
        rts[r] = rts_owned[r].get();
        stores[r] = std::make_unique<WeightStore>(*rts[r], args.model + "/vae");
        models[r] = load_video_vae(*stores[r], args.fp8);
        rts[r]->sync();
        cl.models[r] = models[r].get();
      }
      workspaces[r] = std::make_unique<VideoVaeTileWorkspace>();
      cl.rts[r] = rts[r];
      cl.ws[r] = workspaces[r].get();
    }

    int dp_frames = 0;
    std::vector<float> dp;
    for (int i = 0; i < args.warmup; ++i) {
      dp = video_vae_decode(rt0, *vae0, latents.data(), nt, lh, lw,
                            &dp_frames, true, workspaces[0].get(), 1, 1, &cl);
    }
    std::vector<double> dp_times;
    for (int i = 0; i < args.iters; ++i) {
      auto t0 = Clock::now();
      dp = video_vae_decode(rt0, *vae0, latents.data(), nt, lh, lw,
                            &dp_frames, true, workspaces[0].get(), 1, 1, &cl);
      dp_times.push_back(
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    const double dp_ms = median_ms(dp_times);
    const Compare cmp = compare(ref, dp);
    const double psnr1 = psnr_db(cmp, 1.0);
    const double psnr_peak = psnr_db(cmp, cmp.peak);
    int total_replays = 0, total_captures = 0;
    for (int r = 0; r < world; ++r) {
      total_replays += static_cast<int>(
          workspaces[r]->graph_guard_stats.replays);
      total_captures += static_cast<int>(
          workspaces[r]->graph_guard_stats.captures);
    }
    std::printf("[tp%d] decode median %.2f ms speedup %.2fx frames=%d "
                "replays=%d captures=%d\n", world, dp_ms, ref_ms / dp_ms,
                dp_frames, total_replays, total_captures);
    std::printf("[parity] max_abs=%.3e psnr(MAX=1)=%.2f dB "
                "psnr(peak=%.3f)=%.2f dB cos=%.8f\n",
                cmp.max_abs, psnr1, cmp.peak, psnr_peak, cmp.cos);

    bool parity_ok = cmp.max_abs <= 1e-2 && psnr1 >= 50.0;
    bool time_ok = dp_ms <= args.gate_ms;
    std::printf("[gate] parity=%s (max_abs<=1e-2 & psnr>=50) time=%s "
                "(%.1f ms <= %.1f)\n",
                parity_ok ? "PASS" : "FAIL", time_ok ? "PASS" : "FAIL",
                dp_ms, args.gate_ms);

    // ---- P3b .cubin hot reload across every rank --------------------------
    double hot_cos = 1.0;
    double hot_max_abs = 0.0;
    bool hot_ok = true;
    if (!args.cubin.empty()) {
      const std::string cubin_bytes = read_file(args.cubin);
      const auto required = required_hot_video_symbols();
      std::vector<std::unique_ptr<HotCubinModule>> mods(world);
      std::vector<HotVideoKernelTable> tables(world);
      std::string err;
      for (int r = 0; r < world; ++r) {
        H3_CUDA_CHECK(cudaSetDevice(args.gpus[r]));
        mods[r] = std::make_unique<HotCubinModule>();
        if (!mods[r]->load_from_file(args.cubin, required, std::string(), err))
          throw std::runtime_error("cubin load rank " + std::to_string(r) +
                                   ": " + err);
        tables[r] = bind_hot_video_table(*mods[r]);
        set_hot_video_kernel_table(args.gpus[r], &tables[r]);
      }
      for (int r = 0; r < world; ++r) {
        workspaces[r]->reset_graph(/*count_invalidation=*/true,
                                  /*preserve_warmed=*/true);
        if (r < world && rts[r]) rts[r]->sync();
      }
      rt0.sync();
      int hot_frames = 0;
      std::vector<float> hot = video_vae_decode(
          rt0, *vae0, latents.data(), nt, lh, lw, &hot_frames, true,
          workspaces[0].get(), /*logic_gen=*/2, /*epoch=*/1, &cl);
      const Compare hc = compare(dp, hot);
      hot_cos = hc.cos;
      hot_max_abs = hc.max_abs;
      hot_ok = hc.cos >= 0.999999 && hc.max_abs <= 1e-2;
      std::printf("[hot-reload] cos=%.8f max_abs=%.3e %s\n", hot_cos,
                  hot_max_abs, hot_ok ? "PASS" : "FAIL");
    }

    if (!args.json_out.empty()) {
      std::ofstream j(args.json_out);
      j << "{\n"
        << "  \"world\": " << world << ",\n"
        << "  \"ref_ms\": " << ref_ms << ",\n"
        << "  \"dp_ms\": " << dp_ms << ",\n"
        << "  \"speedup\": " << (ref_ms / dp_ms) << ",\n"
        << "  \"max_abs\": " << cmp.max_abs << ",\n"
        << "  \"psnr_db_max1\": " << psnr1 << ",\n"
        << "  \"psnr_db_peak\": " << psnr_peak << ",\n"
        << "  \"cos\": " << cmp.cos << ",\n"
        << "  \"replays\": " << total_replays << ",\n"
        << "  \"captures\": " << total_captures << ",\n"
        << "  \"parity_ok\": " << (parity_ok ? "true" : "false") << ",\n"
        << "  \"time_ok\": " << (time_ok ? "true" : "false") << ",\n"
        << "  \"hot_cos\": " << hot_cos << ",\n"
        << "  \"hot_max_abs\": " << hot_max_abs << ",\n"
        << "  \"hot_ok\": " << (hot_ok ? "true" : "false") << "\n"
        << "}\n";
    }

    if (!parity_ok || !hot_ok) return 2;
    if (!time_ok) return 3;
    std::printf("VAE_DP_GATE PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "VAE_DP_GATE ERROR: %s\n", e.what());
    return 1;
  }
}
