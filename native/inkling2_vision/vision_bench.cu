// SPDX-License-Identifier: Apache-2.0
// Standalone parity verification & single-image latency benchmark CLI for
// Pure C++/CUDA Inkling-2-Mini vision encoder.
#include "vision_encoder.hpp"
#include "vision_preprocess.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace umminfer::inkling2_vision;

namespace {

struct ParityMetrics {
  double cos_sim = 0.0;
  double min_tok_cos = 1.0;
  double max_abs_err = 0.0;
  double rmse = 0.0;
};

ParityMetrics compute_parity(const std::vector<float>& got,
                             const std::vector<float>& ref, int num_tokens,
                             int hidden_size) {
  ParityMetrics m;
  double dot = 0.0, ng = 0.0, nr = 0.0, sq = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i];
    const double r = ref[i];
    dot += g * r;
    ng += g * g;
    nr += r * r;
    const double diff = std::fabs(g - r);
    if (diff > m.max_abs_err) m.max_abs_err = diff;
    sq += diff * diff;
  }
  m.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-18);
  m.rmse = std::sqrt(sq / static_cast<double>(got.size()));

  for (int t = 0; t < num_tokens; ++t) {
    double td = 0.0, tng = 0.0, tnr = 0.0;
    const size_t base = static_cast<size_t>(t) * hidden_size;
    for (int d = 0; d < hidden_size; ++d) {
      const double g = got[base + d];
      const double r = ref[base + d];
      td += g * r;
      tng += g * g;
      tnr += r * r;
    }
    const double c = td / (std::sqrt(tng) * std::sqrt(tnr) + 1e-18);
    if (c < m.min_tok_cos) m.min_tok_cos = c;
  }
  return m;
}

bool run_golden_parity(Inkling2VisionEncoder& enc,
                       const std::string& golden_path) {
  std::ifstream ifs(golden_path, std::ios::binary);
  if (!ifs) {
    std::cerr << "ERROR: cannot open golden file: " << golden_path << "\n";
    return false;
  }
  uint32_t num_cases = 0;
  ifs.read(reinterpret_cast<char*>(&num_cases), 4);
  std::cout << "=== Golden Parity Verification (" << num_cases
            << " cases, mode=" << (enc.fp8_enabled() ? "FP8" : "BF16")
            << ", graph=" << (enc.cuda_graph_enabled() ? "ON" : "OFF")
            << ") ===\n";

  // 23-layer BF16 ViT hardware ULP floor (PyTorch BF16 flash vs math is 0.99975);
  // post-training E4M3 FP8 floor across 23 BF16-trained layers is ~0.990.
  const double cos_threshold = enc.fp8_enabled() ? 0.985 : 0.9995;
  bool all_ok = true;

  for (uint32_t ci = 0; ci < num_cases; ++ci) {
    uint32_t name_len = 0;
    ifs.read(reinterpret_cast<char*>(&name_len), 4);
    std::string name(name_len, '\0');
    ifs.read(name.data(), name_len);

    int32_t meta[6] = {};
    ifs.read(reinterpret_cast<char*>(meta), sizeof(meta));
    const int H = meta[0], W = meta[1];
    const int gt = meta[2], gh = meta[3], gw = meta[4], D = meta[5];
    const int num_tokens = gt * gh * gw;

    std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3);
    std::vector<float> ref_pv(static_cast<size_t>(num_tokens) * 4800);
    std::vector<float> ref_pool(static_cast<size_t>(num_tokens) * D);
    ifs.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
    ifs.read(reinterpret_cast<char*>(ref_pv.data()),
             ref_pv.size() * sizeof(float));
    ifs.read(reinterpret_cast<char*>(ref_pool.data()),
             ref_pool.size() * sizeof(float));

    // 1. Verify host preprocessing exact parity
    auto prep = preprocess_rgb_to_patches(rgb.data(), H, W, enc.config());
    double pv_max_err = 0.0;
    for (size_t i = 0; i < ref_pv.size(); ++i) {
      pv_max_err =
          std::max(pv_max_err,
                   static_cast<double>(std::fabs(prep.pixel_values[i] - ref_pv[i])));
    }

    // 2. Full end-to-end pure C++/CUDA encode_rgb
    ImageGridTHW out_grid;
    auto got_rgb = enc.encode_rgb_to_host_fp32(rgb.data(), H, W, &out_grid);
    if (out_grid.h != gh || out_grid.w != gw ||
        got_rgb.size() != ref_pool.size()) {
      std::cerr << "FAIL " << name << ": grid/shape mismatch\n";
      all_ok = false;
      continue;
    }
    auto m_rgb = compute_parity(got_rgb, ref_pool, num_tokens, D);

    // 3. Also verify encode_pixel_values path
    auto got_pv = enc.encode_pixel_values_to_host_fp32(ref_pv.data(), gh, gw);
    auto m_pv = compute_parity(got_pv, ref_pool, num_tokens, D);

    const bool pass =
        (pv_max_err < 1e-5) && (m_rgb.cos_sim >= cos_threshold) &&
        (m_pv.cos_sim >= cos_threshold);
    if (!pass) all_ok = false;

    std::cout << std::fixed << std::setprecision(6) << "  ["
              << (pass ? "PASS" : "FAIL") << "] " << name << " (" << H << "x"
              << W << ", tokens=" << num_tokens << ")\n"
              << "       preprocess max_abs_err=" << std::scientific
              << std::setprecision(3) << pv_max_err << std::fixed
              << std::setprecision(6) << "\n"
              << "       encode_rgb cos=" << m_rgb.cos_sim
              << " min_tok_cos=" << m_rgb.min_tok_cos
              << " max_abs_err=" << m_rgb.max_abs_err
              << " rmse=" << m_rgb.rmse << "\n"
              << "       encode_pv  cos=" << m_pv.cos_sim
              << " max_abs_err=" << m_pv.max_abs_err << "\n";
  }
  return all_ok;
}

void run_benchmark(Inkling2VisionEncoder& enc, int warmup, int iters) {
  std::cout << "\n=== Single-Image Latency Benchmark (mode="
            << (enc.fp8_enabled() ? "FP8" : "BF16")
            << ", graph=" << (enc.cuda_graph_enabled() ? "ON" : "OFF")
            << ", warmup=" << warmup << ", iters=" << iters << ") ===\n";

  cudaStream_t stream = nullptr;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  cudaEvent_t ev_start = nullptr, ev_end = nullptr;
  cudaEventCreate(&ev_start);
  cudaEventCreate(&ev_end);

  const std::vector<std::pair<int, int>> sizes = {
      {400, 400}, {560, 400}, {800, 600}};
  for (auto [H, W] : sizes) {
    std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3);
    for (size_t i = 0; i < rgb.size(); ++i) {
      rgb[i] = static_cast<uint8_t>((i * 37 + 13) & 255);
    }

    for (int i = 0; i < warmup; ++i) {
      enc.encode_rgb_to_device_bf16(rgb.data(), H, W, stream);
    }
    cudaStreamSynchronize(stream);

    std::vector<float> gpu_ms(iters);
    std::vector<double> wall_ms(iters);
    for (int i = 0; i < iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      cudaEventRecord(ev_start, stream);
      enc.encode_rgb_to_device_bf16(rgb.data(), H, W, stream);
      cudaEventRecord(ev_end, stream);
      cudaEventSynchronize(ev_end);
      auto t1 = std::chrono::steady_clock::now();
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev_start, ev_end);
      gpu_ms[i] = ms;
      wall_ms[i] =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    std::sort(gpu_ms.begin(), gpu_ms.end());
    std::sort(wall_ms.begin(), wall_ms.end());
    const float gpu_med = gpu_ms[iters / 2];
    const float gpu_mean =
        std::accumulate(gpu_ms.begin(), gpu_ms.end(), 0.0f) / iters;
    const double wall_med = wall_ms[iters / 2];
    const auto g = compute_image_grid_thw(H, W, enc.config());

    std::cout << std::fixed << std::setprecision(3) << "  " << H << "x" << W
              << " (tokens=" << g.num_merged_tokens()
              << ", vit_seq=" << g.vit_seq_len() << "):"
              << " GPU median=" << gpu_med << " ms"
              << " mean=" << gpu_mean << " ms"
              << " | E2E wall median=" << wall_med << " ms\n";
  }

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_end);
  cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/data01/models/Inkling-2-Mini";
  std::string golden_path;
  bool use_fp8 = false;
  bool do_bench = false;
  int warmup = 10;
  int iters = 50;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
      golden_path = argv[++i];
    } else if (std::strcmp(argv[i], "--fp8") == 0) {
      use_fp8 = true;
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      do_bench = true;
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    }
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::cout << "Device: " << prop.name << " (SM" << prop.major << prop.minor
            << ")\n";

  auto t_load0 = std::chrono::steady_clock::now();
  Inkling2VisionEncoder enc(model_dir, use_fp8);
  auto t_load1 = std::chrono::steady_clock::now();
  const double load_ms =
      std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

  std::cout << std::fixed << std::setprecision(2) << "Loaded Inkling2Vision in "
            << load_ms << " ms | weights VRAM="
            << (enc.weights_vram_bytes() / (1024.0 * 1024.0)) << " MiB\n";

  bool ok = true;
  if (!golden_path.empty()) {
    ok = run_golden_parity(enc, golden_path);
  }
  if (do_bench) {
    run_benchmark(enc, warmup, iters);
  }

  std::cout << std::fixed << std::setprecision(2) << "Final VRAM: weights="
            << (enc.weights_vram_bytes() / (1024.0 * 1024.0))
            << " MiB, workspace="
            << (enc.workspace_vram_bytes() / (1024.0 * 1024.0)) << " MiB, total="
            << ((enc.weights_vram_bytes() + enc.workspace_vram_bytes()) /
                (1024.0 * 1024.0))
            << " MiB\n";

  return ok ? 0 : 1;
}
