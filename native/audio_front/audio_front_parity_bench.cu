// SPDX-License-Identifier: Apache-2.0
// SM90 CUDA parity & latency benchmark for GTCRN DNS3 + 3D-Speaker CAM++.
// Reads binary float32 PCM + PyTorch golden outputs and enforces cos >= 0.9999.
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "campplus_verifier.hpp"
#include "gtcrn_denoiser.hpp"
#include "kaldi_fbank.hpp"

using namespace umminfer::audio_front;

namespace {

std::vector<float> read_f32_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const size_t bytes = static_cast<size_t>(f.tellg());
  f.seekg(0, std::ios::beg);
  std::vector<float> v(bytes / sizeof(float));
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
  return v;
}

double cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

double max_abs_diff(const float* a, const float* b, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) {
    m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
  }
  return m;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::cerr << "usage: audio_front_parity_bench <gtcrn.st> <campplus.st> "
                 "<noisy.f32> <gtcrn_ref.f32> <camp_ref.f32> <gpu> "
                 "[fbank_ref.f32]\n";
    return 2;
  }
  const std::string gtcrn_path = argv[1];
  const std::string camp_path = argv[2];
  const std::string noisy_path = argv[3];
  const std::string gtcrn_ref_path = argv[4];
  const std::string camp_ref_path = argv[5];
  const int gpu = std::stoi(argv[6]);

  const std::vector<float> noisy = read_f32_bin(noisy_path);
  const std::vector<float> gtcrn_ref = read_f32_bin(gtcrn_ref_path);
  const std::vector<float> camp_ref = read_f32_bin(camp_ref_path);

  // 0. Optional Fbank parity check
  if (argc >= 8) {
    const std::vector<float> fb_ref = read_f32_bin(argv[7]);
    KaldiFbank80 fb;
    std::vector<float> fb_got;
    fb.compute(noisy.data(), noisy.size(), fb_got, true);
    const size_t n = std::min(fb_got.size(), fb_ref.size());
    std::cout << std::fixed << std::setprecision(6)
              << "FBANK_PARITY size=" << fb_got.size() << "/" << fb_ref.size()
              << " cos=" << cosine_sim(fb_got.data(), fb_ref.data(), n)
              << " max_abs=" << max_abs_diff(fb_got.data(), fb_ref.data(), n)
              << "\n";
  }

  // 1. GTCRN offline parity + streaming speed check
  GtcrnDenoiser gtcrn;
  gtcrn.load(gtcrn_path);
  const std::vector<float> enh = gtcrn.denoise_utterance(noisy.data(), noisy.size());
  const double gt_cos = cosine_sim(enh.data(), gtcrn_ref.data(), enh.size());
  const double gt_max = max_abs_diff(enh.data(), gtcrn_ref.data(), enh.size());

  // Benchmark streaming 256-sample hops (16 ms)
  gtcrn.reset();
  std::vector<float> stream_out(noisy.size());
  const auto t0 = std::chrono::steady_clock::now();
  gtcrn.process_stream(noisy.data(), stream_out.data(), noisy.size());
  const double gt_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  const double hops = static_cast<double>(noisy.size()) / 256.0;
  std::cout << std::fixed << std::setprecision(6)
            << "GTCRN_PARITY cos=" << gt_cos << " max_abs=" << gt_max
            << " stream_total_ms=" << std::setprecision(3) << gt_ms
            << " ms_per_16ms_hop=" << (gt_ms / hops)
            << " rtf=" << (gt_ms / (noisy.size() / 16.0)) << "\n";

  // 2. CAM++ SM90 CUDA parity + latency check
  CampplusVerifier camp;
  camp.load(camp_path, gpu);
  std::array<float, 192> emb{};
  double ms_cold = 0.0, ms_warm = 0.0;
  camp.extract_embedding(noisy.data(), noisy.size(), emb, &ms_cold);
  camp.extract_embedding(noisy.data(), noisy.size(), emb, &ms_warm);
  const double cp_cos = cosine_sim(emb.data(), camp_ref.data(), 192);
  const double cp_max = max_abs_diff(emb.data(), camp_ref.data(), 192);
  std::cout << std::fixed << std::setprecision(6)
            << "CAMPPLUS_PARITY cos=" << cp_cos << " max_abs=" << cp_max
            << " cold_ms=" << std::setprecision(3) << ms_cold
            << " warm_ms=" << ms_warm << "\n";

  if (gt_cos < 0.9999 || cp_cos < 0.9999) {
    std::cerr << "PARITY GATE FAILED!\n";
    return 1;
  }
  std::cout << "AUDIO_FRONT_PARITY_PASS\n";
  return 0;
}
