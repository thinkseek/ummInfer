// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA test & parity harness for Dsv41VisionEncoder (32-layer ViT +
// 2-layer Aligner + RGB preprocessor + image_start/newline/end span assembly).
#include "dsv41_config.hpp"
#include "dsv41_vision.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace umminfer::deepseek_v41;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage: %s <model_dir> [--dump-patches-bin <in.bin> <n_h> <n_w> <out.bin>]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  auto cfg = Dsv41Config::from_model_dir(model_dir);

  // 1. Verify image resize planner on representative sizes (small, 544x544, 1920x1080, ultra-wide/tall).
  {
    auto p1 = plan_vision_image_grid(224, 224, cfg.vision_config);
    CHECK(p1.best_width >= 544 && p1.best_height >= 544);
    CHECK(p1.best_width % 14 == 0 && p1.best_height % 14 == 0);
    CHECK(p1.num_span_tokens() <= cfg.vision_config.max_image_tokens);

    auto p2 = plan_vision_image_grid(1920, 1080, cfg.vision_config);
    CHECK(p2.best_width % 14 == 0 && p2.best_height % 14 == 0);
    CHECK(p2.num_span_tokens() <= cfg.vision_config.max_image_tokens);
    std::printf("[PASS] plan_vision_image_grid (224x224 -> %dx%d [%d span toks], "
                "1920x1080 -> %dx%d [%d span toks])\n",
                p1.best_width, p1.best_height, p1.num_span_tokens(),
                p2.best_width, p2.best_height, p2.num_span_tokens());
  }

  Dsv41VisionEncoder enc(cfg, model_dir, /*device_id=*/0);
  std::printf("[INFO] Vision weights VRAM: %.2f MiB, delimiters=%s\n",
              static_cast<double>(enc.weights_vram_bytes()) / (1024.0 * 1024.0),
              enc.has_delimiter_embeddings() ? "yes" : "no");
  CHECK(enc.weights_vram_bytes() > 900ULL * 1024 * 1024);

  // Optional binary parity mode: reads exact BF16 patches from Python and writes FP32 output.
  if (argc >= 7 && std::string(argv[2]) == "--dump-patches-bin") {
    const std::string in_path = argv[3];
    const int n_h = std::stoi(argv[4]);
    const int n_w = std::stoi(argv[5]);
    const std::string out_path = argv[6];
    const size_t n_elems = static_cast<size_t>(n_h) * n_w * 588;
    std::vector<uint16_t> patches(n_elems);
    {
      std::ifstream fin(in_path, std::ios::binary);
      CHECK(fin.good());
      fin.read(reinterpret_cast<char*>(patches.data()),
               static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));
      CHECK(fin.good());
    }
    // Warmup + timed run
    VisionImagePlan plan;
    double ms = 0.0;
    auto out = enc.encode_patches_to_host_fp32(patches.data(), n_h, n_w, &plan, &ms);
    out = enc.encode_patches_to_host_fp32(patches.data(), n_h, n_w, &plan, &ms);
    std::printf("[INFO] ViT+Aligner patches (%dx%d -> %dx%d LLM = %d rows): %.2f ms\n",
                n_h, n_w, plan.n_llm_h, plan.n_llm_w, plan.num_aligner_tokens(), ms);
    for (float v : out) CHECK(std::isfinite(v));
    {
      std::ofstream fout(out_path, std::ios::binary);
      CHECK(fout.good());
      fout.write(reinterpret_cast<const char*>(out.data()),
                 static_cast<std::streamsize>(out.size() * sizeof(float)));
    }
    std::printf("[PASS] wrote %zu FP32 values to %s\n", out.size(), out_path.c_str());
    return 0;
  }

  // Default RGB end-to-end smoke + timing test (640x360 synthetic gradient RGB).
  const int H = 360, W = 640;
  std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      rgb[(y * W + x) * 3 + 0] = static_cast<uint8_t>((x * 255) / W);
      rgb[(y * W + x) * 3 + 1] = static_cast<uint8_t>((y * 255) / H);
      rgb[(y * W + x) * 3 + 2] = static_cast<uint8_t>(((x + y) * 127) / (W + H));
    }
  }
  VisionImagePlan plan;
  double ms = 0.0;
  auto out = enc.encode_rgb_to_host_fp32(rgb.data(), H, W, &plan, &ms);
  out = enc.encode_rgb_to_host_fp32(rgb.data(), H, W, &plan, &ms);
  CHECK(out.size() == static_cast<size_t>(plan.num_aligner_tokens()) * 5120);
  double l2 = 0.0;
  for (float v : out) {
    CHECK(std::isfinite(v));
    l2 += static_cast<double>(v) * v;
  }
  CHECK(l2 > 1.0);
  if (enc.has_delimiter_embeddings()) {
    auto span = enc.encode_rgb_span_to_device_bf16(rgb.data(), H, W);
    CHECK(span.num_rows == plan.num_span_tokens());
    CHECK(span.embeddings_bf16_dev != nullptr);
  }
  std::printf("[PASS] test_dsv41_vision (%dx%d -> %dx%d ViT -> %dx%d aligner [%d span], "
              "L2=%.2f, time=%.2f ms, ws=%.1f MiB)\n",
              W, H, plan.n_vit_w, plan.n_vit_h, plan.n_llm_w, plan.n_llm_h,
              plan.num_span_tokens(), std::sqrt(l2), ms,
              static_cast<double>(enc.workspace_vram_bytes()) / (1024.0 * 1024.0));
  return 0;
}
