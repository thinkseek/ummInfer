// SPDX-License-Identifier: Apache-2.0
// Pure C++ host-only unit tests for Inkling-2-Mini vision preprocessing,
// bilinear posemb interpolation, axial 2D RoPE math, config parsing, and
// mmap safetensors loading (zero CUDA required).
#include "vision_preprocess.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace umminfer::inkling2_vision;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond    \
                << "\n";                                                     \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
  do {                                                                       \
    const double _a = static_cast<double>(a);                                \
    const double _b = static_cast<double>(b);                                \
    if (std::fabs(_a - _b) > (tol)) {                                        \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #a " ("  \
                << _a << ") != " #b " (" << _b << "), tol=" << (tol)         \
                << "\n";                                                     \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

void test_grid_thw() {
  VisionConfig cfg;
  CHECK(cfg.tile_size() == 40);
  CHECK(cfg.patch_dim() == 1200);
  CHECK(cfg.merged_dim() == 4096);

  {
    auto g = compute_image_grid_thw(400, 400, cfg);
    CHECK(g.t == 1 && g.h == 10 && g.w == 10);
    CHECK(g.num_merged_tokens() == 100);
    CHECK(g.num_native_patches() == 400);
    CHECK(g.vit_seq_len() == 401);
  }
  {
    auto g = compute_image_grid_thw(560, 400, cfg);
    CHECK(g.t == 1 && g.h == 14 && g.w == 10);
    CHECK(g.num_merged_tokens() == 140);
    CHECK(g.num_native_patches() == 560);
    CHECK(g.vit_seq_len() == 561);
  }
  {
    auto g = compute_image_grid_thw(413, 377, cfg);
    CHECK(g.t == 1 && g.h == 11 && g.w == 10);
    CHECK(g.num_merged_tokens() == 110);
    CHECK(g.num_native_patches() == 440);
    CHECK(g.vit_seq_len() == 441);
  }
  {
    auto g = compute_image_grid_thw(1, 41, cfg);
    CHECK(g.t == 1 && g.h == 1 && g.w == 2);
    CHECK(g.num_merged_tokens() == 2);
    CHECK(g.num_native_patches() == 8);
    CHECK(g.vit_seq_len() == 9);
  }
}

void test_rgba_checkerboard() {
  const int H = 16, W = 16;
  std::vector<uint8_t> rgba(H * W * 4, 0);
  // (0, 0): even block (0+0=0 -> bg=204), alpha=0 -> 204
  rgba[(0 * W + 0) * 4 + 0] = 10;
  rgba[(0 * W + 0) * 4 + 3] = 0;
  // (0, 8): odd block (0+1=1 -> bg=153), alpha=0 -> 153
  rgba[(0 * W + 8) * 4 + 0] = 250;
  rgba[(0 * W + 8) * 4 + 3] = 0;
  // (8, 8): even block (1+1=2 -> bg=204), alpha=128, r=100
  rgba[(8 * W + 8) * 4 + 0] = 100;
  rgba[(8 * W + 8) * 4 + 1] = 200;
  rgba[(8 * W + 8) * 4 + 2] = 50;
  rgba[(8 * W + 8) * 4 + 3] = 128;
  // (1, 1): opaque alpha=255 -> exact color
  rgba[(1 * W + 1) * 4 + 0] = 42;
  rgba[(1 * W + 1) * 4 + 1] = 99;
  rgba[(1 * W + 1) * 4 + 2] = 201;
  rgba[(1 * W + 1) * 4 + 3] = 255;

  std::vector<uint8_t> rgb;
  rgba_to_rgb_checkerboard(rgba.data(), H, W, rgb);
  CHECK(rgb.size() == static_cast<size_t>(H * W * 3));
  CHECK(rgb[(0 * W + 0) * 3 + 0] == 204);
  CHECK(rgb[(0 * W + 8) * 3 + 0] == 153);
  CHECK(rgb[(8 * W + 8) * 3 + 0] == (100 * 128 + 204 * 127 + 127) / 255);
  CHECK(rgb[(8 * W + 8) * 3 + 1] == (200 * 128 + 204 * 127 + 127) / 255);
  CHECK(rgb[(8 * W + 8) * 3 + 2] == (50 * 128 + 204 * 127 + 127) / 255);
  CHECK(rgb[(1 * W + 1) * 3 + 0] == 42);
  CHECK(rgb[(1 * W + 1) * 3 + 1] == 99);
  CHECK(rgb[(1 * W + 1) * 3 + 2] == 201);
}

void test_preprocess_and_padding() {
  VisionConfig cfg;
  const int H = 45, W = 37;  // pads to 80 x 40 -> grid [1, 2, 1]
  std::vector<uint8_t> rgb(H * W * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      rgb[(y * W + x) * 3 + 0] = static_cast<uint8_t>((y * 5 + x) % 256);
      rgb[(y * W + x) * 3 + 1] = static_cast<uint8_t>((y + x * 3) % 256);
      rgb[(y * W + x) * 3 + 2] = static_cast<uint8_t>(255 - ((y + x) % 256));
    }
  }

  auto prep = preprocess_rgb_to_patches(rgb.data(), H, W, cfg);
  CHECK(prep.grid_thw.h == 2 && prep.grid_thw.w == 1);
  CHECK(prep.pixel_values.size() == 2u * 40 * 40 * 3);
  CHECK(prep.flat_patches.size() == 8u * 20 * 20 * 3);

  const float expected_pad = (-1.0f * cfg.rescale_factor - 0.5f) / 0.5f;

  // Check pixel (y=0, x=0) in tile 0, dy=0, dx=0 -> patch 0, py=0, px=0
  for (int c = 0; c < 3; ++c) {
    const float exp_v = (static_cast<float>(rgb[c]) * cfg.rescale_factor - 0.5f) / 0.5f;
    CHECK_NEAR(prep.pixel_values[c], exp_v, 1e-6);
    CHECK_NEAR(prep.flat_patches[c], exp_v, 1e-6);
  }

  // Check padded pixel (y=0, x=39) -> tile 0, dy=0, dx=39 -> patch 1 (ir=0, ic=1), py=0, px=19
  for (int c = 0; c < 3; ++c) {
    const float pv = prep.pixel_values[(0 * 40 + 39) * 3 + c];
    const float fp = prep.flat_patches[1 * 1200 + (0 * 20 + 19) * 3 + c];
    CHECK_NEAR(pv, expected_pad, 1e-6);
    CHECK_NEAR(fp, expected_pad, 1e-6);
  }

  // Check pixel (y=44, x=25) -> tile 1 (br=1, bc=0), dy=4, dx=25
  // -> in_row=0, in_col=1 -> patch_idx = (1*2 + 0)*2 + 1 = 5, py=4, px=5
  for (int c = 0; c < 3; ++c) {
    const uint8_t raw = rgb[(44 * W + 25) * 3 + c];
    const float exp_v = (static_cast<float>(raw) * cfg.rescale_factor - 0.5f) / 0.5f;
    const float pv = prep.pixel_values[1 * 4800 + (4 * 40 + 25) * 3 + c];
    const float fp = prep.flat_patches[5 * 1200 + (4 * 20 + 5) * 3 + c];
    CHECK_NEAR(pv, exp_v, 1e-6);
    CHECK_NEAR(fp, exp_v, 1e-6);
  }

  // Check padded bottom pixel (y=50, x=10) -> tile 1, dy=10, dx=10 -> patch 4, py=10, px=10
  for (int c = 0; c < 3; ++c) {
    const float fp = prep.flat_patches[4 * 1200 + (10 * 20 + 10) * 3 + c];
    CHECK_NEAR(fp, expected_pad, 1e-6);
  }
}

void test_posemb_bilinear_taps() {
  VisionConfig cfg;
  // Case 1: exact 32x32 native patch grid (grid_h=16, grid_w=16) -> identity!
  {
    ImageGridTHW g{1, 16, 16};
    auto taps = compute_posemb_bilinear_taps(g, cfg);
    CHECK(taps.num_patches == 1024);
    for (int p = 0; p < 1024; ++p) {
      const int in_col = p % 2;
      const int in_row = (p / 2) % 2;
      const int bc = (p / 4) % 16;
      const int br = p / (4 * 16);
      const int row = br * 2 + in_row;
      const int col = bc * 2 + in_col;
      const int expected_idx = row * 32 + col;
      // On identity grid, src == idx exactly -> weight[0] == 1.0, others == 0.0
      CHECK(taps.indices[p * 4 + 0] == expected_idx);
      CHECK_NEAR(taps.weights[p * 4 + 0], 1.0f, 1e-6);
      CHECK_NEAR(taps.weights[p * 4 + 1], 0.0f, 1e-6);
      CHECK_NEAR(taps.weights[p * 4 + 2], 0.0f, 1e-6);
      CHECK_NEAR(taps.weights[p * 4 + 3], 0.0f, 1e-6);
    }
  }
  // Case 2: non-square 14x10 merged -> 28x20 native patches
  {
    ImageGridTHW g{1, 14, 10};
    auto taps = compute_posemb_bilinear_taps(g, cfg);
    CHECK(taps.num_patches == 560);
    for (int p = 0; p < 560; ++p) {
      float sum_w = 0.0f;
      for (int k = 0; k < 4; ++k) {
        int idx = taps.indices[p * 4 + k];
        float w = taps.weights[p * 4 + k];
        CHECK(idx >= 0 && idx < 1024);
        CHECK(w >= 0.0f && w <= 1.0f);
        sum_w += w;
      }
      CHECK_NEAR(sum_w, 1.0f, 1e-5);
    }
    // Verify patch 0 (row=0, col=0):
    // src_h = 0.5 * 32 / 28 - 0.5 = 0.07142857 -> fh=0, wh0=0.9285714, wh1=0.07142857
    // src_w = 0.5 * 32 / 20 - 0.5 = 0.3 -> fw=0, ww0=0.7, ww1=0.3
    const float wh0 = 1.0f - (0.5f * 32.0f / 28.0f - 0.5f);
    const float wh1 = (0.5f * 32.0f / 28.0f - 0.5f);
    CHECK(taps.indices[0] == 0);
    CHECK(taps.indices[1] == 1);
    CHECK(taps.indices[2] == 32);
    CHECK(taps.indices[3] == 33);
    CHECK_NEAR(taps.weights[0], wh0 * 0.7f, 1e-6);
    CHECK_NEAR(taps.weights[1], wh0 * 0.3f, 1e-6);
    CHECK_NEAR(taps.weights[2], wh1 * 0.7f, 1e-6);
    CHECK_NEAR(taps.weights[3], wh1 * 0.3f, 1e-6);
  }
}

void test_axial_rope() {
  VisionConfig cfg;
  ImageGridTHW g{1, 14, 10};  // 560 patches -> seq_len = 561
  auto rope = compute_axial_rope_cos_sin(g, cfg);
  CHECK(rope.seq_len == 561);
  CHECK(rope.num_pairs == 32);

  // Token 0 is CLS at (0, 0) -> cos = 1, sin = 0 everywhere
  for (int j = 0; j < 32; ++j) {
    CHECK_NEAR(rope.cos_table[j], 1.0f, 1e-6);
    CHECK_NEAR(rope.sin_table[j], 0.0f, 1e-6);
  }

  // Token 1 is patch 0 -> (row=0, col=0) -> 1-indexed (pos_h=1, pos_w=1)
  // j=0: pos_w * inv_freq[0] = 1.0 * 1.0 = 1.0 rad
  // j=16: pos_h * inv_freq[0] = 1.0 * 1.0 = 1.0 rad
  CHECK_NEAR(rope.cos_table[1 * 32 + 0], std::cos(1.0f), 1e-6);
  CHECK_NEAR(rope.sin_table[1 * 32 + 0], std::sin(1.0f), 1e-6);
  CHECK_NEAR(rope.cos_table[1 * 32 + 16], std::cos(1.0f), 1e-6);
  CHECK_NEAR(rope.sin_table[1 * 32 + 16], std::sin(1.0f), 1e-6);

  // Token 3 is patch 2 (in_row=1, in_col=0, br=0, bc=0) -> (pos_h=2, pos_w=1)
  // Notice: freq_w is in [0..15] (angle=1.0), freq_h is in [16..31] (angle=2.0)!
  CHECK_NEAR(rope.cos_table[3 * 32 + 0], std::cos(1.0f), 1e-6);
  CHECK_NEAR(rope.sin_table[3 * 32 + 0], std::sin(1.0f), 1e-6);
  CHECK_NEAR(rope.cos_table[3 * 32 + 16], std::cos(2.0f), 1e-6);
  CHECK_NEAR(rope.sin_table[3 * 32 + 16], std::sin(2.0f), 1e-6);

  // Unit norm check across all tokens and pairs
  for (size_t i = 0; i < rope.cos_table.size(); ++i) {
    float c = rope.cos_table[i];
    float s = rope.sin_table[i];
    CHECK_NEAR(c * c + s * s, 1.0f, 1e-5);
  }
}

void test_config_and_safetensors_reader() {
  // 1. Config JSON test
  const std::string cfg_path = "/tmp/inkling2_vision_test_config.json";
  {
    std::ofstream ofs(cfg_path);
    ofs << R"({
      "model_type": "inkling2_loop",
      "vision_config": {
        "model_type": "inkling2_vision",
        "text_hidden_size": 2304,
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": false,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-05
      }
    })";
  }
  VisionConfig cfg = load_vision_config_from_json(cfg_path);
  CHECK(cfg.hidden_size == 1024);
  CHECK(cfg.intermediate_size == 4096);
  CHECK(cfg.num_hidden_layers == 23);
  CHECK(cfg.num_attention_heads == 16);
  CHECK(cfg.head_dim == 64);
  CHECK(cfg.patch_size == 20);
  CHECK(cfg.spatial_merge_size == 2);
  CHECK(cfg.posemb_grid_size == 32);
  CHECK(cfg.projection_hidden_dim == 4096);
  CHECK(!cfg.projector_bias);
  CHECK(cfg.text_hidden_size == 2304);
  CHECK_NEAR(cfg.layer_norm_eps, 1e-5f, 1e-9);
  std::remove(cfg_path.c_str());

  // 2. Safetensors mmap reader test
  const std::string st_path = "/tmp/inkling2_vision_test.safetensors";
  const std::string hdr =
      R"({"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}})";
  uint64_t hlen = hdr.size();
  const uint16_t payload[6] = {0x3f80, 0x4000, 0x4040, 0x4080, 0xbf80, 0x0000};
  {
    std::ofstream ofs(st_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ofs.write(reinterpret_cast<const char*>(payload), sizeof(payload));
  }
  {
    SafetensorsReader reader(st_path);
    CHECK(reader.contains("w"));
    CHECK(!reader.contains("missing"));
    const auto& ti = reader.info("w");
    CHECK(ti.dtype == "BF16");
    CHECK(ti.shape.size() == 2 && ti.shape[0] == 2 && ti.shape[1] == 3);
    CHECK(ti.byte_size == 12);
    const auto* ptr = static_cast<const uint16_t*>(reader.data_ptr(ti));
    for (int i = 0; i < 6; ++i) {
      CHECK(ptr[i] == payload[i]);
    }
  }
  std::remove(st_path.c_str());
}

}  // namespace

int main() {
  test_grid_thw();
  test_rgba_checkerboard();
  test_preprocess_and_padding();
  test_posemb_bilinear_taps();
  test_axial_rope();
  test_config_and_safetensors_reader();

  if (g_failures == 0) {
    std::cout << "ALL inkling2_vision_host_tests PASSED\n";
    return 0;
  }
  std::cerr << g_failures << " test assertions FAILED\n";
  return 1;
}
