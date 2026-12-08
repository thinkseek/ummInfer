// SPDX-License-Identifier: Apache-2.0
// Host-only parity checks for the H3 math layer. Every numeric assertion is
// pinned to a value produced by the diffusers/transformers reference, so a
// broken reshape or flipped sin/cos fails here without a GPU.
#include "h3/embeddings.hpp"
#include "h3/layout.hpp"
#include "h3/png.hpp"
#include "h3/scheduler.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("check failed: ") + what);
}

bool close(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

}  // namespace

int main() {
  using namespace umminfer::h3;

  // ---- scheduler: fixed 7-point grid, fp32 round trip --------------------
  const H3Schedule sched = build_h3_schedule();
  check(sched.sigmas.size() == 7, "7 sigma points");
  check(sched.timesteps.size() == 6, "6 model evaluations");
  check(sched.sigmas.back() == 0.0f, "terminal sigma zero");
  check(close(sched.sigmas[0], 1.0f, 0.0f), "sigma0");
  check(close(sched.sigmas[1], 0.9675236940383911f, 1e-7f), "sigma1");
  check(close(sched.sigmas[5], 0.23200887441635132f, 1e-7f), "sigma5");
  check(close(sched.timesteps[0], 0.0f, 0.0f), "t0 zero (fully noised)");
  check(close(sched.timesteps[1], 0.03247630596160889f, 1e-7f), "t1");
  check(close(sched.timesteps[5], 0.7679911255836487f, 1e-7f), "t5");

  // velocity form: prev = sample + (sigma - sigma_next) * v
  std::vector<float> sample = {1.0f, -2.0f};
  const std::vector<float> vel = {0.5f, 4.0f};
  h3_velocity_step_f32(sample.data(), vel.data(), 0.75f, 0.5327739119529724f,
                       2);
  const float d = 0.75f - 0.5327739119529724f;
  check(close(sample[0], 1.0f + d * 0.5f, 1e-6f), "velocity step a");
  check(close(sample[1], -2.0f + d * 4.0f, 1e-6f), "velocity step b");

  // ---- layout: 1024 canvas -> 64x64 latent, 32x32 patch grid -------------
  const PackedLayout L = build_text2image_layout(12, 1024, 1024);
  check(L.latent_h == 64 && L.latent_w == 64, "latent 64x64");
  check(L.grid_h == 32 && L.grid_w == 32, "patch grid 32x32");
  check(L.num_image_rows == 1024, "1024 image rows");
  check(L.seq_len == 1036, "seq len text+image");
  check(L.text_indices.size() == 12 && L.image_indices.size() == 1024,
        "index vectors");
  check(L.token_tags[0] == kTextTag && L.token_tags[11] == kTextTag,
        "text tags");
  check(L.token_tags[12] == kImageTag && L.token_tags.back() == kImageTag,
        "image tags");
  // text rows carry their 1-D slot on the time axis, zero on h/w
  check(L.position_ids[0] == 0.0 && L.position_ids[3] == 1.0, "text t axis");
  check(L.position_ids[1] == 0.0 && L.position_ids[2] == 0.0, "text hw zero");
  // image rows share rotary time = num_text; spatial grid spans [0, 32)
  const double* img0 = L.position_ids.data() + 12ull * 3;
  check(img0[0] == 12.0, "image rotary time");
  check(img0[1] == 0.0 && img0[2] == 0.0, "first image cell origin");
  const double* last = L.position_ids.data() + (L.seq_len - 1ull) * 3;
  check(last[1] == 31.0 && last[2] == 31.0, "last cell excludes endpoint");

  // row timestep plan: one uniform timestep per step
  const auto plan = build_row_timestep_plan(sched.timesteps, L.seq_len);
  check(plan.size() == 6 && plan[3].unique_timesteps.size() == 1,
        "six single-value plans");
  check(plan[3].timestep_indices.size() == static_cast<size_t>(L.seq_len) &&
            plan[3].timestep_indices[999] == 0,
        "all rows index the single timestep");

  // ---- patchify / unpatchify round trip and reference channel order ------
  const int C = 24, H = 4, W = 4;
  std::vector<float> chw(C * H * W);
  for (int i = 0; i < C * H * W; ++i) chw[i] = static_cast<float>(i);
  const auto rows = patchify_latents(chw, C, H, W);
  check(rows.size() == 4 * C * 2 * 2, "patch row count");
  // reference permute puts channel slow, patch offset fast: [0,1,4,5]
  check(rows[0] == 0.0f && rows[1] == 1.0f && rows[2] == 4.0f &&
            rows[3] == 5.0f,
        "patchify channel/offset order");
  const auto back = unpatchify_rows(rows, C, H, W);
  check(back == chw, "unpatchify inverse");

  // ---- sinusoidal timestep embedding -------------------------------------
  const float t1 = 0.03247630596160889f;
  const auto emb = sinusoidal_time_embed(std::vector<float>{t1}, 256);
  check(emb.size() == 256, "embedding width");
  // golden from diffusers get_timestep_embedding(flip_sin_to_cos=True)
  check(close(emb[0], 0.999472678f, 2e-7f), "emb cos0");
  check(close(emb[1], 0.999543369f, 2e-7f), "emb cos1");
  check(close(emb[127], 1.0f, 1e-7f), "emb cos tail");
  check(close(emb[128], 0.032470599f, 2e-7f), "emb sin head");
  check(close(emb[255], 3.49e-06f, 1e-7f), "emb sin tail");

  // ---- DiT rotary table ---------------------------------------------------
  // single row, position (5, 1.234567, 31.9); golden freqs from torch fp64.
  const std::vector<float> pos = {5.0f, 1.234567f, 31.9f};
  const RotaryTable rt = build_dit_rotary(pos, 1, 16, 10000.0f);
  check(rt.cos.size() == 96 && rt.sin.size() == 96, "rotary width 96");
  // angle table is duplicated; cos of the first angle = cos(5)
  check(close(rt.cos[0], std::cos(5.0f), 1e-6f), "rotary t cos");
  check(close(rt.sin[0], std::sin(5.0f), 1e-6f), "rotary t sin");
  // w-axis last freq of the first 48-elem block, golden 0.005672711318
  check(close(rt.sin[47], std::sin(0.005672711318f), 1e-6f),
        "rotary w last-freq sin");
  check(rt.cos[48] == rt.cos[0], "duplicated freq block");

  // ---- PNG: signature, chunk walk, and ImageNet truncation bytes ---------
  // raw normalized value 0.0 un-normalizes to the ImageNet means:
  // 0.485*255=123.675 -> trunc 123, 0.456*255=116.28 -> 116, 103.53 -> 103.
  std::vector<float> chw_px(3 * 2 * 2, 0.0f);
  const RgbaImage img = imagenet_chw_to_rgba(chw_px.data(), 2, 2);
  check(img.rgba[0] == 123 && img.rgba[1] == 116 && img.rgba[2] == 103 &&
            img.rgba[3] == 255,
        "imagenet un-normalize with truncation");
  const std::string png = encode_png(img);
  static const unsigned char kSig[8] = {0x89, 'P', 'N', 'G',
                                        0x0d, 0x0a, 0x1a, 0x0a};
  check(png.size() > 40 && std::memcmp(png.data(), kSig, 8) == 0,
        "png signature");
  check(png.compare(12, 4, "IHDR") == 0, "png IHDR first chunk");
  bool saw_idat = false, saw_iend = false;
  size_t ppos = 8;
  while (ppos + 12 <= png.size()) {
    const uint32_t len =
        (static_cast<uint32_t>(static_cast<unsigned char>(png[ppos])) << 24) |
        (static_cast<uint32_t>(static_cast<unsigned char>(png[ppos + 1]))
         << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(png[ppos + 2]))
         << 8) |
        static_cast<unsigned char>(png[ppos + 3]);
    const std::string type = png.substr(ppos + 4, 4);
    if (type == "IDAT") saw_idat = true;
    if (type == "IEND") {
      saw_iend = true;
      check(len == 0 && ppos + 12 == png.size(), "IEND is last");
    }
    ppos += 12 + len;
  }
  check(saw_idat && saw_iend, "png IDAT and IEND");

  std::printf("h3_host_tests: ok\n");
  return 0;
}
