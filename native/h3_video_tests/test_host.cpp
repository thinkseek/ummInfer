// SPDX-License-Identifier: Apache-2.0
// Host-only unit tests for MiniMax-H3 Video+Audio math:
//   - Dual rectified-flow scheduler (shift=12 video, shift=3 audio) + blend update
//   - Frame alignment, video/audio latent counts, canvas resolution
//   - 3-modality T2VA packed layout & 3D position IDs (float64)
//   - 3D Video VAE RoPE (48 rotary dims, theta=100)
//   - 3D video patchify / unpatchify roundtrip
//   - PCM16 stereo WAV encoder + ImageNet RGB24 conversion
#include "h3/embeddings.hpp"
#include "h3_video/video_layout.hpp"
#include "h3_video/video_scheduler.hpp"
#include "h3_video/wav_writer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace umminfer::h3_video;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void check_near(double a, double b, double tol, const char* msg) {
  if (std::fabs(a - b) > tol) {
    std::fprintf(stderr, "FAIL: %s (got %.9f expected %.9f diff=%.3e)\n", msg,
                 a, b, std::fabs(a - b));
    ++g_failures;
  }
}

void test_scheduler() {
  const FlowSchedule sv50 = build_flow_schedule(50, kVideoFlowShift);
  const FlowSchedule sa50 = build_flow_schedule(50, kAudioFlowShift);
  check(sv50.sigmas.size() == 50, "sv50 has 50 sigmas");
  check(sa50.sigmas.size() == 50, "sa50 has 50 sigmas");
  check(sv50.timesteps.size() == 49, "sv50 has 49 timesteps");
  check_near(sv50.sigmas.front(), 1.0, 1e-7, "sv50 starts at 1.0");
  check_near(sv50.sigmas.back(), 0.0, 1e-7, "sv50 ends at 0.0");
  check_near(sv50.timesteps[0], 0.0, 1e-7, "sv50 t[0]==0");
  check_near(sv50.timesteps[1], 0.0017331243, 1e-6, "sv50 t[1] matches diffusers");
  check_near(sa50.timesteps[1], 0.0068965554, 1e-6, "sa50 t[1] matches diffusers");

  const FlowSchedule sv10 = build_flow_schedule(10, kVideoFlowShift);
  const FlowSchedule sa10 = build_flow_schedule(10, kAudioFlowShift);
  check_near(sv10.timesteps[3], 0.040000081, 1e-6, "sv10 t[3]");
  check_near(sa10.timesteps[3], 0.142857194, 1e-6, "sa10 t[3]");

  // Verify blend Euler update matches x_next = r*x + (1-r)*(x + (1-t)*v)
  float x[4] = {1.0f, -2.0f, 0.5f, 3.0f};
  const float v[4] = {0.25f, 0.5f, -1.0f, 0.0f};
  const float sigma = sv10.sigmas[3];
  const float sigma_next = sv10.sigmas[4];
  const float t = sv10.timesteps[3];
  euler_blend_step_host(x, v, t, sigma, sigma_next, 4);
  const float r = sigma_next / sigma;
  const float expected0 = r * 1.0f + (1.0f - r) * (1.0f + (1.0f - t) * 0.25f);
  check_near(x[0], expected0, 1e-6, "euler blend update x[0]");
}

void test_geometry_and_layout() {
  check(align_num_frames(5) == 5, "align 5 -> 5");
  check(align_num_frames(20) == 22, "align 20 -> 22");
  check(align_num_frames(22) == 22, "align 22 -> 22");
  check(align_num_frames(124) == 124, "align 124 -> 124");

  check(video_latent_num_frames(5) == 2, "latent frames 5 -> 2");
  check(video_latent_num_frames(22) == 7, "latent frames 22 -> 7");
  check(video_latent_num_frames(39) == 12, "latent frames 39 -> 12");
  check(video_latent_num_frames(124) == 37, "latent frames 124 -> 37");

  check(audio_latent_num_frames(22) == 37, "audio latents 22f -> 37");
  check(audio_latent_num_frames(124) == 207, "audio latents 124f -> 207");

  auto [ch, cw] = resolve_canvas_size(16.0, 9.0);
  check(ch == 768 && cw == 1344, "default 16:9 canvas is 768x1344");

  // Layout test matching Stage 0 golden geometry: Nt=16, 256x256, 22 frames
  const VideoPackedLayout L = build_t2va_layout(16, 256, 256, 22);
  check(L.num_latent_frames == 7, "layout lf=7");
  check(L.latent_h == 16 && L.latent_w == 16, "layout lh=16 lw=16");
  check(L.num_audio_latents == 37 && L.num_audio_rows == 74, "layout na=37 rows=74");
  check(L.num_video_rows == 7 * 8 * 8, "layout nv=448");
  check(L.seq_len == 16 + 74 + 448, "layout seq_len=538");
  check(L.token_tags[0] == kTextTag, "text tag at 0");
  check(L.token_tags[16] == kAudioTag, "audio tag at 16");
  check(L.token_tags[16 + 74] == kVideoTag, "video tag at 90");

  // Audio channel 0 pinned to w_grid[0]=0.0, channel 1 pinned to w_grid[-1]=28.0
  check_near(L.position_ids[(16 + 0) * 3 + 0], 16.0, 1e-9, "audio ch0 t0");
  check_near(L.position_ids[(16 + 0) * 3 + 1], 0.0, 1e-9, "audio ch0 h");
  check_near(L.position_ids[(16 + 0) * 3 + 2], 0.0, 1e-9, "audio ch0 w_pin");
  check_near(L.position_ids[(16 + 37) * 3 + 0], 16.0, 1e-9, "audio ch1 t0");
  check_near(L.position_ids[(16 + 37) * 3 + 2], 28.0, 1e-9, "audio ch1 w_pin");

  // Video temporal grid: origin=16, step0=5/3*1, step1=5/3*4, ...
  const int v0 = 16 + 74;
  check_near(L.position_ids[v0 * 3 + 0], 16.0, 1e-9, "video f0 t");
  check_near(L.position_ids[(v0 + 64) * 3 + 0], 16.0 + 5.0 / 3.0, 1e-9,
             "video f1 t");
  check_near(L.position_ids[(v0 + 128) * 3 + 0], 16.0 + 25.0 / 3.0, 1e-9,
             "video f2 t");
}

void test_3d_patchify_and_vae_rope() {
  const int C = 24, T = 3, H = 4, W = 6;
  std::vector<float> orig(static_cast<size_t>(C) * T * H * W);
  for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<float>(i) * 0.01f;
  const std::vector<float> rows = patchify_video_latents_host(orig, C, T, H, W);
  check(rows.size() == orig.size(), "patchify preserves numel");
  const std::vector<float> back = unpatchify_video_rows_host(rows, C, T, H, W);
  for (size_t i = 0; i < orig.size(); ++i) {
    check_near(back[i], orig[i], 1e-7, "3d patchify roundtrip");
    if (g_failures > 10) break;
  }

  // Video VAE 3D RoPE: (7, 16, 16) + 5 suffix tokens -> 1797 * 48
  const auto rot = build_video_vae_rotary_3d(7, 16, 16, 4, 100.0f);
  const int S = 7 * 16 * 16 + 5;
  check(static_cast<int>(rot.cos.size()) == S * 48, "vae3d rope cos size");
  // Suffix tokens at (0,0,0) must have cos=1, sin=0
  for (int d = 0; d < 48; ++d) {
    check_near(rot.cos[(S - 1) * 48 + d], 1.0, 1e-6, "vae3d suffix cos==1");
    check_near(rot.sin[(S - 1) * 48 + d], 0.0, 1e-6, "vae3d suffix sin==0");
  }
  // Verify duplication: first half == second half
  for (int d = 0; d < 24; ++d) {
    check_near(rot.cos[d], rot.cos[24 + d], 1e-7, "vae3d rope duplicated cos");
    check_near(rot.sin[d], rot.sin[24 + d], 1e-7, "vae3d rope duplicated sin");
  }
}

void test_wav_and_rgb24() {
  std::vector<float> audio(2 * 100, 0.0f);
  for (int i = 0; i < 100; ++i) {
    audio[i] = std::sin(0.1f * i);
    audio[100 + i] = std::cos(0.1f * i);
  }
  const std::string wav = encode_wav_pcm16(audio.data(), 2, 100, 32000);
  check(wav.size() == 44 + 2 * 100 * 2, "wav byte size");
  check(std::memcmp(wav.data(), "RIFF", 4) == 0, "wav RIFF header");
  check(std::memcmp(wav.data() + 8, "WAVE", 4) == 0, "wav WAVE header");
  check(std::memcmp(wav.data() + 36, "data", 4) == 0, "wav data chunk");

  // ImageNet zero-normalized -> [0.485, 0.456, 0.406] * 255 -> [124, 116, 104]
  std::vector<float> zero_vid(3 * 2 * 2 * 2, 0.0f);
  const auto rgb = video_imagenet_to_rgb24(zero_vid.data(), 2, 2, 2);
  check(rgb.size() == 2 * 2 * 2 * 3, "rgb24 size");
  check(rgb[0] == 124 && rgb[1] == 116 && rgb[2] == 104,
        "ImageNet mean RGB24 conversion");
}

}  // namespace

int main() {
  test_scheduler();
  test_geometry_and_layout();
  test_3d_patchify_and_vae_rope();
  test_wav_and_rgb24();
  if (g_failures == 0) {
    std::printf("ALL h3_video_host_tests PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "h3_video_host_tests FAILED (%d failures)\n", g_failures);
  return 1;
}
