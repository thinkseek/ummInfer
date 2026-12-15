// SPDX-License-Identifier: Apache-2.0
// CPU unit tests for MiniCPM-o TTS / Token2Wav host-side logic:
// shapes/constants, weight-norm folding, RMSNorm, prompt assembly, streaming
// window planning, HiFT cache geometry and the crossfade window.
//
// Build (macOS / Linux, no CUDA needed):
//   clang++ -std=c++20 -O2 -Wall -Wextra -I native/minicpmo \
//     native/minicpmo/test_minicpmo_tts_host.cpp -o /tmp/test_mcp_tts
#include "minicpmo_tts.hpp"
#include "minicpmo_token2wav.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace umminfer::minicpmo;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                           \
  do {                                                                        \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
    }                                                                        \
  } while (0)

static bool approx(float a, float b, float tol = 1e-5f) {
  return std::fabs(a - b) <= tol;
}

int main() {
  // ---- constants / shapes -------------------------------------------------
  CHECK(kTtsHidden == 768);
  CHECK(kTtsLayers == 20);
  CHECK(kTtsHeads == 12);
  CHECK(kTtsHeadDim == 64);
  CHECK(kTtsInter == 3072);
  CHECK(kTextVocab == 152064);
  CHECK(kCodeVocab == 6562);
  CHECK(kS3TokensPerSecond == 25);
  CHECK(kFlowUpRate == 2);
  CHECK(kMelFramesPerChunk == 50);
  CHECK(kPreLookahead == 3);
  CHECK(kHiftHop == 480);
  CHECK(kHiftSourceCache == 3840);
  CHECK(kHiftSampleRate / kHiftHop == 50);  // 50 mel frames / second

  // ---- weight-norm folding ----------------------------------------------
  {
    // 2 output rows x 3 inputs.
    const float g[2] = {2.0f, 0.5f};
    const float v[6] = {1.0f, 0.0f, 0.0f, 0.0f, 3.0f, 4.0f};
    float w[6] = {0};
    fold_weight_norm_f32(g, v, 2, 3, w);
    // row0: norm=1 -> 2*[1,0,0]
    CHECK(approx(w[0], 2.0f));
    CHECK(approx(w[1], 0.0f));
    CHECK(approx(w[2], 0.0f));
    // row1: norm=5 -> 0.5*[0,0.6,0.8] = [0,0.3,0.4]
    CHECK(approx(w[3], 0.0f));
    CHECK(approx(w[4], 0.3f));
    CHECK(approx(w[5], 0.4f));
  }
  {
    // Random-ish row: folded norm equals g (magnitude), direction preserved.
    const int O = 7, I = 16;
    std::vector<float> g(O), v(O * I), w(O * I);
    for (int o = 0; o < O; ++o) {
      g[o] = 0.3f + 0.1f * o;
      for (int i = 0; i < I; ++i) v[o * I + i] = std::sin((o + 1) * (i + 2));
    }
    fold_weight_norm_f32(g.data(), v.data(), O, I, w.data());
    for (int o = 0; o < O; ++o) {
      double n2 = 0;
      for (int i = 0; i < I; ++i) n2 += (double)w[o * I + i] * w[o * I + i];
      CHECK(approx((float)std::sqrt(n2), g[o], 1e-4f));
      // direction: w proportional to v
      double dot = 0, nv = 0, nw = 0;
      for (int i = 0; i < I; ++i) {
        dot += (double)w[o * I + i] * v[o * I + i];
        nv += (double)v[o * I + i] * v[o * I + i];
        nw += (double)w[o * I + i] * w[o * I + i];
      }
      CHECK(approx((float)(dot / std::sqrt(nv * nw)), 1.0f, 1e-4f));
    }
  }

  // ---- RMSNorm -----------------------------------------------------------
  {
    const int n = 4;
    float x[n] = {1, 2, 3, 4};
    float w[n] = {1, 1, 1, 1};
    float y[n];
    rms_norm_f32(x, w, n, 1e-6f, y);
    float rms = std::sqrt((1 + 4 + 9 + 16) / 4.0f);  // sqrt(7.5)
    for (int i = 0; i < n; ++i) CHECK(approx(y[i], x[i] / rms, 1e-4f));
  }

  // ---- prompt assembly order --------------------------------------------
  {
    std::vector<int> text = {10, 20, 30};
    auto p = build_tts_prompt(text);
    CHECK(p.size() == 5);
    CHECK(p[0] == 10 && p[1] == 20 && p[2] == 30);
    CHECK(p[3] == kTextEosTextId);
    CHECK(p[4] == kAudioBosTextId);
  }

  // ---- flow window planning (matches the MiniCPM caller geometry) -------
  {
    // 94 codes (the upstream example list length): 3 full 25 groups + 19 tail.
    std::vector<int> codes(94, 7);
    auto wins = plan_flow_windows(codes);
    CHECK(wins.size() == 4);
    CHECK(wins[0].kind == 0 && wins[0].tokens.size() == 28);
    CHECK(wins[0].tokens[0] == kSilenceToken &&
          wins[0].tokens[1] == kSilenceToken &&
          wins[0].tokens[2] == kSilenceToken);
    // first window = 3 silence + first 25 codes
    for (int i = 3; i < 28; ++i) CHECK(wins[0].tokens[i] == 7);
    CHECK(!wins[0].last);
    CHECK(wins[1].tokens.size() == 28);
    CHECK(wins[2].tokens.size() == 28);
    CHECK(!wins[2].last);
    CHECK(wins[3].kind == 1 && wins[3].last);
    CHECK(wins[3].tokens.size() == 22);  // 3 carry + 19 tail
    // carry: window1 head are the last 3 codes of window0 (all 7 here)
    CHECK(wins[1].tokens[0] == 7);
  }
  {
    // 100 codes (exact multiple of 25): four regular windows, last marked,
    // plus a 3-token terminal flush.
    std::vector<int> codes(100, 3);
    auto wins = plan_flow_windows(codes);
    CHECK(wins.size() == 5);
    CHECK(wins[3].last == true);
    CHECK(wins[4].kind == 1 && wins[4].tokens.size() == 3);
  }
  {
    // Short utterance (< 25): single flush carrying the 3 silence prefix.
    std::vector<int> codes(5, 11);
    auto wins = plan_flow_windows(codes);
    CHECK(wins.size() == 1);
    CHECK(wins[0].last && wins[0].tokens.size() == 8);
    CHECK(wins[0].tokens[0] == kSilenceToken);
    CHECK(wins[0].tokens[3] == 11);
  }
  {
    // Empty code stream still yields the 3-silence flush? The caller only
    // flushes when buffer non-empty; planner returns one 3-token window.
    std::vector<int> codes;
    auto wins = plan_flow_windows(codes);
    CHECK(wins.size() == 1);
    CHECK(wins[0].tokens.size() == 3);
  }

  // ---- HiFT host helpers -------------------------------------------------
  {
    // Periodic Hann window length 2*3840; ends near 0.08, middle ~1.
    auto w = hamming_window_f32(2 * kHiftSourceCache);
    CHECK(w.size() == 2 * kHiftSourceCache);
    CHECK(approx(w[0], 0.08f, 1e-3f));
    CHECK(approx(w[kHiftSourceCache], 1.0f, 1e-3f));
  }
  {
    // Crossfade reproduces fade_in_out exactly: first ov samples are
    // new*win[:ov] + prev*win[ov:], the rest of `cur` is untouched.
    const int ov = kHiftSourceCache;
    std::vector<float> a(ov * 2), prev(ov);
    for (int i = 0; i < ov * 2; ++i) a[i] = 0.5f + 0.01f * (i % 7);
    for (int i = 0; i < ov; ++i) prev[i] = -0.3f + 0.02f * (i % 5);
    auto win = hamming_window_f32(2 * ov);
    auto out = crossfade_overlap(a, prev, win);
    CHECK(out.size() == a.size());
    for (int i = 0; i < ov; ++i) {
      float expect = a[i] * win[i] + prev[i] * win[ov + i];
      CHECK(approx(out[i], expect, 1e-5f));
    }
    for (int i = ov; i < 2 * ov; ++i) CHECK(approx(out[i], a[i], 1e-6f));
  }
  {
    // ISTFT/hop geometry sanity: one 80-bin mel frame -> 480 samples.
    CHECK(mel_frames_to_samples(1) == kHiftHop);
    CHECK(mel_frames_to_samples(50) == 24000);
  }

  std::printf("minicpmo host tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
