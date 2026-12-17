// SPDX-License-Identifier: Apache-2.0
// Host unit tests for FireRedASR2-LLM Kaldi 80-dim log-Mel Fbank + CMVN frontend.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "firered_asr2/kaldi_fbank.hpp"

using umminfer::firered_asr2::KaldiFbankFrontend;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": "    \
                << #cond << "\n";                                       \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

int main() {
  KaldiFbankFrontend fe;

  // 1. Short audio (< 400 samples) yields 0 frames cleanly.
  {
    auto f = fe.compute(std::vector<float>(200, 0.0f));
    CHECK(f.num_frames == 0);
    CHECK(f.num_bins == 80);
    CHECK(f.data.empty());
  }

  // 2. Exact snip_edges=true frame count: 16000 samples (1.0s) -> 98 frames.
  {
    std::vector<float> sine(16000);
    for (int i = 0; i < 16000; ++i) {
      sine[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
    }
    auto f = fe.compute(sine);
    CHECK(f.num_frames == 98);
    CHECK(f.num_bins == 80);
    CHECK(f.data.size() == 98u * 80u);
    for (float v : f.data) CHECK(std::isfinite(v));
    // 440 Hz tone energy must peak in lower-mid mel bins (bins 10..25 > bins 60..79).
    float low_mid = 0.0f;
    float high = 0.0f;
    for (int b = 10; b <= 25; ++b) low_mid += f.data[40 * 80 + b];
    for (int b = 60; b <= 75; ++b) high += f.data[40 * 80 + b];
    CHECK(low_mid > high + 20.0f);
  }

  // 3. CMVN shift & scale verification.
  {
    std::vector<float> sine(1600);
    for (int i = 0; i < 1600; ++i) {
      sine[i] = 0.1f * std::sin(2.0f * 3.14159265f * 1000.0f * i / 16000.0f);
    }
    auto raw = fe.compute(sine);
    std::vector<float> mean(80, 5.0f);
    std::vector<float> istd(80, 0.5f);
    fe.set_cmvn(mean, istd);
    auto norm = fe.compute(sine);
    CHECK(norm.num_frames == raw.num_frames);
    for (size_t i = 0; i < raw.data.size(); ++i) {
      const float expect = (raw.data[i] - 5.0f) * 0.5f;
      CHECK(std::fabs(norm.data[i] - expect) < 1e-5f);
    }
  }

  std::cout << "firered_asr2_kaldi_fbank_test PASS\n";
  return 0;
}
