// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA host CTest for native/audio_front (FFT512 round-trip, Kaldi 80-dim
// Fbank invariants, SafetensorsF32 fail-closed parsing, and GTCRN pass-through).
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtcrn_denoiser.hpp"
#include "kaldi_fbank.hpp"
#include "safetensors_f32.hpp"

using namespace umminfer::audio_front;

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void test_fft512_roundtrip() {
  std::array<float, 512> re{}, im{}, orig{};
  for (int i = 0; i < 512; ++i) {
    orig[i] = std::sin(0.13f * i) + 0.5f * std::cos(0.41f * i);
    re[i] = orig[i];
  }
  fft512(re.data(), im.data(), false);
  fft512(re.data(), im.data(), true);
  float max_err = 0.0f;
  for (int i = 0; i < 512; ++i) {
    max_err = std::max(max_err, std::abs(re[i] - orig[i]));
    max_err = std::max(max_err, std::abs(im[i]));
  }
  check(max_err < 1e-5f, "fft512 round-trip error exceeded 1e-5");
}

void test_kaldi_fbank80() {
  KaldiFbank80 fb;
  std::vector<float> sig(16000);
  for (size_t i = 0; i < sig.size(); ++i) {
    sig[i] = 0.3f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
  }
  std::vector<float> feats;
  const int T = fb.compute(sig.data(), sig.size(), feats, true);
  // (16000 - 400) / 160 + 1 = 98 frames.
  check(T == 98, "KaldiFbank80 frame count mismatch for 1.0s");
  check(feats.size() == 98u * 80u, "KaldiFbank80 output size mismatch");

  // Verify CMN mean is ~0 for every mel bin.
  for (int m = 0; m < 80; ++m) {
    double s = 0.0;
    for (int t = 0; t < T; ++t) {
      const float v = feats[static_cast<size_t>(t) * 80 + m];
      check(std::isfinite(v), "KaldiFbank80 produced non-finite value");
      s += v;
    }
    check(std::abs(s / T) < 1e-4, "KaldiFbank80 CMN mean not zero");
  }

  // Short input (< 400 samples) returns 0 frames cleanly.
  std::vector<float> short_sig(200, 0.0f);
  check(fb.compute(short_sig.data(), short_sig.size(), feats, true) == 0,
        "KaldiFbank80 did not return 0 for short input");
}

void test_safetensors_fail_closed() {
  SafetensorsF32 st;
  bool threw = false;
  try {
    st.load("/nonexistent/path/audio_front_missing.safetensors");
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "SafetensorsF32 failed to throw on missing file");

  // Write a valid tiny safetensors file and load it back.
  const std::string path = "/tmp/test_audio_front_st.safetensors";
  {
    const std::string hdr =
        R"({"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
    const uint64_t hlen = hdr.size();
    const float vals[6] = {1.5f, -2.0f, 3.25f, 0.0f, 4.0f, -0.5f};
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
  }
  st.load(path);
  std::remove(path.c_str());
  check(st.size() == 1 && st.has("w"), "SafetensorsF32 did not load tensor w");
  const auto& t = st.at("w");
  check(t.shape.size() == 2 && t.shape[0] == 2 && t.shape[1] == 3,
        "SafetensorsF32 shape mismatch");
  check(std::abs(t.data[0] - 1.5f) < 1e-6f &&
            std::abs(t.data[5] - (-0.5f)) < 1e-6f,
        "SafetensorsF32 data mismatch");
}

void test_gtcrn_unloaded_passthrough() {
  GtcrnDenoiser d;
  check(!d.loaded(), "fresh GtcrnDenoiser should report !loaded()");
  std::vector<float> in(512, 0.25f), out(512, 0.0f);
  d.process_stream(in.data(), out.data(), in.size());
  for (float v : out) check(v == 0.25f, "unloaded GTCRN passthrough mismatch");
}

}  // namespace

int main() {
  test_fft512_roundtrip();
  test_kaldi_fbank80();
  test_safetensors_fail_closed();
  test_gtcrn_unloaded_passthrough();
  std::cout << "AUDIO_FRONT_HOST_TEST PASS checks=" << g_checks << "\n";
  return 0;
}
