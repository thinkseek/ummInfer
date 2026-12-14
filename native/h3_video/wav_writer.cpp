// SPDX-License-Identifier: Apache-2.0
#include "wav_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace umminfer::h3_video {
namespace {

// Byte-exact replacement for std::lrint on the default round-to-nearest-even
// FP environment. std::lrint lowers to a call to lrintf@PLT in scalar loops,
// which blocks auto-vectorization; SSE2 cvtss2si is the x86-64 baseline and
// matches lrint for the in-range values produced by the RGB converter.
inline int fast_lrint_f32(float v) {
#if defined(__SSE2__)
  return _mm_cvtss_si32(_mm_set_ss(v));
#else
  return static_cast<int>(std::lrint(v));
#endif
}

void put_u16_le(std::string& s, uint16_t v) {
  s.push_back(static_cast<char>(v & 0xff));
  s.push_back(static_cast<char>((v >> 8) & 0xff));
}

void put_u32_le(std::string& s, uint32_t v) {
  s.push_back(static_cast<char>(v & 0xff));
  s.push_back(static_cast<char>((v >> 8) & 0xff));
  s.push_back(static_cast<char>((v >> 16) & 0xff));
  s.push_back(static_cast<char>((v >> 24) & 0xff));
}

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

}  // namespace

std::string encode_wav_pcm16(const float* planar_audio, int num_channels,
                             int num_samples, int sample_rate) {
  if (num_channels < 1 || num_samples < 0 || sample_rate <= 0) {
    throw std::invalid_argument("invalid WAV parameters");
  }
  const uint32_t bytes_per_sample = 2;
  const uint32_t data_bytes = static_cast<uint32_t>(num_samples) *
                              static_cast<uint32_t>(num_channels) *
                              bytes_per_sample;
  std::string out;
  out.reserve(44 + data_bytes);

  out.append("RIFF", 4);
  put_u32_le(out, 36 + data_bytes);
  out.append("WAVE", 4);

  out.append("fmt ", 4);
  put_u32_le(out, 16);
  put_u16_le(out, 1);  // PCM
  put_u16_le(out, static_cast<uint16_t>(num_channels));
  put_u32_le(out, static_cast<uint32_t>(sample_rate));
  put_u32_le(out, static_cast<uint32_t>(sample_rate) * num_channels *
                      bytes_per_sample);
  put_u16_le(out, static_cast<uint16_t>(num_channels * bytes_per_sample));
  put_u16_le(out, 16);

  out.append("data", 4);
  put_u32_le(out, data_bytes);

  for (int i = 0; i < num_samples; ++i) {
    for (int ch = 0; ch < num_channels; ++ch) {
      const float v = std::clamp(
          planar_audio[static_cast<size_t>(ch) * num_samples + i], -1.0f, 1.0f);
      const int32_t q = static_cast<int32_t>(std::lrint(v * 32767.0f));
      const int16_t s16 = static_cast<int16_t>(std::clamp(q, -32768, 32767));
      put_u16_le(out, static_cast<uint16_t>(s16));
    }
  }
  return out;
}

void write_wav_file(const std::string& path, const float* planar_audio,
                    int num_channels, int num_samples, int sample_rate) {
  const std::string wav =
      encode_wav_pcm16(planar_audio, num_channels, num_samples, sample_rate);
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("failed to open WAV output: " + path);
  }
  f.write(wav.data(), static_cast<std::streamsize>(wav.size()));
  if (!f) {
    throw std::runtime_error("failed to write WAV output: " + path);
  }
}

std::vector<uint8_t> video_imagenet_to_rgb24(const float* cthw, int frames,
                                             int height, int width) {
  static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
  static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
  const size_t hw = static_cast<size_t>(height) * width;
  const size_t thw = static_cast<size_t>(frames) * hw;
  std::vector<uint8_t> out(thw * 3);
  for (int t = 0; t < frames; ++t) {
    for (size_t p = 0; p < hw; ++p) {
      const size_t dst = (static_cast<size_t>(t) * hw + p) * 3;
      for (int c = 0; c < 3; ++c) {
        const float val = cthw[static_cast<size_t>(c) * thw +
                               static_cast<size_t>(t) * hw + p] *
                              kStd[c] +
                          kMean[c];
        const float clamped = std::clamp(val, 0.0f, 1.0f);
        out[dst + c] = static_cast<uint8_t>(fast_lrint_f32(clamped * 255.0f));
      }
    }
  }
  return out;
}

void mux_rgb24_and_wav_to_mp4(const uint8_t* rgb24, int frames, int height,
                              int width, int fps, const std::string& wav_path,
                              const std::string& out_mp4_path) {
  const std::string cmd =
      "ffmpeg -y -loglevel error"
      " -f rawvideo -pix_fmt rgb24 -s " +
      std::to_string(width) + "x" + std::to_string(height) + " -r " +
      std::to_string(fps) + " -i pipe:0" + " -i " + shell_quote(wav_path) +
      " -c:v libx264 -pix_fmt yuv420p -crf 18 -preset veryfast"
      " -c:a aac -b:a 192k -shortest " +
      shell_quote(out_mp4_path);

  FILE* pipe = popen(cmd.c_str(), "w");
  if (!pipe) {
    throw std::runtime_error("failed to launch ffmpeg for MP4 muxing");
  }
  const size_t total_bytes =
      static_cast<size_t>(frames) * height * width * 3;
  const size_t written = std::fwrite(rgb24, 1, total_bytes, pipe);
  const int rc = pclose(pipe);
  if (written != total_bytes || rc != 0) {
    throw std::runtime_error("ffmpeg MP4 mux failed (rc=" +
                             std::to_string(rc) + ")");
  }
}

}  // namespace umminfer::h3_video
