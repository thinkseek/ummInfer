// SPDX-License-Identifier: Apache-2.0
#include "embeddings.hpp"

#include <cmath>
#include <stdexcept>

namespace umminfer::h3 {

std::vector<float> sinusoidal_time_embed(const std::vector<float>& timesteps,
                                         int num_channels) {
  if (num_channels % 2)
    throw std::invalid_argument("time embedding dim must be even");
  const int half = num_channels / 2;
  std::vector<float> out(timesteps.size() * num_channels);

  // exponent = -log(10000) * arange(half) / (half - downscale_freq_shift)
  // with downscale_freq_shift = 0, so the divisor is half itself.
  const float log_max = std::log(10000.0f);
  std::vector<float> inv(half);
  for (int i = 0; i < half; ++i) {
    const float exponent = -log_max * static_cast<float>(i) /
                           static_cast<float>(half);
    inv[i] = std::exp(exponent);
  }

  for (size_t n = 0; n < timesteps.size(); ++n) {
    const float t = timesteps[n];
    float* row = out.data() + n * num_channels;
    // flip_sin_to_cos: [sin(half), cos(half)] then flipped to [cos, sin].
    for (int i = 0; i < half; ++i) row[i] = std::sin(t * inv[i]);
    for (int i = 0; i < half; ++i) row[half + i] = std::cos(t * inv[i]);
    for (int i = 0; i < half; ++i) {
      const float s = row[i];
      row[i] = row[half + i];  // cos moves to the front
      row[half + i] = s;
    }
  }
  return out;
}

RotaryTable build_dit_rotary(const std::vector<float>& positions, int seq_len,
                             int rope_freq_dim, float theta) {
  const int per_head = 2 * 3 * rope_freq_dim;  // 96 of 128 head channels
  RotaryTable rt;
  rt.cos.resize(static_cast<size_t>(seq_len) * per_head);
  rt.sin.resize(static_cast<size_t>(seq_len) * per_head);

  std::vector<float> inv_freq(rope_freq_dim);
  for (int i = 0; i < rope_freq_dim; ++i) {
    const float exponent =
        static_cast<float>(2 * i) / static_cast<float>(2 * rope_freq_dim);
    inv_freq[i] = 1.0f / std::pow(theta, exponent);
  }

  std::vector<float> freqs(3 * rope_freq_dim);
  for (int s = 0; s < seq_len; ++s) {
    const float* pos = positions.data() + static_cast<size_t>(s) * 3;
    for (int axis = 0; axis < 3; ++axis)
      for (int f = 0; f < rope_freq_dim; ++f)
        freqs[axis * rope_freq_dim + f] = pos[axis] * inv_freq[f];
    // cat(freqs, freqs): 3*f block duplicated so rotate_half covers 2*3*f.
    float* cos = rt.cos.data() + static_cast<size_t>(s) * per_head;
    float* sin = rt.sin.data() + static_cast<size_t>(s) * per_head;
    for (int dup = 0; dup < 2; ++dup)
      for (int k = 0; k < 3 * rope_freq_dim; ++k) {
        const float angle = freqs[k];
        cos[dup * 3 * rope_freq_dim + k] = std::cos(angle);
        sin[dup * 3 * rope_freq_dim + k] = std::sin(angle);
      }
  }
  return rt;
}

RotaryTable build_text_rotary(int seq_len, int head_dim, float theta) {
  RotaryTable rt;
  rt.cos.resize(static_cast<size_t>(seq_len) * head_dim);
  rt.sin.resize(static_cast<size_t>(seq_len) * head_dim);
  const int half = head_dim / 2;
  std::vector<float> inv_freq(half);
  for (int i = 0; i < half; ++i) {
    const float exponent = static_cast<float>(2 * i) /
                           static_cast<float>(head_dim);
    inv_freq[i] = 1.0f / std::pow(theta, exponent);
  }
  for (int s = 0; s < seq_len; ++s) {
    float* cos = rt.cos.data() + static_cast<size_t>(s) * head_dim;
    float* sin = rt.sin.data() + static_cast<size_t>(s) * head_dim;
    for (int dup = 0; dup < 2; ++dup)
      for (int i = 0; i < half; ++i) {
        const float angle = static_cast<float>(s) * inv_freq[i];
        cos[dup * half + i] = std::cos(angle);
        sin[dup * half + i] = std::sin(angle);
      }
  }
  return rt;
}

RotaryTable build_vae_rotary(const std::vector<float>& positions, int seq_len) {
  const int freq_per_axis = 8;
  const int rotary_dim = 32;
  RotaryTable rt;
  rt.cos.resize(static_cast<size_t>(seq_len) * rotary_dim);
  rt.sin.resize(static_cast<size_t>(seq_len) * rotary_dim);
  std::vector<float> inv_freq(freq_per_axis);
  // arange(0, 1, 2*num_axes/dim) with dim=32, num_axes=2 -> step 1/8.
  for (int i = 0; i < freq_per_axis; ++i)
    inv_freq[i] = 1.0f / std::pow(100.0f, static_cast<float>(i) / 8.0f);
  constexpr float two_pi = 6.283185307179586f;
  for (int s = 0; s < seq_len; ++s) {
    float angles[16];
    for (int axis = 0; axis < 2; ++axis) {
      const float p = positions[static_cast<size_t>(s) * 2 + axis];
      for (int f = 0; f < freq_per_axis; ++f)
        angles[axis * freq_per_axis + f] = two_pi * p * inv_freq[f];
    }
    float* cos = rt.cos.data() + static_cast<size_t>(s) * rotary_dim;
    float* sin = rt.sin.data() + static_cast<size_t>(s) * rotary_dim;
    for (int dup = 0; dup < 2; ++dup)
      for (int k = 0; k < 16; ++k) {
        cos[dup * 16 + k] = std::cos(angles[k]);
        sin[dup * 16 + k] = std::sin(angles[k]);
      }
  }
  return rt;
}

}  // namespace umminfer::h3
