// SPDX-License-Identifier: Apache-2.0
// Host-side embedding math shared by the CUDA engine: the 256-dim sinusoidal
// timestep embedding and the DiT 3-axis rotary table. Both are float32 and are
// unit-tested on host, so they carry no CUDA dependency.
#pragma once

#include <vector>

namespace umminfer::h3 {

// diffusers Timesteps(num_channels=256, flip_sin_to_cos=true,
// downscale_freq_shift=0, max_period=10000). Timesteps are consumed in [0,1].
// Output is one 256-float row per input timestep, row-major.
std::vector<float> sinusoidal_time_embed(const std::vector<float>& timesteps,
                                         int num_channels = 256);

// DiT rotary table for one packed sequence.
//   inv_freq = 1 / theta^(arange(0, 2*f, 2) / (2*f)), f = rope_freq_dim
//   freqs    = cat over axes (t, h, w) of position * inv_freq, then duplicated
// Returns cos and sin, each (seq_len, 2 * 3 * rope_freq_dim), matching
// MiniMaxH3ImageRotaryPosEmbed. positions is the (seq_len, 3) float table from
// PackedLayout cast to float.
struct RotaryTable {
  std::vector<float> cos;
  std::vector<float> sin;
};
RotaryTable build_dit_rotary(const std::vector<float>& positions, int seq_len,
                             int rope_freq_dim = 16,
                             float theta = 10000.0f);

// Qwen3-VL text rotary for a pure-text presentation. All three mRoPE axes
// carry the same 1-D positions, so it reduces to standard RoPE over the full
// head_dim. Returns cos/sin each (seq_len, head_dim), theta 5e6.
RotaryTable build_text_rotary(int seq_len, int head_dim = 128,
                              float theta = 5000000.0f);

// ViT-VAE decoder rotary. positions is (seq_len, 2) half-pixel coordinates in
// [-1,1); 8 frequencies per axis at theta 100, angles scaled by 2*pi, the two
// axes concatenated then duplicated to 32 rotary dims.
RotaryTable build_vae_rotary(const std::vector<float>& positions, int seq_len);

}  // namespace umminfer::h3
