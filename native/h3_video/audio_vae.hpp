// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA FP32 AutoencoderKLMiniMaxH3Audio (BigVGAN) decoder:
//   - dec_in_proj (Conv1d 32 -> 2048, k=1)
//   - conv_pre (weight-norm Conv1d 2048 -> 1024, k=7, p=3)
//   - 7 upsampling stages (rates [5,5,2,2,2,2,2], kernels [9,9,4,4,4,4,4])
//   - 3 parallel AMPBlock1 residual blocks per stage (k={3,7,11}, d={1,3,5})
//     with anti-aliased Activation1d(SnakeBeta)
//   - activation_post + conv_post (8 -> 1, k=7, p=3) + clamp(-1, 1)
#pragma once

#include "h3/device.hpp"
#include "h3/weights.hpp"

#include <memory>
#include <vector>

namespace umminfer::h3_video {

using h3::DeviceBuf;
using h3::H3Runtime;
using h3::WeightStore;

constexpr int kAudioVaeLatentCh = 32;
constexpr int kAudioVaeLatentDim = 2048;
constexpr int kAudioVaeDecDim = 1024;
constexpr int kAudioVaeNumUps = 7;
constexpr int kAudioVaeNumKernels = 3;
constexpr int kAudioVaeNumDilations = 3;

struct AudioAct1dW {
  DeviceBuf alpha;       // [C] F32
  DeviceBuf beta;        // [C] F32
  DeviceBuf up_filter;   // [12] F32
  DeviceBuf down_filter; // [12] F32
};

struct AudioConv1dW {
  DeviceBuf weight;  // Pre-materialized from weight_g/weight_v (F32)
  DeviceBuf bias;    // [C_out] F32 (may be empty for conv_post)
  int c_in = 0;
  int c_out = 0;
  int kernel = 0;
  int stride = 1;
  int pad = 0;
  int dilation = 1;
};

struct AudioAmpBlockW {
  AudioConv1dW convs1[kAudioVaeNumDilations];
  AudioConv1dW convs2[kAudioVaeNumDilations];
  AudioAct1dW acts[2 * kAudioVaeNumDilations];
};

struct H3AudioVae {
  AudioConv1dW dec_in_proj;
  AudioConv1dW conv_pre;
  AudioConv1dW ups[kAudioVaeNumUps];
  std::vector<AudioAmpBlockW> resblocks;  // 7 * 3 = 21 blocks
  AudioAct1dW act_post;
  AudioConv1dW conv_post;
};

std::unique_ptr<H3AudioVae> load_audio_vae(H3Runtime& rt, WeightStore& ws);

// Decodes de-normalized audio latents of shape [batch, 32, num_latents] (F32
// on host; batch=2 for stereo) into waveform [batch, num_latents * 800] clamped
// to [-1, 1] on host.
std::vector<float> audio_vae_decode(H3Runtime& rt, const H3AudioVae& m,
                                    const float* latents_host, int batch,
                                    int num_latents);

}  // namespace umminfer::h3_video
