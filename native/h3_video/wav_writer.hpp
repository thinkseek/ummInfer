// SPDX-License-Identifier: Apache-2.0
// Pure C++ PCM16 stereo WAV encoder + MP4 video+audio muxer via ffmpeg.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace umminfer::h3_video {

// Encodes channel-major stereo (or mono) float samples in [-1, 1] of shape
// [num_channels, num_samples] into a standard RIFF/WAVE PCM16 byte buffer.
std::string encode_wav_pcm16(const float* planar_audio, int num_channels,
                             int num_samples, int sample_rate);

void write_wav_file(const std::string& path, const float* planar_audio,
                    int num_channels, int num_samples, int sample_rate);

// Converts ImageNet-normalized video [3, T, H, W] (float32) to packed RGB24
// frames [T, H, W, 3] (uint8).
std::vector<uint8_t> video_imagenet_to_rgb24(const float* cthw, int frames,
                                             int height, int width);

// Muxes RGB24 video frames [T, H, W, 3] and stereo WAV file into an H.264/AAC
// MP4 container using ffmpeg (no Python involved).
void mux_rgb24_and_wav_to_mp4(const uint8_t* rgb24, int frames, int height,
                              int width, int fps, const std::string& wav_path,
                              const std::string& out_mp4_path);

}  // namespace umminfer::h3_video
