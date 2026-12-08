// SPDX-License-Identifier: Apache-2.0
// Packed 3-modality sequence layout, geometry alignment, 3D patchify/unpatchify,
// and 3-axis Video VAE rotary table for MiniMax-H3 Video+Audio (T2VA).
#pragma once

#include "h3/embeddings.hpp"

#include <utility>
#include <vector>

namespace umminfer::h3_video {

// Checkpoint modality tags (index the transformer AdaLN table).
constexpr int kVideoTag = 0;
constexpr int kTextTag = 1;
constexpr int kAudioTag = 2;

// Video VAE & DiT geometry constants.
constexpr int kVideoLatentChannels = 24;
constexpr int kAudioLatentChannels = 32;
constexpr int kAudioChannels = 2;          // Stereo (channel-major)
constexpr int kAudioSamplingRate = 32000;
constexpr int kAudioHopLength = 800;       // 40 audio latents / sec
constexpr int kAudioLatentsPerSec = 40;
constexpr int kVideoFps = 24;

constexpr int kVaeSpatialCompression = 16;
constexpr int kVaeTemporalCompression = 4;
constexpr int kVaeClipLength = 17;
constexpr int kVaeTokenDrop = 3;
constexpr int kVaeTokensChunkSize = 5;     // ceil(17 / 4)
constexpr int kVaeFramePrePadding = 3;     // (-17) % 4
constexpr int kVaeTokenOverlap = 2;        // (-3) % 5
constexpr int kVaeFrameOverlap = 5;        // 2 * 4 - 3

constexpr int kPatchT = 1;
constexpr int kPatchH = 2;
constexpr int kPatchW = 2;
constexpr int kVideoPatchDim = kVideoLatentChannels * kPatchT * kPatchH * kPatchW;  // 96
constexpr int kCanvasMultiple = kVaeSpatialCompression * kPatchW;                   // 32

// Snap num_frames up to the next 17 * n + 5 supported by the 3D Video VAE.
int align_num_frames(int num_frames);

// Number of video latent frames for an aligned 17 * n + 5 pixel frame count: 5 * n + 2.
int video_latent_num_frames(int aligned_num_frames);

// Number of audio latents per stereo channel covering num_frames at 24 fps.
int audio_latent_num_frames(int num_frames);

// Resolve a display aspect ratio onto MiniMax-H3's default canvas (short_edge=768,
// max_pixels=768*1344, multiple=32).
std::pair<int, int> resolve_canvas_size(double aspect_w, double aspect_h,
                                        int short_edge = 768,
                                        int max_pixels = 768 * 1344);

// Packed T2VA sequence: [text(Nt) | audio(Na) | video(Nv)].
struct VideoPackedLayout {
  int num_text = 0;
  int num_audio_latents = 0;   // per stereo channel
  int num_audio_rows = 0;      // num_audio_latents * 2
  int num_latent_frames = 0;
  int latent_h = 0;
  int latent_w = 0;
  int grid_h = 0;
  int grid_w = 0;
  int rows_per_frame = 0;
  int num_video_rows = 0;
  int seq_len = 0;

  std::vector<double> position_ids;  // [seq_len * 3], (t, h, w) in float64
  std::vector<int> token_tags;       // [seq_len], 0=video, 1=text, 2=audio
  std::vector<int> text_indices;     // [num_text]
  std::vector<int> audio_indices;    // [num_audio_rows]
  std::vector<int> video_indices;    // [num_video_rows]
};

VideoPackedLayout build_t2va_layout(int num_text_tokens, int height, int width,
                                    int num_frames);

// Build 3-axis Video VAE ViT decoder RoPE table for a tile of shape (nt, lh, lw)
// plus (num_registers + 1) suffix tokens at (0, 0, 0).
// Returns cos and sin each of shape [S, 48] (rotary_dim = 48 = 0.75 * 64).
h3::RotaryTable build_video_vae_rotary_3d(int nt, int lh, int lw,
                                          int num_registers = 4,
                                          float theta = 100.0f);

// Host 3D video latent patchify/unpatchify:
//   cthw: [C, T, H, W] <-> rows: [T * (H/2) * (W/2), C * 4]
std::vector<float> patchify_video_latents_host(const std::vector<float>& cthw,
                                               int channels, int t, int h,
                                               int w);
std::vector<float> unpatchify_video_rows_host(const std::vector<float>& rows,
                                              int channels, int t, int h,
                                              int w);

}  // namespace umminfer::h3_video
