// SPDX-License-Identifier: Apache-2.0
// Packed-sequence layout for a text2image request. The H3 transformer reads
// one 1-D sequence [text rows | image rows] with per-row (t,h,w) rotary
// coordinates, modality tags and timestep indices. Host-only math so the
// float64 grid is bit-testable without CUDA.
#pragma once

#include <cstdint>
#include <vector>

namespace umminfer::h3 {

constexpr int kImageTag = 0;
constexpr int kTextTag = 1;
constexpr int kPatchH = 2;
constexpr int kPatchW = 2;
constexpr int kLatentChannels = 24;
constexpr int kPatchDim = kLatentChannels * kPatchH * kPatchW;  // 96
constexpr int kVaeCompression = 16;
constexpr int kCanvasMultiple = 32;

struct PackedLayout {
  int num_text = 0;
  int latent_h = 0;
  int latent_w = 0;
  int grid_h = 0;  // latent_h / 2
  int grid_w = 0;  // latent_w / 2
  int seq_len = 0;
  int num_image_rows = 0;

  // (seq_len, 3) rotary coordinates, row-major. Built in double to match the
  // reference numpy grid; cast to float at transfer time.
  std::vector<double> position_ids;
  std::vector<int> token_tags;        // seq_len
  std::vector<int> image_indices;     // num_image_rows
  std::vector<int> text_indices;      // num_text
};

// Canvas rule: both sides round to a multiple of 32. With
// min_generation_area == height*width (the CLI default) the scale is 1, so a
// 1024x1024 request stays 1024x1024.
int round_canvas_side(int side, int min_generation_area, int height, int width);

// Build the [text | generated image] layout of a text2image request.
PackedLayout build_text2image_layout(int num_text_tokens, int canvas_h,
                                     int canvas_w);

// One (distinct timestep value, per-row index into it) pair per denoise step.
// A text2image request has one uniform timestep per step, hence one distinct
// value and an all-zero index vector.
struct RowTimestepPlan {
  std::vector<float> unique_timesteps;
  std::vector<int> timestep_indices;
};
std::vector<RowTimestepPlan> build_row_timestep_plan(
    const std::vector<float>& timesteps, int seq_len);

// Patchify a (C, H, W) latent into (grid_h*grid_w, C*ph*pw) rows, frame-major
// then row-major: reshape (C, gh, ph, gw, pw) -> permute (gh, gw, C, ph, pw).
std::vector<float> patchify_latents(const std::vector<float>& chw, int channels,
                                    int h, int w);
// Inverse: image rows back to (C, H, W).
std::vector<float> unpatchify_rows(const std::vector<float>& rows, int channels,
                                   int h, int w);

}  // namespace umminfer::h3
