// SPDX-License-Identifier: Apache-2.0
#include "layout.hpp"

#include <cmath>
#include <stdexcept>

namespace umminfer::h3 {
namespace {

constexpr double kRopeSpatialScale = 32.0;

// np.linspace(start, stop, num, endpoint=False) in float64:
//   start + arange(num) * (stop - start) / num
// torch.linspace differs, so the division is written explicitly.
std::vector<double> spatial_grid(int dim, int patch, double sqrt_area) {
  const int num = dim / patch;
  const double ratio = static_cast<double>(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  const double step = ratio / static_cast<double>(num);
  std::vector<double> grid(num);
  for (int i = 0; i < num; ++i) grid[i] = (left + i * step) * kRopeSpatialScale;
  return grid;
}

}  // namespace

int round_canvas_side(int side, int min_generation_area, int height, int width) {
  const double scale =
      std::fmax(1.0, std::sqrt(static_cast<double>(min_generation_area) /
                               (static_cast<double>(height) * width)));
  // Python round() is banker's rounding; nearbyint honors the current
  // round-to-nearest-even default mode.
  const int rounded = static_cast<int>(
      std::nearbyint(side * scale / kCanvasMultiple) * kCanvasMultiple);
  return std::max(kCanvasMultiple, rounded);
}

PackedLayout build_text2image_layout(int num_text_tokens, int canvas_h,
                                     int canvas_w) {
  if (canvas_h % kCanvasMultiple || canvas_w % kCanvasMultiple)
    throw std::invalid_argument("canvas sides must be multiples of 32");

  PackedLayout L;
  L.num_text = num_text_tokens;
  L.latent_h = canvas_h / kVaeCompression;
  L.latent_w = canvas_w / kVaeCompression;
  L.grid_h = L.latent_h / kPatchH;
  L.grid_w = L.latent_w / kPatchW;
  L.num_image_rows = L.grid_h * L.grid_w;
  L.seq_len = num_text_tokens + L.num_image_rows;

  L.position_ids.assign(static_cast<size_t>(L.seq_len) * 3, 0.0);
  L.token_tags.assign(L.seq_len, 0);
  L.text_indices.resize(num_text_tokens);
  L.image_indices.resize(L.num_image_rows);
  for (int i = 0; i < num_text_tokens; ++i) {
    L.text_indices[i] = i;
    L.position_ids[static_cast<size_t>(i) * 3] = static_cast<double>(i);
    L.token_tags[i] = kTextTag;
  }
  // One generated frame: every image row shares rotary time = num_text.
  const double rotary_time = static_cast<double>(num_text_tokens);
  const double sqrt_area =
      std::sqrt(static_cast<double>(L.latent_h) * L.latent_w);
  const std::vector<double> h_grid =
      spatial_grid(L.latent_h, kPatchH, sqrt_area);
  const std::vector<double> w_grid =
      spatial_grid(L.latent_w, kPatchW, sqrt_area);
  for (int r = 0; r < L.num_image_rows; ++r) {
    const int i = r / L.grid_w;
    const int j = r % L.grid_w;
    const int seq = num_text_tokens + r;
    L.image_indices[r] = seq;
    L.token_tags[seq] = kImageTag;
    double* pos = L.position_ids.data() + static_cast<size_t>(seq) * 3;
    pos[0] = rotary_time;
    pos[1] = h_grid[i];
    pos[2] = w_grid[j];
  }
  return L;
}

std::vector<RowTimestepPlan> build_row_timestep_plan(
    const std::vector<float>& timesteps, int seq_len) {
  std::vector<RowTimestepPlan> plan;
  plan.reserve(timesteps.size());
  for (float t : timesteps) {
    RowTimestepPlan p;
    p.unique_timesteps = {t};
    p.timestep_indices.assign(seq_len, 0);
    plan.push_back(std::move(p));
  }
  return plan;
}

std::vector<float> patchify_latents(const std::vector<float>& chw, int channels,
                                    int h, int w) {
  if (h % kPatchH || w % kPatchW)
    throw std::invalid_argument("latent not divisible by patch");
  const int gh = h / kPatchH, gw = w / kPatchW;
  std::vector<float> rows(static_cast<size_t>(gh) * gw * channels * kPatchH *
                          kPatchW);
  // row (i,j), channel c, patch offset (pi,pj) -> index in (C,H,W)
  for (int i = 0; i < gh; ++i)
    for (int j = 0; j < gw; ++j)
      for (int c = 0; c < channels; ++c)
        for (int pi = 0; pi < kPatchH; ++pi)
          for (int pj = 0; pj < kPatchW; ++pj) {
            const size_t row_idx =
                (static_cast<size_t>(i) * gw + j) * channels * kPatchH *
                    kPatchW +
                (static_cast<size_t>(c) * kPatchH + pi) * kPatchW + pj;
            const size_t chw_idx =
                (static_cast<size_t>(c) * h + i * kPatchH + pi) * w +
                j * kPatchW + pj;
            rows[row_idx] = chw[chw_idx];
          }
  return rows;
}

std::vector<float> unpatchify_rows(const std::vector<float>& rows, int channels,
                                   int h, int w) {
  const int gh = h / kPatchH, gw = w / kPatchW;
  std::vector<float> chw(static_cast<size_t>(channels) * h * w);
  for (int i = 0; i < gh; ++i)
    for (int j = 0; j < gw; ++j)
      for (int c = 0; c < channels; ++c)
        for (int pi = 0; pi < kPatchH; ++pi)
          for (int pj = 0; pj < kPatchW; ++pj) {
            const size_t row_idx =
                (static_cast<size_t>(i) * gw + j) * channels * kPatchH *
                    kPatchW +
                (static_cast<size_t>(c) * kPatchH + pi) * kPatchW + pj;
            const size_t chw_idx =
                (static_cast<size_t>(c) * h + i * kPatchH + pi) * w +
                j * kPatchW + pj;
            chw[chw_idx] = rows[row_idx];
          }
  return chw;
}

}  // namespace umminfer::h3
