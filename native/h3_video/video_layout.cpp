// SPDX-License-Identifier: Apache-2.0
#include "video_layout.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace umminfer::h3_video {
namespace {

constexpr double kRopeFrameRescale = 5.0 / 3.0;
constexpr int kRopeFramesPerLatent[5] = {1, 4, 4, 4, 4};
constexpr double kRopeSpatialScale = 32.0;
constexpr double kTwoPi = 6.28318530717958647692;

// Exact match to numpy.linspace(left, left + ratio, dim // patch, endpoint=False) * 32.
std::vector<double> spatial_position_grid(int dim, int patch, double sqrt_area) {
  const int num = dim / patch;
  const double ratio = static_cast<double>(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  const double step = ratio / static_cast<double>(num);
  std::vector<double> grid(num);
  for (int i = 0; i < num; ++i) {
    grid[i] = (left + static_cast<double>(i) * step) * kRopeSpatialScale;
  }
  return grid;
}

std::vector<double> temporal_position_grid(int num_latent_frames, double origin) {
  std::vector<double> out(num_latent_frames, origin);
  double acc = 0.0;
  for (int i = 1; i < num_latent_frames; ++i) {
    acc += kRopeFrameRescale *
           static_cast<double>(kRopeFramesPerLatent[(i - 1) % 5]);
    out[i] = origin + acc;
  }
  return out;
}

}  // namespace

int align_num_frames(int num_frames) {
  if (num_frames < 1) {
    throw std::invalid_argument("num_frames must be positive");
  }
  while (num_frames % kVaeClipLength != kVaeTokensChunkSize) {
    ++num_frames;
  }
  return num_frames;
}

int video_latent_num_frames(int aligned_num_frames) {
  if (aligned_num_frames < kVaeTokensChunkSize ||
      aligned_num_frames % kVaeClipLength != kVaeTokensChunkSize) {
    throw std::invalid_argument("num_frames must be of the form 17 * n + 5");
  }
  return (aligned_num_frames - kVaeTokensChunkSize) / kVaeClipLength *
             kVaeTokensChunkSize +
         2;
}

int audio_latent_num_frames(int num_frames) {
  if (num_frames < 1) {
    throw std::invalid_argument("num_frames must be positive");
  }
  const double raw = static_cast<double>(num_frames) /
                     static_cast<double>(kVideoFps) *
                     static_cast<double>(kAudioLatentsPerSec);
  // Python round() uses round-half-to-even (nearbyint under default FE_TONEAREST).
  return static_cast<int>(std::nearbyint(raw));
}

std::pair<int, int> resolve_canvas_size(double aspect_w, double aspect_h,
                                        int short_edge, int max_pixels) {
  if (aspect_w <= 0.0 || aspect_h <= 0.0) {
    throw std::invalid_argument("aspect ratio must be positive");
  }
  const double ratio = aspect_w / aspect_h;
  if (ratio < 0.25 || ratio > 4.0) {
    throw std::invalid_argument("aspect ratio must be in [1/4, 4]");
  }
  double w = 0.0, h = 0.0;
  if (ratio >= 1.0) {
    w = static_cast<double>(short_edge) * ratio;
    h = static_cast<double>(short_edge);
  } else {
    w = static_cast<double>(short_edge);
    h = static_cast<double>(short_edge) / ratio;
  }
  const double area = w * h;
  if (area > static_cast<double>(max_pixels)) {
    const double scale = std::sqrt(static_cast<double>(max_pixels) / area);
    w *= scale;
    h *= scale;
  }
  const int rh = std::max(
      kCanvasMultiple,
      static_cast<int>(std::nearbyint(h / kCanvasMultiple)) * kCanvasMultiple);
  const int rw = std::max(
      kCanvasMultiple,
      static_cast<int>(std::nearbyint(w / kCanvasMultiple)) * kCanvasMultiple);
  return {rh, rw};
}

VideoPackedLayout build_t2va_layout(int num_text_tokens, int height, int width,
                                    int num_frames) {
  if (height % kCanvasMultiple != 0 || width % kCanvasMultiple != 0) {
    throw std::invalid_argument("height and width must be multiples of 32");
  }
  const int aligned_f = align_num_frames(num_frames);

  VideoPackedLayout L;
  L.num_text = num_text_tokens;
  L.num_latent_frames = video_latent_num_frames(aligned_f);
  L.latent_h = height / kVaeSpatialCompression;
  L.latent_w = width / kVaeSpatialCompression;
  L.grid_h = L.latent_h / kPatchH;
  L.grid_w = L.latent_w / kPatchW;
  L.rows_per_frame = L.grid_h * L.grid_w;
  L.num_video_rows = L.num_latent_frames * L.rows_per_frame;
  L.num_audio_latents = audio_latent_num_frames(aligned_f);
  L.num_audio_rows = L.num_audio_latents * kAudioChannels;
  L.seq_len = L.num_text + L.num_audio_rows + L.num_video_rows;

  const int audio_start = L.num_text;
  const int video_start = audio_start + L.num_audio_rows;

  L.position_ids.assign(static_cast<size_t>(L.seq_len) * 3, 0.0);
  L.token_tags.assign(L.seq_len, 0);
  L.text_indices.resize(L.num_text);
  L.audio_indices.resize(L.num_audio_rows);
  L.video_indices.resize(L.num_video_rows);

  // 1. Text rows: [0, num_text)
  for (int i = 0; i < L.num_text; ++i) {
    L.text_indices[i] = i;
    L.token_tags[i] = kTextTag;
    L.position_ids[static_cast<size_t>(i) * 3] = static_cast<double>(i);
  }

  // Spatial (h, w) frame grid.
  const double sqrt_area =
      std::sqrt(static_cast<double>(L.latent_h) * static_cast<double>(L.latent_w));
  const std::vector<double> h_grid =
      spatial_position_grid(L.latent_h, kPatchH, sqrt_area);
  const std::vector<double> w_grid =
      spatial_position_grid(L.latent_w, kPatchW, sqrt_area);

  // 2. Audio rows: [audio_start, video_start), channel-major stereo.
  const double origin = static_cast<double>(L.num_text);
  for (int ch = 0; ch < kAudioChannels; ++ch) {
    const double w_pin = (ch == 0) ? w_grid.front() : w_grid.back();
    for (int k = 0; k < L.num_audio_latents; ++k) {
      const int local = ch * L.num_audio_latents + k;
      const int seq = audio_start + local;
      L.audio_indices[local] = seq;
      L.token_tags[seq] = kAudioTag;
      double* pos = L.position_ids.data() + static_cast<size_t>(seq) * 3;
      pos[0] = origin + static_cast<double>(k);
      pos[1] = 0.0;
      pos[2] = w_pin;
    }
  }

  // 3. Video rows: [video_start, seq_len), frame-major then row-major.
  const std::vector<double> t_grid =
      temporal_position_grid(L.num_latent_frames, origin);
  for (int f = 0; f < L.num_latent_frames; ++f) {
    for (int r = 0; r < L.rows_per_frame; ++r) {
      const int i = r / L.grid_w;
      const int j = r % L.grid_w;
      const int local = f * L.rows_per_frame + r;
      const int seq = video_start + local;
      L.video_indices[local] = seq;
      L.token_tags[seq] = kVideoTag;
      double* pos = L.position_ids.data() + static_cast<size_t>(seq) * 3;
      pos[0] = t_grid[f];
      pos[1] = h_grid[i];
      pos[2] = w_grid[j];
    }
  }

  return L;
}

h3::RotaryTable build_video_vae_rotary_3d(int nt, int lh, int lw,
                                          int num_registers, float theta) {
  // dim = 48 (0.75 * 64), num_axes = 3 -> 8 frequencies per axis.
  // inv_freq[k] = 1.0 / theta^(k / 8.0) for k = 0..7.
  constexpr int kFreqPerAxis = 8;
  constexpr int kHalf = 3 * kFreqPerAxis;  // 24
  constexpr int kRotDim = 2 * kHalf;       // 48

  float inv_freq[kFreqPerAxis];
  for (int k = 0; k < kFreqPerAxis; ++k) {
    const float exp_val = static_cast<float>(k) * (6.0f / 48.0f);
    inv_freq[k] = 1.0f / std::pow(theta, exp_val);
  }

  const int num_patches = nt * lh * lw;
  const int seq_len = num_patches + num_registers + 1;
  h3::RotaryTable out;
  out.cos.resize(static_cast<size_t>(seq_len) * kRotDim);
  out.sin.resize(static_cast<size_t>(seq_len) * kRotDim);

  auto fill_row = [&](int row, float pt, float ph, float pw) {
    float* cp = out.cos.data() + static_cast<size_t>(row) * kRotDim;
    float* sp = out.sin.data() + static_cast<size_t>(row) * kRotDim;
    const float coords[3] = {pt, ph, pw};
    for (int a = 0; a < 3; ++a) {
      for (int k = 0; k < kFreqPerAxis; ++k) {
        const float angle =
            static_cast<float>(kTwoPi) * coords[a] * inv_freq[k];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const int idx = a * kFreqPerAxis + k;
        cp[idx] = c;
        cp[kHalf + idx] = c;
        sp[idx] = s;
        sp[kHalf + idx] = s;
      }
    }
  };

  int row = 0;
  for (int t = 0; t < nt; ++t) {
    const float pt = 2.0f * ((static_cast<float>(t) + 0.5f) / nt) - 1.0f;
    for (int y = 0; y < lh; ++y) {
      const float ph = 2.0f * ((static_cast<float>(y) + 0.5f) / lh) - 1.0f;
      for (int x = 0; x < lw; ++x) {
        const float pw = 2.0f * ((static_cast<float>(x) + 0.5f) / lw) - 1.0f;
        fill_row(row++, pt, ph, pw);
      }
    }
  }
  for (int r = 0; r < num_registers + 1; ++r) {
    fill_row(row++, 0.0f, 0.0f, 0.0f);
  }
  return out;
}

std::vector<float> patchify_video_latents_host(const std::vector<float>& cthw,
                                               int channels, int t, int h,
                                               int w) {
  if (h % kPatchH != 0 || w % kPatchW != 0) {
    throw std::invalid_argument("latent spatial dims not divisible by 2");
  }
  const int gh = h / kPatchH;
  const int gw = w / kPatchW;
  const int patch_dim = channels * kPatchH * kPatchW;
  std::vector<float> rows(static_cast<size_t>(t) * gh * gw * patch_dim);
  for (int f = 0; f < t; ++f) {
    for (int i = 0; i < gh; ++i) {
      for (int j = 0; j < gw; ++j) {
        const size_t row = (static_cast<size_t>(f) * gh + i) * gw + j;
        for (int c = 0; c < channels; ++c) {
          for (int pi = 0; pi < kPatchH; ++pi) {
            for (int pj = 0; pj < kPatchW; ++pj) {
              const size_t dst =
                  row * patch_dim + (static_cast<size_t>(c) * 2 + pi) * 2 + pj;
              const size_t src =
                  (((static_cast<size_t>(c) * t + f) * h) + (i * 2 + pi)) * w +
                  (j * 2 + pj);
              rows[dst] = cthw[src];
            }
          }
        }
      }
    }
  }
  return rows;
}

std::vector<float> unpatchify_video_rows_host(const std::vector<float>& rows,
                                              int channels, int t, int h,
                                              int w) {
  if (h % kPatchH != 0 || w % kPatchW != 0) {
    throw std::invalid_argument("latent spatial dims not divisible by 2");
  }
  const int gh = h / kPatchH;
  const int gw = w / kPatchW;
  const int patch_dim = channels * kPatchH * kPatchW;
  std::vector<float> cthw(static_cast<size_t>(channels) * t * h * w);
  for (int f = 0; f < t; ++f) {
    for (int i = 0; i < gh; ++i) {
      for (int j = 0; j < gw; ++j) {
        const size_t row = (static_cast<size_t>(f) * gh + i) * gw + j;
        for (int c = 0; c < channels; ++c) {
          for (int pi = 0; pi < kPatchH; ++pi) {
            for (int pj = 0; pj < kPatchW; ++pj) {
              const size_t src =
                  row * patch_dim + (static_cast<size_t>(c) * 2 + pi) * 2 + pj;
              const size_t dst =
                  (((static_cast<size_t>(c) * t + f) * h) + (i * 2 + pi)) * w +
                  (j * 2 + pj);
              cthw[dst] = rows[src];
            }
          }
        }
      }
    }
  }
  return cthw;
}

}  // namespace umminfer::h3_video
