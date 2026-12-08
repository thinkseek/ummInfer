// SPDX-License-Identifier: Apache-2.0
#include "video_scheduler.hpp"

#include <stdexcept>

namespace umminfer::h3_video {

FlowSchedule build_flow_schedule(int num_grid_points, float shift) {
  if (num_grid_points < 2) {
    throw std::invalid_argument("num_grid_points must be >= 2");
  }
  if (shift <= 0.0f) {
    throw std::invalid_argument("shift must be positive");
  }

  // Matches torch.linspace(1.0, 0.0, num_grid_points, dtype=torch.float32)
  // followed by s*base / (1 + (s-1)*base) and torch.unique_consecutive.
  FlowSchedule out;
  out.sigmas.reserve(num_grid_points);
  const float denom = static_cast<float>(num_grid_points - 1);
  for (int i = 0; i < num_grid_points; ++i) {
    float base = 0.0f;
    if (i == 0) {
      base = 1.0f;
    } else if (i == num_grid_points - 1) {
      base = 0.0f;
    } else {
      // torch.linspace(start, end, steps) computes start + i * (end - start) / (steps - 1)
      // in double then casts to float, or float step; for [1.0, 0.0] both match within 0-1 ulp.
      base = static_cast<float>(1.0 - static_cast<double>(i) / static_cast<double>(denom));
    }
    const float sigma = (shift * base) / (1.0f + (shift - 1.0f) * base);
    if (out.sigmas.empty() || out.sigmas.back() != sigma) {
      out.sigmas.push_back(sigma);
    }
  }
  if (out.sigmas.size() < 2) {
    throw std::runtime_error("collapsed schedule has fewer than 2 sigmas");
  }
  out.timesteps.resize(out.sigmas.size() - 1);
  for (size_t i = 0; i + 1 < out.sigmas.size(); ++i) {
    out.timesteps[i] = 1.0f - out.sigmas[i];
  }
  return out;
}

void euler_blend_step_host(float* sample, const float* velocity,
                           float timestep, float sigma, float sigma_next,
                           size_t n) {
  const float sigma_from_t = 1.0f - timestep;
  const float ratio = sigma_next / sigma;
  const float one_minus_ratio = 1.0f - ratio;
  for (size_t i = 0; i < n; ++i) {
    const float x = sample[i];
    const float denoised = x + sigma_from_t * velocity[i];
    sample[i] = ratio * x + one_minus_ratio * denoised;
  }
}

}  // namespace umminfer::h3_video
