// SPDX-License-Identifier: Apache-2.0
// Dual rectified-flow Euler scheduler for MiniMax-H3 Video+Audio:
//   - Video schedule: shift = 12.0
//   - Audio schedule: shift = 3.0
//   - Timesteps: t = 1 - sigma in [0, 1] (t = 1 is clean)
//   - Data-ward velocity update in "blend" form:
//       x0 = x_t + (1 - t) * v
//       r  = sigma_next / sigma
//       x_next = r * x_t + (1 - r) * x0
#pragma once

#include <cstddef>
#include <vector>

namespace umminfer::h3_video {

constexpr float kVideoFlowShift = 12.0f;
constexpr float kAudioFlowShift = 3.0f;

struct FlowSchedule {
  std::vector<float> sigmas;     // length = num_steps + 1, ends at 0.0f
  std::vector<float> timesteps;  // length = num_steps, t = 1 - sigmas[:-1]
};

// Matches MiniMaxH3Scheduler.set_timesteps(num_inference_steps) with
// linspace(1.0, 0.0, num_inference_steps) -> exponential shift ->
// unique_consecutive. Note: num_grid_points >= 2 produces at most
// num_grid_points - 1 model evaluation steps.
FlowSchedule build_flow_schedule(int num_grid_points, float shift);

// Exact MiniMaxH3Scheduler.step(..., euler_update_form="blend") in float32.
void euler_blend_step_host(float* sample, const float* velocity,
                           float timestep, float sigma, float sigma_next,
                           size_t n);

}  // namespace umminfer::h3_video
