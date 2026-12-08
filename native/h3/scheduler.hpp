// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 rectified-flow scheduler. The released checkpoint is distilled
// to a fixed 7-point sigma grid (6 model evaluations), one PDD output head
// per evaluation. Host-only: no CUDA.
#pragma once

#include <cstddef>
#include <vector>

namespace umminfer::h3 {

// The checkpoint's distilled sampling grid, verbatim from pdd_config.json.
// Terminal 0.0 is part of the grid and gets no model evaluation.
constexpr int kNumPddHeads = 6;

struct H3Schedule {
  std::vector<float> sigmas;     // 7 points, last is exactly 0
  std::vector<float> timesteps;  // 6 points, t = 1 - sigma in H3 convention
};

// Reproduces MiniMaxH3ImageSetTimestepsStep: every sigma is rounded through
// its float32 timestep (1 - sigma) and back before the scheduler stores it.
// Below 0.5 that round trip moves a sigma by one ulp, and the bf16 transformer
// amplifies the difference, so the round trip is part of the contract.
H3Schedule build_h3_schedule();

// Euler update in the distilled "velocity" form, evaluated in float32:
//   prev = f32(sample) + (sigma - sigma_next) * f32(velocity)
// H3 velocity is data-ward, hence the plus sign. n is the element count.
void h3_velocity_step_f32(float* sample, const float* velocity, float sigma,
                          float sigma_next, size_t n);

}  // namespace umminfer::h3
