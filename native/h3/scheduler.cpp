// SPDX-License-Identifier: Apache-2.0
#include "scheduler.hpp"

#include <cmath>

namespace umminfer::h3 {
namespace {

// pdd_config.json sample_sigmas, kept as doubles so the first cast to float
// happens here, exactly where Python's torch.tensor(..., dtype=float32) does.
constexpr double kSampleSigmas[kNumPddHeads + 1] = {
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
};

}  // namespace

H3Schedule build_h3_schedule() {
  H3Schedule out;
  out.sigmas.reserve(kNumPddHeads + 1);
  out.timesteps.reserve(kNumPddHeads);

  // First round trip: timestep = 1 - sigma, then sigma = 1 - timestep.
  for (int i = 0; i < kNumPddHeads; ++i) {
    const float sigma0 = static_cast<float>(kSampleSigmas[i]);
    const float t = 1.0f - sigma0;
    const float sigma = 1.0f - t;
    out.sigmas.push_back(sigma);
    // The scheduler derives its timesteps from the stored sigmas again.
    out.timesteps.push_back(1.0f - sigma);
  }
  out.sigmas.push_back(0.0f);
  return out;
}

void h3_velocity_step_f32(float* sample, const float* velocity, float sigma,
                          float sigma_next, size_t n) {
  const float delta = sigma - sigma_next;
  for (size_t i = 0; i < n; ++i) {
    sample[i] = sample[i] + delta * velocity[i];
  }
}

}  // namespace umminfer::h3
