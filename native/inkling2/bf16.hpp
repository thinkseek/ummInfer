// SPDX-License-Identifier: Apache-2.0
// Host-side bfloat16 storage type: upper 16 bits of IEEE-754 float32.
#pragma once

#include <cstdint>
#include <cstring>

namespace umminfer::inkling2 {

struct Bf16 {
  uint16_t bits = 0;

  Bf16() = default;
  explicit Bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even.
    u += 0x7fff + ((u >> 16) & 1u);
    bits = static_cast<uint16_t>(u >> 16);
  }

  float to_float() const {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }
  operator float() const { return to_float(); }
};

}  // namespace umminfer::inkling2
