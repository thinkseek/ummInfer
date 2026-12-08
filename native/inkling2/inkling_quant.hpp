// SPDX-License-Identifier: Apache-2.0
// NVFP4 E2M1 / MXFP8 E4M3 weight dequantization for Inkling-2-Mini expert
// tensors. Formulas transcribed from transformers
// core_model_loading.py Inkling2LoopDequantizeExperts (5.24.1) and verified
// bit-for-bit against it on the real checkpoint (see
// inkling2_tests/golden/quant_golden.json). Host-only header; the CUDA engine
// includes the same tables for in-register dequant.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace umminfer::inkling2 {

// E2M1 NVFP4 level table, code index 0..15. Bit layout: bit 3 sign,
// bits 2:1 exponent, bit 0 mantissa (the table already encodes sign order:
// even byte nibble is code&0xF, high nibble is code>>4).
inline constexpr float kE2M1Values[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Decode one FP8 E4M3FN byte (scale bytes in NVFP4 blocks are plain E4M3
// without the 0x7F NaN convention; NaN bytes never appear in this checkpoint).
inline float decode_e4m3fn(uint8_t b) {
  const uint32_t u = b;
  const uint32_t sign = (u >> 7) & 1u;
  const uint32_t exp = (u >> 3) & 0xFu;
  const uint32_t mant = u & 0x7u;
  float v;
  if (exp == 0) {
    v = static_cast<float>(mant) * 512.0f / 262144.0f;  // mant * 2^-9
  } else {
    v = (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
  }
  return sign ? -v : v;
}

// NVFP4 block: 16 consecutive codes (8 packed bytes, low nibble = even
// element) share one E4M3 block scale; the whole expert carries one outer
// factor amax / outer_scale_denominator. Writes 16 float values.
inline void dequant_nvfp4_block16(const uint8_t* packed, uint8_t scale_byte,
                                  float outer_factor, float* out) {
  const float block_scale = decode_e4m3fn(scale_byte);
  for (int n = 0; n < 8; ++n) {
    const uint8_t byte = packed[n];
    out[2 * n] = kE2M1Values[byte & 0x0F] * block_scale * outer_factor;
    out[2 * n + 1] = kE2M1Values[byte >> 4] * block_scale * outer_factor;
  }
}

// MXFP8 block: 32 consecutive E4M3 weights share one UE8M0 power-of-two scale
// decoded as 2^(scale_byte - 127).
inline void dequant_mxfp8_block32(const uint8_t* weights, uint8_t scale_byte,
                                  float* out) {
  const float scale = std::ldexp(1.0f, static_cast<int>(scale_byte) - 127);
  for (int i = 0; i < 32; ++i) out[i] = decode_e4m3fn(weights[i]) * scale;
}

// Full-tensor conveniences used by host tests and the loader checker.
// Shapes follow the checkpoint: NVFP4 weight [E,R,P] packed (C=2P codes),
// scale [E,R,P/8], amax [E], denominator scalar.
inline std::vector<float> dequant_nvfp4(
    const uint8_t* weight, const uint8_t* scale_bytes,
    const float* amax, float denominator, int experts, int rows,
    int packed_cols) {
  const int cols = packed_cols * 2;
  std::vector<float> out(static_cast<size_t>(experts) * rows * cols);
  for (int e = 0; e < experts; ++e) {
    const float outer = amax[e] / denominator;
    for (int r = 0; r < rows; ++r) {
      const size_t wbase = (static_cast<size_t>(e) * rows + r) * packed_cols;
      const size_t sbase = (static_cast<size_t>(e) * rows + r) * (packed_cols / 8);
      const size_t obase = (static_cast<size_t>(e) * rows + r) * cols;
      for (int b = 0; b < packed_cols / 8; ++b) {
        dequant_nvfp4_block16(weight + wbase + b * 8, scale_bytes[sbase + b],
                              outer, out.data() + obase + b * 16);
      }
    }
  }
  return out;
}

// MXFP8 weight [E,R,C], UE8M0 scale [E,R,C/32].
inline std::vector<float> dequant_mxfp8(const uint8_t* weight,
                                        const uint8_t* scale_bytes, int experts,
                                        int rows, int cols) {
  std::vector<float> out(static_cast<size_t>(experts) * rows * cols);
  for (int e = 0; e < experts; ++e) {
    for (int r = 0; r < rows; ++r) {
      const size_t base = (static_cast<size_t>(e) * rows + r) * cols;
      const size_t sbase = (static_cast<size_t>(e) * rows + r) * (cols / 32);
      for (int b = 0; b < cols / 32; ++b) {
        dequant_mxfp8_block32(weight + base + b * 32, scale_bytes[sbase + b],
                              out.data() + base + b * 32);
      }
    }
  }
  return out;
}

}  // namespace umminfer::inkling2
