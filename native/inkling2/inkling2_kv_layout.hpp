// SPDX-License-Identifier: Apache-2.0
// Pure C++20 KV ring-buffer layout, FP8 E4M3 KV helpers, and PrefixCache
// matching utilities shared by the Inkling-2-Mini CUDA engine and host tests.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace umminfer::inkling2 {

inline constexpr int kKvLayers = 24;
inline constexpr int kKvLoopStart = 6;
inline constexpr int kKvLoopEnd = 18;
inline constexpr int kKvBlockBoundary = 6;
inline constexpr int kKvTotalSlots = 48;
inline constexpr int kKvSwaWindow = 1024;
inline constexpr int kKvBlockSize = 16;
inline constexpr int kKvBlockShift = 4;
inline constexpr int kKvBlockMask = kKvBlockSize - 1;  // 15
inline constexpr int kKvMtpLayers = 3;
inline constexpr int kKvEndMessageId = 200010;
inline constexpr int kKvMessageUserId = 200000;
inline constexpr int kKvPrefixMinTokens = 16;

// Maps logical cache slot [0..47] to physical layer index [0..23].
// Slots 0..23 -> layers 0..23; slots 24..35 -> pass 1 layers 6..17;
// slots 36..47 -> pass 2 layers 6..17.
inline constexpr int slot_to_layer(int slot) noexcept {
  if (slot < kKvLayers) return slot;
  return kKvLoopStart + ((slot - kKvLayers) % (kKvLoopEnd - kKvLoopStart));
}

// Physical layers 5, 11, 17, 23 use full attention; all other 20 layers use SWA(1024).
inline constexpr bool is_full_layer(int layer_idx) noexcept {
  return ((layer_idx + 1) % kKvBlockBoundary) == 0;
}

// 8 of 48 slots are full attention; 40 of 48 slots are SWA(1024).
inline constexpr bool is_full_slot(int slot) noexcept {
  return is_full_layer(slot_to_layer(slot));
}

inline constexpr int slot_kv_capacity(int slot, int max_seq) noexcept {
  return is_full_slot(slot) ? max_seq : std::min(max_seq, kKvSwaWindow);
}

inline constexpr int slot_kv_blocks(int slot, int max_seq) noexcept {
  const int cap = slot_kv_capacity(slot, max_seq);
  return (cap + kKvBlockSize - 1) / kKvBlockSize;
}

inline constexpr int ring_block_index(int pos, int ring_mask) noexcept {
  const int p = (ring_mask > 0) ? (pos & ring_mask) : pos;
  return p >> kKvBlockShift;
}

inline constexpr int ring_block_offset(int pos, int ring_mask) noexcept {
  const int p = (ring_mask > 0) ? (pos & ring_mask) : pos;
  return p & kKvBlockMask;
}

// Non-zero power-of-2 bitmask (1023) for SWA slots when max_seq > kKvSwaWindow.
inline constexpr int slot_ring_mask(int slot, int max_seq) noexcept {
  return (!is_full_slot(slot) && max_seq > kKvSwaWindow) ? (kKvSwaWindow - 1)
                                                         : 0;
}

inline constexpr int ring_index(int pos, int ring_mask) noexcept {
  return (ring_mask > 0) ? (pos & ring_mask) : pos;
}

inline constexpr int mtp_slot_capacity(int mtp_layer, int max_seq) noexcept {
  // MTP layers 0 and 2 are sliding (1024); layer 1 is full.
  return (mtp_layer == 1) ? max_seq : std::min(max_seq, kKvSwaWindow);
}

inline constexpr int mtp_slot_ring_mask(int mtp_layer, int max_seq) noexcept {
  return (mtp_layer != 1 && max_seq > kKvSwaWindow) ? (kKvSwaWindow - 1) : 0;
}

struct KvRingLayout {
  int max_seq = 0;
  int full_slot_count = 0;
  int swa_slot_count = 0;
  int block_table_stride = 0;  // max blocks per slot (full slot block count)
  int total_pages = 0;
  size_t total_positions = 0;  // total_pages * kKvBlockSize
  std::array<int, kKvTotalSlots> slot_cap{};
  std::array<int, kKvTotalSlots> slot_blocks{};
  std::array<int, kKvTotalSlots> slot_mask{};
  std::array<int, kKvTotalSlots> swa_ordinal{};  // 0..39 for SWA, -1 for full
  std::array<int, kKvTotalSlots> slot_page_base{};
  std::array<size_t, kKvTotalSlots> slot_pos_offset{};

  static KvRingLayout build(int max_seq) noexcept {
    KvRingLayout out;
    out.max_seq = max_seq;
    out.block_table_stride = (max_seq + kKvBlockSize - 1) / kKvBlockSize;
    int cur_page = 0;
    int swa_idx = 0;
    for (int s = 0; s < kKvTotalSlots; ++s) {
      out.slot_page_base[s] = cur_page;
      out.slot_pos_offset[s] =
          static_cast<size_t>(cur_page) * static_cast<size_t>(kKvBlockSize);
      const int blocks = slot_kv_blocks(s, max_seq);
      out.slot_blocks[s] = blocks;
      out.slot_cap[s] = blocks * kKvBlockSize;
      out.slot_mask[s] = slot_ring_mask(s, max_seq);
      if (is_full_slot(s)) {
        out.swa_ordinal[s] = -1;
        ++out.full_slot_count;
      } else {
        out.swa_ordinal[s] = swa_idx++;
        ++out.swa_slot_count;
      }
      cur_page += blocks;
    }
    out.total_pages = cur_page;
    out.total_positions =
        static_cast<size_t>(cur_page) * static_cast<size_t>(kKvBlockSize);
    return out;
  }

  // Build the default identity-packed host block table [48, block_table_stride].
  std::vector<int32_t> build_default_block_table() const {
    std::vector<int32_t> bt(
        static_cast<size_t>(kKvTotalSlots) * block_table_stride, -1);
    for (int s = 0; s < kKvTotalSlots; ++s) {
      for (int b = 0; b < slot_blocks[s]; ++b) {
        bt[static_cast<size_t>(s) * block_table_stride + b] =
            slot_page_base[s] + b;
      }
    }
    return bt;
  }

  size_t bf16_kv_bytes(int kv_width = 1024) const noexcept {
    return total_positions * static_cast<size_t>(kv_width) * 2u * 2u;  // K + V
  }

  size_t fp8_kv_bytes(int kv_width = 1024, int kv_heads = 8) const noexcept {
    const size_t data =
        total_positions * static_cast<size_t>(kv_width) * 1u * 2u;
    const size_t scales =
        total_positions * static_cast<size_t>(kv_heads) * sizeof(float) * 2u;
    return data + scales;
  }

  size_t linear_bf16_kv_bytes(int kv_width = 1024) const noexcept {
    return static_cast<size_t>(kKvTotalSlots) * static_cast<size_t>(max_seq) *
           static_cast<size_t>(kv_width) * 2u * 2u;
  }
};

// Longest common prefix length between two token sequences.
inline int longest_common_prefix_len(const std::vector<int>& a,
                                     const std::vector<int>& b) noexcept {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return static_cast<int>(i);
}

// Find a natural prefix-cache split point inside a prompt (e.g. immediately
// after the last <|end_message|> preceding the final <|message_user|>, or a
// 128-token block boundary for raw non-chat prompts). Returns 0 if no split
// is worthwhile.
inline int find_prefix_split_pos(const std::vector<int>& prompt_ids) noexcept {
  const int m = static_cast<int>(prompt_ids.size());
  if (m < kKvPrefixMinTokens + 4) return 0;

  // Prefer the last <|end_message|> before the final <|message_user|> turn.
  int last_user = -1;
  for (int i = m - 1; i >= 0; --i) {
    if (prompt_ids[i] == kKvMessageUserId) {
      last_user = i;
      break;
    }
  }
  const int search_end = (last_user > 0) ? last_user : (m - 1);
  for (int i = search_end - 1; i >= 0; --i) {
    if (prompt_ids[i] == kKvEndMessageId) {
      const int split = i + 1;
      if (split >= kKvPrefixMinTokens && split < m) return split;
      break;
    }
  }

  // Fallback for raw token prompts without chat markers: split at the largest
  // multiple of 128 strictly smaller than m (if >= 128).
  if (m > 128) {
    const int split = ((m - 1) / 128) * 128;
    if (split >= kKvPrefixMinTokens && split < m) return split;
  }
  return 0;
}

// Pure C++20 reference FP8 E4M3FN encode/decode (matches CUDA __NV_E4M3).
inline float decode_fp8_e4m3_host(uint8_t b) noexcept {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  float v = 0.0f;
  if (exp == 0) {
    v = static_cast<float>(mant) * (1.0f / 512.0f);
  } else if (exp == 15 && mant == 7) {
    v = 0.0f;  // NaN in E4M3FN; never emitted by satfinite encoder
  } else {
    v = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f,
                   static_cast<int>(exp) - 7);
  }
  return sign ? -v : v;
}

inline uint8_t encode_fp8_e4m3_host(float x) noexcept {
  uint8_t sign = 0;
  if (x < 0.0f) {
    sign = 0x80u;
    x = -x;
  }
  if (!(x > 0.0f)) return sign;
  if (x >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);  // 448.0 max
  // Minimum normal is 2^-6 = 0.015625; subnormals are m * 2^-9.
  if (x < (1.0f / 64.0f)) {
    int m = static_cast<int>(std::lrint(x * 512.0f));
    if (m <= 0) return sign;
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);  // min normal
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
  }
  int e = 0;
  float frac = std::frexp(x, &e);  // x = frac * 2^e, frac in [0.5, 1)
  int exp_unbiased = e - 1;
  float sig = frac * 2.0f;  // [1.0, 2.0)
  int mant = static_cast<int>(std::lrint((sig - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    ++exp_unbiased;
  }
  int exp_biased = exp_unbiased + 7;
  if (exp_biased >= 15) {
    if (exp_biased > 15 || mant > 6) return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (exp_biased << 3) | (mant & 7));
}

}  // namespace umminfer::inkling2
