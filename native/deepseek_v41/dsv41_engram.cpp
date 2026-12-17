// SPDX-License-Identifier: Apache-2.0
#include "dsv41_engram.hpp"
#include "dsv41_unicode.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define DSV41_ENGRAM_X86_SIMD 1
#else
#define DSV41_ENGRAM_X86_SIMD 0
#endif

namespace umminfer::deepseek_v41 {
namespace {

// ---- Exact NumPy SeedSequence + PCG64 + Lemire bounded uint64 ---------------
// Matches numpy.random.default_rng(seed).integers(0, high, dtype=np.int64).

class NumpySeedSequence {
 public:
  explicit NumpySeedSequence(uint64_t entropy) {
    constexpr uint32_t kInitA = 0x43b0d7e5u;
    constexpr uint32_t kMultA = 0x931e8875u;
    constexpr uint32_t kMixMultL = 0xca01f9ddu;
    constexpr uint32_t kMixMultR = 0x4973f715u;

    std::vector<uint32_t> ent;
    ent.push_back(static_cast<uint32_t>(entropy & 0xFFFFFFFFull));
    if (entropy > 0xFFFFFFFFull) {
      ent.push_back(static_cast<uint32_t>(entropy >> 32));
    }

    uint32_t hash_const = kInitA;
    auto hashmix = [&](uint32_t v) -> uint32_t {
      v ^= hash_const;
      hash_const *= kMultA;
      v *= hash_const;
      v ^= (v >> 16);
      return v;
    };
    auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
      uint32_t r = kMixMultL * x - kMixMultR * y;
      r ^= (r >> 16);
      return r;
    };

    pool_.fill(0);
    for (size_t i = 0; i < pool_.size(); ++i) {
      uint32_t v = (i < ent.size()) ? ent[i] : 0u;
      pool_[i] = hashmix(v);
    }
    for (size_t i_src = 0; i_src < pool_.size(); ++i_src) {
      for (size_t i_dst = 0; i_dst < pool_.size(); ++i_dst) {
        if (i_src != i_dst) {
          pool_[i_dst] = mix(pool_[i_dst], hashmix(pool_[i_src]));
        }
      }
    }
    for (size_t i_src = pool_.size(); i_src < ent.size(); ++i_src) {
      for (size_t i_dst = 0; i_dst < pool_.size(); ++i_dst) {
        pool_[i_dst] = mix(pool_[i_dst], hashmix(ent[i_src]));
      }
    }
  }

  std::array<uint64_t, 4> generate_state_u64() const {
    constexpr uint32_t kInitB = 0x8b51f9ddu;
    constexpr uint32_t kMultB = 0x58f38dedu;
    uint32_t hash_const = kInitB;
    uint32_t words[8];
    for (size_t i = 0; i < 8; ++i) {
      uint32_t v = pool_[i % pool_.size()];
      v ^= hash_const;
      hash_const *= kMultB;
      v *= hash_const;
      v ^= (v >> 16);
      words[i] = v;
    }
    std::array<uint64_t, 4> out{};
    for (size_t i = 0; i < 4; ++i) {
      out[i] = static_cast<uint64_t>(words[2 * i]) |
               (static_cast<uint64_t>(words[2 * i + 1]) << 32);
    }
    return out;
  }

 private:
  std::array<uint32_t, 4> pool_{};
};

class NumpyPcg64 {
 public:
  explicit NumpyPcg64(uint64_t seed) {
    NumpySeedSequence ss(seed);
    auto st = ss.generate_state_u64();
    const unsigned __int128 initstate =
        (static_cast<unsigned __int128>(st[0]) << 64) | st[1];
    const unsigned __int128 initseq =
        (static_cast<unsigned __int128>(st[2]) << 64) | st[3];
    state_ = 0;
    inc_ = (initseq << 1) | 1u;
    step();
    state_ += initstate;
    step();
  }

  uint64_t next64() {
    step();
    const uint64_t x =
        static_cast<uint64_t>(state_ >> 64) ^ static_cast<uint64_t>(state_);
    const uint32_t rot = static_cast<uint32_t>(state_ >> 122);
    return rotr64(x, rot);
  }

  // Matches NumPy random_bounded_uint64(bitgen, off=0, rng=high-1, mask, use_masked=false)
  // i.e. Lemire's method for Generator.integers(0, high, dtype=np.int64).
  int64_t bounded_i64(int64_t high) {
    const uint64_t rng = static_cast<uint64_t>(high - 1);
    if (rng == 0) return 0;
    const uint64_t bound = rng + 1;
    unsigned __int128 m =
        static_cast<unsigned __int128>(next64()) * bound;
    uint64_t leftover = static_cast<uint64_t>(m);
    if (leftover < bound) {
      const uint64_t threshold = (0ull - bound) % bound;
      while (leftover < threshold) {
        m = static_cast<unsigned __int128>(next64()) * bound;
        leftover = static_cast<uint64_t>(m);
      }
    }
    return static_cast<int64_t>(m >> 64);
  }

 private:
  static uint64_t rotr64(uint64_t value, uint32_t rot) {
    return (value >> (rot & 63u)) | (value << ((-rot) & 63u));
  }

  void step() {
    constexpr unsigned __int128 kMult =
        (static_cast<unsigned __int128>(2549297995355413924ull) << 64) |
        4865540595714422341ull;
    state_ = state_ * kMult + inc_;
  }

  unsigned __int128 state_ = 0;
  unsigned __int128 inc_ = 0;
};

// ---- UTF-8 & ByteLevel decoder helpers --------------------------------------

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Strict UTF-8 next codepoint (returns 0xFFFD on malformed sequence, advancing by
// 1 byte on invalid lead or up to the first bad continuation byte — matching
// Rust String::from_utf8_lossy).
uint32_t next_utf8_strict(const std::string& s, size_t* i) {
  const unsigned char b0 = static_cast<unsigned char>(s[*i]);
  if (b0 < 0x80u) {
    *i += 1;
    return b0;
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu) {
    if (*i + 1 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[*i + 1]);
      if ((b1 & 0xC0u) == 0x80u) {
        *i += 2;
        return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      }
    }
    *i += 1;
    return 0xFFFDu;
  }
  if (b0 >= 0xE0u && b0 <= 0xEFu) {
    if (*i + 2 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[*i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[*i + 2]);
      const bool ok1 =
          (b0 == 0xE0u ? (b1 >= 0xA0u && b1 <= 0xBFu)
           : b0 == 0xEDu ? (b1 >= 0x80u && b1 <= 0x9Fu)
                         : ((b1 & 0xC0u) == 0x80u));
      if (ok1 && (b2 & 0xC0u) == 0x80u) {
        *i += 3;
        return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      }
    }
    *i += 1;
    return 0xFFFDu;
  }
  if (b0 >= 0xF0u && b0 <= 0xF4u) {
    if (*i + 3 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[*i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[*i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[*i + 3]);
      const bool ok1 =
          (b0 == 0xF0u ? (b1 >= 0x90u && b1 <= 0xBFu)
           : b0 == 0xF4u ? (b1 >= 0x80u && b1 <= 0x8Fu)
                         : ((b1 & 0xC0u) == 0x80u));
      if (ok1 && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
        *i += 4;
        return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
               ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      }
    }
    *i += 1;
    return 0xFFFDu;
  }
  *i += 1;
  return 0xFFFDu;
}

bool contains_invalid_utf8_or_fffd(const std::string& bytes) {
  size_t i = 0;
  while (i < bytes.size()) {
    uint32_t cp = next_utf8_strict(bytes, &i);
    if (cp == 0xFFFDu) return true;
  }
  return false;
}

std::unordered_map<uint32_t, uint8_t> build_gpt2_unicode_to_byte() {
  std::vector<int> bs;
  for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
  for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
  for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  }
  std::unordered_map<uint32_t, uint8_t> u2b;
  u2b.reserve(256);
  for (size_t i = 0; i < bs.size(); ++i) {
    u2b.emplace(static_cast<uint32_t>(cs[i]), static_cast<uint8_t>(bs[i]));
  }
  return u2b;
}

uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) {
  return static_cast<uint64_t>(
      (static_cast<unsigned __int128>(a) * b) % mod);
}

uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
  uint64_t result = 1;
  base %= mod;
  while (exp > 0) {
    if (exp & 1ull) result = mul_mod_u64(result, base, mod);
    base = mul_mod_u64(base, base, mod);
    exp >>= 1;
  }
  return result;
}

uint64_t query_host_mem_available_bytes() {
#ifdef __linux__
  uint64_t mem_avail_kb = 0;
  uint64_t mem_free_kb = 0;
  uint64_t buffers_kb = 0;
  uint64_t cached_kb = 0;
  bool have_avail = false;
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    unsigned long long val = 0;
    if (line.rfind("MemAvailable:", 0) == 0) {
      if (std::sscanf(line.c_str() + 13, "%llu", &val) == 1) {
        mem_avail_kb = static_cast<uint64_t>(val);
        have_avail = true;
      }
    } else if (line.rfind("MemFree:", 0) == 0) {
      if (std::sscanf(line.c_str() + 8, "%llu", &val) == 1) {
        mem_free_kb = static_cast<uint64_t>(val);
      }
    } else if (line.rfind("Buffers:", 0) == 0) {
      if (std::sscanf(line.c_str() + 8, "%llu", &val) == 1) {
        buffers_kb = static_cast<uint64_t>(val);
      }
    } else if (line.rfind("Cached:", 0) == 0) {
      if (std::sscanf(line.c_str() + 7, "%llu", &val) == 1) {
        cached_kb = static_cast<uint64_t>(val);
      }
    }
  }
  uint64_t avail_bytes =
      (have_avail ? mem_avail_kb : (mem_free_kb + buffers_kb + cached_kb)) *
      1024ULL;

  // Respect explicit container cgroup memory ceiling if smaller than host RAM.
  auto read_u64_limit = [](const char* path, uint64_t* out) -> bool {
    std::ifstream cf(path);
    if (!cf) return false;
    std::string tok;
    cf >> tok;
    if (tok.empty() || tok == "max") return false;
    try {
      *out = std::stoull(tok);
      return true;
    } catch (...) {
      return false;
    }
  };
  uint64_t cg_max = 0;
  if (read_u64_limit("/sys/fs/cgroup/memory.max", &cg_max) ||
      read_u64_limit("/sys/fs/cgroup/memory/memory.limit_in_bytes", &cg_max)) {
    // Ignore sentinel "unlimited" values (>= 1 PiB).
    if (cg_max > 0 && cg_max < (1ULL << 50)) {
      avail_bytes = std::min(avail_bytes, cg_max);
    }
  }
  return avail_bytes;
#else
  return 0;
#endif
}

inline void prefetch_engram_row(const EngramLayerTable& tbl, int64_t idx) {
#if defined(__GNUC__) || defined(__clang__)
  if (static_cast<uint64_t>(idx) >= static_cast<uint64_t>(tbl.num_embeddings)) {
    return;
  }
  const uint8_t* sp = tbl.scale_ue8m0 + static_cast<size_t>(idx) *
                                            static_cast<size_t>(tbl.scale_cols);
  const uint8_t* wp = tbl.weight_fp8 + static_cast<size_t>(idx) *
                                           static_cast<size_t>(tbl.head_dim);
  __builtin_prefetch(sp, 0, 0);
  __builtin_prefetch(wp + 0, 0, 0);
  __builtin_prefetch(wp + 64, 0, 0);
  __builtin_prefetch(wp + 128, 0, 0);
  __builtin_prefetch(wp + 192, 0, 0);
#else
  (void)tbl;
  (void)idx;
#endif
}

#if DSV41_ENGRAM_X86_SIMD
// Runtime CPUID feature detection for x86_64 SIMD MXFP8 -> BF16 dequant.
enum class SimdTier : uint8_t { Scalar = 0, Avx2 = 1, Avx512Bw = 2 };

SimdTier detect_simd_tier() {
  static const SimdTier tier = []() {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    if (__builtin_cpu_supports("avx512bw")) return SimdTier::Avx512Bw;
    if (__builtin_cpu_supports("avx2")) return SimdTier::Avx2;
    return SimdTier::Scalar;
  }();
  return tier;
}

// Bit-exact 32-element MXFP8 (F8_E4M3FN + UE8M0) -> BF16 block dequant using
// a single 512-bit ZMM register (requires sc_byte in [10, 246]).
__attribute__((target("avx512bw"))) void dequant_mxfp8_row_bf16_avx512bw(
    const uint8_t* wp, const uint8_t* sp, int sc_cols, uint16_t* dst,
    const std::array<float, 256>& fp8_lut,
    const std::array<float, 256>& ue8m0_lut) {
  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_mask7f = _mm512_set1_epi16(0x007F);
  const __m512i v_sign_mask =
      _mm512_set1_epi16(static_cast<short>(0x8000u));
  const __m512i v_eight = _mm512_set1_epi16(8);
  const __m512i v_qnan = _mm512_set1_epi16(0x7FC0);
  // Lanes 0..7 hold normalized BF16 bases for FP8 E4M3FN abs codes 0..7
  // (0, 1..7 * 2^-9); lanes 8..31 unused (masked out by k_sub).
  alignas(64) static constexpr uint16_t kSubnormBase[32] = {
      0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60,
      0,      0,      0,      0,      0,      0,      0,      0,
      0,      0,      0,      0,      0,      0,      0,      0,
      0,      0,      0,      0,      0,      0,      0,      0,
  };
  const __m512i v_sub_lut =
      _mm512_load_si512(reinterpret_cast<const void*>(kSubnormBase));

  for (int b = 0; b < sc_cols; ++b) {
    const uint8_t sc_byte = sp[b];
    const uint8_t* wblk = wp + b * 32;
    uint16_t* dblk = dst + b * 32;
    if (sc_byte >= 10u && sc_byte <= 246u) {
      const __m256i raw = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(wblk));
      const __m512i v_b = _mm512_cvtepu8_epi16(raw);
      const __m512i v_abs = _mm512_and_si512(v_b, v_mask7f);
      const __m512i v_sign =
          _mm512_and_si512(_mm512_slli_epi16(v_b, 8), v_sign_mask);

      // Normal path: (abs << 4) + ((sc_byte - 7) << 7) | sign.
      const __m512i v_exp_norm = _mm512_set1_epi16(
          static_cast<short>((static_cast<int>(sc_byte) - 7) << 7));
      const __m512i v_norm = _mm512_or_si512(
          _mm512_add_epi16(_mm512_slli_epi16(v_abs, 4), v_exp_norm), v_sign);

      // Subnormal & zero path (abs in 0..7).
      const __mmask32 k_sub = _mm512_cmplt_epu16_mask(v_abs, v_eight);
      __m512i v_res = v_norm;
      if (k_sub != 0) {
        const __m512i v_exp_delta = _mm512_set1_epi16(
            static_cast<short>((static_cast<int>(sc_byte) - 127) << 7));
        const __m512i v_sub_base = _mm512_permutexvar_epi16(v_abs, v_sub_lut);
        const __mmask32 k_sub_nz =
            _mm512_mask_cmpneq_epi16_mask(k_sub, v_abs, v_zero);
        const __m512i v_sub = _mm512_or_si512(
            _mm512_mask_add_epi16(v_sub_base, k_sub_nz, v_sub_base,
                                  v_exp_delta),
            v_sign);
        v_res = _mm512_mask_mov_epi16(v_res, k_sub, v_sub);
      }

      // NaN path (abs == 0x7F -> +qNaN 0x7FC0).
      const __mmask32 k_nan = _mm512_cmpeq_epi16_mask(v_abs, v_mask7f);
      if (k_nan != 0) {
        v_res = _mm512_mask_mov_epi16(v_res, k_nan, v_qnan);
      }

      _mm512_storeu_si512(reinterpret_cast<void*>(dblk), v_res);
    } else {
      const float sc = ue8m0_lut[sc_byte];
      for (int j = 0; j < 32; ++j) {
        dblk[j] = float_to_bf16_bits(fp8_lut[wblk[j]] * sc);
      }
    }
  }
}

// Bit-exact AVX2 fallback (16 elements per YMM register, 2 halves per block32).
__attribute__((target("avx2"))) void dequant_mxfp8_row_bf16_avx2(
    const uint8_t* wp, const uint8_t* sp, int sc_cols, uint16_t* dst,
    const std::array<float, 256>& fp8_lut,
    const std::array<float, 256>& ue8m0_lut) {
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_mask7f = _mm256_set1_epi16(0x007F);
  const __m256i v_sign_mask =
      _mm256_set1_epi16(static_cast<short>(0x8000u));
  const __m256i v_eight = _mm256_set1_epi16(8);
  const __m256i v_qnan = _mm256_set1_epi16(0x7FC0);
  const __m256i v_sub_lo = _mm256_setr_epi8(
      0x00, 0x00, static_cast<char>(0x80), static_cast<char>(0xC0), 0x00, 0x20,
      0x40, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x00, static_cast<char>(0x80),
      static_cast<char>(0xC0), 0x00, 0x20, 0x40, 0x60, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m256i v_sub_hi = _mm256_setr_epi8(
      0x00, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C, 0, 0, 0, 0, 0, 0, 0, 0,
      0x00, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m256i v_byte_lo_mask = _mm256_set1_epi16(0x00FF);

  for (int b = 0; b < sc_cols; ++b) {
    const uint8_t sc_byte = sp[b];
    const uint8_t* wblk = wp + b * 32;
    uint16_t* dblk = dst + b * 32;
    if (sc_byte >= 10u && sc_byte <= 246u) {
      const __m256i v_exp_norm = _mm256_set1_epi16(
          static_cast<short>((static_cast<int>(sc_byte) - 7) << 7));
      const __m256i v_exp_delta = _mm256_set1_epi16(
          static_cast<short>((static_cast<int>(sc_byte) - 127) << 7));

      for (int half = 0; half < 2; ++half) {
        const __m128i raw16 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(wblk + half * 16));
        const __m256i v_b = _mm256_cvtepu8_epi16(raw16);
        const __m256i v_abs = _mm256_and_si256(v_b, v_mask7f);
        const __m256i v_sign =
            _mm256_and_si256(_mm256_slli_epi16(v_b, 8), v_sign_mask);

        const __m256i v_norm = _mm256_or_si256(
            _mm256_add_epi16(_mm256_slli_epi16(v_abs, 4), v_exp_norm), v_sign);

        const __m256i m_sub = _mm256_cmpgt_epi16(v_eight, v_abs);
        const __m256i m_nz = _mm256_cmpgt_epi16(v_abs, v_zero);
        const __m256i sub_lo = _mm256_and_si256(
            _mm256_shuffle_epi8(v_sub_lo, v_abs), v_byte_lo_mask);
        const __m256i sub_hi = _mm256_slli_epi16(
            _mm256_and_si256(_mm256_shuffle_epi8(v_sub_hi, v_abs),
                             v_byte_lo_mask),
            8);
        const __m256i v_sub_base = _mm256_or_si256(sub_lo, sub_hi);
        const __m256i v_sub = _mm256_or_si256(
            _mm256_add_epi16(v_sub_base, _mm256_and_si256(v_exp_delta, m_nz)),
            v_sign);

        __m256i v_res = _mm256_blendv_epi8(v_norm, v_sub, m_sub);
        const __m256i m_nan = _mm256_cmpeq_epi16(v_abs, v_mask7f);
        v_res = _mm256_blendv_epi8(v_res, v_qnan, m_nan);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dblk + half * 16),
                            v_res);
      }
    } else {
      const float sc = ue8m0_lut[sc_byte];
      for (int j = 0; j < 32; ++j) {
        dblk[j] = float_to_bf16_bits(fp8_lut[wblk[j]] * sc);
      }
    }
  }
}
#endif

}  // namespace

bool engram_is_prime(uint64_t n) {
  if (n < 2) return false;
  static constexpr uint64_t kSmall[] = {2,  3,  5,  7,  11, 13,
                                        17, 19, 23, 29, 31, 37};
  for (uint64_t p : kSmall) {
    if (n % p == 0) return n == p;
  }
  uint64_t d = n - 1;
  int r = 0;
  while ((d & 1ull) == 0) {
    d >>= 1;
    ++r;
  }
  // Deterministic bases for all 64-bit integers.
  for (uint64_t a : kSmall) {
    if (a >= n) continue;
    uint64_t x = pow_mod_u64(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool composite = true;
    for (int i = 1; i < r; ++i) {
      x = mul_mod_u64(x, x, n);
      if (x == n - 1) {
        composite = false;
        break;
      }
    }
    if (composite) return false;
  }
  return true;
}

int64_t engram_find_next_prime(int64_t start,
                               std::vector<int64_t>& seen_sorted) {
  int64_t cand = start + 1;
  while (true) {
    if (engram_is_prime(static_cast<uint64_t>(cand)) &&
        !std::binary_search(seen_sorted.begin(), seen_sorted.end(), cand)) {
      auto pos =
          std::lower_bound(seen_sorted.begin(), seen_sorted.end(), cand);
      seen_sorted.insert(pos, cand);
      return cand;
    }
    ++cand;
  }
}

std::vector<std::vector<int64_t>> compute_engram_hash_multipliers(
    const std::vector<int>& layer_ids, int max_ngram_size,
    int compressed_vocab_size) {
  constexpr int64_t kMaxLong = std::numeric_limits<int64_t>::max();
  const int64_t bound =
      std::max<int64_t>(1, (kMaxLong / compressed_vocab_size) / 2);
  std::vector<std::vector<int64_t>> rows;
  rows.reserve(layer_ids.size());
  for (int layer_id : layer_ids) {
    NumpyPcg64 rng(static_cast<uint64_t>(10007) *
                   static_cast<uint64_t>(layer_id));
    std::vector<int64_t> row(static_cast<size_t>(max_ngram_size));
    for (int i = 0; i < max_ngram_size; ++i) {
      row[static_cast<size_t>(i)] = rng.bounded_i64(bound) * 2 + 1;
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

std::string engram_normalize_token_str(const std::string& utf8_text) {
  // Stage 1: per-codepoint NFKD -> strip Mark (M*) -> lowercase.
  std::string norm;
  norm.reserve(utf8_text.size() + 8);
  size_t i = 0;
  while (i < utf8_text.size()) {
    const uint32_t cp = next_utf8_strict(utf8_text, &i);
    if (cp >= 'A' && cp <= 'Z') {
      norm.push_back(static_cast<char>(cp + 32));
    } else if (cp >= 0xAC00u && cp <= 0xD7A3u) {
      // Algorithmic Hangul Syllable NFD decomposition -> L + V (+ T).
      const uint32_t s_idx = cp - 0xAC00u;
      const uint32_t l = 0x1100u + s_idx / 588u;
      const uint32_t v = 0x1161u + (s_idx % 588u) / 28u;
      const uint32_t t = s_idx % 28u;
      append_utf8(norm, l);
      append_utf8(norm, v);
      if (t > 0) append_utf8(norm, 0x11A7u + t);
    } else if (const auto* ent = unicode::find_norm(cp)) {
      if (ent->len > 0) {
        norm.append(
            reinterpret_cast<const char*>(unicode::kNormPool + ent->off),
            ent->len);
      }
    } else if (unicode::is_mark(cp)) {
      // Stripped combining mark.
    } else {
      append_utf8(norm, cp);
    }
  }

  // Stage 2: Replace [ \t\r\n]+ -> " ".
  std::string collapsed;
  collapsed.reserve(norm.size());
  bool in_ws = false;
  for (char c : norm) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!in_ws) {
        collapsed.push_back(' ');
        in_ws = true;
      }
    } else {
      collapsed.push_back(c);
      in_ws = false;
    }
  }

  // Stage 3: Single space sentinel protection + Unicode White_Space strip.
  if (collapsed == " ") return " ";

  size_t start = 0;
  while (start < collapsed.size()) {
    size_t nx = start;
    uint32_t cp = next_utf8_strict(collapsed, &nx);
    if (!unicode::is_whitespace(cp)) break;
    start = nx;
  }
  size_t end = collapsed.size();
  // Walk codepoints from start to find last non-whitespace end.
  size_t last_non_ws_end = start;
  size_t cur = start;
  while (cur < end) {
    size_t nx = cur;
    uint32_t cp = next_utf8_strict(collapsed, &nx);
    if (!unicode::is_whitespace(cp)) last_non_ws_end = nx;
    cur = nx;
  }
  return collapsed.substr(start, last_non_ws_end - start);
}

EngramTokenMap EngramTokenMap::build_from_tokenizer_json(
    const std::string& tokenizer_json_path, int pad_token_id,
    int expected_compressed_vocab_size) {
  std::ifstream f(tokenizer_json_path, std::ios::binary);
  if (!f) {
    throw std::invalid_argument("cannot open tokenizer.json: " +
                                tokenizer_json_path);
  }
  nlohmann::json tj = nlohmann::json::parse(f);

  int max_id = -1;
  const auto& vocab = tj.at("model").at("vocab");
  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    max_id = std::max(max_id, it.value().get<int>());
  }
  if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
    for (const auto& at : tj["added_tokens"]) {
      max_id = std::max(max_id, at.at("id").get<int>());
    }
  }
  const int vocab_size = max_id + 1;
  std::vector<std::string> id_to_token(static_cast<size_t>(vocab_size));
  std::vector<uint8_t> is_added(static_cast<size_t>(vocab_size), 0);

  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    const int id = it.value().get<int>();
    if (id >= 0 && id < vocab_size) {
      id_to_token[static_cast<size_t>(id)] = it.key();
    }
  }
  if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
    for (const auto& at : tj["added_tokens"]) {
      const int id = at.at("id").get<int>();
      if (id >= 0 && id < vocab_size) {
        id_to_token[static_cast<size_t>(id)] =
            at.at("content").get<std::string>();
        is_added[static_cast<size_t>(id)] = 1;
      }
    }
  }

  const auto u2b = build_gpt2_unicode_to_byte();

  EngramTokenMap out;
  out.lookup.resize(static_cast<size_t>(vocab_size), 0);
  std::unordered_map<std::string, int32_t> key_to_new;
  key_to_new.reserve(static_cast<size_t>(vocab_size));

  std::string raw_bytes;
  for (int tid = 0; tid < vocab_size; ++tid) {
    const std::string& tok_str = id_to_token[static_cast<size_t>(tid)];
    std::string key;
    if (is_added[static_cast<size_t>(tid)]) {
      // Added tokens decode verbatim (not via ByteLevel unmapping).
      if (contains_invalid_utf8_or_fffd(tok_str)) {
        key = tok_str;
      } else {
        std::string norm = engram_normalize_token_str(tok_str);
        key = norm.empty() ? tok_str : std::move(norm);
      }
    } else {
      // ByteLevel decode: map each GPT-2 unicode codepoint back to raw byte.
      raw_bytes.clear();
      raw_bytes.reserve(tok_str.size());
      size_t p = 0;
      while (p < tok_str.size()) {
        const uint32_t cp = next_utf8_strict(tok_str, &p);
        auto it = u2b.find(cp);
        if (it != u2b.end()) {
          raw_bytes.push_back(static_cast<char>(it->second));
        } else {
          append_utf8(raw_bytes, cp);
        }
      }
      if (contains_invalid_utf8_or_fffd(raw_bytes)) {
        // Partial UTF-8 byte token: key by its raw vocab string.
        key = tok_str;
      } else {
        std::string norm = engram_normalize_token_str(raw_bytes);
        key = norm.empty() ? raw_bytes : std::move(norm);
      }
    }

    auto [it, inserted] =
        key_to_new.emplace(key, static_cast<int32_t>(key_to_new.size()));
    out.lookup[static_cast<size_t>(tid)] = it->second;
  }

  out.compressed_vocab_size = static_cast<int>(key_to_new.size());
  if (expected_compressed_vocab_size > 0 &&
      out.compressed_vocab_size != expected_compressed_vocab_size) {
    std::ostringstream oss;
    oss << "Engram compressed vocab size mismatch: computed "
        << out.compressed_vocab_size << " vs expected "
        << expected_compressed_vocab_size;
    throw std::runtime_error(oss.str());
  }
  if (pad_token_id < 0 || pad_token_id >= vocab_size) {
    throw std::invalid_argument("engram_pad_token_id out of range");
  }
  out.pad_compressed_id = out.lookup[static_cast<size_t>(pad_token_id)];
  return out;
}

EngramLayout EngramLayout::build(const Dsv41TextConfig& tc) {
  EngramLayout layout;
  layout.max_ngram_size = tc.engram_max_ngram_size;
  layout.n_heads = tc.engram_n_heads;
  layout.head_dim = tc.engram_head_dim;
  layout.n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads;
  layout.layer_ids = tc.engram_layer_ids;
  layout.num_embeddings = tc.engram_num_embeddings;

  std::vector<int64_t> seen;
  seen.reserve(layout.layer_ids.size() *
               static_cast<size_t>(layout.n_hash_cols));

  layout.primes.resize(layout.layer_ids.size());
  layout.offsets.resize(layout.layer_ids.size());
  for (size_t li = 0; li < layout.layer_ids.size(); ++li) {
    layout.primes[li].resize(static_cast<size_t>(layout.max_ngram_size - 1));
    layout.offsets[li].resize(static_cast<size_t>(layout.n_hash_cols));
    int64_t running_off = 0;
    int col = 0;
    for (int ng = 0; ng < layout.max_ngram_size - 1; ++ng) {
      int64_t current = tc.engram_vocab_size - 1;
      layout.primes[li][static_cast<size_t>(ng)].resize(
          static_cast<size_t>(layout.n_heads));
      for (int h = 0; h < layout.n_heads; ++h) {
        current = engram_find_next_prime(current, seen);
        layout.primes[li][static_cast<size_t>(ng)][static_cast<size_t>(h)] =
            current;
        layout.offsets[li][static_cast<size_t>(col)] = running_off;
        running_off += current;
        ++col;
      }
    }
    if (running_off != layout.num_embeddings[li]) {
      std::ostringstream oss;
      oss << "Engram prime sum mismatch for layer " << layout.layer_ids[li]
          << ": sum=" << running_off
          << " vs config num_embeddings=" << layout.num_embeddings[li];
      throw std::runtime_error(oss.str());
    }
  }

  layout.multipliers = compute_engram_hash_multipliers(
      layout.layer_ids, layout.max_ngram_size, tc.engram_compressed_vocab_size);
  return layout;
}

EngramHashSession::EngramHashSession(const EngramLayout& layout,
                                     const EngramTokenMap& token_map,
                                     int max_seq_len)
    : layout_(layout), token_map_(token_map), cache_(max_seq_len, kDead) {}

void EngramHashSession::reset() {
  std::fill(cache_.begin(), cache_.end(), kDead);
}

void EngramHashSession::hash_tokens(const int32_t* input_ids, int seqlen,
                                    int start_pos, const uint8_t* token_mask,
                                    int64_t* out_hash_ids) {
  if (seqlen <= 0) return;
  if (start_pos < 0) {
    throw std::invalid_argument("EngramHashSession: negative start_pos");
  }
  const size_t needed = static_cast<size_t>(start_pos + seqlen);
  if (needed > cache_.size()) {
    cache_.resize(std::max(needed, cache_.size() * 2), kDead);
  }
  const int vocab_size = static_cast<int>(token_map_.lookup.size());
  for (int t = 0; t < seqlen; ++t) {
    if (token_mask != nullptr && token_mask[t] == 0) {
      cache_[static_cast<size_t>(start_pos + t)] = kDead;
    } else {
      const int32_t tid = input_ids[t];
      if (tid < 0 || tid >= vocab_size) {
        throw std::out_of_range("EngramHashSession: token_id out of vocab");
      }
      cache_[static_cast<size_t>(start_pos + t)] =
          token_map_.lookup[static_cast<size_t>(tid)];
    }
  }

  const int n_layers = static_cast<int>(layout_.layer_ids.size());
  const int max_ng = layout_.max_ngram_size;
  const int n_heads = layout_.n_heads;
  const int n_cols = layout_.n_hash_cols;
  const int64_t pad_id = static_cast<int64_t>(token_map_.pad_compressed_id);

  // Stack buffer for up to 16-grams (model uses 4).
  int64_t lookback[16];
  if (max_ng > 16) {
    throw std::invalid_argument("EngramHashSession: max_ngram_size > 16");
  }

  for (int t = 0; t < seqlen; ++t) {
    const int pos = start_pos + t;
    bool blocked = false;
    for (int shift = 0; shift < max_ng; ++shift) {
      const int src_pos = (pos >= shift) ? (pos - shift) : 0;
      const int32_t src = cache_[static_cast<size_t>(src_pos)];
      if (pos < shift || src == kDead) blocked = true;
      lookback[shift] = blocked ? pad_id : static_cast<int64_t>(src);
    }

    for (int li = 0; li < n_layers; ++li) {
      const auto& mult = layout_.multipliers[static_cast<size_t>(li)];
      const auto& primes_l = layout_.primes[static_cast<size_t>(li)];
      const auto& offs_l = layout_.offsets[static_cast<size_t>(li)];
      int64_t* dst =
          out_hash_ids +
          (static_cast<size_t>(t) * static_cast<size_t>(n_layers) +
           static_cast<size_t>(li)) *
              static_cast<size_t>(n_cols);

      int64_t rolling = lookback[0] * mult[0];
      int col = 0;
      for (int i = 1; i < max_ng; ++i) {
        rolling ^= (lookback[i] * mult[static_cast<size_t>(i)]);
        const auto& p_ng = primes_l[static_cast<size_t>(i - 1)];
        for (int h = 0; h < n_heads; ++h) {
          dst[col] = (rolling % p_ng[static_cast<size_t>(h)]) +
                     offs_l[static_cast<size_t>(col)];
          ++col;
        }
      }
    }
  }
}

std::vector<int64_t> EngramHashSession::hash_tokens(
    const std::vector<int32_t>& input_ids, int start_pos,
    const std::vector<uint8_t>& token_mask) {
  if (!token_mask.empty() && token_mask.size() != input_ids.size()) {
    throw std::invalid_argument("token_mask size mismatch");
  }
  const int seqlen = static_cast<int>(input_ids.size());
  std::vector<int64_t> out(static_cast<size_t>(seqlen) *
                           static_cast<size_t>(num_layers()) *
                           static_cast<size_t>(num_hash_cols()));
  hash_tokens(input_ids.data(), seqlen, start_pos,
              token_mask.empty() ? nullptr : token_mask.data(), out.data());
  return out;
}

Dsv41EngramEngine::Dsv41EngramEngine(const Dsv41Config& cfg,
                                     const std::string& model_dir,
                                     const EngramOptions& opts)
    : text_cfg_(cfg.text_config),
      layout_(EngramLayout::build(cfg.text_config)),
      token_map_(EngramTokenMap::build_from_tokenizer_json(
          model_dir + "/tokenizer.json", cfg.text_config.engram_pad_token_id,
          cfg.text_config.engram_compressed_vocab_size)),
      madvise_random_(opts.madvise_random),
      madvise_hugepage_(opts.madvise_hugepage) {
  const size_t n_layers = layout_.layer_ids.size();
  tables_.resize(n_layers);
  for (size_t i = 0; i < n_layers; ++i) {
    tables_[i].layer_id = layout_.layer_ids[i];
    tables_[i].num_embeddings = layout_.num_embeddings[i];
    tables_[i].head_dim = layout_.head_dim;
    tables_[i].scale_cols = layout_.head_dim / 32;
  }

  if (!opts.load_tables || n_layers == 0) return;

  // Identify only the shards containing engram embed tensors from index.json
  // so we never touch the other 46 shards unnecessarily.
  std::vector<std::string> shard_files;
  const std::string index_path = model_dir + "/model.safetensors.index.json";
  {
    std::ifstream f(index_path, std::ios::binary);
    if (f) {
      nlohmann::json idx = nlohmann::json::parse(f);
      const auto& wm = idx.at("weight_map");
      std::set<std::string> uniq;
      for (int lid : layout_.layer_ids) {
        const std::string wk =
            "layers." + std::to_string(lid) + ".engram.embed.weight";
        const std::string sk =
            "layers." + std::to_string(lid) + ".engram.embed.scale";
        if (wm.contains(wk)) uniq.insert(wm.at(wk).get<std::string>());
        if (wm.contains(sk)) uniq.insert(wm.at(sk).get<std::string>());
      }
      shard_files.assign(uniq.begin(), uniq.end());
    }
  }

  // Do NOT set MADV_RANDOM yet: sequential readahead is needed if we pre-warm
  // the 203 GB tables into host RAM first.
  SafetensorsOpenOptions st_opts;
  st_opts.use_mmap = true;
  st_opts.madvise_random = false;
  st_opts.only_shard_files = shard_files;
  engram_shards_ = std::make_unique<Dsv41Safetensors>(model_dir, st_opts);

  total_table_bytes_ = 0;
  prewarm_regions_.clear();
  prewarm_regions_.reserve(n_layers * 2);

  auto record_region = [&](const StTensor& t) {
    const auto& sh = engram_shards_->shards().at(static_cast<size_t>(t.shard_idx));
    PrewarmRegion r;
    r.fd = sh.fd;
    r.file_off = sh.data_region + t.byte_offset;
    r.ptr = sh.mmap_base + r.file_off;
    r.len = t.byte_size;
    prewarm_regions_.push_back(r);
  };

  for (size_t i = 0; i < n_layers; ++i) {
    const int lid = layout_.layer_ids[i];
    const std::string wk =
        "layers." + std::to_string(lid) + ".engram.embed.weight";
    const std::string sk =
        "layers." + std::to_string(lid) + ".engram.embed.scale";
    const auto& wt = engram_shards_->info(wk);
    const auto& st = engram_shards_->info(sk);
    if (wt.dtype != Dsv41DType::F8_E4M3 || st.dtype != Dsv41DType::F8_E8M0) {
      throw std::invalid_argument("unexpected Engram embed dtype for layer " +
                                  std::to_string(lid));
    }
    if (wt.shape.size() != 2 || st.shape.size() != 2 ||
        static_cast<int64_t>(wt.shape[0]) != layout_.num_embeddings[i] ||
        static_cast<int>(wt.shape[1]) != layout_.head_dim ||
        static_cast<int64_t>(st.shape[0]) != layout_.num_embeddings[i] ||
        static_cast<int>(st.shape[1]) != layout_.head_dim / 32) {
      throw std::invalid_argument("unexpected Engram embed shape for layer " +
                                  std::to_string(lid));
    }
    tables_[i].weight_fp8 =
        static_cast<const uint8_t*>(engram_shards_->host_ptr(wt));
    tables_[i].scale_ue8m0 =
        static_cast<const uint8_t*>(engram_shards_->host_ptr(st));
    tables_[i].total_bytes = wt.byte_size + st.byte_size;
    total_table_bytes_ += tables_[i].total_bytes;
    record_region(wt);
    record_region(st);
  }
  tables_loaded_ = true;

  bool want_prewarm = opts.prewarm_tables;
  bool force_prewarm = opts.force_prewarm;
  int prewarm_threads = opts.prewarm_threads;
  if (const char* env_pw = std::getenv("UMM_DSV41_ENGRAM_PREWARM")) {
    std::string v(env_pw);
    if (v == "0" || v == "false" || v == "off") {
      want_prewarm = false;
      force_prewarm = false;
    } else if (v == "force") {
      want_prewarm = true;
      force_prewarm = true;
    } else if (v == "1" || v == "true" || v == "on") {
      want_prewarm = true;
    }
  }
  if (const char* env_nt = std::getenv("UMM_DSV41_ENGRAM_PREWARM_THREADS")) {
    int parsed = std::atoi(env_nt);
    if (parsed > 0) prewarm_threads = parsed;
  }

  bool did_prewarm = false;
  if (want_prewarm && total_table_bytes_ > 0) {
    const uint64_t avail_bytes = query_host_mem_available_bytes();
    const uint64_t needed_bytes =
        total_table_bytes_ + opts.prewarm_min_headroom_bytes;
    if (force_prewarm || avail_bytes > needed_bytes) {
      const double ms =
          prewarm_host_ram(prewarm_threads, opts.prewarm_chunk_bytes);
      did_prewarm = true;
      if (opts.prewarm_log) {
        const double gb = static_cast<double>(total_table_bytes_) / 1e9;
        const double gbps = (ms > 0.0) ? (gb / (ms * 1e-3)) : 0.0;
        std::fprintf(
            stderr,
            "[dsv41_engram] pre-warmed %.2f GB into host RAM in %.1f ms "
            "(%.2f GB/s, avail=%.1f GiB)\n",
            gb, ms, gbps, static_cast<double>(avail_bytes) / (1024.0 * 1024.0 * 1024.0));
      }
    } else if (opts.prewarm_log) {
      std::fprintf(
          stderr,
          "[dsv41_engram] skipped host-RAM pre-warm (tables=%.1f GiB, "
          "avail=%.1f GiB, headroom=%.1f GiB)\n",
          static_cast<double>(total_table_bytes_) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(avail_bytes) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(opts.prewarm_min_headroom_bytes) /
              (1024.0 * 1024.0 * 1024.0));
    }
  }

  if (!did_prewarm) {
    if (madvise_random_) {
      for (size_t s = 0; s < engram_shards_->shards().size(); ++s) {
        engram_shards_->madvise_shard(static_cast<int>(s), MADV_RANDOM);
      }
    }
#ifdef MADV_HUGEPAGE
    if (madvise_hugepage_) {
      for (size_t s = 0; s < engram_shards_->shards().size(); ++s) {
        engram_shards_->madvise_shard(static_cast<int>(s), MADV_HUGEPAGE);
      }
    }
#endif
  }

  if (opts.mlock_tables) {
    const auto t_ml0 = std::chrono::steady_clock::now();
    size_t mlocked_bytes = 0;
    int mlock_errs = 0;
    int last_errno = 0;
    for (const auto& r : prewarm_regions_) {
      if (::mlock(r.ptr, r.len) == 0) {
        mlocked_bytes += r.len;
      } else {
        ++mlock_errs;
        last_errno = errno;
      }
    }
    const double ml_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ml0)
            .count();
    mlocked_ = (mlock_errs == 0 && mlocked_bytes > 0);
    if (opts.prewarm_log) {
      std::fprintf(
          stderr,
          "[dsv41_engram] mlock %.2f GB in %.1f ms (errs=%d%s%s)\n",
          static_cast<double>(mlocked_bytes) / 1e9, ml_ms, mlock_errs,
          mlock_errs ? ", errno=" : "",
          mlock_errs ? std::strerror(last_errno) : "");
    }
  }
}

double Dsv41EngramEngine::prewarm_host_ram(int num_threads,
                                           size_t chunk_bytes) {
  if (!tables_loaded_) return 0.0;
  const auto t0 = std::chrono::steady_clock::now();

  long ps = ::sysconf(_SC_PAGESIZE);
  const size_t page_size = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  if (chunk_bytes < page_size) chunk_bytes = 32ULL << 20;
  chunk_bytes = ((chunk_bytes + page_size - 1) / page_size) * page_size;

  int n_threads = num_threads;
  if (n_threads <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    n_threads =
        std::min<int>(32, std::max<int>(8, static_cast<int>(hw ? hw : 8)));
  }

  // Enable sequential kernel readahead across the mapped shards while warming.
  if (engram_shards_) {
    for (size_t s = 0; s < engram_shards_->shards().size(); ++s) {
      engram_shards_->madvise_shard(static_cast<int>(s), MADV_SEQUENTIAL);
#ifdef POSIX_FADV_SEQUENTIAL
      const int fd = engram_shards_->shards()[s].fd;
      if (fd >= 0) {
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
      }
#endif
    }
  }

  struct Chunk {
    int fd = -1;
    const uint8_t* ptr = nullptr;
    size_t file_off = 0;
    size_t len = 0;
  };
  std::vector<Chunk> chunks;

  auto append_region_chunks = [&](int fd, const uint8_t* base_ptr,
                                  size_t file_off, size_t len) {
    if (!base_ptr || len == 0) return;
    // Align down to page boundary so every byte in [base_ptr, base_ptr+len)
    // has its containing page touched and PTE populated.
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(base_ptr);
    const size_t align_pad = static_cast<size_t>(raw_addr & (page_size - 1));
    const uint8_t* aligned_ptr = base_ptr - align_pad;
    const size_t aligned_file_off =
        (file_off >= align_pad) ? (file_off - align_pad) : 0;
    const size_t aligned_len = len + align_pad;
    for (size_t off = 0; off < aligned_len; off += chunk_bytes) {
      const size_t clen = std::min(chunk_bytes, aligned_len - off);
      chunks.push_back(Chunk{fd, aligned_ptr + off, aligned_file_off + off, clen});
    }
  };

  if (!prewarm_regions_.empty()) {
    for (const auto& r : prewarm_regions_) {
      append_region_chunks(r.fd, r.ptr, r.file_off, r.len);
    }
  } else {
    for (const auto& tbl : tables_) {
      if (tbl.weight_fp8) {
        append_region_chunks(-1, tbl.weight_fp8, 0,
                             static_cast<size_t>(tbl.num_embeddings) *
                                 static_cast<size_t>(tbl.head_dim));
      }
      if (tbl.scale_ue8m0) {
        append_region_chunks(-1, tbl.scale_ue8m0, 0,
                             static_cast<size_t>(tbl.num_embeddings) *
                                 static_cast<size_t>(tbl.scale_cols));
      }
    }
  }

  n_threads =
      std::max(1, std::min<int>(n_threads, static_cast<int>(chunks.size())));
  std::atomic<size_t> next_chunk{0};
  std::atomic<uint64_t> checksum{0};

  auto worker = [&]() {
    uint64_t acc = 0;
    const size_t step4 = page_size * 4;
    while (true) {
      const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
      if (ci >= chunks.size()) break;
      const Chunk& ch = chunks[ci];
      // Trigger kernel async sequential readahead (up to max_sectors_kb BIOs)
      // without acquiring mmap_sem when fd is available.
#ifdef POSIX_FADV_WILLNEED
      if (ch.fd >= 0) {
        ::posix_fadvise(ch.fd, static_cast<off_t>(ch.file_off),
                        static_cast<off_t>(ch.len), POSIX_FADV_WILLNEED);
      } else {
        ::madvise(const_cast<uint8_t*>(ch.ptr), ch.len, MADV_WILLNEED);
      }
#elif defined(MADV_WILLNEED)
      ::madvise(const_cast<uint8_t*>(ch.ptr), ch.len, MADV_WILLNEED);
#endif
      // Touch 1 byte per page sequentially to wait for page-cache fill and
      // populate every PTE in this process's page tables.
      const uint8_t* p = ch.ptr;
      size_t off = 0;
      for (; off + step4 <= ch.len; off += step4) {
        acc += p[off];
        acc += p[off + page_size];
        acc += p[off + page_size * 2];
        acc += p[off + page_size * 3];
      }
      for (; off < ch.len; off += page_size) {
        acc += p[off];
      }
    }
    checksum.fetch_add(acc, std::memory_order_relaxed);
  };

  if (n_threads == 1) {
    worker();
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      pool.emplace_back(worker);
    }
    for (auto& th : pool) th.join();
  }

  // Switch shards to random access + optional hugepages now that all pages
  // and PTEs are resident, so decode gathers trigger zero wasteful readahead.
  if (engram_shards_) {
    for (size_t s = 0; s < engram_shards_->shards().size(); ++s) {
      if (madvise_random_) {
        engram_shards_->madvise_shard(static_cast<int>(s), MADV_RANDOM);
#ifdef POSIX_FADV_RANDOM
        const int fd = engram_shards_->shards()[s].fd;
        if (fd >= 0) {
          ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
#endif
      }
#ifdef MADV_HUGEPAGE
      if (madvise_hugepage_) {
        engram_shards_->madvise_shard(static_cast<int>(s), MADV_HUGEPAGE);
      }
#endif
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  prewarm_checksum_ = checksum.load(std::memory_order_relaxed);
  prewarm_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
  tables_prewarmed_ = true;
  return prewarm_ms_;
}

Dsv41EngramEngine::~Dsv41EngramEngine() {
  if (mlocked_ && engram_shards_) {
    for (const auto& s : engram_shards_->shards()) {
      if (s.mmap_base) {
        ::munlock(s.mmap_base, s.file_size);
      }
    }
  }
}

void Dsv41EngramEngine::attach_external_table(int engram_layer_idx,
                                              const uint8_t* weight_fp8,
                                              const uint8_t* scale_ue8m0,
                                              int64_t num_embeddings) {
  auto& tbl = tables_.at(static_cast<size_t>(engram_layer_idx));
  tbl.weight_fp8 = weight_fp8;
  tbl.scale_ue8m0 = scale_ue8m0;
  tbl.num_embeddings = num_embeddings;
  tbl.total_bytes = static_cast<size_t>(num_embeddings) *
                    static_cast<size_t>(tbl.head_dim + tbl.scale_cols);
  tables_loaded_ = true;
}

void Dsv41EngramEngine::lookup_bf16(int engram_layer_idx,
                                    const int64_t* hash_ids, int num_tokens,
                                    uint16_t* out_bf16,
                                    bool strided_by_all_layers) const {
  const auto& tbl = tables_.at(static_cast<size_t>(engram_layer_idx));
  if (!tbl.weight_fp8 || !tbl.scale_ue8m0) {
    throw std::runtime_error("Engram table not loaded");
  }
  if (num_tokens <= 0) return;

  const int n_layers = static_cast<int>(tables_.size());
  const int n_cols = layout_.n_hash_cols;
  const int hd = tbl.head_dim;         // 256
  const int sc_cols = tbl.scale_cols;  // 8
  const size_t token_stride =
      static_cast<size_t>(strided_by_all_layers ? n_layers * n_cols : n_cols);
  const size_t layer_off =
      strided_by_all_layers
          ? static_cast<size_t>(engram_layer_idx) * static_cast<size_t>(n_cols)
          : 0;

  // L1-resident packed LUT for scalar fallback (low 16b = BF16 base,
  // high 16b = shift mask 0x0000 for +-0/NaN else 0xFFFF).
  static const std::array<uint32_t, 256> kFp8Bf16Packed = []() {
    std::array<uint32_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      const uint16_t base =
          float_to_bf16_bits(fp8_e4m3_to_float(static_cast<uint8_t>(i)));
      const bool keep_fixed =
          (i == 0x00 || i == 0x80 || i == 0x7F || i == 0xFF);
      const uint32_t mask = keep_fixed ? 0x0000u : 0xFFFFu;
      lut[static_cast<size_t>(i)] = static_cast<uint32_t>(base) | (mask << 16);
    }
    return lut;
  }();
  static const std::array<float, 256> kFp8Lut = []() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      lut[static_cast<size_t>(i)] = fp8_e4m3_to_float(static_cast<uint8_t>(i));
    }
    return lut;
  }();
  static const std::array<float, 256> kUe8m0Lut = []() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      lut[static_cast<size_t>(i)] = ue8m0_to_float(static_cast<uint8_t>(i));
    }
    return lut;
  }();

#if DSV41_ENGRAM_X86_SIMD
  const SimdTier simd_tier = detect_simd_tier();
#endif

  constexpr int kPrefetchAhead = 6;
  const int total_rows = num_tokens * n_cols;
  auto row_id_at = [&](int linear_idx) -> int64_t {
    const int t = linear_idx / n_cols;
    const int c = linear_idx - t * n_cols;
    return hash_ids[static_cast<size_t>(t) * token_stride + layer_off +
                    static_cast<size_t>(c)];
  };

  // Prime DRAM prefetch pipeline across the first kPrefetchAhead random rows.
  const int prime = std::min(kPrefetchAhead, total_rows);
  for (int p = 0; p < prime; ++p) {
    prefetch_engram_row(tbl, row_id_at(p));
  }

  int linear = 0;
  for (int t = 0; t < num_tokens; ++t) {
    const int64_t* row_ids =
        hash_ids + static_cast<size_t>(t) * token_stride + layer_off;
    uint16_t* dst_tok =
        out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(n_cols * hd);
    for (int c = 0; c < n_cols; ++c, ++linear) {
      if (linear + kPrefetchAhead < total_rows) {
        prefetch_engram_row(tbl, row_id_at(linear + kPrefetchAhead));
      }
      const int64_t idx = row_ids[c];
      if (idx < 0 || idx >= tbl.num_embeddings) {
        throw std::out_of_range("Engram hash index out of table bounds");
      }
      const uint8_t* wp =
          tbl.weight_fp8 + static_cast<size_t>(idx) * static_cast<size_t>(hd);
      const uint8_t* sp =
          tbl.scale_ue8m0 +
          static_cast<size_t>(idx) * static_cast<size_t>(sc_cols);
      uint16_t* dst = dst_tok + static_cast<size_t>(c * hd);
#if DSV41_ENGRAM_X86_SIMD
      if (simd_tier == SimdTier::Avx512Bw) {
        dequant_mxfp8_row_bf16_avx512bw(wp, sp, sc_cols, dst, kFp8Lut,
                                        kUe8m0Lut);
        continue;
      }
      if (simd_tier == SimdTier::Avx2) {
        dequant_mxfp8_row_bf16_avx2(wp, sp, sc_cols, dst, kFp8Lut, kUe8m0Lut);
        continue;
      }
#endif
      for (int b = 0; b < sc_cols; ++b) {
        const uint8_t sc_byte = sp[b];
        const uint8_t* wblk = wp + b * 32;
        uint16_t* dblk = dst + b * 32;
        if (sc_byte >= 10u && sc_byte <= 246u) {
          const uint16_t exp_delta = static_cast<uint16_t>(
              (static_cast<int>(sc_byte) - 127) << 7);
          for (int j = 0; j < 32; ++j) {
            const uint32_t ent = kFp8Bf16Packed[wblk[j]];
            const uint16_t base = static_cast<uint16_t>(ent);
            const uint16_t mask = static_cast<uint16_t>(ent >> 16);
            dblk[j] = static_cast<uint16_t>(base + (exp_delta & mask));
          }
        } else {
          const float sc = kUe8m0Lut[sc_byte];
          for (int j = 0; j < 32; ++j) {
            dblk[j] = float_to_bf16_bits(kFp8Lut[wblk[j]] * sc);
          }
        }
      }
    }
  }
}

void Dsv41EngramEngine::lookup_fp32(int engram_layer_idx,
                                    const int64_t* hash_ids, int num_tokens,
                                    float* out_fp32,
                                    bool strided_by_all_layers) const {
  const auto& tbl = tables_.at(static_cast<size_t>(engram_layer_idx));
  if (!tbl.weight_fp8 || !tbl.scale_ue8m0) {
    throw std::runtime_error("Engram table not loaded");
  }
  if (num_tokens <= 0) return;

  const int n_layers = static_cast<int>(tables_.size());
  const int n_cols = layout_.n_hash_cols;
  const int hd = tbl.head_dim;
  const int sc_cols = tbl.scale_cols;
  const size_t token_stride =
      static_cast<size_t>(strided_by_all_layers ? n_layers * n_cols : n_cols);
  const size_t layer_off =
      strided_by_all_layers
          ? static_cast<size_t>(engram_layer_idx) * static_cast<size_t>(n_cols)
          : 0;

  constexpr int kPrefetchAhead = 4;
  const int total_rows = num_tokens * n_cols;
  auto row_id_at = [&](int linear_idx) -> int64_t {
    const int t = linear_idx / n_cols;
    const int c = linear_idx - t * n_cols;
    return hash_ids[static_cast<size_t>(t) * token_stride + layer_off +
                    static_cast<size_t>(c)];
  };
  for (int p = 0; p < std::min(kPrefetchAhead, total_rows); ++p) {
    prefetch_engram_row(tbl, row_id_at(p));
  }

  int linear = 0;
  for (int t = 0; t < num_tokens; ++t) {
    const int64_t* row_ids =
        hash_ids + static_cast<size_t>(t) * token_stride + layer_off;
    float* dst_tok =
        out_fp32 + static_cast<size_t>(t) * static_cast<size_t>(n_cols * hd);
    for (int c = 0; c < n_cols; ++c, ++linear) {
      if (linear + kPrefetchAhead < total_rows) {
        prefetch_engram_row(tbl, row_id_at(linear + kPrefetchAhead));
      }
      const int64_t idx = row_ids[c];
      if (idx < 0 || idx >= tbl.num_embeddings) {
        throw std::out_of_range("Engram hash index out of table bounds");
      }
      const uint8_t* wp =
          tbl.weight_fp8 + static_cast<size_t>(idx) * static_cast<size_t>(hd);
      const uint8_t* sp =
          tbl.scale_ue8m0 +
          static_cast<size_t>(idx) * static_cast<size_t>(sc_cols);
      float* dst = dst_tok + static_cast<size_t>(c * hd);
      for (int b = 0; b < sc_cols; ++b) {
        dequant_mxfp8_block32(wp + b * 32, sp[b], dst + b * 32);
      }
    }
  }
}

void Dsv41EngramEngine::lookup_raw_mxfp8(int engram_layer_idx,
                                         const int64_t* hash_ids,
                                         int num_tokens, uint8_t* out_fp8,
                                         uint8_t* out_scale,
                                         bool strided_by_all_layers) const {
  const auto& tbl = tables_.at(static_cast<size_t>(engram_layer_idx));
  if (!tbl.weight_fp8 || !tbl.scale_ue8m0) {
    throw std::runtime_error("Engram table not loaded");
  }
  if (num_tokens <= 0) return;

  const int n_layers = static_cast<int>(tables_.size());
  const int n_cols = layout_.n_hash_cols;
  const int hd = tbl.head_dim;
  const int sc_cols = tbl.scale_cols;
  const size_t token_stride =
      static_cast<size_t>(strided_by_all_layers ? n_layers * n_cols : n_cols);
  const size_t layer_off =
      strided_by_all_layers
          ? static_cast<size_t>(engram_layer_idx) * static_cast<size_t>(n_cols)
          : 0;

  constexpr int kPrefetchAhead = 4;
  const int total_rows = num_tokens * n_cols;
  auto row_id_at = [&](int linear_idx) -> int64_t {
    const int t = linear_idx / n_cols;
    const int c = linear_idx - t * n_cols;
    return hash_ids[static_cast<size_t>(t) * token_stride + layer_off +
                    static_cast<size_t>(c)];
  };
  for (int p = 0; p < std::min(kPrefetchAhead, total_rows); ++p) {
    prefetch_engram_row(tbl, row_id_at(p));
  }

  int linear = 0;
  for (int t = 0; t < num_tokens; ++t) {
    const int64_t* row_ids =
        hash_ids + static_cast<size_t>(t) * token_stride + layer_off;
    uint8_t* dst_w =
        out_fp8 + static_cast<size_t>(t) * static_cast<size_t>(n_cols * hd);
    uint8_t* dst_s = out_scale + static_cast<size_t>(t) *
                                     static_cast<size_t>(n_cols * sc_cols);
    for (int c = 0; c < n_cols; ++c, ++linear) {
      if (linear + kPrefetchAhead < total_rows) {
        prefetch_engram_row(tbl, row_id_at(linear + kPrefetchAhead));
      }
      const int64_t idx = row_ids[c];
      if (idx < 0 || idx >= tbl.num_embeddings) {
        throw std::out_of_range("Engram hash index out of table bounds");
      }
      std::memcpy(dst_w + static_cast<size_t>(c * hd),
                  tbl.weight_fp8 +
                      static_cast<size_t>(idx) * static_cast<size_t>(hd),
                  static_cast<size_t>(hd));
      std::memcpy(dst_s + static_cast<size_t>(c * sc_cols),
                  tbl.scale_ue8m0 +
                      static_cast<size_t>(idx) * static_cast<size_t>(sc_cols),
                  static_cast<size_t>(sc_cols));
    }
  }
}

}  // namespace umminfer::deepseek_v41
