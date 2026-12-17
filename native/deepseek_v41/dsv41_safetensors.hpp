// SPDX-License-Identifier: Apache-2.0
// Fast parallel multi-shard safetensors reader for DeepSeek-V4.1-Flash (48 shards,
// 96,085 tensors). Supports BF16, F16, F32, F64, F8_E4M3, F8_E8M0 (UE8M0 scales),
// I8/U8 (packed MXFP4 float4_e2m1fn_x2 / scales) via mmap or pread with TP=4
// rank slicing and exact host scalar dequantization helpers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace umminfer::deepseek_v41 {

enum class Dsv41DType : uint8_t {
  BF16,
  F16,
  F32,
  F64,
  F8_E4M3,
  F8_E8M0,
  I8,
  U8,
  I32,
  I64,
  U32,
  U64,
  BOOL,
};

inline Dsv41DType parse_dtype(std::string_view s) {
  if (s == "BF16") return Dsv41DType::BF16;
  if (s == "F16") return Dsv41DType::F16;
  if (s == "F32") return Dsv41DType::F32;
  if (s == "F64") return Dsv41DType::F64;
  if (s == "F8_E4M3") return Dsv41DType::F8_E4M3;
  if (s == "F8_E8M0") return Dsv41DType::F8_E8M0;
  if (s == "I8") return Dsv41DType::I8;
  if (s == "U8") return Dsv41DType::U8;
  if (s == "I32") return Dsv41DType::I32;
  if (s == "I64") return Dsv41DType::I64;
  if (s == "U32") return Dsv41DType::U32;
  if (s == "U64") return Dsv41DType::U64;
  if (s == "BOOL") return Dsv41DType::BOOL;
  return Dsv41DType::U8;  // unreachable when validated by parse_dtype_checked
}

Dsv41DType parse_dtype_checked(std::string_view s);
const char* dtype_name(Dsv41DType dt);
size_t dtype_elem_bytes(Dsv41DType dt);

// ---- Bit-exact host scalar conversions (BF16 / UE8M0 / FP8 E4M3FN / MXFP4) --

inline float bf16_bits_to_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t float_to_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
  }
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;  // round-to-nearest-even
  return static_cast<uint16_t>(u >> 16);
}

// IEEE OCP float8_e8m0fnu:
//   0      -> 2^-127 (FP32 subnormal 0x00400000)
//   1..254 -> 2^(s - 127) (FP32 normal (s << 23))
//   255    -> NaN
inline float ue8m0_to_float(uint8_t s) {
  uint32_t bits;
  if (s == 0) {
    bits = 0x00400000u;
  } else if (s == 255) {
    bits = 0x7FC00001u;
  } else {
    bits = static_cast<uint32_t>(s) << 23;
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// IEEE OCP float8_e4m3fn (bias=7, no inf, 0x7F/0xFF=NaN, max=448.0).
inline float fp8_e4m3_to_float(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  if (exp == 0xFu && mant == 0x7u) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  float val;
  if (exp == 0) {
    // subnormal: (-1)^s * 2^-6 * (mant / 8) = mant * 2^-9
    val = static_cast<float>(mant) * (1.0f / 512.0f);
  } else {
    // normal: 2^(exp - 7) * (1 + mant/8)
    uint32_t fp32_exp = (exp - 7u + 127u) & 0xFFu;
    uint32_t bits = (fp32_exp << 23) | (mant << 20);
    std::memcpy(&val, &bits, sizeof(val));
  }
  return sign ? -val : val;
}

// OCP MXFP4 float4_e2m1fn nibble (bits [3]=sign, [2:0]=magnitude code).
inline float fp4_e2m1_to_float(uint8_t nibble) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0xFu];
}

// Dequantize one 32-element MXFP8 block (F8_E4M3 + UE8M0 scale).
inline void dequant_mxfp8_block32(const uint8_t* w32, uint8_t scale_ue8m0,
                                  float* out32) {
  const float sc = ue8m0_to_float(scale_ue8m0);
  for (int i = 0; i < 32; ++i) {
    out32[i] = fp8_e4m3_to_float(w32[i]) * sc;
  }
}

// Dequantize one 32-element MXFP4 block (16 packed bytes + UE8M0 scale).
// Low nibble = even element, high nibble = odd element.
inline void dequant_mxfp4_block32(const uint8_t* w16, uint8_t scale_ue8m0,
                                  float* out32) {
  const float sc = ue8m0_to_float(scale_ue8m0);
  for (int i = 0; i < 16; ++i) {
    const uint8_t byte = w16[i];
    out32[2 * i] = fp4_e2m1_to_float(byte & 0xFu) * sc;
    out32[2 * i + 1] = fp4_e2m1_to_float(byte >> 4) * sc;
  }
}

// ---- Sharded safetensors metadata & TP slicing ------------------------------

struct StTensor {
  Dsv41DType dtype = Dsv41DType::BF16;
  std::string dtype_str;
  std::vector<size_t> shape;  // row-major
  int shard_idx = 0;          // index into Dsv41Safetensors::shards()
  size_t byte_offset = 0;     // relative to shard's data_region
  size_t byte_size = 0;

  size_t numel() const {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    return n;
  }
  size_t elem_bytes() const { return dtype_elem_bytes(dtype); }
};

struct ShardHandle {
  std::string filename;
  std::string full_path;
  int fd = -1;
  size_t file_size = 0;
  size_t data_region = 0;       // 8 + header_len
  const uint8_t* mmap_base = nullptr;  // null when use_mmap == false
  size_t tensor_count = 0;
};

struct SafetensorsOpenOptions {
  bool use_mmap = true;
  bool madvise_random = false;
  bool allow_missing_shards = false;
  int num_threads = 0;  // 0 => auto hardware_concurrency
  // Optional filter: if non-empty, only open shards matching these filenames
  // (e.g., "model-00001-of-00048.safetensors").
  std::vector<std::string> only_shard_files;
};

enum class ShardAxis : uint8_t {
  Replicated,     // copy full tensor
  RowDim0,        // shard along dim 0: [D0 / tp, D1, ...]
  ColDim1,        // shard along dim 1 (last dim of 2D): [D0, D1 / tp]
  GroupedRowDim0, // [groups * per_group, ...] -> shard per_group within each group
};

struct TpSliceSpec {
  ShardAxis axis = ShardAxis::Replicated;
  int tp_rank = 0;
  int tp_size = 1;
  int groups = 1;  // only used by GroupedRowDim0

  static TpSliceSpec replicated() { return {ShardAxis::Replicated, 0, 1, 1}; }
  static TpSliceSpec row(int rank, int world) {
    return {ShardAxis::RowDim0, rank, world, 1};
  }
  static TpSliceSpec col(int rank, int world) {
    return {ShardAxis::ColDim1, rank, world, 1};
  }
  static TpSliceSpec grouped_row(int rank, int world, int g) {
    return {ShardAxis::GroupedRowDim0, rank, world, g};
  }
};

struct SafetensorsStats {
  size_t num_shards_opened = 0;
  size_t num_shards_skipped = 0;
  size_t num_tensors = 0;
  size_t total_file_bytes = 0;
  double open_ms = 0.0;
};

class Dsv41Safetensors {
 public:
  explicit Dsv41Safetensors(const std::string& model_dir,
                            const SafetensorsOpenOptions& opts = {});
  ~Dsv41Safetensors();
  Dsv41Safetensors(const Dsv41Safetensors&) = delete;
  Dsv41Safetensors& operator=(const Dsv41Safetensors&) = delete;

  bool contains(std::string_view name) const;
  const StTensor& info(std::string_view name) const;

  // Direct pointer inside mmap'd shard (throws if shard was opened with use_mmap=false).
  const void* host_ptr(const StTensor& t) const;
  const void* host_ptr(std::string_view name) const {
    return host_ptr(info(name));
  }

  // Thread-safe pread of [rel_offset, rel_offset + nbytes) within tensor t.
  void pread_bytes(const StTensor& t, size_t rel_offset, size_t nbytes,
                   void* dst) const;

  // Read full tensor bytes into dst (mmap memcpy or pread when prefer_pread || !use_mmap).
  void read_tensor(const StTensor& t, void* dst, size_t dst_bytes,
                   bool prefer_pread = false) const;
  void read_tensor(std::string_view name, void* dst, size_t dst_bytes,
                   bool prefer_pread = false) const {
    read_tensor(info(name), dst, dst_bytes, prefer_pread);
  }

  // Read contiguous row range [start_row, start_row + num_rows) of a >=1D tensor.
  void read_rows(const StTensor& t, size_t start_row, size_t num_rows,
                 void* dst, size_t dst_bytes, bool prefer_pread = false) const;

  // Compute post-slice shape and byte count for TP sharding.
  static std::vector<size_t> sliced_shape(const StTensor& t,
                                          const TpSliceSpec& spec);
  static size_t sliced_bytes(const StTensor& t, const TpSliceSpec& spec);

  // Read a TP rank slice into dst. Supports Replicated, RowDim0, ColDim1, GroupedRowDim0.
  void read_tensor_tp_slice(const StTensor& t, const TpSliceSpec& spec,
                            void* dst, size_t dst_bytes,
                            bool prefer_pread = false) const;
  void read_tensor_tp_slice(std::string_view name, const TpSliceSpec& spec,
                            void* dst, size_t dst_bytes,
                            bool prefer_pread = false) const {
    read_tensor_tp_slice(info(name), spec, dst, dst_bytes, prefer_pread);
  }

  // Issue madvise on an mmap'd shard (no-op if !use_mmap). Returns 0 on success.
  int madvise_shard(int shard_idx, int advice) const;

  const std::vector<ShardHandle>& shards() const { return shards_; }
  const std::unordered_map<std::string, StTensor>& tensors() const {
    return tensors_;
  }
  const SafetensorsStats& stats() const { return stats_; }

 private:
  struct ParsedShard {
    ShardHandle handle;
    std::vector<std::pair<std::string, StTensor>> entries;
  };

  static ParsedShard open_and_parse_shard(const std::string& filename,
                                          const std::string& full_path,
                                          int shard_idx,
                                          const SafetensorsOpenOptions& opts);

  std::vector<ShardHandle> shards_;
  std::unordered_map<std::string, StTensor> tensors_;
  SafetensorsStats stats_;
};

}  // namespace umminfer::deepseek_v41
