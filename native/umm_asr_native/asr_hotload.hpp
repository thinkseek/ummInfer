// SPDX-License-Identifier: Apache-2.0
//
// Self-contained P3b CUDA Driver API (.cubin / PTX) hot-loader for Qwen3-ASR.
// Loads compiled .cubin modules via dlopen("libcuda.so.1") without introducing
// a link-time dependency on -lcuda or breaking host-only builds/tests.
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace umminfer::native {

using AsrCuModuleHandle = void*;
using AsrCuFunctionHandle = void*;

namespace asr_hotload_detail {

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline void sha256_compress(uint32_t state[8],
                            const uint8_t block[64]) noexcept {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
           (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
           (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
           static_cast<uint32_t>(block[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 =
        rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 =
        rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

inline std::string normalize_hex(const std::string& hex) {
  std::string out;
  out.reserve(hex.size());
  for (unsigned char c : hex) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

using FnCuModuleLoadData = int (*)(void**, const void*);
using FnCuModuleUnload = int (*)(void*);
using FnCuModuleGetFunction = int (*)(void**, void*, const char*);
using FnCuLaunchKernel = int (*)(void*, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, void*, void**,
                                 void**);
using FnCuGetErrorString = int (*)(int, const char**);

struct DriverTable {
  void* lib = nullptr;
  FnCuModuleLoadData cuModuleLoadData = nullptr;
  FnCuModuleUnload cuModuleUnload = nullptr;
  FnCuModuleGetFunction cuModuleGetFunction = nullptr;
  FnCuLaunchKernel cuLaunchKernel = nullptr;
  FnCuGetErrorString cuGetErrorString = nullptr;
  std::string load_error;
  bool ok = false;
};

inline const DriverTable& driver_table() {
  static DriverTable tbl;
  static std::once_flag once;
  std::call_once(once, [] {
#if defined(__linux__)
    tbl.lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!tbl.lib) tbl.lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!tbl.lib) {
      const char* err = dlerror();
      tbl.load_error = std::string("failed to dlopen libcuda.so.1: ") +
                       (err ? err : "unknown error");
      return;
    }
    tbl.cuModuleLoadData = reinterpret_cast<FnCuModuleLoadData>(
        dlsym(tbl.lib, "cuModuleLoadData"));
    tbl.cuModuleUnload = reinterpret_cast<FnCuModuleUnload>(
        dlsym(tbl.lib, "cuModuleUnload"));
    tbl.cuModuleGetFunction = reinterpret_cast<FnCuModuleGetFunction>(
        dlsym(tbl.lib, "cuModuleGetFunction"));
    tbl.cuLaunchKernel = reinterpret_cast<FnCuLaunchKernel>(
        dlsym(tbl.lib, "cuLaunchKernel"));
    tbl.cuGetErrorString = reinterpret_cast<FnCuGetErrorString>(
        dlsym(tbl.lib, "cuGetErrorString"));
    if (!tbl.cuModuleLoadData || !tbl.cuModuleUnload ||
        !tbl.cuModuleGetFunction || !tbl.cuLaunchKernel) {
      tbl.load_error = "libcuda.so.1 missing required driver API symbols";
      return;
    }
    tbl.ok = true;
#else
    tbl.load_error = "CUDA Driver API (libcuda.so.1) unavailable on this OS";
#endif
  });
  return tbl;
}

inline std::string format_cu_error(const DriverTable& tbl, const char* op,
                                   int rc) {
  const char* msg = nullptr;
  if (tbl.cuGetErrorString) (void)tbl.cuGetErrorString(rc, &msg);
  return std::string(op) + " failed (CUresult=" + std::to_string(rc) +
         (msg ? std::string(": ") + msg : "") + ")";
}

}  // namespace asr_hotload_detail

inline std::string asr_cubin_sha256_hex(const uint8_t* data, size_t len) {
  uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  size_t off = 0;
  while (off + 64 <= len) {
    asr_hotload_detail::sha256_compress(state, data + off);
    off += 64;
  }
  uint8_t tail[128];
  std::memset(tail, 0, sizeof(tail));
  const size_t rem = len - off;
  if (rem > 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80u;
  const size_t pad_blocks = (rem >= 56) ? 2 : 1;
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  const size_t len_off = pad_blocks * 64 - 8;
  for (int i = 0; i < 8; ++i) {
    tail[len_off + i] =
        static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
  }
  asr_hotload_detail::sha256_compress(state, tail);
  if (pad_blocks == 2) asr_hotload_detail::sha256_compress(state, tail + 64);

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[static_cast<size_t>(i * 8 + j)] =
          kHex[(state[i] >> (28 - 4 * j)) & 0xfu];
    }
  }
  return out;
}

inline std::string asr_cubin_sha256_hex(const std::string& bytes) {
  return asr_cubin_sha256_hex(reinterpret_cast<const uint8_t*>(bytes.data()),
                              bytes.size());
}

// Move-only RAII wrapper around a dynamically loaded CUmodule.
class AsrHotCubinModule {
 public:
  AsrHotCubinModule() noexcept = default;
  ~AsrHotCubinModule() { unload(); }

  AsrHotCubinModule(const AsrHotCubinModule&) = delete;
  AsrHotCubinModule& operator=(const AsrHotCubinModule&) = delete;

  AsrHotCubinModule(AsrHotCubinModule&& other) noexcept
      : module_(other.module_),
        sha256_(std::move(other.sha256_)),
        source_path_(std::move(other.source_path_)),
        image_bytes_(other.image_bytes_),
        symbols_(std::move(other.symbols_)) {
    other.module_ = nullptr;
    other.image_bytes_ = 0;
  }

  AsrHotCubinModule& operator=(AsrHotCubinModule&& other) noexcept {
    if (this != &other) {
      unload();
      module_ = other.module_;
      sha256_ = std::move(other.sha256_);
      source_path_ = std::move(other.source_path_);
      image_bytes_ = other.image_bytes_;
      symbols_ = std::move(other.symbols_);
      other.module_ = nullptr;
      other.image_bytes_ = 0;
    }
    return *this;
  }

  bool load_from_file(const std::string& path,
                      const std::vector<std::string>& required_symbols,
                      const std::string& expected_sha256, std::string& error) {
    if (path.empty()) {
      error = "cubin path is empty";
      return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      error = "failed to open cubin file: " + path;
      return false;
    }
    const std::streamsize size = in.tellg();
    if (size <= 0) {
      error = "cubin file is empty: " + path;
      return false;
    }
    in.seekg(0, std::ios::beg);
    std::string bytes(static_cast<size_t>(size), '\0');
    if (!in.read(bytes.data(), size)) {
      error = "failed to read cubin file: " + path;
      return false;
    }
    return load_from_bytes(bytes, required_symbols, expected_sha256, error,
                           path);
  }

  bool load_from_bytes(const std::string& image_bytes,
                       const std::vector<std::string>& required_symbols,
                       const std::string& expected_sha256, std::string& error,
                       const std::string& source_label = "<memory>") {
    if (image_bytes.empty()) {
      error = "cubin image is empty";
      return false;
    }
    if (required_symbols.empty()) {
      error = "required_symbols must not be empty";
      return false;
    }
    const std::string actual_sha = asr_cubin_sha256_hex(image_bytes);
    if (!expected_sha256.empty()) {
      const std::string want =
          asr_hotload_detail::normalize_hex(expected_sha256);
      if (want.size() != 64 || actual_sha != want) {
        error =
            "cubin sha256 mismatch: expected " + want + ", got " + actual_sha;
        return false;
      }
    }
    const auto& tbl = asr_hotload_detail::driver_table();
    if (!tbl.ok) {
      error = tbl.load_error;
      return false;
    }
    std::string padded = image_bytes;
    padded.push_back('\0');

    AsrCuModuleHandle mod = nullptr;
    const int rc = tbl.cuModuleLoadData(&mod, padded.data());
    if (rc != 0 || mod == nullptr) {
      error = asr_hotload_detail::format_cu_error(tbl, "cuModuleLoadData", rc);
      return false;
    }

    std::unordered_map<std::string, AsrCuFunctionHandle> resolved;
    resolved.reserve(required_symbols.size());
    for (const std::string& name : required_symbols) {
      AsrCuFunctionHandle fn = nullptr;
      const int grc = tbl.cuModuleGetFunction(&fn, mod, name.c_str());
      if (grc != 0 || fn == nullptr) {
        (void)tbl.cuModuleUnload(mod);
        error = asr_hotload_detail::format_cu_error(tbl, "cuModuleGetFunction",
                                                    grc) +
                " [" + name + "]";
        return false;
      }
      resolved.emplace(name, fn);
    }

    unload();
    module_ = mod;
    sha256_ = actual_sha;
    source_path_ = source_label;
    image_bytes_ = image_bytes.size();
    symbols_ = std::move(resolved);
    error.clear();
    return true;
  }

  void unload() noexcept {
    if (module_ != nullptr) {
      const auto& tbl = asr_hotload_detail::driver_table();
      if (tbl.ok && tbl.cuModuleUnload) (void)tbl.cuModuleUnload(module_);
      module_ = nullptr;
    }
    symbols_.clear();
    sha256_.clear();
    source_path_.clear();
    image_bytes_ = 0;
  }

  bool loaded() const noexcept { return module_ != nullptr; }
  const std::string& sha256() const noexcept { return sha256_; }
  const std::string& source_path() const noexcept { return source_path_; }
  size_t image_bytes() const noexcept { return image_bytes_; }
  size_t symbol_count() const noexcept { return symbols_.size(); }

  AsrCuFunctionHandle find_symbol(const std::string& name) const noexcept {
    const auto it = symbols_.find(name);
    return it == symbols_.end() ? nullptr : it->second;
  }

  static bool launch(AsrCuFunctionHandle fn, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint32_t block_x, uint32_t block_y,
                     uint32_t block_z, uint32_t shared_mem_bytes,
                     void* cuda_stream, void** kernel_params,
                     std::string* error = nullptr) {
    if (!fn) {
      if (error) {
        *error = "AsrHotCubinModule::launch called with null CUfunction";
      }
      return false;
    }
    const auto& tbl = asr_hotload_detail::driver_table();
    if (!tbl.ok) {
      if (error) *error = tbl.load_error;
      return false;
    }
    const int rc = tbl.cuLaunchKernel(fn, grid_x, grid_y, grid_z, block_x,
                                      block_y, block_z, shared_mem_bytes,
                                      cuda_stream, kernel_params, nullptr);
    if (rc != 0 && error) {
      *error = asr_hotload_detail::format_cu_error(tbl, "cuLaunchKernel", rc);
    }
    return rc == 0;
  }

 private:
  AsrCuModuleHandle module_ = nullptr;
  std::string sha256_;
  std::string source_path_;
  size_t image_bytes_ = 0;
  std::unordered_map<std::string, AsrCuFunctionHandle> symbols_;
};

// Hot-dispatch table for Qwen3-ASR decode kernels loaded from a .cubin.
struct AsrHotKernelTable {
  AsrCuFunctionHandle rms_norm_2048_to_f16_scaled = nullptr;
  AsrCuFunctionHandle rms_norm_to_f16_scaled = nullptr;
  AsrCuFunctionHandle rms_norm_2048_bf16 = nullptr;
  AsrCuFunctionHandle gemv_fp8_qkv_m1 = nullptr;
  AsrCuFunctionHandle gemv_fp8_add_residual_m1 = nullptr;
  AsrCuFunctionHandle gemv_fp8_swiglu_m1 = nullptr;
  AsrCuFunctionHandle gemv_fp8_argmax_stage1 = nullptr;
  AsrCuFunctionHandle gqa_decode_splitkv_gqa2_128 = nullptr;
  AsrCuFunctionHandle gqa_decode_splitkv_1head_128 = nullptr;
  AsrCuFunctionHandle gqa_decode_splitkv_reduce_to_f16_scaled_128 = nullptr;
  AsrCuFunctionHandle gqa_decode_splitkv_reduce_128 = nullptr;
};

inline std::vector<std::string> asr_required_hot_kernel_symbols() {
  return {
      "asr_hot_rms_norm_2048_to_f16_scaled",
      "asr_hot_rms_norm_to_f16_scaled",
      "asr_hot_rms_norm_2048_bf16",
      "asr_hot_gemv_fp8_qkv_m1",
      "asr_hot_gemv_fp8_add_residual_m1",
      "asr_hot_gemv_fp8_swiglu_m1",
      "asr_hot_gemv_fp8_argmax_stage1",
      "asr_hot_gqa_decode_splitkv_gqa2_128",
      "asr_hot_gqa_decode_splitkv_1head_128",
      "asr_hot_gqa_decode_splitkv_reduce_to_f16_scaled_128",
      "asr_hot_gqa_decode_splitkv_reduce_128",
  };
}

inline AsrHotKernelTable asr_bind_hot_kernel_table(
    const AsrHotCubinModule& mod) {
  AsrHotKernelTable tbl{};
  tbl.rms_norm_2048_to_f16_scaled =
      mod.find_symbol("asr_hot_rms_norm_2048_to_f16_scaled");
  tbl.rms_norm_to_f16_scaled =
      mod.find_symbol("asr_hot_rms_norm_to_f16_scaled");
  tbl.rms_norm_2048_bf16 = mod.find_symbol("asr_hot_rms_norm_2048_bf16");
  tbl.gemv_fp8_qkv_m1 = mod.find_symbol("asr_hot_gemv_fp8_qkv_m1");
  tbl.gemv_fp8_add_residual_m1 =
      mod.find_symbol("asr_hot_gemv_fp8_add_residual_m1");
  tbl.gemv_fp8_swiglu_m1 = mod.find_symbol("asr_hot_gemv_fp8_swiglu_m1");
  tbl.gemv_fp8_argmax_stage1 =
      mod.find_symbol("asr_hot_gemv_fp8_argmax_stage1");
  tbl.gqa_decode_splitkv_gqa2_128 =
      mod.find_symbol("asr_hot_gqa_decode_splitkv_gqa2_128");
  tbl.gqa_decode_splitkv_1head_128 =
      mod.find_symbol("asr_hot_gqa_decode_splitkv_1head_128");
  tbl.gqa_decode_splitkv_reduce_to_f16_scaled_128 =
      mod.find_symbol("asr_hot_gqa_decode_splitkv_reduce_to_f16_scaled_128");
  tbl.gqa_decode_splitkv_reduce_128 =
      mod.find_symbol("asr_hot_gqa_decode_splitkv_reduce_128");
  return tbl;
}

}  // namespace umminfer::native
