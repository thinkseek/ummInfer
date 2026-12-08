// SPDX-License-Identifier: Apache-2.0
//
// Universal P3b Native CUDA Kernel Hot-Loader (CUDA Driver API via dlopen).
//
// Loads compiled .cubin / PTX modules at runtime via libcuda.so.1 without
// introducing any link-time dependency on -lcuda (so host-only CPU unit tests
// build and pass with a plain C++20 compiler).
//
// Safe lifecycle contract (docs/hot-reload-architecture.md section 3.3):
//   1. Caller drains in-flight GPU work and calls cudaStreamSynchronize.
//   2. Caller loads candidate HotKernelModule (validating SHA-256 + every
//      required extern "C" kernel symbol BEFORE mutating live dispatch).
//   3. Caller destroys all captured cudaGraphExec_t instances referencing
//      the previous CUmodule and bumps logic_generation (O(1) CudaGraphGuard).
//   4. Caller swaps the active dispatch table atomically, then unloads the
//      previous HotKernelModule (cuModuleUnload).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::native_common {

// Opaque CUDA Driver API handles (matching CUmodule / CUfunction / CUstream).
using CuModuleHandle = void*;
using CuFunctionHandle = void*;

// Pure C++20 SHA-256 hex digest (lowercase 64 chars) with zero OpenSSL dep.
std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_hex(const std::string& bytes);

// Dynamic loader for libcuda.so.1 driver symbols (thread-safe singleton).
class CudaDriverApi {
 public:
  static bool available(std::string* error = nullptr);

  static int module_load_data(CuModuleHandle* out, const void* image,
                              std::string* error = nullptr);
  static int module_unload(CuModuleHandle mod);
  static int module_get_function(CuFunctionHandle* out, CuModuleHandle mod,
                                 const char* name,
                                 std::string* error = nullptr);
  static int launch_kernel(CuFunctionHandle fn, uint32_t grid_x,
                           uint32_t grid_y, uint32_t grid_z, uint32_t block_x,
                           uint32_t block_y, uint32_t block_z,
                           uint32_t shared_mem_bytes, void* cuda_stream,
                           void** kernel_params, std::string* error = nullptr);
};

// One loaded .cubin / PTX kernel module with pre-resolved symbol table.
// Move-only RAII wrapper around CUmodule.
class HotKernelModule {
 public:
  HotKernelModule() noexcept = default;
  ~HotKernelModule();

  HotKernelModule(const HotKernelModule&) = delete;
  HotKernelModule& operator=(const HotKernelModule&) = delete;
  HotKernelModule(HotKernelModule&& other) noexcept;
  HotKernelModule& operator=(HotKernelModule&& other) noexcept;

  // Read a .cubin/.ptx file from disk, verify optional expected_sha256
  // (case-insensitive 64-hex), load via cuModuleLoadData, and resolve every
  // name in `required_symbols`. Fail-closed: on any error, unloads any
  // partially loaded module and leaves *this empty.
  bool load_from_file(const std::string& path,
                      const std::vector<std::string>& required_symbols,
                      const std::string& expected_sha256,
                      std::string& error);

  // Load directly from an in-memory .cubin/.ptx buffer.
  bool load_from_bytes(const std::string& image_bytes,
                       const std::vector<std::string>& required_symbols,
                       const std::string& expected_sha256,
                       std::string& error,
                       const std::string& source_label = "<memory>");

  // Unload the underlying CUmodule and clear resolved symbols.
  // Caller MUST guarantee no active stream work or captured CUDA Graph still
  // references any CUfunction from this module before calling unload().
  void unload() noexcept;

  bool loaded() const noexcept { return module_ != nullptr; }
  const std::string& sha256() const noexcept { return sha256_; }
  const std::string& source_path() const noexcept { return source_path_; }
  size_t image_bytes() const noexcept { return image_bytes_; }
  size_t symbol_count() const noexcept { return symbols_.size(); }

  // Returns nullptr if symbol is not present.
  CuFunctionHandle find_symbol(const std::string& name) const noexcept;

  // Thin wrapper over CudaDriverApi::launch_kernel (CUDA Graph capture safe).
  static bool launch(CuFunctionHandle fn, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint32_t block_x, uint32_t block_y,
                     uint32_t block_z, uint32_t shared_mem_bytes,
                     void* cuda_stream, void** kernel_params,
                     std::string* error = nullptr);

 private:
  CuModuleHandle module_ = nullptr;
  std::string sha256_;
  std::string source_path_;
  size_t image_bytes_ = 0;
  std::unordered_map<std::string, CuFunctionHandle> symbols_;
};

}  // namespace umminfer::native_common
