// SPDX-License-Identifier: Apache-2.0
// Single-file safetensors mmap reader for Inkling-2-Mini. The release ships a
// standalone main shard (plus a separate mtp.safetensors without an index),
// so this opens one file directly instead of using the index-based shared
// loader. Tensor bytes stay mmap-backed; callers copy or dequant on demand.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::inkling2 {

struct StTensor {
  std::string dtype;          // safetensors dtype string
  std::vector<size_t> shape;  // row-major
  size_t byte_offset = 0;     // relative to the data region
  size_t byte_size = 0;
};

class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::string& path);
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  bool contains(const std::string& name) const {
    return tensors_.count(name) != 0;
  }
  const StTensor& info(const std::string& name) const;
  // Pointer to a tensor's first byte inside the mapping.
  const void* host_ptr(const StTensor& t) const;
  const std::unordered_map<std::string, StTensor>& tensors() const {
    return tensors_;
  }
  // Element size for every dtype the Inkling checkpoint uses.
  static size_t dtype_size(const std::string& dtype);

 private:
  int fd_ = -1;
  void* mapping_ = nullptr;
  size_t mapping_size_ = 0;
  size_t data_region_ = 0;
  std::unordered_map<std::string, StTensor> tensors_;
};

}  // namespace umminfer::inkling2
