// SPDX-License-Identifier: Apache-2.0
#include "inkling2_safetensors.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace umminfer::inkling2 {
namespace {
uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}
}  // namespace

size_t SafetensorsFile::dtype_size(const std::string& dtype) {
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2")
    return 1;
  throw std::invalid_argument("unsupported safetensors dtype: " + dtype);
}

SafetensorsFile::SafetensorsFile(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::invalid_argument("cannot open " + path);
  struct stat st {};
  if (::fstat(fd_, &st) != 0 || st.st_size < 8)
    throw std::invalid_argument("bad safetensors file " + path);
  mapping_size_ = static_cast<size_t>(st.st_size);
  mapping_ = ::mmap(nullptr, mapping_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapping_ == MAP_FAILED)
    throw std::runtime_error("mmap failed for " + path);
  const auto* base = static_cast<const uint8_t*>(mapping_);
  const uint64_t header_len = read_u64_le(base);
  data_region_ = 8 + header_len;
  if (data_region_ > mapping_size_)
    throw std::invalid_argument("bad header length in " + path);
  const nlohmann::json header = nlohmann::json::parse(
      reinterpret_cast<const char*>(base + 8),
      reinterpret_cast<const char*>(base + 8 + header_len));
  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const auto& e = it.value();
    StTensor t;
    t.dtype = e.at("dtype").get<std::string>();
    for (const auto& d : e.at("shape")) t.shape.push_back(d.get<size_t>());
    t.byte_offset = e.at("data_offsets")[0].get<size_t>();
    const size_t end = e.at("data_offsets")[1].get<size_t>();
    t.byte_size = end - t.byte_offset;
    tensors_.emplace(it.key(), std::move(t));
  }
}

SafetensorsFile::~SafetensorsFile() {
  if (mapping_ != nullptr) ::munmap(mapping_, mapping_size_);
  if (fd_ >= 0) ::close(fd_);
}

const StTensor& SafetensorsFile::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end())
    throw std::invalid_argument("missing tensor: " + name);
  return it->second;
}

const void* SafetensorsFile::host_ptr(const StTensor& t) const {
  return static_cast<const uint8_t*>(mapping_) + data_region_ + t.byte_offset;
}

}  // namespace umminfer::inkling2
