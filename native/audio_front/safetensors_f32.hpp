// SPDX-License-Identifier: Apache-2.0
// Minimal zero-dependency .safetensors F32 reader for audio front-end models
// (GTCRN denoiser and 3D-Speaker CAM++ speaker verifier).
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::audio_front {

struct TensorF32 {
  std::vector<int64_t> shape;
  std::vector<float> data;

  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
};

class SafetensorsF32 {
 public:
  void load(const std::string& path) {
    tensors_.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("failed to open safetensors: " + path);
    const std::streamoff total_size = f.tellg();
    if (total_size < 8) {
      throw std::runtime_error("safetensors file too small: " + path);
    }
    f.seekg(0, std::ios::beg);
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (header_len == 0 || header_len > static_cast<uint64_t>(total_size - 8) ||
        header_len > (64ULL << 20)) {
      throw std::runtime_error("invalid safetensors header length in " + path);
    }
    std::string header_str(static_cast<size_t>(header_len), '\0');
    f.read(header_str.data(), static_cast<std::streamsize>(header_len));
    const nlohmann::json header = nlohmann::json::parse(header_str);
    if (!header.is_object()) {
      throw std::runtime_error("safetensors header is not a JSON object");
    }
    const uint64_t data_base = 8 + header_len;
    const uint64_t data_bytes = static_cast<uint64_t>(total_size) - data_base;

    std::vector<uint8_t> blob(static_cast<size_t>(data_bytes));
    if (data_bytes > 0) {
      f.read(reinterpret_cast<char*>(blob.data()),
             static_cast<std::streamsize>(data_bytes));
      if (!f) throw std::runtime_error("short read on safetensors body");
    }

    for (auto it = header.begin(); it != header.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      const auto& meta = it.value();
      const std::string dtype = meta.at("dtype").get<std::string>();
      if (dtype != "F32") {
        throw std::runtime_error("expected F32 tensor for " + it.key() +
                                 ", got " + dtype);
      }
      TensorF32 t;
      for (const auto& d : meta.at("shape")) {
        const int64_t v = d.get<int64_t>();
        if (v < 0) throw std::runtime_error("negative shape in " + it.key());
        t.shape.push_back(v);
      }
      const auto& offs = meta.at("data_offsets");
      const uint64_t start = offs.at(0).get<uint64_t>();
      const uint64_t end = offs.at(1).get<uint64_t>();
      if (end < start || end > data_bytes) {
        throw std::runtime_error("out-of-bounds offsets for " + it.key());
      }
      const size_t nbytes = static_cast<size_t>(end - start);
      const size_t expected_bytes = t.numel() * sizeof(float);
      if (nbytes != expected_bytes) {
        throw std::runtime_error("byte size mismatch for " + it.key());
      }
      t.data.resize(t.numel());
      if (nbytes > 0) std::memcpy(t.data.data(), blob.data() + start, nbytes);
      tensors_.emplace(it.key(), std::move(t));
    }
  }

  bool has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
  }

  const TensorF32& at(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      throw std::runtime_error("missing required tensor: " + name);
    }
    return it->second;
  }

  size_t size() const { return tensors_.size(); }

 private:
  std::unordered_map<std::string, TensorF32> tensors_;
};

}  // namespace umminfer::audio_front
