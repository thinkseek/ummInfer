// SPDX-License-Identifier-Identifier: Apache-2.0
// NPY reader minimal (float32/int64, C-order) for parity tests. Kept tiny and
// read-only; only the dtypes/shapes the H3 golden probes emit are supported.
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace umminfer::h3 {

struct NpyArray {
  std::string descr;       // numpy dtype descr, e.g. "<f4" or "<i8"
  bool fortran_order = false;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;

  size_t element_size() const {
    if (descr == "<f4") return 4;
    if (descr == "<i8") return 8;
    if (descr == "<f8") return 8;
    throw std::runtime_error("npy: unsupported descr " + descr);
  }
  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  const float* f32() const {
    return reinterpret_cast<const float*>(bytes.data());
  }
  const int64_t* i64() const {
    return reinterpret_cast<const int64_t*>(bytes.data());
  }
};

inline NpyArray read_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open npy " + path);
  char magic[6];
  f.read(magic, 6);
  if (std::string(magic, 6) != "\x93NUMPY")
    throw std::runtime_error("bad npy magic");
  uint8_t major = f.get(), minor = f.get();
  size_t hlen = 0;
  if (major == 1) {
    uint16_t l;
    f.read(reinterpret_cast<char*>(&l), 2);
    hlen = l;
  } else {
    uint32_t l;
    f.read(reinterpret_cast<char*>(&l), 4);
    hlen = l;
  }
  std::string header(hlen, '\0');
  f.read(header.data(), hlen);

  NpyArray a;
  auto pick = [&](const std::string& key) -> std::string {
    const std::string q = "'" + key + "':";
    size_t p = header.find(q);
    if (p == std::string::npos)
      throw std::runtime_error("npy header missing " + key);
    p += q.size();
    while (header[p] == ' ') ++p;
    if (header[p] == '(') {  // tuple shape
      size_t end = header.find(')', p);
      std::string tup = header.substr(p + 1, end - p - 1);
      std::vector<int64_t> dims;
      size_t i = 0;
      while (i < tup.size()) {
        while (i < tup.size() && (tup[i] == ' ' || tup[i] == ',')) ++i;
        size_t j = i;
        while (j < tup.size() && tup[j] != ',' && tup[j] != ' ') ++j;
        if (j > i) dims.push_back(std::stoll(tup.substr(i, j - i)));
        i = j;
      }
      a.shape = dims;
      return "";
    }
    size_t end = header.find('\'', p + 1);
    std::string val = header.substr(p + 1, end - p - 1);
    return val;
  };
  a.descr = pick("descr");
  pick("fortran_order");  // shape parsed as side effect below
  a.fortran_order = header.find("'fortran_order': True") != std::string::npos;
  // parse shape explicitly
  {
    size_t p = header.find("'shape':");
    p = header.find('(', p);
    size_t end = header.find(')', p);
    std::string tup = header.substr(p + 1, end - p - 1);
    size_t i = 0;
    while (i < tup.size()) {
      while (i < tup.size() && (tup[i] == ' ' || tup[i] == ',')) ++i;
      size_t j = i;
      while (j < tup.size() && tup[j] != ',' && tup[j] != ' ') ++j;
      if (j > i) a.shape.push_back(std::stoll(tup.substr(i, j - i)));
      i = j;
    }
  }
  a.bytes.resize(a.numel() * a.element_size());
  f.read(reinterpret_cast<char*>(a.bytes.data()), a.bytes.size());
  return a;
}

}  // namespace umminfer::h3
