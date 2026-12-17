// SPDX-License-Identifier: Apache-2.0
#include "dsv41_safetensors.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace umminfer::deepseek_v41 {
namespace {

uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}

void pread_exact(int fd, void* dst, size_t nbytes, off_t offset) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, out + done, nbytes - done,
                        offset + static_cast<off_t>(done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread failed: " +
                               std::string(std::strerror(errno)));
    }
    if (r == 0) {
      throw std::runtime_error("unexpected EOF in pread");
    }
    done += static_cast<size_t>(r);
  }
}

}  // namespace

Dsv41DType parse_dtype_checked(std::string_view s) {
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
  throw std::invalid_argument("unsupported safetensors dtype: " +
                              std::string(s));
}

const char* dtype_name(Dsv41DType dt) {
  switch (dt) {
    case Dsv41DType::BF16: return "BF16";
    case Dsv41DType::F16: return "F16";
    case Dsv41DType::F32: return "F32";
    case Dsv41DType::F64: return "F64";
    case Dsv41DType::F8_E4M3: return "F8_E4M3";
    case Dsv41DType::F8_E8M0: return "F8_E8M0";
    case Dsv41DType::I8: return "I8";
    case Dsv41DType::U8: return "U8";
    case Dsv41DType::I32: return "I32";
    case Dsv41DType::I64: return "I64";
    case Dsv41DType::U32: return "U32";
    case Dsv41DType::U64: return "U64";
    case Dsv41DType::BOOL: return "BOOL";
  }
  return "UNKNOWN";
}

size_t dtype_elem_bytes(Dsv41DType dt) {
  switch (dt) {
    case Dsv41DType::F8_E4M3:
    case Dsv41DType::F8_E8M0:
    case Dsv41DType::I8:
    case Dsv41DType::U8:
    case Dsv41DType::BOOL:
      return 1;
    case Dsv41DType::BF16:
    case Dsv41DType::F16:
      return 2;
    case Dsv41DType::F32:
    case Dsv41DType::I32:
    case Dsv41DType::U32:
      return 4;
    case Dsv41DType::F64:
    case Dsv41DType::I64:
    case Dsv41DType::U64:
      return 8;
  }
  return 0;
}

Dsv41Safetensors::ParsedShard Dsv41Safetensors::open_and_parse_shard(
    const std::string& filename, const std::string& full_path, int shard_idx,
    const SafetensorsOpenOptions& opts) {
  ParsedShard out;
  out.handle.filename = filename;
  out.handle.full_path = full_path;

  int fd = ::open(full_path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::invalid_argument("cannot open safetensors shard " + full_path +
                                ": " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    throw std::invalid_argument("bad safetensors shard " + full_path);
  }
  const size_t file_size = static_cast<size_t>(st.st_size);
  out.handle.fd = fd;
  out.handle.file_size = file_size;

  uint8_t len_buf[8];
  uint64_t header_len = 0;
  std::string header_str;
  const char* hdr_begin = nullptr;
  const char* hdr_end = nullptr;

  if (opts.use_mmap) {
    void* map = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("mmap failed for " + full_path + ": " +
                               std::strerror(errno));
    }
    if (opts.madvise_random) {
      ::madvise(map, file_size, MADV_RANDOM);
    }
    const auto* base = static_cast<const uint8_t*>(map);
    header_len = read_u64_le(base);
    if (8 + header_len > file_size) {
      ::munmap(map, file_size);
      ::close(fd);
      throw std::invalid_argument("safetensors header out of range in " +
                                  full_path);
    }
    out.handle.mmap_base = base;
    out.handle.data_region = 8 + static_cast<size_t>(header_len);
    hdr_begin = reinterpret_cast<const char*>(base + 8);
    hdr_end = hdr_begin + header_len;
  } else {
    pread_exact(fd, len_buf, 8, 0);
    header_len = read_u64_le(len_buf);
    if (8 + header_len > file_size) {
      ::close(fd);
      throw std::invalid_argument("safetensors header out of range in " +
                                  full_path);
    }
    out.handle.data_region = 8 + static_cast<size_t>(header_len);
    header_str.resize(static_cast<size_t>(header_len));
    pread_exact(fd, header_str.data(), header_str.size(), 8);
    hdr_begin = header_str.data();
    hdr_end = hdr_begin + header_str.size();
  }

  nlohmann::json header;
  try {
    header = nlohmann::json::parse(hdr_begin, hdr_end);
  } catch (const std::exception& e) {
    if (out.handle.mmap_base) {
      ::munmap(const_cast<uint8_t*>(out.handle.mmap_base), file_size);
    }
    ::close(fd);
    throw std::invalid_argument("invalid safetensors JSON header in " +
                                full_path + ": " + e.what());
  }
  if (!header.is_object()) {
    if (out.handle.mmap_base) {
      ::munmap(const_cast<uint8_t*>(out.handle.mmap_base), file_size);
    }
    ::close(fd);
    throw std::invalid_argument("safetensors header not an object in " +
                                full_path);
  }

  out.entries.reserve(header.size());
  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const auto& entry = it.value();
    StTensor t;
    t.dtype_str = entry.at("dtype").get<std::string>();
    t.dtype = parse_dtype_checked(t.dtype_str);
    t.shape = entry.at("shape").get<std::vector<size_t>>();
    const auto& offs = entry.at("data_offsets");
    const size_t start = offs.at(0).get<size_t>();
    const size_t end = offs.at(1).get<size_t>();
    if (end < start || out.handle.data_region + end > file_size) {
      if (out.handle.mmap_base) {
        ::munmap(const_cast<uint8_t*>(out.handle.mmap_base), file_size);
      }
      ::close(fd);
      throw std::invalid_argument("bad data_offsets for tensor " + it.key() +
                                  " in " + full_path);
    }
    t.shard_idx = shard_idx;
    t.byte_offset = start;
    t.byte_size = end - start;
    size_t expected = t.elem_bytes();
    for (size_t d : t.shape) expected *= d;
    if (expected != t.byte_size) {
      if (out.handle.mmap_base) {
        ::munmap(const_cast<uint8_t*>(out.handle.mmap_base), file_size);
      }
      ::close(fd);
      throw std::invalid_argument("byte_size/shape mismatch for tensor " +
                                  it.key() + " in " + full_path);
    }
    out.entries.emplace_back(it.key(), std::move(t));
  }
  out.handle.tensor_count = out.entries.size();
  return out;
}

Dsv41Safetensors::Dsv41Safetensors(const std::string& model_dir,
                                   const SafetensorsOpenOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  namespace fs = std::filesystem;

  std::unordered_set<std::string> filter(opts.only_shard_files.begin(),
                                         opts.only_shard_files.end());

  std::vector<std::string> candidate_files;
  const fs::path dir(model_dir);
  const fs::path index_path = dir / "model.safetensors.index.json";
  if (fs::exists(index_path)) {
    std::ifstream f(index_path, std::ios::binary);
    if (!f) {
      throw std::invalid_argument("cannot open index: " + index_path.string());
    }
    nlohmann::json idx = nlohmann::json::parse(f);
    const auto& wm = idx.at("weight_map");
    std::set<std::string> uniq;
    for (auto it = wm.begin(); it != wm.end(); ++it) {
      uniq.insert(it.value().get<std::string>());
    }
    candidate_files.assign(uniq.begin(), uniq.end());
  } else {
    for (const auto& ent : fs::directory_iterator(dir)) {
      if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
        candidate_files.push_back(ent.path().filename().string());
      }
    }
    std::sort(candidate_files.begin(), candidate_files.end());
  }

  std::vector<std::pair<std::string, std::string>> to_open;
  for (const auto& fname : candidate_files) {
    if (!filter.empty() && !filter.count(fname)) {
      ++stats_.num_shards_skipped;
      continue;
    }
    fs::path fp = dir / fname;
    if (!fs::exists(fp)) {
      if (opts.allow_missing_shards) {
        ++stats_.num_shards_skipped;
        continue;
      }
      throw std::invalid_argument("missing safetensors shard: " + fp.string());
    }
    to_open.emplace_back(fname, fp.string());
  }
  if (to_open.empty()) {
    throw std::invalid_argument("no safetensors shards opened in " + model_dir);
  }

  const size_t n_shards = to_open.size();
  std::vector<ParsedShard> parsed(n_shards);
  std::vector<std::exception_ptr> errors(n_shards);

  int n_threads = opts.num_threads;
  if (n_threads <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    n_threads = static_cast<int>(hw ? hw : 4);
  }
  n_threads = std::max(1, std::min<int>(n_threads, static_cast<int>(n_shards)));

  if (n_threads == 1) {
    for (size_t i = 0; i < n_shards; ++i) {
      parsed[i] = open_and_parse_shard(to_open[i].first, to_open[i].second,
                                       static_cast<int>(i), opts);
    }
  } else {
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      workers.emplace_back([&]() {
        while (true) {
          size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (i >= n_shards) break;
          try {
            parsed[i] = open_and_parse_shard(
                to_open[i].first, to_open[i].second, static_cast<int>(i), opts);
          } catch (...) {
            errors[i] = std::current_exception();
          }
        }
      });
    }
    for (auto& w : workers) w.join();
    for (size_t i = 0; i < n_shards; ++i) {
      if (errors[i]) {
        // Cleanup any opened shards before rethrowing.
        for (const auto& ps : parsed) {
          if (ps.handle.mmap_base) {
            ::munmap(const_cast<uint8_t*>(ps.handle.mmap_base),
                     ps.handle.file_size);
          }
          if (ps.handle.fd >= 0) ::close(ps.handle.fd);
        }
        std::rethrow_exception(errors[i]);
      }
    }
  }

  size_t total_tensors = 0;
  size_t total_bytes = 0;
  shards_.reserve(n_shards);
  for (auto& ps : parsed) {
    total_tensors += ps.entries.size();
    total_bytes += ps.handle.file_size;
    shards_.push_back(std::move(ps.handle));
  }
  tensors_.reserve(total_tensors + total_tensors / 4 + 16);
  for (auto& ps : parsed) {
    for (auto& kv : ps.entries) {
      if (!tensors_.emplace(std::move(kv.first), std::move(kv.second)).second) {
        throw std::invalid_argument("duplicate tensor across shards");
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  stats_.num_shards_opened = n_shards;
  stats_.num_tensors = tensors_.size();
  stats_.total_file_bytes = total_bytes;
  stats_.open_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Dsv41Safetensors::~Dsv41Safetensors() {
  for (const auto& s : shards_) {
    if (s.mmap_base) {
      ::munmap(const_cast<uint8_t*>(s.mmap_base), s.file_size);
    }
    if (s.fd >= 0) {
      ::close(s.fd);
    }
  }
}

bool Dsv41Safetensors::contains(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const StTensor& Dsv41Safetensors::info(std::string_view name) const {
  auto it = tensors_.find(std::string(name));
  if (it == tensors_.end()) {
    throw std::invalid_argument("missing tensor: " + std::string(name));
  }
  return it->second;
}

const void* Dsv41Safetensors::host_ptr(const StTensor& t) const {
  const auto& s = shards_.at(static_cast<size_t>(t.shard_idx));
  if (!s.mmap_base) {
    throw std::runtime_error("shard " + s.filename +
                             " was opened without mmap; use pread_bytes");
  }
  return s.mmap_base + s.data_region + t.byte_offset;
}

void Dsv41Safetensors::pread_bytes(const StTensor& t, size_t rel_offset,
                                   size_t nbytes, void* dst) const {
  if (rel_offset > t.byte_size || nbytes > t.byte_size - rel_offset) {
    throw std::out_of_range("pread_bytes out of tensor bounds");
  }
  if (nbytes == 0) return;
  const auto& s = shards_.at(static_cast<size_t>(t.shard_idx));
  const off_t abs_off =
      static_cast<off_t>(s.data_region + t.byte_offset + rel_offset);
  pread_exact(s.fd, dst, nbytes, abs_off);
}

void Dsv41Safetensors::read_tensor(const StTensor& t, void* dst,
                                   size_t dst_bytes, bool prefer_pread) const {
  if (dst_bytes < t.byte_size) {
    throw std::invalid_argument("read_tensor: destination buffer too small");
  }
  const auto& s = shards_.at(static_cast<size_t>(t.shard_idx));
  if (!prefer_pread && s.mmap_base != nullptr) {
    std::memcpy(dst, s.mmap_base + s.data_region + t.byte_offset, t.byte_size);
  } else {
    pread_bytes(t, 0, t.byte_size, dst);
  }
}

void Dsv41Safetensors::read_rows(const StTensor& t, size_t start_row,
                                 size_t num_rows, void* dst, size_t dst_bytes,
                                 bool prefer_pread) const {
  if (t.shape.empty()) {
    throw std::invalid_argument("read_rows on 0D tensor");
  }
  const size_t total_rows = t.shape[0];
  if (start_row > total_rows || num_rows > total_rows - start_row) {
    throw std::out_of_range("read_rows range out of bounds");
  }
  const size_t row_bytes = t.byte_size / total_rows;
  const size_t nbytes = num_rows * row_bytes;
  if (dst_bytes < nbytes) {
    throw std::invalid_argument("read_rows: destination buffer too small");
  }
  const size_t rel_off = start_row * row_bytes;
  const auto& s = shards_.at(static_cast<size_t>(t.shard_idx));
  if (!prefer_pread && s.mmap_base != nullptr) {
    std::memcpy(dst, s.mmap_base + s.data_region + t.byte_offset + rel_off,
                nbytes);
  } else {
    pread_bytes(t, rel_off, nbytes, dst);
  }
}

std::vector<size_t> Dsv41Safetensors::sliced_shape(const StTensor& t,
                                                   const TpSliceSpec& spec) {
  if (spec.tp_size <= 0 || spec.tp_rank < 0 || spec.tp_rank >= spec.tp_size) {
    throw std::invalid_argument("invalid TpSliceSpec rank/world");
  }
  std::vector<size_t> out = t.shape;
  if (spec.axis == ShardAxis::Replicated || spec.tp_size == 1) {
    return out;
  }
  if (spec.axis == ShardAxis::RowDim0) {
    if (out.empty() || out[0] % static_cast<size_t>(spec.tp_size) != 0) {
      throw std::invalid_argument("RowDim0 slice: dim0 not divisible by tp_size");
    }
    out[0] /= static_cast<size_t>(spec.tp_size);
    return out;
  }
  if (spec.axis == ShardAxis::ColDim1) {
    if (out.size() < 2 || out.back() % static_cast<size_t>(spec.tp_size) != 0) {
      throw std::invalid_argument("ColDim1 slice: last dim not divisible by tp_size");
    }
    out.back() /= static_cast<size_t>(spec.tp_size);
    return out;
  }
  if (spec.axis == ShardAxis::GroupedRowDim0) {
    if (out.empty() || spec.groups <= 0 ||
        out[0] % (static_cast<size_t>(spec.groups) *
                  static_cast<size_t>(spec.tp_size)) != 0) {
      throw std::invalid_argument(
          "GroupedRowDim0 slice: dim0 not divisible by groups*tp_size");
    }
    out[0] /= static_cast<size_t>(spec.tp_size);
    return out;
  }
  throw std::invalid_argument("unknown ShardAxis");
}

size_t Dsv41Safetensors::sliced_bytes(const StTensor& t,
                                      const TpSliceSpec& spec) {
  const auto sh = sliced_shape(t, spec);
  size_t n = t.elem_bytes();
  for (size_t d : sh) n *= d;
  return n;
}

void Dsv41Safetensors::read_tensor_tp_slice(const StTensor& t,
                                            const TpSliceSpec& spec, void* dst,
                                            size_t dst_bytes,
                                            bool prefer_pread) const {
  const size_t need_bytes = sliced_bytes(t, spec);
  if (dst_bytes < need_bytes) {
    throw std::invalid_argument(
        "read_tensor_tp_slice: destination buffer too small");
  }
  if (spec.axis == ShardAxis::Replicated || spec.tp_size == 1) {
    read_tensor(t, dst, dst_bytes, prefer_pread);
    return;
  }

  const auto& s = shards_.at(static_cast<size_t>(t.shard_idx));
  const bool use_map = (!prefer_pread && s.mmap_base != nullptr);
  const uint8_t* src_base =
      use_map ? (s.mmap_base + s.data_region + t.byte_offset) : nullptr;
  auto* out = static_cast<uint8_t*>(dst);

  if (spec.axis == ShardAxis::RowDim0) {
    const size_t rows_per_rank =
        t.shape[0] / static_cast<size_t>(spec.tp_size);
    const size_t start_row = static_cast<size_t>(spec.tp_rank) * rows_per_rank;
    read_rows(t, start_row, rows_per_rank, dst, dst_bytes, prefer_pread);
    return;
  }

  if (spec.axis == ShardAxis::ColDim1) {
    const size_t cols = t.shape.back();
    const size_t rows = t.numel() / cols;
    const size_t eb = t.elem_bytes();
    const size_t row_bytes = cols * eb;
    const size_t slice_cols = cols / static_cast<size_t>(spec.tp_size);
    const size_t slice_bytes = slice_cols * eb;
    const size_t col_off_bytes =
        static_cast<size_t>(spec.tp_rank) * slice_bytes;

    if (use_map) {
      for (size_t r = 0; r < rows; ++r) {
        std::memcpy(out + r * slice_bytes,
                    src_base + r * row_bytes + col_off_bytes, slice_bytes);
      }
    } else {
      // Read full tensor or chunked rows via pread to avoid millions of tiny syscalls.
      const size_t chunk_rows =
          std::max<size_t>(1, (16u << 20) / std::max<size_t>(row_bytes, 1));
      std::vector<uint8_t> tmp(std::min(rows, chunk_rows) * row_bytes);
      for (size_t r0 = 0; r0 < rows; r0 += chunk_rows) {
        const size_t nr = std::min(chunk_rows, rows - r0);
        pread_bytes(t, r0 * row_bytes, nr * row_bytes, tmp.data());
        for (size_t dr = 0; dr < nr; ++dr) {
          std::memcpy(out + (r0 + dr) * slice_bytes,
                      tmp.data() + dr * row_bytes + col_off_bytes, slice_bytes);
        }
      }
    }
    return;
  }

  if (spec.axis == ShardAxis::GroupedRowDim0) {
    const size_t row_bytes = t.byte_size / t.shape[0];
    const size_t group_rows = t.shape[0] / static_cast<size_t>(spec.groups);
    const size_t chunk_rows = group_rows / static_cast<size_t>(spec.tp_size);
    const size_t chunk_bytes = chunk_rows * row_bytes;
    for (int g = 0; g < spec.groups; ++g) {
      const size_t src_row = static_cast<size_t>(g) * group_rows +
                             static_cast<size_t>(spec.tp_rank) * chunk_rows;
      const size_t dst_off = static_cast<size_t>(g) * chunk_bytes;
      if (use_map) {
        std::memcpy(out + dst_off, src_base + src_row * row_bytes, chunk_bytes);
      } else {
        pread_bytes(t, src_row * row_bytes, chunk_bytes, out + dst_off);
      }
    }
    return;
  }
}

int Dsv41Safetensors::madvise_shard(int shard_idx, int advice) const {
  const auto& s = shards_.at(static_cast<size_t>(shard_idx));
  if (!s.mmap_base) return 0;
  return ::madvise(const_cast<uint8_t*>(s.mmap_base), s.file_size, advice);
}

}  // namespace umminfer::deepseek_v41
