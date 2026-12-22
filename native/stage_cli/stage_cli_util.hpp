// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA, zero-ZMQ CLI & request-parameter utilities shared by all native
// stage adapters (DeepSeek-V4.1, Inkling-2-Mini, MiniMax-H3, Qwen3-ASR/TTS, ATD).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "umminfer/proto/wire.hpp"

namespace umminfer::stage {

inline bool parse_bool_flag(const std::string& raw, const char* flag_name) {
  if (raw == "1" || raw == "true" || raw == "yes" || raw == "on") return true;
  if (raw == "0" || raw == "false" || raw == "no" || raw == "off") return false;
  throw std::runtime_error(std::string("invalid ") + flag_name + ": " + raw);
}

// Ensures the parent directory of an `ipc://` socket path exists with owner-only
// 0700 permissions on first creation (no-op for tcp:// or bare names).
inline void ensure_ipc_parent(const std::string& endpoint) {
  constexpr std::string_view kPrefix = "ipc://";
  if (endpoint.rfind(kPrefix, 0) != 0) return;
  const size_t slash = endpoint.rfind('/');
  if (slash == std::string::npos || slash <= kPrefix.size()) return;
  const std::filesystem::path dir(
      endpoint.substr(kPrefix.size(), slash - kPrefix.size()));
  std::error_code ec;
  const bool existed = std::filesystem::exists(dir, ec);
  std::filesystem::create_directories(dir, ec);
  if (!existed && !ec) {
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace, ec);
  }
}

// Parses comma-separated GPU indices (e.g. "3,4,5,6") and optionally validates
// allowed world-size cardinalities (e.g. {1, 2, 4}).
inline std::vector<int> parse_tp_gpus_csv(
    const std::string& raw, const std::vector<int>& allowed_counts,
    const char* flag_name = "--tp-gpus") {
  if (raw.empty()) {
    throw std::runtime_error(std::string("invalid ") + flag_name +
                             ": empty GPU list");
  }
  std::vector<int> out;
  size_t pos = 0;
  while (pos <= raw.size()) {
    const size_t comma = raw.find(',', pos);
    const std::string tok = (comma == std::string::npos)
                                ? raw.substr(pos)
                                : raw.substr(pos, comma - pos);
    if (tok.empty() ||
        tok.find_first_not_of("0123456789") != std::string::npos) {
      throw std::runtime_error(std::string("invalid ") + flag_name + ": " +
                               raw);
    }
    int id = 0;
    try {
      size_t used = 0;
      id = std::stoi(tok, &used);
      if (used != tok.size() || id < 0) {
        throw std::runtime_error(std::string("invalid ") + flag_name + ": " +
                                 raw);
      }
    } catch (const std::runtime_error&) {
      throw;
    } catch (...) {
      throw std::runtime_error(std::string("invalid ") + flag_name + ": " +
                               raw);
    }
    out.push_back(id);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  if (!allowed_counts.empty() &&
      std::find(allowed_counts.begin(), allowed_counts.end(),
                static_cast<int>(out.size())) == allowed_counts.end()) {
    throw std::runtime_error(std::string("invalid ") + flag_name +
                             ": unsupported GPU count " +
                             std::to_string(out.size()));
  }
  return out;
}

// Canonical strongly-typed request-parameter reader unifying bool/int/float/str
// coercion across all VLM native stages (accepts bool, int!=0, "1"/"true"/"on").
struct StageParamReader {
  const Value::Map& params;

  std::string str(const char* key, const std::string& def = "") const {
    const auto it = params.find(key);
    if (it != params.end() && it->second.is_str()) return it->second.as_str();
    return def;
  }

  std::string str_any(const char* primary_key, const char* alias_key,
                      const std::string& def = "") const {
    const std::string v = str(primary_key);
    if (!v.empty()) return v;
    return alias_key ? str(alias_key, def) : def;
  }

  int int_val(const char* key, int def) const {
    const auto it = params.find(key);
    if (it != params.end() && it->second.is_int()) {
      return static_cast<int>(it->second.as_int());
    }
    return def;
  }

  int int_any(const char* primary_key, const char* alias_key, int def) const {
    const auto it = params.find(primary_key);
    if (it != params.end() && it->second.is_int()) {
      return static_cast<int>(it->second.as_int());
    }
    if (alias_key != nullptr) {
      const auto it2 = params.find(alias_key);
      if (it2 != params.end() && it2->second.is_int()) {
        return static_cast<int>(it2->second.as_int());
      }
    }
    return def;
  }

  bool bool_val(const char* key, bool def) const {
    const auto it = params.find(key);
    if (it == params.end()) return def;
    if (it->second.is_bool()) return it->second.as_bool();
    if (it->second.is_int()) return it->second.as_int() != 0;
    if (it->second.is_str()) {
      const std::string& s = it->second.as_str();
      if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
      if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    }
    return def;
  }

  float float_val(const char* key, float def) const {
    const auto it = params.find(key);
    if (it != params.end() && (it->second.is_float() || it->second.is_int())) {
      return static_cast<float>(it->second.as_double());
    }
    return def;
  }
};

}  // namespace umminfer::stage
