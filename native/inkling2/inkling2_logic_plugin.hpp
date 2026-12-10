// SPDX-License-Identifier: Apache-2.0
//
// P3c: engine-side stateless C++ decode/MTP logic hot-reload plugin ABI.
// Host owns weights/KV/streams/RuntimeStateHeader; only pure-CPU logic swaps.
// Built on hot_reload_abi.hpp 2PC + CudaGraphGuard. Host-only C++20.
#pragma once
#if defined(__has_include)
#  if __has_include("umminfer/native/hot_reload_abi.hpp")
#    include "umminfer/native/hot_reload_abi.hpp"
#  elif __has_include("../../include/umminfer/native/hot_reload_abi.hpp")
#    include "../../include/umminfer/native/hot_reload_abi.hpp"
#  else
#    error "hot_reload_abi.hpp not found"
#  endif
#else
#  include "umminfer/native/hot_reload_abi.hpp"
#endif
#include <cstdint>
#include <cstring>
#include <string>
#ifdef UMM_LOGIC_ENABLE_LOADER
#include "inkling2_hotload.hpp"  // pure C++20 FIPS 180-4 SHA-256
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <vector>
#endif
namespace umminfer::inkling2 {
using native_hot_reload::CudaGraphGuard;
using native_hot_reload::HotReloadRung;
using native_hot_reload::RuntimeStateHeader;
using native_hot_reload::TwoPhaseCommitMachine;
inline constexpr uint32_t kInklingLogicAbiVersion = 1;
inline constexpr uint32_t kLogicMaxStopIds = 8;
inline constexpr const char* kInklingLogicPluginSymbol =
    "umm_inkling2_logic_plugin_v1";
// decode_step action codes; numeric values are part of the C ABI.
inline constexpr uint32_t kLogicContinue = 0;
inline constexpr uint32_t kLogicStopEos = 1;
inline constexpr uint32_t kLogicStopId = 2;
inline constexpr uint32_t kLogicFilterToken = 3;
// POD input. The plugin is stateless and performs no allocation.
struct InklingLogicInput {
  uint32_t struct_size, token, eos_token_id;
  uint32_t stop_ids[kLogicMaxStopIds];
  uint32_t stop_count;
  uint32_t think_begin_id, think_end_id, in_thinking;
  uint32_t draft_n, target_n;
  const uint32_t* draft_tokens;
  const uint32_t* target_tokens;
};
struct InklingLogicDecision {
  uint32_t struct_size, action, stop_reason, accept_len, policy_revision;
};
// C-layout vtable. Every entry is mandatory; the loader fail-closes on null
// pointer, version or struct-size mismatch.
struct InklingLogicPluginV1 {
  uint32_t abi_version, struct_size;
  const char* logic_abi_tag;
  uint32_t policy_revision;
  uint32_t reserved[3];
  uint32_t (*stop_reason)(const InklingLogicInput*);
  uint32_t (*thinking_filter)(const InklingLogicInput*);
  uint32_t (*mtp_accept_len)(const InklingLogicInput*);
  void (*decode_step)(const InklingLogicInput*, InklingLogicDecision*);
};
#if defined(__GNUC__) || defined(__clang__)
#  define UMM_LOGIC_EXPORT __attribute__((visibility("default")))
#else
#  define UMM_LOGIC_EXPORT
#endif
extern "C" UMM_LOGIC_EXPORT const InklingLogicPluginV1*
umm_inkling2_logic_plugin_v1();
inline bool validate_logic_plugin(const InklingLogicPluginV1* p,
                                  std::string& err) {
  if (!p) { err = "plugin entry returned null"; return false; }
  if (p->abi_version != kInklingLogicAbiVersion) {
    err = "ABI version mismatch plugin=" + std::to_string(p->abi_version) +
          " host=" + std::to_string(kInklingLogicAbiVersion);
    return false;
  }
  if (p->struct_size != sizeof(InklingLogicPluginV1)) {
    err = "ABI struct size mismatch plugin=" + std::to_string(p->struct_size) +
          " host=" + std::to_string(sizeof(InklingLogicPluginV1));
    return false;
  }
  if (!p->logic_abi_tag || !p->logic_abi_tag[0]) {
    err = "plugin logic_abi_tag null or empty"; return false;
  }
  if (!p->stop_reason || !p->thinking_filter || !p->mtp_accept_len ||
      !p->decode_step) {
    err = "plugin missing required entry points"; return false;
  }
  return true;
}
#ifdef UMM_LOGIC_ENABLE_LOADER
class InklingLogicHotLoader {
 public:
  InklingLogicHotLoader() {
    const auto* p = umm_inkling2_logic_plugin_v1();
    std::string err;
    if (validate_logic_plugin(p, err)) {
      builtin_ = active_ = p;
      slot_ = Slot{p, nullptr, "builtin", "", false};
    } else {
      last_error_ = "built-in plugin invalid: " + err;
    }
  }
  static std::string sha256_file_hex(const std::string& path, bool& ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { ok = false; return {}; }
    std::string bytes((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
    ok = bool(f);
    return cubin_sha256_hex(reinterpret_cast<const uint8_t*>(bytes.data()),
                            bytes.size());
  }
  bool reload_logic_so(const std::string& path,
                       const std::string& expected_sha256) {
    last_error_.clear();
    const std::string want = hotload_detail::normalize_hex(expected_sha256);
    if (want.size() != 64) {
      last_error_ = "expected_sha256 must be 64 hex chars"; return false;
    }
    bool readable = false;
    const std::string actual = sha256_file_hex(path, readable);
    if (!readable) { last_error_ = "cannot read plugin file: " + path; return false; }
    if (actual != want) {
      last_error_ = "sha256 mismatch expected " + want + " got " + actual;
      return false;
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char* e = dlerror();
      last_error_ = std::string("dlopen failed: ") + (e ? e : "unknown");
      return false;
    }
    ++dlopen_count_;
    dlerror();
    auto entry = reinterpret_cast<const InklingLogicPluginV1* (*)()>(
        dlsym(handle, kInklingLogicPluginSymbol));
    if (!entry) {
      const char* e = dlerror();
      last_error_ = std::string("dlsym failed: ") + (e ? e : "no symbol");
      close_handle(handle); return false;
    }
    const auto* plugin = entry();
    std::string verr;
    if (!validate_logic_plugin(plugin, verr)) {
      last_error_ = verr; close_handle(handle); return false;
    }
    const uint64_t tx_id = ++tx_seq_, gen = tx_.active_logic_generation() + 1;
    std::string txerr;
    if (!tx_.prepare(tx_id, gen, tx_.active_layout_epoch(),
                     HotReloadRung::kNativeKernel, txerr) ||
        !tx_.commit(tx_id, txerr)) {
      last_error_ = txerr; tx_.abort(tx_id); close_handle(handle); return false;
    }
    retire_active();
    slot_ = Slot{plugin, handle, path, actual, true};
    active_ = plugin;
    state_.logic_generation = gen;
    state_.incarnation = tx_.incarnation();
    graph_guard_.reset();  // captured graphs bake old logic pointers
    return true;
  }
  bool rollback_logic_so() {
    last_error_.clear();
    if (!slot_.dynamic) return active_ == builtin_;  // idempotent on builtin
    if (!builtin_) { last_error_ = "no built-in plugin"; return false; }
    const uint64_t tx_id = ++tx_seq_, gen = tx_.active_logic_generation() + 1;
    std::string err;
    if (!tx_.prepare(tx_id, gen, tx_.active_layout_epoch(),
                     HotReloadRung::kNativeKernel, err) ||
        !tx_.commit(tx_id, err)) {
      last_error_ = "rollback 2PC failed: " + err;
      tx_.abort(tx_id); return false;
    }
    retire_active();
    slot_ = Slot{builtin_, nullptr, "builtin", "", false};
    active_ = builtin_;
    state_.logic_generation = gen;
    state_.incarnation = tx_.incarnation();
    graph_guard_.reset();
    return true;
  }
  uint64_t drain_retired_handles() {
    uint64_t n = retired_.size();
    for (void* h : retired_) close_handle(h);
    retired_.clear();
    return n;
  }
  void mark_graph_captured() {
    graph_guard_.mark_captured(tx_.active_logic_generation(),
                               tx_.active_layout_epoch());
  }
  bool graph_valid() const {
    return graph_guard_.is_valid(tx_.active_logic_generation(),
                                 tx_.active_layout_epoch());
  }
  const InklingLogicPluginV1* active() const { return active_; }
  uint64_t generation() const { return tx_.active_logic_generation(); }
  const std::string& last_error() const { return last_error_; }
  uint64_t retired_pending() const { return retired_.size(); }
  uint64_t handle_balance() const { return dlopen_count_ - dlclose_count_; }
  std::string status_json() const {
    const char* tag = slot_.plugin ? slot_.plugin->logic_abi_tag : "";
    const uint64_t gen = tx_.active_logic_generation();
    std::string j = "{\"abi_version\":" + std::to_string(state_.abi_version);
    j += ",\"state\":\"" + std::string(slot_.dynamic ? "dynamic" : "builtin") +
         "\",\"logic_abi_tag\":\"" + esc(tag) + "\",\"policy_revision\":" +
         std::to_string(slot_.plugin ? slot_.plugin->policy_revision : 0);
    j += ",\"path\":\"" + esc(slot_.path) + "\",\"sha256\":\"" + slot_.sha256 +
         "\",\"logic_generation\":" + std::to_string(state_.logic_generation) +
         ",\"incarnation\":" + std::to_string(state_.incarnation) +
         ",\"tx_state\":" + std::to_string(int(tx_.state()));
    j += ",\"graph_captured\":" + std::string(graph_guard_.captured ? "true" : "false");
    j += ",\"graph_valid\":" + std::string(graph_guard_.is_valid(
                                             gen, tx_.active_layout_epoch())
                                         ? "true" : "false");
    j += ",\"retired_pending\":" + std::to_string(retired_.size()) +
         ",\"dlopen_count\":" + std::to_string(dlopen_count_) +
         ",\"dlclose_count\":" + std::to_string(dlclose_count_) +
         ",\"last_error\":\"" + esc(last_error_) + "\"}";
    return j;
  }
  ~InklingLogicHotLoader() {
    for (void* h : retired_) close_handle(h);
    if (slot_.dynamic && slot_.handle) close_handle(slot_.handle);
  }
 private:
  struct Slot {
    const InklingLogicPluginV1* plugin = nullptr;
    void* handle = nullptr;
    std::string path, sha256;
    bool dynamic = false;
  };
  static std::string esc(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (char c : s) { if (c == '"' || c == '\\') o.push_back('\\'); o.push_back(c); }
    return o;
  }
  void close_handle(void* h) noexcept {
    if (h && dlclose(h) == 0) ++dlclose_count_;
  }
  void retire_active() {
    if (slot_.dynamic && slot_.handle) retired_.push_back(slot_.handle);
  }
  TwoPhaseCommitMachine tx_;
  CudaGraphGuard graph_guard_;
  RuntimeStateHeader state_;
  const InklingLogicPluginV1* builtin_ = nullptr;
  const InklingLogicPluginV1* active_ = nullptr;
  Slot slot_;
  std::vector<void*> retired_;
  uint64_t tx_seq_ = 0, dlopen_count_ = 0, dlclose_count_ = 0;
  std::string last_error_;
};
#endif  // UMM_LOGIC_ENABLE_LOADER
}  // namespace umminfer::inkling2
