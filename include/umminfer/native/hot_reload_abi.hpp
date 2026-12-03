// SPDX-License-Identifier: Apache-2.0
//
// P3 Hot-Reload ABI for native C++/CUDA stages (see
// docs/hot-reload-architecture.md, section 3.3).
//
// This header is pure C++20 and depends on no CUDA runtime header, so the
// host unit tests compile with a plain C++ compiler. The CUDA engine includes
// it through native/qwen38/engine.hpp.
#pragma once

#include <cstdint>
#include <string>

namespace umminfer::native_hot_reload {

// Bump only when the ABI layout of RuntimeStateHeader or the reload protocol
// changes in a backward-incompatible way.
inline constexpr uint32_t kHotReloadAbiVersion = 1;

// Action ladder rungs from docs/hot-reload-architecture.md section 2.
// The numeric values are part of the ABI and must stay stable.
enum class HotReloadRung : uint8_t {
  kConfig = 0,         // L0: thresholds only, snapshot swap, no drain
  kControlPlane = 1,   // L1: control-plane binary/handlers, process respawn
  kLogicReload = 2,    // L2: Python stateless logic module, 2PC
  kNativeKernel = 3,   // L3: C++ scheduler .so / CUDA module, graph guard
  kColdRestart = 4,    // L4: layout/format/topology/ABI break, refused in place
};

// L0-L3 can be applied by a live reload transaction. L4 is fail-closed: the
// caller must tear the process down and restart.
constexpr bool rung_allows_hot_reload(HotReloadRung r) noexcept {
  return r != HotReloadRung::kColdRestart;
}

// Only an L3 native kernel/logic generation change bakes new kernel pointers
// and device addresses into captured cudaGraphExec_t instances, so only L3
// requires graph invalidation and recapture.
constexpr bool rung_requires_graph_recapture(HotReloadRung r) noexcept {
  return r == HotReloadRung::kNativeKernel;
}

// C-layout POD header that resident State Units (weights, KV/prefix pools,
// streams, transport, ledger) expose to reloadable Logic Units. The state
// units survive every hot reload; only the generation counters move.
struct RuntimeStateHeader {
  uint32_t abi_version = kHotReloadAbiVersion;
  uint64_t state_layout_epoch = 1;  // Bump on KV/layout/topology changes (L4)
  uint64_t logic_generation = 1;    // Bump on every committed logic/kernel swap
  uint64_t incarnation = 1;         // Monotonic reload ledger counter
};

// O(1) per-slot CUDA Graph guard. A captured graph bakes kernel function
// pointers and device addresses into the cudaGraphExec_t; replaying it under
// a newer logic generation or layout epoch is unsafe. The steady-state check
// is one bool read plus two 64-bit compares.
struct CudaGraphGuard {
  uint64_t captured_logic_gen = 0;
  uint64_t captured_layout_epoch = 0;
  bool captured = false;

  constexpr bool is_valid(uint64_t active_logic_gen,
                          uint64_t active_layout_epoch) const noexcept {
    return captured && captured_logic_gen == active_logic_gen &&
           captured_layout_epoch == active_layout_epoch;
  }

  void mark_captured(uint64_t logic_gen, uint64_t layout_epoch) noexcept {
    captured_logic_gen = logic_gen;
    captured_layout_epoch = layout_epoch;
    captured = true;
  }

  void reset() noexcept {
    captured_logic_gen = 0;
    captured_layout_epoch = 0;
    captured = false;
  }
};

// Counters for the graph guard inspection API. Counter fields are updated by
// the engine decode owner thread; the snapshot getter loads the active
// generation/epoch from the engine atomics.
struct CudaGraphGuardStats {
  uint64_t replays = 0;
  uint64_t captures = 0;
  uint64_t guard_invalidations = 0;
  uint64_t active_logic_gen = 1;
  uint64_t active_layout_epoch = 1;
};

// Live phase of a TwoPhaseCommitMachine transaction.
enum class TwoPhaseState : uint8_t {
  kIdle = 0,
  kPrepared = 1,
  kCommitted = 2,  // Terminal outcome of the last commit (last_outcome())
  kAborted = 3,   // Terminal outcome of the last abort (last_outcome())
};

// Minimal deterministic 2PC participant for one native reload transaction.
// The machine owns no heap storage of its own: error text is written into the
// caller-provided string. All mutations are plain integer state; the engine
// pairs generation bumps with its atomic guard counters.
class TwoPhaseCommitMachine {
 public:
  TwoPhaseCommitMachine() noexcept = default;

  // Validate and stage a transaction. Fail-closed rejection when:
  //  - rung is kColdRestart (L4 must cold-restart),
  //  - expected_layout_epoch does not match the active layout,
  //  - target_gen is not strictly greater than active_logic_generation(),
  //  - another transaction is already prepared (concurrent overlap).
  // On rejection `error` receives a short reason and no state changes.
  bool prepare(uint64_t tx_id, uint64_t target_gen,
               uint64_t expected_layout_epoch, HotReloadRung rung,
               std::string& error) {
    if (state_ == TwoPhaseState::kPrepared) {
      error = "prepare rejected: a transaction is already prepared";
      return false;
    }
    if (!rung_allows_hot_reload(rung)) {
      error = "prepare rejected: L4 cold restart required";
      return false;
    }
    if (expected_layout_epoch != active_layout_epoch_) {
      error = "prepare rejected: layout epoch mismatch";
      return false;
    }
    if (target_gen <= active_logic_gen_) {
      error = "prepare rejected: target logic generation is not monotonic";
      return false;
    }
    staged_tx_id_ = tx_id;
    staged_gen_ = target_gen;
    staged_layout_epoch_ = expected_layout_epoch;
    staged_rung_ = rung;
    state_ = TwoPhaseState::kPrepared;
    last_outcome_ = TwoPhaseState::kIdle;
    error.clear();
    return true;
  }

  // Commit the prepared transaction: advance the active logic generation and
  // increment the incarnation. The machine returns to kIdle. A wrong or
  // missing tx id is rejected and leaves the prepared transaction intact.
  bool commit(uint64_t tx_id, std::string& error) {
    if (state_ != TwoPhaseState::kPrepared) {
      error = "commit rejected: no transaction is prepared";
      return false;
    }
    if (tx_id != staged_tx_id_) {
      error = "commit rejected: transaction id mismatch";
      return false;
    }
    active_logic_gen_ = staged_gen_;
    ++incarnation_;
    last_committed_tx_id_ = staged_tx_id_;
    clear_staged();
    state_ = TwoPhaseState::kIdle;
    last_outcome_ = TwoPhaseState::kCommitted;
    error.clear();
    return true;
  }

  // Discard the staged transaction. Idempotent: repeating abort for the same
  // tx id, or aborting an unknown tx id, is a no-op and never changes the
  // active generation or incarnation.
  void abort(uint64_t tx_id) noexcept {
    if (state_ != TwoPhaseState::kPrepared || tx_id != staged_tx_id_) {
      return;
    }
    clear_staged();
    state_ = TwoPhaseState::kIdle;
    last_outcome_ = TwoPhaseState::kAborted;
  }

  TwoPhaseState state() const noexcept { return state_; }
  // Terminal outcome of the most recent commit/abort; kIdle before any
  // terminal transition or after a new prepare.
  TwoPhaseState last_outcome() const noexcept { return last_outcome_; }
  uint64_t active_logic_generation() const noexcept {
    return active_logic_gen_;
  }
  uint64_t active_layout_epoch() const noexcept {
    return active_layout_epoch_;
  }
  uint64_t incarnation() const noexcept { return incarnation_; }
  uint64_t last_committed_tx_id() const noexcept {
    return last_committed_tx_id_;
  }
  uint64_t staged_tx_id() const noexcept { return staged_tx_id_; }

 private:
  void clear_staged() noexcept {
    staged_tx_id_ = 0;
    staged_gen_ = 0;
    staged_layout_epoch_ = 0;
    staged_rung_ = HotReloadRung::kConfig;
  }

  TwoPhaseState state_ = TwoPhaseState::kIdle;
  TwoPhaseState last_outcome_ = TwoPhaseState::kIdle;
  uint64_t active_logic_gen_ = 1;
  uint64_t active_layout_epoch_ = 1;
  uint64_t incarnation_ = 1;
  uint64_t last_committed_tx_id_ = 0;
  uint64_t staged_tx_id_ = 0;
  uint64_t staged_gen_ = 0;
  uint64_t staged_layout_epoch_ = 0;
  HotReloadRung staged_rung_ = HotReloadRung::kConfig;
};

}  // namespace umminfer::native_hot_reload
