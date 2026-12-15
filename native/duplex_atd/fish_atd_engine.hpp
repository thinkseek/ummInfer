// SPDX-License-Identifier: Apache-2.0
// Streaming turn-decision decode chain (port of decode_chain.py) and the
// FishAtdEngine interface. The CUDA implementation lives in fish_atd_engine.cu.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fish_atd_config.hpp"

namespace fish_atd {

inline constexpr const char* kBgSilent = "<|background_user_silent|>";
inline constexpr const char* kBgSpeak = "<|background_user_speak|>";
inline constexpr const char* kBgThirdParty = "<|background_third_party|>";
inline constexpr const char* kEvTaken = "<|user_turn_taken|>";
inline constexpr const char* kEvBackchannel = "<|user_backchannel|>";
inline constexpr const char* kEvEager = "<|user_turn_end_eager|>";
inline constexpr const char* kEvResumed = "<|user_turn_resumed|>";
inline constexpr const char* kEvTurnEnd = "<|user_turn_end|>";

inline const std::vector<std::string>& turn_token_order() {
  static const std::vector<std::string> v = {
      kBgSilent, kBgSpeak, kBgThirdParty, kEvTaken, kEvBackchannel,
      kEvEager, kEvResumed, kEvTurnEnd};
  return v;
}
inline const std::vector<std::string>& event_tokens() {
  static const std::vector<std::string> v = {
      kEvTaken, kEvBackchannel, kEvEager, kEvResumed, kEvTurnEnd};
  return v;
}

bool is_voice(const std::string& tok);
bool is_background(const std::string& tok);
// CLASS_BACKGROUND mapping for raw background classification.
std::string class_background(const std::string& token);

struct AggregatorParams {
  double theta = 0.6;
  double theta_ev = 0.2;
  int tol = 2;
  std::string voice_rearm = kEvEager;
};

// Two-Chunk Aggregator. probs are the 8 probabilities in turn_token_order().
struct Aggregator {
  AggregatorParams p;
  int k = 0;
  std::vector<float> prev;  // empty on first step
  std::array<int, 5> anchor;
  std::array<int, 5> ref;
  std::array<bool, 5> voice_since;

  explicit Aggregator(AggregatorParams params = {}) : p(params) { reset(); }
  void reset();
  bool is_open(int event_idx, int k) const;
  // Returns (output token, rule or "").
  std::pair<std::string, std::string> step(const std::string& token,
                                           const std::vector<float>& probs);
};

struct StateMachine {
  int k_confirm = 2;
  int max_silent_chunks = 6;
  int confirm_extra = 1;
  bool turn = false;
  bool pending = false;
  int n_no_onset = 0;
  int n_since_eager = 0;
  bool voice_since_commit = false;

  StateMachine(int kc = 2, int ms = 6, int ce = 1)
      : k_confirm(kc), max_silent_chunks(ms), confirm_extra(ce) {
    reset();
  }
  void reset();
  void commit();
  void arm();
  std::pair<std::string, std::string> step(const std::string& token);
};

struct ResetDue {
  std::string reason;
  std::string prefix;
  int ctx_chunks;
};

struct ResetPolicy {
  int hard_limit = 2000;
  int soft_limit = 906;
  int quiet_chunks = 6;
  std::string initial_state = kBgSilent;
  int ctx_chunks = 0;
  std::string last_background = kBgSilent;

  ResetPolicy() = default;
  ResetPolicy(int hard, int soft, int quiet, std::string initial)
      : hard_limit(hard),
        soft_limit(soft),
        quiet_chunks(quiet),
        initial_state(std::move(initial)),
        last_background(initial_state) {}
  void reset(const std::string* initial_state = nullptr);
  // Returns reset reason/prefix when due; otherwise empty optional-like via bool.
  bool check_after_chunk(const std::string& raw_token, bool no_turn, int n_no_onset,
                         ResetDue& due);
};

struct ChunkOutput {
  int chunk = 0;
  int engine_chunk = 0;
  int ctx_chunk = 0;
  double t_end_s = 0.0;
  std::string state;  // "<|asst_playing|>" / "<|asst_idle|>"
  std::string raw_token;
  std::string aggregated_token;
  std::string decoded_token;
  std::string aggregator_rule;  // empty when null
  std::string state_machine_rule;
  std::string reset_reason;  // empty when none
  std::array<float, 8> logits{};
  std::array<float, 8> probs{};
  double step_ms = 0.0;
};

// Streaming engine. The CUDA implementation is compiled only with
// -DUMM_DUPLEX_ATD_CUDA=ON; the host build links the decode-chain logic only.
class FishAtdEngine {
 public:
  FishAtdEngine();
  ~FishAtdEngine();

  // Loads config + weights from a model directory. With CUDA disabled this
  // throws; configuration can still be inspected via FishAtdConfig::load.
  void load(const std::string& model_dir, int preroll_chunks = -1);
  void reset(int preroll_chunks = -1);

  // One session chunk. `pcm` follows the quickstart slicing contract: the first
  // call after reset takes 5360 samples (5120 + 240 overhang) when
  // preroll_chunks == 0, or 5360 when preroll > 0; later calls take 5120.
  // `playing` is the assistant-state token for this chunk.
  ChunkOutput step(const float* pcm, int n, bool playing = false);

  // Documented 320 ms entry point: the framing slice for one session chunk
  // (5360 samples on the first call, 5120 afterwards), identical to step().
  ChunkOutput step_chunk_320ms(const float* pcm_320ms, int n,
                              bool playing = false) {
    return step(pcm_320ms, n, playing);
  }

  // Override the session reset thresholds (used by the multiturn fixture).
  void set_reset_limits(int soft_chunks, int hard_chunks, int quiet_chunks);

  // Run a few zero-audio engine chunks and reset (kernel warmup).
  void warmup(int chunks = 3);

  const FishAtdConfig& config() const;
  int session_chunk() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- Decode chain implementation (port of decode_chain.py) -----------------
inline bool is_voice(const std::string& t) {
  return t == kBgSpeak || t == kEvTaken || t == kEvResumed || t == kEvBackchannel;
}
inline bool is_background(const std::string& t) {
  return t == kBgSilent || t == kBgSpeak || t == kBgThirdParty;
}
inline std::string class_background(const std::string& t) {
  if (t == kEvTurnEnd || t == kEvEager) return kBgSilent;
  if (t == kEvTaken || t == kEvResumed || t == kEvBackchannel) return kBgSpeak;
  return t;
}

inline void Aggregator::reset() {
  k = 0;
  prev.clear();
  anchor.fill(-1);
  ref.fill(-1);
  voice_since.fill(false);
}

inline bool Aggregator::is_open(int ei, int kk) const {
  if (anchor[ei] < 0) return false;
  if (kk - ref[ei] > p.tol) return false;
  if (p.voice_rearm == event_tokens()[ei] && voice_since[ei]) return false;
  return true;
}

inline std::pair<std::string, std::string> Aggregator::step(
    const std::string& token, const std::vector<float>& probs) {
  const auto& order = turn_token_order();
  auto idx_of = [&](const std::string& ev) {
    return static_cast<int>(std::find(order.begin(), order.end(), ev) - order.begin());
  };
  int idx[5];
  for (int e = 0; e < 5; ++e) idx[e] = idx_of(event_tokens()[e]);
  int kk = k;
  std::string out = class_background(token);
  struct Cand {
    double score;
    float pk;
    int e;
  };
  std::vector<Cand> cands;
  for (int e = 0; e < 5; ++e) {
    float pk = probs[idx[e]];
    double score = static_cast<double>(pk) + (prev.empty() ? 0.0 : prev[idx[e]]);
    bool open = is_open(e, kk);
    if (score >= p.theta && !open) {
      cands.push_back({score, pk, e});
    } else if (open && pk >= p.theta_ev) {
      ref[e] = kk;
    }
  }
  if (!cands.empty()) {
    int best = 0;
    for (int i = 1; i < (int)cands.size(); ++i) {
      // Python max() over (score, pk, e) tuples.
      if (cands[i].score > cands[best].score ||
          (cands[i].score == cands[best].score &&
           (cands[i].pk > cands[best].pk ||
            (cands[i].pk == cands[best].pk && cands[i].e > cands[best].e))))
        best = i;
    }
    int chosen = cands[best].e;
    out = event_tokens()[chosen];
    anchor[chosen] = ref[chosen] = kk;
    voice_since[chosen] = false;
  }
  if (is_voice(out)) {
    for (int e = 0; e < 5; ++e) {
      if (anchor[e] >= 0 && kk > anchor[e]) voice_since[e] = true;
    }
  }
  prev = probs;
  ++k;
  if (out == token) return {out, ""};
  // CLASS_BACKGROUND keys are the five event tokens: an event out means a
  // candidate fired; a background out is the raw event's class suppression.
  bool out_is_event =
      std::find(event_tokens().begin(), event_tokens().end(), out) != event_tokens().end();
  return {out, out_is_event ? "aggregator_fired" : "aggregator_suppressed"};
}

inline void StateMachine::reset() {
  turn = false;
  pending = false;
  n_no_onset = 0;
  n_since_eager = 0;
  voice_since_commit = false;
}
inline void StateMachine::commit() {
  turn = false;
  pending = false;
  n_no_onset = 0;
  n_since_eager = 0;
  voice_since_commit = false;
}
inline void StateMachine::arm() {
  pending = true;
  n_since_eager = 0;
}

inline std::pair<std::string, std::string> StateMachine::step(const std::string& token) {
  bool voice = is_voice(token);
  if (voice) voice_since_commit = true;

  if (!turn) {
    if (token == kEvTaken) {
      turn = true;
      n_no_onset = 0;
    } else if ((token == kEvEager || token == kEvTurnEnd) && !voice_since_commit) {
      return {kBgSilent, token == kEvEager ? "orphan_eager_dropped"
                                           : "orphan_turn_end_dropped"};
    } else if (token == kEvResumed) {
      turn = true;
      n_no_onset = 0;
      return {kBgSpeak, "resumed_on_no_turn_as_speak"};
    } else if (token == kEvEager || token == kEvTurnEnd) {
      turn = true;
      if (token == kEvEager) arm();
      else commit();
    }
    return {token, ""};
  }

  if (pending) {
    if (voice) {
      n_no_onset = 0;
      pending = false;
      if (token == kEvResumed) return {kEvResumed, ""};
      return {kEvResumed, "resumed_written"};
    }
    if (token == kEvTurnEnd) {
      commit();
      return {token, ""};
    }
    ++n_since_eager;
    ++n_no_onset;
    if (n_since_eager >= k_confirm + confirm_extra) {
      commit();
      return {kEvTurnEnd, "eager_confirm_turn_end"};
    }
    if (token == kEvEager) return {kBgSilent, "duplicate_eager_masked"};
    return {token, ""};
  }

  if (token == kEvEager) {
    arm();
  } else if (token == kEvTaken || token == kEvBackchannel || token == kEvResumed) {
    n_no_onset = 0;
    return {kBgSpeak, "in_turn_event_masked"};
  } else if (token == kEvTurnEnd) {
    commit();
  } else if (voice) {
    n_no_onset = 0;
  } else {
    ++n_no_onset;
    if (max_silent_chunks != 0 && n_no_onset >= max_silent_chunks) {
      commit();
      return {kEvTurnEnd, "silence_timeout_turn_end"};
    }
  }
  return {token, ""};
}

inline void ResetPolicy::reset(const std::string* initial_state) {
  ctx_chunks = 0;
  last_background = initial_state ? *initial_state : this->initial_state;
}

inline bool ResetPolicy::check_after_chunk(const std::string& raw_token, bool no_turn,
                                           int n_no_onset, ResetDue& due) {
  if (is_background(raw_token)) last_background = raw_token;
  ++ctx_chunks;
  std::string reason;
  if (ctx_chunks >= hard_limit) reason = "hard";
  else if (ctx_chunks > soft_limit && no_turn && n_no_onset >= quiet_chunks)
    reason = "quiet";
  else return false;
  due = {reason, last_background, ctx_chunks};
  ctx_chunks = 0;
  return true;
}

}  // namespace fish_atd
