// SPDX-License-Identifier: Apache-2.0
// Pure C++20 implementation of the training-free, exact same-budget
// `visual_shared` (+ opt-in `gate_vn` / `snorm_pow` / `FACL`) streaming visual
// KV retention policy (reproducing RenaGao/streaming_memory_training#1).
//
// Designed for continuous real-time video/screen watching under a strict fixed
// KV budget (e.g. 2K / 4K / 8K tokens) with zero over-budget drift:
//   1. Opening header sink pinning (`sink_tokens`, default 8, score >= 1e6) so
//      the clean opening prompt header is never evicted.
//   2. Mid-stream non-visual delimiter/timestamp sink suppression
//      (`token_id != visual_token_id`, scaled by `nonvis_scale`, default 0.0).
//   3. Cross-layer & cross-head shared visual ranking (`shared_all = true`) so
//      every active store layer & KV head retains aligned temporal visual slots.
//   4. Optional `vnorm_pow` (||V||_2^p weighting), `gate_pow` (query output
//      gate weighting), `snorm_pow` (recent-window softmax renormalization),
//      and same-sum per-layer `facl` capacity factors (`over_base_max <= 0`).
//   5. Strict chronological order preservation after top-C eviction.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace umminfer::kv_cache {

enum class StreamingKvAlgo {
  kBase = 0,         // Per-head top-C later-use eviction (stream100 baseline)
  kVisualShared = 1, // PR #1 visual_shared (+ optional gate_vn / snorm_pow)
};

struct VisualSharedConfig {
  StreamingKvAlgo algo = StreamingKvAlgo::kVisualShared;
  int num_full_layers = 0;   // Number of full-attention KV layers
  int num_kv_heads = 0;      // KV heads per full-attention layer
  int visual_token_id = -1;  // Token ID marking visual patches (VTOK)

  // Budget geometry (exact same-budget contract: over_base_max <= 0).
  int budget_tokens = 4096;  // Target per-layer average KV budget (e.g. 2K/4K/8K)
  int recent_window = 512;   // WN: protected recent streaming tokens
  int prefix_tokens = 0;     // P: fixed text prefix kept before store
  // Minimum number of newest complete visual frames kept 100% UNCOMPRESSED in
  // the recent tail (`rtok_`) and never pushed into the lossy evicted store
  // (subject to strict budget safety so `over_base_max <= 0` always holds).
  int min_recent_visual_chunks = 0;

  // visual_shared hyperparameters (PR #1 verified defaults).
  float nonvis_scale = 0.0f;  // Suppress mid-stream non-visual sinks
  int sink_tokens = 8;        // Pin first N stream tokens (clean opening header)
  bool shared_all = true;     // Sum scores across active store layers & KV heads
  float gate_pow = 0.0f;      // Optional q_proj gate weighting (1.0 for gate_vn)
  float vnorm_pow = 0.0f;     // Optional ||V||_2 weighting (1.0 for gate_vn)
  float snorm_pow = 0.0f;     // Optional recent-window softmax renorm (0.5)

  // Per-layer store capacity factors (e.g. [2,2,...,0,0]). Empty => default
  // first half = 2, second half = 0 (matching m100lib.FACL).
  std::vector<int> facl;

  static constexpr float kSinkScore = 1e6f;
  // Score applied to pinned interactive dialogue chunks (user/tool/assistant
  // turns) so PR #1 `nonvis_scale = 0.0` NEVER evicts conversation history when
  // visual frames compact, while staying strictly below initial system sinks.
  static constexpr float kDialoguePinScore = 5e5f;
};

struct VisualSharedStats {
  int64_t chunks_processed = 0;
  int64_t evictions = 0;
  int64_t sink_pinned = 0;
  int64_t nonvis_suppressed = 0;
  int64_t over_base_max = 0;
  int last_total_kv = 0;
  int last_base_budget = 0;
};

// Mass-normalized entropy in [0, 1], scale-invariant over large cumulative u_j.
inline double score_entropy_mass(const float* scores, int heads, int n) {
  if (scores == nullptr || heads <= 0 || n <= 0) return 0.0;
  const double inv_log_n = n > 1 ? (1.0 / std::log(static_cast<double>(n))) : 0.0;
  double total_h = 0.0;
  for (int h = 0; h < heads; ++h) {
    const float* row = scores + static_cast<size_t>(h) * n;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      if (row[i] > 0.0f && std::isfinite(row[i])) sum += row[i];
    }
    if (sum <= 0.0) continue;
    double ent = 0.0;
    for (int i = 0; i < n; ++i) {
      const double w = (row[i] > 0.0f && std::isfinite(row[i])) ? row[i] : 0.0;
      const double p = std::max(w / sum, 1e-12);
      ent -= (w / sum) * std::log(p);
    }
    if (n > 1) ent *= inv_log_n;
    total_h += std::clamp(ent, 0.0, 1.0);
  }
  return total_h / static_cast<double>(heads);
}

// Exact-sum integer cap allocation with [floor(lo*C_j), ceil(hi*C_j)] clamp.
inline std::vector<int> allocate_exact_caps(const std::vector<int>& default_caps,
                                            const std::vector<double>& weights,
                                            double lo = 0.5, double hi = 1.5) {
  const size_t n = default_caps.size();
  if (n == 0) return {};
  int total = 0;
  for (int c : default_caps) total += c;

  std::vector<int> lo_b(n), hi_b(n);
  int sum_lo = 0, sum_hi = 0;
  for (size_t j = 0; j < n; ++j) {
    lo_b[j] = std::max(0, static_cast<int>(std::floor(lo * default_caps[j])));
    hi_b[j] = std::max(lo_b[j],
                       static_cast<int>(std::ceil(hi * default_caps[j])));
    sum_lo += lo_b[j];
    sum_hi += hi_b[j];
  }
  if (sum_lo > total || sum_hi < total) {
    std::fill(lo_b.begin(), lo_b.end(), 0);
    std::fill(hi_b.begin(), hi_b.end(), total);
  }

  std::vector<double> w(n, 0.0);
  double sw = 0.0;
  for (size_t j = 0; j < n; ++j) {
    w[j] = (j < weights.size() && weights[j] > 0.0) ? weights[j] : 0.0;
    sw += w[j];
  }
  if (sw <= 0.0) {
    std::fill(w.begin(), w.end(), 1.0);
    sw = static_cast<double>(n);
  }
  std::vector<double> target(n);
  for (size_t j = 0; j < n; ++j) target[j] = total * (w[j] / sw);

  std::vector<int> out = lo_b;
  int sum_out = 0;
  for (int v : out) sum_out += v;
  const int leftover = total - sum_out;
  for (int step = 0; step < leftover; ++step) {
    double best = -1e300;
    int best_j = -1;
    for (size_t j = 0; j < n; ++j) {
      if (out[j] < hi_b[j]) {
        const double d = target[j] - static_cast<double>(out[j]);
        if (d > best) {
          best = d;
          best_j = static_cast<int>(j);
        }
      }
    }
    if (best_j < 0) throw std::runtime_error("allocate_exact_caps: no room");
    out[static_cast<size_t>(best_j)] += 1;
  }
  return out;
}

// Per-layer physical slot compaction plan produced after each streaming chunk.
// `keep_cols[h]` lists the exact surviving column indices in [0, cur_len)
// sorted strictly chronologically: [0..P-1] + kept store cols + recent cols.
struct LayerEvictionPlan {
  int layer_idx = 0;
  bool changed = false;
  int old_len = 0;
  int new_len = 0;
  // When shared_all=true, all heads share head 0's identical column indices!
  std::vector<std::vector<int>> keep_cols;  // [num_kv_heads][new_len]
};

// Stateful streaming visual memory controller tracking exact token positions,
// chunk boundaries, later-use scores, and visual_shared retention across an
// unbounded real-time video/screen stream under a strict fixed KV budget.
class VisualSharedKvController {
 public:
  explicit VisualSharedKvController(VisualSharedConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.num_full_layers <= 0 || cfg_.num_kv_heads <= 0) {
      throw std::invalid_argument(
          "VisualSharedKvController requires positive layers and kv heads");
    }
    if (cfg_.nonvis_scale < 0.0f || cfg_.sink_tokens < 0 ||
        cfg_.gate_pow < 0.0f || cfg_.vnorm_pow < 0.0f ||
        cfg_.snorm_pow < 0.0f) {
      throw std::invalid_argument("negative visual_shared hyperparameter");
    }
    if (cfg_.facl.empty()) {
      cfg_.facl.assign(static_cast<size_t>(cfg_.num_full_layers), 0);
      const int half = std::max(1, cfg_.num_full_layers / 2);
      for (int j = 0; j < half; ++j) cfg_.facl[j] = 2;
    } else if (static_cast<int>(cfg_.facl.size()) != cfg_.num_full_layers) {
      throw std::invalid_argument("facl length must match num_full_layers");
    }
    reset();
  }

  void reset() {
    const size_t L = static_cast<size_t>(cfg_.num_full_layers);
    const size_t H = static_cast<size_t>(cfg_.num_kv_heads);
    otok_.assign(L, std::vector<std::vector<int>>(H));
    oscr_.assign(L, std::vector<std::vector<float>>(H));
    ruse_.assign(L, std::vector<std::vector<float>>(H));
    rtok_.clear();
    rchk_.clear();
    chunk_has_visual_.clear();
    stream_token_ids_.clear();
    stream_token_pinned_.clear();
    vc_.clear();
    for (int f : cfg_.facl) {
      if (f > 0) vc_[f] = 0;
    }
    next_stream_pos_ = 0;
    next_chunk_id_ = 0;
    stats_ = VisualSharedStats{};
  }

  // Register a newly ingested streaming chunk of length `token_ids.size()`.
  // Call `accumulate_later_use()` for each active layer on the previous recent
  // tokens (indices [0, nprev_recent)), then call `step_evict()` to compact KV.
  int begin_chunk(const std::vector<int>& token_ids, bool pin = false) {
    const int nprev = static_cast<int>(rtok_.size());
    const int chunk_id = next_chunk_id_++;
    const int L_new = static_cast<int>(token_ids.size());
    bool has_visual = false;
    if (cfg_.visual_token_id >= 0) {
      for (int tid : token_ids) {
        if (tid == cfg_.visual_token_id) {
          has_visual = true;
          break;
        }
      }
    }
    chunk_has_visual_[chunk_id] = has_visual ? 1 : 0;
    stream_token_ids_.insert(stream_token_ids_.end(), token_ids.begin(),
                             token_ids.end());
    stream_token_pinned_.insert(stream_token_pinned_.end(),
                                static_cast<size_t>(L_new),
                                static_cast<uint8_t>(pin ? 1 : 0));
    for (int i = 0; i < L_new; ++i) {
      rtok_.push_back(next_stream_pos_++);
      rchk_.push_back(chunk_id);
    }
    for (int j = 0; j < cfg_.num_full_layers; ++j) {
      for (int h = 0; h < cfg_.num_kv_heads; ++h) {
        ruse_[j][h].resize(rtok_.size(), 0.0f);
      }
    }
    return nprev;
  }

  // Accumulate attention mass received by the `nprev` prior recent tokens from
  // the new chunk's sampled queries, applying optional `snorm_pow` and
  // `gate_pow` weighting (matching PR #1 `make_score_step_visual_shared`).
  //
  // `attn_q_to_prev`: [num_q_heads, n_queries, nprev] attention probabilities
  //   over the `nprev` prior recent tokens.
  // `query_gates`: optional [num_q_heads, n_queries] mean(sigmoid(gate)) when
  //   `gate_pow > 0` (may be nullptr when `gate_pow == 0`).
  void accumulate_later_use(int layer_idx, int num_q_heads, int n_queries,
                            int nprev, const float* attn_q_to_prev,
                            const float* query_gates = nullptr) {
    if (nprev <= 0 || n_queries <= 0 || attn_q_to_prev == nullptr) return;
    if (layer_idx < 0 || layer_idx >= cfg_.num_full_layers) return;
    if (cfg_.facl[layer_idx] == 0) return;

    const int kv_h = cfg_.num_kv_heads;
    const int q_per_kv = std::max(1, num_q_heads / kv_h);
    const float snorm_p = cfg_.snorm_pow;
    const float gate_p = cfg_.gate_pow;

    for (int qh = 0; qh < num_q_heads; ++qh) {
      const int kvh = std::min(kv_h - 1, qh / q_per_kv);
      float* dst = ruse_[layer_idx][kvh].data();
      for (int qi = 0; qi < n_queries; ++qi) {
        const float* row =
            attn_q_to_prev +
            (static_cast<size_t>(qh) * n_queries + qi) * nprev;
        float scale = 1.0f;
        if (snorm_p > 0.0f) {
          float sum = 0.0f;
          for (int p = 0; p < nprev; ++p) sum += row[p];
          const float denom = std::max(sum, 1e-6f);
          scale /= (snorm_p == 1.0f ? denom : std::pow(denom, snorm_p));
        }
        if (gate_p > 0.0f && query_gates != nullptr) {
          const float gw =
              std::max(0.0f, query_gates[static_cast<size_t>(qh) * n_queries + qi]);
          scale *= (gate_p == 1.0f ? gw : std::pow(gw, gate_p));
        }
        for (int p = 0; p < nprev; ++p) dst[p] += row[p] * scale;
      }
    }
  }

  // Simplified direct score addition for callers that already reduced Q-heads
  // to [num_kv_heads, nprev] on GPU.
  void accumulate_later_use_kv(int layer_idx, int nprev,
                               const float* kv_scores) {
    if (nprev <= 0 || kv_scores == nullptr) return;
    if (layer_idx < 0 || layer_idx >= cfg_.num_full_layers) return;
    if (cfg_.facl[layer_idx] == 0) return;
    for (int h = 0; h < cfg_.num_kv_heads; ++h) {
      const float* src = kv_scores + static_cast<size_t>(h) * nprev;
      float* dst = ruse_[layer_idx][h].data();
      for (int p = 0; p < nprev; ++p) dst[p] += src[p];
    }
  }

  // Compute the exact number of oldest recent-window tokens that will leave
  // into the score-ranked store on the next `step_evict()` call.
  int peek_leaving_count() const noexcept {
    int total_vis_chunks = 0;
    if (cfg_.min_recent_visual_chunks > 0) {
      int last_c = -1;
      for (int c : rchk_) {
        if (c != last_c) {
          last_c = c;
          auto it = chunk_has_visual_.find(c);
          if (it != chunk_has_visual_.end() && it->second != 0) {
            ++total_vis_chunks;
          }
        }
      }
    }
    const int max_safe_rec =
        std::max(cfg_.recent_window, cfg_.budget_tokens - cfg_.prefix_tokens - 512);
    int nf = 0;
    while (true) {
      const int rem = static_cast<int>(rchk_.size()) - nf;
      if (rem <= cfg_.recent_window) break;
      const int min_chk = rchk_[nf];
      bool has_other_chunk = false;
      for (size_t i = static_cast<size_t>(nf); i < rchk_.size(); ++i) {
        if (rchk_[i] != min_chk) {
          has_other_chunk = true;
          break;
        }
      }
      if (!has_other_chunk) break;
      bool min_is_visual = false;
      if (cfg_.min_recent_visual_chunks > 0) {
        auto it = chunk_has_visual_.find(min_chk);
        min_is_visual = (it != chunk_has_visual_.end() && it->second != 0);
        if (min_is_visual && total_vis_chunks <= cfg_.min_recent_visual_chunks &&
            rem <= max_safe_rec) {
          break;
        }
      }
      while (nf < static_cast<int>(rchk_.size()) && rchk_[nf] == min_chk) ++nf;
      if (min_is_visual) --total_vis_chunks;
    }
    return nf;
  }

  // Run one exact same-budget eviction step at chunk end, returning per-layer
  // compaction plans (`keep_cols`).
  // `leaving_vnorms`: optional [num_full_layers][num_kv_heads * nf] L2 norms of
  //   leaving Value vectors when `vnorm_pow > 0`.
  std::vector<LayerEvictionPlan> step_evict(
      const std::vector<std::vector<float>>* leaving_vnorms = nullptr) {
    // 1. Determine how many oldest recent chunks leave the recent window WN.
    const int nf = peek_leaving_count();

    const int nrec = static_cast<int>(rtok_.size()) - nf;
    const int P = cfg_.prefix_tokens;
    const int base = std::max(0, cfg_.budget_tokens - P - nrec);
    for (auto& [f, v] : vc_) v = std::min(f * base, v + nf);

    // 2. Apply visual_shared score preparation to leaving tokens [0..nf).
    if (nf > 0 && cfg_.algo == StreamingKvAlgo::kVisualShared) {
      // Optional ||V||_2^vnorm_pow weighting before shared aggregation.
      if (cfg_.vnorm_pow > 0.0f && leaving_vnorms != nullptr) {
        for (int j = 0; j < cfg_.num_full_layers; ++j) {
          if (cfg_.facl[j] <= 0) continue;
          if (static_cast<size_t>(j) >= leaving_vnorms->size()) continue;
          const auto& vn = (*leaving_vnorms)[j];
          if (vn.size() < static_cast<size_t>(cfg_.num_kv_heads) * nf) continue;
          for (int h = 0; h < cfg_.num_kv_heads; ++h) {
            for (int i = 0; i < nf; ++i) {
              const float nrm = std::max(vn[static_cast<size_t>(h) * nf + i], 1e-3f);
              const float mul = (cfg_.vnorm_pow == 1.0f)
                                    ? nrm
                                    : std::pow(nrm, cfg_.vnorm_pow);
              ruse_[j][h][i] *= mul;
            }
          }
        }
      }

      std::vector<uint8_t> is_sink(static_cast<size_t>(nf), 0);
      std::vector<uint8_t> is_dlg_pin(static_cast<size_t>(nf), 0);
      std::vector<uint8_t> is_nonvis(static_cast<size_t>(nf), 0);
      for (int i = 0; i < nf; ++i) {
        const int pos = rtok_[i];
        if (cfg_.sink_tokens > 0 && pos < cfg_.sink_tokens) {
          is_sink[i] = 1;
          ++stats_.sink_pinned;
        }
        const bool pinned =
            (pos >= 0 && pos < static_cast<int>(stream_token_pinned_.size()) &&
             stream_token_pinned_[pos] != 0);
        if (pinned) {
          is_dlg_pin[i] = 1;
        }
        if (!pinned && cfg_.visual_token_id >= 0 && cfg_.nonvis_scale != 1.0f &&
            pos >= 0 && pos < static_cast<int>(stream_token_ids_.size())) {
          if (stream_token_ids_[pos] != cfg_.visual_token_id) {
            is_nonvis[i] = 1;
            if (!is_sink[i]) ++stats_.nonvis_suppressed;
          }
        }
      }

      if (cfg_.shared_all) {
        std::vector<float> shared(static_cast<size_t>(nf), 0.0f);
        for (int j = 0; j < cfg_.num_full_layers; ++j) {
          if (cfg_.facl[j] <= 0) continue;
          for (int h = 0; h < cfg_.num_kv_heads; ++h) {
            for (int i = 0; i < nf; ++i) shared[i] += ruse_[j][h][i];
          }
        }
        for (int i = 0; i < nf; ++i) {
          if (is_nonvis[i]) shared[i] *= cfg_.nonvis_scale;
          if (is_dlg_pin[i]) {
            shared[i] =
                std::max(shared[i], VisualSharedConfig::kDialoguePinScore);
          }
          if (is_sink[i]) shared[i] = std::max(shared[i], VisualSharedConfig::kSinkScore);
        }
        for (int j = 0; j < cfg_.num_full_layers; ++j) {
          if (cfg_.facl[j] <= 0) continue;
          for (int h = 0; h < cfg_.num_kv_heads; ++h) {
            for (int i = 0; i < nf; ++i) ruse_[j][h][i] = shared[i];
          }
        }
      } else {
        for (int j = 0; j < cfg_.num_full_layers; ++j) {
          if (cfg_.facl[j] <= 0) continue;
          for (int h = 0; h < cfg_.num_kv_heads; ++h) {
            for (int i = 0; i < nf; ++i) {
              float s = ruse_[j][h][i];
              if (is_nonvis[i]) s *= cfg_.nonvis_scale;
              if (is_dlg_pin[i]) {
                s = std::max(s, VisualSharedConfig::kDialoguePinScore);
              }
              if (is_sink[i]) s = std::max(s, VisualSharedConfig::kSinkScore);
              ruse_[j][h][i] = s;
            }
          }
        }
      }
    }

    // 3. Per-layer top-C selection + strict chronological ordering + budget check.
    std::vector<LayerEvictionPlan> plans(static_cast<size_t>(cfg_.num_full_layers));
    int total_kv = 0;
    int base_budget_total = 0;
    std::vector<int> shared_layer0_ki;
    int shared_layer0_facl = -1;
    int shared_layer0_no = -1;
    bool has_shared_layer0 = false;

    for (int j = 0; j < cfg_.num_full_layers; ++j) {
      const int f = cfg_.facl[j];
      const int no = static_cast<int>(otok_[j][0].size());
      const int cur_len = P + no + static_cast<int>(rtok_.size());
      const int r0 = P + no;
      const int capj = (f == 0) ? 0 : std::max(0, std::min(f * base, vc_[f]));
      const int nc = no + nf;

      LayerEvictionPlan& plan = plans[j];
      plan.layer_idx = j;
      plan.old_len = cur_len;
      plan.keep_cols.resize(static_cast<size_t>(cfg_.num_kv_heads));

      const bool did_evict = nc > capj;
      if (did_evict) ++stats_.evictions;

      const bool reuse_layer0 =
          has_shared_layer0 &&
          cfg_.algo == StreamingKvAlgo::kVisualShared && cfg_.shared_all &&
          f == shared_layer0_facl && no == shared_layer0_no;

      // For visual_shared + shared_all, compute layer 0 head 0 once in O(N)
      // (nth_element + monotonic mask instead of O(N log N) partial_sort + sort)
      // and share identically across all heads and matching layers.
      std::vector<int> shared_ki;
      for (int h = 0; h < cfg_.num_kv_heads; ++h) {
        std::vector<int> ctok;
        std::vector<int> ccol;
        std::vector<float> cscr;
        ctok.reserve(nc);
        ccol.reserve(nc);
        cscr.reserve(nc);
        for (int i = 0; i < no; ++i) {
          ctok.push_back(otok_[j][h][i]);
          ccol.push_back(P + i);
          cscr.push_back(oscr_[j][h][i]);
        }
        for (int i = 0; i < nf; ++i) {
          ctok.push_back(rtok_[i]);
          ccol.push_back(r0 + i);
          cscr.push_back(ruse_[j][h][i]);
        }

        std::vector<int> ki;
        if (reuse_layer0) {
          ki = shared_layer0_ki;
        } else if (cfg_.algo == StreamingKvAlgo::kVisualShared && cfg_.shared_all &&
                   h > 0) {
          ki = shared_ki;
        } else {
          if (nc > capj) {
            if (capj > 0) {
              // Cap dialogue-pinned tokens at `capj / 2` (retaining the newest
              // dialogue turns) so even a 500-step overnight session always
              // keeps >=50% of the visual KV store dedicated to live frames.
              const int max_dlg_pin = std::max(1, capj / 2);
              std::vector<int> dlg_indices;
              for (int i = 0; i < nc; ++i) {
                if (cscr[i] == VisualSharedConfig::kDialoguePinScore) {
                  dlg_indices.push_back(i);
                }
              }
              if (static_cast<int>(dlg_indices.size()) > max_dlg_pin) {
                std::nth_element(
                    dlg_indices.begin(),
                    dlg_indices.begin() + max_dlg_pin,
                    dlg_indices.end(),
                    [&](int a, int b) { return ctok[a] > ctok[b]; });
                for (size_t k = static_cast<size_t>(max_dlg_pin);
                     k < dlg_indices.size(); ++k) {
                  cscr[dlg_indices[k]] = 0.0f;
                }
              }
              std::vector<int> order(nc);
              std::iota(order.begin(), order.end(), 0);
              std::nth_element(
                  order.begin(), order.begin() + capj, order.end(),
                  [&](int a, int b) {
                    if (cscr[a] != cscr[b]) return cscr[a] > cscr[b];
                    if (cscr[a] == VisualSharedConfig::kDialoguePinScore) {
                      return ctok[a] > ctok[b];
                    }
                    return ctok[a] < ctok[b];
                  });
              // Linear O(N) chronological gather when ctok is monotonic (100%
              // bit-exact with std::sort on unique token positions!).
              bool mono = true;
              for (int i = 1; i < nc; ++i) {
                if (ctok[i] < ctok[i - 1]) {
                  mono = false;
                  break;
                }
              }
              if (mono) {
                std::vector<uint8_t> keep_mask(static_cast<size_t>(nc), 0);
                for (int t = 0; t < capj; ++t) {
                  keep_mask[static_cast<size_t>(order[static_cast<size_t>(t)])] = 1;
                }
                ki.reserve(static_cast<size_t>(capj));
                for (int i = 0; i < nc; ++i) {
                  if (keep_mask[static_cast<size_t>(i)]) ki.push_back(i);
                }
              } else {
                ki.assign(order.begin(), order.begin() + capj);
                std::sort(ki.begin(), ki.end(),
                          [&](int a, int b) { return ctok[a] < ctok[b]; });
              }
            }
          } else {
            ki.resize(nc);
            std::iota(ki.begin(), ki.end(), 0);
            bool mono = true;
            for (int i = 1; i < nc; ++i) {
              if (ctok[i] < ctok[i - 1]) {
                mono = false;
                break;
              }
            }
            if (!mono) {
              std::sort(ki.begin(), ki.end(),
                        [&](int a, int b) { return ctok[a] < ctok[b]; });
            }
          }
          if (h == 0) {
            shared_ki = ki;
            if (!has_shared_layer0 &&
                cfg_.algo == StreamingKvAlgo::kVisualShared &&
                cfg_.shared_all && f > 0) {
              shared_layer0_ki = ki;
              shared_layer0_facl = f;
              shared_layer0_no = no;
              has_shared_layer0 = true;
            }
          }
        }

        std::vector<int> cols;
        cols.reserve(static_cast<size_t>(P) + ki.size() + nrec);
        for (int i = 0; i < P; ++i) cols.push_back(i);
        for (int idx : ki) cols.push_back(ccol[idx]);
        for (int i = 0; i < nrec; ++i) cols.push_back(r0 + nf + i);

        bool same_identity = (static_cast<int>(cols.size()) == cur_len);
        if (same_identity) {
          for (int i = 0; i < cur_len; ++i) {
            if (cols[i] != i) {
              same_identity = false;
              break;
            }
          }
        }
        if (!same_identity) plan.changed = true;
        plan.new_len = static_cast<int>(cols.size());
        plan.keep_cols[h] = std::move(cols);

        std::vector<int> new_otok;
        std::vector<float> new_oscr;
        new_otok.reserve(ki.size());
        new_oscr.reserve(ki.size());
        for (int idx : ki) {
          new_otok.push_back(ctok[idx]);
          new_oscr.push_back(cscr[idx]);
        }
        otok_[j][h] = std::move(new_otok);
        oscr_[j][h] = std::move(new_oscr);
        ruse_[j][h].erase(ruse_[j][h].begin(), ruse_[j][h].begin() + nf);
      }
      total_kv += plan.new_len;
      base_budget_total +=
          P + nrec + (f > 0 ? std::min(f * base, vc_[f]) : 0);
    }

    for (int i = 0; i < nf; ++i) {
      chunk_has_visual_.erase(rchk_[i]);
    }
    rtok_.erase(rtok_.begin(), rtok_.begin() + nf);
    rchk_.erase(rchk_.begin(), rchk_.begin() + nf);

    const int64_t over = static_cast<int64_t>(total_kv - base_budget_total);
    if (over > 0) {
      throw std::runtime_error("visual_shared KV budget invariant violated: " +
                               std::to_string(total_kv) + " > " +
                               std::to_string(base_budget_total));
    }
    stats_.chunks_processed += 1;
    stats_.over_base_max = std::max(stats_.over_base_max, over);
    stats_.last_total_kv = total_kv;
    stats_.last_base_budget = base_budget_total;
    return plans;
  }

  const VisualSharedConfig& config() const { return cfg_; }
  const VisualSharedStats& stats() const { return stats_; }
  int recent_len() const { return static_cast<int>(rtok_.size()); }
  int store_len(int layer_idx) const {
    return static_cast<int>(otok_[layer_idx][0].size());
  }
  const std::vector<int>& kept_store_positions(int layer_idx, int head = 0) const {
    return otok_[layer_idx][head];
  }

 private:
  VisualSharedConfig cfg_;
  std::vector<std::vector<std::vector<int>>> otok_;    // [L][H][no]
  std::vector<std::vector<std::vector<float>>> oscr_;  // [L][H][no]
  std::vector<std::vector<std::vector<float>>> ruse_;  // [L][H][nrec]
  std::vector<int> rtok_;
  std::vector<int> rchk_;
  std::unordered_map<int, uint8_t> chunk_has_visual_;
  std::vector<int> stream_token_ids_;
  std::vector<uint8_t> stream_token_pinned_;
  std::unordered_map<int, int> vc_;
  int next_stream_pos_ = 0;
  int next_chunk_id_ = 0;
  VisualSharedStats stats_{};
};

}  // namespace umminfer::kv_cache
