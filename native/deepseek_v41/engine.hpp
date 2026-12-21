// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash-1214 100% pure C++/CUDA Hopper (SM90) inference engine.
//
// Architecture (verified against DeepSeek-V4.1-Flash-1214 config.json & model.py):
//   - 40 Transformer layers (hidden=5120, vocab=129280, RMSNorm eps=1e-20)
//   - Delayed 4-stream Hyper-Connections (mHC, hc_mult=4, 20-iter Sinkhorn)
//   - CSA2 Sparse MLA + SWA-128:
//       * kv_source_layer_ids = [2, 8, 14, 20] (compress ratios 2,2,2,1)
//       * index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36] (Top-512)
//       * candidate_source_layer_id = 20 (Top-2048 blocks of 8 -> 16384 pos)
//   - 384-expert Top-6 MXFP4 MoE + 1 shared MXFP8 expert (TP4 inter=576/rank)
//   - Async Host-RAM Engram conditional memory at layers 1 & 14 (202.76 GB in
//     host RAM, 0 GB VRAM, overlapped H2D prefetch on side stream)
//   - 3-layer DSpark k=5 Markov speculative drafter (mtp.0..2, M=6 verify CUDA
//     Graph, 128-expert Top-3 MXFP4 MoE, vocabulary-sharded TP4 Markov head)
//   - 32-layer Vision ViT + 2-layer Aligner (patch=14, downsample=3, <=1024 tok)
//   - Full PR #1 `visual_shared` streaming visual KV memory + lock-free
//     mid-decode live video append matching `umm-native-stage-inkling2` 100%.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace umminfer::deepseek_v41 {

// Core DeepSeek-V4.1-Flash-1214 architecture constants (config.json).
inline constexpr int kHidden = 5120;
inline constexpr int kLayers = 40;
inline constexpr int kQHeads = 64;
inline constexpr int kKVHeads = 1;
inline constexpr int kHeadDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kNopeDim = 448;
inline constexpr int kQLoraRank = 1280;
inline constexpr int kOLoraRank = 1024;
inline constexpr int kOGroups = 8;
inline constexpr int kSwaWindow = 128;

inline constexpr int kHcMult = 4;
inline constexpr int kHcDim = kHcMult * kHidden;  // 20480
inline constexpr int kHcMixOut = (2 + kHcMult) * kHcMult;  // 24
inline constexpr int kHcSinkhornIters = 20;
inline constexpr float kRmsNormEps = 1e-20f;
inline constexpr float kHcEps = 1e-6f;

inline constexpr int kExperts = 384;
inline constexpr int kTopK = 6;
inline constexpr int kMoeInter = 2304;
inline constexpr float kRoutedScalingFactor = 1.5f;
inline constexpr float kSwigluLimit = 10.0f;

inline constexpr int kIndexHeads = 32;
inline constexpr int kIndexHeadDim = 128;
inline constexpr int kIndexTopK = 512;
inline constexpr int kCandSourceLayer = 20;
inline constexpr int kCandTopKBlocks = 2048;
inline constexpr int kCandBlockSize = 8;
inline constexpr int kNumKvSourceSlots = 4;
inline constexpr std::array<int, kNumKvSourceSlots> kKvSourceLayers = {
    2, 8, 14, 20};
inline constexpr std::array<int, 8> kIndexSourceLayers = {
    2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr std::array<int, 2> kEngramLayers = {1, 14};
inline constexpr int kEngramNHeads = 8;
inline constexpr int kEngramHeadDim = 256;
inline constexpr int kEngramTotalCols = 24;   // 3 n-grams (2,3,4) x 8 heads
inline constexpr int kEngramEmbedDim = 6144;  // 24 x 256

// Special token IDs (verified from tokenizer.json; named to avoid colliding
// with dsv41_tokenizer.hpp's constants when both headers are included).
inline constexpr int kVocabSize = 129280;
inline constexpr int kBosId = 0;
inline constexpr int kEosId = 1;
inline constexpr int kPadId = 2;
inline constexpr int kSysTokenId = 128799;
inline constexpr int kUsrTokenId = 128803;
inline constexpr int kAsstTokenId = 128804;
inline constexpr int kThinkOpenTokenId = 128821;
inline constexpr int kThinkCloseTokenId = 128822;
inline constexpr int kDsmlMarkerTokenId = 128825;
inline constexpr int kReminderTokenId = 128828;
inline constexpr int kImgTokenId = 129264;

// DSpark k=5 Markov speculative drafter (mtp.0..2).
inline constexpr int kDsparkLayers = 3;
inline constexpr int kDsparkBlockSize = 5;
inline constexpr int kDsparkVerifyWidth = kDsparkBlockSize + 1;  // 6
inline constexpr int kDsparkNoiseTokenId = 128799;
inline constexpr int kDsparkMarkovRank = 256;
inline constexpr int kDsparkExperts = 128;
inline constexpr int kDsparkTopK = 3;
inline constexpr std::array<int, 3> kDsparkTargetLayers = {37, 38, 39};

// Helper table mapping backbone layer index -> compress_ratio (0, 2, or 1).
inline constexpr int layer_compress_ratio(int layer_idx) noexcept {
  if (layer_idx < 2 || layer_idx >= kLayers) return 0;
  return (layer_idx < 20) ? 2 : 1;
}

// Helper mapping backbone layer index -> compressed KV / indexer-K slot [0..3],
// or -1 for SWA-only layers (0, 1).
inline constexpr int layer_kv_source_slot(int layer_idx) noexcept {
  if (layer_idx < 2) return -1;
  if (layer_idx < 8) return 0;   // layer 2
  if (layer_idx < 14) return 1;  // layer 8
  if (layer_idx < 20) return 2;  // layer 14
  return 3;                      // layer 20
}

inline constexpr bool layer_is_kv_source(int layer_idx) noexcept {
  return layer_idx == 2 || layer_idx == 8 || layer_idx == 14 || layer_idx == 20;
}

inline constexpr bool layer_is_index_source(int layer_idx) noexcept {
  return layer_idx == 2 || layer_idx == 8 || layer_idx == 14 ||
         layer_idx == 20 || layer_idx == 24 || layer_idx == 28 ||
         layer_idx == 32 || layer_idx == 36;
}

inline constexpr int layer_engram_slot(int layer_idx) noexcept {
  if (layer_idx == 1) return 0;
  if (layer_idx == 14) return 1;
  return -1;
}

struct ImageInput {
  // Raw RGB uint8 HWC image bytes (rgb_hwc.size() == height * width * 3).
  std::vector<uint8_t> rgb_hwc;
  int height = 0;
  int width = 0;
};

struct SamplingOptions {
  float temperature = 0.0f;  // 0.0 => deterministic greedy argmax
  float top_p = 1.0f;
  float min_p = 0.05f;       // tail truncation floor when temperature > 0 (0 => off)
  uint64_t seed = 0;
  bool has_seed = false;
};

// Native DeepSeek-V4.1-Flash-1214 reasoning effort control.
// Maps cleanly onto the 1214 chat_template.jinja `thinking_mode` ("chat" vs
// "thinking"), `effort_map` budget (1..100), and stage max-thinking token cap
// so Sky thinks fast & crisp without stalling interactive latency.
enum class ReasoningEffort {
  kNone = 0,
  kMinimal = 1,
  kLow = 2,
  kMedium = 3,
  kHigh = 4,
  kXHigh = 5,
  kMax = 6,
};

struct ReasoningControl {
  ReasoningEffort effort = ReasoningEffort::kLow;
  bool thinking_enabled = true;
  std::string thinking_mode = "thinking";  // "chat" | "thinking"
  std::string effort_name = "low";
  int effort_budget = 50;                  // 1214 Reasoning Effort: {budget}
  int max_thinking_tokens = 256;           // hard stage token budget on <think>
};

inline ReasoningControl resolve_reasoning_control(
    std::string_view effort_spec, int max_thinking_override = -1) {
  std::string s;
  s.reserve(effort_spec.size());
  for (unsigned char c : effort_spec) {
    if (!std::isspace(c)) s.push_back(static_cast<char>(std::tolower(c)));
  }
  ReasoningControl rc;
  if (s.empty() || s == "low") {
    rc.effort = ReasoningEffort::kLow;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "low";
    rc.effort_budget = 50;
    rc.max_thinking_tokens = 256;
  } else if (s == "none" || s == "off" || s == "0" || s == "0.0" ||
             s == "chat" || s == "disabled") {
    rc.effort = ReasoningEffort::kNone;
    rc.thinking_enabled = false;
    rc.thinking_mode = "chat";
    rc.effort_name = "none";
    rc.effort_budget = 75;  // 1214 template value when thinking_mode="chat"
    rc.max_thinking_tokens = 0;
  } else if (s == "minimal") {
    rc.effort = ReasoningEffort::kMinimal;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "minimal";
    rc.effort_budget = 50;
    rc.max_thinking_tokens = 128;
  } else if (s == "medium" || s == "med") {
    rc.effort = ReasoningEffort::kMedium;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "medium";
    rc.effort_budget = 75;  // 1214 updated effort_map["medium"]: 62 -> 75
    rc.max_thinking_tokens = 512;
  } else if (s == "high") {
    rc.effort = ReasoningEffort::kHigh;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "high";
    rc.effort_budget = 75;
    rc.max_thinking_tokens = 1024;
  } else if (s == "xhigh") {
    rc.effort = ReasoningEffort::kXHigh;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "xhigh";
    rc.effort_budget = 75;
    rc.max_thinking_tokens = 2048;
  } else if (s == "max") {
    rc.effort = ReasoningEffort::kMax;
    rc.thinking_enabled = true;
    rc.thinking_mode = "thinking";
    rc.effort_name = "max";
    rc.effort_budget = 100;
    rc.max_thinking_tokens = 4096;
  } else {
    // Numeric compatibility:
    //  - (0.0, 1.0]: legacy Inkling-2 float effort mapped onto 1214 levels
    //  - (1, 100]:   direct 1214 integer budget
    size_t used = 0;
    double val = -1.0;
    try {
      val = std::stod(s, &used);
    } catch (...) {
      throw std::invalid_argument("invalid reasoning effort: " + s);
    }
    if (used != s.size() || val < 0.0 || val > 100.0) {
      throw std::invalid_argument("invalid reasoning effort: " + s);
    }
    if (val == 0.0) {
      return resolve_reasoning_control("none", max_thinking_override);
    } else if (val <= 1.0) {
      if (val <= 0.20) {
        rc = resolve_reasoning_control("minimal", -1);
      } else if (val <= 0.45) {
        rc = resolve_reasoning_control("low", -1);
      } else if (val <= 0.75) {
        rc = resolve_reasoning_control("medium", -1);
      } else if (val <= 0.92) {
        rc = resolve_reasoning_control("high", -1);
      } else {
        rc = resolve_reasoning_control("max", -1);
      }
    } else {
      const int budget = std::clamp(static_cast<int>(val), 1, 100);
      rc.thinking_enabled = true;
      rc.thinking_mode = "thinking";
      rc.effort_budget = budget;
      rc.effort_name = std::to_string(budget);
      if (budget <= 50) {
        rc.effort = ReasoningEffort::kLow;
        rc.max_thinking_tokens = 256;
      } else if (budget <= 75) {
        rc.effort = ReasoningEffort::kMedium;
        rc.max_thinking_tokens = 512;
      } else {
        rc.effort = ReasoningEffort::kHigh;
        rc.max_thinking_tokens = 1536;
      }
    }
  }
  if (max_thinking_override >= 0) {
    rc.max_thinking_tokens = max_thinking_override;
    if (max_thinking_override == 0) {
      rc.thinking_enabled = false;
      rc.thinking_mode = "chat";
      rc.effort = ReasoningEffort::kNone;
    }
  }
  return rc;
}

struct GenResult {
  std::vector<int> ids;
  int prefill_tokens = 0;
  double load_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  int mtp_rounds = 0;       // DSpark k=5 speculative verify rounds
  int mtp_accepted = 0;     // Total accepted draft tokens
  int mtp_fallback_round = 0;
  size_t peak_bytes = 0;
  int prefix_cache_hit_tokens = 0;
  double vision_ms = 0.0;
  int vision_tokens = 0;
  double engram_h2d_ms = 0.0;
};

struct GenerationAborted : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using TokenCallback = std::function<bool(int token_id)>;
using AbortCallback = std::function<bool()>;

class Engine {
 public:
  // Single-GPU constructor (primarily for dev subsets / micro-validation).
  Engine(const std::string& model_dir, int gpu = 0, int max_seq = 16384,
         bool enable_dspark = true, bool use_cuda_graph = true);

  // Full-model zero-NCCL NVSwitch TP=2/TP=4 constructor across explicit GPU
  // ordinals (e.g. {3,4,5,6} on 4xH20). Shards Attention (Q/O), 384-expert
  // MXFP4 MoE (inter_loc=576), shared experts, 129K LM Head, and DSpark
  // 128-expert MoE + Markov Head across all ranks with Lamport NVSwitch P2P
  // All-Reduce and async Host-RAM Engram prefetch on H2D side streams.
  Engine(const std::string& model_dir, const std::vector<int>& tp_gpus,
         int max_seq = 16384, bool enable_dspark = true,
         bool use_cuda_graph = true);

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Text generation (greedy by default; optional temperature/top_p sampling).
  // Stops at EOS (1), max_new_tokens, or abort.
  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_dspark = true, TokenCallback on_token = nullptr,
                     AbortCallback abort_cb = nullptr,
                     const SamplingOptions& sampling = {});

  // Multimodal generation with raw RGB images. Encodes images via pure
  // C++/CUDA 32-layer ViT + 2-layer Aligner on rank 0, broadcasts embeddings
  // across TP ranks, and expands each kImageTokenId (129264) placeholder into
  // `[IMAGE_START] + ([IMAGE]*W + [IMAGE_NEW_LINE])*H + [IMAGE_END]` while
  // setting `image_mask=true` (for MoE `bias_vl`) and `engram_mask=false`.
  GenResult generate_with_images(const std::vector<int>& prompt_ids,
                                 const std::vector<ImageInput>& images,
                                 int max_new_tokens, bool use_dspark = true,
                                 TokenCallback on_token = nullptr,
                                 AbortCallback abort_cb = nullptr,
                                 const SamplingOptions& sampling = {});

  // Single forward pass returning last-position FP32 logits (kVocabSize).
  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call);

  std::vector<float> forward_logits_with_images(
      const std::vector<int>& prompt_ids,
      const std::vector<ImageInput>& images, bool first_call);

  bool vision_encoder_loaded() const;
  bool dspark_loaded() const;
  bool engram_loaded() const;
  int tp_world_size() const;
  int max_seq() const;

  void clear_prefix_cache();
  int preload_prefix(const std::vector<int>& prefix_ids,
                     bool use_dspark = true);
  double load_ms() const;
  size_t peak_bytes() const;
  std::string status_json() const;

  // Continuous PR #1 `visual_shared` streaming visual KV memory (100% wire
  // compatible with `inkling2::Engine` so `umm-infer` gateway switches models
  // seamlessly with zero gateway hacks).
  struct StreamVisualMemoryConfig {
    int budget_tokens = 8192;
    int sink_tokens = 8;
    int recent_window = 1024;
    int min_recent_visual_chunks = 0;
    float nonvis_scale = 1.0f;
    float vnorm_pow = 1.0f;
    float gate_pow = 1.0f;
    float snorm_pow = 0.5f;
    bool shared_all = true;
    int sample_queries = 16;
  };

  struct StreamVisualMemoryStats {
    std::string session_id;
    int frames_ingested = 0;
    int cur_tokens = 0;
    int64_t rope_offset = 0;
    int prefix_tokens = 0;
    int budget_tokens = 0;
    int compactions = 0;
    int64_t evicted_tokens = 0;
    int64_t over_base_max = 0;
    double last_vision_ms = 0.0;
    double last_prefill_ms = 0.0;
    double last_compact_ms = 0.0;
    double last_entropy_mass = 0.0;
    int committed_turns = 0;
    std::string resident_tier = "L1_HBM3";
    size_t offload_bytes = 0;
    double last_offload_ms = 0.0;
    double last_reload_ms = 0.0;
    int live_frames_injected = 0;
  };

  using LiveFrameCallback = std::function<void(const StreamVisualMemoryStats&)>;

  StreamVisualMemoryStats stream_visual_reset(
      const std::string& session_id, const std::vector<int>& system_prefix_ids,
      const StreamVisualMemoryConfig& cfg);

  StreamVisualMemoryStats stream_visual_append_frame(
      const std::string& session_id, const std::vector<int>& frame_token_ids,
      const ImageInput& frame_image);

  // Thread-safe non-blocking mailbox for full-duplex mid-decode video append.
  // Coalesces to the latest frame and is consumed at the next decode boundary.
  uint64_t enqueue_live_visual_frame(const std::string& session_id,
                                     std::vector<int> frame_token_ids,
                                     ImageInput frame_image);

  StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids);

  StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3 = false);

  // Wave 162 Tier 2: Same-model physical HBM3 D2D KV fork (<0.15 ms, zero
  // ViT re-encode and zero 40-layer prefill) so sibling sessions / speculative
  // decode branches share the exact live visual KV state!
  StreamVisualMemoryStats stream_visual_fork(
      const std::string& src_session_id, const std::string& dst_session_id);

  GenResult stream_visual_query(const std::string& session_id,
                                const std::vector<int>& query_token_ids,
                                int max_new_tokens, bool use_dspark = true,
                                TokenCallback on_token = nullptr,
                                AbortCallback abort_cb = nullptr,
                                bool commit_to_stream = false,
                                LiveFrameCallback on_live_frame = nullptr,
                                const SamplingOptions& sampling = {},
                                const ImageInput* attached_image = nullptr);

  StreamVisualMemoryStats stream_visual_stats(
      const std::string& session_id) const;
  void stream_visual_drop(const std::string& session_id);

 private:
  struct Impl;
  struct FullTpCluster;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<FullTpCluster> full_tp_;
};

}  // namespace umminfer::deepseek_v41
