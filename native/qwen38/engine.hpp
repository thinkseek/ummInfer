// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Relative path so the host test target (which only adds native/ to its
// include path) and the nvcc target (which also adds include/) both resolve
// the P3 ABI header without build-file changes.
#include "../../include/umminfer/native/hot_reload_abi.hpp"

#include "image_preprocess.hpp"

namespace umminfer::qwen38 {

// Thrown when the abort check fires. The caller decides the terminal state;
// the engine stops at the boundary it reached, so no partial result escapes.
struct GenerationAborted : std::runtime_error {
  explicit GenerationAborted(std::string boundary)
      : std::runtime_error(std::move(boundary)) {}
};

using AbortCheck = std::function<bool()>;
// Receives each generated token id before the next forward pass.
using TokenCallback = std::function<void(int)>;
// Serial validation-only access to the exact pre-sampling FP32 LM-head row.
// The callback runs after token selection and only for a non-EOS emitted token.
using PreSamplingLogitsObserver =
    std::function<void(int token_id, const float* logits, int vocab_size)>;

// Sampling knobs for one request. The defaults are exactly the original
// executor: temperature <= 0 selects argmax, so an unset request stays greedy
// and bit-identical to the previous release.
struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint64_t seed = 0;
  bool has_seed = false;
  // Serial-only observability. No flag preserves the legacy greedy fast path.
  bool capture_behavior_logprobs = false;
  // Independent validation can observe raw logits without enabling the producer
  // logprob calculation. The pointer is valid only for the duration of the call.
  PreSamplingLogitsObserver pre_sampling_logits_observer = {};
};

struct GenResult {
  std::vector<int> ids;        // generated token ids, EOS excluded
  // Full-row log-softmax values aligned with ids when capture is enabled.
  std::vector<double> behavior_logprobs;
  bool stopped_by_eos = false;
  // prompt_tokens is the whole prompt; prefill_tokens is what this call
  // actually computed, and reused_tokens came from the prefix snapshot.
  int prompt_tokens = 0;
  int prefill_tokens = 0;
  int reused_tokens = 0;
  int image_tokens = 0;        // merged vision tokens encoded in this call (0 on prefix hit)
  double vision_ms = 0.0;      // image tower + merger (0.0 on prefix hit)
  double prefill_ms = 0.0;     // embedding -> first-token logits (excludes vision)
  double decode_ms = 0.0;      // steps after the first generated token
  int decode_steps = 0;
};

// One request for the continuous-batching path.
struct BatchRequest {
  std::vector<int> prompt_ids;
  const PreprocessedImage* image = nullptr;  // must outlive the call
  int max_new_tokens = 0;
  SamplingParams sampling;
  AbortCheck abort;
  TokenCallback on_token;
  // Token index where the prefix snapshot is published. -1 snapshots the whole
  // prompt, which is the historical behaviour. A value in (0, prompt size)
  // publishes the snapshot after the prefill reaches that index, so a chat
  // prompt (pure-text or multimodal, provided all image/video pads precede the
  // boundary) can be cached at the turn boundary instead of after the
  // assistant header.
  int cache_prefix_len = -1;
};

// Native Qwen3.8-27B (Qwen3_5ForConditionalGeneration) executor.
//
// Thread-safety contract: an engine with batch_capacity == 1 holds one CUDA
// stream and one set of buffers, so generate() must run on one thread at a
// time. An engine with batch_capacity > 1 owns a single batch thread and
// generate_batched() may be called from several threads at once; every call
// queues its request and blocks until its own result is ready. generate() and
// generate_batched() are mutually exclusive on one engine.
class Engine {
 public:
  // max_seq bounds prompt + generated tokens; the KV cache is allocated once.
  // batch_capacity is the number of sequences that decode together; 1 keeps
  // the original single-request executor and its memory footprint.
  Engine(const std::string& model_dir, int gpu, int max_seq = 8192,
         int batch_capacity = 1);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // prompt_ids must already contain one image_pad id per merged vision token.
  // dump_dir, when non-empty, receives per-layer bf16 tensors for parity tests.
  // An empty abort check and an empty token callback keep the original run.
  //
  // A call (pure-text or multimodal with the same media fingerprint and all
  // visual pad tokens strictly inside the cached prefix) whose ids extend the
  // previous successful snapshot reuses that snapshot: KV rows, the
  // linear-attention recurrent state, the conv history, and the exact MRoPE
  // position counter at the cached length, skipping vision_forward on hit.
  // The reused region was written by prefill, so a reused run is bit-identical
  // to a full prefill.
  // cache_prefix_len has the same meaning as in BatchRequest: the prefill is
  // split at that index so the snapshot lands on the cacheable turn boundary.
  GenResult generate(const std::vector<int>& prompt_ids,
                     const PreprocessedImage* image, int max_new_tokens,
                     const std::string& dump_dir = "",
                     const AbortCheck& abort = {},
                     const TokenCallback& on_token = {},
                     const SamplingParams& sampling = {},
                     int cache_prefix_len = -1);

  // Continuous batching: the request joins the batch thread's queue, decodes
  // next to the other active requests, and leaves the batch on EOS or at its
  // token limit. Callable concurrently from up to batch_capacity threads.
  GenResult generate_batched(const BatchRequest& request);

  int batch_capacity() const;

  // P3 hot-reload generation counters. Bumping either counter invalidates
  // every CudaGraphGuard slot; the next decode launch destroys and
  // recaptures the stale cudaGraphExec_t. The L3 reload contract calls these
  // only after the decode batch has drained. Returns the new counter value.
  uint64_t bump_logic_generation();
  uint64_t bump_layout_epoch();

  // Snapshot of the O(1) graph guard counters and active generations.
  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const;

  // P3b L3 native CUDA kernel hot-reload result.
  struct KernelReloadResult {
    bool committed = false;
    uint64_t logic_generation = 1;
    uint64_t incarnation = 1;
    double drain_ms = 0.0;
    double load_ms = 0.0;
    double total_ms = 0.0;
    std::string sha256;
    std::string error;
    umminfer::native_hot_reload::CudaGraphGuardStats guard_stats;
  };

  // Drain active decode work, load a compiled qwen38_gemm_hot.cu .cubin via
  // CUDA Driver API (cuModuleLoadData), destroy stale captured decode CUDA
  // graphs (triggering O(1) CudaGraphGuard recapture), swap the hot dispatch
  // table atomically, and unload the retired CUmodule — zero weight reload.
  KernelReloadResult reload_gemm_cubin(const std::string& cubin_path,
                                       const std::string& expected_sha256 = "");

  // Revert active decode GEMV dispatch to the statically compiled built-in
  // kernels (or previous state) under the same drain + graph invalidation gate.
  KernelReloadResult rollback_gemm_cubin();

  // SHA-256 of the currently active hot .cubin (empty when using built-in).
  std::string active_gemm_cubin_sha256() const;

  // Opaque state; public only so the translation-unit helpers can name it.
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

// Prompt helpers shared with the CLI, the native stage, and tests.
struct ChatTurn {
  std::string role;
  std::string text;
  bool has_image = false;
  int video_slices = 0;
  std::vector<double> video_timestamps;
};

std::string render_chat_prompt(const std::string& user_text, bool has_image,
                               bool enable_thinking);
std::string render_chat_prompt(const std::vector<ChatTurn>& turns,
                               bool enable_thinking);

// The rendered chat prompt in two parts. `prefix` ends at the last completed
// `<|im_end|>\n`, so it is byte-identical across every later turn of the same
// conversation; `suffix` is the open assistant generation header. Both
// components are separated by a special token, so BPE never merges across the
// boundary and encode(prefix) is an exact token prefix of encode(full()).
struct RenderedChatPrompt {
  std::string prefix;
  std::string suffix;
  std::string full() const { return prefix + suffix; }
};

RenderedChatPrompt render_chat_prompt_parts(const std::vector<ChatTurn>& turns,
                                            bool enable_thinking);
// Expand a single image_pad placeholder to n_tokens copies.
std::vector<int> expand_image_pads(const std::vector<int>& ids, int n_tokens);
// Expand each video_pad placeholder to n_tokens_per_slice copies (one per
// temporal slice in Qwen3.5/Qwen3.8 timestamp-separated video prompts).
std::vector<int> expand_video_pads(const std::vector<int>& ids,
                                   int n_tokens_per_slice,
                                   int expected_slices = 0);

}  // namespace umminfer::qwen38
