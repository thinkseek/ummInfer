// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 pure C++/CUDA Qwen3-8B LLM backbone (W129-1).
//
// Single strongly-typed wiring path for the full-duplex Omni-Flow:
// token ids or arbitrary interleaved [text | vision | audio] GPU embeddings
// enter through prefill_*; decode_step runs the CUDA-Graph-captured single
// token path. KV length and truncation are first-class so barge-in / rollback
// is exact.
//
// Threading: one instance owns one CUDA stream and workspace set. Every public
// call is serialized by an internal mutex, so a VAD thread may call
// truncate_kv while the owner thread is in decode_step; the truncate applies
// at the next call boundary rather than interleaving stream work. A long
// prefill is synchronous and is not aborted mid-layer; callers that need
// immediate barge-in should keep prefill chunks short. prefill_embeds waits for
// prior device work on the producer streams before reading d_embeds.
#pragma once

#include <cstdint>
#include <string>

#include "minicpmo_config.hpp"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#else
// Host-only parse of this header sees an incomplete type; pointers to it are
// enough for every declaration below.
struct __nv_bfloat16;
#endif

namespace umminfer::minicpmo {

class MinicpmoLlmEngine {
 public:
  MinicpmoLlmEngine();
  ~MinicpmoLlmEngine();
  MinicpmoLlmEngine(const MinicpmoLlmEngine&) = delete;
  MinicpmoLlmEngine& operator=(const MinicpmoLlmEngine&) = delete;

  // Loads the llm.* tensors from a MiniCPM-o 4.5 model directory.
  // gpu_id selects the device inside the current CUDA visibility mask.
  // use_fp8 is reserved for the row-wise E4M3 path; W129-1 validates BF16.
  bool load(const std::string& model_dir, int gpu_id = 0,
            bool use_fp8 = false);

  // Exact KV state control. reset_kv drops every position; truncate_kv keeps
  // the first new_len positions and makes the next write overwrite position
  // new_len. Stale bytes beyond new_len are never read.
  void reset_kv();
  int kv_len() const;
  void truncate_kv(int new_len);

  // Prefill n token ids (embedding lookup on device). When last_logits_dev is
  // non-null it receives vocab_size FP32 logits for the final position.
  void prefill_tokens(const int* ids, int n,
                      float* last_logits_dev = nullptr);
  // Prefill n already-materialized [n, hidden] BF16 embeddings. This is the
  // seam for W129-2 vision and W129-3 audio embeddings; the row order is the
  // caller's interleaved multimodal order.
  void prefill_embeds(const __nv_bfloat16* d_embeds, int n,
                      float* last_logits_dev = nullptr);

  // One greedy decode step. The token is appended at the current KV position.
  // When logits_dev is non-null it receives vocab_size FP32 logits. Returns the
  // argmax token id. The first call captures the decode CUDA graph.
  int decode_step(int token_id, float* logits_dev = nullptr);

  // Device embedding table [vocab_size, hidden]; lets the Omni-Flow gather
  // text tokens without a second loader.
  const __nv_bfloat16* embed_table_dev() const;

  int vocab_size() const;
  int max_seq() const;
  const MinicpmoConfig& config() const;
  const std::string& last_error() const;

  // Instrumentation for the parity bench.
  struct Perf {
    double load_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_avg_ms = 0.0;
    double decode_tok_s = 0.0;
    size_t vram_bytes = 0;
  };
  Perf perf() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace umminfer::minicpmo
