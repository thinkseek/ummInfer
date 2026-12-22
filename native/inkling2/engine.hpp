// SPDX-License-Identifier: Apache-2.0
// Inkling-2-Mini native inference engine. Expert weights stay quantized in
// device memory (NVFP4 layers 0..19, MXFP8 layers 20..23) and are dequantized
// inside the GEMV kernels; all other tensors are BF16. The 3-pass loop over
// layers 6..17 keeps three independent KV/conv slot sets per core layer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "inkling2_kv_layout.hpp"
#include "inkling2_tokenizer.hpp"
#include "umminfer/native/hot_reload_abi.hpp"

namespace umminfer::inkling2 {

// Architecture constants from config.json.
inline constexpr int kHidden = 2304;
inline constexpr int kLayers = 24;
inline constexpr int kQHeads = 24;
inline constexpr int kKVHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kQWidth = kQHeads * kHeadDim;   // 3072
inline constexpr int kKVWidth = kKVHeads * kHeadDim;  // 1024
inline constexpr int kExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kMoeInter = 1152;
inline constexpr int kConvK = 4;
inline constexpr int kLoopStart = 6;
inline constexpr int kLoopEnd = 18;
inline constexpr int kPasses = 3;
inline constexpr int kGateRank = 64;
inline constexpr int kRelExtent = 1024;
inline constexpr int kRelDim = 16;
inline constexpr int kSwaWindow = 1024;
inline constexpr int kVocabPadded = 201024;
inline constexpr int kVocabOut = 200058;
inline constexpr int kEosId = 200006;
inline constexpr int kImageTokenId = 200054;
inline constexpr int kBlockBoundary = 6;
inline constexpr int kTotalCacheSlots = 48;  // 24 + (3-1)*12

// MTP (3-layer Markov DSpark) constants.
inline constexpr int kMtpLayers = 3;
inline constexpr int kMtpInter = 9216;
inline constexpr int kMtpBlockSize = 8;
inline constexpr int kMtpDraftTokens = 7;
inline constexpr int kMtpMarkovRank = 256;

struct ImageInput {
  // Raw RGB uint8 HWC image bytes (rgb_hwc.size() == height * width * 3).
  std::vector<uint8_t> rgb_hwc;
  int height = 0;
  int width = 0;
};

struct GenResult {
  std::vector<int> ids;
  int prefill_tokens = 0;
  double load_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  int mtp_rounds = 0;
  int mtp_accepted = 0;
  // Nonzero = MTP gate retired speculation at this round and fell back to m=1.
  int mtp_fallback_round = 0;
  size_t peak_bytes = 0;
  int prefix_cache_hit_tokens = 0;
  double vision_ms = 0.0;
  int vision_tokens = 0;
};

struct GenerationAborted : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using TokenCallback = std::function<bool(int token_id)>;
using AbortCallback = std::function<bool()>;

class Engine {
 public:
  // max_seq bounds prompt + generated tokens and sizes the KV cache.
  Engine(const std::string& model_dir, int gpu = 0, int max_seq = 4096,
         bool enable_mtp = false, bool use_cuda_graph = true);
  // Wave 134: Full-model zero-NCCL NVSwitch TP=2/TP=4 constructor across
  // explicit GPU ordinals (e.g. {0,1,2,3} or {3,4,5,6}). Shards Attention,
  // KV Cache, 128-expert MoE, 200K FP8 LM Head, and MTP Markov Head across
  // all GPUs with fused NVSwitch P2P All-Reduce + sconv + residual.
  Engine(const std::string& model_dir, const std::vector<int>& tp_gpus,
         int max_seq = 4096, bool enable_mtp = false,
         bool use_cuda_graph = true);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Greedy generation. Stops at EOS, max_new_tokens, or abort.
  // Optional on_token(id) fires per newly committed non-EOS token (returning
  // false aborts generation); optional abort_cb() is polled before each step.
  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_mtp = false, TokenCallback on_token = nullptr,
                     AbortCallback abort_cb = nullptr);

  // Greedy multimodal generation with raw RGB images. Lazy-loads the pure
  // C++/CUDA Inkling2VisionEncoder on the first image request (0 extra startup
  // time or VRAM for text-only traffic). prompt_ids may contain either exact
  // expanded kImageTokenId slots (sum of merged image tokens) or one
  // kImageTokenId placeholder per image (auto-expanded to each image's grid).
  GenResult generate_with_images(const std::vector<int>& prompt_ids,
                                 const std::vector<ImageInput>& images,
                                 int max_new_tokens, bool use_mtp = false,
                                 TokenCallback on_token = nullptr,
                                 AbortCallback abort_cb = nullptr);

  // One forward used by parity tests; returns the last-position softcapped
  // logits (kVocabOut floats) and appends to the running cache.
  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call);

  // Multimodal forward returning last-position softcapped logits (kVocabOut
  // floats) after encoding images via Inkling2VisionEncoder and scattering
  // BF16 embeddings into kImageTokenId slots.
  std::vector<float> forward_logits_with_images(
      const std::vector<int>& prompt_ids,
      const std::vector<ImageInput>& images, bool first_call);

  bool vision_encoder_loaded() const;

  void clear_prefix_cache();
  double load_ms() const;
  size_t peak_bytes() const;

  // PagedAttention L1 KV pool geometry & L2/L3 tiering bridge hooks.
  struct KvPageGeometry {
    int block_size = kKvBlockSize;       // 16 tokens per page
    int total_slots = kTotalCacheSlots;  // 48 logical slots
    int full_slots = 8;                  // 8 full-attention slots
    int swa_slots = 40;                  // 40 SWA(1024) circular ring slots
    int kv_heads = kKVHeads;             // 8 KV heads
    int head_dim = kHeadDim;             // 128 head dim
    bool fp8_kv = false;                 // true when UMM_INKLING2_FP8_KV=1
    size_t page_k_bytes = 0;             // 32768 (BF16) or 16384 (FP8)
    size_t page_v_bytes = 0;             // 32768 (BF16) or 16384 (FP8)
    size_t page_scale_bytes = 0;         // 0 (BF16) or 512 (FP8 per K or V)
    size_t page_total_bytes = 0;         // page_k + page_v + 2*page_scale
    int total_l1_pages = 0;              // total physical pages in GPU pool
    int block_table_stride = 0;          // logical block stride per slot
  };

  KvPageGeometry kv_page_geometry() const;

  // Export one 16-token KV page (K + V + optional FP8 K/V scales) to a
  // caller-owned host buffer (e.g. L2 Pinned RAM or L3 NVMe staging).
  void export_kv_page(int slot, int logical_block, void* host_dst,
                      size_t dst_bytes) const;

  // Proactively prefill and snapshot a prefix token sequence into the engine's
  // PrefixCache so subsequent generate() calls hit L1/L2 with near-zero TTFT.
  // Returns the number of cached prefix tokens.
  int preload_prefix(const std::vector<int>& prefix_ids, bool use_mtp = false);

  // P3b L3 native CUDA kernel hot-reload result (matches qwen38 ABI).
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

  // Drain active GPU stream, load a compiled .cubin (inkling2_decode_hot.cu)
  // via CUDA Driver API (cuModuleLoadData), invalidate captured m=1 / m=8 CUDA
  // Graphs (O(1) CudaGraphGuard recapture on next token), swap CUfunction
  // pointers, and unload retired CUmodule — ZERO weight reload.
  KernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256 = "");

  // Revert decode dispatch back to statically linked built-in CUDA kernels.
  KernelReloadResult rollback_kernels_cubin();

  // Structured JSON status of P3b hot-reload state, CudaGraphGuard stats, and
  // weight residency.
  std::string hot_reload_status_json() const;

  // Optional zero-NCCL NVSwitch TP=2/TP=4 acceleration for the 7-step Markov
  // MTP draft head. w_fold is vocabulary-sharded across tp_gpus; every other
  // compact Markov tensor is replicated. tp_gpus[0] must be the engine's
  // primary GPU (gpu passed to the constructor). The P2P group ranks are the
  // process-visible logical ordinals 0..W-1, so under CUDA_VISIBLE_DEVICES the
  // supported lists are {0,1} and {0,1,2,3}. Returns true when enabled.
  // Requires construction with enable_mtp=true; the single-GPU path is
  // unchanged when this is never called.
  bool enable_tp_markov(const std::vector<int>& tp_gpus);
  int tp_markov_world_size() const;
  int full_tp_world_size() const;

  // Wave 133: Continuous streaming visual KV memory (PR #1 `visual_shared` +
  // opt-in `gate_vn` / `snorm_pow`, strict same-budget `over_base_max <= 0`).
  // Incrementally prefills live screen/video frames into a persistent session
  // KV cache and compacts full-attention KV slots in GPU memory under a fixed
  // token budget, allowing zero-re-prefill queries over the live timeline.
  struct StreamVisualMemoryConfig {
    int budget_tokens = 4096;
    int sink_tokens = 8;
    int recent_window = 512;
    int min_recent_visual_chunks = 0;
    float nonvis_scale = 0.0f;
    float vnorm_pow = 1.0f;
    float gate_pow = 1.0f;
    float snorm_pow = 0.5f;
    bool shared_all = true;
    int sample_queries = 16;  // Sampled queries per frame for later-use scoring
  };

  struct StreamVisualMemoryStats {
    std::string session_id;
    int frames_ingested = 0;
    int cur_tokens = 0;
    int prefix_tokens = 0;
    int budget_tokens = 0;
    int compactions = 0;
    int64_t evicted_tokens = 0;
    int64_t over_base_max = 0;
    double last_vision_ms = 0.0;
    double last_prefill_ms = 0.0;
    double last_compact_ms = 0.0;
    double last_entropy_mass = 0.0;
    // Wave 138: Unified all-modality 1M streaming KV + L1/L2/L3 offload stats.
    int committed_turns = 0;
    std::string resident_tier = "L1_HBM3";
    size_t offload_bytes = 0;
    double last_offload_ms = 0.0;
    double last_reload_ms = 0.0;
    // Wave 140: Full-duplex interruptible mid-decode live video frame appends.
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
  // Never acquires the engine execution mutex; coalesces to the latest frame
  // and is consumed at the very next ~8 ms decode block boundary.
  uint64_t enqueue_live_visual_frame(const std::string& session_id,
                                     std::vector<int> frame_token_ids,
                                     ImageInput frame_image);

  // Append non-visual tokens (text, voice transcripts, tool results, docs)
  // directly into the unified streaming KV session (zero image required).
  StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids);

  // Explicitly offload a live streaming session's KV + conv + MTP state from
  // L1 HBM3 to L2 Pinned Host RAM (and optionally L3 NVMe when spill_to_l3).
  StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3 = false);

  // Wave 162 Tier 2: Same-model physical HBM3 D2D KV fork (<0.1 ms, zero
  // ViT re-encode and zero 48-visit prefill) so sibling sessions / speculative
  // decode branches share the exact live visual KV cache!
  StreamVisualMemoryStats stream_visual_fork(
      const std::string& src_session_id, const std::string& dst_session_id);

  // Wave 162 Tier 2: Cross-GPU Hopper NVLink CUDA IPC physical KV descriptor
  // for zero-re-prefill same-model KV sharing across multi-GPU interleaved pools.
  struct KvIpcDescriptor {
    std::string ipc_handle_hex;  // 64-byte cudaIpcMemHandle_t hex-encoded
    int src_gpu = 0;
    int cur_tokens = 0;
    int frames_ingested = 0;
    int committed_turns = 0;
    bool fp8_kv = false;
    bool has_mtp = false;
    bool has_dflash2 = false;
    size_t total_bytes = 0;
    size_t total_saved_pages = 0;
    std::vector<int> slot_saved_blocks;
    double transfer_ms = 0.0;
  };

  // Pack live session KV + conv + MTP state into a reusable GPU IPC slab
  // (D2D < 0.1 ms) and export its CUDA IPC handle for peer GPU import over NVLink.
  KvIpcDescriptor stream_visual_export_ipc(const std::string& session_id);

  // Import a peer GPU's same-model KV slab over NVLink P2P (`cudaMemcpyPeerAsync`
  // + `cudaIpcOpenMemHandle`, < 0.35 ms) directly into live HBM3 KV pages!
  StreamVisualMemoryStats stream_visual_import_ipc(
      const std::string& dst_session_id, const KvIpcDescriptor& desc,
      const StreamVisualMemoryConfig& cfg);

  // Wave 174: Cross-node / RoCEv2 GPUDirect RDMA (nvidia_peermem) zero-copy
  // physical HBM3 KV transport — registers live `ipc_kv_slab_` / `ipc_rx_slab_`
  // directly as ibv_mr memory regions (zero host DRAM bounce).
  struct KvGdrEndpoint {
    std::string ib_dev;
    std::string gid_hex;  // 16-byte RoCEv2 GID hex-encoded (32 hex chars)
    uint16_t lid = 0;
    uint32_t psn = 0;
    uint32_t mtu = 4096;
    int ib_port = 1;
    int gid_index = 3;
    int traffic_class = 0;
    std::vector<uint32_t> qp_nums;
    uint64_t remote_addr = 0;
    uint32_t rkey = 0;
    uint64_t buffer_bytes = 0;
    int64_t peermem_refcnt = -1;
  };

  struct KvGdrDescriptor {
    KvIpcDescriptor base;
    uint64_t remote_addr = 0;
    uint32_t rkey = 0;
    double rdma_ms = 0.0;
    double unpack_ms = 0.0;
  };

  KvGdrEndpoint stream_visual_gdr_init(const std::string& ib_dev,
                                       int gid_index = 3, int num_qps = 4,
                                       size_t slab_bytes = 256u << 20);
  void stream_visual_gdr_connect(const KvGdrEndpoint& remote);
  KvGdrDescriptor stream_visual_export_gdr(const std::string& session_id);
  StreamVisualMemoryStats stream_visual_import_gdr(
      const std::string& dst_session_id, const KvGdrDescriptor& desc,
      const StreamVisualMemoryConfig& cfg, double* out_rdma_ms = nullptr,
      double* out_unpack_ms = nullptr);

  GenResult stream_visual_query(const std::string& session_id,
                                const std::vector<int>& query_token_ids,
                                int max_new_tokens, bool use_mtp = false,
                                TokenCallback on_token = nullptr,
                                AbortCallback abort_cb = nullptr,
                                bool commit_to_stream = false,
                                LiveFrameCallback on_live_frame = nullptr,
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

}  // namespace umminfer::inkling2
