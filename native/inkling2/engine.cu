// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Inkling-2-Mini Loop Transformer inference engine with:
// - Direct NVFP4 (layers 0..19) & MXFP8 (layers 20..23) quantized expert GEMV
// - 24-layer 3-pass Loop Transformer (0..5, 6..17 x3 with controllers, 18..23)
// - Block-Paged PagedAttention (16 tokens/page via d_block_table) with
//   SWA(1024) circular ring block eviction (40/48 slots O(1) memory) and
//   opt-in FP8 E4M3 Paged KV cache (UMM_INKLING2_FP8_KV=1)
// - Cross-Request Prefix KV + Short-Conv Cache (PrefixCache) + L2/L3 page hooks
// - Row-wise FP8 E4M3 W8A16 dense projections & single-pass greedy lm_head
// - Single-stream CUDA Graph capture (m=1 & m=8 MTP) with P3b .cubin live
//   hot-reload + O(1) CudaGraphGuard auto-recapture (zero weight reload)
// - Optional 3-layer Markov MTP speculative decoding (block_size=8)
#include "engine.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bf16.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_hotload.hpp"
#include "inkling2_kv_layout.hpp"
#include "inkling2_m8_attn_chain.cuh"
#include "inkling2_moe_tc_m8.cuh"
#include "inkling2_ops.cuh"
#include "inkling2_tp.cuh"
#include "inkling2_weights.hpp"
#include "inkling2_weights_dev.cuh"
#include "kv_cache/visual_shared_kv.hpp"
#if defined(UMMINFER_WITH_GDR_RDMA)
#include "umminfer/relay/gdr_transport.hpp"
#endif
#ifdef UMM_INKLING2_HAS_VISION
#include "inkling2_vision/vision_encoder.hpp"
#include "inkling2_vision/vision_preprocess.hpp"
#endif

namespace umminfer::inkling2 {

namespace {

constexpr float kQkL2Clip = 22.627416997969522f;
constexpr float kRelL2Clip = 8.0f;
constexpr float kLogScaleAlpha = 0.1f;
constexpr int kLogScaleFloor = 8192;
constexpr float kLogitSoftcap = 30.0f;
constexpr float kRouteScale = 8.0f;
constexpr float kMtpRopeTheta = 1000000.0f;
constexpr size_t kMaxPrefixEntries = 4;

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

bool env_flag(const char* name, bool default_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return default_val;
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
      std::strcmp(v, "on") == 0 || std::strcmp(v, "TRUE") == 0) {
    return true;
  }
  if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
      std::strcmp(v, "off") == 0 || std::strcmp(v, "FALSE") == 0) {
    return false;
  }
  return default_val;
}

std::vector<std::string> required_hot_decode_symbols() {
  return {
      "inkling2_fused_qkv_gate_rel_sink_m1",
      "inkling2_fused_qkv_gate_rel_sink_fp8_m1",
      "inkling2_fused_wo_sconv_res_m1",
      "inkling2_fused_wo_sconv_res_fp8_m1",
      "inkling2_unembed_softcap_m1",
      "inkling2_unembed_softcap_fp8_m1",
  };
}

HotDecodeTable bind_hot_decode_table(const HotCubinModule& mod) {
  HotDecodeTable tbl{};
  tbl.fused_qkv_gate_rel_sink_m1 =
      mod.find_symbol("inkling2_fused_qkv_gate_rel_sink_m1");
  tbl.fused_qkv_gate_rel_sink_fp8_m1 =
      mod.find_symbol("inkling2_fused_qkv_gate_rel_sink_fp8_m1");
  tbl.fused_wo_sconv_res_m1 = mod.find_symbol("inkling2_fused_wo_sconv_res_m1");
  tbl.fused_wo_sconv_res_fp8_m1 =
      mod.find_symbol("inkling2_fused_wo_sconv_res_fp8_m1");
  tbl.unembed_softcap_m1 = mod.find_symbol("inkling2_unembed_softcap_m1");
  tbl.unembed_softcap_fp8_m1 =
      mod.find_symbol("inkling2_unembed_softcap_fp8_m1");
  return tbl;
}

// Helper for batched staged upload into a single contiguous GPU arena.
struct ArenaBuilder {
  struct Entry {
    const void* src = nullptr;
    size_t bytes = 0;
    size_t offset = 0;
    const void** target_ptr = nullptr;
  };
  std::vector<Entry> entries;
  size_t total = 0;

  template <typename T>
  void add(const void* src, size_t bytes, const T*& out_ptr) {
    const size_t off = align256(total);
    total = off + bytes;
    entries.push_back(
        {src, bytes, off, reinterpret_cast<const void**>(&out_ptr)});
  }

  void* upload(cudaStream_t st) {
    void* base = nullptr;
    INK_CUDA_CHECK(cudaMalloc(&base, std::max<size_t>(total, 256)));
    constexpr size_t kStageBytes = 64u << 20;
    void* stage = nullptr;
    INK_CUDA_CHECK(cudaMallocHost(&stage, kStageBytes));
    try {
      for (const auto& e : entries) {
        uint8_t* dst = static_cast<uint8_t*>(base) + e.offset;
        *e.target_ptr = dst;
        const uint8_t* src = static_cast<const uint8_t*>(e.src);
        size_t done = 0;
        while (done < e.bytes) {
          const size_t chunk = std::min(kStageBytes, e.bytes - done);
          std::memcpy(stage, src + done, chunk);
          INK_CUDA_CHECK(cudaMemcpyAsync(dst + done, stage, chunk,
                                         cudaMemcpyHostToDevice, st));
          INK_CUDA_CHECK(cudaStreamSynchronize(st));
          done += chunk;
        }
      }
    } catch (...) {
      cudaFreeHost(stage);
      cudaFree(base);
      throw;
    }
    INK_CUDA_CHECK(cudaFreeHost(stage));
    return base;
  }
};

// Device-resident prefix snapshot (Paged KV pages + k=4 conv states + optional MTP).
struct PrefixEntry {
  std::vector<int> token_ids;
  int len = 0;
  bool fp8_kv = false;
  bool has_mtp = false;
  bool host_pinned = false;
  size_t total_bytes = 0;
  std::string l3_file;
  bool has_first_tok = false;
  int first_gen_tok = 0;
  std::array<int, kTotalCacheSlots> slot_saved_blocks{};
  std::array<size_t, kTotalCacheSlots> slot_saved_page_off{};
  size_t total_saved_pages = 0;

  // BF16 paged KV snapshot (when !fp8_kv).
  dev_bf16* k_pages = nullptr;
  dev_bf16* v_pages = nullptr;
  // FP8 E4M3 paged KV snapshot (when fp8_kv).
  uint8_t* k_pages_fp8 = nullptr;
  uint8_t* v_pages_fp8 = nullptr;
  float* k_scales = nullptr;
  float* v_scales = nullptr;

  // 4 short-conv states across all 48 slots (~5.11 MiB).
  float* conv_k = nullptr;
  float* conv_v = nullptr;
  float* conv_attn = nullptr;
  float* conv_mlp = nullptr;

  // Optional MTP ctx KV + f_rnn snapshot.
  std::array<int, kMtpLayers> mtp_saved_pos{};
  dev_bf16* mtp_ctx_k = nullptr;
  dev_bf16* mtp_ctx_v = nullptr;
  dev_bf16* mtp_f_rnn = nullptr;
  // Optional DFlash2 5-layer sliding-window (2048) KV snapshot (~40 MiB).
  bool has_dflash2 = false;
  dev_bf16* df2_ctx_k = nullptr;
  dev_bf16* df2_ctx_v = nullptr;

  PrefixEntry() = default;
  ~PrefixEntry() { release(); }
  PrefixEntry(const PrefixEntry&) = delete;
  PrefixEntry& operator=(const PrefixEntry&) = delete;
  PrefixEntry(PrefixEntry&& o) noexcept { *this = std::move(o); }
  PrefixEntry& operator=(PrefixEntry&& o) noexcept {
    if (this != &o) {
      release();
      token_ids = std::move(o.token_ids);
      len = o.len;
      fp8_kv = o.fp8_kv;
      has_mtp = o.has_mtp;
      host_pinned = o.host_pinned;
      total_bytes = o.total_bytes;
      l3_file = std::move(o.l3_file);
      has_first_tok = o.has_first_tok;
      first_gen_tok = o.first_gen_tok;
      slot_saved_blocks = o.slot_saved_blocks;
      slot_saved_page_off = o.slot_saved_page_off;
      total_saved_pages = o.total_saved_pages;
      k_pages = o.k_pages; o.k_pages = nullptr;
      v_pages = o.v_pages; o.v_pages = nullptr;
      k_pages_fp8 = o.k_pages_fp8; o.k_pages_fp8 = nullptr;
      v_pages_fp8 = o.v_pages_fp8; o.v_pages_fp8 = nullptr;
      k_scales = o.k_scales; o.k_scales = nullptr;
      v_scales = o.v_scales; o.v_scales = nullptr;
      conv_k = o.conv_k; o.conv_k = nullptr;
      conv_v = o.conv_v; o.conv_v = nullptr;
      conv_attn = o.conv_attn; o.conv_attn = nullptr;
      conv_mlp = o.conv_mlp; o.conv_mlp = nullptr;
      mtp_saved_pos = o.mtp_saved_pos;
      mtp_ctx_k = o.mtp_ctx_k; o.mtp_ctx_k = nullptr;
      mtp_ctx_v = o.mtp_ctx_v; o.mtp_ctx_v = nullptr;
      mtp_f_rnn = o.mtp_f_rnn; o.mtp_f_rnn = nullptr;
      has_dflash2 = o.has_dflash2; o.has_dflash2 = false;
      df2_ctx_k = o.df2_ctx_k; o.df2_ctx_k = nullptr;
      df2_ctx_v = o.df2_ctx_v; o.df2_ctx_v = nullptr;
    }
    return *this;
  }

  void release() noexcept {
    const bool pinned = host_pinned;
    auto cf = [pinned](auto*& p) {
      if (p) {
        if (pinned) {
          cudaFreeHost(p);
        } else {
          cudaFree(p);
        }
        p = nullptr;
      }
    };
    cf(k_pages);
    cf(v_pages);
    cf(k_pages_fp8);
    cf(v_pages_fp8);
    cf(k_scales);
    cf(v_scales);
    cf(conv_k);
    cf(conv_v);
    cf(conv_attn);
    cf(conv_mlp);
    cf(mtp_ctx_k);
    cf(mtp_ctx_v);
    cf(mtp_f_rnn);
    cf(df2_ctx_k);
    cf(df2_ctx_v);
    has_dflash2 = false;
    host_pinned = false;
    total_bytes = 0;
  }
};

struct FullTpRole {
  int rank = 0;
  int world = 1;
  const tp::NvSwitchP2pGroup* group = nullptr;
};

}  // namespace

struct Engine::Impl {
  struct FullTpAbortSync {
    int world = 1;
    std::atomic<bool> aborted{false};
    std::atomic<int> arrived{0};
    std::atomic<uint64_t> epoch{0};
    void reset(int w) {
      world = w;
      aborted.store(false, std::memory_order_relaxed);
      arrived.store(0, std::memory_order_relaxed);
      epoch.store(0, std::memory_order_relaxed);
    }
    bool sync_check(bool local_abort) {
      if (local_abort) aborted.store(true, std::memory_order_release);
      const uint64_t e = epoch.load(std::memory_order_acquire);
      if (arrived.fetch_add(1, std::memory_order_acq_rel) == world - 1) {
        arrived.store(0, std::memory_order_relaxed);
        epoch.store(e + 1, std::memory_order_release);
      } else {
        while (epoch.load(std::memory_order_acquire) == e) {
          std::this_thread::yield();
        }
      }
      return aborted.load(std::memory_order_acquire);
    }
  };
  FullTpAbortSync* ftp_abort_sync_ = nullptr;

  int ftp_rank_ = 0;
  int ftp_world_ = 1;
  const tp::NvSwitchP2pGroup* ftp_group_ = nullptr;
  int q_heads_ = kQHeads;
  int kv_heads_ = kKVHeads;
  int q_width_ = kQWidth;
  int kv_width_ = kKVWidth;
  int rel_width_ = kQHeads * kRelDim;
  int dyn_width_ = kKVHeads * kConvK;
  int vocab_v0_ = 0;
  int vocab_S_ = kVocabOut;
  float* tp_partial_f32_ = nullptr;

  std::string model_dir_;
  int gpu_ = 0;
  int num_sms_ = 0;
  int max_seq_ = 4096;
  bool enable_mtp_ = false;
  bool use_cuda_graph_ = true;
  bool fp8_kv_ = false;
  bool use_fp8_dense_ = true;
  bool use_fp8_lmhead_ = true;
  bool prefix_cache_enabled_ = true;
  bool use_si6_chain_ = true;
  // P4: m=4 verify width with 3 Markov drafts. Measured +16% end-to-end MTP
  // vs the m=8 default on H20 while producing identical greedy tokens.
  int p4_mtp_width_ = 4;
  int p4_draft_steps_ = 3;
  double load_ms_ = 0.0;
  size_t peak_bytes_ = 0;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;

  // Device weight arenas.
  void* weight_arena_ = nullptr;
  void* fp8_weight_arena_ = nullptr;
  void* mtp_arena_ = nullptr;
  dev_bf16* w_fold_buf_ = nullptr;
  dev_bf16* b_fold_buf_ = nullptr;
  dev_bf16* fp8_dequant_scratch_ = nullptr;  // [3072 * 2304] BF16 for m>8 prefill
  GlobalWeights gw_{};
  LayerWeights lw_[kLayers]{};
  MtpWeights mw_{};
  dflash2::State dflash2_{};

  // Block-Paged PagedAttention L1 KV Pool (kKvBlockSize = 16 tokens/page) +
  // SWA(1024) circular ring block eviction (40/48 slots cap at 64 pages!).
  KvRingLayout kv_layout_{};
  std::vector<int32_t> h_block_table_;
  int32_t* d_block_table_ = nullptr;  // [48, block_table_stride]
  int* d_swa_slots_ = nullptr;        // [40] logical slot indices of SWA slots

  // BF16 Paged KV Pool (when !fp8_kv_).
  dev_bf16* k_pool_ = nullptr;  // [total_pages, 16, 1024]
  dev_bf16* v_pool_ = nullptr;  // [total_pages, 16, 1024]
  // FP8 E4M3 Paged KV Pool (when fp8_kv_).
  uint8_t* k_pool_fp8_ = nullptr;   // [total_pages, 16, 1024]
  uint8_t* v_pool_fp8_ = nullptr;   // [total_pages, 16, 1024]
  float* k_scale_pool_ = nullptr;   // [total_pages, 16, 8]
  float* v_scale_pool_ = nullptr;   // [total_pages, 16, 8]

  // Short-conv states (48 logical slots).
  float* conv_k_ = nullptr;     // [48, 1024, 4]
  float* conv_v_ = nullptr;     // [48, 1024, 4]
  float* conv_attn_ = nullptr;  // [48, 2304, 4]
  float* conv_mlp_ = nullptr;   // [48, 2304, 4]

  // Optional MTP rollback snapshots for m=8 verify (conv + SWA ring KV backup).
  float* conv_k_snap_ = nullptr;     // [48, 8, 1024, 4]
  float* conv_v_snap_ = nullptr;     // [48, 8, 1024, 4]
  float* conv_attn_snap_ = nullptr;  // [48, 8, 2304, 4]
  float* conv_mlp_snap_ = nullptr;   // [48, 8, 2304, 4]
  dev_bf16* swa_k_backup_ = nullptr;        // [40, 8, 1024] BF16
  dev_bf16* swa_v_backup_ = nullptr;        // [40, 8, 1024] BF16
  uint8_t* swa_k_backup_fp8_ = nullptr;     // [40, 8, 1024] FP8
  uint8_t* swa_v_backup_fp8_ = nullptr;     // [40, 8, 1024] FP8
  float* swa_k_scale_backup_ = nullptr;     // [40, 8, 8] F32
  float* swa_v_scale_backup_ = nullptr;     // [40, 8, 8] F32

  // Optional MTP persistent prefix KV (sliding layers 0 & 2 ring-buffered!) + working buffers.
  std::array<size_t, kMtpLayers> mtp_kv_pos_off_{};
  std::array<int, kMtpLayers> mtp_kv_cap_{};
  std::array<int, kMtpLayers> mtp_kv_mask_{};
  size_t mtp_kv_total_pos_ = 0;
  dev_bf16* mtp_ctx_k_ = nullptr;
  dev_bf16* mtp_ctx_v_ = nullptr;
  dev_bf16* mtp_f_rnn_ = nullptr;
  dev_bf16* mtp_x_ = nullptr;
  dev_bf16* mtp_h_ = nullptr;
  dev_bf16* mtp_q_ = nullptr;
  dev_bf16* mtp_k_ = nullptr;
  dev_bf16* mtp_v_ = nullptr;
  dev_bf16* mtp_a_ = nullptr;
  dev_bf16* mtp_o_ = nullptr;
  dev_bf16* mtp_gate_ = nullptr;
  dev_bf16* mtp_up_ = nullptr;
  dev_bf16* mtp_z_base_ = nullptr;
  dev_bf16* mtp_state_ = nullptr;
  dev_bf16* mtp_latent_ = nullptr;
  dev_bf16* mtp_bias_ = nullptr;
  dev_bf16* mtp_taps_ = nullptr;
  dev_bf16* mtp_mix_tmp_ = nullptr;
  dev_bf16* mtp_kv_tmp_ = nullptr;

  // Dynamic workspace (sized for cap_m_ tokens; never shrunk so CUDA Graph stays valid).
  int cap_m_ = 0;
  int* d_ids_ = nullptr;
  int* d_pos_ = nullptr;
  int* d_argmax_ = nullptr;
  int* h_pinned_id_ = nullptr;
  int* h_pinned_pos_ = nullptr;
  int* h_pinned_argmax_ = nullptr;
  // Device-resident MTP round scalars make propose/accept/inject graph-safe.
  int* d_anchor_pos_ = nullptr;
  int* d_mtp_ctx_len_ = nullptr;
  int* d_commit_len_ = nullptr;
  int* d_out_tokens_ = nullptr;  // kMtpBlockSize accepted/bonus tokens
  int* h_pinned_mtp_out_ = nullptr;  // 8 tokens + commit_len
  cudaEvent_t step_done_ev_ = nullptr;

  dev_bf16* h_cur_ = nullptr;
  dev_bf16* h_pre_ = nullptr;
  dev_bf16* h_prev_ = nullptr;
  dev_bf16* bs_buf_ = nullptr;
  dev_bf16* prev_bs_buf_ = nullptr;
  float* msg4_buf_ = nullptr;
  float* ar_out_ = nullptr;
  float* gate_out_ = nullptr;
  dev_bf16* cat_buf_ = nullptr;
  dev_bf16* g_rank_buf_ = nullptr;
  dev_bf16* q_in_ = nullptr;
  dev_bf16* k_in_ = nullptr;
  dev_bf16* v_in_ = nullptr;
  dev_bf16* q_buf_ = nullptr;
  dev_bf16* k_buf_ = nullptr;
  dev_bf16* v_buf_ = nullptr;
  dev_bf16* k_conv_ = nullptr;
  dev_bf16* v_conv_ = nullptr;
  dev_bf16* dyn_w_buf_ = nullptr;
  dev_bf16* rel_s_buf_ = nullptr;
  dev_bf16* sink_buf_ = nullptr;
  dev_bf16* attn_out_ = nullptr;
  dev_bf16* gate_raw_ = nullptr;
  dev_bf16* o_buf_ = nullptr;
  dev_bf16* sconv_out_ = nullptr;
  float* residual_f32_ = nullptr;
  dev_bf16* mlp_in_ = nullptr;
  float* router_logits_ = nullptr;
  int* topk_idx_ = nullptr;
  float* topk_w_ = nullptr;
  dev_bf16* moe_inter_ = nullptr;
  float* moe_partial_ = nullptr;
  dev_bf16* moe_out_ = nullptr;
  float* argmax_part_val_ = nullptr;
  int* argmax_part_idx_ = nullptr;
  float* attn_split_acc_ = nullptr;  // [24, 16, 128] FP32 for Split-KV Flash-Decoding
  float* attn_split_ml_ = nullptr;   // [24, 16, 2] FP32 (m, l)
  int* moe_g_expert_id_ = nullptr;
  int* moe_g_cnt_ = nullptr;
  int* moe_g_off_ = nullptr;
  int* moe_g_pairs_ = nullptr;
  int* moe_g_num_uniq_ = nullptr;
  // Prefill MoE uses the device-grouped expert GEMMs for m > 8 (text and
  // multimodal). Decode m=1 and MTP verify m<=8 always use the grouped path.
  bool moe_grouped_prefill_ = false;
  // W126-2: exact NVFP4->BF16 pre-scale expansion + cuBLAS grouped TC prefill.
  bool moe_tc_prefill_ = false;
  void* bf16_expand_arena_ = nullptr;
  bool use_moe_tc_m8_ = true;
  bool use_moe_tc_prefill_grouped_ = true;
  void* moe_tc_arena_ = nullptr;
  uint4* moe_x_slabs_ = nullptr;
  float* moe_x_inv_ = nullptr;
  __half* moe_pf_x_fp16_ = nullptr;
  float* moe_pf_x_inv_ = nullptr;
  __half* moe_pf_inter_fp16_ = nullptr;
  float* moe_pf_inter_inv_ = nullptr;
  float* g_rank_f32_ = nullptr;  // [3, 8, 64] FP32 Split-K TC MessageGate scratch
  dev_bf16* tc_gather_ = nullptr;  // [cap*8, H]
  float* tc_y_ = nullptr;          // [cap*8, 2I] F32
  dev_bf16* tc_inter_ = nullptr;   // [cap*8, I]
  float* tc_z_ = nullptr;          // [cap*8, H] F32
  float* logits_f32_ = nullptr;

  int cur_pos_ = 0;
  int mtp_ctx_len_ = 0;

  // Cross-request LRU PrefixCache.
  std::deque<PrefixEntry> prefix_cache_;

  // Wave 133: Persistent streaming visual KV memory sessions (PR #1
  // `visual_shared` + `gate_vn` / `snorm_pow`).
  struct VisualScoreTap {
    bool active = false;
    int prev_start = 0;
    int nprev = 0;
    int sample_queries = 16;
    float snorm_pow = 0.5f;
    float gate_pow = 1.0f;
    std::array<std::vector<float>, 8> slot_scores;
  };
  struct StreamVisualSession {
    Engine::StreamVisualMemoryConfig cfg;
    Engine::StreamVisualMemoryStats stats;
    std::unique_ptr<kv_cache::VisualSharedKvController> ctrl;
    PrefixEntry snapshot;
    int live_len = 0;
    bool track_mtp = false;
    std::vector<int> pending_closing_ids;
  };
  std::unordered_map<std::string, StreamVisualSession> visual_sessions_;
  std::string live_visual_session_id_;
  // Wave 162 Tier 2: Reusable device IPC slab + cached peer NVLink handles for
  // sub-millisecond cross-GPU same-model physical KV sharing!
  uint8_t* ipc_kv_slab_ = nullptr;
  size_t ipc_kv_slab_cap_ = 0;
  cudaIpcMemHandle_t ipc_kv_handle_{};
  bool ipc_kv_handle_valid_ = false;
  uint8_t* ipc_rx_slab_ = nullptr;
  size_t ipc_rx_slab_cap_ = 0;
  std::unordered_map<std::string, void*> peer_ipc_ptrs_;
  std::unordered_set<int> peer_access_enabled_;
#if defined(UMMINFER_WITH_GDR_RDMA)
  std::unique_ptr<umminfer::gdr::GdrRdmaChannel> gdr_channel_;
  std::unique_ptr<umminfer::gdr::GdrRegisteredRegion> gdr_tx_mr_;
  std::unique_ptr<umminfer::gdr::GdrRegisteredRegion> gdr_rx_mr_;
#endif
  struct PendingLiveVisualFrame {
    std::string session_id;
    std::vector<int> frame_token_ids;
    ImageInput image;
    uint64_t seq = 0;
  };
  std::mutex live_frame_mu_;
  std::atomic<bool> has_live_frame_{false};
  PendingLiveVisualFrame pending_live_frame_;
  uint64_t next_live_frame_seq_{0};

  uint64_t enqueue_live_visual_frame(const std::string& session_id,
                                     std::vector<int> frame_token_ids,
                                     ImageInput frame_image) {
    std::lock_guard<std::mutex> lk(live_frame_mu_);
    pending_live_frame_.session_id = session_id;
    pending_live_frame_.frame_token_ids = std::move(frame_token_ids);
    pending_live_frame_.image = std::move(frame_image);
    pending_live_frame_.seq = ++next_live_frame_seq_;
    has_live_frame_.store(true, std::memory_order_release);
    return pending_live_frame_.seq;
  }

  bool take_pending_live_frame(const std::string& session_id,
                               PendingLiveVisualFrame& out) {
    if (!has_live_frame_.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(live_frame_mu_);
    if (!has_live_frame_.load(std::memory_order_relaxed)) return false;
    if (pending_live_frame_.session_id != session_id) return false;
    out = std::move(pending_live_frame_);
    pending_live_frame_ = PendingLiveVisualFrame{};
    has_live_frame_.store(false, std::memory_order_release);
    return true;
  }

  void clear_pending_live_frame(const std::string& session_id) {
    if (!has_live_frame_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(live_frame_mu_);
    if (pending_live_frame_.session_id == session_id) {
      pending_live_frame_ = PendingLiveVisualFrame{};
      has_live_frame_.store(false, std::memory_order_release);
    }
  }
  VisualScoreTap* visual_tap_ = nullptr;
  float* d_vis_scores_ = nullptr;
  size_t d_vis_scores_cap_ = 0;
  int32_t* d_vis_keep_cols_ = nullptr;
  int d_vis_keep_cap_ = 0;
  dev_bf16* d_kv_compact_k_ = nullptr;
  dev_bf16* d_kv_compact_v_ = nullptr;
  uint8_t* d_kv_compact_k_fp8_ = nullptr;
  uint8_t* d_kv_compact_v_fp8_ = nullptr;
  float* d_kv_compact_ks_ = nullptr;
  float* d_kv_compact_vs_ = nullptr;
  int d_kv_compact_cap_ = 0;

  // CUDA Graphs (m=1 decode, m=W Markov MTP round & m=W Suffix verify-only)
  // guarded by O(1) CudaGraphGuard and P3b .cubin live hot-reload state.
  cudaGraph_t decode_graph_ = nullptr;
  cudaGraphExec_t decode_graph_exec_ = nullptr;
  umminfer::native_hot_reload::CudaGraphGuard decode_graph_guard_{};
  cudaGraph_t mtp_round_graph_ = nullptr;
  cudaGraphExec_t mtp_round_graph_exec_ = nullptr;
  cudaGraph_t mtp_verify_only_graph_ = nullptr;
  cudaGraphExec_t mtp_verify_only_graph_exec_ = nullptr;
  umminfer::native_hot_reload::CudaGraphGuard mtp_graph_guard_{};
  bool suffix_draft_enabled_ = true;
  bool adaptive_mtp_enabled_ = true;

  // ---- Optional zero-NCCL NVSwitch TP Markov head (P2-2 wiring) ----------
  // Rank 0 aliases the engine buffers/stream; peers own one compact arena.
  struct TpRank {
    cudaStream_t st = nullptr;  // rank 0 == stream_ (not owned)
    cudaGraph_t mg = nullptr;
    cudaGraphExec_t mx = nullptr;
    dev_bf16 *mw1 = nullptr, *rw = nullptr, *rb = nullptr, *bf = nullptr;
    dev_bf16 *z = nullptr, *h = nullptr, *f = nullptr, *ws = nullptr;
    int* ids = nullptr;  // rank 0 == d_ids_
    dev_bf16 *state = nullptr, *lat = nullptr;
    void* arena = nullptr;  // peer-only single allocation
    int v0 = 0, S = 0;
  };
  bool tp_enabled_ = false;
  int tp_world_ = 1, tp_ctas_ = 0;
  std::vector<TpRank> tp_r_;
  tp::NvSwitchP2pGroup tp_group_;
  cudaEvent_t tp_prop_ev_ = nullptr;
  cudaGraph_t tp_prop_g_ = nullptr, tp_verify_g_ = nullptr;
  cudaGraphExec_t tp_prop_x_ = nullptr, tp_verify_x_ = nullptr;

  void tp_sync_peers() {
    for (int r = 1; r < tp_world_; ++r) {
      INK_CUDA_CHECK(cudaSetDevice(r));
      INK_CUDA_CHECK(cudaStreamSynchronize(tp_r_[r].st));
    }
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
  }
  static void tp_gd(cudaGraph_t& g) {
    if (g) { cudaGraphDestroy(g); g = nullptr; }
  }
  static void tp_gx(cudaGraphExec_t& e) {
    if (e) { cudaGraphExecDestroy(e); e = nullptr; }
  }
  void tp_destroy_round_graphs() {
    tp_gx(tp_prop_x_); tp_gd(tp_prop_g_);
    tp_gx(tp_verify_x_); tp_gd(tp_verify_g_);
  }

  void tp_shutdown() {
    if (tp_r_.empty()) return;
    for (int r = 0; r < tp_world_; ++r) {
      cudaSetDevice(r);
      if (tp_r_[r].st) cudaStreamSynchronize(tp_r_[r].st);
    }
    tp_destroy_round_graphs();
    for (int r = 0; r < tp_world_; ++r) {
      TpRank& q = tp_r_[r];
      tp_gx(q.mx); tp_gd(q.mg);
      if (r != 0) { cudaSetDevice(r); cudaFree(q.arena); cudaStreamDestroy(q.st); }
    }
    if (tp_prop_ev_) cudaEventDestroy(tp_prop_ev_);
    tp_group_.destroy();
    tp_r_.clear();
    tp_enabled_ = false;
    tp_world_ = 1;
    tp_prop_ev_ = nullptr;
  }

  bool enable_tp_markov(const std::vector<int>& tp_gpus) {
    if (tp_enabled_) return true;
    if (!enable_mtp_ || !mw_.loaded || !mw_.w_fold || !mtp_z_base_) return false;
    const int W = static_cast<int>(tp_gpus.size());
    if ((W != 2 && W != 4) || tp_gpus[0] != gpu_) return false;
    for (int r = 0; r < W; ++r)  // group ranks are logical ordinals 0..W-1
      if (tp_gpus[r] != r) return false;

    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    // The rank-0 Markov graph bakes d_ids_ (and only d_ids_) as a raw device
    // pointer at capture. ensure_workspace() frees/reallocates d_ids_ when a
    // prompt exceeds cap_m_; the per-rank Markov graph is never recaptured, so
    // pre-grow to the max sequence bound here. generate() rejects m beyond
    // max_seq_, hence the alias stays valid for the Engine lifetime.
    ensure_workspace(max_seq_);
    destroy_graph(/*count_invalidation=*/false);
    constexpr int R = kMtpMarkovRank, H = kHidden, B = kMtpDraftTokens;
    const int V = kVocabOut;
    const size_t n1 = (size_t)kVocabPadded * R, n2 = (size_t)3 * R * (2 * R + 2 * H);
    const size_t n3 = 3 * R, n4 = V, n5 = (size_t)B * V, n6 = (size_t)B * H,
                   n7 = H;
    tp_world_ = W;
    tp_ctas_ = tp::tp_markov_grid(num_sms_);
    tp_group_.init(W);
    tp_r_.resize(W);
    for (int r = 0; r < W; ++r) {
      TpRank& q = tp_r_[r];
      const int S0 = (kVocabOut + W - 1) / W;
      q.v0 = r * S0;
      q.S = std::max(0, std::min(kVocabOut - q.v0, S0));
      const size_t n8 = (size_t)((q.S + 3) & ~3) * R;  // 4-row tile padding
      if (r == 0) {
        // Rank 0 aliases the engine's primary-GPU buffers (zero copy).
        q.st = stream_;
        q.mw1 = const_cast<dev_bf16*>(mw_.markov_w1);
        q.rw = const_cast<dev_bf16*>(mw_.rnn_w);
        q.rb = const_cast<dev_bf16*>(mw_.rnn_b);
        q.bf = const_cast<dev_bf16*>(mw_.b_fold);
        q.z = mtp_z_base_; q.h = mtp_h_ + kHidden;
        q.f = mtp_f_rnn_;
        q.ws = const_cast<dev_bf16*>(mw_.w_fold + (size_t)q.v0 * R);
        q.ids = d_ids_; q.state = mtp_state_; q.lat = mtp_latent_;
        continue;
      }
      INK_CUDA_CHECK(cudaSetDevice(r));
      INK_CUDA_CHECK(cudaStreamCreate(&q.st));
      const size_t bytes = 2 * (n1 + n2 + n3 + n4 + n5 + n6 + n7 + n8) +
                           8 * sizeof(int) + 2 * R * sizeof(dev_bf16) +
                           R * sizeof(dev_bf16);
      INK_CUDA_CHECK(cudaMalloc(&q.arena, bytes));
      char* p = static_cast<char*>(q.arena);
      auto slot = [&](size_t n) {
        auto* qp = reinterpret_cast<dev_bf16*>(p);
        p += n * sizeof(dev_bf16);
        return qp;
      };
      q.mw1 = slot(n1); q.rw = slot(n2); q.rb = slot(n3); q.bf = slot(n4);
      q.z = slot(n5); q.h = slot(n6); q.f = slot(n7); q.ws = slot(n8);
      // Dynamic activations are read over P2P/UVA from GPU0 (shard bytes only),
      // avoiding a per-round full-V copy; only the anchor id is copied per round.
      q.z = mtp_z_base_; q.h = mtp_h_ + kHidden; q.f = mtp_f_rnn_;
      q.ids = reinterpret_cast<int*>(p); p += 8 * sizeof(int);
      q.state = reinterpret_cast<dev_bf16*>(p); p += 2 * R * sizeof(dev_bf16);
      q.lat = reinterpret_cast<dev_bf16*>(p);
      auto pc = [&](void* d, const void* s, size_t n) {
        INK_CUDA_CHECK(cudaMemcpyPeer(d, r, s, gpu_, n));
      };
      pc(q.mw1, mw_.markov_w1, n1 * 2);
      pc(q.rw, mw_.rnn_w, n2 * 2);
      pc(q.rb, mw_.rnn_b, n3 * 2);
      pc(q.bf, mw_.b_fold, n4 * 2);
      pc(q.ws, mw_.w_fold + (size_t)q.v0 * R, (size_t)q.S * R * 2);
    }
    // One graph per rank; the epoch/mailbox state advances in device memory.
    for (int r = 0; r < W; ++r) {
      TpRank& q = tp_r_[r];
      INK_CUDA_CHECK(cudaSetDevice(r));
      INK_CUDA_CHECK(cudaStreamBeginCapture(q.st, cudaStreamCaptureModeGlobal));
      tp::launch_sharded_markov_7step_tp(
          tp_group_, r, q.mw1, q.rw, q.rb, q.ws, q.bf, q.z, q.h, q.f, q.ids,
          q.state, q.lat, V, q.v0, q.S, R, H, B, kLogitSoftcap, tp_ctas_, q.st);
      INK_CUDA_CHECK(cudaStreamEndCapture(q.st, &q.mg));
      INK_CUDA_CHECK(cudaGraphInstantiate(&q.mx, q.mg, nullptr, nullptr, 0));
    }
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    INK_CUDA_CHECK(cudaEventCreateWithFlags(&tp_prop_ev_, cudaEventDisableTiming));
    tp_enabled_ = true;
    return true;
  }
  int tp_markov_world_size() const { return tp_enabled_ ? tp_world_ : 1; }

  void tp_capture_round_graphs() {
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    INK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    mtp_propose_dev(/*with_markov=*/false);
    INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &tp_prop_g_));
    INK_CUDA_CHECK(cudaGraphInstantiate(&tp_prop_x_, tp_prop_g_, nullptr, nullptr, 0));
    INK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    mtp_verify_tail_dev();
    INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &tp_verify_g_));
    INK_CUDA_CHECK(cudaGraphInstantiate(&tp_verify_x_, tp_verify_g_, nullptr, nullptr, 0));
  }

  // Proposal -> sharded Markov replay on all ranks -> verify. The primary stream
  // is queued prop -> rank0 chain -> verify in one host step so the 12 ms verify
  // has no launch bubble; peers are enqueued next and wait on the proposal event.
  void run_tp_mtp_round() {
    const uint64_t gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t ep = active_layout_epoch_.load(std::memory_order_acquire);
    if (use_cuda_graph_) {
      if (!mtp_graph_guard_.is_valid(gen, ep)) {
        tp_destroy_round_graphs();
        tp_capture_round_graphs();
        mtp_graph_guard_.mark_captured(gen, ep);
        ++graph_guard_stats_.captures;
      } else {
        ++graph_guard_stats_.replays;
      }
      INK_CUDA_CHECK(cudaGraphLaunch(tp_prop_x_, stream_));
    } else {
      mtp_propose_dev(/*with_markov=*/false);
    }
    INK_CUDA_CHECK(cudaEventRecord(tp_prop_ev_, stream_));
    // Keep stream_ fully ordered first (chain then verify) to remove bubbles.
    INK_CUDA_CHECK(cudaGraphLaunch(tp_r_[0].mx, stream_));
    if (use_cuda_graph_)
      INK_CUDA_CHECK(cudaGraphLaunch(tp_verify_x_, stream_));
    else
      mtp_verify_tail_dev();
    for (int r = 1; r < tp_world_; ++r) {
      TpRank& q = tp_r_[r];
      INK_CUDA_CHECK(cudaSetDevice(r));
      INK_CUDA_CHECK(cudaStreamWaitEvent(q.st, tp_prop_ev_, 0));
      INK_CUDA_CHECK(cudaMemcpyAsync(q.ids, h_pinned_id_, sizeof(int),
                                     cudaMemcpyHostToDevice, q.st));
      INK_CUDA_CHECK(cudaGraphLaunch(q.mx, q.st));
    }
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
  }

  mutable std::mutex reload_mu_;
  std::atomic<uint64_t> active_logic_gen_{1};
  std::atomic<uint64_t> active_layout_epoch_{1};
  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats_{};
  umminfer::native_hot_reload::TwoPhaseCommitMachine tpc_machine_{};
  uint64_t next_reload_tx_id_ = 1;
  HotCubinModule active_hot_mod_{};
  HotDecodeTable active_hot_table_{};
  std::string active_cubin_sha256_;

  // Lazy-loaded pure C++/CUDA Inkling2VisionEncoder + grow-only staging buffers
  // (0 extra startup time or VRAM for text-only requests).
#ifdef UMM_INKLING2_HAS_VISION
  std::unique_ptr<umminfer::inkling2_vision::Inkling2VisionEncoder>
      vision_encoder_;
#endif
  dev_bf16* vision_embeds_dev_ = nullptr;
  int* vision_pos_dev_ = nullptr;
  int vision_buf_cap_tokens_ = 0;

  Impl(const std::string& model_dir, int gpu, int max_seq, bool enable_mtp,
       bool use_cuda_graph, FullTpRole ftp = FullTpRole{})
      : ftp_rank_(ftp.rank),
        ftp_world_(ftp.world),
        ftp_group_(ftp.group),
        model_dir_(model_dir),
        gpu_(gpu),
        max_seq_(max_seq),
        enable_mtp_(enable_mtp),
        use_cuda_graph_(use_cuda_graph) {
    if (ftp_world_ != 1 && ftp_world_ != 2 && ftp_world_ != 4) {
      throw std::invalid_argument("Unsupported full TP world size");
    }
    q_heads_ = kQHeads / ftp_world_;
    kv_heads_ = kKVHeads / ftp_world_;
    q_width_ = q_heads_ * kHeadDim;
    kv_width_ = kv_heads_ * kHeadDim;
    rel_width_ = q_heads_ * kRelDim;
    dyn_width_ = kv_heads_ * kConvK;
    {
      const int S0 = (kVocabOut + ftp_world_ - 1) / ftp_world_;
      vocab_v0_ = ftp_rank_ * S0;
      vocab_S_ = std::max(0, std::min(kVocabOut - vocab_v0_, S0));
    }
    const auto t0 = std::chrono::steady_clock::now();
    fp8_kv_ = env_flag("UMM_INKLING2_FP8_KV", false);
    prefix_cache_enabled_ = env_flag("UMM_INKLING2_PREFIX_CACHE", true);
    use_si6_chain_ = env_flag("UMM_INKLING2_SI6_CHAIN", true);
    if (const char* w = std::getenv("UMM_P4_MTP_WIDTH")) {
      int wv = std::atoi(w);
      if (wv >= 2 && wv <= kMtpBlockSize) {
        p4_mtp_width_ = wv;
        p4_draft_steps_ = wv - 1;
      }
    }
    const bool force_bf16_dense = env_flag("UMM_INKLING2_BF16_DENSE", false);
    const bool fp8_dense_env = env_flag("UMM_INKLING2_FP8_DENSE", true);
    use_fp8_dense_ = (ftp_world_ > 1) || (!force_bf16_dense && fp8_dense_env);
    use_fp8_lmhead_ =
        (ftp_world_ > 1) ||
        (!force_bf16_dense && !env_flag("UMM_INKLING2_BF16_LMHEAD", false) &&
         env_flag("UMM_INKLING2_FP8_LMHEAD", true));
    use_moe_tc_m8_ = env_flag("UMM_INKLING2_MOE_TC_M8", true);
    use_moe_tc_prefill_grouped_ =
        use_moe_tc_m8_ && env_flag("UMM_INKLING2_MOE_TC_PREFILL_GROUPED", true);
    // Wave 171: When the zero-overhead TensorCore grouped prefill kernel is
    // enabled (reusing w13_tc/w2_tc with 0 extra weight VRAM), skip the legacy
    // 38 GiB BF16 pre-scale arena by default (opt-in via env=1).
    moe_tc_prefill_ =
        (ftp_world_ == 1) &&
        env_flag("UMM_INKLING2_MOE_TC_PREFILL", !use_moe_tc_prefill_grouped_);
    suffix_draft_enabled_ = env_flag("UMM_INKLING2_SUFFIX_DRAFT", true);
    adaptive_mtp_enabled_ = env_flag("UMM_INKLING2_ADAPTIVE_MTP", true);

    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    INK_CUDA_CHECK(
        cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, gpu_));
    INK_CUDA_CHECK(cudaStreamCreate(&stream_));
    INK_CUDA_CHECK(
        cudaEventCreateWithFlags(&step_done_ev_, cudaEventDisableTiming));
    INK_CUBLAS_CHECK(cublasCreate(&cublas_));
    INK_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    INK_CUBLAS_CHECK(cublasSetAtomicsMode(cublas_, CUBLAS_ATOMICS_NOT_ALLOWED));

    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_id_, sizeof(int) * 8));
    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_pos_, sizeof(int)));
    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_argmax_, sizeof(int) * 8));
    INK_CUDA_CHECK(cudaMalloc(&d_argmax_, sizeof(int) * 8));
    INK_CUDA_CHECK(cudaMalloc(&d_anchor_pos_, sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&d_mtp_ctx_len_, sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&d_commit_len_, sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&d_out_tokens_, sizeof(int) * kMtpBlockSize));
    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_mtp_out_, sizeof(int) * 9));
    const int arg_cap = std::max(num_sms_ * 16, kMtpBlockSize * 256);
    INK_CUDA_CHECK(cudaMalloc(&argmax_part_val_, sizeof(float) * arg_cap));
    INK_CUDA_CHECK(cudaMalloc(&argmax_part_idx_, sizeof(int) * arg_cap));
    const size_t split_slots =
        std::max<size_t>(static_cast<size_t>(kMtpBlockSize) * 16, 128u * 8u);
    INK_CUDA_CHECK(cudaMalloc(&attn_split_acc_,
                              sizeof(float) * split_slots * q_heads_ *
                                  kHeadDim));
    INK_CUDA_CHECK(
        cudaMalloc(&attn_split_ml_, sizeof(float) * split_slots * q_heads_ * 2));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_expert_id_, sizeof(int) * 128));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_cnt_, sizeof(int) * 128));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_off_, sizeof(int) * 128));
    INK_CUDA_CHECK(cudaMalloc(&moe_x_slabs_, sizeof(uint4) * 72 * 32));
    INK_CUDA_CHECK(cudaMalloc(&moe_x_inv_, sizeof(float) * 8));
    INK_CUDA_CHECK(
        cudaMalloc(&g_rank_f32_, sizeof(float) * 3 * kMtpBlockSize * kGateRank));
    INK_CUDA_CHECK(
        cudaMemset(g_rank_f32_, 0, sizeof(float) * 3 * kMtpBlockSize * kGateRank));
    // Compact flat pair list for the scalable m>8 layout (max_seq*topk);
    // the legacy m<=8 layout uses fixed u*64 strides (up to 128*64 entries).
    INK_CUDA_CHECK(cudaMalloc(
        &moe_g_pairs_,
        sizeof(int) * std::max<size_t>(
                          static_cast<size_t>(max_seq_) * kTopK, 128 * 64)));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_num_uniq_, sizeof(int)));
    INK_CUDA_CHECK(
        cudaMalloc(&logits_f32_, sizeof(float) * kMtpBlockSize * vocab_S_));

    load_weights(model_dir);
    alloc_caches();
    ensure_workspace(256);
    reset_cache();

    size_t free_b = 0, total_b = 0;
    INK_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    peak_bytes_ = total_b - free_b;
    load_ms_ = ms_since(t0);
  }

  ~Impl() {
    set_hot_decode_table(nullptr);
    destroy_graph(/*count_invalidation=*/false);
    tp_shutdown();
    active_hot_mod_.unload();
    prefix_cache_.clear();
    free_workspace();
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(d_block_table_);
    for (auto& kv : peer_ipc_ptrs_) {
      if (kv.second) cudaIpcCloseMemHandle(kv.second);
    }
    peer_ipc_ptrs_.clear();
#if defined(UMMINFER_WITH_GDR_RDMA)
    gdr_tx_mr_.reset();
    gdr_rx_mr_.reset();
    gdr_channel_.reset();
#endif
    cf(ipc_kv_slab_);
    cf(ipc_rx_slab_);
    cf(d_swa_slots_);
    cf(k_pool_);
    cf(v_pool_);
    cf(k_pool_fp8_);
    cf(v_pool_fp8_);
    cf(k_scale_pool_);
    cf(v_scale_pool_);
    cf(conv_k_);
    cf(conv_v_);
    cf(conv_attn_);
    cf(conv_mlp_);
    cf(conv_k_snap_);
    cf(conv_v_snap_);
    cf(conv_attn_snap_);
    cf(conv_mlp_snap_);
    cf(swa_k_backup_);
    cf(swa_v_backup_);
    cf(swa_k_backup_fp8_);
    cf(swa_v_backup_fp8_);
    cf(swa_k_scale_backup_);
    cf(swa_v_scale_backup_);
    cf(mtp_ctx_k_);
    cf(mtp_ctx_v_);
    cf(mtp_f_rnn_);
    cf(mtp_x_);
    cf(mtp_h_);
    cf(mtp_q_);
    cf(mtp_k_);
    cf(mtp_v_);
    cf(mtp_a_);
    cf(mtp_o_);
    cf(mtp_gate_);
    cf(mtp_up_);
    cf(mtp_z_base_);
    cf(mtp_state_);
    cf(mtp_latent_);
    cf(mtp_bias_);
    dflash2_.release();
    cf(w_fold_buf_);
    cf(b_fold_buf_);
    cf(fp8_dequant_scratch_);
    cf(mtp_arena_);
    cf(fp8_weight_arena_);
    cf(weight_arena_);
    cf(bf16_expand_arena_);
    cf(moe_tc_arena_);
    cf(d_argmax_);
    cf(d_vis_scores_);
    cf(d_vis_keep_cols_);
    cf(d_kv_compact_k_);
    cf(d_kv_compact_v_);
    cf(d_kv_compact_k_fp8_);
    cf(d_kv_compact_v_fp8_);
    cf(d_kv_compact_ks_);
    cf(d_kv_compact_vs_);
    visual_sessions_.clear();
    cf(d_anchor_pos_);
    cf(d_mtp_ctx_len_);
    cf(d_commit_len_);
    cf(d_out_tokens_);
    cf(argmax_part_val_);
    cf(argmax_part_idx_);
    cf(attn_split_acc_);
    cf(attn_split_ml_);
    cf(moe_g_expert_id_);
    cf(moe_g_cnt_);
    cf(moe_g_off_);
    cf(moe_g_pairs_);
    cf(moe_g_num_uniq_);
    cf(moe_x_slabs_);
    cf(moe_x_inv_);
    cf(g_rank_f32_);
    cf(logits_f32_);
    cf(vision_embeds_dev_);
    cf(vision_pos_dev_);
    vision_buf_cap_tokens_ = 0;
#ifdef UMM_INKLING2_HAS_VISION
    vision_encoder_.reset();
#endif
    if (h_pinned_id_) cudaFreeHost(h_pinned_id_);
    if (h_pinned_pos_) cudaFreeHost(h_pinned_pos_);
    if (h_pinned_argmax_) cudaFreeHost(h_pinned_argmax_);
    if (h_pinned_mtp_out_) cudaFreeHost(h_pinned_mtp_out_);
    if (cublas_) cublasDestroy(cublas_);
    if (step_done_ev_) cudaEventDestroy(step_done_ev_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  void destroy_graph(bool count_invalidation = false) {
    if (decode_graph_exec_) {
      cudaGraphExecDestroy(decode_graph_exec_);
      decode_graph_exec_ = nullptr;
      if (count_invalidation) ++graph_guard_stats_.guard_invalidations;
    }
    if (decode_graph_) {
      cudaGraphDestroy(decode_graph_);
      decode_graph_ = nullptr;
    }
    decode_graph_guard_.reset();
    if (mtp_round_graph_exec_) {
      cudaGraphExecDestroy(mtp_round_graph_exec_);
      mtp_round_graph_exec_ = nullptr;
      if (count_invalidation) ++graph_guard_stats_.guard_invalidations;
    }
    if (mtp_round_graph_) {
      cudaGraphDestroy(mtp_round_graph_);
      mtp_round_graph_ = nullptr;
    }
    if (mtp_verify_only_graph_exec_) {
      cudaGraphExecDestroy(mtp_verify_only_graph_exec_);
      mtp_verify_only_graph_exec_ = nullptr;
    }
    if (mtp_verify_only_graph_) {
      cudaGraphDestroy(mtp_verify_only_graph_);
      mtp_verify_only_graph_ = nullptr;
    }
    mtp_graph_guard_.reset();
    tp_destroy_round_graphs();
  }

  void load_weights(const std::string& model_dir) {
    ModelStore store(model_dir);
    const auto& mf = store.main();

    // Restack cross-pass queries into [12, 4, 2304] F32 on host.
    const float* cpq = store.f32_main("model.llm.middle_cycle_cross_pass_queries");
    const float* cpkv =
        store.f32_main("model.llm.middle_cycle_cross_pass_kv_queries");
    std::vector<float> msg_q_host(12u * 4u * kHidden);
    for (int l = 0; l < 12; ++l) {
      std::memcpy(msg_q_host.data() + (l * 4 + 0) * kHidden,
                  cpq + (2 * l) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 1) * kHidden,
                  cpkv + (2 * l) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 2) * kHidden,
                  cpkv + (2 * l + 1) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 3) * kHidden,
                  cpq + (2 * l + 1) * kHidden, kHidden * sizeof(float));
    }

    ArenaBuilder ab;
    auto add_bf16 = [&](const std::string& name, const dev_bf16*& dst) {
      const auto& info = mf.info(name);
      if (info.dtype != "BF16")
        throw std::runtime_error("Expected BF16 for " + name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };
    auto add_f32 = [&](const std::string& name, const float*& dst) {
      const auto& info = mf.info(name);
      if (info.dtype != "F32")
        throw std::runtime_error("Expected F32 for " + name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };
    auto add_u8 = [&](const std::string& name, const uint8_t*& dst) {
      const auto& info = mf.info(name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };

    // Pending W8 quantization specs (quantized directly on GPU into fp8_weight_arena_
    // so we avoid retaining redundant BF16 copies and save ~1.49 GiB VRAM!).
    // unembed uses row-wise FP8 E4M3; dense attention weights use row-wise Biased-INT8
    // (u8 = q_s8 + 128, 7-bit mantissa -> ~6x lower quantization error, min_cos >= 0.999!).
    struct Fp8Spec {
      const void* host_bf16 = nullptr;
      int rows = 0;
      int cols = 0;
      size_t fp8_off = 0;
      size_t scale_off = 0;
      const uint8_t** dst_fp8 = nullptr;
      const float** dst_scale = nullptr;
      bool use_int8 = false;
    };
    std::vector<Fp8Spec> fp8_specs;
    size_t fp8_arena_bytes = 0;
    auto schedule_w8 = [&](const std::string& name, int rows, int cols,
                           const uint8_t*& dst_fp8, const float*& dst_scale,
                           bool use_int8, int row_offset = 0) {
      const auto& info = mf.info(name);
      if (info.dtype != "BF16")
        throw std::runtime_error("Expected BF16 for " + name);
      const uint8_t* base =
          static_cast<const uint8_t*>(mf.host_ptr(info)) +
          static_cast<size_t>(row_offset) * cols * sizeof(dev_bf16);
      const size_t fp8_off = align256(fp8_arena_bytes);
      fp8_arena_bytes = fp8_off + static_cast<size_t>(rows) * cols;
      const size_t sc_off = align256(fp8_arena_bytes);
      fp8_arena_bytes = sc_off + static_cast<size_t>(rows) * sizeof(float);
      fp8_specs.push_back(
          {base, rows, cols, fp8_off, sc_off, &dst_fp8, &dst_scale, use_int8});
    };
    auto schedule_u8_buf = [&](const void* host_ptr, int rows, int cols,
                               const uint8_t*& dst_u8,
                               const float*& dst_scale) {
      const size_t fp8_off = align256(fp8_arena_bytes);
      fp8_arena_bytes = fp8_off + static_cast<size_t>(rows) * cols;
      const size_t sc_off = align256(fp8_arena_bytes);
      fp8_arena_bytes = sc_off + static_cast<size_t>(rows) * sizeof(float);
      fp8_specs.push_back(
          {host_ptr, rows, cols, fp8_off, sc_off, &dst_u8, &dst_scale, true});
    };
    auto schedule_fp8 = [&](const std::string& name, int rows, int cols,
                            const uint8_t*& dst_fp8, const float*& dst_scale,
                            int row_offset = 0) {
      schedule_w8(name, rows, cols, dst_fp8, dst_scale, /*use_int8=*/false,
                  row_offset);
    };
    auto schedule_u8 = [&](const std::string& name, int rows, int cols,
                           const uint8_t*& dst_u8, const float*& dst_scale,
                           int row_offset = 0) {
      schedule_w8(name, rows, cols, dst_u8, dst_scale, /*use_int8=*/true,
                  row_offset);
    };
    auto add_bf16_slice = [&](const std::string& name, size_t elem_off,
                              size_t elem_cnt, const dev_bf16*& dst) {
      const auto& info = mf.info(name);
      if (info.dtype != "BF16")
        throw std::runtime_error("Expected BF16 for " + name);
      const uint8_t* base = static_cast<const uint8_t*>(mf.host_ptr(info)) +
                            elem_off * sizeof(dev_bf16);
      ab.add(base, elem_cnt * sizeof(dev_bf16), dst);
    };

    // Global tensors.
    add_bf16("model.llm.embed.weight", gw_.embed);
    add_bf16("model.llm.embed_norm.weight", gw_.embed_norm);
    add_bf16("model.llm.norm.weight", gw_.final_norm);
    if (!use_fp8_lmhead_) {
      add_bf16("model.llm.unembed.weight", gw_.unembed);
    } else {
      schedule_fp8("model.llm.unembed.weight", vocab_S_, kHidden,
                   gw_.unembed_fp8, gw_.unembed_scale, vocab_v0_);
    }
    for (int j = 0; j < 23; ++j) {
      add_f32("model.llm.attn_res.attn_queries." + std::to_string(j),
              gw_.attn_queries[j]);
    }
    for (int j = 0; j < 24; ++j) {
      add_f32("model.llm.attn_res.mlp_queries." + std::to_string(j),
              gw_.mlp_queries[j]);
    }
    add_f32("model.llm.attn_res.output_query", gw_.output_query);
    ab.add(msg_q_host.data(), msg_q_host.size() * sizeof(float),
           gw_.message_queries);

    // 24 physical layers.
    std::vector<std::vector<uint16_t>> rel_proj_t_host(kLayers);
    std::vector<std::vector<uint16_t>> wo_shard_host(kLayers);
    std::vector<std::vector<uint16_t>> ksconv_shard_host(kLayers);
    std::vector<std::vector<uint16_t>> vsconv_shard_host(kLayers);
    static const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < kLayers; ++i) {
      auto& lw = lw_[i];
      lw.is_full = ((i + 1) % 6 == 0);
      lw.is_loop = (i >= kLoopStart && i < kLoopEnd);
      const std::string p = "model.llm.layers." + std::to_string(i);

      if (use_fp8_dense_) {
        schedule_u8(p + ".attn.wq_du.weight", q_width_, kHidden, lw.wq_fp8,
                    lw.wq_scale, ftp_rank_ * q_width_);
        schedule_u8(p + ".attn.wk_dv.weight", kv_width_, kHidden, lw.wk_fp8,
                    lw.wk_scale, ftp_rank_ * kv_width_);
        schedule_u8(p + ".attn.wv_dv.weight", kv_width_, kHidden, lw.wv_fp8,
                    lw.wv_scale, ftp_rank_ * kv_width_);
        if (ftp_world_ == 1) {
          schedule_u8(p + ".attn.wo_ud.weight", kHidden, kQWidth, lw.wo_fp8,
                      lw.wo_scale);
        } else {
          const auto& winfo = mf.info(p + ".attn.wo_ud.weight");
          const uint16_t* src = static_cast<const uint16_t*>(mf.host_ptr(winfo));
          auto& dst = wo_shard_host[i];
          dst.resize(static_cast<size_t>(kHidden) * q_width_);
          const int c0 = ftp_rank_ * q_width_;
          for (int d = 0; d < kHidden; ++d) {
            std::memcpy(dst.data() + static_cast<size_t>(d) * q_width_,
                        src + static_cast<size_t>(d) * kQWidth + c0,
                        static_cast<size_t>(q_width_) * sizeof(uint16_t));
          }
          schedule_u8_buf(dst.data(), kHidden, q_width_, lw.wo_fp8, lw.wo_scale);
        }
        schedule_u8(p + ".attn.gate_attn.weight", q_width_, kHidden,
                    lw.wgate_fp8, lw.wgate_scale, ftp_rank_ * q_width_);
        schedule_u8(p + ".attn.wr_du.weight", rel_width_, kHidden,
                    lw.wrel_fp8, lw.wrel_scale, ftp_rank_ * rel_width_);
      } else {
        add_bf16(p + ".attn.wq_du.weight", lw.wq);
        add_bf16(p + ".attn.wk_dv.weight", lw.wk);
        add_bf16(p + ".attn.wv_dv.weight", lw.wv);
        add_bf16(p + ".attn.wo_ud.weight", lw.wo);
        add_bf16(p + ".attn.gate_attn.weight", lw.wgate);
        add_bf16(p + ".attn.wr_du.weight", lw.wrel);
      }
      add_bf16_slice(p + ".attn.attn_sink_proj.weight",
                     static_cast<size_t>(ftp_rank_) * q_heads_ * kHidden,
                     static_cast<size_t>(q_heads_) * kHidden, lw.wsink);
      add_bf16(p + ".attn.rel_logits_proj.proj", lw.rel_proj);
      {
        const auto& rp_info = mf.info(p + ".attn.rel_logits_proj.proj");
        const uint16_t* src = static_cast<const uint16_t*>(mf.host_ptr(rp_info));
        auto& dst = rel_proj_t_host[i];
        dst.resize(static_cast<size_t>(kRelExtent) * kRelDim);
        for (int r = 0; r < kRelDim; ++r) {
          for (int c = 0; c < kRelExtent; ++c) {
            dst[c * kRelDim + r] = src[r * kRelExtent + c];
          }
        }
        ab.add(dst.data(), dst.size() * sizeof(uint16_t), lw.rel_proj_t);
      }
      add_bf16_slice(p + ".attn.q_l2_clip.scale",
                     static_cast<size_t>(ftp_rank_) * q_width_,
                     static_cast<size_t>(q_width_), lw.q_clip_scale);
      add_bf16_slice(p + ".attn.rel_l2_clip.scale",
                     static_cast<size_t>(ftp_rank_) * rel_width_,
                     static_cast<size_t>(rel_width_), lw.rel_clip_scale);

      if (lw.is_full) {
        add_bf16(p + ".q_input_norm.weight", lw.q_norm);
        add_bf16(p + ".k_input_norm.weight", lw.k_norm);
        add_bf16(p + ".v_input_norm.weight", lw.v_norm);
        if (ftp_world_ == 1) {
          add_bf16(p + ".attn.k_sconv.static_w", lw.k_sconv);
          add_bf16(p + ".attn.v_sconv.static_w", lw.v_sconv);
        } else {
          auto slice_full_sconv = [&](const std::string& nm,
                                      std::vector<uint16_t>& dst,
                                      const dev_bf16*& out_p) {
            const auto& si = mf.info(nm);
            const uint16_t* src = static_cast<const uint16_t*>(mf.host_ptr(si));
            dst.resize(static_cast<size_t>(kConvK) * kv_width_);
            const int c0 = ftp_rank_ * kv_width_;
            for (int lag = 0; lag < kConvK; ++lag) {
              std::memcpy(dst.data() + static_cast<size_t>(lag) * kv_width_,
                          src + static_cast<size_t>(lag) * kKVWidth + c0,
                          static_cast<size_t>(kv_width_) * sizeof(uint16_t));
            }
            ab.add(dst.data(), dst.size() * sizeof(uint16_t), out_p);
          };
          slice_full_sconv(p + ".attn.k_sconv.static_w", ksconv_shard_host[i],
                           lw.k_sconv);
          slice_full_sconv(p + ".attn.v_sconv.static_w", vsconv_shard_host[i],
                           lw.v_sconv);
        }
        add_bf16_slice(p + ".attn.k_sconv.weight_proj",
                       static_cast<size_t>(ftp_rank_) * dyn_width_ * kHidden,
                       static_cast<size_t>(dyn_width_) * kHidden,
                       lw.k_sconv_proj);
        add_bf16_slice(p + ".attn.v_sconv.weight_proj",
                       static_cast<size_t>(ftp_rank_) * dyn_width_ * kHidden,
                       static_cast<size_t>(dyn_width_) * kHidden,
                       lw.v_sconv_proj);
      } else {
        add_bf16(p + ".attn_norm.weight", lw.attn_norm);
        add_bf16_slice(p + ".attn.k_sconv.weight",
                       static_cast<size_t>(ftp_rank_) * kv_width_ * kConvK,
                       static_cast<size_t>(kv_width_) * kConvK, lw.k_sconv);
        add_bf16_slice(p + ".attn.v_sconv.weight",
                       static_cast<size_t>(ftp_rank_) * kv_width_ * kConvK,
                       static_cast<size_t>(kv_width_) * kConvK, lw.v_sconv);
      }
      add_bf16(p + ".mlp_norm.weight", lw.mlp_norm);
      add_bf16(p + ".attn_sconv.weight", lw.attn_sconv);
      add_bf16(p + ".mlp_sconv.weight", lw.mlp_sconv);
      add_bf16(p + ".mlp.gate.weight", lw.router_w);
      add_f32(p + ".mlp.gate.bias", lw.router_bias);

      lw.experts.nvfp4 = (i <= 19);
      add_u8(p + ".mlp.experts.w13_weight", lw.experts.w13);
      add_u8(p + ".mlp.experts.w13_weight_scale", lw.experts.w13_scale);
      add_u8(p + ".mlp.experts.w2_weight", lw.experts.w2);
      add_u8(p + ".mlp.experts.w2_weight_scale", lw.experts.w2_scale);
      if (lw.experts.nvfp4) {
        add_f32(p + ".mlp.experts.w13_weight_amax", lw.experts.w13_amax);
        add_f32(p + ".mlp.experts.w13_weight_outer_scale_denominator",
                lw.experts.w13_denom);
        add_f32(p + ".mlp.experts.w2_weight_amax", lw.experts.w2_amax);
        add_f32(p + ".mlp.experts.w2_weight_outer_scale_denominator",
                lw.experts.w2_denom);
      }

      if (lw.is_loop) {
        for (int c = 0; c < 4; ++c) {
          const std::string cp = p + ".controllers." + kCtrlNames[c];
          add_bf16(cp + ".down_weight", lw.ctrl[c].down);
          add_bf16(cp + ".forget_weight", lw.ctrl[c].forget);
          add_bf16(cp + ".gain_weight", lw.ctrl[c].gain);
        }
      }
    }

    weight_arena_ = ab.upload(stream_);

    // Upload & quantize scheduled dense matrices into fp8_weight_arena_ on GPU.
    if (!fp8_specs.empty()) {
      INK_CUDA_CHECK(
          cudaMalloc(&fp8_weight_arena_, std::max<size_t>(fp8_arena_bytes, 256)));
      constexpr int kChunkRows = 16384;
      const size_t max_stage_elems =
          static_cast<size_t>(kChunkRows) * static_cast<size_t>(kQWidth);
      dev_bf16* d_tmp_bf16 = nullptr;
      void* h_stage = nullptr;
      INK_CUDA_CHECK(cudaMalloc(&d_tmp_bf16, max_stage_elems * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMallocHost(&h_stage, max_stage_elems * sizeof(dev_bf16)));
      try {
        for (const auto& sp : fp8_specs) {
          uint8_t* dst_fp8 =
              static_cast<uint8_t*>(fp8_weight_arena_) + sp.fp8_off;
          float* dst_scale = reinterpret_cast<float*>(
              static_cast<uint8_t*>(fp8_weight_arena_) + sp.scale_off);
          *sp.dst_fp8 = dst_fp8;
          *sp.dst_scale = dst_scale;
          const uint8_t* src_bytes = static_cast<const uint8_t*>(sp.host_bf16);
          const size_t row_bytes = static_cast<size_t>(sp.cols) * sizeof(dev_bf16);
          int r_done = 0;
          while (r_done < sp.rows) {
            const int r_chunk = std::min(kChunkRows, sp.rows - r_done);
            const size_t bytes = static_cast<size_t>(r_chunk) * row_bytes;
            std::memcpy(h_stage, src_bytes + static_cast<size_t>(r_done) * row_bytes,
                        bytes);
            INK_CUDA_CHECK(cudaMemcpyAsync(d_tmp_bf16, h_stage, bytes,
                                           cudaMemcpyHostToDevice, stream_));
            if (sp.use_int8) {
              launch_quantize_bf16_to_u8_rowwise(
                  d_tmp_bf16, dst_fp8 + static_cast<size_t>(r_done) * sp.cols,
                  dst_scale + r_done, r_chunk, sp.cols, stream_);
            } else {
              launch_quantize_bf16_to_fp8_rowwise(
                  d_tmp_bf16, dst_fp8 + static_cast<size_t>(r_done) * sp.cols,
                  dst_scale + r_done, r_chunk, sp.cols, stream_);
            }
            INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            r_done += r_chunk;
          }
        }
      } catch (...) {
        cudaFreeHost(h_stage);
        cudaFree(d_tmp_bf16);
        throw;
      }
      INK_CUDA_CHECK(cudaFreeHost(h_stage));
      INK_CUDA_CHECK(cudaFree(d_tmp_bf16));

      if (use_fp8_dense_) {
        INK_CUDA_CHECK(cudaMalloc(
            &fp8_dequant_scratch_,
            static_cast<size_t>(kQWidth) * kHidden * sizeof(dev_bf16)));
      }
    }

    // W126-2: optional exact NVFP4 -> BF16 (code*block_scale) expansion for the
    // 20 NVFP4 MoE layers, consumed by the cuBLAS grouped TensorCore prefill
    // path. Each expanded product is exactly representable in BF16 (at most 5
    // significand bits). Skipped when the env flag is off or free VRAM is low.
    if (moe_tc_prefill_) {
      constexpr int kNvfp4Layers = 20;
      const size_t w13_bytes =
          static_cast<size_t>(kExperts) * (2 * kMoeInter) * kHidden *
          sizeof(dev_bf16);
      const size_t w2_bytes =
          static_cast<size_t>(kExperts) * kHidden * kMoeInter *
          sizeof(dev_bf16);
      const size_t layer_bytes = w13_bytes + w2_bytes;
      const size_t total_bytes = layer_bytes * kNvfp4Layers;
      size_t free_bytes = 0, total_bytes_dev = 0;
      INK_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes_dev));
      if (free_bytes >= total_bytes + (16ull << 30)) {
        INK_CUDA_CHECK(cudaMalloc(&bf16_expand_arena_, total_bytes));
        char* abase = static_cast<char*>(bf16_expand_arena_);
        for (int i = 0; i < kNvfp4Layers; ++i) {
          ExpertWeights& ex = lw_[i].experts;
          ex.w13_bf16_ps =
              reinterpret_cast<dev_bf16*>(abase + i * layer_bytes);
          ex.w2_bf16_ps = reinterpret_cast<dev_bf16*>(
              abase + i * layer_bytes + w13_bytes);
          launch_expand_nvfp4_prescaled_bf16(
              ex.w13, ex.w13_scale, ex.w13_bf16_ps,
              kExperts * (2 * kMoeInter), /*packed_bytes=*/kMoeInter,
              /*scale_blocks=*/kMoeInter / 8, stream_);
          launch_expand_nvfp4_prescaled_bf16(
              ex.w2, ex.w2_scale, ex.w2_bf16_ps, kExperts * kHidden,
              /*packed_bytes=*/kMoeInter / 2, /*scale_blocks=*/kMoeInter / 16,
              stream_);
        }
        fprintf(stderr,
                "[w126-2] NVFP4->BF16 pre-scale arena %.1f GiB enabled "
                "(free %.1f GiB)\n",
                total_bytes / (1024.0 * 1024 * 1024),
                free_bytes / (1024.0 * 1024 * 1024));
      } else {
        fprintf(stderr,
                "[w126-2] BF16 pre-scale skipped: need %.1f GiB, free %.1f "
                "GiB\n",
                total_bytes / (1024.0 * 1024 * 1024),
                free_bytes / (1024.0 * 1024 * 1024));
        moe_tc_prefill_ = false;
      }
    }

    // W135: Load-time kInter-sharded m16n8k16 register-direct TensorCore NVFP4
    // repack for m=2..8 MTP verify (~2.80 GiB/GPU on TP=4, ~11.2 GiB on TP=1).
    if (use_moe_tc_m8_) {
      constexpr int kNvfp4Layers = 20;
      const int kInter_loc = kMoeInter / ftp_world_;
      const int rb_w13 = kInter_loc / 32;
      const int slabs_w2 = kInter_loc / 16;
      const size_t w13_tc_b =
          align256(static_cast<size_t>(kExperts) * moetc::kW13Slabs * rb_w13 *
                   32u * sizeof(uint4));
      const size_t s13_tc_b =
          align256(static_cast<size_t>(kExperts) * moetc::kW13Slabs * rb_w13 *
                   8u * sizeof(uint2));
      const size_t w2_tc_b =
          align256(static_cast<size_t>(kExperts) * slabs_w2 *
                   moetc::kW2RowBlocks * 32u * sizeof(uint4));
      const size_t s2_tc_b =
          align256(static_cast<size_t>(kExperts) * slabs_w2 *
                   moetc::kW2RowBlocks * 8u * sizeof(uint2));
      const size_t layer_b = w13_tc_b + s13_tc_b + w2_tc_b + s2_tc_b;
      constexpr int kMxfp8Layers = kLayers - kNvfp4Layers;  // layers 20..23
      const size_t mx_w13_tc_b =
          align256(static_cast<size_t>(kExperts) * moetc::kW13Slabs * rb_w13 *
                   64u * sizeof(uint4));
      const size_t mx_s13_tc_b =
          align256(static_cast<size_t>(kExperts) * 72u * rb_w13 * 8u *
                   sizeof(uint2));
      const size_t mx_w2_tc_b =
          align256(static_cast<size_t>(kExperts) * slabs_w2 *
                   moetc::kW2RowBlocks * 64u * sizeof(uint4));
      const size_t mx_s2_tc_b =
          align256(static_cast<size_t>(kExperts) * (slabs_w2 / 2u) *
                   moetc::kW2RowBlocks * 8u * sizeof(uint2));
      const size_t mx_layer_b =
          mx_w13_tc_b + mx_s13_tc_b + mx_w2_tc_b + mx_s2_tc_b;
      const size_t total_b =
          layer_b * kNvfp4Layers + mx_layer_b * kMxfp8Layers;
      size_t free_bytes = 0, total_bytes_dev = 0;
      INK_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes_dev));
      if (free_bytes >= total_b + (4ull << 30)) {
        INK_CUDA_CHECK(cudaMalloc(&moe_tc_arena_, total_b));
        char* abase = static_cast<char*>(moe_tc_arena_);
        for (int i = 0; i < kNvfp4Layers; ++i) {
          ExpertWeights& ex = lw_[i].experts;
          char* lb = abase + i * layer_b;
          ex.w13_tc = reinterpret_cast<uint4*>(lb);
          ex.s13_tc = reinterpret_cast<uint2*>(lb + w13_tc_b);
          ex.w2_tc = reinterpret_cast<uint4*>(lb + w13_tc_b + s13_tc_b);
          ex.s2_tc =
              reinterpret_cast<uint2*>(lb + w13_tc_b + s13_tc_b + w2_tc_b);
          moetc::launch_repack_nvfp4_tc_tp(
              ex.w13, ex.w13_scale, ex.w13_tc, ex.s13_tc, ex.w2, ex.w2_scale,
              ex.w2_tc, ex.s2_tc, ftp_rank_, ftp_world_, stream_);
        }
        char* mx_base = abase + layer_b * kNvfp4Layers;
        for (int i = kNvfp4Layers; i < kLayers; ++i) {
          ExpertWeights& ex = lw_[i].experts;
          if (ex.nvfp4) continue;
          char* lb = mx_base + (i - kNvfp4Layers) * mx_layer_b;
          ex.w13_tc = reinterpret_cast<uint4*>(lb);
          ex.s13_tc = reinterpret_cast<uint2*>(lb + mx_w13_tc_b);
          ex.w2_tc = reinterpret_cast<uint4*>(lb + mx_w13_tc_b + mx_s13_tc_b);
          ex.s2_tc = reinterpret_cast<uint2*>(
              lb + mx_w13_tc_b + mx_s13_tc_b + mx_w2_tc_b);
          moetc::launch_repack_mxfp8_tc_tp(
              ex.w13, ex.w13_scale, ex.w13_tc, ex.s13_tc, ex.w2, ex.w2_scale,
              ex.w2_tc, ex.s2_tc, ftp_rank_, ftp_world_, stream_);
        }
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      } else {
        use_moe_tc_m8_ = false;
      }
    }

    // Optional DFlash2 block-parallel drafter (`incoai/Inkling-2-Mini-DFlash2`)
    // supersedes built-in 3-layer Markov MTP when UMM_INKLING2_DFLASH2_DIR is set.
    const char* df2_env = std::getenv("UMM_INKLING2_DFLASH2_DIR");
    if (enable_mtp_ && df2_env != nullptr && *df2_env != '\0') {
      dflash2_.w.load(df2_env, ftp_rank_, ftp_world_, stream_);
      dflash2_.alloc_fixed();
      p4_mtp_width_ = dflash2::kBlockSize;
      p4_draft_steps_ = dflash2::kDraftTokens;
      mw_.loaded = true;
      if (ftp_rank_ == 0) {
        std::fprintf(stderr,
                     "inkling2 DFlash2 drafter loaded dir=%s layers=%d "
                     "block_size=%d window=%d\n",
                     df2_env, dflash2::kLayers, dflash2::kBlockSize,
                     dflash2::kWindow);
      }
    } else if (enable_mtp_) {
      const auto& mtpf = store.mtp();
      const Bf16* fuse_raw = store.bf16_mtp("fuse_weight");
      std::vector<Bf16> fuse_alpha_host(16);
      for (int r = 0; r < 4; ++r) {
        float vals[4];
        float mx = -1e30f;
        for (int j = 0; j < 4; ++j) {
          vals[j] = fuse_raw[r * 4 + j].to_float();
          mx = std::max(mx, vals[j]);
        }
        float s = 0.0f;
        for (int j = 0; j < 4; ++j) {
          vals[j] = std::exp(vals[j] - mx);
          s += vals[j];
        }
        for (int j = 0; j < 4; ++j) {
          fuse_alpha_host[r * 4 + j] = Bf16(vals[j] / s);
        }
      }

      ArenaBuilder mab;
      auto madd = [&](const std::string& name, const dev_bf16*& dst) {
        const auto& info = mtpf.info(name);
        if (info.dtype != "BF16")
          throw std::runtime_error("Expected BF16 MTP tensor: " + name);
        mab.add(mtpf.host_ptr(info), info.byte_size, dst);
      };

      const dev_bf16* ho_w = nullptr;
      const dev_bf16* ho_b = nullptr;
      mab.add(fuse_alpha_host.data(), fuse_alpha_host.size() * sizeof(Bf16),
              mw_.fuse_alpha);
      madd("mask_embed", mw_.mask_embed);
      madd("norm.weight", mw_.final_norm);
      madd("markov_head.dflare_norm.weight", mw_.markov_dflare_norm);
      madd("markov_head.markov_w1.weight", mw_.markov_w1);
      madd("markov_head.rnn_proj.weight", mw_.rnn_w);
      madd("markov_head.rnn_proj.bias", mw_.rnn_b);
      madd("markov_head.hidden_out.weight", ho_w);
      madd("markov_head.hidden_out.bias", ho_b);

      for (int i = 0; i < kMtpLayers; ++i) {
        auto& ml = mw_.layers[i];
        ml.is_sliding = (i == 0 || i == 2);
        const std::string lp = "layers." + std::to_string(i);
        madd(lp + ".input_layernorm.weight", ml.input_norm);
        madd(lp + ".post_attention_layernorm.weight", ml.post_attn_norm);
        madd(lp + ".dflare_norm.weight", ml.dflare_norm);
        madd(lp + ".self_attn.q_proj.weight", ml.wq);
        madd(lp + ".self_attn.k_proj.weight", ml.wk);
        madd(lp + ".self_attn.v_proj.weight", ml.wv);
        madd(lp + ".self_attn.o_proj.weight", ml.wo);
        madd(lp + ".self_attn.q_norm.weight", ml.q_norm);
        madd(lp + ".self_attn.k_norm.weight", ml.k_norm);
        madd(lp + ".self_attn.k_proj_ctx.weight", ml.wk_ctx);
        madd(lp + ".self_attn.v_proj_ctx.weight", ml.wv_ctx);
        madd(lp + ".self_attn.k_norm_ctx.weight", ml.k_norm_ctx);
        madd(lp + ".mlp.gate_proj.weight", ml.wgate);
        madd(lp + ".mlp.up_proj.weight", ml.wup);
        madd(lp + ".mlp.down_proj.weight", ml.wdown);
      }

      mtp_arena_ = mab.upload(stream_);

      // Fold hidden_out into local unembed shard [vocab_v0_, vocab_v0_+vocab_S_).
      dev_bf16* temp_unembed = nullptr;
      const dev_bf16* unembed_for_fold = gw_.unembed;
      if (unembed_for_fold == nullptr) {
        const auto& uinfo = mf.info("model.llm.unembed.weight");
        const size_t ubytes =
            static_cast<size_t>(vocab_S_) * kHidden * sizeof(dev_bf16);
        const uint8_t* usrc =
            static_cast<const uint8_t*>(mf.host_ptr(uinfo)) +
            static_cast<size_t>(vocab_v0_) * kHidden * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMalloc(&temp_unembed, ubytes));
        INK_CUDA_CHECK(cudaMemcpyAsync(temp_unembed, usrc, ubytes,
                                       cudaMemcpyHostToDevice, stream_));
        unembed_for_fold = temp_unembed;
      }

      INK_CUDA_CHECK(cudaMalloc(
          &w_fold_buf_, sizeof(dev_bf16) * vocab_S_ * kMtpMarkovRank));
      INK_CUDA_CHECK(cudaMalloc(&b_fold_buf_, sizeof(dev_bf16) * vocab_S_));
      const float alpha = 1.0f, beta = 0.0f;
      INK_CUBLAS_CHECK(cublasGemmEx(
          cublas_, CUBLAS_OP_N, CUBLAS_OP_N, kMtpMarkovRank, vocab_S_, kHidden,
          &alpha, ho_w, CUDA_R_16BF, kMtpMarkovRank, unembed_for_fold,
          CUDA_R_16BF, kHidden, &beta, w_fold_buf_, CUDA_R_16BF, kMtpMarkovRank,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      launch_linear_bf16(cublas_, ho_b, unembed_for_fold, b_fold_buf_, 1,
                         kHidden, vocab_S_, stream_);
      INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      if (temp_unembed) cudaFree(temp_unembed);
      mw_.w_fold = w_fold_buf_;
      mw_.b_fold = b_fold_buf_;
      mw_.loaded = true;
    }
  }

  void alloc_caches() {
    kv_layout_ = KvRingLayout::build(max_seq_);
    h_block_table_ = kv_layout_.build_default_block_table();
    INK_CUDA_CHECK(
        cudaMalloc(&d_block_table_, h_block_table_.size() * sizeof(int32_t)));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_block_table_, h_block_table_.data(),
                                   h_block_table_.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));

    std::vector<int> swa_slots_h;
    swa_slots_h.reserve(kv_layout_.swa_slot_count);
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      if (kv_layout_.swa_ordinal[s] >= 0) swa_slots_h.push_back(s);
    }
    INK_CUDA_CHECK(
        cudaMalloc(&d_swa_slots_, swa_slots_h.size() * sizeof(int)));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_swa_slots_, swa_slots_h.data(),
                                   swa_slots_h.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    const size_t kv_elems = kv_layout_.total_positions * kv_width_;
    if (!fp8_kv_) {
      INK_CUDA_CHECK(cudaMalloc(&k_pool_, kv_elems * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&v_pool_, kv_elems * sizeof(dev_bf16)));
    } else {
      INK_CUDA_CHECK(cudaMalloc(&k_pool_fp8_, kv_elems * sizeof(uint8_t)));
      INK_CUDA_CHECK(cudaMalloc(&v_pool_fp8_, kv_elems * sizeof(uint8_t)));
      const size_t sc_elems = kv_layout_.total_positions * kv_heads_;
      INK_CUDA_CHECK(cudaMalloc(&k_scale_pool_, sc_elems * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(&v_scale_pool_, sc_elems * sizeof(float)));
    }

    INK_CUDA_CHECK(cudaMalloc(
        &conv_k_, static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK *
                      sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_v_, static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK *
                      sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_attn_, static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
                         sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_mlp_, static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
                        sizeof(float)));

    if (enable_mtp_) {
      INK_CUDA_CHECK(cudaMalloc(
          &conv_k_snap_, static_cast<size_t>(kTotalCacheSlots) * kMtpBlockSize *
                             kv_width_ * kConvK * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_v_snap_, static_cast<size_t>(kTotalCacheSlots) * kMtpBlockSize *
                             kv_width_ * kConvK * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_attn_snap_, static_cast<size_t>(kTotalCacheSlots) *
                                kMtpBlockSize * kHidden * kConvK *
                                sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_mlp_snap_, static_cast<size_t>(kTotalCacheSlots) *
                               kMtpBlockSize * kHidden * kConvK *
                               sizeof(float)));
      if (max_seq_ > kSwaWindow) {
        const size_t bk_elems = static_cast<size_t>(kv_layout_.swa_slot_count) *
                                kMtpBlockSize * kv_width_;
        if (!fp8_kv_) {
          INK_CUDA_CHECK(
              cudaMalloc(&swa_k_backup_, bk_elems * sizeof(dev_bf16)));
          INK_CUDA_CHECK(
              cudaMalloc(&swa_v_backup_, bk_elems * sizeof(dev_bf16)));
        } else {
          INK_CUDA_CHECK(
              cudaMalloc(&swa_k_backup_fp8_, bk_elems * sizeof(uint8_t)));
          INK_CUDA_CHECK(
              cudaMalloc(&swa_v_backup_fp8_, bk_elems * sizeof(uint8_t)));
          const size_t bk_sc = static_cast<size_t>(kv_layout_.swa_slot_count) *
                               kMtpBlockSize * kv_heads_;
          INK_CUDA_CHECK(
              cudaMalloc(&swa_k_scale_backup_, bk_sc * sizeof(float)));
          INK_CUDA_CHECK(
              cudaMalloc(&swa_v_scale_backup_, bk_sc * sizeof(float)));
        }
      }

      if (!dflash2_.w.loaded) {
        size_t mcur = 0;
        for (int i = 0; i < kMtpLayers; ++i) {
          mtp_kv_pos_off_[i] = mcur;
          mtp_kv_cap_[i] = mtp_slot_capacity(i, max_seq_);
          mtp_kv_mask_[i] = mtp_slot_ring_mask(i, max_seq_);
          mcur += static_cast<size_t>(mtp_kv_cap_[i]);
        }
        mtp_kv_total_pos_ = mcur;
        INK_CUDA_CHECK(cudaMalloc(&mtp_ctx_k_,
                                  mtp_kv_total_pos_ * kKVWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(cudaMalloc(&mtp_ctx_v_,
                                  mtp_kv_total_pos_ * kKVWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(cudaMalloc(&mtp_f_rnn_, kHidden * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_x_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_h_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_q_, kMtpBlockSize * kQWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_k_, kMtpBlockSize * kKVWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_v_, kMtpBlockSize * kKVWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_a_, kMtpBlockSize * kQWidth * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_o_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_gate_, kMtpBlockSize * kMtpInter * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_up_, kMtpBlockSize * kMtpInter * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_state_, 2 * kMtpMarkovRank * sizeof(dev_bf16)));
        INK_CUDA_CHECK(
            cudaMalloc(&mtp_latent_, kMtpMarkovRank * sizeof(dev_bf16)));
        INK_CUDA_CHECK(cudaMalloc(&mtp_bias_, vocab_S_ * sizeof(dev_bf16)));
      }
      INK_CUDA_CHECK(cudaMalloc(
          &mtp_z_base_, kMtpDraftTokens * vocab_S_ * sizeof(dev_bf16)));
    }
  }

  void free_workspace() {
    destroy_graph(/*count_invalidation=*/false);
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(d_ids_);
    cf(d_pos_);
    cf(h_cur_);
    cf(h_pre_);
    cf(h_prev_);
    cf(bs_buf_);
    cf(prev_bs_buf_);
    cf(msg4_buf_);
    cf(ar_out_);
    cf(gate_out_);
    cf(cat_buf_);
    cf(g_rank_buf_);
    cf(q_in_);
    cf(k_in_);
    cf(v_in_);
    cf(q_buf_);
    cf(k_buf_);
    cf(v_buf_);
    cf(k_conv_);
    cf(v_conv_);
    cf(dyn_w_buf_);
    cf(rel_s_buf_);
    cf(sink_buf_);
    cf(attn_out_);
    cf(gate_raw_);
    cf(o_buf_);
    cf(sconv_out_);
    cf(residual_f32_);
    cf(mlp_in_);
    cf(router_logits_);
    cf(topk_idx_);
    cf(topk_w_);
    cf(moe_inter_);
    cf(moe_partial_);
    cf(moe_out_);
    cf(tp_partial_f32_);
    cf(tc_gather_);
    cf(tc_y_);
    cf(tc_inter_);
    cf(tc_z_);
    cf(moe_pf_x_fp16_);
    cf(moe_pf_x_inv_);
    cf(moe_pf_inter_fp16_);
    cf(moe_pf_inter_inv_);
    cf(mtp_taps_);
    cf(mtp_mix_tmp_);
    cf(mtp_kv_tmp_);
    cap_m_ = 0;
  }

  void ensure_workspace(int m) {
    if (m <= cap_m_) return;
    free_workspace();
    cap_m_ = std::max(m, 256);
    const size_t M = static_cast<size_t>(cap_m_);
    INK_CUDA_CHECK(cudaMalloc(&d_ids_, M * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&d_pos_, M * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&h_cur_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&h_pre_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&h_prev_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&bs_buf_, 5 * M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&prev_bs_buf_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&msg4_buf_, 4 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&ar_out_, 3 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&gate_out_, 3 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&cat_buf_, M * 2 * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&g_rank_buf_, M * kGateRank * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&q_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&q_buf_, M * q_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_buf_, M * kv_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_buf_, M * kv_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_conv_, M * kv_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_conv_, M * kv_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&dyn_w_buf_, 2 * M * dyn_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&rel_s_buf_, M * rel_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&sink_buf_, M * q_heads_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&attn_out_, M * q_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&gate_raw_, M * q_width_ * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&o_buf_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&sconv_out_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&residual_f32_, M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&mlp_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&router_logits_, M * kExperts * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&topk_idx_, M * kTopK * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&topk_w_, M * kTopK * sizeof(float)));
    INK_CUDA_CHECK(
        cudaMalloc(&moe_inter_, M * kTopK * kMoeInter * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&moe_partial_, M * kTopK * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&moe_out_, M * kHidden * sizeof(dev_bf16)));
    if (use_moe_tc_prefill_grouped_) {
      INK_CUDA_CHECK(cudaMalloc(&moe_pf_x_fp16_, M * kHidden * sizeof(__half)));
      INK_CUDA_CHECK(cudaMalloc(&moe_pf_x_inv_, M * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &moe_pf_inter_fp16_,
          M * kTopK * (kMoeInter / std::max(1, ftp_world_)) * sizeof(__half)));
      INK_CUDA_CHECK(cudaMalloc(&moe_pf_inter_inv_, M * kTopK * sizeof(float)));
    }
    if (ftp_world_ > 1) {
      INK_CUDA_CHECK(cudaMalloc(&tp_partial_f32_, M * kHidden * sizeof(float)));
    }
    if (moe_tc_prefill_) {
      const size_t tc_rows = M * kTopK;
      INK_CUDA_CHECK(cudaMalloc(&tc_gather_,
                                tc_rows * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&tc_y_,
                                tc_rows * (2 * kMoeInter) * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(&tc_inter_,
                                tc_rows * kMoeInter * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&tc_z_, tc_rows * kHidden * sizeof(float)));
    }
    if (enable_mtp_) {
      INK_CUDA_CHECK(cudaMalloc(&mtp_taps_, M * 4 * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_mix_tmp_, M * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_kv_tmp_, M * kKVWidth * sizeof(dev_bf16)));
    }
  }

  void reset_cache() {
    live_visual_session_id_.clear();
    cur_pos_ = 0;
    mtp_ctx_len_ = 0;
    if (d_mtp_ctx_len_ != nullptr) {
      INK_CUDA_CHECK(cudaMemsetAsync(d_mtp_ctx_len_, 0, sizeof(int), stream_));
    }
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_k_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_v_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_attn_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_mlp_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
            sizeof(float),
        stream_));
    if (enable_mtp_ && mtp_f_rnn_ != nullptr) {
      INK_CUDA_CHECK(
          cudaMemsetAsync(mtp_f_rnn_, 0, kHidden * sizeof(dev_bf16), stream_));
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (tp_enabled_) tp_sync_peers();
  }

  void clear_prefix_cache() { prefix_cache_.clear(); }

  // ---- Dense Linear Dispatch (BF16 or Row-Wise FP8 W8A16) -----------------

  void linear_dense(const dev_bf16* x, const dev_bf16* w_bf16,
                    const uint8_t* w_fp8, const float* w_scale, dev_bf16* out,
                    int m, int in_n, int out_n) {
    if (w_fp8 != nullptr) {
      if (m <= kMtpBlockSize) {
        launch_linear_fp8_m8(x, w_fp8, w_scale, out, m, in_n, out_n, stream_);
      } else {
        launch_dequant_u8_rowwise_to_bf16(w_fp8, w_scale, fp8_dequant_scratch_,
                                          out_n, in_n, stream_);
        launch_linear_bf16(cublas_, x, fp8_dequant_scratch_, out, m, in_n,
                           out_n, stream_);
      }
      return;
    }
    launch_linear_bf16(cublas_, x, w_bf16, out, m, in_n, out_n, stream_);
  }

  // ---- Core Building Blocks -----------------------------------------------

  void apply_message_gate(const float* x, const float* msg,
                          const LayerWeights::Controller& ctrl, float* out,
                          int m) {
    launch_msg_gate_norm_cat(x, msg, cat_buf_, m, kHidden, stream_);
    launch_linear_bf16(cublas_, cat_buf_, ctrl.down, g_rank_buf_, m,
                       2 * kHidden, kGateRank, stream_);
    launch_msg_gate_apply(x, msg, g_rank_buf_, ctrl.forget, ctrl.gain, out, m,
                          kHidden, kGateRank, stream_);
  }

  void run_layer(int layer_idx, int slot, int m, int start_pos,
                 const int* d_pos_scalar, int K_bs, const float* msg4,
                 bool save_snaps, bool ar_precomputed = false) {
    const auto& lw = lw_[layer_idx];
    const bool is_boundary = (layer_idx % kBlockBoundary == 0);
    const int bs_stride = cap_m_ * kHidden;
    const int kv_ring_mask = kv_layout_.slot_mask[slot];
    const int swa_ord = kv_layout_.swa_ordinal[slot];
    const int32_t* slot_bt =
        d_block_table_ +
        static_cast<size_t>(slot) * kv_layout_.block_table_stride;

    // 1. Attention input (AR + optional MessageGate + RMSNorm).
    dev_bf16* q_ptr = q_in_;
    dev_bf16* k_ptr = q_in_;
    dev_bf16* v_ptr = q_in_;
    if (layer_idx == 0) {
      launch_rmsnorm(h_cur_, lw.attn_norm, q_in_, m, kHidden, stream_);
    } else if (!lw.is_full) {
      if (msg4 == nullptr) {
        if (m <= kMtpBlockSize) {
          launch_attn_res_rmsnorm_m1(
              bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
              gw_.attn_queries[layer_idx - 1], lw.attn_norm, nullptr, nullptr,
              q_in_, nullptr, nullptr, /*R=*/1, stream_, m);
        } else {
          launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                          /*partial_is_bf16=*/true,
                          gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/1, m,
                          kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(ar_out_, lw.attn_norm, q_in_, m, kHidden,
                                     stream_);
        }
      } else {
        if (m == 1) {
          if (!ar_precomputed) {
            launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                            /*partial_is_bf16=*/true,
                            gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/1,
                            m, kHidden, stream_);
          }
          launch_batched_msg_gate_rmsnorm3_m1(
              ar_out_, ar_out_, ar_out_, msg4, msg4 + kHidden,
              msg4 + 2 * kHidden, lw.ctrl[0].down, lw.ctrl[0].forget,
              lw.ctrl[0].gain, lw.ctrl[1].down, lw.ctrl[1].forget,
              lw.ctrl[1].gain, lw.ctrl[2].down, lw.ctrl[2].forget,
              lw.ctrl[2].gain, lw.attn_norm, lw.attn_norm, lw.attn_norm, q_in_,
              k_in_, v_in_, cat_buf_, g_rank_buf_, gate_out_, stream_);
        } else if (m <= kMtpBlockSize) {
          const bool fused_ar_cat = !ar_precomputed;
          if (fused_ar_cat) {
            launch_attn_res_msg_norm_cat_m8(
                bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
                gw_.attn_queries[layer_idx - 1], msg4,
                msg4 + static_cast<size_t>(m) * kHidden,
                msg4 + static_cast<size_t>(2) * m * kHidden, ar_out_, cat_buf_,
                g_rank_f32_, /*R=*/1, /*C=*/3, m, stream_);
          }
          launch_batched_msg_gate_rmsnorm_m8(
              ar_out_, ar_out_, ar_out_, msg4,
              msg4 + static_cast<size_t>(m) * kHidden,
              msg4 + static_cast<size_t>(2) * m * kHidden, lw.ctrl[0].down,
              lw.ctrl[0].forget, lw.ctrl[0].gain, lw.ctrl[1].down,
              lw.ctrl[1].forget, lw.ctrl[1].gain, lw.ctrl[2].down,
              lw.ctrl[2].forget, lw.ctrl[2].gain, lw.attn_norm, lw.attn_norm,
              lw.attn_norm, q_in_, k_in_, v_in_, cat_buf_, g_rank_buf_,
              gate_out_, m, /*C=*/3, /*skip_norm_cat=*/fused_ar_cat, stream_,
              g_rank_f32_);
        } else {
          if (!ar_precomputed) {
            launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                            /*partial_is_bf16=*/true,
                            gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/1,
                            m, kHidden, stream_);
          }
          for (int c = 0; c < 3; ++c) {
            float* go = gate_out_ + static_cast<size_t>(c) * m * kHidden;
            apply_message_gate(ar_out_,
                               msg4 + static_cast<size_t>(c) * m * kHidden,
                               lw.ctrl[c], go, m);
            dev_bf16* dst = (c == 0) ? q_in_ : (c == 1 ? k_in_ : v_in_);
            launch_rmsnorm_f32_to_bf16(go, lw.attn_norm, dst, m, kHidden,
                                       stream_);
          }
        }
        k_ptr = k_in_;
        v_ptr = v_in_;
      }
    } else {
      if (msg4 == nullptr && m <= kMtpBlockSize) {
        launch_attn_res_rmsnorm_m1(
            bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
            gw_.attn_queries[layer_idx - 1], lw.q_norm, lw.k_norm, lw.v_norm,
            q_in_, k_in_, v_in_, /*R=*/3, stream_, m);
      } else {
        const float* q0 = ar_out_;
        const float* k0 = ar_out_ + static_cast<size_t>(m) * kHidden;
        const float* v0 = ar_out_ + static_cast<size_t>(2) * m * kHidden;
        if (msg4 != nullptr && m == 1) {
          if (!ar_precomputed) {
            launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                            /*partial_is_bf16=*/true,
                            gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/3,
                            m, kHidden, stream_);
          }
          launch_batched_msg_gate_rmsnorm3_m1(
              q0, k0, v0, msg4, msg4 + kHidden, msg4 + 2 * kHidden,
              lw.ctrl[0].down, lw.ctrl[0].forget, lw.ctrl[0].gain,
              lw.ctrl[1].down, lw.ctrl[1].forget, lw.ctrl[1].gain,
              lw.ctrl[2].down, lw.ctrl[2].forget, lw.ctrl[2].gain, lw.q_norm,
              lw.k_norm, lw.v_norm, q_in_, k_in_, v_in_, cat_buf_, g_rank_buf_,
              gate_out_, stream_);
        } else if (msg4 != nullptr && m <= kMtpBlockSize) {
          const bool fused_ar_cat = !ar_precomputed;
          if (fused_ar_cat) {
            launch_attn_res_msg_norm_cat_m8(
                bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
                gw_.attn_queries[layer_idx - 1], msg4,
                msg4 + static_cast<size_t>(m) * kHidden,
                msg4 + static_cast<size_t>(2) * m * kHidden, ar_out_, cat_buf_,
                g_rank_f32_, /*R=*/3, /*C=*/3, m, stream_);
          }
          launch_batched_msg_gate_rmsnorm_m8(
              q0, k0, v0, msg4, msg4 + static_cast<size_t>(m) * kHidden,
              msg4 + static_cast<size_t>(2) * m * kHidden, lw.ctrl[0].down,
              lw.ctrl[0].forget, lw.ctrl[0].gain, lw.ctrl[1].down,
              lw.ctrl[1].forget, lw.ctrl[1].gain, lw.ctrl[2].down,
              lw.ctrl[2].forget, lw.ctrl[2].gain, lw.q_norm, lw.k_norm,
              lw.v_norm, q_in_, k_in_, v_in_, cat_buf_, g_rank_buf_, gate_out_,
              m, /*C=*/3, /*skip_norm_cat=*/fused_ar_cat, stream_, g_rank_f32_);
        } else {
          if (!ar_precomputed) {
            launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                            /*partial_is_bf16=*/true,
                            gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/3,
                            m, kHidden, stream_);
          }
          if (msg4 != nullptr) {
            float* gq = gate_out_;
            float* gk = gate_out_ + static_cast<size_t>(m) * kHidden;
            float* gv = gate_out_ + static_cast<size_t>(2) * m * kHidden;
            apply_message_gate(q0, msg4, lw.ctrl[0], gq, m);
            apply_message_gate(k0, msg4 + static_cast<size_t>(m) * kHidden,
                               lw.ctrl[1], gk, m);
            apply_message_gate(v0, msg4 + static_cast<size_t>(2) * m * kHidden,
                               lw.ctrl[2], gv, m);
            q0 = gq;
            k0 = gk;
            v0 = gv;
          }
          launch_rmsnorm_f32_to_bf16(q0, lw.q_norm, q_in_, m, kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(k0, lw.k_norm, k_in_, m, kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(v0, lw.v_norm, v_in_, m, kHidden, stream_);
        }
      }
      k_ptr = k_in_;
      v_ptr = v_in_;
    }

    // 2. Self-Attention Q/K/V projections + sconv + L2 clip / norm / log_scale.
    float* ck = conv_k_ + static_cast<size_t>(slot) * kv_width_ * kConvK;
    float* cv = conv_v_ + static_cast<size_t>(slot) * kv_width_ * kConvK;
    float* ca = conv_attn_ + static_cast<size_t>(slot) * kHidden * kConvK;
    float* cm = conv_mlp_ + static_cast<size_t>(slot) * kHidden * kConvK;

    float* ck_snap =
        save_snaps ? (conv_k_snap_ + static_cast<size_t>(slot) * kMtpBlockSize *
                                         kv_width_ * kConvK)
                   : nullptr;
    float* cv_snap =
        save_snaps ? (conv_v_snap_ + static_cast<size_t>(slot) * kMtpBlockSize *
                                         kv_width_ * kConvK)
                   : nullptr;
    float* ca_snap =
        save_snaps ? (conv_attn_snap_ + static_cast<size_t>(slot) *
                                            kMtpBlockSize * kHidden * kConvK)
                   : nullptr;
    float* cm_snap =
        save_snaps ? (conv_mlp_snap_ + static_cast<size_t>(slot) *
                                           kMtpBlockSize * kHidden * kConvK)
                   : nullptr;

    int K_mlp = K_bs;

    if (m == 1 && !save_snaps) {
      const int* pos_dev = (d_pos_scalar != nullptr) ? d_pos_scalar : d_pos_;
      dev_bf16* dyn_wk = dyn_w_buf_;
      dev_bf16* dyn_wv = dyn_w_buf_ + dyn_width_;

      // 2a. Fused Q + K + V + Gate + Rel + Sink (+ K/V dyn_sconv_proj) GEMV.
      if (ftp_world_ > 1) {
        launch_fused_qkv_gate_rel_sink_fp8_tp_m1(
            q_ptr, k_ptr, v_ptr, lw.wq_fp8, lw.wq_scale, lw.wk_fp8, lw.wk_scale,
            lw.wv_fp8, lw.wv_scale, lw.wgate_fp8, lw.wgate_scale, lw.wrel_fp8,
            lw.wrel_scale, lw.wsink, lw.k_sconv_proj, lw.v_sconv_proj, q_buf_,
            k_buf_, v_buf_, gate_raw_, rel_s_buf_, sink_buf_, dyn_wk, dyn_wv,
            lw.is_full, q_heads_, kv_heads_, stream_);
      } else if (lw.wq_fp8 != nullptr) {
        launch_fused_qkv_gate_rel_sink_fp8_m1(
            q_ptr, k_ptr, v_ptr, lw.wq_fp8, lw.wq_scale, lw.wk_fp8, lw.wk_scale,
            lw.wv_fp8, lw.wv_scale, lw.wgate_fp8, lw.wgate_scale, lw.wrel_fp8,
            lw.wrel_scale, lw.wsink, lw.k_sconv_proj, lw.v_sconv_proj, q_buf_,
            k_buf_, v_buf_, gate_raw_, rel_s_buf_, sink_buf_, dyn_wk, dyn_wv,
            lw.is_full, stream_);
      } else {
        launch_fused_qkv_gate_rel_sink_m1(
            q_ptr, k_ptr, v_ptr, lw.wq, lw.wk, lw.wv, lw.wgate, lw.wrel,
            lw.wsink, lw.k_sconv_proj, lw.v_sconv_proj, q_buf_, k_buf_, v_buf_,
            gate_raw_, rel_s_buf_, sink_buf_, dyn_wk, dyn_wv, lw.is_full,
            stream_);
      }

      // 2b. Fused Q/K/V/Rel post-ops + PagedAttention KV write (+ optional FP8 KV).
      if (!fp8_kv_) {
        launch_fused_qkv_rel_post_kvwrite_m1(
            q_buf_, lw.q_clip_scale, k_buf_, lw.k_sconv, dyn_wk, ck, k_pool_,
            v_buf_, lw.v_sconv, dyn_wv, cv, v_pool_, rel_s_buf_,
            lw.rel_clip_scale, pos_dev, slot_bt, lw.is_full, kQkL2Clip,
            kRelL2Clip, kLogScaleAlpha, kLogScaleFloor, stream_, kv_ring_mask,
            q_heads_, kv_heads_);
        // 2c. Flash-Decoding Split-KV PagedAttention GQA + fused sigmoid gate.
        launch_attention_splitkv_m1(
            q_buf_, k_pool_, v_pool_, slot_bt, rel_s_buf_, lw.rel_proj_t,
            sink_buf_, gate_raw_, attn_out_, pos_dev, !lw.is_full, kSwaWindow,
            kRelExtent, kv_ring_mask, attn_split_acc_, attn_split_ml_, stream_,
            q_heads_, kv_heads_);
      } else {
        launch_fused_qkv_rel_post_kvwrite_fp8_m1(
            q_buf_, lw.q_clip_scale, k_buf_, lw.k_sconv, dyn_wk, ck,
            k_pool_fp8_, k_scale_pool_, v_buf_, lw.v_sconv, dyn_wv, cv,
            v_pool_fp8_, v_scale_pool_, rel_s_buf_, lw.rel_clip_scale, pos_dev,
            slot_bt, lw.is_full, kQkL2Clip, kRelL2Clip, kLogScaleAlpha,
            kLogScaleFloor, stream_, kv_ring_mask, q_heads_, kv_heads_);
        launch_attention_fp8_splitkv_m1(
            q_buf_, k_pool_fp8_, k_scale_pool_, v_pool_fp8_, v_scale_pool_,
            slot_bt, rel_s_buf_, lw.rel_proj_t, sink_buf_, gate_raw_, attn_out_,
            pos_dev, !lw.is_full, kSwaWindow, kRelExtent, kv_ring_mask,
            attn_split_acc_, attn_split_ml_, stream_, q_heads_, kv_heads_);
      }

      // 2d+3+4. Zero-SMEM fused Wo + attn_sconv + residual (+ bs_buf copy).
      dev_bf16* bs_dst =
          is_boundary ? (bs_buf_ + static_cast<size_t>(K_bs) * bs_stride)
                      : nullptr;
      if (ftp_world_ > 1) {
        launch_wo_fp8_tp_partial_m1(attn_out_, lw.wo_fp8, lw.wo_scale,
                                    tp_partial_f32_, q_width_, stream_);
        tp::launch_p2p_allreduce_sconv_res_f32(
            *ftp_group_, ftp_rank_, tp_partial_f32_, /*in_is_topk8=*/false,
            lw.attn_sconv, ca, /*conv_snap=*/nullptr, h_cur_, residual_f32_,
            bs_dst, /*m=*/1, /*mode=*/0, /*lam_slot=*/(slot * 2 + 0) % 3,
            stream_);
      } else if (lw.wo_fp8 != nullptr) {
        launch_fused_wo_sconv_res_fp8_m1(attn_out_, lw.wo_fp8, lw.wo_scale,
                                         lw.attn_sconv, ca, h_cur_,
                                         residual_f32_, bs_dst, stream_);
      } else {
        launch_fused_wo_sconv_res_m1(attn_out_, lw.wo, lw.attn_sconv, ca,
                                     h_cur_, residual_f32_, bs_dst, stream_);
      }
      if (is_boundary) K_mlp = K_bs + 1;
    } else {
      const bool si6_m8 =
          (lw.wq_fp8 != nullptr) && (lw.wo_fp8 != nullptr) && (m >= 2) &&
          (m <= kMtpBlockSize) && (use_si6_chain_ || ftp_world_ > 1);
      const bool fused_fp8_m8 =
          !si6_m8 && (ftp_world_ == 1) && (lw.wq_fp8 != nullptr) && (m >= 2) &&
          (m <= kMtpBlockSize);
      const bool defer_kv_write =
          (kv_ring_mask > 0) &&
          (save_snaps || d_pos_scalar != nullptr ||
           (start_pos + m > kSwaWindow));
      bool kv_already_written = false;
      if (si6_m8) {
        dev_bf16* dyn_wk = dyn_w_buf_;
        dev_bf16* dyn_wv =
            dyn_w_buf_ + static_cast<size_t>(cap_m_) * dyn_width_;
        const int* pos_dev =
            (d_pos_scalar != nullptr) ? d_pos_scalar : d_pos_;
        const bool fuse_full_kv = (!defer_kv_write) && (!fp8_kv_) &&
                                  (kv_ring_mask == 0) && (slot_bt != nullptr) &&
                                  (d_pos_scalar != nullptr);
        dev_bf16* f2_kpool = fuse_full_kv ? k_pool_ : nullptr;
        dev_bf16* f2_vpool = fuse_full_kv ? v_pool_ : nullptr;
        const int32_t* f2_bt = fuse_full_kv ? slot_bt : nullptr;
        kv_already_written = fuse_full_kv;
        si6m8::launch_fused_qkv_gate_rel_sink_sconvproj_fp8_m8(
            q_ptr, k_ptr, v_ptr, lw.wq_fp8, lw.wq_scale, lw.wk_fp8,
            lw.wk_scale, lw.wv_fp8, lw.wv_scale, lw.wgate_fp8,
            lw.wgate_scale, lw.wrel_fp8, lw.wrel_scale, lw.wsink,
            lw.k_sconv_proj, lw.v_sconv_proj, q_buf_, k_buf_, v_buf_,
            gate_raw_, rel_s_buf_, sink_buf_, dyn_wk, dyn_wv, m, lw.is_full,
            q_heads_, dyn_width_, stream_, q_width_, kv_width_, rel_width_);
        auto run_f2 = [&]<int kM>() {
          si6m8::launch_fused_qkv_rel_post_sconv_m8<kM>(
              q_buf_, lw.q_clip_scale, k_buf_, lw.k_sconv, dyn_wk, ck, ck_snap,
              k_conv_, v_buf_, lw.v_sconv, dyn_wv, cv, cv_snap, v_conv_,
              rel_s_buf_, lw.rel_clip_scale, pos_dev,
              d_pos_scalar != nullptr, dyn_width_, lw.is_full, stream_,
              q_heads_, kv_heads_, f2_kpool, f2_vpool, f2_bt);
        };
        switch (m) {
          case 2: run_f2.operator()<2>(); break;
          case 3: run_f2.operator()<3>(); break;
          case 4: run_f2.operator()<4>(); break;
          case 5: run_f2.operator()<5>(); break;
          case 6: run_f2.operator()<6>(); break;
          case 7: run_f2.operator()<7>(); break;
          default: run_f2.operator()<8>(); break;
        }
      } else {
      if (fused_fp8_m8) {
        launch_fused_qkv_gate_rel_fp8_m8(
            q_ptr, k_ptr, v_ptr, lw.wq_fp8, lw.wq_scale, lw.wk_fp8,
            lw.wk_scale, lw.wv_fp8, lw.wv_scale, lw.wgate_fp8,
            lw.wgate_scale, lw.wrel_fp8, lw.wrel_scale, q_buf_, k_buf_, v_buf_,
            gate_raw_, rel_s_buf_, m, stream_);
      }

      // Q
      if (!fused_fp8_m8) {
        linear_dense(q_ptr, lw.wq, lw.wq_fp8, lw.wq_scale, q_buf_, m, kHidden,
                     q_width_);
      }
      launch_scaled_l2_clip(q_buf_, lw.q_clip_scale, q_buf_, m, q_heads_,
                            kHeadDim, kQkL2Clip, stream_);
      if (lw.is_full) {
        if (d_pos_scalar != nullptr) {
          launch_log_scale_devpos(q_buf_, q_buf_, d_pos_scalar, q_heads_,
                                  kHeadDim, kLogScaleAlpha, kLogScaleFloor,
                                  stream_, m);
        } else {
          launch_log_scale(q_buf_, q_buf_, d_pos_, m, q_heads_, kHeadDim,
                           kLogScaleAlpha, kLogScaleFloor, stream_);
        }
      }

      // K
      if (!fused_fp8_m8) {
        linear_dense(k_ptr, lw.wk, lw.wk_fp8, lw.wk_scale, k_buf_, m, kHidden,
                     kv_width_);
      }
      if (!lw.is_full) {
        launch_static_sconv4(k_buf_, lw.k_sconv, ck, k_conv_, m, kv_width_,
                             stream_, ck_snap);
      } else {
        launch_linear_bf16(cublas_, k_ptr, lw.k_sconv_proj, dyn_w_buf_, m,
                           kHidden, dyn_width_, stream_);
        launch_dynamic_sconv4(k_buf_, dyn_w_buf_, lw.k_sconv, ck, k_conv_, m,
                              kv_heads_, kHeadDim, stream_, ck_snap);
      }
      launch_l2_clip(k_conv_, k_conv_, m, kv_heads_, kHeadDim, kQkL2Clip,
                     stream_);

      // V
      if (!fused_fp8_m8) {
        linear_dense(v_ptr, lw.wv, lw.wv_fp8, lw.wv_scale, v_buf_, m, kHidden,
                     kv_width_);
      }
      if (!lw.is_full) {
        launch_static_sconv4(v_buf_, lw.v_sconv, cv, v_conv_, m, kv_width_,
                             stream_, cv_snap);
      } else {
        launch_linear_bf16(cublas_, v_ptr, lw.v_sconv_proj, dyn_w_buf_, m,
                           kHidden, dyn_width_, stream_);
        launch_dynamic_sconv4(v_buf_, dyn_w_buf_, lw.v_sconv, cv, v_conv_, m,
                              kv_heads_, kHeadDim, stream_, cv_snap);
      }
      launch_head_rmsnorm(v_conv_, v_conv_, m * kv_heads_, kHeadDim, stream_);
      }  // !si6_m8 (unfused Q/K/V projection + post-ops)

      auto do_kv_write = [&] {
        if (d_pos_scalar != nullptr) {
          const bool need_backup =
              save_snaps && (kv_ring_mask > 0) && (swa_ord >= 0);
          if (!fp8_kv_) {
            dev_bf16* kb =
                need_backup
                    ? (swa_k_backup_ + static_cast<size_t>(swa_ord) *
                                           kMtpBlockSize * kv_width_)
                    : nullptr;
            dev_bf16* vb =
                need_backup
                    ? (swa_v_backup_ + static_cast<size_t>(swa_ord) *
                                           kMtpBlockSize * kv_width_)
                    : nullptr;
            launch_kv_write_devpos(k_conv_, v_conv_, k_pool_, v_pool_,
                                   d_pos_scalar, slot_bt, kv_heads_, kHeadDim,
                                   stream_, m, kv_ring_mask, kb, vb);
          } else {
            uint8_t* kb =
                need_backup
                    ? (swa_k_backup_fp8_ + static_cast<size_t>(swa_ord) *
                                               kMtpBlockSize * kv_width_)
                    : nullptr;
            uint8_t* vb =
                need_backup
                    ? (swa_v_backup_fp8_ + static_cast<size_t>(swa_ord) *
                                               kMtpBlockSize * kv_width_)
                    : nullptr;
            float* ksb =
                need_backup
                    ? (swa_k_scale_backup_ + static_cast<size_t>(swa_ord) *
                                                 kMtpBlockSize * kv_heads_)
                    : nullptr;
            float* vsb =
                need_backup
                    ? (swa_v_scale_backup_ + static_cast<size_t>(swa_ord) *
                                                 kMtpBlockSize * kv_heads_)
                    : nullptr;
            launch_kv_write_devpos_fp8(
                k_conv_, v_conv_, k_pool_fp8_, k_scale_pool_, v_pool_fp8_,
                v_scale_pool_, d_pos_scalar, slot_bt, kv_heads_, kHeadDim,
                stream_, m, kv_ring_mask, kb, ksb, vb, vsb);
          }
        } else {
          if (!fp8_kv_) {
            launch_kv_write(k_conv_, v_conv_, k_pool_, v_pool_, slot_bt,
                            start_pos, m, kv_heads_, kHeadDim, stream_,
                            kv_ring_mask);
          } else {
            launch_kv_write_fp8(k_conv_, v_conv_, k_pool_fp8_, k_scale_pool_,
                                v_pool_fp8_, v_scale_pool_, slot_bt, start_pos,
                                m, kv_heads_, kHeadDim, stream_, kv_ring_mask);
          }
        }
      };

      if (!defer_kv_write && !kv_already_written) do_kv_write();

      if (!si6_m8) {
      if (!fused_fp8_m8) {
        linear_dense(q_ptr, lw.wrel, lw.wrel_fp8, lw.wrel_scale, rel_s_buf_, m,
                     kHidden, rel_width_);
      }
      launch_scaled_l2_clip(rel_s_buf_, lw.rel_clip_scale, rel_s_buf_, m,
                            q_heads_, kRelDim, kRelL2Clip, stream_);
      if (lw.is_full) {
        if (d_pos_scalar != nullptr) {
          launch_log_scale_devpos(rel_s_buf_, rel_s_buf_, d_pos_scalar, q_heads_,
                                  kRelDim, kLogScaleAlpha, kLogScaleFloor,
                                  stream_, m);
        } else {
          launch_log_scale(rel_s_buf_, rel_s_buf_, d_pos_, m, q_heads_, kRelDim,
                           kLogScaleAlpha, kLogScaleFloor, stream_);
        }
      }
      launch_linear_bf16(cublas_, q_ptr, lw.wsink, sink_buf_, m, kHidden,
                         q_heads_, stream_);

      if (!fused_fp8_m8) {
        linear_dense(q_ptr, lw.wgate, lw.wgate_fp8, lw.wgate_scale, gate_raw_,
                     m, kHidden, q_width_);
      }
      }  // !si6_m8 (Rel/Sink/Gate already in F1+F2)
      const dev_bf16* kn = defer_kv_write ? k_conv_ : nullptr;
      const dev_bf16* vn = defer_kv_write ? v_conv_ : nullptr;
      if (!fp8_kv_) {
        if (m >= 2 && m <= kMtpBlockSize) {
          launch_attention_splitkv_m8(
              q_buf_, k_pool_, v_pool_, slot_bt, rel_s_buf_, lw.rel_proj_t,
              sink_buf_, gate_raw_, attn_out_, m, start_pos, d_pos_scalar,
              !lw.is_full, kSwaWindow, kRelExtent, kv_ring_mask, kn, vn,
              attn_split_acc_, attn_split_ml_, stream_, q_heads_, kv_heads_);
        } else {
          launch_attention(q_buf_, k_pool_, v_pool_, slot_bt, rel_s_buf_,
                           lw.rel_proj_t, sink_buf_, attn_out_, m, start_pos,
                           d_pos_scalar, !lw.is_full, kSwaWindow, kRelExtent,
                           stream_, gate_raw_, kv_ring_mask, kn, vn, q_heads_,
                           kv_heads_, attn_split_acc_, attn_split_ml_);
        }
      } else {
        launch_attention_fp8(q_buf_, k_pool_fp8_, k_scale_pool_, v_pool_fp8_,
                             v_scale_pool_, slot_bt, rel_s_buf_, lw.rel_proj_t,
                             sink_buf_, attn_out_, m, start_pos, d_pos_scalar,
                             !lw.is_full, kSwaWindow, kRelExtent, stream_,
                             gate_raw_, kv_ring_mask, kn, vn, q_heads_,
                             kv_heads_);
      }
      if (defer_kv_write) do_kv_write();

      // Wave 133: Capture PR #1 `visual_shared` later-use attention scores on
      // the 8 full-attention slots while `q_buf_` & `gate_raw_` are live.
      if (lw.is_full && visual_tap_ != nullptr && visual_tap_->active &&
          visual_tap_->nprev > 0 && d_pos_scalar == nullptr) {
        const int full_idx = (slot - 5) / 6;
        if (full_idx >= 0 && full_idx < 8) {
          const int nq = std::min(m, visual_tap_->sample_queries);
          const int q_start = m - nq;
          const size_t n_scores =
              static_cast<size_t>(kv_heads_) * visual_tap_->nprev;
          ensure_visual_score_buf(n_scores);
          INK_CUDA_CHECK(cudaMemsetAsync(d_vis_scores_, 0,
                                         n_scores * sizeof(float), stream_));
          const dev_bf16* q_tail =
              q_buf_ + static_cast<size_t>(q_start) * q_width_;
          const dev_bf16* gate_tail =
              (visual_tap_->gate_pow > 0.0f)
                  ? (gate_raw_ + static_cast<size_t>(q_start) * q_width_)
                  : nullptr;
          if (!fp8_kv_) {
            launch_visual_shared_score(
                q_tail, gate_tail, k_pool_, slot_bt, q_heads_, kv_heads_,
                kHeadDim, nq, visual_tap_->prev_start, visual_tap_->nprev,
                visual_tap_->snorm_pow, visual_tap_->gate_pow, d_vis_scores_,
                stream_);
          } else {
            launch_visual_shared_score_fp8(
                q_tail, gate_tail, k_pool_fp8_, k_scale_pool_, slot_bt,
                q_heads_, kv_heads_, kHeadDim, nq, visual_tap_->prev_start,
                visual_tap_->nprev, visual_tap_->snorm_pow,
                visual_tap_->gate_pow, d_vis_scores_, stream_);
          }
          visual_tap_->slot_scores[full_idx].resize(n_scores);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              visual_tap_->slot_scores[full_idx].data(), d_vis_scores_,
              n_scores * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
      }

      if (ftp_world_ > 1) {
        dev_bf16* bs_dst =
            is_boundary ? (bs_buf_ + static_cast<size_t>(K_bs) * bs_stride)
                        : nullptr;
        if (m <= kMtpBlockSize) {
          if (m == 1) {
            launch_wo_fp8_tp_partial_m1(attn_out_, lw.wo_fp8, lw.wo_scale,
                                        tp_partial_f32_, q_width_, stream_);
          } else {
            si6m8::launch_wo_fp8_tp_partial_m8(
                attn_out_, lw.wo_fp8, lw.wo_scale, tp_partial_f32_, m, q_width_,
                stream_);
          }
          tp::launch_p2p_allreduce_sconv_res_f32(
              *ftp_group_, ftp_rank_, tp_partial_f32_, /*in_is_topk8=*/false,
              lw.attn_sconv, ca, ca_snap, h_cur_, residual_f32_, bs_dst, m,
              /*mode=*/0, /*lam_slot=*/(slot * 2 + 0) % 3, stream_);
          if (is_boundary) K_mlp = K_bs + 1;
        } else {
          launch_dequant_u8_rowwise_to_bf16(lw.wo_fp8, lw.wo_scale,
                                            fp8_dequant_scratch_, kHidden,
                                            q_width_, stream_);
          launch_linear_bf16_f32out(cublas_, attn_out_, fp8_dequant_scratch_,
                                    tp_partial_f32_, m, q_width_, kHidden,
                                    stream_);
          tp::launch_p2p_allreduce_f32_to_bf16_any(
              *ftp_group_, ftp_rank_, tp_partial_f32_, o_buf_, m * kHidden,
              stream_);
          launch_static_sconv4(o_buf_, lw.attn_sconv, ca, sconv_out_, m,
                               kHidden, stream_, ca_snap);
          if (is_boundary) {
            launch_bf16_to_f32(sconv_out_, residual_f32_, m * kHidden, stream_);
            INK_CUDA_CHECK(cudaMemcpyAsync(
                bs_dst, h_cur_,
                static_cast<size_t>(m) * kHidden * sizeof(dev_bf16),
                cudaMemcpyDeviceToDevice, stream_));
            K_mlp = K_bs + 1;
          } else {
            launch_add_bf16_to_f32(h_cur_, sconv_out_, residual_f32_,
                                   m * kHidden, stream_);
          }
        }
      } else if (si6_m8) {
        // F3: Wo W8A16 + attn sconv(+snap) + FP32 residual + boundary copy.
        dev_bf16* bs_dst =
            is_boundary ? (bs_buf_ + static_cast<size_t>(K_bs) * bs_stride)
                        : nullptr;
        si6m8::launch_fused_wo_sconv_res_fp8_m8(
            attn_out_, lw.wo_fp8, lw.wo_scale, lw.attn_sconv, ca, ca_snap,
            h_cur_, residual_f32_, sconv_out_, bs_dst,
            /*wo_out=*/nullptr, m, stream_);
        if (is_boundary) K_mlp = K_bs + 1;
      } else {
        linear_dense(attn_out_, lw.wo, lw.wo_fp8, lw.wo_scale, o_buf_, m,
                     kQWidth, kHidden);

        // 3. Post-attention short conv.
        launch_static_sconv4(o_buf_, lw.attn_sconv, ca, sconv_out_, m, kHidden,
                             stream_, ca_snap);

        // 4. Residual & block boundary update.
        if (is_boundary) {
          launch_bf16_to_f32(sconv_out_, residual_f32_, m * kHidden, stream_);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              bs_buf_ + static_cast<size_t>(K_bs) * bs_stride, h_cur_,
              static_cast<size_t>(m) * kHidden * sizeof(dev_bf16),
              cudaMemcpyDeviceToDevice, stream_));
          K_mlp = K_bs + 1;
        } else {
          launch_add_bf16_to_f32(h_cur_, sconv_out_, residual_f32_, m * kHidden,
                                 stream_);
        }
      }
    }

    // 5. MLP input (AR_1 + optional MessageGate + RMSNorm).
    if (msg4 == nullptr && m <= kMtpBlockSize) {
      launch_attn_res_rmsnorm_m1(bs_buf_, bs_stride, K_mlp, residual_f32_,
                                 /*partial_is_bf16=*/false,
                                 gw_.mlp_queries[layer_idx], lw.mlp_norm,
                                 nullptr, nullptr, mlp_in_, nullptr, nullptr,
                                 /*R=*/1, stream_, m);
    } else if (msg4 != nullptr && m == 1) {
      // Fused AR_1 + msg_gate_norm_cat + zero-cuBLAS batched ctrl_down/apply/rmsnorm.
      const float* m3 = msg4 + static_cast<size_t>(3) * kHidden;
      launch_attn_res_msg_norm_cat_m1(bs_buf_, bs_stride, K_mlp, residual_f32_,
                                      gw_.mlp_queries[layer_idx], m3, ar_out_,
                                      cat_buf_, stream_);
      launch_batched_msg_gate_rmsnorm_m8(
          ar_out_, nullptr, nullptr, m3, nullptr, nullptr, lw.ctrl[3].down,
          lw.ctrl[3].forget, lw.ctrl[3].gain, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, lw.mlp_norm, nullptr, nullptr, mlp_in_,
          nullptr, nullptr, cat_buf_, g_rank_buf_, gate_out_, /*m=*/1, /*C=*/1,
          /*skip_norm_cat=*/true, stream_);
    } else if (msg4 != nullptr && m <= kMtpBlockSize) {
      const float* m3 = msg4 + static_cast<size_t>(3) * m * kHidden;
      launch_attn_res_msg_norm_cat_m8(
          bs_buf_, bs_stride, K_mlp, residual_f32_, /*partial_is_bf16=*/false,
          gw_.mlp_queries[layer_idx], m3, nullptr, nullptr, ar_out_, cat_buf_,
          g_rank_f32_, /*R=*/1, /*C=*/1, m, stream_);
      launch_batched_msg_gate_rmsnorm_m8(
          ar_out_, nullptr, nullptr, m3, nullptr, nullptr, lw.ctrl[3].down,
          lw.ctrl[3].forget, lw.ctrl[3].gain, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, lw.mlp_norm, nullptr, nullptr, mlp_in_,
          nullptr, nullptr, cat_buf_, g_rank_buf_, gate_out_, m, /*C=*/1,
          /*skip_norm_cat=*/true, stream_, g_rank_f32_);
    } else {
      launch_attn_res(bs_buf_, bs_stride, K_mlp, residual_f32_,
                      /*partial_is_bf16=*/false, gw_.mlp_queries[layer_idx],
                      ar_out_, /*R=*/1, m, kHidden, stream_);
      const float* mlp_pre = ar_out_;
      if (msg4 != nullptr) {
        apply_message_gate(ar_out_, msg4 + static_cast<size_t>(3) * m * kHidden,
                           lw.ctrl[3], gate_out_, m);
        mlp_pre = gate_out_;
      }
      launch_rmsnorm_f32_to_bf16(mlp_pre, lw.mlp_norm, mlp_in_, m, kHidden,
                                 stream_);
    }

    // 6. Sparse MoE + 7. Post-MLP conv + residual -> h_cur_.
    if (ftp_world_ > 1) {
      if (m == 1) {
        const int k_count = kTopK / ftp_world_;
        const int k_base = ftp_rank_ * k_count;
        if (lw.experts.nvfp4) {
          launch_moe_turbo_nvfp4_tp_m1(
              mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
              lw.experts.w13_scale, lw.experts.w13_amax, lw.experts.w13_denom,
              lw.experts.w2, lw.experts.w2_scale, lw.experts.w2_amax,
              lw.experts.w2_denom, router_logits_, topk_idx_, topk_w_,
              moe_inter_, tp_partial_f32_, kRouteScale, k_base, k_count,
              stream_);
        } else {
          launch_moe_turbo_mxfp8_tp_m1(
              mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
              lw.experts.w13_scale, lw.experts.w2, lw.experts.w2_scale,
              router_logits_, topk_idx_, topk_w_, moe_inter_, tp_partial_f32_,
              kRouteScale, k_base, k_count, stream_);
        }
        tp::launch_p2p_allreduce_sconv_res_f32(
            *ftp_group_, ftp_rank_, tp_partial_f32_, /*in_is_topk8=*/false,
            lw.mlp_sconv, cm, cm_snap, h_cur_, residual_f32_, nullptr, /*m=*/1,
            /*mode=*/1, /*lam_slot=*/(slot * 2 + 1) % 3, stream_);
      } else {
        const bool use_tc_m8 =
            m <= kMtpBlockSize && lw.experts.w13_tc != nullptr;
        if (m <= kMtpBlockSize) {
          launch_router_gemm_m8(
              mlp_in_, lw.router_w, router_logits_, m, stream_,
              use_tc_m8 ? moe_x_slabs_ : nullptr,
              use_tc_m8 ? moe_x_inv_ : nullptr);
        } else {
          launch_linear_bf16_f32out(cublas_, mlp_in_, lw.router_w,
                                    router_logits_, m, kHidden, kExperts,
                                    stream_);
        }
        launch_router_topk_from_logits(router_logits_, lw.router_bias,
                                       topk_idx_, topk_w_, m, kExperts, kTopK,
                                       kRouteScale, stream_);
        if (use_tc_m8 && lw.experts.nvfp4) {
          moetc::launch_moe_nvfp4_tc_m8_pdl(
              mlp_in_, topk_idx_, topk_w_, lw.experts.w13_tc, lw.experts.s13_tc,
              lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2_tc,
              lw.experts.s2_tc, lw.experts.w2_amax, lw.experts.w2_denom,
              moe_x_slabs_, moe_x_inv_, moe_inter_, moe_partial_, m, ftp_world_,
              stream_, /*skip_stage=*/true);
        } else if (use_tc_m8 && !lw.experts.nvfp4) {
          moetc::launch_moe_mxfp8_tc_m8_pdl(
              mlp_in_, topk_idx_, topk_w_, lw.experts.w13_tc, lw.experts.s13_tc,
              lw.experts.w2_tc, lw.experts.s2_tc, moe_x_slabs_, moe_x_inv_,
              moe_inter_, moe_partial_, m, ftp_world_, stream_,
              /*skip_stage=*/true);
        } else if (use_moe_tc_prefill_grouped_ && m > kMtpBlockSize &&
                   lw.experts.w13_tc != nullptr) {
          const int max_uniq = launch_moe_grouping(
              topk_idx_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
              moe_g_pairs_, moe_g_num_uniq_, m, stream_);
          if (lw.experts.nvfp4) {
            moetc::launch_moe_nvfp4_tc_prefill_grouped(
                mlp_in_, topk_w_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
                moe_g_pairs_, moe_g_num_uniq_, max_uniq, lw.experts.w13_tc,
                lw.experts.s13_tc, lw.experts.w13_amax, lw.experts.w13_denom,
                lw.experts.w2_tc, lw.experts.s2_tc, lw.experts.w2_amax,
                lw.experts.w2_denom, moe_pf_x_fp16_, moe_pf_x_inv_, moe_inter_,
                moe_pf_inter_fp16_, moe_pf_inter_inv_, moe_partial_, m,
                ftp_world_, stream_);
          } else {
            moetc::launch_moe_mxfp8_tc_prefill_grouped(
                mlp_in_, topk_w_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
                moe_g_pairs_, moe_g_num_uniq_, max_uniq, lw.experts.w13_tc,
                lw.experts.s13_tc, lw.experts.w2_tc, lw.experts.s2_tc,
                moe_pf_x_fp16_, moe_pf_x_inv_, moe_inter_, moe_pf_inter_fp16_,
                moe_pf_inter_inv_, moe_partial_, m, ftp_world_, stream_);
          }
        } else if (lw.experts.nvfp4) {
          launch_moe_grouped_nvfp4_tp(
              mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
              lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2,
              lw.experts.w2_scale, lw.experts.w2_amax, lw.experts.w2_denom,
              moe_g_expert_id_, moe_g_cnt_, moe_g_off_, moe_g_pairs_,
              moe_g_num_uniq_, moe_inter_, moe_partial_, m, ftp_rank_,
              ftp_world_, stream_);
        } else {
          launch_moe_grouped_mxfp8_tp(
              mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
              lw.experts.w2, lw.experts.w2_scale, moe_g_expert_id_, moe_g_cnt_,
              moe_g_off_, moe_g_pairs_, moe_g_num_uniq_, moe_inter_,
              moe_partial_, m, ftp_rank_, ftp_world_, stream_);
        }
        if (m <= kMtpBlockSize) {
          tp::launch_p2p_allreduce_sconv_res_f32(
              *ftp_group_, ftp_rank_, moe_partial_, /*in_is_topk8=*/true,
              lw.mlp_sconv, cm, cm_snap, h_cur_, residual_f32_, nullptr, m,
              /*mode=*/1, /*lam_slot=*/(slot * 2 + 1) % 3, stream_);
        } else {
          launch_moe_reduce_topk_f32(moe_partial_, tp_partial_f32_, m, stream_);
          tp::launch_p2p_allreduce_f32_to_bf16_any(
              *ftp_group_, ftp_rank_, tp_partial_f32_, moe_out_, m * kHidden,
              stream_);
          launch_static_sconv4(moe_out_, lw.mlp_sconv, cm, sconv_out_, m,
                               kHidden, stream_, cm_snap);
          launch_add_f32_bf16_to_bf16(residual_f32_, sconv_out_, h_cur_,
                                      m * kHidden, stream_);
        }
      }
    } else if (m == 1 && !save_snaps) {
      if (lw.experts.nvfp4) {
        launch_moe_turbo_nvfp4_m1(
            mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
            lw.experts.w13_scale, lw.experts.w13_amax, lw.experts.w13_denom,
            lw.experts.w2, lw.experts.w2_scale, lw.experts.w2_amax,
            lw.experts.w2_denom, lw.mlp_sconv, cm, residual_f32_,
            router_logits_, topk_idx_, topk_w_, moe_inter_, h_cur_, kRouteScale,
            stream_);
      } else {
        launch_moe_turbo_mxfp8_m1(
            mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
            lw.experts.w13_scale, lw.experts.w2, lw.experts.w2_scale,
            lw.mlp_sconv, cm, residual_f32_, router_logits_, topk_idx_, topk_w_,
            moe_inter_, h_cur_, kRouteScale, stream_);
      }
    } else if (m >= 2 && (m <= kMtpBlockSize || moe_grouped_prefill_)) {
      // Device-grouped expert GEMM: MTP verify / small prefill (m<=8) and
      // the m>8 prefill fast path. Compact pair lists reuse each expert's
      // weights across its tokens. UMM_INKLING2_GROUPED_TEXT=0 forces text
      // prefill through the exact reference token kernels below.
      if (m <= kMtpBlockSize) {
        launch_router_gemm_m8(mlp_in_, lw.router_w, router_logits_, m, stream_);
      } else {
        launch_linear_bf16_f32out(cublas_, mlp_in_, lw.router_w, router_logits_,
                                  m, kHidden, kExperts, stream_);
      }
      launch_router_topk_from_logits(router_logits_, lw.router_bias, topk_idx_,
                                     topk_w_, m, kExperts, kTopK, kRouteScale,
                                     stream_);
      // m<=8 (MTP verify) keeps the single fused reduce+conv+residual kernel
      // with its exact arithmetic. Large prefill uses the grouped GEMMs plus
      // the token-parallel reduce and sconv tail: the fused kernel is one
      // thread per channel looping over all m tokens (only 2304 threads),
      // which is latency-bound at m~500.
      const bool fused_tail = (m <= kMtpBlockSize);
      // Per-expert cuBLAS calls only win once counts are dense (A/B sweep on
      // H20: m=102 -> 0.93x, m=141 -> 1.09x, m=188 -> 1.23x, m=540 -> 1.74x).
      const bool use_tc_prefill_grouped =
          use_moe_tc_prefill_grouped_ && m > kMtpBlockSize &&
          lw.experts.w13_tc != nullptr;
      const bool use_tc_prefill =
          !use_tc_prefill_grouped && moe_tc_prefill_ && !tp_enabled_ &&
          m >= 160 && lw.experts.nvfp4 && lw.experts.w13_bf16_ps != nullptr;
      if (use_tc_prefill_grouped) {
        const int max_uniq = launch_moe_grouping(
            topk_idx_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_, moe_g_pairs_,
            moe_g_num_uniq_, m, stream_);
        if (lw.experts.nvfp4) {
          moetc::launch_moe_nvfp4_tc_prefill_grouped(
              mlp_in_, topk_w_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
              moe_g_pairs_, moe_g_num_uniq_, max_uniq, lw.experts.w13_tc,
              lw.experts.s13_tc, lw.experts.w13_amax, lw.experts.w13_denom,
              lw.experts.w2_tc, lw.experts.s2_tc, lw.experts.w2_amax,
              lw.experts.w2_denom, moe_pf_x_fp16_, moe_pf_x_inv_, moe_inter_,
              moe_pf_inter_fp16_, moe_pf_inter_inv_, moe_partial_, m,
              /*tp_world=*/1, stream_);
        } else {
          moetc::launch_moe_mxfp8_tc_prefill_grouped(
              mlp_in_, topk_w_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
              moe_g_pairs_, moe_g_num_uniq_, max_uniq, lw.experts.w13_tc,
              lw.experts.s13_tc, lw.experts.w2_tc, lw.experts.s2_tc,
              moe_pf_x_fp16_, moe_pf_x_inv_, moe_inter_, moe_pf_inter_fp16_,
              moe_pf_inter_inv_, moe_partial_, m, /*tp_world=*/1, stream_);
        }
      } else if (lw.experts.nvfp4 && use_tc_prefill) {
        launch_moe_grouped_bf16tc_nvfp4(
            cublas_, mlp_in_, topk_idx_, topk_w_, lw.experts.w13_bf16_ps,
            lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2_bf16_ps,
            lw.experts.w2_amax, lw.experts.w2_denom, moe_g_expert_id_,
            moe_g_cnt_, moe_g_off_, moe_g_pairs_, moe_g_num_uniq_, tc_gather_,
            tc_y_, tc_inter_, tc_z_, moe_partial_, m, m * kTopK, stream_);
      } else if (lw.experts.nvfp4 && m <= kMtpBlockSize &&
                 lw.experts.w13_tc != nullptr) {
        moetc::launch_moe_nvfp4_tc_m8_pdl(
            mlp_in_, topk_idx_, topk_w_, lw.experts.w13_tc, lw.experts.s13_tc,
            lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2_tc,
            lw.experts.s2_tc, lw.experts.w2_amax, lw.experts.w2_denom,
            moe_x_slabs_, moe_x_inv_, moe_inter_, moe_partial_, m,
            /*tp_world=*/1, stream_);
        launch_moe_reduce_sconv_res(moe_partial_, lw.mlp_sconv, cm, cm_snap,
                                    residual_f32_, h_cur_, m, stream_);
      } else if (lw.experts.nvfp4) {
        launch_moe_grouped_nvfp4_sconv_res(
            mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
            lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2,
            lw.experts.w2_scale, lw.experts.w2_amax, lw.experts.w2_denom,
            lw.mlp_sconv, cm, cm_snap, residual_f32_, moe_g_expert_id_,
            moe_g_cnt_, moe_g_off_, moe_g_pairs_, moe_g_num_uniq_, moe_inter_,
            moe_partial_, h_cur_, m, stream_, fused_tail);
      } else {
        launch_moe_grouped_mxfp8_sconv_res(
            mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
            lw.experts.w2, lw.experts.w2_scale, lw.mlp_sconv, cm, cm_snap,
            residual_f32_, moe_g_expert_id_, moe_g_cnt_, moe_g_off_,
            moe_g_pairs_, moe_g_num_uniq_, moe_inter_, moe_partial_, h_cur_, m,
            stream_, fused_tail);
      }
      if (!fused_tail) {
        launch_moe_reduce_topk(moe_partial_, moe_out_, m, stream_);
        launch_static_sconv4(moe_out_, lw.mlp_sconv, cm, sconv_out_, m,
                             kHidden, stream_, cm_snap);
        launch_add_f32_bf16_to_bf16(residual_f32_, sconv_out_, h_cur_,
                                    m * kHidden, stream_);
      }
    } else {
      launch_linear_bf16_f32out(cublas_, mlp_in_, lw.router_w, router_logits_,
                                m, kHidden, kExperts, stream_);
      launch_router_topk_from_logits(router_logits_, lw.router_bias, topk_idx_,
                                     topk_w_, m, kExperts, kTopK, kRouteScale,
                                     stream_);
      if (lw.experts.nvfp4) {
        launch_moe_w13_swiglu_nvfp4(mlp_in_, topk_idx_, lw.experts.w13,
                                    lw.experts.w13_scale, lw.experts.w13_amax,
                                    lw.experts.w13_denom, moe_inter_, m,
                                    stream_);
        launch_moe_w2_nvfp4(moe_inter_, topk_idx_, topk_w_, lw.experts.w2,
                            lw.experts.w2_scale, lw.experts.w2_amax,
                            lw.experts.w2_denom, moe_partial_, moe_out_, m,
                            stream_);
      } else {
        launch_moe_w13_swiglu_mxfp8(mlp_in_, topk_idx_, lw.experts.w13,
                                    lw.experts.w13_scale, moe_inter_, m,
                                    stream_);
        launch_moe_w2_mxfp8(moe_inter_, topk_idx_, topk_w_, lw.experts.w2,
                            lw.experts.w2_scale, moe_partial_, moe_out_, m,
                            stream_);
      }
      launch_static_sconv4(moe_out_, lw.mlp_sconv, cm, sconv_out_, m, kHidden,
                           stream_, cm_snap);
      launch_add_f32_bf16_to_bf16(residual_f32_, sconv_out_, h_cur_,
                                  m * kHidden, stream_);
    }
  }

  void capture_tap(int tap_slot, int m) {
    INK_CUDA_CHECK(cudaMemcpy2DAsync(
        mtp_taps_ + static_cast<size_t>(tap_slot) * kHidden,
        4 * kHidden * sizeof(dev_bf16), h_cur_, kHidden * sizeof(dev_bf16),
        kHidden * sizeof(dev_bf16), m, cudaMemcpyDeviceToDevice, stream_));
  }

  // Full 48-visit forward body. 100% CUDA-Graph safe when d_pos_scalar != nullptr!
  void forward_body(int m, int start_pos, const int* d_pos_scalar,
                    bool keep_all_logits, bool capture_taps, bool save_snaps,
                    bool write_logits = true,
                    const dev_bf16* vision_embeds = nullptr,
                    const int* vision_positions = nullptr,
                    int num_vision_tokens = 0,
                    const AbortCallback* abort_cb = nullptr) {
    auto check_prefill_abort = [&](const char* stage) {
      if (d_pos_scalar == nullptr && abort_cb != nullptr && *abort_cb &&
          (*abort_cb)()) {
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        throw GenerationAborted(std::string("aborted mid-prefill ") + stage);
      }
    };
    const int bs_stride = cap_m_ * kHidden;
    const size_t h_bytes = static_cast<size_t>(m) * kHidden * sizeof(dev_bf16);

    launch_embed_norm(d_ids_, gw_.embed, gw_.embed_norm, h_cur_, m, kHidden,
                      stream_);
    if (vision_embeds != nullptr && vision_positions != nullptr &&
        num_vision_tokens > 0) {
      launch_scatter_embeddings_bf16(vision_embeds, vision_positions, h_cur_,
                                     num_vision_tokens, kHidden, stream_);
    }

    int K_bs = 0;

    // 1. Prelude: layers 0..5.
    for (int i = 0; i < kLoopStart; ++i) {
      if (capture_taps && i == 5) capture_tap(0, m);
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;
    }
    check_prefill_abort("prelude");

    INK_CUDA_CHECK(
        cudaMemcpyAsync(h_pre_, h_cur_, h_bytes, cudaMemcpyDeviceToDevice, stream_));

    // 2. Core Pass 0: layers 6..17.
    for (int i = kLoopStart; i < kLoopEnd; ++i) {
      if (i == kLoopStart + 6) check_prefill_abort("pass0_mid");
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;
    }
    check_prefill_abort("pass0");

    // 3. Core Passes 1 & 2.
    const int num_loop = kLoopEnd - kLoopStart;
    for (int p = 1; p < kPasses; ++p) {
      INK_CUDA_CHECK(cudaMemcpyAsync(prev_bs_buf_,
                                     bs_buf_ + static_cast<size_t>(2) * bs_stride,
                                     h_bytes, cudaMemcpyDeviceToDevice, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(h_prev_, h_cur_, h_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(h_cur_, h_pre_, h_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      K_bs = 1;

      const int cache_offset = kLayers + (p - 1) * num_loop - kLoopStart;
      for (int l = 0; l < num_loop; ++l) {
        if (l == 6) check_prefill_abort("pass_mid");
        const int i = kLoopStart + l;
        const int visit = kLoopStart + p * num_loop + l;
        if (capture_taps && visit == 23) capture_tap(1, m);
        if (capture_taps && visit == 41) capture_tap(2, m);
        if (m == 1) {
          const int r_attn = lw_[i].is_full ? 3 : 1;
          launch_fused_msg4_and_attn_res_m1(
              prev_bs_buf_, h_prev_,
              gw_.message_queries + static_cast<size_t>(l) * 4 * kHidden,
              msg4_buf_, bs_buf_, bs_stride, K_bs, h_cur_,
              gw_.attn_queries[i - 1], ar_out_, r_attn, stream_);
          run_layer(i, i + cache_offset, m, start_pos, d_pos_scalar, K_bs,
                    msg4_buf_, save_snaps, /*ar_precomputed=*/true);
        } else {
          launch_attn_res(prev_bs_buf_, bs_stride, /*K=*/1, h_prev_,
                          /*partial_is_bf16=*/true,
                          gw_.message_queries + static_cast<size_t>(l) * 4 * kHidden,
                          msg4_buf_, /*R=*/4, m, kHidden, stream_);
          run_layer(i, i + cache_offset, m, start_pos, d_pos_scalar, K_bs,
                    msg4_buf_, save_snaps, /*ar_precomputed=*/false);
        }
        if (i % kBlockBoundary == 0) ++K_bs;
      }
      check_prefill_abort("pass_end");
    }

    // 4. Coda: layers 18..23.
    for (int i = kLoopEnd; i < kLayers; ++i) {
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;
    }
    check_prefill_abort("coda");

    // 5. Final AR + final_norm.
    if (m <= kMtpBlockSize) {
      launch_attn_res_rmsnorm_m1(bs_buf_, bs_stride, /*K=*/4, h_cur_,
                                 /*partial_is_bf16=*/true, gw_.output_query,
                                 gw_.final_norm, nullptr, nullptr, h_cur_,
                                 nullptr, nullptr, /*R=*/1, stream_, m);
    } else {
      launch_attn_res(bs_buf_, bs_stride, /*K=*/4, h_cur_,
                      /*partial_is_bf16=*/true, gw_.output_query, ar_out_,
                      /*R=*/1, m, kHidden, stream_);
      launch_rmsnorm_f32_to_bf16(ar_out_, gw_.final_norm, h_cur_, m, kHidden,
                                 stream_);
    }
    if (capture_taps) capture_tap(3, m);

    // 6. Unembed + softcap(30.0) + argmax.
    const int keep_m = keep_all_logits ? m : 1;
    const dev_bf16* h_unembed =
        keep_all_logits ? h_cur_
                        : (h_cur_ + static_cast<size_t>(m - 1) * kHidden);
    float* out_logits = write_logits ? logits_f32_ : nullptr;
    if (ftp_world_ > 1) {
      int nblocks = 0;
      if (keep_m == 1) {
        nblocks = launch_unembed_softcap_fp8_m1_stage1(
            h_unembed, gw_.unembed_fp8, gw_.unembed_scale, out_logits,
            argmax_part_val_, argmax_part_idx_, kHidden, vocab_S_,
            kLogitSoftcap, num_sms_, stream_);
      } else {
        nblocks = launch_unembed_softcap_fp8_batched_stage1(
            h_unembed, gw_.unembed_fp8, gw_.unembed_scale, out_logits,
            argmax_part_val_, argmax_part_idx_, keep_m, kHidden, vocab_S_,
            kLogitSoftcap, stream_);
      }
      tp::launch_p2p_argmax_exchange(*ftp_group_, ftp_rank_, argmax_part_val_,
                                     argmax_part_idx_, nblocks, vocab_v0_,
                                     keep_m, d_argmax_, stream_);
    } else if (keep_m == 1) {
      if (gw_.unembed_fp8 != nullptr) {
        launch_unembed_softcap_argmax_fp8_m1(
            h_unembed, gw_.unembed_fp8, gw_.unembed_scale, out_logits,
            argmax_part_val_, argmax_part_idx_, d_argmax_, kHidden, kVocabOut,
            kLogitSoftcap, num_sms_, stream_);
      } else {
        launch_unembed_softcap_argmax_m1(
            h_unembed, gw_.unembed, out_logits, argmax_part_val_,
            argmax_part_idx_, d_argmax_, kHidden, kVocabOut, kLogitSoftcap,
            num_sms_, stream_);
      }
    } else {
      if (gw_.unembed_fp8 != nullptr) {
        launch_unembed_softcap_argmax_fp8_batched(
            h_unembed, gw_.unembed_fp8, gw_.unembed_scale, out_logits,
            argmax_part_val_, argmax_part_idx_, d_argmax_, keep_m, kHidden,
            kVocabOut, kLogitSoftcap, stream_);
      } else {
        launch_linear_bf16_f32out(cublas_, h_unembed, gw_.unembed, logits_f32_,
                                  keep_m, kHidden, kVocabOut, stream_);
        launch_softcap_f32(logits_f32_, keep_m * kVocabOut, kLogitSoftcap,
                           stream_);
        launch_argmax_f32_batched(logits_f32_, argmax_part_val_,
                                  argmax_part_idx_, d_argmax_, keep_m,
                                  kVocabOut, stream_);
      }
    }
  }

  // ---- Single-Stream Decode (O(1) CudaGraphGuard) -------------------------

  void ensure_decode_m1_graph() {
    if (!use_cuda_graph_) return;
    const uint64_t gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t ep = active_layout_epoch_.load(std::memory_order_acquire);
    if (decode_graph_guard_.is_valid(gen, ep)) return;
    if (decode_graph_exec_) {
      INK_CUDA_CHECK(cudaGraphExecDestroy(decode_graph_exec_));
      decode_graph_exec_ = nullptr;
      ++graph_guard_stats_.guard_invalidations;
    }
    if (decode_graph_) {
      INK_CUDA_CHECK(cudaGraphDestroy(decode_graph_));
      decode_graph_ = nullptr;
    }
    INK_CUDA_CHECK(
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    // MTP-enabled engines keep the tap copies in the m=1 graph so the
    // adaptive gate can coherently inject MTP context after calibration /
    // fallback steps at negligible node cost. Pure m=1 engines omit them.
    forward_body(/*m=*/1, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                 /*keep_all_logits=*/true, /*capture_taps=*/enable_mtp_,
                 /*save_snaps=*/false, /*write_logits=*/false);
    INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &decode_graph_));
    INK_CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_,
                                        nullptr, nullptr, 0));
    decode_graph_guard_.mark_captured(gen, ep);
    ++graph_guard_stats_.captures;
  }

  void launch_decode_m1_async(int tok_id, bool record_done) {
    if (cur_pos_ >= max_seq_) {
      throw std::runtime_error("max_seq exceeded during decode");
    }
    *h_pinned_id_ = tok_id;
    *h_pinned_pos_ = cur_pos_;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pinned_pos_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    if (use_cuda_graph_) {
      const uint64_t cap_before = graph_guard_stats_.captures;
      ensure_decode_m1_graph();
      if (graph_guard_stats_.captures == cap_before) {
        ++graph_guard_stats_.replays;
      }
      INK_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_));
    } else {
      forward_body(/*m=*/1, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                   /*keep_all_logits=*/true, /*capture_taps=*/enable_mtp_,
                   /*save_snaps=*/false, /*write_logits=*/false);
    }
    if (record_done) {
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaEventRecord(step_done_ev_, stream_));
    }
    ++cur_pos_;
  }

  void ensure_mtp_round_graph() {
    if (!use_cuda_graph_) return;
    const uint64_t gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t ep = active_layout_epoch_.load(std::memory_order_acquire);
    if (mtp_graph_guard_.is_valid(gen, ep)) return;
    if (mtp_round_graph_exec_) {
      INK_CUDA_CHECK(cudaGraphExecDestroy(mtp_round_graph_exec_));
      mtp_round_graph_exec_ = nullptr;
      ++graph_guard_stats_.guard_invalidations;
    }
    if (mtp_round_graph_) {
      INK_CUDA_CHECK(cudaGraphDestroy(mtp_round_graph_));
      mtp_round_graph_ = nullptr;
    }
    if (mtp_verify_only_graph_exec_) {
      INK_CUDA_CHECK(cudaGraphExecDestroy(mtp_verify_only_graph_exec_));
      mtp_verify_only_graph_exec_ = nullptr;
    }
    if (mtp_verify_only_graph_) {
      INK_CUDA_CHECK(cudaGraphDestroy(mtp_verify_only_graph_));
      mtp_verify_only_graph_ = nullptr;
    }
    INK_CUDA_CHECK(
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    mtp_propose_dev();
    mtp_verify_tail_dev();
    INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &mtp_round_graph_));
    INK_CUDA_CHECK(cudaGraphInstantiate(&mtp_round_graph_exec_,
                                        mtp_round_graph_, nullptr, nullptr, 0));
    if (suffix_draft_enabled_) {
      INK_CUDA_CHECK(
          cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      mtp_verify_tail_dev();
      INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &mtp_verify_only_graph_));
      INK_CUDA_CHECK(cudaGraphInstantiate(&mtp_verify_only_graph_exec_,
                                          mtp_verify_only_graph_, nullptr,
                                          nullptr, 0));
    }
    mtp_graph_guard_.mark_captured(gen, ep);
    ++graph_guard_stats_.captures;
  }

  void launch_mtp_round_async(int anchor, int anchor_pos, bool record_done) {
    *h_pinned_id_ = anchor;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    *h_pinned_pos_ = anchor_pos;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_anchor_pos_, h_pinned_pos_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    if (use_cuda_graph_) {
      const uint64_t cap_before = graph_guard_stats_.captures;
      ensure_mtp_round_graph();
      if (graph_guard_stats_.captures == cap_before) {
        ++graph_guard_stats_.replays;
      }
      INK_CUDA_CHECK(cudaGraphLaunch(mtp_round_graph_exec_, stream_));
    } else {
      mtp_propose_dev();
      mtp_verify_tail_dev();
    }
    if (record_done) {
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_mtp_out_, d_out_tokens_,
                                     kMtpBlockSize * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_mtp_out_ + kMtpBlockSize,
                                     d_commit_len_, sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaEventRecord(step_done_ev_, stream_));
    }
  }

  // Wave 135 Big Move #4: Lossless Hybrid Suffix/N-gram verify-only round.
  // Bypasses the 3-layer MTP draft + Markov chain completely (-0.65 ms/round)
  // while keeping MTP KV cache & target verify 100% lossless and synchronized!
  void launch_mtp_suffix_round_async(const int* draft_ids, int width,
                                     int anchor_pos, bool record_done) {
    std::memcpy(h_pinned_id_, draft_ids, static_cast<size_t>(width) * sizeof(int));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_,
                                   static_cast<size_t>(width) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    *h_pinned_pos_ = anchor_pos;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_anchor_pos_, h_pinned_pos_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    if (use_cuda_graph_ && mtp_verify_only_graph_exec_ != nullptr) {
      ++graph_guard_stats_.replays;
      INK_CUDA_CHECK(cudaGraphLaunch(mtp_verify_only_graph_exec_, stream_));
    } else {
      mtp_verify_tail_dev();
    }
    if (record_done) {
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_mtp_out_, d_out_tokens_,
                                     kMtpBlockSize * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_mtp_out_ + kMtpBlockSize,
                                     d_commit_len_, sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaEventRecord(step_done_ev_, stream_));
    }
  }

  int step_decode_m1(int tok_id) {
    launch_decode_m1_async(tok_id, /*record_done=*/true);
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return *h_pinned_argmax_;
  }

  // ---- MTP Helpers --------------------------------------------------------

  void mtp_inject_ctx(int start_pos, int n_commit) {
    if (dflash2_.w.loaded) {
      dflash2_.inject_ctx_prefill(cublas_, mtp_taps_, start_pos, n_commit,
                                  stream_);
      mtp_ctx_len_ = start_pos + n_commit;
      INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_, sizeof(int),
                                     cudaMemcpyHostToDevice, stream_));
      return;
    }
    for (int i = 0; i < kMtpLayers; ++i) {
      const auto& ml = mw_.layers[i];
      launch_mtp_mix_rmsnorm(mtp_taps_, mw_.fuse_alpha + i * 4, ml.dflare_norm,
                             mtp_mix_tmp_, n_commit, kHidden, stream_);
      dev_bf16* ck_base = mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth;
      dev_bf16* cv_base = mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth;
      const int mask = mtp_kv_mask_[i];
      if (mask > 0) {
        launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wk_ctx, mtp_kv_tmp_,
                           n_commit, kHidden, kKVWidth, stream_);
        launch_head_rmsnorm_weighted(mtp_kv_tmp_, ml.k_norm_ctx, mtp_kv_tmp_,
                                     n_commit * kKVHeads, kHeadDim, stream_);
        launch_rope_neox(mtp_kv_tmp_, n_commit, kKVHeads, kHeadDim, start_pos,
                         kMtpRopeTheta, stream_);
        launch_kv_write_ring_single(mtp_kv_tmp_, ck_base, start_pos, n_commit,
                                    kKVWidth, mask, stream_);
        launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wv_ctx, mtp_kv_tmp_,
                           n_commit, kHidden, kKVWidth, stream_);
        launch_kv_write_ring_single(mtp_kv_tmp_, cv_base, start_pos, n_commit,
                                    kKVWidth, mask, stream_);
      } else {
        dev_bf16* ck = ck_base + static_cast<size_t>(start_pos) * kKVWidth;
        dev_bf16* cv = cv_base + static_cast<size_t>(start_pos) * kKVWidth;
        launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wk_ctx, ck, n_commit,
                           kHidden, kKVWidth, stream_);
        launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wv_ctx, cv, n_commit,
                           kHidden, kKVWidth, stream_);
        launch_head_rmsnorm_weighted(ck, ml.k_norm_ctx, ck, n_commit * kKVHeads,
                                     kHeadDim, stream_);
        launch_rope_neox(ck, n_commit, kKVHeads, kHeadDim, start_pos,
                         kMtpRopeTheta, stream_);
      }
    }
    launch_mtp_mix_rmsnorm(
        mtp_taps_ + static_cast<size_t>(n_commit - 1) * 4 * kHidden,
        mw_.fuse_alpha + 3 * 4, mw_.markov_dflare_norm, mtp_f_rnn_, 1, kHidden,
        stream_);
    mtp_ctx_len_ = start_pos + n_commit;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
  }

  // Graph-safe proposal: anchor in d_ids_[0], scalars in d_anchor_pos_ /
  // d_mtp_ctx_len_. with_markov=false stops after unembed for the TP path.
  void mtp_propose_dev(bool with_markov = true) {
    if (dflash2_.w.loaded) {
      dflash2_.propose_dev(cublas_, gw_.embed, gw_.embed_norm, gw_.unembed_fp8,
                           gw_.unembed_scale, mtp_z_base_, vocab_v0_, vocab_S_,
                           d_ids_, d_anchor_pos_, d_mtp_ctx_len_, ftp_group_,
                           ftp_rank_, ftp_world_, stream_);
      return;
    }
    launch_embed_norm(d_ids_, gw_.embed, gw_.embed_norm, mtp_x_, 1, kHidden,
                      stream_);
    // One fused kernel replicates mask_embed into rows 1..7 (was 7 D2D copies).
    launch_mtp_fill_mask_rows(mtp_x_ + kHidden, mw_.mask_embed, kHidden,
                              kMtpDraftTokens, stream_);

    constexpr int B = kMtpBlockSize;
    for (int i = 0; i < kMtpLayers; ++i) {
      const auto& ml = mw_.layers[i];
      launch_rmsnorm(mtp_x_, ml.input_norm, mtp_h_, B, kHidden, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wq, mtp_q_, B, kHidden, kQWidth,
                         stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wk, mtp_k_, B, kHidden, kKVWidth,
                         stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wv, mtp_v_, B, kHidden, kKVWidth,
                         stream_);
      launch_head_rmsnorm_weighted(mtp_q_, ml.q_norm, mtp_q_, B * kQHeads,
                                   kHeadDim, stream_);
      launch_head_rmsnorm_weighted(mtp_k_, ml.k_norm, mtp_k_, B * kKVHeads,
                                   kHeadDim, stream_);
      launch_rope_neox_devpos(mtp_q_, B, kQHeads, kHeadDim, d_anchor_pos_,
                              kMtpRopeTheta, stream_);
      launch_rope_neox_devpos(mtp_k_, B, kKVHeads, kHeadDim, d_anchor_pos_,
                              kMtpRopeTheta, stream_);

      const dev_bf16* ck = mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth;
      const dev_bf16* cv = mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth;
      launch_mtp_block_attention(mtp_q_, ck, cv, mtp_k_, mtp_v_, mtp_a_,
                                 d_mtp_ctx_len_, B, ml.is_sliding, kSwaWindow,
                                 stream_, mtp_kv_mask_[i]);
      launch_linear_bf16(cublas_, mtp_a_, ml.wo, mtp_o_, B, kQWidth, kHidden,
                         stream_);
      launch_add_bf16(mtp_x_, mtp_o_, mtp_x_, B * kHidden, stream_);

      launch_rmsnorm(mtp_x_, ml.post_attn_norm, mtp_h_, B, kHidden, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wgate, mtp_gate_, B, kHidden,
                         kMtpInter, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wup, mtp_up_, B, kHidden,
                         kMtpInter, stream_);
      launch_silu_mul_bf16(mtp_gate_, mtp_up_, mtp_gate_, B * kMtpInter,
                           stream_);
      launch_linear_bf16(cublas_, mtp_gate_, ml.wdown, mtp_o_, B, kMtpInter,
                         kHidden, stream_);
      launch_add_bf16(mtp_x_, mtp_o_, mtp_x_, B * kHidden, stream_);
    }

    launch_rmsnorm(mtp_x_, mw_.final_norm, mtp_h_, B, kHidden, stream_);
    const dev_bf16* hstep_base = mtp_h_ + kHidden;  // rows 1..7
    if (ftp_world_ > 1) {
      // Full-TP: only compute local vocab shard [p4_draft_steps_, vocab_S_]
      // (up to 9.3x fewer bytes than 1-GPU 7-step unembed!), then run the
      // persistent co-resident sharded Markov chain directly inside the graph!
      launch_unembed_fp8_bf16out_batched(hstep_base, gw_.unembed_fp8,
                                         gw_.unembed_scale, mtp_z_base_,
                                         p4_draft_steps_, kHidden, vocab_S_,
                                         stream_);
      if (!with_markov) return;
      tp::launch_sharded_markov_7step_tp(
          *ftp_group_, ftp_rank_, mw_.markov_w1, mw_.rnn_w, mw_.rnn_b,
          mw_.w_fold, mw_.b_fold, mtp_z_base_, hstep_base, mtp_f_rnn_, d_ids_,
          mtp_state_, mtp_latent_, kVocabOut, vocab_v0_, vocab_S_,
          kMtpMarkovRank, kHidden, p4_draft_steps_, kLogitSoftcap,
          tp::tp_markov_grid(num_sms_), stream_, /*local_sharded=*/true);
      return;
    }
    const int z_rows = tp_enabled_ ? kMtpDraftTokens : p4_draft_steps_;
    if (gw_.unembed_fp8 != nullptr) {
      launch_unembed_fp8_bf16out_batched(hstep_base, gw_.unembed_fp8,
                                         gw_.unembed_scale, mtp_z_base_,
                                         z_rows, kHidden, kVocabOut,
                                         stream_);
    } else {
      launch_linear_bf16(cublas_, hstep_base, gw_.unembed, mtp_z_base_,
                         z_rows, kHidden, kVocabOut, stream_);
    }

    if (!with_markov) return;
    INK_CUDA_CHECK(cudaMemsetAsync(mtp_state_, 0,
                                   2 * kMtpMarkovRank * sizeof(dev_bf16),
                                   stream_));
    for (int j = 0; j < p4_draft_steps_; ++j) {
      const dev_bf16* s_in = mtp_state_ + (j & 1) * kMtpMarkovRank;
      dev_bf16* s_out = mtp_state_ + ((j + 1) & 1) * kMtpMarkovRank;
      launch_markov_rnn_step_devid(
          s_in, s_out, d_ids_ + j, mw_.markov_w1,
          hstep_base + static_cast<size_t>(j) * kHidden, mtp_f_rnn_, mw_.rnn_w,
          mw_.rnn_b, mtp_latent_, kMtpMarkovRank, kHidden, stream_);
      launch_markov_wfold_combine_softcap_argmax(
          mtp_latent_, mw_.w_fold,
          mtp_z_base_ + static_cast<size_t>(j) * kVocabOut, mw_.b_fold,
          logits_f32_, argmax_part_val_, argmax_part_idx_, d_ids_ + (j + 1),
          kMtpMarkovRank, kVocabOut, kLogitSoftcap, stream_);
    }
  }

  // m=p4_mtp_width_ verify -> accept -> rollback -> context inject; reads d_ids_.
  void mtp_verify_tail_dev() {
    forward_body(p4_mtp_width_, /*start_pos=*/0,
                 /*d_pos_scalar=*/d_anchor_pos_,
                 /*keep_all_logits=*/true, /*capture_taps=*/true,
                 /*save_snaps=*/true, /*write_logits=*/false);
    launch_dflash_verify_accept_update(
        d_argmax_, d_ids_, d_commit_len_, d_out_tokens_, d_mtp_ctx_len_,
        d_anchor_pos_, stream_, p4_mtp_width_ - 1);
    launch_restore_conv_snaps_devlen(
        conv_k_, conv_k_snap_, conv_v_, conv_v_snap_, conv_attn_,
        conv_attn_snap_, conv_mlp_, conv_mlp_snap_, kTotalCacheSlots,
        kMtpBlockSize, kv_width_, kHidden, d_commit_len_, stream_);
    if (max_seq_ > kSwaWindow) {
      if (!fp8_kv_) {
        launch_restore_swa_kv_backup_devlen(
            k_pool_, v_pool_, swa_k_backup_, swa_v_backup_,
            d_block_table_, kv_layout_.block_table_stride, d_swa_slots_,
            kv_layout_.swa_slot_count, kMtpBlockSize, kv_width_,
            kSwaWindow - 1, d_anchor_pos_, d_commit_len_, stream_);
      } else {
        launch_restore_swa_kv_backup_fp8_devlen(
            k_pool_fp8_, k_scale_pool_, v_pool_fp8_, v_scale_pool_,
            swa_k_backup_fp8_, swa_k_scale_backup_, swa_v_backup_fp8_,
            swa_v_scale_backup_, d_block_table_,
            kv_layout_.block_table_stride, d_swa_slots_,
            kv_layout_.swa_slot_count, kMtpBlockSize, kv_heads_,
            kHeadDim, kSwaWindow - 1, d_anchor_pos_, d_commit_len_,
            stream_);
      }
    }
    mtp_inject_round_dev();
  }

  // Graph-capturable context injection for one decode round (commit <= 8).
  // Fixed 8-row grids; rows >= *d_commit are masked by the devlen kernels.
  void mtp_inject_round_dev() {
    if (dflash2_.w.loaded) {
      dflash2_.inject_round_dev(cublas_, mtp_taps_, d_anchor_pos_,
                                d_commit_len_, stream_);
      return;
    }
    for (int i = 0; i < kMtpLayers; ++i) {
      const auto& ml = mw_.layers[i];
      launch_mtp_mix_rmsnorm_devlen(
          mtp_taps_, mw_.fuse_alpha + i * 4, ml.dflare_norm, mtp_mix_tmp_,
          kHidden, d_commit_len_, stream_);
      dev_bf16* ck_base = mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth;
      dev_bf16* cv_base = mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth;
      const int mask = mtp_kv_mask_[i];
      // Stage both K and V through mtp_kv_tmp_ at fixed 8 rows, then write only
      // the committed rows at the device base position (ring or flat cache).
      launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wk_ctx, mtp_kv_tmp_,
                         kMtpBlockSize, kHidden, kKVWidth, stream_);
      launch_head_rmsnorm_weighted_devlen(
          mtp_kv_tmp_, ml.k_norm_ctx, mtp_kv_tmp_, kKVHeads, kHeadDim,
          d_commit_len_, stream_);
      launch_rope_neox_devpos(mtp_kv_tmp_, kMtpBlockSize, kKVHeads, kHeadDim,
                              d_anchor_pos_, kMtpRopeTheta, stream_);
      launch_mtp_ctx_write_devlen(mtp_kv_tmp_, ck_base, d_anchor_pos_,
                                  d_commit_len_, kKVWidth, mask, stream_);
      launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wv_ctx, mtp_kv_tmp_,
                         kMtpBlockSize, kHidden, kKVWidth, stream_);
      // V uses the same k_norm? No: original V path has NO rmsnorm/rope for the
      // mask>0 branch (only K gets head_rmsnorm + rope). Replicate exactly.
      launch_mtp_ctx_write_devlen(mtp_kv_tmp_, cv_base, d_anchor_pos_,
                                  d_commit_len_, kKVWidth, mask, stream_);
    }
    launch_mtp_mix_last_tap_devlen(
        mtp_taps_, mw_.fuse_alpha + 3 * 4, mw_.markov_dflare_norm, mtp_f_rnn_,
        kHidden, d_commit_len_, stream_);
  }

  // ---- Cross-Request PrefixCache (Paged KV + Conv4 + Optional MTP) --------

  void capture_prefix_entry(const std::vector<int>& tokens, int len,
                            bool has_mtp, bool has_first_tok,
                            int first_gen_tok) {
    if (!prefix_cache_enabled_ || len < kKvPrefixMinTokens) return;
    // Avoid duplicating an identical (len, tokens, has_mtp) entry.
    for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
      if (it->len == len && it->has_mtp == has_mtp &&
          std::equal(tokens.begin(), tokens.begin() + len,
                     it->token_ids.begin())) {
        if (has_first_tok) {
          it->has_first_tok = true;
          it->first_gen_tok = first_gen_tok;
        }
        return;
      }
    }

    PrefixEntry e;
    e.token_ids.assign(tokens.begin(), tokens.begin() + len);
    e.len = len;
    e.fp8_kv = fp8_kv_;
    e.has_mtp = has_mtp;
    e.has_first_tok = has_first_tok;
    e.first_gen_tok = first_gen_tok;

    const int n_blocks_seq = (len + kKvBlockSize - 1) / kKvBlockSize;
    size_t page_off = 0;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      e.slot_saved_page_off[s] = page_off;
      const int nb = std::min(kv_layout_.slot_blocks[s], n_blocks_seq);
      e.slot_saved_blocks[s] = nb;
      page_off += static_cast<size_t>(nb);
    }
    e.total_saved_pages = page_off;

    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;

    if (!fp8_kv_) {
      INK_CUDA_CHECK(cudaMalloc(&e.k_pages, e.total_saved_pages * page_elems *
                                                sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&e.v_pages, e.total_saved_pages * page_elems *
                                                sizeof(dev_bf16)));
    } else {
      INK_CUDA_CHECK(cudaMalloc(&e.k_pages_fp8, e.total_saved_pages *
                                                    page_elems *
                                                    sizeof(uint8_t)));
      INK_CUDA_CHECK(cudaMalloc(&e.v_pages_fp8, e.total_saved_pages *
                                                    page_elems *
                                                    sizeof(uint8_t)));
      INK_CUDA_CHECK(cudaMalloc(&e.k_scales, e.total_saved_pages *
                                                 page_sc_elems * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(&e.v_scales, e.total_saved_pages *
                                                 page_sc_elems * sizeof(float)));
    }

    // Copy active physical pages (coalescing contiguous page runs per slot!).
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = e.slot_saved_blocks[s];
      const int32_t* bt =
          h_block_table_.data() +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      int b = 0;
      while (b < nb) {
        const int32_t p0 = bt[b];
        int run = 1;
        while (b + run < nb && bt[b + run] == p0 + run) ++run;
        const size_t dst_p = e.slot_saved_page_off[s] + b;
        if (!fp8_kv_) {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(dev_bf16);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_pages + dst_p * page_elems,
              k_pool_ + static_cast<size_t>(p0) * page_elems, bytes,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.v_pages + dst_p * page_elems,
              v_pool_ + static_cast<size_t>(p0) * page_elems, bytes,
              cudaMemcpyDeviceToDevice, stream_));
        } else {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(uint8_t);
          const size_t sc_bytes =
              static_cast<size_t>(run) * page_sc_elems * sizeof(float);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_pages_fp8 + dst_p * page_elems,
              k_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bytes,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.v_pages_fp8 + dst_p * page_elems,
              v_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bytes,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_scales + dst_p * page_sc_elems,
              k_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sc_bytes,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.v_scales + dst_p * page_sc_elems,
              v_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sc_bytes,
              cudaMemcpyDeviceToDevice, stream_));
        }
        b += run;
      }
    }

    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    INK_CUDA_CHECK(cudaMalloc(&e.conv_k, ck_bytes));
    INK_CUDA_CHECK(cudaMalloc(&e.conv_v, ck_bytes));
    INK_CUDA_CHECK(cudaMalloc(&e.conv_attn, ca_bytes));
    INK_CUDA_CHECK(cudaMalloc(&e.conv_mlp, ca_bytes));
    INK_CUDA_CHECK(cudaMemcpyAsync(e.conv_k, conv_k_, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(e.conv_v, conv_v_, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(e.conv_attn, conv_attn_, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(e.conv_mlp, conv_mlp_, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));

    if (has_mtp && dflash2_.w.loaded) {
      e.has_dflash2 = true;
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      INK_CUDA_CHECK(cudaMalloc(&e.df2_ctx_k, df_bytes));
      INK_CUDA_CHECK(cudaMalloc(&e.df2_ctx_v, df_bytes));
      INK_CUDA_CHECK(cudaMemcpyAsync(e.df2_ctx_k, dflash2_.ctx_k, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(e.df2_ctx_v, dflash2_.ctx_v, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
    } else if (has_mtp) {
      size_t m_tot = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        e.mtp_saved_pos[i] = std::min(len, mtp_kv_cap_[i]);
        m_tot += static_cast<size_t>(e.mtp_saved_pos[i]);
      }
      INK_CUDA_CHECK(
          cudaMalloc(&e.mtp_ctx_k, m_tot * kKVWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&e.mtp_ctx_v, m_tot * kKVWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&e.mtp_f_rnn, kHidden * sizeof(dev_bf16)));
      size_t dst_off = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(e.mtp_saved_pos[i]) * kKVWidth * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            e.mtp_ctx_k + dst_off * kKVWidth,
            mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        INK_CUDA_CHECK(cudaMemcpyAsync(
            e.mtp_ctx_v + dst_off * kKVWidth,
            mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        dst_off += static_cast<size_t>(e.mtp_saved_pos[i]);
      }
      INK_CUDA_CHECK(cudaMemcpyAsync(e.mtp_f_rnn, mtp_f_rnn_,
                                     kHidden * sizeof(dev_bf16),
                                     cudaMemcpyDeviceToDevice, stream_));
    }

    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    while (prefix_cache_.size() >= kMaxPrefixEntries) {
      prefix_cache_.pop_front();
    }
    prefix_cache_.push_back(std::move(e));
  }

  const PrefixEntry* find_best_prefix(const std::vector<int>& prompt_ids,
                                      bool need_mtp) const {
    if (!prefix_cache_enabled_ || prefix_cache_.empty()) return nullptr;
    const int m = static_cast<int>(prompt_ids.size());
    const PrefixEntry* best = nullptr;
    for (const auto& e : prefix_cache_) {
      if (e.len < kKvPrefixMinTokens || e.len > m) continue;
      if (need_mtp && !e.has_mtp) continue;
      if (e.fp8_kv != fp8_kv_) continue;
      if (!std::equal(e.token_ids.begin(), e.token_ids.end(),
                      prompt_ids.begin())) {
        continue;
      }
      if (!best || e.len > best->len ||
          (e.len == best->len && e.has_first_tok && !best->has_first_tok)) {
        best = &e;
      }
    }
    return best;
  }

  void restore_prefix_entry(const PrefixEntry& e, bool restore_mtp) {
    const cudaMemcpyKind copy_kind =
        e.host_pinned ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = e.slot_saved_blocks[s];
      const int32_t* bt =
          h_block_table_.data() +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      int b = 0;
      while (b < nb) {
        const int32_t p0 = bt[b];
        int run = 1;
        while (b + run < nb && bt[b + run] == p0 + run) ++run;
        const size_t src_p = e.slot_saved_page_off[s] + b;
        if (!fp8_kv_) {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(dev_bf16);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_pool_ + static_cast<size_t>(p0) * page_elems,
              e.k_pages + src_p * page_elems, bytes, copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_pool_ + static_cast<size_t>(p0) * page_elems,
              e.v_pages + src_p * page_elems, bytes, copy_kind, stream_));
        } else {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(uint8_t);
          const size_t sc_bytes =
              static_cast<size_t>(run) * page_sc_elems * sizeof(float);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_pool_fp8_ + static_cast<size_t>(p0) * page_elems,
              e.k_pages_fp8 + src_p * page_elems, bytes, copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_pool_fp8_ + static_cast<size_t>(p0) * page_elems,
              e.v_pages_fp8 + src_p * page_elems, bytes, copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems,
              e.k_scales + src_p * page_sc_elems, sc_bytes, copy_kind,
              stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems,
              e.v_scales + src_p * page_sc_elems, sc_bytes, copy_kind,
              stream_));
        }
        b += run;
      }
    }

    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    INK_CUDA_CHECK(
        cudaMemcpyAsync(conv_k_, e.conv_k, ck_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(conv_v_, e.conv_v, ck_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(conv_attn_, e.conv_attn, ca_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(conv_mlp_, e.conv_mlp, ca_bytes, copy_kind, stream_));

    cur_pos_ = e.len;
    if (restore_mtp && e.has_dflash2 && dflash2_.w.loaded) {
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      INK_CUDA_CHECK(cudaMemcpyAsync(dflash2_.ctx_k, e.df2_ctx_k, df_bytes,
                                     copy_kind, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(dflash2_.ctx_v, e.df2_ctx_v, df_bytes,
                                     copy_kind, stream_));
      mtp_ctx_len_ = e.len;
    } else if (restore_mtp && e.has_mtp) {
      size_t src_off = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(e.mtp_saved_pos[i]) * kKVWidth * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth,
            e.mtp_ctx_k + src_off * kKVWidth, bytes, copy_kind, stream_));
        INK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth,
            e.mtp_ctx_v + src_off * kKVWidth, bytes, copy_kind, stream_));
        src_off += static_cast<size_t>(e.mtp_saved_pos[i]);
      }
      INK_CUDA_CHECK(cudaMemcpyAsync(mtp_f_rnn_, e.mtp_f_rnn,
                                     kHidden * sizeof(dev_bf16), copy_kind,
                                     stream_));
      mtp_ctx_len_ = e.len;
    } else {
      mtp_ctx_len_ = 0;
    }
    if (d_mtp_ctx_len_ != nullptr) {
      INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_, sizeof(int),
                                     cudaMemcpyHostToDevice, stream_));
    }
  }

  // Prefill a slice [start_pos, start_pos + count) into live caches; returns argmax.
  int prefill_slice(const int* ids_ptr, int start_pos, int count,
                    bool use_mtp, const AbortCallback* abort_cb = nullptr) {
    std::vector<int> pos_h(count);
    for (int i = 0; i < count; ++i) pos_h[i] = start_pos + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, ids_ptr, count * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), count * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    forward_body(count, start_pos, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/use_mtp,
                 /*save_snaps=*/false, /*write_logits=*/false,
                 nullptr, nullptr, 0, abort_cb);
    if (use_mtp) {
      mtp_inject_ctx(start_pos, count);
    }
    INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = start_pos + count;
    return *h_pinned_argmax_;
  }

  // ---- PagedAttention Page Export / Import & Block Table Hooks ------------

  Engine::KvPageGeometry kv_page_geometry() const {
    Engine::KvPageGeometry g;
    g.block_size = kKvBlockSize;
    g.total_slots = kTotalCacheSlots;
    g.full_slots = kv_layout_.full_slot_count;
    g.swa_slots = kv_layout_.swa_slot_count;
    g.kv_heads = kKVHeads;
    g.head_dim = kHeadDim;
    g.fp8_kv = fp8_kv_;
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kKVWidth;
    if (!fp8_kv_) {
      g.page_k_bytes = page_elems * sizeof(dev_bf16);
      g.page_v_bytes = page_elems * sizeof(dev_bf16);
      g.page_scale_bytes = 0;
    } else {
      g.page_k_bytes = page_elems * sizeof(uint8_t);
      g.page_v_bytes = page_elems * sizeof(uint8_t);
      g.page_scale_bytes =
          static_cast<size_t>(kKvBlockSize) * kKVHeads * sizeof(float);
    }
    g.page_total_bytes = g.page_k_bytes + g.page_v_bytes + 2 * g.page_scale_bytes;
    g.total_l1_pages = kv_layout_.total_pages;
    g.block_table_stride = kv_layout_.block_table_stride;
    return g;
  }

  void validate_slot_block(int slot, int logical_block) const {
    if (slot < 0 || slot >= kTotalCacheSlots) {
      throw std::out_of_range("kv slot out of range");
    }
    if (logical_block < 0 || logical_block >= kv_layout_.slot_blocks[slot]) {
      throw std::out_of_range("kv logical_block out of range");
    }
  }

  void export_kv_page(int slot, int logical_block, void* host_dst,
                      size_t dst_bytes) const {
    validate_slot_block(slot, logical_block);
    const auto g = kv_page_geometry();
    if (!host_dst || dst_bytes < g.page_total_bytes) {
      throw std::invalid_argument("export_kv_page buffer too small");
    }
    const int32_t phys =
        h_block_table_[static_cast<size_t>(slot) * kv_layout_.block_table_stride +
                       logical_block];
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kKVWidth;
    const size_t page_sc = static_cast<size_t>(kKvBlockSize) * kKVHeads;
    uint8_t* dst = static_cast<uint8_t*>(host_dst);
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    if (!fp8_kv_) {
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst, k_pool_ + static_cast<size_t>(phys) * page_elems, g.page_k_bytes,
          cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst + g.page_k_bytes,
          v_pool_ + static_cast<size_t>(phys) * page_elems, g.page_v_bytes,
          cudaMemcpyDeviceToHost, stream_));
    } else {
      size_t off = 0;
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst + off, k_pool_fp8_ + static_cast<size_t>(phys) * page_elems,
          g.page_k_bytes, cudaMemcpyDeviceToHost, stream_));
      off += g.page_k_bytes;
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst + off, v_pool_fp8_ + static_cast<size_t>(phys) * page_elems,
          g.page_v_bytes, cudaMemcpyDeviceToHost, stream_));
      off += g.page_v_bytes;
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst + off, k_scale_pool_ + static_cast<size_t>(phys) * page_sc,
          g.page_scale_bytes, cudaMemcpyDeviceToHost, stream_));
      off += g.page_scale_bytes;
      INK_CUDA_CHECK(cudaMemcpyAsync(
          dst + off, v_scale_pool_ + static_cast<size_t>(phys) * page_sc,
          g.page_scale_bytes, cudaMemcpyDeviceToHost, stream_));
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  int preload_prefix(const std::vector<int>& prefix_ids, bool use_mtp) {
    if (use_mtp && !mw_.loaded) {
      throw std::runtime_error(
          "preload_prefix(use_mtp=true) requires Engine enable_mtp=true");
    }
    const int m = static_cast<int>(prefix_ids.size());
    if (m < kKvPrefixMinTokens) return 0;
    if (m + kMtpBlockSize > max_seq_) {
      throw std::runtime_error("preload_prefix exceeds max_seq");
    }
    if (const PrefixEntry* hit = find_best_prefix(prefix_ids, use_mtp)) {
      if (hit->len == m) return m;
    }
    reset_cache();
    ensure_workspace(std::max(m, kMtpBlockSize));
    const int first_tok = prefill_slice(prefix_ids.data(), 0, m, use_mtp);
    capture_prefix_entry(prefix_ids, m, use_mtp, /*has_first_tok=*/true,
                         first_tok);
    return m;
  }

  // ---- P3b .cubin Live Hot-Reload + CudaGraphGuard ------------------------

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const {
    umminfer::native_hot_reload::CudaGraphGuardStats out = graph_guard_stats_;
    out.active_logic_gen = active_logic_gen_.load(std::memory_order_acquire);
    out.active_layout_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    return out;
  }

  uint64_t bump_logic_generation() {
    return active_logic_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
  }

  Engine::KernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256) {
    const auto t_total0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(reload_mu_);
    Engine::KernelReloadResult res;
    res.logic_generation = active_logic_gen_.load(std::memory_order_acquire);
    res.incarnation = tpc_machine_.incarnation();
    res.sha256 = active_cubin_sha256_;

    const cudaError_t dev_rc = cudaSetDevice(gpu_);
    if (dev_rc != cudaSuccess) {
      res.error =
          std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }

    const auto t_drain0 = std::chrono::steady_clock::now();
    const cudaError_t sync_rc = cudaStreamSynchronize(stream_);
    res.drain_ms = ms_since(t_drain0);
    if (sync_rc != cudaSuccess) {
      res.error = std::string("cudaStreamSynchronize failed during drain: ") +
                  cudaGetErrorString(sync_rc);
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }
    if (tp_enabled_) tp_sync_peers();

    const uint64_t tx_id = next_reload_tx_id_++;
    const uint64_t cur_gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t cur_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    std::string tpc_err;
    if (!tpc_machine_.prepare(
            tx_id, cur_gen + 1, cur_epoch,
            umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
            tpc_err)) {
      res.error = tpc_err;
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    HotCubinModule candidate;
    std::string load_err;
    if (!candidate.load_from_file(cubin_path, required_hot_decode_symbols(),
                                  expected_sha256, load_err)) {
      tpc_machine_.abort(tx_id);
      res.load_ms = ms_since(t_load0);
      res.error = load_err;
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }
    res.load_ms = ms_since(t_load0);

    // Safe commit window: stream is drained. Destroy stale CUDA Graphs, swap
    // CUfunction table, advance logic_generation, commit 2PC, unload retired.
    destroy_graph(/*count_invalidation=*/true);
    HotDecodeTable new_tbl = bind_hot_decode_table(candidate);
    HotCubinModule retired = std::move(active_hot_mod_);
    active_hot_mod_ = std::move(candidate);
    active_hot_table_ = new_tbl;
    active_cubin_sha256_ = active_hot_mod_.sha256();
    set_hot_decode_table(&active_hot_table_);

    const uint64_t new_gen = bump_logic_generation();
    (void)tpc_machine_.commit(tx_id, tpc_err);
    retired.unload();

    res.committed = true;
    res.logic_generation = new_gen;
    res.incarnation = tpc_machine_.incarnation();
    res.sha256 = active_cubin_sha256_;
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  Engine::KernelReloadResult rollback_kernels_cubin() {
    const auto t_total0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(reload_mu_);
    Engine::KernelReloadResult res;
    const cudaError_t dev_rc = cudaSetDevice(gpu_);
    if (dev_rc != cudaSuccess) {
      res.error =
          std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }
    const auto t_drain0 = std::chrono::steady_clock::now();
    const cudaError_t sync_rc = cudaStreamSynchronize(stream_);
    res.drain_ms = ms_since(t_drain0);
    if (sync_rc != cudaSuccess) {
      res.error = std::string("cudaStreamSynchronize failed during rollback: ") +
                  cudaGetErrorString(sync_rc);
      res.guard_stats = graph_guard_stats();
      res.total_ms = ms_since(t_total0);
      return res;
    }
    if (tp_enabled_) tp_sync_peers();

    destroy_graph(/*count_invalidation=*/true);
    set_hot_decode_table(nullptr);
    active_hot_mod_.unload();
    active_hot_table_ = HotDecodeTable{};
    active_cubin_sha256_.clear();

    const uint64_t tx_id = next_reload_tx_id_++;
    const uint64_t cur_gen = active_logic_gen_.load(std::memory_order_acquire);
    const uint64_t cur_epoch =
        active_layout_epoch_.load(std::memory_order_acquire);
    std::string tpc_err;
    if (tpc_machine_.prepare(
            tx_id, cur_gen + 1, cur_epoch,
            umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
            tpc_err)) {
      (void)tpc_machine_.commit(tx_id, tpc_err);
    }
    const uint64_t new_gen = bump_logic_generation();

    res.committed = true;
    res.logic_generation = new_gen;
    res.incarnation = tpc_machine_.incarnation();
    res.sha256.clear();
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  std::string hot_reload_status_json() const {
    std::lock_guard<std::mutex> lock(reload_mu_);
    const auto st = graph_guard_stats();
    std::ostringstream ss;
    ss << "{"
       << "\"abi_version\":"
       << umminfer::native_hot_reload::kHotReloadAbiVersion << ","
       << "\"logic_generation\":" << st.active_logic_gen << ","
       << "\"layout_epoch\":" << st.active_layout_epoch << ","
       << "\"incarnation\":" << tpc_machine_.incarnation() << ","
       << "\"hot_active\":" << (active_hot_mod_.loaded() ? "true" : "false")
       << ","
       << "\"sha256\":\"" << active_cubin_sha256_ << "\","
       << "\"weights_preserved\":" << (weight_arena_ != nullptr ? "true" : "false")
       << ","
       << "\"fp8_dense\":" << (use_fp8_dense_ ? "true" : "false") << ","
       << "\"fp8_lmhead\":" << (use_fp8_lmhead_ ? "true" : "false") << ","
       << "\"fp8_kv\":" << (fp8_kv_ ? "true" : "false") << ","
       << "\"paged_kv_block_size\":" << kKvBlockSize << ","
       << "\"paged_kv_l1_pages\":" << kv_layout_.total_pages << ","
       << "\"prefix_cache_entries\":" << prefix_cache_.size() << ","
       << "\"guard_replays\":" << st.replays << ","
       << "\"guard_captures\":" << st.captures << ","
       << "\"guard_invalidations\":" << st.guard_invalidations
       << "}";
    return ss.str();
  }

  // ---- Multimodal Vision Lazy-Loader & Embedding Scatter ------------------

  bool vision_encoder_loaded() const {
#ifdef UMM_INKLING2_HAS_VISION
    return vision_encoder_ != nullptr;
#else
    return false;
#endif
  }

  void ensure_vision_buffers(int total_tokens) {
    if (total_tokens <= vision_buf_cap_tokens_) return;
    if (vision_embeds_dev_) {
      cudaFree(vision_embeds_dev_);
      vision_embeds_dev_ = nullptr;
    }
    if (vision_pos_dev_) {
      cudaFree(vision_pos_dev_);
      vision_pos_dev_ = nullptr;
    }
    vision_buf_cap_tokens_ = std::max(total_tokens, 256);
    INK_CUDA_CHECK(cudaMalloc(
        &vision_embeds_dev_,
        static_cast<size_t>(vision_buf_cap_tokens_) * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(
        &vision_pos_dev_, static_cast<size_t>(vision_buf_cap_tokens_) * sizeof(int)));
  }

  struct PreparedVision {
    std::vector<int> expanded_ids;
    int num_vision_tokens = 0;
    double vision_ms = 0.0;
  };

  PreparedVision prepare_vision_inputs(const std::vector<int>& prompt_ids,
                                       const std::vector<ImageInput>& images) {
    PreparedVision pv;
    if (images.empty()) {
      pv.expanded_ids = prompt_ids;
      return pv;
    }
#ifndef UMM_INKLING2_HAS_VISION
    throw std::runtime_error(
        "Inkling2VisionEncoder support was not linked into this build");
#else
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    if (!vision_encoder_) {
      const bool use_fp8 = env_flag("UMM_INKLING2_VISION_FP8", false);
      vision_encoder_ =
          std::make_unique<umminfer::inkling2_vision::Inkling2VisionEncoder>(
              model_dir_, use_fp8);
    }
    const auto& vcfg = vision_encoder_->config();
    std::vector<int> per_img_tokens(images.size(), 0);
    int total_img_tokens = 0;
    for (size_t i = 0; i < images.size(); ++i) {
      const auto& img = images[i];
      if (img.height <= 0 || img.width <= 0 ||
          img.rgb_hwc.size() !=
              static_cast<size_t>(img.height) * static_cast<size_t>(img.width) *
                  3u) {
        throw std::invalid_argument(
            "ImageInput has invalid dimensions or rgb_hwc byte length");
      }
      const auto grid = umminfer::inkling2_vision::compute_image_grid_thw(
          img.height, img.width, vcfg);
      per_img_tokens[i] = grid.num_merged_tokens();
      total_img_tokens += per_img_tokens[i];
    }

    int placeholder_count = 0;
    for (int id : prompt_ids) {
      if (id == kImageTokenId) ++placeholder_count;
    }

    if (placeholder_count == total_img_tokens) {
      pv.expanded_ids = prompt_ids;
    } else if (placeholder_count == static_cast<int>(images.size())) {
      pv.expanded_ids.reserve(prompt_ids.size() + total_img_tokens);
      size_t img_idx = 0;
      for (int id : prompt_ids) {
        if (id == kImageTokenId) {
          const int cnt = per_img_tokens[img_idx++];
          for (int k = 0; k < cnt; ++k) {
            pv.expanded_ids.push_back(kImageTokenId);
          }
        } else {
          pv.expanded_ids.push_back(id);
        }
      }
    } else {
      throw std::invalid_argument(
          "prompt_ids kImageTokenId count (" +
          std::to_string(placeholder_count) +
          ") matches neither total merged image tokens (" +
          std::to_string(total_img_tokens) + ") nor image count (" +
          std::to_string(images.size()) + ")");
    }

    std::vector<int> img_positions;
    img_positions.reserve(total_img_tokens);
    for (int p = 0; p < static_cast<int>(pv.expanded_ids.size()); ++p) {
      if (pv.expanded_ids[p] == kImageTokenId) {
        img_positions.push_back(p);
      }
    }

    ensure_vision_buffers(total_img_tokens);
    const auto t_vis0 = std::chrono::steady_clock::now();
    size_t tok_off = 0;
    for (size_t i = 0; i < images.size(); ++i) {
      const auto& img = images[i];
      const int nt = per_img_tokens[i];
      vision_encoder_->encode_rgb_into_device_bf16(
          img.rgb_hwc.data(), img.height, img.width,
          vision_embeds_dev_ + tok_off * kHidden,
          static_cast<size_t>(nt) * kHidden, nullptr,
          static_cast<void*>(stream_));
      tok_off += static_cast<size_t>(nt);
    }
    INK_CUDA_CHECK(cudaMemcpyAsync(
        vision_pos_dev_, img_positions.data(),
        static_cast<size_t>(total_img_tokens) * sizeof(int),
        cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    pv.vision_ms = ms_since(t_vis0);
    pv.num_vision_tokens = total_img_tokens;
    return pv;
#endif
  }

  // ---- Public API Implementations -----------------------------------------

  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call) {
    // Text prefill uses the device-grouped expert GEMMs (m > 8); set
    // UMM_INKLING2_GROUPED_TEXT=0 to force the reference token kernels.
    moe_grouped_prefill_ = env_flag("UMM_INKLING2_GROUPED_TEXT", true);
    if (first_call) reset_cache();
    const int m = static_cast<int>(ids.size());
    if (m <= 0) throw std::invalid_argument("ids must be non-empty");
    if (cur_pos_ + m > max_seq_)
      throw std::runtime_error("sequence exceeds max_seq");
    ensure_workspace(m);

    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = cur_pos_ + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, ids.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    forward_body(m, cur_pos_, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/false,
                 /*save_snaps=*/false, /*write_logits=*/true);
    std::vector<float> out(vocab_S_);
    INK_CUDA_CHECK(cudaMemcpyAsync(out.data(), logits_f32_,
                                   vocab_S_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ += m;
    return out;
  }

  std::vector<float> forward_logits_with_images(
      const std::vector<int>& prompt_ids,
      const std::vector<ImageInput>& images, bool first_call) {
    moe_grouped_prefill_ = true;
    if (images.empty()) {
      return forward_logits(prompt_ids, first_call);
    }
    if (first_call) reset_cache();
    const PreparedVision pv = prepare_vision_inputs(prompt_ids, images);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (m <= 0) throw std::invalid_argument("prompt_ids must be non-empty");
    if (cur_pos_ + m > max_seq_)
      throw std::runtime_error("sequence exceeds max_seq");
    ensure_workspace(m);

    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = cur_pos_ + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, pv.expanded_ids.data(),
                                   m * sizeof(int), cudaMemcpyHostToDevice,
                                   stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    forward_body(m, cur_pos_, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/false,
                 /*save_snaps=*/false, /*write_logits=*/true,
                 vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens);
    std::vector<float> out(vocab_S_);
    INK_CUDA_CHECK(cudaMemcpyAsync(out.data(), logits_f32_,
                                   vocab_S_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ += m;
    return out;
  }

  void run_decode_loop(int first_tok, int max_new_tokens, bool use_mtp,
                       GenResult& res, const TokenCallback& on_token,
                       const AbortCallback& abort_cb,
                       const std::string* live_session_id = nullptr,
                       const Engine::LiveFrameCallback& on_live_frame = nullptr) {
    if (max_new_tokens <= 0) {
      res.peak_bytes = peak_bytes_;
      return;
    }
    if (abort_cb && abort_cb()) {
      if (ftp_abort_sync_) ftp_abort_sync_->sync_check(true);
      throw GenerationAborted("aborted before first decode token");
    }
    if (ftp_abort_sync_ && ftp_abort_sync_->sync_check(false)) {
      throw GenerationAborted("aborted before first decode token");
    }
    int cur_tok = first_tok;
    res.ids.push_back(cur_tok);
    bool cb_abort = (cur_tok != kEosId && on_token && !on_token(cur_tok));
    if (ftp_abort_sync_ && ftp_abort_sync_->sync_check(cb_abort)) {
      throw GenerationAborted("aborted by stream callback on first token");
    }
    if (cb_abort) {
      throw GenerationAborted("aborted by stream callback on first token");
    }
    if (cur_tok == kEosId || static_cast<int>(res.ids.size()) >= max_new_tokens) {
      res.peak_bytes = peak_bytes_;
      return;
    }

    const auto t_dec = std::chrono::steady_clock::now();
    struct DecodeTimerGuard {
      GenResult& res;
      std::chrono::steady_clock::time_point t0;
      ~DecodeTimerGuard() {
        if (res.decode_ms <= 0.0) res.decode_ms = ms_since(t0);
      }
    } dec_timer{res, t_dec};
    if (!use_mtp) {
      while (static_cast<int>(res.ids.size()) < max_new_tokens) {
        const bool want_abort = (abort_cb && abort_cb());
        if (ftp_abort_sync_ ? ftp_abort_sync_->sync_check(want_abort) : want_abort) {
          throw GenerationAborted("aborted during m=1 decode");
        }
        if (live_session_id != nullptr && ftp_world_ == 1 &&
            res.decode_steps >= 1 &&
            has_live_frame_.load(std::memory_order_acquire)) {
          PendingLiveVisualFrame live_f;
          if (take_pending_live_frame(*live_session_id, live_f)) {
            int next_tok = -1;
            if (inject_live_frame_mid_decode(*live_session_id, cur_tok, live_f,
                                             /*run_mtp=*/false, next_tok) &&
                next_tok >= 0) {
              if (on_live_frame) {
                on_live_frame(visual_sessions_.at(*live_session_id).stats);
              }
              cur_tok = next_tok;
              res.ids.push_back(cur_tok);
              ++res.decode_steps;
              if (cur_tok == kEosId) break;
              if (on_token && !on_token(cur_tok)) {
                throw GenerationAborted("aborted by stream callback after live frame");
              }
              continue;
            }
          }
        }
        cur_tok = step_decode_m1(cur_tok);
        res.ids.push_back(cur_tok);
        ++res.decode_steps;
        if (cur_tok == kEosId) break;
        const bool stop_cb = (on_token && !on_token(cur_tok));
        if (ftp_abort_sync_ ? ftp_abort_sync_->sync_check(stop_cb) : stop_cb) {
          throw GenerationAborted("aborted by stream callback during m=1 decode");
        }
      }
    } else {
      // Adaptive MTP gate (single-GPU only; the NVSwitch TP Markov path keeps
      // its own schedule). Speculation only pays when a round commits enough
      // tokens to beat target-only decode. Calibrate the m=1 cost with coherent
      // steps (they also feed the MTP context), then retire to the pure m=1
      // graph for the rest of the request once consecutive rounds lose. Both
      // modes emit the same greedy tokens (the verify kernel is authoritative).
      const bool adapt =
          env_flag("UMM_INKLING2_MTP_ADAPT", true) && !tp_enabled_ &&
          (ftp_world_ == 1);
      double ema_m1_ms = 0.0;
      int mtp_rounds_ema = 0;
      int lose_streak = 0;
      double bank_ms = 0.0;  // saved (positive) / lost (negative) vs m=1
      bool mtp_active = true;
      int adaptive_fallback = 0;

      auto emit_one = [&](int tok) -> bool {
        res.ids.push_back(tok);
        ++res.decode_steps;
        if (tok == kEosId) return true;
        return on_token && !on_token(tok);
      };

      bool calib_eos = false;
      if (adapt) {
        // Two real target-only steps. The m=1 graph (tap copies enabled for
        // MTP engines) gives the accurate production T1; inject each token into
        // the MTP context so the speculative cache stays contiguous. The first
        // call may capture the graph, so the second replay seeds the EMA.
        double t1_samples[2] = {0.0, 0.0};
        for (int c = 0; c < 2 && static_cast<int>(res.ids.size()) < max_new_tokens;
             ++c) {
          if (abort_cb && abort_cb()) {
            INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            throw GenerationAborted("aborted during MTP calibration");
          }
          const int pos_before = cur_pos_;
          const auto t0 = std::chrono::steady_clock::now();
          cur_tok = step_decode_m1(cur_tok);
          t1_samples[c] = ms_since(t0);
          mtp_inject_ctx(pos_before, /*n_commit=*/1);
          if (emit_one(cur_tok)) {
            if (cur_tok == kEosId) calib_eos = true;
            INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (cur_tok != kEosId)
              throw GenerationAborted("aborted by stream callback during MTP calibration");
            break;
          }
        }
        const double t1 =
            (t1_samples[1] > 0.0) ? t1_samples[1] : t1_samples[0];
        if (t1 > 0.0) ema_m1_ms = t1;
      }

      while (!calib_eos && static_cast<int>(res.ids.size()) < max_new_tokens) {
        const bool want_abort = (abort_cb && abort_cb());
        if (ftp_abort_sync_ ? ftp_abort_sync_->sync_check(want_abort) : want_abort) {
          INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
          throw GenerationAborted("aborted during MTP decode");
        }
        if (live_session_id != nullptr && ftp_world_ == 1 &&
            res.decode_steps >= 1 &&
            has_live_frame_.load(std::memory_order_acquire)) {
          PendingLiveVisualFrame live_f;
          if (take_pending_live_frame(*live_session_id, live_f)) {
            int next_tok = -1;
            if (inject_live_frame_mid_decode(*live_session_id, cur_tok, live_f,
                                             /*run_mtp=*/true, next_tok) &&
                next_tok >= 0) {
              if (on_live_frame) {
                on_live_frame(visual_sessions_.at(*live_session_id).stats);
              }
              cur_tok = next_tok;
              res.ids.push_back(cur_tok);
              ++res.decode_steps;
              if (cur_tok == kEosId) break;
              if (on_token && !on_token(cur_tok)) {
                throw GenerationAborted("aborted by stream callback after live frame");
              }
              continue;
            }
          }
        }

        if (!mtp_active) {
          const auto t0 = std::chrono::steady_clock::now();
          cur_tok = step_decode_m1(cur_tok);
          const double step_ms = ms_since(t0);
          ema_m1_ms = (ema_m1_ms <= 0.0) ? step_ms
                                         : 0.7 * ema_m1_ms + 0.3 * step_ms;
          res.ids.push_back(cur_tok);
          ++res.decode_steps;
          if (cur_tok == kEosId) break;
          if (on_token && !on_token(cur_tok)) {
            throw GenerationAborted("aborted by stream callback during m=1 fallback");
          }
          continue;
        }

        const int anchor = cur_tok;
        const int anchor_pos = cur_pos_;

        // Upload this round's scalar inputs (outside the graph). The graph reads
        // them through device pointers and replays with fresh values.
        *h_pinned_id_ = anchor;
        INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_, sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
        *h_pinned_pos_ = anchor_pos;
        INK_CUDA_CHECK(cudaMemcpyAsync(d_anchor_pos_, h_pinned_pos_,
                                       sizeof(int), cudaMemcpyHostToDevice,
                                       stream_));

        // One captured round: propose -> m=p4_mtp_width_ verify -> device accept
        // -> rollback -> context inject. All variable lengths are device scalars.
        auto run_mtp_round = [&]() {
          mtp_propose_dev();
          mtp_verify_tail_dev();
        };

        const auto t_round = std::chrono::steady_clock::now();
        const uint64_t cap_before = graph_guard_stats_.captures;
        if (tp_enabled_) {
          run_tp_mtp_round();
        } else if (use_cuda_graph_) {
          const uint64_t gen =
              active_logic_gen_.load(std::memory_order_acquire);
          const uint64_t ep =
              active_layout_epoch_.load(std::memory_order_acquire);
          if (!mtp_graph_guard_.is_valid(gen, ep)) {
            if (mtp_round_graph_exec_) {
              INK_CUDA_CHECK(cudaGraphExecDestroy(mtp_round_graph_exec_));
              mtp_round_graph_exec_ = nullptr;
              ++graph_guard_stats_.guard_invalidations;
            }
            if (mtp_round_graph_) {
              INK_CUDA_CHECK(cudaGraphDestroy(mtp_round_graph_));
              mtp_round_graph_ = nullptr;
            }
            INK_CUDA_CHECK(
                cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            run_mtp_round();
            INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &mtp_round_graph_));
            INK_CUDA_CHECK(cudaGraphInstantiate(&mtp_round_graph_exec_,
                                                mtp_round_graph_, nullptr,
                                                nullptr, 0));
            mtp_graph_guard_.mark_captured(gen, ep);
            ++graph_guard_stats_.captures;
          } else {
            ++graph_guard_stats_.replays;
          }
          INK_CUDA_CHECK(cudaGraphLaunch(mtp_round_graph_exec_, stream_));
        } else {
          run_mtp_round();
        }

        INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_mtp_out_, d_out_tokens_,
                                       kMtpBlockSize * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
        INK_CUDA_CHECK(cudaMemcpyAsync(
            h_pinned_mtp_out_ + kMtpBlockSize, d_commit_len_, sizeof(int),
            cudaMemcpyDeviceToHost, stream_));
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        const double round_ms = ms_since(t_round);

        int commit_len = h_pinned_mtp_out_[kMtpBlockSize];
        commit_len = std::max(1, std::min(commit_len, p4_mtp_width_));
        const int n_acc = commit_len - 1;
        const int bonus = h_pinned_mtp_out_[commit_len - 1];
        cur_pos_ = anchor_pos + commit_len;

        ++res.mtp_rounds;
        res.mtp_accepted += n_acc;

        if (adapt) {
          const bool captured_this_round =
              graph_guard_stats_.captures != cap_before;
          const double per_tok = round_ms / static_cast<double>(commit_len);
          if (!captured_this_round) {
            ++mtp_rounds_ema;
            // Gain bank: positive means this round beat target-only decode for
            // the same committed tokens.
            bank_ms += static_cast<double>(commit_len) * ema_m1_ms - round_ms;
            const bool losing = ema_m1_ms > 0.0 &&
                                per_tok > ema_m1_ms * 1.03;
            lose_streak = losing ? lose_streak + 1 : 0;
            // Retire after two consecutive losing steady rounds, or a deep
            // cumulative loss. Two rounds let bursty high-accept code pass.
            if (mtp_rounds_ema >= 2 &&
                (lose_streak >= 2 || bank_ms < -10.0)) {
              mtp_active = false;
              adaptive_fallback = res.mtp_rounds;
            }
          }
        }

        bool hit_eos = false;
        bool cb_stop = false;
        for (int k = 0; k < commit_len; ++k) {
          if (static_cast<int>(res.ids.size()) < max_new_tokens) {
            const int tok = h_pinned_mtp_out_[k];
            res.ids.push_back(tok);
            ++res.decode_steps;
            if (tok == kEosId) {
              hit_eos = true;
              break;
            }
            if (on_token && !on_token(tok)) {
              cb_stop = true;
              break;
            }
          }
        }
        if (ftp_abort_sync_ ? ftp_abort_sync_->sync_check(cb_stop) : cb_stop) {
          INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
          throw GenerationAborted(
              "aborted by stream callback during MTP accept");
        }
        cur_tok = bonus;
        if (hit_eos) break;
      }
      res.mtp_fallback_round = adaptive_fallback;
      INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    res.decode_ms = ms_since(t_dec);

    size_t free_b = 0, total_b = 0;
    INK_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    peak_bytes_ = std::max(peak_bytes_, total_b - free_b);
    res.peak_bytes = peak_bytes_;
  }

  int prefill_for_generate(const std::vector<int>& prompt_ids,
                           int max_new_tokens, bool use_mtp, GenResult& res,
                           const AbortCallback& abort_cb) {
    // Text prefill (m > 8) uses the device-grouped expert GEMMs by default;
    // UMM_INKLING2_GROUPED_TEXT=0 selects the reference token kernels.
    moe_grouped_prefill_ = env_flag("UMM_INKLING2_GROUPED_TEXT", true);
    if (use_mtp && !mw_.loaded) {
      throw std::runtime_error(
          "MTP requested but Engine was created with enable_mtp=false");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before prefill");
    }
    const int m = static_cast<int>(prompt_ids.size());
    if (m <= 0) throw std::invalid_argument("empty prompt_ids");
    if (m + max_new_tokens + kMtpBlockSize > max_seq_) {
      throw std::runtime_error("prompt + max_new_tokens exceeds max_seq");
    }
    ensure_workspace(std::max(m, kMtpBlockSize));

    res = GenResult{};
    res.prefill_tokens = m;
    res.load_ms = load_ms_;

    // Safely offload any live streaming session to L2 Pinned Host RAM before
    // a non-streaming request touches the shared L1 paged KV pool.
    offload_live_visual_session(/*spill_to_l3=*/false);

    // Prefill (with optional Cross-Request PrefixCache hit).
    const auto t_pre = std::chrono::steady_clock::now();
    int cur_tok = 0;
    const PrefixEntry* hit = find_best_prefix(prompt_ids, use_mtp);
    if (hit != nullptr) {
      restore_prefix_entry(*hit, use_mtp);
      res.prefix_cache_hit_tokens = hit->len;
      if (hit->len == m && hit->has_first_tok) {
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = hit->first_gen_tok;
      } else {
        const int rem = m - hit->len;
        cur_tok = prefill_slice(prompt_ids.data() + hit->len, hit->len, rem,
                                use_mtp);
        capture_prefix_entry(prompt_ids, m, use_mtp, /*has_first_tok=*/true,
                             cur_tok);
      }
    } else {
      reset_cache();
      const int split_pos =
          prefix_cache_enabled_ ? find_prefix_split_pos(prompt_ids) : 0;
      if (split_pos >= kKvPrefixMinTokens && split_pos < m) {
        const int split_tok =
            prefill_slice(prompt_ids.data(), 0, split_pos, use_mtp);
        capture_prefix_entry(prompt_ids, split_pos, use_mtp,
                             /*has_first_tok=*/true, split_tok);
        cur_tok = prefill_slice(prompt_ids.data() + split_pos, split_pos,
                                m - split_pos, use_mtp);
        capture_prefix_entry(prompt_ids, m, use_mtp, /*has_first_tok=*/true,
                             cur_tok);
      } else {
        cur_tok = prefill_slice(prompt_ids.data(), 0, m, use_mtp);
        if (prefix_cache_enabled_ && m >= kKvPrefixMinTokens) {
          capture_prefix_entry(prompt_ids, m, use_mtp, /*has_first_tok=*/true,
                               cur_tok);
        }
      }
    }
    res.prefill_ms = ms_since(t_pre);
    return cur_tok;
  }

  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_mtp, const TokenCallback& on_token,
                     const AbortCallback& abort_cb) {
    GenResult res;
    const int cur_tok =
        prefill_for_generate(prompt_ids, max_new_tokens, use_mtp, res, abort_cb);
    run_decode_loop(cur_tok, max_new_tokens, use_mtp, res, on_token, abort_cb);
    return res;
  }

  GenResult generate_with_images(const std::vector<int>& prompt_ids,
                                 const std::vector<ImageInput>& images,
                                 int max_new_tokens, bool use_mtp,
                                 const TokenCallback& on_token,
                                 const AbortCallback& abort_cb) {
    moe_grouped_prefill_ = true;  // multimodal prefill: grouped expert GEMM
    if (images.empty()) {
      return generate(prompt_ids, max_new_tokens, use_mtp, on_token, abort_cb);
    }
    if (use_mtp && !mw_.loaded) {
      throw std::runtime_error(
          "MTP requested but Engine was created with enable_mtp=false");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before vision encode");
    }
    offload_live_visual_session(/*spill_to_l3=*/false);
    const PreparedVision pv = prepare_vision_inputs(prompt_ids, images);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (m <= 0) throw std::invalid_argument("empty prompt_ids");
    if (m + max_new_tokens + kMtpBlockSize > max_seq_) {
      throw std::runtime_error("prompt + max_new_tokens exceeds max_seq");
    }
    ensure_workspace(std::max(m, kMtpBlockSize));

    GenResult res;
    res.prefill_tokens = m;
    res.load_ms = load_ms_;
    res.vision_ms = pv.vision_ms;
    res.vision_tokens = pv.num_vision_tokens;

    const auto t_pre = std::chrono::steady_clock::now();
    reset_cache();
    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, pv.expanded_ids.data(),
                                   m * sizeof(int), cudaMemcpyHostToDevice,
                                   stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    forward_body(m, /*start_pos=*/0, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/use_mtp,
                 /*save_snaps=*/false, /*write_logits=*/false,
                 vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens);
    if (use_mtp) {
      mtp_inject_ctx(/*start_pos=*/0, m);
    }
    INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = m;
    const int cur_tok = *h_pinned_argmax_;
    res.prefill_ms = ms_since(t_pre);

    run_decode_loop(cur_tok, max_new_tokens, use_mtp, res, on_token, abort_cb);
    return res;
  }

  // ---- Wave 133: Streaming Visual KV Memory (PR #1 `visual_shared`) -------

  void ensure_visual_score_buf(size_t count) {
    if (count <= d_vis_scores_cap_) return;
    if (d_vis_scores_) cudaFree(d_vis_scores_);
    INK_CUDA_CHECK(cudaMalloc(&d_vis_scores_, count * sizeof(float)));
    d_vis_scores_cap_ = count;
  }

  void ensure_kv_compact_scratch(int rows) {
    if (rows <= d_kv_compact_cap_) return;
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(d_vis_keep_cols_);
    cf(d_kv_compact_k_);
    cf(d_kv_compact_v_);
    cf(d_kv_compact_k_fp8_);
    cf(d_kv_compact_v_fp8_);
    cf(d_kv_compact_ks_);
    cf(d_kv_compact_vs_);
    INK_CUDA_CHECK(cudaMalloc(&d_vis_keep_cols_,
                              static_cast<size_t>(rows) * sizeof(int32_t)));
    if (!fp8_kv_) {
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_k_,
          static_cast<size_t>(rows) * kKVWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_v_,
          static_cast<size_t>(rows) * kKVWidth * sizeof(dev_bf16)));
    } else {
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_k_fp8_,
          static_cast<size_t>(rows) * kv_width_ * sizeof(uint8_t)));
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_v_fp8_,
          static_cast<size_t>(rows) * kv_width_ * sizeof(uint8_t)));
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_ks_,
          static_cast<size_t>(rows) * kv_heads_ * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &d_kv_compact_vs_,
          static_cast<size_t>(rows) * kv_heads_ * sizeof(float)));
      if (enable_mtp_) {
        INK_CUDA_CHECK(cudaMalloc(
            &d_kv_compact_k_,
            static_cast<size_t>(rows) * kKVWidth * sizeof(dev_bf16)));
      }
    }
    d_kv_compact_cap_ = rows;
  }

  void snapshot_live_kv_into(PrefixEntry& e, int len, bool save_mtp = false,
                             bool to_host = false) {
    e.release();
    e.token_ids.clear();
    e.l3_file.clear();
    e.len = len;
    e.fp8_kv = fp8_kv_;
    e.has_mtp = save_mtp && enable_mtp_ && mw_.loaded;
    e.host_pinned = to_host;
    e.has_first_tok = false;
    e.first_gen_tok = 0;
    e.total_bytes = 0;

    const cudaMemcpyKind copy_kind =
        to_host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    auto alloc_buf = [to_host, &e](auto** ptr, size_t bytes) {
      if (to_host) {
        INK_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(ptr), bytes));
      } else {
        INK_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(ptr), bytes));
      }
      e.total_bytes += bytes;
    };

    const int n_blocks_seq = (len + kKvBlockSize - 1) / kKvBlockSize;
    size_t page_off = 0;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      e.slot_saved_page_off[s] = page_off;
      const int nb = std::min(kv_layout_.slot_blocks[s], n_blocks_seq);
      e.slot_saved_blocks[s] = nb;
      page_off += static_cast<size_t>(nb);
    }
    e.total_saved_pages = page_off;

    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    if (!fp8_kv_) {
      alloc_buf(&e.k_pages, e.total_saved_pages * page_elems * sizeof(dev_bf16));
      alloc_buf(&e.v_pages, e.total_saved_pages * page_elems * sizeof(dev_bf16));
    } else {
      alloc_buf(&e.k_pages_fp8,
                e.total_saved_pages * page_elems * sizeof(uint8_t));
      alloc_buf(&e.v_pages_fp8,
                e.total_saved_pages * page_elems * sizeof(uint8_t));
      alloc_buf(&e.k_scales,
                e.total_saved_pages * page_sc_elems * sizeof(float));
      alloc_buf(&e.v_scales,
                e.total_saved_pages * page_sc_elems * sizeof(float));
    }

    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = e.slot_saved_blocks[s];
      const int32_t* bt =
          h_block_table_.data() +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      int b = 0;
      while (b < nb) {
        const int32_t p0 = bt[b];
        int run = 1;
        while (b + run < nb && bt[b + run] == p0 + run) ++run;
        const size_t dst_p = e.slot_saved_page_off[s] + b;
        if (!fp8_kv_) {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(dev_bf16);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_pages + dst_p * page_elems,
              k_pool_ + static_cast<size_t>(p0) * page_elems, bytes, copy_kind,
              stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.v_pages + dst_p * page_elems,
              v_pool_ + static_cast<size_t>(p0) * page_elems, bytes, copy_kind,
              stream_));
        } else {
          const size_t bytes =
              static_cast<size_t>(run) * page_elems * sizeof(uint8_t);
          const size_t sc_bytes =
              static_cast<size_t>(run) * page_sc_elems * sizeof(float);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_pages_fp8 + dst_p * page_elems,
              k_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bytes,
              copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_pool_fp8_ ? (e.v_pages_fp8 + dst_p * page_elems) : nullptr,
              v_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bytes,
              copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.k_scales + dst_p * page_sc_elems,
              k_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sc_bytes,
              copy_kind, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              e.v_scales + dst_p * page_sc_elems,
              v_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sc_bytes,
              copy_kind, stream_));
        }
        b += run;
      }
    }

    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    alloc_buf(&e.conv_k, ck_bytes);
    alloc_buf(&e.conv_v, ck_bytes);
    alloc_buf(&e.conv_attn, ca_bytes);
    alloc_buf(&e.conv_mlp, ca_bytes);
    INK_CUDA_CHECK(
        cudaMemcpyAsync(e.conv_k, conv_k_, ck_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(e.conv_v, conv_v_, ck_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(e.conv_attn, conv_attn_, ca_bytes, copy_kind, stream_));
    INK_CUDA_CHECK(
        cudaMemcpyAsync(e.conv_mlp, conv_mlp_, ca_bytes, copy_kind, stream_));
    if (e.has_mtp && dflash2_.w.loaded) {
      e.has_dflash2 = true;
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      alloc_buf(&e.df2_ctx_k, df_bytes);
      alloc_buf(&e.df2_ctx_v, df_bytes);
      INK_CUDA_CHECK(cudaMemcpyAsync(e.df2_ctx_k, dflash2_.ctx_k, df_bytes,
                                     copy_kind, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(e.df2_ctx_v, dflash2_.ctx_v, df_bytes,
                                     copy_kind, stream_));
    } else if (e.has_mtp) {
      size_t m_tot = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        e.mtp_saved_pos[i] = std::min(len, mtp_kv_cap_[i]);
        m_tot += static_cast<size_t>(e.mtp_saved_pos[i]);
      }
      alloc_buf(&e.mtp_ctx_k, m_tot * kKVWidth * sizeof(dev_bf16));
      alloc_buf(&e.mtp_ctx_v, m_tot * kKVWidth * sizeof(dev_bf16));
      alloc_buf(&e.mtp_f_rnn, kHidden * sizeof(dev_bf16));
      size_t dst_off = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(e.mtp_saved_pos[i]) * kKVWidth * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            e.mtp_ctx_k + dst_off * kKVWidth,
            mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth, bytes, copy_kind,
            stream_));
        INK_CUDA_CHECK(cudaMemcpyAsync(
            e.mtp_ctx_v + dst_off * kKVWidth,
            mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth, bytes, copy_kind,
            stream_));
        dst_off += static_cast<size_t>(e.mtp_saved_pos[i]);
      }
      INK_CUDA_CHECK(cudaMemcpyAsync(e.mtp_f_rnn, mtp_f_rnn_,
                                     kHidden * sizeof(dev_bf16), copy_kind,
                                     stream_));
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  static std::string sanitize_l3_name(const std::string& sid, int rank) {
    std::string safe;
    safe.reserve(sid.size() + 16);
    for (char c : sid) {
      if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '-' || c == '_') {
        safe.push_back(c);
      } else {
        safe.push_back('_');
      }
    }
    if (safe.empty()) safe = "session";
    return safe + "_r" + std::to_string(rank) + ".kvbin";
  }

  bool spill_prefix_to_l3(PrefixEntry& e, const std::string& session_id) {
    const char* dir_env = std::getenv("UMM_KV_OFFLOAD_DIR");
    const std::string dir =
        (dir_env && *dir_env) ? std::string(dir_env) : "/tmp/umminfer_kv_l3";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !e.host_pinned || e.len <= 0) return false;
    const std::string path =
        dir + "/" + sanitize_l3_name(session_id, ftp_rank_);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    auto wr = [&](const void* p, size_t n) {
      ofs.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    };
    if (!e.fp8_kv) {
      const size_t pb = e.total_saved_pages * page_elems * sizeof(dev_bf16);
      wr(e.k_pages, pb);
      wr(e.v_pages, pb);
    } else {
      const size_t pb = e.total_saved_pages * page_elems * sizeof(uint8_t);
      const size_t sb = e.total_saved_pages * page_sc_elems * sizeof(float);
      wr(e.k_pages_fp8, pb);
      wr(e.v_pages_fp8, pb);
      wr(e.k_scales, sb);
      wr(e.v_scales, sb);
    }
    wr(e.conv_k, ck_bytes);
    wr(e.conv_v, ck_bytes);
    wr(e.conv_attn, ca_bytes);
    wr(e.conv_mlp, ca_bytes);
    if (e.has_dflash2) {
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      wr(e.df2_ctx_k, df_bytes);
      wr(e.df2_ctx_v, df_bytes);
    } else if (e.has_mtp) {
      size_t m_tot = 0;
      for (int i = 0; i < kMtpLayers; ++i) m_tot += e.mtp_saved_pos[i];
      const size_t mb = m_tot * kKVWidth * sizeof(dev_bf16);
      wr(e.mtp_ctx_k, mb);
      wr(e.mtp_ctx_v, mb);
      wr(e.mtp_f_rnn, kHidden * sizeof(dev_bf16));
    }
    ofs.flush();
    if (!ofs.good()) return false;
    const size_t saved_bytes = e.total_bytes;
    const bool saved_df2 = e.has_dflash2;
    e.release();
    e.has_dflash2 = saved_df2;
    e.total_bytes = saved_bytes;
    e.l3_file = path;
    return true;
  }

  bool reload_prefix_from_l3(PrefixEntry& e) {
    if (e.l3_file.empty()) return false;
    std::ifstream ifs(e.l3_file, std::ios::binary);
    if (!ifs) return false;
    e.host_pinned = true;
    auto alloc_host = [](auto** ptr, size_t bytes) {
      INK_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(ptr), bytes));
    };
    auto rd = [&](void* p, size_t n) {
      ifs.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
    };
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    if (!e.fp8_kv) {
      const size_t pb = e.total_saved_pages * page_elems * sizeof(dev_bf16);
      alloc_host(&e.k_pages, pb);
      alloc_host(&e.v_pages, pb);
      rd(e.k_pages, pb);
      rd(e.v_pages, pb);
    } else {
      const size_t pb = e.total_saved_pages * page_elems * sizeof(uint8_t);
      const size_t sb = e.total_saved_pages * page_sc_elems * sizeof(float);
      alloc_host(&e.k_pages_fp8, pb);
      alloc_host(&e.v_pages_fp8, pb);
      alloc_host(&e.k_scales, sb);
      alloc_host(&e.v_scales, sb);
      rd(e.k_pages_fp8, pb);
      rd(e.v_pages_fp8, pb);
      rd(e.k_scales, sb);
      rd(e.v_scales, sb);
    }
    alloc_host(&e.conv_k, ck_bytes);
    alloc_host(&e.conv_v, ck_bytes);
    alloc_host(&e.conv_attn, ca_bytes);
    alloc_host(&e.conv_mlp, ca_bytes);
    rd(e.conv_k, ck_bytes);
    rd(e.conv_v, ck_bytes);
    rd(e.conv_attn, ca_bytes);
    rd(e.conv_mlp, ca_bytes);
    if (e.has_dflash2) {
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      alloc_host(&e.df2_ctx_k, df_bytes);
      alloc_host(&e.df2_ctx_v, df_bytes);
      rd(e.df2_ctx_k, df_bytes);
      rd(e.df2_ctx_v, df_bytes);
    } else if (e.has_mtp) {
      size_t m_tot = 0;
      for (int i = 0; i < kMtpLayers; ++i) m_tot += e.mtp_saved_pos[i];
      const size_t mb = m_tot * kKVWidth * sizeof(dev_bf16);
      alloc_host(&e.mtp_ctx_k, mb);
      alloc_host(&e.mtp_ctx_v, mb);
      alloc_host(&e.mtp_f_rnn, kHidden * sizeof(dev_bf16));
      rd(e.mtp_ctx_k, mb);
      rd(e.mtp_ctx_v, mb);
      rd(e.mtp_f_rnn, kHidden * sizeof(dev_bf16));
    }
    return ifs.good();
  }

  // Offload the currently live L1 HBM3 streaming session into L2 Pinned Host
  // RAM (and optionally L3 NVMe) so another session or HTTP request can use L1.
  void offload_live_visual_session(bool spill_to_l3 = false) {
    if (live_visual_session_id_.empty()) return;
    auto it = visual_sessions_.find(live_visual_session_id_);
    if (it != visual_sessions_.end() && cur_pos_ > 0) {
      auto& sess = it->second;
      const auto t0 = std::chrono::steady_clock::now();
      snapshot_live_kv_into(sess.snapshot, cur_pos_, sess.track_mtp,
                            /*to_host=*/true);
      sess.live_len = cur_pos_;
      sess.stats.offload_bytes = sess.snapshot.total_bytes;
      if (spill_to_l3 && spill_prefix_to_l3(sess.snapshot, live_visual_session_id_)) {
        sess.stats.resident_tier = "L3_NVME";
      } else {
        sess.stats.resident_tier = "L2_HOST_RAM";
      }
      sess.stats.last_offload_ms = ms_since(t0);
    }
    live_visual_session_id_.clear();
  }

  // Ensure `session_id` is resident in L1 HBM3 (0 ms zero-copy hit if already
  // live; otherwise DMA-offloads any other live session to L2 Host RAM and
  // DMA-reloads this session from L2/L3 back to L1 HBM3).
  void ensure_visual_session_resident(const std::string& session_id,
                                      bool need_mtp) {
    auto& sess = visual_sessions_.at(session_id);
    if (live_visual_session_id_ == session_id && cur_pos_ == sess.live_len) {
      sess.stats.resident_tier = "L1_HBM3";
      sess.stats.last_reload_ms = 0.0;
      return;
    }
    offload_live_visual_session(/*spill_to_l3=*/false);
    const auto t0 = std::chrono::steady_clock::now();
    if (!sess.snapshot.l3_file.empty() &&
        sess.snapshot.k_pages == nullptr &&
        sess.snapshot.k_pages_fp8 == nullptr) {
      if (!reload_prefix_from_l3(sess.snapshot)) {
        throw std::runtime_error("failed to reload L3 NVMe KV for session " +
                                 session_id);
      }
    }
    restore_prefix_entry(sess.snapshot, need_mtp && sess.snapshot.has_mtp);
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    live_visual_session_id_ = session_id;
    sess.live_len = cur_pos_;
    sess.stats.resident_tier = "L1_HBM3";
    sess.stats.last_reload_ms = ms_since(t0);
  }

  void compact_live_kv_with_keep_cols(const std::vector<int32_t>& keep_cols,
                                      int old_len, bool compact_mtp) {
    const int keep_count = static_cast<int>(keep_cols.size());
    ensure_kv_compact_scratch(std::max(keep_count, kSwaWindow));
    INK_CUDA_CHECK(cudaMemcpyAsync(
        d_vis_keep_cols_, keep_cols.data(),
        static_cast<size_t>(keep_count) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_));

    // Compact all 8 full-attention slots identically (shared_all=true).
    for (int j = 0; j < 8; ++j) {
      const int slot = 5 + 6 * j;
      const int32_t* slot_bt =
          d_block_table_ +
          static_cast<size_t>(slot) * kv_layout_.block_table_stride;
      if (!fp8_kv_) {
        launch_kv_compact_full_slot(k_pool_, v_pool_, slot_bt,
                                    d_vis_keep_cols_, keep_count, kv_width_,
                                    d_kv_compact_k_, d_kv_compact_v_, stream_);
      } else {
        launch_kv_compact_full_slot_fp8(
            k_pool_fp8_, k_scale_pool_, v_pool_fp8_, v_scale_pool_, slot_bt,
            d_vis_keep_cols_, keep_count, kv_heads_, kHeadDim,
            d_kv_compact_k_fp8_, d_kv_compact_ks_, d_kv_compact_v_fp8_,
            d_kv_compact_vs_, stream_);
      }
    }

    // Re-index all 40 SWA circular ring slots to stay aligned with new_len.
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      if (is_full_slot(s)) continue;
      const int32_t* slot_bt =
          d_block_table_ +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      const int rmask = kv_layout_.slot_mask[s];
      if (!fp8_kv_) {
        launch_kv_realign_swa_slot(k_pool_, v_pool_, slot_bt, old_len,
                                   keep_count, kSwaWindow, rmask, kv_width_,
                                   d_kv_compact_k_, d_kv_compact_v_, stream_);
      } else {
        launch_kv_realign_swa_slot_fp8(
            k_pool_fp8_, k_scale_pool_, v_pool_fp8_, v_scale_pool_, slot_bt,
            old_len, keep_count, kSwaWindow, rmask, kv_heads_, kHeadDim,
            d_kv_compact_k_fp8_, d_kv_compact_ks_, d_kv_compact_v_fp8_,
            d_kv_compact_vs_, stream_);
      }
    }

    // Wave 134: Compact/realign MTP 3-layer ctx KV (or DFlash2 5-layer SWA ring)
    // so stream_visual_query stays aligned over compacted visual memory!
    if (compact_mtp && enable_mtp_) {
      if (dflash2_.w.loaded) {
        ensure_kv_compact_scratch(std::max(keep_count, dflash2::kWindow));
        const int kv_w = dflash2_.w.kv_width_loc;
        for (int i = 0; i < dflash2::kLayers; ++i) {
          dev_bf16* ck_ring =
              dflash2_.ctx_k + static_cast<size_t>(i) * dflash2::kWindow * kv_w;
          dev_bf16* cv_ring =
              dflash2_.ctx_v + static_cast<size_t>(i) * dflash2::kWindow * kv_w;
          launch_flat_kv_realign_swa_bf16(ck_ring, old_len, keep_count,
                                          dflash2::kWindow,
                                          dflash2::kWindow - 1, kv_w,
                                          d_kv_compact_k_, stream_);
          launch_flat_kv_realign_swa_bf16(cv_ring, old_len, keep_count,
                                          dflash2::kWindow,
                                          dflash2::kWindow - 1, kv_w,
                                          d_kv_compact_k_, stream_);
        }
        mtp_ctx_len_ = keep_count;
        if (d_mtp_ctx_len_ != nullptr) {
          INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                         sizeof(int), cudaMemcpyHostToDevice,
                                         stream_));
        }
      } else if (mw_.loaded) {
        for (int i = 0; i < kMtpLayers; ++i) {
          dev_bf16* ck_base = mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth;
          dev_bf16* cv_base = mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth;
          if (mtp_kv_mask_[i] == 0) {
            launch_flat_kv_compact_bf16(ck_base, d_vis_keep_cols_, keep_count,
                                        kKVWidth, d_kv_compact_k_, stream_);
            launch_flat_kv_compact_bf16(cv_base, d_vis_keep_cols_, keep_count,
                                        kKVWidth, d_kv_compact_k_, stream_);
          } else {
            launch_flat_kv_realign_swa_bf16(ck_base, old_len, keep_count,
                                            kSwaWindow, mtp_kv_mask_[i], kKVWidth,
                                            d_kv_compact_k_, stream_);
            launch_flat_kv_realign_swa_bf16(cv_base, old_len, keep_count,
                                            kSwaWindow, mtp_kv_mask_[i], kKVWidth,
                                            d_kv_compact_k_, stream_);
          }
        }
        mtp_ctx_len_ = keep_count;
        if (d_mtp_ctx_len_ != nullptr) {
          INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                         sizeof(int), cudaMemcpyHostToDevice,
                                         stream_));
        }
      }
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = keep_count;
  }

  Engine::StreamVisualMemoryStats stream_visual_reset(
      const std::string& session_id, const std::vector<int>& system_prefix_ids,
      const Engine::StreamVisualMemoryConfig& cfg) {
    if (session_id.empty()) {
      throw std::invalid_argument("stream_visual_reset: empty session_id");
    }
    const int p_len = static_cast<int>(system_prefix_ids.size());
    if (p_len <= 0) {
      throw std::invalid_argument(
          "stream_visual_reset: system_prefix_ids must be non-empty");
    }
    // Leave at least 512 tokens headroom for user query + decode inside max_seq_.
    const int max_budget = std::max(p_len + 256, max_seq_ - 768);
    const int budget = std::min(cfg.budget_tokens, max_budget);
    if (p_len >= budget) {
      throw std::runtime_error(
          "stream_visual_reset: system prefix exceeds streaming budget");
    }

    StreamVisualSession sess;
    sess.cfg = cfg;
    sess.cfg.budget_tokens = budget;
    kv_cache::VisualSharedConfig vcfg;
    vcfg.algo = kv_cache::StreamingKvAlgo::kVisualShared;
    vcfg.num_full_layers = 8;
    vcfg.num_kv_heads = kKVHeads;
    vcfg.visual_token_id = kImageTokenId;
    vcfg.budget_tokens = budget;
    vcfg.recent_window =
        std::min(cfg.recent_window, std::max(64, (budget - p_len) / 2));
    vcfg.min_recent_visual_chunks = std::max(0, cfg.min_recent_visual_chunks);
    vcfg.prefix_tokens = p_len;
    vcfg.nonvis_scale = cfg.nonvis_scale;
    vcfg.sink_tokens = cfg.sink_tokens;
    vcfg.shared_all = true;  // All 8 full-attention slots share unified length
    vcfg.gate_pow = cfg.gate_pow;
    vcfg.vnorm_pow = cfg.vnorm_pow;
    vcfg.snorm_pow = cfg.snorm_pow;
    vcfg.facl.assign(8, 1);  // Uniform factor=1 across all 8 full slots
    sess.ctrl = std::make_unique<kv_cache::VisualSharedKvController>(vcfg);

    const bool track_mtp = enable_mtp_ && mw_.loaded;
    moe_grouped_prefill_ = env_flag("UMM_INKLING2_GROUPED_TEXT", true);
    if (!live_visual_session_id_.empty() &&
        live_visual_session_id_ != session_id) {
      offload_live_visual_session(/*spill_to_l3=*/false);
    }
    reset_cache();
    ensure_workspace(std::max(p_len, kMtpBlockSize));
    const auto t0 = std::chrono::steady_clock::now();
    (void)prefill_slice(system_prefix_ids.data(), 0, p_len, track_mtp);
    const double pre_ms = ms_since(t0);
    live_visual_session_id_ = session_id;
    sess.live_len = p_len;
    sess.track_mtp = track_mtp;

    sess.stats.session_id = session_id;
    sess.stats.frames_ingested = 0;
    sess.stats.cur_tokens = p_len;
    sess.stats.prefix_tokens = p_len;
    sess.stats.budget_tokens = budget;
    sess.stats.last_prefill_ms = pre_ms;
    sess.stats.committed_turns = 0;
    sess.stats.resident_tier = "L1_HBM3";
    sess.stats.offload_bytes = 0;
    sess.stats.last_offload_ms = 0.0;
    sess.stats.last_reload_ms = 0.0;

    auto ret = sess.stats;
    if (visual_sessions_.find(session_id) == visual_sessions_.end() &&
        visual_sessions_.size() >= 32) {
      for (auto ev_it = visual_sessions_.begin();
           ev_it != visual_sessions_.end(); ++ev_it) {
        if (ev_it->first != live_visual_session_id_) {
          if (!ev_it->second.snapshot.l3_file.empty()) {
            std::error_code ec;
            std::filesystem::remove(ev_it->second.snapshot.l3_file, ec);
          }
          visual_sessions_.erase(ev_it);
          break;
        }
      }
    }
    visual_sessions_[session_id] = std::move(sess);
    return ret;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_frame(
      const std::string& session_id, const std::vector<int>& frame_token_ids,
      const ImageInput& frame_image) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_frame: unknown session " +
                               session_id);
    }
    clear_pending_live_frame(session_id);
    StreamVisualSession& sess = it->second;
    moe_grouped_prefill_ = true;

    const std::vector<ImageInput> imgs{frame_image};
    std::vector<int> eff_frame_ids;
    const std::vector<int>* frame_ids_ptr = &frame_token_ids;
    if (!sess.pending_closing_ids.empty()) {
      eff_frame_ids = sess.pending_closing_ids;
      eff_frame_ids.insert(eff_frame_ids.end(), frame_token_ids.begin(),
                           frame_token_ids.end());
      sess.pending_closing_ids.clear();
      frame_ids_ptr = &eff_frame_ids;
    }
    const PreparedVision pv = prepare_vision_inputs(*frame_ids_ptr, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (m <= 0) {
      throw std::invalid_argument("empty frame_token_ids");
    }

    // Ensure session is resident in L1 HBM3 (0 ms zero-copy hit if already live;
    // otherwise offloads any other live session to L2 Host RAM and DMA-reloads).
    const bool track_mtp = enable_mtp_ && mw_.loaded && sess.track_mtp;
    ensure_visual_session_resident(session_id, track_mtp);

    // Guard hard max_seq_ ceiling: if cur_pos_ + m exceeds max_seq_ - 64,
    // keep the newest prefix+tail within bounds before appending.
    if (cur_pos_ + m + 32 > max_seq_) {
      throw std::runtime_error(
          "stream_visual_append_frame: frame exceeds max_seq headroom");
    }

    ensure_workspace(std::max(m, kMtpBlockSize));
    const int start_pos = cur_pos_;
    const int store_len_before = sess.ctrl->store_len(0);
    const int nprev = sess.ctrl->begin_chunk(pv.expanded_ids);
    const int prev_start = sess.cfg.budget_tokens > 0
                               ? (sess.stats.prefix_tokens + store_len_before)
                               : 0;

    VisualScoreTap tap;
    const bool need_scores =
        (nprev > 0) &&
        (sess.cfg.budget_tokens <= 8192 ||
         cur_pos_ + m + 4096 >= sess.cfg.budget_tokens);
    tap.active = need_scores;
    tap.prev_start = prev_start;
    tap.nprev = nprev;
    tap.sample_queries = std::max(1, sess.cfg.sample_queries);
    tap.snorm_pow = sess.cfg.snorm_pow;
    tap.gate_pow = sess.cfg.gate_pow;

    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = start_pos + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, pv.expanded_ids.data(),
                                   m * sizeof(int), cudaMemcpyHostToDevice,
                                   stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    const auto t_pre0 = std::chrono::steady_clock::now();
    visual_tap_ = &tap;
    try {
      forward_body(m, start_pos, /*d_pos_scalar=*/nullptr,
                   /*keep_all_logits=*/false, /*capture_taps=*/track_mtp,
                   /*save_snaps=*/false, /*write_logits=*/false,
                   vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens);
      if (track_mtp) {
        mtp_inject_ctx(start_pos, m);
      }
    } catch (...) {
      visual_tap_ = nullptr;
      throw;
    }
    visual_tap_ = nullptr;
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const double prefill_ms = ms_since(t_pre0);
    cur_pos_ = start_pos + m;

    // Feed GPU later-use attention scores into PR #1 VisualSharedKvController.
    const auto t_cmp0 = std::chrono::steady_clock::now();
    double ent_sum = 0.0;
    int ent_cnt = 0;
    if (nprev > 0) {
      for (int j = 0; j < 8; ++j) {
        if (!tap.slot_scores[j].empty()) {
          sess.ctrl->accumulate_later_use_kv(j, nprev,
                                             tap.slot_scores[j].data());
          ent_sum += kv_cache::score_entropy_mass(tap.slot_scores[j].data(),
                                                  kKVHeads, nprev);
          ++ent_cnt;
        }
      }
    }

    // Compute exact per-head ||V||_2 norms for leaving tokens when vnorm_pow > 0.
    // Leaving tokens start at logical pos = prefix_tokens + store_len_before.
    const int nf_exact = sess.ctrl->peek_leaving_count();
    std::vector<std::vector<float>> leaving_vnorms;
    if (sess.cfg.vnorm_pow > 0.0f && nf_exact > 0) {
      const int v_count = std::min(nf_exact, cur_pos_ - prev_start);
      if (v_count > 0) {
        leaving_vnorms.resize(8);
        const size_t n_vn = static_cast<size_t>(kv_heads_) * v_count;
        ensure_visual_score_buf(n_vn);
        for (int j = 0; j < 8; ++j) {
          const int slot = 5 + 6 * j;
          const int32_t* slot_bt =
              d_block_table_ +
              static_cast<size_t>(slot) * kv_layout_.block_table_stride;
          if (!fp8_kv_) {
            launch_visual_shared_vnorms(v_pool_, slot_bt, kv_heads_, kHeadDim,
                                        prev_start, v_count, d_vis_scores_,
                                        stream_);
          } else {
            launch_visual_shared_vnorms_fp8(v_pool_fp8_, v_scale_pool_,
                                            slot_bt, kv_heads_, kHeadDim,
                                            prev_start, v_count, d_vis_scores_,
                                            stream_);
          }
          leaving_vnorms[j].resize(n_vn);
          INK_CUDA_CHECK(cudaMemcpyAsync(leaving_vnorms[j].data(),
                                         d_vis_scores_, n_vn * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream_));
        }
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }
    }

    const auto plans = sess.ctrl->step_evict(
        leaving_vnorms.empty() ? nullptr : &leaving_vnorms);

    // Physical GPU KV compaction whenever visual_shared evicts/reorders slots.
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int keep_count = static_cast<int>(keep_cols.size());
      const int old_len = cur_pos_;
      compact_live_kv_with_keep_cols(keep_cols, old_len, track_mtp);
      sess.stats.compactions += 1;
      sess.stats.evicted_tokens += std::max(0, old_len - keep_count);
    }
    const double compact_ms = ms_since(t_cmp0);

    sess.live_len = cur_pos_;
    live_visual_session_id_ = session_id;

    sess.stats.frames_ingested += 1;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
    sess.stats.last_vision_ms = pv.vision_ms;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.last_compact_ms = compact_ms;
    sess.stats.last_entropy_mass = ent_cnt > 0 ? (ent_sum / ent_cnt) : 0.0;
    sess.stats.resident_tier = "L1_HBM3";
    return sess.stats;
  }

  // Append arbitrary non-visual tokens (text, voice transcripts, tool results,
  // documents) directly into the unified live 1M KV stream (0 image overhead).
  Engine::StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_text: unknown session " +
                               session_id);
    }
    if (text_token_ids.empty()) return it->second.stats;
    StreamVisualSession& sess = it->second;
    const bool track_mtp = enable_mtp_ && mw_.loaded && sess.track_mtp;
    ensure_visual_session_resident(session_id, track_mtp);

    const int m = static_cast<int>(text_token_ids.size());
    if (cur_pos_ + m + 64 > max_seq_) {
      throw std::runtime_error(
          "stream_visual_append_text: tokens exceed max_seq headroom");
    }
    moe_grouped_prefill_ = env_flag("UMM_INKLING2_GROUPED_TEXT", true);
    ensure_workspace(std::max(m, kMtpBlockSize));
    const auto t0 = std::chrono::steady_clock::now();
    (void)prefill_slice(text_token_ids.data(), cur_pos_, m, track_mtp);
    const double prefill_ms = ms_since(t0);

    (void)sess.ctrl->begin_chunk(text_token_ids, /*pin=*/true);
    const auto plans = sess.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = cur_pos_;
      compact_live_kv_with_keep_cols(keep_cols, old_len, track_mtp);
      sess.stats.compactions += 1;
      sess.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    sess.live_len = cur_pos_;
    live_visual_session_id_ = session_id;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.resident_tier = "L1_HBM3";
    return sess.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3 = false) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_offload: unknown session " +
                               session_id);
    }
    auto& sess = it->second;
    if (live_visual_session_id_ == session_id) {
      offload_live_visual_session(spill_to_l3);
    } else if (spill_to_l3 && sess.snapshot.host_pinned &&
               sess.snapshot.l3_file.empty()) {
      const auto t0 = std::chrono::steady_clock::now();
      if (spill_prefix_to_l3(sess.snapshot, session_id)) {
        sess.stats.resident_tier = "L3_NVME";
        sess.stats.last_offload_ms = ms_since(t0);
      }
    }
    return sess.stats;
  }

  bool prefill_for_visual_query(const std::string& session_id,
                                const std::vector<int>& query_token_ids,
                                int& max_new_tokens, bool use_mtp,
                                GenResult& res, int& first_tok_out,
                                const AbortCallback& abort_cb,
                                bool commit_to_stream = false,
                                const ImageInput* attached_image = nullptr,
                                std::vector<int>* expanded_q_out = nullptr) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_query: unknown session " +
                               session_id);
    }
    if (query_token_ids.empty()) {
      throw std::invalid_argument("stream_visual_query: empty query_token_ids");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before stream_visual_query");
    }
    clear_pending_live_frame(session_id);
    StreamVisualSession& sess = it->second;
    moe_grouped_prefill_ =
        (attached_image != nullptr) ? true
                                    : env_flag("UMM_INKLING2_GROUPED_TEXT", true);
    const bool run_mtp =
        use_mtp && enable_mtp_ && mw_.loaded && sess.track_mtp;

    ensure_visual_session_resident(session_id, run_mtp);
    if (!commit_to_stream) {
      // Ephemeral query: preserve clean pre-query KV in L2 Host RAM so the
      // next request can restore cleanly without keeping temporary query KV.
      if (sess.snapshot.len != sess.live_len) {
        snapshot_live_kv_into(sess.snapshot, cur_pos_, sess.track_mtp,
                              /*to_host=*/true);
        sess.stats.offload_bytes = sess.snapshot.total_bytes;
      }
      live_visual_session_id_.clear();
    }

    std::vector<int> eff_in;
    const std::vector<int>* in_ptr = &query_token_ids;
    if (!sess.pending_closing_ids.empty()) {
      eff_in = sess.pending_closing_ids;
      eff_in.insert(eff_in.end(), query_token_ids.begin(),
                    query_token_ids.end());
      if (commit_to_stream) sess.pending_closing_ids.clear();
      in_ptr = &eff_in;
    }

    PreparedVision pv;
    const std::vector<int>* prefill_ids = in_ptr;
    if (attached_image != nullptr) {
      const std::vector<ImageInput> imgs{*attached_image};
      pv = prepare_vision_inputs(*in_ptr, imgs);
      prefill_ids = &pv.expanded_ids;
    }
    if (expanded_q_out != nullptr) {
      *expanded_q_out = *prefill_ids;
    }

    const int base_len = cur_pos_;
    const int q_len = static_cast<int>(prefill_ids->size());
    if (base_len + q_len + max_new_tokens + kMtpBlockSize > max_seq_) {
      const int avail =
          std::max(1, max_seq_ - base_len - q_len - kMtpBlockSize);
      max_new_tokens = std::min(max_new_tokens, avail);
    }
    ensure_workspace(std::max(q_len, kMtpBlockSize));

    res = GenResult{};
    res.prefill_tokens = q_len;
    res.prefix_cache_hit_tokens = base_len;
    res.load_ms = load_ms_;

    const auto t_pre = std::chrono::steady_clock::now();
    try {
      if (attached_image != nullptr) {
        std::vector<int> pos_h(q_len);
        for (int i = 0; i < q_len; ++i) pos_h[i] = base_len + i;
        INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, prefill_ids->data(),
                                       q_len * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
        INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(),
                                       q_len * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
        forward_body(q_len, base_len, /*d_pos_scalar=*/nullptr,
                     /*keep_all_logits=*/false, /*capture_taps=*/run_mtp,
                     /*save_snaps=*/false, /*write_logits=*/false,
                     vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens,
                     &abort_cb);
        if (run_mtp) mtp_inject_ctx(base_len, q_len);
        INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_pos_ = base_len + q_len;
        first_tok_out = *h_pinned_argmax_;
        res.prefill_ms = ms_since(t_pre);
        sess.stats.frames_ingested += 1;
        sess.stats.last_vision_ms = pv.vision_ms;
        sess.stats.last_prefill_ms = res.prefill_ms;
      } else {
        first_tok_out =
            prefill_slice(prefill_ids->data(), base_len, q_len, run_mtp,
                          &abort_cb);
        res.prefill_ms = ms_since(t_pre);
      }
    } catch (const GenerationAborted&) {
      if (commit_to_stream) {
        rollback_visual_turn_to_live_len(session_id, run_mtp);
      }
      throw;
    }
    return run_mtp;
  }

  static bool is_degenerate_repetition(const std::vector<int>& ids) {
    if (ids.size() < 4) return false;
    int run = 1;
    int max_run = 1;
    for (size_t i = 1; i < ids.size(); ++i) {
      if (ids[i] == ids[i - 1]) {
        if (++run > max_run) max_run = run;
      } else {
        run = 1;
      }
    }
    return max_run >= 4;
  }

  // Wave 140: Mid-decode live video frame injection on single-GPU path.
  // Appends the last emitted un-forwarded token + <|end_message|> + new frame
  // tokens directly onto cur_pos_ with ZERO re-prefill, syncs DFlash2/MTP KV,
  // and returns the next continuation token from the updated KV logits.
  bool inject_live_frame_mid_decode(const std::string& session_id, int cur_tok,
                                    const PendingLiveVisualFrame& live_f,
                                    bool run_mtp, int& next_tok_out) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) return false;
    StreamVisualSession& sess = it->second;
    std::vector<int> bridge_ids;
    bridge_ids.reserve(live_f.frame_token_ids.size() + 4);
    constexpr int kKvModelId = 200001;  // <|message_model|>
    if (cur_tok >= 0 && cur_tok != kEosId && cur_tok != kKvEndMessageId &&
        cur_tok != kKvModelId) {
      bridge_ids.push_back(cur_tok);
      bridge_ids.push_back(kKvEndMessageId);
    } else if (cur_tok != kKvModelId) {
      bridge_ids.push_back(kKvEndMessageId);
    }
    bridge_ids.insert(bridge_ids.end(), live_f.frame_token_ids.begin(),
                      live_f.frame_token_ids.end());

    const std::vector<ImageInput> imgs{live_f.image};
    const auto pv = prepare_vision_inputs(bridge_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (cur_pos_ + m + 32 > max_seq_) return false;

    const auto t0 = std::chrono::steady_clock::now();
    moe_grouped_prefill_ = true;
    ensure_workspace(std::max(m, kMtpBlockSize));
    const int start_pos = cur_pos_;
    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = start_pos + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, pv.expanded_ids.data(),
                                   m * sizeof(int), cudaMemcpyHostToDevice,
                                   stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    forward_body(m, start_pos, nullptr, false, run_mtp, false, false,
                 vision_embeds_dev_, vision_pos_dev_, pv.num_vision_tokens);
    if (run_mtp) mtp_inject_ctx(start_pos, m);
    INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = start_pos + m;
    const double prefill_ms = ms_since(t0);

    if (sess.ctrl) {
      const int ctrl_prev = sess.live_len;
      const int prefix_added = std::max(0, start_pos - ctrl_prev);
      if (prefix_added > 0) {
        std::vector<int> pad_ids(static_cast<size_t>(prefix_added),
                                 kKvEndMessageId);
        (void)sess.ctrl->begin_chunk(pad_ids);
      }
      (void)sess.ctrl->begin_chunk(pv.expanded_ids);
      const auto plans = sess.ctrl->step_evict(nullptr);
      if (!plans.empty() && plans[0].changed) {
        const auto& keep_cols = plans[0].keep_cols[0];
        const int old_len = cur_pos_;
        compact_live_kv_with_keep_cols(keep_cols, old_len, run_mtp);
        sess.stats.compactions += 1;
        sess.stats.evicted_tokens +=
            std::max(0, old_len - static_cast<int>(keep_cols.size()));
      }
    }
    sess.live_len = cur_pos_;
    live_visual_session_id_ = session_id;
    sess.stats.frames_ingested += 1;
    sess.stats.live_frames_injected += 1;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.last_vision_ms = pv.vision_ms;
    sess.stats.last_prefill_ms = prefill_ms;
    sess.stats.over_base_max = sess.ctrl ? sess.ctrl->stats().over_base_max : 0;
    next_tok_out = *h_pinned_argmax_;
    return true;
  }

  void rollback_visual_turn_to_live_len(const std::string& session_id,
                                        bool run_mtp) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) return;
    StreamVisualSession& sess = it->second;
    cur_pos_ = sess.live_len;
    if (run_mtp) {
      mtp_ctx_len_ = cur_pos_;
      if (d_mtp_ctx_len_ != nullptr) {
        INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                       sizeof(int), cudaMemcpyHostToDevice,
                                       stream_));
      }
    }
    live_visual_session_id_ = session_id;
    sess.stats.cur_tokens = cur_pos_;
  }

  // Finalize an in-place committed turn into the unified live KV stream so the
  // next turn reuses ALL prior visual + text + assistant KV with 0 re-prefill.
  void commit_visual_turn_end(const std::string& session_id,
                              const std::vector<int>& query_token_ids,
                              const std::vector<int>& gen_ids,
                              bool run_mtp, bool update_ctrl,
                              bool had_attached_image = false) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) return;
    StreamVisualSession& sess = it->second;
    const int base_len = sess.live_len;
    const int q_len = static_cast<int>(query_token_ids.size());
    // Poison guard: if generation collapsed into repeated tokens (e.g. "!!!!!!"),
    // roll back cur_pos_ to before the degenerate generated tokens so the live
    // KV cache is never poisoned into an infinite repeat attractor.
    if (is_degenerate_repetition(gen_ids)) {
      cur_pos_ = std::min(cur_pos_, base_len + q_len);
      if (run_mtp) {
        mtp_ctx_len_ = cur_pos_;
        if (d_mtp_ctx_len_ != nullptr) {
          INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                         sizeof(int), cudaMemcpyHostToDevice,
                                         stream_));
        }
      }
      std::vector<int> closing{kKvEndMessageId};
      if (cur_pos_ + 16 < max_seq_) {
        ensure_workspace(kMtpBlockSize);
        (void)prefill_slice(closing.data(), cur_pos_, 1, run_mtp);
      }
      sess.live_len = cur_pos_;
      live_visual_session_id_ = session_id;
      sess.stats.cur_tokens = cur_pos_;
      sess.stats.committed_turns += 1;
      return;
    }
    // Sync host mtp_ctx_len_ with cur_pos_ after graph decode.
    if (run_mtp) {
      mtp_ctx_len_ = cur_pos_;
      if (d_mtp_ctx_len_ != nullptr) {
        INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                       sizeof(int), cudaMemcpyHostToDevice,
                                       stream_));
      }
    }
    // Append exact Inkling-2-Mini turn boundary so the next turn starts cleanly:
    // - If generation naturally stopped at kEosId (<|content_model_end_sampling|>),
    //   forward kEosId into KV (chat_template.jinja ends assistant turns with
    //   `<|end_message|><|content_model_end_sampling|>` — never append an extra
    //   stray `<|end_message|>` after kEosId!).
    // - Otherwise (stopped early by cap/callback), flush tail_tok + `<|end_message|>`.
    std::vector<int> closing;
    if (!gen_ids.empty() && gen_ids.back() == kEosId) {
      closing.push_back(kEosId);
    } else {
      if (!gen_ids.empty()) {
        const int tail_tok = gen_ids.back();
        if (tail_tok != kEosId && tail_tok != kKvEndMessageId) {
          closing.push_back(tail_tok);
        }
      }
      if (gen_ids.empty() || gen_ids.back() != kKvEndMessageId) {
        closing.push_back(kKvEndMessageId);
      }
    }
    // Wave 154.2: Defer the 1-token turn closure (`kEosId` / `kKvEndMessageId`)
    // into `sess.pending_closing_ids` so it folds into the VERY NEXT turn's
    // single prefill pass for 0.0 ms instead of burning an entire 3rd forward
    // pass (~55 ms) just for 1 closing token!
    sess.pending_closing_ids = std::move(closing);
    if (update_ctrl && sess.ctrl) {
      const int added = cur_pos_ - base_len;
      if (added > 0) {
        if (had_attached_image) {
          const int q_take = std::min(q_len, added);
          std::vector<int> q_part(query_token_ids.begin(),
                                  query_token_ids.begin() + q_take);
          if (!q_part.empty()) {
            (void)sess.ctrl->begin_chunk(q_part, /*pin=*/false);
          }
          const int rem = added - q_take;
          if (rem > 0) {
            std::vector<int> g_part;
            g_part.reserve(static_cast<size_t>(rem));
            for (size_t i = 0;
                 i < gen_ids.size() && static_cast<int>(g_part.size()) < rem;
                 ++i) {
              g_part.push_back(gen_ids[i]);
            }
            while (static_cast<int>(g_part.size()) < rem) {
              g_part.push_back(kKvEndMessageId);
            }
            (void)sess.ctrl->begin_chunk(g_part, /*pin=*/true);
          }
        } else {
          std::vector<int> committed_ids;
          committed_ids.reserve(static_cast<size_t>(added));
          for (int i = 0; i < q_len && static_cast<int>(committed_ids.size()) < added; ++i) {
            committed_ids.push_back(query_token_ids[static_cast<size_t>(i)]);
          }
          for (size_t i = 0; i < gen_ids.size() && static_cast<int>(committed_ids.size()) < added; ++i) {
            committed_ids.push_back(gen_ids[i]);
          }
          while (static_cast<int>(committed_ids.size()) < added) {
            committed_ids.push_back(kKvEndMessageId);
          }
          (void)sess.ctrl->begin_chunk(committed_ids, /*pin=*/true);
        }
        const auto plans = sess.ctrl->step_evict(nullptr);
        if (!plans.empty() && plans[0].changed) {
          const auto& keep_cols = plans[0].keep_cols[0];
          const int old_len = cur_pos_;
          compact_live_kv_with_keep_cols(keep_cols, old_len, run_mtp);
          sess.stats.compactions += 1;
          sess.stats.evicted_tokens +=
              std::max(0, old_len - static_cast<int>(keep_cols.size()));
        }
      }
    }
    sess.live_len = cur_pos_;
    live_visual_session_id_ = session_id;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.committed_turns += 1;
    sess.stats.resident_tier = "L1_HBM3";
    if (sess.ctrl) {
      sess.stats.over_base_max = sess.ctrl->stats().over_base_max;
    }
  }

  GenResult stream_visual_query(const std::string& session_id,
                                const std::vector<int>& query_token_ids,
                                int max_new_tokens, bool use_mtp,
                                const TokenCallback& on_token,
                                const AbortCallback& abort_cb,
                                bool commit_to_stream = false,
                                const Engine::LiveFrameCallback& on_live_frame = nullptr,
                                const ImageInput* attached_image = nullptr) {
    GenResult res;
    int first_tok = 0;
    std::vector<int> expanded_q;
    const bool run_mtp = prefill_for_visual_query(
        session_id, query_token_ids, max_new_tokens, use_mtp, res, first_tok,
        abort_cb, commit_to_stream, attached_image, &expanded_q);
    bool callback_stopped = false;
    bool external_aborted = false;
    try {
      run_decode_loop(first_tok, max_new_tokens, run_mtp, res, on_token,
                      abort_cb, commit_to_stream ? &session_id : nullptr,
                      on_live_frame);
    } catch (const GenerationAborted&) {
      if (abort_cb && abort_cb()) {
        external_aborted = true;
      } else {
        callback_stopped = true;
      }
    }
    if (commit_to_stream) {
      if (external_aborted) {
        // Wave 140: Full-duplex barge-in preserves exact partial output prefix
        // in live KV instead of throwing it away!
        if (!res.ids.empty() && !is_degenerate_repetition(res.ids)) {
          commit_visual_turn_end(session_id, expanded_q, res.ids, run_mtp,
                                 /*update_ctrl=*/true,
                                 attached_image != nullptr);
        } else {
          rollback_visual_turn_to_live_len(session_id, run_mtp);
        }
        throw GenerationAborted("barge-in committed partial visual stream");
      }
      commit_visual_turn_end(session_id, expanded_q, res.ids, run_mtp,
                             /*update_ctrl=*/true,
                             attached_image != nullptr);
      if (callback_stopped) return res;
    } else if (external_aborted || callback_stopped) {
      throw GenerationAborted("aborted by stream callback");
    }
    return res;
  }

  Engine::StreamVisualMemoryStats stream_visual_stats(
      const std::string& session_id) const {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      return Engine::StreamVisualMemoryStats{};
    }
    return it->second.stats;
  }

  static std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
      out[i * 2] = kHex[(data[i] >> 4) & 0xF];
      out[i * 2 + 1] = kHex[data[i] & 0xF];
    }
    return out;
  }

  static bool hex_to_bytes(const std::string& hex, uint8_t* dst, size_t expected) {
    if (hex.size() != expected * 2) return false;
    auto nibble = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      return -1;
    };
    for (size_t i = 0; i < expected; ++i) {
      const int hi = nibble(hex[i * 2]);
      const int lo = nibble(hex[i * 2 + 1]);
      if (hi < 0 || lo < 0) return false;
      dst[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
  }

  void ensure_ipc_kv_slab(size_t need_bytes) {
    // Allocate once with comfortable headroom (at least 160 MiB) so the
    // exported cudaIpcMemHandle_t remains stable across every turn!
    const size_t want = std::max<size_t>(need_bytes, 160u << 20);
    if (ipc_kv_slab_ != nullptr && ipc_kv_slab_cap_ >= want) return;
#if defined(UMMINFER_WITH_GDR_RDMA)
    gdr_tx_mr_.reset();
#endif
    if (ipc_kv_slab_ != nullptr) {
      cudaFree(ipc_kv_slab_);
      ipc_kv_slab_ = nullptr;
      ipc_kv_slab_cap_ = 0;
      ipc_kv_handle_valid_ = false;
    }
    INK_CUDA_CHECK(cudaMalloc(&ipc_kv_slab_, want));
    INK_CUDA_CHECK(cudaIpcGetMemHandle(&ipc_kv_handle_, ipc_kv_slab_));
    ipc_kv_slab_cap_ = want;
    ipc_kv_handle_valid_ = true;
#if defined(UMMINFER_WITH_GDR_RDMA)
    if (gdr_channel_) {
      gdr_tx_mr_ = gdr_channel_->register_device_memory(ipc_kv_slab_, want);
    }
#endif
  }

  void ensure_ipc_rx_slab(size_t need_bytes) {
    const size_t want = std::max<size_t>(need_bytes, 160u << 20);
    if (ipc_rx_slab_ != nullptr && ipc_rx_slab_cap_ >= want) return;
#if defined(UMMINFER_WITH_GDR_RDMA)
    gdr_rx_mr_.reset();
#endif
    if (ipc_rx_slab_ != nullptr) {
      cudaFree(ipc_rx_slab_);
      ipc_rx_slab_ = nullptr;
      ipc_rx_slab_cap_ = 0;
    }
    INK_CUDA_CHECK(cudaMalloc(&ipc_rx_slab_, want));
    ipc_rx_slab_cap_ = want;
#if defined(UMMINFER_WITH_GDR_RDMA)
    if (gdr_channel_) {
      gdr_rx_mr_ = gdr_channel_->register_device_memory(ipc_rx_slab_, want);
    }
#endif
  }

  Engine::StreamVisualMemoryStats stream_visual_fork(
      const std::string& src_session_id, const std::string& dst_session_id) {
    auto it = visual_sessions_.find(src_session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_fork: unknown source session " +
                               src_session_id);
    }
    if (src_session_id == dst_session_id) {
      return it->second.stats;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool run_mtp = it->second.track_mtp;
    ensure_visual_session_resident(src_session_id, run_mtp);
    auto& src = visual_sessions_.at(src_session_id);
    StreamVisualSession dst;
    dst.cfg = src.cfg;
    dst.stats = src.stats;
    dst.stats.session_id = dst_session_id;
    dst.live_len = cur_pos_;
    dst.track_mtp = src.track_mtp;
    dst.pending_closing_ids = src.pending_closing_ids;
    if (src.ctrl) {
      kv_cache::VisualSharedConfig vc;
      vc.algo = kv_cache::StreamingKvAlgo::kVisualShared;
      vc.num_full_layers = 8;
      vc.num_kv_heads = kKVHeads;
      vc.visual_token_id = kImageTokenId;
      vc.budget_tokens = dst.cfg.budget_tokens;
      vc.sink_tokens = dst.cfg.sink_tokens;
      vc.recent_window = dst.cfg.recent_window;
      vc.min_recent_visual_chunks = dst.cfg.min_recent_visual_chunks;
      vc.prefix_tokens = src.stats.prefix_tokens;
      vc.nonvis_scale = dst.cfg.nonvis_scale;
      vc.vnorm_pow = dst.cfg.vnorm_pow;
      vc.gate_pow = dst.cfg.gate_pow;
      vc.snorm_pow = dst.cfg.snorm_pow;
      vc.shared_all = true;
      dst.ctrl = std::make_unique<kv_cache::VisualSharedKvController>(vc);
    }
    // Pure HBM3 D2D snapshot (<0.1 ms) — zero ViT, zero 48-visit prefill!
    snapshot_live_kv_into(dst.snapshot, cur_pos_, src.track_mtp,
                          /*to_host=*/false);
    dst.stats.offload_bytes = dst.snapshot.total_bytes;
    dst.stats.resident_tier = "L1_HBM3_FORK";
    dst.stats.last_reload_ms = ms_since(t0);
    dst.stats.last_prefill_ms = dst.stats.last_reload_ms;
    auto stats_copy = dst.stats;
    visual_sessions_[dst_session_id] = std::move(dst);
    return stats_copy;
  }

  Engine::KvIpcDescriptor stream_visual_export_ipc(
      const std::string& session_id) {
    auto it = visual_sessions_.find(session_id);
    if (it == visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_export_ipc: unknown session " +
                               session_id);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool run_mtp = it->second.track_mtp;
    ensure_visual_session_resident(session_id, run_mtp);
    const auto& sess = visual_sessions_.at(session_id);
    const int len = cur_pos_;
    const int n_blocks_seq = (len + kKvBlockSize - 1) / kKvBlockSize;

    Engine::KvIpcDescriptor desc;
    desc.src_gpu = gpu_;
    desc.cur_tokens = len;
    desc.frames_ingested = sess.stats.frames_ingested;
    desc.committed_turns = sess.stats.committed_turns;
    desc.fp8_kv = fp8_kv_;
    desc.has_mtp = run_mtp && enable_mtp_ && mw_.loaded;
    desc.has_dflash2 = desc.has_mtp && dflash2_.w.loaded;
    desc.slot_saved_blocks.resize(kTotalCacheSlots, 0);
    size_t total_pages = 0;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = std::min(kv_layout_.slot_blocks[s], n_blocks_seq);
      desc.slot_saved_blocks[s] = nb;
      total_pages += static_cast<size_t>(nb);
    }
    desc.total_saved_pages = total_pages;

    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    const size_t k_bytes = total_pages * page_elems *
                           (fp8_kv_ ? sizeof(uint8_t) : sizeof(dev_bf16));
    const size_t sc_bytes =
        fp8_kv_ ? (total_pages * page_sc_elems * sizeof(float)) : 0;
    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);
    size_t mtp_bytes = 0;
    if (desc.has_dflash2) {
      mtp_bytes = 2 * dflash2_.kv_ring_bytes();
    } else if (desc.has_mtp) {
      size_t m_tot = 0;
      for (int i = 0; i < kMtpLayers; ++i) {
        m_tot += static_cast<size_t>(std::min(len, mtp_kv_cap_[i]));
      }
      mtp_bytes = 2 * m_tot * kKVWidth * sizeof(dev_bf16) +
                  kHidden * sizeof(dev_bf16);
    }
    const size_t need = 2 * k_bytes + 2 * sc_bytes + 2 * ck_bytes +
                        2 * ca_bytes + mtp_bytes;
    ensure_ipc_kv_slab(need);

    uint8_t* cur = ipc_kv_slab_;
    uint8_t* k_dst = cur;
    cur += k_bytes;
    uint8_t* v_dst = cur;
    cur += k_bytes;
    float* ks_dst = fp8_kv_ ? reinterpret_cast<float*>(cur) : nullptr;
    cur += sc_bytes;
    float* vs_dst = fp8_kv_ ? reinterpret_cast<float*>(cur) : nullptr;
    cur += sc_bytes;

    size_t page_cursor = 0;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = desc.slot_saved_blocks[s];
      const int32_t* bt =
          h_block_table_.data() +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      int b = 0;
      while (b < nb) {
        const int32_t p0 = bt[b];
        int run = 1;
        while (b + run < nb && bt[b + run] == p0 + run) ++run;
        const size_t dst_p = page_cursor + b;
        if (!fp8_kv_) {
          const size_t bsz =
              static_cast<size_t>(run) * page_elems * sizeof(dev_bf16);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_dst + dst_p * page_elems * sizeof(dev_bf16),
              k_pool_ + static_cast<size_t>(p0) * page_elems, bsz,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_dst + dst_p * page_elems * sizeof(dev_bf16),
              v_pool_ + static_cast<size_t>(p0) * page_elems, bsz,
              cudaMemcpyDeviceToDevice, stream_));
        } else {
          const size_t bsz = static_cast<size_t>(run) * page_elems;
          const size_t sbsz =
              static_cast<size_t>(run) * page_sc_elems * sizeof(float);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_dst + dst_p * page_elems,
              k_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bsz,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_dst + dst_p * page_elems,
              v_pool_fp8_ + static_cast<size_t>(p0) * page_elems, bsz,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              ks_dst + dst_p * page_sc_elems,
              k_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sbsz,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              vs_dst + dst_p * page_sc_elems,
              v_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems, sbsz,
              cudaMemcpyDeviceToDevice, stream_));
        }
        b += run;
      }
      page_cursor += static_cast<size_t>(nb);
    }

    INK_CUDA_CHECK(cudaMemcpyAsync(cur, conv_k_, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ck_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(cur, conv_v_, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ck_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(cur, conv_attn_, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ca_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(cur, conv_mlp_, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ca_bytes;

    if (desc.has_dflash2) {
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      INK_CUDA_CHECK(cudaMemcpyAsync(cur, dflash2_.ctx_k, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += df_bytes;
      INK_CUDA_CHECK(cudaMemcpyAsync(cur, dflash2_.ctx_v, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += df_bytes;
    } else if (desc.has_mtp) {
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(std::min(len, mtp_kv_cap_[i])) * kKVWidth *
            sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            cur, mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        cur += bytes;
      }
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(std::min(len, mtp_kv_cap_[i])) * kKVWidth *
            sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            cur, mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        cur += bytes;
      }
      INK_CUDA_CHECK(cudaMemcpyAsync(cur, mtp_f_rnn_,
                                     kHidden * sizeof(dev_bf16),
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += kHidden * sizeof(dev_bf16);
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    desc.total_bytes = need;
    desc.ipc_handle_hex = bytes_to_hex(
        reinterpret_cast<const uint8_t*>(&ipc_kv_handle_),
        sizeof(cudaIpcMemHandle_t));
    desc.transfer_ms = ms_since(t0);
    return desc;
  }

  Engine::StreamVisualMemoryStats stream_visual_import_ipc(
      const std::string& dst_session_id, const Engine::KvIpcDescriptor& desc,
      const Engine::StreamVisualMemoryConfig& cfg) {
    if (desc.fp8_kv != fp8_kv_) {
      throw std::runtime_error("stream_visual_import_ipc: fp8_kv mismatch");
    }
    if (desc.slot_saved_blocks.size() != static_cast<size_t>(kTotalCacheSlots)) {
      throw std::runtime_error("stream_visual_import_ipc: slot_saved_blocks mismatch");
    }
    if (desc.total_bytes == 0 || desc.ipc_handle_hex.empty()) {
      throw std::runtime_error("stream_visual_import_ipc: empty IPC descriptor");
    }
    const auto t0 = std::chrono::steady_clock::now();
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    if (desc.src_gpu != gpu_ && peer_access_enabled_.count(desc.src_gpu) == 0) {
      int can_access = 0;
      cudaDeviceCanAccessPeer(&can_access, gpu_, desc.src_gpu);
      if (can_access) {
        cudaError_t pe = cudaDeviceEnablePeerAccess(desc.src_gpu, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      }
      peer_access_enabled_.insert(desc.src_gpu);
    }

    const uint8_t* src_slab = nullptr;
    if (desc.src_gpu == gpu_ && ipc_kv_handle_valid_) {
      const std::string my_hex = bytes_to_hex(
          reinterpret_cast<const uint8_t*>(&ipc_kv_handle_),
          sizeof(cudaIpcMemHandle_t));
      if (my_hex == desc.ipc_handle_hex) {
        src_slab = ipc_kv_slab_;
      }
    }
    if (src_slab == nullptr) {
      auto pit = peer_ipc_ptrs_.find(desc.ipc_handle_hex);
      if (pit != peer_ipc_ptrs_.end()) {
        src_slab = static_cast<const uint8_t*>(pit->second);
      } else {
        cudaIpcMemHandle_t h{};
        if (!hex_to_bytes(desc.ipc_handle_hex, reinterpret_cast<uint8_t*>(&h),
                          sizeof(cudaIpcMemHandle_t))) {
          throw std::runtime_error("stream_visual_import_ipc: invalid hex handle");
        }
        void* p = nullptr;
        INK_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
        peer_ipc_ptrs_[desc.ipc_handle_hex] = p;
        src_slab = static_cast<const uint8_t*>(p);
      }
    }

    // Single bulk Hopper NVLink P2P DMA transfer (<0.3 ms for 40-80 MB)!
    ensure_ipc_rx_slab(desc.total_bytes);
    if (desc.src_gpu != gpu_) {
      INK_CUDA_CHECK(cudaMemcpyPeerAsync(ipc_rx_slab_, gpu_, src_slab,
                                         desc.src_gpu, desc.total_bytes,
                                         stream_));
    } else {
      INK_CUDA_CHECK(cudaMemcpyAsync(ipc_rx_slab_, src_slab, desc.total_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
    }
    return unpack_rx_slab_into_session(dst_session_id, desc, cfg,
                                       "L1_NVLINK_IPC", t0);
  }

  Engine::StreamVisualMemoryStats unpack_rx_slab_into_session(
      const std::string& dst_session_id, const Engine::KvIpcDescriptor& desc,
      const Engine::StreamVisualMemoryConfig& cfg, const char* tier_label,
      std::chrono::steady_clock::time_point t0) {

    // Unpack contiguous NVLink slab directly into local live HBM3 KV pages.
    const size_t page_elems = static_cast<size_t>(kKvBlockSize) * kv_width_;
    const size_t page_sc_elems = static_cast<size_t>(kKvBlockSize) * kv_heads_;
    const size_t k_bytes = desc.total_saved_pages * page_elems *
                           (fp8_kv_ ? sizeof(uint8_t) : sizeof(dev_bf16));
    const size_t sc_bytes =
        fp8_kv_ ? (desc.total_saved_pages * page_sc_elems * sizeof(float)) : 0;
    const size_t ck_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kv_width_ * kConvK * sizeof(float);
    const size_t ca_bytes =
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK * sizeof(float);

    const uint8_t* cur = ipc_rx_slab_;
    const uint8_t* k_src = cur;
    cur += k_bytes;
    const uint8_t* v_src = cur;
    cur += k_bytes;
    const float* ks_src = fp8_kv_ ? reinterpret_cast<const float*>(cur) : nullptr;
    cur += sc_bytes;
    const float* vs_src = fp8_kv_ ? reinterpret_cast<const float*>(cur) : nullptr;
    cur += sc_bytes;

    size_t page_cursor = 0;
    for (int s = 0; s < kTotalCacheSlots; ++s) {
      const int nb = desc.slot_saved_blocks[s];
      const int32_t* bt =
          h_block_table_.data() +
          static_cast<size_t>(s) * kv_layout_.block_table_stride;
      int b = 0;
      while (b < nb) {
        const int32_t p0 = bt[b];
        int run = 1;
        while (b + run < nb && bt[b + run] == p0 + run) ++run;
        const size_t src_p = page_cursor + b;
        if (!fp8_kv_) {
          const size_t bsz =
              static_cast<size_t>(run) * page_elems * sizeof(dev_bf16);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_pool_ + static_cast<size_t>(p0) * page_elems,
              k_src + src_p * page_elems * sizeof(dev_bf16), bsz,
              cudaMemcpyDeviceToDevice, stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_pool_ + static_cast<size_t>(p0) * page_elems,
              v_src + src_p * page_elems * sizeof(dev_bf16), bsz,
              cudaMemcpyDeviceToDevice, stream_));
        } else {
          const size_t bsz = static_cast<size_t>(run) * page_elems;
          const size_t sbsz =
              static_cast<size_t>(run) * page_sc_elems * sizeof(float);
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_pool_fp8_ + static_cast<size_t>(p0) * page_elems,
              k_src + src_p * page_elems, bsz, cudaMemcpyDeviceToDevice,
              stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_pool_fp8_ + static_cast<size_t>(p0) * page_elems,
              v_src + src_p * page_elems, bsz, cudaMemcpyDeviceToDevice,
              stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              k_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems,
              ks_src + src_p * page_sc_elems, sbsz, cudaMemcpyDeviceToDevice,
              stream_));
          INK_CUDA_CHECK(cudaMemcpyAsync(
              v_scale_pool_ + static_cast<size_t>(p0) * page_sc_elems,
              vs_src + src_p * page_sc_elems, sbsz, cudaMemcpyDeviceToDevice,
              stream_));
        }
        b += run;
      }
      page_cursor += static_cast<size_t>(nb);
    }

    INK_CUDA_CHECK(cudaMemcpyAsync(conv_k_, cur, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ck_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(conv_v_, cur, ck_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ck_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(conv_attn_, cur, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ca_bytes;
    INK_CUDA_CHECK(cudaMemcpyAsync(conv_mlp_, cur, ca_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    cur += ca_bytes;

    const bool local_mtp = desc.has_mtp && enable_mtp_ && mw_.loaded;
    if (desc.has_dflash2 && dflash2_.w.loaded) {
      const size_t df_bytes = dflash2_.kv_ring_bytes();
      INK_CUDA_CHECK(cudaMemcpyAsync(dflash2_.ctx_k, cur, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += df_bytes;
      INK_CUDA_CHECK(cudaMemcpyAsync(dflash2_.ctx_v, cur, df_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += df_bytes;
    } else if (local_mtp && !desc.has_dflash2) {
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(std::min(desc.cur_tokens, mtp_kv_cap_[i])) *
            kKVWidth * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_ctx_k_ + mtp_kv_pos_off_[i] * kKVWidth, cur, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        cur += bytes;
      }
      for (int i = 0; i < kMtpLayers; ++i) {
        const size_t bytes =
            static_cast<size_t>(std::min(desc.cur_tokens, mtp_kv_cap_[i])) *
            kKVWidth * sizeof(dev_bf16);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_ctx_v_ + mtp_kv_pos_off_[i] * kKVWidth, cur, bytes,
            cudaMemcpyDeviceToDevice, stream_));
        cur += bytes;
      }
      INK_CUDA_CHECK(cudaMemcpyAsync(mtp_f_rnn_, cur,
                                     kHidden * sizeof(dev_bf16),
                                     cudaMemcpyDeviceToDevice, stream_));
      cur += kHidden * sizeof(dev_bf16);
    }

    cur_pos_ = desc.cur_tokens;
    if (local_mtp) {
      mtp_ctx_len_ = cur_pos_;
      if (d_mtp_ctx_len_ != nullptr) {
        INK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctx_len_, &mtp_ctx_len_,
                                       sizeof(int), cudaMemcpyHostToDevice,
                                       stream_));
      }
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto& sess = visual_sessions_[dst_session_id];
    if (sess.stats.session_id.empty()) {
      sess.cfg = cfg;
      kv_cache::VisualSharedConfig vc;
      vc.algo = kv_cache::StreamingKvAlgo::kVisualShared;
      vc.num_full_layers = 8;
      vc.num_kv_heads = kKVHeads;
      vc.visual_token_id = kImageTokenId;
      vc.budget_tokens = cfg.budget_tokens;
      vc.sink_tokens = cfg.sink_tokens;
      vc.recent_window = cfg.recent_window;
      vc.min_recent_visual_chunks = cfg.min_recent_visual_chunks;
      vc.nonvis_scale = cfg.nonvis_scale;
      vc.vnorm_pow = cfg.vnorm_pow;
      vc.gate_pow = cfg.gate_pow;
      vc.snorm_pow = cfg.snorm_pow;
      vc.shared_all = true;
      sess.ctrl = std::make_unique<kv_cache::VisualSharedKvController>(vc);
    }
    sess.live_len = cur_pos_;
    sess.track_mtp = local_mtp;
    sess.pending_closing_ids.clear();
    sess.stats.session_id = dst_session_id;
    sess.stats.cur_tokens = cur_pos_;
    sess.stats.budget_tokens = sess.cfg.budget_tokens;
    sess.stats.frames_ingested = desc.frames_ingested;
    sess.stats.committed_turns = desc.committed_turns;
    sess.stats.resident_tier = tier_label;
    sess.stats.offload_bytes = desc.total_bytes;
    sess.stats.last_reload_ms = ms_since(t0);
    live_visual_session_id_ = dst_session_id;
    return sess.stats;
  }

  Engine::KvGdrEndpoint stream_visual_gdr_init(const std::string& ib_dev,
                                               int gid_index, int num_qps,
                                               size_t slab_bytes) {
#if defined(UMMINFER_WITH_GDR_RDMA)
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    gdr_tx_mr_.reset();
    gdr_rx_mr_.reset();
    gdr_channel_.reset();
    ensure_ipc_kv_slab(slab_bytes);
    ensure_ipc_rx_slab(slab_bytes);

    umminfer::gdr::GdrTransportConfig cfg;
    cfg.ib_dev = ib_dev;
    cfg.gid_index = gid_index;
    cfg.cuda_device = gpu_;
    cfg.num_qps = num_qps;
    cfg.strict_device_memory = true;
    gdr_channel_ = std::make_unique<umminfer::gdr::GdrRdmaChannel>(cfg);
    gdr_tx_mr_ =
        gdr_channel_->register_device_memory(ipc_kv_slab_, ipc_kv_slab_cap_);
    gdr_rx_mr_ =
        gdr_channel_->register_device_memory(ipc_rx_slab_, ipc_rx_slab_cap_);

    const auto info = gdr_channel_->local_endpoint(
        gdr_tx_mr_->addr(), gdr_tx_mr_->rkey(), gdr_tx_mr_->size());
    Engine::KvGdrEndpoint out;
    out.ib_dev = ib_dev;
    out.gid_hex = bytes_to_hex(info.gid.data(), info.gid.size());
    out.lid = info.lid;
    out.psn = info.psn;
    out.mtu = info.mtu;
    out.ib_port = info.ib_port;
    out.gid_index = info.gid_index;
    out.traffic_class = info.traffic_class;
    out.qp_nums = info.qp_nums;
    out.remote_addr = info.remote_addr;
    out.rkey = info.rkey;
    out.buffer_bytes = info.buffer_bytes;
    out.peermem_refcnt = umminfer::gdr::read_peermem_refcnt();
    return out;
#else
    (void)ib_dev; (void)gid_index; (void)num_qps; (void)slab_bytes;
    throw std::runtime_error("GPUDirect RDMA not compiled into this binary");
#endif
  }

  void stream_visual_gdr_connect(const Engine::KvGdrEndpoint& remote) {
#if defined(UMMINFER_WITH_GDR_RDMA)
    if (!gdr_channel_) {
      throw std::runtime_error("stream_visual_gdr_connect: call kv_gdr_init first");
    }
    umminfer::gdr::GdrEndpointInfo info;
    if (!hex_to_bytes(remote.gid_hex, info.gid.data(), info.gid.size())) {
      throw std::runtime_error("stream_visual_gdr_connect: invalid gid_hex");
    }
    info.lid = remote.lid;
    info.psn = remote.psn;
    info.mtu = remote.mtu;
    info.ib_port = remote.ib_port;
    info.gid_index = remote.gid_index;
    info.traffic_class = remote.traffic_class;
    info.qp_nums = remote.qp_nums;
    info.remote_addr = remote.remote_addr;
    info.rkey = remote.rkey;
    info.buffer_bytes = remote.buffer_bytes;
    gdr_channel_->connect(info);
#else
    (void)remote;
    throw std::runtime_error("GPUDirect RDMA not compiled into this binary");
#endif
  }

  Engine::KvGdrDescriptor stream_visual_export_gdr(const std::string& sid) {
#if defined(UMMINFER_WITH_GDR_RDMA)
    if (!gdr_channel_ || !gdr_tx_mr_) {
      throw std::runtime_error("stream_visual_export_gdr: call kv_gdr_init first");
    }
    Engine::KvGdrDescriptor out;
    out.base = stream_visual_export_ipc(sid);
    out.remote_addr = gdr_tx_mr_->addr();
    out.rkey = gdr_tx_mr_->rkey();
    return out;
#else
    (void)sid;
    throw std::runtime_error("GPUDirect RDMA not compiled into this binary");
#endif
  }

  Engine::StreamVisualMemoryStats stream_visual_import_gdr(
      const std::string& dst_session_id, const Engine::KvGdrDescriptor& desc,
      const Engine::StreamVisualMemoryConfig& cfg, double* out_rdma_ms,
      double* out_unpack_ms) {
#if defined(UMMINFER_WITH_GDR_RDMA)
    if (!gdr_channel_ || !gdr_channel_->is_connected() || !gdr_rx_mr_) {
      throw std::runtime_error(
          "stream_visual_import_gdr: GDR channel not initialized/connected");
    }
    if (desc.base.fp8_kv != fp8_kv_) {
      throw std::runtime_error("stream_visual_import_gdr: fp8_kv mismatch");
    }
    if (desc.base.slot_saved_blocks.size() !=
        static_cast<size_t>(kTotalCacheSlots)) {
      throw std::runtime_error(
          "stream_visual_import_gdr: slot_saved_blocks mismatch");
    }
    if (desc.base.total_bytes == 0 || desc.remote_addr == 0) {
      throw std::runtime_error("stream_visual_import_gdr: empty GDR descriptor");
    }
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    ensure_ipc_rx_slab(desc.base.total_bytes);
    if (!gdr_rx_mr_ || desc.base.total_bytes > gdr_rx_mr_->size()) {
      throw std::runtime_error("stream_visual_import_gdr: RX MR too small");
    }
    const auto t0 = std::chrono::steady_clock::now();
    // One-sided 4-QP GPUDirect RDMA READ straight from peer HBM3 -> local HBM3!
    gdr_channel_->rdma_read_sync(gdr_rx_mr_->addr(), gdr_rx_mr_->lkey(),
                                 desc.remote_addr, desc.rkey,
                                 desc.base.total_bytes);
    const double rdma_ms = ms_since(t0);
    const auto t_unp = std::chrono::steady_clock::now();
    auto st = unpack_rx_slab_into_session(dst_session_id, desc.base, cfg,
                                          "L1_GDR_RDMA", t0);
    const double unpack_ms = ms_since(t_unp);
    if (out_rdma_ms) *out_rdma_ms = rdma_ms;
    if (out_unpack_ms) *out_unpack_ms = unpack_ms;
    return st;
#else
    (void)dst_session_id; (void)desc; (void)cfg; (void)out_rdma_ms;
    (void)out_unpack_ms;
    throw std::runtime_error("GPUDirect RDMA not compiled into this binary");
#endif
  }

  void stream_visual_drop(const std::string& session_id) {
    auto it = visual_sessions_.find(session_id);
    if (it != visual_sessions_.end()) {
      if (!it->second.snapshot.l3_file.empty()) {
        std::error_code ec;
        std::filesystem::remove(it->second.snapshot.l3_file, ec);
      }
      visual_sessions_.erase(it);
    }
    if (live_visual_session_id_ == session_id) {
      live_visual_session_id_.clear();
    }
  }
};

// ---- Wave 134: Full-Model Zero-NCCL NVSwitch TP=2/TP=4 Cluster ------------

struct Engine::FullTpCluster {
  int world = 1;
  std::vector<int> gpus;
  tp::NvSwitchP2pGroup group;
  std::vector<Engine::Impl*> ranks;            // [0..W-1]; ranks[0] = Engine::impl_
  std::vector<std::unique_ptr<Engine::Impl>> peers;  // owns ranks[1..W-1]
  Engine::Impl::FullTpAbortSync abort_sync;

  // Persistent spin-barrier worker pool for ranks 1..W-1 (zero thread-spawn cost).
  std::vector<std::thread> workers;
  std::atomic<bool> stop_pool{false};
  std::atomic<bool> fast_spin{false};
  std::atomic<uint64_t> job_epoch{0};
  std::atomic<int> done_cnt{0};
  std::function<void(int)> cur_fn;
  std::atomic<uint64_t> step_epoch{0};
  std::atomic<int> step_done_cnt{0};
  int step_tok_arg = 0;
  int step_pos_arg = 0;
  bool step_is_mtp_arg = false;
  bool step_is_suffix_arg = false;
  int step_draft_width_arg = 0;
  int step_draft_ids_arg[kMtpBlockSize]{};
  std::vector<std::exception_ptr> rank_exc;

  // O(window) lossless high-confidence suffix/n-gram matcher (< 1.5 us on host):
  // searches the last 2048 tokens for the most recent exact match of length 6 or
  // 5 with at least `want_drafts` continuation tokens (high precision so it
  // never steals novel rounds from the 3-layer Markov draft head).
  static bool find_suffix_draft(const std::vector<int>& hist, int want_drafts,
                                int* out_ids) {
    const int n = static_cast<int>(hist.size());
    if (n < 5 + want_drafts) return false;
    const int lo = std::max(0, n - 2048);
    const int last = hist[n - 1];
    for (int len = 6; len >= 5; --len) {
      const int tail = n - len;
      const int max_p = std::min(n - len - want_drafts, tail - 1);
      for (int p = max_p; p >= lo; --p) {
        if (hist[p + len - 1] != last) continue;
        bool ok = true;
        for (int k = 0; k < len - 1; ++k) {
          if (hist[p + k] != hist[tail + k]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          out_ids[0] = last;
          for (int k = 0; k < want_drafts; ++k) {
            out_ids[k + 1] = hist[p + len + k];
          }
          return true;
        }
      }
    }
    return false;
  }

  static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
  }

  FullTpCluster(const std::string& model_dir, const std::vector<int>& tp_gpus,
                int max_seq, bool enable_mtp, bool use_cuda_graph,
                std::unique_ptr<Engine::Impl>& rank0_out)
      : world(static_cast<int>(tp_gpus.size())), gpus(tp_gpus) {
    if (world != 2 && world != 4) {
      throw std::invalid_argument("Full-model TP requires 2 or 4 GPUs");
    }
    group.init(gpus);
    ranks.resize(world, nullptr);
    peers.resize(world - 1);
    rank_exc.resize(world);

    // Construct all W rank Impls in parallel (loads 1/W shards concurrently!).
    std::vector<std::thread> init_threads;
    std::vector<std::exception_ptr> init_exc(world);
    for (int r = 1; r < world; ++r) {
      init_threads.emplace_back([&, r]() {
        try {
          FullTpRole role{r, world, &group};
          peers[r - 1] = std::make_unique<Engine::Impl>(
              model_dir, gpus[r], max_seq, enable_mtp, use_cuda_graph, role);
          ranks[r] = peers[r - 1].get();
        } catch (...) {
          init_exc[r] = std::current_exception();
        }
      });
    }
    try {
      FullTpRole role0{0, world, &group};
      rank0_out = std::make_unique<Engine::Impl>(
          model_dir, gpus[0], max_seq, enable_mtp, use_cuda_graph, role0);
      ranks[0] = rank0_out.get();
    } catch (...) {
      init_exc[0] = std::current_exception();
    }
    for (auto& t : init_threads) t.join();
    for (int r = 0; r < world; ++r) {
      if (init_exc[r]) {
        peers.clear();
        rank0_out.reset();
        group.destroy();
        std::rethrow_exception(init_exc[r]);
      }
    }

    // Start persistent worker threads for ranks 1..W-1.
    for (int r = 1; r < world; ++r) {
      workers.emplace_back([this, r]() {
        cudaSetDevice(gpus[r]);
        uint64_t seen_job = 0;
        uint64_t seen_step = 0;
        while (true) {
          uint64_t cur_job = job_epoch.load(std::memory_order_acquire);
          uint64_t cur_step = step_epoch.load(std::memory_order_acquire);
          while (cur_job == seen_job && cur_step == seen_step) {
            if (stop_pool.load(std::memory_order_acquire)) return;
            if (fast_spin.load(std::memory_order_relaxed)) {
              cpu_relax();
            } else {
              std::this_thread::yield();
            }
            cur_job = job_epoch.load(std::memory_order_acquire);
            cur_step = step_epoch.load(std::memory_order_acquire);
          }
          if (cur_step != seen_step) {
            seen_step = cur_step;
            rank_exc[r] = nullptr;
            try {
              if (step_is_suffix_arg) {
                ranks[r]->launch_mtp_suffix_round_async(
                    step_draft_ids_arg, step_draft_width_arg, step_pos_arg,
                    /*record_done=*/false);
              } else if (step_is_mtp_arg) {
                ranks[r]->launch_mtp_round_async(step_tok_arg, step_pos_arg,
                                                 /*record_done=*/false);
              } else {
                ranks[r]->launch_decode_m1_async(step_tok_arg,
                                                 /*record_done=*/false);
              }
            } catch (...) {
              rank_exc[r] = std::current_exception();
            }
            step_done_cnt.fetch_add(1, std::memory_order_release);
          }
          if (cur_job != seen_job) {
            seen_job = cur_job;
            rank_exc[r] = nullptr;
            try {
              cudaSetDevice(gpus[r]);
              cur_fn(r);
            } catch (...) {
              rank_exc[r] = std::current_exception();
            }
            done_cnt.fetch_add(1, std::memory_order_release);
          }
        }
      });
    }
  }

  ~FullTpCluster() {
    stop_pool.store(true, std::memory_order_release);
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    peers.clear();
    group.destroy();
  }

  void shutdown_ranks(std::unique_ptr<Engine::Impl>& rank0) {
    stop_pool.store(true, std::memory_order_release);
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
    peers.clear();
    rank0.reset();
  }

  void run_parallel(std::function<void(int)> fn) {
    cur_fn = std::move(fn);
    done_cnt.store(0, std::memory_order_relaxed);
    rank_exc[0] = nullptr;
    job_epoch.fetch_add(1, std::memory_order_release);
    try {
      cudaSetDevice(gpus[0]);
      cur_fn(0);
    } catch (...) {
      rank_exc[0] = std::current_exception();
    }
    while (done_cnt.load(std::memory_order_acquire) < world - 1) {
      std::this_thread::yield();
    }
    for (int r = 0; r < world; ++r) {
      if (rank_exc[r]) std::rethrow_exception(rank_exc[r]);
    }
  }

  void bind_abort_sync(bool need_sync) {
    if (need_sync) abort_sync.reset(world);
    for (int r = 0; r < world; ++r) {
      ranks[r]->ftp_abort_sync_ = need_sync ? &abort_sync : nullptr;
    }
  }

  void sync_all_streams() {
    for (int r = 0; r < world; ++r) {
      cudaSetDevice(gpus[r]);
      cudaStreamSynchronize(ranks[r]->stream_);
    }
    cudaSetDevice(gpus[0]);
  }

  // Wave 134 Opt C: Single-thread spin-sync decode loop across all W GPUs.
  // Eliminates OS futex wakeup skew (100-300 us/step) between W host threads
  // by launching all W CUDA Graphs back-to-back in <10 us from one thread and
  // busy-polling rank 0's completion event (<1 us wakeup).
  void run_decode_loop_fast(int first_tok, int max_new_tokens, bool use_mtp,
                            GenResult& res, const TokenCallback& on_token,
                            const AbortCallback& abort_cb,
                            const std::vector<int>* seed_hist = nullptr,
                            const std::string* live_session_id = nullptr,
                            const Engine::LiveFrameCallback& on_live_frame = nullptr) {
    if (max_new_tokens <= 0) {
      res.peak_bytes = ranks[0]->peak_bytes_;
      return;
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before first decode token");
    }
    int cur_tok = first_tok;
    res.ids.push_back(cur_tok);
    if (cur_tok != kEosId && on_token && !on_token(cur_tok)) {
      throw GenerationAborted("aborted by stream callback on first token");
    }
    if (cur_tok == kEosId ||
        static_cast<int>(res.ids.size()) >= max_new_tokens) {
      res.peak_bytes = ranks[0]->peak_bytes_;
      return;
    }

    struct StreamSyncGuard {
      FullTpCluster* self;
      ~StreamSyncGuard() {
        self->fast_spin.store(false, std::memory_order_release);
        self->sync_all_streams();
      }
    } sync_guard{this};

    // Pre-capture graphs on all ranks in parallel before step 0 so every
    // GPU's cudaGraphLaunch starts in <5 us lockstep on step 0 as well.
    const bool use_suffix = use_mtp && ranks[0]->suffix_draft_enabled_;
    const bool use_adaptive = use_mtp && ranks[0]->adaptive_mtp_enabled_;
    run_parallel([&](int r) {
      if (use_mtp) {
        ranks[r]->ensure_mtp_round_graph();
        if (use_adaptive) ranks[r]->ensure_decode_m1_graph();
      } else {
        ranks[r]->ensure_decode_m1_graph();
      }
    });

    fast_spin.store(true, std::memory_order_release);
    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));

    auto launch_parallel_step = [&](int tok_arg, int pos_arg, bool is_mtp,
                                    bool is_suffix = false,
                                    const int* draft_ids = nullptr,
                                    int draft_w = 0) {
      step_tok_arg = tok_arg;
      step_pos_arg = pos_arg;
      step_is_mtp_arg = is_mtp;
      step_is_suffix_arg = is_suffix;
      step_draft_width_arg = draft_w;
      if (is_suffix && draft_ids != nullptr) {
        std::memcpy(step_draft_ids_arg, draft_ids,
                    static_cast<size_t>(draft_w) * sizeof(int));
      }
      step_done_cnt.store(0, std::memory_order_relaxed);
      rank_exc[0] = nullptr;
      step_epoch.fetch_add(1, std::memory_order_release);
      try {
        if (is_suffix) {
          ranks[0]->launch_mtp_suffix_round_async(step_draft_ids_arg, draft_w,
                                                  pos_arg,
                                                  /*record_done=*/true);
        } else if (is_mtp) {
          ranks[0]->launch_mtp_round_async(tok_arg, pos_arg,
                                           /*record_done=*/true);
        } else {
          ranks[0]->launch_decode_m1_async(tok_arg, /*record_done=*/true);
        }
      } catch (...) {
        rank_exc[0] = std::current_exception();
      }
      while (step_done_cnt.load(std::memory_order_acquire) < world - 1) {
        cpu_relax();
      }
      for (int r = 0; r < world; ++r) {
        if (rank_exc[r]) std::rethrow_exception(rank_exc[r]);
      }
    };

    const auto t_dec = std::chrono::steady_clock::now();
    struct DecodeTimerGuard {
      GenResult& res;
      std::chrono::steady_clock::time_point t0;
      ~DecodeTimerGuard() {
        if (res.decode_ms <= 0.0) res.decode_ms = ms_since(t0);
      }
    } dec_timer{res, t_dec};
    std::vector<int> hist;
    if (use_suffix) {
      hist.reserve((seed_hist ? seed_hist->size() : 0) + max_new_tokens + 4);
      if (seed_hist) hist.insert(hist.end(), seed_hist->begin(), seed_hist->end());
      hist.push_back(cur_tok);
    }

    bool fell_back_m1 = !use_mtp;
    int low_accept_rounds = 0;
    int low_accept_commits = 0;
    const int mtp_w = ranks[0]->p4_mtp_width_;

    while (static_cast<int>(res.ids.size()) < max_new_tokens) {
      if (abort_cb && abort_cb()) {
        throw GenerationAborted("aborted during decode");
      }
      // Wave 140: Full-duplex interruptible mid-decode video append!
      // Checked in ~1 ns per decode block (~8 ms). When a live video frame
      // arrives while generating, cleanly pause spin-sync, append the new
      // frame directly onto live KV (~11.4 ms, 0 re-prefill), sync DFlash2,
      // and seamlessly continue generating with immediate awareness of it!
      if (live_session_id != nullptr && res.decode_steps >= 1 &&
          ranks[0]->has_live_frame_.load(std::memory_order_acquire)) {
        Engine::Impl::PendingLiveVisualFrame live_f;
        if (ranks[0]->take_pending_live_frame(*live_session_id, live_f)) {
          fast_spin.store(false, std::memory_order_release);
          sync_all_streams();
          int next_tok = -1;
          const bool ok = inject_live_frame_mid_decode(
              *live_session_id, cur_tok, live_f, use_mtp, next_tok);
          if (ok && next_tok >= 0) {
            if (on_live_frame) {
              on_live_frame(ranks[0]->visual_sessions_.at(*live_session_id).stats);
            }
            cur_tok = next_tok;
            res.ids.push_back(cur_tok);
            if (use_suffix) hist.push_back(cur_tok);
            ++res.decode_steps;
            if (cur_tok == kEosId) break;
            if (on_token && !on_token(cur_tok)) {
              throw GenerationAborted(
                  "aborted by stream callback after live frame injection");
            }
            if (static_cast<int>(res.ids.size()) >= max_new_tokens) break;
          }
          fast_spin.store(true, std::memory_order_release);
          INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
        }
      }
      if (fell_back_m1) {
        launch_parallel_step(cur_tok, 0, /*is_mtp=*/false);
        while (true) {
          const cudaError_t e = cudaEventQuery(ranks[0]->step_done_ev_);
          if (e == cudaSuccess) break;
          if (e != cudaErrorNotReady) INK_CUDA_CHECK(e);
          cpu_relax();
        }
        cur_tok = *ranks[0]->h_pinned_argmax_;
        res.ids.push_back(cur_tok);
        ++res.decode_steps;
        if (cur_tok == kEosId) break;
        if (on_token && !on_token(cur_tok)) {
          throw GenerationAborted(
              "aborted by stream callback during m=1 decode");
        }
        continue;
      }

      const int anchor = cur_tok;
      const int anchor_pos = ranks[0]->cur_pos_;
      int suffix_ids[kMtpBlockSize];
      const bool use_suf_round =
          use_suffix && find_suffix_draft(hist, mtp_w - 1, suffix_ids);
      if (use_suf_round) {
        launch_parallel_step(anchor, anchor_pos, /*is_mtp=*/true,
                             /*is_suffix=*/true, suffix_ids, mtp_w);
      } else {
        launch_parallel_step(anchor, anchor_pos, /*is_mtp=*/true);
      }
      while (true) {
        const cudaError_t e = cudaEventQuery(ranks[0]->step_done_ev_);
        if (e == cudaSuccess) break;
        if (e != cudaErrorNotReady) INK_CUDA_CHECK(e);
        cpu_relax();
      }
      int commit_len = ranks[0]->h_pinned_mtp_out_[kMtpBlockSize];
      commit_len = std::max(1, std::min(commit_len, mtp_w));
      const int n_acc = commit_len - 1;
      const int bonus = ranks[0]->h_pinned_mtp_out_[commit_len - 1];
      for (int r = 0; r < world; ++r) {
        ranks[r]->cur_pos_ = anchor_pos + commit_len;
      }
      ++res.mtp_rounds;
      res.mtp_accepted += n_acc;

      bool hit_eos = false;
      for (int k = 0; k < commit_len; ++k) {
        if (static_cast<int>(res.ids.size()) < max_new_tokens) {
          const int tok = ranks[0]->h_pinned_mtp_out_[k];
          res.ids.push_back(tok);
          if (use_suffix) hist.push_back(tok);
          ++res.decode_steps;
          if (tok == kEosId) {
            hit_eos = true;
            break;
          }
          if (on_token && !on_token(tok)) {
            throw GenerationAborted(
                "aborted by stream callback during MTP accept");
          }
        }
      }
      cur_tok = bonus;
      if (hit_eos) break;

      // Adaptive MTP fallback on TP: if 10 consecutive non-suffix rounds
      // average strictly below 2.60 tok/round (e.g. hard prose where m=1 AR
      // at ~430 tok/s beats m=8 verify), switch cleanly to m=1 AR. Code,
      // JSON, math, and Skydive tool turns (4.0-6.0+ tok/round) stay in MTP.
      if (use_adaptive) {
        if (use_suf_round) {
          low_accept_rounds = 0;
          low_accept_commits = 0;
        } else {
          ++low_accept_rounds;
          low_accept_commits += commit_len;
          if (low_accept_rounds >= 10) {
            const double avg_c =
                static_cast<double>(low_accept_commits) / low_accept_rounds;
            if (avg_c < 2.60) {
              fell_back_m1 = true;
              res.mtp_fallback_round = res.mtp_rounds;
            }
            low_accept_rounds = 0;
            low_accept_commits = 0;
          }
        }
      }
    }
    res.decode_ms = ms_since(t_dec);

    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
    size_t free_b = 0, total_b = 0;
    INK_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    ranks[0]->peak_bytes_ = std::max(ranks[0]->peak_bytes_, total_b - free_b);
    res.peak_bytes = ranks[0]->peak_bytes_;
  }

  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_mtp, const TokenCallback& on_token,
                     const AbortCallback& abort_cb) {
    if (!ranks[0]->use_cuda_graph_) {
      const bool need_sync = (on_token != nullptr || abort_cb != nullptr);
      bind_abort_sync(need_sync);
      GenResult r0;
      try {
        run_parallel([&](int r) {
          GenResult rr = ranks[r]->generate(
              prompt_ids, max_new_tokens, use_mtp,
              (r == 0) ? on_token : TokenCallback{},
              (r == 0) ? abort_cb : AbortCallback{});
          if (r == 0) r0 = std::move(rr);
        });
      } catch (...) {
        bind_abort_sync(false);
        throw;
      }
      bind_abort_sync(false);
      return r0;
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before prefill");
    }
    GenResult r0;
    int first_tok = 0;
    run_parallel([&](int r) {
      GenResult rr;
      const int tok = ranks[r]->prefill_for_generate(
          prompt_ids, max_new_tokens, use_mtp, rr, AbortCallback{});
      if (r == 0) {
        r0 = std::move(rr);
        first_tok = tok;
      }
    });
    run_decode_loop_fast(first_tok, max_new_tokens, use_mtp, r0, on_token,
                         abort_cb, &prompt_ids);
    return r0;
  }

  // Broadcast rank 0's encoded vision embeddings to peers 1..W-1 via NVSwitch P2P.
  void broadcast_vision_from_rank0(int num_vision_tokens) {
    if (num_vision_tokens <= 0) return;
    const size_t ebytes =
        static_cast<size_t>(num_vision_tokens) * kHidden * sizeof(dev_bf16);
    const size_t pbytes = static_cast<size_t>(num_vision_tokens) * sizeof(int);
    for (int r = 1; r < world; ++r) {
      INK_CUDA_CHECK(cudaSetDevice(gpus[r]));
      ranks[r]->ensure_vision_buffers(num_vision_tokens);
      INK_CUDA_CHECK(cudaMemcpyPeerAsync(
          ranks[r]->vision_embeds_dev_, gpus[r], ranks[0]->vision_embeds_dev_,
          gpus[0], ebytes, ranks[r]->stream_));
      INK_CUDA_CHECK(cudaMemcpyPeerAsync(
          ranks[r]->vision_pos_dev_, gpus[r], ranks[0]->vision_pos_dev_,
          gpus[0], pbytes, ranks[r]->stream_));
      INK_CUDA_CHECK(cudaStreamSynchronize(ranks[r]->stream_));
    }
    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
  }

  GenResult generate_with_images(const std::vector<int>& prompt_ids,
                                 const std::vector<ImageInput>& images,
                                 int max_new_tokens, bool use_mtp,
                                 const TokenCallback& on_token,
                                 const AbortCallback& abort_cb) {
    if (images.empty()) {
      return generate(prompt_ids, max_new_tokens, use_mtp, on_token, abort_cb);
    }
    if (use_mtp && !ranks[0]->mw_.loaded) {
      throw std::runtime_error(
          "MTP requested but Engine was created with enable_mtp=false");
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before vision encode");
    }
    run_parallel([&](int r) {
      ranks[r]->offload_live_visual_session(/*spill_to_l3=*/false);
    });
    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
    const auto pv = ranks[0]->prepare_vision_inputs(prompt_ids, images);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (m <= 0) throw std::invalid_argument("empty prompt_ids");
    if (m + max_new_tokens + kMtpBlockSize > ranks[0]->max_seq_) {
      throw std::runtime_error("prompt + max_new_tokens exceeds max_seq");
    }
    broadcast_vision_from_rank0(pv.num_vision_tokens);

    GenResult r0;
    int first_tok = 0;
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      impl->moe_grouped_prefill_ = true;
      impl->ensure_workspace(std::max(m, kMtpBlockSize));
      GenResult res;
      res.prefill_tokens = m;
      res.load_ms = impl->load_ms_;
      res.vision_ms = pv.vision_ms;
      res.vision_tokens = pv.num_vision_tokens;
      const auto t_pre = std::chrono::steady_clock::now();
      impl->reset_cache();
      std::vector<int> pos_h(m);
      for (int i = 0; i < m; ++i) pos_h[i] = i;
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, pv.expanded_ids.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_pos_, pos_h.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      impl->forward_body(m, 0, nullptr, false, use_mtp, false, false,
                         impl->vision_embeds_dev_, impl->vision_pos_dev_,
                         pv.num_vision_tokens);
      if (use_mtp) impl->mtp_inject_ctx(0, m);
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->h_pinned_argmax_, impl->d_argmax_,
                                     sizeof(int), cudaMemcpyDeviceToHost,
                                     impl->stream_));
      INK_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      impl->cur_pos_ = m;
      res.prefill_ms = ms_since(t_pre);
      if (r == 0) {
        r0 = std::move(res);
        first_tok = *impl->h_pinned_argmax_;
      }
    });
    if (ranks[0]->use_cuda_graph_) {
      run_decode_loop_fast(first_tok, max_new_tokens, use_mtp, r0, on_token,
                           abort_cb);
      return r0;
    }
    const bool need_sync = (on_token != nullptr || abort_cb != nullptr);
    bind_abort_sync(need_sync);
    try {
      run_parallel([&](int r) {
        GenResult rr = (r == 0) ? r0 : GenResult{};
        ranks[r]->run_decode_loop(first_tok, max_new_tokens, use_mtp, rr,
                                  (r == 0) ? on_token : TokenCallback{},
                                  (r == 0) ? abort_cb : AbortCallback{});
        if (r == 0) r0 = std::move(rr);
      });
    } catch (...) {
      bind_abort_sync(false);
      throw;
    }
    bind_abort_sync(false);
    return r0;
  }

  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call) {
    std::vector<std::vector<float>> parts(world);
    run_parallel([&](int r) {
      parts[r] = ranks[r]->forward_logits(ids, first_call);
    });
    std::vector<float> full(kVocabOut);
    for (int r = 0; r < world; ++r) {
      std::memcpy(full.data() + ranks[r]->vocab_v0_, parts[r].data(),
                  ranks[r]->vocab_S_ * sizeof(float));
    }
    return full;
  }

  std::vector<float> forward_logits_with_images(
      const std::vector<int>& prompt_ids,
      const std::vector<ImageInput>& images, bool first_call) {
    if (images.empty()) return forward_logits(prompt_ids, first_call);
    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
    const auto pv = ranks[0]->prepare_vision_inputs(prompt_ids, images);
    const int m = static_cast<int>(pv.expanded_ids.size());
    broadcast_vision_from_rank0(pv.num_vision_tokens);
    std::vector<std::vector<float>> parts(world);
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      impl->moe_grouped_prefill_ = true;
      if (first_call) impl->reset_cache();
      impl->ensure_workspace(m);
      std::vector<int> pos_h(m);
      for (int i = 0; i < m; ++i) pos_h[i] = impl->cur_pos_ + i;
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, pv.expanded_ids.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_pos_, pos_h.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      impl->forward_body(m, impl->cur_pos_, nullptr, false, false, false, true,
                         impl->vision_embeds_dev_, impl->vision_pos_dev_,
                         pv.num_vision_tokens);
      parts[r].resize(impl->vocab_S_);
      INK_CUDA_CHECK(cudaMemcpyAsync(parts[r].data(), impl->logits_f32_,
                                     impl->vocab_S_ * sizeof(float),
                                     cudaMemcpyDeviceToHost, impl->stream_));
      INK_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      impl->cur_pos_ += m;
    });
    std::vector<float> full(kVocabOut);
    for (int r = 0; r < world; ++r) {
      std::memcpy(full.data() + ranks[r]->vocab_v0_, parts[r].data(),
                  ranks[r]->vocab_S_ * sizeof(float));
    }
    return full;
  }

  int preload_prefix(const std::vector<int>& prefix_ids, bool use_mtp) {
    int out = 0;
    run_parallel([&](int r) {
      int n = ranks[r]->preload_prefix(prefix_ids, use_mtp);
      if (r == 0) out = n;
    });
    return out;
  }

  Engine::StreamVisualMemoryStats stream_visual_reset(
      const std::string& session_id, const std::vector<int>& system_prefix_ids,
      const Engine::StreamVisualMemoryConfig& cfg) {
    Engine::StreamVisualMemoryStats s0;
    run_parallel([&](int r) {
      auto st = ranks[r]->stream_visual_reset(session_id, system_prefix_ids, cfg);
      if (r == 0) s0 = std::move(st);
    });
    return s0;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_frame(
      const std::string& session_id, const std::vector<int>& frame_token_ids,
      const ImageInput& frame_image) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_frame: unknown session " +
                               session_id);
    }
    ranks[0]->clear_pending_live_frame(session_id);
    auto& sess0 = it0->second;
    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
    const std::vector<ImageInput> imgs{frame_image};
    const auto pv = ranks[0]->prepare_vision_inputs(frame_token_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    broadcast_vision_from_rank0(pv.num_vision_tokens);

    const bool track_mtp =
        ranks[0]->enable_mtp_ && ranks[0]->mw_.loaded && sess0.track_mtp;
    const int store_len_before = sess0.ctrl->store_len(0);
    const int nprev = sess0.ctrl->begin_chunk(pv.expanded_ids);
    const int prev_start = sess0.cfg.budget_tokens > 0
                               ? (sess0.stats.prefix_tokens + store_len_before)
                               : 0;
    const bool need_scores =
        (nprev > 0) &&
        (sess0.cfg.budget_tokens <= 8192 ||
         sess0.live_len + m + 4096 >= sess0.cfg.budget_tokens);

    std::vector<Engine::Impl::VisualScoreTap> taps(world);
    const auto t_pre0 = std::chrono::steady_clock::now();
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      impl->moe_grouped_prefill_ = true;
      impl->ensure_visual_session_resident(session_id, track_mtp);
      if (impl->cur_pos_ + m + 32 > impl->max_seq_) {
        throw std::runtime_error(
            "stream_visual_append_frame: frame exceeds max_seq headroom");
      }
      impl->ensure_workspace(std::max(m, kMtpBlockSize));
      const int start_pos = impl->cur_pos_;
      auto& tap = taps[r];
      tap.active = need_scores;
      tap.prev_start = prev_start;
      tap.nprev = nprev;
      tap.sample_queries = std::max(1, sess0.cfg.sample_queries);
      tap.snorm_pow = sess0.cfg.snorm_pow;
      tap.gate_pow = sess0.cfg.gate_pow;

      std::vector<int> pos_h(m);
      for (int i = 0; i < m; ++i) pos_h[i] = start_pos + i;
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, pv.expanded_ids.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_pos_, pos_h.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      impl->visual_tap_ = &tap;
      try {
        impl->forward_body(m, start_pos, nullptr, false, track_mtp, false,
                           false, impl->vision_embeds_dev_,
                           impl->vision_pos_dev_, pv.num_vision_tokens);
        if (track_mtp) impl->mtp_inject_ctx(start_pos, m);
      } catch (...) {
        impl->visual_tap_ = nullptr;
        throw;
      }
      impl->visual_tap_ = nullptr;
      INK_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      impl->cur_pos_ = start_pos + m;
    });
    const double prefill_ms = ms_since(t_pre0);

    // Gather per-rank KV-head scores & optional leaving V-norms onto rank 0's controller.
    const auto t_cmp0 = std::chrono::steady_clock::now();
    double ent_sum = 0.0;
    int ent_cnt = 0;
    if (nprev > 0) {
      std::vector<float> merged(static_cast<size_t>(kKVHeads) * nprev, 0.0f);
      const int kvh_loc = ranks[0]->kv_heads_;
      for (int j = 0; j < 8; ++j) {
        bool any = false;
        for (int r = 0; r < world; ++r) {
          if (!taps[r].slot_scores[j].empty()) {
            any = true;
            std::memcpy(
                merged.data() + static_cast<size_t>(r * kvh_loc) * nprev,
                taps[r].slot_scores[j].data(),
                static_cast<size_t>(kvh_loc) * nprev * sizeof(float));
          }
        }
        if (any) {
          sess0.ctrl->accumulate_later_use_kv(j, nprev, merged.data());
          ent_sum += kv_cache::score_entropy_mass(merged.data(), kKVHeads, nprev);
          ++ent_cnt;
        }
      }
    }

    const int nf_exact = sess0.ctrl->peek_leaving_count();
    std::vector<std::vector<float>> leaving_vnorms;
    if (sess0.cfg.vnorm_pow > 0.0f && nf_exact > 0) {
      const int v_count = std::min(nf_exact, ranks[0]->cur_pos_ - prev_start);
      if (v_count > 0) {
        const int kvh_loc = ranks[0]->kv_heads_;
        std::vector<std::vector<std::vector<float>>> rank_vn(world);
        run_parallel([&](int r) {
          auto* impl = ranks[r];
          rank_vn[r].resize(8);
          const size_t n_vn = static_cast<size_t>(kvh_loc) * v_count;
          impl->ensure_visual_score_buf(n_vn);
          for (int j = 0; j < 8; ++j) {
            const int slot = 5 + 6 * j;
            const int32_t* slot_bt =
                impl->d_block_table_ +
                static_cast<size_t>(slot) * impl->kv_layout_.block_table_stride;
            if (!impl->fp8_kv_) {
              launch_visual_shared_vnorms(impl->v_pool_, slot_bt, kvh_loc,
                                          kHeadDim, prev_start, v_count,
                                          impl->d_vis_scores_, impl->stream_);
            } else {
              launch_visual_shared_vnorms_fp8(
                  impl->v_pool_fp8_, impl->v_scale_pool_, slot_bt, kvh_loc,
                  kHeadDim, prev_start, v_count, impl->d_vis_scores_,
                  impl->stream_);
            }
            rank_vn[r][j].resize(n_vn);
            INK_CUDA_CHECK(cudaMemcpyAsync(
                rank_vn[r][j].data(), impl->d_vis_scores_,
                n_vn * sizeof(float), cudaMemcpyDeviceToHost, impl->stream_));
          }
          INK_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
        });
        leaving_vnorms.resize(8);
        for (int j = 0; j < 8; ++j) {
          leaving_vnorms[j].resize(static_cast<size_t>(kKVHeads) * v_count);
          for (int r = 0; r < world; ++r) {
            std::memcpy(
                leaving_vnorms[j].data() +
                    static_cast<size_t>(r * kvh_loc) * v_count,
                rank_vn[r][j].data(),
                static_cast<size_t>(kvh_loc) * v_count * sizeof(float));
          }
        }
      }
    }

    const auto plans = sess0.ctrl->step_evict(
        leaving_vnorms.empty() ? nullptr : &leaving_vnorms);
    const bool do_compact = (!plans.empty() && plans[0].changed);
    const int old_len = ranks[0]->cur_pos_;
    if (do_compact) {
      const auto& keep_cols = plans[0].keep_cols[0];
      run_parallel([&](int r) {
        ranks[r]->compact_live_kv_with_keep_cols(keep_cols, old_len, track_mtp);
      });
      sess0.stats.compactions += 1;
      sess0.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    const double compact_ms = ms_since(t_cmp0);

    run_parallel([&](int r) {
      auto* impl = ranks[r];
      auto& sess = impl->visual_sessions_.at(session_id);
      sess.live_len = impl->cur_pos_;
      impl->live_visual_session_id_ = session_id;
    });

    sess0.stats.frames_ingested += 1;
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.over_base_max = sess0.ctrl->stats().over_base_max;
    sess0.stats.last_vision_ms = pv.vision_ms;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.last_compact_ms = compact_ms;
    sess0.stats.last_entropy_mass = ent_cnt > 0 ? (ent_sum / ent_cnt) : 0.0;
    sess0.stats.resident_tier = "L1_HBM3";
    return sess0.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_append_text(
      const std::string& session_id, const std::vector<int>& text_token_ids) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) {
      throw std::runtime_error("stream_visual_append_text: unknown session " +
                               session_id);
    }
    if (text_token_ids.empty()) return it0->second.stats;
    auto& sess0 = it0->second;
    const bool track_mtp =
        ranks[0]->enable_mtp_ && ranks[0]->mw_.loaded && sess0.track_mtp;
    const int m = static_cast<int>(text_token_ids.size());
    const auto t0 = std::chrono::steady_clock::now();
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      impl->moe_grouped_prefill_ = env_flag("UMM_INKLING2_GROUPED_TEXT", true);
      impl->ensure_visual_session_resident(session_id, track_mtp);
      if (impl->cur_pos_ + m + 64 > impl->max_seq_) {
        throw std::runtime_error(
            "stream_visual_append_text: tokens exceed max_seq headroom");
      }
      impl->ensure_workspace(std::max(m, kMtpBlockSize));
      (void)impl->prefill_slice(text_token_ids.data(), impl->cur_pos_, m,
                                track_mtp);
    });
    const double prefill_ms = ms_since(t0);

    (void)sess0.ctrl->begin_chunk(text_token_ids, /*pin=*/true);
    const auto plans = sess0.ctrl->step_evict(nullptr);
    if (!plans.empty() && plans[0].changed) {
      const auto& keep_cols = plans[0].keep_cols[0];
      const int old_len = ranks[0]->cur_pos_;
      run_parallel([&](int r) {
        ranks[r]->compact_live_kv_with_keep_cols(keep_cols, old_len, track_mtp);
      });
      sess0.stats.compactions += 1;
      sess0.stats.evicted_tokens +=
          std::max(0, old_len - static_cast<int>(keep_cols.size()));
    }
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      auto& sess = impl->visual_sessions_.at(session_id);
      sess.live_len = impl->cur_pos_;
      impl->live_visual_session_id_ = session_id;
    });
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.over_base_max = sess0.ctrl->stats().over_base_max;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.resident_tier = "L1_HBM3";
    return sess0.stats;
  }

  Engine::StreamVisualMemoryStats stream_visual_offload(
      const std::string& session_id, bool spill_to_l3 = false) {
    size_t total_bytes = 0;
    std::vector<size_t> rank_bytes(world, 0);
    Engine::StreamVisualMemoryStats s0;
    run_parallel([&](int r) {
      auto st = ranks[r]->stream_visual_offload(session_id, spill_to_l3);
      rank_bytes[r] = st.offload_bytes;
      if (r == 0) s0 = std::move(st);
    });
    for (size_t b : rank_bytes) total_bytes += b;
    s0.offload_bytes = total_bytes;
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 != ranks[0]->visual_sessions_.end()) {
      it0->second.stats.offload_bytes = total_bytes;
    }
    return s0;
  }

  // Wave 140: Full-duplex mid-decode live video frame injection across all TP
  // ranks! Pauses decode for ~11.4 ms, appends [cur_tok, <|end_message|>, new
  // frame tokens + ViT embeddings] directly onto cur_pos_ across GPUs 0..W-1
  // with 0 re-prefill, syncs DFlash2 ctx KV, runs PR #1 visual_shared budget
  // check, and returns the exact next continuation token from updated logits.
  bool inject_live_frame_mid_decode(
      const std::string& session_id, int cur_tok,
      const Engine::Impl::PendingLiveVisualFrame& live_f, bool run_mtp,
      int& next_tok_out) {
    auto it0 = ranks[0]->visual_sessions_.find(session_id);
    if (it0 == ranks[0]->visual_sessions_.end()) return false;
    auto& sess0 = it0->second;

    std::vector<int> bridge_ids;
    bridge_ids.reserve(live_f.frame_token_ids.size() + 4);
    constexpr int kKvModelId = 200001;  // <|message_model|>
    if (cur_tok >= 0 && cur_tok != kEosId && cur_tok != kKvEndMessageId &&
        cur_tok != kKvModelId) {
      bridge_ids.push_back(cur_tok);
      bridge_ids.push_back(kKvEndMessageId);
    } else if (cur_tok != kKvModelId) {
      bridge_ids.push_back(kKvEndMessageId);
    }
    bridge_ids.insert(bridge_ids.end(), live_f.frame_token_ids.begin(),
                      live_f.frame_token_ids.end());

    INK_CUDA_CHECK(cudaSetDevice(gpus[0]));
    const std::vector<ImageInput> imgs{live_f.image};
    const auto pv = ranks[0]->prepare_vision_inputs(bridge_ids, imgs);
    const int m = static_cast<int>(pv.expanded_ids.size());
    if (ranks[0]->cur_pos_ + m + 32 > ranks[0]->max_seq_) return false;
    broadcast_vision_from_rank0(pv.num_vision_tokens);

    const int start_pos = ranks[0]->cur_pos_;
    const auto t_pre0 = std::chrono::steady_clock::now();
    int sampled_tok = -1;
    run_parallel([&](int r) {
      auto* impl = ranks[r];
      impl->moe_grouped_prefill_ = true;
      impl->ensure_workspace(std::max(m, kMtpBlockSize));
      std::vector<int> pos_h(m);
      for (int i = 0; i < m; ++i) pos_h[i] = start_pos + i;
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_ids_, pv.expanded_ids.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(impl->d_pos_, pos_h.data(),
                                     m * sizeof(int), cudaMemcpyHostToDevice,
                                     impl->stream_));
      impl->forward_body(m, start_pos, nullptr, false, run_mtp, false, false,
                         impl->vision_embeds_dev_, impl->vision_pos_dev_,
                         pv.num_vision_tokens);
      if (run_mtp) impl->mtp_inject_ctx(start_pos, m);
      if (r == 0) {
        INK_CUDA_CHECK(cudaMemcpyAsync(impl->h_pinned_argmax_, impl->d_argmax_,
                                       sizeof(int), cudaMemcpyDeviceToHost,
                                       impl->stream_));
      }
      INK_CUDA_CHECK(cudaStreamSynchronize(impl->stream_));
      impl->cur_pos_ = start_pos + m;
      auto& sr = impl->visual_sessions_.at(session_id);
      sr.live_len = impl->cur_pos_;
      impl->live_visual_session_id_ = session_id;
      if (r == 0) sampled_tok = *impl->h_pinned_argmax_;
    });
    const double prefill_ms = ms_since(t_pre0);

    if (sess0.ctrl) {
      const int ctrl_prev = sess0.stats.cur_tokens;
      const int prefix_added = std::max(0, start_pos - ctrl_prev);
      if (prefix_added > 0) {
        std::vector<int> pad_ids(static_cast<size_t>(prefix_added),
                                 kKvEndMessageId);
        (void)sess0.ctrl->begin_chunk(pad_ids);
      }
      (void)sess0.ctrl->begin_chunk(pv.expanded_ids);
      const auto plans = sess0.ctrl->step_evict(nullptr);
      if (!plans.empty() && plans[0].changed) {
        const auto& keep_cols = plans[0].keep_cols[0];
        const int old_len = ranks[0]->cur_pos_;
        run_parallel([&](int r) {
          ranks[r]->compact_live_kv_with_keep_cols(keep_cols, old_len, run_mtp);
          auto& sr = ranks[r]->visual_sessions_.at(session_id);
          sr.live_len = ranks[r]->cur_pos_;
          ranks[r]->live_visual_session_id_ = session_id;
        });
        sess0.stats.compactions += 1;
        sess0.stats.evicted_tokens +=
            std::max(0, old_len - static_cast<int>(keep_cols.size()));
      }
    }
    sess0.stats.frames_ingested += 1;
    sess0.stats.live_frames_injected += 1;
    sess0.stats.cur_tokens = ranks[0]->cur_pos_;
    sess0.stats.last_vision_ms = pv.vision_ms;
    sess0.stats.last_prefill_ms = prefill_ms;
    sess0.stats.over_base_max =
        sess0.ctrl ? sess0.ctrl->stats().over_base_max : 0;
    next_tok_out = sampled_tok;
    return true;
  }

  GenResult stream_visual_query(const std::string& session_id,
                                const std::vector<int>& query_token_ids,
                                int max_new_tokens, bool use_mtp,
                                const TokenCallback& on_token,
                                const AbortCallback& abort_cb,
                                bool commit_to_stream = false,
                                const Engine::LiveFrameCallback& on_live_frame = nullptr,
                                const ImageInput* attached_image = nullptr) {
    if (!ranks[0]->use_cuda_graph_) {
      const bool need_sync = (on_token != nullptr || abort_cb != nullptr);
      bind_abort_sync(need_sync);
      GenResult r0;
      try {
        run_parallel([&](int r) {
          GenResult rr = ranks[r]->stream_visual_query(
              session_id, query_token_ids, max_new_tokens, use_mtp,
              (r == 0) ? on_token : TokenCallback{},
              (r == 0) ? abort_cb : AbortCallback{}, commit_to_stream,
              (r == 0) ? on_live_frame : Engine::LiveFrameCallback{},
              attached_image);
          if (r == 0) r0 = std::move(rr);
        });
      } catch (...) {
        bind_abort_sync(false);
        throw;
      }
      bind_abort_sync(false);
      return r0;
    }
    if (abort_cb && abort_cb()) {
      throw GenerationAborted("aborted before stream_visual_query");
    }
    ranks[0]->clear_pending_live_frame(session_id);
    GenResult r0;
    int first_tok = 0;
    bool run_mtp = false;
    int clamped_max_new = max_new_tokens;
    std::vector<int> expanded_q0;
    run_parallel([&](int r) {
      GenResult rr;
      int tok = 0;
      int lim = max_new_tokens;
      std::vector<int> exp_q;
      const bool rm = ranks[r]->prefill_for_visual_query(
          session_id, query_token_ids, lim, use_mtp, rr, tok, AbortCallback{},
          commit_to_stream, attached_image, (r == 0) ? &exp_q : nullptr);
      if (r == 0) {
        r0 = std::move(rr);
        first_tok = tok;
        run_mtp = rm;
        clamped_max_new = lim;
        expanded_q0 = std::move(exp_q);
      }
    });
    bool callback_stopped = false;
    bool external_aborted = false;
    try {
      run_decode_loop_fast(first_tok, clamped_max_new, run_mtp, r0, on_token,
                           abort_cb, nullptr,
                           commit_to_stream ? &session_id : nullptr,
                           on_live_frame);
    } catch (const GenerationAborted&) {
      if (abort_cb && abort_cb()) {
        external_aborted = true;
      } else {
        callback_stopped = true;
      }
    }
    if (commit_to_stream) {
      if (external_aborted &&
          (r0.ids.empty() || Engine::Impl::is_degenerate_repetition(r0.ids))) {
        run_parallel([&](int r) {
          ranks[r]->rollback_visual_turn_to_live_len(session_id, run_mtp);
        });
        throw GenerationAborted("barge-in rolled back empty/degenerate turn");
      }
      // Commit closing token across all ranks in parallel (INCLUDING graceful
      // partial-output commit on human barge-in so nothing spoken/shown is lost!),
      // update rank 0's controller, and compact across all ranks only if needed.
      const int prev_cur =
          ranks[0]->visual_sessions_.at(session_id).stats.cur_tokens;
      run_parallel([&](int r) {
        ranks[r]->commit_visual_turn_end(session_id, query_token_ids, r0.ids,
                                         run_mtp, /*update_ctrl=*/false);
      });
      auto& sess0 = ranks[0]->visual_sessions_.at(session_id);
      const int old_len = ranks[0]->cur_pos_;
      const int added = old_len - prev_cur;
      if (added > 0 && sess0.ctrl) {
        std::vector<int> committed_ids;
        committed_ids.reserve(static_cast<size_t>(added));
        for (size_t i = 0; i < query_token_ids.size() &&
                           static_cast<int>(committed_ids.size()) < added;
             ++i) {
          committed_ids.push_back(query_token_ids[i]);
        }
        for (size_t i = 0;
             i < r0.ids.size() && static_cast<int>(committed_ids.size()) < added;
             ++i) {
          committed_ids.push_back(r0.ids[i]);
        }
        while (static_cast<int>(committed_ids.size()) < added) {
          committed_ids.push_back(kKvEndMessageId);
        }
        (void)sess0.ctrl->begin_chunk(committed_ids, /*pin=*/true);
        const auto plans = sess0.ctrl->step_evict(nullptr);
        if (!plans.empty() && plans[0].changed) {
          const auto& keep_cols = plans[0].keep_cols[0];
          run_parallel([&](int r) {
            ranks[r]->compact_live_kv_with_keep_cols(keep_cols, old_len,
                                                     run_mtp);
            auto& sr = ranks[r]->visual_sessions_.at(session_id);
            sr.live_len = ranks[r]->cur_pos_;
            ranks[r]->live_visual_session_id_ = session_id;
          });
          sess0.stats.compactions += 1;
          sess0.stats.evicted_tokens +=
              std::max(0, old_len - static_cast<int>(keep_cols.size()));
        }
      }
      sess0.stats.cur_tokens = ranks[0]->cur_pos_;
      sess0.stats.over_base_max =
          sess0.ctrl ? sess0.ctrl->stats().over_base_max : 0;
      if (external_aborted) {
        throw GenerationAborted("barge-in committed partial visual stream");
      }
      if (callback_stopped) return r0;
    } else if (external_aborted || callback_stopped) {
      throw GenerationAborted("aborted by stream callback");
    }
    return r0;
  }
};

Engine::Engine(const std::string& model_dir, int gpu, int max_seq,
               bool enable_mtp, bool use_cuda_graph)
    : impl_(std::make_unique<Impl>(model_dir, gpu, max_seq, enable_mtp,
                                   use_cuda_graph)) {}

Engine::Engine(const std::string& model_dir, const std::vector<int>& tp_gpus,
               int max_seq, bool enable_mtp, bool use_cuda_graph) {
  if (tp_gpus.empty()) {
    throw std::invalid_argument("tp_gpus must be non-empty");
  }
  if (tp_gpus.size() == 1) {
    impl_ = std::make_unique<Impl>(model_dir, tp_gpus[0], max_seq, enable_mtp,
                                   use_cuda_graph);
  } else {
    full_tp_ = std::make_unique<FullTpCluster>(
        model_dir, tp_gpus, max_seq, enable_mtp, use_cuda_graph, impl_);
  }
}

Engine::~Engine() {
  if (full_tp_) {
    full_tp_->shutdown_ranks(impl_);
    full_tp_.reset();
  }
  impl_.reset();
}

GenResult Engine::generate(const std::vector<int>& prompt_ids,
                           int max_new_tokens, bool use_mtp,
                           TokenCallback on_token, AbortCallback abort_cb) {
  if (full_tp_) {
    return full_tp_->generate(prompt_ids, max_new_tokens, use_mtp, on_token,
                              abort_cb);
  }
  return impl_->generate(prompt_ids, max_new_tokens, use_mtp, on_token,
                         abort_cb);
}

GenResult Engine::generate_with_images(const std::vector<int>& prompt_ids,
                                       const std::vector<ImageInput>& images,
                                       int max_new_tokens, bool use_mtp,
                                       TokenCallback on_token,
                                       AbortCallback abort_cb) {
  if (full_tp_) {
    return full_tp_->generate_with_images(prompt_ids, images, max_new_tokens,
                                          use_mtp, on_token, abort_cb);
  }
  return impl_->generate_with_images(prompt_ids, images, max_new_tokens,
                                     use_mtp, on_token, abort_cb);
}

std::vector<float> Engine::forward_logits(const std::vector<int>& ids,
                                          bool first_call) {
  if (full_tp_) return full_tp_->forward_logits(ids, first_call);
  return impl_->forward_logits(ids, first_call);
}

std::vector<float> Engine::forward_logits_with_images(
    const std::vector<int>& prompt_ids,
    const std::vector<ImageInput>& images, bool first_call) {
  if (full_tp_) {
    return full_tp_->forward_logits_with_images(prompt_ids, images, first_call);
  }
  return impl_->forward_logits_with_images(prompt_ids, images, first_call);
}

bool Engine::vision_encoder_loaded() const {
  return impl_->vision_encoder_loaded();
}

void Engine::clear_prefix_cache() {
  if (full_tp_) {
    full_tp_->run_parallel([&](int r) { full_tp_->ranks[r]->clear_prefix_cache(); });
    return;
  }
  impl_->clear_prefix_cache();
}
double Engine::load_ms() const { return impl_->load_ms_; }
size_t Engine::peak_bytes() const { return impl_->peak_bytes_; }

Engine::KvPageGeometry Engine::kv_page_geometry() const {
  return impl_->kv_page_geometry();
}
void Engine::export_kv_page(int slot, int logical_block, void* host_dst,
                            size_t dst_bytes) const {
  impl_->export_kv_page(slot, logical_block, host_dst, dst_bytes);
}
int Engine::preload_prefix(const std::vector<int>& prefix_ids, bool use_mtp) {
  if (full_tp_) return full_tp_->preload_prefix(prefix_ids, use_mtp);
  return impl_->preload_prefix(prefix_ids, use_mtp);
}

Engine::KernelReloadResult Engine::reload_kernels_cubin(
    const std::string& cubin_path, const std::string& expected_sha256) {
  return impl_->reload_kernels_cubin(cubin_path, expected_sha256);
}
Engine::KernelReloadResult Engine::rollback_kernels_cubin() {
  return impl_->rollback_kernels_cubin();
}
std::string Engine::hot_reload_status_json() const {
  return impl_->hot_reload_status_json();
}

bool Engine::enable_tp_markov(const std::vector<int>& tp_gpus) {
  if (full_tp_) return true;
  return impl_->enable_tp_markov(tp_gpus);
}
int Engine::tp_markov_world_size() const {
  if (full_tp_) return full_tp_->world;
  return impl_->tp_markov_world_size();
}
int Engine::full_tp_world_size() const {
  return full_tp_ ? full_tp_->world : 1;
}

Engine::StreamVisualMemoryStats Engine::stream_visual_reset(
    const std::string& session_id, const std::vector<int>& system_prefix_ids,
    const StreamVisualMemoryConfig& cfg) {
  if (full_tp_) {
    return full_tp_->stream_visual_reset(session_id, system_prefix_ids, cfg);
  }
  return impl_->stream_visual_reset(session_id, system_prefix_ids, cfg);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_append_frame(
    const std::string& session_id, const std::vector<int>& frame_token_ids,
    const ImageInput& frame_image) {
  if (full_tp_) {
    return full_tp_->stream_visual_append_frame(session_id, frame_token_ids,
                                                frame_image);
  }
  return impl_->stream_visual_append_frame(session_id, frame_token_ids,
                                           frame_image);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_append_text(
    const std::string& session_id, const std::vector<int>& text_token_ids) {
  if (full_tp_) {
    return full_tp_->stream_visual_append_text(session_id, text_token_ids);
  }
  return impl_->stream_visual_append_text(session_id, text_token_ids);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_offload(
    const std::string& session_id, bool spill_to_l3) {
  if (full_tp_) {
    return full_tp_->stream_visual_offload(session_id, spill_to_l3);
  }
  return impl_->stream_visual_offload(session_id, spill_to_l3);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_fork(
    const std::string& src_session_id, const std::string& dst_session_id) {
  if (full_tp_) {
    Engine::StreamVisualMemoryStats out;
    full_tp_->run_parallel([&](int r) {
      auto st = full_tp_->ranks[r]->stream_visual_fork(src_session_id,
                                                       dst_session_id);
      if (r == 0) out = std::move(st);
    });
    return out;
  }
  return impl_->stream_visual_fork(src_session_id, dst_session_id);
}

Engine::KvIpcDescriptor Engine::stream_visual_export_ipc(
    const std::string& session_id) {
  return impl_->stream_visual_export_ipc(session_id);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_import_ipc(
    const std::string& dst_session_id, const KvIpcDescriptor& desc,
    const StreamVisualMemoryConfig& cfg) {
  return impl_->stream_visual_import_ipc(dst_session_id, desc, cfg);
}

Engine::KvGdrEndpoint Engine::stream_visual_gdr_init(
    const std::string& ib_dev, int gid_index, int num_qps, size_t slab_bytes) {
  return impl_->stream_visual_gdr_init(ib_dev, gid_index, num_qps, slab_bytes);
}

void Engine::stream_visual_gdr_connect(const KvGdrEndpoint& remote) {
  impl_->stream_visual_gdr_connect(remote);
}

Engine::KvGdrDescriptor Engine::stream_visual_export_gdr(
    const std::string& session_id) {
  return impl_->stream_visual_export_gdr(session_id);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_import_gdr(
    const std::string& dst_session_id, const KvGdrDescriptor& desc,
    const StreamVisualMemoryConfig& cfg, double* out_rdma_ms,
    double* out_unpack_ms) {
  return impl_->stream_visual_import_gdr(dst_session_id, desc, cfg, out_rdma_ms,
                                         out_unpack_ms);
}

uint64_t Engine::enqueue_live_visual_frame(const std::string& session_id,
                                           std::vector<int> frame_token_ids,
                                           ImageInput frame_image) {
  return impl_->enqueue_live_visual_frame(session_id, std::move(frame_token_ids),
                                          std::move(frame_image));
}

GenResult Engine::stream_visual_query(const std::string& session_id,
                                      const std::vector<int>& query_token_ids,
                                      int max_new_tokens, bool use_mtp,
                                      TokenCallback on_token,
                                      AbortCallback abort_cb,
                                      bool commit_to_stream,
                                      LiveFrameCallback on_live_frame,
                                      const ImageInput* attached_image) {
  if (full_tp_) {
    return full_tp_->stream_visual_query(session_id, query_token_ids,
                                         max_new_tokens, use_mtp, on_token,
                                         abort_cb, commit_to_stream,
                                         std::move(on_live_frame),
                                         attached_image);
  }
  return impl_->stream_visual_query(session_id, query_token_ids, max_new_tokens,
                                    use_mtp, on_token, abort_cb,
                                    commit_to_stream, std::move(on_live_frame),
                                    attached_image);
}

Engine::StreamVisualMemoryStats Engine::stream_visual_stats(
    const std::string& session_id) const {
  return impl_->stream_visual_stats(session_id);
}

void Engine::stream_visual_drop(const std::string& session_id) {
  if (full_tp_) {
    full_tp_->run_parallel([&](int r) {
      full_tp_->ranks[r]->stream_visual_drop(session_id);
    });
    return;
  }
  impl_->stream_visual_drop(session_id);
}

struct FullTpRole {
  int rank = 0;
  int world = 1;
  const tp::NvSwitchP2pGroup* group = nullptr;
};

}  // namespace umminfer::inkling2
