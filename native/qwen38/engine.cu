// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B hybrid decoder: 64 dense layers, 3:1 gated-delta-net to full
// attention, partial mRoPE, dense SwiGLU, 27-block ViT with patch merger.
#include "engine.hpp"

#include <cuda_runtime.h>

#include "common/cuda_kernel_hotload.hpp"
#include "common/cuda_request_allocator.hpp"
#include "common/hopper_gemm.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "decode_helpers.hpp"
#include "prefix_cache.hpp"
#include "qwen38_ops.hpp"
#include "safetensors_mmap.hpp"
#include "sampling.hpp"

namespace umminfer::qwen38 {
namespace {

constexpr int kLayers = 64;
constexpr int kHidden = 5120;
constexpr int kQHeads = 24;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 256;
constexpr int kInter = 17408;
constexpr int kVocab = 248320;
constexpr float kEps = 1e-6f;
constexpr int kRotaryDim = 64;  // 256 * partial_rotary_factor 0.25
constexpr int kLKH = 16;   // linear key heads
constexpr int kLVH = 48;   // linear value heads
constexpr int kLKD = 128;
constexpr int kLVD = 128;
constexpr int kKeyDim = kLKH * kLKD;      // 2048
constexpr int kValueDim = kLVH * kLVD;    // 6144
constexpr int kConvDim = 2 * kKeyDim + kValueDim;  // 10240
constexpr int kConvK = 4;

constexpr int kVisBlocks = 27;
constexpr int kVisH = 1152;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;
constexpr int kVisInter = 4304;
constexpr int kVisOut = 5120;
constexpr int kPatchDim = 3 * 2 * 16 * 16;  // 1536
constexpr int kPosSide = 48;
constexpr int kVisTokenCap = 4096;
constexpr float kVisRopeTheta = 10000.0f;

constexpr int kEos = 248046;       // <|im_end|>
constexpr int kEndOfText = 248044; // <|endoftext|>

bool is_eos(int id) { return id == kEos || id == kEndOfText; }

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Tensor {
  const void* ptr = nullptr;
  std::string dtype;
};

void write_file(const std::string& dir, const std::string& name, const void* host,
                size_t bytes) {
  std::ofstream f(dir + "/" + name, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + dir + "/" + name);
  f.write(static_cast<const char*>(host), static_cast<std::streamsize>(bytes));
}

// mRoPE channel rule for the 32 half-slots: H occupies i%3==1 up to 33,
// W occupies i%3==2 up to 30, everything else takes the text position.
void build_text_rope(const double (&inv)[kTextRotaryHalf],
                     const MRoPEPositions& p, int begin, int count,
                     std::vector<Bf16>* cos, std::vector<Bf16>* sin) {
  cos->resize(static_cast<size_t>(count) * kRotaryDim);
  sin->resize(cos->size());
  for (int r = 0; r < count; ++r) {
    const size_t row = static_cast<size_t>(begin + r);
    fill_text_rope_row(inv, p.t[row], p.h[row], p.w[row],
                       cos->data() + static_cast<size_t>(r) * kRotaryDim,
                       sin->data() + static_cast<size_t>(r) * kRotaryDim);
  }
}

// Vision axial 2D rope, fp32 table [tokens, 72], merge-block token order.
void build_vision_rope(int grid_h, int grid_w, std::vector<float>* cos,
                       std::vector<float>* sin) {
  const int half = kVisHeadDim / 2;  // 36
  const int freqs = half / 2;        // 18
  std::vector<double> inv(freqs);
  for (int i = 0; i < freqs; ++i)
    inv[i] = 1.0 / std::pow(static_cast<double>(kVisRopeTheta),
                            static_cast<double>(2 * i) / half);
  const int gh2 = grid_h / 2, gw2 = grid_w / 2;
  const int tokens = grid_h * grid_w;
  cos->assign(static_cast<size_t>(tokens) * kVisHeadDim, 0.0f);
  sin->assign(cos->size(), 0.0f);
  int row = 0;
  for (int br = 0; br < gh2; ++br)
    for (int bc = 0; bc < gw2; ++bc)
      for (int ir = 0; ir < 2; ++ir)
        for (int ic = 0; ic < 2; ++ic, ++row) {
          const int r = br * 2 + ir, c = bc * 2 + ic;
          float* cr = cos->data() + static_cast<size_t>(row) * kVisHeadDim;
          float* sr = sin->data() + static_cast<size_t>(row) * kVisHeadDim;
          for (int j = 0; j < freqs; ++j) {
            const double ah = r * inv[j], aw = c * inv[j];
            cr[j] = static_cast<float>(std::cos(ah));
            sr[j] = static_cast<float>(std::sin(ah));
            cr[freqs + j] = static_cast<float>(std::cos(aw));
            sr[freqs + j] = static_cast<float>(std::sin(aw));
          }
          for (int j = 0; j < half; ++j) {
            cr[half + j] = cr[j];
            sr[half + j] = sr[j];
          }
        }
  if (row != tokens) throw std::runtime_error("vision rope token count mismatch");
}

// Bilinear resampling of the learned 48x48 position grid with
// align_corners=True, in the same merge-block order as the patch rows.
std::vector<Bf16> interpolate_pos_embed(const std::vector<Bf16>& table, int grid_h,
                                        int grid_w) {
  const int tokens = grid_h * grid_w;
  const int gh2 = grid_h / 2, gw2 = grid_w / 2;
  std::vector<Bf16> out(static_cast<size_t>(tokens) * kVisH);
  std::vector<float> idx_h(grid_h), idx_w(grid_w);
  for (int i = 0; i < grid_h; ++i)
    idx_h[i] = grid_h > 1 ? static_cast<float>(i) * (kPosSide - 1) / (grid_h - 1) : 0.0f;
  for (int i = 0; i < grid_w; ++i)
    idx_w[i] = grid_w > 1 ? static_cast<float>(i) * (kPosSide - 1) / (grid_w - 1) : 0.0f;
  int row = 0;
  for (int br = 0; br < gh2; ++br)
    for (int bc = 0; bc < gw2; ++bc)
      for (int ir = 0; ir < 2; ++ir)
        for (int ic = 0; ic < 2; ++ic, ++row) {
          const int h = br * 2 + ir, w = bc * 2 + ic;
          const float sh = idx_h[h], sw = idx_w[w];
          const int h0 = static_cast<int>(std::floor(sh));
          const int w0 = static_cast<int>(std::floor(sw));
          const int h1 = std::min(h0 + 1, kPosSide - 1);
          const int w1 = std::min(w0 + 1, kPosSide - 1);
          const float fh = sh - h0, fw = sw - w0;
          Bf16* orow = out.data() + static_cast<size_t>(row) * kVisH;
          for (int d = 0; d < kVisH; ++d) {
            const float v00 = float(table[static_cast<size_t>(h0 * kPosSide + w0) * kVisH + d]);
            const float v01 = float(table[static_cast<size_t>(h0 * kPosSide + w1) * kVisH + d]);
            const float v10 = float(table[static_cast<size_t>(h1 * kPosSide + w0) * kVisH + d]);
            const float v11 = float(table[static_cast<size_t>(h1 * kPosSide + w1) * kVisH + d]);
            const float v = (1 - fh) * (1 - fw) * v00 + (1 - fh) * fw * v01 +
                            fh * (1 - fw) * v10 + fh * fw * v11;
            orow[d] = Bf16(v);
          }
        }
  return out;
}

}  // namespace

// One queued batch request plus its decode progress. The batch thread owns
// every field after `req`; the calling thread reads `result` and `error` only
// after `done` is set under `mu`.
struct BatchJob {
  BatchRequest req;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  GenResult result;
  std::exception_ptr error;
  int slot = -1;
  uint64_t media_hash = 0;  // compute_media_hash(req.image), computed on caller thread
  // Tokens this job takes from the prefix snapshot instead of prefilling.
  // Resolved once, before the job joins a group, so grouping can key on the
  // rows it will actually compute.
  int prefix = 0;
  int prefix_pos_next = 0;  // MRoPE counter immediately after `prefix` tokens
  int seq_len = 0;   // tokens already in the KV cache
  int next_pos = 0;  // mRoPE position of next_token
  int next_token = 0;
  // Seeded on the calling thread before the job is queued, so a request's
  // sampling sequence depends only on its own seed. The batch thread is the
  // only reader.
  std::mt19937_64 rng{0};
  std::chrono::steady_clock::time_point decode_started;
};

struct W4A8Weight {
  uint32_t* qw = nullptr;
  __nv_bfloat16* scales = nullptr;
};

struct LayerWeights {
  const Bf16* input_norm = nullptr;
  const Bf16* post_attn_norm = nullptr;
  const Bf16* mlp_gate = nullptr;
  const Bf16* mlp_up = nullptr;
  const Bf16* mlp_down = nullptr;
  // Linear-attention weights (populated when layer % 4 != 3).
  const Bf16* in_proj_qkv = nullptr;
  const Bf16* in_proj_z = nullptr;
  const Bf16* in_proj_b = nullptr;
  const Bf16* in_proj_a = nullptr;
  const Bf16* conv1d = nullptr;
  const float* A_log = nullptr;
  const float* dt_bias = nullptr;
  const Bf16* linear_norm = nullptr;
  const Bf16* linear_out_proj = nullptr;
  // Full-attention weights (populated when layer % 4 == 3).
  const Bf16* q_proj = nullptr;
  const Bf16* k_proj = nullptr;
  const Bf16* v_proj = nullptr;
  const Bf16* q_norm = nullptr;
  const Bf16* k_norm = nullptr;
  const Bf16* o_proj = nullptr;
  // Optional Hopper W4A8-DP4A quantized views for extreme single-stream decode
  // (allocated only when UMM_QWEN38_QUANT=w4a8 or w4a8_all).
  W4A8Weight w4_mlp_gate{};
  W4A8Weight w4_mlp_up{};
  W4A8Weight w4_mlp_down{};
  W4A8Weight w4_in_proj_qkv{};
  W4A8Weight w4_in_proj_z{};
  W4A8Weight w4_in_proj_b{};
  W4A8Weight w4_in_proj_a{};
  W4A8Weight w4_linear_out_proj{};
  W4A8Weight w4_q_proj{};
  W4A8Weight w4_k_proj{};
  W4A8Weight w4_v_proj{};
  W4A8Weight w4_o_proj{};
};

struct VisionBlockWeights {
  const Bf16* norm1_w = nullptr;
  const Bf16* norm1_b = nullptr;
  const Bf16* qkv_w = nullptr;
  const Bf16* qkv_b = nullptr;
  const Bf16* proj_w = nullptr;
  const Bf16* proj_b = nullptr;
  const Bf16* norm2_w = nullptr;
  const Bf16* norm2_b = nullptr;
  const Bf16* fc1_w = nullptr;
  const Bf16* fc1_b = nullptr;
  const Bf16* fc2_w = nullptr;
  const Bf16* fc2_b = nullptr;
};

struct VisionWeights {
  const Bf16* patch_w = nullptr;
  const Bf16* patch_b = nullptr;
  VisionBlockWeights blocks[kVisBlocks];
  const Bf16* merger_norm_w = nullptr;
  const Bf16* merger_norm_b = nullptr;
  const Bf16* merger_fc1_w = nullptr;
  const Bf16* merger_fc1_b = nullptr;
  const Bf16* merger_fc2_w = nullptr;
  const Bf16* merger_fc2_b = nullptr;
};

struct Engine::Impl {
  int gpu = 0;
  int max_seq = 8192;
  int batch_capacity = 1;
  std::unique_ptr<ShardedSafetensors> shards;
  std::unordered_map<std::string, Tensor> weights;
  // Pre-resolved weight pointer tables (host RAM only, zero GPU VRAM) so the
  // decode/prefill hot loops perform zero string allocations or hash lookups.
  const Bf16* embed_w = nullptr;
  const Bf16* final_norm_w = nullptr;
  const Bf16* lm_head_w = nullptr;
  LayerWeights layers[kLayers];
  VisionWeights vision_w;
  double rope_inv[kTextRotaryHalf]{};
  std::vector<Bf16> pos_table_host;  // [2304, 1152] learned vision position grid
  cudaStream_t stream = nullptr;

  // Continuous batching. Only the batch thread touches these after start.
  std::thread batch_thread;
  std::mutex queue_mu;
  std::condition_variable queue_cv;
  std::deque<std::shared_ptr<BatchJob>> queue;
  bool stopping = false;
  std::vector<std::shared_ptr<BatchJob>> active;
  std::vector<int> free_slots;
  Bf16* last_hidden = nullptr;  // [kMaxBatch][kHidden]
  int* argmax_idx = nullptr;    // [kMaxBatch]
  int* d_logit_rows = nullptr;  // [kMaxBatch] gather rows for the LM head

  // Pinned host staging buffers for decode-step H2D/D2H transfers (zero VRAM).
  int* h_ids = nullptr;          // [kMaxBatch]
  int* h_logit_rows = nullptr;   // [kMaxBatch]
  int* h_argmax = nullptr;       // [kMaxBatch]
  Bf16* h_mrope_cos = nullptr;   // [kMaxBatch * kRotaryDim]
  Bf16* h_mrope_sin = nullptr;   // [kMaxBatch * kRotaryDim]
  float* h_logits = nullptr;     // lazy [batch_capacity * kVocab] when sampling
  int* h_step_meta = nullptr;    // [3]: {token_id, kv_pos, rope_pos}

  // Fixed-shape m == 1 decode CUDA Graphs (one lazily captured handle per
  // cache slot, 0 extra weight/KV VRAM). Null when UMM_QWEN38_NO_GRAPH is set
  // or capture is unavailable.
  bool use_cuda_graph = true;
  // Opt-in Hopper SM90 W4A8-DP4A single-stream decode acceleration
  // (UMM_QWEN38_QUANT=w4a8 or w4a8_all). Default false preserves bit-exact BF16.
  bool use_w4a8_decode = false;
  bool use_w4a8_lm_head = false;
  W4A8Weight w4_lm_head{};
  std::vector<void*> w4_allocs;
  int8_t* d_w4_x_i8 = nullptr;
  int32_t* d_w4_x_bias32 = nullptr;
  float* d_w4_x_scale = nullptr;
  float* d_w4_partials = nullptr;
  cudaGraphExec_t decode_graphs[kMaxBatch]{};
  bool decode_graph_tried[kMaxBatch]{};
  // P3 O(1) CUDA Graph Guard (docs/hot-reload-architecture.md 3.3). Each
  // slot guard binds the captured exec to the logic generation and layout
  // epoch it was captured under. The active counters are bumped by the
  // hot-reload control path under the L3 drain barrier and read on the decode
  // thread with acquire loads.
  umminfer::native_hot_reload::CudaGraphGuard decode_graph_guards[kMaxBatch]{};
  std::atomic<uint64_t> active_logic_gen{1};
  std::atomic<uint64_t> active_layout_epoch{1};
  // Counter storage is the plain ABI DTO. Every read/write goes through the
  // guard_stat_* atomic_ref helpers below so the public inspection snapshot
  // is race-free against the decode thread's increments.
  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats{};
  // P3b L3 native .cubin kernel hot-reload state. `reload_mu` serializes
  // control-plane reload calls; `serial_exec_mu` drains batch_capacity==1
  // generate() calls; `reload_requested`/`reload_quiesced` drain batch_loop().
  std::mutex reload_mu;
  std::mutex serial_exec_mu;
  bool reload_requested = false;
  bool reload_quiesced = false;
  std::condition_variable reload_cv;
  umminfer::native_hot_reload::TwoPhaseCommitMachine tpc_machine;
  uint64_t next_reload_tx_id = 1;
  umminfer::native_common::HotKernelModule active_hot_mod;
  HotGemmTable active_hot_gemm_table{};
  std::string hot_gemm_sha256;
  double* d_rope_inv = nullptr;  // [kTextRotaryHalf] fp64 inv_freq (256 B)
  int* d_step_meta = nullptr;    // [3]: {token_id, kv_pos, rope_pos} (12 B)

  // Text workspaces.
  Bf16 *hidden = nullptr, *norm = nullptr, *qg = nullptr, *q = nullptr,
       *gate = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
  Bf16 *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_act = nullptr;
  Bf16 *mixed = nullptr, *z = nullptr, *b = nullptr,
       *a = nullptr, *core = nullptr, *gated = nullptr;
  float *qn = nullptr, *kn = nullptr, *beta = nullptr, *decay = nullptr;
  Bf16 *mrope_cos = nullptr, *mrope_sin = nullptr;
  float* logits = nullptr;
  int *d_ids = nullptr, *argmax_scratch = nullptr;

  // Caches.
  Bf16* kv = nullptr;            // [16 slots][2][max_seq][4][256]
  float* rec_state = nullptr;    // [48 linear layers][48][128][128]
  Bf16* conv_state = nullptr;    // [48][10240][3]

  // Prefix snapshot: the state a successful prefill (pure-text or multimodal)
  // leaves at its snapshot boundary. Allocated on the first snapshot so a
  // disabled cache never pays for it.
  bool prefix_cache = true;
  std::vector<int> cached_ids;
  int cached_len = 0;
  uint64_t cached_media_hash = 0;
  int cached_pos_next = 0;
  Bf16* kv_snap = nullptr;    // same layout as `kv` for one sequence
  float* rec_snap = nullptr;  // same size as `rec_state`
  Bf16* conv_snap = nullptr;  // same size as `conv_state`

  // Vision workspaces.
  Bf16 *d_pixels = nullptr, *v_hidden = nullptr, *v_norm = nullptr,
       *v_qkv = nullptr, *v_q = nullptr, *v_k = nullptr, *v_v = nullptr,
       *v_proj = nullptr, *v_mlp = nullptr, *v_pos = nullptr,
       *pooler = nullptr;
  float *v_rope_cos = nullptr, *v_rope_sin = nullptr;

  const Bf16* bf(const std::string& name) const {
    auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("missing tensor: " + name);
    if (it->second.dtype != "BF16")
      throw std::runtime_error("expected BF16: " + name + " got " + it->second.dtype);
    return static_cast<const Bf16*>(it->second.ptr);
  }
  const float* fp32(const std::string& name) const {
    auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("missing tensor: " + name);
    if (it->second.dtype != "F32")
      throw std::runtime_error("expected F32: " + name + " got " + it->second.dtype);
    return static_cast<const float*>(it->second.ptr);
  }

  void load_weights(const std::string& dir) {
    shards = std::make_unique<ShardedSafetensors>(dir);
    size_t bytes = 0;
    for (const auto& [name, info] : shards->tensors()) {
      const bool wanted = name.rfind("model.language_model.", 0) == 0 ||
                          name.rfind("model.visual.", 0) == 0 ||
                          name == "lm_head.weight";
      if (!wanted) continue;  // mtp.* is unused by plain autoregressive decoding
      if (info.dtype != "BF16" && info.dtype != "F32")
        throw std::runtime_error("unsupported dtype " + info.dtype + ": " + name);
      // A_log and dt_bias are consumed in fp32 by the reference; promote a
      // bf16 checkpoint tensor once instead of per token.
      auto ends_with = [](const std::string& s, const char* suf) {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
      };
      const bool promote =
          info.dtype == "BF16" && (ends_with(name, "A_log") || ends_with(name, "dt_bias"));
      void* d = nullptr;
      if (promote) {
        const size_t n = info.byte_size / sizeof(Bf16);
        std::vector<float> host(n);
        const Bf16* src = static_cast<const Bf16*>(shards->tensor_bytes(name));
        for (size_t i = 0; i < n; ++i) host[i] = float(src[i]);
        UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(&d, n * sizeof(float)));
        UMM_QWEN38_CUDA_CHECK(cudaMemcpy(d, host.data(), n * sizeof(float),
                                         cudaMemcpyHostToDevice));
        weights.emplace(name, Tensor{d, "F32"});
        bytes += n * sizeof(float);
      } else {
        UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(&d, info.byte_size));
        UMM_QWEN38_CUDA_CHECK(cudaMemcpy(d, shards->tensor_bytes(name), info.byte_size,
                                         cudaMemcpyHostToDevice));
        weights.emplace(name, Tensor{d, info.dtype});
        bytes += info.byte_size;
      }
    }
    std::fprintf(stderr, "loaded %zu tensors, %.2f GiB\n", weights.size(),
                 bytes / 1073741824.0);
    resolve_weights();
  }

  void resolve_weights() {
    init_text_rope_inv_freq(rope_inv);
    embed_w = bf("model.language_model.embed_tokens.weight");
    final_norm_w = bf("model.language_model.norm.weight");
    lm_head_w = bf("lm_head.weight");
    for (int l = 0; l < kLayers; ++l) {
      const std::string lp = "model.language_model.layers." + std::to_string(l);
      LayerWeights& lw = layers[l];
      lw.input_norm = bf(lp + ".input_layernorm.weight");
      lw.post_attn_norm = bf(lp + ".post_attention_layernorm.weight");
      lw.mlp_gate = bf(lp + ".mlp.gate_proj.weight");
      lw.mlp_up = bf(lp + ".mlp.up_proj.weight");
      lw.mlp_down = bf(lp + ".mlp.down_proj.weight");
      if ((l % 4) == 3) {
        lw.q_proj = bf(lp + ".self_attn.q_proj.weight");
        lw.k_proj = bf(lp + ".self_attn.k_proj.weight");
        lw.v_proj = bf(lp + ".self_attn.v_proj.weight");
        lw.q_norm = bf(lp + ".self_attn.q_norm.weight");
        lw.k_norm = bf(lp + ".self_attn.k_norm.weight");
        lw.o_proj = bf(lp + ".self_attn.o_proj.weight");
      } else {
        lw.in_proj_qkv = bf(lp + ".linear_attn.in_proj_qkv.weight");
        lw.in_proj_z = bf(lp + ".linear_attn.in_proj_z.weight");
        lw.in_proj_b = bf(lp + ".linear_attn.in_proj_b.weight");
        lw.in_proj_a = bf(lp + ".linear_attn.in_proj_a.weight");
        lw.conv1d = bf(lp + ".linear_attn.conv1d.weight");
        lw.A_log = fp32(lp + ".linear_attn.A_log");
        lw.dt_bias = fp32(lp + ".linear_attn.dt_bias");
        lw.linear_norm = bf(lp + ".linear_attn.norm.weight");
        lw.linear_out_proj = bf(lp + ".linear_attn.out_proj.weight");
      }
    }
    const std::string vp = "model.visual.";
    vision_w.patch_w = bf(vp + "patch_embed.proj.weight");
    vision_w.patch_b = bf(vp + "patch_embed.proj.bias");
    for (int blk = 0; blk < kVisBlocks; ++blk) {
      const std::string bp = vp + "blocks." + std::to_string(blk);
      VisionBlockWeights& bw = vision_w.blocks[blk];
      bw.norm1_w = bf(bp + ".norm1.weight");
      bw.norm1_b = bf(bp + ".norm1.bias");
      bw.qkv_w = bf(bp + ".attn.qkv.weight");
      bw.qkv_b = bf(bp + ".attn.qkv.bias");
      bw.proj_w = bf(bp + ".attn.proj.weight");
      bw.proj_b = bf(bp + ".attn.proj.bias");
      bw.norm2_w = bf(bp + ".norm2.weight");
      bw.norm2_b = bf(bp + ".norm2.bias");
      bw.fc1_w = bf(bp + ".mlp.linear_fc1.weight");
      bw.fc1_b = bf(bp + ".mlp.linear_fc1.bias");
      bw.fc2_w = bf(bp + ".mlp.linear_fc2.weight");
      bw.fc2_b = bf(bp + ".mlp.linear_fc2.bias");
    }
    vision_w.merger_norm_w = bf(vp + "merger.norm.weight");
    vision_w.merger_norm_b = bf(vp + "merger.norm.bias");
    vision_w.merger_fc1_w = bf(vp + "merger.linear_fc1.weight");
    vision_w.merger_fc1_b = bf(vp + "merger.linear_fc1.bias");
    vision_w.merger_fc2_w = bf(vp + "merger.linear_fc2.weight");
    vision_w.merger_fc2_b = bf(vp + "merger.linear_fc2.bias");
  }

  float* ensure_host_logits() {
    if (!h_logits) {
      UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
          reinterpret_cast<void**>(&h_logits),
          static_cast<size_t>(batch_capacity) * kVocab * sizeof(float)));
    }
    return h_logits;
  }

  void alloc() {
    UMM_QWEN38_CUDA_CHECK(cudaStreamCreate(&stream));
    UMM_QWEN38_CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void**>(&h_ids), kMaxBatch * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void**>(&h_logit_rows), kMaxBatch * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void**>(&h_argmax), kMaxBatch * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void**>(&h_mrope_cos),
        static_cast<size_t>(kMaxBatch) * kRotaryDim * sizeof(Bf16)));
    UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void**>(&h_mrope_sin),
        static_cast<size_t>(kMaxBatch) * kRotaryDim * sizeof(Bf16)));
    UMM_QWEN38_CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void**>(&h_step_meta), 3 * sizeof(int)));
    auto mb = [](Bf16** p, size_t n) {
      UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(p),
                                       n * sizeof(Bf16)));
    };
    auto mf = [](float** p, size_t n) {
      UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(p),
                                       n * sizeof(float)));
    };
    const size_t S = static_cast<size_t>(max_seq);
    mb(&hidden, S * kHidden);
    mb(&norm, S * kHidden);
    mb(&qg, S * kQHeads * kHeadDim * 2);
    mb(&q, S * kQHeads * kHeadDim);
    mb(&gate, S * kQHeads * kHeadDim);
    // The same buffers serve both attention kinds: full attention needs 1024
    // k/v values per token, a linear layer needs 2048 / 6144.  Each path uses
    // its own compact stride and stays inside its bound.
    mb(&k, S * std::max(kKvHeads * kHeadDim, kKeyDim));
    mb(&v, S * std::max(kKvHeads * kHeadDim, kValueDim));
    mb(&o, S * kHidden);
    mb(&mlp_gate, S * kInter);
    mb(&mlp_up, S * kInter);
    mb(&mlp_act, S * kInter);
    mb(&mixed, S * kConvDim);
    mb(&z, S * kValueDim);
    mb(&b, S * kLVH);
    mb(&a, S * kLVH);
    mb(&core, S * kValueDim);
    mb(&gated, S * kValueDim);
    mf(&qn, S * kLKH * kLKD);
    mf(&kn, S * kLKH * kLKD);
    mf(&beta, S * kLVH);
    mf(&decay, S * kLVH);
    mb(&mrope_cos, S * kRotaryDim);
    mb(&mrope_sin, S * kRotaryDim);
    // The text caches are indexed [sequence][layer][...]. Sequence 0 keeps the
    // exact layout the single-request executor used, so its kernels are
    // unchanged. batch_capacity == 1 allocates exactly one sequence.
    const size_t B = static_cast<size_t>(batch_capacity);
    const size_t rec_bytes = sizeof(float) * kLayers * kLVH * kLVD * kLVD;
    const size_t conv_bytes = sizeof(Bf16) * kLayers * kConvDim * (kConvK - 1);
    const size_t kv_bytes = sizeof(Bf16) * 16 * 2 * S * kKvHeads * kHeadDim;
    mf(&logits, B * kVocab);
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_ids),
                                     S * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&argmax_scratch),
                                     sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&argmax_idx),
                                     B * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_logit_rows),
                                     kMaxBatch * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_step_meta),
                                     3 * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(cudaMemset(d_step_meta, 0, 3 * sizeof(int)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_rope_inv),
                                     kTextRotaryHalf * sizeof(double)));
    UMM_QWEN38_CUDA_CHECK(cudaMemcpy(d_rope_inv, rope_inv,
                                     kTextRotaryHalf * sizeof(double),
                                     cudaMemcpyHostToDevice));
    mb(&last_hidden, static_cast<size_t>(kMaxBatch) * kHidden);
    UMM_QWEN38_CUDA_CHECK(
        request_cuda_malloc(reinterpret_cast<void**>(&kv), B * kv_bytes));
    UMM_QWEN38_CUDA_CHECK(
        request_cuda_malloc(reinterpret_cast<void**>(&rec_state), B * rec_bytes));
    UMM_QWEN38_CUDA_CHECK(
        request_cuda_malloc(reinterpret_cast<void**>(&conv_state), B * conv_bytes));
    UMM_QWEN38_CUDA_CHECK(cudaMemset(rec_state, 0, B * rec_bytes));
    UMM_QWEN38_CUDA_CHECK(cudaMemset(conv_state, 0, B * conv_bytes));

    const size_t T = kVisTokenCap;
    mb(&d_pixels, T * kPatchDim);
    mb(&v_hidden, T * kVisH);
    mb(&v_norm, T * kVisH);
    mb(&v_qkv, T * 3 * kVisH);
    mb(&v_q, T * kVisH);
    mb(&v_k, T * kVisH);
    mb(&v_v, T * kVisH);
    mb(&v_proj, T * kVisH);
    mb(&v_mlp, T * kVisInter);
    mb(&v_pos, T * kVisH);
    mb(&pooler, (T / 4) * kVisOut);
    mf(&v_rope_cos, T * kVisHeadDim);
    mf(&v_rope_sin, T * kVisHeadDim);
  }

  W4A8Weight quantize_one_w4a8(const Bf16* src, int n_out, int k) {
    W4A8Weight out{};
    const size_t qw_bytes = static_cast<size_t>(n_out) * (k / 8) * sizeof(uint32_t);
    const size_t sc_bytes = static_cast<size_t>(n_out) *
                            (k / umminfer::hopper::kW4A8GroupSize) *
                            sizeof(__nv_bfloat16);
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&out.qw), qw_bytes));
    w4_allocs.push_back(out.qw);
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&out.scales), sc_bytes));
    w4_allocs.push_back(out.scales);
    umminfer::hopper::quantize_bf16_to_w4a8_dp4a(
        reinterpret_cast<const __nv_bfloat16*>(src), out.qw, out.scales, n_out, k,
        stream);
    return out;
  }

  void init_w4a8_decode() {
    const auto t0 = Clock::now();
    constexpr int kMaxW4K = kInter;
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_w4_x_i8),
                                              kMaxW4K * sizeof(int8_t)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_w4_x_bias32),
                                              (kMaxW4K / 32) * sizeof(int32_t)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_w4_x_scale),
                                              sizeof(float)));
    UMM_QWEN38_CUDA_CHECK(request_cuda_malloc(reinterpret_cast<void**>(&d_w4_partials),
                                              8 * static_cast<size_t>(kMaxW4K) * sizeof(float)));
    for (int l = 0; l < kLayers; ++l) {
      LayerWeights& lw = layers[l];
      lw.w4_mlp_gate = quantize_one_w4a8(lw.mlp_gate, kInter, kHidden);
      lw.w4_mlp_up = quantize_one_w4a8(lw.mlp_up, kInter, kHidden);
      lw.w4_mlp_down = quantize_one_w4a8(lw.mlp_down, kHidden, kInter);
      if ((l % 4) == 3) {
        lw.w4_q_proj = quantize_one_w4a8(lw.q_proj, 2 * kQHeads * kHeadDim, kHidden);
        lw.w4_k_proj = quantize_one_w4a8(lw.k_proj, kKvHeads * kHeadDim, kHidden);
        lw.w4_v_proj = quantize_one_w4a8(lw.v_proj, kKvHeads * kHeadDim, kHidden);
        lw.w4_o_proj = quantize_one_w4a8(lw.o_proj, kHidden, kQHeads * kHeadDim);
      } else {
        lw.w4_in_proj_qkv = quantize_one_w4a8(lw.in_proj_qkv, kConvDim, kHidden);
        lw.w4_in_proj_z = quantize_one_w4a8(lw.in_proj_z, kValueDim, kHidden);
        lw.w4_in_proj_b = quantize_one_w4a8(lw.in_proj_b, kLVH, kHidden);
        lw.w4_in_proj_a = quantize_one_w4a8(lw.in_proj_a, kLVH, kHidden);
        lw.w4_linear_out_proj = quantize_one_w4a8(lw.linear_out_proj, kHidden, kValueDim);
      }
    }
    if (use_w4a8_lm_head) {
      w4_lm_head = quantize_one_w4a8(lm_head_w, kVocab, kHidden);
    }
    UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr, "quantized 64 layers to Hopper W4A8-DP4A%s in %.1f ms\n",
                 use_w4a8_lm_head ? " (+lm_head)" : "", ms_since(t0));
  }
};

Engine::Engine(const std::string& model_dir, int gpu, int max_seq,
               int batch_capacity) {
  impl_ = std::make_unique<Impl>();
  impl_->gpu = gpu;
  impl_->max_seq = max_seq;
  impl_->batch_capacity = std::max(batch_capacity, 1);
  if (impl_->batch_capacity > kMaxBatch)
    throw std::runtime_error("batch_capacity exceeds kMaxBatch");
  if (const char* env = std::getenv("UMM_QWEN38_PREFIX_CACHE")) {
    impl_->prefix_cache = std::atoi(env) != 0;
  }
  if (const char* qenv = std::getenv("UMM_QWEN38_QUANT")) {
    const std::string q(qenv);
    if (q == "w4a8") {
      impl_->use_w4a8_decode = true;
    } else if (q == "w4a8_all") {
      impl_->use_w4a8_decode = true;
      impl_->use_w4a8_lm_head = true;
    }
  }
  impl_->use_cuda_graph = qwen38_use_cuda_graph(
      std::getenv("UMM_QWEN38_NO_GRAPH"), /*dump_enabled=*/false);
  UMM_QWEN38_CUDA_CHECK(cudaSetDevice(gpu));
  impl_->load_weights(model_dir);
  impl_->alloc();
  if (impl_->use_w4a8_decode) {
    impl_->init_w4a8_decode();
  }
  impl_->free_slots.resize(static_cast<size_t>(impl_->batch_capacity));
  for (int i = 0; i < impl_->batch_capacity; ++i) impl_->free_slots[i] = i;

  // The learned position table is small; interpolation runs on the host.
  const Bf16* table = impl_->bf("model.visual.pos_embed.weight");
  impl_->pos_table_host.resize(static_cast<size_t>(kPosSide) * kPosSide * kVisH);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpy(impl_->pos_table_host.data(), table,
                                   impl_->pos_table_host.size() * sizeof(Bf16),
                                   cudaMemcpyDeviceToHost));
}

Engine::~Engine() {
  if (!impl_) return;
  if (impl_->batch_thread.joinable()) {
    {
      std::lock_guard<std::mutex> lock(impl_->queue_mu);
      impl_->stopping = true;
    }
    impl_->queue_cv.notify_all();
    impl_->reload_cv.notify_all();
    impl_->batch_thread.join();
  }
  Impl& im = *impl_;
  for (int i = 0; i < kMaxBatch; ++i) {
    if (im.decode_graphs[i]) {
      cudaGraphExecDestroy(im.decode_graphs[i]);
      im.decode_graphs[i] = nullptr;
    }
  }
  if (get_hot_gemm_table() == &im.active_hot_gemm_table) {
    set_hot_gemm_table(nullptr);
  }
  im.active_hot_mod.unload();
  for (const auto& [name, t] : impl_->weights)
    request_cuda_free(const_cast<void*>(t.ptr));
  for (void* p : im.w4_allocs) request_cuda_free(p);
  if (im.d_w4_x_i8) request_cuda_free(im.d_w4_x_i8);
  if (im.d_w4_x_bias32) request_cuda_free(im.d_w4_x_bias32);
  if (im.d_w4_x_scale) request_cuda_free(im.d_w4_x_scale);
  if (im.d_w4_partials) request_cuda_free(im.d_w4_partials);
  auto fb = [](Bf16*& p) {
    if (p) request_cuda_free(p);
  };
  auto ff = [](float*& p) {
    if (p) request_cuda_free(p);
  };
  fb(im.hidden); fb(im.norm); fb(im.qg); fb(im.q); fb(im.gate); fb(im.k);
  fb(im.v); fb(im.o); fb(im.mlp_gate); fb(im.mlp_up); fb(im.mlp_act);
  fb(im.mixed); fb(im.z); fb(im.b); fb(im.a); fb(im.core);
  fb(im.gated); fb(im.mrope_cos); fb(im.mrope_sin); fb(im.kv); fb(im.conv_state);
  fb(im.kv_snap); fb(im.conv_snap); ff(im.rec_snap);
  fb(im.last_hidden);
  ff(im.qn); ff(im.kn); ff(im.beta); ff(im.decay); ff(im.logits); ff(im.rec_state);
  fb(im.d_pixels); fb(im.v_hidden); fb(im.v_norm); fb(im.v_qkv); fb(im.v_q);
  fb(im.v_k); fb(im.v_v); fb(im.v_proj); fb(im.v_mlp); fb(im.v_pos); fb(im.pooler);
  ff(im.v_rope_cos); ff(im.v_rope_sin);
  if (im.d_ids) request_cuda_free(im.d_ids);
  if (im.argmax_scratch) request_cuda_free(im.argmax_scratch);
  if (im.argmax_idx) request_cuda_free(im.argmax_idx);
  if (im.d_logit_rows) request_cuda_free(im.d_logit_rows);
  if (im.d_step_meta) request_cuda_free(im.d_step_meta);
  if (im.d_rope_inv) request_cuda_free(im.d_rope_inv);
  if (im.h_ids) cudaFreeHost(im.h_ids);
  if (im.h_logit_rows) cudaFreeHost(im.h_logit_rows);
  if (im.h_argmax) cudaFreeHost(im.h_argmax);
  if (im.h_mrope_cos) cudaFreeHost(im.h_mrope_cos);
  if (im.h_mrope_sin) cudaFreeHost(im.h_mrope_sin);
  if (im.h_logits) cudaFreeHost(im.h_logits);
  if (im.h_step_meta) cudaFreeHost(im.h_step_meta);
  if (im.stream) cudaStreamDestroy(im.stream);
}

namespace {

void dump_dev(Engine::Impl& im, const std::string& dir, const std::string& name,
              const void* dev, size_t bytes);

void vision_forward(Engine::Impl& im, const PreprocessedImage& img,
                    const std::string& dump_dir) {
  const int total_tokens = img.rows();
  if (img.grid_t < 1 || img.grid_h <= 0 || img.grid_w <= 0)
    throw std::runtime_error("invalid vision grid dimensions");
  const int slice_tokens = img.grid_h * img.grid_w;
  if (slice_tokens > kVisTokenCap || total_tokens > kVisTokenCap)
    throw std::runtime_error("vision input exceeds the bounded vision workspace");
  cudaStream_t st = im.stream;

  // Position embeddings and 2D spatial RoPE are shared across every temporal
  // slice. Upload one slice's spatial tables once; multi-slice chunks index
  // them modulo `slice_tokens` with zero extra VRAM.
  const std::vector<Bf16> pos = interpolate_pos_embed(im.pos_table_host, img.grid_h,
                                                     img.grid_w);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.v_pos, pos.data(),
                                        pos.size() * sizeof(Bf16),
                                        cudaMemcpyHostToDevice, st));

  std::vector<float> vcos, vsin;
  build_vision_rope(img.grid_h, img.grid_w, &vcos, &vsin);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.v_rope_cos, vcos.data(),
                                        vcos.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, st));
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.v_rope_sin, vsin.data(),
                                        vsin.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, st));

  const int slice_merged = slice_tokens / 4;
  const size_t total_floats = static_cast<size_t>(total_tokens) * kPatchDim;
  if (img.pixel_values.size() < total_floats) {
    throw std::runtime_error("vision pixel_values buffer smaller than grid dimensions");
  }
  // Upload all temporal slices once into the pre-allocated kVisTokenCap pixel
  // buffer so multi-slice video (grid_t > 1) avoids per-slice pageable H2D
  // copies and enqueues all work back-to-back on the stream.
  std::vector<Bf16> all_pix(total_floats);
  for (size_t i = 0; i < total_floats; ++i) {
    all_pix[i] = Bf16(img.pixel_values[i]);
  }
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_pixels, all_pix.data(),
                                        all_pix.size() * sizeof(Bf16),
                                        cudaMemcpyHostToDevice, st));

  // Batch as many temporal slices as fit within the pre-allocated kVisTokenCap
  // workspace so every token-independent GEMM, LayerNorm, RoPE, GELU, and 2x2
  // patch merger runs once across all slices in the chunk, while self-attention
  // stays strictly per-slice (matching Qwen3_5VisionModel cu_seqlens). For
  // still images (grid_t == 1), this yields a single 1-slice chunk.
  const VisionWeights& vw = im.vision_w;
  const std::vector<VisionSliceChunk> chunks =
      plan_vision_slice_chunks(img.grid_t, slice_tokens, kVisTokenCap);
  for (const VisionSliceChunk& chunk : chunks) {
    const int chunk_slices = chunk.num_slices;
    const int chunk_tokens = chunk.tokens;
    const int chunk_merged = chunk_slices * slice_merged;
    const Bf16* chunk_d_pixels =
        im.d_pixels + static_cast<size_t>(chunk.start_slice) * slice_tokens * kPatchDim;

    gemm_bf16(im.v_hidden, chunk_d_pixels, vw.patch_w, vw.patch_b, chunk_tokens,
              kPatchDim, kVisH, st);
    add_residual_tiled(im.v_hidden, im.v_pos, chunk_tokens * kVisH,
                       slice_tokens * kVisH, st);
    if (!dump_dir.empty() && chunk.start_slice == 0)
      dump_dev(im, dump_dir, "vpatch.bf16", im.v_hidden,
               static_cast<size_t>(slice_tokens) * kVisH * sizeof(Bf16));

    for (int blk = 0; blk < kVisBlocks; ++blk) {
      const VisionBlockWeights& bw = vw.blocks[blk];
      layer_norm(im.v_hidden, bw.norm1_w, bw.norm1_b, im.v_norm, chunk_tokens,
                 kVisH, kEps, st);
      gemm_bf16(im.v_qkv, im.v_norm, bw.qkv_w, bw.qkv_b, chunk_tokens, kVisH,
                3 * kVisH, st);
      split_qkv(im.v_qkv, im.v_q, im.v_k, im.v_v, chunk_tokens, kVisH, st);
      vision_rope_tiled(im.v_q, im.v_rope_cos, im.v_rope_sin, chunk_tokens,
                        slice_tokens, kVisHeads, kVisHeadDim, st);
      vision_rope_tiled(im.v_k, im.v_rope_cos, im.v_rope_sin, chunk_tokens,
                        slice_tokens, kVisHeads, kVisHeadDim, st);
      vision_attention_batched(im.v_q, im.v_k, im.v_v, im.v_proj, slice_tokens,
                               chunk_slices, kVisHeads, kVisHeadDim, st);
      gemm_bf16(im.v_qkv, im.v_proj, bw.proj_w, bw.proj_b, chunk_tokens, kVisH,
                kVisH, st);
      add_residual(im.v_hidden, im.v_qkv, chunk_tokens * kVisH, st);

      layer_norm(im.v_hidden, bw.norm2_w, bw.norm2_b, im.v_norm, chunk_tokens,
                 kVisH, kEps, st);
      gemm_bf16(im.v_mlp, im.v_norm, bw.fc1_w, bw.fc1_b, chunk_tokens, kVisH,
                kVisInter, st);
      gelu_tanh_inplace(im.v_mlp, chunk_tokens * kVisInter, st);
      gemm_bf16(im.v_proj, im.v_mlp, bw.fc2_w, bw.fc2_b, chunk_tokens, kVisInter,
                kVisH, st);
      add_residual(im.v_hidden, im.v_proj, chunk_tokens * kVisH, st);
      if (!dump_dir.empty() && chunk.start_slice == 0)
        dump_dev(im, dump_dir, "vblock_" + std::to_string(blk) + ".bf16", im.v_hidden,
                 static_cast<size_t>(slice_tokens) * kVisH * sizeof(Bf16));
    }

    layer_norm(im.v_hidden, vw.merger_norm_w, vw.merger_norm_b, im.v_norm,
               chunk_tokens, kVisH, kEps, st);
    gemm_bf16(im.v_mlp, im.v_norm, vw.merger_fc1_w, vw.merger_fc1_b, chunk_merged,
              4 * kVisH, 4 * kVisH, st);
    gelu_erf_inplace(im.v_mlp, chunk_merged * 4 * kVisH, st);
    Bf16* dst_pooler =
        im.pooler + static_cast<size_t>(chunk.start_slice) * slice_merged * kVisOut;
    gemm_bf16(dst_pooler, im.v_mlp, vw.merger_fc2_w, vw.merger_fc2_b,
              chunk_merged, 4 * kVisH, kVisOut, st);
  }
  UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));

  const int total_merged = total_tokens / 4;
  if (!dump_dir.empty()) {
    std::vector<Bf16> host(static_cast<size_t>(total_merged) * kVisOut);
    UMM_QWEN38_CUDA_CHECK(cudaMemcpy(host.data(), im.pooler,
                                     host.size() * sizeof(Bf16),
                                     cudaMemcpyDeviceToHost));
    write_file(dump_dir, "pooler.bf16", host.data(), host.size() * sizeof(Bf16));
  }
}

void dump_dev(Engine::Impl& im, const std::string& dir, const std::string& name,
              const void* dev, size_t bytes) {
  std::vector<char> host(bytes);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost));
  write_file(dir, name, host.data(), bytes);
}

void linear_layer(Engine::Impl& im, int layer, int m, bool pre_normed,
                  const std::string& dump_dir) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  const bool one = (m == 1);
  if (!pre_normed) {
    rms_norm_zero_centered(im.hidden, lw.input_norm, im.norm, m, kHidden, kEps, st);
  }
  if (one) {
    const MultiGemvDesc desc{
        {lw.in_proj_qkv, lw.in_proj_z, lw.in_proj_b, lw.in_proj_a},
        {im.mixed, im.z, im.b, im.a},
        {kConvDim, kValueDim, kLVH, kLVH},
        4};
    gemv_bf16_bf16_multi_batch(desc, im.norm, 1, kHidden, st);
  } else {
    gemm_bf16(im.mixed, im.norm, lw.in_proj_qkv, nullptr, m, kHidden, kConvDim, st);
    gemm_bf16(im.z, im.norm, lw.in_proj_z, nullptr, m, kHidden, kValueDim, st);
    gemm_bf16(im.b, im.norm, lw.in_proj_b, nullptr, m, kHidden, kLVH, st);
    gemm_bf16(im.a, im.norm, lw.in_proj_a, nullptr, m, kHidden, kLVH, st);
  }

  conv1d_causal_silu_split(
      im.mixed, lw.conv1d,
      im.conv_state + static_cast<size_t>(layer) * kConvDim * (kConvK - 1),
      im.q, im.k, im.v, m, kKeyDim, kKeyDim, kValueDim, st);
  l2norm_qk_beta_decay(im.q, im.k, im.qn, im.kn, im.beta, im.decay, im.b, im.a,
                       lw.A_log, lw.dt_bias, m, kLKH, kLVH, kLKD, st);
  gated_delta_rule(im.rec_state + static_cast<size_t>(layer) * kLVH * kLVD * kLVD,
                   im.qn, im.kn, im.v, im.beta, im.decay, im.core, m, kLKH, kLVH,
                   kLVD, st);
  gated_rms_norm(im.core, im.z, lw.linear_norm, im.gated, m * kLVH, kLVD, kEps, st);
  if (one)
    gemv_bf16_bf16(lw.linear_out_proj, im.gated, im.o, kHidden, kValueDim, st);
  else
    gemm_bf16(im.o, im.gated, lw.linear_out_proj, nullptr, m, kValueDim, kHidden, st);
  if (!dump_dir.empty())
    dump_dev(im, dump_dir, "mixer_" + std::to_string(layer) + ".bf16", im.o,
             static_cast<size_t>(m) * kHidden * sizeof(Bf16));
  add_residual_rms_norm_zero_centered(im.hidden, im.o, lw.post_attn_norm, im.norm,
                                      m, kHidden, kEps, st);
}

void full_layer(Engine::Impl& im, int layer, int m, int history, bool pre_normed,
                const std::string& dump_dir) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  const bool one = (m == 1);
  if (!pre_normed) {
    rms_norm_zero_centered(im.hidden, lw.input_norm, im.norm, m, kHidden, kEps, st);
  }
  if (one) {
    const MultiGemvDesc desc{
        {lw.q_proj, lw.k_proj, lw.v_proj, nullptr},
        {im.qg, im.k, im.v, nullptr},
        {2 * kQHeads * kHeadDim, kKvHeads * kHeadDim, kKvHeads * kHeadDim, 0},
        3};
    gemv_bf16_bf16_multi_batch(desc, im.norm, 1, kHidden, st);
  } else {
    gemm_bf16(im.qg, im.norm, lw.q_proj, nullptr, m, kHidden,
              2 * kQHeads * kHeadDim, st);
    gemm_bf16(im.k, im.norm, lw.k_proj, nullptr, m, kHidden,
              kKvHeads * kHeadDim, st);
    gemm_bf16(im.v, im.norm, lw.v_proj, nullptr, m, kHidden,
              kKvHeads * kHeadDim, st);
  }

  const int slot = layer / 4;
  Bf16* kbase = im.kv + ((static_cast<size_t>(slot) * 2) * im.max_seq) * kKvHeads * kHeadDim;
  Bf16* vbase = kbase + static_cast<size_t>(im.max_seq) * kKvHeads * kHeadDim;
  prep_qkv_rope_kvcache(im.qg, im.k, im.v, lw.q_norm, lw.k_norm, im.mrope_cos,
                        im.mrope_sin, im.q, im.gate, kbase, vbase, m, history,
                        kQHeads, kKvHeads, kHeadDim, kRotaryDim, kEps, st);
  gqa_attention(im.q, kbase, vbase, im.gate, im.o, m, history + m, kQHeads, kKvHeads,
                kHeadDim, history, st);
  if (one)
    gemv_bf16_bf16(lw.o_proj, im.o, im.qg, kHidden, kQHeads * kHeadDim, st);
  else
    gemm_bf16(im.qg, im.o, lw.o_proj, nullptr, m, kQHeads * kHeadDim, kHidden, st);
  if (!dump_dir.empty())
    dump_dev(im, dump_dir, "mixer_" + std::to_string(layer) + ".bf16", im.qg,
             static_cast<size_t>(m) * kHidden * sizeof(Bf16));
  add_residual_rms_norm_zero_centered(im.hidden, im.qg, lw.post_attn_norm, im.norm,
                                      m, kHidden, kEps, st);
}

void mlp_block(Engine::Impl& im, int layer, int m, const Bf16* next_norm_w,
               Bf16* next_norm_out, bool last_row_only_norm) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  const bool one = (m == 1);
  if (one) {
    gemv_bf16_swiglu_batch(lw.mlp_gate, lw.mlp_up, im.norm, im.mlp_act, 1,
                           kInter, kHidden, st);
    gemv_bf16_bf16(lw.mlp_down, im.mlp_act, im.o, kHidden, kInter, st);
  } else {
    gemm_bf16(im.mlp_gate, im.norm, lw.mlp_gate, nullptr, m, kHidden, kInter, st);
    gemm_bf16(im.mlp_up, im.norm, lw.mlp_up, nullptr, m, kHidden, kInter, st);
    silu_mul(im.mlp_act, im.mlp_gate, im.mlp_up, m * kInter, st);
    gemm_bf16(im.o, im.mlp_act, lw.mlp_down, nullptr, m, kInter, kHidden, st);
  }
  if (next_norm_w != nullptr) {
    if (last_row_only_norm && m > 1) {
      const size_t off = static_cast<size_t>(m - 1) * kHidden;
      add_residual_rms_norm_zero_centered(im.hidden + off, im.o + off,
                                          next_norm_w, next_norm_out, 1,
                                          kHidden, kEps, st);
    } else {
      add_residual_rms_norm_zero_centered(im.hidden, im.o, next_norm_w,
                                          next_norm_out, m, kHidden, kEps, st);
    }
  } else {
    add_residual(im.hidden, im.o, m * kHidden, st);
  }
}

void run_layer(Engine::Impl& im, int layer, int m, int history, bool pre_normed,
               const Bf16* next_norm_w, Bf16* next_norm_out,
               bool last_row_only_norm, const std::string& dump_dir) {
  const bool full = (layer % 4) == 3;
  if (full)
    full_layer(im, layer, m, history, pre_normed, dump_dir);
  else
    linear_layer(im, layer, m, pre_normed, dump_dir);
  mlp_block(im, layer, m, dump_dir.empty() ? next_norm_w : nullptr,
            next_norm_out, last_row_only_norm);
  if (!dump_dir.empty())
    dump_dev(im, dump_dir, "layer_" + std::to_string(layer) + ".bf16", im.hidden,
             static_cast<size_t>(m) * kHidden * sizeof(Bf16));
}

// ---- continuous batching --------------------------------------------------
constexpr size_t kKvRow = static_cast<size_t>(kKvHeads) * kHeadDim;

// ---- prefix snapshot ------------------------------------------------------
// The snapshot copies exactly what carries across a prefill boundary: the KV
// rows of every full-attention layer and the recurrent + conv state the linear
// layers leave behind. Decode only ever writes beyond the prompt boundary, so
// the copy stays valid for the rest of the request.
constexpr int kKvSlots = kLayers / 4;

size_t rec_state_bytes() {
  return sizeof(float) * kLayers * kLVH * kLVD * kLVD;
}
size_t conv_state_bytes() {
  return sizeof(Bf16) * kLayers * kConvDim * (kConvK - 1);
}

// Element strides between two batch slots. The batched path stacks one full
// serial-sized cache per slot, so slot s owns
// [s * stride, (s + 1) * stride) of each cache.
size_t kv_slot_stride(const Engine::Impl& im) {
  return static_cast<size_t>(kKvSlots) * 2 * im.max_seq * kKvRow;
}
size_t rec_slot_stride() { return static_cast<size_t>(kLayers) * kLVH * kLVD * kLVD; }
size_t conv_slot_stride() {
  return static_cast<size_t>(kLayers) * kConvDim * (kConvK - 1);
}

void ensure_snapshot_buffers(Engine::Impl& im) {
  if (im.kv_snap != nullptr) return;
  const size_t kv_bytes = static_cast<size_t>(kKvSlots) * 2 * im.max_seq * kKvRow;
  UMM_QWEN38_CUDA_CHECK(
      request_cuda_malloc(reinterpret_cast<void**>(&im.kv_snap), kv_bytes * sizeof(Bf16)));
  UMM_QWEN38_CUDA_CHECK(
      request_cuda_malloc(reinterpret_cast<void**>(&im.rec_snap), rec_state_bytes()));
  UMM_QWEN38_CUDA_CHECK(
      request_cuda_malloc(reinterpret_cast<void**>(&im.conv_snap), conv_state_bytes()));
}

void copy_kv_rows(Bf16* dst, const Bf16* src, int len, size_t stride,
                  cudaStream_t st) {
  const size_t bytes = static_cast<size_t>(len) * kKvRow * sizeof(Bf16);
  for (int s = 0; s < kKvSlots; ++s) {
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
        dst + static_cast<size_t>(s) * 2 * stride, src + static_cast<size_t>(s) * 2 * stride,
        bytes, cudaMemcpyDeviceToDevice, st));
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
        dst + static_cast<size_t>(s) * 2 * stride + stride,
        src + static_cast<size_t>(s) * 2 * stride + stride, bytes,
        cudaMemcpyDeviceToDevice, st));
  }
}

void clear_snapshot_meta(Engine::Impl& im) {
  im.cached_ids.clear();
  im.cached_len = 0;
  im.cached_media_hash = 0;
  im.cached_pos_next = 0;
}

// The snapshot holds one sequence's worth of KV rows, recurrent state and conv
// history, so it is copied from and into exactly one batch slot. The serial
// executor owns slot 0.
void snapshot_prefix(Engine::Impl& im, int slot, const std::vector<int>& ids,
                     uint64_t media_hash, int pos_next, cudaStream_t st) {
  ensure_snapshot_buffers(im);
  const size_t stride = static_cast<size_t>(im.max_seq) * kKvRow;
  copy_kv_rows(im.kv_snap, im.kv + static_cast<size_t>(slot) * kv_slot_stride(im),
               static_cast<int>(ids.size()), stride, st);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      im.rec_snap, im.rec_state + static_cast<size_t>(slot) * rec_slot_stride(),
      rec_state_bytes(), cudaMemcpyDeviceToDevice, st));
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      im.conv_snap, im.conv_state + static_cast<size_t>(slot) * conv_slot_stride(),
      conv_state_bytes(), cudaMemcpyDeviceToDevice, st));
  im.cached_ids = ids;
  im.cached_len = static_cast<int>(ids.size());
  im.cached_media_hash = media_hash;
  im.cached_pos_next = pos_next;
}

void restore_prefix(Engine::Impl& im, int slot, int len, cudaStream_t st) {
  const size_t stride = static_cast<size_t>(im.max_seq) * kKvRow;
  copy_kv_rows(im.kv + static_cast<size_t>(slot) * kv_slot_stride(im), im.kv_snap,
               len, stride, st);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      im.rec_state + static_cast<size_t>(slot) * rec_slot_stride(), im.rec_snap,
      rec_state_bytes(), cudaMemcpyDeviceToDevice, st));
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      im.conv_state + static_cast<size_t>(slot) * conv_slot_stride(), im.conv_snap,
      conv_state_bytes(), cudaMemcpyDeviceToDevice, st));
}

void finish_job(const std::shared_ptr<BatchJob>& job) {
  {
    std::lock_guard<std::mutex> lock(job->mu);
    job->done = true;
  }
  job->cv.notify_all();
}

void release_slot(Engine::Impl& im, const std::shared_ptr<BatchJob>& job) {
  if (job->slot < 0) return;
  im.free_slots.push_back(job->slot);
  job->slot = -1;
}

void retire_job(Engine::Impl& im, const std::shared_ptr<BatchJob>& job) {
  job->result.decode_ms = ms_since(job->decode_started);
  release_slot(im, job);
  finish_job(job);
}

// Emits the current token. Returns true when the request reached EOS or its
// token limit, which matches the single-request loop's terminal condition.
bool emit_token(const std::shared_ptr<BatchJob>& job) {
  if (is_eos(job->next_token)) {
    job->result.stopped_by_eos = true;
    return true;
  }
  job->result.ids.push_back(job->next_token);
  if (job->req.on_token) job->req.on_token(job->next_token);
  return static_cast<int>(job->result.ids.size()) >= job->req.max_new_tokens;
}

void seg_linear(Bf16* y, const Bf16* x, const Bf16* w, int rows, int k, int n,
                bool use_gemv, cudaStream_t st) {
  if (use_gemv)
    gemv_bf16_bf16_batch(w, x, y, rows, n, k, st);
  else
    gemm_bf16(y, x, w, nullptr, rows, k, n, st);
}

void linear_layer_seg(Engine::Impl& im, int layer, int rows, const SeqSpans& sp,
                      int nseq, bool use_gemv) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  if (use_gemv) {
    const MultiGemvDesc desc{
        {lw.in_proj_qkv, lw.in_proj_z, lw.in_proj_b, lw.in_proj_a},
        {im.mixed, im.z, im.b, im.a},
        {kConvDim, kValueDim, kLVH, kLVH},
        4};
    gemv_bf16_bf16_multi_batch(desc, im.norm, rows, kHidden, st);
  } else {
    gemm_bf16(im.mixed, im.norm, lw.in_proj_qkv, nullptr, rows, kHidden, kConvDim, st);
    gemm_bf16(im.z, im.norm, lw.in_proj_z, nullptr, rows, kHidden, kValueDim, st);
    gemm_bf16(im.b, im.norm, lw.in_proj_b, nullptr, rows, kHidden, kLVH, st);
    gemm_bf16(im.a, im.norm, lw.in_proj_a, nullptr, rows, kHidden, kLVH, st);
  }
  conv1d_causal_silu_split_seg(
      im.mixed, lw.conv1d,
      im.conv_state + static_cast<size_t>(layer) * kConvDim * (kConvK - 1),
      im.q, im.k, im.v, sp, nseq, kKeyDim, kKeyDim, kValueDim,
      static_cast<size_t>(kLayers) * kConvDim * (kConvK - 1), st);
  l2norm_qk_beta_decay(im.q, im.k, im.qn, im.kn, im.beta, im.decay, im.b, im.a,
                       lw.A_log, lw.dt_bias, rows, kLKH, kLVH, kLKD, st);
  gated_delta_rule_seg(
      im.rec_state + static_cast<size_t>(layer) * kLVH * kLVD * kLVD, im.qn,
      im.kn, im.v, im.beta, im.decay, im.core, sp, nseq, kLKH, kLVH, kLVD,
      static_cast<size_t>(kLayers) * kLVH * kLVD * kLVD, st);
  gated_rms_norm(im.core, im.z, lw.linear_norm, im.gated, rows * kLVH, kLVD,
                 kEps, st);
  seg_linear(im.o, im.gated, lw.linear_out_proj, rows, kValueDim, kHidden,
             use_gemv, st);
  add_residual_rms_norm_zero_centered(im.hidden, im.o, lw.post_attn_norm, im.norm,
                                      rows, kHidden, kEps, st);
}

void full_layer_seg(Engine::Impl& im, int layer, int rows, const SeqSpans& sp,
                    int nseq, bool use_gemv) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  if (use_gemv) {
    const MultiGemvDesc desc{
        {lw.q_proj, lw.k_proj, lw.v_proj, nullptr},
        {im.qg, im.k, im.v, nullptr},
        {2 * kQHeads * kHeadDim, kKvHeads * kHeadDim, kKvHeads * kHeadDim, 0},
        3};
    gemv_bf16_bf16_multi_batch(desc, im.norm, rows, kHidden, st);
  } else {
    gemm_bf16(im.qg, im.norm, lw.q_proj, nullptr, rows, kHidden,
              2 * kQHeads * kHeadDim, st);
    gemm_bf16(im.k, im.norm, lw.k_proj, nullptr, rows, kHidden,
              kKvHeads * kHeadDim, st);
    gemm_bf16(im.v, im.norm, lw.v_proj, nullptr, rows, kHidden,
              kKvHeads * kHeadDim, st);
  }

  const int slot = layer / 4;
  const size_t strand = static_cast<size_t>(16) * 2 * im.max_seq * kKvRow;
  Bf16* kbase = im.kv + static_cast<size_t>(slot) * 2 * im.max_seq * kKvRow;
  Bf16* vbase = kbase + static_cast<size_t>(im.max_seq) * kKvRow;
  prep_qkv_rope_kvcache_seg(im.qg, im.k, im.v, lw.q_norm, lw.k_norm,
                            im.mrope_cos, im.mrope_sin, im.q, im.gate, kbase,
                            vbase, sp, nseq, rows, strand, kQHeads, kKvHeads,
                            kHeadDim, kRotaryDim, kEps, st);
  gqa_attention_seg(im.q, kbase, vbase, im.gate, im.o, sp, nseq, strand, kQHeads,
                    kKvHeads, kHeadDim, st);
  seg_linear(im.qg, im.o, lw.o_proj, rows, kQHeads * kHeadDim, kHidden,
             use_gemv, st);
  add_residual_rms_norm_zero_centered(im.hidden, im.qg, lw.post_attn_norm, im.norm,
                                      rows, kHidden, kEps, st);
}

void mlp_block_seg(Engine::Impl& im, int layer, int rows, bool use_gemv,
                   const Bf16* next_norm_w, Bf16* next_norm_out) {
  cudaStream_t st = im.stream;
  const LayerWeights& lw = im.layers[layer];
  if (use_gemv) {
    gemv_bf16_swiglu_batch(lw.mlp_gate, lw.mlp_up, im.norm, im.mlp_act, rows,
                           kInter, kHidden, st);
  } else {
    gemm_bf16(im.mlp_gate, im.norm, lw.mlp_gate, nullptr, rows, kHidden, kInter, st);
    gemm_bf16(im.mlp_up, im.norm, lw.mlp_up, nullptr, rows, kHidden, kInter, st);
    silu_mul(im.mlp_act, im.mlp_gate, im.mlp_up, rows * kInter, st);
  }
  seg_linear(im.o, im.mlp_act, lw.mlp_down, rows, kInter, kHidden, use_gemv, st);
  if (next_norm_w != nullptr) {
    add_residual_rms_norm_zero_centered(im.hidden, im.o, next_norm_w,
                                        next_norm_out, rows, kHidden, kEps, st);
  } else {
    add_residual(im.hidden, im.o, rows * kHidden, st);
  }
}

void run_layer_seg(Engine::Impl& im, int layer, int rows, const SeqSpans& sp,
                   int nseq, bool use_gemv, const Bf16* next_norm_w,
                   Bf16* next_norm_out) {
  if ((layer % 4) == 3)
    full_layer_seg(im, layer, rows, sp, nseq, use_gemv);
  else
    linear_layer_seg(im, layer, rows, sp, nseq, use_gemv);
  mlp_block_seg(im, layer, rows, use_gemv, next_norm_w, next_norm_out);
}

// Runs every layer over `rows` workspace rows and returns one sampled token per
// span, taken from the last row of that span.
std::vector<int> batch_forward(
    Engine::Impl& im, const SeqSpans& sp, int nseq, int rows, bool use_gemv,
    const int* logit_rows, const std::vector<std::shared_ptr<BatchJob>>& jobs) {
  cudaStream_t st = im.stream;
  bool identity_gather = (rows == nseq);
  for (int i = 0; i < nseq && identity_gather; ++i)
    if (logit_rows[i] != i) identity_gather = false;

  rms_norm_zero_centered(im.hidden, im.layers[0].input_norm, im.norm, rows,
                         kHidden, kEps, st);
  for (int l = 0; l < kLayers; ++l) {
    const Bf16* next_w = nullptr;
    Bf16* next_out = nullptr;
    if (l + 1 < kLayers) {
      next_w = im.layers[l + 1].input_norm;
      next_out = im.norm;
    } else if (identity_gather) {
      next_w = im.final_norm_w;
      next_out = im.last_hidden;
    }
    run_layer_seg(im, l, rows, sp, nseq, use_gemv, next_w, next_out);
  }
  // A launch configuration error is reported by the launch itself, not by the
  // following stream call, so check it before the first dependent copy.
  UMM_QWEN38_CUDA_CHECK(cudaGetLastError());
  if (!identity_gather) {
    std::memcpy(im.h_logit_rows, logit_rows,
                static_cast<size_t>(nseq) * sizeof(int));
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_logit_rows, im.h_logit_rows,
                                          static_cast<size_t>(nseq) * sizeof(int),
                                          cudaMemcpyHostToDevice, st));
    gather_rows(im.last_hidden, im.hidden, im.d_logit_rows, nseq, kHidden, st);
    rms_norm_zero_centered(im.last_hidden, im.final_norm_w, im.last_hidden,
                           nseq, kHidden, kEps, st);
  }
  gemv_bf16_f32_batch(im.lm_head_w, im.last_hidden, im.logits, nseq, kVocab,
                      kHidden, st);
  bool sample_any = false;
  for (int i = 0; i < nseq; ++i)
    if (jobs[i]->req.sampling.temperature > 0.0f) sample_any = true;
  std::vector<int> out(static_cast<size_t>(nseq));
  if (!sample_any) {
    argmax_rows(im.logits, nseq, kVocab, im.argmax_idx, st);
    UMM_QWEN38_CUDA_CHECK(cudaGetLastError());
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.h_argmax, im.argmax_idx,
                                          static_cast<size_t>(nseq) * sizeof(int),
                                          cudaMemcpyDeviceToHost, st));
    UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
    for (int i = 0; i < nseq; ++i) out[static_cast<size_t>(i)] = im.h_argmax[i];
    return out;
  }
  // A sampled row needs its whole logit vector on the host. Greedy rows in the
  // same group take the same host path, so a row's result never depends on
  // which other requests share its forward.
  float* host = im.ensure_host_logits();
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      host, im.logits, static_cast<size_t>(nseq) * kVocab * sizeof(float),
      cudaMemcpyDeviceToHost, st));
  UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
  for (int i = 0; i < nseq; ++i)
    out[static_cast<size_t>(i)] =
        sample_token(host + static_cast<size_t>(i) * kVocab, kVocab,
                     jobs[i]->req.sampling, jobs[i]->rng);
  return out;
}

void prefill_group(Engine::Impl& im,
                   const std::vector<std::shared_ptr<BatchJob>>& jobs,
                   bool publish_snapshot) {
  cudaStream_t st = im.stream;
  const int nseq = static_cast<int>(jobs.size());
  // If this group modifies the snapshot and later fails before returning, clear
  // snapshot metadata so no partially-copied async snapshot is ever reused.
  struct BatchSnapshotGuard {
    Engine::Impl& im;
    bool touched = false;
    bool committed = false;
    ~BatchSnapshotGuard() {
      if (touched && !committed) clear_snapshot_meta(im);
    }
  } snap_guard{im};

  std::vector<int> prompt_len(static_cast<size_t>(nseq));
  std::vector<int> prefix(static_cast<size_t>(nseq), 0);
  // Token index where this job publishes its snapshot. Equal to prompt_len
  // when the job takes the historical whole-prompt boundary.
  std::vector<int> snap(static_cast<size_t>(nseq), 0);
  std::vector<bool> can_snap(static_cast<size_t>(nseq), false);
  std::vector<MRoPEPositions> pos(static_cast<size_t>(nseq));
  std::vector<std::vector<VisionRun>> vis_runs(static_cast<size_t>(nseq));
  std::vector<int> n_img(static_cast<size_t>(nseq), 0);
  std::vector<double> vision_ms(static_cast<size_t>(nseq), 0.0);
  bool want_split = false;
  for (int i = 0; i < nseq; ++i) {
    const BatchJob& job = *jobs[i];
    const int P = static_cast<int>(job.req.prompt_ids.size());
    prompt_len[i] = P;
    // The batch loop resolved `prefix` before it grouped the jobs, so the
    // snapshot this group publishes cannot change what a later job in the same
    // group reuses.
    prefix[i] = job.prefix;
    const PreprocessedImage* image = job.req.image;
    const bool has_media = (image != nullptr);
    const bool need_vision = (has_media && prefix[i] == 0);
    if (need_vision) {
      if (image->grid_t < 1)
        throw std::runtime_error("invalid vision grid_t");
      const auto t0 = Clock::now();
      vision_forward(im, *image, "");
      vision_ms[i] = ms_since(t0);
      n_img[i] = image->rows() / 4;
      vis_runs[i] = find_vision_runs(job.req.prompt_ids);
      if (static_cast<int>(vis_runs[i].size()) != image->grid_t)
        throw std::runtime_error("vision supplied but vision pad runs mismatch grid_t");
      pos[i] = build_mrope_positions(job.req.prompt_ids, image->grid_t,
                                     image->grid_h, image->grid_w, true);
    } else if (prefix[i] > 0) {
      pos[i] = build_suffix_mrope_positions(P, prefix[i], job.prefix_pos_next);
    } else {
      pos[i] = build_mrope_positions(job.req.prompt_ids, 0, 0, 0, false);
    }

    snap[i] = P;
    if (publish_snapshot && im.prefix_cache) {
      const int candidate = resolve_snapshot_len(P, job.req.cache_prefix_len);
      if (can_snapshot_multimodal_prefix(job.req.prompt_ids, candidate,
                                         has_media)) {
        snap[i] = candidate;
        can_snap[i] = true;
      } else if (candidate != P &&
                 can_snapshot_multimodal_prefix(job.req.prompt_ids, P,
                                                has_media)) {
        snap[i] = P;
        can_snap[i] = true;
      }
    }
    // A split keeps the code path of both phases identical to the one-pass
    // path only when each phase still takes the multi-row GEMM kernel. A
    // one-row phase would switch to GEMV, whose reduction order differs.
    if (snap[i] < P && !(snap[i] - prefix[i] > 1 && P - snap[i] > 1)) snap[i] = P;
    if (snap[i] < P) want_split = true;
  }

  // Every job in one phase must take the same linear-op path. The grouping
  // already enforces that for the whole prompt; a split can reintroduce a
  // mix, so it falls back to the single pass when that happens.
  if (want_split) {
    auto consistent = [&](bool first) {
      int single = 0, multi = 0;
      for (int i = 0; i < nseq; ++i) {
        const int a = first ? prefix[i] : snap[i];
        const int b = first ? snap[i] : prompt_len[i];
        if (b <= a) continue;
        if (b - a == 1) ++single;
        else ++multi;
      }
      return single == 0 || multi == 0;
    };
    if (!consistent(true) || !consistent(false)) {
      for (int i = 0; i < nseq; ++i) snap[i] = prompt_len[i];
      want_split = false;
    }
  }

  // One forward over the chosen span of every job. `first` selects the phase:
  // the lead [prefix, snap) or the tail [snap, prompt_len). Jobs with an empty
  // span sit out. Returns the sampled token of each participating job and the
  // job index it belongs to.
  auto run_phase = [&](bool first, std::vector<int>* job_index,
                       std::vector<int>* tokens) {
    SeqSpans sp{};
    std::vector<int> all_ids;
    std::vector<std::shared_ptr<BatchJob>> phase_jobs;
    std::vector<int> logit_rows;
    job_index->clear();
    int rows = 0;
    for (int i = 0; i < nseq; ++i) {
      const int a = first ? prefix[i] : snap[i];
      const int b = first ? snap[i] : prompt_len[i];
      if (b <= a) continue;
      const int s = static_cast<int>(job_index->size());
      sp.off[s] = rows;
      sp.len[s] = b - a;
      sp.hist[s] = a;
      sp.slot[s] = jobs[i]->slot;
      rows += b - a;
      all_ids.insert(all_ids.end(), jobs[i]->req.prompt_ids.begin() + a,
                     jobs[i]->req.prompt_ids.begin() + b);
      job_index->push_back(i);
      phase_jobs.push_back(jobs[i]);
      logit_rows.push_back(rows - 1);
    }
    const int n = static_cast<int>(job_index->size());
    tokens->clear();
    if (n == 0) return;
    if (rows > im.max_seq) throw std::runtime_error("batch rows exceed max_seq");

    // The recurrent state is cumulative, so a sequence that starts from an
    // empty cache begins at zero; a sequence that reuses a prefix starts from
    // the state the snapshot holds at its boundary. Only the first phase
    // initialises it, because the second continues in the same slot.
    if (first) {
      const size_t rec_bytes = sizeof(float) * kLayers * kLVH * kLVD * kLVD;
      const size_t conv_bytes = sizeof(Bf16) * kLayers * kConvDim * (kConvK - 1);
      for (int s = 0; s < n; ++s) {
        const int i = (*job_index)[s];
        if (prefix[i] > 0) {
          restore_prefix(im, sp.slot[s], prefix[i], st);
          continue;
        }
        UMM_QWEN38_CUDA_CHECK(cudaMemsetAsync(
            im.rec_state + static_cast<size_t>(sp.slot[s]) * rec_slot_stride(), 0,
            rec_bytes, st));
        UMM_QWEN38_CUDA_CHECK(cudaMemsetAsync(
            im.conv_state + static_cast<size_t>(sp.slot[s]) * conv_slot_stride(),
            0, conv_bytes, st));
      }
    }
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_ids, all_ids.data(),
                                          static_cast<size_t>(rows) * sizeof(int),
                                          cudaMemcpyHostToDevice, st));
    index_embeddings(im.embed_w, im.d_ids, im.hidden, rows, kHidden, st);
    for (int s = 0; s < n; ++s) {
      const int i = (*job_index)[s];
      if (n_img[i] <= 0) continue;
      const int phase_begin = sp.hist[s];
      const int phase_end = sp.hist[s] + sp.len[s];
      size_t pool_offset = 0;
      for (const VisionRun& run : vis_runs[i]) {
        if (run.start >= phase_begin && run.start + run.length <= phase_end) {
          UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
              im.hidden +
                  static_cast<size_t>(sp.off[s] + run.start - phase_begin) * kHidden,
              im.pooler + pool_offset * kHidden,
              static_cast<size_t>(run.length) * kHidden * sizeof(Bf16),
              cudaMemcpyDeviceToDevice, st));
        }
        pool_offset += static_cast<size_t>(run.length);
      }
    }
    std::vector<Bf16> cos, sin;
    cos.reserve(static_cast<size_t>(rows) * kRotaryDim);
    sin.reserve(static_cast<size_t>(rows) * kRotaryDim);
    for (int s = 0; s < n; ++s) {
      // Text positions are absolute, so a reused or split prefix shifts the
      // rope window rather than the positions inside it.
      const int i = (*job_index)[s];
      std::vector<Bf16> c, s2;
      build_text_rope(im.rope_inv, pos[i], sp.hist[s], sp.len[s], &c, &s2);
      cos.insert(cos.end(), c.begin(), c.end());
      sin.insert(sin.end(), s2.begin(), s2.end());
    }
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_cos, cos.data(),
                                          cos.size() * sizeof(Bf16),
                                          cudaMemcpyHostToDevice, st));
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_sin, sin.data(),
                                          sin.size() * sizeof(Bf16),
                                          cudaMemcpyHostToDevice, st));

    // A one-token prompt takes the GEMV path, exactly as the single-request
    // executor does for m == 1. Each phase is homogeneous, so no call mixes
    // paths.
    const bool use_gemv = (rows == n);
    *tokens = batch_forward(im, sp, n, rows, use_gemv, logit_rows.data(),
                            phase_jobs);
  };

  const auto t0 = Clock::now();
  std::vector<int> next(static_cast<size_t>(nseq), 0);
  std::vector<int> job_index, tokens;
  // The lead phase samples a token for a split job too. That token is dropped,
  // so keep its rng where it was: a sampled request must consume the same draw
  // sequence as the one-pass prefill would.
  std::vector<int> saved_rng_job;
  std::vector<std::mt19937_64> saved_rng;
  if (want_split)
    for (int i = 0; i < nseq; ++i)
      if (snap[i] < prompt_len[i]) {
        saved_rng_job.push_back(i);
        saved_rng.push_back(jobs[i]->rng);
      }
  run_phase(/*first=*/true, &job_index, &tokens);
  for (size_t s = 0; s < job_index.size(); ++s) next[job_index[s]] = tokens[s];
  for (size_t k = 0; k < saved_rng_job.size(); ++k)
    jobs[saved_rng_job[k]]->rng = saved_rng[k];
  if (want_split) {
    // Publish the snapshot between the phases. The KV rows [0, snap) and the
    // recurrent state at snap are exactly what a prefill of only those tokens
    // would leave, so the next turn reuses them and prefills just the tail.
    if (publish_snapshot && im.prefix_cache)
      for (int i = nseq - 1; i >= 0; --i) {
        if (!can_snap[i] || snap[i] >= prompt_len[i]) continue;
        snap_guard.touched = true;
        snapshot_prefix(im, jobs[i]->slot,
                        std::vector<int>(jobs[i]->req.prompt_ids.begin(),
                                         jobs[i]->req.prompt_ids.begin() +
                                             snap[i]),
                        jobs[i]->media_hash,
                        mrope_pos_next_at(pos[i], prompt_len[i], snap[i]), st);
        break;
      }
    run_phase(/*first=*/false, &job_index, &tokens);
    for (size_t s = 0; s < job_index.size(); ++s) next[job_index[s]] = tokens[s];
  } else if (publish_snapshot && im.prefix_cache) {
    // Publish the snapshot at the prompt boundary, before the first decode row
    // is written into these slots. The snapshot holds one sequence, so the last
    // cache-eligible job of the group refreshes it.
    for (int i = nseq - 1; i >= 0; --i) {
      if (!can_snap[i]) continue;
      snap_guard.touched = true;
      snapshot_prefix(im, jobs[i]->slot, jobs[i]->req.prompt_ids,
                      jobs[i]->media_hash, pos[i].next, st);
      break;
    }
  }
  snap_guard.committed = true;
  const double prefill_ms = ms_since(t0);
  for (int i = 0; i < nseq; ++i) {
    auto& job = jobs[i];
    job->result.prompt_tokens = prompt_len[i];
    job->result.prefill_tokens = prompt_len[i] - prefix[i];
    job->result.reused_tokens = prefix[i];
    job->result.image_tokens = n_img[i];
    job->result.vision_ms = vision_ms[i];
    job->result.prefill_ms = prefill_ms;
    job->seq_len = prompt_len[i];
    job->next_pos = pos[i].next;
    job->next_token = next[i];
  }
}

// Fixed-shape, fixed-address 64-layer single-token (m == 1) decode step for
// cache slot `slot`, suitable for CUDA Graph capture.
// Reads {token_id, kv_pos, rope_pos} from im.d_step_meta[0..2], updates slot's
// KV/conv/SSM caches in place, writes fp32 logits into im.logits[0..kVocab-1],
// and writes greedy argmax into im.argmax_idx[0] (without modifying logits).
void run_decode_step_m1_body(Engine::Impl& im, int slot) {
  cudaStream_t st = im.stream;
  const int* d_token_id = im.d_step_meta;
  const int* d_kv_pos = im.d_step_meta + 1;
  const int* d_rope_pos = im.d_step_meta + 2;

  Bf16* kv_slot = im.kv + static_cast<size_t>(slot) * kv_slot_stride(im);
  float* rec_slot = im.rec_state + static_cast<size_t>(slot) * rec_slot_stride();
  Bf16* conv_slot =
      im.conv_state + static_cast<size_t>(slot) * conv_slot_stride();

  compute_text_mrope_devpos(im.d_rope_inv, d_rope_pos, im.mrope_cos,
                            im.mrope_sin, st);
  index_embeddings(im.embed_w, d_token_id, im.hidden, 1, kHidden, st);
  if (im.use_w4a8_decode) {
    umminfer::hopper::launch_rms_norm_zero_centered_to_i8(
        reinterpret_cast<const __nv_bfloat16*>(im.hidden),
        reinterpret_cast<const __nv_bfloat16*>(im.layers[0].input_norm),
        im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, kEps, st);
  } else {
    rms_norm_zero_centered(im.hidden, im.layers[0].input_norm, im.norm, 1,
                           kHidden, kEps, st);
  }

  for (int l = 0; l < kLayers; ++l) {
    const LayerWeights& lw = im.layers[l];
    if ((l % 4) == 3) {
      if (im.use_w4a8_decode) {
        const umminfer::hopper::W4A8MultiDesc desc{
            {lw.w4_q_proj.qw, lw.w4_k_proj.qw, lw.w4_v_proj.qw, nullptr},
            {lw.w4_q_proj.scales, lw.w4_k_proj.scales, lw.w4_v_proj.scales, nullptr},
            {reinterpret_cast<__nv_bfloat16*>(im.qg),
             reinterpret_cast<__nv_bfloat16*>(im.k),
             reinterpret_cast<__nv_bfloat16*>(im.v), nullptr},
            {2 * kQHeads * kHeadDim, kKvHeads * kHeadDim, kKvHeads * kHeadDim, 0},
            3};
        umminfer::hopper::launch_gemv_w4a8_dp4a_multi_m1(
            desc, im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, st);
      } else {
        const MultiGemvDesc desc{
            {lw.q_proj, lw.k_proj, lw.v_proj, nullptr},
            {im.qg, im.k, im.v, nullptr},
            {2 * kQHeads * kHeadDim, kKvHeads * kHeadDim, kKvHeads * kHeadDim, 0},
            3};
        gemv_bf16_bf16_multi_batch(desc, im.norm, 1, kHidden, st);
      }
      const int kv_layer = l / 4;
      Bf16* kbase =
          kv_slot + static_cast<size_t>(kv_layer) * 2 * im.max_seq * kKvRow;
      Bf16* vbase = kbase + static_cast<size_t>(im.max_seq) * kKvRow;
      prep_qkv_rope_kvcache_devpos(im.qg, im.k, im.v, lw.q_norm, lw.k_norm,
                                   im.mrope_cos, im.mrope_sin, im.q, im.gate,
                                   kbase, vbase, d_kv_pos, kQHeads, kKvHeads,
                                   kHeadDim, kRotaryDim, kEps, st);
      gqa_attention_devpos(im.q, kbase, vbase, im.gate, im.o, d_kv_pos, kQHeads,
                           kKvHeads, kHeadDim, st);
      if (im.use_w4a8_decode) {
        umminfer::hopper::quantize_vec_bf16_to_i8(
            reinterpret_cast<const __nv_bfloat16*>(im.o), im.d_w4_x_i8,
            im.d_w4_x_bias32, im.d_w4_x_scale, kQHeads * kHeadDim, st);
        umminfer::hopper::launch_splitk_gemv_w4a8_dp4a(
            lw.w4_o_proj.qw, lw.w4_o_proj.scales, im.d_w4_x_i8, im.d_w4_x_bias32,
            im.d_w4_x_scale, reinterpret_cast<__nv_bfloat16*>(im.qg),
            im.d_w4_partials, kHidden, kQHeads * kHeadDim, 1, st);
        umminfer::hopper::launch_add_residual_rms_norm_zero_centered_to_i8(
            reinterpret_cast<__nv_bfloat16*>(im.hidden),
            reinterpret_cast<const __nv_bfloat16*>(im.qg),
            reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_norm),
            im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, kEps, st);
      } else {
        gemv_bf16_bf16(lw.o_proj, im.o, im.qg, kHidden, kQHeads * kHeadDim, st);
        add_residual_rms_norm_zero_centered(im.hidden, im.qg, lw.post_attn_norm,
                                            im.norm, 1, kHidden, kEps, st);
      }
    } else {
      if (im.use_w4a8_decode) {
        const umminfer::hopper::W4A8MultiDesc desc{
            {lw.w4_in_proj_qkv.qw, lw.w4_in_proj_z.qw, lw.w4_in_proj_b.qw,
             lw.w4_in_proj_a.qw},
            {lw.w4_in_proj_qkv.scales, lw.w4_in_proj_z.scales,
             lw.w4_in_proj_b.scales, lw.w4_in_proj_a.scales},
            {reinterpret_cast<__nv_bfloat16*>(im.mixed),
             reinterpret_cast<__nv_bfloat16*>(im.z),
             reinterpret_cast<__nv_bfloat16*>(im.b),
             reinterpret_cast<__nv_bfloat16*>(im.a)},
            {kConvDim, kValueDim, kLVH, kLVH},
            4};
        umminfer::hopper::launch_gemv_w4a8_dp4a_multi_m1(
            desc, im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, st);
      } else {
        const MultiGemvDesc desc{
            {lw.in_proj_qkv, lw.in_proj_z, lw.in_proj_b, lw.in_proj_a},
            {im.mixed, im.z, im.b, im.a},
            {kConvDim, kValueDim, kLVH, kLVH},
            4};
        gemv_bf16_bf16_multi_batch(desc, im.norm, 1, kHidden, st);
      }
      conv1d_causal_silu_split(
          im.mixed, lw.conv1d,
          conv_slot + static_cast<size_t>(l) * kConvDim * (kConvK - 1), im.q,
          im.k, im.v, 1, kKeyDim, kKeyDim, kValueDim, st);
      l2norm_qk_beta_decay(im.q, im.k, im.qn, im.kn, im.beta, im.decay, im.b,
                           im.a, lw.A_log, lw.dt_bias, 1, kLKH, kLVH, kLKD, st);
      gated_delta_rule(rec_slot + static_cast<size_t>(l) * kLVH * kLVD * kLVD,
                       im.qn, im.kn, im.v, im.beta, im.decay, im.core, 1, kLKH,
                       kLVH, kLVD, st);
      gated_rms_norm(im.core, im.z, lw.linear_norm, im.gated, kLVH, kLVD, kEps,
                     st);
      if (im.use_w4a8_decode) {
        umminfer::hopper::quantize_vec_bf16_to_i8(
            reinterpret_cast<const __nv_bfloat16*>(im.gated), im.d_w4_x_i8,
            im.d_w4_x_bias32, im.d_w4_x_scale, kValueDim, st);
        umminfer::hopper::launch_splitk_gemv_w4a8_dp4a(
            lw.w4_linear_out_proj.qw, lw.w4_linear_out_proj.scales, im.d_w4_x_i8,
            im.d_w4_x_bias32, im.d_w4_x_scale, reinterpret_cast<__nv_bfloat16*>(im.o),
            im.d_w4_partials, kHidden, kValueDim, 1, st);
        umminfer::hopper::launch_add_residual_rms_norm_zero_centered_to_i8(
            reinterpret_cast<__nv_bfloat16*>(im.hidden),
            reinterpret_cast<const __nv_bfloat16*>(im.o),
            reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_norm),
            im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, kEps, st);
      } else {
        gemv_bf16_bf16(lw.linear_out_proj, im.gated, im.o, kHidden, kValueDim,
                       st);
        add_residual_rms_norm_zero_centered(im.hidden, im.o, lw.post_attn_norm,
                                            im.norm, 1, kHidden, kEps, st);
      }
    }
    const Bf16* next_w =
        (l + 1 < kLayers) ? im.layers[l + 1].input_norm : im.final_norm_w;
    if (im.use_w4a8_decode) {
      umminfer::hopper::launch_gemv_w4a8_dp4a_swiglu_m1(
          lw.w4_mlp_gate.qw, lw.w4_mlp_gate.scales, lw.w4_mlp_up.qw,
          lw.w4_mlp_up.scales, im.d_w4_x_i8, im.d_w4_x_bias32, im.d_w4_x_scale,
          reinterpret_cast<__nv_bfloat16*>(im.mlp_act), kInter, kHidden, st);
      umminfer::hopper::quantize_vec_bf16_to_i8(
          reinterpret_cast<const __nv_bfloat16*>(im.mlp_act), im.d_w4_x_i8,
          im.d_w4_x_bias32, im.d_w4_x_scale, kInter, st);
      umminfer::hopper::launch_splitk_gemv_w4a8_dp4a(
          lw.w4_mlp_down.qw, lw.w4_mlp_down.scales, im.d_w4_x_i8,
          im.d_w4_x_bias32, im.d_w4_x_scale, reinterpret_cast<__nv_bfloat16*>(im.o),
          im.d_w4_partials, kHidden, kInter, 1, st);
      if ((l + 1 < kLayers) || im.use_w4a8_lm_head) {
        umminfer::hopper::launch_add_residual_rms_norm_zero_centered_to_i8(
            reinterpret_cast<__nv_bfloat16*>(im.hidden),
            reinterpret_cast<const __nv_bfloat16*>(im.o),
            reinterpret_cast<const __nv_bfloat16*>(next_w), im.d_w4_x_i8,
            im.d_w4_x_bias32, im.d_w4_x_scale, kHidden, kEps, st);
      } else {
        add_residual_rms_norm_zero_centered(im.hidden, im.o, next_w, im.norm, 1,
                                            kHidden, kEps, st);
      }
    } else {
      gemv_bf16_swiglu_batch(lw.mlp_gate, lw.mlp_up, im.norm, im.mlp_act, 1,
                             kInter, kHidden, st);
      gemv_bf16_bf16(lw.mlp_down, im.mlp_act, im.o, kHidden, kInter, st);
      add_residual_rms_norm_zero_centered(im.hidden, im.o, next_w, im.norm, 1,
                                          kHidden, kEps, st);
    }
  }

  if (im.use_w4a8_lm_head) {
    umminfer::hopper::launch_splitk_gemv_w4a8_dp4a<float>(
        im.w4_lm_head.qw, im.w4_lm_head.scales, im.d_w4_x_i8, im.d_w4_x_bias32,
        im.d_w4_x_scale, im.logits, im.d_w4_partials, kVocab, kHidden, 1, st);
  } else {
    gemv_bf16_f32(im.lm_head_w, im.norm, im.logits, kVocab, kHidden, st);
  }
  argmax_rows(im.logits, 1, kVocab, im.argmax_idx, st);
}

cudaGraphExec_t try_capture_decode_graph(Engine::Impl& im, int slot) {
  // Drain any pending async work (e.g. prefix-snapshot copies) before capture.
  if (cudaStreamSynchronize(im.stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  cudaGraph_t graph = nullptr;
  if (cudaStreamBeginCapture(im.stream, cudaStreamCaptureModeThreadLocal) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  bool body_ok = true;
  try {
    run_decode_step_m1_body(im, slot);
  } catch (...) {
    body_ok = false;
  }
  const cudaError_t end_err = cudaStreamEndCapture(im.stream, &graph);
  if (!body_ok || end_err != cudaSuccess || graph == nullptr) {
    if (graph != nullptr) cudaGraphDestroy(graph);
    (void)cudaGetLastError();
    return nullptr;
  }
  cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
  const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
  const cudaError_t inst_err =
      cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
  cudaGraphDestroy(graph);
  if (inst_err != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return exec;
}

// Relaxed atomic access to the plain stats DTO counters. The decode thread
// increments them while the public graph_guard_stats() getter snapshots them
// from another thread, so access goes through atomic_ref (C++20). Relaxed is
// sufficient: the counters are monotonic diagnostics, not synchronization.
void guard_stat_add(uint64_t& counter) {
  std::atomic_ref<uint64_t> atomic_counter(counter);
  atomic_counter.fetch_add(1, std::memory_order_relaxed);
}

uint64_t guard_stat_load(const uint64_t& counter) {
  // The DTO lives in heap-owned Impl; the const reference only blocks direct
  // mutation through the getter, so the const_cast reaches a mutable object.
  std::atomic_ref<uint64_t> atomic_counter(
      const_cast<uint64_t&>(counter));
  return atomic_counter.load(std::memory_order_relaxed);
}

// O(1) guard gate for one decode slot. Steady state is two acquire loads and
// two 64-bit compares in CudaGraphGuard::is_valid. When the active logic
// generation or layout epoch moved past the capture, the exec bakes stale
// kernel pointers/addresses: drain the stream, destroy it, reset the guard,
// count the invalidation, and recapture for the current generation.
// Must be called on the thread that owns im.stream and the decode loop.
cudaGraphExec_t refresh_decode_graph_guard(Engine::Impl& im, int slot) {
  const uint64_t logic_gen =
      im.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t layout_epoch =
      im.active_layout_epoch.load(std::memory_order_acquire);
  umminfer::native_hot_reload::CudaGraphGuard& guard =
      im.decode_graph_guards[slot];

  if (im.decode_graphs[slot] != nullptr &&
      guard.is_valid(logic_gen, layout_epoch)) {
    return im.decode_graphs[slot];
  }

  bool recapture_after_invalidation = false;
  if (im.decode_graphs[slot] != nullptr) {
    UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(im.stream));
    UMM_QWEN38_CUDA_CHECK(cudaGraphExecDestroy(im.decode_graphs[slot]));
    im.decode_graphs[slot] = nullptr;
    guard.reset();
    guard_stat_add(im.graph_guard_stats.guard_invalidations);
    recapture_after_invalidation = true;
  }

  if (im.decode_graphs[slot] == nullptr) {
    // First use keeps the historical one-shot attempt: a failed capture
    // leaves the slot graph-less and callers use the eager path. A graph
    // destroyed by an invalidation always retries capture for the new gen.
    if (!im.decode_graph_tried[slot]) {
      im.decode_graph_tried[slot] = true;
      im.decode_graphs[slot] = try_capture_decode_graph(im, slot);
    } else if (recapture_after_invalidation) {
      im.decode_graphs[slot] = try_capture_decode_graph(im, slot);
    }
    if (im.decode_graphs[slot] != nullptr) {
      guard.mark_captured(logic_gen, layout_epoch);
      guard_stat_add(im.graph_guard_stats.captures);
    }
  }
  return im.decode_graphs[slot];
}

cudaGraphExec_t ensure_decode_graph(Engine::Impl& im, int slot) {
  return refresh_decode_graph_guard(im, slot);
}

int launch_decode_step_m1_graph(Engine::Impl& im, int slot, int token_id,
                                int seq_len, int next_pos,
                                const SamplingParams& sampling,
                                std::mt19937_64& rng,
                                double* behavior_logprob = nullptr) {
  cudaStream_t st = im.stream;
  if (behavior_logprob != nullptr) {
    *behavior_logprob = std::numeric_limits<double>::quiet_NaN();
  }
  im.h_step_meta[0] = token_id;
  im.h_step_meta[1] = seq_len;
  im.h_step_meta[2] = next_pos;
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_step_meta, im.h_step_meta,
                                        3 * sizeof(int), cudaMemcpyHostToDevice,
                                        st));
  // Final O(1) guard check immediately before launch. A generation bump that
  // landed after ensure_decode_graph() is caught here and recaptured.
  cudaGraphExec_t graph = refresh_decode_graph_guard(im, slot);
  UMM_QWEN38_CUDA_CHECK(cudaGraphLaunch(graph, st));
  guard_stat_add(im.graph_guard_stats.replays);
  const bool greedy = !(sampling.temperature > 0.0f);
  const bool need_host_logits =
      behavior_logprob != nullptr || sampling.pre_sampling_logits_observer != nullptr;
  if (greedy && !need_host_logits) {
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.h_argmax, im.argmax_idx,
                                          sizeof(int), cudaMemcpyDeviceToHost,
                                          st));
    UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
    return im.h_argmax[0];
  }
  float* host = im.ensure_host_logits();
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
      host, im.logits, static_cast<size_t>(kVocab) * sizeof(float),
      cudaMemcpyDeviceToHost, st));
  if (greedy) {
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.h_argmax, im.argmax_idx,
                                          sizeof(int), cudaMemcpyDeviceToHost,
                                          st));
  }
  UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
  const int id = greedy ? im.h_argmax[0] : sample_token(host, kVocab, sampling, rng);
  if (behavior_logprob != nullptr) {
    (void)selected_token_logprob(host, kVocab, id, behavior_logprob);
  }
  return id;
}

void step_decode(Engine::Impl& im,
                 const std::vector<std::shared_ptr<BatchJob>>& jobs) {
  cudaStream_t st = im.stream;
  const int m = static_cast<int>(jobs.size());
  if (m == 1 && im.use_cuda_graph) {
    BatchJob& job = *jobs[0];
    if (ensure_decode_graph(im, job.slot) != nullptr) {
      const auto t0 = Clock::now();
      const int next_tok = launch_decode_step_m1_graph(
          im, job.slot, job.next_token, job.seq_len, job.next_pos,
          job.req.sampling, job.rng);
      std::fprintf(stderr, "qwen38 batch step m=1 rows=1 ms=%.2f\n",
                   ms_since(t0));
      job.next_token = next_tok;
      job.seq_len += 1;
      job.next_pos += 1;
      job.result.decode_steps += 1;
      return;
    }
  }
  SeqSpans sp{};
  int logit_rows[kMaxBatch];
  for (int i = 0; i < m; ++i) {
    const BatchJob& job = *jobs[i];
    sp.off[i] = i;
    sp.len[i] = 1;
    sp.hist[i] = job.seq_len;
    sp.slot[i] = job.slot;
    im.h_ids[i] = job.next_token;
    logit_rows[i] = i;
    fill_text_rope_row(im.rope_inv, job.next_pos, job.next_pos, job.next_pos,
                       im.h_mrope_cos + static_cast<size_t>(i) * kRotaryDim,
                       im.h_mrope_sin + static_cast<size_t>(i) * kRotaryDim);
  }
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_ids, im.h_ids,
                                        static_cast<size_t>(m) * sizeof(int),
                                        cudaMemcpyHostToDevice, st));
  index_embeddings(im.embed_w, im.d_ids, im.hidden, m, kHidden, st);
  const size_t rope_bytes = static_cast<size_t>(m) * kRotaryDim * sizeof(Bf16);
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_cos, im.h_mrope_cos, rope_bytes,
                                        cudaMemcpyHostToDevice, st));
  UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_sin, im.h_mrope_sin, rope_bytes,
                                        cudaMemcpyHostToDevice, st));
  const auto t0 = Clock::now();
  const std::vector<int> tokens =
      batch_forward(im, sp, m, m, /*use_gemv=*/true, logit_rows, jobs);
  // One line per decode step: the batch size and the wall time of the forward.
  std::fprintf(stderr, "qwen38 batch step m=%d rows=%d ms=%.2f\n", m, m,
               ms_since(t0));
  for (int i = 0; i < m; ++i) {
    jobs[i]->next_token = tokens[i];
    jobs[i]->seq_len += 1;
    jobs[i]->next_pos += 1;
    jobs[i]->result.decode_steps += 1;
  }
}

// The single batch thread. Requests queue behind it; each iteration admits
// whatever fits, prefills it, then advances every active request by one step.
void batch_loop(Engine::Impl& im) {
  // A new thread starts on device 0. The engine's stream and buffers belong to
  // im.gpu, so bind this thread before the first launch; otherwise every
  // launch fails with "invalid resource handle".
  try {
    UMM_QWEN38_CUDA_CHECK(cudaSetDevice(im.gpu));
  } catch (...) {
    // No forward can run; each admitted request reports the CUDA error below.
  }
  while (true) {
    std::vector<std::shared_ptr<BatchJob>> incoming;
    {
      std::unique_lock<std::mutex> lock(im.queue_mu);
      if (im.reload_requested && im.active.empty()) {
        im.reload_quiesced = true;
        im.reload_cv.notify_all();
        im.reload_cv.wait(lock,
                          [&] { return !im.reload_requested || im.stopping; });
        im.reload_quiesced = false;
        if (im.stopping) break;
      }
      if (im.active.empty() && im.queue.empty()) {
        im.queue_cv.wait(lock, [&] {
          return im.stopping || im.reload_requested || !im.queue.empty();
        });
      }
      if (im.stopping) break;
      if (im.reload_requested && im.active.empty()) continue;
      const int room =
          im.reload_requested ? 0 : static_cast<int>(im.free_slots.size());
      for (int i = 0; i < room && !im.queue.empty(); ++i) {
        incoming.push_back(std::move(im.queue.front()));
        im.queue.pop_front();
      }
    }

    std::vector<std::shared_ptr<BatchJob>> admitted;
    for (auto& job : incoming) {
      if (job->req.abort && job->req.abort()) {
        job->error = std::make_exception_ptr(GenerationAborted("queued"));
        finish_job(job);
        continue;
      }
      const int P = static_cast<int>(job->req.prompt_ids.size());
      if (P + job->req.max_new_tokens > im.max_seq) {
        job->error = std::make_exception_ptr(
            std::runtime_error("prompt + max_new_tokens exceeds max_seq"));
        finish_job(job);
        continue;
      }
      // Resolve the prefix here, before any group prefills: the group a job
      // joins depends on how many rows it will actually compute, and every job
      // admitted in one iteration must see the snapshot as it stood before any
      // of them touched it.
      job->prefix = match_multimodal_prefix(
          im.cached_ids, im.cached_media_hash, job->req.prompt_ids,
          job->media_hash, im.prefix_cache);
      job->prefix_pos_next = (job->prefix > 0) ? im.cached_pos_next : 0;
      job->slot = im.free_slots.back();
      im.free_slots.pop_back();
      admitted.push_back(job);
    }

    // One forward per group. A group is homogeneous in the linear-op path the
    // single-request executor would choose, and stays inside max_seq rows.
    std::vector<std::vector<std::shared_ptr<BatchJob>>> groups;
    std::vector<int> group_rows;
    for (auto& job : admitted) {
      const int P = static_cast<int>(job->req.prompt_ids.size());
      const int rows_i = P - job->prefix;
      const bool single = (rows_i == 1);
      // The vision tower writes one shared workspace and the pooler is copied
      // after the embedding pass, so a request that runs vision_forward
      // prefills alone. A multimodal prefix hit skips vision_forward and can
      // batch its text-only suffix with other requests.
      const bool loner = (job->req.image != nullptr && job->prefix == 0);
      bool placed = false;
      if (!loner)
        for (size_t g = 0; g < groups.size(); ++g) {
          if (groups[g].front()->req.image != nullptr &&
              groups[g].front()->prefix == 0)
            continue;
          const int first = static_cast<int>(groups[g].front()->req.prompt_ids.size()) -
                            groups[g].front()->prefix;
          if ((first == 1) != single) continue;
          if (group_rows[g] + rows_i > im.max_seq) continue;
          groups[g].push_back(job);
          group_rows[g] += rows_i;
          placed = true;
          break;
        }
      if (!placed) {
        groups.push_back({job});
        group_rows.push_back(rows_i);
      }
    }

    for (size_t g = 0; g < groups.size(); ++g) {
      // Do not overwrite the existing snapshot while a later group in the same
      // batch iteration still needs to restore from it.
      bool later_needs_snap = false;
      for (size_t h = g + 1; h < groups.size() && !later_needs_snap; ++h)
        for (const auto& j : groups[h])
          if (j->prefix > 0) later_needs_snap = true;
      try {
        prefill_group(im, groups[g], /*publish_snapshot=*/!later_needs_snap);
      } catch (...) {
        for (auto& job : groups[g]) {
          job->error = std::current_exception();
          release_slot(im, job);
          finish_job(job);
        }
        continue;
      }
      for (auto& job : groups[g]) {
        job->decode_started = Clock::now();
        if (emit_token(job)) {
          retire_job(im, job);
        } else {
          im.active.push_back(job);
        }
      }
    }

    if (im.active.empty()) continue;

    std::vector<std::shared_ptr<BatchJob>> step_jobs;
    for (auto& job : im.active) {
      if (job->req.abort && job->req.abort()) {
        job->error = std::make_exception_ptr(GenerationAborted("decode"));
        release_slot(im, job);
        finish_job(job);
        continue;
      }
      step_jobs.push_back(job);
    }
    im.active.clear();
    if (step_jobs.empty()) continue;
    try {
      step_decode(im, step_jobs);
    } catch (...) {
      for (auto& job : step_jobs) {
        job->error = std::current_exception();
        release_slot(im, job);
        finish_job(job);
      }
      continue;
    }
    for (auto& job : step_jobs) {
      if (emit_token(job)) {
        retire_job(im, job);
      } else {
        im.active.push_back(job);
      }
    }
  }

  // Shutdown: every queued and active request gets a terminal error.
  std::vector<std::shared_ptr<BatchJob>> leftover;
  {
    std::lock_guard<std::mutex> lock(im.queue_mu);
    while (!im.queue.empty()) {
      leftover.push_back(std::move(im.queue.front()));
      im.queue.pop_front();
    }
  }
  for (auto& job : im.active) leftover.push_back(job);
  im.active.clear();
  for (auto& job : leftover) {
    job->error = std::make_exception_ptr(std::runtime_error("engine is stopping"));
    release_slot(im, job);
    finish_job(job);
  }
}

}  // namespace

GenResult Engine::generate(const std::vector<int>& prompt_ids,
                           const PreprocessedImage* image, int max_new_tokens,
                           const std::string& dump_dir, const AbortCheck& abort,
                           const TokenCallback& on_token,
                           const SamplingParams& sampling,
                           int cache_prefix_len) {
  Impl& im = *impl_;
  if (im.batch_capacity > 1)
    throw std::runtime_error(
        "generate() cannot run on an engine built for continuous batching");
  std::lock_guard<std::mutex> serial_lock(im.serial_exec_mu);
  auto& st = im.stream;
  // Checked on the host between kernel launches, so it changes no result.
  auto check_abort = [&abort](const char* boundary) {
    if (abort && abort()) throw GenerationAborted(boundary);
  };
  const int P = static_cast<int>(prompt_ids.size());
  if (P <= 0) throw std::runtime_error("empty prompt");
  if (P + max_new_tokens > im.max_seq)
    throw std::runtime_error("prompt + max_new_tokens exceeds max_seq");
  if (!dump_dir.empty()) {
    write_file(dump_dir, "prompt_ids.i32", prompt_ids.data(),
               prompt_ids.size() * sizeof(int));
  }

  // Prefix reuse: continue from the snapshot the previous successful prefill
  // (pure-text or multimodal with matching media fingerprint and all vision
  // pads strictly within the cached prefix) left behind when this prompt
  // extends it exactly. A parity dump always runs the full prompt.
  const uint64_t media_hash = compute_media_hash(image);
  int prefix = 0;
  int prefix_pos_next = 0;
  if (dump_dir.empty()) {
    prefix = match_multimodal_prefix(im.cached_ids, im.cached_media_hash,
                                     prompt_ids, media_hash, im.prefix_cache);
    if (prefix > 0) prefix_pos_next = im.cached_pos_next;
  }
  clear_snapshot_meta(im);
  // Any failure leaves the live caches in an unknown state, so the snapshot is
  // published only when the call reaches its normal return.
  struct SnapshotGuard {
    Engine::Impl& im;
    bool keep = false;
    ~SnapshotGuard() {
      if (!keep) clear_snapshot_meta(im);
    }
  } snapshot_guard{im};
  const int M = P - prefix;

  std::mt19937_64 rng(sampling.has_seed ? sampling.seed : std::random_device{}());
  auto pick_token = [&](double* behavior_logprob) -> int {
    if (behavior_logprob != nullptr) {
      *behavior_logprob = std::numeric_limits<double>::quiet_NaN();
    }
    const bool greedy = !(sampling.temperature > 0.0f);
    const bool need_host_logits =
        behavior_logprob != nullptr || sampling.pre_sampling_logits_observer != nullptr;
    if (greedy && !need_host_logits) {
      argmax_rows(im.logits, 1, kVocab, im.argmax_scratch, st);
      UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.h_argmax, im.argmax_scratch,
                                            sizeof(int), cudaMemcpyDeviceToHost,
                                            st));
      UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
      return im.h_argmax[0];
    }
    float* host = im.ensure_host_logits();
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(host, im.logits,
                                          static_cast<size_t>(kVocab) * sizeof(float),
                                          cudaMemcpyDeviceToHost, st));
    if (greedy) {
      argmax_rows(im.logits, 1, kVocab, im.argmax_scratch, st);
      UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.h_argmax, im.argmax_scratch,
                                            sizeof(int), cudaMemcpyDeviceToHost,
                                            st));
    }
    UMM_QWEN38_CUDA_CHECK(cudaStreamSynchronize(st));
    const int id = greedy ? im.h_argmax[0]
                          : sample_token(host, kVocab, sampling, rng);
    if (behavior_logprob != nullptr) {
      (void)selected_token_logprob(host, kVocab, id, behavior_logprob);
    }
    return id;
  };

  GenResult result;
  result.prompt_tokens = P;
  result.prefill_tokens = M;
  result.reused_tokens = prefix;

  const bool need_vision = (image != nullptr && prefix == 0);
  double vision_ms = 0.0;
  int n_img = 0;
  std::vector<VisionRun> vis_runs;
  if (need_vision) {
    check_abort("vision");
    const auto t0 = Clock::now();
    vision_forward(im, *image, dump_dir);
    vision_ms = ms_since(t0);
    n_img = image->rows() / 4;
    vis_runs = find_vision_runs(prompt_ids);
    if (static_cast<int>(vis_runs.size()) != image->grid_t)
      throw std::runtime_error("vision supplied but vision pad runs mismatch grid_t");
  }
  result.image_tokens = n_img;
  result.vision_ms = vision_ms;

  // Snapshot boundary. -1 keeps the whole prompt; an interior cut at the turn
  // boundary lets the next turn of the same conversation reuse it, provided
  // every vision pad lies strictly before the boundary.
  const bool can_cache = im.prefix_cache && dump_dir.empty();
  int snap_len = P;
  bool can_snapshot = false;
  if (can_cache) {
    const int candidate = resolve_snapshot_len(P, cache_prefix_len);
    if (can_snapshot_multimodal_prefix(prompt_ids, candidate,
                                       image != nullptr)) {
      snap_len = candidate;
      can_snapshot = true;
    } else if (candidate != P &&
               can_snapshot_multimodal_prefix(prompt_ids, P,
                                              image != nullptr)) {
      snap_len = P;
      can_snapshot = true;
    }
  }
  // Two-phase prefill is only bit-identical to one pass when both phases take
  // the multi-row GEMM path: a single-row phase would switch the linear ops to
  // the GEMV kernel, whose reduction order differs. A one-row phase therefore
  // keeps the original single pass.
  const bool split = can_snapshot && snap_len > prefix + 1 && P - snap_len > 1;

  const auto t_prefill = Clock::now();
  // The linear-attention recurrent state and the conv history are cumulative.
  // They are allocated once for the process, so every request must start from
  // zero: otherwise request N+1 continues from request N's history. A reused
  // prefix instead restores the state the snapshot holds at its boundary. The
  // KV cache needs no reset because prefill rewrites positions [0, P).
  if (prefix == 0) {
    UMM_QWEN38_CUDA_CHECK(cudaMemsetAsync(im.rec_state, 0, rec_state_bytes(), st));
    UMM_QWEN38_CUDA_CHECK(
        cudaMemsetAsync(im.conv_state, 0, conv_state_bytes(), st));
  } else {
    restore_prefix(im, /*slot=*/0, prefix, st);
  }

  const MRoPEPositions pos =
      (prefix > 0)
          ? build_suffix_mrope_positions(P, prefix, prefix_pos_next)
          : build_mrope_positions(prompt_ids, image ? image->grid_t : 0,
                                  image ? image->grid_h : 0,
                                  image ? image->grid_w : 0, image != nullptr);
  std::vector<Bf16> cos, sin;

  // One prefill pass over the prompt rows [begin, end). Everything before
  // `begin` is already in the KV cache and the recurrent state.
  auto prefill_rows = [&](int begin, int end) {
    const int m = end - begin;
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_ids, prompt_ids.data() + begin,
                                          m * sizeof(int), cudaMemcpyHostToDevice,
                                          st));
    index_embeddings(im.embed_w, im.d_ids, im.hidden, m, kHidden, st);
    if (need_vision) {
      size_t pool_offset = 0;
      for (const VisionRun& run : vis_runs) {
        if (run.start >= begin && run.start + run.length <= end) {
          UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(
              im.hidden + static_cast<size_t>(run.start - begin) * kHidden,
              im.pooler + pool_offset * kHidden,
              static_cast<size_t>(run.length) * kHidden * sizeof(Bf16),
              cudaMemcpyDeviceToDevice, st));
        }
        pool_offset += static_cast<size_t>(run.length);
      }
    }
    build_text_rope(im.rope_inv, pos, begin, m, &cos, &sin);
    const size_t rope_bytes = cos.size() * sizeof(Bf16);
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_cos, cos.data(), rope_bytes,
                                          cudaMemcpyHostToDevice, st));
    UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_sin, sin.data(), rope_bytes,
                                          cudaMemcpyHostToDevice, st));
    if (!dump_dir.empty()) {
      dump_dev(im, dump_dir, "embed.bf16", im.hidden,
               static_cast<size_t>(P) * kHidden * sizeof(Bf16));
      std::string meta = "prompt_tokens=" + std::to_string(P) +
                         "\nimage_tokens=" + std::to_string(n_img) +
                         "\ngrid_h=" + std::to_string(image ? image->grid_h : 0) +
                         "\ngrid_w=" + std::to_string(image ? image->grid_w : 0) +
                         "\nnext_pos=" + std::to_string(pos.next) + "\n";
      write_file(dump_dir, "meta.txt", meta.data(), meta.size());
    }
    const bool fuse_norms = dump_dir.empty();
    if (fuse_norms) {
      rms_norm_zero_centered(im.hidden, im.layers[0].input_norm, im.norm, m,
                             kHidden, kEps, st);
    }
    for (int l = 0; l < kLayers; ++l) {
      check_abort("prefill");
      const Bf16* next_w =
          (l + 1 < kLayers) ? im.layers[l + 1].input_norm : im.final_norm_w;
      const bool last_row_only = (l + 1 == kLayers);
      run_layer(im, l, m, begin, fuse_norms, next_w, im.norm, last_row_only,
                dump_dir);
    }
  };

  // The last pass owns the row the first generated token is read from.
  const int last_begin = split ? snap_len : prefix;
  if (!split) {
    prefill_rows(prefix, P);
  } else {
    prefill_rows(prefix, snap_len);
    // Publish the snapshot at the turn boundary before the suffix is
    // prefilled. The KV rows [0, snap_len) and the recurrent state at
    // snap_len are exactly what a prefill of only those tokens would leave.
    snapshot_prefix(im, /*slot=*/0,
                    std::vector<int>(prompt_ids.begin(),
                                     prompt_ids.begin() + snap_len),
                    media_hash, mrope_pos_next_at(pos, P, snap_len), st);
    prefill_rows(snap_len, P);
  }

  // Snapshot at the prompt boundary, before the first decode row is written.
  if (!split && can_snapshot)
    snapshot_prefix(im, /*slot=*/0, prompt_ids, media_hash, pos.next, st);

  if (!dump_dir.empty()) {
    rms_norm_zero_centered(im.hidden + static_cast<size_t>(P - last_begin - 1) * kHidden,
                           im.final_norm_w, im.norm, 1, kHidden, kEps, st);
  }
  gemv_bf16_f32(im.lm_head_w, im.norm, im.logits, kVocab, kHidden, st);
  double next_logprob = std::numeric_limits<double>::quiet_NaN();
  int next = pick_token(sampling.capture_behavior_logprobs ? &next_logprob
                                                           : nullptr);
  result.prefill_ms = ms_since(t_prefill);
  if (!dump_dir.empty())
    dump_dev(im, dump_dir, "logits0.f32", im.logits,
             static_cast<size_t>(kVocab) * sizeof(float));

  int seq_len = P;
  int next_pos = pos.next;
  size_t decode_forwards = 0;
  const bool use_graph = im.use_cuda_graph && dump_dir.empty();
  if (use_graph && max_new_tokens > 1 && !is_eos(next)) {
    (void)ensure_decode_graph(im, /*slot=*/0);
  }
  const auto t_decode = Clock::now();
  while (static_cast<int>(result.ids.size()) < max_new_tokens && !is_eos(next)) {
    if (sampling.pre_sampling_logits_observer) {
      sampling.pre_sampling_logits_observer(next, im.ensure_host_logits(), kVocab);
    }
    result.ids.push_back(next);
    if (sampling.capture_behavior_logprobs) {
      result.behavior_logprobs.push_back(next_logprob);
    }
    if (on_token) on_token(next);
    if (static_cast<int>(result.ids.size()) >= max_new_tokens) break;
    check_abort("decode");
    if (use_graph && im.decode_graphs[0] != nullptr) {
      next = launch_decode_step_m1_graph(
          im, /*slot=*/0, next, seq_len, next_pos, sampling, rng,
          sampling.capture_behavior_logprobs ? &next_logprob : nullptr);
    } else {
      im.h_ids[0] = next;
      UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.d_ids, im.h_ids, sizeof(int),
                                            cudaMemcpyHostToDevice, st));
      index_embeddings(im.embed_w, im.d_ids, im.hidden, 1, kHidden, st);
      fill_text_rope_row(im.rope_inv, next_pos, next_pos, next_pos,
                         im.h_mrope_cos, im.h_mrope_sin);
      const size_t rope_bytes = static_cast<size_t>(kRotaryDim) * sizeof(Bf16);
      UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_cos, im.h_mrope_cos,
                                            rope_bytes, cudaMemcpyHostToDevice, st));
      UMM_QWEN38_CUDA_CHECK(cudaMemcpyAsync(im.mrope_sin, im.h_mrope_sin,
                                            rope_bytes, cudaMemcpyHostToDevice, st));
      rms_norm_zero_centered(im.hidden, im.layers[0].input_norm, im.norm, 1,
                             kHidden, kEps, st);
      for (int l = 0; l < kLayers; ++l) {
        const Bf16* next_w =
            (l + 1 < kLayers) ? im.layers[l + 1].input_norm : im.final_norm_w;
        run_layer(im, l, 1, seq_len, /*pre_normed=*/true, next_w, im.norm,
                  /*last_row_only_norm=*/false, "");
      }
      gemv_bf16_f32(im.lm_head_w, im.norm, im.logits, kVocab, kHidden, st);
      next = pick_token(sampling.capture_behavior_logprobs ? &next_logprob
                                                           : nullptr);
    }
    ++seq_len;
    ++next_pos;
    ++decode_forwards;
  }
  result.stopped_by_eos = (max_new_tokens > 0) && is_eos(next);
  result.decode_ms = ms_since(t_decode);
  result.decode_steps = static_cast<int>(decode_forwards);

  if (!dump_dir.empty()) {
    write_file(dump_dir, "gen_ids.i32", result.ids.data(),
               result.ids.size() * sizeof(int));
  }
  snapshot_guard.keep = true;
  return result;
}

GenResult Engine::generate_batched(const BatchRequest& request) {
  Impl& im = *impl_;
  if (im.batch_capacity <= 1)
    throw std::runtime_error("generate_batched requires batch_capacity > 1");
  if (request.prompt_ids.empty()) throw std::runtime_error("empty prompt");
  if (request.max_new_tokens <= 0)
    throw std::runtime_error("max_new_tokens must be positive");
  auto job = std::make_shared<BatchJob>();
  job->req = request;
  job->media_hash = compute_media_hash(request.image);
  // Seed here, on the calling thread: the batch thread only advances the rng,
  // and a request's draw sequence must depend on its own seed alone.
  job->rng.seed(request.sampling.has_seed ? request.sampling.seed
                                          : std::random_device{}());
  {
    std::lock_guard<std::mutex> lock(im.queue_mu);
    if (im.stopping) throw std::runtime_error("engine is stopping");
    // The batch thread starts on the first request, so the serial engine keeps
    // its original single-thread shape and no work happens at construction.
    if (!im.batch_thread.joinable()) {
      im.batch_thread = std::thread([this] { batch_loop(*impl_); });
    }
    im.queue.push_back(job);
  }
  im.queue_cv.notify_one();
  std::unique_lock<std::mutex> lock(job->mu);
  job->cv.wait(lock, [&job] { return job->done; });
  if (job->error) std::rethrow_exception(job->error);
  return job->result;
}

int Engine::batch_capacity() const { return impl_->batch_capacity; }

uint64_t Engine::bump_logic_generation() {
  Impl& im = *impl_;
  // Atomic RMW so concurrent control callers cannot lose an increment; the
  // L3 2PC/drain contract normally serializes this to one committer.
  return im.active_logic_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
}

uint64_t Engine::bump_layout_epoch() {
  Impl& im = *impl_;
  return im.active_layout_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
}

umminfer::native_hot_reload::CudaGraphGuardStats Engine::graph_guard_stats()
    const {
  const Impl& im = *impl_;
  umminfer::native_hot_reload::CudaGraphGuardStats out;
  out.replays = guard_stat_load(im.graph_guard_stats.replays);
  out.captures = guard_stat_load(im.graph_guard_stats.captures);
  out.guard_invalidations =
      guard_stat_load(im.graph_guard_stats.guard_invalidations);
  out.active_logic_gen = im.active_logic_gen.load(std::memory_order_acquire);
  out.active_layout_epoch =
      im.active_layout_epoch.load(std::memory_order_acquire);
  return out;
}

namespace {

std::vector<std::string> required_hot_gemm_symbols() {
  std::vector<std::string> syms;
  syms.reserve(32);
  for (int m = 1; m <= 8; ++m) {
    const std::string ms = std::to_string(m);
    syms.push_back("qwen38_gemv_bf16_m" + ms);
    syms.push_back("qwen38_gemv_f32_m" + ms);
    syms.push_back("qwen38_gemv_multi_m" + ms);
    syms.push_back("qwen38_gemv_swiglu_m" + ms);
  }
  return syms;
}

HotGemmTable bind_hot_gemm_table(
    const umminfer::native_common::HotKernelModule& mod) {
  HotGemmTable tbl{};
  for (int m = 1; m <= 8; ++m) {
    const std::string ms = std::to_string(m);
    tbl.gemv_bf16[m - 1] = mod.find_symbol("qwen38_gemv_bf16_m" + ms);
    tbl.gemv_f32[m - 1] = mod.find_symbol("qwen38_gemv_f32_m" + ms);
    tbl.gemv_multi[m - 1] = mod.find_symbol("qwen38_gemv_multi_m" + ms);
    tbl.gemv_swiglu[m - 1] = mod.find_symbol("qwen38_gemv_swiglu_m" + ms);
  }
  return tbl;
}

void invalidate_all_decode_graphs_drained(Engine::Impl& im) {
  for (int slot = 0; slot < kMaxBatch; ++slot) {
    if (im.decode_graphs[slot] != nullptr) {
      UMM_QWEN38_CUDA_CHECK(cudaGraphExecDestroy(im.decode_graphs[slot]));
      im.decode_graphs[slot] = nullptr;
      guard_stat_add(im.graph_guard_stats.guard_invalidations);
    }
    im.decode_graph_guards[slot].reset();
    im.decode_graph_tried[slot] = false;
  }
}

struct EngineDrainGuard {
  Engine::Impl& im;
  std::unique_lock<std::mutex> serial_lock;
  bool batched = false;

  explicit EngineDrainGuard(Engine::Impl& impl) : im(impl) {
    if (im.batch_capacity <= 1) {
      serial_lock = std::unique_lock<std::mutex>(im.serial_exec_mu);
      return;
    }
    batched = true;
    std::unique_lock<std::mutex> qlock(im.queue_mu);
    im.reload_requested = true;
    if (im.batch_thread.joinable()) {
      im.queue_cv.notify_all();
      im.reload_cv.wait(qlock, [&] { return im.reload_quiesced || im.stopping; });
    }
  }

  ~EngineDrainGuard() {
    if (!batched) return;
    {
      std::lock_guard<std::mutex> qlock(im.queue_mu);
      im.reload_requested = false;
    }
    im.reload_cv.notify_all();
    im.queue_cv.notify_all();
  }
};

}  // namespace

Engine::KernelReloadResult Engine::reload_gemm_cubin(
    const std::string& cubin_path, const std::string& expected_sha256) {
  const auto t_total0 = Clock::now();
  Impl& im = *impl_;
  std::lock_guard<std::mutex> reload_guard(im.reload_mu);
  KernelReloadResult res;
  res.logic_generation = im.active_logic_gen.load(std::memory_order_acquire);
  res.incarnation = im.tpc_machine.incarnation();
  res.sha256 = im.hot_gemm_sha256;

  // Bind caller thread to engine GPU before cuModuleLoadData / stream sync.
  const cudaError_t dev_rc = cudaSetDevice(im.gpu);
  if (dev_rc != cudaSuccess) {
    res.error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  const auto t_drain0 = Clock::now();
  EngineDrainGuard drain(im);
  const cudaError_t sync_rc = cudaStreamSynchronize(im.stream);
  res.drain_ms = ms_since(t_drain0);
  if (sync_rc != cudaSuccess) {
    res.error = std::string("cudaStreamSynchronize failed during drain: ") +
                cudaGetErrorString(sync_rc);
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  const uint64_t tx_id = im.next_reload_tx_id++;
  const uint64_t cur_gen = im.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t cur_epoch = im.active_layout_epoch.load(std::memory_order_acquire);
  std::string tpc_err;
  if (!im.tpc_machine.prepare(tx_id, cur_gen + 1, cur_epoch,
                              umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
                              tpc_err)) {
    res.error = tpc_err;
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  const auto t_load0 = Clock::now();
  umminfer::native_common::HotKernelModule candidate;
  std::string load_err;
  if (!candidate.load_from_file(cubin_path, required_hot_gemm_symbols(),
                                expected_sha256, load_err)) {
    im.tpc_machine.abort(tx_id);
    res.load_ms = ms_since(t_load0);
    res.error = load_err;
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }
  res.load_ms = ms_since(t_load0);

  // Safe commit window: stream is synchronized, batch is drained.
  // 1) Destroy stale decode CUDA graphs referencing any prior CUmodule.
  invalidate_all_decode_graphs_drained(im);
  // 2) Publish new dispatch table & keep previous CUmodule alive until swap done.
  HotGemmTable new_table = bind_hot_gemm_table(candidate);
  umminfer::native_common::HotKernelModule retired = std::move(im.active_hot_mod);
  im.active_hot_mod = std::move(candidate);
  im.active_hot_gemm_table = new_table;
  im.hot_gemm_sha256 = im.active_hot_mod.sha256();
  set_hot_gemm_table(&im.active_hot_gemm_table);
  // 3) Advance logic generation + 2PC incarnation.
  const uint64_t new_gen = bump_logic_generation();
  (void)im.tpc_machine.commit(tx_id, tpc_err);
  // 4) Safely unload retired CUmodule (zero active kernels or graphs reference it).
  retired.unload();

  res.committed = true;
  res.logic_generation = new_gen;
  res.incarnation = im.tpc_machine.incarnation();
  res.sha256 = im.hot_gemm_sha256;
  res.guard_stats = graph_guard_stats();
  res.total_ms = ms_since(t_total0);
  return res;
}

Engine::KernelReloadResult Engine::rollback_gemm_cubin() {
  const auto t_total0 = Clock::now();
  Impl& im = *impl_;
  std::lock_guard<std::mutex> reload_guard(im.reload_mu);
  KernelReloadResult res;
  const cudaError_t dev_rc = cudaSetDevice(im.gpu);
  if (dev_rc != cudaSuccess) {
    res.error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_rc);
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  const auto t_drain0 = Clock::now();
  EngineDrainGuard drain(im);
  const cudaError_t sync_rc = cudaStreamSynchronize(im.stream);
  res.drain_ms = ms_since(t_drain0);
  if (sync_rc != cudaSuccess) {
    res.error = std::string("cudaStreamSynchronize failed during rollback: ") +
                cudaGetErrorString(sync_rc);
    res.guard_stats = graph_guard_stats();
    res.total_ms = ms_since(t_total0);
    return res;
  }

  invalidate_all_decode_graphs_drained(im);
  set_hot_gemm_table(nullptr);
  im.active_hot_mod.unload();
  im.hot_gemm_sha256.clear();
  const uint64_t tx_id = im.next_reload_tx_id++;
  const uint64_t cur_gen = im.active_logic_gen.load(std::memory_order_acquire);
  const uint64_t cur_epoch = im.active_layout_epoch.load(std::memory_order_acquire);
  std::string tpc_err;
  if (im.tpc_machine.prepare(tx_id, cur_gen + 1, cur_epoch,
                             umminfer::native_hot_reload::HotReloadRung::kNativeKernel,
                             tpc_err)) {
    (void)im.tpc_machine.commit(tx_id, tpc_err);
  }
  const uint64_t new_gen = bump_logic_generation();

  res.committed = true;
  res.logic_generation = new_gen;
  res.incarnation = im.tpc_machine.incarnation();
  res.sha256.clear();
  res.guard_stats = graph_guard_stats();
  res.total_ms = ms_since(t_total0);
  return res;
}

std::string Engine::active_gemm_cubin_sha256() const {
  Impl& im = *impl_;
  std::lock_guard<std::mutex> reload_guard(im.reload_mu);
  return im.hot_gemm_sha256;
}

}  // namespace umminfer::qwen38
