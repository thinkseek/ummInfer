// SPDX-License-Identifier: Apache-2.0
// MiniMaxH3ImageTransformer2DModel: 50 AdaLN blocks + 2 text refiner blocks.
// BF16 reference path (with fused QKV + QK-norm+RoPE + RMSNorm+AdaLN + CUDA
// Graph) and Hopper SM90 FP8 E4M3 path for the 50 block attention & FFN-up
// linears (keeping SwiGLU ff_down in BF16 to preserve outlier dynamic range).
#pragma once

#include "device.hpp"
#include "weights.hpp"

#if defined(__has_include)
#if __has_include("umminfer/native/hot_reload_abi.hpp")
#include "umminfer/native/hot_reload_abi.hpp"
#else
#include "../../include/umminfer/native/hot_reload_abi.hpp"
#endif
#else
#include "umminfer/native/hot_reload_abi.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace umminfer::h3 {

constexpr int kDitHidden = 5376;
constexpr int kDitHeads = 56;
constexpr int kDitHeadDim = 128;
constexpr int kDitInner = 7168;  // 56 * 128
constexpr int kDitFfn = 14336;
constexpr int kDitFfnFused = 28672;
constexpr int kDitBlocks = 50;
constexpr int kDitRefinerBlocks = 2;
constexpr int kDitTextDim = 5120;
constexpr int kDitTimeDim = 2688;
constexpr int kDitTimeHidden = 5376;
constexpr int kDitFreqDim = 256;
constexpr int kDitModality = 3;
constexpr float kDitEps = 1e-5f;

// ---- Edit packed layout (host math, mirrors build_image_packed_sequence) ----
// Sequence is [text rows | reference rows | target rows]. Text rows carry the
// MiniMax per-row tags (label/prompt = 1, Qwen vision-block rows = 0); every
// image row carries tag 0. The reference and target frames each get their own
// aspect-normalized 32-scaled spatial grid and a distinct rotary time slot.
struct EditLayout {
  int num_text = 0;
  int num_ref_rows = 0;
  int num_tgt_rows = 0;
  int ref_lh = 0, ref_lw = 0;
  int tgt_lh = 0, tgt_lw = 0;
  int seq_len = 0;
  std::vector<double> position_ids;  // [seq_len, 3]
  std::vector<int> token_tags;        // [seq_len]
  // Per-row timestep group: 0 = target level (text + target rows),
  // 1 = reference augmentation level (reference rows).
  std::vector<int> timestep_group;    // [seq_len]
  // adaln selector = timestep_group * 3 + token_tags (the checkpoint contract).
  std::vector<int> adaln_idx;         // [seq_len]
};

// np.linspace(start, stop, num, endpoint=False) in float64, as layout.cpp does.
inline std::vector<double> edit_spatial_grid(int dim, int patch,
                                             double sqrt_area) {
  const int num = dim / patch;
  const double ratio = static_cast<double>(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  const double step = ratio / static_cast<double>(num);
  std::vector<double> grid(num);
  for (int i = 0; i < num; ++i) grid[i] = (left + i * step) * 32.0;
  return grid;
}

inline EditLayout build_edit_layout(
    const std::vector<int>& text_row_tags,
    const std::vector<std::pair<int, int>>& ref_latent_hw,
    int tgt_lh, int tgt_lw) {
  const int Nt = static_cast<int>(text_row_tags.size());
  EditLayout L;
  L.num_text = Nt;
  L.tgt_lh = tgt_lh;
  L.tgt_lw = tgt_lw;
  L.ref_lh = ref_latent_hw.empty() ? 0 : ref_latent_hw[0].first;
  L.ref_lw = ref_latent_hw.empty() ? 0 : ref_latent_hw[0].second;
  for (auto [h, w] : ref_latent_hw)
    L.num_ref_rows += (h / 2) * (w / 2);
  L.num_tgt_rows = (tgt_lh / 2) * (tgt_lw / 2);
  L.seq_len = Nt + L.num_ref_rows + L.num_tgt_rows;
  L.position_ids.assign(static_cast<size_t>(L.seq_len) * 3, 0.0);
  L.token_tags.assign(L.seq_len, 0);
  L.timestep_group.assign(L.seq_len, 0);

  for (int i = 0; i < Nt; ++i) {
    L.position_ids[static_cast<size_t>(i) * 3] = static_cast<double>(i);
    L.token_tags[i] = text_row_tags[i];
  }

  int cursor = Nt;
  double rotary_time = static_cast<double>(Nt);
  for (auto [h, w] : ref_latent_hw) {
    const int n = (h / 2) * (w / 2);
    const double sa = std::sqrt(static_cast<double>(h) * w);
    const std::vector<double> hg = edit_spatial_grid(h, 2, sa);
    const std::vector<double> wg = edit_spatial_grid(w, 2, sa);
    for (int r = 0; r < n; ++r) {
      const int i = r / (w / 2);
      const int j = r % (w / 2);
      const int seq = cursor + r;
      double* p = L.position_ids.data() + static_cast<size_t>(seq) * 3;
      p[0] = rotary_time;
      p[1] = hg[i];
      p[2] = wg[j];
      L.token_tags[seq] = 0;
      L.timestep_group[seq] = 1;
    }
    cursor += n;
    rotary_time += 1.0;
  }
  {
    const int gh = tgt_lh / 2, gw = tgt_lw / 2;
    const double sa = std::sqrt(static_cast<double>(tgt_lh) * tgt_lw);
    const std::vector<double> hg = edit_spatial_grid(tgt_lh, 2, sa);
    const std::vector<double> wg = edit_spatial_grid(tgt_lw, 2, sa);
    for (int r = 0; r < L.num_tgt_rows; ++r) {
      const int i = r / gw;
      const int j = r % gw;
      const int seq = cursor + r;
      double* p = L.position_ids.data() + static_cast<size_t>(seq) * 3;
      p[0] = rotary_time;
      p[1] = hg[i];
      p[2] = wg[j];
      L.token_tags[seq] = 0;
      L.timestep_group[seq] = 0;
    }
  }
  L.adaln_idx.resize(L.seq_len);
  for (int s = 0; s < L.seq_len; ++s)
    L.adaln_idx[s] = L.timestep_group[s] * kDitModality + L.token_tags[s];
  return L;
}

struct DitBlockW {
  DeviceBuf norm1, norm2;
  DeviceBuf norm_q, norm_k;
  // BF16 weights: main blocks fuse to_q/to_k/to_v into qkv_w [3*7168, 5376].
  DeviceBuf qkv_w;
  DeviceBuf to_q, to_k, to_v, to_out;
  DeviceBuf ff_proj, ff_down;  // [28672,5376], [5376,14336]
  // Hopper SM90a DeepSeek-V3 style BLK128x128 x VEC128 FP8 E4M3 weights for
  // all main block linears (full FP32 WGMMA promotion, fused QKV + ff_down!).
  Fp8Blk128Weight qkv_fp8_blk, to_out_fp8_blk;
  Fp8Blk128Weight ff_proj_fp8_blk, ff_down_fp8_blk;
  // AdaLN projection: BF16 in reference mode, per-row FP8 W8A16 in FP8 mode
  // (saves ~13 GiB VRAM and ~3.3x HBM3 bandwidth with high modulation fidelity).
  DeviceBuf adaln_w, adaln_b;  // [96768,2688],[96768]
  Fp8RowWeight adaln_fp8_row;
};

struct H3DiT;

// Reusable device scratch + CUDA Graph cache for the 50-block DiT body so
// multi-step denoising does zero per-step allocations and replays one graph.
struct DitWorkspace {
  int device = -1;
  int cap_txt = 0;
  int cap_img = 0;
  int cap_seq_pad = 0;
  bool use_mha_bmm = false;
  bool fp8 = false;

  // CUDA Graph cache for the 50-block transformer body + norm_out
  cudaGraphExec_t body_graph = nullptr;
  umminfer::native_hot_reload::CudaGraphGuard graph_guard{};
  umminfer::native_hot_reload::CudaGraphGuardStats graph_stats{};
  bool warmed = false;
  const H3DiT* graph_model = nullptr;
  const float* graph_cos = nullptr;
  const float* graph_sin = nullptr;
  const int* graph_tags = nullptr;
  int graph_num_ref = -1;
  int graph_num_temb = -1;

  DeviceBuf img_emb_f32, img_emb, txt_emb;
  DeviceBuf r_normed, r_q, r_k, r_v, r_wide, r_attn, r_fused, r_ff;
  DeviceBuf packed, temb_silu, temb_bf16;
  DeviceBuf max_tag;
  DeviceBuf normed, qkv_fused, q, kk, vv, attn_wide, attn, fused, ff, adaln;
  // FP32 row-parallel partial output for high-fidelity N-way reduction
  // (one extra BF16 rounding per shard otherwise compounds over 50 blocks).
  DeviceBuf attn_f32;
  // Separate FFN-down partial for TP=N so ff_down never overwrites the
  // attention partial in `attn` while a slow peer still reads it in the
  // attention all-reduce (mirrors the proven video attn/attn_alt split).
  DeviceBuf attn_alt;
  DeviceBuf attn_f32_alt;
  DeviceBuf out_mod, packed_f32;
  DeviceBuf attn_scores_f32, attn_probs_bf16;
  DeviceBuf act_fp8, act_scales_blk;
  int active_modalities = 2;
  const int* checked_tags = nullptr;

  DitWorkspace() = default;
  ~DitWorkspace();
  DitWorkspace(const DitWorkspace&) = delete;
  DitWorkspace& operator=(const DitWorkspace&) = delete;

  void reset_graph(bool count_invalidation = false, bool keep_warmed = false);
  void ensure(int dev, int num_txt, int num_img, bool fp8_mode);
};

struct H3DiT {
  // globals
  DeviceBuf proj_in_w, proj_in_b;            // F32
  DeviceBuf ctx_w, ctx_b;                    // BF16 context_embedder
  DeviceBuf time_l1_w, time_l1_b;            // F32
  DeviceBuf time_l2_w, time_l2_b;            // F32
  DeviceBuf norm_out_norm;                   // BF16
  DeviceBuf norm_out_lin_w, norm_out_lin_b;  // BF16
  std::vector<DeviceBuf> pdd_w, pdd_b;       // 6 F32 heads
  // refiner
  std::vector<DitBlockW> refiner;
  DeviceBuf refiner_final_norm;
  // main stack
  std::vector<DitBlockW> blocks;

  bool fp8 = false;
};

// Loads the full transformer from transformer_diffusers/.
std::unique_ptr<H3DiT> load_dit(WeightStore& ws, bool fp8);

// Edit conditioning for the [text | reference | target] packed layout. Null
// means T2I: one timestep, `tags` is the AdaLN selector and every image row is
// a target. For edit, `temb` holds num_temb rows [target_t, ref_aug_t] and
// `adaln_idx` is the per-row timestep_group*3 + tag selector.
struct DitEditCtx {
  int num_ref = 0;
  int num_temb = 1;
  const int* adaln_idx = nullptr;
};

// One denoise forward. All pointers are device buffers on the DiT GPU.
// When reuse_refined_text is true (steps 1..5 of a multi-step denoise with a
// persistent DitWorkspace), skips recomputing the constant text refiner.
// On return `velocity` holds num_target rows (== num_img for T2I; num_img -
// edit->num_ref for edit), each kPatchDim F32.
void dit_forward(H3Runtime& rt, const H3DiT& m, const float* image_rows,
                 const Bf16* text_rows, int num_txt, int num_img,
                 const float* temb, const float* cos, const float* sin,
                 const int* tags, int pdd_step, float* velocity,
                 DitWorkspace* ws = nullptr, bool reuse_refined_text = false,
                 uint64_t logic_gen = 1, uint64_t layout_epoch = 1,
                 const DitEditCtx* edit = nullptr);

// ---- Dual-GPU NVLink Tensor-Parallel (TP=2) DiT ---------------------------
struct H3DiTTp2 {
  std::unique_ptr<H3DiT> rank0;
  std::unique_ptr<H3DiT> rank1;
  int gpu0 = 0;
  int gpu1 = 1;
  bool fp8 = true;
};

struct DitWorkspaceTp2 {
  int gpu0 = -1;
  int gpu1 = -1;
  int cap_txt = 0;
  int cap_img = 0;

  DitWorkspace w0;
  DitWorkspace w1;

  // Replicated layout tables on GPU 1 (copied once when host/GPU0 ptrs change).
  DeviceBuf tags1, cos1, sin1;
  const float* src_cos = nullptr;
  const float* src_sin = nullptr;
  const int* src_tags = nullptr;

  // NVLink P2P barrier slots (128 uint32s per GPU) + monotonic step epoch.
  DeviceBuf slots0, slots1;
  DeviceBuf epoch0, epoch1;
  cudaEvent_t copy_done = nullptr;

  // Dual-GPU CUDA Graph cache for the entire 50-block TP=2 body.
  cudaGraphExec_t graph0 = nullptr;
  cudaGraphExec_t graph1 = nullptr;
  umminfer::native_hot_reload::CudaGraphGuard graph_guard{};
  umminfer::native_hot_reload::CudaGraphGuardStats graph_stats{};
  bool warmed = false;
  const H3DiTTp2* graph_model = nullptr;
  const float* graph_cos = nullptr;
  const float* graph_sin = nullptr;
  const int* graph_tags = nullptr;

  DitWorkspaceTp2() = default;
  ~DitWorkspaceTp2();
  DitWorkspaceTp2(const DitWorkspaceTp2&) = delete;
  DitWorkspaceTp2& operator=(const DitWorkspaceTp2&) = delete;

  void reset_graphs(bool count_invalidation = false, bool keep_warmed = false);
  void ensure(int dev0, int dev1, int num_txt, int num_img, bool fp8_mode);
};

// Loads a TP=2 sharded FP8 DiT across two NVLink-connected GPUs in parallel.
std::unique_ptr<H3DiTTp2> load_dit_tp2(WeightStore& ws0, WeightStore& ws1,
                                       int gpu0, int gpu1, bool fp8);

// One denoise forward across 2 GPUs with NVLink TP=2 + fused P2P AllReduce +
// dual-GPU CUDA Graph replay. Inputs/outputs live on rt0.device (gpu0).
void dit_forward_tp2(H3Runtime& rt0, H3Runtime& rt1, const H3DiTTp2& m,
                     const float* image_rows, const Bf16* text_rows,
                     int num_txt, int num_img, const float* temb,
                     const float* cos, const float* sin, const int* tags,
                     int pdd_step, float* velocity, DitWorkspaceTp2* ws = nullptr,
                     bool reuse_refined_text = false, uint64_t logic_gen = 1,
                     uint64_t layout_epoch = 1,
                     const DitEditCtx* edit = nullptr);

// ============================================================================
// Generalized NVLink Tensor-Parallel DiT (TP=N, N = 1/2/4).
//
// This is the N-way generalization of the TP=2 path above. Heads (56) and the
// FFN intermediate (14336) divide evenly by N in {1,2,4}; every rank holds a
// contiguous column/row shard and the only cross-rank traffic is a one-shot
// sys-scope P2P BF16 All-Reduce of the two row-parallel partials per block
// (attention O_proj and FFN down), fused into the residual+RMSNorm+AdaLN
// kernel. AdaLN column shards are broadcast-written to every rank. Each rank
// captures its own 50-block body into one standalone CUDA Graph; the N-way
// rendezvous is an in-stream release/acquire spin barrier (zero host sync).
// The legacy H3DiTTp2 / dit_forward_tp2 API is untouched and remains the
// backwards-compatible dit_gpu2 wiring.
// ============================================================================
constexpr int kTpMaxWorld = 4;
constexpr int kTpBarrierSlots = 128;  // > 2*kDitBlocks+1 (101)

struct DitTp {
  std::vector<std::unique_ptr<H3DiT>> ranks;
  std::vector<int> gpus;
  int world = 1;
  bool fp8 = true;
};

struct DitWorkspaceTp {
  int world = 1;
  std::vector<int> gpus;
  int cap_txt = 0;
  int cap_img = 0;

  std::vector<std::unique_ptr<DitWorkspace>> w;  // size world

  // Replicated rotary/tag tables on ranks 1..world-1 (rank 0 uses the caller
  // pointers directly). Each is allocated on its owning device.
  std::vector<DeviceBuf> tags_rep, cos_rep, sin_rep;

  // Per-rank N-way barrier slots: [world * kTpBarrierSlots] uint32. Cell
  // [sender_rank * kTpBarrierSlots + barrier_id] is written by sender.
  std::vector<DeviceBuf> slots;
  std::vector<DeviceBuf> epoch;
  cudaEvent_t copy_done = nullptr;

  // Per-rank captured 50-block body graph + one shared guard/stats.
  std::vector<cudaGraphExec_t> graphs;
  umminfer::native_hot_reload::CudaGraphGuard graph_guard{};
  umminfer::native_hot_reload::CudaGraphGuardStats graph_stats{};
  bool warmed = false;
  bool fp32_reduce = false;  // high-fidelity FP32 partial All-Reduce path
  const DitTp* graph_model = nullptr;
  const float* graph_cos = nullptr;
  const float* graph_sin = nullptr;
  const int* graph_tags = nullptr;
  bool graph_fp32_reduce = false;  // key: captured graph depends on fp32_reduce
  int graph_num_ref = -1;
  int graph_num_temb = -1;

  DitWorkspaceTp() = default;
  ~DitWorkspaceTp();
  DitWorkspaceTp(const DitWorkspaceTp&) = delete;
  DitWorkspaceTp& operator=(const DitWorkspaceTp&) = delete;

  void reset_graphs(bool count_invalidation = false, bool keep_warmed = false);
  void ensure(const std::vector<int>& devs, int num_txt, int num_img,
              bool fp8_mode);
};

// Loads an N-way sharded FP8 DiT across gpus (one WeightStore pointer per
// GPU/rank, owned by the caller). Rank 0 additionally owns the replicated
// globals + text refiner.
std::unique_ptr<DitTp> load_dit_tp(std::vector<WeightStore*> ws,
                                   const std::vector<int>& gpus, bool fp8);

// One denoise forward across N GPUs. rts[i] is the runtime for gpus[i];
// inputs/outputs live on rts[0] (gpus[0]).
void dit_forward_tp(std::vector<H3Runtime*> rts, const DitTp& m,
                    const float* image_rows, const Bf16* text_rows,
                    int num_txt, int num_img, const float* temb,
                    const float* cos, const float* sin, const int* tags,
                    int pdd_step, float* velocity, DitWorkspaceTp* ws = nullptr,
                    bool reuse_refined_text = false, uint64_t logic_gen = 1,
                    uint64_t layout_epoch = 1,
                    const DitEditCtx* edit = nullptr);

}  // namespace umminfer::h3
