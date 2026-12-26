// SPDX-License-Identifier: Apache-2.0
// Bridge connecting ummInfer's DeepSeek-V4.1 engine (native/deepseek_v41/)
// with the backend-agnostic TierVQ-MoE dual-tier library (native/tiervq/).
//
// Enables running 552B DeepSeek-V4.1-Flash inside 102-111 GiB unified memory
// (e.g. a single 128 GiB AMD Ryzen AI Max+ 395 or 2x96 GiB GPUs) at near-lossless
// quality (A1: WikiText PPL 2.904 vs 2.966, MMLU-500 81.8% vs 83.6%, GSM8K-80
// 90.0% vs 87.5%, 135K agent trace 6/6) with 0% expert skipping and 0 ms SSD stall.
// Works seamlessly with native DSpark k=5 speculative verification (M = 6).

#pragma once

#include "tiervq/backend.hpp"
#include "tiervq/tiervq_c_api.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace umminfer::deepseek_v41 {

struct TierVQEngineConfig {
  int num_layers = 40;
  int num_experts = 384;
  int top_k = 6;
  int avg_hot_k = 48;            // 48 -> 102.0 GiB (non-overlap) or 110.4 GiB (all-384 cold shadow)
  bool kv_source_protect = true; // A3: L12..L24 K=76, other layers K=34..35 (exact avg K=48)
  int kv_prot_start = 12;
  int kv_prot_end = 24;
  int kv_prot_hot_k = 76;
  int async_nvme_delay_steps = 2; // Non-blocking io_uring promotion latency in tokens
};

// Per-layer dual-tier routing & execution bridge for DeepSeek-V4.1.
class Dsv41TierVQBridge {
 public:
  using HotMxfp4Fn = std::function<void(
      int layer_id,
      const uint16_t* x_bf16,
      const int32_t* topk_ids_i32,
      const float* topk_w_f32,
      const int16_t* hot_slot_dev_i16,
      float* y_out_f32,
      int32_t M,
      int32_t top_k,
      void* stream)>;

  explicit Dsv41TierVQBridge(const TierVQEngineConfig& cfg) : cfg_(cfg) {
    tiervq::LayerBudgetConfig bcfg;
    bcfg.num_layers = cfg.num_layers;
    bcfg.avg_hot_k = cfg.avg_hot_k;
    if (cfg.kv_source_protect) {
      bcfg.kv_prot_start = cfg.kv_prot_start;
      bcfg.kv_prot_end = cfg.kv_prot_end;
      bcfg.kv_prot_hot_k = cfg.kv_prot_hot_k;
    } else {
      bcfg.kv_prot_start = 1;
      bcfg.kv_prot_end = 0;
    }
    budgets_ = tiervq::build_layer_hot_budgets(bcfg);
    page_tables_.reserve(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
      page_tables_.push_back(std::make_unique<tiervq::HotLruPageTable>(
          l, cfg.num_experts, budgets_[l], cfg.async_nvme_delay_steps));
    }
  }

  const std::vector<int>& layer_hot_budgets() const { return budgets_; }
  tiervq::HotLruPageTable& page_table(int layer_id) { return *page_tables_[layer_id]; }

  // Execute one dual-tier MoE layer for M tokens (M=1 decode or M=6 DSpark verify):
  //   1. Hot-Tier MXFP4 runs hits (hot_slot_dev_i16[eid] >= 0) via active backend.
  //   2. Cold-Tier 1-bit SC-LUT-VQ runs misses (hot_slot_dev_i16[eid] == -1) via
  //      libtiervq_backend (CPU / CUDA SM90 / AMD HIP RDNA 3.5), zero skip, zero stall.
  tiervq_status_t forward_layer(
      int layer_id,
      const tiervq_cold_layer_desc_t& cold_desc,
      const uint16_t* x_bf16,
      const int32_t* topk_ids_i32,
      const float* topk_w_f32,
      const int16_t* hot_slot_dev_i16,
      tiervq_workspace_t* ws,
      float* y_out_f32,
      int32_t M,
      void* stream,
      const HotMxfp4Fn& launch_hot_mxfp4) {
    if (launch_hot_mxfp4 && budgets_[layer_id] > 0) {
      launch_hot_mxfp4(layer_id, x_bf16, topk_ids_i32, topk_w_f32,
                       hot_slot_dev_i16, y_out_f32, M, cfg_.top_k, stream);
    }
    return tiervq_cold_moe_forward(&cold_desc, x_bf16, topk_ids_i32, topk_w_f32,
                                   hot_slot_dev_i16, ws, y_out_f32, M, cfg_.top_k,
                                   stream);
  }

 private:
  TierVQEngineConfig cfg_;
  std::vector<int> budgets_;
  std::vector<std::unique_ptr<tiervq::HotLruPageTable>> page_tables_;
};

}  // namespace umminfer::deepseek_v41
