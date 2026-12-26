// SPDX-License-Identifier: Apache-2.0
// Host unit test verifying Dsv41TierVQBridge integration with libtiervq_backend.

#include "dsv41_tiervq_bridge.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(float));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

int main() {
  using namespace umminfer::deepseek_v41;

  // 1. Verify A3 KV-Source Protected non-uniform layer budget (exact avg K=48)
  TierVQEngineConfig cfg;
  cfg.avg_hot_k = 48;
  cfg.kv_source_protect = true;
  Dsv41TierVQBridge bridge(cfg);

  const auto& budgets = bridge.layer_hot_budgets();
  assert(budgets.size() == 40);
  const int sum = std::accumulate(budgets.begin(), budgets.end(), 0);
  assert(sum == 40 * 48);
  for (int l = 12; l <= 24; ++l) assert(budgets[l] == 76);

  // 2. Verify Hot + Cold dual-tier dispatch across M=6 speculative verify tokens
  constexpr int32_t E = 8, H = 512, I = 256, N13 = 2 * I, M = 6, K_top = 6;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 0.3f);
  std::uniform_int_distribution<int> ud(0, 255);

  std::vector<float> cb13(256 * 8), cb2(256 * 8);
  for (auto& v : cb13) v = nd(rng);
  for (auto& v : cb2)  v = nd(rng);

  std::vector<uint8_t> w13_idx((size_t)E * N13 * (H / 8));
  std::vector<uint16_t> w13_s((size_t)E * N13 * (H / 256));
  std::vector<uint8_t> w2_idx((size_t)E * H * (I / 8));
  std::vector<uint16_t> w2_s((size_t)E * H * (I / 256));
  for (auto& b : w13_idx) b = static_cast<uint8_t>(ud(rng));
  for (auto& s : w13_s)   s = f32_to_bf16(0.05f);
  for (auto& b : w2_idx)  b = static_cast<uint8_t>(ud(rng));
  for (auto& s : w2_s)    s = f32_to_bf16(0.05f);

  std::vector<uint32_t> w13_q, w2_q;
  std::vector<uint16_t> w13_st, w2_st;
  tiervq::pack_coalesced_u32_weights(w13_idx.data(), w13_s.data(), E, N13, H, w13_q, w13_st);
  tiervq::pack_coalesced_u32_weights(w2_idx.data(), w2_s.data(), E, H, I, w2_q, w2_st);

  tiervq_cold_layer_desc_t desc{};
  desc.w13_q_u32 = w13_q.data();
  desc.w13_s_bf16 = w13_st.data();
  desc.w2_q_u32 = w2_q.data();
  desc.w2_s_bf16 = w2_st.data();
  desc.cb13_f32 = cb13.data();
  desc.cb2_f32 = cb2.data();
  desc.num_experts = E;
  desc.hidden = H;
  desc.inter = I;
  desc.swiglu_limit = 10.0f;

  std::vector<uint16_t> x_bf16(M * H, f32_to_bf16(0.2f));
  std::vector<int32_t> topk_ids(M * K_top);
  std::vector<float> topk_w(M * K_top, 0.25f);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K_top; ++k)
      topk_ids[m * K_top + k] = (k + m) % E;

  std::vector<int16_t> hot_slot(E, -1);
  hot_slot[0] = 0; hot_slot[1] = 1; hot_slot[2] = 2; hot_slot[3] = 3;

  tiervq_workspace_t ws{};
  ws.max_m = M;
  ws.max_union = M * K_top;
  std::vector<float> y_out(M * H, 0.0f);

  int hot_calls = 0;
  auto status = bridge.forward_layer(
      /*layer_id=*/14, desc, x_bf16.data(), topk_ids.data(), topk_w.data(),
      hot_slot.data(), &ws, y_out.data(), M, nullptr,
      [&](int lid, const uint16_t*, const int32_t*, const float*,
          const int16_t*, float* y, int32_t m_cnt, int32_t, void*) {
        assert(lid == 14);
        assert(m_cnt == M);
        ++hot_calls;
        y[0] += 1.0f;
      });

  assert(status == TIERVQ_OK);
  assert(hot_calls == 1);
  double norm2 = 0.0;
  for (float v : y_out) {
    assert(std::isfinite(v));
    norm2 += (double)v * v;
  }
  assert(norm2 > 0.0);
  std::printf("[PASS] test_dsv41_tiervq (M=6 DSpark verify, L12..24 K=76, norm=%.4f)\n",
              std::sqrt(norm2));
  return 0;
}
