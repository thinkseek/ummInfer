// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 PagedAttention Parity, Latency/BW, CUDA-Graph & 3-Tier L1/L2/L3 DMA Benchmark.
#include "paged_attention.cuh"
#include "tiered_kv_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace umminfer::kv_cache;

namespace {

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL: " #cond " at " << __FILE__ << ":" << __LINE__        \
                << std::endl;                                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CUDA_OK(expr)                                                          \
  do {                                                                         \
    cudaError_t err__ = (expr);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::cerr << "CUDA FAIL: " << cudaGetErrorString(err__) << " at "        \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

inline float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
inline __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }

double cosine_similarity(const std::vector<float>& a,
                         const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

// Exact FP32 reference for GQA + SWA + optional RelBias + Sink + Sigmoid Gate.
std::vector<float> reference_attention_f32(
    const std::vector<__nv_bfloat16>& q_bf,
    const std::vector<__nv_bfloat16>& k_bf,
    const std::vector<__nv_bfloat16>& v_bf,
    const std::vector<__nv_bfloat16>* rel_s_bf,
    const std::vector<__nv_bfloat16>* rel_proj_t_bf,
    const std::vector<__nv_bfloat16>* sinks_bf,
    const std::vector<__nv_bfloat16>* gate_raw_bf, int m, int start_pos,
    int num_q_heads, int num_kv_heads, int head_dim, int swa_window,
    int rel_extent) {
  const int gqa_ratio = num_q_heads / num_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  std::vector<float> out(static_cast<size_t>(m) * num_q_heads * head_dim, 0.0f);

  for (int mi = 0; mi < m; ++mi) {
    const int q_pos = start_pos + mi;
    const int kv_start = (swa_window > 0) ? std::max(0, q_pos - swa_window + 1) : 0;
    const int kv_end = q_pos;
    for (int h = 0; h < num_q_heads; ++h) {
      const int kv_h = h / gqa_ratio;
      std::vector<double> scores(kv_end - kv_start + 1);
      double max_s = -1e30;
      if (sinks_bf != nullptr) {
        max_s = bf16_to_f32((*sinks_bf)[static_cast<size_t>(mi) * num_q_heads + h]);
      }

      for (int kp = kv_start; kp <= kv_end; ++kp) {
        double dot = 0.0;
        const size_t q_off = (static_cast<size_t>(mi) * num_q_heads + h) * head_dim;
        const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kv_h) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(bf16_to_f32(q_bf[q_off + d])) *
                 static_cast<double>(bf16_to_f32(k_bf[k_off + d]));
        }
        double sc = dot * scale;
        if (rel_s_bf != nullptr && rel_proj_t_bf != nullptr && rel_extent > 0) {
          const int dist = q_pos - kp;
          if (dist >= 0 && dist < rel_extent) {
            double rb = 0.0;
            const size_t rs_off = (static_cast<size_t>(mi) * num_q_heads + h) * 16;
            const size_t rp_off = static_cast<size_t>(dist) * 16;
            for (int r = 0; r < 16; ++r) {
              rb += static_cast<double>(bf16_to_f32((*rel_s_bf)[rs_off + r])) *
                    static_cast<double>(bf16_to_f32((*rel_proj_t_bf)[rp_off + r]));
            }
            sc += rb;
          }
        }
        scores[kp - kv_start] = sc;
        max_s = std::max(max_s, sc);
      }

      double denom = 0.0;
      if (sinks_bf != nullptr) {
        const double sk =
            bf16_to_f32((*sinks_bf)[static_cast<size_t>(mi) * num_q_heads + h]);
        denom += std::exp(sk - max_s);
      }
      for (double& sc : scores) {
        sc = std::exp(sc - max_s);
        denom += sc;
      }

      const size_t o_off = (static_cast<size_t>(mi) * num_q_heads + h) * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int kp = kv_start; kp <= kv_end; ++kp) {
          const size_t v_off =
              (static_cast<size_t>(kp) * num_kv_heads + kv_h) * head_dim;
          acc += scores[kp - kv_start] *
                 static_cast<double>(bf16_to_f32(v_bf[v_off + d]));
        }
        float val = static_cast<float>(acc / denom);
        if (gate_raw_bf != nullptr) {
          float a_bf = bf16_to_f32(f32_to_bf16(val));
          float g = bf16_to_f32((*gate_raw_bf)[o_off + d]);
          val = a_bf / (1.0f + std::exp(-g));
        }
        out[o_off + d] = val;
      }
    }
  }
  return out;
}

std::vector<__nv_bfloat16> rand_bf16(size_t n, uint32_t seed,
                                     float stddev = 0.5f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<__nv_bfloat16> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(dist(rng));
  return out;
}

void run_parity_case(const char* name, int seq_len, int m, int swa_window,
                     bool with_modifiers, bool fp8_kv, double min_cos) {
  constexpr int kNumSlots = 4;
  constexpr int kSlotIdx = 2;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kBlockSize = 16;
  constexpr int kRelExtent = 1024;

  const int total_seq = seq_len;
  const int start_pos = total_seq - m;
  const int num_logical_blocks = (total_seq + kBlockSize - 1) / kBlockSize;
  const int num_phys_blocks = num_logical_blocks + 8;

  // Randomized non-contiguous physical block table!
  std::vector<int32_t> perm(num_phys_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937 rng(1000 + seq_len + m * 7 + (fp8_kv ? 99 : 0));
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int32_t> h_bt(perm.begin(), perm.begin() + num_logical_blocks);

  auto h_k = rand_bf16(static_cast<size_t>(total_seq) * kKVHeads * kHeadDim, 11, 0.5f);
  auto h_v = rand_bf16(static_cast<size_t>(total_seq) * kKVHeads * kHeadDim, 22, 0.5f);
  auto h_q = rand_bf16(static_cast<size_t>(m) * kQHeads * kHeadDim, 33, 0.5f);

  std::vector<__nv_bfloat16> h_rel_s, h_rel_proj_t, h_sinks, h_gate;
  if (with_modifiers) {
    h_rel_s = rand_bf16(static_cast<size_t>(m) * kQHeads * 16, 44, 0.25f);
    h_rel_proj_t = rand_bf16(static_cast<size_t>(kRelExtent) * 16, 55, 0.25f);
    h_sinks = rand_bf16(static_cast<size_t>(m) * kQHeads, 66, 1.0f);
    h_gate = rand_bf16(static_cast<size_t>(m) * kQHeads * kHeadDim, 77, 1.0f);
  }

  TieredKvConfig cfg;
  cfg.num_slots = kNumSlots;
  cfg.kv_heads = kKVHeads;
  cfg.head_dim = kHeadDim;
  cfg.block_size = kBlockSize;
  cfg.fp8_kv = fp8_kv;
  cfg.enable_cuda = true;
  cfg.l1_budget_bytes =
      static_cast<uint64_t>(num_phys_blocks) * cfg.bytes_per_page();
  cfg.l2_ram_budget_bytes = 0;
  cfg.l3_disk_budget_bytes = 0;
  TieredPagedKvCache cache(cfg);

  int32_t* d_bt = nullptr;
  __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out = nullptr;
  __nv_bfloat16 *d_rel_s = nullptr, *d_rel_proj = nullptr, *d_sinks = nullptr,
                *d_gate = nullptr;
  CUDA_OK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

  if (with_modifiers) {
    CUDA_OK(cudaMalloc(&d_rel_s, h_rel_s.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_rel_proj, h_rel_proj_t.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMemcpy(d_rel_s, h_rel_s.data(),
                       h_rel_s.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rel_proj, h_rel_proj_t.data(),
                       h_rel_proj_t.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sinks, h_sinks.data(),
                       h_sinks.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gate, h_gate.data(),
                       h_gate.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice));
  }

  // Append all `total_seq` tokens into shuffled paged slab via kernel.
  launch_paged_kv_append(d_k, d_v, cache.l1_data_ptr(), cache.l1_scales_ptr(),
                         d_bt, kSlotIdx, kNumSlots, kKVHeads, kHeadDim,
                         kBlockSize, total_seq, 0, nullptr, fp8_kv, nullptr);

  PagedAttentionScratch scratch(8, kQHeads, 32, kHeadDim);
  PagedAttentionParams p{};
  p.q = d_q;
  p.out = d_out;
  p.kv_data = cache.l1_data_ptr();
  p.kv_scales = cache.l1_scales_ptr();
  p.block_table = d_bt;
  p.rel_s = d_rel_s;
  p.rel_proj_t = d_rel_proj;
  p.sinks = d_sinks;
  p.gate_raw = d_gate;
  p.m = m;
  p.start_pos = start_pos;
  p.d_pos = nullptr;
  p.slot_idx = kSlotIdx;
  p.num_slots = kNumSlots;
  p.num_q_heads = kQHeads;
  p.num_kv_heads = kKVHeads;
  p.head_dim = kHeadDim;
  p.block_size = kBlockSize;
  p.swa_window = swa_window;
  p.rel_extent = with_modifiers ? kRelExtent : 0;
  p.fp8_kv = fp8_kv;
  p.num_splits = 0;  // auto
  p.workspace = scratch.view();

  launch_paged_attention(p, nullptr);
  CUDA_OK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out_bf(h_q.size());
  CUDA_OK(cudaMemcpy(h_out_bf.data(), d_out,
                     h_out_bf.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
  std::vector<float> got(h_out_bf.size());
  for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(h_out_bf[i]);

  auto ref = reference_attention_f32(
      h_q, h_k, h_v, with_modifiers ? &h_rel_s : nullptr,
      with_modifiers ? &h_rel_proj_t : nullptr,
      with_modifiers ? &h_sinks : nullptr,
      with_modifiers ? &h_gate : nullptr, m, start_pos, kQHeads, kKVHeads,
      kHeadDim, swa_window, with_modifiers ? kRelExtent : 0);

  const double cos = cosine_similarity(got, ref);
  const double mad = max_abs_diff(got, ref);
  std::printf("[PARITY] %-38s seq=%4d m=%d %-4s cos=%.7f max_diff=%.6f\n",
              name, seq_len, m, fp8_kv ? "FP8" : "BF16", cos, mad);
  CHECK(cos >= min_cos);

  cudaFree(d_bt);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_q);
  cudaFree(d_out);
  if (d_rel_s) cudaFree(d_rel_s);
  if (d_rel_proj) cudaFree(d_rel_proj);
  if (d_sinks) cudaFree(d_sinks);
  if (d_gate) cudaFree(d_gate);
}

void test_cuda_graph_capture_and_replay() {
  constexpr int kNumSlots = 2;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kBlockSize = 16;
  constexpr int kPrefill = 120;
  constexpr int kDecodeSteps = 12;  // crosses page boundary (120..131)!

  const int max_seq = kPrefill + kDecodeSteps;
  const int num_blocks = (max_seq + kBlockSize - 1) / kBlockSize;

  std::vector<int32_t> h_bt(num_blocks);
  for (int i = 0; i < num_blocks; ++i) h_bt[i] = num_blocks - 1 - i;

  auto h_k = rand_bf16(static_cast<size_t>(max_seq) * kKVHeads * kHeadDim, 101);
  auto h_v = rand_bf16(static_cast<size_t>(max_seq) * kKVHeads * kHeadDim, 202);
  auto h_q_all =
      rand_bf16(static_cast<size_t>(kDecodeSteps) * kQHeads * kHeadDim, 303);

  TieredKvConfig cfg;
  cfg.num_slots = kNumSlots;
  cfg.kv_heads = kKVHeads;
  cfg.head_dim = kHeadDim;
  cfg.block_size = kBlockSize;
  cfg.fp8_kv = false;
  cfg.l1_budget_bytes = static_cast<uint64_t>(num_blocks) * cfg.bytes_per_page();
  cfg.l2_ram_budget_bytes = 0;
  TieredPagedKvCache cache(cfg);

  int32_t* d_bt = nullptr;
  int* d_pos = nullptr;
  __nv_bfloat16 *d_k_pre = nullptr, *d_v_pre = nullptr;
  __nv_bfloat16 *d_k_step = nullptr, *d_v_step = nullptr, *d_q_step = nullptr,
                *d_out = nullptr;
  CUDA_OK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_pos, sizeof(int)));
  CUDA_OK(cudaMalloc(&d_k_pre, kPrefill * kKVHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_v_pre, kPrefill * kKVHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_k_step, kKVHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_v_step, kKVHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_q_step, kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_out, kQHeads * kHeadDim * sizeof(__nv_bfloat16)));

  CUDA_OK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_k_pre, h_k.data(),
                     kPrefill * kKVHeads * kHeadDim * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_v_pre, h_v.data(),
                     kPrefill * kKVHeads * kHeadDim * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  // Prefill positions [0..kPrefill-1]
  launch_paged_kv_append(d_k_pre, d_v_pre, cache.l1_data_ptr(), nullptr, d_bt,
                         0, kNumSlots, kKVHeads, kHeadDim, kBlockSize, kPrefill,
                         0, nullptr, false, stream);
  CUDA_OK(cudaStreamSynchronize(stream));

  // Capture 1-step decode graph (append + split-KV paged attention with d_pos).
  PagedAttentionScratch scratch(1, kQHeads, 16, kHeadDim);
  PagedAttentionParams p{};
  p.q = d_q_step;
  p.out = d_out;
  p.kv_data = cache.l1_data_ptr();
  p.block_table = d_bt;
  p.m = 1;
  p.d_pos = d_pos;
  p.slot_idx = 0;
  p.num_slots = kNumSlots;
  p.num_q_heads = kQHeads;
  p.num_kv_heads = kKVHeads;
  p.head_dim = kHeadDim;
  p.block_size = kBlockSize;
  p.swa_window = 0;
  p.fp8_kv = false;
  p.num_splits = 16;
  p.workspace = scratch.view();

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_paged_kv_append(d_k_step, d_v_step, cache.l1_data_ptr(), nullptr, d_bt,
                         0, kNumSlots, kKVHeads, kHeadDim, kBlockSize, 1, 0,
                         d_pos, false, stream);
  launch_paged_attention(p, stream);
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  double min_cos = 1.0;
  for (int step = 0; step < kDecodeSteps; ++step) {
    const int pos = kPrefill + step;
    CUDA_OK(cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice,
                            stream));
    CUDA_OK(cudaMemcpyAsync(
        d_k_step, h_k.data() + static_cast<size_t>(pos) * kKVHeads * kHeadDim,
        kKVHeads * kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
        stream));
    CUDA_OK(cudaMemcpyAsync(
        d_v_step, h_v.data() + static_cast<size_t>(pos) * kKVHeads * kHeadDim,
        kKVHeads * kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
        stream));
    CUDA_OK(cudaMemcpyAsync(
        d_q_step,
        h_q_all.data() + static_cast<size_t>(step) * kQHeads * kHeadDim,
        kQHeads * kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
        stream));
    CUDA_OK(cudaGraphLaunch(graph_exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_out_bf(kQHeads * kHeadDim);
    CUDA_OK(cudaMemcpy(h_out_bf.data(), d_out,
                       h_out_bf.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost));
    std::vector<float> got(h_out_bf.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(h_out_bf[i]);

    std::vector<__nv_bfloat16> q_step(
        h_q_all.begin() + static_cast<size_t>(step) * kQHeads * kHeadDim,
        h_q_all.begin() + static_cast<size_t>(step + 1) * kQHeads * kHeadDim);
    auto ref = reference_attention_f32(q_step, h_k, h_v, nullptr, nullptr,
                                       nullptr, nullptr, 1, pos, kQHeads,
                                       kKVHeads, kHeadDim, 0, 0);
    min_cos = std::min(min_cos, cosine_similarity(got, ref));
  }

  std::printf("[CUDA-GRAPH] 12-step dynamic *d_pos replay across page boundary: "
              "min_cos=%.7f\n",
              min_cos);
  CHECK(min_cos >= 0.99999);

  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaFree(d_bt);
  cudaFree(d_pos);
  cudaFree(d_k_pre);
  cudaFree(d_v_pre);
  cudaFree(d_k_step);
  cudaFree(d_v_step);
  cudaFree(d_q_step);
  cudaFree(d_out);
}

void run_sm90_latency_benchmark() {
  constexpr int kNumSlots = 2;
  constexpr int kQHeads = 24;
  constexpr int kKVHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kBlockSize = 16;
  constexpr int kMaxSeq = 8192;
  constexpr int kNumBlocks = kMaxSeq / kBlockSize;

  std::vector<int32_t> h_bt(kNumBlocks);
  std::iota(h_bt.begin(), h_bt.end(), 0);
  std::mt19937 rng(777);
  std::shuffle(h_bt.begin(), h_bt.end(), rng);

  int32_t* d_bt = nullptr;
  __nv_bfloat16 *d_q = nullptr, *d_out = nullptr;
  CUDA_OK(cudaMalloc(&d_bt, kNumBlocks * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_q, kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_out, kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemcpy(d_bt, h_bt.data(), kNumBlocks * sizeof(int32_t),
                     cudaMemcpyHostToDevice));
  auto h_q = rand_bf16(kQHeads * kHeadDim, 555);
  CUDA_OK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

  PagedAttentionScratch scratch(1, kQHeads, 64, kHeadDim);
  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  CUDA_OK(cudaEventCreate(&ev_start));
  CUDA_OK(cudaEventCreate(&ev_stop));

  std::printf("\n=== SM90 Split-KV PagedAttention Decode Benchmark (m=1, 24Q:8KV, D=128) ===\n");
  std::printf("%-8s | %-6s | %-10s | %-12s | %-10s\n", "seq_len", "dtype",
              "lat (us)", "KV read (MB)", "eff BW GB/s");
  std::printf("---------------------------------------------------------------\n");

  const int seqs[] = {128, 1024, 4096, 8192};
  for (bool fp8 : {false, true}) {
    TieredKvConfig cfg;
    cfg.num_slots = kNumSlots;
    cfg.kv_heads = kKVHeads;
    cfg.head_dim = kHeadDim;
    cfg.block_size = kBlockSize;
    cfg.fp8_kv = fp8;
    cfg.l1_budget_bytes =
        static_cast<uint64_t>(kNumBlocks) * cfg.bytes_per_page();
    cfg.l2_ram_budget_bytes = 0;
    TieredPagedKvCache cache(cfg);

    // Initialize scales to 1.0 so FP8 values are clean non-zero.
    if (fp8) {
      std::vector<float> ones(cache.scale_bytes_per_page() / sizeof(float), 0.01f);
      std::vector<uint8_t> zeros(cache.data_bytes_per_page(), 0x38);
      for (int b = 0; b < kNumBlocks; ++b) {
        cache.write_l1_block_from_host(b, zeros.data(), ones.data());
      }
    }

    for (int seq : seqs) {
      PagedAttentionParams p{};
      p.q = d_q;
      p.out = d_out;
      p.kv_data = cache.l1_data_ptr();
      p.kv_scales = cache.l1_scales_ptr();
      p.block_table = d_bt;
      p.m = 1;
      p.start_pos = seq - 1;
      p.slot_idx = 0;
      p.num_slots = kNumSlots;
      p.num_q_heads = kQHeads;
      p.num_kv_heads = kKVHeads;
      p.head_dim = kHeadDim;
      p.block_size = kBlockSize;
      p.swa_window = 0;
      p.fp8_kv = fp8;
      p.num_splits = 0;
      p.workspace = scratch.view();

      constexpr int kWarmup = 20;
      constexpr int kIters = 100;
      for (int i = 0; i < kWarmup; ++i) launch_paged_attention(p, nullptr);
      CUDA_OK(cudaDeviceSynchronize());

      CUDA_OK(cudaEventRecord(ev_start));
      for (int i = 0; i < kIters; ++i) launch_paged_attention(p, nullptr);
      CUDA_OK(cudaEventRecord(ev_stop));
      CUDA_OK(cudaEventSynchronize(ev_stop));

      float ms = 0.0f;
      CUDA_OK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      const double us = (static_cast<double>(ms) * 1000.0) / kIters;
      const double kv_bytes =
          static_cast<double>(seq) * 2.0 * kKVHeads *
          (fp8 ? (kHeadDim * 1.0 + sizeof(float)) : (kHeadDim * 2.0));
      const double total_bytes =
          kv_bytes + 2.0 * kQHeads * kHeadDim * 2.0;  // + Q read + O write
      const double bw_gbs = total_bytes / (us * 1e-6) / 1e9;

      std::printf("%-8d | %-6s | %8.2f us | %9.2f MB | %8.1f GB/s\n", seq,
                  fp8 ? "FP8" : "BF16", us, kv_bytes / (1024.0 * 1024.0),
                  bw_gbs);
    }
  }

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);
  cudaFree(d_bt);
  cudaFree(d_q);
  cudaFree(d_out);
}

void run_tiered_e2e_sm90_benchmark(bool fp8_kv) {
  auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path l3_dir =
      std::filesystem::path("/tmp/opt4-kv-cache") /
      (std::string("l3_bench_") + (fp8_kv ? "fp8_" : "bf16_") +
       std::to_string(now));
  std::filesystem::create_directories(l3_dir);

  // Flagship Inkling-2-Mini geometry: 48 slots, 8 KV heads, D=128, block_size=16!
  // 1024-token prefix = 64 physical pages!
  constexpr int kPrefixBlocks = 64;  // 1024 tokens
  constexpr int kPrefixTokens = kPrefixBlocks * 16;

  TieredKvConfig cfg = TieredKvConfig::inkling2_default(0, 0, 0, l3_dir.string(), fp8_kv);
  // Size L1 = 64 blocks (exact 1024-token prefix), L2 = 128 blocks (2x L1 host
  // pinned RAM for zero-copy PCIe Gen5 H2D/D2H), L3 = 256 blocks on NVMe disk.
  cfg.l1_budget_bytes = static_cast<uint64_t>(kPrefixBlocks) * cfg.bytes_per_page();
  cfg.l2_ram_budget_bytes =
      static_cast<uint64_t>(kPrefixBlocks * 2) * cfg.bytes_per_page();
  cfg.l3_disk_budget_bytes =
      static_cast<uint64_t>(kPrefixBlocks * 4) * cfg.disk_bytes_per_page();
  cfg.enable_cuda = true;

  TieredPagedKvCache cache(cfg);
  CHECK(cache.is_cuda_backed());

  const size_t data_bytes = cache.data_bytes_per_page();
  const size_t scale_bytes = cache.scale_bytes_per_page();
  const double total_mb =
      static_cast<double>(kPrefixBlocks) * cache.bytes_per_page() / (1024.0 * 1024.0);

  // Build deterministic 64-block prefix with unique per-block payload checksums.
  std::vector<int> prefix_tokens(kPrefixTokens);
  std::iota(prefix_tokens.begin(), prefix_tokens.end(), 10000);
  const auto hashes = cache.compute_prefix_hashes(prefix_tokens);
  CHECK(hashes.size() == kPrefixBlocks);

  std::vector<uint64_t> expected_cksums(kPrefixBlocks);
  std::vector<uint8_t> tmp_data(data_bytes);
  std::vector<float> tmp_scales(scale_bytes / sizeof(float));

  std::vector<int32_t> prefix_blks;
  prefix_blks.reserve(kPrefixBlocks);
  for (int b = 0; b < kPrefixBlocks; ++b) {
    int32_t pb = cache.allocate_block();
    // Fill fast deterministic pattern (stamp block index every 64 bytes).
    uint64_t word = 0xCAFEBABE00000000ull | static_cast<uint64_t>(b);
    for (size_t off = 0; off + 8 <= data_bytes; off += 8) {
      uint64_t v = word ^ (static_cast<uint64_t>(off) * 0x9E3779B97F4A7C15ull);
      std::memcpy(tmp_data.data() + off, &v, 8);
    }
    for (size_t i = 0; i < tmp_scales.size(); ++i) {
      tmp_scales[i] = 0.01f * static_cast<float>((b + 1) + (i % 13));
    }
    expected_cksums[b] = compute_payload_checksum(
        tmp_data.data(), data_bytes,
        scale_bytes > 0 ? tmp_scales.data() : nullptr, scale_bytes);
    cache.write_l1_block_from_host(
        pb, tmp_data.data(), scale_bytes > 0 ? tmp_scales.data() : nullptr);
    pb = cache.commit_block(pb, hashes[b]);
    prefix_blks.push_back(pb);
  }
  cache.release_sequence_blocks(prefix_blks);

  // Phase 1: Evict all 64 blocks L1(HBM3) -> L2(Pinned RAM) and measure D2H GB/s!
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> churn1;
  churn1.reserve(kPrefixBlocks);
  for (int b = 0; b < kPrefixBlocks; ++b) {
    int32_t pb = cache.allocate_block();
    std::vector<int> ctoks(16, 500000 + b);
    pb = cache.commit_block(pb, cache.compute_prefix_hashes(ctoks)[0]);
    churn1.push_back(pb);
  }
  cache.flush_async();
  auto t1 = std::chrono::steady_clock::now();
  const double d2h_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double d2h_gbs = (total_mb / 1024.0) / (d2h_ms / 1000.0);
  cache.release_sequence_blocks(churn1);

  for (int b = 0; b < kPrefixBlocks; ++b) {
    CHECK(cache.locate_block_tier(hashes[b]) == 2);
  }

  // Phase 2: Async Preload all 64 blocks L2(Pinned RAM) -> L1(HBM3) & measure H2D GB/s!
  t0 = std::chrono::steady_clock::now();
  auto h_l2 = cache.preload_prefix(prefix_tokens);
  auto res_l2 = cache.await_preload(h_l2, nullptr);
  t1 = std::chrono::steady_clock::now();
  const double l2_preload_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double h2d_gbs = (total_mb / 1024.0) / (l2_preload_ms / 1000.0);

  CHECK(res_l2.matched_prefix_tokens == kPrefixTokens);
  CHECK(res_l2.l2_hits == kPrefixBlocks);
  // Release back to L1 LRU (note: all 64 blocks are also already cached in L2).
  cache.release_sequence_blocks(res_l2.block_table);

  // Phase 3: Push 3 passes of 64 blocks (192 blocks = L1 + L2) so all 64 prefix
  // blocks cascade L1 -> L2 -> L3 (NVMe)!
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<int32_t> churn;
    for (int b = 0; b < kPrefixBlocks; ++b) {
      int32_t pb = cache.allocate_block();
      std::vector<int> ctoks(16, 700000 + pass * 1000 + b);
      pb = cache.commit_block(pb, cache.compute_prefix_hashes(ctoks)[0]);
      churn.push_back(pb);
    }
    cache.release_sequence_blocks(churn);
  }
  cache.flush_async();

  for (int b = 0; b < kPrefixBlocks; ++b) {
    CHECK(cache.locate_block_tier(hashes[b]) == 3);
  }

  // Phase 4: Proactive Async Preload L3(NVMe) -> L2(Pinned) -> L1(HBM3)!
  t0 = std::chrono::steady_clock::now();
  auto h_l3 = cache.preload_prefix(prefix_tokens);
  auto res_l3 = cache.await_preload(h_l3, nullptr);
  t1 = std::chrono::steady_clock::now();
  const double l3_preload_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double l3_gbs = (total_mb / 1024.0) / (l3_preload_ms / 1000.0);

  CHECK(res_l3.matched_prefix_tokens == kPrefixTokens);
  CHECK(res_l3.l3_hits == kPrefixBlocks);

  // Verify 100% bit-exact integrity across ALL 64 pages (48 slots x 1024 tokens)!
  for (int b = 0; b < kPrefixBlocks; ++b) {
    cache.read_l1_block_to_host(
        res_l3.block_table[b], tmp_data.data(),
        scale_bytes > 0 ? tmp_scales.data() : nullptr);
    uint64_t got_cksum = compute_payload_checksum(
        tmp_data.data(), data_bytes,
        scale_bytes > 0 ? tmp_scales.data() : nullptr, scale_bytes);
    CHECK(got_cksum == expected_cksums[b]);
  }
  cache.release_sequence_blocks(res_l3.block_table);

  auto st = cache.stats();
  std::printf("\n=== 3-Tier SM90 End-to-End 1024-tok Prefix (48 slots, 64 pages = %.2f MiB, %s) ===\n",
              total_mb, fp8_kv ? "FP8" : "BF16");
  std::printf("  L1(HBM3) -> L2(Pinned) Evict D2H: %6.2f ms (%5.2f GB/s)\n",
              d2h_ms, d2h_gbs);
  std::printf("  L2(Pinned) -> L1(HBM3) Preload:   %6.2f ms (%5.2f GB/s)\n",
              l2_preload_ms, h2d_gbs);
  std::printf("  L3(NVMe) -> L2 -> L1 Preload:     %6.2f ms (%5.2f GB/s) [bit-exact VERIFIED]\n",
              l3_preload_ms, l3_gbs);
  std::printf("  Stats: l2_hits=%llu l3_hits=%llu evict_l1_l2=%llu evict_l2_l3=%llu "
              "bytes_h2d=%.1fMB bytes_d2h=%.1fMB disk_r=%.1fMB disk_w=%.1fMB\n",
              static_cast<unsigned long long>(st.l2_hits),
              static_cast<unsigned long long>(st.l3_hits),
              static_cast<unsigned long long>(st.evictions_l1_to_l2),
              static_cast<unsigned long long>(st.evictions_l2_to_l3),
              st.bytes_h2d / (1024.0 * 1024.0),
              st.bytes_d2h / (1024.0 * 1024.0),
              st.bytes_disk_read / (1024.0 * 1024.0),
              st.bytes_disk_write / (1024.0 * 1024.0));

  std::error_code ec;
  std::filesystem::remove_all(l3_dir, ec);
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Running SM90 PagedAttention & 3-Tier KV Tests on %s (SM %d.%d, %d SMs)\n\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  // 1. Numerical parity tests (non-contiguous shuffled block_table).
  run_parity_case("Global m=1", 257, 1, 0, false, false, 0.99999);
  run_parity_case("Global m=8 verify", 512, 8, 0, false, false, 0.99999);
  run_parity_case("SWA-1024+RelBias+Sink+Gate m=1", 1536, 1, 1024, true, false, 0.99999);
  run_parity_case("Global m=1 FP8 E4M3", 512, 1, 0, false, true, 0.999);
  run_parity_case("SWA-1024+RelBias+Sink+Gate m=8 FP8", 1400, 8, 1024, true, true, 0.999);

  // 2. CUDA Graph capture & multi-step dynamic replay parity test.
  test_cuda_graph_capture_and_replay();

  // 3. SM90 Latency & Effective HBM3 Bandwidth Benchmark.
  run_sm90_latency_benchmark();

  // 4. Real SM90 3-Tier L1 <-> L2 <-> L3 Eviction & Async Preload Benchmark.
  run_tiered_e2e_sm90_benchmark(false);
  run_tiered_e2e_sm90_benchmark(true);

  std::printf("\nALL SM90 PAGED ATTENTION & 3-TIER KV TESTS PASSED!\n");
  return 0;
}
