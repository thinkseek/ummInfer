// SPDX-License-Identifier: Apache-2.0
//
// Standalone Hopper SM90 numerical parity test + single-layer latency
// micro-benchmark for all 5 DeepSeek-V4.1-Flash-1214 kernel groups.
//
// Build inside umminfer-hopper-dev:
//   nvcc -std=c++20 -O3 -arch=sm_90a -lineinfo \
//     dsv41_dense_fp8_sm90.cu dsv41_moe_sm90.cu dsv41_mla_indexer_sm90.cu \
//     dsv41_mhc_ar_sm90.cu dsv41_dspark_sm90.cu test_dsv41_kernels_sm90.cu \
//     -o test_dsv41_kernels_sm90
#include "dsv41_dense_fp8_sm90.cuh"
#include "dsv41_dspark_sm90.cuh"
#include "dsv41_indexer_sm90.cuh"
#include "dsv41_kernel_types.hpp"
#include "dsv41_mhc_ar_sm90.cuh"
#include "dsv41_mla_sm90.cuh"
#include "dsv41_moe_sm90.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace umminfer::dsv41::kernels;

#define CK(x)                                                                 \
  do {                                                                        \
    cudaError_t e__ = (x);                                                    \
    if (e__ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(e__),\
                   __FILE__, __LINE__);                                       \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

namespace {

inline float bf2f(bf16 v) { return __bfloat162float(v); }
inline bf16 f2bf(float v) { return __float2bfloat16_rn(v); }

inline float e8m0_cpu(uint8_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float fp8_e4m3_cpu(uint8_t b) {
  __nv_fp8_e4m3 x;
  std::memcpy(&x, &b, 1);
  return static_cast<float>(x);
}

inline uint8_t f32_to_fp8_cpu(float v) {
  __nv_fp8_e4m3 x(v);
  uint8_t b;
  std::memcpy(&b, &x, 1);
  return b;
}

inline float fp4_e2m1_cpu(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[code & 0xFu];
}

struct ErrStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cosine = 1.0;
};

ErrStats compare_f32(const std::vector<float>& ref,
                     const std::vector<float>& got) {
  double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i], b = got[i];
    if (std::isnan(a) || std::isnan(b)) {
      return {1e9, 1e9, 0.0};
    }
    const double d = std::abs(a - b);
    if (d > max_abs) max_abs = d;
    diff2 += d * d;
    ref2 += a * a;
    got2 += b * b;
    dot += a * b;
  }
  ErrStats s;
  s.max_abs = max_abs;
  s.rel_l2 = std::sqrt(diff2 / std::max(ref2, 1e-12));
  s.cosine = dot / std::max(std::sqrt(ref2 * got2), 1e-12);
  return s;
}

ErrStats compare_bf16(const std::vector<float>& ref,
                      const std::vector<bf16>& got) {
  std::vector<float> gf(got.size());
  for (size_t i = 0; i < got.size(); ++i) gf[i] = bf2f(got[i]);
  return compare_f32(ref, gf);
}

template <typename Fn>
float bench_us(Fn fn, cudaStream_t stream, int warmup = 20, int iters = 100) {
  for (int i = 0; i < warmup; ++i) fn();
  CK(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0, stream));
  for (int i = 0; i < iters; ++i) fn();
  CK(cudaEventRecord(e1, stream));
  CK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  return (ms * 1000.0f) / static_cast<float>(iters);
}

// ---- Test 1: Dense MXFP8 (decode M=1,6 + grouped wo_a + prefill M=32) -------

bool test_dense_mxfp8(cudaStream_t stream) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::uniform_int_distribution<int> exp_dist(121, 130);  // 2^-6 .. 2^3

  DenseSplitKWorkspace ws{};
  ws.max_tiles = 512;
  ws.max_sk = 8;
  CK(cudaMalloc(&ws.part,
                static_cast<size_t>(ws.max_tiles) * ws.max_sk * 8 * 64 *
                    sizeof(float)));
  CK(cudaMalloc(&ws.counters, ws.max_tiles * sizeof(int)));
  CK(cudaMemset(ws.counters, 0, ws.max_tiles * sizeof(int)));

  auto run_case = [&](const char* name, int m, int n, int k, int n_group,
                      int x_gstride) -> bool {
    const int x_cols = (n_group > 0) ? ((n / n_group) * x_gstride) : k;
    std::vector<bf16> h_x(m * x_cols);
    for (auto& v : h_x) v = f2bf(dist(rng));

    std::vector<uint8_t> h_w(static_cast<size_t>(n) * k);
    for (auto& b : h_w) b = f32_to_fp8_cpu(dist(rng) * 3.0f);
    std::vector<uint8_t> h_s((n / 32) * (k / 32));
    for (auto& s : h_s) s = static_cast<uint8_t>(exp_dist(rng));

    // Exact FP32 reference
    std::vector<float> ref(m * n, 0.0f);
    for (int t = 0; t < m; ++t) {
      for (int row = 0; row < n; ++row) {
        const int g = (n_group > 0) ? (row / n_group) : 0;
        const int x_off = g * x_gstride;
        double acc = 0.0;
        for (int col = 0; col < k; ++col) {
          const float xv = bf2f(h_x[t * x_cols + x_off + col]);
          const float wv =
              fp8_e4m3_cpu(h_w[static_cast<size_t>(row) * k + col]) *
              e8m0_cpu(h_s[(row / 32) * (k / 32) + (col / 32)]);
          acc += static_cast<double>(xv) * static_cast<double>(wv);
        }
        ref[t * n + row] = static_cast<float>(acc);
      }
    }

    bf16 *d_x, *d_y;
    uint8_t *d_wraw, *d_sraw;
    Mxfp8TcWeight wt{};
    wt.n = n;
    wt.k = k;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(bf16)));
    CK(cudaMalloc(&d_y, static_cast<size_t>(m) * n * sizeof(bf16)));
    CK(cudaMalloc(&d_wraw, h_w.size()));
    CK(cudaMalloc(&d_sraw, h_s.size()));
    CK(cudaMalloc(&wt.w_tc, h_w.size()));
    CK(cudaMalloc(&wt.scale_tc, h_s.size()));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(bf16),
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wraw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sraw, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));

    repack_mxfp8_tc(d_wraw, d_sraw, wt, stream);
    launch_dsv41_mxfp8_gemm(d_x, x_cols, wt, d_y, n, m, ws, stream, n_group,
                            x_gstride);
    CK(cudaStreamSynchronize(stream));

    std::vector<bf16> h_y(m * n);
    CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(bf16),
                  cudaMemcpyDeviceToHost));
    const auto st = compare_bf16(ref, h_y);
    // Wave 167: M >= 48 dispatches Humming SM90 MXFP8 W8A8 (FP8 E4M3 activations:
    // theoretical rel_l2 ~2.6e-2, cos ~0.99966); M < 48 stays exact BF16/FP16.
    const bool is_w8a8 = (m >= 48);
    const bool ok = is_w8a8 ? (st.rel_l2 < 3.5e-2 && st.cosine > 0.9994)
                            : (st.rel_l2 < 5e-3 && st.cosine > 0.99998);
    std::printf("[TEST Dense MXFP8] %-22s M=%2d N=%5d K=%5d rel_l2=%.2e cos=%.6f %s\n",
                name, m, n, k, st.rel_l2, st.cosine, ok ? "PASS" : "FAIL");

    CK(cudaFree(d_x));
    CK(cudaFree(d_y));
    CK(cudaFree(d_wraw));
    CK(cudaFree(d_sraw));
    CK(cudaFree(wt.w_tc));
    CK(cudaFree(wt.scale_tc));
    return ok;
  };

  bool ok = true;
  ok &= run_case("wqa_wkv M=1", 1, 1792, 5120, 0, 0);
  ok &= run_case("wqa_wkv M=6", 6, 1792, 5120, 0, 0);
  ok &= run_case("wq_b TP4 M=6", 6, 8192, 1280, 0, 0);
  ok &= run_case("wo_a grouped M=6", 6, 2048, 4096, 1024, 4096);
  ok &= run_case("wo_b TP4 M=6", 6, 5120, 2048, 0, 0);
  ok &= run_case("shared_w2 TP4 M=6", 6, 5120, 576, 0, 0);
  ok &= run_case("prefill wqa M=32", 32, 1792, 5120, 0, 0);
  ok &= run_case("prefill wqa M=64", 64, 1792, 5120, 0, 0);
  ok &= run_case("prefill sh13 M=64", 64, 1152, 5120, 0, 0);
  ok &= run_case("prefill wo_a M=36", 36, 2048, 4096, 1024, 4096);
  ok &= run_case("prefill wo_a M=40", 40, 2048, 4096, 1024, 4096);

  CK(cudaFree(ws.part));
  CK(cudaFree(ws.counters));
  return ok;
}

// ---- Test 2: MXFP4 MoE + Router (384/top-6 + 128/top-3 + prefill M=20) ------

bool test_moe_mxfp4(cudaStream_t stream) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
  std::uniform_int_distribution<int> nibble_dist(0, 15);
  std::uniform_int_distribution<int> exp_dist(121, 127);

  auto run_moe_case = [&](const char* name, int m, int E, int top_k,
                          int inter_loc, bool use_vl) -> bool {
    const int H = kHidden;
    std::vector<bf16> h_x(m * H);
    for (auto& v : h_x) v = f2bf(dist(rng));
    std::vector<bf16> h_gate(E * H);
    for (auto& v : h_gate) v = f2bf(dist(rng) * 0.2f);
    std::vector<float> h_bias(E), h_bias_vl(E);
    for (int e = 0; e < E; ++e) {
      h_bias[e] = dist(rng) * 0.1f;
      h_bias_vl[e] = dist(rng) * 0.1f;
    }
    std::vector<uint8_t> h_is_img(m, 0);
    if (use_vl && m > 1) h_is_img[1] = 1;

    // Allocate E experts raw MXFP4
    std::vector<uint8_t> h_w1(static_cast<size_t>(E) * inter_loc * (H / 2));
    std::vector<uint8_t> h_w3(static_cast<size_t>(E) * inter_loc * (H / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E) * inter_loc * (H / 32));
    std::vector<uint8_t> h_s3(static_cast<size_t>(E) * inter_loc * (H / 32));
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (inter_loc / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (inter_loc / 32));

    auto fill_fp4 = [&](std::vector<uint8_t>& v) {
      for (auto& b : v)
        b = static_cast<uint8_t>(nibble_dist(rng) | (nibble_dist(rng) << 4));
    };
    fill_fp4(h_w1);
    fill_fp4(h_w3);
    fill_fp4(h_w2);
    for (auto& s : h_s1) s = static_cast<uint8_t>(exp_dist(rng));
    for (auto& s : h_s3) s = static_cast<uint8_t>(exp_dist(rng));
    for (auto& s : h_s2) s = static_cast<uint8_t>(exp_dist(rng));

    std::vector<bf16> h_shared(m * H);
    for (auto& v : h_shared) v = f2bf(dist(rng) * 0.5f);

    // CPU reference: router + active experts only!
    std::vector<int> ref_ids(m * top_k);
    std::vector<float> ref_wts(m * top_k);
    for (int t = 0; t < m; ++t) {
      std::vector<float> sc(E), biased(E);
      for (int e = 0; e < E; ++e) {
        double dot = 0.0;
        for (int k = 0; k < H; ++k)
          dot += bf2f(h_x[t * H + k]) * bf2f(h_gate[e * H + k]);
        const float z = static_cast<float>(dot);
        const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
        sc[e] = std::sqrt(std::max(sp, 0.0f));
        biased[e] = sc[e] + (h_is_img[t] ? h_bias_vl[e] : h_bias[e]);
      }
      std::vector<int> ord(E);
      for (int e = 0; e < E; ++e) ord[e] = e;
      std::partial_sort(ord.begin(), ord.begin() + top_k, ord.end(),
                        [&](int a, int b) {
                          if (biased[a] != biased[b]) return biased[a] > biased[b];
                          return a < b;
                        });
      float sum = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        ref_ids[t * top_k + k] = ord[k];
        ref_wts[t * top_k + k] = sc[ord[k]];
        sum += sc[ord[k]];
      }
      for (int k = 0; k < top_k; ++k)
        ref_wts[t * top_k + k] =
            (ref_wts[t * top_k + k] / (sum + 1e-20f)) * kRoutedScaling;
    }

    std::vector<float> ref_out(m * H, 0.0f);
    for (int t = 0; t < m; ++t) {
      for (int c = 0; c < H; ++c) ref_out[t * H + c] = bf2f(h_shared[t * H + c]);
      for (int slot = 0; slot < top_k; ++slot) {
        const int e = ref_ids[t * top_k + slot];
        const float wt = ref_wts[t * top_k + slot];
        std::vector<float> h_act(inter_loc);
        for (int r = 0; r < inter_loc; ++r) {
          double dg = 0.0, du = 0.0;
          const uint8_t* r1 =
              h_w1.data() + (static_cast<size_t>(e) * inter_loc + r) * (H / 2);
          const uint8_t* r3 =
              h_w3.data() + (static_cast<size_t>(e) * inter_loc + r) * (H / 2);
          const uint8_t* s1 =
              h_s1.data() + (static_cast<size_t>(e) * inter_loc + r) * (H / 32);
          const uint8_t* s3 =
              h_s3.data() + (static_cast<size_t>(e) * inter_loc + r) * (H / 32);
          for (int k = 0; k < H; ++k) {
            const float xv = bf2f(h_x[t * H + k]);
            const uint8_t n1 = (k & 1) ? (r1[k >> 1] >> 4) : (r1[k >> 1] & 0xF);
            const uint8_t n3 = (k & 1) ? (r3[k >> 1] >> 4) : (r3[k >> 1] & 0xF);
            dg += xv * fp4_e2m1_cpu(n1) * e8m0_cpu(s1[k >> 5]);
            du += xv * fp4_e2m1_cpu(n3) * e8m0_cpu(s3[k >> 5]);
          }
          float g = std::min(bf2f(f2bf(static_cast<float>(dg))), kSwigluLimit);
          float u = std::clamp(bf2f(f2bf(static_cast<float>(du))), -kSwigluLimit,
                               kSwigluLimit);
          h_act[r] = bf2f(f2bf((g / (1.0f + std::exp(-g))) * u));
        }
        for (int c = 0; c < H; ++c) {
          double d2 = 0.0;
          const uint8_t* r2 =
              h_w2.data() + (static_cast<size_t>(e) * H + c) * (inter_loc / 2);
          const uint8_t* s2 =
              h_s2.data() + (static_cast<size_t>(e) * H + c) * (inter_loc / 32);
          for (int k = 0; k < inter_loc; ++k) {
            const uint8_t n2 = (k & 1) ? (r2[k >> 1] >> 4) : (r2[k >> 1] & 0xF);
            d2 += h_act[k] * fp4_e2m1_cpu(n2) * e8m0_cpu(s2[k >> 5]);
          }
          ref_out[t * H + c] += wt * bf2f(f2bf(static_cast<float>(d2)));
        }
      }
    }

    // Upload, repack, run GPU MoE
    bf16 *d_x, *d_gate, *d_shared, *d_out;
    float *d_bias, *d_bias_vl;
    uint8_t *d_is_img, *d_w1, *d_s1, *d_w3, *d_s3, *d_w2, *d_s2;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(bf16)));
    CK(cudaMalloc(&d_gate, h_gate.size() * sizeof(bf16)));
    CK(cudaMalloc(&d_shared, h_shared.size() * sizeof(bf16)));
    CK(cudaMalloc(&d_out, m * H * sizeof(bf16)));
    CK(cudaMalloc(&d_bias, E * sizeof(float)));
    CK(cudaMalloc(&d_bias_vl, E * sizeof(float)));
    CK(cudaMalloc(&d_is_img, m));
    CK(cudaMalloc(&d_w1, h_w1.size()));
    CK(cudaMalloc(&d_s1, h_s1.size()));
    CK(cudaMalloc(&d_w3, h_w3.size()));
    CK(cudaMalloc(&d_s3, h_s3.size()));
    CK(cudaMalloc(&d_w2, h_w2.size()));
    CK(cudaMalloc(&d_s2, h_s2.size()));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias_vl, h_bias_vl.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_is_img, h_is_img.data(), m, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w3, h_w3.data(), h_w3.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s3, h_s3.data(), h_s3.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));

    Mxfp4MoeTcWeight mw{};
    mw.num_experts = E;
    mw.hidden = H;
    mw.inter_loc = inter_loc;
    CK(cudaMalloc(&mw.w13_tc, h_w1.size() * 2));
    CK(cudaMalloc(&mw.s13_tc, h_s1.size() * 2));
    CK(cudaMalloc(&mw.ws2_13, E * sizeof(float)));
    CK(cudaMalloc(&mw.w2_tc, h_w2.size()));
    CK(cudaMalloc(&mw.s2_tc, h_s2.size()));
    CK(cudaMalloc(&mw.ws2_2, E * sizeof(float)));
    repack_mxfp4_moe_all_tc(d_w1, d_s1, d_w3, d_s3, d_w2, d_s2, mw, stream);

    MoeWorkspace ws{};
    ws.max_m = std::max(m, 32);
    ws.max_union = 48;
    ws.inter_loc = inter_loc;
    const int rb13 = inter_loc / 64;
    const int rb2 = H / 256;
    CK(cudaMalloc(&ws.router_logits, ws.max_m * E * sizeof(float)));
    CK(cudaMalloc(&ws.topk_ids, ws.max_m * top_k * sizeof(int)));
    CK(cudaMalloc(&ws.topk_weights, ws.max_m * top_k * sizeof(float)));
    CK(cudaMalloc(&ws.part13,
                  static_cast<size_t>(ws.max_union) * rb13 * 4 * 8 * 128 *
                      sizeof(float)));
    CK(cudaMalloc(&ws.h_inter,
                  static_cast<size_t>(ws.max_union) * 8 * inter_loc * sizeof(bf16)));
    CK(cudaMalloc(&ws.y_exp,
                  static_cast<size_t>(ws.max_union) * 8 * H * sizeof(bf16)));
    CK(cudaMalloc(&ws.counters, (ws.max_union * rb13 + rb2) * sizeof(int)));
    CK(cudaMemset(ws.counters, 0, (ws.max_union * rb13 + rb2) * sizeof(int)));
    CK(cudaMalloc(&ws.expert_counts, E * sizeof(int)));
    CK(cudaMalloc(&ws.expert_offsets, (E + 1) * sizeof(int)));
    CK(cudaMalloc(&ws.token_map, ws.max_m * top_k * sizeof(int)));
    CK(cudaMalloc(&ws.weight_slot, ws.max_m * top_k * sizeof(int)));
    CK(cudaMalloc(&ws.prefill_x,
                  static_cast<size_t>(ws.max_m) * top_k * H * sizeof(bf16)));
    CK(cudaMalloc(&ws.prefill_h,
                  static_cast<size_t>(ws.max_m) * top_k * inter_loc * sizeof(bf16)));
    CK(cudaMalloc(&ws.prefill_y,
                  static_cast<size_t>(ws.max_m) * top_k * H * sizeof(bf16)));

    launch_dsv41_moe_route(d_x, d_gate, d_bias, use_vl ? d_bias_vl : nullptr,
                           use_vl ? d_is_img : nullptr, m, E, top_k,
                           kRoutedScaling, ws, stream);
    launch_dsv41_moe_routed(d_x, mw, d_shared, d_out, m, top_k, kSwigluLimit,
                            ws, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<int> got_ids(m * top_k);
    std::vector<bf16> got_out(m * H);
    CK(cudaMemcpy(got_ids.data(), ws.topk_ids, got_ids.size() * sizeof(int),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(bf16),
                  cudaMemcpyDeviceToHost));

    int id_mismatch = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i)
      if (got_ids[i] != ref_ids[i]) ++id_mismatch;
    const auto st = compare_bf16(ref_out, got_out);
    const bool ok = (id_mismatch == 0 && st.rel_l2 < 1e-2 && st.cosine > 0.9999);
    std::printf("[TEST MoE MXFP4]   %-22s M=%2d E=%3d K=%d id_diff=%d rel_l2=%.2e cos=%.6f %s\n",
                name, m, E, top_k, id_mismatch, st.rel_l2, st.cosine,
                ok ? "PASS" : "FAIL");

    CK(cudaFree(d_x)); CK(cudaFree(d_gate)); CK(cudaFree(d_shared)); CK(cudaFree(d_out));
    CK(cudaFree(d_bias)); CK(cudaFree(d_bias_vl)); CK(cudaFree(d_is_img));
    CK(cudaFree(d_w1)); CK(cudaFree(d_s1)); CK(cudaFree(d_w3)); CK(cudaFree(d_s3));
    CK(cudaFree(d_w2)); CK(cudaFree(d_s2));
    CK(cudaFree(mw.w13_tc)); CK(cudaFree(mw.s13_tc)); CK(cudaFree(mw.ws2_13));
    CK(cudaFree(mw.w2_tc)); CK(cudaFree(mw.s2_tc)); CK(cudaFree(mw.ws2_2));
    CK(cudaFree(ws.router_logits)); CK(cudaFree(ws.topk_ids)); CK(cudaFree(ws.topk_weights));
    CK(cudaFree(ws.part13)); CK(cudaFree(ws.h_inter)); CK(cudaFree(ws.y_exp));
    CK(cudaFree(ws.counters)); CK(cudaFree(ws.expert_counts)); CK(cudaFree(ws.expert_offsets));
    CK(cudaFree(ws.token_map)); CK(cudaFree(ws.weight_slot));
    CK(cudaFree(ws.prefill_x)); CK(cudaFree(ws.prefill_h)); CK(cudaFree(ws.prefill_y));
    return ok;
  };

  bool ok = true;
  ok &= run_moe_case("backbone M=6 + VL", 6, 64, 6, 576, true);
  ok &= run_moe_case("DSpark M=5 E=128 K=3", 5, 128, 3, 576, false);
  ok &= run_moe_case("prefill M=16 E=64 K=6", 16, 64, 6, 576, false);
  ok &= run_moe_case("prefill M=72 E=64 K=6", 72, 64, 6, 576, false);
  return ok;
}

// ---- Test 3: CSA2 MLA + Compressor + Indexer + Candidate Select -------------

bool test_mla_and_indexer(cudaStream_t stream) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  const int M = 6;
  const int H = 16;
  const int swa_k = 128;
  const int comp_k = 512;
  const int comp_len = 2500;
  const int max_seq = 8192;

  float* d_cs;
  CK(cudaMalloc(&d_cs, max_seq * 64 * sizeof(float)));
  launch_dsv41_build_rope_table(d_cs, max_seq, 64, 160000.0f, 65536, 16.0f,
                                32.0f, 1.0f, stream);
  CK(cudaStreamSynchronize(stream));
  std::vector<float> h_cs(max_seq * 64);
  CK(cudaMemcpy(h_cs.data(), d_cs, h_cs.size() * sizeof(float),
                cudaMemcpyDeviceToHost));

  // ---- 3a: QKV Norm + RoPE + SWA Insert + Sparse MLA + CombineInvRope ----
  std::vector<bf16> h_q(M * H * kHeadDim);
  for (auto& v : h_q) v = f2bf(dist(rng));
  std::vector<float> h_sink(H);
  for (auto& v : h_sink) v = dist(rng) * 0.5f;
  std::vector<int64_t> h_pos(M);
  for (int t = 0; t < M; ++t) h_pos[t] = 5000 + t;

  std::vector<SwaKvRecord> h_swa(swa_k);
  std::vector<float> h_swa_f32(swa_k * kHeadDim);
  for (int s = 0; s < swa_k; ++s) {
    for (int b = 0; b < 16; ++b) {
      h_swa[s].scale[b] = 125;  // 2^-2 = 0.25
      for (int i = 0; i < 32; ++i) {
        const uint8_t fb = f32_to_fp8_cpu(dist(rng) * 2.0f);
        h_swa[s].fp8[b * 32 + i] = fb;
        h_swa_f32[s * kHeadDim + b * 32 + i] = fp8_e4m3_cpu(fb) * 0.25f;
      }
    }
  }
  std::vector<CompKvRecord> h_comp(comp_k);
  std::vector<float> h_comp_f32(comp_k * kHeadDim);
  for (int s = 0; s < comp_k; ++s) {
    for (int b = 0; b < 32; ++b) {
      const uint8_t sb = f32_to_fp8_cpu(0.25f);
      h_comp[s].scale_e4m3[b] = sb;
      const float sv = fp8_e4m3_cpu(sb);
      for (int i = 0; i < 8; ++i) {
        const uint8_t lo = static_cast<uint8_t>(rng() & 15);
        const uint8_t hi = static_cast<uint8_t>(rng() & 15);
        h_comp[s].fp4[b * 8 + i] = lo | (hi << 4);
        h_comp_f32[s * kHeadDim + b * 16 + 2 * i] = fp4_e2m1_cpu(lo) * sv;
        h_comp_f32[s * kHeadDim + b * 16 + 2 * i + 1] = fp4_e2m1_cpu(hi) * sv;
      }
    }
  }
  std::vector<int> h_swa_idx(M * swa_k), h_comp_idx(M * comp_k);
  for (int t = 0; t < M; ++t) {
    for (int i = 0; i < swa_k; ++i) h_swa_idx[t * swa_k + i] = (i < 100 + t) ? i : -1;
    for (int i = 0; i < comp_k; ++i) h_comp_idx[t * comp_k + i] = (i < 480) ? i : -1;
  }

  // CPU exact reference for Sparse MLA + sink + inverse GPT-J RoPE
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> ref_o(M * H * kHeadDim, 0.0f);
  for (int t = 0; t < M; ++t) {
    for (int h = 0; h < H; ++h) {
      std::vector<float> scores(swa_k + comp_k, -1e30f);
      float mx = -1e30f;
      for (int i = 0; i < swa_k; ++i) {
        int slot = h_swa_idx[t * swa_k + i];
        if (slot < 0) continue;
        double dot = 0.0;
        for (int d = 0; d < kHeadDim; ++d)
          dot += bf2f(h_q[(t * H + h) * kHeadDim + d]) *
                 h_swa_f32[slot * kHeadDim + d];
        scores[i] = static_cast<float>(dot) * scale;
        mx = std::max(mx, scores[i]);
      }
      for (int i = 0; i < comp_k; ++i) {
        int slot = h_comp_idx[t * comp_k + i];
        if (slot < 0) continue;
        double dot = 0.0;
        for (int d = 0; d < kHeadDim; ++d)
          dot += bf2f(h_q[(t * H + h) * kHeadDim + d]) *
                 h_comp_f32[slot * kHeadDim + d];
        scores[swa_k + i] = static_cast<float>(dot) * scale;
        mx = std::max(mx, scores[swa_k + i]);
      }
      double den = std::exp(static_cast<double>(h_sink[h] - mx));
      std::vector<double> acc(kHeadDim, 0.0);
      for (int i = 0; i < swa_k; ++i) {
        int slot = h_swa_idx[t * swa_k + i];
        if (slot < 0) continue;
        double w = std::exp(static_cast<double>(scores[i] - mx));
        den += w;
        for (int d = 0; d < kHeadDim; ++d) acc[d] += w * h_swa_f32[slot * kHeadDim + d];
      }
      for (int i = 0; i < comp_k; ++i) {
        int slot = h_comp_idx[t * comp_k + i];
        if (slot < 0) continue;
        double w = std::exp(static_cast<double>(scores[swa_k + i] - mx));
        den += w;
        for (int d = 0; d < kHeadDim; ++d) acc[d] += w * h_comp_f32[slot * kHeadDim + d];
      }
      for (int d = 0; d < kHeadDim; ++d)
        ref_o[(t * H + h) * kHeadDim + d] = bf2f(f2bf(static_cast<float>(acc[d] / den)));
      // Inverse GPT-J RoPE on dims 448..511
      const float* cs = h_cs.data() + h_pos[t] * 64;
      for (int j = 0; j < 32; ++j) {
        float xe = ref_o[(t * H + h) * kHeadDim + kNopeDim + 2 * j];
        float xo = ref_o[(t * H + h) * kHeadDim + kNopeDim + 2 * j + 1];
        ref_o[(t * H + h) * kHeadDim + kNopeDim + 2 * j] = xe * cs[j] + xo * cs[32 + j];
        ref_o[(t * H + h) * kHeadDim + kNopeDim + 2 * j + 1] = xo * cs[j] - xe * cs[32 + j];
      }
    }
  }

  bf16 *d_q, *d_o;
  SwaKvRecord* d_swa;
  CompKvRecord* d_comp;
  int *d_swa_idx, *d_comp_idx;
  float* d_sink;
  int64_t* d_pos;
  CK(cudaMalloc(&d_q, h_q.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_o, h_q.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_swa, h_swa.size() * sizeof(SwaKvRecord)));
  CK(cudaMalloc(&d_comp, h_comp.size() * sizeof(CompKvRecord)));
  CK(cudaMalloc(&d_swa_idx, h_swa_idx.size() * sizeof(int)));
  CK(cudaMalloc(&d_comp_idx, h_comp_idx.size() * sizeof(int)));
  CK(cudaMalloc(&d_sink, H * sizeof(float)));
  CK(cudaMalloc(&d_pos, M * sizeof(int64_t)));
  CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_swa, h_swa.data(), h_swa.size() * sizeof(SwaKvRecord), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_comp, h_comp.data(), h_comp.size() * sizeof(CompKvRecord), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_swa_idx, h_swa_idx.data(), h_swa_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_comp_idx, h_comp_idx.data(), h_comp_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_sink, h_sink.data(), H * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int64_t), cudaMemcpyHostToDevice));

  MlaWorkspace mla_ws{};
  mla_ws.max_m = M;
  mla_ws.max_splits = 16;
  CK(cudaMalloc(&mla_ws.work_o, M * 16 * 16 * kHeadDim * sizeof(float)));
  CK(cudaMalloc(&mla_ws.work_ml, M * 16 * 16 * 2 * sizeof(float)));

  launch_dsv41_sparse_mla(d_q, d_swa, d_swa_idx, swa_k, d_comp, d_comp_idx,
                          comp_k, d_sink, scale, d_pos, d_cs, d_o, M, H, mla_ws,
                          stream, true, true);
  CK(cudaStreamSynchronize(stream));
  std::vector<bf16> got_o(h_q.size());
  CK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
  const auto mla_st = compare_bf16(ref_o, got_o);
  bool ok = (mla_st.rel_l2 < 6e-3 && mla_st.cosine > 0.99995);
  std::printf("[TEST CSA2 MLA]    SWA128+Comp512+InvRoPE M=%d rel_l2=%.2e cos=%.6f %s\n",
              M, mla_st.rel_l2, mla_st.cosine, ok ? "PASS" : "FAIL");

  // ---- 3b: Indexer FP8 m16n8k32 Logits + Candidate Select + Top-512 ----
  const int logits_stride = ((comp_len + 63) / 64) * 64;
  const int cand_words = ((comp_len + 255) / 256);
  std::vector<uint8_t> h_iq(M * kIndexHeads * kIndexHeadDim);
  std::vector<float> h_iqs(M * kIndexHeads), h_iw(M * kIndexHeads);
  for (auto& b : h_iq) b = f32_to_fp8_cpu(dist(rng) * 2.0f);
  for (auto& v : h_iqs) v = 0.05f;
  for (auto& v : h_iw) v = dist(rng);

  std::vector<uint8_t> h_ik(comp_len * kIndexHeadDim);
  std::vector<float> h_iks(comp_len);
  for (auto& b : h_ik) b = f32_to_fp8_cpu(dist(rng) * 2.0f);
  for (auto& v : h_iks) v = 0.05f;

  std::vector<int> h_clens(M);
  for (int t = 0; t < M; ++t) h_clens[t] = comp_len - (M - 1 - t);

  // Exact FP32 CPU reference logits
  std::vector<float> ref_logits(M * logits_stride, -INFINITY);
  for (int t = 0; t < M; ++t) {
    for (int p = 0; p < h_clens[t]; ++p) {
      double s = 0.0;
      for (int h = 0; h < kIndexHeads; ++h) {
        double dot = 0.0;
        for (int d = 0; d < kIndexHeadDim; ++d)
          dot += fp8_e4m3_cpu(h_iq[(t * kIndexHeads + h) * kIndexHeadDim + d]) *
                 fp8_e4m3_cpu(h_ik[p * kIndexHeadDim + d]);
        double v = std::max(dot * h_iks[p], 0.0);
        s += v * h_iqs[t * kIndexHeads + h] * h_iw[t * kIndexHeads + h];
      }
      ref_logits[t * logits_stride + p] = static_cast<float>(s);
    }
  }

  uint8_t *d_iq, *d_ik;
  float *d_iqs, *d_iw, *d_iks;
  int* d_clens;
  CK(cudaMalloc(&d_iq, h_iq.size()));
  CK(cudaMalloc(&d_iqs, h_iqs.size() * sizeof(float)));
  CK(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
  CK(cudaMalloc(&d_ik, h_ik.size()));
  CK(cudaMalloc(&d_iks, h_iks.size() * sizeof(float)));
  CK(cudaMalloc(&d_clens, M * sizeof(int)));
  CK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_iqs, h_iqs.data(), h_iqs.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_iks, h_iks.data(), h_iks.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_clens, h_clens.data(), M * sizeof(int), cudaMemcpyHostToDevice));

  IndexerKCache kc{d_ik, d_iks, comp_len};
  IndexerWorkspace iws{};
  iws.max_m = M;
  iws.logits_stride = logits_stride;
  iws.cand_bits_stride = cand_words;
  CK(cudaMalloc(&iws.logits, M * logits_stride * sizeof(float)));
  CK(cudaMalloc(&iws.cand_blocks, M * kCandTopkBlocks * sizeof(int)));
  CK(cudaMalloc(&iws.cand_bits, M * cand_words * sizeof(uint32_t)));
  CK(cudaMalloc(&iws.topk_indices, M * kIndexTopk * sizeof(int)));

  launch_dsv41_indexer_logits(d_iq, d_iqs, d_iw, kc, d_clens, comp_len, M,
                              false, iws, stream);
  launch_dsv41_indexer_select_candidates(d_clens, M, 64, iws, stream);
  launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, iws, stream);
  CK(cudaStreamSynchronize(stream));

  std::vector<float> got_logits(M * logits_stride);
  std::vector<int> got_topk(M * kIndexTopk);
  CK(cudaMemcpy(got_logits.data(), iws.logits, got_logits.size() * sizeof(float),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_topk.data(), iws.topk_indices, got_topk.size() * sizeof(int),
                cudaMemcpyDeviceToHost));

  // Compare finite entries of logits & verify top-512 set overlap & sortedness
  std::vector<float> ref_fin, got_fin;
  for (int t = 0; t < M; ++t) {
    for (int p = 0; p < h_clens[t]; ++p) {
      ref_fin.push_back(ref_logits[t * logits_stride + p]);
      got_fin.push_back(got_logits[t * logits_stride + p]);
    }
  }
  const auto idx_st = compare_f32(ref_fin, got_fin);
  bool sorted_ok = true;
  int topk_overlap = 0;
  {
    std::vector<int> ord(h_clens[0]);
    for (int i = 0; i < h_clens[0]; ++i) ord[i] = i;
    std::partial_sort(ord.begin(), ord.begin() + kIndexTopk, ord.end(),
                      [&](int a, int b) { return ref_logits[a] > ref_logits[b]; });
    std::sort(ord.begin(), ord.begin() + kIndexTopk);
    for (int i = 1; i < kIndexTopk; ++i)
      if (got_topk[i] <= got_topk[i - 1]) sorted_ok = false;
    for (int i = 0; i < kIndexTopk; ++i)
      if (std::binary_search(ord.begin(), ord.begin() + kIndexTopk, got_topk[i]))
        ++topk_overlap;
  }
  const bool idx_ok =
      (idx_st.rel_l2 < 1e-3 && sorted_ok && topk_overlap >= 508);
  std::printf("[TEST Indexer FP8] m16n8k32+Top512 M=%d L=%d rel_l2=%.2e overlap=%d/512 sorted=%d %s\n",
              M, comp_len, idx_st.rel_l2, topk_overlap, int(sorted_ok),
              idx_ok ? "PASS" : "FAIL");
  ok &= idx_ok;

  CK(cudaFree(d_cs)); CK(cudaFree(d_q)); CK(cudaFree(d_o));
  CK(cudaFree(d_swa)); CK(cudaFree(d_comp)); CK(cudaFree(d_swa_idx)); CK(cudaFree(d_comp_idx));
  CK(cudaFree(d_sink)); CK(cudaFree(d_pos)); CK(cudaFree(mla_ws.work_o)); CK(cudaFree(mla_ws.work_ml));
  CK(cudaFree(d_iq)); CK(cudaFree(d_iqs)); CK(cudaFree(d_iw));
  CK(cudaFree(d_ik)); CK(cudaFree(d_iks)); CK(cudaFree(d_clens));
  CK(cudaFree(iws.logits)); CK(cudaFree(iws.cand_blocks));
  CK(cudaFree(iws.cand_bits)); CK(cudaFree(iws.topk_indices));
  return ok;
}

// ---- Test 4: 4-Stream mHC + Engram Gate + Multi-Gen Lamport AR+mHC+RMSNorm --

bool test_mhc_engram_lamport(cudaStream_t stream) {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int M = 6;

  std::vector<bf16> h_res(M * 4 * kHidden), h_sub(M * kHidden), h_nw(kHidden);
  for (auto& v : h_res) v = f2bf(dist(rng));
  for (auto& v : h_sub) v = f2bf(dist(rng));
  for (auto& v : h_nw) v = f2bf(0.5f + 0.5f * dist(rng));

  std::vector<float> h_fn(24 * 4 * kHidden), h_scale(3), h_base(24);
  for (auto& v : h_fn) v = dist(rng) * 0.02f;
  for (auto& v : h_scale) v = 0.5f + 0.2f * dist(rng);
  for (auto& v : h_base) v = dist(rng) * 0.2f;

  // CPU exact mHC mixes + 20-iter Sinkhorn
  std::vector<float> ref_pre(M * 4), ref_post(M * 4), ref_comb(M * 16);
  for (int t = 0; t < M; ++t) {
    double sq = 0.0;
    for (int i = 0; i < 4 * kHidden; ++i) {
      double v = bf2f(h_res[t * 4 * kHidden + i]);
      sq += v * v;
    }
    double rs = 1.0 / std::sqrt(sq / (4 * kHidden) + kRmsNormEps);
    double mix[24];
    for (int r = 0; r < 24; ++r) {
      double dot = 0.0;
      for (int i = 0; i < 4 * kHidden; ++i)
        dot += bf2f(h_res[t * 4 * kHidden + i]) * h_fn[r * 4 * kHidden + i];
      mix[r] = dot * rs;
    }
    for (int j = 0; j < 4; ++j) {
      ref_pre[t * 4 + j] =
          static_cast<float>(1.0 / (1.0 + std::exp(-(mix[j] * h_scale[0] + h_base[j]))) + kHcEps);
      ref_post[t * 4 + j] =
          static_cast<float>(2.0 / (1.0 + std::exp(-(mix[4 + j] * h_scale[1] + h_base[4 + j]))));
    }
    double c[4][4];
    for (int r = 0; r < 4; ++r) {
      double rmax = -1e30;
      for (int k = 0; k < 4; ++k) {
        c[r][k] = mix[8 + 4 * r + k] * h_scale[2] + h_base[8 + 4 * r + k];
        rmax = std::max(rmax, c[r][k]);
      }
      double rsum = 0.0;
      for (int k = 0; k < 4; ++k) { c[r][k] = std::exp(c[r][k] - rmax); rsum += c[r][k]; }
      for (int k = 0; k < 4; ++k) c[r][k] = c[r][k] / rsum + kHcEps;
    }
    for (int k = 0; k < 4; ++k) {
      double cs = 0.0;
      for (int r = 0; r < 4; ++r) cs += c[r][k];
      for (int r = 0; r < 4; ++r) c[r][k] /= (cs + kHcEps);
    }
    for (int it = 1; it < kHcSinkhornIters; ++it) {
      for (int r = 0; r < 4; ++r) {
        double rs2 = 0.0;
        for (int k = 0; k < 4; ++k) rs2 += c[r][k];
        for (int k = 0; k < 4; ++k) c[r][k] /= (rs2 + kHcEps);
      }
      for (int k = 0; k < 4; ++k) {
        double cs2 = 0.0;
        for (int r = 0; r < 4; ++r) cs2 += c[r][k];
        for (int r = 0; r < 4; ++r) c[r][k] /= (cs2 + kHcEps);
      }
    }
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < 4; ++k) ref_comb[t * 16 + r * 4 + k] = static_cast<float>(c[r][k]);
  }

  // CPU exact mHC post + collapse + RMSNorm (TP=1)
  std::vector<float> ref_res_out(M * 4 * kHidden), ref_norm_out(M * kHidden);
  for (int t = 0; t < M; ++t) {
    std::vector<float> coll(kHidden, 0.0f);
    for (int d = 0; d < kHidden; ++d) {
      for (int dst = 0; dst < 4; ++dst) {
        float v = ref_post[t * 4 + dst] * bf2f(h_sub[t * kHidden + d]);
        for (int src = 0; src < 4; ++src)
          v += ref_comb[t * 16 + src * 4 + dst] *
               bf2f(h_res[(t * 4 + src) * kHidden + d]);
        v = bf2f(f2bf(v));
        ref_res_out[(t * 4 + dst) * kHidden + d] = v;
        coll[d] += ref_pre[t * 4 + dst] * v;
      }
      coll[d] = bf2f(f2bf(coll[d]));
    }
    double sq = 0.0;
    for (int d = 0; d < kHidden; ++d) sq += double(coll[d]) * coll[d];
    float inv = static_cast<float>(1.0 / std::sqrt(sq / kHidden + kRmsNormEps));
    for (int d = 0; d < kHidden; ++d)
      ref_norm_out[t * kHidden + d] = bf2f(f2bf(coll[d] * inv * bf2f(h_nw[d])));
  }

  bf16 *d_res, *d_sub, *d_nw, *d_res_out, *d_norm_out;
  float *d_fn, *d_scale, *d_base;
  CK(cudaMalloc(&d_res, h_res.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_sub, h_sub.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_nw, h_nw.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_res_out, h_res.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_norm_out, h_sub.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_fn, h_fn.size() * sizeof(float)));
  CK(cudaMalloc(&d_scale, 3 * sizeof(float)));
  CK(cudaMalloc(&d_base, 24 * sizeof(float)));
  CK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_scale, h_scale.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_base, h_base.data(), 24 * sizeof(float), cudaMemcpyHostToDevice));

  MhcWorkspace mws{};
  mws.max_m = M;
  mws.max_splits = 32;
  CK(cudaMalloc(&mws.mix_part, 32 * M * 24 * sizeof(float)));
  CK(cudaMalloc(&mws.sqr_part, 32 * M * sizeof(float)));
  CK(cudaMalloc(&mws.pre, M * 4 * sizeof(float)));
  CK(cudaMalloc(&mws.post, M * 4 * sizeof(float)));
  CK(cudaMalloc(&mws.comb, M * 16 * sizeof(float)));

  LamportRankMailbox mbox{};
  mbox.tp_world = 1;
  mbox.tp_rank = 0;
  mbox.capacity_m = 16;
  CK(cudaMalloc(&mbox.local, kLamportGens * 1 * 16 * kHidden * sizeof(uint16_t)));
  mbox.peers[0] = mbox.local;
  CK(cudaMalloc(&mbox.stage_state, 2 * sizeof(uint32_t)));
  launch_dsv41_lamport_init(mbox, stream);

  launch_dsv41_hc_mixes(d_res, d_fn, d_scale, d_base, M, kRmsNormEps, kHcEps,
                        kHcSinkhornIters, mws, stream);
  // Test 10 consecutive Lamport publish+collect rounds (cycles all 3 generations!)
  for (int rep = 0; rep < 10; ++rep) {
    launch_dsv41_lamport_publish(d_sub, M, mbox, stream);
    launch_dsv41_lamport_collect_mhc_rmsnorm(
        mbox, d_res, mws.post, mws.comb, mws.pre, d_nw, kRmsNormEps, d_res_out,
        d_norm_out, M, false, stream);
  }
  CK(cudaStreamSynchronize(stream));

  std::vector<float> got_comb(M * 16);
  std::vector<bf16> got_res(h_res.size()), got_norm(h_sub.size());
  CK(cudaMemcpy(got_comb.data(), mws.comb, M * 16 * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_res.data(), d_res_out, got_res.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_norm.data(), d_norm_out, got_norm.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

  const auto st_c = compare_f32(ref_comb, got_comb);
  const auto st_r = compare_bf16(ref_res_out, got_res);
  const auto st_n = compare_bf16(ref_norm_out, got_norm);
  bool ok = (st_c.max_abs < 1e-4 && st_r.rel_l2 < 1e-3 && st_n.rel_l2 < 2e-3);
  std::printf("[TEST mHC+Lamport]  Sinkhorn+10genAR M=%d comb_err=%.2e res_l2=%.2e norm_l2=%.2e %s\n",
              M, st_c.max_abs, st_r.rel_l2, st_n.rel_l2, ok ? "PASS" : "FAIL");

  // Engram Gate parity test
  std::vector<bf16> h_ekv(M * 5 * kHidden), h_qw(4 * kHidden), h_kw(4 * kHidden);
  for (auto& v : h_ekv) v = f2bf(dist(rng));
  for (auto& v : h_qw) v = f2bf(0.5f + dist(rng) * 0.2f);
  for (auto& v : h_kw) v = f2bf(0.5f + dist(rng) * 0.2f);
  std::vector<uint8_t> h_emask(M, 1);
  h_emask[2] = 0;  // image token -> gate = 0

  std::vector<float> ref_eng(M * 4 * kHidden);
  for (int t = 0; t < M; ++t) {
    for (int s = 0; s < 4; ++s) {
      double hsq = 0, ksq = 0, dot = 0;
      for (int d = 0; d < kHidden; ++d) {
        double hv = bf2f(h_res[(t * 4 + s) * kHidden + d]);
        double kv = bf2f(h_ekv[t * 5 * kHidden + s * kHidden + d]);
        double w = bf2f(h_qw[s * kHidden + d]) * bf2f(h_kw[s * kHidden + d]);
        hsq += hv * hv;
        ksq += kv * kv;
        dot += hv * w * kv;
      }
      double rstd = (1.0 / std::sqrt(hsq / kHidden + kRmsNormEps)) *
                    (1.0 / std::sqrt(ksq / kHidden + kRmsNormEps));
      double dn = dot * rstd / std::sqrt(double(kHidden));
      double ss = std::copysign(std::sqrt(std::max(std::abs(dn), 1e-6)), dn);
      double g = h_emask[t] ? (1.0 / (1.0 + std::exp(-ss))) : 0.0;
      for (int d = 0; d < kHidden; ++d) {
        double hv = bf2f(h_res[(t * 4 + s) * kHidden + d]);
        double vv = bf2f(h_ekv[t * 5 * kHidden + 4 * kHidden + d]);
        ref_eng[(t * 4 + s) * kHidden + d] = static_cast<float>(hv + g * vv);
      }
    }
  }
  bf16 *d_ekv, *d_qw, *d_kw;
  uint8_t* d_emask;
  CK(cudaMalloc(&d_ekv, h_ekv.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_qw, h_qw.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_kw, h_kw.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_emask, M));
  CK(cudaMemcpy(d_ekv, h_ekv.data(), h_ekv.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_emask, h_emask.data(), M, cudaMemcpyHostToDevice));

  launch_dsv41_engram_gate(d_res, d_ekv, d_qw, d_kw, d_emask, kRmsNormEps,
                           d_res_out, M, stream);
  CK(cudaStreamSynchronize(stream));
  CK(cudaMemcpy(got_res.data(), d_res_out, got_res.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
  const auto st_e = compare_bf16(ref_eng, got_res);
  const bool e_ok = (st_e.rel_l2 < 5e-3 && st_e.cosine > 0.99998);
  std::printf("[TEST Engram Gate]  4-stream+imgMask M=%d rel_l2=%.2e cos=%.6f %s\n",
              M, st_e.rel_l2, st_e.cosine, e_ok ? "PASS" : "FAIL");
  ok &= e_ok;

  CK(cudaFree(d_res)); CK(cudaFree(d_sub)); CK(cudaFree(d_nw));
  CK(cudaFree(d_res_out)); CK(cudaFree(d_norm_out));
  CK(cudaFree(d_fn)); CK(cudaFree(d_scale)); CK(cudaFree(d_base));
  CK(cudaFree(mws.mix_part)); CK(cudaFree(mws.sqr_part));
  CK(cudaFree(mws.pre)); CK(cudaFree(mws.post)); CK(cudaFree(mws.comb));
  CK(cudaFree(mbox.local)); CK(cudaFree(mbox.stage_state));
  CK(cudaFree(d_ekv)); CK(cudaFree(d_qw)); CK(cudaFree(d_kw)); CK(cudaFree(d_emask));
  return ok;
}

// ---- Test 5: DSpark k=5 Markov Head + Confidence + Greedy Verify ------------

bool test_dspark_markov(cudaStream_t stream) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const int V = 32320;  // TP4 vocab shard
  const int B = kDsparkBlockSize;  // 5
  const int R = kDsparkMarkovRank; // 256
  const int anchor = 42;

  std::vector<float> h_base(B * V);
  for (auto& v : h_base) v = dist(rng) * 3.0f;
  std::vector<bf16> h_emb(V * R), h_head(V * R);
  for (auto& v : h_emb) v = f2bf(dist(rng));
  for (auto& v : h_head) v = f2bf(dist(rng));

  // CPU exact 5-step greedy Markov chain
  std::vector<int> ref_toks(B + 1);
  ref_toks[0] = anchor;
  for (int i = 0; i < B; ++i) {
    const int prev = ref_toks[i];
    float best_v = -FLT_MAX;
    int best_id = 0;
    for (int v = 0; v < V; ++v) {
      double dot = 0.0;
      for (int r = 0; r < R; ++r)
        dot += bf2f(h_emb[prev * R + r]) * bf2f(h_head[v * R + r]);
      const float sc = h_base[i * V + v] + static_cast<float>(dot);
      if (sc > best_v) { best_v = sc; best_id = v; }
    }
    ref_toks[i + 1] = best_id;
  }

  float *d_base, *d_conf;
  bf16 *d_emb, *d_head, *d_x, *d_cw;
  int *d_anchor, *d_draft_out, *d_target_toks, *d_acc_out, *d_num_acc;
  CK(cudaMalloc(&d_base, h_base.size() * sizeof(float)));
  CK(cudaMalloc(&d_emb, h_emb.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_head, h_head.size() * sizeof(bf16)));
  CK(cudaMalloc(&d_anchor, sizeof(int)));
  CK(cudaMalloc(&d_draft_out, (B + 1) * sizeof(int)));
  CK(cudaMalloc(&d_target_toks, (B + 1) * sizeof(int)));
  CK(cudaMalloc(&d_acc_out, (B + 1) * sizeof(int)));
  CK(cudaMalloc(&d_num_acc, sizeof(int)));
  CK(cudaMalloc(&d_x, B * kHidden * sizeof(bf16)));
  CK(cudaMalloc(&d_cw, (kHidden + R) * sizeof(bf16)));
  CK(cudaMalloc(&d_conf, B * sizeof(float)));
  CK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_head, h_head.data(), h_head.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_anchor, &anchor, sizeof(int), cudaMemcpyHostToDevice));

  DsparkScratch sc{};
  CK(cudaMalloc(&sc.part_keys, 256 * sizeof(uint64_t)));
  CK(cudaMalloc(&sc.counter, 8 * sizeof(int)));
  CK(cudaMemset(sc.counter, 0, 8 * sizeof(int)));
  CK(cudaMalloc(&sc.markov_embeds, B * R * sizeof(bf16)));

  LamportRankMailbox mbox{};
  mbox.tp_world = 1;
  mbox.tp_rank = 0;

  launch_dsv41_dspark_markov_5step(d_base, d_emb, d_head, d_anchor, d_draft_out,
                                   nullptr, sc.markov_embeds, B, 0, V, 0.0f,
                                   12345ull, 0, mbox, sc, stream);

  // Test greedy verify: match first 3 draft tokens, mismatch at 4th
  std::vector<int> h_target = {ref_toks[1], ref_toks[2], ref_toks[3], 999,
                               ref_toks[5], 777};
  CK(cudaMemcpy(d_target_toks, h_target.data(), (B + 1) * sizeof(int),
                cudaMemcpyHostToDevice));
  launch_dsv41_spec_verify_greedy(d_draft_out, d_target_toks, B, d_acc_out,
                                  d_num_acc, stream);
  CK(cudaStreamSynchronize(stream));

  std::vector<int> got_toks(B + 1), got_acc(B + 1);
  int got_nacc = -1;
  CK(cudaMemcpy(got_toks.data(), d_draft_out, (B + 1) * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_acc.data(), d_acc_out, (B + 1) * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&got_nacc, d_num_acc, sizeof(int), cudaMemcpyDeviceToHost));

  bool ok = (got_toks == ref_toks && got_nacc == 3 && got_acc[3] == 999);
  std::printf("[TEST DSpark k=5]   Markov5Step+Verify V=%d match=%d n_acc=%d %s\n",
              V, int(got_toks == ref_toks), got_nacc, ok ? "PASS" : "FAIL");

  // Test 5b: Confidence head (f32 weight), TP sample logits, Stochastic verify,
  // capture_hc_mean, embed_expand_hc, and dspark_prep_inputs!
  {
    std::vector<bf16> hx(B * kHidden);
    std::vector<float> hcw_f32(kHidden + R);
    for (auto& v : hx) v = f2bf(dist(rng));
    for (auto& v : hcw_f32) v = dist(rng) * 0.1f;
    float* d_cw_f32 = nullptr;
    CK(cudaMalloc(&d_cw_f32, (kHidden + R) * sizeof(float)));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cw_f32, hcw_f32.data(), hcw_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_dsv41_dspark_confidence_f32(d_x, sc.markov_embeds, d_cw_f32, d_conf, B, stream);

    // TP sample logits (greedy temp=0) + min-p truncated Gumbel-max test
    int* d_samp = nullptr;
    CK(cudaMalloc(&d_samp, B * sizeof(int)));
    launch_dsv41_tp_sample_logits(d_base, d_samp, B, 0, V, 0.0f, 0.0f, 99ull, 0,
                                  mbox, sc, stream);
    {
      // Verify min_p=0.05 blocks all 4094 low-prob tail tokens at T=0.45 while
      // still stochastically sampling between two competing plausible tokens.
      const int Vmp = 4096;
      std::vector<float> h_mp(Vmp, 0.0f);
      h_mp[17] = 12.0f;
      h_mp[42] = 11.7f;  // p(42)/p(17) = exp(-0.3/0.45) = 0.513 >> min_p=0.05
      for (int i = 0; i < Vmp; ++i) {
        if (i != 17 && i != 42) h_mp[i] = 2.0f;  // gap=10 -> tail junk
      }
      float* d_mp = nullptr;
      int* d_mp_out = nullptr;
      CK(cudaMalloc(&d_mp, Vmp * sizeof(float)));
      CK(cudaMalloc(&d_mp_out, sizeof(int)));
      CK(cudaMemcpy(d_mp, h_mp.data(), Vmp * sizeof(float), cudaMemcpyHostToDevice));
      int c17 = 0, c42 = 0, cjunk = 0;
      for (int s = 0; s < 64; ++s) {
        launch_dsv41_tp_sample_logits(d_mp, d_mp_out, 1, 0, Vmp, 0.45f, 0.05f,
                                      static_cast<uint64_t>(s * 1337 + 7), s,
                                      mbox, sc, stream);
        int tok = -1;
        CK(cudaMemcpyAsync(&tok, d_mp_out, sizeof(int), cudaMemcpyDeviceToHost,
                           stream));
        CK(cudaStreamSynchronize(stream));
        if (tok == 17) ++c17;
        else if (tok == 42) ++c42;
        else ++cjunk;
      }
      CK(cudaFree(d_mp));
      CK(cudaFree(d_mp_out));
      if (cjunk != 0 || c17 == 0 || c42 == 0) {
        printf("[TEST DSpark Markov] min_p sampling FAILED: c17=%d c42=%d cjunk=%d\n",
               c17, c42, cjunk);
        return false;
      }
    }

    // Stochastic verify: identical target & draft logits -> MUST accept all k tokens!
    const int Vsmall = 256;
    std::vector<float> h_tl((B + 1) * Vsmall), h_dl(B * Vsmall);
    for (int i = 0; i < (B + 1) * Vsmall; ++i) h_tl[i] = dist(rng) * 2.0f;
    for (int i = 0; i < B * Vsmall; ++i) h_dl[i] = h_tl[i];
    std::vector<int> h_st_draft = {0, 1, 2, 3, 4, 5};
    float *d_tl, *d_dl;
    int *d_sd, *d_sa, *d_sn;
    CK(cudaMalloc(&d_tl, h_tl.size() * sizeof(float)));
    CK(cudaMalloc(&d_dl, h_dl.size() * sizeof(float)));
    CK(cudaMalloc(&d_sd, (B + 1) * sizeof(int)));
    CK(cudaMalloc(&d_sa, (B + 1) * sizeof(int)));
    CK(cudaMalloc(&d_sn, sizeof(int)));
    CK(cudaMemcpy(d_tl, h_tl.data(), h_tl.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dl, h_dl.data(), h_dl.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sd, h_st_draft.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice));
    launch_dsv41_spec_verify_stochastic(d_sd, d_tl, d_dl, B, Vsmall, 1.0f, 777ull, 0,
                                        d_sa, d_sn, stream);

    // capture_hc_mean + dspark_prep_inputs
    bf16 *d_h4, *d_mh;
    int *d_dids, *d_swa_i, *d_swak;
    int64_t* d_dpos;
    CK(cudaMalloc(&d_h4, 4 * kHidden * sizeof(bf16)));
    CK(cudaMalloc(&d_mh, 3 * kHidden * sizeof(bf16)));
    CK(cudaMalloc(&d_dids, B * sizeof(int)));
    CK(cudaMalloc(&d_dpos, B * sizeof(int64_t)));
    CK(cudaMalloc(&d_swa_i, B * 133 * sizeof(int)));
    CK(cudaMalloc(&d_swak, sizeof(int)));
    std::vector<bf16> hh4(4 * kHidden);
    for (int s = 0; s < 4; ++s)
      for (int c = 0; c < kHidden; ++c) hh4[s * kHidden + c] = f2bf(float(s + 1));
    CK(cudaMemcpy(d_h4, hh4.data(), hh4.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    launch_dsv41_capture_hc_mean(d_h4, d_mh, 1, 1, stream);
    launch_dsv41_dspark_prep_inputs(d_anchor, 10, B, kDsparkNoiseTokenId, d_dids,
                                    d_dpos, d_swa_i, d_swak, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<float> got_conf(B);
    std::vector<bf16> got_me(B * R), got_mh(3 * kHidden);
    std::vector<int> got_samp(B), got_dids(B);
    int got_sn = -1, got_swak = -1;
    CK(cudaMemcpy(got_conf.data(), d_conf, B * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_me.data(), sc.markov_embeds, B * R * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_samp.data(), d_samp, B * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got_sn, d_sn, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_mh.data(), d_mh, 3 * kHidden * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_dids.data(), d_dids, B * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got_swak, d_swak, sizeof(int), cudaMemcpyDeviceToHost));

    double max_ce = 0.0;
    for (int i = 0; i < B; ++i) {
      double dot = 0.0;
      for (int c = 0; c < kHidden; ++c) dot += bf2f(hx[i * kHidden + c]) * hcw_f32[c];
      for (int r = 0; r < R; ++r) dot += bf2f(got_me[i * R + r]) * hcw_f32[kHidden + r];
      max_ce = std::max(max_ce, std::abs(dot - got_conf[i]));
    }
    bool samp_ok = true;
    for (int i = 0; i < B; ++i) {
      int best = 0;
      for (int v = 1; v < V; ++v)
        if (h_base[i * V + v] > h_base[i * V + best]) best = v;
      if (got_samp[i] != best) samp_ok = false;
    }
    // Mean of {1,2,3,4} = 2.5 at slot 1
    bool mean_ok = (std::abs(bf2f(got_mh[kHidden]) - 2.5f) < 1e-2f);
    bool prep_ok = (got_dids[0] == anchor && got_dids[1] == kDsparkNoiseTokenId &&
                    got_swak == 11 + B);
    bool ex_ok = (max_ce < 1e-3 && samp_ok && got_sn == B && mean_ok && prep_ok);
    std::printf("[TEST DSpark Ext]   ConfF32+TPSamp+StochV+Prep conf_err=%.2e samp=%d stoch_acc=%d/%d prep=%d %s\n",
                max_ce, int(samp_ok), got_sn, B, int(mean_ok && prep_ok),
                ex_ok ? "PASS" : "FAIL");
    ok &= ex_ok;

    CK(cudaFree(d_cw_f32)); CK(cudaFree(d_samp));
    CK(cudaFree(d_tl)); CK(cudaFree(d_dl)); CK(cudaFree(d_sd)); CK(cudaFree(d_sa)); CK(cudaFree(d_sn));
    CK(cudaFree(d_h4)); CK(cudaFree(d_mh)); CK(cudaFree(d_dids));
    CK(cudaFree(d_dpos)); CK(cudaFree(d_swa_i)); CK(cudaFree(d_swak));
  }

  // Test 5c: Streaming Compressor (ratio=2 multi-step carry + ratio=1) +
  // CompKvRecord FP4 insert + Indexer K/Q quant + Masked Indexer Logits!
  {
    const int steps_m = 3;  // 2 steps of 3 tokens = 6 tokens -> 3 compressed latents
    std::vector<float> h_kvr(6 * kHeadDim), h_scr(6 * kHeadDim);
    std::vector<bf16> h_cnw(kHeadDim);
    for (auto& v : h_kvr) v = dist(rng);
    for (auto& v : h_scr) v = dist(rng) * 2.0f;
    for (auto& v : h_cnw) v = f2bf(0.5f + 0.5f * dist(rng));

    float *d_kvr, *d_scr, *d_kvs, *d_scs, *d_cs2;
    bf16 *d_cnw, *d_lat;
    CompKvRecord* d_comp2;
    CK(cudaMalloc(&d_kvr, 6 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_scr, 6 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_kvs, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_scs, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_cnw, kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_lat, 6 * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_comp2, 8 * sizeof(CompKvRecord)));
    CK(cudaMalloc(&d_cs2, 64 * 64 * sizeof(float)));
    CK(cudaMemcpy(d_kvr, h_kvr.data(), h_kvr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scr, h_scr.data(), h_scr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cnw, h_cnw.data(), h_cnw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    launch_dsv41_build_rope_table(d_cs2, 64, 64, 160000.0f, 65536, 16.0f, 32.0f, 1.0f, stream);

    int e0 = launch_dsv41_compressor_pool_norm(d_kvr, d_scr, d_kvs, d_scs, d_cnw,
                                               kRmsNormEps, d_lat, 0, steps_m, 2, stream);
    int e1 = launch_dsv41_compressor_pool_norm(
        d_kvr + steps_m * kHeadDim, d_scr + steps_m * kHeadDim, d_kvs, d_scs,
        d_cnw, kRmsNormEps, d_lat + e0 * kHeadDim, steps_m, steps_m, 2, stream);
    launch_dsv41_comp_kv_rope_insert(d_lat, d_comp2, 0, e0 + e1, 2, d_cs2, stream);

    // Indexer K insert + Indexer Q rope quant + masked logits check
    bf16 *d_ikr, *d_iknw, *d_iqb;
    uint8_t *d_iqf, *d_ikf;
    float *d_iqs, *d_iks, *d_iwt;
    int* d_cl;
    CK(cudaMalloc(&d_ikr, 3 * kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_iknw, kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_iqb, 2 * kIndexHeads * kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_iqf, 2 * kIndexHeads * kIndexHeadDim));
    CK(cudaMalloc(&d_ikf, 16 * kIndexHeadDim));
    CK(cudaMalloc(&d_iqs, 2 * kIndexHeads * sizeof(float)));
    CK(cudaMalloc(&d_iks, 16 * sizeof(float)));
    CK(cudaMalloc(&d_iwt, 2 * kIndexHeads * sizeof(float)));
    CK(cudaMalloc(&d_cl, 2 * sizeof(int)));
    int64_t* d_qp;
    CK(cudaMalloc(&d_qp, 2 * sizeof(int64_t)));
    std::vector<bf16> hikr(3 * kIndexHeadDim), hiknw(kIndexHeadDim), hiqb(2 * kIndexHeads * kIndexHeadDim);
    for (auto& v : hikr) v = f2bf(dist(rng));
    for (auto& v : hiknw) v = f2bf(1.0f);
    for (auto& v : hiqb) v = f2bf(dist(rng));
    std::vector<float> hiwt(2 * kIndexHeads, 1.0f);
    std::vector<int> hcl = {16, 16};
    std::vector<int64_t> hqp = {4, 5};
    CK(cudaMemcpy(d_ikr, hikr.data(), hikr.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iknw, hiknw.data(), hiknw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iqb, hiqb.data(), hiqb.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iwt, hiwt.data(), hiwt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl, hcl.data(), 2 * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qp, hqp.data(), 2 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ikf, 0x38, 16 * kIndexHeadDim));
    std::vector<float> hiks_init(16, 0.1f);
    CK(cudaMemcpy(d_iks, hiks_init.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));

    IndexerKCache ikc2{d_ikf, d_iks, 16};
    launch_dsv41_indexer_k_insert(d_ikr, d_iknw, kRmsNormEps, ikc2, 0, 3, 2, d_cs2, true, stream);
    launch_dsv41_indexer_q_rope_quant(d_iqb, d_iqf, d_iqs, d_qp, d_cs2, 2, true, stream);
    IndexerWorkspace iws2{};
    iws2.max_m = 2; iws2.logits_stride = 64; iws2.cand_bits_stride = 1;
    CK(cudaMalloc(&iws2.logits, 2 * 64 * sizeof(float)));
    CK(cudaMalloc(&iws2.cand_bits, 2 * sizeof(uint32_t)));
    // Only block 0 (positions 0..7) enabled in cand_bits (bit 0 = 1, bit 1 = 0 -> pos 8..15 must be -inf!)
    uint32_t h_cb[2] = {1u, 1u};
    CK(cudaMemcpy(iws2.cand_bits, h_cb, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    launch_dsv41_indexer_logits(d_iqf, d_iqs, d_iwt, ikc2, d_cl, 16, 2, true, iws2, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<bf16> got_lat(3 * kHeadDim);
    CK(cudaMemcpy(got_lat.data(), d_lat, got_lat.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    // Verify exact CPU ratio=2 softmax pooling + RMSNorm across carry boundary (pair 1 = token 2 from step 0 + token 3 from step 1!)
    std::vector<float> ref_lat(3 * kHeadDim);
    for (int p = 0; p < 3; ++p) {
      std::vector<float> pooled(kHeadDim);
      double sq = 0.0;
      for (int d = 0; d < kHeadDim; ++d) {
        float s0 = h_scr[(2 * p) * kHeadDim + d];
        float s1 = h_scr[(2 * p + 1) * kHeadDim + d];
        float mx = std::max(s0, s1);
        float e_0 = std::exp(s0 - mx), e_1 = std::exp(s1 - mx);
        float v = (e_0 * h_kvr[(2 * p) * kHeadDim + d] + e_1 * h_kvr[(2 * p + 1) * kHeadDim + d]) / (e_0 + e_1);
        pooled[d] = v;
        sq += double(v) * v;
      }
      float inv = static_cast<float>(1.0 / std::sqrt(sq / kHeadDim + kRmsNormEps));
      for (int d = 0; d < kHeadDim; ++d) ref_lat[p * kHeadDim + d] = pooled[d] * inv * bf2f(h_cnw[d]);
    }
    const auto comp_st = compare_bf16(ref_lat, got_lat);
    std::vector<float> got_ml(2 * 64);
    CK(cudaMemcpy(got_ml.data(), iws2.logits, got_ml.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool mask_ok = true;
    for (int t = 0; t < 2; ++t) {
      for (int p = 0; p < 8; ++p) if (!std::isfinite(got_ml[t * 64 + p])) mask_ok = false;
      for (int p = 8; p < 16; ++p) if (got_ml[t * 64 + p] != -INFINITY) mask_ok = false;
    }
    bool comp_ok = (e0 == 1 && e1 == 2 && comp_st.rel_l2 < 3e-3 && mask_ok);
    std::printf("[TEST Comp+IdxMask] Ratio2Carry+FP4Ins+CandMask emit=%d+%d rel_l2=%.2e mask=%d %s\n",
                e0, e1, comp_st.rel_l2, int(mask_ok), comp_ok ? "PASS" : "FAIL");
    ok &= comp_ok;

    CK(cudaFree(d_kvr)); CK(cudaFree(d_scr)); CK(cudaFree(d_kvs)); CK(cudaFree(d_scs));
    CK(cudaFree(d_cnw)); CK(cudaFree(d_lat)); CK(cudaFree(d_comp2)); CK(cudaFree(d_cs2));
    CK(cudaFree(d_ikr)); CK(cudaFree(d_iknw)); CK(cudaFree(d_iqb)); CK(cudaFree(d_iqf));
    CK(cudaFree(d_ikf)); CK(cudaFree(d_iqs)); CK(cudaFree(d_iks)); CK(cudaFree(d_iwt));
    CK(cudaFree(d_cl)); CK(cudaFree(d_qp)); CK(cudaFree(iws2.logits)); CK(cudaFree(iws2.cand_bits));
  }

  // Test 5d: DSpark SWA-128 Ring-Wrap (pos=200, swa_k=133 -> 3 splits!) + PDL
  // multi-step overwrite of ring slots [p%128] & scratch [128..132]!
  {
    const int H = 16;
    const int swa_k = 133;
    const int start_pos = 200;  // wrapped past 128!
    SwaKvRecord* d_swa3 = nullptr;
    bf16 *d_q3, *d_kv3, *d_o3, *d_kvnw3;
    float *d_cs3, *d_sink3;
    int *d_slots3, *d_idx3, *d_swak3, *d_dids3;
    int64_t* d_pos3;
    CK(cudaMalloc(&d_swa3, 133 * sizeof(SwaKvRecord)));
    CK(cudaMalloc(&d_q3, B * H * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_kv3, 133 * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_o3, B * H * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_kvnw3, kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_cs3, 512 * 64 * sizeof(float)));
    CK(cudaMalloc(&d_sink3, H * sizeof(float)));
    CK(cudaMalloc(&d_slots3, 133 * sizeof(int)));
    CK(cudaMalloc(&d_idx3, B * 133 * sizeof(int)));
    CK(cudaMalloc(&d_swak3, sizeof(int)));
    CK(cudaMalloc(&d_dids3, B * sizeof(int)));
    CK(cudaMalloc(&d_pos3, 133 * sizeof(int64_t)));

    launch_dsv41_build_rope_table(d_cs3, 512, 64, 10000.0f, 0, 1.0f, 32.0f, 1.0f, stream);
    std::vector<bf16> hkvnw(kHeadDim, f2bf(1.0f));
    std::vector<float> hsink(H, 0.25f);
    std::vector<bf16> hkv_init(133 * kHeadDim), hkv_over(6 * kHeadDim), hq3(B * H * kHeadDim);
    for (auto& v : hkv_init) v = f2bf(dist(rng));
    for (auto& v : hkv_over) v = f2bf(dist(rng) * 1.5f);
    for (auto& v : hq3) v = f2bf(dist(rng));
    CK(cudaMemcpy(d_kvnw3, hkvnw.data(), hkvnw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sink3, hsink.data(), hsink.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q3, hq3.data(), hq3.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    // Step 1: populate all 133 slots with initial data, run MLA to warm L1/TEX!
    std::vector<int> hslots_init(133);
    std::vector<int64_t> hpos_init(133);
    for (int i = 0; i < 133; ++i) { hslots_init[i] = i; hpos_init[i] = 73 + i; }
    CK(cudaMemcpy(d_kv3, hkv_init.data(), hkv_init.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slots3, hslots_init.data(), 133 * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos3, hpos_init.data(), 133 * sizeof(int64_t), cudaMemcpyHostToDevice));
    launch_dsv41_kv_norm_rope_insert(d_kv3, kHeadDim, d_kvnw3, kRmsNormEps,
                                     d_swa3, d_slots3, d_pos3, d_cs3, 133, stream);
    launch_dsv41_dspark_prep_inputs(d_anchor, start_pos, B, kDsparkNoiseTokenId,
                                    d_dids3, d_pos3, d_idx3, d_swak3, stream);
    MlaWorkspace mws3{};
    mws3.max_m = B; mws3.max_splits = 8;
    CK(cudaMalloc(&mws3.work_o, B * 8 * 16 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&mws3.work_ml, B * 8 * 16 * 2 * sizeof(float)));
    const float sc3 = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    launch_dsv41_sparse_mla(d_q3, d_swa3, d_idx3, swa_k, nullptr, nullptr, 0,
                            d_sink3, sc3, d_pos3, d_cs3, d_o3, B, H, mws3,
                            stream, true, true);

    // Step 2: overwrite wrapped ring slot (start_pos % 128 = 72) + scratch 128..132
    // and IMMEDIATELY run sparse_mla under PDL=true (catches stale L1/__ldg!).
    std::vector<int> hslots_ov = {start_pos % 128, 128, 129, 130, 131, 132};
    std::vector<int64_t> hpos_ov = {start_pos, start_pos + 1, start_pos + 2,
                                    start_pos + 3, start_pos + 4, start_pos + 5};
    CK(cudaMemcpy(d_kv3, hkv_over.data(), hkv_over.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slots3, hslots_ov.data(), 6 * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos3, hpos_ov.data(), 6 * sizeof(int64_t), cudaMemcpyHostToDevice));
    launch_dsv41_kv_norm_rope_insert(d_kv3, kHeadDim, d_kvnw3, kRmsNormEps,
                                     d_swa3, d_slots3, d_pos3, d_cs3, 6, stream);
    launch_dsv41_dspark_prep_inputs(d_anchor, start_pos, B, kDsparkNoiseTokenId,
                                    d_dids3, d_pos3, d_idx3, d_swak3, stream);
    launch_dsv41_sparse_mla(d_q3, d_swa3, d_idx3, swa_k, nullptr, nullptr, 0,
                            d_sink3, sc3, d_pos3, d_cs3, d_o3, B, H, mws3,
                            stream, true, true);
    CK(cudaStreamSynchronize(stream));

    // Read back updated SwaKvRecord[0..132] & cos_sin to compute exact FP32 ref!
    std::vector<SwaKvRecord> h_swa_got(133);
    std::vector<float> h_cs3(512 * 64);
    std::vector<bf16> got_o3(B * H * kHeadDim);
    CK(cudaMemcpy(h_swa_got.data(), d_swa3, 133 * sizeof(SwaKvRecord), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_cs3.data(), d_cs3, h_cs3.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_o3.data(), d_o3, got_o3.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

    // Dequant SWA FP8 records on CPU and compute exact non-causal 133-key attn + inv RoPE
    std::vector<std::vector<float>> kv_f(133, std::vector<float>(kHeadDim));
    for (int s = 0; s < 133; ++s) {
      for (int blk = 0; blk < 16; ++blk) {
        float sv = e8m0_cpu(h_swa_got[s].scale[blk]);
        for (int j = 0; j < 32; ++j)
          kv_f[s][blk * 32 + j] = fp8_e4m3_cpu(h_swa_got[s].fp8[blk * 32 + j]) * sv;
      }
    }
    std::vector<float> ref_o3(B * H * kHeadDim, 0.0f);
    for (int t = 0; t < B; ++t) {
      const int pos = start_pos + 1 + t;
      for (int h = 0; h < H; ++h) {
        std::vector<float> scv(133);
        float mx = -1e30f;
        for (int s = 0; s < 133; ++s) {
          double dot = 0.0;
          for (int d = 0; d < kHeadDim; ++d)
            dot += bf2f(hq3[(t * H + h) * kHeadDim + d]) * kv_f[s][d];
          scv[s] = static_cast<float>(dot) * sc3;
          mx = std::max(mx, scv[s]);
        }
        double den = std::exp(hsink[h] - mx);
        std::vector<double> w(133);
        for (int s = 0; s < 133; ++s) { w[s] = std::exp(scv[s] - mx); den += w[s]; }
        std::vector<float> out_h(kHeadDim, 0.0f);
        for (int d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int s = 0; s < 133; ++s) acc += (w[s] / den) * kv_f[s][d];
          out_h[d] = bf2f(f2bf(static_cast<float>(acc)));
        }
        for (int p = 0; p < 32; ++p) {
          float c = h_cs3[pos * 64 + p], sn = h_cs3[pos * 64 + 32 + p];
          float xe = out_h[kNopeDim + 2 * p], xo = out_h[kNopeDim + 2 * p + 1];
          out_h[kNopeDim + 2 * p] = xe * c + xo * sn;
          out_h[kNopeDim + 2 * p + 1] = xo * c - xe * sn;
        }
        for (int d = 0; d < kHeadDim; ++d) ref_o3[(t * H + h) * kHeadDim + d] = out_h[d];
      }
    }
    const auto st3 = compare_bf16(ref_o3, got_o3);
    bool wrap_ok = (st3.rel_l2 < 5e-3 && st3.cosine > 0.99998);
    std::printf("[TEST DSpark SWA133] RingWrap+PDL pos=%d K=133(3splits) rel_l2=%.2e cos=%.6f %s\n",
                start_pos, st3.rel_l2, st3.cosine, wrap_ok ? "PASS" : "FAIL");
    ok &= wrap_ok;

    CK(cudaFree(d_swa3)); CK(cudaFree(d_q3)); CK(cudaFree(d_kv3)); CK(cudaFree(d_o3));
    CK(cudaFree(d_kvnw3)); CK(cudaFree(d_cs3)); CK(cudaFree(d_sink3));
    CK(cudaFree(d_slots3)); CK(cudaFree(d_idx3)); CK(cudaFree(d_swak3));
    CK(cudaFree(d_dids3)); CK(cudaFree(d_pos3));
    CK(cudaFree(mws3.work_o)); CK(cudaFree(mws3.work_ml));
  }

  CK(cudaFree(d_base)); CK(cudaFree(d_emb)); CK(cudaFree(d_head));
  CK(cudaFree(d_anchor)); CK(cudaFree(d_draft_out)); CK(cudaFree(d_target_toks));
  CK(cudaFree(d_acc_out)); CK(cudaFree(d_num_acc)); CK(cudaFree(d_x));
  CK(cudaFree(d_cw)); CK(cudaFree(d_conf));
  CK(cudaFree(sc.part_keys)); CK(cudaFree(sc.counter)); CK(cudaFree(sc.markov_embeds));
  return ok;
}

// ---- Test 6: Graph-Capturable DevPos Compressor/Inserts + Persistent Indexer -

bool test_devpos_and_graph_indexer(cudaStream_t stream) {
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  bool ok = true;

  // 6a. Bit-exact equivalence between eager and _devpos compressor + comp_kv +
  //     indexer_k across m in {1, 6}, ratio in {1, 2}, even & odd start_pos,
  //     captured ONCE inside a CUDA Graph and replayed with changing *d_start_pos!
  {
    constexpr int kMaxCap = 128;
    float *d_kv_raw, *d_sc_raw, *d_cs;
    float *d_kv_st_e, *d_sc_st_e, *d_kv_st_g, *d_sc_st_g;
    bf16 *d_nw, *d_knw, *d_lat_e, *d_lat_g, *d_kraw_e, *d_kraw_g;
    CompKvRecord *d_comp_e, *d_comp_g;
    uint8_t *d_kfp8_e, *d_kfp8_g;
    float *d_ksc_e, *d_ksc_g;
    int* d_start_pos;
    int64_t* d_rope_offset;

    CK(cudaMalloc(&d_kv_raw, 8 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_sc_raw, 8 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_cs, 512 * 64 * sizeof(float)));
    CK(cudaMalloc(&d_kv_st_e, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_sc_st_e, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_kv_st_g, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_sc_st_g, 2 * kHeadDim * sizeof(float)));
    CK(cudaMalloc(&d_nw, kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_knw, kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_lat_e, 8 * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_lat_g, 8 * kHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_kraw_e, 8 * kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_kraw_g, 8 * kIndexHeadDim * sizeof(bf16)));
    CK(cudaMalloc(&d_comp_e, kMaxCap * sizeof(CompKvRecord)));
    CK(cudaMalloc(&d_comp_g, kMaxCap * sizeof(CompKvRecord)));
    CK(cudaMalloc(&d_kfp8_e, kMaxCap * kIndexHeadDim));
    CK(cudaMalloc(&d_kfp8_g, kMaxCap * kIndexHeadDim));
    CK(cudaMalloc(&d_ksc_e, kMaxCap * sizeof(float)));
    CK(cudaMalloc(&d_ksc_g, kMaxCap * sizeof(float)));
    CK(cudaMalloc(&d_start_pos, sizeof(int)));
    CK(cudaMalloc(&d_rope_offset, sizeof(int64_t)));

    launch_dsv41_build_rope_table(d_cs, 512, 64, 160000.0f, 65536, 16.0f, 32.0f,
                                  1.0f, stream);
    std::vector<bf16> h_nw(kHeadDim), h_knw(kIndexHeadDim);
    for (auto& v : h_nw) v = f2bf(0.5f + 0.5f * dist(rng));
    for (auto& v : h_knw) v = f2bf(0.5f + 0.5f * dist(rng));
    CK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_knw, h_knw.data(), h_knw.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    // Also include a tiny fixed BF16 linear wk [128, 512] to mimic engine.cu graph!
    std::vector<bf16> h_wk(kIndexHeadDim * kHeadDim);
    for (auto& v : h_wk) v = f2bf(0.1f * dist(rng));
    bf16* d_wk = nullptr;
    CK(cudaMalloc(&d_wk, h_wk.size() * sizeof(bf16)));
    CK(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    int total_mismatches = 0;
    for (int ratio : {2, 1}) {
      for (int m : {1, 6}) {
        // Reset identical initial carry state & caches
        CK(cudaMemset(d_kv_st_e, 0, 2 * kHeadDim * sizeof(float)));
        CK(cudaMemset(d_sc_st_e, 0, 2 * kHeadDim * sizeof(float)));
        CK(cudaMemset(d_kv_st_g, 0, 2 * kHeadDim * sizeof(float)));
        CK(cudaMemset(d_sc_st_g, 0, 2 * kHeadDim * sizeof(float)));
        CK(cudaMemset(d_comp_e, 0xA5, kMaxCap * sizeof(CompKvRecord)));
        CK(cudaMemset(d_comp_g, 0xA5, kMaxCap * sizeof(CompKvRecord)));
        CK(cudaMemset(d_kfp8_e, 0x5A, kMaxCap * kIndexHeadDim));
        CK(cudaMemset(d_kfp8_g, 0x5A, kMaxCap * kIndexHeadDim));
        CK(cudaMemset(d_ksc_e, 0, kMaxCap * sizeof(float)));
        CK(cudaMemset(d_ksc_g, 0, kMaxCap * sizeof(float)));
        CK(cudaMemset(d_lat_e, 0, 8 * kHeadDim * sizeof(bf16)));
        CK(cudaMemset(d_lat_g, 0, 8 * kHeadDim * sizeof(bf16)));

        IndexerKCache ikc_e{d_kfp8_e, d_ksc_e, kMaxCap};
        IndexerKCache ikc_g{d_kfp8_g, d_ksc_g, kMaxCap};
        const int max_emitted = (m + ratio - 1) / ratio;

        // Capture ONE graph for this (m, ratio) and replay across even & odd start_pos!
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_dsv41_compressor_pool_norm_devpos(
            d_kv_raw, d_sc_raw, d_kv_st_g, d_sc_st_g, d_nw, kRmsNormEps,
            d_lat_g, d_start_pos, m, ratio, stream);
        launch_dsv41_bf16_linear_bf16(d_lat_g, kHeadDim, d_wk, d_kraw_g,
                                      kIndexHeadDim, max_emitted, kIndexHeadDim,
                                      kHeadDim, stream);
        launch_dsv41_indexer_k_insert_devpos(d_kraw_g, d_knw, kRmsNormEps,
                                             ikc_g, d_start_pos, m, ratio, d_cs,
                                             true, stream, d_rope_offset);
        launch_dsv41_comp_kv_rope_insert_devpos(d_lat_g, d_comp_g, d_start_pos,
                                                m, ratio, d_cs, stream,
                                                d_rope_offset);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay across sequential steps covering even -> odd -> even -> odd!
        std::vector<int> start_positions =
            (m == 1) ? std::vector<int>{0, 1, 2, 3, 4, 5, 10, 11}
                     : std::vector<int>{0, 6, 11, 17, 22, 29};
        for (size_t si = 0; si < start_positions.size(); ++si) {
          const int sp = start_positions[si];
          const int64_t roff = (si % 2 == 0) ? 0 : 128;
          std::vector<float> h_kv(m * kHeadDim), h_sc(m * kHeadDim);
          for (auto& v : h_kv) v = dist(rng);
          for (auto& v : h_sc) v = dist(rng) * 2.0f;
          CK(cudaMemcpy(d_kv_raw, h_kv.data(), h_kv.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_sc_raw, h_sc.data(), h_sc.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_start_pos, &sp, sizeof(int), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_rope_offset, &roff, sizeof(int64_t),
                        cudaMemcpyHostToDevice));

          // Eager reference path
          const int n_emit = launch_dsv41_compressor_pool_norm(
              d_kv_raw, d_sc_raw, d_kv_st_e, d_sc_st_e, d_nw, kRmsNormEps,
              d_lat_e, sp, m, ratio, stream);
          if (n_emit > 0) {
            launch_dsv41_bf16_linear_bf16(d_lat_e, kHeadDim, d_wk, d_kraw_e,
                                          kIndexHeadDim, n_emit, kIndexHeadDim,
                                          kHeadDim, stream);
            launch_dsv41_indexer_k_insert(d_kraw_e, d_knw, kRmsNormEps, ikc_e,
                                          sp / ratio, n_emit, ratio, d_cs, true,
                                          stream, roff);
            launch_dsv41_comp_kv_rope_insert(d_lat_e, d_comp_e, sp / ratio,
                                             n_emit, ratio, d_cs, stream, roff);
          }

          // Replayed CUDA Graph devpos path
          CK(cudaGraphLaunch(exec, stream));
          CK(cudaStreamSynchronize(stream));

          // Bit-exact byte comparisons across ALL outputs & carry states!
          auto cmp_bytes = [&](const void* a_dev, const void* b_dev, size_t nbytes) {
            std::vector<uint8_t> ha(nbytes), hb(nbytes);
            CK(cudaMemcpy(ha.data(), a_dev, nbytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), b_dev, nbytes, cudaMemcpyDeviceToHost));
            int diff = 0;
            for (size_t i = 0; i < nbytes; ++i)
              if (ha[i] != hb[i]) ++diff;
            return diff;
          };
          total_mismatches += cmp_bytes(d_kv_st_e, d_kv_st_g, 2 * kHeadDim * sizeof(float));
          total_mismatches += cmp_bytes(d_sc_st_e, d_sc_st_g, 2 * kHeadDim * sizeof(float));
          if (n_emit > 0) {
            total_mismatches += cmp_bytes(d_lat_e, d_lat_g, n_emit * kHeadDim * sizeof(bf16));
          }
          total_mismatches += cmp_bytes(d_comp_e, d_comp_g, kMaxCap * sizeof(CompKvRecord));
          total_mismatches += cmp_bytes(d_kfp8_e, d_kfp8_g, kMaxCap * kIndexHeadDim);
          total_mismatches += cmp_bytes(d_ksc_e, d_ksc_g, kMaxCap * sizeof(float));
        }

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
      }
    }

    const bool devpos_ok = (total_mismatches == 0);
    std::printf("[TEST DevPos Graph] Comp+CompKV+IdxK m={1,6} r={1,2} even/odd byte_diff=%d %s\n",
                total_mismatches, devpos_ok ? "PASS" : "FAIL");
    ok &= devpos_ok;

    CK(cudaFree(d_kv_raw)); CK(cudaFree(d_sc_raw)); CK(cudaFree(d_cs));
    CK(cudaFree(d_kv_st_e)); CK(cudaFree(d_sc_st_e));
    CK(cudaFree(d_kv_st_g)); CK(cudaFree(d_sc_st_g));
    CK(cudaFree(d_nw)); CK(cudaFree(d_knw));
    CK(cudaFree(d_lat_e)); CK(cudaFree(d_lat_g));
    CK(cudaFree(d_kraw_e)); CK(cudaFree(d_kraw_g));
    CK(cudaFree(d_comp_e)); CK(cudaFree(d_comp_g));
    CK(cudaFree(d_kfp8_e)); CK(cudaFree(d_kfp8_g));
    CK(cudaFree(d_ksc_e)); CK(cudaFree(d_ksc_g));
    CK(cudaFree(d_start_pos)); CK(cudaFree(d_rope_offset)); CK(cudaFree(d_wk));
  }

  // 6b. Bit-exact equivalence between eager indexer_logits + select and
  //     CUDA-Graph-captured persistent indexer_logits_graph + select across
  //     comp_len = 0, mixed {0,1,1,2,2,3}, 1, 64, 512, 5500 (multi-wave > 78*64!)
  //     for BOTH unmasked (L20 + select_candidates) and masked (L24..36)!
  {
    const int M = 6;
    const int kMaxComp = 6144;  // > 5500, multiple of 256
    const int kLogStride = kMaxComp;
    const int kCandBitsStride = (kMaxComp + 255) / 256;

    std::vector<uint8_t> h_q(M * kIndexHeads * kIndexHeadDim), h_k(kMaxComp * kIndexHeadDim);
    std::vector<float> h_qs(M * kIndexHeads), h_w(M * kIndexHeads), h_ks(kMaxComp);
    for (auto& b : h_q) b = static_cast<uint8_t>(rng() & 0x7Eu);
    for (auto& b : h_k) b = static_cast<uint8_t>(rng() & 0x7Eu);
    for (auto& v : h_qs) v = 0.05f + 0.05f * std::abs(dist(rng));
    for (auto& v : h_w) v = 0.2f + 0.3f * std::abs(dist(rng));
    for (auto& v : h_ks) v = 0.05f + 0.05f * std::abs(dist(rng));

    uint8_t *d_q, *d_k;
    float *d_qs, *d_w, *d_ks;
    int* d_clens;
    CK(cudaMalloc(&d_q, h_q.size()));
    CK(cudaMalloc(&d_k, h_k.size()));
    CK(cudaMalloc(&d_qs, h_qs.size() * sizeof(float)));
    CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CK(cudaMalloc(&d_clens, M * sizeof(int)));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));

    IndexerKCache ikc{d_k, d_ks, kMaxComp};
    auto alloc_iws = [&]() {
      IndexerWorkspace w{};
      w.max_m = M;
      w.logits_stride = kLogStride;
      w.cand_bits_stride = kCandBitsStride;
      CK(cudaMalloc(&w.logits, static_cast<size_t>(M) * kLogStride * sizeof(float)));
      CK(cudaMalloc(&w.cand_blocks, static_cast<size_t>(M) * kCandTopkBlocks * sizeof(int)));
      CK(cudaMalloc(&w.cand_bits, static_cast<size_t>(M) * kCandBitsStride * sizeof(uint32_t)));
      CK(cudaMalloc(&w.topk_indices, static_cast<size_t>(M) * kIndexTopk * sizeof(int)));
      return w;
    };
    IndexerWorkspace ws_e = alloc_iws();
    IndexerWorkspace ws_g = alloc_iws();

    // Capture ONE CUDA Graph running:
    //   unmasked logits_graph -> select_candidates -> masked logits_graph -> topk512
    cudaGraph_t g_unmask{}, g_mask{};
    cudaGraphExec_t ex_unmask{}, ex_mask{};
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_dsv41_indexer_logits_graph(d_q, d_qs, d_w, ikc, d_clens, M, false, ws_g, stream);
    launch_dsv41_indexer_select_candidates(d_clens, M, kCandTopkBlocks, ws_g, stream);
    launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_g, stream);
    CK(cudaStreamEndCapture(stream, &g_unmask));
    CK(cudaGraphInstantiate(&ex_unmask, g_unmask, nullptr, nullptr, 0));

    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_dsv41_indexer_logits_graph(d_q, d_qs, d_w, ikc, d_clens, M, true, ws_g, stream);
    launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_g, stream);
    CK(cudaStreamEndCapture(stream, &g_mask));
    CK(cudaGraphInstantiate(&ex_mask, g_mask, nullptr, nullptr, 0));

    std::vector<std::vector<int>> cases = {
        {0, 0, 0, 0, 0, 0},
        {0, 1, 1, 2, 2, 3},
        {1, 1, 1, 1, 1, 1},
        {64, 64, 64, 64, 64, 64},
        {512, 512, 512, 512, 512, 512},
        {5495, 5496, 5497, 5498, 5499, 5500},
    };

    int logit_diffs = 0, cand_diffs = 0, bits_diffs = 0, topk_diffs = 0, mask_diffs = 0;
    for (const auto& cl : cases) {
      int max_cl = 0;
      for (int v : cl) max_cl = std::max(max_cl, v);
      CK(cudaMemcpy(d_clens, cl.data(), M * sizeof(int), cudaMemcpyHostToDevice));
      // Poison logits & outputs to ensure zero stale reads on comp_len == 0!
      CK(cudaMemset(ws_e.logits, 0x7F, static_cast<size_t>(M) * kLogStride * sizeof(float)));
      CK(cudaMemset(ws_g.logits, 0x7F, static_cast<size_t>(M) * kLogStride * sizeof(float)));
      CK(cudaMemset(ws_e.cand_bits, 0xFF, static_cast<size_t>(M) * kCandBitsStride * sizeof(uint32_t)));
      CK(cudaMemset(ws_g.cand_bits, 0xFF, static_cast<size_t>(M) * kCandBitsStride * sizeof(uint32_t)));
      CK(cudaMemset(ws_e.topk_indices, 0x33, static_cast<size_t>(M) * kIndexTopk * sizeof(int)));
      CK(cudaMemset(ws_g.topk_indices, 0x33, static_cast<size_t>(M) * kIndexTopk * sizeof(int)));

      // Eager unmasked
      if (max_cl > 0) {
        launch_dsv41_indexer_logits(d_q, d_qs, d_w, ikc, d_clens, max_cl, M, false, ws_e, stream);
      }
      launch_dsv41_indexer_select_candidates(d_clens, M, kCandTopkBlocks, ws_e, stream);
      launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_e, stream);

      // Graph unmasked
      CK(cudaGraphLaunch(ex_unmask, stream));
      CK(cudaStreamSynchronize(stream));

      std::vector<float> le(M * kLogStride), lg(M * kLogStride);
      std::vector<int> ce(M * kCandTopkBlocks), cg(M * kCandTopkBlocks);
      std::vector<uint32_t> be(M * kCandBitsStride), bg(M * kCandBitsStride);
      std::vector<int> te(M * kIndexTopk), tg(M * kIndexTopk);
      CK(cudaMemcpy(le.data(), ws_e.logits, le.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(lg.data(), ws_g.logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ce.data(), ws_e.cand_blocks, ce.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(cg.data(), ws_g.cand_blocks, cg.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(be.data(), ws_e.cand_bits, be.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(bg.data(), ws_g.cand_bits, bg.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(te.data(), ws_e.topk_indices, te.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(tg.data(), ws_g.topk_indices, tg.size() * sizeof(int), cudaMemcpyDeviceToHost));

      for (int t = 0; t < M; ++t) {
        for (int p = 0; p < cl[t]; ++p) {
          uint32_t a, b;
          std::memcpy(&a, &le[t * kLogStride + p], 4);
          std::memcpy(&b, &lg[t * kLogStride + p], 4);
          if (a != b) ++logit_diffs;
        }
        if (cl[t] == 0) {
          for (int i = 0; i < kIndexTopk; ++i)
            if (tg[t * kIndexTopk + i] != -1) ++topk_diffs;
          for (int i = 0; i < kCandTopkBlocks; ++i)
            if (cg[t * kCandTopkBlocks + i] != -1) ++cand_diffs;
          for (int i = 0; i < kCandBitsStride; ++i)
            if (bg[t * kCandBitsStride + i] != 0u) ++bits_diffs;
        }
      }
      for (size_t i = 0; i < ce.size(); ++i) if (ce[i] != cg[i]) ++cand_diffs;
      for (size_t i = 0; i < be.size(); ++i) if (be[i] != bg[i]) ++bits_diffs;
      for (size_t i = 0; i < te.size(); ++i) if (te[i] != tg[i]) ++topk_diffs;

      // Now test masked logits_graph + topk512 using the cand_bits produced above!
      if (max_cl > 0) {
        launch_dsv41_indexer_logits(d_q, d_qs, d_w, ikc, d_clens, max_cl, M, true, ws_e, stream);
      }
      launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_e, stream);
      CK(cudaGraphLaunch(ex_mask, stream));
      CK(cudaStreamSynchronize(stream));

      CK(cudaMemcpy(le.data(), ws_e.logits, le.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(lg.data(), ws_g.logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(te.data(), ws_e.topk_indices, te.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(tg.data(), ws_g.topk_indices, tg.size() * sizeof(int), cudaMemcpyDeviceToHost));
      for (int t = 0; t < M; ++t) {
        for (int p = 0; p < cl[t]; ++p) {
          uint32_t a, b;
          std::memcpy(&a, &le[t * kLogStride + p], 4);
          std::memcpy(&b, &lg[t * kLogStride + p], 4);
          if (a != b) ++mask_diffs;
        }
      }
      for (size_t i = 0; i < te.size(); ++i) if (te[i] != tg[i]) ++mask_diffs;
    }

    const bool idx_graph_ok =
        (logit_diffs == 0 && cand_diffs == 0 && bits_diffs == 0 &&
         topk_diffs == 0 && mask_diffs == 0);
    std::printf("[TEST Indexer Graph] Persistent78 L={0,mix,1,64,512,5500} diff(log/cand/bits/topk/mask)=%d/%d/%d/%d/%d %s\n",
                logit_diffs, cand_diffs, bits_diffs, topk_diffs, mask_diffs,
                idx_graph_ok ? "PASS" : "FAIL");
    ok &= idx_graph_ok;

    // Quick micro-latency comparison: eager vs persistent graph logits + select
    for (int L : {0, 64, 512, 4096, 5500}) {
      std::vector<int> cl(M, L);
      CK(cudaMemcpy(d_clens, cl.data(), M * sizeof(int), cudaMemcpyHostToDevice));
      float us_eager = (L > 0) ? bench_us([&]() {
        launch_dsv41_indexer_logits(d_q, d_qs, d_w, ikc, d_clens, L, M, false, ws_e, stream);
        launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_e, stream);
      }, stream) : bench_us([&]() {
        launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_e, stream);
      }, stream);
      float us_graph = bench_us([&]() {
        launch_dsv41_indexer_logits_graph(d_q, d_qs, d_w, ikc, d_clens, M, false, ws_g, stream);
        launch_dsv41_indexer_topk512(d_clens, M, kIndexTopk, ws_g, stream);
      }, stream);
      std::printf("  [Bench Indexer L=%4d] eager=%.2f us  persistent_graph=%.2f us\n",
                  L, us_eager, us_graph);
    }

    CK(cudaGraphExecDestroy(ex_unmask)); CK(cudaGraphDestroy(g_unmask));
    CK(cudaGraphExecDestroy(ex_mask)); CK(cudaGraphDestroy(g_mask));
    CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_qs)); CK(cudaFree(d_w));
    CK(cudaFree(d_ks)); CK(cudaFree(d_clens));
    CK(cudaFree(ws_e.logits)); CK(cudaFree(ws_e.cand_blocks));
    CK(cudaFree(ws_e.cand_bits)); CK(cudaFree(ws_e.topk_indices));
    CK(cudaFree(ws_g.logits)); CK(cudaFree(ws_g.cand_blocks));
    CK(cudaFree(ws_g.cand_bits)); CK(cudaFree(ws_g.topk_indices));
  }

  return ok;
}

// ---- Single-Layer & Full 40-Layer + DSpark H20 Latency Micro-Benchmark ------

void run_h20_microbench(cudaStream_t stream) {
  std::printf("\n=== H20 SM90 Single-Layer & 40-Layer Step Micro-Benchmark (TP=4 shapes, M=6 verify + M=5 draft) ===\n");
  const int M = 6;

  // Allocate workspaces
  DenseSplitKWorkspace dws{};
  dws.max_tiles = 512;
  dws.max_sk = 8;
  CK(cudaMalloc(&dws.part, static_cast<size_t>(512) * 8 * 8 * 64 * sizeof(float)));
  CK(cudaMalloc(&dws.counters, 512 * sizeof(int)));
  CK(cudaMemset(dws.counters, 0, 512 * sizeof(int)));

  bf16 *d_x, *d_y, *d_res, *d_res2, *d_nw, *d_qkv, *d_qr, *d_q, *d_o, *d_z;
  CK(cudaMalloc(&d_x, 8 * 15360 * sizeof(bf16)));
  CK(cudaMalloc(&d_y, 8 * 25600 * sizeof(bf16)));
  CK(cudaMalloc(&d_res, 8 * 4 * kHidden * sizeof(bf16)));
  CK(cudaMalloc(&d_res2, 8 * 4 * kHidden * sizeof(bf16)));
  CK(cudaMalloc(&d_nw, kHidden * sizeof(bf16)));
  CK(cudaMalloc(&d_qkv, 8 * 1792 * sizeof(bf16)));
  CK(cudaMalloc(&d_qr, 8 * 1280 * sizeof(bf16)));
  CK(cudaMalloc(&d_q, 8 * 16 * 512 * sizeof(bf16)));
  CK(cudaMalloc(&d_o, 8 * 16 * 512 * sizeof(bf16)));
  CK(cudaMalloc(&d_z, 8 * 2048 * sizeof(bf16)));
  CK(cudaMemset(d_x, 0, 8 * 15360 * sizeof(bf16)));
  CK(cudaMemset(d_res, 0, 8 * 4 * kHidden * sizeof(bf16)));
  CK(cudaMemset(d_nw, 0, kHidden * sizeof(bf16)));

  auto alloc_fp8 = [&](int n, int k) {
    Mxfp8TcWeight w{};
    w.n = n; w.k = k;
    CK(cudaMalloc(&w.w_tc, static_cast<size_t>(n) * k));
    CK(cudaMalloc(&w.scale_tc, static_cast<size_t>(n / 32) * (k / 32)));
    CK(cudaMemset(w.w_tc, 0, static_cast<size_t>(n) * k));
    CK(cudaMemset(w.scale_tc, 127, static_cast<size_t>(n / 32) * (k / 32)));
    return w;
  };
  auto w_wqakv = alloc_fp8(1792, 5120);
  auto w_wqb = alloc_fp8(8192, 1280);
  auto w_woa = alloc_fp8(2048, 4096);
  auto w_wob = alloc_fp8(5120, 2048);
  auto w_sh13 = alloc_fp8(1152, 5120);
  auto w_sh2 = alloc_fp8(5120, 576);
  auto w_main = alloc_fp8(5120, 15360);
  auto w_iwqb = alloc_fp8(4096, 1280);

  // Measure each dense projection (M=6)
  float us_wqakv = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_x, 5120, w_wqakv, d_qkv, 1792, M, dws, stream);
  }, stream);
  float us_wqb = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_qr, 1280, w_wqb, d_q, 8192, M, dws, stream);
  }, stream);
  float us_woa = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_o, 8192, w_woa, d_z, 2048, M, dws, stream, 1024, 4096);
  }, stream);
  float us_wob = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_z, 2048, w_wob, d_y, 5120, M, dws, stream);
  }, stream);
  float us_shared = bench_us([&]() {
    launch_dsv41_shared_mlp(d_x, w_sh13, w_sh2, d_y, d_o, M, 10.0f, dws, stream);
  }, stream);
  float us_main = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_x, 15360, w_main, d_y, 5120, 1, dws, stream);
  }, stream);

  // Measure MoE (E=384, top_k=6, D=22 distinct experts at M=6, TP4 inter=576)
  Mxfp4MoeTcWeight mw{};
  mw.num_experts = 384; mw.hidden = 5120; mw.inter_loc = 576;
  CK(cudaMalloc(&mw.w13_tc, static_cast<size_t>(384) * 576 * 5120));
  CK(cudaMalloc(&mw.s13_tc, static_cast<size_t>(384) * 1152 * 160));
  CK(cudaMalloc(&mw.w2_tc, static_cast<size_t>(384) * 5120 * 288));
  CK(cudaMalloc(&mw.s2_tc, static_cast<size_t>(384) * 5120 * 18));
  CK(cudaMemset(mw.w13_tc, 0, static_cast<size_t>(384) * 576 * 5120));
  CK(cudaMemset(mw.s13_tc, 127, static_cast<size_t>(384) * 1152 * 160));
  CK(cudaMemset(mw.w2_tc, 0, static_cast<size_t>(384) * 5120 * 288));
  CK(cudaMemset(mw.s2_tc, 127, static_cast<size_t>(384) * 5120 * 18));

  MoeWorkspace mws{};
  mws.max_m = 8; mws.max_union = 48; mws.inter_loc = 576;
  CK(cudaMalloc(&mws.router_logits, 8 * 384 * sizeof(float)));
  CK(cudaMalloc(&mws.topk_ids, 8 * 6 * sizeof(int)));
  CK(cudaMalloc(&mws.topk_weights, 8 * 6 * sizeof(float)));
  CK(cudaMalloc(&mws.part13, static_cast<size_t>(48) * 9 * 4 * 8 * 128 * sizeof(float)));
  CK(cudaMalloc(&mws.h_inter, static_cast<size_t>(48) * 8 * 576 * sizeof(bf16)));
  CK(cudaMalloc(&mws.y_exp, static_cast<size_t>(48) * 8 * 5120 * sizeof(bf16)));
  CK(cudaMalloc(&mws.counters, (48 * 9 + 20) * sizeof(int)));
  CK(cudaMemset(mws.counters, 0, (48 * 9 + 20) * sizeof(int)));
  // Populate realistic D=22 distinct experts across 36 slots (6 tokens x top-6)
  std::vector<int> h_ids(36);
  std::vector<float> h_wts(36, 0.25f);
  for (int i = 0; i < 36; ++i) h_ids[i] = (i % 22) * 17;  // spread across 384
  CK(cudaMemcpy(mws.topk_ids, h_ids.data(), 36 * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(mws.topk_weights, h_wts.data(), 36 * sizeof(float), cudaMemcpyHostToDevice));

  bf16* d_gate;
  float* d_bias;
  CK(cudaMalloc(&d_gate, 384 * 5120 * sizeof(bf16)));
  CK(cudaMalloc(&d_bias, 384 * sizeof(float)));
  CK(cudaMemset(d_gate, 0, 384 * 5120 * sizeof(bf16)));
  CK(cudaMemset(d_bias, 0, 384 * sizeof(float)));

  float us_route = bench_us([&]() {
    launch_dsv41_moe_route(d_x, d_gate, d_bias, nullptr, nullptr, M, 384, 6, 1.5f, mws, stream);
  }, stream);
  // Restore realistic D=22 routing for MoE bench
  CK(cudaMemcpy(mws.topk_ids, h_ids.data(), 36 * sizeof(int), cudaMemcpyHostToDevice));
  float us_moe_d22 = bench_us([&]() {
    launch_dsv41_moe_routed(d_x, mw, d_o, d_y, M, 6, 10.0f, mws, stream);
  }, stream);
  // DSpark draft MoE (M=5, top_k=3, D=11 distinct experts)
  std::vector<int> h_dids(15);
  for (int i = 0; i < 15; ++i) h_dids[i] = (i % 11) * 11;
  CK(cudaMemcpy(mws.topk_ids, h_dids.data(), 15 * sizeof(int), cudaMemcpyHostToDevice));
  Mxfp4MoeTcWeight mw_draft = mw;
  mw_draft.num_experts = 128;
  float us_moe_draft = bench_us([&]() {
    launch_dsv41_moe_routed(d_x, mw_draft, d_o, d_y, 5, 3, 10.0f, mws, stream);
  }, stream);

  // Measure MLA (SWA-128 + TopK-512, M=6) + QkvNorm + QRope
  SwaKvRecord* d_swa;
  CompKvRecord* d_comp;
  int *d_swa_idx, *d_comp_idx, *d_slots;
  float *d_sink, *d_cs;
  int64_t* d_pos;
  CK(cudaMalloc(&d_swa, 128 * sizeof(SwaKvRecord)));
  CK(cudaMalloc(&d_comp, 512 * sizeof(CompKvRecord)));
  CK(cudaMalloc(&d_swa_idx, M * 128 * sizeof(int)));
  CK(cudaMalloc(&d_comp_idx, M * 512 * sizeof(int)));
  CK(cudaMalloc(&d_slots, M * sizeof(int)));
  CK(cudaMalloc(&d_sink, 16 * sizeof(float)));
  CK(cudaMalloc(&d_cs, 4096 * 64 * sizeof(float)));
  CK(cudaMalloc(&d_pos, M * sizeof(int64_t)));
  CK(cudaMemset(d_swa, 0, 128 * sizeof(SwaKvRecord)));
  CK(cudaMemset(d_comp, 0, 512 * sizeof(CompKvRecord)));
  CK(cudaMemset(d_swa_idx, 0, M * 128 * sizeof(int)));
  CK(cudaMemset(d_comp_idx, 0, M * 512 * sizeof(int)));
  CK(cudaMemset(d_slots, 0, M * sizeof(int)));
  CK(cudaMemset(d_sink, 0, 16 * sizeof(float)));
  CK(cudaMemset(d_pos, 0, M * sizeof(int64_t)));
  launch_dsv41_build_rope_table(d_cs, 4096, 64, 160000.0f, 65536, 16.0f, 32.0f, 1.0f, stream);
  MlaWorkspace mla_ws{};
  mla_ws.max_m = 8; mla_ws.max_splits = 16;
  CK(cudaMalloc(&mla_ws.work_o, 8 * 16 * 16 * 512 * sizeof(float)));
  CK(cudaMalloc(&mla_ws.work_ml, 8 * 16 * 16 * 2 * sizeof(float)));

  float us_attn_chain = bench_us([&]() {
    launch_dsv41_qkv_norm_rope_insert(d_qkv, 1792, d_qr, 1280, d_nw, d_nw, 1e-20f,
                                      d_swa, d_slots, d_pos, d_cs, M, stream);
    launch_dsv41_q_rope(d_q, d_q, d_pos, d_cs, M, 16, stream);
  }, stream);
  float us_mla = bench_us([&]() {
    launch_dsv41_sparse_mla(d_q, d_swa, d_swa_idx, 128, d_comp, d_comp_idx, 512,
                            d_sink, 1.0f / std::sqrt(512.0f), d_pos, d_cs, d_o,
                            M, 16, mla_ws, stream);
  }, stream);

  // Measure Indexer at 8K context (4096 compressed positions)
  const int comp_len = 4096;
  uint8_t *d_iq, *d_ik;
  float *d_iqs, *d_iw, *d_iks;
  int* d_clens;
  CK(cudaMalloc(&d_iq, M * 32 * 128));
  CK(cudaMalloc(&d_iqs, M * 32 * sizeof(float)));
  CK(cudaMalloc(&d_iw, M * 32 * sizeof(float)));
  CK(cudaMalloc(&d_ik, comp_len * 128));
  CK(cudaMalloc(&d_iks, comp_len * sizeof(float)));
  CK(cudaMalloc(&d_clens, M * sizeof(int)));
  std::vector<int> h_cl(M, comp_len);
  CK(cudaMemcpy(d_clens, h_cl.data(), M * sizeof(int), cudaMemcpyHostToDevice));
  IndexerWorkspace iws{};
  iws.max_m = M; iws.logits_stride = comp_len; iws.cand_bits_stride = comp_len / 256;
  CK(cudaMalloc(&iws.logits, M * comp_len * sizeof(float)));
  CK(cudaMalloc(&iws.cand_blocks, M * 2048 * sizeof(int)));
  CK(cudaMalloc(&iws.cand_bits, M * iws.cand_bits_stride * sizeof(uint32_t)));
  CK(cudaMalloc(&iws.topk_indices, M * 512 * sizeof(int)));
  IndexerKCache ikc{d_ik, d_iks, comp_len};
  float us_indexer = bench_us([&]() {
    launch_dsv41_mxfp8_gemm(d_qr, 1280, w_iwqb, d_y, 4096, M, dws, stream);
    launch_dsv41_indexer_logits(d_iq, d_iqs, d_iw, ikc, d_clens, comp_len, M, false, iws, stream);
    launch_dsv41_indexer_topk512(d_clens, M, 512, iws, stream);
  }, stream);

  // Measure mHC + Lamport (TP=1 local path + 2x per layer estimate)
  MhcWorkspace hcws{};
  hcws.max_m = M; hcws.max_splits = 32;
  CK(cudaMalloc(&hcws.mix_part, 32 * M * 24 * sizeof(float)));
  CK(cudaMalloc(&hcws.sqr_part, 32 * M * sizeof(float)));
  CK(cudaMalloc(&hcws.pre, M * 4 * sizeof(float)));
  CK(cudaMalloc(&hcws.post, M * 4 * sizeof(float)));
  CK(cudaMalloc(&hcws.comb, M * 16 * sizeof(float)));
  float *d_hcfn, *d_hcs, *d_hcb;
  CK(cudaMalloc(&d_hcfn, 24 * 4 * 5120 * sizeof(float)));
  CK(cudaMalloc(&d_hcs, 3 * sizeof(float)));
  CK(cudaMalloc(&d_hcb, 24 * sizeof(float)));
  LamportRankMailbox mbox{};
  mbox.tp_world = 1; mbox.tp_rank = 0; mbox.capacity_m = 16;
  CK(cudaMalloc(&mbox.local, 3 * 16 * 5120 * sizeof(uint16_t)));
  mbox.peers[0] = mbox.local;
  CK(cudaMalloc(&mbox.stage_state, 2 * sizeof(uint32_t)));
  launch_dsv41_lamport_init(mbox, stream);
  float us_hc_mixes = bench_us([&]() {
    launch_dsv41_hc_mixes(d_res, d_hcfn, d_hcs, d_hcb, M, 1e-20f, 1e-6f, 20, hcws, stream);
  }, stream);
  float us_lamport_mhc = bench_us([&]() {
    launch_dsv41_lamport_publish(d_y, M, mbox, stream);
    launch_dsv41_lamport_collect_mhc_rmsnorm(mbox, d_res, hcws.post, hcws.comb,
                                             hcws.pre, d_nw, 1e-20f, d_res2, d_x,
                                             M, false, stream);
  }, stream);

  // Measure LM Head (TP4: [32320, 5120] BF16 -> FP32, M=6) + DSpark Markov 5-step
  bf16 *d_lm, *d_mk_emb, *d_mk_head;
  float* d_logits;
  int *d_anc, *d_dtoks;
  CK(cudaMalloc(&d_lm, static_cast<size_t>(32320) * 5120 * sizeof(bf16)));
  CK(cudaMalloc(&d_logits, 6 * 32320 * sizeof(float)));
  CK(cudaMalloc(&d_mk_emb, static_cast<size_t>(129280) * 256 * sizeof(bf16)));
  CK(cudaMalloc(&d_mk_head, static_cast<size_t>(32320) * 256 * sizeof(bf16)));
  CK(cudaMalloc(&d_anc, sizeof(int)));
  CK(cudaMalloc(&d_dtoks, 6 * sizeof(int)));
  CK(cudaMemset(d_anc, 0, sizeof(int)));
  DsparkScratch dsc{};
  CK(cudaMalloc(&dsc.part_keys, 256 * sizeof(uint64_t)));
  CK(cudaMalloc(&dsc.counter, 8 * sizeof(int)));
  CK(cudaMemset(dsc.counter, 0, 8 * sizeof(int)));
  float us_lm_head = bench_us([&]() {
    launch_dsv41_bf16_linear_f32(d_x, 5120, d_lm, d_logits, 32320, M, 32320, 5120, stream);
  }, stream);
  float us_markov5 = bench_us([&]() {
    launch_dsv41_dspark_markov_5step(d_logits, d_mk_emb, d_mk_head, d_anc, d_dtoks,
                                     nullptr, nullptr, 5, 0, 32320, 0.0f, 1ull, 0,
                                     mbox, dsc, stream);
  }, stream);

  const float us_attn_total = us_wqakv + us_wqb + us_attn_chain + us_mla + us_woa + us_wob;
  const float us_moe_total = us_route + us_moe_d22 + us_shared;
  // Indexer runs on 8/40 = 0.2x layers; 2x Lamport+mHC per layer (+~3us NVLink RTT est)
  const float us_layer_avg =
      us_attn_total + us_moe_total + 0.2f * us_indexer + 2.0f * (us_lamport_mhc + 3.0f);
  const float ms_40layers = (40.0f * us_layer_avg) / 1000.0f;
  const float us_draft_layer =
      us_attn_total + us_route + us_moe_draft + us_shared + 2.0f * (us_lamport_mhc + 3.0f);
  const float ms_draft_total = (us_main + 3.0f * us_draft_layer + us_lm_head + us_markov5) / 1000.0f;
  const float ms_step = ms_40layers + (us_lm_head / 1000.0f) + ms_draft_total;

  // ---- CUDA-Graph Captured Full Single-Layer + PDL + Side-Stream mHC Bench ---
  // Captures an exact 1-layer decode/verify graph (with fused Lamport publish on
  // wo_b and moe_w2, overlapped side-stream mHC mixes, and shared MLP overlapped
  // with MoE on side stream!) + DSpark 1-layer + LM head + Markov 5-step!
  cudaStream_t side_stream;
  CK(cudaStreamCreate(&side_stream));
  cudaEvent_t ev_mhc_start, ev_mhc_done, ev_sh_done;
  CK(cudaEventCreateWithFlags(&ev_mhc_start, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_mhc_done, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sh_done, cudaEventDisableTiming));

  auto bench_graph_us = [&](auto&& record_fn, int warmup = 15, int iters = 60) {
    record_fn();
    CK(cudaStreamSynchronize(stream));
    cudaGraph_t g{};
    cudaGraphExec_t ge{};
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    record_fn();
    CK(cudaStreamEndCapture(stream, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < warmup; ++i) CK(cudaGraphLaunch(ge, stream));
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ge, stream));
    CK(cudaEventRecord(t1, stream));
    CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    return (ms * 1000.0f) / static_cast<float>(iters);
  };

  // Restore D=22 routing for backbone layer graph
  CK(cudaMemcpy(mws.topk_ids, h_ids.data(), 36 * sizeof(int), cudaMemcpyHostToDevice));
  auto record_backbone_layer = [&](bool with_indexer) {
    // Side stream: compute attn mHC mixes overlapped with attention
    CK(cudaEventRecord(ev_mhc_start, stream));
    CK(cudaStreamWaitEvent(side_stream, ev_mhc_start, 0));
    launch_dsv41_hc_mixes(d_res, d_hcfn, d_hcs, d_hcb, M, 1e-20f, 1e-6f, 20, hcws, side_stream);
    CK(cudaEventRecord(ev_mhc_done, side_stream));

    launch_dsv41_mxfp8_gemm(d_x, 5120, w_wqakv, d_qkv, 1792, M, dws, stream);
    launch_dsv41_qkv_norm_rope_insert(d_qkv, 1792, d_qr, 1280, d_nw, d_nw, 1e-20f,
                                      d_swa, d_slots, d_pos, d_cs, M, stream);
    if (with_indexer) {
      launch_dsv41_mxfp8_gemm(d_qr, 1280, w_iwqb, d_y, 4096, M, dws, stream);
      launch_dsv41_indexer_logits(d_iq, d_iqs, d_iw, ikc, d_clens, comp_len, M, false, iws, stream);
      launch_dsv41_indexer_topk512(d_clens, M, 512, iws, stream);
    }
    launch_dsv41_mxfp8_gemm(d_qr, 1280, w_wqb, d_q, 8192, M, dws, stream);
    launch_dsv41_q_rope(d_q, d_q, d_pos, d_cs, M, 16, stream);
    launch_dsv41_sparse_mla(d_q, d_swa, d_swa_idx, 128, d_comp, d_comp_idx, 512,
                            d_sink, 1.0f / std::sqrt(512.0f), d_pos, d_cs, d_o,
                            M, 16, mla_ws, stream);
    launch_dsv41_mxfp8_gemm(d_o, 8192, w_woa, d_z, 2048, M, dws, stream, 1024, 4096);
    // Fused Lamport publish inside wo_b!
    launch_dsv41_mxfp8_gemm(d_z, 2048, w_wob, d_y, 5120, M, dws, stream, 0, 0, &mbox);
    CK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
    launch_dsv41_lamport_collect_mhc_rmsnorm(mbox, d_res, hcws.post, hcws.comb,
                                             hcws.pre, d_nw, 1e-20f, d_res2, d_x,
                                             M, false, stream);

    // Side stream: ffn mHC mixes overlapped with MoE
    CK(cudaEventRecord(ev_mhc_start, stream));
    CK(cudaStreamWaitEvent(side_stream, ev_mhc_start, 0));
    launch_dsv41_hc_mixes(d_res2, d_hcfn, d_hcs, d_hcb, M, 1e-20f, 1e-6f, 20, hcws, side_stream);
    CK(cudaEventRecord(ev_mhc_done, side_stream));

    launch_dsv41_bf16_linear_f32(d_x, 5120, d_gate, mws.router_logits, 384, M, 384, 5120, stream);
    // (Skip overwriting synthetic D=22 topk_ids in graph bench; include exact topk kernel cost separately)
    launch_dsv41_shared_mlp(d_x, w_sh13, w_sh2, d_y, d_o, M, 10.0f, dws, stream);
    // Fused Lamport publish inside moe_w2!
    launch_dsv41_moe_routed(d_x, mw, d_o, d_y, M, 6, 10.0f, mws, stream, &mbox);
    CK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
    launch_dsv41_lamport_collect_mhc_rmsnorm(mbox, d_res2, hcws.post, hcws.comb,
                                             hcws.pre, d_nw, 1e-20f, d_res, d_x,
                                             M, false, stream);
  };

  const float us_graph_layer_no_idx = bench_graph_us([&]() { record_backbone_layer(false); });
  const float us_graph_layer_w_idx  = bench_graph_us([&]() { record_backbone_layer(true); });
  const float us_graph_lm_head = bench_graph_us([&]() {
    launch_dsv41_bf16_linear_f32(d_x, 5120, d_lm, d_logits, 32320, M, 32320, 5120, stream);
  });
  const float us_graph_dspark_tail = bench_graph_us([&]() {
    launch_dsv41_mxfp8_gemm(d_x, 15360, w_main, d_y, 5120, 1, dws, stream);
    launch_dsv41_bf16_linear_f32(d_x, 5120, d_lm, d_logits, 32320, 5, 32320, 5120, stream);
    launch_dsv41_dspark_markov_5step(d_logits, d_mk_emb, d_mk_head, d_anc, d_dtoks,
                                     nullptr, nullptr, 5, 0, 32320, 0.0f, 1ull, 0,
                                     mbox, dsc, stream);
  });
  // Draft 1-layer graph (D=11/128, M=5)
  CK(cudaMemcpy(mws.topk_ids, h_dids.data(), 15 * sizeof(int), cudaMemcpyHostToDevice));
  const float us_graph_draft_layer = bench_graph_us([&]() {
    launch_dsv41_mxfp8_gemm(d_x, 5120, w_wqakv, d_qkv, 1792, 5, dws, stream);
    launch_dsv41_qkv_norm_rope_insert(d_qkv, 1792, d_qr, 1280, d_nw, d_nw, 1e-20f,
                                      d_swa, d_slots, d_pos, d_cs, 5, stream);
    launch_dsv41_mxfp8_gemm(d_qr, 1280, w_wqb, d_q, 8192, 5, dws, stream);
    launch_dsv41_q_rope(d_q, d_q, d_pos, d_cs, 5, 16, stream);
    launch_dsv41_sparse_mla(d_q, d_swa, d_swa_idx, 128, nullptr, nullptr, 0,
                            d_sink, 1.0f / std::sqrt(512.0f), d_pos, d_cs, d_o,
                            5, 16, mla_ws, stream);
    launch_dsv41_mxfp8_gemm(d_o, 8192, w_woa, d_z, 2048, 5, dws, stream, 1024, 4096);
    launch_dsv41_mxfp8_gemm(d_z, 2048, w_wob, d_y, 5120, 5, dws, stream, 0, 0, &mbox);
    launch_dsv41_lamport_collect_mhc_rmsnorm(mbox, d_res, hcws.post, hcws.comb,
                                             hcws.pre, d_nw, 1e-20f, d_res2, d_x,
                                             5, false, stream);
    launch_dsv41_bf16_linear_f32(d_x, 5120, d_gate, mws.router_logits, 128, 5, 128, 5120, stream);
    launch_dsv41_shared_mlp(d_x, w_sh13, w_sh2, d_y, d_o, 5, 10.0f, dws, stream);
    launch_dsv41_moe_routed(d_x, mw_draft, d_o, d_y, 5, 3, 10.0f, mws, stream, &mbox);
    launch_dsv41_lamport_collect_mhc_rmsnorm(mbox, d_res2, hcws.post, hcws.comb,
                                             hcws.pre, d_nw, 1e-20f, d_res, d_x,
                                             5, false, stream);
  });
  CK(cudaEventDestroy(ev_mhc_start));
  CK(cudaEventDestroy(ev_mhc_done));
  CK(cudaEventDestroy(ev_sh_done));
  CK(cudaStreamDestroy(side_stream));

  // Add +5 us/layer for topk router kernel + +6 us/layer (2x 3us) NVSwitch RTT estimate
  const float us_graph_layer_avg =
      (32.0f * us_graph_layer_no_idx + 8.0f * us_graph_layer_w_idx) / 40.0f + 5.0f + 6.0f;
  const float ms_graph_40l = (40.0f * us_graph_layer_avg) / 1000.0f;
  const float ms_graph_draft =
      (3.0f * (us_graph_draft_layer + 5.0f + 6.0f) + us_graph_dspark_tail) / 1000.0f;
  const float ms_graph_step = ms_graph_40l + (us_graph_lm_head / 1000.0f) + ms_graph_draft;

  std::printf("  wq_a|wkv (1792x5120, M=6):       %6.1f us\n", us_wqakv);
  std::printf("  wq_b     (8192x1280, M=6):       %6.1f us\n", us_wqb);
  std::printf("  QkvNorm+QRope (M=6):             %6.1f us\n", us_attn_chain);
  std::printf("  CSA2 Sparse MLA (128+512, M=6):  %6.1f us\n", us_mla);
  std::printf("  wo_a grouped (2048x4096, M=6):   %6.1f us\n", us_woa);
  std::printf("  wo_b     (5120x2048, M=6):       %6.1f us\n", us_wob);
  std::printf("  Indexer  (4K comp ctx, M=6):     %6.1f us  (8/40 layers -> %.1f us/layer avg)\n",
              us_indexer, 0.2f * us_indexer);
  std::printf("  MoE Router (384x5120, M=6):      %6.1f us\n", us_route);
  std::printf("  MoE MXFP4 (D=22/384, TP4, M=6):  %6.1f us\n", us_moe_d22);
  std::printf("  Shared MLP (MXFP8, TP4, M=6):    %6.1f us\n", us_shared);
  std::printf("  mHC mixes (side stream, M=6):    %6.1f us  (overlapped)\n", us_hc_mixes);
  std::printf("  Lamport+mHC+RMSNorm (local M=6): %6.1f us  (x2/layer)\n", us_lamport_mhc);
  std::printf("  LM Head TP4 (32320x5120, M=6):   %6.1f us\n", us_lm_head);
  std::printf("  DSpark main_proj (5120x15360):   %6.1f us\n", us_main);
  std::printf("  DSpark MoE (D=11/128, TP4, M=5): %6.1f us\n", us_moe_draft);
  std::printf("  DSpark Markov 5-step (32320):    %6.1f us\n", us_markov5);
  std::printf("  ----------------------------------------------------------\n");
  std::printf("  Eager sum avg layer (M=6):       %6.1f us  (40L=%.2f ms, step=%.2f ms -> %.0f tok/s @ AL=4.2)\n",
              us_layer_avg, ms_40layers, ms_step, 4.2f / (ms_step * 1e-3f));
  std::printf("  CUDA-Graph 1-layer (no idx):     %6.1f us\n", us_graph_layer_no_idx);
  std::printf("  CUDA-Graph 1-layer (w/ idx 4K):  %6.1f us\n", us_graph_layer_w_idx);
  std::printf("  CUDA-Graph 1-layer avg (+RTT):   %6.1f us  (40L=%.2f ms)\n",
              us_graph_layer_avg, ms_graph_40l);
  std::printf("  CUDA-Graph DSpark 1L / tail:     %6.1f us / %.1f us  (3L+tail=%.2f ms)\n",
              us_graph_draft_layer, us_graph_dspark_tail, ms_graph_draft);
  std::printf("  CUDA-Graph LM Head (M=6):        %6.1f us\n", us_graph_lm_head);
  std::printf("  CUDA-GRAPH TOTAL STEP (TP4 est): %6.2f ms  -> %.0f tok/s @ AL=4.2 (%.0f tok/s @ AL=4.3)\n",
              ms_graph_step, 4.2f / (ms_graph_step * 1e-3f), 4.3f / (ms_graph_step * 1e-3f));
}

// ---- A1 Track: prefill microbench at M=32/64/512 (real TP4 shapes) -------
//
// H=5120, inter_loc=576, E=64, topk=6, n_heads_loc=16, swa_k=128, comp_k=512.
// All timings are single-launch GPU µs (CUDA events, 10 warmup / 50 timed).

void run_a1_prefill_bench(cudaStream_t stream) {
  std::printf("\n=== A1 Prefill Microbench (TP4 H=5120 inter=576 E=64 K=6 Hloc=16 "
              "swa128 comp512) ===\n");
  constexpr int kMs[3] = {32, 64, 512};
  constexpr int kMaxM = 512;
  constexpr int kHcFnFloats = 24 * 4 * 5120;  // hc_fn [24, 4*5120]

  DenseSplitKWorkspace dws{};
  dws.max_tiles = 512;
  dws.max_sk = 8;
  CK(cudaMalloc(&dws.part, static_cast<size_t>(512) * 8 * 8 * 64 * sizeof(float)));
  CK(cudaMalloc(&dws.counters, 512 * sizeof(int)));
  CK(cudaMemset(dws.counters, 0, 512 * sizeof(int)));

  bf16 *dx, *dy;
  CK(cudaMalloc(&dx, static_cast<size_t>(kMaxM) * 8192 * sizeof(bf16)));
  CK(cudaMalloc(&dy, static_cast<size_t>(kMaxM) * 8192 * sizeof(bf16)));
  CK(cudaMemset(dx, 0, static_cast<size_t>(kMaxM) * 8192 * sizeof(bf16)));

  auto alloc_fp8 = [&](int n, int k) {
    Mxfp8TcWeight w{};
    w.n = n;
    w.k = k;
    CK(cudaMalloc(&w.w_tc, static_cast<size_t>(n) * k));
    CK(cudaMalloc(&w.scale_tc, static_cast<size_t>(n / 32) * (k / 32)));
    CK(cudaMemset(w.w_tc, 0, static_cast<size_t>(n) * k));
    CK(cudaMemset(w.scale_tc, 127, static_cast<size_t>(n / 32) * (k / 32)));
    return w;
  };

  std::printf("%-28s %10s %10s %10s\n", "kernel", "M=32", "M=64", "M=512");

  // ---- hc_mixes (2x per layer) ----
  {
    MhcWorkspace hcws{};
    hcws.max_m = kMaxM;
    hcws.max_splits = 32;
    CK(cudaMalloc(&hcws.mix_part, static_cast<size_t>(32) * kMaxM * 24 * sizeof(float)));
    CK(cudaMalloc(&hcws.sqr_part, static_cast<size_t>(32) * kMaxM * sizeof(float)));
    CK(cudaMalloc(&hcws.pre, kMaxM * 4 * sizeof(float)));
    CK(cudaMalloc(&hcws.post, kMaxM * 4 * sizeof(float)));
    CK(cudaMalloc(&hcws.comb, kMaxM * 16 * sizeof(float)));
    bf16* d_res;
    float *d_hcfn, *d_hcs, *d_hcb;
    CK(cudaMalloc(&d_res, static_cast<size_t>(kMaxM) * 4 * 5120 * sizeof(bf16)));
    CK(cudaMalloc(&d_hcfn, kHcFnFloats * sizeof(float)));
    CK(cudaMalloc(&d_hcs, 3 * sizeof(float)));
    CK(cudaMalloc(&d_hcb, 24 * sizeof(float)));
    CK(cudaMemset(d_hcfn, 0, kHcFnFloats * sizeof(float)));
    CK(cudaMemset(d_hcs, 0, 3 * sizeof(float)));
    CK(cudaMemset(d_hcb, 0, 24 * sizeof(float)));
    std::printf("%-28s", "hc_mixes");
    for (int m : kMs) {
      const float us = bench_us(
          [&]() {
            launch_dsv41_hc_mixes(d_res, d_hcfn, d_hcs, d_hcb, m, 1e-20f, 1e-6f,
                                  20, hcws, stream);
          },
          stream, 10, 50);
      std::printf(" %9.2fus", us);
    }
    std::printf("\n");
  }

  // ---- Dense MXFP8 projections ----
  struct DenseShape {
    const char* name;
    int n, k, ldx, n_group, x_gstride;
  };
  const DenseShape shapes[] = {
      {"wqa_wkv 5120->1792", 1792, 5120, 5120, 0, 0},
      {"wq_b 1280->8192", 8192, 1280, 1280, 0, 0},
      {"wo_a grp 8192->2048", 2048, 4096, 8192, 1024, 4096},
      {"wo_b 2048->5120", 5120, 2048, 2048, 0, 0},
      {"shared_w13 5120->1152", 1152, 5120, 5120, 0, 0},
      {"shared_w2 576->5120", 5120, 576, 576, 0, 0},
  };
  for (const auto& s : shapes) {
    Mxfp8TcWeight w = alloc_fp8(s.n, s.k);
    std::printf("%-28s", s.name);
    for (int m : kMs) {
      const float us = bench_us(
          [&]() {
            launch_dsv41_mxfp8_gemm(dx, s.ldx, w, dy, s.n, m, dws, stream,
                                    s.n_group, s.x_gstride);
          },
          stream, 10, 50);
      std::printf(" %9.2fus", us);
    }
    std::printf("\n");
  }

  // ---- MoE routed (E=64, topk=6, TP4 inter=576) ----
  {
    constexpr int E = 64, TK = 6, H = 5120, IL = 576;
    Mxfp4MoeTcWeight mw{};
    mw.num_experts = E;
    mw.hidden = H;
    mw.inter_loc = IL;
    CK(cudaMalloc(&mw.w13_tc, static_cast<size_t>(E) * IL * H));
    CK(cudaMalloc(&mw.s13_tc, static_cast<size_t>(E) * 1152 * 160));
    CK(cudaMalloc(&mw.w2_tc, static_cast<size_t>(E) * H * 288));
    CK(cudaMalloc(&mw.s2_tc, static_cast<size_t>(E) * H * 18));
    CK(cudaMemset(mw.w13_tc, 0, static_cast<size_t>(E) * IL * H));
    CK(cudaMemset(mw.s13_tc, 127, static_cast<size_t>(E) * 1152 * 160));
    CK(cudaMemset(mw.w2_tc, 0, static_cast<size_t>(E) * H * 288));
    CK(cudaMemset(mw.s2_tc, 127, static_cast<size_t>(E) * H * 18));

    MoeWorkspace mws{};
    mws.max_m = kMaxM;
    mws.inter_loc = IL;
    CK(cudaMalloc(&mws.topk_ids, static_cast<size_t>(kMaxM) * TK * sizeof(int)));
    CK(cudaMalloc(&mws.topk_weights, static_cast<size_t>(kMaxM) * TK * sizeof(float)));
    CK(cudaMalloc(&mws.expert_counts, E * sizeof(int)));
    CK(cudaMalloc(&mws.expert_offsets, (E + 1) * sizeof(int)));
    CK(cudaMalloc(&mws.token_map, static_cast<size_t>(kMaxM) * TK * sizeof(int)));
    CK(cudaMalloc(&mws.weight_slot, static_cast<size_t>(kMaxM) * TK * sizeof(int)));
    CK(cudaMalloc(&mws.prefill_x,
                  static_cast<size_t>(kMaxM) * TK * H * sizeof(bf16)));
    CK(cudaMalloc(&mws.prefill_h,
                  static_cast<size_t>(kMaxM) * TK * IL * sizeof(bf16)));
    CK(cudaMalloc(&mws.prefill_y,
                  static_cast<size_t>(kMaxM) * TK * H * sizeof(bf16)));
    std::vector<int> h_ids(kMaxM * TK);
    std::vector<float> h_wts(kMaxM * TK, 0.25f);
    for (int i = 0; i < kMaxM * TK; ++i) h_ids[i] = i % E;  // uniform 3/6/48 per expert
    CK(cudaMemcpy(mws.topk_ids, h_ids.data(), h_ids.size() * sizeof(int),
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mws.topk_weights, h_wts.data(), h_wts.size() * sizeof(float),
                  cudaMemcpyHostToDevice));
    bf16 *d_shared, *d_out;
    CK(cudaMalloc(&d_shared, static_cast<size_t>(kMaxM) * H * sizeof(bf16)));
    CK(cudaMalloc(&d_out, static_cast<size_t>(kMaxM) * H * sizeof(bf16)));
    CK(cudaMemset(d_shared, 0, static_cast<size_t>(kMaxM) * H * sizeof(bf16)));

    std::printf("%-28s", "moe_routed E64 K6");
    for (int m : kMs) {
      const float us = bench_us(
          [&]() {
            launch_dsv41_moe_routed(dx, mw, d_shared, d_out, m, TK, 10.0f, mws,
                                    stream);
          },
          stream, 10, 50);
      std::printf(" %9.2fus", us);
    }
    std::printf("\n");
  }

  // ---- Sparse MLA (SWA-128 + Comp-512, 16 local heads) ----
  {
    SwaKvRecord* d_swa;
    CompKvRecord* d_comp;
    int *d_swa_idx, *d_comp_idx;
    float *d_sink, *d_cs;
    int64_t* d_pos;
    bf16 *d_q, *d_o;
    CK(cudaMalloc(&d_swa, 128 * sizeof(SwaKvRecord)));
    CK(cudaMalloc(&d_comp, 512 * sizeof(CompKvRecord)));
    CK(cudaMalloc(&d_swa_idx, static_cast<size_t>(kMaxM) * 128 * sizeof(int)));
    CK(cudaMalloc(&d_comp_idx, static_cast<size_t>(kMaxM) * 512 * sizeof(int)));
    CK(cudaMalloc(&d_sink, 16 * sizeof(float)));
    CK(cudaMalloc(&d_cs, 4096 * 64 * sizeof(float)));
    CK(cudaMalloc(&d_pos, kMaxM * sizeof(int64_t)));
    CK(cudaMalloc(&d_q, static_cast<size_t>(kMaxM) * 16 * 512 * sizeof(bf16)));
    CK(cudaMalloc(&d_o, static_cast<size_t>(kMaxM) * 16 * 512 * sizeof(bf16)));
    CK(cudaMemset(d_swa, 0, 128 * sizeof(SwaKvRecord)));
    CK(cudaMemset(d_comp, 0, 512 * sizeof(CompKvRecord)));
    CK(cudaMemset(d_sink, 0, 16 * sizeof(float)));
    CK(cudaMemset(d_cs, 0, 4096 * 64 * sizeof(float)));
    CK(cudaMemset(d_pos, 0, kMaxM * sizeof(int64_t)));
    std::vector<int> h_swa(kMaxM * 128), h_comp(kMaxM * 512);
    for (int t = 0; t < kMaxM; ++t) {
      for (int j = 0; j < 128; ++j) h_swa[t * 128 + j] = j % 128;
      for (int j = 0; j < 512; ++j) h_comp[t * 512 + j] = j % 512;
    }
    CK(cudaMemcpy(d_swa_idx, h_swa.data(), h_swa.size() * sizeof(int),
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_comp_idx, h_comp.data(), h_comp.size() * sizeof(int),
                  cudaMemcpyHostToDevice));

    MlaWorkspace mla_ws{};
    mla_ws.max_m = kMaxM;
    mla_ws.max_splits = 16;
    CK(cudaMalloc(&mla_ws.work_o,
                  static_cast<size_t>(kMaxM) * 16 * 16 * 512 * sizeof(float)));
    CK(cudaMalloc(&mla_ws.work_ml,
                  static_cast<size_t>(kMaxM) * 16 * 16 * 2 * sizeof(float)));

    std::printf("%-28s", "sparse_mla 128+512");
    for (int m : kMs) {
      const float us = bench_us(
          [&]() {
            launch_dsv41_sparse_mla(d_q, d_swa, d_swa_idx, 128, d_comp,
                                    d_comp_idx, 512, d_sink,
                                    1.0f / std::sqrt(512.0f), d_pos, d_cs, d_o, m,
                                    16, mla_ws, stream);
          },
          stream, 10, 50);
      std::printf(" %9.2fus", us);
    }
    std::printf("\n");
  }
  CK(cudaStreamSynchronize(stream));
  std::printf("=== end A1 ===\n");
}

// ---- W1b SSD: fused wq_b+RoPE, 32-token prefill MoE, 1M indexer select ------

bool test_w1b_ssd_kernels(cudaStream_t stream) {
  bool ok = true;

  // (a) Fused wq_b MXFP8 GEMM + half-split GPT-J RoPE (d, d+32) on dims 448..511.
  {
    constexpr int k = kQLoraRank, nh = 4, n = nh * kHeadDim;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ed(120, 128);
    float us_fused = 0, us_unfused = 0;
    for (int m : {1, 8}) {
      std::vector<bf16> hx(m * k);
      for (auto& v : hx) v = f2bf(dist(rng) * 0.5f);
      std::vector<uint8_t> hw((size_t)n * k), hs((n / 32) * (k / 32));
      for (auto& b : hw) b = f32_to_fp8_cpu(dist(rng) * 2.0f);
      for (auto& s : hs) s = (uint8_t)ed(rng);
      std::vector<int64_t> hp(m);
      for (int t = 0; t < m; ++t) hp[t] = t * 3 + 1;
      bf16 *dx, *dy; uint8_t *dw, *ds; float* dcs; int64_t* dp;
      Mxfp8TcWeight wt{}; wt.n = n; wt.k = k;
      CK(cudaMalloc(&dx, hx.size() * sizeof(bf16)));
      CK(cudaMalloc(&dy, (size_t)m * n * sizeof(bf16)));
      CK(cudaMalloc(&dw, hw.size())); CK(cudaMalloc(&ds, hs.size()));
      CK(cudaMalloc(&wt.w_tc, hw.size())); CK(cudaMalloc(&wt.scale_tc, hs.size()));
      CK(cudaMalloc(&dcs, 4096 * 64 * sizeof(float)));
      CK(cudaMalloc(&dp, m * sizeof(int64_t)));
      CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(bf16), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dp, hp.data(), m * sizeof(int64_t), cudaMemcpyHostToDevice));
      launch_dsv41_build_rope_table(dcs, 4096, 64, 10000.0f, 0, 1.0f, 0, 0, stream);
      repack_mxfp8_tc(dw, ds, wt, stream);
      DenseFp8Workspace ws{}; ws.max_tiles = n / 64; ws.max_sk = 8;
      CK(cudaMalloc(&ws.part, (size_t)ws.max_tiles * ws.max_sk * 8 * 64 * sizeof(float)));
      CK(cudaMalloc(&ws.counters, ws.max_tiles * sizeof(int)));
      CK(cudaMemset(ws.counters, 0, ws.max_tiles * sizeof(int)));
      launch_dsv41_mxfp8_gemm_q_rope(dx, k, wt, dy, n, m, dp, dcs, nh, ws, stream);
      CK(cudaStreamSynchronize(stream));
      std::vector<bf16> hy(m * n);
      std::vector<float> hcs(4096 * 64);
      CK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hcs.data(), dcs, hcs.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<float> ref((size_t)m * n, 0.f);
      for (int t = 0; t < m; ++t)
        for (int col = 0; col < n; ++col) {
          double acc = 0;
          for (int kk = 0; kk < k; ++kk) {
            uint8_t bb = hw[(size_t)col * k + kk];
            __nv_fp8_e4m3 f8; std::memcpy(&f8, &bb, 1);
            acc += (double)bf2f(hx[t * k + kk]) * float(f8) *
                   e8m0_cpu(hs[(col / 32) * (k / 32) + (kk / 32)]);
          }
          ref[t * n + col] = (float)acc;
        }
      for (int t = 0; t < m; ++t) {
        const float* cs = hcs.data() + hp[t] * 64;
        for (int h = 0; h < nh; ++h)
          for (int i = 0; i < 32; ++i) {
            float a = ref[t * n + h * 512 + 448 + 2 * i];
            float b = ref[t * n + h * 512 + 448 + 2 * i + 1];
            float c = cs[i], sn = cs[32 + i];
            ref[t * n + h * 512 + 448 + 2 * i] = a * c - b * sn;
            ref[t * n + h * 512 + 448 + 2 * i + 1] = a * sn + b * c;
          }
      }
      double l2n = 0, l2r = 0, dot = 0, nr = 0, ng = 0;
      for (size_t i = 0; i < ref.size(); ++i) {
        double g = bf2f(hy[i]), r = ref[i], d = g - r;
        l2n += d * d; l2r += r * r; dot += g * r; nr += r * r; ng += g * g;
      }
      double rel = std::sqrt(l2n / std::max(l2r, 1e-12));
      double cos = dot / std::max(std::sqrt(nr * ng), 1e-12);
      const bool pass = rel < 5e-3 && cos > 0.9999;
      std::printf("[TEST W1b RoPE]     m=%d rel_l2=%.2e cos=%.6f %s\n", m, rel, cos,
                  pass ? "PASS" : "FAIL");
      ok &= pass;
      us_fused = bench_us([&] {
        launch_dsv41_mxfp8_gemm_q_rope(dx, k, wt, dy, n, m, dp, dcs, nh, ws, stream);
      }, stream);
      us_unfused = bench_us([&] { launch_dsv41_mxfp8_gemm(dx, k, wt, dy, n, m, ws, stream); },
                            stream) +
                   bench_us([&] { launch_dsv41_q_rope(dy, dy, dp, dcs, m, nh, stream); }, stream);
      std::printf("[TEST W1b RoPE]     m=%d fused=%.2fus vs gemm+rope=%.2fus (%.0f%%)\n", m,
                  us_fused, us_unfused, 100.0 * us_fused / us_unfused);
      CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dw)); CK(cudaFree(ds));
      CK(cudaFree(wt.w_tc)); CK(cudaFree(wt.scale_tc)); CK(cudaFree(dcs)); CK(cudaFree(dp));
      CK(cudaFree(ws.part)); CK(cudaFree(ws.counters));
    }
  }

  // (b) 32-token prefill MXFP4 MoE parity + timing at m={16,64,256,512}.
  {
    constexpr int H = kHidden, E = 8, topk = 1, inter = 128;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> nib(0, 15), exd(121, 127);
    for (int m : {16, 64, 256, 512}) {
      std::vector<bf16> hx((size_t)m * H);
      for (auto& v : hx) v = f2bf(dist(rng));
      size_t w1sz = (size_t)E * inter * (H / 2), s1sz = (size_t)E * inter * (H / 32);
      size_t w2sz = (size_t)E * H * (inter / 2), s2sz = (size_t)E * H * (inter / 32);
      std::vector<uint8_t> w1(w1sz), w3(w1sz), s1(s1sz), s3(s1sz), w2(w2sz), s2(s2sz);
      for (auto& b : w1) b = (uint8_t)(nib(rng) | (nib(rng) << 4));
      for (auto& b : w3) b = (uint8_t)(nib(rng) | (nib(rng) << 4));
      for (auto& b : w2) b = (uint8_t)(nib(rng) | (nib(rng) << 4));
      for (auto& b : s1) b = (uint8_t)exd(rng);
      for (auto& b : s3) b = (uint8_t)exd(rng);
      for (auto& b : s2) b = (uint8_t)exd(rng);
      // Pre-dequant expert 0 for the CPU reference.
      std::vector<float> d1((size_t)inter * H), d3((size_t)inter * H),
          d2((size_t)H * inter);
      for (int r = 0; r < inter; ++r)
        for (int kk = 0; kk < H; ++kk) {
          auto getn = [&](const std::vector<uint8_t>& w, int rr) {
            uint8_t by = w[(size_t)rr * (H / 2) + (kk >> 1)];
            return (kk & 1) ? (by >> 4) : (by & 15);
          };
          d1[(size_t)r * H + kk] = fp4_e2m1_cpu(getn(w1, r)) *
                                   e8m0_cpu(s1[(size_t)r * (H / 32) + (kk >> 5)]);
          d3[(size_t)r * H + kk] = fp4_e2m1_cpu(getn(w3, r)) *
                                   e8m0_cpu(s3[(size_t)r * (H / 32) + (kk >> 5)]);
        }
      for (int c = 0; c < H; ++c)
        for (int kk = 0; kk < inter; ++kk) {
          uint8_t by = w2[(size_t)c * (inter / 2) + (kk >> 1)];
          int n = (kk & 1) ? (by >> 4) : (by & 15);
          d2[(size_t)c * inter + kk] = fp4_e2m1_cpu(n) *
                                       e8m0_cpu(s2[(size_t)c * (inter / 32) + (kk >> 5)]);
        }
      std::vector<int> ids(m * topk, 0);
      std::vector<float> wts(m * topk, 1.0f);
      bf16 *dx, *dout; uint8_t *dw1, *ds1, *dw3, *ds3, *dw2, *ds2;
      CK(cudaMalloc(&dx, hx.size() * sizeof(bf16)));
      CK(cudaMalloc(&dout, (size_t)m * H * sizeof(bf16)));
      CK(cudaMalloc(&dw1, w1sz)); CK(cudaMalloc(&ds1, s1sz));
      CK(cudaMalloc(&dw3, w1sz)); CK(cudaMalloc(&ds3, s1sz));
      CK(cudaMalloc(&dw2, w2sz)); CK(cudaMalloc(&ds2, s2sz));
      CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(bf16), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dw1, w1.data(), w1sz, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds1, s1.data(), s1sz, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dw3, w3.data(), w1sz, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds3, s3.data(), s1sz, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dw2, w2.data(), w2sz, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds2, s2.data(), s2sz, cudaMemcpyHostToDevice));
      Mxfp4MoeTcWeight mw{}; mw.num_experts = E; mw.hidden = H; mw.inter_loc = inter;
      CK(cudaMalloc(&mw.w13_tc, w1sz * 2)); CK(cudaMalloc(&mw.s13_tc, s1sz * 2));
      CK(cudaMalloc(&mw.ws2_13, E * sizeof(float)));
      CK(cudaMalloc(&mw.w2_tc, w2sz)); CK(cudaMalloc(&mw.s2_tc, s2sz));
      CK(cudaMalloc(&mw.ws2_2, E * sizeof(float)));
      repack_mxfp4_moe_all_tc(dw1, ds1, dw3, ds3, dw2, ds2, mw, stream);
      MoeWorkspace ws{}; ws.max_m = 512; ws.max_union = 48; ws.inter_loc = inter;
      int rb13 = inter / 64, rb2 = H / 256;
      CK(cudaMalloc(&ws.router_logits, 512 * E * sizeof(float)));
      CK(cudaMalloc(&ws.topk_ids, 512 * topk * sizeof(int)));
      CK(cudaMalloc(&ws.topk_weights, 512 * topk * sizeof(float)));
      CK(cudaMalloc(&ws.part13, (size_t)48 * rb13 * 4 * 8 * 128 * sizeof(float)));
      CK(cudaMalloc(&ws.h_inter, (size_t)48 * 8 * inter * sizeof(bf16)));
      CK(cudaMalloc(&ws.y_exp, (size_t)48 * 8 * H * sizeof(bf16)));
      CK(cudaMalloc(&ws.counters, (48 * rb13 + rb2) * sizeof(int)));
      CK(cudaMemset(ws.counters, 0, (48 * rb13 + rb2) * sizeof(int)));
      CK(cudaMalloc(&ws.expert_counts, E * sizeof(int)));
      CK(cudaMalloc(&ws.expert_offsets, (E + 1) * sizeof(int)));
      CK(cudaMalloc(&ws.token_map, 512 * topk * sizeof(int)));
      CK(cudaMalloc(&ws.weight_slot, 512 * topk * sizeof(int)));
      CK(cudaMalloc(&ws.prefill_x, (size_t)512 * topk * H * sizeof(bf16)));
      CK(cudaMalloc(&ws.prefill_h, (size_t)512 * topk * inter * sizeof(bf16)));
      CK(cudaMalloc(&ws.prefill_y, (size_t)512 * topk * H * sizeof(bf16)));
      CK(cudaMemcpy(ws.topk_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ws.topk_weights, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice));
      launch_dsv41_moe_routed(dx, mw, nullptr, dout, m, topk, kSwigluLimit, ws, stream);
      CK(cudaStreamSynchronize(stream));
      std::vector<bf16> ho((size_t)m * H);
      CK(cudaMemcpy(ho.data(), dout, ho.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
      std::vector<float> ref((size_t)m * H, 0.f);
      for (int t = 0; t < m; ++t) {
        std::vector<float> act(inter);
        for (int r = 0; r < inter; ++r) {
          double dg = 0, du = 0;
          for (int kk = 0; kk < H; ++kk) {
            float xv = bf2f(hx[t * H + kk]);
            dg += xv * d1[(size_t)r * H + kk];
            du += xv * d3[(size_t)r * H + kk];
          }
          float g = std::min(bf2f(f2bf((float)dg)), kSwigluLimit);
          float u = std::clamp(bf2f(f2bf((float)du)), -kSwigluLimit, kSwigluLimit);
          act[r] = bf2f(f2bf((g / (1.0f + std::exp(-g))) * u));
        }
        for (int c = 0; c < H; ++c) {
          double v = 0;
          for (int kk = 0; kk < inter; ++kk) v += act[kk] * d2[(size_t)c * inter + kk];
          ref[t * H + c] = bf2f(f2bf((float)v));
        }
      }
      const auto stt = compare_bf16(ref, ho);
      const bool pass = stt.rel_l2 < 1e-2 && stt.cosine > 0.9999;
      float us = bench_us([&] {
        launch_dsv41_moe_routed(dx, mw, nullptr, dout, m, topk, kSwigluLimit, ws, stream);
      }, stream);
      std::printf("[TEST W1b MoE32]    m=%3d rel_l2=%.2e cos=%.6f routed=%7.1fus %s\n", m,
                  stt.rel_l2, stt.cosine, us, pass ? "PASS" : "FAIL");
      ok &= pass;
      cudaFree(dx); cudaFree(dout); cudaFree(dw1); cudaFree(ds1); cudaFree(dw3);
      cudaFree(ds3); cudaFree(dw2); cudaFree(ds2); cudaFree(mw.w13_tc);
      cudaFree(mw.s13_tc); cudaFree(mw.ws2_13); cudaFree(mw.w2_tc);
      cudaFree(mw.s2_tc); cudaFree(mw.ws2_2);
      cudaFree(ws.router_logits); cudaFree(ws.topk_ids); cudaFree(ws.topk_weights);
      cudaFree(ws.part13); cudaFree(ws.h_inter); cudaFree(ws.y_exp); cudaFree(ws.counters);
      cudaFree(ws.expert_counts); cudaFree(ws.expert_offsets); cudaFree(ws.token_map);
      cudaFree(ws.weight_slot); cudaFree(ws.prefill_x); cudaFree(ws.prefill_h);
      cudaFree(ws.prefill_y);
    }
  }

  // (c) 1M-context boundary overflow with a 50,000-way exact tie.
  {
    constexpr int L = 1048576, topk = 512, NTIE = 50000, tie0 = 100000;
    std::vector<float> hlog((size_t)L, 0.0f);
    for (int i = 0; i < 400; ++i) hlog[i] = 1.0f;
    for (int i = 0; i < NTIE; ++i) hlog[tie0 + i] = 0.5f;
    float* dlog; int* dcl; int* dout; uint32_t* dbits;
    CK(cudaMalloc(&dlog, (size_t)L * sizeof(float)));
    CK(cudaMalloc(&dcl, sizeof(int)));
    CK(cudaMalloc(&dout, topk * sizeof(int)));
    CK(cudaMalloc(&dbits, (L / 256 + 1) * sizeof(uint32_t)));
    CK(cudaMemcpy(dlog, hlog.data(), (size_t)L * sizeof(float), cudaMemcpyHostToDevice));
    int cl = L;
    CK(cudaMemcpy(dcl, &cl, sizeof(int), cudaMemcpyHostToDevice));
    IndexerWorkspace ws{};
    ws.max_m = 1; ws.logits = dlog; ws.logits_stride = L;
    ws.cand_bits = dbits; ws.cand_bits_stride = L / 256 + 1;
    ws.topk_indices = dout;
    launch_dsv41_indexer_topk512(dcl, 1, topk, ws, stream);
    CK(cudaStreamSynchronize(stream));
    cudaError_t err = cudaGetLastError();
    std::vector<int> ho(topk);
    CK(cudaMemcpy(ho.data(), dout, topk * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> idx(L);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) {
      if (hlog[a] != hlog[b]) return hlog[a] > hlog[b];
      return a < b;
    });
    std::vector<int> exp(idx.begin(), idx.begin() + topk);
    std::sort(exp.begin(), exp.end());
    int match = 0, neg = 0;
    for (int i = 0; i < topk; ++i) {
      if (ho[i] == exp[i]) ++match;
      if (ho[i] < 0) ++neg;
    }
    bool pass = (err == cudaSuccess && match == topk && neg == 0);
    std::printf("[TEST W1b Index1M]  L=%d tie=%d match=%d/%d neg=%d %s\n", L, NTIE, match,
                topk, neg, pass ? "PASS" : "FAIL");
    ok &= pass;
    // Block-mode candidate path at the same 1M positions (must stay in bounds).
    constexpr int topkb = 2048;
    int* dcand;
    CK(cudaMalloc(&dcand, topkb * sizeof(int)));
    ws.cand_blocks = dcand; ws.topk_indices = nullptr;
    launch_dsv41_indexer_select_candidates(dcl, 1, topkb, ws, stream);
    CK(cudaStreamSynchronize(stream));
    err = cudaGetLastError();
    std::vector<int> hc(topkb);
    CK(cudaMemcpy(hc.data(), dcand, topkb * sizeof(int), cudaMemcpyDeviceToHost));
    int valid = 0;
    for (int x : hc)
      if (x >= 0 && x < (L + 7) / 8) ++valid;
    bool bpass = (err == cudaSuccess && valid == topkb);
    std::printf("[TEST W1b Index1M]  blocks valid=%d/%d %s\n", valid, topkb,
                bpass ? "PASS" : "FAIL");
    ok &= bpass;
    cudaFree(dlog); cudaFree(dcl); cudaFree(dout); cudaFree(dbits); cudaFree(dcand);
  }
  return ok;
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device 0: %s (SM %d.%d, %d SMs, %.1f GB)\n", prop.name,
              prop.major, prop.minor, prop.multiProcessorCount,
              prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));

  bool ok = true;
  ok &= test_dense_mxfp8(stream);
  ok &= test_moe_mxfp4(stream);
  ok &= test_mla_and_indexer(stream);
  ok &= test_mhc_engram_lamport(stream);
  ok &= test_dspark_markov(stream);
  ok &= test_devpos_and_graph_indexer(stream);
  ok &= test_w1b_ssd_kernels(stream);

  if (!ok) {
    std::fprintf(stderr, "SOME PARITY TESTS FAILED!\n");
    return 1;
  }
  std::printf("\nALL 5 KERNEL GROUPS PASSED NUMERICAL PARITY!\n");
  run_h20_microbench(stream);
  run_a1_prefill_bench(stream);
  CK(cudaStreamDestroy(stream));
  return 0;
}
