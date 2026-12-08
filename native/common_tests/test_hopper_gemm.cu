// SPDX-License-Identifier: Apache-2.0
// SM90 Hopper microbenchmark & numerical verification suite for
// native/common/hopper_gemm.cuh:
//   - Split-K BF16 GEMV
//   - W4A8 (Group-128 INT4 + FP8 E4M3) Split-K GEMV
//   - NVFP4 (E2M1 + [1,16] FP8 E4M3) Split-K GEMV
//   - Stream-K Persistent Load-Balanced BF16 MMA GEMM
//   - Hopper FP8 E4M3 Tensor-Core cuBLASLt GEMM vs BF16
#include "../common/hopper_gemm.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CK(x)                                                               \
  do {                                                                      \
    cudaError_t _e = (x);                                                   \
    if (_e != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA err %s at %s:%d\n", cudaGetErrorString(_e),\
                   __FILE__, __LINE__);                                     \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

using namespace umminfer::hopper;

struct ParityStats {
  double cosine = 0.0;
  double max_abs = 0.0;
  double sqnr_db = 0.0;
};

ParityStats compare_f32(const std::vector<float>& ref,
                        const std::vector<float>& got) {
  double dot = 0.0, nr = 0.0, ng = 0.0, err2 = 0.0, max_a = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i], g = got[i];
    dot += r * g;
    nr += r * r;
    ng += g * g;
    const double d = std::abs(r - g);
    err2 += d * d;
    if (d > max_a) max_a = d;
  }
  ParityStats s;
  s.cosine = (nr > 0 && ng > 0) ? (dot / std::sqrt(nr * ng)) : 1.0;
  s.max_abs = max_a;
  s.sqnr_db = (err2 > 0) ? (10.0 * std::log10(nr / err2)) : 999.0;
  return s;
}

template <typename Fn>
float bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CK(cudaStreamSynchronize(stream));
  cudaEvent_t ev0, ev1;
  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  CK(cudaEventRecord(ev0, stream));
  for (int i = 0; i < iters; ++i) fn();
  CK(cudaEventRecord(ev1, stream));
  CK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, ev0, ev1));
  CK(cudaEventDestroy(ev0));
  CK(cudaEventDestroy(ev1));
  return ms / static_cast<float>(iters);
}

// Reference data-parallel BF16 MMA GEMM (no Stream-K) for direct comparison.
__global__ void __launch_bounds__(kSkThreads, 2)
dp_gemm_bf16_k(Bf16* __restrict__ c, const Bf16* __restrict__ a,
               const Bf16* __restrict__ b, int m, int n, int k) {
  extern __shared__ char smem[];
  Bf16* as = reinterpret_cast<Bf16*>(smem);
  Bf16* bs = as + kSkStages * kSkBM * kSkBKP;
  const int m0 = blockIdx.y * kSkBM, n0 = blockIdx.x * kSkBN;
  const int warp = threadIdx.x >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lane = threadIdx.x & 31;
  const int a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_col = (lane & 16) ? 8 : 0;
  const int b_row = lane & 7;
  const int b_col = (lane & 8) ? 8 : 0;
  float acc[4][4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
  const int nblk = (k + kSkBK - 1) / kSkBK;
  auto stage = [&](int kb, int s) {
    sk_stage_tile<kSkBM>(as + s * kSkBM * kSkBKP, a, kb * kSkBK, k, m - m0, m0);
    sk_stage_tile<kSkBN>(bs + s * kSkBN * kSkBKP, b, kb * kSkBK, k, n - n0, n0);
  };
  stage(0, 0);
  sk_cp_commit();
  for (int kb = 0; kb < nblk; ++kb) {
    const bool ahead = (kb + 1 < nblk);
    if (ahead) stage(kb + 1, (kb + 1) & 1);
    sk_cp_commit();
    if (ahead) sk_cp_wait<1>();
    else sk_cp_wait<0>();
    __syncthreads();
    const Bf16* asb = as + (kb & 1) * kSkBM * kSkBKP;
    const Bf16* bsb = bs + (kb & 1) * kSkBN * kSkBKP;
    #pragma unroll
    for (int kk = 0; kk < kSkBK; kk += 16) {
      uint32_t af[4][4], bfr[4][2];
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        sk_ldmatrix_x4(af[mt], asb + (wm * 64 + mt * 16 + a_row) * kSkBKP + kk + a_col);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        sk_ldmatrix_x2(bfr[nt], bsb + (wn * 32 + nt * 8 + b_row) * kSkBKP + kk + b_col);
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) sk_mma_m16n8k16(acc[mt][nt], af[mt], bfr[nt]);
    }
    __syncthreads();
  }
  const int r0 = m0 + wm * 64 + (lane >> 2);
  const int c0 = n0 + wn * 32 + (lane & 3) * 2;
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = c0 + nt * 8;
      if (col >= n) continue;
      const int r = r0 + mt * 16;
      if (r < m)
        *reinterpret_cast<__nv_bfloat162*>(c + static_cast<size_t>(r) * n + col) =
            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
      if (r + 8 < m)
        *reinterpret_cast<__nv_bfloat162*>(c + static_cast<size_t>(r + 8) * n + col) =
            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
    }
}

void test_gemv_suite(int sm_count, cudaStream_t stream) {
  std::printf("\n=== 1. Split-K BF16 vs W4A8 (INT4+FP8) Single-Stream GEMV (SM=%d) ===\n",
              sm_count);
  struct Shape { const char* name; int n; int k; };
  const Shape shapes[] = {
      {"Qwen3.8 kv_proj (narrow-N)", 1024, 5120},
      {"Inkling2 MoE gate (narrow-N)", 1152, 2304},
      {"Qwen3.8 down_proj (wide-K)", 5120, 17408},
      {"Qwen3.8 gate_proj (large)", 17408, 5120},
      {"H3DiT ffn_up", 14336, 5376},
      {"H3DiT ffn_down (wide-K)", 5376, 14336},
  };

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  for (const auto& s : shapes) {
    const size_t w_elems = static_cast<size_t>(s.n) * s.k;
    std::vector<Bf16> h_w(w_elems), h_x(s.k);
    for (size_t i = 0; i < w_elems; ++i) h_w[i] = __float2bfloat16(dist(rng));
    for (int i = 0; i < s.k; ++i) h_x[i] = __float2bfloat16(dist(rng));

    Bf16 *d_w, *d_x;
    float *d_out_ref, *d_out_sk, *d_out_w4, *d_out_dp4a, *d_partials, *d_xscale;
    uint8_t* d_qw;
    uint32_t* d_qw_dp4a;
    Bf16 *d_ws, *d_ws_dp4a;
    Fp8E4M3* d_xfp8;
    int8_t* d_xi8;
    int32_t* d_xbias32;
    CK(cudaMalloc(&d_w, w_elems * sizeof(Bf16)));
    CK(cudaMalloc(&d_x, s.k * sizeof(Bf16)));
    CK(cudaMalloc(&d_out_ref, s.n * sizeof(float)));
    CK(cudaMalloc(&d_out_sk, s.n * sizeof(float)));
    CK(cudaMalloc(&d_out_w4, s.n * sizeof(float)));
    CK(cudaMalloc(&d_out_dp4a, s.n * sizeof(float)));
    CK(cudaMalloc(&d_partials, static_cast<size_t>(8) * s.n * sizeof(float)));
    CK(cudaMalloc(&d_qw, w_elems / 2));
    CK(cudaMalloc(&d_qw_dp4a, w_elems / 2));
    CK(cudaMalloc(&d_ws, (w_elems / kW4A8GroupSize) * sizeof(Bf16)));
    CK(cudaMalloc(&d_ws_dp4a, (w_elems / kW4A8GroupSize) * sizeof(Bf16)));
    CK(cudaMalloc(&d_xfp8, s.k * sizeof(Fp8E4M3)));
    CK(cudaMalloc(&d_xi8, s.k * sizeof(int8_t)));
    CK(cudaMalloc(&d_xbias32, (s.k / 32) * sizeof(int32_t)));
    CK(cudaMalloc(&d_xscale, sizeof(float)));

    CK(cudaMemcpy(d_w, h_w.data(), w_elems * sizeof(Bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), s.k * sizeof(Bf16), cudaMemcpyHostToDevice));

    quantize_bf16_to_w4a8(d_w, d_qw, d_ws, s.n, s.k, stream);
    quantize_bf16_to_w4a8_dp4a(d_w, d_qw_dp4a, d_ws_dp4a, s.n, s.k, stream);

    const int auto_sk = select_split_k(s.n, s.k, sm_count);
    const int w4_sk = std::max(1, std::min(auto_sk, s.k / 1024));

    const float t_bf16_s1 = bench_ms(stream, 10, 100, [&] {
      launch_splitk_gemv_bf16(d_w, d_x, d_out_ref, d_partials, s.n, s.k, 1, stream);
    });
    const float t_bf16_sk = bench_ms(stream, 10, 100, [&] {
      launch_splitk_gemv_bf16(d_w, d_x, d_out_sk, d_partials, s.n, s.k, auto_sk, stream);
    });
    quantize_vec_bf16_to_fp8(d_x, d_xfp8, d_xscale, s.k, stream);
    const float t_w4a8 = bench_ms(stream, 10, 100, [&] {
      launch_splitk_gemv_w4a8(d_qw, d_ws, d_xfp8, d_xscale, d_out_w4, d_partials,
                              s.n, s.k, w4_sk, stream);
    });
    quantize_vec_bf16_to_i8(d_x, d_xi8, d_xbias32, d_xscale, s.k, stream);
    const float t_dp4a = bench_ms(stream, 10, 100, [&] {
      launch_splitk_gemv_w4a8_dp4a(d_qw_dp4a, d_ws_dp4a, d_xi8, d_xbias32,
                                   d_xscale, d_out_dp4a, d_partials, s.n, s.k,
                                   w4_sk, stream);
    });

    std::vector<float> h_ref(s.n), h_sk(s.n), h_w4(s.n), h_dp4a(s.n);
    CK(cudaMemcpy(h_ref.data(), d_out_ref, s.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sk.data(), d_out_sk, s.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_w4.data(), d_out_w4, s.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dp4a.data(), d_out_dp4a, s.n * sizeof(float), cudaMemcpyDeviceToHost));

    const auto p_sk = compare_f32(h_ref, h_sk);
    const auto p_w4 = compare_f32(h_ref, h_w4);
    const auto p_dp = compare_f32(h_ref, h_dp4a);
    const double dp_eff_gb_s = (w_elems * 2.0) / (t_dp4a * 1e6);
    std::printf(
        "%-30s [%5dx%5d] | BF16=%.3fms | W4-FP8=%.3fms (%.2fx) | W4-DP4A=%.3fms (%.2fx, eff=%.0fGB/s, cos=%.5f, SQNR=%.1fdB)\n",
        s.name, s.n, s.k, t_bf16_s1, t_w4a8, t_bf16_s1 / t_w4a8, t_dp4a,
        t_bf16_s1 / t_dp4a, dp_eff_gb_s, p_dp.cosine, p_dp.sqnr_db);
    if (p_sk.cosine < 0.99999 || p_w4.cosine < 0.990 || p_dp.cosine < 0.990) {
      std::fprintf(stderr, "FAIL parity on %s\n", s.name);
      std::exit(2);
    }

    CK(cudaFree(d_w)); CK(cudaFree(d_x)); CK(cudaFree(d_out_ref));
    CK(cudaFree(d_out_sk)); CK(cudaFree(d_out_w4)); CK(cudaFree(d_out_dp4a));
    CK(cudaFree(d_partials)); CK(cudaFree(d_qw)); CK(cudaFree(d_qw_dp4a));
    CK(cudaFree(d_ws)); CK(cudaFree(d_ws_dp4a)); CK(cudaFree(d_xfp8));
    CK(cudaFree(d_xi8)); CK(cudaFree(d_xbias32)); CK(cudaFree(d_xscale));
  }
}

void test_nvfp4_suite(int sm_count, cudaStream_t stream) {
  std::printf("\n=== 2. NVFP4 (E2M1 + [1,16] FP8 E4M3) Split-K GEMV ===\n");
  const int n = 4096, k = 4096;
  const size_t w_elems = static_cast<size_t>(n) * k;
  const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  std::mt19937 rng(7);
  std::vector<uint8_t> h_qw(w_elems / 2);
  std::vector<Fp8E4M3> h_bs(w_elems / kNvFp4BlockSize);
  std::vector<Bf16> h_x(k);
  std::vector<float> h_ref(n, 0.0f);
  const float tscale = 0.25f;

  for (size_t i = 0; i < h_qw.size(); ++i) h_qw[i] = static_cast<uint8_t>(rng() & 0xFF);
  for (size_t i = 0; i < h_bs.size(); ++i)
    h_bs[i] = Fp8E4M3(0.5f + 0.05f * static_cast<float>(rng() % 20));
  for (int i = 0; i < k; ++i)
    h_x[i] = __float2bfloat16((static_cast<int>(rng() % 100) - 50) * 0.02f);

  // CPU exact reference on first 64 rows.
  for (int r = 0; r < 64; ++r) {
    double acc = 0.0;
    for (int j = 0; j < k; ++j) {
      const uint8_t b = h_qw[(static_cast<size_t>(r) * k + j) / 2];
      const uint8_t nib = (j & 1) ? (b >> 4) : (b & 0xFu);
      float v = lut[nib & 7u];
      if (nib & 8u) v = -v;
      const float bs = static_cast<float>(h_bs[static_cast<size_t>(r) * (k / 16) + j / 16]);
      acc += static_cast<double>(v * bs * tscale) * __bfloat162float(h_x[j]);
    }
    h_ref[r] = static_cast<float>(acc);
  }

  uint8_t* d_qw; Fp8E4M3* d_bs; Bf16* d_x; float *d_out, *d_partials;
  CK(cudaMalloc(&d_qw, h_qw.size()));
  CK(cudaMalloc(&d_bs, h_bs.size()));
  CK(cudaMalloc(&d_x, k * sizeof(Bf16)));
  CK(cudaMalloc(&d_out, n * sizeof(float)));
  CK(cudaMalloc(&d_partials, 8 * n * sizeof(float)));
  CK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_x, h_x.data(), k * sizeof(Bf16), cudaMemcpyHostToDevice));

  const int sk = select_split_k(n, k, sm_count);
  const float ms = bench_ms(stream, 10, 100, [&] {
    launch_splitk_gemv_nvfp4(d_qw, d_bs, tscale, d_x, d_out, d_partials, n, k, sk, stream);
  });
  std::vector<float> h_got(n);
  CK(cudaMemcpy(h_got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<float> r64(h_ref.begin(), h_ref.begin() + 64);
  std::vector<float> g64(h_got.begin(), h_got.begin() + 64);
  const auto p = compare_f32(r64, g64);
  std::printf("NVFP4 [%dx%d] sk=%d: %.3f ms (eff BF16-equiv=%.0f GB/s), cos=%.7f, max_abs=%.5f\n",
              n, k, sk, ms, (w_elems * 2.0) / (ms * 1e6), p.cosine, p.max_abs);
  if (p.cosine < 0.99999) {
    std::fprintf(stderr, "FAIL NVFP4 parity!\n");
    std::exit(2);
  }
  CK(cudaFree(d_qw)); CK(cudaFree(d_bs)); CK(cudaFree(d_x));
  CK(cudaFree(d_out)); CK(cudaFree(d_partials));
}

void test_streamk_and_fp8_suite(int sm_count, cudaStream_t stream) {
  std::printf("\n=== 3. Stream-K Persistent BF16 MMA GEMM vs Data-Parallel (SM=%d) ===\n",
              sm_count);
  CK(cudaFuncSetAttribute(reinterpret_cast<const void*>(&dp_gemm_bf16_k),
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kSkSmemBytes)));
  struct Shape { const char* name; int m, n, k; };
  const Shape shapes[] = {
      {"Wave-tail M=128 (40 tiles < 78 SM)", 128, 5120, 17408},
      {"Wave-tail M=256 (84 tiles = 1.08 waves)", 256, 5376, 14336},
      {"Wave-tail M=384 (126 tiles = 1.61 waves)", 384, 5376, 5376},
  };
  std::mt19937 rng(99);
  std::normal_distribution<float> dist(0.0f, 0.2f);
  for (const auto& s : shapes) {
    std::vector<Bf16> h_a(static_cast<size_t>(s.m) * s.k);
    std::vector<Bf16> h_b(static_cast<size_t>(s.n) * s.k);
    for (auto& v : h_a) v = __float2bfloat16(dist(rng));
    for (auto& v : h_b) v = __float2bfloat16(dist(rng));
    Bf16 *d_a, *d_b, *d_cdp, *d_csk;
    float* d_acc; int* d_cnt;
    const int total_tiles = ((s.m + 127) / 128) * ((s.n + 127) / 128);
    CK(cudaMalloc(&d_a, h_a.size() * sizeof(Bf16)));
    CK(cudaMalloc(&d_b, h_b.size() * sizeof(Bf16)));
    CK(cudaMalloc(&d_cdp, static_cast<size_t>(s.m) * s.n * sizeof(Bf16)));
    CK(cudaMalloc(&d_csk, static_cast<size_t>(s.m) * s.n * sizeof(Bf16)));
    CK(cudaMalloc(&d_acc, static_cast<size_t>(s.m) * s.n * sizeof(float)));
    CK(cudaMalloc(&d_cnt, total_tiles * sizeof(int)));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(Bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(Bf16), cudaMemcpyHostToDevice));

    dim3 dp_grid((s.n + kSkBN - 1) / kSkBN, (s.m + kSkBM - 1) / kSkBM);
    const float t_dp = bench_ms(stream, 5, 40, [&] {
      dp_gemm_bf16_k<<<dp_grid, kSkThreads, kSkSmemBytes, stream>>>(
          d_cdp, d_a, d_b, s.m, s.n, s.k);
    });
    const float t_sk = bench_ms(stream, 5, 40, [&] {
      launch_streamk_gemm_bf16(d_csk, d_a, d_b, d_acc, d_cnt, s.m, s.n, s.k,
                               sm_count, stream);
    });

    std::vector<Bf16> h_dp(static_cast<size_t>(s.m) * s.n), h_sk(h_dp.size());
    CK(cudaMemcpy(h_dp.data(), d_cdp, h_dp.size() * sizeof(Bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sk.data(), d_csk, h_sk.size() * sizeof(Bf16), cudaMemcpyDeviceToHost));
    std::vector<float> f_dp(h_dp.size()), f_sk(h_sk.size());
    for (size_t i = 0; i < h_dp.size(); ++i) {
      f_dp[i] = __bfloat162float(h_dp[i]);
      f_sk[i] = __bfloat162float(h_sk[i]);
    }
    const auto p = compare_f32(f_dp, f_sk);
    const double flops = 2.0 * s.m * s.n * s.k;
    std::printf("%-42s | DP=%.3fms (%.1f TF) | Stream-K=%.3fms (%.1f TF, %.2fx) | cos=%.6f\n",
                s.name, t_dp, flops / (t_dp * 1e9), t_sk, flops / (t_sk * 1e9),
                t_dp / t_sk, p.cosine);
    if (p.cosine < 0.9999) {
      std::fprintf(stderr, "FAIL Stream-K parity on %s!\n", s.name);
      std::exit(2);
    }
    CK(cudaFree(d_a)); CK(cudaFree(d_b)); CK(cudaFree(d_cdp)); CK(cudaFree(d_csk));
    CK(cudaFree(d_acc)); CK(cudaFree(d_cnt));
  }

  // 4. Hopper FP8 E4M3 Tensor Core cuBLASLt vs BF16 on H3DiT shape [4096, 14336, 5376]
  std::printf("\n=== 4. Hopper FP8 E4M3 Tensor-Core cuBLASLt vs BF16 (H3DiT 4096x14336x5376) ===\n");
  const int M = 4096, N = 14336, K = 5376;
  cublasLtHandle_t lt;
  cublasLtCreate(&lt);
  void* ws;
  const size_t ws_bytes = 32ULL << 20;
  CK(cudaMalloc(&ws, ws_bytes));
  Bf16 *d_a16, *d_b16, *d_c16, *d_c8;
  Fp8E4M3 *d_a8, *d_b8;
  CK(cudaMalloc(&d_a16, static_cast<size_t>(M) * K * sizeof(Bf16)));
  CK(cudaMalloc(&d_b16, static_cast<size_t>(N) * K * sizeof(Bf16)));
  CK(cudaMalloc(&d_c16, static_cast<size_t>(M) * N * sizeof(Bf16)));
  CK(cudaMalloc(&d_c8, static_cast<size_t>(M) * N * sizeof(Bf16)));
  CK(cudaMalloc(&d_a8, static_cast<size_t>(M) * K));
  CK(cudaMalloc(&d_b8, static_cast<size_t>(N) * K));
  CK(cudaMemset(d_a16, 0x3c, static_cast<size_t>(M) * K * sizeof(Bf16)));
  CK(cudaMemset(d_b16, 0x3c, static_cast<size_t>(N) * K * sizeof(Bf16)));
  CK(cudaMemset(d_a8, 0x38, static_cast<size_t>(M) * K));
  CK(cudaMemset(d_b8, 0x38, static_cast<size_t>(N) * K));

  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                       &ws_bytes, sizeof(ws_bytes));
  const float alpha = 1.0f, beta = 0.0f;
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;

  auto run_lt = [&](cudaDataType_t ab_type, const void* A, const void* B, void* C) -> float {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t aL, bL, cL;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aL, ab_type, K, N, K);
    cublasLtMatrixLayoutCreate(&bL, ab_type, K, M, K);
    cublasLtMatrixLayoutCreate(&cL, CUDA_R_16BF, N, M, N);
    cublasLtMatmulHeuristicResult_t heur{};
    int ret = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, desc, aL, bL, cL, cL, pref, 1, &heur, &ret);
    float ms = bench_ms(stream, 5, 30, [&] {
      cublasLtMatmul(lt, desc, &alpha, A, aL, B, bL, &beta, C, cL, C, cL,
                     ret > 0 ? &heur.algo : nullptr, ws, ws_bytes, stream);
    });
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatrixLayoutDestroy(aL);
    cublasLtMatrixLayoutDestroy(bL);
    cublasLtMatrixLayoutDestroy(cL);
    return ms;
  };
  const float t_lt_bf16 = run_lt(CUDA_R_16BF, d_b16, d_a16, d_c16);
  const float t_lt_fp8 = run_lt(CUDA_R_8F_E4M3, d_b8, d_a8, d_c8);
  const double flops = 2.0 * M * N * K;
  std::printf("cuBLASLt BF16: %.3f ms (%.1f TFLOPS) | FP8 E4M3: %.3f ms (%.1f TFLOPS, %.2fx speedup!)\n",
              t_lt_bf16, flops / (t_lt_bf16 * 1e9), t_lt_fp8, flops / (t_lt_fp8 * 1e9),
              t_lt_bf16 / t_lt_fp8);

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtDestroy(lt);
  CK(cudaFree(ws)); CK(cudaFree(d_a16)); CK(cudaFree(d_b16)); CK(cudaFree(d_c16));
  CK(cudaFree(d_c8)); CK(cudaFree(d_a8)); CK(cudaFree(d_b8));
}

void test_fused_norm_and_moe_nvfp4(cudaStream_t stream) {
  std::printf("\n=== 5. Fused RMSNorm->INT8 & NVFP4 Top-8 MoE Grouped GEMV ===\n");
  // 5a. Fused add_residual_rms_norm_zero_centered_to_i8 (dim=5120)
  const int dim = 5120;
  std::mt19937 rng(2026);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<Bf16> h_hid(dim), h_res(dim), h_w(dim);
  for (int i = 0; i < dim; ++i) {
    h_hid[i] = __float2bfloat16(dist(rng));
    h_res[i] = __float2bfloat16(dist(rng) * 0.25f);
    h_w[i] = __float2bfloat16(dist(rng) * 0.1f);
  }
  double sum_sq = 0.0;
  std::vector<float> ref_y(dim);
  for (int i = 0; i < dim; ++i) {
    float v = __bfloat162float(__float2bfloat16(__bfloat162float(h_hid[i]) + __bfloat162float(h_res[i])));
    ref_y[i] = v;
    sum_sq += static_cast<double>(v) * v;
  }
  const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / dim) + 1e-6f);
  for (int i = 0; i < dim; ++i) {
    ref_y[i] = ref_y[i] * inv_rms * (1.0f + __bfloat162float(h_w[i]));
  }
  Bf16 *d_hid, *d_res, *d_w;
  int8_t* d_xi8; int32_t* d_xbias; float* d_xscale;
  CK(cudaMalloc(&d_hid, dim * sizeof(Bf16)));
  CK(cudaMalloc(&d_res, dim * sizeof(Bf16)));
  CK(cudaMalloc(&d_w, dim * sizeof(Bf16)));
  CK(cudaMalloc(&d_xi8, dim));
  CK(cudaMalloc(&d_xbias, (dim / 32) * sizeof(int32_t)));
  CK(cudaMalloc(&d_xscale, sizeof(float)));
  CK(cudaMemcpy(d_hid, h_hid.data(), dim * sizeof(Bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_res, h_res.data(), dim * sizeof(Bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_w, h_w.data(), dim * sizeof(Bf16), cudaMemcpyHostToDevice));
  launch_add_residual_rms_norm_zero_centered_to_i8(
      d_hid, d_res, d_w, d_xi8, d_xbias, d_xscale, dim, 1e-6f, stream);
  CK(cudaStreamSynchronize(stream));
  std::vector<int8_t> h_xi8(dim);
  std::vector<int32_t> h_xbias(dim / 32);
  float h_xscale = 0.0f;
  CK(cudaMemcpy(h_xi8.data(), d_xi8, dim, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_xbias.data(), d_xbias, (dim / 32) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&h_xscale, d_xscale, sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<float> got_y(dim);
  for (int i = 0; i < dim; ++i) got_y[i] = static_cast<float>(h_xi8[i]) * h_xscale;
  const auto pn = compare_f32(ref_y, got_y);
  for (int c = 0; c < dim / 32; ++c) {
    int32_t s = 0;
    for (int j = 0; j < 32; ++j) s += h_xi8[c * 32 + j];
    if (h_xbias[c] != (s << 3)) {
      std::fprintf(stderr, "FAIL fused norm x_bias32 mismatch at chunk %d\n", c);
      std::exit(2);
    }
  }
  std::printf("Fused add_residual_rms_norm->INT8 [dim=%d]: cos=%.6f, max_abs=%.5f, bias32=EXACT\n",
              dim, pn.cosine, pn.max_abs);
  if (pn.cosine < 0.9999) {
    std::fprintf(stderr, "FAIL fused norm parity!\n");
    std::exit(2);
  }
  CK(cudaFree(d_hid)); CK(cudaFree(d_res)); CK(cudaFree(d_w));
  CK(cudaFree(d_xi8)); CK(cudaFree(d_xbias)); CK(cudaFree(d_xscale));

  // 5b. NVFP4 Top-8 MoE Grouped GEMV (Inkling-2-Mini shape: 128 experts, top_k=8, [1152x2304])
  const int n_exp = 16, top_k = 8, n_out = 1152, k = 2304;
  const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  std::vector<uint8_t> h_qw(static_cast<size_t>(n_exp) * n_out * (k / 2));
  std::vector<Fp8E4M3> h_bs(static_cast<size_t>(n_exp) * n_out * (k / 16));
  std::vector<float> h_ts(n_exp);
  std::vector<int32_t> h_ids = {1, 3, 5, 7, 9, 11, 13, 15};
  std::vector<Bf16> h_x(k);
  for (auto& b : h_qw) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto& s : h_bs) s = Fp8E4M3(0.5f + 0.05f * static_cast<float>(rng() % 16));
  for (int e = 0; e < n_exp; ++e) h_ts[e] = 0.2f + 0.02f * e;
  for (int i = 0; i < k; ++i) h_x[i] = __float2bfloat16(dist(rng) * 0.2f);

  uint8_t* d_qw; Fp8E4M3* d_bs; float *d_ts, *d_out; int32_t* d_ids; Bf16* d_x;
  CK(cudaMalloc(&d_qw, h_qw.size()));
  CK(cudaMalloc(&d_bs, h_bs.size()));
  CK(cudaMalloc(&d_ts, n_exp * sizeof(float)));
  CK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
  CK(cudaMalloc(&d_x, k * sizeof(Bf16)));
  CK(cudaMalloc(&d_out, top_k * n_out * sizeof(float)));
  CK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_ts, h_ts.data(), n_exp * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_x, h_x.data(), k * sizeof(Bf16), cudaMemcpyHostToDevice));
  const float ms = bench_ms(stream, 10, 100, [&] {
    launch_moe_nvfp4_grouped_gemv(d_qw, d_bs, d_ts, d_ids, d_x, d_out, top_k, n_out, k, stream);
  });
  std::vector<float> h_got(top_k * n_out), h_ref(top_k * 16), h_g16(top_k * 16);
  CK(cudaMemcpy(h_got.data(), d_out, top_k * n_out * sizeof(float), cudaMemcpyDeviceToHost));
  for (int s = 0; s < top_k; ++s) {
    const int eid = h_ids[s];
    for (int r = 0; r < 16; ++r) {
      double acc = 0.0;
      for (int j = 0; j < k; ++j) {
        const size_t wi = (static_cast<size_t>(eid) * n_out + r) * (k / 2) + (j / 2);
        const uint8_t nib = (j & 1) ? (h_qw[wi] >> 4) : (h_qw[wi] & 0xFu);
        float v = lut[nib & 7u];
        if (nib & 8u) v = -v;
        const float bs = static_cast<float>(h_bs[(static_cast<size_t>(eid) * n_out + r) * (k / 16) + j / 16]);
        acc += static_cast<double>(v * bs * h_ts[eid]) * __bfloat162float(h_x[j]);
      }
      h_ref[s * 16 + r] = static_cast<float>(acc);
      h_g16[s * 16 + r] = h_got[s * n_out + r];
    }
  }
  const auto pm = compare_f32(h_ref, h_g16);
  std::printf("NVFP4 Top-8 MoE Grouped GEMV [8 x %dx%d]: %.3f ms, cos=%.7f, max_abs=%.5f\n",
              n_out, k, ms, pm.cosine, pm.max_abs);
  if (pm.cosine < 0.99999) {
    std::fprintf(stderr, "FAIL MoE NVFP4 parity!\n");
    std::exit(2);
  }
  CK(cudaFree(d_qw)); CK(cudaFree(d_bs)); CK(cudaFree(d_ts));
  CK(cudaFree(d_ids)); CK(cudaFree(d_x)); CK(cudaFree(d_out));
}

void test_partial_persistent_megakernels(int sm_count, cudaStream_t stream) {
  std::printf("\n=== 6. Partial Persistent Megakernels (CUDA-Graph-Safe Grid Barrier, SM=%d) ===\n",
              sm_count);
  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  // 6a. Qwen3.8-27B W4A8-DP4A MLP: Multi-Launch (3 kernels) vs 1-Launch Partial Persistent Megakernel
  {
    const int H = 5120, I = 17408;
    std::vector<Bf16> h_wg(static_cast<size_t>(I) * H), h_wu(static_cast<size_t>(I) * H),
        h_wd(static_cast<size_t>(H) * I), h_x(H), h_hid(H);
    for (auto& v : h_wg) v = __float2bfloat16(dist(rng) * 0.1f);
    for (auto& v : h_wu) v = __float2bfloat16(dist(rng) * 0.1f);
    for (auto& v : h_wd) v = __float2bfloat16(dist(rng) * 0.1f);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    for (auto& v : h_hid) v = __float2bfloat16(dist(rng) * 0.5f);

    Bf16 *d_wg, *d_wu, *d_wd, *d_sg, *d_su, *d_sd, *d_x, *d_act, *d_o, *d_h1, *d_h2;
    uint32_t *d_qwg, *d_qwu, *d_qwd;
    int8_t *d_xi8, *d_ai8;
    int32_t *d_xb, *d_ab;
    float *d_xs, *d_as, *d_part;
    int* d_ctrl;
    CK(cudaMalloc(&d_wg, h_wg.size() * 2)); CK(cudaMalloc(&d_wu, h_wu.size() * 2));
    CK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CK(cudaMalloc(&d_qwg, static_cast<size_t>(I) * (H / 8) * 4));
    CK(cudaMalloc(&d_qwu, static_cast<size_t>(I) * (H / 8) * 4));
    CK(cudaMalloc(&d_qwd, static_cast<size_t>(H) * (I / 8) * 4));
    CK(cudaMalloc(&d_sg, static_cast<size_t>(I) * (H / 128) * 2));
    CK(cudaMalloc(&d_su, static_cast<size_t>(I) * (H / 128) * 2));
    CK(cudaMalloc(&d_sd, static_cast<size_t>(H) * (I / 128) * 2));
    CK(cudaMalloc(&d_x, H * 2)); CK(cudaMalloc(&d_act, I * 2)); CK(cudaMalloc(&d_o, H * 2));
    CK(cudaMalloc(&d_h1, H * 2)); CK(cudaMalloc(&d_h2, H * 2));
    CK(cudaMalloc(&d_xi8, H)); CK(cudaMalloc(&d_ai8, I));
    CK(cudaMalloc(&d_xb, (H / 32) * 4)); CK(cudaMalloc(&d_ab, (I / 32) * 4));
    CK(cudaMalloc(&d_xs, 4)); CK(cudaMalloc(&d_as, 4));
    CK(cudaMalloc(&d_part, 8 * H * 4));
    CK(cudaMalloc(&d_ctrl, 3 * sizeof(int)));
    CK(cudaMemset(d_ctrl, 0, 3 * sizeof(int)));

    CK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), H * 2, cudaMemcpyHostToDevice));
    quantize_bf16_to_w4a8_dp4a(d_wg, d_qwg, d_sg, I, H, stream);
    quantize_bf16_to_w4a8_dp4a(d_wu, d_qwu, d_su, I, H, stream);
    quantize_bf16_to_w4a8_dp4a(d_wd, d_qwd, d_sd, H, I, stream);
    quantize_vec_bf16_to_i8(d_x, d_xi8, d_xb, d_xs, H, stream);
    CK(cudaStreamSynchronize(stream));

    // Parity: Multi-launch vs 1-launch megakernel on identical initial hidden=0.
    CK(cudaMemset(d_h1, 0, H * 2));
    CK(cudaMemset(d_h2, 0, H * 2));
    launch_gemv_w4a8_dp4a_swiglu_m1(d_qwg, d_sg, d_qwu, d_su, d_xi8, d_xb, d_xs, d_act, I, H, stream);
    quantize_vec_bf16_to_i8(d_act, d_ai8, d_ab, d_as, I, stream);
    launch_splitk_gemv_w4a8_dp4a(d_qwd, d_sd, d_ai8, d_ab, d_as, d_h1, d_part, H, I, 1, stream);

    launch_persistent_mlp_w4a8_dp4a_megakernel(
        d_qwg, d_sg, d_qwu, d_su, d_qwd, d_sd, d_xi8, d_xb, d_xs,
        d_act, d_ai8, d_ab, d_as, d_h2, d_ctrl, H, I, sm_count, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<Bf16> o1(H), o2(H);
    CK(cudaMemcpy(o1.data(), d_h1, H * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o2.data(), d_h2, H * 2, cudaMemcpyDeviceToHost));
    std::vector<float> f1(H), f2(H);
    for (int i = 0; i < H; ++i) { f1[i] = __bfloat162float(o1[i]); f2[i] = __bfloat162float(o2[i]); }
    const auto p = compare_f32(f1, f2);

    // Benchmark inside CUDA Graph (real production replay path!).
    cudaGraph_t g_multi = nullptr, g_mega = nullptr;
    cudaGraphExec_t e_multi = nullptr, e_mega = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_gemv_w4a8_dp4a_swiglu_m1(d_qwg, d_sg, d_qwu, d_su, d_xi8, d_xb, d_xs, d_act, I, H, stream);
    quantize_vec_bf16_to_i8(d_act, d_ai8, d_ab, d_as, I, stream);
    launch_splitk_gemv_w4a8_dp4a(d_qwd, d_sd, d_ai8, d_ab, d_as, d_h1, d_part, H, I, 1, stream);
    CK(cudaStreamEndCapture(stream, &g_multi));
    CK(cudaGraphInstantiate(&e_multi, g_multi, 0));

    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_persistent_mlp_w4a8_dp4a_megakernel(
        d_qwg, d_sg, d_qwu, d_su, d_qwd, d_sd, d_xi8, d_xb, d_xs,
        d_act, d_ai8, d_ab, d_as, d_h2, d_ctrl, H, I, sm_count, stream);
    CK(cudaStreamEndCapture(stream, &g_mega));
    CK(cudaGraphInstantiate(&e_mega, g_mega, 0));

    const float t_multi = bench_ms(stream, 10, 100, [&] { cudaGraphLaunch(e_multi, stream); });
    const float t_mega = bench_ms(stream, 10, 100, [&] { cudaGraphLaunch(e_mega, stream); });
    std::printf("W4A8 MLP [5120->17408->5120] CUDA-Graph | Multi(3-kern)=%.4fms | Persistent-Mega(1-kern)=%.4fms (%.2fx) | cos=%.7f\n",
                t_multi, t_mega, t_multi / t_mega, p.cosine);
    if (p.cosine < 0.99999) {
      std::fprintf(stderr, "FAIL persistent W4A8 MLP megakernel parity!\n");
      std::exit(2);
    }
    cudaGraphExecDestroy(e_multi); cudaGraphDestroy(g_multi);
    cudaGraphExecDestroy(e_mega); cudaGraphDestroy(g_mega);
    CK(cudaFree(d_wg)); CK(cudaFree(d_wu)); CK(cudaFree(d_wd));
    CK(cudaFree(d_qwg)); CK(cudaFree(d_qwu)); CK(cudaFree(d_qwd));
    CK(cudaFree(d_sg)); CK(cudaFree(d_su)); CK(cudaFree(d_sd));
    CK(cudaFree(d_x)); CK(cudaFree(d_act)); CK(cudaFree(d_o));
    CK(cudaFree(d_h1)); CK(cudaFree(d_h2));
    CK(cudaFree(d_xi8)); CK(cudaFree(d_ai8)); CK(cudaFree(d_xb)); CK(cudaFree(d_ab));
    CK(cudaFree(d_xs)); CK(cudaFree(d_as)); CK(cudaFree(d_part)); CK(cudaFree(d_ctrl));
  }

  // 6b. Inkling-2-Mini NVFP4 Top-8 MoE Partial Persistent Megakernel [2304 -> 8x1152 -> 2304]
  {
    const int n_exp = 16, top_k = 8, H = 2304, I = 1152;
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<uint8_t> h_qwg(static_cast<size_t>(n_exp) * I * (H / 2));
    std::vector<uint8_t> h_qwu(h_qwg.size()), h_qwd(static_cast<size_t>(n_exp) * H * (I / 2));
    std::vector<Fp8E4M3> h_bsg(static_cast<size_t>(n_exp) * I * (H / 16));
    std::vector<Fp8E4M3> h_bsu(h_bsg.size()), h_bsd(static_cast<size_t>(n_exp) * H * (I / 16));
    std::vector<float> h_tsg(n_exp, 0.25f), h_tsu(n_exp, 0.25f), h_tsd(n_exp, 0.25f);
    std::vector<int32_t> h_ids = {0, 2, 4, 6, 8, 10, 12, 14};
    std::vector<float> h_ew = {0.2f, 0.15f, 0.15f, 0.12f, 0.12f, 0.1f, 0.08f, 0.08f};
    std::vector<Bf16> h_x(H);
    for (auto& b : h_qwg) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : h_qwu) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : h_qwd) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& s : h_bsg) s = Fp8E4M3(0.5f);
    for (auto& s : h_bsu) s = Fp8E4M3(0.5f);
    for (auto& s : h_bsd) s = Fp8E4M3(0.5f);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng) * 0.2f);

    uint8_t *d_qwg, *d_qwu, *d_qwd;
    Fp8E4M3 *d_bsg, *d_bsu, *d_bsd;
    float *d_tsg, *d_tsu, *d_tsd, *d_ew;
    int32_t* d_ids;
    Bf16 *d_x, *d_act, *d_hid;
    int* d_bar;
    CK(cudaMalloc(&d_qwg, h_qwg.size())); CK(cudaMalloc(&d_qwu, h_qwu.size())); CK(cudaMalloc(&d_qwd, h_qwd.size()));
    CK(cudaMalloc(&d_bsg, h_bsg.size())); CK(cudaMalloc(&d_bsu, h_bsu.size())); CK(cudaMalloc(&d_bsd, h_bsd.size()));
    CK(cudaMalloc(&d_tsg, n_exp * 4)); CK(cudaMalloc(&d_tsu, n_exp * 4)); CK(cudaMalloc(&d_tsd, n_exp * 4));
    CK(cudaMalloc(&d_ids, top_k * 4)); CK(cudaMalloc(&d_ew, top_k * 4));
    CK(cudaMalloc(&d_x, H * 2)); CK(cudaMalloc(&d_act, top_k * I * 2)); CK(cudaMalloc(&d_hid, H * 2));
    CK(cudaMalloc(&d_bar, 2 * sizeof(int)));
    CK(cudaMemset(d_bar, 0, 2 * sizeof(int)));
    CK(cudaMemset(d_hid, 0, H * 2));
    CK(cudaMemcpy(d_qwg, h_qwg.data(), h_qwg.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qwu, h_qwu.data(), h_qwu.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qwd, h_qwd.data(), h_qwd.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bsg, h_bsg.data(), h_bsg.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bsu, h_bsu.data(), h_bsu.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bsd, h_bsd.data(), h_bsd.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tsg, h_tsg.data(), n_exp * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tsu, h_tsu.data(), n_exp * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tsd, h_tsd.data(), n_exp * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), top_k * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ew, h_ew.data(), top_k * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), H * 2, cudaMemcpyHostToDevice));

    launch_persistent_moe_nvfp4_megakernel(
        d_qwg, d_bsg, d_tsg, d_qwu, d_bsu, d_tsu, d_qwd, d_bsd, d_tsd,
        d_ids, d_ew, d_x, d_act, d_hid, d_bar, top_k, H, I, sm_count, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<Bf16> h_got_b(H);
    CK(cudaMemcpy(h_got_b.data(), d_hid, H * 2, cudaMemcpyDeviceToHost));
    // CPU reference on first 16 output rows.
    std::vector<float> cpu_act(top_k * I);
    for (int s = 0; s < top_k; ++s) {
      const int eid = h_ids[s];
      for (int r = 0; r < I; ++r) {
        double ag = 0.0, au = 0.0;
        for (int j = 0; j < H; ++j) {
          const size_t wi = (static_cast<size_t>(eid) * I + r) * (H / 2) + (j / 2);
          const uint8_t ng = (j & 1) ? (h_qwg[wi] >> 4) : (h_qwg[wi] & 0xFu);
          const uint8_t nu = (j & 1) ? (h_qwu[wi] >> 4) : (h_qwu[wi] & 0xFu);
          float vg = lut[ng & 7u] * ((ng & 8u) ? -1.0f : 1.0f);
          float vu = lut[nu & 7u] * ((nu & 8u) ? -1.0f : 1.0f);
          const float xv = __bfloat162float(h_x[j]);
          ag += static_cast<double>(vg * 0.5f * 0.25f) * xv;
          au += static_cast<double>(vu * 0.5f * 0.25f) * xv;
        }
        const float g = static_cast<float>(ag), u = static_cast<float>(au);
        cpu_act[s * I + r] = __bfloat162float(__float2bfloat16((g / (1.0f + std::exp(-g))) * u));
      }
    }
    std::vector<float> ref16(16), got16(16);
    for (int r = 0; r < 16; ++r) {
      double tot = 0.0;
      for (int s = 0; s < top_k; ++s) {
        const int eid = h_ids[s];
        double a = 0.0;
        for (int j = 0; j < I; ++j) {
          const size_t wi = (static_cast<size_t>(eid) * H + r) * (I / 2) + (j / 2);
          const uint8_t nd = (j & 1) ? (h_qwd[wi] >> 4) : (h_qwd[wi] & 0xFu);
          float vd = lut[nd & 7u] * ((nd & 8u) ? -1.0f : 1.0f);
          a += static_cast<double>(vd * 0.5f * 0.25f) * cpu_act[s * I + j];
        }
        tot += a * h_ew[s];
      }
      ref16[r] = static_cast<float>(tot);
      got16[r] = __bfloat162float(h_got_b[r]);
    }
    const auto pm = compare_f32(ref16, got16);
    cudaGraph_t g_moe = nullptr; cudaGraphExec_t e_moe = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_persistent_moe_nvfp4_megakernel(
        d_qwg, d_bsg, d_tsg, d_qwu, d_bsu, d_tsu, d_qwd, d_bsd, d_tsd,
        d_ids, d_ew, d_x, d_act, d_hid, d_bar, top_k, H, I, sm_count, stream);
    CK(cudaStreamEndCapture(stream, &g_moe));
    CK(cudaGraphInstantiate(&e_moe, g_moe, 0));
    const float t_moe = bench_ms(stream, 10, 100, [&] { cudaGraphLaunch(e_moe, stream); });
    std::printf("NVFP4 Top-8 MoE Partial Persistent Megakernel [2304->8x1152->2304] (1-kern CUDA-Graph): %.4f ms (%.0f GB/s eff), cos=%.6f\n",
                t_moe, (8.0 * (2.0 * I * H + H * I) * 0.5625) / (t_moe * 1e6), pm.cosine);
    if (pm.cosine < 0.9999) {
      std::fprintf(stderr, "FAIL persistent NVFP4 MoE megakernel parity!\n");
      std::exit(2);
    }
    cudaGraphExecDestroy(e_moe); cudaGraphDestroy(g_moe);
    CK(cudaFree(d_qwg)); CK(cudaFree(d_qwu)); CK(cudaFree(d_qwd));
    CK(cudaFree(d_bsg)); CK(cudaFree(d_bsu)); CK(cudaFree(d_bsd));
    CK(cudaFree(d_tsg)); CK(cudaFree(d_tsu)); CK(cudaFree(d_tsd));
    CK(cudaFree(d_ids)); CK(cudaFree(d_ew)); CK(cudaFree(d_x));
    CK(cudaFree(d_act)); CK(cudaFree(d_hid)); CK(cudaFree(d_bar));
  }
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major,
              prop.minor, prop.multiProcessorCount);
  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));
  test_gemv_suite(prop.multiProcessorCount, stream);
  test_nvfp4_suite(prop.multiProcessorCount, stream);
  test_streamk_and_fp8_suite(prop.multiProcessorCount, stream);
  test_fused_norm_and_moe_nvfp4(stream);
  test_partial_persistent_megakernels(prop.multiProcessorCount, stream);
  CK(cudaStreamDestroy(stream));
  std::printf("\nHOPPER_GEMM_ALL_PASS\n");
  return 0;
}
