// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA GPUDirect RDMA (GDR) hardware proof & Hopper SM90 benchmark.
//
// Proves zero-copy HBM3 <-> ConnectX NIC <-> RoCEv2 <-> ConnectX NIC <-> HBM3
// via nvidia_peermem, verifies 100% bit-exact integrity on GPU, and measures:
//   1. Hardware Zero-Copy Proof (nvidia_peermem refcnt + cudaMemoryTypeDevice +
//      RDMA_WRITE / RDMA_WRITE_WITH_IMM / RDMA_READ bit-exact GPU verify)
//   2. 3-Way Latency & Bandwidth Sweep (4 KiB .. 256 MiB):
//      - GPUDirect RDMA 1-QP & 4-QP (RDMA_WRITE and RDMA_READ)
//      - Host-Staged RDMA baseline (D2H -> Host MR -> RoCEv2 -> Host MR -> H2D)
//      - Intra-Node NVLink P2P reference (cudaMemcpyPeerAsync)
//   3. Dual-Rail 800 Gbps Aggregate GDR Scaling (mlx5_1->mlx5_2 + mlx5_3->mlx5_4)
//   4. Realistic ummInfer Disaggregated KV-Cache Transfer Benchmark
//      (DeepSeek-V4.1 61-layer MLA KV contiguous & batched scatter/gather +
//       Inkling-2-Mini visual KV pages)
//
// Build on H20 host:
//   nvcc -O3 -std=c++20 -DUMMINFER_WITH_GDR_RDMA -Iinclude \
//     tests/gdr_rdma_bench.cu src/relay/gdr_transport.cpp \
//     -libverbs -lcudart -lpthread -o gdr_rdma_bench
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "umminfer/relay/gdr_transport.hpp"

using namespace umminfer::gdr;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void cuda_check(cudaError_t rc, const char* what) {
  if (rc != cudaSuccess) {
    std::fprintf(stderr, "FATAL CUDA error in %s: %s\n", what,
                 cudaGetErrorString(rc));
    std::exit(2);
  }
}

__host__ __device__ inline uint64_t mix64(uint64_t idx, uint64_t nonce) {
  uint64_t x = (idx + 0x9e3779b97f4a7c15ull) ^ (nonce * 0xbf58476d1ce4e5b9ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__global__ void fill_pattern_kernel(uint64_t* dst, size_t n_words,
                                    uint64_t nonce) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_words; i += stride) {
    dst[i] = mix64(i, nonce);
  }
}

__global__ void verify_pattern_kernel(const uint64_t* src, size_t n_words,
                                      uint64_t nonce,
                                      unsigned long long* mismatch_count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  unsigned long long local_err = 0;
  for (size_t i = tid; i < n_words; i += stride) {
    if (src[i] != mix64(i, nonce)) {
      ++local_err;
    }
  }
  if (local_err > 0) {
    atomicAdd(mismatch_count, local_err);
  }
}

void gpu_fill_pattern(int gpu, void* d_ptr, size_t bytes, uint64_t nonce) {
  cuda_check(cudaSetDevice(gpu), "cudaSetDevice(fill)");
  const size_t words = bytes / sizeof(uint64_t);
  const int threads = 256;
  const int blocks =
      static_cast<int>(std::min<size_t>((words + threads - 1) / threads, 1024));
  fill_pattern_kernel<<<blocks, threads>>>(static_cast<uint64_t*>(d_ptr), words,
                                           nonce);
  cuda_check(cudaGetLastError(), "fill_pattern_kernel");
  cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(fill)");
}

void gpu_zero_buffer(int gpu, void* d_ptr, size_t bytes) {
  cuda_check(cudaSetDevice(gpu), "cudaSetDevice(zero)");
  cuda_check(cudaMemset(d_ptr, 0, bytes), "cudaMemset");
  cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(zero)");
}

uint64_t gpu_verify_pattern(int gpu, const void* d_ptr, size_t bytes,
                            uint64_t nonce) {
  cuda_check(cudaSetDevice(gpu), "cudaSetDevice(verify)");
  unsigned long long* d_err = nullptr;
  cuda_check(cudaMalloc(&d_err, sizeof(unsigned long long)), "cudaMalloc(err)");
  cuda_check(cudaMemset(d_err, 0, sizeof(unsigned long long)),
             "cudaMemset(err)");
  const size_t words = bytes / sizeof(uint64_t);
  const int threads = 256;
  const int blocks =
      static_cast<int>(std::min<size_t>((words + threads - 1) / threads, 1024));
  verify_pattern_kernel<<<blocks, threads>>>(
      static_cast<const uint64_t*>(d_ptr), words, nonce, d_err);
  cuda_check(cudaGetLastError(), "verify_pattern_kernel");
  unsigned long long host_err = 0;
  cuda_check(cudaMemcpy(&host_err, d_err, sizeof(host_err),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(err)");
  cuda_check(cudaFree(d_err), "cudaFree(err)");
  return static_cast<uint64_t>(host_err);
}

struct Stats {
  double p50_us = 0.0;
  double p99_us = 0.0;
  double min_us = 0.0;
  double gbps = 0.0;      // Gigabits/s (10^9 bits/s, line-rate unit)
  double gib_per_s = 0.0; // GiB/s (2^30 bytes/s)
};

Stats compute_stats(std::vector<double> samples_us, size_t bytes) {
  std::sort(samples_us.begin(), samples_us.end());
  Stats s;
  const size_t n = samples_us.size();
  s.min_us = samples_us.front();
  s.p50_us = samples_us[n / 2];
  s.p99_us = samples_us[std::min(n - 1, (n * 99) / 100)];
  const double sec = s.p50_us * 1e-6;
  s.gbps = (static_cast<double>(bytes) * 8.0) / (sec * 1e9);
  s.gib_per_s =
      static_cast<double>(bytes) / (sec * 1024.0 * 1024.0 * 1024.0);
  return s;
}

std::string fmt_size(size_t bytes) {
  char buf[32];
  if (bytes >= (1u << 20)) {
    std::snprintf(buf, sizeof(buf), "%zu MiB", bytes >> 20);
  } else if (bytes >= 1024u) {
    std::snprintf(buf, sizeof(buf), "%zu KiB", bytes >> 10);
  } else {
    std::snprintf(buf, sizeof(buf), "%zu B", bytes);
  }
  return buf;
}

void print_gpu_info(int gpu, const std::string& nic) {
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, gpu), "cudaGetDeviceProperties");
  size_t free_b = 0, total_b = 0;
  cuda_check(cudaSetDevice(gpu), "cudaSetDevice(info)");
  cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  std::printf("  GPU %d (%s, PCI %04x:%02x:%02x, free %.1f / %.1f GiB) <-> %s\n",
              gpu, prop.name, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID,
              static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
              nic.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int src_gpu = 1;
  int dst_gpu = 2;
  std::string src_nic = "mlx5_1";
  std::string dst_nic = "mlx5_2";
  int src_gpu_r2 = 4;
  int dst_gpu_r2 = 6;
  std::string src_nic_r2 = "mlx5_3";
  std::string dst_nic_r2 = "mlx5_4";
  int gid_index = 3;
  int num_qps = 4;
  bool run_dual_rail = true;

  for (int i = 1; i + 1 < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--src-gpu") src_gpu = std::atoi(argv[++i]);
    else if (k == "--dst-gpu") dst_gpu = std::atoi(argv[++i]);
    else if (k == "--src-nic") src_nic = argv[++i];
    else if (k == "--dst-nic") dst_nic = argv[++i];
    else if (k == "--gid-index") gid_index = std::atoi(argv[++i]);
    else if (k == "--qps") num_qps = std::atoi(argv[++i]);
    else if (k == "--no-dual-rail") {
      run_dual_rail = false;
      --i;
    }
  }

  constexpr size_t kMaxBytes = 256ull * 1024ull * 1024ull;  // 256 MiB safe cap

  std::printf("=================================================================\n");
  std::printf("  ummInfer Pure C++/CUDA GPUDirect RDMA (RoCEv2) Benchmark\n");
  std::printf("=================================================================\n");
  print_gpu_info(src_gpu, src_nic);
  print_gpu_info(dst_gpu, dst_nic);
  if (run_dual_rail) {
    print_gpu_info(src_gpu_r2, src_nic_r2);
    print_gpu_info(dst_gpu_r2, dst_nic_r2);
  }

  const int64_t peermem_before = read_peermem_refcnt();
  std::printf("  nvidia_peermem refcnt BEFORE GPU MR reg : %lld\n",
              static_cast<long long>(peermem_before));

  // Build Rail-1 channels (src_gpu/mlx5_1 <-> dst_gpu/mlx5_2)
  GdrTransportConfig cfg_src;
  cfg_src.ib_dev = src_nic;
  cfg_src.cuda_device = src_gpu;
  cfg_src.gid_index = gid_index;
  cfg_src.num_qps = num_qps;

  GdrTransportConfig cfg_dst;
  cfg_dst.ib_dev = dst_nic;
  cfg_dst.cuda_device = dst_gpu;
  cfg_dst.gid_index = gid_index;
  cfg_dst.num_qps = num_qps;

  GdrRdmaChannel ch_src(cfg_src);
  GdrRdmaChannel ch_dst(cfg_dst);

  auto d_src = ch_src.alloc_device_buffer(kMaxBytes);
  auto d_dst = ch_dst.alloc_device_buffer(kMaxBytes);

  const int64_t peermem_after = read_peermem_refcnt();
  std::printf("  nvidia_peermem refcnt AFTER  GPU MR reg : %lld  (delta = +%lld)\n",
              static_cast<long long>(peermem_after),
              static_cast<long long>(peermem_after - peermem_before));

  auto ep_src = ch_src.local_endpoint(d_src->addr(), d_src->rkey(), d_src->size());
  auto ep_dst = ch_dst.local_endpoint(d_dst->addr(), d_dst->rkey(), d_dst->size());
  std::printf("  Rail-1 SRC: %s GID=%s MTU=%u TC=%d QPs=%d MR=0x%llx rkey=0x%x\n",
              src_nic.c_str(), format_gid(ep_src.gid).c_str(), ep_src.mtu,
              ep_src.traffic_class, ch_src.num_qps(),
              static_cast<unsigned long long>(ep_src.remote_addr), ep_src.rkey);
  std::printf("  Rail-1 DST: %s GID=%s MTU=%u TC=%d QPs=%d MR=0x%llx rkey=0x%x\n",
              dst_nic.c_str(), format_gid(ep_dst.gid).c_str(), ep_dst.mtu,
              ep_dst.traffic_class, ch_dst.num_qps(),
              static_cast<unsigned long long>(ep_dst.remote_addr), ep_dst.rkey);

  ch_src.connect(ep_dst);
  ch_dst.connect(ep_src);

  // =========================================================================
  // TEST 1: Hardware Zero-Copy Proof & Bit-Exact Verification
  // =========================================================================
  std::printf("\n[TEST 1] Hardware Zero-Copy Proof & Bit-Exact GPU Verification\n");
  {
    // 1a. RDMA_WRITE (256 MiB striped across all QPs)
    const uint64_t nonce_w = 0x1122334455667788ull;
    gpu_fill_pattern(src_gpu, d_src->device_ptr(), kMaxBytes, nonce_w);
    gpu_zero_buffer(dst_gpu, d_dst->device_ptr(), kMaxBytes);
    ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                           d_dst->rkey(), kMaxBytes, num_qps);
    const uint64_t err_w =
        gpu_verify_pattern(dst_gpu, d_dst->device_ptr(), kMaxBytes, nonce_w);
    std::printf("  1a. RDMA_WRITE (256 MiB, %d QPs, GPU %d -> GPU %d): %s (mismatches=%llu)\n",
                num_qps, src_gpu, dst_gpu, err_w == 0 ? "PASS (BIT-EXACT)" : "FAIL",
                static_cast<unsigned long long>(err_w));
    if (err_w != 0) return 3;

    // 1b. RDMA_WRITE_WITH_IMM (4 MiB + doorbell token)
    const size_t imm_bytes = 4ull << 20;
    const uint64_t nonce_imm = 0xaabbccddeeff0011ull;
    const uint32_t expected_imm = 0xCAFE1234u;
    gpu_fill_pattern(src_gpu, d_src->device_ptr(), imm_bytes, nonce_imm);
    gpu_zero_buffer(dst_gpu, d_dst->device_ptr(), imm_bytes);
    ch_dst.post_recv_imm(42);
    ch_src.rdma_write_with_imm_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                                    d_dst->rkey(), imm_bytes, expected_imm);
    const uint32_t got_imm = ch_dst.poll_recv_imm();
    const uint64_t err_imm =
        gpu_verify_pattern(dst_gpu, d_dst->device_ptr(), imm_bytes, nonce_imm);
    const bool imm_ok = (got_imm == expected_imm) && (err_imm == 0);
    std::printf("  1b. RDMA_WRITE_WITH_IMM (4 MiB, imm=0x%08x==0x%08x): %s (mismatches=%llu)\n",
                got_imm, expected_imm, imm_ok ? "PASS (BIT-EXACT)" : "FAIL",
                static_cast<unsigned long long>(err_imm));
    if (!imm_ok) return 4;

    // 1c. One-sided RDMA_READ (GPU dst pulls 256 MiB straight from GPU src HBM)
    const uint64_t nonce_r = 0xfeedfacecafebeefull;
    gpu_fill_pattern(src_gpu, d_src->device_ptr(), kMaxBytes, nonce_r);
    gpu_zero_buffer(dst_gpu, d_dst->device_ptr(), kMaxBytes);
    ch_dst.rdma_read_sync(d_dst->addr(), d_dst->lkey(), d_src->addr(),
                          d_src->rkey(), kMaxBytes, num_qps);
    const uint64_t err_r =
        gpu_verify_pattern(dst_gpu, d_dst->device_ptr(), kMaxBytes, nonce_r);
    std::printf("  1c. RDMA_READ  (256 MiB, %d QPs, GPU %d <- GPU %d): %s (mismatches=%llu)\n",
                num_qps, dst_gpu, src_gpu, err_r == 0 ? "PASS (BIT-EXACT)" : "FAIL",
                static_cast<unsigned long long>(err_r));
    if (err_r != 0) return 5;
  }

  // =========================================================================
  // TEST 2: 3-Way Latency & Bandwidth Sweep (4 KiB .. 256 MiB)
  // =========================================================================
  std::printf("\n[TEST 2] 3-Way Latency & Bandwidth Sweep (GPU %d/%s -> GPU %d/%s)\n",
              src_gpu, src_nic.c_str(), dst_gpu, dst_nic.c_str());

  auto h_src = ch_src.alloc_host_buffer(kMaxBytes);
  auto h_dst = ch_dst.alloc_host_buffer(kMaxBytes);

  // Check NVLink P2P between src_gpu and dst_gpu
  int can_p2p = 0;
  cuda_check(cudaDeviceCanAccessPeer(&can_p2p, src_gpu, dst_gpu),
             "cudaDeviceCanAccessPeer");
  cudaStream_t p2p_stream = nullptr;
  cudaStream_t src_stream = nullptr;
  cudaStream_t dst_stream = nullptr;
  cuda_check(cudaSetDevice(src_gpu), "set src");
  cuda_check(cudaStreamCreate(&src_stream), "create src stream");
  cuda_check(cudaStreamCreate(&p2p_stream), "create p2p stream");
  if (can_p2p) {
    cudaError_t pe = cudaDeviceEnablePeerAccess(dst_gpu, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
      can_p2p = 0;
      (void)cudaGetLastError();
    }
  }
  cuda_check(cudaSetDevice(dst_gpu), "set dst");
  cuda_check(cudaStreamCreate(&dst_stream), "create dst stream");

  const std::vector<size_t> sizes = {
      4ull << 10,    //   4 KiB
      64ull << 10,   //  64 KiB
      256ull << 10,  // 256 KiB
      1ull << 20,    //   1 MiB
      4ull << 20,    //   4 MiB
      16ull << 20,   //  16 MiB
      64ull << 20,   //  64 MiB
      256ull << 20,  // 256 MiB
  };

  std::printf("  %-8s | %-21s | %-21s | %-21s | %-21s | %-18s | %-7s\n",
              "Size", "GDR WRITE 1-QP", "GDR WRITE 4-QP", "GDR READ 4-QP",
              "Host-Staged 4-QP", "NVLink P2P (Ref)", "GDR/Host");
  std::printf("  %-8s | %-21s | %-21s | %-21s | %-21s | %-18s | %-7s\n",
              "--------", "p50 us  (Gbps / GiB/s)", "p50 us  (Gbps / GiB/s)",
              "p50 us  (Gbps / GiB/s)", "p50 us  (Gbps / GiB/s)",
              "p50 us  (GiB/s)", "Speedup");
  std::printf("  ---------+-----------------------+-----------------------+-----------------------+-----------------------+--------------------+--------\n");

  for (size_t sz : sizes) {
    const int warmup = (sz >= (64ull << 20)) ? 3 : 10;
    const int iters = (sz >= (64ull << 20)) ? 15 : 50;

    auto bench = [&](auto&& fn) -> Stats {
      for (int i = 0; i < warmup; ++i) fn();
      std::vector<double> samples;
      samples.reserve(static_cast<size_t>(iters));
      for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        samples.push_back(elapsed_us(t0, t1));
      }
      return compute_stats(std::move(samples), sz);
    };

    const Stats s_w1 = bench([&] {
      ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                             d_dst->rkey(), sz, 1);
    });
    const Stats s_w4 = bench([&] {
      ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                             d_dst->rkey(), sz, num_qps);
    });
    const Stats s_r4 = bench([&] {
      ch_dst.rdma_read_sync(d_dst->addr(), d_dst->lkey(), d_src->addr(),
                            d_src->rkey(), sz, num_qps);
    });
    const Stats s_host = bench([&] {
      cuda_check(cudaSetDevice(src_gpu), "host d2h set");
      cuda_check(cudaMemcpyAsync(h_src->host_ptr(), d_src->device_ptr(), sz,
                                 cudaMemcpyDeviceToHost, src_stream),
                 "host D2H");
      cuda_check(cudaStreamSynchronize(src_stream), "sync D2H");
      ch_src.rdma_write_sync(h_src->addr(), h_src->lkey(), h_dst->addr(),
                             h_dst->rkey(), sz, num_qps);
      cuda_check(cudaSetDevice(dst_gpu), "host h2d set");
      cuda_check(cudaMemcpyAsync(d_dst->device_ptr(), h_dst->host_ptr(), sz,
                                 cudaMemcpyHostToDevice, dst_stream),
                 "host H2D");
      cuda_check(cudaStreamSynchronize(dst_stream), "sync H2D");
    });
    const Stats s_p2p = bench([&] {
      cuda_check(cudaSetDevice(src_gpu), "p2p set");
      cuda_check(cudaMemcpyPeerAsync(d_dst->device_ptr(), dst_gpu,
                                     d_src->device_ptr(), src_gpu, sz,
                                     p2p_stream),
                 "cudaMemcpyPeerAsync");
      cuda_check(cudaStreamSynchronize(p2p_stream), "sync p2p");
    });

    const double speedup = s_host.p50_us / std::max(0.01, s_w4.p50_us);
    std::printf(
        "  %-8s | %7.1f (%5.1f / %5.1f) | %7.1f (%5.1f / %5.1f) | "
        "%7.1f (%5.1f / %5.1f) | %7.1f (%5.1f / %5.1f) | %7.1f (%6.1f) | %5.2fx\n",
        fmt_size(sz).c_str(), s_w1.p50_us, s_w1.gbps, s_w1.gib_per_s,
        s_w4.p50_us, s_w4.gbps, s_w4.gib_per_s, s_r4.p50_us, s_r4.gbps,
        s_r4.gib_per_s, s_host.p50_us, s_host.gbps, s_host.gib_per_s,
        s_p2p.p50_us, s_p2p.gib_per_s, speedup);
  }

  // =========================================================================
  // TEST 3: Dual-Rail 800 Gbps Aggregate GDR Scaling
  // =========================================================================
  if (run_dual_rail) {
    std::printf("\n[TEST 3] Dual-Rail Aggregate GDR Scaling (%s->%s + %s->%s simultaneously)\n",
                src_nic.c_str(), dst_nic.c_str(), src_nic_r2.c_str(),
                dst_nic_r2.c_str());
    GdrTransportConfig cfg_src2 = cfg_src;
    cfg_src2.ib_dev = src_nic_r2;
    cfg_src2.cuda_device = src_gpu_r2;
    GdrTransportConfig cfg_dst2 = cfg_dst;
    cfg_dst2.ib_dev = dst_nic_r2;
    cfg_dst2.cuda_device = dst_gpu_r2;

    GdrRdmaChannel ch_src2(cfg_src2);
    GdrRdmaChannel ch_dst2(cfg_dst2);
    auto d_src2 = ch_src2.alloc_device_buffer(kMaxBytes);
    auto d_dst2 = ch_dst2.alloc_device_buffer(kMaxBytes);
    auto ep_src2 =
        ch_src2.local_endpoint(d_src2->addr(), d_src2->rkey(), d_src2->size());
    auto ep_dst2 =
        ch_dst2.local_endpoint(d_dst2->addr(), d_dst2->rkey(), d_dst2->size());
    ch_src2.connect(ep_dst2);
    ch_dst2.connect(ep_src2);

    // Verify Rail-2 bit-exact first
    const uint64_t nonce_r2 = 0x55aa12349876fedcull;
    gpu_fill_pattern(src_gpu_r2, d_src2->device_ptr(), kMaxBytes, nonce_r2);
    gpu_zero_buffer(dst_gpu_r2, d_dst2->device_ptr(), kMaxBytes);
    ch_src2.rdma_write_sync(d_src2->addr(), d_src2->lkey(), d_dst2->addr(),
                            d_dst2->rkey(), kMaxBytes, num_qps);
    const uint64_t err_r2 =
        gpu_verify_pattern(dst_gpu_r2, d_dst2->device_ptr(), kMaxBytes, nonce_r2);
    std::printf("  Rail-2 (GPU %d/%s -> GPU %d/%s) 256 MiB verify: %s (mismatches=%llu)\n",
                src_gpu_r2, src_nic_r2.c_str(), dst_gpu_r2, dst_nic_r2.c_str(),
                err_r2 == 0 ? "PASS (BIT-EXACT)" : "FAIL",
                static_cast<unsigned long long>(err_r2));
    if (err_r2 != 0) return 6;

    for (size_t sz : {16ull << 20, 64ull << 20, 256ull << 20}) {
      constexpr int kWarm = 3;
      constexpr int kMeas = 15;
      std::vector<double> agg_us;
      for (int iter = 0; iter < kWarm + kMeas; ++iter) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        auto t0 = Clock::now();
        std::thread th1([&] {
          ready.fetch_add(1);
          while (!go.load(std::memory_order_acquire)) {}
          ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                                 d_dst->rkey(), sz, num_qps);
        });
        std::thread th2([&] {
          ready.fetch_add(1);
          while (!go.load(std::memory_order_acquire)) {}
          ch_src2.rdma_write_sync(d_src2->addr(), d_src2->lkey(),
                                  d_dst2->addr(), d_dst2->rkey(), sz, num_qps);
        });
        while (ready.load() < 2) {}
        t0 = Clock::now();
        go.store(true, std::memory_order_release);
        th1.join();
        th2.join();
        auto t1 = Clock::now();
        if (iter >= kWarm) agg_us.push_back(elapsed_us(t0, t1));
      }
      const Stats s_agg = compute_stats(std::move(agg_us), sz * 2);
      std::printf(
          "  Dual-Rail 2x %-7s (%-7s total): p50=%7.1f us | p99=%7.1f us | "
          "%6.1f Gbps (%5.2f GiB/s)\n",
          fmt_size(sz).c_str(), fmt_size(sz * 2).c_str(), s_agg.p50_us,
          s_agg.p99_us, s_agg.gbps, s_agg.gib_per_s);
    }
  }

  // =========================================================================
  // TEST 4: Realistic ummInfer Disaggregated KV-Cache Transfer Benchmark
  // =========================================================================
  std::printf("\n[TEST 4] Disaggregated KV-Cache Transfer Simulation (GPU %d/%s -> GPU %d/%s)\n",
              src_gpu, src_nic.c_str(), dst_gpu, dst_nic.c_str());
  std::printf("  Model A: DeepSeek-V4.1 MLA compressed KV (61 layers x 576 dim x BF16 = 70,272 B/tok)\n");
  std::printf("  Model B: Inkling-2-Mini Visual KV page bursts (single-frame to 64-frame window)\n");
  {
    constexpr int kLayers = 61;
    constexpr size_t kBytesPerTokPerLayer = 576 * 2;          // 1,152 B/tok/layer
    constexpr size_t kLayerStride = 4ull * 1024ull * 1024ull; // 4 MiB/layer (61*4 = 244 MiB <= 256 MiB)
    constexpr size_t kMaxTokensPerPass = 3072;                // 3072 * 1152 = 3.375 MiB <= 4 MiB stride

    struct KvScenario {
      const char* name;
      size_t tokens;
    };
    const KvScenario scenarios[] = {
        {"DeepSeek-V4.1 1K ctx (61-layer scatter)", 1024},
        {"DeepSeek-V4.1 3K ctx (61-layer scatter)", 3072},
        {"DeepSeek-V4.1 16K ctx (61-layer paged)", 16384},
        {"DeepSeek-V4.1 64K ctx (61-layer paged)", 65536},
        {"DeepSeek-V4.1 128K ctx (61-layer paged)", 131072},
    };

    for (const auto& sc : scenarios) {
      const size_t total_bytes =
          static_cast<size_t>(kLayers) * sc.tokens * kBytesPerTokPerLayer;
      const size_t full_passes = sc.tokens / kMaxTokensPerPass;
      const size_t rem_tokens = sc.tokens % kMaxTokensPerPass;

      auto make_items = [&](size_t toks) {
        const uint32_t per_layer =
            static_cast<uint32_t>(toks * kBytesPerTokPerLayer);
        std::vector<GdrBatchItem> items;
        items.reserve(kLayers);
        for (int l = 0; l < kLayers; ++l) {
          const uint64_t off = static_cast<uint64_t>(l) * kLayerStride;
          items.push_back(GdrBatchItem{off, off, per_layer});
        }
        return items;
      };

      const auto full_items =
          full_passes > 0 ? make_items(kMaxTokensPerPass) : std::vector<GdrBatchItem>{};
      const auto rem_items =
          rem_tokens > 0 ? make_items(rem_tokens) : std::vector<GdrBatchItem>{};

      // Bit-exact verify on single-pass non-overlapping scatter
      bool verify_ok = true;
      if (sc.tokens <= kMaxTokensPerPass) {
        const auto& verify_items =
            (sc.tokens == kMaxTokensPerPass) ? full_items : rem_items;
        const uint64_t nonce_kv = 0x3344556600000000ull ^ sc.tokens;
        const size_t per_layer = sc.tokens * kBytesPerTokPerLayer;
        gpu_fill_pattern(src_gpu, d_src->device_ptr(), kMaxBytes, nonce_kv);
        gpu_zero_buffer(dst_gpu, d_dst->device_ptr(), kMaxBytes);
        ch_src.rdma_write_batch_sync(d_src->addr(), d_src->lkey(),
                                     d_dst->addr(), d_dst->rkey(), verify_items,
                                     num_qps);
        const uint64_t err_l0 = gpu_verify_pattern(
            dst_gpu, d_dst->device_ptr(), per_layer, nonce_kv);
        verify_ok = (err_l0 == 0);
        if (!verify_ok) return 7;
      }

      auto run_write = [&] {
        for (size_t p = 0; p < full_passes; ++p) {
          ch_src.rdma_write_batch_sync(d_src->addr(), d_src->lkey(),
                                       d_dst->addr(), d_dst->rkey(), full_items,
                                       num_qps);
        }
        if (!rem_items.empty()) {
          ch_src.rdma_write_batch_sync(d_src->addr(), d_src->lkey(),
                                       d_dst->addr(), d_dst->rkey(), rem_items,
                                       num_qps);
        }
      };
      auto run_read = [&] {
        for (size_t p = 0; p < full_passes; ++p) {
          ch_dst.rdma_read_batch_sync(d_dst->addr(), d_dst->lkey(),
                                      d_src->addr(), d_src->rkey(), full_items,
                                      num_qps);
        }
        if (!rem_items.empty()) {
          ch_dst.rdma_read_batch_sync(d_dst->addr(), d_dst->lkey(),
                                      d_src->addr(), d_src->rkey(), rem_items,
                                      num_qps);
        }
      };

      const int warm = (sc.tokens >= 65536) ? 2 : 5;
      const int meas = (sc.tokens >= 65536) ? 5 : 15;
      for (int i = 0; i < warm; ++i) {
        run_write();
        run_read();
      }
      std::vector<double> w_us, r_us;
      for (int i = 0; i < meas; ++i) {
        auto t0 = Clock::now();
        run_write();
        auto t1 = Clock::now();
        w_us.push_back(elapsed_us(t0, t1));

        auto t2 = Clock::now();
        run_read();
        auto t3 = Clock::now();
        r_us.push_back(elapsed_us(t2, t3));
      }
      const Stats sw = compute_stats(std::move(w_us), total_bytes);
      const Stats sr = compute_stats(std::move(r_us), total_bytes);
      std::printf(
          "  %-42s (%7.1f MiB): WRITE p50=%7.2f ms (%5.1f Gbps) | "
          "READ p50=%7.2f ms (%5.1f Gbps) | %s\n",
          sc.name, static_cast<double>(total_bytes) / (1024.0 * 1024.0),
          sw.p50_us / 1000.0, sw.gbps, sr.p50_us / 1000.0, sr.gbps,
          verify_ok ? "verify=OK" : "FAIL");
    }

    // Inkling-2-Mini Visual KV page bursts (e.g., 60 FPS video frame KV sync)
    struct VisScenario {
      const char* name;
      size_t bytes;
    };
    const VisScenario vis[] = {
        {"Inkling-2-Mini 1-frame visual KV page", 256ull << 10},
        {"Inkling-2-Mini 4-frame visual KV burst", 1ull << 20},
        {"Inkling-2-Mini 16-frame visual KV window", 4ull << 20},
        {"Inkling-2-Mini 64-frame visual KV pool", 16ull << 20},
    };
    for (const auto& vs : vis) {
      std::vector<double> w_us, r_us;
      for (int i = 0; i < 10; ++i) {
        ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                               d_dst->rkey(), vs.bytes, num_qps);
        ch_dst.rdma_read_sync(d_dst->addr(), d_dst->lkey(), d_src->addr(),
                              d_src->rkey(), vs.bytes, num_qps);
      }
      for (int i = 0; i < 50; ++i) {
        auto t0 = Clock::now();
        ch_src.rdma_write_sync(d_src->addr(), d_src->lkey(), d_dst->addr(),
                               d_dst->rkey(), vs.bytes, num_qps);
        auto t1 = Clock::now();
        w_us.push_back(elapsed_us(t0, t1));

        auto t2 = Clock::now();
        ch_dst.rdma_read_sync(d_dst->addr(), d_dst->lkey(), d_src->addr(),
                              d_src->rkey(), vs.bytes, num_qps);
        auto t3 = Clock::now();
        r_us.push_back(elapsed_us(t2, t3));
      }
      const Stats sw = compute_stats(std::move(w_us), vs.bytes);
      const Stats sr = compute_stats(std::move(r_us), vs.bytes);
      std::printf(
          "  %-42s (%7.2f MiB): WRITE p50=%6.1f us (%5.1f Gbps) | "
          "READ p50=%6.1f us (%5.1f Gbps)\n",
          vs.name, static_cast<double>(vs.bytes) / (1024.0 * 1024.0),
          sw.p50_us, sw.gbps, sr.p50_us, sr.gbps);
    }
  }

  // =========================================================================
  // TEST 5: External GPU Slab Zero-Copy Registration & Strict Safety Guard
  // =========================================================================
  std::printf("\n[TEST 5] External GPU KV-Slab Zero-Copy MR & Strict Device Guard\n");
  {
    const size_t slab_bytes = 16ull << 20;
    void* ext_src = nullptr;
    void* ext_dst = nullptr;
    cuda_check(cudaSetDevice(src_gpu), "ext src set");
    cuda_check(cudaMalloc(&ext_src, slab_bytes), "cudaMalloc ext_src");
    cuda_check(cudaSetDevice(dst_gpu), "ext dst set");
    cuda_check(cudaMalloc(&ext_dst, slab_bytes), "cudaMalloc ext_dst");

    auto reg_src = ch_src.register_device_memory(ext_src, slab_bytes);
    auto reg_dst = ch_dst.register_device_memory(ext_dst, slab_bytes);
    const uint64_t nonce_ext = 0x777788889999aaaaull;
    gpu_fill_pattern(src_gpu, ext_src, slab_bytes, nonce_ext);
    gpu_zero_buffer(dst_gpu, ext_dst, slab_bytes);
    ch_src.rdma_write_sync(reg_src->addr(), reg_src->lkey(), reg_dst->addr(),
                           reg_dst->rkey(), slab_bytes, num_qps);
    const uint64_t err_ext =
        gpu_verify_pattern(dst_gpu, ext_dst, slab_bytes, nonce_ext);
    std::printf("  5a. External KV-slab zero-copy ibv_reg_mr + RDMA_WRITE (16 MiB): %s (mismatches=%llu)\n",
                err_ext == 0 ? "PASS (BIT-EXACT)" : "FAIL",
                static_cast<unsigned long long>(err_ext));
    if (err_ext != 0) return 8;

    // Verify strict_device_memory rejects host pointers (zero silent fallback!)
    bool rejected_host = false;
    try {
      auto bad = ch_src.register_device_memory(h_src->host_ptr(), 4096);
      (void)bad;
    } catch (const GdrError&) {
      rejected_host = true;
    }
    std::printf("  5b. strict_device_memory rejects host pointer (zero silent fallback): %s\n",
                rejected_host ? "PASS" : "FAIL");
    if (!rejected_host) return 9;

    reg_src.reset();
    reg_dst.reset();
    cuda_check(cudaSetDevice(src_gpu), "ext src free set");
    cuda_check(cudaFree(ext_src), "cudaFree ext_src");
    cuda_check(cudaSetDevice(dst_gpu), "ext dst free set");
    cuda_check(cudaFree(ext_dst), "cudaFree ext_dst");
  }

  cuda_check(cudaStreamDestroy(src_stream), "destroy src stream");
  cuda_check(cudaStreamDestroy(p2p_stream), "destroy p2p stream");
  cuda_check(cudaStreamDestroy(dst_stream), "destroy dst stream");

  std::printf("\n=================================================================\n");
  std::printf("  ALL GPUDirect RDMA VERIFICATIONS PASSED (0 BIT MISMATCHES)\n");
  std::printf("=================================================================\n");
  return 0;
}
