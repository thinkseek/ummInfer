// SPDX-License-Identifier: Apache-2.0
// NVSwitch P2P symmetric Tensor-Parallel group & Lamport mailbox lifecycle
// for DeepSeek-V4.1 TP=1/2/4 on Hopper SM90 (mirrors inkling2_tp.cuh).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/dsv41_kernel_types.hpp"
#include "kernels/dsv41_mhc_ar_sm90.cuh"

namespace umminfer::deepseek_v41 {

namespace kernels = umminfer::dsv41::kernels;

namespace tp_detail {
inline void check_cuda(cudaError_t err, const char* expr, const char* file,
                       int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error (") + expr + ") at " +
                             file + ":" + std::to_string(line) + ": " +
                             cudaGetErrorString(err));
  }
}
}  // namespace tp_detail

struct Dsv41TpGroup {
  int world = 1;
  int dev_id[kernels::kMaxTpWorld] = {0, 1, 2, 3};
  kernels::LamportRankMailbox mbox[kernels::kMaxTpWorld]{};

  void init(const std::vector<int>& gpus, int lamport_cap_m, int hidden) {
    world = static_cast<int>(gpus.size());
    if (world < 1 || world > kernels::kMaxTpWorld) {
      throw std::invalid_argument("dsv41 TP requires 1..4 GPUs");
    }
    for (int r = 0; r < world; ++r) dev_id[r] = gpus[r];
    for (int r = 0; r < world; ++r) {
      tp_detail::check_cuda(cudaSetDevice(dev_id[r]), "cudaSetDevice", __FILE__,
                            __LINE__);
      for (int q = 0; q < world; ++q) {
        if (q == r) continue;
        int can = 0;
        tp_detail::check_cuda(cudaDeviceCanAccessPeer(&can, dev_id[r], dev_id[q]),
                              "cudaDeviceCanAccessPeer", __FILE__, __LINE__);
        if (!can) {
          throw std::runtime_error("dsv41 NVLink P2P unavailable between GPU " +
                                   std::to_string(dev_id[r]) + " and " +
                                   std::to_string(dev_id[q]));
        }
        cudaError_t e = cudaDeviceEnablePeerAccess(dev_id[q], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
          tp_detail::check_cuda(e, "cudaDeviceEnablePeerAccess", __FILE__,
                                __LINE__);
        }
      }
    }

    const size_t lam_elems = static_cast<size_t>(kernels::kLamportGens) *
                             world * lamport_cap_m * hidden;
    const size_t arg_slots = 2u * 8u * kernels::kMaxTpWorld;

    uint16_t* locals[kernels::kMaxTpWorld]{};
    uint64_t* akeys[kernels::kMaxTpWorld]{};
    uint32_t* atags[kernels::kMaxTpWorld]{};

    for (int r = 0; r < world; ++r) {
      tp_detail::check_cuda(cudaSetDevice(dev_id[r]), "cudaSetDevice", __FILE__,
                            __LINE__);
      tp_detail::check_cuda(cudaMalloc(&locals[r], lam_elems * sizeof(uint16_t)),
                            "cudaMalloc(lamport)", __FILE__, __LINE__);
      tp_detail::check_cuda(
          cudaMalloc(&mbox[r].stage_state, 2 * sizeof(uint32_t)),
          "cudaMalloc(stage_state)", __FILE__, __LINE__);
      tp_detail::check_cuda(cudaMalloc(&akeys[r], arg_slots * sizeof(uint64_t)),
                            "cudaMalloc(arg_keys)", __FILE__, __LINE__);
      tp_detail::check_cuda(cudaMalloc(&atags[r], arg_slots * sizeof(uint32_t)),
                            "cudaMalloc(arg_tags)", __FILE__, __LINE__);
      tp_detail::check_cuda(cudaMalloc(&mbox[r].arg_epoch, 8 * sizeof(uint32_t)),
                            "cudaMalloc(arg_epoch)", __FILE__, __LINE__);
      tp_detail::check_cuda(cudaMemset(akeys[r], 0, arg_slots * sizeof(uint64_t)),
                            "cudaMemset(arg_keys)", __FILE__, __LINE__);
      tp_detail::check_cuda(cudaMemset(atags[r], 0, arg_slots * sizeof(uint32_t)),
                            "cudaMemset(arg_tags)", __FILE__, __LINE__);
      tp_detail::check_cuda(
          cudaMemset(mbox[r].arg_epoch, 0, 8 * sizeof(uint32_t)),
          "cudaMemset(arg_epoch)", __FILE__, __LINE__);
    }
    for (int r = 0; r < world; ++r) {
      mbox[r].local = locals[r];
      mbox[r].mcast = nullptr;  // P2P unicast peers[] over NVSwitch
      mbox[r].tp_world = world;
      mbox[r].tp_rank = r;
      mbox[r].capacity_m = lamport_cap_m;
      for (int q = 0; q < world; ++q) {
        mbox[r].peers[q] = locals[q];
        mbox[r].arg_keys[q] = akeys[q];
        mbox[r].arg_tags[q] = atags[q];
      }
      tp_detail::check_cuda(cudaSetDevice(dev_id[r]), "cudaSetDevice", __FILE__,
                            __LINE__);
      kernels::launch_dsv41_lamport_init(mbox[r], nullptr);
      tp_detail::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize",
                            __FILE__, __LINE__);
    }
  }

  void destroy() noexcept {
    for (int r = 0; r < world; ++r) {
      cudaSetDevice(dev_id[r]);
      if (mbox[r].local) cudaFree(mbox[r].local);
      if (mbox[r].stage_state) cudaFree(mbox[r].stage_state);
      if (mbox[r].arg_keys[r]) cudaFree(mbox[r].arg_keys[r]);
      if (mbox[r].arg_tags[r]) cudaFree(mbox[r].arg_tags[r]);
      if (mbox[r].arg_epoch) cudaFree(mbox[r].arg_epoch);
      mbox[r] = kernels::LamportRankMailbox{};
    }
    world = 0;
  }
};

}  // namespace umminfer::deepseek_v41
