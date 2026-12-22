// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA GPUDirect RDMA (RoCEv2 / InfiniBand) transport core.
//
// Registers GPU HBM device pointers directly as ibv_mr memory regions via
// nvidia_peermem (zero host DRAM bounce, zero silent fallback). Depends only
// on C++20 stdlib plus libibverbs + cudart when UMMINFER_WITH_GDR_RDMA is set,
// so native CUDA inference stages and standalone Hopper benchmarks link it
// without pulling control-plane dependencies.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(UMMINFER_WITH_GDR_RDMA)
#include <cuda_runtime_api.h>
#include <infiniband/verbs.h>
#endif

namespace umminfer::gdr {

class GdrError : public std::runtime_error {
 public:
  explicit GdrError(const std::string& what) : std::runtime_error(what) {}
};

// Configuration for a single RoCEv2 / InfiniBand GPUDirect RDMA channel.
struct GdrTransportConfig {
  std::string ib_dev = "mlx5_1";
  int ib_port = 1;
  int gid_index = 3;         // RoCEv2 IPv4-mapped GID index on ConnectX
  int cuda_device = 0;       // GPU with PIX PCIe affinity to ib_dev
  int traffic_class = -1;    // -1 = auto-detect from sysfs tc/1/traffic_class
  int hop_limit = 64;
  int sl = 0;
  int num_qps = 4;           // Striped RC QPs per channel (1..16)
  int max_wr = 512;          // Send/Recv WR depth per QP
  int max_sge = 4;
  int max_inline_data = 64;
  int min_rnr_timer = 12;
  int timeout = 14;
  int retry_cnt = 7;
  int rnr_retry = 7;
  int max_rd_atomic = 16;
  bool strict_device_memory = true;  // Reject non-device pointers in GDR MRs
};

// One contiguous chunk assigned to a specific QP during striped transfers.
struct GdrStripe {
  int qp_index = 0;
  size_t offset = 0;
  size_t length = 0;
};

// One scatter/gather element for multi-layer / paged KV-cache batch RDMA.
struct GdrBatchItem {
  uint64_t local_offset = 0;
  uint64_t remote_offset = 0;
  uint32_t length = 0;
};

// Out-of-band handshake descriptor exchanged between two RDMA peers before
// transitioning RC Queue Pairs INIT -> RTR -> RTS.
struct GdrEndpointInfo {
  std::array<uint8_t, 16> gid{};
  uint16_t lid = 0;
  uint32_t psn = 0;
  uint32_t mtu = 4096;
  int ib_port = 1;
  int gid_index = 3;
  int traffic_class = 0;
  std::vector<uint32_t> qp_nums;
  uint64_t remote_addr = 0;
  uint32_t rkey = 0;
  uint64_t buffer_bytes = 0;
};

// Validates transport parameters; throws GdrError on invalid settings.
void validate_gdr_config(const GdrTransportConfig& cfg);

// Splits a payload across up to `num_qps` stripes aligned to `align_bytes`
// (default 4096 = RoCEv2 MTU) when payload >= min_stripe_bytes.
std::vector<GdrStripe> plan_gdr_stripes(size_t total_bytes, int num_qps,
                                        size_t min_stripe_bytes = 65536,
                                        size_t align_bytes = 4096);

// Formats a 16-byte IB/RoCE GID as standard IPv6 hex (or IPv4-mapped).
std::string format_gid(const std::array<uint8_t, 16>& gid);

// Reads /sys/module/nvidia_peermem/refcnt (-1 if unavailable).
int64_t read_peermem_refcnt();

// Reads /sys/class/infiniband/<ib_dev>/tc/1/traffic_class (-1 if unavailable).
int detect_sysfs_traffic_class(const std::string& ib_dev);

// Returns true when built with UMMINFER_WITH_GDR_RDMA.
bool gdr_compiled_in();

#if defined(UMMINFER_WITH_GDR_RDMA)

// Non-owning RDMA memory registration over an existing GPU HBM buffer
// (e.g., an active DeepSeek-V4.1 or Inkling-2 KV-cache slab).
class GdrRegisteredRegion {
 public:
  GdrRegisteredRegion(ibv_pd* pd, void* ptr, size_t bytes, int cuda_device,
                      bool strict_device_memory = true);
  ~GdrRegisteredRegion();

  GdrRegisteredRegion(const GdrRegisteredRegion&) = delete;
  GdrRegisteredRegion& operator=(const GdrRegisteredRegion&) = delete;
  GdrRegisteredRegion(GdrRegisteredRegion&& other) noexcept;
  GdrRegisteredRegion& operator=(GdrRegisteredRegion&& other) noexcept;

  void* ptr() const { return ptr_; }
  uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr_); }
  size_t size() const { return size_; }
  uint32_t lkey() const { return mr_ ? mr_->lkey : 0; }
  uint32_t rkey() const { return mr_ ? mr_->rkey : 0; }
  int cuda_device() const { return cuda_device_; }
  bool is_device_memory() const { return is_device_memory_; }

 private:
  void release() noexcept;

  void* ptr_ = nullptr;
  size_t size_ = 0;
  int cuda_device_ = -1;
  bool is_device_memory_ = false;
  ibv_mr* mr_ = nullptr;
};

// Owns a GPU HBM3 allocation (cudaMalloc) + direct nvidia_peermem ibv_mr.
class GdrDeviceBuffer {
 public:
  GdrDeviceBuffer(ibv_pd* pd, size_t bytes, int cuda_device);
  ~GdrDeviceBuffer();

  GdrDeviceBuffer(const GdrDeviceBuffer&) = delete;
  GdrDeviceBuffer& operator=(const GdrDeviceBuffer&) = delete;
  GdrDeviceBuffer(GdrDeviceBuffer&& other) noexcept;
  GdrDeviceBuffer& operator=(GdrDeviceBuffer&& other) noexcept;

  void* device_ptr() const { return ptr_; }
  uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr_); }
  size_t size() const { return size_; }
  uint32_t lkey() const { return mr_ ? mr_->lkey : 0; }
  uint32_t rkey() const { return mr_ ? mr_->rkey : 0; }
  int cuda_device() const { return cuda_device_; }

 private:
  void release() noexcept;

  void* ptr_ = nullptr;
  size_t size_ = 0;
  int cuda_device_ = -1;
  ibv_mr* mr_ = nullptr;
};

// Owns a pinned host buffer (cudaMallocHost) + ibv_mr for apples-to-apples
// Host-Staged RDMA baseline measurements.
class GdrHostBuffer {
 public:
  GdrHostBuffer(ibv_pd* pd, size_t bytes);
  ~GdrHostBuffer();

  GdrHostBuffer(const GdrHostBuffer&) = delete;
  GdrHostBuffer& operator=(const GdrHostBuffer&) = delete;

  void* host_ptr() const { return ptr_; }
  uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr_); }
  size_t size() const { return size_; }
  uint32_t lkey() const { return mr_ ? mr_->lkey : 0; }
  uint32_t rkey() const { return mr_ ? mr_->rkey : 0; }

 private:
  void* ptr_ = nullptr;
  size_t size_ = 0;
  ibv_mr* mr_ = nullptr;
};

// Pure C++/CUDA RoCEv2/IB Reliable-Connected (RC) GPUDirect RDMA channel.
class GdrRdmaChannel {
 public:
  explicit GdrRdmaChannel(GdrTransportConfig cfg);
  ~GdrRdmaChannel();

  GdrRdmaChannel(const GdrRdmaChannel&) = delete;
  GdrRdmaChannel& operator=(const GdrRdmaChannel&) = delete;

  const GdrTransportConfig& config() const { return cfg_; }
  ibv_pd* pd() const { return pd_; }
  int effective_traffic_class() const { return effective_tclass_; }
  uint32_t active_mtu_bytes() const { return active_mtu_bytes_; }
  int num_qps() const { return static_cast<int>(qps_.size()); }

  // Builds local endpoint info (optionally embedding an exposed GPU MR).
  GdrEndpointInfo local_endpoint(uint64_t mr_addr = 0, uint32_t mr_rkey = 0,
                                 uint64_t mr_bytes = 0) const;

  // Transitions all local QPs INIT -> RTR -> RTS targeting `remote`.
  void connect(const GdrEndpointInfo& remote);
  bool is_connected() const { return connected_; }

  // Allocates a GPU HBM buffer directly registered with this channel's PD.
  std::unique_ptr<GdrDeviceBuffer> alloc_device_buffer(size_t bytes) const;

  // Registers an existing GPU HBM pointer with this channel's PD (zero-copy).
  std::unique_ptr<GdrRegisteredRegion> register_device_memory(
      void* d_ptr, size_t bytes) const;

  // Allocates a pinned host buffer registered with this channel's PD.
  std::unique_ptr<GdrHostBuffer> alloc_host_buffer(size_t bytes) const;

  // Zero-copy one-sided RDMA WRITE from local MR -> remote MR.
  // `use_qps` clamps stripe count (0 = use all channel QPs).
  void rdma_write_sync(uint64_t local_addr, uint32_t lkey, uint64_t remote_addr,
                       uint32_t rkey, size_t bytes, int use_qps = 0,
                       size_t min_stripe_bytes = 65536);

  // Zero-copy RDMA WRITE WITH IMM on QP 0 (triggers receiver CQ notification).
  void rdma_write_with_imm_sync(uint64_t local_addr, uint32_t lkey,
                                uint64_t remote_addr, uint32_t rkey,
                                size_t bytes, uint32_t imm_data);

  // Zero-copy one-sided RDMA READ from remote MR -> local MR.
  void rdma_read_sync(uint64_t local_addr, uint32_t lkey, uint64_t remote_addr,
                      uint32_t rkey, size_t bytes, int use_qps = 0,
                      size_t min_stripe_bytes = 65536);

  // Pipelined batched scatter/gather RDMA WRITE (ideal for multi-layer KV).
  void rdma_write_batch_sync(uint64_t local_base, uint32_t lkey,
                             uint64_t remote_base, uint32_t rkey,
                             const std::vector<GdrBatchItem>& items,
                             int use_qps = 0);

  // Pipelined batched scatter/gather RDMA READ (ideal for disaggregated KV pull).
  void rdma_read_batch_sync(uint64_t local_base, uint32_t lkey,
                            uint64_t remote_base, uint32_t rkey,
                            const std::vector<GdrBatchItem>& items,
                            int use_qps = 0);

  // Posts one zero-byte receive WR on QP 0 to consume RDMA_WRITE_WITH_IMM.
  void post_recv_imm(uint64_t wr_id = 1);

  // Busy-polls recv CQ until one RDMA_WRITE_WITH_IMM arrives and returns imm.
  uint32_t poll_recv_imm();

 private:
  void poll_send_completions(int expected);

  GdrTransportConfig cfg_;
  ibv_context* ctx_ = nullptr;
  ibv_pd* pd_ = nullptr;
  ibv_cq* send_cq_ = nullptr;
  ibv_cq* recv_cq_ = nullptr;
  std::vector<ibv_qp*> qps_;
  ibv_gid local_gid_{};
  uint16_t local_lid_ = 0;
  ibv_mtu active_mtu_ = IBV_MTU_4096;
  uint32_t active_mtu_bytes_ = 4096;
  uint32_t local_psn_ = 0;
  int effective_tclass_ = 0;
  bool connected_ = false;
};

#endif  // UMMINFER_WITH_GDR_RDMA

}  // namespace umminfer::gdr
