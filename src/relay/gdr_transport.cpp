// SPDX-License-Identifier: Apache-2.0
#include "umminfer/relay/gdr_transport.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace umminfer::gdr {

void validate_gdr_config(const GdrTransportConfig& cfg) {
  if (cfg.ib_dev.empty()) {
    throw GdrError("gdr_rdma: ib_dev must not be empty");
  }
  if (cfg.ib_port < 1 || cfg.ib_port > 255) {
    throw GdrError("gdr_rdma: ib_port must be in [1, 255]");
  }
  if (cfg.gid_index < 0 || cfg.gid_index > 255) {
    throw GdrError("gdr_rdma: gid_index must be in [0, 255]");
  }
  if (cfg.cuda_device < 0) {
    throw GdrError("gdr_rdma: cuda_device must be >= 0");
  }
  if (cfg.traffic_class < -1 || cfg.traffic_class > 255) {
    throw GdrError("gdr_rdma: traffic_class must be -1 (auto) or in [0, 255]");
  }
  if (cfg.hop_limit < 0 || cfg.hop_limit > 255) {
    throw GdrError("gdr_rdma: hop_limit must be in [0, 255]");
  }
  if (cfg.sl < 0 || cfg.sl > 15) {
    throw GdrError("gdr_rdma: sl must be in [0, 15]");
  }
  if (cfg.num_qps < 1 || cfg.num_qps > 16) {
    throw GdrError("gdr_rdma: num_qps must be in [1, 16]");
  }
  if (cfg.max_wr < 16 || cfg.max_wr > 16384) {
    throw GdrError("gdr_rdma: max_wr must be in [16, 16384]");
  }
  if (cfg.max_sge < 1 || cfg.max_sge > 16) {
    throw GdrError("gdr_rdma: max_sge must be in [1, 16]");
  }
  if (cfg.max_rd_atomic < 1 || cfg.max_rd_atomic > 16) {
    throw GdrError("gdr_rdma: max_rd_atomic must be in [1, 16]");
  }
}

std::vector<GdrStripe> plan_gdr_stripes(size_t total_bytes, int num_qps,
                                        size_t min_stripe_bytes,
                                        size_t align_bytes) {
  std::vector<GdrStripe> out;
  if (total_bytes == 0) return out;
  const int qps = std::max(1, num_qps);
  const size_t align = std::max<size_t>(1, align_bytes);
  if (qps == 1 || total_bytes < min_stripe_bytes) {
    out.push_back(GdrStripe{0, 0, total_bytes});
    return out;
  }
  const int effective_qps =
      static_cast<int>(std::min<size_t>(static_cast<size_t>(qps),
                                        std::max<size_t>(1, total_bytes / align)));
  if (effective_qps <= 1) {
    out.push_back(GdrStripe{0, 0, total_bytes});
    return out;
  }
  size_t raw_chunk = (total_bytes + static_cast<size_t>(effective_qps) - 1) /
                     static_cast<size_t>(effective_qps);
  size_t chunk = ((raw_chunk + align - 1) / align) * align;
  if (chunk == 0) chunk = align;
  size_t offset = 0;
  for (int q = 0; q < effective_qps && offset < total_bytes; ++q) {
    const size_t remaining = total_bytes - offset;
    const size_t len = (q == effective_qps - 1) ? remaining : std::min(chunk, remaining);
    if (len > 0) {
      out.push_back(GdrStripe{q, offset, len});
      offset += len;
    }
  }
  return out;
}

std::string format_gid(const std::array<uint8_t, 16>& gid) {
  // Detect IPv4-mapped RoCEv2 GID (::ffff:a.b.c.d).
  bool v4_mapped = true;
  for (int i = 0; i < 10; ++i) {
    if (gid[i] != 0) v4_mapped = false;
  }
  if (v4_mapped && gid[10] == 0xff && gid[11] == 0xff) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "::ffff:%u.%u.%u.%u", gid[12], gid[13],
                  gid[14], gid[15]);
    return buf;
  }
  char buf[64];
  std::snprintf(
      buf, sizeof(buf),
      "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
      gid[0], gid[1], gid[2], gid[3], gid[4], gid[5], gid[6], gid[7], gid[8],
      gid[9], gid[10], gid[11], gid[12], gid[13], gid[14], gid[15]);
  return buf;
}

int64_t read_peermem_refcnt() {
  std::ifstream in("/sys/module/nvidia_peermem/refcnt");
  if (!in.is_open()) return -1;
  int64_t val = -1;
  in >> val;
  return in.fail() ? -1 : val;
}

int detect_sysfs_traffic_class(const std::string& ib_dev) {
  const std::string path =
      "/sys/class/infiniband/" + ib_dev + "/tc/1/traffic_class";
  std::ifstream in(path);
  if (!in.is_open()) return -1;
  std::string line;
  std::getline(in, line);
  // Format seen on ConnectX Linux drivers: "Global tclass=236" or plain "236".
  const auto eq = line.find('=');
  const std::string num_str =
      (eq == std::string::npos) ? line : line.substr(eq + 1);
  try {
    const int tc = std::stoi(num_str);
    return (tc >= 0 && tc <= 255) ? tc : -1;
  } catch (...) {
    return -1;
  }
}

bool gdr_compiled_in() {
#if defined(UMMINFER_WITH_GDR_RDMA)
  return true;
#else
  return false;
#endif
}

#if defined(UMMINFER_WITH_GDR_RDMA)

namespace {

void cuda_ok(cudaError_t rc, const char* what) {
  if (rc == cudaSuccess) return;
  const std::string msg =
      std::string("gdr_rdma: ") + what + " failed: " + cudaGetErrorString(rc);
  (void)cudaGetLastError();
  throw GdrError(msg);
}

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int device) {
    if (cudaGetDevice(&prev_) == cudaSuccess) {
      had_prev_ = true;
    } else {
      (void)cudaGetLastError();
    }
    cuda_ok(cudaSetDevice(device), "cudaSetDevice");
  }
  ~ScopedCudaDevice() {
    if (had_prev_) {
      (void)cudaSetDevice(prev_);
      (void)cudaGetLastError();
    }
  }

 private:
  int prev_ = 0;
  bool had_prev_ = false;
};

uint32_t mtu_enum_to_bytes(ibv_mtu mtu) {
  switch (mtu) {
    case IBV_MTU_256: return 256;
    case IBV_MTU_512: return 512;
    case IBV_MTU_1024: return 1024;
    case IBV_MTU_2048: return 2048;
    case IBV_MTU_4096: return 4096;
    default: return 1024;
  }
}

ibv_mtu bytes_to_mtu_enum(uint32_t bytes) {
  if (bytes >= 4096) return IBV_MTU_4096;
  if (bytes >= 2048) return IBV_MTU_2048;
  if (bytes >= 1024) return IBV_MTU_1024;
  if (bytes >= 512) return IBV_MTU_512;
  return IBV_MTU_256;
}

uint32_t random_psn() {
  static std::random_device rd;
  return rd() & 0x00ffffffu;
}

constexpr int kMrAccessFlags =
    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

}  // namespace

GdrRegisteredRegion::GdrRegisteredRegion(ibv_pd* pd, void* ptr, size_t bytes,
                                         int cuda_device,
                                         bool strict_device_memory)
    : ptr_(ptr), size_(bytes), cuda_device_(cuda_device) {
  if (!pd || !ptr || bytes == 0) {
    throw GdrError("gdr_rdma: invalid arguments to GdrRegisteredRegion");
  }
  ScopedCudaDevice guard(cuda_device);
  cudaPointerAttributes attr{};
  cuda_ok(cudaPointerGetAttributes(&attr, ptr), "cudaPointerGetAttributes");
  is_device_memory_ = (attr.type == cudaMemoryTypeDevice);
  if (strict_device_memory && !is_device_memory_) {
    throw GdrError(
        "gdr_rdma: strict_device_memory rejected non-device pointer "
        "(zero silent host fallback)");
  }
  if (is_device_memory_ && attr.device != cuda_device) {
    throw GdrError("gdr_rdma: pointer belongs to cuda device " +
                   std::to_string(attr.device) + ", expected " +
                   std::to_string(cuda_device));
  }
  // Ensure GPU virtual address is ready for peer BAR1 mapping.
  unsigned int sync_memops = 1;
  (void)cudaPointerGetAttributes(&attr, ptr);
  (void)sync_memops;

  mr_ = ibv_reg_mr(pd, ptr, bytes, kMrAccessFlags);
  if (!mr_) {
    throw GdrError("gdr_rdma: ibv_reg_mr on GPU HBM failed (errno=" +
                   std::to_string(errno) + ": " + std::strerror(errno) +
                   "). Verify nvidia_peermem is loaded and GPU/NIC PCIe topology.");
  }
}

GdrRegisteredRegion::~GdrRegisteredRegion() { release(); }

GdrRegisteredRegion::GdrRegisteredRegion(GdrRegisteredRegion&& other) noexcept
    : ptr_(other.ptr_),
      size_(other.size_),
      cuda_device_(other.cuda_device_),
      is_device_memory_(other.is_device_memory_),
      mr_(other.mr_) {
  other.ptr_ = nullptr;
  other.size_ = 0;
  other.mr_ = nullptr;
}

GdrRegisteredRegion& GdrRegisteredRegion::operator=(
    GdrRegisteredRegion&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    size_ = other.size_;
    cuda_device_ = other.cuda_device_;
    is_device_memory_ = other.is_device_memory_;
    mr_ = other.mr_;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.mr_ = nullptr;
  }
  return *this;
}

void GdrRegisteredRegion::release() noexcept {
  if (mr_) {
    (void)ibv_dereg_mr(mr_);
    mr_ = nullptr;
  }
  ptr_ = nullptr;
  size_ = 0;
}

GdrDeviceBuffer::GdrDeviceBuffer(ibv_pd* pd, size_t bytes, int cuda_device)
    : size_(bytes), cuda_device_(cuda_device) {
  if (!pd || bytes == 0) {
    throw GdrError("gdr_rdma: invalid arguments to GdrDeviceBuffer");
  }
  ScopedCudaDevice guard(cuda_device);
  cuda_ok(cudaMalloc(&ptr_, bytes), "cudaMalloc");
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, ptr_) != cudaSuccess ||
      attr.type != cudaMemoryTypeDevice) {
    (void)cudaFree(ptr_);
    ptr_ = nullptr;
    throw GdrError("gdr_rdma: allocated buffer is not cudaMemoryTypeDevice");
  }
  mr_ = ibv_reg_mr(pd, ptr_, bytes, kMrAccessFlags);
  if (!mr_) {
    const int err = errno;
    (void)cudaFree(ptr_);
    ptr_ = nullptr;
    throw GdrError("gdr_rdma: ibv_reg_mr on cudaMalloc HBM (" +
                   std::to_string(bytes) + " B, cuda:" +
                   std::to_string(cuda_device) + ") failed (errno=" +
                   std::to_string(err) + ": " + std::strerror(err) + ")");
  }
}

GdrDeviceBuffer::~GdrDeviceBuffer() { release(); }

GdrDeviceBuffer::GdrDeviceBuffer(GdrDeviceBuffer&& other) noexcept
    : ptr_(other.ptr_),
      size_(other.size_),
      cuda_device_(other.cuda_device_),
      mr_(other.mr_) {
  other.ptr_ = nullptr;
  other.size_ = 0;
  other.mr_ = nullptr;
}

GdrDeviceBuffer& GdrDeviceBuffer::operator=(GdrDeviceBuffer&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    size_ = other.size_;
    cuda_device_ = other.cuda_device_;
    mr_ = other.mr_;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.mr_ = nullptr;
  }
  return *this;
}

void GdrDeviceBuffer::release() noexcept {
  if (mr_) {
    (void)ibv_dereg_mr(mr_);
    mr_ = nullptr;
  }
  if (ptr_) {
    int prev = 0;
    const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (cudaSetDevice(cuda_device_) == cudaSuccess) {
      (void)cudaFree(ptr_);
    }
    if (had_prev) (void)cudaSetDevice(prev);
    (void)cudaGetLastError();
    ptr_ = nullptr;
  }
  size_ = 0;
}

GdrHostBuffer::GdrHostBuffer(ibv_pd* pd, size_t bytes) : size_(bytes) {
  if (!pd || bytes == 0) {
    throw GdrError("gdr_rdma: invalid arguments to GdrHostBuffer");
  }
  cuda_ok(cudaMallocHost(&ptr_, bytes), "cudaMallocHost");
  mr_ = ibv_reg_mr(pd, ptr_, bytes, kMrAccessFlags);
  if (!mr_) {
    const int err = errno;
    (void)cudaFreeHost(ptr_);
    ptr_ = nullptr;
    throw GdrError("gdr_rdma: ibv_reg_mr on host pinned memory failed (errno=" +
                   std::to_string(err) + ": " + std::strerror(err) + ")");
  }
}

GdrHostBuffer::~GdrHostBuffer() {
  if (mr_) {
    (void)ibv_dereg_mr(mr_);
    mr_ = nullptr;
  }
  if (ptr_) {
    (void)cudaFreeHost(ptr_);
    (void)cudaGetLastError();
    ptr_ = nullptr;
  }
}

GdrRdmaChannel::GdrRdmaChannel(GdrTransportConfig cfg) : cfg_(std::move(cfg)) {
  validate_gdr_config(cfg_);

  int num_devices = 0;
  ibv_device** dev_list = ibv_get_device_list(&num_devices);
  if (!dev_list || num_devices <= 0) {
    throw GdrError("gdr_rdma: ibv_get_device_list found no RDMA devices");
  }
  ibv_device* target = nullptr;
  for (int i = 0; i < num_devices; ++i) {
    if (cfg_.ib_dev == ibv_get_device_name(dev_list[i])) {
      target = dev_list[i];
      break;
    }
  }
  if (!target) {
    ibv_free_device_list(dev_list);
    throw GdrError("gdr_rdma: IB device '" + cfg_.ib_dev + "' not found");
  }
  ctx_ = ibv_open_device(target);
  ibv_free_device_list(dev_list);
  if (!ctx_) {
    throw GdrError("gdr_rdma: ibv_open_device('" + cfg_.ib_dev + "') failed");
  }

  try {
    ibv_port_attr port_attr{};
    if (ibv_query_port(ctx_, static_cast<uint8_t>(cfg_.ib_port), &port_attr) !=
        0) {
      throw GdrError("gdr_rdma: ibv_query_port failed for " + cfg_.ib_dev);
    }
    if (port_attr.state != IBV_PORT_ACTIVE) {
      throw GdrError("gdr_rdma: port " + std::to_string(cfg_.ib_port) + " on " +
                     cfg_.ib_dev + " is not ACTIVE");
    }
    local_lid_ = port_attr.lid;
    active_mtu_ = port_attr.active_mtu;
    active_mtu_bytes_ = mtu_enum_to_bytes(active_mtu_);

    if (ibv_query_gid(ctx_, static_cast<uint8_t>(cfg_.ib_port), cfg_.gid_index,
                      &local_gid_) != 0) {
      throw GdrError("gdr_rdma: ibv_query_gid(" + cfg_.ib_dev + ", gid_index=" +
                     std::to_string(cfg_.gid_index) + ") failed");
    }

    if (cfg_.traffic_class >= 0) {
      effective_tclass_ = cfg_.traffic_class;
    } else {
      const int sysfs_tc = detect_sysfs_traffic_class(cfg_.ib_dev);
      effective_tclass_ = (sysfs_tc >= 0) ? sysfs_tc : 0;
    }

    pd_ = ibv_alloc_pd(ctx_);
    if (!pd_) throw GdrError("gdr_rdma: ibv_alloc_pd failed");

    const int cq_depth = std::max(256, cfg_.max_wr * cfg_.num_qps);
    send_cq_ = ibv_create_cq(ctx_, cq_depth, nullptr, nullptr, 0);
    recv_cq_ = ibv_create_cq(ctx_, cq_depth, nullptr, nullptr, 0);
    if (!send_cq_ || !recv_cq_) {
      throw GdrError("gdr_rdma: ibv_create_cq failed");
    }

    local_psn_ = random_psn();
    qps_.reserve(static_cast<size_t>(cfg_.num_qps));
    for (int i = 0; i < cfg_.num_qps; ++i) {
      ibv_qp_init_attr init_attr{};
      init_attr.send_cq = send_cq_;
      init_attr.recv_cq = recv_cq_;
      init_attr.qp_type = IBV_QPT_RC;
      init_attr.sq_sig_all = 0;  // Explicit IBV_SEND_SIGNALED on final WR
      init_attr.cap.max_send_wr = static_cast<uint32_t>(cfg_.max_wr);
      init_attr.cap.max_recv_wr = static_cast<uint32_t>(cfg_.max_wr);
      init_attr.cap.max_send_sge = static_cast<uint32_t>(cfg_.max_sge);
      init_attr.cap.max_recv_sge = static_cast<uint32_t>(cfg_.max_sge);
      init_attr.cap.max_inline_data =
          static_cast<uint32_t>(cfg_.max_inline_data);

      ibv_qp* qp = ibv_create_qp(pd_, &init_attr);
      if (!qp) {
        throw GdrError("gdr_rdma: ibv_create_qp failed on QP " +
                       std::to_string(i));
      }
      qps_.push_back(qp);

      ibv_qp_attr attr{};
      attr.qp_state = IBV_QPS_INIT;
      attr.pkey_index = 0;
      attr.port_num = static_cast<uint8_t>(cfg_.ib_port);
      attr.qp_access_flags = kMrAccessFlags;
      if (ibv_modify_qp(qp, &attr,
                        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                            IBV_QP_ACCESS_FLAGS) != 0) {
        throw GdrError("gdr_rdma: modify_qp RESET->INIT failed (errno=" +
                       std::to_string(errno) + ")");
      }
    }
  } catch (...) {
    for (ibv_qp* qp : qps_) (void)ibv_destroy_qp(qp);
    qps_.clear();
    if (recv_cq_) (void)ibv_destroy_cq(recv_cq_);
    if (send_cq_) (void)ibv_destroy_cq(send_cq_);
    if (pd_) (void)ibv_dealloc_pd(pd_);
    if (ctx_) (void)ibv_close_device(ctx_);
    recv_cq_ = send_cq_ = nullptr;
    pd_ = nullptr;
    ctx_ = nullptr;
    throw;
  }
}

GdrRdmaChannel::~GdrRdmaChannel() {
  for (ibv_qp* qp : qps_) (void)ibv_destroy_qp(qp);
  qps_.clear();
  if (recv_cq_) (void)ibv_destroy_cq(recv_cq_);
  if (send_cq_) (void)ibv_destroy_cq(send_cq_);
  if (pd_) (void)ibv_dealloc_pd(pd_);
  if (ctx_) (void)ibv_close_device(ctx_);
}

GdrEndpointInfo GdrRdmaChannel::local_endpoint(uint64_t mr_addr,
                                               uint32_t mr_rkey,
                                               uint64_t mr_bytes) const {
  GdrEndpointInfo info;
  std::memcpy(info.gid.data(), local_gid_.raw, 16);
  info.lid = local_lid_;
  info.psn = local_psn_;
  info.mtu = active_mtu_bytes_;
  info.ib_port = cfg_.ib_port;
  info.gid_index = cfg_.gid_index;
  info.traffic_class = effective_tclass_;
  info.qp_nums.reserve(qps_.size());
  for (ibv_qp* qp : qps_) info.qp_nums.push_back(qp->qp_num);
  info.remote_addr = mr_addr;
  info.rkey = mr_rkey;
  info.buffer_bytes = mr_bytes;
  return info;
}

void GdrRdmaChannel::connect(const GdrEndpointInfo& remote) {
  if (remote.qp_nums.size() != qps_.size()) {
    throw GdrError("gdr_rdma: QP count mismatch: local=" +
                   std::to_string(qps_.size()) +
                   " remote=" + std::to_string(remote.qp_nums.size()));
  }
  const uint32_t neg_mtu = std::min(active_mtu_bytes_, remote.mtu);
  const ibv_mtu mtu_enum = bytes_to_mtu_enum(neg_mtu);

  for (size_t i = 0; i < qps_.size(); ++i) {
    ibv_qp_attr rtr{};
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = mtu_enum;
    rtr.dest_qp_num = remote.qp_nums[i];
    rtr.rq_psn = remote.psn;
    rtr.max_dest_rd_atomic = static_cast<uint8_t>(cfg_.max_rd_atomic);
    rtr.min_rnr_timer = static_cast<uint8_t>(cfg_.min_rnr_timer);

    rtr.ah_attr.is_global = 1;
    std::memcpy(rtr.ah_attr.grh.dgid.raw, remote.gid.data(), 16);
    rtr.ah_attr.grh.flow_label = 0;
    rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(cfg_.gid_index);
    rtr.ah_attr.grh.hop_limit = static_cast<uint8_t>(cfg_.hop_limit);
    rtr.ah_attr.grh.traffic_class = static_cast<uint8_t>(effective_tclass_);
    rtr.ah_attr.dlid = remote.lid;
    rtr.ah_attr.sl = static_cast<uint8_t>(cfg_.sl);
    rtr.ah_attr.src_path_bits = 0;
    rtr.ah_attr.port_num = static_cast<uint8_t>(cfg_.ib_port);

    if (ibv_modify_qp(qps_[i], &rtr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC |
                          IBV_QP_MIN_RNR_TIMER) != 0) {
      throw GdrError("gdr_rdma: modify_qp INIT->RTR failed on QP " +
                     std::to_string(i) + " (errno=" + std::to_string(errno) +
                     ": " + std::strerror(errno) + ")");
    }

    ibv_qp_attr rts{};
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = static_cast<uint8_t>(cfg_.timeout);
    rts.retry_cnt = static_cast<uint8_t>(cfg_.retry_cnt);
    rts.rnr_retry = static_cast<uint8_t>(cfg_.rnr_retry);
    rts.sq_psn = local_psn_;
    rts.max_rd_atomic = static_cast<uint8_t>(cfg_.max_rd_atomic);
    if (ibv_modify_qp(qps_[i], &rts,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
      throw GdrError("gdr_rdma: modify_qp RTR->RTS failed on QP " +
                     std::to_string(i) + " (errno=" + std::to_string(errno) +
                     ": " + std::strerror(errno) + ")");
    }
  }
  connected_ = true;
}

std::unique_ptr<GdrDeviceBuffer> GdrRdmaChannel::alloc_device_buffer(
    size_t bytes) const {
  return std::make_unique<GdrDeviceBuffer>(pd_, bytes, cfg_.cuda_device);
}

std::unique_ptr<GdrRegisteredRegion> GdrRdmaChannel::register_device_memory(
    void* d_ptr, size_t bytes) const {
  return std::make_unique<GdrRegisteredRegion>(
      pd_, d_ptr, bytes, cfg_.cuda_device, cfg_.strict_device_memory);
}

std::unique_ptr<GdrHostBuffer> GdrRdmaChannel::alloc_host_buffer(
    size_t bytes) const {
  return std::make_unique<GdrHostBuffer>(pd_, bytes);
}

void GdrRdmaChannel::poll_send_completions(int expected) {
  ibv_wc wcs[32];
  int completed = 0;
  while (completed < expected) {
    const int n = ibv_poll_cq(send_cq_, std::min(32, expected - completed), wcs);
    if (n < 0) {
      throw GdrError("gdr_rdma: ibv_poll_cq(send) failed");
    }
    for (int i = 0; i < n; ++i) {
      if (wcs[i].status != IBV_WC_SUCCESS) {
        throw GdrError(std::string("gdr_rdma: send WC failed: ") +
                       ibv_wc_status_str(wcs[i].status) + " (vendor_err=0x" +
                       std::to_string(wcs[i].vendor_err) + ")");
      }
      ++completed;
    }
  }
}

void GdrRdmaChannel::rdma_write_sync(uint64_t local_addr, uint32_t lkey,
                                     uint64_t remote_addr, uint32_t rkey,
                                     size_t bytes, int use_qps,
                                     size_t min_stripe_bytes) {
  if (!connected_) throw GdrError("gdr_rdma: channel is not connected");
  if (bytes == 0) return;
  const int nqps =
      (use_qps <= 0) ? num_qps() : std::min(use_qps, num_qps());
  const auto stripes =
      plan_gdr_stripes(bytes, nqps, min_stripe_bytes, active_mtu_bytes_);

  for (const auto& s : stripes) {
    ibv_sge sge{};
    sge.addr = local_addr + s.offset;
    sge.length = static_cast<uint32_t>(s.length);
    sge.lkey = lkey;

    ibv_send_wr wr{};
    wr.wr_id = static_cast<uint64_t>(s.qp_index + 1);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = remote_addr + s.offset;
    wr.wr.rdma.rkey = rkey;

    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qps_[static_cast<size_t>(s.qp_index)], &wr, &bad) != 0) {
      throw GdrError("gdr_rdma: ibv_post_send(RDMA_WRITE) failed (errno=" +
                     std::to_string(errno) + ")");
    }
  }
  poll_send_completions(static_cast<int>(stripes.size()));
}

void GdrRdmaChannel::rdma_write_with_imm_sync(uint64_t local_addr,
                                              uint32_t lkey,
                                              uint64_t remote_addr,
                                              uint32_t rkey, size_t bytes,
                                              uint32_t imm_data) {
  if (!connected_) throw GdrError("gdr_rdma: channel is not connected");
  ibv_sge sge{};
  sge.addr = local_addr;
  sge.length = static_cast<uint32_t>(bytes);
  sge.lkey = lkey;

  ibv_send_wr wr{};
  wr.wr_id = 1;
  wr.sg_list = bytes > 0 ? &sge : nullptr;
  wr.num_sge = bytes > 0 ? 1 : 0;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = imm_data;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = rkey;

  ibv_send_wr* bad = nullptr;
  if (ibv_post_send(qps_[0], &wr, &bad) != 0) {
    throw GdrError(
        "gdr_rdma: ibv_post_send(RDMA_WRITE_WITH_IMM) failed (errno=" +
        std::to_string(errno) + ")");
  }
  poll_send_completions(1);
}

void GdrRdmaChannel::rdma_read_sync(uint64_t local_addr, uint32_t lkey,
                                    uint64_t remote_addr, uint32_t rkey,
                                    size_t bytes, int use_qps,
                                    size_t min_stripe_bytes) {
  if (!connected_) throw GdrError("gdr_rdma: channel is not connected");
  if (bytes == 0) return;
  const int nqps =
      (use_qps <= 0) ? num_qps() : std::min(use_qps, num_qps());
  const auto stripes =
      plan_gdr_stripes(bytes, nqps, min_stripe_bytes, active_mtu_bytes_);

  for (const auto& s : stripes) {
    ibv_sge sge{};
    sge.addr = local_addr + s.offset;
    sge.length = static_cast<uint32_t>(s.length);
    sge.lkey = lkey;

    ibv_send_wr wr{};
    wr.wr_id = static_cast<uint64_t>(s.qp_index + 1);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_READ;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = remote_addr + s.offset;
    wr.wr.rdma.rkey = rkey;

    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qps_[static_cast<size_t>(s.qp_index)], &wr, &bad) != 0) {
      throw GdrError("gdr_rdma: ibv_post_send(RDMA_READ) failed (errno=" +
                     std::to_string(errno) + ")");
    }
  }
  poll_send_completions(static_cast<int>(stripes.size()));
}

void GdrRdmaChannel::rdma_write_batch_sync(
    uint64_t local_base, uint32_t lkey, uint64_t remote_base, uint32_t rkey,
    const std::vector<GdrBatchItem>& items, int use_qps) {
  if (!connected_) throw GdrError("gdr_rdma: channel is not connected");
  if (items.empty()) return;
  const int nqps =
      (use_qps <= 0) ? num_qps() : std::min(use_qps, num_qps());

  // Partition items across QPs and chain WRs per QP so each QP rings the NIC
  // doorbell once and signals only on its final WR (minimum PCIe overhead).
  std::vector<std::vector<ibv_sge>> per_qp_sges(static_cast<size_t>(nqps));
  std::vector<std::vector<ibv_send_wr>> per_qp_wrs(static_cast<size_t>(nqps));
  for (size_t i = 0; i < items.size(); ++i) {
    const size_t q = i % static_cast<size_t>(nqps);
    per_qp_sges[q].push_back(ibv_sge{local_base + items[i].local_offset,
                                     items[i].length, lkey});
  }

  int signaled_count = 0;
  for (int q = 0; q < nqps; ++q) {
    auto& sges = per_qp_sges[static_cast<size_t>(q)];
    if (sges.empty()) continue;
    auto& wrs = per_qp_wrs[static_cast<size_t>(q)];
    wrs.resize(sges.size());
    size_t idx = 0;
    for (size_t i = static_cast<size_t>(q); i < items.size();
         i += static_cast<size_t>(nqps), ++idx) {
      ibv_send_wr& wr = wrs[idx];
      std::memset(&wr, 0, sizeof(wr));
      wr.wr_id = static_cast<uint64_t>(i + 1);
      wr.sg_list = &sges[idx];
      wr.num_sge = 1;
      wr.opcode = IBV_WR_RDMA_WRITE;
      wr.wr.rdma.remote_addr = remote_base + items[i].remote_offset;
      wr.wr.rdma.rkey = rkey;
      if (idx + 1 < wrs.size()) {
        wr.next = &wrs[idx + 1];
        wr.send_flags = 0;
      } else {
        wr.next = nullptr;
        wr.send_flags = IBV_SEND_SIGNALED;
      }
    }
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qps_[static_cast<size_t>(q)], &wrs[0], &bad) != 0) {
      throw GdrError("gdr_rdma: ibv_post_send(batch WRITE) failed (errno=" +
                     std::to_string(errno) + ")");
    }
    ++signaled_count;
  }
  poll_send_completions(signaled_count);
}

void GdrRdmaChannel::rdma_read_batch_sync(
    uint64_t local_base, uint32_t lkey, uint64_t remote_base, uint32_t rkey,
    const std::vector<GdrBatchItem>& items, int use_qps) {
  if (!connected_) throw GdrError("gdr_rdma: channel is not connected");
  if (items.empty()) return;
  const int nqps =
      (use_qps <= 0) ? num_qps() : std::min(use_qps, num_qps());

  std::vector<std::vector<ibv_sge>> per_qp_sges(static_cast<size_t>(nqps));
  std::vector<std::vector<ibv_send_wr>> per_qp_wrs(static_cast<size_t>(nqps));
  for (size_t i = 0; i < items.size(); ++i) {
    const size_t q = i % static_cast<size_t>(nqps);
    per_qp_sges[q].push_back(ibv_sge{local_base + items[i].local_offset,
                                     items[i].length, lkey});
  }

  int signaled_count = 0;
  for (int q = 0; q < nqps; ++q) {
    auto& sges = per_qp_sges[static_cast<size_t>(q)];
    if (sges.empty()) continue;
    auto& wrs = per_qp_wrs[static_cast<size_t>(q)];
    wrs.resize(sges.size());
    size_t idx = 0;
    for (size_t i = static_cast<size_t>(q); i < items.size();
         i += static_cast<size_t>(nqps), ++idx) {
      ibv_send_wr& wr = wrs[idx];
      std::memset(&wr, 0, sizeof(wr));
      wr.wr_id = static_cast<uint64_t>(i + 1);
      wr.sg_list = &sges[idx];
      wr.num_sge = 1;
      wr.opcode = IBV_WR_RDMA_READ;
      wr.wr.rdma.remote_addr = remote_base + items[i].remote_offset;
      wr.wr.rdma.rkey = rkey;
      if (idx + 1 < wrs.size()) {
        wr.next = &wrs[idx + 1];
        wr.send_flags = 0;
      } else {
        wr.next = nullptr;
        wr.send_flags = IBV_SEND_SIGNALED;
      }
    }
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qps_[static_cast<size_t>(q)], &wrs[0], &bad) != 0) {
      throw GdrError("gdr_rdma: ibv_post_send(batch READ) failed (errno=" +
                     std::to_string(errno) + ")");
    }
    ++signaled_count;
  }
  poll_send_completions(signaled_count);
}

void GdrRdmaChannel::post_recv_imm(uint64_t wr_id) {
  ibv_recv_wr rwr{};
  rwr.wr_id = wr_id;
  rwr.sg_list = nullptr;
  rwr.num_sge = 0;
  ibv_recv_wr* bad = nullptr;
  if (ibv_post_recv(qps_[0], &rwr, &bad) != 0) {
    throw GdrError("gdr_rdma: ibv_post_recv failed (errno=" +
                   std::to_string(errno) + ")");
  }
}

uint32_t GdrRdmaChannel::poll_recv_imm() {
  ibv_wc wc{};
  while (true) {
    const int n = ibv_poll_cq(recv_cq_, 1, &wc);
    if (n < 0) throw GdrError("gdr_rdma: ibv_poll_cq(recv) failed");
    if (n == 0) continue;
    if (wc.status != IBV_WC_SUCCESS) {
      throw GdrError(std::string("gdr_rdma: recv WC failed: ") +
                     ibv_wc_status_str(wc.status));
    }
    if ((wc.wc_flags & IBV_WC_WITH_IMM) == 0) {
      throw GdrError("gdr_rdma: recv completion missing IBV_WC_WITH_IMM flag");
    }
    return wc.imm_data;
  }
}

#endif  // UMMINFER_WITH_GDR_RDMA

}  // namespace umminfer::gdr
