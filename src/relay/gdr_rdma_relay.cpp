// SPDX-License-Identifier: Apache-2.0
#include "umminfer/relay/gdr_rdma.hpp"

#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>

namespace umminfer {

Value gdr_endpoint_to_value(const gdr::GdrEndpointInfo& info) {
  Value::Array qps;
  qps.reserve(info.qp_nums.size());
  for (uint32_t qpn : info.qp_nums) qps.emplace_back(static_cast<int64_t>(qpn));

  Value::Map m;
  m["gid"] = Value::bin(
      std::string(reinterpret_cast<const char*>(info.gid.data()), 16));
  m["lid"] = Value(static_cast<int64_t>(info.lid));
  m["psn"] = Value(static_cast<int64_t>(info.psn));
  m["mtu"] = Value(static_cast<int64_t>(info.mtu));
  m["ib_port"] = Value(static_cast<int64_t>(info.ib_port));
  m["gid_index"] = Value(static_cast<int64_t>(info.gid_index));
  m["traffic_class"] = Value(static_cast<int64_t>(info.traffic_class));
  m["qp_nums"] = Value(std::move(qps));
  m["remote_addr"] = Value(static_cast<int64_t>(info.remote_addr));
  m["rkey"] = Value(static_cast<int64_t>(info.rkey));
  m["buffer_bytes"] = Value(static_cast<int64_t>(info.buffer_bytes));
  return Value(std::move(m));
}

gdr::GdrEndpointInfo gdr_endpoint_from_value(const Value& val) {
  gdr::GdrEndpointInfo info;
  const std::string& raw_gid = require_field(val, "gid").as_bin();
  if (raw_gid.size() != 16) {
    throw ProtocolError("gdr_rdma: endpoint gid must be 16 bytes");
  }
  std::memcpy(info.gid.data(), raw_gid.data(), 16);
  info.lid = static_cast<uint16_t>(require_field(val, "lid").as_int());
  info.psn = static_cast<uint32_t>(require_field(val, "psn").as_int());
  info.mtu = static_cast<uint32_t>(require_field(val, "mtu").as_int());
  info.ib_port = static_cast<int>(require_field(val, "ib_port").as_int());
  info.gid_index = static_cast<int>(require_field(val, "gid_index").as_int());
  info.traffic_class =
      static_cast<int>(require_field(val, "traffic_class").as_int());
  const auto& qps = require_field(val, "qp_nums").as_array();
  if (qps.empty()) {
    throw ProtocolError("gdr_rdma: endpoint qp_nums must not be empty");
  }
  info.qp_nums.reserve(qps.size());
  for (const auto& q : qps) {
    info.qp_nums.push_back(static_cast<uint32_t>(q.as_int()));
  }
  info.remote_addr =
      static_cast<uint64_t>(require_field(val, "remote_addr").as_int());
  info.rkey = static_cast<uint32_t>(require_field(val, "rkey").as_int());
  info.buffer_bytes =
      static_cast<uint64_t>(require_field(val, "buffer_bytes").as_int());
  return info;
}

gdr::GdrTransportConfig gdr_config_from_map(
    const std::map<std::string, Value>& config) {
  auto int_or = [&](const std::string& key, int fallback) {
    auto it = config.find(key);
    if (it == config.end()) return fallback;
    const int64_t value = it->second.as_int();
    if (value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
      throw ProtocolError("gdr_rdma: " + key + " outside int range");
    }
    return static_cast<int>(value);
  };
  auto str_or = [&](const std::string& key, const std::string& fallback) {
    auto it = config.find(key);
    return (it == config.end()) ? fallback : it->second.as_str();
  };

  gdr::GdrTransportConfig cfg;
  cfg.ib_dev = str_or("ib_dev", "mlx5_1");
  cfg.ib_port = int_or("ib_port", 1);
  cfg.gid_index = int_or("gid_index", 3);
  cfg.cuda_device = int_or("device", int_or("cuda_device", 0));
  cfg.traffic_class = int_or("traffic_class", -1);
  cfg.hop_limit = int_or("hop_limit", 64);
  cfg.sl = int_or("sl", 0);
  cfg.num_qps = int_or("num_qps", 4);
  cfg.max_wr = int_or("max_wr", 512);
  cfg.max_rd_atomic = int_or("max_rd_atomic", 16);
  try {
    gdr::validate_gdr_config(cfg);
  } catch (const gdr::GdrError& e) {
    throw ProtocolError(e.what());
  }
  return cfg;
}

#if defined(UMMINFER_WITH_GDR_RDMA)

struct GdrRdmaRelay::SharedState {
  SharedState(int credits, size_t slot_bytes, gdr::GdrRdmaChannel& chan)
      : credit_alloc(credits) {
    slots.reserve(static_cast<size_t>(std::max(1, credits)));
    for (int i = 0; i < std::max(1, credits); ++i) {
      slots.push_back(chan.alloc_device_buffer(slot_bytes));
    }
  }

  CreditAllocator credit_alloc;
  std::vector<std::unique_ptr<gdr::GdrDeviceBuffer>> slots;
  std::mutex mu;
  bool failed = false;
  std::string failure;
};

namespace {

class GdrPutOperation : public RelayOperation {
 public:
  GdrPutOperation(Value metadata, std::shared_ptr<CreditAllocator> credits,
                  int64_t credit)
      : metadata_(std::move(metadata)),
        credits_(std::move(credits)),
        credit_(credit) {}

  ~GdrPutOperation() override { release_once(); }

  const Value& metadata() const override { return metadata_; }
  void mark_receiver_done() override { release_once(); }
  void mark_receiver_failed(const std::string& error) override {
    (void)error;
    release_once();
  }
  void mark_receiver_abandoned(const std::string& error) override {
    (void)error;
    release_once();
  }

 private:
  void release_once() {
    if (released_.exchange(true)) return;
    credits_->release(credit_);
  }

  Value metadata_;
  std::shared_ptr<CreditAllocator> credits_;
  int64_t credit_;
  std::atomic<bool> released_{false};
};

}  // namespace

GdrRdmaRelay::GdrRdmaRelay(std::string engine_id, gdr::GdrTransportConfig cfg,
                           int slot_size_mb, int credits)
    : engine_id_(std::move(engine_id)),
      cfg_(std::move(cfg)),
      slot_bytes_(static_cast<size_t>(std::max(1, slot_size_mb)) * 1024u *
                  1024u) {
  try {
    channel_ = std::make_unique<gdr::GdrRdmaChannel>(cfg_);
    shared_ = std::make_shared<SharedState>(credits, slot_bytes_, *channel_);
  } catch (const gdr::GdrError& e) {
    throw ProtocolError(e.what());
  }
}

GdrRdmaRelay::~GdrRdmaRelay() { close(); }

gdr::GdrEndpointInfo GdrRdmaRelay::local_endpoint() const {
  const auto& first_slot = shared_->slots.at(0);
  return channel_->local_endpoint(first_slot->addr(), first_slot->rkey(),
                                  first_slot->size());
}

void GdrRdmaRelay::connect_peer(const gdr::GdrEndpointInfo& remote) {
  try {
    channel_->connect(remote);
  } catch (const gdr::GdrError& e) {
    throw ProtocolError(e.what());
  }
}

bool GdrRdmaRelay::is_connected() const { return channel_->is_connected(); }

std::unique_ptr<RelayOperation> GdrRdmaRelay::put_device(
    const void* d_src, size_t bytes, const std::string& request_id,
    cudaStream_t stream) {
  if (bytes > slot_bytes_) {
    throw ProtocolError("gdr_rdma: transfer size " + std::to_string(bytes) +
                        " exceeds slot_bytes " + std::to_string(slot_bytes_));
  }
  const int64_t credit = shared_->credit_alloc.acquire();
  try {
    auto& slot = shared_->slots.at(static_cast<size_t>(credit));
    if (bytes > 0) {
      if (cudaSetDevice(cfg_.cuda_device) != cudaSuccess) {
        throw ProtocolError("gdr_rdma: cudaSetDevice failed");
      }
      if (d_src != slot->device_ptr()) {
        const cudaError_t rc =
            stream ? cudaMemcpyAsync(slot->device_ptr(), d_src, bytes,
                                     cudaMemcpyDeviceToDevice, stream)
                   : cudaMemcpy(slot->device_ptr(), d_src, bytes,
                                cudaMemcpyDeviceToDevice);
        if (rc != cudaSuccess) {
          throw ProtocolError(std::string("gdr_rdma: D2D stage failed: ") +
                              cudaGetErrorString(rc));
        }
        if (stream) (void)cudaStreamSynchronize(stream);
      } else if (stream) {
        (void)cudaStreamSynchronize(stream);
      }
    }

    Value::Map transfer_info;
    transfer_info["remote_addr"] = Value(static_cast<int64_t>(slot->addr()));
    transfer_info["rkey"] = Value(static_cast<int64_t>(slot->rkey()));
    transfer_info["size"] = Value(static_cast<int64_t>(bytes));
    transfer_info["cuda_device"] = Value(cfg_.cuda_device);
    transfer_info["ib_dev"] = Value(cfg_.ib_dev);
    transfer_info["req_id"] = Value(request_id);

    Value::Map metadata;
    metadata["engine_id"] = Value(engine_id_);
    metadata["transport"] = Value("gdr_rdma");
    metadata["transfer_info"] = Value(std::move(transfer_info));
    auto credits_alias =
        std::shared_ptr<CreditAllocator>(shared_, &shared_->credit_alloc);
    return std::make_unique<GdrPutOperation>(Value(std::move(metadata)),
                                             std::move(credits_alias), credit);
  } catch (...) {
    shared_->credit_alloc.release(credit);
    throw;
  }
}

void GdrRdmaRelay::get_device(const Value& metadata,
                              const gdr::GdrDeviceBuffer& dst_buf,
                              size_t dst_offset) {
  const Value& info = require_field(metadata, "transfer_info");
  const uint64_t remote_addr =
      static_cast<uint64_t>(require_field(info, "remote_addr").as_int());
  const uint32_t rkey =
      static_cast<uint32_t>(require_field(info, "rkey").as_int());
  const int64_t size = require_field(info, "size").as_int();
  if (size < 0) throw ProtocolError("gdr_rdma: negative transfer size");
  if (dst_offset + static_cast<size_t>(size) > dst_buf.size()) {
    throw ProtocolError("gdr_rdma: destination GPU buffer too small");
  }
  if (size == 0) return;
  try {
    channel_->rdma_read_sync(dst_buf.addr() + dst_offset, dst_buf.lkey(),
                             remote_addr, rkey, static_cast<size_t>(size));
  } catch (const gdr::GdrError& e) {
    throw ProtocolError(e.what());
  }
}

std::unique_ptr<RelayOperation> GdrRdmaRelay::put(
    const Tensor& tensor, const std::string& request_id) {
  if (tensor.device != "cpu") {
    throw ProtocolError(
        "gdr_rdma Relay::put(Tensor) expects host tensor; use put_device() "
        "for zero-copy GPU HBM pointers");
  }
  const size_t bytes = tensor.bytes.size();
  if (bytes > slot_bytes_) {
    throw ProtocolError("gdr_rdma: tensor exceeds slot_size_mb limit");
  }
  const int64_t credit = shared_->credit_alloc.acquire();
  try {
    auto& slot = shared_->slots.at(static_cast<size_t>(credit));
    if (bytes > 0) {
      if (cudaSetDevice(cfg_.cuda_device) != cudaSuccess ||
          cudaMemcpy(slot->device_ptr(), tensor.bytes.data(), bytes,
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        throw ProtocolError("gdr_rdma: H2D upload into GPU MR slot failed");
      }
    }
    Value::Map transfer_info;
    transfer_info["remote_addr"] = Value(static_cast<int64_t>(slot->addr()));
    transfer_info["rkey"] = Value(static_cast<int64_t>(slot->rkey()));
    transfer_info["size"] = Value(static_cast<int64_t>(bytes));
    transfer_info["cuda_device"] = Value(cfg_.cuda_device);
    transfer_info["ib_dev"] = Value(cfg_.ib_dev);
    transfer_info["req_id"] = Value(request_id);

    Value::Map metadata;
    metadata["engine_id"] = Value(engine_id_);
    metadata["transport"] = Value("gdr_rdma");
    metadata["transfer_info"] = Value(std::move(transfer_info));
    auto credits_alias =
        std::shared_ptr<CreditAllocator>(shared_, &shared_->credit_alloc);
    return std::make_unique<GdrPutOperation>(Value(std::move(metadata)),
                                             std::move(credits_alias), credit);
  } catch (...) {
    shared_->credit_alloc.release(credit);
    throw;
  }
}

void GdrRdmaRelay::get(const Value& metadata, Tensor& dest) {
  const Value& info = require_field(metadata, "transfer_info");
  const int64_t size = require_field(info, "size").as_int();
  if (size < 0) throw ProtocolError("gdr_rdma: negative transfer size");
  if (static_cast<int64_t>(dest.bytes.size()) < size) {
    throw ProtocolError("gdr_rdma: destination tensor smaller than transfer");
  }
  if (size == 0) {
    dest.bytes.clear();
    return;
  }
  const int64_t credit = shared_->credit_alloc.acquire();
  try {
    auto& slot = shared_->slots.at(static_cast<size_t>(credit));
    get_device(metadata, *slot, 0);
    dest.bytes.assign(static_cast<size_t>(size), '\0');
    if (cudaSetDevice(cfg_.cuda_device) != cudaSuccess ||
        cudaMemcpy(dest.bytes.data(), slot->device_ptr(),
                   static_cast<size_t>(size),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      throw ProtocolError("gdr_rdma: D2H copy from GPU MR slot failed");
    }
    shared_->credit_alloc.release(credit);
  } catch (...) {
    shared_->credit_alloc.release(credit);
    throw;
  }
}

bool GdrRdmaRelay::is_healthy() const {
  std::lock_guard<std::mutex> lock(shared_->mu);
  return !shared_->failed;
}

void GdrRdmaRelay::close() {
  if (!shared_) return;
  shared_->credit_alloc.close();
  std::lock_guard<std::mutex> lock(shared_->mu);
  shared_->failed = true;
  if (shared_->failure.empty()) shared_->failure = "relay closed";
}

#endif  // UMMINFER_WITH_GDR_RDMA

std::unique_ptr<Relay> create_gdr_rdma_relay(
    const std::map<std::string, Value>& config) {
  const gdr::GdrTransportConfig cfg = gdr_config_from_map(config);
#if defined(UMMINFER_WITH_GDR_RDMA)
  auto it_id = config.find("engine_id");
  const std::string engine_id =
      (it_id == config.end()) ? "gdr_relay" : it_id->second.as_str();
  auto int_or = [&](const std::string& key, int fallback) {
    auto it = config.find(key);
    return (it == config.end()) ? fallback
                                : static_cast<int>(it->second.as_int());
  };
  return std::make_unique<GdrRdmaRelay>(engine_id, cfg,
                                        int_or("slot_size_mb", 256),
                                        int_or("credits", 2));
#else
  (void)cfg;
  throw ProtocolError(
      "gdr_rdma relay requires a Linux CUDA + libibverbs build with "
      "UMMINFER_WITH_GDR_RDMA");
#endif
}

}  // namespace umminfer
