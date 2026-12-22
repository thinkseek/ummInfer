// SPDX-License-Identifier: Apache-2.0
// ummInfer Relay adapter and MessagePack wire schema for GPUDirect RDMA.
#pragma once

#include <map>
#include <memory>
#include <string>

#include "umminfer/proto/wire.hpp"
#include "umminfer/relay/gdr_transport.hpp"
#include "umminfer/relay/relay.hpp"

namespace umminfer {

// Converts GdrEndpointInfo to/from ummInfer's MessagePack Value schema.
Value gdr_endpoint_to_value(const gdr::GdrEndpointInfo& info);
gdr::GdrEndpointInfo gdr_endpoint_from_value(const Value& val);

// Parses GdrTransportConfig from the Relay factory config map.
gdr::GdrTransportConfig gdr_config_from_map(
    const std::map<std::string, Value>& config);

// Factory invoked by create_relay("gdr_rdma", config).
// Raises ProtocolError if built without UMMINFER_WITH_GDR_RDMA.
std::unique_ptr<Relay> create_gdr_rdma_relay(
    const std::map<std::string, Value>& config);

#if defined(UMMINFER_WITH_GDR_RDMA)

// GPUDirect RDMA Relay implementing both:
//   1. Native zero-copy device-to-device transfers (put_device / get_device)
//      directly across HBM3 <-> ConnectX NIC <-> RoCEv2 <-> ConnectX NIC <-> HBM3.
//   2. Standard ummInfer Relay::put / Relay::get contract with CreditAllocator
//      bounded GPU slots so existing pipeline stages interoperate cleanly.
class GdrRdmaRelay : public Relay {
 public:
  GdrRdmaRelay(std::string engine_id, gdr::GdrTransportConfig cfg,
               int slot_size_mb = 256, int credits = 2);
  ~GdrRdmaRelay() override;

  gdr::GdrEndpointInfo local_endpoint() const;
  void connect_peer(const gdr::GdrEndpointInfo& remote);
  bool is_connected() const;

  // Native zero-copy GPU-to-GPU publish: exposes `d_ptr` directly via RDMA rkey
  // (or copies D2D into the credit's pre-registered GPU slot when caller does
  // not hold an external MR). Returns metadata with remote_addr + rkey.
  std::unique_ptr<RelayOperation> put_device(const void* d_src, size_t bytes,
                                             const std::string& request_id,
                                             cudaStream_t stream = nullptr);

  // Native zero-copy GPU-to-GPU fetch: executes one-sided GPUDirect RDMA_READ
  // straight from sender HBM3 into `dst_buf` (pre-registered GPU HBM3 MR).
  void get_device(const Value& metadata, const gdr::GdrDeviceBuffer& dst_buf,
                  size_t dst_offset = 0);

  // Standard Relay interface (bounded CreditAllocator + pre-registered GPU slot).
  std::unique_ptr<RelayOperation> put(const Tensor& tensor,
                                      const std::string& request_id) override;
  void get(const Value& metadata, Tensor& dest) override;
  bool is_healthy() const override;
  void close() override;

  gdr::GdrRdmaChannel& channel() { return *channel_; }
  const gdr::GdrRdmaChannel& channel() const { return *channel_; }

 private:
  struct SharedState;
  std::string engine_id_;
  gdr::GdrTransportConfig cfg_;
  size_t slot_bytes_;
  std::unique_ptr<gdr::GdrRdmaChannel> channel_;
  std::shared_ptr<SharedState> shared_;
};

#endif  // UMMINFER_WITH_GDR_RDMA

}  // namespace umminfer
