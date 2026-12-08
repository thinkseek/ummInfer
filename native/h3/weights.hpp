// SPDX-License-Identifier: Apache-2.0
// safetensors -> device weight loading. BF16 and F32 bytes move straight from
// the mmap'd shards onto the GPU; FP8 mode quantizes on-device and keeps one
// per-tensor scale beside the quantized buffer.
#pragma once

#include "device.hpp"

#include <memory>
#include <string>

namespace umminfer::native_common {
class ShardedSafeTensors;
struct StTensor;
}  // namespace umminfer::native_common

namespace umminfer::h3 {

// One quantized matrix plus the device scale the cublasLt FP8 GEMM reads.
struct Fp8Weight {
  DeviceBuf w;          // Fp8, row-major PyTorch [out, in]
  DeviceBuf scale;      // one float on device
  float host_scale = 0.0f;
};

class WeightStore {
 public:
  WeightStore(H3Runtime& rt, const std::string& component_dir);
  ~WeightStore();
  WeightStore(const WeightStore&) = delete;
  WeightStore& operator=(const WeightStore&) = delete;

  bool contains(const std::string& key) const;

  // Direct dtype-preserving loads. The checkpoint key must match the buffer's
  // dtype (BF16 -> load_bf16, F32 -> load_f32).
  DeviceBuf load_bf16(const std::string& key);
  DeviceBuf load_f32(const std::string& key);
  // F32 checkpoint tensor downcast to BF16 on device (VAE block weights).
  DeviceBuf load_f32_as_bf16(const std::string& key);

  // FP8 quantization of any source tensor; shape is carried through.
  Fp8Weight load_fp8(const std::string& key);

 private:
  H3Runtime& rt_;
  std::unique_ptr<native_common::ShardedSafeTensors> st_;
};

}  // namespace umminfer::h3
