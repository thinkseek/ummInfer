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

// Blockwise 128x128 FP8 E4M3 weight for Hopper cuBLASLt BLK128x128 GEMM.
struct Fp8Blk128Weight {
  DeviceBuf w;          // Fp8 [n_out, k]
  DeviceBuf scales;     // F32 [n_out / 128, k / 128]
  int n_out = 0;
  int k = 0;
};

// Per-row FP8 E4M3 weight for high-precision single-stream W8A16 GEMV (AdaLN).
struct Fp8RowWeight {
  DeviceBuf w;          // Fp8, row-major [n_out, k]
  DeviceBuf scales;     // F32 [n_out]
  int n_out = 0;
  int k = 0;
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

  // Blockwise 128x128 FP8 quantization of a 2D BF16 weight [n_out, k].
  Fp8Blk128Weight load_fp8_blk128(const std::string& key);
  // Fused blockwise 128x128 FP8 quantization of concatenated Q/K/V BF16 weights.
  Fp8Blk128Weight load_fp8_blk128_qkv(const std::string& key_q,
                                      const std::string& key_k,
                                      const std::string& key_v);

  // Per-row FP8 E4M3 quantization of a 2D BF16 weight [n_out, k].
  Fp8RowWeight load_fp8_rowwise(const std::string& key);

  // Tensor-Parallel (TP=2) sharded FP8 weight loaders (exact 128x128 block alignment).
  Fp8Blk128Weight load_fp8_blk128_qkv_shard(const std::string& key_q,
                                            const std::string& key_k,
                                            const std::string& key_v,
                                            int tp_rank, int tp_size);
  Fp8Blk128Weight load_fp8_blk128_col_shard(const std::string& key, int tp_rank,
                                            int tp_size);
  Fp8Blk128Weight load_fp8_blk128_ff_proj_shard(const std::string& key,
                                                int tp_rank, int tp_size);
  Fp8RowWeight load_fp8_rowwise_adaln_shard(const std::string& key, int tp_rank,
                                            int tp_size, int modalities);
  DeviceBuf load_bf16_adaln_bias_shard(const std::string& key, int tp_rank,
                                       int tp_size, int modalities);

 private:
  H3Runtime& rt_;
  std::unique_ptr<native_common::ShardedSafeTensors> st_;
};

}  // namespace umminfer::h3
