// SPDX-License-Identifier: Apache-2.0
#include "weights.hpp"

#include "../common/safetensors_shard.hpp"
#include "kernels.hpp"

#include <stdexcept>

namespace umminfer::h3 {

WeightStore::WeightStore(H3Runtime& rt, const std::string& component_dir)
    : rt_(rt),
      st_(std::make_unique<native_common::ShardedSafeTensors>(component_dir)) {}

WeightStore::~WeightStore() = default;

bool WeightStore::contains(const std::string& key) const {
  return st_->contains(key);
}

static std::vector<int64_t> to_dims(const std::vector<size_t>& shape) {
  std::vector<int64_t> dims;
  dims.reserve(shape.size());
  for (size_t d : shape) dims.push_back(static_cast<int64_t>(d));
  return dims;
}

DeviceBuf WeightStore::load_bf16(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16")
    throw std::runtime_error("expected BF16 weight " + key + " got " +
                             t.dtype);
  DeviceBuf buf(to_dims(t.shape), DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(buf.data, st_->host_ptr(t),
                           t.byte_size, cudaMemcpyHostToDevice));
  return buf;
}

DeviceBuf WeightStore::load_f32(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "F32")
    throw std::runtime_error("expected F32 weight " + key + " got " +
                             t.dtype);
  DeviceBuf buf(to_dims(t.shape), DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(buf.data, st_->host_ptr(t),
                           t.byte_size, cudaMemcpyHostToDevice));
  return buf;
}

DeviceBuf WeightStore::load_f32_as_bf16(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "F32")
    throw std::runtime_error("expected F32 weight " + key + " got " +
                             t.dtype);
  const size_t n = native_common::ShardedSafeTensors::numel(t.shape);
  DeviceBuf f32(to_dims(t.shape), DType::kF32);
  H3_CUDA_CHECK(cudaMemcpy(f32.data, st_->host_ptr(t), t.byte_size,
                           cudaMemcpyHostToDevice));
  DeviceBuf bf(to_dims(t.shape), DType::kBF16);
  f32_to_bf16(f32.f32(), bf.bf16(), static_cast<int>(n), rt_.stream);
  return bf;
}

Fp8Weight WeightStore::load_fp8(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  const size_t n = native_common::ShardedSafeTensors::numel(t.shape);
  Fp8Weight out;
  out.w = DeviceBuf(to_dims(t.shape), DType::kFP8);
  out.scale = DeviceBuf({1}, DType::kF32);

  if (t.dtype == "BF16") {
    DeviceBuf src(to_dims(t.shape), DType::kBF16);
    H3_CUDA_CHECK(cudaMemcpy(src.data, st_->host_ptr(t), t.byte_size,
                             cudaMemcpyHostToDevice));
    out.host_scale = quantize_fp8_per_tensor_bf16(
        src.bf16(), out.w.fp8(), out.scale.f32(), static_cast<int>(n),
        rt_.stream);
  } else if (t.dtype == "F32") {
    DeviceBuf src(to_dims(t.shape), DType::kF32);
    H3_CUDA_CHECK(cudaMemcpy(src.data, st_->host_ptr(t), t.byte_size,
                             cudaMemcpyHostToDevice));
    out.host_scale = quantize_fp8_per_tensor(
        src.f32(), out.w.fp8(), out.scale.f32(), static_cast<int>(n),
        rt_.stream);
  } else {
    throw std::runtime_error("unsupported FP8 source dtype for " + key +
                             ": " + t.dtype);
  }
  return out;
}

}  // namespace umminfer::h3
