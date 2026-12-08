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

Fp8Blk128Weight WeightStore::load_fp8_blk128(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16" || t.shape.size() != 2)
    throw std::runtime_error("expected 2D BF16 weight for blk128 FP8 " + key);
  const int n_out = static_cast<int>(t.shape[0]);
  const int k = static_cast<int>(t.shape[1]);
  if ((n_out % 128) != 0 || (k % 128) != 0)
    throw std::runtime_error("blk128 FP8 requires n_out,k % 128 == 0 for " +
                             key);
  DeviceBuf src(to_dims(t.shape), DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(src.data, st_->host_ptr(t), t.byte_size,
                           cudaMemcpyHostToDevice));
  Fp8Blk128Weight out;
  out.n_out = n_out;
  out.k = k;
  const int kb_pad = ((k / 128) + 3) & ~3;
  out.w = DeviceBuf({n_out, k}, DType::kFP8);
  out.scales = DeviceBuf({n_out / 128, kb_pad}, DType::kF32);
  out.scales.zeros_();
  quantize_bf16_to_fp8_blk128_h3(src.bf16(), out.w.fp8(), out.scales.f32(),
                                 n_out, k, rt_.stream);
  H3_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  return out;
}

Fp8Blk128Weight WeightStore::load_fp8_blk128_qkv(const std::string& key_q,
                                                 const std::string& key_k,
                                                 const std::string& key_v) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& tq = st_->info(key_q);
  const native_common::StTensor& tk = st_->info(key_k);
  const native_common::StTensor& tv = st_->info(key_v);
  if (tq.dtype != "BF16" || tk.dtype != "BF16" || tv.dtype != "BF16")
    throw std::runtime_error("expected BF16 QKV weights for blk128 FP8");
  const int n_each = static_cast<int>(tq.shape[0]);
  const int k = static_cast<int>(tq.shape[1]);
  const int n_out = 3 * n_each;
  DeviceBuf src({n_out, k}, DType::kBF16);
  const size_t slice_bytes = static_cast<size_t>(n_each) * k * sizeof(Bf16);
  H3_CUDA_CHECK(cudaMemcpy(src.data, st_->host_ptr(tq), slice_bytes,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(src.bf16() + static_cast<size_t>(n_each) * k,
                           st_->host_ptr(tk), slice_bytes,
                           cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(src.bf16() + static_cast<size_t>(2 * n_each) * k,
                           st_->host_ptr(tv), slice_bytes,
                           cudaMemcpyHostToDevice));
  Fp8Blk128Weight out;
  out.n_out = n_out;
  out.k = k;
  const int kb_pad = ((k / 128) + 3) & ~3;
  out.w = DeviceBuf({n_out, k}, DType::kFP8);
  out.scales = DeviceBuf({n_out / 128, kb_pad}, DType::kF32);
  out.scales.zeros_();
  quantize_bf16_to_fp8_blk128_h3(src.bf16(), out.w.fp8(), out.scales.f32(),
                                 n_out, k, rt_.stream);
  H3_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  return out;
}

Fp8RowWeight WeightStore::load_fp8_rowwise(const std::string& key) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16" || t.shape.size() != 2)
    throw std::runtime_error("expected 2D BF16 weight for rowwise FP8 " + key);
  const int n_out = static_cast<int>(t.shape[0]);
  const int k = static_cast<int>(t.shape[1]);
  DeviceBuf src(to_dims(t.shape), DType::kBF16);
  H3_CUDA_CHECK(cudaMemcpy(src.data, st_->host_ptr(t), t.byte_size,
                           cudaMemcpyHostToDevice));
  Fp8RowWeight out;
  out.n_out = n_out;
  out.k = k;
  out.w = DeviceBuf({n_out, k}, DType::kFP8);
  out.scales = DeviceBuf({n_out}, DType::kF32);
  quantize_bf16_to_fp8_rowwise_h3(src.bf16(), out.w.fp8(), out.scales.f32(),
                                  n_out, k, rt_.stream);
  H3_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  return out;
}

}  // namespace umminfer::h3
