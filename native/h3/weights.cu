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

Fp8Blk128Weight WeightStore::load_fp8_blk128_qkv_shard(const std::string& key_q,
                                                       const std::string& key_k,
                                                       const std::string& key_v,
                                                       int tp_rank,
                                                       int tp_size) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& tq = st_->info(key_q);
  const native_common::StTensor& tk = st_->info(key_k);
  const native_common::StTensor& tv = st_->info(key_v);
  if (tq.dtype != "BF16" || tk.dtype != "BF16" || tv.dtype != "BF16")
    throw std::runtime_error("expected BF16 QKV weights for TP shard");
  const int n_each = static_cast<int>(tq.shape[0]);
  const int k = static_cast<int>(tq.shape[1]);
  const int n_local = n_each / tp_size;
  if ((n_each % tp_size) != 0 || (n_local % 128) != 0 || (k % 128) != 0)
    throw std::runtime_error("QKV TP shard requires n_local,k % 128 == 0");
  const int n_out = 3 * n_local;
  DeviceBuf src({n_out, k}, DType::kBF16);
  const size_t slice_bytes = static_cast<size_t>(n_local) * k * sizeof(Bf16);
  const size_t src_off_bytes =
      static_cast<size_t>(tp_rank) * n_local * k * sizeof(Bf16);
  H3_CUDA_CHECK(cudaMemcpy(
      src.data, static_cast<const uint8_t*>(st_->host_ptr(tq)) + src_off_bytes,
      slice_bytes, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(
      src.bf16() + static_cast<size_t>(n_local) * k,
      static_cast<const uint8_t*>(st_->host_ptr(tk)) + src_off_bytes,
      slice_bytes, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(
      src.bf16() + static_cast<size_t>(2 * n_local) * k,
      static_cast<const uint8_t*>(st_->host_ptr(tv)) + src_off_bytes,
      slice_bytes, cudaMemcpyHostToDevice));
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

Fp8Blk128Weight WeightStore::load_fp8_blk128_col_shard(const std::string& key,
                                                       int tp_rank,
                                                       int tp_size) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16" || t.shape.size() != 2)
    throw std::runtime_error("expected 2D BF16 weight for col TP shard " + key);
  const int n_out = static_cast<int>(t.shape[0]);
  const int k_full = static_cast<int>(t.shape[1]);
  const int k_local = k_full / tp_size;
  if ((k_full % tp_size) != 0 || (n_out % 128) != 0 || (k_local % 128) != 0)
    throw std::runtime_error("col TP shard requires n_out,k_local % 128 == 0");
  DeviceBuf src({n_out, k_local}, DType::kBF16);
  const size_t col_off_bytes =
      static_cast<size_t>(tp_rank) * k_local * sizeof(Bf16);
  H3_CUDA_CHECK(cudaMemcpy2D(
      src.data, static_cast<size_t>(k_local) * sizeof(Bf16),
      static_cast<const uint8_t*>(st_->host_ptr(t)) + col_off_bytes,
      static_cast<size_t>(k_full) * sizeof(Bf16),
      static_cast<size_t>(k_local) * sizeof(Bf16), static_cast<size_t>(n_out),
      cudaMemcpyHostToDevice));
  Fp8Blk128Weight out;
  out.n_out = n_out;
  out.k = k_local;
  const int kb_pad = ((k_local / 128) + 3) & ~3;
  out.w = DeviceBuf({n_out, k_local}, DType::kFP8);
  out.scales = DeviceBuf({n_out / 128, kb_pad}, DType::kF32);
  out.scales.zeros_();
  quantize_bf16_to_fp8_blk128_h3(src.bf16(), out.w.fp8(), out.scales.f32(),
                                 n_out, k_local, rt_.stream);
  H3_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  return out;
}

Fp8Blk128Weight WeightStore::load_fp8_blk128_ff_proj_shard(
    const std::string& key, int tp_rank, int tp_size) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16" || t.shape.size() != 2)
    throw std::runtime_error("expected 2D BF16 weight for ff_proj TP shard");
  const int n_full = static_cast<int>(t.shape[0]);  // 2 * ffn_dim
  const int k = static_cast<int>(t.shape[1]);
  const int ffn_full = n_full / 2;
  const int ffn_local = ffn_full / tp_size;
  if ((n_full % 2) != 0 || (ffn_full % tp_size) != 0 ||
      (ffn_local % 128) != 0 || (k % 128) != 0)
    throw std::runtime_error("ff_proj TP shard alignment mismatch");
  const int n_out = 2 * ffn_local;
  DeviceBuf src({n_out, k}, DType::kBF16);
  const size_t half_bytes = static_cast<size_t>(ffn_local) * k * sizeof(Bf16);
  const auto* base = static_cast<const uint8_t*>(st_->host_ptr(t));
  const size_t up_off = static_cast<size_t>(tp_rank) * ffn_local * k * sizeof(Bf16);
  const size_t gate_off =
      static_cast<size_t>(ffn_full + tp_rank * ffn_local) * k * sizeof(Bf16);
  H3_CUDA_CHECK(
      cudaMemcpy(src.data, base + up_off, half_bytes, cudaMemcpyHostToDevice));
  H3_CUDA_CHECK(cudaMemcpy(src.bf16() + static_cast<size_t>(ffn_local) * k,
                           base + gate_off, half_bytes,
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

Fp8RowWeight WeightStore::load_fp8_rowwise_adaln_shard(const std::string& key,
                                                       int tp_rank, int tp_size,
                                                       int modalities) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16" || t.shape.size() != 2)
    throw std::runtime_error("expected 2D BF16 adaln weight for TP shard");
  const int n_full = static_cast<int>(t.shape[0]);
  const int k = static_cast<int>(t.shape[1]);
  const int per_mod = n_full / modalities;
  const int per_mod_local = per_mod / tp_size;
  const int n_local = modalities * per_mod_local;
  DeviceBuf src({n_local, k}, DType::kBF16);
  const auto* base = static_cast<const uint8_t*>(st_->host_ptr(t));
  const size_t chunk_bytes =
      static_cast<size_t>(per_mod_local) * k * sizeof(Bf16);
  for (int m = 0; m < modalities; ++m) {
    const size_t src_off =
        static_cast<size_t>(m * per_mod + tp_rank * per_mod_local) * k *
        sizeof(Bf16);
    H3_CUDA_CHECK(cudaMemcpy(
        src.bf16() + static_cast<size_t>(m) * per_mod_local * k, base + src_off,
        chunk_bytes, cudaMemcpyHostToDevice));
  }
  Fp8RowWeight out;
  out.n_out = n_local;
  out.k = k;
  out.w = DeviceBuf({n_local, k}, DType::kFP8);
  out.scales = DeviceBuf({n_local}, DType::kF32);
  quantize_bf16_to_fp8_rowwise_h3(src.bf16(), out.w.fp8(), out.scales.f32(),
                                  n_local, k, rt_.stream);
  H3_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  return out;
}

DeviceBuf WeightStore::load_bf16_adaln_bias_shard(const std::string& key,
                                                  int tp_rank, int tp_size,
                                                  int modalities) {
  H3_CUDA_CHECK(cudaSetDevice(rt_.device));
  const native_common::StTensor& t = st_->info(key);
  if (t.dtype != "BF16")
    throw std::runtime_error("expected BF16 adaln bias for TP shard");
  const int n_full = static_cast<int>(t.shape[0]);
  const int per_mod = n_full / modalities;
  const int per_mod_local = per_mod / tp_size;
  const int n_local = modalities * per_mod_local;
  DeviceBuf buf({n_local}, DType::kBF16);
  const auto* base = static_cast<const uint8_t*>(st_->host_ptr(t));
  const size_t chunk_bytes = static_cast<size_t>(per_mod_local) * sizeof(Bf16);
  for (int m = 0; m < modalities; ++m) {
    const size_t src_off =
        static_cast<size_t>(m * per_mod + tp_rank * per_mod_local) *
        sizeof(Bf16);
    H3_CUDA_CHECK(cudaMemcpy(
        buf.bf16() + static_cast<size_t>(m) * per_mod_local, base + src_off,
        chunk_bytes, cudaMemcpyHostToDevice));
  }
  return buf;
}

}  // namespace umminfer::h3
