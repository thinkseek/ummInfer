// SPDX-License-Identifier: Apache-2.0
#include "dsv41_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace umminfer::deepseek_v41 {
namespace {

#define DSV41_WT_CUDA_CHECK(expr)                                            \
  do {                                                                       \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
      std::ostringstream _oss;                                               \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "        \
           << cudaGetErrorString(_e);                                        \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

// Reusable host pinned + device staging scratch so loading 384 experts across
// 40 layers does ZERO per-expert cudaMalloc/cudaFree thrash.
struct StagingScratch {
  uint8_t* h_buf_a = nullptr;
  size_t h_cap_a = 0;
  uint8_t* h_buf_b = nullptr;
  size_t h_cap_b = 0;
  uint8_t* d_buf_a = nullptr;
  size_t d_cap_a = 0;
  uint8_t* d_buf_b = nullptr;
  size_t d_cap_b = 0;
  uint8_t* d_buf_c = nullptr;
  size_t d_cap_c = 0;
  uint8_t* d_buf_d = nullptr;
  size_t d_cap_d = 0;

  ~StagingScratch() {
    if (h_buf_a) cudaFreeHost(h_buf_a);
    if (h_buf_b) cudaFreeHost(h_buf_b);
    if (d_buf_a) cudaFree(d_buf_a);
    if (d_buf_b) cudaFree(d_buf_b);
    if (d_buf_c) cudaFree(d_buf_c);
    if (d_buf_d) cudaFree(d_buf_d);
  }

  static void ensure_host(uint8_t*& p, size_t& cap, size_t need) {
    if (need <= cap) return;
    if (p) cudaFreeHost(p);
    cap = std::max(need, cap * 2);
    DSV41_WT_CUDA_CHECK(cudaMallocHost(&p, cap));
  }

  static void ensure_dev(uint8_t*& p, size_t& cap, size_t need) {
    if (need <= cap) return;
    if (p) cudaFree(p);
    cap = std::max(need, cap * 2);
    DSV41_WT_CUDA_CHECK(cudaMalloc(&p, cap));
  }
};

class RankLoader {
 public:
  RankLoader(const Dsv41Config& cfg, const Dsv41Safetensors& st,
             const Dsv41WeightLoadOptions& opts, Dsv41RankWeightStore& store)
      : cfg_(cfg), st_(st), opts_(opts), store_(store) {
    DSV41_WT_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    DSV41_WT_CUDA_CHECK(cudaStreamCreate(&stream_));
    tiervq_dir_ = opts_.tiervq_dir;
    if (tiervq_dir_.empty()) {
      if (const char* env = std::getenv("UMM_DSV41_TIERVQ_DIR")) {
        tiervq_dir_ = env;
      }
    }
    if (!tiervq_dir_.empty()) {
      init_tiervq_meta();
    }
  }

  ~RankLoader() {
    if (stream_) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
  }

  template <typename T>
  T* alloc_dev(size_t count) {
    const size_t bytes = count * sizeof(T);
    void* ptr = nullptr;
    DSV41_WT_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    store_.device_allocs.push_back(ptr);
    store_.total_vram_bytes += bytes;
    return static_cast<T*>(ptr);
  }

  const Dsv41Safetensors& st_for(const std::string& name) const {
    return (override_st_ && override_st_->contains(name)) ? *override_st_ : st_;
  }

  uint16_t* load_bf16(const std::string& name, const TpSliceSpec& spec) {
    const auto& src_st = st_for(name);
    const auto& info = src_st.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("expected BF16 tensor: " + name);
    }
    const size_t bytes = Dsv41Safetensors::sliced_bytes(info, spec);
    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a, bytes);
    src_st.read_tensor_tp_slice(info, spec, scratch_.h_buf_a, bytes,
                                opts_.prefer_pread);
    uint16_t* d = alloc_dev<uint16_t>(bytes / 2);
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(d, scratch_.h_buf_a, bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return d;
  }

  float* load_f32(const std::string& name, const TpSliceSpec& spec) {
    const auto& src_st = st_for(name);
    const auto& info = src_st.info(name);
    if (info.dtype != Dsv41DType::F32) {
      throw std::invalid_argument("expected F32 tensor: " + name);
    }
    const size_t bytes = Dsv41Safetensors::sliced_bytes(info, spec);
    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a, bytes);
    src_st.read_tensor_tp_slice(info, spec, scratch_.h_buf_a, bytes,
                                opts_.prefer_pread);
    float* d = alloc_dev<float>(bytes / 4);
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(d, scratch_.h_buf_a, bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return d;
  }

  // Promote a BF16 tensor on disk to FP32 on device (compressor L2/8/14, confidence_head).
  float* load_bf16_as_f32(const std::string& name, const TpSliceSpec& spec) {
    const auto& info = st_.info(name);
    if (info.dtype != Dsv41DType::BF16) {
      throw std::invalid_argument("expected BF16 tensor for F32 promotion: " + name);
    }
    const size_t bf16_bytes = Dsv41Safetensors::sliced_bytes(info, spec);
    const size_t elems = bf16_bytes / 2;
    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a, bf16_bytes);
    StagingScratch::ensure_host(scratch_.h_buf_b, scratch_.h_cap_b, elems * 4);
    st_.read_tensor_tp_slice(info, spec, scratch_.h_buf_a, bf16_bytes,
                             opts_.prefer_pread);
    const auto* src = reinterpret_cast<const uint16_t*>(scratch_.h_buf_a);
    auto* dst = reinterpret_cast<float*>(scratch_.h_buf_b);
    for (size_t i = 0; i < elems; ++i) dst[i] = bf16_bits_to_float(src[i]);
    float* d = alloc_dev<float>(elems);
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(d, dst, elems * 4,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return d;
  }

  // Load a single MXFP8 linear (weight F8_E4M3 + scale F8_E8M0) into Mxfp8TcWeight.
  Mxfp8TcWeight load_mxfp8(const std::string& w_name, const std::string& s_name,
                           const TpSliceSpec& spec) {
    const auto& wst = st_for(w_name);
    const auto& sst = st_for(s_name);
    const auto& wi = wst.info(w_name);
    const auto& si = sst.info(s_name);
    if (wi.dtype != Dsv41DType::F8_E4M3 || si.dtype != Dsv41DType::F8_E8M0) {
      throw std::invalid_argument("unexpected MXFP8 dtype for " + w_name);
    }
    const auto w_sh = Dsv41Safetensors::sliced_shape(wi, spec);
    const auto s_sh = Dsv41Safetensors::sliced_shape(si, spec);
    const int n = static_cast<int>(w_sh.at(0));
    const int k = static_cast<int>(w_sh.at(1));
    if (n % 32 != 0 || k % 32 != 0 ||
        static_cast<int>(s_sh.at(0)) != n / 32 ||
        static_cast<int>(s_sh.at(1)) != k / 32) {
      throw std::invalid_argument("MXFP8 shape/scale mismatch for " + w_name);
    }

    const size_t w_bytes = mxfp8_tc_weight_bytes(n, k);
    const size_t s_bytes = mxfp8_tc_scale_bytes(n, k);
    Mxfp8TcWeight out;
    out.n = n;
    out.k = k;
    out.w_tc = alloc_dev<uint4>(w_bytes / sizeof(uint4));
    out.scale_tc = alloc_dev<uint8_t>(s_bytes);

    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a, w_bytes);
    StagingScratch::ensure_host(scratch_.h_buf_b, scratch_.h_cap_b, s_bytes);
    wst.read_tensor_tp_slice(wi, spec, scratch_.h_buf_a, w_bytes,
                             opts_.prefer_pread);
    sst.read_tensor_tp_slice(si, spec, scratch_.h_buf_b, s_bytes,
                             opts_.prefer_pread);

#if DSV41_HAS_KERNEL_TYPES_HEADER
    if (opts_.run_tc_repack) {
      StagingScratch::ensure_dev(scratch_.d_buf_a, scratch_.d_cap_a, w_bytes);
      StagingScratch::ensure_dev(scratch_.d_buf_b, scratch_.d_cap_b, s_bytes);
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                          w_bytes, cudaMemcpyHostToDevice,
                                          stream_));
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                          s_bytes, cudaMemcpyHostToDevice,
                                          stream_));
      umminfer::dsv41::kernels::repack_mxfp8_tc(
          scratch_.d_buf_a, scratch_.d_buf_b, out, stream_);
      DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      return out;
    }
#endif
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(out.w_tc, scratch_.h_buf_a, w_bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(out.scale_tc, scratch_.h_buf_b, s_bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
  }

  // Load and vertically fuse two MXFP8 linears [n_a, k] + [n_b, k] -> [n_a + n_b, k].
  Mxfp8TcWeight load_mxfp8_fused2(const std::string& wa_name,
                                  const std::string& sa_name,
                                  const std::string& wb_name,
                                  const std::string& sb_name,
                                  const TpSliceSpec& spec) {
    const auto& wast = st_for(wa_name);
    const auto& sast = st_for(sa_name);
    const auto& wbst = st_for(wb_name);
    const auto& sbst = st_for(sb_name);
    const auto& wai = wast.info(wa_name);
    const auto& sai = sast.info(sa_name);
    const auto& wbi = wbst.info(wb_name);
    const auto& sbi = sbst.info(sb_name);
    const auto wa_sh = Dsv41Safetensors::sliced_shape(wai, spec);
    const auto wb_sh = Dsv41Safetensors::sliced_shape(wbi, spec);
    const int n_a = static_cast<int>(wa_sh.at(0));
    const int n_b = static_cast<int>(wb_sh.at(0));
    const int k = static_cast<int>(wa_sh.at(1));
    if (static_cast<int>(wb_sh.at(1)) != k) {
      throw std::invalid_argument("fused2 MXFP8 k mismatch: " + wa_name);
    }
    const int n = n_a + n_b;
    const size_t wa_bytes = mxfp8_tc_weight_bytes(n_a, k);
    const size_t wb_bytes = mxfp8_tc_weight_bytes(n_b, k);
    const size_t sa_bytes = mxfp8_tc_scale_bytes(n_a, k);
    const size_t sb_bytes = mxfp8_tc_scale_bytes(n_b, k);

    Mxfp8TcWeight out;
    out.n = n;
    out.k = k;
    out.w_tc = alloc_dev<uint4>((wa_bytes + wb_bytes) / sizeof(uint4));
    out.scale_tc = alloc_dev<uint8_t>(sa_bytes + sb_bytes);

    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a,
                                wa_bytes + wb_bytes);
    StagingScratch::ensure_host(scratch_.h_buf_b, scratch_.h_cap_b,
                                sa_bytes + sb_bytes);
    wast.read_tensor_tp_slice(wai, spec, scratch_.h_buf_a, wa_bytes,
                              opts_.prefer_pread);
    wbst.read_tensor_tp_slice(wbi, spec, scratch_.h_buf_a + wa_bytes, wb_bytes,
                              opts_.prefer_pread);
    sast.read_tensor_tp_slice(sai, spec, scratch_.h_buf_b, sa_bytes,
                              opts_.prefer_pread);
    sbst.read_tensor_tp_slice(sbi, spec, scratch_.h_buf_b + sa_bytes, sb_bytes,
                              opts_.prefer_pread);

#if DSV41_HAS_KERNEL_TYPES_HEADER
    if (opts_.run_tc_repack) {
      StagingScratch::ensure_dev(scratch_.d_buf_a, scratch_.d_cap_a,
                                 wa_bytes + wb_bytes);
      StagingScratch::ensure_dev(scratch_.d_buf_b, scratch_.d_cap_b,
                                 sa_bytes + sb_bytes);
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                          wa_bytes + wb_bytes,
                                          cudaMemcpyHostToDevice, stream_));
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                          sa_bytes + sb_bytes,
                                          cudaMemcpyHostToDevice, stream_));
      umminfer::dsv41::kernels::repack_mxfp8_fused2_tc(
          scratch_.d_buf_a, scratch_.d_buf_b, n_a,
          scratch_.d_buf_a + wa_bytes, scratch_.d_buf_b + sa_bytes, n_b, out,
          stream_);
      DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      return out;
    }
#endif
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(out.w_tc, scratch_.h_buf_a,
                                        wa_bytes + wb_bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(out.scale_tc, scratch_.h_buf_b,
                                        sa_bytes + sb_bytes,
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
  }

  // Load all routed MXFP4 experts for one MoE layer (384 backbone or 128 DSpark)
  // sharded along inter_loc = moe_intermediate_size / tp_size (576 at TP=4).
  Mxfp4MoeTcWeight load_mxfp4_moe_subset(const std::string& pfx,
                                         const std::vector<int>& expert_ids) {
    const int num_experts = static_cast<int>(expert_ids.size());
    const int hidden = cfg_.text_config.hidden_size;
    const int inter = cfg_.text_config.moe_intermediate_size;
    if (inter % opts_.tp_size != 0) {
      throw std::invalid_argument("moe_intermediate_size not divisible by tp_size");
    }
    const int inter_loc = inter / opts_.tp_size;
    const auto row_spec = TpSliceSpec::row(opts_.tp_rank, opts_.tp_size);
    const auto col_spec = TpSliceSpec::col(opts_.tp_rank, opts_.tp_size);

    Mxfp4MoeTcWeight dst;
    dst.num_experts = num_experts;
    dst.hidden = hidden;
    dst.inter_loc = inter_loc;

    const size_t w13_total = mxfp4_moe_w13_bytes(num_experts, hidden, inter_loc);
    const size_t s13_total = mxfp4_moe_s13_bytes(num_experts, hidden, inter_loc);
    const size_t w2_total = mxfp4_moe_w2_bytes(num_experts, hidden, inter_loc);
    const size_t s2_total = mxfp4_moe_s2_bytes(num_experts, hidden, inter_loc);

    dst.w13_tc = alloc_dev<uint4>(w13_total / sizeof(uint4));
    dst.s13_tc = alloc_dev<uint2>(s13_total / sizeof(uint2));
    dst.w2_tc = alloc_dev<uint4>(w2_total / sizeof(uint4));
    dst.s2_tc = alloc_dev<uint2>(s2_total / sizeof(uint2));

    const size_t w1_e = static_cast<size_t>(inter_loc) * (hidden / 2);
    const size_t s1_e = static_cast<size_t>(inter_loc) * (hidden / 32);
    const size_t w2_e = static_cast<size_t>(hidden) * (inter_loc / 2);
    const size_t s2_e = static_cast<size_t>(hidden) * (inter_loc / 32);

    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a,
                                std::max(2 * w1_e, w2_e));
    StagingScratch::ensure_host(scratch_.h_buf_b, scratch_.h_cap_b,
                                std::max(2 * s1_e, s2_e));
#if DSV41_HAS_KERNEL_TYPES_HEADER
    if (opts_.run_tc_repack) {
      StagingScratch::ensure_dev(scratch_.d_buf_a, scratch_.d_cap_a,
                                 std::max(w1_e, w2_e));
      StagingScratch::ensure_dev(scratch_.d_buf_b, scratch_.d_cap_b,
                                 std::max(s1_e, s2_e));
      StagingScratch::ensure_dev(scratch_.d_buf_c, scratch_.d_cap_c, w1_e);
      StagingScratch::ensure_dev(scratch_.d_buf_d, scratch_.d_cap_d, s1_e);
    }
#endif

    for (int e = 0; e < num_experts; ++e) {
      const int src_e = expert_ids[static_cast<size_t>(e)];
      const std::string ep = pfx + ".experts." + std::to_string(src_e) + ".";
      st_.read_tensor_tp_slice(ep + "w1.weight", row_spec, scratch_.h_buf_a,
                               w1_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w3.weight", row_spec,
                               scratch_.h_buf_a + w1_e, w1_e,
                               opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w1.scale", row_spec, scratch_.h_buf_b,
                               s1_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w3.scale", row_spec,
                               scratch_.h_buf_b + s1_e, s1_e,
                               opts_.prefer_pread);

#if DSV41_HAS_KERNEL_TYPES_HEADER
      if (opts_.run_tc_repack) {
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                            w1_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_c,
                                            scratch_.h_buf_a + w1_e, w1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                            s1_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_d,
                                            scratch_.h_buf_b + s1_e, s1_e,
                                            cudaMemcpyHostToDevice, stream_));
        umminfer::dsv41::kernels::repack_mxfp4_moe_w13_tc(
            scratch_.d_buf_a, scratch_.d_buf_b, scratch_.d_buf_c,
            scratch_.d_buf_d, dst, e, stream_);
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      } else
#endif
      {
        uint8_t* w13_dst =
            reinterpret_cast<uint8_t*>(dst.w13_tc) + e * (2 * w1_e);
        uint8_t* s13_dst =
            reinterpret_cast<uint8_t*>(dst.s13_tc) + e * (2 * s1_e);
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(w13_dst, scratch_.h_buf_a, 2 * w1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(s13_dst, scratch_.h_buf_b, 2 * s1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }

      st_.read_tensor_tp_slice(ep + "w2.weight", col_spec, scratch_.h_buf_a,
                               w2_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w2.scale", col_spec, scratch_.h_buf_b,
                               s2_e, opts_.prefer_pread);
#if DSV41_HAS_KERNEL_TYPES_HEADER
      if (opts_.run_tc_repack) {
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                            w2_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                            s2_e, cudaMemcpyHostToDevice,
                                            stream_));
        umminfer::dsv41::kernels::repack_mxfp4_moe_w2_tc(
            scratch_.d_buf_a, scratch_.d_buf_b, dst, e, stream_);
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      } else
#endif
      {
        uint8_t* w2_dst = reinterpret_cast<uint8_t*>(dst.w2_tc) + e * w2_e;
        uint8_t* s2_dst = reinterpret_cast<uint8_t*>(dst.s2_tc) + e * s2_e;
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(w2_dst, scratch_.h_buf_a, w2_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(s2_dst, scratch_.h_buf_b, s2_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }
    }
    return dst;
  }

  void init_tiervq_meta() {
    std::ifstream mf(tiervq_dir_ + "/meta.json");
    if (!mf) {
      throw std::runtime_error("TierVQ: cannot open " + tiervq_dir_ + "/meta.json");
    }
    nlohmann::json mj = nlohmann::json::parse(mf);
    tiervq_hot_k_ = mj.at("hot_k").get<int>();
    tiervq_num_cold_ = mj.at("num_cold").get<int>();
    tiervq_cold_bytes_ = mj.at("cold_expert_bytes").get<size_t>();
    const int n_layers = mj.at("num_layers").get<int>();
    const int n_exp = mj.at("num_experts").get<int>();

    std::vector<float> cb(256 * 8);
    {
      std::ifstream cf(tiervq_dir_ + "/codebook_f32.bin", std::ios::binary);
      if (!cf.read(reinterpret_cast<char*>(cb.data()), cb.size() * sizeof(float))) {
        throw std::runtime_error("TierVQ: failed reading codebook_f32.bin");
      }
    }
    store_.global.tiervq_codebook = alloc_dev<float>(cb.size());
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(store_.global.tiervq_codebook, cb.data(),
                                        cb.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));

    tiervq_orders_.resize(static_cast<size_t>(n_layers) * n_exp);
    {
      std::ifstream hf(tiervq_dir_ + "/hot_order.bin", std::ios::binary);
      if (!hf.read(reinterpret_cast<char*>(tiervq_orders_.data()),
                   tiervq_orders_.size() * sizeof(int32_t))) {
        throw std::runtime_error("TierVQ: failed reading hot_order.bin");
      }
    }
    tiervq_bias_delta_.assign(static_cast<size_t>(n_layers) * n_exp, 0.0f);
    {
      std::ifstream bf(tiervq_dir_ + "/gate_bias_delta.bin", std::ios::binary);
      if (bf) {
        bf.read(reinterpret_cast<char*>(tiervq_bias_delta_.data()),
                tiervq_bias_delta_.size() * sizeof(float));
      }
    }
    store_.tiervq_enabled = true;
    store_.tiervq_hot_k = tiervq_hot_k_;

    // Optional offline-merged distilled weight override (0 extra runtime bytes/FLOPs!)
    const std::string ov_path = tiervq_dir_ + "/override.safetensors";
    std::ifstream ov_check(ov_path, std::ios::binary);
    if (ov_check.good()) {
      ov_check.close();
      SafetensorsOpenOptions ov_opts;
      ov_opts.use_mmap = true;
      ov_opts.only_shard_files = {"override.safetensors"};
      override_st_ = std::make_unique<Dsv41Safetensors>(tiervq_dir_, ov_opts);
    }
  }

  TierVqColdLayerWeight load_tiervq_cold_layer(int layer_id, int n_experts) {
    const int32_t* ord =
        tiervq_orders_.data() + static_cast<size_t>(layer_id) * n_experts;
    std::vector<int32_t> o2h(static_cast<size_t>(n_experts), -1);
    std::vector<int32_t> o2c(static_cast<size_t>(n_experts), -1);
    for (int i = 0; i < tiervq_hot_k_; ++i) {
      o2h[static_cast<size_t>(ord[i])] = i;
    }
    std::vector<int> local_cold_positions;
    local_cold_positions.reserve(static_cast<size_t>(tiervq_num_cold_ / opts_.tp_size + 1));
    for (int c = 0; c < tiervq_num_cold_; ++c) {
      if ((c % opts_.tp_size) == opts_.tp_rank) {
        const int eid = ord[tiervq_hot_k_ + c];
        o2c[static_cast<size_t>(eid)] = static_cast<int32_t>(local_cold_positions.size());
        local_cold_positions.push_back(c);
      }
    }
    const int num_local = static_cast<int>(local_cold_positions.size());
    int32_t* d_o2h = alloc_dev<int32_t>(o2h.size());
    int32_t* d_o2c = alloc_dev<int32_t>(o2c.size());
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(d_o2h, o2h.data(),
                                        o2h.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_));
    DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(d_o2c, o2c.data(),
                                        o2c.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_));

    const size_t total_bytes = static_cast<size_t>(num_local) * tiervq_cold_bytes_;
    uint8_t* d_blobs = alloc_dev<uint8_t>(total_bytes);
    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a, tiervq_cold_bytes_);

    char fname[64];
    std::snprintf(fname, sizeof(fname), "/layer_%02d_cold.bin", layer_id);
    std::ifstream cf(tiervq_dir_ + fname, std::ios::binary);
    if (!cf) {
      throw std::runtime_error("TierVQ: cannot open " + tiervq_dir_ + fname);
    }
    for (int i = 0; i < num_local; ++i) {
      const int c_pos = local_cold_positions[static_cast<size_t>(i)];
      cf.seekg(static_cast<std::streamoff>(static_cast<size_t>(c_pos) * tiervq_cold_bytes_));
      if (!cf.read(reinterpret_cast<char*>(scratch_.h_buf_a),
                   static_cast<std::streamsize>(tiervq_cold_bytes_))) {
        throw std::runtime_error("TierVQ: short read in " + tiervq_dir_ + fname);
      }
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(
          d_blobs + static_cast<size_t>(i) * tiervq_cold_bytes_,
          scratch_.h_buf_a, tiervq_cold_bytes_, cudaMemcpyHostToDevice, stream_));
      DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    TierVqColdLayerWeight cw;
    cw.cold_blobs = d_blobs;
    cw.orig_to_hot = d_o2h;
    cw.orig_to_cold = d_o2c;
    cw.codebook = store_.global.tiervq_codebook;
    cw.hot_k = tiervq_hot_k_;
    cw.num_local_cold = num_local;
    cw.hidden = cfg_.text_config.hidden_size;
    cw.inter = cfg_.text_config.moe_intermediate_size;
    return cw;
  }

  Mxfp4MoeTcWeight load_mxfp4_moe(const std::string& pfx, int num_experts) {
    const int hidden = cfg_.text_config.hidden_size;
    const int inter = cfg_.text_config.moe_intermediate_size;
    if (inter % opts_.tp_size != 0) {
      throw std::invalid_argument("moe_intermediate_size not divisible by tp_size");
    }
    const int inter_loc = inter / opts_.tp_size;
    const auto row_spec = TpSliceSpec::row(opts_.tp_rank, opts_.tp_size);
    const auto col_spec = TpSliceSpec::col(opts_.tp_rank, opts_.tp_size);

    Mxfp4MoeTcWeight dst;
    dst.num_experts = num_experts;
    dst.hidden = hidden;
    dst.inter_loc = inter_loc;

    const size_t w13_total = mxfp4_moe_w13_bytes(num_experts, hidden, inter_loc);
    const size_t s13_total = mxfp4_moe_s13_bytes(num_experts, hidden, inter_loc);
    const size_t w2_total = mxfp4_moe_w2_bytes(num_experts, hidden, inter_loc);
    const size_t s2_total = mxfp4_moe_s2_bytes(num_experts, hidden, inter_loc);

    dst.w13_tc = alloc_dev<uint4>(w13_total / sizeof(uint4));
    dst.s13_tc = alloc_dev<uint2>(s13_total / sizeof(uint2));
    dst.ws2_13 = alloc_dev<float>(static_cast<size_t>(num_experts));
    dst.w2_tc = alloc_dev<uint4>(w2_total / sizeof(uint4));
    dst.s2_tc = alloc_dev<uint2>(s2_total / sizeof(uint2));
    dst.ws2_2 = alloc_dev<float>(static_cast<size_t>(num_experts));

    const size_t w1_e = static_cast<size_t>(inter_loc) * (hidden / 2);
    const size_t s1_e = static_cast<size_t>(inter_loc) * (hidden / 32);
    const size_t w2_e = static_cast<size_t>(hidden) * (inter_loc / 2);
    const size_t s2_e = static_cast<size_t>(hidden) * (inter_loc / 32);

    StagingScratch::ensure_host(scratch_.h_buf_a, scratch_.h_cap_a,
                                std::max(2 * w1_e, w2_e));
    StagingScratch::ensure_host(scratch_.h_buf_b, scratch_.h_cap_b,
                                std::max(2 * s1_e, s2_e));
#if DSV41_HAS_KERNEL_TYPES_HEADER
    if (opts_.run_tc_repack) {
      StagingScratch::ensure_dev(scratch_.d_buf_a, scratch_.d_cap_a,
                                 std::max(w1_e, w2_e));
      StagingScratch::ensure_dev(scratch_.d_buf_b, scratch_.d_cap_b,
                                 std::max(s1_e, s2_e));
      StagingScratch::ensure_dev(scratch_.d_buf_c, scratch_.d_cap_c, w1_e);
      StagingScratch::ensure_dev(scratch_.d_buf_d, scratch_.d_cap_d, s1_e);
    }
#endif

    for (int e = 0; e < num_experts; ++e) {
      const std::string ep = pfx + ".experts." + std::to_string(e) + ".";
      st_.read_tensor_tp_slice(ep + "w1.weight", row_spec, scratch_.h_buf_a,
                               w1_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w3.weight", row_spec,
                               scratch_.h_buf_a + w1_e, w1_e,
                               opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w1.scale", row_spec, scratch_.h_buf_b,
                               s1_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w3.scale", row_spec,
                               scratch_.h_buf_b + s1_e, s1_e,
                               opts_.prefer_pread);

#if DSV41_HAS_KERNEL_TYPES_HEADER
      if (opts_.run_tc_repack) {
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                            w1_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_c,
                                            scratch_.h_buf_a + w1_e, w1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                            s1_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_d,
                                            scratch_.h_buf_b + s1_e, s1_e,
                                            cudaMemcpyHostToDevice, stream_));
        umminfer::dsv41::kernels::repack_mxfp4_moe_w13_tc(
            scratch_.d_buf_a, scratch_.d_buf_b, scratch_.d_buf_c,
            scratch_.d_buf_d, dst, e, stream_);
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      } else
#endif
      {
        uint8_t* w13_dst =
            reinterpret_cast<uint8_t*>(dst.w13_tc) + e * (2 * w1_e);
        uint8_t* s13_dst =
            reinterpret_cast<uint8_t*>(dst.s13_tc) + e * (2 * s1_e);
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(w13_dst, scratch_.h_buf_a, 2 * w1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(s13_dst, scratch_.h_buf_b, 2 * s1_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }

      st_.read_tensor_tp_slice(ep + "w2.weight", col_spec, scratch_.h_buf_a,
                               w2_e, opts_.prefer_pread);
      st_.read_tensor_tp_slice(ep + "w2.scale", col_spec, scratch_.h_buf_b,
                               s2_e, opts_.prefer_pread);
#if DSV41_HAS_KERNEL_TYPES_HEADER
      if (opts_.run_tc_repack) {
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_a, scratch_.h_buf_a,
                                            w2_e, cudaMemcpyHostToDevice,
                                            stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_buf_b, scratch_.h_buf_b,
                                            s2_e, cudaMemcpyHostToDevice,
                                            stream_));
        umminfer::dsv41::kernels::repack_mxfp4_moe_w2_tc(
            scratch_.d_buf_a, scratch_.d_buf_b, dst, e, stream_);
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      } else
#endif
      {
        uint8_t* w2_dst = reinterpret_cast<uint8_t*>(dst.w2_tc) + e * w2_e;
        uint8_t* s2_dst = reinterpret_cast<uint8_t*>(dst.s2_tc) + e * s2_e;
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(w2_dst, scratch_.h_buf_a, w2_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(s2_dst, scratch_.h_buf_b, s2_e,
                                            cudaMemcpyHostToDevice, stream_));
        DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }
    }
    return dst;
  }

  void load_global() {
    auto& g = store_.global;
    g.tp_rank = opts_.tp_rank;
    g.tp_size = opts_.tp_size;
    g.vocab_loc = cfg_.text_config.vocab_size / opts_.tp_size;
    g.vocab_start = opts_.tp_rank * g.vocab_loc;

    const auto rep = TpSliceSpec::replicated();
    const auto row = TpSliceSpec::row(opts_.tp_rank, opts_.tp_size);
    if (st_.contains("embed.weight")) g.embed_weight = load_bf16("embed.weight", row);
    if (st_.contains("head.weight")) g.head_weight = load_bf16("head.weight", row);
    if (st_.contains("norm.weight")) g.final_norm = load_bf16("norm.weight", rep);
    if (st_.contains("image_start")) g.image_start = load_bf16("image_start", rep);
    if (st_.contains("image_newline")) g.image_newline = load_bf16("image_newline", rep);
    if (st_.contains("image_end")) g.image_end = load_bf16("image_end", rep);
  }

  void load_backbone_layer(int l) {
    const auto& tc = cfg_.text_config;
    auto& lw = store_.layers[static_cast<size_t>(l)];
    lw.layer_id = l;
    lw.compress_ratio = tc.compress_ratio(l);
    lw.kv_source_layer = tc.kv_source_for_layer(l);
    lw.index_source_layer = tc.index_source_for_layer(l);
    lw.has_compressor = tc.has_compressor(l);
    lw.has_compressor_wgate = tc.has_compressor_wgate(l);
    lw.has_indexer_q = tc.has_indexer_q(l);
    lw.has_indexer_k = tc.has_indexer_k(l);
    lw.engram_layer_idx = tc.engram_layer_index(l);
    lw.has_engram = (lw.engram_layer_idx >= 0);

    const std::string pfx = "layers." + std::to_string(l) + ".";
    const auto rep = TpSliceSpec::replicated();
    const auto row = TpSliceSpec::row(opts_.tp_rank, opts_.tp_size);
    const auto col = TpSliceSpec::col(opts_.tp_rank, opts_.tp_size);

    // Norms & mHC
    lw.attn_norm = load_bf16(pfx + "attn_norm.weight", rep);
    lw.ffn_norm = load_bf16(pfx + "ffn_norm.weight", rep);
    lw.q_norm = load_bf16(pfx + "attn.q_norm.weight", rep);
    lw.kv_norm = load_bf16(pfx + "attn.kv_norm.weight", rep);

    lw.hc_attn_fn = load_f32(pfx + "hc_attn_fn", rep);
    lw.hc_attn_base = load_f32(pfx + "hc_attn_base", rep);
    lw.hc_attn_scale = load_f32(pfx + "hc_attn_scale", rep);
    lw.hc_ffn_fn = load_f32(pfx + "hc_ffn_fn", rep);
    lw.hc_ffn_base = load_f32(pfx + "hc_ffn_base", rep);
    lw.hc_ffn_scale = load_f32(pfx + "hc_ffn_scale", rep);

    // Attention MXFP8
    lw.wqa_wkv = load_mxfp8_fused2(pfx + "attn.wq_a.weight", pfx + "attn.wq_a.scale",
                                   pfx + "attn.wkv.weight", pfx + "attn.wkv.scale",
                                   rep);
    lw.wq_b = load_mxfp8(pfx + "attn.wq_b.weight", pfx + "attn.wq_b.scale", row);
    lw.wo_a = load_mxfp8(pfx + "attn.wo_a.weight", pfx + "attn.wo_a.scale", row);
    lw.wo_b = load_mxfp8(pfx + "attn.wo_b.weight", pfx + "attn.wo_b.scale", col);
    lw.attn_sink = load_f32(pfx + "attn.attn_sink", row);

    // Compressor (layers 2, 8, 14, 20)
    if (lw.has_compressor) {
      lw.comp_wkv_bf16 = load_bf16(pfx + "attn.compressor.wkv.weight", rep);
      lw.comp_norm = load_bf16(pfx + "attn.compressor.norm.weight", rep);
      if (lw.has_compressor_wgate) {
        lw.comp_wkv_f32 =
            load_bf16_as_f32(pfx + "attn.compressor.wkv.weight", rep);
        lw.comp_wgate_f32 =
            load_bf16_as_f32(pfx + "attn.compressor.wgate.weight", rep);
      }
    }

    // Indexer (replicated across TP4)
    if (lw.has_indexer_q) {
      lw.idx_wq_b = load_mxfp8(pfx + "attn.indexer.wq_b.weight",
                               pfx + "attn.indexer.wq_b.scale", rep);
      lw.idx_weights_proj =
          load_bf16(pfx + "attn.indexer.weights_proj.weight", rep);
    }
    if (lw.has_indexer_k) {
      lw.idx_wk = load_bf16(pfx + "attn.indexer.wk.weight", rep);
      lw.idx_k_norm = load_bf16(pfx + "attn.indexer.k_norm.weight", rep);
    }

    // Engram GPU projection & gating weights (layers 1 & 14)
    if (lw.has_engram && st_.contains(pfx + "engram.wkv.weight")) {
      lw.engram_wkv_replicated = opts_.replicate_engram_wkv;
      lw.engram_wkv = load_mxfp8(pfx + "engram.wkv.weight",
                                 pfx + "engram.wkv.scale",
                                 opts_.replicate_engram_wkv ? rep : row);
      lw.engram_q_weight = load_bf16(pfx + "engram.q_weight", rep);
      lw.engram_k_weight = load_bf16(pfx + "engram.k_weight", rep);

      // Pre-multiply q_weight * k_weight in FP32 on host and upload.
      const auto& qi = st_.info(pfx + "engram.q_weight");
      const auto& ki = st_.info(pfx + "engram.k_weight");
      const size_t elems = qi.numel();
      std::vector<uint16_t> qh(elems), kh(elems);
      st_.read_tensor(qi, qh.data(), qh.size() * 2, opts_.prefer_pread);
      st_.read_tensor(ki, kh.data(), kh.size() * 2, opts_.prefer_pread);
      std::vector<float> qk(elems);
      for (size_t i = 0; i < elems; ++i) {
        qk[i] = bf16_bits_to_float(qh[i]) * bf16_bits_to_float(kh[i]);
      }
      lw.engram_qk_f32 = alloc_dev<float>(elems);
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(lw.engram_qk_f32, qk.data(),
                                          elems * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
      DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // MoE: Router + 384 MXFP4 routed experts (or TierVQ Hot-K + Cold 1-bit) + MXFP8 shared expert
    lw.gate_weight = load_bf16(pfx + "ffn.gate.weight", rep);
    if (store_.tiervq_enabled) {
      const auto& binfo = st_.info(pfx + "ffn.gate.bias");
      const size_t n_b = binfo.numel();
      std::vector<float> hb(n_b);
      st_.read_tensor(binfo, hb.data(), n_b * sizeof(float), opts_.prefer_pread);
      const float* delta =
          tiervq_bias_delta_.data() + static_cast<size_t>(l) * tc.n_routed_experts;
      for (size_t i = 0; i < n_b; ++i) hb[i] += delta[i];
      lw.gate_bias = alloc_dev<float>(n_b);
      DSV41_WT_CUDA_CHECK(cudaMemcpyAsync(lw.gate_bias, hb.data(),
                                          n_b * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
      DSV41_WT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
      lw.gate_bias = load_f32(pfx + "ffn.gate.bias", rep);
    }
    lw.gate_bias_vl = load_f32(pfx + "ffn.gate.bias_vl", rep);
    if (store_.tiervq_enabled) {
      const int32_t* ord =
          tiervq_orders_.data() + static_cast<size_t>(l) * tc.n_routed_experts;
      std::vector<int> hot_eids(ord, ord + tiervq_hot_k_);
      lw.routed_experts = load_mxfp4_moe_subset(pfx + "ffn", hot_eids);
      lw.tiervq_cold = load_tiervq_cold_layer(l, tc.n_routed_experts);
    } else {
      lw.routed_experts = load_mxfp4_moe(pfx + "ffn", tc.n_routed_experts);
    }
    lw.shared_w13 = load_mxfp8_fused2(
        pfx + "ffn.shared_experts.w1.weight",
        pfx + "ffn.shared_experts.w1.scale",
        pfx + "ffn.shared_experts.w3.weight",
        pfx + "ffn.shared_experts.w3.scale", row);
    lw.shared_w2 = load_mxfp8(pfx + "ffn.shared_experts.w2.weight",
                              pfx + "ffn.shared_experts.w2.scale", col);
  }

  void load_dspark() {
    const auto& tc = cfg_.text_config;
    if (tc.num_nextn_predict_layers <= 0) return;
    if (!st_.contains("mtp.0.main_proj.weight")) return;

    auto& ds = store_.dspark;
    const auto rep = TpSliceSpec::replicated();
    const auto row = TpSliceSpec::row(opts_.tp_rank, opts_.tp_size);
    const auto col = TpSliceSpec::col(opts_.tp_rank, opts_.tp_size);

    ds.main_proj =
        load_mxfp8("mtp.0.main_proj.weight", "mtp.0.main_proj.scale", rep);
    ds.main_norm = load_bf16("mtp.0.main_norm.weight", rep);
    ds.layers.resize(static_cast<size_t>(tc.num_nextn_predict_layers));

    for (int m = 0; m < tc.num_nextn_predict_layers; ++m) {
      auto& ml = ds.layers[static_cast<size_t>(m)];
      ml.mtp_idx = m;
      const std::string pfx = "mtp." + std::to_string(m) + ".";
      ml.attn_norm = load_bf16(pfx + "attn_norm.weight", rep);
      ml.ffn_norm = load_bf16(pfx + "ffn_norm.weight", rep);
      ml.q_norm = load_bf16(pfx + "attn.q_norm.weight", rep);
      ml.kv_norm = load_bf16(pfx + "attn.kv_norm.weight", rep);

      ml.hc_attn_fn = load_f32(pfx + "hc_attn_fn", rep);
      ml.hc_attn_base = load_f32(pfx + "hc_attn_base", rep);
      ml.hc_attn_scale = load_f32(pfx + "hc_attn_scale", rep);
      ml.hc_ffn_fn = load_f32(pfx + "hc_ffn_fn", rep);
      ml.hc_ffn_base = load_f32(pfx + "hc_ffn_base", rep);
      ml.hc_ffn_scale = load_f32(pfx + "hc_ffn_scale", rep);

      ml.wqa_wkv = load_mxfp8_fused2(pfx + "attn.wq_a.weight", pfx + "attn.wq_a.scale",
                                     pfx + "attn.wkv.weight", pfx + "attn.wkv.scale",
                                     rep);
      ml.wq_b = load_mxfp8(pfx + "attn.wq_b.weight", pfx + "attn.wq_b.scale", row);
      ml.wo_a = load_mxfp8(pfx + "attn.wo_a.weight", pfx + "attn.wo_a.scale", row);
      ml.wo_b = load_mxfp8(pfx + "attn.wo_b.weight", pfx + "attn.wo_b.scale", col);
      ml.attn_sink = load_f32(pfx + "attn.attn_sink", row);

      ml.gate_weight = load_bf16(pfx + "ffn.gate.weight", rep);
      ml.gate_bias = load_f32(pfx + "ffn.gate.bias", rep);
      ml.gate_bias_vl = load_f32(pfx + "ffn.gate.bias_vl", rep);
      ml.routed_experts =
          load_mxfp4_moe(pfx + "ffn", tc.dspark_n_routed_experts);
      ml.shared_w13 = load_mxfp8_fused2(
          pfx + "ffn.shared_experts.w1.weight",
          pfx + "ffn.shared_experts.w1.scale",
          pfx + "ffn.shared_experts.w3.weight",
          pfx + "ffn.shared_experts.w3.scale", row);
      ml.shared_w2 = load_mxfp8(pfx + "ffn.shared_experts.w2.weight",
                                pfx + "ffn.shared_experts.w2.scale", col);
    }

    const std::string last_pfx =
        "mtp." + std::to_string(tc.num_nextn_predict_layers - 1) + ".";
    ds.final_norm = load_bf16(last_pfx + "norm.weight", rep);
    ds.markov_embed = load_bf16(last_pfx + "markov_head.embed.weight", rep);
    ds.markov_head = load_bf16(last_pfx + "markov_head.head.weight", row);
    if (st_.contains(last_pfx + "confidence_head.proj.weight")) {
      ds.confidence_proj_f32 =
          load_bf16_as_f32(last_pfx + "confidence_head.proj.weight", rep);
    }
    ds.loaded = true;
  }

 private:
  const Dsv41Config& cfg_;
  const Dsv41Safetensors& st_;
  const Dsv41WeightLoadOptions& opts_;
  Dsv41RankWeightStore& store_;
  StagingScratch scratch_;
  cudaStream_t stream_ = nullptr;
  std::string tiervq_dir_;
  std::unique_ptr<Dsv41Safetensors> override_st_;
  int tiervq_hot_k_ = 0;
  int tiervq_num_cold_ = 0;
  size_t tiervq_cold_bytes_ = 0;
  std::vector<int32_t> tiervq_orders_;
  std::vector<float> tiervq_bias_delta_;
};

}  // namespace

Dsv41RankWeightStore::~Dsv41RankWeightStore() { release(); }

Dsv41RankWeightStore::Dsv41RankWeightStore(
    Dsv41RankWeightStore&& other) noexcept
    : cfg(std::move(other.cfg)),
      device_id(other.device_id),
      tp_rank(other.tp_rank),
      tp_size(other.tp_size),
      tiervq_enabled(other.tiervq_enabled),
      tiervq_hot_k(other.tiervq_hot_k),
      global(other.global),
      layers(std::move(other.layers)),
      dspark(std::move(other.dspark)),
      total_vram_bytes(other.total_vram_bytes),
      load_ms(other.load_ms),
      device_allocs(std::move(other.device_allocs)) {
  other.device_allocs.clear();
  other.total_vram_bytes = 0;
}

Dsv41RankWeightStore& Dsv41RankWeightStore::operator=(
    Dsv41RankWeightStore&& other) noexcept {
  if (this != &other) {
    release();
    cfg = std::move(other.cfg);
    device_id = other.device_id;
    tp_rank = other.tp_rank;
    tp_size = other.tp_size;
    tiervq_enabled = other.tiervq_enabled;
    tiervq_hot_k = other.tiervq_hot_k;
    global = other.global;
    layers = std::move(other.layers);
    dspark = std::move(other.dspark);
    total_vram_bytes = other.total_vram_bytes;
    load_ms = other.load_ms;
    device_allocs = std::move(other.device_allocs);
    other.device_allocs.clear();
    other.total_vram_bytes = 0;
  }
  return *this;
}

void Dsv41RankWeightStore::release() {
  if (device_allocs.empty()) return;
  cudaSetDevice(device_id);
  for (void* p : device_allocs) {
    if (p) cudaFree(p);
  }
  device_allocs.clear();
  total_vram_bytes = 0;
}

std::unique_ptr<Dsv41RankWeightStore> load_dsv41_rank_weights(
    const Dsv41Config& cfg, const Dsv41Safetensors& st,
    const Dsv41WeightLoadOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  auto store = std::make_unique<Dsv41RankWeightStore>();
  store->cfg = cfg;
  store->device_id = opts.device_id;
  store->tp_rank = opts.tp_rank;
  store->tp_size = opts.tp_size;
  store->layers.resize(static_cast<size_t>(cfg.text_config.num_hidden_layers));

  RankLoader loader(cfg, st, opts, *store);
  if (opts.load_global) loader.load_global();

  if (opts.only_layers.empty()) {
    for (int l = 0; l < cfg.text_config.num_hidden_layers; ++l) {
      if (st.contains("layers." + std::to_string(l) + ".attn_norm.weight")) {
        loader.load_backbone_layer(l);
      }
    }
  } else {
    for (int l : opts.only_layers) {
      loader.load_backbone_layer(l);
    }
  }

  if (opts.load_dspark) loader.load_dspark();

  const auto t1 = std::chrono::steady_clock::now();
  store->load_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return store;
}

std::vector<std::unique_ptr<Dsv41RankWeightStore>> load_dsv41_tp_weights(
    const Dsv41Config& cfg, const std::string& model_dir,
    const std::vector<int>& gpu_ids, bool load_dspark, bool prefer_pread) {
  if (gpu_ids.empty()) {
    throw std::invalid_argument("load_dsv41_tp_weights: empty gpu_ids");
  }
  SafetensorsOpenOptions st_opts;
  st_opts.use_mmap = !prefer_pread;
  Dsv41Safetensors st(model_dir, st_opts);

  const int tp_size = static_cast<int>(gpu_ids.size());
  std::vector<std::unique_ptr<Dsv41RankWeightStore>> stores(
      static_cast<size_t>(tp_size));
  std::vector<std::exception_ptr> errs(static_cast<size_t>(tp_size));
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(tp_size));

  for (int r = 0; r < tp_size; ++r) {
    threads.emplace_back([&, r]() {
      try {
        Dsv41WeightLoadOptions wopts;
        wopts.device_id = gpu_ids[static_cast<size_t>(r)];
        wopts.tp_rank = r;
        wopts.tp_size = tp_size;
        wopts.load_global = true;
        wopts.load_dspark = load_dspark;
        wopts.prefer_pread = prefer_pread;
        stores[static_cast<size_t>(r)] =
            load_dsv41_rank_weights(cfg, st, wopts);
      } catch (...) {
        errs[static_cast<size_t>(r)] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (auto& e : errs) {
    if (e) std::rethrow_exception(e);
  }
  return stores;
}

}  // namespace umminfer::deepseek_v41
