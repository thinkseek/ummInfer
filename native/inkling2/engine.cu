// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Inkling-2-Mini Loop Transformer inference engine with:
// - Direct NVFP4 (layers 0..19) & MXFP8 (layers 20..23) quantized expert GEMV
// - 24-layer 3-pass Loop Transformer (0..5, 6..17 x3 with controllers, 18..23)
// - Block Attention Residuals + Cross-Pass Message Attention Residuals
// - Static & Dynamic k=4 Short Convolutions + SWA(1024) + Full RelBias + Sinks
// - Single-stream CUDA Graph capture for decode (m=1)
// - Optional 3-layer Markov MTP speculative decoding (block_size=8)
#include "engine.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "bf16.hpp"
#include "inkling2_ops.cuh"
#include "inkling2_weights.hpp"
#include "inkling2_weights_dev.cuh"

namespace umminfer::inkling2 {

namespace {

constexpr float kQkL2Clip = 22.627416997969522f;
constexpr float kRelL2Clip = 8.0f;
constexpr float kLogScaleAlpha = 0.1f;
constexpr int kLogScaleFloor = 8192;
constexpr float kLogitSoftcap = 30.0f;
constexpr float kRouteScale = 8.0f;
constexpr float kMtpRopeTheta = 1000000.0f;

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

// Helper for batched staged upload into a single contiguous GPU arena.
struct ArenaBuilder {
  struct Entry {
    const void* src = nullptr;
    size_t bytes = 0;
    size_t offset = 0;
    const void** target_ptr = nullptr;
  };
  std::vector<Entry> entries;
  size_t total = 0;

  template <typename T>
  void add(const void* src, size_t bytes, const T*& out_ptr) {
    const size_t off = align256(total);
    total = off + bytes;
    entries.push_back(
        {src, bytes, off, reinterpret_cast<const void**>(&out_ptr)});
  }

  void* upload(cudaStream_t st) {
    void* base = nullptr;
    INK_CUDA_CHECK(cudaMalloc(&base, std::max<size_t>(total, 256)));
    // Use a 64 MiB pinned staging buffer for fast PCIe DMA.
    constexpr size_t kStageBytes = 64u << 20;
    void* stage = nullptr;
    INK_CUDA_CHECK(cudaMallocHost(&stage, kStageBytes));
    try {
      for (const auto& e : entries) {
        uint8_t* dst = static_cast<uint8_t*>(base) + e.offset;
        *e.target_ptr = dst;
        const uint8_t* src = static_cast<const uint8_t*>(e.src);
        size_t done = 0;
        while (done < e.bytes) {
          const size_t chunk = std::min(kStageBytes, e.bytes - done);
          std::memcpy(stage, src + done, chunk);
          INK_CUDA_CHECK(cudaMemcpyAsync(dst + done, stage, chunk,
                                         cudaMemcpyHostToDevice, st));
          INK_CUDA_CHECK(cudaStreamSynchronize(st));
          done += chunk;
        }
      }
    } catch (...) {
      cudaFreeHost(stage);
      cudaFree(base);
      throw;
    }
    INK_CUDA_CHECK(cudaFreeHost(stage));
    return base;
  }
};

}  // namespace

struct Engine::Impl {
  int gpu_ = 0;
  int num_sms_ = 0;
  int max_seq_ = 4096;
  bool enable_mtp_ = false;
  bool use_cuda_graph_ = true;
  double load_ms_ = 0.0;
  size_t peak_bytes_ = 0;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;

  // Device weight arenas.
  void* weight_arena_ = nullptr;
  void* mtp_arena_ = nullptr;
  dev_bf16* w_fold_buf_ = nullptr;
  dev_bf16* b_fold_buf_ = nullptr;
  GlobalWeights gw_{};
  LayerWeights lw_[kLayers]{};
  MtpWeights mw_{};

  // Persistent KV & conv caches (48 logical slots).
  dev_bf16* k_cache_ = nullptr;   // [48, max_seq, 1024]
  dev_bf16* v_cache_ = nullptr;   // [48, max_seq, 1024]
  float* conv_k_ = nullptr;       // [48, 1024, 4]
  float* conv_v_ = nullptr;       // [48, 1024, 4]
  float* conv_attn_ = nullptr;    // [48, 2304, 4]
  float* conv_mlp_ = nullptr;     // [48, 2304, 4]

  // Optional MTP rollback snapshots for m=8 verify.
  float* conv_k_snap_ = nullptr;     // [48, 8, 1024, 4]
  float* conv_v_snap_ = nullptr;     // [48, 8, 1024, 4]
  float* conv_attn_snap_ = nullptr;  // [48, 8, 2304, 4]
  float* conv_mlp_snap_ = nullptr;   // [48, 8, 2304, 4]

  // Optional MTP persistent prefix KV + f_rnn + working buffers.
  dev_bf16* mtp_ctx_k_ = nullptr;   // [3, max_seq, 1024]
  dev_bf16* mtp_ctx_v_ = nullptr;   // [3, max_seq, 1024]
  dev_bf16* mtp_f_rnn_ = nullptr;   // [2304]
  dev_bf16* mtp_x_ = nullptr;       // [8, 2304]
  dev_bf16* mtp_h_ = nullptr;       // [8, 2304]
  dev_bf16* mtp_q_ = nullptr;       // [8, 3072]
  dev_bf16* mtp_k_ = nullptr;       // [8, 1024]
  dev_bf16* mtp_v_ = nullptr;       // [8, 1024]
  dev_bf16* mtp_a_ = nullptr;       // [8, 3072]
  dev_bf16* mtp_o_ = nullptr;       // [8, 2304]
  dev_bf16* mtp_gate_ = nullptr;    // [8, 9216]
  dev_bf16* mtp_up_ = nullptr;      // [8, 9216]
  dev_bf16* mtp_z_base_ = nullptr;  // [7, 200058]
  dev_bf16* mtp_state_ = nullptr;   // [2, 256] double-buffered RNN state
  dev_bf16* mtp_latent_ = nullptr;  // [256]
  dev_bf16* mtp_bias_ = nullptr;    // [200058]
  dev_bf16* mtp_taps_ = nullptr;    // [cap_m_, 4, 2304]
  dev_bf16* mtp_mix_tmp_ = nullptr; // [cap_m_, 2304]
  dev_bf16* mtp_kv_tmp_ = nullptr;  // [cap_m_, 1024]

  // Dynamic workspace (sized for cap_m_ tokens; never shrunk so CUDA Graph stays valid).
  int cap_m_ = 0;
  int* d_ids_ = nullptr;
  int* d_pos_ = nullptr;
  int* d_argmax_ = nullptr;
  int* h_pinned_id_ = nullptr;
  int* h_pinned_pos_ = nullptr;
  int* h_pinned_argmax_ = nullptr;

  dev_bf16* h_cur_ = nullptr;
  dev_bf16* h_pre_ = nullptr;
  dev_bf16* h_prev_ = nullptr;
  dev_bf16* bs_buf_ = nullptr;       // [5, cap_m_, 2304]
  dev_bf16* prev_bs_buf_ = nullptr;  // [1, cap_m_, 2304]
  float* msg4_buf_ = nullptr;        // [4, cap_m_, 2304]
  float* ar_out_ = nullptr;          // [3, cap_m_, 2304]
  float* gate_out_ = nullptr;        // [3, cap_m_, 2304]
  dev_bf16* cat_buf_ = nullptr;      // [cap_m_, 4608]
  dev_bf16* g_rank_buf_ = nullptr;   // [cap_m_, 64]
  dev_bf16* q_in_ = nullptr;
  dev_bf16* k_in_ = nullptr;
  dev_bf16* v_in_ = nullptr;
  dev_bf16* q_buf_ = nullptr;
  dev_bf16* k_buf_ = nullptr;
  dev_bf16* v_buf_ = nullptr;
  dev_bf16* k_conv_ = nullptr;
  dev_bf16* v_conv_ = nullptr;
  dev_bf16* dyn_w_buf_ = nullptr;
  dev_bf16* rel_s_buf_ = nullptr;
  dev_bf16* sink_buf_ = nullptr;
  dev_bf16* attn_out_ = nullptr;
  dev_bf16* gate_raw_ = nullptr;
  dev_bf16* o_buf_ = nullptr;
  dev_bf16* sconv_out_ = nullptr;
  float* residual_f32_ = nullptr;
  dev_bf16* mlp_in_ = nullptr;
  float* router_logits_ = nullptr;
  int* topk_idx_ = nullptr;
  float* topk_w_ = nullptr;
  dev_bf16* moe_inter_ = nullptr;
  float* moe_partial_ = nullptr;
  dev_bf16* moe_out_ = nullptr;
  float* argmax_part_val_ = nullptr;   // [max(num_sms * 4, kMtpBlockSize * 256)]
  int* argmax_part_idx_ = nullptr;     // [max(num_sms * 4, kMtpBlockSize * 256)]
  int* moe_g_expert_id_ = nullptr;     // [64] grouped MoE unique expert IDs
  int* moe_g_cnt_ = nullptr;           // [64] grouped MoE per-expert token counts
  int* moe_g_pairs_ = nullptr;         // [64 * 8] grouped MoE packed (mi<<3)|kslot
  int* moe_g_num_uniq_ = nullptr;      // [1] grouped MoE unique expert count
  float* logits_f32_ = nullptr;  // [8, kVocabOut]

  int cur_pos_ = 0;
  int mtp_ctx_len_ = 0;

  // CUDA Graphs for single-stream m=1 decode and m=8 MTP verify.
  bool graph_captured_ = false;
  cudaGraph_t decode_graph_ = nullptr;
  cudaGraphExec_t decode_graph_exec_ = nullptr;
  bool mtp_graph_captured_ = false;
  cudaGraph_t mtp_verify_graph_ = nullptr;
  cudaGraphExec_t mtp_verify_graph_exec_ = nullptr;

  Impl(const std::string& model_dir, int gpu, int max_seq, bool enable_mtp,
       bool use_cuda_graph)
      : gpu_(gpu),
        max_seq_(max_seq),
        enable_mtp_(enable_mtp),
        use_cuda_graph_(use_cuda_graph) {
    const auto t0 = std::chrono::steady_clock::now();
    INK_CUDA_CHECK(cudaSetDevice(gpu_));
    INK_CUDA_CHECK(
        cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, gpu_));
    INK_CUDA_CHECK(cudaStreamCreate(&stream_));
    INK_CUBLAS_CHECK(cublasCreate(&cublas_));
    INK_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_id_, sizeof(int) * 8));
    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_pos_, sizeof(int)));
    INK_CUDA_CHECK(cudaMallocHost(&h_pinned_argmax_, sizeof(int) * 8));
    INK_CUDA_CHECK(cudaMalloc(&d_argmax_, sizeof(int) * 8));
    const int arg_cap = std::max(num_sms_ * 4, kMtpBlockSize * 256);
    INK_CUDA_CHECK(cudaMalloc(&argmax_part_val_, sizeof(float) * arg_cap));
    INK_CUDA_CHECK(cudaMalloc(&argmax_part_idx_, sizeof(int) * arg_cap));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_expert_id_, sizeof(int) * 128));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_cnt_, sizeof(int) * 128));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_pairs_, sizeof(int) * 128 * 64));
    INK_CUDA_CHECK(cudaMalloc(&moe_g_num_uniq_, sizeof(int)));
    INK_CUDA_CHECK(
        cudaMalloc(&logits_f32_, sizeof(float) * kMtpBlockSize * kVocabOut));

    load_weights(model_dir);
    alloc_caches();
    ensure_workspace(256);
    reset_cache();

    size_t free_b = 0, total_b = 0;
    INK_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    peak_bytes_ = total_b - free_b;
    load_ms_ = ms_since(t0);
  }

  ~Impl() {
    destroy_graph();
    free_workspace();
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(k_cache_);
    cf(v_cache_);
    cf(conv_k_);
    cf(conv_v_);
    cf(conv_attn_);
    cf(conv_mlp_);
    cf(conv_k_snap_);
    cf(conv_v_snap_);
    cf(conv_attn_snap_);
    cf(conv_mlp_snap_);
    cf(mtp_ctx_k_);
    cf(mtp_ctx_v_);
    cf(mtp_f_rnn_);
    cf(mtp_x_);
    cf(mtp_h_);
    cf(mtp_q_);
    cf(mtp_k_);
    cf(mtp_v_);
    cf(mtp_a_);
    cf(mtp_o_);
    cf(mtp_gate_);
    cf(mtp_up_);
    cf(mtp_z_base_);
    cf(mtp_state_);
    cf(mtp_latent_);
    cf(mtp_bias_);
    cf(w_fold_buf_);
    cf(b_fold_buf_);
    cf(mtp_arena_);
    cf(weight_arena_);
    cf(d_argmax_);
    cf(argmax_part_val_);
    cf(argmax_part_idx_);
    cf(moe_g_expert_id_);
    cf(moe_g_cnt_);
    cf(moe_g_pairs_);
    cf(moe_g_num_uniq_);
    cf(logits_f32_);
    if (h_pinned_id_) cudaFreeHost(h_pinned_id_);
    if (h_pinned_pos_) cudaFreeHost(h_pinned_pos_);
    if (h_pinned_argmax_) cudaFreeHost(h_pinned_argmax_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  void destroy_graph() {
    if (decode_graph_exec_) {
      cudaGraphExecDestroy(decode_graph_exec_);
      decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
      cudaGraphDestroy(decode_graph_);
      decode_graph_ = nullptr;
    }
    graph_captured_ = false;
    if (mtp_verify_graph_exec_) {
      cudaGraphExecDestroy(mtp_verify_graph_exec_);
      mtp_verify_graph_exec_ = nullptr;
    }
    if (mtp_verify_graph_) {
      cudaGraphDestroy(mtp_verify_graph_);
      mtp_verify_graph_ = nullptr;
    }
    mtp_graph_captured_ = false;
  }

  void load_weights(const std::string& model_dir) {
    ModelStore store(model_dir);
    const auto& mf = store.main();

    // Restack cross-pass queries into [12, 4, 2304] F32 on host.
    const float* cpq = store.f32_main("model.llm.middle_cycle_cross_pass_queries");
    const float* cpkv =
        store.f32_main("model.llm.middle_cycle_cross_pass_kv_queries");
    std::vector<float> msg_q_host(12u * 4u * kHidden);
    for (int l = 0; l < 12; ++l) {
      std::memcpy(msg_q_host.data() + (l * 4 + 0) * kHidden,
                  cpq + (2 * l) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 1) * kHidden,
                  cpkv + (2 * l) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 2) * kHidden,
                  cpkv + (2 * l + 1) * kHidden, kHidden * sizeof(float));
      std::memcpy(msg_q_host.data() + (l * 4 + 3) * kHidden,
                  cpq + (2 * l + 1) * kHidden, kHidden * sizeof(float));
    }

    ArenaBuilder ab;
    auto add_bf16 = [&](const std::string& name, const dev_bf16*& dst) {
      const auto& info = mf.info(name);
      if (info.dtype != "BF16")
        throw std::runtime_error("Expected BF16 for " + name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };
    auto add_f32 = [&](const std::string& name, const float*& dst) {
      const auto& info = mf.info(name);
      if (info.dtype != "F32")
        throw std::runtime_error("Expected F32 for " + name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };
    auto add_u8 = [&](const std::string& name, const uint8_t*& dst) {
      const auto& info = mf.info(name);
      ab.add(mf.host_ptr(info), info.byte_size, dst);
    };

    // Global tensors.
    add_bf16("model.llm.embed.weight", gw_.embed);
    add_bf16("model.llm.embed_norm.weight", gw_.embed_norm);
    add_bf16("model.llm.norm.weight", gw_.final_norm);
    add_bf16("model.llm.unembed.weight", gw_.unembed);
    for (int j = 0; j < 23; ++j) {
      add_f32("model.llm.attn_res.attn_queries." + std::to_string(j),
              gw_.attn_queries[j]);
    }
    for (int j = 0; j < 24; ++j) {
      add_f32("model.llm.attn_res.mlp_queries." + std::to_string(j),
              gw_.mlp_queries[j]);
    }
    add_f32("model.llm.attn_res.output_query", gw_.output_query);
    ab.add(msg_q_host.data(), msg_q_host.size() * sizeof(float),
           gw_.message_queries);

    // 24 physical layers.
    std::vector<std::vector<uint16_t>> rel_proj_t_host(kLayers);
    static const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < kLayers; ++i) {
      auto& lw = lw_[i];
      lw.is_full = ((i + 1) % 6 == 0);
      lw.is_loop = (i >= kLoopStart && i < kLoopEnd);
      const std::string p = "model.llm.layers." + std::to_string(i);

      add_bf16(p + ".attn.wq_du.weight", lw.wq);
      add_bf16(p + ".attn.wk_dv.weight", lw.wk);
      add_bf16(p + ".attn.wv_dv.weight", lw.wv);
      add_bf16(p + ".attn.wo_ud.weight", lw.wo);
      add_bf16(p + ".attn.gate_attn.weight", lw.wgate);
      add_bf16(p + ".attn.attn_sink_proj.weight", lw.wsink);
      add_bf16(p + ".attn.wr_du.weight", lw.wrel);
      add_bf16(p + ".attn.rel_logits_proj.proj", lw.rel_proj);
      // Pre-transpose rel_proj [16, 1024] -> rel_proj_t [1024, 16] BF16 for coalesced attention loads.
      {
        const auto& rp_info = mf.info(p + ".attn.rel_logits_proj.proj");
        const uint16_t* src = static_cast<const uint16_t*>(mf.host_ptr(rp_info));
        auto& dst = rel_proj_t_host[i];
        dst.resize(static_cast<size_t>(kRelExtent) * kRelDim);
        for (int r = 0; r < kRelDim; ++r) {
          for (int c = 0; c < kRelExtent; ++c) {
            dst[c * kRelDim + r] = src[r * kRelExtent + c];
          }
        }
        ab.add(dst.data(), dst.size() * sizeof(uint16_t), lw.rel_proj_t);
      }
      add_bf16(p + ".attn.q_l2_clip.scale", lw.q_clip_scale);
      add_bf16(p + ".attn.rel_l2_clip.scale", lw.rel_clip_scale);

      if (lw.is_full) {
        add_bf16(p + ".q_input_norm.weight", lw.q_norm);
        add_bf16(p + ".k_input_norm.weight", lw.k_norm);
        add_bf16(p + ".v_input_norm.weight", lw.v_norm);
        add_bf16(p + ".attn.k_sconv.static_w", lw.k_sconv);
        add_bf16(p + ".attn.v_sconv.static_w", lw.v_sconv);
        add_bf16(p + ".attn.k_sconv.weight_proj", lw.k_sconv_proj);
        add_bf16(p + ".attn.v_sconv.weight_proj", lw.v_sconv_proj);
      } else {
        add_bf16(p + ".attn_norm.weight", lw.attn_norm);
        add_bf16(p + ".attn.k_sconv.weight", lw.k_sconv);
        add_bf16(p + ".attn.v_sconv.weight", lw.v_sconv);
      }
      add_bf16(p + ".mlp_norm.weight", lw.mlp_norm);
      add_bf16(p + ".attn_sconv.weight", lw.attn_sconv);
      add_bf16(p + ".mlp_sconv.weight", lw.mlp_sconv);
      add_bf16(p + ".mlp.gate.weight", lw.router_w);
      add_f32(p + ".mlp.gate.bias", lw.router_bias);

      lw.experts.nvfp4 = (i <= 19);
      add_u8(p + ".mlp.experts.w13_weight", lw.experts.w13);
      add_u8(p + ".mlp.experts.w13_weight_scale", lw.experts.w13_scale);
      add_u8(p + ".mlp.experts.w2_weight", lw.experts.w2);
      add_u8(p + ".mlp.experts.w2_weight_scale", lw.experts.w2_scale);
      if (lw.experts.nvfp4) {
        add_f32(p + ".mlp.experts.w13_weight_amax", lw.experts.w13_amax);
        add_f32(p + ".mlp.experts.w13_weight_outer_scale_denominator",
                lw.experts.w13_denom);
        add_f32(p + ".mlp.experts.w2_weight_amax", lw.experts.w2_amax);
        add_f32(p + ".mlp.experts.w2_weight_outer_scale_denominator",
                lw.experts.w2_denom);
      }

      if (lw.is_loop) {
        for (int c = 0; c < 4; ++c) {
          const std::string cp = p + ".controllers." + kCtrlNames[c];
          add_bf16(cp + ".down_weight", lw.ctrl[c].down);
          add_bf16(cp + ".forget_weight", lw.ctrl[c].forget);
          add_bf16(cp + ".gain_weight", lw.ctrl[c].gain);
        }
      }
    }

    weight_arena_ = ab.upload(stream_);

    // Optional MTP weights + folded Markov output head.
    if (enable_mtp_) {
      const auto& mtpf = store.mtp();
      // Compute row-softmaxed fuse_alpha [4, 4] BF16 on host.
      const Bf16* fuse_raw = store.bf16_mtp("fuse_weight");
      std::vector<Bf16> fuse_alpha_host(16);
      for (int r = 0; r < 4; ++r) {
        float vals[4];
        float mx = -1e30f;
        for (int j = 0; j < 4; ++j) {
          vals[j] = fuse_raw[r * 4 + j].to_float();
          mx = std::max(mx, vals[j]);
        }
        float s = 0.0f;
        for (int j = 0; j < 4; ++j) {
          vals[j] = std::exp(vals[j] - mx);
          s += vals[j];
        }
        for (int j = 0; j < 4; ++j) {
          fuse_alpha_host[r * 4 + j] = Bf16(vals[j] / s);
        }
      }

      ArenaBuilder mab;
      auto madd = [&](const std::string& name, const dev_bf16*& dst) {
        const auto& info = mtpf.info(name);
        if (info.dtype != "BF16")
          throw std::runtime_error("Expected BF16 MTP tensor: " + name);
        mab.add(mtpf.host_ptr(info), info.byte_size, dst);
      };

      const dev_bf16* ho_w = nullptr;
      const dev_bf16* ho_b = nullptr;
      mab.add(fuse_alpha_host.data(), fuse_alpha_host.size() * sizeof(Bf16),
              mw_.fuse_alpha);
      madd("mask_embed", mw_.mask_embed);
      madd("norm.weight", mw_.final_norm);
      madd("markov_head.dflare_norm.weight", mw_.markov_dflare_norm);
      madd("markov_head.markov_w1.weight", mw_.markov_w1);
      madd("markov_head.rnn_proj.weight", mw_.rnn_w);
      madd("markov_head.rnn_proj.bias", mw_.rnn_b);
      madd("markov_head.hidden_out.weight", ho_w);
      madd("markov_head.hidden_out.bias", ho_b);

      for (int i = 0; i < kMtpLayers; ++i) {
        auto& ml = mw_.layers[i];
        ml.is_sliding = (i == 0 || i == 2);
        const std::string lp = "layers." + std::to_string(i);
        madd(lp + ".input_layernorm.weight", ml.input_norm);
        madd(lp + ".post_attention_layernorm.weight", ml.post_attn_norm);
        madd(lp + ".dflare_norm.weight", ml.dflare_norm);
        madd(lp + ".self_attn.q_proj.weight", ml.wq);
        madd(lp + ".self_attn.k_proj.weight", ml.wk);
        madd(lp + ".self_attn.v_proj.weight", ml.wv);
        madd(lp + ".self_attn.o_proj.weight", ml.wo);
        madd(lp + ".self_attn.q_norm.weight", ml.q_norm);
        madd(lp + ".self_attn.k_norm.weight", ml.k_norm);
        madd(lp + ".self_attn.k_proj_ctx.weight", ml.wk_ctx);
        madd(lp + ".self_attn.v_proj_ctx.weight", ml.wv_ctx);
        madd(lp + ".self_attn.k_norm_ctx.weight", ml.k_norm_ctx);
        madd(lp + ".mlp.gate_proj.weight", ml.wgate);
        madd(lp + ".mlp.up_proj.weight", ml.wup);
        madd(lp + ".mlp.down_proj.weight", ml.wdown);
      }

      mtp_arena_ = mab.upload(stream_);

      // Fold hidden_out into shared unembed[:kVocabOut]:
      // Wfold [kVocabOut, 256] = unembed[:kVocabOut, 2304] @ ho_w [2304, 256]
      // bfold [kVocabOut]      = unembed[:kVocabOut, 2304] @ ho_b [2304]
      INK_CUDA_CHECK(cudaMalloc(
          &w_fold_buf_, sizeof(dev_bf16) * kVocabOut * kMtpMarkovRank));
      INK_CUDA_CHECK(cudaMalloc(&b_fold_buf_, sizeof(dev_bf16) * kVocabOut));
      const float alpha = 1.0f, beta = 0.0f;
      INK_CUBLAS_CHECK(cublasGemmEx(
          cublas_, CUBLAS_OP_N, CUBLAS_OP_N, kMtpMarkovRank, kVocabOut, kHidden,
          &alpha, ho_w, CUDA_R_16BF, kMtpMarkovRank, gw_.unembed, CUDA_R_16BF,
          kHidden, &beta, w_fold_buf_, CUDA_R_16BF, kMtpMarkovRank,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      launch_linear_bf16(cublas_, ho_b, gw_.unembed, b_fold_buf_, 1, kHidden,
                         kVocabOut, stream_);
      INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      mw_.w_fold = w_fold_buf_;
      mw_.b_fold = b_fold_buf_;
      mw_.loaded = true;
    }
  }

  void alloc_caches() {
    const size_t kv_elems =
        static_cast<size_t>(kTotalCacheSlots) * max_seq_ * kKVWidth;
    INK_CUDA_CHECK(cudaMalloc(&k_cache_, kv_elems * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_cache_, kv_elems * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_k_, static_cast<size_t>(kTotalCacheSlots) * kKVWidth * kConvK *
                      sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_v_, static_cast<size_t>(kTotalCacheSlots) * kKVWidth * kConvK *
                      sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_attn_, static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
                         sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(
        &conv_mlp_, static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
                        sizeof(float)));

    if (enable_mtp_) {
      INK_CUDA_CHECK(cudaMalloc(
          &conv_k_snap_, static_cast<size_t>(kTotalCacheSlots) * kMtpBlockSize *
                             kKVWidth * kConvK * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_v_snap_, static_cast<size_t>(kTotalCacheSlots) * kMtpBlockSize *
                             kKVWidth * kConvK * sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_attn_snap_, static_cast<size_t>(kTotalCacheSlots) *
                                kMtpBlockSize * kHidden * kConvK *
                                sizeof(float)));
      INK_CUDA_CHECK(cudaMalloc(
          &conv_mlp_snap_, static_cast<size_t>(kTotalCacheSlots) *
                               kMtpBlockSize * kHidden * kConvK *
                               sizeof(float)));

      const size_t mtp_kv =
          static_cast<size_t>(kMtpLayers) * max_seq_ * kKVWidth;
      INK_CUDA_CHECK(cudaMalloc(&mtp_ctx_k_, mtp_kv * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_ctx_v_, mtp_kv * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_f_rnn_, kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_x_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_h_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_q_, kMtpBlockSize * kQWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_k_, kMtpBlockSize * kKVWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_v_, kMtpBlockSize * kKVWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_a_, kMtpBlockSize * kQWidth * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_o_, kMtpBlockSize * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_gate_, kMtpBlockSize * kMtpInter * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_up_, kMtpBlockSize * kMtpInter * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(
          &mtp_z_base_, kMtpDraftTokens * kVocabOut * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_state_, 2 * kMtpMarkovRank * sizeof(dev_bf16)));
      INK_CUDA_CHECK(
          cudaMalloc(&mtp_latent_, kMtpMarkovRank * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_bias_, kVocabOut * sizeof(dev_bf16)));
    }
  }

  void free_workspace() {
    destroy_graph();
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(d_ids_);
    cf(d_pos_);
    cf(h_cur_);
    cf(h_pre_);
    cf(h_prev_);
    cf(bs_buf_);
    cf(prev_bs_buf_);
    cf(msg4_buf_);
    cf(ar_out_);
    cf(gate_out_);
    cf(cat_buf_);
    cf(g_rank_buf_);
    cf(q_in_);
    cf(k_in_);
    cf(v_in_);
    cf(q_buf_);
    cf(k_buf_);
    cf(v_buf_);
    cf(k_conv_);
    cf(v_conv_);
    cf(dyn_w_buf_);
    cf(rel_s_buf_);
    cf(sink_buf_);
    cf(attn_out_);
    cf(gate_raw_);
    cf(o_buf_);
    cf(sconv_out_);
    cf(residual_f32_);
    cf(mlp_in_);
    cf(router_logits_);
    cf(topk_idx_);
    cf(topk_w_);
    cf(moe_inter_);
    cf(moe_partial_);
    cf(moe_out_);
    cf(mtp_taps_);
    cf(mtp_mix_tmp_);
    cf(mtp_kv_tmp_);
    cap_m_ = 0;
  }

  void ensure_workspace(int m) {
    if (m <= cap_m_) return;
    free_workspace();
    cap_m_ = std::max(m, 256);
    const size_t M = static_cast<size_t>(cap_m_);
    INK_CUDA_CHECK(cudaMalloc(&d_ids_, M * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&d_pos_, M * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&h_cur_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&h_pre_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&h_prev_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&bs_buf_, 5 * M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&prev_bs_buf_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&msg4_buf_, 4 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&ar_out_, 3 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&gate_out_, 3 * M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&cat_buf_, M * 2 * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&g_rank_buf_, M * kGateRank * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&q_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&q_buf_, M * kQWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_buf_, M * kKVWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_buf_, M * kKVWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&k_conv_, M * kKVWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&v_conv_, M * kKVWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&dyn_w_buf_, 2 * M * kKVHeads * kConvK * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&rel_s_buf_, M * kQHeads * kRelDim * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&sink_buf_, M * kQHeads * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&attn_out_, M * kQWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&gate_raw_, M * kQWidth * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&o_buf_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&sconv_out_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&residual_f32_, M * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&mlp_in_, M * kHidden * sizeof(dev_bf16)));
    INK_CUDA_CHECK(cudaMalloc(&router_logits_, M * kExperts * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&topk_idx_, M * kTopK * sizeof(int)));
    INK_CUDA_CHECK(cudaMalloc(&topk_w_, M * kTopK * sizeof(float)));
    INK_CUDA_CHECK(
        cudaMalloc(&moe_inter_, M * kTopK * kMoeInter * sizeof(dev_bf16)));
    INK_CUDA_CHECK(
        cudaMalloc(&moe_partial_, M * kTopK * kHidden * sizeof(float)));
    INK_CUDA_CHECK(cudaMalloc(&moe_out_, M * kHidden * sizeof(dev_bf16)));
    if (enable_mtp_) {
      INK_CUDA_CHECK(cudaMalloc(&mtp_taps_, M * 4 * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_mix_tmp_, M * kHidden * sizeof(dev_bf16)));
      INK_CUDA_CHECK(cudaMalloc(&mtp_kv_tmp_, M * kKVWidth * sizeof(dev_bf16)));
    }
  }

  void reset_cache() {
    cur_pos_ = 0;
    mtp_ctx_len_ = 0;
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_k_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kKVWidth * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_v_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kKVWidth * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_attn_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
            sizeof(float),
        stream_));
    INK_CUDA_CHECK(cudaMemsetAsync(
        conv_mlp_, 0,
        static_cast<size_t>(kTotalCacheSlots) * kHidden * kConvK *
            sizeof(float),
        stream_));
    if (enable_mtp_) {
      INK_CUDA_CHECK(
          cudaMemsetAsync(mtp_f_rnn_, 0, kHidden * sizeof(dev_bf16), stream_));
    }
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  // ---- Core Building Blocks -----------------------------------------------

  void apply_message_gate(const float* x, const float* msg,
                          const LayerWeights::Controller& ctrl, float* out,
                          int m) {
    launch_msg_gate_norm_cat(x, msg, cat_buf_, m, kHidden, stream_);
    launch_linear_bf16(cublas_, cat_buf_, ctrl.down, g_rank_buf_, m,
                       2 * kHidden, kGateRank, stream_);
    launch_msg_gate_apply(x, msg, g_rank_buf_, ctrl.forget, ctrl.gain, out, m,
                          kHidden, kGateRank, stream_);
  }

  void run_layer(int layer_idx, int slot, int m, int start_pos,
                 const int* d_pos_scalar, int K_bs, const float* msg4,
                 bool save_snaps, bool ar_precomputed = false) {
    const auto& lw = lw_[layer_idx];
    const bool is_boundary = (layer_idx % kBlockBoundary == 0);
    const int bs_stride = cap_m_ * kHidden;

    // 1. Attention input (AR + optional MessageGate + RMSNorm).
    dev_bf16* q_ptr = q_in_;
    dev_bf16* k_ptr = q_in_;
    dev_bf16* v_ptr = q_in_;
    if (layer_idx == 0) {
      launch_rmsnorm(h_cur_, lw.attn_norm, q_in_, m, kHidden, stream_);
    } else if (!lw.is_full) {
      if (msg4 == nullptr) {
        if (m <= kMtpBlockSize) {
          launch_attn_res_rmsnorm_m1(
              bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
              gw_.attn_queries[layer_idx - 1], lw.attn_norm, nullptr, nullptr,
              q_in_, nullptr, nullptr, /*R=*/1, stream_, m);
        } else {
          launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                          /*partial_is_bf16=*/true,
                          gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/1, m,
                          kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(ar_out_, lw.attn_norm, q_in_, m, kHidden,
                                     stream_);
        }
      } else {
        if (!ar_precomputed) {
          launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                          /*partial_is_bf16=*/true,
                          gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/1, m,
                          kHidden, stream_);
        }
        if (m == 1) {
          launch_batched_msg_gate_rmsnorm3_m1(
              ar_out_, ar_out_, ar_out_, msg4, msg4 + kHidden,
              msg4 + 2 * kHidden, lw.ctrl[0].down, lw.ctrl[0].forget,
              lw.ctrl[0].gain, lw.ctrl[1].down, lw.ctrl[1].forget,
              lw.ctrl[1].gain, lw.ctrl[2].down, lw.ctrl[2].forget,
              lw.ctrl[2].gain, lw.attn_norm, lw.attn_norm, lw.attn_norm, q_in_,
              k_in_, v_in_, cat_buf_, g_rank_buf_, gate_out_, stream_);
        } else {
          for (int c = 0; c < 3; ++c) {
            float* go = gate_out_ + static_cast<size_t>(c) * m * kHidden;
            apply_message_gate(ar_out_,
                               msg4 + static_cast<size_t>(c) * m * kHidden,
                               lw.ctrl[c], go, m);
            dev_bf16* dst = (c == 0) ? q_in_ : (c == 1 ? k_in_ : v_in_);
            launch_rmsnorm_f32_to_bf16(go, lw.attn_norm, dst, m, kHidden,
                                       stream_);
          }
        }
        k_ptr = k_in_;
        v_ptr = v_in_;
      }
    } else {
      if (msg4 == nullptr && m <= kMtpBlockSize) {
        launch_attn_res_rmsnorm_m1(
            bs_buf_, bs_stride, K_bs, h_cur_, /*partial_is_bf16=*/true,
            gw_.attn_queries[layer_idx - 1], lw.q_norm, lw.k_norm, lw.v_norm,
            q_in_, k_in_, v_in_, /*R=*/3, stream_, m);
      } else {
        if (!ar_precomputed) {
          launch_attn_res(bs_buf_, bs_stride, K_bs, h_cur_,
                          /*partial_is_bf16=*/true,
                          gw_.attn_queries[layer_idx - 1], ar_out_, /*R=*/3, m,
                          kHidden, stream_);
        }
        const float* q0 = ar_out_;
        const float* k0 = ar_out_ + static_cast<size_t>(m) * kHidden;
        const float* v0 = ar_out_ + static_cast<size_t>(2) * m * kHidden;
        if (msg4 != nullptr && m == 1) {
          launch_batched_msg_gate_rmsnorm3_m1(
              q0, k0, v0, msg4, msg4 + kHidden, msg4 + 2 * kHidden,
              lw.ctrl[0].down, lw.ctrl[0].forget, lw.ctrl[0].gain,
              lw.ctrl[1].down, lw.ctrl[1].forget, lw.ctrl[1].gain,
              lw.ctrl[2].down, lw.ctrl[2].forget, lw.ctrl[2].gain, lw.q_norm,
              lw.k_norm, lw.v_norm, q_in_, k_in_, v_in_, cat_buf_, g_rank_buf_,
              gate_out_, stream_);
        } else {
          if (msg4 != nullptr) {
            float* gq = gate_out_;
            float* gk = gate_out_ + static_cast<size_t>(m) * kHidden;
            float* gv = gate_out_ + static_cast<size_t>(2) * m * kHidden;
            apply_message_gate(q0, msg4, lw.ctrl[0], gq, m);
            apply_message_gate(k0, msg4 + static_cast<size_t>(m) * kHidden,
                               lw.ctrl[1], gk, m);
            apply_message_gate(v0, msg4 + static_cast<size_t>(2) * m * kHidden,
                               lw.ctrl[2], gv, m);
            q0 = gq;
            k0 = gk;
            v0 = gv;
          }
          launch_rmsnorm_f32_to_bf16(q0, lw.q_norm, q_in_, m, kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(k0, lw.k_norm, k_in_, m, kHidden, stream_);
          launch_rmsnorm_f32_to_bf16(v0, lw.v_norm, v_in_, m, kHidden, stream_);
        }
      }
      k_ptr = k_in_;
      v_ptr = v_in_;
    }

    // 2. Self-Attention Q/K/V projections + sconv + L2 clip / norm / log_scale.
    float* ck = conv_k_ + static_cast<size_t>(slot) * kKVWidth * kConvK;
    float* cv = conv_v_ + static_cast<size_t>(slot) * kKVWidth * kConvK;
    float* ca = conv_attn_ + static_cast<size_t>(slot) * kHidden * kConvK;
    float* cm = conv_mlp_ + static_cast<size_t>(slot) * kHidden * kConvK;

    float* ck_snap =
        save_snaps ? (conv_k_snap_ + static_cast<size_t>(slot) * kMtpBlockSize *
                                         kKVWidth * kConvK)
                   : nullptr;
    float* cv_snap =
        save_snaps ? (conv_v_snap_ + static_cast<size_t>(slot) * kMtpBlockSize *
                                         kKVWidth * kConvK)
                   : nullptr;
    float* ca_snap =
        save_snaps ? (conv_attn_snap_ + static_cast<size_t>(slot) *
                                            kMtpBlockSize * kHidden * kConvK)
                   : nullptr;
    float* cm_snap =
        save_snaps ? (conv_mlp_snap_ + static_cast<size_t>(slot) *
                                           kMtpBlockSize * kHidden * kConvK)
                   : nullptr;

    dev_bf16* kc = k_cache_ + static_cast<size_t>(slot) * max_seq_ * kKVWidth;
    dev_bf16* vc = v_cache_ + static_cast<size_t>(slot) * max_seq_ * kKVWidth;
    int K_mlp = K_bs;

    if (m == 1 && !save_snaps) {
      const int* pos_dev = (d_pos_scalar != nullptr) ? d_pos_scalar : d_pos_;
      dev_bf16* dyn_wk = dyn_w_buf_;
      dev_bf16* dyn_wv = dyn_w_buf_ + kKVHeads * kConvK;

      // 2a. Fused Q + K + V + Gate + Rel + Sink (+ K/V dyn_sconv_proj) GEMV.
      launch_fused_qkv_gate_rel_sink_m1(
          q_ptr, k_ptr, v_ptr, lw.wq, lw.wk, lw.wv, lw.wgate, lw.wrel, lw.wsink,
          lw.k_sconv_proj, lw.v_sconv_proj, q_buf_, k_buf_, v_buf_, gate_raw_,
          rel_s_buf_, sink_buf_, dyn_wk, dyn_wv, lw.is_full, stream_);

      // 2b. Fused Q/K/V/Rel post-ops (sconv + l2_clip + head_rmsnorm + log_scale) + KV cache write.
      launch_fused_qkv_rel_post_kvwrite_m1(
          q_buf_, lw.q_clip_scale, k_buf_, lw.k_sconv, dyn_wk, ck, kc, v_buf_,
          lw.v_sconv, dyn_wv, cv, vc, rel_s_buf_, lw.rel_clip_scale, pos_dev,
          lw.is_full, kQkL2Clip, kRelL2Clip, kLogScaleAlpha, kLogScaleFloor,
          stream_);

      // 2c. Vectorized GQA attention with coalesced rel_proj_t + fused sigmoid gate epilogue!
      launch_attention(q_buf_, kc, vc, rel_s_buf_, lw.rel_proj_t, sink_buf_,
                       attn_out_, /*m=*/1, start_pos, pos_dev, !lw.is_full,
                       kSwaWindow, kRelExtent, stream_, gate_raw_);

      // 2d+3+4. Zero-SMEM fused Wo + attn_sconv + residual (+ bs_buf copy).
      dev_bf16* bs_dst =
          is_boundary ? (bs_buf_ + static_cast<size_t>(K_bs) * bs_stride)
                      : nullptr;
      launch_fused_wo_sconv_res_m1(attn_out_, lw.wo, lw.attn_sconv, ca, h_cur_,
                                   residual_f32_, bs_dst, stream_);
      if (is_boundary) K_mlp = K_bs + 1;
    } else {
      // Q
      launch_linear_bf16(cublas_, q_ptr, lw.wq, q_buf_, m, kHidden, kQWidth,
                         stream_);
      launch_scaled_l2_clip(q_buf_, lw.q_clip_scale, q_buf_, m, kQHeads,
                            kHeadDim, kQkL2Clip, stream_);
      if (lw.is_full) {
        if (d_pos_scalar != nullptr) {
          launch_log_scale_devpos(q_buf_, q_buf_, d_pos_scalar, kQHeads,
                                  kHeadDim, kLogScaleAlpha, kLogScaleFloor,
                                  stream_, m);
        } else {
          launch_log_scale(q_buf_, q_buf_, d_pos_, m, kQHeads, kHeadDim,
                           kLogScaleAlpha, kLogScaleFloor, stream_);
        }
      }

      // K
      launch_linear_bf16(cublas_, k_ptr, lw.wk, k_buf_, m, kHidden, kKVWidth,
                         stream_);
      if (!lw.is_full) {
        launch_static_sconv4(k_buf_, lw.k_sconv, ck, k_conv_, m, kKVWidth,
                             stream_, ck_snap);
      } else {
        launch_linear_bf16(cublas_, k_ptr, lw.k_sconv_proj, dyn_w_buf_, m,
                           kHidden, kKVHeads * kConvK, stream_);
        launch_dynamic_sconv4(k_buf_, dyn_w_buf_, lw.k_sconv, ck, k_conv_, m,
                              kKVHeads, kHeadDim, stream_, ck_snap);
      }
      launch_l2_clip(k_conv_, k_conv_, m, kKVHeads, kHeadDim, kQkL2Clip,
                     stream_);

      // V
      launch_linear_bf16(cublas_, v_ptr, lw.wv, v_buf_, m, kHidden, kKVWidth,
                         stream_);
      if (!lw.is_full) {
        launch_static_sconv4(v_buf_, lw.v_sconv, cv, v_conv_, m, kKVWidth,
                             stream_, cv_snap);
      } else {
        launch_linear_bf16(cublas_, v_ptr, lw.v_sconv_proj, dyn_w_buf_, m,
                           kHidden, kKVHeads * kConvK, stream_);
        launch_dynamic_sconv4(v_buf_, dyn_w_buf_, lw.v_sconv, cv, v_conv_, m,
                              kKVHeads, kHeadDim, stream_, cv_snap);
      }
      launch_head_rmsnorm(v_conv_, v_conv_, m * kKVHeads, kHeadDim, stream_);

      // KV Cache write.
      if (d_pos_scalar != nullptr) {
        launch_kv_write_devpos(k_conv_, v_conv_, kc, vc, d_pos_scalar, kKVHeads,
                               kHeadDim, stream_, m);
      } else {
        launch_kv_write(k_conv_, v_conv_, kc, vc, start_pos, m, kKVHeads,
                        kHeadDim, stream_);
      }

      // Relative position bias states & sinks.
      launch_linear_bf16(cublas_, q_ptr, lw.wrel, rel_s_buf_, m, kHidden,
                         kQHeads * kRelDim, stream_);
      launch_scaled_l2_clip(rel_s_buf_, lw.rel_clip_scale, rel_s_buf_, m,
                            kQHeads, kRelDim, kRelL2Clip, stream_);
      if (lw.is_full) {
        if (d_pos_scalar != nullptr) {
          launch_log_scale_devpos(rel_s_buf_, rel_s_buf_, d_pos_scalar, kQHeads,
                                  kRelDim, kLogScaleAlpha, kLogScaleFloor,
                                  stream_, m);
        } else {
          launch_log_scale(rel_s_buf_, rel_s_buf_, d_pos_, m, kQHeads, kRelDim,
                           kLogScaleAlpha, kLogScaleFloor, stream_);
        }
      }
      launch_linear_bf16(cublas_, q_ptr, lw.wsink, sink_buf_, m, kHidden,
                         kQHeads, stream_);

      // Output gate projection -> fused sigmoid gate epilogue inside attention_kernel!
      launch_linear_bf16(cublas_, q_ptr, lw.wgate, gate_raw_, m, kHidden,
                         kQWidth, stream_);
      launch_attention(q_buf_, kc, vc, rel_s_buf_, lw.rel_proj_t, sink_buf_,
                       attn_out_, m, start_pos, d_pos_scalar, !lw.is_full,
                       kSwaWindow, kRelExtent, stream_, gate_raw_);
      launch_linear_bf16(cublas_, attn_out_, lw.wo, o_buf_, m, kQWidth, kHidden,
                         stream_);

      // 3. Post-attention short conv.
      launch_static_sconv4(o_buf_, lw.attn_sconv, ca, sconv_out_, m, kHidden,
                           stream_, ca_snap);

      // 4. Residual & block boundary update.
      if (is_boundary) {
        launch_bf16_to_f32(sconv_out_, residual_f32_, m * kHidden, stream_);
        INK_CUDA_CHECK(cudaMemcpyAsync(
            bs_buf_ + static_cast<size_t>(K_bs) * bs_stride, h_cur_,
            static_cast<size_t>(m) * kHidden * sizeof(dev_bf16),
            cudaMemcpyDeviceToDevice, stream_));
        K_mlp = K_bs + 1;
      } else {
        launch_add_bf16_to_f32(h_cur_, sconv_out_, residual_f32_, m * kHidden,
                               stream_);
      }
    }

    // 5. MLP input (AR_1 + optional MessageGate + RMSNorm).
    if (msg4 == nullptr && m <= kMtpBlockSize) {
      launch_attn_res_rmsnorm_m1(bs_buf_, bs_stride, K_mlp, residual_f32_,
                                 /*partial_is_bf16=*/false,
                                 gw_.mlp_queries[layer_idx], lw.mlp_norm,
                                 nullptr, nullptr, mlp_in_, nullptr, nullptr,
                                 /*R=*/1, stream_, m);
    } else {
      launch_attn_res(bs_buf_, bs_stride, K_mlp, residual_f32_,
                      /*partial_is_bf16=*/false, gw_.mlp_queries[layer_idx],
                      ar_out_, /*R=*/1, m, kHidden, stream_);
      const float* mlp_pre = ar_out_;
      if (msg4 != nullptr) {
        apply_message_gate(ar_out_, msg4 + static_cast<size_t>(3) * m * kHidden,
                           lw.ctrl[3], gate_out_, m);
        mlp_pre = gate_out_;
      }
      launch_rmsnorm_f32_to_bf16(mlp_pre, lw.mlp_norm, mlp_in_, m, kHidden,
                                 stream_);
    }

    // 6. Sparse MoE (128 experts, top-8, NVFP4 layers 0..19 / MXFP8 20..23)
    //    + 7. Post-MLP conv + residual -> h_cur_.
    if (m == 1 && !save_snaps) {
      if (lw.experts.nvfp4) {
        launch_moe_turbo_nvfp4_m1(
            mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
            lw.experts.w13_scale, lw.experts.w13_amax, lw.experts.w13_denom,
            lw.experts.w2, lw.experts.w2_scale, lw.experts.w2_amax,
            lw.experts.w2_denom, lw.mlp_sconv, cm, residual_f32_,
            router_logits_, topk_idx_, topk_w_, moe_inter_, h_cur_, kRouteScale,
            stream_);
      } else {
        launch_moe_turbo_mxfp8_m1(
            mlp_in_, lw.router_w, lw.router_bias, lw.experts.w13,
            lw.experts.w13_scale, lw.experts.w2, lw.experts.w2_scale,
            lw.mlp_sconv, cm, residual_f32_, router_logits_, topk_idx_, topk_w_,
            moe_inter_, h_cur_, kRouteScale, stream_);
      }
    } else if (m >= 2 && m <= kMtpBlockSize) {
      launch_linear_bf16_f32out(cublas_, mlp_in_, lw.router_w, router_logits_,
                                m, kHidden, kExperts, stream_);
      launch_router_topk_from_logits(router_logits_, lw.router_bias, topk_idx_,
                                     topk_w_, m, kExperts, kTopK, kRouteScale,
                                     stream_);
      if (lw.experts.nvfp4) {
        launch_moe_grouped_nvfp4_sconv_res(
            mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
            lw.experts.w13_amax, lw.experts.w13_denom, lw.experts.w2,
            lw.experts.w2_scale, lw.experts.w2_amax, lw.experts.w2_denom,
            lw.mlp_sconv, cm, cm_snap, residual_f32_, moe_g_expert_id_,
            moe_g_cnt_, moe_g_pairs_, moe_g_num_uniq_, moe_inter_, moe_partial_,
            h_cur_, m, stream_);
      } else {
        launch_moe_grouped_mxfp8_sconv_res(
            mlp_in_, topk_idx_, topk_w_, lw.experts.w13, lw.experts.w13_scale,
            lw.experts.w2, lw.experts.w2_scale, lw.mlp_sconv, cm, cm_snap,
            residual_f32_, moe_g_expert_id_, moe_g_cnt_, moe_g_pairs_,
            moe_g_num_uniq_, moe_inter_, moe_partial_, h_cur_, m, stream_);
      }
    } else {
      launch_linear_bf16_f32out(cublas_, mlp_in_, lw.router_w, router_logits_,
                                m, kHidden, kExperts, stream_);
      launch_router_topk_from_logits(router_logits_, lw.router_bias, topk_idx_,
                                     topk_w_, m, kExperts, kTopK, kRouteScale,
                                     stream_);
      if (lw.experts.nvfp4) {
        launch_moe_w13_swiglu_nvfp4(mlp_in_, topk_idx_, lw.experts.w13,
                                    lw.experts.w13_scale, lw.experts.w13_amax,
                                    lw.experts.w13_denom, moe_inter_, m,
                                    stream_);
        launch_moe_w2_nvfp4(moe_inter_, topk_idx_, topk_w_, lw.experts.w2,
                            lw.experts.w2_scale, lw.experts.w2_amax,
                            lw.experts.w2_denom, moe_partial_, moe_out_, m,
                            stream_);
      } else {
        launch_moe_w13_swiglu_mxfp8(mlp_in_, topk_idx_, lw.experts.w13,
                                    lw.experts.w13_scale, moe_inter_, m,
                                    stream_);
        launch_moe_w2_mxfp8(moe_inter_, topk_idx_, topk_w_, lw.experts.w2,
                            lw.experts.w2_scale, moe_partial_, moe_out_, m,
                            stream_);
      }
      launch_static_sconv4(moe_out_, lw.mlp_sconv, cm, sconv_out_, m, kHidden,
                           stream_, cm_snap);
      launch_add_f32_bf16_to_bf16(residual_f32_, sconv_out_, h_cur_,
                                  m * kHidden, stream_);
    }
  }

  void capture_tap(int tap_slot, int m) {
    // Copy h_cur_ [m, H] into mtp_taps_ [m, 4, H] at slot tap_slot.
    // Use 2D memcpy: width = H * 2B, dst_pitch = 4 * H * 2B, src_pitch = H * 2B.
    INK_CUDA_CHECK(cudaMemcpy2DAsync(
        mtp_taps_ + static_cast<size_t>(tap_slot) * kHidden,
        4 * kHidden * sizeof(dev_bf16), h_cur_, kHidden * sizeof(dev_bf16),
        kHidden * sizeof(dev_bf16), m, cudaMemcpyDeviceToDevice, stream_));
  }

  // Full 48-visit forward body.
  // If d_pos_scalar != nullptr, m MUST be 1 and this function is 100% CUDA-Graph safe!
  // keep_all_logits: if true (m <= 8), computes logits for all m tokens;
  // otherwise computes logits for the last token only.
  void forward_body(int m, int start_pos, const int* d_pos_scalar,
                    bool keep_all_logits, bool capture_taps, bool save_snaps) {
    const int bs_stride = cap_m_ * kHidden;
    const size_t h_bytes = static_cast<size_t>(m) * kHidden * sizeof(dev_bf16);

    // Embed + embed_norm.
    launch_embed_norm(d_ids_, gw_.embed, gw_.embed_norm, h_cur_, m, kHidden,
                      stream_);

    int K_bs = 0;

    // 1. Prelude: layers 0..5 (visits 0..5).
    for (int i = 0; i < kLoopStart; ++i) {
      if (capture_taps && i == 5) capture_tap(0, m);  // visit 5
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;  // i=0 -> K_bs=1
    }

    // Save pre-loop hidden state (bs[0] stays untouched!).
    INK_CUDA_CHECK(
        cudaMemcpyAsync(h_pre_, h_cur_, h_bytes, cudaMemcpyDeviceToDevice, stream_));

    // 2. Core Pass 0: layers 6..17 (visits 6..17, slots 6..17).
    for (int i = kLoopStart; i < kLoopEnd; ++i) {
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;  // i=6 -> 2, i=12 -> 3
    }

    // 3. Core Passes 1 & 2 (visits 18..29 and 30..41).
    const int num_loop = kLoopEnd - kLoopStart;  // 12
    for (int p = 1; p < kPasses; ++p) {
      // Freeze previous pass bank: bs[2] (L12_in) + h_cur_ (L17_out).
      INK_CUDA_CHECK(cudaMemcpyAsync(prev_bs_buf_,
                                     bs_buf_ + static_cast<size_t>(2) * bs_stride,
                                     h_bytes, cudaMemcpyDeviceToDevice, stream_));
      INK_CUDA_CHECK(cudaMemcpyAsync(h_prev_, h_cur_, h_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      // Restore pre-loop h and K_bs=1.
      INK_CUDA_CHECK(cudaMemcpyAsync(h_cur_, h_pre_, h_bytes,
                                     cudaMemcpyDeviceToDevice, stream_));
      K_bs = 1;

      const int cache_offset = kLayers + (p - 1) * num_loop - kLoopStart;
      for (int l = 0; l < num_loop; ++l) {
        const int i = kLoopStart + l;
        const int visit = kLoopStart + p * num_loop + l;
        if (capture_taps && visit == 23) capture_tap(1, m);  // p=1, i=11
        if (capture_taps && visit == 41) capture_tap(2, m);  // p=2, i=17
        if (m == 1) {
          const int r_attn = lw_[i].is_full ? 3 : 1;
          launch_fused_msg4_and_attn_res_m1(
              prev_bs_buf_, h_prev_,
              gw_.message_queries + static_cast<size_t>(l) * 4 * kHidden,
              msg4_buf_, bs_buf_, bs_stride, K_bs, h_cur_,
              gw_.attn_queries[i - 1], ar_out_, r_attn, stream_);
          run_layer(i, i + cache_offset, m, start_pos, d_pos_scalar, K_bs,
                    msg4_buf_, save_snaps, /*ar_precomputed=*/true);
        } else {
          launch_attn_res(prev_bs_buf_, bs_stride, /*K=*/1, h_prev_,
                          /*partial_is_bf16=*/true,
                          gw_.message_queries + static_cast<size_t>(l) * 4 * kHidden,
                          msg4_buf_, /*R=*/4, m, kHidden, stream_);
          run_layer(i, i + cache_offset, m, start_pos, d_pos_scalar, K_bs,
                    msg4_buf_, save_snaps, /*ar_precomputed=*/false);
        }
        if (i % kBlockBoundary == 0) ++K_bs;  // i=6 -> 2, i=12 -> 3
      }
    }

    // 4. Coda: layers 18..23 (visits 42..47, slots 18..23).
    for (int i = kLoopEnd; i < kLayers; ++i) {
      run_layer(i, i, m, start_pos, d_pos_scalar, K_bs, nullptr, save_snaps);
      if (i % kBlockBoundary == 0) ++K_bs;  // i=18 -> K_bs=4
    }

    // 5. Final AR (K=4 + partial = 5 sources) + final_norm.
    if (m <= kMtpBlockSize) {
      launch_attn_res_rmsnorm_m1(bs_buf_, bs_stride, /*K=*/4, h_cur_,
                                 /*partial_is_bf16=*/true, gw_.output_query,
                                 gw_.final_norm, nullptr, nullptr, h_cur_,
                                 nullptr, nullptr, /*R=*/1, stream_, m);
    } else {
      launch_attn_res(bs_buf_, bs_stride, /*K=*/4, h_cur_,
                      /*partial_is_bf16=*/true, gw_.output_query, ar_out_,
                      /*R=*/1, m, kHidden, stream_);
      launch_rmsnorm_f32_to_bf16(ar_out_, gw_.final_norm, h_cur_, m, kHidden,
                                 stream_);
    }
    if (capture_taps) capture_tap(3, m);  // sentinel 48

    // 6. Unembed + softcap(30.0) + argmax.
    const int keep_m = keep_all_logits ? m : 1;
    const dev_bf16* h_unembed =
        keep_all_logits ? h_cur_
                        : (h_cur_ + static_cast<size_t>(m - 1) * kHidden);
    if (keep_m == 1) {
      launch_unembed_softcap_argmax_m1(h_unembed, gw_.unembed, logits_f32_,
                                       argmax_part_val_, argmax_part_idx_,
                                       d_argmax_, kHidden, kVocabOut,
                                       kLogitSoftcap, num_sms_, stream_);
    } else {
      launch_linear_bf16_f32out(cublas_, h_unembed, gw_.unembed, logits_f32_,
                                keep_m, kHidden, kVocabOut, stream_);
      launch_softcap_f32(logits_f32_, keep_m * kVocabOut, kLogitSoftcap,
                         stream_);
      launch_argmax_f32_batched(logits_f32_, argmax_part_val_, argmax_part_idx_,
                                d_argmax_, keep_m, kVocabOut, stream_);
    }
  }

  // ---- Single-Stream Decode (with optional CUDA Graph) --------------------

  int step_decode_m1(int tok_id) {
    if (cur_pos_ >= max_seq_) {
      throw std::runtime_error("max_seq exceeded during decode");
    }
    *h_pinned_id_ = tok_id;
    *h_pinned_pos_ = cur_pos_;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pinned_pos_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    if (use_cuda_graph_) {
      if (!graph_captured_) {
        INK_CUDA_CHECK(
            cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        forward_body(/*m=*/1, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                     /*keep_all_logits=*/true, /*capture_taps=*/false,
                     /*save_snaps=*/false);
        INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &decode_graph_));
        INK_CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_,
                                            nullptr, nullptr, 0));
        graph_captured_ = true;
      }
      INK_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_));
    } else {
      forward_body(/*m=*/1, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                   /*keep_all_logits=*/true, /*capture_taps=*/false,
                   /*save_snaps=*/false);
    }

    INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    ++cur_pos_;
    return *h_pinned_argmax_;
  }

  // ---- MTP Helpers (Inject Ctx KV + Propose 7 Drafts + Verify & Rollback) -

  void mtp_inject_ctx(int start_pos, int n_commit) {
    // Inject n_commit target taps (mtp_taps_[0..n_commit-1]) into MTP layers 0..2
    // ctx KV at positions start_pos .. start_pos + n_commit - 1, and update f_rnn
    // from row n_commit - 1.
    for (int i = 0; i < kMtpLayers; ++i) {
      const auto& ml = mw_.layers[i];
      launch_mtp_mix_rmsnorm(mtp_taps_, mw_.fuse_alpha + i * 4, ml.dflare_norm,
                             mtp_mix_tmp_, n_commit, kHidden, stream_);
      dev_bf16* ck = mtp_ctx_k_ +
                     (static_cast<size_t>(i) * max_seq_ + start_pos) * kKVWidth;
      dev_bf16* cv = mtp_ctx_v_ +
                     (static_cast<size_t>(i) * max_seq_ + start_pos) * kKVWidth;
      launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wk_ctx, ck, n_commit,
                         kHidden, kKVWidth, stream_);
      launch_linear_bf16(cublas_, mtp_mix_tmp_, ml.wv_ctx, cv, n_commit,
                         kHidden, kKVWidth, stream_);
      launch_head_rmsnorm_weighted(ck, ml.k_norm_ctx, ck, n_commit * kKVHeads,
                                   kHeadDim, stream_);
      launch_rope_neox(ck, n_commit, kKVHeads, kHeadDim, start_pos,
                       kMtpRopeTheta, stream_);
    }
    // Update f_rnn from last committed tap row (index n_commit - 1).
    launch_mtp_mix_rmsnorm(
        mtp_taps_ + static_cast<size_t>(n_commit - 1) * 4 * kHidden,
        mw_.fuse_alpha + 3 * 4, mw_.markov_dflare_norm, mtp_f_rnn_, 1, kHidden,
        stream_);
    mtp_ctx_len_ = start_pos + n_commit;
  }

  void mtp_propose_7(int anchor_id, int anchor_pos, int out_drafts[7]) {
    // 1. Build 8-row block embeddings: row 0 = embed_norm(embed[anchor_id]),
    //    rows 1..7 = mask_embed.
    *h_pinned_id_ = anchor_id;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_pinned_id_, sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    launch_embed_norm(d_ids_, gw_.embed, gw_.embed_norm, mtp_x_, 1, kHidden,
                      stream_);
    for (int j = 1; j < kMtpBlockSize; ++j) {
      INK_CUDA_CHECK(cudaMemcpyAsync(
          mtp_x_ + static_cast<size_t>(j) * kHidden, mw_.mask_embed,
          kHidden * sizeof(dev_bf16), cudaMemcpyDeviceToDevice, stream_));
    }

    // 2. Run 3 dense MTP layers (m = 8, bidirectional within block + ctx KV).
    constexpr int B = kMtpBlockSize;
    for (int i = 0; i < kMtpLayers; ++i) {
      const auto& ml = mw_.layers[i];
      launch_rmsnorm(mtp_x_, ml.input_norm, mtp_h_, B, kHidden, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wq, mtp_q_, B, kHidden, kQWidth,
                         stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wk, mtp_k_, B, kHidden, kKVWidth,
                         stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wv, mtp_v_, B, kHidden, kKVWidth,
                         stream_);
      launch_head_rmsnorm_weighted(mtp_q_, ml.q_norm, mtp_q_, B * kQHeads,
                                   kHeadDim, stream_);
      launch_head_rmsnorm_weighted(mtp_k_, ml.k_norm, mtp_k_, B * kKVHeads,
                                   kHeadDim, stream_);
      launch_rope_neox(mtp_q_, B, kQHeads, kHeadDim, anchor_pos, kMtpRopeTheta,
                       stream_);
      launch_rope_neox(mtp_k_, B, kKVHeads, kHeadDim, anchor_pos, kMtpRopeTheta,
                       stream_);

      const dev_bf16* ck =
          mtp_ctx_k_ + static_cast<size_t>(i) * max_seq_ * kKVWidth;
      const dev_bf16* cv =
          mtp_ctx_v_ + static_cast<size_t>(i) * max_seq_ * kKVWidth;
      launch_mtp_block_attention(mtp_q_, ck, cv, mtp_k_, mtp_v_, mtp_a_,
                                 mtp_ctx_len_, B, ml.is_sliding, kSwaWindow,
                                 stream_);
      launch_linear_bf16(cublas_, mtp_a_, ml.wo, mtp_o_, B, kQWidth, kHidden,
                         stream_);
      launch_add_bf16(mtp_x_, mtp_o_, mtp_x_, B * kHidden, stream_);

      launch_rmsnorm(mtp_x_, ml.post_attn_norm, mtp_h_, B, kHidden, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wgate, mtp_gate_, B, kHidden,
                         kMtpInter, stream_);
      launch_linear_bf16(cublas_, mtp_h_, ml.wup, mtp_up_, B, kHidden,
                         kMtpInter, stream_);
      launch_silu_mul_bf16(mtp_gate_, mtp_up_, mtp_gate_, B * kMtpInter,
                           stream_);
      launch_linear_bf16(cublas_, mtp_gate_, ml.wdown, mtp_o_, B, kMtpInter,
                         kHidden, stream_);
      launch_add_bf16(mtp_x_, mtp_o_, mtp_x_, B * kHidden, stream_);
    }

    // 3. Final MTP norm -> discard column 0 -> draft base logits z[0..6].
    launch_rmsnorm(mtp_x_, mw_.final_norm, mtp_h_, B, kHidden, stream_);
    const dev_bf16* hstep_base = mtp_h_ + kHidden;  // rows 1..7
    launch_linear_bf16(cublas_, hstep_base, gw_.unembed, mtp_z_base_,
                       kMtpDraftTokens, kHidden, kVocabOut, stream_);

    // 4. Zero-sync 7-step Markov RNN walk on device: writes draft IDs into d_ids_[1..7]!
    INK_CUDA_CHECK(cudaMemsetAsync(mtp_state_, 0,
                                   2 * kMtpMarkovRank * sizeof(dev_bf16),
                                   stream_));
    for (int j = 0; j < kMtpDraftTokens; ++j) {
      const dev_bf16* s_in = mtp_state_ + (j & 1) * kMtpMarkovRank;
      dev_bf16* s_out = mtp_state_ + ((j + 1) & 1) * kMtpMarkovRank;
      launch_markov_rnn_step_devid(
          s_in, s_out, d_ids_ + j, mw_.markov_w1,
          hstep_base + static_cast<size_t>(j) * kHidden, mtp_f_rnn_, mw_.rnn_w,
          mw_.rnn_b, mtp_latent_, kMtpMarkovRank, kHidden, stream_);
      launch_markov_wfold_combine_softcap_argmax(
          mtp_latent_, mw_.w_fold,
          mtp_z_base_ + static_cast<size_t>(j) * kVocabOut, mw_.b_fold,
          logits_f32_, argmax_part_val_, argmax_part_idx_, d_ids_ + (j + 1),
          kMtpMarkovRank, kVocabOut, kLogitSoftcap, stream_);
    }
    if (out_drafts != nullptr) {
      INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_id_, d_ids_,
                                     kMtpBlockSize * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream_));
      INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      for (int j = 0; j < kMtpDraftTokens; ++j) {
        out_drafts[j] = h_pinned_id_[j + 1];
      }
    }
  }

  void restore_conv_snaps(int snap_idx) {
    // Single-launch GPU restore of all 48 slots' conv states from snapshot snap_idx.
    launch_restore_conv_snaps(conv_k_, conv_k_snap_, conv_v_, conv_v_snap_,
                              conv_attn_, conv_attn_snap_, conv_mlp_,
                              conv_mlp_snap_, kTotalCacheSlots, kMtpBlockSize,
                              snap_idx, kKVWidth, kHidden, stream_);
  }

  // ---- Public API Implementations -----------------------------------------

  std::vector<float> forward_logits(const std::vector<int>& ids,
                                    bool first_call) {
    if (first_call) reset_cache();
    const int m = static_cast<int>(ids.size());
    if (m <= 0) throw std::invalid_argument("ids must be non-empty");
    if (cur_pos_ + m > max_seq_)
      throw std::runtime_error("sequence exceeds max_seq");
    ensure_workspace(m);

    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = cur_pos_ + i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, ids.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

    forward_body(m, cur_pos_, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/false,
                 /*save_snaps=*/false);
    std::vector<float> out(kVocabOut);
    INK_CUDA_CHECK(cudaMemcpyAsync(out.data(), logits_f32_,
                                   kVocabOut * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ += m;
    return out;
  }

  GenResult generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                     bool use_mtp) {
    if (use_mtp && !mw_.loaded) {
      throw std::runtime_error(
          "MTP requested but Engine was created with enable_mtp=false");
    }
    reset_cache();
    const int m = static_cast<int>(prompt_ids.size());
    if (m <= 0) throw std::invalid_argument("empty prompt_ids");
    if (m + max_new_tokens + kMtpBlockSize > max_seq_) {
      throw std::runtime_error("prompt + max_new_tokens exceeds max_seq");
    }
    ensure_workspace(std::max(m, kMtpBlockSize));

    GenResult res;
    res.prefill_tokens = m;
    res.load_ms = load_ms_;

    // Prefill.
    const auto t_pre = std::chrono::steady_clock::now();
    std::vector<int> pos_h(m);
    for (int i = 0; i < m; ++i) pos_h[i] = i;
    INK_CUDA_CHECK(cudaMemcpyAsync(d_ids_, prompt_ids.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_h.data(), m * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
    forward_body(m, /*start_pos=*/0, /*d_pos_scalar=*/nullptr,
                 /*keep_all_logits=*/false, /*capture_taps=*/use_mtp,
                 /*save_snaps=*/false);
    if (use_mtp) {
      mtp_inject_ctx(/*start_pos=*/0, m);
    }
    INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
    INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = m;
    int cur_tok = *h_pinned_argmax_;
    res.prefill_ms = ms_since(t_pre);

    if (max_new_tokens <= 0) {
      res.peak_bytes = peak_bytes_;
      return res;
    }
    res.ids.push_back(cur_tok);
    if (cur_tok == kEosId || static_cast<int>(res.ids.size()) >= max_new_tokens) {
      res.peak_bytes = peak_bytes_;
      return res;
    }

    // Decode loop.
    const auto t_dec = std::chrono::steady_clock::now();
    if (!use_mtp) {
      while (static_cast<int>(res.ids.size()) < max_new_tokens) {
        cur_tok = step_decode_m1(cur_tok);
        res.ids.push_back(cur_tok);
        ++res.decode_steps;
        if (cur_tok == kEosId) break;
      }
    } else {
      // 3-layer Markov MTP speculative decode (block_size=8, 7 drafts + anchor).
      // Zero-sync Markov walk + CUDA-Graph-captured m=8 verify -> 1 sync per round!
      while (static_cast<int>(res.ids.size()) < max_new_tokens) {
        const int anchor = cur_tok;
        const int anchor_pos = cur_pos_;
        // Populate d_ids_[0..7] on device (zero host syncs!).
        mtp_propose_7(anchor, anchor_pos, nullptr);
        INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_id_, d_ids_,
                                       kMtpBlockSize * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));

        *h_pinned_pos_ = anchor_pos;
        INK_CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pinned_pos_, sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
        if (use_cuda_graph_) {
          if (!mtp_graph_captured_) {
            INK_CUDA_CHECK(
                cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_body(kMtpBlockSize, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                         /*keep_all_logits=*/true, /*capture_taps=*/true,
                         /*save_snaps=*/true);
            INK_CUDA_CHECK(cudaStreamEndCapture(stream_, &mtp_verify_graph_));
            INK_CUDA_CHECK(cudaGraphInstantiate(&mtp_verify_graph_exec_,
                                                mtp_verify_graph_, nullptr,
                                                nullptr, 0));
            mtp_graph_captured_ = true;
          }
          INK_CUDA_CHECK(cudaGraphLaunch(mtp_verify_graph_exec_, stream_));
        } else {
          forward_body(kMtpBlockSize, /*start_pos=*/0, /*d_pos_scalar=*/d_pos_,
                       /*keep_all_logits=*/true, /*capture_taps=*/true,
                       /*save_snaps=*/true);
        }
        INK_CUDA_CHECK(cudaMemcpyAsync(h_pinned_argmax_, d_argmax_,
                                       kMtpBlockSize * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
        INK_CUDA_CHECK(cudaStreamSynchronize(stream_));

        // Greedy acceptance.
        int n_acc = 0;
        while (n_acc < kMtpDraftTokens &&
               h_pinned_id_[n_acc + 1] == h_pinned_argmax_[n_acc]) {
          ++n_acc;
        }
        const int bonus = h_pinned_argmax_[n_acc];
        const int commit_len = n_acc + 1;

        // Rollback conv_states if commit_len < 8.
        if (commit_len < kMtpBlockSize) {
          restore_conv_snaps(commit_len - 1);
        }
        // Inject ctx KV for the commit_len committed verify rows.
        mtp_inject_ctx(anchor_pos, commit_len);
        cur_pos_ = anchor_pos + commit_len;

        ++res.mtp_rounds;
        res.mtp_accepted += n_acc;

        bool hit_eos = false;
        for (int k = 0; k < n_acc; ++k) {
          if (static_cast<int>(res.ids.size()) < max_new_tokens) {
            const int tok = h_pinned_id_[k + 1];
            res.ids.push_back(tok);
            ++res.decode_steps;
            if (tok == kEosId) {
              hit_eos = true;
              break;
            }
          }
        }
        if (!hit_eos && static_cast<int>(res.ids.size()) < max_new_tokens) {
          res.ids.push_back(bonus);
          ++res.decode_steps;
          if (bonus == kEosId) hit_eos = true;
        }
        cur_tok = bonus;
        if (hit_eos) break;
      }
      INK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    res.decode_ms = ms_since(t_dec);

    size_t free_b = 0, total_b = 0;
    INK_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    peak_bytes_ = std::max(peak_bytes_, total_b - free_b);
    res.peak_bytes = peak_bytes_;
    return res;
  }
};

Engine::Engine(const std::string& model_dir, int gpu, int max_seq,
               bool enable_mtp, bool use_cuda_graph)
    : impl_(std::make_unique<Impl>(model_dir, gpu, max_seq, enable_mtp,
                                   use_cuda_graph)) {}

Engine::~Engine() = default;

GenResult Engine::generate(const std::vector<int>& prompt_ids,
                           int max_new_tokens, bool use_mtp) {
  return impl_->generate(prompt_ids, max_new_tokens, use_mtp);
}

std::vector<float> Engine::forward_logits(const std::vector<int>& ids,
                                          bool first_call) {
  return impl_->forward_logits(ids, first_call);
}

void Engine::reset_cache() { impl_->reset_cache(); }
double Engine::load_ms() const { return impl_->load_ms_; }
size_t Engine::peak_bytes() const { return impl_->peak_bytes_; }

}  // namespace umminfer::inkling2
