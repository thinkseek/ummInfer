// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA native vision encoder for Inkling-2-Mini (Hopper SM90).
#include "vision_encoder.hpp"
#include "vision_kernels.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace umminfer::inkling2_vision {

namespace {

#define CUDA_CHECK(expr)                                                     \
  do {                                                                       \
    cudaError_t _err = (expr);                                               \
    if (_err != cudaSuccess) {                                               \
      std::ostringstream _oss;                                               \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "        \
           << cudaGetErrorString(_err);                                      \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(expr)                                                   \
  do {                                                                       \
    cublasStatus_t _st = (expr);                                             \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                      \
      std::ostringstream _oss;                                               \
      _oss << "cuBLASLt error at " << __FILE__ << ":" << __LINE__            \
           << ": status=" << static_cast<int>(_st);                          \
      throw std::runtime_error(_oss.str());                                  \
    }                                                                        \
  } while (0)

bool env_flag_enabled(const char* name) {
  const char* v = std::getenv(name);
  if (!v) return false;
  return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
         std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0;
}

inline int align16(int x) { return ((x + 15) / 16) * 16; }

struct LinearWeight {
  __nv_bfloat16* bf16 = nullptr;
  __nv_fp8_e4m3* fp8 = nullptr;
  float* fp8_scale = nullptr;  // [1] device float
  int N = 0;
  int K = 0;
};

struct LayerWeights {
  __nv_bfloat16* ln1_w = nullptr;
  __nv_bfloat16* ln1_b = nullptr;
  __nv_bfloat16* ln2_w = nullptr;
  __nv_bfloat16* ln2_b = nullptr;
  __nv_bfloat16* ls1_gamma = nullptr;
  __nv_bfloat16* ls2_gamma = nullptr;

  LinearWeight qkv_w;              // fused [3072, 1024]
  __nv_bfloat16* qkv_b = nullptr;  // fused [3072]

  LinearWeight out_w;              // [1024, 1024]
  __nv_bfloat16* out_b = nullptr;  // [1024]

  LinearWeight fc1_w;              // [4096, 1024]
  __nv_bfloat16* fc1_b = nullptr;  // [4096]

  LinearWeight fc2_w;              // [1024, 4096]
  __nv_bfloat16* fc2_b = nullptr;  // [1024]
};

struct GemmKey {
  int M;
  int N;
  int K;
  bool is_fp8;
  bool has_bias;
  bool operator==(const GemmKey& o) const {
    return M == o.M && N == o.N && K == o.K && is_fp8 == o.is_fp8 &&
           has_bias == o.has_bias;
  }
};

struct GemmKeyHash {
  size_t operator()(const GemmKey& k) const {
    size_t h = static_cast<size_t>(k.M);
    h = h * 1315423911u ^ static_cast<size_t>(k.N);
    h = h * 1315423911u ^ static_cast<size_t>(k.K);
    h = h * 1315423911u ^ ((k.is_fp8 ? 2u : 0u) | (k.has_bias ? 1u : 0u));
    return h;
  }
};

struct GemmPlan {
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

struct GraphKey {
  int height;
  int width;
  bool operator==(const GraphKey& o) const {
    return height == o.height && width == o.width;
  }
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& k) const {
    return (static_cast<size_t>(k.height) << 20) ^ static_cast<size_t>(k.width);
  }
};

}  // namespace

struct Inkling2VisionEncoder::Impl {
  VisionConfig cfg;
  bool use_fp8 = false;
  bool use_graph = true;

  cublasLtHandle_t lt_handle = nullptr;
  cublasLtMatmulDesc_t op_desc_bf16 = nullptr;
  cublasLtMatmulDesc_t op_desc_bf16_bias = nullptr;
  cublasLtMatmulDesc_t op_desc_fp8 = nullptr;
  cublasLtMatmulDesc_t op_desc_fp8_bias = nullptr;
  cublasLtMatmulPreference_t preference = nullptr;
  void* lt_workspace = nullptr;
  size_t lt_workspace_bytes = 32 * 1024 * 1024;  // 32 MiB

  cudaStream_t own_stream = nullptr;

  // All owned device allocations tracked for clean teardown
  std::vector<void*> weight_allocs;
  size_t weights_vram_bytes = 0;

  // Embedding & Pre-LN weights (always BF16)
  __nv_bfloat16* class_embedding = nullptr;      // [1024]
  __nv_bfloat16* cls_pos_embedding = nullptr;    // [1024]
  __nv_bfloat16* position_embedding = nullptr;   // [1024, 1024]
  __nv_bfloat16* ln_pre_w = nullptr;             // [1024]
  __nv_bfloat16* ln_pre_b = nullptr;             // [1024]
  LinearWeight patch_embedding_w;                // [1024, 1200] (always BF16)

  std::vector<LayerWeights> layers;

  // Merger / Projector weights
  LinearWeight proj_in_w;   // [4096, 4096]
  LinearWeight proj_out_w;  // [2304, 4096]

  // Grow-only reusable inference workspace
  size_t ws_rgb_cap = 0;
  uint8_t* ws_rgb_u8 = nullptr;

  size_t ws_pv_cap = 0;
  float* ws_pixel_values = nullptr;

  int ws_max_seq = 0;  // aligned-up seq_len capacity
  int ws_max_tokens = 0;
  __nv_bfloat16* ws_patches = nullptr;      // [max_patches, 1200]
  __nv_bfloat16* ws_patch_emb = nullptr;    // [max_patches, 1024]
  __nv_bfloat16* ws_hidden = nullptr;       // [max_seq_aligned, 1024]
  __nv_bfloat16* ws_norm = nullptr;         // [max_seq_aligned, 1024]
  __nv_bfloat16* ws_qkv = nullptr;          // [max_seq_aligned, 3072]
  __nv_bfloat16* ws_attn_out = nullptr;     // [max_seq_aligned, 1024]
  __nv_bfloat16* ws_proj_tmp = nullptr;     // [max_seq_aligned, 1024]
  __nv_bfloat16* ws_mlp_mid = nullptr;      // [max_seq_aligned, 4096]
  __nv_bfloat16* ws_merger_mid = nullptr;   // [max_tokens_aligned, 4096]
  __nv_bfloat16* ws_output_bf16 = nullptr;  // [max_tokens_aligned, 2304]
  float* ws_output_fp32 = nullptr;          // [max_tokens, 2304]
  float2* ws_cos_sin = nullptr;             // [max_seq_aligned, 32]

  // FP8 dynamic activation quantization scratch
  __nv_fp8_e4m3* ws_fp8_act = nullptr;  // [max_seq_aligned, 4096]
  float* ws_fp8_amax = nullptr;         // [1]
  float* ws_fp8_scale = nullptr;        // [1]

  size_t workspace_vram_bytes = 0;

  // Cached cuBLASLt plans
  std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> gemm_plans;

  // Cached CUDA graphs keyed by (height, width)
  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graph_cache;

  ~Impl() {
    clear_graphs();
    clear_gemm_plans();
    free_workspace();
    for (void* p : weight_allocs) {
      if (p) cudaFree(p);
    }
    if (lt_workspace) cudaFree(lt_workspace);
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (op_desc_bf16) cublasLtMatmulDescDestroy(op_desc_bf16);
    if (op_desc_bf16_bias) cublasLtMatmulDescDestroy(op_desc_bf16_bias);
    if (op_desc_fp8) cublasLtMatmulDescDestroy(op_desc_fp8);
    if (op_desc_fp8_bias) cublasLtMatmulDescDestroy(op_desc_fp8_bias);
    if (lt_handle) cublasLtDestroy(lt_handle);
    if (own_stream) cudaStreamDestroy(own_stream);
  }

  void clear_graphs() {
    for (auto& kv : graph_cache) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    graph_cache.clear();
  }

  void clear_gemm_plans() {
    for (auto& kv : gemm_plans) {
      if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
      if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
      if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
    }
    gemm_plans.clear();
  }

  void free_workspace() {
    auto dfree = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    dfree(ws_rgb_u8);
    dfree(ws_pixel_values);
    dfree(ws_patches);
    dfree(ws_patch_emb);
    dfree(ws_hidden);
    dfree(ws_norm);
    dfree(ws_qkv);
    dfree(ws_attn_out);
    dfree(ws_proj_tmp);
    dfree(ws_mlp_mid);
    dfree(ws_merger_mid);
    dfree(ws_output_bf16);
    dfree(ws_output_fp32);
    dfree(ws_cos_sin);
    dfree(ws_fp8_act);
    dfree(ws_fp8_amax);
    dfree(ws_fp8_scale);
    ws_rgb_cap = 0;
    ws_pv_cap = 0;
    ws_max_seq = 0;
    ws_max_tokens = 0;
    workspace_vram_bytes = 0;
  }

  void* alloc_weight(size_t bytes) {
    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    weight_allocs.push_back(ptr);
    weights_vram_bytes += bytes;
    return ptr;
  }

  __nv_bfloat16* upload_bf16_tensor(const SafetensorsReader& st,
                                    const std::string& key,
                                    size_t expected_elems) {
    const auto& ti = st.info(key);
    if (ti.dtype != "BF16") {
      throw std::runtime_error("expected BF16 tensor for " + key + ", got " +
                               ti.dtype);
    }
    const size_t expected_bytes = expected_elems * 2;
    if (ti.byte_size != expected_bytes) {
      std::ostringstream oss;
      oss << "size mismatch for " << key << ": got " << ti.byte_size
          << " bytes, expected " << expected_bytes;
      throw std::runtime_error(oss.str());
    }
    auto* dev = static_cast<__nv_bfloat16*>(alloc_weight(expected_bytes));
    CUDA_CHECK(
        cudaMemcpy(dev, st.data_ptr(ti), expected_bytes, cudaMemcpyHostToDevice));
    return dev;
  }

  LinearWeight load_linear_weight(const SafetensorsReader& st,
                                  const std::string& key, int N, int K,
                                  bool allow_fp8, float* tmp_amax_dev) {
    LinearWeight lw;
    lw.N = N;
    lw.K = K;
    const size_t elems = static_cast<size_t>(N) * K;
    const auto& ti = st.info(key);
    if (ti.dtype != "BF16" || ti.byte_size != elems * 2) {
      throw std::runtime_error("unexpected dtype/size for " + key);
    }

    if (use_fp8 && allow_fp8) {
      __nv_bfloat16* tmp_bf16 = nullptr;
      CUDA_CHECK(cudaMalloc(&tmp_bf16, elems * 2));
      CUDA_CHECK(
          cudaMemcpy(tmp_bf16, st.data_ptr(ti), elems * 2, cudaMemcpyHostToDevice));
      lw.fp8 = static_cast<__nv_fp8_e4m3*>(alloc_weight(elems));
      lw.fp8_scale = static_cast<float*>(alloc_weight(sizeof(float)));
      launch_bf16_to_fp8_e4m3_dynamic(tmp_bf16, lw.fp8, tmp_amax_dev,
                                      lw.fp8_scale, static_cast<int>(elems),
                                      own_stream);
      CUDA_CHECK(cudaStreamSynchronize(own_stream));
      CUDA_CHECK(cudaFree(tmp_bf16));
    } else {
      lw.bf16 = upload_bf16_tensor(st, key, elems);
    }
    return lw;
  }

  LinearWeight load_fused_qkv_weight(const SafetensorsReader& st,
                                     const std::string& prefix, int D,
                                     float* tmp_amax_dev) {
    LinearWeight lw;
    lw.N = 3 * D;
    lw.K = D;
    const size_t part_elems = static_cast<size_t>(D) * D;
    const size_t part_bytes = part_elems * 2;
    const size_t total_elems = part_elems * 3;
    const size_t total_bytes = part_bytes * 3;

    const auto& tq = st.info(prefix + "q_proj.weight");
    const auto& tk = st.info(prefix + "k_proj.weight");
    const auto& tv = st.info(prefix + "v_proj.weight");
    if (tq.byte_size != part_bytes || tk.byte_size != part_bytes ||
        tv.byte_size != part_bytes) {
      throw std::runtime_error("QKV weight size mismatch at " + prefix);
    }

    if (use_fp8) {
      __nv_bfloat16* tmp_bf16 = nullptr;
      CUDA_CHECK(cudaMalloc(&tmp_bf16, total_bytes));
      CUDA_CHECK(cudaMemcpy(tmp_bf16, st.data_ptr(tq), part_bytes,
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(tmp_bf16 + part_elems, st.data_ptr(tk), part_bytes,
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(tmp_bf16 + 2 * part_elems, st.data_ptr(tv),
                            part_bytes, cudaMemcpyHostToDevice));
      lw.fp8 = static_cast<__nv_fp8_e4m3*>(alloc_weight(total_elems));
      lw.fp8_scale = static_cast<float*>(alloc_weight(sizeof(float)));
      launch_bf16_to_fp8_e4m3_dynamic(tmp_bf16, lw.fp8, tmp_amax_dev,
                                      lw.fp8_scale,
                                      static_cast<int>(total_elems), own_stream);
      CUDA_CHECK(cudaStreamSynchronize(own_stream));
      CUDA_CHECK(cudaFree(tmp_bf16));
    } else {
      lw.bf16 = static_cast<__nv_bfloat16*>(alloc_weight(total_bytes));
      CUDA_CHECK(cudaMemcpy(lw.bf16, st.data_ptr(tq), part_bytes,
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(lw.bf16 + part_elems, st.data_ptr(tk), part_bytes,
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(lw.bf16 + 2 * part_elems, st.data_ptr(tv),
                            part_bytes, cudaMemcpyHostToDevice));
    }
    return lw;
  }

  __nv_bfloat16* load_fused_qkv_bias(const SafetensorsReader& st,
                                     const std::string& prefix, int D) {
    const size_t part_bytes = static_cast<size_t>(D) * 2;
    auto* dev = static_cast<__nv_bfloat16*>(alloc_weight(part_bytes * 3));
    CUDA_CHECK(cudaMemcpy(dev, st.data_ptr(st.info(prefix + "q_proj.bias")),
                          part_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev + D, st.data_ptr(st.info(prefix + "k_proj.bias")),
                          part_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev + 2 * D,
                          st.data_ptr(st.info(prefix + "v_proj.bias")),
                          part_bytes, cudaMemcpyHostToDevice));
    return dev;
  }

  void init_cublaslt() {
    CUBLAS_CHECK(cublasLtCreate(&lt_handle));
    CUDA_CHECK(cudaMalloc(&lt_workspace, lt_workspace_bytes));
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &lt_workspace_bytes, sizeof(lt_workspace_bytes)));

    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtEpilogue_t ep_bias = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bias_type = CUDA_R_16BF;

    auto make_desc = [&](cublasLtMatmulDesc_t* desc, bool is_fp8,
                         bool has_bias) {
      CUBLAS_CHECK(
          cublasLtMatmulDescCreate(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          *desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          *desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
      if (is_fp8) {
        int8_t fast_accum = 0;  // Full FP32 accumulation for high cosine parity
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            *desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
            sizeof(fast_accum)));
      }
      if (has_bias) {
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            *desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep_bias, sizeof(ep_bias)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            *desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
            sizeof(bias_type)));
      }
    };

    make_desc(&op_desc_bf16, false, false);
    make_desc(&op_desc_bf16_bias, false, true);
    make_desc(&op_desc_fp8, true, false);
    make_desc(&op_desc_fp8_bias, true, true);
  }

  cublasLtMatmulDesc_t get_op_desc(bool is_fp8, bool has_bias) const {
    if (is_fp8) return has_bias ? op_desc_fp8_bias : op_desc_fp8;
    return has_bias ? op_desc_bf16_bias : op_desc_bf16;
  }

  const GemmPlan& get_or_create_plan(int M, int N, int K, bool is_fp8,
                                     bool has_bias) {
    // Always pad M to multiple of 16 for Hopper SM90 TMA / WGMMA alignment!
    const int M_eff = align16(M);
    GemmKey key{M_eff, N, K, is_fp8, has_bias};
    auto it = gemm_plans.find(key);
    if (it != gemm_plans.end()) return it->second;

    GemmPlan plan;
    const cudaDataType_t ab_type = is_fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    const cudaDataType_t c_type = CUDA_R_16BF;

    // Col-major A is W [K, N] (OP_T -> [N, K])
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, ab_type, K, N, K));
    // Col-major B is X [K, M_eff] (OP_N -> [K, M_eff])
    CUBLAS_CHECK(
        cublasLtMatrixLayoutCreate(&plan.b_desc, ab_type, K, M_eff, K));
    // Col-major C/D is Y [N, M_eff]
    CUBLAS_CHECK(
        cublasLtMatrixLayoutCreate(&plan.c_desc, c_type, N, M_eff, N));

    constexpr int kMaxAlgos = 16;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxAlgos]{};
    int returned = 0;
    cublasLtMatmulDesc_t desc = get_op_desc(is_fp8, has_bias);
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt_handle, desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        preference, kMaxAlgos, heuristics, &returned));
    if (returned == 0) {
      std::ostringstream oss;
      oss << "cuBLASLt found no algorithm for M=" << M_eff << " N=" << N
          << " K=" << K << " fp8=" << is_fp8 << " bias=" << has_bias;
      throw std::runtime_error(oss.str());
    }

    int best_idx = 0;
    // One-shot micro-benchmark across top heuristics (always called before
    // CUDA graph capture, once per unique shape) so Hopper SM90 picks the
    // fastest WGMMA / Stream-K / Split-K tile instead of sub-optimal algo[0].
    if (returned > 1 && ws_mlp_mid != nullptr && !layers.empty()) {
      const void* a_ptr = nullptr;
      const void* b_ptr = nullptr;
      void* c_ptr = ws_mlp_mid;
      const size_t qkv_elems = static_cast<size_t>(ws_max_seq) * 3072;
      const size_t mlp_elems = static_cast<size_t>(ws_max_seq) * 4096;
      const size_t b_elems = static_cast<size_t>(M_eff) * K;
      const size_t c_elems = static_cast<size_t>(M_eff) * N;
      if (is_fp8) {
        a_ptr = proj_in_w.fp8;
        b_ptr = ws_fp8_act;
        c_ptr = ws_mlp_mid;
        if (proj_in_w.fp8_scale && ws_fp8_scale) {
          CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
              desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &proj_in_w.fp8_scale,
              sizeof(proj_in_w.fp8_scale)));
          CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
              desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ws_fp8_scale,
              sizeof(ws_fp8_scale)));
        }
      } else {
        a_ptr = (proj_in_w.bf16 != nullptr) ? proj_in_w.bf16
                                            : patch_embedding_w.bf16;
        if (b_elems <= qkv_elems && c_elems <= mlp_elems) {
          b_ptr = ws_qkv;
          c_ptr = ws_mlp_mid;
        } else if (b_elems <= mlp_elems && c_elems <= qkv_elems) {
          b_ptr = ws_mlp_mid;
          c_ptr = ws_qkv;
        }
      }
      if (has_bias) {
        const __nv_bfloat16* dummy_bias = layers[0].fc1_b;  // [4096] >= N
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy_bias,
            sizeof(dummy_bias)));
      }
      const size_t a_cap =
          (a_ptr == patch_embedding_w.bf16) ? (1024u * 1200u) : (4096u * 4096u);
      if (a_ptr != nullptr && b_ptr != nullptr && c_ptr != nullptr &&
          static_cast<size_t>(N) * K <= a_cap &&
          (!is_fp8 || (b_elems <= mlp_elems && c_elems <= mlp_elems))) {
        const float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        float best_ms = 1e30f;
        for (int i = 0; i < returned; ++i) {
          if (heuristics[i].state != CUBLAS_STATUS_SUCCESS) continue;
          bool ok = true;
          for (int w = 0; w < 3; ++w) {
            if (cublasLtMatmul(lt_handle, desc, &alpha, a_ptr, plan.a_desc,
                               b_ptr, plan.b_desc, &beta, c_ptr, plan.c_desc,
                               c_ptr, plan.c_desc, &heuristics[i].algo,
                               lt_workspace, lt_workspace_bytes,
                               own_stream) != CUBLAS_STATUS_SUCCESS) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
          CUDA_CHECK(cudaEventRecord(ev0, own_stream));
          for (int r = 0; r < 10; ++r) {
            cublasLtMatmul(lt_handle, desc, &alpha, a_ptr, plan.a_desc, b_ptr,
                           plan.b_desc, &beta, c_ptr, plan.c_desc, c_ptr,
                           plan.c_desc, &heuristics[i].algo, lt_workspace,
                           lt_workspace_bytes, own_stream);
          }
          CUDA_CHECK(cudaEventRecord(ev1, own_stream));
          CUDA_CHECK(cudaEventSynchronize(ev1));
          float ms = 1e30f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
          if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
          }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
      }
    }

    plan.algo = heuristics[best_idx].algo;
    plan.valid = true;
    auto [ins_it, _] = gemm_plans.emplace(key, plan);
    return ins_it->second;
  }

  void ensure_plans_for_grid(const ImageGridTHW& grid) {
    const int num_tokens = grid.num_merged_tokens();
    const int num_patches = grid.num_native_patches(cfg.spatial_merge_size);
    const int seq_len = grid.vit_seq_len(cfg.spatial_merge_size);
    const int D = cfg.hidden_size;                 // 1024
    const int I = cfg.intermediate_size;           // 4096
    const int P = cfg.patch_dim();                 // 1200
    const int M_dim = cfg.merged_dim();            // 4096
    const int H_proj = cfg.projection_hidden_dim;  // 4096
    const int T_dim = cfg.text_hidden_size;        // 2304

    // patch_embedding is always BF16, no bias
    get_or_create_plan(num_patches, D, P, false, false);
    // ViT layers (all have bias fused in cuBLASLt epilogue)
    get_or_create_plan(seq_len, 3 * D, D, use_fp8, true);
    get_or_create_plan(seq_len, D, D, use_fp8, true);
    get_or_create_plan(seq_len, I, D, use_fp8, true);
    get_or_create_plan(seq_len, D, I, use_fp8, true);
    // Merger / Projector (projector_bias=false)
    get_or_create_plan(num_tokens, H_proj, M_dim, use_fp8, false);
    get_or_create_plan(num_tokens, T_dim, H_proj, use_fp8, false);
  }

  void run_linear(const __nv_bfloat16* x, const LinearWeight& w,
                  const __nv_bfloat16* bias, __nv_bfloat16* y, int M,
                  cudaStream_t stream) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const bool has_bias = (bias != nullptr);
    const int M_pad = align16(M);
    if (w.fp8 != nullptr) {
      launch_bf16_to_fp8_e4m3_dynamic(x, ws_fp8_act, ws_fp8_amax, ws_fp8_scale,
                                      M * w.K, stream);
      const GemmPlan& plan =
          get_or_create_plan(M_pad, w.N, w.K, /*is_fp8=*/true, has_bias);
      cublasLtMatmulDesc_t desc = get_op_desc(true, has_bias);
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.fp8_scale,
          sizeof(w.fp8_scale)));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
          desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ws_fp8_scale,
          sizeof(ws_fp8_scale)));
      if (has_bias) {
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
      }
      CUBLAS_CHECK(cublasLtMatmul(
          lt_handle, desc, &alpha, w.fp8, plan.a_desc, ws_fp8_act, plan.b_desc,
          &beta, y, plan.c_desc, y, plan.c_desc, &plan.algo, lt_workspace,
          lt_workspace_bytes, stream));
    } else {
      const GemmPlan& plan =
          get_or_create_plan(M_pad, w.N, w.K, /*is_fp8=*/false, has_bias);
      cublasLtMatmulDesc_t desc = get_op_desc(false, has_bias);
      if (has_bias) {
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
      }
      CUBLAS_CHECK(cublasLtMatmul(
          lt_handle, desc, &alpha, w.bf16, plan.a_desc, x, plan.b_desc, &beta,
          y, plan.c_desc, y, plan.c_desc, &plan.algo, lt_workspace,
          lt_workspace_bytes, stream));
    }
  }

  void ensure_workspace(int height, int width, const ImageGridTHW& grid,
                        bool need_pv) {
    const size_t rgb_bytes =
        (height > 0 && width > 0) ? static_cast<size_t>(height) * width * 3 : 0;
    const int num_tokens = grid.num_merged_tokens();
    const int num_patches = grid.num_native_patches(cfg.spatial_merge_size);
    const int seq_len = grid.vit_seq_len(cfg.spatial_merge_size);
    const int seq_aligned = align16(seq_len);
    const int tok_aligned = align16(num_tokens);
    const size_t pv_elems =
        need_pv ? static_cast<size_t>(num_tokens) * 4800 : 0;

    bool reallocated = false;

    if (rgb_bytes > ws_rgb_cap) {
      if (ws_rgb_u8) cudaFree(ws_rgb_u8);
      ws_rgb_cap = std::max(rgb_bytes, ws_rgb_cap * 2);
      CUDA_CHECK(cudaMalloc(&ws_rgb_u8, ws_rgb_cap));
      reallocated = true;
    }
    if (pv_elems > ws_pv_cap) {
      if (ws_pixel_values) cudaFree(ws_pixel_values);
      ws_pv_cap = std::max(pv_elems, ws_pv_cap * 2);
      CUDA_CHECK(cudaMalloc(&ws_pixel_values, ws_pv_cap * sizeof(float)));
      reallocated = true;
    }

    if (seq_aligned > ws_max_seq || tok_aligned > ws_max_tokens) {
      auto realloc_buf = [](auto*& ptr, size_t count) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(*ptr)));
      };

      ws_max_seq = std::max(seq_aligned, ws_max_seq);
      ws_max_tokens = std::max(tok_aligned, ws_max_tokens);
      const int max_patches = ws_max_tokens * 4;

      realloc_buf(ws_patches, static_cast<size_t>(max_patches) * cfg.patch_dim());
      realloc_buf(ws_patch_emb,
                  static_cast<size_t>(max_patches) * cfg.hidden_size);
      realloc_buf(ws_hidden, static_cast<size_t>(ws_max_seq) * cfg.hidden_size);
      realloc_buf(ws_norm, static_cast<size_t>(ws_max_seq) * cfg.hidden_size);
      realloc_buf(ws_qkv,
                  static_cast<size_t>(ws_max_seq) * cfg.hidden_size * 3);
      realloc_buf(ws_attn_out,
                  static_cast<size_t>(ws_max_seq) * cfg.hidden_size);
      realloc_buf(ws_proj_tmp,
                  static_cast<size_t>(ws_max_seq) * cfg.hidden_size);
      realloc_buf(ws_mlp_mid,
                  static_cast<size_t>(ws_max_seq) * cfg.intermediate_size);
      realloc_buf(ws_merger_mid, static_cast<size_t>(ws_max_tokens) *
                                     cfg.projection_hidden_dim);
      realloc_buf(ws_output_bf16,
                  static_cast<size_t>(ws_max_tokens) * cfg.text_hidden_size);
      realloc_buf(ws_output_fp32,
                  static_cast<size_t>(ws_max_tokens) * cfg.text_hidden_size);
      realloc_buf(ws_cos_sin, static_cast<size_t>(ws_max_seq) * 32);

      if (use_fp8) {
        const size_t fp8_elems =
            std::max(static_cast<size_t>(ws_max_seq) * cfg.intermediate_size,
                     static_cast<size_t>(ws_max_tokens) *
                         cfg.projection_hidden_dim);
        realloc_buf(ws_fp8_act, fp8_elems);
        if (!ws_fp8_amax) CUDA_CHECK(cudaMalloc(&ws_fp8_amax, sizeof(float)));
        if (!ws_fp8_scale) CUDA_CHECK(cudaMalloc(&ws_fp8_scale, sizeof(float)));
      }
      reallocated = true;
    }

    if (reallocated) {
      clear_graphs();
      const int max_patches = ws_max_tokens * 4;
      size_t total = ws_rgb_cap + ws_pv_cap * sizeof(float) + lt_workspace_bytes;
      total += static_cast<size_t>(max_patches) * (cfg.patch_dim() + cfg.hidden_size) * 2;
      total += static_cast<size_t>(ws_max_seq) *
               (cfg.hidden_size * 7 + cfg.intermediate_size) * 2;
      total += static_cast<size_t>(ws_max_tokens) *
               (cfg.projection_hidden_dim + cfg.text_hidden_size) * 2;
      total += static_cast<size_t>(ws_max_tokens) * cfg.text_hidden_size * 4;
      total += static_cast<size_t>(ws_max_seq) * 32 * sizeof(float2);
      if (use_fp8) {
        total += std::max(static_cast<size_t>(ws_max_seq) * cfg.intermediate_size,
                          static_cast<size_t>(ws_max_tokens) *
                              cfg.projection_hidden_dim);
        total += 2 * sizeof(float);
      }
      workspace_vram_bytes = total;
    }
  }

  void run_vit_and_merger(const ImageGridTHW& grid, cudaStream_t stream) {
    const int num_tokens = grid.num_merged_tokens();
    const int num_patches = grid.num_native_patches(cfg.spatial_merge_size);
    const int seq_len = grid.vit_seq_len(cfg.spatial_merge_size);

    // 1. Patch embedding GEMM: [num_patches, 1200] @ [1024, 1200]^T -> [num_patches, 1024]
    run_linear(ws_patches, patch_embedding_w, nullptr, ws_patch_emb,
               num_patches, stream);

    // 2. Fused bilinear posemb + CLS + pre_layernorm -> ws_hidden + layer[0].ln_1 -> ws_norm
    launch_posemb_cls_pre_ln_and_ln1(
        ws_patch_emb, position_embedding, class_embedding, cls_pos_embedding,
        ln_pre_w, ln_pre_b, layers[0].ln1_w, layers[0].ln1_b, grid.h, grid.w,
        cfg.layer_norm_eps, ws_hidden, ws_norm, stream);

    // 3. Precompute Axial 2D RoPE [seq_len, 32]
    launch_precompute_axial_rope(grid.h, grid.w, cfg.rope_theta, ws_cos_sin,
                                 stream);

    // 4. 23 ViT Encoder Layers
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const LayerWeights& lw = layers[l];

      // 4a. Fused QKV GEMM + bias epilogue: [S, 1024] -> [S, 3072]
      run_linear(ws_norm, lw.qkv_w, lw.qkv_b, ws_qkv, seq_len, stream);

      // 4b. In-place pairwise Axial 2D RoPE on Q and K (V untouched)
      launch_qk_rope_inplace(ws_qkv, ws_cos_sin, seq_len, stream);

      // 4c. Hopper SM90 Tensor Core FlashAttention-2 (D=64, H=16, bidirectional)
      launch_vision_flash_attn_bf16(ws_qkv, ws_attn_out, seq_len,
                                    cfg.num_attention_heads, stream);

      // 4d. Out projection GEMM + bias epilogue: [S, 1024] -> [S, 1024]
      run_linear(ws_attn_out, lw.out_w, lw.out_b, ws_proj_tmp, seq_len, stream);

      // 4e. Fused ls_1 * out + residual -> ws_hidden + ln_2 -> ws_norm
      launch_fused_ls_residual_ln(ws_proj_tmp, lw.ls1_gamma, ws_hidden,
                                  lw.ln2_w, lw.ln2_b, cfg.layer_norm_eps,
                                  ws_norm, seq_len, stream);

      // 4f. MLP fc1 GEMM + bias epilogue: [S, 1024] -> [S, 4096]
      run_linear(ws_norm, lw.fc1_w, lw.fc1_b, ws_mlp_mid, seq_len, stream);

      // 4g. Exact GELU (erf) in-place
      launch_gelu_inplace(ws_mlp_mid, seq_len, cfg.intermediate_size, stream);

      // 4h. MLP fc2 GEMM + bias epilogue: [S, 4096] -> [S, 1024]
      run_linear(ws_mlp_mid, lw.fc2_w, lw.fc2_b, ws_proj_tmp, seq_len, stream);

      // 4i. Fused ls_2 * mlp + residual -> ws_hidden + next layer ln_1 -> ws_norm
      const bool has_next = (l + 1 < cfg.num_hidden_layers);
      launch_fused_ls_residual_ln(
          ws_proj_tmp, lw.ls2_gamma, ws_hidden,
          has_next ? layers[l + 1].ln1_w : nullptr,
          has_next ? layers[l + 1].ln1_b : nullptr, cfg.layer_norm_eps,
          has_next ? ws_norm : nullptr, seq_len, stream);
    }

    // 5. Spatial 2x2 Merger / Projector (zero-copy! patches start right after CLS at ws_hidden + 1024)
    const __nv_bfloat16* merged_patches = ws_hidden + cfg.hidden_size;
    run_linear(merged_patches, proj_in_w, nullptr, ws_merger_mid, num_tokens,
               stream);
    launch_gelu_inplace(ws_merger_mid, num_tokens, cfg.projection_hidden_dim,
                        stream);
    run_linear(ws_merger_mid, proj_out_w, nullptr, ws_output_bf16, num_tokens,
               stream);
  }

  void run_rgb_pipeline(int height, int width, const ImageGridTHW& grid,
                        cudaStream_t stream) {
    launch_rgb_to_patches_bf16(
        ws_rgb_u8, height, width, grid.h, grid.w, cfg.rescale_factor,
        cfg.image_mean[0], cfg.image_mean[1], cfg.image_mean[2],
        cfg.image_std[0], cfg.image_std[1], cfg.image_std[2],
        cfg.pad_value_raw, ws_patches, stream);
    run_vit_and_merger(grid, stream);
  }

  void load_all(const std::string& model_dir, bool fp8_flag) {
    use_fp8 = fp8_flag || env_flag_enabled("UMM_INKLING2_VISION_FP8");
    use_graph = !env_flag_enabled("UMM_INKLING2_VISION_NO_GRAPH");

    cfg = load_vision_config_from_json(model_dir + "/config.json");
    if (cfg.hidden_size != 1024 || cfg.num_attention_heads != 16 ||
        cfg.head_dim != 64 || cfg.patch_size != 20 ||
        cfg.spatial_merge_size != 2 || cfg.posemb_grid_size != 32) {
      throw std::runtime_error(
          "Inkling2VisionEncoder expects Inkling-2-Mini vision geometry "
          "(D=1024, H=16, head_dim=64, patch=20, merge=2, posemb=32)");
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&own_stream, cudaStreamNonBlocking));
    init_cublaslt();

    SafetensorsReader st(model_dir + "/model-00001-of-00001.safetensors");

    float* tmp_amax = nullptr;
    if (use_fp8) {
      CUDA_CHECK(cudaMalloc(&tmp_amax, sizeof(float)));
    }

    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;

    class_embedding = upload_bf16_tensor(
        st, "model.visual.backbone.embeddings.class_embedding", D);
    cls_pos_embedding = upload_bf16_tensor(
        st, "model.visual.backbone.embeddings.cls_position_embedding", D);
    position_embedding = upload_bf16_tensor(
        st, "model.visual.backbone.embeddings.position_embedding",
        static_cast<size_t>(cfg.posemb_grid_size * cfg.posemb_grid_size) * D);
    patch_embedding_w = load_linear_weight(
        st, "model.visual.backbone.embeddings.patch_embedding.weight", D,
        cfg.patch_dim(), /*allow_fp8=*/false, tmp_amax);

    ln_pre_w = upload_bf16_tensor(st, "model.visual.backbone.ln_pre.weight", D);
    ln_pre_b = upload_bf16_tensor(st, "model.visual.backbone.ln_pre.bias", D);

    layers.resize(cfg.num_hidden_layers);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const std::string p =
          "model.visual.backbone.layers." + std::to_string(l) + ".";
      LayerWeights& lw = layers[l];
      lw.ln1_w = upload_bf16_tensor(st, p + "ln_1.weight", D);
      lw.ln1_b = upload_bf16_tensor(st, p + "ln_1.bias", D);
      lw.ln2_w = upload_bf16_tensor(st, p + "ln_2.weight", D);
      lw.ln2_b = upload_bf16_tensor(st, p + "ln_2.bias", D);
      lw.ls1_gamma = upload_bf16_tensor(st, p + "ls_1.gamma", D);
      lw.ls2_gamma = upload_bf16_tensor(st, p + "ls_2.gamma", D);

      lw.qkv_w = load_fused_qkv_weight(st, p + "self_attn.", D, tmp_amax);
      lw.qkv_b = load_fused_qkv_bias(st, p + "self_attn.", D);

      lw.out_w = load_linear_weight(st, p + "self_attn.out_proj.weight", D, D,
                                    true, tmp_amax);
      lw.out_b = upload_bf16_tensor(st, p + "self_attn.out_proj.bias", D);

      lw.fc1_w =
          load_linear_weight(st, p + "mlp.c_fc.weight", I, D, true, tmp_amax);
      lw.fc1_b = upload_bf16_tensor(st, p + "mlp.c_fc.bias", I);

      lw.fc2_w =
          load_linear_weight(st, p + "mlp.c_proj.weight", D, I, true, tmp_amax);
      lw.fc2_b = upload_bf16_tensor(st, p + "mlp.c_proj.bias", D);
    }

    proj_in_w = load_linear_weight(st, "model.visual.proj_in.weight",
                                   cfg.projection_hidden_dim, cfg.merged_dim(),
                                   true, tmp_amax);
    proj_out_w = load_linear_weight(st, "model.visual.proj_out.weight",
                                    cfg.text_hidden_size,
                                    cfg.projection_hidden_dim, true, tmp_amax);

    if (tmp_amax) CUDA_CHECK(cudaFree(tmp_amax));
  }
};

Inkling2VisionEncoder::Inkling2VisionEncoder(const std::string& model_dir,
                                             bool use_fp8)
    : impl_(std::make_unique<Impl>()) {
  impl_->load_all(model_dir, use_fp8);
}

Inkling2VisionEncoder::~Inkling2VisionEncoder() = default;

const VisionConfig& Inkling2VisionEncoder::config() const { return impl_->cfg; }
bool Inkling2VisionEncoder::fp8_enabled() const { return impl_->use_fp8; }
bool Inkling2VisionEncoder::cuda_graph_enabled() const {
  return impl_->use_graph;
}
size_t Inkling2VisionEncoder::weights_vram_bytes() const {
  return impl_->weights_vram_bytes;
}
size_t Inkling2VisionEncoder::workspace_vram_bytes() const {
  return impl_->workspace_vram_bytes;
}

VisionEncodeResult Inkling2VisionEncoder::encode_rgb_to_device_bf16(
    const uint8_t* rgb_hwc_host, int height, int width, void* cuda_stream) {
  if (rgb_hwc_host == nullptr || height <= 0 || width <= 0) {
    throw std::invalid_argument("invalid RGB input for vision encoder");
  }
  cudaStream_t stream = cuda_stream
                            ? reinterpret_cast<cudaStream_t>(cuda_stream)
                            : impl_->own_stream;

  const ImageGridTHW grid = compute_image_grid_thw(height, width, impl_->cfg);
  impl_->ensure_workspace(height, width, grid, /*need_pv=*/false);
  impl_->ensure_plans_for_grid(grid);

  const size_t rgb_bytes = static_cast<size_t>(height) * width * 3;
  CUDA_CHECK(cudaMemcpyAsync(impl_->ws_rgb_u8, rgb_hwc_host, rgb_bytes,
                             cudaMemcpyHostToDevice, stream));

  if (impl_->use_graph) {
    GraphKey gkey{height, width};
    auto it = impl_->graph_cache.find(gkey);
    if (it == impl_->graph_cache.end()) {
      cudaGraph_t graph = nullptr;
      CUDA_CHECK(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      impl_->run_rgb_pipeline(height, width, grid, stream);
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
      cudaGraphExec_t exec = nullptr;
      CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphDestroy(graph));
      it = impl_->graph_cache.emplace(gkey, exec).first;
    }
    CUDA_CHECK(cudaGraphLaunch(it->second, stream));
  } else {
    impl_->run_rgb_pipeline(height, width, grid, stream);
  }

  VisionEncodeResult res;
  res.grid_thw = grid;
  res.num_tokens = grid.num_merged_tokens();
  res.hidden_size = impl_->cfg.text_hidden_size;
  res.embeddings_bf16_dev = impl_->ws_output_bf16;
  return res;
}

void Inkling2VisionEncoder::encode_rgb_into_device_bf16(
    const uint8_t* rgb_hwc_host, int height, int width, void* dst_bf16_dev,
    size_t dst_capacity_elems, ImageGridTHW* out_grid, void* cuda_stream) {
  cudaStream_t stream = cuda_stream
                            ? reinterpret_cast<cudaStream_t>(cuda_stream)
                            : impl_->own_stream;
  VisionEncodeResult res =
      encode_rgb_to_device_bf16(rgb_hwc_host, height, width, stream);
  const size_t elems = static_cast<size_t>(res.num_tokens) * res.hidden_size;
  if (elems > dst_capacity_elems) {
    throw std::invalid_argument("dst_bf16_dev capacity too small");
  }
  CUDA_CHECK(cudaMemcpyAsync(dst_bf16_dev, res.embeddings_bf16_dev,
                             elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  if (out_grid) *out_grid = res.grid_thw;
}

std::vector<float> Inkling2VisionEncoder::encode_rgb_to_host_fp32(
    const uint8_t* rgb_hwc_host, int height, int width,
    ImageGridTHW* out_grid) {
  cudaStream_t stream = impl_->own_stream;
  VisionEncodeResult res =
      encode_rgb_to_device_bf16(rgb_hwc_host, height, width, stream);
  const size_t elems = static_cast<size_t>(res.num_tokens) * res.hidden_size;
  launch_bf16_to_fp32(impl_->ws_output_bf16, impl_->ws_output_fp32,
                      static_cast<int>(elems), stream);
  std::vector<float> out(elems);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->ws_output_fp32,
                             elems * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (out_grid) *out_grid = res.grid_thw;
  return out;
}

std::vector<float> Inkling2VisionEncoder::encode_pixel_values_to_host_fp32(
    const float* pixel_values_host, int grid_h, int grid_w) {
  if (pixel_values_host == nullptr || grid_h <= 0 || grid_w <= 0) {
    throw std::invalid_argument("invalid pixel_values input");
  }
  cudaStream_t stream = impl_->own_stream;
  ImageGridTHW grid{1, grid_h, grid_w};
  impl_->ensure_workspace(0, 0, grid, /*need_pv=*/true);
  impl_->ensure_plans_for_grid(grid);

  const int num_tokens = grid.num_merged_tokens();
  const size_t pv_bytes = static_cast<size_t>(num_tokens) * 4800 * sizeof(float);
  CUDA_CHECK(cudaMemcpyAsync(impl_->ws_pixel_values, pixel_values_host,
                             pv_bytes, cudaMemcpyHostToDevice, stream));
  launch_pixel_values_to_patches_bf16(impl_->ws_pixel_values, num_tokens,
                                      impl_->ws_patches, stream);
  impl_->run_vit_and_merger(grid, stream);

  const size_t elems =
      static_cast<size_t>(num_tokens) * impl_->cfg.text_hidden_size;
  launch_bf16_to_fp32(impl_->ws_output_bf16, impl_->ws_output_fp32,
                      static_cast<int>(elems), stream);
  std::vector<float> out(elems);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->ws_output_fp32,
                             elems * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace umminfer::inkling2_vision
