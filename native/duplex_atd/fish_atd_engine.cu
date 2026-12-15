// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA FishAtdEngine: 24 Gated DeltaNet + 8 GQA hybrid backbone,
// persistent recurrent/conv state and full-attention KV cache, plus the
// streaming 320 ms chunk orchestration and decode chain.
#include "fish_atd_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "fish_atd_audio.hpp"
#include "fish_atd_cuda.hpp"

namespace fish_atd {

namespace {

// One block per turn id; dot product of the last hidden row with a tied
// embedding row, BF16-rounded to mirror the BF16 lm_head output.
__global__ void turn_logits_kernel(const Bf16* __restrict__ hidden,
                                  const Bf16* __restrict__ embed,
                                  const int* __restrict__ ids,
                                  Bf16* __restrict__ out, int dim) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int id = ids[row];
  const Bf16* w = embed + static_cast<size_t>(id) * dim;
  float acc = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x)
    acc += __bfloat162float(hidden[d]) * __bfloat162float(w[d]);
  __shared__ float warp[32];
  int lane = tid & 31, wid = tid >> 5;
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) warp[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    acc = lane < (blockDim.x / 32) ? warp[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = __float2bfloat16_rn(acc);
  }
}

// Round to 5 decimals with round-to-nearest-even (Python round semantics).
float round5_even(double x) {
  return static_cast<float>(std::nearbyint(x * 1e5) / 1e5);
}

}  // namespace

struct TextLayerWeights {
  const Bf16* input_norm = nullptr;
  const Bf16* post_norm = nullptr;
  // GDN
  const Bf16* qkv = nullptr;
  const Bf16* z = nullptr;
  const Bf16* b = nullptr;
  const Bf16* a = nullptr;
  const Bf16* conv = nullptr;
  const float* A_log = nullptr;
  const float* dt_bias = nullptr;
  const Bf16* gdn_norm = nullptr;
  const Bf16* out_proj = nullptr;
  // Full attention
  const Bf16* q_proj = nullptr;
  const Bf16* k_proj = nullptr;
  const Bf16* v_proj = nullptr;
  const Bf16* o_proj = nullptr;
  const Bf16* q_norm = nullptr;
  const Bf16* k_norm = nullptr;
  // MLP
  const Bf16* gate = nullptr;
  const Bf16* up = nullptr;
  const Bf16* down = nullptr;
};

struct FishAtdEngine::Impl {
  FishAtdConfig cfg;
  std::unique_ptr<WeightBank> wb;
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  std::unique_ptr<FishAudioEncoder> audio;
  AudioWeights aw;
  std::vector<TextLayerWeights> lw;
  const Bf16* embed_w = nullptr;
  const Bf16* final_norm = nullptr;

  MelFrontend mel;
  Aggregator agg;
  StateMachine sm;
  ResetPolicy policy;

  // Streaming session state.
  int preroll_chunks = 4;
  int next_token_id = 0;
  int engine_chunk = 0;
  int ctx_chunk = 0;
  int ctx_start_chunk = 0;
  int session_chunk = 0;
  int n_no_onset = 0;
  int preroll_fed = 0;
  bool preroll_head_done = false;
  bool preroll_tail_done = false;
  bool auto_reset = true;
  int kv_history = 0;  // cached text tokens in the current context

  // Device workspaces (m = 8).
  static constexpr int M = 8;
  Bf16 *hidden = nullptr, *norm = nullptr;
  Bf16 *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr;
  Bf16 *q = nullptr, *k = nullptr, *v = nullptr, *core = nullptr, *gated = nullptr;
  float *qn = nullptr, *kn = nullptr, *beta = nullptr, *decay = nullptr;
  Bf16 *qg = nullptr, *qfull = nullptr, *gate = nullptr, *kfull = nullptr,
       *vfull = nullptr, *o = nullptr;
  Bf16 *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_act = nullptr;
  Bf16 *emb = nullptr, *mel_dev = nullptr, *audio_out = nullptr, *logits8 = nullptr;
  int* ids = nullptr;
  Bf16* cos = nullptr;
  Bf16* sin = nullptr;

  // Persistent recurrent state.
  float* rec_state = nullptr;       // [24][32][128][128]
  Bf16* conv_state = nullptr;        // [24][8192][3]
  Bf16* kv = nullptr;               // [8 layers][2 K/V][max_seq][4][256]

  int max_seq = 16000;
  double last_step_ms = 0.0;

  Impl() : mel(MelCalibration{}) {}
  ~Impl() {
    if (stream) cudaStreamDestroy(stream);
    if (handle) cublasDestroy(handle);
    auto freeb = [](void* p) { if (p) cudaFree(p); };
    freeb(hidden); freeb(norm); freeb(qkv); freeb(z); freeb(b); freeb(a);
    freeb(q); freeb(k); freeb(v); freeb(core); freeb(gated);
    cudaFree(qn); cudaFree(kn); cudaFree(beta); cudaFree(decay);
    freeb(qg); freeb(qfull); freeb(gate); freeb(kfull); freeb(vfull); freeb(o);
    freeb(mlp_gate); freeb(mlp_up); freeb(mlp_act); freeb(emb);
    freeb(mel_dev); freeb(audio_out); freeb(logits8); freeb(ids);
    freeb(cos); freeb(sin);
    freeb(rec_state); freeb(conv_state); freeb(kv);
  }

  std::string name_for_id(int id) const {
    for (size_t i = 0; i < cfg.turn_ids.size(); ++i)
      if (cfg.turn_ids[i] == id) return cfg.turn_names[i];
    if (id == cfg.playing_id) return "<|asst_playing|>";
    if (id == cfg.idle_id) return "<|asst_idle|>";
    if (id == cfg.turn_slot_id) return "<|turn_slot|>";
    return "<id:" + std::to_string(id) + ">";
  }
  int id_for_name(const std::string& n) const {
    for (size_t i = 0; i < cfg.turn_names.size(); ++i)
      if (cfg.turn_names[i] == n) return cfg.turn_ids[i];
    throw std::runtime_error("unknown token " + n);
  }

  void alloc_workspaces() {
    const int H = cfg.hidden;
    auto mb = [](Bf16*& p, size_t n) {
      FISH_CUDA_CHECK(cudaMalloc(&p, n * sizeof(Bf16)));
    };
    auto mf = [](float*& p, size_t n) { FISH_CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); };
    mb(hidden, M * H);
    mb(norm, M * H);
    mb(qkv, M * 8192);
    mb(z, M * 4096);
    mb(b, M * 32);
    mb(a, M * 32);
    mb(q, M * 2048);
    mb(k, M * 2048);
    mb(v, M * 4096);
    mb(core, M * 4096);
    mb(gated, M * 4096);
    mf(qn, M * 2048);
    mf(kn, M * 2048);
    mf(beta, M * 32);
    mf(decay, M * 32);
    mb(qg, M * 8192);
    mb(qfull, M * 4096);
    mb(gate, M * 4096);
    mb(kfull, M * 1024);
    mb(vfull, M * 1024);
    mb(o, M * H);
    mb(mlp_gate, M * cfg.inter);
    mb(mlp_up, M * cfg.inter);
    mb(mlp_act, M * cfg.inter);
    mb(emb, M * H);
    mb(mel_dev, 300 * 128);
    mb(audio_out, 4 * cfg.enc_out);
    mb(logits8, 8);
    FISH_CUDA_CHECK(cudaMalloc(&ids, M * sizeof(int)));
    mb(cos, M * cfg.rope_dim);
    mb(sin, M * cfg.rope_dim);

    // Persistent state.
    int n_gdn = cfg.n_layers - cfg.n_layers / cfg.full_attn_interval;  // 24
    FISH_CUDA_CHECK(cudaMalloc(&rec_state,
                               static_cast<size_t>(n_gdn) * 32 * 128 * 128 * sizeof(float)));
    FISH_CUDA_CHECK(cudaMalloc(&conv_state,
                               static_cast<size_t>(n_gdn) * 8192 * 3 * sizeof(Bf16)));
    int n_full = cfg.n_layers / cfg.full_attn_interval;  // 8
    size_t kv_bytes = static_cast<size_t>(n_full) * 2 * max_seq * 4 * 256 * sizeof(Bf16);
    FISH_CUDA_CHECK(cudaMalloc(&kv, kv_bytes));
  }

  void load_weights(const std::string& dir) {
    cfg = FishAtdConfig::load(dir);
    mel = MelFrontend(cfg.mel);
    wb = std::make_unique<WeightBank>(dir);
    FISH_CUDA_CHECK(cudaStreamCreate(&stream));
    FISH_CUBLAS_CHECK(cublasCreate(&handle));
    FISH_CUBLAS_CHECK(cublasSetStream(handle, stream));

    embed_w = wb->bf16("model.language_model.embed_tokens.weight");
    final_norm = wb->bf16("model.language_model.norm.weight");

    lw.resize(cfg.n_layers);
    int gdn_idx = 0;
    for (int i = 0; i < cfg.n_layers; ++i) {
      std::string p = "model.language_model.layers." + std::to_string(i) + ".";
      TextLayerWeights& w = lw[i];
      w.input_norm = wb->bf16(p + "input_layernorm.weight");
      w.post_norm = wb->bf16(p + "post_attention_layernorm.weight");
      w.gate = wb->bf16(p + "mlp.gate_proj.weight");
      w.up = wb->bf16(p + "mlp.up_proj.weight");
      w.down = wb->bf16(p + "mlp.down_proj.weight");
      if (i % cfg.full_attn_interval == cfg.full_attn_interval - 1) {
        w.q_proj = wb->bf16(p + "self_attn.q_proj.weight");
        w.k_proj = wb->bf16(p + "self_attn.k_proj.weight");
        w.v_proj = wb->bf16(p + "self_attn.v_proj.weight");
        w.o_proj = wb->bf16(p + "self_attn.o_proj.weight");
        w.q_norm = wb->bf16(p + "self_attn.q_norm.weight");
        w.k_norm = wb->bf16(p + "self_attn.k_norm.weight");
      } else {
        std::string a = p + "linear_attn.";
        w.qkv = wb->bf16(a + "in_proj_qkv.weight");
        w.z = wb->bf16(a + "in_proj_z.weight");
        w.b = wb->bf16(a + "in_proj_b.weight");
        w.a = wb->bf16(a + "in_proj_a.weight");
        w.conv = wb->bf16(a + "conv1d.weight");
        w.A_log = wb->f32_from_bf16(a + "A_log", stream);
        w.dt_bias = wb->f32_from_bf16(a + "dt_bias", stream);
        w.gdn_norm = wb->bf16(a + "norm.weight");
        w.out_proj = wb->bf16(a + "out_proj.weight");
        (void)gdn_idx++;
      }
    }

    // Audio encoder weights.
    aw.conv1_w = wb->bf16("audio_encoder.conv2d1.weight");
    aw.conv1_b = wb->bf16("audio_encoder.conv2d1.bias");
    aw.conv2_w = wb->bf16("audio_encoder.conv2d2.weight");
    aw.conv2_b = wb->bf16("audio_encoder.conv2d2.bias");
    aw.conv3_w = wb->bf16("audio_encoder.conv2d3.weight");
    aw.conv3_b = wb->bf16("audio_encoder.conv2d3.bias");
    aw.conv_out_w = wb->bf16("audio_encoder.conv_out.weight");
    for (int i = 0; i < 32; ++i) {
      std::string p = "audio_encoder.layers." + std::to_string(i) + ".";
      auto& L = aw.layers[i];
      L.ln1_w = wb->bf16(p + "self_attn_layer_norm.weight");
      L.ln1_b = wb->bf16(p + "self_attn_layer_norm.bias");
      L.q_w = wb->bf16(p + "self_attn.q_proj.weight");
      L.q_b = wb->bf16(p + "self_attn.q_proj.bias");
      L.k_w = wb->bf16(p + "self_attn.k_proj.weight");
      L.k_b = wb->bf16(p + "self_attn.k_proj.bias");
      L.v_w = wb->bf16(p + "self_attn.v_proj.weight");
      L.v_b = wb->bf16(p + "self_attn.v_proj.bias");
      L.o_w = wb->bf16(p + "self_attn.out_proj.weight");
      L.o_b = wb->bf16(p + "self_attn.out_proj.bias");
      L.ln2_w = wb->bf16(p + "final_layer_norm.weight");
      L.ln2_b = wb->bf16(p + "final_layer_norm.bias");
      L.fc1_w = wb->bf16(p + "fc1.weight");
      L.fc1_b = wb->bf16(p + "fc1.bias");
      L.fc2_w = wb->bf16(p + "fc2.weight");
      L.fc2_b = wb->bf16(p + "fc2.bias");
    }
    aw.ln_post_w = wb->bf16("audio_encoder.ln_post.weight");
    aw.ln_post_b = wb->bf16("audio_encoder.ln_post.bias");
    aw.proj1_w = wb->bf16("audio_encoder.proj1.weight");
    aw.proj1_b = wb->bf16("audio_encoder.proj1.bias");
    aw.proj2_w = wb->bf16("audio_encoder.proj2.weight");
    aw.proj2_b = wb->bf16("audio_encoder.proj2.bias");

    alloc_workspaces();
    audio = std::make_unique<FishAudioEncoder>(handle, cfg);
    audio->set_weights(aw);

    AggregatorParams ap;
    ap.theta = cfg.decode.theta;
    ap.theta_ev = cfg.decode.theta_ev;
    ap.tol = cfg.decode.tol;
    agg = Aggregator(ap);
    sm = StateMachine(cfg.decode.k_confirm, cfg.decode.max_silent_chunks,
                      cfg.decode.confirm_extra_chunks);
    policy = ResetPolicy(cfg.decode.hard_reset_chunks, cfg.decode.soft_reset_chunks,
                         cfg.decode.reset_quiet_chunks, kBgSilent);
    reset(cfg.preroll_chunks_default);
  }

  void zero_recurrent_state() {
    int n_gdn = cfg.n_layers - cfg.n_layers / cfg.full_attn_interval;
    FISH_CUDA_CHECK(cudaMemsetAsync(rec_state, 0,
                                    static_cast<size_t>(n_gdn) * 32 * 128 * 128 * sizeof(float),
                                    stream));
    FISH_CUDA_CHECK(cudaMemsetAsync(conv_state, 0,
                                    static_cast<size_t>(n_gdn) * 8192 * 3 * sizeof(Bf16),
                                    stream));
  }

  void reset(int preroll) {
    preroll_chunks = preroll < 0 ? cfg.preroll_chunks_default : preroll;
    mel.reset_clock();
    zero_recurrent_state();
    kv_history = 0;
    engine_chunk = ctx_chunk = ctx_start_chunk = session_chunk = 0;
    n_no_onset = 0;
    preroll_fed = 0;
    preroll_head_done = false;
    preroll_tail_done = (preroll_chunks == 0);
    next_token_id = id_for_name(kBgSilent);
    agg.reset();
    sm.reset();
    std::string bg = kBgSilent;
    policy.reset(&bg);
  }

  void reset_context(const std::string& prefix) {
    zero_recurrent_state();
    kv_history = 0;
    next_token_id = id_for_name(prefix);
    ctx_start_chunk = engine_chunk;
    ctx_chunk = 0;
    policy.reset(&prefix);
    if (!sm.turn) {
      agg.reset();
      sm.reset();
    }
  }

  void set_reset_limits(int soft, int hard, int quiet) {
    policy.soft_limit = soft;
    policy.hard_limit = hard;
    policy.quiet_chunks = quiet;
  }

  void warmup(int n) {
    int saved = preroll_chunks;
    reset(0);
    int fed = 0;
    for (int k = 0; k < n; ++k) {
      int need = chunk_available_at_samples(k);
      std::vector<float> zeros(need - fed, 0.0f);
      std::array<float, 8> lo, pr;
      forward_engine_chunk(zeros.data(), static_cast<int>(zeros.size()), false, lo, pr);
      fed = need;
    }
    reset(saved);
  }

  void build_rope_table(int history_tokens) {
    // cos/sin [8][64], only first 32 frequencies consumed by the kernel.
    std::vector<Bf16> hc(M * cfg.rope_dim), hs(M * cfg.rope_dim);
    const double base = cfg.rope_theta;
    for (int t = 0; t < M; ++t) {
      int pos = history_tokens + t;
      for (int i = 0; i < cfg.rope_dim / 2; ++i) {
        double inv = 1.0 / std::pow(base, (2.0 * i) / static_cast<double>(cfg.rope_dim));
        double ang = pos * inv;
        float c = static_cast<float>(std::cos(ang));
        float s = static_cast<float>(std::sin(ang));
        hc[t * cfg.rope_dim + i] = Bf16(c);
        hs[t * cfg.rope_dim + i] = Bf16(s);
        hc[t * cfg.rope_dim + i + cfg.rope_dim / 2] = Bf16(c);
        hs[t * cfg.rope_dim + i + cfg.rope_dim / 2] = Bf16(s);
      }
    }
    FISH_CUDA_CHECK(cudaMemcpyAsync(cos, hc.data(), hc.size() * sizeof(Bf16),
                                    cudaMemcpyHostToDevice, stream));
    FISH_CUDA_CHECK(cudaMemcpyAsync(sin, hs.data(), hs.size() * sizeof(Bf16),
                                    cudaMemcpyHostToDevice, stream));
  }

  // Run the 8-token backbone for one engine chunk. Returns 8 turn logits.
  void forward_model(int playing_state_id) {
    const int H = cfg.hidden;
    int h_ids[M] = {
        next_token_id,
        cfg.audio_start_id,
        cfg.audio_pad_id, cfg.audio_pad_id, cfg.audio_pad_id, cfg.audio_pad_id,
        cfg.audio_end_id,
        playing_state_id,
    };
    FISH_CUDA_CHECK(cudaMemcpyAsync(ids, h_ids, sizeof(h_ids),
                                    cudaMemcpyHostToDevice, stream));
    umminfer::qwen38::index_embeddings(embed_w, ids, emb, M, H, stream);
    umminfer::qwen38::replace_rows(emb, audio_out, 2, cfg.audio_slots, H, stream);
    FISH_CUDA_CHECK(cudaMemcpyAsync(hidden, emb, M * H * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice, stream));

    build_rope_table(kv_history);

    int gdn_slot = 0;
    for (int li = 0; li < cfg.n_layers; ++li) {
      const TextLayerWeights& w = lw[li];
      bool full = (li % cfg.full_attn_interval == cfg.full_attn_interval - 1);
      if (!full) {
        umminfer::qwen38::rms_norm_zero_centered(hidden, w.input_norm, norm, M, H,
                                               cfg.rms_eps, stream);
        gemm_bf16(handle, stream, norm, w.qkv, qkv, M, H, 8192);
        gemm_bf16(handle, stream, norm, w.z, z, M, H, 4096);
        gemm_bf16(handle, stream, norm, w.b, b, M, H, 32);
        gemm_bf16(handle, stream, norm, w.a, a, M, H, 32);

        Bf16* cstate = conv_state + static_cast<size_t>(gdn_slot) * 8192 * 3;
        umminfer::qwen38::conv1d_causal_silu_split(
            qkv, w.conv, cstate, q, k, v, M, 2048, 2048, 4096, stream);
        umminfer::qwen38::l2norm_qk_beta_decay(
            q, k, qn, kn, beta, decay, b, a, w.A_log, w.dt_bias, M, 16, 32, 128, stream);
        float* rstate = rec_state +
                        static_cast<size_t>(gdn_slot) * 32 * 128 * 128;
        umminfer::qwen38::gated_delta_rule(rstate, qn, kn, v, beta, decay, core, M,
                                           16, 32, 128, stream);
        umminfer::qwen38::gated_rms_norm(core, z, w.gdn_norm, gated, M * 32, 128,
                                         cfg.rms_eps, stream);
        gemm_bf16(handle, stream, gated, w.out_proj, o, M, 4096, H);
        ++gdn_slot;
      } else {
        umminfer::qwen38::rms_norm_zero_centered(hidden, w.input_norm, norm, M, H,
                                               cfg.rms_eps, stream);
        gemm_bf16(handle, stream, norm, w.q_proj, qg, M, H, 8192);
        gemm_bf16(handle, stream, norm, w.k_proj, kfull, M, H, 1024);
        gemm_bf16(handle, stream, norm, w.v_proj, vfull, M, H, 1024);

        int attn_slot = li / cfg.full_attn_interval;  // 0..7
        size_t layer_kv = static_cast<size_t>(attn_slot) * 2 * max_seq * 4 * 256;
        Bf16* kbase = kv + layer_kv;
        Bf16* vbase = kbase + static_cast<size_t>(max_seq) * 4 * 256;
        umminfer::qwen38::prep_qkv_rope_kvcache(
            qg, kfull, vfull, w.q_norm, w.k_norm, cos, sin, qfull, gate, kbase,
            vbase, M, kv_history, 16, 4, 256, cfg.rope_dim, cfg.rms_eps, stream);
        umminfer::qwen38::gqa_attention(qfull, kbase, vbase, gate, o, M,
                                       kv_history + M, 16, 4, 256, kv_history, stream);
        gemm_bf16(handle, stream, o, w.o_proj, o, M, 4096, H);
      }

      // Residual + post norm (fused), then SwiGLU MLP.
      umminfer::qwen38::add_residual_rms_norm_zero_centered(
          hidden, o, w.post_norm, norm, M, H, cfg.rms_eps, stream);
      gemm_bf16(handle, stream, norm, w.gate, mlp_gate, M, H, cfg.inter);
      gemm_bf16(handle, stream, norm, w.up, mlp_up, M, H, cfg.inter);
      umminfer::qwen38::silu_mul(mlp_act, mlp_gate, mlp_up, M * cfg.inter, stream);
      gemm_bf16(handle, stream, mlp_act, w.down, o, M, cfg.inter, H);
      umminfer::qwen38::add_residual(hidden, o, M * H, stream);
    }

    umminfer::qwen38::rms_norm_zero_centered(hidden, final_norm, norm, M, H,
                                           cfg.rms_eps, stream);
    // Last token row is norm + M*H offset - H.
    const Bf16* last = norm + (M - 1) * H;
    FISH_CUDA_CHECK(cudaMemcpyAsync(ids, cfg.turn_ids.data(), 8 * sizeof(int),
                                    cudaMemcpyHostToDevice, stream));
    turn_logits_kernel<<<8, 256, 0, stream>>>(last, embed_w, ids, logits8, H);
  }

  // One engine chunk: append PCM, build window, run encoder + backbone.
  void forward_engine_chunk(const float* pcm, int n, bool playing,
                            std::array<float, 8>& logits,
                            std::array<float, 8>& probs) {
    if (n > 0) mel.append(pcm, n);
    std::vector<float> window;
    int start_frame = ctx_start_chunk * kChunkFrames;
    if (!mel.history_window(engine_chunk, cfg.chunk_frames, start_frame, window))
      throw std::runtime_error("mel window not final at engine chunk " +
                               std::to_string(engine_chunk));
    // The encoder consumes BF16; convert the normalized fp32 window on host.
    std::vector<Bf16> wbf(window.size());
    for (size_t i = 0; i < window.size(); ++i) wbf[i] = Bf16(window[i]);
    FISH_CUDA_CHECK(cudaMemcpyAsync(mel_dev, wbf.data(),
                                   wbf.size() * sizeof(Bf16),
                                   cudaMemcpyHostToDevice, stream));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    audio->encode(mel_dev, audio_out, stream);
    forward_model(playing ? cfg.playing_id : cfg.idle_id);
    cudaEventRecord(e1, stream);
    FISH_CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    last_step_ms = ms;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    // logits8 holds the BF16-rounded turn logits; widen on host.
    Bf16 hb[8];
    FISH_CUDA_CHECK(cudaMemcpy(hb, logits8, 8 * sizeof(Bf16), cudaMemcpyDeviceToHost));
    std::array<float, 8> lf{};
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < 8; ++i) {
      lf[i] = static_cast<float>(hb[i]);
      mx = std::max(mx, lf[i]);
    }
    double sum = 0.0;
    std::array<float, 8> pr{};
    for (int i = 0; i < 8; ++i) {
      double e = std::exp(static_cast<double>(lf[i]) - mx);
      pr[i] = static_cast<float>(e);
      sum += e;
    }
    for (int i = 0; i < 8; ++i) {
      pr[i] = round5_even(pr[i] / sum);
      logits[i] = lf[i];
      probs[i] = pr[i];
    }
    next_token_id = cfg.turn_slot_id;
    ++engine_chunk;
    ++ctx_chunk;
    kv_history += M;
  }

  void run_preroll_head() {
    if (preroll_head_done || preroll_chunks == 0) return;
    int fed = 0;
    for (int j = 0; j < preroll_chunks - 1; ++j) {
      int need = chunk_available_at_samples(j);
      std::vector<float> zeros(need - fed, 0.0f);
      std::array<float, 8> lo, pr;
      forward_engine_chunk(zeros.data(), static_cast<int>(zeros.size()), false, lo, pr);
      fed = need;
    }
    preroll_fed = fed;
    preroll_head_done = true;
  }

  void run_preroll_tail(const float* head240) {
    if (preroll_tail_done) return;
    if (!preroll_head_done) run_preroll_head();
    int n_zeros = preroll_chunks * kChunkSamples - preroll_fed;
    std::vector<float> samples(n_zeros + kOverhang, 0.0f);
    std::memcpy(samples.data() + n_zeros, head240, kOverhang * sizeof(float));
    std::array<float, 8> lo, pr;
    forward_engine_chunk(samples.data(), static_cast<int>(samples.size()), false, lo, pr);
    policy.ctx_chunks = ctx_chunk;
    preroll_tail_done = true;
  }

  ChunkOutput step(const float* pcm, int n, bool playing) {
    bool needs_preroll = preroll_chunks > 0 && !preroll_tail_done;
    int expected = needs_preroll
                       ? kChunkSamples + kOverhang
                       : chunk_available_at_samples(engine_chunk) -
                             static_cast<int>(mel.samples_seen());
    if (n != expected)
      throw std::runtime_error("step expected " + std::to_string(expected) +
                               " samples, got " + std::to_string(n));

    if (needs_preroll) {
      run_preroll_tail(pcm);  // uses first 240
      pcm += kOverhang;
      n -= kOverhang;
    }

    int ec_before = engine_chunk;
    int ctx_before = ctx_chunk;
    std::array<float, 8> logits{}, probs{};
    forward_engine_chunk(pcm, n, playing, logits, probs);

    std::vector<float> pv(probs.begin(), probs.end());
    int raw_idx = 0;
    for (int i = 1; i < 8; ++i)
      if (logits[i] > logits[raw_idx]) raw_idx = i;
    std::string raw = cfg.turn_names[raw_idx];

    auto [agg_t, agg_rule] = agg.step(raw, pv);
    auto [dec_t, sm_rule] = sm.step(agg_t);

    n_no_onset = (is_voice(dec_t) || dec_t == kEvTurnEnd) ? 0 : n_no_onset + 1;
    ResetDue due;
    std::string reset_reason;
    if (policy.check_after_chunk(raw, !sm.turn, n_no_onset, due)) {
      reset_reason = due.reason;
      if (auto_reset) reset_context(due.prefix);
    }

    ChunkOutput out;
    out.chunk = session_chunk;
    out.engine_chunk = ec_before;
    out.ctx_chunk = ctx_before;
    out.t_end_s = std::round((session_chunk + 1) * 0.32 * 100.0) / 100.0;
    out.state = playing ? "<|asst_playing|>" : "<|asst_idle|>";
    out.raw_token = raw;
    out.aggregated_token = agg_t;
    out.decoded_token = dec_t;
    out.aggregator_rule = agg_rule;
    out.state_machine_rule = sm_rule;
    out.reset_reason = reset_reason;
    out.logits = logits;
    out.probs = probs;
    out.step_ms = last_step_ms;
    ++session_chunk;
    return out;
  }
};

// ---- public FishAtdEngine -------------------------------------------------
FishAtdEngine::FishAtdEngine() : impl_(std::make_unique<Impl>()) {}
FishAtdEngine::~FishAtdEngine() = default;

void FishAtdEngine::load(const std::string& model_dir, int preroll_chunks) {
  impl_->load_weights(model_dir);
  if (preroll_chunks >= 0) impl_->reset(preroll_chunks);
}
void FishAtdEngine::reset(int preroll_chunks) {
  impl_->reset(preroll_chunks < 0 ? impl_->cfg.preroll_chunks_default : preroll_chunks);
}
ChunkOutput FishAtdEngine::step(const float* pcm, int n, bool playing) {
  return impl_->step(pcm, n, playing);
}
void FishAtdEngine::set_reset_limits(int soft, int hard, int quiet) {
  impl_->set_reset_limits(soft, hard, quiet);
}
void FishAtdEngine::warmup(int chunks) { impl_->warmup(chunks); }
const FishAtdConfig& FishAtdEngine::config() const { return impl_->cfg; }
int FishAtdEngine::session_chunk() const { return impl_->session_chunk; }

}  // namespace fish_atd
