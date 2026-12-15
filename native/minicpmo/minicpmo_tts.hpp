// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 streaming speech: TTS LM (tts.*, 20L Llama-768) and the
// CosyVoice2/Step-Audio token2wav (Flow-DiT + HiFT). Pure C++20/CUDA runtime.
//
// This header is host-parseable (the CPU unit test includes it without CUDA).
// CUDA device code lives behind __CUDACC__; the engine classes use a pimpl so
// their public API never exposes CUDA types.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace umminfer::minicpmo {

// ---- Model constants (from tts_config in config.json) ---------------------
inline constexpr int kTtsHidden = 768;
inline constexpr int kTtsLayers = 20;
inline constexpr int kTtsHeads = 12;
inline constexpr int kTtsKvHeads = 12;  // MHA: no GQA
inline constexpr int kTtsHeadDim = kTtsHidden / kTtsHeads;  // 64
inline constexpr int kTtsInter = 3072;
inline constexpr int kTextVocab = 152064;
inline constexpr int kCodeVocab = 6562;  // 6561 S3 codes + one code EOS
inline constexpr int kTtsMaxPos = 4096;
inline constexpr float kTtsRmsEps = 1e-6f;
inline constexpr float kTtsRopeTheta = 10000.0f;

// Special token ids (tts_config).
inline constexpr int kAudioBosTextId = 151687;
inline constexpr int kTextEosTextId = 151692;

// Streaming audio geometry (model config s3_stream_chunk_size=25).
inline constexpr int kS3TokensPerSecond = 25;
inline constexpr int kFlowUpRate = 2;        // one S3 token -> 2 mel frames (50 Hz)
inline constexpr int kMelFramesPerChunk = 50;
inline constexpr int kPreLookahead = 3;
inline constexpr int kSilenceToken = 4218;   // [4218]*3 turn prefix

// Flow / HiFT constants.
inline constexpr int kFlowMelBins = 80;
inline constexpr int kFlowHidden = 512;
inline constexpr int kFlowDiTLayers = 16;
inline constexpr int kFlowHeads = 8;
inline constexpr int kFlowHeadDim = 64;
inline constexpr int kFlowInter = 2048;  // conformer/FFN + DiT MLP expansion
inline constexpr int kFlowSteps = 10;
inline constexpr float kFlowCfgRate = 0.7f;
inline constexpr int kHiftSampleRate = 24000;
inline constexpr int kHiftHop = 480;         // 50 mel frames/s -> 24 kHz
inline constexpr int kHiftMelCache = 8;      // 160 ms
inline constexpr int kHiftSourceCache = kHiftMelCache * kHiftHop;  // 3840
inline constexpr int kHiftOverlap = kHiftSourceCache;

struct TtsShape {
  int hidden = kTtsHidden;
  int layers = kTtsLayers;
  int heads = kTtsHeads;
  int kv_heads = kTtsKvHeads;
  int head_dim = kTtsHeadDim;
  int inter = kTtsInter;
  int text_vocab = kTextVocab;
  int code_vocab = kCodeVocab;
};

// Fold a PyTorch weight-norm parametrization into a plain matrix.
//
//   w[o, i] = g[o] * v[o, i] / sqrt(sum_i v[o,i]^2 + eps)
//
// `g` has `outer` per-output-channel magnitudes and `v` is row-major
// [outer, inner]. This is the exact transform applied by
// nn.utils.parametrizations.weight_norm for Linear/Conv (normalise over every
// axis except 0).
inline void fold_weight_norm_f32(const float* g, const float* v, int outer,
                                int inner, float* out, float eps = 1e-12f) {
  for (int o = 0; o < outer; ++o) {
    double sum = 0.0;
    const float* vo = v + static_cast<size_t>(o) * inner;
    for (int i = 0; i < inner; ++i) sum += static_cast<double>(vo[i]) * vo[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum) + eps);
    const float go = g[o];
    float* oo = out + static_cast<size_t>(o) * inner;
    for (int i = 0; i < inner; ++i) oo[i] = go * vo[i] * inv;
  }
}

// CPU reference RMSNorm: y = w * x * rsqrt(mean(x^2) + eps).
inline void rms_norm_f32(const float* x, const float* w, int n, float eps,
                        float* y) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) acc += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(acc / n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// Build the exact text prompt id sequence fed to the TTS LM for a turn.
// Every live 4.5 assembly orders markers as text, then text_eos (151692), then
// audio_bos (151687); the final audio_bos position predicts audio code 0.
inline std::vector<int> build_tts_prompt(
    const std::vector<int>& text_ids, int audio_bos = kAudioBosTextId,
    int text_eos = kTextEosTextId) {
  std::vector<int> p;
  p.reserve(text_ids.size() + 2);
  p.insert(p.end(), text_ids.begin(), text_ids.end());
  p.push_back(text_eos);
  p.push_back(audio_bos);
  return p;
}

// Plan the flow windows for a stream of S3 code tokens. Mirrors the MiniCPM
// caller: a [4218]*3 carry prefix, every regular window is 28 tokens
// (3 carry + 25 new) and the carry is the last 3 tokens of the window; a
// short tail is emitted once with last_chunk=true.
struct FlowWindow {
  std::vector<int> tokens;
  bool last = false;
  int kind = 0;  // 0 = regular 28-token, 1 = flush tail
};

inline std::vector<FlowWindow> plan_flow_windows(
    const std::vector<int>& code_tokens, int chunk = kS3TokensPerSecond,
    int lookahead = kPreLookahead, int prefix_token = kSilenceToken) {
  std::vector<FlowWindow> out;
  std::vector<int> buf(lookahead, prefix_token);
  // Split the token stream into `chunk` groups; the final group is the tail.
  for (size_t start = 0; start < code_tokens.size(); start += chunk) {
    size_t end = std::min(code_tokens.size(), start + chunk);
    bool last_group = (end == code_tokens.size());
    buf.insert(buf.end(), code_tokens.begin() + start,
               code_tokens.begin() + end);
    if (static_cast<int>(buf.size()) >= chunk + lookahead) {
      FlowWindow w;
      w.tokens.assign(buf.begin(), buf.begin() + chunk + lookahead);
      w.last = last_group;
      w.kind = 0;
      out.push_back(std::move(w));
      buf.erase(buf.begin(), buf.begin() + chunk);  // keep last `lookahead`
    }
  }
  if (!buf.empty()) {
    FlowWindow w;
    w.tokens = buf;
    w.last = true;
    w.kind = 1;
    out.push_back(std::move(w));
  }
  return out;
}

// ---------------------------------------------------------------------------
// MinicpmoTtsLm: streaming text-token -> greedy S3 audio-code LM.
//
// Both MiniCPM-o's own tokenizer and an external LLM (Inkling-2-Mini etc.) can
// feed text ids through push_text_tokens(). The model is a plain 20L Llama
// with a separate text embedding and a weight-norm-folded code head.
// ---------------------------------------------------------------------------
class MinicpmoTtsLm {
 public:
  MinicpmoTtsLm();
  ~MinicpmoTtsLm();
  MinicpmoTtsLm(const MinicpmoTtsLm&) = delete;
  MinicpmoTtsLm& operator=(const MinicpmoTtsLm&) = delete;

  // Load tts.* weights from `model_dir` (the MiniCPM-o root containing
  // model.safetensors.index.json). Converts BF16 weights to FP32 and folds
  // head_code weight norm at load time.
  bool load(const std::string& model_dir, int gpu_device = 0,
            std::string* error = nullptr);

  bool loaded() const;

  // Start a new utterance: drop KV state and buffered text.
  void reset_turn();

  // Append text token ids (MiniCPM tokenizer or external LLM vocabulary that
  // shares the 152064 Qwen text space). The first push of a turn establishes
  // the [audio_bos] prefix; text_eos is appended at prefill.
  void push_text_tokens(const std::vector<int>& ids);

  // Prefill all pushed text (once) and greedily decode up to max_tokens audio
  // codes. Subsequent calls continue the code stream with the retained KV.
  // Returns the newly emitted code ids (values in [0,6561]; 6561 is EOS).
  std::vector<int> generate_audio_tokens_chunk(int max_tokens);

  // Force the text prefill to run now and return the last logits for
  // parity/debug. Requires at least one pushed text token.
  std::vector<float> prefill_logits();

  // Append one audio-code token (emb_code) at the current position and return
  // the next-code logits. Advances the KV position by one.
  std::vector<float> decode_code_logits(int code);

  int position() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::minicpmo
