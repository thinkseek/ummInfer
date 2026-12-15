// SPDX-License-Identifier: Apache-2.0
// W130-2 duplex composition implementation (CUDA). See minicpmo_duplex.hpp.
#include "minicpmo_duplex.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "minicpmo_audio.hpp"
#include "minicpmo_llm.hpp"
#include "minicpmo_token2wav.hpp"
#include "minicpmo_tts.hpp"
#include "minicpmo_vision.hpp"

namespace umminfer::minicpmo {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Deterministic xorshift64* RNG for the TTS LM sampling path. Greedy argmax
// loops on the silence code 4218 and never reaches EOS 6561; the official
// MiniCPM-o caller uses low-temperature top-k/top-p sampling with repetition
// penalty, which terminates naturally. A fixed seed keeps every utterance
// reproducible and makes the streamed/terminal waveform bit-identical.
struct CodeSampler {
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  float temperature = 0.3f;
  float top_p = 0.7f;
  int top_k = 20;
  float repetition_penalty = 1.15f;

  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545f4914f6cdd1dULL;
  }
  float uniform01() {
    return static_cast<float>((next_u64() >> 11) *
                             (1.0 / static_cast<double>(1ULL << 53)));
  }

  int sample(std::vector<float> logits, const std::vector<int>& history) {
    const int V = static_cast<int>(logits.size());
    for (int c : history) {
      if (c >= 0 && c < V) {
        float v = logits[c];
        logits[c] = v >= 0.0f ? v / repetition_penalty
                              : v * repetition_penalty;
      }
    }
    for (float& v : logits) v /= temperature;

    std::vector<int> order(V);
    for (int i = 0; i < V; ++i) order[i] = i;
    const int k = std::min(top_k, V);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                       [&](int a, int b) { return logits[a] > logits[b]; });
    float mx = logits[order[0]];
    std::vector<float> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
      probs[i] = std::exp(logits[order[i]] - mx);
      sum += probs[i];
    }
    // Nucleus: keep the smallest prefix whose cumulative mass >= top_p.
    std::vector<int> keep;
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
      keep.push_back(i);
      cum += probs[i] / sum;
      if (cum >= top_p && !keep.empty()) break;
    }
    double keep_sum = 0.0;
    for (int i : keep) keep_sum += probs[i];
    double r = uniform01() * keep_sum;
    double acc = 0.0;
    int chosen = keep.back();
    for (int i : keep) {
      acc += probs[i];
      if (r <= acc) { chosen = i; break; }
    }
    return order[chosen];
  }
};

// Deterministic standard-normal noise table for the Flow initial latent. The
// exported flow.safetensors has no persistent noise; the reference draws
// torch.randn per chunk, and the parity harness injected a golden table.
void fill_default_noise(MinicpmoToken2Wav& t2w) {
  constexpr int N = 80 * 30000;
  std::vector<float> noise(N);
  uint64_t s = 0x123456789abcdef0ULL;
  auto randn = [&]() {
    auto u64 = [&]() {
      uint64_t x = s;
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      s = x;
      return x * 0x2545f4914f6cdd1dULL;
    };
    double u1 = ((u64() >> 11) + 1.0) / (1ULL << 53);
    double u2 = ((u64() >> 11) + 1.0) / (1ULL << 53);
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(2.0 * kPi * u2));
  };
  for (float& v : noise) v = randn();
  t2w.set_noise_table(noise);
}

}  // namespace

// ---------------------------------------------------------------------------
// MinicpmoVoiceSynthesizer (Mode B)
// ---------------------------------------------------------------------------

struct MinicpmoVoiceSynthesizer::Impl {
  std::mutex mu;
  std::unique_ptr<MinicpmoTokenizer> tokenizer;
  std::unique_ptr<MinicpmoTtsLm> tts_lm;
  std::unique_ptr<MinicpmoToken2Wav> token2wav;
  VoicePrompt prompt;
  bool have_prompt = false;
  bool loaded = false;
  int gpu = 0;
  int max_codes = 1200;  // ~48 s; keeps the flow KV cache (TCAP=4096) in bounds
};

MinicpmoVoiceSynthesizer::MinicpmoVoiceSynthesizer()
    : impl_(std::make_unique<Impl>()) {}
MinicpmoVoiceSynthesizer::~MinicpmoVoiceSynthesizer() = default;

bool MinicpmoVoiceSynthesizer::loaded() const { return impl_->loaded; }
bool MinicpmoVoiceSynthesizer::has_prompt() const { return impl_->have_prompt; }

const MinicpmoTokenizer& MinicpmoVoiceSynthesizer::tokenizer() const {
  return *impl_->tokenizer;
}

void MinicpmoVoiceSynthesizer::set_max_codes(int max_codes) {
  if (max_codes < 1 || max_codes > 20000)
    throw std::invalid_argument("max_codes out of range");
  impl_->max_codes = max_codes;
}

bool MinicpmoVoiceSynthesizer::load_prompt_file(const std::string& path,
                                               std::string* error) {
  try {
    impl_->prompt = read_voice_prompt_fixture(path);
    impl_->have_prompt = true;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void MinicpmoVoiceSynthesizer::set_prompt(VoicePrompt prompt) {
  if (!prompt.valid()) throw std::invalid_argument("invalid VoicePrompt");
  impl_->prompt = std::move(prompt);
  impl_->have_prompt = true;
}

bool MinicpmoVoiceSynthesizer::load(const std::string& model_dir,
                                   int gpu_device, std::string* error) {
  auto fail = [&](const std::string& msg) -> bool {
    if (error) *error = msg;
    std::fprintf(stderr, "[minicpmo_voice] load failed: %s\n", msg.c_str());
    return false;
  };
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->gpu = gpu_device;
  if (cudaSetDevice(gpu_device) != cudaSuccess)
    return fail("cudaSetDevice(" + std::to_string(gpu_device) + ") failed");

  std::string tok_err;
  impl_->tokenizer = MinicpmoTokenizer::load(model_dir, &tok_err);
  if (!impl_->tokenizer) return fail(tok_err);

  impl_->tts_lm = std::make_unique<MinicpmoTtsLm>();
  std::string tts_err;
  if (!impl_->tts_lm->load(model_dir, gpu_device, &tts_err)) return fail(tts_err);

  impl_->token2wav = std::make_unique<MinicpmoToken2Wav>();
  std::string t2w_err;
  if (!impl_->token2wav->load(model_dir + "/assets/token2wav", gpu_device,
                               &t2w_err))
    return fail(t2w_err);
  fill_default_noise(*impl_->token2wav);

  // Built-in default prompt when the offline fixture was installed alongside
  // the weights. Missing fixture is not a load failure; synthesize() reports
  // the missing conditioning explicitly.
  std::string prompt_err;
  if (load_prompt_file(model_dir + "/assets/token2wav/default_prompt.bin",
                       &prompt_err)) {
    std::fprintf(stderr, "[minicpmo_voice] default prompt loaded\n");
  }
  impl_->loaded = true;
  return true;
}

void MinicpmoVoiceSynthesizer::reset_turn() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->tts_lm) impl_->tts_lm->reset_turn();
  if (impl_->token2wav) impl_->token2wav->reset_stream();
}

std::vector<float> MinicpmoVoiceSynthesizer::synthesize(
    const std::string& text, const VoiceChunkSink& sink,
    const VoiceAbortCheck& aborted, VoiceSynthStats* stats) {
  const std::string clean = validate_voice_text(text);
  auto t_tok = Clock::now();
  std::vector<int> ids = impl_->tokenizer->encode(clean);
  if (ids.empty()) throw std::invalid_argument("text tokenized to zero ids");
  if (stats) stats->tokenize_ms = ms_since(t_tok);
  return synthesize_ids(ids, sink, aborted, stats);
}

std::vector<float> MinicpmoVoiceSynthesizer::synthesize_ids(
    const std::vector<int>& text_ids, const VoiceChunkSink& sink,
    const VoiceAbortCheck& aborted, VoiceSynthStats* stats) {
  if (!impl_->loaded) throw std::runtime_error("voice synthesizer not loaded");
  if (!impl_->have_prompt)
    throw std::runtime_error(
        "no voice prompt conditioning; call load_prompt_file()/set_prompt() "
        "with a prepared CosyVoice2 prompt fixture");
  if (text_ids.empty()) throw std::invalid_argument("no text token ids");

  std::lock_guard<std::mutex> lock(impl_->mu);
  const auto t_start = Clock::now();
  VoiceSynthStats local;
  VoiceSynthStats& S = stats ? *stats : local;

  auto check_abort = [&]() {
    if (aborted && aborted())
      throw MinicpmoAborted("abort requested at synthesis boundary");
  };

  check_abort();
  impl_->tts_lm->reset_turn();
  impl_->tts_lm->push_text_tokens(text_ids);

  // Sampled S3 code stream (official low-temperature path). EOS 6561 ends the
  // turn and is not fed to the flow; codes are < 6561. A sustained silence run
  // (4218) is a backstop so a missed EOS cannot run away into the fixed-size
  // flow KV cache.
  auto t_lm = Clock::now();
  std::vector<int> codes;
  // Generous length budget proportional to the text: normal speech is well under
  // ~10 S3 codes per token. The absolute cap protects the fixed-size flow KV.
  const int budget = std::min(impl_->max_codes,
                              static_cast<int>(text_ids.size()) * 12 + 40);
  codes.reserve(static_cast<size_t>(budget));
  CodeSampler sampler;
  std::vector<float> logits = impl_->tts_lm->prefill_logits();
  int silence_run = 0;
  int repeat_run = 0;
  int last_code = -1;
  bool eos = false;
  while (static_cast<int>(codes.size()) < budget && !eos) {
    check_abort();
    const int code = sampler.sample(logits, codes);
    if (code == kCodeVocab - 1) {
      eos = true;
      break;
    }
    codes.push_back(code);
    silence_run = (code == kSilenceToken) ? silence_run + 1 : 0;
    repeat_run = (code == last_code) ? repeat_run + 1 : 0;
    last_code = code;
    // Endpoint guards for the model's known greedy/sampling collapse modes:
    // a long silence run or a stuck repetition.
    if (silence_run >= 20 || repeat_run >= 30) break;
    logits = impl_->tts_lm->decode_code_logits(code);
  }
  // Drop the dead silence tail, keeping a short natural ending so the vocoder
  // tail still flushes.
  int trailing_silence = 0;
  while (trailing_silence < static_cast<int>(codes.size()) &&
         codes[codes.size() - 1 - trailing_silence] == kSilenceToken)
    ++trailing_silence;
  if (trailing_silence > 6)
    codes.resize(codes.size() - (trailing_silence - 6));
  S.code_tokens = static_cast<int>(codes.size());
  S.tts_lm_ms = ms_since(t_lm);
  if (codes.empty()) throw std::runtime_error("TTS LM emitted no speech codes");

  const std::vector<FlowWindow> windows = plan_flow_windows(codes);
  S.flow_windows = static_cast<int>(windows.size());
  const std::vector<float> spk192(impl_->prompt.spk192.begin(),
                                  impl_->prompt.spk192.end());
  impl_->token2wav->setup(impl_->prompt.prompt_tokens,
                         impl_->prompt.prompt_mel, spk192);

  std::vector<float> pcm;
  pcm.reserve(static_cast<size_t>(codes.size()) * 480);
  auto t_flow = Clock::now();
  int chunk_index = 0;
  for (const FlowWindow& w : windows) {
    check_abort();
    Token2WavChunk ch = impl_->token2wav->process_window(w.tokens, w.last);
    if (S.first_audio_ms < 0) S.first_audio_ms = ms_since(t_start);
    if (sink) sink(ch.pcm, chunk_index);
    pcm.insert(pcm.end(), ch.pcm.begin(), ch.pcm.end());
    ++chunk_index;
  }
  S.flow_hift_ms = ms_since(t_flow);
  S.pcm_samples = static_cast<int>(pcm.size());
  S.text_tokens = static_cast<int>(text_ids.size());
  S.total_ms = ms_since(t_start);
  return pcm;
}

// ---------------------------------------------------------------------------
// MinicpmoDuplexEngine (Mode A)
// ---------------------------------------------------------------------------

struct MinicpmoDuplexEngine::Impl {
  std::mutex mu;
  std::atomic<bool> external_abort{false};
  std::unique_ptr<MinicpmoLlmEngine> llm;
  std::unique_ptr<MinicpmoAudioEncoder> audio;
  std::unique_ptr<MinicpmoVisionEncoder> vision;
  std::unique_ptr<MinicpmoVoiceSynthesizer> voice;
  DuplexStateMachine fsm;
  int gpu = 0;
  bool loaded = false;
  float* d_logits = nullptr;   // vocab_size FP32
  __nv_bfloat16* d_audio_emb = nullptr;  // max 256 pooled rows x 4096
  int audio_cap_rows = 256;
};

MinicpmoDuplexEngine::MinicpmoDuplexEngine()
    : impl_(std::make_unique<Impl>()) {}
MinicpmoDuplexEngine::~MinicpmoDuplexEngine() {
  if (impl_->d_logits) cudaFree(impl_->d_logits);
  if (impl_->d_audio_emb) cudaFree(impl_->d_audio_emb);
}

bool MinicpmoDuplexEngine::loaded() const { return impl_->loaded; }
MinicpmoVoiceSynthesizer& MinicpmoDuplexEngine::voice() {
  return *impl_->voice;
}
const DuplexStateMachine& MinicpmoDuplexEngine::state() const {
  return impl_->fsm;
}

bool MinicpmoDuplexEngine::load(const std::string& model_dir, int gpu_device,
                               std::string* error) {
  auto fail = [&](const std::string& msg) -> bool {
    if (error) *error = msg;
    std::fprintf(stderr, "[minicpmo_duplex] load failed: %s\n", msg.c_str());
    return false;
  };
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->gpu = gpu_device;
  if (cudaSetDevice(gpu_device) != cudaSuccess)
    return fail("cudaSetDevice failed");

  impl_->llm = std::make_unique<MinicpmoLlmEngine>();
  if (!impl_->llm->load(model_dir, gpu_device, false))
    return fail("llm: " + impl_->llm->last_error());

  impl_->audio = std::make_unique<MinicpmoAudioEncoder>();
  if (!impl_->audio->load(model_dir, gpu_device))
    return fail("audio encoder load failed");

  impl_->vision = std::make_unique<MinicpmoVisionEncoder>();
  if (!impl_->vision->load(model_dir, gpu_device))
    return fail("vision encoder load failed");

  impl_->voice = std::make_unique<MinicpmoVoiceSynthesizer>();
  std::string verr;
  if (!impl_->voice->load(model_dir, gpu_device, &verr))
    return fail("voice: " + verr);

  const int V = impl_->llm->vocab_size();
  cuda_check(cudaMalloc(&impl_->d_logits, static_cast<size_t>(V) * sizeof(float)),
             "cudaMalloc logits");
  cuda_check(cudaMalloc(&impl_->d_audio_emb,
                        static_cast<size_t>(impl_->audio_cap_rows) * 4096 *
                            sizeof(__nv_bfloat16)),
             "cudaMalloc audio emb");
  impl_->loaded = true;
  return true;
}

int MinicpmoDuplexEngine::feed_audio_chunk_1s(const int16_t* pcm16_16k,
                                              int n_samples) {
  if (!impl_->loaded) throw std::runtime_error("duplex engine not loaded");
  if (pcm16_16k == nullptr || n_samples != kSampleRate)
    throw std::invalid_argument(
        "feed_audio_chunk_1s requires exactly 16000 16 kHz PCM16 samples");
  std::lock_guard<std::mutex> lock(impl_->mu);
  std::vector<float> pcm(n_samples);
  for (int i = 0; i < n_samples; ++i)
    pcm[i] = static_cast<float>(pcm16_16k[i]) / 32768.0f;

  const int n_tok = impl_->audio->encode_chunk_streaming(
      pcm.data(), n_samples, impl_->d_audio_emb, nullptr);
  if (n_tok <= 0 || n_tok > impl_->audio_cap_rows)
    throw std::runtime_error("audio encoder returned bad token count " +
                             std::to_string(n_tok));
  // The final prefill of the chunk exposes logits for the turn's first token.
  impl_->llm->prefill_embeds(impl_->d_audio_emb, n_tok, impl_->d_logits);
  impl_->fsm.note_audio_chunk(n_tok);
  return n_tok;
}

DuplexTurnResult MinicpmoDuplexEngine::step_turn(
    const VoiceChunkSink& sink, const VoiceAbortCheck& aborted) {
  if (!impl_->loaded) throw std::runtime_error("duplex engine not loaded");
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->fsm.phase() != DuplexPhase::kListening)
    throw std::logic_error("step_turn called while speaking");

  auto abort_now = [&]() {
    return impl_->external_abort.load() || (aborted && aborted());
  };

  const int prompt_kv = impl_->llm->kv_len();
  impl_->fsm.begin_speaking(prompt_kv);

  DuplexTurnResult R;
  const auto t0 = Clock::now();
  const int V = impl_->llm->vocab_size();
  std::vector<float> logits(V);
  cuda_check(cudaMemcpy(logits.data(), impl_->d_logits, V * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "memcpy logits");
  int tok = 0;
  float best = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i)
    if (logits[i] > best) { best = logits[i]; tok = i; }

  const int kMaxTextTokens = 512;
  for (int i = 0; i < kMaxTextTokens; ++i) {
    if (abort_now()) {
      R.aborted = true;
      throw MinicpmoAborted("abort during LLM text decode");
    }
    if (impl_->voice->tokenizer().is_eos(tok)) break;
    R.text_ids.push_back(tok);
    tok = impl_->llm->decode_step(tok, impl_->d_logits);
  }
  R.text_decode_ms = ms_since(t0);
  R.text = impl_->voice->tokenizer().decode(R.text_ids);

  if (!R.text_ids.empty()) {
    VoiceSynthStats vs;
    std::vector<float> pcm = impl_->voice->synthesize_ids(
        R.text_ids, sink, [&]() { return abort_now(); }, &vs);
    R.voice = vs;
    R.pcm_samples = static_cast<int>(pcm.size());
  }
  impl_->fsm.finish_speaking(impl_->llm->kv_len());
  return R;
}

int MinicpmoDuplexEngine::barge_in_truncate() {
  impl_->external_abort.store(true);
  std::lock_guard<std::mutex> lock(impl_->mu);
  int keep = impl_->llm->kv_len();
  if (impl_->fsm.phase() == DuplexPhase::kSpeaking) {
    keep = impl_->fsm.barge_in();
    impl_->llm->truncate_kv(keep);
    impl_->voice->reset_turn();
  }
  impl_->external_abort.store(false);
  return keep;
}

void MinicpmoDuplexEngine::reset_session() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->external_abort.store(false);
  if (impl_->llm) impl_->llm->reset_kv();
  if (impl_->audio) impl_->audio->reset_cache();
  if (impl_->voice) impl_->voice->reset_turn();
  impl_->fsm.reset();
}

}  // namespace umminfer::minicpmo
