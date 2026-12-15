// SPDX-License-Identifier: Apache-2.0
// Unified MiniCPM-o 4.5 duplex composition (W130-2).
//
// Two explicit modes share the verified Wave 129 engines:
//   Mode A MinicpmoDuplexEngine: 16 kHz audio chunks -> Whisper encoder ->
//          Qwen3-8B LLM prefill/decode -> text ids -> TTS LM -> token2wav.
//          Barge-in truncates the LLM KV to the turn boundary exactly.
//   Mode B MinicpmoVoiceSynthesizer: external text (e.g. Inkling-2-Mini) ->
//          tokenizer.json BPE -> TTS LM -> CosyVoice2 Flow/HiFT 24 kHz. Loads
//          only tts.* + flow + hift + tokenizer (~1.5 GiB), never the 8B LLM.
//
// The pure state machine, prompt-fixture codec and text validation below are
// host-only and covered by test_minicpmo_duplex_host.cpp. CUDA engine classes
// use pimpl so this header parses under a plain host compiler.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "minicpmo_tokenizer.hpp"
#include "minicpmo_tts.hpp"

namespace umminfer::minicpmo {

// ---------------------------------------------------------------------------
// Input validation (host-only, no CUDA).
// ---------------------------------------------------------------------------

// Rejects empty / whitespace-only / over-long UTF-8 text. Returns the trimmed
// text. The byte cap bounds the TTS code budget and the stage request size.
std::string validate_voice_text(const std::string& utf8_text,
                                size_t max_utf8_bytes = 16384);

// ---------------------------------------------------------------------------
// Prompt conditioning for CosyVoice2 flow + HiFT.
//
// Produced offline from a reference 24/16 kHz WAV with
// speech_tokenizer_v2_25hz.onnx (prompt tokens), campplus.onnx (192-d speaker
// embedding) and the CosyVoice mel frontend (prompt mel, exactly Tp*2 frames).
// Raw arbitrary-ref-audio conditioning needs those ONNX encoders; the runtime
// wires the prepared fixture plus the full conditioning seam below.
// ---------------------------------------------------------------------------

struct VoicePrompt {
  std::vector<int32_t> prompt_tokens;  // S3 codes, < 6561
  std::vector<float> prompt_mel;       // [Tp*2, 80] time-major
  std::array<float, 192> spk192{};

  bool valid() const;
};

// Compact little-endian container:
//   char[4] "MPRP" | uint32 version=1 | int32 n_tokens | int32 mel_frames
//   int32[n_tokens] tokens | float32[mel_frames*80] mel | float32[192] spk
void write_voice_prompt_fixture(const std::string& path, const VoicePrompt& p);
VoicePrompt read_voice_prompt_fixture(const std::string& path);

// ---------------------------------------------------------------------------
// Duplex turn state machine. The rollback point is the LLM KV length right
// after the user prompt, before assistant text generation.
// ---------------------------------------------------------------------------

enum class DuplexPhase { kListening, kSpeaking };

class DuplexStateMachine {
 public:
  DuplexStateMachine() = default;

  void reset();

  DuplexPhase phase() const { return phase_; }
  int audio_chunks() const { return audio_chunks_; }
  int audio_tokens() const { return audio_tokens_; }
  int rollback_kv_len() const { return rollback_kv_len_; }

  // One 1 s PCM chunk produced n pooled audio embeddings.
  void note_audio_chunk(int n_tokens);

  // Listening -> Speaking. Records the exact KV prefix to keep on barge-in.
  void begin_speaking(int prompt_kv_len);

  // Speaking -> Listening after a barge-in. Returns the KV length the caller
  // must truncate the LLM to.
  int barge_in();

  // Speaking -> Listening after the turn finishes naturally. Commits the new
  // stable KV boundary.
  void finish_speaking(int committed_kv_len);

 private:
  DuplexPhase phase_ = DuplexPhase::kListening;
  int audio_chunks_ = 0;
  int audio_tokens_ = 0;
  int rollback_kv_len_ = 0;
};

// Thrown when an abort check fires. The stage maps this to RequestAborted.
class MinicpmoAborted : public std::runtime_error {
 public:
  explicit MinicpmoAborted(const std::string& msg) : std::runtime_error(msg) {}
};

using VoiceChunkSink =
    std::function<void(const std::vector<float>& pcm24k, int chunk_index)>;
using VoiceAbortCheck = std::function<bool()>;

struct VoiceSynthStats {
  int text_tokens = 0;
  int code_tokens = 0;
  int flow_windows = 0;
  int pcm_samples = 0;
  double tokenize_ms = 0.0;
  double tts_lm_ms = 0.0;
  double flow_hift_ms = 0.0;
  double total_ms = 0.0;
  double first_audio_ms = -1.0;
};

// ---------------------------------------------------------------------------
// Mode B: lightweight external-LLM voice synthesizer.
// ---------------------------------------------------------------------------

class MinicpmoVoiceSynthesizer {
 public:
  MinicpmoVoiceSynthesizer();
  ~MinicpmoVoiceSynthesizer();
  MinicpmoVoiceSynthesizer(const MinicpmoVoiceSynthesizer&) = delete;
  MinicpmoVoiceSynthesizer& operator=(const MinicpmoVoiceSynthesizer&) = delete;

  // Loads tts.* weights from model_dir plus flow/hift from
  // <model_dir>/assets/token2wav. Loads the default prompt fixture from
  // --prompt path (set via load_prompt_file), else
  // <model_dir>/assets/token2wav/default_prompt.bin when present.
  bool load(const std::string& model_dir, int gpu_device = 0,
            std::string* error = nullptr);
  bool loaded() const;

  // Explicit prompt fixture path / in-memory conditioning.
  bool load_prompt_file(const std::string& path, std::string* error = nullptr);
  void set_prompt(VoicePrompt prompt);
  bool has_prompt() const;

  const MinicpmoTokenizer& tokenizer() const;

  // Full UTF-8 text -> 24 kHz mono float PCM. When sink is set, each flow
  // window's post-crossfade PCM is delivered in order; concatenating the
  // chunks equals the returned vector bit for bit. Abort is checked at code
  // generation and flow-window boundaries; throws MinicpmoAborted.
  std::vector<float> synthesize(const std::string& text,
                               const VoiceChunkSink& sink = {},
                               const VoiceAbortCheck& aborted = {},
                               VoiceSynthStats* stats = nullptr);

  // Same path for token ids already produced by an external/shared Qwen-space
  // tokenizer (Mode A LLM output or a gateway token stream).
  std::vector<float> synthesize_ids(const std::vector<int>& text_ids,
                                    const VoiceChunkSink& sink,
                                    const VoiceAbortCheck& aborted,
                                    VoiceSynthStats* stats);

  // Drop turn KV and streaming vocoder state; keep weights and prompt.
  void reset_turn();

  // Code generation safety cap (25 codes/s; default ~80 s).
  void set_max_codes(int max_codes);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Mode A: native omni full-duplex engine (LLM + Whisper + Voice). Vision is
// loaded with the model for the unified composition but is not on the audio
// turn path in W130-2.
// ---------------------------------------------------------------------------

struct DuplexTurnResult {
  std::vector<int> text_ids;
  std::string text;
  int pcm_samples = 0;
  bool aborted = false;
  double text_decode_ms = 0.0;
  VoiceSynthStats voice;
};

class MinicpmoDuplexEngine {
 public:
  MinicpmoDuplexEngine();
  ~MinicpmoDuplexEngine();
  MinicpmoDuplexEngine(const MinicpmoDuplexEngine&) = delete;
  MinicpmoDuplexEngine& operator=(const MinicpmoDuplexEngine&) = delete;

  // Loads LLM + audio encoder + vision encoder + the Mode B voice stack.
  bool load(const std::string& model_dir, int gpu_device = 0,
            std::string* error = nullptr);
  bool loaded() const;

  MinicpmoVoiceSynthesizer& voice();
  const DuplexStateMachine& state() const;

  // Feed exactly one 1 s 16 kHz mono PCM16 chunk (16000 samples). Encodes and
  // appends audio embeddings to the LLM KV. Returns pooled token count.
  int feed_audio_chunk_1s(const int16_t* pcm16_16k, int n_samples);

  // Run one assistant turn from the accumulated audio: greedy text decode,
  // then CosyVoice2 synthesis streamed through sink. Abort is checked between
  // decode steps and synthesis boundaries.
  DuplexTurnResult step_turn(const VoiceChunkSink& sink,
                             const VoiceAbortCheck& aborted = {});

  // Barge-in: stop the current turn and roll the LLM KV back to the turn
  // boundary recorded by begin_speaking. Returns the kept KV length.
  int barge_in_truncate();

  // Reset all turn state for a new conversation.
  void reset_session();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::minicpmo

// ---------------------------------------------------------------------------
// Host-only inline implementations (no CUDA dependency).
// ---------------------------------------------------------------------------
#include <cstring>
#include <fstream>
#include <sstream>

namespace umminfer::minicpmo {

inline bool VoicePrompt::valid() const {
  if (prompt_tokens.empty() || spk192.size() != 192) return false;
  for (int32_t t : prompt_tokens)
    if (t < 0 || t >= kCodeVocab - 1) return false;  // 6561 EOS excluded
  return prompt_mel.size() ==
         static_cast<size_t>(prompt_tokens.size()) * 2 * kFlowMelBins;
}

inline std::string validate_voice_text(const std::string& utf8_text,
                                      size_t max_utf8_bytes) {
  auto is_ws = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
  };
  size_t b = 0, e = utf8_text.size();
  while (b < e && is_ws(static_cast<unsigned char>(utf8_text[b]))) ++b;
  while (e > b && is_ws(static_cast<unsigned char>(utf8_text[e - 1]))) --e;
  if (b == e) throw std::invalid_argument("TTS text is empty");
  const std::string trimmed = utf8_text.substr(b, e - b);
  if (trimmed.size() > max_utf8_bytes)
    throw std::invalid_argument("TTS text exceeds " +
                                std::to_string(max_utf8_bytes) + " UTF-8 bytes");
  // Reject lone UTF-8 continuation / invalid lead bytes so the BPE encoder
  // never sees a truncated sequence.
  for (size_t i = 0; i < trimmed.size();) {
    const unsigned char c = static_cast<unsigned char>(trimmed[i]);
    int len = 1;
    if (c < 0x80) len = 1;
    else if ((c & 0xe0) == 0xc0) len = 2;
    else if ((c & 0xf0) == 0xe0) len = 3;
    else if ((c & 0xf8) == 0xf0) len = 4;
    else throw std::invalid_argument("TTS text is not valid UTF-8");
    if (i + len > trimmed.size())
      throw std::invalid_argument("TTS text has a truncated UTF-8 sequence");
    for (int j = 1; j < len; ++j) {
      const unsigned char k = static_cast<unsigned char>(trimmed[i + j]);
      if ((k & 0xc0) != 0x80)
        throw std::invalid_argument("TTS text has an invalid UTF-8 continuation");
    }
    i += len;
  }
  return trimmed;
}

inline void write_voice_prompt_fixture(const std::string& path,
                                      const VoicePrompt& p) {
  if (!p.valid()) throw std::invalid_argument("invalid VoicePrompt");
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("cannot write prompt fixture " + path);
  const char magic[4] = {'M', 'P', 'R', 'P'};
  const uint32_t version = 1;
  const int32_t n_tok = static_cast<int32_t>(p.prompt_tokens.size());
  const int32_t mel_frames = n_tok * 2;
  f.write(magic, 4);
  f.write(reinterpret_cast<const char*>(&version), sizeof(version));
  f.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
  f.write(reinterpret_cast<const char*>(&mel_frames), sizeof(mel_frames));
  f.write(reinterpret_cast<const char*>(p.prompt_tokens.data()),
          n_tok * sizeof(int32_t));
  f.write(reinterpret_cast<const char*>(p.prompt_mel.data()),
          p.prompt_mel.size() * sizeof(float));
  f.write(reinterpret_cast<const char*>(p.spk192.data()),
          p.spk192.size() * sizeof(float));
  if (!f) throw std::runtime_error("failed writing prompt fixture " + path);
}

inline VoicePrompt read_voice_prompt_fixture(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open prompt fixture " + path);
  char magic[4] = {};
  uint32_t version = 0;
  int32_t n_tok = 0, mel_frames = 0;
  f.read(magic, 4);
  f.read(reinterpret_cast<char*>(&version), sizeof(version));
  f.read(reinterpret_cast<char*>(&n_tok), sizeof(n_tok));
  f.read(reinterpret_cast<char*>(&mel_frames), sizeof(mel_frames));
  if (!f || std::memcmp(magic, "MPRP", 4) != 0 || version != 1)
    throw std::runtime_error("bad prompt fixture header: " + path);
  if (n_tok <= 0 || n_tok > 4096 || mel_frames != n_tok * 2)
    throw std::runtime_error("bad prompt fixture geometry: " + path);
  VoicePrompt p;
  p.prompt_tokens.resize(n_tok);
  p.prompt_mel.resize(static_cast<size_t>(mel_frames) * kFlowMelBins);
  f.read(reinterpret_cast<char*>(p.prompt_tokens.data()),
         n_tok * sizeof(int32_t));
  f.read(reinterpret_cast<char*>(p.prompt_mel.data()),
         p.prompt_mel.size() * sizeof(float));
  f.read(reinterpret_cast<char*>(p.spk192.data()),
         p.spk192.size() * sizeof(float));
  if (!f || !p.valid())
    throw std::runtime_error("truncated or invalid prompt fixture: " + path);
  return p;
}

inline void DuplexStateMachine::reset() {
  phase_ = DuplexPhase::kListening;
  audio_chunks_ = 0;
  audio_tokens_ = 0;
  rollback_kv_len_ = 0;
}

inline void DuplexStateMachine::note_audio_chunk(int n_tokens) {
  if (phase_ != DuplexPhase::kListening)
    throw std::logic_error("audio chunk in non-listening phase");
  if (n_tokens < 0) throw std::invalid_argument("negative audio tokens");
  ++audio_chunks_;
  audio_tokens_ += n_tokens;
}

inline void DuplexStateMachine::begin_speaking(int prompt_kv_len) {
  if (phase_ != DuplexPhase::kListening)
    throw std::logic_error("begin_speaking outside listening phase");
  if (prompt_kv_len < 0) throw std::invalid_argument("negative kv length");
  phase_ = DuplexPhase::kSpeaking;
  rollback_kv_len_ = prompt_kv_len;
}

inline int DuplexStateMachine::barge_in() {
  if (phase_ != DuplexPhase::kSpeaking)
    throw std::logic_error("barge_in outside speaking phase");
  phase_ = DuplexPhase::kListening;
  return rollback_kv_len_;
}

inline void DuplexStateMachine::finish_speaking(int committed_kv_len) {
  if (phase_ != DuplexPhase::kSpeaking)
    throw std::logic_error("finish_speaking outside speaking phase");
  if (committed_kv_len < rollback_kv_len_)
    throw std::invalid_argument("committed kv shorter than rollback point");
  phase_ = DuplexPhase::kListening;
  rollback_kv_len_ = committed_kv_len;
}

}  // namespace umminfer::minicpmo
