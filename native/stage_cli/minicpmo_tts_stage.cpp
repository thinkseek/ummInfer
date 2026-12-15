// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 CosyVoice2 TTS stage behind the exact Stage protocol.
//
// Executable: umm-native-stage-minicpmo-tts --kind tts --model <MiniCPM-o dir>
// It implements the same wire contract as umm-native-stage-tts
// (parse_tts_work / emit_stage_stream / tts_result / AbortTracker), but the
// engine is the pure C++/CUDA MinicpmoVoiceSynthesizer: tts.* S3 code LM plus
// CosyVoice2 Flow-DiT and HiFT at 24 kHz. It never loads the 8B LLM, vision or
// Whisper weights.
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "minicpmo_duplex.hpp"
#include "stage_common.hpp"
#include "stage_kind.hpp"
#include "wav_io.hpp"

namespace umminfer::stage {
namespace {

constexpr int kSampleRate = 24000;
constexpr int kDefaultMaxCodes = 1200;  // ~48 s at 25 S3 tokens/s

// parse_stage_flag() and make_compute() share one TU; the explicit
// --default-prompt value is captured here because StageOptions is a shared
// struct owned outside this stage.
std::string g_prompt_override;

bool file_exists(const std::string& p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

// Prompt fixture resolution order: explicit flag, env, weights-adjacent
// default, then the build-tree fixture baked into the binary.
std::string resolve_prompt(const StageOptions& options) {
  if (!g_prompt_override.empty()) return g_prompt_override;
  if (const char* env = std::getenv("UMM_MINICPMO_PROMPT");
      env != nullptr && *env != '\0') {
    return env;
  }
  const std::string adjacent =
      options.model_dir + "/assets/token2wav/default_prompt.bin";
  if (file_exists(adjacent)) return adjacent;
#ifdef UMM_MINICPMO_DEFAULT_PROMPT
  if (file_exists(UMM_MINICPMO_DEFAULT_PROMPT))
    return UMM_MINICPMO_DEFAULT_PROMPT;
#endif
  return {};
}

// Bit-exact concatenation check, same contract as native::stream_matches.
bool stream_matches_exact(const std::vector<float>& streamed,
                         const std::vector<float>& terminal,
                         size_t* first_diff) {
  size_t i = 0;
  const size_t common = streamed.size() < terminal.size() ? streamed.size()
                                                          : terminal.size();
  while (i < common && streamed[i] == terminal[i]) ++i;
  if (first_diff != nullptr) *first_diff = i;
  return streamed.size() == terminal.size() && i == common;
}

}  // namespace

const char* compiled_kind() { return "tts"; }

const char* stage_usage_flags() {
  return "[--max-frames N] [--default-prompt PATH] ";
}

bool parse_stage_flag(const std::string& key, const std::string& value,
                      StageOptions& options) {
  if (key == "max-frames") {
    options.max_frames = parse_stage_int(value, "--max-frames");
    return true;
  }
  if (key == "default-prompt") {
    if (value.empty()) throw std::runtime_error("--default-prompt requires a path");
    g_prompt_override = value;
    return true;
  }
  return false;
}

CancellableComputeFn make_compute(const StageOptions& options) {
  const int gpu = options.gpu;
  const int max_codes = options.max_frames > 0 ? options.max_frames
                                               : kDefaultMaxCodes;
  auto synth = std::make_shared<minicpmo::MinicpmoVoiceSynthesizer>();
  auto engine_mu = std::make_shared<std::mutex>();

  std::string load_error;
  if (!synth->load(options.model_dir, gpu, &load_error))
    throw std::runtime_error("minicpmo-tts load failed: " + load_error);
  synth->set_max_codes(max_codes);

  const std::string prompt_path = resolve_prompt(options);
  if (!prompt_path.empty()) {
    std::string perr;
    if (!synth->load_prompt_file(prompt_path, &perr))
      throw std::runtime_error("minicpmo-tts prompt load failed: " + perr);
    std::cerr << "minicpmo-tts prompt=" << prompt_path << "\n";
  } else {
    throw std::runtime_error(
        "minicpmo-tts requires a default prompt fixture "
        "(assets/token2wav/default_prompt.bin, --default-prompt, or "
        "UMM_MINICPMO_PROMPT)");
  }

  return [synth, engine_mu, gpu, prompt_path](const Value& work,
                                              const AbortCheck& aborted) {
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    if (cudaSetDevice(gpu) != cudaSuccess)
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    AbortTracker tracker(aborted);
    const TtsWork input = parse_tts_work(work);

    // Arbitrary ref-audio cloning needs the CAM++/S3 ONNX encoders; the pure
    // runtime wires the prepared default prompt conditioning. Reject rather
    // than silently switching voice.
    if (!input.ref_audio_wav.empty()) {
      throw ProtocolError(
          "minicpmo-tts uses the built-in CosyVoice2 prompt fixture; arbitrary "
          "ref_audio cloning requires a precomputed prompt (--default-prompt)");
    }

    const std::string voice =
        input.voice.empty() ? "cosyvoice2-default" : input.voice;

    int text_tokens = 0;
    try {
      text_tokens = static_cast<int>(synth->tokenizer().encode(input.text).size());
    } catch (const std::exception& e) {
      throw ProtocolError(std::string("tokenization failed: ") + e.what());
    }

    int chunks = 0;
    size_t first_diff = 0;
    std::vector<float> streamed_samples;
    auto sink = [&](const std::vector<float>& chunk, int chunk_index) {
      const size_t first_frame = streamed_samples.size();
      streamed_samples.insert(streamed_samples.end(), chunk.begin(),
                              chunk.end());
      std::string pcm(static_cast<size_t>(chunk.size()) * 2, '\0');
      for (size_t i = 0; i < chunk.size(); ++i) {
        long v = std::lrintf(chunk[i] * 32767.0f);
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        const auto u = static_cast<uint16_t>(static_cast<int16_t>(v));
        pcm[i * 2] = static_cast<char>(u & 0xff);
        pcm[i * 2 + 1] = static_cast<char>((u >> 8) & 0xff);
      }
      Value::Map out;
      out["audio"] = Value::bin(std::move(pcm));
      out["index"] = Value(static_cast<int64_t>(chunk_index));
      out["first_frame"] = Value(static_cast<int64_t>(first_frame));
      out["frames"] = Value(static_cast<int64_t>(chunk.size()));
      out["sample_rate"] = Value(static_cast<int64_t>(kSampleRate));
      out["channels"] = Value(static_cast<int64_t>(1));
      out["format"] = Value("pcm16");
      emit_stage_stream(Value(std::move(out)));
      (void)chunks;
      ++chunks;
    };

    std::vector<float> samples;
    minicpmo::VoiceSynthStats timings;
    try {
      std::lock_guard<std::mutex> lock(*engine_mu);
      samples = synth->synthesize(
          input.text, input.stream ? minicpmo::VoiceChunkSink(sink)
                                   : minicpmo::VoiceChunkSink(),
          [&tracker] { return tracker(); }, &timings);
    } catch (const minicpmo::MinicpmoAborted& error) {
      log_stage_abort("minicpmo-tts", nullptr, req_id, error.what(), tracker,
                      started);
      throw RequestAborted(error.what());
    }

    if (input.stream) {
      const bool identical =
          stream_matches_exact(streamed_samples, samples, &first_diff);
      std::cerr << "minicpmo-tts stream_check request_id=" << req_id
                << " identical=" << (identical ? 1 : 0)
                << " chunks=" << chunks << " samples=" << samples.size()
                << " streamed=" << streamed_samples.size()
                << " first_diff=" << first_diff
                << " first_audio_ms=" << timings.first_audio_ms << "\n";
      if (!identical)
        throw ProtocolError(
            "stream chunk concatenation differs from the terminal waveform at "
            "sample " +
            std::to_string(first_diff));
    }

    const std::string wav =
        native::write_wav_pcm16_mono(samples, kSampleRate);
    const native::WavStats stats = native::pcm_stats(samples, kSampleRate);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "minicpmo-tts request request_id=" << req_id
              << " voice=" << voice << " text_tokens=" << text_tokens
              << " codes=" << timings.code_tokens
              << " windows=" << timings.flow_windows
              << " samples=" << stats.samples
              << " duration_s=" << stats.duration_s
              << " rms=" << stats.rms << " peak=" << stats.peak
              << " non_silence=" << stats.non_silence_ratio
              << " ttfa_ms=" << timings.first_audio_ms
              << " synth_ms=" << timings.total_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    if (stats.samples == 0) throw ProtocolError("MiniCPM TTS produced no samples");
    return tts_result(std::move(wav), kSampleRate, 1, voice,
                      timings.first_audio_ms, timings.total_ms, input.stream);
  };
}

}  // namespace umminfer::stage
