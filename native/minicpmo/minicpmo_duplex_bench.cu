// SPDX-License-Identifier: Apache-2.0
// W130-2 SM90 verification bench:
//   1. tokenizer.json BPE parity against an HF AutoTokenizer oracle JSON
//      ({"prompts":[{"name","text","ids":[...]}]})
//   2. MinicpmoVoiceSynthesizer real synthesis -> 24 kHz PCM16 WAV with
//      streaming bit-exactness and cooperative abort latency.
//
// Examples:
//   minicpmo_duplex_bench --model DIR --tokenizer-oracle oracle.json
//   minicpmo_duplex_bench --model DIR --prompt p.bin \
//       --synth "你好" --out zh.wav --stream-check
//   minicpmo_duplex_bench --model DIR --prompt p.bin \
//       --synth "..." --abort-after-chunks 1
#include <cuda_runtime.h>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "minicpmo_duplex.hpp"

using namespace umminfer::minicpmo;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

void write_wav_pcm16(const std::string& path, const std::vector<float>& x,
                     int sr) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  const uint32_t data_bytes = static_cast<uint32_t>(x.size() * 2);
  char h[44] = {};
  std::memcpy(h + 0, "RIFF", 4);
  uint32_t riff = 36 + data_bytes;
  std::memcpy(h + 4, &riff, 4);
  std::memcpy(h + 8, "WAVE", 4);
  std::memcpy(h + 12, "fmt ", 4);
  uint32_t fmt = 16;
  std::memcpy(h + 16, &fmt, 4);
  uint16_t pcm = 1, ch = 1;
  std::memcpy(h + 20, &pcm, 2);
  std::memcpy(h + 22, &ch, 2);
  uint32_t rate = sr;
  std::memcpy(h + 24, &rate, 4);
  uint32_t byte_rate = sr * 2;
  std::memcpy(h + 28, &byte_rate, 4);
  uint16_t block = 2, bits = 16;
  std::memcpy(h + 32, &block, 2);
  std::memcpy(h + 34, &bits, 2);
  std::memcpy(h + 36, "data", 4);
  std::memcpy(h + 40, &data_bytes, 4);
  f.write(h, sizeof(h));
  std::vector<int16_t> pcm16(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    long v = std::lrintf(x[i] * 32767.0f);
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    pcm16[i] = static_cast<int16_t>(v);
  }
  f.write(reinterpret_cast<const char*>(pcm16.data()), data_bytes);
}

struct Stats {
  double rms = 0, peak = 0;
  double non_silence = 0;
};

Stats pcm_stats(const std::vector<float>& x) {
  Stats s;
  double sum2 = 0;
  size_t nz = 0;
  for (float v : x) {
    sum2 += static_cast<double>(v) * v;
    s.peak = std::max(s.peak, static_cast<double>(std::fabs(v)));
    if (std::fabs(v) > 1e-3) ++nz;
  }
  s.rms = std::sqrt(sum2 / std::max<size_t>(1, x.size()));
  s.non_silence = static_cast<double>(nz) / std::max<size_t>(1, x.size());
  return s;
}

int run_tokenizer_check(const std::string& model, const std::string& oracle) {
  std::string err;
  auto tok = MinicpmoTokenizer::load(model, &err);
  if (!tok) {
    std::cerr << "tokenizer load FAIL: " << err << "\n";
    return 2;
  }
  std::cout << "tokenizer source="
            << (tok->loaded_from_tokenizer_json() ? "tokenizer.json"
                                                  : "merges.txt-fallback")
            << " vocab=" << tok->vocab_size() << "\n";
  json j = json::parse(slurp(oracle));
  int total = 0, exact = 0;
  for (const auto& pr : j["prompts"]) {
    const std::string name = pr["name"].get<std::string>();
    const std::string text = pr["text"].get<std::string>();
    const std::vector<int> want = pr["ids"].get<std::vector<int>>();
    std::vector<int> got;
    try {
      got = tok->encode(text);
    } catch (const std::exception& e) {
      std::cout << "TOKEN " << name << " ERROR " << e.what() << "\n";
      continue;
    }
    const bool match = got == want;
    total += static_cast<int>(want.size());
    exact += match ? static_cast<int>(want.size()) : 0;
    std::cout << "TOKEN " << name << " " << (match ? "MATCH" : "MISMATCH")
              << " want=" << want.size() << " got=" << got.size() << "\n";
    if (!match) {
      size_t n = std::min(want.size(), got.size());
      for (size_t i = 0; i < n; ++i)
        if (want[i] != got[i]) {
          std::cout << "  first diff at " << i << " want=" << want[i]
                    << " got=" << got[i] << "\n";
          break;
        }
    }
  }
  const bool all = exact == total;
  std::cout << "TOKENIZER_PARITY exact_ids=" << exact << "/" << total
            << " pass=" << (all ? 1 : 0) << "\n";
  return all ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, prompt, oracle, synth_text, out_wav, report;
  int abort_after = -1;
  int max_codes = 1200;
  bool stream_check = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return argv[++i]; };
    if (a == "--model") model = next();
    else if (a == "--prompt") prompt = next();
    else if (a == "--tokenizer-oracle") oracle = next();
    else if (a == "--synth") synth_text = next();
    else if (a == "--out") out_wav = next();
    else if (a == "--report") report = next();
    else if (a == "--abort-after-chunks") abort_after = std::stoi(next());
    else if (a == "--max-codes") max_codes = std::stoi(next());
    else if (a == "--stream-check") stream_check = true;
    else {
      std::cerr << "unknown arg " << a << "\n";
      return 2;
    }
  }
  if (model.empty()) {
    std::cerr << "--model required\n";
    return 2;
  }
  if (!oracle.empty()) {
    int rc = run_tokenizer_check(model, oracle);
    if (rc != 0) return rc;
  }
  if (synth_text.empty()) {
    std::cout << "DUPLEX_BENCH_DONE\n";
    return 0;
  }

  MinicpmoVoiceSynthesizer synth;
  std::string err;
  if (!synth.load(model, 0, &err)) {
    std::cerr << "voice load FAIL: " << err << "\n";
    return 3;
  }
  synth.set_max_codes(max_codes);
  if (!prompt.empty()) {
    if (!synth.load_prompt_file(prompt, &err)) {
      std::cerr << "prompt load FAIL: " << err << "\n";
      return 4;
    }
  }
#ifdef UMM_MINICPMO_DEFAULT_PROMPT
  else if (synth.load_prompt_file(UMM_MINICPMO_DEFAULT_PROMPT, &err)) {
    std::cout << "prompt=baked " << UMM_MINICPMO_DEFAULT_PROMPT << "\n";
  }
#endif
  if (!synth.has_prompt()) {
    std::cerr << "no prompt conditioning\n";
    return 5;
  }

  std::atomic<int> chunks{0};
  std::atomic<bool> abort_flag{false};
  Clock::time_point abort_fired{};
  Clock::time_point abort_observed{};
  std::vector<float> streamed;
  VoiceChunkSink sink = [&](const std::vector<float>& pcm, int idx) {
    streamed.insert(streamed.end(), pcm.begin(), pcm.end());
    const int n = chunks.fetch_add(1) + 1;
    if (abort_after >= 0 && n >= abort_after) {
      abort_flag.store(true);
      abort_fired = Clock::now();
    }
    (void)idx;
  };
  VoiceAbortCheck check = [&]() {
    if (abort_flag.load() && abort_observed.time_since_epoch().count() == 0)
      abort_observed = Clock::now();
    return abort_flag.load();
  };

  VoiceSynthStats st;
  std::vector<float> pcm;
  bool aborted = false;
  const auto t0 = Clock::now();
  try {
    pcm = synth.synthesize(synth_text, sink, check, &st);
  } catch (const MinicpmoAborted& e) {
    aborted = true;
    std::cout << "ABORTED: " << e.what() << "\n";
  }
  const double wall_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  json rep = json::object();
  if (abort_after >= 0) {
    if (!aborted) {
      std::cerr << "expected abort after " << abort_after
                << " chunks but synthesis completed\n";
      return 6;
    }
    const double detect_ms = std::chrono::duration<double, std::milli>(
                                 abort_observed - abort_fired)
                                 .count();
    std::cout << "ABORT_OK chunks_delivered=" << chunks.load()
              << " detect_ms=" << detect_ms << " wall_ms=" << wall_ms << "\n";
    rep["abort"] = {{"ok", true},
                    {"chunks", chunks.load()},
                    {"detect_ms", detect_ms}};
    if (detect_ms > 500.0) {
      std::cerr << "abort detection too slow\n";
      return 7;
    }
  } else {
    if (aborted) {
      std::cerr << "unexpected abort\n";
      return 8;
    }
    const Stats s = pcm_stats(pcm);
    const double duration_s = pcm.size() / 24000.0;
    const double rtf =
        st.total_ms / 1000.0 / std::max(1e-6, duration_s);
    std::cout << "SYNTH text_bytes=" << synth_text.size()
              << " codes=" << st.code_tokens << " windows=" << st.flow_windows
              << " samples=" << pcm.size() << " duration_s=" << duration_s
              << " rms=" << s.rms << " peak=" << s.peak
              << " non_silence=" << s.non_silence
              << " ttfa_ms=" << st.first_audio_ms
              << " total_ms=" << st.total_ms << " rtf=" << rtf << "\n";
    if (!out_wav.empty()) {
      write_wav_pcm16(out_wav, pcm, 24000);
      std::cout << "WROTE " << out_wav << "\n";
    }
    bool stream_ok = true;
    if (stream_check) {
      size_t i = 0;
      const size_t common = std::min(streamed.size(), pcm.size());
      while (i < common && streamed[i] == pcm[i]) ++i;
      stream_ok = streamed.size() == pcm.size() && i == common;
      std::cout << "STREAM_MATCH identical=" << (stream_ok ? 1 : 0)
                << " streamed=" << streamed.size() <<
          " terminal=" << pcm.size() << " first_diff=" << i << "\n";
    }
    if (s.non_silence <= 0.5 || s.rms < 0.01) {
      std::cerr << "audio gate failed: non_silence=" << s.non_silence
                << " rms=" << s.rms << "\n";
      return 9;
    }
    if (!stream_ok) return 10;
    rep["synth"] = {
        {"codes", st.code_tokens},
        {"windows", st.flow_windows},
        {"samples", static_cast<int64_t>(pcm.size())},
        {"duration_s", duration_s},
        {"rms", s.rms},
        {"peak", s.peak},
        {"non_silence", s.non_silence},
        {"ttfa_ms", st.first_audio_ms},
        {"total_ms", st.total_ms},
        {"rtf", rtf},
        {"stream_exact", stream_ok}};
  }
  if (!report.empty()) {
    std::ofstream f(report);
    f << rep.dump(2) << "\n";
  }
  std::cout << "DUPLEX_BENCH_DONE\n";
  return 0;
}
