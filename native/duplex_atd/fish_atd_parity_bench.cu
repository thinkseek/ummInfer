// SPDX-License-Identifier: Apache-2.0
// SM90 real-weight parity bench for Fish ATD. Drives FishAtdEngine over a
// 16 kHz WAV with the exact quickstart slicing and compares every chunk to a
// golden reference JSONL (decisions, rules, resets, 8-way logits/probs).
//
// Example (inside the Hopper container, GPU 3):
//   fish_atd_parity_bench --model <dir> --wav sample_speech.wav
//     --fixture reference_chunks_preroll0.jsonl --mode preroll0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "fish_atd_audio.hpp"
#include "fish_atd_engine.hpp"

using namespace fish_atd;

namespace {

struct Wav {
  int sample_rate = 0;
  std::vector<float> pcm;
};

Wav read_wav_pcm16(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open wav " + path);
  std::string buf((std::istreambuf_iterator<char>(f)), {});
  if (buf.size() < 44 || std::memcmp(buf.data(), "RIFF", 4) != 0 ||
      std::memcmp(buf.data() + 8, "WAVE", 4) != 0)
    throw std::runtime_error("not a RIFF/WAVE file: " + path);
  size_t pos = 12;
  int channels = 1, bits = 16, rate = 16000;
  const char* data = nullptr;
  size_t data_bytes = 0;
  while (pos + 8 <= buf.size()) {
    char id[4];
    std::memcpy(id, buf.data() + pos, 4);
    uint32_t sz = 0;
    std::memcpy(&sz, buf.data() + pos + 4, 4);
    pos += 8;
    if (std::memcmp(id, "fmt ", 4) == 0 && pos + 16 <= buf.size()) {
      uint16_t ch, bps;
      uint32_t sr;
      std::memcpy(&ch, buf.data() + pos + 2, 2);
      std::memcpy(&sr, buf.data() + pos + 4, 4);
      std::memcpy(&bps, buf.data() + pos + 14, 2);
      channels = ch;
      rate = static_cast<int>(sr);
      bits = bps;
    } else if (std::memcmp(id, "data", 4) == 0) {
      data = buf.data() + pos;
      data_bytes = sz;
      if (pos + sz > buf.size()) data_bytes = buf.size() - pos;
    }
    pos += sz + (sz & 1);
  }
  if (!data) throw std::runtime_error("no data chunk in " + path);
  if (bits != 16) throw std::runtime_error("only PCM16 supported");
  size_t n = data_bytes / 2;
  Wav w;
  w.sample_rate = rate;
  w.pcm.resize(n);
  const int16_t* s = reinterpret_cast<const int16_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    int16_t v = s[i];
    if (channels == 2) v = static_cast<int16_t>((static_cast<int>(s[2 * i]) +
                                               s[2 * i + 1]) /
                                              2);
    w.pcm[i] = static_cast<float>(v) / 32768.0f;
  }
  if (channels == 2) w.pcm.resize(n / 2);
  return w;
}

struct RefRow {
  int chunk = 0;
  std::string raw, agg, dec, ar, sr, reset, state;
  std::array<float, 8> logits{};
  std::array<float, 8> probs{};
};

std::vector<RefRow> read_fixture(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open fixture " + path);
  std::vector<RefRow> rows;
  const auto& order = turn_token_order();
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    Json r = JsonParser::parse(line);
    RefRow row;
    row.chunk = r.at("chunk").as_int();
    row.raw = r.at("raw").as_str();
    row.agg = r.at("aggregated").as_str();
    row.dec = r.at("decoded").as_str();
    row.state = r.at("state").as_str();
    auto null_str = [&](const char* k) {
      const Json& v = r.at(k);
      return v.type == Json::Type::Null ? std::string() : v.as_str();
    };
    row.ar = null_str("aggregator_rule");
    row.sr = null_str("state_machine_rule");
    row.reset = null_str("reset_reason");
    const Json& lg = r.at("logits");
    const Json& pb = r.at("probs");
    for (int i = 0; i < 8; ++i) {
      row.logits[i] = static_cast<float>(lg.at(order[i]).as_num());
      row.probs[i] = static_cast<float>(pb.at(order[i]).as_num());
    }
    rows.push_back(row);
  }
  return rows;
}

double cosine(const std::array<float, 8>& a, const std::array<float, 8>& b) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < 8; ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

std::string get_arg(int argc, char** argv, const std::string& key,
                    const std::string& def = "") {
  for (int i = 1; i < argc; ++i)
    if (key == argv[i] && i + 1 < argc) return argv[i + 1];
  return def;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model = get_arg(argc, argv, "--model");
    std::string wavp = get_arg(argc, argv, "--wav");
    std::string fixp = get_arg(argc, argv, "--fixture");
    std::string mode = get_arg(argc, argv, "--mode", "preroll0");
    std::string outp = get_arg(argc, argv, "--out");
    if (model.empty() || wavp.empty() || fixp.empty()) {
      std::cerr << "usage: fish_atd_parity_bench --model DIR --wav F --fixture J "
                   "[--mode preroll0|preroll4|multiturn] [--out PRED.jsonl]\n";
      return 2;
    }
    int preroll = (mode == "preroll0") ? 0 : 4;

    Wav wav = read_wav_pcm16(wavp);
    std::vector<RefRow> ref = read_fixture(fixp);
    std::cout << "wav " << wav.sample_rate << "Hz " << wav.pcm.size()
              << " samples; fixture " << ref.size() << " rows; mode=" << mode
              << " preroll=" << preroll << "\n";
    if (wav.sample_rate != 16000) throw std::runtime_error("wav must be 16 kHz");

    FishAtdEngine engine;
    engine.load(model);
    engine.reset(preroll);
    if (mode == "multiturn") engine.set_reset_limits(40, 50, 6);
    engine.warmup(3);
    engine.reset(preroll);
    if (mode == "multiturn") engine.set_reset_limits(40, 50, 6);

    int n_chunks = static_cast<int>((wav.pcm.size() - kOverhang) / kChunkSamples);
    if (n_chunks != static_cast<int>(ref.size()))
      std::cerr << "WARNING: chunk count wav=" << n_chunks
                << " fixture=" << ref.size() << "\n";
    n_chunks = std::min(n_chunks, static_cast<int>(ref.size()));

    std::ofstream out;
    if (!outp.empty()) out.open(outp);

    int raw_match = 0, agg_match = 0, dec_match = 0, rule_match = 0,
        reset_match = 0;
    double cos_min = 2.0, cos_sum = 0.0;
    float max_logit_diff = 0.0f, max_prob_diff = 0.0f;
    std::vector<double> ms, wall_ms;
    std::vector<std::string> mism;

    int fed = 0;
    for (int k = 0; k < n_chunks; ++k) {
      int need = chunk_available_at_samples(k);
      int n = need - fed;
      const float* p = wav.pcm.data() + fed;
      bool playing = (ref[k].state == "<|asst_playing|>");
      auto wt0 = std::chrono::steady_clock::now();
      ChunkOutput o = engine.step(p, n, playing);
      auto wt1 = std::chrono::steady_clock::now();
      wall_ms.push_back(std::chrono::duration<double, std::milli>(wt1 - wt0).count());
      fed = need;
      ms.push_back(o.step_ms);

      const RefRow& r = ref[k];
      raw_match += (o.raw_token == r.raw);
      agg_match += (o.aggregated_token == r.agg);
      dec_match += (o.decoded_token == r.dec);
      rule_match += (o.aggregator_rule == r.ar && o.state_machine_rule == r.sr);
      reset_match += (o.reset_reason == r.reset);

      double c = cosine(o.logits, r.logits);
      cos_min = std::min(cos_min, c);
      cos_sum += c;
      for (int i = 0; i < 8; ++i) {
        max_logit_diff = std::max(max_logit_diff,
                                  std::fabs(o.logits[i] - r.logits[i]));
        max_prob_diff = std::max(max_prob_diff,
                                 std::fabs(o.probs[i] - r.probs[i]));
      }
      if (o.raw_token != r.raw || o.decoded_token != r.dec ||
          o.reset_reason != r.reset) {
        if (mism.size() < 20) {
          std::ostringstream os;
          os << "chunk " << k << " got raw=" << o.raw_token << " dec="
             << o.decoded_token << " reset=" << o.reset_reason
             << " | ref raw=" << r.raw << " dec=" << r.dec
             << " reset=" << r.reset;
          mism.push_back(os.str());
        }
      }
      if (out) {
        out << "{\"chunk\":" << o.chunk << ",\"engine_chunk\":"
            << o.engine_chunk << ",\"ctx_chunk\":" << o.ctx_chunk
            << ",\"raw\":\"" << o.raw_token << "\",\"aggregated\":\""
            << o.aggregated_token << "\",\"decoded\":\"" << o.decoded_token
            << "\",\"reset_reason\":\"" << o.reset_reason
            << "\",\"step_ms\":" << o.step_ms << "}\n";
      }
    }

    std::sort(ms.begin(), ms.end());
    auto pct = [&](double q) {
      if (ms.empty()) return 0.0;
      size_t idx = std::min(ms.size() - 1, static_cast<size_t>(q * (ms.size() - 1)));
      return ms[idx];
    };
    double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / std::max<size_t>(1, ms.size());
    double wall_mean =
        std::accumulate(wall_ms.begin(), wall_ms.end(), 0.0) / std::max<size_t>(1, wall_ms.size());
    std::sort(wall_ms.begin(), wall_ms.end());
    double wall_p90 = wall_ms.empty()
                          ? 0.0
                          : wall_ms[std::min(wall_ms.size() - 1,
                                            static_cast<size_t>(0.9 * (wall_ms.size() - 1)))];

    int n = n_chunks;
    std::cout << "\n===== PARITY " << mode << " (" << n << " chunks) =====\n";
    std::cout << "raw match      " << raw_match << "/" << n << "\n";
    std::cout << "agg match      " << agg_match << "/" << n << "\n";
    std::cout << "dec match      " << dec_match << "/" << n << "\n";
    std::cout << "rules match    " << rule_match << "/" << n << "\n";
    std::cout << "reset match    " << reset_match << "/" << n << "\n";
    std::cout << "logit cosine   min=" << cos_min << " mean=" << cos_sum / n << "\n";
    std::cout << "max logit abs diff = " << max_logit_diff << "\n";
    std::cout << "max prob abs diff  = " << max_prob_diff << "\n";
    std::cout << "gpu step ms    mean=" << mean << " p50=" << pct(0.5)
              << " p90=" << pct(0.9) << " max=" << ms.back() << "\n";
    std::cout << "wall step ms   mean=" << wall_mean << " p90=" << wall_p90 << "\n";
    for (const auto& m : mism) std::cout << "MISMATCH " << m << "\n";

    bool pass = dec_match == n && cos_min >= 0.999;
    std::cout << (pass ? "PARITY PASS" : "PARITY FAIL") << "\n";
    return pass ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "BENCH ERROR: " << e.what() << "\n";
    return 2;
  }
}
