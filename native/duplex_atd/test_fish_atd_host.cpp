// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA host tests: config/calibration parsing, calibrated 128-mel
// numerical accuracy against the official Python reference dump, chunk
// framing, and exact decode-chain replay of all three golden JSONL fixtures.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "fish_atd_audio.hpp"
#include "fish_atd_engine.hpp"
#include "fish_atd_config.hpp"

#ifndef FISH_ATD_TESTDATA_DIR
#define FISH_ATD_TESTDATA_DIR "."
#endif

using namespace fish_atd;

namespace {
int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

std::string data_path(const std::string& name) {
  return std::string(FISH_ATD_TESTDATA_DIR) + "/" + name;
}

std::vector<float> read_f32(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  size_t bytes = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<float> v(bytes / sizeof(float));
  if (bytes) f.read(reinterpret_cast<char*>(v.data()),
                   static_cast<std::streamsize>(bytes));
  return v;
}

double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

void test_config() {
  FishAtdConfig c = FishAtdConfig::load(data_path("."));
  check(c.hidden == 2560 && c.n_layers == 32, "text dims");
  check(c.q_heads == 16 && c.kv_heads == 4 && c.head_dim == 256, "attn dims");
  check(c.rope_dim == 64 && c.rope_theta == 1e7, "partial rope");
  check(c.gdn_key_heads == 16 && c.gdn_value_heads == 32, "gdn heads");
  check(c.enc_d_model == 1280 && c.enc_layers == 32 && c.enc_heads == 20, "audio dims");
  check(c.audio_feat_len == 39, "300 mel -> 39 cnn frames");
  check(c.chunk_encoder_lo == 35 && c.chunk_encoder_hi == 39 && c.audio_slots == 4,
        "audio slice 35:39");
  check(c.turn_ids.size() == 8 && c.turn_ids[0] == 252230 && c.turn_ids[7] == 252229,
        "turn ids");
  check(c.playing_id == 252235 && c.idle_id == 252236 && c.turn_slot_id == 252237,
        "state ids");
  check(c.audio_start_id == 248070 && c.audio_end_id == 248071 &&
            c.audio_pad_id == 248076,
        "audio token ids");
  check(c.decode.theta == 0.6 && c.decode.theta_ev == 0.2 && c.decode.tol == 2,
        "aggregator defaults");
  check(c.decode.soft_reset_chunks == 906 && c.decode.hard_reset_chunks == 2000,
        "reset defaults");
  check(c.mel.n_mels == 128 && c.mel.floor == -6.558402478694916, "mel calibration");
  check(FishAtdConfig::feat_extract_len(300) == 39, "feat len 300");
  check(FishAtdConfig::feat_extract_len(100) == 13, "feat len 100");
  check(FishAtdConfig::feat_extract_len(0) == 0, "feat len 0 floor division");
}

void test_mel() {
  auto pcm = read_f32(data_path("pcm0_5360.f32"));
  check(pcm.size() == 5360, "pcm golden length");
  MelFrontend mel;
  mel.append(pcm.data(), static_cast<int>(pcm.size()));
  check(mel.frames_final() == 32, "5360 samples -> 32 frames");
  check(mel.samples_seen() == 5360, "samples seen");

  std::vector<float> win;
  bool ok = mel.history_window(0, 300, 0, win);
  check(ok && win.size() == 300 * 128, "history window shape");

  auto golden = read_f32(data_path("mel0_real32_f32.bin"));
  check(golden.size() == 32 * 128, "mel golden length");
  std::vector<float> real(32 * 128);
  for (int t = 0; t < 32; ++t)
    for (int m = 0; m < 128; ++m)
      real[t * 128 + m] = win[(268 + t) * 128 + m];
  double dnorm = max_abs(real, golden);
  std::cout << "  mel normalized max abs diff = " << dnorm << "\n";
  check(dnorm < 2e-3, "normalized mel matches Python reference");

  auto raw_golden = read_f32(data_path("mel0_raw32_f32.bin"));
  std::vector<float> raw;
  mel.raw_log10(0, 32, raw);
  double draw = max_abs(raw, raw_golden);
  std::cout << "  mel raw log10 max abs diff = " << draw << "\n";
  check(draw < 1e-3, "raw log10 mel matches Python reference");

  // Left padding must be exactly zero for the first chunk window.
  bool zero_pad = true;
  for (int t = 0; t < 268; ++t)
    for (int m = 0; m < 128; ++m)
      if (win[t * 128 + m] != 0.0f) zero_pad = false;
  check(zero_pad, "first window left zero-padded");
}

void test_framing() {
  check(frames_available(399) == 0, "399 samples no frame");
  check(frames_available(400) == 1, "400 samples one frame");
  check(frames_available(5360) == 32, "5360 -> 32");
  check(chunk_available_at_samples(0) == 5360, "chunk0 needs 5360");
  check(chunk_available_at_samples(1) == 10480, "chunk1 needs 10480");
  check(chunk_available_at_samples(25) == 26 * 5120 + 240, "chunk25 boundary");

  // Incremental quickstart feeding for preroll=0.
  MelFrontend mel;
  std::vector<float> zeros(chunk_available_at_samples(0), 0.0f);
  mel.append(zeros.data(), (int)zeros.size());
  check(mel.frames_final() == 32, "incremental 0 frames");
  int fed = chunk_available_at_samples(0);
  for (int k = 1; k < 4; ++k) {
    int need = chunk_available_at_samples(k);
    std::vector<float> z(need - fed, 0.0f);
    mel.append(z.data(), (int)z.size());
    fed = need;
  }
  check(mel.frames_final() == 128, "four chunks -> 128 frames");
  check(mel.chunks_final() == 4, "four chunks final");

  // Reset clock clears frame state.
  mel.reset_clock();
  check(mel.frames_final() == 0 && mel.samples_seen() == 0, "clock reset");
}

struct Row {
  int chunk = 0, engine_chunk = 0, ctx_chunk = 0;
  std::string raw, agg, dec, ar, sr, reset;
  std::array<float, 8> probs{};
};

std::vector<Row> load_fixture(const std::string& name) {
  std::ifstream f(data_path(name));
  if (!f) throw std::runtime_error("cannot open " + name);
  std::vector<Row> rows;
  const auto& order = turn_token_order();
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    Json root = JsonParser::parse(line);
    Row row;
    row.chunk = root.at("chunk").as_int();
    row.engine_chunk = root.at("engine_chunk").as_int();
    row.ctx_chunk = root.at("ctx_chunk").as_int();
    row.raw = root.at("raw").as_str();
    row.agg = root.at("aggregated").as_str();
    row.dec = root.at("decoded").as_str();
    row.ar = root.at("aggregator_rule").type == Json::Type::Null
                 ? ""
                 : root.at("aggregator_rule").as_str();
    row.sr = root.at("state_machine_rule").type == Json::Type::Null
                 ? ""
                 : root.at("state_machine_rule").as_str();
    const Json& rr = root.at("reset_reason");
    row.reset = rr.type == Json::Type::Null ? "" : rr.as_str();
    const Json& probs = root.at("probs");
    for (int i = 0; i < 8; ++i)
      row.probs[i] = static_cast<float>(probs.at(order[i]).as_num());
    rows.push_back(row);
  }
  return rows;
}

void replay(const std::string& fixture, int seed_policy, int soft, int hard, int quiet,
            int expect_engine_offset, bool check_ctx) {
  auto rows = load_fixture(fixture);
  Aggregator agg;
  StateMachine sm;
  ResetPolicy pol(hard, soft, quiet, kBgSilent);
  pol.ctx_chunks = seed_policy;
  int n_no = 0;
  for (const Row& r : rows) {
    std::vector<float> probs(r.probs.begin(), r.probs.end());
    auto [agg_t, ar] = agg.step(r.raw, probs);
    auto [dec_t, sr] = sm.step(agg_t);
    n_no = (is_voice(dec_t) || dec_t == kEvTurnEnd) ? 0 : n_no + 1;
    ResetDue due;
    std::string reset_reason;
    if (pol.check_after_chunk(r.raw, !sm.turn, n_no, due)) {
      reset_reason = due.reason;
      pol.reset(&due.prefix);
      if (!sm.turn) {
        agg.reset();
        sm.reset();
      }
    }
    check(agg_t == r.agg, fixture + " chunk " + std::to_string(r.chunk) + " aggregated");
    check(dec_t == r.dec, fixture + " chunk " + std::to_string(r.chunk) + " decoded");
    check(ar == r.ar, fixture + " chunk " + std::to_string(r.chunk) + " agg rule");
    check(sr == r.sr, fixture + " chunk " + std::to_string(r.chunk) + " sm rule");
    check(reset_reason == r.reset, fixture + " chunk " + std::to_string(r.chunk) + " reset");
    check(r.engine_chunk == r.chunk + expect_engine_offset,
          fixture + " engine chunk offset at " + std::to_string(r.chunk));
    if (check_ctx) check(r.ctx_chunk >= 0, "ctx present");
  }
}

void test_fixtures() {
  replay("reference_chunks_preroll0.jsonl", 0, 906, 2000, 6, 0, false);
  replay("reference_chunks_preroll4.jsonl", 4, 906, 2000, 6, 4, false);
  // multiturn fixture was generated with small reset thresholds to exercise
  // quiet/hard resets; (soft=40, hard=50, quiet=6) reproduces every column.
  replay("reference_chunks_multiturn_reset.jsonl", 4, 40, 50, 6, 4, true);
}

void test_state_contracts() {
  // Eager -> confirmation window -> committed turn end.
  StateMachine sm(2, 6, 1);
  auto [t1, r1] = sm.step(kEvEager);
  check(t1 == kBgSilent && r1 == "orphan_eager_dropped", "orphan eager dropped without commit");

  sm.reset();
  sm.step(kEvTaken);
  auto [e, _] = sm.step(kEvEager);
  check(e == kEvEager, "eager arms pending in turn");
  auto [m, rm] = sm.step(kBgSilent);  // n_since_eager 1
  check(m == kBgSilent && rm.empty(), "first pending silent passes");
  sm.step(kBgSilent);  // n_since_eager 2
  auto [te, rte] = sm.step(kBgSilent);  // n_since_eager 3 -> commit
  check(te == kEvTurnEnd && rte == "eager_confirm_turn_end", "eager confirm commits");

  // Silence timeout commits after max_silent_chunks.
  StateMachine sm2(2, 6, 1);
  sm2.step(kEvTaken);
  std::string last;
  for (int i = 0; i < 6; ++i) {
    auto [t, rule] = sm2.step(kBgSilent);
    last = t;
    if (!rule.empty()) {
      check(rule == "silence_timeout_turn_end" && t == kEvTurnEnd, "silence timeout rule");
      break;
    }
  }

  // ResetPolicy hard: keep soft above the loop so only the hard limit fires.
  ResetPolicy pol(10, 100, 3, kBgSilent);
  ResetDue due;
  bool fired = false;
  for (int i = 0; i < 10; ++i) {
    if (pol.check_after_chunk(kBgSilent, true, 4, due)) fired = true;
  }
  check(fired && due.reason == "hard", "hard reset at limit");
}

}  // namespace

int main() {
  try {
    test_config();
    test_mel();
    test_framing();
    test_state_contracts();
    test_fixtures();
  } catch (const std::exception& e) {
    std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
    return 2;
  }
  std::cout << "\n" << g_checks << " checks, " << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
