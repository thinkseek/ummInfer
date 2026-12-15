// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA host tests for W130-2:
//   * MinicpmoTokenizer tokenizer.json loader (UTF-8/CJK BPE merges as
//     [left,right] pairs + added_tokens), with merges.txt fallback.
//   * DuplexStateMachine listen -> speak -> barge-in rollback transitions.
//   * Voice text validation and prompt fixture codec round-trip.
#include "minicpmo_duplex.hpp"
#include "minicpmo_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

using namespace umminfer::minicpmo;
using json = nlohmann::json;
namespace fs = std::filesystem;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                           \
  do {                                                                        \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);            \
    }                                                                        \
  } while (0)

static std::string cp_to_utf8(uint32_t cp) {
  std::string out;
  if (cp < 0x80) out.push_back(static_cast<char>(cp));
  else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
  return out;
}

// Exact GPT-2 byte_to_unicode table used by Qwen2BpeCore.
static std::map<unsigned char, uint32_t> byte_map() {
  std::vector<int> bs;
  for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
  for (int c = 0xa1; c <= 0xac; ++c) bs.push_back(c);
  for (int c = 0xae; c <= 0xff; ++c) bs.push_back(c);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  }
  std::map<unsigned char, uint32_t> m;
  for (size_t i = 0; i < bs.size(); ++i) m[static_cast<unsigned char>(bs[i])] = cs[i];
  return m;
}

static void write_file(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f << s;
}

int main() {
  const fs::path root =
      fs::temp_directory_path() / ("w130_2_duplex_test_" +
                                   std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);

  // ---- tokenizer.json loader with a CJK merge chain -----------------------
  {
    const auto b2u = byte_map();
    // "中" = E4 B8 AD.
    const std::string zhong = "\xE4\xB8\xAD";
    std::vector<std::string> sym;
    for (unsigned char b : zhong) sym.push_back(cp_to_utf8(b2u.at(b)));
    const std::string m01 = sym[0] + sym[1];
    const std::string full = sym[0] + sym[1] + sym[2];

    json vocab = json::object();
    vocab[sym[0]] = 0;
    vocab[sym[1]] = 1;
    vocab[sym[2]] = 2;
    vocab[m01] = 3;
    vocab[full] = 4;
    vocab["a"] = 5;
    vocab["b"] = 6;
    vocab["ab"] = 7;

    json tj;
    tj["model"] = {{"type", "BPE"},
                   {"vocab", vocab},
                   {"merges", json::array({json::array({sym[0], sym[1]}),
                                           json::array({m01, sym[2]}),
                                           json::array({"a", "b"})})}};
    tj["added_tokens"] = json::array(
        {{{"id", 151999}, {"content", "<|tts_test|>"}, {"special", true}}});

    const fs::path fast = root / "fast";
    fs::create_directories(fast);
    write_file(fast / "tokenizer.json", tj.dump());

    std::string err;
    auto tok = MinicpmoTokenizer::load(fast.string(), &err);
    CHECK(tok != nullptr);
    if (!tok) std::printf("load error: %s\n", err.c_str());
    if (tok) {
      CHECK(tok->loaded_from_tokenizer_json());
      CHECK(tok->vocab_size() == 9);  // 8 vocab + 1 added special
      const std::vector<int> zids = tok->encode(zhong);
      CHECK(zids.size() == 1);
      CHECK(zids.empty() || zids[0] == 4);
      const std::vector<int> abids = tok->encode("ab");
      CHECK(abids.size() == 1 && abids[0] == 7);
      const std::vector<int> sp = tok->encode("<|tts_test|>");
      CHECK(sp.size() == 1 && sp[0] == 151999);
      CHECK(tok->id_of("<|tts_test|>") == 151999);
      // Mixed CJK + ASCII still round-trips through the same merges.
      const std::vector<int> mixed = tok->encode("中ab");
      CHECK(mixed.size() == 2);
      CHECK(mixed.empty() || mixed[0] == 4);
    }

    // ---- merges.txt fallback (same merge table) --------------------------
    const fs::path slow = root / "slow";
    fs::create_directories(slow);
    write_file(slow / "vocab.json", vocab.dump());
    std::string merges;
    merges += sym[0] + " " + sym[1] + "\n";
    merges += m01 + " " + sym[2] + "\n";
    merges += "a b\n";
    write_file(slow / "merges.txt", merges);
    json cfg = {{"added_tokens_decoder",
                 {{"151999", {{"content", "<|tts_test|>"}}}}}};
    write_file(slow / "tokenizer_config.json", cfg.dump());
    auto tok2 = MinicpmoTokenizer::load(slow.string());
    CHECK(tok2 != nullptr);
    if (tok2) {
      CHECK(!tok2->loaded_from_tokenizer_json());
      CHECK(tok2->encode(zhong) == std::vector<int>{4});
      CHECK(tok2->encode("ab") == std::vector<int>{7});
    }

    // ---- missing model dir fails cleanly ---------------------------------
    std::string err3;
    CHECK(MinicpmoTokenizer::load((root / "nope").string(), &err3) == nullptr);
    CHECK(!err3.empty());
  }

  // ---- duplex state machine ----------------------------------------------
  {
    DuplexStateMachine sm;
    CHECK(sm.phase() == DuplexPhase::kListening);
    CHECK(sm.audio_chunks() == 0 && sm.audio_tokens() == 0);
    sm.note_audio_chunk(20);
    sm.note_audio_chunk(20);
    CHECK(sm.audio_chunks() == 2);
    CHECK(sm.audio_tokens() == 40);

    bool threw = false;
    try { sm.barge_in(); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);  // cannot barge in while listening

    sm.begin_speaking(1234);
    CHECK(sm.phase() == DuplexPhase::kSpeaking);
    CHECK(sm.rollback_kv_len() == 1234);
    threw = false;
    try { sm.begin_speaking(1); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);

    const int keep = sm.barge_in();
    CHECK(keep == 1234);  // exact rollback boundary
    CHECK(sm.phase() == DuplexPhase::kListening);

    // Natural completion commits the longer KV.
    sm.begin_speaking(1234);
    sm.finish_speaking(1300);
    CHECK(sm.phase() == DuplexPhase::kListening);
    CHECK(sm.rollback_kv_len() == 1300);
    sm.begin_speaking(1300);
    threw = false;
    try { sm.finish_speaking(100); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  // ---- voice text validation ---------------------------------------------
  {
    CHECK(validate_voice_text("  你好，世界  ") == "你好，世界");
    CHECK(validate_voice_text("Hello world") == "Hello world");
    bool threw = false;
    try { validate_voice_text("   \n\t "); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try { validate_voice_text(""); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try { validate_voice_text("\xFF\xFE"); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try { validate_voice_text("\xE4\xB8"); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try { validate_voice_text("abcdef", 3); } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    // A valid CJK string under a tight but sufficient cap passes.
    CHECK(validate_voice_text("中文", 6) == "中文");
  }

  // ---- prompt fixture round-trip -----------------------------------------
  {
    VoicePrompt p;
    p.prompt_tokens = {10, 20, 30, 40};
    p.prompt_mel.assign(static_cast<size_t>(4) * 2 * kFlowMelBins, 0.25f);
    for (int i = 0; i < 192; ++i) p.spk192[i] = 0.01f * i;
    CHECK(p.valid());
    const fs::path pf = root / "prompt.bin";
    write_voice_prompt_fixture(pf.string(), p);
    VoicePrompt q = read_voice_prompt_fixture(pf.string());
    CHECK(q.prompt_tokens == p.prompt_tokens);
    CHECK(q.prompt_mel.size() == p.prompt_mel.size());
    CHECK(q.prompt_mel[123] == p.prompt_mel[123]);
    CHECK(q.spk192[191] == p.spk192[191]);

    VoicePrompt bad;
    bad.prompt_tokens = {6561};  // EOS is not a valid prompt code
    bad.prompt_mel.assign(2 * kFlowMelBins, 0.0f);
    CHECK(!bad.valid());
    VoicePrompt bad2;
    bad2.prompt_tokens = {1, 2};
    bad2.prompt_mel.assign(2 * kFlowMelBins, 0.0f);  // wants 4 frames
    CHECK(!bad2.valid());

    bool threw = false;
    try { read_voice_prompt_fixture(root / "missing.bin"); }
    catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
  }

  fs::remove_all(root);
  std::printf("duplex host checks: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
