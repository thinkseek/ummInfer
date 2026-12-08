// SPDX-License-Identifier: Apache-2.0
// Host tests that need no model download: NVFP4/MXFP8 dequant against golden
// values produced by the transformers conversion op, plus a synthetic
// tiktoken fixture exercising the regex splitter and BPE loop.
#include "inkling2/bf16.hpp"
#include "inkling2/inkling_quant.hpp"
#include "inkling2/inkling2_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {
namespace ink = umminfer::inkling2;

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Mirrors Python base64 for the tiny fixture writer.
std::string b64(const std::string& in) {
  static const char* a =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  int val = 0, bits = 0;
  for (unsigned char c : in) {
    val = (val << 8) | c;
    bits += 8;
    while (bits >= 6) {
      bits -= 6;
      out.push_back(a[(val >> bits) & 0x3f]);
    }
  }
  if (bits) out.push_back(a[(val << (6 - bits)) & 0x3f]);
  return out;
}

void test_quant_golden(const std::string& golden_path) {
  const auto j = nlohmann::json::parse(read_file(golden_path));
  // NVFP4: expert 0, row 0, first 32 codes.
  std::vector<uint8_t> packed = j["nvfp4_packed_u8"].get<std::vector<uint8_t>>();
  std::vector<uint8_t> scales =
      j["nvfp4_scale_e4m3_bytes"].get<std::vector<uint8_t>>();
  const float amax = j["nvfp4_amax"][0].get<float>();
  const float denom = j["nvfp4_denom"][0].get<float>();
  std::vector<float> expected_nv = j["nvfp4_expected"].get<std::vector<float>>();
  const float outer = amax / denom;
  float got[32];
  ink::dequant_nvfp4_block16(packed.data(), scales[0], outer, got);
  ink::dequant_nvfp4_block16(packed.data() + 8, scales[1], outer, got + 16);
  for (int i = 0; i < 32; ++i) {
    const float rounded = ink::Bf16(got[i]).to_float();
    assert(std::fabs(rounded - expected_nv[i]) <= 1e-6f);
  }

  // MXFP8: one 32-element block.
  std::vector<uint8_t> w8 = j["mxfp8_e4m3_bytes"].get<std::vector<uint8_t>>();
  const uint8_t ue8m0 = j["mxfp8_scale_ue8m0_bytes"][0].get<uint8_t>();
  std::vector<float> expected_mx = j["mxfp8_expected"].get<std::vector<float>>();
  float got_mx[32];
  ink::dequant_mxfp8_block32(w8.data(), ue8m0, got_mx);
  for (int i = 0; i < 32; ++i) {
    const float rounded = ink::Bf16(got_mx[i]).to_float();
    assert(std::fabs(rounded - expected_mx[i]) <= 1e-6f);
  }
  std::printf("quant golden: 32 NVFP4 + 32 MXFP8 values exact\n");
}

void test_synthetic_tokenizer() {
  // Build a tiktoken file whose ranks cover every byte plus a few merges:
  //   "ab" -> 256, "abc" -> 257, " hi" -> 258
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "inkling2_tok_fixture";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "tiktoken");
  std::ofstream m(dir / "tiktoken" / "tokenizer.model", std::ios::binary);
  assert(m);
  for (int b = 0; b < 256; ++b) {
    std::string one(1, static_cast<char>(b));
    m << b64(one) << ' ' << b << '\n';
  }
  m << b64("ab") << " 256\n";
  m << b64("abc") << " 257\n";
  m << b64(" hi") << " 258\n";
  // Specials live at 199998+ in the real tokenizer; add one literal.
  m << b64("<|endoftext|>") << " 199999\n";
  m.close();
  std::ofstream tj(dir / "tokenizer.json", std::ios::binary);
  tj << "{}";
  tj.close();

  ink::InklingTokenizer tok(dir.string());
  // BPE: "abc" merges ab(256)+c(99) then abc(257); lower rank id wins, and
  // 257 < (256,99) pair ranks, so the result is exactly [257].
  const auto abc = tok.encode("abc");
  assert((abc == std::vector<int>{257}));
  // Regex splits digits into groups of 3; no merges -> raw byte ranks.
  const auto nums = tok.encode("12345");
  assert((nums == std::vector<int>{'1', '2', '3', '4', '5'}));
  // Leading-space punct/word chunk: " hi" is one pretoken and rank 258.
  const auto hi = tok.encode(" hi");
  assert((hi == std::vector<int>{258}));
  // Special literal recognized inside text.
  const auto spec = tok.encode("x<|endoftext|>y");
  assert(spec.size() == 3 && spec[1] == 199999);
  assert(tok.eos_id() == 200006);  // absent in fixture -> default retained
  std::printf("synthetic tokenizer: BPE, regex, specials pass\n");
}

}  // namespace

int main() {
  const char* golden = std::getenv("INKLING2_GOLDEN");
  std::string golden_path =
      golden ? golden
#ifdef INKLING2_GOLDEN_DIR
             : std::string(INKLING2_GOLDEN_DIR) + "/quant_golden.json";
#else
             : "native/inkling2_tests/golden/quant_golden.json";
#endif
  if (std::filesystem::exists(golden_path)) {
    test_quant_golden(golden_path);
  } else {
    std::printf("quant golden: skipped (%s missing)\n", golden_path.c_str());
  }
  test_synthetic_tokenizer();
  std::printf("all host tests passed\n");
  return 0;
}
