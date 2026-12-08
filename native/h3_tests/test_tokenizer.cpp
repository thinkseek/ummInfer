// SPDX-License-Identifier: Apache-2.0
// Tokenizer parity against the HF reference. Skipped unless H3_MODEL_DIR is
// set, so the default host ctest stays hermetic. Golden ids were produced by
// AutoTokenizer(add_special_tokens=False).
#include "h3/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace umminfer::h3;

int main() {
  const char* root = std::getenv("H3_MODEL_DIR");
  if (!root) {
    std::printf("h3_tokenizer_test: skipped (H3_MODEL_DIR unset)\n");
    return 0;
  }
  H3Tokenizer tok(std::string(root) + "/tokenizer");

  struct Case {
    std::string prompt;
    std::vector<int> ids;
  };
  const std::vector<Case> cases = {
      {"a red apple on a wooden table, studio lighting",
       {64, 2518, 23268, 389, 264, 22360, 1965, 11, 14029, 17716}},
      {"一只戴墨镜的猫",
       {102292, 100469, 101241, 100811, 9370, 100472}},
      {"MiniMax H3 image generation test",
       {54213, 5974, 472, 18, 2168, 9471, 1273}},
  };
  for (const Case& c : cases) {
    const std::vector<int> got = tok.encode_prompt(c.prompt);
    if (got != c.ids) {
      std::fprintf(stderr, "tokenizer mismatch for: %s\n", c.prompt.c_str());
      return 1;
    }
  }
  std::printf("h3_tokenizer_test: ok (%zu cases)\n", cases.size());
  return 0;
}
