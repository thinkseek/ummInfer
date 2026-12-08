// SPDX-License-Identifier: Apache-2.0
#include "h3/engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

using namespace umminfer::h3;

int main(int argc, char** argv) {
  H3Params p;
  for (int i = 1; i < argc; ++i) {
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(name) + " needs a value");
      return argv[++i];
    };
    if (!std::strcmp(argv[i], "--model")) p.model_dir = need("--model");
    else if (!std::strcmp(argv[i], "--prompt")) p.prompt = need("--prompt");
    else if (!std::strcmp(argv[i], "--out")) p.out_path = need("--out");
    else if (!std::strcmp(argv[i], "--init-latent"))
      p.init_latent_npy = need("--init-latent");
    else if (!std::strcmp(argv[i], "--size")) {
      const std::string v = need("--size");
      const size_t x = v.find('x');
      if (x == std::string::npos) throw std::runtime_error("bad --size WxH");
      p.width = std::stoi(v.substr(0, x));
      p.height = std::stoi(v.substr(x + 1));
    }
    else if (!std::strcmp(argv[i], "--seed"))
      p.seed = std::stoull(need("--seed"));
    else if (!std::strcmp(argv[i], "--prec")) {
      const std::string v = need("--prec");
      if (v == "fp8") p.fp8 = true;
      else if (v == "bf16") p.fp8 = false;
      else throw std::runtime_error("--prec must be fp8 or bf16");
    }
    else if (!std::strcmp(argv[i], "--gpu")) p.gpu = std::stoi(need("--gpu"));
    else if (!std::strcmp(argv[i], "--text-encoder-gpu"))
      p.text_gpu = std::stoi(need("--text-encoder-gpu"));
    else if (!std::strcmp(argv[i], "--warmup"))
      p.warmup_runs = std::stoi(need("--warmup"));
    else
      throw std::runtime_error(std::string("unknown arg ") + argv[i]);
  }
  if (p.model_dir.empty() || p.prompt.empty() || p.out_path.empty()) {
    std::fprintf(stderr,
                 "usage: umm-h3-image-native --model DIR --prompt TEXT "
                 "--out PATH [--size 1024x1024] [--seed 42] [--prec bf16|fp8] "
                 "[--gpu 0] [--text-encoder-gpu 0] [--init-latent NPY] "
                 "[--warmup N]\n");
    return 2;
  }

  H3Timings tm;
  try {
    run_h3(p, &tm);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "h3 failed: %s\n", e.what());
    return 1;
  }
  std::printf(
      "timings ms: load=%ld encode=%ld denoise=%ld vae=%ld infer=%ld "
      "total=%ld\n",
      tm.load_ms, tm.encode_ms, tm.denoise_ms, tm.vae_ms,
      tm.encode_ms + tm.denoise_ms + tm.vae_ms, tm.total_ms);
  std::printf("peak_vram_mb=%zu\n", tm.peak_bytes >> 20);
  return 0;
}
