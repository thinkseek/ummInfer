// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA CLI for Inkling-2-Mini: interactive prompt generation,
// golden-logit parity verification, and single-stream SM90 benchmarking.
#include "inkling2/engine.hpp"
#include "inkling2/inkling2_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace ink = umminfer::inkling2;

std::string read_file_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

int argmax_vec(const std::vector<float>& v) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(v.size()); ++i) {
    if (v[i] > v[best]) best = i;
  }
  return best;
}

void usage() {
  std::printf(
      "Usage: umm-inkling2-native --model <dir> [options]\n"
      "  --prompt <text>         User prompt (chat-formatted)\n"
      "  --system <text>         Optional system prompt\n"
      "  --max-tokens <N>        Max new tokens (default 64)\n"
      "  --effort <F>            Reasoning effort (default 0.9)\n"
      "  --gpu <id>              CUDA device index (default 0)\n"
      "  --tp-gpus <csv>         Full-model NVSwitch TP=2/4 GPU list (e.g. 0,1,2,3)\n"
      "  --max-seq <N>           KV cache capacity (default 4096)\n"
      "  --mtp                   Enable 3-layer Markov MTP speculative decode\n"
      "  --no-graph              Disable CUDA Graph for m=1 decode\n"
      "  --warmup <N>            Warmup runs before timing (default 0)\n"
      "  --parity-golden <json>  Verify step-by-step logits against golden JSON\n");
}

int run_parity(ink::Engine& eng, const std::string& golden_path) {
  const auto j = nlohmann::json::parse(read_file_text(golden_path));
  const std::vector<int> prompt = j["prompt_ids"].get<std::vector<int>>();
  const auto& steps = j["steps"];
  int failures = 0;
  double min_cos = 1.0;

  for (size_t s = 0; s < steps.size(); ++s) {
    const auto& st = steps[s];
    const std::string kind = st["kind"].get<std::string>();
    const int want_tok = st["argmax"].get<int>();
    std::vector<int> in_ids;
    if (s == 0) {
      in_ids = prompt;
    } else {
      in_ids = {steps[s - 1]["argmax"].get<int>()};
    }
    const auto got = eng.forward_logits(in_ids, /*first_call=*/(s == 0));
    const int got_tok = argmax_vec(got);

    if (st.contains("logits")) {
      const std::vector<float> want = st["logits"].get<std::vector<float>>();
      const double cos = cosine_sim(got, want);
      min_cos = std::min(min_cos, cos);
      double max_abs = 0.0;
      for (size_t i = 0; i < want.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(want[i])));
      }
      const bool ok = (cos >= 0.999) && (got_tok == want_tok);
      std::printf(
          "step %zu (%s): argmax got=%d want=%d (%s) cos=%.6f max_abs=%.4f "
          "top_val=%.4f/%.4f\n",
          s, kind.c_str(), got_tok, want_tok,
          (got_tok == want_tok ? "MATCH" : "MISMATCH"), cos, max_abs,
          got[got_tok], want[want_tok]);
      if (!ok) ++failures;
    } else {
      // Slim golden: compare top_idx / top_val + argmax.
      const auto top_idx = st["top_idx"].get<std::vector<int>>();
      const auto top_val = st["top_val"].get<std::vector<float>>();
      std::vector<float> got_top(top_idx.size());
      for (size_t i = 0; i < top_idx.size(); ++i) got_top[i] = got[top_idx[i]];
      const double cos = cosine_sim(got_top, top_val);
      min_cos = std::min(min_cos, cos);
      const bool ok = (cos >= 0.999) && (got_tok == want_tok);
      std::printf(
          "step %zu (%s): argmax got=%d want=%d (%s) top40_cos=%.6f "
          "top_val=%.4f/%.4f\n",
          s, kind.c_str(), got_tok, want_tok,
          (got_tok == want_tok ? "MATCH" : "MISMATCH"), cos, got[got_tok],
          top_val[0]);
      if (!ok) ++failures;
    }
  }
  std::printf("PARITY SUMMARY: steps=%zu min_cos=%.6f failures=%d -> %s\n",
              steps.size(), min_cos, failures,
              (failures == 0 ? "PASS" : "FAIL"));
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string prompt = "hi";
  std::string system_prompt;
  std::string parity_golden;
  std::string tp_gpus_csv;
  int max_tokens = 64;
  float effort = 0.9f;
  int gpu = 0;
  int max_seq = 4096;
  bool use_mtp = false;
  bool use_graph = true;
  int warmup = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") model_dir = next();
    else if (arg == "--prompt") prompt = next();
    else if (arg == "--system") system_prompt = next();
    else if (arg == "--max-tokens") max_tokens = std::stoi(next());
    else if (arg == "--effort") effort = std::stof(next());
    else if (arg == "--gpu") gpu = std::stoi(next());
    else if (arg == "--tp-gpus") tp_gpus_csv = next();
    else if (arg == "--max-seq") max_seq = std::stoi(next());
    else if (arg == "--mtp") use_mtp = true;
    else if (arg == "--no-graph") use_graph = false;
    else if (arg == "--warmup") warmup = std::stoi(next());
    else if (arg == "--parity-golden") parity_golden = next();
    else if (arg == "-h" || arg == "--help") {
      usage();
      return 0;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
      usage();
      return 2;
    }
  }

  if (model_dir.empty()) {
    usage();
    return 2;
  }

  ink::InklingTokenizer tok(model_dir);
  std::vector<int> tp_gpus;
  if (!tp_gpus_csv.empty()) {
    std::stringstream ss(tp_gpus_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) tp_gpus.push_back(std::stoi(item));
    }
  } else {
    tp_gpus.push_back(gpu);
  }
  ink::Engine eng(model_dir, tp_gpus, max_seq, /*enable_mtp=*/use_mtp,
                  /*use_cuda_graph=*/use_graph);
  std::printf(
      "loaded model in %.1f ms (peak VRAM %.2f GiB, tp=%d, graph=%s, mtp=%s)\n",
      eng.load_ms(),
      static_cast<double>(eng.peak_bytes()) / (1024.0 * 1024.0 * 1024.0),
      eng.full_tp_world_size(), use_graph ? "on" : "off",
      use_mtp ? "on" : "off");

  if (!parity_golden.empty()) {
    return run_parity(eng, parity_golden);
  }

  std::vector<ink::ChatMessage> msgs;
  if (!system_prompt.empty()) {
    msgs.push_back({"system", {{"text", system_prompt}}});
  }
  msgs.push_back({"user", {{"text", prompt}}});
  const std::vector<int> prompt_ids = tok.render_chat(msgs, effort);

  for (int w = 0; w < warmup; ++w) {
    (void)eng.generate(prompt_ids, std::min(max_tokens, 16), use_mtp);
  }

  const auto res = eng.generate(prompt_ids, max_tokens, use_mtp);
  const double ms_per_tok =
      (res.decode_steps > 0) ? (res.decode_ms / res.decode_steps) : 0.0;
  const double tok_per_sec =
      (res.decode_ms > 0.0) ? (res.decode_steps * 1000.0 / res.decode_ms) : 0.0;
  const double peak_gib =
      static_cast<double>(res.peak_bytes) / (1024.0 * 1024.0 * 1024.0);

  std::printf(
      "BENCH: prompt_tok=%d gen_tok=%zu decode_steps=%d load_ms=%.1f "
      "prefill_ms=%.2f decode_ms=%.2f ms_per_tok=%.3f decode_tok_s=%.2f "
      "peak_vram_gib=%.2f",
      res.prefill_tokens, res.ids.size(), res.decode_steps, res.load_ms,
      res.prefill_ms, res.decode_ms, ms_per_tok, tok_per_sec, peak_gib);
  if (use_mtp && res.mtp_rounds > 0) {
    const double avg_commit =
        static_cast<double>(res.mtp_accepted + res.mtp_rounds) / res.mtp_rounds;
    const double accept_rate =
        static_cast<double>(res.mtp_accepted) /
        (static_cast<double>(res.mtp_rounds) * ink::kMtpDraftTokens);
    std::printf(" mtp_rounds=%d mtp_accept_rate=%.3f mtp_avg_commit=%.2f",
                res.mtp_rounds, accept_rate, avg_commit);
    if (res.mtp_fallback_round != 0)
      std::printf(" mtp_fallback_round=%d", res.mtp_fallback_round);
  }
  std::printf("\n--- OUTPUT ---\n%s\n",
              tok.decode(res.ids, /*skip_special=*/false).c_str());
  return 0;
}
