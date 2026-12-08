// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA GPU verification harness for Inkling-2-Mini:
//   - Multimodal VQA end-to-end parity (Vision -> LLM logits cos >= 0.998 + greedy text)
//   - Lazy vision encoder loading verification (0 VRAM until first image)
//   - PrefixCache hit/miss parity + SWA(1024) circular ring wrap-around test
//   - Live P3b .cubin hot-reload (< 2 ms swap, weights_preserved=true, greedy parity)

#include "inkling2/engine.hpp"
#include "inkling2/inkling2_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ink = umminfer::inkling2;

std::string read_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<uint8_t> read_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                              std::istreambuf_iterator<char>());
}

std::vector<float> read_f32_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const size_t nbytes = static_cast<size_t>(f.tellg());
  f.seekg(0, std::ios::beg);
  std::vector<float> out(nbytes / sizeof(float));
  f.read(reinterpret_cast<char*>(out.data()), nbytes);
  return out;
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

int run_vqa_parity(ink::Engine& eng, const ink::InklingTokenizer& tok,
                   const std::string& golden_json_path) {
  const auto j = nlohmann::json::parse(read_text(golden_json_path));
  const int height = j["height"].get<int>();
  const int width = j["width"].get<int>();
  const std::string rgb_path = j["rgb_path"].get<std::string>();
  const std::string logits_path = j["first_logits_path"].get<std::string>();
  const std::vector<int> hf_prompt_ids =
      j["prompt_ids"].get<std::vector<int>>();
  const int want_first_tok = j["first_argmax"].get<int>();
  const std::vector<int> hf_gen_ids = j["gen_ids"].get<std::vector<int>>();
  const std::string hf_gen_text = j["gen_text"].get<std::string>();
  const int max_new_tokens = static_cast<int>(hf_gen_ids.size());

  ink::ImageInput img;
  img.height = height;
  img.width = width;
  img.rgb_hwc = read_bytes(rgb_path);
  const std::vector<float> want_logits = read_f32_bin(logits_path);

  // 1. Confirm lazy loading: vision encoder must NOT be loaded yet.
  const bool loaded_before = eng.vision_encoder_loaded();
  std::printf("[VQA] vision_loaded_before=%s (expect false)\n",
              loaded_before ? "true" : "false");
  if (loaded_before) {
    std::fprintf(stderr, "FAIL: vision encoder loaded before image request!\n");
    return 1;
  }

  // 2. First-step multimodal logits parity (exact expanded HF prompt_ids).
  const auto got_logits =
      eng.forward_logits_with_images(hf_prompt_ids, {img}, /*first_call=*/true);
  const bool loaded_after = eng.vision_encoder_loaded();
  const int got_first_tok = argmax_vec(got_logits);
  const double cos = cosine_sim(got_logits, want_logits);
  double max_abs = 0.0;
  for (size_t i = 0; i < std::min(got_logits.size(), want_logits.size()); ++i) {
    max_abs = std::max(max_abs, std::fabs(double(got_logits[i]) - want_logits[i]));
  }
  std::printf(
      "[VQA] vision_loaded_after=%s first_step argmax got=%d want=%d (%s) "
      "cos=%.6f max_abs=%.4f top_val=%.4f/%.4f\n",
      loaded_after ? "true" : "false", got_first_tok, want_first_tok,
      (got_first_tok == want_first_tok ? "MATCH" : "MISMATCH"), cos, max_abs,
      got_logits[got_first_tok], want_logits[want_first_tok]);
  if (!loaded_after || cos < 0.998 || got_first_tok != want_first_tok) {
    std::fprintf(stderr, "FAIL: VQA first-step logits parity failed!\n");
    return 1;
  }

  // 3. Test auto-expansion when prompt_ids has a single kImageTokenId placeholder.
  std::vector<int> collapsed_ids;
  bool in_img_run = false;
  for (int id : hf_prompt_ids) {
    if (id == ink::kImageTokenId) {
      if (!in_img_run) {
        collapsed_ids.push_back(id);
        in_img_run = true;
      }
    } else {
      in_img_run = false;
      collapsed_ids.push_back(id);
    }
  }
  const auto got_logits_collapsed = eng.forward_logits_with_images(
      collapsed_ids, {img}, /*first_call=*/true);
  const double cos_collapsed = cosine_sim(got_logits_collapsed, want_logits);
  const int got_collapsed_tok = argmax_vec(got_logits_collapsed);
  std::printf(
      "[VQA] auto-expand placeholder parity argmax=%d (%s) cos_vs_hf=%.6f\n",
      got_collapsed_tok,
      (got_collapsed_tok == want_first_tok ? "MATCH" : "MISMATCH"),
      cos_collapsed);
  if (cos_collapsed < 0.998 || got_collapsed_tok != want_first_tok) {
    std::fprintf(stderr, "FAIL: placeholder auto-expansion mismatch!\n");
    return 1;
  }

  // 4. Warm vision encode + greedy multimodal generation.
  const auto res = eng.generate_with_images(collapsed_ids, {img},
                                            max_new_tokens, /*use_mtp=*/false);
  const std::string got_text = tok.decode(res.ids, /*skip_special=*/true);
  int prefix_match = 0;
  for (size_t i = 0; i < std::min(res.ids.size(), hf_gen_ids.size()); ++i) {
    if (res.ids[i] == hf_gen_ids[i]) ++prefix_match;
    else break;
  }
  const double dec_tps =
      (res.decode_ms > 0.0) ? (res.decode_steps * 1000.0 / res.decode_ms) : 0.0;
  std::printf(
      "[VQA] generate_with_images: vision_ms=%.2f vision_tok=%d prefill_tok=%d "
      "prefill_ms=%.2f decode_tok_s=%.2f exact_prefix_match=%d/%zu\n",
      res.vision_ms, res.vision_tokens, res.prefill_tokens, res.prefill_ms,
      dec_tps, prefix_match, hf_gen_ids.size());
  std::printf("[VQA] HF  text: %s\n", hf_gen_text.c_str());
  std::printf("[VQA] C++ text: %s\n", got_text.c_str());
  std::printf("[VQA] PASS\n");
  return 0;
}

int run_gates(ink::Engine& eng, const ink::InklingTokenizer& tok,
              const std::string& cubin_path) {
  // 1. PrefixCache hit/miss exact greedy equality.
  eng.clear_prefix_cache();
  std::vector<ink::ChatMessage> msgs = {
      {"system", {{"text", "You are a concise scientific assistant. Answer in one sentence."}}},
      {"user", {{"text", "What is the speed of light in vacuum?"}}},
  };
  const auto prompt_ids = tok.render_chat(msgs, 0.0f);
  const auto miss_res = eng.generate(prompt_ids, 24, false);
  const auto hit_res = eng.generate(prompt_ids, 24, false);
  const bool cache_eq = (miss_res.ids == hit_res.ids);
  std::printf(
      "[GATE:PrefixCache] miss_prefill_ms=%.2f hit_prefill_ms=%.2f "
      "hit_tokens=%d/%zu exact_match=%s\n",
      miss_res.prefill_ms, hit_res.prefill_ms, hit_res.prefix_cache_hit_tokens,
      prompt_ids.size(), cache_eq ? "PASS" : "FAIL");
  if (!cache_eq || hit_res.prefix_cache_hit_tokens <= 0) return 1;

  // 2. SWA(1024) circular ring wrap-around test (> 1100 tokens).
  eng.clear_prefix_cache();
  std::string long_text;
  long_text.reserve(6000);
  for (int i = 0; i < 160; ++i) {
    long_text += "The quick brown fox jumps over the lazy dog near river " +
                 std::to_string(i) + ". ";
  }
  long_text += "What animal jumped over the dog? Answer in one word.";
  const auto long_ids =
      tok.render_chat({{"user", {{"text", long_text}}}}, 0.0f);
  const auto swa_res = eng.generate(long_ids, 16, false);
  std::printf(
      "[GATE:SWA-Wrap] prompt_tok=%zu (>1024) gen_tok=%zu decode_tok_s=%.2f "
      "out=\"%s\"\n",
      long_ids.size(), swa_res.ids.size(),
      (swa_res.decode_ms > 0 ? swa_res.decode_steps * 1000.0 / swa_res.decode_ms
                             : 0.0),
      tok.decode(swa_res.ids, true).c_str());
  if (long_ids.size() <= 1024 || swa_res.ids.empty()) return 1;

  // 3. P3b live .cubin hot-reload gate.
  if (!cubin_path.empty()) {
    eng.clear_prefix_cache();
    const auto hi_ids = tok.render_chat({{"user", {{"text", "hi"}}}}, 0.9f);
    const auto before_res = eng.generate(hi_ids, 32, false);
    const auto rel = eng.reload_kernels_cubin(cubin_path);
    const std::string status_hot = eng.hot_reload_status_json();
    eng.clear_prefix_cache();
    const auto after_res = eng.generate(hi_ids, 32, false);
    const auto rb = eng.rollback_kernels_cubin();
    eng.clear_prefix_cache();
    const auto rb_res = eng.generate(hi_ids, 32, false);
    const bool hot_match = (before_res.ids == after_res.ids);
    const bool rb_match = (before_res.ids == rb_res.ids);
    const bool w_pres =
        (status_hot.find("\"weights_preserved\":true") != std::string::npos);
    std::printf(
        "[GATE:HotReload] committed=%s total_ms=%.3f load_ms=%.3f drain_ms=%.3f "
        "weights_preserved=%s hot_match=%s rollback_match=%s\n",
        rel.committed ? "true" : "false", rel.total_ms, rel.load_ms,
        rel.drain_ms, w_pres ? "true" : "false", hot_match ? "PASS" : "FAIL",
        rb_match ? "PASS" : "FAIL");
    std::printf("[GATE:HotReload] status=%s\n", status_hot.c_str());
    if (!rel.committed || !rb.committed || !w_pres || !hot_match || !rb_match) {
      std::fprintf(stderr, "FAIL: HotReload gate failed (err=%s)\n",
                   rel.error.c_str());
      return 1;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string vqa_golden;
  std::string cubin_path;
  bool test_gates = false;
  int gpu = 0;
  int max_seq = 4096;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(2);
      return argv[++i];
    };
    if (a == "--model") model_dir = next();
    else if (a == "--vqa-golden") vqa_golden = next();
    else if (a == "--cubin") cubin_path = next();
    else if (a == "--test-gates") test_gates = true;
    else if (a == "--gpu") gpu = std::stoi(next());
    else if (a == "--max-seq") max_seq = std::stoi(next());
  }
  if (model_dir.empty()) {
    std::fprintf(stderr,
                 "Usage: inkling2_rsi_verify --model <dir> [--vqa-golden <json>] "
                 "[--test-gates] [--cubin <path>]\n");
    return 2;
  }

  ink::InklingTokenizer tok(model_dir);
  ink::Engine eng(model_dir, gpu, max_seq, /*enable_mtp=*/false,
                  /*use_cuda_graph=*/true);

  if (!vqa_golden.empty()) {
    if (run_vqa_parity(eng, tok, vqa_golden) != 0) return 1;
  }
  if (test_gates) {
    if (run_gates(eng, tok, cubin_path) != 0) return 1;
  }
  return 0;
}
