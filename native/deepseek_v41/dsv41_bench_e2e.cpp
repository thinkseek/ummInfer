// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA end-to-end correctness & single-stream latency benchmark for
// DeepSeek-V4.1-Flash-1214 (4xH20 TP=4 + 203GB Host Engram + 32L Vision ViT
// + CUDA Graph + DSpark k=5 Markov speculative decode).

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "dsv41_tokenizer.hpp"
#include "engine.hpp"

using namespace umminfer::deepseek_v41;

namespace {

std::vector<int> parse_gpu_csv(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

std::vector<int> to_int_vec(const std::vector<int32_t>& in) {
  return std::vector<int>(in.begin(), in.end());
}

std::vector<int32_t> to_i32_vec(const std::vector<int>& in) {
  return std::vector<int32_t>(in.begin(), in.end());
}

void print_vram(const std::vector<int>& gpus) {
  std::fprintf(stderr, "[dsv41-bench] GPU VRAM:\n");
  for (int g : gpus) {
    cudaSetDevice(g);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    double used_gb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    double tot_gb = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr, "  gpu=%d used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                 g, used_gb, tot_gb,
                 static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
  }
}

void print_gen_stats(const char* tag, const GenResult& r,
                     const Dsv41Tokenizer& tok) {
  const double decode_tok_s =
      (r.decode_ms > 0.0 && r.ids.size() > 1)
          ? (static_cast<double>(r.ids.size() - 1) * 1000.0 / r.decode_ms)
          : 0.0;
  const double e2e_ms = r.prefill_ms + r.decode_ms;
  const double e2e_tok_s =
      (e2e_ms > 0.0) ? (static_cast<double>(r.ids.size()) * 1000.0 / e2e_ms)
                     : 0.0;
  const double avg_al =
      (r.mtp_rounds > 0)
          ? (static_cast<double>(r.mtp_accepted + r.mtp_rounds) /
             static_cast<double>(r.mtp_rounds))
          : 1.0;
  const double ms_per_round =
      (r.mtp_rounds > 0) ? (r.decode_ms / static_cast<double>(r.mtp_rounds))
                         : (r.decode_steps > 0
                                ? r.decode_ms / static_cast<double>(r.decode_steps)
                                : 0.0);
  const std::string text = tok.decode(to_i32_vec(r.ids), /*skip_special=*/false);
  std::printf(
      "\n=== [%s] ===\n"
      "  prefill_tokens=%d prefill_ms=%.2f vision_ms=%.2f (vis_tok=%d)\n"
      "  generated=%zu decode_ms=%.2f decode_tok_s=%.2f e2e_tok_s=%.2f\n"
      "  mtp_rounds=%d mtp_accepted=%d avg_accept_len=%.2f ms_per_step=%.3f "
      "engram_h2d_ms=%.2f\n"
      "  output_preview:\n%s\n",
      tag, r.prefill_tokens, r.prefill_ms, r.vision_ms, r.vision_tokens,
      r.ids.size(), r.decode_ms, decode_tok_s, e2e_tok_s, r.mtp_rounds,
      r.mtp_accepted, avg_al, ms_per_round, r.engram_h2d_ms,
      text.substr(0, 600).c_str());
  std::fflush(stdout);
}

double gpu_used_gib(int g) {
  cudaSetDevice(g);
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1.0;
  return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

// Concise 1M-context sweep: cold prefill tok/s, needle recall, DSpark k=5
// decode tok/s, and partial-LCP prefix-hit TTFT + speedup. Emits one parseable
// [LONGCTX] line per length plus a recall summary.
void run_long_ctx_sweep(const Dsv41Tokenizer& tok, Engine& eng,
                         const std::vector<int>& gpus,
                         const Dsv41ChatOptions& copts) {
  const std::vector<int> lengths = {4096, 16384, 32768, 65536, 131072, 262144};
  const std::string filler =
      "The engineering log records each measured step, every kernel launch "
      "cost, and the exact tensor dimensions used by the model. ";
  const std::string needle =
      "CONTEXT NOTE: the vault access code is 73921. Remember these digits. ";
  const std::string question =
      "Question: What is the five-digit vault access code from the note? "
      "Reply with only the digits.";
  const std::vector<int32_t> fids = tok.encode(filler);
  const std::vector<int32_t> nids = tok.encode(needle);
  const std::vector<int32_t> qids = tok.encode(question);
  const std::vector<int32_t> alt_q =
      tok.encode("Question: Briefly summarize the engineering log in one line.");

  SamplingOptions greedy;  // temperature 0 => greedy

  int recall_pass = 0;
  for (int L : lengths) {
    // Calibrate filler repeats so the rendered prompt is close to L tokens.
    int repeats = std::max(
        1, (L - static_cast<int>(nids.size()) - static_cast<int>(qids.size()) - 64) /
               std::max(1, static_cast<int>(fids.size())));
    std::string content;
    content.reserve(static_cast<size_t>(repeats) * filler.size() * 2);
    for (int r = 0; r < repeats / 2; ++r) content += filler;
    content += needle;
    for (int r = 0; r < repeats - repeats / 2; ++r) content += filler;
    content += question;

    Dsv41ChatMessage msg;
    msg.role = "user";
    msg.content = content;
    std::vector<int> p1 = to_int_vec(tok.render_chat({msg}, copts));
    const int n = static_cast<int>(p1.size());

    eng.clear_prefix_cache();
    GenResult cold = eng.generate(p1, 48, /*use_dspark=*/true, nullptr, nullptr,
                                 greedy);
    const double cold_tps =
        cold.prefill_ms > 0.0
            ? static_cast<double>(cold.prefill_tokens) * 1000.0 / cold.prefill_ms
            : 0.0;
    const double dec_tps =
        (cold.decode_ms > 0.0 && cold.ids.size() > 1)
            ? static_cast<double>(cold.ids.size() - 1) * 1000.0 / cold.decode_ms
            : 0.0;
    const std::string out =
        tok.decode(to_i32_vec(cold.ids), /*skip_special=*/true);
    const bool recall = out.find("73921") != std::string::npos;
    if (recall) ++recall_pass;

    // Build P2 sharing exactly the first ~half of P1, then a fresh question.
    int lcp = std::min(n / 2, n - 1);
    if (lcp < 256) lcp = std::min(256, n);
    std::vector<int> p2(p1.begin(), p1.begin() + lcp);
    p2.insert(p2.end(), alt_q.begin(), alt_q.end());
    GenResult hit = eng.generate(p2, 16, /*use_dspark=*/true, nullptr, nullptr,
                                 greedy);
    const double speedup =
        hit.prefill_ms > 0.0 ? cold.prefill_ms / hit.prefill_ms : 0.0;
    const double vram = gpus.empty() ? -1.0 : gpu_used_gib(gpus[0]);

    std::printf(
        "[LONGCTX] target=%d actual=%d cold_prefill_tps=%.1f "
        "needle_recall=%d dspark_decode_tps=%.1f constructed_lcp=%d "
        "hit_restore=%d hit_ttft_ms=%.1f speedup=%.2fx vram_gpu0_gib=%.1f\n",
        L, n, cold_tps, recall ? 1 : 0, dec_tps, lcp,
        hit.prefix_cache_hit_tokens, hit.prefill_ms, speedup, vram);
    std::fflush(stdout);
  }
  std::printf("[LONGCTX] needle_recall_summary=%d/%zu peak_bytes=%.2fGiB\n",
              recall_pass, lengths.size(), eng.peak_bytes() / (1024.0 * 1024.0 * 1024.0));
  print_vram(gpus);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::vector<int> tp_gpus = {0, 1, 2, 3};
  int max_seq = 16384;
  int max_tokens = 256;
  bool use_cuda_graph = true;
  bool run_parity_check = true;
  bool run_vision = true;
  bool long_ctx = false;
  std::string effort = "none";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model_dir = next();
    else if (a == "--tiervq-dir") {
      std::string td = next();
      setenv("UMM_DSV41_TIERVQ_DIR", td.c_str(), 1);
    }
    else if (a == "--tp-gpus") tp_gpus = parse_gpu_csv(next());
    else if (a == "--max-seq") max_seq = std::stoi(next());
    else if (a == "--max-tokens") max_tokens = std::stoi(next());
    else if (a == "--cuda-graph") use_cuda_graph = (std::stoi(next()) != 0);
    else if (a == "--parity") run_parity_check = (std::stoi(next()) != 0);
    else if (a == "--vision") run_vision = (std::stoi(next()) != 0);
    else if (a == "--effort") effort = next();
    else if (a == "--long-ctx") long_ctx = (std::stoi(next()) != 0);
    else if (a == "--help" || a == "-h") {
      std::printf(
          "usage: umm-dsv41-bench --model DIR [--tiervq-dir DIR] [--tp-gpus 0,1,2,3] "
          "[--max-seq 16384] [--max-tokens 256] [--cuda-graph 1] "
          "[--parity 1] [--vision 1] [--effort none|low|medium] "
          "[--long-ctx 1]\n");
      return 0;
    }
  }
  if (model_dir.empty()) {
    std::fprintf(stderr, "error: --model DIR is required\n");
    return 2;
  }
  if (long_ctx) max_seq = 1048576;

  std::fprintf(stderr,
               "[dsv41-bench] Loading tokenizer & Engine model=%s tp=%zu "
               "max_seq=%d cuda_graph=%d effort=%s\n",
               model_dir.c_str(), tp_gpus.size(), max_seq,
               use_cuda_graph ? 1 : 0, effort.c_str());
  const auto t0 = std::chrono::steady_clock::now();
  Dsv41Tokenizer tok(model_dir);
  Engine eng(model_dir, tp_gpus, max_seq, /*enable_dspark=*/true,
             use_cuda_graph);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::fprintf(stderr,
               "[dsv41-bench] Loaded in %.2fs | dspark=%d vision=%d engram=%d\n"
               "  status=%s\n",
               load_s, eng.dspark_loaded() ? 1 : 0,
               eng.vision_encoder_loaded() ? 1 : 0, eng.engram_loaded() ? 1 : 0,
               eng.status_json().c_str());
  print_vram(tp_gpus);

  const auto rc = resolve_reasoning_control(effort);
  Dsv41ChatOptions copts;
  copts.thinking_mode =
      rc.thinking_enabled ? ThinkingMode::Thinking : ThinkingMode::Chat;
  copts.reasoning_effort = rc.effort_name;
  copts.reasoning_budget = rc.effort_budget;
  copts.add_generation_prompt = true;

  if (long_ctx) {
    run_long_ctx_sweep(tok, eng, tp_gpus, copts);
    std::printf("\nDSV41_BENCH_E2E_DONE\n");
    return 0;
  }

  // 1. Greedy correctness & DSpark bit-exact match check (32 tokens).
  {
    Dsv41ChatMessage msg;
    msg.role = "user";
    msg.content = "请计算 17 * 23 等于多少，并用一句话解释什么是 MoE（混合专家模型）。";
    const auto p_ids = to_int_vec(tok.render_chat({msg}, copts));
    if (run_parity_check) {
      eng.clear_prefix_cache();
      auto r_base = eng.generate(p_ids, 32, /*use_dspark=*/false);
      print_gen_stats("1a_greedy_no_dspark", r_base, tok);

      eng.clear_prefix_cache();
      auto r_spec = eng.generate(p_ids, 32, /*use_dspark=*/true);
      print_gen_stats("1b_greedy_dspark_k5", r_spec, tok);

      int match = 0;
      const size_t n = std::min(r_base.ids.size(), r_spec.ids.size());
      for (size_t i = 0; i < n; ++i) {
        if (r_base.ids[i] == r_spec.ids[i]) ++match;
        else break;
      }
      std::printf("[PARITY] greedy DSpark vs non-DSpark prefix match: %d/%zu\n",
                  match, n);
      std::fflush(stdout);
    }
  }

  // 2. Warmup + Timed single-stream 256-token decode benchmark (DSpark k=5 + CUDA Graph).
  {
    Dsv41ChatMessage msg;
    msg.role = "user";
    msg.content =
        "Write a clear, detailed technical explanation of how NVIDIA Hopper SM90 "
        "Tensor Cores accelerate FP8 and MXFP4 MoE inference, including Split-K, "
        "CUDA Graphs, and speculative decoding. Output around 250 words.";
    const auto p_ids = to_int_vec(tok.render_chat({msg}, copts));
    // Warmup graph capture
    eng.clear_prefix_cache();
    auto r_warm = eng.generate(p_ids, 24, /*use_dspark=*/true);
    print_gen_stats("2a_warmup_graph", r_warm, tok);

    // Timed single-stream run (English technical prose)
    eng.clear_prefix_cache();
    auto r_bench = eng.generate(p_ids, max_tokens, /*use_dspark=*/true);
    print_gen_stats("2b_timed_single_stream_english_prose", r_bench, tok);
  }

  // 2c. Timed single-stream Coding + Sky Computer-Use Agent workload (256 tokens)
  {
    Dsv41ChatMessage sys_msg;
    sys_msg.role = "system";
    sys_msg.content =
        "You are ummInfer Sky, an autonomous macOS computer-use agent. "
        "When asked to act, think briefly and emit structured JSON/code cleanly.";
    Dsv41ChatMessage msg;
    msg.role = "user";
    msg.content =
        "Write a clean C++20 function `normalize_utf8_url(std::string_view raw)` that "
        "percent-encodes non-ASCII UTF-8 bytes without double-encoding existing %XX escapes, "
        "plus 3 brief usage examples.";
    const auto p_ids = to_int_vec(tok.render_chat({sys_msg, msg}, copts));
    eng.clear_prefix_cache();
    auto r_code = eng.generate(p_ids, max_tokens, /*use_dspark=*/true);
    print_gen_stats("2c_timed_single_stream_coding_agent", r_code, tok);
  }

  // 2d. Timed single-stream Chinese Thinking + Tool Planning workload (256 tokens, effort=low)
  {
    const auto rc_low = resolve_reasoning_control("low");
    Dsv41ChatOptions copts_think;
    copts_think.thinking_mode = ThinkingMode::Thinking;
    copts_think.reasoning_effort = rc_low.effort_name;
    copts_think.reasoning_budget = rc_low.effort_budget;
    copts_think.add_generation_prompt = true;
    Dsv41ChatMessage msg;
    msg.role = "user";
    msg.content =
        "我屏幕上打开了 Excalidraw 白板（2560x1440），AX=[ [1] Chk \"矩形\" (1274,150); "
        "[2] Chk \"椭圆\" (1358,150); [3] Chk \"自由书写\" (1484,150); [4] Pop \"描边\" (426,239) ]。"
        "请简要思考并用 JSON 步骤规划如何在画布中央 (1280,720) 画一个带叶子的水蜜桃。";
    const auto p_ids = to_int_vec(tok.render_chat({msg}, copts_think));
    eng.clear_prefix_cache();
    auto r_sky = eng.generate(p_ids, max_tokens, /*use_dspark=*/true);
    print_gen_stats("2d_timed_single_stream_sky_thinking_zh", r_sky, tok);
  }

  // 3. Multimodal 640x360 image + vision ViT + decode smoke test.
  if (run_vision && eng.vision_encoder_loaded()) {
    ImageInput img;
    img.width = 640;
    img.height = 360;
    img.rgb_hwc.resize(static_cast<size_t>(img.width) * img.height * 3);
    for (int y = 0; y < img.height; ++y) {
      for (int x = 0; x < img.width; ++x) {
        const size_t idx = (static_cast<size_t>(y) * img.width + x) * 3;
        // Simple synthetic red square on white canvas for visual grounding sanity
        const bool in_box = (x >= 240 && x <= 400 && y >= 120 && y <= 240);
        img.rgb_hwc[idx + 0] = in_box ? 220 : 245;
        img.rgb_hwc[idx + 1] = in_box ? 30 : 245;
        img.rgb_hwc[idx + 2] = in_box ? 30 : 245;
      }
    }
    Dsv41ChatMessage msg;
    msg.role = "user";
    Dsv41ContentBlock b_img;
    b_img.type = "image_url";
    Dsv41ContentBlock b_txt;
    b_txt.type = "text";
    b_txt.text = "Describe the color and shape in the center of this image in one short sentence.";
    msg.content_blocks = {b_img, b_txt};
    const auto p_ids = to_int_vec(tok.render_chat({msg}, copts));
    // Short warmup to absorb cold cuBLASLt workspace/kernel init inside 32L ViT.
    eng.clear_prefix_cache();
    auto r_vis_warm = eng.generate_with_images(p_ids, {img}, 8, /*use_dspark=*/true);
    print_gen_stats("3a_multimodal_warmup", r_vis_warm, tok);

    // Timed steady-state 640x360 multimodal ViT + prefill + DSpark decode.
    eng.clear_prefix_cache();
    auto r_vis = eng.generate_with_images(p_ids, {img}, 48, /*use_dspark=*/true);
    print_gen_stats("3b_multimodal_640x360_vision_timed", r_vis, tok);
  }

  std::printf("\nDSV41_BENCH_E2E_DONE\n");
  return 0;
}
