// SPDX-License-Identifier: Apache-2.0
//
// Real end-to-end paired A/B gate for the NVSwitch TP=2/TP=4 sharded Markov
// head wired into umminfer::inkling2::Engine. Loads the REAL
// Inkling-2-Mini checkpoint and runs 9 diverse EN/ZH prompts x 96 new tokens.
//
// Under CUDA_VISIBLE_DEVICES=4,5,6,7 the process sees logical devices 0..3,
// i.e. physical GPUs 4..7; enable_tp_markov({0,1}) / {0,1,2,3} map to them.
//
// The headline speed comparison is INTERLEAVED PAIRED: the 1-GPU MTP engine
// and the TP=4 engine stay alive together and each prompt is generated on both
// in counterbalanced order (two repetitions). Sequential engine phases drift
// with the shared machine state; pairing removes that confound.
//
// Build (after building libinkling2_cuda.a / libinkling2_host.a):
//   nvcc -std=c++17 -O3 -arch=sm_90a -I native/inkling2 -I include \
//     -I /opt/umm-deps/include test_inkling2_tp_e2e_sm90.cu \
//     $(BUILD)/libinkling2_cuda.a $(BUILD)/libinkling2_host.a \
//     $(BUILD)/libinkling2_vision_bundled.a \
//     -lcublas -lcublasLt -ldl -lpthread -o test_inkling2_tp_e2e_sm90
//
// Run:
//   CUDA_VISIBLE_DEVICES=4,5,6,7 ./test_inkling2_tp_e2e_sm90 \
//     [model_dir] [hot_decode.cubin]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"
#include "inkling2_tokenizer.hpp"

using umminfer::inkling2::ChatMessage;
using umminfer::inkling2::Engine;
using umminfer::inkling2::InklingTokenizer;

namespace {

constexpr int kNewTokens = 96;
constexpr int kMaxSeq = 4096;
constexpr int kPairReps = 2;

struct Prompt {
  const char* tag;
  const char* text;
};

const std::vector<Prompt> kPrompts = {
    {"EN-science",
     "Explain in three short paragraphs how multi-head attention works in a "
     "transformer and why it helps long-range dependencies."},
    {"ZH-nvlink",
     "用中文简明解释什么是 NVLink 和 NVSwitch，它们如何影响多张 GPU 之间的张量并行通信。"},
    {"EN-math",
     "Solve step by step: a train travels 60 km/h for 2.5 hours, then "
     "80 km/h for 1.5 hours. What is its average speed for the whole trip?"},
    {"ZH-writing",
     "请写一段至少五句话的中文短文，描写秋天城市公园里的清晨，要有具体的画面。"},
    {"EN-code",
     "Write a C++ function that returns the n-th Fibonacci number "
     "iteratively with O(1) memory, and explain the complexity."},
    {"ZH-pool",
     "一个水池有甲、乙两个进水管。单开甲管 6 小时注满，单开乙管 8 小时注满。"
     "两管同时打开，多少小时注满？请给出计算过程。"},
    {"EN-history",
     "Summarize the main causes of the Industrial Revolution in Europe in "
     "four bullet points and give one consequence."},
    {"ZH-translate",
     "把这句英文翻译成自然流畅的中文，并解释它的含义："
     "The early bird catches the worm, but the second mouse gets the cheese."},
    {"EN-creative",
     "Write a short three-line haiku sequence about a cooling fan spinning "
     "inside a Hopper GPU, with a quiet final line."},
};

struct Meas {
  std::vector<int> ids;
  int steps = 0;
  int rounds = 0;
  double decode_ms = 0.0;
  double wall_ms = 0.0;
};

double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

Meas run_gen(Engine& e, const std::vector<int>& p, int ntok, bool mtp) {
  Meas m;
  const double t0 = now_ms();
  auto r = e.generate(p, ntok, mtp);
  m.wall_ms = now_ms() - t0;
  m.ids = std::move(r.ids);
  m.steps = r.decode_steps;
  m.rounds = r.mtp_rounds;
  m.decode_ms = r.decode_ms;
  return m;
}

double tok_s(const Meas& m) {
  return m.decode_ms > 0.0 ? m.steps * 1000.0 / m.decode_ms : 0.0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

double geomean(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0.0;
  for (double x : v) s += std::log(x);
  return std::exp(s / static_cast<double>(v.size()));
}

int failures = 0;
void check(bool ok, const std::string& msg) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg.c_str());
  if (!ok) ++failures;
}

std::vector<Meas> sweep(Engine& e, const std::vector<std::vector<int>>& prompts,
                        bool mtp, const std::vector<int>& warm, int ntok) {
  (void)run_gen(e, warm, 16, mtp);  // capture graphs outside timing
  std::vector<Meas> out;
  out.reserve(prompts.size());
  for (const auto& p : prompts) out.push_back(run_gen(e, p, ntok, mtp));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  const std::string model =
      argc > 1 ? argv[1] : "/data01/models/Inkling-2-Mini";
  const std::string cubin =
      argc > 2 ? argv[2] : "/tmp/p3-inkling2-tp/inkling2_decode_hot.cubin";
  int n_prompts = 9, new_tokens = kNewTokens;
  if (const char* e = std::getenv("P33_PROMPTS")) n_prompts = std::atoi(e);
  if (const char* e = std::getenv("P33_TOKENS")) new_tokens = std::atoi(e);
  n_prompts = std::max(1, std::min(n_prompts, (int)kPrompts.size()));

  std::printf("== P3-3 Engine NVSwitch TP Markov end-to-end gate ==\n");
  std::printf("model=%s new_tokens=%d prompts=%d pair_reps=%d\n", model.c_str(),
              new_tokens, n_prompts, kPairReps);

  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess) {
    std::printf("FATAL: no CUDA devices\n");
    return 2;
  }
  std::printf("visible devices=%d\n", ndev);
  if (ndev < 4) {
    std::printf("FATAL: need 4 visible GPUs (CUDA_VISIBLE_DEVICES=4,5,6,7)\n");
    return 2;
  }

  InklingTokenizer tok(model);
  std::vector<std::vector<int>> prompts;
  for (const auto& q : kPrompts) {
    std::vector<ChatMessage> msgs = {
        {"system",
         {{"text", "You are a precise, concise assistant. Answer in the same "
                   "language as the user."}}},
        {"user", {{"text", q.text}}},
    };
    prompts.push_back(tok.render_chat(msgs, 0.0f));
  }
  prompts.resize(n_prompts);
  const std::vector<int> warm = tok.render_chat(
      {{"user", {{"text", "Hello, please reply with one short sentence."}}}},
      0.0f);

  // ---- (a)+(b) single-GPU engine: m=1 baseline and 1-GPU MTP -------------
  std::printf("\n[Phase] single GPU (m=1 + 1-GPU MTP)\n");
  Engine e0(model, /*gpu=*/0, kMaxSeq, /*enable_mtp=*/true,
            /*use_cuda_graph=*/true);
  std::vector<Meas> m1 = sweep(e0, prompts, false, warm, new_tokens);
  std::vector<Meas> mtp1 = sweep(e0, prompts, true, warm, new_tokens);
  std::printf("  engine peak_bytes=%.2f GiB\n", e0.peak_bytes() / 1073741824.0);

  // ---- (c) TP=2 (separate engine, then released) --------------------------
  std::printf("\n[Phase] TP=2 NVSwitch MTP {0,1}\n");
  std::vector<Meas> tp2;
  {
    Engine e2(model, 0, kMaxSeq, true, true);
    check(e2.enable_tp_markov({0, 1}) && e2.tp_markov_world_size() == 2,
          "enable_tp_markov({0,1}) reports world=2");
    tp2 = sweep(e2, prompts, true, warm, new_tokens);
  }

  // ---- (d) TP=4 (kept alive for paired timing + hot reload) ---------------
  std::printf("\n[Phase] TP=4 NVSwitch MTP {0,1,2,3}\n");
  Engine e4(model, 0, kMaxSeq, true, true);
  check(e4.enable_tp_markov({0, 1, 2, 3}) && e4.tp_markov_world_size() == 4,
        "enable_tp_markov({0,1,2,3}) reports world=4");
  std::vector<Meas> tp4 = sweep(e4, prompts, true, warm, new_tokens);

  // P3b cubin hot-reload while TP=4 Markov is active.
  std::printf("\n[HotReload] cubin=%s\n", cubin.c_str());
  const auto ref = tp4[0].ids;
  auto rel = e4.reload_kernels_cubin(cubin);
  std::printf("  reload committed=%s total_ms=%.3f load_ms=%.3f "
              "drain_ms=%.3f error=%s\n",
              rel.committed ? "true" : "false", rel.total_ms, rel.load_ms,
              rel.drain_ms, rel.error.c_str());
  check(rel.committed, "reload_kernels_cubin committed under TP=4");
  Meas hot = run_gen(e4, prompts[0], new_tokens, true);
  check(hot.ids == ref, "TP=4 MTP token ids unchanged after cubin reload");
  Meas hot_m1 = run_gen(e4, prompts[0], 48, false);
  check(!hot_m1.ids.empty(), "m=1 decode runs with hot cubin loaded");
  auto rb = e4.rollback_kernels_cubin();
  check(rb.committed, "rollback_kernels_cubin committed under TP=4");
  Meas back = run_gen(e4, prompts[0], new_tokens, true);
  check(back.ids == ref, "TP=4 MTP token ids unchanged after rollback");

  // ---- correctness: 9/9 bit-exact -----------------------------------------
  std::printf("\n[Correctness] bit-exact greedy token parity\n");
  int exact_mtp = 0, exact_tp2 = 0, exact_tp4 = 0, m1_nonempty = 0;
  for (size_t i = 0; i < prompts.size(); ++i) {
    const bool a = (mtp1[i].ids == tp2[i].ids);
    const bool b = (mtp1[i].ids == tp4[i].ids);
    const bool c = !m1[i].ids.empty();
    if (a) ++exact_tp2;
    if (b) ++exact_tp4;
    if (c) ++m1_nonempty;
    if (a && b) ++exact_mtp;
    std::printf("  %-12s out_tok m1=%3zu mtp1=%3zu tp2=%3zu tp4=%3zu "
                "tp2=%s tp4=%s\n",
                kPrompts[i].tag, m1[i].ids.size(), mtp1[i].ids.size(),
                tp2[i].ids.size(), tp4[i].ids.size(), a ? "EXACT" : "DIFF",
                b ? "EXACT" : "DIFF");
    if (!b) {
      for (size_t j = 0; j < std::min(mtp1[i].ids.size(), tp4[i].ids.size());
           ++j)
        if (mtp1[i].ids[j] != tp4[i].ids[j]) {
          std::printf("    first tp4 diff @%zu: %d vs %d\n", j,
                      mtp1[i].ids[j], tp4[i].ids[j]);
          break;
        }
    }
  }
  check(exact_mtp == static_cast<int>(prompts.size()),
        std::to_string(prompts.size()) + "/" + std::to_string(prompts.size()) +
            " prompts bit-exact across 1-GPU MTP, TP=2 and TP=4");
  check(exact_tp2 == n_prompts, "TP=2 all prompts bit-exact vs 1-GPU MTP");
  check(exact_tp4 == n_prompts, "TP=4 all prompts bit-exact vs 1-GPU MTP");
  check(m1_nonempty == n_prompts, "m=1 baseline produces output on every prompt");

  // ---- Long-prompt regression: workspace growth past the 256-row initial
  // cap reallocates d_ids_; the rank-0 Markov graph must keep the live pointer.
  std::printf("\n[Regression] long prompt (>256 tokens) workspace growth\n");
  {
    std::string long_body;
    for (int i = 0; i < 120; ++i)
      long_body += "The quick brown fox jumps over the lazy dog near the river. ";
    const std::vector<int> long_ids = tok.render_chat(
        {{"user", {{"text", long_body}}}}, 0.0f);
    std::printf("  long prompt tokens=%zu\n", long_ids.size());
    check(long_ids.size() > 256, "long prompt exceeds initial workspace cap");
    const Meas long1 = run_gen(e0, long_ids, 48, true);
    const Meas long4 = run_gen(e4, long_ids, 48, true);
    const bool long_exact = long1.ids == long4.ids;
    std::printf("  long mtp1 rounds=%d | tp4 rounds=%d\n",
                long1.rounds, long4.rounds);
    std::printf("  long token parity: %s (n1=%zu n4=%zu)\n",
                long_exact ? "EXACT" : "DIFF (informational)",
                long1.ids.size(), long4.ids.size());
    // Exact token equality is only a stable gate on the short fixtures: at long
    // context two independent single-GPU engines can already flip a greedy token
    // from reduction-order noise (verified A/B control, first diff ~token 20 at
    // 334 tokens). The stale-d_ids_ defect instead collapses TP acceptance,
    // which inflates round count (pre-fix 1-GPU 17 rounds vs TP4 40). Guard the
    // discriminating property: TP must keep pace with 1-GPU MTP.
    check(!long4.ids.empty(), "TP=4 long prompt produces tokens");
    check(long4.rounds <= long1.rounds + 3,
          "TP=4 keeps speculative acceptance on long prompt (no draft collapse)");
  }

  // ---- sequential phase table (informational; drift-prone across phases) -----
  std::printf("\n[Perf:sequential phases] decode tok/s\n");
  std::printf("  %-12s %10s %10s %10s %10s\n", "prompt", "m1", "mtp1", "tp2",
              "tp4");
  for (size_t i = 0; i < prompts.size(); ++i)
    std::printf("  %-12s %10.2f %10.2f %10.2f %10.2f\n", kPrompts[i].tag,
                tok_s(m1[i]), tok_s(mtp1[i]), tok_s(tp2[i]), tok_s(tp4[i]));

  // ---- interleaved PAIRED timing (headline, drift-free) --------------------
  std::printf("\n[Perf:paired interleaved] 1-GPU MTP vs TP=4 "
              "(%d reps, counterbalanced)\n",
              kPairReps);
  std::vector<double> pair_ratio;
  std::vector<double> pair_ms1, pair_ms4;
  double pair_steps1 = 0, pair_steps4 = 0, pair_ms_sum1 = 0, pair_ms_sum4 = 0;
  int pair_exact = 0, pair_total = 0;
  for (int rep = 0; rep < kPairReps; ++rep) {
    for (size_t i = 0; i < prompts.size(); ++i) {
      Meas a, b;
      if ((static_cast<int>(i) + rep) % 2 == 0) {
        a = run_gen(e0, prompts[i], new_tokens, true);
        b = run_gen(e4, prompts[i], new_tokens, true);
      } else {
        b = run_gen(e4, prompts[i], new_tokens, true);
        a = run_gen(e0, prompts[i], new_tokens, true);
      }
      pair_exact += (a.ids == b.ids);
      ++pair_total;
      const double t1 = tok_s(a), t4 = tok_s(b);
      pair_ratio.push_back(t1 > 0 ? t4 / t1 : 0.0);
      pair_ms1.push_back(a.decode_ms / std::max(1, a.rounds));
      pair_ms4.push_back(b.decode_ms / std::max(1, b.rounds));
      pair_steps1 += a.steps; pair_steps4 += b.steps;
      pair_ms_sum1 += a.decode_ms; pair_ms_sum4 += b.decode_ms;
      std::printf("  %-12s rep%d exact=%d ms/rnd %.3f vs %.3f  ratio %.4f\n",
                  kPrompts[i].tag, rep, a.ids == b.ids,
                  a.decode_ms / std::max(1, a.rounds),
                  b.decode_ms / std::max(1, b.rounds), t4 / std::max(t1, 1e-9));
    }
  }
  const double pmed = median(pair_ratio), pgeo = geomean(pair_ratio);
  const double r1 = median(pair_ms1), r4 = median(pair_ms4);
  const double ptps1 = pair_steps1 * 1000.0 / pair_ms_sum1;
  const double ptps4 = pair_steps4 * 1000.0 / pair_ms_sum4;
  std::printf("\n  paired aggregate tok/s: 1GPU-MTP=%.2f  TP4=%.2f "
              "(%.4fx time ratio)\n",
              ptps1, ptps4, pair_ms_sum4 / pair_ms_sum1);
  std::printf("  paired median tok/s speedup TP4/1GPU = %.4fx\n", pmed);
  std::printf("  paired geomean tok/s speedup        = %.4fx\n", pgeo);
  std::printf("  paired median ms/round: 1GPU-MTP=%.3f TP4=%.3f "
              "saved=%.3f ms\n", r1, r4, r1 - r4);
  check(pair_exact == pair_total,
        "paired timing runs remain bit-exact (" + std::to_string(pair_exact) +
            "/" + std::to_string(pair_total) + ")");
  check(pmed > 1.0 && pgeo > 1.0,
        "TP=4 paired median and geomean end-to-end tok/s beat 1-GPU MTP");
  check(r4 < r1, "TP=4 paired median ms/round lower than 1-GPU MTP");

  std::printf("\n== P3-3 %s (hard failures=%d) ==\n",
              failures == 0 ? "ALL GATES PASSED" : "GATE FAILURE", failures);
  return failures == 0 ? 0 : 1;
}
