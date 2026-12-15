// SPDX-License-Identifier: Apache-2.0
// SM90 parity + performance bench for the MiniCPM-o Qwen3-8B backbone.
//
// Consumes the offline PyTorch oracle bundle written under /tmp/w129-1/ref:
//   manifest.json  -> prompts with ids and 64 greedy reference tokens
//   prefill_<name>.f32 -> vocab FP32 prefill logits
//
// Gates reported (not forced): prefill cosine >= 0.9999, 64/64 greedy ids,
// bit-identical prefill_tokens vs prefill_embeds, exact truncate rollback.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/qwen_bpe_tokenizer.hpp"
#include "minicpmo_llm.hpp"

using umminfer::minicpmo::MinicpmoLlmEngine;
using json = nlohmann::json;

namespace {

#define BCHECK(x)                                                             \
  do {                                                                         \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
      std::cerr << "CUDA " << cudaGetErrorString(_e) << "\n";                  \
      return 2;                                                                \
    }                                                                          \
  } while (0)

__global__ void gather_emb_kernel(const __nv_bfloat16* table, const int* ids,
                                  __nv_bfloat16* out, int n, int H) {
  const int row = blockIdx.x;
  if (row >= n) return;
  const __nv_bfloat16* src = table + static_cast<size_t>(ids[row]) * H;
  __nv_bfloat16* dst = out + static_cast<size_t>(row) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = src[d];
}

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

std::vector<float> read_f32(const std::string& p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  std::vector<float> v(n);
  f.read(reinterpret_cast<char*>(v.data()),
         static_cast<std::streamsize>(n * sizeof(float)));
  if (!f) throw std::runtime_error("short read " + p);
  return v;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int argmax_host(const std::vector<float>& v) {
  int bi = 0;
  float bv = v[0];
  for (int i = 1; i < static_cast<int>(v.size()); ++i)
    if (v[i] > bv) { bv = v[i]; bi = i; }
  return bi;
}

struct PromptResult {
  std::string name;
  int n_tokens = 0;
  double prefill_cos = 0.0;
  float prefill_max_abs = 0.0f;
  int matched = 0;
  int total = 0;
  int first_mismatch = -1;
  int our_first = -1, ref_first = -1;
  bool embed_bit_exact = false;
  bool truncate_exact = false;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_s = 0.0;
  std::vector<int> our_tokens;
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, ref_dir, out_path, only;
  int requested_tokens = 64;
  int timing_steps = 64;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return argv[++i]; };
    if (a == "--model") model_dir = next();
    else if (a == "--ref") ref_dir = next();
    else if (a == "--out") out_path = next();
    else if (a == "--only") only = next();
    else if (a == "--tokens") requested_tokens = std::stoi(next());
    else if (a == "--timing-steps") timing_steps = std::stoi(next());
  }
  if (model_dir.empty() || ref_dir.empty()) {
    std::cerr << "usage: minicpmo_parity_bench --model DIR --ref DIR "
                 "[--out f.json] [--only name] [--tokens N]\n";
    return 2;
  }

  json manifest = json::parse(slurp(ref_dir + "/manifest.json"));
  const int V = manifest.value("vocab_size", 151748);

  MinicpmoLlmEngine eng;
  if (!eng.load(model_dir, 0, false)) {
    std::cerr << "load failed: " << eng.last_error() << "\n";
    return 3;
  }
  std::cout << "loaded llm engine in " << eng.perf().load_ms << " ms\n";

  // Independent tokenizer cross-check (real files).
  try {
    umminfer::native_common::Qwen2BpeCore tok(
        model_dir + "/vocab.json", model_dir + "/merges.txt",
        model_dir + "/tokenizer_config.json");
    std::cout << "tokenizer vocab size " << tok.vocab_size() << "\n";
    for (const auto& pr : manifest["prompts"]) {
      const std::string text = pr["text"].get<std::string>();
      std::vector<int> ids = tok.encode(text);
      std::vector<int> ref_ids = pr["ids"].get<std::vector<int>>();
      std::cout << "tokenizer " << pr["name"].get<std::string>() << ": "
                << (ids == ref_ids ? "MATCH" : "MISMATCH")
                << " (core " << ids.size() << " vs oracle " << ref_ids.size()
                << ")\n";
    }
  } catch (const std::exception& e) {
    std::cout << "tokenizer cross-check skipped: " << e.what() << "\n";
  }

  // One tiny warmup to initialize cuBLAS / graphs.
  {
    std::vector<int> warm = {151644, 100, 151645};
    eng.prefill_tokens(warm.data(), static_cast<int>(warm.size()));
    eng.decode_step(100);
    eng.reset_kv();
  }

  cudaEvent_t ev0, ev1;
  BCHECK(cudaEventCreate(&ev0));
  BCHECK(cudaEventCreate(&ev1));

  json report;
  report["model"] = model_dir;
  report["vocab"] = V;
  report["load_ms"] = eng.perf().load_ms;
  report["vram_used_bytes"] = eng.perf().vram_bytes;
  json prs = json::array();

  for (const auto& pr : manifest["prompts"]) {
    const std::string name = pr["name"].get<std::string>();
    if (!only.empty() && name != only) continue;
    const std::vector<int> ids = pr["ids"].get<std::vector<int>>();
    std::vector<int> ref_tokens =
        pr["tokens"].get<std::vector<int>>();
    const int n = static_cast<int>(ids.size());
    const int ntok = std::min(requested_tokens,
                              static_cast<int>(ref_tokens.size()));
    std::cout << "\n=== prompt " << name << " (" << n << " ids, " << ntok
              << " ref tokens) ===\n";

    PromptResult R;
    R.name = name;
    R.n_tokens = n;
    R.total = ntok;

    // --- prefill logits vs oracle ---
    float* d_log = nullptr;
    BCHECK(cudaMalloc(&d_log, V * sizeof(float)));
    eng.reset_kv();
    BCHECK(cudaEventRecord(ev0));
    eng.prefill_tokens(ids.data(), n, d_log);
    BCHECK(cudaEventRecord(ev1));
    BCHECK(cudaEventSynchronize(ev1));
    float pms = 0;
    BCHECK(cudaEventElapsedTime(&pms, ev0, ev1));
    R.prefill_ms = pms;

    std::vector<float> our_log(V);
    BCHECK(cudaMemcpy(our_log.data(), d_log, V * sizeof(float),
                      cudaMemcpyDeviceToHost));
    std::vector<float> ref_log =
        read_f32(ref_dir + "/" + pr["prefill_file"].get<std::string>(), V);
    R.prefill_cos = cosine(our_log, ref_log);
    float max_abs = 0;
    for (int i = 0; i < V; ++i)
      max_abs = std::max(max_abs, std::fabs(our_log[i] - ref_log[i]));
    R.prefill_max_abs = max_abs;
    std::cout << "prefill cos=" << R.prefill_cos
              << " max_abs=" << R.prefill_max_abs << " ms=" << pms << "\n";

    // First greedy token from prefill logits.
    int t0 = argmax_host(our_log);
    R.our_first = t0;
    R.ref_first = ref_tokens.empty() ? -1 : ref_tokens[0];

    // --- greedy decode: t0 from prefill, then ntok-1 steps ---
    std::vector<int> gen;
    gen.reserve(ntok);
    gen.push_back(t0);
    int cur = t0;
    float* d_dlog = nullptr;
    BCHECK(cudaMalloc(&d_dlog, V * sizeof(float)));
    const int dec_rows = ntok - 1;
    std::vector<float> ref_dec_all =
        read_f32(ref_dir + "/" + pr["decode_file"].get<std::string>(),
                 static_cast<size_t>(dec_rows) * V);
    std::vector<double> step_cos(ntok, 1.0);
    for (int k = 1; k < ntok; ++k) {
      int nx = eng.decode_step(cur, d_dlog);
      std::vector<float> our_d(V);
      BCHECK(cudaMemcpy(our_d.data(), d_dlog, V * sizeof(float),
                        cudaMemcpyDeviceToHost));
      const float* ref_row = ref_dec_all.data() +
                             static_cast<size_t>(k - 1) * V;
      step_cos[k] = cosine(our_d, std::vector<float>(ref_row, ref_row + V));
      gen.push_back(nx);
      cur = nx;
    }
    R.our_tokens = gen;
    for (int k = 0; k < ntok; ++k) {
      int ref = ref_tokens[k];
      if (gen[k] == ref) ++R.matched;
      else if (R.first_mismatch < 0) R.first_mismatch = k;
    }
    // Cosine is comparable only on the token-identical shared prefix.
    int shared_end = R.first_mismatch < 0 ? ntok : R.first_mismatch;
    double min_cos = 1.0;
    int min_k = -1;
    for (int k = 1; k <= shared_end && k < ntok; ++k)
      if (step_cos[k] < min_cos) { min_cos = step_cos[k]; min_k = k; }
    std::cout << "min shared-prefix decode cos=" << min_cos
              << " at step " << min_k << "\n";
    std::cout << "greedy " << R.matched << "/" << ntok
              << " matched; first mismatch step=" << R.first_mismatch << "\n";
    if (R.first_mismatch >= 0) {
      const int m = R.first_mismatch;
      std::cout << "  step " << m << " our=" << gen[m]
                << " ref=" << ref_tokens[m] << "\n";
      // Recompute the logits at the mismatch boundary from a clean replay so
      // the margin/cos evidence is exact.
      eng.reset_kv();
      eng.prefill_tokens(ids.data(), n);
      int tok = t0;
      float* d_one = nullptr;
      BCHECK(cudaMalloc(&d_one, V * sizeof(float)));
      std::vector<float> miss_log(V);
      for (int k = 1; k <= m; ++k) {
        int nx = eng.decode_step(tok, d_one);
        if (k == m)
          BCHECK(cudaMemcpy(miss_log.data(), d_one, V * sizeof(float),
                            cudaMemcpyDeviceToHost));
        tok = nx;
      }
      const float* ref_row = ref_dec_all.data() +
                             static_cast<size_t>(m - 1) * V;
      double mc = cosine(miss_log, std::vector<float>(ref_row, ref_row + V));
      auto margin = [&](const std::vector<float>& x) {
        float b1 = -INFINITY, b2 = -INFINITY;
        for (float v : x) {
          if (v > b1) { b2 = b1; b1 = v; }
          else if (v > b2) b2 = v;
        }
        return b1 - b2;
      };
      std::cout << "  mismatch logits cos=" << mc
                << " our_top1top2_margin=" << margin(miss_log)
                << " ref_margin="
                << margin(std::vector<float>(ref_row, ref_row + V)) << "\n";
      // Top-6 inspection.
      {
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 6, idx.end(),
                          [&](int a, int b) {
                            return miss_log[a] > miss_log[b];
                          });
        std::cout << "  our top:";
        for (int t = 0; t < 6; ++t)
          std::cout << " " << idx[t] << "(" << miss_log[idx[t]] << ")";
        std::vector<float> rv(ref_row, ref_row + V);
        std::vector<int> ridx(V);
        std::iota(ridx.begin(), ridx.end(), 0);
        std::partial_sort(ridx.begin(), ridx.begin() + 6, ridx.end(),
                          [&](int a, int b) { return rv[a] > rv[b]; });
        std::cout << "\n  ref top:";
        for (int t = 0; t < 6; ++t)
          std::cout << " " << ridx[t] << "(" << rv[ridx[t]] << ")";
        std::cout << "\n";
        std::ofstream mf("/tmp/w129-1/miss_" + name + "_our.f32",
                         std::ios::binary);
        mf.write(reinterpret_cast<const char*>(miss_log.data()),
                 V * sizeof(float));
        std::ofstream rf("/tmp/w129-1/miss_" + name + "_ref.f32",
                         std::ios::binary);
        rf.write(reinterpret_cast<const char*>(ref_row), V * sizeof(float));
      }
      cudaFree(d_one);
    }

    // --- truncate rollback: back to prefill length, replay one token ---
    const int prefill_len = n;
    eng.truncate_kv(prefill_len);
    int replay = eng.decode_step(t0);
    // Rollback replays t0 at the prefill boundary; next token must equal gen[1].
    R.truncate_exact = (ntok >= 2 && replay == gen[1]);
    std::cout << "truncate replay next=" << replay << " expected=" << gen[1]
              << " exact=" << R.truncate_exact << "\n";

    // --- prefill_tokens vs prefill_embeds bit identity ---
    eng.reset_kv();
    float* d_log_a = nullptr;
    BCHECK(cudaMalloc(&d_log_a, V * sizeof(float)));
    eng.prefill_tokens(ids.data(), n, d_log_a);
    std::vector<float> la(V);
    BCHECK(cudaMemcpy(la.data(), d_log_a, V * sizeof(float),
                      cudaMemcpyDeviceToHost));

    eng.reset_kv();
    const int H = eng.config().llm.hidden_size;
    __nv_bfloat16* d_emb = nullptr;
    int* d_ids = nullptr;
    BCHECK(cudaMalloc(&d_emb, static_cast<size_t>(n) * H * 2));
    BCHECK(cudaMalloc(&d_ids, n * sizeof(int)));
    BCHECK(cudaMemcpy(d_ids, ids.data(), n * sizeof(int),
                      cudaMemcpyHostToDevice));
    gather_emb_kernel<<<n, 256>>>(eng.embed_table_dev(), d_ids, d_emb, n, H);
    BCHECK(cudaDeviceSynchronize());
    float* d_log_b = nullptr;
    BCHECK(cudaMalloc(&d_log_b, V * sizeof(float)));
    eng.prefill_embeds(d_emb, n, d_log_b);
    std::vector<float> lb(V);
    BCHECK(cudaMemcpy(lb.data(), d_log_b, V * sizeof(float),
                      cudaMemcpyDeviceToHost));
    R.embed_bit_exact = (la == lb);
    std::cout << "prefill_embeds bit-identical=" << R.embed_bit_exact << "\n";

    // --- decode throughput with the captured graph ---
    eng.reset_kv();
    eng.prefill_tokens(ids.data(), n);
    int warm_tok = t0;
    for (int k = 0; k < 8; ++k) warm_tok = eng.decode_step(warm_tok);
    // Clean boundary before the measured run.
    eng.reset_kv();
    eng.prefill_tokens(ids.data(), n);
    const int steps = timing_steps;
    BCHECK(cudaEventRecord(ev0));
    int dt = t0;
    for (int k = 0; k < steps; ++k) dt = eng.decode_step(dt);
    BCHECK(cudaEventRecord(ev1));
    BCHECK(cudaEventSynchronize(ev1));
    float decode_ms_f = 0.f;
    BCHECK(cudaEventElapsedTime(&decode_ms_f, ev0, ev1));
    R.decode_ms = decode_ms_f;
    R.decode_tok_s = steps / (R.decode_ms / 1000.0);
    std::cout << "decode " << R.decode_ms / steps << " ms/step, "
              << R.decode_tok_s << " tok/s (graph)\n";

    cudaFree(d_log);
    cudaFree(d_dlog);
    cudaFree(d_log_a);
    cudaFree(d_log_b);
    cudaFree(d_emb);
    cudaFree(d_ids);

    json j;
    j["name"] = R.name;
    j["n_prompt_tokens"] = R.n_tokens;
    j["prefill_cos"] = R.prefill_cos;
    j["prefill_max_abs"] = R.prefill_max_abs;
    j["greedy_matched"] = R.matched;
    j["greedy_total"] = R.total;
    j["first_mismatch"] = R.first_mismatch;
    j["our_first"] = R.our_first;
    j["ref_first"] = R.ref_first;
    j["embed_bit_exact"] = R.embed_bit_exact;
    j["truncate_exact"] = R.truncate_exact;
    j["prefill_ms"] = R.prefill_ms;
    j["decode_ms_total_64"] = R.decode_ms;
    j["decode_tok_s"] = R.decode_tok_s;
    j["our_tokens"] = R.our_tokens;
    prs.push_back(j);
  }

  report["prompts"] = prs;
  if (!out_path.empty()) {
    std::ofstream o(out_path);
    o << report.dump(2);
    std::cout << "wrote " << out_path << "\n";
  }
  std::cout << "BENCH DONE\n";
  return 0;
}
