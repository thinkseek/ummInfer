// SPDX-License-Identifier: Apache-2.0
// Standalone host verification suite for DeepSeek-V4.1 foundation:
//   1. Dsv41Config parsing & layer topology queries
//   2. Dsv41Safetensors parallel shard indexing, TP=4 slicing, MXFP4/MXFP8 dequant
//   3. Dsv41Tokenizer BPE encoding/decoding, 1214 chat template, streaming DSML parser
//   4. Dsv41EngramEngine compressed vocab (99092), PCG64 multipliers, primes,
//      N-gram hashing (with DEAD mask & incremental decode), and 203 GB table lookup.
#include "dsv41_config.hpp"
#include "dsv41_engram.hpp"
#include "dsv41_safetensors.hpp"
#include "dsv41_tokenizer.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace umminfer::deepseek_v41;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static void test_config(const std::string& model_dir) {
  auto cfg = Dsv41Config::from_model_dir(model_dir);
  CHECK(cfg.model_type == "deepseek_v41");
  CHECK(cfg.bos_token_id == 0);
  CHECK(cfg.eos_token_id == 1);
  CHECK(cfg.pad_token_id == 2);
  CHECK(cfg.image_token_id == 129264);
  CHECK(cfg.quantization_config.is_ue8m0());
  CHECK(cfg.quantization_config.is_mxfp4_experts());
  CHECK(cfg.quantization_config.block_m() == 32);
  CHECK(cfg.quantization_config.block_k() == 32);

  const auto& tc = cfg.text_config;
  CHECK(tc.vocab_size == 129280);
  CHECK(tc.hidden_size == 5120);
  CHECK(tc.moe_intermediate_size == 2304);
  CHECK(tc.num_hidden_layers == 40);
  CHECK(tc.num_attention_heads == 64);
  CHECK(tc.head_dim == 512);
  CHECK(tc.qk_rope_head_dim == 64);
  CHECK(tc.q_lora_rank == 1280);
  CHECK(tc.o_lora_rank == 1024);
  CHECK(tc.o_groups == 8);
  CHECK(tc.n_routed_experts == 384);
  CHECK(tc.num_experts_per_tok == 6);
  CHECK(tc.scoring_func == "sqrtsoftplus");
  CHECK(tc.topk_method == "noaux_tc");
  CHECK(std::fabs(tc.routed_scaling_factor - 1.5f) < 1e-6f);
  CHECK(std::fabs(tc.swiglu_limit - 10.0f) < 1e-6f);
  CHECK(tc.rms_norm_eps == 1e-20);
  CHECK(tc.compress_ratios.size() == 43);
  CHECK(tc.compress_ratio(0) == 0);
  CHECK(tc.compress_ratio(1) == 0);
  CHECK(tc.compress_ratio(2) == 2);
  CHECK(tc.compress_ratio(19) == 2);
  CHECK(tc.compress_ratio(20) == 1);
  CHECK(tc.compress_ratio(39) == 1);
  CHECK(tc.compress_ratio(40) == 0);
  CHECK(tc.has_compressor_wgate(2));
  CHECK(tc.has_compressor_wgate(14));
  CHECK(!tc.has_compressor_wgate(20));
  CHECK(tc.has_indexer_k(20));
  CHECK(!tc.has_indexer_k(24));
  CHECK(tc.has_indexer_q(24));
  CHECK(tc.kv_source_for_layer(7) == 2);
  CHECK(tc.kv_source_for_layer(25) == 20);
  CHECK(tc.index_source_for_layer(27) == 24);
  CHECK(tc.is_engram_layer(1));
  CHECK(tc.is_engram_layer(14));
  CHECK(!tc.is_engram_layer(2));
  CHECK(tc.engram_num_embeddings[0] == 384006168LL);
  CHECK(tc.engram_num_embeddings[1] == 384016682LL);
  CHECK(tc.dspark_block_size == 5);
  CHECK(tc.dspark_noise_token_id == 128799);
  CHECK(tc.dspark_markov_rank == 256);
  CHECK(tc.dspark_n_routed_experts == 128);
  CHECK(tc.dspark_num_experts_per_tok == 3);

  const auto& vc = cfg.vision_config;
  CHECK(vc.enabled());
  CHECK(vc.num_hidden_layers == 32);
  CHECK(vc.hidden_size == 1024);
  CHECK(vc.num_attention_heads == 16);
  CHECK(vc.intermediate_size == 2816);
  CHECK(vc.patch_size == 14);
  CHECK(vc.downsample_ratio == 3);
  CHECK(vc.max_image_tokens == 1024);
  CHECK(vc.min_pixels == 295936);
  CHECK(!vc.max_wh_ratio.has_value());

  std::printf("[PASS] test_config (40 layers + 3 MTP, 32-layer ViT, 2 Engram layers)\n");
}

static void test_safetensors(const std::string& model_dir, bool allow_missing) {
  SafetensorsOpenOptions opts;
  opts.use_mmap = true;
  opts.allow_missing_shards = allow_missing;
  Dsv41Safetensors st(model_dir, opts);
  const auto& s = st.stats();
  std::printf("[INFO] safetensors opened %zu shards (%zu skipped), %zu tensors, %.2f GiB in %.2f ms\n",
              s.num_shards_opened, s.num_shards_skipped, s.num_tensors,
              static_cast<double>(s.total_file_bytes) / (1024.0 * 1024.0 * 1024.0),
              s.open_ms);
  CHECK(s.num_shards_opened >= 1);

  if (st.contains("vision.patch_embed.proj.weight")) {
    const auto& t = st.info("vision.patch_embed.proj.weight");
    CHECK(t.dtype == Dsv41DType::BF16);
    CHECK(t.shape == (std::vector<size_t>{1024, 588}));
    // Verify mmap vs pread byte-for-byte identity.
    std::vector<uint8_t> buf_mmap(t.byte_size);
    std::vector<uint8_t> buf_pread(t.byte_size);
    st.read_tensor(t, buf_mmap.data(), buf_mmap.size(), false);
    st.read_tensor(t, buf_pread.data(), buf_pread.size(), true);
    CHECK(buf_mmap == buf_pread);
  }

  if (st.contains("layers.0.ffn.experts.0.w1.weight")) {
    const auto& w = st.info("layers.0.ffn.experts.0.w1.weight");
    const auto& sc = st.info("layers.0.ffn.experts.0.w1.scale");
    CHECK(w.dtype == Dsv41DType::I8);
    CHECK(w.shape == (std::vector<size_t>{2304, 2560}));
    CHECK(sc.dtype == Dsv41DType::F8_E8M0);
    CHECK(sc.shape == (std::vector<size_t>{2304, 160}));

    // Verify TP=4 RowDim0 slicing reconstructs exact full tensor.
    std::vector<uint8_t> full_w(w.byte_size);
    st.read_tensor(w, full_w.data(), full_w.size(), false);
    const size_t rank_bytes = Dsv41Safetensors::sliced_bytes(w, TpSliceSpec::row(0, 4));
    CHECK(rank_bytes == w.byte_size / 4);
    std::vector<uint8_t> recon(w.byte_size);
    for (int r = 0; r < 4; ++r) {
      st.read_tensor_tp_slice(w, TpSliceSpec::row(r, 4),
                              recon.data() + r * rank_bytes, rank_bytes,
                              /*prefer_pread=*/(r % 2 == 1));
    }
    CHECK(recon == full_w);

    // Verify TP=4 ColDim1 slicing on w2.weight [5120, 1152] reconstructs full tensor.
    const auto& w2 = st.info("layers.0.ffn.experts.0.w2.weight");
    CHECK(w2.shape == (std::vector<size_t>{5120, 1152}));
    std::vector<uint8_t> full_w2(w2.byte_size);
    st.read_tensor(w2, full_w2.data(), full_w2.size(), false);
    const size_t col_slice_bytes = Dsv41Safetensors::sliced_bytes(w2, TpSliceSpec::col(0, 4));
    CHECK(col_slice_bytes == 5120ULL * 288ULL);
    std::vector<uint8_t> rank_buf(col_slice_bytes);
    for (int r = 0; r < 4; ++r) {
      st.read_tensor_tp_slice(w2, TpSliceSpec::col(r, 4), rank_buf.data(),
                              rank_buf.size(), (r == 3));
      for (size_t row = 0; row < 5120; ++row) {
        CHECK(std::memcmp(rank_buf.data() + row * 288,
                          full_w2.data() + row * 1152 + r * 288, 288) == 0);
      }
    }

    // Verify UE8M0 & MXFP4 scalar dequant produces finite non-zero values.
    const uint8_t* wp = static_cast<const uint8_t*>(st.host_ptr(w));
    const uint8_t* sp = static_cast<const uint8_t*>(st.host_ptr(sc));
    float dq[32];
    dequant_mxfp4_block32(wp, sp[0], dq);
    int nonzero = 0;
    for (int i = 0; i < 32; ++i) {
      CHECK(std::isfinite(dq[i]));
      if (dq[i] != 0.0f) ++nonzero;
    }
    CHECK(nonzero > 0);
  }

  // Verify UE8M0 edge values (0 -> 2^-127, 127 -> 1.0, 255 -> NaN).
  CHECK(ue8m0_to_float(127) == 1.0f);
  CHECK(ue8m0_to_float(126) == 0.5f);
  CHECK(ue8m0_to_float(128) == 2.0f);
  CHECK(std::fabs(ue8m0_to_float(0) - std::ldexp(1.0f, -127)) < 1e-44f);
  CHECK(std::isnan(ue8m0_to_float(255)));

  std::printf("[PASS] test_safetensors (parallel open, mmap==pread, TP=4 row/col slice, MXFP4/UE8M0)\n");
}

static void test_engram(const std::string& model_dir, bool load_tables,
                        int prewarm_threads = 0) {
  auto cfg = Dsv41Config::from_model_dir(model_dir);
  EngramOptions opts;
  opts.load_tables = load_tables;
  opts.prewarm_threads = prewarm_threads;
  const auto t0 = std::chrono::steady_clock::now();
  Dsv41EngramEngine eng(cfg, model_dir, opts);
  const auto t1 = std::chrono::steady_clock::now();
  const double init_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  CHECK(eng.token_map().compressed_vocab_size == 99092);
  CHECK(eng.token_map().pad_compressed_id == 2);
  CHECK(eng.layout().multipliers.size() == 2);
  // Bit-exact match against engram.py PCG64 multipliers.
  const std::vector<int64_t> exp_m0 = {76632096046245LL, 4839876093313LL,
                                       35959672319349LL, 73987337458391LL};
  const std::vector<int64_t> exp_m1 = {67716810739261LL, 51510806800915LL,
                                       30921347202721LL, 82619226485591LL};
  CHECK(eng.layout().multipliers[0] == exp_m0);
  CHECK(eng.layout().multipliers[1] == exp_m1);
  CHECK(eng.layout().primes[0][0][0] == 16000057LL);
  CHECK(eng.layout().primes[1][2][7] == 16000889LL);

  // Exhaustive 65,536-pair (FP8 E4M3FN x UE8M0) bit-exactness check for
  // lookup_bf16 fast integer exponent path + edge fallback vs lookup_fp32.
  {
    EngramOptions synth_opts;
    synth_opts.load_tables = false;
    Dsv41EngramEngine synth(cfg, model_dir, synth_opts);
    // 256 rows x 256 FP8 weights (all 256 FP8 codes in every row),
    // 8 scale cols per row cycling through all 256 UE8M0 scale values.
    // Pack 256 rows = 256 scales x 256 FP8 codes (all 8 blocks of row r use scale r).
    std::vector<uint8_t> w_synth(256ULL * 256ULL);
    std::vector<uint8_t> s_synth(256ULL * 8ULL);
    for (int sc = 0; sc < 256; ++sc) {
      for (int w = 0; w < 256; ++w) {
        w_synth[static_cast<size_t>(sc * 256 + w)] = static_cast<uint8_t>(w);
      }
      for (int b = 0; b < 8; ++b) {
        s_synth[static_cast<size_t>(sc * 8 + b)] = static_cast<uint8_t>(sc);
      }
    }
    synth.attach_external_table(0, w_synth.data(), s_synth.data(), 256);
    // 11 tokens x 24 cols = 264 rows covering every scale 0..255.
    std::vector<int64_t> row_ids(11ULL * 24ULL);
    for (size_t i = 0; i < row_ids.size(); ++i) {
      row_ids[i] = static_cast<int64_t>(i % 256);
    }
    std::vector<uint16_t> out_bf16(11ULL * 24ULL * 256ULL);
    std::vector<float> out_fp32(11ULL * 24ULL * 256ULL);
    synth.lookup_bf16(0, row_ids.data(), 11, out_bf16.data(), false);
    synth.lookup_fp32(0, row_ids.data(), 11, out_fp32.data(), false);
    for (size_t i = 0; i < out_fp32.size(); ++i) {
      const uint16_t ref_bf16 = float_to_bf16_bits(out_fp32[i]);
      CHECK(out_bf16[i] == ref_bf16);
    }
  }

  // Verify prefill + incremental decode hashing matches single-shot hashing!
  auto s_full = eng.create_session(64);
  auto s_inc = eng.create_session(64);
  std::vector<int32_t> ids = {0, 128803, 19923, 14, 2058, 129264, 129264, 3, 23166, 223};
  std::vector<uint8_t> mask = {1, 1, 1, 1, 1, 0, 0, 1, 1, 1};
  auto h_full = s_full.hash_tokens(ids, 0, mask);
  auto h_p1 = s_inc.hash_tokens(
      std::vector<int32_t>(ids.begin(), ids.begin() + 6), 0,
      std::vector<uint8_t>(mask.begin(), mask.begin() + 6));
  auto h_p2 = s_inc.hash_tokens(
      std::vector<int32_t>(ids.begin() + 6, ids.end()), 6,
      std::vector<uint8_t>(mask.begin() + 6, mask.end()));
  std::vector<int64_t> h_cat = h_p1;
  h_cat.insert(h_cat.end(), h_p2.begin(), h_p2.end());
  CHECK(h_full == h_cat);

  if (load_tables) {
    CHECK(eng.tables_loaded());
    CHECK(eng.resident_table_bytes() > 200ULL * 1000 * 1000 * 1000);
    std::vector<uint16_t> out_bf16(ids.size() * 24 * 256);
    std::vector<float> out_fp32(ids.size() * 24 * 256);
    for (int li = 0; li < eng.num_engram_layers(); ++li) {
      eng.lookup_bf16(li, h_full.data(), static_cast<int>(ids.size()),
                      out_bf16.data(), true);
      eng.lookup_fp32(li, h_full.data(), static_cast<int>(ids.size()),
                      out_fp32.data(), true);
      int nz = 0;
      for (size_t i = 0; i < out_fp32.size(); ++i) {
        CHECK(std::isfinite(out_fp32[i]));
        CHECK(out_bf16[i] == float_to_bf16_bits(out_fp32[i]));
        if (out_fp32[i] != 0.0f) ++nz;
      }
      CHECK(nz > 0);
    }

    // Benchmark uniform random lookups across the ENTIRE 202.76 GB tables
    // (both layer 1 & layer 14) for M=1 and M=6 (DSpark k=5 verify step),
    // verifying ZERO major and ZERO minor page faults via getrusage!
    constexpr int kBenchSteps = 200;
    std::mt19937_64 rng(20261217ULL);
    auto run_bench = [&](int m_tokens) {
      std::vector<std::vector<int64_t>> step_hashes(kBenchSteps);
      for (int s = 0; s < kBenchSteps; ++s) {
        step_hashes[static_cast<size_t>(s)].resize(
            static_cast<size_t>(m_tokens * 2 * 24));
        for (int t = 0; t < m_tokens; ++t) {
          for (int li = 0; li < 2; ++li) {
            const int64_t lim = eng.table(li).num_embeddings;
            for (int c = 0; c < 24; ++c) {
              step_hashes[static_cast<size_t>(s)]
                         [static_cast<size_t>((t * 2 + li) * 24 + c)] =
                             static_cast<int64_t>(rng() %
                                                  static_cast<uint64_t>(lim));
            }
          }
        }
      }
      std::vector<uint16_t> buf_bf16_0(static_cast<size_t>(m_tokens * 24 * 256));
      std::vector<uint16_t> buf_bf16_1(static_cast<size_t>(m_tokens * 24 * 256));
      std::vector<uint8_t> buf_fp8(static_cast<size_t>(m_tokens * 24 * 256));
      std::vector<uint8_t> buf_sc(static_cast<size_t>(m_tokens * 24 * 8));
      // Pre-touch output staging buffers so output allocation faults are excluded.
      std::memset(buf_bf16_0.data(), 0, buf_bf16_0.size() * sizeof(uint16_t));
      std::memset(buf_bf16_1.data(), 0, buf_bf16_1.size() * sizeof(uint16_t));
      std::memset(buf_fp8.data(), 0, buf_fp8.size());
      std::memset(buf_sc.data(), 0, buf_sc.size());

      // Warmup 5 iterations (CPU frequency ramp / instruction cache).
      for (int s = 0; s < 5; ++s) {
        eng.lookup_bf16(0, step_hashes[static_cast<size_t>(s)].data(), m_tokens,
                        buf_bf16_0.data(), true);
        eng.lookup_bf16(1, step_hashes[static_cast<size_t>(s)].data(), m_tokens,
                        buf_bf16_1.data(), true);
      }

      struct rusage ru0 {}, ru1 {};
      ::getrusage(RUSAGE_SELF, &ru0);
      std::vector<double> lat_bf16_us;
      lat_bf16_us.reserve(kBenchSteps);
      for (int s = 0; s < kBenchSteps; ++s) {
        const auto a = std::chrono::steady_clock::now();
        eng.lookup_bf16(0, step_hashes[static_cast<size_t>(s)].data(), m_tokens,
                        buf_bf16_0.data(), true);
        eng.lookup_bf16(1, step_hashes[static_cast<size_t>(s)].data(), m_tokens,
                        buf_bf16_1.data(), true);
        const auto b = std::chrono::steady_clock::now();
        lat_bf16_us.push_back(
            std::chrono::duration<double, std::micro>(b - a).count());
      }
      ::getrusage(RUSAGE_SELF, &ru1);
      const long majflt = ru1.ru_majflt - ru0.ru_majflt;
      const long minflt = ru1.ru_minflt - ru0.ru_minflt;

      std::vector<double> lat_raw_us;
      lat_raw_us.reserve(kBenchSteps);
      for (int s = 0; s < kBenchSteps; ++s) {
        const auto a = std::chrono::steady_clock::now();
        eng.lookup_raw_mxfp8(0, step_hashes[static_cast<size_t>(s)].data(),
                             m_tokens, buf_fp8.data(), buf_sc.data(), true);
        eng.lookup_raw_mxfp8(1, step_hashes[static_cast<size_t>(s)].data(),
                             m_tokens, buf_fp8.data(), buf_sc.data(), true);
        const auto b = std::chrono::steady_clock::now();
        lat_raw_us.push_back(
            std::chrono::duration<double, std::micro>(b - a).count());
      }

      auto summarize = [](std::vector<double>& v, double* avg, double* p50,
                          double* p99) {
        double sum = 0.0;
        for (double x : v) sum += x;
        *avg = sum / static_cast<double>(v.size());
        std::sort(v.begin(), v.end());
        *p50 = v[v.size() / 2];
        *p99 = v[(v.size() * 99) / 100];
      };
      double b_avg = 0, b_p50 = 0, b_p99 = 0;
      double r_avg = 0, r_p50 = 0, r_p99 = 0;
      summarize(lat_bf16_us, &b_avg, &b_p50, &b_p99);
      summarize(lat_raw_us, &r_avg, &r_p50, &r_p99);

      std::printf(
          "[BENCH] engram M=%d (2 layers, %d random rows/step x %d steps): "
          "bf16 avg=%.1f us p50=%.1f us p99=%.1f us | "
          "raw_mxfp8 avg=%.1f us p50=%.1f us | "
          "majflt=%ld minflt=%ld\n",
          m_tokens, m_tokens * 2 * 24, kBenchSteps, b_avg, b_p50, b_p99, r_avg,
          r_p50, majflt, minflt);
      if (eng.tables_prewarmed()) {
        CHECK(majflt == 0);
        CHECK(minflt == 0);
      }
    };

    run_bench(1);
    run_bench(6);

    std::printf(
        "[PASS] test_engram (init=%.1f ms, prewarmed=%d prewarm=%.1f ms "
        "%.2f GB/s, resident=%.2f GB, 65536/65536 BF16 bit-exact)\n",
        init_ms, eng.tables_prewarmed() ? 1 : 0, eng.prewarm_ms(),
        eng.prewarm_gbps(),
        static_cast<double>(eng.resident_table_bytes()) / 1e9);
  } else {
    std::printf(
        "[PASS] test_engram (hash-only init=%.1f ms, compressed_vocab=99092, "
        "PCG64 & primes exact, 65536/65536 BF16 bit-exact)\n",
        init_ms);
  }
}

static void test_tokenizer_and_parser(const std::string& model_dir) {
  Dsv41Tokenizer tok(model_dir);
  CHECK(tok.vocab_size() == 129280);
  CHECK(tok.bos_id() == 0);
  CHECK(tok.eos_id() == 1);
  CHECK(tok.pad_id() == 2);
  CHECK(tok.image_token_id() == 129264);

  // Verify exact HF AutoTokenizer vectors we measured earlier.
  CHECK(tok.encode("Hello, world!") == (std::vector<int32_t>{19923, 14, 2058, 3}));
  CHECK(tok.encode("<｜begin▁of▁sentence｜><｜User｜>Hi 123456 中文テスト!\n\n<｜Assistant｜><think>") ==
        (std::vector<int32_t>{0, 128803, 23166, 223, 6895, 18009, 223, 21134, 109288, 2596, 128804, 128821}));
  CHECK(tok.encode("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"click\">") ==
        (std::vector<int32_t>{30, 128825, 10699, 1018, 30, 128825, 34756, 2329, 1281, 18255, 3320}));
  CHECK(tok.encode("<｜deepseek_image｜><｜box｜>[[100,200,300,400]]<｜/box｜>") ==
        (std::vector<int32_t>{129264, 129276, 22663, 1457, 14, 792, 14, 4314, 14, 5126, 11621, 129275}));
  CHECK(tok.encode("a  b   c\n\n  d") == (std::vector<int32_t>{67, 223, 291, 262, 274, 271, 223, 283}));

  // Round-trip decode.
  const std::string sample = "DeepSeek-V4.1 Flash 1214! 中文テスト 1234567890";
  CHECK(tok.decode(tok.encode(sample), false) == sample);

  // Streaming parser test: character-by-character streaming across thinking + content + 2 parallel tool calls!
  const std::string completion =
      "Let me inspect the screen and click both buttons.</think>"
      "Clicking the target now."
      "\n\n<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"computer::click\">\n"
      "<｜DSML｜ parameter name=\"x\" string=\"false\">420</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"y\" string=\"false\">180</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"button\" string=\"true\">left</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n"
      "<｜DSML｜ invoke name=\"type_text\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">hello world</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls><｜end▁of▁sentence｜>";

  Dsv41StreamParser sp(ThinkingMode::Thinking);
  std::string stream_r, stream_c;
  std::vector<Dsv41ToolCall> stream_tcs;
  bool saw_think_end = false;
  // Stream 3 bytes at a time to stress-test multi-byte UTF-8 and marker boundary splitting.
  for (size_t i = 0; i < completion.size(); i += 3) {
    auto d = sp.feed_text(std::string_view(completion).substr(i, 3));
    stream_r += d.reasoning_delta;
    stream_c += d.content_delta;
    if (d.finished_thinking) saw_think_end = true;
    for (auto& tc : d.completed_tool_calls) stream_tcs.push_back(std::move(tc));
  }
  auto df = sp.finish();
  stream_r += df.reasoning_delta;
  stream_c += df.content_delta;
  CHECK(saw_think_end);
  CHECK(sp.result().valid_format);
  CHECK(stream_r == "Let me inspect the screen and click both buttons.");
  CHECK(stream_c == "Clicking the target now.");
  CHECK(stream_tcs.size() == 2);
  CHECK(stream_tcs[0].ns == "computer");
  CHECK(stream_tcs[0].name == "click");
  CHECK(stream_tcs[0].arguments["x"] == 420);
  CHECK(stream_tcs[0].arguments["button"] == "left");
  CHECK(stream_tcs[0].arguments_json == "{\"x\": 420, \"y\": 180, \"button\": \"left\"}");
  CHECK(stream_tcs[1].ns.empty());
  CHECK(stream_tcs[1].name == "type_text");
  CHECK(stream_tcs[1].arguments["text"] == "hello world");

  std::printf("[PASS] test_tokenizer_and_parser (BPE exact, decode round-trip, streaming parallel DSML parser)\n");
}

static void test_chat_template_1214_offline() {
  // 1. Default thinking mode with effort="high" (budget 75), tools + parallel calls + multimodal tool_result.
  Dsv41ToolDef t_click;
  t_click.name = "click";
  t_click.ns_name = "computer";
  t_click.ns_desc = "Desktop control";
  t_click.description = "Click at coordinates";
  t_click.parameters = nlohmann::ordered_json::parse(
      R"({"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}})");

  Dsv41ChatMessage u1;
  u1.role = "user";
  u1.content_blocks = {
      Dsv41ContentBlock{"text", "Click the button", "", {}},
      Dsv41ContentBlock{"image_url", "", "", {}},
  };

  Dsv41ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I see the button at (100, 200).";
  a1.content = "Clicking now.";
  Dsv41ToolCall tc1;
  tc1.id = "call_1";
  tc1.name = "computer::click";
  tc1.arguments = nlohmann::ordered_json::parse(R"({"x": 100, "y": 200})");
  Dsv41ToolCall tc2;
  tc2.id = "call_2";
  tc2.name = "wait";
  tc2.arguments = nlohmann::ordered_json::parse(R"({"label": "done"})");
  a1.tool_calls = {tc1, tc2};

  // Out-of-order tool results should be reordered to match call_1, call_2!
  Dsv41ChatMessage tr2;
  tr2.role = "tool";
  tr2.tool_call_id = "call_2";
  tr2.content = "waited";
  Dsv41ChatMessage tr1;
  tr1.role = "tool";
  tr1.tool_call_id = "call_1";
  tr1.content_blocks = {
      Dsv41ContentBlock{"text", "clicked", "", {}},
      Dsv41ContentBlock{"image", "", "", {}},
  };

  Dsv41ChatOptions opts;
  opts.tools = {t_click};
  opts.reasoning_effort = "medium";  // 1214: medium -> 75!
  opts.drop_thinking = true;         // disabled because tools exist!
  opts.add_generation_prompt = true;

  const std::string rendered =
      Dsv41Tokenizer::render_chat_string({u1, a1, tr2, tr1}, opts);
  CHECK(rendered.find("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ") == 0);
  CHECK(rendered.find("\"name\": \"computer::click\"") != std::string::npos);
  CHECK(rendered.find("Desktop control\\nClick at coordinates") != std::string::npos);
  CHECK(rendered.find("<｜User｜>Click the button\n\n<｜deepseek_image｜>") != std::string::npos);
  // Thinking preserved because tools disable drop_thinking:
  CHECK(rendered.find("I see the button at (100, 200).</think>Clicking now.") != std::string::npos);
  // Parallel DSML calls:
  CHECK(rendered.find("<｜DSML｜ invoke name=\"computer::click\">\n<｜DSML｜ parameter name=\"x\" string=\"false\">100</｜DSML｜ parameter>") != std::string::npos);
  CHECK(rendered.find("<｜DSML｜ invoke name=\"wait\">\n<｜DSML｜ parameter name=\"label\" string=\"true\">done</｜DSML｜ parameter>") != std::string::npos);
  // Reordered multimodal tool results (call_1 before call_2):
  const size_t pos_c1 = rendered.find("<tool_result>clicked\n\n<｜deepseek_image｜></tool_result>");
  const size_t pos_c2 = rendered.find("<tool_result>waited</tool_result>");
  CHECK(pos_c1 != std::string::npos && pos_c2 != std::string::npos && pos_c1 < pos_c2);
  // Ends with <｜Assistant｜><think>:
  CHECK(rendered.size() >= std::string("<｜Assistant｜><think>").size());
  CHECK(rendered.ends_with("<｜Assistant｜><think>"));

  // 2. reasoning_effort == "none" turns off thinking automatically (1214 rule!).
  Dsv41ChatOptions opts_none;
  opts_none.reasoning_effort = "none";
  Dsv41ChatMessage u_simple;
  u_simple.role = "user";
  u_simple.content = "hi";
  const std::string r_none = Dsv41Tokenizer::render_chat_string({u_simple}, opts_none);
  CHECK(r_none == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>");

  // 3. Engram normalizer edge cases (Bengali Mc mark, Hangul NFD, single-space sentinel, \x1c).
  CHECK(engram_normalize_token_str(" The ") == "the");
  CHECK(engram_normalize_token_str(" ") == " ");
  CHECK(engram_normalize_token_str("\x1c") == "\x1c");
  CHECK(engram_normalize_token_str("ÉCOLE") == "ecole");
  CHECK(engram_normalize_token_str("ার") == "র");

  // 4. Engram PCG64 multipliers & Miller-Rabin primes offline check.
  auto mults = compute_engram_hash_multipliers({1, 14}, 4, 99092);
  CHECK(mults[0] == (std::vector<int64_t>{76632096046245LL, 4839876093313LL,
                                          35959672319349LL, 73987337458391LL}));
  CHECK(mults[1] == (std::vector<int64_t>{67716810739261LL, 51510806800915LL,
                                          30921347202721LL, 82619226485591LL}));

  std::printf("[PASS] test_chat_template_1214_offline (1214 effort/tools/multimodal/reordering, Engram norm & PCG64)\n");
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--self-test") {
    test_chat_template_1214_offline();
    return 0;
  }
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model_dir> [--full-48] [--dump-engram-parity] | --self-test\n", argv[0]);
    return 2;
  }
  test_chat_template_1214_offline();
  const std::string model_dir = argv[1];
  bool full_48 = false;
  bool dump_engram = false;
  bool engram_only = false;
  int prewarm_threads = 0;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--full-48") full_48 = true;
    if (std::string(argv[i]) == "--dump-engram-parity") dump_engram = true;
    if (std::string(argv[i]) == "--engram-only") engram_only = true;
    if (std::string(argv[i]) == "--prewarm-threads" && i + 1 < argc) {
      prewarm_threads = std::atoi(argv[++i]);
    }
  }

  if (!engram_only) {
    test_config(model_dir);
    test_safetensors(model_dir, !full_48);
    test_tokenizer_and_parser(model_dir);
  }
  test_engram(model_dir, full_48, prewarm_threads);

  if (dump_engram) {
    // Emit deterministic JSON parity payload for cross-checking against Python engram.py & AutoTokenizer!
    auto cfg = Dsv41Config::from_model_dir(model_dir);
    EngramOptions opts;
    opts.load_tables = full_48;
    opts.prewarm_tables = false;
    Dsv41EngramEngine eng(cfg, model_dir, opts);
    Dsv41Tokenizer tok(model_dir);
    auto sess = eng.create_session(256);
    std::vector<int32_t> ids = {0, 128803, 19923, 14, 2058, 129264, 129264, 3, 23166, 223, 6895, 21134};
    std::vector<uint8_t> mask = {1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1};
    auto hashes = sess.hash_tokens(ids, 0, mask);
    nlohmann::json out;
    out["compressed_vocab_size"] = eng.token_map().compressed_vocab_size;
    out["token_map_checksum"] = [&]() {
      uint64_t h = 14695981039346656037ULL;
      for (int32_t v : eng.token_map().lookup) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
      }
      return h;
    }();
    out["hashes"] = hashes;
    if (full_48) {
      std::vector<uint16_t> bf16_l0(ids.size() * 24 * 256);
      eng.lookup_bf16(0, hashes.data(), static_cast<int>(ids.size()), bf16_l0.data(), true);
      std::vector<uint16_t> sample(bf16_l0.begin(), bf16_l0.begin() + 64);
      out["l0_bf16_first64"] = sample;
    }
    std::printf("PARITY_JSON=%s\n", out.dump().c_str());
  }
  return 0;
}
