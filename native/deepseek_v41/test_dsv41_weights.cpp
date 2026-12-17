// SPDX-License-Identifier: Apache-2.0
// Standalone GPU test for Dsv41RankWeightStore (TP=4 allocation, slicing,
// fused wqa_wkv & shared w13, 384 MXFP4 routed experts, VRAM accounting).
#include "dsv41_config.hpp"
#include "dsv41_safetensors.hpp"
#include "dsv41_weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace umminfer::deepseek_v41;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model_dir>\n", argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  auto cfg = Dsv41Config::from_model_dir(model_dir);

  SafetensorsOpenOptions st_opts;
  st_opts.use_mmap = true;
  st_opts.allow_missing_shards = true;
  Dsv41Safetensors st(model_dir, st_opts);

  Dsv41WeightLoadOptions wopts;
  wopts.device_id = 0;
  wopts.tp_rank = 0;
  wopts.tp_size = 4;
  wopts.load_global = true;
  wopts.load_dspark = false;
  wopts.only_layers = {0};
  wopts.run_tc_repack = false;  // standalone without kernels/*.cu linked

  auto store = load_dsv41_rank_weights(cfg, st, wopts);
  CHECK(store->global.embed_weight != nullptr);
  CHECK(store->global.vocab_loc == 32320);
  CHECK(store->global.image_start != nullptr);
  CHECK(store->global.image_newline != nullptr);
  CHECK(store->global.image_end != nullptr);

  const auto& l0 = store->layers[0];
  CHECK(l0.wqa_wkv.n == 1792 && l0.wqa_wkv.k == 5120 && l0.wqa_wkv.w_tc != nullptr);
  CHECK(l0.wq_b.n == 8192 && l0.wq_b.k == 1280 && l0.wq_b.w_tc != nullptr);
  CHECK(l0.wo_a.n == 2048 && l0.wo_a.k == 4096 && l0.wo_a.w_tc != nullptr);
  CHECK(l0.wo_b.n == 5120 && l0.wo_b.k == 2048 && l0.wo_b.w_tc != nullptr);
  CHECK(l0.routed_experts.num_experts == 384);
  CHECK(l0.routed_experts.hidden == 5120);
  CHECK(l0.routed_experts.inter_loc == 576);
  CHECK(l0.routed_experts.w13_tc != nullptr && l0.routed_experts.s13_tc != nullptr);
  CHECK(l0.routed_experts.w2_tc != nullptr && l0.routed_experts.s2_tc != nullptr);
  CHECK(l0.shared_w13.n == 1152 && l0.shared_w13.k == 5120);
  CHECK(l0.shared_w2.n == 5120 && l0.shared_w2.k == 576);

  // Verify exact zero-pad VRAM footprint for 1 layer + embed:
  //   embed TP4: 32320*5120*2 = 330.96 MB
  //   384 experts TP4 (inter_loc=576): 384 * (576*5120 + 2*576*160 + 5120*288 + 5120*18) = 1.805 GB
  //   dense + gate + hc + shared: ~60 MB
  //   Total ~2.20 GB (~2.05 GiB)
  const double gb = static_cast<double>(store->total_vram_bytes) / 1e9;
  CHECK(gb > 2.10 && gb < 2.30);
  std::printf("[PASS] test_dsv41_weights (TP4 rank 0: embed + layer 0 [384 MXFP4 experts + MXFP8 dense] = "
              "%.3f GB VRAM loaded in %.1f ms)\n",
              gb, store->load_ms);
  return 0;
}
