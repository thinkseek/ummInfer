// SPDX-License-Identifier: Apache-2.0
// SI-4 SM90 parity, adversarial ties, CUDA-Graph replay and benchmark.
//
// Runs on one Hopper SM90 GPU. The process is launched with a single visible
// device. Exactness is against the CPU oracle in fused_indexer.cuh:
//   * Top-512 token indices AND best-first order AND scores bit-exact
//   * Block Top-2048 indices/order AND bitmap
// on random, six-valued tie-heavy, 70%-masked and M=1/6/8 rows.
//
// The benchmark compares the single-pass fused path against the two-pass
// logits + full radix sort baseline at L = 8K..336K.

#include "fused_indexer.cuh"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace umminfer::kv_cache::si4;

namespace {

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      std::printf("CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,                \
                  cudaGetErrorString(e_));                                     \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::printf("  MISMATCH: %s\n", msg.c_str());
  }
}

uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

// Six distinct positive E4M3 bytes (decodes verified by the host test).
constexpr uint8_t kSixBytes[6] = {0x10, 0x18, 0x20, 0x28, 0x30, 0x38};

struct DeviceBuffers {
  uint8_t* q = nullptr;
  float* w = nullptr;
  uint8_t* kcache = nullptr;
  int32_t* btab = nullptr;
  int32_t* seq = nullptr;
  uint32_t* mask = nullptr;
  int32_t* topk = nullptr;
  float* scores = nullptr;
  int32_t* blocks = nullptr;
  uint32_t* bits = nullptr;
};

void alloc_buffers(DeviceBuffers& d, int M, int maxL, int npages, int P,
                   int mask_words, int bit_words) {
  CK(cudaMalloc(&d.q, (size_t)M * kHeads * kHeadDim));
  CK(cudaMalloc(&d.w, (size_t)M * kHeads * sizeof(float)));
  size_t record = (size_t)P * kHeadDim + (size_t)P * sizeof(float);
  CK(cudaMalloc(&d.kcache, (size_t)M * npages * record));
  CK(cudaMalloc(&d.btab, (size_t)M * npages * sizeof(int32_t)));
  CK(cudaMalloc(&d.seq, (size_t)M * sizeof(int32_t)));
  CK(cudaMalloc(&d.mask, (size_t)M * mask_words * sizeof(uint32_t)));
  CK(cudaMalloc(&d.topk, (size_t)M * kTopK * sizeof(int32_t)));
  CK(cudaMalloc(&d.scores, (size_t)M * kTopK * sizeof(float)));
  CK(cudaMalloc(&d.blocks, (size_t)M * kBlockTopK * sizeof(int32_t)));
  CK(cudaMalloc(&d.bits, (size_t)M * bit_words * sizeof(uint32_t)));
}

void free_buffers(DeviceBuffers& d) {
  cudaFree(d.q);
  cudaFree(d.w);
  cudaFree(d.kcache);
  cudaFree(d.btab);
  cudaFree(d.seq);
  cudaFree(d.mask);
  cudaFree(d.topk);
  cudaFree(d.scores);
  cudaFree(d.blocks);
  cudaFree(d.bits);
}

struct CaseSpec {
  int M;
  int L;
  int mode;  // 0 random, 1 six-valued, 2 masked
  uint64_t seed;
  int chunk;
};

// Build host tensors for one case. Returns the CpuIndexerInput bound to them.
struct HostCase {
  int M, L, P, npages, record;
  std::vector<uint8_t> q, kbytes;
  std::vector<float> w, scales;
  std::vector<uint8_t> kcache;
  std::vector<int32_t> btab, seq;
  std::vector<uint32_t> mask;
  std::vector<std::vector<int>> perm;
  CpuIndexerInput in;
};

HostCase build_case(const CaseSpec& cs, int P = kPageTokens) {
  HostCase h;
  h.M = cs.M;
  h.L = cs.L;
  h.P = P;
  h.npages = (cs.L + P - 1) / P;
  h.record = P * kHeadDim + P * (int)sizeof(float);
  const int mask_words = (cs.L + 31) / 32;

  uint64_t rng = cs.seed;
  h.q.assign((size_t)cs.M * kHeads * kHeadDim, 0);
  h.w.assign((size_t)cs.M * kHeads, 0.0f);
  h.kbytes.assign((size_t)cs.M * cs.L * kHeadDim, 0);
  h.scales.assign((size_t)cs.M * cs.L, 1.0f);
  h.mask.assign((size_t)cs.M * mask_words, 0xffffffffu);
  h.seq.assign(cs.M, cs.L);
  h.btab.assign((size_t)cs.M * h.npages, 0);
  h.kcache.assign((size_t)cs.M * h.npages * h.record, 0);
  h.perm.resize(cs.M);

  for (int r = 0; r < cs.M; ++r) {
    // Per-row page permutation (identity is also a valid permutation path).
    h.perm[r].resize(h.npages);
    for (int pg = 0; pg < h.npages; ++pg) h.perm[r][pg] = pg;
    for (int pg = h.npages - 1; pg > 0; --pg) {
      int j = (int)(xorshift(rng) % (uint64_t)(pg + 1));
      std::swap(h.perm[r][pg], h.perm[r][j]);
    }
    for (int lp = 0; lp < h.npages; ++lp) {
      h.btab[(size_t)r * h.npages + lp] = h.perm[r][lp];
    }
    for (int hh = 0; hh < kHeads; ++hh) {
      float wv;
      if (cs.mode == 1) {
        wv = 0.5f + 0.1f * (float)(hh % 7);
      } else {
        wv = ((int)(xorshift(rng) % 2001) - 1000) * 0.001f;  // [-1,1]
      }
      h.w[(size_t)r * kHeads + hh] = wv;
    }
  }

  for (int r = 0; r < cs.M; ++r) {
    for (int p = 0; p < cs.L; ++p) {
      uint8_t kb;
      if (cs.mode == 1) {
        kb = kSixBytes[p % 6];
      } else {
        do {
          kb = (uint8_t)(xorshift(rng) & 0xffu);
        } while (kb == 0x7f || kb == 0xff);  // exclude NaN codes
      }
      for (int d = 0; d < kHeadDim; ++d) {
        h.kbytes[((size_t)r * cs.L + p) * kHeadDim + d] = kb;
      }
      if (cs.mode == 1) {
        h.scales[(size_t)r * cs.L + p] = 1.0f;
      } else {
        h.scales[(size_t)r * cs.L + p] =
            0.05f + 0.15f * (float)((xorshift(rng) % 1000) / 1000.0);
      }
      if (cs.mode == 2) {
        // ~70% of positions masked out.
        if ((xorshift(rng) % 10u) < 7u) {
          h.mask[(size_t)r * mask_words + (p >> 5)] &= ~(1u << (p & 31));
        }
      }
    }
  }

  // Q bytes: random valid codes, or constant 1.0 for the six-valued case.
  for (size_t i = 0; i < h.q.size(); ++i) {
    if (cs.mode == 1) {
      h.q[i] = 0x38;
    } else {
      uint8_t b;
      do {
        b = (uint8_t)(xorshift(rng) & 0xffu);
      } while (b == 0x7f || b == 0xff);
      h.q[i] = b;
    }
  }

  // Scatter position bytes/scales into paged records using the permutation.
  for (int r = 0; r < cs.M; ++r) {
    for (int lp = 0; lp < h.npages; ++lp) {
      int phys = h.perm[r][lp];
      uint8_t* rec = h.kcache.data() +
                     ((size_t)r * h.npages + phys) * h.record;
      for (int o = 0; o < P; ++o) {
        int p = lp * P + o;
        uint8_t* kdst = rec + (size_t)o * kHeadDim;
        if (p < cs.L) {
          std::memcpy(kdst,
                      &h.kbytes[((size_t)r * cs.L + p) * kHeadDim], kHeadDim);
          float* sp = reinterpret_cast<float*>(rec + (size_t)P * kHeadDim);
          sp[o] = h.scales[(size_t)r * cs.L + p];
        } else {
          std::memset(kdst, 0, kHeadDim);
          reinterpret_cast<float*>(rec + (size_t)P * kHeadDim)[o] = 1.0f;
        }
      }
    }
  }

  h.in.rows = cs.M;
  h.in.max_len = cs.L;
  h.in.q = h.q.data();
  h.in.w = h.w.data();
  h.in.k_cache = h.kcache.data();
  h.in.record_bytes = h.record;
  h.in.block_table = h.btab.data();
  h.in.block_table_stride = h.npages;
  h.in.seq_lens = h.seq.data();
  h.in.token_mask = (cs.mode == 2) ? h.mask.data() : nullptr;
  h.in.mask_words = mask_words;
  h.in.page_tokens = P;
  return h;
}

FusedIndexerConfig make_cfg(int M, int L, int chunk, int P = kPageTokens) {
  FusedIndexerConfig cfg;
  cfg.rows = M;
  cfg.max_len = L;
  cfg.page_tokens = P;
  cfg.chunk_tokens = chunk;
  return cfg;
}

void upload_case(const HostCase& h, const CaseSpec& cs, DeviceBuffers& d) {
  const int mask_words = (cs.L + 31) / 32;
  CK(cudaMemcpy(d.q, h.q.data(), h.q.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.w, h.w.data(), h.w.size() * sizeof(float),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.kcache, h.kcache.data(), h.kcache.size(),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.btab, h.btab.data(), h.btab.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.seq, h.seq.data(), h.seq.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.mask, h.mask.data(),
                (size_t)cs.M * mask_words * sizeof(uint32_t),
                cudaMemcpyHostToDevice));
}

// Run the full fused pipeline and download outputs.
void run_gpu(const CaseSpec& cs, const HostCase& h, const DeviceBuffers& d,
             FusedIndexerWorkspace& ws, std::vector<int32_t>& topk,
             std::vector<float>& gscores, std::vector<int32_t>& blocks,
             std::vector<uint32_t>& bits) {
  FusedIndexerConfig cfg = make_cfg(cs.M, cs.L, cs.chunk);
  FusedIndexerParams fp;
  fp.cfg = cfg;
  fp.q = d.q;
  fp.w = d.w;
  fp.k_cache = d.kcache;
  fp.block_table = d.btab;
  fp.block_table_stride = h.npages;
  fp.seq_lens = d.seq;
  fp.token_mask = (cs.mode == 2) ? d.mask : nullptr;
  fp.out_topk = d.topk;
  fp.out_scores = d.scores;
  fp.ws = &ws;
  fp.stream = nullptr;
  int rc = launch_fused_sparse_indexer_fp8(fp);
  check(rc == 0, "fused launch rc");
  // The low-row-count direct path derives block maxima separately.
  if (cs.M <= 2) {
    rc = launch_block_scores_from_keys(fp);
    check(rc == 0, "block scores from keys rc");
  }

  BlockSelectParams bp;
  bp.cfg = cfg;
  bp.block_scores = ws.block_scores;
  bp.score_stride = cfg.max_blocks();
  bp.seq_lens = d.seq;
  bp.out_blocks = d.blocks;
  bp.out_bits = d.bits;
  bp.ws = &ws;
  bp.stream = nullptr;
  rc = launch_idx_select_blocks(bp);
  check(rc == 0, "block launch rc");
  CK(cudaDeviceSynchronize());

  topk.resize((size_t)cs.M * kTopK);
  gscores.resize((size_t)cs.M * kTopK);
  blocks.resize((size_t)cs.M * kBlockTopK);
  int bit_words = cfg.block_bit_words();
  bits.resize((size_t)cs.M * bit_words);
  CK(cudaMemcpy(topk.data(), d.topk, topk.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gscores.data(), d.scores, gscores.size() * sizeof(float),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(blocks.data(), d.blocks, blocks.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(bits.data(), d.bits, bits.size() * sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
}

// CPU expected arrays for one row from the exact oracle.
struct Expected {
  std::vector<int32_t> tok;
  std::vector<float> tok_score;
  std::vector<int32_t> blk;
  std::vector<uint32_t> bits;
};

Expected cpu_expected(const HostCase& h, int row) {
  Expected e;
  std::vector<float> scores(h.L);
  for (int p = 0; p < h.L; ++p) scores[p] = cpu_score_at(h.in, row, p);

  std::vector<std::pair<float, int32_t>> ord;
  ord.reserve(h.L);
  for (int p = 0; p < h.L; ++p) ord.emplace_back(scores[p], p);
  std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) {
    return si4_better(a.first, a.second, b.first, b.second);
  });
  e.tok.assign(kTopK, -1);
  e.tok_score.assign(kTopK, kNegInf);
  int nt = std::min(kTopK, h.L);
  for (int i = 0; i < nt; ++i) {
    e.tok[i] = ord[i].second;
    e.tok_score[i] = ord[i].first;
  }

  std::vector<float> bs = cpu_block_scores(h.in, row);
  std::vector<int32_t> blk_tmp;
  cpu_select_blocks(bs.data(), (int)bs.size(), kBlockTopK, &blk_tmp, nullptr,
                    0);
  e.blk = blk_tmp;
  int nblocks = (h.L + kBlockTokens - 1) / kBlockTokens;
  int words = (nblocks + 31) / 32;
  e.bits.assign(words, 0);
  for (int b : e.blk) {
    if (b >= 0) e.bits[b >> 5] |= 1u << (b & 31);
  }
  return e;
}

void verify_case(const CaseSpec& cs) {
  HostCase h = build_case(cs);
  int mask_words = (cs.L + 31) / 32;
  int bit_words = ((cs.L + 7) / 8 + 31) / 32;
  DeviceBuffers d;
  alloc_buffers(d, cs.M, cs.L, h.npages, h.P, mask_words, bit_words);
  upload_case(h, cs, d);

  FusedIndexerConfig cfg = make_cfg(cs.M, cs.L, cs.chunk);
  FusedIndexerWorkspace ws = fused_indexer_workspace_create(cfg, cs.M);

  std::vector<int32_t> topk, blocks;
  std::vector<float> gscores;
  std::vector<uint32_t> bits;
  run_gpu(cs, h, d, ws, topk, gscores, blocks, bits);

  const char* mode_name = cs.mode == 0 ? "random" : cs.mode == 1 ? "six"
                                                                 : "masked";
  for (int r = 0; r < cs.M; ++r) {
    Expected e = cpu_expected(h, r);
    for (int i = 0; i < kTopK; ++i) {
      int g = topk[(size_t)r * kTopK + i];
      check(g == e.tok[i],
            "token idx M=" + std::to_string(cs.M) + " L=" +
                std::to_string(cs.L) + " " + mode_name + " row=" +
                std::to_string(r) + " i=" + std::to_string(i) +
                " gpu=" + std::to_string(g) + " cpu=" +
                std::to_string(e.tok[i]));
      if (i < std::min(kTopK, cs.L) && g >= 0) {
        float gs = gscores[(size_t)r * kTopK + i];
        float es = e.tok_score[i];
        uint32_t gb, eb;
        std::memcpy(&gb, &gs, 4);
        std::memcpy(&eb, &es, 4);
        check(gb == eb,
              "token score bits M=" + std::to_string(cs.M) + " L=" +
                  std::to_string(cs.L) + " " + mode_name + " row=" +
                  std::to_string(r) + " i=" + std::to_string(i));
      }
    }
    for (int i = 0; i < kBlockTopK; ++i) {
      int g = blocks[(size_t)r * kBlockTopK + i];
      check(g == e.blk[i],
            "block idx M=" + std::to_string(cs.M) + " L=" +
                std::to_string(cs.L) + " " + mode_name + " row=" +
                std::to_string(r) + " i=" + std::to_string(i) +
                " gpu=" + std::to_string(g) + " cpu=" +
                std::to_string(e.blk[i]));
    }
    int words = (int)e.bits.size();
    for (int w = 0; w < words; ++w) {
      uint32_t g = bits[(size_t)r * bit_words + w];
      check(g == e.bits[w],
            "block bits M=" + std::to_string(cs.M) + " L=" +
                std::to_string(cs.L) + " row=" + std::to_string(r) +
                " w=" + std::to_string(w));
    }
  }

  fused_indexer_workspace_destroy(ws);
  free_buffers(d);
}

// Direct block-selector adversarial tie test with synthetic scores.
void test_block_adversarial() {
  const int nb = 12000;
  const int M = 1;
  FusedIndexerConfig cfg;
  cfg.rows = M;
  cfg.max_len = nb * kBlockTokens;
  cfg.chunk_tokens = 4096;
  FusedIndexerWorkspace ws = fused_indexer_workspace_create(cfg, M);

  std::vector<float> hb((size_t)M * cfg.max_blocks(), 0.5f);
  for (int i = 0; i < 1000; ++i) hb[i] = 9.0f;  // 1000 high, 11000 tied
  float* db;
  int32_t* dbout;
  uint32_t* dbits;
  CK(cudaMalloc(&db, hb.size() * sizeof(float)));
  CK(cudaMalloc(&dbout, (size_t)M * kBlockTopK * sizeof(int32_t)));
  CK(cudaMalloc(&dbits, (size_t)M * cfg.block_bit_words() * sizeof(uint32_t)));
  CK(cudaMemcpy(db, hb.data(), hb.size() * sizeof(float),
                cudaMemcpyHostToDevice));

  BlockSelectParams bp;
  bp.cfg = cfg;
  bp.block_scores = db;
  bp.score_stride = cfg.max_blocks();
  bp.seq_lens = nullptr;  // derive nb from max_len
  bp.out_blocks = dbout;
  bp.out_bits = dbits;
  bp.ws = &ws;
  int rc = launch_idx_select_blocks(bp);
  check(rc == 0, "adversarial block launch");
  CK(cudaDeviceSynchronize());

  std::vector<int32_t> got(kBlockTopK);
  CK(cudaMemcpy(got.data(), dbout, got.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
  for (int i = 0; i < 1000; ++i) check(got[i] == i, "adv high order");
  for (int i = 1000; i < kBlockTopK; ++i)
    check(got[i] == i, "adv tie boundary order i=" + std::to_string(i));

  // All equal at 42000 blocks (the 336K-token shape): first 2048.
  const int nb2 = 42000;
  cfg.max_len = nb2 * kBlockTokens;
  FusedIndexerWorkspace ws2 = fused_indexer_workspace_create(cfg, M);
  std::vector<float> hb2(nb2, 1.0f);
  float* db2;
  int32_t* out2;
  CK(cudaMalloc(&db2, nb2 * sizeof(float)));
  CK(cudaMalloc(&out2, kBlockTopK * sizeof(int32_t)));
  CK(cudaMemcpy(db2, hb2.data(), nb2 * sizeof(float),
                cudaMemcpyHostToDevice));
  BlockSelectParams bp2;
  bp2.cfg = cfg;
  bp2.block_scores = db2;
  bp2.score_stride = cfg.max_blocks();
  bp2.out_blocks = out2;
  bp2.ws = &ws2;
  rc = launch_idx_select_blocks(bp2);
  check(rc == 0, "all-equal block launch");
  CK(cudaDeviceSynchronize());
  std::vector<int32_t> got2(kBlockTopK);
  CK(cudaMemcpy(got2.data(), out2, got2.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
  for (int i = 0; i < kBlockTopK; ++i)
    check(got2[i] == i, "all-equal block order i=" + std::to_string(i));

  cudaFree(db);
  cudaFree(dbout);
  cudaFree(dbits);
  cudaFree(db2);
  cudaFree(out2);
  fused_indexer_workspace_destroy(ws);
  fused_indexer_workspace_destroy(ws2);
}

// ---------------------------------------------------------------------------
// CUDA Graph: 50 replays with changing inputs, every replay vs oracle.
// ---------------------------------------------------------------------------
void test_graph_replays(int chunk) {
  const int M = 8;
  const int L = 2048;
  CaseSpec cs{M, L, 0, 12345, chunk};
  HostCase h = build_case(cs);
  int mask_words = (L + 31) / 32;
  int bit_words = ((L + 7) / 8 + 31) / 32;
  DeviceBuffers d;
  alloc_buffers(d, M, L, h.npages, h.P, mask_words, bit_words);

  FusedIndexerConfig cfg = make_cfg(M, L, chunk);
  FusedIndexerWorkspace ws = fused_indexer_workspace_create(cfg, M);

  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));

  FusedIndexerParams fp;
  fp.cfg = cfg;
  fp.q = d.q;
  fp.w = d.w;
  fp.k_cache = d.kcache;
  fp.block_table = d.btab;
  fp.block_table_stride = h.npages;
  fp.seq_lens = d.seq;
  fp.out_topk = d.topk;
  fp.out_scores = d.scores;
  fp.ws = &ws;
  fp.stream = stream;
  BlockSelectParams bp;
  bp.cfg = cfg;
  bp.block_scores = ws.block_scores;
  bp.score_stride = cfg.max_blocks();
  bp.seq_lens = d.seq;
  bp.out_blocks = d.blocks;
  bp.out_bits = d.bits;
  bp.ws = &ws;
  bp.stream = stream;

  // Upload initial data before capture.
  upload_case(h, cs, d);

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  check(launch_fused_sparse_indexer_fp8(fp) == 0, "graph fused enqueue");
  check(launch_idx_select_blocks(bp) == 0, "graph block enqueue");
  CK(cudaStreamEndCapture(stream, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));

  std::vector<int32_t> topk(M * kTopK), blocks(M * kBlockTopK);
  for (int rep = 0; rep < 50; ++rep) {
    // Change the input seed each replay and re-upload into the same buffers.
    CaseSpec cs2{M, L, rep % 3 == 0 ? 1 : 0, 9000u + rep * 7919u, chunk};
    HostCase h2 = build_case(cs2);
    upload_case(h2, cs2, d);
    CK(cudaStreamSynchronize(stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));

    CK(cudaMemcpy(topk.data(), d.topk, topk.size() * sizeof(int32_t),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(blocks.data(), d.blocks,
                  blocks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < M; ++r) {
      Expected e = cpu_expected(h2, r);
      for (int i = 0; i < kTopK; ++i) {
        check(topk[r * kTopK + i] == e.tok[i],
              "graph rep=" + std::to_string(rep) + " r=" +
                  std::to_string(r) + " i=" + std::to_string(i));
      }
      for (int i = 0; i < kBlockTopK; ++i) {
        check(blocks[r * kBlockTopK + i] == e.blk[i],
              "graph block rep=" + std::to_string(rep) + " r=" +
                  std::to_string(r) + " i=" + std::to_string(i));
      }
    }
  }

  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  CK(cudaStreamDestroy(stream));
  fused_indexer_workspace_destroy(ws);
  free_buffers(d);
  std::printf("[PASS] test_graph_replays (50 replays, M=%d L=%d)\n", M, L);
}

// ---------------------------------------------------------------------------
// Benchmark: fused single-pass vs two-pass logits + CUB full radix sort.
// ---------------------------------------------------------------------------
__global__ void baseline_logits_kernel(
    const uint8_t* q, const float* w, const uint8_t* k_cache, int record,
    int P, const int32_t* btab, int bstride, const int32_t* seq,
    float* logits, int lstride, int L, int chunk) {
  __shared__ float sQf[kHeads][133];
  __shared__ float sW[kHeads];
  __shared__ float sKf[4][kHeadDim];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const int Lr = seq[row] < L ? seq[row] : L;
  const uint8_t* qrow = q + (size_t)row * kHeads * kHeadDim;
  const float* wrow = w + (size_t)row * kHeads;
  for (int i = tid; i < kHeads * kHeadDim; i += 128)
    sQf[i / kHeadDim][i % kHeadDim] = si4_decode_e4m3_dev(qrow[i]);
  for (int h = tid; h < kHeads; h += 128) sW[h] = wrow[h];
  __syncthreads();
  const int start = cta * chunk;
  for (int p = start + warp; p < min(start + chunk, Lr); p += 4) {
    int page = p / P;
    int off = p % P;
    int phys = btab[(size_t)row * bstride + page];
    const uint8_t* rec = k_cache + (size_t)phys * record;
    const uint8_t* kp = rec + (size_t)off * kHeadDim;
    float kscale = reinterpret_cast<const float*>(
        rec + (size_t)P * kHeadDim)[off];
    uint32_t kv;
    std::memcpy(&kv, kp + lane * 4, 4);
    sKf[warp][lane*4+0] = si4_decode_e4m3_dev((uint8_t)kv);
    sKf[warp][lane*4+1] = si4_decode_e4m3_dev((uint8_t)(kv >> 8));
    sKf[warp][lane*4+2] = si4_decode_e4m3_dev((uint8_t)(kv >> 16));
    sKf[warp][lane*4+3] = si4_decode_e4m3_dev((uint8_t)(kv >> 24));
    __syncwarp();
    float dot = si4_dot128_f32(sKf[warp], sQf[lane]);
    float v = __fmul_rn(dot, kscale);
    v = (v > 0.0f) ? v : 0.0f;
    v = __fmul_rn(v, sW[lane]);
    float total = si4_head_sum_dev(v);  // lane 0 holds the total
    if (lane == 0) {
      logits[(size_t)row * lstride + p] = si4_canonical_zero(total);
    }
    __syncwarp();
  }
  // Tail positions beyond L are not written; caller fills -inf via memset.
}

__global__ void build_sort_keys_kernel(const float* logits, int lstride,
                                       int L, uint64_t* keys) {
  int row = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < L) {
    float s = logits[(size_t)row * lstride + i];
    keys[(size_t)row * L + i] = ~si4_rank_key(s, i);
  }
}

double time_fused(const CaseSpec& cs, const HostCase& h,
                  const DeviceBuffers& d, int chunk, int iters) {
  FusedIndexerConfig cfg = make_cfg(cs.M, cs.L, chunk);
  FusedIndexerWorkspace ws = fused_indexer_workspace_create(cfg, cs.M);
  FusedIndexerParams fp;
  fp.cfg = cfg;
  fp.q = d.q;
  fp.w = d.w;
  fp.k_cache = d.kcache;
  fp.block_table = d.btab;
  fp.block_table_stride = h.npages;
  fp.seq_lens = d.seq;
  fp.out_topk = d.topk;
  fp.out_scores = d.scores;
  fp.ws = &ws;

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < 20; ++i)
    launch_fused_sparse_indexer_fp8(fp);
  CK(cudaDeviceSynchronize());
  std::vector<float> ts;
  ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CK(cudaEventRecord(a));
    launch_fused_sparse_indexer_fp8(fp);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    ts.push_back(ms);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  fused_indexer_workspace_destroy(ws);
  std::sort(ts.begin(), ts.end());
  return ts[ts.size()/2] * 1000.0;  // median latency, ms -> us
}

double time_baseline_sort(const CaseSpec& cs, const HostCase& h,
                          const DeviceBuffers& d, int chunk, int iters) {
  const int M = cs.M, L = cs.L;
  float* dlog;
  uint64_t *dkeys, *dkeys_out;
  int *dvals, *dvals_out, *dpos;
  CK(cudaMalloc(&dlog, (size_t)M * L * sizeof(float)));
  CK(cudaMalloc(&dkeys, (size_t)M * L * sizeof(uint64_t)));
  CK(cudaMalloc(&dkeys_out, (size_t)M * L * sizeof(uint64_t)));
  CK(cudaMalloc(&dvals, (size_t)M * L * sizeof(int)));
  CK(cudaMalloc(&dvals_out, (size_t)M * L * sizeof(int)));
  CK(cudaMalloc(&dpos, L * sizeof(int)));
  std::vector<int> pos(L);
  for (int i = 0; i < L; ++i) pos[i] = i;
  CK(cudaMemcpy(dpos, pos.data(), L * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemset(dlog, 0, (size_t)M * L * sizeof(float)));

  int ctas = (L + chunk - 1) / chunk;
  dim3 grid(ctas, M);
  // CUB temp (sized for one row).
  size_t temp = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, temp, dkeys, dkeys_out, dpos,
                                  dvals_out, L);
  void* dtemp = nullptr;
  CK(cudaMalloc(&dtemp, temp));

  auto run_once = [&]() {
    baseline_logits_kernel<<<grid, 128>>>(
        d.q, d.w, d.kcache, h.record, h.P, d.btab, h.npages, d.seq, dlog, L,
        L, chunk);
    dim3 bg((L + 255) / 256, M);
    build_sort_keys_kernel<<<bg, 256>>>(dlog, L, L, dkeys);
    for (int r = 0; r < M; ++r) {
      cub::DeviceRadixSort::SortPairs(
          dtemp, temp, dkeys + (size_t)r * L, dkeys_out + (size_t)r * L, dpos,
          dvals_out + (size_t)r * L, L);
    }
  };
  for (int i = 0; i < 20; ++i) run_once();
  CK(cudaDeviceSynchronize());

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> ts;
  std::vector<float> tscore;
  for (int i = 0; i < iters; ++i) {
    CK(cudaEventRecord(a));
    baseline_logits_kernel<<<grid, 128>>>(
        d.q, d.w, d.kcache, h.record, h.P, d.btab, h.npages, d.seq, dlog, L,
        L, chunk);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    tscore.push_back(ms);
    CK(cudaEventRecord(a));
    dim3 bg((L + 255) / 256, M);
    build_sort_keys_kernel<<<bg, 256>>>(dlog, L, L, dkeys);
    for (int r = 0; r < M; ++r) {
      cub::DeviceRadixSort::SortPairs(
          dtemp, temp, dkeys + (size_t)r * L, dkeys_out + (size_t)r * L, dpos,
          dvals_out + (size_t)r * L, L);
    }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    ts.push_back(tscore.back() + ms);  // full two-pass time
  }
  if (std::getenv("SI4_STAGE")) {
    std::sort(tscore.begin(), tscore.end());
    std::fprintf(stderr, "  [stage base] score=%.1f us\n",
                 tscore[tscore.size() / 2] * 1000);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  cudaFree(dlog);
  cudaFree(dkeys);
  cudaFree(dkeys_out);
  cudaFree(dvals);
  cudaFree(dvals_out);
  cudaFree(dpos);
  cudaFree(dtemp);
  std::sort(ts.begin(), ts.end());
  return ts[ts.size()/2] * 1000.0;  // median latency, us
}

int choose_chunk(int L, int M, int sm_count) {
  if (const char* e = std::getenv("SI4_CHUNK")) {
    int c = std::atoi(e);
    if (c >= 128) return c;
  }
  // The score kernel is latency/occupancy bound: small chunks yield many CTAs
  // and several resident CTAs per SM, which hides the K-load/dot latency.
  // Target ~6 CTAs/SM across all rows; cap at 1024 (larger chunks leave too
  // few CTAs and regress large-L multi-row cases).
  int target_total = sm_count * 6;
  int per_row = std::max(1, target_total / M);
  int chunk = (L + per_row - 1) / per_row;
  chunk = (chunk + 7) & ~7;
  if (chunk < 128) chunk = 128;
  if (chunk > 1024) chunk = 1024;
  return chunk;
}

}  // namespace

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s SM%d.%d, %d SMs\n", prop.name, prop.major,
              prop.minor, prop.multiProcessorCount);

  if (std::getenv("SI4_BENCH_ONLY") == nullptr) {
    // ---- Correctness parity ----
    const int lens[] = {1, 7, 8, 63, 64, 65, 511, 512, 513, 1000, 4096, 8192,
                        12000};
  const int Ms[] = {1, 6, 8};
  for (int M : Ms) {
    for (int L : lens) {
      int chunk = choose_chunk(L, M, prop.multiProcessorCount);
      for (int mode = 0; mode < 3; ++mode) {
        CaseSpec cs{M, L, mode, 1000u + (uint64_t)L * 13 + M * 97 + mode,
                     chunk};
        verify_case(cs);
      }
    }
  }
  // A larger multi-CTA parity case for M=6 and M=8.
  for (int M : {6, 8}) {
    int L = 40000;
    int chunk = choose_chunk(L, M, prop.multiProcessorCount);
    verify_case({M, L, 0, (uint64_t)(777 + M), chunk});
    verify_case({M, L, 1, (uint64_t)(888 + M), chunk});
    verify_case({M, L, 2, (uint64_t)(999 + M), chunk});
  }
  std::printf("Parity checks: %d, failures: %d\n", g_checks, g_failures);

    test_block_adversarial();
    test_graph_replays(2048);
  }

  // ---- Benchmark ----
  const int benchL[] = {8192, 32768, 82000, 169000, 336000};
  const int benchM[] = {1, 6, 8};
  std::printf("\n%-6s %-8s %-14s %-14s %-8s %s\n", "M", "L", "fused_us",
              "2pass_sort_us", "speedup", "chunk");
  bool all_faster = true;
  const int only_m = std::getenv("SI4_ONLY_M") ? std::atoi(std::getenv("SI4_ONLY_M")) : -1;
  const int only_l = std::getenv("SI4_ONLY_L") ? std::atoi(std::getenv("SI4_ONLY_L")) : -1;
  if (std::getenv("SI4_SWEEP")) {
    int SM = std::atoi(std::getenv("SI4_SWEEP_M"));
    int SL = std::atoi(std::getenv("SI4_SWEEP_L"));
    const int chunks[] = {512, 768, 1024, 1536, 2048, 3072, 4096};
    for (int c : chunks) {
      CaseSpec cs{SM, SL, 0, 424242u + SL, c};
      HostCase hh = build_case(cs);
      int mw = (SL + 31) / 32, bw = ((SL + 7) / 8 + 31) / 32;
      DeviceBuffers dd;
      alloc_buffers(dd, SM, SL, hh.npages, hh.P, mw, bw);
      upload_case(hh, cs, dd);
      int it = (SL >= 169000) ? 40 : 80;
      double fu = time_fused(cs, hh, dd, c, it);
      double bu = time_baseline_sort(cs, hh, dd, c, it);
      std::printf("SWEEP M=%d L=%d c=%d fused=%.1f base=%.1f sp=%.3f\n", SM, SL,
                  c, fu, bu, bu / fu);
      free_buffers(dd);
    }
    return 0;
  }
  for (int M : benchM) {
    for (int L : benchL) {
      if ((only_m >= 0 && M != only_m) || (only_l >= 0 && L != only_l)) continue;
      int chunk = choose_chunk(L, M, prop.multiProcessorCount);
      CaseSpec cs{M, L, 0, 424242u + L, chunk};
      HostCase h = build_case(cs);
      int mask_words = (L + 31) / 32;
      int bit_words = ((L + 7) / 8 + 31) / 32;
      DeviceBuffers d;
      alloc_buffers(d, M, L, h.npages, h.P, mask_words, bit_words);
      upload_case(h, cs, d);
      int iters = (L >= 169000) ? 40 : 80;
      double fu = time_fused(cs, h, d, chunk, iters);
      double bu = time_baseline_sort(cs, h, d, chunk, iters);
      double sp = bu / fu;
      if (fu >= bu) all_faster = false;
      std::printf("%-6d %-8d %-14.1f %-14.1f %-8.2f %d\n", M, L, fu, bu, sp,
                  chunk);
      free_buffers(d);
    }
  }

  std::printf("\nTOTAL CHECKS=%d FAILURES=%d\n", g_checks, g_failures);
  if (g_failures != 0 || !all_faster) {
    std::printf("RESULT: FAIL (exactness=%d, all_faster=%d)\n", g_failures,
                (int)all_faster);
    return 1;
  }
  std::printf("RESULT: PASS\n");
  return 0;
}
