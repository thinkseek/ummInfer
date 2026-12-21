// SPDX-License-Identifier: Apache-2.0
// inkling2 kind: 100% pure C++/CUDA Inkling-2-Mini (3-pass Loop Transformer,
// 128-expert Top-8 NVFP4/MXFP8 MoE, lazy 23-layer Vision Encoder, PagedAttention
// + SWA-1024 ring + FP8 KV + PrefixCache + 3-tier L1/L2/L3 TieredPagedKvCache,
// CUDA Graph, optional 3-layer Markov MTP, true per-token UTF-8 streaming,
// per-step /abort, P3b .cubin live hot-reload, P3c C++ logic .so live
// hot-reload, and the SI-4 FP8 fused sparse indexer bench/probe) behind the
// single strongly-typed Stage protocol.
#include "stage_kind.hpp"

#include <stdexcept>
#include <string>

// Host-safe headers (no CUDA dependency) so the zero-CUDA video input test can
// pull the mapping/conversion helpers through UMM_INKLING2_FLAG_PARSE_ONLY.
#include "inkling2/engine.hpp"
#include "qwen38/video_input.hpp"
#include "stage_common.hpp"

// The standalone host test includes this translation unit with
// UMM_INKLING2_FLAG_PARSE_ONLY to compile the real parse_stage_flag on a
// machine without CUDA. Everything below needs the CUDA toolchain.
#ifndef UMM_INKLING2_FLAG_PARSE_ONLY
#define UMM_LOGIC_ENABLE_LOADER
#include <cuda_runtime.h>
#include <zmq.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <thread>
#include <vector>

// stb_image declarations only. The single STB_IMAGE_IMPLEMENTATION for this
// binary is owned by umm_native_common's image_preprocess_common.cpp (same
// JPEG/PNG/BMP feature set), which also supplies smart_resize for video decode.
#include "common/stb_image.h"
#include "serve/computer_dsl.hpp"

#include "inkling2/inkling2_logic_plugin.hpp"
// The stage target does not compile inkling2_logic_plugin.cpp yet. Include the
// implementation here so the binary links today with zero CMake edits. When
// P3-1 adds the .cpp to the target, define UMM_INKLING2_LOGIC_PLUGIN_LINKED
// to avoid the duplicate extern "C" symbol.
#ifndef UMM_INKLING2_LOGIC_PLUGIN_LINKED
#include "inkling2/inkling2_logic_plugin.cpp"
#endif
#include "inkling2/inkling2_tokenizer.hpp"
#include "kernel_reload_server.hpp"
#include "kv_cache/tiered_kv_cache.hpp"
#ifdef UMM_INKLING2_HAS_FUSED_INDEXER
#include "fused_indexer.cuh"
#endif
#include "stage_common.hpp"
#endif  // UMM_INKLING2_FLAG_PARSE_ONLY

namespace umminfer::stage {

const char* compiled_kind() { return "inkling2"; }

const char* stage_usage_flags() {
  return "[--max-new-tokens M] [--max-seq N] [--mtp 0|1] [--effort F] "
         "[--logic-plugin-so PATH] [--sparse-indexer-topk K] [--tp-gpus CSV] "
         "[--kernel-reload-endpoint EP] ";
}

namespace {

// SI-4 block Top-K contract caps at 2048; 0 keeps the indexer off.
constexpr int kSparseIndexerTopkLimit = 2048;

bool parse_bool_flag(const std::string& value, const char* option) {
  if (value == "1" || value == "true" || value == "on") return true;
  if (value == "0" || value == "false" || value == "off") return false;
  throw std::runtime_error(std::string("invalid ") + option + ": " + value);
}

int parse_sparse_indexer_topk(const std::string& text) {
  const int value = parse_stage_int(text, "--sparse-indexer-topk");
  if (value > kSparseIndexerTopkLimit) {
    throw std::runtime_error("invalid --sparse-indexer-topk: " + text +
                            " (allowed 0..2048)");
  }
  return value;
}

// Strict comma-separated non-negative integer GPU list: no spaces, signs,
// empty entries or trailing commas. Syntax only; topology is resolved by
// CUDA when P3-3 consumes it.
std::string parse_tp_gpus_csv(const std::string& text) {
  if (text.empty()) {
    throw std::runtime_error("invalid --tp-gpus: empty GPU list");
  }
  size_t begin = 0;
  while (begin <= text.size()) {
    const size_t comma = text.find(',', begin);
    const std::string item = text.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin);
    if (item.empty() ||
        item.find_first_not_of("0123456789") != std::string::npos) {
      throw std::runtime_error("invalid --tp-gpus: " + text);
    }
    // Reject overflow / absurd ordinals with the shared int parser.
    (void)parse_stage_int(item, "--tp-gpus");
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  return text;
}

}  // namespace

bool parse_stage_flag(const std::string& key, const std::string& value,
                      StageOptions& options) {
  if (key == "max-new-tokens") {
    options.max_new_tokens = parse_stage_int(value, "--max-new-tokens");
    return true;
  }
  if (key == "max-seq") {
    options.max_seq = parse_stage_int(value, "--max-seq");
    return true;
  }
  if (key == "mtp") {
    options.inkling_mtp = parse_bool_flag(value, "--mtp");
    return true;
  }
  if (key == "effort") {
    options.inkling_effort =
        parse_stage_float_range(value, "--effort", 0.0f, 0.99f);
    return true;
  }
  if (key == "logic-plugin-so") {
    if (value.empty()) {
      throw std::runtime_error("invalid --logic-plugin-so: empty path");
    }
    options.logic_plugin_so = value;
    return true;
  }
  if (key == "sparse-indexer-topk") {
    options.sparse_indexer_topk = parse_sparse_indexer_topk(value);
    return true;
  }
  if (key == "tp-gpus") {
    options.tp_gpus = parse_tp_gpus_csv(value);
    return true;
  }
  if (key == "kernel-reload-endpoint") {
    options.kernel_reload_endpoint = value;
    return true;
  }
  return false;
}

// Map the shared frame_selection wire spec onto the bounded Qwen3.8 extractor.
// The parser already validates policy vocabulary and the 4/8/16 budget, so the
// extractor only sees a legal selection.
qwen38::VideoFrameSelection inkling_video_selection(
    const VideoFrameSelectionWork& selection) {
  qwen38::VideoFrameSelection out;
  out.policy = selection.temporal ? qwen38::VideoFramePolicy::kTemporal
                                  : qwen38::VideoFramePolicy::kUniform;
  out.max_frames = selection.max_frames;
  out.motion_threshold = selection.motion_threshold;
  out.scene_threshold = selection.scene_threshold;
  return out;
}

// Convert the extractor's raw selected RGB24 frames into Inkling ImageInputs.
// Frame order is chronological decode order; the chat renderer emits one image
// placeholder per frame in the same order.
std::vector<inkling2::ImageInput> inkling_images_from_video_frames(
    const qwen38::DecodedVideoFrames& decoded) {
  std::vector<inkling2::ImageInput> images;
  images.reserve(decoded.frames.size());
  for (const qwen38::VideoFrame& frame : decoded.frames) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.rgb.size() !=
            static_cast<size_t>(frame.width) *
                static_cast<size_t>(frame.height) * 3u) {
      throw ProtocolError("inkling2 video frame has invalid RGB dimensions");
    }
    inkling2::ImageInput image;
    image.width = frame.width;
    image.height = frame.height;
    image.rgb_hwc = frame.rgb;
    images.push_back(std::move(image));
  }
  if (images.empty()) {
    throw ProtocolError("inkling2 video decode produced zero frames");
  }
  return images;
}

// Build the Inkling chat messages for one request. visual_count is the number
// of decoded frames/images; each becomes one image part and therefore one
// <|unused_200054|> placeholder after render_chat. Host-testable with no CUDA.
std::vector<inkling2::ChatMessage> build_inkling_messages(
    const OmniWork& input, size_t visual_count) {
  std::vector<inkling2::ChatMessage> out;
  out.reserve(input.messages.size() + 1);
  bool any_marked = false;
  for (const auto& msg : input.messages) {
    if (msg.has_image || msg.has_video) {
      any_marked = true;
      break;
    }
  }
  size_t visuals_left = visual_count;
  for (size_t i = 0; i < input.messages.size(); ++i) {
    const auto& msg = input.messages[i];
    inkling2::ChatMessage cm;
    cm.role = msg.role;
    const bool marked = msg.has_image || msg.has_video;
    // The parser permits at most one image or one video per turn, so all
    // frames land on the single marked turn. Without an explicit part mark
    // (shorthand top-level URL), attach to the final message.
    const bool attach_visual =
        visuals_left > 0 &&
        (marked || (!any_marked && i + 1 == input.messages.size()));
    if (attach_visual) {
      for (size_t k = 0; k < visuals_left; ++k) {
        cm.parts.push_back(inkling2::ChatPart{"image", ""});
      }
      visuals_left = 0;
    }
    if (!msg.text.empty() || !attach_visual) {
      // A realtime barge-in during the first clause records an empty assistant
      // prefix in session history. Marking a historical empty assistant turn
      // explicitly prevents the LLM from treating the interrupted user request
      // as unanswered and resurrecting it on the next turn.
      const bool interrupted_history =
          msg.role == "assistant" && msg.text.empty() && !attach_visual &&
          i + 1 < input.messages.size();
      cm.parts.push_back(inkling2::ChatPart{
          "text", interrupted_history ? "[interrupted]" : msg.text});
    }
    out.push_back(std::move(cm));
  }
  if (out.empty()) {
    inkling2::ChatMessage cm;
    cm.role = "user";
    for (size_t k = 0; k < visual_count; ++k) {
      cm.parts.push_back(inkling2::ChatPart{"image", ""});
    }
    cm.parts.push_back(inkling2::ChatPart{"text", input.text});
    out.push_back(std::move(cm));
  }
  return out;
}

}  // namespace umminfer::stage

#ifndef UMM_INKLING2_FLAG_PARSE_ONLY
namespace umminfer::stage {
namespace {

constexpr int kDefaultMaxNewTokens = 256;
constexpr int kDefaultMaxSeq = 4096;

inkling2::ImageInput decode_inkling_image(const std::string& url) {
  const std::string bytes = load_image_bytes(url);
  int width = 0;
  int height = 0;
  int channels = 0;
  stbi_uc* pixels = stbi_load_from_memory(
      reinterpret_cast<const stbi_uc*>(bytes.data()),
      static_cast<int>(bytes.size()), &width, &height, &channels, 3);
  if (pixels == nullptr || width <= 0 || height <= 0) {
    throw ProtocolError(std::string("inkling2 image decode failed: ") +
                        (stbi_failure_reason() ? stbi_failure_reason()
                                               : "invalid dimensions"));
  }
  inkling2::ImageInput img;
  img.width = width;
  img.height = height;
  const size_t nbytes =
      static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
  img.rgb_hwc.assign(pixels, pixels + nbytes);
  stbi_image_free(pixels);
  return img;
}

void require_inkling2_paths(const std::string& model_dir, bool enable_mtp) {
  const std::filesystem::path root(model_dir);
  for (const char* rel :
       {"config.json", "tokenizer.json", "model-00001-of-00001.safetensors"}) {
    std::error_code ec;
    if (!std::filesystem::exists(root / rel, ec)) {
      throw std::runtime_error("inkling2 missing required path '" +
                               (root / rel).string() + "'");
    }
  }
  if (enable_mtp) {
    std::error_code ec;
    if (!std::filesystem::exists(root / "mtp.safetensors", ec)) {
      throw std::runtime_error("inkling2 --mtp requested but missing '" +
                               (root / "mtp.safetensors").string() + "'");
    }
  }
}

// Export full 16-token prefix pages from Engine's L1 paged pool into the
// 3-tier TieredPagedKvCache (L1 HBM3 -> L2 Pinned RAM -> L3 NVMe Disk) so cold
// prefixes spill cleanly and survive across requests and restarts.
int export_prefix_pages_to_tiered_kv(const inkling2::Engine& engine,
                                     kv_cache::TieredPagedKvCache& tiered_kv,
                                     const std::vector<int>& prompt_ids) {
  const auto geom = engine.kv_page_geometry();
  const int full_blocks =
      static_cast<int>(prompt_ids.size()) / geom.block_size;
  if (full_blocks <= 0 || geom.total_slots <= 0) return 0;

  const auto hashes = tiered_kv.compute_prefix_hashes(prompt_ids);
  if (static_cast<int>(hashes.size()) < full_blocks) return 0;

  // Check if any block is missing across L1/L2/L3 before allocating staging.
  bool any_missing = false;
  for (int lb = 0; lb < full_blocks; ++lb) {
    if (tiered_kv.locate_block_tier(hashes[lb]) == 0) {
      any_missing = true;
      break;
    }
  }
  if (!any_missing) return 0;

  const size_t slot_kv_bytes = geom.page_k_bytes + geom.page_v_bytes;
  const size_t slot_scale_bytes = 2u * geom.page_scale_bytes;
  const size_t expected_data = tiered_kv.data_bytes_per_page();
  const size_t expected_scale = tiered_kv.scale_bytes_per_page();
  if (slot_kv_bytes * static_cast<size_t>(geom.total_slots) != expected_data ||
      slot_scale_bytes * static_cast<size_t>(geom.total_slots) !=
          expected_scale) {
    return 0;
  }

  std::vector<uint8_t> slot_buf(geom.page_total_bytes);
  std::vector<uint8_t> page_data(expected_data);
  std::vector<float> page_scales(expected_scale / sizeof(float));
  std::vector<int32_t> committed_blocks;
  committed_blocks.reserve(static_cast<size_t>(full_blocks));
  int exported = 0;

  for (int lb = 0; lb < full_blocks; ++lb) {
    if (tiered_kv.locate_block_tier(hashes[lb]) != 0) continue;
    for (int slot = 0; slot < geom.total_slots; ++slot) {
      engine.export_kv_page(slot, lb, slot_buf.data(), slot_buf.size());
      std::memcpy(page_data.data() + static_cast<size_t>(slot) * slot_kv_bytes,
                  slot_buf.data(), slot_kv_bytes);
      if (slot_scale_bytes > 0) {
        std::memcpy(reinterpret_cast<uint8_t*>(page_scales.data()) +
                        static_cast<size_t>(slot) * slot_scale_bytes,
                    slot_buf.data() + slot_kv_bytes, slot_scale_bytes);
      }
    }
    const int32_t pb = tiered_kv.allocate_block();
    if (pb < 0) break;
    tiered_kv.write_l1_block_from_host(
        pb, page_data.data(),
        page_scales.empty() ? nullptr : page_scales.data());
    const int32_t canonical = tiered_kv.commit_block(pb, hashes[lb]);
    if (canonical >= 0) {
      committed_blocks.push_back(canonical);
      ++exported;
    }
  }
  if (!committed_blocks.empty()) {
    tiered_kv.release_sequence_blocks(committed_blocks);
  }
  return exported;
}

// SI-4 live probe: build one deterministic FP8 page cache, run the real
// single-pass fused indexer on the stage GPU, select Block Top-2048, and compare
// the ordered result against the bit-exact CPU oracle. All scratch is freed on
// return; the op is explicit so the default path pays zero cost.
#ifdef UMM_INKLING2_HAS_FUSED_INDEXER
struct SparseBenchResult {
  bool ok = false;
  bool recall_ok = false;
  std::string error;
  int seq_len = 0;
  int topk = 0;
  int blocks = 0;
  int compared = 0;
  int matched = 0;
  double elapsed_us = 0.0;
  size_t workspace_bytes = 0;
};

inline uint32_t sparse_lcg_next(uint64_t& state) {
  state = state * 6364136223846793005ULL + 1ULL;
  return static_cast<uint32_t>(state >> 32);
}

SparseBenchResult run_sparse_indexer_bench(int gpu, int seq_len, int topk) {
  SparseBenchResult out;
  out.seq_len = seq_len;
  out.topk = topk;
  if (cudaSetDevice(gpu) != cudaSuccess) {
    out.error = "cudaSetDevice failed";
    return out;
  }
  if (seq_len < kv_cache::si4::kBlockTokens || seq_len > 131072) {
    out.error = "seq_len out of supported range [8,131072]";
    return out;
  }
  if (topk < 1 || topk > kv_cache::si4::kBlockTopK) {
    out.error = "topk out of supported range [1,2048]";
    return out;
  }

  constexpr int H = kv_cache::si4::kHeads;
  constexpr int D = kv_cache::si4::kHeadDim;
  constexpr int P = kv_cache::si4::kPageTokens;
  const int L = seq_len;
  const int npages = (L + P - 1) / P;
  const int record_bytes = P * D + P * static_cast<int>(sizeof(float));
  out.blocks = (L + kv_cache::si4::kBlockTokens - 1) / kv_cache::si4::kBlockTokens;

  // Deterministic host fixtures. Exclude the two E4M3 NaN encodings so the
  // total-order sort stays well-defined.
  uint64_t rng = 0x51A7E4ull ^ static_cast<uint64_t>(L) * 0x9E3779B97F4A7C15ull;
  auto fp8_byte = [&]() -> uint8_t {
    uint32_t b = sparse_lcg_next(rng) & 0xFFu;
    if (b == 0x7F || b == 0xFF) b = 0x7E;
    return static_cast<uint8_t>(b);
  };
  std::vector<uint8_t> h_q(static_cast<size_t>(H) * D);
  for (auto& b : h_q) b = fp8_byte();
  std::vector<float> h_w(H);
  for (int h = 0; h < H; ++h) {
    h_w[h] = 0.5f + static_cast<float>(sparse_lcg_next(rng) % 1000) / 1000.0f;
  }
  std::vector<uint8_t> h_cache(static_cast<size_t>(npages) * record_bytes);
  for (int pg = 0; pg < npages; ++pg) {
    uint8_t* rec = h_cache.data() + static_cast<size_t>(pg) * record_bytes;
    for (int i = 0; i < P * D; ++i) rec[i] = fp8_byte();
    float* scales = reinterpret_cast<float*>(rec + P * D);
    for (int off = 0; off < P; ++off) {
      scales[off] =
          0.5f + static_cast<float>(sparse_lcg_next(rng) % 1000) / 1000.0f;
    }
  }
  std::vector<int32_t> h_btab(npages);
  for (int pg = 0; pg < npages; ++pg) h_btab[pg] = pg;
  const int32_t h_seq[1] = {L};

  uint8_t *d_q = nullptr, *d_cache = nullptr;
  float* d_w = nullptr;
  int32_t *d_btab = nullptr, *d_seq = nullptr, *d_tokens = nullptr;
  int32_t* d_blocks = nullptr;
  kv_cache::si4::FusedIndexerWorkspace ws{};
  auto fail = [&](const std::string& e) {
    out.error = e;
    if (d_q) cudaFree(d_q);
    if (d_w) cudaFree(d_w);
    if (d_cache) cudaFree(d_cache);
    if (d_btab) cudaFree(d_btab);
    if (d_seq) cudaFree(d_seq);
    if (d_tokens) cudaFree(d_tokens);
    if (d_blocks) cudaFree(d_blocks);
    if (ws.epoch) kv_cache::si4::fused_indexer_workspace_destroy(ws);
    return out;
  };

  if (cudaMalloc(&d_q, h_q.size()) != cudaSuccess ||
      cudaMalloc(&d_w, h_w.size() * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_cache, h_cache.size()) != cudaSuccess ||
      cudaMalloc(&d_btab, h_btab.size() * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_seq, sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_tokens, kv_cache::si4::kTopK * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_blocks, kv_cache::si4::kBlockTopK * sizeof(int32_t)) !=
          cudaSuccess) {
    return fail("cudaMalloc fixture failed");
  }
  if (cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_cache, h_cache.data(), h_cache.size(),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_btab, h_btab.data(), h_btab.size() * sizeof(int32_t),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_seq, h_seq, sizeof(int32_t), cudaMemcpyHostToDevice) !=
          cudaSuccess) {
    return fail("cudaMemcpy fixture failed");
  }

  kv_cache::si4::FusedIndexerConfig cfg;
  cfg.rows = 1;
  cfg.max_len = L;
  cfg.topk = kv_cache::si4::kTopK;
  cfg.block_topk = kv_cache::si4::kBlockTopK;
  ws = kv_cache::si4::fused_indexer_workspace_create(cfg, 1);
  out.workspace_bytes = ws.bytes;
  if (ws.epoch == nullptr) return fail("indexer workspace alloc failed");

  kv_cache::si4::FusedIndexerParams fp;
  fp.cfg = cfg;
  fp.q = d_q;
  fp.w = d_w;
  fp.k_cache = d_cache;
  fp.block_table = d_btab;
  fp.block_table_stride = npages;
  fp.seq_lens = d_seq;
  fp.out_topk = d_tokens;
  fp.ws = &ws;
  fp.stream = nullptr;

  auto launch_all = [&]() -> int {
    int rc = kv_cache::si4::launch_fused_sparse_indexer_fp8(fp);
    if (rc != 0) return rc;
    rc = kv_cache::si4::launch_block_scores_from_keys(fp);
    if (rc != 0) return rc;
    kv_cache::si4::BlockSelectParams bp;
    bp.cfg = cfg;
    bp.block_scores = ws.block_scores;
    bp.score_stride = cfg.max_blocks();
    bp.seq_lens = d_seq;
    bp.out_blocks = d_blocks;
    bp.ws = &ws;
    bp.stream = nullptr;
    return kv_cache::si4::launch_idx_select_blocks(bp);
  };

  if (launch_all() != 0 || cudaDeviceSynchronize() != cudaSuccess) {
    return fail("indexer launch/sync failed: " +
                std::string(cudaGetErrorString(cudaGetLastError())));
  }

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  const int rc = launch_all();
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float gpu_ms = 0.0f;
  cudaEventElapsedTime(&gpu_ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  if (rc != 0) return fail("timed indexer launch failed");
  out.elapsed_us = static_cast<double>(gpu_ms) * 1000.0;

  std::vector<int32_t> got(kv_cache::si4::kBlockTopK, -1);
  if (cudaMemcpy(got.data(), d_blocks, got.size() * sizeof(int32_t),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    return fail("cudaMemcpy output failed");
  }

  // CPU reference over the same fixture.
  kv_cache::si4::CpuIndexerInput ci;
  ci.rows = 1;
  ci.max_len = L;
  ci.q = h_q.data();
  ci.w = h_w.data();
  ci.k_cache = h_cache.data();
  ci.record_bytes = record_bytes;
  ci.block_table = h_btab.data();
  ci.block_table_stride = npages;
  ci.seq_lens = h_seq;
  ci.page_tokens = P;
  const std::vector<float> block_scores = kv_cache::si4::cpu_block_scores(ci, 0);
  std::vector<int32_t> expected;
  std::vector<uint32_t> bits;
  kv_cache::si4::cpu_select_blocks(block_scores.data(),
                         static_cast<int>(block_scores.size()),
                         kv_cache::si4::kBlockTopK, &expected, &bits,
                         (static_cast<int>(block_scores.size()) + 31) / 32);

  out.compared = topk;
  out.matched = 0;
  bool exact = true;
  for (int i = 0; i < topk; ++i) {
    if (i < static_cast<int>(expected.size()) && got[i] == expected[i]) {
      ++out.matched;
    } else {
      exact = false;
    }
  }
  out.recall_ok = exact;
  out.ok = true;

  cudaFree(d_q);
  cudaFree(d_w);
  cudaFree(d_cache);
  cudaFree(d_btab);
  cudaFree(d_seq);
  cudaFree(d_tokens);
  cudaFree(d_blocks);
  kv_cache::si4::fused_indexer_workspace_destroy(ws);
  return out;
}
#endif  // UMM_INKLING2_HAS_FUSED_INDEXER

// Background ZMQ REP control listener for flagship Inkling-2-Mini:
//   - reload_cubin / rollback / status (P3b L3 .cubin live hot-reload)
//   - preload_prefix (proactive PrefixCache + 3-tier KV cache warmup)
class InklingControlServer {
 public:
  InklingControlServer(std::shared_ptr<inkling2::Engine> engine,
                       std::shared_ptr<inkling2::InklingTokenizer> tokenizer,
                       std::shared_ptr<kv_cache::TieredPagedKvCache> tiered_kv,
                       std::shared_ptr<std::mutex> engine_mu,
                       std::shared_ptr<inkling2::InklingLogicHotLoader> logic,
                       std::string endpoint, int gpu, bool use_mtp,
                       float effort, int sparse_topk)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        tiered_kv_(std::move(tiered_kv)),
        engine_mu_(std::move(engine_mu)),
        logic_(std::move(logic)),
        endpoint_(std::move(endpoint)),
        gpu_(gpu),
        use_mtp_(use_mtp),
        effort_(effort),
        sparse_topk_(sparse_topk) {
    if (!is_safe_local_reload_endpoint(endpoint_)) {
      throw std::runtime_error(
          "--kernel-reload-endpoint must use ipc:// or tcp://127.0.0.1:PORT");
    }
    if (endpoint_.rfind("ipc://", 0) == 0) {
      const size_t slash = endpoint_.rfind('/');
      if (slash != std::string::npos && slash > 6) {
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path(endpoint_.substr(6, slash - 6)), ec);
      }
    }
    ctx_ = zmq_ctx_new();
    sock_ = zmq_socket(ctx_, ZMQ_REP);
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    if (zmq_bind(sock_, endpoint_.c_str()) != 0) {
      const std::string err = zmq_strerror(zmq_errno());
      zmq_close(sock_);
      zmq_ctx_term(ctx_);
      sock_ = nullptr;
      ctx_ = nullptr;
      throw std::runtime_error("failed to bind --kernel-reload-endpoint " +
                               endpoint_ + ": " + err);
    }
    thread_ = std::thread([this] { run(); });
    std::cerr << "inkling2 control plane listening on " << endpoint_
              << std::endl;
  }

  ~InklingControlServer() {
    stop_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
  }

  InklingControlServer(const InklingControlServer&) = delete;
  InklingControlServer& operator=(const InklingControlServer&) = delete;

 private:
  static std::vector<int> build_system_prefix_ids(
      const inkling2::InklingTokenizer& tokenizer,
      const std::string& sys_prompt, const std::string& tools_json,
      float effort) {
    std::string rendered;
    if (!tools_json.empty()) {
      rendered += "<|message_system|>tool_declare<|content_xml|>" + tools_json +
                  "<|end_message|>";
    }
    rendered +=
        "<|message_system|><|content_text|>" + sys_prompt + "<|end_message|>";
    char num[32];
    if (effort == 0.0f) {
      std::snprintf(num, sizeof(num), "0");
    } else {
      std::snprintf(num, sizeof(num), "%g", static_cast<double>(effort));
    }
    rendered += "<|message_system|><|content_text|>Thinking effort level: " +
                std::string(num) + "<|end_message|>";
    return tokenizer.encode(rendered);
  }

  void run() {
    (void)cudaSetDevice(gpu_);
    zmq_pollitem_t item{sock_, 0, ZMQ_POLLIN, 0};
    while (!stop_.load(std::memory_order_acquire)) {
      const int rc = zmq_poll(&item, 1, 50);
      if (rc <= 0 || !(item.revents & ZMQ_POLLIN)) continue;
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int n = zmq_msg_recv(&msg, sock_, 0);
      std::string body;
      if (n > 0) {
        body.assign(static_cast<const char*>(zmq_msg_data(&msg)),
                    static_cast<size_t>(n));
      }
      zmq_msg_close(&msg);

      nlohmann::json reply;
      try {
        const auto req = nlohmann::json::parse(body);
        const std::string op = req.value("op", "");
        if (op == "status") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = nlohmann::json::parse(engine_->hot_reload_status_json());
          reply["vision_loaded"] = engine_->vision_encoder_loaded();
          reply["tp_markov_world_size"] = engine_->tp_markov_world_size();
          if (tiered_kv_) {
            const auto st = tiered_kv_->stats();
            reply["tiered_kv"] = {
                {"l1_used_bytes", st.l1_bytes_used},
                {"l2_used_bytes", st.l2_bytes_used},
                {"l3_used_bytes", st.l3_bytes_used},
                {"l1_hits", st.l1_hits},
                {"l2_hits", st.l2_hits},
                {"l3_hits", st.l3_hits},
                {"evictions_l1_to_l2", st.evictions_l1_to_l2},
                {"evictions_l2_to_l3", st.evictions_l2_to_l3},
                {"preloads_completed", st.preloads_completed},
            };
          }
          if (logic_) {
            reply["logic_plugin"] =
                nlohmann::json::parse(logic_->status_json());
          }
#ifdef UMM_INKLING2_HAS_FUSED_INDEXER
          reply["sparse_indexer"] = {
              {"compiled", true},
              {"enabled", sparse_topk_ > 0},
              {"default_topk", sparse_topk_},
              {"token_topk", kv_cache::si4::kTopK},
              {"block_topk", kv_cache::si4::kBlockTopK},
          };
#else
          reply["sparse_indexer"] = {
              {"compiled", false},
              {"enabled", false},
              {"default_topk", 0},
          };
#endif
        } else if (op == "reload_logic_so") {
          const std::string path = req.value("so_path", "");
          const std::string sha = req.value("expected_sha256", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto t0 = std::chrono::steady_clock::now();
          const bool committed = logic_->reload_logic_so(path, sha);
          const double reload_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          const uint64_t drained = logic_->drain_retired_handles();
          const auto* plugin = logic_->active();
          reply = {
              {"status", committed ? "committed" : "rejected"},
              {"committed", committed},
              {"logic_generation", logic_->generation()},
              {"logic_abi_tag",
               plugin && plugin->logic_abi_tag ? plugin->logic_abi_tag : ""},
              {"policy_revision", plugin ? plugin->policy_revision : 0},
              {"reload_ms", reload_ms},
              {"drained_handles", drained},
              {"error", committed ? "" : logic_->last_error()},
              {"stage", "inkling2"},
          };
        } else if (op == "rollback_logic_so") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto t0 = std::chrono::steady_clock::now();
          const bool committed = logic_->rollback_logic_so();
          const double rollback_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          const uint64_t drained = logic_->drain_retired_handles();
          const auto* plugin = logic_->active();
          reply = {
              {"status", committed ? "committed" : "rejected"},
              {"committed", committed},
              {"logic_generation", logic_->generation()},
              {"logic_abi_tag",
               plugin && plugin->logic_abi_tag ? plugin->logic_abi_tag : ""},
              {"policy_revision", plugin ? plugin->policy_revision : 0},
              {"rollback_ms", rollback_ms},
              {"drained_handles", drained},
              {"error", committed ? "" : logic_->last_error()},
              {"stage", "inkling2"},
          };
        } else if (op == "sparse_indexer_bench" ||
                   op == "sparse_indexer_probe") {
          const int seq_len = req.value("seq_len", 8192);
          const int fallback_topk =
#ifdef UMM_INKLING2_HAS_FUSED_INDEXER
              kv_cache::si4::kBlockTopK;
#else
              2048;
#endif
          const int default_topk =
              sparse_topk_ > 0 ? sparse_topk_ : fallback_topk;
          const int topk = req.value("topk", default_topk);
          std::lock_guard<std::mutex> lock(*engine_mu_);
#ifdef UMM_INKLING2_HAS_FUSED_INDEXER
          const SparseBenchResult bench =
              run_sparse_indexer_bench(gpu_, seq_len, topk);
          reply = {
              {"status", bench.ok ? "ok" : "error"},
              {"seq_len", bench.seq_len},
              {"topk", bench.topk},
              {"blocks", bench.blocks},
              {"compared", bench.compared},
              {"matched", bench.matched},
              {"elapsed_us", bench.elapsed_us},
              {"recall_ok", bench.recall_ok},
              {"workspace_bytes", bench.workspace_bytes},
              {"error", bench.error},
              {"stage", "inkling2"},
          };
#else
          reply = {
              {"status", "unavailable"},
              {"committed", false},
              {"seq_len", seq_len},
              {"topk", topk},
              {"error", "sparse indexer not compiled into this build "
                        "(UMM_INKLING2_HAS_FUSED_INDEXER)"},
              {"stage", "inkling2"},
          };
#endif
        } else if (op == "reload_cubin") {
          const std::string path = req.value("cubin_path", "");
          const std::string sha = req.value("expected_sha256", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = hot_reload_result_json(
              engine_->reload_kernels_cubin(path, sha));
          reply["stage"] = "inkling2";
        } else if (op == "rollback") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = hot_reload_result_json(engine_->rollback_kernels_cubin());
          reply["stage"] = "inkling2";
        } else if (op == "preload_prefix") {
          const std::string prompt = req.value("prompt", "");
          inkling2::ChatMessage cm;
          cm.role = req.value("role", "system");
          cm.parts.push_back(inkling2::ChatPart{"text", prompt});
          const std::vector<int> ids = tokenizer_->render_chat({cm}, effort_);
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const int cached = engine_->preload_prefix(ids, use_mtp_);
          int tiered_exported = 0;
          if (tiered_kv_) {
            tiered_exported =
                export_prefix_pages_to_tiered_kv(*engine_, *tiered_kv_, ids);
          }
          reply = {{"status", "ok"},
                   {"cached_tokens", cached},
                   {"tiered_exported_pages", tiered_exported},
                   {"prompt_tokens", static_cast<int>(ids.size())}};
        } else if (op == "visual_session_stats") {
          const std::string sid = req.value("session_id", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto st = engine_->stream_visual_stats(sid);
          reply = {
              {"status", st.session_id.empty() ? "not_found" : "ok"},
              {"session_id", st.session_id},
              {"frames_ingested", st.frames_ingested},
              {"cur_tokens", st.cur_tokens},
              {"prefix_tokens", st.prefix_tokens},
              {"budget_tokens", st.budget_tokens},
              {"compactions", st.compactions},
              {"evicted_tokens", st.evicted_tokens},
              {"over_base_max", st.over_base_max},
              {"last_vision_ms", st.last_vision_ms},
              {"last_prefill_ms", st.last_prefill_ms},
              {"last_compact_ms", st.last_compact_ms},
              {"last_entropy_mass", st.last_entropy_mass},
              {"committed_turns", st.committed_turns},
              {"resident_tier", st.resident_tier},
              {"offload_bytes", st.offload_bytes},
              {"last_offload_ms", st.last_offload_ms},
              {"last_reload_ms", st.last_reload_ms},
              {"live_frames_injected", st.live_frames_injected},
              {"stage", "inkling2"},
          };
        } else if (op == "visual_live_append") {
          // Wave 140: Full-duplex non-blocking live video append!
          // Decodes the incoming frame on the control thread (never stalling
          // GPU decode). If the engine is idle, appends directly into
          // visual_shared KV (~11.4 ms). If the engine is actively decoding,
          // queues into the lock-free mailbox in <1 ms for mid-decode
          // injection at the very next ~8 ms decode block boundary!
          const std::string sid = req.value("session_id", "");
          const std::string image_url = req.value("image_url", "");
          const std::string meta = req.value("meta", "[Live video frame]");
          const std::string sys_prompt = req.value(
              "system_prompt",
              "You are a real-time multimodal assistant watching the user's live screen.");
          const std::string tools_json = req.value("tools_json", "");
          if (sid.empty() || image_url.empty()) {
            throw std::runtime_error(
                "visual_live_append requires non-empty session_id and image_url");
          }
          const inkling2::ImageInput frame_img = decode_inkling_image(image_url);
          std::string idle_s =
              "<|message_user|><|content_image|><|unused_200054|><|end_message|>";
          if (!meta.empty()) {
            idle_s += "<|message_user|><|content_text|>" + meta + "<|end_message|>";
          }
          // Always close any in-progress thinking/text block with `<|end_message|>`
          // BEFORE injecting the live screen update so raw chain-of-thought can
          // NEVER leak into the resumed `<|content_text|>` channel!
          std::string live_s =
              "<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|>"
              "<|message_user|><|content_text|>[CURRENT SCREEN UPDATED LIVE";
          if (!meta.empty()) live_s += ": " + meta;
          live_s +=
              "] The screen just changed! Immediately acknowledge this new frame's content "
              "(any new alert/text/color/UI) in the user's language and continue responding."
              "<|end_message|><|message_model|><|content_text|>";
          const int64_t frame_seq = req.value("frame_seq", int64_t{0});

          std::unique_lock<std::mutex> lk(*engine_mu_, std::try_to_lock);
          if (lk.owns_lock()) {
            if (engine_->stream_visual_stats(sid).session_id.empty()) {
              const auto sys_ids = build_system_prefix_ids(
                  *tokenizer_, sys_prompt, tools_json, effort_);
              inkling2::Engine::StreamVisualMemoryConfig cfg;
              int req_budget = req.value("budget_tokens", 8192);
              const char* full_ctx_env = std::getenv("UMM_STREAM_FULL_CTX");
              const bool promote_legacy =
                  (full_ctx_env == nullptr) || (std::string_view(full_ctx_env) != "0");
              if (promote_legacy && req_budget <= 4096) req_budget = 8192;
              cfg.budget_tokens = std::max(2048, req_budget);
              cfg.recent_window = (cfg.budget_tokens >= 24576)
                                      ? 6144
                                      : ((cfg.budget_tokens >= 16384)
                                             ? 4608
                                             : std::clamp(cfg.budget_tokens / 4, 512, 2048));
              cfg.min_recent_visual_chunks =
                  (cfg.budget_tokens >= 24576) ? 4
                                               : ((cfg.budget_tokens >= 8192) ? 2 : 1);
              cfg.sink_tokens = 8;
              cfg.nonvis_scale = (cfg.budget_tokens >= 8192) ? 1.0f : 0.0f;
              cfg.vnorm_pow = 1.0f;
              cfg.gate_pow = 1.0f;
              cfg.snorm_pow = 0.5f;
              cfg.shared_all = true;
              engine_->stream_visual_reset(sid, sys_ids, cfg);
            }
            const auto st = engine_->stream_visual_append_frame(
                sid, tokenizer_->encode(idle_s), frame_img);
            std::cerr << "inkling2 visual_live_append mode=idle_direct sid=" << sid
                      << " seq=" << frame_seq
                      << " frames=" << st.frames_ingested
                      << " cur_tokens=" << st.cur_tokens << "/" << st.budget_tokens
                      << " compactions=" << st.compactions
                      << " evicted=" << st.evicted_tokens
                      << " over_base_max=" << st.over_base_max
                      << " vision_ms=" << std::fixed << std::setprecision(2)
                      << st.last_vision_ms << " prefill_ms=" << st.last_prefill_ms
                      << " compact_ms=" << st.last_compact_ms << "\n";
            reply = {
                {"status", "ok"},
                {"mode", "idle_direct"},
                {"session_id", st.session_id},
                {"frame_seq", frame_seq},
                {"frames_ingested", st.frames_ingested},
                {"live_frames_injected", st.live_frames_injected},
                {"cur_tokens", st.cur_tokens},
                {"budget_tokens", st.budget_tokens},
                {"compactions", st.compactions},
                {"evicted_tokens", st.evicted_tokens},
                {"over_base_max", st.over_base_max},
                {"last_vision_ms", st.last_vision_ms},
                {"last_prefill_ms", st.last_prefill_ms},
                {"last_compact_ms", st.last_compact_ms},
                {"stage", "inkling2"},
            };
          } else {
            const uint64_t seq = engine_->enqueue_live_visual_frame(
                sid, tokenizer_->encode(live_s), frame_img);
            std::cerr << "inkling2 visual_live_append mode=live_mid_decode_queued sid="
                      << sid << " frame_seq=" << frame_seq << " seq=" << seq << "\n";
            reply = {
                {"status", "ok"},
                {"mode", "live_mid_decode_queued"},
                {"session_id", sid},
                {"frame_seq", frame_seq},
                {"seq", seq},
                {"stage", "inkling2"},
            };
          }
        } else if (op == "visual_session_offload") {
          const std::string sid = req.value("session_id", "");
          const bool spill_l3 = req.value("spill_to_l3", false);
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto st = engine_->stream_visual_offload(sid, spill_l3);
          reply = {
              {"status", "ok"},
              {"session_id", st.session_id},
              {"cur_tokens", st.cur_tokens},
              {"committed_turns", st.committed_turns},
              {"resident_tier", st.resident_tier},
              {"offload_bytes", st.offload_bytes},
              {"last_offload_ms", st.last_offload_ms},
              {"stage", "inkling2"},
          };
        } else if (op == "visual_session_fork") {
          const std::string src_sid = req.value("src_session_id", "");
          const std::string dst_sid = req.value("dst_session_id", "");
          if (src_sid.empty() || dst_sid.empty()) {
            throw std::runtime_error(
                "visual_session_fork requires src_session_id and dst_session_id");
          }
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const auto st = engine_->stream_visual_fork(src_sid, dst_sid);
          reply = {
              {"status", "ok"},
              {"src_session_id", src_sid},
              {"session_id", st.session_id},
              {"frames_ingested", st.frames_ingested},
              {"cur_tokens", st.cur_tokens},
              {"budget_tokens", st.budget_tokens},
              {"committed_turns", st.committed_turns},
              {"resident_tier", st.resident_tier},
              {"last_reload_ms", st.last_reload_ms},
              {"stage", "inkling2"},
          };
        } else if (op == "kv_export_ipc") {
          // Wave 162 Tier 2: Export same-model physical HBM3 KV slab over Hopper NVLink CUDA IPC.
          const std::string sid = req.value("session_id", "");
          if (sid.empty()) {
            throw std::runtime_error("kv_export_ipc requires session_id");
          }
          std::unique_lock<std::mutex> lk(*engine_mu_, std::try_to_lock);
          if (!lk.owns_lock()) {
            const bool wait_idle = req.value("wait_idle", false);
            if (!wait_idle) {
              reply = {{"status", "busy"}, {"session_id", sid}, {"stage", "inkling2"}};
              const std::string out = reply.dump();
              zmq_send(sock_, out.data(), out.size(), 0);
              continue;
            }
            lk.lock();
          }
          const auto desc = engine_->stream_visual_export_ipc(sid);
          reply = {
              {"status", "ok"},
              {"session_id", sid},
              {"ipc_handle_hex", desc.ipc_handle_hex},
              {"src_gpu", desc.src_gpu},
              {"cur_tokens", desc.cur_tokens},
              {"frames_ingested", desc.frames_ingested},
              {"committed_turns", desc.committed_turns},
              {"fp8_kv", desc.fp8_kv},
              {"has_mtp", desc.has_mtp},
              {"has_dflash2", desc.has_dflash2},
              {"total_bytes", desc.total_bytes},
              {"total_saved_pages", desc.total_saved_pages},
              {"slot_saved_blocks", desc.slot_saved_blocks},
              {"transfer_ms", desc.transfer_ms},
              {"stage", "inkling2"},
          };
        } else if (op == "kv_import_ipc") {
          // Wave 162 Tier 2: Import peer GPU's same-model KV slab over NVLink P2P (<0.5 ms).
          const std::string dst_sid = req.value("session_id", "");
          if (dst_sid.empty()) {
            throw std::runtime_error("kv_import_ipc requires session_id");
          }
          std::unique_lock<std::mutex> lk(*engine_mu_, std::try_to_lock);
          if (!lk.owns_lock()) {
            const bool wait_idle = req.value("wait_idle", false);
            if (!wait_idle) {
              reply = {{"status", "busy"}, {"session_id", dst_sid}, {"stage", "inkling2"}};
              const std::string out = reply.dump();
              zmq_send(sock_, out.data(), out.size(), 0);
              continue;
            }
            lk.lock();
          }
          inkling2::Engine::KvIpcDescriptor desc;
          desc.ipc_handle_hex = req.value("ipc_handle_hex", "");
          desc.src_gpu = req.value("src_gpu", 0);
          desc.cur_tokens = req.value("cur_tokens", 0);
          desc.frames_ingested = req.value("frames_ingested", 0);
          desc.committed_turns = req.value("committed_turns", 0);
          desc.fp8_kv = req.value("fp8_kv", false);
          desc.has_mtp = req.value("has_mtp", false);
          desc.has_dflash2 = req.value("has_dflash2", false);
          desc.total_bytes = req.value("total_bytes", size_t{0});
          desc.total_saved_pages = req.value("total_saved_pages", size_t{0});
          if (req.contains("slot_saved_blocks") && req["slot_saved_blocks"].is_array()) {
            desc.slot_saved_blocks = req["slot_saved_blocks"].get<std::vector<int>>();
          }
          inkling2::Engine::StreamVisualMemoryConfig cfg;
          cfg.budget_tokens = std::max(2048, req.value("budget_tokens", 8192));
          cfg.recent_window = (cfg.budget_tokens >= 16384)
                                  ? 4608
                                  : std::clamp(cfg.budget_tokens / 4, 512, 2048);
          cfg.min_recent_visual_chunks = (cfg.budget_tokens >= 8192) ? 2 : 1;
          cfg.sink_tokens = 8;
          cfg.nonvis_scale = (cfg.budget_tokens >= 8192) ? 1.0f : 0.0f;
          cfg.shared_all = true;
          const auto st = engine_->stream_visual_import_ipc(dst_sid, desc, cfg);
          std::cerr << "inkling2 kv_import_ipc sid=" << dst_sid
                    << " src_gpu=" << desc.src_gpu
                    << " dst_gpu=" << gpu_
                    << " cur_tokens=" << st.cur_tokens
                    << " bytes=" << desc.total_bytes
                    << " import_ms=" << std::fixed << std::setprecision(2)
                    << st.last_reload_ms << "\n";
          reply = {
              {"status", "ok"},
              {"session_id", st.session_id},
              {"src_gpu", desc.src_gpu},
              {"dst_gpu", gpu_},
              {"cur_tokens", st.cur_tokens},
              {"frames_ingested", st.frames_ingested},
              {"committed_turns", st.committed_turns},
              {"total_bytes", desc.total_bytes},
              {"import_ms", st.last_reload_ms},
              {"stage", "inkling2"},
          };
        } else {
          reply = {{"status", "rejected"},
                   {"committed", false},
                   {"error", "unsupported op: " + op}};
        }
      } catch (const std::exception& e) {
        reply = {{"status", "rejected"},
                 {"committed", false},
                 {"error", e.what()}};
      }

      const std::string out = reply.dump();
      zmq_send(sock_, out.data(), out.size(), 0);
    }
  }

  std::shared_ptr<inkling2::Engine> engine_;
  std::shared_ptr<inkling2::InklingTokenizer> tokenizer_;
  std::shared_ptr<kv_cache::TieredPagedKvCache> tiered_kv_;
  std::shared_ptr<std::mutex> engine_mu_;
  std::shared_ptr<inkling2::InklingLogicHotLoader> logic_;
  std::string endpoint_;
  int gpu_ = 0;
  bool use_mtp_ = false;
  float effort_ = 0.0f;
  int sparse_topk_ = 0;
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace

CancellableComputeFn make_compute(const StageOptions& options) {
  require_inkling2_paths(options.model_dir, options.inkling_mtp);
  const int gpu = options.gpu;
  const int max_seq = options.max_seq > 0 ? options.max_seq : kDefaultMaxSeq;
  const int default_tokens =
      options.max_new_tokens > 0 ? options.max_new_tokens : kDefaultMaxNewTokens;
  const bool use_mtp = options.inkling_mtp;
  const float effort = options.inkling_effort;

  auto tokenizer =
      std::make_shared<inkling2::InklingTokenizer>(options.model_dir);
  std::vector<int> tp_gpus;
  if (!options.tp_gpus.empty()) {
    std::stringstream ss(options.tp_gpus);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) {
        tp_gpus.push_back(parse_stage_int(tok, "--tp-gpus"));
      }
    }
  }
  std::shared_ptr<inkling2::Engine> engine;
  if (tp_gpus.size() >= 2) {
    engine = std::make_shared<inkling2::Engine>(
        options.model_dir, tp_gpus, max_seq, use_mtp, /*use_cuda_graph=*/true);
    std::cerr << "inkling2 Full-Model NVSwitch TP enabled world_size="
              << engine->full_tp_world_size() << " tp_gpus="
              << options.tp_gpus << std::endl;
  } else {
    engine = std::make_shared<inkling2::Engine>(
        options.model_dir, gpu, max_seq, use_mtp, /*use_cuda_graph=*/true);
  }
  auto engine_mu = std::make_shared<std::mutex>();

  // P3c stateless decode logic hot loader. The builtin vtable is active until
  // a verified reload or --logic-plugin-so startup load swaps it.
  auto logic = std::make_shared<inkling2::InklingLogicHotLoader>();
  if (!options.logic_plugin_so.empty()) {
    bool sha_ok = false;
    const std::string sha =
        inkling2::InklingLogicHotLoader::sha256_file_hex(
            options.logic_plugin_so, sha_ok);
    if (!sha_ok ||
        !logic->reload_logic_so(options.logic_plugin_so, sha)) {
      throw std::runtime_error("failed to load --logic-plugin-so " +
                               options.logic_plugin_so + ": " +
                               logic->last_error());
    }
    logic->drain_retired_handles();
    std::cerr << "inkling2 logic plugin loaded path="
              << options.logic_plugin_so << " gen=" << logic->generation()
              << std::endl;
  }

  // Initialize optional 3-tier L1(HBM3)/L2(Pinned RAM)/L3(NVMe Disk)
  // PagedAttention backing pool when UMM_KV_L3_DIR or UMM_KV_L2_MB is set.
  std::shared_ptr<kv_cache::TieredPagedKvCache> tiered_kv;
  if (std::getenv("UMM_KV_L3_DIR") || std::getenv("UMM_KV_L2_MB")) {
    auto kv_cfg = kv_cache::TieredKvConfig::from_env(
        kv_cache::TieredKvConfig::inkling2_default());
    kv_cfg.cuda_device = gpu;
    kv_cfg.fp8_kv = engine->kv_page_geometry().fp8_kv;
    tiered_kv = std::make_shared<kv_cache::TieredPagedKvCache>(kv_cfg);
  }

  std::shared_ptr<InklingControlServer> control_server;
  if (!options.kernel_reload_endpoint.empty()) {
    control_server = std::make_shared<InklingControlServer>(
        engine, tokenizer, tiered_kv, engine_mu, logic,
        options.kernel_reload_endpoint, gpu, use_mtp, effort,
        options.sparse_indexer_topk);
  }

  return [tokenizer, engine, tiered_kv, engine_mu, control_server, logic, gpu,
          max_seq, default_tokens, use_mtp, effort](const Value& work,
                                                     const AbortCheck& aborted) {
    (void)control_server;
    const auto started = std::chrono::steady_clock::now();
    const std::string req_id = bound_request_id();
    if (cudaSetDevice(gpu) != cudaSuccess) {
      throw ProtocolError("cudaSetDevice(" + std::to_string(gpu) + ") failed");
    }
    AbortTracker tracker(aborted);
    if (tracker()) {
      log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                      "before_generate", tracker, started);
      throw RequestAborted("aborted before inkling2 generate");
    }

    const OmniWork input = parse_qwen38_work(work);
    const Value::Map& params = bound_request_params();
    const int max_new_tokens =
        resolve_max_new_tokens(params, default_tokens, max_seq);

    // Wave 133: Continuous Streaming Visual KV Memory (PR #1 `visual_shared`)
    // dispatched via strongly-typed `visual_session_op` param.
    auto param_str = [&](const char* k, const std::string& def = "") -> std::string {
      auto it = params.find(k);
      if (it != params.end() && it->second.is_str()) return it->second.as_str();
      return def;
    };
    auto param_int = [&](const char* k, int def) -> int {
      auto it = params.find(k);
      if (it != params.end() && it->second.is_int()) return static_cast<int>(it->second.as_int());
      return def;
    };
    auto param_float = [&](const char* k, float def) -> float {
      auto it = params.find(k);
      if (it != params.end() && (it->second.is_float() || it->second.is_int())) {
        return static_cast<float>(it->second.as_double());
      }
      return def;
    };
    auto param_bool = [&](const char* k, bool def) -> bool {
      auto it = params.find(k);
      if (it == params.end()) return def;
      if (it->second.is_bool()) return it->second.as_bool();
      if (it->second.is_int()) return it->second.as_int() != 0;
      return def;
    };

    const std::string vs_op = param_str("visual_session_op");
    if (!vs_op.empty()) {
      const std::string sid = param_str("visual_session_id", req_id);
      auto make_vs_cfg = [&]() {
        inkling2::Engine::StreamVisualMemoryConfig cfg;
        const int full_default = std::max(1024, max_seq - 4096);
        int req_budget = param_int("visual_budget_tokens", 8192);
        const char* full_ctx_env = std::getenv("UMM_STREAM_FULL_CTX");
        const bool promote_legacy =
            (full_ctx_env == nullptr) || (std::string_view(full_ctx_env) != "0");
        if (promote_legacy && req_budget <= 4096) {
          // Promote legacy 4K default to 8K rolling window so recent frames +
          // active conversation stay sharp without unbounded 50K+ frame pileup.
          req_budget = 8192;
        }
        cfg.budget_tokens = std::clamp(req_budget, 2048, full_default);
        const int default_recent =
            (cfg.budget_tokens >= 24576)
                ? 6144
                : ((cfg.budget_tokens >= 16384)
                       ? 4608
                       : std::clamp(cfg.budget_tokens / 4, 512, 2048));
        cfg.recent_window = param_int("visual_recent_window", default_recent);
        cfg.min_recent_visual_chunks = param_int(
            "visual_min_recent_visual_chunks",
            (cfg.budget_tokens >= 24576) ? 4
                                         : ((cfg.budget_tokens >= 8192) ? 2 : 1));
        cfg.sink_tokens = param_int("visual_sink_tokens", 8);
        cfg.nonvis_scale = param_float("visual_nonvis_scale",
                                       cfg.budget_tokens >= 8192 ? 1.0f : 0.0f);
        cfg.vnorm_pow = param_float("visual_vnorm_pow", 1.0f);
        cfg.gate_pow = param_float("visual_gate_pow", 1.0f);
        cfg.snorm_pow = param_float("visual_snorm_pow", 0.5f);
        cfg.shared_all = true;
        return cfg;
      };
      auto stats_to_json = [](const inkling2::Engine::StreamVisualMemoryStats& st) {
        return nlohmann::json{
            {"session_id", st.session_id},
            {"frames_ingested", st.frames_ingested},
            {"cur_tokens", st.cur_tokens},
            {"prefix_tokens", st.prefix_tokens},
            {"budget_tokens", st.budget_tokens},
            {"compactions", st.compactions},
            {"evicted_tokens", st.evicted_tokens},
            {"over_base_max", st.over_base_max},
            {"last_vision_ms", st.last_vision_ms},
            {"last_prefill_ms", st.last_prefill_ms},
            {"last_compact_ms", st.last_compact_ms},
            {"last_entropy_mass", st.last_entropy_mass},
            {"committed_turns", st.committed_turns},
            {"resident_tier", st.resident_tier},
            {"offload_bytes", st.offload_bytes},
            {"last_offload_ms", st.last_offload_ms},
            {"last_reload_ms", st.last_reload_ms},
            {"live_frames_injected", st.live_frames_injected},
        }.dump();
      };
      auto build_sys_ids = [&]() {
        std::string sys = param_str("visual_system_prompt", input.text);
        if (sys.empty()) {
          for (const auto& m : input.messages) {
            if (m.role == "system" && !m.text.empty()) {
              sys = m.text;
              break;
            }
          }
        }
        if (sys.empty()) {
          sys = "You are a real-time macOS computer assistant watching the user's live screen.";
        }
        const std::string tools_json = param_str("visual_tools_json");
        std::string rendered;
        if (!tools_json.empty()) {
          rendered += "<|message_system|>tool_declare<|content_xml|>" +
                      tools_json + "<|end_message|>";
        }
        rendered +=
            "<|message_system|><|content_text|>" + sys + "<|end_message|>";
        char num[32];
        if (effort == 0.0f) {
          std::snprintf(num, sizeof(num), "0");
        } else {
          std::snprintf(num, sizeof(num), "%g", static_cast<double>(effort));
        }
        rendered += "<|message_system|><|content_text|>Thinking effort level: " +
                    std::string(num) + "<|end_message|>";
        return tokenizer->encode(rendered);
      };
      auto build_frame_ids = [&](const std::string& meta,
                                 const std::string& tool_role_name = "") {
        std::string rtok = tool_role_name.empty()
                               ? std::string("<|message_user|>")
                               : ("<|message_tool|>" + tool_role_name);
        std::string s = rtok + "<|content_image|><|unused_200054|><|end_message|>";
        if (!meta.empty()) {
          s += rtok + "<|content_text|>" + meta + "<|end_message|>";
        }
        return tokenizer->encode(s);
      };

      if (vs_op == "drop") {
        std::lock_guard<std::mutex> lock(*engine_mu);
        engine->stream_visual_drop(sid);
        return omni_result("{\"dropped\":true}", 0, 0.0, 0.0, "stop");
      }

      if (vs_op == "offload") {
        const bool spill_l3 = param_int("spill_to_l3", 0) != 0;
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_offload(sid, spill_l3);
        std::cerr << "inkling2 stream_kv offload sid=" << sid
                  << " cur_tokens=" << st.cur_tokens
                  << " tier=" << st.resident_tier
                  << " bytes=" << st.offload_bytes
                  << " offload_ms=" << std::fixed << std::setprecision(2)
                  << st.last_offload_ms << "\n";
        return omni_result(stats_to_json(st), 0, st.last_offload_ms, 0.0, "stop");
      }

      if (vs_op == "fork") {
        const std::string src_sid = param_str("visual_fork_src_session_id");
        if (src_sid.empty()) {
          throw ProtocolError(
              "visual_session_op=fork requires visual_fork_src_session_id");
        }
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_fork(src_sid, sid);
        std::cerr << "inkling2 stream_kv fork src=" << src_sid << " dst=" << sid
                  << " cur_tokens=" << st.cur_tokens
                  << " fork_ms=" << std::fixed << std::setprecision(2)
                  << st.last_reload_ms << "\n";
        return omni_result(stats_to_json(st), 0, st.last_reload_ms, 0.0, "stop");
      }

      if (vs_op == "append_text") {
        std::string txt = input.text;
        if (txt.empty() && !input.messages.empty()) {
          txt = input.messages.back().text;
        }
        if (txt.empty()) {
          throw ProtocolError("visual_session_op=append_text requires non-empty text");
        }
        const std::vector<int> t_ids = tokenizer->encode(
            "<|message_user|><|content_text|>" + txt + "<|end_message|>");
        std::lock_guard<std::mutex> lock(*engine_mu);
        if (engine->stream_visual_stats(sid).session_id.empty()) {
          engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
        }
        const auto st = engine->stream_visual_append_text(sid, t_ids);
        std::cerr << "inkling2 stream_kv append_text sid=" << sid
                  << " added=" << t_ids.size()
                  << " cur_tokens=" << st.cur_tokens << "/" << st.budget_tokens
                  << " tier=" << st.resident_tier
                  << " prefill_ms=" << std::fixed << std::setprecision(2)
                  << st.last_prefill_ms << "\n";
        return omni_result(stats_to_json(st), 0, st.last_prefill_ms, 0.0, "stop");
      }

      if (vs_op == "reset") {
        const auto sys_ids = build_sys_ids();
        const auto cfg = make_vs_cfg();
        std::lock_guard<std::mutex> lock(*engine_mu);
        const auto st = engine->stream_visual_reset(sid, sys_ids, cfg);
        std::cerr << "inkling2 visual_shared reset sid=" << sid
                  << " prefix=" << st.prefix_tokens
                  << " budget=" << st.budget_tokens
                  << " prefill_ms=" << st.last_prefill_ms << "\n";
        return omni_result(stats_to_json(st), 0, st.last_prefill_ms, 0.0, "stop");
      }

      if (vs_op == "append_frame") {
        if (input.image_url.empty()) {
          throw ProtocolError("visual_session_op=append_frame requires image_url");
        }
        const inkling2::ImageInput frame_img = decode_inkling_image(input.image_url);
        const std::string meta = !input.text.empty()
                                     ? input.text
                                     : param_str("visual_frame_meta", "[Live screen frame]");
        const auto frame_ids = build_frame_ids(meta);
        std::lock_guard<std::mutex> lock(*engine_mu);
        if (engine->stream_visual_stats(sid).session_id.empty()) {
          engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
        }
        const auto st = engine->stream_visual_append_frame(sid, frame_ids, frame_img);
        std::cerr << "inkling2 visual_shared append sid=" << sid
                  << " frames=" << st.frames_ingested
                  << " cur_tokens=" << st.cur_tokens << "/" << st.budget_tokens
                  << " compactions=" << st.compactions
                  << " evicted=" << st.evicted_tokens
                  << " over_base_max=" << st.over_base_max
                  << " vision_ms=" << std::fixed << std::setprecision(2) << st.last_vision_ms
                  << " prefill_ms=" << st.last_prefill_ms
                  << " compact_ms=" << st.last_compact_ms << "\n";
        return omni_result(stats_to_json(st), 0, st.last_prefill_ms, 0.0, "stop");
      }

      if (vs_op == "query") {
        // Optional simultaneous frame attachment before querying.
        inkling2::ImageInput attached_img;
        bool has_attached = false;
        if (!input.image_url.empty()) {
          attached_img = decode_inkling_image(input.image_url);
          has_attached = true;
        }
        std::string qrendered;
        std::vector<std::pair<std::string, std::string>> turns;
        for (const auto& msg : input.messages) {
          if (msg.role == "system" || msg.text.empty()) continue;
          if (msg.role == "user" || msg.role == "assistant" || msg.role == "tool") {
            turns.emplace_back(msg.role, msg.text);
          }
        }
        if (turns.empty()) {
          std::string qtext = input.text;
          if (qtext.empty()) {
            qtext = "Describe what you see and take the next step.";
          }
          turns.emplace_back("user", std::move(qtext));
        } else if (!input.text.empty() && turns.back().first != "user" &&
                   turns.back().first != "tool") {
          turns.emplace_back("user", input.text);
        }
        const bool stream_commit = param_int("visual_stream_commit", 1) != 0;
        int prev_committed_turns = 0;
        {
          std::lock_guard<std::mutex> lock(*engine_mu);
          prev_committed_turns = engine->stream_visual_stats(sid).committed_turns;
        }
        // When committing turns into the unified 1M live KV stream, prior turns
        // are already resident in KV — only prefill the single latest turn!
        size_t start_idx = 0;
        if (stream_commit && prev_committed_turns > 0) {
          start_idx = turns.size() - 1;
        } else {
          start_idx = turns.size() > 12 ? (turns.size() - 12) : 0;
          size_t total_chars = 0;
          for (size_t i = turns.size(); i > start_idx; --i) {
            total_chars += turns[i - 1].second.size();
            if (total_chars > 3200 && i < turns.size()) {
              start_idx = i;
              break;
            }
          }
        }
        const std::string vs_sys = param_str("visual_system_prompt");
        const std::string vs_meta = param_str("visual_frame_meta");
        const std::string vs_tools = param_str("visual_tools_json");
        const std::string vs_tool_name = param_str("visual_tool_name");
        const bool has_native_tools = !vs_tools.empty();
        const bool is_sky_mode =
            has_native_tools || (vs_sys.find("<sky_cmd>") != std::string::npos);
        for (size_t i = start_idx; i < turns.size(); ++i) {
          const std::string& role = turns[i].first;
          const std::string& body = turns[i].second;
          if (role == "assistant") {
            qrendered += "<|message_model|><|content_text|>" + body +
                         "<|end_message|><|content_model_end_sampling|>";
          } else if (role == "tool" ||
                     (i + 1 == turns.size() && !vs_tool_name.empty())) {
            const std::string tname =
                vs_tool_name.empty() ? std::string("desktop") : vs_tool_name;
            qrendered += "<|message_tool|>" + tname + "<|content_text|>" + body;
            if (i + 1 == turns.size() && !vs_meta.empty() &&
                body.find("[CURRENT SCREEN") == std::string::npos) {
              qrendered += "\n" + vs_meta;
            }
            qrendered += "<|end_message|>";
          } else {
            // Re-anchor compact latest screen AX metadata inside the final user
            // turn so all 40 SWA layers (window=1024) stay grounded in exact
            // current coordinates even after dozens of visual_shared compactions.
            if (is_sky_mode && i + 1 == turns.size()) {
              std::string anchor =
                  has_native_tools
                      ? "[Sky: inspect the LATEST screen frame, ruler/AX coordinates, and any "
                        "screen_changed telemetry. Pass raw UTF-8 URLs (never %XX hex), batch "
                        "tools cleanly, never hallucinate unseen edits, and invoke tools immediately "
                        "unless this is pure visual Q&A.]"
                      : "[Sky: base your observation and coordinates strictly on the LATEST screen frame below, "
                        "verify previous action results, never repeat the exact same failed action, "
                        "and reply 1 short sentence + <sky_cmd>...</sky_cmd>]";
              if (!vs_meta.empty()) {
                anchor += "\n" + vs_meta;
              }
              qrendered += "<|message_user|><|content_text|>" + anchor + "\n" +
                           body + "<|end_message|>";
            } else {
              qrendered += "<|message_user|><|content_text|>" + body + "<|end_message|>";
            }
          }
        }
        const int tok_model = tokenizer->id_of("<|message_model|>");
        const int tok_text = tokenizer->id_of("<|content_text|>");
        const int tok_thinking = tokenizer->id_of("<|content_thinking|>");
        const int tok_end_msg = tokenizer->id_of("<|end_message|>");
        const int tok_invoke_tool_json =
            tokenizer->id_of("<|content_invoke_tool_json|>");
        const int tok_invoke_tool_text =
            tokenizer->id_of("<|content_invoke_tool_text|>");
        // Enable Inkling-2-Mini's native bounded thinking whenever effort > 0
        // (unless UMM_SKY_DIRECT_ANSWER=1 forces instant zero-thinking replies),
        // with per-request `reasoning_effort` override for same-model speculative
        // dual-branch verification (Branch A: "none", Branch B: "minimal").
        const char* direct_env = std::getenv("UMM_SKY_DIRECT_ANSWER");
        const std::string req_effort = param_str("reasoning_effort");
        const bool direct_sky =
            (!req_effort.empty())
                ? (req_effort == "none" || req_effort == "0" || req_effort == "off")
                : ((effort <= 0.0f) ||
                   (direct_env != nullptr && std::string_view(direct_env) == "1"));
        int max_thinking_tokens = 256;
        if (const char* tcap_env = std::getenv("UMM_SKY_MAX_THINKING_TOKENS");
            tcap_env != nullptr && *tcap_env != '\0') {
          try {
            max_thinking_tokens = std::clamp(std::stoi(tcap_env), 32, 1024);
          } catch (...) {
          }
        }
        if (req_effort == "minimal") {
          max_thinking_tokens = std::min(max_thinking_tokens, 64);
        }
        std::vector<int> q_ids = tokenizer->encode(qrendered);
        if (direct_sky && !has_native_tools && tok_model >= 0 && tok_text >= 0) {
          q_ids.push_back(tok_model);
          q_ids.push_back(tok_text);
        }
        // Wave 162 Tier 1A Hot Thought Steering: close an interrupted thinking
        // block cleanly on top of the hot KV prefix without dropping KV cache!
        const bool close_aborted_think =
            param_bool("visual_close_aborted_think", false);
        auto prepend_close_aborted = [&](std::vector<int>& dst) {
          if (!close_aborted_think) return;
          std::vector<int> closer;
          if (tok_end_msg >= 0) closer.push_back(tok_end_msg);
          if (tokenizer->eos_id() >= 0) closer.push_back(tokenizer->eos_id());
          if (!closer.empty()) {
            dst.insert(dst.begin(), closer.begin(), closer.end());
          }
        };

        enum class InkChannel {
          kNone,
          kModelHeader,
          kThinking,
          kText,
          kToolJson,
          kToolText,
        };
        InkChannel channel = (direct_sky && !has_native_tools)
                                 ? InkChannel::kText
                                 : InkChannel::kNone;
        std::string pending_utf8;
        std::string model_header_buf;
        std::string tool_payload_buf;
        std::string emitted_tool_blocks;
        std::string sky_tail;
        std::vector<int> visible_ids;
        int thinking_tokens = 0;
        int tool_tokens = 0;
        int tool_calls_emitted = 0;
        bool visible_cap_reached = false;
        bool thinking_capped = false;
        const StreamFn stream = bound_stream_fn();
        auto emit_stream_text = [&](const std::string& out_chunk) {
          if (out_chunk.empty()) return;
          Value::Map chunk;
          chunk["text"] = Value(out_chunk);
          Value value(std::move(chunk));
          if (stream) {
            stream(req_id, std::move(value));
          } else {
            emit_stage_stream(std::move(value));
          }
        };
        auto flush_native_tool_call = [&]() {
          const std::string name_hint =
              umminfer::serve_detail::trim_ascii(model_header_buf);
          const std::string payload =
              umminfer::serve_detail::trim_ascii(tool_payload_buf);
          model_header_buf.clear();
          tool_payload_buf.clear();
          if (payload.empty() && name_hint.empty()) return;
          std::vector<umminfer::serve_detail::SkyCommand> parsed_cmds;
          std::string parse_err;
          if (umminfer::serve_detail::parse_sky_tool_call_json(
                  name_hint, payload, parsed_cmds, parse_err) &&
              !parsed_cmds.empty()) {
            std::string block = "\n<sky_cmd>\n";
            for (const auto& c : parsed_cmds) {
              block += c.raw + "\n";
            }
            block += "</sky_cmd>\n";
            emitted_tool_blocks += block;
            tool_calls_emitted += static_cast<int>(parsed_cmds.size());
            emit_stream_text(block);
          } else {
            // Never silently drop malformed tool invocations: forward explicit
            // error tag so realtime_api's Agent Loop self-repairs immediately.
            std::string err_block =
                "\n<sky_cmd_error>" +
                (parse_err.empty() ? "invalid tool invocation" : parse_err) +
                "</sky_cmd_error>\n";
            emitted_tool_blocks += err_block;
            emit_stream_text(err_block);
          }
        };

        auto emit_token = [&](int id) -> bool {
          if (tracker()) return false;
          if (id == tok_end_msg) {
            if (channel == InkChannel::kToolJson ||
                channel == InkChannel::kToolText) {
              flush_native_tool_call();
            } else if (!pending_utf8.empty()) {
              const size_t safe = utf8_complete_prefix(pending_utf8);
              if (safe > 0) {
                emit_stream_text(pending_utf8.substr(0, safe));
              }
              pending_utf8.clear();
            }
            // Legacy direct-answer non-tool turns end on first <|end_message|>.
            // Native tool-calling & thinking turns can have multiple blocks
            // (<|content_thinking|> -> <|content_text|> -> <|content_invoke_tool_json|>)
            // and terminate cleanly on <|content_model_end_sampling|> (kEosId)!
            if (!has_native_tools && direct_sky && !visible_ids.empty()) {
              visible_cap_reached = true;
              return false;
            }
            channel = InkChannel::kNone;
            model_header_buf.clear();
            tool_payload_buf.clear();
            return true;
          }
          if (id == tok_model) {
            channel = InkChannel::kModelHeader;
            model_header_buf.clear();
            return true;
          }
          if (id == tok_thinking) {
            channel = InkChannel::kThinking;
            return true;
          }
          if (id == tok_text) {
            channel = InkChannel::kText;
            return true;
          }
          if (tok_invoke_tool_json >= 0 && id == tok_invoke_tool_json) {
            channel = InkChannel::kToolJson;
            tool_payload_buf.clear();
            return true;
          }
          if (tok_invoke_tool_text >= 0 && id == tok_invoke_tool_text) {
            channel = InkChannel::kToolText;
            tool_payload_buf.clear();
            return true;
          }
          if (channel == InkChannel::kModelHeader) {
            const std::string piece = tokenizer->decode({id}, /*skip_special=*/true);
            if (model_header_buf.size() < 96) model_header_buf += piece;
            return true;
          }
          if (channel == InkChannel::kThinking) {
            ++thinking_tokens;
            if (thinking_tokens >= max_thinking_tokens) {
              thinking_capped = true;
              visible_cap_reached = true;
              return false;
            }
            return true;
          }
          if (channel == InkChannel::kToolJson ||
              channel == InkChannel::kToolText) {
            ++tool_tokens;
            const std::string piece = tokenizer->decode({id}, /*skip_special=*/true);
            tool_payload_buf += piece;
            if (tool_tokens >= 1024) {
              flush_native_tool_call();
              visible_cap_reached = true;
              return false;
            }
            return true;
          }

          visible_ids.push_back(id);
          // Repetition-loop guard: abort immediately if the tail repeats any
          // 7..32-token span 2x OR 3..32-token span 3x.
          const size_t vn = visible_ids.size();
          size_t repeat_k = 0;
          const size_t max_k2 = std::min<size_t>(32, vn / 2);
          for (size_t k = 7; k <= max_k2; ++k) {
            bool match = true;
            for (size_t j = 0; j < k; ++j) {
              if (visible_ids[vn - k + j] != visible_ids[vn - 2 * k + j]) {
                match = false;
                break;
              }
            }
            if (match) {
              repeat_k = k;
              break;
            }
          }
          if (repeat_k == 0) {
            const size_t max_k3 = std::min<size_t>(32, vn / 3);
            for (size_t k = 3; k <= max_k3; ++k) {
              bool match = true;
              for (size_t j = 0; j < k; ++j) {
                const int a = visible_ids[vn - k + j];
                if (a != visible_ids[vn - 2 * k + j] ||
                    a != visible_ids[vn - 3 * k + j]) {
                  match = false;
                  break;
                }
              }
              if (match) {
                repeat_k = k;
                break;
              }
            }
          }
          if (repeat_k > 0) {
            visible_ids.resize(vn - repeat_k);
            visible_cap_reached = true;
            return false;
          }
          const std::string piece = tokenizer->decode({id}, /*skip_special=*/true);
          pending_utf8 += piece;
          const size_t safe = utf8_complete_prefix(pending_utf8);
          if (safe > 0) {
            const std::string out_chunk = pending_utf8.substr(0, safe);
            emit_stream_text(out_chunk);
            if (is_sky_mode) {
              sky_tail += out_chunk;
              if (sky_tail.size() > 32) {
                sky_tail.erase(0, sky_tail.size() - 32);
              }
            }
            pending_utf8.erase(0, safe);
          }
          if (is_sky_mode && !has_native_tools &&
              sky_tail.find("</sky_cmd>") != std::string::npos) {
            visible_cap_reached = true;
            return false;
          }
          if (effort > 0.0f &&
              static_cast<int>(visible_ids.size()) >= max_new_tokens) {
            visible_cap_reached = true;
            return false;
          }
          return true;
        };

        const int gen_max_tokens =
            (!direct_sky || has_native_tools)
                ? (max_new_tokens + max_thinking_tokens + 512)
                : max_new_tokens;
        inkling2::GenResult gen;
        inkling2::Engine::StreamVisualMemoryStats after_st;
        try {
          std::lock_guard<std::mutex> lock(*engine_mu);
          if (engine->stream_visual_stats(sid).session_id.empty()) {
            engine->stream_visual_reset(sid, build_sys_ids(), make_vs_cfg());
          }
          std::vector<int> fused_q_ids;
          const inkling2::ImageInput* fused_img = nullptr;
          if (has_attached) {
            const std::string meta = param_str("visual_frame_meta", "[CURRENT SCREEN]");
            const bool is_tool_turn =
                !vs_tool_name.empty() ||
                (!turns.empty() && turns.back().first == "tool");
            const std::string frame_tool_role =
                is_tool_turn
                    ? (vs_tool_name.empty() ? std::string("desktop") : vs_tool_name)
                    : std::string("");
            // Wave 154.2 True Single-Pass CUDA Fused Frame+Query: merge frame
            // tokens + query tokens into ONE forward_body pass instead of 2!
            fused_q_ids = build_frame_ids(is_tool_turn ? "" : meta, frame_tool_role);
            fused_q_ids.insert(fused_q_ids.end(), q_ids.begin(), q_ids.end());
            prepend_close_aborted(fused_q_ids);
            fused_img = &attached_img;
          } else {
            prepend_close_aborted(q_ids);
          }
          const std::vector<int>& run_q_ids = has_attached ? fused_q_ids : q_ids;
          auto abort_cb = [&tracker]() { return tracker(); };
          auto on_live_frame = [stream, req_id, &pending_utf8, &channel,
                                &model_header_buf, &tool_payload_buf,
                                &visible_ids](
                                   const inkling2::Engine::StreamVisualMemoryStats& lst) {
            std::cerr << "inkling2 visual_shared live_inject sid=" << lst.session_id
                      << " frames=" << lst.frames_ingested
                      << " live_injected=" << lst.live_frames_injected
                      << " cur_tokens=" << lst.cur_tokens << "/" << lst.budget_tokens
                      << " vision_ms=" << std::fixed << std::setprecision(2)
                      << lst.last_vision_ms << " prefill_ms=" << lst.last_prefill_ms
                      << "\n";
            // live_s closed the prior block with <|end_message|> and opened
            // <|message_model|><|content_text|>, so enter text channel cleanly.
            channel = InkChannel::kText;
            pending_utf8.clear();
            model_header_buf.clear();
            tool_payload_buf.clear();
            Value::Map chunk;
            chunk["text"] = Value(visible_ids.empty() ? "" : "\n");
            chunk["live_frame_injected"] = Value(true);
            chunk["frames_ingested"] = Value(static_cast<int64_t>(lst.frames_ingested));
            chunk["live_frames_injected"] =
                Value(static_cast<int64_t>(lst.live_frames_injected));
            chunk["cur_tokens"] = Value(static_cast<int64_t>(lst.cur_tokens));
            chunk["budget_tokens"] = Value(static_cast<int64_t>(lst.budget_tokens));
            Value value(std::move(chunk));
            if (stream) {
              stream(req_id, std::move(value));
            } else {
              emit_stage_stream(std::move(value));
            }
          };
          try {
            gen = engine->stream_visual_query(sid, run_q_ids, gen_max_tokens,
                                              /*use_mtp=*/use_mtp, emit_token,
                                              abort_cb, stream_commit,
                                              on_live_frame, fused_img);
          } catch (const inkling2::GenerationAborted&) {
            if (!visible_cap_reached || tracker()) throw;
          }
          // Zero-empty-reply thinking-cap recovery: if bounded thinking filled
          // max_thinking_tokens before emitting text or a tool call, open the
          // model text/tool response right on top of the committed thoughts!
          if (thinking_capped && visible_ids.empty() && tool_calls_emitted == 0 &&
              !tracker() && tok_model >= 0 && tok_text >= 0) {
            channel = InkChannel::kText;
            thinking_capped = false;
            visible_cap_reached = false;
            std::vector<int> ans_bridge;
            if (!stream_commit && tok_end_msg >= 0) {
              ans_bridge.push_back(tok_end_msg);
            }
            ans_bridge.push_back(tok_model);
            ans_bridge.push_back(tok_text);
            try {
              auto gen2 = engine->stream_visual_query(
                  sid, ans_bridge, max_new_tokens + 128, /*use_mtp=*/use_mtp,
                  emit_token, abort_cb, stream_commit, on_live_frame);
              gen.decode_ms += gen2.decode_ms;
              gen.decode_steps += gen2.decode_steps;
              gen.mtp_rounds += gen2.mtp_rounds;
              gen.mtp_accepted += gen2.mtp_accepted;
              gen.ids.insert(gen.ids.end(), gen2.ids.begin(), gen2.ids.end());
            } catch (const inkling2::GenerationAborted&) {
              if (!visible_cap_reached || tracker()) throw;
            }
          }
          // Flush any trailing unterminated native tool call if stopped by length.
          if ((channel == InkChannel::kToolJson ||
               channel == InkChannel::kToolText) &&
              !tool_payload_buf.empty()) {
            flush_native_tool_call();
          }
          after_st = engine->stream_visual_stats(sid);
        } catch (const inkling2::GenerationAborted& err) {
          if (!visible_cap_reached || tracker()) {
            throw RequestAborted(err.what());
          }
        }
        if (tracker()) throw RequestAborted("aborted during visual_shared query");
        const std::string visible_text = tokenizer->decode(visible_ids, true);
        const std::string text = visible_text + emitted_tool_blocks;
        const bool stopped_eos =
            !gen.ids.empty() && gen.ids.back() == tokenizer->eos_id();
        const double tok_s = gen.decode_ms > 0.0
                                 ? gen.decode_steps * 1000.0 / gen.decode_ms
                                 : 0.0;
        std::string preview = visible_text;
        std::replace(preview.begin(), preview.end(), '\n', ' ');
        if (preview.size() > 72) preview.resize(72);
        std::cerr << "inkling2 visual_shared query sid=" << sid
                  << " cached_visual_kv=" << gen.prefix_cache_hit_tokens
                  << " query_tokens=" << gen.prefill_tokens
                  << " cur_tokens=" << after_st.cur_tokens << "/" << after_st.budget_tokens
                  << " turns=" << after_st.committed_turns
                  << " tier=" << after_st.resident_tier
                  << " reload_ms=" << std::fixed << std::setprecision(2)
                  << after_st.last_reload_ms
                  << " prefill_ms=" << gen.prefill_ms
                  << " decode_ms=" << gen.decode_ms
                  << " visible_tokens=" << visible_ids.size()
                  << " thinking_tokens=" << thinking_tokens
                  << " tool_calls=" << tool_calls_emitted
                  << " mtp_rounds=" << gen.mtp_rounds
                  << " mtp_acc=" << gen.mtp_accepted
                  << " decode_tok_s=" << tok_s
                  << " preview=\"" << preview << "\"\n";
        return omni_result(text, static_cast<int>(gen.ids.size()),
                           gen.prefill_ms, gen.decode_ms,
                           stopped_eos ? "stop" : "length");
      }
      throw ProtocolError("unsupported visual_session_op: " + vs_op);
    }

    std::vector<inkling2::ImageInput> images;
    double video_decode_ms = 0.0;
    int video_frames = 0;
    if (!input.video_url.empty()) {
      // NS-05: shared bounded FFmpeg extractor (uniform/temporal selection,
      // 4/8/16 budgets) -> one Inkling ImageInput per selected frame. The
      // parser already rejects image_url + video_url in one turn.
      const auto t_video = std::chrono::steady_clock::now();
      const std::string video_bytes = load_video_bytes(input.video_url);
      const qwen38::VideoFrameSelection selection =
          inkling_video_selection(input.frame_selection);
      const qwen38::DecodedVideoFrames decoded =
          qwen38::decode_video_frames_bytes(video_bytes, selection);
      images = inkling_images_from_video_frames(decoded);
      video_frames = static_cast<int>(images.size());
      video_decode_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_video)
              .count();
      std::cerr << "inkling2 video input frames=" << video_frames
                << " policy="
                << (input.frame_selection.temporal ? "temporal" : "uniform")
                << " max_frames=" << input.frame_selection.max_frames
                << " decode_ms=" << std::fixed << std::setprecision(2)
                << video_decode_ms << "\n";
    } else if (!input.image_url.empty()) {
      images.push_back(decode_inkling_image(input.image_url));
    }
    const bool has_image = !images.empty();
    const std::vector<inkling2::ChatMessage> messages =
        build_inkling_messages(input, images.size());
    std::vector<int> prompt_ids = tokenizer->render_chat(messages, effort);
    const int tok_model = tokenizer->id_of("<|message_model|>");
    const int tok_text = tokenizer->id_of("<|content_text|>");
    const int tok_thinking = tokenizer->id_of("<|content_thinking|>");
    const int tok_end_msg = tokenizer->id_of("<|end_message|>");
    // When effort == 0 (interactive low-latency serving), prime the model
    // directly into <|message_model|><|content_text|> so it skips internal
    // <|content_thinking|> traces and emits clean user-facing prose from token 1.
    if (effort == 0.0f && tok_model >= 0 && tok_text >= 0) {
      prompt_ids.push_back(tok_model);
      prompt_ids.push_back(tok_text);
    }
    if (static_cast<int>(prompt_ids.size()) >= max_seq) {
      throw ProtocolError("prompt tokens exceed inkling2 max_seq");
    }

    // Proactively warm L3(NVMe) -> L2(Pinned RAM) -> L1 prefix pages whenever
    // the 3-tier PagedKV pool is active on text requests.
    kv_cache::PreloadResult preload_res{};
    if (tiered_kv && !has_image &&
        prompt_ids.size() >= static_cast<size_t>(inkling2::kKvBlockSize)) {
      auto handle = tiered_kv->preload_prefix(prompt_ids);
      preload_res = tiered_kv->await_preload(handle);
      if (!preload_res.block_table.empty()) {
        tiered_kv->release_sequence_blocks(preload_res.block_table);
      }
    }

    // Per-token UTF-8 streaming callback (exact Stage vlm_delta wire contract).
    // Filters internal <|content_thinking|>...<|end_message|> channel tokens so
    // private chain-of-thought never leaks into public SSE deltas or TTS audio.
    // active_plugin is read once per request under engine_mu_ and stays valid
    // for the whole generate: reload/rollback and handle drain also take that
    // mutex, so a retired vtable cannot be dlclosed mid-callback.
    std::string pending_utf8;
    std::vector<int> visible_ids;
    std::vector<int> all_gen_ids;
    int thinking_tokens = 0;
    bool in_thinking = false;
    bool visible_cap_reached = false;
    bool thinking_capped = false;
    int max_chat_thinking = (effort <= 0.35f) ? 512 : 1024;
    if (const char* tcap = std::getenv("UMM_CHAT_MAX_THINKING_TOKENS");
        tcap != nullptr && *tcap != '\0') {
      try {
        max_chat_thinking = std::clamp(std::stoi(tcap), 32, 4096);
      } catch (...) {
      }
    }
    const inkling2::InklingLogicPluginV1* active_plugin = nullptr;
    uint32_t plugin_stop_reason = 0;
    const StreamFn stream = bound_stream_fn();
    auto emit_token = [&tokenizer, &pending_utf8, &visible_ids, &all_gen_ids,
                       &thinking_tokens, &in_thinking, &visible_cap_reached,
                       &thinking_capped, &active_plugin, &tracker, stream,
                       req_id, tok_model, tok_thinking, tok_text, tok_end_msg,
                       max_new_tokens, max_chat_thinking, effort](int id) -> bool {
      if (tracker()) return false;
      all_gen_ids.push_back(id);
      // Host-owned channel state transitions.
      if (id == tok_thinking) {
        in_thinking = true;
      } else if (id == tok_text || id == tok_end_msg) {
        in_thinking = false;
      }
      // Live P3c vtable verdict. The host channel policy remains the
      // fail-closed baseline: the plugin can only add suppression, so the
      // builtin plugin yields byte-identical filtering.
      bool plugin_filtered = false;
      if (active_plugin != nullptr) {
        inkling2::InklingLogicInput logic_in{};
        logic_in.struct_size = sizeof(logic_in);
        logic_in.token = static_cast<uint32_t>(id);
        logic_in.eos_token_id =
            static_cast<uint32_t>(tokenizer->eos_id());
        logic_in.think_begin_id = static_cast<uint32_t>(tok_thinking);
        logic_in.think_end_id = static_cast<uint32_t>(tok_text);
        logic_in.in_thinking = in_thinking ? 1u : 0u;
        plugin_filtered = active_plugin->thinking_filter(&logic_in) != 0;
      }
      const bool host_filtered = id == tok_model || id == tok_thinking ||
                                 id == tok_text || id == tok_end_msg ||
                                 in_thinking;
      if (host_filtered || plugin_filtered) {
        if (in_thinking && id != tok_thinking) {
          ++thinking_tokens;
          if (effort > 0.0f && thinking_tokens >= max_chat_thinking) {
            thinking_capped = true;
            visible_cap_reached = true;
            return false;
          }
        }
        return true;
      }
      visible_ids.push_back(id);
      pending_utf8 += tokenizer->decode({id}, /*skip_special=*/true);
      const size_t safe = utf8_complete_prefix(pending_utf8);
      if (safe > 0) {
        Value::Map chunk;
        chunk["text"] = Value(pending_utf8.substr(0, safe));
        Value value(std::move(chunk));
        if (stream) {
          stream(req_id, std::move(value));
        } else {
          emit_stage_stream(std::move(value));
        }
        pending_utf8.erase(0, safe);
      }
      // When effort > 0 grants thinking headroom, still respect the caller's
      // max_new_tokens cap on visible response tokens.
      if (effort > 0.0f && static_cast<int>(visible_ids.size()) >= max_new_tokens) {
        visible_cap_reached = true;
        return false;
      }
      return true;
    };

    // When thinking is enabled (effort > 0), grant internal reasoning headroom
    // equal to max_chat_thinking + 16 so thinking never starves visible tokens.
    const int thinking_headroom = effort > 0.0f ? (max_chat_thinking + 16) : 0;
    const int avail_seq =
        std::max(1, max_seq - static_cast<int>(prompt_ids.size()) - 1);
    const int gen_max_tokens =
        effort > 0.0f
            ? std::min(avail_seq, max_new_tokens + thinking_headroom)
            : max_new_tokens;

    inkling2::GenResult gen;
    int tiered_exported_pages = 0;
    try {
      std::lock_guard<std::mutex> lock(*engine_mu);
      active_plugin = logic ? logic->active() : nullptr;
      auto abort_cb = [&tracker]() { return tracker(); };
      try {
        if (has_image) {
          gen = engine->generate_with_images(prompt_ids, images, gen_max_tokens,
                                             use_mtp, emit_token, abort_cb);
        } else {
          gen = engine->generate(prompt_ids, gen_max_tokens, use_mtp, emit_token,
                                 abort_cb);
          if (tiered_kv) {
            tiered_exported_pages =
                export_prefix_pages_to_tiered_kv(*engine, *tiered_kv, prompt_ids);
          }
        }
      } catch (const inkling2::GenerationAborted&) {
        if (!visible_cap_reached || tracker()) throw;
      }
      // Zero-empty-reply thinking-cap recovery on chat path: if bounded thinking
      // filled max_chat_thinking before emitting <|content_text|>, close the
      // thinking block and continue directly into visible prose via prefix cache!
      if (thinking_capped && visible_ids.empty() && !tracker() &&
          tok_model >= 0 && tok_text >= 0) {
        in_thinking = false;
        thinking_capped = false;
        visible_cap_reached = false;
        std::vector<int> cont_ids = prompt_ids;
        cont_ids.insert(cont_ids.end(), all_gen_ids.begin(), all_gen_ids.end());
        if (tok_end_msg >= 0) cont_ids.push_back(tok_end_msg);
        cont_ids.push_back(tok_model);
        cont_ids.push_back(tok_text);
        if (static_cast<int>(cont_ids.size()) + 16 < max_seq) {
          const int cont_lim = std::min(
              max_new_tokens, max_seq - static_cast<int>(cont_ids.size()) - 1);
          try {
            inkling2::GenResult gen2 =
                has_image
                    ? engine->generate_with_images(cont_ids, images, cont_lim,
                                                   use_mtp, emit_token, abort_cb)
                    : engine->generate(cont_ids, cont_lim, use_mtp, emit_token,
                                       abort_cb);
            gen.prefill_tokens = static_cast<int>(prompt_ids.size());
            gen.decode_ms += gen2.decode_ms;
            gen.decode_steps += gen2.decode_steps;
            gen.mtp_rounds += gen2.mtp_rounds;
            gen.mtp_accepted += gen2.mtp_accepted;
            gen.ids = all_gen_ids;
          } catch (const inkling2::GenerationAborted&) {
            if (!visible_cap_reached || tracker()) throw;
            gen.ids = all_gen_ids;
          }
        }
      }
      // Stop decision through the live vtable while the plugin pointer and its
      // handle are still pinned by this lock.
      if (active_plugin != nullptr && !gen.ids.empty()) {
        inkling2::InklingLogicInput stop_in{};
        stop_in.struct_size = sizeof(stop_in);
        stop_in.token = static_cast<uint32_t>(gen.ids.back());
        stop_in.eos_token_id =
            static_cast<uint32_t>(tokenizer->eos_id());
        plugin_stop_reason = active_plugin->stop_reason(&stop_in);
      }
    } catch (const inkling2::GenerationAborted& err) {
      if (!visible_cap_reached || tracker()) {
        log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                        err.what(), tracker, started);
        throw RequestAborted(err.what());
      }
    }
    if (tracker()) {
      log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                      "after_generate", tracker, started);
      throw RequestAborted("aborted during inkling2 generate");
    }

    // visible_ids is exactly the set that passed the host channel filter and
    // the live plugin vtable (emit_token). The terminal content must match the
    // streamed deltas: decoding raw gen.ids here would fail open and leak
    // filtered thinking tokens or tokens a plugin suppressed.
    const std::string text = tokenizer->decode(
        visible_ids, /*skip_special=*/true);
    const bool stopped_eos =
        plugin_stop_reason != 0 ||
        (!gen.ids.empty() && gen.ids.back() == tokenizer->eos_id());
    const std::string finish_reason = stopped_eos ? "stop" : "length";
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    const double tok_s = gen.decode_ms > 0.0
                             ? gen.decode_steps * 1000.0 / gen.decode_ms
                             : 0.0;
    std::cerr << "inkling2 request mode=" << (use_mtp ? "mtp" : "graph")
              << " request_id=" << req_id
              << " prompt_tokens=" << gen.prefill_tokens
              << " vision_tokens=" << gen.vision_tokens
              << " vision_ms=" << std::fixed << std::setprecision(2)
              << gen.vision_ms
              << (video_frames > 0
                      ? (" video_frames=" + std::to_string(video_frames) +
                         " video_decode_ms=" +
                         std::to_string(video_decode_ms))
                      : std::string())
              << " prefix_hit_tokens=" << gen.prefix_cache_hit_tokens
              << " tiered_hits=" << preload_res.l1_hits << "/"
              << preload_res.l2_hits << "/" << preload_res.l3_hits
              << " tiered_exported=" << tiered_exported_pages
              << " generated_tokens=" << gen.ids.size()
              << " thinking_tokens=" << thinking_tokens
              << " visible_tokens=" << visible_ids.size()
              << " mtp_rounds=" << gen.mtp_rounds
              << " mtp_acc=" << gen.mtp_accepted
              << " prefill_ms=" << gen.prefill_ms
              << " decode_ms=" << gen.decode_ms
              << " decode_tok_s=" << tok_s
              << " elapsed_ms=" << elapsed.count() << "\n";
    return omni_result(text, static_cast<int>(gen.ids.size()), gen.prefill_ms,
                       gen.decode_ms, finish_reason);
  };
}

}  // namespace umminfer::stage
#endif  // UMM_INKLING2_FLAG_PARSE_ONLY
