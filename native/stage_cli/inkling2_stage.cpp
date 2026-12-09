// SPDX-License-Identifier: Apache-2.0
// inkling2 kind: 100% pure C++/CUDA Inkling-2-Mini (3-pass Loop Transformer,
// 128-expert Top-8 NVFP4/MXFP8 MoE, lazy 23-layer Vision Encoder, PagedAttention
// + SWA-1024 ring + FP8 KV + PrefixCache + 3-tier L1/L2/L3 TieredPagedKvCache,
// CUDA Graph, optional 3-layer Markov MTP, true per-token UTF-8 streaming,
// per-step /abort, and P3b .cubin live hot-reload) behind the single
// strongly-typed Stage protocol.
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
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_NO_THREAD_LOCALS
#include "common/stb_image.h"

#include "inkling2/engine.hpp"
#include "inkling2/inkling2_tokenizer.hpp"
#include "kv_cache/tiered_kv_cache.hpp"
#include "stage_common.hpp"
#include "stage_kind.hpp"

namespace umminfer::stage {
namespace {

constexpr int kDefaultMaxNewTokens = 256;
constexpr int kDefaultMaxSeq = 4096;

bool parse_bool_flag(const std::string& value, const char* option) {
  if (value == "1" || value == "true" || value == "on") return true;
  if (value == "0" || value == "false" || value == "off") return false;
  throw std::runtime_error(std::string("invalid ") + option + ": " + value);
}

bool is_safe_local_reload_endpoint(const std::string& ep) {
  return ep.rfind("ipc://", 0) == 0 || ep.rfind("tcp://127.0.0.1:", 0) == 0;
}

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

nlohmann::json guard_stats_json(
    const umminfer::native_hot_reload::CudaGraphGuardStats& st) {
  return nlohmann::json{
      {"replays", st.replays},
      {"captures", st.captures},
      {"guard_invalidations", st.guard_invalidations},
      {"active_logic_gen", st.active_logic_gen},
      {"active_layout_epoch", st.active_layout_epoch},
  };
}

nlohmann::json reload_result_json(
    const inkling2::Engine::KernelReloadResult& r) {
  return nlohmann::json{
      {"status", r.committed ? "committed" : "rejected"},
      {"committed", r.committed},
      {"logic_generation", r.logic_generation},
      {"incarnation", r.incarnation},
      {"drain_ms", r.drain_ms},
      {"load_ms", r.load_ms},
      {"total_ms", r.total_ms},
      {"sha256", r.sha256},
      {"error", r.error},
      {"weights_preserved", true},
      {"guard_stats", guard_stats_json(r.guard_stats)},
  };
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

std::vector<inkling2::ChatMessage> to_inkling_messages(const OmniWork& input,
                                                       bool has_image) {
  std::vector<inkling2::ChatMessage> out;
  out.reserve(input.messages.size() + 1);
  bool any_marked = false;
  for (const auto& msg : input.messages) {
    if (msg.has_image) {
      any_marked = true;
      break;
    }
  }
  for (size_t i = 0; i < input.messages.size(); ++i) {
    const auto& msg = input.messages[i];
    inkling2::ChatMessage cm;
    cm.role = msg.role;
    const bool attach_image =
        has_image &&
        (msg.has_image || (!any_marked && i + 1 == input.messages.size()));
    if (attach_image) {
      cm.parts.push_back(inkling2::ChatPart{"image", ""});
    }
    if (!msg.text.empty() || !attach_image) {
      cm.parts.push_back(inkling2::ChatPart{"text", msg.text});
    }
    out.push_back(std::move(cm));
  }
  if (out.empty()) {
    inkling2::ChatMessage cm;
    cm.role = "user";
    if (has_image) {
      cm.parts.push_back(inkling2::ChatPart{"image", ""});
    }
    cm.parts.push_back(inkling2::ChatPart{"text", input.text});
    out.push_back(std::move(cm));
  }
  return out;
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

// Background ZMQ REP control listener for flagship Inkling-2-Mini:
//   - reload_cubin / rollback / status (P3b L3 .cubin live hot-reload)
//   - preload_prefix (proactive PrefixCache + 3-tier KV cache warmup)
class InklingControlServer {
 public:
  InklingControlServer(std::shared_ptr<inkling2::Engine> engine,
                       std::shared_ptr<inkling2::InklingTokenizer> tokenizer,
                       std::shared_ptr<kv_cache::TieredPagedKvCache> tiered_kv,
                       std::shared_ptr<std::mutex> engine_mu,
                       std::string endpoint, int gpu, bool use_mtp,
                       float effort)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        tiered_kv_(std::move(tiered_kv)),
        engine_mu_(std::move(engine_mu)),
        endpoint_(std::move(endpoint)),
        gpu_(gpu),
        use_mtp_(use_mtp),
        effort_(effort) {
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
        } else if (op == "reload_cubin") {
          const std::string path = req.value("cubin_path", "");
          const std::string sha = req.value("expected_sha256", "");
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = reload_result_json(engine_->reload_kernels_cubin(path, sha));
        } else if (op == "rollback") {
          std::lock_guard<std::mutex> lock(*engine_mu_);
          reply = reload_result_json(engine_->rollback_kernels_cubin());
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
  std::string endpoint_;
  int gpu_ = 0;
  bool use_mtp_ = false;
  float effort_ = 0.0f;
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace

const char* compiled_kind() { return "inkling2"; }

const char* stage_usage_flags() {
  return "[--max-new-tokens M] [--max-seq N] [--mtp 0|1] [--effort F] "
         "[--kernel-reload-endpoint EP] ";
}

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
  if (key == "kernel-reload-endpoint") {
    options.kernel_reload_endpoint = value;
    return true;
  }
  return false;
}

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
  auto engine = std::make_shared<inkling2::Engine>(
      options.model_dir, gpu, max_seq, use_mtp, /*use_cuda_graph=*/true);
  auto engine_mu = std::make_shared<std::mutex>();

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
        engine, tokenizer, tiered_kv, engine_mu, options.kernel_reload_endpoint,
        gpu, use_mtp, effort);
  }

  return [tokenizer, engine, tiered_kv, engine_mu, control_server, gpu, max_seq,
          default_tokens, use_mtp, effort](const Value& work,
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

    std::vector<inkling2::ImageInput> images;
    if (!input.image_url.empty()) {
      images.push_back(decode_inkling_image(input.image_url));
    }
    const bool has_image = !images.empty();
    const std::vector<inkling2::ChatMessage> messages =
        to_inkling_messages(input, has_image);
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
    std::string pending_utf8;
    std::vector<int> visible_ids;
    bool in_thinking = false;
    const StreamFn stream = bound_stream_fn();
    auto emit_token = [&tokenizer, &pending_utf8, &visible_ids, &in_thinking,
                       &tracker, stream, req_id, tok_thinking, tok_text,
                       tok_end_msg](int id) -> bool {
      if (tracker()) return false;
      if (id == tok_thinking) {
        in_thinking = true;
        return true;
      }
      if (id == tok_text || id == tok_end_msg) {
        in_thinking = false;
        return true;
      }
      if (in_thinking) return true;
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
      return true;
    };

    inkling2::GenResult gen;
    int tiered_exported_pages = 0;
    try {
      std::lock_guard<std::mutex> lock(*engine_mu);
      auto abort_cb = [&tracker]() { return tracker(); };
      if (has_image) {
        gen = engine->generate_with_images(prompt_ids, images, max_new_tokens,
                                           use_mtp, emit_token, abort_cb);
      } else {
        gen = engine->generate(prompt_ids, max_new_tokens, use_mtp, emit_token,
                               abort_cb);
        if (tiered_kv) {
          tiered_exported_pages =
              export_prefix_pages_to_tiered_kv(*engine, *tiered_kv, prompt_ids);
        }
      }
    } catch (const inkling2::GenerationAborted& err) {
      log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                      err.what(), tracker, started);
      throw RequestAborted(err.what());
    }
    if (tracker()) {
      log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                      "after_generate", tracker, started);
      throw RequestAborted("aborted during inkling2 generate");
    }

    const std::string text = tokenizer->decode(
        visible_ids.empty() ? gen.ids : visible_ids, /*skip_special=*/true);
    const bool stopped_eos =
        !gen.ids.empty() && gen.ids.back() == tokenizer->eos_id();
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
              << " prefix_hit_tokens=" << gen.prefix_cache_hit_tokens
              << " tiered_hits=" << preload_res.l1_hits << "/"
              << preload_res.l2_hits << "/" << preload_res.l3_hits
              << " tiered_exported=" << tiered_exported_pages
              << " generated_tokens=" << gen.ids.size()
              << " prefill_ms=" << gen.prefill_ms
              << " decode_ms=" << gen.decode_ms
              << " decode_tok_s=" << tok_s
              << " elapsed_ms=" << elapsed.count() << "\n";
    return omni_result(text, static_cast<int>(gen.ids.size()), gen.prefill_ms,
                       gen.decode_ms, finish_reason);
  };
}

}  // namespace umminfer::stage
