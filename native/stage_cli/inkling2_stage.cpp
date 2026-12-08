// SPDX-License-Identifier: Apache-2.0
// inkling2 kind: 100% pure C++/CUDA Inkling-2-Mini (3-pass Loop Transformer,
// 128-expert Top-8 NVFP4/MXFP8 MoE, PagedAttention + SWA-1024 ring + FP8 KV +
// PrefixCache, CUDA Graph, optional 3-layer Markov MTP, P3b .cubin live
// hot-reload + live prefix preload control plane) behind the single
// strongly-typed Stage protocol.
#include <cuda_runtime.h>
#include <zmq.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

std::vector<inkling2::ChatMessage> to_inkling_messages(const OmniWork& input) {
  std::vector<inkling2::ChatMessage> out;
  out.reserve(input.messages.size());
  for (const auto& msg : input.messages) {
    inkling2::ChatMessage cm;
    cm.role = msg.role;
    cm.parts.push_back(inkling2::ChatPart{"text", msg.text});
    out.push_back(std::move(cm));
  }
  if (out.empty()) {
    inkling2::ChatMessage cm;
    cm.role = "user";
    cm.parts.push_back(inkling2::ChatPart{"text", input.text});
    out.push_back(std::move(cm));
  }
  return out;
}

// Background ZMQ REP control listener for flagship Inkling-2-Mini:
//   - reload_cubin / rollback / status (P3b L3 .cubin live hot-reload)
//   - preload_prefix (proactive PrefixCache + 3-tier KV cache warmup)
//   - kv_stats (inspect 3-tier L1/L2/L3 PagedKV cache telemetry)
class InklingControlServer {
 public:
  InklingControlServer(std::shared_ptr<inkling2::Engine> engine,
                       std::shared_ptr<inkling2::InklingTokenizer> tokenizer,
                       std::shared_ptr<kv_cache::TieredPagedKvCache> tiered_kv,
                       std::shared_ptr<std::mutex> engine_mu,
                       std::string endpoint, int gpu, bool use_mtp)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        tiered_kv_(std::move(tiered_kv)),
        engine_mu_(std::move(engine_mu)),
        endpoint_(std::move(endpoint)),
        gpu_(gpu),
        use_mtp_(use_mtp) {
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
          if (tiered_kv_) {
            const auto st = tiered_kv_->stats();
            reply["tiered_kv"] = {
                {"l1_used_bytes", st.l1_bytes_used},
                {"l2_used_bytes", st.l2_bytes_used},
                {"l3_used_bytes", st.l3_bytes_used},
                {"l1_hits", st.l1_hits},
                {"l2_hits", st.l2_hits},
                {"l3_hits", st.l3_hits},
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
          const std::vector<int> ids = tokenizer_->render_chat({cm});
          std::lock_guard<std::mutex> lock(*engine_mu_);
          const int cached = engine_->preload_prefix(ids, use_mtp_);
          reply = {{"status", "ok"},
                   {"cached_tokens", cached},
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
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace

const char* compiled_kind() { return "inkling2"; }

const char* stage_usage_flags() {
  return "[--max-new-tokens M] [--max-seq N] [--mtp 0|1] "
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
        gpu, use_mtp);
  }

  return [tokenizer, engine, tiered_kv, engine_mu, control_server, gpu, max_seq,
          default_tokens, use_mtp](const Value& work,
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
    const std::vector<inkling2::ChatMessage> messages =
        to_inkling_messages(input);
    const std::vector<int> prompt_ids = tokenizer->render_chat(messages);
    if (static_cast<int>(prompt_ids.size()) >= max_seq) {
      throw ProtocolError("prompt tokens exceed inkling2 max_seq");
    }

    // Proactively kick off L3(NVMe) -> L2(Pinned RAM) -> L1 async prefix
    // preload whenever the 3-tier PagedKV pool is active.
    if (tiered_kv && prompt_ids.size() >= static_cast<size_t>(inkling2::kKvBlockSize)) {
      auto handle = tiered_kv->preload_prefix(prompt_ids);
      (void)tiered_kv->await_preload(handle);
    }

    inkling2::GenResult gen;
    {
      std::lock_guard<std::mutex> lock(*engine_mu);
      gen = engine->generate(prompt_ids, max_new_tokens, use_mtp);
    }
    if (tracker()) {
      log_stage_abort("inkling2", use_mtp ? "mtp" : "graph", req_id,
                      "after_generate", tracker, started);
      throw RequestAborted("aborted during inkling2 generate");
    }

    const std::string text = tokenizer->decode(gen.ids, /*skip_special=*/true);
    const bool stopped_eos =
        !gen.ids.empty() && gen.ids.back() == tokenizer->eos_id();
    const std::string finish_reason = stopped_eos ? "stop" : "length";
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    std::cerr << "inkling2 request mode=" << (use_mtp ? "mtp" : "graph")
              << " request_id=" << req_id
              << " prompt_tokens=" << gen.prefill_tokens
              << " prefix_hit_tokens=" << gen.prefix_cache_hit_tokens
              << " generated_tokens=" << gen.ids.size()
              << " prefill_ms=" << gen.prefill_ms
              << " decode_ms=" << gen.decode_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    return omni_result(text, static_cast<int>(gen.ids.size()), gen.prefill_ms,
                       gen.decode_ms, finish_reason);
  };
}

}  // namespace umminfer::stage
