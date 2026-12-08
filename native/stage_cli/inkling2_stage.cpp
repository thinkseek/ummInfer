// SPDX-License-Identifier: Apache-2.0
// inkling2 kind: 100% pure C++/CUDA Inkling-2-Mini (3-pass Loop Transformer,
// 128-expert Top-8 NVFP4/MXFP8 MoE, CUDA Graph, optional 3-layer Markov MTP)
// behind the single strongly-typed Stage protocol.
#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "inkling2/engine.hpp"
#include "inkling2/inkling2_tokenizer.hpp"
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

}  // namespace

const char* compiled_kind() { return "inkling2"; }

const char* stage_usage_flags() {
  return "[--max-new-tokens M] [--max-seq N] [--mtp 0|1] ";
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
  return false;
}

CancellableComputeFn make_compute(const StageOptions& options) {
  require_inkling2_paths(options.model_dir, options.inkling_mtp);
  const int gpu = options.gpu;
  const int max_seq = options.max_seq > 0 ? options.max_seq : kDefaultMaxSeq;
  const int default_tokens =
      options.max_new_tokens > 0 ? options.max_new_tokens : kDefaultMaxNewTokens;
  const bool use_mtp = options.inkling_mtp;

  auto tokenizer = std::make_shared<inkling2::InklingTokenizer>(options.model_dir);
  auto engine = std::make_shared<inkling2::Engine>(
      options.model_dir, gpu, max_seq, use_mtp, /*use_cuda_graph=*/true);

  return [tokenizer, engine, gpu, max_seq, default_tokens, use_mtp](
             const Value& work, const AbortCheck& aborted) {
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
    const std::vector<inkling2::ChatMessage> messages = to_inkling_messages(input);
    const std::vector<int> prompt_ids = tokenizer->render_chat(messages);
    if (static_cast<int>(prompt_ids.size()) >= max_seq) {
      throw ProtocolError("prompt tokens exceed inkling2 max_seq");
    }

    const inkling2::GenResult gen =
        engine->generate(prompt_ids, max_new_tokens, use_mtp);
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
              << " request_id=" << req_id << " prompt_tokens=" << gen.prefill_tokens
              << " generated_tokens=" << gen.ids.size()
              << " prefill_ms=" << gen.prefill_ms
              << " decode_ms=" << gen.decode_ms
              << " elapsed_ms=" << elapsed.count() << "\n";
    return omni_result(text, static_cast<int>(gen.ids.size()), gen.prefill_ms,
                       gen.decode_ms, finish_reason);
  };
}

}  // namespace umminfer::stage
