// SPDX-License-Identifier: Apache-2.0
//
// P3-2 host acceptance for the Inkling-2 stage wiring:
//   1. Real parse_stage_flag for --logic-plugin-so, --sparse-indexer-topk and
//      --tp-gpus, including fail-closed invalid values. The parser is pulled
//      from inkling2_stage.cpp in UMM_INKLING2_FLAG_PARSE_ONLY mode, so this
//      test needs no CUDA toolchain.
//   2. A live InklingLogicHotLoader driven over a ZMQ REP/REQ JSON protocol
//      that mirrors the InklingControlServer ops: status -> bad SHA rejected
//      -> compile a strict v2 variant -> reload -> observable filter switch ->
//      rollback -> builtin restored, with zero dlopen handle leak.
//
// Standalone build (macOS example, one line; adjust the Homebrew prefix):
//   c++ -std=c++20 -O2 -Iinclude -Inative -Inative/stage_cli -Inative/inkling2 -I/opt/homebrew/include native/stage_cli/inkling2_p3c_stage_test.cpp native/inkling2/inkling2_logic_plugin.cpp -L/opt/homebrew/lib -lzmq -o p3c_stage_test
//   ./p3c_stage_test native/inkling2
// The UMM_LOGIC_ENABLE_LOADER macro is defined by this file itself.
#include <zmq.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define UMM_INKLING2_FLAG_PARSE_ONLY
#include "inkling2_stage.cpp"
#undef UMM_INKLING2_FLAG_PARSE_ONLY

#ifndef UMM_LOGIC_ENABLE_LOADER
#define UMM_LOGIC_ENABLE_LOADER
#endif
#include "inkling2/inkling2_logic_plugin.hpp"

using json = nlohmann::json;
using umminfer::inkling2::InklingLogicHotLoader;
using umminfer::inkling2::InklingLogicInput;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::printf("FAIL: %s\n", msg.c_str());
  }
}

bool throws_runtime(const std::string& key, const std::string& value) {
  umminfer::stage::StageOptions options;
  try {
    (void)umminfer::stage::parse_stage_flag(key, value, options);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

void test_flag_parsing() {
  using umminfer::stage::StageOptions;
  StageOptions o;
  check(o.logic_plugin_so.empty(), "logic_plugin_so defaults empty");
  check(o.sparse_indexer_topk == 0, "sparse_indexer_topk defaults 0 (off)");
  check(o.tp_gpus.empty(), "tp_gpus defaults empty");

  check(umminfer::stage::parse_stage_flag("logic-plugin-so", "/tmp/p.so", o),
        "--logic-plugin-so accepted");
  check(o.logic_plugin_so == "/tmp/p.so", "--logic-plugin-so stored");
  check(umminfer::stage::parse_stage_flag("sparse-indexer-topk", "2048", o),
        "--sparse-indexer-topk 2048 accepted");
  check(o.sparse_indexer_topk == 2048, "topk 2048 stored");
  check(umminfer::stage::parse_stage_flag("sparse-indexer-topk", "0", o),
        "--sparse-indexer-topk 0 (off) accepted");
  check(o.sparse_indexer_topk == 0, "topk 0 stored");
  check(umminfer::stage::parse_stage_flag("tp-gpus", "0,1,2,3", o),
        "--tp-gpus csv accepted");
  check(o.tp_gpus == "0,1,2,3", "--tp-gpus stored");
  check(umminfer::stage::parse_stage_flag("tp-gpus", "7", o),
        "--tp-gpus single accepted");
  check(o.tp_gpus == "7", "--tp-gpus single stored");

  check(throws_runtime("logic-plugin-so", ""),
        "--logic-plugin-so empty rejected");
  for (const std::string bad : {"-1", "abc", "1.5", "2049", "99999999999", ""}) {
    check(throws_runtime("sparse-indexer-topk", bad),
          "--sparse-indexer-topk '" + bad + "' rejected");
  }
  for (const std::string bad :
       {"", "a", "-1", "0,,1", "0,1,", "0, 1", "0,1x", ",0", "0,,", " 0"}) {
    check(throws_runtime("tp-gpus", bad),
          "--tp-gpus '" + bad + "' rejected");
  }

  const std::string usage = umminfer::stage::stage_usage_flags();
  check(usage.find("--logic-plugin-so") != std::string::npos,
        "usage lists --logic-plugin-so");
  check(usage.find("--sparse-indexer-topk") != std::string::npos,
        "usage lists --sparse-indexer-topk");
  check(usage.find("--tp-gpus") != std::string::npos,
        "usage lists --tp-gpus");
  check(usage.empty() || usage.back() == ' ', "usage fragment ends space");
}

// Compile the delivered plugin source into a strict v2 policy variant.
bool compile_variant(const std::string& src_dir, const std::string& out,
                     int rev, int strict, const std::string& tag,
                     std::string& log) {
  const std::string cmd =
      "c++ -std=c++20 -shared -fPIC -O2 -I'" + src_dir + "' "
      "-DUMM_LOGIC_REV=" + std::to_string(rev) +
      " -DUMM_LOGIC_STRICT=" + std::to_string(strict) +
      " -DUMM_LOGIC_TAG='\"" + tag + "\"' "
      "'" + src_dir + "/inkling2_logic_plugin.cpp' -o '" + out + "' 2>&1";
  std::FILE* pipe = ::popen(cmd.c_str(), "r");
  if (!pipe) return false;
  char chunk[512];
  while (std::fgets(chunk, sizeof(chunk), pipe)) log += chunk;
  return ::pclose(pipe) == 0;
}

// Minimal REP server mirroring the InklingControlServer P3c ops.
class LogicProtocolServer {
 public:
  explicit LogicProtocolServer(const std::string& endpoint)
      : endpoint_(endpoint), loader_(std::make_unique<InklingLogicHotLoader>()) {
    thread_ = std::thread([this] { run(); });
    while (!ready_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  ~LogicProtocolServer() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
  }
  InklingLogicHotLoader& loader() { return *loader_; }

 private:
  void send_json(const json& j) {
    const std::string body = j.dump();
    zmq_send(sock_, body.data(), body.size(), 0);
  }
  void run() {
    ctx_ = zmq_ctx_new();
    sock_ = zmq_socket(ctx_, ZMQ_REP);
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    if (zmq_bind(sock_, endpoint_.c_str()) != 0) {
      std::fprintf(stderr, "server bind failed: %s\n", zmq_strerror(zmq_errno()));
      ready_.store(true);
      return;
    }
    ready_.store(true);
    zmq_pollitem_t item{sock_, 0, ZMQ_POLLIN, 0};
    while (!stop_.load()) {
      if (zmq_poll(&item, 1, 50) <= 0 || !(item.revents & ZMQ_POLLIN)) continue;
      zmq_msg_t msg;
      zmq_msg_init(&msg);
      const int n = zmq_msg_recv(&msg, sock_, 0);
      std::string body;
      if (n > 0) body.assign(static_cast<const char*>(zmq_msg_data(&msg)), n);
      zmq_msg_close(&msg);
      json reply;
      try {
        const json req = json::parse(body);
        const std::string op = req.value("op", "");
        if (op == "status") {
          reply = json::parse(loader_->status_json());
        } else if (op == "reload_logic_so") {
          const std::string path = req.value("so_path", "");
          const std::string sha = req.value("expected_sha256", "");
          const auto t0 = std::chrono::steady_clock::now();
          const bool ok = loader_->reload_logic_so(path, sha);
          const double ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          const uint64_t drained = loader_->drain_retired_handles();
          const auto* p = loader_->active();
          reply = {{"status", ok ? "committed" : "rejected"},
                   {"committed", ok},
                   {"logic_generation", loader_->generation()},
                   {"logic_abi_tag", p && p->logic_abi_tag ? p->logic_abi_tag : ""},
                   {"policy_revision", p ? p->policy_revision : 0},
                   {"reload_ms", ms},
                   {"drained_handles", drained},
                   {"error", ok ? "" : loader_->last_error()}};
        } else if (op == "rollback_logic_so") {
          const auto t0 = std::chrono::steady_clock::now();
          const bool ok = loader_->rollback_logic_so();
          const double ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          const uint64_t drained = loader_->drain_retired_handles();
          const auto* p = loader_->active();
          reply = {{"status", ok ? "committed" : "rejected"},
                   {"committed", ok},
                   {"logic_generation", loader_->generation()},
                   {"logic_abi_tag", p && p->logic_abi_tag ? p->logic_abi_tag : ""},
                   {"policy_revision", p ? p->policy_revision : 0},
                   {"rollback_ms", ms},
                   {"drained_handles", drained},
                   {"error", ok ? "" : loader_->last_error()}};
        } else if (op == "probe_filter") {
          InklingLogicInput in{};
          in.struct_size = sizeof(in);
          in.token = req.value("token", 42u);
          in.eos_token_id = req.value("eos", 999u);
          in.think_begin_id = req.value("think_begin", 100u);
          in.think_end_id = req.value("think_end", 101u);
          in.in_thinking = req.value("in_thinking", 0u);
          const auto* p = loader_->active();
          reply = {{"filtered", p ? p->thinking_filter(&in) : 0},
                   {"state", loader_->status_json()},
                   {"logic_generation", loader_->generation()}};
        } else {
          reply = {{"status", "rejected"}, {"committed", false},
                   {"error", "unsupported op: " + op}};
        }
      } catch (const std::exception& e) {
        reply = {{"status", "rejected"}, {"committed", false},
                 {"error", e.what()}};
      }
      send_json(reply);
    }
  }

  std::string endpoint_;
  std::unique_ptr<InklingLogicHotLoader> loader_;
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
  std::atomic<bool> stop_{false};
  std::atomic<bool> ready_{false};
  std::thread thread_;
};

class ReqClient {
 public:
  explicit ReqClient(const std::string& endpoint) {
    ctx_ = zmq_ctx_new();
    sock_ = zmq_socket(ctx_, ZMQ_REQ);
    const int linger = 0;
    zmq_setsockopt(sock_, ZMQ_LINGER, &linger, sizeof(linger));
    zmq_connect(sock_, endpoint.c_str());
  }
  ~ReqClient() {
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
  }
  json call(const json& req) {
    const std::string body = req.dump();
    zmq_send(sock_, body.data(), body.size(), 0);
    zmq_msg_t msg;
    zmq_msg_init(&msg);
    if (zmq_msg_recv(&msg, sock_, 0) < 0) {
      zmq_msg_close(&msg);
      return {{"status", "rejected"}, {"error", "no reply"}};
    }
    std::string raw(static_cast<const char*>(zmq_msg_data(&msg)),
                    zmq_msg_size(&msg));
    zmq_msg_close(&msg);
    return json::parse(raw);
  }

 private:
  void* ctx_ = nullptr;
  void* sock_ = nullptr;
};

void test_logic_protocol(const std::string& src_dir, const std::string& work) {
#if defined(__APPLE__)
  const char* ext = ".dylib";
#else
  const char* ext = ".so";
#endif
  const std::string v2 = work + "/logic_v2" + ext;
  std::string log;
  const auto t_compile0 = std::chrono::steady_clock::now();
  check(compile_variant(src_dir, v2, 2, 1, "p3c-live-v2", log),
        "compile strict v2 variant:\n" + log);
  const double compile_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_compile0)
          .count();

  bool sha_ok = false;
  const std::string sha2 = InklingLogicHotLoader::sha256_file_hex(v2, sha_ok);
  check(sha_ok && sha2.size() == 64, "v2 sha256 computed");

  const std::string endpoint = "ipc://" + work + "/p3c_ctrl.ipc";
  LogicProtocolServer server(endpoint);
  ReqClient client(endpoint);

  json st = client.call({{"op", "status"}});
  check(st.value("state", "") == "builtin",
        "status state builtin: " + st.dump());
  check(st.value("logic_generation", 0) == 1,
        "status logic_generation 1: " + st.dump());
  check(st.value("policy_revision", 0) == 1, "builtin revision 1");

  // Body token inside the thinking channel: builtin non-strict passes it.
  json probe0 = client.call({{"op", "probe_filter"},
                             {"token", 42},
                             {"in_thinking", 1}});
  check(probe0.value("filtered", 99) == 0,
        "builtin passes thinking-body token");
  json marker = client.call({{"op", "probe_filter"},
                             {"token", 101},
                             {"in_thinking", 0}});
  check(marker.value("filtered", 0) == 1, "builtin filters end marker");

  // Fail-closed wrong SHA: state and generation untouched.
  json bad = client.call({{"op", "reload_logic_so"},
                          {"so_path", v2},
                          {"expected_sha256", std::string(64, '0')}});
  check(bad.value("committed", true) == false, "bad sha rejected");
  check(bad.value("status", "") == "rejected", "bad sha status rejected");
  check(!bad.value("error", "").empty(), "bad sha carries error");
  st = client.call({{"op", "status"}});
  check(st.value("state", "") == "builtin" &&
            st.value("logic_generation", 0) == 1,
        "bad sha leaves builtin gen1");

  // Correct SHA swap.
  json ok = client.call({{"op", "reload_logic_so"},
                         {"so_path", v2},
                         {"expected_sha256", sha2}});
  check(ok.value("committed", false) == true,
        "v2 reload committed: " + ok.dump());
  check(ok.value("logic_generation", 0) == 2, "reload bumps generation 2");
  check(ok.value("policy_revision", 0) == 2, "v2 policy revision 2");
  check(ok.value("logic_abi_tag", "") == "p3c-live-v2", "v2 tag live");
  check(ok.value("reload_ms", -1.0) >= 0.0, "reload_ms reported");

  // The swap changes behavior on the very next request through the protocol.
  json probe1 = client.call({{"op", "probe_filter"},
                             {"token", 42},
                             {"in_thinking", 1}});
  check(probe1.value("filtered", 0) == 1,
        "strict v2 filters thinking-body token after swap");
  json outside = client.call({{"op", "probe_filter"},
                             {"token", 42},
                             {"in_thinking", 0}});
  check(outside.value("filtered", 1) == 0, "v2 passes body outside thinking");

  // Rollback restores the builtin policy.
  json rb = client.call({{"op", "rollback_logic_so"}});
  check(rb.value("committed", false) == true,
        "rollback committed: " + rb.dump());
  check(rb.value("logic_generation", 0) == 3, "rollback bumps generation 3");
  st = client.call({{"op", "status"}});
  check(st.value("state", "") == "builtin", "builtin restored");
  check(st.value("dlopen_count", 0) == st.value("dlclose_count", -1),
        "handle balance zero after rollback+drain: " + st.dump());
  check(st.value("retired_pending", -1) == 0, "no retired handles pending");
  json probe2 = client.call({{"op", "probe_filter"},
                             {"token", 42},
                             {"in_thinking", 1}});
  check(probe2.value("filtered", 1) == 0, "builtin behavior restored");

  // Repeated swap/rollback cycles stay balanced.
  for (int i = 0; i < 5; ++i) {
    json r = client.call({{"op", "reload_logic_so"},
                          {"so_path", v2},
                          {"expected_sha256", sha2}});
    check(r.value("committed", false), "cycle reload " + std::to_string(i));
    json b = client.call({{"op", "rollback_logic_so"}});
    check(b.value("committed", false), "cycle rollback " + std::to_string(i));
  }
  st = client.call({{"op", "status"}});
  check(st.value("dlopen_count", 0) == st.value("dlclose_count", -1),
        "handle balance zero after cycles: " + st.dump());
  check(st.value("retired_pending", -1) == 0,
        "retired queue empty after cycles");

  std::printf("p3c protocol: compile_ms=%.1f reload_ms=%.3f rollback_ms=%.3f\n",
              compile_ms, ok.value("reload_ms", 0.0),
              rb.value("rollback_ms", 0.0));
}

std::string resolve_src_dir(int argc, char** argv) {
  if (argc > 1 && argv[1] && argv[1][0] != '\0') return argv[1];
#ifdef UMM_INKLING2_SRC_DIR
  return UMM_INKLING2_SRC_DIR;
#else
  return ".";
#endif
}

}  // namespace

int main(int argc, char** argv) {
  test_flag_parsing();

  char tmpl[] = "/tmp/p3c_stage_test_XXXXXX";
  char* tmp = ::mkdtemp(tmpl);
  check(tmp != nullptr, "mkdtemp scratch");
  const std::string work = tmp ? tmp : "/tmp/p3c_stage_test_fallback";
  if (!tmp) std::filesystem::create_directories(work);

  const std::string src_dir = resolve_src_dir(argc, argv);
  if (std::filesystem::exists(src_dir + "/inkling2_logic_plugin.cpp")) {
    test_logic_protocol(src_dir, work);
  } else {
    std::printf("SKIP protocol test: plugin source not found under %s\n",
                src_dir.c_str());
  }

  std::error_code ec;
  std::filesystem::remove_all(work, ec);
  std::printf("p3c stage test: checks=%d failures=%d\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
