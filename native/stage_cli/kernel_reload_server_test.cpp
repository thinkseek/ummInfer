// SPDX-License-Identifier: Apache-2.0
// Host unit test for StageKernelReloadServer (universal P3b .cubin ZMQ REP
// control plane shared by all 5 flagship native stages).
#include "kernel_reload_server.hpp"

#include <zmq.h>

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>

namespace {

struct FakeReloadResult {
  bool committed = false;
  uint64_t logic_generation = 1;
  uint64_t incarnation = 1;
  double drain_ms = 0.0;
  double load_ms = 0.0;
  double total_ms = 0.0;
  std::string sha256;
  std::string error;
  umminfer::native_hot_reload::CudaGraphGuardStats guard_stats;
};

class FakeHotEngine {
 public:
  FakeReloadResult reload_kernels_cubin(const std::string& cubin_path,
                                        const std::string& expected_sha256) {
    FakeReloadResult r;
    if (expected_sha256 == "bad") {
      r.committed = false;
      r.logic_generation = gen_;
      r.incarnation = inc_;
      r.error = "sha256 mismatch";
      r.guard_stats = stats_;
      return r;
    }
    ++gen_;
    ++inc_;
    active_ = true;
    active_sha_ = expected_sha256.empty() ? "deadbeef" : expected_sha256;
    last_path_ = cubin_path;
    stats_.guard_invalidations++;
    stats_.active_logic_gen = gen_;
    r.committed = true;
    r.logic_generation = gen_;
    r.incarnation = inc_;
    r.drain_ms = 0.01;
    r.load_ms = 1.02;
    r.total_ms = 1.25;
    r.sha256 = active_sha_;
    r.guard_stats = stats_;
    return r;
  }

  FakeReloadResult rollback_kernels_cubin() {
    FakeReloadResult r;
    ++gen_;
    ++inc_;
    active_ = false;
    active_sha_.clear();
    stats_.guard_invalidations++;
    stats_.active_logic_gen = gen_;
    r.committed = true;
    r.logic_generation = gen_;
    r.incarnation = inc_;
    r.drain_ms = 0.01;
    r.total_ms = 0.75;
    r.guard_stats = stats_;
    return r;
  }

  std::string hot_reload_status_json() const {
    return nlohmann::json{
        {"engine", "fake"},
        {"hot_active", active_},
        {"logic_generation", gen_},
        {"incarnation", inc_},
        {"active_sha256", active_sha_},
        {"weights_preserved", true},
    }
        .dump();
  }

 private:
  bool active_ = false;
  uint64_t gen_ = 1;
  uint64_t inc_ = 1;
  std::string active_sha_;
  std::string last_path_;
  umminfer::native_hot_reload::CudaGraphGuardStats stats_{10, 1, 0, 1, 1};
};

nlohmann::json rpc(const std::string& ep, const nlohmann::json& req) {
  void* ctx = zmq_ctx_new();
  void* sock = zmq_socket(ctx, ZMQ_REQ);
  const int linger = 0;
  const int timeout_ms = 5000;
  zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof(linger));
  zmq_setsockopt(sock, ZMQ_RCVTIMEO, &timeout_ms, sizeof(timeout_ms));
  zmq_setsockopt(sock, ZMQ_SNDTIMEO, &timeout_ms, sizeof(timeout_ms));
  const int rc = zmq_connect(sock, ep.c_str());
  assert(rc == 0);
  const std::string body = req.dump();
  const int sent = zmq_send(sock, body.data(), body.size(), 0);
  assert(sent == static_cast<int>(body.size()));
  zmq_msg_t msg;
  zmq_msg_init(&msg);
  const int n = zmq_msg_recv(&msg, sock, 0);
  assert(n > 0);
  std::string reply(static_cast<const char*>(zmq_msg_data(&msg)),
                    static_cast<size_t>(n));
  zmq_msg_close(&msg);
  zmq_close(sock);
  zmq_ctx_term(ctx);
  return nlohmann::json::parse(reply);
}

}  // namespace

int main() {
  using umminfer::stage::is_safe_local_reload_endpoint;
  using umminfer::stage::StageKernelReloadServer;

  // Endpoint safety validation.
  assert(is_safe_local_reload_endpoint("ipc:///tmp/foo.ipc"));
  assert(is_safe_local_reload_endpoint("tcp://127.0.0.1:45555"));
  assert(!is_safe_local_reload_endpoint("tcp://0.0.0.0:45555"));
  assert(!is_safe_local_reload_endpoint("tcp://10.0.0.1:45555"));

  auto engine = std::make_shared<FakeHotEngine>();
  auto mu = std::make_shared<std::mutex>();
  bool threw_unsafe = false;
  try {
    StageKernelReloadServer<FakeHotEngine> bad(
        engine, mu, "test", "tcp://0.0.0.0:49999");
  } catch (const std::runtime_error&) {
    threw_unsafe = true;
  }
  assert(threw_unsafe);

  const std::filesystem::path ipc_file =
      std::filesystem::temp_directory_path() / "umminfer_krs_test.ipc";
  std::error_code ec;
  std::filesystem::remove(ipc_file, ec);
  const std::string ep = "ipc://" + ipc_file.string();

  std::atomic<bool> started{false};
  {
    StageKernelReloadServer<FakeHotEngine> srv(
        engine, mu, "h3-image", ep, [&started] { started.store(true); });

    const auto st0 = rpc(ep, {{"op", "status"}});
    assert(st0.at("stage") == "h3-image");
    assert(st0.at("hot_active") == false);
    assert(st0.at("logic_generation") == 1);
    assert(started.load());

    const auto bad_r = rpc(ep, {{"op", "reload_cubin"},
                                {"cubin_path", "/tmp/a.cubin"},
                                {"expected_sha256", "bad"}});
    assert(bad_r.at("status") == "rejected");
    assert(bad_r.at("committed") == false);
    assert(bad_r.at("logic_generation") == 1);

    const auto ok_r = rpc(ep, {{"op", "reload_cubin"},
                               {"cubin_path", "/tmp/a.cubin"},
                               {"expected_sha256", "abc123"}});
    assert(ok_r.at("status") == "committed");
    assert(ok_r.at("committed") == true);
    assert(ok_r.at("logic_generation") == 2);
    assert(ok_r.at("weights_preserved") == true);
    assert(ok_r.at("guard_stats").at("guard_invalidations") == 1);

    const auto rb_r = rpc(ep, {{"op", "rollback"}});
    assert(rb_r.at("committed") == true);
    assert(rb_r.at("logic_generation") == 3);
    assert(rb_r.at("guard_stats").at("guard_invalidations") == 2);

    const auto unk = rpc(ep, {{"op", "unknown_op"}});
    assert(unk.at("committed") == false);
    assert(unk.at("status") == "rejected");
  }

  std::filesystem::remove(ipc_file, ec);
  std::cout << "kernel_reload_server_test: PASS\n";
  return 0;
}
