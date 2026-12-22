// SPDX-License-Identifier: Apache-2.0
#include <httplib.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <iostream>

#include "serve/api_stage.hpp"
#include "serve/computer_dsl.hpp"
#include "serve/visual_ctrl_pool.hpp"

using namespace umminfer;
using namespace std::chrono_literals;
using nlohmann::json;

static void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

static void wait_for(auto predicate, std::chrono::milliseconds limit = 3s) {
  auto deadline = std::chrono::steady_clock::now() + limit;
  while (!predicate()) {
    check(std::chrono::steady_clock::now() < deadline, "condition timed out");
    std::this_thread::sleep_for(1ms);
  }
}

int main() {
  alarm(30);
  unsetenv("FIREWORKS_API_KEY");
  unsetenv("UMMINFER_UPSTREAM_API_KEY");
  const auto dir = std::filesystem::temp_directory_path() /
                   ("umm-api-" + std::to_string(getpid()));
  check(std::filesystem::create_directory(dir), "create IPC directory");
  const auto base = "ipc://" + dir.string() + "/";
  std::atomic<int> concurrent{0}, aborted{0}, prefill{0}, thinking{0}, text{0};
  std::atomic<bool> snapshot{false}, release{false};
  httplib::Server server;
  server.new_task_queue = [] { return new httplib::ThreadPool(12); };
  server.Post("/v1/chat/completions", [&](const auto& req, auto& res) {
    const auto body = json::parse(req.body);
    check(body.at("stream") && body.at("stream_options").at("include_usage"), "usage");
    check(req.get_header_value("x-session-affinity") == "affinity", "affinity");
    check(body.at("max_tokens") == 200 && body.at("top_p") == 0.8, "sampling");
    const auto& messages = body.at("messages");
    const auto prompt = messages.back().at("content").dump();
    if (prompt.find("tools") != std::string::npos) {
      const auto& tool = body.at("tools").at(0);
      check(tool.at("function").at("name") == "click" && tool.at("type") == "function", "schema");
    }
    if (prompt.find("parallel") != std::string::npos) {
      ++concurrent;
      wait_for([&] { return concurrent == 8; });
    }
    if (prompt.find("handoff") != std::string::npos) {
      snapshot = messages.size() == 3 && messages[0]["content"] == "remember" &&
                 prompt.find("https://example.org/latest") != std::string::npos &&
                 prompt.find("old") == std::string::npos;
    }
    if (prompt.find("prefill") != std::string::npos) {
      ++prefill;
      wait_for([&] { return release.load(); });
    }
    res.set_chunked_content_provider("text/event-stream",
        [&, prompt](size_t, httplib::DataSink& sink) {
          auto send = [&](std::string data) {
            data = "data: " + data + "\n\n";
            return sink.write(data.data(), data.size());
          };
          send(R"({"choices":[{"delta":{"reasoning_content":"plan"}}]})");
          send(R"({"choices":[{"delta":{"content":"answer"}}]})");
          if (prompt.find("interrupt") != std::string::npos)
            wait_for([&] { return release.load(); });
          if (prompt.find("tools") != std::string::npos) {
            send(R"({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"click","arguments":"{\"x\":1,"}}]}}]})");
            send(R"({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"y\":2}"}}]}}]})");
          }
          if (prompt.find("truncated") == std::string::npos) {
            send(R"({"choices":[{"delta":{},"finish_reason":"stop"}],"model":"mock","usage":{"prompt_tokens":100,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":88}}})");
            send("[DONE]");
          }
          sink.done();
          return true;
        });
  });
  const auto port = server.bind_to_any_port("127.0.0.1");
  check(port > 0, "loopback");
  std::thread http([&] { server.listen_after_bind(); });
  Coordinator coordinator(base + "done", base + "abort");
  coordinator.on_stream = [&](const StreamMessage& msg) {
    if (auto* v = msg.chunk.find("thinking"); v && v->as_str() == "plan") ++thinking;
    if (auto* v = msg.chunk.find("text"); v && v->as_str() == "answer") ++text;
  };
  std::vector<std::unique_ptr<Stage>> stages;
  std::vector<std::thread> workers;
  serve_detail::ZmqReqChannel ctrl[2];
  for (int i = 0; i < 2; ++i) {
    Stage::Config cfg;
    cfg.name = "vlm" + std::to_string(i);
    cfg.recv_endpoint = base + cfg.name;
    cfg.coordinator_endpoint = base + "done";
    cfg.abort_endpoint = base + "abort";
    cfg.max_concurrency = 4;
    cfg.engine_contract = EngineContract::kThreadSafe;
    cfg.announce_ready = true;
    coordinator.register_stage(cfg.name, cfg.recv_endpoint, true);
    ApiStageOptions options;
    options.base_url = "http://127.0.0.1:" + std::to_string(port) + "/v1";
    options.ctrl_endpoint = base + "ctrl" + std::to_string(i);
    options.max_visual_frames = 1;
    auto fn = make_api_stage(options);
    stages.push_back(std::make_unique<Stage>(cfg, [&, fn](const Value& v, const AbortCheck& stop) {
      try {
        return fn(v, stop);
      } catch (const RequestAborted&) {
        ++aborted;
        throw;
      }
    }));
    ctrl[i].init(ControlPlaneContext::get(), options.ctrl_endpoint, 1000);
  }
  coordinator.start();
  std::thread pump([&] { coordinator.run(); });
  for (auto& s : stages) workers.emplace_back([p = s.get()] { p->run(); });
  auto submit = [&](std::string prompt, int lane = 0, bool visual = false) {
    StagePayload p;
    p.request.inputs = Value::Map{{"session_id", "affinity"}, {"text", prompt}};
    p.request.params = {{"max_new_tokens", 200}, {"top_p", 0.8}};
    if (prompt == "tools") p.request.params["tools_json"] = R"([{"type":"function","name":"click"}])";
    if (visual) p.request.params["visual_session_op"] = "query";
    return coordinator.submit(p, stages[lane]->name());
  };
  auto completed = [&](const std::string& id) {
    check(coordinator.wait(id, 5), "wait");
    auto info = coordinator.info(id).value();
    check(info.state == "completed", info.error.c_str());
    return info.result;
  };
  auto rpc = [&](int lane, json req) {
    req["session_id"] = "affinity";
    json reply;
    check(ctrl[lane].call_json(req, reply) && reply["status"] == "ok", "visual RPC");
    return reply;
  };
  int rc = 0;
  try {
    std::vector<std::string> ids;
    for (int i = 0; i < 8; ++i) ids.push_back(submit("parallel", i % 2));
    for (const auto& id : ids) {
      auto result = completed(id);
      check(result["cached_tokens"].as_int() == 88 && result["tokens_generated"].as_int() == 2 &&
            result["served_model"].as_str() == "mock", "usage or model");
    }
    check(text == 8 && thinking == 8, "missing streaming deltas");
    for (int i = 0; i < 2; ++i) {
      const auto id = submit(i ? "prefill" : "interrupt", 0, true);
      wait_for([&] { return i ? prefill == 1 : text == 9; });
      auto start = std::chrono::steady_clock::now();
      coordinator.abort(id);
      wait_for([&] { return aborted == i + 1; }, 150ms);
      std::cout << (i ? "prefill" : "stream") << " abort ms "
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count() << '\n';
    }
    release = true;
    check(rpc(0, {{"op", "visual_status"}})["committed_turns"] == 0, "aborted history");
    completed(submit("remember", 0, true));
    for (auto url : {"https://example.org/old", "https://example.org/latest"})
      rpc(0, {{"op", "visual_live_append"}, {"image_url", url}});
    auto exported = rpc(0, {{"op", "kv_export_ipc"}});
    rpc(1, {{"op", "kv_import_ipc"}, {"logical_snapshot", exported.at("logical_snapshot")}});
    completed(submit("handoff", 1, true));
    check(snapshot, "handoff");
    auto result = completed(submit("tools"));
    serve_detail::SkyTagStreamFilter sky;
    sky.feed(result["text"].as_str());
    sky.finish();
    check(sky.commands().size() == 1 && sky.commands()[0].kind == serve_detail::SkyCommandKind::kClick,
          "Sky tool dispatch");
    check(result["tool_calls"].as_array().size() == 1 &&
          result["text"].as_str().find("<sky_cmd>") != std::string::npos, "tool call");
    const auto id = submit("truncated");
    check(coordinator.wait(id, 3) && coordinator.info(id)->state == "failed", "incomplete SSE");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    rc = 1;
  }
  release = true;
  for (auto& s : stages) s->stop();
  for (auto& t : workers) t.join();
  stages.clear();
  coordinator.stop();
  pump.join();
  server.stop();
  http.join();
  std::filesystem::remove_all(dir);
  return rc;
}
