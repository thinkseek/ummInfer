// SPDX-License-Identifier: Apache-2.0
// Shared test harness for the modular unified_contract suite. Every
// domain slice includes this header and registers through main().
#pragma once

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <sys/sysctl.h>
#endif
#include <variant>
#include <vector>

#include "umminfer/comm/comm.hpp"
#include "umminfer/audio/audio.hpp"
#include "umminfer/pipeline/pipeline.hpp"
#include "umminfer/pipeline/unified.hpp"
#include "umminfer/serve/openai_api.hpp"
#include "umminfer/client/client.hpp"
#include "umminfer/serve/realtime_api.hpp"
#include "umminfer/util/codec.hpp"
#include "umminfer/obs/behavior_evidence.hpp"
#include "umminfer/obs/metrics.hpp"
#include "umminfer/obs/request_telemetry.hpp"
#include "pipeline/narrative_parser.hpp"
#include "pipeline/narrative_policy.hpp"
#include "pipeline/narrative_route.hpp"
#include "pipeline/unified_schema.hpp"
#include "serve/early_warmup.hpp"
#include "serve/echo_robust_vad.hpp"
#include "serve/energy_vad.hpp"
#include "serve/openai_internal.hpp"
#include "serve/online_attestation.hpp"
#include <curl/curl.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <sys/socket.h>

using namespace umminfer;
using json = nlohmann::json;

namespace test_http {

enum class HttpMethod { kGet, kPost, kDelete, kOptions };

struct HttpRequest {
  std::string url;
  HttpMethod method = HttpMethod::kPost;
  std::string body;
  std::string bearer;
  std::map<std::string, std::string> headers;
  client::Milliseconds timeout{10000};
  client::Milliseconds connect_timeout{2000};
  bool no_proxy = true;
  bool allow_http_errors = false;
  std::function<bool(std::string_view)> on_body;
};

struct HttpResponse {
  long status = 0;
  std::string body;
  std::map<std::string, std::string> headers;
};

inline client::Milliseconds retry_after(
    const std::map<std::string, std::string>& headers) {
  for (const auto& [k, v] : headers) {
    std::string lower = k;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "retry-after") {
      try {
        const long secs = std::stol(v);
        if (secs > 0) return client::Milliseconds{secs * 1000};
      } catch (...) {
      }
    }
  }
  return client::Milliseconds{0};
}

inline HttpResponse perform(const HttpRequest& req) {
  std::string host = "127.0.0.1";
  int port = 80;
  std::string path = "/";
  const size_t scheme_end = req.url.find("://");
  const size_t host_begin = scheme_end == std::string::npos ? 0 : scheme_end + 3;
  const size_t slash = req.url.find('/', host_begin);
  const std::string authority =
      slash == std::string::npos ? req.url.substr(host_begin)
                                 : req.url.substr(host_begin, slash - host_begin);
  if (slash != std::string::npos) path = req.url.substr(slash);
  const size_t colon = authority.rfind(':');
  if (colon != std::string::npos) {
    host = authority.substr(0, colon);
    port = std::stoi(authority.substr(colon + 1));
  } else {
    host = authority;
  }

  httplib::Client cli(host, port);
  const auto to_sec_usec = [](client::Milliseconds ms) {
    const auto count = std::max<int64_t>(1, ms.count());
    return std::pair<time_t, time_t>{static_cast<time_t>(count / 1000),
                                     static_cast<time_t>((count % 1000) * 1000)};
  };
  const auto [c_sec, c_usec] = to_sec_usec(req.connect_timeout);
  const auto [t_sec, t_usec] = to_sec_usec(req.timeout);
  cli.set_connection_timeout(c_sec, c_usec);
  cli.set_read_timeout(t_sec, t_usec);
  cli.set_write_timeout(t_sec, t_usec);

  httplib::Headers hdrs;
  std::string content_type = "application/json";
  for (const auto& [k, v] : req.headers) {
    if (k == "Content-Type" || k == "content-type") {
      content_type = v;
    } else {
      hdrs.emplace(k, v);
    }
  }
  if (!req.bearer.empty()) {
    hdrs.emplace("Authorization", "Bearer " + req.bearer);
  }

  HttpResponse out;
  httplib::Result res;
  if (req.method == HttpMethod::kGet) {
    if (req.on_body) {
      res = cli.Get(
          path, hdrs,
          [&](const httplib::Response& r) {
            out.status = r.status;
            for (const auto& [hk, hv] : r.headers) out.headers[hk] = hv;
            return true;
          },
          [&](const char* data, size_t len) {
            out.body.append(data, len);
            return req.on_body(std::string_view(data, len));
          });
    } else {
      res = cli.Get(path, hdrs);
    }
  } else if (req.method == HttpMethod::kOptions) {
    res = cli.Options(path, hdrs);
  } else if (req.method == HttpMethod::kDelete) {
    res = req.body.empty() ? cli.Delete(path, hdrs)
                           : cli.Delete(path, hdrs, req.body, content_type);
  } else if (req.on_body) {
    res = cli.Post(path, hdrs, req.body, content_type,
                   [&](const char* data, size_t len) {
                     out.body.append(data, len);
                     return req.on_body(std::string_view(data, len));
                   });
  } else {
    res = cli.Post(path, hdrs, req.body, content_type);
  }

  if (!res && out.status == 0) {
    throw client::Error(client::ErrorCode::kNetwork,
                        httplib::to_string(res.error()), true, 0);
  }
  if (res) {
    out.status = res->status;
    if (out.body.empty()) out.body = res->body;
    for (const auto& [hk, hv] : res->headers) out.headers[hk] = hv;
  }
  if (!req.allow_http_errors && (out.status < 200 || out.status >= 300)) {
    const auto code =
        (out.status == 429 || out.status == 503) ? client::ErrorCode::kRateLimited
        : (out.status == 401 || out.status == 403)
            ? client::ErrorCode::kAuthentication
        : out.status >= 500 ? client::ErrorCode::kServer
                            : client::ErrorCode::kBadRequest;
    throw client::Error(
        code, "HTTP " + std::to_string(out.status) + ": " + out.body,
        out.status == 429 || out.status >= 500, static_cast<int>(out.status),
        retry_after(out.headers));
  }
  return out;
}

class WebSocket {
 public:
  WebSocket(const std::string& url, client::Milliseconds timeout,
            const std::atomic<bool>* cancel)
      : cancel_(cancel) {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
    curl_ = curl_easy_init();
    if (!curl_) throw std::runtime_error("curl_easy_init failed");
    curl_easy_setopt(curl_, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl_, CURLOPT_CONNECT_ONLY, 2L);
    curl_easy_setopt(curl_, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl_, CURLOPT_NOPROXY, "*");
    curl_easy_setopt(curl_, CURLOPT_PROTOCOLS_STR, "ws");
    curl_easy_setopt(curl_, CURLOPT_CONNECTTIMEOUT_MS,
                     static_cast<long>(std::max<int64_t>(1, timeout.count())));
    curl_easy_setopt(curl_, CURLOPT_TIMEOUT_MS,
                     static_cast<long>(std::max<int64_t>(1, timeout.count())));
    const CURLcode rc = curl_easy_perform(curl_);
    if (rc != CURLE_OK) {
      curl_easy_cleanup(curl_);
      curl_ = nullptr;
      throw std::runtime_error(curl_easy_strerror(rc));
    }
    curl_easy_getinfo(curl_, CURLINFO_ACTIVESOCKET, &sock_);
  }

  ~WebSocket() {
    close();
    if (curl_) curl_easy_cleanup(curl_);
  }

  void send_text(const std::string& text) {
    std::lock_guard<std::mutex> lock(io_mu_);
    size_t off = 0;
    while (off < text.size() && !stopped()) {
      size_t sent = 0;
      const CURLcode rc = curl_ws_send(
          curl_, text.data() + off, text.size() - off, &sent, 0, CURLWS_TEXT);
      if (rc == CURLE_OK) {
        off += sent;
      } else if (rc == CURLE_AGAIN) {
        poll_sock(POLLOUT, 20);
      } else {
        throw std::runtime_error(curl_easy_strerror(rc));
      }
    }
  }

  void run(const std::function<void(std::string_view)>& on_msg) {
    std::string accum;
    while (!stopped()) {
      char buf[16384];
      size_t got = 0;
      const curl_ws_frame* meta = nullptr;
      CURLcode rc = CURLE_OK;
      {
        std::lock_guard<std::mutex> lock(io_mu_);
        rc = curl_ws_recv(curl_, buf, sizeof(buf), &got, &meta);
      }
      if (rc == CURLE_OK && meta != nullptr) {
        if (meta->flags & CURLWS_CLOSE) return;
        if (meta->flags & CURLWS_TEXT) {
          accum.append(buf, got);
          if (meta->bytesleft == 0 && !(meta->flags & CURLWS_CONT)) {
            on_msg(accum);
            accum.clear();
          }
        }
        continue;
      }
      if (rc == CURLE_AGAIN) {
        poll_sock(POLLIN, 20);
        continue;
      }
      return;
    }
  }

  void close() {
    // Do not call ::shutdown() on libcurl's CURLINFO_ACTIVESOCKET fd: libcurl
    // owns that descriptor and may close it before ~WebSocket(), allowing the
    // OS to hand the same fd number to another subsystem (e.g. a libzmq
    // signaler socketpair). Setting closed_ wakes run() within its 20 ms poll.
    closed_.store(true, std::memory_order_relaxed);
  }

 private:
  bool stopped() const {
    return closed_.load(std::memory_order_relaxed) ||
           (cancel_ != nullptr && cancel_->load(std::memory_order_relaxed));
  }
  void poll_sock(short events, int ms) {
    if (sock_ == CURL_SOCKET_BAD) {
      std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      return;
    }
    pollfd pfd{};
    pfd.fd = static_cast<int>(sock_);
    pfd.events = events;
    (void)::poll(&pfd, 1, ms);
  }
  CURL* curl_ = nullptr;
  curl_socket_t sock_ = CURL_SOCKET_BAD;
  const std::atomic<bool>* cancel_ = nullptr;
  std::atomic<bool> closed_{false};
  std::mutex io_mu_;
};

}  // namespace test_http

namespace umminfer {
namespace uctest {

extern int g_failures;
extern const char* g_current_test;

constexpr std::chrono::seconds kStateWait{30};

#define RUN(call)           \
  do {                      \
    g_current_test = #call; \
    call;                   \
  } while (0)

void check(bool condition, const char* message);
void wait_until(const std::function<bool()>& condition, const char* message);

struct EventLog {
  std::mutex mu;
  std::vector<UnifiedEvent> events;
  std::map<std::string, UnifiedEvent> terminals;
  // Every on_terminal invocation, counted separately from the first-only
  // terminal map. Without this, emplace makes terminal_count() always <= 1 and
  // a duplicate-terminal bug could not be observed.
  std::map<std::string, int> terminal_callbacks;

  void add(const UnifiedEvent& event) {
    std::lock_guard<std::mutex> lock(mu);
    events.push_back(event);
  }
  void finish(const UnifiedEvent& event) {
    std::lock_guard<std::mutex> lock(mu);
    // Keep the first terminal for state checks, but count every callback.
    terminals.emplace(event.request_id, event);
    ++terminal_callbacks[event.request_id];
  }
  bool has_terminal(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu);
    return terminals.count(id) != 0;
  }
  std::optional<UnifiedEvent> terminal_for(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = terminals.find(id);
    return it == terminals.end() ? std::nullopt : std::optional(it->second);
  }
  size_t terminal_count(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = terminal_callbacks.find(id);
    return it == terminal_callbacks.end() ? 0 : static_cast<size_t>(it->second);
  }
  // Backwards-compatible single-request view used by the other tests.
  bool has_terminal() {
    std::lock_guard<std::mutex> lock(mu);
    return !terminals.empty();
  }
  std::optional<UnifiedEvent> terminal_event() {
    std::lock_guard<std::mutex> lock(mu);
    return terminals.empty() ? std::nullopt
                             : std::optional(terminals.begin()->second);
  }
  size_t size() {
    std::lock_guard<std::mutex> lock(mu);
    return events.size();
  }
  std::vector<UnifiedEvent> snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return events;
  }
};


struct IpcDir {
  std::string path;
  std::vector<std::string> files;

  static IpcDir create(const char* tag) {
    std::string templ =
        std::string("/tmp/omni-unified-") + tag + "-XXXXXX";
    std::vector<char> buffer(templ.begin(), templ.end());
    buffer.push_back('\0');
    char* made = mkdtemp(buffer.data());
    if (made == nullptr) {
      throw std::runtime_error(std::string("mkdtemp failed: ") +
                               std::strerror(errno));
    }
    IpcDir dir;
    dir.path = made;  // mkdtemp itself applies 0700
    for (const char* name : {"asr", "vlm", "image", "tts", "done", "abort"}) {
      dir.files.push_back(dir.path + "/" + name);
    }
    return dir;
  }

  ~IpcDir() {
    for (const auto& file : files) std::remove(file.c_str());
    // rmdir only succeeds when the directory holds nothing this run did not
    // create; it never recurses into a foreign path.
    ::rmdir(path.c_str());
  }

  std::string endpoint(const char* name) const {
    return "ipc://" + path + "/" + name;
  }
};


struct Harness {
  IpcDir dir;
  PullSocket asr_recv;
  PullSocket vlm_recv;
  PullSocket vlm2_recv;
  std::unique_ptr<PullSocket> vlm3_recv;
  PullSocket image_recv;
  PullSocket tts_recv;
  PullSocket video_recv;
  PushSocket event_push;
  Coordinator coordinator;
  std::thread pump;
  // broadcast_abort pushes AbortMessage on the same stage PULL sockets, so the
  // fake stages observe cancels here. The PUSH path is the reliable ordered
  // one; the test deliberately does not depend on PUB slow-joiner timing.
  std::mutex abort_mu;
  std::vector<std::string> aborted_legs;

  explicit Harness(const char* tag, bool start_pump_thread = false,
                   bool enable_vlm3 = false)
      : dir(IpcDir::create(tag)),
        asr_recv(dir.endpoint("asr"), true),
        vlm_recv(dir.endpoint("vlm"), true),
        vlm2_recv(dir.endpoint("vlm2"), true),
        image_recv(dir.endpoint("image"), true),
        tts_recv(dir.endpoint("tts"), true),
        video_recv(dir.endpoint("video"), true),
        event_push(dir.endpoint("done")),
        coordinator(dir.endpoint("done"), dir.endpoint("abort")) {
    asr_recv.start();
    vlm_recv.start();
    vlm2_recv.start();
    if (enable_vlm3) {
      vlm3_recv = std::make_unique<PullSocket>(dir.endpoint("vlm3"), true);
      vlm3_recv->start();
    }
    image_recv.start();
    tts_recv.start();
    video_recv.start();
    coordinator.register_stage("asr", dir.endpoint("asr"));
    coordinator.register_stage("vlm", dir.endpoint("vlm"));
    // Optional legs stay out of the readiness gate, matching production wiring.
    coordinator.register_stage("vlm2", dir.endpoint("vlm2"));
    if (enable_vlm3) {
      coordinator.register_stage("vlm3", dir.endpoint("vlm3"));
    }
    coordinator.register_stage("image", dir.endpoint("image"));
    coordinator.register_stage("tts", dir.endpoint("tts"));
    coordinator.register_stage("video", dir.endpoint("video"));
    coordinator.start();
    if (start_pump_thread) start_pump();
    event_push.connect();
  }

  // Config with all optional output stages enabled.
  UnifiedConfig mixed_config() const {
    UnifiedConfig config;
    config.image_stage = "image";
    config.tts_stage = "tts";
    config.video_stage = "video";
    return config;
  }

  void start_pump() {
    pump = std::thread([this] { coordinator.run(); });
  }

  ~Harness() {
    coordinator.stop();
    if (pump.joinable()) pump.join();
    event_push.close();
    asr_recv.close();
    vlm_recv.close();
    vlm2_recv.close();
    if (vlm3_recv) vlm3_recv->close();
    image_recv.close();
    tts_recv.close();
    video_recv.close();
    vlm3_recv.reset();
  }

  std::optional<SubmitMessage> next_submit(PullSocket& socket) {
    // Abort frames share the stage PULL socket: broadcast_abort pushes to every
    // stage socket, and the real Stage drains them in handle_message. The fake
    // stage records them and skips to the next submit frame.
    const char* leg = (&socket == &asr_recv)     ? "asr"
                      : (&socket == &vlm_recv)   ? "vlm"
                      : (&socket == &vlm2_recv)  ? "vlm2"
                      : (vlm3_recv && &socket == vlm3_recv.get()) ? "vlm3"
                      : (&socket == &image_recv) ? "image"
                      : (&socket == &video_recv) ? "video"
                                                 : "tts";
    const auto deadline = std::chrono::steady_clock::now() + kStateWait;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        // The loop only exits here after the full poll budget with no submit
        // frame on the socket, so "not yet" cannot be reported as "never".
        std::cerr << "DIAG: no " << leg << " submit within "
                  << kStateWait.count() << " s; coordinator still had "
                  << coordinator.in_flight() << " request(s) in flight\n";
        return std::nullopt;
      }
      const auto left =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count();
      auto msg = socket.recv_timeout(static_cast<int>(left < 100 ? left : 100));
      if (!msg) continue;
      if (auto* abort = std::get_if<AbortMessage>(&*msg)) {
        std::lock_guard<std::mutex> lock(abort_mu);
        aborted_legs.push_back(abort->request_id);
        continue;
      }
      if (auto* submit = std::get_if<SubmitMessage>(&*msg)) return *submit;
    }
  }

  // Drains one stage inbox until the abort for leg_id is observed. Unlike
  // wait_abort it polls only the given socket, so a tts/image abort is not
  // missed and no other stage's frames are consumed.
  bool wait_abort_on(PullSocket& socket, const std::string& leg_id) {
    const auto deadline = std::chrono::steady_clock::now() + kStateWait;
    while (!saw_abort(leg_id) && std::chrono::steady_clock::now() < deadline) {
      auto msg = socket.recv_timeout(50);
      if (!msg) continue;
      if (auto* abort = std::get_if<AbortMessage>(&*msg)) {
        std::lock_guard<std::mutex> lock(abort_mu);
        aborted_legs.push_back(abort->request_id);
      }
    }
    return saw_abort(leg_id);
  }

  // Drains both stage inboxes until the abort for leg_id is observed. The loop
  // ends on the state change or the budget, not after a fixed slice count.
  bool wait_abort(const std::string& leg_id) {
    const auto deadline = std::chrono::steady_clock::now() + kStateWait;
    while (!saw_abort(leg_id) && std::chrono::steady_clock::now() < deadline) {
      for (PullSocket* socket : {&asr_recv, &vlm_recv}) {
        auto msg = socket->recv_timeout(50);
        if (!msg) continue;
        if (auto* abort = std::get_if<AbortMessage>(&*msg)) {
          std::lock_guard<std::mutex> lock(abort_mu);
          aborted_legs.push_back(abort->request_id);
        }
      }
    }
    return saw_abort(leg_id);
  }

  bool saw_abort(const std::string& leg_id) {
    std::lock_guard<std::mutex> lock(abort_mu);
    for (const auto& id : aborted_legs) {
      if (id == leg_id) return true;
    }
    return false;
  }

  void record_abort(const std::string& leg_id) {
    std::lock_guard<std::mutex> lock(abort_mu);
    aborted_legs.push_back(leg_id);
  }

  // Negative assertion: only the PUSH abort path can arrive, never a submit.
  bool no_submit(PullSocket& socket) {
    while (true) {
      auto msg = socket.recv_timeout(200);
      if (!msg) return true;
      if (auto* abort = std::get_if<AbortMessage>(&*msg)) {
        std::lock_guard<std::mutex> lock(abort_mu);
        aborted_legs.push_back(abort->request_id);
        continue;
      }
      if (auto* submit = std::get_if<SubmitMessage>(&*msg)) {
        (void)submit;
        return false;
      }
    }
  }


  void stream(const std::string& id, const std::string& stage, Value chunk) {
    StreamMessage msg;
    msg.request_id = id;
    msg.from_stage = stage;
    msg.chunk = std::move(chunk);
    event_push.send(Message{std::move(msg)});
  }

  void complete(const std::string& id, const std::string& stage, bool success,
                Value result,
                std::optional<std::string> error = std::nullopt) {
    CompleteMessage msg;
    msg.request_id = id;
    msg.from_stage = stage;
    msg.success = success;
    msg.result = std::move(result);
    msg.error = std::move(error);
    event_push.send(Message{std::move(msg)});
  }
};


struct RetiredSinkProbe {
  std::mutex mu;
  std::vector<std::string> calls;
  bool stream_active = false;
  bool overlapped = false;
  bool nested = false;
  std::thread::id stream_thread;
  bool throw_after_stream = false;
  bool throw_after_complete = false;
  int stream_calls = 0;
  std::function<void()> stream_action;
  std::promise<void> stream_entered;
  std::future<void> stream_entered_future = stream_entered.get_future();
  std::promise<void> release_stream;
  std::shared_future<void> release_stream_future = release_stream.get_future().share();

  void stream(const StreamMessage&) {
    bool first = false;
    {
      std::lock_guard<std::mutex> lock(mu);
      calls.push_back("stream");
      stream_active = true;
      stream_thread = std::this_thread::get_id();
      first = ++stream_calls == 1;
    }
    if (first) stream_entered.set_value();
    if (stream_action) stream_action();
    release_stream_future.wait();
    {
      std::lock_guard<std::mutex> lock(mu);
      stream_active = false;
    }
    if (throw_after_stream) throw std::runtime_error("previous stream failed");
  }

  void complete(const RequestInfo&) {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stream_active) {
        overlapped = true;
        if (std::this_thread::get_id() == stream_thread) nested = true;
      }
      calls.push_back("complete");
    }
    if (throw_after_complete) throw std::runtime_error("previous complete failed");
  }

  size_t call_count() {
    std::lock_guard<std::mutex> lock(mu);
    return calls.size();
  }

  void release() { release_stream.set_value(); }

  void check_order(const char* tag) {
    check_order_with_exceptions(tag, {"stream", "complete"});
  }

  void check_order_with_exceptions(
      const char* tag, const std::vector<std::string>& expected) {
    std::vector<std::string> order;
    bool saw_overlap = false;
    bool saw_nested = false;
    {
      std::lock_guard<std::mutex> lock(mu);
      order = calls;
      saw_overlap = overlapped;
      saw_nested = nested;
    }
    std::cerr << tag << "=";
    for (const auto& call : order) std::cerr << call << ",";
    std::cerr << " OVERLAP=" << saw_overlap << " NESTED=" << saw_nested << "\n";
    check(order == expected, "forwarded callback order or drain is wrong");
    check(!saw_overlap, "forwarded completion overlapped the active stream callback");
    check(!saw_nested, "forwarded completion nested inside the stream callback");
  }
};


struct SyntheticVadResult {
  std::vector<size_t> starts;
  std::vector<size_t> stops;
  size_t max_candidates = 0;
  size_t max_reference_samples = 0;
};


struct OnlineCppFixture {
  std::filesystem::path root;
  json plan;
  std::vector<openai_detail::OnlineScheduleEntry> schedule;
  std::string config_path;

  ~OnlineCppFixture() {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
};


// Shared helper functions; definitions live in harness.cpp.
Value::Map part(const std::string& type);
StagePayload audio_request(const std::string& modality = "audio");
Value image_part(const std::string& url = "data:image/png;base64,AA");
StagePayload image_part_request(const std::string& url = "data:image/png;base64,AA");
StagePayload joint_request(const std::string& session_id = "",
                           const std::string& image_url = "");
StagePayload audio_leg_request(bool asr_partials);
Value::Map text_chunk(const std::string& text, bool is_final);
Value::Map text_result(const std::string& text);
StagePayload mixed_request(bool want_image, bool want_audio,
                           const std::string& image_prompt = "",
                           const std::string& voice = "Tina",
                           bool want_video = false,
                           const std::string& video_prompt = "",
                           const std::string& session_id = "");
Value artifact_result(const std::string& media_type,
                      const std::string& mime_type, std::string bytes,
                      Value::Map extra = {});
std::vector<std::pair<std::string, std::string>> prompt_roles(
    const StagePayload& vlm_payload);
StagePayload vlm_only_request(bool as_string, bool with_image);
size_t occurrences(const std::string& text, const std::string& needle);
nlohmann::json public_audio_body(int max_tokens = 37);
UnifiedConfig history_config(size_t max_turns, size_t max_chars);
std::vector<std::string> sse_data_payloads(const std::string& body);
StagePayload streamed_audio_request();
StagePayload realtime_playback_request(const std::string& session_id);
UnifiedConfig realtime_history_config(const Harness& h);
StagePayload narrative_request(bool want_image, bool want_video,
                               bool want_audio,
                               const std::string& visual_mode, int max_slots,
                               bool audio_stream = false);
size_t count_kind(EventLog& log, UnifiedEvent::Kind kind);
std::string online_test_value(const std::string& key,
                              const openai_detail::OnlineScheduleEntry& entry,
                              int attempt);

// All 149 test entry points; domain-local helpers stay private.
void test_active_reentry_exception_drains();
void test_asr_failure();
void test_asr_malformed_result_fails();
void test_asr_partials_cancel();
void test_asr_partials_default_off();
void test_asr_partials_error();
void test_asr_partials_opt_in();
void test_asr_plain_string_result();
void test_cancel_after_asr_completed_swallows_vlm();
void test_cancel_before_pumped_completion();
void test_cancel_cannot_overtake_partial_dispatch();
void test_cancel_for_session_rejects_foreign_session();
void test_cancel_handoff_race_stress();
void test_cancel_propagates_to_both_stages();
void test_construction_after_pump_start_rejected();
void test_control_message_parse_contract();
void test_destructor_suppresses_previous_sink_exception();
void test_destructor_synchronizes_inflight_callback();
void test_direct_engine_video_input_modality_rejected_even_with_video_stage();
void test_duplicate_final_and_out_of_order();
void test_early_warmup_gate_policy();
void test_echo_robust_vad_delay_bounds_and_session_isolation();
void test_echo_robust_vad_echo_and_double_talk();
void test_energy_vad_speech_transitions();
void test_explicit_anchor_completion();
void test_explicit_anchor_failure_cancel_and_validation();
void test_explicit_anchor_http_wire();
void test_explicit_image_reference_chain();
void test_forwarded_sink_cancel_order(bool);
void test_gdr_rdma_config_stripes_and_wire_schema();
void test_joint_image_audio();
void test_joint_image_remote_url();
void test_loopback_default_host_allowlist();
void test_media_contract_errors();
void test_mixed_artifact_aggregate_60mib_boundary();
void test_mixed_artifact_limits_become_leg_errors();
void test_mixed_cancel_aborts_every_submitted_leg();
void test_mixed_cancel_before_fanout_blocks_legs();
void test_mixed_chunk_seq_reservation();
void test_mixed_fanout_join_and_prompt_rules();
void test_mixed_image_prompt_falls_back_to_answer();
void test_mixed_join_release_then_late_complete();
void test_mixed_partial_leg_failure_keeps_artifacts();
void test_mixed_previous_stream_tolerates_bin_chunk();
void test_mixed_video_cancel_and_session_ownership();
void test_mixed_video_failure_and_artifact_limit();
void test_mixed_video_lifecycle_and_prompt_rules();
void test_narrative_cancel_aborts_slots_and_tts();
void test_narrative_continuity_http_and_engine();
void test_narrative_eof_and_terminal_result();
void test_narrative_interleaved_slots_and_streaming_tts();
void test_narrative_max_slots_and_zero_marker_fallback();
void test_narrative_parser_unit();
void test_narrative_semantic_alignment_w2();
void test_narrative_semantic_route_corpus();
void test_narrative_streaming_opening_director_prompt();
void test_narrative_streaming_opening_slots_and_tts();
void test_narrative_unterminated_directive_never_reaches_tts();
void test_narrative_vlm_failure_aborts_slots();
void test_non_unified_null_video_field_compatible();
void test_nonstream_asr_synthesizes_final();
void test_online_attestation_python_canonical_fixtures();
void test_openai_client_behavior_logprobs();
void test_openai_client_nonstream_mixed_roundtrip();
void test_openai_client_teacache_and_narrative();
void test_openai_client_video_and_wire_limit_boundary();
void test_previous_sink_reentry_does_not_deadlock();
void test_public_http_admin_drain_counts_media_inflight();
void test_public_http_admin_drain_gate();
void test_public_http_admin_undrain_restores_admissions();
void test_public_http_asr_model_failure();
void test_public_http_asr_request_native_allocator_telemetry();
void test_public_http_audio_speech();
void test_public_http_audio_speech_without_tts();
void test_public_http_behavior_logprobs();
void test_public_http_cancel_during_vlm();
void test_public_http_finish_reason_length_and_router_reset();
void test_public_http_joint_input();
void test_public_http_mixed_artifact_stream();
void test_public_http_mixed_partial_failure();
void test_public_http_mixed_video_stream_and_abort();
void test_public_http_multiturn_multimodal();
void test_public_http_narrative_sse();
void test_public_http_narrative_validation();
void test_public_http_nonstream_mixed_all_modalities();
void test_public_http_nonstream_mixed_partial_failure();
void test_public_http_nonstream_mixed_rejections();
void test_public_http_nonstream_text_only_compatible();
void test_public_http_nonunified_top_p_seed_passthrough();
void test_public_http_online_attestation_retry_cancel();
void test_public_http_overload_503();
void test_public_http_process_bound_stage_identity();
void test_public_http_request_native_allocator_telemetry();
void test_public_http_session_history();
void test_public_http_session_id_requires_unified();
void test_public_http_top_p_seed_passthrough();
void test_public_http_unified_errors();
void test_public_http_unified_sse();
void test_public_http_video_teacache_thresh();
void test_public_http_video_url_input();
void test_public_http_visual_render();
void test_public_http_vlm_only();
void test_public_http_vlm_only_stream();
void test_public_http_wave7_media_passthrough_and_tts_chunk_meta();
void test_queue_cap_backpressure();
void test_queue_cap_concurrent_submit();
void test_realtime_barge_in_history_before_and_after_vlm();
void test_realtime_deterministic_coordinator_history_stress();
void test_realtime_playback_completion_and_default_exclusion();
void test_realtime_spoken_audio_format_and_leg_error();
void run_w155_tri_lane_reflex_subtest();
void run_w157_action_cancel_preempt_subtest(
    Harness& h, UnifiedEngine& engine, RealtimeApi& rt);
void test_retire_wait_fallback_order();
void test_retired_cross_thread_order();
void test_retired_reentry_exception_drains();
void test_retired_same_thread_reentry();
void test_session_history_cancel_error_excluded();
void test_session_history_char_eviction();
void test_session_history_concurrent();
void test_session_history_default_off();
void test_session_history_isolation();
void test_session_history_order();
void test_session_history_restart_drops();
void test_session_history_session_eviction();
void test_session_history_turn_eviction();
void test_session_reuse();
void test_session_reuse_concurrent();
void test_simple_scheduler_batch_and_abort_tombstone();
void test_stage_dual_channel_abort_emits_one_terminal();
void test_stage_heartbeat_reregisters_after_coordinator_restart();
void test_stage_submit_fallback_and_failure_completion();
void test_streamed_tts_active_bound_drains_all_sentences();
void test_streamed_tts_chunk_limit_aborts();
void test_streamed_tts_long_stream_drains_past_aggregate_cap();
void test_streamed_tts_markdown_spans_and_cursors();
void test_streamed_tts_sentence_fanout();
void test_streamed_tts_submit_failure_becomes_leg_error();
void test_streaming_asr_malformed_final_fails();
void test_streaming_asr_to_vlm();
void test_unified_metrics_cancel_race_and_release_gauge();
void test_unified_multiturn_engine_and_schema();
void test_unknown_id_wait_fails();
void test_upstream_media_proxy_routes();
void test_vlm_failure();
void test_vlm_only_image_text();
void test_vlm_only_session_history();
void test_vlm_only_string_content();
void test_vlm_result_text_contract();
void test_w3_artifact_slice_strips_internal_keys();
void test_w3_cross_layer_unified_wire_surface();
void test_w3_primary_failure_terminal_legs_are_terminal();
void test_w6_oneshot_semantics();

}  // namespace uctest
}  // namespace umminfer
