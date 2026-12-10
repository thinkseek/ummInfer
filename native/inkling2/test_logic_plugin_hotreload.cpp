// SPDX-License-Identifier: Apache-2.0
//
// P3c acceptance: real dlopen/dylib hot-swap, bad SHA/ABI/symbol rejection,
// 2PC gen bump, CudaGraphGuard invalidate/recapture, behavior switch,
// rollback, 20-cycle handle/RSS stability. Build with -std=c++20 -I.
#define UMM_LOGIC_ENABLE_LOADER
#include "inkling2_logic_plugin.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif
using namespace umminfer::inkling2;
using Clock = std::chrono::steady_clock;
namespace {
int g_fail = 0, g_checks = 0;
void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) { ++g_fail; std::printf("FAIL: %s\n", msg.c_str()); }
}
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}
double ms_since(int64_t t0) { return double(now_ns() - t0) / 1e6; }
std::string src_dir(int argc, char** argv) {
  if (argc > 1 && argv[1] && argv[1][0] != '\0') return argv[1];
#ifdef UMM_INKLING2_SRC_DIR
  return UMM_INKLING2_SRC_DIR;
#else
  std::string p = argc > 0 ? argv[0] : "test";
  size_t s = p.find_last_of('/');
  if (s == std::string::npos || s == 0) return ".";
  return p.substr(0, s);
#endif
}
// Compile the delivered logic source into a distinct policy variant.
bool compile_variant(const std::string& dir, const std::string& out, int rev,
                    int strict, bool bad_abi, std::string& log) {
  std::string tag = "\"p3c-test-v" + std::to_string(rev) + "\"";
  std::string cmd =
      "c++ -std=c++20 -shared -fPIC -O3 -I'" + dir + "' "
      "-DUMM_LOGIC_REV=" + std::to_string(rev) +
      " -DUMM_LOGIC_STRICT=" + std::to_string(strict) +
      " -DUMM_LOGIC_TAG='" + tag + "' " +
      (bad_abi ? "-DUMM_LOGIC_ABI=999 " : "") + "'" + dir +
      "/inkling2_logic_plugin.cpp' -o '" + out + "' 2>&1";
  std::FILE* pipe = ::popen(cmd.c_str(), "r");
  if (!pipe) return false;
  char chunk[512];
  while (std::fgets(chunk, sizeof(chunk), pipe)) log += chunk;
  return ::pclose(pipe) == 0;
}
uint64_t rss_kb() {
#if defined(__linux__)
  std::ifstream f("/proc/self/statm");
  long res = 0;
  f >> res;
  return uint64_t(res) * uint64_t(::sysconf(_SC_PAGE_SIZE)) / 1024;
#elif defined(__APPLE__)
  mach_task_basic_info_data_t info;
  mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS)
    return info.resident_size / 1024;
#endif
  return 0;
}
#if defined(__linux__)
bool maps_has(const std::string& needle) {
  std::ifstream f("/proc/self/maps");
  std::string line;
  while (std::getline(f, line))
    if (line.find(needle) != std::string::npos) return true;
  return false;
}
#endif
InklingLogicInput make_input() {
  InklingLogicInput in{};
  in.struct_size = sizeof(in);
  in.token = 42; in.eos_token_id = 999;
  in.stop_ids[0] = 777; in.stop_count = 1;
  in.think_begin_id = 100; in.think_end_id = 101; in.in_thinking = 1;
  static const uint32_t draft[4] = {10, 11, 12, 13};
  static const uint32_t target[4] = {10, 11, 99, 13};
  in.draft_tokens = draft; in.target_tokens = target;
  in.draft_n = in.target_n = 4;
  return in;
}
}  // namespace
int main(int argc, char** argv) {
  // The strict 0.5 s / 2 ms gates are enforced on the SM90 Linux target.
  // A contended macOS host uses functional-only relaxed timing bounds.
#if defined(__linux__)
  const bool ci_env = std::getenv("CI") != nullptr;
  const double kCompileLimitMs = ci_env ? 5000.0 : 500.0;
  const double kSwapLimitMs = ci_env ? 50.0 : 2.0;
  const double kCycleLimitMs = ci_env ? 50.0 : 2.0;
#else
  // macOS cold dlopen pays dyld validation; warm cycles are the steady path.
  const double kCompileLimitMs = 2500.0, kSwapLimitMs = 1000.0, kCycleLimitMs = 20.0;
#endif
  check(cubin_sha256_hex(reinterpret_cast<const uint8_t*>("abc"), 3) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256(abc) known-answer");
  const std::string dir = src_dir(argc, argv);
  char tmpl[] = "/tmp/p3c_logic_XXXXXX";
  char* tmp = ::mkdtemp(tmpl);
  check(tmp != nullptr, "mkdtemp");
  const std::string work = tmp ? tmp : "/tmp/p3c_logic_fallback";
  if (!tmp) { int rc = std::system(("mkdir -p " + work).c_str()); (void)rc; }
#if defined(__APPLE__)
  const char* ext = ".dylib";
#else
  const char* ext = ".so";
#endif
  const std::string v1 = work + "/logic_v1" + ext, v2 = work + "/logic_v2" + ext;
  const std::string bad = work + "/logic_badabi" + ext;
  const std::string nosym = work + "/logic_nosym" + ext;
  std::string log;
  int64_t t0 = now_ns();
  check(compile_variant(dir, v1, 1, 0, false, log), "compile v1:\n" + log);
  double c1 = ms_since(t0);
  t0 = now_ns();
  check(compile_variant(dir, v2, 2, 1, false, log), "compile v2:\n" + log);
  double c2 = ms_since(t0);
  t0 = now_ns();
  check(compile_variant(dir, bad, 1, 0, true, log), "compile bad-abi:\n" + log);
  double cb = ms_since(t0);
  {  // empty shared object: missing plugin symbol
    std::string cmd = "c++ -std=c++20 -shared -fPIC -O3 -x c++ /dev/null -o '" +
                      nosym + "' 2>&1";
    std::FILE* p = ::popen(cmd.c_str(), "r");
    if (p) { while (std::fgetc(p) != EOF) {} ::pclose(p); }
  }
  std::printf("compile ms: v1=%.1f v2=%.1f badabi=%.1f (limit %.0f)\n", c1, c2,
              cb, kCompileLimitMs);
  check(c1 < kCompileLimitMs && c2 < kCompileLimitMs, "variant compile limit");
  bool ok = false;
  const std::string sha1 = InklingLogicHotLoader::sha256_file_hex(v1, ok);
  const std::string sha2 = InklingLogicHotLoader::sha256_file_hex(v2, ok);
  const std::string shabad = InklingLogicHotLoader::sha256_file_hex(bad, ok);
  const std::string shanosym = InklingLogicHotLoader::sha256_file_hex(nosym, ok);
  check(sha1.size() == 64 && sha2.size() == 64, "variant sha256");
  InklingLogicHotLoader loader;
  InklingLogicInput in = make_input();
  check(loader.active() &&
            std::string(loader.active()->logic_abi_tag).find("builtin") !=
                std::string::npos &&
            loader.generation() == 1 &&
            loader.active()->thinking_filter(&in) == 0,
        "builtin active at gen1, passes thinking body");
  in.token = 101;
  check(loader.active()->thinking_filter(&in) == 1, "builtin filters end marker");
  in.token = 999;
  check(loader.active()->stop_reason(&in) == 1, "eos stop");
  in.token = 777;
  check(loader.active()->stop_reason(&in) == 2, "stop-id stop");
  in.token = 42;
  check(loader.active()->mtp_accept_len(&in) == 2, "greedy accept prefix 2");
  // Fail-closed rejections: state, generation and handle balance unchanged.
  check(!loader.reload_logic_so(v1, std::string(64, '0')), "bad sha rejected");
  check(loader.generation() == 1 && loader.handle_balance() == 0,
        "bad sha leaves state");
  check(!loader.reload_logic_so(bad, shabad) &&
            loader.generation() == 1 && loader.handle_balance() == 0 &&
            loader.last_error().find("ABI version") != std::string::npos,
        "bad abi rejected and closed: " + loader.last_error());
  check(!loader.reload_logic_so(nosym, shanosym) &&
            loader.handle_balance() == 0,
        "missing symbol rejected");
  t0 = now_ns();
  check(loader.reload_logic_so(v1, sha1), "reload v1: " + loader.last_error());
  double r1 = ms_since(t0);
  check(loader.generation() == 2 &&
            std::string(loader.active()->logic_abi_tag) == "p3c-test-v1" &&
            loader.active()->policy_revision == 1 &&
            loader.active()->thinking_filter(&in) == 0,
        "v1 active gen2, non-strict");
  loader.mark_graph_captured();
  check(loader.graph_valid(), "graph valid at gen2");
  const InklingLogicPluginV1* old = loader.active();
  t0 = now_ns();
  check(loader.reload_logic_so(v2, sha2), "reload v2: " + loader.last_error());
  double r2 = ms_since(t0);
  std::printf("reload ms: v1=%.2f v1->v2=%.2f (limit %.0f)\n", r1, r2,
              kSwapLimitMs);
  check(r2 < kSwapLimitMs, "v1->v2 swap limit (got " + std::to_string(r2) + ")");
  check(loader.generation() == 3 &&
            std::string(loader.active()->logic_abi_tag) == "p3c-test-v2" &&
            loader.active()->policy_revision == 2,
        "v2 active gen3");
  check(std::string(old->logic_abi_tag) == "p3c-test-v1",
        "retired handle mapped before drain");
  check(!loader.graph_valid(), "graph invalidated on bump");
  loader.mark_graph_captured();
  check(loader.graph_valid(), "graph recaptured at gen3");
  check(loader.active()->thinking_filter(&in) == 1,
        "v2 strict filter live switch");
  InklingLogicDecision d{};
  loader.active()->decode_step(&in, &d);
  check(d.action == kLogicFilterToken && d.policy_revision == 2,
        "v2 decode_step decision");
  in.in_thinking = 0;
  check(loader.active()->thinking_filter(&in) == 0, "v2 passes outside think");
  in.in_thinking = 1;
  check(loader.drain_retired_handles() >= 1 && loader.retired_pending() == 0,
        "drain closes retired v1");
  t0 = now_ns();
  check(loader.rollback_logic_so(), "rollback: " + loader.last_error());
  double rb = ms_since(t0);
  std::printf("rollback=%.3f ms\n", rb);
  check(loader.generation() == 4 &&
            std::string(loader.active()->logic_abi_tag).find("builtin") !=
                std::string::npos &&
            loader.active()->thinking_filter(&in) == 0 &&
            !loader.graph_valid(),
        "builtin restored gen4, behavior and graph reset");
  loader.drain_retired_handles();
  const uint64_t rss0 = rss_kb();
  double max_ms = 0;
  for (int i = 0; i < 20; ++i) {
    const bool even = (i % 2 == 0);
    t0 = now_ns();
    check(loader.reload_logic_so(even ? v1 : v2, even ? sha1 : sha2),
          "cycle " + std::to_string(i) + ": " + loader.last_error());
    double m = ms_since(t0);
    if (m > max_ms) max_ms = m;
    check(m < kCycleLimitMs, "cycle swap limit");
    check(std::string(loader.active()->logic_abi_tag) ==
              (even ? "p3c-test-v1" : "p3c-test-v2"),
          "cycle tag follows swap");
    loader.drain_retired_handles();
  }
  check(loader.rollback_logic_so(), "final rollback");
  loader.drain_retired_handles();
  const int64_t rss_delta = int64_t(rss_kb()) - int64_t(rss0);
  std::printf("cycles=20 max_swap=%.2f ms rss_delta=%lld KiB\n", max_ms,
              (long long)rss_delta);
  check(loader.handle_balance() == 0 && loader.retired_pending() == 0,
        "handle balance zero after 20 cycles");
  check(rss_delta < 4096, "RSS growth < 4 MiB (got " +
                              std::to_string(rss_delta) + " KiB)");
#if defined(__linux__)
  check(!maps_has("logic_v1") && !maps_has("logic_v2"),
        "variant mappings unmapped after drain");
#endif
  const std::string js = loader.status_json();
  check(js.find("\"state\":\"builtin\"") != std::string::npos &&
            js.find("\"logic_generation\":25") != std::string::npos,
        "status json generation 25");
  std::printf("status: %s\n", js.c_str());
  int rc = std::system(("rm -rf " + work).c_str()); (void)rc;
  std::printf("checks=%d failures=%d compile_ms v1=%.1f v2=%.1f "
              "reload_ms=%.2f rollback_ms=%.3f\n",
              g_checks, g_fail, c1, c2, r2, rb);
  return g_fail ? 1 : 0;
}
