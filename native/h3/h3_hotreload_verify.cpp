// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA GPU verification harness for MiniMax-H3-Image P3b .cubin live
// hot-reload + CudaGraphGuard + 2PC rollback (ZERO weight reload).

#include "engine.hpp"
#include "h3_hotload.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace umminfer::h3;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("VERIFY FAIL: " + msg);
  }
}

std::string read_file_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open file: " + path);
  const std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::string out(static_cast<size_t>(sz), '\0');
  if (!in.read(out.data(), sz))
    throw std::runtime_error("cannot read file: " + path);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/data01/models/MiniMax-H3-Image";
  std::string cubin_path;
  std::string prompt =
      "A cinematic photograph of a red fox standing on fresh snow in a pine "
      "forest at golden hour";
  int width = 1024;
  int height = 1024;
  uint64_t seed = 42;
  int gpu = 0;
  int text_gpu = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--model") model_dir = next();
    else if (arg == "--cubin") cubin_path = next();
    else if (arg == "--prompt") prompt = next();
    else if (arg == "--width") width = std::stoi(next());
    else if (arg == "--height") height = std::stoi(next());
    else if (arg == "--seed") seed = std::stoull(next());
    else if (arg == "--gpu") gpu = std::stoi(next());
    else if (arg == "--text-gpu") text_gpu = std::stoi(next());
    else throw std::runtime_error("unknown arg: " + arg);
  }
  require(!cubin_path.empty(), "--cubin <path> is required");

  const std::string cubin_bytes = read_file_bytes(cubin_path);
  const std::string cubin_sha = cubin_sha256_hex(cubin_bytes);
  std::printf("[H3-HOT] model=%s cubin=%s (%zu bytes, sha256=%s)\n",
              model_dir.c_str(), cubin_path.c_str(), cubin_bytes.size(),
              cubin_sha.c_str());

  // 1. Construct resident FP8 engine (zero weight reload after this point).
  H3ResidentEngine eng(model_dir, gpu, text_gpu, /*fp8=*/true);
  const auto st0 = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf("[H3-HOT] init status: %s\n", st0.dump().c_str());
  require(!st0.at("hot_active").get<bool>(), "expected hot_active=false initially");
  require(st0.at("weights_preserved").get<bool>(), "expected weights_preserved=true");
  require(st0.at("text_encoder_resident").get<bool>(),
          "expected text_encoder_resident=true on single 96GB H20 FP8");
  require(st0.at("logic_generation").get<uint64_t>() == 1,
          "expected logic_generation=1 initially");

  // 2. Baseline generation (built-in static CUDA kernels).
  H3Timings t_before{};
  const std::string png_before =
      eng.generate_png(prompt, width, height, seed, &t_before);
  const std::string sha_before = cubin_sha256_hex(png_before);
  const auto st_before = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf(
      "[H3-HOT] BEFORE reload: bytes=%zu sha256=%s encode=%ldms denoise=%ldms "
      "vae=%ldms total=%ldms captures=%llu replays=%llu\n",
      png_before.size(), sha_before.c_str(), t_before.encode_ms,
      t_before.denoise_ms, t_before.vae_ms, t_before.total_ms,
      (unsigned long long)st_before.at("guard_captures").get<uint64_t>(),
      (unsigned long long)st_before.at("guard_replays").get<uint64_t>());
  require(!png_before.empty(), "png_before must be non-empty");
  const uint64_t cap_before = st_before.at("guard_captures").get<uint64_t>();
  require(cap_before >= 1, "expected >= 1 CUDA Graph capture before reload");

  // 3. Fail-closed bad SHA-256 test.
  const std::string bad_sha(64, '0');
  const H3KernelReloadResult bad_res =
      eng.reload_kernels_cubin(cubin_path, bad_sha);
  const auto st_after_bad = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf("[H3-HOT] BAD SHA reject: committed=%s err=\"%s\" status=%s\n",
              bad_res.committed ? "true" : "false", bad_res.error.c_str(),
              st_after_bad.dump().c_str());
  require(!bad_res.committed, "bad SHA-256 must be rejected fail-closed");
  require(!st_after_bad.at("hot_active").get<bool>(),
          "hot_active must remain false after rejected reload");
  require(st_after_bad.at("logic_generation").get<uint64_t>() == 1,
          "logic_generation must remain 1 after rejected reload");
  require(st_after_bad.at("guard_invalidations").get<uint64_t>() == 0,
          "guard_invalidations must remain 0 after rejected reload");

  // 4. Live .cubin hot-reload with verified SHA-256.
  const H3KernelReloadResult rel =
      eng.reload_kernels_cubin(cubin_path, cubin_sha);
  const auto st_rel = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf(
      "[H3-HOT] RELOAD: committed=%s gen=%llu inc=%llu drain_ms=%.3f "
      "load_ms=%.3f total_ms=%.3f sha256=%s invalidations=%llu\n",
      rel.committed ? "true" : "false",
      (unsigned long long)rel.logic_generation,
      (unsigned long long)rel.incarnation, rel.drain_ms, rel.load_ms,
      rel.total_ms, rel.sha256.c_str(),
      (unsigned long long)rel.guard_stats.guard_invalidations);
  std::printf("[H3-HOT] status after reload: %s\n", st_rel.dump().c_str());
  require(rel.committed, "reload_kernels_cubin failed: " + rel.error);
  require(rel.logic_generation == 2, "expected logic_generation=2");
  require(rel.incarnation == 2, "expected incarnation=2");
  require(rel.sha256 == cubin_sha, "reload sha256 mismatch");
  require(st_rel.at("hot_active").get<bool>(), "expected hot_active=true");
  require(st_rel.at("weights_preserved").get<bool>(),
          "expected weights_preserved=true");
  require(st_rel.at("guard_invalidations").get<uint64_t>() == 1,
          "expected guard_invalidations=1 after reload");

  // 5. Generate after hot-reload (same prompt & seed -> bit-exact PNG + graph recapture).
  H3Timings t_after{};
  const std::string png_after =
      eng.generate_png(prompt, width, height, seed, &t_after);
  const std::string sha_after = cubin_sha256_hex(png_after);
  const auto st_after = nlohmann::json::parse(eng.hot_reload_status_json());
  const uint64_t cap_after = st_after.at("guard_captures").get<uint64_t>();
  std::printf(
      "[H3-HOT] AFTER reload: bytes=%zu sha256=%s match=%s encode=%ldms "
      "denoise=%ldms vae=%ldms total=%ldms captures=%llu replays=%llu\n",
      png_after.size(), sha_after.c_str(),
      (sha_after == sha_before ? "EXACT" : "DIFF"), t_after.encode_ms,
      t_after.denoise_ms, t_after.vae_ms, t_after.total_ms,
      (unsigned long long)cap_after,
      (unsigned long long)st_after.at("guard_replays").get<uint64_t>());
  require(st_after.at("hot_active").get<bool>(), "hot_active should stay true");
  require(cap_after > cap_before,
          "expected CUDA Graph recapture count to increment after hot-reload");
  require(sha_after == sha_before,
          "PNG SHA-256 mismatch after hot-reload (expected bit-exact parity)");

  // 6. Rollback to statically linked built-in kernels.
  const H3KernelReloadResult rb = eng.rollback_kernels_cubin();
  const auto st_rb = nlohmann::json::parse(eng.hot_reload_status_json());
  std::printf(
      "[H3-HOT] ROLLBACK: committed=%s gen=%llu inc=%llu drain_ms=%.3f "
      "total_ms=%.3f invalidations=%llu\n",
      rb.committed ? "true" : "false", (unsigned long long)rb.logic_generation,
      (unsigned long long)rb.incarnation, rb.drain_ms, rb.total_ms,
      (unsigned long long)rb.guard_stats.guard_invalidations);
  std::printf("[H3-HOT] status after rollback: %s\n", st_rb.dump().c_str());
  require(rb.committed, "rollback_kernels_cubin failed: " + rb.error);
  require(rb.logic_generation == 3, "expected logic_generation=3 after rollback");
  require(rb.incarnation == 3, "expected incarnation=3 after rollback");
  require(!st_rb.at("hot_active").get<bool>(),
          "expected hot_active=false after rollback");
  require(st_rb.at("weights_preserved").get<bool>(),
          "expected weights_preserved=true after rollback");
  require(st_rb.at("guard_invalidations").get<uint64_t>() == 2,
          "expected guard_invalidations=2 after rollback");

  // 7. Generate after rollback -> exact SHA-256 match + recapture incremented.
  H3Timings t_rb{};
  const std::string png_rb =
      eng.generate_png(prompt, width, height, seed, &t_rb);
  const std::string sha_rb = cubin_sha256_hex(png_rb);
  const auto st_rb_gen = nlohmann::json::parse(eng.hot_reload_status_json());
  const uint64_t cap_rb = st_rb_gen.at("guard_captures").get<uint64_t>();
  std::printf(
      "[H3-HOT] AFTER rollback: bytes=%zu sha256=%s match=%s encode=%ldms "
      "denoise=%ldms vae=%ldms total=%ldms captures=%llu replays=%llu\n",
      png_rb.size(), sha_rb.c_str(), (sha_rb == sha_before ? "EXACT" : "DIFF"),
      t_rb.encode_ms, t_rb.denoise_ms, t_rb.vae_ms, t_rb.total_ms,
      (unsigned long long)cap_rb,
      (unsigned long long)st_rb_gen.at("guard_replays").get<uint64_t>());
  require(!st_rb_gen.at("hot_active").get<bool>(),
          "hot_active must remain false after rollback");
  require(cap_rb > cap_after,
          "expected CUDA Graph recapture count to increment after rollback");
  require(sha_rb == sha_before,
          "PNG SHA-256 mismatch after rollback (expected bit-exact parity)");

  std::printf("[H3-HOT] ALL CHECKS PASSED!\n");
  return 0;
}
