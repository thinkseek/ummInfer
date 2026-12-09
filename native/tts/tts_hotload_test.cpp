// SPDX-License-Identifier: Apache-2.0
// Host-only unit tests for Qwen3-TTS P3b .cubin hot-reload loader, SHA-256
// verification, fail-closed rejection paths, CudaGraphGuard, and 2PC state
// machine. Zero CUDA runtime dependency; runs on both macOS and Linux.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tts_hotload.hpp"

using namespace umminfer::native;
using namespace umminfer::native_hot_reload;

#define CHECK(cond)                                                 \
  do {                                                              \
    if (!(cond)) {                                                  \
      std::cerr << "CHECK failed: " #cond " at " << __FILE__ << ":" \
                << __LINE__ << "\n";                                \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

static void test_sha256_vectors() {
  // Standard FIPS 180-4 SHA-256 test vectors.
  CHECK(tts_cubin_sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(tts_cubin_sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(tts_cubin_sha256_hex(
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  // Multi-block boundary (>= 56 bytes in tail triggers 2-block padding).
  std::string fifty_six(56, 'a');
  CHECK(tts_cubin_sha256_hex(fifty_six) ==
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
}

static void test_required_symbols_and_table() {
  const auto& syms = required_tts_hot_kernel_symbols();
  CHECK(syms.size() == 9);
  CHECK(syms[0] == "tts_gemv_rms_qkv_bf16");
  CHECK(syms[1] == "tts_gemv_rms_swiglu_bf16");
  CHECK(syms[2] == "tts_gemv_rms_bf16_f32");
  CHECK(syms[3] == "tts_gemv_bf16_m1_add_residual");
  CHECK(syms[4] == "tts_gemv_bf16_m1_f32");
  CHECK(syms[5] == "tts_conv1d_dense_small_l_kco_f32");
  CHECK(syms[6] == "tts_conv1d_dense_tiled_64x64_kco_f32");
  CHECK(syms[7] == "tts_transconv_small_l_kic_f32");
  CHECK(syms[8] == "tts_transconv_tiled_64x64_kic_f32");

  TtsHotCubinModule empty_mod;
  CHECK(!empty_mod.loaded());
  CHECK(empty_mod.symbol_count() == 0);
  const TtsHotKernelTable tbl = bind_tts_hot_kernel_table(empty_mod);
  CHECK(tbl.gemv_rms_qkv_bf16 == nullptr);
  CHECK(tbl.conv1d_dense_tiled_64x64_kco_f32 == nullptr);
  CHECK(tbl.transconv_tiled_64x64_kic_f32 == nullptr);
}

static void test_fail_closed_loader_checks() {
  TtsHotCubinModule mod;
  std::string err;

  // Empty path rejected.
  CHECK(!mod.load_from_file("", required_tts_hot_kernel_symbols(), "", err));
  CHECK(!err.empty());
  CHECK(!mod.loaded());

  // Missing file rejected.
  CHECK(!mod.load_from_file("/nonexistent/tts_hot_missing.cubin",
                            required_tts_hot_kernel_symbols(), "", err));
  CHECK(err.find("failed to open") != std::string::npos);
  CHECK(!mod.loaded());

  // Empty image bytes rejected.
  CHECK(!mod.load_from_bytes("", required_tts_hot_kernel_symbols(), "", err));
  CHECK(err.find("empty") != std::string::npos);

  // Empty required symbols rejected.
  CHECK(!mod.load_from_bytes("dummy", {}, "", err));
  CHECK(err.find("required_symbols") != std::string::npos);

  // Bad SHA-256 rejected BEFORE touching driver API (works on macOS & Linux).
  const std::string bad_sha(64, '0');
  CHECK(!mod.load_from_bytes("not-a-real-cubin",
                             required_tts_hot_kernel_symbols(), bad_sha, err));
  CHECK(err.find("sha256 mismatch") != std::string::npos);
  CHECK(!mod.loaded());

  // File-based SHA-256 rejection.
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "umm_tts_hotload_test.bin";
  {
    std::ofstream out(tmp, std::ios::binary);
    out << "fake cubin payload";
  }
  CHECK(!mod.load_from_file(tmp.string(), required_tts_hot_kernel_symbols(),
                            bad_sha, err));
  CHECK(err.find("sha256 mismatch") != std::string::npos);
  std::error_code ec;
  fs::remove(tmp, ec);

  // Null function launch fails closed.
  CHECK(!TtsHotCubinModule::launch(nullptr, 1, 1, 1, 1, 1, 1, 0, nullptr,
                                   nullptr, &err));
  CHECK(err.find("null CUfunction") != std::string::npos);
}

static void test_graph_guard_and_2pc_contract() {
  CudaGraphGuard cp_guard;
  CudaGraphGuard talker_guard;
  CHECK(!cp_guard.is_valid(1, 1));
  CHECK(!talker_guard.is_valid(1, 1));

  cp_guard.mark_captured(1, 1);
  talker_guard.mark_captured(1, 1);
  CHECK(cp_guard.is_valid(1, 1));
  CHECK(talker_guard.is_valid(1, 1));

  // Logic generation bump invalidates both Talker & CP graphs in O(1).
  CHECK(!cp_guard.is_valid(2, 1));
  CHECK(!talker_guard.is_valid(2, 1));

  TwoPhaseCommitMachine tpc;
  std::string err;
  CHECK(tpc.active_logic_generation() == 1);
  CHECK(tpc.incarnation() == 1);

  // L4 cold restart is rejected fail-closed.
  CHECK(!tpc.prepare(1, 2, 1, HotReloadRung::kColdRestart, err));
  CHECK(tpc.state() == TwoPhaseState::kIdle);

  // Prepare + abort preserves generation & incarnation.
  CHECK(tpc.prepare(1, 2, 1, HotReloadRung::kNativeKernel, err));
  CHECK(tpc.state() == TwoPhaseState::kPrepared);
  tpc.abort(1);
  CHECK(tpc.state() == TwoPhaseState::kIdle);
  CHECK(tpc.active_logic_generation() == 1);
  CHECK(tpc.incarnation() == 1);

  // Prepare + commit advances generation & incarnation.
  CHECK(tpc.prepare(2, 2, 1, HotReloadRung::kNativeKernel, err));
  CHECK(tpc.commit(2, err));
  CHECK(tpc.active_logic_generation() == 2);
  CHECK(tpc.incarnation() == 2);

  // TtsKernelReloadResult default layout check.
  TtsKernelReloadResult res;
  CHECK(!res.committed);
  CHECK(res.logic_generation == 1);
  CHECK(res.incarnation == 1);
  CHECK(res.drain_ms == 0.0);
  CHECK(res.load_ms == 0.0);
  CHECK(res.total_ms == 0.0);
  CHECK(res.sha256.empty());
  CHECK(res.error.empty());
  CHECK(res.guard_stats.active_logic_gen == 1);
}

int main() {
  test_sha256_vectors();
  test_required_symbols_and_table();
  test_fail_closed_loader_checks();
  test_graph_guard_and_2pc_contract();
  std::cout << "tts_hotload_test: all checks passed\n";
  return 0;
}
