// SPDX-License-Identifier: Apache-2.0
// Host-only contract test for umm-native-stage-deepseek-v41 CLI flags,
// 1214 reasoning effort mapping, video selection, and DSML/grounding parsing.
#define UMM_DSV41_FLAG_PARSE_ONLY 1
#include "umm_native_stage_deepseek_v41.cpp"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using namespace umminfer::stage::dsv41_cli;
  using namespace umminfer::deepseek_v41;

  // 1. Valid TP=4 CLI parse.
  {
    Dsv41StageConfig cfg;
    std::string err;
    const std::vector<std::string> args = {
        "--kind", "deepseek-v41",
        "--model", "/data01/models/DeepSeek-V4.1-Flash-1214",
        "--name", "vlm",
        "--tp-gpus", "3,4,5,6",
        "--max-seq", "32768",
        "--max-new-tokens", "1024",
        "--dspark", "1",
        "--reasoning-effort", "medium",
        "--max-thinking-tokens", "384",
        "--kernel-reload-endpoint", "ipc:///tmp/dsv41_ctrl.sock",
        "--recv-endpoint", "ipc:///tmp/vlm.recv",
        "--coordinator-endpoint", "ipc:///tmp/coord.sock",
        "--abort-endpoint", "ipc:///tmp/abort.sock",
        "--next", "tts=ipc:///tmp/tts.recv",
    };
    const ParseResult pr = parse_cli_flags(args, cfg, err);
    assert(pr == ParseResult::kOk && err.empty());
    assert(cfg.gpu == 3);
    assert(cfg.tp_gpus.size() == 4 && cfg.tp_gpus[3] == 6);
    assert(cfg.max_seq == 32768 && cfg.max_new_tokens == 1024);
    assert(cfg.enable_dspark == true);
    assert(cfg.reasoning_effort == "medium");
    assert(cfg.max_thinking_tokens == 384);
    assert(cfg.next_stages.size() == 1 && cfg.next_stages[0].first == "tts");
  }

  // 2. Reject wrong --kind, bad --tp-gpus count, unknown flag.
  {
    Dsv41StageConfig cfg;
    std::string err;
    assert(parse_cli_flags({"--kind", "asr", "--model", "/m", "--recv-endpoint",
                            "ipc:///a", "--coordinator-endpoint", "ipc:///b",
                            "--abort-endpoint", "ipc:///c"},
                           cfg, err) == ParseResult::kError);
    assert(parse_cli_flags({"--kind", "deepseek-v41", "--model", "/m",
                            "--tp-gpus", "0,1,2", "--recv-endpoint", "ipc:///a",
                            "--coordinator-endpoint", "ipc:///b",
                            "--abort-endpoint", "ipc:///c"},
                           cfg, err) == ParseResult::kError);
    assert(parse_cli_flags({"--unknown-flag", "1"}, cfg, err) ==
           ParseResult::kError);
    assert(parse_cli_flags({"--help"}, cfg, err) == ParseResult::kHelp);
  }

  // 3. 1214 ReasoningControl mapping (none / low / medium=75 / high=75 / max=100 + float compat).
  {
    const auto r_none = resolve_reasoning_control("none");
    assert(!r_none.thinking_enabled && r_none.thinking_mode == "chat" &&
           r_none.max_thinking_tokens == 0);
    const auto r_low = resolve_reasoning_control("low");
    assert(r_low.thinking_enabled && r_low.effort_budget == 50 &&
           r_low.max_thinking_tokens == 256);
    const auto r_med = resolve_reasoning_control("medium");
    assert(r_med.thinking_enabled && r_med.effort_budget == 75 &&
           r_med.max_thinking_tokens == 512);
    const auto r_max = resolve_reasoning_control("max", 200);
    assert(r_max.thinking_enabled && r_max.effort_budget == 100 &&
           r_max.max_thinking_tokens == 200);
    const auto r_zero = resolve_reasoning_control("0.0");
    assert(!r_zero.thinking_enabled && r_zero.thinking_mode == "chat");
    const auto r_num = resolve_reasoning_control("65");
    assert(r_num.thinking_enabled && r_num.effort_budget == 65);
  }

  // 4. Layer topology helpers match config.json verbatim.
  {
    assert(layer_compress_ratio(0) == 0 && layer_compress_ratio(1) == 0);
    assert(layer_compress_ratio(2) == 2 && layer_compress_ratio(19) == 2);
    assert(layer_compress_ratio(20) == 1 && layer_compress_ratio(39) == 1);
    assert(layer_kv_source_slot(1) == -1 && layer_kv_source_slot(2) == 0 &&
           layer_kv_source_slot(7) == 0 && layer_kv_source_slot(8) == 1 &&
           layer_kv_source_slot(14) == 2 && layer_kv_source_slot(20) == 3 &&
           layer_kv_source_slot(39) == 3);
    assert(layer_engram_slot(1) == 0 && layer_engram_slot(14) == 1 &&
           layer_engram_slot(2) == -1);
  }

  std::cout << "deepseek_v41_stage_test PASS\n";
  return 0;
}
