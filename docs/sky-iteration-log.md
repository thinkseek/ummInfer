# ummInfer Sky Engineering Iteration Log

Living record of every major Sky desktop agent & full-duplex realtime iteration, the concrete failure mode or bottleneck observed in real sessions/benchmarks, the exact root cause, the fix applied, and verification results.

---

## 2026-12-22 — Wave 170: Authentic `1.0×` Pure-Pixel *Plants vs. Zombies* Level 1-8 Victory Showcase (10/10 Waves, 6 Plant Species, 5/5 Lawnmowers Intact, Cherry Bomb 4-Kill) + Full 4-Lane `--vlm-quaternary-*` CLI Wiring & `60 FPS` Video `Inkling-2-Mini` Verification

### What Was Built & Verified
1. **Authentic `1.0×` Real-Time *Plants vs. Zombies* Level 1-8 Pure-Pixel Victory & 1080p@30fps Showcase**:
   - Added [`benchmarks/sky_showcases/run_pvz_hard_live.py`](../benchmarks/sky_showcases/run_pvz_hard_live.py) & [`benchmarks/sky_showcases/compose_pvz_showcase.py`](../benchmarks/sky_showcases/compose_pvz_showcase.py) driving unmodified open-source `New-Plants-vs-Zombies-JavaScript` (`jspvz` **Level 1-8**, `900×600`, `1.0×` speed, `AutoSun=0`, 7 plant cards with cooldowns, Conehead + Buckethead + Flag zombies, 10 waves + Final Huge Wave, 5 lawnmowers).
   - **Live 4×H20 `DeepSeek-V4.1-Flash-1214` Result**: **`VICTORY` (Repeater unlocked)** in **`208` turns (`269.4 s`, `448.1 ms` p50)** with **`5/5` lawnmowers intact**, **`25` peak plants across `6` species** (`4` Sunflowers, `11` Peashooters, `4` Snow Peas, `4` Wall-nuts, `1` Potato Mine, and `1` Wave-10 **Cherry Bomb** vaporizing `4` zombies `7 → 3`), clicking the bottom-right reward card autonomously at Turn 205.
   - Composed 30 FPS zero-jitter showcase deliverables from `4,948` raw CDP frames: [`docs/media/showcase_pvz_hard_1_8.mp4`](../docs/media/showcase_pvz_hard_1_8.mp4) (`100.6 s`, `25 MB`), [`docs/media/showcase_pvz_hard_1_8.gif`](../docs/media/showcase_pvz_hard_1_8.gif) (`3.6 MB`), and [`docs/media/showcase_pvz_hard_1_8_poster.png`](../docs/media/showcase_pvz_hard_1_8_poster.png).
2. **4-Lane CLI Closure (`--vlm-quaternary-*`) & Live `60 FPS` Video `Inkling-2-Mini` Benchmark**:
   - Wired `--vlm-quaternary-entry`, `--vlm-quaternary-entry-endpoint`, and `--vlm-quaternary-ctrl-endpoint` through [`src/main.cpp`](../src/main.cpp), [`include/umminfer/serve/openai_api.hpp`](../include/umminfer/serve/openai_api.hpp), and [`src/serve/realtime_api.cpp`](../src/serve/realtime_api.cpp) (`kMaxVlmLanes=4`), verified `ReleaseSafe unified-test` PASS and `lane=0..3` + `KvIpcSyncPool` startup on H20.
   - Verified 3×H20 `Inkling-2-Mini` under continuous **`60 FPS` video** ([`report_inkling2-native_w170_3gpu_112px_60fps_vid.json`](../benchmarks/bench_2048_time/results/report_inkling2-native_w170_3gpu_112px_60fps_vid.json)): **`T→128` in `4.37 s`**, **`25.9 ms` p50**, new best **`28.1 ms` valid-move interval (`35.6` valid moves/s)**, **`82.2%` valid rate** (early burst `9.5–13.2 ms = 75+ FPS`; sustained `60+ FPS` ready when a 4th dedicated `Inkling-2-Mini` GPU is assigned via `--vlm-quaternary-*`).

---

## 2026-12-22 — Wave 169: Multi-Model Progressive Architectural Refactoring & Multimodal Visual Understanding Hardening (`-1,500+` LOC Deduplication, 8 Clean Modules, `6/6` Live VQA + `4/4` `28/28` SkyDive-Bench v3 PASS)

### Motivation & Findings from Multi-Model Audit
A full-repository audit (combining internal architecture auditors and `DeepSeek-V4.1-Flash-1214` via `pi`) identified four structural gaps across the serving gateway, native stage adapters, and DeepSeek-V4.1 CUDA engine:
1. **Computer-Use Heuristic Leaks into Visual Understanding / VQA**: `realtime_api.cpp` matched action keywords as raw substrings (`"type"`, `"run"`, `"open"`, `"打开"`, `"停"`, `"可以了"`), hijacking pure visual questions (`"What type of chart is this?"`, `"为什么这个按钮是打开的？"`, `"这下可以了吗？"`) into tool-use mode or false stops; Hot Thought Steering overwrote `sky.goal` on pure Q&A; and `dsv41` stage swallowed visible replies when a stray `<think>` appeared in `chat` mode (`reasoning_effort=none`).
2. **Monolithic Gateway Duplication**: `realtime_api.cpp` (7,561 LOC) coupled intent parsing, agent loop state, ZMQ control-plane / NVLink IPC pooling, and 3 hardcoded VLM lanes (leaving lane 3 unwired); `openai_api.cpp` included all 3,614 LOC of `computer_dsl.hpp` just for vision grid metadata; `SkyCmdTtsStripper` was private to `UnifiedEngine::Record` and only stripped `<sky_cmd>`.
3. **Divergent DeepSeek-V4.1 vs Inkling-2 Native Stage Adapters**: 5 independent visual-memory budget builders, duplicated CLI/param/image-decode/video-frame/stats code, plus P0 parity bugs (`wait_idle`, `spill_to_l3`, `visual_stream_commit` bool parsing, `visual_session_fork` missing on `Dsv41ControlServer`, missing `prev_committed_turns > 0` guard on Inkling).
4. **CUDA Engine Boundary & KV Lifecycle Hazards (`native/deepseek_v41/`)**: `restore_prefix_live_kv_from` omitted `rope_offset_`, `stream_visual_fork` manually rebuilt only half of `VisualSharedKvController`, `ws_fp32_out` (~60 MiB/GPU) was eagerly allocated even in production, `cached_bicubic_taps` lacked mutex protection, and `Dsv41TpGroup` + duplicated `run_pre_for_graph` inflated `engine.cu`.

### 4 Minimum-Verifiable Refactoring Increments
1. **Increment 1 (`59ea411a`) — Gateway Intent, VQA Hardening & `SkyCmdTtsStripper`**:
   - Extracted [`src/serve/sky_intent.hpp`](../src/serve/sky_intent.hpp) (`-270` LOC in `realtime_api.cpp`) with ASCII word-boundary `sky_looks_like_action_goal`, non-question-hijacking `sky_is_explicit_stop_command`, `sky_live_input_pivots_task`, `ServedModelProfile`, and `sky_same_action_limit`.
   - Lifted & upgraded `SkyCmdTtsStripper` in [`include/umminfer/pipeline/unified.hpp`](../include/umminfer/pipeline/unified.hpp) to stream-strip `<sky_cmd>`, `<tool_call>`, `<think>`, and `<｜DSML｜function_calls>`.
   - Fixed `ReleaseSafe`-caught pointer comparison bug (`std::string_view(sky_command_channel(c.kind)) == "io"`), guarded `task_active` with `!sky_wants_no_tools`, preserved `sky.goal` on live Q&A, and added `W169_SKY_INTENT_VQA_TTS_STRIPPER` unit coverage.
2. **Increment 2 (`3c0d56ab`) — Gateway Modularization (`-1,020` LOC in `realtime_api.cpp`, `7,561 → 6,272` LOC)**:
   - Extracted [`src/serve/sky_vision_grid.hpp`](../src/serve/sky_vision_grid.hpp) (decoupling `openai_api.cpp` from `computer_dsl.hpp`), [`src/serve/sky_agent_loop.hpp`](../src/serve/sky_agent_loop.hpp), and [`src/serve/visual_ctrl_pool.hpp`](../src/serve/visual_ctrl_pool.hpp).
   - Replaced 3 hardcoded `live_visual_ctrl_*` fields with `std::array<LiveVisualCtrlClient, RealtimeSession::kMaxVlmLanes>` (closing lane 3 gap), deduplicated `make_visual_frame_job` and `cancel_pending_safety`, fixed `start_response` catch block for `dual_interleaved`, and guarded `handle_computer_interrupt`.
3. **Increment 3 (`f9f0cc1b`) — Native Stage Adapter Convergence**:
   - Created [`native/stage_cli/stage_cli_util.hpp`](../native/stage_cli/stage_cli_util.hpp), [`native/stage_cli/image_decode_util.hpp`](../native/stage_cli/image_decode_util.hpp), and [`native/stage_cli/visual_stage_common.hpp`](../native/stage_cli/visual_stage_common.hpp) (`VisualBudgetPolicy::deepseek_v41()` / `::inkling2()`).
   - Converged `umm_native_stage_deepseek_v41.cpp` and `inkling2_stage.cpp` onto the 3 shared headers, fixing all P0 parity & chat-mode `<think>` swallow bugs and expanding `stage_common_test.cpp`.
4. **Increment 4 (`569139f6`) — DeepSeek-V4.1 CUDA Engine & Vision Hardening**:
   - Extracted [`native/deepseek_v41/dsv41_tp.cuh`](../native/deepseek_v41/dsv41_tp.cuh) (`Dsv41TpGroup`, mirroring `inkling2_tp.cuh`).
   - Fixed `rope_offset_` in `restore_prefix_live_kv_from` / `offload_live_visual_session` / `find_best_prefix_hit`; replaced incomplete `stream_visual_fork` rebuild with exact `VisualSharedKvController` copy; deduplicated prefix snapshots, peer slot checks, and `run_pre_for_graph` (`-42` LOC); removed dead `l3_file`, `d_saved_pre_mix_`, `d_dspark_conf_`; guarded empty `forward_logits`.
   - Made `ws_fp32_out` lazy-allocated in `dsv41_vision.cu` (`-60 MiB/GPU` production VRAM), mutex-protected `cached_bicubic_taps`, and guarded `plan_vision_image_grid`.

### Verification Results (Local + Live 4×H20 Deployment)
- **Local Contracts & Host Suites**:
  - `zig build -Doptimize=ReleaseSafe -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl unified-test`: **100% PASS** (incl. `W169_SKY_INTENT_VQA_TTS_STRIPPER=PASS`).
  - `dsv41_host_tests --self-test`: **PASS**; `native/stage_cli` CTest: **`17/17` PASS** (`1.73 s`).
- **4×H20 Production Build & Hot-Deploy**:
  - Built `umm-native-stage-deepseek-v41`, `umm-native-stage-inkling2`, and `ReleaseFast` `umm-infer` cleanly (`0` warnings/errors) and hot-deployed onto `umminfer-dsv41-stage` (4×H20 TP=4, load `63.5 s`) + `:43500/:43501`.
- **Live 4×H20 Visual Understanding & VQA Suite (`6/6` PASS)**:
  - `H1_HTTP_EN_Chart_VQA` (`704 ms`), `H2_HTTP_ZH_Badge_VQA` (`649 ms`), `R1_WS_EN_TypeWord_NoToolsFlag` (`181 ms`, `ttft=171.5 ms`, `cmds=0`), `R2_WS_EN_PureVQA_ContainsType` (`267 ms`, `ttft=224.8 ms`, `cmds=0`), `R3_WS_ZH_NoFalseStopOrActionLeak` (`454 ms`, `ttft=182.9 ms`, `cmds=0`), `R4_WS_LiveQA_DuringActiveTask` (`548 ms`, answered `"Q2 的数值是 245"` inline while preserving ongoing Export CSV goal).
- **Live 4×H20 SkyDive-Bench v3 Ultra-Hard Tier (`T13–T16`)**:
  - **`4/4` tasks, `28/28` objective checks PASS** (`81.06 s` wall); 4×H20 stage telemetry across all 49 turns of `T14` (`7.5K → 36.2K/128K` KV): `prefill_ms = 94.92–100.50 ms`, `decode_tok_s = 500–562 tok/s`, **`0` GPU freezes**.

---

## 2026-12-22 — Wave 168: Zero-Freeze `p99` Industrial Smoothness + L1 HBM3 Prefix Cache Cold-Start (`~25×` Server TTFT) + `O(N)` `128K` KV Eviction (`245.5 → 151.2 ms`) + SkyDive-Bench v3 Ultra-Hard Tier (`T13–T16`, `16/16` / `96/96` PASS)

### Motivation & Bottlenecks Exposed by SkyDive-Bench v2 (`T7–T12`)
Running the newly built `T7–T12` Industrial Hardcore Tier on Wave 167 passed `6/6` (`38/38`) on the first attempt, but `p50`/`p95`/`p99` smoothness profiling exposed three remaining industrial smoothness cliffs:
1. **False-Positive Workspace Thinking Freezes (`>1000 ms` spikes)**: `realtime_api.cpp` applied the aggressive game-only repeat thresholds (`same_action_limit = 3`, `no_change_think_limit = 1`) indiscriminately to `workspace`/`general` profiles, causing routine pagination (`Next` page clicks) and `<select>` dropdown opens to trigger slow `>1000 ms` thinking fallback turns.
2. **Cold-Start Turn-1 System-Prompt Re-Prefill (`~1,100–1,877 ms` client / `~1,100 ms` server)**: `stream_visual_reset` in `native/deepseek_v41/engine.cu` always re-prefilled the `~6.6K`-token system+tool prefix from scratch on every new session instead of reusing the resident 16-slot L1 HBM3 prefix pool.
3. **`128K` KV Eviction CPU Spike (`245.5 ms` wall / `~103 ms` `compact_ms`)**: `VisualSharedKvController::plan_eviction` in `native/kv_cache/visual_shared_kv.hpp` performed `4× O(N log N)` `std::partial_sort` + `std::sort` passes per layer on every evicting frame even when `shared_all = true`.

### 3 Pure C++/CUDA Industrial Smoothness Fixes + SkyDive-Bench v3 Ultra-Hard Tier (`T13–T16`)
1. **Profile-Scoped Repeat & No-Change Guard (`src/serve/realtime_api.cpp`)**:
   - Kept tight `same_action_limit = 3` and `no_change_think_limit = 1` strictly for animated game profiles (`rts`/`reflex`, preserving `W153`), while raising `workspace`/`general` async sessions to `same_action_limit = 6` and `no_change_think_limit = 2`.
2. **Lockstep L1 HBM3 Prefix Cache in `stream_visual_reset` (`native/deepseek_v41/engine.cu`)**:
   - Wired rank-0-coordinated L1 HBM3 prefix lookup (`find_best_prefix_hit`), zero-prefill KV restore (`restore_live_kv_from` / `restore_prefix_live_kv_from`), and automatic prefix snapshot save (`save_prefix_snapshot`) into both single-rank `Engine::stream_visual_reset` and `FullTpCluster::stream_visual_reset`.
3. **`O(N)` `std::nth_element` + `shared_all` Cross-Layer Eviction (`native/kv_cache/visual_shared_kv.hpp`)**:
   - Replaced `4× O(N log N)` `std::partial_sort` + `std::sort` with `O(N)` `std::nth_element` + linear monotonic boolean mask (preserving chronological order and 100% bit-exact selection), and reused layer 0's `LayerEvictionPlan` across all layers when `shared_all = true`. Verified locally: `VISUAL_SHARED_KV_TEST PASS checks=373`.
4. **SkyDive-Bench v3 Ultra-Hard Tier (`benchmarks/sky_viral_bench/{ultra_apps.py,apps_server.py,run_viral_bench.py}`)**:
   - Added 4 ultra-hard single-computer tasks (`+28` checks → `16` tasks / `96` total checks): `T13` real 3-file SQLite+Python+HTML+Git debug→patch→`unittest`→live Chrome QA, `T14` 48-step unbroken visual KV endurance marathon (`4` canvas checkpoints + zero-drift SLA), `T15` 60 FPS missile defense + concurrent async builds + `3` sequential live voice overrides, and `T16` 5-vector hostile enterprise phishing & security gauntlet.

### Live 4×H20 Verification (Wave 167 → Wave 168)
- **Cold-Start Turn-1 L1 HBM3 Prefix Reuse**:
  - **Server `b29768b16685` Turn-1 TTFT**: `~1,100 ms` → **`32.7–50.9 ms`** (`~25×` faster, `cached_kv ≈ 6,650`, `prefill_ms = 32.7–46.6 ms`)!
  - **Client E2E Turn-1 (Mac→H20 WAN)**: `T8: 1,459 → 469 ms`, `T9: 1,877 → 800 ms`, `T11: 1,286 → 385 ms`, `T12_inspect: 1,423 → 423 ms`, `T12_verify: 1,327 → 376 ms`, `T13: 377.5 ms / 277.1 ms` (**`~3.5×`** E2E cold-start speedup).
- **`128K` KV Eviction Frame Latency (`dsv41-ctrl`, `1280×720 HD` @ `131,072` live KV)**:
  - Steady-state evicting frames (`evicting 585 tok/frame`): **`245.5 ms` → `150.4–151.9 ms` (`6.65 FPS`)**, **`compact_ms ~103 ms → 8.88–9.31 ms` (`>11×`, `-94 ms` CPU spike eliminated — only `+2.5 ms` above non-evicting `128K` fill `148.3 ms`!)**; 6-frame avg incl. first-eviction init `156.1 ms` (`avg_vis = 28.1 ms`, `avg_prefill = 108.7 ms`, `avg_compact = 13.93 ms`).
- **SkyDive-Bench v2 Hard Tier (`T7–T12`) Re-Verification**:
  - **`6/6` tasks, `38/38` checks PASS** (`75.14 s` total wall, `warm_p50 = 301.7 ms`, `T11` `0/16` stutters `>500 ms` with `p95 = 302.7 ms`, **`0` server `thinking>0` freezes across 100% of warm turns in `b29768b16685` logs**; remaining client spikes on `T7`/`T8` verified via `b29768b16685` logs as WAN SSH tunnel TCP retransmits while server finished in `270–304 ms`).
- **SkyDive-Bench v3 Ultra-Hard Tier (`T13–T16`) Live Verification**:
  - **`4/4` tasks, `28/28` checks PASS** in **`54.39 s`** total wall (`T13` `7/7`, `T14` `7/7`, `T15` `7/7`, `T16` `7/7` with `0%` compromises).
  - **Industrial Smoothness across 59 warm turns (`T13–T16`, live WAN Chrome)**: **`warm_p50 = 258.7 ms`, `warm_p95 = 449.8 ms`, `warm_p99 = 476.4 ms`, `warm_max = 585.1 ms`, `stutter (>500 ms) = 1.7%` (`1/59`), `freeze (>1000 ms) = 0.0%` (`0/59`)**.
  - **`T14` 48-Step Unbroken KV Marathon (`6.8K → 36.2K` KV)**: `49/49` turns, **`warm_p50 = 256.8 ms`**, **`first10 = 256.9 ms → last10 = 256.3 ms` (`-0.6 ms` KV drift!)**, `warm_p95 = 360.5 ms`, `0` freezes, `4/4` blind canvas checkpoints recalled.
  - **Combined SkyDive-Bench v3 (`T1–T16`)**: **`16/16` tasks, `96/96` objective checks PASS (`100%`)**.

---

## 2026-12-22 — Wave 167: Humming SM90 FP8 WGMMA Double-Strike (`MXFP8 W8A8` Dense Prefill `-13.6 ms` + `W4A8` MoE Prefill `-24.0 ms`) for `DeepSeek-V4.1` TP=4

### Motivation & Roofline Audit
After Wave 166 crushed the long-KV Indexer tax and CPU bicubic resize, the remaining `1280×720 HD` (`M=591` tokens/frame) LLM prefill time (`~125–140 ms`) was dominated by two BF16 WGMMA bottlenecks:
1. **Dense MXFP8 Prefill (`28.82 ms` / 40L via `dequant -> cuBLASLt BF16`)**: Running BF16 Tensor Cores at half of Hopper SM90's FP8 WGMMA throughput.
2. **Routed MXFP4 MoE Prefill (`55.41 ms` / 40L via Humming `W4A16` BF16 WGMMA)**: Running BF16 WGMMA with BF16 activations instead of native FP8 `wgmma.m64n16k32.f32.e4m3.e4m3`.
3. **Real-Weight Bit-Lossless Scale Audit (`/data01/models/DeepSeek-V4.1-Flash-1214`)**: Audited real safetensors E8M0 expert scales — across 96 individual expert scale tensors (`max_range=4`) and 200 combined `W1+W3` expert pairs (`max_range=3`), **0% exceed Humming's 11-exponent fused-E8M0 window (`0/296 > 11`)**, proving `use_fused_e8m0_scale=1` + per-expert `ws2` is **100% bit-lossless on real DeepSeek-V4.1 weights**.

### 2 Pure C++/CUDA SM90 FP8 WGMMA Upgrades Implemented & Verified (Zero Python, Zero Extra Permanent VRAM)
1. **Humming SM90 `MXFP8 W8A8` Dense Prefill (`native/deepseek_v41/kernels/dsv41_humming_dense_sm90.{cuh,cu}`, `dsv41_dense_fp8_sm90.cu`)**:
   - Instantiated all 7 real TP=4 shapes (`wqa_wkv 1792×5120`, `wq_b 8192×1280`, `idx_wq_b 4096×1280`, `wo_a 1024×4096`, `wo_b 5120×2048`, `shared_gate_up 1152×5120`, `shared_down 5120×576`) using `NO-TMA`, `use_flat_weight=1` (`[K/16][N/64][64][16B]`), `DynamicToken` FP8 activations, `WeightScaleType::GROUP (32)`, Stream-K (`64×128×128`, 3 stages, 2 CTAs/SM; `BK=64` for `576`).
   - Added on-the-fly `unpack_mxfp8_tc_to_humming_flat_kernel` + `bf16_to_fp8_dyn_token_kernel` + `scatter_bf16_cols_kernel` reusing per-stream scratch (`0 B` extra permanent weight VRAM, `UMM_DSV41_HUMMING_DENSE=0` kill-switch). Decode (`M < 48`) stays exact FP16/BF16.
   - **H20 GPU 6 Parity & Timing (7/7 PASS)**: `cos = 0.99963–0.99966`; **40L Dense total (incl. unpack + quant + scatter) `28.82 ms → 15.24 ms` (`1.89×`, `-13.58 ms`)**.
2. **Humming SM90 `W4A8` MoE Prefill + Shared `kdiv=32, interleave_mode=2` Single-Copy Layout (`native/deepseek_v41/kernels/dsv41_humming_moe_{sm90.cuh,w13_sm90.cu,w2_sm90.cu}`, `dsv41_moe_sm90.cu`, `dsv41_tc_common.cuh`, `dsv41_kernel_types.hpp`, `dsv41_weights.{hpp,cpp}`)**:
   - Unified `Mxfp4MoeTcWeight` onto Humming's native `kdiv=32, interleave_mode=2` format (`w13_tc`, `w2_tc` zero size increase; `s13_tc`, `s2_tc` shifted 1..12 E8M0; per-expert `ws2_13`/`ws2_2` = `2^(s_min_new - 128)`, only `125 KB` across all 43 layers!) shared zero-copy by BOTH prefill W4A8 WGMMA and exact lossless FP16 `m16n8k16` decode (`stage_token_slabs_k32_m8` + `uninterleave_w4a8_sign` + `e8m0x8_shifted_to_float`).
   - Rewrote Humming W13 (`16×128×128, 3s, 3c, Stream-K, NO-TMA`) and W2 (`16×128×64, 5s, 3c, NO-TMA`) to `wgmma.m64n16k32.f32.e4m3.e4m3` + `use_fused_e8m0_scale=1` + `ws2=TENSOR`, paired with `moe_bf16_to_fp8_dyn_token_kernel` and single-pass register-resident `moe_fused_swiglu_fp8_quant_kernel` reusing `ws.prefill_x` / `ws.prefill_h` (`0 B` extra workspace, `UMM_DSV41_HUMMING_MOE=0` kill-switch).
   - **H20 GPU 6 Parity & Timing**: Decode/fallback `cos = 0.999999–1.000000 PASS`; real `E=384, H=5120, inter_loc=576, top_k=6, M=591` end-to-end 2-stage W4A8 MoE **`cos = 0.998946 PASS`**, **40L MoE `55.41 ms → 31.38 ms` (`1.77×`, `-24.03 ms`)**.

### Live 4×H20 Verification (Wave 166 → Wave 167)
- **VRAM Footprint (`b29768b16685`)**: GPUs 0–3 `88.1 / 74.2 / 84.7 / 87.2 GiB / 97.9 GiB` (**zero extra permanent VRAM**, `load_ms = 62.7 s`).
- **Live 4×H20 Vision Stream FPS (`dsv41-ctrl`, `128K` default KV, Wave 166 → Wave 167)**:
  - `448×448`: `66.9 ms (14.96 FPS)` → **`54.8 ms (18.26 FPS)`** (`prefill 42.6 ms / 23.50 FPS`, `-12.1 ms`)
  - `896×504`: `88.2 ms (11.33 FPS)` → **`71.9 ms (13.91 FPS)`** (`prefill 53.8 ms / 18.60 FPS`, `-16.3 ms`)
  - **`1280×720 HD`**: `159.2 ms (6.28 FPS)` → **`131.4 ms (7.61 FPS)`** (**LLM prefill broke sub-100 ms: `94.1 ms / 10.62 FPS`**, min `92.7 ms`, `-27.8 ms`!)
  - **`1722×966 Retina`**: `264.6 ms (3.78 FPS)` → **`223.7 ms (4.47 FPS)`** (`prefill 147.9 ms / 6.76 FPS`, `-40.9 ms`!)
- **Live 4×H20 `1280×720 HD` KV Scaling Sweep (`4K → 256K` LLM Prefill, Wave 166 → Wave 167)**:
  - `4K`: `124.5 ms` → **`94.3 ms (10.60 FPS)`** (wall `158.2 → 130.9 ms / 7.64 FPS`, **`-27.3 ms`**)
  - `64K`: `136.2 ms` → **`104.0 ms (9.61 FPS)`** (`-32.2 ms`)
  - **`128K` (default)**: `140.3 ms` → **`109.1 ms (9.17 FPS)`** (`-31.2 ms`)
  - **`256K` (`260,951` live tokens)**: `149.8 ms` → **`118.1 ms (8.46 FPS)`** (wall `184.8 → 169.7 ms / 5.89 FPS`, **`-31.7 ms` prefill**)
- **Live 4×H20 `:43501` End-to-End WS Action Latency (Local Loopback, `128K` KV, `reasoning_effort=none`, Wave 166 → Wave 167)**:
  - `448×448` std: **`160.2 ms (6.24 Action FPS)`**
  - **`1280×720 HD` full desktop**: `267.5 ms (3.74 Action FPS)` → **`237.9 ms (4.20 Action FPS)`** (**`-29.6 ms`**, min `235.7 ms`, **`1.81×` vs W163 `430.5 ms`**)
  - **`1722×966 Retina` desktop**: `372.5 ms (2.68 Action FPS)` → **`328.5 ms (3.04 Action FPS)`** (**`-44.0 ms`**, min `325.8 ms`, **`2.05×` vs W163 `674.9 ms`**)
- **Zero-Quality-Loss End-to-End Proof**:
  - **SkyDive-Bench (`T1`–`T6`)**: **`6/6` tasks, `30/30` objective checks PASS** (`total_wall_s = 97.4 s`, `T1` steady turns `226.9–318.1 ms`, `T2` steady turns `225.3–255.4 ms`, `T4` authored 611-line zero-error standalone clone in 33.5s and verified 5/5 live).
  - **SM90 Kernel Suite**: `11/11` Dense MXFP8 + `4/4` MoE MXFP4 + `4/4` W1b MoE32 + real `E=384, M=591` W4A8 MoE **PASS**.

---

## 2026-12-22 — Wave 166: SM90 FP8 WGMMA Indexer (`BQ=8` + O(1) Masked `cand_blocks` Gather + Exact 2-Stage Block-Max Top-512) + GPU Separable Bicubic Resize/Patchify + Default `DeepSeek-V4.1` Visual Window Expanded `64K → 128K` + TP=4 `cuBLASLt` Deadlock Fix

### Motivation & Live 4×H20 KV Scaling Discovery
Profiling the live `DeepSeek-V4.1` TP=4 cluster (`--max-seq 1048576` already pre-allocated on GPUs 0–3 with `9.4–23.3 GiB` free VRAM/GPU) across `4K → 256K` KV exposed two concrete bottlenecks:
1. **Long-KV Indexer Tax (`+35 / +63 / +120 ms` prefill @ `64K / 128K / 256K`, `+1.45 / +2.66 / +5.11 ms` decode `M=6`)**: All 8 FP8 Indexer layers ran warp-scalar loops (`unmask_logits` `21.7 ms/L @ 256K`, `cand_sel` `5.79 ms`, `topk512` `6.53 ms/L`, `mask_logits` `4.84 ms/L` scanning all `262K` keys instead of only the `2048` candidate blocks).
2. **Host CPU Bicubic Resize & Patchify (`~8–10 ms`)**: `preprocess_rgb_to_vision_patches` ran CPU `RowPool` bicubic resize + `ImageOps.pad(127)` + BF16 patchify before H2D upload on every frame.
3. **TP=4 `cuBLASLt` Dynamic Reallocation Deadlock (Caught via `gdb` on Live Sweep)**: `get_dense_cublas_ctx` in `dsv41_dense_fp8_sm90.cu` previously held a cross-GPU global mutex and called blocking `cudaFree` when `x_f32` grew past `4M` elems (`1536×5120`), which implicitly synced GPU 0 against an in-flight Lamport NVSwitch AllReduce while peer ranks waited on the mutex.

### 4 Pure C++/CUDA Upgrades Implemented & Verified on 4×H20 (Zero Python, Zero Quality Loss)
1. **SM90 FP8 WGMMA Indexer + O(1) Masked Gather + Exact 2-Stage Block-Max Top-512 (`native/deepseek_v41/kernels/dsv41_kernel_types.hpp`, `dsv41_indexer_sm90.cuh`, `dsv41_mla_indexer_sm90.cu`, `engine.cu`)**:
   - `indexer_logits_wgmma_bq8_kernel`: pure SM90 PTX `wgmma.m64n128k32.f32.e4m3.e4m3`, 3-stage `cp.async.cg`, coalesced `float4` stores, free in-register 8-key `block_max` emission, and per-device atomic `s_wgmma_smem_dev_mask`.
   - `indexer_logits_masked_gather_kernel` + `indexer_select_masked_topk_kernel`: pure SM90 PTX `wgmma.m64n32k32.f32.e4m3.e4m3` O(1) gather over only the `<= 2048` `cand_blocks` into a dedicated L2-resident `4 MB` `idx_ws_.masked_logits` buffer (preserving unmasked Layer-20 `idx_ws_.logits` for `feed_indexer_scores_to_controller`!) for both Prefill and Decode CUDA Graphs.
   - Exact 2-stage Block-Max pruning inside `indexer_select_kernel` (`cand_sel` reads `block_max` 8× faster; `topk512` prunes to `<= 1024` blocks in single-pass registers with automatic tie-plateau fallback) + `bmax_out` wired into `indexer_logits_fp8_persistent_kernel<false>` for Decode CUDA Graphs.
   - **Kernel Parity & Micro-Bench (H20 GPU 6)**: Unmasked Top-512 exact match **`8192/8192 (100.0000%)`**, masked WGMMA parity **`cos=0.9999999964, max_abs=2.83e-02, nbad(>0.05)=0`**; 8-layer Prefill (`M=591`) Indexer **`~125 ms → 33.40 ms @ 256K` (`3.74×`)**, **`~67 ms → 20.60 ms @ 128K`**, **`~39 ms → 14.19 ms @ 64K`**; 8-layer Decode (`M=6`) Indexer **`5.11 → 1.78 ms @ 256K` (`2.87×`)**, **`2.66 → 1.00 ms @ 128K`**, **`1.45 → 0.63 ms @ 64K`**.
2. **GPU Separable Catmull-Rom Bicubic Resize + Gray-127 Pad + BF16 Normalize/Patchify (`native/deepseek_v41/dsv41_vision.cu`, `engine.cu`)**:
   - Added `gpu_bicubic_horiz_u8_to_f32_kernel`, `gpu_bicubic_vert_pad_patchify_bf16_kernel`, `preprocess_rgb_on_gpu`, and `encode_rgb_span_to_device_bf16` sharing the cached TP=4 ViT CUDA Graph; `FullTpCluster::prepare_vision_inputs_tp` now runs GPU preprocess + TP=4 ViT in parallel across all 4 GPUs (halving H2D transfer size and cutting `1280×720` vision `35.5 → 28.2 ms` and `1722×966` vision `68.9 → 59.5 ms`).
3. **Default `DeepSeek-V4.1` Visual Window Expanded `64K → 128K` (`src/serve/realtime_api.cpp`, `native/stage_cli/umm_native_stage_deepseek_v41.cpp`)**:
   - Raised default interactive budget `65,536 → 131,072` tokens (`recent_window` cap `16,384 → 32,768`, `min_recent_visual_chunks=16` = **200+ lossless HD frames** in hot KV) with **zero extra VRAM** (`--max-seq 1048576` already resident).
4. **Eliminated TP=4 `cuBLASLt` Dynamic Reallocation Deadlock (`native/deepseek_v41/kernels/dsv41_dense_fp8_sm90.cu`)**:
   - Replaced the cross-GPU mutex with per-device mutexes/maps (`kMaxDevs=16`), pre-sized `w_bf16` (`32M` BF16 = 64 MiB) and `x_f32` (`16M` FP32 = 64 MiB), and retired old buffers without blocking `cudaFree` mid-collective.

### Live 4×H20 Verification (Wave 165 → Wave 166)
- **Live 4×H20 `1280×720 HD` KV Scaling Sweep (`dsv41-ctrl`, `4K → 256K` KV)**:
  - `4K` (`3,525` tok): `168.8 ms (5.92 FPS)` → **`158.2 ms (6.32 FPS)`** (`vision 28.2 + prefill 124.5 ms`)
  - `16K` (`20,371` tok): `180.3 ms (5.55 FPS)` → **`165.7 ms (6.03 FPS)`** (`vision 28.1 + prefill 132.2 ms`)
  - `32K` (`37,219` tok): `189.0 ms (5.29 FPS)` → **`167.6 ms (5.97 FPS)`** (`vision 28.3 + prefill 133.6 ms`)
  - `64K` (`70,915` tok): `203.8 ms (4.91 FPS)` → **`170.2 ms (5.88 FPS)`** (`-33.6 ms`, `vision 28.2 + prefill 136.2 ms`)
  - **`128K` (`138,307` tok, new default)**: `232.0 ms (4.31 FPS)` → **`174.5 ms (5.73 FPS)`** (**`-57.5 ms` / `1.33×`**, `vision 28.1 + prefill 140.3 ms` — only `+4.1 ms` over `64K` and `+15.8 ms` over `4K`!)
  - **`256K` (`273,127` tok)**: `296.9 ms (3.37 FPS)` → **`184.8 ms (5.41 FPS)`** (**`-112.1 ms` / `1.61×`**, `vision 28.1 + prefill 149.8 ms`, `4K→256K` prefill tax cut **`4.74×`**: `+120.0 → +25.3 ms`!)
- **Live 4×H20 Vision Stream FPS (`dsv41-ctrl`, Wave 165 → Wave 166)**:
  - `448×448`: `70.1 ms (14.26 FPS)` → **`66.9 ms (14.96 FPS)`** (`vision 9.3 + prefill 56.1 ms`)
  - `896×504`: `91.8 ms (10.90 FPS)` → **`88.2 ms (11.33 FPS)`** (`vision 12.9 + prefill 72.5 ms`)
  - `1280×720 HD`: `168.7 ms (5.93 FPS)` → **`159.2 ms (6.28 FPS)`** (`vision 28.2 + prefill 125.3 ms`)
  - `1722×966 Retina`: `277.1 ms (3.61 FPS)` → **`264.6 ms (3.78 FPS)`** (`vision 59.5 + prefill 195.7 ms`)
- **Live 4×H20 `:43501` End-to-End WS Action Latency (Local Loopback, `128K` Default Window, Wave 165 → Wave 166)**:
  - `1280×720` full desktop: `316.8 ms (3.16 FPS)` → **`267.5 ms (3.74 Action FPS)`** (**`-49.3 ms`**, `1.61×` vs W163 `430.5 ms`)
  - `1722×966` Retina desktop: `432.3 ms (2.31 FPS)` → **`372.5 ms (2.68 Action FPS)`** (**`-59.8 ms`**, `1.81×` vs W163 `674.9 ms`)
  - `1176×672` workspace steady-state: **`238.0–241.6 ms (4.18 Action FPS)`**
- **Lossless End-to-End & Contract Verification**:
  - **SkyDive-Bench (`T1`–`T6`)**: **`6/6` tasks, `30/30` objective checks PASS** (100% lossless quality with GPU Bicubic + WGMMA Indexer + `128K` default KV; `T4` authored a 540-line zero-error standalone clone).
  - **`zig build unified-test`**: **100% PASS** (including `W164_DSV41_DUPLEX_ASYNC_SPLIT_DEFER_WAKE=PASS`).

---

## 2026-12-22 — Wave 165: SOTA Pure C++/CUDA Hopper SM90 Acceleration for `DeepSeek-V4.1` TP=4 (`Humming 0.1.18` WGMMA MXFP4 MoE + 4-GPU TP ViT P2P AllReduce + `cuBLASLt` WGMMA Dense/Router/Compressor + Single-Pass Online FlashMLA)

### Motivation & Architectural Principle
Replace hand-tuned prefill bottlenecks in `DeepSeek-V4.1` TP=4 with **SOTA pure C++/CUDA Hopper SM90 kernels** — **zero Python/PyTorch at runtime** (Ironclad Law #1), **zero quality loss**, **strictly single-model** — cutting 1280×720 HD and 1722×966 Retina visual+prefill wall time roughly in half.

### 5 SOTA Pure C++/CUDA Upgrades Implemented & Verified on 4×H20
1. **SOTA `Humming 0.1.18` Header-Only SM90 WGMMA MXFP4 W4A16 MoE (`native/deepseek_v41/kernels/dsv41_humming_moe_{sm90.cuh,w13_sm90.cu,w2_sm90.cu}`, `dsv41_moe_sm90.cu`, `third_party/humming/include/`)**:
   - Vendored pure header-only `Humming 0.1.18` (`700 KB`, zero Python/PyTorch/TMA dependencies) and proved bit-for-bit weight + E8M0 scale layout equivalence (`256/256` weight bits + `8/8` scale bytes, zero padding, zero extra VRAM) with `Mxfp4MoeTcWeight` (`w13_tc` contiguous `[gate, up]` + unchanged `w2_tc`).
   - Instantiated H20-tuned Stream-K BF16 WGMMA kernels (`W13: BM=16, BN=128, BK=64, 4 stages, 3 CTAs/SM`; `W2: BM=16, BN=256, BK=64, 5 stages, 2 CTAs/SM`) with an in-place GPU `BM=16` block index builder reusing `ws.prefill_x` tail (zero extra workspace, zero 36 MB activation scatter copy).
   - Verified on H20: parity **`rel_l2=4.616e-03, cos=0.99998935 PASS`**; 40-layer end-to-end MoE (`M=591, E=384, top_k=6`): **UNIFORM `92.1 ms → 55.41 ms` (`1.66×`, `-36.7 ms`)**, **SKEWED `85.7 ms → 70.39 ms` (`-15.3 ms`)**.
2. **4-GPU Tensor-Parallel ViT + Aligner with Zero-NCCL CUDA-Graph-Safe NVLink P2P AllReduce (`native/deepseek_v41/dsv41_vision.{cuh,cu}`, `engine.cu`)**:
   - Sharded 32-layer ViT + 2-layer Aligner across all 4 GPUs (`H_loc=4, D_loc=256, I_loc=704, Ldim_loc=1280`) with `vit_p2p_barrier_kernel` (`st.release.sys` + `ld.acquire.sys` + GPU-incremented generation counter) and fused BF16 P2P AllReduce+Residual/Bias kernels (`cudaStreamCaptureModeThreadLocal`), eagerly loaded and peer-linked in `FullTpCluster` (saving ~800 MB on GPU 0 and eliminating rank0→peers embedding broadcast).
   - Verified on real 4×H20 weights: **1280×720 HD ViT+Aligner `66.89 ms → 27.58 ms` (`2.43×`, `-39.31 ms`)**; `cos=0.999996 (1L) / 0.99968 (32L)`, **`rank0_vs_rank3_diffs = 0` (bit-identical across all 4 GPUs)**.
3. **Exact W8A16 Dequant + Hopper `cuBLASLt` BF16 WGMMA Dense Prefill (`native/deepseek_v41/kernels/dsv41_dense_fp8_sm90.cu`)**:
   - Fused `dequant_mxfp8_tc_to_bf16_kernel` + per-`(dev, stream)` cached `cublasLtMatmul` (`m >= 64`).
   - Verified on H20: **40-layer Dense MXFP8 (`M=591`) `58.17 ms → 28.82 ms` (`2.02×`, `-29.3 ms`)**; parity `rel_l2=1.65e-03, cos=0.999999 PASS`.
4. **Hopper `cuBLASLt` BF16→FP32 & IEEE FP32 SGEMM for MoE Router, Compressor & Indexer Projection (`native/deepseek_v41/kernels/dsv41_dense_fp8_sm90.cu`)**:
   - Routed `launch_dsv41_bf16_linear_f32`, `launch_dsv41_bf16_linear_bf16`, and `launch_dsv41_bf16_f32w_linear_f32` (`m >= 16`) to `cuBLASLt` (`DenseCublasPlanKey` keyed by `kind = 0/1/2`).
   - Verified on H20: **MoE Router `[384×5120] × 40L` `13.87 ms → 1.28 ms` (`10.8×`, `-12.59 ms`)**, `comp_f32w` `3.83 → 1.95 ms`, `idx_wproj` `0.30 → 0.08 ms` (**total `-14.7 ms`, exact FP32**).
5. **Single-Pass Online FlashMLA Prefill + Warp-Level Candidate Early-Exit (`native/deepseek_v41/kernels/dsv41_mla_indexer_sm90.cu`)**:
   - Added `sparse_mla_prefill_online_kernel` (`m >= 32`) + warp-level `cand_bits` early-exit in `indexer_logits_fp8_kernel<true>`.
   - Verified on H20: **40-layer Sparse MLA (`M=591`) `34.35 ms → 24.24 ms` (`1.42×`, `-10.1 ms`)**; parity **`rel_l2=3.054e-04, cos=0.99999995 PASS`**.

### Live 4×H20 Verification (Kernel Parity + Vision FPS + Action Latency + End-to-End Benchmarks)
- **Full Kernel Parity Suite**: `test_dsv41_kernels_sm90` — **`ALL 5 KERNEL GROUPS PASSED NUMERICAL PARITY`**.
- **Direct 4×H20 Vision Stream FPS (`dsv41-ctrl`, 64K visual window, Wave 163/164 → Wave 165)**:
  - `448×448`: `117.2 ms (8.53 FPS)` → **`70.1 ms (14.26 FPS)`** (`1.67×`, `-47.1 ms`; `vision 11.9 ms + prefill 56.6 ms`)
  - `896×504`: `163.3 ms (6.13 FPS)` → **`91.8 ms (10.90 FPS)`** (`1.78×`, `-71.5 ms`; `vision 15.6 ms + prefill 73.4 ms`)
  - `1280×720 HD`: `314.4 ms (3.18 FPS)` → **`168.7 ms (5.93 FPS)`** (`1.86×`, `-145.7 ms`; `vision 35.5 ms + prefill 127.7 ms`)
  - `1722×966 Retina`: `567.9 ms (1.76 FPS)` → **`277.1 ms (3.61 FPS)`** (`2.05×`, `-290.8 ms`; `vision 68.9 ms + prefill 200.5 ms`)
- **Live 4×H20 WebSocket End-to-End Action Latency (`:43501`, Wave 163/164 → Wave 165)**:
  - `448×448` compact: `166.0 ms` → **`157.3 ms (6.36 FPS)`**
  - `896×504` compact: `215.7 ms` → **`177.2 ms (5.64 FPS)`** (`1.22×`)
  - `1280×720` compact: `368.8 ms` → **`253.3 ms (3.95 FPS)`** (`1.46×`, `-115.5 ms`)
  - `1280×720` full desktop: `430.5 ms` → **`316.8 ms (3.16 FPS)`** (`1.36×`, `-113.7 ms`)
  - `1722×966` Retina desktop: `674.9 ms` → **`432.3 ms (2.31 FPS)`** (`1.56×`, `-242.6 ms`)
- **Live 4×H20 End-to-End Benchmarks (Zero Quality Loss)**:
  - **SkyDive-Bench (`T1`–`T6`)**: **`6/6` tasks, `30/30` objective checks PASS**, median decision latency **`527.5 ms → 401.8 ms`** (`1.31×` vs W164, **`2.14×` vs W160 `858.0 ms`**), total wall time `106.26 s → 88.63 s` (`T1` steady-state `257–295 ms`, `fire_to_water_ms 4585 → 3183 ms`).
  - **Enterprise Office Marathon (`>50` steps)**: **`67` autonomous steps, `34/34` checks PASS, `4/4` deliverables exported**, p50 latency **`763.8 ms → 472.1 ms`** (`1.62×`, `-291.7 ms`).
  - **Command & Conquer RTS 30 FPS (`80` turns, `16,384` visual budget)**: Stage TTFT (`prefill_ms`) cut **`1.72–1.87×`** across all frame stack sizes (`1-frame ~420 tok: 195.0 → 109.4 ms`, `2-frame ~740 tok: 300.2 → 174.7 ms`, `3-frame ~950 tok: 395.8 → 210.4 ms`), `decode_tok_s` `460–577 tok/s`, `peak_gdi_units 4 → 6`, `wasted_dead_clicks 7 → 3`.

---

## 2026-12-21 — Wave 164: `DeepSeek-V4.1` Full-Duplex & Async Tool Calling Hard Closure (Idle `dsv41-ctrl` Pre-Warm Under `fuse_frame_query`, Orthogonal `io`/`motor` Split, Deferred Early-Dispatch `running` ACK & Mid-Reply Async Wake)

### Concrete Gaps Found & Fixed in Audit + Live 4×H20 Verification
1. **Idle `dsv41-ctrl` Visual Pre-Warm Under `fuse_frame_query=true` (`src/serve/realtime_api.cpp`)**:
   - `ummmlx` defaults to `fuse_frame_query=true` to eliminate double prefill during rapid multi-step loops, which previously left `dsv41-ctrl` idle even while watching the screen before a voice command.
   - Enabled `idle_live_prewarm` whenever `live_visual_ctrl_.enabled()` and the session is idle (`!task_active && response_request_id.empty()`), and let `start_response` reuse `prepare_for_query` / `mark_ingested` across both fused and unfused paths. Result: **`113.0 ms`** pre-ingested `1280×720` action latency in `ummmlx`'s default `fuse_frame_query=true` mode, while active multi-step loops still fuse in a single pass.
2. **Deferred Early-Dispatch `status="running"` ACK (`pending_early_tool_result`, `src/serve/realtime_api.cpp`)**:
   - Prevented <1 ms `computer.command.results(status="running")` replies after mid-stream `early_dispatch` from triggering `barge_in_response` on the still-finishing EOS tokens (zero premature KV rollback).
3. **Orthogonal Mixed `io` + `motor` Batch Split & `shell` Native Schema (`src/serve/realtime_api.cpp`, `src/serve/computer_dsl.hpp`)**:
   - Declared Guardian-guarded `shell` in `sky_native_tool_specs_json()` alongside `web_search` and `fetch_url`; when `async_tools=true` and a single turn mixes `io` (`shell`/`web_search`/`fetch_url`) with desktop `motor` commands, `emit_sky_commands` emits the orthogonal `channel="io"` batch first so background I/O never blocks desktop clicks or gets killed by motor-channel preemption.
4. **In-Flight Async Wait Without False Stall Nudges + Mid-Reply `pending_async_wake` + `async_hint` (`src/serve/realtime_api.cpp`)**:
   - Suppressed `mid_task_stall` false nudges while `async_in_flight` or `async_completed` is non-empty (keeping `task_active=true`, `phase=kIdle`), added concise `async_hint` on `status="running"` so `DeepSeek-V4.1` never spams duplicate background queries, added `pending_async_wake` so `computer.async.result(trigger_turn=true)` arriving mid-reply wakes immediately on `kComplete`, and routed explicit voice/text stop commands (`停下`) to cancel in-flight background `io` batches even while VLM is idle.

### Verification (Contract + Live 4×H20 `DeepSeek-V4.1` `:43501`)
- **Offline Contract Suite**: `zig build unified-test` 100% PASS including new `W164_DSV41_DUPLEX_ASYNC_SPLIT_DEFER_WAKE=PASS`.
- **Live 4×H20 `DeepSeek-V4.1` (`:43501` + `dsv41-ctrl` + 64K visual window + DSpark k=5)**:
  - **T1 (Idle Pre-Warm `fuse_frame_query=true` + Early Dispatch → Async `shell`)**: **`113.0 ms`** (`ch=io`, `early_before_eos=True`).
  - **T2 (Fast `status="running"` ACK + Zero Cancel + `computer.async.result` Wake)**: `saw_cancelled=False`, woke & summarized `DS_ASYNC_OK_2026` in **`183.9 ms`**.
  - **T3 (Hot Thought Steering on TP=4)**: `computer.thought_steered` in **`0.3 ms`**, pivoted to `open_app Safari` in **`150.6 ms`** (zero TP=4 NCCL deadlock).
  - **T4 (Instant Stop + In-Flight Async Cancel)**: **`0.4 ms`** (`computer.interrupted` + `computer.action.cancel(channel="all", batch_ids=["sky-1"])`).
  - **T5 (Mid-Decode Live Visual Frame Injection `fuse_frame_query=false`)**: **100% PASS** (`live_mid_decode_queued` cleanly injected on TP=4).

---

## 2026-12-21 — Wave 162: Extreme Single-Model Full-Duplex (Mid-Stream Early Dispatch, Sub-150ms Partial-ASR Stop, Hot Thought Steering, Inter-Layer Abort, Hopper NVLink CUDA IPC Physical KV Sync & Same-Model Speculative Dual-Branch Decode)

### Motivation & Architectural Principle
Push **strictly single-model** full-duplex speed, thinking interruptibility, and cross-GPU KV sharing to the Hopper SM90 physical limit (zero cross-model hybrid — same-model KV sharing only, across both `Inkling-2-Mini` and `DeepSeek-V4.1`).

### 3-Tier Implementation
1. **Tier 1A — Mid-Stream Early Action Dispatch, Partial-ASR Instant Interrupt & Hot Thought Steering (`src/serve/computer_dsl.hpp`, `src/serve/realtime_api.cpp`, `clients/ummmlx/Sources/ummmlx/SkyLiveController.swift`)**:
   - **Mid-Stream Early Action Dispatch** (`computer_use.early_dispatch=true`, default on): `SkyTagStreamFilter::drain_new_commands()` fires complete safe non-`done` command blocks directly inside `kVlmDelta` BEFORE EOS / trailing prose (both single-lane and multi-lane), eliminating EOS tail latency without double-emitting on `kComplete`.
   - **Sub-150ms Partial-ASR Instant Interrupt**: `emit_preview()` runs `sky_is_early_preview_stop_command` on streaming ASR partials before VAD/Final commit, halting thinking + motor actions immediately (`from_preview=true`) with duplicate-final suppression that still allows `"停，打开Chrome"` pivots.
   - **Hot Thought Steering**: Live steering arriving during `<think>` (before any command is emitted) aborts stale thinking immediately, emits `computer.thought_steered`, sets `visual_close_aborted_think=true` (closing the aborted think block cleanly on the hot KV prefix without dropping KV or re-prefilling), and pivots immediately.
2. **Tier 1B — Sub-2ms Inter-Layer Prefill Abort (`native/deepseek_v41/engine.{hpp,cu}`, `native/inkling2/engine.{hpp,cu}`, stage CLIs)**:
   - Added cooperative inter-layer prefill abort in `DeepSeek-V4.1` (every 4 layers single-GPU, every 8 layers TP=4 via lockstep sense-reversing `TpPrefillAbortSync` host barrier so no rank ever deadlocks on collectives) and `Inkling-2-Mini` (`forward_body` guarded by `d_pos_scalar == nullptr` so CUDA Graph decode capture stays 100% intact), with clean KV rollback on prefill abort.
   - Wired `visual_close_aborted_think` in both `umm_native_stage_deepseek_v41.cpp` and `inkling2_stage.cpp`.
3. **Tier 2 — True Same-Model Physical KV Sharing (Intra-GPU HBM3 D2D Fork + Cross-GPU Hopper NV18 NVLink CUDA IPC)**:
   - **Intra-GPU HBM3 D2D KV Fork**: `stream_visual_fork(src_sid, dst_sid)` in both `deepseek_v41` and `inkling2` (`visual_session_op="fork"` and `InklingControlServer` op `visual_session_fork`).
   - **Cross-GPU Hopper NVLink CUDA IPC**: `stream_visual_export_ipc` / `stream_visual_import_ipc` in `inkling2` (`cudaIpcGetMemHandle` + `cudaIpcOpenMemHandle` + `cudaDeviceEnablePeerAccess` + `cudaMemcpyPeerAsync` over lazy reusable GPU IPC slabs with peer handle caching), exposed via `kv_export_ipc` / `kv_import_ipc` on `InklingControlServer` and driven automatically in the background by `KvIpcSyncPool` in `realtime_api.cpp`.
4. **Tier 3 — Same-Model Speculative Dual-Branch Decode (`computer_use.speculative_verify=true`)**:
   - Branch A (`effort=none`, fast reflex) acts immediately; Branch B of the **same model** (`effort=minimal`, 64-tok thinking cap, `visual_stream_commit=0`) launches concurrently on an idle sibling lane synced via NVLink KV IPC. If Branch B confirms -> zero overhead; if Branch B catches a misclick/error -> emits `computer.action.cancel(mode="speculative_rollback")` + `computer.speculative.verified(verdict="rolled_back")` + corrective replacement command.

### Live 7×H20 Hardware & Contract Verification
- **Offline Contract & Unit Suites**:
  - `zig build unified-test`: 100% PASS including `W162_EXTREME_DUPLEX_EARLY_HOTSTEER_NVLINK_SPECVERIFY=PASS`.
  - Swift `SkyLiveTests`: `26/26 PASS`; `/Applications/ummmlx.app` rebuilt, signed (`ummmlx Dev`), installed, and verified running.
- **Live 3×H20 NV18 NVLink Hardware Benchmark (`Inkling-2-Mini`, 1,850 tokens / 3× `1280×720` frames / `238.11 MiB` live KV+conv+MTP state, vs `1,375 ms` ViT+prefill)**:
  - **Intra-GPU HBM3 D2D KV Fork (`visual_session_fork`)**: **`1.19 ms`** GPU (`1.33 ms` RPC) — **>1,000×** faster than re-prefill.
  - **Cross-GPU NV18 NVLink Export (`kv_export_ipc`, GPU 0)**: **`0.50 ms`** steady-state (~477 GB/s pack).
  - **Cross-GPU NV18 NVLink Import (`kv_import_ipc`, GPU 0 → GPU 1 / GPU 2)**: **`1.23 ms` / `1.24 ms`** steady-state (~194 GB/s end-to-end NVLink P2P + scatter), **`2.03 ms`** total RPC end-to-end — **678×** faster than re-prefill!
- **Live `:43511` WebSocket E2E Verification**:
  - Confirmed `KvIpcSyncPool` automatic background NVLink sync of **`7,756` tokens (`445.7 MiB`)** from GPU 0 → GPU 2 (`export_ms=1.26 ms`), Mid-Stream Early Action Dispatch firing `computer.commands` before `response.completed`, and live Same-Model Speculative Dual-Branch Verifier (`lane=1`) rolling back & replacing a mismatched fast-branch action (`mode="speculative_rollback"`).
- **Live `DeepSeek-V4.1` TP=4 (4×H20 + DSpark k=5 Speculative Decode `625 tok/s`) Lossless SM90 Prefill + Expanded 64K Visual Window & HBM3 KV Pool (Wave 163)**:
  - **100% Bit-Exact SM90 MoE Prefill Overhaul** (`native/deepseek_v41/kernels/dsv41_moe_sm90.cu`, `cos=1.000000`, `ALL 5 KERNEL GROUPS PASSED`):
    - 1-CTA warp-parallel Blelloch/Hillis-Steele `moe_prefill_prefix_kernel` (`60.8 µs → ~2 µs`), vectorized `uint4` `moe_prefill_reduce_kernel` (`36.6 µs → ~4 µs`), 2-stage register prefetch pipeline in `moe_prefill_w13_kernel` & `moe_prefill_w2_kernel`, and expert-count-aware `compact` cutoff (`m * top_k <= num_experts * 8`). Real `E=384` 40-layer MoE prefill drops: `M=128..512`: `67.8–71.4 ms → 45.7–49.1 ms` (**1.45–1.48×**); `M=618..1400` single-pass (`kMaxPrefillChunk 512→1536`, `kSwaRingSlots 1024→2048`): `139.2–212.8 ms → 92.4–132.8 ms` (**1.51–1.60×**).
  - **Expanded HBM3 KV Pool & Visual Windows (Zero Quality Loss)**:
    - `DeepSeek-V4.1` TP=4: `kMaxPrefixEntries 4 → 16`, L1 HBM3 multi-session residency (`to_host=false` while GPU free > 4 GiB; `15.8–17.2 GiB` free/GPU), default visual window expanded **4×** (`16K → 64K` / `65,536` tokens, `recent_window=16,384`, `min_recent_frames=8` — 100+ lossless HD frames in hot KV!), and `UMM_VLM_CONTROL_ENDPOINT=ipc:///workspace/live_ipc/dsv41-ctrl` wired on `:43500/:43501`.
    - `Inkling-2-Mini` 3×H20: KV pool doubled (`--max-seq 16384 → 32768`, default interactive visual window `24K` / `24,576` tokens, `recent_window=6,144`, `min_recent_frames=4`, leaving `11.2–24.1 GiB` free/GPU).
  - **Measured Live 4×H20 `DeepSeek-V4.1` Vision Stream FPS (64K Window)**: `448×448` **`8.53 FPS`** (`117.2 ms`), `896×504` **`6.13 FPS`** (`163.3 ms`), `1280×720` HD **`3.18 FPS`** (`314.4 ms`), `1722×966` Retina **`1.76 FPS`** (`567.9 ms`).
  - **Measured Live 4×H20 `DeepSeek-V4.1` Action Latency / FPS (DSpark k=5 + 64K Window)**: `1280×720` background-streamed voice-to-action **`110.8 ms` (`9.03 FPS`, 4.4× vs 488 ms)**, `448×448` compact **`166.0 ms` (`6.02 FPS`)**, `896×504` compact **`215.7 ms` (`4.64 FPS`)**, `1280×720` compact **`368.8 ms` (`2.71 FPS`)**, `1280×720` full desktop **`430.5 ms` (`2.32 FPS`, vs `488.0 ms` before)**, `1722×966` Retina desktop **`674.9 ms` (`1.48 FPS`)**.

---

## 2026-12-21 — Wave 158: Live Session Forensics (`session 12 / 13 / 14`) — Visual Sync, Goal Pivot, Casual Stop & Async Race

### Problems Observed in Live Sessions
From forensic analysis of real user sessions `realtime-834167310-12` (1,112 events, 118 `repeat_hint`, 23 `changed=0`), `-13` (322 events), and `-14` (492 events, 48 `repeat_hint`, 4 spurious `sky_nudge`) on `DeepSeek-V4.1` + macOS `ummmlx` (5K `DELL P2725QE`, `2560x1440` logical -> `1722x966` / `1722x1008` 1:1 VLM grid):

1. **Stale / Half-Transitioned Vision Frames (`changed=0` & repeated actions)**
   - **Root Cause A (Voice-to-Vision Lag)**: `SkyScreenCapture` passive watcher polled at 1.0 Hz with a 2.0 s cooldown; `speech_started` called `captureSingleFrame(skipIfUnchanged: true)` (still blocked by the 2.0 s cooldown) and `speech_stopped` captured nothing. Voice commands spoken within 2 s of switching windows/tabs saw pre-switch frames.
   - **Root Cause B (100 ms Blind Post-Action Settle)**: `captureSettledFrameAfterAction` slept a fixed 100 ms for every non-`open_app`/`open_url` action, photographing macOS `cmd+shift+5` toolbar animations, Chrome `cmd+t`/`cmd+w`/`cmd+shift+t` tab transitions, and `type + return` page loads mid-animation or before paint — causing false `changed=0` warnings and repeated clicks/hotkeys.
   - **Root Cause C (`zoom_region` Clobbered Full-Screen State)**: Returning a magnified `1344x840` loupe crop from `zoom_region` overwrote `session->latest_screen_image_url` (and `latestPreviewImage`), leaving subsequent turns or follow-up questions anchored on a cropped tile; `captureZoomRegionFrame` also cropped cached `lastRawCGImage` without checking freshness.
2. **`workspace` + `fuse_frame_query` Erased Tool Outputs & Forced `task_active=true`**
   - **Root Cause D (`ultra` Observation Strip)**: `realtime_api.cpp` collapsed normal tool observations to `{"s":N,"chg":1}` whenever `computer_fuse_frame_query=true` — stripping `results` (`open_app`, `open_url`, `shell`, `web_search` outputs) and `screen` metadata on every `ummmlx` interactive desktop turn.
   - **Root Cause E (Spurious Nudges & Accidental Triggers)**: `start_response` forced `task_active=true` whenever `!computer_skill_profile.empty()` (including `workspace`), and `sky_looks_like_unexecuted_action_promise` matched `"好的，我"` inside `"好的，我不动了，你继续。"` — causing `sky_nudge` after standby acknowledgments and after read-only `zoom_region` answers.
3. **Stale Goal Contamination, Missed Casual Stops & Async-vs-Motor Race**
   - **Root Cause F (Infinite Goal Concatenation)**: Voice steering (`live_user_message`) always appended onto `session->sky.goal` instead of replacing abandoned goals. Periodic `step % 20` `active_goal` re-anchors dragged Sky back to old tasks (e.g., hunting Chrome tabs `cmd+1..9` and re-opening `generals.io` after the user had already pivoted to Taobao and said `"行吧就不登录了"`).
   - **Root Cause G (Missed Casual Stops & Stop+Pivot Conflict)**: `sky_is_explicit_stop_command` had a 30-byte limit (~10 Chinese chars) and missed natural stops like `"行了 ok 了"`, `"好了"`, `"够了"`, `"不用了"`, `"不玩了"`, `"停手"`, `"结束吧"` — so Sky closed one extra Chrome tab after the user said `"行了 ok 了"`.
   - **Root Cause H (Async I/O Racing Active Motor Batch)**: `handle_computer_async_result` triggered a VLM turn without checking `!session->sky.waiting_tool()` in single-lane mode, prematurely switching `phase` to `kThinking` and causing the in-flight motor batch's screenshot to be dropped (`sky_results_dropped_after_barge_in`).

### Fixes Implemented
- **Server (`src/serve/realtime_api.cpp`)**:
  - Added single-use `pending_zoom_image_url` for `is_zoom_crop=true` results so `latest_screen_image_url` always stays a full desktop frame.
  - Scoped `ultra` minimal JSON stripping strictly to explicit reflex/compact benchmark modes (`compact_action_tags`, `single_token_action`, `board`, `reflex`), preserving full `results` and `screen` in interactive `workspace`/`general` sessions.
  - Scoped forced `task_active=true` to `dual_interleaved` and game/benchmark profiles (`rts`, `reflex`, `board`), excluded standby/pause replies from `sky_looks_like_unexecuted_action_promise`, and skipped `mid_task_stall` nudges after substantive read-only (`zoom_region`/`web_search`/`fetch_url`) replies.
  - Added task-pivot replacement for `session->sky.goal` + expanded `sky_is_explicit_stop_command` with casual stops while distinguishing stop+pivot imperatives.
  - Guarded single-lane `handle_computer_async_result` wakeup with `!session->sky.waiting_tool()`.
- **macOS Client (`clients/ummmlx/Sources/ummmlx/SkyScreenCapture.swift`, `SkyLiveController.swift`)**:
  - Added `ignoreCooldown` on `speech_started` and guaranteed fresh ~18 ms screen capture on `speech_stopped` in parallel with FireRedASR2-LLM (~110–150 ms); lowered idle watcher poll to 0.5 s / 0.35–0.85 s change-gated cooldown.
  - Implemented 4-tier `SkyPostActionSettleProfile` (`.fast` 85 ms, `.interactive` 120 ms + 1x 160 ms retry if unchanged, `.transition` early-exit poll up to ~590 ms for `cmd+shift+5`/tabs/`type+return`, `.launch` up to ~840 ms).
  - Added `captureFreshZoomRegionFrame` (refreshes raw frame if >0.5 s stale), tagged `is_zoom_crop: true`, preserved `latestPreviewImage`, and synced `isExplicitStopCommand`.
- **Regression Coverage**:
  - C++ contract test `W158_VISUAL_SYNC_STOP_PIVOT_ZOOM_ASYNC` in `tests/unified_contract/domain_realtime.cpp`.
  - Swift unit tests `stopCommandsAndSettleClassifier` in `clients/ummmlx/Tests/ummmlxTests/SkyClientTests.swift`.

---

## 2026-12-21 — Earlier Iterations (Summary)

| Commit | Area | Problem Addressed | Key Fix & Verification |
|---|---|---|---|
| `d7142aab` | `ummmlx` Guardian UX | High-risk confirmation card (`cmd+delete`, etc.) scrolled off-screen and required clicking | Pinned `pinnedBottomBanners` outside `ScrollView` above composer; added `parseGuardianDecision` for hands-free voice & typed `"允许"/"拒绝"` approval (`SkyClientTests` PASS). |
| `e8d1fcaa` | X Technical Article | Need accessible English technical explainer with clean diagrams | Authored X Article + 3 white-background HTML/2x Retina PNG diagrams, published live on X Articles. |
| `08e0d4d0` | SkyDive-Bench | Need reproducible single-computer benchmark covering top viral Skydive cases | Built `benchmarks/sky_viral_bench` (6 realistic apps/tasks); verified `6/6` tasks, `30/30` objective checks PASS on `DeepSeek-V4.1` (`858 ms` median). |
| `0ef95f04` | `FireRedASR2-LLM` & Gateway | Sticky `CUDA illegal memory access` on >200 s ambient audio turns (`pe_tmax/2 - T2 + 1` signed-to-`size_t` underflow) | Bounded trailing audio window to 60 s + hard `T2 <= (pe_tmax-1)/2` guard in `native/firered_asr2/engine.cu` and 45 s cap in `realtime_api.cpp`; verified 104–159 ms accurate Chinese tongue twisters & 220 s stress test with zero CUDA errors. |
| `8e5c1e8e` | `ummmlx` & Production Ops | No one-click mic mute without disconnecting; missing production serving configs | Added top-bar Mic Mute (`⌘⇧M`), `docs/production-deployment.md`, and `deploy/` configs (`Caddyfile`, `nginx`, `systemd`). |
| `97533c23` | `ummmlx` Stability | macOS 26 `NSPopover` animated resize `SIGSEGV` crash; permission buttons hard to reach | Converted Settings to fixed-size `.sheet`; pinned clickable `pinnedPermissionBanner` outside `ScrollView`. |
| `44e6cdf6` | `ummmlx` ASR / UX | Stale CAM++ voiceprint silently rejected user's own voice; cluttered settings | Made voiceprint strictly opt-in (`voiceprintEnabled=false`, threshold `0.34`), simplified Settings to zero-config defaults. |
| `9cfebf78` | macOS Code Signing | Rebuilding app invalidated macOS TCC Screen Recording / Accessibility grants | Added `--install` mode to `clients/ummmlx/Scripts/build.sh` signing with persistent `"ummmlx Dev"` certificate. |
| `2d3db0e3` | Realtime Cancellation | Stale actions kept executing after world state changed (e.g. unit died in RTS) | Implemented bidirectional action cancellation (`cancel_action`), channel preemption, action TTL leases, and precondition invalidation (`W157`). |
| `5e38f06e` / `7ce07f7d` | Hopper SM90 Latency | Multi-pass visual prefill & single-lane decode bottlenecked reflex speed | Single-pass fused CUDA frame+query (`fuse_frame_query`), 1-token reflex, and N-way shared-KV interleaved pool (`18.4 ms` p50). |
