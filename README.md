# ummInfer

**Open-Source Pure C++20/CUDA Full-Duplex Multimodal Realtime & Computer-Use Engine**

`ummInfer` is a 100% pure C++20/CUDA realtime interaction engine built for **true full-duplex visual + voice computer-use** — combining **non-blocking concurrent async tool calling (`Wave 151–153`)**, **Core + Domain Skill orchestration (`skill_profile`)**, **unbounded multi-million-token streaming visual memory** (*Later-Use Memory*, [Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)), **sub-1px foveated grounding (`0.40–0.94 px` MAE)**, and **non-interrupting live voice steering with instant barge-in**.

Every serving stage runs natively in C++20/CUDA over ZeroMQ + MessagePack + POSIX shared memory with **zero Python runtime in the serving path**, self-hosted with **`$0` quota limits** across both frontier VLMs (`DeepSeek-V4.1`) and compact single-accelerator VLMs (`Inkling-2-Mini`).

---

## Live Showcases (`A` · `B` · `C`)

> All three showcases below are **100% live-recorded from unmodified real apps** with raw per-turn forensic JSON logs, reproducible runners, and zero fabricated demos. Full disclosure and reproduction commands live in [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md).

### Showcase A · Hardcore Live `1.0×` RTS — `Command & Conquer: Tiberian Dawn` (Full-Duplex Async + RTS Skill)

[![Showcase A: Command & Conquer Live 1x RTS over Wave 153 Full-Duplex Async](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

**Dense real-time strategy UI, multi-minute span, real-time enemy AI — unmodified open-source HTML5 [`command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) played live at true `1.0×` real time (zero clock pause, zero DOM/unit-position hints, raw `640×535` pixels):**
- **180 continuous turns across `148.1s` (`2m28s`)**: **`96` unique actions** (`13` multi-unit drag-boxes, `7` tactical right-clicks, **`0` `wait` stalls**), **`384.1 ms` median e2e latency** (`367.4 ms` early), with `>1.5s` pauses reduced **90.4%** (`47.8s → 4.6s`, max `1.55s`).
- **Wave 153 Full-Duplex Async Pipeline in action**: **`180/180` async tool completions**, **`80` overlapping concurrent turns** (`in_flight_tools` ticking multi-second builds while microing tanks & scouting), **`41` async error recoveries** (placement-blocked self-correction, `$0` insufficient-funds right-click cancel/refund, sidebar-busy instant pivot to combat), **`180` post-action live frames**, and **4 non-blocking mid-battle user directives**.
- **Real RTS progression**: Deploys MCV → Construction Yard → builds & places **Refinery** (spawning GDI **Harvester** & unlocking **Weapons Factory** tech tree) + **3× Power Plants** (**peak `5` GDI buildings**) → uncovers the entire map north-to-south & east-to-west → destroys **4 enemy Nod forces** (**`1` Nod building + `3` Nod units**).
- Media & Logs: [Full `1.0×` MP4](docs/media/showcase_cnc_rts_async.mp4) · [GIF](docs/media/showcase_cnc_rts_async.gif) · [Forensic Report](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) · [Runner](benchmarks/sky_showcases/run_cnc_rts_async.py)

---

### Showcase B & Showcase C · Sub-200ms Pure-Vision Scaling & Autonomous Code → Visual Debug → Play

| Showcase B · Classic `2048` Dual-Model Speedrun | Showcase C · 100% Model-Authored Code → Visual Debug → Live Play |
| :---: | :---: |
| [![Showcase B: 2048 Pure-Vision Dual-Model Speedrun](docs/media/showcase_b_2048_poster.png)](docs/media/showcase_b_2048.mp4) | [![Showcase C: Live Code, Visual Debug & Play](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **Unmodified MIT `2048`, pure pixels, zero DOM hints.**<br>• **`DeepSeek-V4.1` (Async Wave 151.1)**: **`186.8 ms` p50** (`p90 245.5 ms`, **`91.0%` valid moves**, down from `454.2 ms` sync); long-horizon run reaches **283 unbroken moves**, **score `2,736`**, **tile `256`**.<br>• **`Inkling-2-Mini` (Single-Accelerator)**: **200 unbroken moves** (`80.0%` valid), **score `2,036`**, **tile `256`** (`2,038 ms` early → **`1,530 ms`** late, flat/improving).<br>[DS-V4.1 MP4](docs/media/showcase_b_2048.mp4) · [Inkling MP4](docs/media/showcase_b_2048_inkling2.mp4) · [GIF](docs/media/showcase_b_2048.gif) · [Async Report](benchmarks/sky_showcases/results/showcase_b_2048_async_w151_report.json) | **Zero hand-written game code (*Terracotta Bounce*).**<br>• `DeepSeek-V4.1` writes **V1 (`252L` in `22.5s`, `0` errors)** → inspects its own live Chrome screenshot & critiques contrast/visibility → patches **V2 (`+196L` real diff, `414L` in `35.2s`)** → plays its own build live via Wave 151.1 async at **`263.3 ms` p50** (down from `598.6 ms` sync), **`65` turns**, **`55` async completions**, **score `158`**, **`10` bricks cleared**.<br>[MP4](docs/media/showcase_c_code_debug_play.mp4) · [GIF](docs/media/showcase_c_code_debug_play.gif) · [Report](benchmarks/sky_showcases/results/showcase_c_code_debug_play_report.json) · [V1](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Verified Benchmarks (Latest Wave 151–153)

All results below are empirically measured on live serving stacks with real model weights and automated + visual forensic verification:

| Benchmark / Capability | Verified Live Result | Report / Details |
| :--- | :--- | :--- |
| **Full-Duplex Async Latency (`Wave 151–153`)** | Gateway loopback **`256.2 ms → 142.7 ms`** · Showcase B (`2048`) **`454.2 ms → 186.8 ms` p50** (`p90 245.5 ms`) · Showcase C (Code→Play) **`598.6 ms → 263.3 ms` p50** · Showcase A (C&C RTS `1.0×`) **`384.1 ms` p50** | [sky_showcases/README.md](benchmarks/sky_showcases/README.md) |
| **Async Concurrency, Skill Profile & Error Recovery (`Wave 153`)** | C&C RTS `180` turns (`148.1s`): **`180/180` async completions**, **`80` overlapping concurrent turns**, **`41` async error recoveries**, **`96` unique actions** (`0` `wait`), `>1.5s` stalls **`47.8s → 4.6s` (-90.4%)**, peak **`5` GDI buildings**, **`4` Nod destroyed** | [showcase_cnc_rts_async_report.json](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) |
| **Ultra-Long-Horizon Memory (`Sky-LongBench-1000`)** | **1 unbroken `30.3 min` real-Chrome session**: **`926` steps** · **`2,201` actions** · **`1.79M` cumulative logical tokens** · **`2,041` rolling visual KV compactions** (`over_base_max = 0`) · flat O(1) latency · exact cross-act recall (`10/10 PASS`) | [sky_longbench/README.md](benchmarks/sky_longbench/README.md) |
| **Sub-1px Foveated Grounding (`zoom_region`, Zero DOM/AX)** | Act 1 (Step 1–30): **`0.400 px` MAE** (`10/10 ≤ 1 px`, `6/10` exact `0.00 px`) · Act 8 (Step 896–926, >1.73M tok): **`0.941 px` MAE** (`8/10 ≤ 1 px`, `5/10` exact `0.00 px`) | [sky_longbench/README.md](benchmarks/sky_longbench/README.md) |
| **Full-Duplex Voice Front-End & Barge-In** | `FireRedASR2-LLM` **`0.0% CER`** (`82–246 ms`, `18–44×` RT) · `Fish ATD` `14.4 ms` (`160/160`) · `GTCRN` `+9.7 dB` SI-SNR · `CAM++` `6.8 ms` · `197 ms` explicit stop with exact KV rollback | [docs/full-duplex.md](docs/full-duplex.md) |
| **Compact Single-Accelerator Scaling (`Inkling-2-Mini`)** | Runs the exact same streaming visual memory & computer-use protocol on a single accelerator (`200` moves / `score 2,036` / `tile 256` on `2048`; `0` rescues across long-horizon runs) | [showcase_b_2048_inkling2_mini_report.json](benchmarks/sky_showcases/results/showcase_b_2048_inkling2_mini_report.json) |

---

## Core Capabilities & Architecture

1. **Full-Duplex Asynchronous Tool Engine (`Wave 151–153`)**: Tools acknowledge immediately with `status="running"` and tick inside `in_flight_tools` (`elapsed_ms`), allowing concurrent overlapping dispatches, async cancellation (`computer.async.cancel`), video-driven turn wakeups (`trigger_turn=true`), sticky `pending_actionable` alerts, and `64-token` fast error self-correction with guaranteed `max_new_tokens` headroom.
2. **Two-Layer Realtime Skill System (`computer_use.skill_profile`)**: Combines a Universal Realtime Core Skill (OVP observe-verify-pivot max-2-tries, non-stalling async thread switching, `P0 > P1 > P2` interrupt priority) with pluggable domain playbooks (`general`, `rts`, `reflex`, `workspace`, `board`) and 1/2/3/4-step anti-loop oscillation guards.
3. **Unbounded Streaming Visual Memory (`visual_shared`)**: Decoupled **4M logical RoPE capacity** (`rope_max_pos_`), lossless newest-2-frame tail retention, continuous `visual_live_append`, and hierarchical `[DONE]` episodic notes sustain **1,000+ steps & 1.79M+ logical tokens** at flat O(1) latency.
4. **Sub-1px Grounding & Native Mathematical Drawing**: `zoom_region(x, y, radius)` coarse-to-fine vernier tracking (`0.40–0.94 px` MAE), zero-overflow `fill_fields(bind_box=true)`, and native C++20 `draw_fourier` (Fibonacci spirals, Catmull-Rom splines, complex DFT).
5. **100% Pure C++20/CUDA Serving Stack**: Single strongly-typed wiring path (`HTTP/SSE` & `/v1/realtime` WS → `UnifiedEngine` → ZMQ/MessagePack → native CUDA stages) with zero-weight-reload live hot-swap (`P1` gateway, `P3b` `.cubin`, `P3c` `.so`).

```mermaid
flowchart LR
  CLIENT["Clients<br/>Native macOS Sky App (clients/ummmlx)<br/>Web Realtime Studio (web/live.html)<br/>Showcases A/B/C · CLI · C++ SDK"]
  GW["umm-infer serve (Hot-Reload Gateway)<br/>HTTP/SSE · /v1/realtime WS · UnifiedEngine<br/>Wave 153 Async Tool Queue · Core/Domain Skills · Guardian Safety"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ Live Hot-Reload Control Plane"]

  ATD["umm-native-stage-atd<br/>Fish ATD · GTCRN Denoise · CAM++ Voiceprint"]
  ASR["umm-native-stage-asr<br/>FireRedASR2-LLM (0.0% CER) / Qwen3-ASR"]
  VLM["Primary VLM Stage (Frontier or Compact Single-GPU)<br/>DeepSeek-V4.1-Flash-1214 / Inkling-2-Mini<br/>4M Logical RoPE · Rolling visual_shared KV · Lossless 2-Frame Tail"]
  TTS["Optional: umm-native-stage-tts<br/>Qwen3-TTS Streaming Speech + Zero-Shot Cloning"]
  H3["Optional: umm-native-stage-h3-unified<br/>MiniMax-H3 Realtime Image & Video+Audio"]

  CLIENT --> GW --> ZMQ
  ZMQ --> ATD
  ZMQ --> ASR
  ZMQ --> VLM
  ZMQ -. optional .-> TTS
  ZMQ -. optional .-> H3
```

---

## Quick Start

### 1. Build

```sh
# Control plane server, CLI, and C++ client (Zig 0.16.0)
zig build -Doptimize=ReleaseFast -Ddeps-prefix=/opt/umm-deps

# Pure C++/CUDA native inference stages (Linux + CUDA host)
cmake -S native/stage_cli -B build -DUMM_STAGE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` for `zig build`.)*

### 2. Launch the Realtime Stack

```sh
# Optional one-time FireRedASR2 weight conversion (merges LoRA -> native W8A16, zero Python at serving time)
python3 tools/convert_firered_asr2_weights.py \
  --src /data01/models/FireRedASR2-LLM \
  --dst /data01/models/FireRedASR2-LLM-native

# Voice front-end stages: ASR + ATD/Denoise/Speaker Lock (+ optional TTS)
build/umm-native-stage-asr --kind asr --name asr \
  --model /data01/models/FireRedASR2-LLM-native --gpu 1 \
  --recv-endpoint ipc:///tmp/umm/asr --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

build/umm-native-stage-atd --model /data01/models/realtime1-mini-atd --gpu 2 \
  --endpoint ipc:///tmp/umm/atd --preroll 4 \
  --denoise-model /data01/models/gtcrn_dns3/gtcrn_dns3.safetensors \
  --speaker-model /data01/models/campplus_sv/campplus_cn_common.safetensors &

# Primary VLM Stage: DeepSeek-V4.1-Flash-1214 (or Inkling-2-Mini on a single GPU)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 0,1,2,3 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Unified HTTP/SSE + Full-Duplex /v1/realtime WebSocket Gateway
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model deepseek-v41-native --session-history --web-root web \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry deepseek-v41 --vlm-entry-endpoint ipc:///tmp/umm/vlm \
  --atd-endpoint ipc:///tmp/umm/atd \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

*(For supervised deployment including optional `Qwen3-TTS` and `MiniMax-H3`, see [docs/native-service.md](docs/native-service.md).)*

### 3. Interact & Hot-Reload

- **macOS Native Sky Client**: Build & launch `clients/ummmlx` (SwiftUI native desktop client with ScreenCaptureKit streaming, Set-of-Mark AX grounding, floating danmaku overlay, and local execution).
- **Web Realtime Studio**: Open `http://127.0.0.1:43500/live.html` for full-duplex voice, live screen sharing (`visual_shared`), barge-in, and async tools.
- **Live Hot-Reload (Zero Weight Reload)**:
  ```sh
  # P1 Control plane swap (~361 ms)
  python3 -I python/umminfer_service.py --config service/hopper-flagship-service.json reload
  # P3b Live CUDA .cubin kernel hot-reload (~1 s compile, 0.8 ms swap)
  python3 -I tools/umminfer_kernel_iterate.py \
    --stage inkling2 --endpoint ipc:///tmp/umm/vlm-ctrl \
    --source native/inkling2/inkling2_hot.cu
  ```

---

## Tests

All CPU-only contract suites, native C++ host CTests, and macOS SwiftUI tests run without weights or GPUs:

```sh
# Control plane, /v1/realtime async/skill contracts (incl. W151–W153), and voice client tests
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Offline Python contract suite
python3 -I tools/run_offline_python_tests.py

# Native C++ host CTests
cmake -S native/stage_cli -B build-host-stage_cli -DUMM_STAGE_CUDA=OFF
cmake --build build-host-stage_cli -j
ctest --test-dir build-host-stage_cli --output-on-failure

# Native macOS Sky client tests
(cd clients/ummmlx && swift test)
```

---

## Repository Layout

```text
build.zig                  control plane server, CLI, C++ client, and contract tests
include/  src/             C++20 control plane, UnifiedEngine, HTTP/SSE, /v1/realtime WS, SkyAgentLoop (Wave 151–153), hot-reload ABI
native/
  deepseek_v41/            DeepSeek-V4.1-Flash-1214 pure C++/CUDA VLM (CSA2 MLA, MXFP4 MoE, Engram, WGMMA ViT, DSpark k=5, 1M KV)
  inkling2/                Inkling-2-Mini pure C++/CUDA VLM, DFlash2, single-wave m=8 chain, NVSwitch TP, P3c .so
  inkling2_vision/         23-layer pure C++/CUDA Inkling-2 Vision Encoder + visual_shared KV
  firered_asr2/            FireRedASR2-LLM 8.3B pure C++/CUDA engine (Kaldi Fbank + Conformer + W8A16 Qwen2-7B)
  atd/                     Fish Realtime-1 Mini ATD + GTCRN neural denoise + CAM++ neural speaker lock
  tts/                     Qwen3-TTS-12Hz-1.7B pure C++/CUDA streaming engine + ECAPA-TDNN voice clone
  umm_asr_native/          Qwen3-ASR-1.7B pure C++/CUDA lightweight ASR
  kv_cache/                3-tier PagedAttention KV cache + visual_shared rolling KV (last-2-frame lossless tail)
  spec_decode/             pure C++/CUDA DFlash / DFlash2 / DSpark speculative decoding kernels
  minicpmo/  h3/  h3_video/ MiniCPM-o 4.5 & MiniMax-H3 pure C++/CUDA multimodal / visual generation modules
  common/  stage_cli/      CUDA Driver API .cubin hot-loader + unified ZMQ stage binaries
web/                       Realtime Web Studio (live.html) + multimodal workbench
clients/ummmlx/            native macOS SwiftUI Sky realtime interaction & desktop control client
benchmarks/
  sky_showcases/           Showcases A (C&C RTS), B (2048 Dual-Model), C (Code->Debug->Play) runners, compositor & raw JSON reports
  sky_longbench/           1,000-step / 1.79M-token real-Chrome endurance & sub-1px vernier benchmark
tools/                     weight converters, P3b kernel iterator, feature-map & offline test runners
docs/                      architecture, showcase media, feature map, model support, and runbooks
```

---

## Documentation

- **Live Showcases (`A` · `B` · `C`)**: [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md) · [Showcase A MP4](docs/media/showcase_cnc_rts_async.mp4) · [Showcase B MP4](docs/media/showcase_b_2048.mp4) · [Showcase C MP4](docs/media/showcase_c_code_debug_play.mp4)
- **Endurance Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Hot-Reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Realtime & Protocols**: [docs/full-duplex.md](docs/full-duplex.md) · [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & Clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
