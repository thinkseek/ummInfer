# ummInfer

**An open-source, self-hosted realtime AI engine that sees your screen, hears your voice, and operates real apps and games at human reaction speed.**

Most screen-controlling AI agents require expensive cloud subscriptions, cap your weekly usage, upload your screen to third-party servers, and pause for several seconds between clicks. `ummInfer` runs **100% locally in pure C++ and CUDA** — zero Python in the serving loop, zero usage caps, and sub-second reactions — supporting both frontier vision-language models (`DeepSeek-V4.1`) and compact single-GPU models (`Inkling-2-Mini`) with streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## What It Can Do (100% Live Recordings)

Every demo below is recorded live from an unmodified real application. The model sees **only screen pixels** — no hidden game memory, no DOM cheats, and no pausing the clock while thinking. Full reproduction scripts and raw per-turn logs live in [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md).

### 1. Playing a Real-Time Strategy Game Live (`Command & Conquer`)

[![Command & Conquer played live at 1x real time](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

A real-time strategy game tests everything at once: dense menus, fog of war, multi-second background construction timers, and an enemy AI attacking continuously at `1×` real time.

- **2.5 minutes of unbroken live play (`180` turns, `148 s` at `1×` speed)**: median **`384 ms`** per decision, `96` distinct mouse actions (`13` multi-unit drag-selections, `7` tactical right-clicks, zero idle waits).
- **Multitasking while builds run in the background**: `80` concurrent overlapping turns — queuing buildings in the sidebar while immediately switching back to micro tanks and scout the map — plus `41` live error recoveries (re-picking blocked build tiles and canceling stalled builds for a refund when out of credits).
- **Real match progress**: deploys the base, builds **5 structures** (including a Refinery + Harvester that unlocks the full Weapons Factory tech tree), uncovers the entire map, and destroys **4 enemy targets** (including an enemy building).
- Watch: [Full 1× Video (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [Preview (GIF)](docs/media/showcase_cnc_rts_async.gif) · [Raw Log (JSON)](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json)

---

### 2. Pure-Vision Speedrun (`2048`) & 3. Writing, Visually Debugging, and Playing Its Own Game

| 2. Pure-Vision Puzzle Speedrun (`2048`) | 3. Write, Visually Debug & Play Its Own Game |
| :---: | :---: |
| [![2048 played live from raw pixels](docs/media/showcase_b_2048_poster.png)](docs/media/showcase_b_2048.mp4) | [![Model writes, visually debugs, and plays its own game](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **Unmodified `2048`, reading only screen pixels.**<br>• **`DeepSeek-V4.1`**: **`187 ms`** median per move (`91.0%` valid moves), sustaining **283 unbroken moves** to score **`2,736`** (tile **`256`**).<br>• **`Inkling-2-Mini` (single GPU)**: **200 unbroken moves** to score **`2,036`** (tile **`256`**), getting faster over time (`2.04 s` early → `1.53 s` late) as rolling visual memory keeps context flat.<br>[DeepSeek-V4.1 Video](docs/media/showcase_b_2048.mp4) · [Inkling-2-Mini Video](docs/media/showcase_b_2048_inkling2.mp4) · [Preview GIF](docs/media/showcase_b_2048.gif) · [Log](benchmarks/sky_showcases/results/showcase_b_2048_async_w151_report.json) | **Zero hand-written game code.**<br>• `DeepSeek-V4.1` writes a playable HTML5 brick-breaker game from scratch (`252` lines in `22.5 s`, zero syntax errors).<br>• It opens the game in Chrome, inspects a real screenshot, spots that the ball and paddle are too faint, and writes a `+196`-line visual upgrade.<br>• Then it plays its own upgraded game live at **`263 ms`** median latency (`65` turns, score **`158`**, **`10`** bricks cleared).<br>[Video (MP4)](docs/media/showcase_c_code_debug_play.mp4) · [Preview GIF](docs/media/showcase_c_code_debug_play.gif) · [V1 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Key Numbers

All metrics below are measured end-to-end on real apps and real model weights:

| What It Measures | Measured Result | Details |
| :--- | :--- | :--- |
| **Action Reaction Speed** | **`89.7 ms`** dual-engine interleaved (`30 FPS` video) · **`174 ms`** single-pass fused `DeepSeek-V4.1` · **`263 ms`** brick-breaker · **`384 ms`** `Command & Conquer` RTS | [2048 Benchmark](benchmarks/bench_2048_time/README.md) · [Showcases](benchmarks/sky_showcases/README.md) |
| **Multitasking & Self-Correction** | `180/180` non-blocking actions completed, `80` overlapping concurrent turns, `41` live error recoveries, zero idle waits | [RTS Log](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) |
| **Long-Session Memory & Endurance** | **`926` continuous steps** (`30.3 min`, `1.79M` cumulative tokens, `2,041` rolling memory compressions) in one Chrome session with flat speed and exact recall | [Long-Horizon Benchmark](benchmarks/sky_longbench/README.md) |
| **Click Precision (Pixels Only)** | **`0.40 px`** average error at start → **`0.94 px`** after `1.73M` tokens using built-in magnifying-glass zoom | [Long-Horizon Benchmark](benchmarks/sky_longbench/README.md) |
| **Live Voice & Instant Interrupt** | **`0.0%`** speech recognition error (`82–246 ms`), noise suppression + owner voiceprint lock, **`197 ms`** stop response | [Voice & Full-Duplex](docs/full-duplex.md) |
| **Single-GPU Small Model Support** | Runs the exact same screen-watching & control stack on a single GPU with `Inkling-2-Mini` | [2048 Single-GPU Log](benchmarks/sky_showcases/results/showcase_b_2048_inkling2_mini_report.json) |

### Head-to-Head: `2048` Intelligent Decision Time Benchmark

To compare models and pipelines fairly with one standard metric, we measure **real wall-clock decision time (in seconds)** on the exact same deterministic `2048` board (`seed=2048`, pure pixels only, zero browser animation delay, `>98.5%` pure model decision time):

| Model & Mode | Best Tile / Score | `Time → 64` | `Time → 128` | `Time → 256` | `Time → 512` | Decision Speed (p50) | Valid Moves | Raw Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Inkling-2-Mini`** · Dual-Engine Interleaved (`30 FPS` video) | `64` (`100`m cap) | **`5.8 s`** | — | — | — | **`89.7 ms`** (`15×` faster) | **`92.7%`** | [Dual 200px](benchmarks/bench_2048_time/results/report_inkling2-native_w154_3_dual_200.json) · [Dual 160px](benchmarks/bench_2048_time/results/report_inkling2-native_w154_4_dual_phaselock_160.json) |
| **`Inkling-2-Mini`** · Single-Pass Fused (`448 px`, `4K` rolling memory) | **`512`** / **`5,688`** (`499`m) | **`14.1 s`** | **`27.7 s`** | **`72.2 s`** | **`146.2 s`** | **`278 ms`** (flat over `499`m) | `81.2%` | [512 Report](benchmarks/bench_2048_time/results/report_inkling2-native_solve2048_low.json) |
| **`DeepSeek-V4.1`** · Single-Pass Fused (`252 px`, `30 FPS` video) | `64` (`60`m cap) | **`12.9 s`** | — | — | — | **`174 ms`** | `88.3%` | [Fused Report](benchmarks/bench_2048_time/results/report_deepseek-v41-native_w154_2_fused_252.json) |
| **`DeepSeek-V4.1`** · Reasoned (`448 px`, `4K` rolling memory) | `128` / `1,852` (`193`m) | `25.0 s` | `49.9 s` | — | — | `802 ms` | **`96.9%`** | [Reasoned Report](benchmarks/bench_2048_time/results/report_deepseek-v41-native_solve2048_low.json) |

*With single-pass frame+query fusion and dual-engine interleaving, `Inkling-2-Mini` drops from `1,348 ms` down to **`89.7 ms`** (`15×` speedup under live `30 FPS` video) and sustains `499` unbroken pure-pixel moves to **Tile `512`** with flat `278 ms` latency. Neither model reaches `2048` from raw pixels alone yet — keeping `Time-to-2048` an honest, un-cheated north-star benchmark. Full rules and runner: [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md).*

---

## Why It Feels Fast

1. **Single-pass vision + dual-engine interleaving (`< 100 ms`)**: Each new screen frame and action prompt fuse into a single GPU forward pass, and two engines can alternate out-of-phase with shared context updates under live `30 FPS` video to cut reaction interval down to **`89.7 ms`**.
2. **Actions don't block the AI's eyes**: Clicks, drags, and slow tasks run asynchronously in the background while fresh screen frames keep streaming in, so the model can keep acting and recover immediately if something fails.
3. **Visual memory that never slows down**: Instead of letting screenshot history blow up context length, rolling visual memory compresses older frames while keeping the newest frames lossless — so step 900 runs just as fast as step 10.
4. **Sub-pixel accuracy without DOM hacks**: When a target is tiny, the model can zoom into a local patch with pixel rulers and click within `1 px` purely from the screen image.
5. **Talk while it works**: You can speak mid-task to steer what the agent is doing without stopping it, or say "stop" to halt immediately in under `200 ms`.
6. **100% pure C++ and CUDA**: Every inference worker and the realtime server are compiled native binaries — zero Python runtime overhead in production.

```mermaid
flowchart LR
  CLIENT["Your Screen & Mic<br/>macOS Native App · Web Studio · Benchmarks"]
  GW["Realtime Server (C++20)<br/>OpenAI-Compatible HTTP & WebSocket API<br/>Async Action Queue · Safety Guardrails"]
  BUS["High-Speed Local IPC<br/>ZeroMQ + Shared Memory"]

  VOICE["Voice Front-End (CUDA)<br/>Noise Suppression · Turn Detection · Speech-to-Text"]
  VLM["Vision-Language Brain (CUDA)<br/>DeepSeek-V4.1 or single-GPU Inkling-2-Mini<br/>Streaming Visual Memory"]
  OPT["Optional Stages (CUDA)<br/>Streaming Text-to-Speech · Image & Video Generation"]

  CLIENT --> GW --> BUS
  BUS --> VOICE
  BUS --> VLM
  BUS -. optional .-> OPT
```

---

## Quick Start

### 1. Build

```sh
# Realtime server, CLI, and C++ client (Zig 0.16.0)
zig build -Doptimize=ReleaseFast -Ddeps-prefix=/opt/umm-deps

# Native C++/CUDA inference workers (Linux + CUDA)
cmake -S native/stage_cli -B build -DUMM_STAGE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` to `zig build`.)*

### 2. Start the Server & Workers

```sh
# One-time offline conversion for FireRedASR2 speech-to-text weights
python3 tools/convert_firered_asr2_weights.py \
  --src /data01/models/FireRedASR2-LLM \
  --dst /data01/models/FireRedASR2-LLM-native

# Start voice workers (ASR + turn detection / noise suppression)
build/umm-native-stage-asr --kind asr --name asr \
  --model /data01/models/FireRedASR2-LLM-native --gpu 1 \
  --recv-endpoint ipc:///tmp/umm/asr --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

build/umm-native-stage-atd --model /data01/models/realtime1-mini-atd --gpu 2 \
  --endpoint ipc:///tmp/umm/atd --preroll 4 \
  --denoise-model /data01/models/gtcrn_dns3/gtcrn_dns3.safetensors \
  --speaker-model /data01/models/campplus_sv/campplus_cn_common.safetensors &

# Start the primary vision-language model (DeepSeek-V4.1, or Inkling-2-Mini on 1 GPU)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 0,1,2,3 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Start the unified HTTP + WebSocket realtime server
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model deepseek-v41-native --session-history --web-root web \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry deepseek-v41 --vlm-entry-endpoint ipc:///tmp/umm/vlm \
  --atd-endpoint ipc:///tmp/umm/atd \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

*(See [docs/native-service.md](docs/native-service.md) for supervised multi-worker startup and optional voice/video generation.)*

### 3. Use It

- **macOS Desktop App**: Open and run `clients/ummmlx` for live screen sharing, voice steering, and floating status overlay.
- **Browser Studio**: Visit `http://127.0.0.1:43500/live.html` for live voice, screen/camera sharing, and realtime interaction.
- **OpenAI-Compatible API**: Call `http://127.0.0.1:43500/v1/chat/completions` or connect to `ws://127.0.0.1:43501/v1/realtime`.

---

## Running Tests (No GPU Required)

```sh
# Server, realtime WebSocket protocol, and client contract tests
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Offline Python tests
python3 -I tools/run_offline_python_tests.py

# Native C++ host unit tests
cmake -S native/stage_cli -B build-host-stage_cli -DUMM_STAGE_CUDA=OFF
cmake --build build-host-stage_cli -j
ctest --test-dir build-host-stage_cli --output-on-failure

# macOS Swift client tests
(cd clients/ummmlx && swift test)
```

---

## Project Structure

```text
include/  src/             C++20 realtime server, HTTP/WebSocket API, action loop, and safety layer
native/                    Pure C++/CUDA inference engines (DeepSeek-V4.1, Inkling-2-Mini, FireRedASR2, Qwen3-TTS, MiniMax-H3, KV cache)
web/                       Browser Realtime Studio (live.html)
clients/ummmlx/            Native macOS SwiftUI desktop client
benchmarks/                Live showcases, 2048 decision-time benchmark, and long-horizon memory suite
tools/                     Offline weight converters, kernel hot-reload helper, and test runners
docs/                      Architecture notes, supported models, and deployment guides
```

---

## Further Reading

- **Live Demos & Raw Logs**: [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md)
- **`2048` Decision Time Benchmark**: [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md)
- **Long-Horizon Memory Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Supported Models**: [docs/architecture.md](docs/architecture.md) · [docs/model-support.md](docs/model-support.md) · [docs/full-duplex.md](docs/full-duplex.md)
- **Deployment & Clients**: [docs/native-service.md](docs/native-service.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
