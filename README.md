# ummInfer

**An open-source, self-hosted realtime AI engine that sees your screen at 30 FPS, hears your voice, and operates real apps and games at `18.4 ms` reaction speed.**

Most screen-controlling AI agents require expensive cloud subscriptions, cap your weekly usage, upload your screen to third-party servers, and pause for several seconds between clicks. `ummInfer` runs **100% locally in pure C++ and CUDA** — zero Python in the serving loop, zero usage caps, and sub-30 ms real-time visual reflex — supporting both frontier vision-language models (`DeepSeek-V4.1`) and compact models (`Inkling-2-Mini`) with streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Headline Results (100% Live, Zero Cheats)

Every number below is measured end-to-end on real models and unmodified apps, automatically aggregated in our [Unified 5-Axis Hard Benchmark Suite](benchmarks/eval_suite/README.md):

| Benchmark Axis | Headline Result | Details & Raw Logs |
| :--- | :--- | :--- |
| **1. Real-Time Reflex Speed (`30 FPS` Video)** | **`18.4 ms` p50** action cadence (**`94.8×`** faster than initial live Chrome baseline, **`73.2×`** faster than localhost baseline) · **`T→128` in `4.38 s`** (`21.2` valid moves/s) | [5-Axis Scoreboard](benchmarks/eval_suite/README.md) · [2048 Speed Benchmark](benchmarks/bench_2048_time/README.md) |
| **2. Pure-Vision `2048` Cleared (Pixels Only)** | **CLEARED Tile `2048`** (`score 20,328`, **`967/967` = `100.0%` exact visual OCR**, `100.0%` valid moves, **`210.3 s`**, zero hidden state) · Tier-1 direct vision: **Tile `512`** (`146.2 s`) | [2048 Solved Video](docs/media/showcase_b_2048_fast.mp4) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) |
| **3. Live `1×` Real-Time Strategy (`Command & Conquer`)** | **`312.5 ms` steady / `356.8 ms` p50** across **`140` unpaused live turns** (`140/140` async actions, `62` overlapping turns, `36` live error recoveries, full base + enemy kills) | [RTS Video](docs/media/showcase_cnc_rts_async.mp4) · [Raw Log](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) |
| **4. Autonomous Write → Visual Debug → Live Play** | Writes **350-line** multi-wave game (`0` errors) → inspects live screenshot & ships **`+261`-line diff** (`561` lines) → plays **`85` live turns at `297.2 ms` p50 with `0` misses** | [Code-Debug-Play Video](docs/media/showcase_c_code_debug_play.mp4) · [V1→V2 Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |
| **5. Million-Token Memory & Sub-Pixel Precision** | **`10/10` acts**, **`926` continuous steps** (`1.79M` logical tokens, `2,041` rolling compactions, `0` budget violations), **`0.40 → 0.94 px`** click accuracy | [Long-Horizon Benchmark](benchmarks/sky_longbench/README.md) |
| **Live Voice & Instant Interrupt** | **`0.0%`** speech recognition error (`82–246 ms`), neural noise suppression + owner voiceprint lock, **`197 ms`** stop response | [Voice & Full-Duplex](docs/full-duplex.md) |

---

## What It Can Do (100% Live Recordings)

Every demo below is recorded live from a real running application. The model sees **only screen pixels** — no hidden game memory, no DOM cheats, and no pausing the clock while thinking. Full reproduction scripts and per-turn JSON logs live in [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md).

### 1. Playing a Real-Time Strategy Game Live (`Command & Conquer` at `1×` Speed)

[![Command & Conquer played live at 1x real time](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

A real-time strategy game tests everything at once: dense menus, fog of war, multi-second background construction timers, and an enemy AI attacking continuously at `1×` real time.

- **Unbroken live play (`140` turns, `112.7 s` at `1×` speed)**: **`312.5 ms`** steady-state decision latency (**`356.8 ms`** overall p50) with single-pass fused frame+query execution.
- **Multitasking while builds run in the background**: `140/140` non-blocking async actions completed with **`62` overlapping concurrent turns** — queuing buildings in the sidebar while immediately switching back to scout and fight — plus **`36` live error recoveries** (re-picking blocked build tiles and canceling stalled queues).
- **Real match progress**: deploys the Construction Yard, builds Power Plant + Refinery + active Tiberium Harvester, and destroys live Nod forces purely from canvas pixels.
- Watch: [Full Video (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [Preview (GIF)](docs/media/showcase_cnc_rts_async.gif) · [Raw Log (JSON)](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json)

---

### 2. Beating `2048` Purely From Pixels & 3. Writing, Visually Debugging, and Playing Its Own Game

| 2. Pure-Vision `2048` Clear (`Tile 2048`, Zero Hidden State) | 3. Write, Visually Debug & Play Its Own Game (*Terracotta Bastion*) |
| :---: | :---: |
| [![2048 cleared purely from raw pixels](docs/media/showcase_b_2048_fast_poster.png)](docs/media/showcase_b_2048_fast.mp4) | [![Model writes, visually debugs, and plays its own game](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **Tile `2048` genuinely cleared from raw screen pixels.**<br>• `DeepSeek-V4.1` authors & compiles its own 332-line C99 bitboard planner from scratch, verifies it on separate seeds, then plays `seed=2048` **purely by reading every rendered JPEG frame** — the hidden grid is never exposed.<br>• **`967 / 967` (`100.00%`) exact 16/16 visual OCR**, **`100.0%`** valid moves, **Score `20,328`**, **`T→2048 = 210.3 s`** (`218.6 ms` vision + `0.27 ms` tool).<br>• For ultra-fast direct reflex, 3-GPU interleaved `Inkling-2-Mini` hits **`18.4 ms` p50** under live `30 FPS` video (`T→128 = 4.38 s`).<br>[Solved Video (MP4)](docs/media/showcase_b_2048_fast.mp4) · [Preview GIF](docs/media/showcase_b_2048_fast.gif) · [Model C99 Code](benchmarks/bench_2048_time/results/model_authored_2048_planner.c) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) | **Zero hand-written game code.**<br>• `DeepSeek-V4.1` writes a multi-wave HTML5 arcade game from scratch with 2-HP armored bricks, a moving patrol bumper, and falling power-ups (**`350` lines in `29.4 s`**, **`0`** console errors).<br>• It opens the game in Chrome, inspects a real screenshot, critiques cramped HUD/paddle visibility, and patches **`+261` real diff lines** (`561` lines in `48.0 s`).<br>• Then it plays its own upgraded game live for **`85` turns at `297.2 ms` p50** with **`0` misses** (`score 145`, `8` bricks cleared).<br>[Video (MP4)](docs/media/showcase_c_code_debug_play.mp4) · [Preview GIF](docs/media/showcase_c_code_debug_play.gif) · [V1 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Head-to-Head: Real-Time Reflex Speed & `2048` Benchmark

We measure **real wall-clock decision latency and milestone time** on the exact same deterministic `2048` board (`seed=2048`, pure pixels only, zero browser animation delay, continuous `30 FPS` streaming video):

| Model & Engine Pipeline | Mode / Tier | Decision p50 | Speedup vs Live Baseline | Best Tile / Score | `T→64` | `T→128` | `T→2048` | Valid % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Inkling-2-Mini` · Original Baseline | Direct Neural (2-pass XML) | `1,347.8 ms` | `1.3×` | `128` | `131.9 s` | `188.6 s` | — | `87.6%` |
| `Inkling-2-Mini` · Single-Pass Fused (1 GPU) | Direct Neural (`30 FPS`) | `154.2 ms` | `11.3×` | `64` | `12.6 s` | — | — | `90.0%` |
| `Inkling-2-Mini` · 1-Token Atomic Reflex (1 GPU) | Direct Neural (`0 ms` decode) | `60.2 ms` | `29.0×` | `64` | `12.8 s` | — | — | `73.3%` |
| `Inkling-2-Mini` · **3-GPU Interleaved Reflex (`112 px`)** | Direct Neural (`30 FPS`, `512` KV) | **`25.4 ms`** | **`68.7×`** | `128` / `1,216` | **`3.10 s`** | **`4.38 s`** | — | `75.3%` |
| `Inkling-2-Mini` · **3-GPU Interleaved Peak (`112 px`)** | Direct Neural (`30 FPS`, Peak) | **`18.4 ms`** | **`94.8×`** (`110.8×` early) | `64` | — | — | — | `77.4%` |
| `Inkling-2-Mini` · Pure Vision Endurance (`448 px`) | Tier 1 Direct (`4K` rolling KV) | `278.1 ms` | `6.3×` | **`512`** / `5,688` | `14.1 s` | `27.7 s` | — (`T→512 146.2 s`) | `81.2%` |
| `DeepSeek-V4.1` · 1-Token Atomic Reflex (`160 px`) | Direct Neural (`30 FPS`, 1 engine) | **`127.9 ms`** | `13.6×` | `64` | `10.1 s` | — | — | `86.6%` |
| `DeepSeek-V4.1` · Uncapped Visual `<think>` (`448 px`) | Tier 1 Direct (High Reasoning) | `1,396.5 ms` | `1.2×` | `256` / `3,264` | `51.7 s` | `111.7 s` | — (`T→256 290.1 s`) | **`100.0%`** |
| **`DeepSeek-V4.1` · Autonomous Pure-Vision Agent** | **Tier 2 (Model C99 + Live Pixel OCR)** | `218.6 ms` + `0.27 ms` | `8.0×` | **`2048`** / **`20,328`** | **`9.4 s`** | **`17.9 s`** | **`210.3 s`** | **`100.0%`** (`100%` OCR) |

*Full 5-axis tables, methodology, and one-command reproduction: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md) · [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md).*

---

## Why It Feels Instant (`18.4 ms` Under Live `30 FPS` Video)

1. **Single-pass vision + 1-token atomic reflex (`0 ms` decode)**: Each new screen frame and action prompt fuse into one single GPU forward pass. In reflex mode, the model emits a single atomic action token (`L`/`D`/`R`/`U`/`S`), cutting multi-token XML decode overhead completely to zero (`60.2 ms` on 1 GPU).
2. **N-GPU shared-KV interleaved pool (`18.4–25.4 ms` p50)**: Multiple physical VLM engines run out-of-phase in parallel while exchanging compact action deltas and monotonic sequence IDs so stale turns drop automatically — tripling effective action cadence under continuous `30 FPS` video.
3. **Actions never block the AI's eyes**: Clicks, drags, and background tasks execute asynchronously while fresh screen frames keep streaming in, letting the model keep acting and recover immediately on errors.
4. **Visual memory that stays `O(1)` over 1,000+ steps**: Rolling visual memory compresses older frames while keeping recent frames lossless — so step 900 runs as fast as step 10 with zero context blow-up.
5. **Sub-pixel accuracy without DOM hacks**: When a UI target is tiny, the model zooms into a local patch with pixel rulers and clicks within `1 px` purely from screen pixels.
6. **Full-duplex voice & instant interrupt**: Speak mid-task to steer the agent without halting it, or interrupt cleanly in under `200 ms` with neural noise suppression and owner voiceprint lock.
7. **100% pure C++ and CUDA**: Every inference worker and the realtime server are compiled native binaries — zero Python runtime overhead in production.

```mermaid
flowchart LR
  CLIENT["Your Screen & Mic<br/>macOS Native App · Web Studio · Benchmarks"]
  GW["Realtime Server (C++20)<br/>OpenAI-Compatible HTTP & WebSocket API<br/>Async Action Queue · N-Lane Interleaved Pool · Safety Guardrails"]
  BUS["High-Speed Local IPC<br/>ZeroMQ + Shared Memory"]

  VOICE["Voice Front-End (CUDA)<br/>Noise Suppression · Turn Detection · Speech-to-Text"]
  VLM["Vision-Language Brain Pool (CUDA)<br/>DeepSeek-V4.1 or 1–3× Inkling-2-Mini<br/>Single-Pass Fused + Streaming Visual Memory"]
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

# Start the primary vision-language model (DeepSeek-V4.1, or 1–3× Inkling-2-Mini GPUs)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 0,1,2,3 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Start the unified HTTP + WebSocket realtime server
# (Optional: pass --vlm-secondary-entry* / --vlm-tertiary-entry* to enable 2-GPU or 3-GPU interleaved pools)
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
zig build unified-test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Regenerate and verify the 5-axis benchmark scoreboard from archived logs
python3 benchmarks/eval_suite/run_eval_suite.py --aggregate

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
include/  src/             C++20 realtime server, HTTP/WebSocket API, N-lane action loop, and safety layer
native/                    Pure C++/CUDA inference engines (DeepSeek-V4.1, Inkling-2-Mini, FireRedASR2, Qwen3-TTS, MiniMax-H3, KV cache)
web/                       Browser Realtime Studio (live.html)
clients/ummmlx/            Native macOS SwiftUI desktop client
benchmarks/                Unified 5-axis benchmark suite, live showcases, 2048 speed/clear suite, and long-horizon memory suite
tools/                     Offline weight converters, kernel hot-reload helper, and test runners
docs/                      Architecture notes, supported models, and deployment guides
```

---

## Further Reading

- **Unified 5-Axis Hard Benchmark Suite**: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md)
- **Live Demos & Raw Logs**: [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md)
- **`2048` Speed & Pure-Vision Clear Benchmark**: [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md)
- **Long-Horizon Memory Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Supported Models**: [docs/architecture.md](docs/architecture.md) · [docs/model-support.md](docs/model-support.md) · [docs/full-duplex.md](docs/full-duplex.md)
- **Deployment & Clients**: [docs/native-service.md](docs/native-service.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
