# ummInfer

**Your self-hosted, open-source realtime AI colleague — sees your screen at 30 FPS, hears your voice mid-task, cancels & pivots stale actions instantaneously, chats & codes like a frontier model, and completes 67-to-967-step real office & game tasks end-to-end.**

Most screen-controlling AI agents lock you into expensive cloud subscriptions, cap your weekly usage, send your private desktop to third-party servers, and freeze for seconds between clicks. `ummInfer` runs **100% locally in pure C++ and CUDA** — zero Python in the serving loop, zero usage caps, full OpenAI-compatible chat/coding/reasoning API alongside live full-duplex desktop & voice control — supporting both frontier models (`DeepSeek-V4.1`) and compact single-GPU models (`Inkling-2-Mini`) with streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Headline Results (100% Live, Zero Cheats)

Every number below is measured end-to-end on real models and real applications, automatically compiled in our [Unified 6-Axis Hard Benchmark Suite](benchmarks/eval_suite/README.md):

| Benchmark Axis | Headline Measured Result | Video & Raw Logs |
| :--- | :--- | :--- |
| **1. Real-Time Reflex Speed (`30 FPS` Video)** | **`18.4 ms` p50** action cadence (**`94.8×`** faster than initial live Chrome baseline, **`73.2×`** faster than localhost baseline) · **`T→128` in `4.38 s`** (`21.2` valid moves/s) | [6-Axis Scoreboard](benchmarks/eval_suite/README.md) · [2048 Speed Benchmark](benchmarks/bench_2048_time/README.md) |
| **2. 67-Step Enterprise Office Delivery (`30 FPS`)** | **`67` continuous autonomous steps (`34/34` checks PASSED in `73.6 s`, `759.3 ms` p50, `2,082` live frames @ `30 FPS`)** across 5 interconnected modules — exports **4 real deliverable files** (Board Brief HTML, Audited Ledger CSV, Compliant PO JSON, Verified Release JS) | [Office Reel (MP4)](docs/media/showcase_office_workflows.mp4) · [4 Real Deliverables](benchmarks/sky_office_workflows/README.md) |
| **3. Pure-Vision `2048` Cleared (Pixels Only)** | **CLEARED Tile `2048`** (`score 20,328`, **`967/967` = `100.0%` exact visual OCR**, `100.0%` valid moves, **`210.3 s`**, zero hidden state) · Tier-1 direct vision: **Tile `512`** (`146.2 s`) | [2048 Solved (MP4)](docs/media/showcase_b_2048_fast.mp4) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) |
| **4. Live `1×` Real-Time Strategy (`30 FPS` + Cancel/Preempt)** | **MISSION ACCOMPLISHED (`10/10` Nod targets destroyed, `0B/0T/0U` remaining)** in **`309` unpaused live turns (`579.6 s`, `17,035` frames @ `30 FPS`, `111` overlapping `io`+`motor` turns, max `3` concurrent in-flight, `17` preemptions, `44` invalidations, `5B/15U` peak GDI army)** · Fast reflex ablation: `328.9–394.7 ms` p50 | [RTS Victory (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [4-Arm Cancel Study](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json) |
| **5. Autonomous Write → Visual Debug → `30 FPS` Clear** | **STAGE CLEARED (`21/21` Wave 1 bricks → `Wave 2`, score `548`)**: writes **338-line** game (`0` errors) → visually inspects & ships **`+210`-line diff** (`507` lines) → plays **`241` live turns at `336.4 ms` p50 (`3,354` frames @ `30 FPS`, `1` power-up caught)** | [Code-Debug-Play (MP4)](docs/media/showcase_c_code_debug_play.mp4) · [V1→V2 Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |
| **6. Million-Token Memory & Sub-Pixel Precision** | **`10/10` acts**, **`926` continuous steps** (`1.79M` logical tokens, `2,041` rolling compactions, `0` budget violations), **`0.40 → 0.94 px`** click accuracy | [Long-Horizon Benchmark](benchmarks/sky_longbench/README.md) |

---

## Live Demos (100% Real Applications, Pixels Only)

Every recording below runs live against real models — no hidden game memory, no faked clips, and no pausing the clock while thinking. Both our **native macOS desktop app (`clients/ummmlx`)** and **Browser Realtime Studio (`web/live.html`)** ship with the exact same single-pass fused vision, non-blocking async tool queue, and full-duplex voice steering out of the box.

### 1. 67-Step End-to-End Enterprise Office Delivery (`30 FPS` · `34/34` Checks · `4` Real Exported Deliverables)

[![67-step end-to-end enterprise office delivery executed live from 30 FPS screen pixels](docs/media/showcase_office_workflows_poster.png)](docs/media/showcase_office_workflows.mp4)

No tiny 5-click toy demos: in **one unbroken `67`-step autonomous session (`73.6 s` wall time, `759.3 ms` p50 under continuous `30 FPS` live video — `2,082` frames streamed across dense `1280×720` enterprise UIs)**, `DeepSeek-V4.1` completes an entire **FY26 Q4 Board Close & Launch Delivery** across 5 interconnected modules and emits **4 real deliverables on disk**:

- **1. Team Inbox Triage (`6/6`)**: Opens, reads, and logs action items from all 6 cross-functional threads (Finance Ops, AP Control, Legal/Privacy, APAC Growth, Release QA, CFO Office).
- **2. Q4 Financial Ledger & AP Audit (`8/8`)**: Verifies `EMEA Core` & `APAC Direct` (`$3.12M`, `74.2%` margin), corrects `APAC Partner` Q4 booking (`0.90 → 1.18M`, lifting total Q4 revenue to **`$16.50M`**), approves valid invoices, flags duplicate `$42K` invoice `INV-8842`, and escalates `$68K` cap breach `INV-8851` to the CFO.
- **3. 4-Vendor Procurement & Safe PO (`7/7`)**: Compares all 4 cloud vendor quotes (`99.99%` SLA + `SOC2 Type II` + `EU GDPR DPA`), selects `Nordic Compute` (`$50,400/yr`), saves the compliant PO draft, and **safely holds the `$50,400` wire transfer**.
- **4. Release Engineering Live Code Fix & QA (`6/6`)**: Fixes 3 real JS/CSS bugs (`#418` discount math, `#419` tax-exempt enterprise bug, `#420` clipped total badge), runs live preview checks to visually confirm **`3/3` passing (`$170.00`, `$0.00` tax, aligned badge)**, marks tickets `#418/#419/#420` `Verified`, and posts the QA sign-off.
- **5. Live Mid-Task Executive Steer & 4-File Package Export (`7/7`)**: Seamlessly folds a live mid-task steer into the Board Brief, clears all `32/32` close gates, **obeys the external-investor email holdback**, and exports **4 real files on disk**: [Board Brief (HTML)](benchmarks/sky_office_workflows/results/deliverables/q4_board_executive_brief.html) · [Audited Ledger (CSV)](benchmarks/sky_office_workflows/results/deliverables/q4_audited_ledger.csv) · [Compliant PO (JSON)](benchmarks/sky_office_workflows/results/deliverables/nordic_compute_po_draft.json) · [Verified Checkout Patch (JS)](benchmarks/sky_office_workflows/results/deliverables/checkout_release_patch.js).
- Watch: [Full 67-Step Video (MP4)](docs/media/showcase_office_workflows.mp4) · [Preview (GIF)](docs/media/showcase_office_workflows.gif) · [Suite Docs & Reproduction](benchmarks/sky_office_workflows/README.md) · [Raw Log (JSON)](benchmarks/sky_office_workflows/results/office_workflows_report.json)

---

### 2. Winning a Real-Time Strategy Match End-to-End (`Command & Conquer` at `1×` Speed, `30 FPS` + Action Cancellation)

[![Command & Conquer played live at 1x real time to MISSION ACCOMPLISHED with 30 FPS vision and action preemption](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

A real-time strategy match tests continuous perception, base macro, and combat micro under live enemy pressure: dense menus, fog of war, multi-second background construction timers, dying units, and a live enemy AI at `1×` real time — played all the way to **`MISSION ACCOMPLISHED`**.

- **Full match victory (`MISSION ACCOMPLISHED`, `0B / 0T / 0U` Nod remaining)**: Across **`309` unbroken live turns (`579.6 s` unpaused, `17,035` live frames @ `30 FPS`)**, `DeepSeek-V4.1` deploys its MCV, constructs a 5-building GDI base (`Construction Yard`, `Power Plant`, `Refinery`, `2× Weapons Factory`), builds a peak army of **15 units** (`13` surviving + `$8,300` credits at victory), and destroys all **`10 / 10` Nod targets** (`3` buildings, `3` gun turrets, `4` patrol tanks) from pure screen pixels (with an authentic fog-of-war radar minimap and zero hidden enemy state).
- **Full-duplex action cancellation & preemption**: Combines **Natural Channel Preemption** (`17` stale `motor` preemptions while preserving `111` overlapping concurrent `io`+`motor` turns, up to `3` in-flight simultaneously), **World-State Precondition Invalidation** (`44` `status="invalidated"` pivots when a unit dies, a tile is blocked, or an enemy is clicked with 0 friendly tanks selected — cutting max dead-click streaks from **`16× → 2`**), and **Model-Triggered `cancel_action`**.
- Watch: [Full Victory Video (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [Preview (GIF)](docs/media/showcase_cnc_rts_async.gif) · [Raw Victory Log (JSON)](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) · [4-Arm Ablation (JSON)](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json)

---

### 3. Pure-Vision `2048` Clear (`Tile 2048`) & 4. Writing, Visually Debugging, and Playing Its Own Game (`30 FPS`)

| 3. Pure-Vision `2048` Clear (`Tile 2048`, Zero Hidden State) | 4. Write, Visually Debug & Play Its Own Game (*Terracotta Bastion*, `30 FPS`) |
| :---: | :---: |
| [![2048 cleared purely from raw pixels](docs/media/showcase_b_2048_fast_poster.png)](docs/media/showcase_b_2048_fast.mp4) | [![Model writes, visually debugs, and plays its own game at 30 FPS](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **Tile `2048` genuinely cleared from raw screen pixels.**<br>• `DeepSeek-V4.1` authors & compiles its own 332-line C99 bitboard planner from scratch, verifies it on separate seeds, then plays unseen `seed=2048` **purely by reading every rendered JPEG frame** — the hidden grid is never exposed.<br>• **`967 / 967` (`100.00%`) exact 16/16 visual OCR**, **`100.0%`** valid moves, **Score `20,328`**, **`T→2048 = 210.3 s`** (`218.6 ms` vision + `0.27 ms` tool).<br>• For direct neural reflex, 3-GPU interleaved `Inkling-2-Mini` hits **`18.4 ms` p50** under live `30 FPS` video (`T→128 = 4.38 s`).<br>[Solved Video (MP4)](docs/media/showcase_b_2048_fast.mp4) · [Preview GIF](docs/media/showcase_b_2048_fast.gif) · [Model C99 Code](benchmarks/bench_2048_time/results/model_authored_2048_planner.c) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) | **Zero hand-written game code — played to full Stage Clear.**<br>• `DeepSeek-V4.1` writes a multi-wave HTML5 arcade game from scratch with 2-HP armored bricks, a moving patrol bumper, and falling power-ups (**`338` lines in `27.0 s`**, **`0`** console errors).<br>• It opens the game in Chrome, inspects a real screenshot, critiques contrast & paddle proportions, and patches **`+210` real diff lines** (`507` lines in `44.4 s`).<br>• Then it plays its own upgraded game live at **`30 FPS` (`3,354` frames streamed)** for **`241` turns at `336.4 ms` p50**, catches a brass power-up orb, and **clears all `21/21` Wave 1 bricks → `Wave 2` (`STAGE CLEARED`, score `548`)**.<br>[Stage Clear Video (MP4)](docs/media/showcase_c_code_debug_play.mp4) · [Preview GIF](docs/media/showcase_c_code_debug_play.gif) · [V1 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Head-to-Head: Real-Time Reflex Speed & `2048` Benchmark

Measured on the exact same deterministic `2048` board (`seed=2048`, pure pixels only, zero browser animation delay, continuous `30 FPS` streaming video):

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

*Full 6-axis tables, methodology, and one-command reproduction: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md) · [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md).*

### Full-Duplex Action Cancellation & Preemption (4-Arm Live `30 FPS` RTS Study)

In real-time environments, fire-and-forget actions go stale the instant a target moves or a unit dies. Inspired by robotics action servers (ROS 2 ActionServer), game AI conditional aborts (Behavior Trees), and real-time chunk superseding (Physical Intelligence RTC), `ummInfer` separates **natural/implicit preemption** (newer `motor` commands supersede stale `motor` commands via monotonic `action_epoch` without disturbing orthogonal `io` background builds), **world-state precondition invalidation** (`status="invalidated"`), and **explicit model-triggered `cancel_action`** (single-turn cancel + re-execute).

Controlled 55-turn live `30 FPS` RTS ablation (`DeepSeek-V4.1`, [raw JSON](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json)):

| Experimental Arm | Decision p50 | `30 FPS` Frames | Preemptions | World Invalidations | Wasted Dead Clicks (Max Streak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Fire-and-Forget Baseline** (`none`) | `355.9 ms` | `1,136` | `0` | `0` | `1` (max `1`; up to `16×` over 140 turns) |
| **B. Natural Channel Preemption** (`preempt`) | **`328.9 ms`** (`-7.6%`) | `1,179` | `2` | `0` | **`0` (max `0`)** |
| **C. Preemption + World Invalidation** (`invalidate`) | `378.2 ms` | `1,267` | `2` | `5` | `4` (max `1`) |
| **D. Full Hybrid** (`hybrid`, fast reflex 55-turn / full 309-turn **`MISSION ACCOMPLISHED`**) | `446.0 ms` (`1,599 ms` tactical `low`) | `1,326` (`17,035` full) | `2` (`17` full) | `20` (`44` full) | `1` (max `1`; **`2` over 309 turns vs `16×` before**) |

---

## Why `ummInfer` Feels Instant & Stays General-Purpose

1. **One engine, three seamless gears**: Use `/v1/chat/completions` for full-depth chat, coding, and multimodal reasoning; switch `/v1/realtime` to **Workspace** mode for everyday office apps with full natural language & Guardian safety; or opt into **1-Token Reflex + Multi-GPU Interleaving** for sub-20 ms continuous `30 FPS` control.
2. **Single-pass vision + bidirectional cancellable async tools**: Every `30 FPS` screen frame fuses directly into the model's query pass while tools run off the main loop. Newer `motor` actions naturally preempt stale ones via monotonic `action_epoch` without killing orthogonal `io` background jobs; world-state changes (e.g., a dead unit or blocked tile) emit `status="invalidated"` instead of triggering error loops; and the model can explicitly invoke `cancel_action` + a replacement command in a single turn.
3. **N-GPU shared-KV interleaved pool (`18.4–25.4 ms` p50)**: Multiple physical VLM engines alternate out-of-phase with compact action-delta syncing and monotonic sequence dropping to triple effective action cadence under live `30 FPS` video.
4. **Visual memory that stays `O(1)` over 1,000+ steps**: Rolling visual memory compresses older frames while pinning recent frames and dialogue history — so step 900 runs just as fast as step 10.
5. **Full-duplex voice & instant interrupt**: Built-in neural noise suppression, owner voiceprint lock (`8 ms` pre-interrupt check), and semantic turn detection let you talk mid-task to steer the agent without stopping it, or halt cleanly in under `200 ms`.
6. **100% pure C++ and CUDA**: Every inference worker and the realtime server are compiled native binaries — zero Python runtime overhead in production.

```mermaid
flowchart LR
  CLIENT["Your Screen & Mic<br/>macOS Native App (ummmlx) · Browser Studio (live.html) · Benchmarks"]
  GW["Realtime Server (C++20)<br/>OpenAI-Compatible HTTP & WebSocket API<br/>Single-Pass Fused · Async Tool Queue · N-Lane Pool · Safety Guardrails"]
  BUS["High-Speed Local IPC<br/>ZeroMQ + Shared Memory"]

  VOICE["Voice Front-End (CUDA)<br/>Noise Suppression · Owner Voiceprint · Turn Detection · ASR"]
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

# Start voice workers (ASR + turn detection / noise suppression / owner voiceprint)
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

### 3. Use It (Desktop App, Browser Studio & API)

- **macOS Native Desktop App**: Build and install with `clients/ummmlx/Scripts/build.sh release` — ships with single-pass fused screen control, non-blocking async tools, `Workspace / General / Reflex` profiles, floating overlay, and full-duplex voice steering.
- **Browser Realtime Studio**: Visit `http://127.0.0.1:43500/live.html` for live voice, screen/camera sharing, fused async tool cards, and Guardian safety approvals.
- **OpenAI-Compatible API**: Call `http://127.0.0.1:43500/v1/chat/completions` for chat/coding/multimodal reasoning or connect to `ws://127.0.0.1:43501/v1/realtime`.

---

## Running Tests (No GPU Required)

```sh
# Server, realtime WebSocket protocol, and client contract tests
zig build unified-test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Regenerate and verify the 6-axis benchmark scoreboard from archived logs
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
web/                       Browser Realtime Studio (live.html — fused single-pass + async tools)
clients/ummmlx/            Native macOS SwiftUI desktop client (fused single-pass + async tools + voiceprint lock)
benchmarks/                Unified 6-axis benchmark suite, office workflows, live showcases, 2048 suite, and long-horizon memory suite
tools/                     Offline weight converters, kernel hot-reload helper, and test runners
docs/                      Architecture notes, supported models, and deployment guides
```

---

## Further Reading

- **Unified 6-Axis Hard Benchmark Suite**: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md)
- **Real-World Office & Productivity Workflows**: [benchmarks/sky_office_workflows/README.md](benchmarks/sky_office_workflows/README.md)
- **Live Demos & Raw Logs**: [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md)
- **`2048` Speed & Pure-Vision Clear Benchmark**: [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md)
- **Long-Horizon Memory Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Supported Models**: [docs/architecture.md](docs/architecture.md) · [docs/model-support.md](docs/model-support.md) · [docs/full-duplex.md](docs/full-duplex.md)
- **Deployment & Clients**: [docs/native-service.md](docs/native-service.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
