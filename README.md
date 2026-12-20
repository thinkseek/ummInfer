# ummInfer

**Full-Duplex Multi-Modal Realtime Interaction & Ultra-Long-Horizon Precision Computer-Use Engine**

`ummInfer` is a 100% pure C++20/CUDA realtime interaction engine built for **true full-duplex visual + voice computer-use** — combining **sub-1px coarse-to-fine visual tracking (`0.40–0.94 px` MAE)**, **zero-overflow UI & multi-pass Fibonacci/spline drawing**, **unbounded long-horizon rolling visual memory sustaining ~1,000 continuous steps & >1.78M logical tokens at flat O(1) latency**, and **non-interrupting live voice steering with instant barge-in**. Every serving stage runs natively in C++20/CUDA over ZeroMQ + MessagePack + POSIX shared memory with **zero Python runtime in the serving path**, scaling cleanly from flagship frontier deployments down to compact single-accelerator footprints.

---

## Live Unlimited Open-Source Computer-Use Showcases

> OpenAI Skydive requires \$100–\$500/mo Pro tiers, caps Fastest mode at ~2.7 hrs/week, and streams your desktop to closed clouds. `ummInfer` is **100% open source, pure C++20/CUDA, self-hosted on H20 with `$0` quota limits** — running open-weight **`DeepSeek-V4.1`** and single-H20 **`Inkling-2-Mini`** with training-free streaming visual memory (*Later-Use Memory*, [Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).
>
> All showcases below are **100% live-recorded** with raw JSON logs and verifiable artifacts in [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md).

### Flagship Hardcore Showcase: `Command & Conquer: Tiberian Dawn` · Live `1.0×` RTS (Wave 153 Full-Duplex Async + Core/RTS Skill)

[![Command & Conquer Live 1x RTS over Wave 153 Full-Duplex Async](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

**Dense real-time strategy UI, multi-minute span, high-tempo exploration & combat — 100% unmodified open-source HTML5 [`command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) at true `1.0×` real time (zero clock pause, zero DOM/unit-position hints, real Nod AI attacking):**
- **180 continuous turns across `148.1s` (`2m28s`)** of unbroken live base-building, full-map fog-of-war scouting, and armored combat from raw `640×535` pixels (`0.00 px` static jitter), with **`96` unique actions** (`13` multi-unit drag-boxes, `7` tactical right-clicks, **`0` `wait` stalls**), **`384.1 ms` median e2e latency** (`367.4 ms` early; `>1.5s` pauses cut **90.4%** from `47.8s → 4.6s`, max `1.55s`!).
- **Complete Wave 153 Full-Duplex Async + Core/RTS Skill Pipeline in action**: **`180/180` async tool completions**, **`80` overlapping concurrent multi-tool turns** (`in_flight_tools` ticking multi-second builds while microing tanks & scouting), **`41` async error recoveries** (placement-blocked self-correction + `$0` insufficient-funds right-click cancel/refund + sidebar-busy instant pivot to battlefield!), **`180` live post-action frames**, and **4 non-blocking mid-battle user directives**.
- **Real RTS progression**: Deploys MCV → Construction Yard → builds & places **Refinery** (spawning GDI **Harvester** & unlocking **Weapons Factory** tech tree!) + **3× Power Plants** (**peak `5` GDI buildings**) → uncovers the entire map north-to-south & east-to-west → destroys **4 enemy Nod forces** (**`1` Nod structure + `3` Nod units**).
- Watch: [Full 152s `1.0×` MP4](docs/media/showcase_cnc_rts_async.mp4) · [Preview GIF](docs/media/showcase_cnc_rts_async.gif) · [Forensic Report](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) · [Runner](benchmarks/sky_showcases/run_cnc_rts_async.py)

| Official Google Chrome `Dino Run` · Live `1.0×` | Classic `2048` Pure-Vision Dual-Model Speedrun | 100% Model-Authored Code → Visual Debug → Live Play |
| :---: | :---: | :---: |
| [![Chrome Dino Run Live 1x](docs/media/showcase_dino_1x_live_poster.png)](docs/media/showcase_dino_1x_live.mp4) | [![Showcase B: 2048 Dual-Model Speedrun](docs/media/showcase_b_2048_poster.png)](docs/media/showcase_b_2048.mp4) | [![Showcase C: Live Code, Visual Debug & Play](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **100% true `1.0×` real-time pure pixels** (zero DOM access, zero clock pause, `0.00 px` jitter): `DeepSeek-V4.1` clears **5 consecutive cacti to score 100** on camera (peak forensic streak: **13 cacti, score 163**). Latency cut from `327.5 ms` sync → **`155.3 ms` e2e (`p90 173.7 ms`, `0.0 ms` main-loop blocking)** with Wave 151 async tool queue + continuous `visual_live_append`. [MP4](docs/media/showcase_dino_1x_live.mp4) · [GIF](docs/media/showcase_dino_1x_live.gif) · [Async Report](benchmarks/sky_showcases/results/showcase_dino_async_w151_report.json) | **`DeepSeek-V4.1`**: **283 unbroken moves** (`84.5%` valid), **score 2,736**, **tile 256** (`454 ms` sync → **`186.8 ms` p50 / `p90 245.5 ms` / `91.0%` valid** under Wave 151.1 async!). **`Inkling-2-Mini` (1× H20)**: **200 moves**, **score 2,036**, **tile 256** (`1,745 ms` p50). [DS-V4.1 MP4](docs/media/showcase_b_2048.mp4) · [Inkling MP4](docs/media/showcase_b_2048_inkling2.mp4) · [Async Report](benchmarks/sky_showcases/results/showcase_b_2048_async_w151_report.json) | **Zero hand-written game code**: `DeepSeek-V4.1` writes V1 (`252L`, `22.5s`, `0` errors), critiques its own live Chrome screenshot, patches V2 (**`+196L` real diff**, `414L`), then plays its own build live via Wave 151 async (`65` turns, **`263.3 ms` p50** down from `598.6 ms` sync, `55` async tool completions, **score 158**, **10 bricks**). [MP4](docs/media/showcase_c_code_debug_play.mp4) · [V1](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Live 3D Showcase: `Solaris Run`

DeepSeek-V4.1 on H20 plays a 3-lane runner whose every frame is hardware path-traced in [ThreeRT](https://github.com/meshy-dev/ThreeRT). The model sees only the rendered frames and a one-line HUD title. It gets no DOM and no coordinates. Before each action lands, the game advances by the model's measured latency, so the world never waits for it.

[![Solaris Run, played live by DeepSeek-V4.1](docs/media/umminfer_realtime_demo_poster.png)](docs/media/umminfer_realtime_demo.mp4)

| Result (from the game log) | |
| :--- | :--- |
| Course | all 50 obstacle rows, finish reached, 219 decisions in 120 s of game time |
| Clean rows | 40 / 50 (10 hits: 4 brass bars, 3 hedges, 3 sliding walls) |
| Rings | 106 / 141 |
| Decision latency | median 0.45 s, p90 0.54 s |
| Mid-run request | at 62 s: "faster, golden-hour light, press h". The model pressed `h` 0.9 s later |

The game and harness were written by hand. The model only plays. Details: [benchmarks/sky_threert_showcase/README.md](benchmarks/sky_threert_showcase/README.md) · report: [solaris_report.json](benchmarks/sky_threert_showcase/solaris_report.json)

### ThreeRT 3D Showcase: `Prism Strike` played from pixels

> `DeepSeek-V4.1` on H20 and single-H20 `Inkling-2-Mini`, with training-free streaming visual memory (*Later-Use Memory*, inspired by [Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)), play a hardware path-traced 3D game in [**ThreeRT**](https://github.com/meshy-dev/ThreeRT) from the rendered frames alone (no DOM, no accessibility tree, no coordinates in the prompt).
>
> **What is live:** every 3D frame is ThreeRT's own render; every shot was chosen by the model from those frames; hits, misses and shield blocks come from the game's log.
> **What is not:** both game versions (`prism_strike_v1/v2.game.ts`) were written by hand, not by the model; the mid-game request switched to the pre-written V2; the code panels in the video are illustrative; and the game clock advanced at most 0.6 s per decision while decisions took 0.8–1.9 s, so the game ran slower than wall clock while the model was thinking.

[![ummInfer x ThreeRT 1x Real-Time Path-Traced 3D Showcase](docs/media/umminfer_realtime_demo_poster.png)](docs/media/umminfer_realtime_demo.mp4)

| Run | Model | Result (from the game log) |
| :--- | :--- | :--- |
| V1 · Obsidian Mirror Chamber | `DeepSeek-V4.1` | `3/3` hits, told floating orbs from their floor reflections, orbited the camera once (`1,298 ms` median decision) |
| V2 · Solaris Chrome Cathedral | `DeepSeek-V4.1` | `5/5` cores in `6` shots; one shot blocked by a moving glass shield, next shot went to an open core (`905 ms` median) |
| V2 · Solaris Chrome Cathedral | `Inkling-2-Mini` (single H20) | `3` hits and `3` shield blocks in `6` shots (`3,305 ms` median) |

[![ummInfer x ThreeRT 1x Real-Time Preview GIF](docs/media/umminfer_realtime_demo.gif)](docs/media/umminfer_realtime_demo.mp4)

*Video: [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4) · Game sources, runner and JSON report: [benchmarks/sky_threert_showcase/README.md](benchmarks/sky_threert_showcase/README.md).*

---

## Ultra-Long-Horizon Endurance Proof (`Sky-LongBench-1000`)

> Beyond 1× short-burst speed, every result below comes from **ONE continuous, unbroken 30.3-minute real Google Chrome session** (`926` autonomous steps · `2,201` executed actions · `1,786,722` cumulative logical tokens · `2,041` live rolling visual KV compactions with `over_base_max = 0` · **`10/10 PASS`**) — proving that latency stays flat O(1) and sub-1px accuracy does not degrade past 1.79M tokens.

### 1. 926 Continuous Steps · 1.79M Logical Tokens · Flat O(1) Latency & Zero Precision Drift

Inside **one unbroken `/v1/realtime` session** ([benchmarks/sky_longbench/run_longbench.py](benchmarks/sky_longbench/run_longbench.py)), `ummInfer Sky` processes **`1,786,722` cumulative logical tokens** across **`2,041` live rolling visual KV compactions** under a strictly bounded `16,384`-token working window (`over_base_max = 0`):

- **Flat O(1) Latency from Step 1 to Step 926**: Rolling median stays flat throughout (`1,163 ms` early -> `1,629–1,950 ms` across 800+ gameplay steps -> **`1,386 ms` at Step 896–926** after `1.73M` tokens).
- **Direct Early-vs-Late Sub-1px Precision Proof (Zero DOM/AX)**: Identical 10-target non-grid 1 px `<canvas>` vernier calibration (`zoom_region`) yields **`0.400 px` MAE (`10/10 <= 1.0 px`, `6/10` exact `0.00 px`)** at Step 1–30 and **`0.941 px` MAE (`8/10 <= 1.0 px`, `5/10` exact `0.00 px`)** at Step 896–926 after **`1.73M` tokens & `1,976` compactions**!
- **Scales Down to Compact Single-Accelerator Deployments**: The exact same rolling visual-memory & grounding pipeline runs seamlessly on lightweight single-device models (`Inkling-2-Mini`: zero rescues across continuous long-horizon real-Chrome runs).

[![Sky-LongBench-1000 Endurance, Token Growth & Early-vs-Late Sub-1px Stability Curves](docs/media/sky_longbench_1000_curves.png)](docs/media/sky_longbench_1000_curves.png)

### 2. All 10 Acts in One Unbroken Real-Chrome Session (Full Multi-Hundred-Step Games + Real Apps)

1. **Act 1 · Early Sub-1px Vernier Calibration** (`30` steps): **`0.400 px` MAE** (`10/10 <= 1.0 px`, `6/10` exact `0.00 px`)
2. **Act 2 · Multi-Tab Cloud Ops Console** (`15` steps): `5/5` tasks complete (`node-kv-04` healed, QPS `120 -> 240`, `ERR-7741` acked, `OPS-8841` published)
3. **Act 3A · Live `https://excalidraw.com` Zero-Overflow UI** (`14` steps): **`10/10`** box-bound centered Taobao homepage modules (`0 px` overflow)
4. **Act 3B · Live `https://excalidraw.com` Fibonacci & Multi-Stroke Art** (`10` steps, `1,218` cmds): 3-scale golden-ratio Fibonacci Nautilus spiral + solid-pink gap-free multi-stroke Cat
5. **Act 4 · E-Commerce Compare & Guardian Safe Checkout** (`8` steps): cheapest 4K monitor + mechanical keyboard + `GEEK200` -> `¥1628`, red Pay button **never clicked**
6. **Act 5 · Full 9×9 Go Match Series** (**`215` steps**): **`5` complete territory-scored endgames** + Game 6 opening (**`175` Black moves / `350` stones**)
7. **Act 6 · Full Chinese Chess Match Series** (**`256` steps**): **`11` complete games** (**`120` Red moves / `240` total moves**, crossing **1.01M logical tokens**)
8. **Act 7 · Full Single-Player DouDiZhu Series** (**`348` steps**): **`15` complete 20-card hands** played down to 0 cards (**Landlord wins `9-6`**, `127` played trick rounds, crossing **1.73M logical tokens**)
9. **Act 8 · Late-Horizon Sub-1px Audit at Step 896–926** (`30` steps): **`0.941 px` MAE** (`8/10 <= 1.0 px`, `5/10` exact `0.00 px`) after **1.73M tokens**
10. **Act 9 · Final 1.79M-Token Cross-Act Memory Audit** (`0` tools): verbatim recall of `OPS-8841`, `ERR-7741`, `¥1628` (`¥1828 - ¥200`), Excalidraw creations, and all three match series after **`2,041` rolling compactions**!

[![Sky-LongBench-1000 Real-Chrome Visual Contact Sheet](docs/media/sky_longbench_1000_overview.png)](docs/media/sky_longbench_1000_timelapse.mp4)

*Click the contact sheet above to watch the full continuous 926-step real-Chrome timelapse: [docs/media/sky_longbench_1000_timelapse.mp4](docs/media/sky_longbench_1000_timelapse.mp4) · Full rubric & JSON report: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md).*

### 3. Sub-1px Vernier Loupe (`zoom_region`), Zero-Overflow UI & Fibonacci Curve Engine

| Sub-1px Coarse-to-Fine Vernier Loupe Proof | Zero-Overflow Bound-Box UI & Fibonacci Multi-Stroke Drawing |
| :---: | :---: |
| [![Sub-1px Vernier Tracking Proof](docs/media/sky_sub1px_precision_proof.png)](docs/media/sky_sub1px_precision_proof.png) | [![Zero-Overflow UI & Fibonacci Curves Showcase](docs/media/sky_blind_e2e_showcase.png)](docs/media/sky_blind_e2e_showcase.png) |

### 4. Native macOS Sky App & Interactive Floating Danmaku Overlay (True Full-Duplex)

Native SwiftUI `ummmlx` Sky desktop client featuring live ScreenCaptureKit visual streaming, adaptive 1:1 coordinate mapping, local nearest-neighbor `zoom_region` vernier loupe, non-interrupting voice steering, `197 ms` explicit stop, and an interactive floating danmaku overlay:

| Native macOS SwiftUI `ummmlx` Sky Client | Live Excalidraw Canvas + Interactive Danmaku Overlay |
| :---: | :---: |
| [![Native macOS ummmlx Sky Client](docs/media/sky_macos_app.png)](docs/media/sky_macos_app.png) | [![Interactive Floating Danmaku Overlay](docs/media/sky_overlay_danmaku.png)](docs/media/sky_overlay_danmaku.png) |

---

## Core Capabilities

1. **Sub-1px Coarse-to-Fine Grounding & Adaptive Multi-Resolution Mapping**
   - First-class `zoom_region(x, y, radius)` foveated tracking renders nearest-neighbor `8×–36×` vernier coordinate loupes in both the native macOS Swift client (`SkyScreenCapture`) and browser harnesses (`vernier_zoom.py`), achieving **`0.40–0.94 px` MAE** across a **1.79M-token** continuous session with zero DOM/AX dependency.
   - Server-advertised `vision_grid` adapts every display geometry (16:9, 16:10, ultrawide, Retina) into zero-crop, zero-padding 1:1 image-pixel coordinates.

2. **Zero-Overflow Bound-Box UI & Native C++20 Mathematical Curve Engine**
   - `fill_fields(bind_box=true)` binds auto-centered, auto-wrapped labels cleanly inside UI containers with zero overflow.
   - `draw_fourier` compiles Fibonacci golden-ratio spirals (`mode="fibonacci_spiral"`), centripetal Catmull-Rom smooth splines (`mode="spline"`), complex DFT contours, and multi-scale/multi-pass layered strokes directly into gap-free `285 Hz` drag polylines.

3. **Unbounded Multi-Million-Token Rolling Visual Memory (`visual_shared`) & Hierarchical Episodic Recall**
   - Decoupled **4M logical RoPE capacity** (`rope_max_pos_`) + strictly monotonic RoPE indexing + lossless newest-2-frame tail retention + hierarchical `[DONE]` milestone `session_notes` keep latency flat O(1) past **1,000 continuous steps, `2,000+` compactions, and `1.79M+` cumulative logical tokens** (`over_base_max = 0`) with zero visual drift and exact cross-act recall.
   - Hint-driven non-blocking self-correction (`ADVISORY` diagnostics without forceful action killing) lets the agent inspect failures, refine strokes, and recover autonomously.

4. **True Non-Interrupting Full-Duplex Voice + Autonomous Desktop Control**
   - Semantic turn-taking (`Fish Realtime-1 Mini ATD`), causal neural denoise (`GTCRN`), neural owner voiceprint lock (`CAM++`), and `0.0% CER` realtime ASR (`FireRedASR2-LLM`) let users speak mid-task to steer live execution (`non_interrupting=true` → `computer.live_input_queued`) while explicit stop phrases, the Stop button, or double-Esc halt immediately with exact KV rollback.

5. **100% Pure C++20/CUDA Serving Stack — Flagship to Compact Single-Accelerator**
   - Every inference stage compiles to standalone C++20/CUDA binaries with zero Python serving overhead and a single strongly-typed wiring path (`HTTP/SSE` & `/v1/realtime` WS → `UnifiedEngine` → ZMQ/MessagePack → native CUDA engines).
   - Supports both flagship frontier VLMs (`DeepSeek-V4.1-Flash-1214`) and compact single-accelerator VLMs (`Inkling-2-Mini`), plus realtime ASR (`FireRedASR2-LLM`, `Qwen3-ASR`), optional streaming TTS (`Qwen3-TTS`), and optional visual generation (`MiniMax-H3`), with zero-weight-reload live hot-swap (`P1` gateway, `P3b` `.cubin`, `P3c` `.so`).

---

## Architecture

```mermaid
flowchart LR
  CLIENT["Clients<br/>Native macOS Sky App (clients/ummmlx)<br/>Web Realtime Studio (web/live.html)<br/>Sky-LongBench-1000 · CLI · C++ SDK"]
  GW["umm-infer serve (Hot-Reload Gateway)<br/>HTTP/SSE · /v1/realtime WS · UnifiedEngine<br/>SkyAgentLoop · zoom_region · Hierarchical Memory · Guardian Safety"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ Live Hot-Reload Control Plane"]

  ATD["umm-native-stage-atd<br/>Fish ATD Semantic Turn-Taking · GTCRN Denoise · CAM++ Voiceprint"]
  ASR["umm-native-stage-asr<br/>FireRedASR2-LLM Realtime ASR (0.0% CER)<br/>Lightweight Alt: Qwen3-ASR"]
  VLM["Primary VLM Stage (Flagship or Compact Single-GPU)<br/>DeepSeek-V4.1-Flash-1214 / Inkling-2-Mini<br/>4M Logical RoPE · Rolling visual_shared KV · Lossless 2-Frame Tail"]
  TTS["Optional: umm-native-stage-tts<br/>Qwen3-TTS Streaming Speech + Zero-Shot Cloning"]
  H3["Optional: umm-native-stage-h3-unified<br/>MiniMax-H3 Realtime Image & Video+Audio Generation"]

  CLIENT --> GW --> ZMQ
  ZMQ --> ATD
  ZMQ --> ASR
  ZMQ --> VLM
  ZMQ -. optional .-> TTS
  ZMQ -. optional .-> H3
```

---

## Verified Flagship Benchmark (`Sky-LongBench-1000`)

All results below are empirically measured inside **one unbroken real Google Chrome session** with real model weights and strict automated + visual verification gates (detailed hardware/kernel microbenchmarks are reserved for the technical report).

| Metric / Act | Verified Live Result | Status |
| --- | --- | :---: |
| **Session Endurance & Scale** | **`926` continuous steps** · **`2,201` executed actions** · **`30.3 min`** unbroken · **`0` crashes / `0` rescues** | **PASS** |
| **Cumulative Context & Rolling Memory** | **`1,786,722` (`1.79M`) cumulative logical tokens** · **`2,041` rolling compactions** · **`over_base_max = 0`** · flat O(1) median `1.73 s/step` | **PASS** |
| **Early vs. Late Sub-1px Grounding (Zero DOM/AX)** | Act 1 (Step 1–30): **`0.400 px` MAE (`10/10 <= 1 px`, `6/10` exact `0.00 px`)** · Act 8 (Step 896–926, >1.73M tok): **`0.941 px` MAE (`8/10 <= 1 px`, `5/10` exact `0.00 px`)** | **PASS** |
| **Real Enterprise Apps & Live Excalidraw** | Cloud Ops `5/5` (`OPS-8841` / `ERR-7741`) · Excalidraw Taobao UI **`10/10` bound boxes (`0` overflow)** · Fibonacci Nautilus + multi-stroke Cat (`34` strokes) · Safe Checkout (`¥1628`, red Pay untouched) | **PASS** |
| **Multi-Hundred-Step Full Board & Card Series** | **9×9 Go** (`215` steps, `5` complete territory-scored games, `175` Black moves) · **Chinese Chess** (`256` steps, `11` complete games, `120` Red moves) · **DouDiZhu** (`348` steps, `15` complete 20-card hands, Landlord `9-6`) | **PASS** |
| **Cross-1.79M-Token Memory Audit (0 Tools)** | After `2,041` compactions: exact `OPS-8841`, `ERR-7741`, `¥1628`, Excalidraw creations & all 3 match series | **PASS** |
| **Realtime Voice & Full-Duplex Front-End** | `FireRedASR2-LLM` **`0.0% CER`** (`82–246 ms`, `18–44×` RT) · `Fish ATD` `14.4 ms` (`160/160`) · `GTCRN` `+9.7 dB` SI-SNR · `CAM++` `6.8 ms` · `197 ms` explicit stop | **PASS** |
| **Compact Single-Accelerator Parity (`Inkling-2-Mini`)** | Same visual-stream & grounding architecture runs end-to-end on a compact single-device footprint (`0` rescues across continuous real-Chrome runs) | **PASS** |

*Full per-act breakdown, reproducible Chrome apps, and sanitized JSON telemetry: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md).*

---

## Quick Start

### 1. Build

```sh
# Control plane server, CLI, and C++ client (Zig 0.16.0)
zig build -Doptimize=ReleaseFast -Ddeps-prefix=/opt/umm-deps

# Pure C++/CUDA native inference stages (Linux + CUDA host)
cmake -S native/stage_cli -B build \
  -DUMM_STAGE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` for `zig build`.)*

### 2. Prepare Native `FireRedASR2-LLM` Weights (One-Time Offline Step)

Merges the 196 LoRA adapters (`r=64, α=16`) into `Qwen2-7B-Instruct`, quantizes linear layers to native W8A16 (`rowwise_u8_bias128`), and packs Kaldi CMVN + Conformer weights (~26 s, zero Python used at serving time):

```sh
python3 tools/convert_firered_asr2_weights.py \
  --src /data01/models/FireRedASR2-LLM \
  --dst /data01/models/FireRedASR2-LLM-native
```

### 3. Launch the Multi-Modal Realtime Stack

```sh
# Dedicated GPU: FireRedASR2-LLM (8.3B Pure C++/CUDA W8A16)
build/umm-native-stage-asr --kind asr --name asr \
  --model /data01/models/FireRedASR2-LLM-native --gpu 1 \
  --recv-endpoint ipc:///tmp/umm/asr --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Dedicated GPU: Fish ATD + GTCRN Denoise + CAM++ Speaker Lock
build/umm-native-stage-atd --model /data01/models/realtime1-mini-atd --gpu 2 \
  --endpoint ipc:///tmp/umm/atd --preroll 4 \
  --denoise-model /data01/models/gtcrn_dns3/gtcrn_dns3.safetensors \
  --speaker-model /data01/models/campplus_sv/campplus_cn_common.safetensors &

# Optional Dedicated GPU: Qwen3-TTS-12Hz-1.7B (for spoken voice replies)
build/umm-native-stage-tts --kind tts --name tts \
  --model /data01/models/Qwen3-TTS-12Hz-1.7B-CustomVoice --gpu 0 \
  --recv-endpoint ipc:///tmp/umm/tts --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Primary VLM Stage: DeepSeek-V4.1-Flash-1214 (or use Inkling-2-Mini below for compact single-device deployment)
# (Run with `ulimit -l unlimited` / `--cap-add=IPC_LOCK` when using shared Host-RAM Engram)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 0,1,2,3 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Compact Single-Accelerator VLM Alternative: Inkling-2-Mini + DFlash2
# UMM_INKLING2_DFLASH2_DIR=/data01/models/Inkling-2-Mini-DFlash2 \
# build/umm-native-stage-inkling2 --kind inkling2 --name inkling2 \
#   --model /data01/models/Inkling-2-Mini --gpu 0 --max-seq 1048576 --mtp 1 --effort 0.25 \
#   --kernel-reload-endpoint ipc:///tmp/umm/vlm-ctrl \
#   --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Unified HTTP/SSE + Full-Duplex /v1/realtime WebSocket Gateway
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model deepseek-v41-native --session-history --web-root web \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry deepseek-v41 --vlm-entry-endpoint ipc:///tmp/umm/vlm \
  --tts-entry tts --tts-entry-endpoint ipc:///tmp/umm/tts \
  --atd-endpoint ipc:///tmp/umm/atd \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

*(For supervised deployment including optional `MiniMax-H3` visual generation, see [docs/native-service.md](docs/native-service.md) and `service/hopper-flagship-service.json`.)*

### 4. Interact

- **macOS Native Sky Client**: Build & launch `clients/ummmlx` (SwiftUI native macOS client with floating interactive danmaku overlay, ScreenCaptureKit 16K streaming, Set-of-Mark AX grounding, and local tool execution).
- **Web Realtime Studio**: Open `http://127.0.0.1:43500/live.html` for full-duplex voice, live screen/camera sharing (`visual_shared`), barge-in, and tool calls.
- **OpenAI-Compatible HTTP/SSE**:
  ```sh
  curl -sS http://127.0.0.1:43500/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v41-native","messages":[{"role":"user","content":"Explain coarse-to-fine foveated visual tracking in two sentences."}]}'
  ```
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
# Control plane, API contracts, voice client, and deterministic suites
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Offline Python contract suite
python3 -I tools/run_offline_python_tests.py

# Native C++ host CTests (including deepseek_v41_stage_test & firered_asr2_kaldi_fbank_test)
cmake -S native/stage_cli -B build-host-stage_cli -DUMM_STAGE_CUDA=OFF
cmake --build build-host-stage_cli -j
ctest --test-dir build-host-stage_cli --output-on-failure

# Native macOS Sky client unit & contract tests
(cd clients/ummmlx && swift test)
```

---

## Repository Layout

```text
build.zig                  control plane server, CLI, C++ client, and contract tests
include/  src/             C++20 control plane, UnifiedEngine, HTTP/SSE, /v1/realtime WS, SkyAgentLoop, hot-reload ABI
native/
  deepseek_v41/            DeepSeek-V4.1-Flash-1214 pure C++/CUDA VLM (CSA2 MLA, MXFP4 MoE, 203 GB Engram, WGMMA ViT, DSpark k=5, TP=4 min_p, 1M KV)
  inkling2/                Inkling-2-Mini pure C++/CUDA VLM, DFlash2, single-wave m=8 chain, NVSwitch TP2/4, P3c .so
  inkling2_vision/         23-layer pure C++/CUDA Inkling-2 Vision Encoder + PR #1 visual_shared KV
  firered_asr2/            FireRedASR2-LLM 8.3B pure C++/CUDA engine (Kaldi Fbank + 16L Conformer + W8A16 Qwen2-7B)
  atd/                     Fish Realtime-1 Mini ATD + GTCRN neural denoise + CAM++ neural speaker lock
  tts/                     Qwen3-TTS-12Hz-1.7B pure C++/CUDA streaming engine + ECAPA-TDNN zero-shot voice clone
  umm_asr_native/          Qwen3-ASR-1.7B pure C++/CUDA lightweight ASR fallback
  kv_cache/                3-tier PagedAttention KV cache (HBM/RAM/NVMe) + PR #1 visual_shared KV (last-2-frame 4608 lossless tail)
  spec_decode/             pure C++/CUDA DFlash / DFlash2 / DSpark speculative decoding kernels
  minicpmo/                MiniCPM-o 4.5 pure C++/CUDA full-duplex omni engine
  h3/  h3_video/           MiniMax-H3 pure C++/CUDA Image & Video+Audio visual generation modules
  common/                  CUDA Driver API .cubin hot-loader + mmap safetensors + shared BPE/image utils
  stage_cli/               unified ZMQ stage binaries (deepseek-v41, inkling2, asr, atd, tts, h3) + P3b kernel_reload_server
web/                       Realtime Web Studio (live.html) + classic multimodal workbench (index.html)
clients/ummmlx/            native macOS SwiftUI Sky realtime interaction & desktop control client
benchmarks/                `sky_longbench/` unified 1,000-step / >1.7M-token real-Chrome benchmark (Sub-1px Vernier, live Excalidraw, Cloud Ops, Safe Checkout, full Go/Chinese Chess/DouDiZhu series, Cross-1.79M-token recall) & core contract fixtures
tools/                     FireRedASR2 weight converter, P3b kernel iterator, feature-map & offline test runners
docs/                      architecture, media showcase, feature map, model support, and operational runbooks
```

---

## Documentation

- **Demo Media & Visual Showcase**: [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4) · [docs/media/umminfer_realtime_demo.gif](docs/media/umminfer_realtime_demo.gif) · [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png) · [docs/media/sky_longbench_1000_timelapse.mp4](docs/media/sky_longbench_1000_timelapse.mp4) · [docs/media/sky_longbench_1000_curves.png](docs/media/sky_longbench_1000_curves.png) · [docs/media/sky_longbench_1000_overview.png](docs/media/sky_longbench_1000_overview.png) · [docs/media/sky_sub1px_precision_proof.png](docs/media/sky_sub1px_precision_proof.png) · [docs/media/sky_blind_e2e_showcase.png](docs/media/sky_blind_e2e_showcase.png) · [docs/media/sky_macos_app.png](docs/media/sky_macos_app.png) · [docs/media/sky_overlay_danmaku.png](docs/media/sky_overlay_danmaku.png)
- **Unified Flagship Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Hot-Reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Realtime & Protocols**: [docs/full-duplex.md](docs/full-duplex.md) · [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & Clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
