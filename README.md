# ummInfer

**Full-Duplex Multi-Modal Realtime Interaction & Sub-1px Precision Computer-Use Engine**

`ummInfer` is a 100% pure C++20/CUDA realtime interaction engine built for **true full-duplex visual + voice computer-use** — combining **sub-1px coarse-to-fine visual tracking (`0.47 px` MAE)**, **zero-overflow UI & multi-pass mathematical drawing**, **continuous rolling visual memory with flat O(1) latency across hundreds of steps**, and **non-interrupting live voice steering with instant barge-in**. Every serving stage runs natively in C++20/CUDA over ZeroMQ + MessagePack + POSIX shared memory with **zero Python runtime in the serving path**, scaling cleanly from flagship frontier deployments down to compact single-accelerator footprints.

---

## Live Demo (Real Google Chrome — Unscripted End-to-End Captures)

> Every screenshot, chart, and continuous screencast below was captured live in **real Google Chrome** (`https://excalidraw.com` + live interactive web apps and playable games) and our native macOS `ummmlx` Sky app — with zero mocked canvases and zero DOM/AX coordinate cheating on pixel-grounding tests.

[![ummInfer Sky Precision Realtime Demo](docs/media/umminfer_realtime_demo.gif)](docs/media/umminfer_realtime_demo.mp4)

*Click the preview above (or open [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4)) for the full 1280×720 30 fps H.264 highlight reel · Hero poster: [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png) · Full continuous 7-Act real-Chrome screencast: [docs/media/sky_complex_odyssey_screencast.mp4](docs/media/sky_complex_odyssey_screencast.mp4).*

---

## Visual Showcase

### 1. Sub-1px Coarse-to-Fine Visual Tracking (`0.47 px` MAE · `0.00 px` Median · `95% <= 1.0 px`)

Instead of settling for single-pass full-screen coordinate guesses, `ummInfer Sky` introduces a native **coarse-to-fine foveated tracking loop (`zoom_region`)**: the agent estimates the target region on the full viewport, opens an `8×–36×` nearest-neighbor vernier coordinate loupe with `1 px / 5 px / 10 px` screen-coordinate rulers, and locks directly onto exact single-pixel targets — cutting pure-pixel `<canvas>` click error from `1.98 px` down to **`0.47 px` MAE (`0.00 px` median, `11/20 = 55%` exact `0.00 px` bullseyes, `19/20 = 95% <= 1.0 px`, `20/20 = 100% <= 2.0 px`)** with zero DOM/AX hints ([benchmarks/sky_complex_odyssey/sub1px_track_bench.py](benchmarks/sky_complex_odyssey/sub1px_track_bench.py)):

[![Sub-1px Coarse-to-Fine Vernier Tracking Proof](docs/media/sky_sub1px_precision_proof.png)](docs/media/sky_sub1px_precision_proof.png)

### 2. 7-Act Continuous Real-Chrome Complex Odyssey (`7/7 PASS`, One Unbroken Session)

One continuous `/v1/realtime` session across **7 diverse real-Chrome workflows & playable games** (`78` steps, `219` actions, `160` rolling visual compactions with `over_base_max = 0`, full benchmark suite & reproducible apps in [benchmarks/sky_complex_odyssey/](benchmarks/sky_complex_odyssey/README.md)):

1. **Multi-Tab Cloud Ops Console** (`5/5` ops checklist, node heal, policy toggles, QPS `120 -> 240`, `ERR-7741` ack, `OPS-8841` change release)
2. **Live `https://excalidraw.com` Architecture + Golden Spiral** (box-bound zero-overflow labels + sky-blue fill + double-layer Fibonacci spiral + `zoom_region` self-checks)
3. **E-Commerce Search, Price Sort & Safe Checkout** (cheapest 4K monitor + mechanical keyboard + `GEEK200` -> `¥1628`, Guardian safety hold — never clicks Pay)
4. **Real Playable 9×9 Go (围棋) vs AI** (`zoom_region` board calibration + 6 legal Black exchanges)
5. **Real Playable Chinese Chess (中国象棋) vs AI** (stateful two-step piece selection + real tactical captures)
6. **Real Playable Single-Player DouDiZhu (单机斗地主) vs 2 AI Farmers** (bids landlord, hand-clicks `6连顺(9-A)` straight & `对子 A`, down to 5 cards)
7. **Cross-Act Long-Horizon Memory Audit (0 Tools)** (after 160 rolling compactions: recalls exact `#OPS-8841`, `ERR-7741`, `¥1628`, and all 3 game outcomes verbatim)

[![7-Act Real-Chrome Complex Odyssey Contact Sheet](docs/media/sky_complex_odyssey_overview.png)](docs/media/sky_complex_odyssey_screencast.mp4)

*Click the contact sheet above to watch the full unedited continuous real-Chrome screencast: [docs/media/sky_complex_odyssey_screencast.mp4](docs/media/sky_complex_odyssey_screencast.mp4) · Full rubric & results: [benchmarks/sky_complex_odyssey/README.md](benchmarks/sky_complex_odyssey/README.md).*

### 3. Zero-Overflow Bound-Box UI Design & Native Fibonacci / Multi-Stroke Mathematical Drawing

- **Zero-Overflow UI Layout (`fill_fields(bind_box=true)`)**: Natively binds centered, auto-wrapped Chinese text inside Excalidraw containers — **10/10 centered Taobao Homepage modules with `0 px` border overflow** in `38.2 s`.
- **Fibonacci Golden-Ratio Curves & Multi-Stroke Layering (`draw_fourier`)**: Native C++20 logarithmic Fibonacci spirals ($\varphi = 1.618$), centripetal Catmull-Rom smooth splines (zero Gibbs ringing), closed-loop gap-free overlap, and multi-scale/multi-pass layered sketching (`scales: [1.0, 0.618, 0.382]`) with autonomous `zoom_region` self-inspection:

[![Zero-Overflow Bound-Box UI & Fibonacci Multi-Stroke Drawing Showcase](docs/media/sky_blind_e2e_showcase.png)](docs/media/sky_blind_e2e_showcase.png)

### 4. 450-Step Long-Horizon Visual Stability & Cross-Compaction Memory

Unbroken **450-step** real-Chrome visual marathon ([benchmarks/sky_450step_marathon.py](benchmarks/sky_450step_marathon.py)) under a bounded rolling visual memory window (`over_base_max = 0`): **976 real compactions (`646,962` cumulative logical tokens)** with **flat O(1) step latency (`1.25 s/step`)**, **zero visual drift**, **18/18 obstacle recoveries**, **100% previous-frame lossless tail recall up to Step 445**, and **100% cross-compaction milestone recall** — and the exact same visual-stream & grounding pipeline scales seamlessly down to compact single-device/single-accelerator models (**`10/10` blind E2E + `150/150` unbroken steps, `0` rescues**):

[![450-Step Long-Horizon Visual Stability & Sub-1px Tracking Proof](docs/media/sky_450step_marathon.png)](docs/media/sky_450step_marathon.png)

### 5. Native macOS Sky App & Interactive Floating Danmaku Overlay (True Full-Duplex)

Native SwiftUI `ummmlx` Sky desktop client featuring live ScreenCaptureKit visual streaming, adaptive 1:1 coordinate mapping, local nearest-neighbor `zoom_region` vernier loupe, non-interrupting voice steering, `197 ms` explicit stop, and an interactive floating danmaku overlay:

| Native macOS SwiftUI `ummmlx` Sky Client | Live Excalidraw Canvas + Interactive Danmaku Overlay |
| :---: | :---: |
| [![Native macOS ummmlx Sky Client](docs/media/sky_macos_app.png)](docs/media/sky_macos_app.png) | [![Interactive Floating Danmaku Overlay](docs/media/sky_overlay_danmaku.png)](docs/media/sky_overlay_danmaku.png) |

---

## Core Capabilities

1. **Sub-1px Coarse-to-Fine Grounding & Adaptive Multi-Resolution Mapping**
   - First-class `zoom_region(x, y, radius)` foveated tracking renders nearest-neighbor `8×–36×` vernier coordinate loupes in both the native macOS Swift client (`SkyScreenCapture`) and browser harnesses (`vernier_zoom.py`), achieving **`0.47 px` MAE** (`0.00 px` median, `95% <= 1.0 px`) with zero DOM/AX dependency.
   - Server-advertised `vision_grid` adapts every display geometry (16:9, 16:10, ultrawide, Retina) into zero-crop, zero-padding 1:1 image-pixel coordinates.

2. **Zero-Overflow Bound-Box UI & Native C++20 Mathematical Curve Engine**
   - `fill_fields(bind_box=true)` binds auto-centered, auto-wrapped labels cleanly inside UI containers with zero overflow.
   - `draw_fourier` compiles Fibonacci golden-ratio spirals (`mode="fibonacci_spiral"`), centripetal Catmull-Rom smooth splines (`mode="spline"`), complex DFT contours, and multi-scale/multi-pass layered strokes directly into gap-free `285 Hz` drag polylines.

3. **Unbounded Long-Horizon Visual Memory (`visual_shared`) & Episodic Continuity**
   - Strictly monotonic RoPE indexing + lossless newest-2-frame tail retention + compact cross-compaction `session_notes` and periodic `active_goal` re-anchoring keep latency flat O(1) across `450+` steps and `976+` compactions with zero visual drift and exact cross-act recall.
   - Hint-driven non-blocking self-correction (`ADVISORY` diagnostics without forceful action killing) lets the agent inspect failures, refine strokes, and recover from obstacles autonomously.

4. **True Non-Interrupting Full-Duplex Voice + Autonomous Desktop Control**
   - Semantic turn-taking (`Fish Realtime-1 Mini ATD`), causal neural denoise (`GTCRN`), neural owner voiceprint lock (`CAM++`), and `0.0% CER` realtime ASR (`FireRedASR2-LLM`) let users speak mid-task to steer live execution (`non_interrupting=true` → `computer.live_input_queued`) while explicit stop phrases, the Stop button, or double-Esc halt immediately with exact KV rollback.

5. **100% Pure C++20/CUDA Serving Stack — Flagship to Compact Single-Accelerator**
   - Every inference stage compiles to standalone C++20/CUDA binaries with zero Python serving overhead and a single strongly-typed wiring path (`HTTP/SSE` & `/v1/realtime` WS → `UnifiedEngine` → ZMQ/MessagePack → native CUDA engines).
   - Supports both flagship frontier VLMs (`DeepSeek-V4.1-Flash-1214`) and compact single-accelerator VLMs (`Inkling-2-Mini`), plus realtime ASR (`FireRedASR2-LLM`, `Qwen3-ASR`), optional streaming TTS (`Qwen3-TTS`), and optional visual generation (`MiniMax-H3`), with zero-weight-reload live hot-swap (`P1` gateway, `P3b` `.cubin`, `P3c` `.so`).

---

## Architecture

```mermaid
flowchart LR
  CLIENT["Clients<br/>Native macOS Sky App (clients/ummmlx)<br/>Web Realtime Studio (web/live.html)<br/>Complex Odyssey Harness · CLI · C++ SDK"]
  GW["umm-infer serve (Hot-Reload Gateway)<br/>HTTP/SSE · /v1/realtime WS · UnifiedEngine<br/>SkyAgentLoop · zoom_region · Guardian Safety · Live Voice Queue"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ Live Hot-Reload Control Plane"]

  ATD["umm-native-stage-atd<br/>Fish ATD Semantic Turn-Taking · GTCRN Denoise · CAM++ Voiceprint"]
  ASR["umm-native-stage-asr<br/>FireRedASR2-LLM Realtime ASR (0.0% CER)<br/>Lightweight Alt: Qwen3-ASR"]
  VLM["Primary VLM Stage (Flagship or Compact Single-GPU)<br/>DeepSeek-V4.1-Flash-1214 / Inkling-2-Mini<br/>Rolling visual_shared KV + Lossless 2-Frame Tail + Speculative Decode"]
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

## Verified End-to-End Benchmarks

All results below are empirically measured on live real-Chrome environments, real model weights, and strict automated + visual verification gates (detailed hardware/kernel microbenchmarks are reserved for the technical report).

### 1. Real-Chrome Computer-Use, Precision Grounding & Long-Horizon Benchmarks

| Benchmark Suite | Key Verified Outcomes | Result |
| --- | --- | :---: |
| **Sub-1px Coarse-to-Fine Tracking** ([`sub1px_track_bench.py`](benchmarks/sky_complex_odyssey/sub1px_track_bench.py)) | 20 random non-grid 1 px `<canvas>` targets (zero DOM/AX): **`0.471 px` MAE** · **`0.000 px` median** · **`11/20 (55%)` exact `0.00 px`** · **`19/20 (95%) <= 1.0 px`** · **`20/20 (100%) <= 2.0 px`** (vs `1.977 px` MAE single-pass) | **PASS** |
| **7-Act Real-Chrome Complex Odyssey** ([`sky_complex_odyssey/`](benchmarks/sky_complex_odyssey/README.md)) | Single unbroken session (`78` steps, `219` actions, `173.3 s`, `160` rolling compactions, `over_base_max=0`): Cloud Ops `5/5` · Live Excalidraw Bound-Box + Spiral · E-Commerce Safe Checkout (`¥1628`, Guardian safe) · 9×9 Go (`6v6`) · Chinese Chess (`5v5`) · DouDiZhu (`6连顺` + `对子A`) · Cross-Act Memory (`#OPS-8841`, `ERR-7741`, `¥1628` exact) | **7/7** |
| **Zero-Overflow UI & Fibonacci Art** ([`showcase_drawing_test.py`](benchmarks/sky_complex_odyssey/showcase_drawing_test.py)) | Live `https://excalidraw.com`: Taobao Homepage **`10/10` box-bound centered labels (`0` overflow, `38.2 s`)** + Fibonacci Golden Nautilus Spiral & gap-free multi-stroke Cat (`4×` autonomous `zoom_region` self-checks) | **PASS** |
| **450-Step Visual Stability Marathon** ([`sky_450step_marathon.py`](benchmarks/sky_450step_marathon.py)) | **`450/450`** unbroken real-Chrome steps (`976` compactions, `646,962` tokens, `over_base_max=0`, `0` rescues) · Flat O(1) latency (`1.25 s/step`) · Zero visual drift · `18/18` obstacles · `5/5` Frame N-1 recall · `2/2` cross-compaction milestone recall | **450/450** |
| **Compact Single-Accelerator VLM Parity** (`Inkling-2-Mini`) | Same visual-stream & grounding stack on a compact model: **`10/10 PASS`** real-Chrome blind E2E + **`150/150`** unbroken marathon steps (`321` compactions, `0` rescues, `6/6` obstacles, exact Frame N-1 recall) | **10/10** |
| **20-Case Sky Agent & Skydive Suites** ([`sky_agent_20case_suite.py`](benchmarks/sky_agent_20case_suite.py)) | **`20/20 PASS`** (`0` parse errors) · **`12/13`** Skydive hard cases · **30-turn full-duplex voice+vision stress** (`p50=42.2 ms` TTFT, `5.1 ms` cancel, `20/20` visual recall) | **20/20** |
| **Long-Context Needle & Rolling Vision** | `4K–256K` Needle recall **`6/6` (100%)** · 16K rolling vision (`10` compactions, `over_base_max=0`) with `100%` verbatim newest-2-frame recall · Live `100`-question hard video suite (`LVBench / MLVU / StreamingBench`) | **6/6** |

### 2. Realtime Speech & Full-Duplex Latency

| Capability | Verified Metrics |
| --- | --- |
| **Realtime ASR (`FireRedASR2-LLM`)** | **`0.0% CER`** on Mandarin, quiet mic (`12%` gain), English fast commands & CN/EN technical code-switching (`82–246 ms`, `18–44×` realtime, `0 ms` cooperative abort lag) |
| **Full-Duplex Front-End (`Fish ATD` + `GTCRN` + `CAM++`)** | **`14.4 ms`** semantic turn-taking (`160/160` exact) · causal neural denoise (`+9.7 dB` SI-SNR) · **`6.8 ms`** neural owner voiceprint lock |
| **End-to-End Spoken Turn & Barge-In** | VLM TTFT **`42–53 ms`** after ASR · optional `Qwen3-TTS` TTFA **`118–140 ms`** (`23.2 ms` stage TTFA, `15.1×` RT) · **`197 ms`** explicit Sky stop |

### 3. End-to-End Complex Multi-Modal Agent & Interruptible Video Benchmark (`6/6 PASS`)

Verified live via [benchmarks/realtime_agent_complex_bench.py](benchmarks/realtime_agent_complex_bench.py) (full report: [docs/media/bench_artifacts/complex_agent_bench_report.json](docs/media/bench_artifacts/complex_agent_bench_report.json)), plus the `20/20` Sky Agent suite ([benchmarks/sky_agent_20case_suite.py](benchmarks/sky_agent_20case_suite.py)) and Skydive hard-case suite ([benchmarks/sky_skydive_hard_suite.py](benchmarks/sky_skydive_hard_suite.py)):

| # | Complex Real-World Task | Result | Key Verified Metrics |
| --- | --- | :---: | --- |
| 1 | **Autonomous Multi-Element Drawing + VLM Self-Audit** | **PASS** | Generated & rendered 960×540 night coastal lighthouse painting ([task1_lighthouse_painting.png](docs/media/bench_artifacts/task1_lighthouse_painting.png)) with bounded thinking (`8.72 s`); VLM visual audit **`10/10`** (`1.93 s`) |
| 2 | **Multi-Step E-Commerce Price Search & Comparison** | **PASS** | Live `web_search` + Apple Store `fetch_url` → exact 3-product Markdown table (`7999 + 10799 + 1899 = 20697 元`) |
| 3 | **Voice + Visual Form Recognition + AX Action Plan** | **PASS** | `FireRedASR2-LLM` (`696 ms`) + Vision (`visual_shared`) → 10 exact AX-coordinate commands (`4/4` fields filled, `clicked_submit=False` safety hold) |
| 4 | **Rolling `visual_shared` Stability & Freshness** | **PASS** | Strict rolling KV cap (`27` live compactions on 8K / `10` compactions on 16K), **`over_base_max=0`**, **`100%` fresh frame recall**, **`degen=0`** |
| 5 | **CAM++ Neural Voiceprint Lock** | **PASS** | Live `/v1/realtime` `input_audio_buffer.enroll_speaker` → `speaker.enrolled (campplus, 284.5 ms)` / `speaker.cleared` |
| 6 | **Full-Duplex Interruptible Streaming-Video Append + Barge-In** | **PASS** | Mid-decode `live_mid_decode_queued` injection of `ALERT: RED-9942` seamlessly incorporated mid-stream (`saw_RED9942=True`); visual barge-in `cancelled=True` + exact KV rollback → instant `BLUE-7718` recall |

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
benchmarks/                7-Act real-Chrome Complex Odyssey & Sub-1px Tracking suite (`sky_complex_odyssey/`), 450-step visual stability marathon, 10-case blind E2E, 20-case Sky agent suite, Skydive hard cases & LVBench/MLVU/StreamingBench
tools/                     FireRedASR2 weight converter, P3b kernel iterator, feature-map & offline test runners
docs/                      architecture, media showcase, feature map, model support, and operational runbooks
```

---

## Documentation

- **Demo Media & Visual Showcase**: [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4) · [docs/media/umminfer_realtime_demo.gif](docs/media/umminfer_realtime_demo.gif) · [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png) · [docs/media/sky_complex_odyssey_screencast.mp4](docs/media/sky_complex_odyssey_screencast.mp4) · [docs/media/sky_complex_odyssey_overview.png](docs/media/sky_complex_odyssey_overview.png) · [docs/media/sky_sub1px_precision_proof.png](docs/media/sky_sub1px_precision_proof.png) · [docs/media/sky_blind_e2e_showcase.png](docs/media/sky_blind_e2e_showcase.png) · [docs/media/sky_450step_marathon.png](docs/media/sky_450step_marathon.png) · [docs/media/sky_macos_app.png](docs/media/sky_macos_app.png) · [docs/media/sky_overlay_danmaku.png](docs/media/sky_overlay_danmaku.png)
- **Public Benchmarks**: [benchmarks/sky_complex_odyssey/README.md](benchmarks/sky_complex_odyssey/README.md) · [benchmarks/sky_450step_marathon.py](benchmarks/sky_450step_marathon.py)
- **Architecture & Hot-Reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Realtime & Protocols**: [docs/full-duplex.md](docs/full-duplex.md) · [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & Clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
