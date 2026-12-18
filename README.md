# ummInfer

**A 100% Pure C++20/CUDA Multi-Modal Realtime Interaction Engine for NVIDIA Hopper (SM90)**

`ummInfer` is engineered from the metal up for **true full-duplex multi-modal interaction** — combining continuous screen/camera watching (16K rolling `visual_shared` KV with lossless tail retention), non-interrupting voice steering and instant barge-in, autonomous desktop control & Fourier drawing, ultra-fast streaming reasoning, and modular audio/image/video generation. Every flagship model runs in native C++20/CUDA over ZeroMQ + MessagePack + POSIX shared memory with **zero Python, PyTorch, Diffusers, vLLM, or SGLang in the serving path**.

## Live Demo (Captured on Hopper SM90 + Real Google Chrome)

> Real end-to-end captures from our live Hopper SM90 cluster driving **real Google Chrome (`https://excalidraw.com` + live interactive web apps)** and native macOS `ummmlx` Sky app: **`DeepSeek-V4.1-Flash-1214`** (`TP=4` NVSwitch + `DSpark k=5` + 203 GB Host-RAM Engram + 16K rolling `visual_shared` with monotonic `rope_offset_`, last-2-frame `4,608` lossless tail, periodic `active_goal` re-anchor & `session_notes`, **`450/450` unbroken steps across `976` compactions / `647K` tokens at `5.15 px` click MAE & `7.39 ms` prefill**) alongside **single-GPU 19.5 GB `Inkling-2-Mini`** (`1:1 vision_grid`, **`10/10` real-Chrome blind E2E** + **`150/150` marathon steps across `321` compactions**), **8.3B `FireRedASR2-LLM`** (`0.0% CER`), and **`Fish ATD` / `GTCRN` / `CAM++`**.

[![ummInfer Multi-Modal Realtime Demo](docs/media/umminfer_realtime_demo.gif)](docs/media/umminfer_realtime_demo.mp4)

*Click the preview above (or open [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4)) for the full 1280×720 30 fps H.264 showcase video. Hero poster: [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png).*

---

## Visual Showcase

### 1. Real Google Chrome Blind E2E (`10/10 PASS` on Both Flagship TP=4 & 1-GPU Small Model)

Zero mocked canvases: both **`DeepSeek-V4.1-Flash-1214` (TP=4, `1722×966`, `cell=42`)** and **single-GPU 19.5 GB `Inkling-2-Mini` (`1680×960`, `cell=40`)** pass **10/10** visually audited real-Chrome tasks via hint-driven non-blocking self-correction, Excalidraw safe open-canvas bounds, C++20 `draw_fourier`, and atomic multi-label `fill_fields`:

[![Real Google Chrome Blind E2E Showcase](docs/media/sky_blind_e2e_showcase.png)](docs/media/sky_blind_e2e_showcase.png)

### 2. 450-Step Real-Chrome Ultra-Long-Horizon Visual Stability & Memory Proof

Unbroken 450-step continuous marathon ([benchmarks/sky_450step_marathon.py](benchmarks/sky_450step_marathon.py)) under strict 16K rolling `visual_shared` KV (`over_base_max = 0`): **976 real compactions (`646,962` cumulative tokens)** with **O(1) flat latency (`1,252 → 1,248 → 1,249 ms/step`, `7.32–7.47 ms` prefill)**, **zero visual drift (`4.46 → 5.81 → 5.18 px` non-grid `<canvas>` MAE)**, **18/18 planted obstacle recoveries**, **`5/5 = 100%` Frame N-1 lossless tail recall up to Step 445**, and **`2/2 = 100%` cross-compaction milestone recall** via `session_notes` — plus **`150/150` unbroken steps (`321` compactions, `0` rescues, `10.9–16.2 px` MAE)** on single-GPU 19.5 GB `Inkling-2-Mini`:

[![450-Step Real-Chrome Ultra-Long-Horizon Visual Stability & Memory Proof](docs/media/sky_450step_marathon.png)](docs/media/sky_450step_marathon.png)

### 3. Native macOS Sky App & Floating Danmaku Overlay (True Full-Duplex Execution)

Native SwiftUI `ummmlx` Sky client with live 16K ScreenCaptureKit streaming, adaptive `vision_grid` 1:1 coordinate mapping, non-interrupting voice steering, `197 ms` explicit stop, and interactive floating danmaku overlay:

| Native macOS SwiftUI `ummmlx` Sky Client | Live Excalidraw Canvas + Interactive Danmaku Overlay |
| :---: | :---: |
| [![Native macOS ummmlx Sky Client](docs/media/sky_macos_app.png)](docs/media/sky_macos_app.png) | [![Interactive Floating Danmaku Overlay](docs/media/sky_overlay_danmaku.png)](docs/media/sky_overlay_danmaku.png) |

---

## Core Advantages

1. **100% Pure C++20/CUDA Serving Stack — Zero Python Runtime Overhead**
   - Every flagship inference stage (`DeepSeek-V4.1-Flash-1214`, `Inkling-2-Mini` + `DFlash2`, `FireRedASR2-LLM` 8.3B, `Fish ATD` + `GTCRN` + `CAM++`, `Qwen3-TTS-12Hz-1.7B`, `MiniMax-H3` Image/Video, `Qwen3-ASR-1.7B`) compiles to standalone C++20/CUDA binaries targeting Hopper SM90 (`-arch=sm_90`).
   - Single strongly-typed wiring path across every boundary: HTTP/SSE & `/v1/realtime` WebSocket → `UnifiedEngine` → ZMQ/MessagePack Stage Protocol → CUDA Graphs & SM90 kernels.

2. **Flagship `DeepSeek-V4.1-Flash-1214` Pure C++/CUDA Engine (`native/deepseek_v41`)**
   - Full 510 GB architecture implemented natively in C++20/CUDA: **40-layer CSA2 Sparse MLA** + **128-expert Top-8 native MXFP4 MoE** (2-group register ping-pong, 0 spills) + **203 GB `mlock` Host-RAM Engram** with AVX-512BW dequant (`0.056 ms` CPU-overlapped) + **32-layer SM90 WGMMA Vision ViT/Aligner** (`19.5 ms` @ 640×360, `75.0 ms` @ 1280×720) + **3-layer `DSpark` `k=5` Markov speculative decoding**.
   - **Zero-NCCL 16B `uint4` 3-Buffer Lamport NVSwitch `TP=4`** + **Single Full-Model CUDA Graph** (`L1..L39 + 8×Indexer + LM Head + Verify` in 2 launches/step) + **True 1M (`1,048,576`) GPU-Resident Context** with Partial-LCP prefix reuse (`4K–256K` Needle `6/6 = 100%`, `256K` hit TTFT **`165.1 ms`**).
   - **16K Rolling `visual_shared` with Zero Blindness & Zero Tail Garbling**: Strictly monotonic even `rope_offset_` prevents post-compaction RoPE inversion across `10+` compactions (`over_base_max = 0`), hard `min_recent_visual_chunks=2` (`4,608`-token lossless tail) preserves the newest two full frames verbatim, and 2-pass cross-GPU NVSwitch **`min_p=0.05`** truncation in `tp_sample_logits_kernel` eliminates 129K-vocab long-tail sampling noise (`0/64` tail garbles) at zero cost on greedy steps.

3. **`1,048.5 tok/s` Single-Stream Decode @ 1M Tiered KV (`Inkling-2-Mini` + `DFlash2`, `native/inkling2`)**
   - Pure C++/CUDA **Zero-NCCL NVSwitch Lamport `TP=4`** with native **`DFlash2`** (`block_size=8`, 5-layer drafter) speculative decoding (**`29.2 GiB`/GPU** with full **1,048,576-token** BF16 paged KV pool + 3-tier L1 HBM / L2 Host RAM / L3 NVMe offload with **`2.03 ms`** L2→L1 DMA reload, 100% lossless).
   - Hand-tuned Hopper SM90 kernels: **Single-Wave 32-row/CTA 12-warp W8A16 QKV & Wo GEMM**, **Warp-per-Token `attention_splitkv_m8`**, **Fused Full-Attention KV Write**, **Register-Direct TensorCore NVFP4 & MXFP8 MoE (`Union128`)**, **0 µs Co-Resident CTA slab staging**, and an unbroken **5-Stage Hopper PDL (`griddepcontrol`)** pipeline.

4. **8.3B SOTA Pure C++/CUDA Realtime ASR (`FireRedASR2-LLM`) & True Non-Interrupting Full-Duplex Sky**
   - Full pure C++20/CUDA implementation of **`FireRedTeam/FireRedASR2-LLM`** (`native/firered_asr2`): Kaldi 80-dim log-Mel Fbank + CMVN → Conv2dSubsampling → 16-layer RelPos Conformer Encoder → 2× Adapter → Merged-LoRA (`r=64, α=16`) `Qwen2-7B-Instruct` SM90 W8A16 decoder (**`10.1 GiB`** VRAM, **`2.02 s`** load, **`0.0% CER`** on Mandarin/English/quiet mic/code-switching in **`82–246 ms`**, `0 ms` cooperative abort lag).
   - **True Full-Duplex Voice + Autonomous Desktop Control**: `Fish Realtime-1 Mini ATD` (`14.4 ms/step`) + `GTCRN` neural denoise + `CAM++` owner voiceprint lock (`6.8 ms`) feed clean 16 kHz audio into `FireRedASR2-LLM`. Speaking during active Sky tasks queues live steering via `speech_started(non_interrupting=true)` → `computer.live_input_queued` without aborting in-progress actions; explicit stop phrases, the Stop button, or double-Esc halt immediately with exact GPU KV rollback (`save_rollback_tail` / `rollback_live_kv_to`).
   - **Adaptive Thinking + Native macOS Desktop Grounding (`clients/ummmlx`)**: Routine actions stay at `thinking=0` (`7.22 ms` prefill / `631.6 tok/s`), while complex drawing/recovery turns automatically elevate to bounded `192`-token compact thinking (`SkyThinkingCardView` 1-line collapsed capsule), backed by Set-of-Mark `[1]..[N]` AX grounding, C++20 complex-DFT `draw_fourier`, `285 Hz` stroke execution, stroke-fingerprint anti-repeat guard, and `CGEventTap` human-priority safety.

5. **Modular Pure C++/CUDA Visual Generation & 4-Layer Live Hot-Reload**
   - Optional co-resident **`MiniMax-H3`** (`native/h3` + `native/h3_video`) adds ultra-fast visual generation (`0.43 s` 1024×1024 image, `1.33 s` video + 32 kHz stereo audio, native I2I edit & first-frame I2V).
   - **Zero-Weight-Reload Iteration**: P1 gateway hot-swap (`361 ms`), P3b CUDA `.cubin` kernel live-swap (`0.79–1.98 ms`), and P3c C++ `.so` engine logic hot-swap (`0.12–0.175 ms`) with `0 MiB` GPU weight reload.

---

## Architecture

```mermaid
flowchart LR
  CLIENT["Clients<br/>Native macOS Sky App (clients/ummmlx)<br/>Web Realtime Studio (web/live.html)<br/>CLI · C++ SDK · OpenAI API"]
  GW["umm-infer serve (P1 Hot-Reload: 361 ms)<br/>HTTP/SSE · /v1/realtime WS · UnifiedEngine<br/>SkyAgentLoop · Guardian Safety · Live Voice Queue"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ P3b .cubin / P3c .so Control Plane"]

  ATD["umm-native-stage-atd (10.7 GiB)<br/>Fish ATD (14.4 ms) · GTCRN Denoise · CAM++ SV"]
  ASR["umm-native-stage-asr (10.1 GiB)<br/>FireRedASR2-LLM 8.3B W8A16 (0.0% CER)<br/>Fallback: Qwen3-ASR-1.7B"]
  VLM["umm-native-stage-deepseek-v41 (TP=4 SM90)<br/>DeepSeek-V4.1-Flash-1214 · DSpark k=5 · 203 GB Engram<br/>1M KV + 16K visual_shared (rope_offset_ + 4608 Tail)"]
  VLM2["Alt Flagship VLM: umm-native-stage-inkling2 (TP=4)<br/>Inkling-2-Mini + DFlash2 (1,048.5 tok/s · 1M Tiered KV)"]
  TTS["Optional: umm-native-stage-tts (6.3 GiB)<br/>Qwen3-TTS-12Hz-1.7B (TTFA 23.2 ms · 15.1× RT)"]
  H3["Optional: umm-native-stage-h3-unified<br/>MiniMax-H3 Image (0.43 s) + Video/Audio (1.33 s)"]

  CLIENT --> GW --> ZMQ
  ZMQ --> ATD
  ZMQ --> ASR
  ZMQ --> VLM
  ZMQ -. alt VLM .-> VLM2
  ZMQ -. optional .-> TTS
  ZMQ -. optional .-> H3
```

---

## Verified Hopper SM90 Benchmarks

All numbers below are empirically measured on live NVIDIA Hopper (SM90) multi-GPU hardware with real model weights and strict lossless/parity gates.

### 1. Flagship VLM: `DeepSeek-V4.1-Flash-1214` (TP=4 Hopper SM90 NVSwitch + `DSpark k=5` + 203 GB Host Engram)

| Workload / Verification Gate | Key Verified SM90 Metrics | Result |
| --- | --- | :---: |
| **30-Turn Full-Duplex Vision + Voice Stress** | **TTFT `p50=42.2 ms` / `p90=43.0 ms` / `max=43.2 ms`** · Decode **`p50=652.2` / peak `763.3 tok/s`** · Cancel `5.1 ms` · Visual Recall `20/20` | **PASS** |
| **Sky Reflex Desktop Control (`thinking=0`)** | Incremental visual prefill **`7.22 ms`** · Sustained decode **`613–631.6 tok/s`** · Multi-step scroll `4.08 s` | **PASS** |
| **3-Pass Autonomous Fourier Drawing (`W150.3`)** | Adaptive `192`-tok thinking · **`8.27 s`** end-to-end (259 segs: head/hat/eyes/bill/collar/bow) · **`448–475 tok/s`** · `7.33–7.36 ms` prefill · `parse_errs=0` | **PASS** |
| **Real-Chrome 10-Case Blind E2E (`DeepSeek-V4.1` TP=4)** | **`10 / 10 PASS`** (visually audited): live Excalidraw Taobao/WeChat/Cat/Arch/Mid-task Heart, Form Guardian, Scroll, Live Web Docs, VQA, `197 ms` Stop | **10/10** |
| **450-Step Real-Chrome Visual Marathon (`DeepSeek-V4.1`)** | **`450 / 450`** in `631.6 s` · **`976` compactions** (`rope_off=646,962`, `over_base_max=0`) · **MAE `4.46 → 5.81 → 5.18 px`** · `7.32–7.47 ms` prefill · **`18/18`** obstacles · **`5/5`** Frame N-1 tail recall · **`2/2`** episodic milestone recall (`session_notes`) | **450/450** |
| **Small 1-GPU VLM (`Inkling-2-Mini`, 19.5 GB) Blind & Long** | **`10 / 10 PASS`** Real-Chrome Blind E2E (`cell=40`, `1680×960`) + **`150 / 150`** marathon steps (`321` compactions, `over_base_max=0`, `0` rescues, MAE `10.9–16.2 px`, `6/6` obstacles, Frame N-1 `CYAN-8314` exact) | **10/10** |
| **20-Case Sky Agent Regression Suite** | **`20 / 20 PASS`** in `135.2 s` · Median **`470.4 tok/s`** · P90 **`563.6 tok/s`** · Peak **`627.2 tok/s`** · `parse_errs=0` | **20/20** |
| **16K Rolling Compaction Vision Proof (`W150.2`)** | 25 frames → **10 real compactions** (`rope_off=5,194`, `over_base_max=0`) · 100% verbatim 2-frame tail recall (`ORBIT-8492` + `NOVA-3175`) · `7.36 ms` prefill · `510.6 tok/s` | **PASS** |
| **Long-Horizon Live 16K Session Continuity** | **131 turns / 255K+ cumulative tokens** sustained under strict 16K rolling window (`over_base_max=0`) + 35-step autonomous marathon (`sd16`) | **PASS** |
| **1M GPU-Resident Context & Partial-LCP** | `4K–256K` Needle recall **`6 / 6` (100%)** · Partial-LCP TTFT `96.0 ms` (4K, `18.2×`) → **`165.1 ms`** (256K, `798.1×`) | **6/6** |
| **TP=4 Cross-GPU `min_p=0.05` Sampling (`W150.3`)** | `0 / 64` 129K-vocab long-tail garbles under `T>0` · `0 µs` overhead on greedy decode · `33/33` SM90 kernel parity tests | **33/33** |

### 2. Ultra-Fast Loop VLM: `Inkling-2-Mini` + `DFlash2` (TP=4 Hopper SM90 NVSwitch @ 1M Context, `temperature=0.0`, 100% Lossless)

| Workload (256 Output Tokens) | Prefill | Decode Time | Speculative Rounds / Acc | Sustained Decode Speed |
| --- | ---: | ---: | ---: | ---: |
| **`SUFFIX_REP`** (Structured Repetition) | `80.6 ms` | `229.9 ms` | `38 rounds / 204 acc` | **`1,048.52 tok/s`** |
| **`CPP_ALGO`** (C++20 Templates & Sorting) | `71.1 ms` | `265.0 ms` | `40 rounds / 222 acc` | **`962.42 tok/s`** |
| **`CODE_EDIT`** (Python Refactor + Pytest) | `173.2 ms` | `329.1 ms` | `47 rounds / 208 acc` | **`774.86 tok/s`** |
| **`JSON_15`** (Structured 15-Object JSON) | `71.2 ms` | `346.8 ms` | `52 rounds / 203 acc` | **`735.29 tok/s`** |
| **`MATH_SOLVE`** (Multi-Step Word Problem) | `91.8 ms` | `367.3 ms` | `55 rounds / 200 acc` | **`694.29 tok/s`** |

- **VRAM footprint**: **`29.2 GiB` / GPU** across TP=4 Hopper SM90 (weights + `DFlash2` drafter + 1M paged KV pool).
- **L2→L1 Tiered KV Offload Reload**: **`2.03 ms`** DMA restore, 100% lossless prefix recall.
- **Continuous Screen Vision (`visual_shared`)**: **`11.36–11.42 ms/frame`** (960×540 JPEG), **`0.07–0.76 ms`** rolling KV compaction.

### 3. Realtime ASR: `FireRedASR2-LLM` (8.3B Pure C++/CUDA W8A16 on Dedicated Hopper SM90 GPU)

| Test Case | Audio Length | Latency | RTF (Speedup vs RT) | Accuracy |
| --- | ---: | ---: | ---: | --- |
| **Mandarin Technical Command** (`CN_TECH`) | `7.0 s` | **`246 ms`** | `0.035` (`28.5×` RT) | **`0.0% CER`** (exact) |
| **Quiet Mic Mandarin (`12%` gain)** (`CN_QUIET`) | `6.7 s` | **`152 ms`** | `0.023` (`44.1×` RT) | **`0.0% CER`** (exact) |
| **English Fast Command** (`EN_FAST`) | `5.9 s` | **`134 ms`** | `0.023` (`44.0×` RT) | **`0.0% WER`** (exact) |
| **Short Interruption / Barge-In** (`CN_SHORT`) | `1.5 s` | **`82 ms`** | `0.055` (`18.3×` RT) | **`0.0% CER`** (exact) |
| **CN+EN Technical Code-Switching** (`CODE_SW`) | `7.5 s` | **`215 ms`** | `0.029` (`34.9×` RT) | Hopper / SM90 / FP8 / kernel exact |

- **Live `/v1/realtime` Spoken Turn Latency** (WebSocket with `Fish ATD` + `GTCRN` + `FireRedASR2-LLM` + VLM + `Qwen3-TTS`):
  - **VLM TTFT after ASR**: **`42–53 ms`**
  - **TTS TTFA (First Spoken Audio Packet) after ASR**: **`118–140 ms`**
  - **Cooperative Barge-In Abort**: **`0 ms`** detection-to-exit delay (`boundary="decode_step"` / `"after_encoder"`).

### 4. Complete Flagship Model Matrix

| Role | Flagship Model | Native Backend | Footprint (Hopper SM90) | Verified SM90 Performance |
| --- | --- | --- | --- | --- |
| **Flagship Brain (VLM)** | **DeepSeek-V4.1-Flash-1214** | `native/deepseek_v41` + `native/kv_cache` | TP=4 (`~76 GiB ×4` @ 1M KV) + `203 GB` Host RAM Engram | **`631.6 tok/s`** Sky reflex (`763.3` peak) · **`42.2 ms`** p50 TTFT · 16K lossless vision · `20/20` Sky Agent |
| **Ultra-Fast Loop VLM** | **Inkling-2-Mini + DFlash2** | `native/inkling2` + `native/inkling2_vision` + `native/kv_cache` | TP=4 (`29.2 GiB ×4` @ 1M KV) | **`1,048.5 tok/s`** peak · **`962.4 tok/s`** C++20 · 1M Tiered KV · **`11.4 ms/f`** `visual_shared` |
| **Realtime ASR (8.3B)** | **FireRedASR2-LLM** | `native/firered_asr2` | Single GPU (`10.1 GiB`) | **`0.0% CER`** CN/EN/quiet · **`82–246 ms`** (`28–44×` RT) · `2.02 s` load |
| **Full-Duplex Front-End** | **Fish ATD + GTCRN + CAM++** | `native/atd` | Single GPU (`10.7 GiB`) | **`14.4 ms`** semantic turn-taking · neural denoise · `6.8 ms` speaker lock |
| **Realtime TTS** | **Qwen3-TTS-12Hz-1.7B** | `native/tts` | Single GPU (`6.3 GiB`) | **TTFA `23.2 ms`** · **RTF `0.066`** (**`15.1×` RT**) · zero-shot voice cloning |
| **Lightweight ASR Fallback** | **Qwen3-ASR-1.7B** | `native/umm_asr_native` | Single GPU (`5.1 GiB`) | **`855.3 tok/s`** · `20–36 ms` total · P3b `.cubin` `1.44 ms` |
| **Full-Duplex Omni (Alt)** | **MiniCPM-o 4.5** | `native/minicpmo` | Single GPU (`~24.6 GiB`) | `Qwen3-8B` `121 tok/s` · Whisper `330–480×` RT · SigLIP2 `47 FPS` · CosyVoice2 `12×` RT |
| **Visual Gen (Optional)** | **MiniMax-H3 (Image + Video)** | `native/h3` + `native/h3_video` | Co-resident `h3-unified` | **`0.43 s`** 1024² Image (TP=4) · **`1.33 s`** Video + 32 kHz Audio · native I2I & I2V |

### 5. End-to-End Complex Multi-Modal Agent & Interruptible Video Benchmark (`6/6 PASS`)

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

# Pure C++/CUDA flagship stages (Linux + Hopper SM90 CUDA host)
cmake -S native/stage_cli -B build \
  -DUMM_STAGE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` for `zig build`.)*

### 2. Prepare Native `FireRedASR2-LLM` Weights (One-Time Offline Step)

Merges the 196 LoRA adapters (`r=64, α=16`) into `Qwen2-7B-Instruct`, quantizes linear layers to Hopper SM90 W8A16 (`rowwise_u8_bias128`), and packs Kaldi CMVN + Conformer weights (~26 s, zero Python used at serving time):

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

# Flagship VLM (TP=4 NVSwitch SM90): DeepSeek-V4.1-Flash-1214 + DSpark k=5 + 203 GB Engram + 1M KV
# (Run with `ulimit -l unlimited` / `--cap-add=IPC_LOCK` to mlock the shared Host-RAM Engram table)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 3,4,5,6 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Alternative Flagship VLM (TP=4 NVSwitch SM90): Inkling-2-Mini + DFlash2 + 1M Tiered KV
# UMM_INKLING2_DFLASH2_DIR=/data01/models/Inkling-2-Mini-DFlash2 \
# build/umm-native-stage-inkling2 --kind inkling2 --name inkling2 \
#   --model /data01/models/Inkling-2-Mini --tp-gpus 3,4,5,6 --max-seq 1048576 --mtp 1 --effort 0.25 \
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
    -d '{"model":"deepseek-v41-native","messages":[{"role":"user","content":"Explain Hopper PDL in two sentences."}]}'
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
benchmarks/                10-case real-Chrome blind E2E, 450-step visual stability marathon, 20-case Sky agent suite, Skydive hard cases & LVBench/MLVU/StreamingBench
tools/                     FireRedASR2 weight converter, P3b kernel iterator, feature-map & offline test runners
docs/                      architecture, media showcase, feature map, model support, and operational runbooks
```

---

## Documentation

- **Demo Media & Visual Showcase**: [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4) · [docs/media/umminfer_realtime_demo.gif](docs/media/umminfer_realtime_demo.gif) · [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png) · [docs/media/sky_blind_e2e_showcase.png](docs/media/sky_blind_e2e_showcase.png) · [docs/media/sky_450step_marathon.png](docs/media/sky_450step_marathon.png) · [docs/media/sky_macos_app.png](docs/media/sky_macos_app.png) · [docs/media/sky_overlay_danmaku.png](docs/media/sky_overlay_danmaku.png)
- **Architecture & Hot-Reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Realtime & Protocols**: [docs/full-duplex.md](docs/full-duplex.md) · [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & Clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
