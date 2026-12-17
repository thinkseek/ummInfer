# ummInfer

**A 100% Pure C++20/CUDA Multi-Modal Realtime Interaction Engine for NVIDIA Hopper (SM90)**

`ummInfer` is engineered from the metal up for **real-time multi-modal interaction** — whether full-duplex voice conversation with instant barge-in, continuous screen/camera watching (`visual_shared` KV), autonomous tool calling & computer use, ultra-fast streaming code/reasoning, or interleaved audio/image/video output. Every flagship model runs in native C++/CUDA over ZeroMQ + MessagePack + POSIX shared memory with **zero Python, PyTorch, Diffusers, vLLM, or SGLang in the serving path**.

## Live Demo (Captured on 7× Hopper H20)

> Real end-to-end capture from our live 7× H20 cluster: **8.3B `FireRedASR2-LLM` voice input (0.0% CER, 131 ms)** + **continuous screen streaming (`visual_shared` KV, 11.4 ms/frame)** + **`Inkling-2-Mini` + `DFlash2` (`1,048.5 tok/s` peak @ 1M context)** + **`Qwen3-TTS-12Hz-1.7B` live voice reply**.

[![ummInfer Multi-Modal Realtime Demo](docs/media/umminfer_realtime_demo.gif)](docs/media/umminfer_realtime_demo.mp4)

*Click the preview above (or open [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4)) for the full 1280×720 H.264/AAC video with live captured voice audio. Hero poster: [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png).*

---

## Core Advantages

1. **100% Pure C++/CUDA Serving Stack — Zero Python Runtime Overhead**
   - Every inference stage (`Inkling-2-Mini` + `DFlash2`, `FireRedASR2-LLM` 8.3B, `Fish ATD` + `GTCRN` + `CAM++`, `Qwen3-TTS-12Hz-1.7B`, `MiniMax-H3` Image/Video, `Qwen3-ASR-1.7B`) compiles to standalone C++20/CUDA binaries targeting Hopper SM90 (`-arch=sm_90`).
   - Single strongly-typed wiring path from HTTP/SSE & `/v1/realtime` WebSocket → `UnifiedEngine` → ZMQ/MessagePack Stage Protocol → CUDA Graphs & SM90 kernels.

2. **1,048.5 tok/s Single-Stream Decode @ 1M Context (`Inkling-2-Mini` + `DFlash2`)**
   - Pure C++/CUDA **Zero-NCCL NVSwitch Lamport `TP=4`** with native **`DFlash2`** (`block_size=8`, 5-layer drafter) speculative decoding on 4× H20 (**`29.2 GiB`/GPU** with full **1,048,576-token** BF16 paged KV pool + 3-tier L1 HBM / L2 Host RAM / L3 NVMe offload with **`2.03 ms`** L2→L1 DMA reload, 100% lossless).
   - Hand-tuned Hopper SM90 kernels: **Single-Wave 32-row/CTA 12-warp W8A16 QKV & Wo GEMM** (`75` / `72` CTAs on 78 SMs), **Warp-per-Token `attention_splitkv_m8`**, **Fused Full-Attention KV Write**, **Register-Direct TensorCore NVFP4 & MXFP8 MoE (`Union128`)**, **0 µs Co-Resident CTA #128 slab staging**, and an unbroken **5-Stage Hopper PDL (`griddepcontrol`)** pipeline.

3. **8.3B SOTA Pure C++/CUDA Realtime ASR (`FireRedASR2-LLM`, `native/firered_asr2`)**
   - Full pure C++20/CUDA implementation of **`FireRedTeam/FireRedASR2-LLM`**: Kaldi 80-dim log-Mel Fbank + CMVN → Conv2dSubsampling → 16-layer RelPos Conformer Encoder (cuBLAS BF16 TensorCore + analytic `_rel_shift`) → 2× Adapter → Merged-LoRA (`r=64, α=16`) `Qwen2-7B-Instruct` Hopper SM90 W8A16 decoder.
   - Fits on one dedicated GPU (**`10.1 GiB` VRAM**, **`2.02 s`** load), delivering **`0.0% CER`** on Mandarin, English, quiet mic (`12%` gain), and CN/EN technical code-switching in **`82–246 ms`** (28–44× faster than real-time) with per-step cooperative barge-in cancellation (`0 ms` abort lag).

4. **Full-Duplex Interruptible Streaming Vision + Voice Interaction (8K Rolling Visual Window + Bounded Thinking)**
   - **8K (`8192`) Rolling `visual_shared` Window + Interruptible Mid-Decode Video Append (`visual_live_append`)**: Continuous 1024px screen watching with 8×4 tile-aware perceptual change detection & active app/window tracking (zero idle frame pileup!), `recent_window=2048` + `nonvis_scale=1.0` so the newest frames stay 100% lossless while stale screenshots compact cleanly at `8,192` tokens (`over_base_max=0`). Live frames arriving **mid-generation** queue lock-free through `InklingControlServer` (`< 1 ms`, never blocking decode) and inject directly onto live GPU KV at the very next ~8 ms decode block.
   - **Fast Bounded Thinking (`--effort 0.25`) + Reliable macOS Desktop Control**: `Inkling-2-Mini` runs concise bounded reasoning (`14–60` thinking tokens on real-time Sky turns, zero-empty-reply forced answer continuation) paired with atomic clipboard `Cmd+V` Unicode/Chinese/IME typing (with pasteboard backup/restore), automatic `ummmlx` step-aside on behind-window clicks, Chinese/English macOS app-alias resolution, and server-side duplicate-action loop guard.
   - **Full-Duplex Audio Front-End (`native/atd`)**: `Fish Realtime-1 Mini ATD` (`14.4 ms/step` semantic turn-taking & barge-in) + `CAM++` neural speaker lock (guided 5s enrollment + `AVCaptureSession` 16 kHz HPF capture + server utterance normalization) feeding clean 16 kHz PCM16 directly into 8.3B `FireRedASR2-LLM` — zero TTS overhead in default Sky Live mode.

5. **Modular Pure C++/CUDA Visual Generation & 4-Layer Live Hot-Reload**
   - Optional co-resident **`MiniMax-H3`** (`native/h3` + `native/h3_video`) provides ultra-fast visual generation (`0.43 s` 1024×1024 image, `1.33 s` video + 32 kHz stereo audio, native I2I edit & first-frame I2V) when an interaction needs generated media.
   - **Zero-Weight-Reload Iteration**: P1 gateway hot-swap (`361 ms`), P3b CUDA `.cubin` kernel live-swap (`0.79–1.98 ms`), and P3c C++ `.so` engine logic hot-swap (`0.12–0.175 ms`) with `0 MiB` GPU weight reload.

---

## Architecture

```mermaid
flowchart LR
  CLIENT["Clients<br/>Web Realtime Studio (web/live.html)<br/>macOS Native App (clients/ummmlx)<br/>CLI · C++ SDK · OpenAI API"]
  GW["umm-infer serve (P1 Hot-Reload: 361 ms)<br/>HTTP/SSE · /v1/realtime WS · UnifiedEngine<br/>Barge-In · Session History · Tool Dispatch"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ P3b .cubin / P3c .so Control Plane"]

  ATD["umm-native-stage-atd (GPU 2 · 10.7 GiB)<br/>Fish ATD (14.4 ms) · GTCRN Denoise · CAM++ SV"]
  ASR["umm-native-stage-asr (GPU 1 · 10.1 GiB)<br/>FireRedASR2-LLM 8.3B W8A16 (0.0% CER)<br/>Fallback: Qwen3-ASR-1.7B"]
  VLM["umm-native-stage-inkling2 (GPUs 3–6 · 29.2 GiB ×4)<br/>Inkling-2-Mini TP=4 + DFlash2 (1,048.5 tok/s)<br/>1M Tiered KV (L1/L2/L3) + visual_shared (11.4 ms/f)"]
  TTS["umm-native-stage-tts (GPU 0 · 6.3 GiB)<br/>Qwen3-TTS-12Hz-1.7B (TTFA 23.2 ms · 15.1× RT)"]
  H3["Optional: umm-native-stage-h3-unified<br/>MiniMax-H3 Image (0.43 s) + Video/Audio (1.33 s)"]

  CLIENT --> GW --> ZMQ
  ZMQ --> ATD
  ZMQ --> ASR
  ZMQ --> VLM
  ZMQ --> TTS
  ZMQ -. optional .-> H3
```

---

## Verified Hopper SM90 Benchmarks

All numbers below are empirically measured on live NVIDIA H20 (SM90) hardware with real model weights and strict lossless/parity gates.

### 1. Primary Brain: `Inkling-2-Mini` + `DFlash2` (4× H20 NVSwitch TP=4 @ 1M Context, `temperature=0.0`, 100% Lossless)

| Workload (256 Output Tokens) | Prefill | Decode Time | Speculative Rounds / Acc | Sustained Decode Speed |
| --- | ---: | ---: | ---: | ---: |
| **`SUFFIX_REP`** (Structured Repetition) | `80.6 ms` | `229.9 ms` | `38 rounds / 204 acc` | **`1,048.52 tok/s`** |
| **`CPP_ALGO`** (C++20 Templates & Sorting) | `71.1 ms` | `265.0 ms` | `40 rounds / 222 acc` | **`962.42 tok/s`** |
| **`CODE_EDIT`** (Python Refactor + Pytest) | `173.2 ms` | `329.1 ms` | `47 rounds / 208 acc` | **`774.86 tok/s`** |
| **`JSON_15`** (Structured 15-Object JSON) | `71.2 ms` | `346.8 ms` | `52 rounds / 203 acc` | **`735.29 tok/s`** |
| **`MATH_SOLVE`** (Multi-Step Word Problem) | `91.8 ms` | `367.3 ms` | `55 rounds / 200 acc` | **`694.29 tok/s`** |

- **VRAM footprint**: **`29.2 GiB` / GPU** across 4× H20 (including weights + `DFlash2` drafter + 1M paged KV pool).
- **L2→L1 Tiered KV Offload Reload**: **`2.03 ms`** DMA restore, 100% lossless prefix recall.
- **Continuous Screen Vision (`visual_shared`)**: **`11.36–11.42 ms/frame`** (960×540 JPEG), **`0.07–0.76 ms`** rolling KV compaction.

### 2. Realtime ASR: `FireRedASR2-LLM` (8.3B Pure C++/CUDA W8A16 on Dedicated GPU 1)

| Test Case | Audio Length | Latency | RTF (Speedup vs RT) | Accuracy |
| --- | ---: | ---: | ---: | --- |
| **Mandarin Technical Command** (`CN_TECH`) | `7.0 s` | **`246 ms`** | `0.035` (`28.5×` RT) | **`0.0% CER`** (exact) |
| **Quiet Mic Mandarin (`12%` gain)** (`CN_QUIET`) | `6.7 s` | **`152 ms`** | `0.023` (`44.1×` RT) | **`0.0% CER`** (exact) |
| **English Fast Command** (`EN_FAST`) | `5.9 s` | **`134 ms`** | `0.023` (`44.0×` RT) | **`0.0% WER`** (exact) |
| **Short Interruption / Barge-In** (`CN_SHORT`) | `1.5 s` | **`82 ms`** | `0.055` (`18.3×` RT) | **`0.0% CER`** (exact) |
| **CN+EN Technical Code-Switching** (`CODE_SW`) | `7.5 s` | **`215 ms`** | `0.029` (`34.9×` RT) | Hopper / SM90 / FP8 / kernel exact |

- **Live `/v1/realtime` End-to-End Turn Latency** (over WebSocket with `Fish ATD` + `GTCRN` + `FireRedASR2-LLM` + `Inkling-2-Mini` + `Qwen3-TTS`):
  - **VLM TTFT after ASR**: **`51–53 ms`**
  - **TTS TTFA (First Spoken Audio Packet) after ASR**: **`118–140 ms`**
  - **Cooperative Barge-In Abort**: **`0 ms`** detection-to-exit delay (`boundary="decode_step"` / `"after_encoder"`).

### 3. Complete Flagship Model Matrix

| Role | Flagship Model | Native Backend | Live Footprint (7× H20) | Verified SM90 Performance |
| --- | --- | --- | --- | --- |
| **Primary Brain (VLM)** | **Inkling-2-Mini + DFlash2** | `native/inkling2` + `native/inkling2_vision` + `native/kv_cache` | GPUs 3–6 (`29.2 GiB ×4`) | **`1,048.5 tok/s`** peak · **`962.4 tok/s`** C++20 · 1M KV · **`11.4 ms/f`** `visual_shared` |
| **Realtime ASR (8.3B)** | **FireRedASR2-LLM** | `native/firered_asr2` | GPU 1 (`10.1 GiB`) | **`0.0% CER`** CN/EN/quiet · **`82–246 ms`** (`28–44×` RT) · `2.02 s` load |
| **Full-Duplex Front-End** | **Fish ATD + GTCRN + CAM++** | `native/atd` | GPU 2 (`10.7 GiB`) | **`14.4 ms`** semantic turn-taking · neural denoise · speaker lock |
| **Realtime TTS** | **Qwen3-TTS-12Hz-1.7B** | `native/tts` | GPU 0 (`6.3 GiB`) | **TTFA `23.2 ms`** · **RTF `0.066`** (**`15.1×` RT**) · zero-shot voice cloning |
| **Lightweight ASR Fallback** | **Qwen3-ASR-1.7B** | `native/umm_asr_native` | Single GPU (`5.1 GiB`) | **`855.3 tok/s`** · `20–36 ms` total · P3b `.cubin` `1.44 ms` |
| **Full-Duplex Omni (Alt)** | **MiniCPM-o 4.5** | `native/minicpmo` | Single GPU (`~24.6 GiB`) | `Qwen3-8B` `121 tok/s` · Whisper `330–480×` RT · SigLIP2 `47 FPS` · CosyVoice2 `12×` RT |
| **Visual Gen (Optional)** | **MiniMax-H3 (Image + Video)** | `native/h3` + `native/h3_video` | Co-resident `h3-unified` | **`0.43 s`** 1024² Image (TP=4) · **`1.33 s`** Video + 32 kHz Audio · native I2I & I2V |

### 4. End-to-End Complex Multi-Modal Agent & Interruptible Video Benchmark (`6/6 PASS`)

Verified live via [benchmarks/realtime_agent_complex_bench.py](benchmarks/realtime_agent_complex_bench.py) (full report: [docs/media/bench_artifacts/complex_agent_bench_report.json](docs/media/bench_artifacts/complex_agent_bench_report.json)) against the zero-TTS pure C++/CUDA Hopper stack:

| # | Complex Real-World Task | Result | Key Verified Metrics |
| --- | --- | :---: | --- |
| 1 | **Autonomous Multi-Element Drawing + VLM Self-Audit** | **PASS** | Generated & rendered 960×540 night coastal lighthouse painting ([task1_lighthouse_painting.png](docs/media/bench_artifacts/task1_lighthouse_painting.png)) with bounded thinking (`8.72 s`); VLM visual audit **`10/10`** (`1.93 s`) |
| 2 | **Multi-Step E-Commerce Price Search & Comparison** | **PASS** | Live `web_search` + Apple Store `fetch_url` → exact 3-product Markdown table (`7999 + 10799 + 1899 = 20697 元`) |
| 3 | **Voice + Visual Form Recognition + AX Action Plan** | **PASS** | `FireRedASR2-LLM` (`696 ms`) + Vision (`visual_shared`) → 10 exact AX-coordinate commands (`4/4` fields filled, `clicked_submit=False` safety hold) |
| 4 | **35-Frame + 12-Turn 8K Rolling `visual_shared` Stability & Freshness** | **PASS** | Strict **`8,192`-token (8K)** rolling window, **`27` live compactions**, **`over_base_max=0`**, **`12/12` fresh frame recall**, **`degen=0/12`** |
| 5 | **CAM++ Neural Voiceprint Lock** | **PASS** | Live `/v1/realtime` `input_audio_buffer.enroll_speaker` → `speaker.enrolled (campplus, 284.5 ms)` / `speaker.cleared` |
| 6 | **Full-Duplex Interruptible Streaming-Video Append + Barge-In** | **PASS** | Mid-decode `live_mid_decode_queued` injection of `ALERT: RED-9942` seamlessly incorporated mid-stream (`saw_RED9942=True`); visual barge-in `cancelled=True` + partial-KV commit → instant `BLUE-7718` recall |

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
# GPU 0: Qwen3-TTS-12Hz-1.7B
build/umm-native-stage-tts --kind tts --name tts \
  --model /data01/models/Qwen3-TTS-12Hz-1.7B-CustomVoice --gpu 0 \
  --recv-endpoint ipc:///tmp/umm/tts --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# GPU 1: FireRedASR2-LLM (8.3B Pure C++/CUDA W8A16)
build/umm-native-stage-asr --kind asr --name asr \
  --model /data01/models/FireRedASR2-LLM-native --gpu 1 \
  --recv-endpoint ipc:///tmp/umm/asr --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# GPU 2: Fish ATD + GTCRN Denoise + CAM++ Speaker Lock
build/umm-native-stage-atd --model /data01/models/realtime1-mini-atd --gpu 2 \
  --endpoint ipc:///tmp/umm/atd --preroll 4 \
  --denoise-model /data01/models/gtcrn_dns3/gtcrn_dns3.safetensors \
  --speaker-model /data01/models/campplus_sv/campplus_cn_common.safetensors &

# GPUs 3-6: Inkling-2-Mini TP=4 + DFlash2 + 1M Tiered KV
UMM_INKLING2_DFLASH2_DIR=/data01/models/Inkling-2-Mini-DFlash2 \
build/umm-native-stage-inkling2 --kind inkling2 --name inkling2 \
  --model /data01/models/Inkling-2-Mini --tp-gpus 3,4,5,6 --max-seq 1048576 --mtp 1 --effort 0.0 \
  --recv-endpoint ipc:///tmp/umm/inkling2 --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Unified HTTP/SSE + Full-Duplex /v1/realtime WebSocket Gateway
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model inkling2-native --session-history --web-root web \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry inkling2 --vlm-entry-endpoint ipc:///tmp/umm/inkling2 \
  --tts-entry tts --tts-entry-endpoint ipc:///tmp/umm/tts \
  --atd-endpoint ipc:///tmp/umm/atd \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

*(For supervised deployment including optional `MiniMax-H3` visual generation, see [docs/native-service.md](docs/native-service.md) and `service/hopper-flagship-service.json`.)*

### 4. Interact

- **Web Realtime Studio**: Open `http://127.0.0.1:43500/live.html` for full-duplex voice, live screen/camera sharing (`visual_shared`), barge-in, and tool calls.
- **macOS Native Client**: Launch `clients/ummmlx` (SwiftUI native macOS client with floating overlay, ScreenCaptureKit streaming, and local tool execution).
- **OpenAI-Compatible HTTP/SSE**:
  ```sh
  curl -sS http://127.0.0.1:43500/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"inkling2-native","messages":[{"role":"user","content":"Explain Hopper PDL in two sentences."}]}'
  ```
- **Live Hot-Reload (Zero Weight Reload)**:
  ```sh
  # P1 Control plane swap (~361 ms)
  python3 -I python/umminfer_service.py --config service/hopper-flagship-service.json reload
  # P3b Live CUDA .cubin kernel hot-reload (~1 s compile, 0.8 ms swap)
  python3 -I tools/umminfer_kernel_iterate.py \
    --stage inkling2 --endpoint ipc:///tmp/umm/inkling2-ctrl \
    --source native/inkling2/inkling2_hot.cu
  ```

---

## Tests

All CPU-only contract suites and native C++ host CTests run without weights or GPUs:

```sh
# Control plane, API contracts, voice client, and deterministic suites
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Offline Python contract suite
python3 -I tools/run_offline_python_tests.py

# Native C++ host CTests (including firered_asr2_kaldi_fbank_test & asr_host_tests)
cmake -S native/stage_cli -B build-host-stage_cli -DUMM_STAGE_CUDA=OFF
cmake --build build-host-stage_cli -j
ctest --test-dir build-host-stage_cli --output-on-failure
```

---

## Repository Layout

```text
build.zig                  control plane server, CLI, C++ client, and contract tests
include/  src/             C++20 control plane, UnifiedEngine, HTTP/SSE, /v1/realtime WS, hot-reload ABI
native/
  inkling2/                Inkling-2-Mini pure C++/CUDA VLM, DFlash2, single-wave m=8 chain, NVSwitch TP2/4, P3c .so
  inkling2_vision/         23-layer pure C++/CUDA Inkling-2 Vision Encoder + PR #1 visual_shared KV
  firered_asr2/            FireRedASR2-LLM 8.3B pure C++/CUDA engine (Kaldi Fbank + 16L Conformer + W8A16 Qwen2-7B)
  atd/                     Fish Realtime-1 Mini ATD + GTCRN neural denoise + CAM++ neural speaker lock
  tts/                     Qwen3-TTS-12Hz-1.7B pure C++/CUDA streaming engine + ECAPA-TDNN zero-shot voice clone
  umm_asr_native/          Qwen3-ASR-1.7B pure C++/CUDA lightweight ASR fallback
  kv_cache/                3-tier PagedAttention KV cache (HBM/RAM/NVMe) + single-pass FP8 sparse indexer
  spec_decode/             pure C++/CUDA DFlash / DFlash2 / DSpark speculative decoding kernels
  minicpmo/                MiniCPM-o 4.5 pure C++/CUDA full-duplex omni engine
  h3/  h3_video/           MiniMax-H3 pure C++/CUDA Image & Video+Audio visual generation modules
  common/                  CUDA Driver API .cubin hot-loader + mmap safetensors + shared BPE/image utils
  stage_cli/               unified ZMQ stage binaries + shared P3b kernel_reload_server
web/                       Realtime Web Studio (live.html) + classic multimodal workbench (index.html)
clients/ummmlx/            native macOS SwiftUI realtime interaction client
tools/                     FireRedASR2 weight converter, P3b kernel iterator, feature-map & offline test runners
docs/                      architecture, media demo, feature map, model support, and operational runbooks
```

---

## Documentation

- **Demo Media**: [docs/media/umminfer_realtime_demo.mp4](docs/media/umminfer_realtime_demo.mp4) · [docs/media/umminfer_realtime_demo.gif](docs/media/umminfer_realtime_demo.gif) · [docs/media/umminfer_realtime_poster.png](docs/media/umminfer_realtime_poster.png)
- **Architecture & Hot-Reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Realtime & Protocols**: [docs/full-duplex.md](docs/full-duplex.md) · [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & Clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
