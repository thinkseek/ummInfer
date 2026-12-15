# ummInfer

A **100% pure C++20/CUDA** unified multimodal inference engine engineered for **extreme single-stream latency on NVIDIA Hopper (SM90)**.

`ummInfer` exposes an OpenAI-compatible HTTP/SSE API (`/v1/chat/completions`, `/v1/audio/*`, `/v1/images/*`, `/v1/videos`, `/v1/visual/render`) and a full-duplex WebSocket voice API (`/v1/realtime`), orchestrating isolated native C++/CUDA flagship model stages over ZeroMQ + MessagePack + POSIX shared memory — with **zero Python, PyTorch, Diffusers, vLLM, or SGLang in the default serving path**.

## Highlights

- **100% Pure C++/CUDA Flagship Stack**:
  - **VLM**: `Inkling-2-Mini` (`native/inkling2` + `native/inkling2_vision`) — 24L 3-pass Loop Transformer, 128-expert Top-8 NVFP4/MXFP8 MoE (**grouped + exact NVFP4→BF16 TensorCore prefill `5.7–5.8×` faster**: `~500 tok: 1,082 → 189.6 ms`, `~1080 tok: 391 ms`; live NS-01 cold TTFT/TTFA **`583 ms`**), INT8 `__dp4a` dense GEMV, adaptive single-GPU MTP (`+23–64%` on NS-01/03, **`1.66–1.73×` faster than SGLang no-MTP & `1.20–1.55×` faster than SGLang DSPARK-8 on identical H20**), zero-NCCL NVSwitch `TP=2/TP=4` vocabulary-sharded 7-step Markov head (`169.17 µs` / `2.68×`), lazy 23L native Vision Encoder (`image_url` + in-process `libav` `video_url` 8f decode **`4.94–8.61 ms`**), and **40/40 (100%) zero-control NS-03 autonomous modality routing** (`106/106` full 5-modality `NS-01..NS-08` live E2E PASS).
  - **Image**: `MiniMax-H3-Image` (`native/h3`) — 50L `H3DiT` (SM90a WGMMA FA3 + blockwise FP8 + persistent row-wise FP8 AdaLN), 24L 25-tile Transformer VAE, generalized NVLink `TP=1/2/4` (`--dit-gpus`), plus **pure C++/CUDA Reference-Image Editing (I2I `edit`)** with 3D Conv VAE Encoder (`PSNR 125.2 dB`), Qwen3-VL 27L Vision Tower + DeepStack, and dual-timestep Edit DiT (`cos 0.99985`).
  - **Video + Stereo Audio**: `MiniMax-H3` (`native/h3_video`) — 50L tri-modal `[text, audio, video]` `H3VideoDiT`, 36L 6-tile 3D ViT VideoVAE with **multi-GPU data-parallel tile decoding (`290.7 → 114.9 ms`, `2.53×`, bit-exact `PSNR=inf`)**, BigVGAN 32 kHz stereo AudioVAE, generalized NVLink `TP=1/2/4` (`--dit-gpus`) & TeaCache, plus **pure C++/CUDA First-Frame I2V (FL2VA)** with 3D Conv VAE Encoder (`PSNR 132.7 dB`), aspect-preserving `center_cover` crop, and fail-closed `anchor_sha256` provenance.
  - **Shared Text Encoder (`umm-native-stage-h3-unified`)**: Co-resident pure C++/CUDA stage shares one `Qwen3VL-32B` (`SharedH3TextEncoder`) across `H3-Image` (T2I + I2I Edit) and `H3-Video` (T2V + First-Frame I2V) — compact on **2 GPUs** (`service/hopper-flagship-service.json`, saving **46.9 GiB VRAM**, shrinking the 5-modality flagship stack to **4 GPUs**) or ultra-fast **`TP=4`** (`service/hopper-flagship-8gpu-tp4.json`).
  - **Speech**: `Qwen3-ASR-1.7B` (`native/umm_asr_native`) + streaming `Qwen3-TTS-12Hz-1.7B` (`native/tts`, CustomVoice & native ECAPA-TDNN zero-shot voice cloning).
- **Four-Layer Live Hot-Reload (Zero Weight Reload)**:
  - **P1 Control Plane (`umm-infer` gateway)**: `361 ms` live swap on a 5-GPU 224 GiB stack (`1,125×` faster than cold start, `0 MiB` GPU reload).
  - **P3b Native CUDA `.cubin` Kernels (5/5 Flagship Stages)**: `0.79–1.98 ms` live swap (`0.7–1.3 s` `nvcc --cubin` compile) with O(1) `CudaGraphGuard` invalidation and 100% bit-exact parity.
  - **P3c Native Engine C++ Logic `.so` (`native/inkling2/inkling2_logic_plugin.{hpp,cpp}` + `umm-native-stage-inkling2`)**: `238 ms` compile, **`0.12–0.175 ms`** live ZMQ `reload_logic_so` swap, **`0.001 ms`** rollback, `0 KiB` RSS growth across 20 cycles, live thinking/content policy switching verified end-to-end.
- **Hopper SM90 Core Subsystems**:
  - **3-Tier Paged KV Cache & Fused Sparse Indexer (`native/kv_cache`)**: PagedAttention (16-tok/page) + SWA-1024 ring eviction + L1 HBM / L2 RAM / L3 NVMe cascading cache (`5.36 GB/s` preload) + single-pass FP8 MQA fused sparse indexer (`2.37×` at 8K, `1.80×` at 32K, `1.37×` at 82K).
  - **Pure C++/CUDA Speculative Decoding (`native/spec_decode`)**: DFlash / DFlash2 / DSpark draft preparation, tree candidate walk, greedy & Gumbel-Max rejection sampling, and device-side commit (`19.7 µs/replay` in CUDA Graph).
  - **Zero-NCCL NVSwitch `TP=2/TP=4` (`native/inkling2/inkling2_tp.cuh` + `Engine::enable_tp_markov`)**: One-shot sys-scope P2P BF16 all-reduce (`5.96–6.05 µs` TP2 / `8.62–8.72 µs` TP4) + vocabulary-sharded register-resident 7-step Markov head (`169.17 µs` CUDA-Graph replay, `2.68×` head speedup, `42/42` bit-exact; wired into `inkling2::Engine` & `--tp-gpus` for `+0.84%..+1.03%` end-to-end MTP speedup across 9 real prompts, 9/9 bit-exact).
- **Interleaved Multimodal & Full-Duplex Voice**: Stream text, inline images, videos, and sentence-level PCM16 speech in one response (`POST /v1/chat/completions`), animate images in-place (`POST /v1/visual/render`), or run full-duplex `/v1/realtime` voice with server VAD and barge-in cancellation.
- **Clients Included**: `umm-infer` CLI & C++ client, single-file browser UI (`web/index.html`), and native macOS SwiftUI client (`clients/ummmlx`).

## Architecture

```mermaid
flowchart LR
  CLIENT["Clients<br/>CLI · Web UI · macOS ummmlx · C++"]
  SERVER["umm-infer serve (P1 Hot-Reload: 361 ms)<br/>HTTP/SSE · /v1/realtime WS<br/>Coordinator · UnifiedEngine"]
  ZMQ["ZeroMQ + MessagePack + POSIX SHM<br/>+ P3b .cubin / P3c .so Control Endpoints"]

  ASR["umm-native-stage-asr<br/>Qwen3-ASR-1.7B (GPU 0 · P3b: 1.44 ms)"]
  VLM["umm-native-stage-inkling2<br/>Inkling-2-Mini + Vision + Tiered KV + SI-4 + MTP/TP<br/>(GPU 1 · P3b: 0.79 ms · P3c: 0.175 ms)"]
  H3U["umm-native-stage-h3-unified (GPUs 2–3 · -46.9 GiB)<br/>SharedH3TextEncoder (Qwen3VL-32B)<br/>+ H3-Image (P3b: 1.10 ms) + H3-Video (P3b: 1.84 ms)"]
  TTS["umm-native-stage-tts<br/>Qwen3-TTS-12Hz-1.7B (GPU 0 · P3b: 1.98 ms)"]

  CLIENT --> SERVER --> ZMQ
  ZMQ --> ASR
  ZMQ --> VLM
  ZMQ --> H3U
  ZMQ --> TTS
```

`/ready` returns `200` once the entry and VLM stages register; optional output legs never gate readiness.

## Flagship Models & Verified SM90 Performance

All numbers below are empirically measured on NVIDIA Hopper (SM90) hardware with real model weights and bit-exact / high-PSNR parity gates:

| Modality | Flagship Model | Native Backend | Verified SM90 Single-Stream Performance | Footprint & Hot-Reload |
| --- | --- | --- | --- | --- |
| **Full-Duplex Omni** | **MiniCPM-o 4.5** | `native/minicpmo` | **100% Pure C++/CUDA M1 (all 4 modules verified on SM90)**: `Qwen3-8B` (`cos 0.999994`, `118–121 tok/s`, `truncate_kv` rollback) · Streaming `Whisper` audio (`2.01–3.01 ms`/1s = **330–480× RT**, `cos 0.99995`) · `NaViT SigLIP2+Resampler` (`21.3 ms`/frame = **47 FPS**) · `TTS LM + CosyVoice2 Flow-DiT/HiFT` (`cos 1.000000 / 0.999999`, **`83 ms`/1s = 12× RT**, direct text-token input for pluggable external LLMs) | `15.25 GiB` LLM + `0.82 GiB` Audio + `8.5 GiB` TTS/Token2Wav · 4/4 CI host CTests |
| **VLM** | **Inkling-2-Mini** | `native/inkling2` + `native/inkling2_vision` + `native/kv_cache` | **`281–296 tok/s`** (`m=1`, live short `302 tok/s`; **`1.66–1.73×`** vs same-H20 SGLang no-MTP `168–170 tok/s`, **`1.20–1.55×`** vs SGLang DSPARK-8) · **Grouped + BF16 TensorCore prefill `5.7–5.8×`** (`~500 tok: 1,082 → 189.6 ms`, `~1080 tok: 391 ms`; live NS-01 cold TTFT/TTFA **`583 ms`**; in-process `libav` 8f decode **`4.94–8.61 ms`**) · **NS-03 `40/40` (100%)** · **Full 5-modality `106/106` E2E PASS** | **`17.4 GiB`** weights (`55.4–57.7 GiB` w/ optional 38 GiB BF16 prefill arena, vs SGLang `82–87 GiB`) · P3b `.cubin` **`0.75 ms`** · P3c `.so` **`0.175 ms`** |
| **Image** | **MiniMax-H3-Image** | `native/h3` | 1024×1024 6-step lossless: **`1.18 s`** (1-GPU) · **`0.67 s`** (`TP=2`) · **`0.43 s` DiT+VAE / `0.58 s` PNG wall** (`TP=4`, `PSNR 37.73 dB`, pixel-exact lossless PNG) · **Native I2I `edit`** (`1.45 s` TP=4, VAE enc `125.2 dB`, T2I byte-exact) | 1-GPU `48.3 GiB` · `TP=2` `19.2 GiB`/card · `h3-unified` saves **`46.9 GiB`** · P3b **`1.10 ms`** |
| **Video + Audio** | **MiniMax-H3** | `native/h3_video` | 512×288 exact (`teacache=0.0`) + 32 kHz stereo: **`TP=4` + DP VideoVAE (`114.9 ms`, `2.53×`, bit-exact)**: 22f T2V **`1.33 s`** DiT+VAE (**`1.55 s`** mux) · **39f 20-step FL2VA I2V `3.05 s` wall** (`im2col+SGEMM` encoder **`82 ms`** `10.4×`, `PSNR 31.4 dB`, zero step-skipping) | 1-GPU `37.0 GiB` · `TP=2` `21.3 GiB`/card · `TP=4` `~9 GiB`/peer + `~2 GiB` VAE · P3b **`1.84 ms`** |
| **ASR** | **Qwen3-ASR-1.7B** | `native/umm_asr_native` | **`855.3 tok/s`** decode (`2.00×`) · **sparse bit-exact Mel `1.85×`** (`4.4s` clip total **`36.1 ms`**, `1s` **`20.6 ms`**, ZH `20 ms`) · 100% word-exact EN/ZH parity | `5.1–6.3 GiB` VRAM · P3b **`1.44 ms`** |
| **Speech (TTS)** | **Qwen3-TTS-12Hz-1.7B** | `native/tts` | **TTFA `23.20 ms`** · **RTF `0.0661`** (**15.1× real-time**) · `identical=1` (`0/985,440` sample diff) · native ECAPA-TDNN zero-shot cloning | `7.0–7.6 GiB` VRAM · P3b **`1.98 ms`** |

Legacy / compatibility native backends (`native/qwen38`, `native/omni`, `native/image`, `native/image2`, `native/video`) remain available for rollback and reference. Full footprints, licenses, and verification boundaries: [docs/model-support.md](docs/model-support.md).

## Quick Start

### 1. Build

```sh
# Control plane server, CLI, and C++ client (Zig 0.16.0)
zig build -Doptimize=ReleaseFast \
  -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# All pure C++/CUDA flagship stages (Linux + Hopper SM90 CUDA host)
cmake -S native/stage_cli -B build \
  -DUMM_STAGE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(Pass `-DCMAKE_PREFIX_PATH=/path/to/deps` if `zmq`, `msgpack`, `nlohmann-json`, or `ICU` are in a custom prefix.)*

### 2. Run the Flagship Stack

Launch the 5-stage pure C++/CUDA flagship stack via the stdlib supervisor (see [docs/native-service.md](docs/native-service.md)):

```sh
python3 -I python/umminfer_service.py --config service/hopper-flagship-service.json start
```

### 3. Live Hot-Reload & Kernel Iteration

```sh
# P1: Hot-swap umm-infer control plane in ~361 ms without reloading GPU weights
python3 -I python/umminfer_service.py --config service/hopper-flagship-service.json reload

# P3b: Compile & hot-swap a CUDA .cubin kernel into a live stage in ~1 s (0 MiB weight reload)
python3 -I tools/umminfer_kernel_iterate.py \
  --stage inkling2 --endpoint ipc:///tmp/umm-inkling2-reload.ipc \
  --source native/inkling2/inkling2_hot.cu
```

### 4. Call

```sh
curl -sS http://127.0.0.1:43301/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-native","messages":[{"role":"user","content":"Explain Hopper WGMMA in two sentences."}]}'
```

## Tests

All CPU-only contract suites and native C++ host CTests run without weights or GPUs:

```sh
# Control plane, API contracts, voice client, and deterministic suites
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Offline Python contract suite (27 tests)
python3 -I tools/run_offline_python_tests.py

# Native flagship C++ host CTests (all 8 modules: h3, h3_video, inkling2, inkling2_vision, kv_cache, minicpmo, spec_decode, stage_cli)
for mod in h3 h3_video inkling2 inkling2_vision kv_cache minicpmo spec_decode stage_cli; do
  cmake -S "native/${mod}" -B "build-host-${mod}" \
    -DUMM_H3_CUDA=OFF -DUMM_H3_VIDEO_CUDA=OFF -DUMM_INKLING2_CUDA=OFF \
    -DUMM_INKLING2_VISION_CUDA=OFF -DUMM_MINICPMO_CUDA=OFF -DUMM_SPEC_DECODE_CUDA=OFF -DUMM_STAGE_CUDA=OFF
  cmake --build "build-host-${mod}" -j
  ctest --test-dir "build-host-${mod}" --output-on-failure
done
```

## Repository Layout

```text
build.zig                  control plane server, CLI, C++ client, and contract tests
include/  src/             C++20 control plane, UnifiedEngine, HTTP/SSE/WS, clients, hot-reload ABI
native/
  inkling2/                Inkling-2-Mini pure C++/CUDA VLM, folded m=8 chain, graphed MTP, NVSwitch TP2/4, P3c .so plugin
  inkling2_vision/         23-layer pure C++/CUDA Inkling-2 Vision Encoder
  kv_cache/                3-tier PagedAttention KV cache (HBM/RAM/NVMe) + single-pass FP8 sparse indexer
  spec_decode/             pure C++/CUDA DFlash / DFlash2 / DSpark speculative decoding kernels
  h3/                      MiniMax-H3-Image pure C++/CUDA engine + SharedH3TextEncoder (Qwen3VL-32B)
  h3_video/                MiniMax-H3 Video+Audio pure C++/CUDA engine (H3VideoDiT + 3D ViT VAE + BigVGAN)
  umm_asr_native/          Qwen3-ASR pure C++/CUDA engine (FP8 decode + Split-KV FlashDecoding)
  tts/                     Qwen3-TTS pure C++/CUDA streaming engine + native ECAPA-TDNN speaker encoder
  common/                  CUDA Driver API .cubin hot-loader + built-in FIPS 180-4 SHA-256
  stage_cli/               unified ZMQ stage binaries + shared P3b kernel_reload_server
service/                   SM90 flagship & compatibility supervisor configs
tools/                     P3b kernel iterator, RSI optimizer loop, feature-map & offline test runners
web/                       single-file browser UI (index.html)
clients/ummmlx/            native macOS SwiftUI client
python/                    stdlib process supervisor, legacy/contract-only workers, offline RL tooling
tests/  benchmarks/        C++/Python contract tests, live SM90 gates, and multimodal benchmarks
docs/                      architecture, hot-reload spec, feature map, model support, and runbooks
```

## Known Limitations

- **Input bounds**: Native VLM accepts `data:` URLs and local paths (not remote `http(s)` URLs); ASR accepts 16 kHz mono PCM16 up to 30 s.
- **Zero-copy inter-process CUDA IPC**: Currently transports host-serialized bytes between distinct stage processes; zero-copy device-tensor IPC across stages and multi-host IPC remain `NOT_COVERED` ([docs/cuda-ipc.md](docs/cuda-ipc.md)).
- **Perceptual evaluation**: Quantitative parity (bit-exact token/SHA-256, cosine similarity, PSNR/SSIM) is enforced on every change; broad human perceptual evaluation across unconstrained natural prompts remains `NOT_RUN` ([docs/roadmap.md](docs/roadmap.md)).
- **Model licensing**: `MiniMax-H3` / `MiniMax-H3-Image` carry community licenses with regional/commercial terms; Apache-2.0 native fallbacks (`Qwen3-ASR`, `Qwen3-TTS`, `Wan2.2-TI2V-5B`, `Qwen3.8-27B`) remain built-in.

## Documentation

- **Architecture & hot-reload**: [docs/architecture.md](docs/architecture.md) · [docs/hot-reload-architecture.md](docs/hot-reload-architecture.md) · [docs/feature-map.md](docs/feature-map.md) · [docs/model-support.md](docs/model-support.md)
- **Vision & roadmap**: [docs/vision.md](docs/vision.md) · [docs/north-star-cases.md](docs/north-star-cases.md) · [docs/roadmap.md](docs/roadmap.md) · [docs/ns-scorecard.md](docs/ns-scorecard.md)
- **Protocols**: [docs/mixed-output-contract.md](docs/mixed-output-contract.md) · [docs/full-duplex.md](docs/full-duplex.md) · [native/STAGE_NATIVE.md](native/STAGE_NATIVE.md)
- **Operations & clients**: [docs/native-service.md](docs/native-service.md) · [docs/observability.md](docs/observability.md) · [docs/client.md](docs/client.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)
- **Training boundary**: [docs/rl.md](docs/rl.md) · [docs/rl-phase2.md](docs/rl-phase2.md)

## License

Licensed under Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
