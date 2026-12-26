# ummInfer

Pure C++/CUDA full-duplex inference runtime and control-plane harness for real-time embodied and screen agents.

Most multimodal agent loops freeze the world, upload a screenshot, wait seconds for a blocking round-trip, and execute stale actions after the environment has moved on. `ummInfer` removes Python from the serving path and promotes rolling `O(1)` visual memory, single-pass frame fusion, orthogonal `motor`/`io` channels, and monotonic `action_epoch` preemption into native server primitives.

## Architecture

```mermaid
flowchart LR
  ENV["Real-Time Environment<br/>ViZDoom · Gymnasium · Desktop"]
  SDK["Harness SDK<br/>harness/umminfer_harness.py"]
  GW["C++20 Control Plane<br/>/v1/realtime · OpenAI HTTP<br/>CORS · Persistent JSONL Store"]
  BUS["ZeroMQ + Shared Memory"]
  VLM["CUDA VLM Runtime<br/>1x H20 Inkling-2-Mini<br/>or 4x H20 DeepSeek-V4.1"]
  AUDIO["Optional Voice Front-End<br/>Noise Suppress · ATD · ASR"]

  ENV --> SDK --> GW --> BUS
  BUS --> VLM
  BUS -. optional .-> AUDIO
```

## Control Plane

The gateway separates continuous perception from action execution over `/v1/realtime` ([protocol specification](docs/control-plane-harness.md)):

| Primitive | Server Mechanism | Runtime Effect |
| --- | --- | --- |
| `visual_shared` KV Pool | Rolling fixed-budget visual KV slots on GPU | Constant $O(1)$ memory across unbounded `30–60 FPS` video |
| Single-Pass Fusion | `fuse_frame_query=true` merges live frame and action feedback | Removes separate vision prefill turn per step |
| Channel Split | `async_tools=true` separates `motor`, `io`, and `control` lanes | Motor reflexes preempt without killing background I/O |
| Epoch Preemption | Monotonic `action_epoch` incremented on every motor batch | Stale in-flight motor commands drop before execution |
| World Invalidation | Client reports `status="invalidated"` when targets vanish | Model re-grounds on the current frame instead of dead-clicking |
| Explicit Cancel | `<sky_cmd>cancel_action ...</sky_cmd>` emits cancellation event | Halts active tool or motor plan within a single turn |

## Hardware Tiers

`ummInfer` exposes explicit single-GPU and multi-GPU tradeoffs rather than hiding cluster requirements:

| Deployment Tier | Model | VRAM | Multi-Turn XML p50 | Best Fit | Known Limit |
| --- | --- | --- | --- | --- | --- |
| Single GPU (`1x H20`) | `Inkling-2-Mini` | `33.1 GiB` | `313–554 ms` (`60 ms` 1-tok) | Low-cost local reflex, continuous shooting, single-node harness dev | Trails frontier models on fine alignment and multi-step spatial planning |
| Multi-GPU Reflex (`3x H20`) | `Inkling-2-Mini` Split-KV | `3x 34 GiB` | `7.5 ms` (`112 px`) / `18.1 ms` (`336 px`) | Ultra-high-frequency `60 FPS` direct neural motor control | Restricted to compact 1-token action vocabulary |
| Multi-GPU Frontier (`4x H20`) | `DeepSeek-V4.1` | `329 GiB` | `297–448 ms` | Unpaused RTS, long-horizon visual strategy, rich tool use | Requires 4x 96 GB Hopper GPUs |

## Public Benchmark

Unmodified official [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (`v1.3.3`) 7-scenario suite evaluated on a real unpaused `35 Hz` clock with raw `320x240` RGB pixels only ([full report and logs](benchmarks/vizdoom_bench/README.md)):

[![ViZDoom 7-Scenario Embodied Benchmark Live Reel](docs/media/showcase_vizdoom_bench_poster.png)](docs/media/showcase_vizdoom_bench.mp4)

| Scenario | `4x H20` Duplex | `4x H20` Blocking | `1x H20` Duplex | `1x H20` Blocking |
| --- | --- | --- | --- | --- |
| `basic` (reward / kills) | `-114.5` / `1.0` | `-153.0` / `0.5` | `-355.0` / `0.0` | `-153.5` / `0.5` |
| `defend_the_center` (reward / kills) | `0.0` / `1.0` | `0.0` / `1.0` | `0.0` / `1.0` | `-0.5` / `0.5` |
| `defend_the_line` (reward / kills) | **`+13.5` / `14.5`** | `+9.0` / `10.0` | **`+12.5` / `13.5`** | `+11.5` / `12.5` |
| `deadly_corridor` (reward) | `-79.2` | `-66.9` | `-88.4` | `-105.8` |
| `health_gathering` (reward) | **`+540.0`** | `+284.0` | **`+332.0`** | `+284.0` |
| `my_way_home` (clear tics) | **`64`** (`+0.4` mean) | `90` (`+0.4` mean) | **`138`** (`+0.4` mean) | `173` (`+0.4` mean) |
| `take_cover` (survival tics) | **`389.0`** | `259.0` | `137.5` | `137.0` |
| **Overall Median p50** | **`323.9 ms`** | `389.0 ms` | **`410.3 ms`** | `1,421.0 ms` |

Full-duplex cuts single-GPU decision latency by `3.46x` (`1,421 ms` to `410 ms`) and raises `4x H20` mean reward by `2.25x` (`+47.5` to `+107.0`) and total kills from `23` to `33`. Watch [1080p Reel (MP4)](docs/media/showcase_vizdoom_bench.mp4) · [Preview (GIF)](docs/media/showcase_vizdoom_bench.gif).

## Real-Time Ablations

Three unmodified real-time environments validate preemption, long-horizon endurance, and `60 FPS` neural reflex latency:

### Action Preemption in Live RTS

Controlled 4-arm ablation on unpaused `1.0x` open-source *Command & Conquer* (`DeepSeek-V4.1`, `30 FPS` pure pixels, [ablation JSON](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json)):

| Arm | Decision p50 | Preemptions | Invalidations | Max Dead-Click Streak |
| --- | --- | --- | --- | --- |
| Fire-and-Forget (`none`) | `355.9 ms` | `0` | `0` | `16` (140-turn run) |
| Natural Channel Preemption (`preempt`) | `328.9 ms` | `2` | `0` | `0` (55-turn arm) |
| Preemption + World Invalidation (`invalidate`) | `378.2 ms` | `2` | `5` | `1` |
| Full Hybrid (`hybrid`, 326-turn Brutal victory) | `446.0 ms` | `25` | `32` | `2` |

In the full Brutal fortress match (`18/18` Nod targets cleared over `1,035.7 s` unpaused), orthogonal `io` + `motor` channels overlapped across `118` turns ([MP4](docs/media/showcase_cnc_rts_async.mp4), [report](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json)).

### Classic Real-Time Tower Defense

Unpaused `1.0x` open-source *Plants vs. Zombies* Level 1-8 (`DeepSeek-V4.1`, pure pixels, manual sun collection, [report](benchmarks/sky_showcases/results/pvz_hard_level1_8/pvz_report.json)): `10/10` waves cleared with `5/5` lawnmowers intact across `208` turns (`448.1 ms` p50, `25` peak plants across `6` species, [MP4](docs/media/showcase_pvz_hard_1_8.mp4)).

### Sub-20 ms Neural Reflex

Three-GPU Split-KV `Inkling-2-Mini` direct 1-token neural reflex under live `60 FPS` streaming video (`112 px`: `7.5 ms` p50 / `133.3 FPS`; `336 px` HD: `18.1 ms` p50 / `55.2 FPS`; [MP4](docs/media/showcase_60fps_reflex.mp4), [112px log](benchmarks/bench_2048_time/results/report_inkling2-native_w172_splitkv_112px_60fps.json), [336px log](benchmarks/bench_2048_time/results/report_inkling2-native_w172_splitkv_336px_60fps.json)).

## Quick Start

### Build

```sh
# C++20 gateway, CLI, and client library (Zig 0.16.0)
zig build -Doptimize=ReleaseFast -Ddeps-prefix=/opt/umm-deps

# Native C++/CUDA inference workers (Linux + CUDA)
cmake -S native/stage_cli -B build -DUMM_STAGE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` to `zig build`.

### Launch Single-GPU Runtime

```sh
# Start Inkling-2-Mini on 1x GPU (~33 GiB VRAM)
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
build/umm-native-stage-inkling2 --kind inkling2 --name inkling2 \
  --model /data01/models/Inkling-2-Mini --gpu 0 --max-seq 16384 --mtp 1 \
  --recv-endpoint ipc:///tmp/umm/vlm \
  --coordinator-endpoint ipc:///tmp/umm/done \
  --abort-endpoint ipc:///tmp/umm/abort &

# Start the C++20 control-plane gateway with opt-in CORS and disk-backed sessions
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model inkling2-native \
  --cors-allow-origin "http://localhost:5173" \
  --session-store-dir /tmp/umm/sessions \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry inkling2 --vlm-entry-endpoint ipc:///tmp/umm/vlm \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

### Attach Any Environment

Connect ViZDoom, Gymnasium, or any screen loop with [harness/umminfer_harness.py](harness/umminfer_harness.py):

```python
import asyncio
from harness.umminfer_harness import HarnessConfig, UmmInferHarness

async def run(env):
    cfg = HarnessConfig(
        ws_url="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=inkling2-native",
        model="inkling2-native",
        system_prompt="Emit one motor command per turn using <sky_cmd>press KEY</sky_cmd>.",
        duplex=True,
    )
    async with UmmInferHarness(cfg) as agent:
        frame, _ = env.reset()
        prev_results = None
        while True:
            step = await agent.step(frame, "Choose next action.", prev_results)
            frame, reward, done, _, _ = env.step(map_commands(step.commands))
            prev_results = [{"kind": "press", "ok": True, "detail": f"reward={reward:.1f}"}]
            if done:
                break
```

## Verification

All host contract tests, CORS preflight checks, disk-backed session recovery tests, and native stage host tests run without a GPU:

```sh
zig build test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl
zig build smoke -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

cmake -S native/stage_cli -B build-host -DUMM_STAGE_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

## Repository Map

```text
include/  src/             C++20 gateway, /v1/realtime control plane, CORS, persistent JSONL session store
harness/                   Minimal Embodied & Screen Agent Harness SDK (umminfer_harness.py)
native/                    Pure C++/CUDA model stages (Inkling-2-Mini, DeepSeek-V4.1, FireRedASR2, Qwen3-TTS)
benchmarks/vizdoom_bench/  Official public ViZDoom 7-scenario benchmark (1x GPU vs 4x GPU, duplex vs blocking)
benchmarks/                Additional RTS preemption, PvZ, long-horizon KV endurance, and reflex suites
clients/ummmlx/            Optional macOS SwiftUI desktop client
web/                       Optional browser realtime studio (live.html)
docs/                      Control-plane spec, architecture notes, and deployment guides
```

## Documentation

- [Control-Plane Harness Specification](docs/control-plane-harness.md)
- [Official ViZDoom 7-Scenario Benchmark](benchmarks/vizdoom_bench/README.md)
- [Architecture](docs/architecture.md) · [Full-Duplex Design](docs/full-duplex.md) · [Model Support](docs/model-support.md)
- [Production Deployment](docs/production-deployment.md) · [Native Service Topology](docs/native-service.md)

## License

Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
