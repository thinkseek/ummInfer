# ummInfer

Pure C++/CUDA full-duplex inference runtime and control-plane harness for real-time embodied and screen agents.

Most multimodal agent loops freeze the world, upload a screenshot, wait for a blocking round-trip, and execute stale actions after the environment has moved on. `ummInfer` removes Python from the serving path and promotes rolling `O(1)` visual memory, single-pass frame fusion, orthogonal `motor`/`io` channels, and monotonic `action_epoch` preemption into native server primitives.

## Architecture

```mermaid
flowchart LR
  ENV["Real-Time Environment<br/>ViZDoom · Gymnasium · Desktop"]
  SDK["Async Harness SDK<br/>harness/umminfer_harness.py"]
  GW["C++20 Control Plane<br/>/v1/realtime · OpenAI HTTP<br/>CORS · Persistent JSONL Store"]
  BUS["ZeroMQ + Shared Memory"]
  VLM["CUDA VLM Runtime<br/>1x H20 Inkling-2-Mini<br/>or 4x H20 DeepSeek-V4.1"]
  AUDIO["Optional Voice Front-End<br/>Noise Suppress · ATD · ASR"]

  ENV --> SDK --> GW --> BUS
  BUS --> VLM
  BUS -. optional .-> AUDIO
```

## Control Plane

The gateway decouples continuous perception from actuation over `/v1/realtime` ([protocol specification](docs/control-plane-harness.md)):

| Primitive | Server Mechanism | Runtime Effect |
| --- | --- | --- |
| `skill_profile="embodied"` | Caller-supplied `computer_use.instructions` | Zero macOS desktop prompt or tool-schema overhead |
| `visual_shared` KV Pool | Rolling fixed-budget visual KV slots on GPU | Constant $O(1)$ memory across unbounded video streams |
| Single-Pass Fusion | `fuse_frame_query=true` merges live frame and feedback | Eliminates separate vision prefill pass per cycle |
| Channel Split | `async_tools=true` separates `motor`, `io`, and `control` | Motor reflexes preempt without killing background I/O |
| Epoch Preemption | `computer.action.cancel` with monotonic `action_epoch` | Stale in-flight motor actions drop before execution |
| World Invalidation | Client reports `status="invalidated"` on state change | Model re-grounds on the current frame instead of dead-clicking |

## Hardware Tiers

Measured end-to-end on `0.2 ms` local loopback across `315` live ViZDoom episodes (`5` fixed seeds):

| Deployment Tier | Model | VRAM | Closed-Loop p50 | Best Fit | Known Limit |
| --- | --- | --- | --- | --- | --- |
| Single GPU (`1x H20`) | `Inkling-2-Mini` | `33.1 GiB` | `333 ms` tag / `48–87 ms` 1-tok | Single-node harness dev, fast reactive shooting, low-cost reflex | Trails frontier on fine aiming and sustained dodging |
| Multi-GPU Reflex (`3x H20`) | `Inkling-2-Mini` Split-KV | `3x 34 GiB` | `7.5 ms` (`112 px`) / `18.1 ms` (`336 px`) | Ultra-high-frequency `60 FPS` direct neural motor control | Single-token vocabulary only |
| Multi-GPU Frontier (`4x H20`) | `DeepSeek-V4.1` | `329 GiB` | `112 ms` tag / `61 ms` 1-tok | Unpaused RTS, full-horizon survival, multi-key combat | Requires 4x 96 GB Hopper GPUs |

## Public Benchmark

Unmodified official [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (`v1.3.3`) 7-scenario suite evaluated on a real unpaused `35 Hz` wall clock (`0.2 ms` loopback, `5` seeds `101–505`, identical `skill_profile="embodied"` prompt across blocking and duplex, `99.8–100%` parse rate; [full report and per-turn traces](benchmarks/vizdoom_bench/README.md)):

[![ViZDoom 7-Scenario Embodied Benchmark Live Reel](docs/media/showcase_vizdoom_bench_poster.png)](docs/media/showcase_vizdoom_bench.mp4)

| Scenario (metric) | `No-Op` | `Naive` | `1x H20` Blocking | `1x H20` Duplex | `4x H20` Blocking | `4x H20` Duplex | `4x H20` Reflex 1-Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `basic` (rew / kill%) | `-300` / `0%` | `-257` / `40%` | `-259` / `20%` | `-217` / `60%` | `-65` / `100%` | `-36` / `80%` | **`+56.2` / `100%`** |
| `defend_the_center` (kills) | `0.0` | `1.0` | `1.0` | **`2.6`** | `2.8` | **`3.2`** | `1.4` |
| `defend_the_line` (kills) | `5.0` | `9.4` | `11.2` | `9.4` | `13.0` | **`21.6`** | `16.2` |
| `deadly_corridor` (rew) | `-115.9` | `+221.4` | `-83.5` | `-5.0` | `-44.9` | **`+119.7`** | `-114.7` |
| `health_gathering` (max `1050`) | `284.0` | `309.6` | `437.6` | **`558.8`** | `731.2` | **`1,050.0`** | **`1,050.0`** |
| `my_way_home` (rew) | `-0.10` | `+0.11` | `+0.11` | `+0.11` | `+0.11` | `+0.11` | `+0.11` |
| `take_cover` (survival tics) | `131.6` | `246.2` | `149.4` | `165.2` | `316.6` | **`425.8`** | `141.0` |
| **Total Kills / Median p50** | `25` / — | `56` / — | `62` / `317 ms` | `63` / `333 ms` | `86` / `138 ms` | **`129`** / `112 ms` | `93` / **`61 ms`** |

On `4x H20`, full-duplex (`2,357` server preemptions, `330` invalidations) beats blocking on `6/6` dynamic scenarios (`+50%` total kills, `5/5` perfect `1,050` survival on `health_gathering`, `+34.5%` on `take_cover`). On `1x H20`, full-duplex (`694` preemptions, `166` invalidations) beats blocking on `5/6` dynamic scenarios (`2.6x` kills on `defend_the_center`, `+121` on `health_gathering`), while `1x H20` `reflex_1tok` reaches `48–87 ms` closed-loop (`11.6` kills on `defend_the_line`). Zero-shot reactive VLMs still do not solve unseen 3D mazes (`my_way_home` matches `Naive`) and `reflex_1tok` trades away compound hotkeys and oscillates on `take_cover`. Watch [1080p Live-HUD Reel (MP4)](docs/media/showcase_vizdoom_bench.mp4) · [Preview (GIF)](docs/media/showcase_vizdoom_bench.gif).

## Real-Time Ablations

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

Connect ViZDoom, Gymnasium, or any real-time loop using the concurrent full-duplex SDK [harness/umminfer_harness.py](harness/umminfer_harness.py) (full working example in [benchmarks/vizdoom_bench/run_vizdoom_benchmark.py](benchmarks/vizdoom_bench/run_vizdoom_benchmark.py)).

## Verification

All host contract tests, CORS preflight checks, disk-backed session recovery tests, embodied prompt checks, and native stage host tests run without a GPU:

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
harness/                   True async full-duplex Embodied & Screen Agent Harness SDK (umminfer_harness.py)
native/                    Pure C++/CUDA model stages (Inkling-2-Mini, DeepSeek-V4.1, FireRedASR2, Qwen3-TTS)
benchmarks/vizdoom_bench/  Official public ViZDoom 7-scenario benchmark (315 episodes, 9 arms, 5 seeds)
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
