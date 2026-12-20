# Live Computer-Use Demos & Reproduction Guide

Three **100% live-recorded, open-source** demos showing real-time visual computer use over `ummInfer`'s pure C++/CUDA server — zero cloud subscriptions, zero usage limits, zero hidden DOM or game-memory cheats.

All demos run on live self-hosted models (`DeepSeek-V4.1` and compact single-GPU `Inkling-2-Mini`) using training-free streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Verified Live Results

| Demo | Real Application | Model | What Happened | Median Decision Speed | Video & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Live Real-Time Strategy (`1×` Speed)** | Unmodified HTML5 [`command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) (fog of war, tech tree, live enemy AI, never paused) | `DeepSeek-V4.1` | **180 live turns (`148.1 s`)**: `180/180` background actions finished, `80` overlapping concurrent turns, `41` live error recoveries, `96` unique actions (`13` drag-selections, `7` right-clicks, `0` waits); built **5 structures** (including Refinery + Harvester unlocking Weapons Factory), uncovered the entire map, and destroyed **4 enemy targets** (1 building + 3 units) | **`384 ms`** (`367 ms` early; only `3` pauses over `1.5 s`, max `1.55 s`) | [MP4](../../docs/media/showcase_cnc_rts_async.mp4) · [Poster](../../docs/media/showcase_cnc_rts_async_poster.png) · [GIF](../../docs/media/showcase_cnc_rts_async.gif) · [Report](results/showcase_cnc_rts_async_report.json) |
| **2. Pure-Vision `2048` Speedrun** | Unmodified MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (screen pixels only) | `DeepSeek-V4.1` | **283 unbroken moves** (`84.5%` valid), **score `2,736`**, **tile `256`** (video); async fast run: **67 moves**, **`91.0%` valid**, **score `500`** | **`187 ms`** async (`p90 246 ms`, down from `454 ms` sync) | [MP4](../../docs/media/showcase_b_2048.mp4) · [Poster](../../docs/media/showcase_b_2048_poster.png) · [GIF](../../docs/media/showcase_b_2048.gif) · [Async Report](results/showcase_b_2048_async_w151_report.json) |
| **2. Pure-Vision `2048` (Single GPU)** | Unmodified MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (screen pixels only) | `Inkling-2-Mini` | **200 continuous moves** (`80.0%` valid, 5 empty cells still alive at stop), **score `2,036`**, **tile `256`** | **`1,745 ms`** (`2,038 ms` early → **`1,530 ms`** late) | [MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Poster](../../docs/media/showcase_b_2048_inkling2_poster.png) · [Report](results/showcase_b_2048_inkling2_mini_report.json) |
| **3. Write, Debug & Play Its Own Game** | 100% model-written HTML5 brick-breaker (*Terracotta Bounce*) | `DeepSeek-V4.1` | Wrote V1 (`252` lines in `22.5 s`, `0` errors) → visually critiqued its own live screenshot → patched V2 (`+196` lines in `35.2 s`) → played live for **65 turns**, **score `158`**, **`10` bricks cleared** | **`263 ms`** async (down from `599 ms` sync, `1×` live play) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [GIF](../../docs/media/showcase_c_code_debug_play.gif) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure

- **Command & Conquer RTS (`1×` Real Time)**: Runs unmodified HTML5 `command-and-conquer` in headless Chrome with zero clock pausing and a live enemy AI. The model receives only the `640×535` game canvas JPEG (with a faint `100 px` coordinate ruler drawn on the model copy, never shown in the video) — zero unit positions, enemy positions, or hidden map data are ever sent. The telemetry panel on the right side of the video is for viewers only.
- **`2048` Speedrun**: Both models play unmodified `gabrielecirulli/2048` purely from rendered screen pixels (window title `"2048"` only; DOM tile values are read strictly offline to log scores). Playback speeds are labeled on screen (`2×` for `DeepSeek-V4.1`, `4×` for single-GPU `Inkling-2-Mini`).
- **Write, Debug & Play (*Terracotta Bounce*)**: Zero hand-written game code. `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) from scratch, inspected a real Chrome screenshot of it, wrote an authentic critique of ball/paddle visibility, generated [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact diff](results/showcase_c_artifacts/v1_to_v2.diff)), and then played its own V2 build live.

---

## Reproducing Locally

```bash
# 1. Command & Conquer Live 1x RTS
python3 benchmarks/sky_showcases/run_cnc_rts_async.py --max-turns 180 --visual-budget 8192 --out-dir /tmp/run_cnc

# 2. Classic 2048 (DeepSeek-V4.1 or single-GPU Inkling-2-Mini)
python3 benchmarks/sky_showcases/run_b_2048.py --model deepseek-v41-native --out-dir /tmp/run_2048_ds
python3 benchmarks/sky_showcases/run_b_2048.py --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --vlm-w 800 --vlm-h 440 --out-dir /tmp/run_2048_ink

# 3. Write -> Visually Debug -> Play
python3 benchmarks/sky_showcases/run_c_code_debug_play.py --play-turns 75 --out-dir /tmp/run_code_play

# Compose 1080p MP4 + poster + GIF
python3 benchmarks/sky_showcases/compose_showcases.py \
  --report /tmp/run_cnc/report.json \
  --out-mp4 /tmp/demo_cnc.mp4 \
  --out-poster /tmp/demo_cnc_poster.png \
  --out-gif /tmp/demo_cnc.gif \
  --speed 1.0 --max-out-s 155
```
