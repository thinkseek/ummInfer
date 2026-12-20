# Live Computer-Use Demos & Reproduction Guide

Three **100% live-recorded, open-source** demos showing real-time visual computer use over `ummInfer`'s pure C++/CUDA server — zero cloud subscriptions, zero usage limits, zero hidden DOM or game-memory cheats.

All demos run on live self-hosted models (`DeepSeek-V4.1` and compact `Inkling-2-Mini`) using training-free streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Verified Live Results

| Demo | Real Application | Model | What Happened | Median Decision Speed | Video & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Live Real-Time Strategy (`1×` Speed, `30 FPS`)** | Unmodified HTML5 [`command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) (fog of war, tech tree, live enemy AI, never paused) | `DeepSeek-V4.1` | **140 live turns (`94.1 s`, `2,839` frames @ `30 FPS`)**: `140/140` non-blocking async actions, `7` overlapping `io`+`motor` turns, `29` world invalidations, `1` natural preemption, dead-click streak cut **`16× → 2`**; builds Construction Yard + Power Plant + Refinery, preserves both tanks (`2B/2U`), and eliminates enemy forces (`1` Nod kill) | **`377.4 ms`** steady / **`394.7 ms`** overall p50 (`30 FPS` + preemption) | [MP4](../../docs/media/showcase_cnc_rts_async.mp4) · [Poster](../../docs/media/showcase_cnc_rts_async_poster.png) · [GIF](../../docs/media/showcase_cnc_rts_async.gif) · [Report](results/showcase_cnc_rts_async_report.json) · [4-Arm Study](results/rts_cancel_ablation_4arm.json) |
| **2. Pure-Vision `2048` Clear (`Tile 2048`)** | Deterministic `2048` (`seed=2048`, screen pixels only — hidden grid never exposed) | `DeepSeek-V4.1` (Autonomous Pure-Vision Agent) | **CLEARED Tile `2048` (`Score 20,328`)** in **`210.3 s`**: model authors & compiles its own 332-line C99 bitboard planner, then reads every rendered `336×336` JPEG frame live — **`967/967` (`100.00%`) exact 16/16 visual OCR**, **`100.0%`** valid moves | **`218.6 ms`** vision + **`0.27 ms`** tool (`219.0 ms` total) | [MP4](../../docs/media/showcase_b_2048_fast.mp4) · [Poster](../../docs/media/showcase_b_2048_fast_poster.png) · [GIF](../../docs/media/showcase_b_2048_fast.gif) · [C99 Planner](../bench_2048_time/results/model_authored_2048_planner.c) · [Report](../bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) |
| **2b. Direct-Vision `2048` Speedrun (Chrome)** | Unmodified MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (screen pixels only) | `DeepSeek-V4.1` & single-GPU `Inkling-2-Mini` | `DeepSeek-V4.1`: **283 unbroken moves**, score **`2,736`** (tile `256`) at `187 ms` async (`91.0%` valid). `Inkling-2-Mini`: **200 moves**, score **`2,036`** (tile `256`) on 1 GPU — and **`18.4 ms` p50** (`T→128 = 4.38 s`) with 3-GPU interleaved 1-token reflex | **`18.4 ms`** peak 3-GPU reflex · **`187 ms`** Chrome async | [DeepSeek MP4](../../docs/media/showcase_b_2048.mp4) · [Inkling MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Speed Benchmark](../bench_2048_time/README.md) |
| **3. Write, Visually Debug & Play (*Terracotta Bastion*, `30 FPS`)** | 100% model-written multi-wave HTML5 arcade game (2-HP armored bricks, moving patrol bumper, brass power-ups) | `DeepSeek-V4.1` | Wrote V1 (`388` lines in `27.7 s`, `0` console errors) → visually critiqued its own live Chrome screenshot → patched V2 (`+269` real diff lines → `595` lines in `47.5 s`) → played live at **`30 FPS` (`1,122` frames)** for **85 turns**, **score `178`**, **`10` bricks cleared**, **`8×` combo** | **`335.4 ms`** p50 live steering (`1×` real time @ `30 FPS`) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [GIF](../../docs/media/showcase_c_code_debug_play.gif) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure

- **Command & Conquer RTS (`1×` Real Time)**: Runs unmodified HTML5 `command-and-conquer` in headless Chrome with zero clock pausing and a live enemy AI. The model receives only the `640×535` game canvas JPEG (with a faint `100 px` coordinate ruler drawn on the model copy, never shown in the video) — zero unit positions, enemy positions, or hidden map data are ever sent. The telemetry panel on the right side of the video is for viewers only.
- **Pure-Vision `2048` Clear**: Zero hidden state is ever passed to the model or planner. `DeepSeek-V4.1` first writes and unit-tests its own C99 planner on separate seeds (`1–3`), then plays unseen evaluation `seed=2048` purely by performing live pixel OCR on every `336×336` JPEG frame sent over `/v1/realtime`. Ground-truth board state is used strictly offline to verify OCR accuracy (`967/967 = 100.00%`).
- **Write, Debug & Play (*Terracotta Bastion*)**: Zero hand-written game code. `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) from scratch, inspected a real Chrome screenshot of it, wrote an authentic critique of HUD spacing and ball/paddle contrast, generated [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact diff](results/showcase_c_artifacts/v1_to_v2.diff)), and then played its own V2 build live with zero misses.

---

## Reproducing Locally

```bash
# 1. Command & Conquer Live 1x RTS (30 FPS + bidirectional action cancellation & preemption)
python3 benchmarks/sky_showcases/run_cnc_rts_async.py --cancel-mode hybrid --video-fps 30 --max-turns 140 --visual-budget 8192 --out-dir /tmp/run_cnc

# 2. Pure-Vision 2048 Clear (model-authored planner + live pixel perception, zero hidden state)
python3 benchmarks/bench_2048_time/run_2048_vision_agent.py \
  --model deepseek-v41-native --seed 2048 --target-tile 2048 --out-dir /tmp/run_2048_clear

# 2b. Classic Browser 2048 (DeepSeek-V4.1 or Inkling-2-Mini)
python3 benchmarks/sky_showcases/run_b_2048.py --model deepseek-v41-native --out-dir /tmp/run_2048_ds

# 3. Write -> Visually Debug -> Play (Terracotta Bastion @ 30 FPS)
python3 benchmarks/sky_showcases/run_c_code_debug_play.py --play-turns 85 --video-fps 30 --out-dir /tmp/run_code_play

# Compose 1080p MP4 + poster + GIF
python3 benchmarks/sky_showcases/compose_showcases.py \
  --report /tmp/run_cnc/report.json \
  --out-mp4 /tmp/demo_cnc.mp4 \
  --out-poster /tmp/demo_cnc_poster.png \
  --out-gif /tmp/demo_cnc.gif \
  --speed 1.6 --max-out-s 62
```
