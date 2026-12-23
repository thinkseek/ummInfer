# ummInfer 6-Axis Real-Time Vision & Action Benchmark Suite

One unified, reproducible evaluation suite measuring **real-time visual reaction speed**, **pure-vision 2048 completion**, **high-frequency office workflows**, **live unpaused real-time strategy**, **autonomous code-debug-play**, and **million-token long-horizon precision**. Every single metric below is automatically compiled from real live JSON run logs — zero simulated numbers and zero hidden-state shortcuts.

> **Headline Results**: Peak **`7.5 ms` p50** action latency under continuous 30 FPS video (**`232.7×`** faster than our initial live showcase, **`179.7×`** faster than localhost baseline) · Pure-Vision 2048 Cleared: **`YES (Tile 2048)`** (`100.00%` exact 16/16 OCR) · Enterprise Office Marathon: **`67` continuous steps, `34/34` checks PASSED, `4/4` real files exported** · Live 1× RTS: **`MISSION ACCOMPLISHED`** · Code-Debug-Play: **`STAGE CLEARED (Wave 1 -> Wave 2)`**.

## Axis 1 — Ultra-Low-Latency Action Cadence Under Continuous 30 FPS Video

| Configuration | Decision p50 | Valid Interval p50 | Speedup vs Live Baseline | Valid % | T→64 (s) | T→128 (s) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Inkling-2-Mini (Original Baseline) | **1347.8 ms** | — | **1.3×** | 87.6% | 131.86s | 188.61s | 2-pass ingest+query, 13-token XML |
| Inkling-2-Mini (Single-Pass Fused, 1 GPU) | **154.2 ms** | 155.5 ms | **11.3×** | 90.0% | 12.56s | — | Fused frame+query, 30 FPS video |
| Inkling-2-Mini (2-GPU Interleaved) | **89.7 ms** | 108.4 ms | **19.5×** | 85.4% | 6.59s | — | 2 physical GPUs, 180° phase-lock, 30 FPS video |
| Inkling-2-Mini (1-Token Reflex, 1 GPU) | **60.2 ms** | 61.6 ms | **29.0×** | 73.3% | 12.84s | — | max_new_tokens=1 (0 ms decode), 30 FPS video |
| Inkling-2-Mini (3-GPU 1-Token Reflex, 160px) | **28.2 ms** | 35.7 ms | **61.9×** | 69.6% | 3.47s | — | 3 GPUs interleaved, T->64 in 3.47s |
| Inkling-2-Mini (3-GPU 1-Token Reflex, 112px 512KV) | **25.4 ms** | 31.3 ms | **68.7×** | 75.3% | 3.10s | 4.38s | 3 GPUs, T->128 in 4.38s (21.2 moves/s) |
| Inkling-2-Mini (3-GPU 1-Token Reflex, 112px Peak) | **18.4 ms** | 39.0 ms | **94.8×** | 77.4% | — | — | 3 GPUs peak cadence (Wave 155, 30 FPS vid) |
| Inkling-2-Mini (3-GPU 1-Token Reflex, 112px 60 FPS vid) | **25.9 ms** | 28.1 ms | **67.4×** | 82.2% | 3.25s | 3.80s | Wave 170 60 FPS video, 28.1 ms valid interval |
| Inkling-2-Mini (Split-KV FA2 3-GPU, 112px 60 FPS vid) | **7.5 ms** | 10.6 ms | **232.7×** | 81.4% | 1.23s | 1.66s | Wave 172 Split-KV FA2: 133.3 Action FPS, T->128 in 1.85s wall |
| Inkling-2-Mini (Split-KV FA2 3-GPU, 336px HD 60 FPS vid) | **18.1 ms** | 20.1 ms | **96.4×** | 84.8% | 1.44s | 2.49s | Wave 172 9x pixels HD: 55.2 Action FPS, 84.8% valid, T->128 in 2.74s |
| Inkling-2-Mini (Split-KV FA2 3-GPU, 512px Super-HD 60 FPS vid) | **35.4 ms** | 39.0 ms | **49.3×** | 55.7% | 2.68s | 6.05s | Wave 172 20.9x pixels Super-HD: 28.2 Action FPS, T->128 in 6.59s |
| DeepSeek-V4.1 (Baseline) | **275.0 ms** | — | **6.3×** | 90.1% | 18.05s | 36.60s | 2-pass ingest+query |
| DeepSeek-V4.1 (Single-Pass Fused) | **173.7 ms** | 175.2 ms | **10.0×** | 88.3% | 12.87s | — | Fused frame+query |
| DeepSeek-V4.1 (1-Token Reflex, 30 FPS) | **127.9 ms** | 129.3 ms | **13.6×** | 86.6% | 10.10s | — | max_new_tokens=1 (0 ms decode), 86.6% valid |

## Axis 2 — Pure-Vision 2048 Time-to-Solve (Zero Hidden State, Pixels Only)

We report two strictly separated, zero-cheat tiers:
- **Tier 1 (Direct Neural Vision)**: Raw pixels in → single arrow key out per turn.
- **Tier 2 (Autonomous Pure-Vision Agent)**: The model writes and compiles its own planner from scratch, then plays the evaluation seed purely by reading every 4×4 board state from rendered JPEG pixels (the hidden grid array is never exposed).

| Tier & System | Solved 2048? | Peak Tile / Score | Decision p50 | Valid % | Visual OCR 16/16 | T→256 / T→512 / T→1024 / T→2048 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 · Inkling-2-Mini (Pure Vision Direct, 4K Rolling KV, 448px) | No | `512` / `5,688` | 278.1 ms | 81.2% | — | 71.6s / 145.1s / — / — |
| Tier 1 · Inkling-2-Mini (Pure Vision Direct, 2K Rolling KV, 448px) | No | `256` / `2,832` | 251.0 ms | 89.3% | — | 46.9s / — / — / — |
| Tier 1 · DeepSeek-V4.1 (Pure Vision Uncapped <think>, 448px) | No | `256` / `3,264` | 1396.5 ms | 100.0% | — | 290.1s / — / — / — |
| **Tier 2 · DeepSeek-V4.1 (Model-Authored C99 Planner + Live Pixel Perception, Zero Hidden State)** | **YES (SOLVED 2048)** | **`2048` / `20,328`** | 218.6 ms VLM + 0.27 ms tool | 100.0% | **100.00%** | **29.3s / 60.4s / 106.4s / 210.3s** |

## Axis 3, 4, 5 & 6 — Office Workflows, Live RTS, Autonomous Code-Debug-Play & Million-Token Precision

| Axis | Benchmark | Key Measured Outcome | Latency / Scale |
| :--- | :--- | :--- | :--- |
| **Axis 3 · Enterprise Office Delivery** | 5-Module Q4 Board Close & Release Delivery (>50 Steps, 30 FPS Live Video, 4 Real Exported Files) | **`67` continuous steps PASSED** (`34/34` checks, `4/4` real files exported on disk, live mid-task steer + wire/email safety stops) | **`472.1 ms`** p50 (`1,622` frames @ `30 FPS`, `102.7s` wall) |
| **Axis 3b · Multi-Media Keynote Studio** | 10-Slide Multi-Media Keynote Studio (Terminal FFmpeg + Matplotlib + Drag-and-Drop + PPTX + LibreOffice Visual QA) | **`14/14` PASSED**: `10` slides (`1.45 MB` PPTX + PDF, `6` images, `3` embedded MP4s), `4` GUI drags + `1` slide reorder, V1→V2 LibreOffice Visual QA **`10/10` approved** | `32` GUI turns + terminal coding (`1,021` frames @ `30 FPS`) |
| **Axis 4 · Real-Time Strategy** | Command & Conquer: Tiberian Dawn (Brutal 18-Target Fortress Assault, 1.0x Real-Time, Unpaused, 30 FPS Live Video) | **MISSION ACCOMPLISHED (`18/18` Nod destroyed, `0B/0T/0U` remaining)**, `326` live turns, `325` async actions (`118` overlapping, `25` preemptions, `32` world invalidations, max dead-click streak `3` vs `16` before), peak `4B/11U` | **`2075.4 ms`** p50 (`18,933` frames @ `30 FPS`, max `3` in-flight) |
| **Axis 5 · Code-Debug-Play** | Write HTML5 Game From Scratch -> Live Visual Inspection & Diff Upgrade -> 30 FPS Live Play to Stage Clear | **STAGE CLEARED (`21/21` bricks → Wave `2`)**, V1 `338` lines (`27.0s`) → V2 `+210` diff lines (`44.4s`), `0` console errors, score `548` (`1` power-up caught) | **`336.4 ms`** p50 live steering (`241` turns, `3,354` frames @ `30 FPS`) |
| **Axis 5b · 3D WebGL Game Dev → Debug → Boss Win** | Solstice Vanguard 3D (Three.js WebGL2, 3 rounds V1→V2→V3, 30 FPS live play) | **BOSS DEFEATED (VICTORY)**: V1 `854L` → V2 `+192L` → V3 `+168L` (`0` errors across all 3 builds, `60 fps`), `0` deaths in V3 Boss clear (`9` kills, score `1280`) | **`427.5 ms`** p50 live 3D combat (`79` turns across 3 rounds, `710` frames @ `30 FPS`) |
| **Axis 6 · Long-Horizon Memory** | 10-Act Desktop Marathon (1.79M Logical Tokens) | **`10/10` acts passed**, `926` steps, `2,201` commands, `0` KV budget violations | **`1,786,722` logical tokens**, `2,041` rolling compactions |

## Full-Duplex Action Cancellation & Preemption — 4-Arm Controlled Ablation (30 FPS Live RTS)

To solve systemic uncancellable actions (e.g., repeatedly clicking a spot where a friendly RTS unit already died), we combine **Natural Channel Preemption** (newer `motor` commands supersede older in-flight `motor` commands without killing orthogonal `io` build jobs), **World-State Precondition Invalidation** (`status="invalidated"` when the target dies or placement is blocked), and **Explicit Model-Triggered `cancel_action`** (single-turn cancel + re-execute). Controlled 55-turn live runs at continuous `30 FPS`:

| Experimental Arm | Decision p50 | 30 FPS Frames | Natural Preemptions | World Invalidations | Wasted Dead Clicks (Max Streak) | Base / Kills |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A_none_baseline** — Fire-and-forget baseline (no preemption, no invalidation) | **355.9 ms** | 1,136 | 0 | 0 | 1 (max `1`) | `2B/3U` · `1` kill |
| **B_natural_preempt** — Natural motor-channel preemption + TTL lease | **328.9 ms** | 1,179 | 2 | 0 | 0 (max `0`) | `2B/3U` · `1` kill |
| **C_preempt_invalidate** — Natural preemption + world-state precondition invalidation | **378.2 ms** | 1,267 | 2 | 5 | 4 (max `1`) | `2B/3U` · `1` kill |
| **D_hybrid_full** — Full Hybrid (io/motor channel preemption + world invalidation + model cancel_action) | **446.0 ms** | 1,326 | 2 | 20 | 1 (max `1`) | `2B/3U` · `1` kill |

## Reproducing the Scoreboard

```bash
python3 benchmarks/eval_suite/run_eval_suite.py --aggregate
```
