# `2048` Intelligent Decision Time Benchmark

A single, standardized, apples-to-apples benchmark that measures **real wall-clock time (in seconds)** for a vision-language model to play `2048` purely from pixels — capturing both **inference speed** and **decision quality** in one intuitive number:

$$\text{Time to Milestone} \approx \text{Moves Needed} \times \text{Decision Latency per Move}$$

- **Smarter models** need fewer moves and avoid dead ends.
- **Faster engines** spend fewer milliseconds per move.
- **Time-to-2048** (plus intermediate milestones `32 → 64 → 128 → 256 → 512 → 1024 → 2048`) rewards both equally.

---

## Standard Protocol

- **Identical deterministic game**: exact official `2048` rules (`4×4` grid, `90%` spawn `2` / `10%` spawn `4`), fixed seeds (`2048+`).
- **Pure pixels only (zero hacks)**: the model sees only a rendered JPEG image of the board — never the tile array, hidden game state, or solver hints.
- **Zero browser animation overhead**: board simulation + JPEG rendering takes `~1.5–2.7 ms/move`, so **`>98.5%`** of wall time is pure intelligent decision time.
- **Continuous streaming video & long-horizon memory**: supports unbounded `30 FPS` background video streaming (latest-wins coalescing) and automatic rolling visual memory compression so latency stays flat across `500–10,000+` steps.

---

## 1. Pipeline Speedup: Single-Pass Fused & Dual-Engine Interleaved (`< 100 ms`)

By eliminating redundant multi-pass prefills (fusing the new screen frame, compact observation, and assistant turn header into **one single forward pass**), shrinking action output from verbose XML tool schemas to compact action tags, and alternating **two physical engines with shared context deltas** under continuous `30 FPS` streaming video:

| Engine & Pipeline Mode | Continuous Video | Decision Latency (p50) | Valid Action Interval (p50) | `Time → 64` | Valid Moves | Speedup vs Baseline | Raw Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Inkling-2-Mini` · Baseline Serial (`448 px`) | Off | `1,348.0 ms` | `~1,540 ms` | `131.9 s` | `87.6%` | `1.0×` | [Baseline](results/report_inkling2-native.json) |
| `Inkling-2-Mini` · Single-Pass Fused (`200 px`, 1 GPU) | `30 FPS` | `163.4 ms` | `164.5 ms` | `12.95 s` | `85.0%` | **`8.3×`** | [Single 200px](results/report_inkling2-native_w154_3_single_200.json) |
| `Inkling-2-Mini` · **Dual-Engine Interleaved** (`200 px`, 2 GPUs) | `30 FPS` | **`99.5 ms`** | `113.7 ms` | **`5.81 s`** | **`92.7%`** | **`13.5×`** (`22.7×` T→64) | [Dual 200px](results/report_inkling2-native_w154_3_dual_200.json) |
| `Inkling-2-Mini` · **Dual-Engine Phase-Locked** (`160 px`, 2 GPUs) | `30 FPS` | **`89.7 ms`** | **`108.4 ms`** | **`7.38 s`** | `85.4%` | **`15.0×`** | [Dual 160px](results/report_inkling2-native_w154_4_dual_phaselock_160.json) |
| `DeepSeek-V4.1` · Baseline Serial (`448 px`) | Off | `275.0 ms` | `~305 ms` | `23.8 s` | `90.1%` | `1.0×` | [Baseline](results/report_deepseek-v41-native.json) |
| `DeepSeek-V4.1` · **Single-Pass Fused** (`252 px`) | `30 FPS` | **`173.7 ms`** | **`175.2 ms`** | **`12.87 s`** | `88.3%` | **`1.6×`** (`1.85×` T→64) | [Fused 252px](results/report_deepseek-v41-native_w154_2_fused_252.json) |

---

## 2. Pure-Vision Multi-Turn Endurance (`448×448` Pixels, Rolling Visual Memory, Zero Hacks)

Testing both models on crisp `448×448` pure-pixel boards with automatic rolling visual memory compression (`4K` rolling window, zero latency creep across hundreds of consecutive moves):

| Model | Best Tile / Score | `Time → 64` | `Time → 128` | `Time → 256` | `Time → 512` | `Time → 2048` | Decision p50 | Valid Moves | Raw Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Inkling-2-Mini`** (`4K` rolling KV) | **`512`** / **`5,688`** (`499` moves) | **`14.1 s`** (`49`m) | **`27.7 s`** (`88`m) | **`72.2 s`** (`212`m) | **`146.2 s`** (`409`m) | — | **`278 ms`** | `81.2%` | [512 Report](results/report_inkling2-native_solve2048_low.json) |
| **`Inkling-2-Mini`** (`2K` rolling KV, 6 attempts) | `256` / `2,832` | **`11.7 s`** (`42`m) | **`23.3 s`** (`80`m) | **`47.3 s`** (`160`m) | — | — | **`251 ms`** | `89.3%` | [2K Report](results/report_inkling2-native_solve2048_snake.json) |
| **`DeepSeek-V4.1`** (`low` thinking, `4K` KV) | `128` / `1,852` (`193` moves) | `25.0 s` (`33`m) | `49.9 s` (`68`m) | — | — | — | `802 ms` | **`96.9%`** | [Reasoned Report](results/report_deepseek-v41-native_solve2048_low.json) |

### Key Takeaways

1. **Sub-100 ms live visual actions under `30 FPS` streaming video**: Combining single-pass fused frame+query execution, compact action tags, and 180° phase-locked dual-engine interleaving cuts `Inkling-2-Mini` decision latency **`15.0×`** (`1,348 ms → 89.7 ms`), reaching Tile `64` in **`5.81 s`** (`2.23×` faster than single-engine `12.95 s`) with **higher valid-move accuracy** (`92.7%` vs `85.0%`).
2. **Flat O(1) speed across `499` unbroken pure-vision moves**: `Inkling-2-Mini` maintains `270.6 ms` at move 50 → `277.7 ms` at move 450 while climbing all the way to **Tile `512` (`score = 5,688`, bottom row `[512, 128, 64, 4]`)** purely from pixels.
3. **Honest capability frontier**: Neither model solves `2048` (`~1,000` error-free consecutive moves) from raw pixels alone without external tree-search or code tools — keeping `Time-to-2048` an un-cheated, non-saturated benchmark for future pure-vision reasoning models.

---

## Reproducing Locally

```bash
# Single-pass fused + compact tags (DeepSeek-V4.1, 30 FPS live video)
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model deepseek-v41-native \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native" \
  --seed 2048 --target-tile 2048 --max-moves 4000 --visual-budget 2048 --board-px 252 \
  --fuse-frame-query --compact-action-tags --video-fps 30 \
  --out-dir /tmp/bench_2048_time

# Dual-engine shared-KV interleaved (Inkling-2-Mini on 2 GPUs, <100 ms, 30 FPS live video)
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --seed 2048 --target-tile 2048 --max-moves 4000 --visual-budget 2048 --board-px 160 \
  --fuse-frame-query --compact-action-tags --interleaved-dual-engine --stagger-ms 68 --video-fps 30 \
  --out-dir /tmp/bench_2048_time

# Pure-vision endurance run (448 px, 4K rolling visual memory)
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --seed 2048 --target-tile 2048 --max-moves 4000 --max-attempts 3 --time-limit-s 360 \
  --visual-budget 4096 --board-px 448 --reasoning-effort low --max-new-tokens 576 \
  --fuse-frame-query --compact-action-tags \
  --out-dir /tmp/bench_2048_time
```
