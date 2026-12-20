# `2048` Intelligent Decision Time Benchmark

A single, standardized, apples-to-apples benchmark that measures **real wall-clock time (in seconds)** for a vision-language model to play `2048` purely from pixels — capturing both **inference speed** and **decision quality** in one intuitive number:

$$\text{Time to Milestone} \approx \text{Moves Needed} \times \text{Decision Latency per Move}$$

- **Smarter models** need fewer moves and avoid dead ends.
- **Faster engines** spend fewer milliseconds per move.
- **Time-to-2048** (plus intermediate milestones `32 → 64 → 128 → 256 → 512 → 1024 → 2048`) rewards both equally.

---

## Standard Protocol

- **Identical deterministic game**: exact official `2048` rules (`4×4` grid, `90%` spawn `2` / `10%` spawn `4`), fixed seeds (`2048`, `2049`, `2050`), up to `3` attempts within a `210 s` cap per model.
- **Pure pixels only**: the model sees only a crisp `448×448` rendered JPEG of the board and the title `"2048"` — never the tile array or hidden game state.
- **Zero browser animation overhead**: board simulation + JPEG rendering takes `~2.7 ms/move`, so **`99.3%–99.8%`** of total wall time is pure intelligent decision time (verified directly in the JSON logs).
- **Identical harness**: both models run on localhost against the exact same server, prompt, and zero-thinking reflex setting (`reasoning_effort="none"`).

---

## Head-to-Head Results (`seed=2048`, `reasoning_effort="none"`, `210 s` cap)

### 1. Direct Single-Game Comparison (Attempt 1 · Exact Same Starting Board & Spawns)

| Model | Solved `2048`? | `Time → 32` | `Time → 64` | `Time → 128` | `Time → 256+` | Decision Speed (p50) | Valid Moves | Pure Decision Time % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4.1`** | No (peak `128`) | **`14.3 s`** (`21` moves) | **`23.8 s`** (`51` moves) | **`40.4 s`** (`93` moves) | — | **`275 ms`** | **`90.1%`** | `99.3%` |
| **`Inkling-2-Mini`** | No (peak `128`) | `45.6 s` (`28` moves) | `131.9 s` (`73` moves) | `188.6 s` (`113` moves) | — | `1,348 ms` | `87.6%` | `99.8%` |

### 2. Best Across All Attempts (Up to 3 Attempts / `210 s` Cap)

| Model | Attempts Run | Best Tile / Score | Fastest `Time → 32` | Fastest `Time → 64` | Fastest `Time → 128` | Solved `2048`? | Raw Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1`** | `3` | `128` / `1,548` | **`12.1 s`** (`22` moves) | **`18.1 s`** (`40` moves) | **`36.6 s`** (`82` moves) | No | [report_deepseek-v41-native.json](results/report_deepseek-v41-native.json) |
| **`Inkling-2-Mini`** | `1` (hit `210 s` cap) | `128` / `1,052` | `45.6 s` (`28` moves) | `131.9 s` (`73` moves) | `188.6 s` (`113` moves) | No | [report_inkling2-native.json](results/report_inkling2-native.json) |

### Key Takeaways

1. **`DeepSeek-V4.1` is `4.7×` faster to reach Tile `128` (`40.4 s` vs `188.6 s`) and `5.5×` faster to reach Tile `64` (`23.8 s` vs `131.9 s`)** on the exact same board — combining `4.9×` faster per-move latency (`275 ms` vs `1,348 ms`) with higher move efficiency (`93` vs `113` moves).
2. **Honest baseline ceiling**: in pure zero-thinking reflex mode (`reasoning_effort="none"`), **neither model solves `2048` yet** from raw pixels (both plateau around `128` before breaking their corner strategy). That makes `Time-to-2048` an ideal non-saturated north-star benchmark for tracking future visual reasoning and speed gains.

---

## Reproducing Locally

```bash
# Run DeepSeek-V4.1
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model deepseek-v41-native \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native" \
  --seed 2048 --target-tile 2048 --max-attempts 3 --time-limit-s 210 \
  --out-dir /tmp/bench_2048_time

# Run Inkling-2-Mini
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --seed 2048 --target-tile 2048 --max-attempts 3 --time-limit-s 210 \
  --out-dir /tmp/bench_2048_time

# Print comparison table
python3 benchmarks/bench_2048_time/run_bench_2048.py --compare \
  /tmp/bench_2048_time/report_deepseek-v41-native.json \
  /tmp/bench_2048_time/report_inkling2-native.json
```
