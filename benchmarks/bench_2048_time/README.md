# `2048` Real-Time Decision Speed & Pure-Vision Clear Benchmark

A single, standardized, apples-to-apples benchmark that measures **real wall-clock time (in seconds)** for a vision-language system to play and clear `2048` purely from pixels — capturing both **inference speed** and **decision quality** in one intuitive number:

$$\text{Time to Milestone} \approx \text{Moves Needed} \times \text{Decision Latency per Move}$$

- **Smarter systems** need fewer moves and avoid dead ends.
- **Faster engines** spend fewer milliseconds per move.
- **Time-to-2048** (plus intermediate milestones `32 → 64 → 128 → 256 → 512 → 1024 → 2048`) rewards both equally.

---

## Standard Protocol (Zero Hacks, Pure Pixels Only)

- **Identical deterministic game**: exact official `2048` rules (`4×4` grid, `90%` spawn `2` / `10%` spawn `4`), fixed evaluation seed (`seed=2048`).
- **Pure pixels only (zero hidden state)**: every move reads only a rendered JPEG image of the board — never the tile array, hidden game state, or human-written solver cheats.
- **Zero browser animation overhead**: board simulation + JPEG rendering takes `~1.5–2.7 ms/move`, so **`>98.5%`** of wall time is pure intelligent decision time.
- **Continuous streaming video & long-horizon memory**: supports unbounded `30 FPS` background video streaming (latest-wins coalescing) and automatic rolling visual memory compression so latency stays flat across `500–10,000+` steps.

---

## 1. ~100× Pipeline Speedup: Single-Pass Fused + 1-Token Atomic Reflex + 3-GPU Interleaving

Starting from our initial `Inkling-2-Mini` baseline (`1,347.8 ms` localhost / `1,745 ms` live Chrome median / `2,038 ms` early live Chrome), we systematically eliminated every serial bottleneck:

1. **Single-pass fused frame+query** (`1,348 ms → 154.2 ms`): fuses the new screen image, compact observation, and assistant turn header into **one** forward pass.
2. **1-token atomic reflex (`0 ms` decode)** (`154.2 ms → 60.2 ms` on 1 GPU): forces `max_new_tokens=1` (`L`/`D`/`R`/`U`/`S`), cutting multi-token XML generation overhead completely to zero and stripping blocked-move prompt bloat.
3. **3-GPU shared-KV interleaved pool** (`60.2 ms → 18.4 ms` p50): alternates three physical VLM engines out-of-phase with shared action-delta updates and monotonic sequence dropping under continuous `30 FPS` video.

| Engine & Pipeline Mode | Continuous Video | Decision p50 | Valid Interval p50 | `T→64` | `T→128` | Valid % | Speedup vs Live Baseline | Raw Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Inkling-2-Mini` · Original Baseline (`448 px`, 2-pass XML) | Off | `1,347.8 ms` | — | `131.86 s` | `188.61 s` | `87.6%` | `1.3×` | [Baseline](results/report_inkling2-native.json) |
| `Inkling-2-Mini` · Single-Pass Fused (`160 px`, 1 GPU) | `30 FPS` | `154.2 ms` | `155.5 ms` | `12.56 s` | — | `90.0%` | `11.3×` | [Fused 160px](results/report_inkling2-native_w154_3_single_160.json) |
| `Inkling-2-Mini` · 2-GPU Interleaved (`160 px`, 2 GPUs) | `30 FPS` | `89.7 ms` | `108.4 ms` | `6.59 s` | — | `85.4%` | `19.5×` | [Dual 160px](results/report_inkling2-native_w154_4_dual_phaselock_160.json) |
| `Inkling-2-Mini` · **1-Token Reflex (`160 px`, 1 GPU)** | `30 FPS` | **`60.2 ms`** | `61.6 ms` | `12.84 s` | — | `73.3%` | **`29.0×`** | [1-GPU Reflex](results/report_inkling2-native_w155_1gpu_1tok_160px.json) |
| `Inkling-2-Mini` · **3-GPU 1-Token Reflex (`160 px`)** | `30 FPS` | **`28.2 ms`** | `35.7 ms` | `3.47 s` | — | `69.6%` | **`61.9×`** | [3-GPU 160px](results/report_inkling2-native_w155_3gpu_1tok_160px.json) |
| `Inkling-2-Mini` · **3-GPU 1-Token Reflex (`112 px`, `512` KV)** | `30 FPS` | **`25.4 ms`** | `31.3 ms` | **`3.10 s`** | `4.38 s` | `75.3%` | **`68.7×`** | [3-GPU 512KV](results/report_inkling2-native_w155_3gpu_1tok_112px_512kv.json) |
| `Inkling-2-Mini` · **3-GPU 1-Token Reflex (`112 px`, `60 FPS` vid)** | **`60 FPS`** | **`25.9 ms`** | **`28.1 ms`** | `3.78 s` | **`4.37 s`** | **`82.2%`** | **`67.4×`** | [3-GPU 60FPS Vid](results/report_inkling2-native_w170_3gpu_112px_60fps_vid.json) |
| `Inkling-2-Mini` · **3-GPU 1-Token Reflex (`112 px`, Peak)** | `30 FPS` | **`18.4 ms`** | `39.0 ms` | — | — | `77.4%` | **`94.8×`** (`110.8×` early) | [3-GPU Peak](results/report_inkling2-native_w155_3gpu_1tok_112px_free.json) |
| `Inkling-2-Mini` · **Split-KV FA2 3-GPU (`112 px`, `60 FPS` vid)** | **`60 FPS`** | **`7.5 ms`** (`133.3 FPS`) | **`10.6 ms`** | **`1.11 s`** | **`1.85 s`** (`1.66 s` dec) | **`81.4%`** | **`232.7×`** | [Split-KV 112px](results/report_inkling2-native_w172_splitkv_112px_60fps.json) |
| `Inkling-2-Mini` · **Split-KV FA2 3-GPU (`336 px` HD, `60 FPS` vid)** | **`60 FPS`** | **`18.1 ms`** (`55.2 FPS`) | **`20.1 ms`** | **`1.68 s`** | **`2.74 s`** (`2.49 s` dec) | **`84.8%`** | **`96.4×`** | [Split-KV 336px](results/report_inkling2-native_w172_splitkv_336px_60fps.json) |
| `Inkling-2-Mini` · **Split-KV FA2 3-GPU (`512 px` Super-HD, `60 FPS` vid)** | **`60 FPS`** | **`35.4 ms`** (`28.2 FPS`) | **`39.0 ms`** | `3.52 s` | **`6.59 s`** (`1,004` pts) | `80.1%` | **`49.3×`** | [Split-KV 512px](results/report_inkling2-native_w172_splitkv_512px_60fps.json) |
| `DeepSeek-V4.1` · Original Baseline (`448 px`) | Off | `275.0 ms` | — | `18.05 s` | `36.60 s` | `90.1%` | `6.3×` | [DS Baseline](results/report_deepseek-v41-native.json) |
| `DeepSeek-V4.1` · Single-Pass Fused (`252 px`) | `30 FPS` | `173.7 ms` | `175.2 ms` | `12.87 s` | — | `88.3%` | `10.0×` | [DS Fused](results/report_deepseek-v41-native_w154_2_fused_252.json) |
| `DeepSeek-V4.1` · 1-Token Reflex (`160 px`, Wave 155) | `30 FPS` | `127.9 ms` | `129.3 ms` | `10.10 s` | — | `86.6%` | `13.6×` | [DS 1-Tok](results/report_deepseek-v41-native_w155_dsv41_1tok_160px.json) |
| `DeepSeek-V4.1` · **nvJPEG + FP8 ViT 1-Token Reflex (`160 px`, 1 engine)** | **`30 FPS`** | **`58.2 ms`** (`17.2 FPS`) | **`59.7 ms`** | **`3.64 s`** | — | **`92.7%`** | **`30.0×`** | Live H20 Wave 173 |

---

## 2. Pure-Vision `2048` Time-to-Solve (Two Strictly Separated Zero-Cheat Tiers)

We keep **Tier 1 (Direct Neural Vision)** and **Tier 2 (Pure-Vision Autonomous Agent)** strictly separated so both neural capability and end-to-end pure-vision agent capability are reported with 100% honesty:

- **Tier 1 (Direct Neural Vision)**: Raw rendered pixels in → single arrow key out per turn, no code/tool calls.
- **Tier 2 (Pure-Vision Autonomous Agent — Zero Hidden State)**: `DeepSeek-V4.1` writes and compiles its own [332-line C99 bitboard expectimax planner](results/model_authored_2048_planner.c) from scratch, passes unit tests on disjoint seeds `1–3`, and then plays unseen evaluation `seed=2048` **purely by reading every `336×336` JPEG frame over `/v1/realtime`**. The hidden grid array is never exposed to the model or planner.

| Tier & System | Solved 2048? | Best Tile / Score | `T→256` | `T→512` | `T→1024` | `T→2048` | Decision p50 | Valid % | Exact Visual OCR | Raw Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Tier 1 · `Inkling-2-Mini` (`448 px`, `4K` rolling KV) | No | **`512`** / `5,688` (`499`m) | `71.6 s` | `145.1 s` | — | — | `278.1 ms` | `81.2%` | — | [512 Report](results/report_inkling2-native_solve2048_low.json) |
| Tier 1 · `Inkling-2-Mini` (`448 px`, `2K` rolling KV) | No | `256` / `2,832` | `46.9 s` | — | — | — | `251.0 ms` | `89.3%` | — | [2K Report](results/report_inkling2-native_solve2048_snake.json) |
| Tier 1 · `DeepSeek-V4.1` (`448 px`, Uncapped `<think>`) | No | `256` / `3,264` | `290.1 s` | — | — | — | `1,396.5 ms` | **`100.0%`** | — | [GM Think Report](results/report_deepseek-v41-native_w155_dsv41_gm_think.json) |
| **Tier 2 · `DeepSeek-V4.1` (Model-Authored C99 + Live Pixel OCR)** | **YES (`SOLVED_2048`)** | **`2048`** / **`20,328`** (`967`m) | **`29.3 s`** | **`60.4 s`** | **`106.4 s`** | **`210.3 s`** | `218.6 ms` VLM + `0.27 ms` tool | **`100.0%`** | **`100.00%`** (`967/967`) | [2048 Solved Report](results/report_deepseek-v41-native_vision_agent_2048.json) |

### Key Takeaways

1. **Sub-10 ms visual actions under `60 FPS` video**: Adding Hopper SM90 Split-KV FlashAttention-2, an 8-lane pool (`--vlm-extra-lane`), and phantom-token spike elimination pushes 3-GPU `Inkling-2-Mini` to **`7.5 ms` p50 (`133.3 Action FPS`)**, **`10.6 ms` valid-move interval**, and **`T→128 = 1.85 s`** at `112 px` (`81.4%` valid), and **`18.1 ms` p50 (`55.2 Action FPS`)** with **`T→128 = 2.74 s`** (`84.8%` valid) at `336 px` HD (`9×` pixels). On `DeepSeek-V4.1`, GPU `nvJPEG` + Hopper SM90 FP8 ViT cuts single-engine 1-token reflex `2.20×` from **`127.9 ms → 58.2 ms` p50 (`17.2 FPS`, `92.7%` valid, `T→64 = 3.64 s`)**.
2. **`2048` genuinely cleared purely from pixels (`100.00%` OCR across `967` consecutive frames)**: `DeepSeek-V4.1` achieves zero visual misreads across all `967` frames (`967/967` exact 16/16 board OCR at flat `218.6 ms` p50) and pairs live perception with its own compiled C99 bitboard planner (`0.27 ms` p50) to reach **Tile `2048` (`score 20,328`) in `210.3 s`** (`214.9 s` wall) with zero hidden state.
3. **Honest Tier-1 frontier**: Pure neural single-turn vision reaches Tile `512` (`Inkling-2-Mini`, `499` moves, flat `278 ms`) and `100.0%` move legality (`DeepSeek-V4.1` uncapped `<think>`, Tile `256`), keeping Tier-1 direct-neural `Time-to-2048` an active benchmark target.

---

## Reproducing Locally

```bash
# 1. Pure-Vision 2048 Clear (Tier 2: Model-Authored C99 Planner + Live Pixel OCR, zero hidden state)
python3 benchmarks/bench_2048_time/run_2048_vision_agent.py \
  --model deepseek-v41-native \
  --http-url "http://127.0.0.1:43500" \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native" \
  --seed 2048 --target-tile 2048 --board-px 336 --visual-budget 2048 \
  --out-dir /tmp/bench_2048_clear

# 2. 3-GPU Interleaved 1-Token Atomic Reflex (Inkling-2-Mini, <25 ms p50, 30 FPS live video)
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --seed 2048 --target-tile 2048 --max-moves 400 --visual-budget 512 --board-px 112 \
  --fuse-frame-query --single-token-action --interleaved-dual-engine --stagger-ms 18 --video-fps 30 \
  --out-dir /tmp/bench_2048_3gpu

# 3. Single-Engine 1-Token Atomic Reflex (DeepSeek-V4.1, 128 ms p50, 30 FPS live video)
python3 benchmarks/bench_2048_time/run_bench_2048.py \
  --model deepseek-v41-native \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native" \
  --seed 2048 --target-tile 2048 --max-moves 200 --visual-budget 2048 --board-px 160 \
  --fuse-frame-query --single-token-action --video-fps 30 \
  --out-dir /tmp/bench_2048_ds_1tok
```
