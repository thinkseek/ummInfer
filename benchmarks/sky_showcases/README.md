# `ummInfer` Real-Time Computer-Use Showcases

Three complementary, **100% live-recorded, open-source** real-game benchmarks demonstrating unlimited real-time visual computer use over `ummInfer`'s pure C++20/CUDA `/v1/realtime` server — zero Pro subscriptions, zero hourly quotas, zero screen upload to third-party clouds, and zero fabricated demos.

All three showcases run directly against live Hopper H20 endpoints (`deepseek-v41-native` and single-H20 `inkling2-native`) using training-free streaming visual memory (*Later-Use Memory*, Rena Gao).

---

## Summary of Verified Live Results

| Showcase | Domain & Real App | Model | Scale & Outcome | Decision Latency (p50) | Media & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Command & Conquer · Live `1.0×` RTS** | Unmodified HTML5 [`adityaravishankar/command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) (Fog of War, Sidebar tech tree, live Nod AI, zero DOM/unit hints, zero clock pause) | `DeepSeek-V4.1` | **180 live turns (`148.1s` at true `1.0×`)**: **`180/180` async completions**, **`80` overlapping turns**, **`41` async error recoveries**, **`96` unique actions** (`13` drags, `7` right-clicks, **`0` `wait`**), **peak `5` GDI buildings** (Construction Yard + **Refinery** + Harvester + 3× Power Plant, full Weapons Factory tech unlocked), full-map fog uncovered, **4 Nod forces destroyed** (`1` structure + `3` units), `$0` quota | **`384.1 ms`** e2e (`367.4 ms` first 40; only **`3`** pauses `>1.5s`, max `1.55s`, **-90.4%** vs Wave 152) | [MP4](../../docs/media/showcase_cnc_rts_async.mp4) · [Poster](../../docs/media/showcase_cnc_rts_async_poster.png) · [GIF](../../docs/media/showcase_cnc_rts_async.gif) · [Report](results/showcase_cnc_rts_async_report.json) |
| **Chrome Dino Run · Live `1.0×`** | Official Chromium [`t-rex-runner`](https://github.com/wayou/t-rex-runner) (pure `<canvas>` pixels, zero DOM access, zero clock pause) | `DeepSeek-V4.1` | **5 consecutive cacti cleared to score 100** on camera at true `1.0×` (`0.0000` static jitter); peak forensic streak **13 consecutive cacti to score 163** (`speed 6.0 → 7.01`), `$0` quota | **`327.5 ms`** sync → **`155.3 ms`** async (`p90 173.7 ms`, `0.0 ms` main-loop blocking, `2.4 ms` capture) | [MP4](../../docs/media/showcase_dino_1x_live.mp4) · [Poster](../../docs/media/showcase_dino_1x_live_poster.png) · [GIF](../../docs/media/showcase_dino_1x_live.gif) · [Sync Report](results/showcase_dino_1x_live_report.json) · [Async Report](results/showcase_dino_async_w151_report.json) · [Peak-163 Forensics](results/showcase_dino_best163_forensics.json) |
| **B — Classic 2048 Speedrun** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `DeepSeek-V4.1` | **283 unbroken moves** (`84.5%` valid), **score 2,736**, **max tile 256** (sync video); **Wave 151.1 async**: **67 moves**, `91.0%` valid, **score 500**, `$0` quota | **`454.2 ms`** sync → **`186.8 ms`** async (`p90 245.5 ms`, `185.1 ms` early → `186.9 ms` late) | [MP4](../../docs/media/showcase_b_2048.mp4) · [Poster](../../docs/media/showcase_b_2048_poster.png) · [Sync Report](results/showcase_b_2048_deepseek_v41_report.json) · [Async Report](results/showcase_b_2048_async_w151_report.json) |
| **B — Classic 2048 (Single-H20)** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `Inkling-2-Mini` (1× H20) | **200 continuous moves** (`80.0%` valid, 5 empty cells still alive at stop), **score 2,036**, **max tile 256**, `$0` quota | **`1,745.0 ms`** (`2,038.0 ms` first 50 → **`1,529.8 ms`** last 50) | [MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Poster](../../docs/media/showcase_b_2048_inkling2_poster.png) · [Report](results/showcase_b_2048_inkling2_mini_report.json) |
| **C — Live Code → Visual Debug → Play** | Model-authored HTML5 game (*Terracotta Bounce*) in live split workspace | `DeepSeek-V4.1` | **100% model-authored** V1 (`252L` in `22.5s`, `0` errors) → real visual critique of live screenshot → V2 patch (`+196L`, `414L` in `35.2s`) → **65 live async turns** (`55` async tool completions), **score 158**, **10 bricks** | **`598.6 ms`** sync → **`263.3 ms`** async (`min 210.9 ms`, `1.0×` live play) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure & Honesty Notes

- **Command & Conquer RTS (`1.0×` Real Time · Wave 153 Full-Duplex Async + Core/RTS Skill)**: Runs unmodified open-source HTML5 `command-and-conquer` in headless Chrome at **100% true `1.0×` real time** (zero clock pausing, real Nod AI attacking). The model receives ONLY the `640×535` post-action canvas JPEG with a subtle 100px cyan edge coordinate ruler drawn on the VLM copy (never shown in the recorded video) — zero unit coordinates, enemy coordinates, or hidden map state are ever sent to the VLM. The right-hand Wave 153 Async Telemetry Rail is viewer-only. Multi-second RTS sidebar builds (`Power Plant`, `$2,000` `Refinery`) stay live inside `in_flight_tools` with ticking `elapsed_ms`, surfacing C&C's real `READY` / `placement blocked` / `not_ready` / `$0 insufficient funds` events via `computer.async.result` + `pending_actionable`. Across `180` continuous turns (`148.1s`), `DeepSeek-V4.1` executes `96` unique actions (`13` drags, `7` right-clicks, `0` `wait`), `180/180` async completions, `80` overlapping turns, and `41` async error recoveries (`384.1 ms` p50 e2e, only `4.6s` total `>1.5s` pauses vs `47.8s` before), expanding to **5 GDI buildings** (including Refinery + Harvester unlocking Weapons Factory), uncovering the full map, and destroying **4 Nod targets** (`1` structure + `3` units).
- **Chrome Dino Run (`1.0×` Real Time)**: Runs unmodified Chromium `t-rex-runner` in headless Chrome at **100% true `1.0×` real time** (game clock never pauses while the model thinks). The model sees ONLY the downscaled `420×168` JPEG pixels grabbed directly from `.runner-canvas` (`2.4 ms` capture) and plain `window_title="Chrome Dino Run"` — zero obstacle coordinates, distances, or DOM state are ever sent. Ground-truth telemetry from `Runner.instance_` is logged strictly offline into `session_forensics.jsonl`. The recorded video (`showcase_dino_1x_live.mp4`, `15.1s @ 1.0×`) shows Run 6 (`5` consecutive cacti cleared to score `100`, `p50 327.5 ms` e2e / `~282 ms` server, `0.0000` static jitter). A separate verified forensic session (`showcase_dino_best163_forensics.json`) achieved **13 consecutive cacti cleared to score 163** (`p50 333.1 ms`, `speed 6.0 → 7.01`) after a live mid-game user directive.
- **Showcase B (`2048`)**: Both models played the unmodified official MIT `gabrielecirulli/2048` purely from rendered screen pixels (window title `"2048"` only; DOM tile counts were read solely for benchmark metrics logging and never passed to the model). Both runs demonstrate flat/improving latency across 200–283 consecutive full-screen frames via streaming visual memory. Playback speeds are explicitly labeled on screen (`2.0×` for `DeepSeek-V4.1`, `4.0×` for single-H20 `Inkling-2-Mini`).
- **Showcase C (*Terracotta Bounce*)**: **Zero hand-written game code.** `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) (`252` lines in `22.5s`) from scratch, inspected a real screenshot of it running in Chrome, produced an authentic critique (*"the ball is a tiny dark-red dot with weak contrast against the cream background, the paddle is a thin dark sliver near the bottom edge..."*), authored [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact unified diff](results/showcase_c_artifacts/v1_to_v2.diff), `+196` lines in `35.2s`), and then played its own V2 build live over the Wave 151.1 async non-blocking pipeline (`263.3 ms` median, down from `598.6 ms` sync, `65` turns, `55` async tool completions, score `158`, `10` bricks cleared).

---

## Reproducing Locally

```bash
# Command & Conquer RTS — Flagship Wave 152 Full-Duplex Async 1.0x Showcase
python3 benchmarks/sky_showcases/run_cnc_rts_async.py --max-turns 180 --visual-budget 8192 --out-dir /tmp/run_cnc_rts

# Chrome Dino Run — Live 1.0x Real-Time Reflex Benchmark
python3 benchmarks/sky_showcases/run_dino_live.py --max-turns 260 --max-runs 6 --out-dir /tmp/run_dino

# Showcase B — Classic 2048 (DeepSeek-V4.1 or single-H20 Inkling-2-Mini)
python3 benchmarks/sky_showcases/run_b_2048.py --model deepseek-v41-native --out-dir /tmp/run_b_ds
python3 benchmarks/sky_showcases/run_b_2048.py --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --vlm-w 800 --vlm-h 440 --out-dir /tmp/run_b_ink

# Showcase C — Live Code -> Visual Debug -> Play
python3 benchmarks/sky_showcases/run_c_code_debug_play.py --play-turns 75 --out-dir /tmp/run_c

# Compose borderless 1080p MP4 + poster + GIF
python3 benchmarks/sky_showcases/compose_showcases.py \
  --report /tmp/run_c/report.json \
  --out-mp4 /tmp/showcase_c.mp4 \
  --out-poster /tmp/showcase_c_poster.png \
  --out-gif /tmp/showcase_c.gif
```
