# `ummInfer` Real-Time Computer-Use Showcases

Three complementary, **100% live-recorded, open-source** real-game benchmarks demonstrating unlimited real-time visual computer use over `ummInfer`'s pure C++20/CUDA `/v1/realtime` server — zero Pro subscriptions, zero hourly quotas, zero screen upload to third-party clouds, and zero fabricated demos.

All three showcases run directly against live Hopper H20 endpoints (`deepseek-v41-native` and single-H20 `inkling2-native`) using training-free streaming visual memory (*Later-Use Memory*, Rena Gao).

---

## Summary of Verified Live Results

| Showcase | Domain & Real App | Model | Scale & Outcome | Decision Latency (p50) | Media & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Chrome Dino Run · Live `1.0×`** | Official Chromium [`t-rex-runner`](https://github.com/wayou/t-rex-runner) (pure `<canvas>` pixels, zero DOM access, zero clock pause) | `DeepSeek-V4.1` | **5 consecutive cacti cleared to score 100** on camera at true `1.0×` (`0.0000` static jitter); peak forensic streak **13 consecutive cacti to score 163** (`speed 6.0 → 7.01`), `$0` quota | **`327.5 ms`** e2e (`~282 ms` on server, `2.4 ms` canvas capture, `1.0×` real time) | [MP4](../../docs/media/showcase_dino_1x_live.mp4) · [Poster](../../docs/media/showcase_dino_1x_live_poster.png) · [GIF](../../docs/media/showcase_dino_1x_live.gif) · [Report](results/showcase_dino_1x_live_report.json) · [Peak-163 Forensics](results/showcase_dino_best163_forensics.json) |
| **B — Classic 2048 Speedrun** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `DeepSeek-V4.1` | **283 unbroken moves** (`84.5%` valid), **score 2,736**, **max tile 256**, `69.6 moves/min`, `$0` quota | **`454.2 ms`** (`471.5 ms` first 50 → **`448.9 ms`** last 50 — zero drift!) | [MP4](../../docs/media/showcase_b_2048.mp4) · [Poster](../../docs/media/showcase_b_2048_poster.png) · [Report](results/showcase_b_2048_deepseek_v41_report.json) |
| **B — Classic 2048 (Single-H20)** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `Inkling-2-Mini` (1× H20) | **200 continuous moves** (`80.0%` valid, 5 empty cells still alive at stop), **score 2,036**, **max tile 256**, `$0` quota | **`1,745.0 ms`** (`2,038.0 ms` first 50 → **`1,529.8 ms`** last 50) | [MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Poster](../../docs/media/showcase_b_2048_inkling2_poster.png) · [Report](results/showcase_b_2048_inkling2_mini_report.json) |
| **C — Live Code → Visual Debug → Play** | Model-authored HTML5 game (*Terracotta Bounce*) in live split workspace | `DeepSeek-V4.1` | **100% model-authored** V1 (`259L` in `23.4s`, `0` errors) → real visual critique of live screenshot → V2 patch (`+223L` in `38.8s`) → **75 live visual play turns** (`33 left / 34 right / 8 wait`, max streak `5`), **score 322**, **17 bricks** | **`598.6 ms`** (`1.0×` live play; static HTTP codegen waits trimmed & disclosed) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure & Honesty Notes

- **Chrome Dino Run (`1.0×` Real Time)**: Runs unmodified Chromium `t-rex-runner` in headless Chrome at **100% true `1.0×` real time** (game clock never pauses while the model thinks). The model sees ONLY the downscaled `420×168` JPEG pixels grabbed directly from `.runner-canvas` (`2.4 ms` capture) and plain `window_title="Chrome Dino Run"` — zero obstacle coordinates, distances, or DOM state are ever sent. Ground-truth telemetry from `Runner.instance_` is logged strictly offline into `session_forensics.jsonl`. The recorded video (`showcase_dino_1x_live.mp4`, `15.1s @ 1.0×`) shows Run 6 (`5` consecutive cacti cleared to score `100`, `p50 327.5 ms` e2e / `~282 ms` server, `0.0000` static jitter). A separate verified forensic session (`showcase_dino_best163_forensics.json`) achieved **13 consecutive cacti cleared to score 163** (`p50 333.1 ms`, `speed 6.0 → 7.01`) after a live mid-game user directive.
- **Showcase B (`2048`)**: Both models played the unmodified official MIT `gabrielecirulli/2048` purely from rendered screen pixels (window title `"2048"` only; DOM tile counts were read solely for benchmark metrics logging and never passed to the model). Both runs demonstrate flat/improving latency across 200–283 consecutive full-screen frames via streaming visual memory. Playback speeds are explicitly labeled on screen (`2.0×` for `DeepSeek-V4.1`, `4.0×` for single-H20 `Inkling-2-Mini`).
- **Showcase C (*Terracotta Bounce*)**: **Zero hand-written game code.** `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) (`259` lines) from scratch, inspected a real screenshot of it running in Chrome, produced an authentic critique (*"the ball is tiny and low-contrast against the cream background... HUD text is faint and cramped... paddle looks thin and dark"*), authored [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact unified diff](results/showcase_c_artifacts/v1_to_v2.diff)), and then played its own V2 build live at `1.0×` real time (`598.6 ms` median, `33 left / 34 right / 8 wait`, max identical streak `5`, score `322`, `17` bricks cleared). Only the two static HTTP generation waits (`23.4s` V1 and `38.8s` V2) were trimmed from the video timeline; all live code display, live V1/V2 playback, and all 75 live play turns run at `1.0×` real time.

---

## Reproducing Locally

```bash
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
