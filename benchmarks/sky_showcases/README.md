# `ummInfer` Real-Time Computer-Use Showcases (A · B · C)

Three complementary, **100% live-recorded, open-source** benchmarks demonstrating unlimited real-time visual computer use over `ummInfer`'s pure C++20/CUDA `/v1/realtime` server — zero Pro subscriptions, zero hourly quotas, zero screen upload to third-party clouds, and zero fabricated demos.

All three showcases run directly against live Hopper H20 endpoints (`deepseek-v41-native` and single-H20 `inkling2-native`) using training-free streaming visual memory (*Later-Use Memory*, Rena Gao).

---

## Summary of Verified Live Results

| Showcase | Domain & Real App | Model | Scale & Outcome | Decision Latency (p50) | Media & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1 — Creative Studio (`miniPaint`)** | Real [`miniPaint`](https://github.com/viliusle/miniPaint) (open-source Photoshop) | `DeepSeek-V4.1` | **78 turns / 80 pixel GUI actions** — Color Corrections sliders, Effects → Vignette, custom cream Fill picker, `AFTER THE RAIN` title layer | `1,171.5 ms` (`2.0×` playback labeled, `0.00 px` jitter) | [MP4](../../docs/media/showcase_a_minipaint.mp4) · [Poster](../../docs/media/showcase_a_minipaint_poster.png) · [Report](results/showcase_a_minipaint_report.json) |
| **A2 — Video Editor (`FableCut`)** | Real [`FableCut`](https://github.com/ronak-create/FableCut) (open-source Premiere-style NLE) | `DeepSeek-V4.1` | **38 turns / 38 pixel GUI actions** — splits `opening_causeway` clip (`3 → 5` clips on timeline), adds `+ Title` layer, grades `golden_hour` color wheel, starts live playback & annotates Export | **`834.5 ms`** (`1.0×` real time, `0.00 px` jitter) | [MP4](../../docs/media/showcase_a2_fablecut.mp4) · [Poster](../../docs/media/showcase_a2_fablecut_poster.png) · [Report](results/showcase_a2_fablecut_report.json) |
| **B — Classic 2048 Speedrun** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `DeepSeek-V4.1` | **283 unbroken moves** (`84.5%` valid), **score 2,736**, **max tile 256**, `69.6 moves/min`, `$0` quota | **`454.2 ms`** (`471.5 ms` first 50 → **`448.9 ms`** last 50 — zero drift!) | [MP4](../../docs/media/showcase_b_2048.mp4) · [Poster](../../docs/media/showcase_b_2048_poster.png) · [Report](results/showcase_b_2048_deepseek_v41_report.json) |
| **B — Classic 2048 (Single-H20)** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `Inkling-2-Mini` (1× H20) | **200 continuous moves** (`80.0%` valid, 5 empty cells still alive at stop), **score 2,036**, **max tile 256**, `$0` quota | **`1,745.0 ms`** (`2,038.0 ms` first 50 → **`1,529.8 ms`** last 50) | [MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Poster](../../docs/media/showcase_b_2048_inkling2_poster.png) · [Report](results/showcase_b_2048_inkling2_mini_report.json) |
| **C — Live Code → Visual Debug → Play** | Model-authored HTML5 game (*Terracotta Bounce*) in live split workspace | `DeepSeek-V4.1` | **100% model-authored** V1 (`259L` in `23.4s`, `0` errors) → real visual critique of live screenshot → V2 patch (`+223L` in `38.8s`) → **75 live visual play turns** (`33 left / 34 right / 8 wait`, max streak `5`), **score 322**, **17 bricks** | **`598.6 ms`** (`1.0×` live play; static HTTP codegen waits trimmed & disclosed) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure & Honesty Notes

- **Showcase A (`miniPaint`)**: Every click, slider drag, menu selection, color-picker drag, and text input came strictly from `DeepSeek-V4.1` observing `1260×714` JPEG frames (zero DOM selectors leaked). During Stage 4, the model finished setting the custom cream Fill color and placing the `AFTER THE RAIN` title layer (`Text #3`), so the final video explicitly reflects what actually happened (`Color Corrections, Vignette, custom cream Fill & 'AFTER THE RAIN' layer`) without claiming uncompleted steps. Video plays at an explicitly labeled `2.0×` speed (`168.7s` real session → `88.0s` cut).
- **Showcase B (`2048`)**: Both models played the unmodified official MIT `gabrielecirulli/2048` purely from rendered screen pixels (window title `"2048"` only; DOM tile counts were read solely for benchmark metrics logging and never passed to the model). Both runs demonstrate flat/improving latency across 200–283 consecutive full-screen frames via streaming visual memory. Playback speeds are explicitly labeled on screen (`2.0×` for `DeepSeek-V4.1`, `4.0×` for single-H20 `Inkling-2-Mini`).
- **Showcase C (*Terracotta Bounce*)**: **Zero hand-written game code.** `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) (`259` lines) from scratch, inspected a real screenshot of it running in Chrome, produced an authentic critique (*"the ball is tiny and low-contrast against the cream background... HUD text is faint and cramped... paddle looks thin and dark"*), authored [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact unified diff](results/showcase_c_artifacts/v1_to_v2.diff)), and then played its own V2 build live at `1.0×` real time (`598.6 ms` median, `33 left / 34 right / 8 wait`, max identical streak `5`, score `322`, `17` bricks cleared). Only the two static HTTP generation waits (`23.4s` V1 and `38.8s` V2) were trimmed from the video timeline; all live code display, live V1/V2 playback, and all 75 live play turns run at `1.0×` real time.

---

## Reproducing Locally

```bash
# Showcase A — miniPaint Creative Studio Co-Pilot
python3 benchmarks/sky_showcases/run_a_minipaint.py --out-dir /tmp/run_a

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
