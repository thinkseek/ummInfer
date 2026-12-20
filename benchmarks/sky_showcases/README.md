# `ummInfer` Real-Time Computer-Use Showcases (`A` · `B` · `C`)

Three complementary, **100% live-recorded, open-source** benchmarks demonstrating unlimited real-time visual computer use over `ummInfer`'s pure C++20/CUDA `/v1/realtime` server — zero Pro subscriptions, zero hourly quotas, zero screen upload to third-party clouds, and zero fabricated demos.

All three showcases run directly against live native C++/CUDA endpoints (`deepseek-v41-native` and compact single-accelerator `inkling2-native`) using training-free streaming visual memory (*Later-Use Memory*, [Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Summary of Verified Live Results (`Wave 151–153`)

| Showcase | Domain & Real App | Model | Scale & Outcome | Decision Latency (p50) | Media & Raw Logs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A — Hardcore Live `1.0×` RTS** | Unmodified HTML5 [`adityaravishankar/command-and-conquer`](https://github.com/adityaravishankar/command-and-conquer) (Fog of War, Sidebar tech tree, live Nod AI, zero DOM/unit hints, zero clock pause) | `DeepSeek-V4.1` | **180 live turns (`148.1s` at true `1.0×`)**: **`180/180` async completions**, **`80` overlapping turns**, **`41` async error recoveries**, **`96` unique actions** (`13` drags, `7` right-clicks, **`0` `wait`**), **peak `5` GDI buildings** (Construction Yard + **Refinery** + Harvester + 3× Power Plant, full Weapons Factory tech unlocked), full-map fog uncovered, **4 Nod forces destroyed** (`1` structure + `3` units), `$0` quota | **`384.1 ms`** e2e (`367.4 ms` first 40; only **`3`** pauses `>1.5s`, max `1.55s`, **-90.4%** vs Wave 152) | [MP4](../../docs/media/showcase_cnc_rts_async.mp4) · [Poster](../../docs/media/showcase_cnc_rts_async_poster.png) · [GIF](../../docs/media/showcase_cnc_rts_async.gif) · [Report](results/showcase_cnc_rts_async_report.json) |
| **B — Classic `2048` Speedrun** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `DeepSeek-V4.1` | **283 unbroken moves** (`84.5%` valid), **score `2,736`**, **max tile `256`** (recorded video); **Wave 151.1 async**: **67 moves**, **`91.0%` valid**, **score `500`**, `$0` quota | **`454.2 ms`** sync → **`186.8 ms`** async (`p90 245.5 ms`, `185.1 ms` early → `186.9 ms` late) | [MP4](../../docs/media/showcase_b_2048.mp4) · [Poster](../../docs/media/showcase_b_2048_poster.png) · [GIF](../../docs/media/showcase_b_2048.gif) · [Sync Report](results/showcase_b_2048_deepseek_v41_report.json) · [Async Report](results/showcase_b_2048_async_w151_report.json) |
| **B — Classic `2048` (Single-Accelerator)** | Official MIT [`gabrielecirulli/2048`](https://github.com/gabrielecirulli/2048) (pure pixels, zero DOM hints) | `Inkling-2-Mini` | **200 continuous moves** (`80.0%` valid, 5 empty cells still alive at stop), **score `2,036`**, **max tile `256`**, `$0` quota | **`1,745.0 ms`** (`2,038.0 ms` first 50 → **`1,529.8 ms`** last 50) | [MP4](../../docs/media/showcase_b_2048_inkling2.mp4) · [Poster](../../docs/media/showcase_b_2048_inkling2_poster.png) · [Report](results/showcase_b_2048_inkling2_mini_report.json) |
| **C — Live Code → Visual Debug → Play** | 100% model-authored HTML5 game (*Terracotta Bounce*) in live split workspace | `DeepSeek-V4.1` | **Zero hand-written game code**: V1 (`252L` in `22.5s`, `0` errors) → real visual critique of live screenshot → V2 patch (`+196L`, `414L` in `35.2s`) → **65 live async turns** (`55` async completions), **score `158`**, **`10` bricks** | **`598.6 ms`** sync → **`263.3 ms`** async (`min 210.9 ms`, `1.0×` live play) | [MP4](../../docs/media/showcase_c_code_debug_play.mp4) · [Poster](../../docs/media/showcase_c_code_debug_play_poster.png) · [GIF](../../docs/media/showcase_c_code_debug_play.gif) · [Report](results/showcase_c_code_debug_play_report.json) · [V1](results/showcase_c_artifacts/v1_model_authored.html) · [V2](results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Full Disclosure & Honesty Notes

- **Showcase A (`Command & Conquer: Tiberian Dawn` · `1.0×` Real Time · Wave 153 Full-Duplex Async + Core/RTS Skill)**: Runs unmodified open-source HTML5 `command-and-conquer` in headless Chrome at **100% true `1.0×` real time** (zero clock pausing, real Nod AI attacking). The model receives ONLY the `640×535` post-action canvas JPEG with a subtle 100px cyan edge coordinate ruler drawn on the VLM copy (never shown in the recorded video) — zero unit coordinates, enemy coordinates, or hidden map state are ever sent to the VLM. The right-hand Async Telemetry Rail is viewer-only. Multi-second RTS sidebar builds (`Power Plant`, `$2,000` `Refinery`) stay live inside `in_flight_tools` with ticking `elapsed_ms`, surfacing C&C's real `READY` / `placement blocked` / `not_ready` / `$0 insufficient funds` events via `computer.async.result` + `pending_actionable`. Across `180` continuous turns (`148.1s`), `DeepSeek-V4.1` executes `96` unique actions (`13` drags, `7` right-clicks, `0` `wait`), `180/180` async completions, `80` overlapping turns, and `41` async error recoveries (`384.1 ms` p50 e2e, only `4.6s` total `>1.5s` pauses vs `47.8s` before), expanding to **5 GDI buildings** (including Refinery + Harvester unlocking Weapons Factory), uncovering the full map, and destroying **4 Nod targets** (`1` structure + `3` units).
- **Showcase B (`2048`)**: Both models played the unmodified official MIT `gabrielecirulli/2048` purely from rendered screen pixels (window title `"2048"` only; DOM tile counts were read solely for benchmark metrics logging and never passed to the model). Both runs demonstrate flat/improving latency across 200–283 consecutive full-screen frames via streaming visual memory. Playback speeds are explicitly labeled on screen (`2.0×` for `DeepSeek-V4.1`, `4.0×` for single-accelerator `Inkling-2-Mini`).
- **Showcase C (*Terracotta Bounce*)**: **Zero hand-written game code.** `DeepSeek-V4.1` wrote [v1_model_authored.html](results/showcase_c_artifacts/v1_model_authored.html) (`252` lines in `22.5s`) from scratch, inspected a real screenshot of it running in Chrome, produced an authentic critique (*"the ball is a tiny dark-red dot with weak contrast against the cream background, the paddle is a thin dark sliver near the bottom edge..."*), authored [v2_model_upgraded.html](results/showcase_c_artifacts/v2_model_upgraded.html) ([exact unified diff](results/showcase_c_artifacts/v1_to_v2.diff), `+196` lines in `35.2s`), and then played its own V2 build live over the Wave 151.1 async non-blocking pipeline (`263.3 ms` median, down from `598.6 ms` sync, `65` turns, `55` async tool completions, score `158`, `10` bricks cleared).

---

## Reproducing Locally

```bash
# Showcase A — Command & Conquer RTS (Wave 153 Full-Duplex Async + RTS Skill, 1.0x Live)
python3 benchmarks/sky_showcases/run_cnc_rts_async.py --max-turns 180 --visual-budget 8192 --out-dir /tmp/run_a_cnc

# Showcase B — Classic 2048 (DeepSeek-V4.1 or single-accelerator Inkling-2-Mini)
python3 benchmarks/sky_showcases/run_b_2048.py --model deepseek-v41-native --out-dir /tmp/run_b_ds
python3 benchmarks/sky_showcases/run_b_2048.py --model inkling2-native \
  --ws-url "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native" \
  --vlm-w 800 --vlm-h 440 --out-dir /tmp/run_b_ink

# Showcase C — Live Code -> Visual Debug -> Play
python3 benchmarks/sky_showcases/run_c_code_debug_play.py --play-turns 75 --out-dir /tmp/run_c

# Compose 1080p MP4 + poster + GIF
python3 benchmarks/sky_showcases/compose_showcases.py \
  --report /tmp/run_a_cnc/report.json \
  --out-mp4 /tmp/showcase_a.mp4 \
  --out-poster /tmp/showcase_a_poster.png \
  --out-gif /tmp/showcase_a.gif \
  --speed 1.0 --max-out-s 155
```
