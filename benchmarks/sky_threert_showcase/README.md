# Prism Strike — ThreeRT Hardware Path-Traced 3D Flagship Showcase

End-to-end **1× real-time pure-pixel 3D GUI showcase** where `ummInfer` (`DeepSeek-V4.1` & single-H20 `Inkling-2-Mini`, zero DOM / zero accessibility tree / zero coordinates in prompt) builds, plays, catches a live mid-game voice interruption, upgrades, and visually verifies a real-time **Apple Metal hardware path-traced 3D physics game** in [**ThreeRT**](https://github.com/meshy-dev/ThreeRT).

[![Prism Strike — ThreeRT x ummInfer 1x Showcase](../../docs/media/umminfer_realtime_demo_poster.png)](../../docs/media/umminfer_realtime_demo.mp4)

## What Happens Live (Zero DOM · Zero Coordinates in Prompt · 1× Real Time)

1. **Act 1 — Build & 25 ms ThreeRT Bundle**: Live H20 `DeepSeek-V4.1` architects `prism_strike_v1.game.ts` (Obsidian Mirror Chamber: glossy dark floor, facing chrome mirror walls, refractive crystal glass monoliths `ior=1.52`, spinning chrome `TorusKnot`, 5 glowing plasma cores with brushed-gold `Torus` rings, and Rapier 3D glowing shard bursts) and bundles via `ThreeRT/tools/bundle-game.ts` in **`25 ms`** (`395 KiB`).
2. **Act 2 — Live Pure-Pixel 3D Playtest (V1 · Obsidian Mirror Chamber)**: Native Apple Metal hardware path tracing (`threert-render live`, `1280×720`, MetalFX denoised, `2 spp`, `5 bounces`, `35.2 ms` GPU p50) streams raw rendered frames over `/v1/realtime`. `DeepSeek-V4.1` distinguishes the floating plasma spheres from their floor reflections, snipes `core_1` & `core_0`, presses `D` to smoothly orbit the 3D camera around the left crystal monolith, and snipes `core_4` — **`3/3` hits (`100%` accuracy)**.
3. **Act 3 — Mid-Game Full-Duplex Voice Interruption → 41 ms Hot Re-Bundle**: Mid-play voice barge-in asks to transform the scene into a **golden-hour sunset cathedral** with a **full liquid mirror-chrome floor**, **patrolling refractive crystal glass shields** (`ior=1.55`), and **bigger ruby-and-gold physics shard bursts**. Live H20 `DeepSeek-V4.1` streams the upgrade diff (`prism_strike_v2.game.ts`) and re-bundles in **`41 ms`** (`396 KiB`).
4. **Act 4 — Live V2 "Solaris Chrome Cathedral" Playtest & 5/5 Victory Verification**: `DeepSeek-V4.1` clears `core_1`, `core_0`, and `core_4`, orbits right (`D`), has Shot 5 **intercepted mid-air by the patrolling refractive crystal shield (`shield_1`)**, instantly pivots `885 ms` later to shatter unblocked `core_3`, then waits for the glass shield to glide clear and snipes `core_2` (`990 ms`) — triggering the **28-orb golden & ruby Victory Cascade** across the mirror-chrome floor (**`5/5` cores cleared, `Score 1,500`, `905 ms` median latency**).
5. **Bonus Single-H20 `Inkling-2-Mini` Verification**: The compact single-H20 `Inkling-2-Mini` model independently plays V2 purely from streaming path-traced pixels, clearing `3/5` targets in `6` shots (`0` misses; `3` hits + `3` glass-shield blocks with immediate visual adaptation).

## Verified Live Results ([live_run_report.json](live_run_report.json))

| Stage | Model | Bundle | Cleared | Shots / Accuracy | Median Step | Metal HW-RT GPU p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V1 · Obsidian Mirror Chamber** | `DeepSeek-V4.1` | `25 ms` | `3/5` (interrupted live) | `3` shots · **`100%`** (`+` camera orbit `D`) | `1,298 ms` | `35.2 ms` |
| **V2 · Solaris Chrome Cathedral** | `DeepSeek-V4.1` | `41 ms` | **`5/5` (Victory Cascade)** | `6` shots (`5` hits + `1` shield block pivot) | **`905 ms`** | `31.8 ms` |
| **V2 · Solaris Chrome Cathedral** | `Inkling-2-Mini` (Single H20) | `41 ms` | `3/5` (verified) | `6` shots (`3` hits + `3` shield blocks, `0` misses) | `3,305 ms` | `31.9 ms` |

## Reproduce Locally

```bash
# 1. Build ThreeRT native Metal path tracer (https://github.com/meshy-dev/ThreeRT)
export THREERT_ROOT=/path/to/ThreeRT

# 2. Play either game interactively yourself in a native macOS hardware path-traced window:
node "$THREERT_ROOT/tools/bundle-game.ts" benchmarks/sky_threert_showcase/prism_strike_v2.game.ts -o /tmp/prism_v2.js
"$THREERT_ROOT/renderer/target/release/threert-render" play /tmp/prism_v2.js --reconstruction metalfx-denoised

# 3. Run the live ummInfer /v1/realtime streaming-vision loop (DeepSeek-V4.1 + Inkling-2-Mini):
python3 benchmarks/sky_threert_showcase/run_prism_live.py

# 4. Composite the 1080p 30 FPS Screen-Studio showcase video, poster, and README GIF:
python3 benchmarks/sky_threert_showcase/compose_prism_showcase.py
```
