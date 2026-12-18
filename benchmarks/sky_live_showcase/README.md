# Sky Live Showcases (1× Real-Time Public-App Suite)

Strictly **1.0× real-time** live demonstrations against **real public web applications** (zero local toy pages, zero speed-up hacks, zero DOM/AX shortcuts), driven end-to-end by `ummInfer`'s pure C++20/CUDA `/v1/realtime` engine on both **`DeepSeek-V4.1`** and the compact single-device **`Inkling-2-Mini`** model.

## Included 1× Real-Time Public-App Showcases

| Showcase | Public App | Model | Live Highlights | Output Clip |
| :--- | :--- | :--- | :--- | :--- |
| **1. Live Music Co-Pilot** | `https://musiclab.chromeexperiments.com/Song-Maker/` | `DeepSeek-V4.1` | Switches to **Synth**, lays down Electronic kick/snare + 20-note riff, hits **Play** with **live Chrome WebAudio capture** (`-15.8 dB`), then handles a **mid-loop voice interrupt** dragging Tempo `120 → 183 BPM` and painting 16 high-octave harmony notes live while playing | [sky_live_song_maker_1x.mp4](../../docs/media/sky_live_song_maker_1x.mp4) |
| **2. Rapid-Fire Reflex** | `https://2048.org/` | `DeepSeek-V4.1` | **`266–330 ms/move`** at strict 1× speed (`44` moves, Score `0 → 204`) stacking bottom-left, then **live mid-game voice interrupt** pivoting the board cleanly to top-right | [sky_live_2048_1x.mp4](../../docs/media/sky_live_2048_1x.mp4) |
| **3. Compact Model Co-Design** | `https://excalidraw.com/` | `Inkling-2-Mini` | Compact single-device model draws `Screen & Mic → Rolling Memory → Virtual Cursor` (zero text overflow) + handles a **mid-drawing voice interrupt** switching to red stroke and adding `Safety Guardrail` live | [sky_live_excalidraw_inkling2_1x.mp4](../../docs/media/sky_live_excalidraw_inkling2_1x.mp4) |

- **Combined 1× Launch Reel**: [docs/media/umminfer_realtime_demo.mp4](../../docs/media/umminfer_realtime_demo.mp4) (`82 s`, `2.39 MB`, live Chrome audio + voice)
- **3-Scene Hero Poster**: [docs/media/umminfer_realtime_poster.png](../../docs/media/umminfer_realtime_poster.png)

## How to Reproduce

```bash
# 1. Run individual 1x live public-app showcases
python3 benchmarks/sky_live_showcase/run_live_showcases.py --only song_maker --model dsv41
python3 benchmarks/sky_live_showcase/run_live_showcases.py --only game_2048 --model dsv41
python3 benchmarks/sky_live_showcase/run_live_showcases.py --only excalidraw --model inkling2

# 2. Cut standalone 1x clips, combined launch reel, GIF, and hero poster
python3 benchmarks/sky_live_showcase/assemble_launch_reel.py
```

## Components
- [run_live_showcases.py](run_live_showcases.py): Real Chrome CDP 20 fps screencast recorder, live `AudioNode.prototype.connect` Chrome WebAudio tap (captures authentic page audio bit-for-bit), and live `/v1/realtime` full-duplex voice-interrupt runner.
- [skydive_compositor.py](skydive_compositor.py): 1.0× `1280×720 @ 24 fps` HUD compositor rendering the luminous AI comet cursor, dual expanding click ripples + target reticle, directional keycap badges, live frosted-glass telemetry pill, RMS-synced voice waveform capsule, and bit-exact synced audio mix.
- [assemble_launch_reel.py](assemble_launch_reel.py): Cuts the standalone clips, 82 s launch reel, README GIF preview, and 3-scene hero poster.
