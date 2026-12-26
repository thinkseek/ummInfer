# ViZDoom Embodied Benchmark

Standardized evaluation of the `ummInfer` full-duplex control-plane harness on all 7 official unmodified [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (`v1.3.3`) scenarios. Zero custom maps, zero game-state reads, and zero pausing while the model thinks.

## Protocol

- **Observation**: Raw RGB screen frames (`320x240` JPEG) plus HUD health and ammo integers.
- **Actuation**: Standard keyboard verbs (`<sky_cmd>press ...</sky_cmd>`) mapped strictly to each scenario's official button set on an unpaused `35 Hz` clock (`4`-tic action quantum).
- **Arms**: `duplex` enables `visual_shared` KV, `fuse_frame_query=true`, `async_tools=true`, and pipelined motor overlap. `blocking` sends an unfused frame upload followed by a separate feedback turn while the agent idles during round-trip latency.
- **Seeds**: Fixed seeds `101` and `202` (`14` episodes per arm, `56` total episodes across both hardware tiers).

## Headline Summary

| Hardware Tier | Harness Mode | VRAM | Median Decision p50 | Total Kills | Mean Reward |
| --- | --- | --- | --- | --- | --- |
| `4x H20` (`DeepSeek-V4.1`) | **Full-Duplex** | `329 GiB` | `323.9 ms` | **`33`** | **`+107.0`** |
| `4x H20` (`DeepSeek-V4.1`) | Turn-Based Blocking | `329 GiB` | `389.0 ms` | `23` | `+47.5` |
| `1x H20` (`Inkling-2-Mini`) | **Full-Duplex** | `33.1 GiB` | **`410.3 ms`** | **`29`** | `+5.6` |
| `1x H20` (`Inkling-2-Mini`) | Turn-Based Blocking | `33.1 GiB` | `1,421.0 ms` | `27` | `+24.7` |

Full-duplex cuts median decision latency by `3.46x` on single-GPU `Inkling-2-Mini` (`1,421 ms` to `410 ms`) and raises `DeepSeek-V4.1` mean reward by `2.25x` (`+47.5` to `+107.0`) and total kills by `43%` (`23` to `33`).

## Per-Scenario Results

Mean reward, kills, and median latency across seeds `101` and `202` ([DeepSeek-V4.1 JSON](results/vizdoom_dsv41.json), [Inkling-2-Mini JSON](results/vizdoom_inkling2_1gpu.json)):

| Scenario | `4x H20` Duplex | `4x H20` Blocking | `1x H20` Duplex | `1x H20` Blocking |
| --- | --- | --- | --- | --- |
| `basic` (reward / kills) | `-114.5` / `1.0` | `-153.0` / `0.5` | `-355.0` / `0.0` | `-153.5` / `0.5` |
| `defend_the_center` (reward / kills) | `0.0` / `1.0` | `0.0` / `1.0` | `0.0` / `1.0` | `-0.5` / `0.5` |
| `defend_the_line` (reward / kills) | **`+13.5` / `14.5`** | `+9.0` / `10.0` | **`+12.5` / `13.5`** | `+11.5` / `12.5` |
| `deadly_corridor` (reward) | `-79.2` | `-66.9` | `-88.4` | `-105.8` |
| `health_gathering` (reward) | **`+540.0`** | `+284.0` | **`+332.0`** | `+284.0` |
| `my_way_home` (reward) | `+0.4` (`64` tics clear) | `+0.4` (`90` tics clear) | `+0.4` (`138` tics clear) | `+0.4` (`173` tics clear) |
| `take_cover` (survival tics) | **`389.0`** | `259.0` | `137.5` | `137.0` |

## Capability Boundary

Single-GPU `Inkling-2-Mini` (`33.1 GiB`) nearly matches `4x H20` `DeepSeek-V4.1` on rapid target engagement (`13.5` vs `14.5` kills in `defend_the_line`, `1.0` vs `1.0` in `defend_the_center`, same vest clear rate in `my_way_home`). It trails on fine lateral alignment (`basic`), sustained medkit routing (`health_gathering`), and projectile dodging (`take_cover`). Both models fail zero-shot on `deadly_corridor` crossfire without task-specific training.

## Reproduction

```sh
pip install vizdoom websockets pillow numpy

python3 benchmarks/vizdoom_bench/run_vizdoom_benchmark.py \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=inkling2-native" \
  --model inkling2-native \
  --label 1xH20-Inkling-2-Mini \
  --modes duplex,blocking \
  --seeds 101,202 \
  --out benchmarks/vizdoom_bench/results/my_run.json
```
