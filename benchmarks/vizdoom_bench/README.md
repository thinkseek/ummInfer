# ViZDoom Embodied Benchmark

Standardized evaluation of the `ummInfer` full-duplex control plane across all 7 unmodified official [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (`v1.3.3`) scenarios (`315` episodes total across `9` arms and `5` fixed seeds).

## Protocol

- **Real-Time Clock**: Unpaused `35 Hz` wall-clock simulation running locally on the H20 host (`0.2 ms` loopback RTT, zero synthetic latency subtraction).
- **Observation & Actuation**: Raw `160x120` RGB screen frames plus scalar HUD health/ammo integers; standard scenario keyboard buttons only.
- **Unconfounded Ablation**: `blocking` and `duplex` share the exact same `skill_profile="embodied"`, custom `computer_use.instructions`, `compact_action_tags=true`, and `max_new_tokens=20`. They differ only in blocking turn-based waiting (`async_tools=false`, `fuse_frame_query=false`) versus concurrent full-duplex streaming (`async_tools=true`, `fuse_frame_query=true`, `action_preemption=true`, `status="running"` pipelining, and `status="invalidated"` on HP drop or kill).
- **Single-Token Reflex**: `reflex_1tok` runs the same concurrent full-duplex loop with `single_token_action=true` (`max_new_tokens=1`).
- **Sanity Floors**: `noop` (stand still), `random` (uniform random valid key every 4 tics), and `naive` (constant primary key: fire / forward / periodic strafe) run on the exact same seeds (`101, 202, 303, 404, 505`).

## Overall Summary

| Arm | VRAM | Median p50 | Parse OK | Total Kills (`35` eps) | Preemptions | Invalidations |
| --- | --- | --- | --- | --- | --- | --- |
| `No-Op` (floor) | `0` | — | — | `25` | `0` | `0` |
| `Random` | `0` | — | — | `44` | `0` | `0` |
| `Naive` (constant key) | `0` | — | — | `56` | `0` | `0` |
| `1x H20` `Inkling-2-Mini` · Blocking | `33.1 GiB` | `317.2 ms` | `99.9%` | `62` | `0` | `0` |
| `1x H20` `Inkling-2-Mini` · **Duplex** | `33.1 GiB` | `333.0 ms` | `99.8%` | `63` | `694` | `166` |
| `1x H20` `Inkling-2-Mini` · **Reflex 1-Tok** | `33.1 GiB` | **`86.8 ms`** (`48 ms` steady) | `100.0%` | **`67`** | `2,241` | `195` |
| `4x H20` `DeepSeek-V4.1` · Blocking | `329 GiB` | `137.7 ms` | `100.0%` | `86` | `0` | `0` |
| `4x H20` `DeepSeek-V4.1` · **Duplex** | `329 GiB` | `112.3 ms` | `100.0%` | **`129`** (`+50%`) | `2,357` | `330` |
| `4x H20` `DeepSeek-V4.1` · **Reflex 1-Tok** | `329 GiB` | **`61.4 ms`** | `100.0%` | `93` | `3,487` | `309` |

## Per-Scenario Results

Mean scores across `5` fixed seeds (`101, 202, 303, 404, 505`; raw per-turn traces in [vizdoom_baselines.json](results/vizdoom_baselines.json), [vizdoom_inkling2_1gpu.json](results/vizdoom_inkling2_1gpu.json), [vizdoom_dsv41.json](results/vizdoom_dsv41.json)):

### Single-GPU Tier (`1x H20 Inkling-2-Mini`)

| Scenario (metric) | `No-Op` | `Naive` | `1x H20` Blocking | `1x H20` Duplex | `1x H20` Reflex 1-Tok |
| --- | --- | --- | --- | --- | --- |
| `basic` (rew / kill%) | `-300.0` / `0%` | `-257.4` / `40%` | `-258.8` / `20%` | **`-216.8` / `60%`** | `-268.6` / `40%` |
| `defend_the_center` (rew / kills) | `-1.0` / `0.0` | `0.0` / `1.0` | `0.0` / `1.0` | **`+1.6` / `2.6`** | `+0.4` / `1.4` |
| `defend_the_line` (rew / kills) | `+4.0` / `5.0` | `+8.4` / `9.4` | `+10.2` / `11.2` | `+8.4` / `9.4` | **`+10.6` / `11.6`** |
| `deadly_corridor` (rew) | `-115.9` | `+221.4` | `-83.5` | **`-5.0`** | `-23.1` |
| `health_gathering` (rew / max 1050) | `284.0` | `309.6` | `437.6` | **`558.8`** | `450.4` |
| `my_way_home` (rew) | `-0.10` | `+0.11` | `+0.11` | `+0.11` | `+0.11` |
| `take_cover` (survival tics) | `131.6` | `246.2` | `149.4` | `165.2` | **`172.8`** |

### Multi-GPU Frontier Tier (`4x H20 DeepSeek-V4.1`)

| Scenario (metric) | `No-Op` | `Naive` | `4x H20` Blocking | `4x H20` Duplex | `4x H20` Reflex 1-Tok |
| --- | --- | --- | --- | --- | --- |
| `basic` (rew / kill%) | `-300.0` / `0%` | `-257.4` / `40%` | `-64.8` / `100%` | `-35.8` / `80%` | **`+56.2` / `100%`** (`1.1 s`) |
| `defend_the_center` (rew / kills) | `-1.0` / `0.0` | `0.0` / `1.0` | `+1.8` / `2.8` | **`+2.2` / `3.2`** | `+0.4` / `1.4` |
| `defend_the_line` (rew / kills) | `+4.0` / `5.0` | `+8.4` / `9.4` | `+12.0` / `13.0` | **`+20.8` / `21.6`** | `+15.2` / `16.2` |
| `deadly_corridor` (rew) | `-115.9` | `+221.4` | `-44.9` | **`+119.7`** | `-114.7` |
| `health_gathering` (rew / max 1050) | `284.0` | `309.6` | `731.2` | **`1,050.0`** (`5/5` max) | **`1,050.0`** (`5/5` max) |
| `my_way_home` (rew) | `-0.10` | `+0.11` | `+0.11` | `+0.11` | `+0.11` |
| `take_cover` (survival tics) | `131.6` | `246.2` | `316.6` | **`425.8`** | `141.0` |

## Trajectory Findings

- **Full-Duplex Control Plane Gain**: With identical prompts and resolutions, `duplex` beats `blocking` on `6/6` dynamic scenarios on `4x H20` (`+50%` total kills, `5/5` perfect `1,050` survival on `health_gathering`, `+34.5%` longer dodge survival on `take_cover`, `+164.6` reward on `deadly_corridor`) and on `5/6` dynamic scenarios on `1x H20` (`2.6x` kills on `defend_the_center`, `+121` reward on `health_gathering`).
- **Single-Token Reflex Tradeoff**: `reflex_1tok` (`61 ms` on `4x H20`, `48–87 ms` on `1x H20`) achieves `+56.2` on `basic` (`5/5` kills in `38.8` tics = `1.1 s`) and `5/5` perfect `1,050` survival on `health_gathering`. However, on `take_cover` (`141` vs `426` tics), reversing strafe direction every `61 ms` causes micro-oscillation in place instead of clearing the fireball lane; on `deadly_corridor`, losing compound `up+space` hotkeys prevents moving while firing.
- **Honest Open Limits**: Zero-shot reactive VLMs do not yet solve unseen 3D maze exploration (`my_way_home` clears only `seed=101`, where the vest spawns straight ahead, matching `Naive`). On `deadly_corridor`, zero-shot caution still trails the blind `up+space` rush (`+119.7` vs `+221.4`), and single-GPU `take_cover` (`172.8`) still trails periodic strafing (`246.2`).

## Reproduction

```sh
pip install vizdoom websockets pillow numpy

# 1. Non-VLM reference floors
python3 benchmarks/vizdoom_bench/run_vizdoom_benchmark.py \
  --label Reference-Baselines --modes noop,random,naive \
  --seeds 101,202,303,404,505 \
  --out benchmarks/vizdoom_bench/results/vizdoom_baselines.json

# 2. Live control-plane arms (run on the same host as umm-infer for 0.2 ms loopback)
python3 benchmarks/vizdoom_bench/run_vizdoom_benchmark.py \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=inkling2-native" \
  --model inkling2-native --label 1xH20-Inkling-2-Mini \
  --modes blocking,duplex,reflex_1tok --seeds 101,202,303,404,505 \
  --out benchmarks/vizdoom_bench/results/my_run.json
```
