# NS-02 W4 fidelity-calibrated TeaCache schedule (Task #96, 2026-12-01)

## Root cause of the Task #86 tall SSIM shortfall

Task #86 (`docs/ns02-fidelity-speedup.md`, candidate `b4c92ac1`, reverted by
`c804a1d0`) ran the frozen Wan2.2-TI2V-5B I2V matrix (seed 42, 29 frames,
20 UniPC steps, 16 fps, guidance 5.0, five process-separated pairs per
geometry) with automatic TeaCache `0.25` and full DiT at steps
`{0, 1, 18, 19}`. Every geometry was below 5 s (medians wide 4,583.9 ms,
tall 4,606.4 ms, square 4,581.2 ms; baseline ~11.16–11.21 s), with 30/40
cache hits in every arm. Fidelity failed only the tall `480x704` geometry:

| Geometry | SSIM All (ffmpeg ssim on paired MP4) | Task #86 gate |
| --- | ---: | --- |
| wide 704×480 | 0.925993 | pass |
| **tall 480×704** | **0.896092** | **fail `< 0.90` by 0.003908** |
| square 512→704×480 cover | 0.960630 | pass |

Wide and tall have identical latent token counts (latent `8×60×88` vs
`8×88×60`) and the timestep-embedding-driven hit schedule is geometry
independent (same 20 timesteps, same `e0` sequence, 30/40 hits everywhere).
The residual-reuse approximation error is therefore not a schedule-count
problem: the vertical composition's structure is more sensitive to the
interior residual gaps, and the single threshold-driven recompute lands at a
fixed drift point that does not protect the detail-sensitive late segment.
The gap to the gate is small and geometry-local, which rules out a wholesale
threshold change (that would add recomputes and break the 5 s budget).

## Latency budget that constrains the fix

From the Task #86 decomposition on the Hopper SM90 box:

- uncached batched-CFG step ≈ 442 ms DiT (`8,838 ms / 20`);
- cache-hit step ≈ 3.5 ms (skip 30 blocks, residual add + CFG combine);
- non-DiT public path (UMT5, VAE encode/decode ≈ 2.0 s, mux/IPC) ≈ 2,321 ms.

For `F` full batched steps and `20-F` hits, public artifact ≈
`2,391 + 438.5·F` ms. The strict "every artifact `< 5,000 ms`" gate with the
observed max-vs-median margin (~45 ms) allows **at most five full steps**
(`F ≤ 5`). Task #86 used exactly `F = 5` (four fixed boundary steps plus one
threshold recompute). Adding fixed head/tail steps without removing the
adaptive recompute pushes `F` to 6 and the median to ≈ 5.02 s, over the gate.
The W4 policy therefore keeps the four boundary full steps and redistributes
the adaptive decision rather than adding fixed full steps.

## Implementation: named schedule policy

`native/video/wan_dit.hpp` adds a header-only, CUDA-free policy layer shared
by the host test build, the stage CLI host build and the CUDA build:

- `WanTeaCacheScheduleKind { kLegacy, kBoundary2, kW4Calibrated }` and
  `WanTeaCacheSchedule` (`protected_head`, `protected_tail`,
  `late_segment_scale`, `late_segment_start`, `portrait_scale`).
- `wan_teacache_schedule_parse()` accepts `legacy|boundary2|w4|w4-calibrated`;
  `wan_teacache_schedule_name()` is the telemetry inverse.
- `wan_teacache_schedule_for()` constants:
  - `legacy`: head/tail 1, flat threshold — the original controller behavior
    (step 0 and final step only).
  - `boundary2`: head/tail 2 → protected `{0,1,18,19}`, flat scale 1.0 — the
    Task #86 schedule reproduced as an explicit opt-in policy.
  - `w4`: same `{0,1,18,19}` protection; interior steps `≥ 13` use threshold
    scale `0.80` (`0.25 → 0.20`); portrait geometry (`height > width`, i.e.
    latent `8×88×60` tall) applies an additional `0.85` (`→ 0.17` in the late
    segment). Early interior stays at `0.25` for every geometry. This moves
    the accumulated-drift recompute toward the late detail segment and tightens
    it most for the failing tall geometry, without adding fixed full steps.
- `wan_teacache_step_protected()` and
  `wan_teacache_effective_threshold()` are pure and table-tested.

`TeaCacheController` gains `set_schedule()`; `evaluate()` forces full compute
and refreshes the residual/accumulation window for schedule-protected boundary
steps beyond the seeded first and invalidated final steps, and compares the
accumulated rel-L1 against the geometry/segment-scaled threshold. The default
`kLegacy` schedule is behavior-identical to the pre-W4 controller (existing
`test_wan_dit_teacache_controller` assertions unchanged).

Plumbing (all explicit opt-in; the runtime default remains TeaCache off,
`teacache_thresh = 0.0`, so the default path is bit-identical uncached):

- `native/video/engine.{hpp,cpp}`: `VideoEngineConfig.teacache_schedule` and
  per-request `GenerateParams.teacache_schedule` (string override); the CUDA
  path parses the name, builds the schedule and calls
  `WanDit::set_teacache_schedule()` (forwarded through
  `native/video/wan_dit_kernels.cu` to the owned `TeaCacheController`);
  `GenerateResult.teacache_schedule` is logged by the stage.
- `native/stage_cli/stage_kind.hpp` + `video_stage.cpp`:
  `--teacache-schedule legacy|boundary2|w4` flag and usage text.
- `native/stage_cli/stage_common.{hpp,cpp}`: `VideoWork.teacache_schedule`
  parsed from the Stage work JSON with the shared parser (invalid names fail
  at the stage boundary).
- `src/serve/openai_helpers.cpp`: `/v1/visual/render` accepts and validates
  `teacache_schedule` (allow-list + image-kind rejection), forwarding it in the
  video inputs to the stage. The request `teacache_thresh` cap stays `[0,0.25]`.

## Deterministic verification

- `native/video_tests/test_host.cpp::test_wan_dit_teacache_schedule_policy`
  (registered in `video_host_tests`, always-built host TU): name parse/alias;
  schedule constants; exact protected sets at 20 steps
  (`legacy={0,19}`, `boundary2/w4={0,1,18,19}`); effective-threshold table
  for wide/square/tall and the latent `8×60×88` vs `8×88×60` aspect cases;
  controller integration with a constant modulation signal giving
  `18 hits/2 full` (legacy) and `16 hits/4 full` (boundary2 and w4, both
  geometries).
- `native/stage_cli/stage_flag_test.cpp`: `--teacache-schedule` accepted for
  all three names plus the `w4-calibrated` alias, rejected for unknown/empty
  values, and listed in usage. This binary compiles `video_stage.cpp` against
  the host engine (no CUDA).
- `tests/ns02_w4_calibration_live.py --self-check` (wired into `zig build
  test`): stdlib-only mirror of the C++ schedule table, deterministic
  interleaving plan (new W4 seed `96025`, 5 reps × 3 arms × 3 geometries),
  and the dual-gate decision function fed with the Task #86 reference rows
  (tall `0.896092` → `NOT_PROMOTED`) and a calibrated passing matrix
  (`PROMOTED`), plus the strict `latency < 5000` boundary.

## Remote verification results (2026-12-01)

All builds and tests ran on a remote Linux x86_64 verification container; no
local Mac build or test. Source was synced to an isolated remote directory.

- `native/video` host build (`cmake --build /tmp/w4-video-build --target
  video_host_tests`): build exit `0`; direct binary run prints
  `PASS: wan_dit_teacache_schedule_policy` and
  `video_host_tests: 24 passed, 0 failed` (exit `0`); ctest entry
  `100% tests passed, 0 tests failed out of 1`.
- `native/stage_cli` host build + ctest: build exit `0`;
  `11/11 tests passed`, including `stage_flag_test` (all schedule names,
  alias, invalid/empty rejection, usage text) and `stage_video_help`.
- `python3 -I tests/ns02_w4_calibration_live.py --self-check`: exit `0`,
  `W4-NS02 SELF_CHECK PASS`. The same self-check is a `zig build test` step
  and passed in the full remote `zig build test` run (`ZIG_EXIT=0`).
- The first host run caught a real divergence: the initial C++
  `wan_teacache_effective_threshold` applied the portrait multiplier at
  every step, so a tall early step (12) returned `0.2125` instead of the
  locked `0.25`; `test_wan_dit_teacache_schedule_policy` failed on
  "w4 tall early interior keeps the base threshold" before reaching the
  controller count checks. The Python mirror had the same ungated form and
  its table lacked a tall-early case, so its self-check stayed green. Both
  were corrected to gate the portrait scale inside the late segment
  (`13 <= step < total-tail`), and the Python self-check gained tall-early
  assertions (`(height,width)=(704,480)` step 12 and latent `(88,60)` step 5
  must equal `0.25`). Re-run after the fix: C++ 24/0 and Python PASS. The
  locked semantics are therefore: early interior flat `0.25` all geometries;
  late interior wide/square `0.20`; late tall `0.17`.
- The full remote `zig build test` (`ZIG_EXIT=0`) also covers the NS-04
  suites and all other wired Python contracts; `build.zig` does not compile
  `native/`, so the header-only schedule fix is scoped to the two CMake
  host projects re-run above.

## Frozen SM90 comparison (deferred, not run in W4)

`tests/ns02_w4_calibration_live.py --live` is the frozen instrument for the
scheduled SM90 window (W1 five-card deployment; this task did not touch GPU
0/1/7 and did not launch CUDA). It runs three arms — `baseline` (cache off),
`boundary2` (Task #86 reproduction), `w4` (this candidate) — over the same
frozen sources/seed/frames/steps and five process-separated repetitions with
seeded interleaving, drives a running W4-built stack through
`POST /v1/visual/render` with the new fields, times the public complete
artifact exactly like Task #86, probes H.264/yuv420p/29 frames/16 fps, and
computes SSIM with the same ffmpeg `ssim` All filter on paired MP4s plus
target//8 PSNR and temporal-motion ratio. Its scorecard promotes W4 only when
every W4 run in every geometry is `< 5000 ms` and every W4 geometry SSIM min
is `≥ 0.90` with the PSNR/motion controls intact. The `boundary2` arm is the
instrument comparability control and must reproduce the tall `0.896092`
shortfall. If the fixed `w4` constants do not clear the gate on SM90, the
script's grid/decision layer is the place to select a neighboring
`late_segment_scale`/`portrait_scale`; the C++ mechanism needs no change for
threshold-only calibration. Promotion to the default runtime remains a
separate evidence-gated decision; the default stays TeaCache off until then.

## Files

- `native/video/wan_dit.hpp`, `native/video/wan_dit.cpp`,
  `native/video/wan_dit_kernels.cu` (schedule policy + controller)
- `native/video/engine.hpp`, `native/video/engine.cpp` (config/params/telemetry)
- `native/stage_cli/stage_kind.hpp`, `native/stage_cli/video_stage.cpp`,
  `native/stage_cli/stage_common.hpp`, `native/stage_cli/stage_common.cpp`
- `native/stage_cli/stage_flag_test.cpp`, `native/video_tests/test_host.cpp`
- `src/serve/openai_helpers.cpp` (HTTP render field)
- `tests/ns02_w4_calibration_live.py` (frozen matrix + self-check)
- `build.zig` (self-check step)
