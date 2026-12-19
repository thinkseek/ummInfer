# ThreeRT 3D showcases

Games written for [ThreeRT](https://github.com/meshy-dev/ThreeRT) (hardware path tracing on Apple Metal) and played by
`ummInfer` models over `/v1/realtime` from the rendered frames alone: no DOM, no accessibility tree, no coordinates in the prompt.
All game code here was written by hand; the models only play.

## Solaris Run (`solaris_run.game.ts`, `run_solaris_live.py`, `compose_solaris.py`)

Auto-running 3-lane runner on a sunlit causeway: 50 obstacle rows (cypress hedges and stone walls to dodge, brass bars to
jump, sliding walls to time), gold rings marking the open lane. Hits never reset the run; they are counted.

Timing: before each action is applied, the game advances by the model's measured end-to-end latency
(`round(latency * 30)` frames), so the world never waits for the model. Frames are rendered in lockstep only so that every
frame can be saved at 1080p.

```bash
export THREERT_ROOT=/path/to/ThreeRT                     # built renderer: renderer/target/release/threert-render
python3 benchmarks/sky_threert_showcase/run_solaris_live.py   # live run -> frames + solaris_timeline.json
python3 benchmarks/sky_threert_showcase/compose_solaris.py    # borderless 1080p video, poster, GIF
```

Play it yourself: `node "$THREERT_ROOT/tools/bundle-game.ts" benchmarks/sky_threert_showcase/solaris_run.game.ts -o /tmp/solaris.js`
then `"$THREERT_ROOT/renderer/target/release/threert-render" play /tmp/solaris.js` (G to start, A/D lanes, Space jump, H faster).

## Prism Strike (`prism_strike_v1/v2.game.ts`, `run_prism_live.py`)

Click-to-shoot arena. Results in [live_run_report.json](live_run_report.json): `DeepSeek-V4.1` V1 `3/3` hits, V2 `5/5` cores
in `6` shots (one blocked by a moving glass shield); `Inkling-2-Mini` V2 `3` hits and `3` shield blocks in `6` shots.

Limits of that run, stated plainly: both versions were hand-written (the "upgrade" switched to the pre-written V2), and the
runner advanced the game by at most 0.6 s per decision while decisions took 0.8–1.9 s, so the game ran slower than wall clock
during thinking. Solaris Run fixes the timing.
