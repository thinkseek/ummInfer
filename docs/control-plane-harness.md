# Control-Plane Harness Specification

`ummInfer` exposes a pure C++/CUDA full-duplex control plane over `/v1/realtime` and OpenAI-compatible HTTP endpoints. This document specifies the runtime primitives, wire contract, server flags, and 5-minute integration path for embodied and screen agents.

## Design Goal

Traditional agent loops pause the world, upload a full frame, wait seconds for a multi-step plan, and blindly execute stale actions after the environment has moved on. `ummInfer` turns low-latency perception, monotonic action preemption, and stale-action invalidation into first-class server primitives.

## Core Primitives

| Primitive | Mechanism | Effect |
| --- | --- | --- |
| `visual_shared` KV Window | Fixed-budget rolling visual KV slot pool on GPU | Bounds memory at $O(1)$ across unbounded 30 FPS streams |
| Single-Pass Frame Fusion | `fuse_frame_query=true` merges live frame and action feedback | Eliminates extra vision prefill pass per turn |
| Orthogonal Channels | Splits `motor`, `io`, and `control` commands (`async_tools=true`) | Lets motor reflexes preempt without killing background shell/web I/O |
| Monotonic `action_epoch` | Gateway increments `action_epoch` on every motor batch or cancel | Executors drop stale in-flight actions before touching the environment |
| World-State Invalidation | Client reports `status="invalidated"` when target disappears | Model immediately re-observes instead of repeating dead actions |
| Explicit Cancellation | Model emits `<sky_cmd>cancel_action ...` | Emits `computer.action.cancelled` with target batch and new epoch |

## Wire Contract

### Session Handshake

Open `ws://<host>:<realtime_port>/v1/realtime?intent=transcription&model=<model>` and send `session.update`:

```json
{
  "type": "session.update",
  "session": {
    "input_audio_format": "pcm16",
    "turn_detection": null,
    "audio_output": null,
    "reasoning_effort": "none",
    "max_new_tokens": 48,
    "computer_use": {
      "enabled": true,
      "async_tools": true,
      "fuse_frame_query": true,
      "compact_action_tags": true,
      "action_preemption": true,
      "action_ttl_ms": 4000,
      "skill_profile": "reflex",
      "screen_width": 320,
      "screen_height": 240,
      "visual_budget_tokens": 4096,
      "max_steps": 400
    }
  }
}
```

Wait for `transcription_session.updated` before streaming frames.

### Perception-to-Action Cycle

1. Turn 0 sends `input_screen_frame` (`image` data URL) followed by `input_text` (task prompt).
2. The server emits `computer.commands` containing `batch_id`, `action_epoch`, and typed commands (`click`, `press`, `move`, `shell`, `cancel_action`, `done`), followed by `response.done`.
3. Turn $N \ge 1$ sends one fused `computer.command.results` packet carrying `batch_id`, execution `results`, and the newest `image`. The gateway automatically triggers the next inference turn without an extra text round-trip.

### Preemption and Invalidation

When a new motor command arrives while an earlier motor batch is running, the server emits `computer.action.cancelled` with the incremented `action_epoch`. If the environment changes before a queued command executes, the client returns an entry with `"status": "invalidated"` and `"reason": "..."` inside `computer.command.results`; the gateway injects an `invalidated_actions` notice into the next observation so the model re-grounds on the current frame.

## Production Gateway Flags

| Flag / Environment Variable | Default | Purpose |
| --- | --- | --- |
| `--cors-allow-origin ORIGIN` / `UMMINFER_CORS_ALLOW_ORIGIN` | Off | Enables `Access-Control-Allow-Origin` and unauthenticated `OPTIONS` 204 preflight |
| `--session-store-dir DIR` | In-memory | Persists multi-session history as crash-safe atomic JSONL (`sessions.jsonl`) across restarts |
| `--api-key KEY` / `UMMINFER_API_KEY` | Loopback only | Bearer authentication (required when binding `0.0.0.0` or `::`) |
| `--max-in-flight N` | `32` | Hard admission cap returning HTTP `503` under overload |

## Five-Minute Integration

Use [harness/umminfer_harness.py](../harness/umminfer_harness.py) to attach any Gymnasium, ViZDoom, or screen environment:

```python
import asyncio
from harness.umminfer_harness import HarnessConfig, UmmInferHarness

async def run(env):
    cfg = HarnessConfig(
        ws_url="ws://127.0.0.1:43501/v1/realtime",
        system_prompt="Control the agent using <sky_cmd>press ...</sky_cmd>.",
        duplex=True,
    )
    async with UmmInferHarness(cfg) as agent:
        obs, _ = env.reset()
        prev_results = None
        while True:
            step = await agent.step(obs, "Choose next motor command.", prev_results)
            obs, reward, done, _, info = env.step(map_commands(step.commands))
            prev_results = [{"kind": "motor", "ok": True, "detail": f"reward={reward:.1f}"}]
            if done:
                break
```

## Boundaries

`ummInfer` is a serving runtime and control-plane harness, not a general RL trainer or cloud orchestrator. Single-GPU deployments (`1x H20` with `Inkling-2-Mini`) deliver minimal reaction latency for direct motor reflexes, while complex multi-step spatial planning still benefits from larger multi-GPU models (`4x H20` with `DeepSeek-V4.1`).
