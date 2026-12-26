# Control-Plane Harness Specification

`ummInfer` exposes a pure C++/CUDA full-duplex control plane over `/v1/realtime` and OpenAI-compatible HTTP endpoints. This document specifies the runtime primitives, wire contract, server flags, and integration pattern for embodied and screen agents.

## Design Goal

Traditional agent loops freeze the world, upload a screenshot, wait for a blocking round-trip, and execute stale actions after the environment has moved on. `ummInfer` promotes `O(1)` rolling visual memory, single-pass frame fusion, monotonic `action_epoch` preemption, and world-state invalidation into native C++20 server primitives.

## Core Primitives

| Primitive | Mechanism | Effect |
| --- | --- | --- |
| `skill_profile="embodied"` | Caller supplies `computer_use.instructions` (up to `4096` bytes) | Removes macOS desktop prompt and tool-schema overhead |
| `visual_shared` KV Pool | Fixed-budget rolling visual KV slots on GPU | Bounds memory at $O(1)$ across unbounded video streams |
| Single-Pass Fusion | `fuse_frame_query=true` merges live frame and action feedback | Removes separate vision prefill turn per cycle |
| Orthogonal Channels | `async_tools=true` splits `motor`, `io`, and `control` lanes | Motor reflexes preempt without interrupting background I/O |
| Monotonic `action_epoch` | Gateway increments `action_epoch` and emits `computer.action.cancel` | Client drops stale actions and swaps motor actuation immediately |
| World-State Invalidation | Client sends `status="invalidated"` with `reason` when state changes | Server injects `invalidated_actions` so the model re-grounds immediately |
| Single-Token Reflex | `single_token_action=true` constrains decode to 1 uppercase action token | Cuts closed-loop latency to `48–87 ms` on `1x H20` and `61 ms` on `4x H20` |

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
    "max_new_tokens": 20,
    "computer_use": {
      "enabled": true,
      "async_tools": true,
      "fuse_frame_query": true,
      "compact_action_tags": true,
      "single_token_action": false,
      "action_preemption": true,
      "action_ttl_ms": 2000,
      "skill_profile": "embodied",
      "instructions": "Emit one compact motor tag per turn: <sky_cmd>press KEY</sky_cmd>.",
      "screen_width": 160,
      "screen_height": 120,
      "visual_budget_tokens": 4096,
      "max_steps": 600
    }
  }
}
```

Wait for `transcription_session.updated` before streaming frames.

### Full-Duplex Cycle

1. Turn 0 sends `input_screen_frame` (`image` data URL) followed by `input_text`.
2. The server emits `computer.commands` carrying `batch_id`, `action_epoch`, `channel`, optional `supersedes`, and typed `commands`.
3. While the environment executes the active motor command on its live clock, the client sends one fused `computer.command.results` packet carrying `batch_id`, `image`, and `results: [{"kind": "press", "ok": true, "status": "running", "summary": "..."}]`.
4. Keeping `status="running"` launches the next VLM pass concurrently. When the new motor command arrives, the server emits `computer.action.cancel` (`mode="preempt"`, `batch_ids`, incremented `action_epoch`) followed by the replacement `computer.commands`.
5. If a world-state event invalidates the active action mid-flight (such as damage taken or target killed), the client immediately sends `computer.command.results` with `status="invalidated"` and `reason`.

## Production Gateway Flags

| Flag / Environment Variable | Default | Purpose |
| --- | --- | --- |
| `--cors-allow-origin ORIGIN` / `UMMINFER_CORS_ALLOW_ORIGIN` | Off | Enables `Access-Control-Allow-Origin` and unauthenticated `OPTIONS` 204 preflight |
| `--session-store-dir DIR` | In-memory | Persists multi-session history as atomic JSONL (`sessions.jsonl`) across restarts |
| `--api-key KEY` / `UMMINFER_API_KEY` | Loopback only | Bearer authentication (required when binding `0.0.0.0` or `::`) |
| `--max-in-flight N` | `32` | Hard admission cap returning HTTP `503` under overload |

## Five-Minute Integration

Use [harness/umminfer_harness.py](../harness/umminfer_harness.py) for concurrent full-duplex control:

```python
import asyncio
from harness.umminfer_harness import ActionBatch, HarnessConfig, UmmInferHarness

async def run(env):
    cfg = HarnessConfig(
        ws_url="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=inkling2-native",
        model="inkling2-native",
        skill_profile="embodied",
        system_prompt="Emit one motor tag: <sky_cmd>press KEY</sky_cmd>.",
        duplex=True,
    )
    active = {"key": "noop", "batch_id": "", "epoch": 0}

    def on_action(batch: ActionBatch):
        if batch.action_epoch >= active["epoch"]:
            active.update(key=decode(batch.commands), batch_id=batch.batch_id, epoch=batch.action_epoch)

    async with UmmInferHarness(cfg) as agent:
        agent.start_duplex_reader(on_action=on_action)
        frame, _ = env.reset()
        await agent.send_initial(frame, "Start.")
        while True:
            frame, reward, done, _, info = env.step(active["key"])
            if done:
                break
            if active["batch_id"] and not agent.turn_in_flight:
                status = "invalidated" if info.get("world_changed") else "running"
                await agent.send_results_fused(active["batch_id"], frame, status, f"r={reward:.1f}")
            await asyncio.sleep(1.0 / 35.0)
```

## Boundaries

Run the benchmark harness on the same host (`0.2 ms` loopback) as `umm-infer` when measuring real-time control latency; wide-area or SSH tunnel RTT directly adds to closed-loop lag. Single-token reflex (`single_token_action=true`) minimizes latency (`48–87 ms`) but sacrifices compound hotkeys (`up+space`) and can oscillate on pure lateral dodging tasks if actions reverse faster than physical displacement.
