#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal Gymnasium adapter for the ummInfer full-duplex control plane.

Connects any RGB-rendering `gymnasium.Env` (`render_mode="rgb_array"`) to
`UmmInferHarness` on a real wall-clock loop with optional minimum-dwell
hysteresis and pure-pixel stall invalidation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Dict, Optional

from harness.umminfer_harness import (
    ActionBatch,
    ActionDwellGuard,
    HarnessConfig,
    UmmInferHarness,
    compute_frame_l1_delta,
)


async def run_gym_episode(
    env: Any,
    cfg: HarnessConfig,
    command_to_action: Callable[[ActionBatch], tuple[Any, str]],
    noop_action: Any,
    tick_hz: float = 30.0,
    max_steps: int = 900,
    min_dwell_ms: float = 0.0,
    stall_l1_threshold: float = 0.008,
    stall_ticks: int = 12,
) -> Dict[str, Any]:
    """Run one concurrent full-duplex episode on any Gymnasium environment."""
    obs, _ = env.reset()
    frame = env.render() if hasattr(env, "render") else obs
    prev_frame = frame

    dwell = ActionDwellGuard(min_dwell_ms=min_dwell_ms)
    active: Dict[str, Any] = {
        "action": noop_action,
        "key": "noop",
        "batch_id": "",
        "epoch": 0,
        "received_at": 0.0,
    }
    total_reward = 0.0
    steps = 0
    low_delta_streak = 0
    stall_reason = ""
    done = False

    def on_action(batch: ActionBatch) -> None:
        if batch.action_epoch > 0 and batch.action_epoch < active["epoch"]:
            return
        act, raw_key = command_to_action(batch)
        filtered_key = dwell.filter(raw_key)
        if filtered_key == raw_key:
            active["action"] = act
        active["key"] = filtered_key
        active["batch_id"] = batch.batch_id or active["batch_id"]
        active["epoch"] = max(active["epoch"], batch.action_epoch)
        active["received_at"] = batch.received_at

    tick_dt = 1.0 / tick_hz
    t0 = time.perf_counter()
    async with UmmInferHarness(cfg) as agent:
        agent.start_duplex_reader(on_action=on_action)
        await agent.send_initial(frame, "Start episode.")
        next_tick = time.perf_counter()
        while not done and steps < max_steps:
            now = time.perf_counter()
            if now < next_tick:
                await asyncio.sleep(next_tick - now)
            next_tick += tick_dt

            obs, rew, terminated, truncated, _ = env.step(active["action"])
            total_reward += float(rew)
            steps += 1
            done = bool(terminated or truncated)
            frame = env.render() if hasattr(env, "render") else obs

            delta = compute_frame_l1_delta(prev_frame, frame)
            prev_frame = frame
            if active["key"] != "noop" and delta < stall_l1_threshold:
                low_delta_streak += 1
                if low_delta_streak >= stall_ticks:
                    stall_reason = f"pixel_stall(l1={delta:.4f})"
                    low_delta_streak = 0
            else:
                low_delta_streak = 0

            if active["batch_id"] and not agent.turn_in_flight:
                if stall_reason:
                    reason = stall_reason
                    stall_reason = ""
                    await agent.send_results_fused(
                        active["batch_id"],
                        frame,
                        status="invalidated",
                        summary=f"step={steps} rew={total_reward:.1f} {reason}",
                        reason=reason,
                    )
                elif (time.perf_counter() - active["received_at"]) * 1000.0 >= 55.0:
                    await agent.send_results_fused(
                        active["batch_id"],
                        frame,
                        status="running",
                        summary=f"step={steps} key={active['key']} rew={total_reward:.1f}",
                    )

        return {
            "steps": steps,
            "reward": round(total_reward, 3),
            "wall_s": round(time.perf_counter() - t0, 2),
            "server_preemptions": agent.server_preemptions,
            "invalidations": agent.invalidations_sent,
        }
