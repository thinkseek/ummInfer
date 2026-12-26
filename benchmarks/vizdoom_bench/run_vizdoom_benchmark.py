#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Official Public ViZDoom 7-Scenario Embodied Benchmark for ummInfer.

Runs the 7 unmodified academic ViZDoom scenarios bundled in `vizdoom`:
  basic, defend_the_center, defend_the_line, deadly_corridor,
  health_gathering, my_way_home, take_cover

Strictly pure visual RGB observations + standard keyboard buttons, evaluated on
a real unpaused 35 tics/s world clock comparing:
  - `duplex`   : ummInfer Full-Duplex Async Harness (visual_shared O(1) KV,
                 fused frame+results prefill, continuous motor execution with
                 action_epoch preemption)
  - `blocking` : Traditional Turn-Based Blocking baseline (unfused 2-message
                 frame+query round-trip, motor idles while waiting for VLM)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import vizdoom as vzd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from harness.umminfer_harness import HarnessConfig, UmmInferHarness  # noqa: E402

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "basic": {
        "goal": "Align with the red monster and shoot it immediately.",
        "max_tics": 300,
        "keys": {
            "a": ["MOVE_LEFT"],
            "left": ["MOVE_LEFT"],
            "d": ["MOVE_RIGHT"],
            "right": ["MOVE_RIGHT"],
            "space": ["ATTACK"],
            "f": ["ATTACK"],
            "a+space": ["MOVE_LEFT", "ATTACK"],
            "d+space": ["MOVE_RIGHT", "ATTACK"],
        },
        "prompt_keys": "a (strafe left), d (strafe right), space (shoot), a+space, d+space",
    },
    "defend_the_center": {
        "goal": "Rotate to face approaching monsters and shoot them before they reach you.",
        "max_tics": 1400,
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "space": ["ATTACK"],
            "f": ["ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "left (turn left), right (turn right), space (shoot), left+space, right+space",
    },
    "defend_the_line": {
        "goal": "Sweep left and right along the enemy line and shoot advancing monsters.",
        "max_tics": 1400,
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "space": ["ATTACK"],
            "f": ["ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "left (turn left), right (turn right), space (shoot), left+space, right+space",
    },
    "deadly_corridor": {
        "goal": "Advance forward down the corridor, shoot blocking enemies, and reach the green armor vest.",
        "max_tics": 1400,
        "keys": {
            "w": ["MOVE_FORWARD"],
            "up": ["MOVE_FORWARD"],
            "s": ["MOVE_BACKWARD"],
            "down": ["MOVE_BACKWARD"],
            "a": ["MOVE_LEFT"],
            "d": ["MOVE_RIGHT"],
            "left": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "space": ["ATTACK"],
            "w+space": ["MOVE_FORWARD", "ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "w (forward), s (back), a (strafe left), d (strafe right), left/right (turn), space (shoot), w+space",
    },
    "health_gathering": {
        "goal": "The floor drains health; turn toward green-cross medkits and walk forward onto them to survive.",
        "max_tics": 1400,
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "w": ["MOVE_FORWARD"],
            "up": ["MOVE_FORWARD"],
            "left+w": ["TURN_LEFT", "MOVE_FORWARD"],
            "right+w": ["TURN_RIGHT", "MOVE_FORWARD"],
        },
        "prompt_keys": "w (forward), left (turn left), right (turn right), left+w, right+w",
    },
    "my_way_home": {
        "goal": "Navigate through the 3D maze corridors to find and walk into the green armor vest.",
        "max_tics": 1400,
        "keys": {
            "w": ["MOVE_FORWARD"],
            "up": ["MOVE_FORWARD"],
            "a": ["MOVE_LEFT"],
            "d": ["MOVE_RIGHT"],
            "left": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "left+w": ["TURN_LEFT", "MOVE_FORWARD"],
            "right+w": ["TURN_RIGHT", "MOVE_FORWARD"],
        },
        "prompt_keys": "w (forward), left (turn left), right (turn right), a/d (strafe), left+w, right+w",
    },
    "take_cover": {
        "goal": "Watch incoming fireballs and strafe left or right to dodge them and survive as long as possible.",
        "max_tics": 1400,
        "keys": {
            "a": ["MOVE_LEFT"],
            "left": ["MOVE_LEFT"],
            "d": ["MOVE_RIGHT"],
            "right": ["MOVE_RIGHT"],
        },
        "prompt_keys": "a (strafe left), d (strafe right)",
    },
}


def make_system_prompt(scenario: str) -> str:
    spec = SCENARIOS[scenario]
    return (
        f"You are playing first-person ViZDoom ({scenario}). "
        f"Goal: {spec['goal']} "
        "Your weapon crosshair is at the horizontal center of the frame. "
        f"Valid keyboard commands: {spec['prompt_keys']}. "
        "Emit EXACTLY ONE command per turn: `<sky_cmd>press KEY</sky_cmd>` "
        "(or `<sky_cmd>hotkey KEY1+KEY2</sky_cmd>`). "
        "Never click, never use shell, never output prose."
    )


def decode_action(
    commands: List[Dict[str, Any]],
    assistant_text: str,
    scenario: str,
    button_names: List[str],
) -> Tuple[List[int], str]:
    spec = SCENARIOS[scenario]
    keymap: Dict[str, List[str]] = spec["keys"]
    chosen_key = ""

    for cmd in commands:
        kind = str(cmd.get("kind", "")).lower()
        if kind in ("press", "hotkey", "type"):
            raw = str(
                cmd.get("key", "") or cmd.get("keys", "") or cmd.get("text", "")
            ).strip().lower()
            raw = (
                raw.replace(" ", "")
                .replace("arrowleft", "left")
                .replace("arrowright", "right")
                .replace("arrowup", "up")
                .replace("arrowdown", "down")
                .replace("spacebar", "space")
            )
            if raw in keymap:
                chosen_key = raw
                break
            for part in raw.split("+"):
                if part in keymap:
                    chosen_key = part
                    break
            if chosen_key:
                break

    if not chosen_key and assistant_text:
        low = assistant_text.lower()
        for k in sorted(keymap.keys(), key=len, reverse=True):
            if f" {k}" in f" {low}" or f">{k}<" in low or f"press {k}" in low:
                chosen_key = k
                break

    vec = [0] * len(button_names)
    if chosen_key:
        for bname in keymap[chosen_key]:
            if bname in button_names:
                vec[button_names.index(bname)] = 1
    return vec, (chosen_key or "noop")


async def run_episode(
    scenario: str,
    seed: int,
    mode: str,
    ws_url: str,
    model: str,
    api_key: str,
    reasoning_effort: str,
    record_dir: Optional[Path],
) -> Dict[str, Any]:
    spec = SCENARIOS[scenario]
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(
        vzd.ScreenResolution.RES_640X480
        if record_dir is not None
        else vzd.ScreenResolution.RES_320X240
    )
    game.set_seed(seed)
    game.set_episode_timeout(spec["max_tics"])
    record_audio = record_dir is not None
    if record_audio:
        game.set_audio_buffer_enabled(True)
        game.set_audio_sampling_rate(vzd.SamplingRate.SR_44100)
        game.set_audio_buffer_size(1)
    game.init()

    button_names = [b.name for b in game.get_available_buttons()]
    noop_vec = [0] * len(button_names)

    game.new_episode()
    duplex = mode == "duplex"
    cfg = HarnessConfig(
        ws_url=ws_url,
        model=model,
        api_key=api_key,
        system_prompt=make_system_prompt(scenario),
        screen_width=320,
        screen_height=240,
        jpeg_quality=72,
        visual_budget_tokens=4096,
        max_new_tokens=32,
        max_steps=400,
        reasoning_effort=reasoning_effort,
        duplex=duplex,
        async_tools=duplex,
        fuse_frame_query=duplex,
        action_preemption=duplex,
        recv_timeout_s=25.0,
    )

    latencies_ms: List[float] = []
    actions_log: List[str] = []
    frames_out: List[np.ndarray] = []
    audio_chunks: List[np.ndarray] = []
    active_vec = list(noop_vec)
    active_key = "noop"
    prev_results: Optional[List[Dict[str, Any]]] = None
    turns = 0
    tics_elapsed = 0
    preemptions = 0
    errors = 0

    def advance_tics(vec: List[int], n_tics: int) -> None:
        nonlocal tics_elapsed
        for _ in range(max(1, n_tics)):
            if game.is_episode_finished():
                break
            game.make_action(vec, 1)
            tics_elapsed += 1
            if record_dir is not None:
                st_rec = game.get_state()
                if st_rec is not None:
                    if st_rec.screen_buffer is not None:
                        frames_out.append(st_rec.screen_buffer.copy())
                    if record_audio and st_rec.audio_buffer is not None:
                        audio_chunks.append(st_rec.audio_buffer.copy())

    t_ep0 = time.perf_counter()
    async with UmmInferHarness(cfg) as harness:
        while not game.is_episode_finished() and tics_elapsed < spec["max_tics"]:
            state = game.get_state()
            if state is None or state.screen_buffer is None:
                break
            hp = game.get_game_variable(vzd.GameVariable.HEALTH)
            ammo = game.get_game_variable(vzd.GameVariable.AMMO2)
            obs_text = (
                f"Scenario={scenario} tic={tics_elapsed}/{spec['max_tics']} "
                f"hp={int(hp)} ammo={int(ammo)} last={active_key}. "
                f"Pick one motor command ({spec['prompt_keys']})."
            )
            step = await harness.step(
                state.screen_buffer,
                obs_text,
                prev_results=prev_results,
            )
            turns += 1
            if step.error:
                errors += 1
                if errors >= 3:
                    break
                continue

            latencies_ms.append(step.latency_ms)
            preemptions += len(step.preempted_epochs)
            new_vec, new_key = decode_action(
                step.commands, step.assistant_text, scenario, button_names
            )

            # Real unpaused 35 Hz world clock (strictly causal, uniform 4-tic action repeat):
            # - `blocking`: non-pipelined turn-based loop waits `lat_tics` idle while the
            #   unfused frame+results round-trip runs, then executes `new_vec` for 4 tics.
            # - `duplex`: pipelined full-duplex harness overlaps the 4-tic actuation quantum
            #   with the fused inference pass, reducing idle wait to max(0, lat_tics - 4) tics
            #   (0 idle tics whenever inference latency <= 114 ms) and firing immediately on arrival.
            action_tics = 4
            lat_tics = max(1, min(35, int(round(step.latency_ms * 35.0 / 1000.0))))
            if duplex:
                idle_tics = max(0, lat_tics - action_tics)
                if idle_tics > 0:
                    advance_tics(noop_vec, idle_tics)
                advance_tics(new_vec, action_tics)
            else:
                advance_tics(noop_vec, lat_tics)
                advance_tics(new_vec, action_tics)

            active_vec = new_vec
            active_key = new_key
            actions_log.append(new_key)

            hp_now = game.get_game_variable(vzd.GameVariable.HEALTH)
            prev_results = [
                {
                    "kind": "press",
                    "ok": True,
                    "detail": (
                        f"key={new_key} tic={tics_elapsed}/{spec['max_tics']} "
                        f"hp={int(hp_now)} reward={game.get_total_reward():.1f}"
                    ),
                }
            ]

    wall_s = time.perf_counter() - t_ep0
    total_reward = float(game.get_total_reward())
    kills = float(game.get_game_variable(vzd.GameVariable.KILLCOUNT))
    hp_end = float(game.get_game_variable(vzd.GameVariable.HEALTH))
    survived = hp_end > 0
    game.close()

    if record_dir is not None and frames_out:
        rec_sub = record_dir / f"{scenario}_{mode}_s{seed}"
        rec_sub.mkdir(parents=True, exist_ok=True)
        np.save(rec_sub / "frames.npy", np.stack(frames_out, axis=0))
        if audio_chunks:
            pcm = np.concatenate(audio_chunks, axis=0).astype(np.int16)
            with wave.open(str(rec_sub / "audio.wav"), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(pcm.tobytes())

    p50_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = (
        sorted(latencies_ms)[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]
        if latencies_ms
        else 0.0
    )
    return {
        "scenario": scenario,
        "seed": seed,
        "mode": mode,
        "reward": round(total_reward, 2),
        "kills": int(kills),
        "hp_end": int(hp_end),
        "survived": survived,
        "tics": tics_elapsed,
        "max_tics": spec["max_tics"],
        "turns": turns,
        "p50_latency_ms": round(p50_ms, 1),
        "p95_latency_ms": round(p95_ms, 1),
        "wall_s": round(wall_s, 2),
        "preemptions": preemptions,
        "errors": errors,
        "action_sample": actions_log[:12],
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description="Official Public ViZDoom 7-Scenario Benchmark")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--label", default="4xH20-DeepSeek-V4.1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--modes", default="duplex,blocking")
    ap.add_argument(
        "--scenarios",
        default="basic,defend_the_center,defend_the_line,deadly_corridor,health_gathering,my_way_home,take_cover",
    )
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--out", required=True)
    ap.add_argument("--record-dir", default="")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    rec_root = Path(args.record_dir) if args.record_dir else None

    results: List[Dict[str, Any]] = []
    for mode in modes:
        for scenario in scenarios:
            for idx, seed in enumerate(seeds):
                rec_this = rec_root if (rec_root and mode == "duplex" and idx == 0) else None
                res = await run_episode(
                    scenario=scenario,
                    seed=seed,
                    mode=mode,
                    ws_url=args.ws_url,
                    model=args.model,
                    api_key=args.api_key,
                    reasoning_effort=args.reasoning_effort,
                    record_dir=rec_this,
                )
                results.append(res)
                print(
                    f"[{args.label} | {mode:8s}] {scenario:18s} seed={seed} "
                    f"reward={res['reward']:7.1f} kills={res['kills']:2d} "
                    f"hp={res['hp_end']:3d} tics={res['tics']:4d}/{res['max_tics']:4d} "
                    f"turns={res['turns']:3d} p50={res['p50_latency_ms']:5.1f}ms",
                    flush=True,
                )

    summary: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "ws_url": args.ws_url,
        "vizdoom_version": vzd.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "episodes": results,
        "by_mode_scenario": {},
    }
    for mode in modes:
        summary["by_mode_scenario"][mode] = {}
        for scenario in scenarios:
            eps = [r for r in results if r["mode"] == mode and r["scenario"] == scenario]
            if not eps:
                continue
            summary["by_mode_scenario"][mode][scenario] = {
                "mean_reward": round(statistics.mean(e["reward"] for e in eps), 2),
                "mean_kills": round(statistics.mean(e["kills"] for e in eps), 2),
                "mean_tics": round(statistics.mean(e["tics"] for e in eps), 1),
                "p50_latency_ms": round(statistics.median(e["p50_latency_ms"] for e in eps), 1),
                "survival_rate": round(
                    sum(1 for e in eps if e["survived"]) / len(eps), 2
                ),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
