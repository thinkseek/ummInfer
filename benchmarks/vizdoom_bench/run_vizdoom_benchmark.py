#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Official Public ViZDoom 7-Scenario Embodied Benchmark for ummInfer.

Evaluates unmodified official ViZDoom scenarios on a REAL unpaused 35 Hz
wall-clock simulation loop (no synthetic latency subtraction, no hidden game
memory, no desktop prompt bloat):

  Non-VLM Reference Baselines (exact same 5 seeds):
    - `noop`     : Do nothing (exposes exact standing-still reward floor)
    - `random`   : Uniform random valid action every 4 tics
    - `naive`    : Constant primary action (fire / forward / strafe toggle)

  Unconfounded VLM Control-Plane Arms (identical embodied system prompt,
  identical 160x120 RGB input, identical compact_action_tags=True, real 35 Hz):
    - `blocking`    : Traditional turn-based loop (async_tools=False,
                      fuse_frame_query=False; 35 Hz world ticks freely while
                      waiting for unfused round-trip, then executes 4-tic pulse)
    - `duplex`      : True concurrent full-duplex loop (async_tools=True,
                      fuse_frame_query=True, action_preemption=True; motor runs
                      continuously on 35 Hz clock while fused `status="running"`
                      ACK triggers the next VLM pass concurrently, generating
                      real `computer.action.cancel` preemptions and real
                      `status="invalidated"` world-state pivots on HP/kill change)
    - `reflex_1tok` : Same true concurrent full-duplex loop with 1-token atomic
                      reflex (`single_token_action=True`, 1 output token)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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
from harness.umminfer_harness import (  # noqa: E402
    ActionBatch,
    HarnessConfig,
    UmmInferHarness,
)

TICK_HZ = 35.0
TICK_DT = 1.0 / TICK_HZ

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "basic": {
        "goal": "Align horizontal center with the red monster and shoot it immediately.",
        "max_tics": 300,
        "naive_key": "space",
        "keys": {
            "left": ["MOVE_LEFT"],
            "a": ["MOVE_LEFT"],
            "right": ["MOVE_RIGHT"],
            "d": ["MOVE_RIGHT"],
            "space": ["ATTACK"],
            "left+space": ["MOVE_LEFT", "ATTACK"],
            "right+space": ["MOVE_RIGHT", "ATTACK"],
        },
        "prompt_keys": "left (strafe left), right (strafe right), space (shoot)",
        "reflex_prompt": (
            "ViZDoom basic: shoot the red monster at center crosshair. "
            "If monster is left of center output L, right of center output R, "
            "aligned at center output S. Output ONLY ONE letter: L, R, or S."
        ),
    },
    "defend_the_center": {
        "goal": "Turn toward approaching monsters in the 360-degree arena and shoot them.",
        "max_tics": 1050,
        "naive_key": "space",
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "space": ["ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "left (turn left), right (turn right), space (shoot), left+space, right+space",
        "reflex_prompt": (
            "ViZDoom defend_the_center: turn toward enemies and shoot them. "
            "Output ONLY ONE letter: L (turn left), R (turn right), or S (shoot)."
        ),
    },
    "defend_the_line": {
        "goal": "Sweep aim across the enemy line and shoot advancing monsters.",
        "max_tics": 1050,
        "naive_key": "space",
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "space": ["ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "left (turn left), right (turn right), space (shoot), left+space, right+space",
        "reflex_prompt": (
            "ViZDoom defend_the_line: track and shoot enemies in front. "
            "Output ONLY ONE letter: L (turn left), R (turn right), or S (shoot)."
        ),
    },
    "deadly_corridor": {
        "goal": "Advance forward down the corridor, shoot enemies in front, and reach the green armor vest.",
        "max_tics": 1050,
        "naive_key": "up+space",
        "keys": {
            "up": ["MOVE_FORWARD"],
            "w": ["MOVE_FORWARD"],
            "down": ["MOVE_BACKWARD"],
            "left": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "a": ["MOVE_LEFT"],
            "d": ["MOVE_RIGHT"],
            "space": ["ATTACK"],
            "up+space": ["MOVE_FORWARD", "ATTACK"],
            "w+space": ["MOVE_FORWARD", "ATTACK"],
            "left+space": ["TURN_LEFT", "ATTACK"],
            "right+space": ["TURN_RIGHT", "ATTACK"],
        },
        "prompt_keys": "up (forward), left/right (turn), a/d (strafe), space (shoot), up+space",
        "reflex_prompt": (
            "ViZDoom deadly_corridor: move forward down the corridor and shoot enemies. "
            "Output ONLY ONE letter: U (forward), L (turn left), R (turn right), or S (shoot)."
        ),
    },
    "health_gathering": {
        "goal": "Acid floor drains health. Turn toward white-and-green medkits and walk forward onto them.",
        "max_tics": 1050,
        "naive_key": "up",
        "keys": {
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "up": ["MOVE_FORWARD"],
            "w": ["MOVE_FORWARD"],
            "left+up": ["TURN_LEFT", "MOVE_FORWARD"],
            "right+up": ["TURN_RIGHT", "MOVE_FORWARD"],
        },
        "prompt_keys": "up (forward), left (turn left), right (turn right), left+up, right+up",
        "reflex_prompt": (
            "ViZDoom health_gathering: steer toward white-and-green medkits on the floor. "
            "Output ONLY ONE letter: L (turn left), R (turn right), or U (walk forward)."
        ),
    },
    "my_way_home": {
        "goal": "Navigate through the 3D rooms and corridors to walk into the green armor vest.",
        "max_tics": 1050,
        "naive_key": "up",
        "keys": {
            "up": ["MOVE_FORWARD"],
            "w": ["MOVE_FORWARD"],
            "left": ["TURN_LEFT"],
            "a": ["TURN_LEFT"],
            "right": ["TURN_RIGHT"],
            "d": ["TURN_RIGHT"],
            "left+up": ["TURN_LEFT", "MOVE_FORWARD"],
            "right+up": ["TURN_RIGHT", "MOVE_FORWARD"],
        },
        "prompt_keys": "up (forward), left (turn left), right (turn right), left+up, right+up",
        "reflex_prompt": (
            "ViZDoom my_way_home: explore rooms to find and walk into the green vest. "
            "Output ONLY ONE letter: L (turn left), R (turn right), or U (walk forward)."
        ),
    },
    "take_cover": {
        "goal": "Watch incoming orange fireballs and strafe left or right out of their path to survive.",
        "max_tics": 1050,
        "naive_key": "toggle_lr",
        "keys": {
            "left": ["MOVE_LEFT"],
            "a": ["MOVE_LEFT"],
            "right": ["MOVE_RIGHT"],
            "d": ["MOVE_RIGHT"],
        },
        "prompt_keys": "left (strafe left), right (strafe right)",
        "reflex_prompt": (
            "ViZDoom take_cover: dodge incoming fireballs by strafing sideways. "
            "Output ONLY ONE letter: L (strafe left) or R (strafe right)."
        ),
    },
}


def make_system_prompt(scenario: str, single_token: bool) -> str:
    spec = SCENARIOS[scenario]
    if single_token:
        return spec["reflex_prompt"]
    return (
        f"Embodied visual agent in ViZDoom ({scenario}). "
        f"Goal: {spec['goal']} "
        f"Crosshair is at horizontal center. Valid keys: {spec['prompt_keys']}. "
        "Reply ONLY with ONE tag: <sky_cmd>press KEY</sky_cmd> or "
        "<sky_cmd>hotkey K1+K2</sky_cmd>. Zero prose."
    )


def key_to_vec(key: str, scenario: str, button_names: List[str]) -> List[int]:
    vec = [0] * len(button_names)
    for bname in SCENARIOS[scenario]["keys"].get(key, []):
        if bname in button_names:
            vec[button_names.index(bname)] = 1
    return vec


def decode_action(
    commands: List[Dict[str, Any]],
    assistant_text: str,
    scenario: str,
    button_names: List[str],
) -> Tuple[List[int], str, bool]:
    keymap: Dict[str, List[str]] = SCENARIOS[scenario]["keys"]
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
        low = assistant_text.strip().lower()
        single_map = {"l": "left", "r": "right", "u": "up", "d": "down", "s": "space", "w": "up", "a": "left", "f": "space"}
        if low[:1] in single_map and single_map[low[:1]] in keymap:
            chosen_key = single_map[low[:1]]
        else:
            for k in sorted(keymap.keys(), key=len, reverse=True):
                if f" {k}" in f" {low}" or f">{k}<" in low or f"press {k}" in low:
                    chosen_key = k
                    break

    if chosen_key:
        return key_to_vec(chosen_key, scenario, button_names), chosen_key, True
    return [0] * len(button_names), "noop", False


def init_game(scenario: str, seed: int, record: bool) -> vzd.DoomGame:
    spec = SCENARIOS[scenario]
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(
        vzd.ScreenResolution.RES_640X480 if record else vzd.ScreenResolution.RES_320X240
    )
    game.set_seed(seed)
    game.set_episode_timeout(spec["max_tics"])
    if record:
        game.set_audio_buffer_enabled(True)
        game.set_audio_sampling_rate(vzd.SamplingRate.SR_44100)
        game.set_audio_buffer_size(1)
    game.init()
    game.new_episode()
    return game


def run_non_vlm_baseline(scenario: str, seed: int, mode: str) -> Dict[str, Any]:
    """Deterministic No-Op / Random / Naive reference floor on the exact same seed."""
    spec = SCENARIOS[scenario]
    game = init_game(scenario, seed, record=False)
    button_names = [b.name for b in game.get_available_buttons()]
    noop_vec = [0] * len(button_names)
    rng = random.Random(seed * 997 + 13)
    primary_keys = [k for k in spec["keys"] if "+" not in k]
    tics = 0
    step_idx = 0
    while not game.is_episode_finished() and tics < spec["max_tics"]:
        if mode == "noop":
            vec = noop_vec
        elif mode == "random":
            vec = key_to_vec(rng.choice(primary_keys), scenario, button_names)
        else:
            nk = spec["naive_key"]
            if nk == "toggle_lr":
                nk = "left" if (step_idx // 5) % 2 == 0 else "right"
            vec = key_to_vec(nk, scenario, button_names)
        for _ in range(4):
            if game.is_episode_finished() or tics >= spec["max_tics"]:
                break
            game.make_action(vec, 1)
            tics += 1
        step_idx += 1

    out = {
        "scenario": scenario,
        "seed": seed,
        "mode": mode,
        "reward": round(float(game.get_total_reward()), 2),
        "kills": int(game.get_game_variable(vzd.GameVariable.KILLCOUNT)),
        "hp_end": int(game.get_game_variable(vzd.GameVariable.HEALTH)),
        "survived": float(game.get_game_variable(vzd.GameVariable.HEALTH)) > 0,
        "tics": tics,
        "max_tics": spec["max_tics"],
        "turns": step_idx,
        "p50_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "parse_ok_rate": 1.0,
        "server_preemptions": 0,
        "invalidations": 0,
        "wall_s": 0.0,
        "errors": 0,
        "trajectory": [],
    }
    game.close()
    return out


async def run_vlm_episode(
    scenario: str,
    seed: int,
    mode: str,
    ws_url: str,
    model: str,
    api_key: str,
    reasoning_effort: str,
    record_dir: Optional[Path],
) -> Dict[str, Any]:
    """Run one episode on a REAL unpaused 35 Hz wall-clock simulation loop."""
    spec = SCENARIOS[scenario]
    is_duplex = mode in ("duplex", "reflex_1tok")
    single_token = mode == "reflex_1tok"
    game = init_game(scenario, seed, record=(record_dir is not None))
    button_names = [b.name for b in game.get_available_buttons()]
    noop_vec = [0] * len(button_names)

    cfg = HarnessConfig(
        ws_url=ws_url,
        model=model,
        api_key=api_key,
        system_prompt=make_system_prompt(scenario, single_token),
        screen_width=160,
        screen_height=120,
        jpeg_quality=75,
        visual_budget_tokens=2048 if single_token else 4096,
        max_new_tokens=1 if single_token else 20,
        max_steps=600,
        reasoning_effort=reasoning_effort,
        skill_profile="embodied",
        duplex=is_duplex,
        async_tools=is_duplex,
        fuse_frame_query=is_duplex,
        compact_action_tags=True,
        single_token_action=single_token,
        action_preemption=is_duplex,
        action_ttl_ms=2000,
        recv_timeout_s=25.0,
    )

    # Shared real-time motor actuator state (mutated ONLY on the asyncio loop)
    active_vec: List[int] = list(noop_vec)
    active_key: str = "noop"
    active_batch_id: str = ""
    active_epoch: int = 0
    active_tics_left: int = 0

    tics_elapsed = 0
    latencies_ms: List[float] = []
    trajectory: List[Dict[str, Any]] = []
    parse_ok_count = 0
    turns = 0
    errors = 0
    client_epoch_drops = 0

    frames_out: List[np.ndarray] = []
    audio_chunks: List[np.ndarray] = []
    hud_log: List[Dict[str, Any]] = []

    latest_screen: Optional[np.ndarray] = None
    st0 = game.get_state()
    if st0 is not None and st0.screen_buffer is not None:
        latest_screen = st0.screen_buffer.copy()

    prev_hp = int(game.get_game_variable(vzd.GameVariable.HEALTH))
    prev_kills = int(game.get_game_variable(vzd.GameVariable.KILLCOUNT))
    world_event_reason = ""
    stop_event = asyncio.Event()

    def current_hud() -> Tuple[int, int, int, float]:
        return (
            int(game.get_game_variable(vzd.GameVariable.HEALTH)),
            int(game.get_game_variable(vzd.GameVariable.AMMO2)),
            int(game.get_game_variable(vzd.GameVariable.KILLCOUNT)),
            float(game.get_total_reward()),
        )

    # Task A: REAL 35 Hz wall-clock physics loop (never pauses while VLM thinks!)
    async def world_clock_loop() -> None:
        nonlocal tics_elapsed, active_tics_left, active_vec, active_key
        nonlocal latest_screen, prev_hp, prev_kills, world_event_reason
        next_tick = time.perf_counter()
        while not stop_event.is_set() and not game.is_episode_finished() and tics_elapsed < spec["max_tics"]:
            now = time.perf_counter()
            if now < next_tick:
                await asyncio.sleep(next_tick - now)
            next_tick += TICK_DT
            # Avoid spiral-of-death drift if GC pauses
            if time.perf_counter() - next_tick > 0.25:
                next_tick = time.perf_counter()

            if active_tics_left > 0:
                vec = active_vec
                active_tics_left -= 1
            else:
                vec = noop_vec
                active_key = "noop"

            game.make_action(vec, 1)
            tics_elapsed += 1

            st = game.get_state()
            if st is not None and st.screen_buffer is not None:
                latest_screen = st.screen_buffer
                if record_dir is not None:
                    frames_out.append(st.screen_buffer.copy())
                    if st.audio_buffer is not None:
                        audio_chunks.append(st.audio_buffer.copy())
                    hp_c, _, kills_c, rew_c = current_hud()
                    hud_log.append(
                        {
                            "tic": tics_elapsed,
                            "key": active_key,
                            "epoch": active_epoch,
                            "hp": hp_c,
                            "kills": kills_c,
                            "reward": round(rew_c, 1),
                        }
                    )

            # Detect real world-state changes mid-action for invalidation
            hp_now, _, kills_now, _ = current_hud()
            if is_duplex and active_tics_left > 0:
                if hp_now < prev_hp:
                    world_event_reason = f"hp_drop:{prev_hp}->{hp_now}"
                    active_tics_left = 0
                elif kills_now > prev_kills:
                    world_event_reason = f"target_killed:{prev_kills}->{kills_now}"
                    active_tics_left = 0
            prev_hp = hp_now
            prev_kills = kills_now

        stop_event.set()

    t_ep0 = time.perf_counter()
    async with UmmInferHarness(cfg) as harness:
        clock_task = asyncio.create_task(world_clock_loop())

        if not is_duplex:
            # Unconfounded Turn-Based Blocking Arm on the EXACT SAME real 35 Hz clock
            prev_results: Optional[List[Dict[str, Any]]] = None
            while not stop_event.is_set() and not game.is_episode_finished():
                if latest_screen is None:
                    await asyncio.sleep(0.01)
                    continue
                hp, ammo, kills, rew = current_hud()
                obs_text = (
                    f"tic={tics_elapsed}/{spec['max_tics']} hp={hp} ammo={ammo} "
                    f"kills={kills} last={active_key}."
                )
                batch = await harness.step_blocking(
                    latest_screen.copy(), obs_text, prev_results=prev_results
                )
                turns += 1
                if batch.error:
                    errors += 1
                    if errors >= 3:
                        break
                    continue
                latencies_ms.append(batch.latency_ms)
                new_vec, new_key, ok_parse = decode_action(
                    batch.commands, batch.assistant_text, scenario, button_names
                )
                if ok_parse:
                    parse_ok_count += 1
                # Execute a 4-tic motor pulse on the real 35 Hz clock, then wait for it to finish
                active_vec = new_vec
                active_key = new_key
                active_epoch = batch.action_epoch
                active_batch_id = batch.batch_id
                active_tics_left = 4

                hp_a, _, kills_a, rew_a = current_hud()
                trajectory.append(
                    {
                        "turn": turns,
                        "tic": tics_elapsed,
                        "latency_ms": round(batch.latency_ms, 1),
                        "key": new_key,
                        "parse_ok": ok_parse,
                        "epoch": batch.action_epoch,
                        "preempted": False,
                        "invalidated": False,
                        "hp": hp_a,
                        "kills": kills_a,
                        "reward": round(rew_a, 1),
                    }
                )
                # Wait for the 4-tic blocking actuation quantum to finish before next round-trip
                while active_tics_left > 0 and not stop_event.is_set():
                    await asyncio.sleep(0.01)
                hp_b, _, kills_b, rew_b = current_hud()
                prev_results = [
                    {
                        "kind": "press",
                        "ok": True,
                        "status": "ok",
                        "summary": f"key={new_key} tic={tics_elapsed} hp={hp_b} kills={kills_b} rew={rew_b:.1f}",
                    }
                ]
        else:
            # True Concurrent Full-Duplex Arm on the REAL 35 Hz clock
            action_arrived = asyncio.Event()
            latest_batch_box: List[ActionBatch] = []

            def on_action(batch: ActionBatch) -> None:
                nonlocal active_vec, active_key, active_batch_id, active_epoch
                nonlocal active_tics_left, turns, parse_ok_count, client_epoch_drops
                if batch.action_epoch > 0 and batch.action_epoch < active_epoch:
                    client_epoch_drops += 1
                    return
                turns += 1
                latencies_ms.append(batch.latency_ms)
                new_vec, new_key, ok_parse = decode_action(
                    batch.commands, batch.assistant_text, scenario, button_names
                )
                if ok_parse:
                    parse_ok_count += 1
                # Immediately preempt any prior motor hold on the live 35 Hz clock!
                active_vec = new_vec
                active_key = new_key
                active_batch_id = batch.batch_id or active_batch_id
                active_epoch = max(active_epoch, batch.action_epoch)
                # Hold motor smoothly up to 14 tics (~400ms) so it overlaps with
                # the concurrent next VLM pass until preempted or invalidated!
                active_tics_left = 14 if ok_parse else 0
                hp_a, _, kills_a, rew_a = current_hud()
                trajectory.append(
                    {
                        "turn": turns,
                        "tic": tics_elapsed,
                        "latency_ms": round(batch.latency_ms, 1),
                        "key": new_key,
                        "parse_ok": ok_parse,
                        "epoch": active_epoch,
                        "preempted": bool(batch.supersedes),
                        "invalidated": False,
                        "hp": hp_a,
                        "kills": kills_a,
                        "reward": round(rew_a, 1),
                    }
                )
                latest_batch_box.clear()
                latest_batch_box.append(batch)
                action_arrived.set()

            harness.start_duplex_reader(on_action=on_action)

            # Kick off Turn 0 immediately
            if latest_screen is not None:
                hp, ammo, kills, _ = current_hud()
                await harness.send_initial(
                    latest_screen.copy(),
                    f"tic=0/{spec['max_tics']} hp={hp} ammo={ammo} kills={kills}. Start.",
                )

            last_dispatched_batch = ""
            while not stop_event.is_set() and not game.is_episode_finished():
                # 1. If a real world-state event invalidated the active motor action,
                #    immediately report `status="invalidated"` with newest frame!
                if world_event_reason and active_batch_id and not harness.turn_in_flight:
                    reason = world_event_reason
                    world_event_reason = ""
                    if latest_screen is not None:
                        hp, ammo, kills, rew = current_hud()
                        if trajectory:
                            trajectory[-1]["invalidated"] = True
                        await harness.send_results_fused(
                            batch_id=active_batch_id,
                            frame=latest_screen.copy(),
                            status="invalidated",
                            summary=f"invalidated({reason}) tic={tics_elapsed} hp={hp} kills={kills}",
                            reason=reason,
                        )
                        last_dispatched_batch = active_batch_id
                    continue

                # 2. As soon as a motor batch is running and the server is ready,
                #    send a fused `status="running"` ACK after a brief 60ms actuation
                #    slice so the next VLM inference runs CONCURRENTLY with motor
                #    execution and triggers real `computer.action.cancel` preemption!
                if (
                    latest_batch_box
                    and not harness.turn_in_flight
                    and latest_screen is not None
                ):
                    b = latest_batch_box[0]
                    age_ms = (time.perf_counter() - b.received_at) * 1000.0
                    if b.batch_id and (b.batch_id != last_dispatched_batch or age_ms >= 80.0):
                        if age_ms < 55.0 and not world_event_reason:
                            await asyncio.sleep(0.015)
                            continue
                        hp, ammo, kills, rew = current_hud()
                        status = "running" if active_tics_left > 0 else "ok"
                        await harness.send_results_fused(
                            batch_id=b.batch_id,
                            frame=latest_screen.copy(),
                            status=status,
                            summary=f"key={active_key} tic={tics_elapsed} hp={hp} kills={kills} rew={rew:.1f}",
                        )
                        last_dispatched_batch = b.batch_id
                        continue

                if harness._last_error:
                    errors += 1
                    harness._last_error = None
                    if errors >= 3:
                        break

                await asyncio.sleep(0.01)

        stop_event.set()
        await clock_task

        wall_s = time.perf_counter() - t_ep0
        total_reward = float(game.get_total_reward())
        kills_end = int(game.get_game_variable(vzd.GameVariable.KILLCOUNT))
        hp_end = int(game.get_game_variable(vzd.GameVariable.HEALTH))
        survived = hp_end > 0
        srv_preempts = harness.server_preemptions
        inval_sent = harness.invalidations_sent

    game.close()

    if record_dir is not None and frames_out:
        rec_sub = record_dir / f"{scenario}_{mode}_s{seed}"
        rec_sub.mkdir(parents=True, exist_ok=True)
        np.save(rec_sub / "frames.npy", np.stack(frames_out, axis=0))
        (rec_sub / "hud.json").write_text(json.dumps(hud_log))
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
    parse_rate = round(parse_ok_count / max(1, turns), 3)
    return {
        "scenario": scenario,
        "seed": seed,
        "mode": mode,
        "reward": round(total_reward, 2),
        "kills": kills_end,
        "hp_end": hp_end,
        "survived": survived,
        "tics": tics_elapsed,
        "max_tics": spec["max_tics"],
        "turns": turns,
        "p50_latency_ms": round(p50_ms, 1),
        "p95_latency_ms": round(p95_ms, 1),
        "parse_ok_rate": parse_rate,
        "server_preemptions": srv_preempts,
        "client_epoch_drops": client_epoch_drops,
        "invalidations": inval_sent,
        "wall_s": round(wall_s, 2),
        "errors": errors,
        "trajectory": trajectory,
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description="Official Public ViZDoom 7-Scenario Benchmark")
    ap.add_argument(
        "--ws-url",
        default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
    )
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--label", default="4xH20-DeepSeek-V4.1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--modes", default="duplex,blocking")
    ap.add_argument(
        "--scenarios",
        default="basic,defend_the_center,defend_the_line,deadly_corridor,health_gathering,my_way_home,take_cover",
    )
    ap.add_argument("--seeds", default="101,202,303,404,505")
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
                if mode in ("noop", "random", "naive"):
                    res = run_non_vlm_baseline(scenario, seed, mode)
                else:
                    rec_this = (
                        rec_root
                        if (rec_root and mode == "duplex" and idx == 0)
                        else None
                    )
                    res = await run_vlm_episode(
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
                    f"[{args.label} | {mode:11s}] {scenario:18s} s={seed} "
                    f"rew={res['reward']:7.1f} k={res['kills']:2d} hp={res['hp_end']:3d} "
                    f"tics={res['tics']:4d}/{res['max_tics']:4d} turns={res['turns']:3d} "
                    f"p50={res['p50_latency_ms']:5.1f}ms ok={res['parse_ok_rate']:.2f} "
                    f"preempt={res['server_preemptions']:2d} inval={res['invalidations']:2d}",
                    flush=True,
                )

    summary: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "ws_url": args.ws_url,
        "vizdoom_version": vzd.__version__,
        "tick_hz": TICK_HZ,
        "seeds": seeds,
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
                "p50_latency_ms": round(
                    statistics.median(e["p50_latency_ms"] for e in eps), 1
                ),
                "mean_parse_ok": round(
                    statistics.mean(e["parse_ok_rate"] for e in eps), 3
                ),
                "total_preemptions": sum(e["server_preemptions"] for e in eps),
                "total_invalidations": sum(e["invalidations"] for e in eps),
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
