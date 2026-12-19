#!/usr/bin/env python3
"""Solaris Run live harness: DeepSeek-V4.1 (H20, /v1/realtime) plays a ThreeRT path-traced 3D runner.

Honest timing model (the world never waits for the model):
  observe frame f_k -> send to model -> model replies after latency L (measured end to end)
  -> the game advances round(L * 30) frames while the model was thinking -> the action is applied
  -> the latest frame is the next observation.
Frames are rendered in lockstep (so every frame can be saved losslessly), but game time between an
observation and the action it produced equals the measured model latency, exactly as if live.

Input to the model: the rendered frame (no DOM, no coordinates) plus a one-line HUD title
(lane, rings, hits, speed) that a human player would also see.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from PIL import Image
import websockets

HERE = Path(__file__).resolve().parent
THREERT_ROOT = Path(os.environ.get(
    "THREERT_ROOT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/ThreeRT",
))
OUT = Path(os.environ.get(
    "SOLARIS_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/solaris_live",
))
WS_URL = os.environ.get("SKY_DSV41_WS", "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
FPS = 30
VLM_W, VLM_H = 896, 504

KEYS = {
    "a": "left", "left": "left", "arrowleft": "left",
    "d": "right", "right": "right", "arrowright": "right",
    "space": "jump", " ": "jump", "w": "jump", "up": "jump", "arrowup": "jump",
    "h": "escalate",
}

PROMPT = (
    "You are playing Solaris Run, a live 3D runner. The red ball runs forward on its own along a 3-lane stone causeway.\n"
    "Each turn emit one or two key presses (or wait), no prose:\n"
    "  press(a) = move one lane left, press(d) = move one lane right (press twice to cross two lanes),\n"
    "  press(space) = jump, wait(300) = keep going.\n"
    "Obstacles come in rows: tall green hedges and orange-red stone walls block lanes, so steer into the open lane. "
    "Gold rings line up in the open lane, follow them. A thin brass bar across all three lanes must be jumped: "
    "press space when it is about two floor tiles ahead. Later some orange walls slide between two lanes, so pick the side it is leaving. "
    "The world keeps moving while you think, so act early. The window title shows your lane, rings, hits and speed."
)

INTERRUPT = "Faster please, and give me golden-hour light. Press h, then keep running."


def jpeg_url(path: Path) -> str:
    im = Image.open(path).convert("RGB").resize((VLM_W, VLM_H), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=74)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Runner:
    def __init__(self, bundle: Path, frames: Path):
        self.frames = frames
        frames.mkdir(parents=True, exist_ok=True)
        for p in frames.glob("*.png"):
            p.unlink()
        self.idx = 0
        self.state = {"lane": 0, "rings": 0, "ringsTotal": 0, "hits": 0, "passed": 0, "cleared": 0, "speed": 0.0, "goal": False, "fast": False}
        self.events = []
        self.gpu = []
        self._lines = []
        self._waiters = []
        self._lock = threading.Lock()
        self.p = subprocess.Popen(
            [str(THREERT_ROOT / "renderer/target/release/threert-render"), "live", str(bundle), "--assets", str(THREERT_ROOT),
             "--presets", str(THREERT_ROOT / "presets"), "--width", "1920", "--height", "1080", "--scale", "0.67",
             "--spp", "2", "--bounces", "4", "--reconstruction", "metalfx-denoised", "--fps", str(FPS)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        self.wait_line("fps on", 40)
        self.send({"cmd": "lockstep", "dt": 1 / FPS})

    def _read(self):
        for raw in self.p.stderr:
            line = raw.rstrip("\n")
            with self._lock:
                self._lines.append(line)
                m = re.search(r"GPU\s+([\d.]+)\s+ms", line)
                if m:
                    self.gpu.append(float(m.group(1)))
                if "[game] solaris " in line:
                    j = re.search(r"(\{.*\})", line)
                    if j:
                        ev = json.loads(j.group(1))
                        ev["frame"] = self.idx
                        self.events.append(ev)
                        self.state.update({k: ev[k] for k in self.state if k in ev})
                keep = []
                for s, e, box in self._waiters:
                    if s in line:
                        box.append(line)
                        e.set()
                    else:
                        keep.append((s, e, box))
                self._waiters = keep

    def wait_line(self, s, timeout=30.0):
        e, box = threading.Event(), []
        with self._lock:
            self._waiters.append((s, e, box))
        if not e.wait(timeout):
            raise TimeoutError(s)
        return box[0]

    def send(self, o):
        self.p.stdin.write(json.dumps(o) + "\n")
        self.p.stdin.flush()

    def step(self, n=1) -> Path:
        last = None
        for _ in range(max(1, n)):
            last = self.frames / f"f_{self.idx:05d}.png"
            self.send({"cmd": "frames", "n": 1, "snapshot": str(last)})
            self.wait_line(str(last), 30)
            self.idx += 1
        return last

    def event(self, name):
        self.send({"cmd": "event", "type": name, "payload": {}})

    def close(self):
        try:
            self.send({"cmd": "quit"})
            self.p.wait(timeout=8)
        except Exception:
            self.p.kill()


async def open_session():
    ws = await websockets.connect(WS_URL, max_size=32 << 20, ping_interval=None, proxy=None, compression=None)
    await ws.send(json.dumps({"type": "session.update", "session": {
        "input_audio_format": "pcm16", "turn_detection": None, "audio_output": None, "reasoning_effort": "none",
        "max_new_tokens": 64,
        "computer_use": {"enabled": True, "screen_width": VLM_W, "screen_height": VLM_H, "budget_tokens": 16384, "max_steps": 400},
    }}))
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(ev)


async def next_commands(ws, timeout=30.0):
    t0 = time.monotonic()
    cmd, text = None, []
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "computer.commands":
            cmd = ev
        elif et == "response.text.delta":
            text.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.completed":
            break
        elif et == "error":
            raise RuntimeError(ev)
    return cmd, "".join(text).strip(), (time.monotonic() - t0) * 1000.0


def hud(st) -> str:
    lane = {-1: "left", 0: "center", 1: "right"}.get(st["lane"], "center")
    return (f"Solaris Run | lane {lane} | rings {st['rings']}/{st['ringsTotal']} | rows {st['passed']}/50 | "
            f"hits {st['hits']} | {st['speed']:.1f} m/s")


async def main(max_turns: int, interrupt_row: int):
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = OUT / "solaris.js"
    r = subprocess.run(["node", str(THREERT_ROOT / "tools/bundle-game.ts"), str(HERE / "solaris_run.game.ts"), "-o", str(bundle)],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip(), flush=True)

    run = Runner(bundle, OUT / "frames")
    frame = run.step(45)  # opening shot, ball resting at the start
    ws = await open_session()
    await ws.send(json.dumps({"type": "input_screen_frame", "image": jpeg_url(frame), "width": VLM_W, "height": VLM_H,
                              "front_app": "ThreeRT", "window_title": hud(run.state), "ax_elements": "", "frame_seq": 1, "passive": True}))
    await ws.send(json.dumps({"type": "input_text", "text": PROMPT}))
    run.event("go")
    t_go = run.idx / FPS

    turns, dialogue = [], [{"t": t_go - 1.2, "who": "you", "text": "Run the causeway: dodge the hedges and walls, jump the brass bars, grab the rings."}]
    interrupted = False
    seq = 1
    try:
        for turn in range(1, max_turns + 1):
            cmd_ev, text, ms = await next_commands(ws)
            t_obs = run.idx / FPS
            # The world moved on while the model was thinking.
            run.step(max(1, round(ms / 1000.0 * FPS)))
            actions = []
            for c in (cmd_ev or {}).get("commands", [])[:2]:
                kind = str(c.get("kind", ""))
                if kind in ("press", "key"):
                    a = KEYS.get(str(c.get("key", "")).lower().strip())
                    if a:
                        actions.append(a)
                elif kind == "wait":
                    actions.append("wait")
            t_act = run.idx / FPS
            for i, a in enumerate(actions):
                if a != "wait":
                    run.event(a)
                if i + 1 < len(actions):
                    run.step(3)
            frame = run.step(1)
            st = dict(run.state)
            turns.append({"turn": turn, "t_obs": round(t_obs, 3), "t_act": round(t_act, 3), "latency_ms": round(ms, 1),
                          "actions": actions or ["none"], "text": text[:120], "lane": st["lane"], "rings": st["rings"],
                          "hits": st["hits"], "passed": st["passed"]})
            if turn <= 6 or turn % 10 == 0 or st["goal"]:
                print(f"  turn {turn:3d} {ms:5.0f}ms {','.join(actions) or '-':14s} lane={st['lane']:+d} rows={st['passed']:2d}/50 "
                      f"rings={st['rings']:3d} hits={st['hits']} t={run.idx / FPS:6.1f}s", flush=True)

            if st["goal"]:
                run.step(100)
                break

            seq += 1
            await ws.send(json.dumps({"type": "computer.command.results", "batch_id": (cmd_ev or {}).get("batch_id", f"sr-{turn}"),
                                      "aborted": False, "has_done": False, "screen_changed": True, "changed_cells": 90,
                                      "pixel_diff_mad": 8.0, "image": jpeg_url(frame), "width": VLM_W, "height": VLM_H,
                                      "front_app": "ThreeRT", "window_title": hud(st), "ax_elements": "", "frame_seq": seq,
                                      "results": [{"index": i, "kind": "press", "ok": True} for i in range(max(1, len(actions)))]}))
            if not interrupted and st["passed"] >= interrupt_row:
                interrupted = True
                dialogue.append({"t": run.idx / FPS, "who": "you", "text": INTERRUPT})
                await ws.send(json.dumps({"type": "input_text", "text": INTERRUPT}))
                print(f"  >>> user message at t={run.idx / FPS:.1f}s: {INTERRUPT}", flush=True)
    finally:
        await ws.close()
        run.close()

    lat = sorted(t["latency_ms"] for t in turns)
    st = run.state
    report = {
        "game": "Solaris Run (ThreeRT, 3 lanes, 50 obstacle rows)",
        "model": "DeepSeek-V4.1-Flash-1214 on H20 via /v1/realtime",
        "renderer": "ThreeRT hardware path tracing, Apple M4 Pro, 1920x1080, MetalFX denoised, 30 fps lockstep",
        "timing": "game time advanced by the measured model latency before every action (the world never waits)",
        "model_input": "rendered frame (896x504 JPEG) + HUD title line; no DOM, no coordinates, no game state API",
        "turns": len(turns),
        "frames": run.idx,
        "game_seconds": round(run.idx / FPS, 2),
        "goal": st["goal"],
        "rows_passed": st["passed"],
        "rows_cleared": st["cleared"],
        "hits": st["hits"],
        "rings": st["rings"],
        "rings_total": st["ringsTotal"],
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_p90": lat[int(len(lat) * 0.9)] if lat else None,
        "gpu_ms_p50": sorted(run.gpu)[len(run.gpu) // 2] if run.gpu else None,
        "dialogue": dialogue,
        "turn_log": turns,
        "game_events": run.events,
    }
    (OUT / "solaris_timeline.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nDONE turns={len(turns)} game={report['game_seconds']}s goal={st['goal']} rows {st['cleared']}/{st['passed']} clean, "
          f"hits={st['hits']} rings={st['rings']}/{st['ringsTotal']} p50={report['latency_ms_p50']}ms", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-turns", type=int, default=260)
    ap.add_argument("--interrupt-row", type=int, default=24)
    a = ap.parse_args()
    asyncio.run(main(a.max_turns, a.interrupt_row))
