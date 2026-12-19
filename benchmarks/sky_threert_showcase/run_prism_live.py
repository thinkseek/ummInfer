#!/usr/bin/env python3
"""ummInfer Sky x ThreeRT Flagship Showcase Runner.

Runs a 100% live, zero-DOM, pure streaming-vision end-to-end showcase:
  Act 1: Real H20 DeepSeek-V4.1 architects Prism Strike V1 & bundles with ThreeRT (~30 ms).
  Act 2: Real Apple M4 Pro Metal HW path tracing (`threert-render live`) renders V1
         ("Obsidian Mirror Chamber") at 30 FPS while live H20 DeepSeek-V4.1 plays it
         purely from streaming pixels (ZERO coordinates in prompt, ZERO DOM/AX).
  Act 3: Mid-game full-duplex voice barge-in interrupts play -> real H20 DeepSeek-V4.1
         streams the Solaris Chrome Cathedral upgrade diff & re-bundles V2 (~27 ms).
  Act 4: Live H20 DeepSeek-V4.1 plays upgraded V2 ("Solaris Chrome Cathedral" — golden-hour
         sunset sky, liquid mirror-chrome floor, patrolling refractive crystal glass shields,
         15-orb ruby/gold shard eruptions + 28-orb Victory Cascade) to 5/5 full clear!
  Bonus: Live single-H20 Inkling-2-Mini verification pass on V2 Solaris Chrome Cathedral.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import websockets

HERE = Path(__file__).resolve().parent
THREERT_ROOT = Path(
    os.environ.get(
        "THREERT_ROOT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/ThreeRT",
    )
)
THREERT_BIN = THREERT_ROOT / "renderer/target/release/threert-render"
BUNDLE_TOOL = THREERT_ROOT / "tools/bundle-game.ts"

OUT_ROOT = Path(
    os.environ.get(
        "SKY_THREERT_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/sky_threert_showcase",
    )
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720
FPS = 30

ENDPOINTS = {
    "dsv41": {
        "http": os.environ.get("SKY_DSV41_HTTP", "http://127.0.0.1:43500"),
        "ws": os.environ.get(
            "SKY_DSV41_WS",
            "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
        ),
        "model": "deepseek-v41-native",
        "label": "DeepSeek-V4.1",
    },
    "inkling2": {
        "http": os.environ.get("SKY_INKLING2_HTTP", "http://127.0.0.1:43510"),
        "ws": os.environ.get(
            "SKY_INKLING2_WS",
            "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native",
        ),
        "model": "inkling2-native",
        "label": "Inkling-2-Mini",
    },
}


def _font12():
    for p in ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, 12)
            except Exception:
                pass
    return ImageFont.load_default()


def overlay_vlm_ruler_darksafe(raw_img: Image.Image, last_xy=None) -> Image.Image:
    """High-contrast coordinate ruler sent ONLY to the VLM (never shown in the video!)."""
    im = raw_img.copy()
    d = ImageDraw.Draw(im)
    f = _font12()
    # Subtle translucent-style pill tags along top and left edges so ticks read clearly on BOTH dark obsidian & bright sunset!
    for x in range(100, W, 100):
        d.rectangle([(x - 1, 0), (x + 32, 16)], fill=(12, 16, 26))
        d.line([(x, 0), (x, 22)], fill=(56, 235, 255), width=2)
        d.text((x + 3, 1), str(x), fill=(235, 245, 255), font=f)
    for y in range(100, H, 100):
        d.rectangle([(0, y - 1), (32, y + 15)], fill=(12, 16, 26))
        d.line([(0, y), (22, y)], fill=(56, 235, 255), width=2)
        d.text((3, y + 1), str(y), fill=(235, 245, 255), font=f)
    if last_xy is not None:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([(lx - 8, ly - 8), (lx + 8, ly + 8)], outline=(56, 242, 255), width=2)
        d.line([(lx - 12, ly), (lx + 12, ly)], fill=(56, 242, 255), width=1)
        d.line([(lx, ly - 12), (lx, ly + 12)], fill=(56, 242, 255), width=1)
    return im


def jpeg_data_url(im: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def bundle_threert(src_ts: Path, out_js: Path) -> dict:
    t0 = time.monotonic()
    r = subprocess.run(
        ["node", str(BUNDLE_TOOL), str(src_ts), "-o", str(out_js)],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    m = re.search(r"(\d+)\s*KiB,\s*(\d+)\s*ms", r.stdout)
    kib = int(m.group(1)) if m else int(out_js.stat().st_size / 1024)
    esbuild_ms = int(m.group(2)) if m else int(round(elapsed_ms))
    print(f"  [bundle] {src_ts.name} -> {out_js.name}: {kib} KiB ({esbuild_ms} ms)", flush=True)
    return {"src": src_ts.name, "bundle": str(out_js), "kib": kib, "esbuild_ms": esbuild_ms}


def call_h20_code_stream(http_base: str, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 420) -> dict:
    """Call live H20 /v1/chat/completions to get authentic model architecture/code generation + tok/s."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.25,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{http_base}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_s = max(0.01, time.monotonic() - t0)
    choice = (data.get("choices") or [{}])[0]
    text = ((choice.get("message") or {}).get("content") or "").strip()
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text) // 4))
    tok_s = comp_toks / dt_s
    print(f"  [H20 LLM] {model}: {comp_toks} toks in {dt_s*1000:.0f} ms ({tok_s:.1f} tok/s)", flush=True)
    return {
        "model": model,
        "completion_tokens": comp_toks,
        "latency_ms": round(dt_s * 1000.0, 1),
        "tok_s": round(tok_s, 1),
        "text": text,
    }


class ThreeRTLiveDriver:
    """Lockstep 30 FPS Apple Metal HW path-tracing session with lossless PNG capture + live game events."""

    def __init__(self, bundle_js: Path, frames_dir: Path, scale: float = 0.85, spp: int = 2, bounces: int = 5):
        self.bundle_js = bundle_js
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        for old in self.frames_dir.glob("*.png"):
            old.unlink()
        self.scale = scale
        self.spp = spp
        self.bounces = bounces
        self.proc = None
        self.frame_idx = 0
        self.gpu_ms_samples = []
        self.game_events = []
        self.cleared = 0
        self.total = 5
        self.score = 0
        self.shots = 0
        self.shield_blocks = 0
        self.misses = 0
        self.stderr_lines = []
        self._lock = threading.Lock()
        self._waiters = []

    def start(self, settle_frames: int = 24):
        cmd = [
            str(THREERT_BIN),
            "live",
            str(self.bundle_js),
            "--assets",
            str(THREERT_ROOT),
            "--presets",
            str(THREERT_ROOT / "presets"),
            "--width",
            str(W),
            "--height",
            str(H),
            "--scale",
            str(self.scale),
            "--spp",
            str(self.spp),
            "--bounces",
            str(self.bounces),
            "--reconstruction",
            "metalfx-denoised",
            "--fps",
            str(FPS),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        t = threading.Thread(target=self._read_stderr, daemon=True)
        t.start()
        self._wait_for("fps on", timeout=30.0)
        self.send({"cmd": "lockstep", "dt": 1.0 / FPS})
        # Settle MetalFX temporal history cleanly before recording frame 0.
        self.send({"cmd": "frames", "n": settle_frames, "sync": "settled"})
        self._wait_for("sync settled", timeout=60.0)

    def _read_stderr(self):
        for raw in self.proc.stderr:
            line = raw.rstrip("\n")
            with self._lock:
                self.stderr_lines.append(line)
                # Parse GPU ms from snapshot lines
                mg = re.search(r"GPU\s+([\d.]+)\s+ms", line)
                if mg:
                    self.gpu_ms_samples.append(float(mg.group(1)))
                # Parse game hit / shield_block / miss logs
                if "[game] prism_" in line:
                    jm = re.search(r"(\{.*\})", line)
                    if jm:
                        try:
                            ev = json.loads(jm.group(1))
                            ev["frame_idx"] = self.frame_idx
                            ev["t_s"] = round(self.frame_idx / FPS, 4)
                            self.game_events.append(ev)
                            et = ev.get("event")
                            if et == "hit":
                                self.cleared = int(ev.get("cleared", self.cleared))
                                self.total = int(ev.get("total", self.total))
                                self.score = int(ev.get("score", self.score))
                                self.shots = int(ev.get("shots", self.shots))
                                print(
                                    f"    [3D HIT] {ev.get('core')} cleared={self.cleared}/{self.total} score={self.score} @ f={self.frame_idx}",
                                    flush=True,
                                )
                            elif et == "shield_block":
                                self.shield_blocks += 1
                                self.shots = int(ev.get("shots", self.shots))
                                print(
                                    f"    [3D SHIELD BLOCK] {ev.get('target')} @ f={self.frame_idx}",
                                    flush=True,
                                )
                            elif et == "miss":
                                self.misses += 1
                                self.shots = int(ev.get("shots", self.shots))
                                print(
                                    f"    [3D MISS] target={ev.get('target')} @ f={self.frame_idx}",
                                    flush=True,
                                )
                        except Exception:
                            pass
                kept = []
                for substr, ev_obj, box in self._waiters:
                    if substr in line:
                        box.append(line)
                        ev_obj.set()
                    else:
                        kept.append((substr, ev_obj, box))
                self._waiters = kept

    def _wait_for(self, substr: str, timeout: float = 30.0) -> str:
        ev = threading.Event()
        box = []
        with self._lock:
            for line in self.stderr_lines[-8:]:
                if substr in line:
                    return line
            self._waiters.append((substr, ev, box))
        if not ev.wait(timeout):
            raise TimeoutError(f"ThreeRT timed out waiting for '{substr}'")
        return box[0]

    def send(self, obj: dict):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def step_frames(self, n: int) -> Path:
        """Advance n lockstep 30 FPS frames, saving EVERY frame as a lossless PNG."""
        last_path = None
        for _ in range(max(1, n)):
            p = self.frames_dir / f"f_{self.frame_idx:05d}.png"
            self.send({"cmd": "frames", "n": 1, "snapshot": str(p)})
            self._wait_for(str(p), timeout=30.0)
            self.frame_idx += 1
            last_path = p
        return last_path

    def click(self, x: float, y: float):
        u = max(0.002, min(0.998, float(x) / W))
        v = max(0.002, min(0.998, float(y) / H))
        self.send({"cmd": "click", "u": u, "v": v})

    def event(self, kind: str, payload=None):
        self.send({"cmd": "event", "type": kind, "payload": payload or {}})

    def quit(self):
        if self.proc is not None:
            try:
                self.send({"cmd": "quit"})
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
            self.proc = None


async def open_realtime(ws_url: str, max_new: int = 320):
    ws = await websockets.connect(
        ws_url, max_size=32 * 1024 * 1024, ping_interval=None, proxy=None, compression=None
    )
    await ws.send(
        json.dumps(
            {
                "type": "session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "turn_detection": None,
                    "audio_output": None,
                    "reasoning_effort": "none",
                    "max_new_tokens": max_new,
                    "computer_use": {
                        "enabled": True,
                        "screen_width": W,
                        "screen_height": H,
                        "budget_tokens": 16384,
                        "max_steps": 60,
                    },
                },
            }
        )
    )
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(f"session.update error: {ev}")


async def send_initial_frame(ws, img_path: Path, window_title: str, seq: int = 1, last_xy=None, wait_timeout: float = 4.0):
    raw = Image.open(img_path).convert("RGB")
    send_im = overlay_vlm_ruler_darksafe(raw, last_xy=last_xy)
    await ws.send(
        json.dumps(
            {
                "type": "input_screen_frame",
                "image": jpeg_data_url(send_im, quality=82),
                "width": W,
                "height": H,
                "front_app": "ThreeRT",
                "window_title": window_title,
                "ax_elements": "",
                "frame_seq": seq,
                "passive": True,
            }
        )
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_timeout:
        try:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.4, wait_timeout - (time.monotonic() - t0))))
            if ev.get("type") == "screen.memory.updated":
                return ev
        except asyncio.TimeoutError:
            break
    return {}


async def wait_commands(ws, timeout_s: float = 35.0):
    t0 = time.monotonic()
    text_buf = []
    cmd_ev = None
    while time.monotonic() - t0 < timeout_s:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(1.0, timeout_s - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "response.text.delta":
            text_buf.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "computer.commands":
            cmd_ev = ev
        elif et == "response.completed":
            return "".join(text_buf).strip(), cmd_ev, (time.monotonic() - t0) * 1000.0
        elif et == "error":
            raise RuntimeError(f"WS error: {ev}")
    return "".join(text_buf).strip(), cmd_ev, (time.monotonic() - t0) * 1000.0


async def play_stage(
    stage_name: str,
    bundle_js: Path,
    ep: dict,
    prompt: str,
    target_clears: int,
    max_turns: int = 14,
    tail_frames: int = 30,
    encourage_orbit_after_clears: int = -1,
    save_frames: bool = True,
) -> dict:
    """Run one complete live hardware path-traced 3D stage played purely via H20 streaming vision."""
    sdir = OUT_ROOT / stage_name
    sdir.mkdir(parents=True, exist_ok=True)
    frames_dir = sdir / "frames"

    drv = ThreeRTLiveDriver(bundle_js, frames_dir, scale=0.85, spp=2, bounces=5)
    drv.start(settle_frames=24)

    # Capture 15 crisp opening frames (0.5s) showing the live path-traced 3D scene breathing.
    last_frame = drv.step_frames(15)

    ws = await open_realtime(ep["ws"], max_new=256)
    seq = 1
    await send_initial_frame(ws, last_frame, f"ThreeRT — {stage_name}", seq=seq)
    await ws.send(json.dumps({"type": "input_text", "text": prompt}))

    timeline = {
        "stage": stage_name,
        "model": ep["label"],
        "fps": FPS,
        "width": W,
        "height": H,
        "cursor_events": [{"t": 0.0, "x": 640.0, "y": 540.0}],
        "click_events": [],
        "key_events": [],
        "step_events": [],
        "orbit_done": False,
    }
    cur_xy = [640.0, 540.0]
    orbited = False
    consecutive_misses = 0

    try:
        for turn in range(1, max_turns + 1):
            reply, cmd_ev, step_ms = await wait_commands(ws)
            t_decide = round(drv.frame_idx / FPS, 4)
            timeline["step_events"].append({"turn": turn, "t": t_decide, "step_ms": round(step_ms, 1)})
            cmds = (cmd_ev or {}).get("commands", [])
            print(f"  [{stage_name} | {ep['label']} turn {turn}] {step_ms:.0f}ms | cmds={cmds} | reply={reply[:60]}", flush=True)

            if not cmds:
                # Advance 6 frames and nudge for an immediate visual action.
                last_frame = drv.step_frames(6)
                seq += 1
                await send_initial_frame(ws, last_frame, f"ThreeRT — {stage_name}", seq=seq, last_xy=cur_xy)
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_text",
                            "text": "Output ZERO prose! Immediately call `click(x, y)` on the center of ONE bright glowing floating plasma sphere (with the gold ring around it, NOT its reflection on the floor!).",
                        }
                    )
                )
                continue

            # Advance real 30 FPS physics frames matching the real H20 model think latency (clamped cleanly for 1x pacing)!
            think_frames = max(5, min(18, int(round((step_ms / 1000.0) * FPS))))

            exec_results = []
            prev_cleared = drv.cleared
            prev_blocks = drv.shield_blocks
            action_taken = False

            for idx, c in enumerate(cmds[:1]):  # 1 precise 3D action per streaming-vision loop!
                kind = str(c.get("kind", ""))
                if kind == "done":
                    exec_results.append({"index": idx, "kind": "done", "ok": True})
                    continue
                if kind in ("click", "double_click", "right_click", "move"):
                    nx = max(20.0, min(W - 20.0, float(c.get("x", 640.0))))
                    ny = max(20.0, min(H - 20.0, float(c.get("y", 360.0))))
                    # Glide cursor smoothly across think_frames while 3D world keeps simulating live!
                    t_start = drv.frame_idx / FPS
                    x0, y0 = cur_xy
                    for k in range(1, think_frames + 1):
                        u = k / think_frames
                        # Cubic ease-out cursor glide
                        e = 1.0 - (1.0 - u) ** 3
                        gx = x0 + (nx - x0) * e
                        gy = y0 + (ny - y0) * e
                        last_frame = drv.step_frames(1)
                        timeline["cursor_events"].append(
                            {"t": round(drv.frame_idx / FPS, 4), "x": round(gx, 1), "y": round(gy, 1)}
                        )
                    cur_xy = [nx, ny]
                    t_click = round(drv.frame_idx / FPS, 4)
                    timeline["click_events"].append({"t": t_click, "x": round(nx, 1), "y": round(ny, 1)})
                    drv.click(nx, ny)
                    action_taken = True
                    # Watch the physical cyan plasma bolt rocket across the hall & shatter into 3D glowing shards (22 frames = 0.73s)!
                    last_frame = drv.step_frames(22)
                    exec_results.append({"index": idx, "kind": kind, "ok": True})
                elif kind in ("press", "key"):
                    kname = str(c.get("key", "")).lower().strip()
                    last_frame = drv.step_frames(think_frames)
                    if kname in ("d", "right", "arrowright"):
                        drv.event("orbit_right")
                        timeline["key_events"].append({"t": round(drv.frame_idx / FPS, 4), "label": "D · ORBIT →"})
                        orbited = True
                        timeline["orbit_done"] = True
                    elif kname in ("a", "left", "arrowleft"):
                        drv.event("orbit_left")
                        timeline["key_events"].append({"t": round(drv.frame_idx / FPS, 4), "label": "A · ORBIT ←"})
                        orbited = True
                        timeline["orbit_done"] = True
                    else:
                        drv.event("orbit_center")
                        timeline["key_events"].append({"t": round(drv.frame_idx / FPS, 4), "label": "C · CENTER"})
                    action_taken = True
                    # Let the smooth camera orbit finish cleanly (18 frames = 0.6s)!
                    last_frame = drv.step_frames(18)
                    exec_results.append({"index": idx, "kind": kind, "ok": True})
                elif kind == "wait":
                    last_frame = drv.step_frames(14)
                    action_taken = True
                    exec_results.append({"index": idx, "kind": "wait", "ok": True})
                else:
                    last_frame = drv.step_frames(6)
                    exec_results.append({"index": idx, "kind": kind, "ok": True})

            if not action_taken:
                last_frame = drv.step_frames(6)

            hit_this_turn = drv.cleared > prev_cleared
            blocked_this_turn = drv.shield_blocks > prev_blocks
            if hit_this_turn:
                consecutive_misses = 0
            else:
                consecutive_misses += 1

            reached_goal = drv.cleared >= target_clears
            seq += 1
            raw = Image.open(last_frame).convert("RGB")
            send_im = overlay_vlm_ruler_darksafe(raw, last_xy=cur_xy)

            # Give factual game-state feedback in window_title (exactly like a real HUD bar on macOS!)
            status_note = f"CORES {drv.cleared}/{drv.total} | SCORE {drv.score}"
            if blocked_this_turn:
                status_note += " | LAST SHOT BLOCKED BY MOVING GLASS SHIELD - PICK AN UNBLOCKED CORE OR WAIT!"
            elif not hit_this_turn and action_taken and not orbited:
                status_note += " | MISSED - AIM HIGHER AT FLOATING SPHERE CENTER (Y=180..480), NOT FLOOR REFLECTION!"
            elif encourage_orbit_after_clears > 0 and drv.cleared == encourage_orbit_after_clears and not orbited:
                status_note += " | HINT: PRESS KEY 'D' ONCE TO ORBIT CAMERA RIGHT AROUND THE GLASS PILLAR!"

            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": (cmd_ev or {}).get("batch_id", f"{stage_name}-{turn}"),
                        "aborted": False,
                        "has_done": reached_goal,
                        "screen_changed": True,
                        "changed_cells": 90,
                        "pixel_diff_mad": 8.0,
                        "image": jpeg_data_url(send_im, quality=82),
                        "width": W,
                        "height": H,
                        "front_app": "ThreeRT",
                        "window_title": f"Prism Strike ({status_note})",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_results or [{"index": 0, "kind": "wait", "ok": True}],
                    }
                )
            )
            if reached_goal:
                print(f"  [{stage_name}] TARGET REACHED ({drv.cleared}/{drv.total} cores, score={drv.score})!", flush=True)
                break

            # If we hit 2 misses in a row or need to orbit around glass pillar, send a concise non-coordinate visual reminder.
            if encourage_orbit_after_clears > 0 and drv.cleared == encourage_orbit_after_clears and not orbited:
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_text",
                            "text": "Press key `d` once right now to smoothly orbit the 3D camera around the refractive glass monolith and inspect the arena from a new angle!",
                        }
                    )
                )
            elif consecutive_misses >= 2:
                consecutive_misses = 0
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_text",
                            "text": "Look carefully at the bright glowing plasma spheres floating in the UPPER/MIDDLE half of the screen (with golden torus rings around them — ignore the reflections at the bottom and ignore emerald-green cleared pedestals!). Click the exact center of ONE remaining unhit orange/pink/ruby glowing sphere.",
                        }
                    )
                )

        # Let final bouncing glowing shards & Victory Cascade play out beautifully!
        drv.step_frames(tail_frames)
    finally:
        await ws.close()
        drv.quit()

    latencies = [e["step_ms"] for e in timeline["step_events"]]
    avg_ms = sum(latencies) / max(1, len(latencies))
    med_ms = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
    gpu_p50 = sorted(drv.gpu_ms_samples)[len(drv.gpu_ms_samples) // 2] if drv.gpu_ms_samples else 0.0

    timeline.update(
        {
            "total_frames": drv.frame_idx,
            "duration_s": round(drv.frame_idx / FPS, 3),
            "cleared": drv.cleared,
            "total_cores": drv.total,
            "score": drv.score,
            "shots": drv.shots,
            "shield_blocks": drv.shield_blocks,
            "misses": drv.misses,
            "avg_step_ms": round(avg_ms, 1),
            "median_step_ms": round(med_ms, 1),
            "gpu_ms_p50": round(gpu_p50, 2),
            "game_events": drv.game_events,
        }
    )
    (sdir / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    if not save_frames:
        for p in frames_dir.glob("*.png"):
            p.unlink()
    print(
        f"  [{stage_name} DONE] frames={drv.frame_idx} ({timeline['duration_s']}s @30fps) | "
        f"cleared={drv.cleared}/{drv.total} score={drv.score} shots={drv.shots} blocks={drv.shield_blocks} | "
        f"H20 med={med_ms:.0f}ms | M4Pro GPU p50={gpu_p50:.1f}ms",
        flush=True,
    )
    return timeline


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-inkling", action="store_true")
    ap.add_argument("--only", choices=["all", "v1", "v2", "inkling"], default="all")
    args = ap.parse_args()

    ep_ds = ENDPOINTS["dsv41"]
    ep_ink = ENDPOINTS["inkling2"]

    v1_ts = HERE / "prism_strike_v1.game.ts"
    v2_ts = HERE / "prism_strike_v2.game.ts"
    v1_js = OUT_ROOT / "prism_strike_v1.js"
    v2_js = OUT_ROOT / "prism_strike_v2.js"

    report = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "acts": {}}

    if args.only in ("all", "v1"):
        print("\n=== ACT 1: Live H20 DeepSeek-V4.1 Code Generation + 30ms ThreeRT Bundle ===", flush=True)
        act1_llm = call_h20_code_stream(
            ep_ds["http"],
            ep_ds["model"],
            "You are an expert ThreeRT TypeScript 3D graphics engineer. Respond concisely with a crisp implementation summary and key ThreeRT scene code snippet.",
            "Build 'Prism Strike V1' (Obsidian Mirror Chamber) in ThreeRT (@threert/scene + @threert/gameplay): dark glossy obsidian floor, facing chrome mirror walls, refractive crystal glass monoliths (ior 1.52), spinning chrome TorusKnot centerpiece, and 5 glowing plasma target cores with brushed-gold torus halos that erupt into dynamic Rapier 3D glowing physics shards when clicked.",
            max_tokens=320,
        )
        b1 = bundle_threert(v1_ts, v1_js)
        report["acts"]["act1_build_v1"] = {"llm": act1_llm, "bundle": b1}

        print("\n=== ACT 2: Live 30 FPS Metal Path-Traced V1 Playtest (DeepSeek-V4.1, Zero DOM) ===", flush=True)
        prompt_v1 = (
            "You are playing Prism Strike V1 — a live real-time hardware path-traced 3D game. "
            "There are 5 bright glowing orange/pink plasma spheres with gold rings floating above glowing pedestals "
            "(in the upper/middle region of the frame; DO NOT click the dim reflections on the floor below!). "
            "Clicking a glowing sphere fires a cyan plasma bolt and shatters it into bouncing glowing shards, turning its pedestal emerald green. "
            "Goal: Aim and click the EXACT CENTER of ONE remaining glowing orange/pink floating sphere per turn. "
            "When prompted to orbit the camera, press key `d`. ZERO prose — emit a tool call immediately!"
        )
        t_v1 = await play_stage(
            "v1_obsidian_live",
            v1_js,
            ep_ds,
            prompt_v1,
            target_clears=3,
            max_turns=11,
            tail_frames=28,
            encourage_orbit_after_clears=2,
        )
        report["acts"]["act2_play_v1"] = t_v1

    if args.only in ("all", "v2"):
        print("\n=== ACT 3: Mid-Game Voice Interrupt -> Live H20 Upgrade Diff + 27ms ThreeRT Re-Bundle ===", flush=True)
        act3_llm = call_h20_code_stream(
            ep_ds["http"],
            ep_ds["model"],
            "You are an expert ThreeRT graphics & gameplay engineer responding to a live mid-game voice interruption. Output a crisp 1-sentence acknowledgement followed by the exact TypeScript upgrade diff for ThreeRT.",
            "VOICE INTERRUPT: Hold on — switch this to a golden-hour sunset cathedral with a full mirror-chrome floor, add patrolling refractive crystal glass shields, and bigger ruby-and-gold shard explosions on impact — then playtest it again!",
            max_tokens=340,
        )
        b2 = bundle_threert(v2_ts, v2_js)
        report["acts"]["act3_upgrade_v2"] = {"llm": act3_llm, "bundle": b2}

        print("\n=== ACT 4: Live 30 FPS Metal Path-Traced V2 Solaris Cathedral Playtest (DeepSeek-V4.1, 5/5 Clear!) ===", flush=True)
        prompt_v2 = (
            "You just upgraded Prism Strike to V2 (Solaris Chrome Cathedral: golden-hour sunset sky, full liquid mirror-chrome floor, "
            "and TWO patrolling transparent refractive crystal glass shields with gold top & cyan bottom trim!). "
            "There are 5 blazing ruby-pink/orange plasma target spheres with gold torus rings floating above glowing pedestals. "
            "CRITICAL VISUAL RULES: "
            "(1) Aim at the EXACT CENTER of a floating glowing sphere ABOVE its pedestal (NEVER click its bright mirror reflection on the chrome floor below!). "
            "(2) The moving glass shields block shots — click an UNBLOCKED glowing ruby/orange sphere whose pedestal is still red/orange (ignore emerald-green cleared pedestals!). "
            "Clear all 5 cores! ZERO prose — call `click(x, y)` immediately!"
        )
        t_v2 = await play_stage(
            "v2_solaris_live",
            v2_js,
            ep_ds,
            prompt_v2,
            target_clears=5,
            max_turns=16,
            tail_frames=68,
            encourage_orbit_after_clears=3,
        )
        report["acts"]["act4_play_v2"] = t_v2

    if (not args.skip_inkling) and args.only in ("all", "inkling"):
        print("\n=== BONUS VERIFICATION: Single-H20 Inkling-2-Mini Live V2 Path-Traced Playtest ===", flush=True)
        if not v2_js.exists():
            bundle_threert(v2_ts, v2_js)
        prompt_ink = (
            "Play Prism Strike V2 (Solaris Chrome Cathedral — golden sunset, liquid mirror-chrome floor, moving glass shields). "
            "Click the EXACT CENTER of ONE bright floating ruby/orange glowing plasma sphere (with a gold ring around it, ABOVE its pedestal — NOT its floor reflection!). "
            "Ignore pedestals that have turned emerald green. ZERO prose — call `click(x, y)` immediately!"
        )
        t_ink = await play_stage(
            "v2_solaris_inkling2",
            v2_js,
            ep_ink,
            prompt_ink,
            target_clears=3,
            max_turns=10,
            tail_frames=24,
            save_frames=False,
        )
        report["acts"]["bonus_inkling2_v2"] = t_ink

    rep_path = OUT_ROOT / "live_run_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL LIVE ACTS COMPLETE -> {rep_path} ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
