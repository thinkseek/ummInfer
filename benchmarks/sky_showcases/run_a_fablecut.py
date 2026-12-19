#!/usr/bin/env python3
"""Showcase A2: Live Video Editor Co-Pilot in real FableCut (open-source Premiere-style NLE).

DeepSeek-V4.1 (H20, /v1/realtime) operates the real FableCut multi-track video timeline purely from
rendered pixels (1260x672 = 30x16 exact 42px vision cells -> 1920x993 zero-jitter native viewport).
Zero DOM selectors are exposed to the model: every playhead scrub, clip split, title creation,
inspector edit, color grading adjustment, playback start, and on-screen Export annotation comes
from live pixel grounding.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_FABLECUT_DIR = Path(os.environ.get(
    "SHOWCASE_FABLECUT_DIR",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/editors/FableCut",
))
DEFAULT_DATA_DIR = Path(os.environ.get(
    "SHOWCASE_FABLECUT_DATA",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/fablecut_data",
))
DEFAULT_OUT = Path(os.environ.get(
    "SHOWCASE_FABLECUT_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_a_fablecut",
))

VIEW_W, VIEW_H = 1920, 993  # Exact 1:1 match with macOS Chrome Page.startScreencast (0.00 px jitter)
VLM_W, VLM_H = 1260, 672    # 30x16 exact 42px vision cells (480 vision tokens)

STAGES = [
    {
        "name": "scrub_and_split",
        "user_bubble": "Let's cut a tight highlight reel — scrub the playhead to 00:02 on the first clip and hit Split.",
        "prompt": (
            "You are controlling FableCut (a Premiere-style multi-track video editor) live purely by looking at the 1920x993 screen.\n"
            "Goal for Step 1:\n"
            "1. Click once on the timeline time ruler at `00:02` (the horizontal timestamp ruler just above track V1) so the red playhead moves to ~00:02.\n"
            "2. Click once on the `opening_causeway` clip on V1 so it highlights with a white border, then IMMEDIATELY click the `Split` button in the timeline toolbar (the scissors button labeled `Split` on the left of the toolbar above the ruler — do NOT keep clicking the clip!).\n"
            "3. Once you see the clip split into two segments on V1, emit `done(summary=\"Split opening clip at 00:02\")`.\n"
            "Emit concise click/drag/type tool calls, no long prose."
        ),
        "max_turns": 12,
    },
    {
        "name": "add_title",
        "user_bubble": "Clean cut! Now click '+ Title' at the top-left to add a title track, and edit its text to 'SOLARIS RUN' in the Inspector.",
        "prompt": (
            "Step 2 (user live instruction): Add a title overlay to the video.\n"
            "1. Click the `+ Title` button in the top-left toolbar (above the Project media bin).\n"
            "2. In the right-hand Inspector panel, locate the title text box, select all (`hotkey(cmd+a)` or triple-click), type `SOLARIS RUN`, and press Enter.\n"
            "3. Once `SOLARIS RUN` is visible on the Program Monitor, emit `done(summary=\"Added SOLARIS RUN title overlay\")`."
        ),
        "max_turns": 14,
    },
    {
        "name": "color_grade_clip",
        "user_bubble": "Now select the golden_hour clip on the right of the timeline, open the Color tab, and warm up its look.",
        "prompt": (
            "Step 3 (user live instruction): Color-grade the closing clip.\n"
            "1. Click the `golden_hour` clip on track V1 (right third of the timeline) and click the ruler above it so the Program Monitor shows `golden_hour`.\n"
            "2. Click the `Color` tab in the right-hand Inspector header.\n"
            "3. Apply a warm look (e.g. pick a warm preset or drag the Lift/Gamma/Gain color wheel slightly warm).\n"
            "4. Once applied, emit `done(summary=\"Graded golden_hour clip\")`."
        ),
        "max_turns": 14,
    },
    {
        "name": "preview_and_annotate_export",
        "user_bubble": "Awesome — scrub back to 00:01, hit Play to preview our edit, and circle the Export button on screen (don't click Export!).",
        "prompt": (
            "Step 4 (user live instruction + Teach Me annotation):\n"
            "1. Click the timeline ruler near `00:01` so playback starts from the beginning, then click the Play button (`▶` under the Program Monitor).\n"
            "2. DO NOT click Export — instead emit `annotate(shape=\"circle\", x=..., y=..., radius=46, label=\"Export MP4\")` centered directly on the blue `Export` button in the top-right corner, followed by `done(summary=\"Playing preview & Export highlighted\")`."
        ),
        "max_turns": 10,
    },
]

CURSOR_OVERLAY_JS = """
(() => {
  if (window.__skyOverlayInstalled) return;
  window.__skyOverlayInstalled = true;
  const root = document.createElement('div');
  root.id = '__sky_overlay_root';
  root.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;overflow:hidden;';
  document.documentElement.appendChild(root);

  const cursor = document.createElement('div');
  cursor.innerHTML = `
    <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg"
         style="filter: drop-shadow(0 2px 4px rgba(0,0,0,0.65));">
      <path d="M3.5 2.5L23.5 12.2L14.2 14.8L10.8 24.0L3.5 2.5Z"
            fill="#FAF3E6" stroke="#1E1814" stroke-width="2" stroke-linejoin="round"/>
    </svg>`;
  cursor.style.cssText = 'position:fixed;left:960px;top:496px;transform:translate(-3px,-2px);pointer-events:none;';
  root.appendChild(cursor);

  const annLayer = document.createElement('div');
  annLayer.style.cssText = 'position:fixed;inset:0;pointer-events:none;';
  root.appendChild(annLayer);

  window.__skyMoveCursor = (x, y) => { cursor.style.left = x + 'px'; cursor.style.top = y + 'px'; };
  window.__skyPulse = (x, y, color = '#E2B660') => {
    const r = document.createElement('div');
    r.style.cssText = `
      position:fixed;left:${x}px;top:${y}px;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;
      border:3px solid ${color};background:rgba(226,182,96,0.22);
      transform:scale(0.5);opacity:1;transition:transform 0.36s ease-out, opacity 0.36s ease-out;pointer-events:none;
    `;
    root.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'scale(3.0)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 400);
  };
  window.__skyAnnotate = (x, y, radius, label) => {
    annLayer.innerHTML = '';
    const rad = Math.max(28, Math.min(120, radius || 46));
    const ring = document.createElement('div');
    ring.style.cssText = `
      position:fixed;left:${x - rad}px;top:${y - rad}px;width:${rad * 2}px;height:${rad * 2}px;
      border-radius:50%;border:4px solid #E2B660;
      box-shadow:0 0 0 3px rgba(24,20,16,0.65), 0 0 28px rgba(226,182,96,0.75);
      background:rgba(226,182,96,0.14);pointer-events:none;
    `;
    annLayer.appendChild(ring);
    if (label) {
      const lx = x > 1650 ? x - rad - 165 : x + rad + 12;
      const tag = document.createElement('div');
      tag.textContent = label;
      tag.style.cssText = `
        position:fixed;left:${lx}px;top:${y - 16}px;padding:6px 14px;border-radius:16px;
        background:rgba(34,26,20,0.92);color:#FAF3E6;border:1.5px solid #E2B660;
        font:600 18px "Avenir Next", -apple-system, sans-serif;box-shadow:0 4px 16px rgba(0,0,0,0.45);
        pointer-events:none;white-space:nowrap;
      `;
      annLayer.appendChild(tag);
    }
  };
})();
"""


def reset_project_json(data_dir: Path):
    proj = {
        "name": "Solaris Reel Cut",
        "width": 1920, "height": 1080, "fps": 30,
        "tracks": [
            {"id": "V2", "type": "video", "name": "V2"},
            {"id": "V1", "type": "video", "name": "V1"},
            {"id": "A1", "type": "audio", "name": "A1"},
        ],
        "media": [
            {"id": "m1", "name": "opening_causeway.mp4", "kind": "video", "src": "/media/opening_causeway.mp4", "duration": 5.0, "width": 1920, "height": 1080},
            {"id": "m2", "name": "mid_sprint.mp4", "kind": "video", "src": "/media/mid_sprint.mp4", "duration": 5.0, "width": 1920, "height": 1080},
            {"id": "m3", "name": "golden_hour.mp4", "kind": "video", "src": "/media/golden_hour.mp4", "duration": 5.0, "width": 1920, "height": 1080},
        ],
        "clips": [
            {"id": "c1", "mediaId": "m1", "name": "opening_causeway", "track": "V1", "kind": "video", "start": 0.0, "duration": 5.0, "in": 0.0},
            {"id": "c2", "mediaId": "m2", "name": "mid_sprint", "track": "V1", "kind": "video", "start": 5.0, "duration": 5.0, "in": 0.0},
            {"id": "c3", "mediaId": "m3", "name": "golden_hour", "track": "V1", "kind": "video", "start": 10.0, "duration": 5.0, "in": 0.0},
        ],
    }
    (data_dir / "project.json").write_text(json.dumps(proj, indent=2), encoding="utf-8")


def encode_jpeg_url(png_bytes: bytes, w: int = VLM_W, h: int = VLM_H, quality: int = 80) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_pixel_mad(prev_png: bytes, cur_png: bytes) -> float:
    a = np.asarray(Image.open(io.BytesIO(prev_png)).convert("RGB").resize((320, 180)), dtype=np.float32)
    b = np.asarray(Image.open(io.BytesIO(cur_png)).convert("RGB").resize((320, 180)), dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


async def open_realtime(ws_url: str):
    ws = await websockets.connect(ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None)
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": 256,
            "computer_use": {
                "enabled": True,
                "screen_width": VIEW_W,
                "screen_height": VIEW_H,
                "budget_tokens": 16384,
                "max_steps": 120,
            },
        },
    }))
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(ev)


async def next_commands(ws, timeout: float = 45.0):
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


def map_key(k: str) -> str:
    low = (k or "").strip().lower()
    table = {
        "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape",
        "tab": "Tab", "backspace": "Backspace", "delete": "Delete", "space": "Space",
        "left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown",
    }
    return table.get(low, (k or "").strip())


class MouseState:
    x: float = 960.0
    y: float = 496.0


async def smooth_move(page, ms: MouseState, tx: float, ty: float, steps: int = 10):
    tx = max(1.0, min(VIEW_W - 2.0, float(tx)))
    ty = max(1.0, min(VIEW_H - 2.0, float(ty)))
    sx, sy = ms.x, ms.y
    for i in range(1, steps + 1):
        u = i / steps
        e = u * u * (3 - 2 * u)
        cx, cy = sx + (tx - sx) * e, sy + (ty - sy) * e
        await page.mouse.move(cx, cy)
        await page.evaluate("([x, y]) => window.__skyMoveCursor && window.__skyMoveCursor(x, y)", [cx, cy])
        await page.wait_for_timeout(12)
    ms.x, ms.y = tx, ty


async def exec_commands(page, ms: MouseState, commands: list):
    outcomes, labels = [], []
    has_done, done_summary = False, ""
    for idx, c in enumerate(commands):
        kind = str(c.get("kind", "")).lower()
        ok, out = True, ""
        try:
            if kind == "move":
                x, y = float(c["x"]), float(c["y"])
                await smooth_move(page, ms, x, y, steps=8)
                out = f"moved ({int(x)},{int(y)})"
                labels.append(f"move ({int(x)},{int(y)})")
            elif kind in ("click", "double_click", "right_click"):
                x, y = float(c.get("x", ms.x)), float(c.get("y", ms.y))
                await smooth_move(page, ms, x, y, steps=10)
                await page.evaluate("([x, y]) => window.__skyPulse && window.__skyPulse(x, y)", [x, y])
                if kind == "double_click":
                    await page.mouse.dblclick(x, y)
                    labels.append(f"dblclick ({int(x)},{int(y)})")
                elif kind == "right_click":
                    await page.mouse.click(x, y, button="right")
                    labels.append(f"right-click ({int(x)},{int(y)})")
                else:
                    await page.mouse.click(x, y)
                    labels.append(f"click ({int(x)},{int(y)})")
                await page.wait_for_timeout(180)
                out = f"{kind} ({int(x)},{int(y)})"
            elif kind == "drag":
                x1, y1, x2, y2 = float(c["x"]), float(c["y"]), float(c["x2"]), float(c["y2"])
                await smooth_move(page, ms, x1, y1, steps=8)
                await page.evaluate("([x, y]) => window.__skyPulse && window.__skyPulse(x, y, '#CE5C38')", [x1, y1])
                await page.mouse.down()
                await page.wait_for_timeout(40)
                await smooth_move(page, ms, x2, y2, steps=14)
                await page.mouse.up()
                await page.wait_for_timeout(160)
                out = f"drag ({int(x1)},{int(y1)})->({int(x2)},{int(y2)})"
                labels.append(f"drag ({int(x1)},{int(y1)})->({int(x2)},{int(y2)})")
            elif kind == "type":
                txt = str(c.get("text", ""))
                await page.keyboard.type(txt, delay=30)
                await page.wait_for_timeout(140)
                out = f"typed {txt!r}"
                labels.append(f"type '{txt[:22]}'")
            elif kind in ("press", "key"):
                k = map_key(str(c.get("key", "")))
                if k:
                    await page.keyboard.press(k)
                    await page.wait_for_timeout(140)
                    out = f"pressed {k}"
                    labels.append(f"press {k}")
            elif kind == "hotkey":
                keys = str(c.get("keys", "")).replace("cmd", "Meta").replace("ctrl", "Control").replace("alt", "Alt").replace("shift", "Shift")
                parts = [map_key(p) for p in keys.split("+") if p.strip()]
                if parts:
                    combo = "+".join(parts)
                    await page.keyboard.press(combo)
                    await page.wait_for_timeout(140)
                    out = f"hotkey {combo}"
                    labels.append(f"hotkey {combo}")
            elif kind == "annotate":
                x, y = float(c.get("x", ms.x)), float(c.get("y", ms.y))
                rad = float(c.get("radius", 46))
                lbl = str(c.get("label", "") or "Export")
                await page.evaluate("([x, y, r, l]) => window.__skyAnnotate && window.__skyAnnotate(x, y, r, l)", [x, y, rad, lbl])
                await page.wait_for_timeout(450)
                out = f"annotated '{lbl}' at ({int(x)},{int(y)})"
                labels.append(f"annotate '{lbl}'")
            elif kind == "wait":
                ms_wait = min(1500, max(100, int(c.get("ms", 300))))
                await page.wait_for_timeout(ms_wait)
                out = f"wait {ms_wait}ms"
            elif kind == "done":
                has_done = True
                done_summary = str(c.get("summary", "") or "Done")
                out = done_summary
                labels.append(f"done: {done_summary[:32]}")
            else:
                out = f"ignored {kind}"
        except Exception as e:
            ok, out = False, f"error: {e}"
        outcomes.append({"index": idx, "kind": kind, "ok": ok, "output": out})
    return outcomes, has_done, done_summary, labels


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    reset_project_json(data_dir)

    env = dict(os.environ)
    env["PATH"] = "/Users/bytedance/.local/share/fnm/aliases/default/bin:/opt/homebrew/bin:/usr/bin:/bin"
    env["PORT"] = str(args.port)
    env["FABLECUT_DATA_DIR"] = str(data_dir)
    proc = subprocess.Popen(
        ["node", str(Path(args.fablecut_dir) / "server.js")],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.8)

    turns, dialogue, stage_results = [], [], []
    cdp_meta_path = None
    ms = MouseState()
    t_start = time.monotonic()

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                executable_path=CHROME_PATH,
                args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
            )
            context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
            page = await context.new_page()
            await page.goto(f"http://127.0.0.1:{args.port}/", wait_until="domcontentloaded")
            await page.wait_for_timeout(1600)
            # Fit timeline to view & seek slightly into clip 1 so Program Monitor shows live frame immediately
            await page.mouse.click(1880, 594)
            await page.wait_for_timeout(250)
            await page.mouse.click(180, 628)
            await page.wait_for_timeout(700)
            await page.evaluate(CURSOR_OVERLAY_JS)
            await page.wait_for_timeout(200)

            rec_cdp = CdpRecorder(out_dir, quality=92)
            await rec_cdp.start(page)
            await rec_cdp.snapshot(page)
            t_start = time.monotonic()

            ws = await open_realtime(args.ws_url)
            png0 = await page.screenshot(type="png")
            await page.screenshot(path=str(out_dir / "stage_0_initial.png"), type="png")
            seq = 1
            await ws.send(json.dumps({
                "type": "input_screen_frame",
                "image": encode_jpeg_url(png0),
                "width": VLM_W,
                "height": VLM_H,
                "front_app": "Chrome",
                "window_title": "FableCut - Solaris Reel Cut",
                "ax_elements": "",
                "frame_seq": seq,
                "passive": True,
            }))

            prev_png = png0
            global_turn = 0
            try:
                for s_idx, st in enumerate(STAGES, 1):
                    print(f"\n=== Stage {s_idx}: {st['name']} ===", flush=True)
                    dialogue.append({"t": round(rec_cdp.now(), 3), "who": "you", "text": st["user_bubble"]})
                    await ws.send(json.dumps({"type": "input_text", "text": st["prompt"]}))
                    stage_done, stage_turns = False, 0

                    for _ in range(st["max_turns"]):
                        global_turn += 1
                        stage_turns += 1
                        cmd_ev, text, lat_ms = await next_commands(ws)
                        cmds = (cmd_ev or {}).get("commands", [])
                        t_act = rec_cdp.now()
                        outcomes, has_done, done_summary, labels = await exec_commands(page, ms, cmds)
                        await rec_cdp.snapshot(page)

                        turns.append({
                            "turn": global_turn,
                            "stage": st["name"],
                            "t_video": round(t_act, 3),
                            "latency_ms": round(lat_ms, 1),
                            "commands": cmds,
                            "labels": labels,
                            "has_done": has_done,
                            "text": text[:160],
                        })
                        print(
                            f"  [turn {global_turn:2d} | {st['name']:26s}] {lat_ms:5.0f}ms "
                            f"{' ; '.join(labels) or text[:60]}",
                            flush=True,
                        )

                        png = await page.screenshot(type="png")
                        mad = compute_pixel_mad(prev_png, png)
                        changed = (mad >= 0.30) or any(c.get("kind") in ("annotate", "done") for c in cmds)
                        prev_png = png
                        seq += 1
                        await ws.send(json.dumps({
                            "type": "computer.command.results",
                            "batch_id": (cmd_ev or {}).get("batch_id", f"fc-{global_turn}"),
                            "aborted": False,
                            "has_done": has_done,
                            "screen_changed": changed,
                            "changed_cells": 90 if changed else 0,
                            "pixel_diff_mad": round(mad, 2),
                            "image": encode_jpeg_url(png),
                            "width": VLM_W,
                            "height": VLM_H,
                            "front_app": "Chrome",
                            "window_title": "FableCut - Solaris Reel Cut" if changed else "FableCut (no pixel change — try different target)",
                            "ax_elements": "",
                            "frame_seq": seq,
                            "results": outcomes or [{"index": 0, "kind": "wait", "ok": True}],
                        }))

                        if has_done or not cmds:
                            stage_done = True
                            if done_summary:
                                dialogue.append({"t": round(rec_cdp.now(), 3), "who": "model", "text": done_summary})
                            break

                    await page.screenshot(path=str(out_dir / f"stage_{s_idx}_{st['name']}.png"), type="png")
                    stage_results.append({"stage": st["name"], "turns": stage_turns, "completed": stage_done})
                    await page.wait_for_timeout(600)

                # Let live edited playback run cleanly for ~3.5s at the end!
                await page.wait_for_timeout(3500)
                await rec_cdp.snapshot(page)
            finally:
                await ws.close()
                total_wall_s = time.monotonic() - t_start
                await page.screenshot(path=str(out_dir / "final_frame.png"), type="png")
                cdp_meta_path = await rec_cdp.stop()
                await context.close()
                await browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    final_proj = json.loads((data_dir / "project.json").read_text())
    lats = [t["latency_ms"] for t in turns]
    total_actions = sum(len(t["commands"]) for t in turns)
    report = {
        "showcase": "A2_FableCut",
        "model": args.model,
        "ws_url": args.ws_url,
        "vlm_size": [VLM_W, VLM_H],
        "viewport": [VIEW_W, VIEW_H],
        "turns": len(turns),
        "total_gui_actions": total_actions,
        "wall_seconds": round(total_wall_s, 2),
        "latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "latency_ms_p90": round(sorted(lats)[int(0.9 * len(lats))], 1) if lats else 0.0,
        "final_clips_count": len(final_proj.get("clips", [])),
        "final_clips": [{"id": c.get("id"), "name": c.get("name"), "track": c.get("track"), "kind": c.get("kind"), "start": c.get("start"), "duration": c.get("duration")} for c in final_proj.get("clips", [])],
        "stages": stage_results,
        "cdp_frames_meta": str(cdp_meta_path) if cdp_meta_path else "",
        "dialogue": dialogue,
        "turn_log": turns,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"\n[DONE Showcase A2 FableCut] turns={report['turns']} actions={total_actions} "
        f"clips={report['final_clips_count']} p50={report['latency_ms_p50']}ms wall={report['wall_seconds']}s\n"
        f"stages={stage_results}\nreport -> {rep_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--fablecut-dir", default=str(DEFAULT_FABLECUT_DIR))
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--port", type=int, default=7790)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
