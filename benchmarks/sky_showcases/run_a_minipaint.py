#!/usr/bin/env python3
"""Showcase A: Live Creative Studio Co-Pilot in real miniPaint (open-source Photoshop).

DeepSeek-V4.1 (H20, /v1/realtime) operates the real miniPaint GUI purely from rendered pixels
(1260x714 = 30x17 exact 42px vision cells -> 1920x1080 viewport coordinates). Zero DOM selectors
are exposed to the model: every menu open, slider drag, color pick, text layer edit, and on-screen
annotation ring comes from the model's live pixel grounding.
"""
import argparse
import asyncio
import base64
import functools
import http.server
import io
import json
import os
import statistics
import threading
import time
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_MINIPAINT_DIR = Path(os.environ.get(
    "SHOWCASE_MINIPAINT_DIR",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/miniPaint",
))
DEFAULT_SOURCE_IMAGE = Path(os.environ.get(
    "SHOWCASE_A_IMAGE",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/showcase/oneshot_v2/ns06_cafe_oneshot/art-179.png",
))
DEFAULT_OUT = Path(os.environ.get(
    "SHOWCASE_A_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_a_minipaint",
))

VLM_W, VLM_H = 1260, 714  # 30x17 exact 42px cells (510 vision tokens), sharp menu/slider text
VIEW_W, VIEW_H = 1920, 1080

STAGES = [
    {
        "name": "color_grade",
        "user_bubble": "Turn this rainy cafe still into a vintage cinema poster — open Image > Color Corrections, lift contrast and warmth slightly, and click Ok.",
        "prompt": (
            "You are controlling miniPaint (a Photoshop-style image editor) live by looking at the 1920x1080 screen.\n"
            "Goal for Step 1: Turn this rainy cafe photo into a vintage cinema poster.\n"
            "1. Click `Image` in the top menu bar, then click `Color Corrections`.\n"
            "2. Drag the Contrast slider slightly right (around +15 to +25) and warm the Red channel slightly right (+10 to +20) — one clean drag per slider, don't obsess over exact numbers.\n"
            "3. Click `Ok` to apply and close the dialog, then emit `done(summary=\"Color grade applied\")`.\n"
            "Emit concise tool calls, no long prose."
        ),
        "max_turns": 22,
    },
    {
        "name": "vignette",
        "user_bubble": "Looks richer! Now open Effects > Common Filters > Vignette (or Effects > Vignette) to pull focus toward the warm doorway.",
        "prompt": (
            "Step 2 (user live instruction): Add a subtle cinematic vignette.\n"
            "1. Click `Effects` in the top menu bar and open `Vignette` (check inside `Common Filters` or `Effects` dropdown).\n"
            "2. Click `Ok` to apply the vignette (you can nudge the slider once if needed).\n"
            "3. Once applied and the dialog closes, emit `done(summary=\"Vignette applied\")`."
        ),
        "max_turns": 18,
    },
    {
        "name": "typography",
        "user_bubble": "Grab the Text tool, set the top-bar Fill color to warm cream/white, size 60, and type 'AFTER THE RAIN' in the upper-left.",
        "prompt": (
            "Step 3 (user live instruction): Add crisp poster title typography.\n"
            "1. Click the Text tool (`T`) on the left vertical toolbar (only once — if it's already highlighted green, do NOT click it again!).\n"
            "2. In the top submenu bar, change `Size` to `60` (double-click the size box, type `60`, press Enter) and click the `Fill` color swatch box in the top submenu bar to pick bright white/cream (`#faf3e6`) so the text is crisp light cream (not green!).\n"
            "3. Click inside the dark rainy sky in the upper-left of the photo (around x=380, y=280) and type `AFTER THE RAIN`.\n"
            "4. Press Escape or click the top Select arrow tool to commit the text cleanly, then emit `done(summary=\"Poster title added\")`."
        ),
        "max_turns": 24,
    },
    {
        "name": "revision_and_teach",
        "user_bubble": "Add 'PARIS 1998' underneath — then open File and circle 'Export' on screen so I know where it is (don't click Export!).",
        "prompt": (
            "Step 4 (user mid-session redirect + Teach Me annotation):\n"
            "1. Select the Text tool (`T`) on the left toolbar (once), set Size to `32`, click directly below `AFTER THE RAIN` on the upper-left of the photo (around x=380, y=360), and type `PARIS 1998`.\n"
            "2. Press Escape to finish typing.\n"
            "3. Click `File` in the top-left menu bar so the File dropdown opens.\n"
            "4. DO NOT click Export — instead emit `annotate(shape=\"circle\", x=..., y=..., radius=44, label=\"Export\")` centered directly on the `Export` item in the open File menu, then emit `done(summary=\"Subtitle added and Export highlighted\")`."
        ),
        "max_turns": 24,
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
  cursor.id = '__sky_cursor';
  cursor.innerHTML = `
    <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg"
         style="filter: drop-shadow(0 2px 4px rgba(0,0,0,0.55));">
      <path d="M3.5 2.5L23.5 12.2L14.2 14.8L10.8 24.0L3.5 2.5Z"
            fill="#FAF3E6" stroke="#1E1814" stroke-width="2" stroke-linejoin="round"/>
    </svg>`;
  cursor.style.cssText = 'position:fixed;left:960px;top:540px;transform:translate(-3px,-2px);transition:none;pointer-events:none;';
  root.appendChild(cursor);

  const annLayer = document.createElement('div');
  annLayer.id = '__sky_ann_layer';
  annLayer.style.cssText = 'position:fixed;inset:0;pointer-events:none;';
  root.appendChild(annLayer);

  window.__skyMoveCursor = (x, y) => {
    cursor.style.left = x + 'px';
    cursor.style.top = y + 'px';
  };

  window.__skyPulse = (x, y, color = '#E2B660') => {
    const r = document.createElement('div');
    r.style.cssText = `
      position:fixed;left:${x}px;top:${y}px;width:14px;height:14px;
      margin:-7px 0 0 -7px;border-radius:50%;
      border:3px solid ${color};background:rgba(226,182,96,0.22);
      transform:scale(0.5);opacity:1;transition:transform 0.38s ease-out, opacity 0.38s ease-out;
      pointer-events:none;
    `;
    root.appendChild(r);
    requestAnimationFrame(() => {
      r.style.transform = 'scale(3.0)';
      r.style.opacity = '0';
    });
    setTimeout(() => r.remove(), 420);
  };

  window.__skyAnnotate = (x, y, radius, label) => {
    annLayer.innerHTML = '';
    const rad = Math.max(26, Math.min(140, radius || 48));
    const ring = document.createElement('div');
    ring.style.cssText = `
      position:fixed;left:${x - rad}px;top:${y - rad}px;width:${rad * 2}px;height:${rad * 2}px;
      border-radius:50%;border:4px solid #E2B660;
      box-shadow:0 0 0 3px rgba(34,26,20,0.55), 0 0 28px rgba(226,182,96,0.65);
      background:rgba(226,182,96,0.12);pointer-events:none;
    `;
    annLayer.appendChild(ring);
    if (label) {
      const tag = document.createElement('div');
      tag.textContent = label;
      tag.style.cssText = `
        position:fixed;left:${x + rad + 12}px;top:${y - 18}px;
        padding:6px 14px;border-radius:16px;
        background:rgba(34,26,20,0.88);color:#FAF3E6;
        border:1.5px solid #E2B660;font:600 18px "Avenir Next", -apple-system, sans-serif;
        box-shadow:0 4px 16px rgba(0,0,0,0.35);pointer-events:none;white-space:nowrap;
      `;
      annLayer.appendChild(tag);
    }
  };
})();
"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(root: Path):
    handler = functools.partial(QuietHandler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def prepare_canvas_photo(src: Path, dst: Path):
    """Crop 16:9 (1280x720) to match miniPaint's default canvas 1:1 with zero overhang."""
    im = Image.open(src).convert("RGB")
    w, h = im.size
    target_h = int(w * 9 / 16)
    y0 = max(0, int((h - target_h) * 0.25))  # keep awning + doorway + subject cleanly framed
    crop = im.crop((0, y0, w, min(h, y0 + target_h))).resize((1280, 720), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, format="PNG")
    return crop.size


def compute_pixel_mad(prev_png: bytes, cur_png: bytes) -> float:
    import numpy as np
    a = np.asarray(Image.open(io.BytesIO(prev_png)).convert("RGB").resize((320, 180)), dtype=np.float32)
    b = np.asarray(Image.open(io.BytesIO(cur_png)).convert("RGB").resize((320, 180)), dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def encode_jpeg_url(png_bytes: bytes, w: int = VLM_W, h: int = VLM_H, quality: int = 80) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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
                "max_steps": 160,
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
    k = (k or "").strip()
    low = k.lower()
    table = {
        "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape",
        "tab": "Tab", "backspace": "Backspace", "delete": "Delete", "space": "Space",
        "left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown",
        "arrowleft": "ArrowLeft", "arrowright": "ArrowRight", "arrowup": "ArrowUp", "arrowdown": "ArrowDown",
    }
    return table.get(low, k)


class MouseState:
    x: float = 960.0
    y: float = 540.0


async def smooth_move(page, ms: MouseState, tx: float, ty: float, steps: int = 10):
    tx = max(1.0, min(VIEW_W - 2.0, float(tx)))
    ty = max(1.0, min(VIEW_H - 2.0, float(ty)))
    sx, sy = ms.x, ms.y
    for i in range(1, steps + 1):
        u = i / steps
        # smoothstep easing
        e = u * u * (3 - 2 * u)
        cx, cy = sx + (tx - sx) * e, sy + (ty - sy) * e
        await page.mouse.move(cx, cy)
        await page.evaluate("([x, y]) => window.__skyMoveCursor && window.__skyMoveCursor(x, y)", [cx, cy])
        await page.wait_for_timeout(12)
    ms.x, ms.y = tx, ty


async def exec_commands(page, ms: MouseState, commands: list):
    outcomes = []
    has_done = False
    done_summary = ""
    labels = []

    for idx, c in enumerate(commands):
        kind = str(c.get("kind", "")).lower()
        ok = True
        out = ""
        try:
            if kind in ("move",):
                x, y = float(c["x"]), float(c["y"])
                await smooth_move(page, ms, x, y, steps=8)
                out = f"moved ({int(x)},{int(y)})"
                labels.append(f"move ({int(x)},{int(y)})")
            elif kind in ("click", "double_click", "right_click"):
                x = float(c.get("x", ms.x))
                y = float(c.get("y", ms.y))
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
                await page.wait_for_timeout(160)
                out = f"{kind} ({int(x)},{int(y)})"
            elif kind == "drag":
                x1, y1 = float(c["x"]), float(c["y"])
                x2, y2 = float(c["x2"]), float(c["y2"])
                await smooth_move(page, ms, x1, y1, steps=8)
                await page.evaluate("([x, y]) => window.__skyPulse && window.__skyPulse(x, y, '#CE5C38')", [x1, y1])
                await page.mouse.down()
                await page.wait_for_timeout(40)
                await smooth_move(page, ms, x2, y2, steps=14)
                await page.mouse.up()
                await page.wait_for_timeout(150)
                out = f"drag ({int(x1)},{int(y1)})->({int(x2)},{int(y2)})"
                labels.append(f"drag ({int(x1)},{int(y1)})->({int(x2)},{int(y2)})")
            elif kind == "type":
                txt = str(c.get("text", ""))
                await page.keyboard.type(txt, delay=32)
                await page.wait_for_timeout(120)
                out = f"typed {txt!r}"
                labels.append(f"type '{txt[:24]}'")
            elif kind in ("press", "key"):
                k = map_key(str(c.get("key", "")))
                if k:
                    await page.keyboard.press(k)
                    await page.wait_for_timeout(120)
                    out = f"pressed {k}"
                    labels.append(f"press {k}")
            elif kind == "hotkey":
                keys = str(c.get("keys", "")).replace("cmd", "Meta").replace("ctrl", "Control").replace("alt", "Alt").replace("shift", "Shift")
                parts = [map_key(p) for p in keys.split("+") if p.strip()]
                if parts:
                    combo = "+".join(parts)
                    await page.keyboard.press(combo)
                    await page.wait_for_timeout(120)
                    out = f"hotkey {combo}"
                    labels.append(f"hotkey {combo}")
            elif kind == "scroll":
                dx = float(c.get("dx", 0))
                dy = float(c.get("dy", 0))
                if "x" in c and "y" in c:
                    await smooth_move(page, ms, float(c["x"]), float(c["y"]), steps=6)
                await page.mouse.wheel(dx, dy)
                await page.wait_for_timeout(120)
                out = f"scroll ({dx},{dy})"
            elif kind == "annotate":
                x = float(c.get("x", ms.x))
                y = float(c.get("y", ms.y))
                rad = float(c.get("radius", 48))
                lbl = str(c.get("label", "") or "Here")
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
            ok = False
            out = f"error: {e}"
        outcomes.append({"index": idx, "kind": kind, "ok": ok, "output": out})

    return outcomes, has_done, done_summary, labels


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp_dir = Path(args.minipaint_dir)
    photo_dst = mp_dir / "images" / "cafe_poster_src.png"
    photo_size = prepare_canvas_photo(Path(args.source_image), photo_dst)
    print(f"[miniPaint] prepared canvas photo {photo_size} -> {photo_dst}", flush=True)

    srv, port = start_static_server(mp_dir)
    url = f"http://127.0.0.1:{port}/index.html?image=http://127.0.0.1:{port}/images/cafe_poster_src.png"
    print(f"[miniPaint] serving at {url}", flush=True)

    turns = []
    dialogue = []
    stage_results = []
    cdp_meta_path = None
    ms = MouseState()

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=CHROME_PATH,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
        )
        context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = await context.new_page()
        await page.goto(url, wait_until="networkidle")
        await page.wait_for_timeout(1200)
        # Click "Fit" in Preview panel once so the entire 1280x864 photo is centered cleanly on open
        await page.evaluate(CURSOR_OVERLAY_JS)
        await page.wait_for_timeout(200)

        rec_cdp = CdpRecorder(out_dir, quality=92)
        await rec_cdp.start(page)
        await rec_cdp.snapshot(page)
        t_session_start = time.monotonic()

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
            "window_title": "miniPaint - cafe_poster_src.png",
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
                stage_done = False
                stage_turns = 0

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
                        f"  [turn {global_turn:2d} | {st['name']:18s}] {lat_ms:5.0f}ms "
                        f"{' ; '.join(labels) or text[:60]}",
                        flush=True,
                    )

                    png = await page.screenshot(type="png")
                    mad = compute_pixel_mad(prev_png, png)
                    changed = (mad >= 0.35) or any(c.get("kind") in ("annotate", "done") for c in cmds)
                    prev_png = png
                    seq += 1
                    await ws.send(json.dumps({
                        "type": "computer.command.results",
                        "batch_id": (cmd_ev or {}).get("batch_id", f"mp-{global_turn}"),
                        "aborted": False,
                        "has_done": has_done,
                        "screen_changed": changed,
                        "changed_cells": 90 if changed else 0,
                        "pixel_diff_mad": round(mad, 2),
                        "image": encode_jpeg_url(png),
                        "width": VLM_W,
                        "height": VLM_H,
                        "front_app": "Chrome",
                        "window_title": "miniPaint - cafe_poster_src.png" if changed else "miniPaint (no pixel change — try a different target)",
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
                stage_results.append({
                    "stage": st["name"],
                    "turns": stage_turns,
                    "completed": stage_done,
                })
                await page.wait_for_timeout(700)

            await page.wait_for_timeout(1600)
            await rec_cdp.snapshot(page)
        finally:
            await ws.close()
            total_wall_s = time.monotonic() - t_session_start
            await page.screenshot(path=str(out_dir / "final_frame.png"), type="png")
            cdp_meta_path = await rec_cdp.stop()
            await context.close()
            await browser.close()
            srv.shutdown()

    lats = [t["latency_ms"] for t in turns]
    total_actions = sum(len(t["commands"]) for t in turns)
    report = {
        "showcase": "A_miniPaint",
        "model": args.model,
        "ws_url": args.ws_url,
        "vlm_size": [VLM_W, VLM_H],
        "viewport": [VIEW_W, VIEW_H],
        "turns": len(turns),
        "total_gui_actions": total_actions,
        "wall_seconds": round(total_wall_s, 2),
        "latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "latency_ms_p90": round(sorted(lats)[int(0.9 * len(lats))], 1) if lats else 0.0,
        "stages": stage_results,
        "cdp_frames_meta": str(cdp_meta_path) if cdp_meta_path else "",
        "dialogue": dialogue,
        "turn_log": turns,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"\n[DONE Showcase A] turns={report['turns']} actions={total_actions} "
        f"p50={report['latency_ms_p50']}ms wall={report['wall_seconds']}s\n"
        f"stages={stage_results}\nreport -> {rep_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--minipaint-dir", default=str(DEFAULT_MINIPAINT_DIR))
    ap.add_argument("--source-image", default=str(DEFAULT_SOURCE_IMAGE))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
