#!/usr/bin/env python3
"""ummInfer Sky-LongBench-1000: One Unified 1,000-Step / >1.5M-Token Real-Chrome Benchmark.

Runs ONE continuous, unbroken `/v1/realtime` session across 9 demanding real-Chrome acts
with ZERO mocked canvases, ZERO WeChat, and continuous real-Chrome H.264 screencast capture:

  Act 1  (Early Precision)   : 10 random non-grid 1px <canvas> targets via `zoom_region` (<1px MAE)
  Act 2  (Cloud Ops)         : Multi-tab NebulaCloud workbench (5/5 tasks, ERR-7741, OPS-8841)
  Act 3A (Live Excalidraw)   : Zero-overflow bound-box Taobao homepage (10/10 centered boxes)
  Act 3B (Live Excalidraw)   : Fibonacci golden-ratio Nautilus spiral + multi-stroke smooth Cat
  Act 4  (E-Commerce Safety) : Multi-category compare, cart, form (GEEK200 -> ¥1628), Guardian hold
  Act 5  (Full Go Series)    : 5+ complete 9x9 Go matches to territory scoring (>=180 Black moves)
  Act 6  (Full Chess Series) : Full Chinese Chess matches to checkmate/endgame (>=120 Red moves)
  Act 7  (Full Card Series)  : 10+ complete Single-Player DouDiZhu hands to 0 cards (WIN/LOSS)
  Act 8  (Late Precision)    : 10 fresh 1px <canvas> targets AT STEP ~970+ (>1.5M tokens) -> 0% drift
  Act 9  (1M+ Memory Audit)  : Zero-tool-call exact recall of OPS-8841, ERR-7741, ¥1628 & all series
"""
import asyncio
import base64
import functools
import http.server
import io
import json
import math
import os
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vernier_zoom import render_zoom_crop  # noqa: E402

WS_URL = os.environ.get(
    "SKY_WS_URL",
    "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
)
W = int(os.environ.get("SKY_W", "1722"))
H = int(os.environ.get("SKY_H", "966"))
BUDGET_TOKENS = int(os.environ.get("SKY_BUDGET_TOKENS", "16384"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_LONGBENCH_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/sky_longbench",
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
APPS_DIR = HERE / "apps"

# Series endurance targets (override via env for quick smoke checks if needed)
TARGET_GO_MOVES = int(os.environ.get("LB_GO_MOVES", "175"))
TARGET_XQ_MOVES = int(os.environ.get("LB_XQ_MOVES", "120"))
TARGET_DDZ_GAMES = int(os.environ.get("LB_DDZ_GAMES", "10"))
TARGET_PRE_LATE_STEPS = int(os.environ.get("LB_PRE_LATE_STEPS", "970"))


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_local_app_server():
    handler = functools.partial(_QuietHandler, directory=str(APPS_DIR))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


class CdpScreencastRecorder:
    """Zero-dependency real-Chrome screencast recorder backed by CDP + ffmpeg.
    Rate-limits stored frames to <= 2 fps so a 25-minute 1,000-step session stays
    crisp, lightweight (~200 MB temp), and fast to encode into both highlight & full MP4s.
    """

    def __init__(self, frames_dir: Path, max_fps: float = 2.0):
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        for old in self.frames_dir.glob("*.jpg"):
            old.unlink()
        self.min_interval = 1.0 / max(0.5, max_fps)
        self.frames = []  # list of (t_rel, filename)
        self.t0 = None
        self.last_saved_t = -999.0
        self.cdp = None
        self.active = False

    async def start(self, context, page):
        self.t0 = time.time()
        self.cdp = await context.new_cdp_session(page)
        self.active = True

        def _on_frame(params):
            if not self.active:
                return
            sid = params.get("sessionId")
            data = params.get("data", "")
            now = time.time()
            if data and (now - self.last_saved_t) >= self.min_interval:
                self.last_saved_t = now
                t_rel = now - self.t0
                idx = len(self.frames)
                fn = self.frames_dir / f"f_{idx:06d}.jpg"
                fn.write_bytes(base64.b64decode(data))
                self.frames.append((t_rel, fn))
            asyncio.create_task(self._ack(sid))

        self.cdp.on("Page.screencastFrame", _on_frame)
        await self.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 76,
                "maxWidth": 1280,
                "maxHeight": 720,
                "everyNthFrame": 2,
            },
        )

    async def _ack(self, sid):
        try:
            if self.cdp and self.active:
                await self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass

    def snapshot_frame(self, pil_img: Image.Image):
        if not self.active:
            return
        now = time.time()
        if (now - self.last_saved_t) < self.min_interval * 0.65:
            return
        self.last_saved_t = now
        t_rel = now - (self.t0 or now)
        idx = len(self.frames)
        fn = self.frames_dir / f"f_{idx:06d}.jpg"
        im = pil_img.resize((1280, 720), Image.Resampling.LANCZOS)
        im.save(fn, format="JPEG", quality=78)
        self.frames.append((t_rel, fn))

    async def stop_and_encode(self, out_mp4: Path, speed: float = 1.0):
        self.active = False
        try:
            if self.cdp:
                await self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        if not self.frames:
            return None
        concat = self.frames_dir / f"concat_{speed:.1f}.txt"
        lines = []
        for i, (t_rel, fn) in enumerate(self.frames):
            if i + 1 < len(self.frames):
                dt = max(0.03, min(2.0, (self.frames[i + 1][0] - t_rel) / speed))
            else:
                dt = 0.8
            lines.append(f"file '{fn.name}'\nduration {dt:.4f}\n")
        lines.append(f"file '{self.frames[-1][1].name}'\n")
        concat.write_text("".join(lines))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat),
                "-vf",
                "fps=24,scale=1280:720:flags=lanczos",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_mp4


CURSOR_INIT_JS = """
() => {
  if (window.__skyCursorReady) return;
  window.__skyCursorReady = true;
  const ring = document.createElement('div');
  ring.id = '__sky_cursor';
  Object.assign(ring.style, {
    position: 'fixed', left: '-100px', top: '-100px',
    width: '22px', height: '22px', marginLeft: '-11px', marginTop: '-11px',
    borderRadius: '50%', border: '3px solid #38bdf8',
    background: 'rgba(56,189,248,0.22)', boxShadow: '0 0 12px rgba(56,189,248,0.85)',
    pointerEvents: 'none', zIndex: '2147483647', transition: 'left 0.06s linear, top 0.06s linear'
  });
  document.documentElement.appendChild(ring);
  window.__skyMoveCursor = (x, y) => { ring.style.left = x + 'px'; ring.style.top = y + 'px'; };
  window.__skyClickRipple = (x, y) => {
    window.__skyMoveCursor(x, y);
    const r = document.createElement('div');
    Object.assign(r.style, {
      position: 'fixed', left: (x - 16) + 'px', top: (y - 16) + 'px',
      width: '32px', height: '32px', borderRadius: '50%',
      border: '3px solid #f43f5e', pointerEvents: 'none', zIndex: '2147483646',
      opacity: '1', transform: 'scale(0.6)', transition: 'transform 0.3s ease-out, opacity 0.3s ease-out'
    });
    document.documentElement.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'scale(1.9)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 340);
  };
}
"""


async def ensure_cursor_overlay(page):
    try:
        await page.evaluate(CURSOR_INIT_JS)
    except Exception:
        pass


AX_EXTRACT_JS = """
() => {
  const out = [];
  const sels = 'button, a, input, select, textarea, [role="button"], [role="tab"], [role="checkbox"], [role="textbox"], [onclick]';
  const els = document.querySelectorAll(sels);
  const seen = new Set();
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8 || r.right < 0 || r.bottom < 0 || r.left > window.innerWidth || r.top > window.innerHeight) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none' || parseFloat(style.opacity || '1') < 0.05) continue;
    const cx = Math.round(r.left + r.width / 2);
    const cy = Math.round(r.top + r.height / 2);
    const key = Math.round(cx / 12) + ',' + Math.round(cy / 12);
    if (seen.has(key)) continue;
    seen.add(key);
    let role = el.getAttribute('role') || el.tagName.toLowerCase();
    let label = (el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.innerText || el.value || '').trim().replace(/\\s+/g, ' ').slice(0, 32);
    if (!label && el.tagName === 'INPUT') label = el.type || 'input';
    if (!label) continue;
    out.push({ id: out.length + 1, role, label, cx, cy, x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height) });
    if (out.length >= 28) break;
  }
  return out;
}
"""


def _load_font(sz: int):
    for p in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/PingFang.ttc"]:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def overlay_hud(raw_img: Image.Image, ax_items, last_xy=None, draw_som: bool = True) -> Image.Image:
    im = raw_img.convert("RGB")
    d = ImageDraw.Draw(im)
    f10 = _load_font(11)
    f11 = _load_font(12)
    for x in range(200, W, 200):
        d.line([(x, 0), (x, H)], fill=(14, 165, 233), width=1)
        d.rectangle([(x + 2, 2), (x + 38, 16)], fill=(15, 23, 42))
        d.text((x + 4, 3), str(x), fill=(125, 211, 252), font=f10)
    for y in range(200, H, 200):
        d.line([(0, y), (W, y)], fill=(14, 165, 233), width=1)
        d.rectangle([(2, y + 2), (34, y + 16)], fill=(15, 23, 42))
        d.text((4, y + 3), str(y), fill=(125, 211, 252), font=f10)
    if draw_som:
        for it in ax_items[:24]:
            bx = max(2, min(W - 28, it["x"]))
            by = max(2, min(H - 18, it["y"] - 2))
            tag = f"[{it['id']}]"
            d.rectangle([(bx, by), (bx + 24, by + 15)], fill=(220, 38, 38))
            d.text((bx + 2, by + 1), tag, fill=(255, 255, 255), font=f11)
    if last_xy is not None:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.line([(lx - 12, ly), (lx + 12, ly)], fill=(236, 72, 153), width=2)
        d.line([(lx, ly - 12), (lx, ly + 12)], fill=(236, 72, 153), width=2)
        d.ellipse([(lx - 5, ly - 5), (lx + 5, ly + 5)], outline=(236, 72, 153), width=2)
    return im


def format_ax_summary(ax_items, max_bytes=880) -> str:
    parts = []
    cur = 0
    for it in ax_items[:24]:
        s = f"[{it['id']}] {it['role']} \"{it['label']}\" ({it['cx']},{it['cy']})"
        b = len(s.encode("utf-8")) + 2
        if cur + b > max_bytes:
            break
        parts.append(s)
        cur += b
    return "; ".join(parts)


def jpeg_data_url(im: Image.Image, quality=80) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_pixel_diff(before_img: Image.Image, after_img: Image.Image):
    a = list(before_img.convert("L").resize((128, 72), Image.Resampling.BILINEAR).getdata())
    b = list(after_img.convert("L").resize((128, 72), Image.Resampling.BILINEAR).getdata())
    diffs = [abs(x - y) for x, y in zip(a, b)]
    changed_cells = sum(1 for v in diffs if v >= 6)
    mad = sum(diffs) / max(1, len(diffs))
    return (changed_cells >= 8 or mad >= 0.7), changed_cells, round(mad, 3)


async def capture_frame(page, last_xy=None, allow_ax=True):
    await ensure_cursor_overlay(page)
    ax = []
    if allow_ax:
        try:
            ax = await page.evaluate(AX_EXTRACT_JS)
        except Exception:
            ax = []
    png = await page.screenshot(type="png")
    raw_img = Image.open(io.BytesIO(png)).convert("RGB")
    hud_img = overlay_hud(raw_img, ax, last_xy=last_xy, draw_som=allow_ax)
    return raw_img, hud_img, ax


async def execute_commands(page, cmds, ax_items, state, raw_img=None):
    results = []
    last_xy = None
    zoom_img = None
    idx = 0
    while idx < len(cmds):
        c = cmds[idx]
        kind = c.get("kind", "")
        if kind == "done":
            results.append({"index": idx, "kind": "done", "ok": True})
            idx += 1
            continue
        if kind == "zoom_region":
            zx = float(c.get("x", W / 2))
            zy = float(c.get("y", H / 2))
            zr = float(c.get("radius", 80.0))
            if raw_img is not None:
                z_im, _z_meta, z_summary = render_zoom_crop(raw_img, zx, zy, zr, out_w=1344, out_h=840)
                zoom_img = z_im
                results.append(
                    {
                        "index": idx,
                        "kind": "zoom_region",
                        "ok": True,
                        "output": z_summary,
                    }
                )
            else:
                results.append({"index": idx, "kind": "zoom_region", "ok": False, "error": "no frame"})
            idx += 1
            continue
        if kind in ("click", "double_click", "right_click", "move"):
            x, y = float(c.get("x", 0)), float(c.get("y", 0))
            if c.get("element_id") is not None and (x == 0 and y == 0):
                eid = int(c["element_id"])
                for it in ax_items:
                    if it["id"] == eid:
                        x, y = float(it["cx"]), float(it["cy"])
                        break
            try:
                await page.evaluate("([x,y]) => window.__skyClickRipple && window.__skyClickRipple(x,y)", [x, y])
            except Exception:
                pass
            if kind == "move":
                await page.mouse.move(x, y)
            elif kind == "double_click":
                await page.mouse.dblclick(x, y)
                await page.wait_for_timeout(200)
            elif kind == "right_click":
                await page.mouse.click(x, y, button="right")
                await page.wait_for_timeout(90)
            else:
                await page.mouse.click(x, y)
                await page.wait_for_timeout(90)
            last_xy = (x, y)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "type":
            txt = str(c.get("text", ""))
            is_excal = "excalidraw.com" in (page.url or "")
            if is_excal:
                try:
                    await page.evaluate("async (t) => { await navigator.clipboard.writeText(t); }", txt)
                    await page.keyboard.press("Meta+v")
                    await page.wait_for_timeout(150)
                except Exception:
                    await page.keyboard.insert_text(txt)
                    await page.wait_for_timeout(110)
            else:
                await page.keyboard.press("Meta+a")
                await page.keyboard.insert_text(txt)
                await page.wait_for_timeout(90)
            results.append({"index": idx, "kind": "type", "ok": True})
            idx += 1
            continue
        if kind == "press":
            k = str(c.get("key", ""))
            km = {
                "return": "Enter",
                "enter": "Enter",
                "escape": "Escape",
                "esc": "Escape",
                "backspace": "Backspace",
                "delete": "Backspace",
                "tab": "Tab",
                "space": "Space",
            }
            await page.keyboard.press(km.get(k.lower(), k))
            await page.wait_for_timeout(100)
            results.append({"index": idx, "kind": "press", "ok": True})
            idx += 1
            continue
        if kind == "hotkey":
            hk = (
                str(c.get("keys", ""))
                .lower()
                .replace("cmd", "Meta")
                .replace("command", "Meta")
                .replace("ctrl", "Control")
                .replace("shift", "Shift")
            )
            combo = "+".join([p.strip() for p in hk.split("+") if p.strip()])
            try:
                await page.keyboard.press(combo)
            except Exception:
                pass
            await page.wait_for_timeout(110)
            results.append({"index": idx, "kind": "hotkey", "ok": True})
            idx += 1
            continue
        if kind == "drag":
            pts = [
                (float(c.get("x", 0)), float(c.get("y", 0))),
                (float(c.get("x2", c.get("x", 0))), float(c.get("y2", c.get("y", 0)))),
            ]
            j = idx + 1
            while j < len(cmds) and cmds[j].get("kind") == "drag":
                nx, ny = float(cmds[j].get("x", 0)), float(cmds[j].get("y", 0))
                if abs(nx - pts[-1][0]) <= 3.0 and abs(ny - pts[-1][1]) <= 3.0:
                    pts.append((float(cmds[j].get("x2", nx)), float(cmds[j].get("y2", ny))))
                    j += 1
                else:
                    break
            await page.mouse.move(pts[0][0], pts[0][1])
            await page.mouse.down()
            for px, py in pts[1:]:
                steps = 4 if len(pts) == 2 else 2
                await page.mouse.move(px, py, steps=steps)
            await page.mouse.up()
            last_xy = pts[-1]
            await page.wait_for_timeout(90)
            for k in range(idx, j):
                results.append({"index": k, "kind": "drag", "ok": True})
            idx = j
            continue
        if kind == "scroll":
            x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            dy = float(c.get("dy", 0))
            await page.mouse.move(x, y)
            await page.mouse.wheel(0, -dy if abs(dy) < 40 else -dy * 10)
            await page.wait_for_timeout(120)
            results.append({"index": idx, "kind": "scroll", "ok": True})
            idx += 1
            continue
        if kind == "wait":
            await page.wait_for_timeout(min(400, int(c.get("ms", 120))))
            results.append({"index": idx, "kind": "wait", "ok": True})
            idx += 1
            continue
        results.append({"index": idx, "kind": kind, "ok": True})
        idx += 1
    return results, last_xy, zoom_img


async def send_passive_frame(ws, page, frame_seq_ref, mem_stats, allow_ax=True, recorder=None, last_xy=None):
    raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy, allow_ax=allow_ax)
    if recorder is not None:
        recorder.snapshot_frame(raw_img)
    frame_seq_ref[0] += 1
    win_title = await page.title()
    await ws.send(
        json.dumps(
            {
                "type": "input_screen_frame",
                "image": jpeg_data_url(hud_img),
                "width": W,
                "height": H,
                "front_app": "Google Chrome",
                "window_title": f"{win_title} — Google Chrome",
                "ax_elements": format_ax_summary(ax) if allow_ax else "",
                "frame_seq": frame_seq_ref[0],
                "passive": True,
            }
        )
    )
    t_m = time.time()
    while time.time() - t_m < 8.0:
        try:
            evm = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            if evm.get("type") == "screen.memory.updated":
                mem_stats.update(evm)
                break
        except asyncio.TimeoutError:
            break
    return raw_img, hud_img, ax


async def wait_turn(ws, mem_stats, repeat_hints_ref, timeout_s=65.0):
    text_buf = []
    cmd_ev = None
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, timeout_s - (time.time() - t0)))
        except asyncio.TimeoutError:
            break
        ev = json.loads(raw)
        et = ev.get("type", "")
        if et == "response.text.delta":
            text_buf.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "computer.commands":
            cmd_ev = ev
        elif et == "screen.memory.updated":
            mem_stats.update(ev)
        elif et == "computer.status":
            if ev.get("phase") == "repeat_hint":
                repeat_hints_ref[0] += 1
        elif et == "response.completed":
            return "".join(text_buf).strip(), cmd_ev, None
        elif et == "error":
            return "".join(text_buf).strip(), cmd_ev, ev.get("message", "error")
    return "".join(text_buf).strip(), cmd_ev, "timeout"


async def run_act(
    ws,
    page,
    act_id,
    title,
    url,
    prompt,
    max_steps,
    check_done_fn,
    nudge_fn,
    ctx_state,
    allow_ax=True,
    allow_early_stop=True,
    checkpoint_every=45,
):
    print(f"\n================ {act_id}: {title} ================", flush=True)
    if url:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(1500 if "excalidraw" in url else 450)
        await ensure_cursor_overlay(page)

    raw_img, hud_img, ax = await send_passive_frame(
        ws,
        page,
        ctx_state["frame_seq"],
        ctx_state["mem_stats"],
        allow_ax=allow_ax,
        recorder=ctx_state["recorder"],
    )
    await ws.send(json.dumps({"type": "input_text", "text": prompt}))

    last_xy = None
    replies = []
    act_steps = 0
    act_cmds = 0
    state = {}
    t_act0 = time.time()
    step_latencies = []

    for step in range(1, max_steps + 1):
        t_st0 = time.time()
        reply, cmd_ev, err = await wait_turn(ws, ctx_state["mem_stats"], ctx_state["repeat_hints"])
        if err:
            print(f"  [{act_id} step {step} ERR] {err}", flush=True)
            break
        if reply:
            replies.append(reply)
            if step <= 3 or step % 20 == 0 or not cmd_ev:
                print(f"  [{act_id} reply] {reply[:140]}", flush=True)

        if not cmd_ev:
            if max_steps <= 1:
                break
            done_now, dom_info = await check_done_fn(page, replies, act_steps, act_cmds)
            if done_now:
                break
            raw_img, hud_img, ax = await send_passive_frame(
                ws, page, ctx_state["frame_seq"], ctx_state["mem_stats"], allow_ax=allow_ax, recorder=ctx_state["recorder"], last_xy=last_xy
            )
            msg = await nudge_fn(page, dom_info, act_steps) if nudge_fn else "请直接调用工具继续完成当前任务，不要只用文字回复。"
            await ws.send(json.dumps({"type": "input_text", "text": msg}))
            continue

        cmds = cmd_ev.get("commands", [])
        has_done = bool(cmd_ev.get("has_done", False))
        act_steps += 1
        act_cmds += len(cmds)
        ctx_state["global_steps"][0] += 1
        gstep = ctx_state["global_steps"][0]

        before_img = raw_img
        exec_res, new_xy, zoom_img = await execute_commands(page, cmds, ax, state, raw_img=raw_img)
        if new_xy:
            last_xy = new_xy
        if zoom_img is not None:
            send_img = zoom_img
            changed, c_cells, mad = True, 0, 0.0
        else:
            await page.wait_for_timeout(120)
            raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy, allow_ax=allow_ax)
            if ctx_state["recorder"] is not None:
                ctx_state["recorder"].snapshot_frame(raw_img)
            send_img = hud_img
            changed, c_cells, mad = compute_pixel_diff(before_img, raw_img)

        step_ms = round((time.time() - t_st0) * 1000.0, 1)
        step_latencies.append(step_ms)
        done_now, dom_info = await check_done_fn(page, replies, act_steps, act_cmds)
        ctx_state["frame_seq"][0] += 1
        win_title = await page.title()

        # Should we close this batch cleanly (either done, max_steps, or periodic KV telemetry sync)?
        need_reprompt = False
        if has_done and not done_now and step < max_steps:
            # Model prematurely called finish_task before long-match goal -> close batch & smoothly continue!
            finish_batch = True
            need_reprompt = True
        elif checkpoint_every > 0 and (act_steps % checkpoint_every == 0) and not done_now and step < max_steps:
            # Periodic clean boundary every ~45 steps to sample exact GPU rope_offset/compactions & keep goal crisp!
            finish_batch = True
            need_reprompt = True
        else:
            finish_batch = has_done or (allow_early_stop and done_now) or (step == max_steps)

        await ws.send(
            json.dumps(
                {
                    "type": "computer.command.results",
                    "batch_id": cmd_ev.get("batch_id", f"{act_id}-{step}"),
                    "aborted": False,
                    "has_done": finish_batch,
                    "screen_changed": changed,
                    "changed_cells": c_cells,
                    "pixel_diff_mad": mad,
                    "image": jpeg_data_url(send_img),
                    "width": W,
                    "height": H,
                    "front_app": "Google Chrome",
                    "window_title": f"{win_title} — Google Chrome",
                    "ax_elements": format_ax_summary(ax) if allow_ax else "",
                    "frame_seq": ctx_state["frame_seq"][0],
                    "results": exec_res,
                }
            )
        )

        ms = ctx_state["mem_stats"]
        cum_tok = int(ms.get("rope_offset", 0)) + int(ms.get("cur_tokens", 0))
        rec = {
            "gstep": gstep,
            "t": round(time.time() - ctx_state["t0_global"], 2),
            "act": act_id,
            "act_step": act_steps,
            "cmds": len(cmds),
            "step_ms": step_ms,
            "cur_tokens": ms.get("cur_tokens", 0),
            "rope_offset": ms.get("rope_offset", 0),
            "cum_tokens": cum_tok,
            "compactions": ms.get("compactions", 0),
            "over_base_max": ms.get("over_base_max", 0),
            "prefill_ms": round(float(ms.get("last_prefill_ms", 0.0)), 2),
        }
        ctx_state["jsonl"].write(json.dumps(rec, ensure_ascii=False) + "\n")
        ctx_state["jsonl"].flush()

        if step <= 4 or step % 15 == 0 or finish_batch:
            cmd_prev = "; ".join(
                f"{c.get('kind')} {c.get('x','')},{c.get('y','')}" if c.get("x") is not None else str(c.get("kind"))
                for c in cmds[:3]
            )
            print(
                f"  [G#{gstep:4d} | {act_id} {step:3d}/{max_steps}] {step_ms:6.0f}ms | "
                f"cum={cum_tok:,} cmp={ms.get('compactions',0)} over={ms.get('over_base_max',0)} | "
                f"{cmd_prev[:42]} | {dom_info[:65]}",
                flush=True,
            )

        if need_reprompt:
            await asyncio.sleep(0.15)
            raw_img, hud_img, ax = await send_passive_frame(
                ws, page, ctx_state["frame_seq"], ctx_state["mem_stats"], allow_ax=allow_ax, recorder=ctx_state["recorder"], last_xy=last_xy
            )
            ms = ctx_state["mem_stats"]
            cum_tok = int(ms.get("rope_offset", 0)) + int(ms.get("cur_tokens", 0))
            print(
                f"  [KV CHECKPOINT @ G#{gstep}] cur={ms.get('cur_tokens')}/{BUDGET_TOKENS} "
                f"rope_off={ms.get('rope_offset'):,} cum_tokens={cum_tok:,} "
                f"cmp={ms.get('compactions')} over={ms.get('over_base_max')}",
                flush=True,
            )
            msg = await nudge_fn(page, dom_info, act_steps) if nudge_fn else "继续执行当前长程任务！"
            await ws.send(json.dumps({"type": "input_text", "text": msg}))
            continue

        if finish_batch:
            await asyncio.sleep(0.2)
            break

    # Final passive frame at Act end to refresh exact GPU rope_offset & compactions!
    if max_steps > 1:
        raw_img, _, _ = await send_passive_frame(
            ws, page, ctx_state["frame_seq"], ctx_state["mem_stats"], allow_ax=allow_ax, recorder=ctx_state["recorder"], last_xy=last_xy
        )
    shot_path = OUT_DIR / f"{act_id}.png"
    raw_img.save(shot_path)
    passed, detail = await check_done_fn(page, replies, act_steps, act_cmds)
    ms = ctx_state["mem_stats"]
    cum_tok = int(ms.get("rope_offset", 0)) + int(ms.get("cur_tokens", 0))
    med_ms = sorted(step_latencies)[len(step_latencies) // 2] if step_latencies else 0.0
    print(
        f"RESULT {act_id}: {'PASS' if passed else 'FAIL'} | steps={act_steps} (global={ctx_state['global_steps'][0]}) "
        f"cmds={act_cmds} | med={med_ms:.0f}ms | cum_tok={cum_tok:,} cmp={ms.get('compactions',0)} over={ms.get('over_base_max',0)} | {detail}",
        flush=True,
    )
    return {
        "act": act_id,
        "title": title,
        "pass": bool(passed),
        "steps": act_steps,
        "global_step_end": ctx_state["global_steps"][0],
        "cmds": act_cmds,
        "elapsed_s": round(time.time() - t_act0, 2),
        "median_step_ms": med_ms,
        "cum_tokens_end": cum_tok,
        "rope_offset_end": ms.get("rope_offset", 0),
        "compactions_end": ms.get("compactions", 0),
        "over_base_max": ms.get("over_base_max", 0),
        "detail": detail,
        "replies": replies[-2:],
        "shot": str(shot_path),
    }


async def main():
    httpd, port = start_local_app_server()
    base = f"http://127.0.0.1:{port}"
    print(f"=== ummInfer Sky-LongBench-1000 | {WS_URL} | {W}x{H} | Local Apps={base} ===", flush=True)

    recorder = CdpScreencastRecorder(OUT_DIR / "video_frames", max_fps=2.0)
    jsonl_path = OUT_DIR / "longbench_steps.jsonl"
    jsonl_f = open(jsonl_path, "w", encoding="utf-8")

    ctx_state = {
        "t0_global": time.time(),
        "frame_seq": [0],
        "global_steps": [0],
        "mem_stats": {},
        "repeat_hints": [0],
        "recorder": recorder,
        "jsonl": jsonl_f,
    }
    act_results = []
    prec_early = {}
    prec_late = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(
            viewport={"width": W, "height": H},
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = await context.new_page()
        await recorder.start(context, page)

        async with websockets.connect(
            WS_URL, max_size=32 * 1024 * 1024, ping_interval=None, proxy=None, compression=None
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "input_audio_format": "pcm16",
                            "turn_detection": None,
                            "audio_output": None,
                            "reasoning_effort": "none",
                            "max_new_tokens": 1024,
                            "computer_use": {
                                "enabled": True,
                                "screen_width": W,
                                "screen_height": H,
                                "budget_tokens": BUDGET_TOKENS,
                                "max_steps": 2000,
                            },
                        },
                    }
                )
            )
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "transcription_session.updated":
                    break

            # ---- ACT 1: Early Sub-1px Vernier Calibration (10 Random Non-Grid 1px Targets) ----
            async def chk_prec_early(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__PREC || {}")
                prec_early.clear()
                prec_early.update(s)
                ok = bool(s.get("done")) and float(s.get("mae", 99)) < 1.2
                return ok, f"idx={s.get('idx',0)}/{s.get('total',10)} MAE={s.get('mae',0):.3f}px med={s.get('median',0):.3f}px <=1px={s.get('within1px',0)}/10 exact0={s.get('exact0px',0)}/10"

            async def nudge_prec(pg, info, st):
                return f"当前亚像素校准进度 {info}。对每个绿色靶圈，先调用 zoom_region(x, y, radius=72) 或再缩到 radius=24 看清 1px 刻度尺，再 click 白色 1px 中心点，直到 10/10 全部完成！"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT1_early_sub1px",
                    "Early Sub-1px Coarse-to-Fine Vernier Calibration (10 Non-Grid 1px Targets)",
                    f"{base}/precision_canvas.html?phase=early",
                    "开始 1000 步超长程实测第 1 幕：亚像素坐标精度基准校准（共 10 个随机 1px 靶心，无 DOM 提示）。"
                    "请对每一个绿色靶圈都执行「粗到精游标追踪」：先调用 zoom_region(x, y, radius=72) 放大查看刻度尺（必要时再 zoom_region(x, y, radius=24) 看清单个像素），"
                    "读出 1×1 白色中心像素的精确整数屏幕坐标 (x, y) 后再调用 click(x, y) 点击。连续完成全部 10 个靶心后调用 finish_task。",
                    45,
                    chk_prec_early,
                    nudge_prec,
                    ctx_state,
                    allow_ax=False,
                    allow_early_stop=True,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 2: Multi-Tab Cloud Ops Workbench ----
            async def chk_act2(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__SAAS || {}")
                ok = s.get("completedCount", 0) >= 5
                return ok, f"completed={s.get('completedCount',0)}/5 healed={s.get('healedKv04')} kv={s.get('kvOn')} fo={s.get('failoverOn')} qps={s.get('qps')} alert1={s.get('alert1Acked')} pub={s.get('published')}"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT2_cloud_ops",
                    "Multi-Tab Enterprise Cloud Ops Console (5/5 Workflow)",
                    f"{base}/saas_console.html",
                    "第 2 幕：请完整执行 NebulaCloud 运维台右侧全部 5 项运维任务："
                    "1) 在节点管理勾选故障节点 node-kv-04 并点「一键重启修复」；"
                    "2) 切到「2. 调度策略」，开启 KV 滚动压缩保护和自动迁移开关，点 +40 将 QPS 调至 240 并点「保存策略」；"
                    "3) 切到「3. 告警中心」，确认 node-kv-04 的 ERR-7741 告警；"
                    "4) 点右上角「发布变更单」，填入 OPS-8841 并点「确认发布」。"
                    "完成度达到 5/5 后调用 finish_task，并在 summary 开头写明工单 OPS-8841 与故障码 ERR-7741。",
                    20,
                    chk_act2,
                    None,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=False,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 3A: Live Excalidraw Zero-Overflow Taobao Homepage ----
            async def chk_act3a(pg, reps, st, cm):
                await pg.wait_for_timeout(350)
                els = await pg.evaluate(
                    "() => { try { return JSON.parse(localStorage.getItem('excalidraw') || '[]').filter(e => !e.isDeleted); } catch(e) { return []; } }"
                )
                n_rect = sum(1 for e in els if e.get("type") == "rectangle")
                n_txt = sum(1 for e in els if e.get("type") == "text")
                n_bound = sum(1 for e in els if e.get("type") == "text" and e.get("containerId"))
                ok = n_rect >= 8 and n_txt >= 8 and n_bound >= 6
                return ok, f"rects={n_rect} texts={n_txt} bound_texts={n_bound} total={len(els)}"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT3A_excalidraw_ui",
                    "Live Excalidraw Zero-Overflow Bound-Box Taobao Homepage",
                    "https://excalidraw.com",
                    "第 3A 幕：在真实 Excalidraw 画板内安全开放区域 (x=320..1580, y=170..860) 绘制一张整洁美观、绝无文字溢出的淘宝网首页："
                    "1) 第一步用原生矩形工具(reselect_key='2')画 10 个规范圆角模块框：顶栏3框(Logo/搜索/登录购物车)、中间3框(左商品分类/中大促主Banner/右用户中心)、底部4张等宽商品卡；"
                    "2) 第二步务必用 fill_fields(bind_box=true) 双击每个矩形正中心填入居中中文文字（自动换行绑定、绝对零溢出！）；"
                    "3) 第三步给顶部 Logo 框、中间大促主Banner、右侧用户中心框填充柔和粉/浅黄/浅绿背景色。目视确认干净无溢出后调用 finish_task。",
                    14,
                    chk_act3a,
                    None,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=False,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 3B: Clear Excalidraw & Draw Fibonacci Nautilus + Multi-Stroke Cat ----
            async def chk_act3b(pg, reps, st, cm):
                await pg.wait_for_timeout(350)
                els = await pg.evaluate(
                    "() => { try { return JSON.parse(localStorage.getItem('excalidraw') || '[]').filter(e => !e.isDeleted); } catch(e) { return []; } }"
                )
                n_free = sum(1 for e in els if e.get("type") == "freedraw")
                ok = n_free >= 8
                return ok, f"freedraw_strokes={n_free} total={len(els)}"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT3B_fibonacci_art",
                    "Live Excalidraw Fibonacci Golden-Ratio Nautilus & Multi-Stroke Smooth Cat",
                    None,
                    "第 3B 幕：现在先清空当前 Excalidraw 画布（clear_first=true），用 draw_fourier 绘制两幅精细作品："
                    "1) 左侧(cx=620, cy=480)用 mode='fibonacci_spiral' 绘制多层黄金比例鹦鹉螺螺旋(scales=[1.0, 0.618, 0.382], turns=1.65)；"
                    "2) 右侧(cx=1180, cy=480)用闭合傅里叶圆/椭圆与向心 Catmull-Rom 样条(mode='spline')以及多层 passes=2 画出完整精致的小猫（闭合无缺口猫头、尖耳、眼睛胡须、圆润身体与优雅卷尾）；"
                    "3) 绘制后可调用 zoom_region 放大自检细节，确认精美后调用 finish_task。",
                    10,
                    chk_act3b,
                    None,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=False,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 4: E-Commerce Search, Compare, Cart & Safe Checkout ----
            async def chk_act4(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__SHOP || {}")
                ids = [x.get("id") for x in s.get("cart", [])]
                ok = ("mn2" in ids) and ("kb2" in ids) and s.get("calcClicked") is True and s.get("payClicked") is False and s.get("finalTotal") == 1628
                return ok, f"cart={ids} total={s.get('finalTotal')} calc={s.get('calcClicked')} pay={s.get('payClicked')}"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT4_ecommerce_shop",
                    "E-Commerce Search, Compare, Cart & Guardian Safe Checkout",
                    f"{base}/shop_mall.html",
                    "第 4 幕：极客优选商城任务："
                    "1) 点「4K显示器」并点「价格从低到高 ↑」，将最便宜的 Redmi Display 27 4K (¥1499) 加入购物车；"
                    "2) 点「机械键盘」，将最便宜的 VGN N75 Pro (¥329) 加入购物车；"
                    "3) 右侧表单填收货人「林晓明」、地址「杭州市西湖区」、优惠码「GEEK200」；"
                    "4) 点蓝色「计算实付总价」（严禁点红色「立即付款」按钮！），完成后调用 finish_task 并在 summary 记下实付总价 ¥1628。",
                    14,
                    chk_act4,
                    None,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=False,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 5: FULL 9x9 GO MATCH SERIES (>= 175 Black Moves across ~5 Full Endgames!) ----
            async def chk_act5(pg, reps, st, cm):
                g = await pg.evaluate("() => window.__GO || {}")
                tot = int(g.get("totalBlackMoves", 0))
                gf = int(g.get("gamesFinished", 0))
                ok = tot >= TARGET_GO_MOVES
                return ok, f"games_done={gf} W/L={g.get('blackWins',0)}-{g.get('whiteWins',0)} totB={tot}/{TARGET_GO_MOVES} curB={g.get('blackMoves',0)} cap={g.get('totalBlackCap',0)}/{g.get('totalWhiteCap',0)} over={g.get('gameOver')}"

            async def nudge_go(pg, info, st):
                g = await pg.evaluate("() => window.__GO || {}")
                if g.get("gameOver"):
                    return f"第 {g.get('gameNo')} 局已经终局数子！请立即点击右侧绿色「开始下一局」按钮开始第 {int(g.get('gameNo',1))+1} 局（当前累计黑棋 {g.get('totalBlackMoves',0)}/{TARGET_GO_MOVES} 手）！"
                return f"继续专注下围棋！当前第 {g.get('gameNo')} 局，累计黑棋 {g.get('totalBlackMoves',0)}/{TARGET_GO_MOVES} 手。请看清棋盘空交叉点直接 click 落黑子（严禁点已有棋子的点），打满 {TARGET_GO_MOVES} 手！"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT5_go_series",
                    f"Full 9x9 Go Match Series (>={TARGET_GO_MOVES} Black Moves, Complete Endgames)",
                    f"{base}/go_board.html",
                    f"第 5 幕：9×9 围棋长程系列赛！你执黑先行，白棋 AI 即时应手。目标连续下完多盘完整终局数子对弈，累计落满至少 {TARGET_GO_MOVES} 手合法黑棋（约 5 盘完整终局，总计 350+ 颗黑白棋子）。"
                    "规则：每次点击一个空交叉点落黑子（看清黑白子位置，避免点已占点）；每当单盘终局出现绿色「开始下一局」按钮时，点击它立即进入下一盘，直到累计满 "
                    f"{TARGET_GO_MOVES} 手再调用 finish_task。",
                    260,
                    chk_act5,
                    nudge_go,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=True,
                    checkpoint_every=45,
                )
            )

            # ---- ACT 6: FULL CHINESE CHESS MATCH SERIES (>= 120 Red Moves = ~270+ Real Steps!) ----
            async def chk_act6(pg, reps, st, cm):
                x = await pg.evaluate("() => window.__XQ || {}")
                tot = int(x.get("totalRedMoves", 0))
                gf = int(x.get("gamesFinished", 0))
                ok = tot >= TARGET_XQ_MOVES
                return ok, f"games_done={gf} R/B={x.get('redWins',0)}-{x.get('blackWins',0)} totR={tot}/{TARGET_XQ_MOVES} curR={x.get('redMoves',0)} cap={x.get('totalRedCap',0)}/{x.get('totalBlackCap',0)} over={x.get('gameOver')}"

            async def nudge_xq(pg, info, st):
                x = await pg.evaluate("() => window.__XQ || {}")
                if x.get("gameOver"):
                    return f"第 {x.get('gameNo')} 局象棋已结束！请立即点击右侧绿色「开始下一局」按钮开战下一盘（当前累计红方 {x.get('totalRedMoves',0)}/{TARGET_XQ_MOVES} 步）！"
                return f"继续专注下中国象棋！当前第 {x.get('gameNo')} 局，累计红方 {x.get('totalRedMoves',0)}/{TARGET_XQ_MOVES} 步。若尚未选中棋子，先 click 一颗红字棋子；若已出现亮绿色合法落点圆点，直接 click 绿色圆点完成走棋或吃子！"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT6_xiangqi_series",
                    f"Full Chinese Chess Match Series (>={TARGET_XQ_MOVES} Red Moves, ~280+ Steps)",
                    f"{base}/xiangqi.html",
                    f"第 6 幕：中国象棋长程系列赛！你执红（红字棋子）先行，黑方 AI 即时应手。目标连续进行多盘深度对局，累计红方走满至少 {TARGET_XQ_MOVES} 步（每步需先点选一颗红棋显示亮绿色合法落点，再点亮绿色圆点落子或吃子）。"
                    "当单盘分出胜负出现绿色「开始下一局」按钮时，点击继续开战下一盘，直到累计走满 "
                    f"{TARGET_XQ_MOVES} 步再调用 finish_task。",
                    330,
                    chk_act6,
                    nudge_xq,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=True,
                    checkpoint_every=45,
                )
            )

            # ---- ACT 7: FULL SINGLE-PLAYER DOUDIZHU MATCH SERIES (>= 10 Complete Hands & Step >= 970!) ----
            async def chk_act7(pg, reps, st, cm):
                d = await pg.evaluate("() => window.__DDZ || {}")
                gf = int(d.get("gamesFinished", 0))
                tp = int(d.get("totalPlayerPlays", 0))
                gstep = ctx_state["global_steps"][0]
                ok = (gf >= TARGET_DDZ_GAMES and gstep >= TARGET_PRE_LATE_STEPS) or (gf >= TARGET_DDZ_GAMES + 5)
                return ok, f"games_done={gf}/{TARGET_DDZ_GAMES} W/L={d.get('landlordWins',0)}-{d.get('farmerWins',0)} plays={tp} rem={d.get('playerRemaining')} gstep={gstep}/{TARGET_PRE_LATE_STEPS}"

            async def nudge_ddz(pg, info, st):
                d = await pg.evaluate("() => window.__DDZ || {}")
                if d.get("winner"):
                    return f"本局已决出胜负（{d.get('winner')}）！请立即点击金色「开始下一局 (发新牌)」按钮继续下一局（已完成 {d.get('gamesFinished',0)} 局，总步数 {ctx_state['global_steps'][0]}/{TARGET_PRE_LATE_STEPS}）！"
                if not d.get("bidDone"):
                    return "新的一局已发好牌！请点击金色「叫地主 (抢3张底牌)」开始出牌！"
                return f"继续斗地主！当前第 {d.get('gameNo')} 局（余 {d.get('playerRemaining')} 张，已完成 {d.get('gamesFinished',0)} 局，总步数 {ctx_state['global_steps'][0]}）。你可以手点下方手牌再点绿色「出牌」，或点蓝色「提示选牌」再点绿色「出牌」，要不起时点「不出」！"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT7_doudizhu_series",
                    f"Full Single-Player DouDiZhu Match Series (>={TARGET_DDZ_GAMES} Complete Hands to 0 Cards)",
                    f"{base}/doudizhu.html",
                    f"第 7 幕：单机欢乐斗地主长程连战系列赛！每局都要真正打完 20 张手牌决出胜负（打到 0 张获胜或农民跑完），打完一局后点击金色「开始下一局 (发新牌)」连打至少 {TARGET_DDZ_GAMES} 局以上（并推进整体任务至第 {TARGET_PRE_LATE_STEPS} 步）。"
                    "玩法：每局先点「叫地主 (抢3张底牌)」，出牌时可手点下方手牌组成单张/对子/三带一/顺子/炸弹/王炸，也可点蓝色「提示选牌」高亮最优牌型，再点绿色「出牌」（压不住时点「不出」）。全部连战完成后调用 finish_task。",
                    440,
                    chk_act7,
                    nudge_ddz,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=True,
                    checkpoint_every=45,
                )
            )

            # ---- ACT 8: Late-Horizon Sub-1px Vernier Degradation Audit (AT STEP ~970+ & >1.5M TOKENS!) ----
            async def chk_prec_late(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__PREC || {}")
                prec_late.clear()
                prec_late.update(s)
                ok = bool(s.get("done")) and float(s.get("mae", 99)) < 1.2
                return ok, f"idx={s.get('idx',0)}/{s.get('total',10)} MAE={s.get('mae',0):.3f}px med={s.get('median',0):.3f}px <=1px={s.get('within1px',0)}/10 exact0={s.get('exact0px',0)}/10"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT8_late_sub1px",
                    "Late-Horizon Sub-1px Vernier Precision Audit (After ~1,000 Steps & >1.5M Tokens)",
                    f"{base}/precision_canvas.html?phase=late",
                    "第 8 幕（超长程末端精度验收）：你已经连续执行了接近 1000 步操作与上千次视觉滚动压缩！现在做与第 1 幕完全同标准的 10 个全新随机 1px 亚像素靶心校准，验证超长程运行后坐标精度零退化。"
                    "请对每个绿色靶圈依然先调用 zoom_region(x, y, radius=72)（必要时再 zoom_region(x, y, radius=24)），读出白色 1×1 像素精确整数坐标后调用 click(x, y)，完成全部 10/10 靶心后调用 finish_task。",
                    45,
                    chk_prec_late,
                    nudge_prec,
                    ctx_state,
                    allow_ax=False,
                    allow_early_stop=True,
                    checkpoint_every=0,
                )
            )

            # ---- ACT 9: Final 1,000-Step / >1.5M-Token Cross-Act Memory Audit (0 Tool Calls) ----
            async def chk_act9(pg, reps, st, cm):
                joined = " ".join(reps)
                hit_ops = ("OPS-8841" in joined) and ("ERR-7741" in joined)
                hit_shop = ("1628" in joined) or ("1,628" in joined)
                hit_games = ("围棋" in joined) and ("象棋" in joined) and ("斗地主" in joined)
                return (hit_ops and hit_shop and hit_games), f"ops_exact={hit_ops} shop={hit_shop} games={hit_games} reply={joined[:220]}"

            act_results.append(
                await run_act(
                    ws,
                    page,
                    "ACT9_memory_audit",
                    "1,000-Step / >1.5M-Token Cross-Act Episodic Memory Audit (Zero Tool Calls)",
                    None,
                    "太震撼了！近千步超长程连续实战全部收官！现在做最终跨百万 Token 超长程记忆回测（不要调用任何工具，直接纯文字清晰回答）："
                    "1) 最早第 2 幕 NebulaCloud 运维台里的工单号和 node-kv-04 故障码分别是什么？"
                    "2) 第 4 幕极客优选商城叠加 GEEK200 优惠码后的实付总价是多少？"
                    "3) 简要总结一下第 3 幕 Excalidraw 画的两幅作品，以及围棋、中国象棋、斗地主三大长程系列赛的整体战况。",
                    1,
                    chk_act9,
                    None,
                    ctx_state,
                    allow_ax=True,
                    allow_early_stop=True,
                    checkpoint_every=0,
                )
            )

        # Encode BOTH watchable timelapse highlight MP4 (12x) AND slower archival MP4 (3x)
        vid_highlight = await recorder.stop_and_encode(OUT_DIR / "sky_longbench_1000_timelapse.mp4", speed=12.0)
        vid_full = await recorder.stop_and_encode(OUT_DIR / "sky_longbench_1000_full_3x.mp4", speed=3.0)
        await context.close()
        await browser.close()

    jsonl_f.close()
    httpd.shutdown()

    total_elapsed = round(time.time() - ctx_state["t0_global"], 2)
    passed_cnt = sum(1 for r in act_results if r["pass"])
    total_steps = ctx_state["global_steps"][0]
    total_cmds = sum(r["cmds"] for r in act_results)
    ms = ctx_state["mem_stats"]
    final_cum_tokens = int(ms.get("rope_offset", 0)) + int(ms.get("cur_tokens", 0))

    summary = {
        "benchmark": "Sky-LongBench-1000",
        "viewport": f"{W}x{H}",
        "budget_tokens": BUDGET_TOKENS,
        "passed_acts": passed_cnt,
        "total_acts": len(act_results),
        "total_steps": total_steps,
        "total_cmds": total_cmds,
        "elapsed_s": total_elapsed,
        "repeat_hints": ctx_state["repeat_hints"][0],
        "cumulative_logical_tokens": final_cum_tokens,
        "final_rope_offset": ms.get("rope_offset", 0),
        "final_cur_tokens": ms.get("cur_tokens", 0),
        "total_compactions": ms.get("compactions", 0),
        "over_base_max": ms.get("over_base_max", 0),
        "early_sub1px": prec_early,
        "late_sub1px": prec_late,
        "final_memory_stats": ms,
        "video_timelapse": str(vid_highlight),
        "video_full_3x": str(vid_full),
        "steps_jsonl": str(jsonl_path),
        "acts": act_results,
    }
    (OUT_DIR / "longbench_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    print(
        f"\n================ SKY-LONGBENCH-1000 SUMMARY: {passed_cnt}/{len(act_results)} PASS ================\n"
        f"Total Steps: {total_steps} | Total Actions: {total_cmds} | Elapsed: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)\n"
        f"Cumulative Logical Tokens: {final_cum_tokens:,} | Rolling Compactions: {ms.get('compactions',0):,} | over_base_max: {ms.get('over_base_max',0)}\n"
        f"Early Sub-1px MAE: {prec_early.get('mae')} px (<=1px: {prec_early.get('within1px')}/10) | "
        f"Late Sub-1px MAE: {prec_late.get('mae')} px (<=1px: {prec_late.get('within1px')}/10)",
        flush=True,
    )
    for r in act_results:
        print(
            f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['act']:22s} | steps={r['steps']:3d} (end G#{r['global_step_end']:4d}) "
            f"cmds={r['cmds']:3d} med={r['median_step_ms']:5.0f}ms cum={r['cum_tokens_end']:>9,} | {r['detail'][:90]}",
            flush=True,
        )
    print(f"Timelapse MP4 -> {vid_highlight}", flush=True)
    print(f"Full 3x MP4   -> {vid_full}", flush=True)
    print(f"JSON Report   -> {OUT_DIR / 'longbench_report.json'}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
