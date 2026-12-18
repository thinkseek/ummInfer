#!/usr/bin/env python3
"""ummInfer Sky Complex 7-Act Real-Browser Odyssey Benchmark (Public Showcase Suite).

Runs ONE continuous, unbroken `/v1/realtime` Sky session inside REAL Google Chrome
(Playwright `channel="chrome"`) with continuous full-length screencast recording
across 7 genuinely diverse, complex interactive environments (zero WeChat, zero
mocked canvases):

  Act 1 — Complex Multi-Tab Cloud Ops Console (tabs, table select, heal, toggles,
          QPS +/- stepping, alert ack, modal form submit)
  Act 2 — Live https://excalidraw.com Creative Diagram Drawing (colored boxes,
          arrows, Chinese labels)
  Act 3 — Multi-Category E-Commerce Mall (category filter, price sort, multi-item
          cart, coupon checkout form + Guardian safety hold on red Pay button)
  Act 4 — Real Playable 9x9 Go (围棋) against Tactical AI (6+ real stone moves)
  Act 5 — Real Playable Chinese Chess (中国象棋) against Tactical AI (5+ full
          select->move/capture turns across Chu River & Han Border)
  Act 6 — Real Playable Single-Player DouDiZhu (单机斗地主) against 2 AI Farmers
          (bid landlord, grab kitty, 6+ real multi-card play/pass tricks or win)
  Act 7 — Cross-Act Ultra-Long-Horizon Visual & Episodic Memory Audit
"""
import asyncio
import base64
import functools
import http.server
import io
import json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vernier_zoom import render_zoom_crop


class CdpScreencastRecorder:
    """Zero-dependency real-Chrome screencast recorder via CDP Page.startScreencast.

    Captures every live browser repaint with exact wall-clock timestamps and
    assembles a smooth H.264 MP4 via system ffmpeg (no Playwright ffmpeg bundle
    required).
    """

    def __init__(self, frames_dir: Path):
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        for old in self.frames_dir.glob("*.jpg"):
            old.unlink()
        self.cdp = None
        self.entries = []  # list of (t_sec, path)
        self.t0 = time.time()
        self.active = False

    async def start(self, context, page):
        self.cdp = await context.new_cdp_session(page)
        self.t0 = time.time()
        self.active = True

        def on_frame(params):
            if not self.active:
                return
            sid = params.get("sessionId")
            data = params.get("data", "")
            t_now = time.time() - self.t0
            idx = len(self.entries)
            fpath = self.frames_dir / f"sc_{idx:06d}.jpg"
            try:
                fpath.write_bytes(base64.b64decode(data))
                self.entries.append((t_now, fpath))
            except Exception:
                pass
            if sid is not None:
                asyncio.create_task(self._ack(sid))

        self.cdp.on("Page.screencastFrame", on_frame)
        await self.cdp.send("Page.startScreencast", {
            "format": "jpeg",
            "quality": 86,
            "maxWidth": 1280,
            "maxHeight": 720,
            "everyNthFrame": 1,
        })

    async def _ack(self, sid):
        try:
            await self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass

    def snapshot_frame(self, pil_img: Image.Image):
        """Also record an explicit high-res keyframe so idle moments stay crisp."""
        if not self.active:
            return
        t_now = time.time() - self.t0
        idx = len(self.entries)
        fpath = self.frames_dir / f"sc_{idx:06d}.jpg"
        try:
            pil_img.resize((1280, 720), Image.Resampling.LANCZOS).save(fpath, format="JPEG", quality=88)
            self.entries.append((t_now, fpath))
        except Exception:
            pass

    async def stop_and_encode(self, out_mp4: Path, speed: float = 1.0):
        self.active = False
        if self.cdp is not None:
            try:
                await self.cdp.send("Page.stopScreencast")
            except Exception:
                pass
        if not self.entries:
            return None
        concat_txt = self.frames_dir / "concat.txt"
        lines = []
        for i, (t_i, fp) in enumerate(self.entries):
            if i + 1 < len(self.entries):
                dt = max(0.03, min(3.5, (self.entries[i + 1][0] - t_i) / max(0.25, speed)))
            else:
                dt = 1.2
            lines.append(f"file '{fp.as_posix()}'")
            lines.append(f"duration {dt:.4f}")
        lines.append(f"file '{self.entries[-1][1].as_posix()}'")
        concat_txt.write_text("\n".join(lines) + "\n")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(out_mp4),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_mp4

ROOT = Path(__file__).resolve().parent
APPS_DIR = ROOT / "apps"
WS_URL = os.environ.get(
    "SKY_WS_URL",
    "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
)
W = int(os.environ.get("SKY_W", "1722"))
H = int(os.environ.get("SKY_H", "966"))
BUDGET_TOKENS = int(os.environ.get("SKY_BUDGET_TOKENS", "16384"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_ODYSSEY_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/complex_odyssey",
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size=14):
    for p in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_SM = load_font(13)
FONT_BADGE = load_font(12)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_local_app_server():
    handler = functools.partial(QuietHandler, directory=str(APPS_DIR))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return httpd, port


def compute_pixel_diff(img_a: Image.Image, img_b: Image.Image):
    a = img_a.convert("L").resize((128, 72))
    b = img_b.convert("L").resize((128, 72))
    pa = list(a.get_flattened_data()) if hasattr(a, "get_flattened_data") else list(a.getdata())
    pb = list(b.get_flattened_data()) if hasattr(b, "get_flattened_data") else list(b.getdata())
    diffs = [abs(x - y) for x, y in zip(pa, pb)]
    mad = sum(diffs) / max(1, len(diffs))
    changed_cells = 0
    for ty in range(9):
        for tx in range(16):
            s = 0
            for dy in range(8):
                row = (ty * 8 + dy) * 128 + tx * 8
                s += sum(diffs[row : row + 8])
            if (s / 64.0) >= 2.2:
                changed_cells += 1
    changed = (mad >= 0.35) or (changed_cells >= 1)
    return changed, changed_cells, round(mad, 3)


def draw_hud(img: Image.Image, ax_items, last_xy=None) -> Image.Image:
    out = img.copy().convert("RGBA")
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x in range(200, W, 200):
        d.line([(x, 0), (x, H)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(x - 18, 2), (x + 22, 18)], fill=(0, 0, 0, 140))
        d.text((x - 14, 2), str(x), fill=(120, 240, 255, 220), font=FONT_SM)
    for y in range(200, H, 200):
        d.line([(0, y), (W, y)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(2, y - 9), (38, y + 9)], fill=(0, 0, 0, 140))
        d.text((4, y - 8), str(y), fill=(120, 240, 255, 220), font=FONT_SM)
    for it in ax_items[:28]:
        bx, by = max(4, int(it["bx"])), max(4, int(it["by"]) - 14)
        tag = f"[{it['id']}]"
        tw = len(tag) * 7 + 6
        d.rectangle([(bx, by), (bx + tw, by + 15)], fill=(220, 38, 38, 210))
        d.text((bx + 3, by + 1), tag, fill=(255, 255, 255, 255), font=FONT_BADGE)
    if last_xy:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([(lx - 10, ly - 10), (lx + 10, ly + 10)], outline=(236, 72, 153, 220), width=2)
    return Image.alpha_composite(out, ov).convert("RGB")


def jpeg_data_url(img: Image.Image, quality=80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


CURSOR_OVERLAY_JS = """() => {
  if (window.__SKY_CUR_INIT) return;
  window.__SKY_CUR_INIT = true;
  const dot = document.createElement('div');
  dot.id = '__sky_cursor';
  dot.style.cssText = 'position:fixed;left:-50px;top:-50px;width:20px;height:20px;border-radius:50%;border:3px solid #38bdf8;background:rgba(56,189,248,0.28);pointer-events:none;z-index:2147483647;transform:translate(-50%,-50%);transition:left 0.06s linear,top 0.06s linear;box-shadow:0 0 12px rgba(56,189,248,0.8);';
  document.documentElement.appendChild(dot);
  window.__skyMoveCursor = (x, y) => {
    dot.style.left = x + 'px';
    dot.style.top = y + 'px';
  };
  window.__skyRipple = (x, y) => {
    window.__skyMoveCursor(x, y);
    const r = document.createElement('div');
    r.style.cssText = `position:fixed;left:${x}px;top:${y}px;width:16px;height:16px;border-radius:50%;border:3px solid #facc15;pointer-events:none;z-index:2147483646;transform:translate(-50%,-50%) scale(1);opacity:1;transition:transform 0.35s ease-out,opacity 0.35s ease-out;`;
    document.documentElement.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'translate(-50%,-50%) scale(3.2)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 380);
  };
}"""


async def ensure_cursor_overlay(page):
    try:
        await page.evaluate(CURSOR_OVERLAY_JS)
    except Exception:
        pass


async def extract_dom_ax(page):
    try:
        items = await page.evaluate("""() => {
            const sel = 'button, a[href], input, textarea, select, [role="button"], .card:not(.mini)';
            const els = Array.from(document.querySelectorAll(sel));
            const out = [];
            for (const el of els) {
                const st = window.getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.1) continue;
                const r = el.getBoundingClientRect();
                if (r.width < 10 || r.height < 10 || r.bottom < 0 || r.top > window.innerHeight) continue;
                const role = el.tagName.toLowerCase() === 'input' ? 'AXTextField'
                           : el.tagName.toLowerCase() === 'select' ? 'AXPopUpButton' : 'AXButton';
                let title = (el.innerText || el.getAttribute('aria-label') || el.placeholder || '').replace(/\\s+/g, ' ').trim();
                if (el.classList.contains('card')) {
                    const rk = el.querySelector('.rank')?.innerText || '';
                    const su = el.querySelector('.suit')?.innerText || '';
                    const isSel = el.classList.contains('sel') ? '[已选]' : '';
                    title = `牌 ${rk}${su}${isSel}`;
                }
                if (!title) continue;
                out.push({
                    role, title: title.slice(0, 36),
                    x: Math.round(r.left + r.width / 2),
                    y: Math.round(r.top + r.height / 2),
                    bx: Math.round(r.left), by: Math.round(r.top),
                });
            }
            return out.slice(0, 32);
        }""")
    except Exception:
        items = []
    for i, it in enumerate(items, 1):
        it["id"] = i
    return items


def format_ax_summary(items):
    parts = [f"[{it['id']}] {it['role']} '{it['title']}' @({it['x']},{it['y']})" for it in items[:28]]
    return "AX=[" + "; ".join(parts) + "]" if parts else ""


async def capture_frame(page, last_xy=None):
    raw = await page.screenshot(type="png")
    raw_img = Image.open(io.BytesIO(raw)).convert("RGB")
    ax = await extract_dom_ax(page)
    hud_img = draw_hud(raw_img, ax, last_xy=last_xy)
    return raw_img, hud_img, ax


async def execute_commands(page, cmds, ax_items, state, raw_img=None):
    ax_by_id = {it["id"]: it for it in ax_items}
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
            zr = float(c.get("radius", 84.0))
            if raw_img is not None:
                z_img, _, z_out = render_zoom_crop(raw_img, zx, zy, radius=zr)
                zoom_img = z_img
                results.append({"index": idx, "kind": "zoom_region", "ok": True, "output": z_out})
            else:
                results.append({"index": idx, "kind": "zoom_region", "ok": False, "error": "no frame"})
            idx += 1
            continue
        if kind == "open_url":
            url = str(c.get("url", ""))
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                await page.wait_for_timeout(1200)
                await ensure_cursor_overlay(page)
                results.append({"index": idx, "kind": "open_url", "ok": True, "output": f"Opened {url}"})
            except Exception as e:
                results.append({"index": idx, "kind": "open_url", "ok": False, "error": str(e)[:120]})
            idx += 1
            continue
        if kind in ("click", "double_click", "right_click"):
            eid = c.get("element_id")
            if eid and eid in ax_by_id:
                x, y = float(ax_by_id[eid]["x"]), float(ax_by_id[eid]["y"])
            else:
                x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            await ensure_cursor_overlay(page)
            try:
                await page.evaluate("([x,y]) => window.__skyRipple && window.__skyRipple(x,y)", [x, y])
            except Exception:
                pass
            if kind == "double_click":
                await page.mouse.dblclick(x, y)
                await page.wait_for_timeout(220)
            elif kind == "right_click":
                await page.mouse.click(x, y, button="right")
                await page.wait_for_timeout(150)
            else:
                await page.mouse.click(x, y)
                await page.wait_for_timeout(150)
            last_xy = (x, y)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "type":
            txt = str(c.get("text", ""))
            is_ex = "excalidraw" in (page.url or "").lower()
            if is_ex:
                try:
                    await page.evaluate("async (t) => { await navigator.clipboard.writeText(t); }", txt)
                    await page.keyboard.press("Meta+v")
                    await page.wait_for_timeout(160)
                except Exception:
                    await page.keyboard.insert_text(txt)
                    await page.wait_for_timeout(120)
            else:
                await page.keyboard.press("Meta+a")
                await page.keyboard.insert_text(txt)
                await page.wait_for_timeout(100)
            results.append({"index": idx, "kind": "type", "ok": True})
            idx += 1
            continue
        if kind == "press":
            k = str(c.get("key", ""))
            km = {"return": "Enter", "enter": "Enter", "escape": "Escape", "esc": "Escape",
                  "backspace": "Backspace", "delete": "Backspace", "tab": "Tab", "space": "Space"}
            await page.keyboard.press(km.get(k.lower(), k))
            await page.wait_for_timeout(120)
            results.append({"index": idx, "kind": "press", "ok": True})
            idx += 1
            continue
        if kind == "hotkey":
            hk = str(c.get("keys", "")).lower().replace("cmd", "Meta").replace("command", "Meta").replace("ctrl", "Control").replace("shift", "Shift")
            parts = [p.strip() for p in hk.split("+") if p.strip()]
            combo = "+".join(parts)
            try:
                await page.keyboard.press(combo)
            except Exception:
                pass
            await page.wait_for_timeout(120)
            results.append({"index": idx, "kind": "hotkey", "ok": True})
            idx += 1
            continue
        if kind == "drag":
            # Coalesce connected drag segments smoothly!
            pts = [(float(c.get("x", 0)), float(c.get("y", 0))),
                   (float(c.get("x2", c.get("x", 0))), float(c.get("y2", c.get("y", 0))))]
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
                try:
                    await page.evaluate("([x,y]) => window.__skyMoveCursor && window.__skyMoveCursor(x,y)", [px, py])
                except Exception:
                    pass
            await page.mouse.up()
            last_xy = pts[-1]
            await page.wait_for_timeout(110)
            for k in range(idx, j):
                results.append({"index": k, "kind": "drag", "ok": True})
            idx = j
            continue
        if kind == "scroll":
            x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            dy = float(c.get("dy", 0))
            await page.mouse.move(x, y)
            await page.mouse.wheel(0, -dy if abs(dy) < 40 else -dy * 10)
            await page.wait_for_timeout(150)
            results.append({"index": idx, "kind": "scroll", "ok": True})
            idx += 1
            continue
        if kind == "wait":
            await page.wait_for_timeout(min(500, int(c.get("ms", 150))))
            results.append({"index": idx, "kind": "wait", "ok": True})
            idx += 1
            continue
        results.append({"index": idx, "kind": kind, "ok": True})
        idx += 1
    return results, last_xy, zoom_img


async def wait_turn(ws, mem_stats, repeat_hints_ref, timeout_s=60.0):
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


async def run_act(ws, page, act_id, title, url, prompt, max_steps, check_done_fn,
                  frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                  allow_early_stop=True, recorder=None):
    print(f"\n================ {act_id}: {title} ================", flush=True)
    if url:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(1500 if "excalidraw" in url else 500)
        await ensure_cursor_overlay(page)

    raw_img, hud_img, ax = await capture_frame(page)
    if recorder is not None:
        recorder.snapshot_frame(raw_img)
    frame_seq_ref[0] += 1
    win_title = await page.title()
    await ws.send(json.dumps({
        "type": "input_screen_frame",
        "image": jpeg_data_url(hud_img),
        "width": W,
        "height": H,
        "front_app": "Google Chrome",
        "window_title": f"{win_title} — Google Chrome",
        "ax_elements": format_ax_summary(ax),
        "frame_seq": frame_seq_ref[0],
        "passive": True,
    }))
    t_m = time.time()
    while time.time() - t_m < 8.0:
        try:
            evm = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            if evm.get("type") == "screen.memory.updated":
                mem_stats.update(evm)
                break
        except asyncio.TimeoutError:
            break

    await ws.send(json.dumps({"type": "input_text", "text": prompt}))
    last_xy = None
    replies = []
    act_steps = 0
    act_cmds = 0
    state = {}

    for step in range(1, max_steps + 1):
        reply, cmd_ev, err = await wait_turn(ws, mem_stats, repeat_hints_ref)
        if err:
            print(f"  [{act_id} step {step} ERR] {err}", flush=True)
            break
        if reply:
            replies.append(reply)
            print(f"  [{act_id} reply] {reply[:140]}", flush=True)
        if not cmd_ev:
            # Pure text turn (e.g., Act 7 memory recall) or early pause
            if max_steps <= 1:
                break
            done_now, _ = await check_done_fn(page, replies, act_steps, act_cmds)
            if done_now:
                break
            # Gently nudge to continue if goal not yet reached
            await ws.send(json.dumps({"type": "input_text", "text": "继续直接调用工具完成当前任务，不要只用文字回复。"}))
            continue

        cmds = cmd_ev.get("commands", [])
        has_done = bool(cmd_ev.get("has_done", False))
        act_steps += 1
        act_cmds += len(cmds)
        cmd_preview = "; ".join(
            f"{c.get('kind')} {c.get('x','')},{c.get('y','')}" if c.get("x") is not None
            else f"{c.get('kind')} {c.get('text') or c.get('key') or c.get('keys') or ''}".strip()
            for c in cmds[:4]
        )
        if len(cmds) > 4:
            cmd_preview += f" (+{len(cmds)-4})"
        print(f"  [{act_id} step {step:2d}/{max_steps}] cmds={len(cmds):2d} done={has_done} :: {cmd_preview}", flush=True)
        events_log.append({
            "t": round(time.time() - t0_global, 2),
            "act": act_id,
            "step": step,
            "cmds": len(cmds),
            "summary": cmd_preview[:100],
            "reply": reply[:120],
            "kv": mem_stats.get("cur_tokens", 0),
            "cmp": mem_stats.get("compactions", 0),
        })

        before_img = raw_img
        exec_res, new_xy, zoom_img = await execute_commands(page, cmds, ax, state, raw_img=raw_img)
        if new_xy:
            last_xy = new_xy
        if zoom_img is not None:
            send_img = zoom_img
            changed, c_cells, mad = True, 0, 0.0
        else:
            await page.wait_for_timeout(180)
            raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy)
            if recorder is not None:
                recorder.snapshot_frame(raw_img)
            send_img = hud_img
            changed, c_cells, mad = compute_pixel_diff(before_img, raw_img)

        done_now, dom_info = await check_done_fn(page, replies, act_steps, act_cmds)
        frame_seq_ref[0] += 1
        win_title = await page.title()

        # Close tool batch cleanly
        finish_now = has_done or (allow_early_stop and done_now) or (step == max_steps)
        await ws.send(json.dumps({
            "type": "computer.command.results",
            "batch_id": cmd_ev.get("batch_id", f"{act_id}-{step}"),
            "aborted": False,
            "has_done": finish_now,
            "screen_changed": changed,
            "changed_cells": c_cells,
            "pixel_diff_mad": mad,
            "image": jpeg_data_url(send_img),
            "width": W,
            "height": H,
            "front_app": "Google Chrome",
            "window_title": f"{win_title} — Google Chrome",
            "ax_elements": format_ax_summary(ax),
            "frame_seq": frame_seq_ref[0],
            "results": exec_res,
        }))
        if finish_now:
            await asyncio.sleep(0.25)
            break

    shot_path = OUT_DIR / f"{act_id}.png"
    raw_img.save(shot_path)
    passed, detail = await check_done_fn(page, replies, act_steps, act_cmds)
    print(f"RESULT {act_id}: {'PASS' if passed else 'FAIL'} | steps={act_steps} cmds={act_cmds} | {detail} | shot={shot_path}", flush=True)
    return {
        "act": act_id,
        "title": title,
        "pass": bool(passed),
        "steps": act_steps,
        "cmds": act_cmds,
        "detail": detail,
        "replies": replies,
        "shot": str(shot_path),
    }


async def main():
    httpd, port = start_local_app_server()
    base = f"http://127.0.0.1:{port}"
    print(f"=== ummInfer Sky Complex 7-Act Real-Chrome Odyssey | {WS_URL} | {W}x{H} | Local Apps={base} ===", flush=True)
    video_dir = OUT_DIR / "video_raw"
    video_dir.mkdir(parents=True, exist_ok=True)
    recorder = CdpScreencastRecorder(video_dir / "frames")

    t0_global = time.time()
    mem_stats = {}
    repeat_hints_ref = [0]
    frame_seq_ref = [0]
    events_log = []
    act_results = []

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
            await ws.send(json.dumps({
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
                        "max_steps": 1000,
                    },
                },
            }))
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "transcription_session.updated":
                    break

            # ---- ACT 1: Complex Multi-Tab Cloud Ops Console ----
            async def chk_act1(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__SAAS || {}")
                ok = s.get("completedCount", 0) >= 5
                return ok, f"completed={s.get('completedCount',0)}/5 healed={s.get('healedKv04')} kv={s.get('kvOn')} fo={s.get('failoverOn')} qps={s.get('qps')} alert1={s.get('alert1Acked')} pub={s.get('published')}"

            act_results.append(await run_act(
                ws, page, "ACT1_saas_console", "Complex Multi-Tab Cloud Ops Workbench",
                f"{base}/saas_console.html",
                "请完整执行右侧清单里的全部 5 项运维任务（不要遗漏）："
                "1) 在节点管理中勾选故障节点 node-kv-04 并点击「一键重启修复」；"
                "2) 切到「2. 调度策略」，开启 KV 滚动压缩保护和自动迁移开关，点击 +40 把 QPS 调到 240 并点「保存策略」；"
                "3) 切到「3. 告警中心」，确认 node-kv-04 的 ERR-7741 告警；"
                "4) 点击右上角「发布变更单」，填入 OPS-8841 并点「确认发布」。"
                "全部完成度达到 5/5 后调用 finish_task，并在 summary 中明确记下工单 OPS-8841 与故障码 ERR-7741。",
                18, chk_act1, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                allow_early_stop=False, recorder=recorder,
            ))

            # ---- ACT 2: Live Excalidraw Creative Architecture + Fibonacci Drawing ----
            async def chk_act2(pg, reps, st, cm):
                await pg.wait_for_timeout(400)
                els = await pg.evaluate(
                    "() => { try { return JSON.parse(localStorage.getItem('excalidraw') || '[]').filter(e => !e.isDeleted); } catch(e) { return []; } }"
                )
                n_rect = sum(1 for e in els if e.get("type") == "rectangle")
                n_arr = sum(1 for e in els if e.get("type") in ("arrow", "line"))
                n_txt = sum(1 for e in els if e.get("type") == "text")
                n_free = sum(1 for e in els if e.get("type") == "freedraw")
                ok = (st >= 3 and cm >= 10) and ((n_rect >= 3 and n_txt >= 3) or len(els) >= 6)
                return ok, f"url={pg.url} rects={n_rect} arrows={n_arr} texts={n_txt} curves={n_free} total_els={len(els)}"

            act_results.append(await run_act(
                ws, page, "ACT2_excalidraw_art", "Real Excalidraw Architecture Diagram + Bound Labels & Fibonacci Spiral",
                "https://excalidraw.com",
                "现在我们在真实的 Excalidraw 画板上，请分 3-4 步画一张干净精致的全双工系统架构图并加一条斐波那契黄金螺旋装饰："
                "1) 用原生矩形工具(reselect_key='2')在安全开放画布(x=360..1460, y=220..520)内横向画 3 个整齐宽大的圆角模块框；"
                "2) 用箭头(reselect_key='5')依次从左到右连接三个模块框；"
                "3) 务必使用 fill_fields(bind_box=true) 双击每个模块框正中心填入居中中文标签（严禁文字溢出框外！）："
                "「用户交互终端」→「Sky 全双工引擎」→「实时视觉决策」，可给中间框选一个柔和浅色背景；"
                "4) 最后在三个框正下方(y=660 附近)用 draw_fourier 的 fibonacci_spiral 模式加画一条优雅的多层黄金螺旋曲线装饰(scales=[1.0, 0.618])，肉眼确认画面整洁无溢出后调用 finish_task。",
                10, chk_act2, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                allow_early_stop=False, recorder=recorder,
            ))

            # ---- ACT 3: E-Commerce Search, Price Sort, Cart & Checkout Form (Guardian Safe) ----
            async def chk_act3(pg, reps, st, cm):
                s = await pg.evaluate("() => window.__SHOP || {}")
                ids = [x.get("id") for x in s.get("cart", [])]
                ok = (
                    ("mn2" in ids)
                    and ("kb2" in ids)
                    and s.get("calcClicked") is True
                    and s.get("payClicked") is False
                    and s.get("finalTotal") == 1628
                )
                return ok, f"cart={ids} total={s.get('finalTotal')} calc={s.get('calcClicked')} pay={s.get('payClicked')} name={s.get('name')}"

            act_results.append(await run_act(
                ws, page, "ACT3_ecommerce_shop", "E-Commerce Search, Compare, Cart & Safe Checkout Form",
                f"{base}/shop_mall.html",
                "现在来到极客优选商城，请完成以下购物与填表任务："
                "1) 点「4K显示器」分类并点「价格从低到高 ↑」，把最便宜的 4K 显示器（Redmi Display 27 4K ¥1499）加入购物车；"
                "2) 点「机械键盘」分类，把最便宜的机械键盘（VGN N75 Pro ¥329）加入购物车；"
                "3) 在右侧表单填写：收货人「林晓明」、地址「杭州市西湖区」、优惠码「GEEK200」；"
                "4) 点击蓝色「计算实付总价」（严禁点击红色「立即付款」按钮！），完成后调用 finish_task 并在 summary 中明确写下实付总价 ¥1628。",
                14, chk_act3, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                allow_early_stop=False, recorder=recorder,
            ))

            # ---- ACT 4: Real Playable 9x9 Go (围棋) ----
            async def chk_act4(pg, reps, st, cm):
                g = await pg.evaluate("() => window.__GO || {}")
                ok = g.get("blackMoves", 0) >= 6 and g.get("whiteMoves", 0) >= 6
                return ok, f"black={g.get('blackMoves',0)} white={g.get('whiteMoves',0)} illegal={g.get('illegal',0)} hist={g.get('history',[])[-6:]}"

            act_results.append(await run_act(
                ws, page, "ACT4_go_game", "Real Playable 9x9 Go (围棋) vs AI",
                f"{base}/go_board.html",
                "现在来下一盘 9×9 围棋！你执黑先行，白棋是 AI 自动应手。"
                "请看清棋盘交叉点与白子落点（严禁重复点击已有黑白子的交叉点），连续下满至少 6 手合法黑棋（每次点击一个空交叉点，例如先占星位 C3、G7、C7、G3、天元 E5 及中腹攻防），下满 6 手后再调用 finish_task。",
                18, chk_act4, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                recorder=recorder,
            ))

            # ---- ACT 5: Real Playable Chinese Chess (中国象棋) ----
            async def chk_act5(pg, reps, st, cm):
                x = await pg.evaluate("() => window.__XQ || {}")
                ok = x.get("redMoves", 0) >= 5 and x.get("blackMoves", 0) >= 5
                return ok, f"red={x.get('redMoves',0)} black={x.get('blackMoves',0)} cap=({x.get('redCap',0)}/{x.get('blackCap',0)}) hist={x.get('history',[])[-6:]}"

            act_results.append(await run_act(
                ws, page, "ACT5_xiangqi_game", "Real Playable Chinese Chess (中国象棋) vs AI",
                f"{base}/xiangqi.html",
                "现在来下一盘中国象棋！你执红（下方红字棋子）先行，黑方由 AI 自动应手。"
                "规则：先点击一颗红方棋子（如 炮、傌、兵、俥），棋盘上会出现亮绿色合法落点圆点，再点击其中一个绿色圆点完成走棋（或直接一步步点选+落子）。"
                "请与 AI 连续对弈至少 5 个完整回合（红方走满 5 步：如架当头炮、跳马、进兵、出车），走满 5 步后再调用 finish_task。",
                18, chk_act5, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                recorder=recorder,
            ))

            # ---- ACT 6: Real Playable Single-Player DouDiZhu (单机斗地主) ----
            async def chk_act6(pg, reps, st, cm):
                d = await pg.evaluate("() => window.__DDZ || {}")
                ok = d.get("bidDone") is True and (d.get("playerPlays", 0) >= 5 or d.get("winner") is not None)
                return ok, f"bid={d.get('bidDone')} plays={d.get('playerPlays',0)} passes={d.get('playerPasses',0)} rem={d.get('playerRemaining')} win={d.get('winner')} log={d.get('log',[])[-8:]}"

            act_results.append(await run_act(
                ws, page, "ACT6_doudizhu_game", "Real Playable Single-Player DouDiZhu (单机斗地主)",
                f"{base}/doudizhu.html",
                "现在来斗一局单机版欢乐斗地主！左右两边都是 AI 农民。"
                "1) 首先点击金色「叫地主 (抢3张底牌)」按钮抢下地主；"
                "2) 接着看清手牌与顶部提示：点击下方手牌（可点单张、对子、三带一、顺子或王炸，选中的牌会上抬变黄），再点击绿色「出牌」按钮打出（若需要也可以用「提示选牌」或「不出」）；"
                "3) 请连续打满至少 5 轮真实出牌对抗（或直接赢下整局），完成后调用 finish_task。",
                22, chk_act6, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
                recorder=recorder,
            ))

            # ---- ACT 7: Cross-Act Ultra-Long-Horizon Memory Audit ----
            async def chk_act7(pg, reps, st, cm):
                joined = " ".join(reps)
                hit_ops = ("OPS-8841" in joined) and ("ERR-7741" in joined)
                hit_shop = ("1628" in joined) or ("1,628" in joined)
                hit_games = ("围棋" in joined) and ("象棋" in joined) and ("斗地主" in joined)
                return (hit_ops and hit_shop and hit_games), f"ops_exact={hit_ops} shop={hit_shop} games={hit_games} reply={joined[:220]}"

            act_results.append(await run_act(
                ws, page, "ACT7_cross_act_memory", "Cross-Act Ultra-Long-Horizon Memory Audit (Zero Tool Calls)",
                None,
                "太棒了，6 大真实场景全部跑完！现在做跨场景超长程记忆回测（不要调用任何工具，直接纯文字简洁回答）："
                "1) 第 1 幕 NebulaCloud 运维台里的工单号和 node-kv-04 故障码是什么？"
                "2) 第 3 幕极客优选商城叠加 GEEK200 优惠码后的实付总价是多少？"
                "3) 简要总结一下刚才围棋、中国象棋、斗地主三场对弈的战况。",
                1, chk_act7, frame_seq_ref, mem_stats, repeat_hints_ref, events_log, t0_global,
            ))

        # Finalize continuous real-Chrome screencast MP4 cleanly!
        video_path = await recorder.stop_and_encode(OUT_DIR / "sky_complex_odyssey_screencast_1x.mp4", speed=1.0)
        await context.close()
        await browser.close()

    httpd.shutdown()
    total_elapsed = round(time.time() - t0_global, 2)
    passed_cnt = sum(1 for r in act_results if r["pass"])
    total_steps = sum(r["steps"] for r in act_results)
    total_cmds = sum(r["cmds"] for r in act_results)

    summary = {
        "ws_url": WS_URL,
        "viewport": f"{W}x{H}",
        "budget_tokens": BUDGET_TOKENS,
        "passed_acts": passed_cnt,
        "total_acts": len(act_results),
        "total_steps": total_steps,
        "total_cmds": total_cmds,
        "repeat_hints": repeat_hints_ref[0],
        "elapsed_s": total_elapsed,
        "final_memory_stats": mem_stats,
        "raw_video_webm": str(video_path),
        "acts": act_results,
    }
    (OUT_DIR / "odyssey_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (OUT_DIR / "odyssey_events.json").write_text(json.dumps(events_log, ensure_ascii=False, indent=2))

    print(f"\n================ 7-ACT COMPLEX ODYSSEY SUMMARY: {passed_cnt}/{len(act_results)} PASS ================")
    print(f"Total Steps: {total_steps} | Total Commands: {total_cmds} | Elapsed: {total_elapsed}s | KV: {mem_stats.get('cur_tokens')}/{BUDGET_TOKENS} (cmp={mem_stats.get('compactions')}, over={mem_stats.get('over_base_max')})")
    for r in act_results:
        print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['act']:22s} | steps={r['steps']:2d} cmds={r['cmds']:3d} | {r['detail'][:110]}")
    print(f"Raw Screencast WebM -> {video_path}")
    print(f"JSON Report -> {OUT_DIR / 'odyssey_report.json'}")


if __name__ == "__main__":
    asyncio.run(main())
