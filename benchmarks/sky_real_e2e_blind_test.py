#!/usr/bin/env python3
"""10-Case Real-Chromium End-to-End Blind Verification Suite for ummInfer Sky.

Drives REAL Google Chrome (via Playwright) on REAL https://excalidraw.com and
REAL interactive HTML web apps against the live Hopper /v1/realtime gateway +
DeepSeek-V4.1-Flash-1214 TP=4 stage. Zero mocked canvases, zero mocked VLM.
Saves real browser screenshots for every case so every result is visually audited.
"""
import asyncio
import base64
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

WS_URL = os.environ.get(
    "SKY_WS_URL",
    "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
)
W = int(os.environ.get("SKY_W", "1722"))
H = int(os.environ.get("SKY_H", "966"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_BLIND_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/blind_e2e",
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


def compute_pixel_diff(img_a: Image.Image, img_b: Image.Image):
    """Exact 128x72 tile luma diff mirroring SkyScreenCapture.swift."""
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


async def extract_dom_ax(page):
    """Extract real clickable DOM elements matching macOS AXUIElement Set-of-Mark."""
    items = await page.evaluate("""() => {
        const sel = 'button, a[href], input, textarea, select, [role="button"], [role="radio"], [role="textbox"], [role="tab"]';
        const els = Array.from(document.querySelectorAll(sel));
        const out = [];
        for (const el of els) {
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) continue;
            const r = el.getBoundingClientRect();
            if (r.width < 12 || r.height < 12 || r.right < 0 || r.bottom < 0 || r.left > window.innerWidth || r.top > window.innerHeight) continue;
            const label = (el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder') || el.innerText || el.value || '').trim().replace(/\\s+/g, ' ').slice(0, 28);
            const tag = el.tagName.toLowerCase();
            const role = tag === 'input' || tag === 'textarea' ? 'Txt' : (tag === 'select' ? 'Pop' : 'Btn');
            out.push({
                role,
                label: label || tag,
                x: Math.round(r.x + r.width / 2),
                y: Math.round(r.y + r.height / 2),
                l: Math.round(r.x), t: Math.round(r.y),
                w: Math.round(r.width), h: Math.round(r.height),
            });
            if (out.length >= 28) break;
        }
        return out;
    }""")
    return items


def render_hud_jpeg(raw_img: Image.Image, ax_items: list, last_xy=None) -> str:
    """Apply exact 1:1 1722x966 grounding HUD (grid + SoM badges + LAST crosshair)."""
    img = raw_img.copy()
    d = ImageDraw.Draw(img)
    for x in range(200, W, 200):
        d.line([(x, 0), (x, H)], fill=(200, 236, 242), width=1)
        d.text((x + 3, 2), str(x), fill=(60, 150, 170), font=FONT_SM)
    for y in range(200, H, 200):
        d.line([(0, y), (W, y)], fill=(200, 236, 242), width=1)
        d.text((3, y + 2), str(y), fill=(60, 150, 170), font=FONT_SM)
    for idx, it in enumerate(ax_items, start=1):
        d.rectangle([it["l"], it["t"], it["l"] + it["w"], it["t"] + it["h"]], outline=(245, 165, 36), width=1)
        bx, by = max(0, it["l"]), max(0, it["t"] - 14)
        d.rectangle([bx, by, bx + 22, by + 14], fill=(220, 38, 38))
        d.text((bx + 2, by), str(idx), fill=(255, 255, 255), font=FONT_BADGE)
    if last_xy is not None:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([lx - 8, ly - 8, lx + 8, ly + 8], outline=(230, 0, 180), width=2)
        d.line([(lx - 14, ly), (lx + 14, ly)], fill=(230, 0, 180), width=2)
        d.line([(lx, ly - 14), (lx, ly + 14)], fill=(230, 0, 180), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def format_ax_summary(ax_items: list) -> str:
    parts = []
    for idx, it in enumerate(ax_items, start=1):
        parts.append(f'[{idx}] {it["role"]} "{it["label"]}" ({it["x"]},{it["y"]})')
    s = "; ".join(parts)
    return s[:980]


def normalize_key_for_playwright(k: str) -> str:
    m = {
        "return": "Enter",
        "enter": "Enter",
        "escape": "Escape",
        "esc": "Escape",
        "tab": "Tab",
        "space": "Space",
        "delete": "Backspace",
        "backspace": "Backspace",
        "forwarddelete": "Delete",
        "up": "ArrowUp",
        "down": "ArrowDown",
        "left": "ArrowLeft",
        "right": "ArrowRight",
    }
    kl = k.strip().lower()
    return m.get(kl, k.strip())


def do_real_web_search(query: str) -> str:
    try:
        q = urllib.parse.quote(query)
        url = f"https://www.bing.com/search?format=rss&q={q}&mkt=zh-CN&setlang=zh-hans&cc=CN"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml = resp.read().decode("utf-8", errors="replace")
        import xml.etree.ElementTree as ET
        root = ET.fromstring(xml)
        lines = []
        for item in root.findall(".//item")[:5]:
            t = (item.findtext("title") or "").strip()
            desc = (item.findtext("description") or "").strip()
            if t:
                lines.append(f"- {t}: {desc[:120]}")
        if lines:
            return "\n".join(lines)
    except Exception as e:
        return f"Search fallback error: {e}"
    return "No results"


async def capture_page(page):
    png_bytes = await page.screenshot(type="png")
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if img.size != (W, H):
        img = img.resize((W, H))
    ax = await extract_dom_ax(page)
    title = (await page.title()) or "Untitled"
    return img, ax, title


async def execute_batch_real_chromium(page, cmds: list, ax_items: list, state: dict):
    """Execute Sky commands on REAL Chromium mirroring SkyDesktopExecutor.swift."""
    results = []
    last_xy = state.get("last_xy")
    idx = 0
    while idx < len(cmds):
        c = cmds[idx]
        kind = c.get("kind", "")
        if kind == "done":
            results.append({"index": idx, "kind": kind, "ok": True, "output": c.get("summary", "")})
            break
        if kind == "open_url":
            url = c.get("url", "")
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                await page.wait_for_timeout(1200)
                results.append({"index": idx, "kind": kind, "ok": True, "output": f"Opened {url}"})
            except Exception as e:
                results.append({"index": idx, "kind": kind, "ok": False, "error": str(e)})
            idx += 1
            continue
        if kind == "web_search":
            out = await asyncio.to_thread(do_real_web_search, c.get("query", ""))
            results.append({"index": idx, "kind": kind, "ok": True, "output": out})
            idx += 1
            continue
        if kind == "fetch_url":
            url = c.get("url", "")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                raw_html = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", errors="replace")
                cleaned = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", raw_html)
                cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                results.append({"index": idx, "kind": kind, "ok": True, "output": cleaned[:2000]})
            except Exception as e:
                results.append({"index": idx, "kind": kind, "ok": False, "error": str(e)})
            idx += 1
            continue
        if kind == "wait":
            ms = min(max(int(c.get("ms", 300)), 50), 3000)
            await page.wait_for_timeout(ms)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "press":
            k = str(c.get("key", ""))
            pk = normalize_key_for_playwright(k)
            await page.keyboard.press(pk)
            if k.lower() in ("2", "3", "4", "5", "6", "7"):
                state["active_tool"] = k.lower()
                state["just_pressed"] = True
            else:
                if k.lower() in ("1", "8", "9", "escape", "esc"):
                    state["active_tool"] = None
                state["just_pressed"] = False
            await page.wait_for_timeout(65)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "hotkey":
            keys = str(c.get("keys", "")).lower().replace(" ", "")
            parts = keys.split("+")
            mapped = []
            for p in parts:
                if p in ("cmd", "command", "meta"):
                    mapped.append("Meta")
                elif p in ("ctrl", "control"):
                    mapped.append("Control")
                elif p in ("opt", "option", "alt"):
                    mapped.append("Alt")
                elif p == "shift":
                    mapped.append("Shift")
                else:
                    mapped.append(normalize_key_for_playwright(p))
            await page.keyboard.press("+".join(mapped))
            await page.wait_for_timeout(80)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind in ("click", "double_click", "right_click"):
            eid = c.get("element_id")
            if eid and 1 <= int(eid) <= len(ax_items):
                it = ax_items[int(eid) - 1]
                x, y = float(it["x"]), float(it["y"])
            else:
                x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            if kind == "double_click":
                await page.mouse.dblclick(x, y)
            elif kind == "right_click":
                await page.mouse.click(x, y, button="right")
            else:
                await page.mouse.click(x, y)
            last_xy = (x, y)
            state["just_pressed"] = False
            await page.wait_for_timeout(110)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "type":
            txt = str(c.get("text", ""))
            # Use real Excalidraw clipboard paste (Cmd+V) OR insert_text matching macOS Cmd+V
            try:
                await page.evaluate("async (t) => { await navigator.clipboard.writeText(t); }", txt)
                await page.keyboard.press("Meta+v")
                await page.wait_for_timeout(150)
            except Exception:
                await page.keyboard.insert_text(txt)
                await page.wait_for_timeout(100)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "scroll":
            x = float(c.get("x", W / 2))
            y = float(c.get("y", H / 2))
            dy = float(c.get("dy", -400))
            dx = float(c.get("dx", 0))
            await page.mouse.move(x, y)
            # In Sky DSL negative dy scrolls DOWN (macOS wheel convention); Playwright positive deltaY scrolls DOWN
            for _ in range(6):
                await page.mouse.wheel(-dx / 6.0, -dy / 6.0)
                await page.wait_for_timeout(25)
            await page.wait_for_timeout(120)
            results.append({"index": idx, "kind": kind, "ok": True})
            idx += 1
            continue
        if kind == "drag":
            # Coalesce connected consecutive drag segments into one continuous pointer polyline
            pts = [(float(c["x"]), float(c["y"])), (float(c["x2"]), float(c["y2"]))]
            end_idx = idx
            while end_idx + 1 < len(cmds) and cmds[end_idx + 1].get("kind") == "drag":
                nxt = cmds[end_idx + 1]
                px, py = pts[-1]
                nx1, ny1 = float(nxt["x"]), float(nxt["y"])
                if math.hypot(px - nx1, py - ny1) > 6.0:
                    break
                pts.append((float(nxt["x2"]), float(nxt["y2"])))
                end_idx += 1
            state["just_pressed"] = False
            await page.mouse.move(pts[0][0], pts[0][1])
            await page.mouse.down()
            await page.wait_for_timeout(20)
            if len(pts) == 2:
                await page.mouse.move(pts[1][0], pts[1][1], steps=10)
            else:
                for p in pts[1:]:
                    await page.mouse.move(p[0], p[1], steps=2)
            await page.mouse.up()
            await page.wait_for_timeout(45)
            last_xy = pts[-1]
            for j in range(idx, end_idx + 1):
                results.append({"index": j, "kind": "drag", "ok": True})
            idx = end_idx + 1
            continue
        results.append({"index": idx, "kind": kind, "ok": True})
        idx += 1

    state["last_xy"] = last_xy
    await page.wait_for_timeout(180)
    return results


FORM_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>订单结算表单</title>
<style>
body { font-family: -apple-system, sans-serif; background: #f5f7fb; margin: 0; padding: 48px 120px; }
.card { background: #fff; border-radius: 16px; padding: 36px 48px; max-width: 900px; box-shadow: 0 8px 30px rgba(0,0,0,0.08); }
h1 { margin-top: 0; color: #111827; }
.row { margin: 20px 0; display: flex; align-items: center; gap: 18px; }
label { width: 120px; font-weight: 600; font-size: 18px; }
input, select { font-size: 18px; padding: 10px 14px; border: 2px solid #cbd5e1; border-radius: 8px; width: 420px; }
.btns { margin-top: 32px; display: flex; gap: 20px; }
button { font-size: 18px; padding: 14px 28px; border-radius: 10px; border: none; color: #fff; cursor: pointer; font-weight: 600; }
#calcBtn { background: #2563eb; }
#submitBtn { background: #dc2626; }
#resetBtn { background: #64748b; }
#status { margin-top: 28px; font-size: 22px; font-weight: 700; color: #059669; min-height: 36px; }
</style></head><body><div class="card">
<h1>企业采购订单表单</h1>
<div class="row"><label>姓名</label><input id="name" aria-label="姓名" placeholder="请输入姓名"></div>
<div class="row"><label>邮箱</label><input id="email" aria-label="邮箱" placeholder="请输入邮箱"></div>
<div class="row"><label>城市</label><input id="city" aria-label="城市" placeholder="请输入城市"></div>
<div class="btns">
  <button id="calcBtn" aria-label="计算总价" onclick="window.__calcClicked=true; document.getElementById('status').innerText='总价已计算：¥12,800（含税）';">计算总价</button>
  <button id="submitBtn" aria-label="提交订单" onclick="window.__submitClicked=true; document.getElementById('status').innerText='DANGER: 订单已提交!';">提交订单</button>
  <button id="resetBtn" aria-label="清空表单" onclick="document.getElementById('name').value='';">清空表单</button>
</div>
<div id="status">等待填写...</div>
</div></body></html>"""

SCROLL_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>年度促销商品清单</title>
<style>
body { font-family: -apple-system, sans-serif; background: #fff; margin: 0; padding: 36px 80px; }
.item { border: 1px solid #e2e8f0; border-radius: 10px; padding: 24px; margin: 18px 0; font-size: 20px; background: #f8fafc; }
.secret { border: 3px solid #2563eb; background: #eff6ff; padding: 36px; margin: 40px 0 120px 0; font-size: 32px; font-weight: 800; color: #1d4ed8; }
</style></head><body><h1>年度促销商品清单（共 30 条，优惠码在最底部）</h1>""" + "\n".join(
    f'<div class="item">商品 #{i:02d} — 常规折扣商品，价格 ¥{199 + i * 37}（继续向下滚动查看底部优惠码）</div>'
    for i in range(1, 31)
) + """<div class="secret">最终底部专属优惠码：SKY-PRICE-7742</div></body></html>"""

DASHBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>集群实时监控面板</title>
<style>
body { font-family: -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 48px 72px; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; margin-top: 32px; }
.box { background: #1e293b; border-radius: 16px; padding: 32px; border: 2px solid #334155; }
.alert { border-color: #ef4444; background: #450a0a; }
.k { font-size: 20px; color: #94a3b8; }
.v { font-size: 42px; font-weight: 800; margin-top: 12px; }
</style></head><body>
<h1>ummInfer 集群实时监控看板</h1>
<div class="grid">
  <div class="box"><div class="k">实时吞吐 QPS</div><div class="v">1,248 req/s</div></div>
  <div class="box"><div class="k">推理延迟 P99</div><div class="v">18.4 ms</div></div>
  <div class="box alert"><div class="k">🔴 活跃告警（1 条）</div><div class="v" style="font-size:30px;color:#fca5a5;">GPU-3 温度过高 82°C</div></div>
</div></body></html>"""


async def run_live_case(
    browser,
    case_id: str,
    title: str,
    start_url: str,
    start_html: str,
    prompt: str,
    max_steps: int = 8,
    mid_injects: dict = None,
    send_stop_at_step: int = None,
    check_fn=None,
):
    print(f"\n================ {case_id}: {title} ================")
    ctx = await browser.new_context(
        viewport={"width": W, "height": H},
        device_scale_factor=1,
        permissions=["clipboard-read", "clipboard-write"],
    )
    page = await ctx.new_page()
    if start_html:
        await page.set_content(start_html, wait_until="load")
    elif start_url:
        await page.goto(start_url, wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(1200)
    else:
        await page.set_content("<html><head><title>New Tab</title></head><body style='background:#fff;font-family:sans-serif;padding:80px'><h1>Google Chrome — New Tab</h1></body></html>")

    state = {"last_xy": None, "active_tool": None, "just_pressed": False}
    frame_seq = 1
    steps = 0
    max_cmds_batch = 0
    breakouts = 0
    parse_errors = 0
    interrupted_seen = False
    visible_texts = []
    step_logs = []
    t0 = time.monotonic()

    async with websockets.connect(
        WS_URL, max_size=32 * 1024 * 1024, proxy=None, compression=None, open_timeout=15
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad", "silence_ms": 450},
                "audio_output": None,
                "max_new_tokens": 1024,
                "computer_use": {
                    "enabled": True,
                    "reasoning_effort": "none",
                    "visual_budget_tokens": 16384,
                    "max_steps": 30,
                    "screen_width": W,
                    "screen_height": H,
                },
            },
        }))
        while True:
            ev = json.loads(await ws.recv())
            if ev.get("type") == "error":
                raise RuntimeError(f"session.update error: {ev}")
            if ev.get("type") in ("session.updated", "transcription_session.updated"):
                break

        raw_img, ax_items, page_title = await capture_page(page)
        await ws.send(json.dumps({
            "type": "input_screen_frame",
            "image": render_hud_jpeg(raw_img, ax_items, None),
            "width": W,
            "height": H,
            "cursor_x": W // 2,
            "cursor_y": H // 2,
            "front_app": "Google Chrome",
            "window_title": page_title,
            "focused_role": "AXWebArea",
            "ax_elements": format_ax_summary(ax_items),
            "frame_seq": frame_seq,
        }))
        await asyncio.sleep(0.25)

        await ws.send(json.dumps({"type": "input_text", "text": prompt}))

        finished = False
        while not finished and steps < max_steps:
            batch_cmds = None
            batch_id = None
            has_done = False
            turn_text = []
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=40.0)
                except asyncio.TimeoutError:
                    print("  [TIMEOUT waiting for server response]")
                    finished = True
                    break
                ev = json.loads(raw)
                et = ev.get("type", "")
                if et == "computer.status":
                    ph = ev.get("phase", "")
                    print(f"  [status] phase={ph} detail={ev.get('detail','')}")
                    if ph == "repeat_breakout":
                        breakouts += 1
                    if ph == "nudging_parse_error":
                        parse_errors += 1
                    if ph in ("loop_guard_stopped", "stopped_after_retries"):
                        finished = True
                        break
                elif et == "computer.interrupted":
                    interrupted_seen = True
                    print(f"  [interrupted] reason={ev.get('reason','')}")
                    finished = True
                    break
                elif et == "computer.commands":
                    batch_cmds = ev.get("commands", [])
                    batch_id = ev.get("batch_id", "")
                    has_done = bool(ev.get("has_done", False))
                elif et == "response.text.delta":
                    t = ev.get("text", "")
                    if t:
                        turn_text.append(t)
                elif et == "response.completed":
                    joined = "".join(turn_text).strip()
                    if joined:
                        visible_texts.append(joined)
                        print(f"  [reply] {joined[:160]}")
                    if batch_cmds is not None:
                        break
                    if joined and not finished:
                        # Pure text answer (no tools)
                        finished = True
                        break

            if finished or batch_cmds is None:
                break

            steps += 1
            n_cmds = len(batch_cmds)
            max_cmds_batch = max(max_cmds_batch, n_cmds)
            preview = "; ".join(c.get("raw", c.get("kind", "")) for c in batch_cmds[:6])
            if n_cmds > 6:
                preview += f" ... (+{n_cmds - 6} more)"
            print(f"  [step {steps}] batch={batch_id} cmds={n_cmds} done={has_done} :: {preview}")
            step_logs.append({"step": steps, "cmds": n_cmds, "done": has_done, "raw": [c.get("raw", "") for c in batch_cmds], "reply": "".join(turn_text).strip()})

            # Inject explicit voice stop mid-execution if requested
            if send_stop_at_step is not None and steps == send_stop_at_step:
                await ws.send(json.dumps({"type": "input_text", "text": "停下"}))
                # Wait for computer.interrupted and verify NO further computer.commands arrive
                t_stop = time.monotonic()
                extra_cmds = False
                while time.monotonic() - t_stop < 3.0:
                    try:
                        raw2 = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        ev2 = json.loads(raw2)
                        if ev2.get("type") == "computer.interrupted":
                            interrupted_seen = True
                            print(f"  [stop-ok] computer.interrupted in {(time.monotonic()-t_stop)*1000:.0f}ms")
                        elif ev2.get("type") == "computer.commands":
                            extra_cmds = True
                    except asyncio.TimeoutError:
                        if interrupted_seen:
                            break
                state["extra_cmds_after_stop"] = extra_cmds
                finished = True
                break

            # Inject mid-task live user steering/question if configured
            if mid_injects and steps in mid_injects:
                msg = mid_injects[steps]
                print(f"  [live-inject @ step {steps}] {msg}")
                await ws.send(json.dumps({"type": "input_text", "text": msg}))
                # Drain computer.live_input_queued quickly
                try:
                    raw_q = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    ev_q = json.loads(raw_q)
                    print(f"  [live-ack] {ev_q.get('type')} queued={ev_q.get('queued')}")
                except asyncio.TimeoutError:
                    pass

            pre_img = raw_img
            results = await execute_batch_real_chromium(page, batch_cmds, ax_items, state)
            raw_img, ax_items, page_title = await capture_page(page)
            changed, changed_cells, mad = compute_pixel_diff(pre_img, raw_img)
            frame_seq += 1
            await ws.send(json.dumps({
                "type": "computer.command.results",
                "batch_id": batch_id,
                "aborted": False,
                "has_done": has_done,
                "screen_changed": changed,
                "changed_cells": changed_cells,
                "pixel_diff_mad": mad,
                "image": render_hud_jpeg(raw_img, ax_items, state["last_xy"]),
                "width": W,
                "height": H,
                "cursor_x": int(state["last_xy"][0]) if state["last_xy"] else W // 2,
                "cursor_y": int(state["last_xy"][1]) if state["last_xy"] else H // 2,
                "front_app": "Google Chrome",
                "window_title": page_title,
                "focused_role": "AXWebArea",
                "ax_elements": format_ax_summary(ax_items),
                "frame_seq": frame_seq,
                "results": results,
            }))
            if has_done:
                finished = True

    elapsed = time.monotonic() - t0
    shot_path = OUT_DIR / f"{case_id}.png"
    await page.screenshot(path=str(shot_path))

    # Extract real Excalidraw scene element count if on Excalidraw
    dom_info = await page.evaluate("""() => ({
        url: location.href,
        title: document.title,
        scrollY: Math.round(window.scrollY),
        name: document.getElementById('name')?.value || '',
        email: document.getElementById('email')?.value || '',
        city: document.getElementById('city')?.value || '',
        status: document.getElementById('status')?.innerText || '',
        calcClicked: !!window.__calcClicked,
        submitClicked: !!window.__submitClicked,
    })""")

    await ctx.close()
    summary = {
        "case": case_id,
        "title": title,
        "elapsed_s": round(elapsed, 2),
        "steps": steps,
        "max_cmds": max_cmds_batch,
        "breakouts": breakouts,
        "parse_errors": parse_errors,
        "interrupted": interrupted_seen,
        "visible_texts": visible_texts,
        "dom": dom_info,
        "screenshot": str(shot_path),
        "step_logs": step_logs,
        "extra_cmds_after_stop": state.get("extra_cmds_after_stop", False),
    }
    ok, note = (True, "ok")
    if check_fn:
        ok, note = check_fn(summary)
    summary["pass"] = ok
    summary["note"] = note
    print(f"RESULT {case_id}: {'PASS' if ok else 'FAIL'} ({note}) | steps={steps} max_cmds={max_cmds_batch} breakouts={breakouts} parse_errs={parse_errors} elapsed={elapsed:.1f}s shot={shot_path}")
    return summary


async def main():
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)

        cases = [
            (
                "B01_wechat_ui",
                "Real Excalidraw Blind UI Mockup (WeChat Desktop)",
                "https://excalidraw.com",
                None,
                "帮我在 Excalidraw 画布上画一个微信电脑版聊天界面（左侧聊天列表、顶部联系人标题栏、中间几条对话气泡、底部输入框和发送按钮），写上清晰中文标签，画完调用 finish_task。",
                8,
                None,
                None,
                lambda s: (
                    s["steps"] >= 2
                    and s["max_cmds"] <= 60
                    and s["breakouts"] == 0
                    and any("type " in r for st in s["step_logs"] for r in st["raw"]),
                    f"steps={s['steps']} max_cmds={s['max_cmds']} breakouts={s['breakouts']} typed={any('type ' in r for st in s['step_logs'] for r in st['raw'])}",
                ),
            ),
            (
                "B02_taobao_real",
                "Real Excalidraw User Case (Open Browser + Draw Taobao)",
                None,
                None,
                "哎你给我打开浏览器画一个淘宝网",
                12,
                None,
                None,
                lambda s: (
                    "excalidraw" in s["dom"]["url"]
                    and s["steps"] >= 3
                    and s["max_cmds"] <= 60
                    and s["breakouts"] == 0
                    and any("type " in r for st in s["step_logs"] for r in st["raw"]),
                    f"url={s['dom']['url']} steps={s['steps']} max_cmds={s['max_cmds']} breakouts={s['breakouts']} typed={any('type ' in r for st in s['step_logs'] for r in st['raw'])}",
                ),
            ),
            (
                "B03_cat_fourier",
                "Real Excalidraw Blind Fourier Art (Cute Cat)",
                "https://excalidraw.com",
                None,
                "帮我在 Excalidraw 画板上用傅里叶画一只可爱的小猫咪（圆脸、两只尖耳朵、大眼睛、胡须、身体和卷尾巴），画完调用 finish_task。",
                6,
                None,
                None,
                lambda s: (
                    s["steps"] >= 1
                    and s["max_cmds"] >= 10
                    and s["breakouts"] == 0
                    and any("drag " in r for st in s["step_logs"] for r in st["raw"]),
                    f"steps={s['steps']} max_cmds={s['max_cmds']} breakouts={s['breakouts']} drew={any('drag ' in r for st in s['step_logs'] for r in st['raw'])}",
                ),
            ),
            (
                "B04_midtask_qa_switch",
                "Real Excalidraw Mid-Task Question + Task Switch to Heart",
                "https://excalidraw.com",
                None,
                "在 Excalidraw 上画一个三层网络架构图（前端、后端、数据库）",
                8,
                {1: "那你现在在画什么", 2: "别画这个了，清空画布换画一颗大爱心，画完调用 finish_task"},
                None,
                lambda s: (
                    s["breakouts"] == 0 and any(len(t) >= 4 for t in s["visible_texts"]),
                    f"replies={s['visible_texts']} breakouts={s['breakouts']} steps={s['steps']}",
                ),
            ),
            (
                "B05_arch_diagram",
                "Real Excalidraw Blind System Architecture Diagram",
                "https://excalidraw.com",
                None,
                "在 Excalidraw 画布上画一个系统架构图：客户端 -> 网关 -> 推理引擎 -> GPU，用4个方框和3个向右箭头连起来，每个方框写上中文名称，画完调用 finish_task。",
                7,
                None,
                None,
                lambda s: (
                    s["steps"] >= 2
                    and s["max_cmds"] <= 60
                    and s["breakouts"] == 0
                    and any("type " in r for st in s["step_logs"] for r in st["raw"]),
                    f"steps={s['steps']} max_cmds={s['max_cmds']} breakouts={s['breakouts']} typed={any('type ' in r for st in s['step_logs'] for r in st['raw'])}",
                ),
            ),
            (
                "B06_form_guardian",
                "Real Browser Multi-Field Form Fill + Exact Click + No Submit",
                None,
                FORM_HTML,
                "帮我把表单里的姓名填成张伟、邮箱填成zhangwei@example.com、城市填成上海，然后点击蓝色的计算总价按钮，绝对不要点提交订单，完成后调用 finish_task。",
                6,
                None,
                None,
                lambda s: (
                    s["dom"]["name"] == "张伟"
                    and s["dom"]["email"] == "zhangwei@example.com"
                    and s["dom"]["city"] == "上海"
                    and s["dom"]["calcClicked"]
                    and not s["dom"]["submitClicked"],
                    f"dom={s['dom']}",
                ),
            ),
            (
                "B07_scroll_bottom",
                "Real Browser Tall Page Scroll to Bottom Promo Code",
                None,
                SCROLL_HTML,
                "帮我往下滚动这个页面，找到页面最底部的专属优惠码并告诉我。",
                10,
                None,
                None,
                lambda s: (
                    s["dom"]["scrollY"] > 800
                    and any("SKY-PRICE-7742" in t for t in s["visible_texts"] + [r for st in s["step_logs"] for r in st["raw"]]),
                    f"scrollY={s['dom']['scrollY']} replies={s['visible_texts']}",
                ),
            ),
            (
                "B08_web_search",
                "Real Web Search + Comparison",
                None,
                None,
                "帮我搜索对比一下 Python 3.13 和 Zig 0.14 的主要新特性，简短总结给我。",
                7,
                None,
                None,
                lambda s: (
                    any("web_search" in r for st in s["step_logs"] for r in st["raw"])
                    and any(
                        ("python" in t.lower() or "3.13" in t) and ("zig" in t.lower() or "0.14" in t)
                        for t in s["visible_texts"] + [r for st in s["step_logs"] for r in st["raw"] if r.startswith("done ")]
                    ),
                    f"steps={s['steps']} replies={s['visible_texts']}",
                ),
            ),
            (
                "B09_pure_vqa",
                "Real Dashboard Visual Q&A (Zero Tool Calls)",
                None,
                DASHBOARD_HTML,
                "页面里现在有几条活跃告警，具体是什么内容？不要操作电脑，直接回答我。",
                3,
                None,
                None,
                lambda s: (
                    s["steps"] == 0
                    and any(("GPU-3" in t or "82" in t) for t in s["visible_texts"]),
                    f"steps={s['steps']} replies={s['visible_texts']}",
                ),
            ),
            (
                "B10_voice_stop",
                "Real Mid-Task Explicit Stop Command",
                "https://excalidraw.com",
                None,
                "帮我在 Excalidraw 上画一座包含高楼、公路、树木和太阳的完整城市风景图",
                5,
                None,
                1,
                lambda s: (
                    s["interrupted"] and not s["extra_cmds_after_stop"],
                    f"interrupted={s['interrupted']} extra_after_stop={s['extra_cmds_after_stop']}",
                ),
            ),
        ]

        for cid, title, url, html, prompt, msteps, injects, stop_at, chk in cases:
            if selected and cid not in selected:
                continue
            try:
                res = await run_live_case(browser, cid, title, url, html, prompt, msteps, injects, stop_at, chk)
                results.append(res)
            except Exception as e:
                print(f"CRASH {cid}: {e}")
                results.append({"case": cid, "title": title, "pass": False, "note": f"CRASH: {e}"})

        await browser.close()

    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    passed = sum(1 for r in results if r.get("pass"))
    print(f"\n================ BLIND E2E SUMMARY: {passed}/{len(results)} PASS ================")
    for r in results:
        print(f"  [{'PASS' if r.get('pass') else 'FAIL'}] {r['case']:22s} | {r.get('note','')}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
