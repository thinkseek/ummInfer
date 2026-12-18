#!/usr/bin/env python3
"""Sub-1px Coarse-to-Fine Foveated Tracking Benchmark (Real Chrome, Zero DOM AX).

Evaluates pixel-exact visual grounding across 25 randomized non-grid micro-targets
on a 1722x966 HTML5 <canvas> (ZERO DOM/AX shortcuts — 100% pure pixels):
  1) Baseline: Single-Pass Full-Screen Click
  2) Foveated Track: Coarse zoom_region (8x/24x vernier ruler) -> Sub-1px Click

Saves verified JSON telemetry + sample zoomed vernier crops + before/after visual
proof into OUT_DIR for honest visual auditing.
"""
import asyncio
import base64
import io
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vernier_zoom import render_zoom_crop

WS_URL = os.environ.get(
    "SKY_WS_URL",
    "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
)
W = int(os.environ.get("SKY_W", "1722"))
H = int(os.environ.get("SKY_H", "966"))
N_TRIALS = int(os.environ.get("SKY_TRACK_TRIALS", "25"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_TRACK_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/sub1px_track",
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(sz=13):
    for p in ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_SM = load_font(13)


def draw_full_hud(img: Image.Image) -> Image.Image:
    out = img.copy().convert("RGBA")
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x in range(200, W, 200):
        d.line([(x, 0), (x, H)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(x - 18, 2), (x + 22, 18)], fill=(0, 0, 0, 150))
        d.text((x - 14, 2), str(x), fill=(120, 240, 255, 225), font=FONT_SM)
    for y in range(200, H, 200):
        d.line([(0, y), (W, y)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(2, y - 9), (38, y + 9)], fill=(0, 0, 0, 150))
        d.text((4, y - 8), str(y), fill=(120, 240, 255, 225), font=FONT_SM)
    return Image.alpha_composite(out, ov).convert("RGB")


def jpeg_url(img: Image.Image, q=84) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


TARGET_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Sub-1px Precision Target Canvas</title>
<style>html,body{margin:0;padding:0;overflow:hidden;background:#0b1220;}canvas{display:block;}</style>
</head><body>
<canvas id="c"></canvas>
<script>
const cv = document.getElementById('c');
const ctx = cv.getContext('2d');
function renderScene(W, H, tx, ty, decoys, label) {
  cv.width = W; cv.height = H;
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, W, H);
  // Subtle background noise dots (non-aligned)
  ctx.fillStyle = 'rgba(148,163,184,0.10)';
  for (let gx = 45; gx < W; gx += 90) {
    for (let gy = 45; gy < H; gy += 90) {
      ctx.fillRect(gx, gy, 2, 2);
    }
  }
  // Draw decoy dots (amber/purple)
  for (const dc of decoys) {
    ctx.strokeStyle = dc.col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(dc.x, dc.y, 14, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = dc.col;
    ctx.fillRect(dc.x - 1, dc.y - 1, 3, 3);
  }
  // Draw TRUE green micro-target centered at EXACT integer pixel (tx, ty)!
  // Outer ring + 4 open crosshair spokes + exact 1px bright center pixel!
  ctx.strokeStyle = '#22c55e';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(tx + 0.5, ty + 0.5, 16, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = '#86efac';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(tx - 10 + 0.5, ty + 0.5); ctx.lineTo(tx - 3 + 0.5, ty + 0.5);
  ctx.moveTo(tx + 4 + 0.5, ty + 0.5); ctx.lineTo(tx + 11 + 0.5, ty + 0.5);
  ctx.moveTo(tx + 0.5, ty - 10 + 0.5); ctx.lineTo(tx + 0.5, ty - 3 + 0.5);
  ctx.moveTo(tx + 0.5, ty + 4 + 0.5); ctx.lineTo(tx + 0.5, ty + 11 + 0.5);
  ctx.stroke();
  // Exact 1px white-hot center pixel (tx, ty)
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(tx, ty, 1, 1);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 18px system-ui';
  ctx.fillText(label, 24, 34);
}
window.renderScene = renderScene;
</script></body></html>"""


async def wait_turn(ws, timeout_s=45.0):
    txt = []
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
            txt.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "computer.commands":
            cmd_ev = ev
        elif et == "response.completed":
            return "".join(txt).strip(), cmd_ev, None
        elif et == "error":
            return "".join(txt).strip(), cmd_ev, ev.get("message", "err")
    return "".join(txt).strip(), cmd_ev, "timeout"


async def open_ws():
    ws = await websockets.connect(
        WS_URL, max_size=32 * 1024 * 1024, ping_interval=None, proxy=None, compression=None
    )
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": 512,
            "computer_use": {
                "enabled": True,
                "screen_width": W,
                "screen_height": H,
                "budget_tokens": 16384,
                "max_steps": 500,
            },
        },
    }))
    while True:
        ev = json.loads(await ws.recv())
        if ev.get("type") == "transcription_session.updated":
            break
    return ws


async def send_frame(ws, img: Image.Image, seq: int):
    await ws.send(json.dumps({
        "type": "input_screen_frame",
        "image": jpeg_url(img),
        "width": W,
        "height": H,
        "front_app": "Google Chrome",
        "window_title": "Sub-1px Precision Target Canvas — Google Chrome",
        "ax_elements": "",
        "frame_seq": seq,
        "passive": False,
    }))
    t0 = time.time()
    while time.time() - t0 < 5.0:
        try:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
            if ev.get("type") == "screen.memory.updated":
                break
        except asyncio.TimeoutError:
            break


async def run_trial_mode(page, ws, trial_idx, tx, ty, decoys, mode, seq_ref):
    # Render exact scene on real Chrome <canvas>
    await page.evaluate(
        "([W,H,tx,ty,dc,lbl]) => window.renderScene(W,H,tx,ty,dc,lbl)",
        [W, H, tx, ty, decoys, f"TRIAL {trial_idx + 1}/{N_TRIALS} · {mode.upper()}"],
    )
    raw_bytes = await page.screenshot(type="png")
    raw_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    hud_img = draw_full_hud(raw_img)

    seq_ref[0] += 1
    await send_frame(ws, hud_img, seq_ref[0])

    t0 = time.time()
    if mode == "single_pass":
        prompt = "直接用 click(x, y) 点击画布上绿色圆环十字准星正中心的那个白色 1px 点（不要先缩放，直接一次点击）。"
        max_steps = 2
    else:
        prompt = (
            "请用高精度的粗到细追踪方法（误差要求 <= 1px）点击画布上绿色圆环十字准星正中心的白色 1px 中心点："
            "1) 先调用 zoom_region(x, y, radius=84) 放大目标区域；"
            "2) 如果放大后仍需更细，可再调用一次 zoom_region(x, y, radius=24) 进入 28x 微距网格；"
            "3) 看清标尺上的精确整数全屏坐标 (x, y) 后调用 click(x, y) 精准命中白色 1px 中心点！"
        )
        max_steps = 5

    await ws.send(json.dumps({"type": "input_text", "text": prompt}))
    zoom_calls = []
    click_xy = None
    sample_zoom_img = None

    for step in range(1, max_steps + 1):
        _, cmd_ev, err = await wait_turn(ws)
        if err or not cmd_ev:
            break
        cmds = cmd_ev.get("commands", [])
        res_list = []
        send_img = hud_img
        did_click = False
        for i, c in enumerate(cmds):
            k = c.get("kind", "")
            if k == "zoom_region":
                zx, zy = float(c.get("x", W / 2)), float(c.get("y", H / 2))
                zr = float(c.get("radius", 84.0))
                z_img, z_meta, z_out = render_zoom_crop(raw_img, zx, zy, radius=zr)
                zoom_calls.append({"x": zx, "y": zy, "radius": zr, "mag": z_meta["mag"],
                                   "err_px": round(math.hypot(zx - tx, zy - ty), 2)})
                send_img = z_img
                sample_zoom_img = z_img
                res_list.append({"index": i, "kind": "zoom_region", "ok": True, "output": z_out})
            elif k in ("click", "double_click"):
                cx, cy = float(c.get("x", 0)), float(c.get("y", 0))
                click_xy = (cx, cy)
                did_click = True
                res_list.append({"index": i, "kind": k, "ok": True})
            else:
                res_list.append({"index": i, "kind": k, "ok": True})

        seq_ref[0] += 1
        finish_now = did_click or bool(cmd_ev.get("has_done")) or (step == max_steps)
        await ws.send(json.dumps({
            "type": "computer.command.results",
            "batch_id": cmd_ev.get("batch_id", f"{mode}-{trial_idx}-{step}"),
            "aborted": False,
            "has_done": finish_now,
            "screen_changed": did_click,
            "image": jpeg_url(send_img),
            "width": W,
            "height": H,
            "front_app": "Google Chrome",
            "window_title": "Sub-1px Precision Target Canvas — Google Chrome",
            "ax_elements": "",
            "frame_seq": seq_ref[0],
            "results": res_list,
        }))
        if finish_now:
            await asyncio.sleep(0.12)
            break

    elapsed_ms = round((time.time() - t0) * 1000.0, 1)
    if click_xy is not None:
        dx = click_xy[0] - tx
        dy = click_xy[1] - ty
        err_px = round(math.hypot(dx, dy), 3)
    else:
        dx, dy, err_px = 999.0, 999.0, 999.0

    if trial_idx < 3 and sample_zoom_img is not None:
        sample_zoom_img.save(OUT_DIR / f"sample_zoom_t{trial_idx + 1}.png")
    if trial_idx == 0 and mode == "foveated_track":
        raw_img.save(OUT_DIR / "sample_fullscreen_t1.png")

    return {
        "trial": trial_idx + 1,
        "true_xy": [tx, ty],
        "pred_xy": [round(click_xy[0], 2), round(click_xy[1], 2)] if click_xy else None,
        "dx": round(dx, 2),
        "dy": round(dy, 2),
        "err_px": err_px,
        "zooms": zoom_calls,
        "elapsed_ms": elapsed_ms,
    }


async def main():
    rng = random.Random(20261218)
    targets = []
    for _ in range(N_TRIALS):
        # Strictly non-grid arbitrary integer screen pixels!
        tx = rng.randint(160, W - 160)
        ty = rng.randint(130, H - 130)
        if tx % 10 == 0:
            tx += rng.choice([1, 2, 3, 7, 8, 9])
        if ty % 10 == 0:
            ty += rng.choice([1, 2, 3, 7, 8, 9])
        decoys = []
        for col in ("#f59e0b", "#a855f7"):
            while True:
                dx = rng.randint(160, W - 160)
                dy = rng.randint(130, H - 130)
                if math.hypot(dx - tx, dy - ty) > 180:
                    decoys.append({"x": dx, "y": dy, "col": col})
                    break
        targets.append((tx, ty, decoys))

    print(f"=== Sub-1px Coarse-to-Fine Tracking Benchmark | {N_TRIALS} Random Non-Grid Targets | {W}x{H} ===", flush=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(viewport={"width": W, "height": H})
        page = await context.new_page()
        await page.set_content(TARGET_HTML)

        results = {}
        for mode in ("single_pass", "foveated_track"):
            print(f"\n--- Running mode: {mode} ---", flush=True)
            ws = await open_ws()
            seq_ref = [0]
            rows = []
            for idx, (tx, ty, decoys) in enumerate(targets):
                r = await run_trial_mode(page, ws, idx, tx, ty, decoys, mode, seq_ref)
                rows.append(r)
                z_str = " -> ".join(f"z({z['mag']}x,err={z['err_px']})" for z in r["zooms"])
                print(f"  [{mode:14s} #{idx + 1:02d}] true=({tx:4d},{ty:3d}) pred={r['pred_xy']} err={r['err_px']:5.2f}px | {r['elapsed_ms']:6.0f}ms | {z_str}", flush=True)
            await ws.close()
            valid = [r["err_px"] for r in rows if r["err_px"] < 500]
            mae = round(statistics.mean(valid), 3) if valid else 999.0
            med = round(statistics.median(valid), 3) if valid else 999.0
            le1 = sum(1 for e in valid if e <= 1.0)
            le2 = sum(1 for e in valid if e <= 2.0)
            results[mode] = {
                "n": len(rows),
                "mae_px": mae,
                "median_px": med,
                "max_px": round(max(valid), 3) if valid else 999.0,
                "within_1px": le1,
                "within_1px_pct": round(100.0 * le1 / max(1, len(valid)), 1),
                "within_2px": le2,
                "within_2px_pct": round(100.0 * le2 / max(1, len(valid)), 1),
                "median_ms": round(statistics.median([r["elapsed_ms"] for r in rows]), 1),
                "trials": rows,
            }
            print(f"SUMMARY {mode}: MAE={mae:.3f}px | Median={med:.3f}px | <=1px: {le1}/{len(valid)} ({results[mode]['within_1px_pct']}%) | <=2px: {le2}/{len(valid)}", flush=True)

        await browser.close()

    out_json = OUT_DIR / "sub1px_track_report.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved report -> {out_json}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
