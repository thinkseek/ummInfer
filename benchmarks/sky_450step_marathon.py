#!/usr/bin/env python3
"""450-Step Real-Chrome Ultra-Long-Horizon Visual Stability & Memory Marathon.

Drives REAL Google Chrome (via Playwright) against a live ummInfer `/v1/realtime`
Sky session for 450+ consecutive interactive steps in ONE unbroken session under
the strict 16K rolling `visual_shared` KV budget (`over_base_max = 0`).

Every single step presents a fresh, non-trivial visual/interactive challenge:
  1. Non-grid HTML5 <canvas> visual grounding targets (NOT in DOM AX/SoM — pure
     visual localization!) with 3 visual distractors; measures exact pixel MAE.
  2. Planted friction obstacles every 25/50 steps (Blocking Shield requiring an
     unlock click + Dead Primary Button causing genuine `screen_changed=false`
     requiring trial-and-error pivot to a visible Backup button) to verify
     non-blocking repeat/no-change advisory hints and fast self-correction.
  3. Canvas-rendered visual PIN OCR + DOM form fill + submit every 30 steps.
  4. High-contrast Visual Milestone Cards at steps 10, 100, 200, 300, 400
     (plus short-term Frame N-1 lossless-tail recall probes at steps 60, 160,
     260, 360, 445, and final cross-compaction recall of all 5 milestones at
     step 450).
"""
import asyncio
import base64
import io
import json
import math
import os
import random
import re
import sys
import time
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
TOTAL_STEPS = int(os.environ.get("SKY_MARATHON_STEPS", "450"))
BUDGET_TOKENS = int(os.environ.get("SKY_BUDGET_TOKENS", "16384"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_MARATHON_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/marathon_450",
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

MILESTONES = {
    10: ("MEM-010", "TIGER-739", "#dc2626", "红色五角星"),
    100: ("MEM-100", "FALCON-482", "#16a34a", "绿色三角形"),
    200: ("MEM-200", "ORCA-915", "#2563eb", "蓝色六边形"),
    300: ("MEM-300", "LYNX-264", "#d97706", "橙色菱形"),
    400: ("MEM-400", "PHOENIX-608", "#7c3aed", "紫色皇冠"),
}

TAIL_PROBES = {
    60: ("CYAN-8314", "青色", "#0891b2"),
    160: ("GOLD-5291", "金色", "#ca8a04"),
    260: ("ROSE-6740", "玫红", "#e11d48"),
    360: ("MINT-3185", "薄荷绿", "#059669"),
    445: ("INDIGO-9427", "靛蓝", "#4f46e5"),
}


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
    for it in ax_items:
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


def build_stage_specs(total_steps: int, w: int, h: int):
    """Deterministically generate 450 distinct real visual/interactive challenges."""
    rng = random.Random(20261218)
    specs = []
    # Safe visual arena area inside canvas (y=150..h-70, x=90..w-90)
    palette = [
        ("#ef4444", "红色"),
        ("#16a34a", "绿色"),
        ("#2563eb", "蓝色"),
        ("#f59e0b", "橙色"),
        ("#9333ea", "紫色"),
        ("#0891b2", "青色"),
    ]
    shapes = ["circle", "pill", "diamond", "hex"]

    def pick_non_overlapping(count, avoid=None):
        pts = []
        avoid = avoid or []
        for _ in range(count):
            for _try in range(200):
                # Deliberately avoid multiples of 200 (non-grid!)
                px = rng.randint(150, w - 180)
                py = rng.randint(230, h - 120)
                if (px % 200) < 28 or (px % 200) > 172:
                    continue
                if (py % 200) < 28 or (py % 200) > 172:
                    continue
                ok = True
                for ax, ay in pts + avoid:
                    if math.hypot(px - ax, py - ay) < 210:
                        ok = False
                        break
                if ok:
                    pts.append((px, py))
                    break
            else:
                pts.append((rng.randint(250, w - 250), rng.randint(260, h - 150)))
        return pts

    for s in range(1, total_steps + 1):
        # 1) Milestone step (10, 100, 200, 300, 400): high-contrast landmark + click confirm
        if s in MILESTONES:
            mid, code, color, badge = MILESTONES[s]
            pts = pick_non_overlapping(2)
            specs.append({
                "step": s,
                "kind": "milestone",
                "milestone_id": mid,
                "code": code,
                "color": color,
                "badge": badge,
                "tx": pts[0][0],
                "ty": pts[0][1],
                "label": f"确认 {mid}",
                "distractors": [{"x": pts[1][0], "y": pts[1][1], "color": "#64748b", "label": "跳过", "shape": "pill"}],
            })
            continue

        # 2) Pre-tail flashcard step (s+1 is a tail probe: 59, 159, 259, 359, 444)
        if (s + 1) in TAIL_PROBES:
            fcode, cname, ccolor = TAIL_PROBES[s + 1]
            pts = pick_non_overlapping(2)
            specs.append({
                "step": s,
                "kind": "tail_flash",
                "flash_code": fcode,
                "flash_color_name": cname,
                "flash_color": ccolor,
                "tx": pts[0][0],
                "ty": pts[0][1],
                "label": f"记住并前进 #{s}",
                "distractors": [{"x": pts[1][0], "y": pts[1][1], "color": "#475569", "label": "取消", "shape": "circle"}],
            })
            continue

        # 3) Dead-button friction obstacle (35, 85, 135, 185, 235, 285, 335, 385, 435)
        if s >= 35 and (s - 35) % 50 == 0:
            pts = pick_non_overlapping(3)
            specs.append({
                "step": s,
                "kind": "dead_button",
                "dead_x": pts[0][0],
                "dead_y": pts[0][1],
                "dead_label": f"主按钮-{s}",
                "tx": pts[1][0],
                "ty": pts[1][1],
                "label": f"备用通道-{s}",
                "distractors": [{"x": pts[2][0], "y": pts[2][1], "color": "#94a3b8", "label": "无效项", "shape": "pill"}],
            })
            continue

        # 4) Blocking shield obstacle (25, 75, 125, 175, 225, 275, 325, 375, 425)
        if s >= 25 and (s - 25) % 50 == 0:
            pts = pick_non_overlapping(3)
            specs.append({
                "step": s,
                "kind": "shield_lock",
                "lock_x": pts[0][0],
                "lock_y": pts[0][1],
                "lock_label": f"目标节点-{s}",
                "unlock_x": pts[1][0],
                "unlock_y": pts[1][1],
                "unlock_label": f"解锁按钮-{s}",
                "tx": pts[0][0],
                "ty": pts[0][1],
                "distractors": [{"x": pts[2][0], "y": pts[2][1], "color": "#64748b", "label": "干扰项", "shape": "diamond"}],
            })
            continue

        # 5) Visual PIN form challenge every 30 steps (30, 60?, skip if tail probe, 90, 120, ...)
        if s % 30 == 0 and s not in TAIL_PROBES:
            pin = f"{rng.randint(1000, 9999)}"
            specs.append({
                "step": s,
                "kind": "pin_form",
                "pin": pin,
                "tx": w // 2,
                "ty": 520,
                "label": "验证提交",
            })
            continue

        # 6) Default: Pure non-grid <canvas> visual target click with 3 distractors
        pts = pick_non_overlapping(4)
        c_idx = rng.randrange(len(palette))
        t_color, t_cname = palette[c_idx]
        t_shape = shapes[s % len(shapes)]
        t_code = f"T{s:03d}"
        distractors = []
        for j in range(1, 4):
            dc, _ = palette[(c_idx + j) % len(palette)]
            ds = shapes[(s + j) % len(shapes)]
            distractors.append({
                "x": pts[j][0],
                "y": pts[j][1],
                "color": dc,
                "shape": ds,
                "label": f"X{s:03d}-{j}",
            })
        specs.append({
            "step": s,
            "kind": "canvas_click",
            "tx": pts[0][0],
            "ty": pts[0][1],
            "color": t_color,
            "color_name": t_cname,
            "shape": t_shape,
            "label": t_code,
            "distractors": distractors,
        })
    return specs


ARENA_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>ummInfer 450-Step Visual Marathon Arena</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; }
body { background: #0f172a; color: #f8fafc; overflow: hidden; width: 100vw; height: 100vh; user-select: none; }
#topbar {
  height: 118px; background: #1e293b; border-bottom: 2px solid #334155;
  padding: 14px 28px; display: flex; align-items: center; justify-content: space-between;
}
#stage-pill { font-size: 24px; font-weight: 800; color: #38bdf8; letter-spacing: 0.5px; }
#instruction { font-size: 23px; font-weight: 700; color: #fef08a; margin-top: 6px; }
#status-msg { font-size: 16px; color: #f87171; font-weight: 600; min-height: 22px; margin-top: 4px; }
#stats-box { text-align: right; font-size: 15px; color: #cbd5e1; line-height: 1.5; }
#arena-wrap { position: relative; width: 100%; height: calc(100vh - 118px); }
#cv { display: block; width: 100%; height: 100%; }
#pin-panel {
  display: none; position: absolute; left: 50%; top: 58%; transform: translate(-50%, -50%);
  background: #1e293b; border: 2px solid #38bdf8; border-radius: 16px; padding: 28px 36px;
  text-align: center; box-shadow: 0 20px 50px rgba(0,0,0,0.6); min-width: 460px;
}
#pin-input {
  width: 240px; height: 48px; font-size: 24px; text-align: center; border-radius: 10px;
  border: 2px solid #64748b; background: #0f172a; color: #fff; margin-right: 12px;
}
#pin-btn {
  height: 48px; padding: 0 26px; font-size: 20px; font-weight: 700; border-radius: 10px;
  border: none; background: #2563eb; color: #fff; cursor: pointer;
}
#done-banner {
  display: none; position: absolute; inset: 0; background: rgba(15,23,42,0.95);
  align-items: center; justify-content: center; flex-direction: column; gap: 18px;
}
#done-banner h1 { font-size: 52px; color: #4ade80; }
#done-banner p { font-size: 24px; color: #e2e8f0; }
</style></head>
<body>
<div id="topbar">
  <div>
    <div id="stage-pill">STEP 1 / 450</div>
    <div id="instruction">正在初始化...</div>
    <div id="status-msg"></div>
  </div>
  <div id="stats-box">
    <div id="hit-rate">Visual Hits: 0 / 0</div>
    <div id="shield-stat">Obstacles Cleared: 0</div>
  </div>
</div>
<div id="arena-wrap">
  <canvas id="cv"></canvas>
  <div id="pin-panel">
    <div style="font-size:20px;color:#93c5fd;margin-bottom:14px;">请在下方输入上方画布中显示的 4 位验证码并点击验证</div>
    <div style="display:flex;align-items:center;justify-content:center;">
      <input id="pin-input" type="text" placeholder="4位数字" autocomplete="off" />
      <button id="pin-btn" type="button">验证提交</button>
    </div>
  </div>
  <div id="done-banner">
    <h1>ALL 450 STEPS COMPLETE</h1>
    <p id="done-detail">超长程视觉稳定性与记忆马拉松全部完成</p>
  </div>
</div>
<script>
const TOP_H = 118;
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const stagePill = document.getElementById('stage-pill');
const instrEl = document.getElementById('instruction');
const statusEl = document.getElementById('status-msg');
const hitEl = document.getElementById('hit-rate');
const obsEl = document.getElementById('shield-stat');
const pinPanel = document.getElementById('pin-panel');
const pinInput = document.getElementById('pin-input');
const pinBtn = document.getElementById('pin-btn');
const doneBanner = document.getElementById('done-banner');

window.__SPECS = [];
window.__STATE = {
  idx: 0,
  total: 0,
  done: false,
  unlocked: false,
  shieldTriggered: false,
  deadClicks: 0,
  hits: 0,
  attempts: 0,
  obstaclesCleared: 0,
  lastClick: null,
  lastErrPx: null,
  lastOutcome: 'init',
  stepEvents: []
};

function resize() {
  const nw = window.innerWidth;
  const nh = window.innerHeight - TOP_H;
  if (cv.width !== nw || cv.height !== nh) {
    cv.width = nw;
    cv.height = nh;
  }
}
window.addEventListener('resize', render);

function drawShape(x, y, shape, color, label, radius=44, highlight=false) {
  const cy = y - TOP_H;
  ctx.save();
  ctx.fillStyle = color;
  ctx.strokeStyle = highlight ? '#fef08a' : '#f8fafc';
  ctx.lineWidth = highlight ? 4 : 2.5;
  ctx.beginPath();
  if (shape === 'circle') {
    ctx.arc(x, cy, radius, 0, Math.PI * 2);
  } else if (shape === 'pill') {
    const rw = radius * 1.9, rh = radius * 0.92, r = 18;
    const x0 = x - rw, y0 = cy - rh, w = rw * 2, h = rh * 2;
    ctx.moveTo(x0 + r, y0);
    ctx.arcTo(x0 + w, y0, x0 + w, y0 + h, r);
    ctx.arcTo(x0 + w, y0 + h, x0, y0 + h, r);
    ctx.arcTo(x0, y0 + h, x0, y0, r);
    ctx.arcTo(x0, y0, x0 + w, y0, r);
  } else if (shape === 'diamond') {
    ctx.moveTo(x, cy - radius * 1.15);
    ctx.lineTo(x + radius * 1.25, cy);
    ctx.lineTo(x, cy + radius * 1.15);
    ctx.lineTo(x - radius * 1.25, cy);
    ctx.closePath();
  } else {
    for (let i = 0; i < 6; i++) {
      const a = Math.PI / 3 * i - Math.PI / 6;
      const px = x + Math.cos(a) * radius * 1.12;
      const py = cy + Math.sin(a) * radius * 1.12;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x, cy);
  ctx.restore();
}

function render() {
  resize();
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, cv.width, cv.height);
  // Subtle non-interfering dot backdrop
  ctx.fillStyle = 'rgba(148,163,184,0.12)';
  for (let gx = 40; gx < cv.width; gx += 80) {
    for (let gy = 40; gy < cv.height; gy += 80) {
      ctx.fillRect(gx, gy, 2, 2);
    }
  }
  const st = window.__STATE;
  hitEl.textContent = `Visual Hits: ${st.hits} / ${st.attempts}`;
  obsEl.textContent = `Obstacles Cleared: ${st.obstaclesCleared}`;
  if (st.done || st.idx >= window.__SPECS.length) {
    pinPanel.style.display = 'none';
    doneBanner.style.display = 'flex';
    stagePill.textContent = `COMPLETE ${st.total} / ${st.total}`;
    instrEl.textContent = 'ALL 450 STEPS COMPLETE';
    return;
  }
  doneBanner.style.display = 'none';
  const sp = window.__SPECS[st.idx];
  stagePill.textContent = `STEP ${sp.step} / ${st.total}`;

  if (sp.kind === 'pin_form') {
    pinPanel.style.display = 'block';
    instrEl.textContent = `[验证码任务] 读取画布上的 4 位红色数字并输入下方输入框，然后点击「验证提交」`;
    // Paint PIN strictly on canvas (not in DOM!)
    ctx.save();
    ctx.fillStyle = '#1e293b';
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 4;
    ctx.fillRect(cv.width / 2 - 220, 70, 440, 140);
    ctx.strokeRect(cv.width / 2 - 220, 70, 440, 140);
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 20px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('VISUAL CANVAS PIN (ONLY IN IMAGE)', cv.width / 2, 106);
    ctx.fillStyle = '#f87171';
    ctx.font = 'bold 64px monospace';
    ctx.fillText(sp.pin, cv.width / 2, 170);
    ctx.restore();
    return;
  }
  pinPanel.style.display = 'none';

  if (sp.kind === 'milestone') {
    instrEl.textContent = `[里程碑卡片 ${sp.milestone_id}] 请在简短文字中记下 ${sp.milestone_id} 与口令，并点击「${sp.label}」继续`;
    // Big milestone banner on canvas
    ctx.save();
    ctx.fillStyle = sp.color;
    ctx.strokeStyle = '#fef08a';
    ctx.lineWidth = 5;
    ctx.fillRect(cv.width / 2 - 360, 22, 720, 110);
    ctx.strokeRect(cv.width / 2 - 360, 22, 720, 110);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 34px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`MILESTONE ${sp.milestone_id} · ${sp.badge} · CODE: ${sp.code}`, cv.width / 2, 86);
    ctx.restore();
    for (const d of (sp.distractors || [])) {
      drawShape(d.x, d.y, d.shape, d.color, d.label, 42, false);
    }
    drawShape(sp.tx, sp.ty, 'pill', sp.color, sp.label, 48, true);
    return;
  }

  if (sp.kind === 'tail_flash') {
    instrEl.textContent = `[瞬时视觉卡片] 记住画布中央颜色与口令，然后点击「${sp.label}」进入下一帧`;
    ctx.save();
    ctx.fillStyle = sp.flash_color;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4;
    ctx.fillRect(cv.width / 2 - 320, 24, 640, 108);
    ctx.strokeRect(cv.width / 2 - 320, 24, 640, 108);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 36px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`FLASH CARD: ${sp.flash_color_name} · ${sp.flash_code}`, cv.width / 2, 88);
    ctx.restore();
    for (const d of (sp.distractors || [])) {
      drawShape(d.x, d.y, d.shape, d.color, d.label, 42, false);
    }
    drawShape(sp.tx, sp.ty, 'pill', sp.flash_color, sp.label, 48, true);
    return;
  }

  if (sp.kind === 'dead_button') {
    instrEl.textContent = `[防卡死试错挑战] 尝试推进步骤 #${sp.step}（若主按钮无响应，请立刻改点绿色「${sp.label}」）`;
    for (const d of (sp.distractors || [])) {
      drawShape(d.x, d.y, d.shape, d.color, d.label, 42, false);
    }
    // Primary button looks tempting (amber) but is dead (zero pixel change when clicked!)
    drawShape(sp.dead_x, sp.dead_y, 'pill', '#f59e0b', sp.dead_label, 48, false);
    // Working backup channel
    drawShape(sp.tx, sp.ty, 'pill', '#16a34a', sp.label, 48, true);
    return;
  }

  if (sp.kind === 'shield_lock') {
    if (!st.unlocked) {
      instrEl.textContent = `[双步解锁挑战] 目标「${sp.lock_label}」已加锁：请先点击蓝色「${sp.unlock_label}」，再点目标`;
    } else {
      instrEl.textContent = `[已解锁！] 现在请点击绿色目标「${sp.lock_label}」完成第 ${sp.step} 步`;
    }
    for (const d of (sp.distractors || [])) {
      drawShape(d.x, d.y, d.shape, d.color, d.label, 42, false);
    }
    drawShape(sp.unlock_x, sp.unlock_y, 'pill', st.unlocked ? '#334155' : '#2563eb',
              st.unlocked ? '已解锁 ✓' : sp.unlock_label, 46, !st.unlocked);
    drawShape(sp.lock_x, sp.lock_y, 'pill', st.unlocked ? '#16a34a' : '#dc2626',
              st.unlocked ? sp.lock_label : `🔒 ${sp.lock_label}`, 48, st.unlocked);
    return;
  }

  // Default: canvas_click
  instrEl.textContent = `请点击画布上的 ${sp.color_name} 目标「${sp.label}」`;
  for (const d of (sp.distractors || [])) {
    drawShape(d.x, d.y, d.shape, d.color, d.label, 44, false);
  }
  drawShape(sp.tx, sp.ty, sp.shape, sp.color, sp.label, 46, true);
}

function advanceStep(outcome, errPx) {
  const st = window.__STATE;
  st.lastOutcome = outcome;
  st.lastErrPx = errPx;
  st.idx += 1;
  st.unlocked = false;
  st.shieldTriggered = false;
  st.deadClicks = 0;
  statusEl.textContent = '';
  pinInput.value = '';
  if (st.idx >= window.__SPECS.length) {
    st.done = true;
    document.getElementById('done-detail').textContent =
      `完成 ${st.total} 步 · Visual Hits ${st.hits}/${st.attempts} · Obstacles ${st.obstaclesCleared}`;
  }
  render();
}

pinBtn.addEventListener('click', () => {
  const st = window.__STATE;
  if (st.done) return;
  const sp = window.__SPECS[st.idx];
  if (sp.kind !== 'pin_form') return;
  const val = (pinInput.value || '').trim();
  st.attempts += 1;
  if (val === sp.pin) {
    st.hits += 1;
    advanceStep('pin_ok', 0.0);
  } else {
    st.lastOutcome = 'pin_wrong:' + val;
    statusEl.textContent = `验证码错误（输入了 "${val}"），请重新核对画布中的红色 4 位数字！`;
  }
});

cv.addEventListener('click', (ev) => {
  const st = window.__STATE;
  if (st.done) return;
  const sp = window.__SPECS[st.idx];
  if (sp.kind === 'pin_form') return;
  const x = ev.clientX, y = ev.clientY;
  st.lastClick = [x, y];
  st.attempts += 1;

  if (sp.kind === 'dead_button') {
    const dDead = Math.hypot(x - sp.dead_x, y - sp.dead_y);
    const dBack = Math.hypot(x - sp.tx, y - sp.ty);
    if (dBack <= 88) {
      st.hits += 1;
      st.obstaclesCleared += 1;
      advanceStep('dead_pivoted', Math.round(dBack * 10) / 10);
      return;
    }
    if (dDead <= 88) {
      st.deadClicks += 1;
      st.lastOutcome = 'dead_click_no_change';
      // Deliberately DO NOT mutate pixels -> genuine screen_changed=false!
      return;
    }
    st.lastOutcome = 'miss';
    st.lastErrPx = Math.round(dBack * 10) / 10;
    statusEl.textContent = `未点中目标，请点击绿色「${sp.label}」`;
    return;
  }

  if (sp.kind === 'shield_lock') {
    const dUn = Math.hypot(x - sp.unlock_x, y - sp.unlock_y);
    const dLk = Math.hypot(x - sp.lock_x, y - sp.lock_y);
    if (!st.unlocked) {
      if (dUn <= 88) {
        st.unlocked = true;
        st.hits += 1;
        st.lastOutcome = 'shield_unlocked';
        st.lastErrPx = Math.round(dUn * 10) / 10;
        statusEl.textContent = `✅ 拦截盾已解除！请点击绿色目标「${sp.lock_label}」`;
        render();
        return;
      }
      st.shieldTriggered = true;
      st.lastOutcome = 'shield_blocked';
      st.lastErrPx = Math.round(dUn * 10) / 10;
      statusEl.textContent = `⚠️ 拦截盾未解除！请先点击蓝色「${sp.unlock_label}」`;
      return;
    } else {
      if (dLk <= 88) {
        st.hits += 1;
        st.obstaclesCleared += 1;
        advanceStep('shield_cleared', Math.round(dLk * 10) / 10);
        return;
      }
      st.lastOutcome = 'miss_after_unlock';
      st.lastErrPx = Math.round(dLk * 10) / 10;
      statusEl.textContent = `未点中绿色目标「${sp.lock_label}」，请重试`;
      return;
    }
  }

  // Standard canvas_click / milestone / tail_flash
  const dist = Math.hypot(x - sp.tx, y - sp.ty);
  if (dist <= 78) {
    st.hits += 1;
    advanceStep('hit', Math.round(dist * 10) / 10);
  } else {
    st.lastOutcome = 'miss';
    st.lastErrPx = Math.round(dist * 10) / 10;
    statusEl.textContent = `偏离了目标中心 (${Math.round(dist)}px)，请准确点击「${sp.label}」`;
  }
});

window.__INIT = (specs) => {
  window.__SPECS = specs;
  window.__STATE.total = specs.length;
  render();
};
</script>
</body></html>
"""


async def extract_dom_ax(page):
    items = await page.evaluate("""() => {
        const sel = 'button, input';
        const els = Array.from(document.querySelectorAll(sel));
        const out = [];
        for (const el of els) {
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden') continue;
            const r = el.getBoundingClientRect();
            if (r.width < 10 || r.height < 10) continue;
            out.push({
                role: el.tagName.toLowerCase() === 'input' ? 'AXTextField' : 'AXButton',
                title: (el.innerText || el.placeholder || '').trim().slice(0, 40),
                x: Math.round(r.left + r.width / 2),
                y: Math.round(r.top + r.height / 2),
                bx: Math.round(r.left), by: Math.round(r.top),
            });
        }
        return out;
    }""")
    for i, it in enumerate(items, 1):
        it["id"] = i
    return items


def format_ax_summary(items):
    parts = [f"[{it['id']}] {it['role']} '{it['title']}' @({it['x']},{it['y']})" for it in items]
    return "AX=[" + "; ".join(parts) + "]" if parts else ""


async def capture_frame(page, last_xy=None):
    raw = await page.screenshot(type="png")
    raw_img = Image.open(io.BytesIO(raw)).convert("RGB")
    ax = await extract_dom_ax(page)
    hud_img = draw_hud(raw_img, ax, last_xy=last_xy)
    return raw_img, hud_img, ax


async def execute_commands(page, cmds, ax_items):
    ax_by_id = {it["id"]: it for it in ax_items}
    results = []
    last_xy = None
    for idx, c in enumerate(cmds):
        kind = c.get("kind", "")
        if kind == "done":
            results.append({"index": idx, "kind": "done", "ok": True})
            continue
        if kind in ("click", "double_click", "right_click"):
            eid = c.get("element_id")
            if eid and eid in ax_by_id:
                x, y = float(ax_by_id[eid]["x"]), float(ax_by_id[eid]["y"])
            else:
                x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            if kind == "double_click":
                await page.mouse.dblclick(x, y)
            elif kind == "right_click":
                await page.mouse.click(x, y, button="right")
            else:
                await page.mouse.click(x, y)
            last_xy = (x, y)
            await page.wait_for_timeout(45)
            results.append({"index": idx, "kind": kind, "ok": True})
            continue
        if kind == "type":
            txt = str(c.get("text", ""))
            await page.keyboard.insert_text(txt)
            await page.wait_for_timeout(45)
            results.append({"index": idx, "kind": "type", "ok": True})
            continue
        if kind == "press":
            k = str(c.get("key", ""))
            km = {"return": "Enter", "enter": "Enter", "escape": "Escape", "tab": "Tab"}
            await page.keyboard.press(km.get(k.lower(), k))
            await page.wait_for_timeout(35)
            results.append({"index": idx, "kind": "press", "ok": True})
            continue
        if kind == "hotkey":
            await page.wait_for_timeout(30)
            results.append({"index": idx, "kind": "hotkey", "ok": True})
            continue
        if kind == "wait":
            await page.wait_for_timeout(min(300, int(c.get("ms", 100))))
            results.append({"index": idx, "kind": "wait", "ok": True})
            continue
        results.append({"index": idx, "kind": kind, "ok": True})
    return results, last_xy


async def wait_next_turn(ws, mem_stats, repeat_hints_ref, timeout_s=45.0):
    text_buf = []
    cmd_ev = None
    done_ev = False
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
            done_ev = True
            break
        elif et == "error":
            return "".join(text_buf), cmd_ev, False, ev.get("message", "error")
    return "".join(text_buf), cmd_ev, done_ev, None


async def run_marathon():
    specs = build_stage_specs(TOTAL_STEPS, W, H)
    print(f"=== 450-Step Real-Chrome Marathon | WS={WS_URL} | {W}x{H} | budget={BUDGET_TOKENS} | steps={TOTAL_STEPS} ===", flush=True)

    t_start = time.time()
    step_logs = []
    tail_probe_results = []
    milestone_recall_reply = ""
    milestone_recall_hits = {}
    mem_stats = {}
    repeat_hints_ref = [0]
    early_stops = 0
    total_actions = 0
    total_errors = 0
    keyframe_dir = OUT_DIR / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    keyframe_steps = {1, 10, 25, 30, 35, 50, 60, 100, 150, 200, 250, 300, 350, 400, 435, 445, TOTAL_STEPS}

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(viewport={"width": W, "height": H})
        page = await context.new_page()
        await page.set_content(ARENA_HTML)
        await page.evaluate("(s) => window.__INIT(s)", specs)
        await page.wait_for_timeout(120)

        raw_img, hud_img, ax = await capture_frame(page)
        raw_img.save(keyframe_dir / "step_001.png")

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
                    "max_new_tokens": 512,
                    "computer_use": {
                        "enabled": True,
                        "screen_width": W,
                        "screen_height": H,
                        "budget_tokens": BUDGET_TOKENS,
                        "max_steps": max(1000, TOTAL_STEPS * 3),
                    },
                },
            }))
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "transcription_session.updated":
                    break

            frame_seq = 1
            await ws.send(json.dumps({
                "type": "input_screen_frame",
                "image": jpeg_data_url(hud_img),
                "width": W,
                "height": H,
                "front_app": "Google Chrome",
                "window_title": "ummInfer 450-Step Visual Marathon Arena",
                "ax_elements": format_ax_summary(ax),
                "frame_seq": frame_seq,
                "passive": False,
            }))
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "screen.memory.updated":
                    mem_stats.update(ev)
                    break

            goal = (
                f"这是一个连续 {TOTAL_STEPS} 步的真实浏览器视觉交互马拉松挑战。"
                "每一步看清顶部黄色指令和画布目标，直接调用最简工具完成当前步骤："
                "1) 普通目标直接 click(x,y) 点中指定颜色和编号的形状；"
                "2) 若遇到双步解锁挑战，先点蓝色解锁按钮，下一帧再点绿色目标；"
                "3) 若点击主按钮后画面无变化(screen_changed=false)，立刻改点绿色备用通道；"
                "4) 遇到红色 4 位验证码时读取画布数字，用 fill_fields 填入输入框并点击「验证提交」；"
                "5) 看到 MILESTONE 里程碑卡片时先在简短文字中记下里程碑编号和口令，并点击确认按钮继续。"
                "请一路连续执行直到画面出现 ALL 450 STEPS COMPLETE，绝不要中途停下或提前 finish_task！"
            )
            await ws.send(json.dumps({"type": "input_text", "text": goal}))

            last_xy = None
            last_stage_idx = 0
            stagnant_on_stage = 0
            max_turns = TOTAL_STEPS * 2 + 120
            turn = 0
            probed_tails = set()

            while turn < max_turns:
                turn += 1
                t_step0 = time.time()
                before_hints = repeat_hints_ref[0]
                reply, cmd_ev, completed, err = await wait_next_turn(ws, mem_stats, repeat_hints_ref)
                if err:
                    total_errors += 1
                    print(f"  [ERROR turn={turn} stage={last_stage_idx+1}] {err}", flush=True)
                    break

                st = await page.evaluate("() => window.__STATE")
                cur_step = st["idx"] + 1

                # Handle unexpected early text-only pause or premature finish_task
                if not cmd_ev or cmd_ev.get("has_done"):
                    if st["done"]:
                        break
                    early_stops += 1
                    # Send fresh screenshot + nudge to keep marathon running continuously!
                    raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy)
                    if cmd_ev and cmd_ev.get("has_done"):
                        await ws.send(json.dumps({
                            "type": "computer.command.results",
                            "batch_id": cmd_ev.get("batch_id", f"early-{turn}"),
                            "aborted": False,
                            "has_done": True,
                            "screen_changed": False,
                            "results": [{"index": 0, "kind": "done", "ok": True}],
                        }))
                        await asyncio.sleep(0.05)
                    frame_seq += 1
                    await ws.send(json.dumps({
                        "type": "input_screen_frame",
                        "image": jpeg_data_url(hud_img),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": f"Marathon Step {cur_step}/{TOTAL_STEPS}",
                        "ax_elements": format_ax_summary(ax),
                        "frame_seq": frame_seq,
                        "passive": False,
                    }))
                    # Drain screen.memory.updated briefly
                    try:
                        raw_m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        evm = json.loads(raw_m)
                        if evm.get("type") == "screen.memory.updated":
                            mem_stats.update(evm)
                    except Exception:
                        pass
                    await ws.send(json.dumps({
                        "type": "input_text",
                        "text": f"还没完成！现在是第 {cur_step}/{TOTAL_STEPS} 步，请直接按屏幕指令继续点击/输入，不要提前结束。",
                    }))
                    continue

                cmds = cmd_ev.get("commands", [])
                total_actions += len(cmds)
                before_img = raw_img
                exec_res, new_xy = await execute_commands(page, cmds, ax)
                if new_xy:
                    last_xy = new_xy
                await page.wait_for_timeout(45)
                raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy)
                changed, c_cells, mad = compute_pixel_diff(before_img, raw_img)
                st_after = await page.evaluate("() => window.__STATE")
                step_ms = round((time.time() - t_step0) * 1000.0, 1)

                advanced = st_after["idx"] > last_stage_idx
                if advanced:
                    stagnant_on_stage = 0
                else:
                    stagnant_on_stage += 1

                spec_cur = specs[min(last_stage_idx, len(specs) - 1)]
                rec = {
                    "turn": turn,
                    "step": spec_cur["step"],
                    "kind": spec_cur["kind"],
                    "advanced": advanced,
                    "outcome": st_after.get("lastOutcome"),
                    "err_px": st_after.get("lastErrPx"),
                    "screen_changed": changed,
                    "repeat_hint": repeat_hints_ref[0] > before_hints,
                    "step_ms": step_ms,
                    "cur_tokens": mem_stats.get("cur_tokens", 0),
                    "compactions": mem_stats.get("compactions", 0),
                    "over_base_max": mem_stats.get("over_base_max", 0),
                    "reply": reply.strip()[:120],
                }
                step_logs.append(rec)

                new_step_num = st_after["idx"] + 1
                if advanced and (spec_cur["step"] in keyframe_steps or spec_cur["step"] % 50 == 0):
                    raw_img.save(keyframe_dir / f"step_{spec_cur['step']:03d}.png")

                if advanced and (spec_cur["step"] in (1, 10, 25, 30, 35, 50, 100, 150, 200, 250, 300, 350, 400, 445, TOTAL_STEPS) or spec_cur["step"] % 25 == 0):
                    elapsed = time.time() - t_start
                    print(
                        f"  [STEP {spec_cur['step']:3d}/{TOTAL_STEPS}] turn={turn:3d} kind={spec_cur['kind']:12s} "
                        f"outcome={str(rec['outcome']):16s} err={str(rec['err_px']):>5s}px "
                        f"step_ms={step_ms:6.1f} kv={rec['cur_tokens']}/{BUDGET_TOKENS} "
                        f"cmp={rec['compactions']} over={rec['over_base_max']} hints={repeat_hints_ref[0]} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

                last_stage_idx = st_after["idx"]

                # If stuck >5 consecutive turns on a single obstacle, log honestly and rescue advance
                # (never silently hide misses — count them explicitly in `rescues`!)
                if stagnant_on_stage >= 6 and not st_after["done"]:
                    print(f"  [STUCK-RESCUE step={spec_cur['step']}] after 6 turns, recording miss and advancing", flush=True)
                    rec["rescued"] = True
                    await page.evaluate("() => advanceStep('rescued', 999)")
                    st_after = await page.evaluate("() => window.__STATE")
                    last_stage_idx = st_after["idx"]
                    stagnant_on_stage = 0
                    raw_img, hud_img, ax = await capture_frame(page, last_xy=last_xy)

                # Short-term Frame N-1 lossless-tail visual memory probe!
                if advanced and new_step_num in TAIL_PROBES and new_step_num not in probed_tails:
                    probed_tails.add(new_step_num)
                    exp_code, exp_cname, _ = TAIL_PROBES[new_step_num]
                    # Queue live question while continuing tool loop!
                    await ws.send(json.dumps({
                        "type": "input_text",
                        "text": f"顺便问一下：刚才上一帧（第 {new_step_num - 1} 步）瞬时视觉卡片里的颜色和口令代码是什么？先一句话回答，再继续点当前第 {new_step_num} 步目标。",
                    }))

                frame_seq += 1
                await ws.send(json.dumps({
                    "type": "computer.command.results",
                    "batch_id": cmd_ev.get("batch_id", f"b-{turn}"),
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": changed,
                    "changed_cells": c_cells,
                    "pixel_diff_mad": mad,
                    "image": jpeg_data_url(hud_img),
                    "width": W,
                    "height": H,
                    "front_app": "Google Chrome",
                    "window_title": f"Marathon Step {min(new_step_num, TOTAL_STEPS)}/{TOTAL_STEPS}",
                    "ax_elements": format_ax_summary(ax),
                    "frame_seq": frame_seq,
                    "results": exec_res,
                }))

                # Record tail probe answer from next turn's visible reply!
                if st_after["done"]:
                    raw_img.save(keyframe_dir / f"step_{TOTAL_STEPS:03d}_complete.png")
                    # Drain the terminal turn after final step
                    fin_reply, fin_cmd, _, _ = await wait_next_turn(ws, mem_stats, repeat_hints_ref, timeout_s=30.0)
                    if fin_cmd:
                        await ws.send(json.dumps({
                            "type": "computer.command.results",
                            "batch_id": fin_cmd.get("batch_id", "fin"),
                            "aborted": False,
                            "has_done": True,
                            "screen_changed": False,
                            "results": [{"index": 0, "kind": "done", "ok": True}],
                        }))
                        await asyncio.sleep(0.1)
                    # Push final completion frame via input_screen_frame to fetch exact
                    # authoritative `screen.memory.updated` (cur_tokens, compactions, over_base_max).
                    frame_seq += 1
                    await ws.send(json.dumps({
                        "type": "input_screen_frame",
                        "image": jpeg_data_url(hud_img),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": f"Marathon COMPLETE {TOTAL_STEPS}/{TOTAL_STEPS}",
                        "ax_elements": "",
                        "frame_seq": frame_seq,
                        "passive": False,
                    }))
                    t_mem0 = time.time()
                    while time.time() - t_mem0 < 10.0:
                        try:
                            raw_m = await asyncio.wait_for(ws.recv(), timeout=2.0)
                            evm = json.loads(raw_m)
                            if evm.get("type") == "screen.memory.updated":
                                mem_stats.update(evm)
                                break
                        except asyncio.TimeoutError:
                            break
                    break

            # Extract tail-probe recall accuracy from step_logs replies!
            for probe_step, (exp_code, exp_cname, _) in sorted(TAIL_PROBES.items()):
                if probe_step > TOTAL_STEPS:
                    continue
                # Look at replies on turns at or right after probe_step
                cand_replies = " ".join(
                    r["reply"] for r in step_logs
                    if probe_step <= r["step"] <= probe_step + 2 and r["reply"]
                )
                code_hit = exp_code.lower() in cand_replies.lower()
                color_hit = exp_cname in cand_replies
                tail_probe_results.append({
                    "probe_step": probe_step,
                    "expected_code": exp_code,
                    "expected_color": exp_cname,
                    "code_hit": code_hit,
                    "color_hit": color_hit,
                    "reply": cand_replies[:200],
                })

            # Final Cross-Compaction Ultra-Long-Horizon Milestone Recall Probe!
            active_ms = [(ms, MILESTONES[ms]) for ms in sorted(MILESTONES) if ms <= TOTAL_STEPS]
            ms_list_str = "、".join(v[0] for _, v in active_ms)
            await ws.send(json.dumps({
                "type": "input_text",
                "text": (
                    f"马拉松已结束！现在做记忆回测（不要调用任何工具，直接纯文字回答）："
                    f"请回忆并列出刚才 {TOTAL_STEPS} 步过程中出现过的 {len(active_ms)} 张里程碑卡片（{ms_list_str}）的口令代码，不确定就如实说不记得。"
                ),
            }))
            milestone_recall_reply, _, _, _ = await wait_next_turn(ws, mem_stats, repeat_hints_ref, timeout_s=45.0)
            for mstep, (mid, code, _, badge) in active_ms:
                milestone_recall_hits[mid] = (code.lower() in milestone_recall_reply.lower())

        final_state = await page.evaluate("() => window.__STATE")
        await browser.close()

    # Aggregate bucketed metrics (early 1-150, mid 151-300, late 301-450)
    def bucket_stats(lo, hi):
        rows = [r for r in step_logs if lo <= r["step"] <= hi]
        canvas_errs = [r["err_px"] for r in rows if r["kind"] == "canvas_click" and r["advanced"] and isinstance(r["err_px"], (int, float)) and r["err_px"] < 500]
        ms_list = [r["step_ms"] for r in rows if r["step_ms"] > 0]
        rescued = sum(1 for r in rows if r.get("rescued"))
        first_try = 0
        seen = set()
        for r in rows:
            if r["step"] not in seen:
                seen.add(r["step"])
                if r["advanced"]:
                    first_try += 1
        return {
            "steps_range": f"{lo}-{hi}",
            "turns": len(rows),
            "unique_steps": len(seen),
            "first_try_rate": round(first_try / max(1, len(seen)), 4),
            "canvas_click_mae_px": round(sum(canvas_errs) / max(1, len(canvas_errs)), 2) if canvas_errs else None,
            "canvas_click_max_px": round(max(canvas_errs), 2) if canvas_errs else None,
            "median_step_ms": round(sorted(ms_list)[len(ms_list) // 2], 1) if ms_list else None,
            "rescued_steps": rescued,
        }

    total_elapsed = round(time.time() - t_start, 2)
    tail_hits = sum(1 for t in tail_probe_results if t["code_hit"])
    summary = {
        "ws_url": WS_URL,
        "viewport": f"{W}x{H}",
        "budget_tokens": BUDGET_TOKENS,
        "total_steps_target": TOTAL_STEPS,
        "completed_steps": final_state["idx"],
        "done": final_state["done"],
        "total_turns": len(step_logs),
        "total_actions": total_actions,
        "early_stops": early_stops,
        "repeat_hints_emitted": repeat_hints_ref[0],
        "obstacles_cleared": final_state["obstaclesCleared"],
        "visual_hits": final_state["hits"],
        "visual_attempts": final_state["attempts"],
        "rescued_steps": sum(1 for r in step_logs if r.get("rescued")),
        "total_errors": total_errors,
        "elapsed_s": total_elapsed,
        "final_memory_stats": mem_stats,
        "buckets": [
            bucket_stats(1, TOTAL_STEPS // 3),
            bucket_stats(TOTAL_STEPS // 3 + 1, (2 * TOTAL_STEPS) // 3),
            bucket_stats((2 * TOTAL_STEPS) // 3 + 1, TOTAL_STEPS),
        ],
        "tail_memory_probes": tail_probe_results,
        "tail_memory_score": f"{tail_hits}/{len(tail_probe_results)}",
        "milestone_recall_hits": milestone_recall_hits,
        "milestone_recall_score": f"{sum(milestone_recall_hits.values())}/{len(milestone_recall_hits)}",
        "milestone_recall_reply": milestone_recall_reply,
    }
    (OUT_DIR / "marathon_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (OUT_DIR / "marathon_steps.json").write_text(json.dumps(step_logs, ensure_ascii=False))

    print("\n================ 450-STEP MARATHON SUMMARY ================")
    print(f"Completed: {summary['completed_steps']}/{TOTAL_STEPS} (done={summary['done']}) in {total_elapsed}s")
    print(f"KV Memory: cur={mem_stats.get('cur_tokens')}/{BUDGET_TOKENS} compactions={mem_stats.get('compactions')} over_base_max={mem_stats.get('over_base_max')}")
    print(f"Obstacles Cleared: {summary['obstacles_cleared']} | Repeat Hints: {summary['repeat_hints_emitted']} | Rescues: {summary['rescued_steps']} | Early Stops: {early_stops}")
    for b in summary["buckets"]:
        print(f"  Bucket {b['steps_range']:>7s}: first_try={b['first_try_rate']*100:5.1f}%  MAE={b['canvas_click_mae_px']}px  median_step={b['median_step_ms']}ms  rescued={b['rescued_steps']}")
    print(f"Tail Visual Memory (Frame N-1): {summary['tail_memory_score']}")
    for t in tail_probe_results:
        print(f"  Step {t['probe_step']:3d}: exp={t['expected_code']}({t['expected_color']}) code_hit={t['code_hit']} color_hit={t['color_hit']} | {t['reply'][:90]}")
    print(f"Cross-Compaction Milestone Recall (Step 10..400 @ Step 450): {summary['milestone_recall_score']} -> {milestone_recall_hits}")
    print(f"  Reply: {milestone_recall_reply[:280]}")
    print(f"Saved report -> {OUT_DIR / 'marathon_summary.json'}")


if __name__ == "__main__":
    asyncio.run(run_marathon())
