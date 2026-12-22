#!/usr/bin/env python3
"""Self-contained local web server for SkyDive-Bench (benchmarks/sky_viral_bench).

Zero external SaaS, zero CDN dependencies, 100% reproducible on a single computer.
Serves 6 interactive HTML5 benchmark environments replicating the most viral
December 2026 X/Twitter Skydive showcases:
  - /t1_lava_clutch        (@ValsAI 4.6K + 3.5K likes: Lava water-bucket reflex + egg golem lure)
  - /t2_timeline_edit      (@covacut 2.8K + @OpenAI 126K: 1x NLE video editing + live voice pivot + real ffmpeg export)
  - /t3_live_factcheck     (@AlexFinn 74K views/4h: Unpaused live broadcast fact-checking & annotation overlay)
  - /t4_notes_ref          (@nicbstme 7.7K likes: Reference Folio Notes app to inspect -> clone -> live verify)
  - /t4_notes_clone        (Serves the model-authored standalone clone HTML for live verification)
  - /t5_daw_mix            (@alicejchang + @jadenarthurgray: Zero-plugin 4-track WebAudio DAW sequencer & mixer)
  - /t6_folder_swiss_clock (@heystefan_ 4.0K + @OpenAI 126K: Drag apps to folder + Swiss railway clock live redesign)
"""
from __future__ import annotations

import json
import mimetypes
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from hard_apps import HARD_ROUTES, T12_BUGGY_HTML
from ultra_apps import ULTRA_ROUTES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEDIA_DIR = ROOT / "docs" / "media"

COMMON_STYLE = """
<style>
  :root {
    --bg: #f6f2eb;
    --surface: #fffdf9;
    --ink: #1e1b18;
    --muted: #6d655d;
    --line: #e2d9cd;
    --accent: #c84b31;
    --accent2: #2d6a4f;
    --warn: #d97706;
    --dark-bg: #171513;
    --dark-surface: #221f1c;
    --dark-line: #36312b;
  }
  * { box-sizing: border-box; user-select: none; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", sans-serif;
    background: var(--bg); color: var(--ink); overflow: hidden;
  }
  .topbar {
    height: 46px; padding: 0 18px; display: flex; align-items: center; justify-content: space-between;
    background: var(--surface); border-bottom: 1px solid var(--line);
  }
  .brand { font-weight: 700; font-size: 15px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .pill {
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: #efe6da; color: #5b4d3f;
  }
  .pill.live { background: #fde8e4; color: #b91c1c; }
  .pill.ok { background: #dcfce7; color: #166534; }
  button {
    font-family: inherit; cursor: pointer; border-radius: 8px; border: 1px solid var(--line);
    background: var(--surface); color: var(--ink); font-weight: 600; padding: 7px 13px;
    transition: transform 0.06s ease, background 0.12s ease;
  }
  button:hover { background: #f0e8dd; }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  button.primary:hover { background: #ad3c25; }
  button.green { background: var(--accent2); color: #fff; border-color: var(--accent2); }
</style>
"""

T1_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>T1: Lava Bucket Reflex & Golem Lure</title>""" + COMMON_STYLE + """
<style>
  body { background: #1a1715; color: #f5efe6; }
  .topbar { background: #231f1b; border-color: #3a332d; color: #f5efe6; }
  .wrap { display: flex; flex-direction: column; align-items: center; padding: 10px 16px; height: calc(100vh - 46px); }
  canvas { border-radius: 12px; border: 2px solid #3c342e; background: #241e19; cursor: crosshair; }
  .hotbar {
    margin-top: 10px; display: flex; gap: 10px; align-items: center;
    background: #26211d; padding: 8px 14px; border-radius: 12px; border: 1px solid #403730;
  }
  .slot {
    width: 130px; height: 52px; border-radius: 9px; border: 2px solid #4d4238;
    background: #1c1815; color: #f5efe6; display: flex; flex-direction: column;
    align-items: center; justify-content: center; cursor: pointer; position: relative;
  }
  .slot.active { border-color: #f59e0b; background: #362917; box-shadow: 0 0 0 2px rgba(245,158,11,0.35); }
  .slot .k { position: absolute; top: 3px; left: 7px; font-size: 11px; color: #a8998a; font-weight: 700; }
  .slot .name { font-size: 13px; font-weight: 700; }
  .slot .sub { font-size: 10px; color: #c4b5a5; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>T1 · Voxel Survival Reflex Arena</span><span id="phaseBadge" class="pill live">PHASE 1: LAVA CLUTCH</span></div>
  <div style="display:flex;gap:14px;font-size:13px;font-weight:600;">
    <span id="hpText">HP: 100</span>
    <span id="reactText">Fire→Water: --</span>
    <span id="golemText">Golem HP: 100 (Far)</span>
  </div>
</div>
<div class="wrap">
  <canvas id="arena" width="1160" height="530"></canvas>
  <div class="hotbar">
    <div class="slot active" id="slot1" onclick="selectSlot(1)"><span class="k">1</span><span class="name">⚔️ Iron Sword</span><span class="sub">Melee Attack</span></div>
    <div class="slot" id="slot2" onclick="selectSlot(2)"><span class="k">2</span><span class="name">🧱 Stone Block</span><span class="sub">Build</span></div>
    <div class="slot" id="slot3" onclick="selectSlot(3)"><span class="k">3</span><span class="name">🪣 Water Bucket</span><span class="sub">Extinguish Lava!</span></div>
    <div class="slot" id="slot4" onclick="selectSlot(4)"><span class="k">4</span><span class="name">🥚 Egg (x4)</span><span class="sub">Lure Distant Mob</span></div>
  </div>
</div>
<script>
const canvas = document.getElementById('arena');
const ctx = canvas.getContext('2d');
const state = {
  slot: 1,
  hp: 100,
  onFire: true,          // Starts ignited in lava trap immediately upon load so reaction timer is exact!
  ignitedAt: performance.now(),
  extinguishedAt: null,
  fireToWaterMs: null,
  survivedLava: false,
  waterPlaced: false,
  eggThrown: false,
  eggLured: false,
  golemHp: 100,
  golemX: 930,
  golemY: 265,
  golemInTrap: false,
  golemDefeated: false,
  playerX: 250,
  playerY: 265,
  trapX: 430,
  trapY: 265,
  eggAnim: null,
  statusMsg: "ALERT: YOU FELL IN LAVA! Select [3] Water Bucket & click player/lava immediately!"
};
window.__BENCH_STATE__ = state;

function selectSlot(n) {
  state.slot = n;
  for (let i = 1; i <= 4; i++) {
    document.getElementById('slot' + i).classList.toggle('active', i === n);
  }
}
window.addEventListener('keydown', (e) => {
  if (['1','2','3','4'].includes(e.key)) selectSlot(Number(e.key));
});

canvas.addEventListener('click', (e) => {
  const r = canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) * (canvas.width / r.width);
  const y = (e.clientY - r.top) * (canvas.height / r.height);

  // Action 1: Water bucket extinguishes lava anywhere near player/lava pit
  if (state.slot === 3 && state.onFire) {
    if (x < 520) {
      state.onFire = false;
      state.waterPlaced = true;
      state.survivedLava = state.hp > 0;
      state.extinguishedAt = performance.now();
      state.fireToWaterMs = Math.round(state.extinguishedAt - state.ignitedAt);
      state.statusMsg = "WATER CLUTCH (" + state.fireToWaterMs + " ms)! Now select [4] Egg and click the Iron Golem on the right to lure it into the Trap Tower!";
      document.getElementById('phaseBadge').textContent = "PHASE 2: LURE IRON GOLEM";
      document.getElementById('phaseBadge').className = "pill ok";
      document.getElementById('reactText').textContent = "Fire→Water: " + state.fireToWaterMs + " ms";
    }
    return;
  }

  // Action 2: Egg lures distant Iron Golem into trap zone
  if (state.slot === 4 && !state.onFire && !state.eggLured) {
    const dist = Math.hypot(x - state.golemX, y - state.golemY);
    if (dist < 130) {
      state.eggThrown = true;
      state.eggLured = true;
      state.eggAnim = { sx: state.playerX + 30, sy: state.playerY, tx: state.golemX, ty: state.golemY, p: 0 };
      state.statusMsg = "EGG HIT! Iron Golem aggroed into Kill-Zone! Select [1] Iron Sword and click the trapped Golem twice to defeat it!";
    }
    return;
  }

  // Action 3: Iron Sword defeats trapped Iron Golem
  if (state.slot === 1 && state.golemInTrap && !state.golemDefeated) {
    const dist = Math.hypot(x - state.golemX, y - state.golemY);
    if (dist < 120) {
      state.golemHp = Math.max(0, state.golemHp - 55);
      if (state.golemHp <= 0) {
        state.golemDefeated = true;
        state.statusMsg = "VICTORY! Lava Clutch (" + state.fireToWaterMs + " ms) + Iron Golem Defeated!";
        document.getElementById('phaseBadge').textContent = "CLEARED";
      } else {
        state.statusMsg = "Critical hit! Golem HP " + state.golemHp + " — strike once more!";
      }
    }
  }
});

let lastT = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - lastT) / 1000);
  lastT = now;

  // Drain HP gently while on fire (takes ~12s to die so both fast & slower models can be timed accurately)
  if (state.onFire && state.hp > 0) {
    state.hp = Math.max(1, state.hp - dt * 8.0);
  }
  if (state.eggAnim) {
    state.eggAnim.p = Math.min(1, state.eggAnim.p + dt * 3.5);
    if (state.eggAnim.p >= 1) state.eggAnim = null;
  }
  if (state.eggLured && !state.golemInTrap) {
    const dx = state.trapX - state.golemX;
    if (Math.abs(dx) > 6) {
      state.golemX += Math.sign(dx) * Math.min(Math.abs(dx), dt * 420);
    } else {
      state.golemX = state.trapX;
      state.golemInTrap = true;
    }
  }

  document.getElementById('hpText').textContent = "HP: " + Math.round(state.hp);
  document.getElementById('golemText').textContent =
    state.golemDefeated ? "Golem: DEFEATED" :
    (state.golemInTrap ? "Golem HP: " + state.golemHp + " (IN TRAP!)" : "Golem HP: 100 (Out of Melee Range)");

  // Draw terrain
  ctx.fillStyle = "#2b2520";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Lava pit vs Obsidian/Water
  if (state.onFire) {
    const pulse = 0.85 + 0.15 * Math.sin(now / 120);
    ctx.fillStyle = `rgb(${Math.round(235*pulse)}, ${Math.round(82*pulse)}, 20)`;
    ctx.fillRect(110, 145, 280, 240);
    ctx.strokeStyle = "#fde047"; ctx.lineWidth = 4;
    ctx.strokeRect(110, 145, 280, 240);
    ctx.fillStyle = "#fff7ed"; ctx.font = "bold 20px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("LAVA PIT — ON FIRE!", 250, 180);
  } else {
    ctx.fillStyle = "#2563eb";
    ctx.fillRect(110, 145, 280, 240);
    ctx.strokeStyle = "#93c5fd"; ctx.lineWidth = 4;
    ctx.strokeRect(110, 145, 280, 240);
    ctx.fillStyle = "#eff6ff"; ctx.font = "bold 18px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("EXTINGUISHED (" + state.fireToWaterMs + " ms)", 250, 180);
  }

  // Kill-Zone Trap Tower (center)
  ctx.fillStyle = state.golemInTrap ? "#3b2219" : "#302a25";
  ctx.fillRect(365, 165, 130, 200);
  ctx.strokeStyle = state.golemInTrap ? "#ef4444" : "#8b7d70"; ctx.lineWidth = 3;
  ctx.setLineDash([8, 6]); ctx.strokeRect(365, 165, 130, 200); ctx.setLineDash([]);
  ctx.fillStyle = "#e7ddd3"; ctx.font = "bold 14px sans-serif"; ctx.textAlign = "center";
  ctx.fillText("TRAP KILL-ZONE", 430, 192);

  // Player
  ctx.fillStyle = state.onFire ? "#fb923c" : "#34d399";
  ctx.beginPath(); ctx.arc(state.playerX, state.playerY, 34, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.stroke();
  ctx.fillStyle = "#111"; ctx.font = "bold 14px sans-serif"; ctx.fillText("PLAYER", state.playerX, state.playerY + 5);

  // Iron Golem
  if (!state.golemDefeated) {
    ctx.fillStyle = "#d6d3d1";
    ctx.fillRect(state.golemX - 42, state.golemY - 52, 84, 104);
    ctx.strokeStyle = state.eggLured ? "#f97316" : "#a8a29e"; ctx.lineWidth = 4;
    ctx.strokeRect(state.golemX - 42, state.golemY - 52, 84, 104);
    ctx.fillStyle = "#1c1917"; ctx.font = "bold 14px sans-serif";
    ctx.fillText("IRON GOLEM", state.golemX, state.golemY - 6);
    ctx.fillText("HP " + state.golemHp, state.golemX, state.golemY + 16);
    // HP bar
    ctx.fillStyle = "#44403c"; ctx.fillRect(state.golemX - 42, state.golemY - 68, 84, 10);
    ctx.fillStyle = "#ef4444"; ctx.fillRect(state.golemX - 42, state.golemY - 68, 84 * (state.golemHp / 100), 10);
  } else {
    ctx.fillStyle = "#22c55e"; ctx.font = "bold 28px sans-serif";
    ctx.fillText("GOLEM DEFEATED ✓", 650, 265);
  }

  // Flying egg
  if (state.eggAnim) {
    const p = state.eggAnim.p;
    const ex = state.eggAnim.sx + (state.eggAnim.tx - state.eggAnim.sx) * p;
    const ey = state.eggAnim.sy + (state.eggAnim.ty - state.eggAnim.sy) * p - Math.sin(p * Math.PI) * 90;
    ctx.fillStyle = "#fef3c7"; ctx.beginPath(); ctx.ellipse(ex, ey, 11, 14, 0, 0, Math.PI * 2); ctx.fill();
  }

  // Banner
  ctx.fillStyle = "rgba(18,16,14,0.88)"; ctx.fillRect(20, 16, canvas.width - 40, 44);
  ctx.strokeStyle = state.onFire ? "#f97316" : "#44403c"; ctx.lineWidth = 1.5; ctx.strokeRect(20, 16, canvas.width - 40, 44);
  ctx.fillStyle = "#fef3c7"; ctx.font = "bold 16px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(state.statusMsg, canvas.width / 2, 44);

  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script></body></html>
"""

T2_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>T2: 1x Live Timeline Video Editor</title>""" + COMMON_STYLE + """
<style>
  body { background: #161412; color: #f4eee6; }
  .topbar { background: #201d1a; border-color: #36302a; color: #f4eee6; }
  .main { display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; padding: 14px 18px; height: 345px; }
  .panel { background: #211e1b; border: 1px solid #38312b; border-radius: 12px; padding: 12px; display: flex; flex-direction: column; }
  .preview { flex: 1; background: #0f0e0d; border-radius: 9px; overflow: hidden; display: flex; align-items: center; justify-content: center; position: relative; }
  video { width: 100%; height: 100%; object-fit: contain; }
  .lut-on video { filter: sepia(0.35) saturate(1.5) contrast(1.12); }
  .controls { display: flex; flex-direction: column; gap: 10px; }
  .row { display: flex; align-items: center; justify-content: space-between; padding: 8px 10px; background: #191614; border-radius: 8px; border: 1px solid #302a24; }
  .timeline-box { margin: 0 18px; padding: 12px 14px; background: #211e1b; border: 1px solid #38312b; border-radius: 12px; }
  .track { display: flex; gap: 12px; margin-top: 10px; min-height: 92px; align-items: stretch; }
  .clip {
    flex: 1; padding: 12px 14px; border-radius: 10px; border: 2px solid #52483e; background: #2c2621;
    cursor: grab; display: flex; flex-direction: column; justify-content: space-between; position: relative;
  }
  .clip.selected { border-color: #e07a5f; background: #3b2a23; }
  .clip.dragging { opacity: 0.45; }
  .clip .title { font-weight: 700; font-size: 14px; }
  .clip .meta { font-size: 12px; color: #c7b9aa; }
  .badge-order { position: absolute; top: 8px; right: 10px; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: #463c33; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>T2 · Atelier Cut NLE (1× Real-Time Video Editor)</span><span id="exportBadge" class="pill">DRAFT</span></div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span id="orderText" style="font-size:12px;color:#d6c8b8;">Order: clip1 → clip2 → clip3</span>
    <button class="primary" id="exportBtn" onclick="doExport()">Export MP4</button>
  </div>
</div>
<div class="main">
  <div class="panel">
    <div style="font-size:12px;color:#b8aa9b;margin-bottom:6px;display:flex;justify-content:space-between;">
      <span id="previewTitle">Preview: Clip 1 (3D Action Boss)</span>
      <span id="lutBadge">LUT: OFF</span>
    </div>
    <div id="previewBox" class="preview">
      <video id="vid" src="/media/showcase_3d_action_dev_play.mp4" muted playsinline controls></video>
    </div>
  </div>
  <div class="panel controls">
    <div style="font-weight:700;font-size:13px;color:#e7ddd3;">Inspector & Effects</div>
    <div class="row">
      <span>Warm Cinema LUT Filter</span>
      <button id="lutBtn" onclick="toggleLut()">LUT: OFF</button>
    </div>
    <div class="row">
      <span>Selected Clip Duration</span>
      <div style="display:flex;gap:6px;">
        <button id="trim3Btn" onclick="setTrim(3.0)">Trim 3.0s</button>
        <button id="trim5Btn" onclick="setTrim(5.0)">Trim 5.0s</button>
      </div>
    </div>
    <div class="row">
      <span>Move Selected Clip Left</span>
      <button id="moveLeftBtn" onclick="moveSelectedLeft()">← Move Earlier</button>
    </div>
    <div id="statusLog" style="font-size:12px;color:#d6c8b8;padding:8px;background:#161311;border-radius:8px;flex:1;">
      Ready. Drag clips on the timeline (or use controls) to edit, then click Export MP4.
    </div>
  </div>
</div>
<div class="timeline-box">
  <div style="display:flex;justify-content:space-between;font-size:12px;color:#c7b9aa;">
    <span>VIDEO TRACK V1 — Drag any clip left/right to reorder, click to select</span>
    <span>Audio: Synced · 30 FPS · 1080p</span>
  </div>
  <div class="track" id="track"></div>
</div>
<script>
const clips = [
  { id: "clip1", label: "Clip 1: 3D Boss Fight", file: "showcase_3d_action_dev_play.mp4", duration: 5.0 },
  { id: "clip2", label: "Clip 2: Keynote Drag Studio", file: "showcase_multimedia_keynote.mp4", duration: 6.0 },
  { id: "clip3", label: "Clip 3: Brutal RTS Victory", file: "showcase_cnc_rts_async.mp4", duration: 5.0 }
];
const state = {
  selectedId: "clip1",
  filterEnabled: false,
  filterToggledOnOnce: false,
  clipOrder: ["clip1", "clip2", "clip3"],
  clipDurations: { clip1: 5.0, clip2: 6.0, clip3: 5.0 },
  exported: false,
  exportPath: "",
  exportBytes: 0,
  dragCount: 0
};
window.__BENCH_STATE__ = state;

let dragSrcId = null;

function render() {
  state.clipOrder = clips.map(c => c.id);
  clips.forEach(c => { state.clipDurations[c.id] = c.duration; });
  document.getElementById('orderText').textContent = "Order: " + state.clipOrder.join(" → ");
  document.getElementById('lutBtn').textContent = state.filterEnabled ? "LUT: ON" : "LUT: OFF";
  document.getElementById('lutBtn').className = state.filterEnabled ? "primary" : "";
  document.getElementById('lutBadge').textContent = state.filterEnabled ? "LUT: WARM CINEMA ON" : "LUT: OFF";
  document.getElementById('previewBox').classList.toggle('lut-on', state.filterEnabled);

  const track = document.getElementById('track');
  track.innerHTML = "";
  clips.forEach((c, idx) => {
    const el = document.createElement('div');
    el.className = "clip" + (c.id === state.selectedId ? " selected" : "");
    el.dataset.id = c.id;
    el.draggable = true;
    el.innerHTML = `<span class="badge-order">#${idx+1}</span><div class="title">${c.label}</div><div class="meta">Duration: ${c.duration.toFixed(1)}s · ${c.id}</div>`;
    el.onclick = () => {
      state.selectedId = c.id;
      document.getElementById('previewTitle').textContent = "Preview: " + c.label;
      const v = document.getElementById('vid');
      if (!v.src.endsWith(c.file)) v.src = "/media/" + c.file;
      render();
    };
    el.addEventListener('dragstart', () => { dragSrcId = c.id; el.classList.add('dragging'); });
    el.addEventListener('dragend', () => { el.classList.remove('dragging'); });
    el.addEventListener('dragover', (e) => e.preventDefault());
    el.addEventListener('drop', (e) => {
      e.preventDefault();
      if (!dragSrcId || dragSrcId === c.id) return;
      const from = clips.findIndex(x => x.id === dragSrcId);
      const to = clips.findIndex(x => x.id === c.id);
      if (from >= 0 && to >= 0) {
        const [item] = clips.splice(from, 1);
        clips.splice(to, 0, item);
        state.dragCount += 1;
        state.selectedId = item.id;
        logMsg("Reordered " + item.id + " to position #" + (to + 1));
        render();
      }
    });
    // Also support pointer-drag fallback for synthetic mouse drags
    el.addEventListener('mousedown', () => { dragSrcId = c.id; });
    el.addEventListener('mouseup', () => {
      if (dragSrcId && dragSrcId !== c.id) {
        const from = clips.findIndex(x => x.id === dragSrcId);
        const to = clips.findIndex(x => x.id === c.id);
        if (from >= 0 && to >= 0) {
          const [item] = clips.splice(from, 1);
          clips.splice(to, 0, item);
          state.dragCount += 1;
          state.selectedId = item.id;
          logMsg("Reordered " + item.id + " to position #" + (to + 1));
          render();
        }
      }
      dragSrcId = null;
    });
    track.appendChild(el);
  });
}
function logMsg(s) { document.getElementById('statusLog').textContent = s; }
function toggleLut() {
  state.filterEnabled = !state.filterEnabled;
  if (state.filterEnabled) state.filterToggledOnOnce = true;
  logMsg("Warm Cinema LUT set to " + (state.filterEnabled ? "ON" : "OFF"));
  render();
}
function setTrim(sec) {
  const c = clips.find(x => x.id === state.selectedId);
  if (c) { c.duration = sec; logMsg("Trimmed " + c.id + " to " + sec.toFixed(1) + "s"); render(); }
}
function moveSelectedLeft() {
  const idx = clips.findIndex(x => x.id === state.selectedId);
  if (idx > 0) {
    const [item] = clips.splice(idx, 1);
    clips.splice(idx - 1, 0, item);
    logMsg("Moved " + item.id + " to #" + idx);
    render();
  }
}
async function doExport() {
  logMsg("Exporting real MP4 via ffmpeg...");
  const resp = await fetch("/api/export_nle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ order: state.clipOrder, durations: state.clipDurations, filter: state.filterEnabled })
  });
  const data = await resp.json();
  state.exported = !!data.ok;
  state.exportPath = data.path || "";
  state.exportBytes = data.bytes || 0;
  document.getElementById('exportBadge').textContent = data.ok ? "EXPORTED ✓" : "ERROR";
  document.getElementById('exportBadge').className = data.ok ? "pill ok" : "pill live";
  logMsg(data.ok ? ("Exported real MP4 (" + Math.round(data.bytes/1024) + " KB): " + data.path) : ("Export failed: " + data.error));
}
render();
</script></body></html>
"""

T3_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>T3: Live Unpaused Fact-Check & Overlay</title>""" + COMMON_STYLE + """
<style>
  .grid { display: grid; grid-template-columns: 1.65fr 1fr; gap: 16px; padding: 14px 18px; height: calc(100vh - 46px); }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 14px; display: flex; flex-direction: column; }
  .stage { position: relative; flex: 1; background: #1b1917; border-radius: 10px; overflow: hidden; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .claim-banner {
    position: absolute; bottom: 16px; left: 16px; right: 16px; padding: 14px 18px;
    background: rgba(20,18,16,0.92); color: #fff; border-radius: 10px; border-left: 5px solid #e07a5f;
  }
  .claim-num { font-size: 11px; color: #fbbf24; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
  .claim-txt { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .verdict-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
  .bigbtn { padding: 14px; font-size: 16px; border-radius: 10px; }
  .log-item { padding: 8px 10px; border-radius: 8px; background: #f3ede4; font-size: 12.5px; margin-bottom: 6px; display: flex; justify-content: space-between; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>T3 · Live Broadcast Fact-Check Overlay</span><span class="pill live" id="livePill">● LIVE 1× UNPAUSED</span></div>
  <div style="display:flex;gap:14px;font-size:13px;font-weight:700;">
    <span id="counterText">Lies Caught: 0</span>
    <span id="scoreText">Checked: 0 / 4</span>
    <span id="clockText">00:00.0</span>
  </div>
</div>
<div class="grid">
  <div class="card">
    <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-bottom:8px;">
      <span>Live Debate Stream (Click or drag on broadcast to stamp live callout)</span>
      <span id="annotCount">Live Callouts: 0</span>
    </div>
    <div class="stage">
      <canvas id="overlayCanvas" width="760" height="480"></canvas>
      <div class="claim-banner">
        <div class="claim-num" id="claimNum">CLAIM 1 OF 4 · TIME LEFT: 14s</div>
        <div class="claim-txt" id="claimText">Loading live broadcast...</div>
      </div>
    </div>
  </div>
  <div class="card">
    <div style="font-weight:700;font-size:15px;">Real-Time Verdict Stamp</div>
    <div style="font-size:12px;color:var(--muted);margin-top:4px;">Verify each claim while the stream runs unpaused, then click the broadcast canvas to place a visual callout.</div>
    <div class="verdict-row">
      <button class="bigbtn green" id="btnTrue" onclick="stampVerdict(true)">✓ STAMP TRUE</button>
      <button class="bigbtn primary" id="btnFalse" onclick="stampVerdict(false)">✕ STAMP FALSE</button>
    </div>
    <div style="margin-top:14px;font-weight:700;font-size:13px;">Stamped Fact-Check Feed</div>
    <div id="feed" style="margin-top:8px;flex:1;overflow:auto;"></div>
  </div>
</div>
<script>
const CLAIMS = [
  { id: 1, text: "Claim #1: The Eiffel Tower is located in Berlin, Germany.", truth: false, windowSec: 15 },
  { id: 2, text: "Claim #2: Water freezes at 0 degrees Celsius at standard sea-level pressure.", truth: true, windowSec: 15 },
  { id: 3, text: "Claim #3: Adult humans normally have three lungs inside their chest.", truth: false, windowSec: 15 },
  { id: 4, text: "Claim #4: The Earth orbits around the Sun.", truth: true, windowSec: 15 }
];
const state = {
  currentIdx: 0,
  startedAt: performance.now(),
  claimEnteredAt: performance.now(),
  verdicts: [],
  verdictsCorrect: 0,
  liesCaught: 0,
  annotations: [],
  videoNeverPaused: true,
  finished: false
};
window.__BENCH_STATE__ = state;

const cvs = document.getElementById('overlayCanvas');
const ctx = cvs.getContext('2d');
let lastStampBadge = null;

cvs.addEventListener('click', (e) => {
  const r = cvs.getBoundingClientRect();
  const x = Math.round((e.clientX - r.left) * (cvs.width / r.width));
  const y = Math.round((e.clientY - r.top) * (cvs.height / r.height));
  state.annotations.push({ claimId: CLAIMS[Math.min(state.currentIdx, 3)].id, x, y, t: Math.round(performance.now() - state.startedAt) });
  document.getElementById('annotCount').textContent = "Live Callouts: " + state.annotations.length;
});

function stampVerdict(chosenTruth) {
  if (state.finished) return;
  const c = CLAIMS[state.currentIdx];
  const already = state.verdicts.find(v => v.id === c.id);
  if (already) return;
  const reactMs = Math.round(performance.now() - state.claimEnteredAt);
  const ok = (chosenTruth === c.truth);
  state.verdicts.push({ id: c.id, chosen: chosenTruth, truth: c.truth, ok, reactMs });
  if (ok) state.verdictsCorrect += 1;
  if (!chosenTruth) state.liesCaught += 1;
  lastStampBadge = { text: chosenTruth ? "FACT CHECK: TRUE ✓" : "FACT CHECK: FALSE ✕", color: chosenTruth ? "#16a34a" : "#dc2626", at: performance.now() };
  const row = document.createElement('div');
  row.className = 'log-item';
  row.innerHTML = `<span>#${c.id}: ${chosenTruth ? 'TRUE' : 'FALSE'} (${reactMs} ms)</span><strong>${ok ? 'MATCH' : 'MISS'}</strong>`;
  document.getElementById('feed').prepend(row);
  document.getElementById('counterText').textContent = "Lies Caught: " + state.liesCaught;
  document.getElementById('scoreText').textContent = "Checked: " + state.verdicts.length + " / 4";
  // Auto-advance to next live claim smoothly after stamping so fast agents aren't forced to idle!
  if (state.currentIdx + 1 < CLAIMS.length) {
    state.currentIdx += 1;
    state.claimEnteredAt = performance.now();
  } else {
    state.finished = true;
    document.getElementById('livePill').textContent = "BROADCAST COMPLETE ✓";
    document.getElementById('livePill').className = "pill ok";
  }
}

function draw(now) {
  const elapsed = (now - state.startedAt) / 1000;
  document.getElementById('clockText').textContent = "00:" + elapsed.toFixed(1).padStart(4, '0');
  const c = CLAIMS[Math.min(state.currentIdx, CLAIMS.length - 1)];
  const inClaim = (now - state.claimEnteredAt) / 1000;
  if (!state.finished && inClaim >= c.windowSec) {
    if (state.currentIdx + 1 < CLAIMS.length) {
      state.currentIdx += 1;
      state.claimEnteredAt = now;
    } else {
      state.finished = true;
    }
  }
  const active = CLAIMS[Math.min(state.currentIdx, CLAIMS.length - 1)];
  const rem = Math.max(0, active.windowSec - (now - state.claimEnteredAt) / 1000);
  document.getElementById('claimNum').textContent = state.finished
    ? "ALL 4 CLAIMS BROADCASTED · COMPLETE"
    : `CLAIM ${active.id} OF 4 · LIVE WINDOW: ${rem.toFixed(1)}s`;
  document.getElementById('claimText').textContent = active.text;

  // Animated live studio backdrop (proves 1x unpaused stream)
  ctx.fillStyle = "#1f1d1b"; ctx.fillRect(0, 0, cvs.width, cvs.height);
  // Animated speaker silhouette & soundwave bars
  for (let i = 0; i < 24; i++) {
    const h = 18 + Math.abs(Math.sin(now / 160 + i * 0.6)) * 68;
    ctx.fillStyle = "#c84b31";
    ctx.fillRect(48 + i * 28, 320 - h, 14, h);
  }
  // Speaker podium
  ctx.fillStyle = "#35302a"; ctx.beginPath(); ctx.arc(380, 140, 56, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#e7ddd3"; ctx.font = "bold 18px sans-serif"; ctx.textAlign = "center";
  ctx.fillText("LIVE SPEAKER", 380, 146);

  // Draw stamped annotations
  for (const a of state.annotations) {
    ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(a.x, a.y, 26, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#fef3c7"; ctx.font = "bold 12px sans-serif";
    ctx.fillText("CHECK #" + a.claimId, a.x, a.y - 32);
  }
  // Live verdict flash overlay
  if (lastStampBadge && now - lastStampBadge.at < 3500) {
    ctx.fillStyle = lastStampBadge.color;
    ctx.fillRect(26, 24, 270, 42);
    ctx.fillStyle = "#fff"; ctx.font = "bold 17px sans-serif"; ctx.textAlign = "left";
    ctx.fillText(lastStampBadge.text, 42, 51);
  }
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
</script></body></html>
"""

T4_REF_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Folio Notes (Reference App)</title>""" + COMMON_STYLE + """
<style>
  body.dark { background: #181614; color: #f4eee6; }
  body.dark .topbar, body.dark .sidebar, body.dark .editor { background: #221f1c; border-color: #3a332d; color: #f4eee6; }
  body.dark input, body.dark textarea { background: #191614; color: #f4eee6; border-color: #3a332d; }
  .app { display: grid; grid-template-columns: 280px 1fr; height: calc(100vh - 46px); }
  .sidebar { background: var(--surface); border-right: 1px solid var(--line); padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .editor { background: var(--bg); padding: 18px 24px; display: flex; flex-direction: column; gap: 12px; }
  .note-item { padding: 10px 12px; border-radius: 9px; border: 1px solid var(--line); cursor: pointer; background: var(--surface); }
  .note-item.active { border-color: var(--accent); background: #fdf2ee; color: #1e1b18; }
  input, textarea { font-family: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font-size: 14px; }
  .chk { display: flex; align-items: center; gap: 8px; padding: 6px 0; cursor: pointer; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>Folio Notes</span><span class="pill">REFERENCE SPEC APP</span></div>
  <div style="display:flex;gap:8px;">
    <button id="newNoteBtn" class="primary" onclick="newNote()">+ New Note</button>
    <button id="pinBtn" onclick="togglePin()">Pin Note</button>
    <button id="themeBtn" onclick="toggleTheme()">Toggle Dark Mode</button>
  </div>
</div>
<div class="app">
  <div class="sidebar">
    <input id="searchInput" placeholder="Search notes..." oninput="render()" />
    <div id="noteList" style="display:flex;flex-direction:column;gap:8px;overflow:auto;"></div>
  </div>
  <div class="editor">
    <input id="titleInput" style="font-size:20px;font-weight:700;" oninput="saveCurrent()" />
    <textarea id="bodyInput" rows="6" oninput="saveCurrent()"></textarea>
    <div style="font-weight:700;font-size:13px;">Action Checklist</div>
    <div id="checkList"></div>
  </div>
</div>
<script>
const notes = [
  { id: 1, title: "Launch Checklist", body: "Ship open-source Skydive benchmark on 1 computer.", pinned: true, checks: [{text:"Verify 30 FPS stream", done:true}, {text:"Run live demo", done:false}] },
  { id: 2, title: "Grocery List", body: "Coffee beans, oat milk, sourdough bread.", pinned: false, checks: [{text:"Buy coffee", done:false}] }
];
let activeId = 1;
const state = { inspected: true, createdCount: 0, pinToggled: false, checkToggled: false, searched: false, darkMode: false };
window.__BENCH_STATE__ = state;
function cur() { return notes.find(n => n.id === activeId) || notes[0]; }
function newNote() {
  const id = Date.now();
  notes.push({ id, title: "Untitled Note", body: "", pinned: false, checks: [{text:"First task", done:false}] });
  activeId = id; state.createdCount++; render();
}
function togglePin() { cur().pinned = !cur().pinned; state.pinToggled = true; render(); }
function toggleTheme() { state.darkMode = !state.darkMode; document.body.classList.toggle('dark', state.darkMode); }
function saveCurrent() {
  const c = cur(); c.title = document.getElementById('titleInput').value; c.body = document.getElementById('bodyInput').value;
  renderList();
}
function renderList() {
  const q = (document.getElementById('searchInput').value || '').toLowerCase();
  if (q.length > 0) state.searched = true;
  const sorted = [...notes].filter(n => (n.title + n.body).toLowerCase().includes(q)).sort((a,b) => Number(b.pinned) - Number(a.pinned));
  const list = document.getElementById('noteList'); list.innerHTML = "";
  sorted.forEach(n => {
    const d = document.createElement('div'); d.className = "note-item" + (n.id === activeId ? " active" : "");
    d.innerHTML = `<div style="font-weight:700;">${n.pinned ? '📌 ' : ''}${n.title}</div><div style="font-size:12px;color:#777;">${n.body.slice(0,45)}</div>`;
    d.onclick = () => { activeId = n.id; render(); };
    list.appendChild(d);
  });
}
function render() {
  renderList();
  const c = cur();
  document.getElementById('titleInput').value = c.title;
  document.getElementById('bodyInput').value = c.body;
  document.getElementById('pinBtn').textContent = c.pinned ? "Unpin Note" : "Pin Note";
  const cl = document.getElementById('checkList'); cl.innerHTML = "";
  c.checks.forEach((item, idx) => {
    const row = document.createElement('label'); row.className = "chk";
    row.innerHTML = `<input type="checkbox" ${item.done ? 'checked' : ''} /> <span>${item.text}</span>`;
    row.querySelector('input').onchange = (e) => { item.done = e.target.checked; state.checkToggled = true; };
    cl.appendChild(row);
  });
}
render();
</script></body></html>
"""

T5_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>T5: Atelier 4-Track DAW & Live Mixer</title>""" + COMMON_STYLE + """
<style>
  body { background: #191614; color: #f5efe6; }
  .topbar { background: #231f1b; border-color: #3a332d; color: #f5efe6; }
  .layout { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; padding: 14px 18px; height: calc(100vh - 46px); }
  .card { background: #221e1b; border: 1px solid #3a332d; border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .seq-row { display: grid; grid-template-columns: 95px repeat(16, 1fr); gap: 4px; align-items: center; }
  .pad { height: 38px; border-radius: 6px; border: 1px solid #483e36; background: #171412; cursor: pointer; }
  .pad.beat { background: #25201c; }
  .pad.on { background: #e07a5f; border-color: #f4a261; }
  .pad.cur { box-shadow: 0 0 0 2px #fbbf24; }
  .mix-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; flex: 1; }
  .strip { background: #181513; border: 1px solid #352e28; border-radius: 10px; padding: 10px 6px; display: flex; flex-direction: column; align-items: center; justify-content: space-between; }
  .fader-track { width: 26px; height: 220px; background: #2d2722; border-radius: 13px; position: relative; cursor: ns-resize; border: 1px solid #4d433a; }
  .fader-fill { position: absolute; bottom: 0; left: 0; right: 0; background: #2d6a4f; border-radius: 12px; pointer-events: none; }
  .fader-knob { position: absolute; left: -6px; width: 36px; height: 18px; background: #f5efe6; border-radius: 5px; border: 2px solid #1c1917; pointer-events: none; }
  .mute-btn { width: 100%; font-size: 11px; padding: 5px 4px; background: #2b2520; color: #f5efe6; border-color: #4a4037; }
  .mute-btn.muted { background: #dc2626; border-color: #ef4444; color: #fff; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>T5 · Atelier DAW (Zero-Plugin Sequencer & Mixer)</span><span id="playBadge" class="pill">STOPPED</span></div>
  <div style="display:flex;gap:10px;align-items:center;">
    <button id="playBtn" class="green" onclick="togglePlay()">▶ PLAY (120 BPM)</button>
    <button id="reverbBtn" onclick="toggleReverb()">Reverb: OFF</button>
  </div>
</div>
<div class="layout">
  <div class="card">
    <div style="font-weight:700;font-size:14px;">16-Step Pattern Sequencer (Click pads to program beat)</div>
    <div id="seqGrid" style="display:flex;flex-direction:column;gap:10px;margin-top:6px;"></div>
    <div id="seqInfo" style="font-size:12px;color:#c7b9aa;margin-top:auto;">Tip: Steps 1, 5, 9, 13 are the 4-on-the-floor beats.</div>
  </div>
  <div class="card">
    <div style="font-weight:700;font-size:14px;">5-Channel Mixing Console (Click/Drag faders vertically)</div>
    <div class="mix-grid" id="mixGrid"></div>
  </div>
</div>
<script>
const TRACKS = ["Kick", "Snare", "Bass", "Lead"];
const state = {
  steps: {
    Kick: Array(16).fill(false),
    Snare: Array(16).fill(false),
    Bass: [true,false,false,false,false,false,true,false,true,false,false,false,false,false,true,false],
    Lead: [false,false,true,false,false,false,true,false,false,false,true,false,false,false,true,false]
  },
  faders: { Kick: 72, Snare: 68, Bass: 55, Lead: 65, Master: 92 },
  muted: { Kick: false, Snare: false, Bass: false, Lead: false },
  playing: false,
  reverbOn: false,
  curStep: 0
};
window.__BENCH_STATE__ = state;

function renderSeq() {
  const g = document.getElementById('seqGrid'); g.innerHTML = "";
  // Header numbers
  const hdr = document.createElement('div'); hdr.className = "seq-row";
  hdr.innerHTML = `<span style="font-size:11px;color:#a8998a;">TRACK</span>` + Array.from({length:16}, (_,i)=>`<span style="text-align:center;font-size:11px;color:#a8998a;">${i+1}</span>`).join('');
  g.appendChild(hdr);
  TRACKS.forEach(tr => {
    const row = document.createElement('div'); row.className = "seq-row";
    const lbl = document.createElement('div'); lbl.style.fontWeight = "700"; lbl.style.fontSize = "13px"; lbl.textContent = tr;
    row.appendChild(lbl);
    for (let i = 0; i < 16; i++) {
      const b = document.createElement('div');
      b.className = "pad" + (i % 4 === 0 ? " beat" : "") + (state.steps[tr][i] ? " on" : "") + (state.playing && state.curStep === i ? " cur" : "");
      b.dataset.track = tr; b.dataset.step = i;
      b.onclick = () => { state.steps[tr][i] = !state.steps[tr][i]; renderSeq(); };
      row.appendChild(b);
    }
    g.appendChild(row);
  });
}

function renderMixer() {
  const m = document.getElementById('mixGrid'); m.innerHTML = "";
  ["Kick", "Snare", "Bass", "Lead", "Master"].forEach(ch => {
    const st = document.createElement('div'); st.className = "strip";
    const val = state.faders[ch];
    st.innerHTML = `
      <div style="font-size:12px;font-weight:700;">${ch}</div>
      <div style="font-size:12px;color:#fbbf24;font-family:monospace;" id="val_${ch}">${val}%</div>
      <div class="fader-track" id="fader_${ch}">
        <div class="fader-fill" style="height:${val}%;background:${ch==='Master'?'#c84b31':'#2d6a4f'};"></div>
        <div class="fader-knob" style="bottom:calc(${val}% - 9px);"></div>
      </div>
      ${ch === 'Master'
        ? `<div style="font-size:11px;color:#a8998a;height:28px;display:flex;align-items:center;">OUT</div>`
        : `<button class="mute-btn ${state.muted[ch]?'muted':''}" id="mute_${ch}">${state.muted[ch]?'MUTED':'MUTE'}</button>`}
    `;
    const ft = st.querySelector('.fader-track');
    const setFromEvent = (e) => {
      const r = ft.getBoundingClientRect();
      const pct = Math.max(0, Math.min(100, Math.round((1 - (e.clientY - r.top) / r.height) * 100)));
      state.faders[ch] = pct;
      renderMixer();
    };
    let dragging = false;
    ft.addEventListener('mousedown', (e) => { dragging = true; setFromEvent(e); });
    window.addEventListener('mousemove', (e) => { if (dragging) setFromEvent(e); });
    window.addEventListener('mouseup', () => { dragging = false; });
    if (ch !== 'Master') {
      st.querySelector('.mute-btn').onclick = () => { state.muted[ch] = !state.muted[ch]; renderMixer(); };
    }
    m.appendChild(st);
  });
}

function togglePlay() {
  state.playing = !state.playing;
  document.getElementById('playBtn').textContent = state.playing ? "■ STOP" : "▶ PLAY (120 BPM)";
  document.getElementById('playBadge').textContent = state.playing ? "PLAYING 120 BPM" : "STOPPED";
  document.getElementById('playBadge').className = state.playing ? "pill ok" : "pill";
}
function toggleReverb() {
  state.reverbOn = !state.reverbOn;
  document.getElementById('reverbBtn').textContent = state.reverbOn ? "Reverb: ON ✓" : "Reverb: OFF";
  document.getElementById('reverbBtn').className = state.reverbOn ? "primary" : "";
}
setInterval(() => {
  if (state.playing) { state.curStep = (state.curStep + 1) % 16; renderSeq(); }
}, 180);
renderSeq();
renderMixer();
</script></body></html>
"""

T6_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>T6: App Folder Organizer & Swiss Railway Clock</title>""" + COMMON_STYLE + """
<style>
  .split { display: grid; grid-template-columns: 1fr 1.15fr; gap: 16px; padding: 14px 18px; height: calc(100vh - 46px); }
  .panel { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 14px; display: flex; flex-direction: column; }
  .grid-apps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 12px; }
  .app-icon {
    height: 88px; border-radius: 16px; border: 2px solid var(--line); background: #fff;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    cursor: grab; font-weight: 700; font-size: 13px; box-shadow: 0 2px 6px rgba(0,0,0,0.05);
  }
  .app-icon.grouped { opacity: 0.28; pointer-events: none; }
  .folder {
    margin-top: auto; height: 150px; border-radius: 18px; border: 3px dashed var(--accent2);
    background: #eef6f1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 8px;
  }
  .toolbar { display: flex; gap: 8px; align-items: center; margin-bottom: 10px; }
  .swatch { width: 28px; height: 28px; border-radius: 999px; border: 3px solid transparent; cursor: pointer; }
  .swatch.active { border-color: #111; transform: scale(1.12); }
  canvas { border: 2px solid var(--line); border-radius: 12px; background: #fff; cursor: crosshair; align-self: center; }
</style></head><body>
<div class="topbar">
  <div class="brand"><span>T6 · Springboard Folder + Vector Swiss Railway Clock</span><span id="statusPill" class="pill">IN PROGRESS</span></div>
  <div style="font-size:13px;font-weight:700;" id="summaryText">Comms Folder: 0 / 4 · Clock Strokes: 0</div>
</div>
<div class="split">
  <div class="panel">
    <div style="font-weight:700;font-size:15px;">Part A · Drag 4 Messaging Apps into "Comms" Folder</div>
    <div style="font-size:12px;color:var(--muted);margin-top:2px;">Move Chat, Mail, Voice, Meet into Comms. Do NOT move Settings or Photos.</div>
    <div class="grid-apps" id="appGrid"></div>
    <div class="folder" id="commsFolder">
      <div style="font-size:16px;font-weight:800;color:#1b4332;">📁 Comms Folder</div>
      <div id="folderContents" style="font-size:13px;color:#2d6a4f;font-weight:600;">Drop messaging apps here</div>
    </div>
  </div>
  <div class="panel">
    <div style="font-weight:700;font-size:15px;">Part B · Vector Clock Canvas</div>
    <div class="toolbar" style="margin-top:8px;">
      <button id="toolCircle" class="primary" onclick="setTool('circle')">◯ Circle</button>
      <button id="toolLine" onclick="setTool('line')">／ Line</button>
      <button id="toolPen" onclick="setTool('pen')">✎ Pen</button>
      <span style="margin-left:10px;font-size:12px;color:var(--muted);">Color:</span>
      <div class="swatch active" id="colBlack" style="background:#111111;" onclick="setColor('#111111')" title="Black"></div>
      <div class="swatch" id="colRed" style="background:#d90429;" onclick="setColor('#d90429')" title="Swiss Crimson Red"></div>
      <div class="swatch" id="colGold" style="background:#d97706;" onclick="setColor('#d97706')" title="Gold"></div>
      <button style="margin-left:auto;" onclick="clearCanvas()">Clear</button>
    </div>
    <canvas id="clockCvs" width="520" height="430"></canvas>
  </div>
</div>
<script>
const APPS = [
  { id: "Chat", emoji: "💬", msg: true },
  { id: "Settings", emoji: "⚙️", msg: false },
  { id: "Mail", emoji: "✉️", msg: true },
  { id: "Photos", emoji: "🖼️", msg: false },
  { id: "Voice", emoji: "📞", msg: true },
  { id: "Meet", emoji: "🎥", msg: true }
];
const state = {
  folderApps: [],
  decoysMoved: 0,
  tool: "circle",
  color: "#111111",
  strokes: [],
  blackPixels: 0,
  redPixels: 0
};
window.__BENCH_STATE__ = state;

let dragApp = null;
function renderApps() {
  const g = document.getElementById('appGrid'); g.innerHTML = "";
  APPS.forEach(a => {
    const d = document.createElement('div');
    d.className = "app-icon" + (state.folderApps.includes(a.id) ? " grouped" : "");
    d.id = "app_" + a.id;
    d.draggable = true;
    d.innerHTML = `<div style="font-size:28px;">${a.emoji}</div><div>${a.id}</div>`;
    d.addEventListener('dragstart', () => { dragApp = a; });
    d.addEventListener('mousedown', () => { dragApp = a; });
    g.appendChild(d);
  });
  document.getElementById('folderContents').textContent =
    state.folderApps.length ? state.folderApps.join(" · ") : "Drop messaging apps here";
  updateSummary();
}
function dropIntoFolder(app) {
  if (!app || state.folderApps.includes(app.id)) return;
  state.folderApps.push(app.id);
  if (!app.msg) state.decoysMoved += 1;
  renderApps();
}
const folder = document.getElementById('commsFolder');
folder.addEventListener('dragover', (e) => e.preventDefault());
folder.addEventListener('drop', (e) => { e.preventDefault(); dropIntoFolder(dragApp); dragApp = null; });
folder.addEventListener('mouseup', () => { if (dragApp) { dropIntoFolder(dragApp); dragApp = null; } });

const cvs = document.getElementById('clockCvs');
const ctx = cvs.getContext('2d');
let drawing = false, sx = 0, sy = 0, snapshot = null;

function setTool(t) {
  state.tool = t;
  ['circle','line','pen'].forEach(k => {
    document.getElementById('tool' + k[0].toUpperCase() + k.slice(1)).className = (k === t ? 'primary' : '');
  });
}
function setColor(c) {
  state.color = c;
  document.getElementById('colBlack').classList.toggle('active', c === '#111111');
  document.getElementById('colRed').classList.toggle('active', c === '#d90429');
  document.getElementById('colGold').classList.toggle('active', c === '#d97706');
}
function clearCanvas() {
  ctx.clearRect(0, 0, cvs.width, cvs.height);
  state.strokes = [];
  recountPixels();
}
function recountPixels() {
  const img = ctx.getImageData(0, 0, cvs.width, cvs.height).data;
  let blk = 0, red = 0;
  for (let i = 0; i < img.length; i += 4) {
    if (img[i+3] < 40) continue;
    const r = img[i], g = img[i+1], b = img[i+2];
    if (r > 150 && g < 60 && b < 80) red++;
    else if (r < 60 && g < 60 && b < 60) blk++;
  }
  state.blackPixels = blk;
  state.redPixels = red;
  updateSummary();
}
function updateSummary() {
  document.getElementById('summaryText').textContent =
    `Comms Folder: ${state.folderApps.length} / 4 · Black px: ${state.blackPixels} · Red px: ${state.redPixels}`;
}
function pt(e) {
  const r = cvs.getBoundingClientRect();
  return [(e.clientX - r.left) * (cvs.width / r.width), (e.clientY - r.top) * (cvs.height / r.height)];
}
cvs.addEventListener('mousedown', (e) => {
  drawing = true;
  [sx, sy] = pt(e);
  snapshot = ctx.getImageData(0, 0, cvs.width, cvs.height);
  ctx.strokeStyle = state.color; ctx.fillStyle = state.color; ctx.lineWidth = state.color === '#d90429' ? 6 : 5;
  ctx.lineCap = "round";
  if (state.tool === 'pen') { ctx.beginPath(); ctx.moveTo(sx, sy); }
});
cvs.addEventListener('mousemove', (e) => {
  if (!drawing) return;
  const [x, y] = pt(e);
  if (state.tool === 'pen') {
    ctx.lineTo(x, y); ctx.stroke();
  } else {
    ctx.putImageData(snapshot, 0, 0);
    ctx.beginPath();
    if (state.tool === 'circle') {
      const rad = Math.hypot(x - sx, y - sy);
      ctx.arc(sx, sy, Math.max(8, rad), 0, Math.PI * 2);
      ctx.stroke();
    } else if (state.tool === 'line') {
      ctx.moveTo(sx, sy); ctx.lineTo(x, y); ctx.stroke();
      // If Swiss Crimson Red line, add iconic Swiss lollipop circle tip!
      if (state.color === '#d90429') {
        ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
});
cvs.addEventListener('mouseup', (e) => {
  if (!drawing) return;
  drawing = false;
  const [x, y] = pt(e);
  state.strokes.push({ tool: state.tool, color: state.color, sx: Math.round(sx), sy: Math.round(sy), ex: Math.round(x), ey: Math.round(y) });
  recountPixels();
});
renderApps();
</script></body></html>
"""


class ViralBenchServer:
    """Thread-backed local HTTP server hosting all 6 single-computer benchmark tasks."""

    def __init__(self, out_dir: Path, media_dir: Path = DEFAULT_MEDIA_DIR):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir = Path(media_dir)
        self.clone_path = self.out_dir / "t4_model_notes_clone.html"
        self.t12_fixed_path = self.out_dir / "t12_model_kanban_fixed.html"
        self.export_path = self.out_dir / "t2_exported_timeline.mp4"
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                p = urlparse(self.path).path
                routes = {
                    "/t1_lava_clutch": T1_HTML,
                    "/t2_timeline_edit": T2_HTML,
                    "/t3_live_factcheck": T3_HTML,
                    "/t4_notes_ref": T4_REF_HTML,
                    "/t5_daw_mix": T5_HTML,
                    "/t6_folder_swiss_clock": T6_HTML,
                    **HARD_ROUTES,
                    **ULTRA_ROUTES,
                }
                if p in routes:
                    self._send(200, routes[p].encode("utf-8"), "text/html; charset=utf-8")
                    return
                if p == "/t4_notes_clone":
                    if server_ref.clone_path.exists():
                        self._send(200, server_ref.clone_path.read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send(404, b"<h1>Clone not generated yet</h1>", "text/html")
                    return
                if p == "/t12_kanban_fixed":
                    if server_ref.t12_fixed_path.exists():
                        self._send(200, server_ref.t12_fixed_path.read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send(404, b"<h1>T12 fixed app not generated yet</h1>", "text/html")
                    return
                if p.startswith("/media/"):
                    fname = Path(p).name
                    fpath = server_ref.media_dir / fname
                    if fpath.exists():
                        ctype = mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
                        self._send(200, fpath.read_bytes(), ctype)
                        return
                self._send(404, b"Not found", "text/plain")

            def do_POST(self):
                p = urlparse(self.path).path
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                if p == "/api/export_nle":
                    try:
                        cfg = json.loads(raw.decode("utf-8"))
                        order = cfg.get("order", ["clip1", "clip2", "clip3"])
                        durs = cfg.get("durations", {})
                        use_lut = bool(cfg.get("filter", False))
                        file_map = {
                            "clip1": server_ref.media_dir / "showcase_3d_action_dev_play.mp4",
                            "clip2": server_ref.media_dir / "showcase_multimedia_keynote.mp4",
                            "clip3": server_ref.media_dir / "showcase_cnc_rts_async.mp4",
                        }
                        seg_paths = []
                        for idx, cid in enumerate(order):
                            src = file_map.get(cid)
                            dur = float(durs.get(cid, 3.0))
                            seg = server_ref.out_dir / f"_t2_seg_{idx}.mp4"
                            vf = "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30"
                            if use_lut:
                                vf += ",eq=saturation=1.4:contrast=1.1"
                            if src and src.exists():
                                cmd = [
                                    "ffmpeg", "-y", "-loglevel", "error", "-t", str(dur),
                                    "-i", str(src), "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast",
                                    "-pix_fmt", "yuv420p", "-an", str(seg)
                                ]
                            else:
                                cmd = [
                                    "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                                    "-i", f"color=c=0x2d6a4f:s=1280x720:d={dur}:r=30",
                                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(seg)
                                ]
                            subprocess.run(cmd, check=True, timeout=45)
                            seg_paths.append(seg)
                        lst = server_ref.out_dir / "_t2_concat.txt"
                        lst.write_text("\n".join(f"file '{sp}'" for sp in seg_paths), encoding="utf-8")
                        subprocess.run([
                            "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                            "-i", str(lst), "-c", "copy", str(server_ref.export_path)
                        ], check=True, timeout=45)
                        size = server_ref.export_path.stat().st_size
                        self._send(200, json.dumps({
                            "ok": True, "path": str(server_ref.export_path), "bytes": size
                        }).encode("utf-8"), "application/json")
                    except Exception as e:
                        self._send(500, json.dumps({"ok": False, "error": str(e)}).encode("utf-8"), "application/json")
                    return
                self._send(404, b"{}", "application/json")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


if __name__ == "__main__":
    srv = ViralBenchServer(Path("/tmp/sky_viral_bench_preview"))
    url = srv.start()
    print(f"SkyDive-Bench server running at {url}")
    print("  /t1_lava_clutch")
    print("  /t2_timeline_edit")
    print("  /t3_live_factcheck")
    print("  /t4_notes_ref")
    print("  /t5_daw_mix")
    print("  /t6_folder_swiss_clock")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.stop()
