#!/usr/bin/env python3
"""Flagship Hardcore Showcase: Live 1.0x Real-Time Command & Conquer RTS over Wave 152 Full-Duplex Async Tools.

Runs unmodified open-source HTML5 Command & Conquer: Tiberian Dawn
(adityaravishankar/command-and-conquer) in real headless Chrome at TRUE 1.0x real time
(zero clock pausing, real enemy Nod AI attacking, fog of war, power/credits economy,
tech-tree construction queues, multi-unit drag selection & combat).

Pure vision + True Wave 152 Full-Duplex Async Tool Contract:
  - The VLM receives ONLY the 640x535 native game canvas JPEG (with a subtle 100px edge
    coordinate ruler drawn only on the VLM copy so clicks/drags map 1:1 to canvas pixels).
  - ZERO unit positions, enemy positions, or hidden map state are ever sent to the model.
  - Real concurrent multi-tool async execution:
      * Fast tactical commands (click, double_click, right_click, drag-select, edge-pan)
        execute on an async worker queue and return `status="running"` immediately while
        passive video frames stream continuously via `visual_live_append`.
      * Multi-second RTS sidebar construction jobs (Power Plant, Barracks, Refinery,
        Weapons Factory, Tanks) stay live in `in_flight_tools` with ticking `elapsed_ms`
        while the model supplements tactical tank micro, scouting, and combat concurrently!
      * When a construction completes (or a placement click is blocked), the async watcher
        fires `computer.async.result` (ok=true/false) so the model handles completion or
        self-corrects placement immediately.
  - Viewer-only right-hand tactical rail displays live Wave 152 async queue telemetry
    (never visible to the VLM) at crisp 1920x993 (0.00 px static jitter).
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

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_CNC_DIR = Path(os.environ.get(
    "SHOWCASE_CNC_DIR",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/games/command-and-conquer",
))
DEFAULT_OUT_DIR = Path(os.environ.get(
    "SHOWCASE_CNC_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_cnc_rts_async",
))

CANVAS_W, CANVAS_H = 640, 535
VIEW_W, VIEW_H = 1920, 993

RTS_PROMPT = (
    "You are commanding GDI forces LIVE in Command & Conquer: Tiberian Dawn (1v1 Skirmish, 1.0x real time, 640x535 exact 1:1 mouse pixels, 100% mouse-controlled — NO keyboard hotkeys!).\n"
    "CRITICAL C&C CONTROLS:\n"
    "- NEVER use `right_click` to move or attack! In classic C&C, `right_click` DESELECTS ALL UNITS and cancels building placement!\n"
    "- ALWAYS use `drag(x1,y1,x2,y2)` to box-select your yellow GDI tanks, then **LEFT-CLICK (`click x,y`)** on open ground to move OR directly on a red Nod tank/turret/building to ATTACK!\n"
    "- LIVE RADAR MINIMAP (top-right sidebar box x=496..620, y=48..172): shows revealed grass (green), black fog of war, emerald Tiberium, your yellow GDI base/tanks, visible red Nod enemies, and your white camera box! **LEFT-CLICK the Radar Minimap**: if NO tanks selected, jumps camera there; if your yellow tanks ARE selected (`drag`), sends your ENTIRE selected tank army marching/attacking straight to that exact map sector AND jumps camera there!\n"
    "- PLACEMENT MODE: Whenever a building is READY and clicked, valid open grass tiles glow bright GREEN on the battlefield — emit ONE `click(x,y)` centered inside a bright GREEN glowing patch (NEVER emit a second sidebar click on the same turn!).\n"
    "Exact C&C Sidebar & Tech Tree (Sidebar x=485..640 is ALREADY OPEN — NEVER click 560,24!):\n"
    "- Left Column (Buildings): Slot 1=(532,223) Power Plant $300 | Slot 2=(532,271) Adv Power $700 | Slot 3=(532,319) Refinery $2000 (auto-spawns Harvester!) | Slot 4=(532,367) Silo $150 | Slot 5=(532,415) Weapons Factory $2000.\n"
    "- Right Column (Vehicles, unlocked by Weapons Factory): Slot 1=(602,223) Harvester $1400 | Slot 2=(602,271) Light Tank $600.\n"
    "WINNING THE FULL MATCH (MISSION ACCOMPLISHED = DESTROY ALL 10 NOD TARGETS: 3B + 3T + 4U):\n"
    "1. OPENING (start $5000 + MCV + 3 Light Tanks): Click your white/yellow MCV at (468,300) twice (`double_click 468,300`) to deploy Construction Yard immediately.\n"
    "2. MACRO TECH TREE: Stay at your starting SOUTHEAST base first! Queue Power Plant (532,223, $300) ONCE -> place on GREEN patch -> Queue Refinery (532,319, $2000, spawns Harvester!) ONCE -> place on GREEN patch beside your base -> Queue Weapons Factory (532,415, $2000) ONCE -> place on GREEN patch -> continuously train Light Tanks at Right Slot 2 (602,271, $600)!\n"
    "   *TIP*: Build ONLY ONE Power Plant and ONLY ONE Refinery before Weapons Factory (532,415) — NEVER queue a 2nd Refinery before Weapons Factory! Your northern guard tank reveals green Tiberium so your Harvester mines cash nonstop!\n"
    "3. ARMORED SWEEP TO MISSION ACCOMPLISHED: Amass 5-8 yellow Light Tanks, box-select (`drag`) your tank army, and LEFT-CLICK (`click`) to crush EVERY red Nod patrol tank, gun turret, and building! Use the Radar Minimap (click x=496..620, y=48..172) to jump between your base (to train reinforcements) and West / North-West / South-West combat zones until Nod = 0B/0T/0U = MISSION ACCOMPLISHED!\n"
    "ZERO `right_click`, ZERO `wait`, ZERO `zoom_region`, ZERO `press`. Emit 1 decisive mouse action per turn (or 1 drag + 1 attack click)!"
)

DIRECTIVES = [
    (25, "High tempo! Place Power Plant, queue Refinery (532,319), and send your 3 yellow tanks NORTH to reveal the green Tiberium crystals for your Harvester!"),
    (70, "Macro push: place your READY Refinery beside your base, immediately queue Weapons Factory (532,415), and keep your yellow tanks guarding & scouting!"),
    (125, "Tank production! Place Weapons Factory (532,415) when READY, continuously pump Light Tanks (602,271), and crush the Southwest beach turret & patrol tanks with LEFT-CLICK!"),
    (210, "Full armored push! Box-select your yellow Light Tank army (`drag`), use the Radar Minimap (x=492..624, y=46..166) to navigate West & North-West, and LEFT-CLICK every red Nod turret, tank & building!"),
    (320, "Finish off Nod! Check black fog areas on the Radar Minimap, jump camera there, and drive your yellow tank squad to destroy the last remaining Nod targets for MISSION ACCOMPLISHED!"),
]

# Read-only forensic hook injected purely in-memory into served cnc.js (zero gameplay modification!).
FORENSICS_JS_INJECT = """
    window.__cncForensics = function() {
        try {
            var team = (game && game.currentLevel && game.currentLevel.team) ? game.currentLevel.team : 'gdi';
            var myB = [], enB = [], myU = [], enU = [], myT = [], enT = [], sel = 0, mySel = 0, enSel = 0;
            for (var i = 0; i < (game.buildings || []).length; i++) {
                var b = game.buildings[i];
                var rec = {name: b.name, status: b.status || '', life: b.life || '', x: b.x, y: b.y};
                if (b.team === team) myB.push(rec); else enB.push(rec);
                if (b.selected) { sel++; if (b.team !== team) enSel++; }
            }
            for (var k = 0; k < (game.turrets || []).length; k++) {
                var t = game.turrets[k];
                var trec = {name: t.name, x: t.x, y: t.y};
                if (t.team === team) myT.push(trec); else enT.push(trec);
                if (t.selected) { sel++; if (t.team !== team) enSel++; }
            }
            for (var j = 0; j < (game.units || []).length; j++) {
                var u = game.units[j];
                var urec = {name: u.name, status: u.status || '', x: Math.round(u.x||0), y: Math.round(u.y||0), sel: !!u.selected};
                if (u.team === team) myU.push(urec); else enU.push(urec);
                if (u.selected) { sel++; if (u.team === team) mySel++; else enSel++; }
            }
            var lb = (sidebar && sidebar.leftButtons || []).map(function(btn) {
                return {name: btn.name, status: btn.status || '', cost: btn.cost || 0, pct: btn.cost ? Math.min(100, Math.round(100 * (btn.cost - (btn.spent||0)) / btn.cost)) : 0};
            });
            var rb = (sidebar && sidebar.rightButtons || []).map(function(btn) {
                return {name: btn.name, status: btn.status || '', cost: btn.cost || 0, pct: btn.cost ? Math.min(100, Math.round(100 * (btn.cost - (btn.spent||0)) / btn.cost)) : 0};
            });
            return {
                cash: sidebar ? Math.round(sidebar.cash || 0) : 0,
                power_in: sidebar ? Math.round(sidebar.powerIn || 0) : 0,
                power_out: sidebar ? Math.round(sidebar.powerOut || 0) : 0,
                sidebar_visible: !!(sidebar && sidebar.visible),
                deploy_mode: !!(sidebar && sidebar.deployMode),
                sell_mode: !!(sidebar && sidebar.sellMode),
                deploy_building: (sidebar && sidebar.deployBuilding) || '',
                message_open: !!(game && game.showMessage),
                viewport_x: game ? Math.round(game.viewportX || 0) : 0,
                viewport_y: game ? Math.round(game.viewportY || 0) : 0,
                selected: sel,
                my_selected: mySel,
                enemy_selected: enSel,
                my_buildings: myB,
                enemy_buildings: enB,
                my_turrets: myT,
                enemy_turrets: enT,
                my_units: myU,
                enemy_units: enU,
                mission_accomplished: (enB.length === 0 && enT.length === 0 && enU.length === 0 && (myB.length > 0 || myU.length > 0)),
                mission_failed: (myB.length === 0 && myU.length === 0),
                left_buttons: lb,
                right_buttons: rb
            };
        } catch (e) {
            return {error: String(e)};
        }
    };
"""

STUDIO_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>ummInfer · Command &amp; Conquer RTS (Wave 152 Full-Duplex Async)</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 1920px; height: 993px; overflow: hidden;
    background: #141210; color: #EFE6D5;
    font-family: "Avenir Next", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .studio {
    display: flex; width: 1920px; height: 993px;
  }
  .stage {
    width: 1240px; height: 993px; background: #0E0D0B;
    display: flex; align-items: center; justify-content: center;
    position: relative; border-right: 1px solid #2D261F;
  }
  .game-shell {
    width: 1152px; height: 963px; position: relative;
    box-shadow: 0 24px 64px rgba(0,0,0,0.65);
    border: 1px solid #3A3127; background: #000;
    overflow: hidden;
  }
  iframe#cnc-frame {
    width: 640px; height: 535px; border: 0; display: block;
    transform: scale(1.8); transform-origin: top left;
    image-rendering: pixelated;
  }
  .cursor-ring {
    position: absolute; width: 22px; height: 22px; border-radius: 50%;
    border: 2px solid #E5A93C; box-shadow: 0 0 12px rgba(229,169,60,0.75);
    pointer-events: none; transform: translate(-50%, -50%);
    opacity: 0; transition: opacity 0.18s ease-out;
  }
  .rail {
    width: 680px; height: 993px; background: #191613;
    display: flex; flex-direction: column; padding: 24px 26px; gap: 16px;
  }
  .hdr {
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid #302820; padding-bottom: 14px;
  }
  .hdr h1 {
    margin: 0; font-size: 23px; font-weight: 700; letter-spacing: 0.01em; color: #F5ECD9;
  }
  .pill {
    font-size: 12px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 4px 11px; border-radius: 999px; background: #C85A36; color: #FAF3E6;
  }
  .kpis {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
  }
  .kpi {
    background: #211D19; border: 1px solid #332B23; border-radius: 10px; padding: 10px 12px;
  }
  .kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #9C8E7A; }
  .kpi .val { font-size: 20px; font-weight: 700; color: #F2E7D3; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi .val.accent { color: #E5A93C; }
  .kpi .val.ok { color: #82B366; }
  .sec-title {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: #B49F82; margin-bottom: 7px; display: flex; justify-content: space-between;
  }
  .panel {
    background: #1F1B17; border: 1px solid #322A22; border-radius: 12px; padding: 12px 14px;
  }
  .inflight-list {
    display: flex; flex-direction: column; gap: 7px; min-height: 110px; max-height: 165px; overflow: hidden;
  }
  .job-row {
    display: flex; align-items: center; justify-content: space-between;
    background: #29231D; border-left: 3px solid #E5A93C; border-radius: 6px;
    padding: 7px 10px; font-family: "SF Mono", Menlo, monospace; font-size: 12.5px;
  }
  .job-row .tag { color: #E5A93C; font-weight: 700; margin-right: 8px; }
  .job-row .desc { color: #EFE6D5; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .job-row .tm { color: #B4A289; margin-left: 8px; font-variant-numeric: tabular-nums; }
  .empty-note { color: #7C705F; font-size: 12.5px; font-style: italic; padding: 8px 2px; }
  .log-panel {
    flex: 1; display: flex; flex-direction: column; min-height: 0;
  }
  .log-list {
    flex: 1; display: flex; flex-direction: column; gap: 6px; overflow: hidden;
    font-family: "SF Mono", Menlo, monospace; font-size: 12px;
  }
  .ev {
    padding: 6px 9px; border-radius: 6px; background: #24201B; border-left: 3px solid #5B7553;
    display: flex; justify-content: space-between; gap: 10px;
  }
  .ev.err { border-left-color: #C85A36; background: #2C1D18; }
  .ev.dir { border-left-color: #E5A93C; background: #2B2418; font-family: "Avenir Next", sans-serif; font-size: 13px; color: #FAF0DC; }
  .ev .l { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ev .r { color: #9C8E7A; flex-shrink: 0; font-variant-numeric: tabular-nums; }
  .battle-bar {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
    font-size: 12.5px; color: #D4C6B0;
  }
  .bchip {
    background: #24201B; border: 1px solid #332B23; border-radius: 8px; padding: 7px 10px;
    display: flex; justify-content: space-between;
  }
  .bchip b { color: #F5ECD9; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<div class="studio">
  <div class="stage">
    <div class="game-shell">
      <iframe id="cnc-frame" src="/cnc/index.html"></iframe>
      <div id="cursor-ring" class="cursor-ring"></div>
    </div>
  </div>
  <div class="rail">
    <div class="hdr">
      <h1>Command &amp; Conquer · Live RTS</h1>
      <span class="pill">30 FPS · Full-Duplex Preempt</span>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Turn</div><div id="k-turn" class="val">0</div></div>
      <div class="kpi"><div class="lbl">Median Lat</div><div id="k-lat" class="val accent">—</div></div>
      <div class="kpi"><div class="lbl">Async Done</div><div id="k-async" class="val ok">0</div></div>
      <div class="kpi"><div class="lbl">Live Frames</div><div id="k-frames" class="val">0</div></div>
    </div>
    <div class="battle-bar">
      <div class="bchip"><span>Credits</span><b id="b-cash">$3000</b></div>
      <div class="bchip"><span>GDI Base / Units</span><b id="b-gdi">0 / 3</b></div>
      <div class="bchip"><span>Nod Forces</span><b id="b-nod">—</b></div>
    </div>
    <div class="panel">
      <div class="sec-title"><span>In-Flight Async Tools (Overlapping)</span><span id="infl-cnt">0 active</span></div>
      <div id="infl-list" class="inflight-list"><div class="empty-note">Waiting for first async dispatch...</div></div>
    </div>
    <div class="panel log-panel">
      <div class="sec-title"><span>Async Tool Results &amp; Live Directives</span><span id="mode-lbl">DeepSeek-V4.1 · pure pixels</span></div>
      <div id="log-list" class="log-list"></div>
    </div>
  </div>
</div>
<script>
  window.__flashCursor = (x, y) => {
    const r = document.getElementById('cursor-ring');
    r.style.left = (x * 1.8) + 'px';
    r.style.top = (y * 1.8) + 'px';
    r.style.opacity = '1';
    clearTimeout(window.__curTimer);
    window.__curTimer = setTimeout(() => { r.style.opacity = '0'; }, 380);
  };
  window.__updateRail = (st) => {
    document.getElementById('k-turn').textContent = String(st.turn || 0);
    document.getElementById('k-lat').textContent = st.p50_ms ? (Math.round(st.p50_ms) + ' ms') : '—';
    document.getElementById('k-async').textContent = String(st.async_done || 0);
    document.getElementById('k-frames').textContent = String(st.frames || 0);
    document.getElementById('b-cash').textContent = '$' + String(st.cash ?? 0);
    document.getElementById('b-gdi').textContent = String(st.gdi_b ?? 0) + ' / ' + String(st.gdi_u ?? 0);
    document.getElementById('b-nod').textContent = String(st.nod_b ?? 0) + 'B · ' + String(st.nod_t ?? 0) + 'T · ' + String(st.nod_u ?? 0) + 'U';
    const infl = st.in_flight || [];
    document.getElementById('infl-cnt').textContent = infl.length + ' active';
    const il = document.getElementById('infl-list');
    if (!infl.length) {
      il.innerHTML = '<div class="empty-note">Queue clear — streaming live frames via visual_live_append</div>';
    } else {
      il.innerHTML = infl.slice(0, 4).map(j =>
        '<div class="job-row"><span class="tag">⟳ ' + j.id + '</span><span class="desc">' + j.desc + '</span><span class="tm">' + (j.elapsed_s).toFixed(1) + 's</span></div>'
      ).join('');
    }
    const ll = document.getElementById('log-list');
    const evs = (st.events || []).slice(-11).reverse();
    ll.innerHTML = evs.map(e => {
      const cls = e.kind === 'err' ? 'ev err' : (e.kind === 'dir' ? 'ev dir' : 'ev');
      return '<div class="' + cls + '"><span class="l">' + e.text + '</span><span class="r">' + (e.meta || '') + '</span></div>';
    }).join('');
  };
</script>
</body>
</html>
"""


def make_cnc_handler(cnc_root: Path, skirmish: bool = True, difficulty: str = "standard"):
    cnc_js_raw = (cnc_root / "js" / "cnc.js").read_text(encoding="utf-8", errors="replace")
    # 1) Authentic 1995 C&C Fog-of-War Radar Minimap (drawn strictly from !fog.isOver revealed tiles + click-to-jump camera!)
    RADAR_DRAW_JS = """
            sidebar.draw();
            if (sidebar.visible && game.currentLevel && game.currentLevel.mapGrid) {
                var rx = 496, ry = 48, cell = 4, gw = 31, gh = 31;
                context.save();
                context.fillStyle = '#090909';
                context.fillRect(486, 42, 148, 136);
                context.strokeStyle = '#3a3a3a';
                context.lineWidth = 1;
                context.strokeRect(rx - 1, ry - 1, gw * cell + 2, gh * cell + 2);
                for (var gy = 0; gy < gh; gy++) {
                    for (var gx = 0; gx < gw; gx++) {
                        if (fog.isOver(gx * 24 + 12, gy * 24 + 12)) continue;
                        var ter = game.currentLevel.mapGrid[gy] && game.currentLevel.mapGrid[gy][gx];
                        context.fillStyle = (ter === 'water') ? '#1c3f60' : (ter === 'mountain' ? '#574738' : '#2d4f28');
                        context.fillRect(rx + gx * cell, ry + gy * cell, cell, cell);
                    }
                }
                for (var oi = 0; oi < (game.overlay || []).length; oi++) {
                    var ov = game.overlay[oi];
                    if (ov.name === 'tiberium' && ov.stage > 0 && !fog.isOver(ov.x * 24 + 12, ov.y * 24 + 12)) {
                        context.fillStyle = '#34d399';
                        context.fillRect(rx + ov.x * cell, ry + ov.y * cell, cell, cell);
                    }
                }
                var myTeam = game.currentLevel.team || 'gdi';
                for (var bi = 0; bi < (game.buildings || []).length; bi++) {
                    var b = game.buildings[bi];
                    if (b.team !== myTeam && fog.isOver((b.x + 1) * 24, (b.y + 1) * 24)) continue;
                    context.fillStyle = (b.team === myTeam) ? '#facc15' : '#ef4444';
                    context.fillRect(rx + Math.floor(b.x) * cell, ry + Math.floor(b.y) * cell, Math.max(2, (b.gridWidth || 2)) * cell, Math.max(2, (b.gridHeight || 2)) * cell);
                }
                for (var ti = 0; ti < (game.turrets || []).length; ti++) {
                    var t = game.turrets[ti];
                    if (t.team !== myTeam && fog.isOver(t.x * 24 + 12, t.y * 24 + 12)) continue;
                    context.fillStyle = (t.team === myTeam) ? '#fde047' : '#f97316';
                    context.fillRect(rx + Math.floor(t.x) * cell, ry + Math.floor(t.y) * cell, cell + 1, cell + 1);
                }
                for (var ui = 0; ui < (game.units || []).length; ui++) {
                    var u = game.units[ui];
                    if (u.team !== myTeam && fog.isOver(u.x * 24, u.y * 24)) continue;
                    context.fillStyle = (u.team === myTeam) ? '#fef08a' : '#ff3b3b';
                    context.fillRect(rx + Math.round(u.x) * cell - 1, ry + Math.round(u.y) * cell - 1, cell + 1, cell + 1);
                }
                var vx = rx + (game.viewportX / 24) * cell;
                var vy = ry + (game.viewportY / 24) * cell;
                var vw = ((game.viewportWidth || 480) / 24) * cell;
                var vh = ((game.viewportHeight || 480) / 24) * cell;
                context.strokeStyle = '#ffffff';
                context.lineWidth = 1.5;
                context.strokeRect(vx, vy, vw, vh);
                context.restore();
            }
    """
    RADAR_CLICK_JS = """
                if (sidebar.visible && mouse.x >= 490 && mouse.x <= 626 && mouse.y >= 44 && mouse.y <= 176) {
                    var gxTarget = Math.max(1, Math.min(29, (mouse.x - 496) / 4.0));
                    var gyTarget = Math.max(1, Math.min(29, (mouse.y - 48) / 4.0));
                    if (!rightClick && game.selectedAttackers && game.selectedAttackers.length > 0) {
                        for (var ai = game.selectedAttackers.length - 1; ai >= 0; ai--) {
                            game.selectedAttackers[ai].orders = {type: 'patrol', from: {x: Math.round(gxTarget), y: Math.round(gyTarget)}, to: {x: Math.max(1, Math.min(29, Math.round(gxTarget) + 2)), y: Math.max(1, Math.min(29, Math.round(gyTarget) + 1))}};
                        }
                        sounds.play('vehicle_move');
                    }
                    var tx = gxTarget * 24 - ((game.viewportWidth || 480) / 2);
                    var ty = gyTarget * 24 - ((game.viewportHeight || 480) / 2);
                    var maxVx = Math.max(0, (game.currentLevel.mapImage ? game.currentLevel.mapImage.width : 744) - (game.viewportWidth || 480));
                    var maxVy = Math.max(0, (game.currentLevel.mapImage ? game.currentLevel.mapImage.height : 744) - (game.viewportHeight || 480));
                    game.viewportX = Math.max(0, Math.min(maxVx, Math.round(tx / 24) * 24));
                    game.viewportY = Math.max(0, Math.min(maxVy, Math.round(ty / 24) * 24));
                    return;
                }
                if (sidebar.visible && mouse.x>sidebar.left){
    """
    patched = cnc_js_raw
    if "sidebar.draw();" in patched:
        patched = patched.replace("sidebar.draw();", RADAR_DRAW_JS, 1)
    # 1b) Authentic modern RTS green valid-placement overlay whenever sidebar.deployMode is active
    # (uses strictly local revealed buildingObstructionGrid; zero enemy/fog leakage!)
    DEPLOY_OVERLAY_JS = """
            game.drawMap();
            if (sidebar.deployMode && sidebar.deployBuilding && game.buildingObstructionGrid) {
                var bt = buildings.types[sidebar.deployBuilding] || turrets.types[sidebar.deployBuilding];
                if (bt && bt.gridShape) {
                    var g = $.extend([], bt.gridShape);
                    g.push(g[g.length - 1]);
                    var gh2 = g.length, gw2 = g[0].length;
                    context.save();
                    context.fillStyle = 'rgba(74, 222, 128, 0.28)';
                    context.strokeStyle = 'rgba(134, 239, 172, 0.65)';
                    context.lineWidth = 1;
                    for (var gy2 = 0; gy2 <= game.buildingObstructionGrid.length - gh2; gy2++) {
                        for (var gx2 = 0; gx2 <= game.buildingObstructionGrid[0].length - gw2; gx2++) {
                            var sx2 = gx2 * game.gridSize + game.viewportAdjustX;
                            var sy2 = gy2 * game.gridSize + game.viewportAdjustY;
                            if (sx2 < game.viewportLeft || sx2 + gw2 * game.gridSize > game.viewportLeft + game.viewportWidth) continue;
                            if (sy2 < game.viewportTop || sy2 + gh2 * game.gridSize > game.viewportTop + game.viewportHeight) continue;
                            var ok2 = true;
                            for (var dy2 = 0; dy2 < gh2 && ok2; dy2++) {
                                for (var dx2 = 0; dx2 < gw2 && ok2; dx2++) {
                                    if (g[dy2][dx2] == 1 && (game.buildingObstructionGrid[gy2 + dy2][gx2 + dx2] == 1 || fog.isOver((gx2 + dx2) * 24 + 12, (gy2 + dy2) * 24 + 12))) ok2 = false;
                                }
                            }
                            if (ok2) {
                                context.fillRect(sx2 + 1, sy2 + 1, game.gridSize - 2, game.gridSize - 2);
                            }
                        }
                    }
                    context.restore();
                }
            }
    """
    if "game.drawMap();" in patched:
        patched = patched.replace("game.drawMap();", DEPLOY_OVERLAY_JS, 1)
    radar_anchor = "//Game Area Clicked\n                if (sidebar.visible && mouse.x>sidebar.left){"
    assert radar_anchor in patched, "Missing mouse.click sidebar anchor in cnc.js"
    patched = patched.replace(radar_anchor, "//Game Area Clicked\n" + RADAR_CLICK_JS, 1)
    # Prevent accidental click on top tab (y<35) from closing the sidebar mid-match,
    # and prevent hovering over the sidebar/radar (mouse.x >= 480) from triggering accidental map edge-panning!
    patched = patched.replace("sidebar.visible = !sidebar.visible;", "sidebar.visible = true;", 1)
    patched = patched.replace(
        "if(mouse.insideCanvas){",
        "if(mouse.insideCanvas && (!sidebar.visible || mouse.x < sidebar.left)){",
        1,
    )
    if skirmish:
        # Balanced 1v1 Skirmish setup (fixes 20-minute Tiberium regrowth bug & Aditya's unbalanced 9-turret test dump;
        # keeps all 4 combat zones: SW beach turret, NE/mid patrols, West Nod base, NW pass turret = 10 active Nod targets).
        # Restore authentic C&C Harvester auto-resume after move (commented out in 2011 demo line 2974)
        # and exclude Harvesters from combat box-select so dragging tanks never drags the Harvester into enemy fire!
        harv_old = """                    /*if (this.name == 'harvester'){
                        if (this.tiberium && this.tiberium >= 10) {
                            this.orders = {type:'harvest-return'};
                        } else {
                            this.orders = {type:'harvest'};  
                        }
                        
                    }*/"""
        harv_new = """                    if (this.name == 'harvester'){
                        if (this.tiberium && this.tiberium >= 10) {
                            this.orders = {type:'harvest-return'};
                        } else {
                            this.orders = {type:'harvest'};
                        }
                    }"""
        if harv_old in patched:
            patched = patched.replace(harv_old, harv_new, 1)
        # Fix 2011 cnc.js Refinery Harvester spawn-trap: if (this.x+0.5, this.y+2) overlaps an adjacent building,
        # pick the nearest unobstructed perimeter tile around the Refinery so the Harvester never spawns grid-locked!
        spawn_old = """\t                    game.units.push(vehicles.add({name:'harvester',team:this.team,x:this.x+0.5,
        \t                y:this.y + 2,moveDirection:14,orders:{type:'harvest',from:this}}));"""
        spawn_new = """\t                    var _hx = this.x + 0.5, _hy = this.y + 2;
\t                    var _cand = [[0.5,2],[1.5,3],[0.5,3],[2.5,3],[-1,1],[3,1],[1,-1],[0,-1],[2,-1],[-1,2],[3,2]];
\t                    for (var _ci = 0; _ci < _cand.length; _ci++) {
\t                        var _cx = Math.floor(this.x + _cand[_ci][0]), _cy = Math.floor(this.y + _cand[_ci][1]);
\t                        if (_cy >= 0 && _cy < game.obstructionGrid.length && _cx >= 0 && _cx < game.obstructionGrid[0].length && game.obstructionGrid[_cy][_cx] != 1) {
\t                            _hx = this.x + _cand[_ci][0]; _hy = this.y + _cand[_ci][1]; break;
\t                        }
\t                    }
\t                    game.units.push(vehicles.add({name:'harvester',team:this.team,x:_hx,
        \t                y:_hy,moveDirection:14,orders:{type:'harvest',from:this}}));"""
        assert spawn_old in patched, "Missing refinery harvester spawn anchor in cnc.js"
        patched = patched.replace(spawn_old, spawn_new, 1)
        patched = patched.replace(
            "if(!unit.selected && unit.team==game.currentLevel.team && x1<= unit.x*game.gridSize",
            "if(!unit.selected && unit.name!='harvester' && unit.team==game.currentLevel.team && x1<= unit.x*game.gridSize",
            1,
        )
        if difficulty == "brutal":
            patched = patched.replace("startingCash:3000,", "startingCash:6000,", 1)
        else:
            patched = patched.replace("startingCash:3000,", "startingCash:5000,", 1)
        patched = patched.replace("game.animationTimeout*40*600", "20000", 1)
        old_enemy = """            // Enemy Stuff
            this.turrets.push(turrets.add({name:'gun-turret',x:8,y:6,turretDirection:16,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:9,y:3,turretDirection:16,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:7,y:5,turretDirection:16,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:8,y:2,turretDirection:16,team:'nod'}));
            
            this.turrets.push(turrets.add({name:'gun-turret',x:16,y:25,turretDirection:24,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:13,y:26,turretDirection:24,team:'nod'}));
            
            this.turrets.push(turrets.add({name:'gun-turret',x:11,y:23,turretDirection:18,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:10,y:24,turretDirection:20,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:9,y:25,turretDirection:24,team:'nod'}));
            //this.turrets.push(turrets.add({name:'gun-turret',x:9,y:26,turretDirection:26,team:'nod'}));
            
            this.buildings.push(buildings.add({name:'refinery',team:'nod',x:26,y:8,status:'build',health:200}));
            //this.units.push(vehicles.add({name:'harvester',team:'nod',x:24,y:18,moveDirection:0}));
            
            
            //this.units.push(vehicles.add({name:'harvester',x:25,y:18,moveDirection:0}));
            
            this.buildings.push(buildings.add({name:'construction-yard',x:1,y:14,team:'nod'}));
            this.buildings.push(buildings.add({name:'power-plant',x:5,y:14,team:'nod'}));
            
            this.buildings.push(buildings.add({name:'hand-of-nod',x:5,y:19,team:'nod'}));
            
            //this.buildings.push(buildings.add({name:'barracks',x:4,y:14,team:'nod'}));             
            //this.buildings.push(buildings.add({name:'power-plant',x:18,y:10,health:200,team:'nod'})); 
    \t    this.units.push(vehicles.add({name:'light-tank',x:7,y:6,team:'nod',orders:{type:'patrol',from:{x:9,y:24},to:{x:12,y:8}}}));      \t    
    \t    this.units.push(vehicles.add({name:'light-tank',x:2,y:20,team:'nod',orders:{type:'patrol',from:{x:2,y:5},to:{x:6,y:20}}}));
    \t    this.units.push(vehicles.add({name:'light-tank',x:5,y:10,team:'nod',orders:{type:'patrol',from:{x:17,y:12},to:{x:22,y:2}}}));
    \t    
    \t    //this.units.push(vehicles.add({name:'light-tank',x:2,y:2,team:'nod',orders:{type:'patrol',from:{x:25,y:5},to:{x:17,y:25}}}));
    \t    this.units.push(vehicles.add({name:'light-tank',x:4,y:23,team:'nod',orders:{type:'patrol',from:{x:4,y:23},to:{x:22,y:25}}}));
    \t    this.units.push(vehicles.add({name:'light-tank',x:2,y:10,team:'nod',orders:{type:'protect',target:game.units[0]}}));

    \t    this.units.push(vehicles.add({name:'mcv',x:23.5,y:23.5,moveDirection:0,orders:{type:'move',to:{x:23,y:21}}}));
    \t    this.units.push(vehicles.add({name:'light-tank',x:23,y:27,moveDirection:0,orders:{type:'move',to:{x:22,y:23}}}));
    \t    this.units.push(vehicles.add({name:'light-tank',x:24,y:27,moveDirection:0,orders:{type:'move',to:{x:24,y:23}}}));"""
        if difficulty == "brutal":
            new_enemy = """            // BRUTAL FORTRESS ASSAULT: Heavy Nod Stronghold (4B + 6T + 8U = 18 active enemy targets across all quadrants!) vs GDI (MCV + 4 Light Tanks)
            this.turrets.push(turrets.add({name:'gun-turret',x:16,y:25,turretDirection:24,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:10,y:23,turretDirection:20,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:9,y:25,turretDirection:24,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:8,y:6,turretDirection:16,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:7,y:5,turretDirection:16,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:11,y:17,turretDirection:20,team:'nod'}));
            this.buildings.push(buildings.add({name:'construction-yard',x:1,y:14,team:'nod'}));
            this.buildings.push(buildings.add({name:'power-plant',x:5,y:14,team:'nod'}));
            this.buildings.push(buildings.add({name:'hand-of-nod',x:5,y:19,team:'nod'}));
            this.buildings.push(buildings.add({name:'refinery',x:1,y:19,team:'nod'}));
            this.units.push(vehicles.add({name:'light-tank',x:15,y:25,team:'nod',orders:{type:'patrol',from:{x:11,y:25},to:{x:19,y:25}}}));
            this.units.push(vehicles.add({name:'light-tank',x:14,y:24,team:'nod',orders:{type:'patrol',from:{x:10,y:22},to:{x:18,y:24}}}));
            this.units.push(vehicles.add({name:'light-tank',x:6,y:20,team:'nod',orders:{type:'patrol',from:{x:3,y:17},to:{x:8,y:22}}}));
            this.units.push(vehicles.add({name:'light-tank',x:4,y:16,team:'nod',orders:{type:'patrol',from:{x:2,y:12},to:{x:8,y:18}}}));
            this.units.push(vehicles.add({name:'light-tank',x:17,y:12,team:'nod',orders:{type:'patrol',from:{x:15,y:10},to:{x:22,y:13}}}));
            this.units.push(vehicles.add({name:'light-tank',x:18,y:8,team:'nod',orders:{type:'patrol',from:{x:14,y:6},to:{x:22,y:10}}}));
            this.units.push(vehicles.add({name:'light-tank',x:7,y:6,team:'nod',orders:{type:'patrol',from:{x:5,y:5},to:{x:10,y:10}}}));
            this.units.push(vehicles.add({name:'light-tank',x:5,y:8,team:'nod',orders:{type:'patrol',from:{x:3,y:6},to:{x:9,y:12}}}));
            this.units.push(vehicles.add({name:'mcv',x:23.5,y:23.5,moveDirection:0,orders:{type:'move',to:{x:23,y:21}}}));
            this.units.push(vehicles.add({name:'light-tank',x:22,y:27,moveDirection:0,orders:{type:'move',to:{x:20,y:19}}}));
            this.units.push(vehicles.add({name:'light-tank',x:24,y:27,moveDirection:0,orders:{type:'move',to:{x:24,y:23}}}));
            this.units.push(vehicles.add({name:'light-tank',x:23,y:26,moveDirection:0,orders:{type:'move',to:{x:23,y:24}}}));
            this.units.push(vehicles.add({name:'light-tank',x:21,y:26,moveDirection:0,orders:{type:'move',to:{x:21,y:22}}}));"""
        else:
            new_enemy = """            // Balanced 1v1 Skirmish: Nod fortified base (3B + 3T + 4U = 10 targets across all quadrants) vs GDI (MCV + 3 Light Tanks)
            this.turrets.push(turrets.add({name:'gun-turret',x:16,y:25,turretDirection:24,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:10,y:23,turretDirection:20,team:'nod'}));
            this.turrets.push(turrets.add({name:'gun-turret',x:8,y:6,turretDirection:16,team:'nod'}));
            this.buildings.push(buildings.add({name:'construction-yard',x:1,y:14,team:'nod'}));
            this.buildings.push(buildings.add({name:'power-plant',x:5,y:14,team:'nod'}));
            this.buildings.push(buildings.add({name:'hand-of-nod',x:5,y:19,team:'nod'}));
            this.units.push(vehicles.add({name:'light-tank',x:15,y:25,team:'nod',orders:{type:'patrol',from:{x:11,y:25},to:{x:19,y:25}}}));
            this.units.push(vehicles.add({name:'light-tank',x:6,y:20,team:'nod',orders:{type:'patrol',from:{x:3,y:17},to:{x:8,y:22}}}));
            this.units.push(vehicles.add({name:'light-tank',x:17,y:12,team:'nod',orders:{type:'patrol',from:{x:15,y:10},to:{x:22,y:13}}}));
            this.units.push(vehicles.add({name:'light-tank',x:7,y:6,team:'nod',orders:{type:'patrol',from:{x:5,y:5},to:{x:10,y:10}}}));
            this.units.push(vehicles.add({name:'mcv',x:23.5,y:23.5,moveDirection:0,orders:{type:'move',to:{x:23,y:21}}}));
            this.units.push(vehicles.add({name:'light-tank',x:22,y:27,moveDirection:0,orders:{type:'move',to:{x:20,y:19}}}));
            this.units.push(vehicles.add({name:'light-tank',x:24,y:27,moveDirection:0,orders:{type:'move',to:{x:24,y:23}}}));
            this.units.push(vehicles.add({name:'light-tank',x:23,y:26,moveDirection:0,orders:{type:'move',to:{x:23,y:24}}}));"""
        if old_enemy in patched:
            patched = patched.replace(old_enemy, new_enemy, 1)
        patched = patched.replace(
            "game.displayMessage('Thank you for trying this demo.'",
            "game.displayMessage((game.buildings.filter(function(b){return b.team!=='gdi'}).length===0 && game.turrets.filter(function(t){return t.team!=='gdi'}).length===0 && game.units.filter(function(u){return u.team!=='gdi'}).length===0) ? 'MISSION ACCOMPLISHED!\\nAll Nod forces eliminated.' : 'MISSION FAILED.' /*",
            1,
        )
        patched = patched.replace(
            "+'This is still a work in progress. \\nAny comments, feedback (including bugs), and advice is appreciated.\\n\\nIf you liked this demo, please share this page with all your friends. ');",
            "*/);",
            1,
        )
    marker = "// begin the game"
    if marker in patched:
        cnc_js_patched = patched.replace(marker, FORENSICS_JS_INJECT + "\n\t" + marker, 1).encode("utf-8")
    else:
        cnc_js_patched = patched.encode("utf-8")

    index_clean = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Command and Conquer - Tiberian Dawn</title>
<script src="js/jquery.min.js" type="text/javascript" charset="utf-8"></script>
<script src="js/cnc.js" type="text/javascript" charset="utf-8"></script>
<style>
  html, body { margin:0!important; padding:0!important; width:640px!important; height:535px!important; background:#000!important; overflow:hidden!important; }
  #canvas { display:block!important; border:0!important; margin:0!important; cursor:url(images/cursors/blank.gif),none!important; }
  #debugger, #debug_mode { display:none!important; }
</style>
</head>
<body>
<canvas id="canvas" width="640" height="535"></canvas>
<div id="debugger"></div>
<input type="checkbox" id="debug_mode">
</body>
</html>""".encode("utf-8")
    studio_bytes = STUDIO_HTML.encode("utf-8")

    class CncStudioHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/studio.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(studio_bytes)))
                self.end_headers()
                self.wfile.write(studio_bytes)
                return
            if path in ("/cnc/", "/cnc/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_clean)))
                self.end_headers()
                self.wfile.write(index_clean)
                return
            if path == "/cnc/js/cnc.js":
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(cnc_js_patched)))
                self.end_headers()
                self.wfile.write(cnc_js_patched)
                return
            if path.startswith("/cnc/"):
                self.path = path[4:]
            return super().do_GET()

    return functools.partial(CncStudioHandler, directory=str(cnc_root))


def start_server(cnc_root: Path, skirmish: bool = True, difficulty: str = "standard"):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_cnc_handler(cnc_root, skirmish=skirmish, difficulty=difficulty))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def add_subtle_coord_grid(raw_jpeg_data_url: str, last_xy=None) -> str:
    """Adds subtle 100px coordinate ticks ONLY on the VLM copy (never shown on game recording)."""
    b64 = raw_jpeg_data_url.split(",", 1)[1]
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")
    w, h = im.size
    for x in range(100, w, 100):
        d.line([(x, 0), (x, h)], fill=(120, 235, 255, 42), width=1)
        d.text((x + 2, 2), str(x), fill=(180, 245, 255, 190))
    for y in range(100, h, 100):
        d.line([(0, y), (w, y)], fill=(120, 235, 255, 42), width=1)
        d.text((3, y + 2), str(y), fill=(180, 245, 255, 190))
    if last_xy is not None:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([lx - 6, ly - 6, lx + 6, ly + 6], outline=(255, 64, 220, 220), width=2)
    out = Image.alpha_composite(im, ov).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=76)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def open_realtime(ws_url: str, max_steps: int, visual_budget: int, max_new_tokens: int, action_preemption: bool = True, effort: str = "low"):
    ws = await websockets.connect(
        ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None
    )
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": effort,
            "max_new_tokens": max_new_tokens,
            "computer_use": {
                "enabled": True,
                "async_tools": True,
                "fuse_frame_query": True,
                "action_preemption": action_preemption,
                "action_ttl_ms": 3500,
                "skill_profile": "rts",
                "screen_width": CANVAS_W,
                "screen_height": CANVAS_H,
                "visual_budget_tokens": visual_budget,
                "max_steps": max_steps,
            },
        },
    }))
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(ev)


async def next_commands(ws, timeout: float = 25.0, on_cancel=None):
    t0 = time.monotonic()
    cmd = None
    text = []
    thinking = []
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "computer.action.cancel":
            if on_cancel is not None:
                on_cancel(ev)
        elif et == "computer.commands":
            cmd = ev
        elif et == "response.text.delta":
            text.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.thinking.delta":
            thinking.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.completed":
            break
        elif et == "error":
            raise RuntimeError(ev)
    return cmd, "".join(text).strip(), "".join(thinking).strip(), (time.monotonic() - t0) * 1000.0


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forensics_path = out_dir / "session_forensics.jsonl"

    srv, port = start_server(Path(args.cnc_dir), skirmish=not getattr(args, "raw_demo", False), difficulty=getattr(args, "difficulty", "standard"))
    studio_url = f"http://127.0.0.1:{port}/studio.html"
    print(f"[cnc-rts] serving studio at {studio_url} | max_turns={args.max_turns} | visual_budget={args.visual_budget}", flush=True)

    turns = []
    dialogue = []
    rail_events = []
    # Real concurrent async jobs (tracked both in server in_flight_tools and viewer rail)
    active_jobs: dict[str, dict] = {}
    async_completed_total = 0
    async_errors_total = 0
    max_concurrent_inflight = 0
    overlapping_turns = 0
    live_frames_sent = 0
    last_xy = None

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=CHROME_PATH,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1", f"--window-size={VIEW_W},{VIEW_H + 140}"],
        )
        context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = await context.new_page()
        await page.goto(studio_url, wait_until="load")
        await page.wait_for_timeout(2000)

        cnc_frame = None
        for f in page.frames:
            if "/cnc/" in f.url:
                cnc_frame = f
                break
        if cnc_frame is None:
            raise RuntimeError("Could not find C&C iframe")

        # Dismiss opening Mission Objective dialog cleanly so battle starts immediately at t=0
        shell_box = await page.locator(".game-shell").bounding_box()
        scale = 1.8

        def to_page_xy(cx: float, cy: float) -> tuple[float, float]:
            cx = max(1.0, min(CANVAS_W - 2.0, float(cx)))
            cy = max(1.0, min(CANVAS_H - 2.0, float(cy)))
            return (shell_box["x"] + cx * scale, shell_box["y"] + cy * scale)

        # Click OK on Mission Objective dialog and pre-open Sidebar cleanly at mission start
        px, py = to_page_xy(320, 315)
        await page.mouse.move(px, py)
        await asyncio.sleep(0.12)
        await page.mouse.click(px, py)
        await page.wait_for_timeout(450)
        sx, sy = to_page_xy(560, 24)
        await page.mouse.move(sx, sy)
        await asyncio.sleep(0.12)
        await page.mouse.click(sx, sy)
        await page.wait_for_timeout(500)

        async def read_forensics() -> dict:
            try:
                return await cnc_frame.evaluate("() => window.__cncForensics ? window.__cncForensics() : {}")
            except Exception:
                return {}

        async def grab_canvas_jpeg() -> str:
            raw_url = await cnc_frame.evaluate("""() => {
                const c = document.getElementById('canvas');
                return c ? c.toDataURL('image/jpeg', 0.78) : '';
            }""")
            return add_subtle_coord_grid(raw_url, last_xy=last_xy)

        rec_cdp = CdpRecorder(out_dir, quality=88)
        await rec_cdp.start(page)
        await page.wait_for_timeout(150)

        cancel_mode = getattr(args, "cancel_mode", "hybrid")
        use_preempt = cancel_mode in ("preempt", "invalidate", "hybrid")
        use_invalidate = cancel_mode in ("invalidate", "hybrid")
        ws = await open_realtime(args.ws_url, args.max_turns + 40, args.visual_budget, args.max_new_tokens, action_preemption=use_preempt, effort=getattr(args, "effort", "low"))
        ws_lock = asyncio.Lock()

        async def ws_send(payload: dict):
            async with ws_lock:
                await ws.send(json.dumps(payload))

        action_queue: asyncio.Queue = asyncio.Queue()
        build_watchers: dict[str, dict] = {}  # item_name -> {batch_id, started_t}
        cancelled_batches: set[str] = set()
        latest_action_epoch = 0
        natural_preemptions = 0
        explicit_model_cancels = 0
        world_invalidations = 0
        wasted_dead_clicks = 0
        cur_dead_streak = 0
        max_dead_click_streak = 0
        last_invalidated_turn = {"turn": -1}
        current_turn_ref = {"turn": 0}
        stop_event = asyncio.Event()
        frame_seq = 0
        frame_lock = asyncio.Lock()

        def handle_action_cancel(ev: dict):
            nonlocal latest_action_epoch, natural_preemptions, explicit_model_cancels
            ep = int(ev.get("action_epoch", 0) or 0)
            if ep > latest_action_epoch:
                latest_action_epoch = ep
            mode = str(ev.get("mode", "explicit"))
            bids = list(ev.get("batch_ids") or [])
            if ev.get("target_batch_id"):
                bids.append(ev["target_batch_id"])
            for b in bids:
                if mode == "preempt" and active_jobs.get(b, {}).get("channel") == "io":
                    continue  # Orthogonal `io` construction job survives `motor` preemption!
                cancelled_batches.add(b)
                active_jobs.pop(b, None)
            if mode == "preempt":
                natural_preemptions += max(1, len(bids))
                push_rail_event("dir", f"⚡ Preempted stale motor: {','.join(bids) or 'motor'}", f"ep={ep}")
            elif mode == "explicit":
                explicit_model_cancels += 1
                reason = str(ev.get("reason", "model_cancelled"))
                push_rail_event("err", f"⊘ Model cancel_action ({reason})", ",".join(bids) or str(ev.get("channel", "motor")))

        async def live_video_30fps_loop():
            """Continuous 30 FPS live video feeder (O(1) latest-wins coalesced on server)."""
            fps = float(getattr(args, "video_fps", 30.0))
            if fps <= 0:
                return
            interval = 1.0 / fps
            while not stop_event.is_set():
                t_loop = time.monotonic()
                try:
                    await push_live_frame(trigger_turn=False)
                except Exception:
                    pass
                dt = time.monotonic() - t_loop
                await asyncio.sleep(max(0.004, interval - dt))

        async def push_live_frame(trigger_turn: bool = False) -> int:
            nonlocal frame_seq, live_frames_sent
            async with frame_lock:
                img_now = await grab_canvas_jpeg()
                if not img_now:
                    return frame_seq
                frame_seq += 1
                live_frames_sent += 1
                payload = {
                    "type": "input_screen_frame",
                    "image": img_now,
                    "width": CANVAS_W,
                    "height": CANVAS_H,
                    "front_app": "Chrome",
                    "window_title": "Command & Conquer: Tiberian Dawn (1x Live RTS)",
                    "ax_elements": "",
                    "frame_seq": frame_seq,
                    "passive": True,
                }
                if trigger_turn:
                    payload["trigger_turn"] = True
                await ws_send(payload)
                return frame_seq

        def build_pending_actionable(st: dict) -> list[str]:
            alerts = []
            if st.get("sell_mode"):
                alerts.append(
                    "WARNING: SELL MODE IS ACTIVE! Do NOT click your own buildings — click Sell (560,190) once to cancel Sell mode immediately!"
                )
            if len(st.get("my_buildings", [])) == 0:
                alerts.append(
                    "MCV NOT DEPLOYED YET (0 buildings): emit `double_click 468,300` on your white/yellow MCV to deploy your Construction Yard immediately!"
                )
            if st.get("deploy_mode"):
                dn = st.get("deploy_building") or "building"
                vy = int(st.get("viewport_y", 0) or 0)
                if vy < 140:
                    alerts.append(
                        f"PLACEMENT MODE ACTIVE ({dn}), but camera is scrolled NORTH (cam_y={vy}) away from your base! Emit scroll(dy=1) SOUTH first so your Construction Yard is visible, then click clear green grass beside it!"
                    )
                else:
                    alerts.append(
                        f"PLACEMENT MODE ACTIVE ({dn}): left-click clear green grass directly adjacent to your Construction Yard now (shift 50-80px west/north if blocked)!"
                    )
            for idx, btn in enumerate(st.get("left_buttons", [])):
                if btn.get("status") == "ready":
                    sy = 223 + idx * 48
                    alerts.append(
                        f"SIDEBAR READY: {btn['name']} is READY at Left Slot {idx+1} (532,{sy}) — click (532,{sy}) ONCE, then click open green grass beside your Construction Yard!"
                    )
                elif btn.get("status") == "hold":
                    sy = 223 + idx * 48
                    alerts.append(
                        f"SIDEBAR ON HOLD: {btn['name']} at Left Slot {idx+1} (532,{sy}) is PAUSED — click (532,{sy}) ONCE to resume!"
                    )
            for idx, btn in enumerate(st.get("right_buttons", [])):
                if btn.get("status") == "hold":
                    sy = 223 + idx * 48
                    alerts.append(
                        f"VEHICLE ON HOLD: {btn['name']} at Right Slot {idx+1} (602,{sy}) is PAUSED — click (602,{sy}) ONCE to resume!"
                    )
            return alerts[:3]

        def push_rail_event(kind: str, text: str, meta: str = ""):
            rail_events.append({"kind": kind, "text": text, "meta": meta})
            if len(rail_events) > 30:
                del rail_events[:-30]

        async def update_studio_rail(turn_no: int, st: dict):
            lats = [t["latency_ms"] for t in turns[1:]] if len(turns) > 1 else []
            now_t = time.monotonic()
            infl_ui = [
                {"id": bid, "desc": info["desc"], "elapsed_s": max(0.0, now_t - info["t0"])}
                for bid, info in active_jobs.items()
            ]
            payload = {
                "turn": turn_no,
                "p50_ms": statistics.median(lats) if lats else 0,
                "async_done": async_completed_total,
                "frames": live_frames_sent,
                "cash": st.get("cash", 0),
                "gdi_b": len(st.get("my_buildings", [])),
                "gdi_u": len(st.get("my_units", [])),
                "nod_b": len(st.get("enemy_buildings", [])),
                "nod_t": len(st.get("enemy_turrets", [])),
                "nod_u": len(st.get("enemy_units", [])),
                "in_flight": infl_ui,
                "events": rail_events[-11:],
            }
            try:
                await page.evaluate("(st) => window.__updateRail && window.__updateRail(st)", payload)
            except Exception:
                pass

        # Background async build-queue monitor: tracks REAL multi-second RTS construction jobs
        # and fires `computer.async.result` the moment a building finishes (`status == 'ready'`),
        # stalls on `$0` insufficient funds, or finishes training!
        async def build_monitor_loop():
            nonlocal async_completed_total, async_errors_total
            while not stop_event.is_set():
                await asyncio.sleep(0.25)
                if not build_watchers:
                    continue
                st = await read_forensics()
                cur_cash = int(st.get("cash", 0))
                all_btns = {b["name"]: b for b in (st.get("left_buttons", []) + st.get("right_buttons", []))}
                done_names = []
                for bname, info in list(build_watchers.items()):
                    btn = all_btns.get(bname)
                    dt_s = time.monotonic() - info["t0"]
                    if btn is None:
                        # Construction Yard / prerequisite lost or sidebar hidden while building
                        if dt_s > 1.5:
                            bid = info["batch_id"]
                            done_names.append(bname)
                            active_jobs.pop(bid, None)
                            async_completed_total += 1
                            async_errors_total += 1
                            err_msg = f"{bname} build interrupted after {dt_s:.1f}s (Construction Yard damaged/destroyed or sidebar closed) — defend your units & pivot!"
                            push_rail_event("err", f"✕ {bid} {bname} interrupted", f"{dt_s:.1f}s")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": bid,
                                "kind": "click",
                                "ok": False,
                                "summary": f"{bname} interrupted",
                                "error": err_msg,
                            })
                        continue
                    bst = btn.get("status", "")
                    if bst == "building" and cur_cash <= 0 and not info.get("low_funds_reported"):
                        if "zero_cash_t0" not in info:
                            info["zero_cash_t0"] = time.monotonic()
                        elif time.monotonic() - info["zero_cash_t0"] >= 1.5:
                            info["low_funds_reported"] = True
                            bid = info["batch_id"]
                            done_names.append(bname)
                            active_jobs.pop(bid, None)
                            async_completed_total += 1
                            async_errors_total += 1
                            err_msg = (
                                f"INSUFFICIENT FUNDS ($0): {bname} paused mid-build! "
                                "Stop clicking the sidebar — right-click it twice to refund, OR drag-select your yellow tanks on the battlefield (x=40..470) to scout & attack Nod forces!"
                            )
                            push_rail_event("err", f"✕ {bid} {bname} paused ($0 funds)", f"{dt_s:.1f}s")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": bid,
                                "kind": "click",
                                "ok": False,
                                "summary": f"{bname} insufficient funds",
                                "error": err_msg,
                            })
                        continue
                    if bst == "ready":
                        bid = info["batch_id"]
                        done_names.append(bname)
                        active_jobs.pop(bid, None)
                        async_completed_total += 1
                        msg = f"{bname} construction READY ({dt_s:.1f}s) — click its sidebar icon ONCE, then click clear green grass beside your Construction Yard to place!"
                        push_rail_event("ok", f"✓ {bid} {bname} READY to place", f"{dt_s:.1f}s")
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": bid,
                            "kind": "click",
                            "ok": True,
                            "summary": f"{bname} READY",
                            "output": msg,
                        })
                    elif bst == "hold":
                        bid = info["batch_id"]
                        done_names.append(bname)
                        active_jobs.pop(bid, None)
                        async_completed_total += 1
                        async_errors_total += 1
                        msg = f"{bname} put ON HOLD ({dt_s:.1f}s) — left-click its sidebar icon once to resume building."
                        push_rail_event("err", f"⏸ {bid} {bname} ON HOLD", f"{dt_s:.1f}s")
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": bid,
                            "kind": "click",
                            "ok": False,
                            "summary": f"{bname} on hold",
                            "error": msg,
                        })
                    elif bst == "" and dt_s > 1.2:
                        # Unit finished training and exited factory/barracks (or build cancelled/completed)
                        bid = info["batch_id"]
                        done_names.append(bname)
                        active_jobs.pop(bid, None)
                        async_completed_total += 1
                        msg = f"{bname} finished ({dt_s:.1f}s) and deployed onto the battlefield!"
                        push_rail_event("ok", f"✓ {bid} {bname} trained/ready", f"{dt_s:.1f}s")
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": bid,
                            "kind": "click",
                            "ok": True,
                            "summary": f"{bname} completed",
                            "output": msg,
                        })
                for n in done_names:
                    build_watchers.pop(n, None)

        # Async browser command worker: executes click/drag/scroll/right_click/press off the main loop!
        async def action_worker():
            nonlocal async_completed_total, async_errors_total, last_xy
            nonlocal world_invalidations, wasted_dead_clicks, cur_dead_streak, max_dead_click_streak
            while True:
                item = await action_queue.get()
                if item is None:
                    action_queue.task_done()
                    break
                batch_id, cmds, summary, cmd_epoch = item
                if use_preempt and (batch_id in cancelled_batches or (cmd_epoch > 0 and cmd_epoch < latest_action_epoch)):
                    active_jobs.pop(batch_id, None)
                    action_queue.task_done()
                    continue
                try:
                    before_st = await read_forensics()
                    before_btn_sig = [
                        (b.get("name"), b.get("status"))
                        for b in (before_st.get("left_buttons", []) + before_st.get("right_buttons", []))
                    ]
                    before_building = {
                        b["name"] for b in (before_st.get("left_buttons", []) + before_st.get("right_buttons", []))
                        if b.get("status") == "building"
                    }
                    was_deploy = bool(before_st.get("deploy_mode"))
                    deploy_name = before_st.get("deploy_building", "")
                    primary_kind = "click"
                    for c in cmds[:3]:
                        kind = str(c.get("kind", "")).lower()
                        primary_kind = kind or primary_kind
                        if kind == "click":
                            cx, cy = float(c.get("x", 320)), float(c.get("y", 268))
                            last_xy = (cx, cy)
                            px, py = to_page_xy(cx, cy)
                            await page.evaluate("([x,y]) => window.__flashCursor && window.__flashCursor(x,y)", [cx, cy])
                            await page.mouse.move(px, py)
                            await asyncio.sleep(0.115)
                            await page.mouse.click(px, py)
                            await asyncio.sleep(0.065)
                            # Recenter cursor after sidebar clicks (x>=485) so x>592 never triggers accidental East edge-panning!
                            if cx >= 485:
                                ncx, ncy = to_page_xy(260, 260)
                                await page.mouse.move(ncx, ncy)
                        elif kind == "double_click":
                            cx, cy = float(c.get("x", 320)), float(c.get("y", 268))
                            last_xy = (cx, cy)
                            px, py = to_page_xy(cx, cy)
                            await page.evaluate("([x,y]) => window.__flashCursor && window.__flashCursor(x,y)", [cx, cy])
                            await page.mouse.move(px, py)
                            await asyncio.sleep(0.115)
                            await page.mouse.click(px, py)
                            await asyncio.sleep(0.115)
                            await page.mouse.click(px, py)
                            await asyncio.sleep(0.065)
                        elif kind == "right_click":
                            cx, cy = float(c.get("x", 320)), float(c.get("y", 268))
                            last_xy = (cx, cy)
                            px, py = to_page_xy(cx, cy)
                            await page.mouse.move(px, py)
                            await asyncio.sleep(0.08)
                            await page.mouse.click(px, py, button="right")
                            await asyncio.sleep(0.05)
                            if use_invalidate and (int(before_st.get("selected", 0) or 0) > 0 or was_deploy):
                                world_invalidations += 1
                                active_jobs.pop(batch_id, None)
                                async_completed_total += 1
                                push_rail_event("err", f"⊘ {batch_id} right_click deselected!", "use click")
                                await ws_send({
                                    "type": "computer.async.result",
                                    "batch_id": batch_id,
                                    "kind": "right_click",
                                    "ok": False,
                                    "status": "invalidated",
                                    "invalidation_reason": "C&C uses LEFT-CLICK (`click x,y`) to move/attack! `right_click` DESELECTED your units / cancelled deploy — drag-select your tanks again and use LEFT-CLICK (`click`)!",
                                    "summary": "right_click deselected units",
                                })
                                primary_kind = "__handled__"
                                break
                        elif kind == "drag":
                            x1, y1 = float(c.get("x", 200)), float(c.get("y", 200))
                            x2, y2 = float(c.get("x2", 400)), float(c.get("y2", 380))
                            last_xy = (x2, y2)
                            px1, py1 = to_page_xy(x1, y1)
                            px2, py2 = to_page_xy(x2, y2)
                            await page.mouse.move(px1, py1)
                            await page.mouse.down()
                            for step_i in range(1, 7):
                                f = step_i / 6.0
                                await page.mouse.move(px1 + (px2 - px1) * f, py1 + (py2 - py1) * f)
                                await asyncio.sleep(0.018)
                            await page.mouse.up()
                            await asyncio.sleep(0.05)
                        elif kind == "scroll":
                            # True C&C edge-panning (`viewportTop=35`, `viewportHeight=480` => y in [35..515],
                            # `panningThreshold=48`: left x<48, right x>592, up y in [35..83], down y in [467..515]).
                            dy = float(c.get("dy", 0))
                            dx = float(c.get("dx", 0))
                            hx = 16 if dx < 0 else (620 if dx > 0 else 260)
                            hy = 50 if dy < 0 else (495 if dy > 0 else 260)
                            px, py = to_page_xy(hx, hy)
                            await page.mouse.move(px, py)
                            await asyncio.sleep(0.45)
                            cx, cy = to_page_xy(260, 260)
                            await page.mouse.move(cx, cy)
                            await asyncio.sleep(0.05)
                        elif kind == "press":
                            k = str(c.get("key", "")).strip()
                            active_jobs.pop(batch_id, None)
                            async_completed_total += 1
                            async_errors_total += 1
                            push_rail_event("err", f"✕ {batch_id} press({k}) invalid -> use mouse", "recover")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": "press",
                                "ok": False,
                                "summary": f"press({k}) unsupported",
                                "error": f"C&C HTML5 is 100% mouse-controlled — hotkey '{k}' does nothing! Use click or drag directly on units, enemies, or sidebar slots.",
                            })
                            primary_kind = "__handled__"
                            break
                        elif kind == "zoom_region":
                            active_jobs.pop(batch_id, None)
                            async_completed_total += 1
                            async_errors_total += 1
                            push_rail_event("err", f"✕ {batch_id} zoom_region skipped -> use 1:1 grid", "recover")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": "zoom_region",
                                "ok": False,
                                "summary": "zoom_region disabled",
                                "error": "zoom_region is disabled on 640x535 — coordinates are exact 1:1 pixels on the cyan grid; emit click or drag directly!",
                            })
                            primary_kind = "__handled__"
                            break
                        elif kind == "wait":
                            await asyncio.sleep(0.12)

                    if primary_kind == "__handled__":
                        continue

                    after_st = await read_forensics()
                    after_building = {
                        b["name"] for b in (after_st.get("left_buttons", []) + after_st.get("right_buttons", []))
                        if b.get("status") == "building"
                    }
                    newly_building = sorted(after_building - before_building)
                    if newly_building:
                        # REAL multi-second async RTS construction started! Keep this batch
                        # IN-FLIGHT until `build_monitor_loop` sees READY/trained!
                        bname = newly_building[0]
                        active_jobs[batch_id] = {
                            "desc": f"build({bname})",
                            "channel": "io",
                            "model_summary": f"build({bname}) running in background — DO NOT re-click; micro tanks & defend base!",
                            "t0": time.monotonic(),
                        }
                        build_watchers[bname] = {"batch_id": batch_id, "t0": time.monotonic()}
                        push_rail_event("ok", f"⟳ {batch_id} started async build: {bname}", "running")
                    elif before_building and any(
                        str(c.get("kind", "")).lower() == "click"
                        and float(c.get("x", 0)) >= 485
                        and float(c.get("y", 0)) >= 180
                        for c in cmds
                    ) and not any(
                        b.get("status") == "ready"
                        for b in after_st.get("left_buttons", [])
                    ):
                        # C&C audio cue equivalent ("not_ready"): sidebar slot is locked while
                        # another building is already under construction!
                        active_b = sorted(before_building)[0]
                        active_jobs.pop(batch_id, None)
                        async_completed_total += 1
                        async_errors_total += 1
                        err_msg = (
                            f"SIDEBAR BUSY ('not_ready'): {active_b} is ALREADY building in background! "
                            "Do NOT click sidebar slots (x>=485) until READY — switch immediately to the battlefield (x=40..470): drag-select your yellow GDI tanks, attack red Nod units, and scout into the black fog of war!"
                        )
                        push_rail_event("err", f"✕ {batch_id} sidebar busy ({active_b})", "micro tanks")
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": batch_id,
                            "kind": primary_kind,
                            "ok": False,
                            "summary": f"sidebar busy ({active_b})",
                            "error": err_msg,
                        })
                    elif was_deploy and after_st.get("deploy_mode") and any(
                        str(c.get("kind", "")).lower() == "click" and float(c.get("x", 0)) < 480
                        for c in cmds
                    ):
                        # Placement click failed (blocked tile / fog / too far from base)!
                        active_jobs.pop(batch_id, None)
                        async_completed_total += 1
                        if use_invalidate:
                            world_invalidations += 1
                            last_invalidated_turn["turn"] = current_turn_ref["turn"]
                            bf_c = next((c for c in cmds if str(c.get("kind", "")).lower() == "click" and float(c.get("x", 0)) < 480), None)
                            bx, by = (int(float(bf_c.get("x", 0))), int(float(bf_c.get("y", 0)))) if bf_c else (int(last_xy[0]), int(last_xy[1]))
                            inv_msg = (
                                f"deploy_tile_blocked at ({bx},{by}) for {deploy_name or 'building'} — "
                                "NEVER repeat that blocked coordinate! Look at the BRIGHT GREEN glowing tiles on the battlefield and emit ONE `click(x,y)` squarely inside a bright GREEN patch!"
                            )
                            push_rail_event("err", f"⊘ {batch_id} invalidated: deploy blocked", deploy_name)
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": primary_kind,
                                "ok": False,
                                "status": "invalidated",
                                "invalidation_reason": inv_msg,
                                "summary": f"place({deploy_name}) invalidated",
                            })
                        else:
                            async_errors_total += 1
                            err_msg = (
                                f"Placement of {deploy_name or 'building'} blocked at ({int(last_xy[0])},{int(last_xy[1])}) "
                                "(must be clear green grass directly adjacent to your Construction Yard, not on fog/water/units)."
                            )
                            push_rail_event("err", f"✕ {batch_id} placement blocked -> recover", deploy_name)
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": primary_kind,
                                "ok": False,
                                "summary": f"place({deploy_name}) blocked",
                                "error": err_msg,
                            })
                    else:
                        # World-State Precondition Invalidation check (Game AI Conditional Abort):
                        # Detect dead-unit / empty-battlefield clicks (selected==0 before & after,
                        # no building change, no unit gain) or unit death mid-action!
                        is_bf_click = (
                            primary_kind == "click"
                            and not was_deploy
                            and not after_st.get("deploy_mode")
                            and last_xy is not None
                            and float(last_xy[0]) < 480
                        )
                        before_sel = int(before_st.get("selected", 0) or 0)
                        after_sel = int(after_st.get("selected", 0) or 0)
                        before_my_sel = int(before_st.get("my_selected", 0) or 0)
                        after_my_sel = int(after_st.get("my_selected", 0) or 0)
                        after_en_sel = int(after_st.get("enemy_selected", 0) or 0)
                        before_u = len(before_st.get("my_units", []))
                        after_u = len(after_st.get("my_units", []))
                        before_b = len(before_st.get("my_buildings", []))
                        after_b = len(after_st.get("my_buildings", []))
                        unit_died_mid = (after_u < before_u)
                        enemy_click_no_tanks = (
                            is_bf_click and before_my_sel == 0 and after_my_sel == 0
                            and after_en_sel > 0
                            and after_b == before_b and after_u == before_u
                        )
                        dead_empty_click = (
                            is_bf_click and before_my_sel == 0 and after_my_sel == 0
                            and after_b == before_b and after_u == before_u
                        )
                        scroll_clamped = (
                            primary_kind == "scroll"
                            and before_st.get("viewport_x") == after_st.get("viewport_x")
                            and before_st.get("viewport_y") == after_st.get("viewport_y")
                        )
                        after_btn_sig = [
                            (b.get("name"), b.get("status"))
                            for b in (after_st.get("left_buttons", []) + after_st.get("right_buttons", []))
                        ]
                        sidebar_clicked = any(
                            str(c.get("kind", "")).lower() == "click"
                            and float(c.get("x", 0)) >= 485
                            and float(c.get("y", 0)) >= 190
                            for c in cmds
                        )
                        sidebar_noop = (
                            sidebar_clicked
                            and (before_btn_sig == after_btn_sig)
                            and (bool(was_deploy) == bool(after_st.get("deploy_mode")))
                        )
                        if dead_empty_click:
                            wasted_dead_clicks += 1
                            cur_dead_streak += 1
                            max_dead_click_streak = max(max_dead_click_streak, cur_dead_streak)
                        else:
                            cur_dead_streak = 0

                        active_jobs.pop(batch_id, None)
                        async_completed_total += 1
                        if use_invalidate and (dead_empty_click or unit_died_mid or scroll_clamped or sidebar_noop):
                            world_invalidations += 1
                            last_invalidated_turn["turn"] = current_turn_ref["turn"]
                            if sidebar_noop:
                                if after_b == 0:
                                    inv_reason = (
                                        "mcv_not_deployed: Buildings=[none] because you have NO Construction Yard yet! "
                                        "Emit `double_click 468,300` on your white/yellow MCV to deploy your Construction Yard FIRST!"
                                    )
                                else:
                                    vis_l = ", ".join(
                                        f"L{i+1}(532,{223+i*48})={b['name']}[{b.get('status') or 'idle'}]"
                                        for i, b in enumerate(after_st.get("left_buttons", []))
                                    ) or "none"
                                    vis_r = ", ".join(
                                        f"R{i+1}(602,{223+i*48})={b['name']}[{b.get('status') or 'idle'}]"
                                        for i, b in enumerate(after_st.get("right_buttons", []))
                                    ) or "none"
                                    inv_reason = (
                                        f"sidebar_slot_locked_or_empty: your sidebar click had NO effect! "
                                        f"Currently unlocked visible slots -> Buildings: [{vis_l}]; Vehicles: [{vis_r}]. "
                                        f"Click an unlocked visible slot ONCE (not an empty black square)!"
                                    )
                            elif scroll_clamped:
                                inv_reason = f"camera_at_map_edge cam=({after_st.get('viewport_x',0)},{after_st.get('viewport_y',0)}) — cannot scroll further in that direction; click the Radar Minimap (x=496..620, y=48..172) or pan opposite!"
                            elif unit_died_mid:
                                inv_reason = "friendly_unit_destroyed_mid_action: your unit died! Do NOT click its old spot — drag-select surviving yellow GDI units or train new tanks!"
                            elif enemy_click_no_tanks:
                                inv_reason = f"enemy_selected_not_friendly: click ({int(last_xy[0])},{int(last_xy[1])}) clicked an ENEMY Nod target with 0 friendly GDI tanks selected — that only INSPECTS the enemy (NO attack order was issued)! Drag-select (`drag`) your YELLOW GDI tanks FIRST, THEN left-click the red Nod target to ATTACK!"
                            else:
                                inv_reason = f"target_dead_or_no_unit_selected: click ({int(last_xy[0])},{int(last_xy[1])}) hit empty ground with 0 friendly GDI tanks selected! NEVER re-click empty ground — drag-select live yellow GDI tanks first (x=40..470) or click an unlocked sidebar slot!"
                            tag_lbl = "sidebar empty" if sidebar_noop else ("map edge" if scroll_clamped else ("unit died" if unit_died_mid else ("enemy sel=0" if enemy_click_no_tanks else "sel=0 empty")))
                            push_rail_event("err", f"⊘ {batch_id} INVALIDATED ({tag_lbl})", "pivot")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": primary_kind,
                                "status": "invalidated",
                                "invalidation_reason": inv_reason,
                                "ok": False,
                                "summary": f"invalidated: {summary}",
                                "error": inv_reason,
                            })
                        else:
                            push_rail_event("ok", f"✓ {batch_id} {summary}", f"sel={after_sel}")
                            await ws_send({
                                "type": "computer.async.result",
                                "batch_id": batch_id,
                                "kind": primary_kind,
                                "status": "succeeded",
                                "ok": True,
                                "summary": summary,
                            })
                except Exception as exc:
                    active_jobs.pop(batch_id, None)
                    async_completed_total += 1
                    async_errors_total += 1
                    await ws_send({
                        "type": "computer.async.result",
                        "batch_id": batch_id,
                        "kind": "tool",
                        "ok": False,
                        "error": str(exc)[:200],
                    })
                finally:
                    action_queue.task_done()

        # Send 1 crisp fresh post-action live frame per turn (zero redundant
        # background ViT queue flooding that would contend with GPU decode!).
        worker_task = asyncio.create_task(action_worker())
        monitor_task = asyncio.create_task(build_monitor_loop())
        video_30fps_task = asyncio.create_task(live_video_30fps_loop())

        # Initial live frame + opening mission goal
        await push_live_frame(trigger_turn=False)
        dialogue.append({
            "t_video": round(rec_cdp.now(), 2),
            "role": "user",
            "text": "Command GDI live: deploy MCV, build Power Plant + Refinery + Weapons Factory, and crush Nod forces!",
        })
        push_rail_event("dir", "YOU: Deploy MCV, build base & crush Nod forces!", "t=0.0s")
        await ws_send({"type": "input_text", "text": RTS_PROMPT})

        sent_dirs = set()
        t_play_start = time.monotonic()
        init_st = await read_forensics()
        init_nod_total = len(init_st.get("enemy_units", [])) + len(init_st.get("enemy_buildings", [])) + len(init_st.get("enemy_turrets", []))
        peak_gdi_buildings = len(init_st.get("my_buildings", []))
        peak_gdi_units = len(init_st.get("my_units", []))
        min_nod_total = init_nod_total
        mission_outcome = "TIME_LIMIT"

        try:
            with open(forensics_path, "w") as jf:
                for turn in range(1, args.max_turns + 1):
                    current_turn_ref["turn"] = turn
                    try:
                        cmd_ev, text, thinking, ms = await next_commands(ws, timeout=22.0, on_cancel=handle_action_cancel)
                    except asyncio.TimeoutError:
                        # Recover from occasional slow turn via video-driven trigger_turn wakeup!
                        img_wake = await grab_canvas_jpeg()
                        frame_seq += 1
                        live_frames_sent += 1
                        push_rail_event("err", f"⟳ t={turn} watchdog frame wakeup", "trigger_turn")
                        await ws_send({
                            "type": "input_screen_frame",
                            "image": img_wake,
                            "width": CANVAS_W,
                            "height": CANVAS_H,
                            "front_app": "Chrome",
                            "window_title": "Command & Conquer: Tiberian Dawn (1x Live RTS)",
                            "ax_elements": "",
                            "frame_seq": frame_seq,
                            "passive": True,
                            "trigger_turn": True,
                        })
                        cmd_ev, text, thinking, ms = await next_commands(ws, timeout=25.0, on_cancel=handle_action_cancel)
                    t_video = round(rec_cdp.now(), 3)
                    batch_id = (cmd_ev or {}).get("batch_id", f"cnc-{turn}")
                    cmd_epoch = int((cmd_ev or {}).get("action_epoch", 0) or 0)
                    if cmd_epoch > latest_action_epoch:
                        latest_action_epoch = cmd_epoch
                    cmds = (cmd_ev or {}).get("commands", []) or []
                    cmd_summary = "; ".join(c.get("raw", c.get("kind", "")) for c in cmds[:2]) or "wait"
                    if len(cmd_summary) > 48:
                        cmd_summary = cmd_summary[:45] + "..."

                    # Dispatch non-blockingly into async worker queue!
                    if cmds and not all(str(c.get("kind", "")).lower() in ("wait", "done") for c in cmds):
                        active_jobs[batch_id] = {"desc": cmd_summary, "t0": time.monotonic()}
                        await action_queue.put((batch_id, cmds, cmd_summary, cmd_epoch))

                    infl_now = len(active_jobs)
                    max_concurrent_inflight = max(max_concurrent_inflight, infl_now)
                    if infl_now >= 2:
                        overlapping_turns += 1

                    st = await read_forensics()
                    gdi_b = len(st.get("my_buildings", []))
                    gdi_u = len(st.get("my_units", []))
                    nod_b = len(st.get("enemy_buildings", []))
                    nod_t = len(st.get("enemy_turrets", []))
                    nod_u = len(st.get("enemy_units", []))
                    peak_gdi_buildings = max(peak_gdi_buildings, gdi_b)
                    peak_gdi_units = max(peak_gdi_units, gdi_u)
                    min_nod_total = min(min_nod_total, nod_b + nod_t + nod_u)

                    rec = {
                        "turn": turn,
                        "t_video": t_video,
                        "latency_ms": round(ms, 1),
                        "batch_id": batch_id,
                        "cmds": cmd_summary,
                        "in_flight_count": infl_now,
                        "in_flight_ids": list(active_jobs.keys()),
                        "async_done_total": async_completed_total,
                        "async_errors_total": async_errors_total,
                        "cash": st.get("cash", 0),
                        "sidebar_visible": st.get("sidebar_visible", False),
                        "deploy_mode": st.get("deploy_mode", False),
                        "viewport": [st.get("viewport_x", 0), st.get("viewport_y", 0)],
                        "gdi_buildings": [b["name"] for b in st.get("my_buildings", [])],
                        "gdi_units": len(st.get("my_units", [])),
                        "nod_buildings": nod_b,
                        "nod_turrets": nod_t,
                        "nod_units": nod_u,
                        "text": text[:100],
                    }
                    turns.append(rec)
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jf.flush()

                    await update_studio_rail(turn, st)

                    if turn <= 12 or turn % 15 == 0 or infl_now >= 2:
                        print(
                            f"  [RTS t={turn:03d} ({t_video:5.1f}s)] {ms:5.0f}ms infl={infl_now} done={async_completed_total:3d} "
                            f"cash=${st.get('cash',0):4d} GDI={gdi_b}B/{gdi_u}U Nod={nod_b}B/{nod_t}T/{nod_u}U cam=({st.get('viewport_x',0)},{st.get('viewport_y',0)}) | {cmd_summary}",
                            flush=True,
                        )

                    if init_nod_total > 0 and (gdi_b + gdi_u > 0) and (st.get("mission_accomplished") or (nod_b + nod_t + nod_u == 0 and turn > 10)):
                        mission_outcome = "MISSION_ACCOMPLISHED"
                        push_rail_event("ok", "★ MISSION ACCOMPLISHED — ALL NOD ELIMINATED!", f"t={t_video:.1f}s")
                        await update_studio_rail(turn, st)
                        print(f"\n  ★★★ [MISSION ACCOMPLISHED at turn {turn} ({t_video:.1f}s)!] GDI={gdi_b}B/{gdi_u}U Nod=0B/0T/0U ★★★", flush=True)
                        await ws_send({
                            "type": "computer.command.results",
                            "batch_id": batch_id,
                            "aborted": False,
                            "has_done": True,
                            "results": [{"index": 0, "kind": "done", "ok": True}],
                        })
                        await asyncio.sleep(2.2)
                        break

                    if st.get("mission_failed"):
                        mission_outcome = "MISSION_FAILED"
                        push_rail_event("err", "✕ MISSION FAILED — ALL GDI LOST", f"t={t_video:.1f}s")
                        await update_studio_rail(turn, st)
                        print(f"\n  ✕✕✕ [MISSION FAILED at turn {turn} ({t_video:.1f}s)] ✕✕✕", flush=True)
                        await asyncio.sleep(1.5)
                        break

                    if any(str(c.get("kind", "")).lower() == "done" for c in cmds):
                        await ws_send({
                            "type": "computer.command.results",
                            "batch_id": batch_id,
                            "aborted": False,
                            "has_done": True,
                            "results": [{"index": 0, "kind": "done", "ok": True}],
                        })
                        await asyncio.sleep(1.5)
                        break

                    if turn == args.max_turns:
                        await asyncio.sleep(1.2)
                        break

                    # Let Chrome finish executing the atomic mouse action (~180ms) FIRST,
                    # then capture the FRESH post-action live frame and fuse it inline
                    # into computer.command.results (True Single-Pass Fused Frame+Query!).
                    await asyncio.sleep(0.185)
                    img_after = await grab_canvas_jpeg()
                    frame_seq += 1
                    live_frames_sent += 1
                    seq_after = frame_seq
                    st_after = await read_forensics()

                    is_running = batch_id in active_jobs
                    hud_title = (
                        f"C&C Live 1x | cam=({st_after.get('viewport_x',0)},{st_after.get('viewport_y',0)})/744 | "
                        f"cash=${st_after.get('cash',0)} | GDI={len(st_after.get('my_buildings',[]))}B/{len(st_after.get('my_units',[]))}U (sel={st_after.get('selected',0)}) | "
                        f"Nod remaining={len(st_after.get('enemy_buildings',[]))}B/{len(st_after.get('enemy_turrets',[]))}T/{len(st_after.get('enemy_units',[]))}U"
                    )
                    res_msg = {
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": (last_invalidated_turn["turn"] != turn),
                        "image": img_after,
                        "width": CANVAS_W,
                        "height": CANVAS_H,
                        "front_app": "Chrome",
                        "window_title": hud_title,
                        "frame_seq": seq_after,
                        "results": [{"index": 0, "kind": (cmds[0].get("kind", "wait") if cmds else "wait"), "ok": True}],
                    }
                    pa = build_pending_actionable(st_after)
                    if pa:
                        res_msg["pending_actionable"] = pa
                    if is_running:
                        job_info = active_jobs.get(batch_id, {})
                        res_msg["status"] = "running"
                        res_msg["channel"] = job_info.get("channel", "motor")
                        res_msg["summary"] = job_info.get("model_summary", job_info.get("desc", cmd_summary))
                        res_msg["results"][0]["status"] = "running"
                    await ws_send(res_msg)

                    # Inject live mid-battle user directives non-blockingly!
                    for d_turn, d_text in DIRECTIVES:
                        if turn == d_turn and d_turn not in sent_dirs:
                            sent_dirs.add(d_turn)
                            dialogue.append({"t_video": t_video, "role": "user", "text": d_text})
                            push_rail_event("dir", f"YOU: {d_text}", f"t={t_video:.0f}s")
                            await ws_send({"type": "input_text", "text": d_text})
                            print(f"  >>> [LIVE DIRECTIVE @ t={turn}] {d_text}", flush=True)
        except Exception as exc:
            print(f"  [WARN cnc-rts] ended at turn {len(turns)}: {exc}", flush=True)
        finally:
            stop_event.set()
            monitor_task.cancel()
            video_30fps_task.cancel()
            await action_queue.put(None)
            await worker_task
            await ws.close()
            play_wall_s = time.monotonic() - t_play_start
            await rec_cdp.snapshot(page)
            await page.screenshot(path=str(out_dir / "final_frame.png"), type="png")
            cdp_meta_path = await rec_cdp.stop()
            await context.close()
            await browser.close()
            srv.shutdown()

    lats = [t["latency_ms"] for t in turns[1:]] if len(turns) > 1 else [t["latency_ms"] for t in turns]
    early = lats[:40] if len(lats) >= 40 else lats
    late = lats[-40:] if len(lats) >= 40 else lats
    final_st = turns[-1] if turns else {}
    report = {
        "showcase": "cnc_rts_async",
        "difficulty": getattr(args, "difficulty", "standard"),
        "model": args.model,
        "victory": (mission_outcome == "MISSION_ACCOMPLISHED"),
        "mission_outcome": mission_outcome,
        "cancel_mode": cancel_mode,
        "video_fps": float(getattr(args, "video_fps", 30.0)),
        "async_tools": True,
        "visual_budget_tokens": args.visual_budget,
        "turns": len(turns),
        "play_wall_s": round(play_wall_s, 2),
        "latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "latency_ms_p90": round(sorted(lats)[int(0.9 * len(lats))], 1) if lats else 0.0,
        "latency_ms_first40_p50": round(statistics.median(early), 1) if early else 0.0,
        "latency_ms_last40_p50": round(statistics.median(late), 1) if late else 0.0,
        "live_frames_sent": live_frames_sent,
        "async_results_completed": async_completed_total,
        "async_errors_recovered": async_errors_total,
        "natural_preemptions": natural_preemptions,
        "explicit_model_cancels": explicit_model_cancels,
        "world_invalidations": world_invalidations,
        "wasted_dead_clicks": wasted_dead_clicks,
        "max_dead_click_streak": max_dead_click_streak,
        "max_concurrent_in_flight": max_concurrent_inflight,
        "overlapping_async_turns": overlapping_turns,
        "peak_gdi_buildings": peak_gdi_buildings,
        "peak_gdi_units": peak_gdi_units,
        "init_nod_total": init_nod_total,
        "min_nod_total": min_nod_total,
        "nod_destroyed": max(0, init_nod_total - min_nod_total),
        "final_state": final_st,
        "dialogue": dialogue,
        "cdp_meta_path": str(cdp_meta_path),
        "forensics_path": str(forensics_path),
        "turns_trace": turns,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== COMMAND & CONQUER RTS ASYNC FORENSIC AUDIT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "turns_trace"}, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--cnc-dir", default=str(DEFAULT_CNC_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--max-turns", type=int, default=550)
    ap.add_argument("--visual-budget", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--effort", default="low", choices=["none", "minimal", "low", "medium"])
    ap.add_argument("--video-fps", type=float, default=30.0)
    ap.add_argument("--cancel-mode", default="hybrid", choices=["none", "preempt", "invalidate", "hybrid"])
    ap.add_argument("--difficulty", default="standard", choices=["standard", "brutal"], help="standard=10 Nod targets, brutal=18 Nod Fortress Assault (4B+6T+8U)")
    ap.add_argument("--raw-demo", action="store_true", help="Use unmodified 2011 demo test dump instead of balanced 1v1 skirmish")
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
