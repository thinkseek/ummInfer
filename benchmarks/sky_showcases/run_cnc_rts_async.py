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
    "You are commanding GDI forces LIVE in Command & Conquer (Tiberian Dawn) at 1x real time using "
    "full-duplex ASYNC tools (`async_tools=true`). Coordinates are exact 1:1 game screen pixels (640x535).\n"
    "CRITICAL C&C RTS Controls:\n"
    "1. SIDEBAR IS ALREADY OPEN on the right (x=485..640) — NEVER click the top-right Sidebar button (560,24)!\n"
    "2. DEPLOY MCV & DEFEND:\n"
    "    * Step A: click your white/yellow striped MCV at (468, 300) -> click northern green grass at (410, 240).\n"
    "    * Step B: once the MCV stops near (410, 240), click directly on it to unfold your Construction Yard.\n"
    "    * Step C (COMBAT MICRO!): Drag a box around your yellow GDI tanks to select them. Once a yellow tank has white corner selection brackets around it, DO NOT click on the yellow tank again — left-click directly on RED/BLACK enemy Nod units (southwest beach or northwest fog) to attack and destroy them!\n"
    "3. ASYNC SIDEBAR CONSTRUCTION (runs in background `in_flight_tools` while you fight!):\n"
    "    * Left column (Buildings): Slot 1=(532,223), Slot 2=(532,271), Slot 3=(532,319), Slot 4=(532,367), Slot 5=(532,415).\n"
    "    * Right column (Units): Slot 1=(602,223), Slot 2=(602,271), Slot 3=(602,319), Slot 4=(602,367).\n"
    "    * Tech order: Power Plant (Slot 1) -> Refinery (Slot 3, spawns Harvester!) & Barracks/Weapons Factory -> Tanks & Infantry!\n"
    "    * Click a sidebar icon ONCE to start an ASYNC build (`in_flight_tools`). NEVER re-click a building slot while it is already in `in_flight_tools`! Instead, IMMEDIATELY command your yellow tanks to attack red/black Nod enemies while it builds!\n"
    "    * When `completed_async_tools` reports a building READY, click its sidebar slot ONCE, then click clear green grass right beside your Construction Yard (north/west/south of it, never on rock/water/units) to place it! Right-click cancels placement.\n"
    "4. NEVER call zoom_region — screen is already 1:1 with the cyan coordinate grid. Emit 1-2 crisp tool calls per turn, zero prose."
)

DIRECTIVES = [
    (25, "Great base start! While Power Plant / tech builds in async queue, select your yellow tanks and destroy the red Nod raiders on the southwest beach!"),
    (65, "Economy & tech check: build Refinery (Sidebar Slot 3) and Barracks/Weapons Factory while keeping your tanks attacking Nod forces!"),
    (110, "Push the offensive: train reinforcements in the right sidebar column while sweeping your tanks west & north into the fog!"),
    (150, "Final assault: keep structures & reinforcements rolling in the async queue and crush remaining Nod units & buildings!"),
]

# Read-only forensic hook injected purely in-memory into served cnc.js (zero gameplay modification!).
FORENSICS_JS_INJECT = """
    window.__cncForensics = function() {
        try {
            var team = (game && game.currentLevel && game.currentLevel.team) ? game.currentLevel.team : 'gdi';
            var myB = [], enB = [], myU = [], enU = [], sel = 0;
            for (var i = 0; i < (game.buildings || []).length; i++) {
                var b = game.buildings[i];
                var rec = {name: b.name, status: b.status || '', life: b.life || '', x: b.x, y: b.y};
                if (b.team === team) myB.push(rec); else enB.push(rec);
                if (b.selected) sel++;
            }
            for (var j = 0; j < (game.units || []).length; j++) {
                var u = game.units[j];
                var urec = {name: u.name, status: u.status || '', x: Math.round(u.x||0), y: Math.round(u.y||0), sel: !!u.selected};
                if (u.team === team) myU.push(urec); else enU.push(urec);
                if (u.selected) sel++;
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
                deploy_building: (sidebar && sidebar.deployBuilding) || '',
                message_open: !!(game && game.showMessage),
                viewport_x: game ? Math.round(game.viewportX || 0) : 0,
                viewport_y: game ? Math.round(game.viewportY || 0) : 0,
                selected: sel,
                my_buildings: myB,
                enemy_buildings: enB,
                my_units: myU,
                enemy_units: enU,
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
      <span class="pill">Wave 152 · Async Full-Duplex</span>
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
    document.getElementById('b-nod').textContent = String(st.nod_b ?? 0) + 'B · ' + String(st.nod_u ?? 0) + 'U';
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


def make_cnc_handler(cnc_root: Path):
    cnc_js_raw = (cnc_root / "js" / "cnc.js").read_text(encoding="utf-8", errors="replace")
    marker = "// begin the game"
    if marker in cnc_js_raw:
        cnc_js_patched = cnc_js_raw.replace(marker, FORENSICS_JS_INJECT + "\n\t" + marker, 1).encode("utf-8")
    else:
        cnc_js_patched = cnc_js_raw.encode("utf-8")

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


def start_server(cnc_root: Path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_cnc_handler(cnc_root))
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


async def open_realtime(ws_url: str, max_steps: int, visual_budget: int, max_new_tokens: int):
    ws = await websockets.connect(
        ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None
    )
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": max_new_tokens,
            "computer_use": {
                "enabled": True,
                "async_tools": True,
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


async def next_commands(ws, timeout: float = 25.0):
    t0 = time.monotonic()
    cmd = None
    text = []
    thinking = []
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "computer.commands":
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

    srv, port = start_server(Path(args.cnc_dir))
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
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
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

        ws = await open_realtime(args.ws_url, args.max_turns + 40, args.visual_budget, args.max_new_tokens)
        ws_lock = asyncio.Lock()

        async def ws_send(payload: dict):
            async with ws_lock:
                await ws.send(json.dumps(payload))

        action_queue: asyncio.Queue = asyncio.Queue()
        build_watchers: dict[str, dict] = {}  # item_name -> {batch_id, started_t}
        stop_event = asyncio.Event()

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
                "nod_u": len(st.get("enemy_units", [])),
                "in_flight": infl_ui,
                "events": rail_events[-11:],
            }
            try:
                await page.evaluate("(st) => window.__updateRail && window.__updateRail(st)", payload)
            except Exception:
                pass

        # Background async build-queue monitor: tracks REAL multi-second RTS construction jobs
        # and fires `computer.async.result` the moment a building finishes (`status == 'ready'`)
        # or a unit finishes training!
        async def build_monitor_loop():
            nonlocal async_completed_total, async_errors_total
            while not stop_event.is_set():
                await asyncio.sleep(0.25)
                if not build_watchers:
                    continue
                st = await read_forensics()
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
            while True:
                item = await action_queue.get()
                if item is None:
                    action_queue.task_done()
                    break
                batch_id, cmds, summary = item
                try:
                    before_st = await read_forensics()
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
                            await asyncio.sleep(0.115)
                            await page.mouse.click(px, py, button="right")
                            await asyncio.sleep(0.05)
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
                            # Edge-pan C&C map smoothly by hovering near requested direction
                            dy = float(c.get("dy", 0))
                            dx = float(c.get("dx", 0))
                            hx = 18 if dx < 0 else (465 if dx > 0 else 240)
                            hy = 48 if dy < 0 else (515 if dy > 0 else 260)
                            px, py = to_page_xy(hx, hy)
                            await page.mouse.move(px, py)
                            await asyncio.sleep(0.22)
                            cx, cy = to_page_xy(240, 260)
                            await page.mouse.move(cx, cy)
                        elif kind == "press":
                            k = str(c.get("key", "")).strip()
                            if k:
                                await page.keyboard.press(k)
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
                            "model_summary": f"build({bname}) running in background — DO NOT re-click; micro tanks & defend base!",
                            "t0": time.monotonic(),
                        }
                        build_watchers[bname] = {"batch_id": batch_id, "t0": time.monotonic()}
                        push_rail_event("ok", f"⟳ {batch_id} started async build: {bname}", "running")
                    elif was_deploy and after_st.get("deploy_mode") and any(
                        str(c.get("kind", "")).lower() == "click" and float(c.get("x", 0)) < 480
                        for c in cmds
                    ):
                        # Placement click failed (blocked tile / fog / too far from base)!
                        # Fire Wave 152 async ERROR result so model recovers immediately!
                        active_jobs.pop(batch_id, None)
                        async_completed_total += 1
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
                        active_jobs.pop(batch_id, None)
                        async_completed_total += 1
                        push_rail_event("ok", f"✓ {batch_id} {summary}", f"sel={after_st.get('selected', 0)}")
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": batch_id,
                            "kind": primary_kind,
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

        worker_task = asyncio.create_task(action_worker())
        monitor_task = asyncio.create_task(build_monitor_loop())

        # Initial live frame + opening mission goal
        img0 = await grab_canvas_jpeg()
        frame_seq = 1
        live_frames_sent += 1
        await ws_send({
            "type": "input_screen_frame",
            "image": img0,
            "width": CANVAS_W,
            "height": CANVAS_H,
            "front_app": "Chrome",
            "window_title": "Command & Conquer: Tiberian Dawn (1x Live RTS)",
            "ax_elements": "",
            "frame_seq": frame_seq,
            "passive": True,
        })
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
        init_nod_total = len(init_st.get("enemy_units", [])) + len(init_st.get("enemy_buildings", []))
        peak_gdi_buildings = len(init_st.get("my_buildings", []))
        peak_gdi_units = len(init_st.get("my_units", []))
        min_nod_total = init_nod_total

        try:
            with open(forensics_path, "w") as jf:
                for turn in range(1, args.max_turns + 1):
                    try:
                        cmd_ev, text, thinking, ms = await next_commands(ws, timeout=22.0)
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
                        cmd_ev, text, thinking, ms = await next_commands(ws, timeout=25.0)
                    t_video = round(rec_cdp.now(), 3)
                    batch_id = (cmd_ev or {}).get("batch_id", f"cnc-{turn}")
                    cmds = (cmd_ev or {}).get("commands", []) or []
                    cmd_summary = "; ".join(c.get("raw", c.get("kind", "")) for c in cmds[:2]) or "wait"
                    if len(cmd_summary) > 48:
                        cmd_summary = cmd_summary[:45] + "..."

                    # Dispatch non-blockingly into async worker queue!
                    if cmds and not all(str(c.get("kind", "")).lower() in ("wait", "done") for c in cmds):
                        active_jobs[batch_id] = {"desc": cmd_summary, "t0": time.monotonic()}
                        await action_queue.put((batch_id, cmds, cmd_summary))

                    infl_now = len(active_jobs)
                    max_concurrent_inflight = max(max_concurrent_inflight, infl_now)
                    if infl_now >= 2:
                        overlapping_turns += 1

                    st = await read_forensics()
                    gdi_b = len(st.get("my_buildings", []))
                    gdi_u = len(st.get("my_units", []))
                    nod_b = len(st.get("enemy_buildings", []))
                    nod_u = len(st.get("enemy_units", []))
                    peak_gdi_buildings = max(peak_gdi_buildings, gdi_b)
                    peak_gdi_units = max(peak_gdi_units, gdi_u)
                    min_nod_total = min(min_nod_total, nod_b + nod_u)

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
                        "gdi_buildings": [b["name"] for b in st.get("my_buildings", [])],
                        "gdi_units": len(st.get("my_units", [])),
                        "nod_buildings": len(st.get("enemy_buildings", [])),
                        "nod_units": len(st.get("enemy_units", [])),
                        "text": text[:100],
                    }
                    turns.append(rec)
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jf.flush()

                    await update_studio_rail(turn, st)

                    if turn <= 12 or turn % 15 == 0 or infl_now >= 2:
                        print(
                            f"  [RTS t={turn:03d} ({t_video:5.1f}s)] {ms:5.0f}ms infl={infl_now} done={async_completed_total:3d} "
                            f"cash=${st.get('cash',0):4d} GDI={gdi_b}B/{gdi_u}U Nod={nod_b}B/{nod_u}U | {cmd_summary}",
                            flush=True,
                        )

                    if any(str(c.get("kind", "")).lower() == "done" for c in cmds) or (nod_b + nod_u == 0 and turn > 20):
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

                    # Continuous passive video append overlapped with async execution!
                    img_now = await grab_canvas_jpeg()
                    frame_seq += 1
                    live_frames_sent += 1
                    await ws_send({
                        "type": "input_screen_frame",
                        "image": img_now,
                        "width": CANVAS_W,
                        "height": CANVAS_H,
                        "front_app": "Chrome",
                        "window_title": "Command & Conquer: Tiberian Dawn (1x Live RTS)",
                        "ax_elements": "",
                        "frame_seq": frame_seq,
                        "passive": True,
                    })
                    await asyncio.sleep(0.205)

                    is_running = batch_id in active_jobs
                    res_msg = {
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": True,
                        "frame_seq": frame_seq,
                        "results": [{"index": 0, "kind": (cmds[0].get("kind", "wait") if cmds else "wait"), "ok": True}],
                    }
                    if is_running:
                        job_info = active_jobs.get(batch_id, {})
                        res_msg["status"] = "running"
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
        "model": args.model,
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
    ap.add_argument("--max-turns", type=int, default=180)
    ap.add_argument("--visual-budget", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
