#!/usr/bin/env python3
"""Flagship Hardcore Showcase: Autonomous 3D WebGL Action Game Authoring -> Multi-Round
Live Playtest & Visual Debugging (V1 -> V2 -> V3) -> Full 3D Boss Victory @ 30 FPS.

Zero hand-written game code, zero fabricated diffs, zero paused clock:
  1. Phase 1 (Author V1): DeepSeek-V4.1 writes a complete Three.js WebGL2 3D third-person
     action combat arena ("Solstice Vanguard 3D") from scratch.
  2. Phase 2 (Playtest V1 @ 30 FPS): Loads V1 in hardware-accelerated Chrome WebGL2 and
     actively playtests it live via /v1/realtime while collecting console errors & screenshots.
  3. Phase 3 (Visual Critique #1 & V2 Fix): Model inspects real V1 combat screenshots +
     console errors + playtest metrics, writes an engineering critique, and ships V2 (exact diff).
  4. Phase 4 (Playtest V2 @ 30 FPS): Model live-playtests V2 in Chrome WebGL2 and captures
     real combat screenshots & metrics.
  5. Phase 5 (Visual Critique #2 & V3 Polish): Model inspects real V2 screenshots + metrics,
     writes a second critique, and ships V3 with refined 3D telegraphs, lighting & boss feel.
  6. Phase 6 (Full Live Playthrough to Boss Victory @ 30 FPS): Model plays its own V3 3D
     game purely from live WebGL pixels across Wave 1 -> Wave 2 -> Final 3D Boss until
     VICTORY (Brass Colossus defeated).
"""
import argparse
import asyncio
import base64
import difflib
import functools
import http.server
import io
import json
import os
import re
import statistics
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
DEFAULT_OUT = Path(os.environ.get(
    "SHOWCASE_3D_OUT",
    "/tmp/sky_showcase_3d_action_v1",
))
HTTP_BASE = os.environ.get("SKY_DSV41_HTTP", "http://127.0.0.1:43500")
WS_URL = os.environ.get("SKY_DSV41_WS", "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
VIEW_W, VIEW_H = 1920, 993
VLM_W, VLM_H = 462, 378  # Exact 42px vision cells (11x9)

BUILD_V1_PROMPT = """Write a complete, self-contained single-file HTML5 + Three.js WebGL 3D third-person action combat arena game named "Solstice Vanguard 3D".

STRICT TECHNICAL CONTRACT:
- Load Three.js from `<script src="/vendor/three.min.js"></script>` (Three.js r128 — use ONLY r128 geometries: BoxGeometry, CylinderGeometry, SphereGeometry, ConeGeometry, OctahedronGeometry, TorusGeometry, RingGeometry, PlaneGeometry; NEVER use CapsuleGeometry or external CDN URLs).
- Warm sunlit Mediterranean architectural aesthetic (NO dark blue/purple AI slop!):
  * Bright warm travertine sky & light atmospheric fog (`0xEFE4D2`).
  * Circular carved travertine stone arena (radius 19) with inlaid terracotta & burnished brass geometric floor rings, raised sandstone rim wall, and 8 fluted sandstone perimeter columns casting crisp real-time directional sunlight shadows (`renderer.shadowMap.enabled = true`, `THREE.PCFSoftShadowMap`, warm directional sun + hemisphere light).
- Articulated 3D Player Character (Solstice Vanguard):
  * Multi-part 3D figure: ivory/travertine tunic, terracotta cape, burnished brass pauldrons & helm crest, glowing golden solar blade, plus a crisp brass directional ring on the arena floor beneath the player so the player is unmistakable at a glance.
  * Smooth angled 3D follow camera (isometric/third-person perspective looking down ~48 deg at the arena so both player and enemies are clearly visible with rich 3D depth).
- Responsive Action Controls (listen on BOTH `window` and `document`, work cleanly for BOTH held keys AND discrete key presses):
  * `w` / `a` / `s` / `d` (and Arrow keys): 3D arena movement in camera-aligned directions. Each discrete key press ALSO nudges velocity/position cleanly (~2.2 arena units) so single taps move decisively!
  * `j`: Wide 3D sweeping golden sword arc slash (visible glowing arc mesh, damages enemies within range 5.2, hit-flash + knockback + sparks).
  * `k`: Solar Lance — fires a bright golden 3D energy spear projectile auto-aimed toward the nearest living enemy or boss (range 26, fast velocity, high clarity, 0.28s cooldown) so combat blends close sword slashes and ranged kiting!
  * `space`: Solar Dash — quick 5-unit directional dodge burst with 0.45s invulnerability frames + glowing brass afterimage rings!
  * `r`: Instant full restart if `gameOver` is true.
- 3-Stage Escalating 3D Combat Encounter (auto-starts immediately on load — NO blocking title screen!):
  * **Wave 1**: 3 Obsidian Sentinels (articulated dark basalt + crimson-core 3D guardians that stalk the player and execute a telegraphed crimson lunge).
  * **Wave 2**: 3 Obsidian Sentinels + 2 Crimson Prism Obelisks (floating 3D octahedral towers firing dodgeable glowing crimson plasma orbs).
  * **Wave 3 — Final 3D Boss ("The Brass Colossus")**: Towering multi-part 3D bronze/obsidian colossus with animated crown, spinning core, and 2 distinct telegraphed attacks:
    1) Expanding crimson ground shockwave ring (1.1s telegraph warning ring before detonation — player dashes or steps clear).
    2) Heavy charging slam with bright ground lane warning.
    Defeating the Boss triggers a celebratory golden burst, displays a crisp editorial banner `VICTORY — COLOSSUS DEFEATED`, and sets `window.__game3dStats.victory = true`!
- Fair, Playable Combat Balance (winnable live in ~80-220 turns by a skilled real-time player):
  * Player max HP = 120, enemy kills drop glowing olive/gold healing orbs (+20 HP on touch).
  * Sentinels HP ~45, Prism Obelisks HP ~50, Brass Colossus HP ~220; sword slash ~28 dmg, solar lance ~22 dmg.
- Minimal Editorial HUD (top-left warm translucent parchment pill: `HP`, `WAVE 1/3 | BOSS HP`, `ENEMIES`, `SCORE`; never obscures center arena) AND update every frame:
  `window.__game3dStats = { hp, maxHp, wave, enemiesAlive, bossHp, bossMaxHp, score, kills, hitsLanded, dashesUsed, victory, gameOver, playerX, playerZ, fps }`.

Keep the code clean, compact, and bug-free (~250-320 lines total, concise modern JS without verbose filler comments, MUST finish cleanly with `</html>` and closing triple backticks!).
Output ONLY the complete HTML document inside a single ```html ... ``` code fence."""

UPGRADE_V2_PROMPT_TMPL = """You are debugging and upgrading your own 3D WebGL action game ("Solstice Vanguard 3D") after LIVE playtesting V1 in Chrome!

LIVE V1 PLAYTEST EVIDENCE:
- Console / Runtime Errors observed: {console_errors}
- Live Playtest Telemetry after {play_turns} turns: {play_stats}
- Attached images: 2 REAL live WebGL screenshots captured during V1 playtest!

TASK:
1. First write 3 concise, honest engineering sentences diagnosing what you actually see in the V1 screenshots and playtest telemetry (lighting/contrast, 3D depth readability, enemy/player silhouette clarity, attack/telegraph visibility, camera framing, HUD layout, or any runtime/gameplay flaws).
2. Then output the COMPLETE upgraded `v2` HTML inside a single ```html ... ``` code fence that fixes every flaw you diagnosed AND meaningfully elevates the 3D action experience:
   - Fix any console error or stuck state (MUST have 0 console errors!).
   - Upgrade 3D visual craft: avoid blown-out overexposed white floor (use rich warm sandstone/travertine `#D8C39E` with darker inlaid stone tile seams and crisp shadows), add crisp floating 3D HP bars above damaged enemies & boss, unmistakable bright crimson ground telegraph rings before enemy/boss attacks, bold golden sword slash trail + glowing solar lance beam trail, impact hit-flash & 3D burst particles, brief 0.55s post-hit invulnerability frames so enemies cannot insta-kill the player in 1 second, and subtle camera kick on heavy hits.
   - Ensure movement (`w/a/s/d`), sword slash (`j`), auto-aimed solar lance (`k`), and dash (`space`) feel ultra-responsive on BOTH discrete taps and holds, and guarantee smooth progression Wave 1 -> Wave 2 -> Wave 3 Boss ("The Brass Colossus") -> `victory = true` (`VICTORY — COLOSSUS DEFEATED`).
   - Keep Three.js r128 compatibility (`<script src="/vendor/three.min.js"></script>`, NO `CapsuleGeometry`), keep total code concise (~280-360 lines so it finishes cleanly with `</html>`), and keep `window.__game3dStats` updated every frame.

CURRENT V1 SOURCE CODE:
```html
{prev_html}
```
Output your 3-sentence visual & gameplay diagnosis FIRST, followed by the complete upgraded V2 HTML inside a single ```html ... ``` code fence."""

UPGRADE_V3_PROMPT_TMPL = """This is Round 3 — your FINAL visual polish and boss-encounter tuning pass on "Solstice Vanguard 3D" after live-playtesting V2 in Chrome!

LIVE V2 PLAYTEST EVIDENCE:
- Console / Runtime Errors observed: {console_errors}
- Live Playtest Telemetry after {play_turns} turns: {play_stats}
- Attached images: 2 REAL live WebGL screenshots captured during V2 combat!

TASK:
1. First write 3 concise, honest engineering sentences evaluating V2's live screenshots and combat feel (what improved from V1, and what final visual polish or boss/combat clarity upgrade will make V3 shine).
2. Then output the COMPLETE polished `v3` HTML inside a single ```html ... ``` code fence:
   - Zero console errors, silky 60fps WebGL2 rendering with warm sunlit atmosphere (floating golden dust motes in the colosseum sunlight, crisp brass boss phase-2 aura when Boss HP < 50%, distinct wave-clear announcement banners `WAVE 2` / `BOSS: THE BRASS COLOSSUS` / `VICTORY — COLOSSUS DEFEATED`).
   - Make sure combat targeting & readability are crystal clear from live pixels: bold warm-gold player beacon ring, glowing crimson enemy rims & telegraph circles, floating boss HP bar at top-center during Wave 3, and reliable `k` (Solar Lance), `j` (Sword Slash), `space` (Dash), `w/a/s/d` (Move) controls so you can play V3 live from start to full Boss Victory!
   - Keep Three.js r128 compatibility (`<script src="/vendor/three.min.js"></script>`), keep total code concise (~300-380 lines ending cleanly with `</html>`), and keep `window.__game3dStats` updated every frame.

CURRENT V2 SOURCE CODE:
```html
{prev_html}
```
Output your 3-sentence V2 evaluation FIRST, followed by the complete final V3 HTML inside a single ```html ... ``` code fence."""

PLAY_3D_PROMPT = (
    "You are playing YOUR OWN 3D WebGL action game ('Solstice Vanguard 3D') LIVE from raw pixels at 30 FPS!\n"
    "CONTROLS (output 1-2 <sky_cmd>press ...</sky_cmd> commands per turn, zero prose!):\n"
    "- `press k`: Fire golden Solar Lance (auto-aimed ranged spear toward nearest enemy/boss — fast, high damage, ALWAYS fire when enemies or the Boss are visible!).\n"
    "- `press j`: Wide golden 3D Sword Slash (great when an enemy is right next to you!).\n"
    "- `press w` / `press a` / `press s` / `press d`: Move your brass/terracotta hero around the circular 3D colosseum to kite enemies, grab green/gold healing orbs, and dodge crimson projectiles or ground shockwaves!\n"
    "- `press space`: Solar Dash (invulnerable burst dodge away from red shockwave rings or lunging enemies!).\n"
    "- `press r`: ONLY if you see a GAME OVER screen.\n"
    "WINNING TACTICS (Wave 1 Sentinels -> Wave 2 Sentinels+Prisms -> Wave 3 Brass Colossus Boss -> VICTORY):\n"
    "- Continuously circle-strafe (`w`/`a`/`s`/`d` + `space` dash away from red glowing attack rings/projectiles) WHILE firing `press k` (Solar Lance) or `press j` (close melee) EVERY SINGLE TURN!\n"
    "- Example winning turns: `<sky_cmd>press d</sky_cmd><sky_cmd>press k</sky_cmd>` or `<sky_cmd>press space</sky_cmd><sky_cmd>press k</sky_cmd>` or `<sky_cmd>press j</sky_cmd><sky_cmd>press k</sky_cmd>`.\n"
    "- NEVER emit `wait` when enemies or the Boss are alive — keep moving, dodging red telegraphs, and firing `k`/`j` relentlessly until VICTORY!"
)

WORKSPACE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>ummInfer Studio — 3D Action Game Multi-Round Author, Debug & Boss Clear</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100vw; height: 100vh; overflow: hidden;
    background: #F4EDE0; color: #261E18;
    font-family: "Avenir Next", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .split { display: flex; width: 100vw; height: 100vh; }
  .pane-code {
    width: 42%; height: 100%; display: flex; flex-direction: column;
    background: #F7F1E5; border-right: 1px solid #DDD1BE;
  }
  .code-bar {
    height: 48px; padding: 0 18px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #E2D7C5; background: #EFE7D8;
    font-size: 13.5px; font-weight: 700; letter-spacing: 0.01em; color: #3D2F24;
  }
  .badge {
    font-size: 11.5px; padding: 4px 11px; border-radius: 999px;
    background: #E2D5BE; color: #3A2C22; font-weight: 700; letter-spacing: 0.04em;
  }
  .badge.live { background: #C85A36; color: #FAF3E6; }
  .badge.win { background: #4F7748; color: #FAF3E6; }
  .stats-strip {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;
    padding: 10px 16px; background: #F2E9DA; border-bottom: 1px solid #E2D7C5;
  }
  .chip {
    background: #FAF5EC; border: 1px solid #DFD3BF; border-radius: 8px;
    padding: 6px 9px;
  }
  .chip .k { font-size: 10px; text-transform: uppercase; letter-spacing: 0.07em; color: #8A7662; font-weight: 700; }
  .chip .v { font-size: 16px; font-weight: 700; color: #2A2018; margin-top: 1px; font-variant-numeric: tabular-nums; }
  .chip .v.terra { color: #C85A36; }
  .chip .v.olive { color: #4A6D43; }
  .code-body {
    flex: 1; overflow-y: auto; padding: 12px 14px;
    font-family: "SF Mono", "Menlo", "Monaco", monospace;
    font-size: 12.5px; line-height: 1.48; color: #2B211A; white-space: pre;
  }
  .line { display: flex; padding: 0 6px; border-radius: 3px; }
  .ln { width: 38px; color: #9C8B78; user-select: none; flex-shrink: 0; text-align: right; padding-right: 10px; }
  .txt { flex: 1; white-space: pre-wrap; word-break: break-all; }
  .line.add { background: rgba(91, 117, 83, 0.22); color: #1E3319; font-weight: 500; }
  .console-bar {
    min-height: 112px; max-height: 158px; overflow-y: auto;
    border-top: 1px solid #E2D7C5; background: #EFE7D8;
    padding: 10px 16px; font-family: "SF Mono", Menlo, monospace; font-size: 12px; color: #4A3B30;
    line-height: 1.45;
  }
  .console-bar .title {
    font-weight: 700; color: #9E4B2B; margin-bottom: 4px;
    font-family: "Avenir Next", sans-serif; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em;
  }
  .pane-preview {
    width: 58%; height: 100%; position: relative; background: #EFE4D2;
  }
  iframe { width: 100%; height: 100%; border: 0; display: block; background: #EFE4D2; }
</style>
</head>
<body>
<div class="split">
  <div class="pane-code">
    <div class="code-bar">
      <span id="file-label">solstice_vanguard_3d.html — authoring V1</span>
      <span id="phase-badge" class="badge">PHASE 1 · AUTHOR 3D V1</span>
    </div>
    <div class="stats-strip">
      <div class="chip"><div class="k">Build</div><div id="s-ver" class="v">V1</div></div>
      <div class="chip"><div class="k">Wave / Boss</div><div id="s-wave" class="v terra">1 / 3</div></div>
      <div class="chip"><div class="k">Hero HP</div><div id="s-hp" class="v olive">120</div></div>
      <div class="chip"><div class="k">Kills / Score</div><div id="s-score" class="v">0 · 0</div></div>
      <div class="chip"><div class="k">30 FPS Lat</div><div id="s-lat" class="v">—</div></div>
    </div>
    <div id="code-body" class="code-body"></div>
    <div class="console-bar">
      <div class="title">Visual Debug Critique &amp; Live WebGL Telemetry</div>
      <div id="console-log">Waiting for DeepSeek-V4.1 to author Solstice Vanguard 3D...</div>
    </div>
  </div>
  <div class="pane-preview">
    <iframe id="game-frame" src="about:blank"></iframe>
  </div>
</div>
<script>
  window.__setCode = (text, addedLines = [], label = null, badge = null, mode = '') => {
    if (label) document.getElementById('file-label').textContent = label;
    if (badge) {
      const b = document.getElementById('phase-badge');
      b.textContent = badge;
      b.className = 'badge' + (mode ? (' ' + mode) : '');
    }
    const addSet = new Set(addedLines || []);
    const el = document.getElementById('code-body');
    const lines = String(text || '').split('\\n');
    const frag = document.createDocumentFragment();
    lines.forEach((lnText, i) => {
      const row = document.createElement('div');
      row.className = 'line' + (addSet.has(i + 1) ? ' add' : '');
      const ln = document.createElement('span');
      ln.className = 'ln';
      ln.textContent = String(i + 1);
      const tx = document.createElement('span');
      tx.className = 'txt';
      tx.textContent = lnText;
      row.appendChild(ln);
      row.appendChild(tx);
      frag.appendChild(row);
    });
    el.innerHTML = '';
    el.appendChild(frag);
    if (addSet.size > 0) {
      const firstAdded = Math.min(...addSet);
      el.scrollTop = Math.max(0, (firstAdded - 6) * 19);
    } else {
      el.scrollTop = el.scrollHeight;
    }
  };
  window.__setLog = (msg) => {
    document.getElementById('console-log').textContent = msg;
  };
  window.__setStats = (st) => {
    if (st.ver !== undefined) document.getElementById('s-ver').textContent = st.ver;
    if (st.wave !== undefined) document.getElementById('s-wave').textContent = st.wave;
    if (st.hp !== undefined) document.getElementById('s-hp').textContent = st.hp;
    if (st.score !== undefined) document.getElementById('s-score').textContent = st.score;
    if (st.lat !== undefined) document.getElementById('s-lat').textContent = st.lat;
  };
  window.__loadGame = (verTag) => {
    document.getElementById('game-frame').src = '/game.html?v=' + encodeURIComponent(verTag) + '&ts=' + Date.now();
  };
</script>
</body>
</html>
"""


def call_chat_completion(messages, max_tokens=16384, temperature=0.3, effort="low"):
    payload = {
        "model": "deepseek-v41-native",
        "messages": messages,
        "max_tokens": min(int(max_tokens), 16384),
        "temperature": temperature,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{HTTP_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    return content, reasoning, dt, usage


def extract_html(text: str) -> tuple[str, str]:
    m = re.search(r"```html\s*\n(.*?)```", text, re.S | re.I)
    if m:
        pre = text[: m.start()].strip()
        return m.group(1).strip(), pre
    m2 = re.search(r"(<!doctype html.*</html>)", text, re.S | re.I)
    if m2:
        pre = text[: m2.start()].strip()
        return m2.group(1).strip(), pre
    raise RuntimeError(f"Could not find HTML block in model output ({len(text)} chars): {text[:400]}")


def compute_added_line_numbers(old_text: str, new_text: str) -> tuple[list[int], str]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff_str = "".join(difflib.unified_diff(old_lines, new_lines, fromfile="prev.html", tofile="next.html", n=2))
    added = []
    sm = difflib.SequenceMatcher(None, old_text.splitlines(), new_text.splitlines())
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            added.extend(range(j1 + 1, j2 + 1))
    return added, diff_str


def start_server(state: dict):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/workspace.html"):
                body = WORKSPACE_HTML.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            elif path == "/game.html":
                body = state["game_html"].encode("utf-8")
                ctype = "text/html; charset=utf-8"
            elif path == "/vendor/three.min.js":
                body = (VENDOR_DIR / "three.min.js").read_bytes()
                ctype = "application/javascript; charset=utf-8"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def stitch_side_by_side_b64(b64_list: list[str], out_w: int = 1176, out_h: int = 462) -> str:
    """Stitch 2 base64 JPEG screenshots side-by-side into ONE crisp image_url for /v1/chat/completions."""
    imgs = []
    for u in b64_list[:2]:
        raw = base64.b64decode(u.split(",", 1)[1])
        imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    if not imgs:
        return ""
    if len(imgs) == 1:
        im = imgs[0].resize((out_w, out_h), Image.Resampling.LANCZOS)
    else:
        half = out_w // 2
        im = Image.new("RGB", (out_w, out_h), (34, 26, 20))
        im.paste(imgs[0].resize((half - 4, out_h), Image.Resampling.LANCZOS), (0, 0))
        im.paste(imgs[1].resize((half - 4, out_h), Image.Resampling.LANCZOS), (half + 4, 0))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=84, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compress_jpeg_b64(png_or_jpg_bytes: bytes, w: int, h: int, q: int = 80) -> str:
    im = Image.open(io.BytesIO(png_or_jpg_bytes)).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def open_realtime(ws_url: str, max_steps: int, visual_budget: int = 8192):
    ws = await websockets.connect(ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None)
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": 56,
            "computer_use": {
                "enabled": True,
                "async_tools": True,
                "fuse_frame_query": True,
                "compact_action_tags": True,
                "action_preemption": True,
                "action_ttl_ms": 4000,
                "skill_profile": "reflex",
                "screen_width": VLM_W,
                "screen_height": VLM_H,
                "visual_budget_tokens": visual_budget,
                "max_steps": max_steps,
            },
        },
    }))
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(ev)


async def next_commands(ws, timeout=25.0):
    t0 = time.monotonic()
    cmd_ev = None
    while time.monotonic() - t0 < timeout:
        raw = await asyncio.wait_for(ws.recv(), timeout=max(1.0, timeout - (time.monotonic() - t0)))
        ev = json.loads(raw)
        et = ev.get("type", "")
        if et == "computer.commands":
            cmd_ev = ev
        elif et in ("response.completed", "response.cancelled"):
            return cmd_ev, (time.monotonic() - t0) * 1000.0
        elif et == "error":
            raise RuntimeError(f"Realtime error: {ev}")
    raise asyncio.TimeoutError("Timed out waiting for computer.commands")


async def play_round_live(
    page,
    rec: CdpRecorder,
    ver_label: str,
    max_turns: int,
    video_fps: float,
    stop_on_victory: bool,
    out_dir: Path,
    dialogue: list,
    play_log_out: list,
):
    """Play the currently loaded 3D WebGL game live via /v1/realtime at 30 FPS."""
    iframe_el = await page.query_selector("#game-frame")
    box = await iframe_el.bounding_box()
    # Focus the game iframe once cleanly
    await page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    await asyncio.sleep(0.18)

    async def grab_game_jpg(w=VLM_W, h=VLM_H, q=78) -> str:
        raw = await iframe_el.screenshot(type="jpeg", quality=q)
        return compress_jpeg_b64(raw, w, h, q=q)

    async def grab_game_hq_b64() -> str:
        raw = await iframe_el.screenshot(type="jpeg", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")

    async def read_stats() -> dict:
        try:
            frame = page.frame_locator("#game-frame")
            # Evaluate on the actual child frame
            for f in page.frames:
                if "game.html" in (f.url or ""):
                    st = await f.evaluate("() => window.__game3dStats || {}")
                    if isinstance(st, dict):
                        return st
        except Exception:
            pass
        return {}

    ws = await open_realtime(WS_URL, max_steps=max_turns + 40, visual_budget=8192)
    ws_lock = asyncio.Lock()
    frame_lock = asyncio.Lock()
    stop_ev = asyncio.Event()
    frame_seq = 0
    live_frames_sent = 0

    async def ws_send(payload: dict):
        async with ws_lock:
            await ws.send(json.dumps(payload))

    async def push_frame(trigger_turn=False):
        nonlocal frame_seq, live_frames_sent
        async with frame_lock:
            img = await grab_game_jpg()
            frame_seq += 1
            live_frames_sent += 1
            msg = {
                "type": "input_screen_frame",
                "image": img,
                "width": VLM_W,
                "height": VLM_H,
                "front_app": "Chrome",
                "window_title": f"Solstice Vanguard 3D ({ver_label})",
                "ax_elements": "",
                "frame_seq": frame_seq,
                "passive": True,
            }
            if trigger_turn:
                msg["trigger_turn"] = True
            await ws_send(msg)
            return frame_seq

    async def video_loop():
        if video_fps <= 0:
            return
        dt_target = 1.0 / video_fps
        while not stop_ev.is_set():
            t0 = time.monotonic()
            try:
                await push_frame(False)
            except Exception:
                pass
            await asyncio.sleep(max(0.005, dt_target - (time.monotonic() - t0)))

    KEY_MAP = {
        "w": "KeyW", "up": "KeyW", "arrowup": "KeyW",
        "s": "KeyS", "down": "KeyS", "arrowdown": "KeyS",
        "a": "KeyA", "left": "KeyA", "arrowleft": "KeyA",
        "d": "KeyD", "right": "KeyD", "arrowright": "KeyD",
        "j": "KeyJ", "k": "KeyK", "space": "Space", " ": "Space", "r": "KeyR",
    }

    action_q: asyncio.Queue = asyncio.Queue()

    async def key_worker():
        while True:
            item = await action_q.get()
            if item is None:
                action_q.task_done()
                break
            batch_id, keys = item
            try:
                move_keys = [k for k in keys if k in ("KeyW", "KeyA", "KeyS", "KeyD")]
                act_keys = [k for k in keys if k not in ("KeyW", "KeyA", "KeyS", "KeyD")]
                for mk in move_keys[:1]:
                    await page.keyboard.down(mk)
                for ak in act_keys[:2]:
                    await page.keyboard.down(ak)
                    await asyncio.sleep(0.045)
                    await page.keyboard.up(ak)
                if move_keys:
                    await asyncio.sleep(0.19)
                    for mk in move_keys[:1]:
                        await page.keyboard.up(mk)
                await ws_send({
                    "type": "computer.async.result",
                    "batch_id": batch_id,
                    "kind": "press",
                    "ok": True,
                    "status": "succeeded",
                    "summary": "+".join(keys) or "ok",
                })
            except Exception as exc:
                await ws_send({
                    "type": "computer.async.result",
                    "batch_id": batch_id,
                    "kind": "press",
                    "ok": False,
                    "error": str(exc)[:120],
                })
            finally:
                action_q.task_done()

    vtask = asyncio.create_task(video_loop())
    wtask = asyncio.create_task(key_worker())

    shots = []
    shots.append(await grab_game_hq_b64())
    await push_frame(False)
    await ws_send({"type": "input_text", "text": PLAY_3D_PROMPT})

    lats = []
    final_st = {}
    victory_turn = None
    restarts = 0
    try:
        for turn in range(1, max_turns + 1):
            try:
                cmd_ev, ms = await next_commands(ws, timeout=18.0)
            except asyncio.TimeoutError:
                await push_frame(trigger_turn=True)
                cmd_ev, ms = await next_commands(ws, timeout=22.0)
            t_vid = round(rec.now(), 3)
            if turn > 1:
                lats.append(ms)
            batch_id = (cmd_ev or {}).get("batch_id", f"p3d-{ver_label}-{turn}")
            cmds = (cmd_ev or {}).get("commands", []) or []
            parsed_keys = []
            raw_acts = []
            for c in cmds[:3]:
                kind = str(c.get("kind", "")).lower()
                if kind == "press":
                    k_in = str(c.get("key", "")).strip().lower()
                    if k_in in KEY_MAP:
                        parsed_keys.append(KEY_MAP[k_in])
                        raw_acts.append(k_in)
                elif kind == "click":
                    parsed_keys.append("KeyK")
                    raw_acts.append("k")
            if parsed_keys:
                await action_q.put((batch_id, parsed_keys))

            await asyncio.sleep(0.18)
            st = await read_stats()
            final_st = st

            # If gameOver during full boss run, let the model or instant R-press retry cleanly
            if stop_on_victory and st.get("gameOver") and not st.get("victory") and turn < max_turns - 10:
                restarts += 1
                await page.keyboard.press("KeyR")
                await asyncio.sleep(0.25)
                dialogue.append({"t_video": t_vid, "role": "user", "text": f"Respawned (#{restarts}) — dodge the crimson shockwave & finish the Boss!"})

            wave_val = st.get("wave", 1)
            boss_hp = st.get("bossHp", 0)
            boss_max = st.get("bossMaxHp", 0)
            wave_txt = f"BOSS {int(boss_hp)}/{int(boss_max)}" if (wave_val >= 3 and boss_max) else f"{wave_val} / 3"
            med_ms = statistics.median(lats) if lats else ms
            await page.evaluate("(s) => window.__setStats && window.__setStats(s)", {
                "ver": ver_label,
                "wave": wave_txt,
                "hp": f"{int(st.get('hp', 0))}/{int(st.get('maxHp', 120))}",
                "score": f"{int(st.get('kills', 0))} · {int(st.get('score', 0))}",
                "lat": f"{med_ms:.0f} ms",
            })

            play_log_out.append({
                "version": ver_label,
                "turn": turn,
                "t_video": t_vid,
                "latency_ms": round(ms, 1),
                "actions": raw_acts or ["wait"],
                "wave": wave_val,
                "hp": st.get("hp", 0),
                "kills": st.get("kills", 0),
                "enemiesAlive": st.get("enemiesAlive", 0),
                "bossHp": boss_hp,
                "score": st.get("score", 0),
                "victory": bool(st.get("victory", False)),
            })

            if turn == max(8, max_turns // 2):
                shots.append(await grab_game_hq_b64())

            if turn <= 6 or turn % 15 == 0 or st.get("victory"):
                print(
                    f"  [3D {ver_label} t={turn:03d} ({t_vid:5.1f}s)] {ms:5.0f}ms "
                    f"wave={wave_txt} hp={st.get('hp',0)} kills={st.get('kills',0)} alive={st.get('enemiesAlive',0)} score={st.get('score',0)} | {','.join(raw_acts) or 'wait'}",
                    flush=True,
                )

            if stop_on_victory and st.get("victory"):
                victory_turn = turn
                shots.append(await grab_game_hq_b64())
                await page.evaluate(
                    "() => { const b=document.getElementById('phase-badge'); b.textContent='★ VICTORY — 3D BOSS DEFEATED'; b.className='badge win'; }"
                )
                print(f"\n  ★★★ [3D BOSS VICTORY at {ver_label} turn {turn} ({t_vid:.1f}s)!] score={st.get('score',0)} kills={st.get('kills',0)} ★★★", flush=True)
                await ws_send({
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": True,
                    "results": [{"index": 0, "kind": "done", "ok": True}],
                })
                await asyncio.sleep(2.4)
                break

            img_after = await grab_game_jpg()
            frame_seq += 1
            live_frames_sent += 1
            await ws_send({
                "type": "computer.command.results",
                "batch_id": batch_id,
                "aborted": False,
                "has_done": False,
                "results": [{"index": 0, "kind": "press", "ok": True, "status": "running", "summary": "+".join(raw_acts) or "move"}],
                "screen_changed": True,
                "image": img_after,
                "width": VLM_W,
                "height": VLM_H,
                "frame_seq": frame_seq,
                "window_title": f"Solstice Vanguard 3D ({ver_label}) | Wave {wave_txt}",
            })
    finally:
        stop_ev.set()
        vtask.cancel()
        await action_q.put(None)
        await wtask
        try:
            await ws.close()
        except Exception:
            pass

    if len(shots) < 2:
        shots.append(await grab_game_hq_b64())
    return {
        "version": ver_label,
        "turns": len([p for p in play_log_out if p["version"] == ver_label]),
        "latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "live_frames_sent": live_frames_sent,
        "restarts": restarts,
        "victory": bool(final_st.get("victory", False)),
        "victory_turn": victory_turn,
        "final_stats": final_st,
        "shots_b64": shots[:2],
    }


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {"game_html": "<!doctype html><html><body style='background:#EFE4D2'></body></html>"}
    srv, port = start_server(state)
    base_url = f"http://127.0.0.1:{port}"
    dialogue = []
    play_log = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            executable_path=CHROME_PATH,
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
            ],
        )
        ctx = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
        page = await ctx.new_page()

        console_errors: list[str] = []
        page.on("pageerror", lambda err: console_errors.append(f"pageerror: {err}"))
        page.on("console", lambda msg: console_errors.append(f"console.error: {msg.text}") if msg.type == "error" else None)

        await page.goto(f"{base_url}/workspace.html", wait_until="networkidle")
        rec = CdpRecorder(out_dir, quality=88)
        await rec.start(page)
        await asyncio.sleep(0.3)

        # ================= PHASE 1: AUTHOR 3D GAME V1 =================
        dialogue.append({"t_video": round(rec.now(), 2), "role": "user", "text": "Build a sunlit 3D WebGL action arena game (Solstice Vanguard 3D) with 3 waves & a final 3D Boss!"})
        print("\n[PHASE 1] DeepSeek-V4.1 authoring Solstice Vanguard 3D (V1)...", flush=True)
        v1_raw, _v1_think, v1_sec, _ = await asyncio.to_thread(call_chat_completion, [{"role": "user", "content": BUILD_V1_PROMPT}], 16384, 0.35, "low")
        v1_html, _ = extract_html(v1_raw)
        (out_dir / "v1_3d_action.html").write_text(v1_html, encoding="utf-8")
        state["game_html"] = v1_html
        v1_lines = len(v1_html.splitlines())
        print(f"  [V1] authored {v1_lines} lines in {v1_sec:.1f}s", flush=True)

        await page.evaluate(
            "([code, lbl, badge]) => window.__setCode(code, [], lbl, badge, false)",
            [v1_html, f"solstice_vanguard_3d.html — V1 ({v1_lines} lines in {v1_sec:.1f}s)", "PHASE 1 · V1 AUTHORED"],
        )
        await page.evaluate("() => window.__loadGame('v1')")
        await asyncio.sleep(2.2)

        # ================= PHASE 2: PLAYTEST V1 LIVE @ 30 FPS =================
        console_errors.clear()
        await page.evaluate("() => window.__loadGame('v1_play')")
        await asyncio.sleep(1.4)
        await page.evaluate(
            "([lbl, badge]) => { document.getElementById('file-label').textContent=lbl; const b=document.getElementById('phase-badge'); b.textContent=badge; b.className='badge live'; }",
            [f"solstice_vanguard_3d.html — Live Playtest V1 ({args.playtest_turns} turns @ 30 FPS)", "PHASE 2 · PLAYTEST V1"],
        )
        await page.evaluate("() => window.__setLog('Live playtesting V1 in Chrome WebGL2 @ 30 FPS to detect visual & gameplay flaws...')")
        print(f"\n[PHASE 2] Live playtesting V1 ({args.playtest_turns} turns @ 30 FPS)...", flush=True)
        r1 = await play_round_live(page, rec, "V1", args.playtest_turns, args.video_fps, False, out_dir, dialogue, play_log)
        v1_errors = list(console_errors)
        print(f"  [V1 PLAYTEST] errors={len(v1_errors)} p50={r1['latency_ms_p50']}ms stats={r1['final_stats']}", flush=True)

        # ================= PHASE 3: VISUAL CRITIQUE #1 & V2 UPGRADE =================
        dialogue.append({"t_video": round(rec.now(), 2), "role": "user", "text": "Inspect your real V1 WebGL screenshots & telemetry — fix bugs and elevate 3D lighting, telegraphs & combat feel in V2!"})
        await page.evaluate("() => window.__setLog('DeepSeek-V4.1 inspecting 2 live V1 WebGL screenshots + telemetry to ship V2...')")
        print("\n[PHASE 3] Multimodal visual critique #1 -> authoring V2 upgrade...", flush=True)
        v2_prompt = UPGRADE_V2_PROMPT_TMPL.format(
            console_errors=json.dumps(v1_errors[:8]),
            play_turns=r1["turns"],
            play_stats=json.dumps(r1["final_stats"]),
            prev_html=v1_html,
        )
        v2_sheet = stitch_side_by_side_b64(r1["shots_b64"])
        v2_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": v2_sheet}},
                {"type": "text", "text": v2_prompt},
            ],
        }]
        v2_raw, _v2_think, v2_sec, _ = await asyncio.to_thread(call_chat_completion, v2_msgs, 16384, 0.35, "low")
        v2_html, v1_critique = extract_html(v2_raw)
        (out_dir / "v2_3d_action.html").write_text(v2_html, encoding="utf-8")
        v1_v2_added, v1_v2_diff = compute_added_line_numbers(v1_html, v2_html)
        (out_dir / "v1_to_v2.diff").write_text(v1_v2_diff, encoding="utf-8")
        state["game_html"] = v2_html
        v2_lines = len(v2_html.splitlines())
        print(f"  [V2] +{len(v1_v2_added)} lines ({v2_lines}L total in {v2_sec:.1f}s) | critique: {v1_critique[:160]}", flush=True)

        await page.evaluate(
            "([code, added, lbl, badge]) => window.__setCode(code, added, lbl, badge, '')",
            [v2_html, v1_v2_added, f"solstice_vanguard_3d.html — V2 (+{len(v1_v2_added)} diff lines)", "PHASE 3 · V2 DEBUG PATCH"],
        )
        await page.evaluate("(msg) => window.__setLog(msg)", f"[V1->V2 Critique] {v1_critique[:360]}")
        console_errors.clear()
        await page.evaluate("() => window.__loadGame('v2')")
        await asyncio.sleep(2.0)

        # ================= PHASE 4: PLAYTEST V2 LIVE @ 30 FPS =================
        await page.evaluate(
            "([lbl, badge]) => { document.getElementById('file-label').textContent=lbl; const b=document.getElementById('phase-badge'); b.textContent=badge; b.className='badge live'; }",
            [f"solstice_vanguard_3d.html — Live Playtest V2 ({args.playtest_turns} turns @ 30 FPS)", "PHASE 4 · PLAYTEST V2"],
        )
        print(f"\n[PHASE 4] Live playtesting V2 ({args.playtest_turns} turns @ 30 FPS)...", flush=True)
        r2 = await play_round_live(page, rec, "V2", args.playtest_turns, args.video_fps, False, out_dir, dialogue, play_log)
        v2_errors = list(console_errors)
        print(f"  [V2 PLAYTEST] errors={len(v2_errors)} p50={r2['latency_ms_p50']}ms stats={r2['final_stats']}", flush=True)

        # ================= PHASE 5: VISUAL CRITIQUE #2 & V3 FINAL POLISH =================
        dialogue.append({"t_video": round(rec.now(), 2), "role": "user", "text": "Final polish round! Inspect V2 combat screenshots, tune atmosphere & boss telegraphs in V3, then beat the Brass Colossus live!"})
        await page.evaluate("() => window.__setLog('DeepSeek-V4.1 inspecting live V2 screenshots for Round 3 V3 polish & Boss tuning...')")
        print("\n[PHASE 5] Multimodal visual critique #2 -> authoring V3 final polish...", flush=True)
        v3_prompt = UPGRADE_V3_PROMPT_TMPL.format(
            console_errors=json.dumps(v2_errors[:8]),
            play_turns=r2["turns"],
            play_stats=json.dumps(r2["final_stats"]),
            prev_html=v2_html,
        )
        v3_sheet = stitch_side_by_side_b64(r2["shots_b64"])
        v3_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": v3_sheet}},
                {"type": "text", "text": v3_prompt},
            ],
        }]
        v3_raw, _v3_think, v3_sec, _ = await asyncio.to_thread(call_chat_completion, v3_msgs, 16384, 0.35, "low")
        v3_html, v2_critique = extract_html(v3_raw)
        (out_dir / "v3_3d_action.html").write_text(v3_html, encoding="utf-8")
        v2_v3_added, v2_v3_diff = compute_added_line_numbers(v2_html, v3_html)
        (out_dir / "v2_to_v3.diff").write_text(v2_v3_diff, encoding="utf-8")
        state["game_html"] = v3_html
        v3_lines = len(v3_html.splitlines())
        print(f"  [V3] +{len(v2_v3_added)} lines ({v3_lines}L total in {v3_sec:.1f}s) | critique: {v2_critique[:160]}", flush=True)

        await page.evaluate(
            "([code, added, lbl, badge]) => window.__setCode(code, added, lbl, badge, '')",
            [v3_html, v2_v3_added, f"solstice_vanguard_3d.html — V3 Final (+{len(v2_v3_added)} diff lines)", "PHASE 5 · V3 FINAL POLISH"],
        )
        await page.evaluate("(msg) => window.__setLog(msg)", f"[V2->V3 Polish] {v2_critique[:360]}")
        console_errors.clear()
        await page.evaluate("() => window.__loadGame('v3')")
        await asyncio.sleep(2.0)

        # ================= PHASE 6: FULL LIVE PLAYTHROUGH TO 3D BOSS VICTORY =================
        await page.evaluate(
            "([lbl, badge]) => { document.getElementById('file-label').textContent=lbl; const b=document.getElementById('phase-badge'); b.textContent=badge; b.className='badge live'; }",
            ["solstice_vanguard_3d.html — V3 Full Live Playthrough to 3D Boss Victory", "PHASE 6 · LIVE BOSS RUN @ 30 FPS"],
        )
        print(f"\n[PHASE 6] Full live playthrough of V3 to 3D Boss Victory (max {args.boss_turns} turns @ 30 FPS)...", flush=True)
        r3 = await play_round_live(page, rec, "V3", args.boss_turns, args.video_fps, True, out_dir, dialogue, play_log)
        v3_errors = list(console_errors)

        cdp_meta = await rec.stop()
        await browser.close()
    srv.shutdown()

    report = {
        "showcase": "3D_Action_Dev_Debug_Boss",
        "model": "deepseek-v41-native",
        "game_title": "Solstice Vanguard 3D",
        "video_fps": args.video_fps,
        "rounds_engineered": 3,
        "v1_lines": v1_lines,
        "v1_seconds": round(v1_sec, 2),
        "v1_console_errors": v1_errors,
        "v1_playtest": {k: v for k, v in r1.items() if k != "shots_b64"},
        "v1_critique": v1_critique,
        "v2_lines": v2_lines,
        "v2_changed_lines": len(v1_v2_added),
        "v2_seconds": round(v2_sec, 2),
        "v2_console_errors": v2_errors,
        "v2_playtest": {k: v for k, v in r2.items() if k != "shots_b64"},
        "v2_critique": v2_critique,
        "v3_lines": v3_lines,
        "v3_changed_lines": len(v2_v3_added),
        "v3_seconds": round(v3_sec, 2),
        "v3_console_errors": v3_errors,
        "v3_boss_run": {k: v for k, v in r3.items() if k != "shots_b64"},
        "total_live_play_turns": r1["turns"] + r2["turns"] + r3["turns"],
        "total_live_frames_sent": r1["live_frames_sent"] + r2["live_frames_sent"] + r3["live_frames_sent"],
        "boss_defeated": bool(r3["victory"]),
        "victory": bool(r3["victory"]),
        "final_game_stats": r3["final_stats"],
        "play_log": play_log,
        "dialogue": dialogue,
        "cdp_frames_meta": str(cdp_meta),
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k not in ("play_log", "dialogue", "v1_critique", "v2_critique")}
    print("\n=== 3D ACTION DEV-DEBUG-BOSS AUDIT ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--playtest-turns", type=int, default=24)
    ap.add_argument("--boss-turns", type=int, default=320)
    ap.add_argument("--video-fps", type=float, default=30.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
