#!/usr/bin/env python3
"""Showcase C: 100% Model-Authored Live Code -> Visually Inspect & Upgrade -> Live Play Loop.

Zero hand-written game code, zero fabricated diffs, zero paused clock:
  1. DeepSeek-V4.1 (/v1/chat/completions) writes a complete single-file HTML5 game from scratch.
  2. The exact generated file loads in a live Chrome split-screen workspace (warm editorial paper
     code pane on the left, live running game iframe on the right).
  3. DeepSeek-V4.1 receives the actual live screenshot of its running game + a live user upgrade
     request, critiques what it sees, and outputs an upgraded version (real unified diff shown).
  4. DeepSeek-V4.1 (/v1/realtime) plays the exact game it just built purely from live pixels.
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
DEFAULT_OUT = Path(os.environ.get(
    "SHOWCASE_C_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_c_code_debug_play",
))
HTTP_BASE = os.environ.get("SKY_DSV41_HTTP", "http://127.0.0.1:43500")
WS_URL = os.environ.get("SKY_DSV41_WS", "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
VIEW_W, VIEW_H = 1920, 993  # Exact 1:1 match with macOS Chrome Page.startScreencast (0.00 px jitter)
VLM_W, VLM_H = 420, 378     # 10x9 exact 42px cells: ~100 vision tokens so live-append ingest fits inside the async overlap window

BUILD_PROMPT = """Write a complete, self-contained single-file HTML5 Canvas arcade game named "Terracotta Bastion" (a multi-wave brick-breaker with moving mid-lane patrol bumpers).
Requirements:
- Warm non-AI editorial daylight aesthetic: travertine cream background (#FAF3E6), terracotta (#C85A36), ochre (#D99B43), olive (#5B7553), deep espresso ink (#261E18) — NO dark neon blue/purple.
- Canvas fills 100% of the viewport cleanly (responsive resize, no scrollbars, crisp DPR scaling).
- 3 rows × 7 columns of rounded brick tiles (21 bricks total per wave so Wave 1 can be cleanly cleared in ~60–150 real-time turns!) with soft warm shadows (top row armored 2-HP bricks with warm bronze rim), a slowly oscillating mid-lane olive bumper bar that dynamically deflects the ball, a wide responsive paddle at the bottom (width ~20% of canvas so it's fun to play in real time), and a bold high-contrast espresso/crimson ball that auto-launches immediately on page load (no click-to-start barrier!).
- Smooth 60fps physics with brisk, playable ball speed (~350-400 px/s) and automatic next-wave respawn (`wave` increments when all 21 bricks in the wave clear, plus display a brief "WAVE CLEARED!" banner!).
- Controls: ArrowLeft / ArrowRight (and A / D) move the paddle smoothly both on keydown hold AND on single discrete key presses (each ArrowLeft/ArrowRight press should nudge the paddle cleanly by ~70px if tapped, or glide smoothly if held).
- If the ball misses the paddle, increment a `misses` counter and immediately auto-relaunch from the paddle after 0.55s (never freeze on a Game Over screen; track score, wave, bricks cleared, and misses cleanly in a subtle top-left HUD AND expose `window.__gameStats = { score, wave, bricksCleared, bricksTotal, misses, combo, powerupsCaught, ballX, ballY, paddleX }`).
- Keep the code clean and concise (~160–220 lines total) with zero external libraries or CDN URLs.
Output ONLY the complete HTML document inside a single ```html ... ``` code fence."""

UPGRADE_PROMPT = """Look closely at the live screenshot of the game you just wrote running in Chrome.
First, write 2 short sentences of honest visual critique describing what you see on screen (layout, spacing, ball/paddle/bumper clarity, any defects).
Then upgrade `game.html` to:
1. Fix any visual/layout/playability flaw you noticed in the screenshot (ensure the HUD never overlaps the bricks, paddle is wide & clearly visible, ball contrast is unmistakable, and discrete ArrowLeft/ArrowRight taps move the paddle smoothly by ~85px so a live player can track the ball accurately).
2. Add gleaming gold/brass bonus bricks (+50 pts), falling catchable brass power-up orbs dropped by gold bricks (temporarily widening the paddle + awarding +100 pts, incrementing `powerupsCaught`), warm burst particles + subtle screen-shake on brick hit, a live combo/wave badge, and a soft paddle trajectory indicator line.
3. Keep `window.__gameStats = { score, wave, bricksCleared, bricksTotal, misses, combo, powerupsCaught, ballX, ballY, paddleX }` updated every frame and never freeze on miss (auto-relaunch after 0.5s).
Output your 2-sentence visual critique FIRST, followed by the complete upgraded HTML inside a single ```html ... ``` code fence."""

PLAY_PROMPT = (
    "You are now playing Terracotta Bastion — the exact multi-wave HTML5 game you just built and upgraded! "
    "The screenshot shows the live game canvas directly.\n"
    "Output ONLY <sky_cmd>press left</sky_cmd>, <sky_cmd>press right</sky_cmd>, or <sky_cmd>wait 120</sky_cmd> (1-2 commands, zero prose).\n"
    "Track the falling ball (and catch falling gold power-up orbs when safe) vs your bottom paddle:\n"
    "  - Ball LEFT of paddle center -> <sky_cmd>press left</sky_cmd> (twice if far)\n"
    "  - Ball RIGHT of paddle center -> <sky_cmd>press right</sky_cmd> (twice if far)\n"
    "  - Paddle already centered under ball -> <sky_cmd>wait 120</sky_cmd>.\n"
    "NEVER spam the same key when pinned at a wall — actively track left AND right!"
)

WORKSPACE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>ummInfer Studio — Live Code, Inspect & Play</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100vw; height: 100vh; overflow: hidden;
    background: #F4EDE0; color: #261E18;
    font-family: "Avenir Next", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .split {
    display: flex; width: 100vw; height: 100vh;
  }
  .pane-code {
    width: 44%; height: 100%; display: flex; flex-direction: column;
    background: #F7F1E5; border-right: 1px solid #DDD1BE;
  }
  .code-bar {
    height: 46px; padding: 0 20px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #E2D7C5; background: #EFE7D8;
    font-size: 14px; font-weight: 600; letter-spacing: 0.02em; color: #4A3B30;
  }
  .badge {
    font-size: 12px; padding: 3px 10px; border-radius: 999px;
    background: #E2D5BE; color: #3A2C22; font-weight: 600;
  }
  .badge.live { background: #C85A36; color: #FAF3E6; }
  .code-body {
    flex: 1; overflow: hidden; padding: 14px 16px;
    font-family: "SF Mono", "Menlo", "Monaco", monospace;
    font-size: 13px; line-height: 1.52; color: #2B211A;
    white-space: pre; overflow-y: auto;
  }
  .line { display: flex; padding: 0 6px; border-radius: 3px; }
  .ln { width: 38px; color: #9C8B78; user-select: none; flex-shrink: 0; text-align: right; padding-right: 12px; }
  .txt { flex: 1; white-space: pre-wrap; word-break: break-all; }
  .line.add { background: rgba(91, 117, 83, 0.20); color: #1E3319; font-weight: 500; }
  .line.mod { background: rgba(217, 155, 67, 0.22); }
  .console-bar {
    min-height: 82px; max-height: 118px; overflow-y: auto;
    border-top: 1px solid #E2D7C5; background: #EFE7D8;
    padding: 10px 18px; font-family: "SF Mono", Menlo, monospace; font-size: 12.5px; color: #544336;
  }
  .console-bar .title { font-weight: 700; color: #8A5130; margin-bottom: 4px; font-family: "Avenir Next", sans-serif; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }
  .pane-preview {
    width: 56%; height: 100%; position: relative; background: #FAF3E6;
  }
  iframe {
    width: 100%; height: 100%; border: 0; display: block; background: #FAF3E6;
  }
</style>
</head>
<body>
<div class="split">
  <div class="pane-code">
    <div class="code-bar">
      <span id="file-label">game.html — authoring live</span>
      <span id="phase-badge" class="badge">PHASE 1 · CODEGEN</span>
    </div>
    <div id="code-body" class="code-body"></div>
    <div class="console-bar">
      <div class="title">Live Model Log & Browser Console</div>
      <div id="console-log">Waiting for DeepSeek-V4.1...</div>
    </div>
  </div>
  <div class="pane-preview">
    <iframe id="game-frame" src="about:blank"></iframe>
  </div>
</div>
<script>
  window.__setCode = (text, addedLines = [], label = null, badge = null, isLive = false) => {
    if (label) document.getElementById('file-label').textContent = label;
    if (badge) {
      const b = document.getElementById('phase-badge');
      b.textContent = badge;
      b.className = isLive ? 'badge live' : 'badge';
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
      el.scrollTop = Math.max(0, (firstAdded - 6) * 20);
    } else {
      el.scrollTop = el.scrollHeight;
    }
  };
  window.__setLog = (msg) => {
    document.getElementById('console-log').textContent = msg;
  };
  window.__loadGame = (url) => {
    document.getElementById('game-frame').src = url;
  };
</script>
</body>
</html>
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


def extract_html(text: str) -> str:
    m = re.search(r"```(?:html)?\s*(<!doctype[\s\S]*?</html>|<html[\s\S]*?</html>)\s*```", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(<!doctype[\s\S]*?</html>|<html[\s\S]*?</html>)", text, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    raise ValueError("Model output did not contain a complete HTML document")


def extract_critique(text: str) -> str:
    parts = text.split("```", 1)
    critique = parts[0].strip()
    return re.sub(r"\s+", " ", critique)[:320]


def call_chat_completion(messages: list, max_tokens: int = 8192) -> tuple[str, float, dict]:
    t0 = time.monotonic()
    payload = {
        "model": "deepseek-v41-native",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{HTTP_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg_obj = data["choices"][0]["message"]
    msg = msg_obj.get("content") or ""
    usage = data.get("usage", {})
    return msg, dt, usage


def encode_jpeg_url(png_bytes: bytes, w: int = VLM_W, h: int = VLM_H, quality: int = 78, crop_box=None) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if crop_box is not None:
        im = im.crop(crop_box)
    im = im.resize((w, h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def open_realtime(ws_url: str, max_steps: int, async_tools: bool = True, action_preemption: bool = True):
    ws = await websockets.connect(ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None)
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": 48,
            "computer_use": {
                "enabled": True,
                "async_tools": async_tools,
                "fuse_frame_query": True,
                "compact_action_tags": True,
                "action_preemption": action_preemption,
                "action_ttl_ms": 4000,
                "skill_profile": "reflex",
                "screen_width": VLM_W,
                "screen_height": VLM_H,
                "visual_budget_tokens": 8192,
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


async def next_commands(ws, timeout: float = 30.0, on_cancel=None):
    t0 = time.monotonic()
    cmd, text = None, []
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
        elif et == "response.completed":
            break
        elif et == "error":
            raise RuntimeError(ev)
    return cmd, "".join(text).strip(), (time.monotonic() - t0) * 1000.0


def compute_added_line_numbers(old_text: str, new_text: str) -> tuple[list[int], str]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff_str = "".join(difflib.unified_diff(old_lines, new_lines, fromfile="game.v1.html", tofile="game.v2.html"))
    sm = difflib.SequenceMatcher(None, old_text.splitlines(), new_text.splitlines())
    added = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            added.extend(range(j1 + 1, j2 + 1))
    return added, diff_str


async def read_game_stats(page) -> dict:
    try:
        frame = page.frame_locator("#game-frame")
        for f in page.frames:
            if "game.html" in f.url:
                st = await f.evaluate("() => window.__gameStats || null")
                if isinstance(st, dict):
                    return st
    except Exception:
        pass
    return {}


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    site_dir = out_dir / "site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "workspace.html").write_text(WORKSPACE_HTML, encoding="utf-8")

    srv, port = start_static_server(site_dir)
    ws_page_url = f"http://127.0.0.1:{port}/workspace.html"

    dialogue = []
    play_turns = []
    console_errors = []
    cdp_meta_path = None

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=CHROME_PATH,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1", f"--window-size={VIEW_W},{VIEW_H + 140}"],
        )
        context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
        page = await context.new_page()
        page.on("pageerror", lambda err: console_errors.append(str(err)))
        await page.goto(ws_page_url, wait_until="domcontentloaded")
        await page.wait_for_timeout(300)

        rec_cdp = CdpRecorder(out_dir, quality=90)
        await rec_cdp.start(page)
        await rec_cdp.snapshot(page)
        t_start = time.monotonic()

        # ---------------- PHASE 1: Model authors V1 from scratch ----------------
        print("\n=== Phase 1: DeepSeek-V4.1 authoring game.html from scratch ===", flush=True)
        dialogue.append({
            "t": round(rec_cdp.now(), 3),
            "who": "you",
            "text": "Build a warm-palette HTML5 brick-breaker game from scratch, run it, visually inspect it, and play it live.",
        })
        await page.evaluate("() => window.__setLog('DeepSeek-V4.1 generating game.html from scratch...')")
        await rec_cdp.snapshot(page)

        v1_raw, v1_sec, v1_usage = await asyncio.to_thread(
            call_chat_completion,
            [{"role": "user", "content": BUILD_PROMPT}],
            8192,
        )
        (out_dir / "v1_raw.txt").write_text(v1_raw, encoding="utf-8")
        v1_html = extract_html(v1_raw)
        (out_dir / "v1_model_authored.html").write_text(v1_html, encoding="utf-8")
        (site_dir / "game.html").write_text(v1_html, encoding="utf-8")
        v1_lines = v1_html.splitlines()
        print(f"  [Phase 1] authored {len(v1_lines)} lines in {v1_sec:.2f}s usage={v1_usage}", flush=True)

        # Reveal model-authored code cleanly across ~2.5s so viewers see the real code land, then load live game!
        chunks = 8
        for ci in range(1, chunks + 1):
            upto = int(len(v1_lines) * ci / chunks)
            partial = "\n".join(v1_lines[:upto])
            await page.evaluate(
                "([code, lbl]) => window.__setCode(code, [], lbl, 'PHASE 1 · CODEGEN', false)",
                [partial, f"game.html — {upto}/{len(v1_lines)} lines (model-authored in {v1_sec:.1f}s)"],
            )
            await page.wait_for_timeout(240)

        await page.evaluate(
            "([url, msg]) => { window.__loadGame(url); window.__setLog(msg); }",
            [f"http://127.0.0.1:{port}/game.html?v=1", f"Loaded V1 ({len(v1_lines)} lines authored by DeepSeek-V4.1 in {v1_sec:.1f}s). Capturing live frame for visual inspection..."],
        )
        await page.wait_for_timeout(1600)
        await rec_cdp.snapshot(page)
        await page.screenshot(path=str(out_dir / "phase1_v1_running.png"), type="png")
        v1_png = await page.screenshot(type="png")
        v1_stats = await read_game_stats(page)
        print(f"  [Phase 1] live V1 stats={v1_stats} errors={len(console_errors)}", flush=True)

        # ---------------- PHASE 2: Visual Inspection & Live Upgrade ----------------
        print("\n=== Phase 2: DeepSeek-V4.1 visually inspects live V1 & upgrades to V2 ===", flush=True)
        dialogue.append({
            "t": round(rec_cdp.now(), 3),
            "who": "you",
            "text": "Inspect the live game visually — fix any rough edges, add gold bonus bricks, warm hit sparks, and a combo counter.",
        })
        await page.evaluate("() => window.__setLog('DeepSeek-V4.1 inspecting live V1 screenshot and authoring V2 upgrade...')")
        await rec_cdp.snapshot(page)

        err_note = f"\nBrowser console errors observed: {console_errors[:3]}" if console_errors else "\nBrowser console errors observed: none."
        v2_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": encode_jpeg_url(v1_png, 1260, 714, 82)}},
                    {"type": "text", "text": UPGRADE_PROMPT + err_note + "\n\nCurrent `game.html`:\n```html\n" + v1_html + "\n```"},
                ],
            }
        ]
        v2_raw, v2_sec, v2_usage = await asyncio.to_thread(call_chat_completion, v2_messages, 8192)
        (out_dir / "v2_raw.txt").write_text(v2_raw, encoding="utf-8")
        critique = extract_critique(v2_raw)
        v2_html = extract_html(v2_raw)
        (out_dir / "v2_model_upgraded.html").write_text(v2_html, encoding="utf-8")
        (site_dir / "game.html").write_text(v2_html, encoding="utf-8")
        added_lines, diff_str = compute_added_line_numbers(v1_html, v2_html)
        (out_dir / "v1_to_v2.diff").write_text(diff_str, encoding="utf-8")
        print(f"  [Phase 2] critique: {critique}", flush=True)
        print(f"  [Phase 2] upgraded to {len(v2_html.splitlines())} lines (+{len(added_lines)} changed/added lines) in {v2_sec:.2f}s", flush=True)

        dialogue.append({
            "t": round(rec_cdp.now(), 3),
            "who": "model",
            "text": critique[:180] if critique else f"Patched {len(added_lines)} lines with gold bonus bricks & sparks.",
        })
        await page.evaluate(
            "([code, added, lbl, log, url]) => { window.__setCode(code, added, lbl, 'PHASE 2 · VISUAL DIFF', false); window.__setLog(log); window.__loadGame(url); }",
            [
                v2_html,
                added_lines,
                f"game.html — V2 (+{len(added_lines)} lines patched from visual inspection)",
                f"Visual critique: {critique}",
                f"http://127.0.0.1:{port}/game.html?v=2",
            ],
        )
        await page.wait_for_timeout(1800)
        await rec_cdp.snapshot(page)
        await page.screenshot(path=str(out_dir / "phase2_v2_running.png"), type="png")

        # ---------------- PHASE 3: Model plays its OWN game live via /v1/realtime ----------------
        print("\n=== Phase 3: DeepSeek-V4.1 plays its own upgraded game live ===", flush=True)
        # Focus the right-hand iframe cleanly so ArrowLeft/ArrowRight land directly in the game
        await page.mouse.click(int(VIEW_W * 0.72), int(VIEW_H * 0.5))
        await page.wait_for_timeout(200)
        await page.evaluate(
            "([code, added, lbl, log]) => { window.__setCode(code, added, lbl, 'PHASE 3 · LIVE PLAY', true); window.__setLog(log); }",
            [v2_html, added_lines, "game.html — DeepSeek-V4.1 playing its own build live", "Connected to /v1/realtime — steering paddle purely from rendered pixels..."],
        )
        dialogue.append({
            "t": round(rec_cdp.now(), 3),
            "who": "you",
            "text": "Now play your own game live — keep the ball alive and clear those gold bricks!",
        })

        ws = await open_realtime(args.ws_url, args.play_turns + 20, async_tools=True, action_preemption=True)
        ws_send_lock = asyncio.Lock()
        async def ws_send(payload: dict):
            async with ws_send_lock:
                await ws.send(json.dumps(payload))

        # Full-duplex async key execution queue + 30 FPS continuous live video + preemption!
        action_queue: asyncio.Queue = asyncio.Queue()
        async_key_done = 0
        preempted_count = 0
        latest_epoch = 0
        canceled_batches: set[str] = set()
        live_video_frames_sent = 0
        video_stop = asyncio.Event()

        def handle_cancel(ev: dict):
            nonlocal preempted_count, latest_epoch
            preempted_count += 1
            for bid in ev.get("batch_ids") or []:
                canceled_batches.add(str(bid))
            ep = int(ev.get("action_epoch", 0) or 0)
            if ep > latest_epoch:
                latest_epoch = ep

        async def key_worker():
            nonlocal async_key_done
            while True:
                item = await action_queue.get()
                if item is None:
                    action_queue.task_done()
                    break
                batch_id, keys, epoch = item
                if batch_id in canceled_batches or (epoch and epoch < latest_epoch):
                    action_queue.task_done()
                    continue
                try:
                    for k in keys:
                        if batch_id in canceled_batches or (epoch and epoch < latest_epoch):
                            break
                        await page.keyboard.down(k)
                        await asyncio.sleep(0.085)
                        await page.keyboard.up(k)
                    if keys and batch_id not in canceled_batches and not (epoch and epoch < latest_epoch):
                        async_key_done += 1
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": batch_id,
                            "kind": "press",
                            "ok": True,
                            "status": "succeeded",
                            "summary": f"pressed {','.join(keys)}",
                        })
                except Exception:
                    pass
                finally:
                    action_queue.task_done()

        worker_task = asyncio.create_task(key_worker())

        # Fast canvas capture right from the game iframe (~3ms vs ~45ms full-page PNG screenshot!)
        async def grab_game_jpeg() -> str:
            for f in page.frames:
                if "game.html" in f.url:
                    try:
                        b64 = await f.evaluate("""([w, h]) => {
                            const c = document.querySelector('canvas');
                            if (!c) return '';
                            const off = document.createElement('canvas');
                            off.width = w; off.height = h;
                            const ctx = off.getContext('2d', { alpha: false });
                            ctx.drawImage(c, 0, 0, w, h);
                            return off.toDataURL('image/jpeg', 0.78);
                        }""", [VLM_W, VLM_H])
                        if b64:
                            return b64
                    except Exception:
                        pass
            png_fb = await page.screenshot(type="png")
            return encode_jpeg_url(png_fb, VLM_W, VLM_H, 80, crop_box=game_crop)

        game_crop = (int(VIEW_W * 0.44), 0, VIEW_W, VIEW_H)  # Crisp right-hand game canvas only
        img0 = await grab_game_jpeg()
        seq = 1
        await ws_send({
            "type": "input_screen_frame",
            "image": img0,
            "width": VLM_W,
            "height": VLM_H,
            "front_app": "Chrome",
            "window_title": "Terracotta Bounce (live)",
            "ax_elements": "",
            "frame_seq": seq,
            "passive": True,
        })
        await ws_send({"type": "input_text", "text": PLAY_PROMPT})

        async def video_stream_feeder():
            nonlocal seq, live_video_frames_sent
            fps = max(1.0, float(getattr(args, "video_fps", 30.0)))
            interval = 1.0 / fps
            while not video_stop.is_set():
                t0_f = time.monotonic()
                try:
                    img_live = await grab_game_jpeg()
                    if img_live:
                        seq += 1
                        live_video_frames_sent += 1
                        await ws_send({
                            "type": "input_screen_frame",
                            "image": img_live,
                            "width": VLM_W,
                            "height": VLM_H,
                            "front_app": "Chrome",
                            "window_title": "Terracotta Bastion (30 FPS live)",
                            "ax_elements": "",
                            "frame_seq": seq,
                            "passive": True,
                        })
                except Exception:
                    pass
                dt = time.monotonic() - t0_f
                await asyncio.sleep(max(0.002, interval - dt))

        video_task = asyncio.create_task(video_stream_feeder())

        key_map = {
            "left": "ArrowLeft", "arrowleft": "ArrowLeft", "a": "ArrowLeft",
            "right": "ArrowRight", "arrowright": "ArrowRight", "d": "ArrowRight",
            "space": "Space", " ": "Space",
        }
        try:
            for turn in range(1, args.play_turns + 1):
                cmd_ev, text, ms = await next_commands(ws, on_cancel=handle_cancel)
                t_act = rec_cdp.now()
                batch_id = (cmd_ev or {}).get("batch_id", f"tb-{turn}")
                epoch = int((cmd_ev or {}).get("action_epoch", 0) or 0)
                if epoch > latest_epoch:
                    latest_epoch = epoch
                keys_to_run = []
                acts = []
                for c in (cmd_ev or {}).get("commands", [])[:2]:
                    kind = str(c.get("kind", "")).lower()
                    if kind in ("press", "key"):
                        k = key_map.get(str(c.get("key", "")).lower().strip())
                        if k:
                            keys_to_run.append(k)
                            acts.append(k.replace("Arrow", "").lower())
                    elif kind == "wait":
                        acts.append("wait")

                # Enqueue key presses NON-BLOCKINGLY on background worker!
                if keys_to_run:
                    await action_queue.put((batch_id, keys_to_run, epoch))

                st = await read_game_stats(page)
                play_turns.append({
                    "turn": turn,
                    "t_video": round(t_act, 3),
                    "latency_ms": round(ms, 1),
                    "actions": acts or ["none"],
                    "async_tools": True,
                    "stats": st,
                })
                if turn <= 6 or turn % 10 == 0:
                    print(
                        f"  [Play {turn:3d}/{args.play_turns}] {ms:5.0f}ms {','.join(acts) or '-':12s} "
                        f"score={st.get('score','-')} wave={st.get('wave',1)} bricks={st.get('bricksCleared','-')}/{st.get('bricksTotal','-')} misses={st.get('misses','-')} "
                        f"preempt={preempted_count} 30fps={live_video_frames_sent}",
                        flush=True,
                    )

                # Stop once Wave 1 is genuinely 100% CLEARED (after at least 50 turns, or immediately if wave >= 2)!
                b_clr = int(st.get("bricksCleared", 0) or 0)
                b_tot = int(st.get("bricksTotal", 0) or 0)
                w_num = int(st.get("wave", 1) or 1)
                stage_cleared = (w_num >= 2) or (b_tot > 0 and b_clr >= b_tot)
                if stage_cleared and turn >= 50:
                    print(
                        f"  >>> [STAGE CLEARED at turn {turn}!] wave={w_num} bricks={b_clr}/{b_tot} score={st.get('score',0)} misses={st.get('misses',0)}",
                        flush=True,
                    )
                    dialogue.append({
                        "t": round(rec_cdp.now(), 3),
                        "who": "model",
                        "text": f"Wave 1 cleared! ({b_clr}/{b_tot} bricks, score {st.get('score',0)})",
                    })
                    await ws_send({
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": True,
                        "results": [{"index": 0, "kind": "done", "ok": True}],
                    })
                    await asyncio.sleep(1.5)
                    break

                # True Single-Pass Fused Frame+Query: wait briefly for key actuation,
                # grab fresh canvas frame, and fuse inline into computer.command.results!
                await asyncio.sleep(0.095)
                img_now = await grab_game_jpeg()
                seq += 1
                hud = f"Terracotta Bastion | score {st.get('score', 0)} | bricks {st.get('bricksCleared', 0)}"
                res_msg = {
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": True,
                    "image": img_now,
                    "width": VLM_W,
                    "height": VLM_H,
                    "front_app": "Chrome",
                    "window_title": hud,
                    "frame_seq": seq,
                    "results": [{"index": i, "kind": "press" if keys_to_run else "wait", "ok": True} for i in range(max(1, len(acts)))],
                }
                if keys_to_run:
                    res_msg["status"] = "running"
                    res_msg["channel"] = "motor"
                    res_msg["summary"] = f"moving {','.join(acts)}"
                    for r in res_msg["results"]:
                        r["status"] = "running"
                await ws_send(res_msg)

                if turn == 35:
                    dialogue.append({
                        "t": round(rec_cdp.now(), 3),
                        "who": "you",
                        "text": "Keep chasing the ball — push that score higher!",
                    })
                    await ws_send({"type": "input_text", "text": "Keep chasing the ball — push that score higher!"})
        finally:
            video_stop.set()
            try:
                await asyncio.wait_for(video_task, timeout=2.0)
            except Exception:
                video_task.cancel()
            await action_queue.put(None)
            await worker_task
            await ws.close()
            total_wall_s = time.monotonic() - t_start
            await rec_cdp.snapshot(page)
            await page.screenshot(path=str(out_dir / "final_frame.png"), type="png")
            cdp_meta_path = await rec_cdp.stop()
            await context.close()
            await browser.close()
            srv.shutdown()

    lats = [t["latency_ms"] for t in play_turns]
    final_stats = play_turns[-1]["stats"] if play_turns else {}
    b_clr_f = int(final_stats.get("bricksCleared", 0) or 0)
    b_tot_f = int(final_stats.get("bricksTotal", 0) or 0)
    w_num_f = int(final_stats.get("wave", 1) or 1)
    stage_cleared_f = (w_num_f >= 2) or (b_tot_f > 0 and b_clr_f >= b_tot_f)
    report = {
        "showcase": "Code_Debug_Play",
        "model": "deepseek-v41-native",
        "stage_cleared": stage_cleared_f,
        "async_tools": True,
        "action_preemption": True,
        "video_fps": getattr(args, "video_fps", 30.0),
        "live_video_frames_sent": live_video_frames_sent,
        "natural_preemptions": preempted_count,
        "async_results_completed": async_key_done,
        "v1_lines": len(v1_html.splitlines()),
        "v1_codegen_seconds": round(v1_sec, 2),
        "v1_usage": v1_usage,
        "v2_lines": len(v2_html.splitlines()),
        "v2_changed_lines": len(added_lines),
        "v2_upgrade_seconds": round(v2_sec, 2),
        "v2_usage": v2_usage,
        "visual_critique": critique,
        "console_errors": console_errors,
        "play_turns": len(play_turns),
        "play_latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "play_latency_ms_p90": round(sorted(lats)[int(0.9 * len(lats))], 1) if lats else 0.0,
        "final_game_stats": final_stats,
        "wall_seconds": round(total_wall_s, 2),
        "cdp_frames_meta": str(cdp_meta_path) if cdp_meta_path else "",
        "dialogue": dialogue,
        "play_log": play_turns,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"\n[DONE Code-Debug-Play] V1={report['v1_lines']}L ({v1_sec:.1f}s) -> V2={report['v2_lines']}L (+{len(added_lines)}L, {v2_sec:.1f}s) | "
        f"live play={len(play_turns)} turns p50={report['play_latency_ms_p50']}ms 30fps={live_video_frames_sent} preempt={preempted_count} final_stats={final_stats}\n"
        f"report -> {rep_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws-url", default=WS_URL)
    ap.add_argument("--play-turns", type=int, default=450)
    ap.add_argument("--video-fps", type=float, default=30.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
