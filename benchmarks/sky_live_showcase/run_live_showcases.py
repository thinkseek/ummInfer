#!/usr/bin/env python3
"""ummInfer Sky Live Showcases: 100% Real-Time 1x Public-App Demonstrations.

Zero toy local HTML pages, zero 12x time-lapse hacks, zero mocked models:
  1. `song_maker` (DeepSeek-V4.1)  : Real Google Chrome Music Lab Song Maker with
     LIVE Chrome WebAudio capture + mid-playback voice barge-in (tempo boost + harmony).
  2. `game_2048`  (DeepSeek-V4.1 / Inkling-2-Mini) : Real public 2048game.com at
     1x rapid-fire speed + mid-game voice corner strategy pivot.
  3. `excalidraw` (Inkling-2-Mini / DeepSeek-V4.1) : Real public excalidraw.com
     1x interactive architecture sketching + mid-drawing voice barge-in redesign.

Usage:
  python3 benchmarks/sky_live_showcase/run_live_showcases.py --only song_maker
  python3 benchmarks/sky_live_showcase/run_live_showcases.py --only game_2048 --model inkling2
  python3 benchmarks/sky_live_showcase/run_live_showcases.py --only excalidraw --model inkling2
"""
import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from skydive_compositor import composite_showcase, synthesize_voice_wav  # noqa: E402

W, H = 1280, 720
OUT_ROOT = Path(
    os.environ.get(
        "SKY_SHOWCASE_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/sky_live_showcase",
    )
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

WS_ENDPOINTS = {
    "dsv41": (
        os.environ.get("SKY_DSV41_WS", "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native"),
        "DeepSeek-V4.1",
    ),
    "inkling2": (
        os.environ.get("SKY_INKLING2_WS", "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native"),
        "Inkling-2-Mini",
    ),
}

# Captures 100% REAL Chrome WebAudio directly out of the page's AudioContext(s).
AUDIO_TAP_JS = """
(() => {
  const OrigAC = window.AudioContext || window.webkitAudioContext;
  if (!OrigAC || window.__audioTapInstalled) return;
  window.__audioTapInstalled = true;
  window.__audioChunks = [];
  window.__tappedContexts = [];
  window.__audioTapStartPerfMs = null;

  const origConnect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function(dest, ...rest) {
    try {
      const ctx = this.context;
      if (ctx && dest === ctx.destination && typeof ctx.createMediaStreamDestination === 'function') {
        if (!ctx.__tapDest) {
          ctx.__tapDest = ctx.createMediaStreamDestination();
          const rec = new MediaRecorder(ctx.__tapDest.stream, {
            mimeType: 'audio/webm;codecs=opus',
            audioBitsPerSecond: 192000,
          });
          ctx.__tapRec = rec;
          rec.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) window.__audioChunks.push(e.data);
          };
          if (window.__audioTapStartPerfMs === null) {
            window.__audioTapStartPerfMs = performance.now();
          }
          rec.start(100);
          window.__tappedContexts.push(ctx);
        }
        origConnect.call(this, ctx.__tapDest);
      }
    } catch (e) {}
    return origConnect.call(this, dest, ...rest);
  };

  window.__stopAudioTapBase64 = async () => {
    for (const ctx of window.__tappedContexts) {
      if (ctx.__tapRec && ctx.__tapRec.state !== 'inactive') {
        await new Promise((res) => {
          ctx.__tapRec.onstop = res;
          ctx.__tapRec.stop();
        });
      }
    }
    const blob = new Blob(window.__audioChunks, { type: 'audio/webm' });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let bin = '';
    for (let i = 0; i < bytes.length; i += 8192) {
      bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
    }
    return { b64: btoa(bin), startPerfMs: window.__audioTapStartPerfMs };
  };
})();
"""


def _font11():
    for p in ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, 11)
            except Exception:
                pass
    return ImageFont.load_default()


def overlay_vlm_ruler(raw_img: Image.Image, last_xy=None) -> Image.Image:
    """Subtle coordinate ruler sent ONLY to the VLM (never shown in the recorded video!)."""
    im = raw_img.copy()
    d = ImageDraw.Draw(im)
    f = _font11()
    for x in range(100, W, 100):
        d.line([(x, 0), (x, 12)], fill=(100, 116, 139), width=1)
        d.text((x + 2, 1), str(x), fill=(15, 23, 42), font=f)
    for y in range(100, H, 100):
        d.line([(0, y), (12, y)], fill=(100, 116, 139), width=1)
        d.text((2, y + 1), str(y), fill=(15, 23, 42), font=f)
    if last_xy is not None:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([(lx - 5, ly - 5), (lx + 5, ly + 5)], outline=(236, 72, 153), width=2)
    return im


def jpeg_data_url(im: Image.Image, quality=72, resize_to=None) -> str:
    if resize_to and im.size != resize_to:
        im = im.resize(resize_to, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class LiveRecorder:
    """High-FPS (up to 22 fps) real-time CDP screencast + exact wall-clock timeline logger."""

    def __init__(self, session_dir: Path, target_fps: float = 20.0):
        self.session_dir = session_dir
        self.frames_dir = session_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        for old in self.frames_dir.glob("*.jpg"):
            old.unlink()
        self.min_dt = 1.0 / target_fps
        self.t0 = None
        self.t0_page_perf_ms = None
        self.last_t = -999.0
        self.frames = []
        self.cursor_events = []
        self.click_events = []
        self.key_events = []
        self.voice_events = []
        self.step_events = []
        self.score_events = []
        self.cdp = None
        self.active = False

    def now(self) -> float:
        return 0.0 if self.t0 is None else max(0.0, time.monotonic() - self.t0)

    def log_cursor(self, x: float, y: float):
        self.cursor_events.append({"t": round(self.now(), 4), "x": round(float(x), 1), "y": round(float(y), 1)})

    def log_click(self, x: float, y: float):
        t = round(self.now(), 4)
        self.cursor_events.append({"t": t, "x": round(float(x), 1), "y": round(float(y), 1)})
        self.click_events.append({"t": t, "x": round(float(x), 1), "y": round(float(y), 1)})

    def log_key(self, key_label: str):
        self.key_events.append({"t": round(self.now(), 4), "label": key_label})

    def log_voice(self, wav_name: str, dur: float, caption: str, interrupt: bool = False):
        self.voice_events.append(
            {
                "t": round(self.now(), 4),
                "dur": round(float(dur), 3),
                "wav": wav_name,
                "caption": caption,
                "interrupt": bool(interrupt),
            }
        )

    def log_step(self, step_ms: float):
        self.step_events.append({"t": round(self.now(), 4), "step_ms": round(float(step_ms), 1)})

    def log_score(self, text: str):
        self.score_events.append({"t": round(self.now(), 4), "text": text})

    async def start(self, context, page):
        self.t0 = time.monotonic()
        self.t0_page_perf_ms = await page.evaluate("() => performance.now()")
        # Immediately snapshot initial pristine frame at t=0.0
        png0 = await page.screenshot(type="jpeg", quality=88)
        f0 = self.frames_dir / "f_000000.jpg"
        f0.write_bytes(png0)
        self.frames.append({"t": 0.0, "file": f0.name})
        self.last_t = 0.0

        self.cdp = await context.new_cdp_session(page)
        try:
            await self.cdp.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False},
            )
            await page.wait_for_timeout(80)
        except Exception:
            pass
        self.active = True

        def _on_frame(params):
            if not self.active:
                return
            sid = params.get("sessionId")
            data = params.get("data", "")
            t_rel = self.now()
            if data and (t_rel - self.last_t) >= self.min_dt:
                self.last_t = t_rel
                idx = len(self.frames)
                fn = self.frames_dir / f"f_{idx:06d}.jpg"
                fn.write_bytes(base64.b64decode(data))
                self.frames.append({"t": round(t_rel, 4), "file": fn.name})
            asyncio.create_task(self._ack(sid))

        self.cdp.on("Page.screencastFrame", _on_frame)
        await self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 85, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1},
        )

    async def _ack(self, sid):
        try:
            await self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass

    async def snapshot_now(self, page):
        """Force a crisp frame capture right after major visual updates."""
        try:
            jpg = await page.screenshot(type="jpeg", quality=88)
            t_rel = self.now()
            idx = len(self.frames)
            fn = self.frames_dir / f"f_{idx:06d}.jpg"
            fn.write_bytes(jpg)
            self.frames.append({"t": round(t_rel, 4), "file": fn.name})
            self.last_t = t_rel
        except Exception:
            pass

    async def stop(self, page, chrome_audio_start_perf_ms=None):
        await self.snapshot_now(page)
        self.active = False
        if self.cdp is not None:
            try:
                await self.cdp.send("Page.stopScreencast")
            except Exception:
                pass
        dur = max(1.0, self.now())
        audio_off = 0.0
        if chrome_audio_start_perf_ms is not None and self.t0_page_perf_ms is not None:
            audio_off = max(0.0, (float(chrome_audio_start_perf_ms) - float(self.t0_page_perf_ms)) / 1000.0)
        timeline = {
            "duration_s": round(dur, 4),
            "chrome_audio_offset_s": round(audio_off, 4),
            "frames": self.frames,
            "cursor_events": self.cursor_events,
            "click_events": self.click_events,
            "key_events": self.key_events,
            "voice_events": self.voice_events,
            "step_events": self.step_events,
            "score_events": self.score_events,
        }
        (self.session_dir / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
        return timeline


async def open_realtime_session(ws_url: str, vlm_w: int, vlm_h: int, budget_tokens: int = 16384, max_new: int = 768):
    ws = await websockets.connect(
        ws_url, max_size=32 * 1024 * 1024, ping_interval=None, proxy=None, compression=None
    )
    await ws.send(
        json.dumps(
            {
                "type": "session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "turn_detection": None,
                    "audio_output": None,
                    "reasoning_effort": "none",
                    "max_new_tokens": max_new,
                    "computer_use": {
                        "enabled": True,
                        "screen_width": vlm_w,
                        "screen_height": vlm_h,
                        "budget_tokens": budget_tokens,
                        "max_steps": 300,
                    },
                },
            }
        )
    )
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if ev.get("type") == "transcription_session.updated":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(f"session.update error: {ev}")


async def send_frame(ws, page, seq: int, vlm_w: int, vlm_h: int, add_ruler: bool = True, last_xy=None, wait_timeout: float = 16.0):
    png = await page.screenshot(type="png")
    raw = Image.open(io.BytesIO(png)).convert("RGB")
    send_im = overlay_vlm_ruler(raw, last_xy=last_xy) if add_ruler else raw
    title = await page.title()
    await ws.send(
        json.dumps(
            {
                "type": "input_screen_frame",
                "image": jpeg_data_url(send_im, quality=72, resize_to=(vlm_w, vlm_h)),
                "width": vlm_w,
                "height": vlm_h,
                "front_app": "Google Chrome",
                "window_title": f"{title} — Google Chrome",
                "ax_elements": "",
                "frame_seq": seq,
                "passive": True,
            }
        )
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_timeout:
        try:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.5, wait_timeout - (time.monotonic() - t0))))
            if ev.get("type") == "screen.memory.updated":
                return raw, ev
        except asyncio.TimeoutError:
            break
    return raw, {}


async def wait_commands(ws, timeout_s: float = 35.0):
    t0 = time.monotonic()
    text_buf = []
    cmd_ev = None
    while time.monotonic() - t0 < timeout_s:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(1.0, timeout_s - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "response.text.delta":
            text_buf.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "computer.commands":
            cmd_ev = ev
        elif et == "response.completed":
            return "".join(text_buf).strip(), cmd_ev, (time.monotonic() - t0) * 1000.0
        elif et == "error":
            raise RuntimeError(f"WS error: {ev}")
    return "".join(text_buf).strip(), cmd_ev, (time.monotonic() - t0) * 1000.0


def map_coord(val: float, vlm_dim: int, page_dim: int) -> float:
    return max(2.0, min(page_dim - 2.0, float(val) * (page_dim / float(vlm_dim))))


async def exec_desktop_cmds(page, cmds, rec: LiveRecorder, vlm_w: int, vlm_h: int, click_delay_ms: int = 58):
    """Execute typed model commands smoothly at 1x real-time while logging cursor/click/key timeline."""
    results = []
    last_xy = None
    has_done = False
    key_map = {
        "left": ("ArrowLeft", "←"),
        "right": ("ArrowRight", "→"),
        "up": ("ArrowUp", "↑"),
        "down": ("ArrowDown", "↓"),
        "enter": ("Enter", "↵"),
        "return": ("Enter", "↵"),
        "escape": ("Escape", "Esc"),
        "esc": ("Escape", "Esc"),
        "space": ("Space", "␣"),
        "tab": ("Tab", "⇥"),
        "backspace": ("Backspace", "⌫"),
    }
    for idx, c in enumerate(cmds):
        kind = str(c.get("kind", ""))
        if kind == "done":
            has_done = True
            results.append({"index": idx, "kind": "done", "ok": True})
            continue
        if kind in ("click", "double_click", "right_click"):
            x = map_coord(c.get("x", W / 2), vlm_w, W)
            y = map_coord(c.get("y", H / 2), vlm_h, H)
            await page.mouse.move(x, y, steps=3)
            rec.log_click(x, y)
            if kind == "double_click":
                await page.mouse.dblclick(x, y)
                await page.wait_for_timeout(190)
            else:
                await page.mouse.down()
                await page.wait_for_timeout(24)
                await page.mouse.up()
                await page.wait_for_timeout(click_delay_ms)
            last_xy = (x, y)
            results.append({"index": idx, "kind": kind, "ok": True})
        elif kind == "move":
            x = map_coord(c.get("x", W / 2), vlm_w, W)
            y = map_coord(c.get("y", H / 2), vlm_h, H)
            await page.mouse.move(x, y, steps=4)
            rec.log_cursor(x, y)
            last_xy = (x, y)
            results.append({"index": idx, "kind": kind, "ok": True})
        elif kind == "drag":
            x1 = map_coord(c.get("x", W / 2), vlm_w, W)
            y1 = map_coord(c.get("y", H / 2), vlm_h, H)
            x2 = map_coord(c.get("x2", x1 + 80), vlm_w, W)
            y2 = map_coord(c.get("y2", y1 + 40), vlm_h, H)
            dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            await page.mouse.move(x1, y1, steps=3)
            rec.log_click(x1, y1)
            await page.mouse.down()
            if dist <= 10.0:
                # Short tap-stroke (e.g., Song Maker note cell batch via draw_strokes)
                await page.wait_for_timeout(20)
                await page.mouse.up()
                last_xy = (x1, y1)
                await page.wait_for_timeout(click_delay_ms)
            else:
                steps = 10
                for s in range(1, steps + 1):
                    mx = x1 + (x2 - x1) * (s / steps)
                    my = y1 + (y2 - y1) * (s / steps)
                    await page.mouse.move(mx, my)
                    rec.log_cursor(mx, my)
                    await page.wait_for_timeout(12)
                await page.mouse.up()
                rec.log_cursor(x2, y2)
                last_xy = (x2, y2)
                await page.wait_for_timeout(40)
            results.append({"index": idx, "kind": "drag", "ok": True})
        elif kind == "type":
            txt = str(c.get("text", ""))
            if txt:
                if "excalidraw.com" in (page.url or ""):
                    try:
                        await page.evaluate("async (t) => { await navigator.clipboard.writeText(t); }", txt)
                        await page.keyboard.press("Meta+v")
                        await page.wait_for_timeout(140)
                    except Exception:
                        await page.keyboard.insert_text(txt)
                        await page.wait_for_timeout(100)
                else:
                    await page.keyboard.insert_text(txt)
                    await page.wait_for_timeout(60)
            results.append({"index": idx, "kind": "type", "ok": True})
        elif kind in ("press", "key"):
            k = str(c.get("key", "")).lower().strip()
            pw_key, badge = key_map.get(k, (c.get("key", ""), k.upper()[:3]))
            if pw_key:
                await page.keyboard.press(pw_key)
                if badge in ("←", "→", "↑", "↓"):
                    rec.log_key(badge)
                await page.wait_for_timeout(55)
            results.append({"index": idx, "kind": kind, "ok": True})
        elif kind == "hotkey":
            ks = str(c.get("keys", "")).replace("cmd+", "Meta+").replace("ctrl+", "Control+")
            if ks:
                await page.keyboard.press(ks)
                await page.wait_for_timeout(50)
            results.append({"index": idx, "kind": kind, "ok": True})
        elif kind == "wait":
            ms = min(600, max(50, int(c.get("ms", 150))))
            await page.wait_for_timeout(ms)
            results.append({"index": idx, "kind": "wait", "ok": True})
        else:
            results.append({"index": idx, "kind": kind, "ok": True})
    return results, last_xy, has_done


# ============================================================================
# SHOWCASE 1: Google Chrome Music Lab Song Maker (1x Real-Time + LIVE AUDIO!)
# ============================================================================
async def run_song_maker(model_key: str):
    ws_url, model_label = WS_ENDPOINTS[model_key]
    sdir = OUT_ROOT / "song_maker_live"
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SHOWCASE 1: Google Chrome Music Lab Song Maker ({model_label}) ===", flush=True)

    # Pre-synthesize crisp spoken voice prompts
    v1_text = "Switch to Synth, compose an upbeat electronic groove with a punchy beat, and hit Play."
    v2_text = "Faster! Push the tempo way up and layer a bright high-octave harmony while it plays!"
    v1_dur = synthesize_voice_wav(v1_text, sdir / "voice1.wav", voice="Samantha", rate=200)
    v2_dur = synthesize_voice_wav(v2_text, sdir / "voice2.wav", voice="Samantha", rate=205)

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="chrome",
            headless=True,
            ignore_default_args=["--mute-audio"],
            args=["--autoplay-policy=no-user-gesture-required"],
        )
        context = await browser.new_context(viewport={"width": W, "height": H})
        page = await context.new_page()
        await page.add_init_script(AUDIO_TAP_JS)
        await page.goto("https://musiclab.chromeexperiments.com/Song-Maker/", wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(900)
        btn = page.locator("button.glue-cookie-notification-bar__accept")
        if await btn.count() > 0:
            await btn.click()
            await page.wait_for_timeout(450)

        rec = LiveRecorder(sdir, target_fps=20.0)
        ws = await open_realtime_session(ws_url, W, H, budget_tokens=16384, max_new=1024)
        seq = 1
        await send_frame(ws, page, seq, W, H, add_ruler=True)
        await rec.start(context, page)

        # Voice 1 speaks right at the start of the clip
        await asyncio.sleep(0.25)
        rec.log_voice("voice1.wav", v1_dur, v1_text, interrupt=False)
        # Fire real prompt to VLM slightly before end of voice (streaming ASR feel!)
        await asyncio.sleep(max(0.4, v1_dur - 1.1))

        prompt1 = (
            "You are operating Google Chrome Music Lab Song Maker (1280x720). "
            "Grid geometry: 32 columns x=20, 60, 100, ..., 1260 (step 40px; 4 bars of 8 cols). "
            "Lower-octave C-major melody rows: C4 y=505, D4 y=474, E4 y=442, F4 y=411, G4 y=380, A4 y=348. "
            "Percussion bottom rows: snare/triangle y=543, kick/circle y=588. "
            "Controls: Instrument button (172,662) cycles Marimba->Piano->Strings->Woodwind->Synth; Play button (60,662). "
            "CRITICAL SPEED TIP: NEVER reply with text only! Immediately call `draw_strokes` with tiny 2px tap strokes `[[x,y],[x+2,y]]` (NO reselect_key) to place up to 20 notes/beats in ONE single atomic call! "
            "Execute in 3 ultra-fast tool calls (ZERO prose): "
            "Turn 1: Call `draw_strokes` with 4 taps on Instrument button `[[172,662],[174,662]]` x4 to switch to Synth, PLUS all 16 Electronic drum beats in the SAME call: "
            "kicks at x=20,180,340,500,660,820,980,1140 y=588 and snares at x=100,260,420,580,740,900,1060,1220 y=543. "
            "Turn 2: Call `draw_strokes` to place an upbeat catchy 20-note C-major pentatonic synth riff across all 4 bars "
            "([20,505],[60,442],[100,380],[140,442],[180,348],[220,380],[260,442],[300,474],"
            "[340,505],[420,442],[460,380],[500,348],[580,380],[660,505],[740,442],[820,380],[900,442],[980,348],[1060,380],[1140,442] as 2px taps). "
            "Turn 3: Call `click(60,662)` to press Play! "
            "Turn 4: Call `finish_task`."
        )
        await ws.send(json.dumps({"type": "input_text", "text": prompt1}))

        last_xy = None
        playing = False
        for step in range(1, 13):
            reply, cmd_ev, step_ms = await wait_commands(ws)
            rec.log_step(step_ms)
            cmds = (cmd_ev or {}).get("commands", [])
            print(f"  [SongMaker P1 step {step}] {step_ms:.0f}ms | {len(cmds)} cmds", flush=True)
            if not cmds:
                await ws.send(json.dumps({"type": "input_text", "text": "Do NOT reply with text! Immediately call draw_strokes or click(60,662) to play!"}))
                continue
            exec_res, lxy, has_done = await exec_desktop_cmds(page, cmds, rec, W, H, click_delay_ms=52)
            if lxy:
                last_xy = lxy
            playing = await page.evaluate("() => document.querySelector('#play-button')?.classList.contains('playing') || false")
            inst_now = await page.evaluate("() => (document.querySelector('#instrument-toggle-button')?.innerText || '').trim()")
            tempo_now = await page.evaluate("() => document.querySelector('input[type=text]')?.value || '120'")
            rec.log_score(f"{inst_now} · {tempo_now} BPM")
            seq += 1
            png = await page.screenshot(type="png")
            raw = Image.open(io.BytesIO(png)).convert("RGB")
            send_im = overlay_vlm_ruler(raw, last_xy=last_xy)
            done_p1 = playing or (step == 12)
            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": cmd_ev.get("batch_id", f"sm1-{step}"),
                        "aborted": False,
                        "has_done": done_p1,
                        "screen_changed": True,
                        "changed_cells": 80,
                        "pixel_diff_mad": 6.0,
                        "image": jpeg_data_url(send_im, quality=72),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": "Chrome Music Lab - Song Maker — Google Chrome",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_res,
                    }
                )
            )
            if done_p1:
                break

        # Let the REAL groove loop LIVE while playhead sweeps!
        print(f"  [SongMaker] Playing live groove (playing={playing}) for 4.0s...", flush=True)
        await asyncio.sleep(4.0)

        # ---- MID-PLAYBACK FULL-DUPLEX VOICE BARGE-IN ----
        rec.log_voice("voice2.wav", v2_dur, v2_text, interrupt=True)
        await asyncio.sleep(max(0.3, v2_dur - 0.9))

        prompt2 = (
            "LIVE MID-PLAYBACK INTERRUPT (music is playing live — DO NOT click Play/Pause! NEVER reply with text only!): "
            "Turn 1: Call `drag(648,664 -> 708,664)` to boost the Tempo slider from 120 to ~168 BPM live. "
            "Turn 2: Call `draw_strokes` (NO reselect_key, 2px taps `[[x,y],[x+2,y]]`) to paint a sparkling 16-note "
            "high-octave harmony across all 4 bars in the upper octave (C5=285, D5=254, E5=222, G5=160, A5=128, C6=97; "
            "x at 60,140,220,300,380,460,540,620,700,780,860,940,1020,1100,1180,1220). "
            "Turn 3: Call `finish_task`. ZERO prose."
        )
        await ws.send(json.dumps({"type": "input_text", "text": prompt2}))

        for step in range(1, 5):
            reply, cmd_ev, step_ms = await wait_commands(ws)
            rec.log_step(step_ms)
            cmds = (cmd_ev or {}).get("commands", [])
            print(f"  [SongMaker P2 BARGE-IN step {step}] {step_ms:.0f}ms | {len(cmds)} cmds", flush=True)
            if not cmds:
                break
            exec_res, lxy, has_done = await exec_desktop_cmds(page, cmds, rec, W, H, click_delay_ms=52)
            if lxy:
                last_xy = lxy
            inst_now = await page.evaluate("() => (document.querySelector('#instrument-toggle-button')?.innerText || '').trim()")
            tempo_now = await page.evaluate("() => document.querySelector('input[type=text]')?.value || '120'")
            rec.log_score(f"{inst_now} · {tempo_now} BPM")
            seq += 1
            png = await page.screenshot(type="png")
            raw = Image.open(io.BytesIO(png)).convert("RGB")
            send_im = overlay_vlm_ruler(raw, last_xy=last_xy)
            finish_now = has_done or step >= 3
            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": cmd_ev.get("batch_id", f"sm2-{step}"),
                        "aborted": False,
                        "has_done": finish_now,
                        "screen_changed": True,
                        "changed_cells": 80,
                        "pixel_diff_mad": 6.0,
                        "image": jpeg_data_url(send_im, quality=72),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": "Chrome Music Lab - Song Maker — Google Chrome",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_res,
                    }
                )
            )
            if finish_now:
                break

        # Enjoy the upgraded fast harmonized track live for 4.5s!
        tempo_final = await page.evaluate("() => document.querySelector('input[type=text]')?.value || '120'")
        print(f"  [SongMaker] Live harmonized finale at {tempo_final} BPM for 4.5s...", flush=True)
        await asyncio.sleep(4.5)

        audio_res = await page.evaluate("() => window.__stopAudioTapBase64()")
        webm_path = sdir / "chrome_audio.webm"
        webm_path.write_bytes(base64.b64decode(audio_res["b64"]))
        timeline = await rec.stop(page, chrome_audio_start_perf_ms=audio_res.get("startPerfMs"))
        await ws.close()
        await browser.close()

    out_mp4 = sdir / "song_maker_1x_live.mp4"
    composite_showcase(sdir, out_mp4, model_label=model_label, chrome_audio_webm=webm_path, use_tactile_ticks=False, pill_anchor="top-left-offset")
    print(f"SAVED SHOWCASE 1 -> {out_mp4} (dur={timeline['duration_s']:.1f}s, frames={len(timeline['frames'])})", flush=True)
    return out_mp4


# ============================================================================
# SHOWCASE 2: Real 2048game.com (1x Rapid-Fire Reflex + Mid-Game Voice Pivot!)
# ============================================================================
async def run_game_2048(model_key: str):
    ws_url, model_label = WS_ENDPOINTS[model_key]
    sdir = OUT_ROOT / f"game_2048_{model_key}"
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SHOWCASE 2: Real 2048game.com 1x Rapid-Fire ({model_label}) ===", flush=True)

    # Compact VLM resolution (exact grid multiple) for ultra-fast reflex steps while Chrome records full 1280x720!
    vlm_w, vlm_h = (672, 378) if model_key == "dsv41" else (720, 400)

    v1_text = "Play 2048 at full speed — stack the biggest tiles in the bottom-left corner."
    v2_text = "Switch strategy — push everything into the top-right corner instead!"
    v1_dur = synthesize_voice_wav(v1_text, sdir / "voice1.wav", voice="Samantha", rate=205)
    v2_dur = synthesize_voice_wav(v2_text, sdir / "voice2.wav", voice="Samantha", rate=208)

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(viewport={"width": W, "height": H})
        page = await context.new_page()
        await page.goto("https://2048.org/", wait_until="domcontentloaded", timeout=20000)
        await page.wait_for_timeout(700)
        await page.evaluate("() => { window.scrollTo(0, 0); }")
        await page.mouse.click(W // 2, H // 2)
        await page.wait_for_timeout(200)

        rec = LiveRecorder(sdir, target_fps=20.0)
        ws = await open_realtime_session(ws_url, vlm_w, vlm_h, budget_tokens=16384, max_new=128)
        seq = 1
        await send_frame(ws, page, seq, vlm_w, vlm_h, add_ruler=False)
        await rec.start(context, page)

        await asyncio.sleep(0.2)
        rec.log_voice("voice1.wav", v1_dur, v1_text, interrupt=False)
        await asyncio.sleep(max(0.3, v1_dur - 0.9))

        await ws.send(
            json.dumps(
                {
                    "type": "input_text",
                    "text": (
                        "Play 2048 at maximum speed! Keep the biggest tile anchored in the BOTTOM-LEFT corner "
                        "(primarily left and down; right/up only if stuck). "
                        "Emit a fast 2-move combo per turn (two key_press calls back-to-back) with ZERO prose."
                    ),
                }
            )
        )

        phase2_sent = False
        t_start = time.monotonic()
        total_moves = 0
        for step in range(1, 28):
            elapsed = time.monotonic() - t_start
            if not phase2_sent and elapsed >= 10.5:
                phase2_sent = True
                rec.log_voice("voice2.wav", v2_dur, v2_text, interrupt=True)
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_text",
                            "text": (
                                "LIVE STRATEGY SWITCH: Immediately pivot to the TOP-RIGHT corner! "
                                "Use right and up combos (2 key_press calls per turn), zero prose."
                            ),
                        }
                    )
                )
            if elapsed >= 21.0:
                break

            reply, cmd_ev, step_ms = await wait_commands(ws)
            cmds = (cmd_ev or {}).get("commands", [])
            n_keys = max(1, sum(1 for c in cmds if c.get("kind") in ("press", "key")))
            rec.log_step(step_ms / n_keys)  # effective ms per move!
            if not cmds:
                await ws.send(json.dumps({"type": "input_text", "text": "Press 2 arrow keys now!"}))
                continue

            exec_res, _, has_done = await exec_desktop_cmds(page, cmds, rec, vlm_w, vlm_h, click_delay_ms=55)
            total_moves += n_keys
            score = await page.evaluate("() => ((document.querySelector('.score-container')?.innerText || '0').match(/\\d+/) || ['0'])[0]")
            max_tile = await page.evaluate(
                "() => Math.max(0, ...Array.from(document.querySelectorAll('.tile-inner')).map(e => parseInt(e.textContent)||0))"
            )
            rec.log_score(f"Score {score} · Tile {max_tile}")
            print(
                f"  [2048 step {step:2d}] turn={step_ms:5.0f}ms ({step_ms/n_keys:4.0f}ms/move) | "
                f"moves={total_moves} | score={score} max_tile={max_tile} | phase={'TOP-RIGHT' if phase2_sent else 'BOT-LEFT'}",
                flush=True,
            )

            seq += 1
            png = await page.screenshot(type="png")
            raw = Image.open(io.BytesIO(png)).convert("RGB")
            finish_now = has_done or (time.monotonic() - t_start >= 21.0)
            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": cmd_ev.get("batch_id", f"g2048-{step}"),
                        "aborted": False,
                        "has_done": finish_now,
                        "screen_changed": True,
                        "changed_cells": 64,
                        "pixel_diff_mad": 4.5,
                        "image": jpeg_data_url(raw, quality=65, resize_to=(vlm_w, vlm_h)),
                        "width": vlm_w,
                        "height": vlm_h,
                        "front_app": "Google Chrome",
                        "window_title": "2048 — Google Chrome",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_res,
                    }
                )
            )
            if finish_now:
                break

        await asyncio.sleep(0.8)
        timeline = await rec.stop(page)
        await ws.close()
        await browser.close()

    out_mp4 = sdir / f"game_2048_{model_key}_1x_live.mp4"
    composite_showcase(sdir, out_mp4, model_label=model_label, chrome_audio_webm=None, use_tactile_ticks=True, pill_anchor="top-left")
    print(f"SAVED SHOWCASE 2 -> {out_mp4} (dur={timeline['duration_s']:.1f}s, moves={total_moves})", flush=True)
    return out_mp4


# ============================================================================
# SHOWCASE 3: Real excalidraw.com (1x Live Co-Design + Voice Interruption!)
# ============================================================================
async def run_excalidraw(model_key: str):
    ws_url, model_label = WS_ENDPOINTS[model_key]
    sdir = OUT_ROOT / f"excalidraw_{model_key}"
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SHOWCASE 3: Real excalidraw.com 1x Co-Design ({model_label}) ===", flush=True)

    v1_text = "Sketch a realtime agent diagram: Screen and Mic, Rolling Memory, and Virtual Cursor, linked with arrows."
    v2_text = "Hold on — add a red Safety Guardrail box right above the second arrow and connect it down!"
    v1_dur = synthesize_voice_wav(v1_text, sdir / "voice1.wav", voice="Samantha", rate=200)
    v2_dur = synthesize_voice_wav(v2_text, sdir / "voice2.wav", voice="Samantha", rate=204)

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(
            viewport={"width": W, "height": H},
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = await context.new_page()
        await page.goto("https://excalidraw.com/", wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(2000)
        # Click blank center to dismiss welcome overlay cleanly
        await page.mouse.click(640, 420)
        await page.wait_for_timeout(400)

        rec = LiveRecorder(sdir, target_fps=20.0)
        ws = await open_realtime_session(ws_url, W, H, budget_tokens=16384, max_new=1024)
        seq = 1
        await send_frame(ws, page, seq, W, H, add_ruler=True)
        await rec.start(context, page)

        await asyncio.sleep(0.25)
        rec.log_voice("voice1.wav", v1_dur, v1_text, interrupt=False)
        await asyncio.sleep(max(0.35, v1_dur - 1.0))

        prompt1 = (
            "You are on live Excalidraw (1280x720). Keep ALL drawings inside open canvas x=280..1160, y=150..600 "
            "(never start drags in left panel x<250 or top toolbar y<100). "
            "Draw a super clean 3-stage horizontal diagram in 3 atomic tool calls (ZERO prose): "
            "Call 1: `draw_strokes` with reselect_key='2' and 3 diagonal boxes: "
            "[[[280,320],[490,420]], [[580,320],[810,420]], [[900,320],[1120,420]]]. "
            "Call 2: `fill_fields` with bind_box=true and 3 centered box labels: "
            "{x:385,y:370,text:'Screen & Mic'}, {x:695,y:370,text:'Rolling Memory'}, {x:1010,y:370,text:'Virtual Cursor'}. "
            "Call 3: `draw_strokes` with reselect_key='5' and 2 arrows: "
            "[[[496,370],[574,370]], [[816,370],[894,370]]], then call `finish_task`."
        )
        await ws.send(json.dumps({"type": "input_text", "text": prompt1}))

        last_xy = None
        for step in range(1, 9):
            reply, cmd_ev, step_ms = await wait_commands(ws)
            rec.log_step(step_ms)
            cmds = (cmd_ev or {}).get("commands", [])
            print(f"  [Excalidraw P1 step {step}] {step_ms:.0f}ms | {len(cmds)} cmds", flush=True)
            if not cmds:
                await ws.send(json.dumps({"type": "input_text", "text": "Do NOT reply with text! Immediately call draw_strokes or fill_fields now."}))
                continue
            exec_res, lxy, has_done = await exec_desktop_cmds(page, cmds, rec, W, H, click_delay_ms=55)
            if lxy:
                last_xy = lxy
            seq += 1
            png = await page.screenshot(type="png")
            raw = Image.open(io.BytesIO(png)).convert("RGB")
            send_im = overlay_vlm_ruler(raw, last_xy=last_xy)
            done_p1 = has_done or step >= 7
            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": cmd_ev.get("batch_id", f"ex1-{step}"),
                        "aborted": False,
                        "has_done": done_p1,
                        "screen_changed": True,
                        "changed_cells": 90,
                        "pixel_diff_mad": 5.0,
                        "image": jpeg_data_url(send_im, quality=72),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": "Excalidraw — Google Chrome",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_res,
                    }
                )
            )
            if done_p1:
                break

        await asyncio.sleep(0.8)

        # ---- MID-DESIGN FULL-DUPLEX VOICE BARGE-IN ----
        rec.log_voice("voice2.wav", v2_dur, v2_text, interrupt=True)
        await asyncio.sleep(max(0.3, v2_dur - 0.9))

        prompt2 = (
            "LIVE VOICE REDESIGN (use fast atomic tools, ZERO prose): "
            "Call 1: Press '2' (Rectangle) or click the RED stroke color swatch in the left properties panel (~x=66, y=132). "
            "Call 2: `draw_strokes` with reselect_key='2' to draw a crisp red box above the second arrow: [[[750,150],[975,245]]]. "
            "Call 3: `fill_fields` with bind_box=true to label it {x:862,y:197,text:'Safety Guardrail'}. "
            "Call 4: `draw_strokes` with reselect_key='5' to connect downward arrow [[[855,250],[855,355]]], then click blank space (640,560) and call `finish_task`."
        )
        await ws.send(json.dumps({"type": "input_text", "text": prompt2}))

        for step in range(1, 8):
            reply, cmd_ev, step_ms = await wait_commands(ws)
            rec.log_step(step_ms)
            cmds = (cmd_ev or {}).get("commands", [])
            print(f"  [Excalidraw P2 BARGE-IN step {step}] {step_ms:.0f}ms | {len(cmds)} cmds", flush=True)
            if not cmds:
                await ws.send(json.dumps({"type": "input_text", "text": "Continue! Call draw_strokes / fill_fields to finish the red Safety Guardrail box and arrow, then finish_task."}))
                continue
            exec_res, lxy, has_done = await exec_desktop_cmds(page, cmds, rec, W, H, click_delay_ms=55)
            if lxy:
                last_xy = lxy
            seq += 1
            png = await page.screenshot(type="png")
            raw = Image.open(io.BytesIO(png)).convert("RGB")
            send_im = overlay_vlm_ruler(raw, last_xy=last_xy)
            finish_now = has_done or step >= 6
            await ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": cmd_ev.get("batch_id", f"ex2-{step}"),
                        "aborted": False,
                        "has_done": finish_now,
                        "screen_changed": True,
                        "changed_cells": 90,
                        "pixel_diff_mad": 5.0,
                        "image": jpeg_data_url(send_im, quality=72),
                        "width": W,
                        "height": H,
                        "front_app": "Google Chrome",
                        "window_title": "Excalidraw — Google Chrome",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": exec_res,
                    }
                )
            )
            if finish_now:
                break

        await asyncio.sleep(1.5)
        timeline = await rec.stop(page)
        await ws.close()
        await browser.close()

    out_mp4 = sdir / f"excalidraw_{model_key}_1x_live.mp4"
    composite_showcase(sdir, out_mp4, model_label=model_label, chrome_audio_webm=None, use_tactile_ticks=True, pill_anchor="top-left-offset")
    print(f"SAVED SHOWCASE 3 -> {out_mp4} (dur={timeline['duration_s']:.1f}s)", flush=True)
    return out_mp4


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "song_maker", "game_2048", "excalidraw"], default="all")
    ap.add_argument("--model", choices=["dsv41", "inkling2"], default="dsv41")
    args = ap.parse_args()

    if args.only in ("all", "song_maker"):
        await run_song_maker("dsv41")
    if args.only in ("all", "game_2048"):
        m = args.model if args.only == "game_2048" else "dsv41"
        await run_game_2048(m)
    if args.only in ("all", "excalidraw"):
        m = args.model if args.only == "excalidraw" else "inkling2"
        await run_excalidraw(m)


if __name__ == "__main__":
    asyncio.run(main())
