#!/usr/bin/env python3
"""Flagship Showcase: Live 1.0x Real-Time Official Google Chrome Dino Run over ummInfer /v1/realtime.

Runs official Chromium t-rex-runner in real headless Chrome (1920x993 borderless)
at TRUE 1.0x real time (game NEVER pauses while the model thinks; speed accelerates continuously!).

Pure vision contract:
  - The model receives ONLY the rendered Dino Run <canvas> JPEG pixels (588x252 fast-path
    vision shape -> ~175-268 ms e2e over WAN, ~130-220 ms on H20) and plain
    window_title="Chrome Dino Run".
  - Zero obstacle coordinates, distances, speeds, or DOM state are EVER sent to the model.
  - Ground-truth telemetry from Runner.instance_ is recorded strictly offline in
    session_forensics.jsonl for forensic auditing.
"""
import argparse
import asyncio
import functools
import http.server
import json
import os
import threading
import time
from pathlib import Path

from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_GAME_DIR = Path(os.environ.get(
    "SHOWCASE_DINO_DIR",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/games/t-rex-runner",
))
DEFAULT_OUT_DIR = Path(os.environ.get(
    "SHOWCASE_DINO_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_dino_live",
))

PROMPT = (
    "Play Chrome Dino Run LIVE at 1x speed (ultra-fast async mode). Emit ONLY ONE tool call — zero prose:\n"
    "- press(space): JUMP when the nearest cactus/low obstacle is roughly 2 to 3 dinosaur widths ahead "
    "(about 1/5 of the screen width in front of the T-Rex — clear it before it gets close, not from the center!).\n"
    "- press(down): DUCK only for a high flying bird at T-Rex head height.\n"
    "- wait(seconds=0.1): Keep running while the nearest obstacle is farther than 3 dinosaur widths ahead (or while already airborne)."
)

MID_DIRECTIVE = "Speed is picking up — jump a hair earlier as cacti enter the left-center zone!"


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


async def open_realtime(ws_url: str, vlm_w: int, vlm_h: int, max_steps: int, max_new_tokens: int, async_tools: bool = True):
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
                "async_tools": async_tools,
                "screen_width": vlm_w,
                "screen_height": vlm_h,
                "visual_budget_tokens": 16384,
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


async def next_commands(ws, timeout: float = 20.0):
    t0 = time.monotonic()
    ttft_ms = None
    cmd = None
    text = []
    usage = {}
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et in ("response.text.delta", "computer.commands") and ttft_ms is None:
            ttft_ms = (time.monotonic() - t0) * 1000.0
        if et == "computer.commands":
            cmd = ev
        elif et == "response.text.delta":
            text.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.completed":
            usage = ev.get("usage", {}) or ev.get("response", {}).get("usage", {}) or {}
            break
        elif et == "error":
            raise RuntimeError(ev)
    total_ms = (time.monotonic() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    return cmd, "".join(text).strip(), ttft_ms, total_ms, usage


def extract_action(cmd_ev, text: str):
    for c in (cmd_ev or {}).get("commands", []):
        kind = str(c.get("kind", "")).lower()
        if kind in ("press", "key"):
            k = str(c.get("key", "")).lower().strip()
            if k in ("space", " ", "spacebar", "up", "arrowup", "w"):
                return "jump", True
            if k in ("down", "arrowdown", "s"):
                return "duck", True
        elif kind == "wait":
            return "wait", True
    low = (text or "").lower()
    if "space" in low or "jump" in low or "up" in low:
        return "jump", False
    if "down" in low or "duck" in low:
        return "duck", False
    if "wait" in low:
        return "wait", False
    return "wait", False


async def read_dino_forensics(page) -> dict:
    """Strictly offline forensic state from Runner.instance_ (NEVER sent to model!)."""
    return await page.evaluate("""() => {
        const r = window.Runner && window.Runner.instance_;
        if (!r) return {};
        const tx = r.tRex || {};
        const obs = (r.horizon && r.horizon.obstacles) ? r.horizon.obstacles.map(o => ({
            type: o.typeConfig ? o.typeConfig.type : '?',
            x: Math.round(o.xPos),
            y: Math.round(o.yPos),
            w: Math.round(o.width || 0),
            dx: Math.round(o.xPos - (tx.xPos || 25) - 44),
        })) : [];
        const ahead = obs.filter(o => o.dx > -30);
        const nearest = ahead.length ? ahead[0] : null;
        const score = r.distanceMeter ? r.distanceMeter.getActualDistance(Math.ceil(r.distanceRan || 0)) : Math.round((r.distanceRan || 0) * 0.025);
        return {
            playing: !!r.playing,
            crashed: !!r.crashed,
            activated: !!r.activated,
            score: score,
            speed: Number((r.currentSpeed || 0).toFixed(2)),
            trex: {
                x: Math.round(tx.xPos || 0),
                y: Math.round(tx.yPos || 0),
                jumping: !!tx.jumping,
                ducking: !!tx.ducking,
                status: tx.status || '',
            },
            nearest_obs: nearest,
            obstacles_count: obs.length,
        };
    }""")


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forensics_path = out_dir / "session_forensics.jsonl"
    if forensics_path.exists():
        forensics_path.unlink()

    srv, port = start_static_server(Path(args.game_dir))
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"[dino] serving {args.game_dir} at {url} | vlm={args.vlm_w}x{args.vlm_h} | max_turns={args.max_turns}", flush=True)

    turns = []
    dialogue = []
    crashes = []
    best_score = 0
    best_run_obs_cleared = 0

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=CHROME_PATH,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
        )
        context = await browser.new_context(viewport={"width": 1920, "height": 993})
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded")

        css_clean = """
            html, body {
                margin: 0 !important;
                padding: 0 !important;
                width: 1920px !important;
                height: 993px !important;
                background: #f7f7f7 !important;
                overflow: hidden !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
            }
            #messageBox, .icon-offline { display: none !important; }
            .offline .interstitial-wrapper {
                margin: 0 !important;
                padding: 0 !important;
                width: 1920px !important;
                max-width: 1920px !important;
                height: 993px !important;
                position: relative !important;
            }
            .offline .runner-container,
            .arcade-mode .runner-container {
                position: fixed !important;
                top: 50% !important;
                left: 50% !important;
                width: 600px !important;
                max-width: 600px !important;
                height: 150px !important;
                transform: translate(-50%, -50%) scale(2.65) !important;
                transform-origin: center center !important;
                margin: 0 !important;
                overflow: visible !important;
            }
            .offline .runner-canvas {
                width: 600px !important;
                height: 150px !important;
                image-rendering: pixelated;
            }
        """
        await page.add_style_tag(content=css_clean)
        await page.wait_for_timeout(300)

        # Install ultra-fast GPU offscreen canvas capture (~3 ms).
        # Draws the 600x150 Dino canvas cleanly centered on #f7f7f7 inside 588x252 (exact 42px fast-path grid).
        await page.evaluate("""([w, h, q]) => {
            const off = document.createElement('canvas');
            off.width = w;
            off.height = h;
            const octx = off.getContext('2d', { alpha: false, willReadFrequently: true });
            octx.imageSmoothingEnabled = false;
            let prevPixels = null;
            window.__grabVlmFrame = () => {
                const src = document.querySelector('.runner-canvas');
                octx.fillStyle = '#f7f7f7';
                octx.fillRect(0, 0, w, h);
                if (src) {
                    // Fill width cleanly (588x147) centered vertically inside 588x252 so geometry & distances are undistorted
                    const drawH = Math.round(w * (src.height / Math.max(1, src.width)));
                    const dy = Math.round((h - drawH) / 2);
                    octx.drawImage(src, 0, dy, w, drawH);
                }
                const data = octx.getImageData(0, 0, w, h).data;
                let mad = 10.0;
                let changedCells = 64;
                if (prevPixels && prevPixels.length === data.length) {
                    let sum = 0;
                    let cnt = 0;
                    for (let i = 0; i < data.length; i += 16) {
                        sum += Math.abs(data[i] - prevPixels[i]) +
                               Math.abs(data[i + 1] - prevPixels[i + 1]) +
                               Math.abs(data[i + 2] - prevPixels[i + 2]);
                        cnt += 3;
                    }
                    mad = cnt > 0 ? (sum / cnt) : 0.0;
                    changedCells = mad > 0.25 ? Math.min(64, Math.max(1, Math.round(mad * 16))) : 0;
                }
                prevPixels = new Uint8ClampedArray(data);
                return {
                    image: off.toDataURL('image/jpeg', q),
                    mad: Number(mad.toFixed(3)),
                    changed_cells: changedCells,
                };
            };
        }""", [args.vlm_w, args.vlm_h, args.jpeg_quality])

        rec_cdp = CdpRecorder(out_dir, quality=90)
        await rec_cdp.start(page)
        await page.wait_for_timeout(120)

        ws = await open_realtime(
            args.ws_url, args.vlm_w, args.vlm_h, args.max_turns + 40, args.max_new_tokens,
            async_tools=args.async_tools,
        )

        # Wave 151: Non-blocking async action worker queue + continuous passive video append.
        # Key holds (e.g. 195ms full-arc Space jump) run off the main loop while passive video
        # frames pre-ingest into GPU KV via `visual_live_append` 100% in parallel!
        ws_send_lock = asyncio.Lock()
        async def ws_send(payload: dict):
            async with ws_send_lock:
                await ws.send(json.dumps(payload))

        action_queue: asyncio.Queue = asyncio.Queue()
        async_results_completed = 0
        duck_held_box = [False]

        async def action_worker():
            nonlocal async_results_completed
            while True:
                item = await action_queue.get()
                if item is None:
                    action_queue.task_done()
                    break
                batch_id, act = item
                try:
                    if duck_held_box[0] and act != "duck":
                        await page.keyboard.up("ArrowDown")
                        duck_held_box[0] = False
                    if act == "jump":
                        await page.keyboard.down("Space")
                        await asyncio.sleep(0.195)
                        await page.keyboard.up("Space")
                    elif act == "duck":
                        if not duck_held_box[0]:
                            await page.keyboard.down("ArrowDown")
                            duck_held_box[0] = True
                    if args.async_tools and act in ("jump", "duck"):
                        async_results_completed += 1
                        await ws_send({
                            "type": "computer.async.result",
                            "batch_id": batch_id,
                            "kind": "press",
                            "ok": True,
                            "summary": f"{act} completed",
                        })
                except Exception:
                    pass
                finally:
                    action_queue.task_done()

        worker_task = asyncio.create_task(action_worker())

        # Warmup turn 0 on idle standing T-Rex BEFORE starting the run so Turn 1 is already warm!
        grab_w0 = await page.evaluate("() => window.__grabVlmFrame()")
        await ws_send({
            "type": "input_screen_frame",
            "image": grab_w0["image"],
            "width": args.vlm_w,
            "height": args.vlm_h,
            "front_app": "Chrome",
            "window_title": "Chrome Dino Run",
            "ax_elements": "",
            "frame_seq": 1,
            "passive": True,
        })
        await ws_send({"type": "input_text", "text": PROMPT})
        cmd_w0, _, w0_ttft, w0_tot, _ = await next_commands(ws, timeout=25.0)
        print(f"[dino] warmup turn 0 before start: {w0_tot:.1f}ms (async_tools={args.async_tools})", flush=True)

        # Start Dino Run!
        await page.keyboard.press("Space")
        await page.wait_for_timeout(650)  # Let opening intro expand track smoothly to 600px
        t_play_video = round(rec_cdp.now(), 2)
        dialogue.append({
            "t_video": t_play_video,
            "role": "user",
            "text": "Play Chrome Dino Run live at 1× speed with async non-blocking tools & continuous video append!",
        })

        t_c0 = time.monotonic()
        grab0 = await page.evaluate("() => window.__grabVlmFrame()")
        cap0_ms = (time.monotonic() - t_c0) * 1000.0
        frame_seq = 2
        if args.async_tools:
            await ws_send({
                "type": "input_screen_frame",
                "image": grab0["image"],
                "width": args.vlm_w,
                "height": args.vlm_h,
                "front_app": "Chrome",
                "window_title": "Chrome Dino Run",
                "ax_elements": "",
                "frame_seq": frame_seq,
                "passive": True,
            })
            await asyncio.sleep(0.13)
            await ws_send({
                "type": "computer.command.results",
                "batch_id": (cmd_w0 or {}).get("batch_id", "dino-warmup"),
                "aborted": False,
                "has_done": False,
                "screen_changed": True,
                "frame_seq": frame_seq,
                "results": [{"index": 0, "kind": "wait", "ok": True}],
            })
        else:
            await ws_send({
                "type": "computer.command.results",
                "batch_id": (cmd_w0 or {}).get("batch_id", "dino-warmup"),
                "aborted": False,
                "has_done": False,
                "screen_changed": True,
                "changed_cells": 64,
                "pixel_diff_mad": 10.0,
                "image": grab0["image"],
                "width": args.vlm_w,
                "height": args.vlm_h,
                "front_app": "Chrome",
                "window_title": "Chrome Dino Run",
                "ax_elements": "",
                "frame_seq": frame_seq,
                "results": [{"index": 0, "kind": "wait", "ok": True}],
            })

        directive_sent = False
        run_idx = 1
        jumps_total = 0
        ducks_total = 0
        waits_total = 0
        t_play_start = time.monotonic()

        with open(forensics_path, "w") as jf:
            for turn in range(1, args.max_turns + 1):
                t_loop0 = time.monotonic()
                cmd, text, ttft_ms, total_ms, usage = await next_commands(ws, timeout=20.0)
                t_video = round(rec_cdp.now(), 3)

                before = await read_dino_forensics(page)
                action, structured = extract_action(cmd, text)
                batch_id = (cmd or {}).get("batch_id", f"dino-{turn}")

                t_e0 = time.monotonic()
                if action == "jump":
                    jumps_total += 1
                elif action == "duck":
                    ducks_total += 1
                else:
                    waits_total += 1

                if args.async_tools:
                    # Enqueue action NON-BLOCKINGLY! Key press executes on background worker while
                    # we immediately stream a fresh passive frame into `visual_live_append` in parallel!
                    if action in ("jump", "duck"):
                        await action_queue.put((batch_id, action))
                    elif duck_held_box[0]:
                        await action_queue.put((batch_id, "wait"))
                else:
                    if duck_held_box[0] and action != "duck":
                        await page.keyboard.up("ArrowDown")
                        duck_held_box[0] = False
                    if action == "jump":
                        await page.keyboard.down("Space")
                        await page.wait_for_timeout(195)
                        await page.keyboard.up("Space")
                    elif action == "duck":
                        if not duck_held_box[0]:
                            await page.keyboard.down("ArrowDown")
                            duck_held_box[0] = True
                exec_ms = (time.monotonic() - t_e0) * 1000.0

                after = await read_dino_forensics(page)
                best_score = max(best_score, after.get("score", 0))

                crashed_now = bool(after.get("crashed"))
                if crashed_now:
                    if duck_held_box[0]:
                        await page.keyboard.up("ArrowDown")
                        duck_held_box[0] = False
                    crashes.append({
                        "run": run_idx,
                        "turn": turn,
                        "t_video": t_video,
                        "score": after.get("score", 0),
                        "speed": after.get("speed", 0),
                        "action": action,
                        "nearest_obs_before": before.get("nearest_obs"),
                        "trex_before": before.get("trex"),
                    })
                    print(
                        f"  [CRASH run={run_idx}] turn={turn} t={t_video:.1f}s score={after.get('score')} "
                        f"speed={after.get('speed')} act={action} obs_before={before.get('nearest_obs')} "
                        f"trex={before.get('trex')}",
                        flush=True,
                    )

                t_c = time.monotonic()
                grab = await page.evaluate("() => window.__grabVlmFrame()")
                capture_ms = (time.monotonic() - t_c) * 1000.0
                loop_ms = (time.monotonic() - t_loop0) * 1000.0

                rec = {
                    "turn": turn,
                    "run": run_idx,
                    "t_video": t_video,
                    "capture_ms": round(cap0_ms if turn == 1 else capture_ms, 1),
                    "ttft_ms": round(ttft_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "exec_ms": round(exec_ms, 1),
                    "loop_ms": round(loop_ms, 1),
                    "pixel_mad": grab["mad"],
                    "action": action,
                    "async_tools": args.async_tools,
                    "structured": structured,
                    "raw_text": text[:120],
                    "raw_commands": (cmd or {}).get("commands", []),
                    "score": after.get("score", 0),
                    "speed": after.get("speed", 0),
                    "trex_before": before.get("trex"),
                    "nearest_obs_before": before.get("nearest_obs"),
                    "crashed": crashed_now,
                }
                turns.append(rec)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()

                if turn <= 15 or turn % 10 == 0 or action in ("jump", "duck") or crashed_now:
                    obs = before.get("nearest_obs") or {}
                    print(
                        f"  t={turn:03d} ({t_video:5.1f}s) act={action:4s} tot={total_ms:5.1f}ms "
                        f"exec={exec_ms:4.1f}ms cap={capture_ms:4.1f}ms | score={after.get('score'):4d} spd={after.get('speed'):4.1f} "
                        f"obs=({obs.get('type','-')},dx={obs.get('dx','-')},y={obs.get('y','-')}) "
                        f"y={before.get('trex',{}).get('y')}",
                        flush=True,
                    )

                if crashed_now:
                    if run_idx >= args.max_runs or turn >= args.max_turns:
                        await page.wait_for_timeout(1200)
                        break
                    await action_queue.join()
                    await page.wait_for_timeout(900)
                    await page.keyboard.press("Space")
                    await page.wait_for_timeout(300)
                    run_idx += 1
                    grab = await page.evaluate("() => window.__grabVlmFrame()")

                if turn == args.max_turns:
                    await page.wait_for_timeout(900)
                    break

                frame_seq += 1
                if args.async_tools:
                    # Stream latest video frame continuously into `visual_live_append` (overlapped
                    # with background Space hold / game motion!), then send lean non-blocking result!
                    await ws_send({
                        "type": "input_screen_frame",
                        "image": grab["image"],
                        "width": args.vlm_w,
                        "height": args.vlm_h,
                        "front_app": "Chrome",
                        "window_title": "Chrome Dino Run",
                        "ax_elements": "",
                        "frame_seq": frame_seq,
                        "passive": True,
                    })
                    # Let visual_live_append pre-ingest in parallel with the async key hold (195ms)
                    # or brief wait cadence (~105ms) so VLM decision runs pure text prefill + decode!
                    await asyncio.sleep(0.145 if action == "jump" else 0.105)
                    res_payload = {
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": grab["changed_cells"] > 0,
                        "frame_seq": frame_seq,
                        "results": [{"index": 0, "kind": "press" if action != "wait" else "wait", "ok": True}],
                    }
                    if action in ("jump", "duck"):
                        res_payload["status"] = "running"
                        res_payload["summary"] = f"{action} executing async"
                        res_payload["results"][0]["status"] = "running"
                    await ws_send(res_payload)
                else:
                    await ws_send({
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": grab["changed_cells"] > 0,
                        "changed_cells": grab["changed_cells"],
                        "pixel_diff_mad": grab["mad"],
                        "image": grab["image"],
                        "width": args.vlm_w,
                        "height": args.vlm_h,
                        "front_app": "Chrome",
                        "window_title": "Chrome Dino Run",
                        "ax_elements": "",
                        "frame_seq": frame_seq,
                        "results": [{"index": 0, "kind": "press" if action != "wait" else "wait", "ok": True}],
                    })

                if not directive_sent and turn == args.directive_turn and not crashed_now:
                    directive_sent = True
                    dialogue.append({
                        "t_video": t_video,
                        "role": "user",
                        "text": MID_DIRECTIVE,
                    })
                    await ws_send({"type": "input_text", "text": MID_DIRECTIVE})
                    print(f"  [DIRECTIVE @ t={turn}] {MID_DIRECTIVE}", flush=True)

        await action_queue.put(None)
        await worker_task
        if duck_held_box[0]:
            await page.keyboard.up("ArrowDown")
        await ws.close()
        play_wall_s = time.monotonic() - t_play_start
        cdp_meta_path = await rec_cdp.stop()
        await browser.close()

    srv.shutdown()

    totals = [t["total_ms"] for t in turns]
    caps = [t["capture_ms"] for t in turns]
    loops = [t["loop_ms"] for t in turns]

    def pct(xs, p):
        if not xs:
            return 0.0
        s = sorted(xs)
        return round(s[min(len(s) - 1, int(len(s) * p))], 1)

    report = {
        "showcase": "dino_live",
        "model": args.model,
        "async_tools": args.async_tools,
        "async_results_completed": async_results_completed,
        "vlm_shape": f"{args.vlm_w}x{args.vlm_h}",
        "true_1x_realtime": True,
        "turns": len(turns),
        "runs": run_idx,
        "play_wall_s": round(play_wall_s, 2),
        "best_score": best_score,
        "jumps": jumps_total,
        "ducks": ducks_total,
        "waits": waits_total,
        "crashes": crashes,
        "capture_ms_p50": pct(caps, 0.50),
        "total_ms_p50": pct(totals, 0.50),
        "total_ms_p90": pct(totals, 0.90),
        "loop_ms_p50": pct(loops, 0.50),
        "dialogue": dialogue,
        "cdp_meta_path": str(cdp_meta_path),
        "forensics_path": str(forensics_path),
        "turns_trace": turns,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== CHROME DINO FORENSIC AUDIT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "turns_trace"}, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--vlm-w", type=int, default=420)
    ap.add_argument("--vlm-h", type=int, default=168)
    ap.add_argument("--jpeg-quality", type=float, default=0.70)
    ap.add_argument("--max-turns", type=int, default=240)
    ap.add_argument("--max-runs", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=28)
    ap.add_argument("--directive-turn", type=int, default=40)
    ap.add_argument("--sync", dest="async_tools", action="store_false", default=True)
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
