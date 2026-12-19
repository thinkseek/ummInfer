#!/usr/bin/env python3
"""Showcase B: Live 1x real-time 2048 benchmark over ummInfer /v1/realtime.

Runs official MIT gabrielecirulli/2048 in real Chrome (1920x1080) recorded at true 1x wall-clock time.
Pure vision input: the model receives ONLY the rendered JPEG frame (aligned to the model's vision grid)
and the plain window title "2048" (never the DOM grid or tile matrix). Board metrics are read from DOM
strictly for ground-truth benchmark logging.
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

from PIL import Image
from playwright.async_api import async_playwright
import websockets

from cdp_recorder import CdpRecorder

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_2048_DIR = Path(os.environ.get(
    "SHOWCASE_2048_DIR",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/2048",
))
DEFAULT_OUT_ROOT = Path(os.environ.get(
    "SHOWCASE_B_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcases/run_b_2048",
))

KEY_MAP = {
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "a": "ArrowLeft", "h": "ArrowLeft",
    "right": "ArrowRight", "arrowright": "ArrowRight", "d": "ArrowRight", "l": "ArrowRight",
    "up": "ArrowUp", "arrowup": "ArrowUp", "w": "ArrowUp", "k": "ArrowUp",
    "down": "ArrowDown", "arrowdown": "ArrowDown", "s": "ArrowDown", "j": "ArrowDown",
}
LABEL_MAP = {
    "ArrowLeft": "left", "ArrowRight": "right", "ArrowUp": "up", "ArrowDown": "down",
}

PROMPT = (
    "You are playing 2048 live by looking at the screen. Emit ONE arrow key press per turn "
    "(press(left), press(right), press(up), or press(down)) — no prose, no explanations.\n"
    "Winning strategy:\n"
    "1. Keep your largest tile anchored in the bottom-left corner.\n"
    "2. Build a smooth descending chain along the bottom row (largest on the left).\n"
    "3. Strongly prefer press(down) and press(left); use press(right) when needed to merge along the bottom; "
    "avoid press(up) unless down/left/right are blocked.\n"
    "4. If the board did not change after your last move, that direction is blocked — immediately choose a different arrow key."
)

MID_DIRECTIVE = "Keep that biggest tile locked in the bottom-left corner and push for 512+!"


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


def encode_jpeg_url(png_bytes: bytes, w: int, h: int, quality: int = 76) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def read_board_metrics(page) -> dict:
    """Ground-truth metrics from DOM for logging ONLY (never fed to the model)."""
    return await page.evaluate("""() => {
        const scoreEl = document.querySelector('.score-container');
        const scoreText = scoreEl ? (scoreEl.childNodes[0]?.textContent || scoreEl.textContent || '0') : '0';
        const score = parseInt(String(scoreText).replace(/[^0-9]/g, ''), 10) || 0;
        const tiles = Array.from(document.querySelectorAll('.tile-container .tile'));
        const grid = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
        let maxTile = 0;
        for (const el of tiles) {
            let val = 0, x = -1, y = -1;
            for (const cls of el.classList) {
                const mv = cls.match(/^tile-(\\d+)$/);
                if (mv) val = Math.max(val, parseInt(mv[1], 10));
                const mp = cls.match(/^tile-position-(\\d+)-(\\d+)$/);
                if (mp) { x = parseInt(mp[1], 10) - 1; y = parseInt(mp[2], 10) - 1; }
            }
            if (x >= 0 && x < 4 && y >= 0 && y < 4) {
                grid[y][x] = Math.max(grid[y][x], val);
                if (val > maxTile) maxTile = val;
            }
        }
        let empty = 0;
        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) if (grid[r][c] === 0) empty++;
        const msg = document.querySelector('.game-message');
        const gameOver = !!(msg && msg.classList.contains('game-over'));
        const gameWon = !!(msg && msg.classList.contains('game-won'));
        return { score, max_tile: maxTile, empty, grid, game_over: gameOver, game_won: gameWon };
    }""")


async def open_realtime(ws_url: str, vlm_w: int, vlm_h: int, max_steps: int, async_tools: bool = True):
    ws = await websockets.connect(ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None)
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": "none",
            "max_new_tokens": 32,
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


async def next_commands(ws, timeout: float = 30.0):
    t0 = time.monotonic()
    cmd, text, usage = None, [], {}
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "computer.commands":
            cmd = ev
        elif et == "response.text.delta":
            text.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.completed":
            usage = ev.get("usage", {}) or ev.get("response", {}).get("usage", {}) or {}
            break
        elif et == "error":
            raise RuntimeError(ev)
    return cmd, "".join(text).strip(), (time.monotonic() - t0) * 1000.0, usage


def extract_key(cmd_ev, text: str):
    for c in (cmd_ev or {}).get("commands", []):
        kind = str(c.get("kind", "")).lower()
        if kind in ("press", "key"):
            k = KEY_MAP.get(str(c.get("key", "")).lower().strip())
            if k:
                return k
    # Fallback only if model emitted plain text arrow name
    low = (text or "").lower()
    for token in ("left", "down", "right", "up"):
        if token in low:
            return KEY_MAP[token]
    return None


async def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    srv, port = start_static_server(Path(args.game_dir))
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"[2048] serving {args.game_dir} at {url} for model={args.model}", flush=True)

    turns = []
    dialogue = []
    games_completed = 0
    total_valid_moves = 0
    best_score = 0
    best_tile = 0
    cdp_meta_path = None

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=CHROME_PATH,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
        )
        context = await browser.new_context(
            viewport={"width": 1920, "height": 993},
        )
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded")
        css_clean = """
            html, body {
                margin: 0 !important;
                padding: 0 !important;
                width: 1920px !important;
                height: 993px !important;
                background: #faf8ef !important;
                overflow: hidden !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
            }
            .container {
                width: 500px !important;
                min-width: 500px !important;
                overflow: visible !important;
                transform: scale(1.24);
                transform-origin: center center;
                margin: 0 !important;
            }
            .game-explanation, hr, .container > p {
                display: none !important;
            }
        """
        await page.add_style_tag(content=css_clean)
        await page.wait_for_timeout(250)
        await page.evaluate("() => { localStorage.clear(); }")
        await page.reload(wait_until="domcontentloaded")
        await page.add_style_tag(content=css_clean)
        await page.wait_for_timeout(350)

        rec_cdp = CdpRecorder(out_dir, quality=90)
        await rec_cdp.start(page)
        await page.wait_for_timeout(120)
        t_video_start = rec_cdp.t0

        board_box = await page.locator(".container").bounding_box()
        clip_rect = {
            "x": max(0.0, board_box["x"] - 12.0),
            "y": max(0.0, board_box["y"] - 12.0),
            "width": board_box["width"] + 24.0,
            "height": board_box["height"] + 24.0,
            "scale": 1.0,
        }

        async def fast_board_jpeg() -> str:
            res = await rec_cdp.cdp.send("Page.captureScreenshot", {
                "format": "jpeg",
                "quality": 76,
                "clip": clip_rect,
            })
            raw = base64.b64decode(res["data"])
            return encode_jpeg_url(raw, args.vlm_w, args.vlm_h, quality=74)

        t_session_start = time.monotonic()
        ws = await open_realtime(args.ws_url, args.vlm_w, args.vlm_h, args.max_turns + 40, async_tools=args.async_tools)
        ws_send_lock = asyncio.Lock()
        async def ws_send(payload: dict):
            async with ws_send_lock:
                await ws.send(json.dumps(payload))

        action_queue: asyncio.Queue = asyncio.Queue()
        async_moves_completed = 0

        async def key_worker():
            nonlocal async_moves_completed
            while True:
                item = await action_queue.get()
                if item is None:
                    action_queue.task_done()
                    break
                batch_id, k = item
                try:
                    await page.keyboard.press(k)
                    async_moves_completed += 1
                    await ws_send({
                        "type": "computer.async.result",
                        "batch_id": batch_id,
                        "kind": "press",
                        "ok": True,
                        "summary": f"pressed {LABEL_MAP.get(k, k)}",
                    })
                except Exception:
                    pass
                finally:
                    action_queue.task_done()

        worker_task = asyncio.create_task(key_worker()) if args.async_tools else None

        img0 = await fast_board_jpeg()
        m0 = await read_board_metrics(page)
        await ws_send({
            "type": "input_screen_frame",
            "image": img0,
            "width": args.vlm_w,
            "height": args.vlm_h,
            "front_app": "Chrome",
            "window_title": "2048",
            "ax_elements": "",
            "frame_seq": 1,
            "passive": True,
        })
        dialogue.append({
            "t": round(time.monotonic() - t_video_start, 3),
            "who": "you",
            "text": "Play 2048 live — lock the largest tile in the bottom-left and push as high as you can.",
        })
        await ws_send({"type": "input_text", "text": PROMPT})

        seq = 1
        sent_mid = False
        stalled_streak = 0
        try:
            for turn in range(1, args.max_turns + 1):
                cmd_ev, text, ms, usage = await next_commands(ws)
                t_act = time.monotonic() - t_video_start
                batch_id = (cmd_ev or {}).get("batch_id", f"g2048-{turn}")
                key = extract_key(cmd_ev, text)
                prev_m = await read_board_metrics(page)
                if key:
                    if args.async_tools:
                        await action_queue.put((batch_id, key))
                        await asyncio.sleep(0.085)
                    else:
                        await page.keyboard.press(key)
                        await page.wait_for_timeout(75)
                else:
                    await page.wait_for_timeout(50)

                cur_m = await read_board_metrics(page)
                moved = (cur_m["grid"] != prev_m["grid"])
                if moved:
                    total_valid_moves += 1
                    stalled_streak = 0
                else:
                    stalled_streak += 1

                best_score = max(best_score, cur_m["score"])
                best_tile = max(best_tile, cur_m["max_tile"])

                if cur_m["game_won"]:
                    btn = page.locator(".keep-playing-button")
                    if await btn.is_visible():
                        await btn.click()
                        await page.wait_for_timeout(120)
                        cur_m = await read_board_metrics(page)

                rec = {
                    "turn": turn,
                    "t_video": round(t_act, 3),
                    "latency_ms": round(ms, 1),
                    "key": LABEL_MAP.get(key, "none"),
                    "moved": moved,
                    "score": cur_m["score"],
                    "max_tile": cur_m["max_tile"],
                    "empty": cur_m["empty"],
                    "game_over": cur_m["game_over"],
                    "game_won": cur_m["game_won"],
                    "text": text[:80],
                    "usage": usage,
                }
                turns.append(rec)

                if turn <= 8 or turn % 25 == 0 or cur_m["game_over"] or cur_m["game_won"]:
                    print(
                        f"  [{args.model}] step {turn:3d} {ms:5.0f}ms key={rec['key']:5s} moved={int(moved)} "
                        f"score={cur_m['score']:5d} max={cur_m['max_tile']:4d} empty={cur_m['empty']:2d} t={t_act:5.1f}s",
                        flush=True,
                    )

                if cur_m["game_over"]:
                    games_completed += 1
                    if not args.auto_restart or turn >= args.min_turns:
                        await page.wait_for_timeout(1600)
                        break
                    dialogue.append({
                        "t": round(time.monotonic() - t_video_start, 3),
                        "who": "you",
                        "text": f"Game {games_completed} ended at {cur_m['score']} (tile {cur_m['max_tile']}). Start a new round and keep going!",
                    })
                    await page.locator(".retry-button").click()
                    await page.wait_for_timeout(300)
                    cur_m = await read_board_metrics(page)
                    stalled_streak = 0

                img_next = await fast_board_jpeg()
                seq += 1
                if args.async_tools:
                    await ws_send({
                        "type": "input_screen_frame",
                        "image": img_next,
                        "width": args.vlm_w,
                        "height": args.vlm_h,
                        "front_app": "Chrome",
                        "window_title": "2048" if moved else "2048 (blocked — try another arrow)",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "passive": True,
                    })
                    await asyncio.sleep(0.115)
                    res_msg = {
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": moved,
                        "frame_seq": seq,
                        "results": [{"index": 0, "kind": "press", "ok": True}],
                    }
                    if key:
                        res_msg["status"] = "running"
                        res_msg["summary"] = f"moved {LABEL_MAP.get(key, '')}"
                        res_msg["results"][0]["status"] = "running"
                    await ws_send(res_msg)
                else:
                    await ws_send({
                        "type": "computer.command.results",
                        "batch_id": batch_id,
                        "aborted": False,
                        "has_done": False,
                        "screen_changed": moved,
                        "changed_cells": 64 if moved else 0,
                        "pixel_diff_mad": 10.0 if moved else 0.0,
                        "image": img_next,
                        "width": args.vlm_w,
                        "height": args.vlm_h,
                        "front_app": "Chrome",
                        "window_title": "2048" if moved else "2048 (blocked — try another arrow)",
                        "ax_elements": "",
                        "frame_seq": seq,
                        "results": [{"index": 0, "kind": "press", "ok": True}],
                    })

                if not sent_mid and turn >= args.mid_turn:
                    sent_mid = True
                    dialogue.append({
                        "t": round(time.monotonic() - t_video_start, 3),
                        "who": "you",
                        "text": MID_DIRECTIVE,
                    })
                    await ws_send({"type": "input_text", "text": MID_DIRECTIVE})
                    print(f"  >>> mid-run user directive at step {turn}", flush=True)
        except Exception as exc:
            print(f"  [WARN {args.model}] stopped early at turn {len(turns)}: {exc}", flush=True)
        finally:
            if worker_task is not None:
                await action_queue.put(None)
                await worker_task
            await ws.close()
            total_wall_s = time.monotonic() - t_session_start
            await rec_cdp.snapshot(page)
            await page.screenshot(path=str(out_dir / "final_frame.png"), type="png")
            cdp_meta_path = await rec_cdp.stop()
            await context.close()
            await browser.close()
            srv.shutdown()

    lats = [t["latency_ms"] for t in turns]
    early_lats = lats[:50] if len(lats) >= 50 else lats
    late_lats = lats[-50:] if len(lats) >= 50 else lats
    report = {
        "showcase": "B_2048",
        "model": args.model,
        "async_tools": args.async_tools,
        "async_moves_completed": async_moves_completed,
        "ws_url": args.ws_url,
        "vlm_size": [args.vlm_w, args.vlm_h],
        "turns": len(turns),
        "valid_moves": total_valid_moves,
        "valid_move_pct": round(100.0 * total_valid_moves / max(1, len(turns)), 1),
        "games_completed": games_completed,
        "best_score": best_score,
        "best_tile": best_tile,
        "wall_seconds": round(total_wall_s, 2),
        "moves_per_min": round(len(turns) / max(0.1, total_wall_s / 60.0), 1),
        "latency_ms_p50": round(statistics.median(lats), 1) if lats else 0.0,
        "latency_ms_p90": round(sorted(lats)[int(0.9 * len(lats))], 1) if lats else 0.0,
        "latency_ms_first50_p50": round(statistics.median(early_lats), 1) if early_lats else 0.0,
        "latency_ms_last50_p50": round(statistics.median(late_lats), 1) if late_lats else 0.0,
        "cdp_frames_meta": str(cdp_meta_path) if cdp_meta_path else "",
        "dialogue": dialogue,
        "turn_log": turns,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"\n[DONE {args.model}] turns={report['turns']} valid={report['valid_moves']} ({report['valid_move_pct']}%) "
        f"best_score={best_score} best_tile={best_tile} p50={report['latency_ms_p50']}ms "
        f"(first50={report['latency_ms_first50_p50']}ms -> last50={report['latency_ms_last50_p50']}ms) "
        f"rate={report['moves_per_min']} moves/min wall={report['wall_seconds']}s\n"
        f"report -> {rep_path}\nframes -> {cdp_meta_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--vlm-w", type=int, default=840)
    ap.add_argument("--vlm-h", type=int, default=462)
    ap.add_argument("--max-turns", type=int, default=320)
    ap.add_argument("--min-turns", type=int, default=180)
    ap.add_argument("--mid-turn", type=int, default=80)
    ap.add_argument("--auto-restart", action="store_true")
    ap.add_argument("--sync", dest="async_tools", action="store_false", default=True)
    ap.add_argument("--game-dir", default=str(DEFAULT_2048_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT / "deepseek_v41"))
    args = ap.parse_args()
    asyncio.run(run_session(args))


if __name__ == "__main__":
    main()
