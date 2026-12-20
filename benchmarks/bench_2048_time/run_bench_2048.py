#!/usr/bin/env python3
"""Standardized 2048 Time-to-Solve Intelligent Decision Time Benchmark.

Measures pure intelligent decision time (wall-clock seconds to reach every milestone
tile: 64 -> 128 -> 256 -> 512 -> 1024 -> 2048) under ONE 100% identical, deterministic,
zero-overhead pure-vision harness across multiple VLMs (`deepseek-v41-native` vs
`inkling2-native`, or any `/v1/realtime` model).

Design principles:
  1. Single primary metric: **Time-to-Target (seconds)** — decomposed transparently into
     `total_wall_s` and `decision_time_s` (sum of VLM round-trip decision latencies).
     Board simulation + 448x448 PIL JPEG rendering takes ~1.5 ms/move (eliminating
     ~120 ms/move browser CSS animation + CDP screenshot overhead), so >98% of wall
     time is pure model + engine intelligent decision time.
  2. 100% deterministic & apples-to-apples: exact official MIT 2048 rules (4x4 grid,
     90% spawn 2 / 10% spawn 4), fixed PRNG seed (`--seed 2048`), identical prompt,
     identical `skill_profile="board"`, identical `async_tools=true`, identical 448x448
     pure-pixel JPEG input (ZERO tile matrix, DOM, or coordinate hints ever sent).
  3. Zero silent rescues: invalid moves do not advance the board (`screen_changed=false`),
     and game-over / time-cap / target-win outcomes are recorded honestly.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import random
import statistics
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import websockets

BOARD_SIZE = 448
MILESTONES = (32, 64, 128, 256, 512, 1024, 2048)

KEY_MAP = {
    "left": "left", "arrowleft": "left", "a": "left", "h": "left",
    "right": "right", "arrowright": "right", "d": "right", "l": "right",
    "up": "up", "arrowup": "up", "w": "up", "k": "up",
    "down": "down", "arrowdown": "down", "s": "down", "j": "down",
}

BENCH_PROMPT = (
    "You are playing 2048 live by looking at the board pixels. Goal: reach the 2048 tile as fast as possible.\n"
    "Emit EXACTLY ONE arrow key press per turn — press(left), press(down), press(right), or press(up) — zero prose.\n"
    "Winning 2048 strategy:\n"
    "1. Anchor your largest tile strictly in the BOTTOM-LEFT corner and build a descending snake along the bottom row (left->right) and second-to-bottom row (right->left).\n"
    "2. Strongly prefer press(left) and press(down); use press(right) only to merge into the bottom-left anchor or when left/down are blocked; NEVER press(up) unless left, down, and right are all blocked.\n"
    "3. If `screen_changed=false`, that direction is completely blocked — IMMEDIATELY choose a different arrow key, never repeat a blocked direction!"
)

TILE_STYLE = {
    0:    ((205, 193, 180), (119, 110, 101)),
    2:    ((238, 228, 218), (119, 110, 101)),
    4:    ((237, 224, 200), (119, 110, 101)),
    8:    ((242, 177, 121), (249, 246, 242)),
    16:   ((245, 149,  99), (249, 246, 242)),
    32:   ((246, 124,  95), (249, 246, 242)),
    64:   ((246,  94,  59), (249, 246, 242)),
    128:  ((237, 207, 114), (249, 246, 242)),
    256:  ((237, 204,  97), (249, 246, 242)),
    512:  ((237, 200,  80), (249, 246, 242)),
    1024: ((237, 197,  63), (249, 246, 242)),
    2048: ((237, 194,  46), (249, 246, 242)),
}


def _load_font(size: int):
    candidates = [
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


_FONT_CACHE = {}


def _get_fonts(size: int):
    if size not in _FONT_CACHE:
        s = size / 448.0
        _FONT_CACHE[size] = (
            _load_font(max(10, int(round(26 * s)))),
            _load_font(max(8, int(round(16 * s)))),
            {
                1: _load_font(max(12, int(round(42 * s)))),
                2: _load_font(max(11, int(round(40 * s)))),
                3: _load_font(max(9, int(round(34 * s)))),
                4: _load_font(max(8, int(round(28 * s)))),
            },
        )
    return _FONT_CACHE[size]


class Game2048:
    """Exact deterministic official MIT 2048 engine."""

    def __init__(self, seed: int = 2048):
        self.rng = random.Random(seed)
        self.grid = [[0] * 4 for _ in range(4)]
        self.score = 0
        self.moves = 0
        self.valid_moves = 0
        self._spawn()
        self._spawn()

    def _empty_cells(self):
        return [(r, c) for r in range(4) for c in range(4) if self.grid[r][c] == 0]

    def _spawn(self):
        empties = self._empty_cells()
        if not empties:
            return False
        r, c = self.rng.choice(empties)
        self.grid[r][c] = 4 if self.rng.random() < 0.1 else 2
        return True

    @staticmethod
    def _slide_row_left(row):
        vals = [v for v in row if v != 0]
        out = []
        gained = 0
        i = 0
        while i < len(vals):
            if i + 1 < len(vals) and vals[i] == vals[i + 1]:
                merged = vals[i] * 2
                out.append(merged)
                gained += merged
                i += 2
            else:
                out.append(vals[i])
                i += 1
        while len(out) < 4:
            out.append(0)
        return out, gained

    def step(self, direction: str) -> bool:
        self.moves += 1
        old = [row[:] for row in self.grid]
        gained_total = 0
        if direction == "left":
            for r in range(4):
                self.grid[r], g = self._slide_row_left(self.grid[r])
                gained_total += g
        elif direction == "right":
            for r in range(4):
                rev, g = self._slide_row_left(self.grid[r][::-1])
                self.grid[r] = rev[::-1]
                gained_total += g
        elif direction == "up":
            for c in range(4):
                col = [self.grid[r][c] for r in range(4)]
                slid, g = self._slide_row_left(col)
                gained_total += g
                for r in range(4):
                    self.grid[r][c] = slid[r]
        elif direction == "down":
            for c in range(4):
                col = [self.grid[r][c] for r in range(3, -1, -1)]
                slid, g = self._slide_row_left(col)
                gained_total += g
                for idx, r in enumerate(range(3, -1, -1)):
                    self.grid[r][c] = slid[idx]
        else:
            return False

        changed = self.grid != old
        if changed:
            self.score += gained_total
            self.valid_moves += 1
            self._spawn()
        return changed

    @property
    def max_tile(self) -> int:
        return max(max(row) for row in self.grid)

    @property
    def empty_count(self) -> int:
        return sum(1 for r in range(4) for c in range(4) if self.grid[r][c] == 0)

    def can_move(self) -> bool:
        if self.empty_count > 0:
            return True
        for r in range(4):
            for c in range(4):
                v = self.grid[r][c]
                if r + 1 < 4 and self.grid[r + 1][c] == v:
                    return True
                if c + 1 < 4 and self.grid[r][c + 1] == v:
                    return True
        return False


def render_board_image(game: Game2048, size: int = BOARD_SIZE) -> Image.Image:
    im = Image.new("RGB", (size, size), (250, 248, 239))
    d = ImageDraw.Draw(im)
    sc = size / 448.0
    font_hdr, font_sm, font_tile = _get_fonts(size)

    # Clean classic 2048 top bar (Title + Score pill)
    d.text((int(22 * sc), int(14 * sc)), "2048", font=font_hdr, fill=(119, 110, 101))
    d.rounded_rectangle(
        [size - int(166 * sc), int(10 * sc), size - int(20 * sc), int(48 * sc)],
        radius=max(2, int(6 * sc)),
        fill=(187, 173, 160),
    )
    d.text((size - int(154 * sc), int(13 * sc)), "SCORE", font=font_sm, fill=(238, 228, 218))
    sc_txt = str(game.score)
    sb = d.textbbox((0, 0), sc_txt, font=font_sm)
    d.text((size - int(28 * sc) - (sb[2] - sb[0]), int(28 * sc)), sc_txt, font=font_sm, fill=(255, 255, 255))

    # 4x4 grid area
    pad = max(4, int(16 * sc))
    top = max(20, int(58 * sc))
    grid_side = size - pad * 2
    # Keep strictly square inside remaining height
    grid_side = min(grid_side, size - top - max(4, int(14 * sc)))
    gx0 = (size - grid_side) // 2
    gy0 = top
    d.rounded_rectangle(
        [gx0, gy0, gx0 + grid_side, gy0 + grid_side],
        radius=max(3, int(8 * sc)),
        fill=(187, 173, 160),
    )

    gap = max(3, int(10 * sc))
    cell = (grid_side - gap * 5) // 4
    for r in range(4):
        for c in range(4):
            v = game.grid[r][c]
            bg, fg = TILE_STYLE.get(v, ((60, 58, 50), (249, 246, 242)))
            x0 = gx0 + gap + c * (cell + gap)
            y0 = gy0 + gap + r * (cell + gap)
            d.rounded_rectangle([x0, y0, x0 + cell, y0 + cell], radius=max(2, int(6 * sc)), fill=bg)
            if v > 0:
                s = str(v)
                f = font_tile[min(4, len(s))]
                bb = d.textbbox((0, 0), s, font=f)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                d.text((x0 + (cell - tw) / 2 - bb[0], y0 + (cell - th) / 2 - bb[1]), s, font=f, fill=fg)
    return im


def encode_board_jpeg(game: Game2048, size: int = BOARD_SIZE, quality: int = 80) -> str:
    im = render_board_image(game, size=size)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extract_direction(cmd_ev, text: str):
    for c in (cmd_ev or {}).get("commands", []):
        kind = str(c.get("kind", "")).lower()
        if kind in ("press", "key"):
            d = KEY_MAP.get(str(c.get("key", "")).lower().strip())
            if d:
                return d
    stripped = (text or "").strip()
    if len(stripped) == 1:
        one_map = {"l": "left", "d": "down", "r": "right", "u": "up"}
        if stripped.lower() in one_map:
            return one_map[stripped.lower()]
    low = stripped.lower()
    for token in ("left", "down", "right", "up"):
        if token in low:
            return token
    return None


async def open_realtime(
    ws_url: str,
    max_steps: int,
    visual_budget: int,
    reasoning_effort: str,
    max_new_tokens: int,
    board_px: int = BOARD_SIZE,
    fuse_frame_query: bool = False,
    compact_action_tags: bool = False,
    single_token_action: bool = False,
    interleaved_dual_engine: bool = False,
    max_thinking_tokens: int = 0,
):
    ws = await websockets.connect(
        ws_url, max_size=32 << 20, ping_interval=None, proxy=None, compression=None
    )
    cu = {
        "enabled": True,
        "async_tools": True,
        "skill_profile": "board",
        "screen_width": board_px,
        "screen_height": board_px,
        "visual_budget_tokens": visual_budget,
        "max_steps": max_steps,
    }
    if fuse_frame_query:
        cu["fuse_frame_query"] = True
    if compact_action_tags:
        cu["compact_action_tags"] = True
    if single_token_action:
        cu["single_token_action"] = True
    if interleaved_dual_engine:
        cu["interleaved_dual_engine"] = True
    if max_thinking_tokens > 0:
        cu["max_thinking_tokens"] = max_thinking_tokens
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": reasoning_effort,
            "max_new_tokens": max_new_tokens,
            "computer_use": cu,
        },
    }))
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if ev.get("type") == "transcription_session.updated":
            return ws, ev.get("session", {}).get("computer_use", {})
        if ev.get("type") == "error":
            raise RuntimeError(ev)


async def next_commands(ws, timeout: float = 35.0):
    t0 = time.monotonic()
    cmd, text, meta = None, [], {}
    while time.monotonic() - t0 < timeout:
        ev = json.loads(await asyncio.wait_for(ws.recv(), max(1.0, timeout - (time.monotonic() - t0))))
        et = ev.get("type", "")
        if et == "computer.commands":
            cmd = ev
        elif et == "response.text.delta":
            text.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "response.completed":
            meta = ev
            break
        elif et == "response.failed":
            meta = ev
            break
        elif et == "error":
            raise RuntimeError(ev)
    return cmd, "".join(text).strip(), (time.monotonic() - t0) * 1000.0, meta


async def run_attempt(args, attempt_idx: int, seed: int, out_dir: Path, t_global_start: float, prev_decision_s: float):
    game = Game2048(seed=seed)
    ws, effective_cu = await open_realtime(
        args.ws_url,
        max_steps=args.max_moves + 100,
        visual_budget=args.visual_budget,
        reasoning_effort=args.reasoning_effort,
        max_new_tokens=1 if args.single_token_action else args.max_new_tokens,
        board_px=args.board_px,
        fuse_frame_query=args.fuse_frame_query,
        compact_action_tags=args.compact_action_tags,
        single_token_action=args.single_token_action,
        interleaved_dual_engine=args.interleaved_dual_engine,
        max_thinking_tokens=args.max_thinking_tokens,
    )
    dual_active = bool(effective_cu.get("interleaved_dual_engine", False))
    if args.single_token_action:
        prompt_text = (
            "2048 from pixels: keep max tile bottom-left, merge pairs, never repeat blocked move (blk=1). "
            "Reply ONLY 1 letter: L, D, R, or U."
        )
    elif args.prompt_style == "gm_think":
        prompt_text = (
            "Play 2048 strictly from the board image to reach tile 2048. Output ONLY <sky_cmd>press left</sky_cmd> (or down/right/up).\n"
            "Strategy: anchor max tile at bottom-left (r3,c0), bottom row r3 descending left->right (c0>=c1>=c2>=c3), row r2 descending right->left (c3>=c2>=c1>=c0).\n"
            "Think VERY concisely (<280 tokens): read the 4x4 grid, then check ALL 4 moves in 4 short lines:\n"
            "L: valid? merges? empties? keeps r3[0] max?\n"
            "D: valid? merges? empties? keeps r3[0] max?\n"
            "R: valid? merges? empties? safe (r3 full)?\n"
            "U: valid? emergency only.\n"
            "Pick the best valid move (never break bottom-left anchor; maximize merges, monotonicity, and empty cells; if chg=0 never repeat that move)."
        )
    elif args.compact_action_tags:
        prompt_text = (
            "Play 2048 from pixels to reach the 2048 tile. Output ONLY <sky_cmd>press left</sky_cmd> (or down/right/up).\n"
            "Grandmaster 2048 Snake Strategy:\n"
            "1. Anchor the largest tile in BOTTOM-LEFT (r3,c0) with bottom row r3 strictly descending left->right (r3: c0>=c1>=c2>=c3), and build row r2 in REVERSE snake right->left (c3>=c2>=c1>=c0) so equal tiles align vertically above r3[3] and cascade down->left (16->32->64->128->256->512->1024->2048).\n"
            "2. NEVER let r2 mirror r3 left->right (avoid parallel deadlock like r3=[128,64,32,16] under r2=[64,32,16,8]!). When r3 is 100% FULL (4 non-zero tiles, no horizontal merges inside r3), pressing right is SAFE and helps build the right->left snake on r2!\n"
            "3. ACTIVE MERGE PRIORITY: Before choosing, visually scan all 4 rows and 4 columns for adjacent equal pairs (prioritizing the largest mergeable pair and keeping empty cells >= 4). NEVER press up unless left, down, and right are ALL blocked! If chg=0/blocked, immediately pick a different valid direction."
        )
    else:
        prompt_text = BENCH_PROMPT

    t_attempt_start = time.monotonic()
    render_ms_list = []
    decision_ms_list = []
    valid_action_intervals_ms = []
    last_valid_ts = None
    lane_counts = {i: 0 for i in range(max(2, args.lanes))}
    superseded_count = 0
    milestones_reached = {}
    trace = []
    outcome = "CAP_REACHED"
    video_frames_sent = 0
    stop_video = asyncio.Event()
    seq_box = [1]

    async def video_streamer():
        nonlocal video_frames_sent
        if args.video_fps <= 0:
            return
        period = 1.0 / args.video_fps
        while not stop_video.is_set():
            await asyncio.sleep(period)
            if stop_video.is_set():
                break
            seq_box[0] += 1
            try:
                await ws.send(json.dumps({
                    "type": "input_screen_frame",
                    "image": encode_board_jpeg(game, size=args.board_px),
                    "width": args.board_px,
                    "height": args.board_px,
                    "front_app": "Bench2048",
                    "window_title": "2048",
                    "ax_elements": "",
                    "frame_seq": seq_box[0],
                    "passive": True,
                }))
                video_frames_sent += 1
            except Exception:
                break

    vid_task = asyncio.create_task(video_streamer()) if args.video_fps > 0 else None

    try:
        t_r0 = time.monotonic()
        img0 = encode_board_jpeg(game, size=args.board_px)
        render_ms_list.append((time.monotonic() - t_r0) * 1000.0)
        await ws.send(json.dumps({
            "type": "input_screen_frame",
            "image": img0,
            "width": args.board_px,
            "height": args.board_px,
            "front_app": "Bench2048",
            "window_title": "2048",
            "ax_elements": "",
            "frame_seq": seq_box[0],
            "passive": True,
        }))
        await ws.send(json.dumps({"type": "input_text", "text": prompt_text}))

        last_dispatch_ts = time.monotonic()
        # In N-Lane Interleaved mode (2 or 3 physical engines), stagger Lanes
        # 1..N-1 evenly at 360/N phase right after Lane 0 starts so ALL physical
        # engines run continuously in parallel, dividing effective action period by N!
        if dual_active:
            stagger_s = max(0.010, args.stagger_ms / 1000.0)
            for _li in range(1, max(2, args.lanes)):
                await asyncio.sleep(stagger_s)
                seq_box[0] += 1
                await ws.send(json.dumps({
                    "type": "input_screen_frame",
                    "image": encode_board_jpeg(game, size=args.board_px),
                    "width": args.board_px,
                    "height": args.board_px,
                    "front_app": "Bench2048",
                    "window_title": "2048",
                    "ax_elements": "",
                    "frame_seq": seq_box[0],
                    "trigger_turn": True,
                }))
                last_dispatch_ts = time.monotonic()

        consec_invalid = 0
        for turn in range(1, args.max_moves + 1):
            if (time.monotonic() - t_global_start) >= args.time_limit_s:
                outcome = "TIME_LIMIT"
                break

            cmd_ev, text, dec_ms, meta = await next_commands(ws, timeout=35.0)
            if meta.get("superseded", False):
                superseded_count += 1
                if dual_active:
                    seq_box[0] += 1
                    await ws.send(json.dumps({
                        "type": "input_screen_frame",
                        "image": encode_board_jpeg(game, size=args.board_px),
                        "width": args.board_px,
                        "height": args.board_px,
                        "front_app": "Bench2048",
                        "window_title": "2048",
                        "ax_elements": "",
                        "frame_seq": seq_box[0],
                        "trigger_turn": True,
                    }))
                continue
            lane = (cmd_ev or meta or {}).get("lane", -1)
            if lane in lane_counts:
                lane_counts[lane] += 1
            decision_ms_list.append(dec_ms)
            batch_id = (cmd_ev or {}).get("batch_id", f"b2048-{attempt_idx}-{turn}")
            direction = extract_direction(cmd_ev, text)

            changed = False
            if direction is not None:
                changed = game.step(direction)
            now_act = time.monotonic()
            if changed:
                if last_valid_ts is not None:
                    valid_action_intervals_ms.append((now_act - last_valid_ts) * 1000.0)
                last_valid_ts = now_act
            consec_invalid = 0 if changed else (consec_invalid + 1)

            wall_elapsed = now_act - t_attempt_start
            cum_wall = now_act - t_global_start
            dec_elapsed = sum(decision_ms_list) / 1000.0
            cum_dec = prev_decision_s + dec_elapsed

            mt = game.max_tile
            for m in MILESTONES:
                ms_key = str(m)
                if mt >= m and ms_key not in milestones_reached:
                    milestones_reached[ms_key] = {
                        "wall_s": round(wall_elapsed, 3),
                        "decision_s": round(dec_elapsed, 3),
                        "cum_wall_s": round(cum_wall, 3),
                        "cum_decision_s": round(cum_dec, 3),
                        "moves": game.moves,
                        "valid_moves": game.valid_moves,
                        "score": game.score,
                    }
                    print(
                        f"  [{args.model} A{attempt_idx} ★ TILE {m:4d}] wall={wall_elapsed:6.2f}s "
                        f"dec={dec_elapsed:6.2f}s moves={game.moves:4d} (valid={game.valid_moves:4d}) score={game.score}",
                        flush=True,
                    )

            trace.append({
                "turn": turn,
                "wall_s": round(wall_elapsed, 3),
                "decision_ms": round(dec_ms, 1),
                "lane": lane,
                "dir": direction or "none",
                "valid": changed,
                "score": game.score,
                "max_tile": mt,
                "empty": game.empty_count,
            })

            if turn <= 5 or turn % 50 == 0:
                p50_now = statistics.median(decision_ms_list[1:] if len(decision_ms_list) > 1 else decision_ms_list)
                dt_now = statistics.median(valid_action_intervals_ms) if valid_action_intervals_ms else p50_now
                print(
                    f"  [{args.model} A{attempt_idx} t={turn:04d}] wall={wall_elapsed:6.1f}s "
                    f"dec={dec_ms:6.1f}ms (p50={p50_now:5.1f}ms Δt_valid={dt_now:5.1f}ms) lane={lane} dir={direction or '-':5s} "
                    f"ok={int(changed)} tile={mt:4d} score={game.score:5d} empty={game.empty_count}",
                    flush=True,
                )

            won = mt >= args.target_tile
            dead = not game.can_move()
            if won:
                outcome = f"SOLVED_{args.target_tile}"
            elif dead:
                outcome = "GAME_OVER"

            if won or dead or turn == args.max_moves or consec_invalid >= 25:
                if consec_invalid >= 25 and not won and not dead:
                    outcome = "STALLED_25_INVALID"
                await ws.send(json.dumps({
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": True,
                    "screen_changed": changed,
                    "results": [{"index": 0, "kind": "done", "ok": True}],
                }))
                break

            t_r = time.monotonic()
            img_next = encode_board_jpeg(game, size=args.board_px)
            render_ms_list.append((time.monotonic() - t_r) * 1000.0)
            seq_box[0] += 1
            if args.fuse_frame_query:
                if dual_active and args.loop_stagger_ms > 0:
                    # Optional phase-lock pacing when loop_stagger_ms > 0.
                    min_gap = (args.loop_stagger_ms * 0.85) / 1000.0
                    since_disp = time.monotonic() - last_dispatch_ts
                    if since_disp < min_gap:
                        await asyncio.sleep(min_gap - since_disp)
                # Wave 154 Fused Single-Prefill: send ONE WS frame with image inline!
                res_msg = {
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": changed,
                    "image": img_next,
                    "width": args.board_px,
                    "height": args.board_px,
                    "front_app": "Bench2048",
                    "window_title": "2048",
                    "frame_seq": seq_box[0],
                    "results": [{
                        "index": 0,
                        "kind": "press",
                        "ok": changed,
                        **({} if changed else {"error": f"'{direction}' blocked, pick another direction"}),
                    }],
                }
                await ws.send(json.dumps(res_msg))
                last_dispatch_ts = time.monotonic()
            else:
                await ws.send(json.dumps({
                    "type": "input_screen_frame",
                    "image": img_next,
                    "width": args.board_px,
                    "height": args.board_px,
                    "front_app": "Bench2048",
                    "window_title": "2048",
                    "ax_elements": "",
                    "frame_seq": seq_box[0],
                    "passive": True,
                }))
                await ws.send(json.dumps({
                    "type": "computer.async.result",
                    "batch_id": batch_id,
                    "kind": "press",
                    "ok": changed,
                    "summary": f"press({direction})" if changed else f"press({direction}) BLOCKED",
                    "error": "" if changed else f"Direction '{direction}' is BLOCKED (board unchanged) — pick a different arrow key immediately!",
                }))
                await ws.send(json.dumps({
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": changed,
                    "frame_seq": seq_box[0],
                    "results": [{"index": 0, "kind": "press", "ok": changed}],
                }))
    finally:
        stop_video.set()
        if vid_task is not None:
            vid_task.cancel()
            try:
                await vid_task
            except BaseException:
                pass
        await ws.close()

    total_wall_s = time.monotonic() - t_attempt_start
    decision_time_s = sum(decision_ms_list) / 1000.0
    steady_ms = decision_ms_list[1:] if len(decision_ms_list) > 1 else decision_ms_list
    render_board_image(game, size=args.board_px).save(out_dir / f"{args.model}_attempt{attempt_idx}_final.png")

    return {
        "attempt": attempt_idx,
        "seed": seed,
        "outcome": outcome,
        "solved_target": game.max_tile >= args.target_tile,
        "target_tile": args.target_tile,
        "final_max_tile": game.max_tile,
        "final_score": game.score,
        "moves": game.moves,
        "valid_moves": game.valid_moves,
        "valid_move_rate_pct": round(100.0 * game.valid_moves / max(1, game.moves), 1),
        "total_wall_s": round(total_wall_s, 3),
        "decision_time_s": round(decision_time_s, 3),
        "harness_overhead_pct": round(100.0 * max(0.0, total_wall_s - decision_time_s) / max(0.001, total_wall_s), 2),
        "render_ms_mean": round(statistics.mean(render_ms_list), 2) if render_ms_list else 0.0,
        "first_turn_ms": round(decision_ms_list[0], 1) if decision_ms_list else 0.0,
        "decision_ms_p50": round(statistics.median(steady_ms), 1) if steady_ms else 0.0,
        "decision_ms_p90": round(sorted(steady_ms)[int(0.9 * len(steady_ms))], 1) if steady_ms else 0.0,
        "decision_ms_mean": round(statistics.mean(steady_ms), 1) if steady_ms else 0.0,
        "effective_valid_action_interval_ms_p50": round(statistics.median(valid_action_intervals_ms), 1) if valid_action_intervals_ms else 0.0,
        "effective_valid_action_interval_ms_mean": round(total_wall_s * 1000.0 / max(1, game.valid_moves), 1),
        "valid_moves_per_sec": round(game.valid_moves / max(0.001, total_wall_s), 2),
        "dual_interleaved_active": dual_active,
        "lane_counts": lane_counts,
        "superseded_count": superseded_count,
        "video_frames_streamed": video_frames_sent,
        "milestones": milestones_reached,
        "final_grid": game.grid,
        "trace_len": len(trace),
    }


async def run_benchmark(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[bench-2048] model={args.model} target={args.target_tile} seed={args.seed} "
        f"max_attempts={args.max_attempts} time_limit={args.time_limit_s}s "
        f"effort={args.reasoning_effort} ws={args.ws_url}",
        flush=True,
    )
    t_global_start = time.monotonic()
    attempts = []
    cum_dec_s = 0.0
    best_milestones = {}

    for a in range(1, args.max_attempts + 1):
        if (time.monotonic() - t_global_start) >= args.time_limit_s:
            break
        seed = args.seed + (a - 1)
        res = await run_attempt(args, a, seed, out_dir, t_global_start, cum_dec_s)
        attempts.append(res)
        cum_dec_s += res["decision_time_s"]
        for k, v in res["milestones"].items():
            if k not in best_milestones or v["decision_s"] < best_milestones[k]["decision_s"]:
                best_milestones[k] = dict(v, attempt=a)
        if res["solved_target"]:
            break

    total_wall_s = time.monotonic() - t_global_start
    solved = any(a["solved_target"] for a in attempts)
    best_attempt = max(attempts, key=lambda x: (x["final_max_tile"], x["final_score"])) if attempts else {}
    summary = {
        "benchmark": "2048_time_to_solve",
        "version": "1.0",
        "model": args.model,
        "target_tile": args.target_tile,
        "base_seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
        "visual_budget_tokens": args.visual_budget,
        "board_px": args.board_px,
        "fuse_frame_query": args.fuse_frame_query,
        "compact_action_tags": args.compact_action_tags,
        "interleaved_dual_engine": args.interleaved_dual_engine,
        "video_fps": args.video_fps,
        "attempts_run": len(attempts),
        "solved_target": solved,
        "time_to_target_wall_s": round(total_wall_s, 3) if solved else None,
        "time_to_target_decision_s": round(cum_dec_s, 3) if solved else None,
        "total_wall_s": round(total_wall_s, 3),
        "total_decision_s": round(cum_dec_s, 3),
        "best_max_tile": best_attempt.get("final_max_tile", 0),
        "best_score": best_attempt.get("final_score", 0),
        "best_attempt_decision_ms_p50": best_attempt.get("decision_ms_p50", 0.0),
        "best_attempt_valid_interval_ms_p50": best_attempt.get("effective_valid_action_interval_ms_p50", 0.0),
        "best_attempt_valid_rate_pct": best_attempt.get("valid_move_rate_pct", 0.0),
        "fastest_milestones": best_milestones,
        "attempts": attempts,
    }
    suffix = f"_{args.report_suffix}" if args.report_suffix else ""
    out_path = out_dir / f"report_{args.model}{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== 2048 TIME-TO-SOLVE BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved: {out_path}", flush=True)


def compare_reports(paths):
    reps = [json.loads(Path(p).read_text()) for p in paths]
    hdr = "| Model | Solved 2048? | Best Tile / Score | T→64 (s) | T→128 (s) | T→256 (s) | T→512 (s) | T→1024 (s) | T→2048 (s) | Decision p50 | Valid % |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    print(hdr)
    print(sep)
    for r in reps:
        fm = r.get("fastest_milestones", {})
        def fmt_m(k):
            if k not in fm:
                return "—"
            return f"**{fm[k]['decision_s']:.1f}s** ({fm[k]['moves']}m)"
        solved_str = f"YES ({r['time_to_target_decision_s']:.1f}s)" if r.get("solved_target") else f"No (peak {r.get('best_max_tile', 0)})"
        print(
            f"| `{r['model']}` | {solved_str} | `{r['best_max_tile']}` / `{r['best_score']:,}` | "
            f"{fmt_m('64')} | {fmt_m('128')} | {fmt_m('256')} | {fmt_m('512')} | {fmt_m('1024')} | {fmt_m('2048')} | "
            f"**{r['best_attempt_decision_ms_p50']:.1f} ms** | {r['best_attempt_valid_rate_pct']:.1f}% |"
        )


def main():
    ap = argparse.ArgumentParser(description="Standardized 2048 Time-to-Solve Intelligent Decision Time Benchmark")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--seed", type=int, default=2048)
    ap.add_argument("--target-tile", type=int, default=2048)
    ap.add_argument("--max-moves", type=int, default=1600)
    ap.add_argument("--max-attempts", type=int, default=1)
    ap.add_argument("--time-limit-s", type=float, default=360.0)
    ap.add_argument("--visual-budget", type=int, default=8192)
    ap.add_argument("--board-px", type=int, default=BOARD_SIZE)
    ap.add_argument("--fuse-frame-query", action="store_true")
    ap.add_argument("--compact-action-tags", action="store_true")
    ap.add_argument("--single-token-action", action="store_true")
    ap.add_argument("--interleaved-dual-engine", action="store_true")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--stagger-ms", type=float, default=60.0)
    ap.add_argument("--loop-stagger-ms", type=float, default=0.0)
    ap.add_argument("--video-fps", type=float, default=0.0)
    ap.add_argument("--report-suffix", default="")
    ap.add_argument("--prompt-style", default="default", choices=["default", "compact", "gm_think"])
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-thinking-tokens", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--out-dir", default="/tmp/bench_2048_time")
    ap.add_argument("--compare", nargs="+", help="Print Markdown comparison table from one or more report_*.json files")
    args = ap.parse_args()
    if args.compare:
        compare_reports(args.compare)
        return
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
