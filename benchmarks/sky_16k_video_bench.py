#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dedicated 16K streaming-video-window stress bench for ummInfer Sky.

Drives the full native C++/CUDA realtime stack (deepseek-v41-native) through the
single `visual_shared` wiring path and proves the default streaming video window
is 16384 tokens, not the legacy 8192 cap:

  * opens  ws://127.0.0.1:30000/v1/realtime?intent=transcription
           &model=deepseek-v41-native&visual_budget_tokens=16384
  * sends session.update with computer_use.visual_budget_tokens=16384
  * streams 80 distinct 1280x720 synthetic screen frames, each carrying the
    visible badge VID-16K-F{i:02d} and unique code CODE-{1000+i*37}
  * checks every screen.memory.updated ack:
       - budget_tokens == 16384
       - cur_tokens climbs past 8192 and never exceeds 16384
       - over_base_max == 0 (across frames AND compactions)
  * at frames 10,20,...,80 runs a no-tool visual recall query for the exact
    latest CODE, and records exact server vision_ms / compact_ms plus client
    wall_ms for each query.

Transport is a minimal stdlib WebSocket client (same framing as
benchmarks/sky_agent_20case_suite.py); only Pillow is required for frame render.

Exit code 0 iff the 16K window invariants hold and every checkpoint recalls the
exact latest code (override recall tolerance with --min-recall).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BUDGET_TOKENS = 16384
LEGACY_CAP_TOKENS = 8192
FRAME_COUNT = 80
CHECKPOINT_EVERY = 10
SCREEN_W = 1280
SCREEN_H = 720
DEFAULT_MODEL = "deepseek-v41-native"


# ---------------------------------------------------------------------------
# Frame synthesis
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def load_font(size: int):
    if size in _font_cache:
        return _font_cache[size]
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                _font_cache[size] = font
                return font
            except Exception:
                pass
    font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def frame_code(index: int) -> str:
    return f"CODE-{1000 + index * 37}"


def frame_badge(index: int) -> str:
    return f"VID-16K-F{index:02d}"


def make_frame(index: int) -> Image.Image:
    """Distinct 1280x720 screen with a large machine-readable badge + code."""
    code = frame_code(index)
    badge = frame_badge(index)
    # Deterministic, frame-unique background.
    bg = (
        30 + (index * 53) % 180,
        34 + (index * 97) % 170,
        40 + (index * 151) % 180,
    )
    accent = (
        (index * 67) % 200 + 30,
        (index * 113) % 200 + 30,
        (index * 179) % 200 + 40,
    )
    im = Image.new("RGB", (SCREEN_W, SCREEN_H), bg)
    d = ImageDraw.Draw(im)

    # Top title bar.
    d.rectangle([0, 0, SCREEN_W, 96], fill=accent)
    d.text((40, 24), "Sky 16K Streaming Video Window",
           fill=(255, 255, 255), font=load_font(38))
    d.text((SCREEN_W - 360, 30), f"FRAME {index:02d}/{FRAME_COUNT}",
           fill=(255, 255, 255), font=load_font(30))

    # High-contrast center panel carrying the exact recall code.
    panel = [140, 210, SCREEN_W - 140, 500]
    d.rounded_rectangle(panel, radius=28, fill=(255, 255, 255),
                        outline=(15, 23, 42), width=6)
    d.text((180, 240), badge, fill=(15, 23, 42), font=load_font(58))
    d.text((180, 330), code, fill=(180, 24, 24), font=load_font(110))

    # Deterministic visual entropy (barcode-like blocks) so every frame differs
    # and the vision encoder emits frame-specific tokens.
    x = 180
    for k in range(40):
        w = 6 + ((index * (k + 3) * 7) % 22)
        if (index + k) % 2 == 0:
            d.rectangle([x, 540, x + w, 640], fill=(15, 23, 42))
        x += w + 6
        if x > SCREEN_W - 180:
            break
    d.text((180, 660), "synthetic stress frame - read the CODE above",
           fill=(235, 240, 250), font=load_font(26))
    return im


def img_to_data_url(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Minimal WebSocket client (stdlib only)
# ---------------------------------------------------------------------------

class MiniWS:
    def __init__(self, host: str, port: int, path: str, timeout: float = 30.0):
        self.s = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.s.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.s.recv(4096)
            if not chunk:
                raise EOFError("WS handshake closed")
            buf += chunk
        if b" 101 " not in buf.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WS handshake failed: {buf[:200]!r}")
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self._send_lock = threading.Lock()

    def send_json(self, obj: dict[str, Any]) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        n = len(data)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.extend([0x80 | 126, (n >> 8) & 0xFF, n & 0xFF])
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        with self._send_lock:
            self.s.sendall(bytes(hdr) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise EOFError("WS closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv_json(self, timeout: float = 25.0) -> dict[str, Any]:
        self.s.settimeout(timeout)
        while True:
            b0, b1 = self._read_exact(2)
            op = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._read_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(ln)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if op == 8:
                raise EOFError("WS close")
            if op == 9:
                continue
            if op == 1:
                return json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Session / frame / query helpers
# ---------------------------------------------------------------------------

def open_session(host: str, port: int, model: str, budget: int) -> MiniWS:
    query = urllib.parse.urlencode({
        "intent": "transcription",
        "model": model,
        "visual_budget_tokens": str(budget),
    })
    ws = MiniWS(host, port, f"/v1/realtime?{query}")
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "max_new_tokens": 160,
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": budget,
                "max_steps": 4,
                "screen_width": SCREEN_W,
                "screen_height": SCREEN_H,
            },
        },
    })
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "transcription_session.updated":
            return ws
    raise RuntimeError("session.update handshake timed out")


def send_frame(ws: MiniWS, index: int) -> dict[str, Any]:
    img = make_frame(index)
    ws.send_json({
        "type": "input_screen_frame",
        "image": img_to_data_url(img),
        "width": SCREEN_W,
        "height": SCREEN_H,
        "cursor_x": SCREEN_W // 2,
        "cursor_y": SCREEN_H // 2,
        "front_app": "Benchmark",
        "window_title": f"VID-16K-F{index:02d}",
        "focused_role": "",
        "secure_input": False,
        "frame_seq": index,
    })
    deadline = time.time() + 30.0
    sparse = 0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "screen.memory.updated":
            # A stats-bearing ack carries cur_tokens. The engine-busy
            # `live_mid_decode_queued` ack (no stats) is skipped and we wait for
            # the real stats event so we never record a fake cur_tokens=0 row.
            if "cur_tokens" in ev:
                return ev
            sparse += 1
            continue
        if ev.get("type") in ("error", "response.failed"):
            raise RuntimeError(f"frame {index} server error: {json.dumps(ev)[:300]}")
    raise TimeoutError(
        f"frame {index} stats-bearing screen.memory.updated timeout "
        f"(sparse acks={sparse})"
    )


def recall_query(ws: MiniWS, index: int, timeout: float = 60.0) -> dict[str, Any]:
    prompt = (
        "不要调用任何工具，不要执行任何电脑操作。只看当前最新屏幕，"
        "原样读出画面中央最大的 CODE 编号（形如 CODE-数字）和顶部 VID 标记，"
        "只输出这两个字符串。"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    parts: list[str] = []
    memory_latest: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    completed = False
    deadline = time.time() + timeout
    while time.time() < deadline:
        remaining = max(0.5, deadline - time.time())
        try:
            ev = ws.recv_json(timeout=remaining)
        except socket.timeout:
            break
        tp = ev.get("type", "")
        if tp == "response.text.delta":
            parts.append(ev.get("text", ""))
            if "cur_tokens" in ev:
                memory_latest = ev
        elif tp == "screen.memory.updated":
            memory_latest = ev
        elif tp in ("error", "response.failed"):
            errors.append(ev)
            break
        elif tp == "response.completed":
            completed = True
            break
    return {
        "text": "".join(parts),
        "completed": completed,
        "errors": errors,
        "memory": memory_latest,
    }


def normalize(text: str) -> str:
    return "".join(text.split()).upper()


def code_recalled(text: str, index: int) -> bool:
    """Exact unique CODE for the frame.

    Matches the canonical ``CODE-{n}`` plus separator variation a Chinese VLM
    commonly emits (``CODE: n`` / ``CODE：n`` / ``CODE—n`` / ``CODEn``).
    Digit and prefix boundaries prevent a longer number or ``XCODE-n`` from
    matching. The numeric suffix is unique across the 80 frames.
    """
    expected_num = 1000 + index * 37
    pattern = (
        r"(?<![A-Za-z0-9])CODE[\s\-_:：;；—–~.]*0*"
        + str(expected_num)
        + r"(?!\d)"
    )
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Main bench
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="16K streaming visual_shared stress bench")
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=30000)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS)
    ap.add_argument("--frames", type=int, default=FRAME_COUNT)
    ap.add_argument("--query-timeout", type=float, default=60.0)
    ap.add_argument("--min-recall", type=int, default=8,
                    help="minimum exact-code recall hits required (default 8)")
    ap.add_argument("--report", default="benchmarks/sky_16k_video_report.json")
    args = ap.parse_args()

    checkpoints = list(range(CHECKPOINT_EVERY, args.frames + 1, CHECKPOINT_EVERY))
    min_recall = min(args.min_recall, len(checkpoints))

    print(f"=== Sky 16K video window bench "
          f"(ws://{args.ws_host}:{args.ws_port}, model={args.model}, "
          f"budget={args.budget}, frames={args.frames}) ===", flush=True)

    ws = open_session(args.ws_host, args.ws_port, args.model, args.budget)
    frame_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    budgets_seen: set[int] = set()
    max_cur = 0
    max_over = 0
    max_compactions = 0
    first_above_8k: int | None = None
    wall_start = time.perf_counter()
    fatal_error: str | None = None

    try:
        for i in range(1, args.frames + 1):
            ack = send_frame(ws, i)
            cur = int(ack.get("cur_tokens", 0))
            budget = int(ack.get("budget_tokens", args.budget))
            over = int(ack.get("over_base_max", 0))
            comp = int(ack.get("compactions", 0))
            vision_ms = float(ack.get("last_vision_ms", 0.0))
            compact_ms = float(ack.get("last_compact_ms", 0.0))
            budgets_seen.add(budget)
            max_cur = max(max_cur, cur)
            max_over = max(max_over, over)
            max_compactions = max(max_compactions, comp)
            if first_above_8k is None and cur > LEGACY_CAP_TOKENS:
                first_above_8k = i
            row = {
                "frame": i,
                "code": frame_code(i),
                "badge": frame_badge(i),
                "budget_tokens": budget,
                "cur_tokens": cur,
                "over_base_max": over,
                "compactions": comp,
                "vision_ms": round(vision_ms, 3),
                "compact_ms": round(compact_ms, 3),
            }
            frame_rows.append(row)

            if i in checkpoints:
                t_q0 = time.perf_counter()
                q = recall_query(ws, i, timeout=args.query_timeout)
                wall_ms = round((time.perf_counter() - t_q0) * 1000.0, 1)
                text_norm = normalize(q["text"])
                expected_badge = normalize(frame_badge(i))
                code_hit = code_recalled(q["text"], i)
                badge_hit = expected_badge in text_norm
                mem = q["memory"] or ack
                qrow = {
                    "checkpoint_frame": i,
                    "expected_code": frame_code(i),
                    "expected_badge": frame_badge(i),
                    "code_hit": code_hit,
                    "badge_hit": badge_hit,
                    "completed": q["completed"],
                    "wall_ms": wall_ms,
                    "vision_ms": round(float(mem.get("last_vision_ms", vision_ms)), 3),
                    "compact_ms": round(float(mem.get("last_compact_ms", compact_ms)), 3),
                    "cur_tokens": int(mem.get("cur_tokens", cur)),
                    "compactions": int(mem.get("compactions", comp)),
                    "reply": q["text"][:200],
                    "errors": q["errors"],
                }
                checkpoint_rows.append(qrow)
                print(f"  [f{i:02d}] cur={cur:6d}/{budget} cmp={comp} "
                      f"over={over} vision={vision_ms:7.2f}ms "
                      f"compact={compact_ms:6.2f}ms | recall "
                      f"{'OK ' if code_hit else 'MISS'} {frame_code(i)} "
                      f"wall={wall_ms:7.1f}ms", flush=True)
    except Exception as exc:  # keep partial stats and still emit a report
        fatal_error = repr(exc)
        print(f"FATAL: {fatal_error}", file=sys.stderr)
    finally:
        ws.close()

    wall_s = round(time.perf_counter() - wall_start, 2)

    recall_hits = sum(1 for r in checkpoint_rows if r["code_hit"])
    all_within = all(r["cur_tokens"] <= args.budget for r in frame_rows)
    all_over_zero = all(r["over_base_max"] == 0 for r in frame_rows)
    budget_ok = bool(budgets_seen) and budgets_seen == {args.budget}
    past_8k = max_cur > LEGACY_CAP_TOKENS
    window_pass = budget_ok and past_8k and all_within and all_over_zero
    recall_pass = recall_hits >= min_recall and len(checkpoint_rows) == len(checkpoints)
    overall_pass = window_pass and recall_pass and fatal_error is None

    report = {
        "target": f"ws://{args.ws_host}:{args.ws_port}/v1/realtime",
        "model": args.model,
        "requested_budget_tokens": args.budget,
        "frames": args.frames,
        "checkpoint_frames": checkpoints,
        "budget_tokens_seen": sorted(budgets_seen),
        "budget_ok": budget_ok,
        "max_cur_tokens": max_cur,
        "first_frame_above_8192": first_above_8k,
        "past_8192": past_8k,
        "all_cur_within_budget": all_within,
        "max_over_base_max": max_over,
        "all_over_base_max_zero": all_over_zero,
        "max_compactions": max_compactions,
        "recall_hits": f"{recall_hits}/{len(checkpoint_rows)}",
        "recall_pass": recall_pass,
        "window_pass": window_pass,
        "overall_pass": overall_pass,
        "fatal_error": fatal_error,
        "wall_s": wall_s,
        "frame_rows": frame_rows,
        "checkpoint_rows": checkpoint_rows,
    }

    report_path = Path(args.report)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    except OSError as exc:
        print(f"WARN: could not write report {report_path}: {exc}", file=sys.stderr)

    print("\n=== 16K WINDOW VERDICT ===")
    print(f"  budget_tokens == {args.budget}: {'PASS' if budget_ok else 'FAIL'} "
          f"(seen={sorted(budgets_seen)})")
    print(f"  cur_tokens crossed 8192:       {'PASS' if past_8k else 'FAIL'} "
          f"(max={max_cur}, first>8K at frame {first_above_8k})")
    print(f"  cur_tokens <= {args.budget}:      {'PASS' if all_within else 'FAIL'}")
    print(f"  over_base_max == 0 all frames: {'PASS' if all_over_zero else 'FAIL'} "
          f"(max={max_over})")
    print(f"  compactions observed: {max_compactions}")
    print(f"  exact code recall: {recall_hits}/{len(checkpoint_rows)} "
          f"(need {min_recall}) {'PASS' if recall_pass else 'FAIL'}")
    print(f"  total wall: {wall_s}s | report: {report_path}")
    if fatal_error:
        print(f"  fatal error: {fatal_error}")
    print(f"  OVERALL: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
